//! The one place that turns WGSL text into a shader module for every pass that shades surfaces,
//! skies and full-screen composites.
//!
//! A shader marks the lines that differ with a colour hook, so that both versions stay side by
//! side in one text:
//!
//! ```text
//! //@hook:    colour = _relic_hook(colour, in.world_pos);
//!     let shown = colour; //@nohook
//! ```
//!
//! A line that starts with `//@hook:` counts only with a hook, a line that ends with `//@nohook`
//! only without one. Both markers are WGSL comments: text that was never woven is the version
//! without a hook.

use std::borrow::Cow;

use crate::color_hook::HookShader;

/// Marks a line that only the version with a hook has.
const HOOK_PREFIX: &str = "//@hook:";
/// Marks a line that only the version without a hook has.
const NO_HOOK_SUFFIX: &str = "//@nohook";

/// Rewrites a whole module after weaving, for example into its single-pass stereo version. It
/// sees no marker, so none can lie inside the text it looks for.
pub(crate) type Patch<'a> = &'a dyn Fn(&str) -> String;

/// Picks the lines of `src` for the version with or without a hook. Text without markers comes
/// back as it is.
pub(crate) fn weave(src: &str, hooked: bool) -> Cow<'_, str> {
    if !src.contains(HOOK_PREFIX) && !src.contains(NO_HOOK_SUFFIX) {
        return Cow::Borrowed(src);
    }
    let mut woven = String::with_capacity(src.len());
    for line in src.split_inclusive('\n') {
        let text = line.trim_end();
        let end = &line[text.len()..];
        if let Some(line) = line.trim_start().strip_prefix(HOOK_PREFIX) {
            if hooked {
                woven.push_str(line);
            }
        } else if let Some(text) = text.strip_suffix(NO_HOOK_SUFFIX) {
            if !hooked {
                woven.push_str(text.trim_end());
                woven.push_str(end);
            }
        } else {
            woven.push_str(line);
        }
    }
    Cow::Owned(woven)
}

/// The text [`create`] compiles: `src` woven, then rewritten by `patch`, then with a hook followed
/// by its uniform block, the `_relic_hook*` functions and the project's code.
pub(crate) fn source<'a>(
    src: &'a str,
    hook: Option<HookShader<'_>>,
    patch: Option<Patch<'_>>,
) -> Cow<'a, str> {
    let woven = weave(src, hook.is_some());
    let mut text = match patch {
        Some(patch) => Cow::Owned(patch(&woven)),
        None => woven,
    };
    if let Some(hook) = hook {
        hook.append_to(text.to_mut());
    }
    text
}

/// Compiles `src`, whose builder has already filled its slots, after [`source`]. A pass gets `hook`
/// from [`crate::ColorHookBinding::shader`], with the bind group that holds the block there.
pub(crate) fn create(
    device: &wgpu::Device,
    label: &str,
    src: &str,
    hook: Option<HookShader<'_>>,
    patch: Option<Patch<'_>>,
) -> wgpu::ShaderModule {
    let _trace = crate::perf_trace::scope(
        crate::perf_trace::TraceCategory::PipelineCompile,
        label.to_owned(),
    );
    rune_wgsl_gpu::install();
    let source = source(src, hook, patch);
    #[cfg(test)]
    tests::inspect(label, &source, hook.is_some());
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source),
    })
}

/// How many modules with a hook [`create`] has compiled on this thread.
#[cfg(test)]
pub(crate) fn hooked_modules_made_here() -> usize {
    tests::MADE.get()
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        pub(super) static MADE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    /// Checks that no marker is left in a module and that one without a hook knows of none. If
    /// `RELIC_SHADER_DUMP` names a directory, writes a module without a hook there under its label
    /// and a hash of its text.
    pub(super) fn inspect(label: &str, source: &str, hooked: bool) {
        assert!(!source.contains("//@"), "{label} has a marker left");
        for trace in ["color_hook", "_relic_hook", "@binding(15)"] {
            assert!(hooked || !source.contains(trace), "{label} has {trace}");
        }
        MADE.set(MADE.get() + usize::from(hooked));
        let Some(dir) = std::env::var_os("RELIC_SHADER_DUMP").filter(|_| !hooked) else {
            return;
        };
        let hash = source
            .bytes()
            .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
            });
        let file = std::path::Path::new(&dir).join(format!("{label}-{hash:016x}.wgsl"));
        std::fs::write(file, source).expect("write the shader dump");
    }

    const MARKED: &str = "a\n//@hook:    b();\n    c(); //@nohook\nd\n  //@hook:e\nf //@nohook";

    #[test]
    fn weaving_picks_the_lines_of_one_version() {
        assert_eq!(weave(MARKED, false), "a\n    c();\nd\nf");
        assert_eq!(weave(MARKED, true), "a\n    b();\nd\ne\n");
    }

    #[test]
    fn text_without_markers_is_not_copied() {
        let plain = "a // hook\n\n  b \n";
        for hooked in [false, true] {
            assert!(matches!(weave(plain, hooked), Cow::Borrowed(text) if text == plain));
        }
    }

    #[test]
    fn a_patch_sees_woven_text() {
        let patch = |text: &str| text.replace("a\n    c();", "patched");
        assert_eq!(source(MARKED, None, Some(&patch)), "patched\nd\nf");
    }
}
