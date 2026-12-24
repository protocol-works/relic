//! Stereoscopic `VK_KHR_multiview` (`@builtin(view_index)`) and direct LDR exposure / AgX
//! tone-mapping WGSL transformation for [`super::ShaderPass`].
//!
//! Custom shaders supplied via [`relic_core::ShaderMaterial::from_fragment`] or
//! [`relic_core::ShaderMaterial::new`] read `@group(0) @binding(0) var<uniform> scene:
//! RelicScene;` (`scene.view_proj`, `scene.view`, `scene.proj`, `scene.camera_pos`, …) across
//! vertex, fragment, and module-scope helper functions. When single-pass stereo multiview or
//! direct LDR exposure/tone-mapping is active, [`transform_custom_wgsl`] rewrites the `@group(0)
//! @binding(0)` uniform declaration into a dual-eye uniform block backed by `var<private> scene:
//! RelicScene;` populated from `@builtin(view_index)` at stage entry, and optionally wraps
//! `fs_main` output with linear exposure + AgX (for opaque/alpha draws) or soft highlight rolloff
//! (for additive draws).
//!
//! In every mode it also wraps `fs_main` with the scene's [`relic_core::Film`]
//! ([`super::film`]), so a custom shader goes grey with the rest of the scene and never has to
//! know about it.

use std::ops::Range;

use bytemuck::{Pod, Zeroable};

use super::RelicScene;
use super::film::{WorldPosition, film_block_wgsl, find_struct_member};
use crate::mesh::GpuBlendMode;

/// Dual-eye scene uniform block uploaded to `@group(0) @binding(0)` by [`super::ShaderPass`].
///
/// Byte range `0..256` (`eyes[0]`) is layout-identical to [`RelicScene`], so monocular shaders
/// without multiview or direct tone-mapping continue binding `@group(0) @binding(0) var<uniform>
/// scene: RelicScene;` with zero WGSL modifications.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct RelicSceneStereoUniform {
    /// Per-eye [`RelicScene`] uniforms (`eyes[0]` = left / mono, `eyes[1]` = right).
    pub(crate) eyes: [RelicScene; 2],
    /// `[direct_exposure, 0.0, 0.0, 0.0]`.
    pub(crate) direct_params: [f32; 4],
}

impl RelicSceneStereoUniform {
    #[inline]
    pub(crate) fn new(
        left: &RelicScene,
        right: Option<&RelicScene>,
        direct_exposure: Option<f32>,
    ) -> Self {
        let exp = match direct_exposure {
            Some(e) if e.is_finite() && e > 0.0 => e,
            _ => 1.0,
        };
        Self {
            eyes: [*left, *right.unwrap_or(left)],
            direct_params: [exp, 0.0, 0.0, 0.0],
        }
    }
}

/// Direct LDR output curve baked into a compiled [`super::ShaderPass`] module when rendering
/// directly to an sRGB attachment without [`crate::EffectComposer`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum DirectShaderMode {
    /// Raw shader output (default for HDR [`crate::EffectComposer`] passes and standalone LDR
    /// passes where [`crate::Renderer::set_direct_exposure`] was not configured).
    #[default]
    None = 0,
    /// Linear exposure scale followed by Troy Sobotka / Benjamin Wrensch AgX display transform
    /// (opaque and alpha-blended draws).
    Agx = 1,
    /// Linear exposure scale followed by a `0.85` soft highlight shoulder that preserves exact
    /// `0.0 -> 0.0` black and linear energy summation on additive glow draws.
    Additive = 2,
}

impl DirectShaderMode {
    /// Number of [`DirectShaderMode`] variants.
    pub(crate) const COUNT: usize = 3;

    #[inline]
    pub(crate) const fn for_draw(direct_enabled: bool, blend: GpuBlendMode) -> Self {
        if !direct_enabled {
            Self::None
        } else {
            match blend {
                GpuBlendMode::Opaque | GpuBlendMode::Alpha => Self::Agx,
                GpuBlendMode::Additive => Self::Additive,
            }
        }
    }

    #[inline]
    pub(crate) const fn module_cache_slot(
        self,
        is_fragment_only: bool,
        is_multiview: bool,
    ) -> usize {
        (if is_fragment_only { 6 } else { 0 })
            + (if is_multiview { 3 } else { 0 })
            + (self as usize)
    }
}

const STEREO_SCENE_REPLACEMENT_WGSL: &str = r#"struct _RelicStereoSceneUniform {
    eyes: array<RelicScene, 2>,
    direct_params: vec4<f32>,
};
@group(0) @binding(0) var<uniform> _relic_stereo_scene: _RelicStereoSceneUniform;
var<private> scene: RelicScene;"#;

const DIRECT_ONLY_UNIFORM_WGSL: &str = r#"
struct _RelicDirectOnlyUniform {
    _pad_eyes: array<vec4<f32>, 32>,
    direct_params: vec4<f32>,
};
@group(0) @binding(0) var<uniform> _relic_stereo_scene: _RelicDirectOnlyUniform;
"#;

const FINISH_AGX_WGSL: &str = r#"
fn _relic_agx_contrast(x: vec3<f32>) -> vec3<f32> {
    return (((((15.5 * x - vec3<f32>(40.14)) * x + vec3<f32>(31.96)) * x - vec3<f32>(6.868)) * x + vec3<f32>(0.4298)) * x + vec3<f32>(0.1191)) * x - vec3<f32>(0.00232);
}

fn _relic_tonemap_agx(c: vec3<f32>) -> vec3<f32> {
    let inset = max(
        vec3<f32>(
            dot(c, vec3<f32>(0.84247906, 0.07843360, 0.07922375)),
            dot(c, vec3<f32>(0.04232824, 0.87846864, 0.07916613)),
            dot(c, vec3<f32>(0.04237565, 0.07843360, 0.87914297)),
        ),
        vec3<f32>(1e-10),
    );
    let ev = clamp(log2(inset) * 0.060606064 + vec3<f32>(0.7559958), vec3<f32>(0.0), vec3<f32>(1.0));
    let curved = _relic_agx_contrast(ev);
    let outset = clamp(
        vec3<f32>(
            dot(curved, vec3<f32>( 1.19687901, -0.09802088, -0.09902974)),
            dot(curved, vec3<f32>(-0.05289685,  1.15190313, -0.09896118)),
            dot(curved, vec3<f32>(-0.05297164, -0.09804345,  1.15107367)),
        ),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    return pow(outset, vec3<f32>(2.2));
}

fn _relic_finish_color(raw: vec4<f32>) -> vec4<f32> {
    let exposed = max(raw.rgb * _relic_stereo_scene.direct_params.x, vec3<f32>(0.0));
    return vec4<f32>(_relic_tonemap_agx(exposed), raw.a);
}
"#;

const FINISH_ADDITIVE_WGSL: &str = r#"
fn _relic_finish_color(raw: vec4<f32>) -> vec4<f32> {
    var exposed = max(raw.rgb * _relic_stereo_scene.direct_params.x, vec3<f32>(0.0));
    let peak = max(exposed.r, max(exposed.g, exposed.b));
    if (peak > 0.85) {
        let compressed = 0.85 + 0.15 * (1.0 - exp(-(peak - 0.85) * 1.5));
        exposed *= compressed / peak;
    }
    return vec4<f32>(exposed, raw.a);
}
"#;

pub(super) const VIEW_INDEX_PARAM: &str = "@builtin(view_index) _relic_view_idx: u32";

/// What the wrapper around `fs_main` returns and how it reaches the colour in it.
enum FragmentReturn<'a> {
    /// A bare `vec4<f32>`.
    Color,
    /// A struct whose named member is the `vec4<f32>` at `@location(0)`.
    Member(&'a str),
}

impl<'a> FragmentReturn<'a> {
    /// `None` when `ret`, the return type without its attributes, is neither.
    fn of(src: &'a str, ret: &str) -> Option<Self> {
        if is_vec4_f32(ret) {
            return Some(Self::Color);
        }
        let (member, ty) = find_struct_member(src, ret, "location", is_zero_literal)?;
        is_vec4_f32(ty).then_some(Self::Member(member))
    }
}

fn is_vec4_f32(ty: &str) -> bool {
    let compact: String = ty.chars().filter(|c| !c.is_whitespace()).collect();
    matches!(compact.as_str(), "vec4<f32>" | "vec4f")
}

/// Transforms a complete WGSL module (`src`): wraps `fs_main` with the scene's film and, for
/// single-pass stereo `multiview` and/or `direct_mode`, rewrites its scene uniform per eye and
/// adds LDR exposure + tone mapping.
///
/// The wrapper calls the caller's `fs_main` under another name, so the shader itself is
/// unchanged. A module without a fragment entry point `fs_main` that returns a `vec4<f32>` (or a
/// struct with one at `@location(0)`) keeps its output as it is.
pub(crate) fn transform_custom_wgsl(
    src: &str,
    multiview: bool,
    direct_mode: DirectShaderMode,
) -> String {
    let direct = direct_mode != DirectShaderMode::None;
    let scene_decl = (multiview || direct)
        .then(|| find_scene_uniform_decl(src))
        .flatten();
    let has_scene = scene_decl.is_some();
    let scene_init = match (has_scene, multiview) {
        (false, _) => "",
        (true, true) => " scene = _relic_stereo_scene.eyes[min(_relic_view_idx, 1u)];",
        (true, false) => " scene = _relic_stereo_scene.eyes[0u];",
    };

    let mut edits: Vec<(Range<usize>, String)> = Vec::with_capacity(4);
    if let Some(decl_span) = scene_decl {
        edits.push((decl_span, STEREO_SCENE_REPLACEMENT_WGSL.to_owned()));
    }
    if has_scene && let Some(vs) = find_entry_fn(src, "vertex", "vs_main") {
        if multiview {
            let orig_params = &src[vs.params_open + 1..vs.params_close];
            let new_params = append_wgsl_param(orig_params, VIEW_INDEX_PARAM);
            edits.push((vs.params_open + 1..vs.params_close, new_params));
        }
        edits.push((vs.body_open..vs.body_open + 1, format!("{{{scene_init}")));
    }

    let mut suffix = String::new();
    if let Some(fs) = find_entry_fn(src, "fragment", "fs_main") {
        let orig_params = &src[fs.params_open + 1..fs.params_close];
        let orig_ret = fs
            .arrow_end
            .map_or("", |arrow_end| src[arrow_end..fs.body_open].trim());
        let stripped_ret = strip_leading_wgsl_attrs(orig_ret).trim();
        if let Some(ret) = FragmentReturn::of(src, stripped_ret) {
            let (stripped_params, call_args) = strip_fn_params(orig_params);
            let extra_attrs = src[fs.extra_attrs.clone()].trim();
            // `@diagnostic` belongs to the body that needs it, `@early_depth_test` to the entry.
            let (helper_attrs, entry_attrs) = if extra_attrs.contains("early_depth_test") {
                ("", extra_attrs)
            } else {
                (extra_attrs, "")
            };
            edits.push((
                fs.attr_start..fs.body_open + 1,
                format!(
                    "{helper_attrs} fn _relic_user_fs_main({stripped_params}) -> {stripped_ret} {{"
                ),
            ));

            let mut outer_params = orig_params.trim().to_owned();
            if multiview && has_scene {
                outer_params = append_wgsl_param(&outer_params, VIEW_INDEX_PARAM);
            }
            let position = WorldPosition::find(src, orig_params);
            let world_pos = position.expression(&mut outer_params, multiview);

            let (finish_wgsl, finish) = match direct_mode {
                DirectShaderMode::None => ("", ""),
                DirectShaderMode::Agx => (FINISH_AGX_WGSL, "_relic_finish_color"),
                DirectShaderMode::Additive => (FINISH_ADDITIVE_WGSL, "_relic_finish_color"),
            };
            let (binding, color, result) = match ret {
                FragmentReturn::Color => ("let", "_relic_raw".to_owned(), None),
                FragmentReturn::Member(member) => {
                    ("var", format!("_relic_raw.{member}"), Some(member))
                }
            };
            let finished =
                format!("{finish}(vec4<f32>(_relic_film({color}.rgb, {world_pos}), {color}.a))");
            let returned = match result {
                None => format!("    return {finished};"),
                Some(member) => {
                    format!("    _relic_raw.{member} = {finished};\n    return _relic_raw;")
                }
            };
            suffix = format!(
                "\n{}{finish_wgsl}\n@fragment {entry_attrs}\nfn fs_main({outer_params}) -> {orig_ret} {{\n   {scene_init}\n    {binding} _relic_raw = _relic_user_fs_main({call_args});\n{returned}\n}}\n",
                film_block_wgsl(),
            );
            if direct && !has_scene {
                suffix.push_str(DIRECT_ONLY_UNIFORM_WGSL);
            }
        } else if multiview && has_scene {
            let new_params = append_wgsl_param(orig_params, VIEW_INDEX_PARAM);
            edits.push((fs.params_open + 1..fs.params_close, new_params));
            edits.push((fs.body_open..fs.body_open + 1, format!("{{{scene_init}")));
        } else if has_scene {
            edits.push((fs.body_open..fs.body_open + 1, format!("{{{scene_init}")));
        }
    }

    edits.sort_by_key(|(range, _)| range.start);

    let mut out = String::with_capacity(src.len() + suffix.len() + 1024);
    let mut cursor = 0;
    for (range, replacement) in edits {
        if range.start < cursor || range.end > src.len() {
            return src.to_owned();
        }
        out.push_str(&src[cursor..range.start]);
        out.push_str(&replacement);
        cursor = range.end;
    }
    out.push_str(&src[cursor..]);
    out.push_str(&suffix);
    out
}

#[derive(Clone, Debug)]
pub(super) struct Token<'a> {
    pub(super) span: Range<usize>,
    pub(super) text: &'a str,
}

#[derive(Clone, Debug)]
struct EntryFnSpan {
    attr_start: usize,
    /// Between the stage attribute and `fn`.
    extra_attrs: Range<usize>,
    params_open: usize,
    params_close: usize,
    arrow_end: Option<usize>,
    body_open: usize,
}

fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn skip_ws_and_comments(bytes: &[u8], mut pos: usize) -> usize {
    let len = bytes.len();
    while pos < len {
        if bytes[pos].is_ascii_whitespace() {
            pos += 1;
            continue;
        }
        if pos + 1 < len && bytes[pos] == b'/' && bytes[pos + 1] == b'/' {
            pos += 2;
            while pos < len && bytes[pos] != b'\n' {
                pos += 1;
            }
            continue;
        }
        if pos + 1 < len && bytes[pos] == b'/' && bytes[pos + 1] == b'*' {
            pos += 2;
            let mut depth = 1_u32;
            while pos < len && depth > 0 {
                if pos + 1 < len && bytes[pos] == b'/' && bytes[pos + 1] == b'*' {
                    depth += 1;
                    pos += 2;
                } else if pos + 1 < len && bytes[pos] == b'*' && bytes[pos + 1] == b'/' {
                    depth -= 1;
                    pos += 2;
                } else {
                    pos += 1;
                }
            }
            continue;
        }
        break;
    }
    pos
}

pub(super) fn next_token(src: &str, from: usize) -> Option<Token<'_>> {
    let bytes = src.as_bytes();
    let start = skip_ws_and_comments(bytes, from);
    if start >= bytes.len() {
        return None;
    }
    if start + 1 < bytes.len() && bytes[start] == b'-' && bytes[start + 1] == b'>' {
        let span = start..start + 2;
        return Some(Token {
            text: &src[span.clone()],
            span,
        });
    }
    if is_ident_continue(bytes[start]) {
        let mut end = start + 1;
        while end < bytes.len() && is_ident_continue(bytes[end]) {
            end += 1;
        }
        return Some(Token {
            span: start..end,
            text: &src[start..end],
        });
    }
    // Advance one UTF-8 character safely for punctuation or non-ASCII characters.
    let ch_len = src[start..].chars().next().map_or(1, char::len_utf8);
    let end = start + ch_len;
    Some(Token {
        span: start..end,
        text: &src[start..end],
    })
}

fn is_zero_literal(tok: &str) -> bool {
    matches!(tok, "0" | "0u" | "0i")
}

fn match_attr_zero(src: &str, from: usize, expected_name: &str) -> Option<(usize, usize)> {
    let t0 = next_token(src, from)?;
    if t0.text != "@" {
        return None;
    }
    let t1 = next_token(src, t0.span.end)?;
    if t1.text != expected_name {
        return None;
    }
    let t2 = next_token(src, t1.span.end)?;
    if t2.text != "(" {
        return None;
    }
    let t3 = next_token(src, t2.span.end)?;
    if !is_zero_literal(t3.text) {
        return None;
    }
    let t4 = next_token(src, t3.span.end)?;
    if t4.text != ")" {
        return None;
    }
    Some((t0.span.start, t4.span.end))
}

fn find_scene_uniform_decl(src: &str) -> Option<Range<usize>> {
    let mut pos = 0;
    while let Some(tok) = next_token(src, pos) {
        if tok.text == "@" {
            let pair_end = if let Some((start, mid)) = match_attr_zero(src, tok.span.start, "group")
                && let Some((_, end)) = match_attr_zero(src, mid, "binding")
            {
                Some((start, end))
            } else if let Some((start, mid)) = match_attr_zero(src, tok.span.start, "binding")
                && let Some((_, end)) = match_attr_zero(src, mid, "group")
            {
                Some((start, end))
            } else {
                None
            };
            if let Some((decl_start, after_attrs)) = pair_end
                && let Some(decl_end) = match_scene_var_tail(src, after_attrs)
            {
                return Some(decl_start..decl_end);
            }
        }
        pos = tok.span.end;
    }
    None
}

fn match_scene_var_tail(src: &str, mut pos: usize) -> Option<usize> {
    const EXPECTED: [&str; 8] = ["var", "<", "uniform", ">", "scene", ":", "RelicScene", ";"];
    for expected in EXPECTED {
        let tok = next_token(src, pos)?;
        if tok.text != expected {
            return None;
        }
        pos = tok.span.end;
    }
    Some(pos)
}

pub(super) fn skip_paren_group(src: &str, open_paren_end: usize) -> Option<Range<usize>> {
    let mut depth = 1_u32;
    let mut pos = open_paren_end;
    while let Some(tok) = next_token(src, pos) {
        if tok.text == "(" {
            depth += 1;
        } else if tok.text == ")" {
            depth -= 1;
            if depth == 0 {
                return Some(tok.span);
            }
        }
        pos = tok.span.end;
    }
    None
}

fn find_entry_fn(src: &str, stage_attr: &str, fn_name: &str) -> Option<EntryFnSpan> {
    let mut pos = 0;
    while let Some(tok) = next_token(src, pos) {
        if tok.text != "@" {
            pos = tok.span.end;
            continue;
        }
        let attr_name = next_token(src, tok.span.end)?;
        if attr_name.text != stage_attr {
            pos = attr_name.span.end;
            continue;
        }
        let attr_start = tok.span.start;
        let mut cursor = attr_name.span.end;
        let mut attrs_end = cursor;

        // Skip any additional attributes preceding `fn` (for example `@must_use` or `@diagnostic(...)`).
        loop {
            let next = next_token(src, cursor)?;
            if next.text == "@" {
                let extra_name = next_token(src, next.span.end)?;
                cursor = extra_name.span.end;
                if let Some(maybe_paren) = next_token(src, cursor)
                    && maybe_paren.text == "("
                {
                    let close = skip_paren_group(src, maybe_paren.span.end)?;
                    cursor = close.end;
                }
                attrs_end = cursor;
                continue;
            }
            if next.text == "fn" {
                cursor = next.span.end;
                break;
            }
            cursor = next.span.start;
            break;
        }

        let name_tok = next_token(src, cursor)?;
        if name_tok.text != fn_name {
            pos = attr_name.span.end;
            continue;
        }
        let open_tok = next_token(src, name_tok.span.end)?;
        if open_tok.text != "(" {
            pos = open_tok.span.end;
            continue;
        }
        let close_span = skip_paren_group(src, open_tok.span.end)?;
        let after_params = next_token(src, close_span.end)?;
        let (arrow_end, search_brace_from) = if after_params.text == "->" {
            (Some(after_params.span.end), after_params.span.end)
        } else {
            (None, close_span.end)
        };

        let mut brace_cursor = search_brace_from;
        let mut paren_depth = 0_u32;
        let body_open = loop {
            let t = next_token(src, brace_cursor)?;
            if t.text == "(" {
                paren_depth += 1;
            } else if t.text == ")" {
                paren_depth = paren_depth.saturating_sub(1);
            } else if t.text == "{" && paren_depth == 0 {
                break t.span.start;
            }
            brace_cursor = t.span.end;
        };

        return Some(EntryFnSpan {
            attr_start,
            extra_attrs: attr_name.span.end..attrs_end,
            params_open: open_tok.span.start,
            params_close: close_span.start,
            arrow_end,
            body_open,
        });
    }
    None
}

pub(super) fn append_wgsl_param(raw_params: &str, extra_param: &str) -> String {
    let mut last_tok: Option<Token<'_>> = None;
    let mut pos = 0;
    while let Some(tok) = next_token(raw_params, pos) {
        pos = tok.span.end;
        last_tok = Some(tok);
    }
    match last_tok {
        None => extra_param.to_owned(),
        Some(tok) if tok.text == "," => format!("{raw_params} {extra_param}"),
        Some(_) => format!("{raw_params}, {extra_param}"),
    }
}

fn strip_leading_wgsl_attrs(segment: &str) -> &str {
    let mut pos = 0;
    while let Some(tok) = next_token(segment, pos) {
        if tok.text != "@" {
            return &segment[tok.span.start..];
        }
        let Some(name_tok) = next_token(segment, tok.span.end) else {
            return "";
        };
        pos = name_tok.span.end;
        if let Some(maybe_paren) = next_token(segment, pos)
            && maybe_paren.text == "("
        {
            let Some(close) = skip_paren_group(segment, maybe_paren.span.end) else {
                return "";
            };
            pos = close.end;
        }
    }
    ""
}

fn strip_fn_params(raw_params: &str) -> (String, String) {
    let mut stripped_params: Vec<&str> = Vec::new();
    let mut call_args: Vec<&str> = Vec::new();

    let mut seg_start = 0;
    let mut paren_depth = 0_u32;
    let mut angle_depth = 0_u32;
    let mut pos = 0;
    while let Some(tok) = next_token(raw_params, pos) {
        match tok.text {
            "(" => paren_depth += 1,
            ")" => paren_depth = paren_depth.saturating_sub(1),
            "<" => angle_depth += 1,
            ">" => angle_depth = angle_depth.saturating_sub(1),
            "," if paren_depth == 0 && angle_depth == 0 => {
                push_stripped_param(
                    &raw_params[seg_start..tok.span.start],
                    &mut stripped_params,
                    &mut call_args,
                );
                seg_start = tok.span.end;
            }
            _ => {}
        }
        pos = tok.span.end;
    }
    if seg_start < raw_params.len() {
        push_stripped_param(
            &raw_params[seg_start..],
            &mut stripped_params,
            &mut call_args,
        );
    }

    (stripped_params.join(", "), call_args.join(", "))
}

fn push_stripped_param<'a>(
    segment: &'a str,
    stripped_params: &mut Vec<&'a str>,
    call_args: &mut Vec<&'a str>,
) {
    let clean = strip_leading_wgsl_attrs(segment).trim();
    if clean.is_empty() {
        return;
    }
    if let Some(name_tok) = next_token(clean, 0) {
        stripped_params.push(clean);
        call_args.push(name_tok.text);
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use glam::{Mat4, Quat, Vec3};
    use relic_core::{PerspectiveCamera, plane_mesh};

    use super::*;
    use crate::shader_pass::{ShaderDrawCall, ShaderPass};
    use crate::{GpuContext, TargetFormats};

    #[test]
    fn stereo_scene_uniform_preserves_eye0_layout_and_16_byte_alignment() {
        assert_eq!(std::mem::size_of::<RelicSceneStereoUniform>(), 528);
        assert_eq!(std::mem::size_of::<RelicSceneStereoUniform>() % 16, 0);
        assert_eq!(std::mem::offset_of!(RelicSceneStereoUniform, eyes), 0);
        assert_eq!(
            std::mem::offset_of!(RelicSceneStereoUniform, direct_params),
            512
        );
    }

    #[test]
    fn transform_custom_wgsl_handles_zero_arg_front_facing_and_custom_out_structs() {
        // 1. Single-line `@builtin(position)` vs_main + zero-arg `fs_main()`.
        let stand_in = r#"
struct RelicScene {
    view_proj: mat4x4<f32>, view: mat4x4<f32>, proj: mat4x4<f32>,
    camera_pos: vec4<f32>, fog_color: vec4<f32>, fog_params: vec4<f32>, time: vec4<f32>,
};
@group(0) @binding(0) var<uniform> scene: RelicScene;
struct VertIn { @location(0) pos: vec3<f32>, @location(1) normal_oct: vec2<f32>, @location(2) uv: vec2<f32> };
@vertex
fn vs_main(v: VertIn) -> @builtin(position) vec4<f32> { return vec4<f32>(v.pos.xy, 2.0, 1.0); }
@fragment
fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
"#;
        let transformed = transform_custom_wgsl(stand_in, true, DirectShaderMode::Agx);
        assert!(transformed.contains("fn vs_main(v: VertIn, @builtin(view_index) _relic_view_idx: u32) -> @builtin(position) vec4<f32>"));
        assert!(transformed.contains("fn _relic_user_fs_main() -> vec4<f32>"));
        assert!(transformed.contains(
            "fn fs_main(@builtin(view_index) _relic_view_idx: u32, @builtin(position) _relic_frag_pos: vec4<f32>) -> @location(0) vec4<f32>"
        ));
        assert!(transformed.contains("let _relic_raw = _relic_user_fs_main();"));

        // 2. `@builtin(front_facing)` + trailing comma + comment containing fake `fn fs_main`.
        let two_sided = r#"
// Fake comment: @fragment fn fs_main(fake: Fake) -> @location(0) vec4<f32> { }
struct RelicScene {
    view_proj: mat4x4<f32>, view: mat4x4<f32>, proj: mat4x4<f32>,
    camera_pos: vec4<f32>, fog_color: vec4<f32>, fog_params: vec4<f32>, time: vec4<f32>,
};
@group(0) @binding(0) var<uniform> scene: RelicScene;
struct LampOut { @builtin(position) clip_pos: vec4<f32>, @location(0) world_pos: vec3<f32> };
@vertex
fn vs_main(@location(0) pos: vec3<f32>,) -> LampOut {
    var out: LampOut;
    out.clip_pos = scene.view_proj * vec4<f32>(pos, 1.0);
    out.world_pos = pos;
    return out;
}
@fragment
fn fs_main(in: LampOut, @builtin(front_facing) above: bool,) -> @location(0) vec4<f32> {
    if (above) {
        return vec4<f32>(scene.camera_pos.xyz, 1.0);
    }
    return vec4<f32>(0.5, 0.25, 0.1, 1.0);
}
"#;
        let out = transform_custom_wgsl(two_sided, true, DirectShaderMode::Agx);
        assert!(out.contains("fn _relic_user_fs_main(in: LampOut, above: bool) -> vec4<f32>"));
        assert!(out.contains("let _relic_raw = _relic_user_fs_main(in, above);"));
        // The film finds the world position from the struct's own `position` builtin.
        assert!(out.contains("_relic_film_world(in.clip_pos, _relic_view_idx)"));

        for source in [stand_in, two_sided] {
            assert_valid_in_every_mode(source);
        }
    }

    /// Parses and validates what every output mode makes of `source`.
    fn assert_valid_in_every_mode(source: &str) {
        for multiview in [false, true] {
            for mode in [
                DirectShaderMode::None,
                DirectShaderMode::Agx,
                DirectShaderMode::Additive,
            ] {
                let wgsl = transform_custom_wgsl(source, multiview, mode);
                assert!(
                    wgsl.contains("_relic_film("),
                    "film, multiview {multiview}, {mode:?}"
                );
                let module = wgpu::naga::front::wgsl::parse_str(&wgsl)
                    .unwrap_or_else(|e| panic!("{}\n{wgsl}", e.emit_to_string(&wgsl)));
                wgpu::naga::valid::Validator::new(
                    wgpu::naga::valid::ValidationFlags::all(),
                    wgpu::naga::valid::Capabilities::MULTIVIEW,
                )
                .validate(&module)
                .unwrap_or_else(|e| panic!("{e:?}\n{wgsl}"));
            }
        }
    }

    #[test]
    fn the_film_wraps_prelude_shaders_depth_writers_and_attributes_on_fs_main() {
        let prelude = crate::shader_pass::SHADER_PRELUDE_WGSL;
        let interpolated = format!(
            "{prelude}\n@fragment fn fs_main(in: VertOut) -> @location(0) vec4f {{ return vec4f(in.world_pos, 1.0); }}"
        );
        assert_valid_in_every_mode(&interpolated);
        assert!(
            transform_custom_wgsl(&interpolated, false, DirectShaderMode::None)
                .contains("_relic_film(_relic_raw.rgb, in.world_pos)")
        );

        let depth_writer = format!(
            r#"{prelude}
struct Painted {{ @builtin(frag_depth) depth: f32, @location(0) paint: vec4<f32>, }};
@fragment
@diagnostic(off, derivative_uniformity)
fn fs_main(@builtin(position) at: vec4<f32>, @location(1) normal: vec3<f32>) -> Painted {{
    return Painted(at.z, vec4<f32>(normal, 1.0));
}}"#
        );
        assert_valid_in_every_mode(&depth_writer);
        let wrapped = transform_custom_wgsl(&depth_writer, false, DirectShaderMode::None);
        assert!(wrapped.contains("_relic_raw.paint = "));
        assert!(wrapped.contains("_relic_film_world(at, 0u)"));

        // Nothing to grade: the shader stays as it is.
        let ids = "@fragment fn fs_main() -> @location(0) u32 { return 1u; }";
        assert_eq!(
            transform_custom_wgsl(ids, false, DirectShaderMode::None),
            ids
        );
    }

    fn read_multiview_layers(
        gpu: &GpuContext,
        color_tex: &wgpu::Texture,
        w: u32,
        h: u32,
    ) -> [Vec<u8>; 2] {
        let bpp = 4_u32;
        let padded_bpr = (w * bpp).div_ceil(256) * 256;
        let layer_bytes = u64::from(padded_bpr * h);
        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shader-pass-multiview-readback"),
            size: layer_bytes * 2,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        for layer in 0..2_u32 {
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: color_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: layer_bytes * u64::from(layer),
                        bytes_per_row: Some(padded_bpr),
                        rows_per_image: Some(h),
                    },
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        }
        gpu.queue.submit([enc.finish()]);
        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let mapped = slice.get_mapped_range().expect("mapped readback");
        let unpack = |layer: usize| -> Vec<u8> {
            let base = (layer_bytes as usize) * layer;
            let mut out = Vec::with_capacity((w * h * bpp) as usize);
            for row in 0..h as usize {
                let row_start = base + row * (padded_bpr as usize);
                out.extend_from_slice(&mapped[row_start..row_start + (w * bpp) as usize]);
            }
            out
        };
        let layers = [unpack(0), unpack(1)];
        drop(mapped);
        readback.unmap();
        layers
    }

    #[test]
    fn shader_pass_multiview_renders_distinct_eyes_for_fragment_and_full_shaders_with_direct_agx() {
        let Ok(gpu) =
            GpuContext::headless_with(crate::GpuContextOptions::default().with_multiview(true))
        else {
            return;
        };
        if !crate::supports_multiview(&gpu.device) {
            return;
        }
        let Some(mask) = NonZeroU32::new(0b11) else {
            return;
        };
        let formats = TargetFormats {
            color: wgpu::TextureFormat::Rgba8UnormSrgb,
            depth: wgpu::TextureFormat::Depth32Float,
            samples: 1,
        };
        let (w, h) = (64_u32, 32_u32);
        let color_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mv-shader-color"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: formats.color,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            array_layer_count: Some(2),
            ..Default::default()
        });
        let depth_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mv-shader-depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: formats.depth,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            array_layer_count: Some(2),
            ..Default::default()
        });

        // Left camera has negative X (`-1.0`), right camera has positive X (`+1.0`).
        let left_cam = PerspectiveCamera::new(1.0, w as f32 / h as f32, 0.1, 50.0)
            .look_at(Vec3::new(-1.0, 0.0, 3.0), Vec3::new(-1.0, 0.0, 0.0));
        let right_cam = PerspectiveCamera::new(1.0, w as f32 / h as f32, 0.1, 50.0)
            .look_at(Vec3::new(1.0, 0.0, 3.0), Vec3::new(1.0, 0.0, 0.0));
        let left_scene = RelicScene::from_camera(&left_cam, [0.0; 3], 0.0, 0.0, 1.0);
        let right_scene = RelicScene::from_camera(&right_cam, [0.0; 3], 0.0, 0.0, 1.0);

        let quad = plane_mesh(20.0, 20.0);
        let facing_world =
            Mat4::from_rotation_translation(Quat::from_rotation_x(1.570_796_4), Vec3::ZERO);

        // Full custom WGSL using a custom vertex output struct + `@builtin(front_facing)` +
        // reading `scene.camera_pos.x` in `fs_main` and `scene.view_proj` in `vs_main`.
        // Emits HDR radiance `4.0` on red (left eye, `camera_pos.x < 0`) or blue (right eye,
        // `camera_pos.x > 0`), with `direct_exposure = 0.25` so exposed color is `1.0` -> AgX!
        let full_wgsl = r#"
struct RelicScene {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    fog_color: vec4<f32>,
    fog_params: vec4<f32>,
    time: vec4<f32>,
};
struct RelicModel {
    world: mat4x4<f32>,
    normal_mat: mat4x4<f32>,
    custom: array<vec4<f32>, 16>,
};
@group(0) @binding(0) var<uniform> scene: RelicScene;
@group(1) @binding(0) var<uniform> model: RelicModel;
struct CustomOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
};
@vertex
fn vs_main(@location(0) pos: vec3<f32>) -> CustomOut {
    let wp = (model.world * vec4<f32>(pos, 1.0)).xyz;
    var out: CustomOut;
    out.clip_pos = scene.view_proj * vec4<f32>(wp, 1.0);
    out.world_pos = wp;
    return out;
}
@fragment
fn fs_main(in: CustomOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    if (!front) {
        return vec4<f32>(0.0, 4.0, 0.0, 1.0);
    }
    if (scene.camera_pos.x < 0.0) {
        return vec4<f32>(4.0, 0.0, 0.0, 1.0);
    }
    return vec4<f32>(0.0, 0.0, 4.0, 1.0);
}
"#;

        let mut shader_pass = ShaderPass::new_with_multiview(&gpu.device, formats, Some(mask));
        let calls = [ShaderDrawCall::full(7, &quad, full_wgsl)
            .with_world(facing_world)
            .with_double_sided(true)];
        let lit = crate::irradiance_volume::LitFrameBindings::default();
        let mut uploader = crate::upload::BufferUploader::from_queue(&gpu.queue);
        shader_pass.prepare_stereo_lit_with(
            &gpu.device,
            &mut uploader,
            &left_scene,
            Some(&right_scene),
            Some(0.25),
            &calls,
            1,
            &lit,
            [w as f32, h as f32],
        );

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mv-shader-test-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: Some(mask),
            });
            shader_pass.draw(&mut pass);
        }
        gpu.queue.submit([enc.finish()]);

        let [layer0, layer1] = read_multiview_layers(&gpu, &color_tex, w, h);
        let center = (((h / 2) * w + (w / 2)) * 4) as usize;
        let l0 = [layer0[center], layer0[center + 1], layer0[center + 2]];
        let l1 = [layer1[center], layer1[center + 1], layer1[center + 2]];
        // Left eye (`layer0`) sees dominant red; right eye (`layer1`) sees dominant blue, and
        // Direct AgX maps `4.0 * 0.25 = 1.0` smoothly below hard-clipped 255.
        assert!(
            l0[0] > 180 && l0[0] < 250 && l0[2] < 80,
            "multiview layer 0 must resolve left eye scene.camera_pos + Direct AgX red, got {l0:?}"
        );
        assert!(
            l1[2] > 180 && l1[2] < 250 && l1[0] < 80,
            "multiview layer 1 must resolve right eye scene.camera_pos + Direct AgX blue, got {l1:?}"
        );

        // Verify Naga compiles zero-arg `fs_main()`, `@builtin(position)` `vs_main`,
        // full `VertIn` + `@location(0..2)` parameter lists, and `GpuBlendMode::Additive`
        // in multiview + Direct mode.
        let stand_in_wgsl = r#"
struct RelicScene {
    view_proj: mat4x4<f32>, view: mat4x4<f32>, proj: mat4x4<f32>,
    camera_pos: vec4<f32>, fog_color: vec4<f32>, fog_params: vec4<f32>, time: vec4<f32>,
};
@group(0) @binding(0) var<uniform> scene: RelicScene;
struct VertIn { @location(0) pos: vec3<f32>, @location(1) normal_oct: vec2<f32>, @location(2) uv: vec2<f32> };
@vertex
fn vs_main(v: VertIn) -> @builtin(position) vec4<f32> { return scene.view_proj * vec4<f32>(v.pos, 1.0); }
@fragment
fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
"#;
        let additive_key = crate::mesh::MeshPipelineKey {
            blend: GpuBlendMode::Additive,
            depth_write: false,
            double_sided: true,
            ..Default::default()
        };
        let extra_calls = [
            ShaderDrawCall::full(7, &quad, stand_in_wgsl),
            ShaderDrawCall::fragment(
                7,
                &quad,
                "@fragment fn fs_main(in: VertOut) -> @location(0) vec4<f32> { return vec4<f32>(scene.proj[1][1] * 0.1, 0.0, 0.0, 1.0); }",
            )
            .with_key(additive_key),
        ];
        shader_pass.prepare_stereo_lit_with(
            &gpu.device,
            &mut uploader,
            &left_scene,
            Some(&right_scene),
            Some(0.5),
            &extra_calls,
            2,
            &lit,
            [w as f32, h as f32],
        );
        assert_eq!(shader_pass.prepared_count(), 2);

        // End-to-end Renderer::can_encode_stereo_multiview + encode_stereo_multiview_into with
        // fragment-only Mesh::from_shader.
        #[cfg(feature = "xr")]
        {
            use relic_core::{Mesh, PlaneGeometry, Scene, ShaderMaterial};
            let mut scene = Scene::new().with_background(0x000000);
            scene.add_mesh(
                Mesh::from_shader(
                    PlaneGeometry::new(20.0, 20.0),
                    ShaderMaterial::from_fragment(
                        r#"
@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    if (scene.camera_pos.x < 0.0) {
        return vec4<f32>(0.0, 2.0, 0.0, 1.0);
    }
    return vec4<f32>(2.0, 2.0, 0.0, 1.0);
}
"#,
                    )
                    .with_double_sided(true),
                )
                .with_rotation(Quat::from_rotation_x(1.570_796_4)),
            );
            let mut renderer = crate::Renderer::new(&gpu.device, formats);
            renderer.set_direct_exposure(0.5);
            assert!(
                renderer.can_encode_stereo_multiview(&gpu.device, &scene),
                "Renderer::can_encode_stereo_multiview must accept scenes with ShaderMaterial meshes"
            );
            let views = relic_core::XrStereoViews::from_head_pose(
                relic_core::XrPose::from_position(Vec3::new(0.0, 0.0, 3.0)),
                0.5,
                1.0,
                w as f32 / h as f32,
            );
            let attachments = crate::StereoMultiviewAttachments::new(&gpu.device, w, h, formats);
            let mut mv_enc = gpu.device.create_command_encoder(&Default::default());
            renderer.encode_stereo_multiview_into(
                &gpu.device,
                &gpu.queue,
                &mut mv_enc,
                &scene,
                &views,
                attachments.target(&color_view),
            );
            gpu.queue.submit([mv_enc.finish()]);
            let [eye0, eye1] = read_multiview_layers(&gpu, &color_tex, w, h);
            let e0 = [eye0[center], eye0[center + 1], eye0[center + 2]];
            let e1 = [eye1[center], eye1[center + 1], eye1[center + 2]];
            assert!(
                e0[1] > 180 && e0[0] < 80,
                "Renderer multiview eye 0 must render green for left eye camera_pos.x < 0, got {e0:?}"
            );
            assert!(
                e1[0] > 180 && e1[1] > 180 && e1[2] < 80,
                "Renderer multiview eye 1 must render yellow for right eye camera_pos.x > 0, got {e1:?}"
            );
        }
    }
}
