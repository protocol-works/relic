//! The renderer's [`crate::ColorHook`] in custom shaders: a wrapper around `fs_main` that recolours
//! what it returns, and how that wrapper finds the world position to do it at.

use super::SHADER_PRELUDE_WGSL;
use super::multiview::{
    EntryFnSpan, VIEW_INDEX_PARAM, append_wgsl_param, find_entry_fn, is_zero_literal,
    skip_paren_group, strip_fn_params, strip_leading_wgsl_attrs,
};
use crate::wgsl_tokens::next_token;

/// World position of the fragment at the `position` builtin `frag` in the eye `view`.
const HOOK_WORLD_WGSL: &str = "
fn _relic_hook_world(frag: vec4<f32>, view: u32) -> vec3<f32> {
    let uv = frag.xy * color_hook_data.inv_viewport.xy;
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, frag.z, 1.0);
    let world = color_hook_data.inv_view_proj[min(view, 1u)] * ndc;
    return world.xyz / world.w;
}
";

/// Wraps the fragment entry point `fs_main` of the complete module `src`, so that a custom shader
/// is recoloured with the rest of the scene and never has to know about it. The shader's own
/// `fs_main` stays as it is under another name.
///
/// Returns `src` if there is no `fs_main` that returns a `vec4<f32>`, bare or as the member of a
/// struct at `@location(0)`: there is no colour to change then.
pub(super) fn hook_fs_main(src: &str, multiview: bool) -> String {
    wrap(src, multiview).unwrap_or_else(|| src.to_owned())
}

fn wrap(src: &str, multiview: bool) -> Option<String> {
    let entry = find_entry_fn(src, "fragment", "fs_main")?;
    let EntryFnSpan {
        attr_start,
        params_open,
        params_close,
        body_open,
        ..
    } = entry;
    let params = &src[params_open + 1..params_close];
    let entry_ret = src[entry.arrow_end?..body_open].trim();
    let ret = strip_leading_wgsl_attrs(entry_ret).trim();
    let colour = FragmentReturn::of(src, ret)?;

    // `@diagnostic` belongs to the body that needs it, `@early_depth_test` to the entry point.
    let attrs = src[entry.extra_attrs].trim();
    let (body_attrs, entry_attrs) = if attrs.contains("early_depth_test") {
        ("", attrs)
    } else {
        (attrs, "")
    };
    let (body_params, args) = strip_fn_params(params);
    let mut entry_params = params.trim().to_owned();
    let world_pos = WorldPosition::find(src, params).expression(&mut entry_params, multiview);
    let hooked =
        |colour: &str| format!("vec4<f32>(_relic_hook({colour}.rgb, {world_pos}), {colour}.a)");
    let recolour = match colour {
        FragmentReturn::Color => format!("return {};", hooked("_relic_hook_raw")),
        FragmentReturn::Member(member) => {
            let member = format!("_relic_hook_raw.{member}");
            format!(
                "{member} = {};\n    return _relic_hook_raw;",
                hooked(&member)
            )
        }
    };
    let (before, body) = (&src[..attr_start], &src[body_open..]);
    Some(format!(
        "{before}{body_attrs} fn _relic_unhooked_fs_main({body_params}) -> {ret} {body}
{HOOK_WORLD_WGSL}
@fragment {entry_attrs}
fn fs_main({entry_params}) -> {entry_ret} {{
    var _relic_hook_raw = _relic_unhooked_fs_main({args});
    {recolour}
}}
"
    ))
}

/// Where the colour is in what a fragment entry point returns.
pub(super) enum FragmentReturn<'a> {
    /// It is a bare `vec4<f32>`.
    Color,
    /// This member of a struct is the `vec4<f32>` at `@location(0)`.
    Member(&'a str),
}

impl<'a> FragmentReturn<'a> {
    /// `None` when `ret`, the return type without its attributes, is neither.
    pub(super) fn of(src: &'a str, ret: &str) -> Option<Self> {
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

/// Where the wrapper around a custom `fs_main` takes the world position from.
enum WorldPosition {
    /// An expression of the fragment's parameters: the prelude's `VertOut::world_pos`.
    Interpolated(String),
    /// Rebuilt from this expression of the `position` builtin.
    Rebuilt(String),
    /// Rebuilt from a `position` builtin the wrapper has to ask for itself.
    RebuiltFromOwnParam,
}

impl WorldPosition {
    /// Looks through the parameters of `fs_main` in `src`.
    fn find(src: &str, params: &str) -> Self {
        // The prelude's vertex stage is known to write the world position; one of the caller's
        // may put anything in a member of that name.
        if src.starts_with(SHADER_PRELUDE_WGSL)
            && let Some(param) = params_of(params).find(|param| param.ty == "VertOut")
        {
            return Self::Interpolated(format!("{}.world_pos", param.name));
        }
        for param in params_of(params) {
            if param.attrs.contains(&("builtin", "position")) {
                return Self::Rebuilt(param.name.to_owned());
            }
            if let Some((member, _)) =
                find_struct_member(src, param.ty, "builtin", |arg| arg == "position")
            {
                return Self::Rebuilt(format!("{}.{member}", param.name));
            }
        }
        Self::RebuiltFromOwnParam
    }

    /// The WGSL expression of the world position in the wrapper, whose parameter list
    /// `outer_params` gains the builtins it still needs.
    fn expression(&self, outer_params: &mut String, multiview: bool) -> String {
        let frag = match self {
            Self::Interpolated(world_pos) => return world_pos.clone(),
            Self::Rebuilt(frag) => frag.as_str(),
            Self::RebuiltFromOwnParam => {
                *outer_params = append_wgsl_param(
                    outer_params,
                    "@builtin(position) _relic_hook_frag: vec4<f32>",
                );
                "_relic_hook_frag"
            }
        };
        if !multiview {
            return format!("_relic_hook_world({frag}, 0u)");
        }
        let own = params_of(outer_params)
            .find(|param| param.attrs.contains(&("builtin", "view_index")))
            .map(|param| param.name.to_owned());
        let view = own.unwrap_or_else(|| {
            *outer_params = append_wgsl_param(outer_params, VIEW_INDEX_PARAM);
            "_relic_view_idx".to_owned()
        });
        format!("_relic_hook_world({frag}, {view})")
    }
}

/// One `@attr(arg) name: Type` of a parameter list or a struct body.
struct Field<'a> {
    /// Attribute names with their argument (empty without one).
    attrs: Vec<(&'a str, &'a str)>,
    name: &'a str,
    ty: &'a str,
}

/// Splits `text`, a parameter list or the inside of a struct's braces, into its fields.
fn params_of(text: &str) -> impl Iterator<Item = Field<'_>> {
    let mut pos = 0;
    std::iter::from_fn(move || {
        let mut attrs = Vec::new();
        let name = loop {
            let tok = next_token(text, pos)?;
            pos = tok.span.end;
            if tok.text == "@" {
                let attr = next_token(text, pos)?;
                pos = attr.span.end;
                let mut arg = "";
                if let Some(open) = next_token(text, pos)
                    && open.text == "("
                {
                    let close = skip_paren_group(text, open.span.end)?;
                    arg = text[open.span.end..close.start].trim();
                    pos = close.end;
                }
                attrs.push((attr.text, arg));
            } else if tok.text != "," {
                break tok.text;
            }
        };
        let colon = next_token(text, pos)?;
        pos = colon.span.end;
        let first = next_token(text, pos)?;
        let start = first.span.start;
        let mut end = start;
        let mut depth = 0_i32;
        while let Some(tok) = next_token(text, pos) {
            match tok.text {
                "<" | "(" => depth += 1,
                ">" | ")" => depth -= 1,
                "," if depth <= 0 => break,
                _ => {}
            }
            pos = tok.span.end;
            end = pos;
        }
        Some(Field {
            attrs,
            name,
            ty: &text[start..end],
        })
    })
}

/// The name and type of the member of `struct {name}` in `src` that carries the attribute `attr`
/// with an argument `accept` takes.
fn find_struct_member<'a>(
    src: &'a str,
    name: &str,
    attr: &str,
    accept: impl Fn(&str) -> bool,
) -> Option<(&'a str, &'a str)> {
    let mut pos = 0;
    loop {
        let tok = next_token(src, pos)?;
        pos = tok.span.end;
        if tok.text != "struct" {
            continue;
        }
        let struct_name = next_token(src, pos)?;
        let open = next_token(src, struct_name.span.end)?;
        pos = open.span.end;
        if struct_name.text != name || open.text != "{" {
            continue;
        }
        let mut end = pos;
        while let Some(tok) = next_token(src, end)
            && tok.text != "}"
        {
            end = tok.span.end;
        }
        return params_of(&src[pos..end])
            .find(|field| field.attrs.iter().any(|(n, arg)| *n == attr && accept(arg)))
            .map(|field| (field.name, field.ty));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_world_position_is_the_one_that_costs_least() {
        let fs_main = "@fragment fn fs_main(in: VertOut) -> @location(0) vec4f { return vec4f(); }";
        let prelude = format!("{SHADER_PRELUDE_WGSL}\n{fs_main}");
        let interpolated = hook_fs_main(&prelude, true);
        assert!(interpolated.contains("_relic_hook(_relic_hook_raw.rgb, in.world_pos)"));
        assert!(!interpolated.contains("view_index"));

        // The same struct, but written by a vertex stage that the engine does not know.
        let own = format!("struct VertOut {{ @builtin(position) at: vec4<f32> }};\n{fs_main}");
        assert!(hook_fs_main(&own, false).contains("_relic_hook_world(in.at, 0u)"));
        assert!(hook_fs_main(&own, true).contains("_relic_hook_world(in.at, _relic_view_idx)"));

        let nothing = "@fragment fn fs_main() -> @location(0) vec4f { return vec4f(); }";
        assert!(hook_fs_main(nothing, false).contains(
            "fn fs_main(@builtin(position) _relic_hook_frag: vec4<f32>) -> @location(0) vec4f"
        ));

        let eye = "@fragment fn fs_main(@builtin(view_index) eye: u32) -> @location(0) vec4f \
                   { return vec4f(); }";
        let hooked = hook_fs_main(eye, true);
        assert!(hooked.contains("_relic_hook_world(_relic_hook_frag, eye)"));
        assert_eq!(hooked.matches("@builtin(view_index)").count(), 1);
    }

    #[test]
    fn attributes_of_fs_main_stay_where_they_work() {
        let shader = |attr: &str| {
            let fs_main = "fn fs_main() -> @location(0) vec4f { return vec4f(); }";
            hook_fs_main(&format!("@fragment {attr} {fs_main}"), false)
        };
        let off = "@diagnostic(off, derivative_uniformity)";
        assert!(shader(off).contains(&format!("{off} fn _relic_unhooked_fs_main()")));
        let early = "@early_depth_test(force)";
        assert!(shader(early).contains(&format!("@fragment {early}\nfn fs_main(")));
    }

    #[test]
    fn a_shader_without_a_colour_stays_as_it_is() {
        for wgsl in [
            "@fragment fn fs_main() -> @location(0) u32 { return 1u; }",
            "@fragment fn fs_main() { }",
            "@fragment fn other() -> @location(0) vec4<f32> { return vec4<f32>(); }",
            "struct Out { @builtin(frag_depth) d: f32 }; @fragment fn fs_main() -> Out { }",
        ] {
            assert_eq!(hook_fs_main(wgsl, true), wgsl);
        }
    }
}
