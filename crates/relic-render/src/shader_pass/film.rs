//! The scene's [`relic_core::Film`] in custom shaders: the uniform block next to the caller's
//! own bindings, and how the wrapper around `fs_main` finds the world position to grade at.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use relic_core::Film;

use super::multiview::{VIEW_INDEX_PARAM, append_wgsl_param, next_token, skip_paren_group};
use super::{RelicScene, SHADER_PRELUDE_WGSL};
use crate::film::{FilmUniforms, prefixed_film_wgsl};

/// Binding of the film block in the pass's scene bind group.
pub(super) const FILM_BINDING: u32 = 4;

/// The film and what rebuilds a world position from a fragment (448 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(super) struct ShaderFilmUniforms {
    film: FilmUniforms,
    /// Clip → world matrix per eye.
    inv_view_proj: [[[f32; 4]; 4]; 2],
    /// `xy` reciprocal of the viewport's size in pixels.
    inv_viewport: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<ShaderFilmUniforms>() == 448);

impl ShaderFilmUniforms {
    /// The block for `film`; zeroed without one.
    pub(super) fn new(
        film: Option<&Film>,
        left: &RelicScene,
        right: Option<&RelicScene>,
        viewport: [f32; 2],
    ) -> Self {
        if film.is_none() {
            return Self::zeroed();
        }
        let inverse = |scene: &RelicScene| {
            Mat4::from_cols_array_2d(&scene.view_proj)
                .inverse()
                .to_cols_array_2d()
        };
        Self {
            film: FilmUniforms::new(film, Vec3::from_slice(&left.camera_pos[..3])),
            inv_view_proj: [inverse(left), inverse(right.unwrap_or(left))],
            inv_viewport: [
                1.0 / viewport[0].max(1.0),
                1.0 / viewport[1].max(1.0),
                0.0,
                0.0,
            ],
        }
    }
}

const FILM_BLOCK_WGSL: &str = r#"
struct _RelicFilmBlock {
    film: array<vec4<f32>, 19>,
    inv_view_proj: array<mat4x4<f32>, 2>,
    inv_viewport: vec4<f32>,
};
@group(0) @binding(4) var<uniform> _relic_film_block: _RelicFilmBlock;

// World position of the fragment at the `position` builtin `frag` in the eye `view`.
fn _relic_film_world(frag: vec4<f32>, view: u32) -> vec3<f32> {
    let uv = frag.xy * _relic_film_block.inv_viewport.xy;
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, frag.z, 1.0);
    let world = _relic_film_block.inv_view_proj[min(view, 1u)] * ndc;
    return world.xyz / world.w;
}
"#;

/// The film block and its functions. Every name starts with `_relic` or `_Relic`.
pub(super) fn film_block_wgsl() -> String {
    format!(
        "{FILM_BLOCK_WGSL}{}",
        prefixed_film_wgsl("_relic_", "_relic_film_block.film")
    )
}

/// Where the wrapper around a custom `fs_main` takes the world position from.
pub(super) enum WorldPosition {
    /// An expression of the fragment's parameters: the prelude's `VertOut::world_pos`.
    Interpolated(String),
    /// Rebuilt from this expression of the `position` builtin.
    Rebuilt(String),
    /// Rebuilt from a `position` builtin the wrapper has to ask for itself.
    RebuiltFromOwnParam,
}

impl WorldPosition {
    /// Looks through the parameters of `fs_main` in `src`.
    pub(super) fn find(src: &str, params: &str) -> Self {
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
    pub(super) fn expression(&self, outer_params: &mut String, multiview: bool) -> String {
        let frag = match self {
            Self::Interpolated(world_pos) => return world_pos.clone(),
            Self::Rebuilt(frag) => frag.as_str(),
            Self::RebuiltFromOwnParam => {
                *outer_params = append_wgsl_param(
                    outer_params,
                    "@builtin(position) _relic_frag_pos: vec4<f32>",
                );
                "_relic_frag_pos"
            }
        };
        if !multiview {
            return format!("_relic_film_world({frag}, 0u)");
        }
        let own = params_of(outer_params)
            .find(|param| param.attrs.contains(&("builtin", "view_index")))
            .map(|param| param.name.to_owned());
        let view = own.unwrap_or_else(|| {
            *outer_params = append_wgsl_param(outer_params, VIEW_INDEX_PARAM);
            "_relic_view_idx".to_owned()
        });
        format!("_relic_film_world({frag}, {view})")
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
pub(super) fn find_struct_member<'a>(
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
