//! A project's own WGSL that recolours everything a [`Renderer`] draws: [`ColorHook`].
//!
//! It has two halves, and one alone does nothing: the code on the renderer
//! ([`Renderer::set_color_hook`]) and the values on the scene
//! ([`relic_core::Scene::color_hook`]).
//!
//! ```no_run
//! use relic_core::{ColorHookValues, Scene};
//! use relic_render::{ColorHook, ColorHookError, Renderer};
//!
//! // Fades colour out with height: values[0].x is where it is gone.
//! const FADE: &str = "
//! fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> {
//!     let kept = clamp(1.0 - at.y / color_hook_data.values[0].x, 0.0, 1.0);
//!     return mix(vec3<f32>(dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722))), rgb, kept);
//! }";
//!
//! fn install(renderer: &mut Renderer, scene: &mut Scene) -> Result<(), ColorHookError> {
//!     renderer.set_color_hook(Some(ColorHook::new(FADE)?));
//!     scene.set_color_hook_values(Some(ColorHookValues::new([[20.0, 0.0, 0.0, 0.0]])));
//!     Ok(())
//! }
//! ```
//!
//! [`Renderer`]: crate::Renderer
//! [`Renderer::set_color_hook`]: crate::Renderer::set_color_hook

use std::fmt;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use relic_core::{Camera, ColorHookValues};

use crate::context::uniform_entry;
use crate::wgsl_tokens::{next_token, tokens};

/// `@binding` of [`ColorHookData`], in whichever group a pass has it.
const BINDING: u32 = 15;

/// What the engine declares for the project's code, but for the binding attributes.
const DATA_WGSL: &str = "
struct ColorHookData {
    eye: vec4<f32>,
    inv_viewport: vec4<f32>,
    inv_view_proj: array<mat4x4<f32>, 2>,
    values: array<vec4<f32>, 32>,
};
";

/// What the engine's shaders call. Every function returns its input for a scene without values.
const WRAPPERS_WGSL: &str = "
fn _relic_hook_grade(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> {
    if (color_hook_data.eye.w == 0.0) { return rgb; }
    return color_hook(rgb, at);
}
fn _relic_hook(rgb: vec3<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    return _relic_hook_grade(rgb, _relic_hook_at(world_pos));
}
fn _relic_hook_filter(f: vec3<f32>, at: vec4<f32>) -> vec3<f32> {
    if (color_hook_data.eye.w == 0.0) { return f; }
    return color_hook(f, at) / max(color_hook(vec3<f32>(1.0), at), vec3<f32>(1e-4));
}
fn _relic_hook_sky(rgb: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
    return _relic_hook(rgb, color_hook_data.eye.xyz + dir * 1e6);
}
fn _relic_hook_veil(rgb: vec3<f32>, cover: f32, dir: vec3<f32>) -> vec3<f32> {
    if (color_hook_data.eye.w == 0.0) { return rgb; }
    let c = max(cover, 1e-3);
    return _relic_hook_sky(rgb / c, dir) * c;
}
";

/// `_relic_hook_at` for a project that has its own `color_hook_at`.
const PROJECT_AT_WGSL: &str = "
fn _relic_hook_at(world_pos: vec3<f32>) -> vec4<f32> {
    if (color_hook_data.eye.w == 0.0) { return vec4<f32>(world_pos, 1.0); }
    return color_hook_at(world_pos);
}
";
/// `_relic_hook_at` for one that has none.
const DEFAULT_AT_WGSL: &str = "
fn _relic_hook_at(world_pos: vec3<f32>) -> vec4<f32> {
    return vec4<f32>(world_pos, 1.0);
}
";

/// Calls every wrapper from both stages that a pass may call them from.
#[cfg(not(target_arch = "wasm32"))]
const CHECK_WGSL: &str = "
fn _relic_hook_check(p: vec3<f32>) -> vec4<f32> {
    let at = _relic_hook_at(p);
    let rgb = _relic_hook(p, p) + _relic_hook_filter(p, at) + _relic_hook_veil(p, 0.5, p);
    return vec4<f32>(rgb, 1.0);
}
@vertex fn _relic_hook_check_vs(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> {
    return _relic_hook_check(p);
}
@fragment fn _relic_hook_check_fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    return _relic_hook_check(p.xyz);
}
";

/// WGSL that recolours everything a [`crate::Renderer`] draws, from its colour and world position.
///
/// The code has one function that must be there and one that may be:
///
/// ```wgsl
/// // The new colour. `rgb` is linear, before exposure and tone mapping.
/// fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> { .. }
/// // What `color_hook` needs to know about a place, worked out once per pixel. Without it `at` is
/// // `vec4(world_pos, 1.0)`.
/// fn color_hook_at(world_pos: vec3<f32>) -> vec4<f32> { .. }
/// ```
///
/// Both may read what the engine declares:
///
/// ```wgsl
/// struct ColorHookData {
///     eye: vec4<f32>,                       // xyz: the view position
///     inv_viewport: vec4<f32>,              // xy: 1 / size of the view in pixels
///     inv_view_proj: array<mat4x4<f32>, 2>, // clip to world, per eye
///     values: array<vec4<f32>, 32>,         // relic_core::ColorHookValues
/// };
/// var<uniform> color_hook_data: ColorHookData;
/// ```
///
/// # Rules
///
/// - **Scale light, do not add it.** Parts of one pixel are recoloured separately and then summed
///   (decals, water, additive layers), so black has to stay black.
/// - Every name at module scope starts with `color_hook` or `ColorHook`. `color_hook_data` and
///   `ColorHookData` are taken.
/// - No attributes (`@`), textures, derivatives, `discard`, `enable`, `requires`, `diagnostic` or
///   `override`: some passes call the hook in the vertex stage.
/// - The sky and the background count as `1e6` world units away.
/// - When both eyes are drawn in one pass, `eye` is the left one, so that a pattern fixed to the
///   world is the same in both. With one pass per eye it is that eye.
///
/// # What it does not reach
///
/// - Light shafts, lens flares, froxel fog, rain, selection outlines, and the light that
///   screen-space global illumination, Radiance Cascades and subsurface scattering spread keep
///   their colour. So does the colour a view is cleared to ([`relic_core::Scene::clear_color`]) and light baked from an
///   atmosphere.
/// - The picture of a cube camera or a render target is recoloured when it is taken, and again as
///   part of the surface that shows it.
/// - New values restart temporal anti-aliasing and redraw kept reflections. They do not redraw a
///   view with [`relic_core::RefreshPolicy::Once`], and those of a scene inside a render target
///   have to be announced with [`crate::EffectComposer::note_taa_content_changed`].
/// - Neighbouring pixels cannot be read: that takes a [`crate::RenderPassHook`].
///
/// The [module](self) has an example.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColorHook {
    source: Arc<str>,
    /// Whether the project wrote `color_hook_at`.
    has_at: bool,
}

/// Why [`ColorHook::new`] refused some WGSL.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ColorHookError {
    /// There is no `fn color_hook`.
    MissingFunction,
    /// This name at module scope starts with neither `color_hook` nor `ColorHook`, or the engine
    /// has taken it.
    ForeignName(String),
    /// The code uses this word or character, which does not work in every pass.
    Forbidden(String),
    /// The code does not compile, with the compiler's message (native builds only).
    Invalid(String),
}

impl fmt::Display for ColorHookError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingFunction => write!(f, "the colour hook has no `fn color_hook`"),
            Self::ForeignName(name) => write!(
                f,
                "`{name}` in the colour hook must start with `color_hook` or `ColorHook` and must \
                 not be a name of the engine"
            ),
            Self::Forbidden(word) => write!(f, "a colour hook must not use `{word}`"),
            Self::Invalid(message) => write!(f, "the colour hook does not compile: {message}"),
        }
    }
}

impl std::error::Error for ColorHookError {}

/// Whether some pass could not compile or bind code that contains `word`.
fn is_forbidden(word: &str) -> bool {
    matches!(
        word,
        "@" | "enable" | "requires" | "diagnostic" | "override" | "discard" | "workgroup"
    ) || ["texture", "dpdx", "dpdy", "fwidth", "_relic"]
        .iter()
        .any(|prefix| word.starts_with(prefix))
}

/// The name that a declaration gives, from its keyword at module scope.
fn declared_name(source: &str, keyword_end: usize) -> Option<&str> {
    let mut token = next_token(source, keyword_end)?;
    // `var<private> name`
    if token.text == "<" {
        while token.text != ">" {
            token = next_token(source, token.span.end)?;
        }
        token = next_token(source, token.span.end)?;
    }
    Some(token.text)
}

impl ColorHook {
    /// Checks `wgsl` against the rules above. Native builds also compile it; in a browser the
    /// device reports what is wrong with code that follows the rules, so try a new hook there
    /// once.
    ///
    /// # Errors
    ///
    /// The first rule that `wgsl` breaks.
    pub fn new(wgsl: impl Into<Arc<str>>) -> Result<Self, ColorHookError> {
        let source = wgsl.into();
        let (mut has_hook, mut has_at) = (false, false);
        let mut depth = 0_u32;
        for token in tokens(&source) {
            if is_forbidden(token.text) {
                return Err(ColorHookError::Forbidden(token.text.to_owned()));
            }
            match token.text {
                "{" => depth += 1,
                "}" => depth = depth.saturating_sub(1),
                "fn" | "struct" | "alias" | "const" | "var" if depth == 0 => {
                    let name = declared_name(&source, token.span.end).unwrap_or_default();
                    let ours = name.starts_with("color_hook") || name.starts_with("ColorHook");
                    if !ours || matches!(name, "color_hook_data" | "ColorHookData") {
                        return Err(ColorHookError::ForeignName(name.to_owned()));
                    }
                    has_hook |= token.text == "fn" && name == "color_hook";
                    has_at |= token.text == "fn" && name == "color_hook_at";
                }
                _ => {}
            }
        }
        if !has_hook {
            return Err(ColorHookError::MissingFunction);
        }
        let hook = Self { source, has_at };
        #[cfg(not(target_arch = "wasm32"))]
        hook.validate()?;
        Ok(hook)
    }

    /// The project's WGSL.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Compiles the code with everything it may be called from. The project's code comes first, so
    /// that the lines in a message are its own.
    #[cfg(not(target_arch = "wasm32"))]
    fn validate(&self) -> Result<(), ColorHookError> {
        use wgpu::naga::front::wgsl;
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        let mut source = format!("{}\n", self.source);
        self.push_engine_wgsl(0, &mut source);
        source.push_str(CHECK_WGSL);
        let module = wgsl::parse_str(&source)
            .map_err(|e| ColorHookError::Invalid(e.emit_to_string(&source)))?;
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .map_err(|e| ColorHookError::Invalid(e.emit_to_string(&source)))?;
        Ok(())
    }

    fn push_engine_wgsl(&self, group: u32, out: &mut String) {
        out.push_str(DATA_WGSL);
        out.push_str(&format!(
            "@group({group}) @binding({BINDING}) var<uniform> color_hook_data: ColorHookData;\n"
        ));
        out.push_str(if self.has_at {
            PROJECT_AT_WGSL
        } else {
            DEFAULT_AT_WGSL
        });
        out.push_str(WRAPPERS_WGSL);
    }
}

/// The hook as one shader module gets it: the code, and the bind group that holds the block there.
/// [`crate::shader_module::create`] weaves the module and appends the block, the `_relic_hook*`
/// functions and the project's code.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HookShader<'a> {
    hook: &'a ColorHook,
    group: u32,
}

impl HookShader<'_> {
    /// Appends everything the woven lines of a module may call.
    pub(crate) fn append_to(self, module: &mut String) {
        self.hook.push_engine_wgsl(self.group, module);
        module.push_str(&self.hook.source);
        module.push('\n');
    }
}

/// The uniform block that a hooked shader reads.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct ColorHookData {
    /// View position, and `1.0` in `w` if the scene has values.
    eye: [f32; 4],
    inv_viewport: [f32; 4],
    /// Per eye, the inverse of the matrix that the view is drawn with, clip plane included.
    inv_view_proj: [[[f32; 4]; 4]; 2],
    values: [[f32; 4]; ColorHookValues::MAX],
}

impl ColorHookData {
    /// The block of one view, or of both eyes with a `right` camera.
    pub(crate) fn new(
        camera: &Camera,
        right: Option<&Camera>,
        viewport: [f32; 2],
        values: Option<&ColorHookValues>,
    ) -> Self {
        let inverse = |camera: &Camera| camera.view_proj().inverse().to_cols_array_2d();
        let left = inverse(camera);
        let mut all = [[0.0; 4]; ColorHookValues::MAX];
        for (slot, value) in all.iter_mut().zip(values.map_or(&[][..], |v| v.as_slice())) {
            *slot = *value;
        }
        let [x, y, z] = camera.eye.to_array();
        Self {
            eye: [x, y, z, if values.is_some() { 1.0 } else { 0.0 }],
            inv_viewport: [
                viewport[0].max(1.0).recip(),
                viewport[1].max(1.0).recip(),
                0.0,
                0.0,
            ],
            inv_view_proj: [left, right.map_or(left, inverse)],
            values: all,
        }
    }
}

fn layout_entry() -> wgpu::BindGroupLayoutEntry {
    uniform_entry(BINDING, wgpu::ShaderStages::VERTEX_FRAGMENT)
}

fn entry(buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding: BINDING,
        resource: buffer.as_entire_binding(),
    }
}

/// A renderer's colour hook as the passes use it. Cheap to clone.
///
/// Get it from [`crate::Renderer::color_hook_binding`] and hand it to the passes that you own and
/// draw in that renderer's scene pass.
#[derive(Clone, Debug)]
pub struct ColorHookBinding {
    hook: ColorHook,
    buffer: wgpu::Buffer,
    layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
}

impl ColorHookBinding {
    /// A zeroed block for `hook`, which leaves every colour alone until it is written.
    pub(crate) fn new(device: &wgpu::Device, hook: ColorHook) -> Self {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-color-hook-uniforms"),
            size: std::mem::size_of::<ColorHookData>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-color-hook-bgl"),
            entries: &[layout_entry()],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-color-hook-bg"),
            layout: &layout,
            entries: &[entry(&buffer)],
        });
        Self {
            hook,
            buffer,
            layout,
            bind_group,
        }
    }

    pub(crate) fn hook(&self) -> &ColorHook {
        &self.hook
    }

    /// Whether shaders made for `a` also serve `b`. Their bind groups may still differ.
    pub(crate) fn same_source(a: Option<&Self>, b: Option<&Self>) -> bool {
        a.map(Self::hook) == b.map(Self::hook)
    }

    /// Whether `other` is this binding, with the same uniform block.
    pub(crate) fn is(&self, other: &Self) -> bool {
        self.buffer == other.buffer
    }

    /// The hook for a module that has the block in `@group(group)`.
    pub(crate) fn shader(&self, group: u32) -> HookShader<'_> {
        HookShader {
            hook: &self.hook,
            group,
        }
    }

    /// The layout of a bind group that holds nothing but the block, for a pass that has no scene
    /// bind group of its own.
    pub(crate) fn layout(&self) -> &wgpu::BindGroupLayout {
        &self.layout
    }

    /// The group for [`Self::layout`].
    pub(crate) fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    /// `entries` of the layout of a pass's scene bind group, and with a hook the block's.
    pub(crate) fn with_layout_entry(
        hook: Option<&Self>,
        entries: &[wgpu::BindGroupLayoutEntry],
    ) -> Vec<wgpu::BindGroupLayoutEntry> {
        let mut entries = entries.to_vec();
        entries.extend(hook.map(|_| layout_entry()));
        entries
    }

    /// `entries` of a compute pass's bind group layout, and with a hook the block's visible to
    /// [`wgpu::ShaderStages::COMPUTE`].
    #[cfg(feature = "volumetric-fog")]
    pub(crate) fn with_compute_layout_entry(
        hook: Option<&Self>,
        entries: &[wgpu::BindGroupLayoutEntry],
    ) -> Vec<wgpu::BindGroupLayoutEntry> {
        let mut entries = entries.to_vec();
        entries.extend(hook.map(|_| uniform_entry(BINDING, wgpu::ShaderStages::COMPUTE)));
        entries
    }

    /// `entries` of a pass's scene bind group, and with a hook the block's.
    pub(crate) fn with_entry<'a>(
        hook: Option<&'a Self>,
        entries: &[wgpu::BindGroupEntry<'a>],
    ) -> Vec<wgpu::BindGroupEntry<'a>> {
        let mut entries = entries.to_vec();
        entries.extend(hook.map(|hook| entry(&hook.buffer)));
        entries
    }

    pub(crate) fn write_with(
        &self,
        uploader: &mut crate::upload::BufferUploader<'_>,
        data: &ColorHookData,
    ) {
        uploader.write_buffer(&self.buffer, 0, bytemuck::bytes_of(data));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLAIN: &str = "fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> { return rgb; }";

    fn error(wgsl: &str) -> ColorHookError {
        ColorHook::new(wgsl).expect_err(wgsl)
    }

    #[test]
    fn a_hook_may_use_values_helpers_and_its_own_at() {
        let hook = ColorHook::new(PLAIN).expect("a hook without color_hook_at");
        assert!(!hook.has_at);
        assert_eq!(hook.source(), PLAIN);
        let hook = ColorHook::new(
            "// texture, @ and discard are fine in a comment.
            const color_hook_luma = vec3<f32>(0.2, 0.7, 0.1);
            struct ColorHookMine { kept: f32 };
            fn color_hook_at(p: vec3<f32>) -> vec4<f32> {
                var mine: ColorHookMine;
                mine.kept = distance(p, color_hook_data.eye.xyz) * color_hook_data.values[31].w;
                return color_hook_data.inv_view_proj[1] * vec4<f32>(p.xy, mine.kept, 1.0);
            }
            fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> {
                return vec3<f32>(dot(rgb, color_hook_luma)) * at.w;
            }",
        );
        assert!(hook.expect("a hook with everything").has_at);
    }

    #[test]
    fn each_broken_rule_has_its_error() {
        assert_eq!(error(""), ColorHookError::MissingFunction);
        assert_eq!(
            error("fn color_hook_at(p: vec3<f32>) -> vec4<f32> { return vec4<f32>(p, 1.0); }"),
            ColorHookError::MissingFunction
        );
        for (code, name) in [
            ("fn luma(c: vec3<f32>) -> f32 { return c.x; }", "luma"),
            ("const GREY = 1.0;", "GREY"),
            ("var<private> seen: f32;", "seen"),
            ("struct ColorHookData { a: f32 };", "ColorHookData"),
            ("const color_hook_data = 1.0;", "color_hook_data"),
        ] {
            let wgsl = format!("{PLAIN}\n{code}");
            assert_eq!(error(&wgsl), ColorHookError::ForeignName(name.to_owned()));
        }
        for (code, word) in [
            ("enable f16;", "enable"),
            ("override color_hook_x: f32;", "override"),
            ("@group(0) @binding(0) var<uniform> color_hook_x: f32;", "@"),
            ("fn color_hook_x() { discard; }", "discard"),
            ("fn color_hook_x(x: f32) -> f32 { return dpdx(x); }", "dpdx"),
            (
                "fn color_hook_x(x: f32) -> f32 { return fwidth(x); }",
                "fwidth",
            ),
            ("var color_hook_x: texture_2d<f32>;", "texture_2d"),
            ("fn color_hook_x() { _relic_hook_at(); }", "_relic_hook_at"),
        ] {
            let wgsl = format!("{PLAIN}\n{code}");
            assert_eq!(error(&wgsl), ColorHookError::Forbidden(word.to_owned()));
        }
        let wrong_type = "fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> { return at; }";
        let wrong_signature = "fn color_hook(rgb: vec3<f32>) -> vec3<f32> { return rgb; }";
        for wgsl in [wrong_type, wrong_signature, "fn color_hook("] {
            let error = error(wgsl);
            assert!(
                matches!(&error, ColorHookError::Invalid(m) if !m.is_empty()),
                "{error}"
            );
        }
    }

    #[test]
    fn the_block_has_the_size_and_the_flag_that_the_shaders_read() {
        assert_eq!(std::mem::size_of::<ColorHookData>(), 672);
        let camera = relic_core::PerspectiveCamera::new(0.8, 1.0, 0.1, 10.0)
            .look_at(glam::Vec3::Z, glam::Vec3::ZERO)
            .into_camera();
        let values = ColorHookValues::new([[1.0, 2.0, 3.0, 4.0]]);
        let block = ColorHookData::new(&camera, None, [200.0, 0.0], Some(&values));
        assert_eq!(block.eye[3], 1.0);
        assert_eq!(block.inv_viewport, [0.005, 1.0, 0.0, 0.0]);
        assert_eq!(block.values[0], [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(block.values[1], [0.0; 4]);
        assert_eq!(block.inv_view_proj[0], block.inv_view_proj[1]);
        let block =
            ColorHookData::new(&camera, None, [200.0, 100.0], Some(&ColorHookValues::EMPTY));
        assert_eq!(block.eye[3], 1.0, "a hook without values is on");
        let block = ColorHookData::new(&camera, None, [200.0, 100.0], None);
        assert_eq!(block.eye[3], 0.0);
    }
}
