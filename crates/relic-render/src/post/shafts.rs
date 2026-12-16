//! Volumetric light shafts ([`LightShaftConfig`]): a ray march from the camera through a uniform
//! haze that samples the shadow maps of the scene's shadow-casting lights, so light passing an
//! occluder with gaps forms visible beams.
//!
//! The march runs at half resolution with a dithered start offset per pixel, is smoothed by a
//! depth-aware separable blur, and is added to the HDR color through a depth-aware upsample.

use bytemuck::{Pod, Zeroable};

use super::HDR_COLOR_FORMAT;
use super::stage::{
    Attachment, StageCx, buffer_entry, depth_entry, fullscreen_pass, fullscreen_pipeline,
    fullscreen_shader, sampler_bind, uniform_buffer, view_entry,
};
use crate::context::uniform_entry;
use crate::mesh::{GpuLight, SceneLighting};
use crate::shadow::{GpuShadowSlot, MAX_SHADOW_MAPS};
use crate::texture::sampled_texture_entry;

/// Maximum march steps per view ray of the light-shaft pass.
pub const MAX_LIGHT_SHAFT_STEPS: u32 = 64;

/// Maximum number of shadow-casting lights that form light shafts in one frame.
pub const MAX_LIGHT_SHAFT_LIGHTS: usize = 4;

/// Volumetric light-shaft settings for [`super::EffectComposer`].
///
/// Shafts come from lights that have a shadow map this frame: directional lights (single map or
/// cascades) and, with [`Self::spot_lights`], spot lights. A light without a shadow adds nothing,
/// and neither do point lights. [`crate::Renderer`] supplies the lights and shadow maps
/// automatically; standalone composers call
/// [`super::EffectComposer::set_light_shaft_sources`].
///
/// The haze is uniform and separate from [`relic_core::Fog`]: it adds scattered light on top of
/// the shaded scene and does not fade surfaces toward a fog color.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightShaftConfig {
    /// Whether the light-shaft march executes each frame.
    pub enabled: bool,
    /// Brightness multiplier of the scattered light (default `0.3`).
    pub intensity: f32,
    /// Haze density: fraction of light scattered per world unit (default `0.02`).
    pub density: f32,
    /// Longest distance marched along a view ray in world units (default `40.0`).
    pub max_distance: f32,
    /// March step count, clamped to `1..=`[`MAX_LIGHT_SHAFT_STEPS`] (default `24`).
    pub steps: u32,
    /// Forward-scattering bias in `-0.95..=0.95`: positive values brighten shafts seen looking
    /// toward the light, `0.0` scatters evenly (default `0.35`).
    pub anisotropy: f32,
    /// Whether shadow-casting spot lights form shafts as well (default `true`).
    pub spot_lights: bool,
}

impl Default for LightShaftConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl LightShaftConfig {
    /// Enabled light shafts with the default haze.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: true,
            intensity: 0.3,
            density: 0.02,
            max_distance: 40.0,
            steps: 24,
            anisotropy: 0.35,
            spot_lights: true,
        }
    }

    /// Default settings with the pass disabled.
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self::new().with_enabled(false)
    }

    /// Enables or disables light shafts.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the brightness multiplier of the scattered light.
    #[inline]
    #[must_use]
    pub const fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }

    /// Sets the haze density per world unit.
    #[inline]
    #[must_use]
    pub const fn with_density(mut self, density: f32) -> Self {
        self.density = density;
        self
    }

    /// Sets the longest marched distance in world units.
    #[inline]
    #[must_use]
    pub const fn with_max_distance(mut self, max_distance: f32) -> Self {
        self.max_distance = max_distance;
        self
    }

    /// Sets the march step count.
    #[inline]
    #[must_use]
    pub const fn with_steps(mut self, steps: u32) -> Self {
        self.steps = steps;
        self
    }

    /// Sets the forward-scattering bias (clamped to `-0.95..=0.95` on upload).
    #[inline]
    #[must_use]
    pub const fn with_anisotropy(mut self, anisotropy: f32) -> Self {
        self.anisotropy = anisotropy;
        self
    }

    /// Includes or excludes shadow-casting spot lights.
    #[inline]
    #[must_use]
    pub const fn with_spot_lights(mut self, spot_lights: bool) -> Self {
        self.spot_lights = spot_lights;
        self
    }

    /// Whether the pass would add any light.
    pub(super) fn active(&self) -> bool {
        self.enabled && self.intensity > 0.0 && self.density > 0.0 && self.max_distance > 0.0
    }
}

/// The shadow-casting lights of one frame and the shadow-atlas slots they render into.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightShaftLights {
    lights: [GpuLight; MAX_LIGHT_SHAFT_LIGHTS],
    count: usize,
    slots: [GpuShadowSlot; MAX_SHADOW_MAPS],
}

impl Default for LightShaftLights {
    fn default() -> Self {
        Self {
            lights: [GpuLight::zeroed(); MAX_LIGHT_SHAFT_LIGHTS],
            count: 0,
            slots: [GpuShadowSlot::zeroed(); MAX_SHADOW_MAPS],
        }
    }
}

impl LightShaftLights {
    /// Collects the first [`MAX_LIGHT_SHAFT_LIGHTS`] directional and spot lights of `lighting`
    /// that own a shadow slot, together with every shadow slot.
    pub fn from_lighting(lighting: &SceneLighting) -> Self {
        let mut out = Self {
            slots: lighting.shadows,
            ..Self::default()
        };
        let slot_count = lighting.shadow_count as usize;
        let casters = lighting.lights.iter().filter(|l| {
            let kind = l.pos_kind[3];
            let shaft_kind = kind < 0.5 || (kind - 2.0).abs() < 0.25;
            let slot = l.spot_shadow[2];
            shaft_kind && l.color_intensity[3] > 0.0 && slot > -0.25 && (slot as usize) < slot_count
        });
        for light in casters.take(MAX_LIGHT_SHAFT_LIGHTS) {
            out.lights[out.count] = *light;
            out.count += 1;
        }
        out
    }

    /// Lights that form shafts, leaving out spot lights unless `spot_lights` is set.
    fn selected(&self, spot_lights: bool) -> impl Iterator<Item = &GpuLight> {
        self.lights[..self.count]
            .iter()
            .filter(move |l| spot_lights || l.pos_kind[3] < 0.5)
    }

    /// Whether any light would form shafts.
    pub(super) fn any(&self, spot_lights: bool) -> bool {
        self.selected(spot_lights).next().is_some()
    }
}

/// Everything the light-shaft pass reads besides the scene depth: the shadow atlas, its
/// comparison sampler, and the lights casting into it.
#[derive(Clone, Debug)]
pub struct LightShaftSources {
    atlas: wgpu::TextureView,
    sampler: wgpu::Sampler,
    lights: LightShaftLights,
}

impl LightShaftSources {
    /// Pairs `lights` with the depth `atlas` their shadow slots address and a comparison
    /// `sampler` (`LessEqual`), such as [`crate::ShadowAtlas::view`] and
    /// [`crate::ShadowAtlas::sampler`].
    pub fn new(atlas: wgpu::TextureView, sampler: wgpu::Sampler, lights: LightShaftLights) -> Self {
        Self {
            atlas,
            sampler,
            lights,
        }
    }

    pub(super) fn lights(&self) -> &LightShaftLights {
        &self.lights
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct ShaftUniforms {
    inv_view_proj: [[f32; 4]; 4],
    /// `[width, height, 1.0 / width, 1.0 / height]` of the full-resolution scene.
    viewport: [f32; 4],
    /// `[width, height, 1.0 / width, 1.0 / height]` of the half-resolution march target.
    half: [f32; 4],
    /// `[density, max_distance, steps, anisotropy]`.
    params: [f32; 4],
    /// `[intensity, light_count, 0.0, 0.0]`.
    params2: [f32; 4],
    /// Projection terms `[m22, m32, m23, m33]` that turn clip depth into view distance.
    depth_lin: [f32; 4],
    lights: [GpuLight; MAX_LIGHT_SHAFT_LIGHTS],
    shadows: [GpuShadowSlot; MAX_SHADOW_MAPS],
}

#[derive(Debug)]
struct ShaftPipelines {
    msaa: bool,
    march_bgl: wgpu::BindGroupLayout,
    march: wgpu::RenderPipeline,
    blur_bgl: wgpu::BindGroupLayout,
    blur_h: wgpu::RenderPipeline,
    blur_v: wgpu::RenderPipeline,
    composite_bgl: wgpu::BindGroupLayout,
    composite: wgpu::RenderPipeline,
}

#[derive(Debug)]
struct ShaftTargets {
    /// Half-resolution march output, and the destination of the vertical blur.
    march: Attachment,
    /// Half-resolution destination of the horizontal blur.
    blur: Attachment,
    /// Full-resolution HDR color with the shafts added.
    out: Attachment,
}

#[derive(Debug)]
struct ShaftBindGroups {
    /// The shadow atlas view the march bind group was built with.
    atlas: wgpu::TextureView,
    march: wgpu::BindGroup,
    blur_h: wgpu::BindGroup,
    blur_v: wgpu::BindGroup,
    composite: wgpu::BindGroup,
}

/// Lazy light-shaft stage writing a full-resolution HDR color target.
#[derive(Debug)]
pub(super) struct ShaftStage {
    ubo: wgpu::Buffer,
    pipelines: Option<ShaftPipelines>,
    targets: Option<ShaftTargets>,
    bind_groups: Option<ShaftBindGroups>,
}

impl ShaftStage {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        Self {
            ubo: uniform_buffer::<ShaftUniforms>(device, "relic-shafts-ub"),
            pipelines: None,
            targets: None,
            bind_groups: None,
        }
    }

    /// Allocates the targets and bind groups, returning the stage's output color view.
    pub(super) fn prepare(
        &mut self,
        cx: &StageCx<'_>,
        color: &wgpu::TextureView,
        sources: &LightShaftSources,
    ) -> wgpu::TextureView {
        if self.pipelines.as_ref().is_none_or(|p| p.msaa != cx.msaa) {
            self.pipelines = Some(Self::build_pipelines(cx.device, cx.msaa));
            self.bind_groups = None;
        }
        if cx.rebuild
            || self
                .bind_groups
                .as_ref()
                .is_some_and(|b| b.atlas != sources.atlas)
        {
            self.bind_groups = None;
        }
        let targets = self.targets.get_or_insert_with(|| {
            let (hw, hh) = (cx.width.div_ceil(2), cx.height.div_ceil(2));
            let half = |label| Attachment::new(cx.device, label, hw, hh, HDR_COLOR_FORMAT);
            ShaftTargets {
                march: half("relic-shafts-march"),
                blur: half("relic-shafts-blur"),
                out: Attachment::new(
                    cx.device,
                    "relic-shafts-color",
                    cx.width,
                    cx.height,
                    HDR_COLOR_FORMAT,
                ),
            }
        });
        if self.bind_groups.is_none()
            && let Some(pipes) = &self.pipelines
        {
            let group = |label, layout, entries: &[wgpu::BindGroupEntry<'_>]| {
                cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout,
                    entries,
                })
            };
            let (ubo, depth) = (buffer_entry(0, &self.ubo), view_entry(1, cx.depth));
            self.bind_groups = Some(ShaftBindGroups {
                atlas: sources.atlas.clone(),
                march: group(
                    "relic-shafts-march-bg",
                    &pipes.march_bgl,
                    &[
                        ubo.clone(),
                        depth.clone(),
                        view_entry(2, &sources.atlas),
                        sampler_bind(3, &sources.sampler),
                    ],
                ),
                blur_h: group(
                    "relic-shafts-blur-h-bg",
                    &pipes.blur_bgl,
                    &[
                        ubo.clone(),
                        depth.clone(),
                        view_entry(2, &targets.march.view),
                    ],
                ),
                blur_v: group(
                    "relic-shafts-blur-v-bg",
                    &pipes.blur_bgl,
                    &[
                        ubo.clone(),
                        depth.clone(),
                        view_entry(2, &targets.blur.view),
                    ],
                ),
                composite: group(
                    "relic-shafts-composite-bg",
                    &pipes.composite_bgl,
                    &[
                        ubo,
                        depth,
                        view_entry(2, &targets.march.view),
                        view_entry(3, color),
                    ],
                ),
            });
        }
        targets.out.view.clone()
    }

    /// Records the march, both blur directions, and the composite.
    pub(super) fn encode(
        &self,
        cx: &StageCx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        cfg: &LightShaftConfig,
        sources: &LightShaftSources,
    ) {
        let (Some(pipes), Some(targets), Some(groups)) =
            (&self.pipelines, &self.targets, &self.bind_groups)
        else {
            return;
        };
        let proj = cx.camera.proj_matrix();
        let view_proj = proj * cx.camera.view_matrix();
        let mut lights = [GpuLight::zeroed(); MAX_LIGHT_SHAFT_LIGHTS];
        let mut count = 0;
        for light in sources.lights.selected(cfg.spot_lights) {
            lights[count] = *light;
            count += 1;
        }
        let (hw, hh) = (targets.march.width as f32, targets.march.height as f32);
        let uniforms = ShaftUniforms {
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            viewport: cx.viewport(),
            half: [hw, hh, 1.0 / hw, 1.0 / hh],
            params: [
                cfg.density.max(0.0),
                cfg.max_distance.max(1e-3),
                cfg.steps.clamp(1, MAX_LIGHT_SHAFT_STEPS) as f32,
                cfg.anisotropy.clamp(-0.95, 0.95),
            ],
            params2: [cfg.intensity.max(0.0), count as f32, 0.0, 0.0],
            depth_lin: [proj.z_axis.z, proj.w_axis.z, proj.z_axis.w, proj.w_axis.w],
            lights,
            shadows: sources.lights.slots,
        };
        cx.queue
            .write_buffer(&self.ubo, 0, bytemuck::bytes_of(&uniforms));
        fullscreen_pass(
            encoder,
            "relic-shafts-march-pass",
            &targets.march.view,
            &pipes.march,
            &groups.march,
            cx.timestamps("light shafts"),
        );
        fullscreen_pass(
            encoder,
            "relic-shafts-blur-h-pass",
            &targets.blur.view,
            &pipes.blur_h,
            &groups.blur_h,
            cx.timestamps("light shafts"),
        );
        fullscreen_pass(
            encoder,
            "relic-shafts-blur-v-pass",
            &targets.march.view,
            &pipes.blur_v,
            &groups.blur_v,
            cx.timestamps("light shafts"),
        );
        fullscreen_pass(
            encoder,
            "relic-shafts-composite-pass",
            &targets.out.view,
            &pipes.composite,
            &groups.composite,
            cx.timestamps("light shafts"),
        );
    }

    /// Frees the screen-sized targets (the compiled pipelines stay warm).
    pub(super) fn release(&mut self) {
        self.targets = None;
        self.bind_groups = None;
    }

    pub(super) fn has_attachments(&self) -> bool {
        self.targets.is_some()
    }

    pub(super) fn bytes(&self) -> u64 {
        self.targets
            .as_ref()
            .map_or(0, |t| t.march.bytes() + t.blur.bytes() + t.out.bytes())
    }

    fn build_pipelines(device: &wgpu::Device, msaa: bool) -> ShaftPipelines {
        let shader = |label, body: &str| {
            let source = format!("{SHAFT_COMMON_WGSL}\n{body}");
            fullscreen_shader(device, label, Some(msaa), &source)
        };
        let layout = |label, extra: &[wgpu::BindGroupLayoutEntry]| {
            let mut entries = vec![
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                depth_entry(1, msaa),
            ];
            entries.extend_from_slice(extra);
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &entries,
            })
        };
        let pipeline = |label, bgl, module, entry| {
            fullscreen_pipeline(device, label, bgl, module, entry, HDR_COLOR_FORMAT)
        };

        let march_bgl = layout(
            "relic-shafts-march-bgl",
            &[
                depth_entry(2, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        );
        let blur_bgl = layout("relic-shafts-blur-bgl", &[sampled_texture_entry(2)]);
        let composite_bgl = layout(
            "relic-shafts-composite-bgl",
            &[sampled_texture_entry(2), sampled_texture_entry(3)],
        );
        let march_shader = shader("relic-shafts-march-shader", SHAFT_MARCH_WGSL);
        let blur_shader = shader("relic-shafts-blur-shader", SHAFT_BLUR_WGSL);
        let composite_shader = shader("relic-shafts-composite-shader", SHAFT_COMPOSITE_WGSL);
        ShaftPipelines {
            msaa,
            march: pipeline(
                "relic-shafts-march-pipeline",
                &march_bgl,
                &march_shader,
                "fs_march",
            ),
            blur_h: pipeline(
                "relic-shafts-blur-h-pipeline",
                &blur_bgl,
                &blur_shader,
                "fs_blur_h",
            ),
            blur_v: pipeline(
                "relic-shafts-blur-v-pipeline",
                &blur_bgl,
                &blur_shader,
                "fs_blur_v",
            ),
            composite: pipeline(
                "relic-shafts-composite-pipeline",
                &composite_bgl,
                &composite_shader,
                "fs_composite",
            ),
            march_bgl,
            blur_bgl,
            composite_bgl,
        }
    }
}

/// Uniforms and depth helpers shared by the three light-shaft shaders.
const SHAFT_COMMON_WGSL: &str = r#"
struct ShaftLight {
    pos_kind: vec4<f32>,
    dir_range: vec4<f32>,
    color_intensity: vec4<f32>,
    spot_shadow: vec4<f32>,
};

struct ShaftShadowSlot {
    light_view_proj: mat4x4<f32>,
    atlas_rect_bias: vec4<f32>,
};

struct ShaftUniforms {
    inv_view_proj: mat4x4<f32>,
    viewport: vec4<f32>,
    half: vec4<f32>,
    params: vec4<f32>,
    params2: vec4<f32>,
    depth_lin: vec4<f32>,
    lights: array<ShaftLight, 4>,
    shadows: array<ShaftShadowSlot, 16>,
};

@group(0) @binding(0) var<uniform> u: ShaftUniforms;

// Full-resolution pixel whose depth stands for a half-resolution pixel.
fn full_px(half_px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(half_px * 2, vec2<i32>(0), max_px);
}

fn clamp_half(half_px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.half.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(half_px, vec2<i32>(0), max_px);
}

// Distance in front of the camera for a clip-space depth, for either projection.
fn view_distance(depth: f32) -> f32 {
    let denom = depth * u.depth_lin.z - u.depth_lin.x;
    let z = (u.depth_lin.y - depth * u.depth_lin.w) / select(denom, 1e-6, abs(denom) < 1e-6);
    return abs(z);
}

fn half_distance(half_px: vec2<i32>) -> f32 {
    return view_distance(load_depth(full_px(clamp_half(half_px))));
}

// Weight of a neighbor whose surface lies `other` away when the center lies `center` away.
fn depth_weight(center: f32, other: f32) -> f32 {
    return max(0.0, 1.0 - abs(other - center) / (0.08 * center + 0.02));
}
"#;

const SHAFT_MARCH_WGSL: &str = r#"
@group(0) @binding(2) var shadow_atlas: texture_depth_2d;
@group(0) @binding(3) var shadow_sampler: sampler_comparison;

fn world_at(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let w = u.inv_view_proj * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    return w.xyz / select(w.w, 1e-6, abs(w.w) < 1e-6);
}

// `x` = fraction of light reaching `p` through shadow slot `idx`; `y` = 1.0 when `p` lies inside
// the slot's frustum by `margin`, 0.5 when it lies past the far side but inside it sideways, and
// 0.0 otherwise. Past the far side compares at the far plane, so the casters the slot recorded
// still shadow it; in front of the near side or beside the frustum is lit.
fn slot_light(idx: u32, p: vec3<f32>, margin: f32) -> vec2<f32> {
    let slot = u.shadows[min(idx, 15u)];
    let tile_size = slot.atlas_rect_bias.z;
    let clip = slot.light_view_proj * vec4<f32>(p, 1.0);
    if tile_size <= 0.0 || clip.w <= 1e-6 {
        return vec2<f32>(1.0, 0.0);
    }
    let ndc = clip.xyz / clip.w;
    let local_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let lo = margin;
    let hi = 1.0 - margin;
    if local_uv.x < lo || local_uv.x > hi || local_uv.y < lo || local_uv.y > hi || ndc.z < lo {
        return vec2<f32>(1.0, 0.0);
    }
    let tile_min = slot.atlas_rect_bias.xy;
    let half_texel = 0.5 / vec2<f32>(textureDimensions(shadow_atlas));
    let uv = clamp(
        tile_min + local_uv * tile_size,
        tile_min + half_texel,
        tile_min + vec2<f32>(tile_size) - half_texel,
    );
    let ref_depth = clamp(ndc.z - slot.atlas_rect_bias.w, 0.0, 1.0);
    let lit = textureSampleCompareLevel(shadow_atlas, shadow_sampler, uv, ref_depth);
    return vec2<f32>(lit, select(1.0, 0.5, ndc.z > hi));
}

// Light reaching `p` from a directional light: the first cascade that contains it decides, then
// the first one it lies past the far side of.
fn directional_light(base_slot: u32, cascades: u32, p: vec3<f32>) -> f32 {
    var past_far = vec2<f32>(1.0, 0.0);
    for (var c: u32 = 0u; c < cascades; c = c + 1u) {
        let lit = slot_light(base_slot + c, p, select(0.0, 0.02, cascades > 1u));
        if lit.y > 0.75 {
            return lit.x;
        }
        if lit.y > 0.25 && past_far.y < 0.25 {
            past_far = lit;
        }
    }
    return past_far.x;
}

fn distance_attenuation_sq(dist2: f32, cutoff_range: f32) -> f32 {
    let inv_sq = 1.0 / max(dist2, 0.04);
    if cutoff_range <= 0.0 {
        return inv_sq;
    }
    let r2 = dist2 / (cutoff_range * cutoff_range);
    let window = clamp(1.0 - r2 * r2, 0.0, 1.0);
    return inv_sq * window * window;
}

// Henyey-Greenstein phase function scaled so that even scattering (`g = 0`) is `1.0`.
fn phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / pow(max(1.0 + g2 - 2.0 * g * cos_theta, 1e-4), 1.5);
}

// Light scattered toward the camera at `p` along the unit view ray `ray`.
fn scattered(p: vec3<f32>, ray: vec3<f32>) -> vec3<f32> {
    let g = u.params.w;
    let count = u32(u.params2.y);
    var sum = vec3<f32>(0.0);
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let light = u.lights[i];
        let radiance = light.color_intensity.rgb * light.color_intensity.w;
        let slot = u32(light.spot_shadow.z + 0.5);
        if light.pos_kind.w < 0.5 {
            let l = normalize(light.dir_range.xyz);
            let cascades = clamp(u32(light.spot_shadow.x + 0.5), 1u, 4u);
            sum += radiance * (directional_light(slot, cascades, p) * phase(dot(ray, l), g));
        } else {
            let to_light = light.pos_kind.xyz - p;
            let dist2 = dot(to_light, to_light);
            let l = to_light * inverseSqrt(max(dist2, 1e-8));
            let cos_outer = light.spot_shadow.y;
            let cos_theta = dot(l, normalize(light.dir_range.xyz));
            if cos_theta <= cos_outer {
                continue;
            }
            let cone = smoothstep(cos_outer, max(light.spot_shadow.x, cos_outer + 1e-4), cos_theta);
            let falloff = distance_attenuation_sq(dist2, light.dir_range.w) * cone;
            if falloff <= 0.0 {
                continue;
            }
            sum += radiance * (falloff * slot_light(slot, p, 0.0).x * phase(dot(ray, l), g));
        }
    }
    return sum;
}

@fragment
fn fs_march(in: FsOut) -> @location(0) vec4<f32> {
    let half_px = clamp_half(vec2<i32>(in.position.xy));
    let px = full_px(half_px);
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
    let origin = world_at(uv, 0.0);
    let span = world_at(uv, load_depth(px)) - origin;
    let span_len = length(span);
    if span_len <= 1e-5 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let ray = span / span_len;
    let density = u.params.x;
    let steps = u32(clamp(u.params.z, 1.0, 64.0));
    let step_len = min(span_len, u.params.y) / f32(steps);

    // Interleaved gradient noise shifts each pixel's samples so banding turns into fine grain.
    let ign = fract(52.9829189 * fract(0.06711056 * f32(half_px.x) + 0.00583715 * f32(half_px.y)));
    var sum = vec3<f32>(0.0);
    for (var i: u32 = 0u; i < steps; i = i + 1u) {
        let t = (f32(i) + ign) * step_len;
        sum += scattered(origin + ray * t, ray) * exp(-density * t);
    }
    return vec4<f32>(sum * (density * step_len * u.params2.x), 1.0);
}
"#;

const SHAFT_BLUR_WGSL: &str = r#"
@group(0) @binding(2) var src_tex: texture_2d<f32>;

fn blur(center_px: vec2<i32>, axis: vec2<i32>) -> vec4<f32> {
    let center = half_distance(center_px);
    var sum = textureLoad(src_tex, center_px, 0).rgb;
    var weight = 1.0;
    for (var i: i32 = 1; i <= 3; i = i + 1) {
        let falloff = exp(-0.22 * f32(i * i));
        for (var side: i32 = -1; side <= 1; side = side + 2) {
            let tap = clamp_half(center_px + axis * (i * side));
            let w = falloff * depth_weight(center, half_distance(tap));
            sum += textureLoad(src_tex, tap, 0).rgb * w;
            weight += w;
        }
    }
    return vec4<f32>(sum / weight, 1.0);
}

@fragment
fn fs_blur_h(in: FsOut) -> @location(0) vec4<f32> {
    return blur(clamp_half(vec2<i32>(in.position.xy)), vec2<i32>(1, 0));
}

@fragment
fn fs_blur_v(in: FsOut) -> @location(0) vec4<f32> {
    return blur(clamp_half(vec2<i32>(in.position.xy)), vec2<i32>(0, 1));
}
"#;

const SHAFT_COMPOSITE_WGSL: &str = r#"
@group(0) @binding(2) var shaft_tex: texture_2d<f32>;
@group(0) @binding(3) var color_tex: texture_2d<f32>;

@fragment
fn fs_composite(in: FsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.position.xy);
    let color = textureLoad(color_tex, px, 0);
    let center = view_distance(load_depth(px));

    // Bilinear upsample that favors half-resolution texels on the same surface as this pixel.
    let pos = (vec2<f32>(px) + vec2<f32>(0.5)) * 0.5 - vec2<f32>(0.5);
    let base = vec2<i32>(floor(pos));
    let f = pos - floor(pos);
    var sum = vec3<f32>(0.0);
    var weight = 0.0;
    var plain = vec3<f32>(0.0);
    for (var j: i32 = 0; j <= 1; j = j + 1) {
        for (var i: i32 = 0; i <= 1; i = i + 1) {
            let tap = clamp_half(base + vec2<i32>(i, j));
            let bilinear = select(1.0 - f.x, f.x, i == 1) * select(1.0 - f.y, f.y, j == 1);
            let shaft = textureLoad(shaft_tex, tap, 0).rgb;
            let w = bilinear * depth_weight(center, half_distance(tap));
            sum += shaft * w;
            weight += w;
            plain += shaft * bilinear;
        }
    }
    let shafts = select(plain, sum / max(weight, 1e-5), weight > 1e-3);
    return vec4<f32>(max(color.rgb, vec3<f32>(0.0)) + shafts, color.a);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shaft_uniforms_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<ShaftUniforms>(), 1680);
        assert_eq!(std::mem::size_of::<ShaftUniforms>() % 16, 0);
    }

    #[test]
    fn disabled_or_empty_haze_is_inactive() {
        assert!(LightShaftConfig::new().active());
        assert!(!LightShaftConfig::disabled().active());
        assert!(!LightShaftConfig::new().with_intensity(0.0).active());
        assert!(!LightShaftConfig::new().with_density(0.0).active());
        assert!(!LightShaftConfig::new().with_max_distance(0.0).active());
    }

    #[test]
    fn only_shadowed_directional_and_spot_lights_form_shafts() {
        let sun = GpuLight::directional(glam::Vec3::Y, [1.0; 3], 2.0);
        let spot = GpuLight::spot(
            glam::Vec3::Y,
            glam::Vec3::NEG_Y,
            [1.0; 3],
            2.0,
            10.0,
            0.3,
            0.5,
        );
        let point = GpuLight::point(glam::Vec3::Y, [1.0; 3], 2.0, 10.0);
        let lighting = SceneLighting {
            lights: vec![
                sun,
                sun.with_csm_shadow_slots(0, 2),
                spot,
                spot.with_shadow_slot(2),
                point.with_point_shadow_slots(3),
                // A slot beyond the frame's shadow count holds no map.
                spot.with_shadow_slot(12),
            ],
            shadow_count: 9,
            ..SceneLighting::default()
        };
        let lights = LightShaftLights::from_lighting(&lighting);
        assert_eq!(lights.count, 2);
        assert!(lights.any(false));
        assert_eq!(lights.selected(true).count(), 2);
        assert_eq!(lights.selected(false).count(), 1);

        let unshadowed = SceneLighting {
            lights: vec![sun, spot, point],
            ..SceneLighting::default()
        };
        assert!(!LightShaftLights::from_lighting(&unshadowed).any(true));
    }
}
