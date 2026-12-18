//! Volumetric light shafts ([`LightShaftConfig`]): a ray march from the camera through a uniform
//! haze that samples the shadow maps of the scene's shadow-casting lights, so light passing an
//! occluder with gaps forms visible beams.
//!
//! The march runs at half resolution with a dithered start offset per pixel, is smoothed by a
//! depth-aware separable blur, and is added to the HDR color through a depth-aware upsample.

#[cfg(feature = "postfx-extended")]
use bytemuck::Pod;
use bytemuck::Zeroable;
#[cfg(feature = "postfx-extended")]
use glam::Mat4;
#[cfg(feature = "postfx-extended")]
use relic_core::Camera;

#[cfg(feature = "postfx-extended")]
use super::shafts_wgsl::{
    SHAFT_BLUR_TEMPORAL_WGSL, SHAFT_BLUR_WGSL, SHAFT_COMMON_WGSL, SHAFT_COMPOSITE_WGSL,
    SHAFT_MARCH_WGSL,
};
#[cfg(feature = "postfx-extended")]
use super::stage::{
    Attachment, StageCx, buffer_entry, depth_entry, fullscreen_pass, fullscreen_pipeline,
    fullscreen_shader, sampler_bind, sampler_entry, uniform_buffer, view_entry,
};
#[cfg(feature = "postfx-extended")]
use super::taa::is_camera_cut;
#[cfg(feature = "postfx-extended")]
use crate::context::uniform_entry;
use crate::mesh::{GpuLight, SceneLighting};
use crate::shadow::{GpuShadowSlot, MAX_SHADOW_MAPS};
#[cfg(feature = "postfx-extended")]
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
    /// When `true`, masks out shafts on unoccluded sky / far-plane pixels (`depth >= 0.99999`) so
    /// shafts attenuate against open sky without requiring blocker geometry (default `false`).
    pub sky_mask: bool,
    /// When `true`, advances the per-pixel IGN phase every frame and blends the half-resolution
    /// shafts with a reprojected, neighborhood-clamped previous-frame history buffer
    /// (default `false`).
    ///
    /// Temporal accumulation turns low-step raymarch grain into smooth volumetric beams across
    /// frames, letting callers halve [`Self::steps`] (e.g. `24` instead of `48`) for roughly `2×`
    /// the march speed with equivalent visual smoothness.
    pub temporal: bool,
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
            sky_mask: false,
            temporal: false,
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

    /// Enables or disables sky-depth masking (`depth >= 0.99999`) so unoccluded sky pixels do not
    /// accumulate light shafts without needing invisible blocker geometry.
    #[inline]
    #[must_use]
    pub const fn with_sky_mask(mut self, sky_mask: bool) -> Self {
        self.sky_mask = sky_mask;
        self
    }

    /// Enables or disables per-frame IGN jitter and reprojected half-resolution temporal
    /// accumulation (`3×3` neighborhood clamping + camera-cut reset).
    ///
    /// Pair with half the usual [`Self::steps`] (for example `24` instead of `48`) to cut shaft
    /// raymarch cost roughly in half while keeping smooth beams.
    #[inline]
    #[must_use]
    pub const fn with_temporal(mut self, temporal: bool) -> Self {
        self.temporal = temporal;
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
    #[cfg(feature = "postfx-extended")]
    fn selected(&self, spot_lights: bool) -> impl Iterator<Item = &GpuLight> {
        self.lights[..self.count]
            .iter()
            .filter(move |l| spot_lights || l.pos_kind[3] < 0.5)
    }

    /// Whether any light would form shafts.
    #[cfg(feature = "postfx-extended")]
    pub(super) fn any(&self, spot_lights: bool) -> bool {
        self.selected(spot_lights).next().is_some()
    }
}

/// Everything the light-shaft pass reads besides the scene depth: the shadow atlas, its
/// comparison sampler, and the lights casting into it.
#[derive(Clone, Debug)]
#[cfg_attr(
    not(feature = "postfx-extended"),
    expect(
        dead_code,
        reason = "fields are read by the postfx-extended light-shaft stage"
    )
)]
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

    #[cfg(feature = "postfx-extended")]
    pub(super) fn lights(&self) -> &LightShaftLights {
        &self.lights
    }
}

/// Default temporal history blend weight when [`LightShaftConfig::temporal`] is enabled.
#[cfg(feature = "postfx-extended")]
const SHAFT_TEMPORAL_BLEND: f32 = 0.82;

#[cfg(feature = "postfx-extended")]
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct ShaftUniforms {
    inv_view_proj: [[f32; 4]; 4],
    prev_view_proj: [[f32; 4]; 4],
    /// `[width, height, 1.0 / width, 1.0 / height]` of the full-resolution scene.
    viewport: [f32; 4],
    /// `[width, height, 1.0 / width, 1.0 / height]` of the half-resolution march target.
    half: [f32; 4],
    /// `[density, max_distance, steps, anisotropy]`.
    params: [f32; 4],
    /// `[intensity, light_count, sky_mask, 0.0]`.
    params2: [f32; 4],
    /// `[frame_phase, temporal_blend, history_valid, 0.0]`.
    temporal: [f32; 4],
    /// Projection terms `[m22, m32, m23, m33]` that turn clip depth into view distance.
    depth_lin: [f32; 4],
    lights: [GpuLight; MAX_LIGHT_SHAFT_LIGHTS],
    shadows: [GpuShadowSlot; MAX_SHADOW_MAPS],
}

#[cfg(feature = "postfx-extended")]
#[derive(Debug)]
struct ShaftPipelines {
    msaa: bool,
    hdr_format: wgpu::TextureFormat,
    march_bgl: wgpu::BindGroupLayout,
    march: wgpu::RenderPipeline,
    blur_bgl: wgpu::BindGroupLayout,
    blur_h: wgpu::RenderPipeline,
    blur_v: wgpu::RenderPipeline,
    blur_v_temporal_bgl: wgpu::BindGroupLayout,
    blur_v_temporal: wgpu::RenderPipeline,
    composite_bgl: wgpu::BindGroupLayout,
    composite: wgpu::RenderPipeline,
}

#[cfg(feature = "postfx-extended")]
#[derive(Debug)]
struct ShaftTargets {
    /// Half-resolution march output, and the destination of the non-temporal vertical blur.
    march: Attachment,
    /// Half-resolution destination of the horizontal blur.
    blur: Attachment,
    /// Ping-pong half-resolution history buffers allocated only when `temporal` is enabled.
    history: Option<[Attachment; 2]>,
    /// Full-resolution HDR color with the shafts added.
    out: Attachment,
}

#[cfg(feature = "postfx-extended")]
#[derive(Debug)]
struct ShaftBindGroups {
    /// The shadow atlas view the march bind group was built with.
    atlas: wgpu::TextureView,
    march: wgpu::BindGroup,
    blur_h: wgpu::BindGroup,
    blur_v: wgpu::BindGroup,
    composite: wgpu::BindGroup,
    /// Ping-pong `(blur_v_temporal, composite)` bind groups when `temporal` is enabled.
    /// Entry `i` reads `history[1 - i]` in `blur_v_temporal`, writes `history[i]`, and composites
    /// from `history[i]`.
    temporal: Option<[(wgpu::BindGroup, wgpu::BindGroup); 2]>,
}

/// Lazy light-shaft stage writing a full-resolution HDR color target.
#[cfg(feature = "postfx-extended")]
#[derive(Debug)]
pub(super) struct ShaftStage {
    ubo: wgpu::Buffer,
    pipelines: Option<ShaftPipelines>,
    targets: Option<ShaftTargets>,
    bind_groups: Option<ShaftBindGroups>,
    prev_camera: Option<Camera>,
    prev_view_proj: Mat4,
    frame_index: u32,
    history_idx: usize,
    history_valid: bool,
}

#[cfg(feature = "postfx-extended")]
impl ShaftStage {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        Self {
            ubo: uniform_buffer::<ShaftUniforms>(device, "relic-shafts-ub"),
            pipelines: None,
            targets: None,
            bind_groups: None,
            prev_camera: None,
            prev_view_proj: Mat4::IDENTITY,
            frame_index: 0,
            history_idx: 0,
            history_valid: false,
        }
    }

    /// Allocates the targets and bind groups, returning the stage's output color view.
    pub(super) fn prepare(
        &mut self,
        cx: &StageCx<'_>,
        color: &wgpu::TextureView,
        sources: &LightShaftSources,
        temporal: bool,
    ) -> wgpu::TextureView {
        if self
            .pipelines
            .as_ref()
            .is_none_or(|p| p.msaa != cx.msaa || p.hdr_format != cx.hdr_format)
        {
            self.pipelines = Some(Self::build_pipelines(cx.device, cx.msaa, cx.hdr_format));
            self.bind_groups = None;
        }
        let (hw, hh) = (cx.width.div_ceil(2), cx.height.div_ceil(2));
        let hdr_format = cx.hdr_format;
        let targets = self.targets.get_or_insert_with(|| {
            let half = |label| Attachment::new(cx.device, label, hw, hh, hdr_format);
            ShaftTargets {
                march: half("relic-shafts-march"),
                blur: half("relic-shafts-blur"),
                history: temporal.then(|| {
                    [
                        half("relic-shafts-history-0"),
                        half("relic-shafts-history-1"),
                    ]
                }),
                out: Attachment::new(
                    cx.device,
                    "relic-shafts-color",
                    cx.width,
                    cx.height,
                    hdr_format,
                ),
            }
        });
        let mut history_changed = false;
        if temporal && targets.history.is_none() {
            let half = |label| Attachment::new(cx.device, label, hw, hh, hdr_format);
            targets.history = Some([
                half("relic-shafts-history-0"),
                half("relic-shafts-history-1"),
            ]);
            self.history_valid = false;
            self.history_idx = 0;
            history_changed = true;
        } else if !temporal && targets.history.take().is_some() {
            self.history_valid = false;
            self.history_idx = 0;
            history_changed = true;
        }
        if cx.rebuild
            || history_changed
            || self
                .bind_groups
                .as_ref()
                .is_some_and(|b| b.atlas != sources.atlas)
        {
            self.bind_groups = None;
        }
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
            let temporal_bgs = targets.history.as_ref().map(|hist| {
                std::array::from_fn(|i| {
                    let prev = &hist[1 - i].view;
                    let curr = &hist[i].view;
                    let blur_v_t = group(
                        "relic-shafts-blur-v-temporal-bg",
                        &pipes.blur_v_temporal_bgl,
                        &[
                            ubo.clone(),
                            depth.clone(),
                            view_entry(2, &targets.blur.view),
                            view_entry(3, prev),
                            sampler_bind(4, cx.sampler),
                        ],
                    );
                    let comp_t = group(
                        "relic-shafts-composite-temporal-bg",
                        &pipes.composite_bgl,
                        &[
                            ubo.clone(),
                            depth.clone(),
                            view_entry(2, curr),
                            view_entry(3, color),
                        ],
                    );
                    (blur_v_t, comp_t)
                })
            });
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
                temporal: temporal_bgs,
            });
        }
        targets.out.view.clone()
    }

    /// Records the march, both blur directions (with fused temporal reprojection when enabled),
    /// and the composite.
    pub(super) fn encode(
        &mut self,
        cx: &StageCx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut wgpu::util::StagingBelt>,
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
        let camera_cut = self
            .prev_camera
            .as_ref()
            .is_none_or(|prev| is_camera_cut(prev, cx.camera));
        let use_temporal = cfg.temporal && targets.history.is_some() && groups.temporal.is_some();
        let history_valid = use_temporal && self.history_valid && !camera_cut;
        let frame_phase = if use_temporal {
            (self.frame_index % 64) as f32
        } else {
            0.0
        };
        let (hw, hh) = (targets.march.width as f32, targets.march.height as f32);
        let uniforms = ShaftUniforms {
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            prev_view_proj: self.prev_view_proj.to_cols_array_2d(),
            viewport: cx.viewport(),
            half: [hw, hh, 1.0 / hw, 1.0 / hh],
            params: [
                cfg.density.max(0.0),
                cfg.max_distance.max(1e-3),
                cfg.steps.clamp(1, MAX_LIGHT_SHAFT_STEPS) as f32,
                cfg.anisotropy.clamp(-0.95, 0.95),
            ],
            params2: [
                cfg.intensity.max(0.0),
                count as f32,
                if cfg.sky_mask { 1.0 } else { 0.0 },
                0.0,
            ],
            temporal: [
                frame_phase,
                if use_temporal {
                    SHAFT_TEMPORAL_BLEND
                } else {
                    0.0
                },
                if history_valid { 1.0 } else { 0.0 },
                0.0,
            ],
            depth_lin: [proj.z_axis.z, proj.w_axis.z, proj.z_axis.w, proj.w_axis.w],
            lights,
            shadows: sources.lights.slots,
        };
        crate::upload::write_buffer_maybe_belt(
            cx.queue,
            encoder,
            belt,
            &self.ubo,
            0,
            bytemuck::bytes_of(&uniforms),
        );
        fullscreen_pass(
            encoder,
            "relic-shafts-march-pass",
            &targets.march.view,
            &pipes.march,
            &groups.march,
            cx.sub_timestamps("light shafts", "shafts:march"),
        );
        fullscreen_pass(
            encoder,
            "relic-shafts-blur-h-pass",
            &targets.blur.view,
            &pipes.blur_h,
            &groups.blur_h,
            cx.sub_timestamps("light shafts", "shafts:blur-h"),
        );
        if use_temporal && let (Some(hist), Some(temp_bgs)) = (&targets.history, &groups.temporal) {
            let curr = self.history_idx & 1;
            let (blur_v_bg, comp_bg) = &temp_bgs[curr];
            fullscreen_pass(
                encoder,
                "relic-shafts-blur-v-temporal-pass",
                &hist[curr].view,
                &pipes.blur_v_temporal,
                blur_v_bg,
                cx.sub_timestamps("light shafts", "shafts:blur-v-temporal"),
            );
            fullscreen_pass(
                encoder,
                "relic-shafts-composite-pass",
                &targets.out.view,
                &pipes.composite,
                comp_bg,
                cx.sub_timestamps("light shafts", "shafts:composite"),
            );
            self.history_idx = 1 - curr;
            self.frame_index = self.frame_index.wrapping_add(1);
            self.prev_camera = Some(*cx.camera);
            self.prev_view_proj = view_proj;
            self.history_valid = true;
        } else {
            fullscreen_pass(
                encoder,
                "relic-shafts-blur-v-pass",
                &targets.march.view,
                &pipes.blur_v,
                &groups.blur_v,
                cx.sub_timestamps("light shafts", "shafts:blur-v"),
            );
            fullscreen_pass(
                encoder,
                "relic-shafts-composite-pass",
                &targets.out.view,
                &pipes.composite,
                &groups.composite,
                cx.sub_timestamps("light shafts", "shafts:composite"),
            );
            self.history_valid = false;
        }
    }

    /// Frees the screen-sized targets (the compiled pipelines stay warm) and resets temporal
    /// history.
    pub(super) fn release(&mut self) {
        self.targets = None;
        self.bind_groups = None;
        self.prev_camera = None;
        self.history_valid = false;
        self.history_idx = 0;
    }

    pub(super) fn has_attachments(&self) -> bool {
        self.targets.is_some()
    }

    pub(super) fn bytes(&self) -> u64 {
        self.targets.as_ref().map_or(0, |t| {
            let hist = t
                .history
                .as_ref()
                .map_or(0, |h| h[0].bytes() + h[1].bytes());
            t.march.bytes() + t.blur.bytes() + hist + t.out.bytes()
        })
    }

    fn build_pipelines(
        device: &wgpu::Device,
        msaa: bool,
        hdr_format: wgpu::TextureFormat,
    ) -> ShaftPipelines {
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
            fullscreen_pipeline(device, label, bgl, module, entry, hdr_format)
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
        let blur_v_temporal_bgl = layout(
            "relic-shafts-blur-v-temporal-bgl",
            &[
                sampled_texture_entry(2),
                sampled_texture_entry(3),
                sampler_entry(4),
            ],
        );
        let composite_bgl = layout(
            "relic-shafts-composite-bgl",
            &[sampled_texture_entry(2), sampled_texture_entry(3)],
        );
        let march_shader = shader("relic-shafts-march-shader", SHAFT_MARCH_WGSL);
        let blur_shader = shader("relic-shafts-blur-shader", SHAFT_BLUR_WGSL);
        let blur_temporal_shader = shader(
            "relic-shafts-blur-temporal-shader",
            SHAFT_BLUR_TEMPORAL_WGSL,
        );
        let composite_shader = shader("relic-shafts-composite-shader", SHAFT_COMPOSITE_WGSL);
        ShaftPipelines {
            msaa,
            hdr_format,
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
            blur_v_temporal: pipeline(
                "relic-shafts-blur-v-temporal-pipeline",
                &blur_v_temporal_bgl,
                &blur_temporal_shader,
                "fs_blur_v_temporal",
            ),
            composite: pipeline(
                "relic-shafts-composite-pipeline",
                &composite_bgl,
                &composite_shader,
                "fs_composite",
            ),
            march_bgl,
            blur_bgl,
            blur_v_temporal_bgl,
            composite_bgl,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "postfx-extended")]
    #[test]
    fn shaft_uniforms_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<ShaftUniforms>(), 1760);
        assert_eq!(std::mem::size_of::<ShaftUniforms>() % 16, 0);
    }

    #[test]
    fn sky_mask_and_temporal_default_off_and_builders_toggle_them() {
        let cfg = LightShaftConfig::new();
        assert!(!cfg.sky_mask);
        assert!(cfg.with_sky_mask(true).sky_mask);
        assert!(!cfg.with_sky_mask(true).with_sky_mask(false).sky_mask);
        assert!(!cfg.temporal);
        assert!(cfg.with_temporal(true).temporal);
        assert!(!cfg.with_temporal(true).with_temporal(false).temporal);
    }

    #[test]
    fn disabled_or_empty_haze_is_inactive() {
        assert!(LightShaftConfig::new().active());
        assert!(!LightShaftConfig::disabled().active());
        assert!(!LightShaftConfig::new().with_intensity(0.0).active());
        assert!(!LightShaftConfig::new().with_density(0.0).active());
        assert!(!LightShaftConfig::new().with_max_distance(0.0).active());
    }

    #[cfg(feature = "postfx-extended")]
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
