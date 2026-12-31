//! Screen-space reflections ([`SsrConfig`]): a stochastic 1-spp VNDF GGX importance-sampled
//! hierarchical-depth (Hi-Z) raymarch paired with half-resolution spatial BRDF ray reuse and
//! variance-clamped virtual-depth / velocity temporal accumulation, plus a full-resolution
//! normal-steered & bilateral energy-conserving Schlick Fresnel composite.
//!
//! Receivers come from a lazy surface prepass ([`SsrSurfacePipeline`]) that stamps the
//! normal-mapped view-space normal, roughness (respecting material normal, roughness, and AO maps,
//! physical wetness / puddles, clearcoat, detail maps, parallax occlusion, and hex-tiling),
//! specular color, and emissive receiver mask of opaque instanced meshes. Skinned,
//! vertex-animated, and custom-shader geometry still appears *in* reflections but does not receive
//! them. When SSR is disabled, zero pipelines are compiled and zero VRAM is allocated.

#[cfg(feature = "postfx-extended")]
use bytemuck::{Pod, Zeroable};
#[cfg(feature = "postfx-extended")]
use glam::Vec2;
#[cfg(feature = "postfx-extended")]
use relic_core::Camera;

#[cfg(feature = "postfx-extended")]
use super::create_2d_attachment;
#[cfg(feature = "postfx-extended")]
use super::ssr_surface::{SURFACE_NORMAL_FORMAT, SURFACE_SPECULAR_FORMAT, SsrSurfacePipeline};
#[cfg(feature = "postfx-extended")]
mod f16_wgsl;

#[cfg(feature = "postfx-extended")]
use self::f16_wgsl::SSR_COMPOSITE_F16_WGSL;
#[cfg(feature = "postfx-extended")]
use super::ssr_wgsl::{
    SSR_COMPOSITE_WGSL, SSR_FILTER_WGSL, SSR_HIZ_DOWN_WGSL, SSR_HIZ_MIP0_WGSL,
    SSR_PYRAMID_DOWN_WGSL, SSR_TRACE_WGSL, SSR_UNIFORMS_WGSL,
};
#[cfg(feature = "postfx-extended")]
use super::stage::{
    Attachment, StageCx, buffer_entry, camera_near, depth_entry, fullscreen_pass,
    fullscreen_pipeline, fullscreen_shader, fullscreen_shader_maybe_f16, sampler_bind,
    sampler_entry, uniform_buffer, view_entry,
};
#[cfg(feature = "postfx-extended")]
use super::taa::{is_camera_cut, reprojection_matrix};
#[cfg(feature = "postfx-extended")]
use super::taa_velocity::VELOCITY_FORMAT;
#[cfg(feature = "postfx-extended")]
use crate::color_hook::ColorHookBinding;
#[cfg(feature = "postfx-extended")]
use crate::context::{DEPTH_FORMAT, uniform_entry};
#[cfg(feature = "postfx-extended")]
use crate::texture::sampled_texture_entry;
#[cfg(feature = "postfx-extended")]
use crate::timing::{PassTimer, sub_pass_writes};

/// Upper bound on [`SsrConfig::max_steps`].
pub const MAX_SSR_STEPS: u32 = 128;

/// Half-resolution `R32Float` Hi-Z levels built above full-resolution level `0` (coarsest cell
/// spans `16` full-res pixels, matching SSAO's 4-mip depth pyramid).
#[cfg(feature = "postfx-extended")]
const MAX_HIZ_LEVELS: u32 = 4;
/// HDR color prefilter pyramid levels built for wide rough cones (`1/2`, `1/4`, `1/8`).
#[cfg(feature = "postfx-extended")]
const MAX_PYRAMID_LEVELS: u32 = 3;
/// Format of the half-resolution Hi-Z pyramid (`Features::empty()`, `textureLoad`-only).
#[cfg(feature = "postfx-extended")]
const HIZ_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
/// Format of the half-resolution traced hit buffer and half-resolution temporal reflection history.
#[cfg(feature = "postfx-extended")]
const SSR_HIT_HISTORY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Default temporal reflection accumulation blend factor.
#[cfg(feature = "postfx-extended")]
const SSR_TEMPORAL_BLEND: f32 = 0.86;

/// Screen-space reflection settings for [`super::EffectComposer`].
///
/// Traces 1-spp GGX VNDF importance-sampled rays through a half-resolution `R32Float` Hi-Z pyramid,
/// reuses neighboring spatial rays weighted by each pixel's normal-mapped GGX lobe, accumulates
/// across frames via virtual-depth / velocity reprojection and variance-guided `3×3` YCoCg
/// neighborhood clamping, and composites at full resolution using normal-steered sharp reflection
/// lookups and energy-conserving roughness-aware Schlick Fresnel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SsrConfig {
    /// Whether the reflection passes execute each frame.
    pub enabled: bool,
    /// Reflection strength multiplier (default `1.0`).
    pub intensity: f32,
    /// Longest reflection ray in world units (default `8.0`).
    pub max_distance: f32,
    /// Assumed depth thickness of on-screen surfaces in world units (default `0.3`).
    pub thickness: f32,
    /// Surfaces at or above this roughness keep their image-based reflection (default `0.6`).
    pub max_roughness: f32,
    /// Hi-Z traversal step budget, clamped to `1..=`[`MAX_SSR_STEPS`] (default `32`).
    pub max_steps: u32,
    /// Screen-edge fade width as a fraction of the viewport (default `0.12`).
    pub edge_fade: f32,
    /// Whether per-frame quasi-random GGX cone jitter and variance-clamped temporal reflection
    /// accumulation are enabled (default `true`).
    pub temporal: bool,
}

impl Default for SsrConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl SsrConfig {
    /// Enabled stochastic temporal reflections with the default ray length, thickness, and
    /// roughness cutoff.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: true,
            intensity: 1.0,
            max_distance: 8.0,
            thickness: 0.3,
            max_roughness: 0.6,
            max_steps: 32,
            edge_fade: 0.12,
            temporal: true,
        }
    }

    /// Default settings with the pass disabled (`0` ms GPU cost and `0` bytes VRAM).
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self::new().with_enabled(false)
    }

    /// Enables or disables reflections.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the reflection strength multiplier.
    #[inline]
    #[must_use]
    pub const fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }

    /// Sets the longest reflection ray in world units.
    #[inline]
    #[must_use]
    pub const fn with_max_distance(mut self, max_distance: f32) -> Self {
        self.max_distance = max_distance;
        self
    }

    /// Sets the assumed surface depth thickness in world units.
    #[inline]
    #[must_use]
    pub const fn with_thickness(mut self, thickness: f32) -> Self {
        self.thickness = thickness;
        self
    }

    /// Sets the roughness at which reflections fully fade to the image-based fallback.
    #[inline]
    #[must_use]
    pub const fn with_max_roughness(mut self, max_roughness: f32) -> Self {
        self.max_roughness = max_roughness;
        self
    }

    /// Sets the Hi-Z traversal step budget.
    #[inline]
    #[must_use]
    pub const fn with_max_steps(mut self, max_steps: u32) -> Self {
        self.max_steps = max_steps;
        self
    }

    /// Sets the screen-edge fade width as a fraction of the viewport.
    #[inline]
    #[must_use]
    pub const fn with_edge_fade(mut self, edge_fade: f32) -> Self {
        self.edge_fade = edge_fade;
        self
    }

    /// Enables or disables per-frame quasi-random GGX cone jitter and variance-clamped temporal
    /// reprojection (default `true`).
    #[inline]
    #[must_use]
    pub const fn with_temporal(mut self, temporal: bool) -> Self {
        self.temporal = temporal;
        self
    }

    /// Whether the pass would add any reflection.
    pub(super) fn active(&self) -> bool {
        self.enabled && self.intensity > 0.0 && self.max_distance > 0.0 && self.max_roughness > 0.0
    }
}

#[cfg(feature = "postfx-extended")]
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct SsrUniforms {
    proj: [[f32; 4]; 4],
    inv_proj: [[f32; 4]; 4],
    reproject: [[f32; 4]; 4],
    /// `[width, height, 1.0 / width, 1.0 / height]`.
    viewport: [f32; 4],
    /// `[half_w, half_h, 1.0 / half_w, 1.0 / half_h]`.
    half_viewport: [f32; 4],
    /// `[max_distance, thickness, intensity, max_roughness]`.
    params: [f32; 4],
    /// `[max_steps, hiz_max_level, edge_fade, pyramid_max_lod]`.
    params2: [f32; 4],
    /// `[near, 0.0, 0.0, 0.0]`.
    params3: [f32; 4],
    /// `[frame_phase, temporal_blend, history_valid, has_velocity]`.
    temporal: [f32; 4],
}

/// Surface prepass render targets.
#[cfg(feature = "postfx-extended")]
#[derive(Debug)]
struct SurfaceTargets {
    normal_roughness: Attachment,
    specular: Attachment,
    depth: Attachment,
}

#[cfg(feature = "postfx-extended")]
#[derive(Debug)]
struct SsrPipelines {
    msaa: bool,
    hdr_format: wgpu::TextureFormat,
    hiz_mip0_bgl: wgpu::BindGroupLayout,
    hiz_mip0: wgpu::RenderPipeline,
    hiz_down_bgl: wgpu::BindGroupLayout,
    hiz_down: wgpu::RenderPipeline,
    pyramid_bgl: wgpu::BindGroupLayout,
    pyramid_down: wgpu::RenderPipeline,
    trace_bgl: wgpu::BindGroupLayout,
    trace: wgpu::RenderPipeline,
    filter_bgl: wgpu::BindGroupLayout,
    filter: wgpu::RenderPipeline,
    composite_bgl: wgpu::BindGroupLayout,
    composite: wgpu::RenderPipeline,
}

/// A mip chain rendered one level at a time and sampled as a whole.
#[cfg(feature = "postfx-extended")]
#[derive(Debug)]
struct MipChain {
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    levels: Vec<wgpu::TextureView>,
    full: wgpu::TextureView,
    _texture: wgpu::Texture,
}

#[cfg(feature = "postfx-extended")]
impl MipChain {
    fn new(
        device: &wgpu::Device,
        label: &str,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        max_levels: u32,
    ) -> Self {
        let (width, height) = (width.max(1), height.max(1));
        let level_count = (u32::BITS - width.max(height).leading_zeros())
            .min(max_levels)
            .max(1);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: level_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let levels = (0..level_count)
            .map(|level| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some(label),
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let full = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some(label),
            ..Default::default()
        });
        Self {
            width,
            height,
            format,
            levels,
            full,
            _texture: texture,
        }
    }

    /// Estimated GPU bytes across every level.
    fn bytes(&self) -> u64 {
        let bpp = super::stage::bytes_per_pixel(self.format);
        (0..self.levels.len() as u32)
            .map(|l| u64::from((self.width >> l).max(1)) * u64::from((self.height >> l).max(1)))
            .sum::<u64>()
            * bpp
    }
}

#[cfg(feature = "postfx-extended")]
#[derive(Debug)]
struct SsrTargets {
    hiz: MipChain,
    pyramid: MipChain,
    trace_hit: Attachment,
    /// Half-resolution filtered reflection output (when `!temporal`, only `[0]` is written; when
    /// `temporal`, `[0]` and `[1]` ping-pong).
    refl_half: [Attachment; 2],
    temporal_allocated: bool,
    out: Attachment,
}

#[cfg(feature = "postfx-extended")]
#[derive(Debug)]
struct SsrBindGroups {
    velocity_view: Option<wgpu::TextureView>,
    hiz_mip0: wgpu::BindGroup,
    hiz_down: Vec<wgpu::BindGroup>,
    pyramid_down: Vec<wgpu::BindGroup>,
    trace: wgpu::BindGroup,
    /// Entry `i` reads `refl_half[1 - i]` as previous history, writes `refl_half[i]`, and
    /// composites `refl_half[i]` onto the full-res HDR scene color.
    filter_composite: [(wgpu::BindGroup, wgpu::BindGroup); 2],
}

/// Lazy stochastic GGX Hi-Z temporal screen-space reflection stage.
#[cfg(feature = "postfx-extended")]
#[derive(Debug)]
pub(super) struct SsrStage {
    surface_pipeline: SsrSurfacePipeline,
    ubo: wgpu::Buffer,
    trilinear_sampler: wgpu::Sampler,
    _dummy_velocity_tex: wgpu::Texture,
    dummy_velocity_view: wgpu::TextureView,
    pipelines: Option<SsrPipelines>,
    surface: Option<SurfaceTargets>,
    targets: Option<SsrTargets>,
    bind_groups: Option<SsrBindGroups>,
    prev_camera: Option<Camera>,
    frame_index: u32,
    history_idx: usize,
    history_valid: bool,
}

#[cfg(feature = "postfx-extended")]
impl SsrStage {
    pub(super) fn new(device: &wgpu::Device, hook: Option<&ColorHookBinding>) -> Self {
        let (dummy_velocity_tex, dummy_velocity_view) =
            create_2d_attachment(device, "relic-ssr-dummy-velocity", 1, 1, VELOCITY_FORMAT);
        Self {
            surface_pipeline: SsrSurfacePipeline::with_hook(device, hook),
            ubo: uniform_buffer::<SsrUniforms>(device, "relic-ssr-ub"),
            trilinear_sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("relic-ssr-trilinear-sampler"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            }),
            _dummy_velocity_tex: dummy_velocity_tex,
            dummy_velocity_view,
            pipelines: None,
            surface: None,
            targets: None,
            bind_groups: None,
            prev_camera: None,
            frame_index: 0,
            history_idx: 0,
            history_valid: false,
        }
    }

    pub(super) fn surface_pipeline(&self) -> &SsrSurfacePipeline {
        &self.surface_pipeline
    }

    /// Whether the stage's GPU trace/filter/composite pipelines are already compiled for
    /// `(msaa, hdr_format)`.
    pub(super) fn has_pipelines_for(&self, msaa: bool, hdr_format: wgpu::TextureFormat) -> bool {
        self.pipelines
            .as_ref()
            .is_some_and(|p| p.msaa == msaa && p.hdr_format == hdr_format)
    }

    /// Pre-compiles the stage's GPU trace/filter/composite pipelines for `(msaa, hdr_format)`.
    pub(super) fn warm_pipelines(
        &mut self,
        device: &wgpu::Device,
        msaa: bool,
        hdr_format: wgpu::TextureFormat,
    ) {
        if !self.has_pipelines_for(msaa, hdr_format) {
            self.pipelines = Some(Self::build_pipelines(device, msaa, hdr_format));
            self.bind_groups = None;
        }
    }

    /// Resets temporal reflection history (called on manual scene switches or target releases).
    pub(super) fn reset_history(&mut self) {
        self.prev_camera = None;
        self.frame_index = 0;
        self.history_idx = 0;
        self.history_valid = false;
    }

    /// Allocates the `width × height` surface prepass targets.
    pub(super) fn prepare_surface(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        if self.surface.is_some() {
            return;
        }
        self.surface = Some(SurfaceTargets {
            normal_roughness: Attachment::new(
                device,
                "relic-ssr-surface-normal",
                width,
                height,
                SURFACE_NORMAL_FORMAT,
            ),
            specular: Attachment::new(
                device,
                "relic-ssr-surface-specular",
                width,
                height,
                SURFACE_SPECULAR_FORMAT,
            ),
            depth: Attachment::new(
                device,
                "relic-ssr-surface-depth",
                width,
                height,
                DEPTH_FORMAT,
            ),
        });
        self.bind_groups = None;
    }

    pub(super) fn has_surface(&self) -> bool {
        self.surface.is_some()
    }

    /// Surface prepass `(normal_roughness, specular, depth)` views when prepared.
    pub(super) fn surface_views(
        &self,
    ) -> Option<(&wgpu::TextureView, &wgpu::TextureView, &wgpu::TextureView)> {
        let s = self.surface.as_ref()?;
        Some((&s.normal_roughness.view, &s.specular.view, &s.depth.view))
    }

    /// Current frame's `(trace_hit, refl_half)` views written by [`Self::encode`].
    pub(super) fn current_output_views(
        &self,
        temporal_cfg: bool,
    ) -> Option<(&wgpu::TextureView, &wgpu::TextureView)> {
        let t = self.targets.as_ref()?;
        let curr = if temporal_cfg && t.temporal_allocated {
            self.history_idx & 1
        } else {
            0
        };
        Some((&t.trace_hit.view, &t.refl_half[curr].view))
    }

    /// Frees only SSR's Hi-Z, color pyramid, trace, and history targets while keeping the shared
    /// surface prepass alive for [`super::sdf_reflections`].
    pub(super) fn release_trace_targets(&mut self) {
        self.targets = None;
        self.bind_groups = None;
        self.reset_history();
    }

    /// Begins the surface prepass, clearing to "no receiver" (`roughness = 1, valid = 0`).
    pub(super) fn begin_surface<'e>(
        &'e self,
        encoder: &'e mut wgpu::CommandEncoder,
        timer: Option<&PassTimer>,
    ) -> Option<wgpu::RenderPass<'e>> {
        let surface = self.surface.as_ref()?;
        let clear = |view, color| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(color),
                    store: wgpu::StoreOp::Store,
                },
            })
        };
        let no_receiver = wgpu::Color {
            r: 0.5,
            g: 0.5,
            b: 1.0,
            a: 0.0,
        };
        Some(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-ssr-surface-pass"),
            color_attachments: &[
                clear(&surface.normal_roughness.view, no_receiver),
                clear(&surface.specular.view, wgpu::Color::BLACK),
            ],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &surface.depth.view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: sub_pass_writes(timer, "ssr surface", "ssr:surface"),
            occlusion_query_set: None,
            multiview_mask: None,
        }))
    }

    /// Allocates targets and bind groups, returning the stage's output color view. Returns
    /// `None` when the surface prepass has not been prepared.
    pub(super) fn prepare(
        &mut self,
        cx: &StageCx<'_>,
        color: &wgpu::TextureView,
        temporal: bool,
        motion: Option<(&wgpu::TextureView, &wgpu::TextureView)>,
    ) -> Option<wgpu::TextureView> {
        let surface = self.surface.as_ref()?;
        if self
            .pipelines
            .as_ref()
            .is_none_or(|p| p.msaa != cx.msaa || p.hdr_format != cx.hdr_format)
        {
            self.pipelines = Some(Self::build_pipelines(cx.device, cx.msaa, cx.hdr_format));
            self.bind_groups = None;
        }
        let (hw, hh) = (cx.width.div_ceil(2).max(1), cx.height.div_ceil(2).max(1));
        let (hist_w, hist_h) = if temporal { (hw, hh) } else { (1, 1) };
        let targets = self.targets.get_or_insert_with(|| SsrTargets {
            hiz: MipChain::new(
                cx.device,
                "relic-ssr-hiz",
                hw,
                hh,
                HIZ_FORMAT,
                MAX_HIZ_LEVELS,
            ),
            pyramid: MipChain::new(
                cx.device,
                "relic-ssr-color-pyramid",
                hw,
                hh,
                cx.hdr_format,
                MAX_PYRAMID_LEVELS,
            ),
            trace_hit: Attachment::new(
                cx.device,
                "relic-ssr-trace-hit",
                hw,
                hh,
                SSR_HIT_HISTORY_FORMAT,
            ),
            refl_half: [
                Attachment::new(
                    cx.device,
                    "relic-ssr-refl-half-0",
                    hw,
                    hh,
                    SSR_HIT_HISTORY_FORMAT,
                ),
                Attachment::new(
                    cx.device,
                    "relic-ssr-refl-half-1",
                    hist_w,
                    hist_h,
                    SSR_HIT_HISTORY_FORMAT,
                ),
            ],
            temporal_allocated: temporal,
            out: Attachment::new(
                cx.device,
                "relic-ssr-color",
                cx.width,
                cx.height,
                cx.hdr_format,
            ),
        });
        let mut history_changed = false;
        if temporal != targets.temporal_allocated {
            targets.refl_half[1] = Attachment::new(
                cx.device,
                "relic-ssr-refl-half-1",
                hist_w,
                hist_h,
                SSR_HIT_HISTORY_FORMAT,
            );
            targets.temporal_allocated = temporal;
            self.prev_camera = None;
            self.frame_index = 0;
            self.history_idx = 0;
            self.history_valid = false;
            history_changed = true;
        }

        let incoming_vel = motion.map(|(v, _)| v.clone());
        let motion_rebind = self
            .bind_groups
            .as_ref()
            .is_some_and(|b| b.velocity_view != incoming_vel);
        if cx.rebuild || history_changed || motion_rebind {
            self.bind_groups = None;
        }

        if self.bind_groups.is_none()
            && let Some(pipes) = &self.pipelines
        {
            let bind = |label, layout, entries: &[wgpu::BindGroupEntry<'_>]| {
                cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout,
                    entries,
                })
            };
            let hiz_down = targets.hiz.levels[..targets.hiz.levels.len() - 1]
                .iter()
                .map(|src| {
                    bind(
                        "relic-ssr-hiz-down-bg",
                        &pipes.hiz_down_bgl,
                        &[view_entry(0, src)],
                    )
                })
                .collect();
            let pyramid_down = std::iter::once(color)
                .chain(&targets.pyramid.levels[..targets.pyramid.levels.len() - 1])
                .map(|src| {
                    bind(
                        "relic-ssr-pyramid-down-bg",
                        &pipes.pyramid_bgl,
                        &[view_entry(0, src), sampler_bind(1, cx.sampler)],
                    )
                })
                .collect();
            let (vel_view, mdepth_view) =
                motion.unwrap_or((&self.dummy_velocity_view, &surface.depth.view));
            let filter_composite = std::array::from_fn(|i| {
                let prev_hist = &targets.refl_half[1 - i].view;
                let curr_refl = &targets.refl_half[i].view;
                let filter_bg = bind(
                    "relic-ssr-filter-bg",
                    &pipes.filter_bgl,
                    &[
                        buffer_entry(0, &self.ubo),
                        view_entry(1, cx.depth),
                        view_entry(2, color),
                        view_entry(3, &targets.trace_hit.view),
                        view_entry(4, &surface.normal_roughness.view),
                        view_entry(5, &surface.specular.view),
                        view_entry(6, &surface.depth.view),
                        view_entry(7, &targets.pyramid.full),
                        sampler_bind(8, &self.trilinear_sampler),
                        view_entry(9, prev_hist),
                        view_entry(10, vel_view),
                        view_entry(11, mdepth_view),
                    ],
                );
                let comp_bg = bind(
                    "relic-ssr-composite-bg",
                    &pipes.composite_bgl,
                    &[
                        buffer_entry(0, &self.ubo),
                        view_entry(1, cx.depth),
                        view_entry(2, color),
                        view_entry(3, &targets.trace_hit.view),
                        view_entry(4, curr_refl),
                        view_entry(5, &surface.normal_roughness.view),
                        view_entry(6, &surface.specular.view),
                        view_entry(7, &surface.depth.view),
                        sampler_bind(8, &self.trilinear_sampler),
                    ],
                );
                (filter_bg, comp_bg)
            });
            self.bind_groups = Some(SsrBindGroups {
                velocity_view: incoming_vel,
                hiz_mip0: bind(
                    "relic-ssr-hiz-mip0-bg",
                    &pipes.hiz_mip0_bgl,
                    &[buffer_entry(0, &self.ubo), view_entry(1, cx.depth)],
                ),
                hiz_down,
                pyramid_down,
                trace: bind(
                    "relic-ssr-trace-bg",
                    &pipes.trace_bgl,
                    &[
                        buffer_entry(0, &self.ubo),
                        view_entry(1, cx.depth),
                        view_entry(2, &targets.hiz.full),
                        view_entry(3, &surface.normal_roughness.view),
                        view_entry(4, &surface.specular.view),
                        view_entry(5, &surface.depth.view),
                    ],
                ),
                filter_composite,
            });
        }
        Some(targets.out.view.clone())
    }

    /// Records the half-res Hi-Z pyramid, 3-level HDR prefilter pyramid, half-res stochastic GGX
    /// raymarch, half-res spatial-temporal filter, and full-res bilateral Fresnel composite.
    pub(super) fn encode(
        &mut self,
        cx: &StageCx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
        cfg: &SsrConfig,
        velocity_stamped: bool,
    ) {
        let (Some(pipes), Some(targets), Some(bgs)) =
            (&self.pipelines, &self.targets, &self.bind_groups)
        else {
            return;
        };
        let proj = cx.camera.proj_matrix();
        let unjittered = cx.camera.with_jitter(Vec2::ZERO);
        let camera_cut = self
            .prev_camera
            .as_ref()
            .is_none_or(|prev| is_camera_cut(prev, &unjittered));
        let use_temporal = cfg.temporal && targets.temporal_allocated;
        let history_valid = use_temporal && self.history_valid && !camera_cut;
        let prev_view_proj = self
            .prev_camera
            .as_ref()
            .map_or_else(|| unjittered.view_proj(), Camera::view_proj);
        let reproject =
            reprojection_matrix(cx.camera.view_proj(), prev_view_proj, cx.camera.jitter);
        let frame_phase = if use_temporal {
            (self.frame_index % 64) as f32
        } else {
            0.0
        };
        let (hw, hh) = (
            targets.trace_hit.width as f32,
            targets.trace_hit.height as f32,
        );
        let uniforms = SsrUniforms {
            proj: proj.to_cols_array_2d(),
            inv_proj: proj.inverse().to_cols_array_2d(),
            reproject: reproject.to_cols_array_2d(),
            viewport: cx.viewport(),
            half_viewport: [hw, hh, 1.0 / hw, 1.0 / hh],
            params: [
                cfg.max_distance.max(1e-3),
                cfg.thickness.max(1e-3),
                cfg.intensity.max(0.0),
                cfg.max_roughness.clamp(1e-3, 1.0),
            ],
            params2: [
                cfg.max_steps.clamp(1, MAX_SSR_STEPS) as f32,
                targets.hiz.levels.len() as f32,
                cfg.edge_fade.clamp(1e-4, 0.5),
                (targets.pyramid.levels.len() - 1) as f32,
            ],
            params3: [camera_near(cx.camera).max(1e-4), 0.0, 0.0, 0.0],
            temporal: [
                frame_phase,
                if use_temporal {
                    SSR_TEMPORAL_BLEND
                } else {
                    0.0
                },
                if history_valid { 1.0 } else { 0.0 },
                if velocity_stamped { 1.0 } else { 0.0 },
            ],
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
            "relic-ssr-hiz-mip0-pass",
            &targets.hiz.levels[0],
            &pipes.hiz_mip0,
            &bgs.hiz_mip0,
            cx.sub_timestamps("ssr", "ssr:hiz"),
        );
        for (dst, bg) in targets.hiz.levels[1..].iter().zip(&bgs.hiz_down) {
            fullscreen_pass(
                encoder,
                "relic-ssr-hiz-down-pass",
                dst,
                &pipes.hiz_down,
                bg,
                cx.sub_timestamps("ssr", "ssr:hiz"),
            );
        }
        for (dst, bg) in targets.pyramid.levels.iter().zip(&bgs.pyramid_down) {
            fullscreen_pass(
                encoder,
                "relic-ssr-pyramid-down-pass",
                dst,
                &pipes.pyramid_down,
                bg,
                cx.sub_timestamps("ssr", "ssr:pyramid"),
            );
        }
        fullscreen_pass(
            encoder,
            "relic-ssr-trace-pass",
            &targets.trace_hit.view,
            &pipes.trace,
            &bgs.trace,
            cx.sub_timestamps("ssr", "ssr:trace"),
        );

        let curr = if use_temporal {
            self.history_idx & 1
        } else {
            0
        };
        let (filter_bg, comp_bg) = &bgs.filter_composite[curr];
        fullscreen_pass(
            encoder,
            "relic-ssr-filter-pass",
            &targets.refl_half[curr].view,
            &pipes.filter,
            filter_bg,
            cx.sub_timestamps("ssr", "ssr:filter"),
        );
        fullscreen_pass(
            encoder,
            "relic-ssr-composite-pass",
            &targets.out.view,
            &pipes.composite,
            comp_bg,
            cx.sub_timestamps("ssr", "ssr:composite"),
        );

        if use_temporal {
            self.history_idx = 1 - curr;
            self.frame_index = self.frame_index.wrapping_add(1);
            self.prev_camera = Some(unjittered);
            self.history_valid = true;
        } else {
            self.history_valid = false;
        }
    }

    /// Frees every screen-sized target, including the surface prepass and temporal history
    /// (pipelines stay warm).
    pub(super) fn release(&mut self) {
        self.surface = None;
        self.targets = None;
        self.bind_groups = None;
        self.reset_history();
    }

    pub(super) fn has_attachments(&self) -> bool {
        self.surface.is_some() || self.targets.is_some()
    }

    pub(super) fn bytes(&self) -> u64 {
        let surface = self.surface.as_ref().map_or(0, |s| {
            s.normal_roughness.bytes() + s.specular.bytes() + s.depth.bytes()
        });
        let targets = self.targets.as_ref().map_or(0, |t| {
            let hist_bytes = if t.temporal_allocated {
                t.refl_half[0].bytes() + t.refl_half[1].bytes()
            } else {
                t.refl_half[0].bytes()
            };
            t.hiz.bytes() + t.pyramid.bytes() + t.trace_hit.bytes() + hist_bytes + t.out.bytes()
        });
        surface + targets
    }

    fn build_pipelines(
        device: &wgpu::Device,
        msaa: bool,
        hdr_format: wgpu::TextureFormat,
    ) -> SsrPipelines {
        let frag = wgpu::ShaderStages::FRAGMENT;
        let unfilterable_float_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: frag,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };

        let use_f16 = crate::context::supports_shader_f16(device);
        let hiz_mip0_src = format!("{SSR_UNIFORMS_WGSL}\n{SSR_HIZ_MIP0_WGSL}");
        let hiz_mip0_shader = fullscreen_shader(
            device,
            "relic-ssr-hiz-mip0-shader",
            Some(msaa),
            &hiz_mip0_src,
        );
        let hiz_down_shader =
            fullscreen_shader(device, "relic-ssr-hiz-down-shader", None, SSR_HIZ_DOWN_WGSL);
        let pyramid_shader = fullscreen_shader(
            device,
            "relic-ssr-pyramid-shader",
            None,
            SSR_PYRAMID_DOWN_WGSL,
        );
        let trace_src = format!("{SSR_UNIFORMS_WGSL}\n{SSR_TRACE_WGSL}");
        let trace_shader =
            fullscreen_shader(device, "relic-ssr-trace-shader", Some(msaa), &trace_src);
        let filter_src = format!("{SSR_UNIFORMS_WGSL}\n{SSR_FILTER_WGSL}");
        let filter_shader =
            fullscreen_shader(device, "relic-ssr-filter-shader", Some(msaa), &filter_src);
        let composite_src = format!(
            "{SSR_UNIFORMS_WGSL}\n{}",
            if use_f16 {
                SSR_COMPOSITE_F16_WGSL
            } else {
                SSR_COMPOSITE_WGSL
            }
        );
        let composite_shader = fullscreen_shader_maybe_f16(
            device,
            "relic-ssr-composite-shader",
            Some(msaa),
            use_f16,
            &composite_src,
        );

        let hiz_mip0_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ssr-hiz-mip0-bgl"),
            entries: &[uniform_entry(0, frag), depth_entry(1, msaa)],
        });
        let hiz_down_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ssr-hiz-down-bgl"),
            entries: &[unfilterable_float_entry(0)],
        });
        let pyramid_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ssr-pyramid-bgl"),
            entries: &[sampled_texture_entry(0), sampler_entry(1)],
        });
        let trace_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ssr-trace-bgl"),
            entries: &[
                uniform_entry(0, frag),
                depth_entry(1, msaa),
                unfilterable_float_entry(2),
                sampled_texture_entry(3),
                sampled_texture_entry(4),
                depth_entry(5, false),
            ],
        });
        let filter_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ssr-filter-bgl"),
            entries: &[
                uniform_entry(0, frag),
                depth_entry(1, msaa),
                sampled_texture_entry(2),
                sampled_texture_entry(3),
                sampled_texture_entry(4),
                sampled_texture_entry(5),
                depth_entry(6, false),
                sampled_texture_entry(7),
                sampler_entry(8),
                sampled_texture_entry(9),
                sampled_texture_entry(10),
                depth_entry(11, false),
            ],
        });
        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ssr-composite-bgl"),
            entries: &[
                uniform_entry(0, frag),
                depth_entry(1, msaa),
                sampled_texture_entry(2),
                sampled_texture_entry(3),
                sampled_texture_entry(4),
                sampled_texture_entry(5),
                sampled_texture_entry(6),
                depth_entry(7, false),
                sampler_entry(8),
            ],
        });

        SsrPipelines {
            msaa,
            hdr_format,
            hiz_mip0: fullscreen_pipeline(
                device,
                "relic-ssr-hiz-mip0-pipeline",
                &hiz_mip0_bgl,
                &hiz_mip0_shader,
                "fs_hiz_mip0",
                HIZ_FORMAT,
            ),
            hiz_down: fullscreen_pipeline(
                device,
                "relic-ssr-hiz-down-pipeline",
                &hiz_down_bgl,
                &hiz_down_shader,
                "fs_hiz_down",
                HIZ_FORMAT,
            ),
            pyramid_down: fullscreen_pipeline(
                device,
                "relic-ssr-pyramid-pipeline",
                &pyramid_bgl,
                &pyramid_shader,
                "fs_pyramid_down",
                hdr_format,
            ),
            trace: fullscreen_pipeline(
                device,
                "relic-ssr-trace-pipeline",
                &trace_bgl,
                &trace_shader,
                "fs_ssr_trace",
                SSR_HIT_HISTORY_FORMAT,
            ),
            filter: fullscreen_pipeline(
                device,
                "relic-ssr-filter-pipeline",
                &filter_bgl,
                &filter_shader,
                "fs_ssr_filter",
                SSR_HIT_HISTORY_FORMAT,
            ),
            composite: fullscreen_pipeline(
                device,
                "relic-ssr-composite-pipeline",
                &composite_bgl,
                &composite_shader,
                "fs_ssr_composite",
                hdr_format,
            ),
            hiz_mip0_bgl,
            hiz_down_bgl,
            pyramid_bgl,
            trace_bgl,
            filter_bgl,
            composite_bgl,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "postfx-extended")]
    #[test]
    fn ssr_uniforms_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<SsrUniforms>(), 288);
        assert_eq!(std::mem::size_of::<SsrUniforms>() % 16, 0);
    }

    #[test]
    fn disabled_or_zero_strength_ssr_is_inactive() {
        assert!(SsrConfig::new().active());
        assert!(SsrConfig::new().temporal);
        assert!(!SsrConfig::new().with_temporal(false).temporal);
        assert!(!SsrConfig::disabled().active());
        assert!(!SsrConfig::new().with_intensity(0.0).active());
        assert!(!SsrConfig::new().with_max_roughness(0.0).active());
    }
}
