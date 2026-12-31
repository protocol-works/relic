//! Volumetric light shafts ([`LightShaftConfig`]): a ray march from the camera through a uniform
//! (or room-AABB-clipped) haze that samples the shadow maps and projected stained-glass / cookie
//! gobos of the scene's lights, so light passing occluders or colored windows forms visible beams.
//!
//! The march runs at half resolution with a dithered start offset per pixel, is smoothed by a
//! depth-aware separable blur, and is added to the HDR color through a depth-aware upsample.

#[cfg(feature = "postfx-extended")]
use bytemuck::{Pod, Zeroable};
#[cfg(feature = "postfx-extended")]
use glam::Mat4;
#[cfg(feature = "postfx-extended")]
use relic_core::Camera;

#[cfg(feature = "postfx-extended")]
use super::cloud_shadow::{CloudShadowBinding, CloudShadowFallback};
pub use super::shafts_config::{
    LightShaftConfig, LightShaftLights, LightShaftSources, MAX_LIGHT_SHAFT_LIGHTS,
    MAX_LIGHT_SHAFT_STEPS,
};
#[cfg(feature = "postfx-extended")]
use super::shafts_config::{VolumetricGoboFallback, pack_volumetric_bounds};
#[cfg(feature = "postfx-extended")]
use super::stbn::StbnLut;
#[cfg(feature = "postfx-extended")]
mod f16_wgsl;

#[cfg(feature = "postfx-extended")]
use self::f16_wgsl::{SHAFT_BLUR_F16_WGSL, SHAFT_BLUR_TEMPORAL_F16_WGSL, SHAFT_COMPOSITE_F16_WGSL};
#[cfg(feature = "postfx-extended")]
use super::shafts_wgsl::{
    SHAFT_BLUR_TEMPORAL_WGSL, SHAFT_BLUR_WGSL, SHAFT_COMMON_WGSL, SHAFT_COMPOSITE_WGSL,
    SHAFT_MARCH_FAST_WGSL, SHAFT_MARCH_WGSL,
};
#[cfg(feature = "postfx-extended")]
use super::stage::{
    Attachment, StageCx, buffer_entry, depth_entry, fullscreen_pass, fullscreen_pipeline,
    fullscreen_shader, fullscreen_shader_maybe_f16, sampler_bind, sampler_entry, uniform_buffer,
    view_entry,
};
#[cfg(feature = "postfx-extended")]
use super::taa::is_camera_cut;
#[cfg(feature = "postfx-extended")]
use super::{HDR_COLOR_FORMAT, create_fullscreen_pipeline};
#[cfg(feature = "postfx-extended")]
use crate::context::uniform_entry;
#[cfg(feature = "postfx-extended")]
use crate::irradiance_volume::SpotGoboBinding;
#[cfg(feature = "postfx-extended")]
use crate::mesh::{GpuLight, GpuSpotGobo, MAX_SPOT_GOBOS};
#[cfg(feature = "postfx-extended")]
use crate::shadow::{GpuShadowSlot, MAX_SHADOW_MAPS};
#[cfg(feature = "postfx-extended")]
use crate::texture::sampled_texture_entry;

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
    /// `[min_x, min_y, min_z, enabled]` world-space AABB minimum (`enabled = 1.0` when active).
    bounds_min: [f32; 4],
    /// `[max_x, max_y, max_z, 0.0]` world-space AABB maximum.
    bounds_max: [f32; 4],
    /// World → sun-space orthographic clip matrix for cloud-shadowed god-rays.
    cloud_shadow_matrix: [[f32; 4]; 4],
    /// `[enabled, shadow_strength, surface_shadow, shadow_extent]`.
    cloud_shadow_params: [f32; 4],
    /// Per-light gobo slot index (`-1` when the shaft light has no gobo, `0..7` otherwise).
    light_gobo_slots: [i32; MAX_LIGHT_SHAFT_LIGHTS],
    lights: [GpuLight; MAX_LIGHT_SHAFT_LIGHTS],
    shadows: [GpuShadowSlot; MAX_SHADOW_MAPS],
    gobos: [GpuSpotGobo; MAX_SPOT_GOBOS],
}

#[cfg(feature = "postfx-extended")]
#[derive(Debug)]
struct ShaftPipelines {
    msaa: bool,
    hdr_format: wgpu::TextureFormat,
    march_bgl: wgpu::BindGroupLayout,
    march: wgpu::RenderPipeline,
    march_fast: wgpu::RenderPipeline,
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
    /// Half-resolution `Rgba16Float` march output (`.a` = linear view distance), and destination
    /// of the non-temporal vertical blur.
    march: Attachment,
    /// Half-resolution `Rgba16Float` destination of the horizontal blur.
    blur: Attachment,
    /// Ping-pong half-resolution `Rgba16Float` history buffers allocated only when `temporal` is
    /// enabled.
    history: Option<[Attachment; 2]>,
}

#[cfg(feature = "postfx-extended")]
#[derive(Debug)]
struct ShaftBindGroups {
    /// Upstream full-resolution HDR color view into which `shafts:composite` blends additively.
    dst_color: wgpu::TextureView,
    /// The shadow atlas view the march bind group was built with.
    atlas: wgpu::TextureView,
    /// The spotlight gobo binding the march bind group was built with.
    gobo: Option<SpotGoboBinding>,
    /// The cloud shadow view the march bind group was built with.
    cloud_shadow: Option<wgpu::TextureView>,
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
    gobo_fallback: VolumetricGoboFallback,
    cloud_fallback: CloudShadowFallback,
    stbn: StbnLut,
    pipelines: Option<ShaftPipelines>,
    targets: Option<ShaftTargets>,
    bind_groups: Option<ShaftBindGroups>,
    prev_camera: Option<Camera>,
    prev_bounds: Option<([f32; 3], [f32; 3])>,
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
            gobo_fallback: VolumetricGoboFallback::new(device, "relic-shafts"),
            cloud_fallback: CloudShadowFallback::new(device, "relic-shafts-cloud-fallback"),
            stbn: StbnLut::new(device, "relic-shafts-stbn"),
            pipelines: None,
            targets: None,
            bind_groups: None,
            prev_camera: None,
            prev_bounds: None,
            prev_view_proj: Mat4::IDENTITY,
            frame_index: 0,
            history_idx: 0,
            history_valid: false,
        }
    }

    /// Whether the stage's GPU pipelines are already compiled for `(msaa, hdr_format)`.
    pub(super) fn has_pipelines_for(&self, msaa: bool, hdr_format: wgpu::TextureFormat) -> bool {
        self.pipelines
            .as_ref()
            .is_some_and(|p| p.msaa == msaa && p.hdr_format == hdr_format)
    }

    /// Pre-compiles the stage's GPU ray-march, blur, and composite pipelines for
    /// `(msaa, hdr_format)`.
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

    /// Allocates the targets and bind groups, returning the stage's output color view.
    pub(super) fn prepare(
        &mut self,
        cx: &StageCx<'_>,
        color: &wgpu::TextureView,
        sources: &LightShaftSources,
        temporal: bool,
        cloud_shadow: Option<&CloudShadowBinding>,
    ) -> wgpu::TextureView {
        self.cloud_fallback.ensure_uploaded(cx.queue);
        self.stbn.ensure_uploaded(cx.queue);
        let src_cloud = cloud_shadow.map(|b| &b.view);
        if self
            .pipelines
            .as_ref()
            .is_none_or(|p| p.msaa != cx.msaa || p.hdr_format != cx.hdr_format)
        {
            self.pipelines = Some(Self::build_pipelines(cx.device, cx.msaa, cx.hdr_format));
            self.bind_groups = None;
        }
        let (hw, hh) = (cx.width.div_ceil(2), cx.height.div_ceil(2));
        let targets = self.targets.get_or_insert_with(|| {
            let half = |label| Attachment::new(cx.device, label, hw, hh, HDR_COLOR_FORMAT);
            ShaftTargets {
                march: half("relic-shafts-march"),
                blur: half("relic-shafts-blur"),
                history: temporal.then(|| {
                    [
                        half("relic-shafts-history-0"),
                        half("relic-shafts-history-1"),
                    ]
                }),
            }
        });
        let mut history_changed = false;
        if temporal && targets.history.is_none() {
            let half = |label| Attachment::new(cx.device, label, hw, hh, HDR_COLOR_FORMAT);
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
            || self.bind_groups.as_ref().is_some_and(|b| {
                b.dst_color != *color
                    || b.atlas != sources.atlas
                    || b.gobo != sources.gobo
                    || b.cloud_shadow.as_ref() != src_cloud
            })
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
            let (gobo_view, gobo_sampler) = self.gobo_fallback.resolve(sources.gobo.as_ref());
            let cloud_view = src_cloud.unwrap_or_else(|| self.cloud_fallback.view());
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
                        &[ubo.clone(), depth.clone(), view_entry(2, curr)],
                    );
                    (blur_v_t, comp_t)
                })
            });
            self.bind_groups = Some(ShaftBindGroups {
                dst_color: color.clone(),
                atlas: sources.atlas.clone(),
                gobo: sources.gobo.clone(),
                cloud_shadow: src_cloud.cloned(),
                march: group(
                    "relic-shafts-march-bg",
                    &pipes.march_bgl,
                    &[
                        ubo.clone(),
                        depth.clone(),
                        view_entry(2, &sources.atlas),
                        sampler_bind(3, &sources.sampler),
                        view_entry(4, gobo_view),
                        sampler_bind(5, gobo_sampler),
                        view_entry(6, self.stbn.view()),
                        view_entry(7, cloud_view),
                        sampler_bind(8, cx.sampler),
                    ],
                ),
                blur_h: group(
                    "relic-shafts-blur-h-bg",
                    &pipes.blur_bgl,
                    &[ubo.clone(), view_entry(2, &targets.march.view)],
                ),
                blur_v: group(
                    "relic-shafts-blur-v-bg",
                    &pipes.blur_bgl,
                    &[ubo.clone(), view_entry(2, &targets.blur.view)],
                ),
                composite: group(
                    "relic-shafts-composite-bg",
                    &pipes.composite_bgl,
                    &[ubo, depth, view_entry(2, &targets.march.view)],
                ),
                temporal: temporal_bgs,
            });
        }
        color.clone()
    }

    /// Records the march, both blur directions (with fused temporal reprojection when enabled),
    /// and the composite.
    pub(super) fn encode(
        &mut self,
        cx: &StageCx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
        cfg: &LightShaftConfig,
        sources: &LightShaftSources,
        cloud_shadow: Option<&CloudShadowBinding>,
    ) {
        let (Some(pipes), Some(targets), Some(groups)) =
            (&self.pipelines, &self.targets, &self.bind_groups)
        else {
            return;
        };
        let proj = cx.camera.proj_matrix();
        let view_proj = proj * cx.camera.view_matrix();
        let mut lights = [GpuLight::zeroed(); MAX_LIGHT_SHAFT_LIGHTS];
        let mut light_gobo_slots = [-1_i32; MAX_LIGHT_SHAFT_LIGHTS];
        let has_gobo_tex = sources.gobo.is_some();
        let mut count = 0;
        for (light, gobo_slot) in sources.lights.selected(cfg.spot_lights) {
            lights[count] = *light;
            light_gobo_slots[count] = if has_gobo_tex { gobo_slot } else { -1 };
            count += 1;
        }
        let camera_cut = self
            .prev_camera
            .as_ref()
            .is_none_or(|prev| is_camera_cut(prev, cx.camera));
        let bounds_changed = self.prev_bounds != cfg.bounds;
        let use_temporal = cfg.temporal && targets.history.is_some() && groups.temporal.is_some();
        let history_valid = use_temporal && self.history_valid && !camera_cut && !bounds_changed;
        let frame_phase = if use_temporal {
            (self.frame_index % 64) as f32
        } else {
            0.0
        };
        let (hw, hh) = (targets.march.width as f32, targets.march.height as f32);
        let (bounds_min, bounds_max) = pack_volumetric_bounds(cfg.bounds);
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
                1.0,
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
            bounds_min,
            bounds_max,
            cloud_shadow_matrix: cloud_shadow
                .map_or(Mat4::IDENTITY.to_cols_array_2d(), |b| b.matrix),
            cloud_shadow_params: cloud_shadow.map_or([0.0; 4], |b| b.params),
            light_gobo_slots,
            lights,
            shadows: sources.lights.slots,
            gobos: sources.lights.gobos,
        };
        crate::upload::write_buffer_maybe_belt(
            cx.queue,
            encoder,
            belt,
            &self.ubo,
            0,
            bytemuck::bytes_of(&uniforms),
        );
        let can_use_fast_march = cloud_shadow.is_none()
            && !has_gobo_tex
            && lights[..count].iter().all(|l| {
                if l.pos_kind[3] >= 0.5 {
                    return true;
                }
                let cascades = (l.spot_shadow[0] + 0.5).clamp(1.0, 4.0) as usize;
                if cascades > 3 {
                    return false;
                }
                let base_slot = (l.spot_shadow[2].max(0.0) + 0.5) as usize;
                (0..cascades).all(|c| {
                    let m = &sources.lights.slots[(base_slot + c).min(MAX_SHADOW_MAPS - 1)]
                        .light_view_proj;
                    m[0][3].abs() < 1e-4
                        && m[1][3].abs() < 1e-4
                        && m[2][3].abs() < 1e-4
                        && (m[3][3] - 1.0).abs() < 1e-4
                })
            });
        fullscreen_pass(
            encoder,
            "relic-shafts-march-pass",
            &targets.march.view,
            if can_use_fast_march {
                &pipes.march_fast
            } else {
                &pipes.march
            },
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
        let encode_composite = |encoder: &mut wgpu::CommandEncoder, bg: &wgpu::BindGroup| {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("relic-shafts-composite-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &groups.dst_color,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: cx.sub_timestamps("light shafts", "shafts:composite"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipes.composite);
            pass.set_bind_group(0, bg, &[]);
            pass.draw(0..3, 0..1);
        };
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
            encode_composite(encoder, comp_bg);
            self.history_idx = 1 - curr;
            self.frame_index = self.frame_index.wrapping_add(1);
            self.prev_camera = Some(*cx.camera);
            self.prev_bounds = cfg.bounds;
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
            encode_composite(encoder, &groups.composite);
            self.history_valid = false;
        }
    }

    /// Frees the screen-sized targets (the compiled pipelines stay warm) and resets temporal
    /// history.
    pub(super) fn release(&mut self) {
        self.targets = None;
        self.bind_groups = None;
        self.reset_history();
    }

    /// Forgets the beams accumulated so far: the next frame starts them over.
    pub(super) fn reset_history(&mut self) {
        self.prev_camera = None;
        self.prev_bounds = None;
        self.frame_index = 0;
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
            t.march.bytes() + t.blur.bytes() + hist
        })
    }

    fn build_pipelines(
        device: &wgpu::Device,
        msaa: bool,
        hdr_format: wgpu::TextureFormat,
    ) -> ShaftPipelines {
        let use_f16 = crate::context::supports_shader_f16(device);
        let depth_shader = |label, body: &str| {
            let source = format!("{SHAFT_COMMON_WGSL}\n{body}");
            fullscreen_shader(device, label, Some(msaa), &source)
        };
        let depth_shader_opt_f16 = |label, f32_body: &str, f16_body: &str| {
            let body = if use_f16 { f16_body } else { f32_body };
            let source = format!("{SHAFT_COMMON_WGSL}\n{body}");
            fullscreen_shader_maybe_f16(device, label, Some(msaa), use_f16, &source)
        };
        let nodepth_shader_opt_f16 = |label, f32_body: &str, f16_body: &str| {
            let body = if use_f16 { f16_body } else { f32_body };
            let source = format!("{SHAFT_COMMON_WGSL}\n{body}");
            fullscreen_shader_maybe_f16(device, label, None, use_f16, &source)
        };
        let depth_layout = |label, extra: &[wgpu::BindGroupLayoutEntry]| {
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
        let half_pipeline = |label, bgl, module, entry| {
            fullscreen_pipeline(device, label, bgl, module, entry, HDR_COLOR_FORMAT)
        };

        let march_bgl = depth_layout(
            "relic-shafts-march-bgl",
            &[
                depth_entry(2, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                sampled_texture_entry(4),
                sampler_entry(5),
                sampled_texture_entry(6),
                sampled_texture_entry(7),
                sampler_entry(8),
            ],
        );
        let blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-shafts-blur-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                sampled_texture_entry(2),
            ],
        });
        let blur_v_temporal_bgl = depth_layout(
            "relic-shafts-blur-v-temporal-bgl",
            &[
                sampled_texture_entry(2),
                sampled_texture_entry(3),
                sampler_entry(4),
            ],
        );
        let composite_bgl = depth_layout("relic-shafts-composite-bgl", &[sampled_texture_entry(2)]);
        let march_shader = depth_shader("relic-shafts-march-shader", SHAFT_MARCH_WGSL);
        let march_fast_shader =
            depth_shader("relic-shafts-march-fast-shader", SHAFT_MARCH_FAST_WGSL);
        let blur_shader = nodepth_shader_opt_f16(
            "relic-shafts-blur-shader",
            SHAFT_BLUR_WGSL,
            SHAFT_BLUR_F16_WGSL,
        );
        let blur_temporal_shader = depth_shader_opt_f16(
            "relic-shafts-blur-temporal-shader",
            SHAFT_BLUR_TEMPORAL_WGSL,
            SHAFT_BLUR_TEMPORAL_F16_WGSL,
        );
        let composite_shader = depth_shader_opt_f16(
            "relic-shafts-composite-shader",
            SHAFT_COMPOSITE_WGSL,
            SHAFT_COMPOSITE_F16_WGSL,
        );
        let composite_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-shafts-composite-pl"),
            bind_group_layouts: &[Some(&composite_bgl)],
            immediate_size: 0,
        });
        let additive_rgb = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let composite = create_fullscreen_pipeline(
            device,
            "relic-shafts-composite-pipeline",
            &composite_pl,
            &composite_shader,
            "fs_composite",
            hdr_format,
            Some(additive_rgb),
        );
        ShaftPipelines {
            msaa,
            hdr_format,
            march: half_pipeline(
                "relic-shafts-march-pipeline",
                &march_bgl,
                &march_shader,
                "fs_march",
            ),
            march_fast: half_pipeline(
                "relic-shafts-march-fast-pipeline",
                &march_bgl,
                &march_fast_shader,
                "fs_march_fast",
            ),
            blur_h: half_pipeline(
                "relic-shafts-blur-h-pipeline",
                &blur_bgl,
                &blur_shader,
                "fs_blur_h",
            ),
            blur_v: half_pipeline(
                "relic-shafts-blur-v-pipeline",
                &blur_bgl,
                &blur_shader,
                "fs_blur_v",
            ),
            blur_v_temporal: half_pipeline(
                "relic-shafts-blur-v-temporal-pipeline",
                &blur_v_temporal_bgl,
                &blur_temporal_shader,
                "fs_blur_v_temporal",
            ),
            composite,
            march_bgl,
            blur_bgl,
            blur_v_temporal_bgl,
            composite_bgl,
        }
    }
}

#[cfg(test)]
#[cfg(feature = "postfx-extended")]
mod spot_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::SceneLighting;

    #[cfg(feature = "postfx-extended")]
    #[test]
    fn shaft_uniforms_are_16_byte_aligned_and_within_downlevel_budget() {
        assert_eq!(std::mem::size_of::<ShaftUniforms>(), 2528);
        assert_eq!(std::mem::size_of::<ShaftUniforms>() % 16, 0);
        assert!(std::mem::size_of::<ShaftUniforms>() <= 16_384);
    }

    #[test]
    fn sky_mask_temporal_and_bounds_default_off_and_builders_toggle_them() {
        let cfg = LightShaftConfig::new();
        assert!(!cfg.sky_mask);
        assert!(cfg.with_sky_mask(true).sky_mask);
        assert!(!cfg.with_sky_mask(true).with_sky_mask(false).sky_mask);
        assert!(!cfg.temporal);
        assert!(cfg.with_temporal(true).temporal);
        assert!(!cfg.with_temporal(true).with_temporal(false).temporal);
        assert_eq!(cfg.bounds, None);
        let bounded = cfg.with_bounds([-4.0, 0.0, -3.0], [4.0, 5.0, 3.0]);
        assert_eq!(bounded.bounds, Some(([-4.0, 0.0, -3.0], [4.0, 5.0, 3.0])));
        assert_eq!(bounded.without_bounds().bounds, None);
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
    fn only_shadowed_or_gobo_directional_and_spot_lights_form_shafts() {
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
        assert!(!lights.has_gobo());
        assert!(lights.any(false));
        assert_eq!(lights.selected(true).count(), 2);
        assert_eq!(lights.selected(false).count(), 1);

        let unshadowed = SceneLighting {
            lights: vec![sun, spot, point],
            ..SceneLighting::default()
        };
        assert!(!LightShaftLights::from_lighting(&unshadowed).any(true));

        let with_gobo =
            unshadowed.with_spot_gobo(1, 0, GpuSpotGobo::new(Mat4::IDENTITY, [0.0, 0.0], 1.0));
        let gobo_lights = LightShaftLights::from_lighting(&with_gobo);
        assert_eq!(gobo_lights.count, 1);
        assert!(gobo_lights.has_gobo());
        assert_eq!(gobo_lights.gobo_slots[0], 0);
    }
}
