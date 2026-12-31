//! Spatiotemporal Reservoir Resampling for Direct Illumination ([`RestirDiPass`]).
//!
//! Evaluates up to [`MAX_RESTIR_DI_LIGHTS`] (`2,048`) dynamic point, spot, and emissive-mesh
//! lights in `O(1)` per pixel via compact 16-byte [`Reservoir`] storage buffers:
//! 1. **Pass 1 (`cs_restir_initial`)**: streams `M = 32` stratified `O(1)` Vose alias-table
//!    candidates per pixel using PCG + `64 × 64` Spatiotemporal Blue Noise (`STBN`), evaluates the
//!    Cook-Torrance GGX target PDF `p_hat`, and runs stackless skip-pointer proxy BVH +
//!    screen-space depth visibility reuse on the winning sample.
//! 2. **Pass 2 (`cs_restir_temporal`)**: reprojects via previous camera & depth, checks
//!    plane-distance depth + normal + roughness similarity, clamps `M_prev <= 20 * M_curr`, and
//!    merges with unbiased Balance-Heuristic MIS weights.
//! 3. **Pass 3 (`cs_restir_spatial`)**: 2-pass 5-tap STBN-rotated Vogel disk neighbor reuse with
//!    depth/normal guards and Lin et al. (SIGGRAPH 2022) unbiased Pairwise MIS weights.
//! 4. **Pass 4 (`fs_restir_resolve`)**: fullscreen additive Cook-Torrance GGX + Turquin
//!    multi-scattering resolve (zero `STORAGE_BINDING` on HDR/LDR render targets).
//!
//! On non-compute builds or downlevel adapters lacking storage buffers (`!supports_restir_di_compute`),
//! [`RestirDiPass`] degrades gracefully to a zero-cost no-op while [`crate::Renderer`] automatically
//! shades the dynamic lights through its forward clustered path.

#[cfg(any(feature = "compute", test))]
mod compute_wgsl;
#[cfg(feature = "compute")]
mod gbuffer;
#[cfg(any(feature = "compute", test))]
mod gbuffer_wgsl;
mod lights;
#[cfg(any(feature = "compute", test))]
mod resolve_wgsl;
#[cfg(feature = "compute")]
mod resources;
#[cfg(any(feature = "compute", test))]
mod spatial_wgsl;

use bytemuck::{Pod, Zeroable};
#[cfg(feature = "compute")]
use glam::Mat4;
use relic_core::{Camera, PointLight, Scene};

use crate::color_hook::ColorHookBinding;
use crate::context::TargetFormats;
#[cfg(feature = "compute")]
use crate::target::OffscreenTarget;
#[cfg(feature = "compute")]
use crate::timing::{PassTimer, sub_compute_pass_writes, sub_pass_writes};

#[cfg(feature = "compute")]
pub use gbuffer::RestirGbufferPipelines;
pub use lights::{MAX_RESTIR_BVH_LEAVES, MAX_RESTIR_BVH_NODES};
pub use relic_core::{
    DEFAULT_RESTIR_INITIAL_CANDIDATES, DEFAULT_RESTIR_SPATIAL_PASSES, DEFAULT_RESTIR_SPATIAL_TAPS,
    DEFAULT_RESTIR_TEMPORAL_M_CAP, MAX_RESTIR_DI_LIGHTS, MAX_RESTIR_INITIAL_CANDIDATES,
    MAX_RESTIR_SPATIAL_PASSES, MAX_RESTIR_SPATIAL_TAPS, MIN_RESTIR_INITIAL_CANDIDATES,
    MIN_RESTIR_SPATIAL_TAPS, RestirDiConfig,
};

#[cfg(feature = "compute")]
use gbuffer::GbufUniforms;
use lights::RestirSceneExtractor;
#[cfg(feature = "compute")]
use resources::{FinalReservoirSource, RestirGpuResources};

/// Compact 16-byte GPU reservoir storing one streaming RIS / ReSTIR DI sample per pixel.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Reservoir {
    /// Winning candidate light index in `0..light_count`.
    pub light_idx: u32,
    /// Accumulated streaming resampling weight sum (`sum_i w_i`).
    pub w_sum: f32,
    /// Effective candidate confidence count `M`.
    pub m: u32,
    /// Unbiased RIS realization weight `W = w_sum / p_hat(light_idx)` (`0.0` when occluded/empty).
    pub weight: f32,
}

const _: () = assert!(std::mem::size_of::<Reservoir>() == 16);
const _: () = assert!(std::mem::size_of::<Reservoir>().is_multiple_of(16));

/// 64-byte GPU dynamic emitter + `O(1)` Vose alias-table slot uploaded to [`RestirDiPass`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuRestirLight {
    /// `xyz` = world position; `w` = cutoff range (`0.0` = infinite `1 / d^2`).
    pub pos_range: [f32; 4],
    /// `rgb` = linear RGB radiant intensity (`color * intensity`); `w` = Vose alias source PMF.
    pub color_pdf: [f32; 4],
    /// `xyz` = unit spot emission axis; `w` = `cos(outer_angle)` (`< -1.5` for omnidirectional).
    pub dir_cos_outer: [f32; 4],
    /// Vose alias coin threshold `q_i in [0.0, 1.0]`.
    pub alias_prob: f32,
    /// Secondary alias light index selected when `u_coin >= alias_prob`.
    pub alias_idx: u32,
    /// `1.0 / max(cos(inner_angle) - cos(outer_angle), 1e-4)` (`0.0` for point emitters).
    pub inv_cone_delta: f32,
    /// Finite emitter radius clamping near-field `1 / max(d^2, r^2)` singularities.
    pub emitter_radius: f32,
}

const _: () = assert!(std::mem::size_of::<GpuRestirLight>() == 64);
const _: () = assert!(std::mem::size_of::<GpuRestirLight>().is_multiple_of(16));

/// 32-byte stackless preorder skip-pointer BVH node for GPU visibility reuse.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuRestirBvhNode {
    /// World-space AABB minimum corner.
    pub aabb_min: [f32; 3],
    /// Preorder node index jumped to when a ray misses [`Self::aabb_min`]..=[`Self::aabb_max`].
    pub miss_idx: u32,
    /// World-space AABB maximum corner.
    pub aabb_max: [f32; 3],
    /// `0` = internal node (`hit -> idx + 1`), `1` = solid box leaf, `2` = solid sphere leaf.
    pub primitive_kind: u32,
}

const _: () = assert!(std::mem::size_of::<GpuRestirBvhNode>() == 32);
const _: () = assert!(std::mem::size_of::<GpuRestirBvhNode>().is_multiple_of(16));

/// 384-byte uniform block shared across ReSTIR DI's compute and fullscreen resolve passes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct RestirUniforms {
    /// Current frame world → clip matrix.
    pub view_proj: [[f32; 4]; 4],
    /// Current frame clip → world matrix.
    pub inv_view_proj: [[f32; 4]; 4],
    /// Previous frame world → clip matrix for temporal reprojection.
    pub prev_view_proj: [[f32; 4]; 4],
    /// Previous frame clip → world matrix for temporal surface reconstruction.
    pub prev_inv_view_proj: [[f32; 4]; 4],
    /// `xyz` = current camera eye; `w` = `1.0` when outputting linear HDR else `0.0`.
    pub camera_pos_hdr: [f32; 4],
    /// `xyz` = previous frame camera eye; `w` = `0.0`.
    pub prev_camera_pos: [f32; 4],
    /// `[width, height, 1.0 / width, 1.0 / height]` of the full-resolution G-buffer & target.
    pub viewport: [f32; 4],
    /// `[spatial_radius_px, depth_threshold, normal_threshold, intensity]`.
    pub params_a: [f32; 4],
    /// `[firefly_clamp, multi_scattering_ggx, direct_exposure, spatial_radius_scale]`.
    pub params_b: [f32; 4],
    /// `[light_count, bvh_node_count, initial_candidates, temporal_m_cap]`.
    pub counts_a: [u32; 4],
    /// `[frame_index, spatial_taps, bitflags (bit0=temporal_valid, bit1=visibility_reuse), spatial_pass_idx]`.
    pub counts_b: [u32; 4],
    /// `[res_width, res_height, res_scale (1 or 2), jitter_packed (curr_xy | (prev_xy << 2))]`.
    pub res_dims: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<RestirUniforms>() == 384);
const _: () = assert!(std::mem::size_of::<RestirUniforms>().is_multiple_of(16));
const _: () = assert!(std::mem::size_of::<RestirUniforms>() <= 16_384);

/// Per-frame diagnostic telemetry reported by [`RestirDiPass::stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RestirDiStats {
    /// Dynamic emitters evaluated in `O(1)` per pixel (`0..=2048`).
    pub light_count: u32,
    /// Nodes in the stackless skip-pointer visibility BVH.
    pub bvh_node_count: u32,
    /// Initial RIS candidates streamed per pixel (`M`).
    pub initial_candidates: u32,
    /// Spatial neighbor reuse passes executed this frame (`0..=2`).
    pub spatial_passes: u32,
    /// Whether valid temporal reservoir history was merged this frame.
    pub temporal_active: bool,
    /// Whether GPU ReSTIR DI compute + resolve executed (`false` on downlevel fallback).
    pub used_gpu_compute: bool,
}

/// Returns `true` when `device` supports the baseline WebGPU storage-buffer and compute-workgroup
/// limits required by [`RestirDiPass`] (`max_storage_buffers_per_shader_stage >= 4`, zero storage
/// textures required).
#[cfg(feature = "compute")]
#[inline]
pub fn supports_restir_di_compute(device: &wgpu::Device) -> bool {
    crate::supports_compute(device)
}

/// Spatiotemporal Reservoir Resampling Direct Illumination (`ReSTIR DI`) pass.
#[derive(Debug)]
pub struct RestirDiPass {
    #[cfg(feature = "compute")]
    hook: Option<ColorHookBinding>,
    formats: TargetFormats,
    extractor: RestirSceneExtractor,
    #[cfg(feature = "compute")]
    gpu: Option<RestirGpuResources>,
    #[cfg(feature = "compute")]
    active_slot: usize,
    #[cfg(feature = "compute")]
    history_valid: bool,
    #[cfg(feature = "compute")]
    prev_scene_id: u64,
    #[cfg(feature = "compute")]
    prev_view_proj: Mat4,
    #[cfg(feature = "compute")]
    prev_inv_view_proj: Mat4,
    #[cfg(feature = "compute")]
    prev_camera_pos: [f32; 3],
    #[cfg(feature = "compute")]
    prev_jitter_bits: u32,
    #[cfg(feature = "compute")]
    frame_counter: u32,
    #[cfg(feature = "compute")]
    pending_config: Option<RestirDiConfig>,
    #[cfg(feature = "compute")]
    pending_uniforms: RestirUniforms,
    #[cfg(feature = "compute")]
    pending_gbuf_uniforms: GbufUniforms,
    #[cfg(feature = "compute")]
    final_source: FinalReservoirSource,
    active_resolve: bool,
    stats: RestirDiStats,
}

impl RestirDiPass {
    /// Creates a new [`RestirDiPass`] targeting `formats`.
    pub fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        Self::with_hook(device, formats, None)
    }

    pub(crate) fn with_hook(
        device: &wgpu::Device,
        formats: TargetFormats,
        hook: Option<&ColorHookBinding>,
    ) -> Self {
        #[cfg(not(feature = "compute"))]
        let _ = (device, hook);
        #[cfg(feature = "compute")]
        let gpu = RestirGpuResources::try_new(device, formats, hook);

        Self {
            #[cfg(feature = "compute")]
            hook: hook.cloned(),
            formats,
            extractor: RestirSceneExtractor::default(),
            #[cfg(feature = "compute")]
            gpu,
            #[cfg(feature = "compute")]
            active_slot: 0,
            #[cfg(feature = "compute")]
            history_valid: false,
            #[cfg(feature = "compute")]
            prev_scene_id: 0,
            #[cfg(feature = "compute")]
            prev_view_proj: Mat4::IDENTITY,
            #[cfg(feature = "compute")]
            prev_inv_view_proj: Mat4::IDENTITY,
            #[cfg(feature = "compute")]
            prev_camera_pos: [0.0; 3],
            #[cfg(feature = "compute")]
            prev_jitter_bits: 0,
            #[cfg(feature = "compute")]
            frame_counter: 0,
            #[cfg(feature = "compute")]
            pending_config: None,
            #[cfg(feature = "compute")]
            pending_uniforms: RestirUniforms::zeroed(),
            #[cfg(feature = "compute")]
            pending_gbuf_uniforms: GbufUniforms::zeroed(),
            #[cfg(feature = "compute")]
            final_source: FinalReservoirSource::WorkA,
            active_resolve: false,
            stats: RestirDiStats::default(),
        }
    }

    /// Whether GPU compute pipelines are available on this device.
    #[inline]
    pub fn is_gpu_supported(&self) -> bool {
        #[cfg(feature = "compute")]
        {
            self.gpu.is_some()
        }
        #[cfg(not(feature = "compute"))]
        {
            false
        }
    }

    /// Rebuilds attachment pipelines when `formats` changes while keeping reservoir history warm.
    pub fn ensure_formats(&mut self, device: &wgpu::Device, formats: TargetFormats) {
        #[cfg(not(feature = "compute"))]
        let _ = device;
        if self.formats != formats {
            self.formats = formats;
            #[cfg(feature = "compute")]
            if let Some(gpu) = &mut self.gpu {
                gpu.rebuild_formats(device, formats, self.hook.as_ref());
            }
        }
    }

    /// Clears temporal reservoir history so the next frame bootstraps from initial + spatial RIS.
    pub fn reset_history(&mut self) {
        #[cfg(feature = "compute")]
        {
            self.history_valid = false;
            self.frame_counter = 0;
        }
    }

    /// Per-frame diagnostic statistics from the most recently prepared frame.
    #[inline]
    pub fn stats(&self) -> RestirDiStats {
        self.stats
    }

    /// Frees screen-sized ping-pong G-buffer and reservoir buffers while keeping pipelines warm.
    pub(crate) fn release_transient_targets(&mut self) {
        #[cfg(feature = "compute")]
        if let Some(gpu) = &mut self.gpu {
            gpu.screen = None;
            self.history_valid = false;
        }
    }

    pub(crate) fn clear_frame(&mut self) {
        #[cfg(feature = "compute")]
        {
            self.pending_config = None;
        }
        self.active_resolve = false;
        self.stats = RestirDiStats::default();
    }

    #[inline]
    pub(crate) fn has_draws(&self) -> bool {
        self.active_resolve
    }

    #[inline]
    pub(crate) fn draw_count(&self) -> u32 {
        u32::from(self.active_resolve)
    }

    #[inline]
    pub(crate) fn triangle_count(&self) -> u64 {
        u64::from(self.active_resolve)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "prepares dynamic light alias table, visibility BVH, screen buffers, and temporal camera uniforms"
    )]
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        (scene, worlds, render_origin): (&Scene, &[glam::Mat4], glam::DVec3),
        dynamic_bounce_lights: &[PointLight],
        config: &RestirDiConfig,
        camera: &Camera,
        formats: TargetFormats,
        target_size: [u32; 2],
        hdr_output: bool,
        direct_exposure: f32,
    ) {
        self.ensure_formats(device, formats);
        let cfg = config.sanitized();
        if !cfg.active() {
            self.clear_frame();
            return;
        }

        self.extractor.extract(
            (scene, worlds, render_origin),
            dynamic_bounce_lights,
            cfg.include_emissive_meshes,
            cfg.visibility_reuse,
        );
        let light_count = self.extractor.lights().len() as u32;
        let bvh_node_count = self.extractor.bvh_nodes().len() as u32;
        if light_count == 0 {
            self.clear_frame();
            return;
        }

        #[cfg(not(feature = "compute"))]
        {
            let _ = (queue, camera, target_size, hdr_output, direct_exposure);
            self.active_resolve = false;
            self.stats = RestirDiStats {
                light_count,
                bvh_node_count,
                initial_candidates: cfg.initial_candidates,
                spatial_passes: 0,
                temporal_active: false,
                used_gpu_compute: false,
            };
        }

        #[cfg(feature = "compute")]
        {
            let Some(gpu) = &mut self.gpu else {
                self.active_resolve = false;
                self.stats = RestirDiStats {
                    light_count,
                    bvh_node_count,
                    initial_candidates: cfg.initial_candidates,
                    spatial_passes: 0,
                    temporal_active: false,
                    used_gpu_compute: false,
                };
                return;
            };

            gpu.ensure_stbn_uploaded(queue);
            let resized = gpu.ensure_screen_resources(
                device,
                target_size[0],
                target_size[1],
                cfg.full_res_reservoirs,
                self.hook.as_ref(),
            );
            if resized || self.prev_scene_id != scene.id() {
                self.history_valid = false;
                self.prev_scene_id = scene.id();
                self.active_slot = 0;
            } else {
                self.active_slot = 1 - self.active_slot;
            }
            let res_size = gpu.screen.as_ref().map_or((1, 1), |s| s.res_size);
            let res_scale = if cfg.full_res_reservoirs {
                1_u32
            } else {
                2_u32
            };
            // Stationary canonical cell anchor (`0`) so deterministic 4-tap bilateral upsampling
            // never oscillates cell centers at 15 Hz across frames.
            let curr_jitter_bits = 0_u32;
            let jitter_packed = curr_jitter_bits | (self.prev_jitter_bits << 2);

            queue.write_buffer(
                &gpu.lights_buf,
                0,
                bytemuck::cast_slice(self.extractor.lights()),
            );
            if bvh_node_count > 0 {
                queue.write_buffer(
                    &gpu.bvh_buf,
                    0,
                    bytemuck::cast_slice(self.extractor.bvh_nodes()),
                );
            }

            let vp = camera.view_proj();
            let inv_vp = vp.inverse();
            let temporal_active = cfg.temporal_reuse && self.history_valid;
            let w = target_size[0].max(1) as f32;
            let h = target_size[1].max(1) as f32;
            let flags = u32::from(temporal_active)
                | (u32::from(cfg.visibility_reuse) << 1)
                | (cfg.spatial_passes.min(2) << 2);

            let uniforms = RestirUniforms {
                view_proj: vp.to_cols_array_2d(),
                inv_view_proj: inv_vp.to_cols_array_2d(),
                prev_view_proj: self.prev_view_proj.to_cols_array_2d(),
                prev_inv_view_proj: self.prev_inv_view_proj.to_cols_array_2d(),
                camera_pos_hdr: [
                    camera.eye.x,
                    camera.eye.y,
                    camera.eye.z,
                    if hdr_output { 1.0 } else { 0.0 },
                ],
                prev_camera_pos: [
                    self.prev_camera_pos[0],
                    self.prev_camera_pos[1],
                    self.prev_camera_pos[2],
                    0.0,
                ],
                viewport: [w, h, 1.0 / w, 1.0 / h],
                params_a: [
                    cfg.spatial_radius_px,
                    cfg.depth_threshold,
                    cfg.normal_threshold,
                    cfg.intensity,
                ],
                params_b: [
                    cfg.firefly_clamp,
                    if scene.multi_scattering_ggx { 1.0 } else { 0.0 },
                    direct_exposure,
                    1.0,
                ],
                counts_a: [
                    light_count,
                    bvh_node_count,
                    cfg.initial_candidates,
                    cfg.temporal_m_cap,
                ],
                counts_b: [
                    self.frame_counter,
                    if cfg.spatial_passes >= 2 {
                        cfg.spatial_taps.min(3)
                    } else {
                        cfg.spatial_taps
                    },
                    flags,
                    0,
                ],
                res_dims: [res_size.0, res_size.1, res_scale, jitter_packed],
            };

            self.pending_uniforms = uniforms;
            self.pending_gbuf_uniforms = GbufUniforms {
                view_proj: vp.to_cols_array_2d(),
                camera_pos: [camera.eye.x, camera.eye.y, camera.eye.z, 1.0],
            };
            self.pending_config = Some(cfg);
            self.final_source = match cfg.spatial_passes {
                0 => FinalReservoirSource::HistorySlot,
                1 => FinalReservoirSource::WorkA,
                _ => FinalReservoirSource::WorkB,
            };
            self.active_resolve = true;
            self.stats = RestirDiStats {
                light_count,
                bvh_node_count,
                initial_candidates: cfg.initial_candidates,
                spatial_passes: cfg.spatial_passes,
                temporal_active,
                used_gpu_compute: true,
            };

            self.prev_view_proj = vp;
            self.prev_inv_view_proj = inv_vp;
            self.prev_camera_pos = camera.eye.to_array();
            self.prev_jitter_bits = curr_jitter_bits;
            self.history_valid = cfg.temporal_reuse;
            self.frame_counter = self.frame_counter.wrapping_add(1);
        }
    }

    /// Resolves `1×` scene depth, stamps the `1×` PBR material G-buffer via `stamp_gbuffer`, and
    /// dispatches Pass 1 (`Initial RIS + Visibility`), Pass 2 (`Temporal Reuse`), and Pass 3
    /// (`Spatial Reuse`) compute shaders.
    #[cfg(feature = "compute")]
    pub(crate) fn encode_passes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenTarget,
        belt: &mut crate::upload::StagingBelt,
        timer: Option<&PassTimer>,
        stamp_gbuffer: impl FnOnce(&mut wgpu::RenderPass<'_>, &RestirGbufferPipelines),
    ) {
        if !self.active_resolve {
            return;
        }
        let (Some(cfg), Some(gpu)) = (self.pending_config, &mut self.gpu) else {
            return;
        };
        let Some(screen) = &gpu.screen else {
            return;
        };
        let Some(src_depth) = target.depth_view() else {
            return;
        };
        if (target.width(), target.height()) != screen.size
            || target.samples() != gpu.gbuf_pipes.depth_samples
        {
            return;
        }

        let slot = self.active_slot;
        let gbuf = &screen.gbuf;

        // Upload uniforms through the frame's staging belt.
        crate::upload::write_buffer_maybe_belt(
            queue,
            encoder,
            Some(belt),
            &gpu.gbuf_pipes.gbuf_uniform_buf,
            0,
            bytemuck::bytes_of(&self.pending_gbuf_uniforms),
        );
        crate::upload::write_buffer_maybe_belt(
            queue,
            encoder,
            Some(belt),
            &gpu.uniform_buf,
            0,
            bytemuck::bytes_of(&self.pending_uniforms),
        );
        if cfg.spatial_passes >= 2 {
            let mut u1 = self.pending_uniforms;
            u1.params_b[3] = 0.50;
            u1.counts_b[1] = u1.counts_b[1].min(3);
            u1.counts_b[3] = 1;
            crate::upload::write_buffer_maybe_belt(
                queue,
                encoder,
                Some(belt),
                &gpu.spatial1_uniform_buf,
                0,
                bytemuck::bytes_of(&u1),
            );
        }

        // 0a. Resolve 1x opaque scene depth into `gbuf.depth_view`.
        if !gpu
            .gbuf_pipes
            .depth_source_cache
            .as_ref()
            .is_some_and(|(v, _)| v == src_depth)
        {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-restir-depth-copy-bg"),
                layout: &gpu.gbuf_pipes.depth_copy_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(src_depth),
                }],
            });
            gpu.gbuf_pipes.depth_source_cache = Some((src_depth.clone(), bg));
        }
        if let Some((_, depth_bg)) = &gpu.gbuf_pipes.depth_source_cache {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("relic-restir-depth-copy"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &gbuf.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: sub_pass_writes(timer, "restir di", "restir:depth"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&gpu.gbuf_pipes.depth_copy_pipeline);
            pass.set_bind_group(0, depth_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        // 0b. 1x Early-Z material G-buffer stamp over visible opaque meshes.
        {
            let clear_zero = wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("relic-restir-gbuffer-stamp"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &gbuf.norm_rough_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.5,
                                g: 0.5,
                                b: 0.5,
                                a: 0.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &gbuf.diff_ao_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: clear_zero,
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &gbuf.f0_metal_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: clear_zero,
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &gbuf.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: sub_pass_writes(timer, "restir di", "restir:gbuffer"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            stamp_gbuffer(&mut pass, &gpu.gbuf_pipes);
        }

        let wg_x = screen.res_size.0.div_ceil(8);
        let wg_y = screen.res_size.1.div_ceil(8);

        // Pass 1 + Pass 2 (fused in registers): Initial RIS + Visibility + Temporal Reuse (`-> hist[slot]`).
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("relic-restir-initial-temporal-pass"),
                timestamp_writes: sub_compute_pass_writes(timer, "restir di", "restir:initial"),
            });
            pass.set_pipeline(&gpu.initial_temporal_pipeline);
            pass.set_bind_group(0, &screen.initial_temporal_bgs[slot], &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        // Pass 3: 1- or 2-pass 5-tap Blue-Noise Disk Spatial Reuse (`hist[slot] -> work_a -> work_b`).
        if cfg.spatial_passes >= 1 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("relic-restir-spatial-0-pass"),
                timestamp_writes: sub_compute_pass_writes(timer, "restir di", "restir:spatial0"),
            });
            pass.set_pipeline(&gpu.spatial_pipeline);
            pass.set_bind_group(0, &screen.spatial0_bgs[slot], &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        if cfg.spatial_passes >= 2 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("relic-restir-spatial-1-pass"),
                timestamp_writes: sub_compute_pass_writes(timer, "restir di", "restir:spatial1"),
            });
            pass.set_pipeline(&gpu.spatial_pipeline);
            pass.set_bind_group(0, &screen.spatial1_bgs[slot], &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        // Pass 4a: Deterministic 4-tap bilateral GGX resolve + temporal radiance stabilization
        // (`-> rad_hist_views[slot]`).
        {
            let accum_bg = &screen.accum_bgs[slot][self.final_source as usize];
            let accum_pipe = if self.stats.temporal_active || self.pending_uniforms.res_dims[2] <= 1
            {
                &gpu.accum_pipeline
            } else {
                &gpu.accum_cold_pipeline
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("relic-restir-accum-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &screen.rad_hist_views[slot],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: sub_pass_writes(timer, "restir di", "restir:accum"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(accum_pipe);
            pass.set_bind_group(0, accum_bg, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    /// Pass 4b: Fullscreen additive direct-lighting composite onto the active HDR/LDR render pass
    /// (zero `STORAGE_BINDING` on render targets).
    pub(crate) fn draw_resolve(&self, pass: &mut wgpu::RenderPass<'_>) {
        #[cfg(not(feature = "compute"))]
        {
            let _ = pass;
        }
        #[cfg(feature = "compute")]
        {
            if !self.active_resolve {
                return;
            }
            let Some(gpu) = &self.gpu else {
                return;
            };
            let Some(screen) = &gpu.screen else {
                return;
            };
            pass.set_pipeline(&gpu.composite_pipeline);
            pass.set_bind_group(0, &screen.composite_bgs[self.active_slot], &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restir_gpu_structs_have_exact_sizes_and_16_byte_alignment() {
        assert_eq!(std::mem::size_of::<Reservoir>(), 16);
        assert_eq!(std::mem::size_of::<GpuRestirLight>(), 64);
        assert_eq!(std::mem::size_of::<GpuRestirBvhNode>(), 32);
        assert_eq!(std::mem::size_of::<RestirUniforms>(), 384);
    }

    #[test]
    fn restir_wgsl_modules_validate_and_translate_across_msl_spirv_and_hlsl() {
        let hook = crate::ColorHook::new(
            "fn color_hook(c: vec3<f32>, at: vec4<f32>) -> vec3<f32> { return c * at.w; }",
        )
        .expect("valid test hook");

        let modules = [
            ("depth_1x", gbuffer_wgsl::build_depth_copy_wgsl(false)),
            ("depth_msaa", gbuffer_wgsl::build_depth_copy_wgsl(true)),
            ("gbuffer", gbuffer_wgsl::RESTIR_GBUFFER_WGSL.to_owned()),
            (
                "initial_temporal",
                compute_wgsl::build_initial_temporal_wgsl(),
            ),
            ("spatial_reuse", compute_wgsl::build_spatial_reuse_wgsl()),
            ("accum_steady", resolve_wgsl::build_accum_wgsl(false)),
            ("accum_cold", resolve_wgsl::build_accum_wgsl(true)),
            ("composite_plain", resolve_wgsl::build_composite_wgsl()),
            (
                "composite_hooked",
                crate::shader_module::source(
                    &resolve_wgsl::build_composite_wgsl(),
                    Some(
                        // Validate hooked source weaving directly via `ColorHook` check
                        crate::color_hook::HookShader::for_test(&hook, 0),
                    ),
                    None,
                )
                .into_owned(),
            ),
        ];

        for (name, src) in &modules {
            let ir =
                rune_wgsl::parse_and_validate_with_caps(src, rune_wgsl::WgslCapabilities::empty())
                    .unwrap_or_else(|e| panic!("WGSL validation failed for {name}: {e}"));

            let msl = rune_wgsl::msl::emit_msl(&ir, &rune_wgsl::MslOptions::default())
                .unwrap_or_else(|e| panic!("MSL translation failed for {name}: {e}"));
            assert!(!msl.source.is_empty());

            let spv = rune_wgsl::spv::emit_spv(&ir, &rune_wgsl::SpvOptions::default())
                .unwrap_or_else(|e| panic!("SPIR-V translation failed for {name}: {e}"));
            assert!(!spv.is_empty());

            let hlsl = rune_wgsl::hlsl::emit_hlsl(&ir, &rune_wgsl::HlslOptions::default())
                .unwrap_or_else(|e| panic!("HLSL translation failed for {name}: {e}"));
            assert!(!hlsl.source.is_empty());
        }
    }
}
