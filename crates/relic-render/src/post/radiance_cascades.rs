//! Opt-in hierarchical screen-space Radiance Cascades dynamic global illumination
//! ([`crate::post::RadianceCascadesConfig`]): builds a half-resolution depth, view-normal, and HDR
//! radiance pyramid, evaluates stateless secondary bounce emission, dispatches coarse-to-fine
//! cascades (`c = N-1` down to `0`) over disjoint 3D ray intervals with energy-preserving spatial
//! and angular merging, projects cascade 0 into bilaterally filtered L1 Spherical Harmonics, and
//! composites non-negative Geomerics L1 clamped-cosine diffuse irradiance into linear HDR color
//! before tone mapping.
//!
//! Compiled behind `--features compute` with graceful zero-cost no-op fallback on non-compute
//! builds or downlevel adapters.

#[cfg(any(feature = "compute", test))]
use super::config::{MAX_RADIANCE_CASCADES, MIN_RADIANCE_CASCADES, RadianceCascadesConfig};

/// Base angular octahedral subdivision per axis at cascade `0` (`4 × 4 = 16` directions on `S^2`;
/// cascade `c` traces `(4 << c) × (4 << c)` directions).
#[cfg(any(feature = "compute", test))]
pub(crate) const BASE_ANGULAR_DIM: u32 = 4;

/// Maximum mip levels built for the half-resolution radiance and geometry pyramids.
#[cfg(feature = "compute")]
pub(crate) const MAX_RC_PYRAMID_MIPS: usize = 5;

/// Computes the disjoint world-space ray interval `(t_start, t_end)` for cascade `c` in
/// `0..cascade_count` covering `[0.0, max_distance]` with geometric `3^c` scaling and a `12%`
/// parallax-closing overlap on `c > 0` (energy stays exact because cascade hits set
/// transmittance `0.0`).
#[cfg(any(feature = "compute", test))]
#[inline]
#[must_use]
pub(crate) fn cascade_interval(c: u32, cascade_count: u32, max_distance: f32) -> (f32, f32) {
    let n = cascade_count.clamp(MIN_RADIANCE_CASCADES, MAX_RADIANCE_CASCADES);
    let c = c.min(n - 1);
    let max_d = max_distance.max(0.25);
    let total_units = (3_u32.pow(n) - 1) / 2;
    let unit = max_d / (total_units as f32);
    let raw_start = unit * (((3_u32.pow(c) - 1) / 2) as f32);
    let t_end = if c + 1 == n {
        max_d
    } else {
        unit * (((3_u32.pow(c + 1) - 1) / 2) as f32)
    };
    let t_start = if c == 0 { 0.0 } else { raw_start * 0.88 };
    (t_start, t_end)
}

/// Computes dyadically aligned cascade-0 probe grid dimensions `(probes_x, probes_y)` so every
/// cascade `c in 0..cascade_count` divides evenly by `2^c` without exceeding `max_tex_dim_2d`.
#[cfg(any(feature = "compute", test))]
#[inline]
#[must_use]
pub(crate) fn aligned_base_probe_grid(
    width: u32,
    height: u32,
    cfg: &RadianceCascadesConfig,
    max_tex_dim_2d: u32,
) -> (u32, u32) {
    let n = cfg.sanitized_cascade_count();
    let align = 1_u32 << (n - 1);
    let spacing = cfg.probe_spacing.clamp(2.0, 16.0);
    let raw_x = ((width.max(1) as f32 / spacing).ceil() as u32).max(1);
    let raw_y = ((height.max(1) as f32 / spacing).ceil() as u32).max(1);
    let max_probes =
        ((max_tex_dim_2d.max(align * BASE_ANGULAR_DIM) / BASE_ANGULAR_DIM) / align).max(1) * align;
    let px = (raw_x.div_ceil(align) * align).clamp(align, max_probes);
    let py = (raw_y.div_ceil(align) * align).clamp(align, max_probes);
    (px, py)
}

#[cfg(feature = "compute")]
mod compute_impl {
    use bytemuck::{Pod, Zeroable};
    use relic_core::{Camera, Projection, full_mip_level_count, mip_extent};

    use super::{BASE_ANGULAR_DIM, MAX_RC_PYRAMID_MIPS, aligned_base_probe_grid, cascade_interval};
    use crate::context::uniform_entry;
    use crate::post::config::{MAX_RADIANCE_CASCADES, RadianceCascadesConfig};
    use crate::post::shaders::{
        RC_PYRAMID_DOWN_WGSL, rc_cascade_trace_wgsl, rc_coarse_bounce_wgsl, rc_composite_body_wgsl,
        rc_probe_sh_wgsl, rc_pyramid_mip0_wgsl, rc_sh_filter_wgsl,
    };
    use crate::post::stage::{
        Attachment, StageCx, buffer_entry, depth_entry, fullscreen_pass, fullscreen_pipeline,
        fullscreen_shader, sampler_bind, uniform_buffer, view_entry,
    };
    use crate::texture::sampled_texture_entry;

    const RC_STORAGE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

    /// Returns `true` when `device` supports the compute shaders and 2D `Rgba16Float` storage
    /// textures required by [`RadianceCascadesStage`].
    pub(crate) fn supports_radiance_cascades_compute(device: &wgpu::Device) -> bool {
        let limits = device.limits();
        crate::supports_compute(device) && limits.max_storage_textures_per_shader_stage >= 3
    }

    /// 16-byte-aligned uniform block shared by pyramid mip 0, coarse 2nd-bounce, SH projection,
    /// SH bilateral filter, and full-resolution HDR composite (192 bytes).
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    pub(crate) struct RcCommonUniforms {
        pub(crate) proj: [[f32; 4]; 4],
        pub(crate) inv_proj: [[f32; 4]; 4],
        /// `[full_w, full_h, 1.0 / full_w, 1.0 / full_h]`.
        pub(crate) full_viewport: [f32; 4],
        /// `[half_w, half_h, 1.0 / half_w, 1.0 / half_h]`.
        pub(crate) half_viewport: [f32; 4],
        /// `[base_probes_x, base_probes_y, atlas_w, atlas_h]`.
        pub(crate) probe_grid: [f32; 4],
        /// `[intensity, max_distance, sky_intensity, bounce_mip]`.
        pub(crate) gi_params: [f32; 4],
    }

    /// 16-byte-aligned uniform block for pyramid mip downsampling (16 bytes).
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    pub(crate) struct RcMipDownUniforms {
        /// `[src_w, src_h, dst_w, dst_h]`.
        pub(crate) dims: [u32; 4],
    }

    /// 16-byte-aligned uniform block per cascade dispatch `0..MAX_RADIANCE_CASCADES` (160 bytes).
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    pub(crate) struct RcCascadeUniforms {
        pub(crate) proj: [[f32; 4]; 4],
        /// `[half_w, half_h, 1.0 / half_w, 1.0 / half_h]`.
        pub(crate) half_viewport: [f32; 4],
        /// `[probes_x, probes_y, ang_dim, cascade_index]`.
        pub(crate) cascade_dims: [u32; 4],
        /// `[coarse_probes_x, coarse_probes_y, coarse_ang_dim, is_coarsest]`.
        pub(crate) coarse_dims: [u32; 4],
        /// `[t_start, t_end, step_count_f, max_distance]`.
        pub(crate) interval: [f32; 4],
        /// `[near_plane, sky_intensity, rad_mip_level, geom_mip_level]`.
        pub(crate) trace_params: [f32; 4],
        /// `[atlas_w, atlas_h, pyramid_mips, use_second_bounce]`.
        pub(crate) atlas_dims: [u32; 4],
    }

    const _: () = assert!(std::mem::size_of::<RcCommonUniforms>() == 192);
    const _: () = assert!(std::mem::size_of::<RcCommonUniforms>().is_multiple_of(16));
    const _: () = assert!(std::mem::size_of::<RcMipDownUniforms>() == 16);
    const _: () = assert!(std::mem::size_of::<RcCascadeUniforms>() == 160);
    const _: () = assert!(std::mem::size_of::<RcCascadeUniforms>().is_multiple_of(16));

    #[derive(Debug)]
    struct RcPipelines {
        msaa: bool,
        hdr_format: wgpu::TextureFormat,
        mip0_bgl: wgpu::BindGroupLayout,
        mip0: wgpu::ComputePipeline,
        down_bgl: wgpu::BindGroupLayout,
        down: wgpu::ComputePipeline,
        bounce_bgl: wgpu::BindGroupLayout,
        bounce: wgpu::ComputePipeline,
        cascade_bgl: wgpu::BindGroupLayout,
        cascade: wgpu::ComputePipeline,
        sh_bgl: wgpu::BindGroupLayout,
        sh: wgpu::ComputePipeline,
        sh_filter_bgl: wgpu::BindGroupLayout,
        sh_filter: wgpu::ComputePipeline,
        composite_bgl: wgpu::BindGroupLayout,
        composite: wgpu::RenderPipeline,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct GridKey {
        half_w: u32,
        half_h: u32,
        pyramid_mips: u32,
        bounce_mip: u32,
        base_probes_x: u32,
        base_probes_y: u32,
    }

    #[derive(Debug)]
    struct RcProbeBuffers {
        key: GridKey,
        _rad_pyr_tex: wgpu::Texture,
        rad_pyr_full_view: wgpu::TextureView,
        rad_mip_views: Vec<wgpu::TextureView>,
        _geom_pyr_tex: wgpu::Texture,
        geom_pyr_full_view: wgpu::TextureView,
        geom_mip_views: Vec<wgpu::TextureView>,
        bounce_w: u32,
        bounce_h: u32,
        _bounce_tex: wgpu::Texture,
        bounce_view: wgpu::TextureView,
        atlas_w: u32,
        atlas_h: u32,
        _cascade_tex: [wgpu::Texture; 2],
        cascade_view: [wgpu::TextureView; 2],
        _sh_raw_tex: [wgpu::Texture; 3],
        sh_raw_view: [wgpu::TextureView; 3],
        _sh_filt_tex: [wgpu::Texture; 3],
        sh_filt_view: [wgpu::TextureView; 3],
    }

    impl RcProbeBuffers {
        fn bytes(&self) -> u64 {
            let mut pyr_texels = 0_u64;
            for mip in 0..self.key.pyramid_mips {
                let (mw, mh) = mip_extent(self.key.half_w, self.key.half_h, mip);
                pyr_texels += u64::from(mw) * u64::from(mh);
            }
            let pyr_bytes = pyr_texels * 8 * 2;
            let bounce_bytes = u64::from(self.bounce_w) * u64::from(self.bounce_h) * 8;
            let cascade_bytes = u64::from(self.atlas_w) * u64::from(self.atlas_h) * 8 * 2;
            let sh_bytes =
                u64::from(self.key.base_probes_x) * u64::from(self.key.base_probes_y) * 8 * 6;
            pyr_bytes + bounce_bytes + cascade_bytes + sh_bytes
        }
    }

    #[derive(Debug)]
    struct RcBindGroups {
        mip0: wgpu::BindGroup,
        downs: Vec<wgpu::BindGroup>,
        bounce: wgpu::BindGroup,
        /// Per-cascade bind group `[0..MAX_RADIANCE_CASCADES]`: slot `c` writes `cascade[c & 1]`
        /// and reads `cascade[1 - (c & 1)]`, so cascade `0` always lands in `cascade[0]`.
        cascades: [wgpu::BindGroup; MAX_RADIANCE_CASCADES as usize],
        sh: wgpu::BindGroup,
        sh_filter: wgpu::BindGroup,
        composite: wgpu::BindGroup,
    }

    /// Lazy compute screen-space Radiance Cascades GI stage owned by [`crate::EffectComposer`].
    #[derive(Debug)]
    pub(crate) struct RadianceCascadesStage {
        common_ubo: wgpu::Buffer,
        down_ubos: [wgpu::Buffer; MAX_RC_PYRAMID_MIPS],
        cascade_ubos: [wgpu::Buffer; MAX_RADIANCE_CASCADES as usize],
        pipelines: Option<RcPipelines>,
        probes: Option<RcProbeBuffers>,
        out: Option<Attachment>,
        bind_groups: Option<RcBindGroups>,
    }

    impl RadianceCascadesStage {
        pub(crate) fn new(device: &wgpu::Device) -> Self {
            let down_ubos = std::array::from_fn(|i| {
                let label = format!("relic-rc-down-ub-{i}");
                uniform_buffer::<RcMipDownUniforms>(device, &label)
            });
            let cascade_ubos = std::array::from_fn(|i| {
                let label = format!("relic-rc-cascade-ub-{i}");
                uniform_buffer::<RcCascadeUniforms>(device, &label)
            });
            Self {
                common_ubo: uniform_buffer::<RcCommonUniforms>(device, "relic-rc-common-ub"),
                down_ubos,
                cascade_ubos,
                pipelines: None,
                probes: None,
                out: None,
                bind_groups: None,
            }
        }

        pub(crate) fn ensure_pipelines(
            &mut self,
            device: &wgpu::Device,
            msaa: bool,
            hdr_format: wgpu::TextureFormat,
        ) {
            if self
                .pipelines
                .as_ref()
                .is_none_or(|p| p.msaa != msaa || p.hdr_format != hdr_format)
            {
                self.pipelines = Some(Self::build_pipelines(device, msaa, hdr_format));
                self.bind_groups = None;
            }
        }

        /// Allocates (or resizes) the half-resolution pyramid, cascade ping-pong textures, L1 SH
        /// probe textures, full-resolution HDR composite target, and bind groups, returning the
        /// stage's output HDR color view.
        pub(crate) fn prepare(
            &mut self,
            cx: &StageCx<'_>,
            color: &wgpu::TextureView,
            cfg: &RadianceCascadesConfig,
        ) -> wgpu::TextureView {
            self.ensure_pipelines(cx.device, cx.msaa, cx.hdr_format);

            let half_w = cx.width.div_ceil(2).max(1);
            let half_h = cx.height.div_ceil(2).max(1);
            let pyramid_mips =
                full_mip_level_count(half_w, half_h).clamp(1, MAX_RC_PYRAMID_MIPS as u32);
            let bounce_mip = (pyramid_mips - 1).min(2);
            let max_tex_2d = cx.device.limits().max_texture_dimension_2d;
            let (base_probes_x, base_probes_y) =
                aligned_base_probe_grid(cx.width, cx.height, cfg, max_tex_2d);
            let key = GridKey {
                half_w,
                half_h,
                pyramid_mips,
                bounce_mip,
                base_probes_x,
                base_probes_y,
            };

            if self.probes.as_ref().is_none_or(|p| p.key != key) {
                self.probes = Some(Self::build_probe_buffers(cx.device, key));
                self.bind_groups = None;
            }
            if self.out.as_ref().is_none_or(|o| {
                o.width != cx.width.max(1)
                    || o.height != cx.height.max(1)
                    || o.format != cx.hdr_format
            }) {
                self.out = Some(Attachment::new(
                    cx.device,
                    "relic-rc-color",
                    cx.width,
                    cx.height,
                    cx.hdr_format,
                ));
                self.bind_groups = None;
            }
            if cx.rebuild {
                self.bind_groups = None;
            }

            if self.bind_groups.is_none()
                && let (Some(pipes), Some(probes)) = (&self.pipelines, &self.probes)
            {
                self.bind_groups = Some(Self::build_bind_groups(
                    cx,
                    pipes,
                    probes,
                    color,
                    &self.common_ubo,
                    &self.down_ubos,
                    &self.cascade_ubos,
                ));
            }

            self.out
                .as_ref()
                .map(|o| o.view.clone())
                .unwrap_or_else(|| color.clone())
        }

        /// Records the pyramid construction, secondary coarse bounce, coarse-to-fine Radiance
        /// Cascades dispatches (`c = N-1` down to `0`), L1 SH projection + bilateral probe filter,
        /// and full-resolution HDR composite pass.
        pub(crate) fn encode(
            &mut self,
            cx: &StageCx<'_>,
            encoder: &mut wgpu::CommandEncoder,
            mut belt: Option<&mut wgpu::util::StagingBelt>,
            cfg: &RadianceCascadesConfig,
        ) {
            let (Some(pipes), Some(probes), Some(out), Some(groups)) =
                (&self.pipelines, &self.probes, &self.out, &self.bind_groups)
            else {
                return;
            };

            let key = probes.key;
            let proj = cx.camera.proj_matrix();
            let inv_proj = proj.inverse();
            let near_plane = camera_near(cx.camera);
            let max_distance = cfg.max_distance.max(0.25);
            let sky_intensity = cfg.sky_intensity.max(0.0);
            let cascade_count = cfg.sanitized_cascade_count();
            let step_scale = cfg.ray_step_scale.clamp(0.25, 4.0);

            let full_w = cx.width.max(1) as f32;
            let full_h = cx.height.max(1) as f32;
            let half_w_f = key.half_w as f32;
            let half_h_f = key.half_h as f32;

            let common_u = RcCommonUniforms {
                proj: proj.to_cols_array_2d(),
                inv_proj: inv_proj.to_cols_array_2d(),
                full_viewport: [full_w, full_h, 1.0 / full_w, 1.0 / full_h],
                half_viewport: [half_w_f, half_h_f, 1.0 / half_w_f, 1.0 / half_h_f],
                probe_grid: [
                    key.base_probes_x as f32,
                    key.base_probes_y as f32,
                    probes.atlas_w as f32,
                    probes.atlas_h as f32,
                ],
                gi_params: [
                    cfg.intensity.max(0.0),
                    max_distance,
                    sky_intensity,
                    key.bounce_mip as f32,
                ],
            };
            crate::upload::write_buffer_maybe_belt(
                cx.queue,
                encoder,
                belt.as_deref_mut(),
                &self.common_ubo,
                0,
                bytemuck::bytes_of(&common_u),
            );

            for mip in 1..key.pyramid_mips {
                let (sw, sh) = mip_extent(key.half_w, key.half_h, mip - 1);
                let (dw, dh) = mip_extent(key.half_w, key.half_h, mip);
                let down_u = RcMipDownUniforms {
                    dims: [sw, sh, dw, dh],
                };
                crate::upload::write_buffer_maybe_belt(
                    cx.queue,
                    encoder,
                    belt.as_deref_mut(),
                    &self.down_ubos[mip as usize],
                    0,
                    bytemuck::bytes_of(&down_u),
                );
            }

            let proj_arr = proj.to_cols_array_2d();
            for c in 0..cascade_count {
                let probes_x = (key.base_probes_x >> c).max(1);
                let probes_y = (key.base_probes_y >> c).max(1);
                let ang_dim = BASE_ANGULAR_DIM << c;
                let is_coarsest = u32::from(c + 1 == cascade_count);
                let (coarse_px, coarse_py, coarse_ang) = if is_coarsest != 0 {
                    (probes_x, probes_y, ang_dim)
                } else {
                    (
                        (key.base_probes_x >> (c + 1)).max(1),
                        (key.base_probes_y >> (c + 1)).max(1),
                        BASE_ANGULAR_DIM << (c + 1),
                    )
                };
                let (t_start, t_end) = cascade_interval(c, cascade_count, max_distance);
                let base_steps = if c <= 1 { 5.0_f32 } else { 6.0_f32 };
                let steps = ((base_steps / step_scale).round() as u32).clamp(2, 24);
                let rad_mip = ((c / 2) as f32).min((key.pyramid_mips - 1) as f32);
                let geom_mip = if c <= 1 {
                    0.0
                } else {
                    1.0_f32.min((key.pyramid_mips - 1) as f32)
                };
                let cas_u = RcCascadeUniforms {
                    proj: proj_arr,
                    half_viewport: [half_w_f, half_h_f, 1.0 / half_w_f, 1.0 / half_h_f],
                    cascade_dims: [probes_x, probes_y, ang_dim, c],
                    coarse_dims: [coarse_px, coarse_py, coarse_ang, is_coarsest],
                    interval: [t_start, t_end, steps as f32, max_distance],
                    trace_params: [near_plane, sky_intensity, rad_mip, geom_mip],
                    atlas_dims: [probes.atlas_w, probes.atlas_h, key.pyramid_mips, 1],
                };
                crate::upload::write_buffer_maybe_belt(
                    cx.queue,
                    encoder,
                    belt.as_deref_mut(),
                    &self.cascade_ubos[c as usize],
                    0,
                    bytemuck::bytes_of(&cas_u),
                );
            }

            // Pass 1a: Half-resolution radiance + view-space normal/depth pyramid mip 0.
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("relic-rc-pyramid-mip0-pass"),
                    timestamp_writes: cx.compute_timestamps("radiance cascades"),
                });
                pass.set_pipeline(&pipes.mip0);
                pass.set_bind_group(0, &groups.mip0, &[]);
                pass.dispatch_workgroups(key.half_w.div_ceil(8), key.half_h.div_ceil(8), 1);
            }

            // Pass 1b: Half-resolution pyramid mips `1..pyramid_mips`.
            for mip in 1..key.pyramid_mips {
                let (dw, dh) = mip_extent(key.half_w, key.half_h, mip);
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("relic-rc-pyramid-down-pass"),
                    timestamp_writes: cx.compute_timestamps("radiance cascades"),
                });
                pass.set_pipeline(&pipes.down);
                pass.set_bind_group(0, &groups.downs[(mip - 1) as usize], &[]);
                pass.dispatch_workgroups(dw.div_ceil(8), dh.div_ceil(8), 1);
            }

            // Pass 2: Stateless coarse secondary bounce emission at `bounce_mip`.
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("relic-rc-coarse-bounce-pass"),
                    timestamp_writes: cx.compute_timestamps("radiance cascades"),
                });
                pass.set_pipeline(&pipes.bounce);
                pass.set_bind_group(0, &groups.bounce, &[]);
                pass.dispatch_workgroups(
                    probes.bounce_w.div_ceil(8),
                    probes.bounce_h.div_ceil(8),
                    1,
                );
            }

            // Pass 3: Coarse-to-fine Radiance Cascades (`c = cascade_count - 1` down to `0`).
            let atlas_wg_x = probes.atlas_w.div_ceil(8);
            let atlas_wg_y = probes.atlas_h.div_ceil(8);
            for c in (0..cascade_count).rev() {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("relic-rc-cascade-trace-pass"),
                    timestamp_writes: cx.compute_timestamps("radiance cascades"),
                });
                pass.set_pipeline(&pipes.cascade);
                pass.set_bind_group(0, &groups.cascades[c as usize], &[]);
                pass.dispatch_workgroups(atlas_wg_x, atlas_wg_y, 1);
            }

            // Pass 4a & 4b: Cascade-0 L1 SH projection + 3x3 cross-bilateral probe filter.
            let probe_wg_x = key.base_probes_x.div_ceil(8);
            let probe_wg_y = key.base_probes_y.div_ceil(8);
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("relic-rc-probe-sh-pass"),
                    timestamp_writes: cx.compute_timestamps("radiance cascades"),
                });
                pass.set_pipeline(&pipes.sh);
                pass.set_bind_group(0, &groups.sh, &[]);
                pass.dispatch_workgroups(probe_wg_x, probe_wg_y, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("relic-rc-sh-filter-pass"),
                    timestamp_writes: cx.compute_timestamps("radiance cascades"),
                });
                pass.set_pipeline(&pipes.sh_filter);
                pass.set_bind_group(0, &groups.sh_filter, &[]);
                pass.dispatch_workgroups(probe_wg_x, probe_wg_y, 1);
            }

            // Pass 5: Full-resolution depth/normal-aware bilateral L1 SH composite into HDR color.
            fullscreen_pass(
                encoder,
                "relic-rc-composite-pass",
                &out.view,
                &pipes.composite,
                &groups.composite,
                cx.timestamps("radiance cascades"),
            );
        }

        /// Frees all pyramid, cascade, SH, and composite textures while keeping compiled pipelines
        /// and uniform buffers warm.
        pub(crate) fn release(&mut self) {
            self.probes = None;
            self.out = None;
            self.bind_groups = None;
        }

        pub(crate) fn has_attachments(&self) -> bool {
            self.probes.is_some() || self.out.is_some()
        }

        pub(crate) fn has_pipelines_for(&self, msaa: bool) -> bool {
            self.pipelines.as_ref().is_some_and(|p| p.msaa == msaa)
        }

        pub(crate) fn bytes(&self) -> u64 {
            self.probes.as_ref().map_or(0, RcProbeBuffers::bytes)
                + self.out.as_ref().map_or(0, Attachment::bytes)
        }

        fn build_probe_buffers(device: &wgpu::Device, key: GridKey) -> RcProbeBuffers {
            let (rad_pyr_tex, rad_pyr_full_view, rad_mip_views) = create_mip_pyramid_2d(
                device,
                "relic-rc-rad-pyr",
                key.half_w,
                key.half_h,
                key.pyramid_mips,
            );
            let (geom_pyr_tex, geom_pyr_full_view, geom_mip_views) = create_mip_pyramid_2d(
                device,
                "relic-rc-geom-pyr",
                key.half_w,
                key.half_h,
                key.pyramid_mips,
            );
            let (bounce_w, bounce_h) = mip_extent(key.half_w, key.half_h, key.bounce_mip);
            let (bounce_tex, bounce_view) =
                create_storage_2d(device, "relic-rc-coarse-bounce", bounce_w, bounce_h);

            let atlas_w = key.base_probes_x * BASE_ANGULAR_DIM;
            let atlas_h = key.base_probes_y * BASE_ANGULAR_DIM;
            let (c0_tex, c0_view) =
                create_storage_2d(device, "relic-rc-cascade-0", atlas_w, atlas_h);
            let (c1_tex, c1_view) =
                create_storage_2d(device, "relic-rc-cascade-1", atlas_w, atlas_h);

            let (sr0, srv0) = create_storage_2d(
                device,
                "relic-rc-sh-raw-r",
                key.base_probes_x,
                key.base_probes_y,
            );
            let (sg0, sgv0) = create_storage_2d(
                device,
                "relic-rc-sh-raw-g",
                key.base_probes_x,
                key.base_probes_y,
            );
            let (sb0, sbv0) = create_storage_2d(
                device,
                "relic-rc-sh-raw-b",
                key.base_probes_x,
                key.base_probes_y,
            );

            let (sr1, srv1) = create_storage_2d(
                device,
                "relic-rc-sh-filt-r",
                key.base_probes_x,
                key.base_probes_y,
            );
            let (sg1, sgv1) = create_storage_2d(
                device,
                "relic-rc-sh-filt-g",
                key.base_probes_x,
                key.base_probes_y,
            );
            let (sb1, sbv1) = create_storage_2d(
                device,
                "relic-rc-sh-filt-b",
                key.base_probes_x,
                key.base_probes_y,
            );

            RcProbeBuffers {
                key,
                _rad_pyr_tex: rad_pyr_tex,
                rad_pyr_full_view,
                rad_mip_views,
                _geom_pyr_tex: geom_pyr_tex,
                geom_pyr_full_view,
                geom_mip_views,
                bounce_w,
                bounce_h,
                _bounce_tex: bounce_tex,
                bounce_view,
                atlas_w,
                atlas_h,
                _cascade_tex: [c0_tex, c1_tex],
                cascade_view: [c0_view, c1_view],
                _sh_raw_tex: [sr0, sg0, sb0],
                sh_raw_view: [srv0, sgv0, sbv0],
                _sh_filt_tex: [sr1, sg1, sb1],
                sh_filt_view: [srv1, sgv1, sbv1],
            }
        }

        fn build_bind_groups(
            cx: &StageCx<'_>,
            pipes: &RcPipelines,
            probes: &RcProbeBuffers,
            color: &wgpu::TextureView,
            common_ubo: &wgpu::Buffer,
            down_ubos: &[wgpu::Buffer; MAX_RC_PYRAMID_MIPS],
            cascade_ubos: &[wgpu::Buffer; MAX_RADIANCE_CASCADES as usize],
        ) -> RcBindGroups {
            let mip0 = cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-rc-mip0-bg"),
                layout: &pipes.mip0_bgl,
                entries: &[
                    buffer_entry(0, common_ubo),
                    view_entry(1, cx.depth),
                    view_entry(2, color),
                    view_entry(3, &probes.rad_mip_views[0]),
                    view_entry(4, &probes.geom_mip_views[0]),
                ],
            });

            let mut downs = Vec::with_capacity((probes.key.pyramid_mips - 1) as usize);
            for mip in 1..probes.key.pyramid_mips {
                let m = mip as usize;
                downs.push(cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-rc-down-bg"),
                    layout: &pipes.down_bgl,
                    entries: &[
                        buffer_entry(0, &down_ubos[m]),
                        view_entry(1, &probes.rad_mip_views[m - 1]),
                        view_entry(2, &probes.geom_mip_views[m - 1]),
                        view_entry(3, &probes.rad_mip_views[m]),
                        view_entry(4, &probes.geom_mip_views[m]),
                    ],
                }));
            }

            let bounce = cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-rc-bounce-bg"),
                layout: &pipes.bounce_bgl,
                entries: &[
                    buffer_entry(0, common_ubo),
                    view_entry(1, &probes.rad_pyr_full_view),
                    view_entry(2, &probes.geom_pyr_full_view),
                    sampler_bind(3, cx.sampler),
                    view_entry(4, &probes.bounce_view),
                ],
            });

            let cascades = std::array::from_fn(|c| {
                let dst_i = c & 1;
                let src_i = 1 - dst_i;
                cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-rc-cascade-bg"),
                    layout: &pipes.cascade_bgl,
                    entries: &[
                        buffer_entry(0, &cascade_ubos[c]),
                        view_entry(1, &probes.rad_pyr_full_view),
                        view_entry(2, &probes.geom_pyr_full_view),
                        view_entry(3, &probes.bounce_view),
                        view_entry(4, &probes.cascade_view[src_i]),
                        sampler_bind(5, cx.sampler),
                        view_entry(6, &probes.cascade_view[dst_i]),
                    ],
                })
            });

            let sh = cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-rc-sh-bg"),
                layout: &pipes.sh_bgl,
                entries: &[
                    buffer_entry(0, common_ubo),
                    view_entry(1, &probes.cascade_view[0]),
                    view_entry(2, &probes.geom_pyr_full_view),
                    view_entry(3, &probes.sh_raw_view[0]),
                    view_entry(4, &probes.sh_raw_view[1]),
                    view_entry(5, &probes.sh_raw_view[2]),
                ],
            });

            let sh_filter = cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-rc-sh-filter-bg"),
                layout: &pipes.sh_filter_bgl,
                entries: &[
                    buffer_entry(0, common_ubo),
                    view_entry(1, &probes.geom_pyr_full_view),
                    view_entry(2, &probes.sh_raw_view[0]),
                    view_entry(3, &probes.sh_raw_view[1]),
                    view_entry(4, &probes.sh_raw_view[2]),
                    view_entry(5, &probes.sh_filt_view[0]),
                    view_entry(6, &probes.sh_filt_view[1]),
                    view_entry(7, &probes.sh_filt_view[2]),
                ],
            });

            let composite = cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-rc-composite-bg"),
                layout: &pipes.composite_bgl,
                entries: &[
                    buffer_entry(0, common_ubo),
                    view_entry(1, cx.depth),
                    view_entry(2, color),
                    view_entry(3, &probes.geom_pyr_full_view),
                    view_entry(4, &probes.sh_filt_view[0]),
                    view_entry(5, &probes.sh_filt_view[1]),
                    view_entry(6, &probes.sh_filt_view[2]),
                    sampler_bind(7, cx.sampler),
                ],
            });

            RcBindGroups {
                mip0,
                downs,
                bounce,
                cascades,
                sh,
                sh_filter,
                composite,
            }
        }

        fn build_pipelines(
            device: &wgpu::Device,
            msaa: bool,
            hdr_format: wgpu::TextureFormat,
        ) -> RcPipelines {
            let mip0_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("relic-rc-mip0-bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                    compute_depth_entry(1, msaa),
                    compute_tex2d_entry(2),
                    compute_storage2d_entry(3),
                    compute_storage2d_entry(4),
                ],
            });
            let mip0 = build_compute_pipeline(
                device,
                "relic-rc-mip0",
                &mip0_bgl,
                &rc_pyramid_mip0_wgsl(msaa),
                "cs_pyramid_mip0",
            );

            let down_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("relic-rc-down-bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                    compute_tex2d_entry(1),
                    compute_tex2d_entry(2),
                    compute_storage2d_entry(3),
                    compute_storage2d_entry(4),
                ],
            });
            let down = build_compute_pipeline(
                device,
                "relic-rc-down",
                &down_bgl,
                RC_PYRAMID_DOWN_WGSL,
                "cs_pyramid_down",
            );

            let bounce_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("relic-rc-bounce-bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                    compute_tex2d_entry(1),
                    compute_tex2d_entry(2),
                    compute_sampler_entry(3),
                    compute_storage2d_entry(4),
                ],
            });
            let bounce = build_compute_pipeline(
                device,
                "relic-rc-bounce",
                &bounce_bgl,
                &rc_coarse_bounce_wgsl(),
                "cs_coarse_bounce",
            );

            let cascade_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("relic-rc-cascade-bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                    compute_tex2d_entry(1),
                    compute_tex2d_entry(2),
                    compute_tex2d_entry(3),
                    compute_tex2d_entry(4),
                    compute_sampler_entry(5),
                    compute_storage2d_entry(6),
                ],
            });
            let cascade = build_compute_pipeline(
                device,
                "relic-rc-cascade",
                &cascade_bgl,
                &rc_cascade_trace_wgsl(),
                "cs_trace_cascade",
            );

            let sh_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("relic-rc-sh-bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                    compute_tex2d_entry(1),
                    compute_tex2d_entry(2),
                    compute_storage2d_entry(3),
                    compute_storage2d_entry(4),
                    compute_storage2d_entry(5),
                ],
            });
            let sh = build_compute_pipeline(
                device,
                "relic-rc-sh",
                &sh_bgl,
                &rc_probe_sh_wgsl(),
                "cs_collapse_probes_sh",
            );

            let sh_filter_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("relic-rc-sh-filter-bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                    compute_tex2d_entry(1),
                    compute_tex2d_entry(2),
                    compute_tex2d_entry(3),
                    compute_tex2d_entry(4),
                    compute_storage2d_entry(5),
                    compute_storage2d_entry(6),
                    compute_storage2d_entry(7),
                ],
            });
            let sh_filter = build_compute_pipeline(
                device,
                "relic-rc-sh-filter",
                &sh_filter_bgl,
                &rc_sh_filter_wgsl(),
                "cs_filter_probes_sh",
            );

            let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("relic-rc-composite-bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                    depth_entry(1, msaa),
                    sampled_texture_entry(2),
                    sampled_texture_entry(3),
                    sampled_texture_entry(4),
                    sampled_texture_entry(5),
                    sampled_texture_entry(6),
                    crate::post::stage::sampler_entry(7),
                ],
            });
            let composite_shader = fullscreen_shader(
                device,
                "relic-rc-composite-shader",
                None,
                &rc_composite_body_wgsl(msaa),
            );
            let composite = fullscreen_pipeline(
                device,
                "relic-rc-composite-pipeline",
                &composite_bgl,
                &composite_shader,
                "fs_rc_composite",
                hdr_format,
            );

            RcPipelines {
                msaa,
                hdr_format,
                mip0_bgl,
                mip0,
                down_bgl,
                down,
                bounce_bgl,
                bounce,
                cascade_bgl,
                cascade,
                sh_bgl,
                sh,
                sh_filter_bgl,
                sh_filter,
                composite_bgl,
                composite,
            }
        }
    }

    fn compute_depth_entry(binding: u32, multisampled: bool) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled,
            },
            count: None,
        }
    }

    fn compute_tex2d_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }
    }

    fn compute_sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        }
    }

    fn compute_storage2d_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: RC_STORAGE_FORMAT,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        }
    }

    fn build_compute_pipeline(
        device: &wgpu::Device,
        label: &str,
        bgl: &wgpu::BindGroupLayout,
        wgsl: &str,
        entry_point: &str,
    ) -> wgpu::ComputePipeline {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[Some(bgl)],
            immediate_size: 0,
        });
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some(entry_point),
            compilation_options: Default::default(),
            cache: None,
        })
    }

    fn create_storage_2d(
        device: &wgpu::Device,
        label: &str,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: RC_STORAGE_FORMAT,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some(label),
            ..Default::default()
        });
        (tex, view)
    }

    fn create_mip_pyramid_2d(
        device: &wgpu::Device,
        label: &str,
        width: u32,
        height: u32,
        mip_levels: u32,
    ) -> (wgpu::Texture, wgpu::TextureView, Vec<wgpu::TextureView>) {
        let mips = mip_levels.max(1);
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: RC_STORAGE_FORMAT,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let full_view = tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some(label),
            ..Default::default()
        });
        let mut mip_views = Vec::with_capacity(mips as usize);
        for level in 0..mips {
            let mip_label = format!("{label}-mip-{level}");
            mip_views.push(tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some(&mip_label),
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            }));
        }
        (tex, full_view, mip_views)
    }

    fn camera_near(camera: &Camera) -> f32 {
        match camera.projection {
            Projection::Perspective { near, .. } | Projection::Orthographic { near, .. } => {
                near.max(1e-4)
            }
        }
    }
}

#[cfg(feature = "compute")]
pub(crate) use compute_impl::{RadianceCascadesStage, supports_radiance_cascades_compute};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radiance_cascades_config_defaults_builders_and_clamping() {
        let cfg = RadianceCascadesConfig::default();
        assert_eq!(cfg, RadianceCascadesConfig::new());
        assert!(cfg.active());
        assert_eq!(cfg.cascade_count, 4);
        assert_eq!(cfg.sanitized_cascade_count(), 4);
        assert!((cfg.intensity - 1.0).abs() < 1e-6);
        assert!((cfg.probe_spacing - 8.0).abs() < 1e-6);
        assert!((cfg.ray_step_scale - 1.0).abs() < 1e-6);
        assert!((cfg.max_distance - 12.0).abs() < 1e-6);
        assert!((cfg.sky_intensity - 0.15).abs() < 1e-6);

        assert!(!cfg.with_intensity(0.0).active());
        assert!(!cfg.with_max_distance(0.0).active());
        assert_eq!(
            cfg.with_cascade_count(1).sanitized_cascade_count(),
            MIN_RADIANCE_CASCADES
        );
        assert_eq!(
            cfg.with_cascade_count(9).sanitized_cascade_count(),
            MAX_RADIANCE_CASCADES
        );

        let custom = RadianceCascadesConfig::new()
            .with_intensity(1.35)
            .with_cascade_count(5)
            .with_probe_spacing(6.0)
            .with_ray_step_scale(0.75)
            .with_max_distance(24.0)
            .with_sky_intensity(0.3);
        assert!((custom.intensity - 1.35).abs() < 1e-6);
        assert_eq!(custom.cascade_count, 5);
        assert!((custom.probe_spacing - 6.0).abs() < 1e-6);
        assert!((custom.ray_step_scale - 0.75).abs() < 1e-6);
        assert!((custom.max_distance - 24.0).abs() < 1e-6);
        assert!((custom.sky_intensity - 0.3).abs() < 1e-6);
    }

    #[test]
    fn cascade_intervals_cover_zero_to_max_distance_monotonically() {
        for n in MIN_RADIANCE_CASCADES..=MAX_RADIANCE_CASCADES {
            let max_d = 15.0;
            let (s0, e0) = cascade_interval(0, n, max_d);
            assert_eq!(s0, 0.0);
            assert!(e0 > 0.0);
            let mut prev_end = e0;
            for c in 1..n {
                let (sc, ec) = cascade_interval(c, n, max_d);
                assert!(
                    sc <= prev_end && sc > 0.0,
                    "cascade {c}/{n} must overlap or touch previous end ({sc} vs {prev_end})"
                );
                assert!(ec > prev_end, "cascade {c}/{n} end must advance");
                prev_end = ec;
            }
            assert!((prev_end - max_d).abs() < 1e-5);
        }
    }

    #[test]
    fn base_probe_grid_divides_cleanly_across_all_cascades_and_respects_max_dim() {
        for n in MIN_RADIANCE_CASCADES..=MAX_RADIANCE_CASCADES {
            let cfg = RadianceCascadesConfig::new()
                .with_cascade_count(n)
                .with_probe_spacing(4.0);
            let (px, py) = aligned_base_probe_grid(1920, 1080, &cfg, 8192);
            let align = 1_u32 << (n - 1);
            assert_eq!(px % align, 0);
            assert_eq!(py % align, 0);
            assert!(px * BASE_ANGULAR_DIM <= 8192);
            assert!(py * BASE_ANGULAR_DIM <= 8192);
            for c in 0..n {
                assert_eq!((px >> c) * (BASE_ANGULAR_DIM << c), px * BASE_ANGULAR_DIM);
                assert_eq!((py >> c) * (BASE_ANGULAR_DIM << c), py * BASE_ANGULAR_DIM);
            }
        }
    }
}
