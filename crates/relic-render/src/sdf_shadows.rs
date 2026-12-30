//! Fullscreen GPU sphere-traced Global 3D Signed Distance Field Soft Shadows (DFSS), Distance
//! Field Ambient Occlusion (DFAO), and real-time SDF Iso-Slice Debug Overlay pass
//! ([`SdfShadowsPass`]).
//!
//! Uploads [`relic_core::GlobalSdfVolume::volume_r16f`] into a cached `wgpu::TextureDimension::D3`
//! `R16Float` volume (`2` bytes/voxel — `256 KiB` at `64 × 32 × 64`, `864 KiB` at `96 × 48 × 96`)
//! whenever [`relic_core::GlobalSdfVolume::content_id`] changes, reconstructs world-space surface
//! positions and normals from `SceneDepthCopy`, and composites DFSS + DFAO + optional iso-slice
//! contours in a single zero-color-copy fullscreen draw (`RGB_out = overlay_rgb + factor * RGB_dst`)
//! compatible with `1×` and `4×` MSAA targets on `wgpu::Features::empty()`.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use relic_core::{Camera, GlobalSdfVolume, Scene};
use wgpu::util::DeviceExt;

use crate::color_hook::ColorHookBinding;
use crate::context::{TargetFormats, uniform_entry};
use crate::depth_copy::SceneDepthCopy;
use crate::sdf_shadows_wgsl::build_sdf_shadows_wgsl;
use crate::target::OffscreenTarget;

/// 3D texture format of the uploaded [`GlobalSdfVolume`] (`R16Float`: `2` bytes/voxel, hardware
/// trilinearly filterable across Metal, Vulkan, DX12, and baseline WebGPU `Features::empty()`).
pub const GLOBAL_SDF_VOLUME_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;

const SDF_MULTIPLY_OVERLAY_BLEND: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::SrcAlpha,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::Zero,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
};

/// 16-byte-aligned uniform block consumed by [`SdfShadowsPass`] (`256` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SdfShadowsUniforms {
    /// Camera clip → world matrix for depth-buffer world-position reconstruction.
    pub inv_view_proj: [[f32; 4]; 4],
    /// Camera world → clip matrix for depth-testing the horizontal SDF iso-slice overlay.
    pub view_proj: [[f32; 4]; 4],
    /// `xyz` = camera eye world position; `w` = world-units-per-pixel per unit depth.
    pub camera_pos_px: [f32; 4],
    /// `[width, height, 1.0 / width, 1.0 / height]`.
    pub viewport: [f32; 4],
    /// `xyz` = `volume.bounds_min()`; `w` = `max_voxel_size` in metres.
    pub bounds_min_max_vox: [f32; 4],
    /// `xyz` = `1.0 / (bounds_max - bounds_min)`; `w` = `min_voxel_size` in metres.
    pub inv_extent_min_vox: [f32; 4],
    /// `xyz` = unit direction toward primary directional light; `w` = penumbra `k` (`0.0` if off).
    pub sun_dir_softness: [f32; 4],
    /// `[shadow_intensity, dfao_radius, dfao_strength, normal_bias_metres]`.
    pub shadow_dfao_params: [f32; 4],
    /// `[sun_luminance, ambient_sky_luminance, ambient_ground_luminance, debug_slice_height]`.
    pub light_balance_slice: [f32; 4],
    /// `[max_trace_steps, dfao_steps, debug_slice_flag, hdr_flag]`.
    pub counts_flags: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<SdfShadowsUniforms>() == 256);
const _: () = assert!(std::mem::size_of::<SdfShadowsUniforms>().is_multiple_of(16));

/// Per-frame diagnostic telemetry reported by [`SdfShadowsPass::stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SdfShadowsStats {
    /// Resolution `[nx, ny, nz]` of the currently uploaded 3D SDF volume (`[0; 3]` before upload).
    pub volume_resolution: [u32; 3],
    /// GPU VRAM occupied by the 3D `R16Float` volume texture in bytes.
    pub volume_vram_bytes: u64,
    /// Cumulative number of 3D texture uploads executed since pass creation (`1` for static scenes).
    pub volume_uploads: u64,
    /// Whether DFSS/DFAO/debug-slice drawing is queued for the current frame.
    pub active: bool,
    /// Whether the real-time SDF Iso-Slice Debug Overlay is enabled this frame.
    pub debug_slice: bool,
}

#[derive(Debug)]
struct UploadedSdfVolume {
    content_id: u64,
    resolution: [u32; 3],
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

/// GPU fullscreen pass evaluating Global 3D SDF Soft Shadows (DFSS), Distance Field Ambient
/// Occlusion (DFAO), and the optional horizontal SDF Iso-Slice Debug Overlay.
#[derive(Debug)]
pub struct SdfShadowsPass {
    hook: Option<ColorHookBinding>,
    formats: TargetFormats,
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    linear_sampler: wgpu::Sampler,
    dummy_volume_view: wgpu::TextureView,
    uploaded_volume: Option<UploadedSdfVolume>,
    depth_copy: SceneDepthCopy,
    bind_group: Option<(wgpu::TextureView, u64, wgpu::BindGroup)>,
    active_frame: bool,
    stats: SdfShadowsStats,
}

impl SdfShadowsPass {
    /// Creates a new [`SdfShadowsPass`] targeting `formats`.
    #[must_use]
    pub fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        Self::with_hook(device, formats, None)
    }

    pub(crate) fn with_hook(
        device: &wgpu::Device,
        formats: TargetFormats,
        hook: Option<&ColorHookBinding>,
    ) -> Self {
        let bgl = create_bgl(device, hook);
        let pipeline = create_pipeline(device, &bgl, formats, hook);
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-sdf-shadows-ub"),
            contents: bytemuck::bytes_of(&SdfShadowsUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("relic-sdf-shadows-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let dummy_volume_view = create_3d_sdf_texture(device, [1, 1, 1]).1;
        let depth_copy = SceneDepthCopy::new(device, formats.samples);

        Self {
            hook: hook.cloned(),
            formats,
            bgl,
            pipeline,
            uniform_buf,
            linear_sampler,
            dummy_volume_view,
            uploaded_volume: None,
            depth_copy,
            bind_group: None,
            active_frame: false,
            stats: SdfShadowsStats::default(),
        }
    }

    /// Rebuilds the render pipeline (and depth copy if MSAA sample count changed) for `formats`.
    pub fn ensure_formats(&mut self, device: &wgpu::Device, formats: TargetFormats) {
        if self.formats != formats {
            if !self.depth_copy.reads(formats.samples) {
                self.depth_copy = SceneDepthCopy::new(device, formats.samples);
                self.bind_group = None;
            }
            self.formats = formats;
            self.pipeline = create_pipeline(device, &self.bgl, formats, self.hook.as_ref());
        }
    }

    /// Releases the screen-sized depth-copy texture while retaining the cached 3D SDF volume and
    /// compiled pipeline.
    pub fn release_transient_targets(&mut self) {
        self.depth_copy.release_texture();
        self.bind_group = None;
    }

    /// Marks this pass inactive for the current frame.
    #[inline]
    pub fn clear_frame(&mut self) {
        self.active_frame = false;
        self.stats.active = false;
        self.stats.debug_slice = false;
    }

    /// Whether a DFSS/DFAO/debug-slice draw is queued for the current frame.
    #[inline]
    #[must_use]
    pub const fn has_draws(&self) -> bool {
        self.active_frame
    }

    /// Draw calls recorded by [`Self::draw`] (`1` when active, `0` otherwise).
    #[inline]
    #[must_use]
    pub const fn draw_count(&self) -> u32 {
        if self.active_frame { 1 } else { 0 }
    }

    /// Fullscreen triangle count recorded by [`Self::draw`] (`1` when active, `0` otherwise).
    #[inline]
    #[must_use]
    pub const fn triangle_count(&self) -> u64 {
        if self.active_frame { 1 } else { 0 }
    }

    /// Per-frame telemetry for this pass.
    #[inline]
    #[must_use]
    pub const fn stats(&self) -> SdfShadowsStats {
        self.stats
    }

    /// Uploads `volume` into the cached `wgpu::TextureDimension::D3` `R16Float` GPU texture when
    /// [`GlobalSdfVolume::content_id`] changes; a no-op when `volume` is already resident.
    pub fn upload_volume(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        volume: &GlobalSdfVolume,
    ) {
        let cid = volume.content_id();
        let res = volume.resolution().map(|d| d.max(1));
        let already_uploaded = self
            .uploaded_volume
            .as_ref()
            .is_some_and(|u| u.content_id == cid && u.resolution == res);
        if already_uploaded {
            return;
        }

        let reuse_tex = self
            .uploaded_volume
            .as_ref()
            .is_some_and(|u| u.resolution == res);
        if !reuse_tex {
            let (texture, view) = create_3d_sdf_texture(device, res);
            self.uploaded_volume = Some(UploadedSdfVolume {
                content_id: 0,
                resolution: res,
                texture,
                view,
            });
            self.bind_group = None;
        }

        let r16 = volume.volume_r16f();
        if let Some(slot) = &mut self.uploaded_volume {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &slot.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&r16),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(res[0] * 2),
                    rows_per_image: Some(res[1]),
                },
                wgpu::Extent3d {
                    width: res[0],
                    height: res[1],
                    depth_or_array_layers: res[2],
                },
            );
            slot.content_id = cid;
            self.bind_group = None;
            self.stats.volume_resolution = res;
            self.stats.volume_vram_bytes =
                u64::from(res[0]) * u64::from(res[1]) * u64::from(res[2]) * 2;
            self.stats.volume_uploads = self.stats.volume_uploads.saturating_add(1);
        }
    }

    /// Prepares the 3D SDF volume upload, depth-copy attachment, uniform buffer, and bind group
    /// for `scene` viewed from `camera` at `target_size`.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        camera: &Camera,
        render_origin: glam::DVec3,
        formats: TargetFormats,
        target_size: [u32; 2],
        hdr_output: bool,
    ) {
        let Some(volume) = scene.global_sdf.as_ref() else {
            self.clear_frame();
            return;
        };
        let cfg = volume.config.sanitized();
        if !cfg.active() {
            self.clear_frame();
            return;
        }

        self.ensure_formats(device, formats);
        self.upload_volume(device, queue, volume);

        let w = target_size[0].max(1);
        let h = target_size[1].max(1);
        self.depth_copy.ensure_size(device, w, h);

        let origin_shift = Vec3::new(
            render_origin.x as f32,
            render_origin.y as f32,
            render_origin.z as f32,
        );
        let bmin = volume.bounds_min() - origin_shift;
        let bmax = volume.bounds_max() - origin_shift;
        let extent = (bmax - bmin).max(Vec3::splat(1.0e-4));
        let vs = volume.voxel_size();
        let max_vox = vs.x.max(vs.y.max(vs.z)).max(1.0e-4);
        let min_vox = vs.x.min(vs.y.min(vs.z)).max(1.0e-4);

        let view_proj = camera.view_proj();
        let inv_view_proj = view_proj.inverse();
        let proj_y = camera.proj_matrix().y_axis.y.abs().max(1.0e-4);
        let px_per_unit_depth = 2.0 / (proj_y * h as f32);

        let sun = &scene.directional_light;
        let sun_dir = sun.direction.normalize_or(Vec3::Y);
        let sun_lum = luminance_rgb(sun.color) * sun.intensity.max(0.0);
        let penumbra_k = if sun.intensity > 0.0 && cfg.shadow_intensity > 0.0 {
            cfg.penumbra_k()
        } else {
            0.0
        };

        let amb_base =
            luminance_rgb(scene.ambient_light.color) * scene.ambient_light.intensity.max(0.0);
        let (mut sky_lum, mut ground_lum) = (amb_base, amb_base);
        if let Some(hemi) = scene.hemisphere_light {
            let hi = hemi.intensity.max(0.0);
            sky_lum += luminance_rgb(hemi.sky_color) * hi;
            ground_lum += luminance_rgb(hemi.ground_color) * hi;
        }
        if scene.environment.is_some() || scene.atmosphere.is_some() {
            let env_fill = 0.16 * scene.environment_intensity.max(0.0);
            sky_lum += env_fill;
            ground_lum += env_fill * 0.45;
        }

        let uniforms = SdfShadowsUniforms {
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            view_proj: view_proj.to_cols_array_2d(),
            camera_pos_px: [camera.eye.x, camera.eye.y, camera.eye.z, px_per_unit_depth],
            viewport: [w as f32, h as f32, 1.0 / w as f32, 1.0 / h as f32],
            bounds_min_max_vox: [bmin.x, bmin.y, bmin.z, max_vox],
            inv_extent_min_vox: [1.0 / extent.x, 1.0 / extent.y, 1.0 / extent.z, min_vox],
            sun_dir_softness: [sun_dir.x, sun_dir.y, sun_dir.z, penumbra_k],
            shadow_dfao_params: [
                cfg.shadow_intensity,
                cfg.dfao_radius,
                cfg.dfao_strength,
                cfg.normal_bias * max_vox,
            ],
            light_balance_slice: [
                sun_lum,
                sky_lum,
                ground_lum,
                cfg.debug_slice_height - origin_shift.y,
            ],
            counts_flags: [
                cfg.max_trace_steps,
                cfg.dfao_steps,
                u32::from(cfg.debug_slice),
                u32::from(hdr_output),
            ],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        if let Some(depth_view) = self.depth_copy.view() {
            let (vol_view, vol_cid) = match &self.uploaded_volume {
                Some(u) => (&u.view, u.content_id),
                None => (&self.dummy_volume_view, 0),
            };
            let needs_rebind = self
                .bind_group
                .as_ref()
                .is_none_or(|(dv, cid, _)| dv != depth_view || *cid != vol_cid);
            if needs_rebind {
                let entries = [
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(vol_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                ];
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-sdf-shadows-bg"),
                    layout: &self.bgl,
                    entries: &ColorHookBinding::with_entry(self.hook.as_ref(), &entries),
                });
                self.bind_group = Some((depth_view.clone(), vol_cid, bg));
            }
        }

        self.active_frame = self.bind_group.is_some();
        self.stats.active = self.active_frame;
        self.stats.debug_slice = cfg.debug_slice;
    }

    /// Captures the single-sample opaque scene depth buffer from `target` before [`Self::draw`].
    pub fn capture_depth(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenTarget,
    ) {
        if self.active_frame {
            self.depth_copy.capture(device, encoder, target);
        }
    }

    /// Draws the fullscreen DFSS + DFAO + optional SDF Iso-Slice Debug Overlay pass into `pass`.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if !self.active_frame {
            return;
        }
        let Some((_, _, bg)) = &self.bind_group else {
            return;
        };
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[inline]
fn luminance_rgb(c: [f32; 3]) -> f32 {
    (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).max(0.0)
}

fn create_3d_sdf_texture(
    device: &wgpu::Device,
    res: [u32; 3],
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("relic-global-sdf-volume-3d"),
        size: wgpu::Extent3d {
            width: res[0].max(1),
            height: res[1].max(1),
            depth_or_array_layers: res[2].max(1),
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: GLOBAL_SDF_VOLUME_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("relic-global-sdf-volume-3d-view"),
        dimension: Some(wgpu::TextureViewDimension::D3),
        ..Default::default()
    });
    (texture, view)
}

fn create_bgl(device: &wgpu::Device, hook: Option<&ColorHookBinding>) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("relic-sdf-shadows-bgl"),
        entries: &ColorHookBinding::with_layout_entry(
            hook,
            &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        ),
    })
}

fn create_pipeline(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    formats: TargetFormats,
    hook: Option<&ColorHookBinding>,
) -> wgpu::RenderPipeline {
    let wgsl = build_sdf_shadows_wgsl();
    let shader = crate::shader_module::create(
        device,
        "relic-sdf-shadows-shader",
        wgsl,
        hook.map(|h| h.shader(0)),
        None,
    );
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-sdf-shadows-pl"),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    let depth_stencil = Some(wgpu::DepthStencilState {
        format: formats.depth,
        depth_write_enabled: Some(false),
        depth_compare: Some(wgpu::CompareFunction::Always),
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("relic-sdf-shadows-pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_sdf_shadows"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_sdf_shadows"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: formats.color,
                blend: Some(SDF_MULTIPLY_OVERLAY_BLEND),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil,
        multisample: wgpu::MultisampleState {
            count: formats.samples,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache: None,
    })
}
