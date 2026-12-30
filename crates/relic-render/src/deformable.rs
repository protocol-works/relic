//! Interactive deformable snow, wet-sand, and soft-mud GPU render pass
//! ([`DeformableSurfacePass`], [`DeformableSurfaceUniforms`]).
//!
//! Renders a finely tessellated world-space ground grid displaced by a live 16-bit height+berm
//! map (`Rg8Unorm` 16-bit displacement + `Rg16Float` central-difference slopes + `Rgba8Unorm`
//! cavity AO & compaction state), shaded with raking heightfield berm self-shadows, CSM directional
//! shadows, local point lights, cool-blue snow subsurface wrap scatter (or warm damp pore-water
//! darkening in wet sand and soft mud), and multi-scale view-dependent crystalline micro-facet
//! glints.
//!
//! Requires only [`wgpu::Features::empty()`] and [`wgpu::Limits::downlevel_defaults()`]. When
//! [`relic_core::Scene::deformable_surface`] is `None` or disabled, [`crate::Renderer`] never
//! instantiates [`DeformableSurfacePass`], incurring zero compiled pipelines and zero VRAM.

mod mesh;
mod wgsl;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use relic_core::{Camera, DeformableSurfaceField, DeformableSurfacePreset, Frustum, Scene};

use self::mesh::{
    DeformableGpuMaps, DeformableGridMesh, DeformableGridVertex, allocate_gpu_maps,
    build_grid_mesh, extract_directional_csm_slots, extract_nearest_point_lights,
};
use crate::color_hook::ColorHookBinding;
use crate::context::TargetFormats;
use crate::ibl::f32_to_f16_clamped;
use crate::shadow::{GpuShadowSlot, ShadowAtlas};

/// Maximum local point lights forwarded to [`DeformableSurfacePass`] per frame.
pub const MAX_DEFORMABLE_LOCAL_LIGHTS: usize = 8;

/// GPU uniform block for [`DeformableSurfacePass`] (896 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct DeformableSurfaceUniforms {
    /// World-to-clip camera view-projection matrix.
    pub view_proj: [[f32; 4]; 4],
    /// `xyz` = camera eye in world space, `w` = `scene.time`.
    pub camera_pos_time: [f32; 4],
    /// `xy` = patch world XZ center, `zw` = patch world XZ size.
    pub patch_center_size: [f32; 4],
    /// `x` = `base_height`, `y` = `displacement_half_span`, `z` = `resolution`, `w` = `max_depth`.
    pub patch_heights_dims: [f32; 4],
    /// `x` = `step_x`, `y` = `step_z`, `z` = preset id (`0..=2`), `w` = active local light count.
    pub texel_steps_preset: [f32; 4],
    /// `rgb` = linear base albedo, `w` = base roughness.
    pub albedo_rough: [f32; 4],
    /// `rgb` = linear compressed cavity tint, `w` = compressed track roughness.
    pub cavity_tint_rough: [f32; 4],
    /// `rgb` = linear subsurface wrap tint, `w` = subsurface strength.
    pub subsurface_tint_str: [f32; 4],
    /// `x` = `glint_intensity`, `y` = `glint_density`, `z` = `cavity_ao_strength`, `w` = `max_berm`.
    pub glint_ao_params: [f32; 4],
    /// `xyz` = normalized direction toward directional sun, `w` = sun intensity.
    pub sun_dir_intensity: [f32; 4],
    /// `rgb` = linear sun color, `w` = `1.0` when HDR output is active else `0.0`.
    pub sun_color_hdr: [f32; 4],
    /// `rgb` = linear ambient color, `w` = ambient intensity.
    pub ambient_color_int: [f32; 4],
    /// `rgb` = linear hemisphere sky color, `w` = hemisphere intensity.
    pub hemi_sky_int: [f32; 4],
    /// `rgb` = linear hemisphere ground color, `w` = environment intensity.
    pub hemi_ground_env: [f32; 4],
    /// `rgb` = linear fog color, `w` = fog near distance.
    pub fog_color_near: [f32; 4],
    /// `x` = fog far distance, `y` = atmosphere active (`0`/`1`), `z` = CSM slot count, `w` = shadow atlas size.
    pub fog_far_atmo: [f32; 4],
    /// Cascaded shadow map view-space split distances.
    pub csm_splits: [f32; 4],
    /// Up to 4 directional CSM shadow-atlas slots.
    pub shadow_slots: [GpuShadowSlot; 4],
    /// Local point lights: `xyz` = world position, `w` = `1.0 / range`.
    pub local_light_pos_inv_range: [[f32; 4]; MAX_DEFORMABLE_LOCAL_LIGHTS],
    /// Local point lights: `rgb` = linear color * intensity, `w` = `range`.
    pub local_light_color_range: [[f32; 4]; MAX_DEFORMABLE_LOCAL_LIGHTS],
}

const _: () = assert!(std::mem::size_of::<DeformableSurfaceUniforms>() == 896);
const _: () = assert!(std::mem::size_of::<DeformableSurfaceUniforms>().is_multiple_of(16));

fn create_pipeline(
    device: &wgpu::Device,
    bind_group_layout: &wgpu::BindGroupLayout,
    formats: TargetFormats,
    hook: Option<&ColorHookBinding>,
) -> wgpu::RenderPipeline {
    let shader = crate::shader_module::create(
        device,
        "relic-deformable-surface-shader",
        wgsl::DEFORMABLE_SURFACE_WGSL,
        hook.map(|h| h.shader(0)),
        None,
    );
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-deformable-surface-pl"),
        bind_group_layouts: &[Some(bind_group_layout)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("relic-deformable-surface-pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(DeformableGridVertex::LAYOUT)],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: formats.color,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: formats.depth,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: formats.samples,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache: None,
    })
}

/// Portable GPU render pass for [`relic_core::DeformableSurfaceField`] snow, wet-sand, and
/// soft-mud surfaces.
#[derive(Debug)]
pub struct DeformableSurfacePass {
    hook: Option<ColorHookBinding>,
    formats: TargetFormats,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    surface_sampler: wgpu::Sampler,
    mesh: DeformableGridMesh,
    maps: Option<DeformableGpuMaps>,
    bind_group: Option<wgpu::BindGroup>,
    uploaded_revision: u64,
    uploaded_resolution: u32,
    bind_group_shadow_gen: u64,
    scratch_heights: Vec<u8>,
    scratch_slopes: Vec<u16>,
    scratch_state: Vec<u8>,
    active_this_frame: bool,
}

impl DeformableSurfacePass {
    /// Creates a new deformable surface render pass targeting `formats`.
    pub fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        Self::with_hook(device, formats, None)
    }

    pub(crate) fn with_hook(
        device: &wgpu::Device,
        formats: TargetFormats,
        hook: Option<&ColorHookBinding>,
    ) -> Self {
        let tex_entry = |binding: u32, visibility: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-deformable-surface-bgl"),
            entries: &ColorHookBinding::with_layout_entry(
                hook,
                &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                                DeformableSurfaceUniforms,
                            >()
                                as u64),
                        },
                        count: None,
                    },
                    tex_entry(1, wgpu::ShaderStages::VERTEX_FRAGMENT),
                    tex_entry(2, wgpu::ShaderStages::FRAGMENT),
                    tex_entry(3, wgpu::ShaderStages::FRAGMENT),
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                        count: None,
                    },
                ],
            ),
        });

        let pipeline = create_pipeline(device, &bind_group_layout, formats, hook);
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-deformable-surface-ub"),
            size: std::mem::size_of::<DeformableSurfaceUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let surface_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("relic-deformable-surface-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let mesh = build_grid_mesh(device, 64);

        Self {
            hook: hook.cloned(),
            formats,
            bind_group_layout,
            pipeline,
            uniform_buf,
            surface_sampler,
            mesh,
            maps: None,
            bind_group: None,
            uploaded_revision: 0,
            uploaded_resolution: 0,
            bind_group_shadow_gen: u64::MAX,
            scratch_heights: Vec::new(),
            scratch_slopes: Vec::new(),
            scratch_state: Vec::new(),
            active_this_frame: false,
        }
    }

    /// Recompiles the render pipeline in place when target `formats` changes.
    pub fn ensure_formats(&mut self, device: &wgpu::Device, formats: TargetFormats) {
        if self.formats != formats {
            self.formats = formats;
            self.pipeline =
                create_pipeline(device, &self.bind_group_layout, formats, self.hook.as_ref());
        }
    }

    /// Clears the queued draw for this frame when no deformable surface is active or visible.
    #[inline]
    pub fn clear_frame(&mut self) {
        self.active_this_frame = false;
    }

    /// Whether a deformable surface draw is queued for the current frame.
    #[inline]
    pub fn has_draws(&self) -> bool {
        self.active_this_frame && self.bind_group.is_some()
    }

    /// Number of indexed draw calls queued for the current frame (`0` or `1`).
    #[inline]
    pub fn draw_count(&self) -> u32 {
        u32::from(self.has_draws())
    }

    /// Number of rasterized triangles queued for the current frame.
    #[inline]
    pub fn triangle_count(&self) -> u64 {
        if self.has_draws() {
            u64::from(self.mesh.index_count / 3)
        } else {
            0
        }
    }

    /// Uploads modified height, slope, and cavity-AO textures (only when [`DeformableSurfaceField::revision`]
    /// advanced) and writes frame uniforms.
    #[expect(
        clippy::too_many_arguments,
        reason = "deformable surface prepare binds GPU device/queue, scene, field, camera, formats, shadow atlas, lighting, origin shift, and HDR flag"
    )]
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        field: &DeformableSurfaceField,
        camera: &Camera,
        formats: TargetFormats,
        shadow_atlas: &ShadowAtlas,
        lighting: &crate::mesh::SceneLighting,
        origin_shift: Vec3,
        hdr_output: bool,
    ) {
        self.ensure_formats(device, formats);
        let cfg = field.config().sanitized();
        if !cfg.enabled {
            self.active_this_frame = false;
            return;
        }

        let mut patch_aabb = cfg.world_aabb();
        patch_aabb.min -= origin_shift;
        patch_aabb.max -= origin_shift;
        if !Frustum::from_camera(camera).intersects_aabb(&patch_aabb) {
            self.active_this_frame = false;
            return;
        }

        if self.mesh.subdivisions != cfg.mesh_subdivisions {
            self.mesh = build_grid_mesh(device, cfg.mesh_subdivisions);
        }

        let res = field.resolution();
        if self.maps.as_ref().is_none_or(|m| m.resolution != res) {
            self.maps = Some(allocate_gpu_maps(device, res));
            self.uploaded_revision = 0;
            self.uploaded_resolution = res;
            self.bind_group = None;
        }

        if self.uploaded_revision != field.revision() || self.uploaded_resolution != res {
            self.pack_and_upload_maps(queue, field);
            self.uploaded_revision = field.revision();
            self.uploaded_resolution = res;
        }

        let shadow_gen = shadow_atlas.atlas_generation();
        if (self.bind_group.is_none() || self.bind_group_shadow_gen != shadow_gen)
            && let Some(maps) = &self.maps
        {
            self.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-deformable-surface-bg"),
                layout: &self.bind_group_layout,
                entries: &ColorHookBinding::with_entry(
                    self.hook.as_ref(),
                    &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&maps.height_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(&maps.slope_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&maps.state_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::Sampler(&self.surface_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::TextureView(shadow_atlas.view()),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::Sampler(shadow_atlas.sampler()),
                        },
                    ],
                ),
            }));
            self.bind_group_shadow_gen = shadow_gen;
        }

        let (shadow_slots, shadow_slot_count) = extract_directional_csm_slots(lighting);
        let (local_pos, local_col, local_count) =
            extract_nearest_point_lights(scene, cfg.center, cfg.base_height, origin_shift);

        let sun = &scene.directional_light;
        let sun_dir = sun.direction.normalize_or(Vec3::Y);
        let (hemi_sky, hemi_ground, hemi_int) = match scene.hemisphere_light {
            Some(h) => (h.sky_color, h.ground_color, h.intensity.max(0.0)),
            None => ([0.0; 3], [0.0; 3], 0.0),
        };
        let (fog_color, fog_near, fog_far) = match scene.fog {
            Some(f) => (f.color, f.near, f.far),
            None => (scene.background, 0.0, 0.0),
        };
        let denom = (res - 1).max(1) as f32;
        let preset_id = match cfg.preset {
            DeformableSurfacePreset::FreshSnow => 0.0,
            DeformableSurfacePreset::WetSand => 1.0,
            DeformableSurfacePreset::SoftMud => 2.0,
        };

        let uniforms = DeformableSurfaceUniforms {
            view_proj: camera.view_proj().to_cols_array_2d(),
            camera_pos_time: [camera.eye.x, camera.eye.y, camera.eye.z, scene.time],
            patch_center_size: [
                cfg.center[0] - origin_shift.x,
                cfg.center[1] - origin_shift.z,
                cfg.world_size[0],
                cfg.world_size[1],
            ],
            patch_heights_dims: [
                cfg.base_height - origin_shift.y,
                cfg.displacement_half_span(),
                res as f32,
                cfg.max_depth,
            ],
            texel_steps_preset: [
                cfg.world_size[0] / denom,
                cfg.world_size[1] / denom,
                preset_id,
                local_count as f32,
            ],
            albedo_rough: [cfg.albedo[0], cfg.albedo[1], cfg.albedo[2], cfg.roughness],
            cavity_tint_rough: [
                cfg.cavity_tint[0],
                cfg.cavity_tint[1],
                cfg.cavity_tint[2],
                cfg.track_roughness,
            ],
            subsurface_tint_str: [
                cfg.subsurface_tint[0],
                cfg.subsurface_tint[1],
                cfg.subsurface_tint[2],
                cfg.subsurface_strength,
            ],
            glint_ao_params: [
                cfg.glint_intensity,
                cfg.glint_density,
                cfg.cavity_ao_strength,
                cfg.max_berm_height(),
            ],
            sun_dir_intensity: [sun_dir.x, sun_dir.y, sun_dir.z, sun.intensity.max(0.0)],
            sun_color_hdr: [
                sun.color[0],
                sun.color[1],
                sun.color[2],
                if hdr_output { 1.0 } else { 0.0 },
            ],
            ambient_color_int: [
                scene.ambient_light.color[0],
                scene.ambient_light.color[1],
                scene.ambient_light.color[2],
                scene.ambient_light.intensity.max(0.0),
            ],
            hemi_sky_int: [hemi_sky[0], hemi_sky[1], hemi_sky[2], hemi_int],
            hemi_ground_env: [
                hemi_ground[0],
                hemi_ground[1],
                hemi_ground[2],
                scene.environment_intensity.max(0.0),
            ],
            fog_color_near: [fog_color[0], fog_color[1], fog_color[2], fog_near],
            fog_far_atmo: [
                fog_far,
                if scene.atmosphere.is_some() { 1.0 } else { 0.0 },
                shadow_slot_count as f32,
                lighting.shadow_atlas_size.max(1.0),
            ],
            csm_splits: lighting.csm_splits,
            shadow_slots,
            local_light_pos_inv_range: local_pos,
            local_light_color_range: local_col,
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        self.active_this_frame = true;
    }

    fn pack_and_upload_maps(&mut self, queue: &wgpu::Queue, field: &DeformableSurfaceField) {
        let Some(maps) = &self.maps else {
            return;
        };
        let res = field.resolution();
        let res_u = res as usize;
        let count = res_u * res_u;

        self.scratch_heights.resize(count * 2, 0);
        self.scratch_slopes.resize(count * 2, 0);
        self.scratch_state.resize(count * 4, 0);

        let cfg = field.config();
        let inv_span = 1.0 / cfg.displacement_half_span();
        let inv_max_d = 1.0 / cfg.max_depth.max(1e-3);
        let inv_max_b = 1.0 / cfg.max_berm_height();
        let ao_str = cfg.cavity_ao_strength;

        if !field.has_deformation() {
            let neutral_q16 = 32768_u16.to_be_bytes();
            for chunk in self.scratch_heights.as_chunks_mut::<2>().0 {
                *chunk = neutral_q16;
            }
            self.scratch_slopes.fill(0);
            for px in self.scratch_state.as_chunks_mut::<4>().0 {
                *px = [255, 0, 0, 0];
            }
        } else {
            let depth = field.depth_channel();
            let berm = field.berm_channel();
            let denom = (res - 1).max(1) as f32;
            let step_x = (cfg.world_size[0] / denom).max(1e-4);
            let step_z = (cfg.world_size[1] / denom).max(1e-4);

            for z in 0..res_u {
                let zm = z.saturating_sub(1);
                let zp = (z + 1).min(res_u - 1);
                let inv_dz = 1.0 / (((zp - zm).max(1) as f32) * step_z);
                let row = z * res_u;
                for x in 0..res_u {
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(res_u - 1);
                    let inv_dx = 1.0 / (((xp - xm).max(1) as f32) * step_x);

                    let idx = row + x;
                    let d_c = depth[idx];
                    let b_c = berm[idx];
                    let h_c = b_c - d_c;

                    let q01 = (h_c * inv_span * 0.5 + 0.5).clamp(0.0, 1.0);
                    let [hi, lo] = ((q01 * 65535.0).round() as u16).to_be_bytes();
                    self.scratch_heights[idx * 2] = hi;
                    self.scratch_heights[idx * 2 + 1] = lo;

                    let h_l = berm[row + xm] - depth[row + xm];
                    let h_r = berm[row + xp] - depth[row + xp];
                    let h_d = berm[zm * res_u + x] - depth[zm * res_u + x];
                    let h_u = berm[zp * res_u + x] - depth[zp * res_u + x];

                    self.scratch_slopes[idx * 2] = f32_to_f16_clamped((h_r - h_l) * inv_dx);
                    self.scratch_slopes[idx * 2 + 1] = f32_to_f16_clamped((h_u - h_d) * inv_dz);

                    let avg_n = 0.25 * (h_l + h_r + h_d + h_u);
                    let concavity = ((avg_n - h_c) * inv_max_d * 3.4).max(0.0);
                    let depth_frac = (d_c * inv_max_d).clamp(0.0, 1.0);
                    let berm_frac = (b_c * inv_max_b).clamp(0.0, 1.0);
                    let ao =
                        (1.0 - ao_str * (0.58 * depth_frac + 0.62 * concavity)).clamp(0.16, 1.0);
                    let compaction = (depth_frac * 1.15).clamp(0.0, 1.0);

                    let st = &mut self.scratch_state[idx * 4..idx * 4 + 4];
                    st[0] = (ao * 255.0).round() as u8;
                    st[1] = (depth_frac * 255.0).round() as u8;
                    st[2] = (berm_frac * 255.0).round() as u8;
                    st[3] = (compaction * 255.0).round() as u8;
                }
            }
        }

        let extent = wgpu::Extent3d {
            width: res,
            height: res,
            depth_or_array_layers: 1,
        };
        let write = |tex: &wgpu::Texture, bpp: u32, data: &[u8]| {
            queue.write_texture(
                tex.as_image_copy(),
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(res.saturating_mul(bpp)),
                    rows_per_image: Some(res),
                },
                extent,
            );
        };
        write(&maps.height_tex, 2, &self.scratch_heights);
        write(
            &maps.slope_tex,
            4,
            bytemuck::cast_slice(&self.scratch_slopes),
        );
        write(&maps.state_tex, 4, &self.scratch_state);
    }

    /// Records the displaced deformable surface draw into `pass`.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if !self.active_this_frame {
            return;
        }
        let Some(bg) = &self.bind_group else {
            return;
        };
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.set_vertex_buffer(0, self.mesh.vertex_buf.slice(..));
        pass.set_index_buffer(self.mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.mesh.index_count, 0, 0..1);
    }
}

/// WGSL sources verified across Metal (MSL), Vulkan (SPIR-V), and DirectX 12 (HLSL) by
/// `wgsl_cross_backend_tests`.
#[cfg(test)]
pub(crate) fn cross_backend_wgsl_sources() -> [(&'static str, &'static str); 1] {
    [("deformable/surface", wgsl::DEFORMABLE_SURFACE_WGSL)]
}
