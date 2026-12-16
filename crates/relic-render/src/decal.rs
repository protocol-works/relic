//! Screen-space projected decal pass ([`DecalPass`], [`DecalUniforms`], [`DecalGpu`]).
//!
//! Renders oriented unit-cube (`[-0.5, 0.5]^3`) backfaces over the opaque scene using the copied
//! scene depth buffer, supporting both `1×` and `4×` MSAA with `wgpu::Features::empty()` and
//! `Limits::downlevel_defaults()`.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use relic_core::{Camera, DecalEntry, Scene};

use crate::context::TargetFormats;

mod wgsl;

/// GPU uniform block for one projected [`relic_core::Decal`] draw (`400` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct DecalUniforms {
    /// Camera world → clip matrix.
    pub view_proj: [[f32; 4]; 4],
    /// Camera clip → world matrix for depth-buffer position reconstruction.
    pub inv_view_proj: [[f32; 4]; 4],
    /// Decal box local (`[-0.5, 0.5]^3`) → world matrix.
    pub model: [[f32; 4]; 4],
    /// World → decal box local matrix.
    pub inv_model: [[f32; 4]; 4],
    /// `xyz` = unit world-space `+Z` projection axis; `w` = `normal_fade`.
    pub proj_axis: [f32; 4],
    /// `rgb` = linear RGB tint multiplier; `w` = opacity in `0.0..=1.0`.
    pub color_opacity: [f32; 4],
    /// `xyz` = camera eye world position; `w` = `1.0` for HDR target else `0.0`.
    pub camera_hdr: [f32; 4],
    /// `xyz` = unit direction toward primary directional light; `w` = wetness in `0.0..=1.0`.
    pub sun_dir_wetness: [f32; 4],
    /// `rgb` = primary directional light linear radiance; `w` = roughness override or `-1.0`.
    pub sun_color_rough: [f32; 4],
    /// `rgb` = upper hemisphere / ambient linear radiance.
    pub ambient_sky: [f32; 4],
    /// `rgb` = lower hemisphere / ambient linear radiance.
    pub ambient_ground: [f32; 4],
    /// `rgb` = linear fog color; `w` = fog near distance.
    pub fog_color_start: [f32; 4],
    /// `x` = fog range (`far - near`, `0.0` if fog disabled).
    pub fog_range: [f32; 4],
}

impl DecalUniforms {
    /// Packs uniforms for `entry` placed at `world` in `scene` viewed by `camera`.
    pub fn new(
        entry: &DecalEntry,
        world: Mat4,
        scene: &Scene,
        camera: &Camera,
        hdr_output: bool,
    ) -> Self {
        let view_proj = camera.view_proj();
        let inv_view_proj = view_proj.inverse();
        let inv_model = if world.determinant().abs() > 1e-12 {
            world.inverse()
        } else {
            Mat4::IDENTITY
        };
        let proj_axis = world.transform_vector3(Vec3::Z).normalize_or(Vec3::Z);

        let sun = &scene.directional_light;
        let sun_dir = sun.direction.normalize_or(Vec3::Y);
        let sun_rad = [
            sun.color[0] * sun.intensity,
            sun.color[1] * sun.intensity,
            sun.color[2] * sun.intensity,
        ];

        let amb = scene.ambient_light;
        let mut sky = [
            amb.color[0] * amb.intensity,
            amb.color[1] * amb.intensity,
            amb.color[2] * amb.intensity,
        ];
        let mut ground = sky;
        if let Some(hemi) = scene.hemisphere_light {
            for i in 0..3 {
                sky[i] += hemi.sky_color[i] * hemi.intensity;
                ground[i] += hemi.ground_color[i] * hemi.intensity;
            }
        }

        let (fog_color, fog_start, fog_range) = match scene.fog {
            Some(fog) => (fog.color, fog.near, (fog.far - fog.near).max(1e-4)),
            None => ([0.0; 3], 0.0, 0.0),
        };

        Self {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            model: world.to_cols_array_2d(),
            inv_model: inv_model.to_cols_array_2d(),
            proj_axis: [
                proj_axis.x,
                proj_axis.y,
                proj_axis.z,
                entry.normal_fade.clamp(0.0, 1.0),
            ],
            color_opacity: [
                entry.color[0],
                entry.color[1],
                entry.color[2],
                entry.opacity.clamp(0.0, 1.0),
            ],
            camera_hdr: [
                camera.eye.x,
                camera.eye.y,
                camera.eye.z,
                if hdr_output { 1.0 } else { 0.0 },
            ],
            sun_dir_wetness: [
                sun_dir.x,
                sun_dir.y,
                sun_dir.z,
                entry.wetness.clamp(0.0, 1.0),
            ],
            sun_color_rough: [
                sun_rad[0],
                sun_rad[1],
                sun_rad[2],
                entry.roughness.map_or(-1.0, |r| r.clamp(0.0, 1.0)),
            ],
            ambient_sky: [sky[0], sky[1], sky[2], 0.0],
            ambient_ground: [ground[0], ground[1], ground[2], 0.0],
            fog_color_start: [fog_color[0], fog_color[1], fog_color[2], fog_start],
            fog_range: [fog_range, 0.0, 0.0, 0.0],
        }
    }
}

/// Per-decal GPU uniform buffer and cached bind group.
#[derive(Debug)]
pub struct DecalGpu {
    uniform_buf: wgpu::Buffer,
    bound: Option<(wgpu::TextureView, wgpu::TextureView, wgpu::BindGroup)>,
}

impl DecalGpu {
    /// Uploads `uniforms` and ensures the bind group references `depth_view` and `albedo_view`.
    pub fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: &DecalPass,
        uniforms: &DecalUniforms,
        depth_view: &wgpu::TextureView,
        albedo_view: &wgpu::TextureView,
        albedo_sampler: &wgpu::Sampler,
    ) {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.upload_with(
            device,
            &mut uploader,
            pass,
            uniforms,
            depth_view,
            albedo_view,
            albedo_sampler,
        );
    }

    /// Like [`Self::upload`], writing uniforms through `uploader`.
    pub(crate) fn upload_with(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        pass: &DecalPass,
        uniforms: &DecalUniforms,
        depth_view: &wgpu::TextureView,
        albedo_view: &wgpu::TextureView,
        albedo_sampler: &wgpu::Sampler,
    ) {
        uploader.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(uniforms));
        let same = self
            .bound
            .as_ref()
            .is_some_and(|(d, a, _)| d == depth_view && a == albedo_view);
        if !same {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-decal-bg"),
                layout: &pass.bgl,
                entries: &[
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
                        resource: wgpu::BindingResource::TextureView(albedo_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(albedo_sampler),
                    },
                ],
            });
            self.bound = Some((depth_view.clone(), albedo_view.clone(), bg));
        }
    }
}

/// Pipeline and layout for screen-space projected decals (`Features::empty()`, `1×` and `4×` MSAA).
#[derive(Debug)]
pub struct DecalPass {
    pipeline: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
    formats: TargetFormats,
}

impl DecalPass {
    /// Compiles the projected decal pipeline targeting `formats`.
    pub fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-decal-shader"),
            source: wgpu::ShaderSource::Wgsl(wgsl::DECAL_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-decal-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<DecalUniforms>() as u64,
                        ),
                    },
                    count: None,
                },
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
                        view_dimension: wgpu::TextureViewDimension::D2,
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
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-decal-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-decal-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: formats.color,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Front),
                front_face: wgpu::FrontFace::Ccw,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: formats.depth,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: formats.samples.max(1),
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache: None,
        });
        Self {
            pipeline,
            bgl,
            formats,
        }
    }

    /// Target formats this pipeline was compiled for.
    #[inline]
    pub const fn formats(&self) -> TargetFormats {
        self.formats
    }

    /// Allocates GPU uniform storage for one decal instance.
    pub fn create_decal(&self, device: &wgpu::Device) -> DecalGpu {
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-decal-uniforms"),
            size: std::mem::size_of::<DecalUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        DecalGpu {
            uniform_buf,
            bound: None,
        }
    }

    /// Records the 36-vertex unit-cube backface draw for `decal` into `pass`.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, decal: &DecalGpu) {
        let Some((_, _, bg)) = &decal.bound else {
            return;
        };
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.draw(0..36, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decal_uniforms_layout_is_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<DecalUniforms>(), 400);
        assert_eq!(std::mem::size_of::<DecalUniforms>() % 16, 0);
    }
}
