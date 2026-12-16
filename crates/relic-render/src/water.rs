//! Water surfaces ([`relic_core::Water`]): a rippled rectangle that reflects the scene or the
//! sky and shows the ground under it through its body colour.
//!
//! [`WaterPass`] draws each surface after the opaque scene. A surface reads up to three images
//! of the frame: the scene mirrored in its plane (drawn by [`crate::Renderer`] like a
//! [`relic_core::Reflector`]), the opaque scene behind it, and that scene's depth, from which
//! it takes how deep the water is. Each is optional; see [`WaterInputs`].

mod wgsl;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use relic_core::{Camera, Scene, WaterEntry};
use wgpu::util::DeviceExt;

use crate::context::{DEPTH_FORMAT, TargetFormats, color_target, uniform_entry};
use crate::ibl::create_trilinear_clamp_sampler;
use crate::target::OffscreenTarget;
use crate::texture::sampled_texture_entry;

/// Most water surfaces that reflect the scene itself in one frame; further ones reflect the
/// environment instead.
pub const MAX_WATER_REFLECTIONS: usize = 2;

/// The surface shows the opaque scene behind it and knows its depth.
const FLAG_SCENE: u32 = 1;
/// The surface reflects the scene mirrored in its plane.
const FLAG_PLANAR: u32 = 2;
/// The surface reflects, and is lit by, an environment map.
const FLAG_ENVIRONMENT: u32 = 4;

/// Per-surface uniform block (WGSL `Uniforms`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct WaterUniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    mirror_view_proj: [[f32; 4]; 4],
    world: [[f32; 4]; 4],
    camera_distortion: [f32; 4],
    size_fog: [f32; 4],
    fog_hdr: [f32; 4],
    axis_x: [f32; 4],
    axis_y: [f32; 4],
    axis_z: [f32; 4],
    layers: [[f32; 4]; 2],
    shallow_clarity: [f32; 4],
    deep_shore: [f32; 4],
    body_light: [f32; 4],
    sun_dir_f0: [f32; 4],
    sun_flags: [f32; 4],
    env: [f32; 4],
    background: [f32; 4],
}

/// What a water surface can read this frame besides its own parameters.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct WaterInputs {
    /// World → clip matrix of the mirrored camera whose image the surface reflects.
    pub(crate) mirror_view_proj: Option<Mat4>,
    /// Whether the opaque scene behind the surface, and its depth, are captured this frame.
    pub(crate) scene_behind: bool,
    /// Whether an environment map is bound.
    pub(crate) environment: bool,
    /// Whether the target takes unbounded radiance (no highlight roll-off).
    pub(crate) hdr_output: bool,
}

impl WaterUniforms {
    /// Uniforms of `entry` placed by `world` in `scene`, seen by `camera`.
    pub(crate) fn new(
        entry: &WaterEntry,
        world: Mat4,
        scene: &Scene,
        camera: &Camera,
        inputs: WaterInputs,
    ) -> Self {
        let surface = &entry.surface;
        let axis = |local: Vec3| {
            let v = world.transform_vector3(local);
            let len = v.length();
            let unit = if len > 1e-12 { v / len } else { local };
            [unit.x, unit.y, unit.z, len]
        };
        let (axis_x, mut axis_y, axis_z) = (axis(Vec3::X), axis(Vec3::Y), axis(Vec3::Z));
        let up = Vec3::new(axis_y[0], axis_y[1], axis_y[2]);
        axis_y[3] = surface.roughness.clamp(0.0, 1.0);

        let view_proj = camera.view_proj();
        let (fog_color, fog_near, fog_range) = match scene.fog {
            Some(f) => (f.color, f.near, (f.far - f.near).max(0.0)),
            None => ([0.0; 3], 0.0, 0.0),
        };
        let layer = |i: usize| {
            let layer = surface.layers[i];
            let offset = layer.offset_at(scene.time, surface.flow);
            [
                offset.x,
                offset.y,
                1.0 / layer.wavelength.max(1e-3),
                layer.strength.max(0.0),
            ]
        };

        // Light the water body scatters back: the sun on a level surface, and the ambient lights.
        let sun = &scene.directional_light;
        let sun_radiance = Vec3::from(sun.color) * sun.intensity.max(0.0);
        let mut body_light = sun_radiance * sun.direction.dot(up).max(0.0)
            + Vec3::from(scene.ambient_light.color) * scene.ambient_light.intensity.max(0.0);
        if let Some(hemi) = &scene.hemisphere_light {
            let sky = hemi.up.dot(up) * 0.5 + 0.5;
            body_light += Vec3::from(hemi.ground_color).lerp(Vec3::from(hemi.sky_color), sky)
                * hemi.intensity.max(0.0);
        }

        let (env_intensity, yaw) = match scene.environment() {
            Some(cfg) if inputs.environment => (
                (cfg.intensity * scene.environment_intensity).max(0.0),
                cfg.rotation_yaw,
            ),
            _ => (0.0, 0.0),
        };
        let mut flags = 0;
        if inputs.scene_behind {
            flags |= FLAG_SCENE;
        }
        if inputs.mirror_view_proj.is_some() {
            flags |= FLAG_PLANAR;
        }
        if inputs.environment {
            flags |= FLAG_ENVIRONMENT;
        }

        let rgb = |c: [f32; 3], w: f32| [c[0], c[1], c[2], w];
        Self {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            mirror_view_proj: inputs
                .mirror_view_proj
                .unwrap_or(Mat4::IDENTITY)
                .to_cols_array_2d(),
            world: world.to_cols_array_2d(),
            camera_distortion: [
                camera.eye.x,
                camera.eye.y,
                camera.eye.z,
                surface.distortion.max(0.0),
            ],
            size_fog: [entry.size.x, entry.size.y, fog_near, fog_range],
            fog_hdr: rgb(fog_color, f32::from(u8::from(inputs.hdr_output))),
            axis_x,
            axis_y,
            axis_z,
            layers: [layer(0), layer(1)],
            shallow_clarity: rgb(surface.shallow_color, 1.0 / surface.clarity.max(1e-3)),
            deep_shore: rgb(surface.deep_color, surface.shore_softness.max(0.0)),
            body_light: rgb(body_light.to_array(), 0.0),
            sun_dir_f0: [
                sun.direction.x,
                sun.direction.y,
                sun.direction.z,
                surface.reflectivity.clamp(0.0, 1.0),
            ],
            sun_flags: rgb(sun_radiance.to_array(), flags as f32),
            env: [env_intensity, yaw.cos(), yaw.sin(), 0.0],
            background: rgb(scene.background, 0.0),
        }
    }
}

/// The views one water surface samples, in binding order after the uniforms.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct WaterViews {
    /// The scene mirrored in the surface's plane.
    pub(crate) reflection: wgpu::TextureView,
    /// The opaque scene behind the surface.
    pub(crate) scene_color: wgpu::TextureView,
    /// Depth of [`Self::scene_color`].
    pub(crate) scene_depth: wgpu::TextureView,
    /// Ripple normal map.
    pub(crate) ripples: wgpu::TextureView,
    /// Prefiltered environment cube.
    pub(crate) environment: wgpu::TextureView,
}

/// Pipeline that draws water surfaces into a color + depth target.
#[derive(Debug)]
pub(crate) struct WaterPass {
    formats: TargetFormats,
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    /// Stand-ins for the images a surface does not have this frame.
    blank: wgpu::TextureView,
    blank_depth: wgpu::TextureView,
    blank_cube: wgpu::TextureView,
}

fn blank_texture(
    device: &wgpu::Device,
    label: &str,
    format: wgpu::TextureFormat,
    layers: u32,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    })
}

fn texture_entry(
    binding: u32,
    sample_type: wgpu::TextureSampleType,
    view_dimension: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

impl WaterPass {
    /// Compiles the water pipeline for `formats`.
    pub(crate) fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-water-shader"),
            source: wgpu::ShaderSource::Wgsl(wgsl::WATER_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-water-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                sampler_entry(1),
                sampled_texture_entry(2),
                sampled_texture_entry(3),
                texture_entry(
                    4,
                    wgpu::TextureSampleType::Depth,
                    wgpu::TextureViewDimension::D2,
                ),
                sampled_texture_entry(5),
                sampler_entry(6),
                texture_entry(
                    7,
                    wgpu::TextureSampleType::Float { filterable: true },
                    wgpu::TextureViewDimension::Cube,
                ),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-water-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-water-pipeline"),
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
                targets: &color_target(formats.color, None),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: formats.depth_state(true, wgpu::CompareFunction::LessEqual),
            multisample: formats.multisample(),
            multiview_mask: None,
            cache: None,
        });
        let blank = blank_texture(
            device,
            "relic-water-blank",
            wgpu::TextureFormat::Rgba8Unorm,
            1,
        )
        .create_view(&Default::default());
        let blank_depth = blank_texture(device, "relic-water-blank-depth", DEPTH_FORMAT, 1)
            .create_view(&Default::default());
        let blank_cube = blank_texture(
            device,
            "relic-water-blank-cube",
            wgpu::TextureFormat::Rgba8Unorm,
            6,
        )
        .create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        Self {
            formats,
            bgl,
            pipeline,
            sampler: create_trilinear_clamp_sampler(device, "relic-water-sampler"),
            blank,
            blank_depth,
            blank_cube,
        }
    }

    /// Whether the pipeline draws into targets of `formats`.
    pub(crate) fn draws_into(&self, formats: TargetFormats) -> bool {
        self.formats == formats
    }

    /// The views of a surface that has only `ripples`: every other image is a blank stand-in.
    pub(crate) fn views(&self, ripples: &wgpu::TextureView) -> WaterViews {
        WaterViews {
            reflection: self.blank.clone(),
            scene_color: self.blank.clone(),
            scene_depth: self.blank_depth.clone(),
            ripples: ripples.clone(),
            environment: self.blank_cube.clone(),
        }
    }

    /// Allocates the uniform buffer of one surface.
    pub(crate) fn create_surface(&self, device: &wgpu::Device) -> WaterSurfaceGpu {
        let uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-water-uniforms"),
            contents: bytemuck::bytes_of(&WaterUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        WaterSurfaceGpu {
            uniforms,
            bound: [None, None],
            current: 0,
        }
    }

    /// Records `surface` (uploaded with [`WaterSurfaceGpu::upload`]) into `pass`. A surface
    /// that was never uploaded draws nothing.
    pub(crate) fn draw(&self, pass: &mut wgpu::RenderPass<'_>, surface: &WaterSurfaceGpu) {
        let Some(binding) = &surface.bound[surface.current] else {
            return;
        };
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &binding.bind_group, &[]);
        pass.draw(0..6, 0..1);
    }
}

/// One set of images a surface is bound to.
#[derive(Debug)]
struct WaterBinding {
    views: WaterViews,
    ripple_sampler: wgpu::Sampler,
    bind_group: wgpu::BindGroup,
}

/// GPU state of one water surface: its uniforms and the images it is bound to.
#[derive(Debug)]
pub(crate) struct WaterSurfaceGpu {
    uniforms: wgpu::Buffer,
    /// The last two sets of images the surface was bound to. A surface seen in the main view
    /// and in a mirror or probe alternates between two sets each frame, and keeps both.
    bound: [Option<WaterBinding>; 2],
    /// Which of [`Self::bound`] the last upload chose.
    current: usize,
}

impl WaterSurfaceGpu {
    /// Writes `uniforms` and binds `views`, the ripples sampled with `ripple_sampler`. A bind
    /// group is built only for a set of images that neither of the last two uploads used.
    pub(crate) fn upload(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        pass: &WaterPass,
        uniforms: &WaterUniforms,
        views: WaterViews,
        ripple_sampler: &wgpu::Sampler,
    ) {
        uploader.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(uniforms));
        let same = |binding: &Option<WaterBinding>| {
            binding.as_ref().is_some_and(|binding| {
                binding.views == views && binding.ripple_sampler == *ripple_sampler
            })
        };
        if let Some(index) = self.bound.iter().position(same) {
            self.current = index;
            return;
        }
        let view = |binding, view| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        };
        let sampler = |binding, sampler| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::Sampler(sampler),
        };
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-water-bg"),
            layout: &pass.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniforms.as_entire_binding(),
                },
                sampler(1, &pass.sampler),
                view(2, &views.reflection),
                view(3, &views.scene_color),
                view(4, &views.scene_depth),
                view(5, &views.ripples),
                sampler(6, ripple_sampler),
                view(7, &views.environment),
            ],
        });
        // Replace the set the previous upload did not use.
        self.current = 1 - self.current;
        self.bound[self.current] = Some(WaterBinding {
            views,
            ripple_sampler: ripple_sampler.clone(),
            bind_group,
        });
    }

    /// The bind group the next draw uses.
    #[cfg(test)]
    fn bind_group(&self) -> Option<&wgpu::BindGroup> {
        self.bound[self.current]
            .as_ref()
            .map(|binding| &binding.bind_group)
    }
}

/// A single-sample copy of the opaque scene's depth, taken between the opaque and the
/// transparent phase so that water can read it while the depth attachment is in use.
///
/// The pipeline stays compiled while the copy's texture comes and goes with the water in view
/// (see [`Self::release_texture`]).
#[derive(Debug)]
pub(crate) struct SceneDepthCopy {
    pipeline: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
    samples: u32,
    /// The copy and its size, while it is allocated.
    texture: Option<((u32, u32), wgpu::TextureView)>,
    source: Option<(wgpu::TextureView, wgpu::BindGroup)>,
}

impl SceneDepthCopy {
    /// Compiles the copy for depth targets of `samples` samples. Its texture is allocated by
    /// [`Self::ensure_size`].
    pub(crate) fn new(device: &wgpu::Device, samples: u32) -> Self {
        let multisampled = samples > 1;
        let source_type = if multisampled {
            "texture_depth_multisampled_2d"
        } else {
            "texture_depth_2d"
        };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-water-depth-copy-shader"),
            source: wgpu::ShaderSource::Wgsl(
                wgsl::DEPTH_COPY_WGSL
                    .replace("/*DEPTH*/", source_type)
                    .into(),
            ),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-water-depth-copy-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled,
                },
                count: None,
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-water-depth-copy-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-water-depth-copy-pipeline"),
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
                targets: &[],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        Self {
            pipeline,
            bgl,
            samples,
            texture: None,
            source: None,
        }
    }

    fn allocate(device: &wgpu::Device, (width, height): (u32, u32)) -> wgpu::TextureView {
        device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("relic-water-scene-depth"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default())
    }

    /// Whether this copy reads depth targets of `samples` samples.
    pub(crate) fn reads(&self, samples: u32) -> bool {
        self.samples == samples
    }

    /// Allocates the copy at `width × height`, or resizes it.
    pub(crate) fn ensure_size(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let size = (width.max(1), height.max(1));
        if self.texture.as_ref().is_none_or(|(had, _)| *had != size) {
            self.texture = Some((size, Self::allocate(device, size)));
        }
    }

    /// Frees the copy's texture and keeps the pipeline.
    pub(crate) fn release_texture(&mut self) {
        self.texture = None;
        self.source = None;
    }

    /// The copied depth, while the copy is allocated.
    pub(crate) fn view(&self) -> Option<&wgpu::TextureView> {
        self.texture.as_ref().map(|(_, view)| view)
    }

    /// Records the copy of `target`'s depth. A target without depth, or of another size or
    /// sample count than the copy, is left alone.
    pub(crate) fn capture(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenTarget,
    ) {
        let (Some(depth), Some((size, copy))) = (target.depth_view(), &self.texture) else {
            return;
        };
        if (target.width(), target.height()) != *size || target.samples() != self.samples {
            return;
        }
        if !self.source.as_ref().is_some_and(|(view, _)| view == depth) {
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-water-depth-copy-bg"),
                layout: &self.bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(depth),
                }],
            });
            self.source = Some((depth.clone(), bind_group));
        }
        let Some((_, bind_group)) = &self.source else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-water-depth-copy"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: copy,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec2;
    use relic_core::{DirectionalLight, PerspectiveCamera, Water, WaterSurface, WaveLayer};

    use super::*;

    fn camera() -> Camera {
        PerspectiveCamera::new(0.8, 1.0, 0.1, 50.0)
            .look_at(Vec3::new(0.0, 2.0, 4.0), Vec3::ZERO)
            .into_camera()
    }

    /// A surface seen in the main view and in a mirror alternates between two sets of images
    /// every frame; neither may cost a new bind group once both are built.
    #[test]
    fn a_surface_keeps_one_bind_group_for_each_of_two_alternating_views() {
        let Ok(gpu) = crate::GpuContext::headless() else {
            return;
        };
        let device = &gpu.device;
        let pass = WaterPass::new(device, TargetFormats::default());
        let ripples = blank_texture(device, "ripples", wgpu::TextureFormat::Rgba8Unorm, 1)
            .create_view(&Default::default());
        let mirrored = blank_texture(device, "mirror", wgpu::TextureFormat::Rgba8Unorm, 1)
            .create_view(&Default::default());
        let sampler = device.create_sampler(&Default::default());
        let other_view = pass.views(&ripples);
        let main_view = WaterViews {
            reflection: mirrored,
            ..pass.views(&ripples)
        };
        let uniforms = WaterUniforms::zeroed();
        let mut surface = pass.create_surface(device);
        let mut bound = |views: &WaterViews| {
            let mut uploader = crate::upload::BufferUploader::from_queue(&gpu.queue);
            surface.upload(
                device,
                &mut uploader,
                &pass,
                &uniforms,
                views.clone(),
                &sampler,
            );
            surface.bind_group().cloned()
        };

        let main_bg = bound(&main_view);
        let other_bg = bound(&other_view);
        assert!(main_bg.is_some() && main_bg != other_bg);
        for _ in 0..3 {
            assert_eq!(
                bound(&main_view),
                main_bg,
                "the main view's bind group is kept"
            );
            assert_eq!(
                bound(&other_view),
                other_bg,
                "the mirror's bind group is kept"
            );
        }
        // A third set replaces the one used longest ago.
        let third = WaterViews {
            environment: pass.blank_cube.clone(),
            ripples: pass.blank.clone(),
            ..other_view.clone()
        };
        let third_bg = bound(&third);
        assert!(third_bg != main_bg && third_bg != other_bg);
        assert_eq!(bound(&other_view), other_bg);
    }

    #[test]
    fn uniforms_are_16_byte_aligned_and_match_the_shader_block() {
        assert_eq!(std::mem::size_of::<WaterUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<WaterUniforms>(), 4 * 64 + 15 * 16);
    }

    #[test]
    fn uniforms_follow_the_surface_the_time_and_what_the_frame_offers() {
        let mut scene = Scene::new().with_directional_light(DirectionalLight::new(Vec3::Y, 2.0));
        let surface = WaterSurface::lake()
            .with_layer(0, WaveLayer::new(Vec2::X, 4.0, 1.0).with_strength(0.5))
            .with_clarity(2.0)
            .with_shore_softness(0.25);
        let node = scene.add_water(Water::new(6.0, 3.0).with_surface(surface));
        let entry = scene.waters()[0].clone();
        // Twice as long along X, and tipped so that its +Y faces +Z.
        let world = Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2)
            * Mat4::from_scale(Vec3::new(2.0, 1.0, 1.0));
        assert_eq!(entry.node, node);

        scene.time = 1.0;
        let plain = WaterUniforms::new(&entry, world, &scene, &camera(), WaterInputs::default());
        assert_eq!(plain.sun_flags[3], 0.0);
        assert_eq!(plain.size_fog, [6.0, 3.0, 0.0, 0.0]);
        assert!((Vec3::from_slice(&plain.axis_y[..3]) - Vec3::Z).length() < 1e-6);
        assert!(
            (plain.axis_x[3] - 2.0).abs() < 1e-6,
            "ripples keep their world size"
        );
        // A quarter of a repeat after one second, at half strength.
        assert!((plain.layers[0][0] - 0.25).abs() < 1e-6);
        assert_eq!(plain.layers[0][2..], [0.25, 0.5]);
        assert_eq!(plain.shallow_clarity[3], 0.5);
        assert_eq!(plain.deep_shore[3], 0.25);
        // The sun is edge-on to the tipped surface, so only the ambient light reaches its body.
        let ambient = Vec3::from(scene.ambient_light.color) * scene.ambient_light.intensity;
        assert!((Vec3::from_slice(&plain.body_light[..3]) - ambient).length() < 1e-5);

        scene.time = 2.0;
        let later = WaterUniforms::new(&entry, world, &scene, &camera(), WaterInputs::default());
        assert!(
            (later.layers[0][0] - 0.5).abs() < 1e-6,
            "ripples move with scene time"
        );

        let full = WaterUniforms::new(
            &entry,
            world,
            &scene,
            &camera(),
            WaterInputs {
                mirror_view_proj: Some(Mat4::IDENTITY),
                scene_behind: true,
                environment: true,
                hdr_output: true,
            },
        );
        assert_eq!(full.sun_flags[3], 7.0);
        assert_eq!(full.fog_hdr[3], 1.0);
        // No environment map in the scene: the flag alone lends it no light.
        assert_eq!(full.env[0], 0.0);
    }
}
