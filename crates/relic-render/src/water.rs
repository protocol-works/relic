//! Water surfaces ([`relic_core::Water`]): a rippled rectangle that reflects the scene or the
//! sky and shows the ground under it through its body colour.
//!
//! [`WaterPass`] draws each surface after the opaque scene. A surface reads up to three images
//! of the frame: the scene mirrored in its plane (drawn by [`crate::Renderer`] like a
//! [`relic_core::Reflector`]), the opaque scene behind it, and that scene's depth, from which
//! it takes how deep the water is. Each is optional; see [`WaterInputs`].

#[cfg(feature = "water-ripples")]
pub(crate) mod ripples;
mod wgsl;
#[cfg(feature = "water-caustics")]
mod wgsl_caustics;

#[cfg(not(feature = "water-caustics"))]
const WATER_WGSL: &str = wgsl::WATER_WGSL;
#[cfg(feature = "water-caustics")]
const WATER_WGSL: &str = wgsl_caustics::WATER_WGSL;

pub(crate) const DEPTH_COPY_WGSL: &str = wgsl::DEPTH_COPY_WGSL;

use std::num::NonZeroU32;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3};
use relic_core::{Camera, Scene, WaterCourse, WaterEntry};
use wgpu::util::DeviceExt;

use crate::color_hook::ColorHookBinding;
use crate::context::{DEPTH_FORMAT, TargetFormats, color_target, uniform_entry};
use crate::ibl::create_trilinear_clamp_sampler;
use crate::shader_module::Patch;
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
/// The surface samples the interactive 2D shallow-water ripple heightfield at `@binding(8)`.
#[cfg(feature = "water-ripples")]
const FLAG_RIPPLES_SIM: u32 = 8;
/// The surface follows a [`WaterCourse`]: its axes come with its vertices.
const FLAG_COURSE: u32 = 16;

/// One vertex of a surface (WGSL `VertIn`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct WaterVertex {
    position: [f32; 3],
    across: [f32; 3],
    along: [f32; 3],
    plane: [f32; 2],
}

const VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 4] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3, 3 => Float32x2];

/// Two counter-clockwise triangles on the local `XZ` plane, facing `+Y`: every water without a course.
fn flat_vertices() -> [WaterVertex; 6] {
    [
        [-0.5, 0.5],
        [0.5, 0.5],
        [0.5, -0.5],
        [-0.5, 0.5],
        [0.5, -0.5],
        [-0.5, -0.5],
    ]
    .map(|[x, z]| WaterVertex {
        position: [x, 0.0, z],
        across: Vec3::X.to_array(),
        along: Vec3::Z.to_array(),
        plane: [x, z],
    })
}

/// Triangles of a surface along `course`, counter-clockwise seen from above it.
fn course_vertices(course: &WaterCourse) -> Vec<WaterVertex> {
    let sections = course.sections();
    // The right-hand and the left-hand end of each section.
    let ends: Vec<[WaterVertex; 2]> = sections
        .iter()
        .enumerate()
        .map(|(i, section)| {
            let before = sections[i.saturating_sub(1)].middle;
            let after = sections[(i + 1).min(sections.len() - 1)].middle;
            let half = section.right.length();
            let left = -section.right / half;
            let on = after - before;
            let along = (on - left * on.dot(left)).normalize_or(left.any_orthonormal_vector());
            [-1.0, 1.0].map(|side: f32| WaterVertex {
                position: (section.middle + left * (half * side)).to_array(),
                across: left.to_array(),
                along: along.to_array(),
                plane: [half * side, section.along],
            })
        })
        .collect();
    ends.windows(2)
        .flat_map(|pair| {
            let ([near_right, near_left], [far_right, far_left]) = (pair[0], pair[1]);
            [
                far_right, far_left, near_left, far_right, near_left, near_right,
            ]
        })
        .collect()
}

/// What the vertices of `entry` are multiplied by along its local `X` and `Z`: those of a course are
/// where they are, and those of a rectangle are its unit corners.
pub(crate) fn vertex_scale(entry: &WaterEntry) -> Vec2 {
    if entry.course.is_some() {
        Vec2::ONE
    } else {
        entry.size
    }
}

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
    /// Right-eye view-projection matrix used when multiview is active.
    view_proj_right: [[f32; 4]; 4],
    /// Right-eye world position (`xyz`) used when multiview is active.
    camera_right: [f32; 4],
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
    /// Linear exposure multiplier applied before AgX tone mapping when `hdr_output` is `false`.
    pub(crate) direct_exposure: f32,
    /// Whether the interactive 2D shallow-water ripple heightfield is bound and active.
    #[cfg(feature = "water-ripples")]
    pub(crate) ripples_sim: bool,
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
            let offset = layer.offset_at(surface.time(scene.time), surface.flow);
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
        #[cfg(feature = "water-ripples")]
        if inputs.ripples_sim {
            flags |= FLAG_RIPPLES_SIM;
        }
        if entry.course.is_some() {
            flags |= FLAG_COURSE;
        }
        let size = vertex_scale(entry);

        let rgb = |c: [f32; 3], w: f32| [c[0], c[1], c[2], w];
        #[cfg(feature = "water-caustics")]
        let (caustics_time, caustics_intensity, foam_intensity) = (
            surface.time(scene.time).rem_euclid(1000.0),
            if surface.caustics.is_finite() {
                surface.caustics.max(0.0)
            } else {
                0.0
            },
            if surface.shoreline_foam.is_finite() {
                surface.shoreline_foam.max(0.0)
            } else {
                0.0
            },
        );
        #[cfg(not(feature = "water-caustics"))]
        let (caustics_time, caustics_intensity, foam_intensity) = (0.0, 0.0, 0.0);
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
            size_fog: [size.x, size.y, fog_near, fog_range],
            fog_hdr: rgb(
                fog_color,
                if inputs.hdr_output {
                    1.0
                } else if inputs.direct_exposure.is_finite() && inputs.direct_exposure > 0.0 {
                    -inputs.direct_exposure
                } else {
                    -1.0
                },
            ),
            axis_x,
            axis_y,
            axis_z,
            layers: [layer(0), layer(1)],
            shallow_clarity: rgb(surface.shallow_color, 1.0 / surface.clarity.max(1e-3)),
            deep_shore: rgb(surface.deep_color, surface.shore_softness.max(0.0)),
            body_light: rgb(body_light.to_array(), caustics_time),
            sun_dir_f0: [
                sun.direction.x,
                sun.direction.y,
                sun.direction.z,
                surface.reflectivity.clamp(0.0, 1.0),
            ],
            sun_flags: rgb(sun_radiance.to_array(), flags as f32),
            env: [env_intensity, yaw.cos(), yaw.sin(), caustics_intensity],
            background: rgb(scene.background, foam_intensity),
            view_proj_right: view_proj.to_cols_array_2d(),
            camera_right: [camera.eye.x, camera.eye.y, camera.eye.z, 0.0],
        }
    }

    /// Populates the right-eye view-projection and eye position for single-pass stereo multiview.
    pub(crate) fn with_right_eye(mut self, right_camera: &Camera) -> Self {
        self.view_proj_right = right_camera.view_proj().to_cols_array_2d();
        self.camera_right = [
            right_camera.eye.x,
            right_camera.eye.y,
            right_camera.eye.z,
            0.0,
        ];
        self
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
    /// Simulated 2D shallow-water ripple heightfield (`(h_curr, h_prev, slope_x, slope_z)`).
    #[cfg(feature = "water-ripples")]
    pub(crate) sim_ripples: wgpu::TextureView,
}

/// Pipeline that draws water surfaces into a color + depth target.
#[derive(Debug)]
pub(crate) struct WaterPass {
    hook: Option<ColorHookBinding>,
    formats: TargetFormats,
    multiview_mask: Option<NonZeroU32>,
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    /// The vertices of every surface that has no course.
    flat: wgpu::Buffer,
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

fn patch_water_wgsl_for_multiview(base_source: &str) -> String {
    base_source
        .replacen(
            "@location(1) plane_pos: vec2<f32>,",
            "@location(1) plane_pos: vec2<f32>,\n    @location(3) @interpolate(flat) view_index: u32,",
            1,
        )
        .replacen(
            "fn vs_main(vertex: VertIn) -> VertOut {",
            "fn vs_main(vertex: VertIn, @builtin(view_index) view_index: u32) -> VertOut {",
            1,
        )
        .replacen(
            "    out.clip_pos = u.view_proj * world;\n    return out;",
            "    var vp = u.view_proj;\n    if (view_index != 0u) {\n        vp = u.view_proj_right;\n    }\n    out.clip_pos = vp * world;\n    out.view_index = view_index;\n    return out;",
            1,
        )
        .replace(
            "u.camera_distortion.xyz",
            "select(u.camera_right.xyz, u.camera_distortion.xyz, in.view_index == 0u)",
        )
}

impl WaterPass {
    /// Compiles the water pipeline for `formats`.
    #[cfg(test)]
    pub(crate) fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        Self::new_with_multiview(device, formats, None, None)
    }

    /// Compiles the water pipeline for `formats` and an optional multiview mask.
    pub(crate) fn new_with_multiview(
        device: &wgpu::Device,
        formats: TargetFormats,
        multiview_mask: Option<NonZeroU32>,
        hook: Option<&ColorHookBinding>,
    ) -> Self {
        #[cfg(not(feature = "water-ripples"))]
        let base_source: std::borrow::Cow<'_, str> = WATER_WGSL.into();
        #[cfg(feature = "water-ripples")]
        let base_source: std::borrow::Cow<'_, str> =
            ripples::inject_ripples_wgsl(WATER_WGSL).into();
        let source = format!("{}\n{base_source}", crate::post::TONEMAP_AGX_WGSL);
        let patch: Option<Patch<'_>> = multiview_mask.map(|_| &patch_water_wgsl_for_multiview as _);
        let shader = crate::shader_module::create(
            device,
            "relic-water-shader",
            &source,
            hook.map(|hook| hook.shader(0)),
            patch,
        );
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-water-bgl"),
            entries: &ColorHookBinding::with_layout_entry(
                hook,
                &[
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
                    #[cfg(feature = "water-ripples")]
                    sampled_texture_entry(8),
                ],
            ),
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
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<WaterVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &VERTEX_ATTRIBUTES,
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &color_target(formats.color, None),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: formats.depth_state(true, wgpu::CompareFunction::LessEqual),
            multisample: formats.multisample(),
            multiview_mask,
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
            hook: hook.cloned(),
            formats,
            multiview_mask,
            bgl,
            pipeline,
            sampler: create_trilinear_clamp_sampler(device, "relic-water-sampler"),
            flat: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-water-flat"),
                contents: bytemuck::cast_slice(&flat_vertices()),
                usage: wgpu::BufferUsages::VERTEX,
            }),
            blank,
            blank_depth,
            blank_cube,
        }
    }

    /// Whether the pipeline draws into targets of `formats` with `multiview_mask`.
    pub(crate) fn draws_into(
        &self,
        formats: TargetFormats,
        multiview_mask: Option<NonZeroU32>,
    ) -> bool {
        self.formats == formats && self.multiview_mask == multiview_mask
    }

    /// The views of a surface that has only `ripples`: every other image is a blank stand-in.
    pub(crate) fn views(&self, ripples: &wgpu::TextureView) -> WaterViews {
        WaterViews {
            reflection: self.blank.clone(),
            scene_color: self.blank.clone(),
            scene_depth: self.blank_depth.clone(),
            ripples: ripples.clone(),
            environment: self.blank_cube.clone(),
            #[cfg(feature = "water-ripples")]
            sim_ripples: self.blank.clone(),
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
            course: None,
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
        let Some((vertices, count)) = self.vertices(surface) else {
            return;
        };
        pass.set_vertex_buffer(0, vertices.slice(..));
        pass.draw(0..count, 0..1);
    }

    /// The [`WaterVertex`] triangles of `surface` and how many vertices they have, or `None` if its
    /// course is too short to have any.
    pub(crate) fn vertices<'a>(
        &'a self,
        surface: &'a WaterSurfaceGpu,
    ) -> Option<(&'a wgpu::Buffer, u32)> {
        match &surface.course {
            Some(course) => Some((course.vertices.as_ref()?, course.count)),
            None => Some((&self.flat, 6)),
        }
    }
}

/// One set of images a surface is bound to.
#[derive(Debug)]
struct WaterBinding {
    views: WaterViews,
    ripple_sampler: wgpu::Sampler,
    bind_group: wgpu::BindGroup,
}

/// The vertices of a surface that follows a course.
#[derive(Debug)]
struct CourseGpu {
    of: Arc<WaterCourse>,
    /// `None` when the course is too short to have any.
    vertices: Option<wgpu::Buffer>,
    count: u32,
}

/// GPU state of one water surface: its uniforms and the images it is bound to.
#[derive(Debug)]
pub(crate) struct WaterSurfaceGpu {
    uniforms: wgpu::Buffer,
    course: Option<CourseGpu>,
    /// The last two sets of images the surface was bound to. A surface seen in the main view
    /// and in a mirror or probe alternates between two sets each frame, and keeps both.
    bound: [Option<WaterBinding>; 2],
    /// Which of [`Self::bound`] the last upload chose.
    current: usize,
}

impl WaterSurfaceGpu {
    /// Makes the surface follow `course`. Its vertices are built once for each course.
    pub(crate) fn follow(&mut self, device: &wgpu::Device, course: Option<&Arc<WaterCourse>>) {
        let Some(course) = course else {
            self.course = None;
            return;
        };
        if self
            .course
            .as_ref()
            .is_some_and(|have| Arc::ptr_eq(&have.of, course))
        {
            return;
        }
        let vertices = course_vertices(course);
        self.course = Some(CourseGpu {
            of: Arc::clone(course),
            count: vertices.len() as u32,
            vertices: (!vertices.is_empty()).then(|| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("relic-water-course"),
                    contents: bytemuck::cast_slice(&vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                })
            }),
        });
    }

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
            entries: &ColorHookBinding::with_entry(
                pass.hook.as_ref(),
                &[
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
                    #[cfg(feature = "water-ripples")]
                    view(8, &views.sim_ripples),
                ],
            ),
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
        assert_eq!(std::mem::size_of::<WaterUniforms>(), 5 * 64 + 16 * 16);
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
                direct_exposure: 1.0,
                #[cfg(feature = "water-ripples")]
                ripples_sim: false,
            },
        );
        assert_eq!(full.sun_flags[3], 7.0);
        assert_eq!(full.fog_hdr[3], 1.0);
        // No environment map in the scene: the flag alone lends it no light.
        assert_eq!(full.env[0], 0.0);
    }

    #[test]
    fn water_multiview_patch_adds_view_index_with_and_without_ripples() {
        #[cfg(feature = "water-ripples")]
        let base = ripples::inject_ripples_wgsl(WATER_WGSL);
        #[cfg(not(feature = "water-ripples"))]
        let base = WATER_WGSL.to_owned();
        let patched = patch_water_wgsl_for_multiview(&base);
        assert!(
            patched.contains("@location(3) @interpolate(flat) view_index: u32,"),
            "VertOut must declare view_index at non-colliding location(3)"
        );
        assert!(patched.contains("@builtin(view_index) view_index: u32"));
        assert!(patched.contains("out.view_index = view_index;"));
        assert!(patched.contains("u.view_proj_right"));
        assert!(patched.contains("u.camera_right.xyz"));
        assert!(
            patched.contains(
                "select(u.camera_right.xyz, u.camera_distortion.xyz, in.view_index == 0u)"
            )
        );
        let full_wgsl = format!("{}\n{patched}", crate::post::TONEMAP_AGX_WGSL);
        let module = wgpu::naga::front::wgsl::parse_str(&full_wgsl).expect("parse water multiview");
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::MULTIVIEW,
        )
        .validate(&module)
        .expect("validate water multiview WGSL");
        #[cfg(feature = "xr")]
        if let Ok(gpu) =
            crate::GpuContext::headless_with(crate::GpuContextOptions::new().with_multiview(true))
            && crate::supports_multiview(&gpu.device)
        {
            let _pass = WaterPass::new_with_multiview(
                &gpu.device,
                TargetFormats::single_sample(),
                crate::xr::STEREO_MULTIVIEW_MASK,
                None,
            );
        }
    }
}
