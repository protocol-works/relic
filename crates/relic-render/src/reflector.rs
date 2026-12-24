//! Planar mirror surfaces ([`ReflectorPass`]): a rectangle that shows the scene as rendered
//! from the camera mirrored in its plane.
//!
//! The mirrored image is drawn by [`crate::Renderer`] into an offscreen target (see
//! [`relic_core::mirror_camera`]). This pass projects each fragment of the rectangle through the
//! mirrored camera to find the texel it reflects, so the image needs no flipping, and reads a
//! blurrier mip level as roughness rises.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use relic_core::{Camera, Fog, ReflectorEntry};
use wgpu::util::DeviceExt;

use crate::color_hook::ColorHookBinding;
use crate::context::{TargetFormats, color_target, uniform_entry};
use crate::irradiance_volume::{IrradianceVolumeBinding, ProbeLightGroup, probe_light_wgsl};

/// Bind group index of the pass's [`ProbeLightGroup`].
const PROBE_GROUP: u32 = 1;
use crate::texture::sampled_texture_entry;

/// Most planar mirrors a [`crate::Renderer`] reflects in one frame; further ones are not drawn.
pub const MAX_REFLECTORS: usize = 4;

const REFLECTOR_WGSL: &str = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
    mirror_view_proj: mat4x4<f32>,
    world: mat4x4<f32>,
    color_reflectivity: vec4<f32>,
    camera_pos_lod: vec4<f32>,
    size_fog: vec4<f32>,
    fog_color: vec4<f32>,
    normal: vec4<f32>,
    ripples: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var reflection_sampler: sampler;
@group(0) @binding(2) var reflection: texture_2d<f32>;

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) local_xz: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertOut {
    // Two counter-clockwise triangles on the local XZ plane, facing +Y.
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-0.5, 0.5), vec2<f32>(0.5, 0.5), vec2<f32>(0.5, -0.5),
        vec2<f32>(-0.5, 0.5), vec2<f32>(0.5, -0.5), vec2<f32>(-0.5, -0.5),
    );
    let corner = corners[vi] * u.size_fog.xy;
    let world = u.world * vec4<f32>(corner.x, 0.0, corner.y, 1.0);
    var out: VertOut;
    out.world_pos = world.xyz;
    out.local_xz = corner;
    out.clip_pos = u.view_proj * world;
    return out;
}

@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let clip = u.mirror_view_proj * vec4<f32>(in.world_pos, 1.0);
    let ndc = clip.xy / max(clip.w, 1e-6);
    let to_eye = u.camera_pos_lod.xyz - in.world_pos;
    let dist = length(to_eye);
    var surf_normal = u.normal.xyz;
    var uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let ripple_strength = u.ripples.x;
    if ripple_strength > 1e-5 {
        let p = in.local_xz * max(u.ripples.y, 1e-3);
        let t = u.ripples.z;
        let ph0 = dot(p, vec2<f32>(1.0, 0.32)) + t * 1.15;
        let ph1 = dot(p, vec2<f32>(-0.58, 0.86)) - t * 0.92;
        let ph2 = dot(p, vec2<f32>(0.37, -1.14)) + t * 1.43;
        let grad = (vec2<f32>(1.0, 0.32) * cos(ph0)
            + vec2<f32>(-0.58, 0.86) * cos(ph1) * 0.75
            + vec2<f32>(0.37, -1.14) * cos(ph2) * 0.55) * 0.43;
        let dist_fade = 1.0 / (1.0 + 0.06 * dist);
        uv += grad * (ripple_strength * dist_fade);
        let tx_raw = u.world[0].xyz;
        let tz_raw = u.world[2].xyz;
        let tx = select(vec3<f32>(1.0, 0.0, 0.0), normalize(tx_raw), dot(tx_raw, tx_raw) > 1e-8);
        let tz = select(vec3<f32>(0.0, 0.0, 1.0), normalize(tz_raw), dot(tz_raw, tz_raw) > 1e-8);
        surf_normal = normalize(
            surf_normal + (tx * grad.x + tz * grad.y) * (ripple_strength * 3.0 * dist_fade)
        );
    }
    uv = clamp(uv, vec2<f32>(0.001), vec2<f32>(0.999));
    let lod = u.camera_pos_lod.w;
    var mirrored: vec3<f32>;
    if lod > 1e-3 {
        // Fast 4-tap Dual-Kawase rotated-quad filter smooths glossy / lower-resolution
        // planar reflections without an extra render pass.
        let dims = max(vec2<f32>(textureDimensions(reflection, 0)), vec2<f32>(1.0));
        let half_px = (0.5 + 0.5 * lod) / dims;
        let uv_min = vec2<f32>(0.001);
        let uv_max = vec2<f32>(0.999);
        let s0 = textureSampleLevel(reflection, reflection_sampler, clamp(uv + vec2<f32>(-half_px.x, -half_px.y), uv_min, uv_max), lod).rgb;
        let s1 = textureSampleLevel(reflection, reflection_sampler, clamp(uv + vec2<f32>(half_px.x, -half_px.y), uv_min, uv_max), lod).rgb;
        let s2 = textureSampleLevel(reflection, reflection_sampler, clamp(uv + vec2<f32>(-half_px.x, half_px.y), uv_min, uv_max), lod).rgb;
        let s3 = textureSampleLevel(reflection, reflection_sampler, clamp(uv + vec2<f32>(half_px.x, half_px.y), uv_min, uv_max), lod).rgb;
        mirrored = max((s0 + s1 + s2 + s3) * 0.25, vec3<f32>(0.0));
    } else {
        mirrored = max(
            textureSampleLevel(reflection, reflection_sampler, uv, 0.0).rgb,
            vec3<f32>(0.0),
        );
    }

    let ndotv = clamp(dot(surf_normal, to_eye / max(dist, 1e-6)), 0.0, 1.0);
    let grazing = 1.0 - ndotv;
    let grazing2 = grazing * grazing;
    let f0 = clamp(u.color_reflectivity.w, 0.0, 1.0);
    let fresnel = f0 + (1.0 - f0) * grazing2 * grazing2 * grazing;

    //@hook:    // The hook already recoloured the mirror image, but not the mirror's tint and the fog.
    //@hook:    let hook_here = _relic_hook_at(in.world_pos);
    //@hook:    var rgb = mirrored * _relic_hook_filter(u.color_reflectivity.rgb, hook_here) * fresnel;
    var rgb = mirrored * u.color_reflectivity.rgb * fresnel; //@nohook
    let fog_range = u.size_fog.w;
    if fog_range > 0.0001 {
        let fog = clamp((dist - u.size_fog.z) / fog_range, 0.0, 1.0);
        if (fog > 0.0) {
    //@hook:            let fog_color = u.fog_color.rgb * probe_tint(in.world_pos).fog;
    //@hook:            rgb = mix(rgb, _relic_hook_grade(fog_color, hook_here), fog);
            rgb = mix(rgb, u.fog_color.rgb * probe_tint(in.world_pos).fog, fog); //@nohook
        }
    }
    return vec4<f32>(rgb, 1.0);
}
"#;

/// Per-mirror uniform block (WGSL `Uniforms`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ReflectorUniforms {
    /// World → clip matrix of the camera viewing the mirror.
    pub view_proj: [[f32; 4]; 4],
    /// World → clip matrix of the mirrored camera that rendered the reflection.
    pub mirror_view_proj: [[f32; 4]; 4],
    /// Local → world matrix of the mirror.
    pub world: [[f32; 4]; 4],
    /// **Linear** RGB tint in `xyz`; `w` = head-on reflectance (`0.0..=1.0`).
    pub color_reflectivity: [f32; 4],
    /// Eye position in `xyz`; `w` = mip level of the reflection to sample.
    pub camera_pos_lod: [f32; 4],
    /// `xy` = local width and depth, `z` = fog start distance, `w` = fog range (`0` = no fog).
    pub size_fog: [f32; 4],
    /// **Linear** RGB fog color in `xyz`.
    pub fog_color: [f32; 4],
    /// Unit world-space normal of the mirror in `xyz`.
    pub normal: [f32; 4],
    /// `[ripple_strength, ripple_scale, time * ripple_speed, ripple_speed]` (`[0.0, ..]` = flat).
    pub ripples: [f32; 4],
}

impl ReflectorUniforms {
    /// Uniforms for `entry` placed by `world`, seen by `camera`, reflecting the image rendered
    /// from `mirrored`. `reflection_mips` is the mip count of the reflection texture, over which
    /// the mirror's roughness selects a level.
    pub fn new(
        entry: &ReflectorEntry,
        world: Mat4,
        camera: &Camera,
        mirrored: &Camera,
        reflection_mips: u32,
        fog: Option<Fog>,
    ) -> Self {
        let normal = world.transform_vector3(Vec3::Y).normalize_or(Vec3::Y);
        let lod = entry.roughness.clamp(0.0, 1.0) * reflection_mips.saturating_sub(1) as f32;
        let (fog_color, fog_near, fog_range) = match fog {
            Some(f) => (f.color, f.near, (f.far - f.near).max(0.0)),
            None => ([0.0; 3], 0.0, 0.0),
        };
        Self {
            view_proj: camera.view_proj().to_cols_array_2d(),
            mirror_view_proj: mirrored.view_proj().to_cols_array_2d(),
            world: world.to_cols_array_2d(),
            color_reflectivity: [
                entry.color[0],
                entry.color[1],
                entry.color[2],
                entry.reflectivity,
            ],
            camera_pos_lod: [camera.eye.x, camera.eye.y, camera.eye.z, lod],
            size_fog: [entry.size.x, entry.size.y, fog_near, fog_range],
            fog_color: [fog_color[0], fog_color[1], fog_color[2], 0.0],
            normal: [normal.x, normal.y, normal.z, 0.0],
            ripples: [
                entry.ripple_strength.max(0.0),
                entry.ripple_scale.max(1e-3),
                0.0,
                entry.ripple_speed,
            ],
        }
    }

    /// Evaluates animated ripple phase at `time` seconds (`time * ripple_speed`).
    #[inline]
    #[must_use]
    pub fn with_time(mut self, time: f32) -> Self {
        let t = if time.is_finite() { time } else { 0.0 };
        self.ripples[2] = t * self.ripples[3];
        self
    }
}

/// Pipeline that draws planar mirrors into a color + depth target.
#[derive(Debug)]
pub struct ReflectorPass {
    hook: Option<ColorHookBinding>,
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    probe_light: ProbeLightGroup,
}

impl ReflectorPass {
    /// Compiles the mirror pipeline for `formats`.
    pub fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        Self::with_hook(device, formats, None)
    }

    pub(crate) fn with_hook(
        device: &wgpu::Device,
        formats: TargetFormats,
        hook: Option<&ColorHookBinding>,
    ) -> Self {
        let shader = crate::shader_module::create(
            device,
            "relic-reflector-shader",
            &format!("{REFLECTOR_WGSL}\n{}", probe_light_wgsl(PROBE_GROUP)),
            hook.map(|hook| hook.shader(0)),
            None,
        );
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-reflector-bgl"),
            entries: &ColorHookBinding::with_layout_entry(
                hook,
                &[
                    uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    sampled_texture_entry(2),
                ],
            ),
        });
        let probe_light = ProbeLightGroup::new(device, wgpu::ShaderStages::FRAGMENT);
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-reflector-pl"),
            bind_group_layouts: &[Some(&bgl), Some(probe_light.layout())],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-reflector-pipeline"),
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
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("relic-reflector-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            hook: hook.cloned(),
            bgl,
            pipeline,
            sampler,
            probe_light,
        }
    }

    /// Points the pass at the scene's probe volume for this frame (`None` leaves the fog as it
    /// is) and says whether the fog over the mirrors takes its light.
    pub(crate) fn set_probe_light(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        volume: Option<&IrradianceVolumeBinding>,
        tint_fog: bool,
    ) {
        self.probe_light
            .set_with(device, uploader, volume, tint_fog);
    }

    /// Bilinear clamping sampler for a reflection without a mip pyramid.
    pub fn sampler(&self) -> &wgpu::Sampler {
        &self.sampler
    }

    /// Allocates the uniform buffer of one mirror.
    pub fn create_surface(&self, device: &wgpu::Device) -> ReflectorSurface {
        let uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-reflector-uniforms"),
            contents: bytemuck::bytes_of(&ReflectorUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        ReflectorSurface {
            uniforms,
            bound: None,
        }
    }

    /// Records the mirror `surface` (uploaded with [`ReflectorSurface::upload`]) into `pass`.
    /// A surface that was never uploaded draws nothing.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, surface: &ReflectorSurface) {
        let Some((_, bind_group)) = &surface.bound else {
            return;
        };
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        self.probe_light.bind_for_draw(pass, PROBE_GROUP, false);
        pass.draw(0..6, 0..1);
    }
}

/// GPU state of one mirror: its uniforms and the reflection it is bound to.
#[derive(Debug)]
pub struct ReflectorSurface {
    uniforms: wgpu::Buffer,
    bound: Option<(wgpu::TextureView, wgpu::BindGroup)>,
}

impl ReflectorSurface {
    /// Writes `uniforms` and binds `reflection`, sampled with `sampler`. The bind group is
    /// rebuilt only when `reflection` is a different view than last time.
    pub fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: &ReflectorPass,
        uniforms: &ReflectorUniforms,
        reflection: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
    ) {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.upload_with(device, &mut uploader, pass, uniforms, reflection, sampler);
    }

    /// Like [`Self::upload`], writing uniforms through `uploader`.
    pub(crate) fn upload_with(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        pass: &ReflectorPass,
        uniforms: &ReflectorUniforms,
        reflection: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
    ) {
        uploader.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(uniforms));
        if self
            .bound
            .as_ref()
            .is_some_and(|(view, _)| view == reflection)
        {
            return;
        }
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-reflector-bg"),
            layout: &pass.bgl,
            entries: &ColorHookBinding::with_entry(
                pass.hook.as_ref(),
                &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniforms.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(reflection),
                    },
                ],
            ),
        });
        self.bound = Some((reflection.clone(), bind_group));
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec2;
    use relic_core::{NodeId, PerspectiveCamera, Reflector, Scene};

    use super::*;

    fn entry(node: NodeId, roughness: f32) -> ReflectorEntry {
        ReflectorEntry {
            node,
            size: Vec2::new(4.0, 2.0),
            color: [0.5, 0.6, 0.7],
            reflectivity: 0.8,
            roughness,
            resolution_scale: 1.0,
            clip_bias: 0.0,
            ripple_strength: 0.0,
            ripple_scale: 4.0,
            ripple_speed: 1.0,
            max_draw_distance: None,
            cache_motion_threshold: None,
            redraw_interval: 1,
        }
    }

    #[test]
    fn uniforms_are_16_byte_aligned_and_pick_a_mip_from_roughness() {
        assert_eq!(std::mem::size_of::<ReflectorUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<ReflectorUniforms>(), 3 * 64 + 6 * 16);

        let mut scene = Scene::new();
        let node = scene.add_reflector(Reflector::new(4.0, 2.0));
        let camera = PerspectiveCamera::new(0.8, 1.0, 0.1, 50.0)
            .look_at(Vec3::new(0.0, 2.0, 4.0), Vec3::ZERO)
            .into_camera();
        let world = Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2);
        let at = |roughness: f32, mips: u32| {
            ReflectorUniforms::new(&entry(node, roughness), world, &camera, &camera, mips, None)
        };

        assert_eq!(at(0.0, 5).camera_pos_lod[3], 0.0);
        assert_eq!(at(0.5, 5).camera_pos_lod[3], 2.0);
        assert_eq!(
            at(1.0, 1).camera_pos_lod[3],
            0.0,
            "a single level has no blur to offer"
        );
        // The local +Y normal follows the mirror's rotation (here onto +Z), and no fog is off.
        let u = at(0.0, 5);
        assert!((Vec3::from_slice(&u.normal[..3]) - Vec3::Z).length() < 1e-6);
        assert_eq!(u.size_fog, [4.0, 2.0, 0.0, 0.0]);
        assert_eq!(u.color_reflectivity, [0.5, 0.6, 0.7, 0.8]);
    }
}
