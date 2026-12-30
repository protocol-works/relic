//! Custom WGSL mesh render pass ([`ShaderPass`]) with cached pipelines, cached mesh buffers,
//! pooled per-draw uniform buffers, and [`SHADER_PRELUDE_WGSL`] for concise fragment-only
//! custom shaders.
//!
//! Uses only [`wgpu::Features::empty()`] and plain uniform buffers (`<= 16 KiB`), so custom WGSL
//! materials run identically across Metal, Vulkan, DX12, and WebGPU.

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4};
use relic_core::{Camera, MeshData};
use wgpu::util::DeviceExt;

use crate::color_hook::ColorHookBinding;
use crate::context::{TargetFormats, color_target, uniform_entry};
use crate::irradiance_volume::{LitFrameBindings, ProbeLightGroup, probe_light_wgsl};
use crate::mesh::{GpuVertex, MeshPipelineKey, VERTEX_ATTRS};
use crate::texture::{GpuTexture2D, GpuTextureDesc, sampled_texture_entry};

mod multiview;
mod world_pos;
use multiview::{DirectShaderMode, RelicSceneStereoUniform, transform_custom_wgsl};
use world_pos::hook_fs_main;

const MODULE_CACHE_SLOTS: usize = 2 * 2 * DirectShaderMode::COUNT;

/// Standard WGSL prelude prepended to fragment-only custom shaders
/// (`ShaderDrawCall { is_fragment_only: true, .. }`).
///
/// Provides:
/// * `struct RelicScene` bound at `@group(0) @binding(0) var<uniform> scene: RelicScene;`
/// * `struct RelicModel` bound at `@group(1) @binding(0) var<uniform> model: RelicModel;`
/// * `@group(1) @binding(1) var tex_sampler: sampler;`
/// * `@group(1) @binding(2..=5) var tex0..tex3: texture_2d<f32>;`
/// * `struct VertIn` (`pos`, `normal`, `uv`) and `struct VertOut` (`clip_pos`, `world_pos`,
///   `world_normal`, `uv`)
/// * Standard `@vertex fn vs_main(v: VertIn) -> VertOut` transforming positions and normals into
///   world and clip space, so user fragment shaders only need to define
///   `@fragment fn fs_main(in: VertOut) -> @location(0) vec4<f32>`.
///
/// [`ShaderPass`] appends [`SHADER_PROBE_LIGHT_WGSL`] and the probe bindings it reads at
/// `@group(2)`.
pub const SHADER_PRELUDE_WGSL: &str = r#"
struct RelicScene {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    fog_color: vec4<f32>,
    fog_params: vec4<f32>,
    time: vec4<f32>,
};

struct RelicModel {
    world: mat4x4<f32>,
    normal_mat: mat4x4<f32>,
    custom: array<vec4<f32>, 16>,
};

@group(0) @binding(0) var<uniform> scene: RelicScene;

@group(1) @binding(0) var<uniform> model: RelicModel;
@group(1) @binding(1) var tex_sampler: sampler;
@group(1) @binding(2) var tex0: texture_2d<f32>;
@group(1) @binding(3) var tex1: texture_2d<f32>;
@group(1) @binding(4) var tex2: texture_2d<f32>;
@group(1) @binding(5) var tex3: texture_2d<f32>;

fn decode_oct_normal(e: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    return normalize(n);
}

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal_oct: vec2<f32>,
    @location(2) uv: vec2<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

@vertex
fn vs_main(v: VertIn) -> VertOut {
    let wp = model.world * vec4<f32>(v.pos, 1.0);
    let local_normal = decode_oct_normal(v.normal_oct);
    let wn = (model.normal_mat * vec4<f32>(local_normal, 0.0)).xyz;
    var out: VertOut;
    out.clip_pos = scene.view_proj * wp;
    out.world_pos = wp.xyz;
    out.world_normal = normalize(select(vec3<f32>(0.0, 1.0, 0.0), wn, dot(wn, wn) > 1e-10));
    out.uv = v.uv;
    return out;
}
"#;

/// Baked-light helpers that follow [`SHADER_PRELUDE_WGSL`] in fragment-only custom shaders. They
/// read the scene's [`relic_core::IrradianceVolume`], which [`crate::Renderer`] binds at
/// `@group(2)`:
///
/// * `relic_fog_color(world_pos)`: the scene's fog colour, multiplied by the probe light at
///   `world_pos` when the fog opted in ([`relic_core::Fog::with_probe_light`]). Use it in place
///   of `scene.fog_color.rgb` for fog that matches the built-in materials.
/// * `relic_probe_light(world_pos, normal)`: baked light on a surface with the unit normal
///   `normal`, in the units of a lightmap texel.
/// * `relic_probe_ambient(world_pos)`: the same light from all directions at once.
///
/// The last two return zero when the scene has no volume.
pub const SHADER_PROBE_LIGHT_WGSL: &str = r#"
fn relic_fog_color(world_pos: vec3<f32>) -> vec3<f32> {
    return scene.fog_color.rgb * probe_tint(world_pos).fog;
}

fn relic_probe_light(world_pos: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    return irradiance_volume_light(world_pos, normal);
}

fn relic_probe_ambient(world_pos: vec3<f32>) -> vec3<f32> {
    return irradiance_volume_ambient(world_pos);
}
"#;

/// Bind group index of the pass's [`ProbeLightGroup`].
const PROBE_GROUP: u32 = 2;

/// Per-frame scene uniform block bound at `@group(0) @binding(0)` in [`ShaderPass`]
/// (256 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct RelicScene {
    /// World → clip-space matrix (`proj * view`).
    pub view_proj: [[f32; 4]; 4],
    /// World → view-space matrix.
    pub view: [[f32; 4]; 4],
    /// View → clip-space projection matrix.
    pub proj: [[f32; 4]; 4],
    /// Camera eye position in world space (`w = 1.0`).
    pub camera_pos: [f32; 4],
    /// **Linear** RGB fog / background color (`w = 1.0`).
    pub fog_color: [f32; 4],
    /// `[fog_near, fog_range, 0.0, 0.0]` (`fog_range == 0.0` when fog is disabled).
    pub fog_params: [f32; 4],
    /// `[time_secs, aspect, 0.0, 0.0]`.
    pub time: [f32; 4],
}

impl RelicScene {
    /// Builds [`RelicScene`] with an explicit viewport `aspect` ratio (`width / height`).
    pub fn new(
        camera: &Camera,
        fog_color: [f32; 3],
        fog_near: f32,
        fog_far: f32,
        time_secs: f32,
        aspect: f32,
    ) -> Self {
        let view = camera.view_matrix();
        let proj = camera.proj_matrix();
        let view_proj = proj * view;
        let fog_range = (fog_far - fog_near).max(0.0);
        Self {
            view_proj: view_proj.to_cols_array_2d(),
            view: view.to_cols_array_2d(),
            proj: proj.to_cols_array_2d(),
            camera_pos: [camera.eye.x, camera.eye.y, camera.eye.z, 1.0],
            fog_color: [fog_color[0], fog_color[1], fog_color[2], 1.0],
            fog_params: [fog_near, fog_range, 0.0, 0.0],
            time: [time_secs, aspect.max(1e-4), 0.0, 0.0],
        }
    }

    /// Builds [`RelicScene`] extracting `aspect` directly from `camera.projection`.
    pub fn from_camera(
        camera: &Camera,
        fog_color: [f32; 3],
        fog_near: f32,
        fog_far: f32,
        time_secs: f32,
    ) -> Self {
        let aspect = camera.projection.aspect();
        Self::new(camera, fog_color, fog_near, fog_far, time_secs, aspect)
    }
}

/// Per-draw model uniform block bound at `@group(1) @binding(0)` in [`ShaderPass`]
/// (384 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct RelicModel {
    /// Local → world transform matrix.
    pub world: [[f32; 4]; 4],
    /// Inverse-transpose normal matrix transforming local normals into world space.
    pub normal_mat: [[f32; 4]; 4],
    /// User-controlled uniform array (`model.custom[0..16]`).
    pub custom: [[f32; 4]; 16],
}

impl RelicModel {
    /// Builds [`RelicModel`] from `world` and `custom`, automatically computing the safe
    /// inverse-transpose normal matrix for non-uniformly scaled transforms.
    pub fn new(world: Mat4, custom: [[f32; 4]; 16]) -> Self {
        let m3 = Mat3::from_mat4(world);
        let normal_mat = if m3.determinant().abs() > 1e-8 {
            Mat4::from_mat3(m3.inverse().transpose())
        } else {
            world
        };
        Self {
            world: world.to_cols_array_2d(),
            normal_mat: normal_mat.to_cols_array_2d(),
            custom,
        }
    }
}

/// One custom-WGSL mesh draw call prepared by [`ShaderPass::prepare`].
#[derive(Clone, Debug)]
pub struct ShaderDrawCall<'a> {
    /// Stable cache key identifying `mesh` so [`ShaderPass`] reuses uploaded GPU vertex/index
    /// buffers across frames without re-uploading static geometry.
    pub mesh_id: u64,
    /// CPU triangle mesh geometry (uploaded only on cache miss for `mesh_id`).
    pub mesh: &'a MeshData,
    /// Custom WGSL source (`@fragment fn fs_main(in: VertOut) -> @location(0) vec4<f32>` when
    /// `is_fragment_only == true`, or full `@vertex fn vs_main` + `@fragment fn fs_main` when
    /// `is_fragment_only == false`).
    pub wgsl: &'a str,
    /// Whether to prepend [`SHADER_PRELUDE_WGSL`] before compiling `wgsl`.
    pub is_fragment_only: bool,
    /// Blend mode, depth-write, and backface-culling permutation.
    pub key: MeshPipelineKey,
    /// Local → world transform matrix.
    pub world: Mat4,
    /// User uniform slots (`model.custom[0..16]`).
    pub custom: [[f32; 4]; 16],
    /// Optional custom sampler for `@group(1) @binding(1)` (defaults to linear repeat).
    pub sampler: Option<&'a wgpu::Sampler>,
    /// Optional 2D texture views for `tex0..tex3` (`@group(1) @binding(2..=5)`), falling back
    /// to a built-in `1 × 1` white texture for any `None` slot.
    pub textures: [Option<&'a wgpu::TextureView>; 4],
}

impl<'a> ShaderDrawCall<'a> {
    /// Creates a fragment-only custom-WGSL draw call (`is_fragment_only = true`,
    /// [`MeshPipelineKey::OPAQUE`], identity transform, zeroed `custom` uniforms).
    pub fn fragment(mesh_id: u64, mesh: &'a MeshData, fragment_wgsl: &'a str) -> Self {
        Self {
            mesh_id,
            mesh,
            wgsl: fragment_wgsl,
            is_fragment_only: true,
            key: MeshPipelineKey::OPAQUE,
            world: Mat4::IDENTITY,
            custom: [[0.0; 4]; 16],
            sampler: None,
            textures: [None; 4],
        }
    }

    /// Creates a full vertex + fragment custom-WGSL draw call (`is_fragment_only = false`).
    pub fn full(mesh_id: u64, mesh: &'a MeshData, full_wgsl: &'a str) -> Self {
        Self {
            is_fragment_only: false,
            ..Self::fragment(mesh_id, mesh, full_wgsl)
        }
    }

    /// Sets the local → world matrix.
    #[inline]
    #[must_use]
    pub fn with_world(mut self, world: Mat4) -> Self {
        self.world = world;
        self
    }

    /// Sets the blend, depth-write, and double-sided pipeline permutation key.
    #[inline]
    #[must_use]
    pub fn with_key(mut self, key: MeshPipelineKey) -> Self {
        self.key = key;
        self
    }

    /// Enables or disables backface culling for this custom-WGSL draw (`double_sided = true` sets
    /// `cull_mode = None`, allowing both sides of cards, holograms, and foliage to render in a
    /// single draw call).
    #[inline]
    #[must_use]
    pub fn with_double_sided(mut self, double_sided: bool) -> Self {
        self.key.double_sided = double_sided;
        self
    }

    /// Replaces all 16 `vec4<f32>` custom uniform slots.
    #[inline]
    #[must_use]
    pub fn with_custom(mut self, custom: [[f32; 4]; 16]) -> Self {
        self.custom = custom;
        self
    }

    /// Sets a single `model.custom[slot]` `vec4<f32>` (`slot < 16`; out-of-range indices are ignored).
    #[inline]
    #[must_use]
    pub fn with_param(mut self, slot: usize, value: [f32; 4]) -> Self {
        if let Some(dst) = self.custom.get_mut(slot) {
            *dst = value;
        }
        self
    }

    /// Overrides the `@group(1) @binding(1)` texture sampler.
    #[inline]
    #[must_use]
    pub fn with_sampler(mut self, sampler: &'a wgpu::Sampler) -> Self {
        self.sampler = Some(sampler);
        self
    }

    /// Binds a 2D texture view to `tex0..tex3` (`slot` in `0..4`; out-of-range indices are ignored).
    #[inline]
    #[must_use]
    pub fn with_texture(mut self, slot: usize, view: &'a wgpu::TextureView) -> Self {
        if let Some(dst) = self.textures.get_mut(slot) {
            *dst = Some(view);
        }
        self
    }

    /// Replaces all four optional `tex0..tex3` views.
    #[inline]
    #[must_use]
    pub fn with_textures(mut self, textures: [Option<&'a wgpu::TextureView>; 4]) -> Self {
        self.textures = textures;
        self
    }
}

#[derive(Debug)]
struct CachedShaderModule {
    id: u64,
    module: wgpu::ShaderModule,
    last_used_frame: u64,
}

#[derive(Debug)]
struct CachedShaderPipeline {
    pipeline: wgpu::RenderPipeline,
    last_used_frame: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PipelineCacheKey {
    module_id: u64,
    pipeline_key: MeshPipelineKey,
    formats: TargetFormats,
    multiview_mask: Option<NonZeroU32>,
}

#[derive(Debug)]
struct CachedMeshBuffers {
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    index_count: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ShaderTexBindKey {
    sampler: wgpu::Sampler,
    textures: [wgpu::TextureView; 4],
}

#[derive(Debug)]
struct PooledModelSlot {
    buffer: wgpu::Buffer,
    default_bind_group: wgpu::BindGroup,
    cached_custom_bg: Option<(ShaderTexBindKey, wgpu::BindGroup)>,
}

#[derive(Clone, Copy, Debug)]
enum PreparedBindGroup {
    PooledDefault(usize),
    PooledCustom(usize),
}

#[derive(Clone, Copy, Debug)]
struct PreparedDraw {
    pipeline_key: PipelineCacheKey,
    mesh_id: u64,
    bind_group: PreparedBindGroup,
}

/// Renders meshes with caller-supplied custom WGSL shaders, caching compiled pipelines per
/// `(wgsl, is_fragment_only, MeshPipelineKey)` and static mesh buffers per `mesh_id`, while
/// pooling per-draw [`RelicModel`] uniform buffers and custom texture bind groups so steady-state
/// frames perform zero `String` or `wgpu::BindGroup` allocations.
///
/// The pass of a [`crate::Renderer`] with a colour hook ([`crate::Renderer::set_color_hook`])
/// recolours what `fs_main` returns at `@location(0)`. A shader does nothing for it, but must not
/// declare names that start with `color_hook`, `ColorHook` or `_relic`.
#[derive(Debug)]
pub struct ShaderPass {
    hook: Option<ColorHookBinding>,
    pipeline_cache: Option<wgpu::PipelineCache>,
    formats: TargetFormats,
    multiview_mask: Option<NonZeroU32>,
    scene_buffer: wgpu::Buffer,
    #[cfg(feature = "audio-reactive")]
    audio_spectrum: crate::audio_spectrum::GpuAudioSpectrum,
    scene_bg: wgpu::BindGroup,
    probe_light: ProbeLightGroup,
    model_bgl: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    fallback_white: GpuTexture2D,
    fallback_uploaded: bool,
    next_module_id: u64,
    frame: u64,
    modules: [HashMap<String, CachedShaderModule>; MODULE_CACHE_SLOTS],
    pipelines: HashMap<PipelineCacheKey, CachedShaderPipeline>,
    meshes: HashMap<u64, CachedMeshBuffers>,
    model_pool: Vec<PooledModelSlot>,
    prepared: Vec<PreparedDraw>,
}

/// The `@group(0)` layout and bind group that every custom shader sees.
fn create_scene_group(
    device: &wgpu::Device,
    scene_buffer: &wgpu::Buffer,
    #[cfg(feature = "audio-reactive")] audio_spectrum: &crate::audio_spectrum::GpuAudioSpectrum,
    hook: Option<&ColorHookBinding>,
) -> (wgpu::BindGroupLayout, wgpu::BindGroup) {
    let with_layout_entry = |entries: &[_]| ColorHookBinding::with_layout_entry(hook, entries);
    #[cfg(not(feature = "audio-reactive"))]
    let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("relic-shader-pass-scene-bgl"),
        entries: &with_layout_entry(&[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)]),
    });
    #[cfg(feature = "audio-reactive")]
    let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("relic-shader-pass-scene-bgl"),
        entries: &with_layout_entry(&[
            uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
            uniform_entry(1, wgpu::ShaderStages::VERTEX_FRAGMENT),
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ]),
    });
    #[cfg(not(feature = "audio-reactive"))]
    let scene_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("relic-shader-pass-scene-bg"),
        layout: &scene_bgl,
        entries: &ColorHookBinding::with_entry(
            hook,
            &[wgpu::BindGroupEntry {
                binding: 0,
                resource: scene_buffer.as_entire_binding(),
            }],
        ),
    });
    #[cfg(feature = "audio-reactive")]
    let scene_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("relic-shader-pass-scene-bg"),
        layout: &scene_bgl,
        entries: &ColorHookBinding::with_entry(
            hook,
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: scene_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: audio_spectrum.uniform_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(audio_spectrum.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(audio_spectrum.sampler()),
                },
            ],
        ),
    });
    (scene_bgl, scene_bg)
}

fn create_pipeline_layout(
    device: &wgpu::Device,
    scene_bgl: &wgpu::BindGroupLayout,
    model_bgl: &wgpu::BindGroupLayout,
    probe_light: &ProbeLightGroup,
) -> wgpu::PipelineLayout {
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-shader-pass-pl"),
        bind_group_layouts: &[Some(scene_bgl), Some(model_bgl), Some(probe_light.layout())],
        immediate_size: 0,
    })
}

impl ShaderPass {
    /// Creates a custom-WGSL shader pass targeting `formats`.
    pub fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        Self::new_with_multiview(device, formats, None)
    }

    /// Creates a custom-WGSL shader pass targeting `formats` with an optional `VK_KHR_multiview`
    /// view mask (for example `NonZeroU32::new(0b11)` for single-pass stereoscopic rendering).
    pub fn new_with_multiview(
        device: &wgpu::Device,
        formats: TargetFormats,
        multiview_mask: Option<NonZeroU32>,
    ) -> Self {
        Self::with_hook(device, formats, multiview_mask, None)
    }

    pub(crate) fn with_hook(
        device: &wgpu::Device,
        formats: TargetFormats,
        multiview_mask: Option<NonZeroU32>,
        hook: Option<&ColorHookBinding>,
    ) -> Self {
        let scene_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-shader-pass-scene-ub"),
            contents: bytemuck::bytes_of(&RelicSceneStereoUniform::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        #[cfg(feature = "audio-reactive")]
        let audio_spectrum = crate::audio_spectrum::GpuAudioSpectrum::new(device);
        let (scene_bgl, scene_bg) = create_scene_group(
            device,
            &scene_buffer,
            #[cfg(feature = "audio-reactive")]
            &audio_spectrum,
            hook,
        );

        let model_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-shader-pass-model-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                sampled_texture_entry(2),
                sampled_texture_entry(3),
                sampled_texture_entry(4),
                sampled_texture_entry(5),
            ],
        });
        let probe_light = ProbeLightGroup::new(device, wgpu::ShaderStages::VERTEX_FRAGMENT);
        let pipeline_layout = create_pipeline_layout(device, &scene_bgl, &model_bgl, &probe_light);
        let fallback_white = GpuTexture2D::allocate_uninitialized(
            device,
            GpuTextureDesc::srgb(1, 1).with_label("relic-shader-pass-white"),
        );

        Self {
            hook: hook.cloned(),
            pipeline_cache: None,
            formats,
            multiview_mask,
            scene_buffer,
            #[cfg(feature = "audio-reactive")]
            audio_spectrum,
            scene_bg,
            probe_light,
            model_bgl,
            pipeline_layout,
            fallback_white,
            fallback_uploaded: false,
            next_module_id: 1,
            frame: 0,
            modules: std::array::from_fn(|_| HashMap::new()),
            pipelines: HashMap::new(),
            meshes: HashMap::new(),
            model_pool: Vec::new(),
            prepared: Vec::new(),
        }
    }

    /// Attaches an optional driver [`wgpu::PipelineCache`] forwarded to every custom-WGSL render
    /// pipeline compiled by this pass.
    #[inline]
    #[must_use]
    pub fn with_pipeline_cache(mut self, cache: Option<&wgpu::PipelineCache>) -> Self {
        self.pipeline_cache = cache.cloned();
        self
    }

    /// Updates or clears (`None`) the driver [`wgpu::PipelineCache`] used for future custom-WGSL
    /// pipeline compilations on this pass.
    #[inline]
    pub fn set_pipeline_cache(&mut self, cache: Option<&wgpu::PipelineCache>) {
        self.pipeline_cache = cache.cloned();
    }

    /// Optional driver [`wgpu::PipelineCache`] attached to this pass.
    #[inline]
    pub fn pipeline_cache(&self) -> Option<&wgpu::PipelineCache> {
        self.pipeline_cache.as_ref()
    }

    /// Takes over another colour hook in place: uploaded meshes stay, every shader is compiled
    /// again on its next use.
    pub(crate) fn set_color_hook(
        &mut self,
        device: &wgpu::Device,
        hook: Option<&ColorHookBinding>,
    ) {
        let (scene_bgl, scene_bg) = create_scene_group(
            device,
            &self.scene_buffer,
            #[cfg(feature = "audio-reactive")]
            &self.audio_spectrum,
            hook,
        );
        self.pipeline_layout =
            create_pipeline_layout(device, &scene_bgl, &self.model_bgl, &self.probe_light);
        self.scene_bg = scene_bg;
        self.modules = std::array::from_fn(|_| HashMap::new());
        self.pipelines.clear();
        self.hook = hook.cloned();
    }

    /// Target attachment formats this pass compiles pipelines for.
    #[inline]
    pub fn formats(&self) -> TargetFormats {
        self.formats
    }

    /// Active `VK_KHR_multiview` view mask this pass compiles pipelines for (`None` for standard
    /// single-view rendering).
    #[inline]
    pub fn multiview_mask(&self) -> Option<NonZeroU32> {
        self.multiview_mask
    }

    /// Switches active target attachment `formats` and `multiview_mask` in place while retaining
    /// cached GPU mesh buffers, pooled bind groups, and previously compiled pipelines.
    #[inline]
    pub fn ensure_formats_with_multiview(
        &mut self,
        formats: TargetFormats,
        multiview_mask: Option<NonZeroU32>,
    ) {
        self.formats = formats;
        self.multiview_mask = multiview_mask;
    }

    /// Number of compiled [`wgpu::RenderPipeline`]s currently cached.
    #[inline]
    pub fn cached_pipeline_count(&self) -> usize {
        self.pipelines.len()
    }

    /// Returns `true` if a compiled pipeline is already cached for
    /// `(wgsl, is_fragment_only, key, direct_enabled)` under the active [`Self::formats`] and
    /// [`Self::multiview_mask`], stamping `last_used_frame = frame` on both the cached shader
    /// module and render pipeline so [`Self::evict_stale`] retains pre-warmed pipelines across
    /// multi-scene streaming keepalives.
    pub(crate) fn touch_warm_pipeline(
        &mut self,
        wgsl: &str,
        is_fragment_only: bool,
        key: MeshPipelineKey,
        direct_enabled: bool,
        frame: u64,
    ) -> bool {
        let is_multiview = self.multiview_mask.is_some();
        let direct_mode = DirectShaderMode::for_draw(direct_enabled, key.blend);
        let slot = direct_mode.module_cache_slot(is_fragment_only, is_multiview);
        let Some(module) = self.modules[slot].get_mut(wgsl) else {
            return false;
        };
        let cache_key = PipelineCacheKey {
            module_id: module.id,
            pipeline_key: key,
            formats: self.formats,
            multiview_mask: self.multiview_mask,
        };
        let Some(pipeline) = self.pipelines.get_mut(&cache_key) else {
            return false;
        };
        module.last_used_frame = frame;
        pipeline.last_used_frame = frame;
        true
    }

    /// Returns `true` if GPU vertex and index buffers are already uploaded for `mesh_id`.
    #[inline]
    pub(crate) fn has_mesh(&self, mesh_id: u64) -> bool {
        self.meshes.contains_key(&mesh_id)
    }

    /// Clears the per-view prepared draw list without uploading scene uniforms when a view draws
    /// zero custom-shader meshes.
    #[inline]
    pub(crate) fn clear_prepared(&mut self) {
        self.prepared.clear();
    }

    /// Pre-compiles and caches the shader module and pipeline for
    /// `(wgsl, is_fragment_only, key, direct_enabled)` under the active [`Self::formats`] and
    /// [`Self::multiview_mask`].
    pub(crate) fn warm_pipeline(
        &mut self,
        device: &wgpu::Device,
        wgsl: &str,
        is_fragment_only: bool,
        key: MeshPipelineKey,
        direct_enabled: bool,
        frame: u64,
    ) {
        let direct_mode = DirectShaderMode::for_draw(direct_enabled, key.blend);
        let _ = self.ensure_pipeline(device, wgsl, is_fragment_only, key, direct_mode, frame);
    }

    /// Number of uploaded GPU mesh buffer pairs currently cached.
    #[inline]
    pub fn cached_mesh_count(&self) -> usize {
        self.meshes.len()
    }

    /// Number of pooled per-draw [`RelicModel`] uniform buffers currently allocated.
    #[inline]
    pub fn pool_capacity(&self) -> usize {
        self.model_pool.len()
    }

    /// Number of draw calls prepared for the current frame by the last [`Self::prepare`].
    #[inline]
    pub fn prepared_count(&self) -> usize {
        self.prepared.len()
    }

    /// Uploads or replaces the cached GPU vertex and index buffers for `mesh_id`.
    pub fn upload_mesh(&mut self, device: &wgpu::Device, mesh_id: u64, mesh: &MeshData) {
        let gpu_verts: Vec<GpuVertex> = if mesh.vertices.is_empty() {
            vec![GpuVertex::zeroed()]
        } else {
            mesh.vertices
                .iter()
                .map(GpuVertex::from_mesh_vertex)
                .collect()
        };
        let indices: &[u16] = if mesh.indices.is_empty() {
            &[0, 0, 0]
        } else {
            &mesh.indices
        };
        let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-shader-pass-vb"),
            contents: bytemuck::cast_slice(&gpu_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-shader-pass-ib"),
            contents: bytemuck::cast_slice(indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        self.meshes.insert(
            mesh_id,
            CachedMeshBuffers {
                vertex_buf,
                index_buf,
                index_count: mesh.indices.len() as u32,
            },
        );
    }

    /// Evicts a cached GPU mesh by `mesh_id`, returning `true` if it was present. Its GPU memory is
    /// freed at once, so no encoder that draws it may still be waiting to be submitted.
    pub fn remove_mesh(&mut self, mesh_id: u64) -> bool {
        let Some(mesh) = self.meshes.remove(&mesh_id) else {
            return false;
        };
        mesh.vertex_buf.destroy();
        mesh.index_buf.destroy();
        true
    }

    /// The vertex and index buffers of every cached mesh.
    #[cfg(test)]
    pub(crate) fn mesh_buffers(&self) -> impl Iterator<Item = &wgpu::Buffer> {
        self.meshes
            .values()
            .flat_map(|mesh| [&mesh.vertex_buf, &mesh.index_buf])
    }

    /// Number of compiled [`wgpu::ShaderModule`]s currently cached.
    #[inline]
    pub fn cached_module_count(&self) -> usize {
        self.modules.iter().map(HashMap::len).sum()
    }

    /// Evicts cached shader modules, pipelines, and stale pooled custom texture bind groups not
    /// used within the last `max_idle_frames` frames.
    pub fn evict_stale(&mut self, frame: u64, max_idle_frames: u64) {
        self.pipelines
            .retain(|_, p| p.last_used_frame.saturating_add(max_idle_frames) >= frame);
        for bucket in &mut self.modules {
            bucket.retain(|_, m| m.last_used_frame.saturating_add(max_idle_frames) >= frame);
        }
        // Clear cached custom bind groups on slots beyond the active draw count so evicted
        // TextureViews are not retained indefinitely.
        for slot in self.model_pool.iter_mut().skip(self.prepared.len()) {
            slot.cached_custom_bg = None;
        }
    }

    /// Clears all cached shader modules, render pipelines, and mesh buffers.
    pub fn clear_caches(&mut self) {
        for bucket in &mut self.modules {
            bucket.clear();
        }
        self.pipelines.clear();
        self.meshes.clear();
        self.prepared.clear();
        for slot in &mut self.model_pool {
            slot.cached_custom_bg = None;
        }
    }

    fn ensure_pool_slot(&mut self, device: &wgpu::Device, slot_index: usize) {
        while self.model_pool.len() <= slot_index {
            let idx = self.model_pool.len();
            let label = format!("relic-shader-pass-model-ub-{idx}");
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&label),
                contents: bytemuck::bytes_of(&RelicModel::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let bg_label = format!("relic-shader-pass-model-bg-{idx}");
            let white = self.fallback_white.view();
            let default_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&bg_label),
                layout: &self.model_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(self.fallback_white.sampler()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(white),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(white),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(white),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(white),
                    },
                ],
            });
            self.model_pool.push(PooledModelSlot {
                buffer,
                default_bind_group,
                cached_custom_bg: None,
            });
        }
    }

    fn ensure_pipeline(
        &mut self,
        device: &wgpu::Device,
        wgsl: &str,
        is_fragment_only: bool,
        key: MeshPipelineKey,
        direct_mode: DirectShaderMode,
        frame: u64,
    ) -> PipelineCacheKey {
        let is_multiview = self.multiview_mask.is_some();
        let slot = direct_mode.module_cache_slot(is_fragment_only, is_multiview);
        let module_id = if let Some(existing) = self.modules[slot].get_mut(wgsl) {
            existing.last_used_frame = frame;
            existing.id
        } else {
            let id = self.next_module_id;
            self.next_module_id = self.next_module_id.wrapping_add(1).max(1);
            let base_wgsl = if is_fragment_only {
                #[cfg(feature = "audio-reactive")]
                let prelude = format!(
                    "{SHADER_PRELUDE_WGSL}\n{}\n{}\n{SHADER_PROBE_LIGHT_WGSL}\n{wgsl}",
                    crate::audio_spectrum::SHADER_AUDIO_WGSL,
                    probe_light_wgsl(PROBE_GROUP)
                );
                #[cfg(not(feature = "audio-reactive"))]
                let prelude = format!(
                    "{SHADER_PRELUDE_WGSL}\n{}\n{SHADER_PROBE_LIGHT_WGSL}\n{wgsl}",
                    probe_light_wgsl(PROBE_GROUP)
                );
                prelude
            } else {
                wgsl.to_owned()
            };
            let hook = self.hook.as_ref().map(|hook| hook.shader(0));
            let shader = crate::shader_module::create(
                device,
                "relic-custom-wgsl-shader",
                &base_wgsl,
                hook,
                Some(&|src| match hook {
                    Some(_) => {
                        let hooked = hook_fs_main(src, is_multiview);
                        transform_custom_wgsl(&hooked, is_multiview, direct_mode)
                    }
                    None => transform_custom_wgsl(src, is_multiview, direct_mode),
                }),
            );
            self.modules[slot].insert(
                wgsl.to_owned(),
                CachedShaderModule {
                    id,
                    module: shader,
                    last_used_frame: frame,
                },
            );
            id
        };

        let cache_key = PipelineCacheKey {
            module_id,
            pipeline_key: key,
            formats: self.formats,
            multiview_mask: self.multiview_mask,
        };
        if let Some(existing) = self.pipelines.get_mut(&cache_key) {
            existing.last_used_frame = frame;
            return cache_key;
        }

        let Some(shader) = self.modules[slot].get(wgsl).map(|m| &m.module) else {
            return cache_key;
        };
        let compare = wgpu::CompareFunction::LessEqual;
        let cull_mode = if key.double_sided {
            None
        } else {
            Some(wgpu::Face::Back)
        };
        let buffers = [Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &VERTEX_ATTRS,
        })];
        let pipeline = self.formats.create_pipeline(
            device,
            &wgpu::RenderPipelineDescriptor {
                label: Some("relic-custom-wgsl-pipeline"),
                layout: Some(&self.pipeline_layout),
                vertex: wgpu::VertexState {
                    module: shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &buffers,
                },
                fragment: Some(wgpu::FragmentState {
                    module: shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &color_target(self.formats.color, key.blend.to_blend_state()),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode,
                    ..Default::default()
                },
                depth_stencil: self.formats.depth_state(key.depth_write, compare),
                multisample: self.formats.multisample(),
                multiview_mask: self.multiview_mask,
                cache: self.pipeline_cache.as_ref(),
            },
        );
        self.pipelines.insert(
            cache_key,
            CachedShaderPipeline {
                pipeline,
                last_used_frame: frame,
            },
        );
        cache_key
    }

    /// Uploads the scene's optional [`relic_core::AudioSpectrum`] into the pass's `64 × 1`
    /// spectrum texture and uniform buffer when dirty.
    #[cfg(feature = "audio-reactive")]
    pub fn update_audio_spectrum(
        &mut self,
        queue: &wgpu::Queue,
        spectrum: Option<&relic_core::AudioSpectrum>,
    ) {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.update_audio_spectrum_with(&mut uploader, spectrum);
    }

    #[cfg(feature = "audio-reactive")]
    pub(crate) fn update_audio_spectrum_with(
        &mut self,
        uploader: &mut crate::upload::BufferUploader<'_>,
        spectrum: Option<&relic_core::AudioSpectrum>,
    ) {
        self.audio_spectrum.upload_if_dirty(uploader, spectrum);
    }

    /// [`Self::prepare_stamped`], then points the pass at the probe volume of `lit` for this
    /// frame (uploading both `left_scene` and optional `right_scene` for `VK_KHR_multiview` eye 1,
    /// plus optional direct LDR `direct_exposure` applied with AgX on opaque/alpha draws and soft
    /// highlight rolloff on additive draws).
    pub(crate) fn prepare_stereo_lit_with(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        left_scene: &RelicScene,
        right_scene: Option<&RelicScene>,
        direct_exposure: Option<f32>,
        calls: &[ShaderDrawCall<'_>],
        frame: u64,
        lit: &LitFrameBindings,
    ) {
        self.prepare_stereo_stamped_with(
            device,
            uploader,
            left_scene,
            right_scene,
            direct_exposure,
            calls,
            frame,
        );
        self.probe_light
            .set_with(device, uploader, lit.irradiance.as_ref(), lit.tints_fog());
    }

    /// Compiles any uncached custom WGSL pipelines, caches any uncached mesh vertex/index buffers,
    /// and uploads `scene` plus distinct per-draw [`RelicModel`] uniform buffers for `calls`.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &RelicScene,
        calls: &[ShaderDrawCall<'_>],
    ) {
        self.frame = self.frame.wrapping_add(1);
        let frame = self.frame;
        self.prepare_stamped(device, queue, scene, calls, frame);
    }

    /// Like [`Self::prepare`], using caller-supplied `frame` for LRU cache stamping with
    /// [`Self::evict_stale`].
    pub fn prepare_stamped(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &RelicScene,
        calls: &[ShaderDrawCall<'_>],
        frame: u64,
    ) {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.prepare_stamped_with(device, &mut uploader, scene, calls, frame);
    }

    pub(crate) fn prepare_stamped_with(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        scene: &RelicScene,
        calls: &[ShaderDrawCall<'_>],
        frame: u64,
    ) {
        self.prepare_stereo_stamped_with(device, uploader, scene, None, None, calls, frame);
    }

    fn prepare_stereo_stamped_with(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        left_scene: &RelicScene,
        right_scene: Option<&RelicScene>,
        direct_exposure: Option<f32>,
        calls: &[ShaderDrawCall<'_>],
        frame: u64,
    ) {
        self.frame = frame;
        if !self.fallback_uploaded {
            self.fallback_white
                .update_rgba8(uploader.queue(), &[255, 255, 255, 255]);
            self.fallback_uploaded = true;
        }
        let stereo_uniform = RelicSceneStereoUniform::new(left_scene, right_scene, direct_exposure);
        uploader.write_buffer(&self.scene_buffer, 0, bytemuck::bytes_of(&stereo_uniform));
        self.prepared.clear();
        let direct_enabled = direct_exposure.is_some();

        for (slot_idx, call) in calls.iter().enumerate() {
            if !self.meshes.contains_key(&call.mesh_id) {
                self.upload_mesh(device, call.mesh_id, call.mesh);
            }
            let direct_mode = DirectShaderMode::for_draw(direct_enabled, call.key.blend);
            let cache_key = self.ensure_pipeline(
                device,
                call.wgsl,
                call.is_fragment_only,
                call.key,
                direct_mode,
                frame,
            );
            self.ensure_pool_slot(device, slot_idx);

            let model = RelicModel::new(call.world, call.custom);
            uploader.write_buffer(
                &self.model_pool[slot_idx].buffer,
                0,
                bytemuck::bytes_of(&model),
            );

            let all_default = call.sampler.is_none() && call.textures.iter().all(Option::is_none);
            let bind_group = if all_default {
                PreparedBindGroup::PooledDefault(slot_idx)
            } else {
                let sampler = call
                    .sampler
                    .unwrap_or_else(|| self.fallback_white.sampler());
                let white = self.fallback_white.view();
                let t0 = call.textures[0].unwrap_or(white);
                let t1 = call.textures[1].unwrap_or(white);
                let t2 = call.textures[2].unwrap_or(white);
                let t3 = call.textures[3].unwrap_or(white);
                let slot = &mut self.model_pool[slot_idx];
                let cache_hit = slot.cached_custom_bg.as_ref().is_some_and(|(k, _)| {
                    k.sampler == *sampler
                        && k.textures[0] == *t0
                        && k.textures[1] == *t1
                        && k.textures[2] == *t2
                        && k.textures[3] == *t3
                });
                if !cache_hit {
                    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("relic-shader-pass-custom-model-bg"),
                        layout: &self.model_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: slot.buffer.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::Sampler(sampler),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(t0),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::TextureView(t1),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: wgpu::BindingResource::TextureView(t2),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: wgpu::BindingResource::TextureView(t3),
                            },
                        ],
                    });
                    slot.cached_custom_bg = Some((
                        ShaderTexBindKey {
                            sampler: sampler.clone(),
                            textures: [t0.clone(), t1.clone(), t2.clone(), t3.clone()],
                        },
                        bg,
                    ));
                }
                PreparedBindGroup::PooledCustom(slot_idx)
            };

            self.prepared.push(PreparedDraw {
                pipeline_key: cache_key,
                mesh_id: call.mesh_id,
                bind_group,
            });
        }
    }

    /// Records all prepared custom-shader draws (`0..self.prepared_count()`) into `pass`.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_range(pass, 0..self.prepared.len());
    }

    /// Records a single prepared custom-shader draw at `index` into `pass`.
    pub fn draw_one(&self, pass: &mut wgpu::RenderPass<'_>, index: usize) {
        self.draw_range(pass, index..index.saturating_add(1));
    }

    /// Records a slice of prepared custom-shader draws (`range`) into `pass`.
    pub fn draw_range(&self, pass: &mut wgpu::RenderPass<'_>, range: Range<usize>) {
        let start = range.start.min(self.prepared.len());
        let end = range.end.min(self.prepared.len());
        if start >= end {
            return;
        }
        pass.set_bind_group(0, &self.scene_bg, &[]);
        self.probe_light.bind_for_draw(pass, PROBE_GROUP, false);
        for item in &self.prepared[start..end] {
            let Some(cached_pipe) = self.pipelines.get(&item.pipeline_key) else {
                continue;
            };
            let Some(mesh) = self.meshes.get(&item.mesh_id) else {
                continue;
            };
            if mesh.index_count == 0 {
                continue;
            }
            let model_bg = match item.bind_group {
                PreparedBindGroup::PooledDefault(slot) => &self.model_pool[slot].default_bind_group,
                PreparedBindGroup::PooledCustom(slot) => {
                    let Some((_, bg)) = &self.model_pool[slot].cached_custom_bg else {
                        continue;
                    };
                    bg
                }
            };
            pass.set_pipeline(&cached_pipe.pipeline);
            pass.set_bind_group(1, model_bg, &[]);
            pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
            pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint16);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use relic_core::PerspectiveCamera;

    use super::*;

    #[test]
    fn relic_scene_and_relic_model_are_16_byte_aligned_and_compute_normal_matrix() {
        assert_eq!(std::mem::size_of::<RelicScene>(), 256);
        assert_eq!(std::mem::size_of::<RelicScene>() % 16, 0);
        assert_eq!(std::mem::size_of::<RelicModel>(), 384);
        assert_eq!(std::mem::size_of::<RelicModel>() % 16, 0);

        let cam = PerspectiveCamera::new(0.8, 16.0 / 9.0, 0.1, 100.0)
            .look_at(Vec3::new(0.0, 2.0, 5.0), Vec3::ZERO);
        let scene = RelicScene::from_camera(&cam, [0.1, 0.2, 0.3], 5.0, 25.0, 1.5);
        assert!((scene.time[0] - 1.5).abs() < 1e-6);
        assert!((scene.time[1] - 16.0 / 9.0).abs() < 1e-5);
        assert!((scene.fog_params[0] - 5.0).abs() < 1e-6);
        assert!((scene.fog_params[1] - 20.0).abs() < 1e-6);

        // Non-uniform scale (2, 4, 1) -> inverse-transpose normal matrix diagonal is (0.5, 0.25, 1.0).
        let world = Mat4::from_scale(Vec3::new(2.0, 4.0, 1.0));
        let model = RelicModel::new(world, [[0.0; 4]; 16]);
        assert!((model.normal_mat[0][0] - 0.5).abs() < 1e-6);
        assert!((model.normal_mat[1][1] - 0.25).abs() < 1e-6);
        assert!((model.normal_mat[2][2] - 1.0).abs() < 1e-6);

        // Degenerate zero-scale matrix must not produce NaN.
        let zero_model = RelicModel::new(Mat4::from_scale(Vec3::ZERO), [[0.0; 4]; 16]);
        for col in zero_model.normal_mat {
            for v in col {
                assert!(v.is_finite());
            }
        }
    }

    #[test]
    fn shader_pass_renders_multiple_custom_wgsl_draws_with_pooled_uniforms_and_textures() {
        use std::f32::consts::FRAC_PI_2;

        use glam::Quat;
        use relic_core::{OrthographicCamera, plane_mesh};

        use crate::{GpuContext, OffscreenTarget};

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let (w, h) = (80_u32, 40_u32);
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let mut shader_pass = ShaderPass::new(&gpu.device, formats);

        let cam = OrthographicCamera::new(1.0, w as f32 / h as f32, 0.1, 20.0)
            .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);
        let scene_uniforms = RelicScene::from_camera(&cam, [0.0, 0.0, 0.0], 0.0, 0.0, 0.75);

        let quad = plane_mesh(1.6, 1.6);
        let frag_wgsl = r#"
@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let sample0 = textureSample(tex0, tex_sampler, in.uv);
    let time_boost = clamp(scene.time.x, 0.0, 1.0);
    return vec4<f32>(model.custom[0].rgb * sample0.rgb * time_boost, model.custom[0].a);
}
"#;
        let tint_tex =
            GpuTexture2D::solid_rgba8(&gpu.device, &gpu.queue, [255, 255, 255, 255], true);

        let left_world = Mat4::from_rotation_translation(
            Quat::from_rotation_x(FRAC_PI_2),
            Vec3::new(-1.0, 0.0, 0.0),
        );
        let right_world = Mat4::from_rotation_translation(
            Quat::from_rotation_x(FRAC_PI_2),
            Vec3::new(1.0, 0.0, 0.0),
        );

        let calls = [
            ShaderDrawCall::fragment(42, &quad, frag_wgsl)
                .with_world(left_world)
                .with_param(0, [1.0, 0.0, 0.0, 1.0]),
            ShaderDrawCall::fragment(42, &quad, frag_wgsl)
                .with_world(right_world)
                .with_param(0, [0.0, 0.0, 1.0, 1.0])
                .with_texture(0, tint_tex.view()),
        ];

        shader_pass.prepare(&gpu.device, &gpu.queue, &scene_uniforms, &calls);
        assert_eq!(shader_pass.cached_pipeline_count(), 1);
        assert_eq!(shader_pass.cached_mesh_count(), 1);
        assert_eq!(shader_pass.pool_capacity(), 2);
        assert_eq!(shader_pass.prepared_count(), 2);

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc, wgpu::Color::BLACK);
            shader_pass.draw(&mut pass);
        }
        gpu.queue.submit([enc.finish()]);
        let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");

        let px = |x: u32, y: u32| -> [u8; 4] {
            let idx = ((y * w + x) * 4) as usize;
            [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
        };
        let left_px = px(20, 20);
        let right_px = px(60, 20);
        assert!(
            left_px[0] > 180 && left_px[2] < 15,
            "left custom-shader draw must retain its own pooled red uniform, got {left_px:?}"
        );
        assert!(
            right_px[2] > 180 && right_px[0] < 15,
            "right custom-shader draw must render blue uniform * tex0 * time, got {right_px:?}"
        );

        // LRU eviction clears stale shader modules and pipelines once idle past max_idle_frames.
        shader_pass.prepare_stamped(&gpu.device, &gpu.queue, &scene_uniforms, &calls, 10);
        assert_eq!(shader_pass.cached_module_count(), 1);
        assert_eq!(shader_pass.cached_pipeline_count(), 1);
        shader_pass.evict_stale(20, 15);
        assert_eq!(shader_pass.cached_module_count(), 1);
        assert_eq!(shader_pass.cached_pipeline_count(), 1);
        shader_pass.evict_stale(30, 15);
        assert_eq!(shader_pass.cached_module_count(), 0);
        assert_eq!(shader_pass.cached_pipeline_count(), 0);
    }

    #[test]
    fn shader_pass_respects_double_sided_cull_mode_and_front_facing_builtin() {
        use std::f32::consts::FRAC_PI_2;

        use glam::Quat;
        use relic_core::{
            Mesh, OrthographicCamera, PlaneGeometry, Scene, ShaderMaterial, plane_mesh,
        };

        use crate::{GpuContext, OffscreenTarget, Renderer};

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let (w, h) = (64_u32, 32_u32);
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let mut shader_pass = ShaderPass::new(&gpu.device, formats);

        let cam = OrthographicCamera::new(1.0, w as f32 / h as f32, 0.1, 20.0)
            .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);
        let scene_uniforms = RelicScene::from_camera(&cam, [0.0, 0.0, 0.0], 0.0, 0.0, 0.0);

        let quad = plane_mesh(1.6, 1.6);
        let two_sided_wgsl = r#"
@fragment
fn fs_main(in: VertOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    if is_front {
        return vec4<f32>(0.0, 1.0, 0.0, 1.0);
    }
    return vec4<f32>(1.0, 0.0, 1.0, 1.0);
}
"#;
        // Rotated -90 deg around X so the quad's +Y normal points away from the +Z camera (back-facing).
        let back_left = Mat4::from_rotation_translation(
            Quat::from_rotation_x(-FRAC_PI_2),
            Vec3::new(-1.0, 0.0, 0.0),
        );
        let back_right = Mat4::from_rotation_translation(
            Quat::from_rotation_x(-FRAC_PI_2),
            Vec3::new(1.0, 0.0, 0.0),
        );

        let calls = [
            // Single-sided (default): back-facing quad must be culled.
            ShaderDrawCall::fragment(101, &quad, two_sided_wgsl).with_world(back_left),
            // Double-sided: back-facing quad renders magenta via `@builtin(front_facing)`.
            ShaderDrawCall::fragment(101, &quad, two_sided_wgsl)
                .with_world(back_right)
                .with_double_sided(true),
        ];
        shader_pass.prepare(&gpu.device, &gpu.queue, &scene_uniforms, &calls);
        assert_eq!(shader_pass.cached_pipeline_count(), 2);

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc, wgpu::Color::BLACK);
            shader_pass.draw(&mut pass);
        }
        gpu.queue.submit([enc.finish()]);
        let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        let px = |x: u32, y: u32| -> [u8; 4] {
            let idx = ((y * w + x) * 4) as usize;
            [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
        };
        let culled = px(16, 16);
        let visible_back = px(48, 16);
        assert!(
            culled[0] < 10 && culled[1] < 10 && culled[2] < 10,
            "single-sided ShaderDrawCall must cull back-facing quad, got {culled:?}"
        );
        assert!(
            visible_back[0] > 200 && visible_back[1] < 15 && visible_back[2] > 200,
            "double-sided ShaderDrawCall must render back face magenta, got {visible_back:?}"
        );

        // End-to-end through Scene + ShaderMaterial::with_double_sided(true) + Renderer.
        let mut scene = Scene::new().with_background(0x000000);
        scene.add_mesh(
            Mesh::new(
                PlaneGeometry::new(1.6, 1.6),
                relic_core::StandardMaterial::default(),
            )
            .with_shader(ShaderMaterial::from_fragment(two_sided_wgsl).with_double_sided(true))
            .with_rotation(Quat::from_rotation_x(-FRAC_PI_2)),
        );
        let mut renderer = Renderer::new(&gpu.device, formats);
        renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
        let scene_rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        let center_idx = (((h / 2) * w + (w / 2)) * 4) as usize;
        let center = [
            scene_rgba[center_idx],
            scene_rgba[center_idx + 1],
            scene_rgba[center_idx + 2],
        ];
        assert!(
            center[0] > 200 && center[1] < 15 && center[2] > 200,
            "Renderer must honor ShaderMaterial::with_double_sided(true), got {center:?}"
        );
    }
}
