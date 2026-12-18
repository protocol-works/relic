//! Shared PBR mesh bind-group layouts, fallback textures, dummy IBL/shadow resources, the area
//! light lookup table, and
//! on-demand pipeline caches shared across [`super::InstancedMeshPass`] batches (as well as
//! [`crate::SkinnedMeshPass`] and [`crate::VatMeshPass`] fallback resources).

use std::sync::{Arc, Mutex, OnceLock};

use bytemuck::Zeroable;
use relic_core::Camera;
use wgpu::util::DeviceExt;

use crate::area_light::{LtcLut, brdf_ltc_lut_entry};
use crate::context::{
    TargetFormats, color_target, supports_shader_f16, supports_subgroups, uniform_entry,
};
use crate::ibl::{DummyIbl, IblEnvironment, sampled_cube_entry};
use crate::irradiance_volume::{
    IRRADIANCE_VOLUME_BINDING, LitFrameBindings, irradiance_volume_entry,
};
use crate::light_clusters::{
    LIGHT_CLUSTER_BINDING, MeshShaderCaps, cluster_texture_entry, create_cluster_texture,
};
use crate::shadow::{
    create_depth_texture, create_shadow_comparison_sampler, record_depth_clear_pass,
};
use crate::texture::{
    DefaultTextures, SurfaceDetailBinding, SurfaceDetailParams, SurfaceDetailUniform,
    create_surface_detail_bind_group, create_surface_detail_layout, sampled_texture_entry,
};

use super::depth_wgsl::{
    DEPTH_INSTANCE_ATTRS, DEPTH_PREPASS_WGSL, DEPTH_VERTEX_ATTRS, MeshColorMode, OpaqueColorMode,
};
use super::lean_wgsl::coated::{
    COATED_SURFACE_INSTANCE_ATTRS, build_coated_surface_mesh_wgsl_with,
};
use super::lean_wgsl::{
    LEAN_TEXTURED_INSTANCE_ATTRS, LEAN_UNTEXTURED_INSTANCE_ATTRS, MeshShadingProfile,
    build_lean_textured_mesh_wgsl_with, build_lean_untextured_mesh_wgsl_with,
};
use super::lightmap_uv::{self, LIGHTMAP_UV_STRIDE};
use super::{
    GpuVertex, INSTANCE_ATTRS, InstanceData, LIGHTMAP_UV_ATTRS, MeshPipelineKey, MeshUniforms,
    SPOT_GOBO_BINDING, SPOT_GOBO_SAMPLER_BINDING, SceneBindGroupKey, SceneLighting, VERTEX_ATTRS,
    wgsl,
};

/// Pipeline layout & vertex-buffer binding tier for [`SharedMeshPipelines`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LitPipelineLayoutKind {
    /// `@group(0)` only, `2` vertex buffers (`vertex_buf` + `instance_buf`).
    LeanUntextured,
    /// `@group(0)` + `@group(1)`, `3` vertex buffers (`vertex_buf` + `instance_buf` + `lightmap_uvs`).
    Standard,
    /// `@group(0)` + `@group(1)` + `@group(2)` surface detail, `3` vertex buffers.
    Detail,
}

#[inline]
pub(crate) const fn lit_layout_kind(
    key: MeshPipelineKey,
    profile: MeshShadingProfile,
) -> LitPipelineLayoutKind {
    match profile {
        MeshShadingProfile::LeanUntextured => LitPipelineLayoutKind::LeanUntextured,
        MeshShadingProfile::LeanTextured => LitPipelineLayoutKind::Standard,
        MeshShadingProfile::CoatedSurface | MeshShadingProfile::FullPhysical => {
            if key.surface_detail {
                LitPipelineLayoutKind::Detail
            } else {
                LitPipelineLayoutKind::Standard
            }
        }
    }
}

#[derive(Debug)]
pub(crate) struct SharedMeshResources {
    pub(crate) device: wgpu::Device,
    pub(crate) scene_bgl: wgpu::BindGroupLayout,
    pub(crate) defaults: DefaultTextures,
    dummy_ibl: OnceLock<DummyIbl>,
    ltc_lut: LtcLut,
    gobo_nearest_sampler: wgpu::Sampler,
    _dummy_shadow_texture: wgpu::Texture,
    dummy_shadow_view: wgpu::TextureView,
    dummy_shadow_sampler: wgpu::Sampler,
    dummy_shadow_init_cmd: Mutex<Option<wgpu::CommandBuffer>>,
    _dummy_clusters_texture: wgpu::Texture,
    dummy_clusters_view: wgpu::TextureView,
    no_lightmap_uvs: wgpu::Buffer,
    /// `@group(0)`-only pipeline layout used by [`MeshShadingProfile::LeanUntextured`].
    lean_untextured_layout: wgpu::PipelineLayout,
    layout: wgpu::PipelineLayout,
    /// `@group(2)` layout of a material's surface detail, read only by the surface-detail
    /// shader variants.
    pub(crate) detail_bgl: wgpu::BindGroupLayout,
    /// [`Self::layout`] plus [`Self::detail_bgl`].
    detail_layout: wgpu::PipelineLayout,
    /// Surface-detail bind group with both layers off, for a surface-detail draw given none.
    no_detail_bg: wgpu::BindGroup,
    /// `@group(0)` layout of the vertex-only camera depth pre-pass (`view_proj` uniform).
    depth_bgl: wgpu::BindGroupLayout,
    depth_layout: wgpu::PipelineLayout,
    depth_shader: OnceLock<wgpu::ShaderModule>,
    /// The full physical lit shader variants, indexed by [`shader_index`]: cutouts that discard
    /// or write coverage, and pure-solid opaque shaders with zero `discard`, each without and
    /// with detail.
    shaders: [OnceLock<wgpu::ShaderModule>; 6],
    /// Coated & micro-surface PBR shader variants (`MeshShadingProfile::CoatedSurface`), indexed
    /// by [`shader_index`].
    coated_shaders: [OnceLock<wgpu::ShaderModule>; 6],
    /// Lean untextured `StandardMaterial` shaders indexed by `solid as usize`.
    lean_untextured_shaders: [OnceLock<wgpu::ShaderModule>; 2],
    /// Lean textured `StandardMaterial` shaders indexed by `if solid { 2 } else { coverage as usize }`.
    lean_textured_shaders: [OnceLock<wgpu::ShaderModule>; 3],
}

/// Position of the lit shader variant with `solid` (no `discard`), `coverage` edges and `detail`
/// in [`SharedMeshResources::shader`]'s cache.
const fn shader_index(solid: bool, coverage: bool, detail: bool) -> usize {
    if solid {
        4 + (detail as usize)
    } else {
        (coverage as usize) | ((detail as usize) << 1)
    }
}

impl SharedMeshResources {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-mesh-scene-bgl"),
            entries: &[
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                sampled_cube_entry(4),
                sampled_cube_entry(5),
                brdf_ltc_lut_entry(),
                sampled_texture_entry(7),
                cluster_texture_entry(),
                sampled_texture_entry(SPOT_GOBO_BINDING),
                irradiance_volume_entry(),
                wgpu::BindGroupLayoutEntry {
                    binding: SPOT_GOBO_SAMPLER_BINDING,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let defaults = DefaultTextures::from_device(device);
        let lean_untextured_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("relic-mesh-lean-untextured-pl"),
                bind_group_layouts: &[Some(&scene_bgl)],
                immediate_size: 0,
            });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-mesh-pl"),
            bind_group_layouts: &[Some(&scene_bgl), Some(&defaults.layout)],
            immediate_size: 0,
        });
        let detail_bgl = create_surface_detail_layout(device);
        let detail_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-mesh-detail-pl"),
            bind_group_layouts: &[Some(&scene_bgl), Some(&defaults.layout), Some(&detail_bgl)],
            immediate_size: 0,
        });
        let no_detail = SurfaceDetailParams::new(device, &SurfaceDetailUniform::default());
        let no_detail_bg = create_surface_detail_bind_group(
            device,
            &detail_bgl,
            SurfaceDetailBinding {
                detail: None,
                placeholder: &defaults.white_linear,
                params: &no_detail,
            },
        );
        let depth_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-mesh-depth-prepass-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX)],
        });
        let depth_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-mesh-depth-prepass-pl"),
            bind_group_layouts: &[Some(&depth_bgl)],
            immediate_size: 0,
        });
        let (dummy_shadow_texture, dummy_shadow_view) =
            create_depth_texture(device, "relic-mesh-dummy-shadow", 1);
        let dummy_shadow_sampler = create_shadow_comparison_sampler(device);
        let mut init_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-mesh-dummy-shadow-init"),
        });
        record_depth_clear_pass(
            &mut init_enc,
            &dummy_shadow_view,
            "relic-mesh-dummy-shadow-clear",
        );

        let (dummy_clusters_texture, dummy_clusters_view) = create_cluster_texture(device, 1, 1);
        let gobo_nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("relic-spot-gobo-nearest-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        Self {
            device: device.clone(),
            scene_bgl,
            defaults,
            dummy_ibl: OnceLock::new(),
            ltc_lut: LtcLut::new(device),
            gobo_nearest_sampler,
            _dummy_shadow_texture: dummy_shadow_texture,
            dummy_shadow_view,
            dummy_shadow_sampler,
            dummy_shadow_init_cmd: Mutex::new(Some(init_enc.finish())),
            _dummy_clusters_texture: dummy_clusters_texture,
            dummy_clusters_view,
            no_lightmap_uvs: lightmap_uv::create_empty_buffer(device),
            lean_untextured_layout,
            layout,
            detail_bgl,
            detail_layout,
            no_detail_bg,
            depth_bgl,
            depth_layout,
            depth_shader: OnceLock::new(),
            shaders: std::array::from_fn(|_| OnceLock::new()),
            coated_shaders: std::array::from_fn(|_| OnceLock::new()),
            lean_untextured_shaders: std::array::from_fn(|_| OnceLock::new()),
            lean_textured_shaders: std::array::from_fn(|_| OnceLock::new()),
        }
    }

    /// Creates the `@group(0)` bind group for the vertex-only camera depth pre-pass reading
    /// `view_proj` from `camera_uniform_buf` ([`crate::CameraBinding::buffer`]).
    pub(crate) fn create_depth_bind_group(
        &self,
        camera_uniform_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-mesh-depth-prepass-bg"),
            layout: &self.depth_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_uniform_buf.as_entire_binding(),
            }],
        })
    }

    fn depth_shader(&self) -> &wgpu::ShaderModule {
        self.depth_shader.get_or_init(|| {
            self.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("relic-mesh-depth-prepass-shader"),
                    source: wgpu::ShaderSource::Wgsl(DEPTH_PREPASS_WGSL.into()),
                })
        })
    }

    /// The surface-detail bind group with both layers off.
    pub(crate) fn no_detail_bind_group(&self) -> &wgpu::BindGroup {
        &self.no_detail_bg
    }

    pub(crate) fn dummy_ibl(&self) -> &DummyIbl {
        self.dummy_ibl.get_or_init(|| DummyIbl::new(&self.device))
    }

    /// Zeroed lightmap UV stream for batches whose mesh has none.
    #[inline]
    pub(crate) fn no_lightmap_uvs(&self) -> &wgpu::Buffer {
        &self.no_lightmap_uvs
    }

    /// Placeholder cluster-mask view for passes that visit every light.
    pub(crate) fn dummy_clusters_view(&self) -> &wgpu::TextureView {
        &self.dummy_clusters_view
    }

    /// `ClampToEdge` sampler for spotlight gobo projection (`Nearest` or trilinear `Linear`).
    pub(crate) fn gobo_sampler(&self, nearest: bool) -> &wgpu::Sampler {
        if nearest {
            &self.gobo_nearest_sampler
        } else {
            self.dummy_ibl().sampler()
        }
    }

    pub(crate) fn create_default_scene_bg(
        &self,
        label: &str,
        uniform_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let dummy_ibl = self.dummy_ibl();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.scene_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.dummy_shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.dummy_shadow_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(dummy_ibl.sampler()),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(dummy_ibl.irradiance_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(dummy_ibl.prefiltered_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(self.ltc_lut.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(dummy_ibl.grab_view()),
                },
                wgpu::BindGroupEntry {
                    binding: LIGHT_CLUSTER_BINDING,
                    resource: wgpu::BindingResource::TextureView(&self.dummy_clusters_view),
                },
                wgpu::BindGroupEntry {
                    binding: SPOT_GOBO_BINDING,
                    resource: wgpu::BindingResource::TextureView(self.defaults.white_linear.view()),
                },
                wgpu::BindGroupEntry {
                    binding: IRRADIANCE_VOLUME_BINDING,
                    resource: wgpu::BindingResource::TextureView(dummy_ibl.grab_view()),
                },
                wgpu::BindGroupEntry {
                    binding: SPOT_GOBO_SAMPLER_BINDING,
                    resource: wgpu::BindingResource::Sampler(dummy_ibl.sampler()),
                },
            ],
        })
    }

    #[inline]
    fn shader_caps(&self) -> MeshShaderCaps {
        MeshShaderCaps {
            shader_f16: supports_shader_f16(&self.device),
            subgroups: supports_subgroups(&self.device),
        }
    }

    /// The lit shader module: the one that discards below the alpha cutoff, with `coverage` the
    /// one that turns cutout edges into multisample coverage, or with `solid` the `discard`-free
    /// opaque shader; with `detail` also reading the material's detail map and parallax height.
    fn shader(&self, solid: bool, coverage: bool, detail: bool) -> &wgpu::ShaderModule {
        let label = match (solid, coverage, detail) {
            (false, false, false) => "relic-mesh-shader",
            (false, true, false) => "relic-mesh-coverage-shader",
            (false, false, true) => "relic-mesh-detail-shader",
            (false, true, true) => "relic-mesh-coverage-detail-shader",
            (true, _, false) => "relic-mesh-solid-shader",
            (true, _, true) => "relic-mesh-solid-detail-shader",
        };
        self.shaders[shader_index(solid, coverage, detail)].get_or_init(|| {
            let mesh_wgsl =
                wgsl::build_mesh_wgsl_mode_with(solid, coverage, detail, self.shader_caps());
            self.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(mesh_wgsl.into()),
                })
        })
    }

    fn coated_shader(&self, solid: bool, coverage: bool, detail: bool) -> &wgpu::ShaderModule {
        let label = match (solid, coverage, detail) {
            (false, false, false) => "relic-mesh-coated-shader",
            (false, true, false) => "relic-mesh-coated-coverage-shader",
            (false, false, true) => "relic-mesh-coated-detail-shader",
            (false, true, true) => "relic-mesh-coated-coverage-detail-shader",
            (true, _, false) => "relic-mesh-coated-solid-shader",
            (true, _, true) => "relic-mesh-coated-solid-detail-shader",
        };
        self.coated_shaders[shader_index(solid, coverage, detail)].get_or_init(|| {
            let src =
                build_coated_surface_mesh_wgsl_with(solid, coverage, detail, self.shader_caps());
            self.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(src.into()),
                })
        })
    }

    fn lean_untextured_shader(&self, solid: bool) -> &wgpu::ShaderModule {
        let label = if solid {
            "relic-mesh-lean-untextured-solid-shader"
        } else {
            "relic-mesh-lean-untextured-shader"
        };
        self.lean_untextured_shaders[usize::from(solid)].get_or_init(|| {
            let src = build_lean_untextured_mesh_wgsl_with(solid, self.shader_caps());
            self.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(src.into()),
                })
        })
    }

    fn lean_textured_shader(&self, solid: bool, coverage: bool) -> &wgpu::ShaderModule {
        let (idx, label) = if solid {
            (2, "relic-mesh-lean-textured-solid-shader")
        } else if coverage {
            (1, "relic-mesh-lean-textured-coverage-shader")
        } else {
            (0, "relic-mesh-lean-textured-shader")
        };
        self.lean_textured_shaders[idx].get_or_init(|| {
            let src = build_lean_textured_mesh_wgsl_with(solid, coverage, self.shader_caps());
            self.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(src.into()),
                })
        })
    }

    pub(crate) fn flush_fallback_init(&self, queue: &wgpu::Queue) {
        self.defaults.ensure_uploaded_shared(queue);
        self.ltc_lut.ensure_uploaded(queue);
        if let Some(dummy_ibl) = self.dummy_ibl.get() {
            dummy_ibl.ensure_initialized_shared(queue);
        }
        let cmd = match self.dummy_shadow_init_cmd.lock() {
            Ok(mut guard) => guard.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        };
        if let Some(cmd) = cmd {
            queue.submit([cmd]);
        }
    }

    /// Records all one-time fallback clears and LUT bakes (LTC + BRDF LUT, dummy shadow depth
    /// clear, and dummy IBL when initialized or requested) directly onto `encoder`, avoiding
    /// standalone mid-frame [`wgpu::Queue::submit`] calls.
    pub(crate) fn encode_fallback_init(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        init_dummy_ibl: bool,
    ) {
        self.defaults.ensure_uploaded_shared(queue);
        self.ltc_lut.encode_init(&self.device, queue, encoder);
        if init_dummy_ibl {
            self.dummy_ibl().encode_init(&self.device, encoder);
        } else if let Some(dummy_ibl) = self.dummy_ibl.get() {
            dummy_ibl.encode_init(&self.device, encoder);
        }
        let had_shadow = match self.dummy_shadow_init_cmd.lock() {
            Ok(mut guard) => guard.take().is_some(),
            Err(poisoned) => poisoned.into_inner().take().is_some(),
        };
        if had_shadow {
            record_depth_clear_pass(
                encoder,
                &self.dummy_shadow_view,
                "relic-mesh-dummy-shadow-clear",
            );
        }
    }
}

/// Blend of a pipeline with coverage edges: the colour replaces what is there, as on any opaque
/// pipeline, and the alpha that drove the coverage is composited over the alpha already stored,
/// so a cutout edge leaves an opaque target opaque.
const COVERAGE_BLEND: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent::REPLACE,
    alpha: wgpu::BlendComponent::OVER,
};

const STANDARD_PIPELINE_SLOTS: usize = 4 * MeshPipelineKey::KEY_COUNT;
const SOLID_PIPELINE_SLOTS: usize = 8;
const COATED_BASE_SLOT: usize = STANDARD_PIPELINE_SLOTS + SOLID_PIPELINE_SLOTS;
const LEAN_TEXTURED_PIPELINE_SLOTS: usize = 2 * MeshPipelineKey::KEY_COUNT;
const LEAN_SOLID_PIPELINE_SLOTS: usize = 4;
const LEAN_TEXTURED_BASE_SLOT: usize =
    COATED_BASE_SLOT + STANDARD_PIPELINE_SLOTS + SOLID_PIPELINE_SLOTS;
const LEAN_UNTEXTURED_PIPELINE_SLOTS: usize = MeshPipelineKey::KEY_COUNT;
const LEAN_UNTEXTURED_BASE_SLOT: usize =
    LEAN_TEXTURED_BASE_SLOT + LEAN_TEXTURED_PIPELINE_SLOTS + LEAN_SOLID_PIPELINE_SLOTS;
const TOTAL_LIT_PIPELINE_SLOTS: usize =
    LEAN_UNTEXTURED_BASE_SLOT + LEAN_UNTEXTURED_PIPELINE_SLOTS + LEAN_SOLID_PIPELINE_SLOTS;

#[derive(Debug)]
pub(crate) struct SharedMeshPipelines {
    resources: Arc<SharedMeshResources>,
    formats: TargetFormats,
    /// Full-physical (cutout / coverage / translucent) pipelines: one per
    /// [`MeshPipelineKey::index`], repeated per non-solid lit shader variant.
    pipelines: [OnceLock<wgpu::RenderPipeline>; STANDARD_PIPELINE_SLOTS],
    /// Pure-solid (`no discard`) opaque color pipelines for [`OpaqueColorMode::Solid`] (`Less`,
    /// depth-write on) and [`OpaqueColorMode::SolidAfterPrepass`] (`Equal`, depth-write off),
    /// indexed by `(after_prepass << 2) | (detail << 1) | double_sided`.
    solid_pipelines: [OnceLock<wgpu::RenderPipeline>; SOLID_PIPELINE_SLOTS],
    /// `CoatedSurface` non-solid pipelines (`coverage × detail × KEY_COUNT`).
    coated_pipelines: [OnceLock<wgpu::RenderPipeline>; STANDARD_PIPELINE_SLOTS],
    /// `CoatedSurface` solid pipelines (`(after_prepass << 2) | (detail << 1) | double_sided`).
    coated_solid_pipelines: [OnceLock<wgpu::RenderPipeline>; SOLID_PIPELINE_SLOTS],
    /// Lean textured `StandardMaterial` non-solid pipelines (`coverage = false/true` × `KEY_COUNT`).
    lean_textured_pipelines: [OnceLock<wgpu::RenderPipeline>; LEAN_TEXTURED_PIPELINE_SLOTS],
    /// Lean textured `StandardMaterial` solid pipelines (`(after_prepass << 1) | double_sided`).
    lean_textured_solid_pipelines: [OnceLock<wgpu::RenderPipeline>; LEAN_SOLID_PIPELINE_SLOTS],
    /// Lean untextured `StandardMaterial` non-solid pipelines (`KEY_COUNT`).
    lean_untextured_pipelines: [OnceLock<wgpu::RenderPipeline>; LEAN_UNTEXTURED_PIPELINE_SLOTS],
    /// Lean untextured `StandardMaterial` solid pipelines (`(after_prepass << 1) | double_sided`).
    lean_untextured_solid_pipelines: [OnceLock<wgpu::RenderPipeline>; LEAN_SOLID_PIPELINE_SLOTS],
    /// Vertex-only camera depth pre-pass pipelines (`fragment: None`, `CompareFunction::Less`),
    /// indexed by `double_sided as usize`.
    depth_pipelines: [OnceLock<wgpu::RenderPipeline>; 2],
}

impl SharedMeshPipelines {
    pub(crate) fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        Self::with_resources(Arc::new(SharedMeshResources::new(device)), formats)
    }

    pub(crate) fn with_resources(
        resources: Arc<SharedMeshResources>,
        formats: TargetFormats,
    ) -> Self {
        Self {
            resources,
            formats,
            pipelines: std::array::from_fn(|_| OnceLock::new()),
            solid_pipelines: std::array::from_fn(|_| OnceLock::new()),
            coated_pipelines: std::array::from_fn(|_| OnceLock::new()),
            coated_solid_pipelines: std::array::from_fn(|_| OnceLock::new()),
            lean_textured_pipelines: std::array::from_fn(|_| OnceLock::new()),
            lean_textured_solid_pipelines: std::array::from_fn(|_| OnceLock::new()),
            lean_untextured_pipelines: std::array::from_fn(|_| OnceLock::new()),
            lean_untextured_solid_pipelines: std::array::from_fn(|_| OnceLock::new()),
            depth_pipelines: std::array::from_fn(|_| OnceLock::new()),
        }
    }

    #[inline]
    pub(crate) fn resources(&self) -> &Arc<SharedMeshResources> {
        &self.resources
    }

    /// Number of lazily-compiled mesh render pipelines currently initialized in this set.
    pub(crate) fn compiled_pipeline_count(&self) -> usize {
        let count = |slots: &[OnceLock<wgpu::RenderPipeline>]| -> usize {
            slots.iter().filter(|s| s.get().is_some()).count()
        };
        count(&self.pipelines)
            + count(&self.solid_pipelines)
            + count(&self.coated_pipelines)
            + count(&self.coated_solid_pipelines)
            + count(&self.lean_textured_pipelines)
            + count(&self.lean_textured_solid_pipelines)
            + count(&self.lean_untextured_pipelines)
            + count(&self.lean_untextured_solid_pipelines)
            + count(&self.depth_pipelines)
    }

    #[inline]
    const fn solid_slot(key: MeshPipelineKey, after_prepass: bool) -> usize {
        ((after_prepass as usize) << 2)
            | ((key.surface_detail as usize) << 1)
            | (key.double_sided as usize)
    }

    #[inline]
    const fn lean_solid_slot(double_sided: bool, after_prepass: bool) -> usize {
        ((after_prepass as usize) << 1) | (double_sided as usize)
    }

    #[inline]
    pub(crate) fn pipeline_slot_for_mode(
        &self,
        key: MeshPipelineKey,
        mode: MeshColorMode,
    ) -> usize {
        let coverage = key.covers(self.formats.samples);
        match mode.profile {
            MeshShadingProfile::FullPhysical => match mode.opaque {
                OpaqueColorMode::Standard => {
                    let detail = key.surface_detail;
                    key.index() + shader_index(false, coverage, detail) * MeshPipelineKey::KEY_COUNT
                }
                OpaqueColorMode::Solid => STANDARD_PIPELINE_SLOTS + Self::solid_slot(key, false),
                OpaqueColorMode::SolidAfterPrepass => {
                    STANDARD_PIPELINE_SLOTS + Self::solid_slot(key, true)
                }
            },
            MeshShadingProfile::CoatedSurface => match mode.opaque {
                OpaqueColorMode::Standard => {
                    let detail = key.surface_detail;
                    COATED_BASE_SLOT
                        + key.index()
                        + shader_index(false, coverage, detail) * MeshPipelineKey::KEY_COUNT
                }
                OpaqueColorMode::Solid => {
                    COATED_BASE_SLOT + STANDARD_PIPELINE_SLOTS + Self::solid_slot(key, false)
                }
                OpaqueColorMode::SolidAfterPrepass => {
                    COATED_BASE_SLOT + STANDARD_PIPELINE_SLOTS + Self::solid_slot(key, true)
                }
            },
            MeshShadingProfile::LeanTextured => match mode.opaque {
                OpaqueColorMode::Standard => {
                    LEAN_TEXTURED_BASE_SLOT
                        + key.index()
                        + (usize::from(coverage) * MeshPipelineKey::KEY_COUNT)
                }
                OpaqueColorMode::Solid => {
                    LEAN_TEXTURED_BASE_SLOT
                        + LEAN_TEXTURED_PIPELINE_SLOTS
                        + Self::lean_solid_slot(key.double_sided, false)
                }
                OpaqueColorMode::SolidAfterPrepass => {
                    LEAN_TEXTURED_BASE_SLOT
                        + LEAN_TEXTURED_PIPELINE_SLOTS
                        + Self::lean_solid_slot(key.double_sided, true)
                }
            },
            MeshShadingProfile::LeanUntextured => match mode.opaque {
                OpaqueColorMode::Standard => LEAN_UNTEXTURED_BASE_SLOT + key.index(),
                OpaqueColorMode::Solid => {
                    LEAN_UNTEXTURED_BASE_SLOT
                        + LEAN_UNTEXTURED_PIPELINE_SLOTS
                        + Self::lean_solid_slot(key.double_sided, false)
                }
                OpaqueColorMode::SolidAfterPrepass => {
                    LEAN_UNTEXTURED_BASE_SLOT
                        + LEAN_UNTEXTURED_PIPELINE_SLOTS
                        + Self::lean_solid_slot(key.double_sided, true)
                }
            },
        }
    }

    #[inline]
    pub(crate) const fn depth_pipeline_slot(double_sided: bool) -> usize {
        TOTAL_LIT_PIPELINE_SLOTS + (double_sided as usize)
    }

    #[inline]
    pub(crate) fn has_pipeline_for_mode(&self, key: MeshPipelineKey, mode: MeshColorMode) -> bool {
        let coverage = key.covers(self.formats.samples);
        match mode.profile {
            MeshShadingProfile::FullPhysical => match mode.opaque {
                OpaqueColorMode::Standard => {
                    let slot = key.index()
                        + shader_index(false, coverage, key.surface_detail)
                            * MeshPipelineKey::KEY_COUNT;
                    self.pipelines[slot].get().is_some()
                }
                OpaqueColorMode::Solid => self.solid_pipelines[Self::solid_slot(key, false)]
                    .get()
                    .is_some(),
                OpaqueColorMode::SolidAfterPrepass => self.solid_pipelines
                    [Self::solid_slot(key, true)]
                .get()
                .is_some(),
            },
            MeshShadingProfile::CoatedSurface => match mode.opaque {
                OpaqueColorMode::Standard => {
                    let slot = key.index()
                        + shader_index(false, coverage, key.surface_detail)
                            * MeshPipelineKey::KEY_COUNT;
                    self.coated_pipelines[slot].get().is_some()
                }
                OpaqueColorMode::Solid => self.coated_solid_pipelines[Self::solid_slot(key, false)]
                    .get()
                    .is_some(),
                OpaqueColorMode::SolidAfterPrepass => self.coated_solid_pipelines
                    [Self::solid_slot(key, true)]
                .get()
                .is_some(),
            },
            MeshShadingProfile::LeanTextured => match mode.opaque {
                OpaqueColorMode::Standard => {
                    let slot = key.index() + (usize::from(coverage) * MeshPipelineKey::KEY_COUNT);
                    self.lean_textured_pipelines[slot].get().is_some()
                }
                OpaqueColorMode::Solid => self.lean_textured_solid_pipelines
                    [Self::lean_solid_slot(key.double_sided, false)]
                .get()
                .is_some(),
                OpaqueColorMode::SolidAfterPrepass => self.lean_textured_solid_pipelines
                    [Self::lean_solid_slot(key.double_sided, true)]
                .get()
                .is_some(),
            },
            MeshShadingProfile::LeanUntextured => match mode.opaque {
                OpaqueColorMode::Standard => {
                    self.lean_untextured_pipelines[key.index()].get().is_some()
                }
                OpaqueColorMode::Solid => self.lean_untextured_solid_pipelines
                    [Self::lean_solid_slot(key.double_sided, false)]
                .get()
                .is_some(),
                OpaqueColorMode::SolidAfterPrepass => self.lean_untextured_solid_pipelines
                    [Self::lean_solid_slot(key.double_sided, true)]
                .get()
                .is_some(),
            },
        }
    }

    #[inline]
    pub(crate) fn has_depth_pipeline(&self, double_sided: bool) -> bool {
        self.depth_pipelines[usize::from(double_sided)]
            .get()
            .is_some()
    }

    /// Vertex-only (`fragment: None`) camera depth pre-pass pipeline writing depth with
    /// `CompareFunction::Less`.
    pub(crate) fn depth_pipeline(&self, double_sided: bool) -> &wgpu::RenderPipeline {
        self.depth_pipelines[usize::from(double_sided)].get_or_init(|| {
            let shader = self.resources.depth_shader();
            let buffers = [
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<GpuVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &DEPTH_VERTEX_ATTRS,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<InstanceData>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &DEPTH_INSTANCE_ATTRS,
                }),
            ];
            let cull_mode = if double_sided {
                None
            } else {
                Some(wgpu::Face::Back)
            };
            self.resources
                .device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("relic-mesh-depth-prepass-pipeline"),
                    layout: Some(&self.resources.depth_layout),
                    vertex: wgpu::VertexState {
                        module: shader,
                        entry_point: Some("vs_depth"),
                        compilation_options: Default::default(),
                        buffers: &buffers,
                    },
                    fragment: None,
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode,
                        ..Default::default()
                    },
                    depth_stencil: self.formats.depth_state(true, wgpu::CompareFunction::Less),
                    multisample: self.formats.multisample(),
                    multiview_mask: None,
                    cache: None,
                })
        })
    }

    #[inline]
    fn standard_blend_and_msaa(
        &self,
        key: MeshPipelineKey,
        coverage: bool,
    ) -> (Option<wgpu::BlendState>, wgpu::MultisampleState) {
        if coverage {
            (Some(COVERAGE_BLEND), self.formats.coverage_multisample())
        } else {
            (key.blend.to_blend_state(), self.formats.multisample())
        }
    }

    #[inline]
    const fn solid_depth_and_label(
        after_prepass: bool,
        solid_label: &'static str,
        prepass_label: &'static str,
    ) -> (bool, wgpu::CompareFunction, &'static str) {
        if after_prepass {
            (false, wgpu::CompareFunction::Equal, prepass_label)
        } else {
            (true, wgpu::CompareFunction::Less, solid_label)
        }
    }

    pub(crate) fn pipeline_for_mode(
        &self,
        key: MeshPipelineKey,
        mode: MeshColorMode,
    ) -> &wgpu::RenderPipeline {
        let coverage = key.covers(self.formats.samples);
        match mode.profile {
            MeshShadingProfile::FullPhysical => match mode.opaque {
                OpaqueColorMode::Standard => {
                    let detail = key.surface_detail;
                    let idx = key.index()
                        + shader_index(false, coverage, detail) * MeshPipelineKey::KEY_COUNT;
                    self.pipelines[idx].get_or_init(|| {
                        let shader = self.resources.shader(false, coverage, detail);
                        let (blend, multisample) = self.standard_blend_and_msaa(key, coverage);
                        self.build_lit_pipeline(
                            "relic-mesh-pipeline",
                            shader,
                            mode.profile,
                            detail,
                            blend,
                            multisample,
                            key.double_sided,
                            key.depth_write,
                            wgpu::CompareFunction::LessEqual,
                        )
                    })
                }
                OpaqueColorMode::Solid | OpaqueColorMode::SolidAfterPrepass => {
                    let after_prepass = mode.opaque == OpaqueColorMode::SolidAfterPrepass;
                    let detail = key.surface_detail;
                    let idx = Self::solid_slot(key, after_prepass);
                    self.solid_pipelines[idx].get_or_init(|| {
                        let shader = self.resources.shader(true, false, detail);
                        let (depth_write, compare, label) = Self::solid_depth_and_label(
                            after_prepass,
                            "relic-mesh-solid-pipeline",
                            "relic-mesh-solid-prepass-pipeline",
                        );
                        self.build_lit_pipeline(
                            label,
                            shader,
                            mode.profile,
                            detail,
                            None,
                            self.formats.multisample(),
                            key.double_sided,
                            depth_write,
                            compare,
                        )
                    })
                }
            },
            MeshShadingProfile::CoatedSurface => match mode.opaque {
                OpaqueColorMode::Standard => {
                    let detail = key.surface_detail;
                    let idx = key.index()
                        + shader_index(false, coverage, detail) * MeshPipelineKey::KEY_COUNT;
                    self.coated_pipelines[idx].get_or_init(|| {
                        let shader = self.resources.coated_shader(false, coverage, detail);
                        let (blend, multisample) = self.standard_blend_and_msaa(key, coverage);
                        self.build_lit_pipeline(
                            "relic-mesh-coated-pipeline",
                            shader,
                            mode.profile,
                            detail,
                            blend,
                            multisample,
                            key.double_sided,
                            key.depth_write,
                            wgpu::CompareFunction::LessEqual,
                        )
                    })
                }
                OpaqueColorMode::Solid | OpaqueColorMode::SolidAfterPrepass => {
                    let after_prepass = mode.opaque == OpaqueColorMode::SolidAfterPrepass;
                    let detail = key.surface_detail;
                    let idx = Self::solid_slot(key, after_prepass);
                    self.coated_solid_pipelines[idx].get_or_init(|| {
                        let shader = self.resources.coated_shader(true, false, detail);
                        let (depth_write, compare, label) = Self::solid_depth_and_label(
                            after_prepass,
                            "relic-mesh-coated-solid-pipeline",
                            "relic-mesh-coated-solid-prepass-pipeline",
                        );
                        self.build_lit_pipeline(
                            label,
                            shader,
                            mode.profile,
                            detail,
                            None,
                            self.formats.multisample(),
                            key.double_sided,
                            depth_write,
                            compare,
                        )
                    })
                }
            },
            MeshShadingProfile::LeanTextured => match mode.opaque {
                OpaqueColorMode::Standard => {
                    let idx = key.index() + (usize::from(coverage) * MeshPipelineKey::KEY_COUNT);
                    self.lean_textured_pipelines[idx].get_or_init(|| {
                        let shader = self.resources.lean_textured_shader(false, coverage);
                        let (blend, multisample) = self.standard_blend_and_msaa(key, coverage);
                        self.build_lit_pipeline(
                            "relic-mesh-lean-textured-pipeline",
                            shader,
                            mode.profile,
                            false,
                            blend,
                            multisample,
                            key.double_sided,
                            key.depth_write,
                            wgpu::CompareFunction::LessEqual,
                        )
                    })
                }
                OpaqueColorMode::Solid | OpaqueColorMode::SolidAfterPrepass => {
                    let after_prepass = mode.opaque == OpaqueColorMode::SolidAfterPrepass;
                    let idx = Self::lean_solid_slot(key.double_sided, after_prepass);
                    self.lean_textured_solid_pipelines[idx].get_or_init(|| {
                        let shader = self.resources.lean_textured_shader(true, false);
                        let (depth_write, compare, label) = Self::solid_depth_and_label(
                            after_prepass,
                            "relic-mesh-lean-textured-solid-pipeline",
                            "relic-mesh-lean-textured-solid-prepass-pipeline",
                        );
                        self.build_lit_pipeline(
                            label,
                            shader,
                            mode.profile,
                            false,
                            None,
                            self.formats.multisample(),
                            key.double_sided,
                            depth_write,
                            compare,
                        )
                    })
                }
            },
            MeshShadingProfile::LeanUntextured => match mode.opaque {
                OpaqueColorMode::Standard => {
                    let idx = key.index();
                    self.lean_untextured_pipelines[idx].get_or_init(|| {
                        let shader = self.resources.lean_untextured_shader(false);
                        self.build_lit_pipeline(
                            "relic-mesh-lean-untextured-pipeline",
                            shader,
                            mode.profile,
                            false,
                            key.blend.to_blend_state(),
                            self.formats.multisample(),
                            key.double_sided,
                            key.depth_write,
                            wgpu::CompareFunction::LessEqual,
                        )
                    })
                }
                OpaqueColorMode::Solid | OpaqueColorMode::SolidAfterPrepass => {
                    let after_prepass = mode.opaque == OpaqueColorMode::SolidAfterPrepass;
                    let idx = Self::lean_solid_slot(key.double_sided, after_prepass);
                    self.lean_untextured_solid_pipelines[idx].get_or_init(|| {
                        let shader = self.resources.lean_untextured_shader(true);
                        let (depth_write, compare, label) = Self::solid_depth_and_label(
                            after_prepass,
                            "relic-mesh-lean-untextured-solid-pipeline",
                            "relic-mesh-lean-untextured-solid-prepass-pipeline",
                        );
                        self.build_lit_pipeline(
                            label,
                            shader,
                            mode.profile,
                            false,
                            None,
                            self.formats.multisample(),
                            key.double_sided,
                            depth_write,
                            compare,
                        )
                    })
                }
            },
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "pipeline construction takes explicit label, shader, profile, detail layout, blend, MSAA, culling, and depth state"
    )]
    fn build_lit_pipeline(
        &self,
        label: &str,
        shader: &wgpu::ShaderModule,
        profile: MeshShadingProfile,
        detail: bool,
        blend: Option<wgpu::BlendState>,
        multisample: wgpu::MultisampleState,
        double_sided: bool,
        depth_write: bool,
        compare: wgpu::CompareFunction,
    ) -> wgpu::RenderPipeline {
        let untextured_buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &VERTEX_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<InstanceData>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &LEAN_UNTEXTURED_INSTANCE_ATTRS,
            }),
        ];
        let lean_textured_buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &VERTEX_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<InstanceData>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &LEAN_TEXTURED_INSTANCE_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: LIGHTMAP_UV_STRIDE,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &LIGHTMAP_UV_ATTRS,
            }),
        ];
        let coated_buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &VERTEX_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<InstanceData>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &COATED_SURFACE_INSTANCE_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: LIGHTMAP_UV_STRIDE,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &LIGHTMAP_UV_ATTRS,
            }),
        ];
        let full_buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &VERTEX_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<InstanceData>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &INSTANCE_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: LIGHTMAP_UV_STRIDE,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &LIGHTMAP_UV_ATTRS,
            }),
        ];
        let detail_or_std = if detail {
            &self.resources.detail_layout
        } else {
            &self.resources.layout
        };
        let (layout, buffers): (
            &wgpu::PipelineLayout,
            &[Option<wgpu::VertexBufferLayout<'_>>],
        ) = match profile {
            MeshShadingProfile::LeanUntextured => {
                (&self.resources.lean_untextured_layout, &untextured_buffers)
            }
            MeshShadingProfile::LeanTextured => (&self.resources.layout, &lean_textured_buffers),
            MeshShadingProfile::CoatedSurface => (detail_or_std, &coated_buffers),
            MeshShadingProfile::FullPhysical => (detail_or_std, &full_buffers),
        };
        let cull_mode = if double_sided {
            None
        } else {
            Some(wgpu::Face::Back)
        };
        self.resources
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers,
                },
                fragment: Some(wgpu::FragmentState {
                    module: shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &color_target(self.formats.color, blend),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode,
                    ..Default::default()
                },
                depth_stencil: self.formats.depth_state(depth_write, compare),
                multisample,
                multiview_mask: None,
                cache: None,
            })
    }
}

impl SharedMeshResources {
    #[expect(
        clippy::too_many_arguments,
        reason = "scene bind group key checks shadow atlas, IBL environment, grab mip chain, clusters, and irradiance volume explicitly"
    )]
    pub(crate) fn update_lit_scene_bg<'a>(
        &self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        uniform_buf: &wgpu::Buffer,
        cached_bg: &'a mut Option<(SceneBindGroupKey, wgpu::BindGroup)>,
        camera: &Camera,
        scene_lighting: &SceneLighting,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        ibl: Option<&IblEnvironment>,
        grab_view: Option<&wgpu::TextureView>,
        frame: &LitFrameBindings,
    ) -> (&'a wgpu::BindGroup, bool) {
        let uniforms = MeshUniforms::from_scene_lighting_with_ibl(
            camera,
            scene_lighting,
            ibl.is_some(),
            grab_view.is_some(),
        )
        .with_frame_bindings(frame);
        uploader.write_buffer(uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let (ibl_sampler, irr_view, pref_view) = match ibl {
            Some(env) => (env.sampler(), env.irradiance_view(), env.prefiltered_view()),
            None => {
                let dummy_ibl = self.dummy_ibl();
                (
                    dummy_ibl.sampler(),
                    dummy_ibl.irradiance_view(),
                    dummy_ibl.prefiltered_view(),
                )
            }
        };
        let lut_view = self.ltc_lut.view();
        let active_grab = grab_view.unwrap_or_else(|| self.dummy_ibl().grab_view());
        let clusters_view = frame.clusters_view(self);
        let volume_view = frame.irradiance_view(self);
        let gobo_view = frame.gobo_view(self);
        let gobo_sampler = frame.gobo_sampler(self);
        self.flush_fallback_init(uploader.queue());

        let cache_hit = cached_bg.as_ref().is_some_and(|(key, _)| {
            key.matches(
                shadow_view,
                shadow_sampler,
                ibl_sampler,
                irr_view,
                pref_view,
                lut_view,
                active_grab,
            ) && key.clusters_view == *clusters_view
                && key.volume_view == *volume_view
                && key.gobo_view == *gobo_view
                && key.gobo_sampler == *gobo_sampler
        });
        if !cache_hit {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-mesh-lit-scene-bg"),
                layout: &self.scene_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(shadow_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(shadow_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(ibl_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(irr_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(pref_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(lut_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(active_grab),
                    },
                    wgpu::BindGroupEntry {
                        binding: LIGHT_CLUSTER_BINDING,
                        resource: wgpu::BindingResource::TextureView(clusters_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: SPOT_GOBO_BINDING,
                        resource: wgpu::BindingResource::TextureView(gobo_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: IRRADIANCE_VOLUME_BINDING,
                        resource: wgpu::BindingResource::TextureView(volume_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: SPOT_GOBO_SAMPLER_BINDING,
                        resource: wgpu::BindingResource::Sampler(gobo_sampler),
                    },
                ],
            });
            let key = SceneBindGroupKey {
                shadow_view: shadow_view.clone(),
                shadow_sampler: shadow_sampler.clone(),
                ibl_sampler: ibl_sampler.clone(),
                irr_view: irr_view.clone(),
                pref_view: pref_view.clone(),
                lut_view: lut_view.clone(),
                grab_view: active_grab.clone(),
                clusters_view: clusters_view.clone(),
                volume_view: volume_view.clone(),
                gobo_view: gobo_view.clone(),
                gobo_sampler: gobo_sampler.clone(),
            };
            *cached_bg = Some((key, bg));
        }
        match cached_bg.as_ref() {
            Some((_, bg)) => (bg, !cache_hit),
            None => unreachable!(),
        }
    }
}

/// Renderer-owned `@group(0)` uniform buffer and cached bind group shared across all standard lit
/// [`super::InstancedMeshPass`] batches in a view.
#[derive(Debug, Default)]
pub(crate) struct SharedLitScene {
    uniform_buf: Option<wgpu::Buffer>,
    cached_bg: Option<(SceneBindGroupKey, wgpu::BindGroup)>,
    bg_generation: u64,
}

impl SharedLitScene {
    #[expect(
        clippy::too_many_arguments,
        reason = "uploads shared scene lighting, shadow atlas, IBL environment, grab mip chain, and frame bindings in one place"
    )]
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        resources: &SharedMeshResources,
        camera: &Camera,
        scene_lighting: &SceneLighting,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        ibl: Option<&IblEnvironment>,
        grab_view: Option<&wgpu::TextureView>,
        frame: &LitFrameBindings,
    ) {
        let uniform_buf = self.uniform_buf.get_or_insert_with(|| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-shared-mesh-uniforms"),
                contents: bytemuck::bytes_of(&MeshUniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });
        let (_, rebuilt) = resources.update_lit_scene_bg(
            device,
            uploader,
            uniform_buf,
            &mut self.cached_bg,
            camera,
            scene_lighting,
            shadow_view,
            shadow_sampler,
            ibl,
            grab_view,
            frame,
        );
        if rebuilt {
            self.bg_generation = self.bg_generation.wrapping_add(1);
        }
    }

    #[inline]
    pub(crate) fn bind_group(&self) -> Option<&wgpu::BindGroup> {
        self.cached_bg.as_ref().map(|(_, bg)| bg)
    }

    /// Monotonic generation incremented whenever the cached `@group(0)` bind group is rebuilt.
    #[inline]
    pub(crate) fn bg_generation(&self) -> u64 {
        self.bg_generation
    }
}

/// Active render-pass state across consecutive [`super::InstancedMeshPass`] draws so redundant
/// pipeline, bind-group, and vertex/index buffer commands are skipped.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ActiveMeshDrawState {
    pub(crate) pipeline: Option<(MeshPipelineKey, MeshColorMode)>,
    pub(crate) bg0_ptr: usize,
    pub(crate) bg1_ptr: usize,
    pub(crate) bg2_ptr: usize,
    pub(crate) batch_ptr: usize,
}

/// Minimal draw-command encoder abstraction shared between [`wgpu::RenderPass`] and
/// [`wgpu::RenderBundleEncoder`] so direct draws and cached render bundles emit identical commands.
pub(crate) trait MeshDrawEncoder<'a> {
    fn set_mesh_pipeline(&mut self, pipeline: &'a wgpu::RenderPipeline);
    fn set_mesh_bind_group(&mut self, index: u32, bind_group: &'a wgpu::BindGroup);
    fn set_mesh_vertex_buffer(&mut self, slot: u32, buffer_slice: wgpu::BufferSlice<'a>);
    fn set_mesh_index_buffer(
        &mut self,
        buffer_slice: wgpu::BufferSlice<'a>,
        index_format: wgpu::IndexFormat,
    );
    fn draw_mesh_indexed(
        &mut self,
        indices: std::ops::Range<u32>,
        base_vertex: i32,
        instances: std::ops::Range<u32>,
    );
    #[cfg(feature = "compute")]
    fn draw_mesh_indexed_indirect(
        &mut self,
        indirect_buffer: &'a wgpu::Buffer,
        indirect_offset: wgpu::BufferAddress,
    );
}

impl<'a> MeshDrawEncoder<'a> for wgpu::RenderPass<'_> {
    #[inline]
    fn set_mesh_pipeline(&mut self, pipeline: &'a wgpu::RenderPipeline) {
        self.set_pipeline(pipeline);
    }

    #[inline]
    fn set_mesh_bind_group(&mut self, index: u32, bind_group: &'a wgpu::BindGroup) {
        self.set_bind_group(index, bind_group, &[]);
    }

    #[inline]
    fn set_mesh_vertex_buffer(&mut self, slot: u32, buffer_slice: wgpu::BufferSlice<'a>) {
        self.set_vertex_buffer(slot, buffer_slice);
    }

    #[inline]
    fn set_mesh_index_buffer(
        &mut self,
        buffer_slice: wgpu::BufferSlice<'a>,
        index_format: wgpu::IndexFormat,
    ) {
        self.set_index_buffer(buffer_slice, index_format);
    }

    #[inline]
    fn draw_mesh_indexed(
        &mut self,
        indices: std::ops::Range<u32>,
        base_vertex: i32,
        instances: std::ops::Range<u32>,
    ) {
        self.draw_indexed(indices, base_vertex, instances);
    }

    #[cfg(feature = "compute")]
    #[inline]
    fn draw_mesh_indexed_indirect(
        &mut self,
        indirect_buffer: &'a wgpu::Buffer,
        indirect_offset: wgpu::BufferAddress,
    ) {
        self.draw_indexed_indirect(indirect_buffer, indirect_offset);
    }
}

impl<'a> MeshDrawEncoder<'a> for wgpu::RenderBundleEncoder<'a> {
    #[inline]
    fn set_mesh_pipeline(&mut self, pipeline: &'a wgpu::RenderPipeline) {
        self.set_pipeline(pipeline);
    }

    #[inline]
    fn set_mesh_bind_group(&mut self, index: u32, bind_group: &'a wgpu::BindGroup) {
        self.set_bind_group(index, bind_group, &[]);
    }

    #[inline]
    fn set_mesh_vertex_buffer(&mut self, slot: u32, buffer_slice: wgpu::BufferSlice<'a>) {
        self.set_vertex_buffer(slot, buffer_slice);
    }

    #[inline]
    fn set_mesh_index_buffer(
        &mut self,
        buffer_slice: wgpu::BufferSlice<'a>,
        index_format: wgpu::IndexFormat,
    ) {
        self.set_index_buffer(buffer_slice, index_format);
    }

    #[inline]
    fn draw_mesh_indexed(
        &mut self,
        indices: std::ops::Range<u32>,
        base_vertex: i32,
        instances: std::ops::Range<u32>,
    ) {
        self.draw_indexed(indices, base_vertex, instances);
    }

    #[cfg(feature = "compute")]
    #[inline]
    fn draw_mesh_indexed_indirect(
        &mut self,
        indirect_buffer: &'a wgpu::Buffer,
        indirect_offset: wgpu::BufferAddress,
    ) {
        self.draw_indexed_indirect(indirect_buffer, indirect_offset);
    }
}
