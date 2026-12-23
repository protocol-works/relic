//! Shared PBR mesh bind-group layouts, fallback textures, dummy IBL/shadow resources, the area
//! light lookup table, and
//! on-demand pipeline caches shared across [`super::InstancedMeshPass`] batches (as well as
//! [`crate::SkinnedMeshPass`] and [`crate::VatMeshPass`] fallback resources).

#[path = "shared_scene.rs"]
mod shared_scene;
pub(crate) use shared_scene::{ActiveMeshDrawState, MeshDrawEncoder, SharedLitScene};

use std::num::NonZeroU32;
use std::sync::{Arc, Mutex, OnceLock};

use crate::area_light::{LtcLut, brdf_ltc_lut_entry};
use crate::context::{
    COVERAGE_BLEND, TargetFormats, color_target, supports_shader_f16, supports_subgroups,
    uniform_entry,
};
use crate::ibl::{DummyIbl, sampled_cube_entry};
use crate::irradiance_volume::{IRRADIANCE_VOLUME_BINDING, irradiance_volume_entry};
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
use super::lean_wgsl::translucent::{
    LEAN_TRANSLUCENT_INSTANCE_ATTRS, build_lean_translucent_mesh_wgsl_with,
};
use super::lean_wgsl::transmissive::{
    LEAN_TRANSMISSIVE_INSTANCE_ATTRS, build_lean_transmissive_mesh_wgsl_with,
};
use super::lean_wgsl::unlit::build_unlit_mesh_wgsl;
use super::lean_wgsl::{
    LEAN_TEXTURED_INSTANCE_ATTRS, LEAN_UNTEXTURED_INSTANCE_ATTRS, MeshShadingProfile,
    build_lean_textured_mesh_wgsl_with, build_lean_untextured_mesh_wgsl_with,
};
use super::lightmap_uv::{self, LIGHTMAP_UV_STRIDE};
#[cfg(feature = "xr")]
use super::multiview_wgsl::patch_mesh_wgsl_for_multiview;
use super::{
    GpuVertex, INSTANCE_ATTRS, InstanceData, LIGHTMAP_UV_ATTRS, MeshPipelineKey, SPOT_GOBO_BINDING,
    SPOT_GOBO_SAMPLER_BINDING, VERTEX_ATTRS, wgsl,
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
        MeshShadingProfile::Unlit
        | MeshShadingProfile::LeanTextured
        | MeshShadingProfile::LeanTranslucent
        | MeshShadingProfile::LeanTransmissive => LitPipelineLayoutKind::Standard,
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
    /// Lean translucent `StandardMaterial` shaders indexed by `if solid { 2 } else { coverage as usize }`.
    lean_translucent_shaders: [OnceLock<wgpu::ShaderModule>; 3],
    /// Lean refractive-transmission shaders indexed by `if solid { 2 } else { coverage as usize }`.
    lean_transmissive_shaders: [OnceLock<wgpu::ShaderModule>; 3],
    /// Minimal unlit shaders indexed by `if solid { 2 } else { coverage as usize }`.
    unlit_shaders: [OnceLock<wgpu::ShaderModule>; 3],
    /// Patched `VK_KHR_multiview` lit shader variants across all 7 [`MeshShadingProfile`]s
    /// (`6 + 6 + 2 + 3 + 3 + 3 + 3 = 26` slots), compiled at most once per process and shared
    /// across pipeline permutations and runtime MSAA sample-count switches.
    #[cfg(feature = "xr")]
    multiview_shaders: [OnceLock<wgpu::ShaderModule>; 26],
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

#[cfg(feature = "xr")]
const fn multiview_shader_slot(
    profile: MeshShadingProfile,
    solid: bool,
    coverage: bool,
    detail: bool,
) -> usize {
    let tri_slot = if solid { 2 } else { coverage as usize };
    match profile {
        MeshShadingProfile::FullPhysical => shader_index(solid, coverage, detail),
        MeshShadingProfile::CoatedSurface => 6 + shader_index(solid, coverage, detail),
        MeshShadingProfile::LeanUntextured => 12 + (solid as usize),
        MeshShadingProfile::LeanTextured => 14 + tri_slot,
        MeshShadingProfile::LeanTranslucent => 17 + tri_slot,
        MeshShadingProfile::LeanTransmissive => 20 + tri_slot,
        MeshShadingProfile::Unlit => 23 + tri_slot,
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
            lean_translucent_shaders: std::array::from_fn(|_| OnceLock::new()),
            lean_transmissive_shaders: std::array::from_fn(|_| OnceLock::new()),
            unlit_shaders: std::array::from_fn(|_| OnceLock::new()),
            #[cfg(feature = "xr")]
            multiview_shaders: std::array::from_fn(|_| OnceLock::new()),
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

    #[cfg(feature = "xr")]
    fn create_shader_source(
        &self,
        label: &str,
        src: String,
        multiview: bool,
    ) -> wgpu::ShaderModule {
        let src = if multiview {
            patch_mesh_wgsl_for_multiview(&src)
        } else {
            src
        };
        self.device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
    }

    #[cfg(feature = "xr")]
    fn multiview_shader(
        &self,
        profile: MeshShadingProfile,
        solid: bool,
        coverage: bool,
        detail: bool,
    ) -> &wgpu::ShaderModule {
        let slot = multiview_shader_slot(profile, solid, coverage, detail);
        self.multiview_shaders[slot].get_or_init(|| {
            let caps = self.shader_caps();
            let src = match profile {
                MeshShadingProfile::FullPhysical => {
                    wgsl::build_mesh_wgsl_mode_with(solid, coverage, detail, caps)
                }
                MeshShadingProfile::CoatedSurface => {
                    build_coated_surface_mesh_wgsl_with(solid, coverage, detail, caps)
                }
                MeshShadingProfile::LeanTextured => {
                    build_lean_textured_mesh_wgsl_with(solid, coverage, caps)
                }
                MeshShadingProfile::LeanTranslucent => {
                    build_lean_translucent_mesh_wgsl_with(solid, coverage, caps)
                }
                MeshShadingProfile::LeanTransmissive => {
                    build_lean_transmissive_mesh_wgsl_with(solid, coverage, caps)
                }
                MeshShadingProfile::LeanUntextured => {
                    build_lean_untextured_mesh_wgsl_with(solid, caps)
                }
                MeshShadingProfile::Unlit => build_unlit_mesh_wgsl(solid, coverage),
            };
            self.create_shader_source("relic-mesh-multiview-shader", src, true)
        })
    }

    fn monocular_shader(
        &self,
        profile: MeshShadingProfile,
        solid: bool,
        coverage: bool,
        detail: bool,
    ) -> &wgpu::ShaderModule {
        match profile {
            MeshShadingProfile::FullPhysical => self.shader(solid, coverage, detail),
            MeshShadingProfile::CoatedSurface => self.coated_shader(solid, coverage, detail),
            MeshShadingProfile::LeanTextured => self.lean_textured_shader(solid, coverage),
            MeshShadingProfile::LeanTranslucent => self.lean_translucent_shader(solid, coverage),
            MeshShadingProfile::LeanTransmissive => self.lean_transmissive_shader(solid, coverage),
            MeshShadingProfile::LeanUntextured => self.lean_untextured_shader(solid),
            MeshShadingProfile::Unlit => self.unlit_shader(solid, coverage),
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

    fn lean_translucent_shader(&self, solid: bool, coverage: bool) -> &wgpu::ShaderModule {
        let idx = if solid { 2 } else { usize::from(coverage) };
        self.lean_translucent_shaders[idx].get_or_init(|| {
            let src = build_lean_translucent_mesh_wgsl_with(solid, coverage, self.shader_caps());
            self.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("relic-mesh-lean-translucent-shader"),
                    source: wgpu::ShaderSource::Wgsl(src.into()),
                })
        })
    }

    fn lean_transmissive_shader(&self, solid: bool, coverage: bool) -> &wgpu::ShaderModule {
        let idx = if solid { 2 } else { usize::from(coverage) };
        self.lean_transmissive_shaders[idx].get_or_init(|| {
            let src = build_lean_transmissive_mesh_wgsl_with(solid, coverage, self.shader_caps());
            self.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("relic-mesh-lean-transmissive-shader"),
                    source: wgpu::ShaderSource::Wgsl(src.into()),
                })
        })
    }

    fn unlit_shader(&self, solid: bool, coverage: bool) -> &wgpu::ShaderModule {
        let idx = if solid { 2 } else { usize::from(coverage) };
        self.unlit_shaders[idx].get_or_init(|| {
            let src = build_unlit_mesh_wgsl(solid, coverage);
            self.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("relic-mesh-unlit-shader"),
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

const STANDARD_PIPELINE_SLOTS: usize = 4 * MeshPipelineKey::KEY_COUNT;
const SOLID_PIPELINE_SLOTS: usize = 8;
const COATED_BASE_SLOT: usize = STANDARD_PIPELINE_SLOTS + SOLID_PIPELINE_SLOTS;
const LEAN_TEXTURED_PIPELINE_SLOTS: usize = 2 * MeshPipelineKey::KEY_COUNT;
const LEAN_SOLID_PIPELINE_SLOTS: usize = 4;
const LEAN_SET_SLOTS: usize = LEAN_TEXTURED_PIPELINE_SLOTS + LEAN_SOLID_PIPELINE_SLOTS;
const LEAN_TEXTURED_BASE_SLOT: usize =
    COATED_BASE_SLOT + STANDARD_PIPELINE_SLOTS + SOLID_PIPELINE_SLOTS;
const LEAN_TRANSLUCENT_BASE_SLOT: usize = LEAN_TEXTURED_BASE_SLOT + LEAN_SET_SLOTS;
const LEAN_TRANSMISSIVE_BASE_SLOT: usize = LEAN_TRANSLUCENT_BASE_SLOT + LEAN_SET_SLOTS;
const UNLIT_BASE_SLOT: usize = LEAN_TRANSMISSIVE_BASE_SLOT + LEAN_SET_SLOTS;
const LEAN_UNTEXTURED_PIPELINE_SLOTS: usize = MeshPipelineKey::KEY_COUNT;
const LEAN_UNTEXTURED_BASE_SLOT: usize = UNLIT_BASE_SLOT + LEAN_SET_SLOTS;
const TOTAL_LIT_PIPELINE_SLOTS: usize =
    LEAN_UNTEXTURED_BASE_SLOT + LEAN_UNTEXTURED_PIPELINE_SLOTS + LEAN_SOLID_PIPELINE_SLOTS;

#[derive(Debug)]
struct LeanPipelineSet {
    standard: [OnceLock<wgpu::RenderPipeline>; LEAN_TEXTURED_PIPELINE_SLOTS],
    solid: [OnceLock<wgpu::RenderPipeline>; LEAN_SOLID_PIPELINE_SLOTS],
}

impl LeanPipelineSet {
    fn new() -> Self {
        Self {
            standard: std::array::from_fn(|_| OnceLock::new()),
            solid: std::array::from_fn(|_| OnceLock::new()),
        }
    }

    fn compiled_count(&self) -> usize {
        self.standard.iter().filter(|s| s.get().is_some()).count()
            + self.solid.iter().filter(|s| s.get().is_some()).count()
    }

    fn slot(base: usize, key: MeshPipelineKey, opaque: OpaqueColorMode, coverage: bool) -> usize {
        match opaque {
            OpaqueColorMode::Standard => {
                base + key.index() + (usize::from(coverage) * MeshPipelineKey::KEY_COUNT)
            }
            OpaqueColorMode::Solid => {
                base + LEAN_TEXTURED_PIPELINE_SLOTS
                    + SharedMeshPipelines::lean_solid_slot(key.double_sided, false)
            }
            OpaqueColorMode::SolidAfterPrepass => {
                base + LEAN_TEXTURED_PIPELINE_SLOTS
                    + SharedMeshPipelines::lean_solid_slot(key.double_sided, true)
            }
        }
    }

    fn has(&self, key: MeshPipelineKey, opaque: OpaqueColorMode, coverage: bool) -> bool {
        match opaque {
            OpaqueColorMode::Standard => self.standard
                [key.index() + (usize::from(coverage) * MeshPipelineKey::KEY_COUNT)]
                .get()
                .is_some(),
            OpaqueColorMode::Solid => self.solid
                [SharedMeshPipelines::lean_solid_slot(key.double_sided, false)]
            .get()
            .is_some(),
            OpaqueColorMode::SolidAfterPrepass => self.solid
                [SharedMeshPipelines::lean_solid_slot(key.double_sided, true)]
            .get()
            .is_some(),
        }
    }
}

#[derive(Debug)]
pub(crate) struct SharedMeshPipelines {
    resources: Arc<SharedMeshResources>,
    formats: TargetFormats,
    multiview_mask: Option<NonZeroU32>,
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
    /// Lean textured `StandardMaterial` pipelines (`coverage` × `KEY_COUNT` + solid).
    lean_textured: LeanPipelineSet,
    /// Lean translucent `StandardMaterial` pipelines (`coverage` × `KEY_COUNT` + solid).
    lean_translucent: LeanPipelineSet,
    /// Lean refractive-transmission pipelines (`coverage` × `KEY_COUNT` + solid).
    lean_transmissive: LeanPipelineSet,
    /// Minimal unlit pipelines (`coverage` × `KEY_COUNT` + solid).
    unlit: LeanPipelineSet,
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
        Self::with_resources_multiview(resources, formats, None)
    }

    pub(crate) fn with_resources_multiview(
        resources: Arc<SharedMeshResources>,
        formats: TargetFormats,
        multiview_mask: Option<NonZeroU32>,
    ) -> Self {
        Self {
            resources,
            formats,
            multiview_mask,
            pipelines: std::array::from_fn(|_| OnceLock::new()),
            solid_pipelines: std::array::from_fn(|_| OnceLock::new()),
            coated_pipelines: std::array::from_fn(|_| OnceLock::new()),
            coated_solid_pipelines: std::array::from_fn(|_| OnceLock::new()),
            lean_textured: LeanPipelineSet::new(),
            lean_translucent: LeanPipelineSet::new(),
            lean_transmissive: LeanPipelineSet::new(),
            unlit: LeanPipelineSet::new(),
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
            + self.lean_textured.compiled_count()
            + self.lean_translucent.compiled_count()
            + self.lean_transmissive.compiled_count()
            + self.unlit.compiled_count()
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
            MeshShadingProfile::LeanTextured => {
                LeanPipelineSet::slot(LEAN_TEXTURED_BASE_SLOT, key, mode.opaque, coverage)
            }
            MeshShadingProfile::LeanTranslucent => {
                LeanPipelineSet::slot(LEAN_TRANSLUCENT_BASE_SLOT, key, mode.opaque, coverage)
            }
            MeshShadingProfile::LeanTransmissive => {
                LeanPipelineSet::slot(LEAN_TRANSMISSIVE_BASE_SLOT, key, mode.opaque, coverage)
            }
            MeshShadingProfile::Unlit => {
                LeanPipelineSet::slot(UNLIT_BASE_SLOT, key, mode.opaque, coverage)
            }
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
            MeshShadingProfile::LeanTextured => self.lean_textured.has(key, mode.opaque, coverage),
            MeshShadingProfile::LeanTranslucent => {
                self.lean_translucent.has(key, mode.opaque, coverage)
            }
            MeshShadingProfile::LeanTransmissive => {
                self.lean_transmissive.has(key, mode.opaque, coverage)
            }
            MeshShadingProfile::Unlit => self.unlit.has(key, mode.opaque, coverage),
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
                        let (blend, multisample) = self.standard_blend_and_msaa(key, coverage);
                        self.build_lit_pipeline(
                            "relic-mesh-pipeline",
                            mode,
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
                        let (depth_write, compare, label) = Self::solid_depth_and_label(
                            after_prepass,
                            "relic-mesh-solid-pipeline",
                            "relic-mesh-solid-prepass-pipeline",
                        );
                        self.build_lit_pipeline(
                            label,
                            mode,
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
                        let (blend, multisample) = self.standard_blend_and_msaa(key, coverage);
                        self.build_lit_pipeline(
                            "relic-mesh-coated-pipeline",
                            mode,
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
                        let (depth_write, compare, label) = Self::solid_depth_and_label(
                            after_prepass,
                            "relic-mesh-coated-solid-pipeline",
                            "relic-mesh-coated-solid-prepass-pipeline",
                        );
                        self.build_lit_pipeline(
                            label,
                            mode,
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
            MeshShadingProfile::LeanTextured
            | MeshShadingProfile::LeanTranslucent
            | MeshShadingProfile::LeanTransmissive
            | MeshShadingProfile::Unlit => {
                let (set, label, solid_label, prepass_label) = match mode.profile {
                    MeshShadingProfile::LeanTextured => (
                        &self.lean_textured,
                        "relic-mesh-lean-textured-pipeline",
                        "relic-mesh-lean-textured-solid-pipeline",
                        "relic-mesh-lean-textured-solid-prepass-pipeline",
                    ),
                    MeshShadingProfile::LeanTranslucent => (
                        &self.lean_translucent,
                        "relic-mesh-lean-translucent-pipeline",
                        "relic-mesh-lean-translucent-solid-pipeline",
                        "relic-mesh-lean-translucent-solid-prepass-pipeline",
                    ),
                    MeshShadingProfile::LeanTransmissive => (
                        &self.lean_transmissive,
                        "relic-mesh-lean-transmissive-pipeline",
                        "relic-mesh-lean-transmissive-solid-pipeline",
                        "relic-mesh-lean-transmissive-solid-prepass-pipeline",
                    ),
                    _ => (
                        &self.unlit,
                        "relic-mesh-unlit-pipeline",
                        "relic-mesh-unlit-solid-pipeline",
                        "relic-mesh-unlit-solid-prepass-pipeline",
                    ),
                };
                match mode.opaque {
                    OpaqueColorMode::Standard => {
                        let idx =
                            key.index() + (usize::from(coverage) * MeshPipelineKey::KEY_COUNT);
                        set.standard[idx].get_or_init(|| {
                            let (blend, multisample) = self.standard_blend_and_msaa(key, coverage);
                            self.build_lit_pipeline(
                                label,
                                mode,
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
                        set.solid[idx].get_or_init(|| {
                            let (depth_write, compare, lbl) = Self::solid_depth_and_label(
                                after_prepass,
                                solid_label,
                                prepass_label,
                            );
                            self.build_lit_pipeline(
                                lbl,
                                mode,
                                false,
                                None,
                                self.formats.multisample(),
                                key.double_sided,
                                depth_write,
                                compare,
                            )
                        })
                    }
                }
            }
            MeshShadingProfile::LeanUntextured => match mode.opaque {
                OpaqueColorMode::Standard => {
                    let idx = key.index();
                    self.lean_untextured_pipelines[idx].get_or_init(|| {
                        self.build_lit_pipeline(
                            "relic-mesh-lean-untextured-pipeline",
                            mode,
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
                        let (depth_write, compare, label) = Self::solid_depth_and_label(
                            after_prepass,
                            "relic-mesh-lean-untextured-solid-pipeline",
                            "relic-mesh-lean-untextured-solid-prepass-pipeline",
                        );
                        self.build_lit_pipeline(
                            label,
                            mode,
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

    fn build_lit_pipeline(
        &self,
        label: &str,
        mode: MeshColorMode,
        detail: bool,
        blend: Option<wgpu::BlendState>,
        multisample: wgpu::MultisampleState,
        double_sided: bool,
        depth_write: bool,
        compare: wgpu::CompareFunction,
    ) -> wgpu::RenderPipeline {
        let profile = mode.profile;
        let solid = mode.opaque != OpaqueColorMode::Standard;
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
        let lean_translucent_buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &VERTEX_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<InstanceData>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &LEAN_TRANSLUCENT_INSTANCE_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: LIGHTMAP_UV_STRIDE,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &LIGHTMAP_UV_ATTRS,
            }),
        ];
        let lean_transmissive_buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &VERTEX_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<InstanceData>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &LEAN_TRANSMISSIVE_INSTANCE_ATTRS,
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
            MeshShadingProfile::Unlit => (&self.resources.layout, &untextured_buffers),
            MeshShadingProfile::LeanTextured => (&self.resources.layout, &lean_textured_buffers),
            MeshShadingProfile::LeanTranslucent => {
                (&self.resources.layout, &lean_translucent_buffers)
            }
            MeshShadingProfile::LeanTransmissive => {
                (&self.resources.layout, &lean_transmissive_buffers)
            }
            MeshShadingProfile::CoatedSurface => (detail_or_std, &coated_buffers),
            MeshShadingProfile::FullPhysical => (detail_or_std, &full_buffers),
        };
        let cull_mode = if double_sided {
            None
        } else {
            Some(wgpu::Face::Back)
        };
        let coverage = !solid && multisample.alpha_to_coverage_enabled;
        #[cfg(feature = "xr")]
        let module = if self.multiview_mask.is_some() {
            self.resources
                .multiview_shader(profile, solid, coverage, detail)
        } else {
            self.resources
                .monocular_shader(profile, solid, coverage, detail)
        };
        #[cfg(not(feature = "xr"))]
        let module = self
            .resources
            .monocular_shader(profile, solid, coverage, detail);
        self.resources
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers,
                },
                fragment: Some(wgpu::FragmentState {
                    module,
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
                multiview_mask: self.multiview_mask,
                cache: None,
            })
    }
}
