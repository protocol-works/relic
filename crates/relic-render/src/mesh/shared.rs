//! Shared PBR mesh bind-group layouts, fallback textures, dummy IBL/shadow resources, the area
//! light lookup table, and
//! on-demand pipeline caches shared across [`super::InstancedMeshPass`] batches (as well as
//! [`crate::SkinnedMeshPass`] and [`crate::VatMeshPass`] fallback resources).

#[path = "shared_scene.rs"]
mod shared_scene;
#[path = "statics.rs"]
mod statics;
pub(crate) use shared_scene::{
    ActiveMeshDrawState, MeshDrawEncoder, SceneBindGroupKey, SharedLitScene,
};
use statics::SharedMeshStatics;

use std::num::NonZeroU32;
use std::sync::{Arc, OnceLock};

use crate::area_light::brdf_ltc_lut_entry;
use crate::color_hook::{ColorHookBinding, HookShader};
use crate::context::{COVERAGE_BLEND, TargetFormats, color_target, uniform_entry};
use crate::ibl::sampled_cube_entry;
use crate::irradiance_volume::{IRRADIANCE_VOLUME_BINDING, irradiance_volume_entry};
use crate::light_clusters::{LIGHT_CLUSTER_BINDING, cluster_texture_entry};
use crate::texture::sampled_texture_entry;

use super::depth_wgsl::{DEPTH_INSTANCE_ATTRS, DEPTH_VERTEX_ATTRS, MeshColorMode, OpaqueColorMode};
use super::hair_eye_wgsl::{build_cornea_eye_mesh_wgsl_with, build_marschner_hair_mesh_wgsl_with};
#[cfg(feature = "xr")]
use super::lean_wgsl::coated::build_coated_surface_mesh_wgsl_with;
use super::lean_wgsl::coated::{
    AreaLightLtc, COATED_SURFACE_INSTANCE_ATTRS, build_coated_surface_mesh_wgsl_for,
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
    build_lean_textured_mesh_wgsl_for, build_lean_untextured_mesh_wgsl_for,
};
#[cfg(feature = "xr")]
use super::lean_wgsl::{build_lean_textured_mesh_wgsl_with, build_lean_untextured_mesh_wgsl_with};
use super::lightmap_uv::LIGHTMAP_UV_STRIDE;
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
        MeshShadingProfile::CoatedSurface
        | MeshShadingProfile::MarschnerHair
        | MeshShadingProfile::CorneaEye
        | MeshShadingProfile::FullPhysical => {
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
    /// What no colour hook changes; its fields and methods are read through this struct.
    statics: Arc<SharedMeshStatics>,
    /// The renderer's colour hook, which every lit shader is woven with.
    pub(crate) hook: Option<ColorHookBinding>,
    pub(crate) scene_bgl: wgpu::BindGroupLayout,
    /// `@group(0)`-only pipeline layout used by [`MeshShadingProfile::LeanUntextured`].
    lean_untextured_layout: wgpu::PipelineLayout,
    layout: wgpu::PipelineLayout,
    /// [`Self::layout`] plus [`SharedMeshStatics::detail_bgl`].
    detail_layout: wgpu::PipelineLayout,
    /// The full physical lit shader variants, indexed by [`shader_index`]: cutouts that discard
    /// or write coverage, and pure-solid opaque shaders with zero `discard`, each without and
    /// with detail.
    shaders: [OnceLock<wgpu::ShaderModule>; 6],
    /// Coated & micro-surface PBR shader variants (`MeshShadingProfile::CoatedSurface`), indexed
    /// by [`shader_index`].
    coated_shaders: [OnceLock<wgpu::ShaderModule>; 6],
    /// Pipeline-specialized Marschner / Chiang 2016 hair shaders (`MeshShadingProfile::MarschnerHair`).
    marschner_hair_shaders: [OnceLock<wgpu::ShaderModule>; 6],
    /// Pipeline-specialized Snell cornea/iris eye shaders (`MeshShadingProfile::CorneaEye`).
    cornea_eye_shaders: [OnceLock<wgpu::ShaderModule>; 6],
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
    /// Lazily-allocated LTC area-light shader variants for `CoatedSurface`, `LeanUntextured`, and
    /// `LeanTextured` (untouched when no area lights exist in the scene).
    ltc_shaders: OnceLock<Box<LtcMeshShaders>>,
    /// Patched `VK_KHR_multiview` lit shader variants across all 9 [`MeshShadingProfile`]s
    /// (`6 + 6 + 2 + 3 + 3 + 3 + 3 + 6 + 6 = 38` slots), compiled at most once per process.
    #[cfg(feature = "xr")]
    multiview_shaders: [OnceLock<wgpu::ShaderModule>; 38],
}

#[derive(Debug)]
struct LtcMeshShaders {
    coated: [OnceLock<wgpu::ShaderModule>; 6],
    lean_untextured: [OnceLock<wgpu::ShaderModule>; 2],
    lean_textured: [OnceLock<wgpu::ShaderModule>; 3],
}

impl LtcMeshShaders {
    fn new() -> Self {
        Self {
            coated: std::array::from_fn(|_| OnceLock::new()),
            lean_untextured: std::array::from_fn(|_| OnceLock::new()),
            lean_textured: std::array::from_fn(|_| OnceLock::new()),
        }
    }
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
        MeshShadingProfile::MarschnerHair => 26 + shader_index(solid, coverage, detail),
        MeshShadingProfile::CorneaEye => 32 + shader_index(solid, coverage, detail),
    }
}

impl std::ops::Deref for SharedMeshResources {
    type Target = SharedMeshStatics;

    fn deref(&self) -> &SharedMeshStatics {
        &self.statics
    }
}

impl SharedMeshResources {
    /// The hook for [`crate::shader_module::create`]: its block is part of the scene bind group.
    pub(crate) fn hook_shader(&self) -> Option<HookShader<'_>> {
        self.hook.as_ref().map(|hook| hook.shader(0))
    }

    #[inline]
    pub(crate) fn lean_untextured_pipeline_layout(&self) -> &wgpu::PipelineLayout {
        &self.lean_untextured_layout
    }

    #[inline]
    pub(crate) fn standard_pipeline_layout(&self) -> &wgpu::PipelineLayout {
        &self.layout
    }

    #[inline]
    pub(crate) fn pipeline_layout_for_detail(&self, detail: bool) -> &wgpu::PipelineLayout {
        if detail {
            &self.detail_layout
        } else {
            &self.layout
        }
    }

    pub(crate) fn new(device: &wgpu::Device) -> Self {
        Self::with_statics(Arc::new(SharedMeshStatics::new(device)), None)
    }

    /// The same fallback textures and one-time uploads with everything that depends on the colour
    /// hook made anew.
    pub(crate) fn rehooked(&self, hook: Option<ColorHookBinding>) -> Self {
        Self::with_statics(Arc::clone(&self.statics), hook)
    }

    fn with_statics(statics: Arc<SharedMeshStatics>, hook: Option<ColorHookBinding>) -> Self {
        let device = &statics.device.clone();
        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-mesh-scene-bgl"),
            entries: &ColorHookBinding::with_layout_entry(
                hook.as_ref(),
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
                    #[cfg(feature = "virtual-shadows")]
                    uniform_entry(
                        crate::virtual_shadows::VSM_UNIFORM_BINDING,
                        wgpu::ShaderStages::FRAGMENT,
                    ),
                ],
            ),
        });
        let lean_untextured_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("relic-mesh-lean-untextured-pl"),
                bind_group_layouts: &[Some(&scene_bgl)],
                immediate_size: 0,
            });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-mesh-pl"),
            bind_group_layouts: &[Some(&scene_bgl), Some(&statics.defaults.layout)],
            immediate_size: 0,
        });
        let detail_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-mesh-detail-pl"),
            bind_group_layouts: &[
                Some(&scene_bgl),
                Some(&statics.defaults.layout),
                Some(&statics.detail_bgl),
            ],
            immediate_size: 0,
        });
        Self {
            device: device.clone(),
            statics,
            hook,
            scene_bgl,
            lean_untextured_layout,
            layout,
            detail_layout,
            shaders: std::array::from_fn(|_| OnceLock::new()),
            coated_shaders: std::array::from_fn(|_| OnceLock::new()),
            marschner_hair_shaders: std::array::from_fn(|_| OnceLock::new()),
            cornea_eye_shaders: std::array::from_fn(|_| OnceLock::new()),
            lean_untextured_shaders: std::array::from_fn(|_| OnceLock::new()),
            lean_textured_shaders: std::array::from_fn(|_| OnceLock::new()),
            lean_translucent_shaders: std::array::from_fn(|_| OnceLock::new()),
            lean_transmissive_shaders: std::array::from_fn(|_| OnceLock::new()),
            unlit_shaders: std::array::from_fn(|_| OnceLock::new()),
            ltc_shaders: OnceLock::new(),
            #[cfg(feature = "xr")]
            multiview_shaders: std::array::from_fn(|_| OnceLock::new()),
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
            entries: &ColorHookBinding::with_entry(
                self.hook.as_ref(),
                &[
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
                        resource: wgpu::BindingResource::TextureView(
                            self.defaults.white_linear.view(),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: IRRADIANCE_VOLUME_BINDING,
                        resource: wgpu::BindingResource::TextureView(dummy_ibl.grab_view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: SPOT_GOBO_SAMPLER_BINDING,
                        resource: wgpu::BindingResource::Sampler(dummy_ibl.sampler()),
                    },
                    #[cfg(feature = "virtual-shadows")]
                    wgpu::BindGroupEntry {
                        binding: crate::virtual_shadows::VSM_UNIFORM_BINDING,
                        resource: self.dummy_vsm_buffer.as_entire_binding(),
                    },
                ],
            ),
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
                MeshShadingProfile::MarschnerHair => {
                    build_marschner_hair_mesh_wgsl_with(solid, coverage, detail, caps)
                }
                MeshShadingProfile::CorneaEye => {
                    build_cornea_eye_mesh_wgsl_with(solid, coverage, detail, caps)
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
            crate::shader_module::create(
                &self.device,
                "relic-mesh-multiview-shader",
                &src,
                self.hook_shader(),
                Some(&patch_mesh_wgsl_for_multiview),
            )
        })
    }

    fn monocular_shader(
        &self,
        profile: MeshShadingProfile,
        solid: bool,
        coverage: bool,
        detail: bool,
        ltc: AreaLightLtc,
    ) -> &wgpu::ShaderModule {
        let area_lights = ltc.is_included();
        match profile {
            MeshShadingProfile::FullPhysical => self.shader(solid, coverage, detail),
            MeshShadingProfile::CoatedSurface => self.coated_shader(solid, coverage, detail, ltc),
            MeshShadingProfile::MarschnerHair => {
                self.marschner_hair_shader(solid, coverage, detail)
            }
            MeshShadingProfile::CorneaEye => self.cornea_eye_shader(solid, coverage, detail),
            MeshShadingProfile::LeanTextured => {
                self.lean_textured_shader(solid, coverage, area_lights)
            }
            MeshShadingProfile::LeanTranslucent => self.lean_translucent_shader(solid, coverage),
            MeshShadingProfile::LeanTransmissive => self.lean_transmissive_shader(solid, coverage),
            MeshShadingProfile::LeanUntextured => self.lean_untextured_shader(solid, area_lights),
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
            crate::shader_module::create(&self.device, label, &mesh_wgsl, self.hook_shader(), None)
        })
    }

    fn coated_shader(
        &self,
        solid: bool,
        coverage: bool,
        detail: bool,
        ltc: AreaLightLtc,
    ) -> &wgpu::ShaderModule {
        let label = match (solid, coverage, detail) {
            (false, false, false) => "relic-mesh-coated-shader",
            (false, true, false) => "relic-mesh-coated-coverage-shader",
            (false, false, true) => "relic-mesh-coated-detail-shader",
            (false, true, true) => "relic-mesh-coated-coverage-detail-shader",
            (true, _, false) => "relic-mesh-coated-solid-shader",
            (true, _, true) => "relic-mesh-coated-solid-detail-shader",
        };
        let slots = if ltc.is_included() {
            &self
                .ltc_shaders
                .get_or_init(|| Box::new(LtcMeshShaders::new()))
                .coated
        } else {
            &self.coated_shaders
        };
        slots[shader_index(solid, coverage, detail)].get_or_init(|| {
            let src = build_coated_surface_mesh_wgsl_for(
                solid,
                coverage,
                detail,
                self.shader_caps(),
                ltc,
            );
            crate::shader_module::create(&self.device, label, &src, self.hook_shader(), None)
        })
    }

    fn marschner_hair_shader(
        &self,
        solid: bool,
        coverage: bool,
        detail: bool,
    ) -> &wgpu::ShaderModule {
        self.marschner_hair_shaders[shader_index(solid, coverage, detail)].get_or_init(|| {
            let src =
                build_marschner_hair_mesh_wgsl_with(solid, coverage, detail, self.shader_caps());
            crate::shader_module::create(
                &self.device,
                "relic-mesh-marschner-hair-shader",
                &src,
                self.hook_shader(),
                None,
            )
        })
    }

    fn cornea_eye_shader(&self, solid: bool, coverage: bool, detail: bool) -> &wgpu::ShaderModule {
        self.cornea_eye_shaders[shader_index(solid, coverage, detail)].get_or_init(|| {
            let src = build_cornea_eye_mesh_wgsl_with(solid, coverage, detail, self.shader_caps());
            crate::shader_module::create(
                &self.device,
                "relic-mesh-cornea-eye-shader",
                &src,
                self.hook_shader(),
                None,
            )
        })
    }

    fn lean_untextured_shader(&self, solid: bool, area_lights: bool) -> &wgpu::ShaderModule {
        let label = if solid {
            "relic-mesh-lean-untextured-solid-shader"
        } else {
            "relic-mesh-lean-untextured-shader"
        };
        let slots = if area_lights {
            &self
                .ltc_shaders
                .get_or_init(|| Box::new(LtcMeshShaders::new()))
                .lean_untextured
        } else {
            &self.lean_untextured_shaders
        };
        slots[usize::from(solid)].get_or_init(|| {
            let src = build_lean_untextured_mesh_wgsl_for(solid, self.shader_caps(), area_lights);
            crate::shader_module::create(&self.device, label, &src, self.hook_shader(), None)
        })
    }

    fn lean_textured_shader(
        &self,
        solid: bool,
        coverage: bool,
        area_lights: bool,
    ) -> &wgpu::ShaderModule {
        let (idx, label) = if solid {
            (2, "relic-mesh-lean-textured-solid-shader")
        } else if coverage {
            (1, "relic-mesh-lean-textured-coverage-shader")
        } else {
            (0, "relic-mesh-lean-textured-shader")
        };
        let slots = if area_lights {
            &self
                .ltc_shaders
                .get_or_init(|| Box::new(LtcMeshShaders::new()))
                .lean_textured
        } else {
            &self.lean_textured_shaders
        };
        slots[idx].get_or_init(|| {
            let src =
                build_lean_textured_mesh_wgsl_for(solid, coverage, self.shader_caps(), area_lights);
            crate::shader_module::create(&self.device, label, &src, self.hook_shader(), None)
        })
    }

    fn lean_translucent_shader(&self, solid: bool, coverage: bool) -> &wgpu::ShaderModule {
        let idx = if solid { 2 } else { usize::from(coverage) };
        self.lean_translucent_shaders[idx].get_or_init(|| {
            let src = build_lean_translucent_mesh_wgsl_with(solid, coverage, self.shader_caps());
            crate::shader_module::create(
                &self.device,
                "relic-mesh-lean-translucent-shader",
                &src,
                self.hook_shader(),
                None,
            )
        })
    }

    fn lean_transmissive_shader(&self, solid: bool, coverage: bool) -> &wgpu::ShaderModule {
        let idx = if solid { 2 } else { usize::from(coverage) };
        self.lean_transmissive_shaders[idx].get_or_init(|| {
            let src = build_lean_transmissive_mesh_wgsl_with(solid, coverage, self.shader_caps());
            crate::shader_module::create(
                &self.device,
                "relic-mesh-lean-transmissive-shader",
                &src,
                self.hook_shader(),
                None,
            )
        })
    }

    fn unlit_shader(&self, solid: bool, coverage: bool) -> &wgpu::ShaderModule {
        let idx = if solid { 2 } else { usize::from(coverage) };
        self.unlit_shaders[idx].get_or_init(|| {
            let src = build_unlit_mesh_wgsl(solid, coverage);
            crate::shader_module::create(
                &self.device,
                "relic-mesh-unlit-shader",
                &src,
                self.hook_shader(),
                None,
            )
        })
    }
}

const STANDARD_PIPELINE_SLOTS: usize = 4 * MeshPipelineKey::KEY_COUNT;
const SOLID_PIPELINE_SLOTS: usize = 12;
const DETAIL_SET_SLOTS: usize = STANDARD_PIPELINE_SLOTS + SOLID_PIPELINE_SLOTS;
const COATED_BASE_SLOT: usize = DETAIL_SET_SLOTS;
const MARSCHNER_HAIR_BASE_SLOT: usize = COATED_BASE_SLOT + DETAIL_SET_SLOTS;
const CORNEA_EYE_BASE_SLOT: usize = MARSCHNER_HAIR_BASE_SLOT + DETAIL_SET_SLOTS;
const LEAN_TEXTURED_PIPELINE_SLOTS: usize = 2 * MeshPipelineKey::KEY_COUNT;
const LEAN_SOLID_PIPELINE_SLOTS: usize = 6;
const LEAN_SET_SLOTS: usize = LEAN_TEXTURED_PIPELINE_SLOTS + LEAN_SOLID_PIPELINE_SLOTS;
const LEAN_TEXTURED_BASE_SLOT: usize = CORNEA_EYE_BASE_SLOT + DETAIL_SET_SLOTS;
const LEAN_TRANSLUCENT_BASE_SLOT: usize = LEAN_TEXTURED_BASE_SLOT + LEAN_SET_SLOTS;
const LEAN_TRANSMISSIVE_BASE_SLOT: usize = LEAN_TRANSLUCENT_BASE_SLOT + LEAN_SET_SLOTS;
const UNLIT_BASE_SLOT: usize = LEAN_TRANSMISSIVE_BASE_SLOT + LEAN_SET_SLOTS;
const LEAN_UNTEXTURED_PIPELINE_SLOTS: usize = MeshPipelineKey::KEY_COUNT;
const LEAN_UNTEXTURED_BASE_SLOT: usize = UNLIT_BASE_SLOT + LEAN_SET_SLOTS;
const TOTAL_LIT_PIPELINE_SLOTS: usize =
    LEAN_UNTEXTURED_BASE_SLOT + LEAN_UNTEXTURED_PIPELINE_SLOTS + LEAN_SOLID_PIPELINE_SLOTS;

#[derive(Debug)]
struct DetailPipelineSet {
    standard: [OnceLock<wgpu::RenderPipeline>; STANDARD_PIPELINE_SLOTS],
    solid: [OnceLock<wgpu::RenderPipeline>; SOLID_PIPELINE_SLOTS],
}

impl DetailPipelineSet {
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
                base + key.index()
                    + shader_index(false, coverage, key.surface_detail) * MeshPipelineKey::KEY_COUNT
            }
            solid => base + STANDARD_PIPELINE_SLOTS + SharedMeshPipelines::solid_slot(key, solid),
        }
    }

    fn has(&self, key: MeshPipelineKey, opaque: OpaqueColorMode, coverage: bool) -> bool {
        match opaque {
            OpaqueColorMode::Standard => self.standard[key.index()
                + shader_index(false, coverage, key.surface_detail) * MeshPipelineKey::KEY_COUNT]
                .get()
                .is_some(),
            solid => self.solid[SharedMeshPipelines::solid_slot(key, solid)]
                .get()
                .is_some(),
        }
    }
}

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
            solid => {
                base + LEAN_TEXTURED_PIPELINE_SLOTS
                    + SharedMeshPipelines::lean_solid_slot(key.double_sided, solid)
            }
        }
    }

    fn has(&self, key: MeshPipelineKey, opaque: OpaqueColorMode, coverage: bool) -> bool {
        match opaque {
            OpaqueColorMode::Standard => self.standard
                [key.index() + (usize::from(coverage) * MeshPipelineKey::KEY_COUNT)]
                .get()
                .is_some(),
            solid => self.solid[SharedMeshPipelines::lean_solid_slot(key.double_sided, solid)]
                .get()
                .is_some(),
        }
    }
}

#[derive(Debug)]
struct LtcMeshPipelines {
    coated_pipelines: [OnceLock<wgpu::RenderPipeline>; STANDARD_PIPELINE_SLOTS],
    coated_solid_pipelines: [OnceLock<wgpu::RenderPipeline>; SOLID_PIPELINE_SLOTS],
    lean_textured: LeanPipelineSet,
    lean_untextured_pipelines: [OnceLock<wgpu::RenderPipeline>; LEAN_UNTEXTURED_PIPELINE_SLOTS],
    lean_untextured_solid_pipelines: [OnceLock<wgpu::RenderPipeline>; LEAN_SOLID_PIPELINE_SLOTS],
}

impl LtcMeshPipelines {
    fn new() -> Self {
        Self {
            coated_pipelines: std::array::from_fn(|_| OnceLock::new()),
            coated_solid_pipelines: std::array::from_fn(|_| OnceLock::new()),
            lean_textured: LeanPipelineSet::new(),
            lean_untextured_pipelines: std::array::from_fn(|_| OnceLock::new()),
            lean_untextured_solid_pipelines: std::array::from_fn(|_| OnceLock::new()),
        }
    }

    fn compiled_count(&self) -> usize {
        let count = |slots: &[OnceLock<wgpu::RenderPipeline>]| -> usize {
            slots.iter().filter(|s| s.get().is_some()).count()
        };
        count(&self.coated_pipelines)
            + count(&self.coated_solid_pipelines)
            + self.lean_textured.compiled_count()
            + count(&self.lean_untextured_pipelines)
            + count(&self.lean_untextured_solid_pipelines)
    }
}

#[inline]
const fn uses_ltc_split(mode: MeshColorMode) -> bool {
    mode.area_lights
        && matches!(
            mode.profile,
            MeshShadingProfile::CoatedSurface
                | MeshShadingProfile::LeanTextured
                | MeshShadingProfile::LeanUntextured
        )
}

#[derive(Debug)]
pub(crate) struct SharedMeshPipelines {
    resources: Arc<SharedMeshResources>,
    pipeline_cache: Option<wgpu::PipelineCache>,
    formats: TargetFormats,
    multiview_mask: Option<NonZeroU32>,
    /// Full-physical (cutout / coverage / translucent) pipelines: one per
    /// [`MeshPipelineKey::index`], repeated per non-solid lit shader variant.
    pipelines: [OnceLock<wgpu::RenderPipeline>; STANDARD_PIPELINE_SLOTS],
    /// Pure-solid (`no discard`) opaque color pipelines for [`OpaqueColorMode::Solid`] (`Less`,
    /// depth-write on) and [`OpaqueColorMode::SolidAfterPrepass`] (`Equal`, depth-write off),
    /// and blended ones for [`OpaqueColorMode::Blended`] (`LessEqual`, depth-write on),
    /// indexed by `(mode << 2) | (detail << 1) | double_sided`.
    solid_pipelines: [OnceLock<wgpu::RenderPipeline>; SOLID_PIPELINE_SLOTS],
    /// `CoatedSurface` non-solid pipelines (`coverage × detail × KEY_COUNT`).
    coated_pipelines: [OnceLock<wgpu::RenderPipeline>; STANDARD_PIPELINE_SLOTS],
    /// `CoatedSurface` solid pipelines (`(mode << 2) | (detail << 1) | double_sided`).
    coated_solid_pipelines: [OnceLock<wgpu::RenderPipeline>; SOLID_PIPELINE_SLOTS],
    /// Pipeline-specialized Marschner hair pipelines (`MeshShadingProfile::MarschnerHair`).
    marschner_hair: DetailPipelineSet,
    /// Pipeline-specialized Snell cornea/iris eye pipelines (`MeshShadingProfile::CorneaEye`).
    cornea_eye: DetailPipelineSet,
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
    /// Lean untextured `StandardMaterial` solid pipelines (`(mode << 1) | double_sided`).
    lean_untextured_solid_pipelines: [OnceLock<wgpu::RenderPipeline>; LEAN_SOLID_PIPELINE_SLOTS],
    /// Lazily-initialized LTC area-light pipelines for `CoatedSurface`, `LeanTextured`, and
    /// `LeanUntextured`.
    ltc_pipelines: OnceLock<Box<LtcMeshPipelines>>,
    /// Vertex-only camera depth pre-pass pipelines (`fragment: None`, `CompareFunction::Less`),
    /// indexed by `double_sided as usize`.
    depth_pipelines: [OnceLock<wgpu::RenderPipeline>; 2],
}

impl SharedMeshPipelines {
    #[cfg(test)]
    pub(crate) fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        Self::new_with_cache(device, formats, None)
    }

    pub(crate) fn new_with_cache(
        device: &wgpu::Device,
        formats: TargetFormats,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        Self::with_resources_multiview_and_cache(
            Arc::new(SharedMeshResources::new(device)),
            formats,
            None,
            cache,
        )
    }

    #[cfg(test)]
    pub(crate) fn with_resources_multiview(
        resources: Arc<SharedMeshResources>,
        formats: TargetFormats,
        multiview_mask: Option<NonZeroU32>,
    ) -> Self {
        Self::with_resources_multiview_and_cache(resources, formats, multiview_mask, None)
    }

    pub(crate) fn with_resources_multiview_and_cache(
        resources: Arc<SharedMeshResources>,
        formats: TargetFormats,
        multiview_mask: Option<NonZeroU32>,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        Self {
            resources,
            pipeline_cache: cache.cloned(),
            formats,
            multiview_mask,
            pipelines: std::array::from_fn(|_| OnceLock::new()),
            solid_pipelines: std::array::from_fn(|_| OnceLock::new()),
            coated_pipelines: std::array::from_fn(|_| OnceLock::new()),
            coated_solid_pipelines: std::array::from_fn(|_| OnceLock::new()),
            marschner_hair: DetailPipelineSet::new(),
            cornea_eye: DetailPipelineSet::new(),
            lean_textured: LeanPipelineSet::new(),
            lean_translucent: LeanPipelineSet::new(),
            lean_transmissive: LeanPipelineSet::new(),
            unlit: LeanPipelineSet::new(),
            lean_untextured_pipelines: std::array::from_fn(|_| OnceLock::new()),
            lean_untextured_solid_pipelines: std::array::from_fn(|_| OnceLock::new()),
            ltc_pipelines: OnceLock::new(),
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
            + self.marschner_hair.compiled_count()
            + self.cornea_eye.compiled_count()
            + self.lean_textured.compiled_count()
            + self.lean_translucent.compiled_count()
            + self.lean_transmissive.compiled_count()
            + self.unlit.compiled_count()
            + count(&self.lean_untextured_pipelines)
            + count(&self.lean_untextured_solid_pipelines)
            + self.ltc_pipelines.get().map_or(0, |l| l.compiled_count())
            + count(&self.depth_pipelines)
    }

    #[inline]
    const fn solid_slot(key: MeshPipelineKey, mode: OpaqueColorMode) -> usize {
        (mode.solid_index() << 2)
            | ((key.surface_detail as usize) << 1)
            | (key.double_sided as usize)
    }

    #[inline]
    const fn lean_solid_slot(double_sided: bool, mode: OpaqueColorMode) -> usize {
        (mode.solid_index() << 1) | (double_sided as usize)
    }

    #[inline]
    pub(crate) fn pipeline_slot_for_mode(
        &self,
        key: MeshPipelineKey,
        mode: MeshColorMode,
    ) -> usize {
        let coverage = key.covers(self.formats.samples);
        let ltc_offset = if uses_ltc_split(mode) {
            TOTAL_LIT_PIPELINE_SLOTS + 2
        } else {
            0
        };
        ltc_offset
            + match mode.profile {
                MeshShadingProfile::FullPhysical => match mode.opaque {
                    OpaqueColorMode::Standard => {
                        let detail = key.surface_detail;
                        key.index()
                            + shader_index(false, coverage, detail) * MeshPipelineKey::KEY_COUNT
                    }
                    solid => STANDARD_PIPELINE_SLOTS + Self::solid_slot(key, solid),
                },
                MeshShadingProfile::CoatedSurface => match mode.opaque {
                    OpaqueColorMode::Standard => {
                        let detail = key.surface_detail;
                        COATED_BASE_SLOT
                            + key.index()
                            + shader_index(false, coverage, detail) * MeshPipelineKey::KEY_COUNT
                    }
                    solid => {
                        COATED_BASE_SLOT + STANDARD_PIPELINE_SLOTS + Self::solid_slot(key, solid)
                    }
                },
                MeshShadingProfile::MarschnerHair => {
                    DetailPipelineSet::slot(MARSCHNER_HAIR_BASE_SLOT, key, mode.opaque, coverage)
                }
                MeshShadingProfile::CorneaEye => {
                    DetailPipelineSet::slot(CORNEA_EYE_BASE_SLOT, key, mode.opaque, coverage)
                }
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
                    solid => {
                        LEAN_UNTEXTURED_BASE_SLOT
                            + LEAN_UNTEXTURED_PIPELINE_SLOTS
                            + Self::lean_solid_slot(key.double_sided, solid)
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
        if uses_ltc_split(mode) {
            let Some(ltc) = self.ltc_pipelines.get() else {
                return false;
            };
            return match mode.profile {
                MeshShadingProfile::CoatedSurface => match mode.opaque {
                    OpaqueColorMode::Standard => {
                        let slot = key.index()
                            + shader_index(false, coverage, key.surface_detail)
                                * MeshPipelineKey::KEY_COUNT;
                        ltc.coated_pipelines[slot].get().is_some()
                    }
                    solid => ltc.coated_solid_pipelines[Self::solid_slot(key, solid)]
                        .get()
                        .is_some(),
                },
                MeshShadingProfile::LeanTextured => {
                    ltc.lean_textured.has(key, mode.opaque, coverage)
                }
                MeshShadingProfile::LeanUntextured => match mode.opaque {
                    OpaqueColorMode::Standard => {
                        ltc.lean_untextured_pipelines[key.index()].get().is_some()
                    }
                    solid => ltc.lean_untextured_solid_pipelines
                        [Self::lean_solid_slot(key.double_sided, solid)]
                    .get()
                    .is_some(),
                },
                _ => false,
            };
        }
        match mode.profile {
            MeshShadingProfile::FullPhysical => match mode.opaque {
                OpaqueColorMode::Standard => {
                    let slot = key.index()
                        + shader_index(false, coverage, key.surface_detail)
                            * MeshPipelineKey::KEY_COUNT;
                    self.pipelines[slot].get().is_some()
                }
                solid => self.solid_pipelines[Self::solid_slot(key, solid)]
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
                solid => self.coated_solid_pipelines[Self::solid_slot(key, solid)]
                    .get()
                    .is_some(),
            },
            MeshShadingProfile::MarschnerHair => {
                self.marschner_hair.has(key, mode.opaque, coverage)
            }
            MeshShadingProfile::CorneaEye => self.cornea_eye.has(key, mode.opaque, coverage),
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
                solid => self.lean_untextured_solid_pipelines
                    [Self::lean_solid_slot(key.double_sided, solid)]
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
            let _trace = crate::perf_trace::scope(
                crate::perf_trace::TraceCategory::PipelineCompile,
                if double_sided {
                    "mesh-depth-double"
                } else {
                    "mesh-depth-single"
                },
            );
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
                    cache: self.pipeline_cache.as_ref(),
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
        mode: OpaqueColorMode,
        solid_label: &'static str,
        prepass_label: &'static str,
    ) -> (bool, wgpu::CompareFunction, &'static str) {
        match mode {
            OpaqueColorMode::SolidAfterPrepass => {
                (false, wgpu::CompareFunction::Equal, prepass_label)
            }
            OpaqueColorMode::Blended => (
                true,
                wgpu::CompareFunction::LessEqual,
                "relic-mesh-blended-pipeline",
            ),
            OpaqueColorMode::Standard | OpaqueColorMode::Solid => {
                (true, wgpu::CompareFunction::Less, solid_label)
            }
        }
    }

    #[inline]
    fn solid_blend(key: MeshPipelineKey, mode: OpaqueColorMode) -> Option<wgpu::BlendState> {
        (mode == OpaqueColorMode::Blended)
            .then(|| key.blend.to_blend_state())
            .flatten()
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
                solid => {
                    let detail = key.surface_detail;
                    let idx = Self::solid_slot(key, solid);
                    self.solid_pipelines[idx].get_or_init(|| {
                        let (depth_write, compare, label) = Self::solid_depth_and_label(
                            solid,
                            "relic-mesh-solid-pipeline",
                            "relic-mesh-solid-prepass-pipeline",
                        );
                        self.build_lit_pipeline(
                            label,
                            mode,
                            detail,
                            Self::solid_blend(key, solid),
                            self.formats.multisample(),
                            key.double_sided,
                            depth_write,
                            compare,
                        )
                    })
                }
            },
            MeshShadingProfile::CoatedSurface => {
                let (coated_pipes, coated_solid_pipes) = if mode.area_lights {
                    let ltc = self
                        .ltc_pipelines
                        .get_or_init(|| Box::new(LtcMeshPipelines::new()));
                    (&ltc.coated_pipelines, &ltc.coated_solid_pipelines)
                } else {
                    (&self.coated_pipelines, &self.coated_solid_pipelines)
                };
                match mode.opaque {
                    OpaqueColorMode::Standard => {
                        let detail = key.surface_detail;
                        let idx = key.index()
                            + shader_index(false, coverage, detail) * MeshPipelineKey::KEY_COUNT;
                        coated_pipes[idx].get_or_init(|| {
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
                    solid => {
                        let detail = key.surface_detail;
                        let idx = Self::solid_slot(key, solid);
                        coated_solid_pipes[idx].get_or_init(|| {
                            let (depth_write, compare, label) = Self::solid_depth_and_label(
                                solid,
                                "relic-mesh-coated-solid-pipeline",
                                "relic-mesh-coated-solid-prepass-pipeline",
                            );
                            self.build_lit_pipeline(
                                label,
                                mode,
                                detail,
                                Self::solid_blend(key, solid),
                                self.formats.multisample(),
                                key.double_sided,
                                depth_write,
                                compare,
                            )
                        })
                    }
                }
            }
            MeshShadingProfile::MarschnerHair | MeshShadingProfile::CorneaEye => {
                let (set, label, solid_label, prepass_label) = match mode.profile {
                    MeshShadingProfile::MarschnerHair => (
                        &self.marschner_hair,
                        "relic-mesh-marschner-hair-pipeline",
                        "relic-mesh-marschner-hair-solid-pipeline",
                        "relic-mesh-marschner-hair-solid-prepass-pipeline",
                    ),
                    _ => (
                        &self.cornea_eye,
                        "relic-mesh-cornea-eye-pipeline",
                        "relic-mesh-cornea-eye-solid-pipeline",
                        "relic-mesh-cornea-eye-solid-prepass-pipeline",
                    ),
                };
                let detail = key.surface_detail;
                match mode.opaque {
                    OpaqueColorMode::Standard => {
                        let idx = key.index()
                            + shader_index(false, coverage, detail) * MeshPipelineKey::KEY_COUNT;
                        set.standard[idx].get_or_init(|| {
                            let (blend, multisample) = self.standard_blend_and_msaa(key, coverage);
                            self.build_lit_pipeline(
                                label,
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
                    solid => {
                        let idx = Self::solid_slot(key, solid);
                        set.solid[idx].get_or_init(|| {
                            let (depth_write, compare, lbl) =
                                Self::solid_depth_and_label(solid, solid_label, prepass_label);
                            self.build_lit_pipeline(
                                lbl,
                                mode,
                                detail,
                                Self::solid_blend(key, solid),
                                self.formats.multisample(),
                                key.double_sided,
                                depth_write,
                                compare,
                            )
                        })
                    }
                }
            }
            MeshShadingProfile::LeanTextured
            | MeshShadingProfile::LeanTranslucent
            | MeshShadingProfile::LeanTransmissive
            | MeshShadingProfile::Unlit => {
                let (set, label, solid_label, prepass_label) = match mode.profile {
                    MeshShadingProfile::LeanTextured => (
                        if mode.area_lights {
                            &self
                                .ltc_pipelines
                                .get_or_init(|| Box::new(LtcMeshPipelines::new()))
                                .lean_textured
                        } else {
                            &self.lean_textured
                        },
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
                    solid => {
                        let idx = Self::lean_solid_slot(key.double_sided, solid);
                        set.solid[idx].get_or_init(|| {
                            let (depth_write, compare, lbl) =
                                Self::solid_depth_and_label(solid, solid_label, prepass_label);
                            self.build_lit_pipeline(
                                lbl,
                                mode,
                                false,
                                Self::solid_blend(key, solid),
                                self.formats.multisample(),
                                key.double_sided,
                                depth_write,
                                compare,
                            )
                        })
                    }
                }
            }
            MeshShadingProfile::LeanUntextured => {
                let (std_pipes, solid_pipes) = if mode.area_lights {
                    let ltc = self
                        .ltc_pipelines
                        .get_or_init(|| Box::new(LtcMeshPipelines::new()));
                    (
                        &ltc.lean_untextured_pipelines,
                        &ltc.lean_untextured_solid_pipelines,
                    )
                } else {
                    (
                        &self.lean_untextured_pipelines,
                        &self.lean_untextured_solid_pipelines,
                    )
                };
                match mode.opaque {
                    OpaqueColorMode::Standard => {
                        let idx = key.index();
                        std_pipes[idx].get_or_init(|| {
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
                    solid => {
                        let idx = Self::lean_solid_slot(key.double_sided, solid);
                        solid_pipes[idx].get_or_init(|| {
                            let (depth_write, compare, label) = Self::solid_depth_and_label(
                                solid,
                                "relic-mesh-lean-untextured-solid-pipeline",
                                "relic-mesh-lean-untextured-solid-prepass-pipeline",
                            );
                            self.build_lit_pipeline(
                                label,
                                mode,
                                false,
                                Self::solid_blend(key, solid),
                                self.formats.multisample(),
                                key.double_sided,
                                depth_write,
                                compare,
                            )
                        })
                    }
                }
            }
        }
    }

    /// Creates every lit shader variant, and one pipeline of each profile.
    #[cfg(test)]
    pub(crate) fn compile_every_shader(&self) {
        use MeshShadingProfile as Profile;
        for profile in [
            Profile::FullPhysical,
            Profile::MarschnerHair,
            Profile::CorneaEye,
            Profile::CoatedSurface,
            Profile::LeanTranslucent,
            Profile::LeanTransmissive,
            Profile::LeanTextured,
            Profile::LeanUntextured,
            Profile::Unlit,
        ] {
            for variant in 0..8 {
                let [solid, coverage, detail] = [1, 2, 4].map(|bit| variant & bit != 0);
                #[cfg(feature = "xr")]
                if self.multiview_mask.is_some() {
                    self.resources
                        .multiview_shader(profile, solid, coverage, detail);
                    continue;
                }
                self.resources.monocular_shader(
                    profile,
                    solid,
                    coverage,
                    detail,
                    AreaLightLtc::Excluded,
                );
                self.resources.monocular_shader(
                    profile,
                    solid,
                    coverage,
                    detail,
                    AreaLightLtc::Included,
                );
            }
            let mode = MeshColorMode::new(OpaqueColorMode::Solid, profile);
            self.pipeline_for_mode(MeshPipelineKey::OPAQUE, mode);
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
        let _trace = crate::perf_trace::scope(
            crate::perf_trace::TraceCategory::PipelineCompile,
            label.to_owned(),
        );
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
            MeshShadingProfile::MarschnerHair
            | MeshShadingProfile::CorneaEye
            | MeshShadingProfile::FullPhysical => (detail_or_std, &full_buffers),
        };
        let cull_mode = if double_sided {
            None
        } else {
            Some(wgpu::Face::Back)
        };
        let coverage = !solid && multisample.alpha_to_coverage_enabled;
        let ltc = AreaLightLtc::from_bool(mode.area_lights);
        #[cfg(feature = "xr")]
        let module = if self.multiview_mask.is_some() {
            self.resources
                .multiview_shader(profile, solid, coverage, detail)
        } else {
            self.resources
                .monocular_shader(profile, solid, coverage, detail, ltc)
        };
        #[cfg(not(feature = "xr"))]
        let module = self
            .resources
            .monocular_shader(profile, solid, coverage, detail, ltc);
        self.formats.create_pipeline(
            &self.resources.device,
            &wgpu::RenderPipelineDescriptor {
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
                cache: self.pipeline_cache.as_ref(),
            },
        )
    }
}
