//! Shared PBR mesh bind-group layouts, fallback textures, dummy IBL/shadow resources, the area
//! light lookup table, and
//! on-demand pipeline caches shared across [`super::InstancedMeshPass`] batches (as well as
//! [`crate::SkinnedMeshPass`] and [`crate::VatMeshPass`] fallback resources).

#[path = "shared_pipelines.rs"]
mod shared_pipelines;
#[path = "shared_scene.rs"]
mod shared_scene;
#[path = "statics.rs"]
mod statics;
pub(crate) use shared_pipelines::SharedMeshPipelines;
pub(crate) use shared_scene::{
    ActiveMeshDrawState, MeshDrawEncoder, SceneBindGroupKey, SharedLitScene,
};
use statics::SharedMeshStatics;

use std::sync::{Arc, OnceLock};

use crate::area_light::brdf_ltc_lut_entry;
use crate::color_hook::{ColorHookBinding, HookShader};
use crate::context::uniform_entry;
use crate::ibl::sampled_cube_entry;
use crate::irradiance_volume::{IRRADIANCE_VOLUME_BINDING, irradiance_volume_entry};
use crate::light_clusters::{LIGHT_CLUSTER_BINDING, cluster_texture_entry};
use crate::texture::sampled_texture_entry;

use super::hair_eye_wgsl::{build_cornea_eye_mesh_wgsl_with, build_marschner_hair_mesh_wgsl_with};
use super::lean_wgsl::coated::{AreaLightLtc, build_coated_surface_mesh_wgsl_for};
use super::lean_wgsl::translucent::build_lean_translucent_mesh_wgsl_with;
use super::lean_wgsl::transmissive::build_lean_transmissive_mesh_wgsl_with;
use super::lean_wgsl::unlit::build_unlit_mesh_wgsl;
use super::lean_wgsl::{
    MeshShadingProfile, build_lean_textured_mesh_wgsl_for, build_lean_untextured_mesh_wgsl_for,
};
#[cfg(feature = "xr")]
use super::multiview_wgsl::patch_mesh_wgsl_for_multiview;
use super::{MeshPipelineKey, SPOT_GOBO_BINDING, SPOT_GOBO_SAMPLER_BINDING, wgsl};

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
    /// Whether the lit shaders have only the one-tap shadow filter (see [`Self::single_tap`]).
    single_tap_shadows: bool,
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
    /// (`6 + 6 + 2 + 3 + 3 + 3 + 3 + 6 + 6 = 38` slots), without and with area lights, compiled at
    /// most once per process.
    #[cfg(feature = "xr")]
    multiview_shaders: [OnceLock<wgpu::ShaderModule>; 2 * MULTIVIEW_SHADER_SLOTS],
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
const MULTIVIEW_SHADER_SLOTS: usize = 38;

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
        Self::with_layouts(
            statics,
            hook,
            false,
            scene_bgl,
            [lean_untextured_layout, layout, detail_layout],
        )
    }

    /// The same layouts and textures with lit shaders of their own, whose only shadow filter is
    /// that of [`crate::ShadowQuality::Low`].
    fn single_tap(&self) -> Self {
        Self::with_layouts(
            Arc::clone(&self.statics),
            self.hook.clone(),
            true,
            self.scene_bgl.clone(),
            [
                self.lean_untextured_layout.clone(),
                self.layout.clone(),
                self.detail_layout.clone(),
            ],
        )
    }

    fn with_layouts(
        statics: Arc<SharedMeshStatics>,
        hook: Option<ColorHookBinding>,
        single_tap_shadows: bool,
        scene_bgl: wgpu::BindGroupLayout,
        [lean_untextured_layout, layout, detail_layout]: [wgpu::PipelineLayout; 3],
    ) -> Self {
        Self {
            device: statics.device.clone(),
            statics,
            hook,
            single_tap_shadows,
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

    /// The module of a lit shader, with the shadow filters that this set has.
    fn lit_module(
        &self,
        label: &str,
        src: &str,
        patch: Option<&dyn Fn(&str) -> String>,
    ) -> wgpu::ShaderModule {
        let single = self
            .single_tap_shadows
            .then(|| super::shadow_wgsl::with_single_tap_shadows(src));
        let src = single.as_deref().unwrap_or(src);
        crate::shader_module::create(&self.device, label, src, self.hook_shader(), patch)
    }

    #[cfg(feature = "xr")]
    fn multiview_shader(
        &self,
        profile: MeshShadingProfile,
        solid: bool,
        coverage: bool,
        detail: bool,
        ltc: AreaLightLtc,
    ) -> &wgpu::ShaderModule {
        let area_lights = ltc.is_included();
        let slot = multiview_shader_slot(profile, solid, coverage, detail)
            + usize::from(area_lights) * MULTIVIEW_SHADER_SLOTS;
        self.multiview_shaders[slot].get_or_init(|| {
            let caps = self.shader_caps();
            let src = match profile {
                MeshShadingProfile::FullPhysical => {
                    wgsl::build_mesh_wgsl_mode_with(solid, coverage, detail, caps)
                }
                MeshShadingProfile::CoatedSurface => {
                    build_coated_surface_mesh_wgsl_for(solid, coverage, detail, caps, ltc)
                }
                MeshShadingProfile::MarschnerHair => {
                    build_marschner_hair_mesh_wgsl_with(solid, coverage, detail, caps)
                }
                MeshShadingProfile::CorneaEye => {
                    build_cornea_eye_mesh_wgsl_with(solid, coverage, detail, caps)
                }
                MeshShadingProfile::LeanTextured => {
                    build_lean_textured_mesh_wgsl_for(solid, coverage, caps, area_lights)
                }
                MeshShadingProfile::LeanTranslucent => {
                    build_lean_translucent_mesh_wgsl_with(solid, coverage, caps)
                }
                MeshShadingProfile::LeanTransmissive => {
                    build_lean_transmissive_mesh_wgsl_with(solid, coverage, caps)
                }
                MeshShadingProfile::LeanUntextured => {
                    build_lean_untextured_mesh_wgsl_for(solid, caps, area_lights)
                }
                MeshShadingProfile::Unlit => build_unlit_mesh_wgsl(solid, coverage),
            };
            self.lit_module(
                "relic-mesh-multiview-shader",
                &src,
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
            self.lit_module(label, &mesh_wgsl, None)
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
            self.lit_module(label, &src, None)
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
            self.lit_module("relic-mesh-marschner-hair-shader", &src, None)
        })
    }

    fn cornea_eye_shader(&self, solid: bool, coverage: bool, detail: bool) -> &wgpu::ShaderModule {
        self.cornea_eye_shaders[shader_index(solid, coverage, detail)].get_or_init(|| {
            let src = build_cornea_eye_mesh_wgsl_with(solid, coverage, detail, self.shader_caps());
            self.lit_module("relic-mesh-cornea-eye-shader", &src, None)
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
            self.lit_module(label, &src, None)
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
            self.lit_module(label, &src, None)
        })
    }

    fn lean_translucent_shader(&self, solid: bool, coverage: bool) -> &wgpu::ShaderModule {
        let idx = if solid { 2 } else { usize::from(coverage) };
        self.lean_translucent_shaders[idx].get_or_init(|| {
            let src = build_lean_translucent_mesh_wgsl_with(solid, coverage, self.shader_caps());
            self.lit_module("relic-mesh-lean-translucent-shader", &src, None)
        })
    }

    fn lean_transmissive_shader(&self, solid: bool, coverage: bool) -> &wgpu::ShaderModule {
        let idx = if solid { 2 } else { usize::from(coverage) };
        self.lean_transmissive_shaders[idx].get_or_init(|| {
            let src = build_lean_transmissive_mesh_wgsl_with(solid, coverage, self.shader_caps());
            self.lit_module("relic-mesh-lean-transmissive-shader", &src, None)
        })
    }

    fn unlit_shader(&self, solid: bool, coverage: bool) -> &wgpu::ShaderModule {
        let idx = if solid { 2 } else { usize::from(coverage) };
        self.unlit_shaders[idx].get_or_init(|| {
            let src = build_unlit_mesh_wgsl(solid, coverage);
            self.lit_module("relic-mesh-unlit-shader", &src, None)
        })
    }
}
