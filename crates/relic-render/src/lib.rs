//! # relic-render
//!
//! Portable [`wgpu`] passes and high-level [`Renderer`] for
//! [Relic](https://github.com/protocol-works/relic) 3D scenes. Every pass requires only
//! [`wgpu::Features::empty()`], uses plain uniform buffers, and renders into `Depth32Float`
//! with optional 4× MSAA — the same code runs on Metal, Vulkan, DX12, and WebGPU.
//!
//! | Type | Purpose |
//! |------|---------|
//! | [`Renderer`] | High-level Three.js-style [`relic_core::Scene`] renderer (`renderer.render(...)`) |
//! | [`EmbeddedViewport`] | Turnkey zero-copy 3D viewport (`encode_frame` + `blit`) for UI compositors & windows |
//! | [`ViewportPool`] | Multi-slot [`EmbeddedViewport`] pool with per-slot post-FX overrides, stats aggregation & idle eviction |
//! | [`InstancedMeshPass`] | Low-level Cook-Torrance GGX + clearcoat/transmission/sheen instanced mesh pass ([`InstanceData`], [`StandardMaterial`]) |
//! | [`VatMeshPass`] | Zero-compute hardware-instanced Catmull-Rom bicubic Vertex Animation Texture pass ([`VatCarrierKey`], [`VatUniforms`]) |
//! | [`SkinnedMeshPass`] | 4-bone linear-blend GPU skeletal skinning + shadow pass ([`GpuSkinVertex`], [`SkinnedDrawUniforms`]) |
//! | [`IblCache`] | GPU-convolved split-sum BRDF LUT, 6-mip specular & irradiance cubemaps ([`IblEnvironment`], [`SkyboxPass`], [`TransmissionGrabChain`]) |
//! | [`EffectComposer`] | HDR post-processing pipeline: SSAO, dual-filter Bloom, ACES/AgX [`ToneMapping`], FXAA, and [`OutlineConfig`] |
//! | [`SpritePass`] | Hardware-instanced camera-facing 3D billboards ([`SpriteInstance`]) |
//! | [`LinePass`] | Hardware 3D line segments, grids, axes, and wireframe overlays ([`LineVertex`], [`LineBlend`]) |
//! | [`PointsPass`] | Portable world-attenuated and constant-pixel 3D particles ([`PointInstance`]) |
//! | [`SplatPass`] | Anisotropic 3D Gaussian splats: depth-sorted instanced screen-space ellipses ([`SplatMesh`], [`SplatSortMode`]) |
//! | [`RibbonPass`] | Glowing camera-facing 3D curves and splines ([`push_ribbon`], [`push_polyline_ribbon`]) |
//! | [`OffscreenTarget`] | Color + `Depth32Float` (+ 4× MSAA resolve) target with [`OffscreenTarget::read_rgba`] |
//! | [`BlitPass`] | Composites an offscreen texture into any rectangle of a UI or window swapchain |
//!
//! ```no_run
//! use relic_core::{
//!     BoxGeometry, Mesh, PerspectiveCamera, Scene, SphereGeometry, StandardMaterial, glam::Vec3,
//! };
//! use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};
//!
//! # fn main() -> Result<(), relic_render::RenderError> {
//! let gpu = GpuContext::headless()?;
//! let target = OffscreenTarget::new(&gpu.device, 640, 360, TargetFormats::default());
//! let mut renderer = Renderer::new(&gpu.device, target.formats());
//!
//! let mut scene = Scene::new().with_background(0x07080b);
//! scene.add_mesh(Mesh::new(SphereGeometry::new(0.8, 48), StandardMaterial::gold()).with_xyz(0.0, 0.8, 0.0));
//! scene.add_mesh(Mesh::new(BoxGeometry::new(2.0, 0.2, 2.0), StandardMaterial::obsidian()).with_xyz(0.0, -0.1, 0.0));
//!
//! let camera = PerspectiveCamera::new(0.6, target.aspect(), 0.1, 80.0)
//!     .look_at(Vec3::new(0.0, 1.8, 4.5), Vec3::new(0.0, 0.6, 0.0));
//! renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
//!
//! let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
//! assert_eq!(rgba.len(), 640 * 360 * 4);
//! # Ok(())
//! # }
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(clippy::expect_used, clippy::panic)]

mod area_light;
#[cfg(feature = "aerial-perspective")]
pub mod atmosphere_lut;
#[cfg(feature = "audio-reactive")]
pub mod audio_spectrum;
mod background_compile;
pub mod bindless;
pub mod blit;
#[cfg(feature = "water")]
pub mod caustics;
pub mod color_hook;
#[cfg(feature = "compute")]
pub mod compute;
pub mod context;
#[cfg(feature = "decals")]
pub mod decal;
pub mod deformable;
mod depth_copy;
#[cfg(feature = "dust-motes")]
pub mod dust_motes;
#[cfg(feature = "dynamic-gi")]
pub mod dynamic_gi;
#[cfg(feature = "grass-blades")]
pub mod grass;
pub mod ibl;
pub mod impostor;
mod irradiance_volume;
mod light_clusters;
pub mod line;
pub mod mesh;
#[cfg(feature = "meshlets")]
pub mod meshlet;
mod motion;
mod motion_wgsl;
mod parallel_compile;
pub mod perf_trace;
pub mod pipeline_cache;
pub mod points;
pub mod post;
#[cfg(feature = "reflector")]
pub mod reflector;
pub mod renderer;
pub mod restir_di;
pub mod ribbon;
pub mod sdf_shadows;
pub mod sdf_shadows_wgsl;
#[cfg(test)]
mod shader_census;
mod shader_module;
pub mod shader_pass;
pub mod shadow;
#[cfg(feature = "skinned")]
pub mod skinned;
#[cfg(feature = "splats")]
pub mod splat;
pub mod sprite;
pub mod target;
#[cfg(feature = "terrain-clipmaps")]
pub mod terrain;
pub mod texture;
pub mod timing;
mod upload;
#[cfg(feature = "vat")]
pub mod vat;
pub mod vfx;
#[cfg(feature = "virtual-shadows")]
pub mod virtual_shadows;
#[cfg(feature = "water")]
mod water;
pub mod wboit;
#[cfg(test)]
mod wgsl_cross_backend_tests;
mod wgsl_tokens;
#[cfg(feature = "wide-lines")]
pub mod wide_lines;
#[cfg(feature = "xr")]
pub mod xr;

#[cfg(feature = "aerial-perspective")]
pub use atmosphere_lut::AerialPerspectiveSources;
#[cfg(feature = "audio-reactive")]
pub use audio_spectrum::{GpuAudioSpectrum, RelicAudioUniform, SHADER_AUDIO_WGSL};
pub use bindless::{
    BINDLESS_TEXTURE_SLOTS, BindlessDrawBatch, BindlessDrawInstance, BindlessLighting,
    BindlessMeshId, BindlessMeshPass, BindlessTextureTable, DEFAULT_BINDLESS_LOD_DISTANCES,
    GpuCullBounds, GpuDrivenBindlessConfig, GpuDrivenBindlessCuller, GpuDrivenBindlessStats,
    MAX_BINDLESS_LOD_LEVELS, MAX_BINDLESS_TEXTURE_SLOTS,
};
pub use blit::{BlitPass, BlitSource};
#[cfg(all(feature = "water", feature = "compute"))]
pub use caustics::supports_spectral_caustics_compute;
#[cfg(feature = "water")]
pub use caustics::{
    CAUSTIC_MAP_FORMAT, CausticUniforms, GpuCausticEmitter, GpuCausticPhoton, GpuCausticReceiver,
    MAX_CAUSTIC_RECEIVERS, SpectralCausticsPass, SpectralCausticsStats,
};
pub use color_hook::{ColorHook, ColorHookBinding, ColorHookError};
#[cfg(feature = "compute")]
pub use compute::{
    ClothParams, ClothPins, GpuClothVertex, GpuColliderBody, GpuColliderShape, GpuCullReadback,
    GpuParticleParams, GpuParticleSystem, GpuSimParticle, GpuSpringCloth, HIZ_FORMAT, HiZPyramid,
    MAX_GPU_COLLIDER_PRIMITIVES, MAX_HIZ_MIPS,
};
#[cfg(feature = "compute")]
pub use context::supports_compute;
pub use context::{
    BINDLESS_TEXTURE_FEATURES, CameraBinding, DEFAULT_COLOR_FORMAT, DEFAULT_SAMPLES, DEPTH_FORMAT,
    GpuContext, GpuContextOptions, HDR_COMPACT_FEATURES, MULTI_DRAW_INDIRECT_COUNT_FEATURES,
    MULTISAMPLE_ARRAY_FEATURES, MULTIVIEW_FEATURES, PIPELINE_CACHE_FEATURES, RenderError,
    SHADER_F16_FEATURES, SUBGROUP_FEATURES, SceneUniforms, TargetFormats,
    normalize_multiview_samples, supported_bindless_texture_features,
    supported_hdr_compact_features, supported_multi_draw_indirect_count_features,
    supported_multisample_array_features, supported_multiview_features,
    supported_pipeline_cache_features, supported_shader_f16_features, supported_subgroup_features,
    supports_bindless_textures, supports_hdr_compact, supports_multi_draw_indirect_count,
    supports_multisample_array, supports_multiview, supports_multiview_samples,
    supports_pipeline_cache, supports_shader_f16, supports_subgroups,
};
#[cfg(feature = "decals")]
pub use decal::{DecalGpu, DecalPass, DecalUniforms};
pub use deformable::{
    DeformableSurfacePass, DeformableSurfaceUniforms, MAX_DEFORMABLE_LOCAL_LIGHTS,
};
#[cfg(feature = "dust-motes")]
pub use dust_motes::{
    DUST_MOTE_TRIANGLES, DUST_MOTE_VERTICES, DustMotesPass, DustMotesUniforms, MAX_DUST_MOTE_SPOTS,
};
#[cfg(all(feature = "dynamic-gi", feature = "compute"))]
pub use dynamic_gi::supports_dynamic_gi_compute;
#[cfg(feature = "dynamic-gi")]
pub use dynamic_gi::{
    DynamicGiPass, DynamicGiStats, DynamicGiUniforms, GpuGiLight, GpuGiProxy,
    MAX_DYNAMIC_GI_LIGHTS, MAX_DYNAMIC_GI_PROXIES,
};
#[cfg(feature = "grass-blades")]
pub use grass::{GRASS_BLADE_TRIANGLES, GRASS_BLADE_VERTICES, GrassPass, GrassUniforms};
pub use ibl::{
    DummyIbl, IBL_BRDF_LUT_SIZE, IBL_IRRADIANCE_SIZE, IBL_SPECULAR_MIPS, IBL_SPECULAR_SIZE,
    IblCache, IblEnvironment, SkyboxParams, SkyboxPass, TRANSMISSION_GRAB_MIPS,
    TransmissionGrabChain,
};
pub use impostor::{
    GpuImpostorAtlas, GpuImpostorInstance, ImpostorDrawParams, ImpostorPass, ImpostorUniforms,
};
pub use line::{
    LineBlend, LinePass, LineUniforms, LineVertex, PrimBlendMode, push_transformed_segments,
};
pub use mesh::{
    F16_MAX, GpuBlendMode, GpuLight, GpuSpotGobo, InstanceData, InstancedMeshPass, Lighting,
    MAX_LIGHTS, MAX_SPOT_GOBOS, Material, MeshPipelineKey, SceneLighting, StandardMaterial,
    decode_f16, decode_oct_snorm16, encode_f16, encode_oct_snorm16,
};
#[cfg(feature = "meshlets")]
pub use meshlet::{
    GpuMeshletCluster, GpuMeshletVertex, MeshletConfig, MeshletDrawUniforms, MeshletPass,
};
pub use perf_trace::{FrameTrace, PERF_TRACE_ENABLED, TraceCategory, TraceEvent};
pub use pipeline_cache::RelicPipelineCache;
pub use points::{PointInstance, PointsPass, PointsUniforms};
#[cfg(feature = "weather-rain")]
pub use post::RainConfig;
pub use post::{
    BOKEH_SENSOR_HEIGHT_M, BloomConfig, BokehConfig, CLOUD_SHADOW_MAP_FORMAT,
    CLOUD_SHADOW_MAP_SIZE, ContactShadowConfig, DEFAULT_TSR_BASE_JITTER_PHASES,
    DEFAULT_TSR_DISOCCLUSION_BOOST, DEFAULT_TSR_HISTORY_CLAMP_GAMMA, DEFAULT_TSR_SHARPNESS,
    DEFAULT_UPSCALE_SHARPNESS, EffectComposer, FROXEL_GRID_X, FROXEL_GRID_Y, FROXEL_GRID_Z,
    FilmGrainConfig, FroxelFogConfig, FroxelFogLights, FroxelFogSources, LightShaftConfig,
    LightShaftLights, LightShaftSources, MAX_BLOOM_MIPS, MAX_CONTACT_SHADOW_STEPS,
    MAX_FROXEL_LIGHTS, MAX_LIGHT_SHAFT_LIGHTS, MAX_LIGHT_SHAFT_STEPS, MAX_RADIANCE_CASCADES,
    MAX_SDF_REFLECTION_STEPS, MAX_SMAA_SEARCH_STEPS, MAX_SSR_STEPS, MAX_TAA_SAMPLES,
    MAX_TAA_SETTLE_FRAMES, MAX_TSR_JITTER_PHASES, MIN_RADIANCE_CASCADES, MIN_TSR_RENDER_SCALE,
    OUTLINE_MASK_FORMAT, OcclusionIblSources, OutlineConfig, OutlineMaskPipeline,
    PostProcessConfig, RadianceCascadesConfig, RenderPassFrame, RenderPassHook, RenderPassId,
    RenderPassSetup, RenderPassStage, STBN_LUT_FORMAT, STBN_LUT_SIZE, SdfReflectionsConfig,
    SmaaConfig, SpatialUpscalePass, SsaoConfig, SsrConfig, SsrSurfacePipeline,
    TAA_REACTIVE_MASK_FORMAT, TaaConfig, ToneMapping, TsrConfig, TsrPreset, TsrStage,
    UpscaleConfig, UpscaleFilter, VignetteConfig, bent_specular_occlusion, specular_occlusion,
    stbn_tile_rgba8,
};
#[cfg(feature = "postfx-cinematic")]
pub use post::{CinematicPostConfig, MAX_MOTION_BLUR_SAMPLES, MIN_MOTION_BLUR_SAMPLES};
#[cfg(feature = "pbr-sss")]
pub use post::{DEFAULT_SSS_FALLOFF, JADE_SSS_FALLOFF, MARBLE_SSS_FALLOFF, SubsurfaceConfig};
#[cfg(feature = "volumetric-fog")]
pub use post::{
    FogVolume, FogVolumeShape, FroxelFogPass, MAX_FOG_VOLUMES, VOLUMETRIC_FROXEL_X,
    VOLUMETRIC_FROXEL_Y, VOLUMETRIC_FROXEL_Z, VolumetricFogConfig, VolumetricFogSources,
    supports_froxel_fog_compute,
};
#[cfg(feature = "lens-flare")]
pub use post::{LensFlareConfig, MAX_LENS_FLARE_GHOSTS};
#[cfg(feature = "volumetric-clouds")]
pub use post::{
    MAX_VOLUMETRIC_CLOUD_STEPS, MIN_VOLUMETRIC_CLOUD_STEPS, VolumetricCloudConfig,
    VolumetricCloudSources,
};
#[cfg(feature = "reflector")]
pub use reflector::{MAX_REFLECTORS, ReflectorPass, ReflectorSurface, ReflectorUniforms};
#[cfg(feature = "aerial-perspective")]
pub use relic_core::{AERIAL_PERSPECTIVE_LUT_SIZE, AerialPerspectiveConfig};
#[cfg(feature = "dynamic-bounce")]
pub use relic_core::{
    BounceEmitter, BounceLightSample, DEFAULT_BOUNCE_DAMPING, DEFAULT_BOUNCE_NORMAL_OFFSET,
    DynamicBounceConfig, DynamicBounceSolver, MAX_BOUNCE_CONE_RAYS, MAX_DYNAMIC_BOUNCE_LIGHTS,
};
pub use relic_core::{
    CAUSTIC_INV_LAMBDA_UM2, CAUSTIC_WAVELENGTH_NM, CausticConfig, CausticEmitter,
    CausticEmitterShape, DEFAULT_CAUSTIC_MAP_RESOLUTION, DEFAULT_CAUSTIC_PHOTON_GRID,
    DEFAULT_DEFORMABLE_MESH_SUBDIVISIONS, DEFAULT_DEFORMABLE_RESOLUTION, DEFAULT_DFAO_STEPS,
    DEFAULT_GLOBAL_SDF_RESOLUTION, DEFAULT_IMPOSTOR_GRID_SIZE, DEFAULT_IMPOSTOR_TILE_SIZE,
    DEFAULT_SDF_TRACE_STEPS, DEFAULT_STREAMING_EVICT_AFTER_FRAMES,
    DEFAULT_STREAMING_MIN_RESIDENT_DIM, DEFAULT_STREAMING_UPLOAD_BUDGET_BYTES,
    DEFAULT_STREAMING_VRAM_BUDGET_BYTES, DEFAULT_SURFACE_CACHE_DIMS, DeformImprint,
    DeformableSurfaceConfig, DeformableSurfaceField, DeformableSurfacePreset, FlipbookAtlas,
    GlobalSdfConfig, GlobalSdfPrimitive, GlobalSdfVolume, ImpostorAtlas, ImpostorBakeConfig,
    ImpostorBakePart, ImpostorInstance, MAX_CAUSTIC_EMITTERS, MAX_CAUSTIC_MAP_RESOLUTION,
    MAX_CAUSTIC_PHOTON_GRID, MAX_DEFORMABLE_MESH_SUBDIVISIONS, MAX_DEFORMABLE_RESOLUTION,
    MAX_GLOBAL_SDF_RESOLUTION, MAX_IMPOSTOR_GRID_SIZE, MAX_IMPOSTOR_TILE_SIZE, MAX_SDF_TRACE_STEPS,
    MAX_SURFACE_CACHE_AXIS, MAX_SURFACE_CACHE_MIPS, MAX_SURFACE_CACHE_PROXIES,
    MAX_SURFACE_CACHE_VOXELS, MAX_VFX_CURVE_KEYS, MAX_VFX_PARTICLES, MIN_CAUSTIC_MAP_RESOLUTION,
    MIN_CAUSTIC_PHOTON_GRID, MIN_DEFORMABLE_MESH_SUBDIVISIONS, MIN_DEFORMABLE_RESOLUTION,
    MIN_GLOBAL_SDF_RESOLUTION, MIN_IMPOSTOR_GRID_SIZE, MIN_IMPOSTOR_TILE_SIZE, MIN_SDF_TRACE_STEPS,
    MIN_SURFACE_CACHE_AXIS, OctahedralBlend, OctahedralImpostor, OctahedralImpostorEntry,
    OctahedralMode, OitMode, SdfPrimitiveShape, SurfaceCacheConfig, SurfaceCacheMip,
    SurfaceCacheVolume, SurfaceProxy, SurfaceProxyShape, TextureStreamingConfig,
    TextureStreamingStats, VfxAlignment, VfxBlendMode, VfxColorCurve, VfxConfig, VfxEmitter,
    VfxEmitterEntry, VfxParticle, VfxSizeCurve, WorldOrigin, cauchy_ior_rgb, decode_sdf_f16,
    desired_mip_level, encode_sdf_f16, extract_scene_sdf_primitives, hemi_oct_decode,
    hemi_oct_encode, impostor_cell_basis, oct_decode, oct_encode,
    projected_aabb_instance_footprint_px, projected_texture_footprint_px,
};
#[cfg(feature = "dust-motes")]
pub use relic_core::{
    DEFAULT_DUST_MOTE_COUNT, DEFAULT_DUST_MOTE_TINT_HEX, DustMotesConfig, MAX_DUST_MOTE_SIZE,
    MAX_DUST_MOTES, MIN_DUST_MOTE_SIZE,
};
#[cfg(feature = "dynamic-gi")]
pub use relic_core::{
    DEFAULT_DYNAMIC_GI_GRID_DIMS, DYNAMIC_GI_IRRADIANCE_OCT_SIZE, DYNAMIC_GI_MOMENTS_OCT_SIZE,
    DynamicGiConfig, MAX_DYNAMIC_GI_AXIS, MAX_DYNAMIC_GI_PROBES, MAX_DYNAMIC_GI_RAYS_PER_PROBE,
    MIN_DYNAMIC_GI_AXIS, MIN_DYNAMIC_GI_RAYS_PER_PROBE,
};
#[cfg(feature = "meshlets")]
pub use relic_core::{
    DEFAULT_LOD_ERROR_THRESHOLD_PX, DagCutResult, GpuMeshletMaterial, MAX_MESHLET_TRIANGLES,
    MAX_MESHLET_VERTICES, MeshletCluster, MeshletCullParams, MeshletDag, MeshletGroup,
    MeshletInstance, MeshletMaterialClass, MeshletMesh, MeshletMeshEntry, MeshletMicroDetail,
    MeshletStats, MeshletVisDebugMode, MeshletVisibilityMode, NUM_MESHLET_MATERIAL_CLASSES,
    build_meshlet_dag, build_meshlet_dag_indexed, is_cluster_backfacing, projected_sphere_error_px,
    select_dag_cut,
};
#[cfg(feature = "terrain-clipmaps")]
pub use relic_core::{
    DEFAULT_TERRAIN_VT_CLIPMAP_LEVELS, DEFAULT_TERRAIN_VT_FINEST_TEXEL_M,
    DEFAULT_TERRAIN_VT_TILE_RESOLUTION, DEFAULT_TRIPLANAR_SLOPE_END, DEFAULT_TRIPLANAR_SLOPE_START,
    HeightField, MAX_HEIGHTFIELD_SIZE, MAX_TERRAIN_GRID_RESOLUTION, MAX_TERRAIN_RING_COUNT,
    MAX_TERRAIN_VT_CLIPMAP_LEVELS, MAX_TERRAIN_VT_TILE_RESOLUTION, MIN_HEIGHTFIELD_SIZE,
    MIN_TERRAIN_GRID_RESOLUTION, MIN_TERRAIN_RING_COUNT, MIN_TERRAIN_VT_CLIPMAP_LEVELS,
    MIN_TERRAIN_VT_TILE_RESOLUTION, TerrainConfig, TerrainDecal, TerrainDecalShape, TerrainPalette,
    TerrainVtDebugMode, VirtualTerrainConfig, hash_terrain_decals, toroidal_delta_texels,
};
#[cfg(feature = "virtual-shadows")]
pub use relic_core::{
    DEFAULT_VSM_BIAS, DEFAULT_VSM_CLIPMAP_LEVELS, DEFAULT_VSM_FIRST_EXTENT,
    DEFAULT_VSM_NORMAL_BIAS, DEFAULT_VSM_PAGES_PER_CLIPMAP, DEFAULT_VSM_PCF_RADIUS,
    DEFAULT_VSM_PHYSICAL_POOL_PAGES, MAX_VSM_CLIPMAP_LEVELS, MAX_VSM_PAGES_PER_CLIPMAP,
    MAX_VSM_PHYSICAL_POOL_PAGES, MIN_VSM_CLIPMAP_LEVELS, MIN_VSM_PAGES_PER_CLIPMAP,
    MIN_VSM_PHYSICAL_POOL_PAGES, VSM_PAGE_GUARD_TEXELS, VSM_PAGE_INNER_TEXELS, VSM_PAGE_TEXELS,
    VirtualShadowConfig,
};
#[cfg(feature = "skinned")]
pub use relic_core::{DualQuat, SkinningMode};
#[cfg(feature = "grass-blades")]
pub use relic_core::{
    GrassFieldConfig, GrassInteractor, MAX_GRASS_AREA_SIZE, MAX_GRASS_BLADES,
    MAX_GRASS_INTERACTORS, MIN_GRASS_AREA_SIZE,
};
pub use renderer::{
    CpuFrameTimings, EmbeddedViewport, GpuOcclusionConfig, GpuOcclusionStats, KeptTextures,
    RenderStats, Renderer, SceneRenderer, TextureBudget, ViewportPool, WarmBudget, WarmProgress,
};
pub use restir_di::{
    DEFAULT_RESTIR_INITIAL_CANDIDATES, DEFAULT_RESTIR_SPATIAL_PASSES, DEFAULT_RESTIR_SPATIAL_TAPS,
    DEFAULT_RESTIR_TEMPORAL_M_CAP, GpuRestirBvhNode, GpuRestirLight, MAX_RESTIR_BVH_LEAVES,
    MAX_RESTIR_BVH_NODES, MAX_RESTIR_DI_LIGHTS, MAX_RESTIR_INITIAL_CANDIDATES,
    MAX_RESTIR_SPATIAL_PASSES, MAX_RESTIR_SPATIAL_TAPS, MIN_RESTIR_INITIAL_CANDIDATES,
    MIN_RESTIR_SPATIAL_TAPS, Reservoir, RestirDiConfig, RestirDiPass, RestirDiStats,
    RestirUniforms,
};
#[cfg(feature = "compute")]
pub use restir_di::{RestirGbufferPipelines, supports_restir_di_compute};
pub use ribbon::{RibbonPass, RibbonVertex, push_polyline_ribbon, push_ribbon};
pub use sdf_shadows::{
    GLOBAL_SDF_VOLUME_FORMAT, SdfShadowsPass, SdfShadowsStats, SdfShadowsUniforms,
};
pub use sdf_shadows_wgsl::build_sdf_shadows_wgsl;
pub use shader_pass::{
    RelicModel, RelicScene, SHADER_PRELUDE_WGSL, SHADER_PROBE_LIGHT_WGSL, ShaderDrawCall,
    ShaderPass,
};
pub use shadow::{
    DEFAULT_SHADOW_BIAS, GpuShadowSlot, MAX_SHADOW_MAPS, SHADOW_ATLAS_SIZE, ShadowAtlas,
    ShadowPass, ShadowQuality, ShadowTile, csm_directional_matrices, directional_shadow_matrix,
    point_light_shadow_bounds_matrix, point_light_shadow_matrices, spot_shadow_matrix,
};
#[cfg(feature = "skinned")]
pub use skinned::{
    GpuSkinVertex, MAX_GPU_JOINTS, SkinnedDqsDrawCall, SkinnedDqsDrawUniforms, SkinnedDrawCall,
    SkinnedDrawUniforms, SkinnedMeshPass,
};
#[cfg(feature = "splats")]
pub use splat::{
    DEFAULT_SPLAT_MIN_OPACITY, SplatFootprint, SplatMesh, SplatOitTargets, SplatPass, SplatSort,
    SplatSortMode, SplatTransparencyMode, SplatUniforms,
};
pub use sprite::{SpriteInstance, SpritePass, SpriteUniforms};
pub use target::OffscreenTarget;
#[cfg(feature = "terrain-clipmaps")]
pub use terrain::{
    TerrainPass, TerrainUniforms, TerrainVtClipmap, TerrainVtStats, TerrainVtUniforms,
};
pub use texture::{
    DefaultTextures, GpuFilterMode, GpuTexture2D, GpuTextureDesc, GpuWrapMode, LightmapBinding,
    LightmapParams, MaterialBindGroup, MipGenerator, TEXTURE_COMPRESSION_FEATURES,
    supported_texture_compression, supports_compressed_format,
};
pub use timing::{
    GPU_TIMING_FEATURES, GpuTimingDetail, GpuTimings, supported_gpu_timing_features,
    supports_gpu_timings,
};
pub use upload::{DEFAULT_STAGING_BELT_CHUNK_SIZE, StagingBelt};
#[cfg(feature = "vat")]
pub use vat::{GpuVatCarrierVertex, VatCarrierKey, VatEvalMode, VatMeshPass, VatUniforms};
pub use vfx::{VfxInstance, VfxPass, VfxUniforms};
#[cfg(feature = "virtual-shadows")]
pub use virtual_shadows::{
    GpuVsmClipmap, MAX_VSM_TOTAL_VIRTUAL_PAGES, VSM_PAGE_RENDERED_THIS_FRAME_BIT,
    VSM_PAGE_RESIDENT_BIT, VSM_PAGE_TABLE_VEC4S, VSM_SHADOW_SLOT_SENTINEL, VSM_UNIFORM_BINDING,
    VirtualShadowPass, VirtualShadowStats, VsmUniforms, pack_vsm_page_entry,
};
#[cfg(feature = "water")]
pub use water::MAX_WATER_REFLECTIONS;
/// Most water surfaces that reflect the scene itself in one frame; further ones reflect the
/// environment instead.
#[cfg(not(feature = "water"))]
pub const MAX_WATER_REFLECTIONS: usize = 2;
pub use wboit::{WBOIT_ACCUM_FORMAT, WBOIT_REVEAL_FORMAT, WboitTargets};
#[cfg(feature = "wide-lines")]
pub use wide_lines::{
    WideLinePass, WideLineSegment, WideLineUniforms, push_wide_polyline, push_wide_polyline_world,
};
#[cfg(feature = "xr")]
pub use xr::{
    EyeTarget, FoveationMap, MultiviewColor, MultiviewTarget, SpaceWarpMotionTarget,
    StereoComposer, StereoCompositePass, StereoDisplayMode, StereoMultiviewAttachments,
    StereoOffscreenTargets, StereoSwapchainAttachments, StereoTarget, supports_foveation,
};

/// Re-export of the GPU backend (`rune-gpu`) Relic is built against, with `util::StagingBelt`.
pub mod wgpu {
    pub use ::wgpu::*;

    /// Utility helpers (`DeviceExt`, `BufferInitDescriptor`, and Relic's safe [`crate::StagingBelt`]).
    pub mod util {
        pub use crate::upload::StagingBelt;
        pub use ::wgpu::util::*;
    }
}
