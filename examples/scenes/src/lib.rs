//! # relic-example-scenes
//!
//! Shared GPU- and UI-free 3D showcase scenes, exact raycast inspector state, deterministic
//! `dt` simulation stepping, 3D gizmo/anchor controllers, rigid-body physics arenas, and GPU
//! stress-test controllers reused across `examples/hero`, `examples/demo`, and `examples/rune-embed`.
//!
//! * [`feature`] — Registry of single-topic feature scenes ([`FeatureScene`]) that declare their
//!   explanation and controls as data, plus the [`catalog`] hosts build menus and shortcuts from.
//! * [`sculpture`] — Poster-accurate 492-ingot 3D beveled liquid-gold **`RELIC`** sculpture with
//!   hover glint, 24-cube click-to-shatter blast, elastic neighbor shockwaves, `4.6s` auto-rebuild,
//!   and static `--pulse` hero blast.
//! * [`materials`] — 6-sphere Cook-Torrance GGX PBR Materials Studio with click-to-focus camera
//!   presets and live `metallic` / `roughness` / `rim` / `emissive` / albedo-tint authoring.
//! * [`tier1_lab`] — Unified 1:1 **Raycast** scene composition with exact triangle raycast
//!   inspector ([`LabPickInfo`]) and live `#lights` (`0..=128`) & `#particles` (`0..=250_000`)
//!   stress engine.
//! * [`tier2_lab`] — Unified 1:1 **PostFX** scene composition with animated glTF/GLB skeletal rig,
//!   Wavefront OBJ+MTL crystal, morph-target sculpture, HDR neon emitters, 3-tier LOD colonnade,
//!   outer culling ring, and 6,144-triangle SAH BVH torus.
//! * [`tier3_studio`] — Unified 1:1 **Studio** composition with HDR IBL skybox presets & Radiance
//!   `.hdr` (`RGBE`) round-trip verification, `PhysicalMaterial` clearcoat/refraction/velvet/cutout/AO,
//!   3-cascade CSM & 6-face omnidirectional `PointLight` shadows, BVH `DecalGeometry`, interactive
//!   3D `TransformControls` gizmo, gold selection outlines, debug helpers, and 2D HUD anchors.
//! * [`tier4_arena`] — Unified 1:1 **Physics** arena with deterministic `PhysicsWorld` concave
//!   `TriMesh` amphitheater, 4-point SAT masonry towers, `DistanceJoint` wrecking-ball pendulum,
//!   `HingeJoint` gate, click-to-fire ballistic cannon, and `1,048,576`-particle / PBD
//!   `GpuSpringCloth` controls.
//! * [`perf`] — [`SceneKind`], [`CameraPreset`], 60-frame rolling [`FrameStats`],
//!   [`RenderStatsSnapshot`], and [`PerfSnapshot`].

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod catalog;
pub mod feature;
pub mod materials;
pub mod perf;
pub mod sculpture;
pub mod tier1_lab;
pub mod tier2_lab;
pub mod tier3_studio;
pub mod tier4_arena;

pub use catalog::{SceneGroup, SceneShortcut};
pub use feature::{
    AerialGtso, AntiAliasing, AreaLights, AudioPulse, BindlessMdiGallery, BiomeScatterVista,
    CameraRigs, CharacterArchetype, CharacterIrisPreset, CharacterLab, CharacterRig,
    CharacterShading, CineSequencerScene, CineViewMode, Control, ControlInput, ControlKind,
    CrowdScenario, DestructionMaterial, Detail, DustMotesAtrium, DynamicBounce, FEATURES,
    FeatureBokeh, FeatureCinematic, FeatureDeck, FeatureDynamicBounce, FeatureEntry,
    FeatureFroxelFog, FeatureGpuDrivenBindless, FeatureId, FeatureInfo, FeatureLensFlare,
    FeatureRain, FeatureScene, FeatureSdfReflections, FeatureSsao, FeatureSsr, FeatureStereo,
    FeatureStereoMode, FeatureSubsurface, FeatureToneMapping, FeatureTsr, FeatureTsrPreset,
    FeatureVbgi, FileExport, FineDetail, FroxelFogHall, GalleryLayout, GaussianSplats, Gesture,
    GltfRoundTrip, GpuDrivenWorld, GrassMeadow, HostSetup, LightShaftHall, LightShafts,
    LivingWater, LumenReflections, MeshletInstancedGarden, MeshletLod, MultilayerPbrCourtyard,
    NaniteVisbufCourtyard, NavMeshCrowd, NeonCrt, PartitionCameraView, PbrPapers, PrefabEditor,
    PrefabMaterialPreset, Primitives, ProceduralGeometry, PropDensity, RagdollDemoMode,
    RagdollPhysics, RainStorm, Readout, RigKind, SdfShadowsPavilion, SkyClouds,
    SnowTrailsCourtyard, SpatialAudioGallery, SplatLayer, StereoXr, SubsurfaceSss, SurfaceDetail,
    SynthPattern, TerrainCdlod, TsrUpscaleAtrium, Typography, VbgiAtmosphere,
    VfxParticlesCourtyard, VirtualShadowColonnade, VirtualTerrain, VoronoiDestruction,
    WaterBuoyancyHarbor, WeatherDirectorShowcase, WetReflections, WorldPartitionShowcase,
    find_system_font,
};
pub use materials::{
    ALBEDO_TINTS, MATERIALS_BG_HEX, MaterialSwatch, MaterialsStudio, PbrParam, SwatchSpec,
    signature_swatch_specs,
};
pub use perf::{
    CameraPreset, FRAME_HISTORY_LEN, FrameStats, PerfSnapshot, RenderStatsSnapshot, SceneKind,
    estimate_scene_shadow_tiles, format_compact_u64, format_particle_count,
    geometry_triangle_count,
};
pub use sculpture::{
    AUTO_REBUILD_AFTER, DEPTH_LAYERS, GoldTile, LETTER_GAP_COLS, POSTER_GLYPHS,
    REBUILD_FLIGHT_SECS, REBUILD_SWEEP_SECS, RELIC_BG_HEX, RELIC_CELL, RelicSculpture,
    SHATTER_BITE, TILE_FILL, liquid_gold_cube_geometry,
};
pub use tier1_lab::{
    DEFAULT_LAB_LIGHTS, DEFAULT_LAB_PARTICLES, LAB_TORUS_RADIUS, LAB_TORUS_TUBE, LabPickInfo,
    LabToggle, MAX_LAB_LIGHTS, MAX_LAB_PARTICLES, PARTICLE_STEP_LADDER, TIER1_BG_HEX, Tier1Lab,
    particles_from_slider_frac, slider_frac_from_particles, step_light_count, step_particle_count,
};
pub use tier2_lab::{
    DEFAULT_TIER2_EXPOSURE, MAX_TIER2_EXPOSURE, MIN_TIER2_EXPOSURE, TIER2_BG_HEX, TIER2_CLIP_NAMES,
    Tier2Lab,
};
pub use tier3_studio::{
    DEFAULT_SKYBOX_BLUR, TIER3_BG_HEX, Tier3AnchorPin, Tier3EnvPreset, Tier3HeroItem, Tier3Studio,
};
pub use tier4_arena::{
    ARENA_FLOOR_Y, COMPUTE_PARTICLE_LADDER, DEFAULT_COMPUTE_PARTICLES, MAX_COMPUTE_PARTICLES,
    TIER4_BG_HEX, TIER4_CLOTH_COLLIDER_CENTER, TIER4_CLOTH_COLLIDER_RADIUS, TIER4_CLOTH_GRID,
    TIER4_CLOTH_SIZE, Tier4Arena, compute_particles_from_slider_frac,
    slider_frac_from_compute_particles, step_compute_particle_count,
};
