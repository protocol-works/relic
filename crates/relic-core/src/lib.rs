//! # relic-core
//!
//! The GPU-free core of [Relic](https://github.com/protocol-works/relic): a Three.js-style
//! [`Scene`] hierarchy, perspective and orthographic cameras, exact Möller–Trumbore picking rays,
//! [`StandardMaterial`] and custom WGSL [`ShaderMaterial`] descriptors, [`Texture2D`] procedural
//! maps, multi-light setups, [`Sprite`] billboards, [`LineSegments`], [`Points`], and procedural
//! 3D geometry primitives — with only [`glam`] as a dependency.
//!
//! * [`Scene`] / [`Group`] / [`Mesh`] / [`SkinnedMesh`] / [`Sprite`] / [`LineSegments`] / [`Points`] — high-level scene containers built on [`SceneGraph`].
//! * [`KeyframeTrack`] / [`AnimationClip`] / [`AnimationMixer`] / [`MorphTarget`] / [`Skeleton`] — deterministic keyframe animation, crossfading, morph shapes, and skeletal rigging.
//! * [`parse_glb`] / [`GltfExporter`] / [`write_glb`] / [`encode_png`] / [`decode_png`] — zero-dependency glTF 2.0 / `.glb` import and export with embedded PNG textures.
//! * [`parse_ply`] / [`PlyAsset`] / [`parse_splat`] / [`GaussianSplatCloud`] / [`SplatDepthSorter`] — Stanford `.ply` meshes and point clouds, 3D Gaussian Splatting `.ply` / `.splat` captures, and back-to-front splat sorting.
//! * [`PerspectiveCamera`] / [`OrthographicCamera`] / [`Camera`] — projection & picking rays.
//! * [`BoxGeometry`] / [`SphereGeometry`] / [`PlaneGeometry`] / [`CylinderGeometry`] / [`ConeGeometry`] / [`TorusGeometry`] / [`CapsuleGeometry`] — procedural [`Geometry`] & [`MeshData`].
//! * [`Curve`] / [`CurvePath`] / [`CurveFrames`] / [`Path2D`] / [`Shape2D`] / [`ShapeGeometry`] / [`ExtrudeGeometry`] / [`TubeGeometry`] / [`LatheGeometry`] — Bézier, Catmull-Rom & elliptical curves with arc-length sampling and parallel-transport frames, hole-aware triangulated 2D shapes, and beveled extrusions, tubes & lathes.
//! * [`Font`] / [`TextLayout`] / [`TextGeometry`] / [`SdfFontAtlas`] / [`SdfTextGeometry`] — dependency-free TrueType outline parsing, kerned multi-line layout, beveled extruded 3D lettering, and signed-distance-field label quads.
//! * [`StandardMaterial`] / [`PhysicalMaterial`] / [`ShaderMaterial`] / [`BlendMode`] / [`Texture2D`] / [`EnvironmentMap`] — PBR, physical clearcoat/refraction/absorption/sheen/anisotropy/iridescence, HDR IBL & custom shader appearance.
//! * [`AmbientLight`] / [`HemisphereLight`] / [`DirectionalLight`] / [`PointLight`] / [`SpotLight`] / [`RectAreaLight`] / [`DiscAreaLight`] / [`TubeAreaLight`] / [`Fog`] / [`ColorHookValues`] — scene lighting & atmosphere, and the values of the renderer's colour hook.
//! * [`Raycaster`] / [`Bvh`] — exact rays vs. spheres, OBBs, quads, and 12-bin SAH-accelerated Möller–Trumbore triangle meshes.
//! * [`Frustum`] / [`Lod`] — Gribb–Hartmann `0..=1` clip-depth view-frustum culling and discrete distance Level-of-Detail descriptors.
//! * [`TransformControls`] / [`DecalGeometry`] / [`BoxHelper`] / [`SkeletonHelper`] / [`LightHelper`] / [`BvhHelper`] / [`AnchorProjection`] — interactive 3D gizmos, BVH-projected surface decals, debug helpers, and depth-tested 3D-to-2D UI anchors.
//! * [`SceneHost`] / [`Cx3d`] / [`NodeMut`] / [`Key3d`] / [`HitEvent`] — zero-allocation retained keyed-scene lifecycle, `O(1)` memoization, epoch-scoped pruning, and key-delegated pointer event dispatch.
//! * [`color`] and [`math`] — sRGB ↔ linear helpers, easing, and deterministic hashing.
//!
//! ```
//! use relic_core::{
//!     BoxGeometry, Mesh, PerspectiveCamera, Scene, SphereGeometry, StandardMaterial, Transform,
//! };
//! use glam::Vec3;
//!
//! let mut scene = Scene::new().with_background(0x07080b);
//! let group = scene.add_group("pedestal", Transform::from_xyz(0.0, 0.5, 0.0));
//! let _base = scene.add_mesh_to(
//!     group,
//!     Mesh::new(BoxGeometry::new(1.4, 0.4, 1.4), StandardMaterial::obsidian()),
//! );
//! let orb = scene.add_mesh_to(
//!     group,
//!     Mesh::new(SphereGeometry::new(0.75, 32), StandardMaterial::gold())
//!         .with_xyz(0.0, 1.1, 0.0),
//! );
//!
//! let target = scene.world_position(orb);
//! let camera = PerspectiveCamera::new(0.65, 16.0 / 9.0, 0.1, 100.0)
//!     .look_at(Vec3::new(0.0, 2.2, 7.0), target);
//! assert_eq!(
//!     scene.pick_screen(&camera, 640.0, 360.0, 1280.0, 720.0).map(|hit| hit.tag),
//!     Some(orb),
//! );
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(clippy::expect_used, clippy::panic)]

pub mod animation;
pub mod area_light;
pub mod assets;
pub mod atmosphere;
#[cfg(feature = "audio-reactive")]
pub mod audio_spectrum;
pub mod bake;
pub mod batched;
pub mod bundle;
pub mod bvh;
pub mod camera;
pub mod caustics;
#[cfg(feature = "volumetric-clouds")]
pub mod clouds;
pub mod color;
pub mod color_hook;
pub mod cull;
pub mod curve;
pub mod decal;
pub mod deformable;
mod draws_like;
#[cfg(feature = "dust-motes")]
pub mod dust_motes;
#[cfg(feature = "dynamic-bounce")]
pub mod dynamic_bounce;
#[cfg(feature = "dynamic-gi")]
pub mod dynamic_gi;
pub mod environment;
pub mod extrude;
pub mod font;
pub mod footprint;
pub mod fracture;
pub mod geometry;
pub mod geometry_video;
pub mod gizmo;
pub mod gltf_export;
mod gltf_image;
mod gltf_material;
mod gltf_primitive;
#[cfg(feature = "grass-blades")]
pub mod grass;
pub mod helpers;
pub mod impostor;
pub mod instanced;
pub mod irradiance_volume;
#[cfg(feature = "lens-flare")]
pub mod lens_flare;
pub mod lightmap;
pub mod lod;
pub mod material;
pub mod math;
pub mod mesh_opt;
#[cfg(test)]
pub(crate) mod mesh_tests;
#[cfg(feature = "meshlets")]
pub mod meshlet;
pub mod offscreen;
pub mod oit;
pub mod origin;
mod parallel;
pub mod ply;
pub mod png;
pub mod prefab;
pub mod radiance_cache;
#[cfg(feature = "weather-rain")]
pub mod rain;
pub mod raycast;
pub mod restir_di;
pub mod scatter;
pub mod scene;
pub mod sdf_volume;
pub mod sequencer;
pub mod shallow_water;
pub mod shape;
pub mod skin;
pub mod splat;
#[cfg(feature = "pbr-sss")]
pub mod subsurface;
pub mod sweep;
#[cfg(feature = "terrain-clipmaps")]
pub mod terrain;
pub mod text;
pub mod texture;
pub mod vfx;
pub mod view;
#[cfg(feature = "virtual-shadows")]
pub mod virtual_shadows;
#[cfg(feature = "volumetric-fog")]
pub mod volumetric_fog;
pub mod water;
pub mod weather_director;
#[cfg(feature = "foliage-wind")]
pub mod wind;
pub mod world;
pub mod world_partition;
pub mod xr;

pub use animation::{
    ActionId, AnimationAction, AnimationClip, AnimationMixer, ClipId, CubicKeyframes,
    CubicMorphValues, Interpolation, KeyframeTrack, LoopMode, TrackTarget, TrackValues,
};
pub use area_light::{DiscAreaLight, RectAreaLight, TubeAreaLight};
pub use assets::{
    AssetError, GlbBuilder, GltfAnimatedInstance, GltfAsset, GltfLoadOptions, GltfSceneInstance,
    ImageDecoder, ImportedAlphaMode, ImportedAnimation, ImportedAnimationChannel,
    ImportedChannelProperty, ImportedImage, ImportedInterpolation, ImportedMaterial, ImportedMesh,
    ImportedMorphTarget, ImportedNode, ImportedPrimitive, ImportedScene, ImportedSkin,
    ImportedTexture, MAX_SUBMESH_VERTICES, ObjAsset, ObjObject, ObjSubmesh, load_glb_from_path,
    load_glb_from_path_with_options, load_gltf_from_path, load_gltf_from_path_with_options,
    load_obj_from_path, parse_glb, parse_glb_with_options, parse_gltf, parse_gltf_with_options,
    parse_gltf_with_resolver, parse_mtl, parse_obj, parse_obj_with_mtl, write_obj,
};
#[cfg(feature = "aerial-perspective")]
pub use atmosphere::{AERIAL_PERSPECTIVE_LUT_SIZE, AerialPerspectiveConfig};
pub use atmosphere::{
    ATMOSPHERE_MIE_PER_TURBIDITY, ATMOSPHERE_MIE_ZENITH_LENGTH, ATMOSPHERE_RADIANCE_SCALE,
    ATMOSPHERE_RAYLEIGH_ZENITH_LENGTH, ATMOSPHERE_TOTAL_RAYLEIGH, AtmosphereConfig,
};
#[cfg(feature = "audio-reactive")]
pub use audio_spectrum::{AUDIO_FFT_SIZE, AUDIO_SPECTRUM_BINS, AudioSpectrum};
pub use bake::{
    BakeSettings, LightmapBake, LightmapPlacement, LightmapUnwrap, MAX_BAKE_BOUNCES, UnwrapOptions,
    bake_irradiance_volume, bake_lightmaps, bake_scene_lightmaps, generate_lightmap_uvs,
    unwrap_lightmap_uvs,
};
pub use batched::{BatchPart, BatchedMesh};
pub use bundle::{
    AssetBundle, BUNDLE_FLAG_HAS_MESHLETS, BUNDLE_MAGIC, BUNDLE_VERSION, BundleCookOptions,
    BundleEntry, BundleEntryKind, BundleError, BundleNode, BundlePrimitive, BundleReader,
    BundleScene, BundleSceneInstance, BundleWriter, CookedBvh, CookedBvhNode, MAX_BUNDLE_ENTRIES,
    MAX_BUNDLE_NAME_LEN, MeshEncoding, MeshSectionInfo, MeshletSummary, TextureSectionInfo,
    crc32_checksum, fnv1a_64,
};
pub use bvh::{
    Bvh, BvhStats, BvhTraverseStats, closest_point_on_triangle, point_aabb_distance_sq,
    raycast_aabb_distance,
};
pub use camera::{Camera, OrthographicCamera, PerspectiveCamera, Projection, Ray};
pub use caustics::{
    CAUSTIC_INV_LAMBDA_UM2, CAUSTIC_WAVELENGTH_NM, CausticConfig, CausticEmitter,
    CausticEmitterShape, DEFAULT_CAUSTIC_MAP_RESOLUTION, DEFAULT_CAUSTIC_PHOTON_GRID,
    MAX_CAUSTIC_EMITTERS, MAX_CAUSTIC_MAP_RESOLUTION, MAX_CAUSTIC_PHOTON_GRID,
    MIN_CAUSTIC_MAP_RESOLUTION, MIN_CAUSTIC_PHOTON_GRID, cauchy_ior_rgb,
};
#[cfg(feature = "volumetric-clouds")]
pub use clouds::{MAX_VOLUMETRIC_CLOUD_STEPS, MIN_VOLUMETRIC_CLOUD_STEPS, VolumetricCloudConfig};
pub use color_hook::ColorHookValues;
pub use cull::{Frustum, FrustumPlane, bounding_sphere_of_aabb, transform_aabb};
pub use curve::{
    ArcLengthTable, CatmullRomCurve, CatmullRomCurve2, CatmullRomCurve3, CatmullRomKind,
    CubicBezierCurve, CubicBezierCurve2, CubicBezierCurve3, Curve, Curve2, Curve3, CurveFrames,
    CurvePath, CurvePath2, CurvePath3, CurvePoint, DEFAULT_ARC_DIVISIONS, EllipseCurve, LineCurve,
    LineCurve2, LineCurve3, QuadraticBezierCurve, QuadraticBezierCurve2, QuadraticBezierCurve3,
};
pub use decal::{
    DEFAULT_DECAL_NORMAL_OFFSET, Decal, DecalEntry, DecalGeometry, DecalMode, DecalProjector,
    decal_mesh,
};
pub use deformable::{
    DEFAULT_DEFORMABLE_MESH_SUBDIVISIONS, DEFAULT_DEFORMABLE_RESOLUTION, DeformImprint,
    DeformableSurfaceConfig, DeformableSurfaceField, DeformableSurfacePreset,
    MAX_DEFORMABLE_MESH_SUBDIVISIONS, MAX_DEFORMABLE_RESOLUTION, MIN_DEFORMABLE_MESH_SUBDIVISIONS,
    MIN_DEFORMABLE_RESOLUTION,
};
#[cfg(feature = "dust-motes")]
pub use dust_motes::{
    DEFAULT_DUST_MOTE_COUNT, DEFAULT_DUST_MOTE_TINT_HEX, DustMotesConfig, MAX_DUST_MOTE_SIZE,
    MAX_DUST_MOTES, MIN_DUST_MOTE_SIZE,
};
#[cfg(feature = "dynamic-bounce")]
pub use dynamic_bounce::{
    BounceEmitter, BounceLightSample, DEFAULT_BOUNCE_DAMPING, DEFAULT_BOUNCE_NORMAL_OFFSET,
    DynamicBounceConfig, DynamicBounceSolver, MAX_BOUNCE_CONE_RAYS, MAX_DYNAMIC_BOUNCE_LIGHTS,
};
#[cfg(feature = "dynamic-gi")]
pub use dynamic_gi::{
    DEFAULT_DYNAMIC_GI_GRID_DIMS, DYNAMIC_GI_IRRADIANCE_OCT_SIZE, DYNAMIC_GI_MOMENTS_OCT_SIZE,
    DynamicGiConfig, MAX_DYNAMIC_GI_AXIS, MAX_DYNAMIC_GI_PROBES, MAX_DYNAMIC_GI_RAYS_PER_PROBE,
    MIN_DYNAMIC_GI_AXIS, MIN_DYNAMIC_GI_RAYS_PER_PROBE,
};
pub use environment::{
    EnvPreset, EnvironmentConfig, EnvironmentMap, cubemap_face_direction, load_hdr_from_path,
    parse_hdr, write_hdr,
};
pub use extrude::{
    Bevel, DEFAULT_CREASE_ANGLE, ExtrudeGeometry, ExtrudeOptions, SweepOptions, extrude_along_mesh,
    extrude_mesh,
};
pub use font::{Font, FontError, GlyphId, GlyphOutline, GlyphPoint, load_font_from_path};
pub use footprint::{FootprintLedger, SceneFootprint};
pub use fracture::{
    ConvexFace, ConvexPolyhedron, FractureBond, FractureConfig, FracturePattern, FractureShard,
    VoronoiFracturer,
};
pub use geometry::{
    BoxGeometry, CapsuleGeometry, ConeGeometry, CylinderGeometry, Geometry, MeshData,
    PlaneGeometry, SphereGeometry, TorusGeometry, Vertex, box_mesh, capsule_mesh, cone_mesh,
    cylinder_mesh, plane_mesh, sphere_mesh, torus_mesh,
};
pub use geometry_video::{
    GeometryVideo, GeometryVideoConfig, GeometryVideoDecodeScratch, GeometryVideoError,
    dct2_orthonormal, idct2_orthonormal, pack_vat_position_texture, unpack_vat_position_texture,
    vat_carrier_mesh,
};
pub use gizmo::{
    GIZMO_COLOR_HIGHLIGHT, GIZMO_COLOR_X, GIZMO_COLOR_XYZ, GIZMO_COLOR_Y, GIZMO_COLOR_Z, GizmoAxis,
    GizmoMode, GizmoSpace, TransformControls,
};
pub use gltf_export::{GltfExporter, GltfImageFormat, write_glb};
#[cfg(feature = "grass-blades")]
pub use grass::{
    GrassFieldConfig, GrassInteractor, MAX_GRASS_AREA_SIZE, MAX_GRASS_BLADES,
    MAX_GRASS_INTERACTORS, MIN_GRASS_AREA_SIZE,
};
pub use helpers::{BoxHelper, BvhHelper, LightHelper, SkeletonHelper};
pub use impostor::{
    DEFAULT_IMPOSTOR_GRID_SIZE, DEFAULT_IMPOSTOR_TILE_SIZE, ImpostorAtlas, ImpostorBakeConfig,
    ImpostorBakePart, ImpostorInstance, MAX_IMPOSTOR_GRID_SIZE, MAX_IMPOSTOR_TILE_SIZE,
    MIN_IMPOSTOR_GRID_SIZE, MIN_IMPOSTOR_TILE_SIZE, OctahedralBlend, OctahedralImpostor,
    OctahedralImpostorEntry, OctahedralMode, hemi_oct_decode, hemi_oct_encode, impostor_cell_basis,
    oct_decode, oct_encode,
};
pub use instanced::{InstanceBvh, InstanceDraw, InstancedMesh};
pub use irradiance_volume::{AmbientCube, IrradianceVolume, MAX_IRRADIANCE_ATLAS_EXTENT};
#[cfg(feature = "lens-flare")]
pub use lens_flare::{LensFlareConfig, MAX_LENS_FLARE_GHOSTS};
pub use lightmap::{Lightmap, LightmapFilter};
pub use lod::{Lod, LodEntry, LodLevel, LodSelection, LodThreshold, projected_screen_height};
#[cfg(feature = "pbr-strand")]
pub use material::StrandParams;
pub use material::{
    AmbientLight, BlendMode, DEFAULT_ALPHA_MIP_SCALE, DETAIL_NEUTRAL, DetailMap, DirectionalLight,
    EyeParams, Fog, HemisphereLight, LayerBlendMode, MAX_PARALLAX_STEPS, MarschnerHairParams,
    Material, MaterialLayer, MaterialLayerBlend, MeshPhysicalMaterial, PARALLAX_MIN_COS, Parallax,
    PhysicalMaterial, PointLight, ShaderMaterial, SpotLight, StandardMaterial, SurfaceWeathering,
    blend_detail_normal, decode_detail_normal, detail_albedo_factor,
};
pub use mesh_opt::{FORSYTH_CACHE_SIZE, compute_acmr, optimize_vertex_cache_indices};
#[cfg(feature = "meshlets")]
pub use meshlet::{
    DEFAULT_LOD_ERROR_THRESHOLD_PX, DagCutResult, GpuMeshletMaterial, MAX_MESHLET_TRIANGLES,
    MAX_MESHLET_VERTICES, MeshletCluster, MeshletCullParams, MeshletDag, MeshletGroup,
    MeshletInstance, MeshletMaterialClass, MeshletMesh, MeshletMeshEntry, MeshletMicroDetail,
    MeshletStats, MeshletVisDebugMode, MeshletVisibilityMode, NUM_MESHLET_MATERIAL_CLASSES,
    build_meshlet_dag, build_meshlet_dag_indexed, decompose_world_cull_scale,
    is_cluster_backfacing, projected_sphere_error_px, select_dag_cut,
};
pub use offscreen::{
    CUBE_CAMERA_FACES, CubeCamera, CubeCameraId, Reflector, ReflectorEntry, RefreshPolicy,
    RenderTarget, RenderTargetId, ShadowMaterial, mirror_camera,
};
pub use oit::OitMode;
pub use origin::WorldOrigin;
pub use ply::{
    PlyAsset, PlyElement, PlyError, PlyFormat, PlyHeader, PlyLoadOptions, PlyProperty,
    PlyPropertyType, PlyScalarType, load_ply_from_path, parse_ply, parse_ply_header,
    parse_ply_with_options,
};
pub use png::{MAX_PNG_PIXELS, decode_png, encode_png};
pub use prefab::{
    DEFAULT_EDITOR_HISTORY_LIMIT, EditorCommand, EditorHistory, MAX_PREFAB_DEPTH,
    NodeSubtreeSnapshot, PREFAB_FORMAT_VERSION, PrefabCamera, PrefabDocument, PrefabError,
    PrefabInstance, PrefabLight, PrefabMaterial, PrefabMesh, PrefabNode, PrefabPrimitive,
    SavedNodeEntry,
};
pub use radiance_cache::{
    DEFAULT_SURFACE_CACHE_DIMS, MAX_SURFACE_CACHE_AXIS, MAX_SURFACE_CACHE_MIPS,
    MAX_SURFACE_CACHE_PROXIES, MAX_SURFACE_CACHE_VOXELS, MIN_SURFACE_CACHE_AXIS,
    SurfaceCacheConfig, SurfaceCacheMip, SurfaceCacheVolume, SurfaceProxy, SurfaceProxyShape,
};
#[cfg(feature = "weather-rain")]
pub use rain::RainConfig;
pub use raycast::{
    Aabb, AabbHit, Collider, ColliderShape, RayHit, Raycaster, TriangleHit, raycast_aabb,
    raycast_sphere, raycast_triangle,
};
pub use restir_di::{
    DEFAULT_RESTIR_INITIAL_CANDIDATES, DEFAULT_RESTIR_SPATIAL_PASSES, DEFAULT_RESTIR_SPATIAL_TAPS,
    DEFAULT_RESTIR_TEMPORAL_M_CAP, MAX_RESTIR_DI_LIGHTS, MAX_RESTIR_INITIAL_CANDIDATES,
    MAX_RESTIR_SPATIAL_PASSES, MAX_RESTIR_SPATIAL_TAPS, MIN_RESTIR_INITIAL_CANDIDATES,
    MIN_RESTIR_SPATIAL_TAPS, RestirDiConfig,
};
#[cfg(feature = "terrain-clipmaps")]
pub use scatter::HeightFieldSurface;
pub use scatter::{
    BiomeLayerKind, BiomeScatterOutput, BiomeScatterer, BiomeSurface,
    DEFAULT_IMPOSTOR_HANDOFF_DISTANCE, DEFAULT_IMPOSTOR_HYSTERESIS_BAND,
    DEFAULT_MAX_POISSON_POINTS, DEFAULT_POISSON_ATTEMPTS, ExclusionZone, HeightSampler,
    InstanceWindSample, LodHandoffSplit, MAX_POISSON_ATTEMPTS, MIN_POISSON_ATTEMPTS, PoissonDisk2D,
    ScatterInstance, ScatterLayer, ScatterLayerOutput, ScatterRule, ScatterWindField, WindVortex,
    scatter_fbm_2d,
};
pub use scene::{NodeId, SceneGraph, SceneNode, Transform};
pub use sdf_volume::{
    DEFAULT_DFAO_STEPS, DEFAULT_GLOBAL_SDF_RESOLUTION, DEFAULT_SDF_TRACE_STEPS, GlobalSdfConfig,
    GlobalSdfPrimitive, GlobalSdfVolume, MAX_GLOBAL_SDF_RESOLUTION, MAX_SDF_TRACE_STEPS,
    MIN_GLOBAL_SDF_RESOLUTION, MIN_SDF_TRACE_STEPS, SdfPrimitive, SdfPrimitiveShape,
    decode_sdf_f16, encode_sdf_f16, extract_scene_sdf_primitives,
};
pub use sequencer::{
    CameraShake, CameraShakeSample, CineEvent, CineKeyframe, CinePlayback, CinePose, CineSequencer,
    CineShot, CineStepOutput, DEFAULT_CINE_F_STOP, DEFAULT_CINE_FOV_RAD, DEFAULT_SHAKE_DECAY_RATE,
    DEFAULT_SHAKE_FREQUENCY_HZ, TimeDilationKey, frustum_line_segments,
};
pub use shallow_water::{
    DEFAULT_SHALLOW_WATER_DAMPING, DEFAULT_SHALLOW_WATER_FOAM_DECAY, DEFAULT_SHALLOW_WATER_GRID,
    DEFAULT_SHALLOW_WATER_MAX_AMPLITUDE, DEFAULT_SHALLOW_WATER_REST_EPSILON,
    DEFAULT_SHALLOW_WATER_WAVE_SPEED, DEFAULT_SHALLOW_WATER_WORLD_SIZE, MAX_SHALLOW_WATER_GRID,
    MIN_SHALLOW_WATER_GRID, ShallowWaterBoundary, ShallowWaterConfig, ShallowWaterField,
};
pub use shape::{
    DEFAULT_CURVE_SEGMENTS, FillRule, MAX_CURVE_SEGMENTS, Path2D, Shape2D, ShapeGeometry,
    ShapePoints, shape_mesh, triangulate_polygon,
};
pub use skin::{
    DualQuat, MAX_SKIN_JOINTS, MorphTarget, Skeleton, SkinnedMesh, SkinnedMeshEntry, SkinningMode,
    evaluate_morph_vertices, normalize_skin_weights,
};
pub use splat::{
    GaussianSplat, GaussianSplatCloud, SH_C0, SPLAT_RECORD_BYTES, SplatDepthSorter,
    SplatTransparencyMode, load_splats_from_path, parse_ply_splats, parse_splat,
};
#[cfg(feature = "pbr-sss")]
pub use subsurface::{DEFAULT_SSS_FALLOFF, JADE_SSS_FALLOFF, MARBLE_SSS_FALLOFF, SubsurfaceConfig};
pub use sweep::{LatheGeometry, LatheOptions, TubeGeometry, TubeOptions, lathe_mesh, tube_mesh};
#[cfg(feature = "terrain-clipmaps")]
pub use terrain::{
    DEFAULT_TERRAIN_VT_CLIPMAP_LEVELS, DEFAULT_TERRAIN_VT_FINEST_TEXEL_M,
    DEFAULT_TERRAIN_VT_TILE_RESOLUTION, DEFAULT_TRIPLANAR_SLOPE_END, DEFAULT_TRIPLANAR_SLOPE_START,
    HeightField, MAX_HEIGHTFIELD_SIZE, MAX_TERRAIN_GRID_RESOLUTION, MAX_TERRAIN_RING_COUNT,
    MAX_TERRAIN_VT_CLIPMAP_LEVELS, MAX_TERRAIN_VT_TILE_RESOLUTION, MIN_HEIGHTFIELD_SIZE,
    MIN_TERRAIN_GRID_RESOLUTION, MIN_TERRAIN_RING_COUNT, MIN_TERRAIN_VT_CLIPMAP_LEVELS,
    MIN_TERRAIN_VT_TILE_RESOLUTION, TerrainConfig, TerrainDecal, TerrainDecalShape, TerrainPalette,
    TerrainVtDebugMode, VirtualTerrainConfig, hash_terrain_decals, toroidal_delta_texels,
};
pub use text::{
    DEFAULT_TEXT_CURVE_SEGMENTS, LayoutGlyph, SdfAtlasConfig, SdfFontAtlas, SdfGlyph,
    SdfTextGeometry, TextAlign, TextGeometry, TextGlyph, TextLayout, TextMesh, TextOptions,
    sdf_text_mesh, text_mesh,
};
pub use texture::{
    CompressedFamily, CompressedFormat, CompressedTexture, DEFAULT_STREAMING_EVICT_AFTER_FRAMES,
    DEFAULT_STREAMING_MIN_RESIDENT_DIM, DEFAULT_STREAMING_UPLOAD_BUDGET_BYTES,
    DEFAULT_STREAMING_VRAM_BUDGET_BYTES, MAX_ANISOTROPY, Texture2D, TextureFilter, TextureId,
    TextureLife, TextureStreamingConfig, TextureStreamingStats, TextureWrap, desired_mip_level,
    full_mip_level_count, mip_extent, projected_aabb_instance_footprint_px,
    projected_texture_footprint_px,
};
pub use vfx::{
    FlipbookAtlas, MAX_VFX_CURVE_KEYS, MAX_VFX_PARTICLES, VfxAlignment, VfxBlendMode,
    VfxColorCurve, VfxConfig, VfxEmitter, VfxEmitterEntry, VfxParticle, VfxSizeCurve,
};
pub use view::{
    BackgroundClickHandler, CameraView, Cx3d, HitEvent, HitHandler, HoverChangeHandler, Key3d,
    OrbitSpec, PointerOutcome, SceneHost,
};
#[cfg(feature = "virtual-shadows")]
pub use virtual_shadows::{
    DEFAULT_VSM_BIAS, DEFAULT_VSM_CLIPMAP_LEVELS, DEFAULT_VSM_FIRST_EXTENT,
    DEFAULT_VSM_NORMAL_BIAS, DEFAULT_VSM_PAGES_PER_CLIPMAP, DEFAULT_VSM_PCF_RADIUS,
    DEFAULT_VSM_PHYSICAL_POOL_PAGES, MAX_VSM_CLIPMAP_LEVELS, MAX_VSM_PAGES_PER_CLIPMAP,
    MAX_VSM_PHYSICAL_POOL_PAGES, MIN_VSM_CLIPMAP_LEVELS, MIN_VSM_PAGES_PER_CLIPMAP,
    MIN_VSM_PHYSICAL_POOL_PAGES, VSM_PAGE_GUARD_TEXELS, VSM_PAGE_INNER_TEXELS, VSM_PAGE_TEXELS,
    VirtualShadowConfig,
};
#[cfg(feature = "volumetric-fog")]
pub use volumetric_fog::{FogVolume, FogVolumeShape, MAX_FOG_VOLUMES, VolumetricFogConfig};
#[cfg(feature = "water-ripples")]
pub use water::{DEFAULT_RIPPLE_DAMPING, WaterRippleImpulse};
pub use water::{
    DEFAULT_TAA_REACTIVITY, Water, WaterCourse, WaterEntry, WaterSection, WaterSurface, WaveLayer,
    ripple_normal_map,
};
pub use weather_director::{
    DEFAULT_WEATHER_LATITUDE_RAD, DEFAULT_WEATHER_STIFFNESS, EvaluatedEnvironment, LightingPhase,
    WeatherPreset, WeatherState, WorldEnvironmentDirector, kelvin_to_linear_rgb,
};
#[cfg(feature = "foliage-wind")]
pub use wind::WindConfig;
#[cfg(feature = "wide-lines")]
pub use world::LineGlow;
pub use world::{
    AnchorProjection, BatchedMeshEntry, Group, InstancedMeshEntry, LineEntry, LineSegments,
    LineVertexData, Mesh, MeshEntry, NodeMut, Points, PointsEntry, PointsMaterial, RibbonCurve,
    Scene, Sprite, SpriteEntry, VatMesh, VatMeshEntry, VatSource,
};
pub use world_partition::{
    CellAssetRef, CellCoord, CellState, CellStepBudget, CellTransition, DEFAULT_CAMERA_CONE_BIAS,
    DEFAULT_MAX_LOADS_PER_STEP, DEFAULT_MAX_UNLOADS_PER_STEP, DEFAULT_PARTITION_CELL_SIZE,
    DEFAULT_PARTITION_HLOD_DISTANCE, DEFAULT_PARTITION_LOAD_RADIUS,
    DEFAULT_PARTITION_UNLOAD_RADIUS, MIN_PARTITION_CELL_SIZE, RegisteredCell, WorldPartition,
    WorldPartitionConfig, WorldPartitionStats, compute_cell_priority, spawn_bundle_entry_anchored,
    step_cell_state,
};
pub use xr::{
    DEFAULT_XR_FAR, DEFAULT_XR_IPD_METERS, DEFAULT_XR_NEAR, XrButtons, XrControllerState, XrEye,
    XrFov, XrHand, XrPose, XrStereoViews, XrView,
};

/// Re-export of the math library used throughout Relic's public API.
pub use glam;
