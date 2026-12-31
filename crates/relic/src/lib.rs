//! # Relic
//!
//! A small, portable, Three.js-style embeddable 3D engine for Rust built on [`wgpu`] and [`glam`].
//!
//! Relic gives you the pieces 3D viewports, UI compositors, editors, and interactive scenes
//! actually need — a hierarchical [`Scene`](core::Scene), [`PerspectiveCamera`](core::PerspectiveCamera)
//! and [`OrthographicCamera`](core::OrthographicCamera), [`BoxGeometry`](core::BoxGeometry) /
//! [`SphereGeometry`](core::SphereGeometry) / [`PlaneGeometry`](core::PlaneGeometry), PBR-style
//! [`StandardMaterial`](core::StandardMaterial) presets, [`Raycaster`](core::Raycaster) picking,
//! hardware-instanced [`Renderer`](render::Renderer), MSAA [`OffscreenTarget`](render::OffscreenTarget)
//! with [`BlitPass`](render::BlitPass) compositing, and deterministic damped springs — without an
//! ECS, an asset pipeline, or a mandatory window loop.
//!
//! | Module | Crate | GPU? |
//! |--------|-------|------|
//! | [`core`] | `relic-core` — keyed `Scene`, `NodeMut`, `SceneHost` / `Cx3d` (`.init_with` + `.sync_with` + `prune_scope`), `Mesh`, `VatMesh`, `GeometryVideo`, `SkinnedMesh`, `InstancedMesh`, `BatchedMesh`, `Lod`, `Bvh`, `Frustum`, `Curve` / `Shape2D` / `ExtrudeGeometry` / `TubeGeometry` / `LatheGeometry`, `Font` / `TextGeometry` / `SdfFontAtlas`, `AnimationMixer`, OBJ/glTF/GLB/`.hdr` loaders, `StandardMaterial` / `PhysicalMaterial`, `EnvironmentMap`, `TransformControls`, `DecalGeometry`, debug helpers, UI anchors, `ShaderMaterial`, `Texture2D`, lights, `Sprite`, `LineSegments`, `Points`, cameras, `Raycaster` | no |
//! | [`physics`] | `relic-physics` — deterministic `PhysicsWorld` (`RigidBody`, `PhysicsShape`, `DistanceJoint`, `HingeJoint`, raycast/sweep/character/vehicle queries), 1D/3D damped springs, `SpringCamera`, and the `MapControls` / `ArcballControls` / `FlyControls` camera rigs | no |
//! | `anim` | `relic-anim` (opt-in `feature = "anim"`) — topological `Rig`, `LocalPose` / `ModelPose`, `PoseClip` + `AnimEvent`, critically-damped `Inertializer`, `AnimStateMachine` + `BlendSpace1D` / `BlendSpace2D`, Two-Bone / FABRIK / Look-At IK, stride & orientation warping, `SpringBoneChain`, and `MotionDatabase` motion matching | no |
//! | `audio` | `relic-audio` (opt-in `feature = "audio"`) — deterministic 3D `AudioWorld`, `AudioClip`, `AudioListener`, `AudioSource`, binaural Woodworth ITD + head-shadow ILD panning, Doppler pitch shift, BVH-raycasted acoustic occlusion, `ReverbZone` / `ReverbPreset` stereo feedback reverb, and zero-allocation `mix_stereo` | no |
//! | [`render`] | `relic-render` — `Renderer`, `RenderStats`, `EmbeddedViewport`, `ViewportPool`, `IblCache` / `SkyboxPass` / `TransmissionGrabChain`, `EffectComposer` (+ `OutlineConfig`), `VatMeshPass`, `SkinnedMeshPass`, `InstancedMeshPass`, 16-tile CSM/omnidirectional `ShadowAtlas`, `ShaderPass`, `SpritePass`, `LinePass`, `PointsPass`, `SplatPass` (3D Gaussian splats), `RibbonPass`, `OffscreenTarget`, `BlitPass`, and opt-in `compute` (`GpuParticleSystem`, `GpuSpringCloth`) | yes |
//!
//! Most programs only need the [`prelude`]:
//!
//! ```
//! use relic::prelude::*;
//!
//! let mut scene = Scene::new().with_background(0x07080b);
//! let group = scene.add_group("pedestal", Transform::from_xyz(0.0, 0.4, -4.0));
//! let orb = scene.add_mesh_to(
//!     group,
//!     Mesh::new(SphereGeometry::new(0.6, 32), StandardMaterial::gold())
//!         .with_xyz(1.2, 0.8, 0.0),
//! );
//!
//! let center = scene.world_position(orb);
//! let camera = PerspectiveCamera::new(0.7, 16.0 / 9.0, 0.05, 100.0)
//!     .look_at(Vec3::new(0.0, 1.8, 2.0), center);
//! assert_eq!(
//!     scene.pick_screen(&camera, 640.0, 360.0, 1280.0, 720.0).map(|h| h.tag),
//!     Some(orb),
//! );
//! ```
//!
//! Or drive a zero-allocation retained keyed [`Scene`](core::Scene) with
//! [`SceneHost`](core::SceneHost) and [`Cx3d`](core::Cx3d) — populating static geometry once in
//! [`SceneHost::init_with`](core::SceneHost::init_with), mutating only `O(k)` changing nodes in
//! place via [`SceneHost::sync_with`](core::SceneHost::sync_with) and [`NodeMut`](core::NodeMut),
//! and handling clicks via key-delegated [`HitEvent`](core::HitEvent) callbacks:
//!
//! ```
//! use relic::prelude::*;
//!
//! #[derive(Default)]
//! struct StudioState {
//!     selected: bool,
//! }
//!
//! let mut state = StudioState::default();
//! let mut host = SceneHost::<StudioState>::new();
//! host.set_viewport_size(1280.0, 720.0);
//! host.on_click(|st, hit| {
//!     if hit.is_key("orb") {
//!         st.selected = !st.selected;
//!     }
//! });
//! host.init_with(|cx| {
//!     let checker = cx.texture_with("floor", || Texture2D::checkerboard(64, 8, 0x2a2f3a, 0x14171d));
//!     cx.set_background(0x07080b);
//!     cx.perspective_look_at(Vec3::new(0.0, 1.4, 4.5), Vec3::new(0.0, 0.6, 0.0), 0.65);
//!     cx.upsert_group("pedestal", Transform::IDENTITY);
//!     cx.upsert_mesh_in(
//!         "pedestal",
//!         "plinth",
//!         BoxGeometry::new(1.4, 0.3, 1.4),
//!         StandardMaterial::obsidian(),
//!     );
//!     cx.upsert_mesh_in(
//!         "pedestal",
//!         "orb",
//!         SphereGeometry::new(0.6, 32),
//!         StandardMaterial::gold().with_albedo_map(checker),
//!     )
//!     .set_xyz(0.0, 0.75, 0.0);
//! });
//! host.sync_with(&state, |s, cx| {
//!     let highlight = s.selected || cx.is_hovered("orb");
//!     if let Some(mut orb) = cx.node("orb") {
//!         orb.set_outlined(s.selected);
//!         if highlight {
//!             orb.set_material(StandardMaterial::amber_core());
//!         }
//!     }
//! });
//! let pin = host.project_anchor("orb", Vec3::ZERO).expect("orb projects");
//! assert_eq!(host.click(&mut state, pin.screen[0], pin.screen[1]), Some(Key3d::from("orb")));
//! assert!(state.selected);
//! ```
//!
//! Tier-1 scenes combine textures, shadow-casting lights, translucent glass, custom WGSL shaders,
//! sprites, lines, and particles — all rendered by the same [`Renderer`](render::Renderer):
//!
//! ```
//! use relic::prelude::*;
//!
//! let mut scene = Scene::new()
//!     .with_hemisphere_light(HemisphereLight::new(0x9ab8ff, 0x1a1410, 0.35))
//!     .with_directional_light(
//!         DirectionalLight::new(Vec3::new(-0.5, 0.9, 0.4), 1.1).with_cast_shadow(true),
//!     );
//! scene.add_spot_light(
//!     SpotLight::look_at(Vec3::new(3.0, 5.0, 2.0), Vec3::ZERO, 0xff8a3d, 3.0, 14.0, 0.5)
//!         .with_cast_shadow(true),
//! );
//! scene.add_point_light(PointLight::new(Vec3::new(-2.0, 1.5, 1.0), 0x38bdf8, 2.0, 6.0));
//!
//! let checker = scene.add_texture(Texture2D::checkerboard(256, 8, 0x2a2f3a, 0x14171d));
//! let bumps = scene.add_texture(Texture2D::normal_wave(256, 6.0, 0.8));
//! scene.add_mesh(Mesh::new(
//!     PlaneGeometry::new(12.0, 12.0),
//!     StandardMaterial::obsidian().with_albedo_map(checker).with_uv_scale(4.0, 4.0),
//! ));
//! let torus = scene.add_mesh(
//!     Mesh::new(
//!         TorusGeometry::new(0.8, 0.28, 32, 96),
//!         StandardMaterial::gold().with_normal_map(bumps),
//!     )
//!     .with_xyz(0.0, 1.3, 0.0),
//! );
//! scene.add_mesh(
//!     Mesh::new(SphereGeometry::new(1.6, 64), StandardMaterial::glass(0x9fd8ff, 0.25))
//!         .with_xyz(0.0, 1.3, 0.0)
//!         .with_pickable(false),
//! );
//! scene.add_mesh(
//!     Mesh::from_shader(
//!         CapsuleGeometry::new(0.35, 0.8, 12, 32),
//!         ShaderMaterial::from_fragment(
//!             "@fragment fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
//!                  let t = 0.5 + 0.5 * sin(in.world_pos.y * 8.0 + scene.time.x * 3.0);
//!                  return vec4<f32>(model.custom[0].rgb * t, 1.0);
//!              }",
//!         )
//!         .with_uniform_color_hex(0, 0xc084fc, 1.0),
//!     )
//!     .with_xyz(2.2, 1.0, 0.0),
//! );
//! let glow = scene.add_texture(Texture2D::radial_glow(128, 0xffc46b, 2.0));
//! scene.add_sprite(
//!     Sprite::from_hex(0.8, 0.8, 0xffffff, 1.0)
//!         .with_texture(glow)
//!         .additive()
//!         .with_pickable(false)
//!         .with_xyz(0.0, 3.0, 0.0),
//! );
//! scene.add_lines(LineSegments::grid(12.0, 24, 0x3a4150, 0.6));
//! scene.add_points(Points::new(
//!     (0..256)
//!         .map(|i| {
//!             let a = i as f32 * 0.37;
//!             Vec3::new(a.sin() * 4.0, 0.5 + (i % 7) as f32 * 0.3, a.cos() * 4.0)
//!         })
//!         .collect(),
//!     PointsMaterial::from_hex(0x7dd3fc, 0.06).additive(),
//! ));
//!
//! // Exact triangle picking: the ring is hit, the open center of the torus is not.
//! let ring = Ray::new(Vec3::new(0.8, 1.3, 5.0), Vec3::NEG_Z);
//! let hit = scene.pick(&ring).filter(|h| h.tag == torus);
//! assert!(hit.is_some_and(|h| (0.0..=1.0).contains(&h.uv.x) && h.face_index.is_some()));
//! let hole = Ray::new(Vec3::new(0.0, 1.3, 5.0), Vec3::NEG_Z);
//! assert_ne!(scene.pick(&hole).map(|h| h.tag), Some(torus));
//! // renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
//! ```
//!
//! Tier-2 scenes add Wavefront `.obj`/`.mtl`, glTF 2.0 / `.glb`, and Stanford `.ply` / Gaussian
//! `.splat` loaders, `GltfExporter` /
//! `write_glb` export, skeletal skinning,
//! morph targets, `AnimationMixer`, 3-tier `Lod`, `Frustum` culling, SAH `Bvh` picking, and HDR
//! `EffectComposer` post-processing:
//!
//! ```no_run
//! use relic::prelude::*;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let gpu = GpuContext::headless()?;
//! let target = OffscreenTarget::new(&gpu.device, 1280, 720, TargetFormats::default());
//! let mut renderer = Renderer::new(&gpu.device, target.formats());
//!
//! let mut scene = Scene::new()
//!     .with_directional_light(DirectionalLight::new(Vec3::new(-0.5, 0.9, 0.4), 1.3).with_cast_shadow(true));
//! let mut mixer = AnimationMixer::new();
//!
//! let glb_bytes = GlbBuilder::new().build();
//! let gltf = parse_glb(&glb_bytes)?;
//! let instance = gltf.instantiate_animated_into(&mut scene, &mut mixer);
//! if let Some(&clip) = instance.clips.first() {
//!     mixer.play(clip);
//! }
//! mixer.update(1.0 / 60.0, &mut scene);
//!
//! // Any scene (or subtree) serializes back out to a self-contained `.glb` with PNG textures.
//! let exported = GltfExporter::new().with_clips(mixer.clips()).write_glb(&scene);
//! std::fs::write("scene.glb", exported)?;
//!
//! scene.add_lod(
//!     Lod::new(StandardMaterial::gold())
//!         .with_level(0.0, SphereGeometry::new(0.8, 64))
//!         .with_level(12.0, SphereGeometry::new(0.8, 24))
//!         .with_level(28.0, SphereGeometry::new(0.8, 10))
//!         .with_xyz(3.0, 1.0, 0.0),
//! );
//!
//! let camera = PerspectiveCamera::new(0.6, target.aspect(), 0.1, 100.0)
//!     .look_at(Vec3::new(0.0, 2.0, 6.0), Vec3::ZERO);
//! let mut composer =
//!     EffectComposer::with_config(&gpu.device, 1280, 720, 4, PostProcessConfig::default());
//! renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &camera, &target);
//! let _stats = renderer.stats();
//! # Ok(())
//! # }
//! ```
//!
//! Tier-3 & Tier-4 scenes add HDR `EnvironmentMap` split-sum IBL + skyboxes, `PhysicalMaterial`
//! (clearcoat, screen-space refractive transmission, Charlie velvet sheen, AO maps, `alpha_cutoff`),
//! 4-cascade CSM & 6-face omnidirectional `PointLight` shadows, interactive 3D `TransformControls`
//! gizmos, BVH-projected `DecalGeometry`, post-processed `OutlineConfig` selection outlines,
//! depth-tested 3D-to-2D `AnchorProjection` HUD pins, deterministic `PhysicsWorld` rigid bodies &
//! joints, and opt-in zero-copy WebGPU compute (`feature = "compute"`):
//!
//! ```
//! use relic::prelude::*;
//!
//! let hdr = EnvironmentMap::sunset_sky(32, 16, Vec3::new(0.4, 0.3, 0.85));
//! let mut scene = Scene::new()
//!     .with_environment(EnvironmentConfig::new(hdr).with_background_blur(0.15))
//!     .with_directional_light(
//!         DirectionalLight::new(Vec3::new(-0.4, 0.85, 0.35), 1.4)
//!             .with_cast_shadow(true)
//!             .with_csm(3, 45.0),
//!     );
//! scene.add_point_light(
//!     PointLight::new(Vec3::new(2.0, 2.5, 1.5), 0xffc46b, 4.0, 12.0).with_cast_shadow(true),
//! );
//!
//! let glass_orb = scene.add_mesh(
//!     Mesh::new(
//!         SphereGeometry::new(0.75, 32),
//!         PhysicalMaterial::refractive_glass(0xe0f2fe, 1.52, 0.05),
//!     )
//!     .with_xyz(0.0, 2.0, 0.0),
//! );
//! scene.set_outlined_nodes([glass_orb]);
//!
//! let mut gizmo = TransformControls::new().with_mode(GizmoMode::Translate);
//! gizmo.attach(glass_orb);
//! let camera = PerspectiveCamera::new(0.6, 16.0 / 9.0, 0.1, 80.0)
//!     .look_at(Vec3::new(0.0, 2.2, 6.0), Vec3::new(0.0, 1.2, 0.0));
//! let _gizmo_group = gizmo.sync_to_scene(&mut scene, &camera);
//! let anchor = scene.project_node_anchor(&camera, glass_orb, Vec3::Y * 0.9, 1280.0, 720.0);
//! assert!(anchor.is_some());
//!
//! let mut physics = PhysicsWorld::new();
//! physics.add_body(
//!     RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(8.0, 0.5, 8.0)))
//!         .with_xyz(0.0, -0.5, 0.0),
//! );
//! let body = physics.add_body(
//!     RigidBody::dynamic(PhysicsShape::sphere(0.75), 1.5)
//!         .with_xyz(0.0, 2.0, 0.0)
//!         .with_scene_node(glass_orb),
//! );
//! for _ in 0..90 {
//!     physics.step(1.0 / 60.0);
//! }
//! physics.sync_to_scene(&mut scene);
//! assert!(physics.body(body).is_some_and(|b| b.position.y < 1.0));
//! let _post = PostProcessConfig::default().with_outline(OutlineConfig::gold(2.5));
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(clippy::expect_used, clippy::panic)]

/// Character animation, spring inertialization, blend spaces, inverse kinematics, spring bones,
/// and motion matching (the `relic-anim` crate; requires the `anim` cargo feature).
#[cfg(feature = "anim")]
pub use relic_anim as anim;
/// Deterministic 3D spatial audio engine: binaural ITD/ILD panning, Doppler, BVH acoustic
/// occlusion, reverb zones, and zero-allocation stereo mixing (the `relic-audio` crate; requires
/// the `audio` cargo feature).
#[cfg(feature = "audio")]
pub use relic_audio as audio;
/// Procedural SDF character & creature synthesis, Dual Surface Nets, Geodesic Voxel Binding skin
/// weights, and morphology-agnostic IK locomotion (the `relic-character` crate; requires the
/// `character` cargo feature).
#[cfg(feature = "character")]
pub use relic_character as character;
pub use relic_core as core;
/// PNG / JPEG decoding into [`core::Texture2D`] (the `relic-image` crate; requires the `image`
/// cargo feature).
#[cfg(feature = "image")]
pub use relic_image as image;
/// Deterministic physics, springs, and camera rigs (the `relic-physics` crate; enabled by the
/// default `physics` cargo feature).
#[cfg(feature = "physics")]
pub use relic_physics as physics;
pub use relic_render as render;

pub use relic_core::glam;
pub use relic_render::wgpu;

/// The most commonly used Relic types in one import.
pub mod prelude {
    #[cfg(feature = "anim")]
    pub use relic_anim::{
        AnimBlackboard, AnimEvent, AnimGraph, AnimLayer, AnimParam, AnimParams, AnimPoseLayer,
        AnimStateMachine, AnimStateSource, AnimStepOutput, AnimTransition, ArmPose, AuditedState,
        BlendMode2D, BlendSample1D, BlendSample2D, BlendSpace1D, BlendSpace2D, BlendWeights1D,
        BoneInertialState, BoneJointLimit, BoneMask, BoneTrack, ClipAuditIssue, ClipAuditReport,
        ClipAuditThresholds, ClipBuilder, DEFAULT_INERTIAL_HALF_LIFE, DEFAULT_TRAJECTORY_HORIZONS,
        DeadBlender, Ease, Entry, EventTrack, FabrikConfig, Finger, FloatCompare, GaitCycle,
        GaitGenerator, GaitKind, GaitParams, GroundMotion, HandPose, HumanoidAnimator,
        HumanoidBone, HumanoidRig, HumanoidRigBuilder, IdleParams, Inertializer, JointAngleRange,
        JointAxis, JointLimitViolation, JointLimits, JumpParams, LayerBlendMode, LayerMode,
        LayeredAnimGraph, LegPose, LocalPose, LocomotionSet, LookAtBone, LookAtConfig,
        MAX_BLEND2D_ACTIVE, MOTION_FEATURE_DIM, ModelPose, MotionDatabase, MotionDatabaseBuilder,
        MotionFeature, MotionFeatureWeights, MotionFrameMeta, MotionMatchResult, MotionMatching,
        MotionQuery, OrientationWarpConfig, PoseBuilder, PoseClip, PoseMotion, Rig, RigBuilder,
        RigError, RootMotionDelta, RootMotionMode, RuleBuilder, RuleError, Side, SitParams,
        SpringBoneChain, SpringBoneCollider, SpringBoneConfig, StairParams, StrideWarpConfig,
        TrajectoryPredictor, Transition, TransitionAuditConfig, TransitionAuditReport,
        TransitionCondition, TransitionKind, TransitionQuality, TransitionRules, TwistHelper,
        TwoBoneIkConfig, apply_orientation_warp, apply_stride_warp, apply_twist_bone,
        apply_twist_chain, audit_clip, audit_clip_with_thresholds, audit_transitions,
        search_best_frame, solve_fabrik, solve_look_at_chain, solve_two_bone_ik,
    };
    #[cfg(feature = "audio")]
    pub use relic_audio::{
        AttenuationModel, AudioClip, AudioListener, AudioMixStats, AudioSource, AudioSourceId,
        AudioWorld, DEFAULT_SAMPLE_RATE, DEFAULT_SPEED_OF_SOUND, HEAD_RADIUS_METERS,
        MAX_ITD_SECONDS, OcclusionRay, PlaybackState, ReverbParams, ReverbPreset, ReverbShape,
        ReverbZone, ReverbZoneId,
    };
    #[cfg(feature = "character")]
    pub use relic_character::{
        BoneSegment, BottomStyle, CharacterSceneInstance, CreatureAnimator, CreatureBlueprint,
        CreatureMaterialPreset, DetailRegion, ExtractedSurface, Footwear, GeneratedCharacter,
        GeodesicBindConfig, HairStyle, HumanoidBodyParams, LimbChain, Loft, LoftSection, Outfit,
        SdfBlendOp, SdfEntry, SdfField, SdfGrid, SdfPrimitive, SkinBinding, SurfaceNetsConfig,
        TopStyle, build_creature, build_humanoid, compute_geodesic_skin_weights,
        extract_graded_surface_nets, extract_surface_nets, smax_poly, smin_gradient_controlled,
        smin_poly,
    };
    #[cfg(feature = "terrain-clipmaps")]
    pub use relic_core::HeightFieldSurface;
    #[cfg(feature = "wide-lines")]
    pub use relic_core::LineGlow;
    #[cfg(not(feature = "character"))]
    pub use relic_core::SdfPrimitive;
    #[cfg(feature = "pbr-strand")]
    pub use relic_core::StrandParams;
    #[cfg(feature = "foliage-wind")]
    pub use relic_core::WindConfig;
    pub use relic_core::color::{hex_rgb, linear_to_srgb, mix_rgb, shade_rgb, srgb_to_linear};
    pub use relic_core::glam::{DVec3, Mat4, Quat, Vec2, Vec3};
    pub use relic_core::point_aabb_distance_sq;
    #[cfg(feature = "audio-reactive")]
    pub use relic_core::{AUDIO_FFT_SIZE, AUDIO_SPECTRUM_BINS, AudioSpectrum};
    pub use relic_core::{
        Aabb, AabbHit, ActionId, AmbientCube, AmbientLight, AnchorProjection, AnimationAction,
        AnimationClip, AnimationMixer, ArcLengthTable, AssetBundle, AssetError, AtmosphereConfig,
        BUNDLE_FLAG_HAS_MESHLETS, BUNDLE_MAGIC, BUNDLE_VERSION, BackgroundClickHandler,
        BakeSettings, BatchedMesh, BatchedMeshEntry, Bevel, BiomeLayerKind, BiomeScatterOutput,
        BiomeScatterer, BiomeSurface, BlendMode, BoxGeometry, BoxHelper, BundleCookOptions,
        BundleEntry, BundleEntryKind, BundleError, BundleNode, BundlePrimitive, BundleReader,
        BundleScene, BundleSceneInstance, BundleWriter, Bvh, BvhHelper, BvhStats, BvhTraverseStats,
        CAUSTIC_INV_LAMBDA_UM2, CAUSTIC_WAVELENGTH_NM, Camera, CameraShake, CameraShakeSample,
        CameraView, CapsuleGeometry, CatmullRomCurve, CatmullRomCurve2, CatmullRomCurve3,
        CatmullRomKind, CausticConfig, CausticEmitter, CausticEmitterShape, CellAssetRef,
        CellCoord, CellState, CellStepBudget, CellTransition, CineEvent, CineKeyframe,
        CinePlayback, CinePose, CineSequencer, CineShot, CineStepOutput, ClipId, Collider,
        ColliderShape, ColorHookValues, CompressedFamily, CompressedFormat, CompressedTexture,
        ConeGeometry, ConvexFace, ConvexPolyhedron, CookedBvh, CookedBvhNode, CubeCamera,
        CubeCameraId, CubicBezierCurve, CubicBezierCurve2, CubicBezierCurve3, CubicKeyframes,
        CubicMorphValues, Curve, Curve2, Curve3, CurveFrames, CurvePath, CurvePath2, CurvePath3,
        CurvePoint, Cx3d, CylinderGeometry, DEFAULT_ALPHA_MIP_SCALE, DEFAULT_ARC_DIVISIONS,
        DEFAULT_CAMERA_CONE_BIAS, DEFAULT_CAUSTIC_MAP_RESOLUTION, DEFAULT_CAUSTIC_PHOTON_GRID,
        DEFAULT_CINE_F_STOP, DEFAULT_CINE_FOV_RAD, DEFAULT_CREASE_ANGLE, DEFAULT_CURVE_SEGMENTS,
        DEFAULT_DECAL_NORMAL_OFFSET, DEFAULT_DEFORMABLE_MESH_SUBDIVISIONS,
        DEFAULT_DEFORMABLE_RESOLUTION, DEFAULT_DFAO_STEPS, DEFAULT_GLOBAL_SDF_RESOLUTION,
        DEFAULT_IMPOSTOR_GRID_SIZE, DEFAULT_IMPOSTOR_HANDOFF_DISTANCE,
        DEFAULT_IMPOSTOR_HYSTERESIS_BAND, DEFAULT_IMPOSTOR_TILE_SIZE, DEFAULT_MAX_LOADS_PER_STEP,
        DEFAULT_MAX_POISSON_POINTS, DEFAULT_MAX_UNLOADS_PER_STEP, DEFAULT_PARTITION_CELL_SIZE,
        DEFAULT_PARTITION_HLOD_DISTANCE, DEFAULT_PARTITION_LOAD_RADIUS,
        DEFAULT_PARTITION_UNLOAD_RADIUS, DEFAULT_POISSON_ATTEMPTS, DEFAULT_SDF_TRACE_STEPS,
        DEFAULT_SHAKE_DECAY_RATE, DEFAULT_SHAKE_FREQUENCY_HZ, DEFAULT_SHALLOW_WATER_DAMPING,
        DEFAULT_SHALLOW_WATER_FOAM_DECAY, DEFAULT_SHALLOW_WATER_GRID,
        DEFAULT_SHALLOW_WATER_MAX_AMPLITUDE, DEFAULT_SHALLOW_WATER_REST_EPSILON,
        DEFAULT_SHALLOW_WATER_WAVE_SPEED, DEFAULT_SHALLOW_WATER_WORLD_SIZE,
        DEFAULT_STREAMING_EVICT_AFTER_FRAMES, DEFAULT_STREAMING_MIN_RESIDENT_DIM,
        DEFAULT_STREAMING_UPLOAD_BUDGET_BYTES, DEFAULT_STREAMING_VRAM_BUDGET_BYTES,
        DEFAULT_SURFACE_CACHE_DIMS, DEFAULT_TEXT_CURVE_SEGMENTS, DEFAULT_WEATHER_LATITUDE_RAD,
        DEFAULT_WEATHER_STIFFNESS, DEFAULT_XR_FAR, DEFAULT_XR_IPD_METERS, DEFAULT_XR_NEAR, Decal,
        DecalEntry, DecalGeometry, DecalMode, DecalProjector, DeformImprint,
        DeformableSurfaceConfig, DeformableSurfaceField, DeformableSurfacePreset, DetailMap,
        DirectionalLight, DiscAreaLight, EllipseCurve, EnvPreset, EnvironmentConfig,
        EnvironmentMap, EvaluatedEnvironment, ExclusionZone, ExtrudeGeometry, ExtrudeOptions,
        EyeParams, FillRule, FlipbookAtlas, Fog, Font, FontError, FractureBond, FractureConfig,
        FracturePattern, FractureShard, Frustum, FrustumPlane, GIZMO_COLOR_HIGHLIGHT,
        GIZMO_COLOR_X, GIZMO_COLOR_XYZ, GIZMO_COLOR_Y, GIZMO_COLOR_Z, GaussianSplat,
        GaussianSplatCloud, Geometry, GeometryVideo, GeometryVideoConfig,
        GeometryVideoDecodeScratch, GeometryVideoError, GizmoAxis, GizmoMode, GizmoSpace,
        GlbBuilder, GlobalSdfConfig, GlobalSdfPrimitive, GlobalSdfVolume, GltfAnimatedInstance,
        GltfAsset, GltfExporter, GltfImageFormat, GltfLoadOptions, GltfSceneInstance, GlyphId,
        GlyphOutline, GlyphPoint, Group, HeightSampler, HemisphereLight, HitEvent, HitHandler,
        HoverChangeHandler, ImageDecoder, ImportedAlphaMode, ImportedAnimation,
        ImportedAnimationChannel, ImportedChannelProperty, ImportedImage, ImportedInterpolation,
        ImportedMaterial, ImportedMesh, ImportedMorphTarget, ImportedNode, ImportedPrimitive,
        ImportedScene, ImportedSkin, ImportedTexture, ImpostorAtlas, ImpostorBakeConfig,
        ImpostorBakePart, ImpostorInstance, InstanceBvh, InstanceWindSample, InstancedMesh,
        InstancedMeshEntry, Interpolation, IrradianceVolume, Key3d, KeyframeTrack, LatheGeometry,
        LatheOptions, LayerBlendMode as MaterialLayerBlendMode, LayoutGlyph, LightHelper,
        LightingPhase, Lightmap, LightmapBake, LightmapFilter, LightmapPlacement, LineCurve,
        LineCurve2, LineCurve3, LineEntry, LineSegments, LineVertexData, Lod, LodEntry,
        LodHandoffSplit, LodLevel, LodSelection, LodThreshold, LoopMode, MAX_ANISOTROPY,
        MAX_BUNDLE_ENTRIES, MAX_BUNDLE_NAME_LEN, MAX_CAUSTIC_EMITTERS,
        MAX_CAUSTIC_MAP_RESOLUTION, MAX_CAUSTIC_PHOTON_GRID, MAX_CURVE_SEGMENTS,
        MAX_DEFORMABLE_MESH_SUBDIVISIONS, MAX_DEFORMABLE_RESOLUTION, MAX_GLOBAL_SDF_RESOLUTION,
        MAX_IMPOSTOR_GRID_SIZE, MAX_IMPOSTOR_TILE_SIZE, MAX_IRRADIANCE_ATLAS_EXTENT,
        MAX_POISSON_ATTEMPTS, MAX_SDF_TRACE_STEPS, MAX_SHALLOW_WATER_GRID, MAX_SKIN_JOINTS,
        MAX_SUBMESH_VERTICES, MAX_SURFACE_CACHE_AXIS, MAX_SURFACE_CACHE_MIPS,
        MAX_SURFACE_CACHE_PROXIES, MAX_SURFACE_CACHE_VOXELS, MAX_VFX_CURVE_KEYS, MAX_VFX_PARTICLES,
        MIN_CAUSTIC_MAP_RESOLUTION, MIN_CAUSTIC_PHOTON_GRID, MIN_DEFORMABLE_MESH_SUBDIVISIONS,
        MIN_DEFORMABLE_RESOLUTION, MIN_GLOBAL_SDF_RESOLUTION, MIN_IMPOSTOR_GRID_SIZE,
        MIN_IMPOSTOR_TILE_SIZE, MIN_PARTITION_CELL_SIZE, MIN_POISSON_ATTEMPTS, MIN_SDF_TRACE_STEPS,
        MIN_SHALLOW_WATER_GRID, MIN_SURFACE_CACHE_AXIS, MarschnerHairParams, Material,
        MaterialLayer, MaterialLayerBlend, Mesh, MeshData, MeshEncoding, MeshEntry,
        MeshPhysicalMaterial, MeshSectionInfo, MeshletSummary, MorphTarget, NodeId, NodeMut,
        ObjAsset, ObjObject, ObjSubmesh, OctahedralBlend, OctahedralImpostor,
        OctahedralImpostorEntry, OctahedralMode, OitMode, OrbitSpec, OrthographicCamera, Parallax,
        Path2D, PerspectiveCamera, PhysicalMaterial, PlaneGeometry, PlyAsset, PlyError, PlyFormat,
        PlyHeader, PlyLoadOptions, PointLight, PointerOutcome, Points, PointsEntry, PointsMaterial,
        PoissonDisk2D, Projection, QuadraticBezierCurve, QuadraticBezierCurve2,
        QuadraticBezierCurve3, Ray, RayHit, Raycaster, RectAreaLight, Reflector, ReflectorEntry,
        RefreshPolicy, RegisteredCell, RenderTarget, RenderTargetId, RestirDiConfig, RibbonCurve,
        ScatterInstance, ScatterLayer, ScatterLayerOutput, ScatterRule, ScatterWindField, Scene,
        SceneGraph, SceneHost, SceneNode, SdfAtlasConfig, SdfFontAtlas, SdfGlyph,
        SdfPrimitiveShape, SdfTextGeometry, ShaderMaterial, ShadowMaterial, ShallowWaterBoundary,
        ShallowWaterConfig, ShallowWaterField, Shape2D, ShapeGeometry, ShapePoints, Skeleton,
        SkeletonHelper, SkinnedMesh, SkinnedMeshEntry, SphereGeometry, SplatDepthSorter,
        SplatTransparencyMode, SpotLight, Sprite, SpriteEntry, StandardMaterial,
        SurfaceCacheConfig, SurfaceCacheMip, SurfaceCacheVolume, SurfaceProxy, SurfaceProxyShape,
        SurfaceWeathering, SweepOptions, TextAlign, TextGeometry, TextGlyph, TextLayout, TextMesh,
        TextOptions, Texture2D, TextureFilter, TextureId, TextureSectionInfo,
        TextureStreamingConfig, TextureStreamingStats, TextureWrap, TimeDilationKey, TorusGeometry,
        TrackTarget, TrackValues, Transform, TransformControls, TriangleHit, TubeAreaLight,
        TubeGeometry, TubeOptions, UnwrapOptions, VatMesh, VatMeshEntry, VatSource, Vertex,
        VfxAlignment, VfxBlendMode, VfxColorCurve, VfxConfig, VfxEmitter, VfxEmitterEntry,
        VfxParticle, VfxSizeCurve, VoronoiFracturer, Water, WaterCourse, WaterEntry, WaterSection,
        WaterSurface, WaveLayer, WeatherPreset, WeatherState, WindVortex, WorldEnvironmentDirector,
        WorldOrigin, WorldPartition, WorldPartitionConfig, WorldPartitionStats, XrButtons,
        XrControllerState, XrEye, XrFov, XrHand, XrPose, XrStereoViews, XrView,
        bake_irradiance_volume, bake_lightmaps, bake_scene_lightmaps, bounding_sphere_of_aabb,
        box_mesh, capsule_mesh, cauchy_ior_rgb, compute_cell_priority, cone_mesh, crc32_checksum,
        cubemap_face_direction, cylinder_mesh, dct2_orthonormal, decal_mesh, decode_png,
        decode_sdf_f16, desired_mip_level, encode_png, encode_sdf_f16, evaluate_morph_vertices,
        extract_scene_sdf_primitives, extrude_along_mesh, extrude_mesh, fnv1a_64,
        frustum_line_segments, full_mip_level_count, generate_lightmap_uvs, hemi_oct_decode,
        hemi_oct_encode, idct2_orthonormal, impostor_cell_basis, kelvin_to_linear_rgb, lathe_mesh,
        load_font_from_path, load_glb_from_path, load_glb_from_path_with_options,
        load_gltf_from_path, load_gltf_from_path_with_options, load_hdr_from_path,
        load_obj_from_path, load_ply_from_path, load_splats_from_path, mip_extent, mirror_camera,
        normalize_skin_weights, oct_decode, oct_encode, pack_vat_position_texture, parse_glb,
        parse_glb_with_options, parse_gltf, parse_gltf_with_options, parse_gltf_with_resolver,
        parse_hdr, parse_mtl, parse_obj, parse_obj_with_mtl, parse_ply, parse_ply_header,
        parse_ply_splats, parse_ply_with_options, parse_splat, plane_mesh,
        projected_aabb_instance_footprint_px, projected_texture_footprint_px, raycast_aabb,
        raycast_aabb_distance, raycast_sphere, raycast_triangle, scatter_fbm_2d, sdf_text_mesh,
        shape_mesh, spawn_bundle_entry_anchored, sphere_mesh, step_cell_state, text_mesh,
        torus_mesh, transform_aabb, triangulate_polygon, tube_mesh, unpack_vat_position_texture,
        unwrap_lightmap_uvs, vat_carrier_mesh, write_glb, write_hdr, write_obj,
    };
    #[cfg(feature = "dynamic-bounce")]
    pub use relic_core::{
        BounceEmitter, BounceLightSample, DEFAULT_BOUNCE_DAMPING, DEFAULT_BOUNCE_NORMAL_OFFSET,
        DynamicBounceConfig, DynamicBounceSolver, MAX_BOUNCE_CONE_RAYS, MAX_DYNAMIC_BOUNCE_LIGHTS,
    };
    #[cfg(feature = "water-ripples")]
    pub use relic_core::{DEFAULT_RIPPLE_DAMPING, WaterRippleImpulse};
    pub use relic_core::{
        DEFAULT_SHALLOW_WATER_DAMPING, DEFAULT_SHALLOW_WATER_FOAM_DECAY,
        DEFAULT_SHALLOW_WATER_GRID, DEFAULT_SHALLOW_WATER_MAX_AMPLITUDE,
        DEFAULT_SHALLOW_WATER_REST_EPSILON, DEFAULT_SHALLOW_WATER_WAVE_SPEED,
        DEFAULT_SHALLOW_WATER_WORLD_SIZE, MAX_SHALLOW_WATER_GRID, MIN_SHALLOW_WATER_GRID,
        ShallowWaterBoundary, ShallowWaterConfig, ShallowWaterField,
    };
    #[cfg(feature = "ktx2")]
    pub use relic_image::decode_ktx2;
    #[cfg(feature = "webp")]
    pub use relic_image::decode_webp;
    #[cfg(feature = "image")]
    pub use relic_image::{
        DecodeLimits, ImageError, ImageFormat, Texture2DImageExt, decode_image, image_decoder,
    };
    #[cfg(feature = "physics")]
    pub use relic_physics::{
        ArcballControls, ArcballDrag, BodyType, BuoyancyConfig, BuoyancyPontoon, BuoyancyStepStats,
        BuoyantBody, CachedTriangle, CharacterController, CharacterControllerConfig,
        CharacterMoveInput, CharacterMoveResult, ColliderMaterial, ConeTwistJoint, ContactManifold,
        ContactPoint, ContactRefresh, CrowdAgent, CrowdAgentConfig, CrowdAgentId, CrowdAgentState,
        CrowdObstacleSegment, CrowdSimulator, DEFAULT_BUOYANCY_ANGULAR_DRAG,
        DEFAULT_BUOYANCY_FLOW_DRAG, DEFAULT_BUOYANCY_LINEAR_DRAG, DEFAULT_FATTEN_MARGIN,
        DEFAULT_FLUID_DENSITY, DestructibleBody, DestructibleConfig, DestructibleState,
        DistanceJoint, DynamicAabbTree, DynamicBvh, DynamicBvhProxyId, DynamicBvhUpdate,
        FlyControls, FlyInput, FootGroundOutput, FootGroundSample, FootGroundSolver,
        HUMANOID_STANDING_PELVIS_HEIGHT, HingeJoint, HumanoidRagdollBone, ImpactOutcome, JointId,
        KinematicCharacterController, MAX_MANIFOLD_POINTS, MapControls, MapDrag, NavMesh,
        NavMeshBuilder, NavMeshConfig, NavNearestPoint, NavPath, NavPoly, NavPolyId, NavRayHit,
        NavWaypointKind, OffMeshLink, OffMeshLinkId, POSITION_BETA, POSITION_SLOP, PhysicsRayHit,
        PhysicsShape, PhysicsWorld, PointerButton, PointerEvent, PontoonProfile, Ragdoll,
        RagdollBone, RagdollBuilder, RagdollJointLimit, RagdollMode, RigidBody, RigidBodyId,
        SEAWATER_FLUID_DENSITY, ShardState, SpringCamera, SpringValue, SpringVec3, SweepHit,
        TriBvhNode, TriMeshBvh, WheelSuspensionSample, apply_buoyancy_step,
        apply_buoyancy_step_with_config, arcball_point, closest_point_on_triangle,
        closest_points_segment_segment, collide_bodies, collide_shapes, evaluate_body_submergence,
    };
    #[cfg(feature = "weather-rain")]
    pub use relic_render::RainConfig;
    #[cfg(all(feature = "dynamic-gi", feature = "compute"))]
    pub use relic_render::supports_dynamic_gi_compute;
    #[cfg(all(feature = "water", feature = "compute"))]
    pub use relic_render::supports_spectral_caustics_compute;
    pub use relic_render::wgpu;
    #[cfg(feature = "aerial-perspective")]
    pub use relic_render::{
        AERIAL_PERSPECTIVE_LUT_SIZE, AerialPerspectiveConfig, AerialPerspectiveSources,
    };
    pub use relic_render::{
        BINDLESS_TEXTURE_FEATURES, BINDLESS_TEXTURE_SLOTS, BOKEH_SENSOR_HEIGHT_M,
        BindlessDrawBatch, BindlessDrawInstance, BindlessLighting, BindlessMeshId,
        BindlessMeshPass, BindlessTextureTable, BlitPass, BlitSource, BloomConfig, BokehConfig,
        CLOUD_SHADOW_MAP_FORMAT, CLOUD_SHADOW_MAP_SIZE, CameraBinding, ColorHook, ColorHookBinding,
        ColorHookError, ContactShadowConfig, CpuFrameTimings, DEFAULT_BINDLESS_LOD_DISTANCES,
        DEFAULT_COLOR_FORMAT, DEFAULT_RESTIR_INITIAL_CANDIDATES, DEFAULT_RESTIR_SPATIAL_PASSES,
        DEFAULT_RESTIR_SPATIAL_TAPS, DEFAULT_RESTIR_TEMPORAL_M_CAP, DEFAULT_SAMPLES,
        DEFAULT_SHADOW_BIAS, DEFAULT_TSR_BASE_JITTER_PHASES, DEFAULT_TSR_DISOCCLUSION_BOOST,
        DEFAULT_TSR_HISTORY_CLAMP_GAMMA, DEFAULT_TSR_SHARPNESS, DEFAULT_UPSCALE_SHARPNESS,
        DEPTH_FORMAT, DefaultTextures, DeformableSurfacePass, DeformableSurfaceUniforms, DummyIbl,
        EffectComposer, EmbeddedViewport, FROXEL_GRID_X, FROXEL_GRID_Y, FROXEL_GRID_Z,
        FilmGrainConfig, FroxelFogConfig, FroxelFogLights, FroxelFogSources,
        GLOBAL_SDF_VOLUME_FORMAT, GPU_TIMING_FEATURES, GpuBlendMode, GpuContext, GpuContextOptions,
        GpuCullBounds, GpuDrivenBindlessConfig, GpuDrivenBindlessCuller, GpuDrivenBindlessStats,
        GpuFilterMode, GpuImpostorAtlas, GpuImpostorInstance, GpuLight, GpuOcclusionConfig,
        GpuOcclusionStats, GpuRestirBvhNode, GpuRestirLight, GpuShadowSlot, GpuSpotGobo,
        GpuTexture2D, GpuTextureDesc, GpuTimingDetail, GpuTimings, GpuWrapMode, IBL_BRDF_LUT_SIZE,
        IBL_IRRADIANCE_SIZE, IBL_SPECULAR_MIPS, IBL_SPECULAR_SIZE, IblCache, IblEnvironment,
        ImpostorDrawParams, ImpostorPass, ImpostorUniforms, InstanceData, InstancedMeshPass,
        LightShaftConfig, LightShaftLights, LightShaftSources, Lighting, LineBlend, LinePass,
        LineUniforms, LineVertex, MAX_BINDLESS_LOD_LEVELS, MAX_BINDLESS_TEXTURE_SLOTS,
        MAX_BLOOM_MIPS, MAX_CONTACT_SHADOW_STEPS, MAX_DEFORMABLE_LOCAL_LIGHTS, MAX_FROXEL_LIGHTS,
        MAX_LIGHT_SHAFT_LIGHTS, MAX_LIGHT_SHAFT_STEPS, MAX_LIGHTS, MAX_RADIANCE_CASCADES,
        MAX_RESTIR_BVH_LEAVES, MAX_RESTIR_BVH_NODES, MAX_RESTIR_DI_LIGHTS,
        MAX_RESTIR_INITIAL_CANDIDATES, MAX_RESTIR_SPATIAL_PASSES, MAX_RESTIR_SPATIAL_TAPS,
        MAX_SDF_REFLECTION_STEPS, MAX_SHADOW_MAPS, MAX_SMAA_SEARCH_STEPS, MAX_SPOT_GOBOS,
        MAX_SSR_STEPS, MAX_TAA_SAMPLES, MAX_TAA_SETTLE_FRAMES, MAX_TSR_JITTER_PHASES,
        MIN_RADIANCE_CASCADES, MIN_RESTIR_INITIAL_CANDIDATES, MIN_RESTIR_SPATIAL_TAPS,
        MIN_TSR_RENDER_SCALE, MULTI_DRAW_INDIRECT_COUNT_FEATURES, MULTISAMPLE_ARRAY_FEATURES,
        MULTIVIEW_FEATURES, MaterialBindGroup, MeshPipelineKey, MipGenerator, OUTLINE_MASK_FORMAT,
        OcclusionIblSources, OffscreenTarget, OutlineConfig, OutlineMaskPipeline,
        PIPELINE_CACHE_FEATURES, PointInstance, PointsPass, PointsUniforms, PostProcessConfig,
        PrimBlendMode, RadianceCascadesConfig, RelicModel, RelicPipelineCache, RelicScene,
        RenderError, RenderPassFrame, RenderPassHook, RenderPassId, RenderPassSetup,
        RenderPassStage, RenderStats, Renderer, Reservoir, RestirDiPass, RestirDiStats,
        RestirUniforms, RibbonPass, RibbonVertex, SHADER_PRELUDE_WGSL, SHADER_PROBE_LIGHT_WGSL,
        SHADOW_ATLAS_SIZE, STBN_LUT_FORMAT, STBN_LUT_SIZE, SceneLighting, SceneRenderer,
        SceneUniforms, SdfReflectionsConfig, SdfShadowsPass, SdfShadowsStats, SdfShadowsUniforms,
        ShaderDrawCall, ShaderPass, ShadowAtlas, ShadowPass, ShadowQuality, ShadowTile,
        SkyboxParams, SkyboxPass, SmaaConfig, SpatialUpscalePass, SpriteInstance, SpritePass,
        SpriteUniforms, SsaoConfig, SsrConfig, SsrSurfacePipeline, TAA_REACTIVE_MASK_FORMAT,
        TEXTURE_COMPRESSION_FEATURES, TRANSMISSION_GRAB_MIPS, TaaConfig, TargetFormats,
        TextureBudget, ToneMapping, TransmissionGrabChain, TsrConfig, TsrPreset, TsrStage,
        UpscaleConfig, UpscaleFilter, VfxInstance, VfxPass, VfxUniforms, ViewportPool,
        VignetteConfig, WBOIT_ACCUM_FORMAT, WBOIT_REVEAL_FORMAT, WarmBudget, WarmProgress,
        WboitTargets, bent_specular_occlusion, build_sdf_shadows_wgsl, csm_directional_matrices,
        directional_shadow_matrix, normalize_multiview_samples, point_light_shadow_matrices,
        push_polyline_ribbon, push_ribbon, push_transformed_segments, specular_occlusion,
        spot_shadow_matrix, stbn_tile_rgba8, supported_bindless_texture_features,
        supported_gpu_timing_features, supported_multi_draw_indirect_count_features,
        supported_multisample_array_features, supported_multiview_features,
        supported_pipeline_cache_features, supported_texture_compression,
        supports_bindless_textures, supports_compressed_format, supports_gpu_timings,
        supports_multi_draw_indirect_count, supports_multisample_array, supports_multiview,
        supports_multiview_samples, supports_pipeline_cache,
    };
    #[cfg(feature = "water")]
    pub use relic_render::{
        CAUSTIC_MAP_FORMAT, CausticUniforms, GpuCausticEmitter, GpuCausticPhoton,
        GpuCausticReceiver, MAX_CAUSTIC_RECEIVERS, SpectralCausticsPass, SpectralCausticsStats,
    };
    #[cfg(feature = "postfx-cinematic")]
    pub use relic_render::{CinematicPostConfig, MAX_MOTION_BLUR_SAMPLES, MIN_MOTION_BLUR_SAMPLES};
    #[cfg(feature = "compute")]
    pub use relic_render::{
        ClothParams, ClothPins, GpuClothVertex, GpuColliderBody, GpuColliderShape, GpuCullReadback,
        GpuParticleParams, GpuParticleSystem, GpuSimParticle, GpuSpringCloth, HIZ_FORMAT,
        HiZPyramid, MAX_GPU_COLLIDER_PRIMITIVES, MAX_HIZ_MIPS, RestirGbufferPipelines,
        supports_compute, supports_restir_di_compute,
    };
    #[cfg(feature = "dust-motes")]
    pub use relic_render::{
        DEFAULT_DUST_MOTE_COUNT, DEFAULT_DUST_MOTE_TINT_HEX, DUST_MOTE_TRIANGLES,
        DUST_MOTE_VERTICES, DustMotesConfig, DustMotesPass, DustMotesUniforms, MAX_DUST_MOTE_SIZE,
        MAX_DUST_MOTE_SPOTS, MAX_DUST_MOTES, MIN_DUST_MOTE_SIZE,
    };
    #[cfg(feature = "dynamic-gi")]
    pub use relic_render::{
        DEFAULT_DYNAMIC_GI_GRID_DIMS, DYNAMIC_GI_IRRADIANCE_OCT_SIZE, DYNAMIC_GI_MOMENTS_OCT_SIZE,
        DynamicGiConfig, DynamicGiPass, DynamicGiStats, DynamicGiUniforms, GpuGiLight, GpuGiProxy,
        MAX_DYNAMIC_GI_AXIS, MAX_DYNAMIC_GI_LIGHTS, MAX_DYNAMIC_GI_PROBES, MAX_DYNAMIC_GI_PROXIES,
        MAX_DYNAMIC_GI_RAYS_PER_PROBE, MIN_DYNAMIC_GI_AXIS, MIN_DYNAMIC_GI_RAYS_PER_PROBE,
    };
    #[cfg(feature = "meshlets")]
    pub use relic_render::{
        DEFAULT_LOD_ERROR_THRESHOLD_PX, DagCutResult, GpuMeshletCluster, GpuMeshletMaterial,
        GpuMeshletVertex, MAX_MESHLET_TRIANGLES, MAX_MESHLET_VERTICES, MeshletCluster,
        MeshletConfig, MeshletCullParams, MeshletDag, MeshletDrawUniforms, MeshletGroup,
        MeshletInstance, MeshletMaterialClass, MeshletMesh, MeshletMeshEntry, MeshletMicroDetail,
        MeshletPass, MeshletStats, MeshletVisDebugMode, MeshletVisibilityMode,
        NUM_MESHLET_MATERIAL_CLASSES, build_meshlet_dag, build_meshlet_dag_indexed,
        is_cluster_backfacing, projected_sphere_error_px, select_dag_cut,
    };
    #[cfg(feature = "pbr-sss")]
    pub use relic_render::{
        DEFAULT_SSS_FALLOFF, JADE_SSS_FALLOFF, MARBLE_SSS_FALLOFF, SubsurfaceConfig,
    };
    #[cfg(feature = "terrain-clipmaps")]
    pub use relic_render::{
        DEFAULT_TERRAIN_VT_CLIPMAP_LEVELS, DEFAULT_TERRAIN_VT_FINEST_TEXEL_M,
        DEFAULT_TERRAIN_VT_TILE_RESOLUTION, DEFAULT_TRIPLANAR_SLOPE_END,
        DEFAULT_TRIPLANAR_SLOPE_START, HeightField, MAX_HEIGHTFIELD_SIZE,
        MAX_TERRAIN_GRID_RESOLUTION, MAX_TERRAIN_RING_COUNT, MAX_TERRAIN_VT_CLIPMAP_LEVELS,
        MAX_TERRAIN_VT_TILE_RESOLUTION, MIN_HEIGHTFIELD_SIZE, MIN_TERRAIN_GRID_RESOLUTION,
        MIN_TERRAIN_RING_COUNT, MIN_TERRAIN_VT_CLIPMAP_LEVELS, MIN_TERRAIN_VT_TILE_RESOLUTION,
        TerrainConfig, TerrainDecal, TerrainDecalShape, TerrainPalette, TerrainPass,
        TerrainUniforms, TerrainVtClipmap, TerrainVtDebugMode, TerrainVtStats, TerrainVtUniforms,
        VirtualTerrainConfig, hash_terrain_decals, toroidal_delta_texels,
    };
    #[cfg(feature = "virtual-shadows")]
    pub use relic_render::{
        DEFAULT_VSM_BIAS, DEFAULT_VSM_CLIPMAP_LEVELS, DEFAULT_VSM_FIRST_EXTENT,
        DEFAULT_VSM_NORMAL_BIAS, DEFAULT_VSM_PAGES_PER_CLIPMAP, DEFAULT_VSM_PCF_RADIUS,
        DEFAULT_VSM_PHYSICAL_POOL_PAGES, GpuVsmClipmap, MAX_VSM_CLIPMAP_LEVELS,
        MAX_VSM_PAGES_PER_CLIPMAP, MAX_VSM_PHYSICAL_POOL_PAGES, MAX_VSM_TOTAL_VIRTUAL_PAGES,
        MIN_VSM_CLIPMAP_LEVELS, MIN_VSM_PAGES_PER_CLIPMAP, MIN_VSM_PHYSICAL_POOL_PAGES,
        VSM_PAGE_GUARD_TEXELS, VSM_PAGE_INNER_TEXELS, VSM_PAGE_RENDERED_THIS_FRAME_BIT,
        VSM_PAGE_RESIDENT_BIT, VSM_PAGE_TABLE_VEC4S, VSM_PAGE_TEXELS, VSM_SHADOW_SLOT_SENTINEL,
        VSM_UNIFORM_BINDING, VirtualShadowConfig, VirtualShadowPass, VirtualShadowStats,
        VsmUniforms, pack_vsm_page_entry,
    };
    #[cfg(feature = "decals")]
    pub use relic_render::{DecalGpu, DecalPass, DecalUniforms};
    #[cfg(feature = "xr")]
    pub use relic_render::{
        EyeTarget, FoveationMap, MultiviewColor, MultiviewTarget, SpaceWarpMotionTarget,
        StereoComposer, StereoCompositePass, StereoDisplayMode, StereoMultiviewAttachments,
        StereoOffscreenTargets, StereoSwapchainAttachments, StereoTarget, supports_foveation,
    };
    #[cfg(feature = "volumetric-fog")]
    pub use relic_render::{
        FogVolume, FogVolumeShape, FroxelFogPass, MAX_FOG_VOLUMES, VOLUMETRIC_FROXEL_X,
        VOLUMETRIC_FROXEL_Y, VOLUMETRIC_FROXEL_Z, VolumetricFogConfig, VolumetricFogSources,
        supports_froxel_fog_compute,
    };
    #[cfg(feature = "audio-reactive")]
    pub use relic_render::{GpuAudioSpectrum, RelicAudioUniform, SHADER_AUDIO_WGSL};
    #[cfg(feature = "skinned")]
    pub use relic_render::{
        GpuSkinVertex, MAX_GPU_JOINTS, SkinnedDrawCall, SkinnedDrawUniforms, SkinnedMeshPass,
    };
    #[cfg(feature = "vat")]
    pub use relic_render::{GpuVatCarrierVertex, VatCarrierKey, VatMeshPass, VatUniforms};
    #[cfg(feature = "grass-blades")]
    pub use relic_render::{
        GrassFieldConfig, GrassInteractor, GrassPass, GrassUniforms, MAX_GRASS_AREA_SIZE,
        MAX_GRASS_BLADES, MAX_GRASS_INTERACTORS, MIN_GRASS_AREA_SIZE,
    };
    #[cfg(feature = "lens-flare")]
    pub use relic_render::{LensFlareConfig, MAX_LENS_FLARE_GHOSTS};
    #[cfg(feature = "volumetric-clouds")]
    pub use relic_render::{
        MAX_VOLUMETRIC_CLOUD_STEPS, MIN_VOLUMETRIC_CLOUD_STEPS, VolumetricCloudConfig,
        VolumetricCloudSources,
    };
    #[cfg(feature = "splats")]
    pub use relic_render::{
        SplatFootprint, SplatMesh, SplatOitTargets, SplatPass, SplatSort, SplatSortMode,
        SplatUniforms,
    };
    #[cfg(feature = "wide-lines")]
    pub use relic_render::{
        WideLinePass, WideLineSegment, WideLineUniforms, push_wide_polyline,
        push_wide_polyline_world,
    };
}

#[cfg(all(test, feature = "anim"))]
mod anim_prelude_tests {
    use crate::prelude::*;

    #[test]
    fn prelude_reexports_character_anim_types() {
        let mut b = Rig::builder();
        let root = b.add_root("root", Transform::IDENTITY);
        let child = b.add_bone("child", root, Transform::from_xyz(0.0, 1.0, 0.0));
        let rig = b.build().expect("valid rig");
        assert_eq!(rig.bone_index("child"), Some(child));

        let local = LocalPose::from_rig(&rig);
        let mut model = ModelPose::from_rig(&rig);
        model.compute_from(&rig, &local);
        let _inertial = Inertializer::new(rig.bone_count(), DEFAULT_INERTIAL_HALF_LIFE);
        let _pred = TrajectoryPredictor::new();
        assert_eq!(MOTION_FEATURE_DIM, 27);

        let humanoid = HumanoidRig::standard();
        let walk = GaitGenerator::walk(&humanoid, &GaitParams::default());
        assert!(audit_clip(&humanoid, &walk, 1.2).is_clean());

        let set = LocomotionSet::new(
            &humanoid,
            3.0,
            &IdleParams::default(),
            &GaitParams::default(),
        );
        assert_eq!(set.clips.len(), set.speeds.len());
        assert!(HandPose::fist().curl(Finger::Index) > HandPose::open().curl(Finger::Index));

        let spine = humanoid.bone(HumanoidBone::Spine).expect("spine");
        let mask = BoneMask::from_subtree(humanoid.rig(), spine, 1.0);
        let track = EventTrack::new().with_notify(0.25, "step");
        assert_eq!(track.len(), 1);
        assert_eq!(mask.len(), humanoid.rig().bone_count());
        let _mode = LayerBlendMode::Additive;
        let mut bb = AnimBlackboard::new()
            .with_param("speed", AnimParam::Float(1.2))
            .with_bool("grounded", true);
        bb.set_trigger("jump");
        assert!(TransitionCondition::float_ge("speed", 1.0).evaluate(&bb));
        let _cmp = FloatCompare::Greater;
        let base_sm =
            AnimStateMachine::new(humanoid.rig(), 0_usize, AnimStateSource::looping_clip(0))
                .with_transition(AnimTransition::new(0_usize, 0_usize).with_exit_time(1.0));
        let layer = AnimPoseLayer::new(humanoid.rig(), base_sm.clone(), mask);
        let mut layered =
            LayeredAnimGraph::new(humanoid.rig().clone(), set.clips, base_sm).with_layer(layer);
        let step_out: AnimStepOutput<usize> = layered.step(1.0 / 60.0, &mut bb);
        assert_eq!(step_out.state, 0_usize);
    }
}

#[cfg(all(test, feature = "compute"))]
mod compute_prelude_tests {
    use crate::prelude::*;

    #[test]
    fn prelude_reexports_tier4_compute_types() {
        let _p = GpuParticleParams::new();
        let _c = ClothParams::new();
        let _pins = ClothPins::LeftFlagpole;
        let _col = GpuColliderBody::new(GpuColliderShape::sphere(0.5));
        assert_eq!(MAX_GPU_COLLIDER_PRIMITIVES, 128);
        assert_eq!(std::mem::size_of::<GpuSimParticle>(), 48);
        assert_eq!(std::mem::size_of::<GpuClothVertex>(), 64);
        let _node_opt: Option<TriBvhNode> = None;
        let _fn_ptr: fn(&wgpu::Device) -> bool = supports_compute;
        let _sys_opt: Option<GpuParticleSystem> = None;
        let _cloth_opt: Option<GpuSpringCloth> = None;
    }
}

#[cfg(all(test, feature = "audio"))]
mod audio_prelude_tests {
    use crate::prelude::*;

    #[test]
    fn prelude_reexports_spatial_audio_types() {
        let mut world = AudioWorld::new();
        world.set_listener(AudioListener::new());
        let zone = world.add_reverb_zone(ReverbZone::box_centered(
            Vec3::ZERO,
            Vec3::splat(6.0),
            ReverbPreset::Cathedral,
        ));
        let clip = AudioClip::sine_tone(440.0, 0.05, DEFAULT_SAMPLE_RATE);
        let src = world.add_source(
            AudioSource::new(clip)
                .with_xyz(-2.0, 0.0, -2.0)
                .with_attenuation(AttenuationModel::InverseDistance),
        );
        let mut buf = [0.0_f32; 128];
        world.mix_stereo(DEFAULT_SAMPLE_RATE, &mut buf);
        assert_eq!(world.stats().active_zone, Some(zone));
        assert!(world.stats().left_rms > world.stats().right_rms);
        assert_eq!(
            world.source(src).expect("src").state,
            PlaybackState::Playing
        );
    }
}

#[cfg(all(test, feature = "physics"))]
mod physics_prelude_tests {
    use crate::prelude::*;

    #[test]
    fn prelude_reexports_wave35a_ragdoll_and_foot_ik_types() {
        let mut world = PhysicsWorld::new();
        let ragdoll =
            Ragdoll::humanoid_preset(Vec3::new(0.0, HUMANOID_STANDING_PELVIS_HEIGHT, 0.0))
                .with_mode(RagdollMode::default())
                .build(&mut world);
        assert_eq!(ragdoll.bone_count(), HumanoidRagdollBone::ALL.len());
        let _limit = RagdollJointLimit::cone(Vec3::Y, 0.5, -0.3, 0.3);
        let mut foot_ik = FootGroundSolver::new();
        let out = foot_ik.solve(
            &world,
            Vec3::ZERO,
            Vec3::ZERO,
            ragdoll.body_ids(),
            1.0 / 60.0,
        );
        assert!(!out.left.grounded);
    }

    #[test]
    fn prelude_reexports_navmesh_and_crowd_types() {
        let floor = plane_mesh(10.0, 10.0);
        let navmesh = NavMeshBuilder::with_config(NavMeshConfig::default())
            .with_mesh(&floor)
            .with_off_mesh_link(OffMeshLink::new(Vec3::ZERO, Vec3::X))
            .build();
        let path: NavPath = navmesh
            .find_path(Vec3::new(-2.0, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0))
            .expect("path");
        assert!(!path.is_empty());

        let mut crowd = CrowdSimulator::new();
        let id: CrowdAgentId = crowd.add_agent(Vec3::ZERO, CrowdAgentConfig::default());
        crowd.set_agent_path(id, path);
        crowd.step(1.0 / 60.0);
        assert_eq!(crowd.agent_count(), 1);
    }

    #[test]
    fn prelude_reexports_voronoi_fracture_and_destructible_types() {
        let cfg = FractureConfig::new(8).with_seed(17);
        let pattern: FracturePattern = VoronoiFracturer::fracture_box(Vec3::splat(0.5), &cfg);
        assert_eq!(pattern.shard_count(), 8);
        let _poly = ConvexPolyhedron::from_box(Vec3::splat(0.5));

        let mut world = PhysicsWorld::new();
        let mut body = DestructibleBody::new(
            &mut world,
            pattern,
            Vec3::new(0.0, 0.5, 0.0),
            Quat::IDENTITY,
            DestructibleConfig::limestone(),
        );
        assert_eq!(body.state(), DestructibleState::Intact);
        let out: ImpactOutcome = body.apply_impact(
            &mut world,
            Vec3::new(0.0, 0.5, 0.5),
            Vec3::NEG_Z * 60.0,
            2.0,
        );
        assert!(out.any_damage());
        assert!(matches!(
            body.shard_state(0),
            Some(ShardState::Attached { .. } | ShardState::Detached { .. })
        ));
    }

    #[test]
    fn prelude_reexports_wave41a_shallow_water_and_buoyancy_types() {
        let mut water = ShallowWaterField::new(
            ShallowWaterConfig::new()
                .with_grid(DEFAULT_SHALLOW_WATER_GRID, DEFAULT_SHALLOW_WATER_GRID)
                .with_boundary(ShallowWaterBoundary::Reflective),
        );
        water.add_impulse(0.0, 0.0, 0.8, 0.25);
        assert!(!water.is_at_rest());

        let mut world = PhysicsWorld::new();
        let shape = PhysicsShape::box_shape(Vec3::splat(0.35));
        let crate_id = world.add_body(RigidBody::dynamic_with_density(shape.clone(), 500.0));
        let bodies = [BuoyantBody::from_shape(crate_id, &shape)
            .with_config(BuoyancyConfig::new().with_fluid_density(DEFAULT_FLUID_DENSITY))];
        let stats: BuoyancyStepStats =
            apply_buoyancy_step(&mut world, &mut water, &bodies, 1.0 / 60.0);
        assert_eq!(stats.floating_body_count, 1);
    }
}

#[cfg(test)]
mod sequencer_prelude_tests {
    use crate::prelude::*;

    #[test]
    fn prelude_reexports_cine_sequencer_types() {
        let shot = CineShot::new(
            "intro",
            0.0,
            2.0,
            CatmullRomCurve3::new(vec![Vec3::new(0.0, 2.0, 5.0), Vec3::new(2.0, 1.5, 4.0)]),
            CatmullRomCurve3::new(vec![Vec3::ZERO, Vec3::Y]),
        )
        .with_fov_keyframes([CineKeyframe::new(0.0, DEFAULT_CINE_FOV_RAD)]);
        let mut seq = CineSequencer::new()
            .with_shot(shot)
            .with_time_dilation(TimeDilationKey::new(0.0, 1.0))
            .with_event(CineEvent::new("go", 0.0))
            .with_shake(CameraShake::new());
        seq.play();
        assert!(matches!(seq.playback(), CinePlayback::Playing { .. }));
        let out: CineStepOutput = seq.step(0.5);
        assert_eq!(out.active_shot, Some(0));
        let mut cam = PerspectiveCamera::new(0.8, 1.77, 0.1, 20.0);
        seq.apply_to_camera(&mut cam);
        assert!(!frustum_line_segments(&cam).vertices.is_empty());
    }
}

#[cfg(test)]
mod world_partition_prelude_tests {
    use crate::prelude::*;

    #[test]
    fn prelude_reexports_wave40b_world_partition_types() {
        let cfg = WorldPartitionConfig::new()
            .with_cell_size(DEFAULT_PARTITION_CELL_SIZE)
            .with_hlod_distance(DEFAULT_PARTITION_HLOD_DISTANCE)
            .with_load_radius(DEFAULT_PARTITION_LOAD_RADIUS)
            .with_unload_radius(DEFAULT_PARTITION_UNLOAD_RADIUS)
            .with_max_loads_per_step(DEFAULT_MAX_LOADS_PER_STEP)
            .with_max_unloads_per_step(DEFAULT_MAX_UNLOADS_PER_STEP)
            .with_camera_cone_bias(DEFAULT_CAMERA_CONE_BIAS);
        let mut partition = WorldPartition::new(cfg);
        let coord = CellCoord::new(0, 0);
        partition.register_cell(coord, CellAssetRef::procedural_for_coord(coord, 1));
        let transitions = partition.step(DVec3::new(50.0, 0.0, 50.0), Vec3::NEG_Z);
        assert_eq!(transitions, vec![CellTransition::LoadDetail(coord)]);
        let stats: WorldPartitionStats = partition.stats();
        assert_eq!(stats.loaded_detail, 1);
        assert!(
            partition
                .cell_state(coord)
                .is_some_and(CellState::is_loaded_detail)
        );
    }
}

#[cfg(all(test, feature = "terrain-clipmaps"))]
mod terrain_vt_prelude_tests {
    use std::sync::Arc;

    use crate::prelude::*;

    #[test]
    fn prelude_reexports_virtual_terrain_clipmaps_and_decals() {
        let vt = VirtualTerrainConfig::default()
            .with_clipmap_levels(DEFAULT_TERRAIN_VT_CLIPMAP_LEVELS)
            .with_tile_resolution(DEFAULT_TERRAIN_VT_TILE_RESOLUTION)
            .with_triplanar_cliffs(true)
            .with_debug_mode(TerrainVtDebugMode::Shaded);
        let road = TerrainDecal::road_ribbon([[0.0, 0.0], [50.0, -50.0]], 5.0);
        let cfg = TerrainConfig::new(Arc::new(HeightField::procedural(32, 7)))
            .with_virtual_terrain(vt)
            .with_decal(road);
        assert_eq!(cfg.decals.len(), 1);
        assert_eq!(toroidal_delta_texels([0, 0], [0, 0], 512), 0);
        let _stats = TerrainVtStats::default();
        let _u = TerrainVtUniforms::default();
    }
}
