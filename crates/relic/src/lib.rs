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
//! | [`core`] | `relic-core` — `Scene`, `Mesh`, `SkinnedMesh`, `Lod`, `Bvh`, `Frustum`, `AnimationMixer`, OBJ/glTF/GLB loaders, `StandardMaterial`, `ShaderMaterial`, `Texture2D`, lights, `Sprite`, `LineSegments`, `Points`, cameras, `Raycaster` | no |
//! | [`physics`] | `relic-physics` — 1D/3D damped springs and `SpringCamera` | no |
//! | [`render`] | `relic-render` — `Renderer`, `RenderStats`, `EmbeddedViewport`, `EffectComposer`, `SkinnedMeshPass`, `InstancedMeshPass`, `ShadowAtlas`, `ShaderPass`, `SpritePass`, `LinePass`, `PointsPass`, `RibbonPass`, `OffscreenTarget`, `BlitPass` | yes |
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
//! Tier-2 scenes add Wavefront `.obj`/`.mtl` and glTF 2.0 / `.glb` loaders, skeletal skinning,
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

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub use relic_core as core;
pub use relic_physics as physics;
pub use relic_render as render;

pub use relic_core::glam;
pub use relic_render::wgpu;

/// The most commonly used Relic types in one import.
pub mod prelude {
    pub use relic_core::color::{hex_rgb, linear_to_srgb, mix_rgb, shade_rgb, srgb_to_linear};
    pub use relic_core::glam::{Mat4, Quat, Vec2, Vec3};
    pub use relic_core::{
        Aabb, AabbHit, ActionId, AmbientLight, AnimationAction, AnimationClip, AnimationMixer,
        AssetError, BlendMode, BoxGeometry, Bvh, BvhStats, BvhTraverseStats, Camera,
        CapsuleGeometry, ClipId, Collider, ColliderShape, ConeGeometry, CubicKeyframes,
        CubicMorphValues, CylinderGeometry, DirectionalLight, Fog, Frustum, FrustumPlane, Geometry,
        GlbBuilder, GltfAnimatedInstance, GltfAsset, GltfLoadOptions, GltfSceneInstance, Group,
        HemisphereLight, ImageDecoder, ImportedAlphaMode, ImportedAnimation,
        ImportedAnimationChannel, ImportedChannelProperty, ImportedImage, ImportedInterpolation,
        ImportedMaterial, ImportedMesh, ImportedMorphTarget, ImportedNode, ImportedPrimitive,
        ImportedScene, ImportedSkin, ImportedTexture, Interpolation, KeyframeTrack, LineEntry,
        LineSegments, LineVertexData, Lod, LodEntry, LodLevel, LoopMode, MAX_SKIN_JOINTS,
        MAX_SUBMESH_VERTICES, Material, Mesh, MeshData, MeshEntry, MorphTarget, NodeId, ObjAsset,
        ObjObject, ObjSubmesh, OrthographicCamera, PerspectiveCamera, PlaneGeometry, PointLight,
        Points, PointsEntry, PointsMaterial, Projection, Ray, RayHit, Raycaster, RibbonCurve,
        Scene, SceneGraph, SceneNode, ShaderMaterial, Skeleton, SkinnedMesh, SkinnedMeshEntry,
        SphereGeometry, SpotLight, Sprite, SpriteEntry, StandardMaterial, Texture2D, TextureFilter,
        TextureId, TextureWrap, TorusGeometry, TrackTarget, TrackValues, Transform, TriangleHit,
        Vertex, bounding_sphere_of_aabb, box_mesh, capsule_mesh, cone_mesh, cylinder_mesh,
        evaluate_morph_vertices, load_glb_from_path, load_glb_from_path_with_options,
        load_gltf_from_path, load_gltf_from_path_with_options, load_obj_from_path,
        normalize_skin_weights, parse_glb, parse_glb_with_options, parse_gltf,
        parse_gltf_with_options, parse_gltf_with_resolver, parse_mtl, parse_obj,
        parse_obj_with_mtl, plane_mesh, raycast_aabb, raycast_aabb_distance, raycast_sphere,
        raycast_triangle, sphere_mesh, torus_mesh, transform_aabb, write_obj,
    };
    pub use relic_physics::{SpringCamera, SpringValue, SpringVec3};
    pub use relic_render::wgpu;
    pub use relic_render::{
        BlitPass, BlitSource, BloomConfig, CameraBinding, DefaultTextures, EffectComposer,
        EmbeddedViewport, GpuBlendMode, GpuContext, GpuFilterMode, GpuLight, GpuShadowSlot,
        GpuSkinVertex, GpuTexture2D, GpuTextureDesc, GpuWrapMode, InstanceData, InstancedMeshPass,
        Lighting, LineBlend, LinePass, LineVertex, MAX_BLOOM_MIPS, MAX_GPU_JOINTS, MAX_LIGHTS,
        MAX_SHADOW_MAPS, MaterialBindGroup, MeshPipelineKey, OffscreenTarget, PointInstance,
        PointsPass, PostProcessConfig, RelicModel, RelicScene, RenderError, RenderStats, Renderer,
        RibbonPass, RibbonVertex, SceneLighting, SceneRenderer, SceneUniforms, ShaderDrawCall,
        ShaderPass, ShadowAtlas, ShadowPass, SkinnedDrawCall, SkinnedDrawUniforms, SkinnedMeshPass,
        SpriteInstance, SpritePass, SsaoConfig, TargetFormats, ToneMapping,
        directional_shadow_matrix, push_polyline_ribbon, push_ribbon, push_transformed_segments,
        spot_shadow_matrix,
    };
    #[cfg(feature = "compute")]
    pub use relic_render::{
        ClothParams, ClothPins, GpuClothVertex, GpuParticleParams, GpuParticleSystem,
        GpuSimParticle, GpuSpringCloth, supports_compute,
    };
}

#[cfg(all(test, feature = "compute"))]
mod compute_prelude_tests {
    use crate::prelude::*;

    #[test]
    fn prelude_reexports_tier4_compute_types() {
        let _p = GpuParticleParams::new();
        let _c = ClothParams::new();
        let _pins = ClothPins::LeftFlagpole;
        assert_eq!(std::mem::size_of::<GpuSimParticle>(), 48);
        assert_eq!(std::mem::size_of::<GpuClothVertex>(), 64);
        let _fn_ptr: fn(&wgpu::Device) -> bool = supports_compute;
        let _sys_opt: Option<GpuParticleSystem> = None;
        let _cloth_opt: Option<GpuSpringCloth> = None;
    }
}
