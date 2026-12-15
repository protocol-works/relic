# relic

The facade crate for [Relic](https://github.com/protocol-works/relic), a small, portable,
Three.js-style 3D engine for Rust on `wgpu` + `glam`. It re-exports
[`relic-core`](../relic-core), [`relic-physics`](../relic-physics) and
[`relic-render`](../relic-render), plus `relic::glam` and `relic::wgpu`, behind one import:

```rust
use relic::prelude::*;
```

| Feature | Adds |
| --- | --- |
| `compute` | `GpuParticleSystem` and `GpuSpringCloth`, simulated in compute shaders |
| `image` | PNG and JPEG decoding into `Texture2D` ([`relic-image`](../relic-image), as `relic::image`) |
| `ktx2` | KTX2 texture containers; implies `image` |
| `webp` | WebP files, lossy and lossless; implies `image` |

Building a [Rune](https://github.com/anomalyco/rune) app? Use
[`relic-rune`](../relic-rune/README.md), which drives everything below for you.

## A retained scene with `SceneHost`

Build the scene once in `init_with`, then change only the nodes that move in `sync_with`. Nodes are
addressed by stable keys, so a frame allocates nothing, and clicks arrive with the key that was hit.
None of this needs a GPU.

```rust
use relic::prelude::*;

#[derive(Default)]
struct ViewerState {
    selected: usize,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut state = ViewerState::default();
    let mut host = SceneHost::<ViewerState>::new();
    host.set_viewport_size(1280.0, 720.0);
    host.on_click(|st, hit| {
        if let Some(i) = hit.indexed_usize("orb") {
            st.selected = i;
        }
    });

    // Populate static scene geometry, lights, and memoized assets ONCE.
    host.init_with(|cx| {
        let checker = cx.texture_with("floor-tex", || {
            Texture2D::checkerboard(128, 8, 0x2a2f3a, 0x14171d)
        });
        let custom_pedestal = cx.mesh_with("pedestal-mesh", || {
            CylinderGeometry::new(2.2, 2.4, 0.25, 48).to_mesh_data()
        });

        cx.set_environment_preset(EnvPreset::StudioSoftbox)
            .set_directional_light(
                DirectionalLight::new(Vec3::new(-0.45, 0.85, 0.40), 1.3).with_cast_shadow(true),
            );
        cx.orbit(Vec3::new(0.0, 0.2, 0.0), 5.0);
        cx.upsert_mesh(
            "pedestal",
            Geometry::from_shared(custom_pedestal),
            StandardMaterial::obsidian().with_albedo_map(checker),
        )
        .set_xyz(0.0, -0.75, 0.0);

        for i in 0..3 {
            let x = (i as f32 - 1.0) * 1.6;
            cx.upsert_mesh(("orb", i), SphereGeometry::new(0.55, 48), StandardMaterial::gold())
                .set_xyz(x, 0.0, 0.0);
        }
    });

    // Mutate only the 3 moving orbs in place (0 heap allocations per frame).
    host.sync_with(&state, |s, cx| {
        let t = cx.time();
        for i in 0..3 {
            let x = (i as f32 - 1.0) * 1.6;
            if let Some(mut orb) = cx.node(("orb", i)) {
                orb.set_xyz(x, (t + i as f32).sin() * 0.12, 0.0)
                    .set_outlined(s.selected == i);
            }
        }
    });

    // Project a 3D node anchor into 2D logical [x, y] coordinates and test CPU raycast picking:
    let pin = host
        .project_anchor(("orb", 2), Vec3::ZERO)
        .expect("orb:2 projects into viewport");
    host.click(&mut state, pin.screen[0], pin.screen[1]);
    assert_eq!(state.selected, 2);

    // Render headlessly to an offscreen 4x MSAA + HDR PostFX target when a GPU adapter is present:
    if let Ok(gpu) = GpuContext::headless() {
        let target = OffscreenTarget::new_color_only(&gpu.device, 1280, 720, DEFAULT_COLOR_FORMAT);
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        let mut composer =
            EffectComposer::with_config(&gpu.device, 1280, 720, 4, PostProcessConfig::default());
        let camera = host.camera();
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            host.scene(),
            &camera,
            &target,
        );
        let _rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
    }
    Ok(())
}
```

For custom window loops and multi-viewport editors, `EmbeddedViewport` and `ViewportPool` own the
offscreen targets and composers and blit into your frame's `wgpu::CommandEncoder`.

## Three.js → Relic

| Three.js | Relic |
| --- | --- |
| `THREE.Scene` | `Scene::new()` or `SceneHost::new()` |
| `OrbitControls` | `SpringCamera` or `cx.orbit(target, distance)` |
| `scene.environment` | `scene.set_environment_preset(EnvPreset::StudioSoftbox)` |
| `THREE.Group` | `scene.upsert_group(key, transform)` |
| `THREE.Mesh` | `scene.upsert_mesh(key, geometry, material)` |
| `MeshStandardMaterial` | `StandardMaterial::from_hex(0xRRGGBB)` |
| `MeshPhysicalMaterial` | `PhysicalMaterial::refractive_glass(...)` / `clearcoat_paint(...)` |
| `RectAreaLight` | `scene.add_rect_area_light(RectAreaLight::look_at(...))` |
| `WebGLRenderTarget` | `scene.add_render_target(RenderTarget::new(w, h, camera))`, then `material.with_emissive_map(id.texture())` |
| `Reflector` | `scene.add_reflector(Reflector::new(width, depth))` |
| `Water` | `scene.add_water(Water::new(width, depth).with_surface(WaterSurface::lake()))` |
| `ShadowMaterial` | `Mesh::shadow_catcher(geometry, ShadowMaterial::new())` |
| `CubeCamera` | `scene.add_cube_camera(CubeCamera::new(position))`, then `mesh.with_env_probe(id)` |
| `material.lightMap` | `mesh.with_lightmap(Lightmap::new(texture))`, read through `MeshData::with_lightmap_uvs` or a glTF `TEXCOORD_1` set |
| Baking lightmaps in an external tool | `bake_scene_lightmaps(&mut scene, &BakeSettings::default())` |
| `ParallaxShader` (the examples' parallax occlusion mode) | `material.with_parallax(Parallax::new(scale))`, the height in the normal map's alpha (`Texture2D::with_height_in_alpha`) |
| Detail textures (Unity `_DetailAlbedoMap` / `_DetailNormalMap`) | `material.with_detail_map(DetailMap::new(texture).with_uv_scale(u, v))`, packed with `Texture2D::pack_detail_map`; its bytes are data with `128` (`DETAIL_NEUTRAL`) as "no change", whatever the sRGB flag |
| Directional lightmaps (normal maps under baked light) | `BakeSettings::default().with_directional(true)`, or `Lightmap::with_direction(texture)` |
| `LightProbe`, as a grid | `scene.with_irradiance_volume(IrradianceVolume::from_fn(min, max, counts, bake))` |
| `InstancedMesh` | `scene.add_instanced_mesh(InstancedMesh::new(geometry, material, count))`, then `set_matrix_at` / `set_color_at` |
| `BatchedMesh` | `scene.add_batched_mesh(BatchedMesh::from_geometries(geometries, material))`, then `add_instance(geometry_id, matrix)` |
| `Raycaster` | `scene.pick(&ray)` / `host.on_click(...)` |
| `clock.getElapsedTime()` | `host.advance_time(dt)` + `cx.time()` |
| 3D → 2D label | `cx.anchor(key, offset)` / `scene.project_key_anchor(...)` |
| `EffectComposer` | `EffectComposer` + `PostProcessConfig::default()` |
| `TAARenderPass` | `PostProcessConfig::default().with_taa(TaaConfig::new())` |
| Rendering below the canvas resolution (`renderer.setPixelRatio`) | `composer.set_render_scale(0.5)` with `TaaConfig::new().with_upscaling(true)` to reconstruct the full resolution |

The [`relic-rune` guide](../relic-rune/README.md#react-three-fiber--relic-rune) has the React Three
Fiber version.

## Conventions

Right-handed world (`+X` right, `+Y` up, `+Z` toward the viewer), clip depth `0..=1`, angles in
radians. Raw color fields are linear RGB; constructors that take `0xRRGGBB` decode sRGB. Details in
[ARCHITECTURE.md](../../ARCHITECTURE.md#conventions).

## Two pitfalls

1. **Memoize assets.** Built-in shapes share cached GPU batches on their own. Wrap custom
   `MeshData`, loaded `.glb` / `.obj` geometry and `Texture2D` construction in
   `cx.mesh_with(key, || ...)` and `cx.texture_with(key, || ...)`, and never rebuild them in
   `sync`: a new allocation is a new GPU upload.
2. **Key dynamic lists.** Give list items stable keys such as `("item", item.id)` inside
   `cx.prune_scope("items", |cx| ...)`. Removed items are pruned, and kept ones hold their
   `NodeId`, outline and hover state.

## Checking your work

`SceneHost`, picking, gizmos and `PhysicsWorld` run on the CPU, so interaction logic is testable
anywhere: `cargo test -p relic-core -p relic-physics`. For pixels, render through
`GpuContext::headless()` and `OffscreenTarget::read_rgba` as above, and capture two timestamps when
anything moves. Commands are in [examples/README.md](../../examples/README.md#headless-verification).

Licensed under MIT OR Apache-2.0.
