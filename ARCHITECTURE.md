# Architecture

Relic is four crates with strictly one-directional dependencies:

```mermaid
flowchart LR
    core["relic-core<br/>glam only"]
    physics["relic-physics<br/>glam + core"]
    render["relic-render<br/>wgpu + bytemuck + core"]
    facade["relic<br/>facade + prelude"]
    examples["examples/demo, hello, hero"]
    core --> physics
    core --> render
    core --> facade
    physics --> facade
    render --> facade
    facade --> examples
```

| Crate | Owns | Must not |
|-------|------|----------|
| `relic-core` | `Scene`, `Group`, `Mesh`, `RibbonCurve`, `SceneGraph`, `Transform`, `Camera` (`PerspectiveCamera`, `OrthographicCamera`), `Ray`, `Raycaster` (`Aabb`, `Collider`), procedural `Geometry` (`BoxGeometry`, `SphereGeometry`, `PlaneGeometry`, `MeshData`), `StandardMaterial`, `AmbientLight`, `DirectionalLight`, `Fog`, color & math helpers | depend on a GPU or windowing crate |
| `relic-physics` | `SpringValue`, `SpringVec3`, `SpringCamera` | read clocks or global RNG — `dt` is always an argument |
| `relic-render` | High-level `Renderer`, zero-copy `EmbeddedViewport`, low-level `InstancedMeshPass`, `RibbonPass`, `CameraBinding`, `OffscreenTarget`, `BlitPass`, `GpuContext` | request optional `wgpu::Features`, use storage buffers or push constants, call backend-specific APIs |
| `relic` | re-exports + `prelude` | contain logic |

## Coordinate conventions

- **World:** right-handed, `+Y` up, cameras look down `-Z` by default. Clip depth is `0..=1`
  (wgpu / WebGPU). Screen pixels have a top-left origin.
- **Meshes:** all procedural geometries (`box_mesh`, `sphere_mesh`, `plane_mesh`) are centered at
  their local origin (`plane_mesh` lies on `Y = 0` with `+Y` normal) and wind front faces
  counter-clockwise outward.
- **Colors:** GPU passes shade in **linear** light. High-level builders (`Scene::with_background`,
  `StandardMaterial::from_hex`, `AmbientLight::new`, `Fog::new`) convert sRGB `0xRRGGBB` literals
  automatically via `color::srgb_to_linear`.

## Rendering & shading model

`Renderer` evaluates a `Scene`'s `SceneGraph` world matrices in one `O(n)` topological sweep and
batches every visible `BoxGeometry`, `SphereGeometry`, `PlaneGeometry`, and custom `MeshData` into
hardware-instanced `InstancedMeshPass` draws inside a single `OffscreenTarget` (`Rgba8UnormSrgb` +
`Depth32Float`, 4× MSAA by default):

1. **Planes** (`InstancedMeshPass`) — opaque, writes depth.
2. **Boxes** (`InstancedMeshPass`) — opaque, writes depth, optional face-UV edge bevel.
3. **Spheres & custom meshes** (`InstancedMeshPass`) — opaque, smooth normals, writes depth.
4. **Ribbons** (`RibbonPass`) — alpha-blended 3D Bézier & polyline curves, depth-tested (`LessEqual`) without depth writes.

### Cook-Torrance GGX material shading

Each `InstanceData` carries its own 80-byte transform + `StandardMaterial` (`color`, `metallic`,
`roughness`, `emissive`, `rim`). The fragment shader evaluates:

- **Direct lighting:** Cook-Torrance GGX (`D_GGX` + Smith Schlick-GGX + Schlick Fresnel, with
  `F0 = mix(0.045, albedo, metallic)`) across a warm directional key light and a cool counter-fill
  rim light.
- **Analytic studio IBL:** hemisphere diffuse irradiance + roughness-filtered softbox reflection
  along `reflect(-V, N)` so polished metals (`Liquid Gold`, `Brushed Chrome`, `Burnished Copper`)
  and glazed dielectrics (`Satin Ceramic`) read cleanly without external cubemap assets.
- **Filmic highlight rolloff** followed by linear distance fog.

To present into a window or UI framework (such as `winit` or Rune's `Compositor<S>`), use
`EmbeddedViewport` (`encode_frame` + `blit`, which owns `Renderer` + auto-resizing
`OffscreenTarget` + `BlitPass`) or bind `target.resolve_view()` directly to a `BlitPass`.

## Physics model

`SpringValue` and `SpringVec3` integrate damped Hooke's-law springs semi-implicitly with fixed
`≤ 1/240 s` sub-steps, supporting both critically damped motion (`SpringValue::critical`, zero
overshoot) and underdamped elastic bounce (`SpringValue::underdamped`). Identical `dt` sequences
produce identical results on every platform.

## Testing strategy

- CPU logic (`Scene` hierarchy, `Scene::pick`, raycasting, geometry winding, color/math, spring
  convergence) is unit tested in `relic-core` and `relic-physics` and runs everywhere without a GPU.
- GPU tests in `relic-render` create a `GpuContext::headless()` and **return early when no adapter
  exists**, so headless CI runners stay green while machines with GPUs exercise 1×/4× MSAA
  rendering, `BlitPass` compositing, and pixel readback.
