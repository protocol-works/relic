# Architecture

Relic is four crates with strictly one-directional dependencies:

```mermaid
flowchart LR
    core["relic-core<br/>glam only"]
    physics["relic-physics<br/>glam + core"]
    render["relic-render<br/>wgpu + bytemuck + core"]
    facade["relic<br/>facade + prelude"]
    examples["examples/hello, examples/hero"]
    core --> physics
    core --> render
    core --> facade
    physics --> facade
    render --> facade
    facade --> examples
```

| Crate | Owns | Must not |
|-------|------|----------|
| `relic-core` | `SceneGraph`, `Transform`, `Camera`, `Ray`, raycasting (`Aabb`, `Raycaster`, `pick_cube`, voxel/floor casts), `VoxelGrid` + hex codec, `SliceAxis`, `VoxelTool`, color & math helpers | depend on a GPU crate, allocate per call on hot paths beyond result vectors |
| `relic-physics` | `SpringValue`, `SpringVec3`, `SpringCamera`, `VoxelScatterSim` | read clocks or global RNG — time is always an argument |
| `relic-render` | wgpu passes, `CameraBinding`, `OffscreenTarget`, `BlitPass`, `GpuContext`, CPU mesh builders | request optional `wgpu::Features`, use storage buffers or push constants, call backend-specific APIs |
| `relic` | re-exports + `prelude` | contain logic |

## Coordinate conventions

- **World:** right-handed, `+Y` up, cameras look down `-Z` by default. Clip depth is `0..=1`
  (wgpu). Screen pixels have a top-left origin.
- **Voxel grid:** cells are `[x, y, z]` in `0..16` — `x` left→right, **`y` front→back**
  (`y = 0` faces the viewer), **`z` floor→up**. Rendering maps grid `x → +X`, `z → +Y`,
  `y → −Z` through `GridOrigin::voxel_position`. `GridOrigin::CENTERED` stands the full grid on
  `Y = 0`; `GridFrame::origin()` grounds just the occupied cells.
- **Hex codec:** 4 lowercase hex digits per occupied cell, ascending by
  `pos = x + 16·y + 256·z`, `word = pos << 4 | tone`. Decoding rejects bad lengths, digits, and
  non-ascending positions; encoding is canonical, so `encode(decode(s)) == s` for valid input.
- **Face normals** returned by voxel raycasts are in the grid's local render space; use
  `raycast::render_normal_to_grid_step` to convert to a grid step (this is how `beside` is
  computed for the `Add` tool).

## Rendering model

All passes render into an `OffscreenTarget` (color + `Depth32Float`, optional MSAA resolve).
Recommended order inside one render pass:

1. `StudioFloorPass` — opaque, writes depth.
2. `InstancedVoxelPass` — opaque, writes depth, back-face culled.
3. `GlassOrbPass::draw_dots` — opaque glowing dots.
4. `TubeCurvePass` — alpha-blended, depth-tested, no depth writes.
5. `GlassOrbPass::draw_glass` — alpha-blended; sort with `sort_back_to_front` first.

Colors passed to the GPU are **linear**; author in sRGB and convert with
`color::srgb_to_linear`. With the default `Rgba8UnormSrgb` target, `read_rgba` returns
sRGB-encoded bytes ready for PNG. To composite into a UI swapchain, bind the target's
`resolve_view()` to a `BlitPass` and draw it at the widget rectangle.

Uniform blocks are `#[repr(C)]` `bytemuck::Pod` structs sized to multiples of 16 bytes; unit
tests assert those layouts. Shaders are WGSL strings next to the Rust that feeds them.

## Physics model

`VoxelScatterSim` stores only *release times* per cube; `pose(i, t)` is a pure function of
`(homes, pokes, t)`. That makes rendering side-effect free, keeps replays deterministic, and lets
you sample any moment (the hero example renders `t = 0.42 s` after a strike). Call `step(t)` once
per frame to retire finished regrowth/rebuilds so cubes become pickable again.

Springs integrate semi-implicitly with fixed ≤ 1/240 s sub-steps; identical `dt` sequences give
identical results on every platform.

## Testing strategy

- CPU logic (math, raycasts, codec, editing, physics, mesh winding, uniform layouts) is unit
  tested and runs everywhere.
- GPU tests create a `GpuContext::headless()` and **return early when no adapter exists**, so CI
  runners without GPUs stay green while developer machines exercise real pipelines and readback.
- Examples double as visual regression tools: they are deterministic and write PNGs.
