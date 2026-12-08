# relic-render

Portable `wgpu` rendering passes and high-level `Renderer` for
[Relic](https://github.com/protocol-works/relic):

* `Renderer` — Three.js-style automatic instanced batching over a `relic_core::Scene` (auto-growing
  GPU buffers for boxes, spheres, planes, custom `MeshData`, and 3D ribbons).
* `EmbeddedViewport` — zero-copy offscreen 3D viewport (`encode_frame` + `blit` with auto-resize
  and 4× MSAA resolve) for UI compositors (such as Rune) and window swapchains.
* `InstancedMeshPass` — Cook-Torrance GGX metallic/roughness PBR shading, studio IBL reflections,
  tinted directional + ambient lights, edge bevels, and linear distance fog.
* `RibbonPass` — glowing camera-facing 3D Bézier and polyline curves.
* `OffscreenTarget` (`Depth32Float` + 4× MSAA + `ensure_size` + `read_rgba`) & `BlitPass` +
  headless `GpuContext`.

Requires only `wgpu::Features::empty()` and standard uniform buffers — runs on Metal, Vulkan,
DX12, and WebGPU with `#![forbid(unsafe_code)]`.

See the [crate docs](https://docs.rs/relic-render) and [ARCHITECTURE.md](../../ARCHITECTURE.md).
Licensed under MIT OR Apache-2.0.
