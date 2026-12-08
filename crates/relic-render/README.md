# relic-render

Portable `wgpu` rendering passes for [Relic](https://github.com/protocol-works/relic):
`InstancedMeshPass` (boxes, spheres, planes, or custom `MeshData` with Lambert + Blinn-Phong
lighting, bevels, and distance fog), `RibbonPass` (3D Bézier and polyline curves),
`OffscreenTarget` (`Depth32Float` + 4× MSAA + RGBA8 readback), `BlitPass` (viewport compositing),
and headless `GpuContext`.

Requires only `wgpu::Features::empty()` and standard uniform buffers — runs on Metal, Vulkan,
DX12, and WebGPU with `#![forbid(unsafe_code)]`.

See the [crate docs](https://docs.rs/relic-render) and [ARCHITECTURE.md](../../ARCHITECTURE.md).
Licensed under MIT OR Apache-2.0.
