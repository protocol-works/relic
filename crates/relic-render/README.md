# relic-render

Portable `wgpu` passes for [Relic](https://github.com/protocol-works/relic): instanced lit
voxels with fog, an analytic studio floor, glowing ribbons, Fresnel glass orbs, MSAA offscreen
targets with pixel readback, a blit pass for UI compositing, and a headless `GpuContext`.
Requires only `wgpu::Features::empty()` — Metal, Vulkan, DX12, and WebGPU run the same code.

See the [crate docs](https://docs.rs/relic-render) and [ARCHITECTURE.md](../../ARCHITECTURE.md).
Licensed under MIT OR Apache-2.0.
