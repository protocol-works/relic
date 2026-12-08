# Third-Party Notices

Relic is licensed under `MIT OR Apache-2.0`. It depends on the following
third-party crates, each distributed under its own license. The full license
texts are included in each crate's source distribution on
[crates.io](https://crates.io).

## Direct dependencies

| Crate                                            | Purpose                        | License                      |
| ------------------------------------------------ | ------------------------------ | ---------------------------- |
| [`wgpu`](https://github.com/gfx-rs/wgpu)         | Cross-platform GPU API         | MIT OR Apache-2.0            |
| [`glam`](https://github.com/bitshifter/glam-rs)  | Vector and matrix math         | MIT OR Apache-2.0            |
| [`bytemuck`](https://github.com/Lokathor/bytemuck) | Safe casting of GPU buffer data | Zlib OR Apache-2.0 OR MIT |
| [`pollster`](https://github.com/zesterer/pollster) | Minimal async executor        | MIT OR Apache-2.0            |
| [`png`](https://github.com/image-rs/image-png)   | PNG encoding for headless output | MIT OR Apache-2.0          |
| [`winit`](https://github.com/rust-windowing/winit) | Cross-platform windowing (`examples/demo`) | Apache-2.0         |

Transitive dependencies are covered by their own licenses; run
`cargo tree --workspace` to list them.

## Design lineage

Relic's scene-graph conventions (object hierarchy, local/world matrices,
camera and raycaster APIs) are inspired by [Three.js](https://threejs.org),
which is licensed under the MIT License:

> Copyright © 2010-2026 three.js authors
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in
> all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
> THE SOFTWARE.

Relic contains no Three.js source code; the reference is to API design
conventions only.
