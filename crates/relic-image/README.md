# relic-image

GPU-free image decoding for [Relic](https://github.com/protocol-works/relic): turns encoded **PNG**
and **JPEG** files into `relic_core::Texture2D` values.

`relic-core` depends only on `glam` and leaves compressed image formats to a caller-supplied
`ImageDecoder`. This crate is that decoder.

```rust
use relic_core::{GltfLoadOptions, Texture2D, parse_glb_with_options};
use relic_image::Texture2DImageExt;

// glTF / GLB files with embedded or external PNG and JPEG textures:
let options = GltfLoadOptions::new().with_image_decoder(relic_image::image_decoder);
let asset = parse_glb_with_options(&glb_bytes, options)?;

// Standalone texture files:
let albedo = Texture2D::from_png_bytes(&std::fs::read("albedo.png")?)?;
let normal = Texture2D::from_image_bytes(&std::fs::read("normal.jpg")?)?.with_srgb(false);
```

* **PNG** — every color type and bit depth (palette, grayscale, 16-bit, `tRNS`), Adam7 interlacing.
* **JPEG** — baseline and progressive; grayscale, YCbCr, and CMYK / YCCK sources.
* Output is tightly packed 8-bit RGBA flagged as sRGB color. Call `.with_srgb(false)` for data maps
  such as normals and roughness.
* `decode_image` / `Texture2D::from_image_bytes` pick the format from the file's magic bytes.

## Untrusted input

* `#![forbid(unsafe_code)]`. PNG uses the [`png`](https://crates.io/crates/png) crate and JPEG uses
  [`zune-jpeg`](https://crates.io/crates/zune-jpeg) with its SIMD features disabled, the
  configuration in which both crates forbid `unsafe` in their own code.
* Malformed, truncated, or unsupported files return `ImageError`. The test suite decodes every
  prefix and every single-byte corruption of its fixtures to check that nothing panics.
* `DecodeLimits` caps the decoded size before any pixel buffer is allocated (`8192 × 8192` pixels
  by default); use the `*_with_limits` functions to change it.

The `relic` facade re-exports this crate as `relic::image` (and its main items in
`relic::prelude`) behind its opt-in `image` feature.

Licensed under MIT OR Apache-2.0.
