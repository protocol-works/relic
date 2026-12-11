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
* **JPEG** — baseline and progressive; grayscale, YCbCr, and CMYK / YCCK sources. Two layouts
  that encoders do not write by default are refused, because the underlying decoder gets them
  wrong: a first component sampled more coarsely than another, and a baseline frame stored
  one component per scan with vertical subsampling.
* Output is tightly packed 8-bit RGBA flagged as sRGB color. Call `.with_srgb(false)` for data maps
  such as normals and roughness.
* `decode_image` / `Texture2D::from_image_bytes` pick the format from the file's magic bytes.

## Untrusted input

* `#![forbid(unsafe_code)]`. PNG uses the [`png`](https://crates.io/crates/png) crate and JPEG uses
  [`zune-jpeg`](https://crates.io/crates/zune-jpeg) with its SIMD features disabled, the
  configuration in which both crates forbid `unsafe` in their own code.
* Malformed, truncated, or unsupported files return `ImageError`. A JPEG without an end-of-image
  marker counts as truncated. Decoding is meant never to panic: the test suite cuts its small
  fixtures short at every length (the large one at intervals) and flips bytes throughout them,
  with PNG checksums repaired so the damage reaches the chunk parsers.
* `DecodeLimits` caps the decoded size before any pixel buffer is allocated (`8192 × 8192` pixels
  by default); use the `*_with_limits` functions to change it. Within the cap, memory follows the
  size a file declares, and a few kilobytes can validly declare the full cap. Peak memory while
  decoding is two to three times the decoded RGBA8 size, up to about `700 MiB` at the default cap,
  so lower the cap for untrusted files.
* Gamma, color-profile and EXIF orientation metadata is ignored.

The `relic` facade re-exports this crate as `relic::image` (and its main items in
`relic::prelude`) behind its opt-in `image` feature. `decode_png` and `decode_jpeg` are not in the
prelude: `relic-core` has a small PNG codec of its own for glTF export, and the prelude's
`decode_png` is that one (non-interlaced files only, `None` on failure). Use
`relic::image::decode_png` or `decode_image` for the full decoder.

Licensed under MIT OR Apache-2.0.
