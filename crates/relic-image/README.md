# relic-image

GPU-free image decoding for [Relic](https://github.com/protocol-works/relic): turns encoded **PNG**
and **JPEG** files, and with the `ktx2` and `webp` features **KTX2** texture containers and
**WebP** files, into `relic_core::Texture2D` values.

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
* PNG and JPEG output is tightly packed 8-bit RGBA flagged as sRGB color. Call `.with_srgb(false)`
  for data maps such as normals and roughness.
* `decode_image` / `Texture2D::from_image_bytes` pick the format from the file's magic bytes.

## KTX2 (`ktx2` feature)

```toml
relic-image = { git = "https://github.com/protocol-works/relic", features = ["ktx2"] }
```

`decode_ktx2` / `Texture2D::from_ktx2_bytes` read 2D KTX2 files and decode them to RGBA8 in
software, so the result works on every GPU:

| Payload                                   | `VkFormat`                               |
| ----------------------------------------- | ---------------------------------------- |
| Uncompressed                              | `R8G8B8_*`, `R8G8B8A8_*` (UNORM / SRGB)  |
| BC1, BC3, BC7                             | `BC1_RGB(A)_*`, `BC3_*`, `BC7_*`         |
| BC4, BC5 (unsigned)                       | `BC4_UNORM`, `BC5_UNORM`                 |
| ASTC LDR, all fourteen 2D block footprints | `ASTC_4x4_*` … `ASTC_12x12_*`            |

* Levels may be supercompressed with **Zstandard** or **zlib**.
* The file's mip levels become the texture's precomputed mip chain; a file with `levelCount = 0`
  leaves mipmap generation to the renderer.
* `*_SRGB` formats produce sRGB textures and `*_UNORM` formats linear ones.
* Block-compressed files also keep their original blocks (`Texture2D::compressed`). A
  `relic-render` device created with texture compression enabled uploads them undecoded when the
  image size is a multiple of the block size and the file has a full mip chain (or none is
  wanted); every other case uses the RGBA8 pixels. `Texture2D::without_compressed` drops the
  blocks, and so do `with_mip_levels` and `with_cpu_mipmaps`.
* Cube maps, texture arrays, 3D textures, HDR formats (BC6H, ASTC HDR), and Basis Universal
  payloads return `ImageError::Unsupported`.

## WebP (`webp` feature)

```toml
relic-image = { git = "https://github.com/protocol-works/relic", features = ["webp"] }
```

`decode_webp` / `Texture2D::from_webp_bytes` read lossy and lossless WebP files, with or without
alpha, into RGBA8 flagged as sRGB color like PNG and JPEG. `decode_image` and `image_decoder`
recognize them too.

* Animations return `ImageError::Unsupported`.
* A file is refused when its bitstream declares a different size than its canvas.

## Untrusted input

* `#![forbid(unsafe_code)]`. PNG uses the [`png`](https://crates.io/crates/png) crate and JPEG uses
  [`zune-jpeg`](https://crates.io/crates/zune-jpeg) with its SIMD features disabled, the
  configuration in which both crates forbid `unsafe` in their own code. The KTX2 container is
  parsed by this crate. Its block decoders ([`bcdec_rs`](https://crates.io/crates/bcdec_rs),
  [`astc-decode`](https://crates.io/crates/astc-decode)) and zlib inflater
  ([`miniz_oxide`](https://crates.io/crates/miniz_oxide)) contain no `unsafe`; the Zstandard
  decoder ([`ruzstd`](https://crates.io/crates/ruzstd)) uses `unsafe` in its output buffers.
  WebP uses [`image-webp`](https://crates.io/crates/image-webp), which forbids `unsafe` in its own
  code.
* Malformed, truncated, or unsupported files return `ImageError`. A JPEG without an end-of-image
  marker counts as truncated, and so does a WebP shorter than its RIFF header or one of its chunks
  declares. Decoding is meant never to panic: the test suite cuts its small fixtures short at every
  length (the large one at intervals) and flips bytes throughout them, with PNG checksums repaired
  so the damage reaches the chunk parsers.
* `DecodeLimits` caps the decoded size before any pixel buffer is allocated (`8192 × 8192` pixels
  by default); use the `*_with_limits` functions to change it. Within the cap, memory follows the
  size a file declares, and a few kilobytes can validly declare the full cap. Peak memory while
  decoding is two to three times the decoded RGBA8 size, up to about `700 MiB` at the default cap,
  so lower the cap for untrusted files. A WebP bitstream's own frame size is held to the cap as
  well, since the decoder sizes its working memory from it.
* Gamma, color-profile and EXIF orientation metadata is ignored.

The `relic` facade re-exports this crate as `relic::image` (and its main items in
`relic::prelude`) behind its opt-in `image` feature; its `ktx2` and `webp` features add KTX2 and
WebP support. `decode_png` and `decode_jpeg` are not in the prelude: `relic-core` has a small PNG
codec of its own for glTF export, and the prelude's `decode_png` is that one (non-interlaced files
only, `None` on failure). Use `relic::image::decode_png` or `decode_image` for the full decoder.

Licensed under MIT OR Apache-2.0.
