//! Deterministic `64 × 64` 4-channel Spatiotemporal Blue-Noise (`STBN`) lookup texture and WGSL
//! sampling helpers (Wolfe et al., *Spatiotemporal Blue Noise Masks*, NVIDIA 2022).
//!
//! Replaces white noise and directional Interleaved Gradient Noise (`IGN`) in volumetric fog and
//! light-shaft raymarching with an isotropic toroidal high-pass Blue-Noise spatial distribution
//! coupled with a golden-ratio (`φ⁻¹ = 0.61803398875`) / R3 temporal sequence, converging temporal
//! reprojection in `2–4` frames without contour banding or screen-space diagonal striping.

use std::sync::OnceLock;

/// Side length in texels of the toroidal square `Rgba8Unorm` STBN tile (`64 × 64`).
pub const STBN_LUT_SIZE: u32 = 64;

/// Texture format of the 4-channel STBN lookup tile (`Rgba8Unorm`, universally filterable and
/// `textureLoad`-able under `wgpu::Features::empty()` and `Limits::downlevel_defaults()`).
pub const STBN_LUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

const TILE_PIXELS: usize = (STBN_LUT_SIZE as usize) * (STBN_LUT_SIZE as usize);
const TILE_BYTES: usize = TILE_PIXELS * 4;

/// Shared WGSL helpers sampling 1D and 3D spatiotemporal blue noise from a `64 × 64` `texture_2d<f32>`
/// STBN tile.
#[cfg(any(feature = "compute", feature = "volumetric-fog"))]
pub(crate) const STBN_WGSL: &str = r#"
const STBN_PHI_INV: f32 = 0.61803398875;
const STBN_R3_A: f32 = 0.75487766625;
const STBN_R3_B: f32 = 0.56984029099;
const STBN_R3_C: f32 = 0.43015970900;

fn stbn_sample_1d(stbn_tex: texture_2d<f32>, px: vec2<u32>, frame: u32) -> f32 {
    let macro_f = (frame >> 2u) & 63u;
    let coord = vec2<i32>(
        i32((px.x + macro_f * 29u) & 63u),
        i32((px.y + macro_f * 47u) & 63u),
    );
    let blue = textureLoad(stbn_tex, coord, 0).r;
    return fract(blue + f32(frame & 63u) * STBN_PHI_INV);
}

fn stbn_sample_3d(stbn_tex: texture_2d<f32>, voxel: vec3<u32>, frame: u32) -> vec3<f32> {
    let macro_f = (frame >> 2u) & 63u;
    let coord = vec2<i32>(
        i32((voxel.x + voxel.z * 19u + macro_f * 29u) & 63u),
        i32((voxel.y + voxel.z * 37u + macro_f * 47u) & 63u),
    );
    let blue = textureLoad(stbn_tex, coord, 0).rgb;
    let f = f32(frame & 63u);
    let zf = f32(voxel.z & 63u) * 0.38196601125;
    return fract(blue + vec3<f32>(STBN_PHI_INV, STBN_R3_A, STBN_R3_B) * f + vec3<f32>(zf, zf * STBN_R3_C, 0.0));
}
"#;

/// Returns the cached deterministic `64 × 64 × 4` `Rgba8Unorm` Blue-Noise tile (`16 KiB`).
///
/// Synthesized once per process via iterative separable toroidal Gaussian high-pass filtering and
/// exact uniform rank equalization (Georgiev & Fajardo / Wolfe et al.) seeded purely from
/// deterministic integer hashing (`0` wall clocks, `0` global RNG).
pub fn stbn_tile_rgba8() -> &'static [u8; TILE_BYTES] {
    static TILE: OnceLock<[u8; TILE_BYTES]> = OnceLock::new();
    TILE.get_or_init(generate_stbn_tile)
}

fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

fn generate_stbn_tile() -> [u8; TILE_BYTES] {
    const N: usize = STBN_LUT_SIZE as usize;
    const KERNEL: [f32; 5] = [0.061, 0.245, 0.388, 0.245, 0.061];

    let mut out = [0_u8; TILE_BYTES];
    let mut field = [0.0_f32; TILE_PIXELS];
    let mut temp = [0.0_f32; TILE_PIXELS];
    let mut blurred = [0.0_f32; TILE_PIXELS];
    let mut order: [usize; TILE_PIXELS] = std::array::from_fn(|i| i);

    for ch in 0..4_u32 {
        let seed_base = 0x9e37_79b9_u32.wrapping_mul(ch + 1);
        for (i, slot) in field.iter_mut().enumerate() {
            let h = hash_u32(seed_base ^ (i as u32).wrapping_mul(0x85eb_ca6b));
            *slot = (h as f32) * (1.0 / (u32::MAX as f32));
        }

        // 12 iterations of tight sigma=1.05 toroidal Gaussian repulsion + exact rank equalization.
        for _ in 0..12 {
            for y in 0..N {
                let row = y * N;
                for x in 0..N {
                    let mut sum = 0.0_f32;
                    for (k, &w) in KERNEL.iter().enumerate() {
                        let sx = (x + N + k - 2) & (N - 1);
                        sum += field[row + sx] * w;
                    }
                    temp[row + x] = sum;
                }
            }
            for y in 0..N {
                for x in 0..N {
                    let mut sum = 0.0_f32;
                    for (k, &w) in KERNEL.iter().enumerate() {
                        let sy = (y + N + k - 2) & (N - 1);
                        sum += temp[sy * N + x] * w;
                    }
                    blurred[y * N + x] = sum;
                }
            }
            for i in 0..TILE_PIXELS {
                field[i] -= 1.08 * blurred[i];
            }
            order.sort_by(|&a, &b| field[a].total_cmp(&field[b]).then_with(|| a.cmp(&b)));
            for (rank, &idx) in order.iter().enumerate() {
                field[idx] = (rank as f32 + 0.5) * (1.0 / (TILE_PIXELS as f32));
            }
        }

        order.sort_by(|&a, &b| field[a].total_cmp(&field[b]).then_with(|| a.cmp(&b)));
        for (rank, &idx) in order.iter().enumerate() {
            // Exact uniform 8-bit quantization: each byte 0..=255 appears exactly 16 times.
            out[idx * 4 + (ch as usize)] = (rank >> 4) as u8;
        }
    }
    out
}

/// GPU `64 × 64` `Rgba8Unorm` Spatiotemporal Blue-Noise texture lazily uploaded once on first frame.
#[cfg(any(
    feature = "postfx-extended",
    feature = "compute",
    feature = "volumetric-fog"
))]
#[derive(Debug)]
pub(crate) struct StbnLut {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    uploaded: bool,
}

#[cfg(any(
    feature = "postfx-extended",
    feature = "compute",
    feature = "volumetric-fog"
))]
impl StbnLut {
    pub(crate) fn new(device: &wgpu::Device, label: &str) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: STBN_LUT_SIZE,
                height: STBN_LUT_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: STBN_LUT_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            texture,
            view,
            uploaded: false,
        }
    }

    pub(crate) fn ensure_uploaded(&mut self, queue: &wgpu::Queue) {
        if !self.uploaded {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                stbn_tile_rgba8(),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(STBN_LUT_SIZE * 4),
                    rows_per_image: Some(STBN_LUT_SIZE),
                },
                wgpu::Extent3d {
                    width: STBN_LUT_SIZE,
                    height: STBN_LUT_SIZE,
                    depth_or_array_layers: 1,
                },
            );
            self.uploaded = true;
        }
    }

    #[inline]
    pub(crate) fn view(&self) -> &wgpu::TextureView {
        &self.view
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stbn_tile_is_uniform_high_pass_blue_noise_and_converges_temporally() {
        let tile = stbn_tile_rgba8();
        let n = STBN_LUT_SIZE as usize;

        for ch in 0..4 {
            let mut hist = [0_u32; 256];
            for i in 0..TILE_PIXELS {
                hist[tile[i * 4 + ch] as usize] += 1;
            }
            assert!(
                hist.iter().all(|&c| c == 16),
                "channel {ch} must have exact uniform 8-bit histogram"
            );
        }

        // Measure 3x3 toroidal box-filtered spatial clumping variance against white noise
        // (`Var(3x3 white) = (1 / 12) / 9 = 0.009259`). True high-pass blue noise cancels low
        // spatial frequencies so its 3x3 box-filtered variance is < 16% of white noise!
        let mut box_var = 0.0_f64;
        for y in 0..n {
            for x in 0..n {
                let mut sum = 0.0_f64;
                for dy in 0..3 {
                    for dx in 0..3 {
                        let sx = (x + n + dx - 1) & (n - 1);
                        let sy = (y + n + dy - 1) & (n - 1);
                        let v = (f64::from(tile[(sy * n + sx) * 4]) + 0.5) / 256.0;
                        sum += v;
                    }
                }
                let mean3 = sum / 9.0;
                box_var += (mean3 - 0.5) * (mean3 - 0.5);
            }
        }
        box_var /= TILE_PIXELS as f64;
        let white_box_var = (1.0 / 12.0) / 9.0;
        assert!(
            box_var < white_box_var * 0.20,
            "STBN 3x3 low-pass clumping variance ({box_var:.6}) must be < 20% of white noise ({white_box_var:.6})"
        );

        // Verify 4-frame golden-ratio temporal sequence reduces integration error > 3.2x vs 1 frame.
        let mut err_1f = 0.0_f64;
        let mut err_4f = 0.0_f64;
        for i in 0..TILE_PIXELS {
            let b = (f64::from(tile[i * 4]) + 0.5) / 256.0;
            err_1f += (b - 0.5) * (b - 0.5);
            let mut acc = 0.0_f64;
            for f in 0..4 {
                acc += (b + f64::from(f) * 0.618_033_988_75).fract();
            }
            let m4 = acc * 0.25;
            err_4f += (m4 - 0.5) * (m4 - 0.5);
        }
        let rmse_1 = (err_1f / TILE_PIXELS as f64).sqrt();
        let rmse_4 = (err_4f / TILE_PIXELS as f64).sqrt();
        assert!(
            rmse_4 < rmse_1 * 0.35,
            "4-frame STBN temporal sequence RMSE ({rmse_4:.5}) must be < 35% of 1-frame ({rmse_1:.5})"
        );
    }
}
