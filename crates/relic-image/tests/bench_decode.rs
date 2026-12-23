//! Repeatable `--release` micro-benchmarks for `relic-image` hot paths.
//!
//! Run with:
//! `cargo test -p relic-image --all-features --release --test bench_decode -- --ignored --nocapture`

use std::hint::black_box;
use std::time::Instant;

fn median_us(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn bench(name: &str, iters: usize, mut f: impl FnMut()) {
    // Warmup
    for _ in 0..2 {
        f();
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let med = median_us(samples);
    println!("{name:<36} median = {med:9.1} us ({:.3} ms)", med / 1000.0);
}

fn make_png_rgb8(w: u32, h: u32) -> Vec<u8> {
    let mut rgb = vec![0_u8; (w * h * 3) as usize];
    for (i, px) in rgb.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        px[0] = (i & 0xff) as u8;
        px[1] = ((i >> 4) & 0xff) as u8;
        px[2] = ((i >> 8) & 0xff) as u8;
    }
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, w, h);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    let mut writer = enc.write_header().expect("png header");
    writer.write_image_data(&rgb).expect("png data");
    drop(writer);
    out
}

fn make_png_indexed8(w: u32, h: u32) -> Vec<u8> {
    let mut palette = Vec::with_capacity(256 * 3);
    for i in 0..256_u32 {
        palette.push(i as u8);
        palette.push((255 - i) as u8);
        palette.push(((i * 3) & 0xff) as u8);
    }
    let mut indices = vec![0_u8; (w * h) as usize];
    for (i, b) in indices.iter_mut().enumerate() {
        *b = (i & 0xff) as u8;
    }
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, w, h);
    enc.set_color(png::ColorType::Indexed);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_palette(palette);
    enc.set_compression(png::Compression::Fast);
    let mut writer = enc.write_header().expect("png header");
    writer.write_image_data(&indices).expect("png data");
    drop(writer);
    out
}

#[cfg(feature = "ktx2")]
fn make_ktx2_raw(vk_format: u32, w: u32, h: u32, level_data: &[u8]) -> Vec<u8> {
    let header_len = 80_usize;
    let level_index_len = 24_usize;
    let data_offset = header_len + level_index_len;
    let mut out = Vec::with_capacity(data_offset + level_data.len());
    out.extend_from_slice(&[
        0xab, b'K', b'T', b'X', b' ', b'2', b'0', 0xbb, 0x0d, 0x0a, 0x1a, 0x0a,
    ]);
    out.extend_from_slice(&vk_format.to_le_bytes()); // vkFormat (12)
    out.extend_from_slice(&1_u32.to_le_bytes()); // typeSize (16)
    out.extend_from_slice(&w.to_le_bytes()); // pixelWidth (20)
    out.extend_from_slice(&h.to_le_bytes()); // pixelHeight (24)
    out.extend_from_slice(&0_u32.to_le_bytes()); // pixelDepth (28)
    out.extend_from_slice(&0_u32.to_le_bytes()); // layerCount (32)
    out.extend_from_slice(&1_u32.to_le_bytes()); // faceCount (36)
    out.extend_from_slice(&1_u32.to_le_bytes()); // levelCount (40)
    out.extend_from_slice(&0_u32.to_le_bytes()); // supercompressionScheme (44)
    out.extend_from_slice(&[0_u8; 32]); // index fields (48..80)
    // Level 0 index entry (24 bytes)
    out.extend_from_slice(&(data_offset as u64).to_le_bytes());
    out.extend_from_slice(&(level_data.len() as u64).to_le_bytes());
    out.extend_from_slice(&(level_data.len() as u64).to_le_bytes());
    out.extend_from_slice(level_data);
    out
}

#[test]
#[ignore = "micro-benchmark; run with -- --ignored --nocapture"]
fn bench_relic_image_hot_paths() {
    let png_rgb = make_png_rgb8(2048, 2048);
    let png_idx = make_png_indexed8(2048, 2048);
    bench("png_decode_rgb8_2048", 11, || {
        let tex = relic_image::decode_png(black_box(&png_rgb)).expect("decode png rgb");
        black_box(tex);
    });
    bench("png_decode_indexed8_2048", 11, || {
        let tex = relic_image::decode_png(black_box(&png_idx)).expect("decode png idx");
        black_box(tex);
    });

    #[cfg(feature = "ktx2")]
    {
        let (w, h) = (1024_u32, 1024_u32);
        let rgb_raw: Vec<u8> = (0..(w * h * 3) as usize)
            .map(|i| (i & 0xff) as u8)
            .collect();
        let ktx_rgb = make_ktx2_raw(29, w, h, &rgb_raw);
        bench("ktx2_decode_rgb8_1024", 15, || {
            let tex = relic_image::decode_ktx2(black_box(&ktx_rgb)).expect("decode ktx2 rgb8");
            black_box(tex);
        });

        // BC1 opaque (vkFormat 132 = BC1_RGB_SRGB_BLOCK, 8 bytes per 4x4 block)
        let blocks = ((w / 4) * (h / 4)) as usize;
        let mut bc1_raw = vec![0_u8; blocks * 8];
        for (i, blk) in bc1_raw.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            // c0 <= c1 with no index==3 so punch-through scan must inspect every block!
            blk[0] = 0x10;
            blk[1] = 0x00;
            blk[2] = 0xff;
            blk[3] = 0xff;
            let pat = if i & 1 == 0 {
                0x5555_5555_u32
            } else {
                0xaaaa_aaaa_u32
            };
            blk[4..8].copy_from_slice(&pat.to_le_bytes());
        }
        let ktx_bc1 = make_ktx2_raw(132, w, h, &bc1_raw);
        bench("ktx2_decode_bc1_opaque_1024", 15, || {
            let tex = relic_image::decode_ktx2(black_box(&ktx_bc1)).expect("decode ktx2 bc1");
            black_box(tex);
        });

        // BC3 (vkFormat 138 = BC3_SRGB_BLOCK, 16 bytes per 4x4 block)
        let mut bc3_raw = vec![0_u8; blocks * 16];
        for (i, blk) in bc3_raw.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            blk[0] = 0xff;
            blk[1] = 0x80;
            blk[8] = 0xf8;
            blk[9] = 0x00;
            blk[10] = 0x00;
            blk[11] = 0x1f;
            blk[12..16].copy_from_slice(&((i as u32).wrapping_mul(0x9e37_79b9)).to_le_bytes());
        }
        let ktx_bc3 = make_ktx2_raw(138, w, h, &bc3_raw);
        bench("ktx2_decode_bc3_1024", 15, || {
            let tex = relic_image::decode_ktx2(black_box(&ktx_bc3)).expect("decode ktx2 bc3");
            black_box(tex);
        });

        // BC5 (vkFormat 141 = BC5_UNORM_BLOCK, 16 bytes per 4x4 block)
        let ktx_bc5 = make_ktx2_raw(141, w, h, &bc3_raw);
        bench("ktx2_decode_bc5_1024", 15, || {
            let tex = relic_image::decode_ktx2(black_box(&ktx_bc5)).expect("decode ktx2 bc5");
            black_box(tex);
        });
    }
}
