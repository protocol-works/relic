//! Linear HDR readback shared by the image-based lighting tests.

// From the including file, since the crate's own tests include this one too.
use super::{GpuContext, OffscreenTarget, TargetFormats};

/// A single-sample `Rgba16Float` target, which stores radiance as it is.
pub(crate) fn hdr_target(gpu: &GpuContext, width: u32, height: u32) -> OffscreenTarget {
    OffscreenTarget::new(&gpu.device, width, height, hdr_formats())
}

pub(crate) fn hdr_formats() -> TargetFormats {
    TargetFormats {
        color: wgpu::TextureFormat::Rgba16Float,
        samples: 1,
        ..TargetFormats::default()
    }
}

fn half_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let mantissa = f32::from(bits & 0x03ff);
    let magnitude = match i32::from((bits >> 10) & 0x1f) {
        0 => mantissa * 2.0_f32.powi(-24),
        31 => f32::INFINITY,
        exponent => (1.0 + mantissa / 1024.0) * 2.0_f32.powi(exponent - 15),
    };
    sign * magnitude
}

/// The linear radiance of every pixel of an [`hdr_target`], row by row.
pub(crate) fn read_hdr(gpu: &GpuContext, target: &OffscreenTarget) -> Vec<[f32; 4]> {
    let (width, height) = (target.width(), target.height());
    let stride = (width * 8).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ibl-test-readback"),
        size: u64::from(stride * height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        target.resolve_texture().as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: Some(height),
            },
        },
        target.resolve_texture().size(),
    );
    gpu.queue.submit([encoder.finish()]);
    let slice = buffer.slice(..);
    slice.map_async(wgpu::MapMode::Read, |result| result.expect("map readback"));
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll");
    let bytes = slice
        .get_mapped_range()
        .expect("readback is mapped")
        .to_vec();
    let mut pixels = Vec::with_capacity((width * height) as usize);
    for row in bytes.chunks_exact(stride as usize) {
        for texel in row[..(width * 8) as usize].as_chunks::<8>().0 {
            pixels.push(std::array::from_fn(|c| {
                half_to_f32(u16::from_le_bytes([texel[c * 2], texel[c * 2 + 1]]))
            }));
        }
    }
    pixels
}
