//! GPU upload and WGSL bindings for opt-in audio-reactive custom shaders
//! (`--features audio-reactive`).
//!
//! [`GpuAudioSpectrum`] maintains a compact `64 × 1` `Rgba8Unorm` texture (256 bytes, exact
//! WebGPU row-alignment multiple, filterable under [`wgpu::Features::empty()`]) plus a 32-byte
//! [`RelicAudioUniform`] buffer, dirty-tracked so paused or unchanged scenes perform zero GPU
//! uploads and zero heap allocations per frame.

use bytemuck::{Pod, Zeroable};
use relic_core::{AUDIO_SPECTRUM_BINS, AudioSpectrum};
use wgpu::util::DeviceExt;

use crate::upload::BufferUploader;

/// WGSL declarations and helper functions appended to fragment-only custom shaders in
/// [`crate::ShaderPass`] when `--features audio-reactive` is enabled.
///
/// Provides:
/// * `@group(0) @binding(1) var<uniform> relic_audio: RelicAudio;`
/// * `@group(0) @binding(2) var relic_audio_tex: texture_2d<f32>;` (`64 × 1` `Rgba8Unorm`)
/// * `@group(0) @binding(3) var relic_audio_sampler: sampler;` (linear clamp-to-edge)
/// * `relic_audio_bands() -> vec4<f32>` returning `(bass, mid, treble, beat_pulse)`
/// * `relic_audio_energy() -> vec4<f32>` returning `(low_mid, high_mid, rms, peak)`
/// * `relic_audio_bin(u: f32) -> f32` sampling the smoothly interpolated 64-bin spectrum at `u`
pub const SHADER_AUDIO_WGSL: &str = r#"
struct RelicAudio {
    bands: vec4<f32>,
    energy: vec4<f32>,
};

@group(0) @binding(1) var<uniform> relic_audio: RelicAudio;
@group(0) @binding(2) var relic_audio_tex: texture_2d<f32>;
@group(0) @binding(3) var relic_audio_sampler: sampler;

fn relic_audio_bands() -> vec4<f32> {
    return relic_audio.bands;
}

fn relic_audio_energy() -> vec4<f32> {
    return relic_audio.energy;
}

fn relic_audio_bin(u: f32) -> f32 {
    return textureSampleLevel(relic_audio_tex, relic_audio_sampler, vec2<f32>(clamp(u, 0.0, 1.0), 0.5), 0.0).r;
}
"#;

/// Per-frame audio summary uniform block bound at `@group(0) @binding(1)` in [`crate::ShaderPass`]
/// (32 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct RelicAudioUniform {
    /// `[bass, mid, treble, beat_pulse]` in `0.0..=1.0`.
    pub bands: [f32; 4],
    /// `[low_mid, high_mid, rms, peak]` in `0.0..=1.0`.
    pub energy: [f32; 4],
}

impl RelicAudioUniform {
    /// Converts an optional [`AudioSpectrum`] into its GPU uniform representation.
    #[must_use]
    pub fn from_spectrum(spectrum: Option<&AudioSpectrum>) -> Self {
        let Some(s) = spectrum else {
            return Self::zeroed();
        };
        Self {
            bands: s.bands_vec4(),
            energy: [
                sanitize_unit(s.low_mid),
                sanitize_unit(s.high_mid),
                sanitize_unit(s.rms),
                sanitize_unit(s.peak),
            ],
        }
    }
}

#[inline]
fn sanitize_unit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn unit_to_u8(v: f32) -> u8 {
    (sanitize_unit(v) * 255.0).round() as u8
}

/// GPU-side dirty-tracked `64 × 1` audio spectrum texture and summary uniform buffer.
#[derive(Debug)]
pub struct GpuAudioSpectrum {
    uniform_buf: wgpu::Buffer,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    uploaded: bool,
    last_uniform: RelicAudioUniform,
    last_texels: [u8; AUDIO_SPECTRUM_BINS * 4],
}

impl GpuAudioSpectrum {
    /// Allocates the `64 × 1` `Rgba8Unorm` texture, clamp-to-edge linear sampler, and 32-byte
    /// uniform buffer using only [`wgpu::Features::empty()`].
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-audio-spectrum-ub"),
            contents: bytemuck::bytes_of(&RelicAudioUniform::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-audio-spectrum-tex"),
            size: wgpu::Extent3d {
                width: AUDIO_SPECTRUM_BINS as u32,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("relic-audio-spectrum-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        Self {
            uniform_buf,
            texture,
            view,
            sampler,
            uploaded: false,
            last_uniform: RelicAudioUniform::zeroed(),
            last_texels: [0; AUDIO_SPECTRUM_BINS * 4],
        }
    }

    /// Underlying [`RelicAudioUniform`] buffer (`@group(0) @binding(1)`).
    #[inline]
    pub fn uniform_buffer(&self) -> &wgpu::Buffer {
        &self.uniform_buf
    }

    /// `64 × 1` `Rgba8Unorm` spectrum texture view (`@group(0) @binding(2)`).
    #[inline]
    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// Linear clamp-to-edge sampler for the spectrum texture (`@group(0) @binding(3)`).
    #[inline]
    pub fn sampler(&self) -> &wgpu::Sampler {
        &self.sampler
    }

    /// Uploads `spectrum` to the GPU using `queue` only if its quantized bins or uniform bands
    /// changed since the previous upload (or on the very first frame). Returns `true` when an
    /// upload occurred.
    pub fn upload(&mut self, queue: &wgpu::Queue, spectrum: Option<&AudioSpectrum>) -> bool {
        let mut uploader = BufferUploader::from_queue(queue);
        self.upload_if_dirty(&mut uploader, spectrum)
    }

    pub(crate) fn upload_if_dirty(
        &mut self,
        uploader: &mut BufferUploader<'_>,
        spectrum: Option<&AudioSpectrum>,
    ) -> bool {
        let uniform = RelicAudioUniform::from_spectrum(spectrum);
        let mut texels = [0_u8; AUDIO_SPECTRUM_BINS * 4];
        if let Some(s) = spectrum {
            let rms_u8 = unit_to_u8(s.rms);
            let peak_u8 = unit_to_u8(s.peak);
            let beat_u8 = unit_to_u8(s.beat_pulse);
            for (i, &bin) in s.bins.iter().enumerate() {
                let base = i * 4;
                texels[base] = unit_to_u8(bin);
                texels[base + 1] = rms_u8;
                texels[base + 2] = peak_u8;
                texels[base + 3] = beat_u8;
            }
        }

        if self.uploaded && uniform == self.last_uniform && texels == self.last_texels {
            return false;
        }

        uploader.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniform));
        uploader.queue().write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &texels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some((AUDIO_SPECTRUM_BINS * 4) as u32),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: AUDIO_SPECTRUM_BINS as u32,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        self.last_uniform = uniform;
        self.last_texels = texels;
        self.uploaded = true;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuContext;

    #[test]
    fn audio_uniform_layout_is_32_bytes_and_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<RelicAudioUniform>(), 32);
        assert_eq!(std::mem::size_of::<RelicAudioUniform>() % 16, 0);
        // 64 RGBA8 texels = 256 bytes, an exact WebGPU COPY_BYTES_PER_ROW_ALIGNMENT multiple.
        assert_eq!((AUDIO_SPECTRUM_BINS * 4) % 256, 0);
    }

    #[test]
    fn gpu_audio_spectrum_dirty_tracks_uploads() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let mut gpu_spec = GpuAudioSpectrum::new(&gpu.device);
        let spec_a = AudioSpectrum::from_bins([0.5; AUDIO_SPECTRUM_BINS]);
        let spec_b = AudioSpectrum::from_bins([0.8; AUDIO_SPECTRUM_BINS]);

        let mut uploader = BufferUploader::from_queue(&gpu.queue);
        assert!(gpu_spec.upload_if_dirty(&mut uploader, Some(&spec_a)));
        // Identical spectrum -> zero uploads.
        assert!(!gpu_spec.upload_if_dirty(&mut uploader, Some(&spec_a)));
        // Changed spectrum -> uploads once.
        assert!(gpu_spec.upload_if_dirty(&mut uploader, Some(&spec_b)));
        assert!(!gpu_spec.upload_if_dirty(&mut uploader, Some(&spec_b)));
    }

    #[test]
    fn shader_pass_samples_audio_spectrum_texture_and_bands_in_wgsl() {
        use std::f32::consts::FRAC_PI_2;

        use glam::{Mat4, Vec3};
        use relic_core::{OrthographicCamera, plane_mesh};

        use crate::{OffscreenTarget, RelicScene, ShaderDrawCall, ShaderPass, TargetFormats};

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let (w, h) = (32_u32, 32_u32);
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let mut pass_obj = ShaderPass::new(&gpu.device, formats);

        let mut bins = [0.0_f32; AUDIO_SPECTRUM_BINS];
        for (i, b) in bins.iter_mut().enumerate() {
            *b = if i < 16 { 0.9 } else { 0.1 };
        }
        let mut spectrum = AudioSpectrum::from_bins(bins);
        spectrum.beat_pulse = 0.85;
        pass_obj.update_audio_spectrum(&gpu.queue, Some(&spectrum));

        let cam = OrthographicCamera::new(1.0, 1.0, 0.1, 20.0)
            .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);
        let scene_u = RelicScene::from_camera(&cam, [0.0; 3], 0.0, 0.0, 0.0);
        let mesh = plane_mesh(2.0, 2.0);
        let wgsl = r#"
@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let b = relic_audio_bands();
    let low_bin = relic_audio_bin(0.1);
    let high_bin = relic_audio_bin(0.8);
    return vec4<f32>(low_bin, b.w, high_bin, 1.0);
}
"#;
        let call =
            ShaderDrawCall::fragment(1, &mesh, wgsl).with_world(Mat4::from_rotation_x(FRAC_PI_2));
        pass_obj.prepare(&gpu.device, &gpu.queue, &scene_u, &[call]);

        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut rp = target.begin(&mut enc, wgpu::Color::BLACK);
            pass_obj.draw(&mut rp);
        }
        gpu.queue.submit([enc.finish()]);

        let Ok(rgba) = target.read_rgba(&gpu.device, &gpu.queue) else {
            return;
        };
        let center = ((h / 2) * w + (w / 2)) as usize * 4;
        let (r, g, b) = (rgba[center], rgba[center + 1], rgba[center + 2]);
        assert!(r > 180, "expected high low_bin in R, got ({r}, {g}, {b})");
        assert!(
            g > 180,
            "expected high beat_pulse in G, got ({r}, {g}, {b})"
        );
        assert!(b < 140, "expected lower high_bin in B, got ({r}, {g}, {b})");
    }
}
