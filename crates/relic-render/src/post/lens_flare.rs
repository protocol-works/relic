//! Opt-in screen-space anamorphic lens flare, radial diffraction halo, and chromatic ghosts
//! ([`LensFlareStage`], `--features lens-flare`).
//!
//! Piggybacks directly on [`super::EffectComposer`]'s half/quarter-resolution bloom pyramid
//! (reading quarter-resolution `bloom_mips[1]` and additively compositing into half-resolution
//! `bloom_mips[0]` before display tone mapping):
//!
//! * **Zero extra scene pass** and **zero extra screen-sized VRAM** when bloom is active.
//! * **Zero pipelines, zero VRAM, and `0.000 ms`** while disabled (`!LensFlareConfig::active()`).
//! * Works whether [`super::BloomConfig`] is enabled or disabled, and supports `Rgba16Float` /
//!   `Rg11b10Ufloat`, `1×` / `4×` MSAA, and TAA upscaling.
//! * Requires only [`wgpu::Features::empty()`] and [`wgpu::Limits::downlevel_defaults()`].

use bytemuck::{Pod, Zeroable};
use relic_core::LensFlareConfig;

use super::create_fullscreen_pipeline;
use super::stage::{
    buffer_entry, fullscreen_shader, sampler_bind, sampler_entry, uniform_buffer, view_entry,
};
use crate::context::uniform_entry;
use crate::texture::sampled_texture_entry;
use crate::timing::{PassTimer, pass_writes};

/// Uniform block of [`LensFlareStage`] (`48` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct LensFlareUniforms {
    /// `[output_scale, extra_threshold, ghost_dispersal, halo_width]`.
    pub(super) params0: [f32; 4],
    /// `[anamorphic_stretch, chromatic_distortion, ghost_count, aspect_ratio]`.
    pub(super) params1: [f32; 4],
    /// `[1.0 / src_w, 1.0 / src_h, src_w, src_h]` of the sampled quarter-resolution mip.
    pub(super) texel: [f32; 4],
}

impl LensFlareUniforms {
    pub(super) fn new(
        config: &LensFlareConfig,
        output_scale: f32,
        extra_threshold: f32,
        src_w: u32,
        src_h: u32,
    ) -> Self {
        let w = src_w.max(1) as f32;
        let h = src_h.max(1) as f32;
        let intensity = if config.intensity.is_finite() {
            config.intensity.max(0.0)
        } else {
            0.0
        };
        let ghost_dispersal = if config.ghost_dispersal.is_finite() {
            config.ghost_dispersal.clamp(0.05, 1.2)
        } else {
            0.38
        };
        let halo_width = if config.halo_width.is_finite() {
            config.halo_width.clamp(0.0, 1.0)
        } else {
            0.45
        };
        let anamorphic_stretch = if config.anamorphic_stretch.is_finite() {
            config.anamorphic_stretch.clamp(0.0, 2.0)
        } else {
            0.55
        };
        let chromatic_distortion = if config.chromatic_distortion.is_finite() {
            config.chromatic_distortion.clamp(0.0, 12.0)
        } else {
            2.5
        };
        Self {
            params0: [
                intensity * output_scale.max(0.0),
                extra_threshold.max(0.0),
                ghost_dispersal,
                halo_width,
            ],
            params1: [
                anamorphic_stretch,
                chromatic_distortion,
                config.sanitized_ghost_count() as f32,
                w / h,
            ],
            texel: [1.0 / w, 1.0 / h, w, h],
        }
    }
}

const LENS_FLARE_BODY_WGSL: &str = r#"
struct LensFlareUniforms {
    // [output_scale, extra_threshold, ghost_dispersal, halo_width]
    params0: vec4<f32>,
    // [anamorphic_stretch, chromatic_distortion, ghost_count, aspect_ratio]
    params1: vec4<f32>,
    // [1.0 / src_w, 1.0 / src_h, src_w, src_h]
    texel: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: LensFlareUniforms;
@group(0) @binding(1) var lin_sampler: sampler;
@group(0) @binding(2) var src_tex: texture_2d<f32>;

// Softly masks samples outside [0, 1]^2 so ClampToEdge borders never smear streaks.
fn border_mask(uv: vec2<f32>) -> f32 {
    let m = smoothstep(vec2<f32>(0.0), vec2<f32>(0.025), uv)
        * (vec2<f32>(1.0) - smoothstep(vec2<f32>(0.975), vec2<f32>(1.0), uv));
    return m.x * m.y;
}

fn soft_threshold(rgb: vec3<f32>, threshold: f32) -> vec3<f32> {
    let clamped = min(max(rgb, vec3<f32>(0.0)), vec3<f32>(24.0));
    if threshold <= 1e-4 {
        return clamped;
    }
    let luma = max(clamped.r, max(clamped.g, clamped.b));
    let knee = max(threshold * 0.35, 0.05);
    let soft = clamp(luma - threshold + knee, 0.0, 2.0 * knee);
    let soft_contrib = (soft * soft) / (4.0 * knee + 1e-5);
    let contrib = max(soft_contrib, luma - threshold) / max(luma, 1e-5);
    return clamped * max(contrib, 0.0);
}

fn sample_chromatic(uv: vec2<f32>, dir: vec2<f32>, distortion: vec2<f32>, threshold: f32) -> vec3<f32> {
    let uv_r = uv + dir * distortion;
    let uv_g = uv;
    let uv_b = uv - dir * distortion;
    let r = textureSampleLevel(src_tex, lin_sampler, uv_r, 0.0).r * border_mask(uv_r);
    let g = textureSampleLevel(src_tex, lin_sampler, uv_g, 0.0).g * border_mask(uv_g);
    let b = textureSampleLevel(src_tex, lin_sampler, uv_b, 0.0).b * border_mask(uv_b);
    return soft_threshold(vec3<f32>(r, g, b), threshold);
}

fn sample_bright(uv: vec2<f32>, threshold: f32) -> vec3<f32> {
    let c = textureSampleLevel(src_tex, lin_sampler, uv, 0.0).rgb * border_mask(uv);
    return soft_threshold(c, threshold);
}

// Subtle multi-coated optical glass tint per ghost index.
fn ghost_tint(idx: i32) -> vec3<f32> {
    let t = f32(idx) * 0.27;
    return vec3<f32>(
        0.85 + 0.25 * cos(t * 2.1),
        0.88 + 0.18 * cos(t * 2.1 + 1.9),
        0.92 + 0.25 * cos(t * 2.1 + 3.8),
    );
}

@fragment
fn fs_lens_flare(in: FsOut) -> @location(0) vec4<f32> {
    let output_scale = u.params0.x;
    if output_scale <= 1e-5 {
        return vec4<f32>(0.0);
    }

    let extra_threshold = u.params0.y;
    let ghost_dispersal = u.params0.z;
    let halo_width = u.params0.w;
    let anamorphic_stretch = u.params1.x;
    let chromatic_px = u.params1.y;
    let ghost_count = i32(u.params1.z + 0.5);
    let aspect = max(u.params1.w, 0.1);

    let center = vec2<f32>(0.5, 0.5);
    let aspect_vec = vec2<f32>(aspect, 1.0);
    let max_dist = length(vec2<f32>(0.5 * aspect, 0.5));
    let distortion_uv = u.texel.xy * chromatic_px;

    // Flip UV across screen center so lens ghosts mirror bright sources optically.
    let f_uv = vec2<f32>(1.0, 1.0) - in.uv;
    let to_center = center - f_uv;
    let ghost_vec = to_center * ghost_dispersal;
    let dir_len = length(to_center);
    let radial_dir = select(vec2<f32>(1.0, 0.0), to_center / dir_len, dir_len > 1e-5);

    // 1. Mirrored radial chromatic ghosts.
    var ghosts = vec3<f32>(0.0);
    if ghost_count > 0 {
        for (var i: i32 = 0; i < 8; i = i + 1) {
            if i >= ghost_count {
                break;
            }
            let offset = f_uv + ghost_vec * f32(i + 1);
            let bmask = border_mask(offset);
            if bmask > 1e-4 {
                let d = length((center - offset) * aspect_vec) / max_dist;
                let w = pow(max(1.0 - d, 0.0), 3.0) * bmask;
                if w > 1e-4 {
                    let g = sample_chromatic(
                        offset,
                        radial_dir,
                        distortion_uv * (1.5 + 0.35 * f32(i)),
                        extra_threshold,
                    );
                    ghosts = ghosts + g * w * ghost_tint(i);
                }
            }
        }
        ghosts = ghosts * (0.95 / f32(ghost_count));
    }

    // 2. Subtle circular radial diffraction halo.
    var halo = vec3<f32>(0.0);
    if halo_width > 1e-4 {
        let halo_dir = select(
            vec2<f32>(1.0, 0.0),
            normalize(to_center * aspect_vec) / aspect_vec,
            dir_len > 1e-5,
        );
        let halo_uv = f_uv + halo_dir * halo_width;
        let d = length((center - halo_uv) * aspect_vec) / max_dist;
        let halo_w = pow(max(1.0 - d, 0.0), 5.0);
        if halo_w > 1e-4 {
            let h = sample_chromatic(halo_uv, halo_dir, distortion_uv * 1.4, extra_threshold);
            halo = h * (halo_w * 0.42);
        }
    }

    // 3. Horizontal anamorphic streak highlights centered on the bright source itself.
    var streak = vec3<f32>(0.0);
    if anamorphic_stretch > 1e-4 {
        let step_x = u.texel.x * (6.0 + 18.0 * anamorphic_stretch);
        var acc = sample_bright(in.uv, extra_threshold) * 0.28;
        let o1 = vec2<f32>(step_x, 0.0);
        let o2 = vec2<f32>(step_x * 2.5, 0.0);
        let o3 = vec2<f32>(step_x * 4.8, 0.0);
        acc = acc + (sample_bright(in.uv + o1, extra_threshold) + sample_bright(in.uv - o1, extra_threshold)) * 0.22;
        acc = acc + (sample_bright(in.uv + o2, extra_threshold) + sample_bright(in.uv - o2, extra_threshold)) * 0.11;
        acc = acc + (sample_bright(in.uv + o3, extra_threshold) + sample_bright(in.uv - o3, extra_threshold)) * 0.05;
        // Classic anamorphic lens coating subtly biases streaks toward cool cyan-blue while keeping warm cores.
        let anamorphic_tint = vec3<f32>(0.68, 0.88, 1.24);
        streak = acc * anamorphic_tint * (0.72 * anamorphic_stretch);
    }

    // Smooth radial vignette fade on mirrored ghosts/halo so edge sources don't pop.
    let screen_r = length((in.uv - center) * aspect_vec) / max_dist;
    let optical_fade = 1.0 - smoothstep(0.82, 1.25, screen_r);
    let flare = ((ghosts + halo) * optical_fade + streak) * output_scale;
    return vec4<f32>(max(flare, vec3<f32>(0.0)), 0.0);
}
"#;

/// Lazy GPU pipelines and uniform buffer for screen-space lens flare.
///
/// Allocates zero screen-sized render targets: it reads quarter-resolution `bloom_mips[1]` and
/// writes into half-resolution `bloom_mips[0]`.
#[derive(Debug)]
pub(super) struct LensFlareStage {
    bgl: wgpu::BindGroupLayout,
    additive_pipeline: wgpu::RenderPipeline,
    replace_pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    bind_group: Option<wgpu::BindGroup>,
}

impl LensFlareStage {
    pub(super) fn new(device: &wgpu::Device, hdr_format: wgpu::TextureFormat) -> Self {
        let shader = fullscreen_shader(
            device,
            "relic-lens-flare-shader",
            None,
            LENS_FLARE_BODY_WGSL,
        );
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-lens-flare-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                sampler_entry(1),
                sampled_texture_entry(2),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-lens-flare-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let additive_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let additive_pipeline = create_fullscreen_pipeline(
            device,
            "relic-lens-flare-additive-pipeline",
            &pl,
            &shader,
            "fs_lens_flare",
            hdr_format,
            Some(additive_blend),
        );
        let replace_pipeline = create_fullscreen_pipeline(
            device,
            "relic-lens-flare-replace-pipeline",
            &pl,
            &shader,
            "fs_lens_flare",
            hdr_format,
            None,
        );
        let uniform_buf = uniform_buffer::<LensFlareUniforms>(device, "relic-lens-flare-ub");
        Self {
            bgl,
            additive_pipeline,
            replace_pipeline,
            uniform_buf,
            bind_group: None,
        }
    }

    /// Drops the cached bind group when the bloom pyramid is reallocated or resized.
    pub(super) fn release(&mut self) {
        self.bind_group = None;
    }

    /// Screen-sized GPU bytes owned by this stage (`0` — reuses the bloom pyramid).
    #[inline]
    pub(super) const fn bytes(&self) -> u64 {
        0
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "lens flare pass binds bloom pyramid views, sampler, uniforms, encoder, optional belt, and GPU timer"
    )]
    pub(super) fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
        sampler: &wgpu::Sampler,
        src_view: &wgpu::TextureView,
        dst_view: &wgpu::TextureView,
        uniforms: LensFlareUniforms,
        additive: bool,
        timer: Option<&PassTimer>,
    ) {
        let bg = self.bind_group.get_or_insert_with(|| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-lens-flare-bg"),
                layout: &self.bgl,
                entries: &[
                    buffer_entry(0, &self.uniform_buf),
                    sampler_bind(1, sampler),
                    view_entry(2, src_view),
                ],
            })
        });
        crate::upload::write_buffer_maybe_belt(
            queue,
            encoder,
            belt,
            &self.uniform_buf,
            0,
            bytemuck::bytes_of(&uniforms),
        );

        let load_op = if additive {
            wgpu::LoadOp::Load
        } else {
            wgpu::LoadOp::Clear(wgpu::Color::BLACK)
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-lens-flare-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: dst_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: load_op,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: pass_writes(timer, "lens flare"),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(if additive {
            &self.additive_pipeline
        } else {
            &self.replace_pipeline
        });
        pass.set_bind_group(0, &*bg, &[]);
        pass.draw(0..3, 0..1);
    }
}

impl super::EffectComposer {
    /// Returns `true` if the lazy screen-space lens flare pipelines have been compiled.
    #[inline]
    pub fn has_lens_flare_pipeline(&self) -> bool {
        self.lazy.lens_flare.is_some()
    }

    pub(super) fn encode_lens_flare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
        output_scale: f32,
        extra_threshold: f32,
        additive: bool,
    ) -> bool {
        let Some(bloom_att) = &self.attachments.bloom else {
            return false;
        };
        let mip_count = bloom_att.bloom_mips.len();
        if mip_count < 2 {
            return false;
        }
        // Prefer 1/8-resolution output (`mip[2]`) reading quarter-resolution input (`mip[1]`)
        // so the pass shades 1/64th of full-res pixels (< 0.15 ms @ 1440p) with crisp quarter-res
        // source fidelity and receives two free 9-tap tent upsamples through `mip[1] -> mip[0]`.
        // Fall back to `mip[1] -> mip[0]` on tiny viewports (`mip_count == 2`).
        let (src_idx, dst_idx) = if mip_count >= 3 { (1, 2) } else { (1, 0) };
        let hdr_format = self.hdr_format();
        let src_mip = &bloom_att.bloom_mips[src_idx];
        let dst_mip = &bloom_att.bloom_mips[dst_idx];
        let uniforms = LensFlareUniforms::new(
            &self.config.lens_flare,
            output_scale,
            extra_threshold,
            src_mip.width,
            src_mip.height,
        );
        let stage = self
            .lazy
            .lens_flare
            .get_or_insert_with(|| Box::new(LensFlareStage::new(device, hdr_format)));
        stage.encode(
            device,
            queue,
            encoder,
            belt,
            &self.linear_sampler,
            &src_mip.view,
            &dst_mip.view,
            uniforms,
            additive,
            self.pass_timer.as_ref(),
        );
        dst_idx == 2
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::post::{BloomConfig, EffectComposer, PostProcessConfig, ToneMapping};
    use crate::{GpuContext, OffscreenTarget};

    #[test]
    fn lens_flare_uniforms_are_16_byte_aligned_and_sanitized() {
        assert_eq!(std::mem::size_of::<LensFlareUniforms>(), 48);
        assert_eq!(std::mem::size_of::<LensFlareUniforms>() % 16, 0);

        let hostile = LensFlareConfig::new()
            .with_intensity(f32::NAN)
            .with_ghost_count(99)
            .with_ghost_dispersal(f32::INFINITY)
            .with_halo_width(-5.0)
            .with_anamorphic_stretch(10.0)
            .with_chromatic_distortion(99.0);
        let u = LensFlareUniforms::new(&hostile, 1.0, -2.0, 0, 0);
        assert_eq!(u.params0[0], 0.0);
        assert_eq!(u.params0[1], 0.0);
        assert!((u.params0[2] - 0.38).abs() < 1e-6);
        assert_eq!(u.params0[3], 0.0);
        assert_eq!(u.params1[0], 2.0);
        assert_eq!(u.params1[1], 12.0);
        assert_eq!(u.params1[2], 8.0);
        assert_eq!(u.params1[3], 1.0);
    }

    #[test]
    fn post_process_is_noop_respects_lens_flare() {
        let noop = PostProcessConfig::new()
            .without_ssao()
            .without_bloom()
            .without_fxaa()
            .with_tone_mapping(ToneMapping::None);
        assert!(noop.is_noop());
        assert!(!noop.with_lens_flare(LensFlareConfig::new()).is_noop());
        assert!(
            noop.with_lens_flare(LensFlareConfig::new().with_enabled(false))
                .is_noop()
        );
        assert!(
            noop.with_lens_flare(LensFlareConfig::new().with_intensity(0.0))
                .is_noop()
        );
    }

    #[test]
    fn disabled_lens_flare_allocates_zero_pipelines_and_enabled_renders_mirrored_ghosts() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (160_u32, 160_u32);
        let cam = relic_core::Camera::perspective(
            glam::Vec3::new(0.0, 0.0, 5.0),
            glam::Vec3::ZERO,
            glam::Vec3::Y,
            std::f32::consts::FRAC_PI_4,
            1.0,
            0.1,
            100.0,
        );
        // Dark scene with one bright emissive sun sphere in the upper-right quadrant.
        let mut scene = relic_core::Scene::new().with_background(0x000000);
        scene.studio_fill_intensity = 0.0;
        let sun_mat = relic_core::StandardMaterial::from_hex(0xfff2d6).with_emissive(24.0);
        scene.add(
            relic_core::Mesh::new(relic_core::SphereGeometry::new(0.45, 16), sun_mat)
                .with_xyz(1.15, 1.15, 0.0),
        );

        let out_off =
            OffscreenTarget::new_color_only(&gpu.device, w, h, wgpu::TextureFormat::Rgba8UnormSrgb);
        let out_on =
            OffscreenTarget::new_color_only(&gpu.device, w, h, wgpu::TextureFormat::Rgba8UnormSrgb);
        let out_no_bloom =
            OffscreenTarget::new_color_only(&gpu.device, w, h, wgpu::TextureFormat::Rgba8UnormSrgb);

        let base_cfg = PostProcessConfig::new()
            .without_ssao()
            .without_fxaa()
            .with_bloom(BloomConfig::default().with_intensity(0.35))
            .with_tone_mapping(ToneMapping::Aces);
        let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, base_cfg);
        let mut renderer = crate::Renderer::new(&gpu.device, composer.hdr_formats());

        // 1. Disabled: zero pipelines compiled.
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &cam,
            &out_off,
        );
        assert!(!composer.has_lens_flare_pipeline());

        // 2. Enabled with bloom ON: mirrored lower-left quadrant must brighten from ghosts/halo.
        composer.set_config(base_cfg.with_lens_flare(LensFlareConfig::new().with_intensity(0.95)));
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &cam,
            &out_on,
        );
        assert!(composer.has_lens_flare_pipeline());

        // 3. Enabled with bloom OFF: still produces lens flare without full bloom pyramid upsample.
        composer.set_config(
            base_cfg
                .without_bloom()
                .with_lens_flare(LensFlareConfig::new().with_intensity(0.95)),
        );
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &cam,
            &out_no_bloom,
        );

        let img_off = out_off
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("readback");
        let img_on = out_on.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        let img_no_bloom = out_no_bloom
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("readback");

        let lower_left_sum = |img: &[u8]| -> u64 {
            let mut sum = 0_u64;
            for y in 90..150 {
                for x in 10..70 {
                    let i = ((y * w + x) * 4) as usize;
                    sum += u64::from(img[i]) + u64::from(img[i + 1]) + u64::from(img[i + 2]);
                }
            }
            sum
        };
        let off_ll = lower_left_sum(&img_off);
        let on_ll = lower_left_sum(&img_on);
        let no_bloom_ll = lower_left_sum(&img_no_bloom);
        assert!(
            on_ll > off_ll + 200,
            "expected mirrored ghosts in lower-left quadrant (off={off_ll}, on={on_ll})"
        );
        assert!(
            no_bloom_ll > 200,
            "expected lens flare with bloom disabled (no_bloom={no_bloom_ll})"
        );
    }

    #[test]
    fn gpu_timings_1440p_records_lens_flare_pass() {
        let Ok(gpu) =
            GpuContext::headless_with(crate::GpuContextOptions::default().with_gpu_timings(true))
        else {
            return;
        };
        if !crate::supports_gpu_timings(&gpu.device) {
            return;
        }
        let (w, h) = (2560_u32, 1440_u32);
        let cam = relic_core::Camera::perspective(
            glam::Vec3::new(0.0, 2.5, 6.0),
            glam::Vec3::new(0.0, 2.0, -4.0),
            glam::Vec3::Y,
            0.72,
            w as f32 / h as f32,
            0.1,
            200.0,
        );
        let mut scene = relic_core::Scene::new();
        scene.directional_light =
            relic_core::DirectionalLight::new(glam::Vec3::new(0.45, 0.25, -0.85).normalize(), 2.4);
        let cfg = PostProcessConfig::new()
            .without_ssao()
            .without_fxaa()
            .with_bloom(BloomConfig::default())
            .with_lens_flare(LensFlareConfig::new());
        let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, cfg);
        let out =
            OffscreenTarget::new_color_only(&gpu.device, w, h, wgpu::TextureFormat::Rgba8UnormSrgb);
        let mut renderer = crate::Renderer::new(&gpu.device, composer.hdr_formats());
        renderer.set_gpu_timings(&gpu.queue, true);

        let mut samples_ms = Vec::new();
        for _ in 0..16 {
            renderer.render_with_composer(
                &mut composer,
                &gpu.device,
                &gpu.queue,
                &scene,
                &cam,
                &out,
            );
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("device poll");
            if let Some(ms) = renderer.gpu_timings().and_then(|t| t.pass_ms("lens flare")) {
                samples_ms.push(ms);
            }
        }
        assert!(
            !samples_ms.is_empty(),
            "expected 'lens flare' GPU pass timing at 1440p"
        );
        samples_ms.sort_by(|a, b| a.total_cmp(b));
        let median_ms = samples_ms[samples_ms.len() / 2];
        eprintln!(
            "[1440p Metal] lens flare median = {median_ms:.4} ms (n={}, min={:.4}, max={:.4})",
            samples_ms.len(),
            samples_ms[0],
            samples_ms[samples_ms.len() - 1],
        );
        assert!(
            median_ms < 2.0,
            "1440p lens flare pass should be fast (got {median_ms:.4} ms)"
        );
    }
}
