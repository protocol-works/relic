//! Opt-in separable 2-pass (H + V) Jiménez / Burley screen-space subsurface scattering stage
//! ([`SssStage`], `--features pbr-sss`).
//!
//! Runs inside [`super::EffectComposer`]'s HDR chain right after ambient occlusion / contact
//! shadows and before bloom and tone mapping:
//!
//! * **Zero pipelines, zero VRAM, and `0.000 ms`** while disabled (`!SubsurfaceConfig::active()`).
//! * **Depth-discontinuity & sky rejection** guarantees zero color bleed across object silhouettes
//!   or onto background/sky pixels.
//! * Supports `1×` and `4×` MSAA depth, `Rgba16Float` / `Rg11b10Ufloat` HDR targets, and
//!   perspective / orthographic cameras using only [`wgpu::Features::empty()`] and
//!   [`wgpu::Limits::downlevel_defaults()`].

use bytemuck::{Pod, Zeroable};
use relic_core::{Camera, SubsurfaceConfig};

use super::sss_wgsl::SSS_BODY_WGSL;
use super::stage::{
    Attachment, StageCx, buffer_entry, depth_entry, fullscreen_pass, fullscreen_pipeline,
    fullscreen_shader, sampler_bind, sampler_entry, uniform_buffer, view_entry,
};
use crate::context::uniform_entry;
use crate::texture::sampled_texture_entry;

/// Maximum screen-space UV scatter radius to prevent kernel undersampling on very close surfaces.
const MAX_UV_RADIUS: f32 = 0.045;

/// Uniform block of [`SssStage`] (`64` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct SssUniforms {
    /// `[width, height, 1.0 / width, 1.0 / height]`.
    pub(super) viewport: [f32; 4],
    /// `[proj_y, proj_22, proj_32, is_ortho]`.
    pub(super) proj_params: [f32; 4],
    /// `[strength, world_radius, depth_threshold, max_uv_radius]`.
    pub(super) scatter_params: [f32; 4],
    /// `[falloff_r, falloff_g, falloff_b, 0.0]`.
    pub(super) falloff: [f32; 4],
}

impl SssUniforms {
    pub(super) fn new(config: &SubsurfaceConfig, camera: &Camera, viewport: [f32; 4]) -> Self {
        let proj = camera.proj_matrix();
        let cols = proj.to_cols_array_2d();
        let is_ortho = if cols[3][3].abs() > 0.5 { 1.0 } else { 0.0 };
        let proj_y = cols[1][1].abs().max(1e-4);
        let proj_22 = cols[2][2];
        let proj_32 = cols[3][2];

        let strength = if config.strength.is_finite() {
            config.strength.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let radius = if config.radius.is_finite() {
            config.radius.clamp(0.001, 0.5)
        } else {
            0.045
        };
        let depth_threshold = if config.depth_threshold.is_finite() {
            config.depth_threshold.clamp(0.001, 1.0)
        } else {
            0.025
        };
        let sanitize_channel = |v: f32, fallback: f32| {
            if v.is_finite() {
                v.clamp(0.05, 1.0)
            } else {
                fallback
            }
        };
        let falloff = [
            sanitize_channel(config.falloff[0], 1.0),
            sanitize_channel(config.falloff[1], 0.37),
            sanitize_channel(config.falloff[2], 0.22),
            0.0,
        ];

        Self {
            viewport,
            proj_params: [proj_y, proj_22, proj_32, is_ortho],
            scatter_params: [strength, radius, depth_threshold, MAX_UV_RADIUS],
            falloff,
        }
    }
}

#[derive(Debug)]
struct SssPipelines {
    msaa: bool,
    format: wgpu::TextureFormat,
    bgl: wgpu::BindGroupLayout,
    horiz: wgpu::RenderPipeline,
    vert: wgpu::RenderPipeline,
}

impl SssPipelines {
    fn new(device: &wgpu::Device, msaa: bool, format: wgpu::TextureFormat) -> Self {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(if msaa {
                "relic-sss-msaa-bgl"
            } else {
                "relic-sss-1x-bgl"
            }),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                depth_entry(1, msaa),
                sampled_texture_entry(2),
                sampler_entry(3),
            ],
        });
        let shader = fullscreen_shader(
            device,
            if msaa {
                "relic-sss-msaa-shader"
            } else {
                "relic-sss-1x-shader"
            },
            Some(msaa),
            SSS_BODY_WGSL,
        );
        let horiz = fullscreen_pipeline(
            device,
            "relic-sss-h-pipe",
            &bgl,
            &shader,
            "fs_sss_h",
            format,
        );
        let vert = fullscreen_pipeline(
            device,
            "relic-sss-v-pipe",
            &bgl,
            &shader,
            "fs_sss_v",
            format,
        );
        Self {
            msaa,
            format,
            bgl,
            horiz,
            vert,
        }
    }
}

#[derive(Debug)]
struct SssTargets {
    temp_h: Attachment,
    output: Attachment,
}

#[derive(Debug)]
struct SssBindGroups {
    horiz: wgpu::BindGroup,
    vert: wgpu::BindGroup,
}

/// Lazy separable H + V screen-space subsurface scattering stage owned by [`super::EffectComposer`].
#[derive(Debug)]
pub(super) struct SssStage {
    ubo: wgpu::Buffer,
    pipelines: Option<SssPipelines>,
    targets: Option<SssTargets>,
    bind_groups: Option<SssBindGroups>,
}

impl SssStage {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        Self {
            ubo: uniform_buffer::<SssUniforms>(device, "relic-sss-ubo"),
            pipelines: None,
            targets: None,
            bind_groups: None,
        }
    }

    pub(super) fn release(&mut self) {
        self.targets = None;
        self.bind_groups = None;
    }

    pub(super) fn has_attachments(&self) -> bool {
        self.targets.is_some()
    }

    pub(super) fn bytes(&self) -> u64 {
        self.targets
            .as_ref()
            .map_or(0, |t| t.temp_h.bytes() + t.output.bytes())
    }

    /// Ensures pipelines, ping-pong HDR targets, and bind groups match `cx`, returning the
    /// final vertically-scattered HDR view for downstream stages.
    pub(super) fn prepare(
        &mut self,
        cx: &StageCx<'_>,
        src_color: &wgpu::TextureView,
    ) -> wgpu::TextureView {
        let pipe_dirty = self
            .pipelines
            .as_ref()
            .is_none_or(|p| p.msaa != cx.msaa || p.format != cx.hdr_format);
        if pipe_dirty {
            self.pipelines = Some(SssPipelines::new(cx.device, cx.msaa, cx.hdr_format));
            self.bind_groups = None;
        }
        let target_dirty = self.targets.as_ref().is_none_or(|t| {
            t.output.width != cx.width
                || t.output.height != cx.height
                || t.output.format != cx.hdr_format
        });
        if target_dirty {
            self.targets = Some(SssTargets {
                temp_h: Attachment::new(
                    cx.device,
                    "relic-sss-temp-h",
                    cx.width,
                    cx.height,
                    cx.hdr_format,
                ),
                output: Attachment::new(
                    cx.device,
                    "relic-sss-output",
                    cx.width,
                    cx.height,
                    cx.hdr_format,
                ),
            });
            self.bind_groups = None;
        }
        if (cx.rebuild || self.bind_groups.is_none())
            && let (Some(pipes), Some(targets)) = (&self.pipelines, &self.targets)
        {
            let horiz = cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-sss-h-bg"),
                layout: &pipes.bgl,
                entries: &[
                    buffer_entry(0, &self.ubo),
                    view_entry(1, cx.depth),
                    view_entry(2, src_color),
                    sampler_bind(3, cx.sampler),
                ],
            });
            let vert = cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-sss-v-bg"),
                layout: &pipes.bgl,
                entries: &[
                    buffer_entry(0, &self.ubo),
                    view_entry(1, cx.depth),
                    view_entry(2, &targets.temp_h.view),
                    sampler_bind(3, cx.sampler),
                ],
            });
            self.bind_groups = Some(SssBindGroups { horiz, vert });
        }
        self.targets
            .as_ref()
            .map_or_else(|| src_color.clone(), |t| t.output.view.clone())
    }

    /// Uploads sanitized uniforms and records the horizontal and vertical separable SSS passes.
    pub(super) fn encode(
        &self,
        cx: &StageCx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
        cfg: &SubsurfaceConfig,
    ) {
        let (Some(pipes), Some(targets), Some(bgs)) =
            (&self.pipelines, &self.targets, &self.bind_groups)
        else {
            return;
        };
        let uniforms = SssUniforms::new(cfg, cx.camera, cx.viewport());
        crate::upload::write_buffer_maybe_belt(
            cx.queue,
            encoder,
            belt,
            &self.ubo,
            0,
            bytemuck::bytes_of(&uniforms),
        );
        fullscreen_pass(
            encoder,
            "relic-sss-horizontal-pass",
            &targets.temp_h.view,
            &pipes.horiz,
            &bgs.horiz,
            cx.sub_timestamps("subsurface", "sss:horizontal"),
        );
        fullscreen_pass(
            encoder,
            "relic-sss-vertical-pass",
            &targets.output.view,
            &pipes.vert,
            &bgs.vert,
            cx.sub_timestamps("subsurface", "sss:vertical"),
        );
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use relic_core::{
        DirectionalLight, Mesh, PlaneGeometry, Scene, SphereGeometry, StandardMaterial,
        SubsurfaceConfig,
    };

    use super::*;
    use crate::post::{BloomConfig, PostProcessConfig, SsaoConfig, ToneMapping};
    use crate::{EffectComposer, GpuContext, OffscreenTarget, Renderer};

    #[test]
    fn sss_uniforms_are_16_byte_aligned_and_sanitized() {
        assert_eq!(std::mem::size_of::<SssUniforms>(), 64);
        assert_eq!(std::mem::size_of::<SssUniforms>() % 16, 0);

        let cam = Camera::perspective(
            Vec3::new(0.0, 0.0, 5.0),
            Vec3::ZERO,
            Vec3::Y,
            std::f32::consts::FRAC_PI_4,
            16.0 / 9.0,
            0.1,
            100.0,
        );
        let hostile = SubsurfaceConfig::new()
            .with_strength(f32::NAN)
            .with_radius(-1.0)
            .with_falloff([f32::INFINITY, -0.5, f32::NAN])
            .with_depth_threshold(0.0);
        let u = SssUniforms::new(&hostile, &cam, [1280.0, 720.0, 1.0 / 1280.0, 1.0 / 720.0]);
        assert_eq!(u.scatter_params[0], 0.0);
        assert!((u.scatter_params[1] - 0.001).abs() < 1e-6);
        assert!((u.scatter_params[2] - 0.001).abs() < 1e-6);
        assert!((u.falloff[0] - 1.0).abs() < 1e-6);
        assert!((u.falloff[1] - 0.05).abs() < 1e-6);
        assert!((u.falloff[2] - 0.22).abs() < 1e-6);
    }

    #[test]
    fn post_process_is_noop_respects_subsurface() {
        let noop = PostProcessConfig::new()
            .with_ssao(SsaoConfig::disabled())
            .with_bloom(BloomConfig::disabled())
            .with_tone_mapping(ToneMapping::None)
            .with_exposure(1.0)
            .with_fxaa(false);
        assert!(noop.is_noop());
        assert!(!noop.with_subsurface(SubsurfaceConfig::new()).is_noop());
        assert!(
            noop.with_subsurface(SubsurfaceConfig::new().with_enabled(false))
                .is_noop()
        );
        assert!(
            noop.with_subsurface(SubsurfaceConfig::new().with_strength(0.0))
                .is_noop()
        );
    }

    /// Headless GPU behavior & parity test:
    /// 1. Disabled SSS allocates zero pipelines and zero attachments.
    /// 2. Enabled warm-wax SSS produces smooth warm subsurface scatter across a lit/shadowed
    ///    sphere terminator (higher red/blue warmth in the shadow transition than SSS-off).
    /// 3. Sky / background pixels right next to the bright sphere silhouette stay crisp with zero
    ///    bleed across the depth discontinuity.
    #[test]
    fn gpu_sss_warmth_zero_silhouette_bleed_and_zero_cost_when_disabled() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (256_u32, 256_u32);
        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_ambient_light(relic_core::AmbientLight::new(0x000000, 0.0))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(1.0, 0.15, 0.2).normalize(), 4.5)
                    .with_color_hex(0xfff4ea),
            );
        scene.studio_fill_intensity = 0.0;
        let mat = StandardMaterial::dielectric_hex(0xd9c7b8, 0.55);
        scene.add(Mesh::new(SphereGeometry::new(1.0, 48), mat));

        // Background card far behind the sphere (depth discontinuity test against geometry too).
        let bg_mat = StandardMaterial::dielectric_hex(0x000000, 1.0);
        scene.add(
            Mesh::new(PlaneGeometry::new(20.0, 20.0), bg_mat)
                .with_xyz(0.0, 0.0, -8.0)
                .with_rotation(glam::Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
        );

        let camera = Camera::perspective(
            Vec3::new(0.0, 0.0, 3.5),
            Vec3::ZERO,
            Vec3::Y,
            std::f32::consts::FRAC_PI_4,
            1.0,
            0.1,
            100.0,
        );
        let base_cfg = PostProcessConfig::new()
            .with_ssao(SsaoConfig::disabled())
            .with_bloom(BloomConfig::disabled())
            .with_tone_mapping(ToneMapping::None)
            .with_exposure(1.0)
            .with_fxaa(false);

        let out_base =
            OffscreenTarget::new_color_only(&gpu.device, w, h, wgpu::TextureFormat::Rgba8UnormSrgb);
        let out_sss =
            OffscreenTarget::new_color_only(&gpu.device, w, h, wgpu::TextureFormat::Rgba8UnormSrgb);
        let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, base_cfg);
        let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());

        // 1. Render with SSS disabled: zero pipelines, zero attachments.
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &camera,
            &out_base,
        );
        assert!(
            !composer.has_subsurface_pipeline(),
            "disabled SSS must compile zero pipelines"
        );
        assert!(
            !composer.has_subsurface_attachments(),
            "disabled SSS must allocate zero attachments"
        );

        // 2. Render with warm beeswax SSS enabled.
        let sss_cfg = base_cfg.with_subsurface(
            SubsurfaceConfig::warm_wax()
                .with_strength(0.95)
                .with_radius(0.14)
                .with_depth_threshold(0.025),
        );
        composer.set_config(sss_cfg);
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &camera,
            &out_sss,
        );
        assert!(composer.has_subsurface_pipeline());
        assert!(composer.has_subsurface_attachments());

        let baseline = out_base
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("baseline readback");
        let sss_img = out_sss
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("sss readback");

        // 3. Verify warm subsurface scatter into the shadow terminator along the sphere equator.
        let y = (h / 2) as usize;
        let mut warm_shift_pixels = 0usize;
        for x in (w / 4)..(3 * w / 4) {
            let idx = (y * w as usize + x as usize) * 4;
            let base_r = i32::from(baseline[idx]);
            let base_b = i32::from(baseline[idx + 2]);
            let sss_r = i32::from(sss_img[idx]);
            let sss_b = i32::from(sss_img[idx + 2]);
            // On the dark side of the terminator, warm SSS lifts red significantly more than blue.
            if base_r < 35 && sss_r > base_r + 3 && (sss_r - base_r) > (sss_b - base_b) {
                warm_shift_pixels += 1;
            }
        }
        assert!(
            warm_shift_pixels >= 3,
            "expected warm red-shifted subsurface bleed across sphere terminator, got {warm_shift_pixels} pixels"
        );

        // 4. Verify zero silhouette bleed onto dark background / sky pixels outside the sphere.
        for &(px, py) in &[
            (4_u32, 4_u32),
            (w - 5, 4),
            (4, h - 5),
            (w - 5, h - 5),
            (w - 16, h / 2),
        ] {
            let idx = (py as usize * w as usize + px as usize) * 4;
            assert_eq!(
                &sss_img[idx..idx + 3],
                &baseline[idx..idx + 3],
                "background pixel ({px},{py}) must not receive silhouette bleed"
            );
        }

        // 5. Disabling SSS again frees its attachments immediately.
        composer.set_config(base_cfg);
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &camera,
            &out_base,
        );
        assert!(
            !composer.has_subsurface_attachments(),
            "disabling SSS must release screen-sized targets"
        );
    }

    #[test]
    fn gpu_timings_1440p_records_subsurface_pass() {
        let Ok(gpu) =
            GpuContext::headless_with(crate::GpuContextOptions::default().with_gpu_timings(true))
        else {
            return;
        };
        if !crate::supports_gpu_timings(&gpu.device) {
            return;
        }
        let (w, h) = (2560_u32, 1440_u32);
        let cam = Camera::perspective(
            Vec3::new(0.0, 1.2, 4.5),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::Y,
            0.70,
            w as f32 / h as f32,
            0.1,
            100.0,
        );
        let mut scene = Scene::new()
            .with_background(0x0b0d12)
            .with_directional_light(
                DirectionalLight::new(Vec3::new(0.6, 0.4, 0.5).normalize(), 3.0)
                    .with_color_hex(0xfff0dc),
            );
        let mat = StandardMaterial::dielectric_hex(0xf0cba0, 0.40);
        scene.add(Mesh::new(SphereGeometry::new(1.0, 48), mat).with_xyz(0.0, 1.0, 0.0));

        let cfg = PostProcessConfig::new()
            .without_ssao()
            .without_fxaa()
            .without_bloom()
            .with_subsurface(SubsurfaceConfig::warm_wax());
        let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, cfg);
        let out =
            OffscreenTarget::new_color_only(&gpu.device, w, h, wgpu::TextureFormat::Rgba8UnormSrgb);
        let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());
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
            if let Some(ms) = renderer.gpu_timings().and_then(|t| t.pass_ms("subsurface")) {
                samples_ms.push(ms);
            }
        }
        assert!(
            !samples_ms.is_empty(),
            "expected 'subsurface' GPU pass timing at 1440p"
        );
        samples_ms.sort_by(|a, b| a.total_cmp(b));
        let median_ms = samples_ms[samples_ms.len() / 2];
        eprintln!(
            "[1440p Metal] subsurface (H+V) median = {median_ms:.4} ms (n={}, min={:.4}, max={:.4})",
            samples_ms.len(),
            samples_ms[0],
            samples_ms[samples_ms.len() - 1],
        );
        assert!(
            median_ms < 2.5,
            "1440p subsurface H+V pass should be fast (got {median_ms:.4} ms)"
        );
    }
}
