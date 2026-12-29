//! Opt-in single-pass HDR weather rain streaks and world-space dynamic wetness ripples stage
//! ([`RainStage`], `--features weather-rain`).
//!
//! * **Zero cost while disabled**: lazy pipeline creation and zero screen-sized attachments when
//!   `!RainConfig::active()`. Disabling rain immediately frees its HDR output target.
//! * **Portable**: requires only [`wgpu::Features::empty()`] and
//!   [`wgpu::Limits::downlevel_defaults()`], supporting both `1×` and `4×` MSAA scene depth.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use relic_core::{Camera, RainConfig};

use super::rain_wgsl::RAIN_BODY_WGSL;
use super::stage::{
    Attachment, StageCx, buffer_entry, depth_entry, fullscreen_pass, fullscreen_pipeline,
    fullscreen_shader, uniform_buffer, view_entry,
};
use crate::context::uniform_entry;
use crate::texture::sampled_texture_entry;

/// Uniform block of [`RainStage`] (`176` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct RainUniforms {
    pub(super) inv_view_proj: [[f32; 4]; 4],
    /// `[cam.x, cam.y, cam.z, time]`.
    pub(super) camera_pos_time: [f32; 4],
    /// `[right.x, right.y, right.z, near]`.
    pub(super) camera_right_near: [f32; 4],
    /// `[up.x, up.y, up.z, far]`.
    pub(super) camera_up_far: [f32; 4],
    /// `[fwd.x, fwd.y, fwd.z, aspect]`.
    pub(super) camera_fwd_aspect: [f32; 4],
    /// `[width, height, 1/width, 1/height]`.
    pub(super) viewport: [f32; 4],
    /// `[intensity, wind_slant, ripple_speed, wetness]`.
    pub(super) params0: [f32; 4],
    /// `[streak_opacity, 0.0, 0.0, 0.0]`.
    pub(super) params1: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<RainUniforms>() == 176);
const _: () = assert!(std::mem::size_of::<RainUniforms>().is_multiple_of(16));

fn sanitize_range(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

impl RainUniforms {
    pub(super) fn new(camera: &Camera, config: &RainConfig, viewport: [f32; 4]) -> Self {
        let inv_vp = (camera.proj_matrix() * camera.view_matrix()).inverse();
        let fwd = (camera.target - camera.eye).normalize_or(Vec3::NEG_Z);
        let right = fwd.cross(camera.up).normalize_or(Vec3::X);
        let up = right.cross(fwd).normalize_or(Vec3::Y);
        let near = camera.projection.near();
        let far = camera.projection.far();
        let aspect = (viewport[0] / viewport[1].max(1.0)).max(0.01);

        let time = if config.time.is_finite() {
            config.time
        } else {
            0.0
        };
        let intensity = sanitize_range(config.intensity, 0.0, 2.0, 0.0);
        let wind_slant = sanitize_range(config.wind_slant, -1.0, 1.0, 0.22);
        let ripple_speed = sanitize_range(config.ripple_speed, 0.2, 3.0, 1.0);
        let wetness = sanitize_range(config.wetness, 0.0, 1.0, 0.0);
        let streak_opacity = sanitize_range(config.streak_opacity, 0.0, 1.5, 0.0);

        Self {
            inv_view_proj: inv_vp.to_cols_array_2d(),
            camera_pos_time: [camera.eye.x, camera.eye.y, camera.eye.z, time],
            camera_right_near: [right.x, right.y, right.z, near],
            camera_up_far: [up.x, up.y, up.z, far],
            camera_fwd_aspect: [fwd.x, fwd.y, fwd.z, aspect],
            viewport,
            params0: [intensity, wind_slant, ripple_speed, wetness],
            params1: [streak_opacity, 0.0, 0.0, 0.0],
        }
    }
}

#[derive(Debug)]
struct RainPipeline {
    msaa: bool,
    hdr_format: wgpu::TextureFormat,
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}

/// Lazy single-pass HDR rain streaks & world-space dynamic wetness stage owned by
/// [`super::EffectComposer`].
#[derive(Debug)]
pub(super) struct RainStage {
    ubo: wgpu::Buffer,
    pipeline: Option<RainPipeline>,
    out: Option<Attachment>,
    bind_group: Option<wgpu::BindGroup>,
}

impl RainStage {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        Self {
            ubo: uniform_buffer::<RainUniforms>(device, "relic-rain-ub"),
            pipeline: None,
            out: None,
            bind_group: None,
        }
    }

    fn build_pipeline(
        device: &wgpu::Device,
        msaa: bool,
        hdr_format: wgpu::TextureFormat,
    ) -> RainPipeline {
        let label = if msaa {
            "relic-rain-msaa"
        } else {
            "relic-rain-1x"
        };
        let shader = fullscreen_shader(device, label, Some(msaa), RAIN_BODY_WGSL);
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                depth_entry(1, msaa),
                sampled_texture_entry(2),
            ],
        });
        let pipeline = fullscreen_pipeline(device, label, &bgl, &shader, "fs_rain", hdr_format);
        RainPipeline {
            msaa,
            hdr_format,
            bgl,
            pipeline,
        }
    }

    /// Allocates the full-resolution HDR output target and bind group, returning the output view.
    pub(super) fn prepare(
        &mut self,
        cx: &StageCx<'_>,
        color: &wgpu::TextureView,
    ) -> wgpu::TextureView {
        if self
            .pipeline
            .as_ref()
            .is_none_or(|p| p.msaa != cx.msaa || p.hdr_format != cx.hdr_format)
        {
            self.pipeline = Some(Self::build_pipeline(cx.device, cx.msaa, cx.hdr_format));
            self.bind_group = None;
        }
        if self.out.as_ref().is_none_or(|o| {
            o.width != cx.width || o.height != cx.height || o.format != cx.hdr_format
        }) {
            self.out = Some(Attachment::new(
                cx.device,
                "relic-rain-color",
                cx.width,
                cx.height,
                cx.hdr_format,
            ));
            self.bind_group = None;
        }
        if cx.rebuild || self.bind_group.is_none() {
            let p = self.pipeline.as_ref().unwrap_or_else(|| unreachable!());
            self.bind_group = Some(cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-rain-bg"),
                layout: &p.bgl,
                entries: &[
                    buffer_entry(0, &self.ubo),
                    view_entry(1, cx.depth),
                    view_entry(2, color),
                ],
            }));
        }
        self.out
            .as_ref()
            .unwrap_or_else(|| unreachable!())
            .view
            .clone()
    }

    /// Records the single-pass HDR rain & wetness shader.
    pub(super) fn encode(
        &self,
        cx: &StageCx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
        config: &RainConfig,
    ) {
        let (Some(p), Some(out), Some(bg)) = (&self.pipeline, &self.out, &self.bind_group) else {
            return;
        };
        let uniforms = RainUniforms::new(cx.camera, config, cx.viewport());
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
            "relic-rain-pass",
            &out.view,
            &p.pipeline,
            bg,
            cx.timestamps("rain"),
        );
    }

    /// Releases screen-sized GPU targets and bind groups while keeping compiled pipelines cached.
    pub(super) fn release(&mut self) {
        self.out = None;
        self.bind_group = None;
    }

    pub(super) fn has_attachments(&self) -> bool {
        self.out.is_some()
    }

    pub(super) fn bytes(&self) -> u64 {
        self.out.as_ref().map_or(0, Attachment::bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::post::{EffectComposer, PostProcessConfig, ToneMapping};
    use crate::{GpuContext, OffscreenTarget, Renderer};
    use relic_core::{
        AmbientLight, BoxGeometry, DirectionalLight, Mesh, PlaneGeometry, Scene, StandardMaterial,
    };

    #[test]
    fn rain_uniforms_layout_and_sanitization() {
        assert_eq!(std::mem::size_of::<RainUniforms>(), 176);
        assert_eq!(std::mem::size_of::<RainUniforms>() % 16, 0);
        let cam = Camera::perspective(
            Vec3::new(0.0, 2.0, 6.0),
            Vec3::ZERO,
            Vec3::Y,
            0.8,
            16.0 / 9.0,
            0.1,
            100.0,
        );
        let hostile = RainConfig::new()
            .with_intensity(f32::NAN)
            .with_wind_slant(99.0)
            .with_ripple_speed(-5.0)
            .with_wetness(4.0)
            .with_streak_opacity(-1.0)
            .with_time(f32::INFINITY);
        let u = RainUniforms::new(&cam, &hostile, [1280.0, 720.0, 1.0 / 1280.0, 1.0 / 720.0]);
        assert_eq!(u.camera_pos_time[3], 0.0);
        assert_eq!(u.params0[0], 0.0);
        assert_eq!(u.params0[1], 1.0);
        assert_eq!(u.params0[2], 0.2);
        assert_eq!(u.params0[3], 1.0);
        assert_eq!(u.params1[0], 0.0);
    }

    #[test]
    fn post_process_is_noop_respects_rain() {
        let noop = PostProcessConfig::new()
            .without_ssao()
            .without_bloom()
            .without_fxaa()
            .with_tone_mapping(ToneMapping::None);
        assert!(noop.is_noop());
        assert!(!noop.with_rain(RainConfig::new()).is_noop());
        assert!(
            noop.with_rain(RainConfig::new().with_enabled(false))
                .is_noop()
        );
        assert!(
            noop.with_rain(RainConfig::new().with_intensity(0.0))
                .is_noop()
        );
    }

    fn render_scene(
        ctx: &GpuContext,
        renderer: &mut Renderer,
        composer: &mut EffectComposer,
        target: &OffscreenTarget,
        scene: &Scene,
        camera: &Camera,
    ) -> Vec<u8> {
        renderer.render_with_composer(composer, &ctx.device, &ctx.queue, scene, camera, target);
        target
            .read_rgba(&ctx.device, &ctx.queue)
            .expect("read_rgba")
    }

    fn avg_luma_rect(rgba: &[u8], w: u32, x0: u32, y0: u32, x1: u32, y1: u32) -> f32 {
        let mut sum = 0.0_f64;
        let mut count = 0_u64;
        for y in y0..y1 {
            for x in x0..x1 {
                let idx = ((y * w + x) * 4) as usize;
                let r = f64::from(rgba[idx]) / 255.0;
                let g = f64::from(rgba[idx + 1]) / 255.0;
                let b = f64::from(rgba[idx + 2]) / 255.0;
                sum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
                count += 1;
            }
        }
        (sum / count.max(1) as f64) as f32
    }

    fn mean_abs_diff_rect(a: &[u8], b: &[u8], w: u32, x0: u32, y0: u32, x1: u32, y1: u32) -> f32 {
        let mut sum = 0.0_f64;
        let mut count = 0_u64;
        for y in y0..y1 {
            for x in x0..x1 {
                let idx = ((y * w + x) * 4) as usize;
                let dr = (f64::from(a[idx]) - f64::from(b[idx])).abs();
                let dg = (f64::from(a[idx + 1]) - f64::from(b[idx + 1])).abs();
                let db = (f64::from(a[idx + 2]) - f64::from(b[idx + 2])).abs();
                sum += (dr + dg + db) / (3.0 * 255.0);
                count += 1;
            }
        }
        (sum / count.max(1) as f64) as f32
    }

    #[test]
    fn gpu_rain_ripples_depth_occlusion_and_zero_overhead_when_disabled() {
        let Ok(ctx) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (160, 120);
        let base_cfg = PostProcessConfig::new()
            .without_ssao()
            .without_bloom()
            .without_fxaa()
            .with_tone_mapping(ToneMapping::Aces);
        let mut composer = EffectComposer::with_config(&ctx.device, w, h, 1, base_cfg);
        let target =
            OffscreenTarget::new_color_only(&ctx.device, w, h, wgpu::TextureFormat::Rgba8UnormSrgb);
        let mut renderer = Renderer::new(&ctx.device, composer.hdr_formats());

        let mut scene = Scene::new()
            .with_background(0x101824)
            .with_ambient_light(AmbientLight::new(0x4b5c78, 0.55))
            .with_directional_light(DirectionalLight::new(Vec3::new(0.4, 0.85, 0.35), 1.4));

        // Upward-facing matte stone floor in the lower half of the frame.
        let floor_mat = StandardMaterial::dielectric_hex(0x6e7888, 0.75);
        scene.add(Mesh::new(PlaneGeometry::new(16.0, 16.0), floor_mat));

        // Foreground vertical occluder slab on the left (dist ~ 1.6m, strictly in front of all rain layers).
        let wall_mat = StandardMaterial::dielectric_hex(0x14161a, 0.95);
        scene.add(Mesh::new(BoxGeometry::new(2.8, 3.2, 0.3), wall_mat).with_xyz(-1.55, 1.75, 3.65));

        let camera = Camera::perspective(
            Vec3::new(0.0, 2.2, 5.0),
            Vec3::new(0.0, 0.7, 0.0),
            Vec3::Y,
            0.85,
            w as f32 / h as f32,
            0.1,
            80.0,
        );

        // 1. Disabled: zero rain attachments allocated.
        let dry_img = render_scene(&ctx, &mut renderer, &mut composer, &target, &scene, &camera);
        assert!(
            !composer.has_rain_attachments(),
            "rain attachments must not be allocated while RainConfig is disabled"
        );

        // 2. Enabled at t = 0.0 and t = 2.0: floor shows porous darkening + animated ripples.
        let rain_t0 = RainConfig::new()
            .with_intensity(1.1)
            .with_wetness(0.9)
            .with_streak_opacity(0.0)
            .with_time(0.0);
        composer.set_config(base_cfg.with_rain(rain_t0));
        let wet_t0 = render_scene(&ctx, &mut renderer, &mut composer, &target, &scene, &camera);
        assert!(
            composer.has_rain_attachments(),
            "rain attachment should allocate once enabled"
        );

        composer.set_config(base_cfg.with_rain(rain_t0.with_time(2.0)));
        let wet_t2 = render_scene(&ctx, &mut renderer, &mut composer, &target, &scene, &camera);

        let floor_dry = avg_luma_rect(&dry_img, w, 60, 75, 145, 112);
        let floor_wet = avg_luma_rect(&wet_t0, w, 60, 75, 145, 112);
        assert!(
            floor_wet < floor_dry * 0.95,
            "wet upward-facing floor should darken from porous wetness: dry={floor_dry:.4} wet={floor_wet:.4}"
        );

        let ripple_motion = mean_abs_diff_rect(&wet_t0, &wet_t2, w, 60, 75, 145, 112);
        assert!(
            ripple_motion > 0.002,
            "world-space ripples must animate between t=0 and t=2: diff={ripple_motion:.5}"
        );

        // 3. Depth occlusion: foreground wall (dist ~1.8m < near layer 3.2m) must occlude rain streaks,
        //    while open sky on the right receives bright rain streaks.
        let streaks_only = RainConfig::new()
            .with_intensity(1.6)
            .with_wetness(0.0)
            .with_streak_opacity(1.2)
            .with_time(0.75);
        composer.set_config(base_cfg.with_rain(streaks_only));
        let streaks_img =
            render_scene(&ctx, &mut renderer, &mut composer, &target, &scene, &camera);

        let wall_diff = mean_abs_diff_rect(&dry_img, &streaks_img, w, 10, 20, 45, 60);
        let sky_diff = mean_abs_diff_rect(&dry_img, &streaks_img, w, 100, 4, 155, 36);
        assert!(
            wall_diff < 0.002,
            "foreground occluder at 1.8m must block distant rain streaks: wall_diff={wall_diff:.5}"
        );
        assert!(
            sky_diff > 0.004,
            "open sky should receive visible parallax rain streaks: sky_diff={sky_diff:.5}"
        );

        // 4. Disabling rain frees its attachment cleanly.
        composer.set_config(base_cfg.with_rain(RainConfig::disabled()));
        let _ = render_scene(&ctx, &mut renderer, &mut composer, &target, &scene, &camera);
        assert!(
            !composer.has_rain_attachments(),
            "disabling rain must release its HDR attachment"
        );
    }

    #[test]
    fn gpu_timings_1440p_records_rain_pass() {
        let Ok(ctx) =
            GpuContext::headless_with(crate::GpuContextOptions::new().with_gpu_timings(true))
        else {
            return;
        };
        if !crate::supports_gpu_timings(&ctx.device) {
            return;
        }
        let (w, h) = (2560, 1440);
        let mut viewport = crate::EmbeddedViewport::new(&ctx.device);
        viewport.renderer_mut().set_gpu_timings(&ctx.queue, true);
        let mut scene = Scene::new()
            .with_background(0x0b111c)
            .with_ambient_light(AmbientLight::new(0x28364e, 0.4))
            .with_directional_light(DirectionalLight::new(Vec3::new(0.4, 0.85, 0.35), 1.2));
        scene.add(Mesh::new(
            PlaneGeometry::new(24.0, 24.0),
            StandardMaterial::dielectric_hex(0x556070, 0.65),
        ));
        let cam = Camera::perspective(
            Vec3::new(0.0, 2.2, 6.0),
            Vec3::new(0.0, 0.6, -2.0),
            Vec3::Y,
            0.78,
            w as f32 / h as f32,
            0.1,
            80.0,
        );
        let mut samples = Vec::new();
        for i in 0..16_u32 {
            viewport.set_post_processing(Some(
                PostProcessConfig::new()
                    .without_ssao()
                    .without_bloom()
                    .without_fxaa()
                    .with_rain(RainConfig::new().with_time(i as f32 * 0.05)),
            ));
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            viewport.encode_frame(
                &ctx.device,
                &ctx.queue,
                &mut encoder,
                &scene,
                &cam,
                w,
                h,
                wgpu::TextureFormat::Rgba8UnormSrgb,
            );
            ctx.queue.submit([encoder.finish()]);
            ctx.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("device poll");
            if i >= 2
                && let Some(t) = viewport.renderer().gpu_timings()
                && let Some(&(_, ms)) = t.passes().iter().find(|&&(name, _)| name == "rain")
            {
                samples.push(ms);
            }
        }
        assert!(
            !samples.is_empty(),
            "rain pass should appear in GPU pass timings"
        );
        samples.sort_by(f64::total_cmp);
        let median = samples[samples.len() / 2];
        let min = samples[0];
        eprintln!(
            "rain 2560x1440 GPU pass: median={median:.4} ms, min={min:.4} ms (n={})",
            samples.len()
        );
        assert!(median >= 0.0 && median.is_finite());
    }
}
