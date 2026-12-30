//! Opt-in cinematic post-processing stage ([`CinematicPostConfig`], [`CinematicStage`]):
//!
//! * **Chromatic Aberration** — radial 3-tap RGB channel offset growing toward screen corners,
//! * **CRT Scanlines & Phosphor Grid** — configurable horizontal scanline modulation, aperture-grille
//!   RGB phosphor triad tinting, and subtle CRT glass barrel curvature,
//! * **Camera Motion Blur** — directional velocity-driven blur reusing [`super::taa_velocity`]'s
//!   `Rg16Float` velocity buffer when TAA is active, or reconstructing per-pixel camera motion via
//!   `prev_view_proj * inv_view_proj` + scene depth when TAA is disabled.
//!
//! Compiled only when the `postfx-cinematic` Cargo feature is enabled (default OFF, zero bytes in
//! default / slim WASM builds). Requires only [`wgpu::Features::empty()`] and
//! [`wgpu::Limits::downlevel_defaults()`].

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use relic_core::Camera;

use super::FXAA_INTERMEDIATE_FORMAT;
use super::stage::{
    Attachment, buffer_entry, depth_entry, fullscreen_pipeline, fullscreen_shader, sampler_bind,
    sampler_entry, uniform_buffer, view_entry,
};
use super::taa::is_camera_cut;
use crate::context::uniform_entry;
use crate::texture::sampled_texture_entry;
use crate::timing::{PassTimer, pass_writes};

/// Maximum number of directional motion-blur taps per pixel.
pub const MAX_MOTION_BLUR_SAMPLES: u32 = 16;

/// Minimum number of directional motion-blur taps per pixel when motion blur is active.
pub const MIN_MOTION_BLUR_SAMPLES: u32 = 4;

/// Opt-in cinematic display-space post-processing settings for [`super::EffectComposer`]
/// (`--features postfx-cinematic`).
///
/// Every effect defaults to `0.0` (disabled, zero GPU targets allocated). Enable one or more
/// effects via the `with_*` builders or presets ([`Self::crt_cyber`], [`Self::high_speed_blur`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CinematicPostConfig {
    /// Radial RGB chromatic aberration offset in UV units at the screen edge (`0.0..=0.05`,
    /// default `0.0`).
    pub chromatic_aberration: f32,
    /// Horizontal CRT scanline modulation depth in `0.0..=1.0` (default `0.0`).
    pub scanline_intensity: f32,
    /// Scanline frequency multiplier relative to viewport pixel rows (`0.1..=4.0`, default `1.0`).
    pub scanline_density: f32,
    /// Subtle RGB aperture-grille phosphor triad modulation in `0.0..=1.0` (default `0.0`).
    pub phosphor_grid: f32,
    /// Subtle CRT barrel glass curvature in `0.0..=0.5` (default `0.0`).
    pub crt_curvature: f32,
    /// Camera / velocity motion blur shutter strength in `0.0..=2.0` (default `0.0`).
    pub motion_blur: f32,
    /// Number of directional taps along the velocity vector (`4..=16`, default `8`).
    pub motion_blur_samples: u32,
    /// Maximum motion-blur streak radius in pixels (`1.0..=64.0`, default `32.0`).
    pub motion_blur_max_px: f32,
}

impl Default for CinematicPostConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

impl CinematicPostConfig {
    /// Returns a [`CinematicPostConfig`] with all cinematic effects disabled (`0.0`).
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            chromatic_aberration: 0.0,
            scanline_intensity: 0.0,
            scanline_density: 1.0,
            phosphor_grid: 0.0,
            crt_curvature: 0.0,
            motion_blur: 0.0,
            motion_blur_samples: 8,
            motion_blur_max_px: 32.0,
        }
    }

    /// Alias for [`Self::disabled`] for builder chaining (`CinematicPostConfig::new().with_*`).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self::disabled()
    }

    /// Preset: cyber-occult CRT display look (subtle chromatic aberration, crisp scanlines, light
    /// phosphor triad, gentle glass curvature).
    #[inline]
    #[must_use]
    pub const fn crt_cyber() -> Self {
        Self {
            chromatic_aberration: 0.0035,
            scanline_intensity: 0.28,
            scanline_density: 1.0,
            phosphor_grid: 0.16,
            crt_curvature: 0.06,
            motion_blur: 0.0,
            motion_blur_samples: 8,
            motion_blur_max_px: 32.0,
        }
    }

    /// Preset: high-speed directional camera motion blur with subtle edge chromatic aberration.
    #[inline]
    #[must_use]
    pub const fn high_speed_blur() -> Self {
        Self {
            chromatic_aberration: 0.002,
            scanline_intensity: 0.0,
            scanline_density: 1.0,
            phosphor_grid: 0.0,
            crt_curvature: 0.0,
            motion_blur: 0.65,
            motion_blur_samples: 10,
            motion_blur_max_px: 28.0,
        }
    }

    /// Sets radial 3-tap RGB chromatic aberration strength in UV units (`0.0..=0.05`).
    #[inline]
    #[must_use]
    pub const fn with_chromatic_aberration(mut self, amount: f32) -> Self {
        self.chromatic_aberration = amount;
        self
    }

    /// Sets CRT horizontal scanline intensity (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_scanline_intensity(mut self, intensity: f32) -> Self {
        self.scanline_intensity = intensity;
        self
    }

    /// Sets CRT scanline frequency multiplier (`0.1..=4.0`).
    #[inline]
    #[must_use]
    pub const fn with_scanline_density(mut self, density: f32) -> Self {
        self.scanline_density = density;
        self
    }

    /// Sets CRT RGB phosphor triad grid strength (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_phosphor_grid(mut self, strength: f32) -> Self {
        self.phosphor_grid = strength;
        self
    }

    /// Sets CRT barrel curvature (`0.0..=0.5`).
    #[inline]
    #[must_use]
    pub const fn with_crt_curvature(mut self, curvature: f32) -> Self {
        self.crt_curvature = curvature;
        self
    }

    /// Sets camera / velocity motion blur shutter strength (`0.0..=2.0`).
    #[inline]
    #[must_use]
    pub const fn with_motion_blur(mut self, strength: f32) -> Self {
        self.motion_blur = strength;
        self
    }

    /// Sets the number of directional motion-blur taps (`4..=16`).
    #[inline]
    #[must_use]
    pub const fn with_motion_blur_samples(mut self, samples: u32) -> Self {
        self.motion_blur_samples = samples;
        self
    }

    /// Sets the maximum motion-blur radius in pixels (`1.0..=64.0`).
    #[inline]
    #[must_use]
    pub const fn with_motion_blur_max_px(mut self, max_px: f32) -> Self {
        self.motion_blur_max_px = max_px;
        self
    }

    /// Returns `true` when at least one cinematic effect is non-zero.
    #[inline]
    #[must_use]
    pub fn active(&self) -> bool {
        self.chromatic_aberration > 0.0
            || self.scanline_intensity > 0.0
            || self.phosphor_grid > 0.0
            || self.crt_curvature > 0.0
            || self.motion_blur > 0.0
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct CinematicUniforms {
    /// `prev_view_proj * inv_view_proj` for camera-reprojected motion vectors.
    reproject: [[f32; 4]; 4],
    /// `[width, height, 1.0 / width, 1.0 / height]`.
    viewport: [f32; 4],
    /// `[chromatic_aberration, scanline_intensity, scanline_density, phosphor_grid]`.
    crt_ca: [f32; 4],
    /// `[crt_curvature, motion_blur, motion_blur_samples, motion_blur_max_px]`.
    blur_params: [f32; 4],
    /// `[has_reproj, has_velocity_tex, 0.0, 0.0]`.
    flags: [f32; 4],
}

const CINEMATIC_DEPTH_1X_DECL: &str = r#"
@group(0) @binding(3) var cin_depth: texture_depth_2d;
fn cin_load_depth(uv: vec2<f32>) -> f32 {
    let dims = vec2<f32>(textureDimensions(cin_depth));
    let coord = clamp(vec2<i32>(uv * dims), vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));
    return textureLoad(cin_depth, coord, 0);
}
"#;

const CINEMATIC_DEPTH_MSAA_DECL: &str = r#"
@group(0) @binding(3) var cin_depth: texture_depth_multisampled_2d;
fn cin_load_depth(uv: vec2<f32>) -> f32 {
    let dims = vec2<f32>(textureDimensions(cin_depth));
    let coord = clamp(vec2<i32>(uv * dims), vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));
    return textureLoad(cin_depth, coord, 0);
}
"#;

const CINEMATIC_BODY_WGSL: &str = r#"
struct CinematicUniforms {
    reproject: mat4x4<f32>,
    viewport: vec4<f32>,
    crt_ca: vec4<f32>,
    blur_params: vec4<f32>,
    flags: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: CinematicUniforms;
@group(0) @binding(1) var color_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(4) var velocity_tex: texture_2d<f32>;

fn sample_aberrated(base_uv: vec2<f32>, ca: f32) -> vec3<f32> {
    if ca <= 0.00001 {
        return textureSampleLevel(color_tex, linear_sampler, base_uv, 0.0).rgb;
    }
    let from_center = base_uv - vec2<f32>(0.5, 0.5);
    let offset = from_center * (ca * length(from_center) * 2.0);
    let uv_r = clamp(base_uv + offset, vec2<f32>(0.0), vec2<f32>(1.0));
    let uv_b = clamp(base_uv - offset, vec2<f32>(0.0), vec2<f32>(1.0));
    let r = textureSampleLevel(color_tex, linear_sampler, uv_r, 0.0).r;
    let g = textureSampleLevel(color_tex, linear_sampler, base_uv, 0.0).g;
    let b = textureSampleLevel(color_tex, linear_sampler, uv_b, 0.0).b;
    return vec3<f32>(r, g, b);
}

@fragment
fn fs_cinematic(in: FsOut) -> @location(0) vec4<f32> {
    let ca = u.crt_ca.x;
    let scan_int = u.crt_ca.y;
    let scan_dens = u.crt_ca.z;
    let phosphor = u.crt_ca.w;
    let curvature = u.blur_params.x;
    let blur_strength = u.blur_params.y;
    let blur_samples = i32(u.blur_params.z);
    let max_px = u.blur_params.w;

    var uv = in.uv;
    if curvature > 0.00001 {
        let centered = uv * 2.0 - vec2<f32>(1.0, 1.0);
        let r2 = dot(centered, centered);
        uv = centered * (1.0 + curvature * r2) * 0.5 + vec2<f32>(0.5, 0.5);
        if (uv.x < 0.0) || (uv.x > 1.0) || (uv.y < 0.0) || (uv.y > 1.0) {
            return vec4<f32>(0.0, 0.0, 0.0, 1.0);
        }
    }

    var rgb = vec3<f32>(0.0);
    if (blur_strength > 0.0001) && (blur_samples >= 4) {
        var vel_uv = vec2<f32>(0.0, 0.0);
        var has_vel = false;
        if u.flags.y > 0.5 {
            let v = textureSampleLevel(velocity_tex, linear_sampler, uv, 0.0).rg;
            if dot(v, v) > 1e-10 {
                vel_uv = v;
                has_vel = true;
            }
        }
        if (!has_vel) && (u.flags.x > 0.5) {
            let depth = cin_load_depth(uv);
            let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
            let prev_clip = u.reproject * ndc;
            if prev_clip.w > 1e-4 {
                let prev_ndc = prev_clip.xy / prev_clip.w;
                let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
                vel_uv = uv - prev_uv;
            }
        }

        let scaled_uv = vel_uv * blur_strength;
        let speed_px = length(scaled_uv * u.viewport.xy);
        if speed_px > 0.25 {
            let clamped_uv = scaled_uv * (min(speed_px, max_px) / speed_px);
            let inv_denom = 1.0 / f32(max(blur_samples - 1, 1));
            var accum = vec3<f32>(0.0);
            for (var i = 0; i < 16; i = i + 1) {
                if i >= blur_samples {
                    break;
                }
                let t = (f32(i) * inv_denom) - 0.5;
                let tap_uv = clamp(uv + clamped_uv * t, vec2<f32>(0.0), vec2<f32>(1.0));
                accum = accum + sample_aberrated(tap_uv, ca);
            }
            rgb = accum / f32(blur_samples);
        } else {
            rgb = sample_aberrated(uv, ca);
        }
    } else {
        rgb = sample_aberrated(uv, ca);
    }

    if scan_int > 0.0001 {
        let y_px = uv.y * u.viewport.y;
        let wave = 0.5 + 0.5 * sin(y_px * 3.14159265 * scan_dens);
        rgb = rgb * mix(1.0, 0.35 + 0.65 * wave, scan_int);
    }

    if phosphor > 0.0001 {
        let triad = i32(floor(uv.x * u.viewport.x)) % 3;
        var mask = vec3<f32>(0.86, 0.86, 0.86);
        if triad == 0 {
            mask.x = 1.14;
        } else if triad == 1 {
            mask.y = 1.14;
        } else {
            mask.z = 1.14;
        }
        rgb = rgb * mix(vec3<f32>(1.0), mask, phosphor);
    }

    return vec4<f32>(rgb, 1.0);
}
"#;

#[derive(Clone, Debug, PartialEq, Eq)]
struct CinematicBindKey {
    src: wgpu::TextureView,
    depth: wgpu::TextureView,
    velocity: wgpu::TextureView,
    depth_msaa: bool,
}

/// Per-frame inputs for [`CinematicStage::encode`].
pub(super) struct CinematicEncodeArgs<'a> {
    pub(super) camera: &'a Camera,
    pub(super) cfg: &'a CinematicPostConfig,
    pub(super) src_view: &'a wgpu::TextureView,
    pub(super) depth_view: &'a wgpu::TextureView,
    pub(super) depth_msaa: bool,
    pub(super) velocity_view: Option<&'a wgpu::TextureView>,
    pub(super) sampler: &'a wgpu::Sampler,
    pub(super) dst_view: &'a wgpu::TextureView,
    pub(super) dst_format: wgpu::TextureFormat,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) timer: Option<&'a PassTimer>,
}

/// Lazy cinematic post-processing stage owned by [`super::EffectComposer`].
#[derive(Debug)]
pub(super) struct CinematicStage {
    bgl_1x: wgpu::BindGroupLayout,
    bgl_msaa: wgpu::BindGroupLayout,
    shader_1x: wgpu::ShaderModule,
    shader_msaa: wgpu::ShaderModule,
    pipelines: HashMap<(wgpu::TextureFormat, bool), wgpu::RenderPipeline>,
    uniform_buf: wgpu::Buffer,
    _dummy_vel_tex: wgpu::Texture,
    dummy_vel_view: wgpu::TextureView,
    /// Optional LDR intermediate when both FXAA/SMAA and cinematic are active simultaneously.
    aa_intermediate: Option<Attachment>,
    cached_bg: Option<(CinematicBindKey, wgpu::BindGroup)>,
    prev_camera: Option<(Camera, Mat4)>,
}

impl CinematicStage {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let make_bgl = |msaa: bool| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(if msaa {
                    "relic-cinematic-bgl-msaa"
                } else {
                    "relic-cinematic-bgl-1x"
                }),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                    sampled_texture_entry(1),
                    sampler_entry(2),
                    depth_entry(3, msaa),
                    sampled_texture_entry(4),
                ],
            })
        };
        let bgl_1x = make_bgl(false);
        let bgl_msaa = make_bgl(true);

        let src_1x = format!("{CINEMATIC_DEPTH_1X_DECL}\n{CINEMATIC_BODY_WGSL}");
        let src_msaa = format!("{CINEMATIC_DEPTH_MSAA_DECL}\n{CINEMATIC_BODY_WGSL}");
        let shader_1x = fullscreen_shader(device, "relic-cinematic-1x", None, &src_1x);
        let shader_msaa = fullscreen_shader(device, "relic-cinematic-msaa", None, &src_msaa);
        let uniform_buf = uniform_buffer::<CinematicUniforms>(device, "relic-cinematic-ub");

        let dummy_vel_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-cinematic-dummy-vel"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let dummy_vel_view = dummy_vel_tex.create_view(&wgpu::TextureViewDescriptor::default());

        Self {
            bgl_1x,
            bgl_msaa,
            shader_1x,
            shader_msaa,
            pipelines: HashMap::new(),
            uniform_buf,
            _dummy_vel_tex: dummy_vel_tex,
            dummy_vel_view,
            aa_intermediate: None,
            cached_bg: None,
            prev_camera: None,
        }
    }

    pub(super) fn release(&mut self) {
        self.aa_intermediate = None;
        self.cached_bg = None;
        self.prev_camera = None;
    }

    pub(super) fn has_attachments(&self) -> bool {
        self.aa_intermediate.is_some()
    }

    pub(super) fn bytes(&self) -> u64 {
        self.aa_intermediate.as_ref().map_or(0, Attachment::bytes)
    }

    /// Ensures the AA-to-cinematic intermediate attachment exists when both AA (FXAA/SMAA) and
    /// cinematic post-FX run in the same frame, or releases it otherwise.
    pub(super) fn prepare_aa_intermediate(
        &mut self,
        device: &wgpu::Device,
        needed: bool,
        width: u32,
        height: u32,
    ) {
        if !needed {
            self.aa_intermediate = None;
            return;
        }
        let matches = self
            .aa_intermediate
            .as_ref()
            .is_some_and(|a| a.width == width.max(1) && a.height == height.max(1));
        if !matches {
            self.aa_intermediate = Some(Attachment::new(
                device,
                "relic-cinematic-aa-ldr",
                width,
                height,
                FXAA_INTERMEDIATE_FORMAT,
            ));
        }
    }

    pub(super) fn aa_intermediate_view(&self) -> Option<&wgpu::TextureView> {
        self.aa_intermediate.as_ref().map(|a| &a.view)
    }

    /// Whether the cinematic render pipeline is already compiled for `(dst_format, depth_msaa)`.
    pub(super) fn has_pipeline_for(
        &self,
        dst_format: wgpu::TextureFormat,
        depth_msaa: bool,
    ) -> bool {
        self.pipelines.contains_key(&(dst_format, depth_msaa))
    }

    /// Pre-compiles the cinematic render pipeline for `(dst_format, depth_msaa)`.
    pub(super) fn warm_pipeline(
        &mut self,
        device: &wgpu::Device,
        dst_format: wgpu::TextureFormat,
        depth_msaa: bool,
    ) {
        let key = (dst_format, depth_msaa);
        if !self.pipelines.contains_key(&key) {
            let (bgl, shader) = if depth_msaa {
                (&self.bgl_msaa, &self.shader_msaa)
            } else {
                (&self.bgl_1x, &self.shader_1x)
            };
            let pipe = fullscreen_pipeline(
                device,
                "relic-cinematic-pipeline",
                bgl,
                shader,
                "fs_cinematic",
                dst_format,
            );
            self.pipelines.insert(key, pipe);
        }
    }

    pub(super) fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
        args: &CinematicEncodeArgs<'_>,
    ) {
        let key = (args.dst_format, args.depth_msaa);
        if !self.pipelines.contains_key(&key) {
            let (bgl, shader) = if args.depth_msaa {
                (&self.bgl_msaa, &self.shader_msaa)
            } else {
                (&self.bgl_1x, &self.shader_1x)
            };
            let pipe = fullscreen_pipeline(
                device,
                "relic-cinematic-pipeline",
                bgl,
                shader,
                "fs_cinematic",
                args.dst_format,
            );
            self.pipelines.insert(key, pipe);
        }

        let curr_vp = args.camera.view_proj();
        let (reproject, has_reproj) = match self.prev_camera {
            Some((prev_cam, prev_vp)) if !is_camera_cut(&prev_cam, args.camera) => {
                let inv = curr_vp.inverse();
                if inv.is_finite() {
                    (prev_vp * inv, 1.0_f32)
                } else {
                    (Mat4::IDENTITY, 0.0_f32)
                }
            }
            _ => (Mat4::IDENTITY, 0.0_f32),
        };
        self.prev_camera = Some((*args.camera, curr_vp));

        let (w, h) = (args.width.max(1) as f32, args.height.max(1) as f32);
        let cfg = args.cfg;
        let samples = cfg
            .motion_blur_samples
            .clamp(MIN_MOTION_BLUR_SAMPLES, MAX_MOTION_BLUR_SAMPLES) as f32;
        let uniforms = CinematicUniforms {
            reproject: reproject.to_cols_array_2d(),
            viewport: [w, h, 1.0 / w, 1.0 / h],
            crt_ca: [
                cfg.chromatic_aberration.clamp(0.0, 0.05),
                cfg.scanline_intensity.clamp(0.0, 1.0),
                cfg.scanline_density.clamp(0.1, 4.0),
                cfg.phosphor_grid.clamp(0.0, 1.0),
            ],
            blur_params: [
                cfg.crt_curvature.clamp(0.0, 0.5),
                cfg.motion_blur.clamp(0.0, 2.0),
                samples,
                cfg.motion_blur_max_px.clamp(1.0, 64.0),
            ],
            flags: [
                has_reproj,
                if args.velocity_view.is_some() {
                    1.0
                } else {
                    0.0
                },
                0.0,
                0.0,
            ],
        };
        crate::upload::write_buffer_maybe_belt(
            queue,
            encoder,
            belt,
            &self.uniform_buf,
            0,
            bytemuck::bytes_of(&uniforms),
        );

        let vel = args.velocity_view.unwrap_or(&self.dummy_vel_view);
        let cache_hit = self.cached_bg.as_ref().is_some_and(|(k, _)| {
            k.depth_msaa == args.depth_msaa
                && k.src == *args.src_view
                && k.depth == *args.depth_view
                && k.velocity == *vel
        });
        if !cache_hit {
            let bgl = if args.depth_msaa {
                &self.bgl_msaa
            } else {
                &self.bgl_1x
            };
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-cinematic-bg"),
                layout: bgl,
                entries: &[
                    buffer_entry(0, &self.uniform_buf),
                    view_entry(1, args.src_view),
                    sampler_bind(2, args.sampler),
                    view_entry(3, args.depth_view),
                    view_entry(4, vel),
                ],
            });
            self.cached_bg = Some((
                CinematicBindKey {
                    src: args.src_view.clone(),
                    depth: args.depth_view.clone(),
                    velocity: vel.clone(),
                    depth_msaa: args.depth_msaa,
                },
                bg,
            ));
        }

        let (Some(pipeline), Some((_, bg))) = (self.pipelines.get(&key), &self.cached_bg) else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-cinematic-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: args.dst_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: pass_writes(args.timer, "cinematic"),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use relic_core::PerspectiveCamera;

    use super::*;
    use crate::{EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig, TargetFormats};

    #[test]
    fn cinematic_uniform_layout_and_config_builders() {
        assert_eq!(std::mem::size_of::<CinematicUniforms>(), 128);
        assert_eq!(std::mem::size_of::<CinematicUniforms>() % 16, 0);

        let off = CinematicPostConfig::default();
        assert!(!off.active());

        let crt = CinematicPostConfig::crt_cyber();
        assert!(crt.active());
        assert!(crt.chromatic_aberration > 0.0);
        assert!(crt.scanline_intensity > 0.0);
        assert!(crt.phosphor_grid > 0.0);
        assert!(crt.crt_curvature > 0.0);

        let blur = CinematicPostConfig::high_speed_blur();
        assert!(blur.active());
        assert!(blur.motion_blur > 0.0);
    }

    #[test]
    fn cinematic_stage_applies_chromatic_aberration_crt_scanlines_and_motion_blur() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (64_u32, 64_u32);
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let dst = OffscreenTarget::new(&gpu.device, w, h, formats);
        let cam_a = PerspectiveCamera::new(0.8, 1.0, 0.1, 50.0)
            .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);
        let cam_b = PerspectiveCamera::new(0.8, 1.0, 0.1, 50.0)
            .look_at(Vec3::new(0.6, 0.0, 5.0), Vec3::ZERO);

        // 1) Baseline without cinematic post-FX: uniform gray clear.
        let base_cfg = PostProcessConfig::default()
            .without_ssao()
            .without_bloom()
            .without_fxaa();
        let mut composer = EffectComposer::new(&gpu.device, w, h, 1);
        composer.set_config(base_cfg);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let _pass = composer.begin_hdr(
                &mut enc,
                wgpu::Color {
                    r: 0.4,
                    g: 0.4,
                    b: 0.4,
                    a: 1.0,
                },
            );
        }
        composer.encode_post(&gpu.device, &gpu.queue, &mut enc, &cam_a, &dst);
        gpu.queue.submit([enc.finish()]);
        let baseline = dst.read_rgba(&gpu.device, &gpu.queue).expect("readback");

        // 2) Enable CRT scanlines + curvature + chromatic aberration + motion blur.
        let cin_cfg = base_cfg.with_cinematic(
            CinematicPostConfig::crt_cyber()
                .with_scanline_intensity(0.8)
                .with_crt_curvature(0.25)
                .with_motion_blur(0.8),
        );
        composer.set_config(cin_cfg);

        // Render two frames with camera movement so prev_camera is populated and motion blur runs.
        for cam in [&cam_a, &cam_b] {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let _pass = composer.begin_hdr(
                    &mut enc,
                    wgpu::Color {
                        r: 0.4,
                        g: 0.4,
                        b: 0.4,
                        a: 1.0,
                    },
                );
            }
            composer.encode_post(&gpu.device, &gpu.queue, &mut enc, cam, &dst);
            gpu.queue.submit([enc.finish()]);
        }
        let stylized = dst.read_rgba(&gpu.device, &gpu.queue).expect("readback");

        // CRT curvature produces black corner bezel pixels where baseline was grey.
        assert!(
            baseline[0] > 80 && stylized[0] == 0 && stylized[1] == 0 && stylized[2] == 0,
            "CRT curvature must produce black corner bezel (baseline={:?}, stylized={:?})",
            &baseline[0..4],
            &stylized[0..4]
        );

        // Center area should show scanline / phosphor modulation vs flat baseline.
        let center_diff: u32 = (20..44)
            .map(|y| {
                let idx = ((y * w + 32) * 4) as usize;
                u32::from(baseline[idx].abs_diff(stylized[idx]))
            })
            .sum();
        assert!(
            center_diff > 50,
            "CRT scanlines + phosphor must visibly modulate output (center_diff={center_diff})"
        );

        // 3) FXAA + Cinematic allocates aa_intermediate, and disabling cinematic releases it.
        let fxaa_cin_cfg = PostProcessConfig::default()
            .without_ssao()
            .without_bloom()
            .with_cinematic(CinematicPostConfig::high_speed_blur());
        composer.set_config(fxaa_cin_cfg);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let _pass = composer.begin_hdr(&mut enc, wgpu::Color::BLACK);
        }
        composer.encode_post(&gpu.device, &gpu.queue, &mut enc, &cam_a, &dst);
        gpu.queue.submit([enc.finish()]);
        assert!(composer.has_cinematic_attachments());

        composer.set_config(base_cfg);
        assert!(!composer.has_cinematic_attachments());
    }
}
