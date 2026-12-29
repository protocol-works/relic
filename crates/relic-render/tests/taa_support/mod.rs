//! Shared harness of the temporal anti-aliasing GPU tests: a renderer and composer drawing into
//! an offscreen target, frames read back as linear RGB, and the scenes the tests share.

#![allow(
    dead_code,
    reason = "shared TAA test harness helpers are each used by a subset of integration test binaries"
)]

use std::ops::Range;

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DirectionalLight, Mesh, PerspectiveCamera, Scene,
    StandardMaterial, Texture2D,
};
use relic_render::{
    EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig, Renderer, TaaConfig,
    TargetFormats, ToneMapping,
};

pub(crate) const W: u32 = 192;
pub(crate) const H: u32 = 128;
/// Supersampling factor of the reference image, per axis.
pub(crate) const SS: u32 = 8;

pub(crate) fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

/// No AA, no tone curve: displayed values are the linear HDR values, so averages compare.
pub(crate) fn bare() -> PostProcessConfig {
    PostProcessConfig::new()
        .without_ssao()
        .without_bloom()
        .without_fxaa()
        .with_tone_mapping(ToneMapping::None)
}

pub(crate) fn taa() -> PostProcessConfig {
    bare().with_taa(TaaConfig::new())
}

/// A frame in linear `[0, 1]` RGB.
pub(crate) struct Frame {
    pub(crate) width: u32,
    pub(crate) rgb: Vec<[f32; 3]>,
}

pub(crate) fn srgb_to_linear(c: u8) -> f32 {
    let c = f32::from(c) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

impl Frame {
    pub(crate) fn from_rgba(width: u32, rgba: &[u8]) -> Self {
        let rgb = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| [p[0], p[1], p[2]].map(srgb_to_linear))
            .collect();
        Self { width, rgb }
    }

    pub(crate) fn luma(&self, x: u32, y: u32) -> f32 {
        let [r, g, b] = self.rgb[(y * self.width + x) as usize];
        0.2126 * r + 0.7152 * g + 0.0722 * b
    }

    /// Box-filters `factor × factor` blocks: the supersampled reference.
    pub(crate) fn downsample(&self, factor: u32) -> Self {
        let width = self.width / factor;
        let height = self.rgb.len() as u32 / self.width / factor;
        let mut rgb = vec![[0.0; 3]; (width * height) as usize];
        for y in 0..height {
            for x in 0..width {
                let mut sum = [0.0; 3];
                for sy in 0..factor {
                    for sx in 0..factor {
                        let p =
                            self.rgb[((y * factor + sy) * self.width + x * factor + sx) as usize];
                        for c in 0..3 {
                            sum[c] += p[c];
                        }
                    }
                }
                rgb[(y * width + x) as usize] = sum.map(|s| s / (factor * factor) as f32);
            }
        }
        Self { width, rgb }
    }

    /// Magnifies by `factor` on each axis with a clamp-to-edge bilinear filter, as a GPU
    /// sampler stretching the image over a larger rectangle does.
    pub(crate) fn bilinear_up(&self, factor: u32) -> Self {
        let (w, h) = (self.width, self.rgb.len() as u32 / self.width);
        let width = w * factor;
        let height = h * factor;
        let at = |x: i64, y: i64| {
            let x = x.clamp(0, i64::from(w) - 1) as u32;
            let y = y.clamp(0, i64::from(h) - 1) as u32;
            self.rgb[(y * w + x) as usize]
        };
        let mut rgb = Vec::with_capacity((width * height) as usize);
        for y in 0..height {
            for x in 0..width {
                let u = (x as f32 + 0.5) / factor as f32 - 0.5;
                let v = (y as f32 + 0.5) / factor as f32 - 0.5;
                let (x0, y0) = (u.floor(), v.floor());
                let (fx, fy) = (u - x0, v - y0);
                let (x0, y0) = (x0 as i64, y0 as i64);
                let mut p = [0.0; 3];
                for (dx, dy, wgt) in [
                    (0, 0, (1.0 - fx) * (1.0 - fy)),
                    (1, 0, fx * (1.0 - fy)),
                    (0, 1, (1.0 - fx) * fy),
                    (1, 1, fx * fy),
                ] {
                    let c = at(x0 + dx, y0 + dy);
                    for k in 0..3 {
                        p[k] += c[k] * wgt;
                    }
                }
                rgb.push(p);
            }
        }
        Self { width, rgb }
    }

    /// Mean absolute luma difference to `other`.
    pub(crate) fn error(&self, other: &Frame) -> f32 {
        let n = self.rgb.len() as u32;
        (0..n)
            .map(|i| {
                (self.luma(i % self.width, i / self.width)
                    - other.luma(i % self.width, i / self.width))
                .abs()
            })
            .sum::<f32>()
            / n as f32
    }

    /// Sum of luma over the frame.
    pub(crate) fn energy(&self) -> f32 {
        let n = self.rgb.len() as u32;
        (0..n)
            .map(|i| self.luma(i % self.width, i / self.width))
            .sum()
    }

    /// Largest absolute luma difference to `other`.
    pub(crate) fn max_error(&self, other: &Frame) -> f32 {
        let n = self.rgb.len() as u32;
        (0..n)
            .map(|i| {
                (self.luma(i % self.width, i / self.width)
                    - other.luma(i % self.width, i / self.width))
                .abs()
            })
            .fold(0.0, f32::max)
    }
}

pub(crate) struct Rig<'a> {
    pub(crate) gpu: &'a GpuContext,
    pub(crate) renderer: Renderer,
    pub(crate) composer: EffectComposer,
    pub(crate) output: OffscreenTarget,
}

impl<'a> Rig<'a> {
    pub(crate) fn new(gpu: &'a GpuContext, width: u32, height: u32, samples: u32) -> Self {
        let output = OffscreenTarget::new(
            &gpu.device,
            width,
            height,
            TargetFormats {
                samples: 1,
                ..TargetFormats::default()
            },
        );
        Self {
            gpu,
            renderer: Renderer::new(&gpu.device, TargetFormats::default()),
            composer: EffectComposer::with_config(&gpu.device, width, height, samples, bare()),
            output,
        }
    }

    pub(crate) fn render(
        &mut self,
        scene: &Scene,
        camera: &Camera,
        config: PostProcessConfig,
    ) -> Frame {
        self.composer.set_config(config);
        self.renderer.render_with_composer(
            &mut self.composer,
            &self.gpu.device,
            &self.gpu.queue,
            scene,
            camera,
            &self.output,
        );
        let rgba = self
            .output
            .read_rgba(&self.gpu.device, &self.gpu.queue)
            .expect("readback");
        Frame::from_rgba(self.output.width(), &rgba)
    }

    /// Renders until TAA stops asking for frames, returning the image and the frame count.
    pub(crate) fn converge(
        &mut self,
        scene: &Scene,
        camera: &Camera,
        config: PostProcessConfig,
    ) -> (Frame, u32) {
        let mut frames = 1;
        let mut frame = self.render(scene, camera, config);
        while self.composer.taa_settling() {
            assert!(frames < 200, "TAA never converged");
            frame = self.render(scene, camera, config);
            frames += 1;
        }
        (frame, frames)
    }
}

pub(crate) fn camera() -> Camera {
    PerspectiveCamera::new(0.7, W as f32 / H as f32, 0.1, 30.0)
        .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO)
        .into_camera()
}

/// Thin, slightly rotated emissive wires and a tilted slab on black: sub-pixel features and
/// long stair-stepped edges. Their glow stays below display white, so the mean of displayed
/// samples (the supersampled reference) is also the mean of the HDR values TAA accumulates.
pub(crate) fn wires() -> Scene {
    let mut scene = Scene::new().with_background(0x000000);
    let white = StandardMaterial::emissive_hex(0xffffff, 0.3);
    for i in 0..7 {
        let x = -1.6 + i as f32 * 0.5;
        // Wire widths fall from about one pixel to a third of one.
        let width = 0.025 - i as f32 * 0.0025;
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(width, 2.4, 0.02), white)
                .with_xyz(x, 0.0, 0.0)
                .with_rotation(Quat::from_rotation_z(0.06 + i as f32 * 0.05)),
        );
    }
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(1.2, 0.6, 0.05), white)
            .with_xyz(0.9, -0.9, 0.0)
            .with_rotation(Quat::from_rotation_z(0.21)),
    );
    scene
}

/// A lit wall of light and dark tiles, on which a trail shows.
pub(crate) fn wall() -> Scene {
    let mut scene = Scene::new()
        .with_background(0x101826)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.8))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.2, 0.4, 1.0), 1.5));
    let tiles = scene.add_texture(Texture2D::checkerboard(64, 16, 0x203242, 0x9ab0c0));
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(8.0, 6.0, 0.1),
            StandardMaterial::from_hex(0xffffff)
                .with_roughness(0.9)
                .with_albedo_map(tiles),
        )
        .with_xyz(0.0, 0.0, -0.8),
    );
    scene
}

/// How much the pixels in `columns` and `rows` change from one frame to the next while `edit` moves
/// `scene`, and how far they are from the same frames drawn without any history, as means.
pub(crate) fn unrest(
    gpu: &GpuContext,
    mut scene: Scene,
    cam: &Camera,
    (columns, rows): (Range<u32>, Range<u32>),
    edit: impl Fn(&mut Scene, u32),
) -> (f32, f32) {
    let mut rig = Box::new(Rig::new(gpu, W, H, 1));
    let mut plain = Box::new(Rig::new(gpu, W, H, 1));
    rig.converge(&scene, cam, taa());
    let apart = |a: &Frame, b: &Frame| {
        let all = columns
            .clone()
            .flat_map(|x| rows.clone().map(move |y| (x, y)));
        let sum: f32 = all.map(|(x, y)| (a.luma(x, y) - b.luma(x, y)).abs()).sum();
        sum / (columns.len() * rows.len()) as f32
    };
    let (mut jumps, mut off) = (0.0, 0.0);
    let mut last: Option<Frame> = None;
    for step in 1..=24 {
        edit(&mut scene, step);
        let jittered = rig.composer.taa_jittered_camera(cam);
        let shown = rig.render(&scene, cam, taa());
        // What the edit itself starts anew has settled by then.
        if step > 8 {
            off += apart(&shown, &plain.render(&scene, &jittered, bare())) / 16.0;
            jumps += last.map_or(0.0, |last| apart(&shown, &last)) / 16.0;
        }
        last = Some(shown);
    }
    (jumps, off)
}
