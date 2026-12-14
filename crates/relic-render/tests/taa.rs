//! GPU tests for temporal anti-aliasing ([`TaaConfig`]): free while off, closer to a
//! supersampled reference than no anti-aliasing or SMAA once converged, keeping sub-pixel detail
//! and highlight energy at rest, no trails behind motion, and resting once the jitter sequence
//! has been accumulated, until something changes.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::{Mat4, Quat, Vec3};
use relic_core::{
    BoxGeometry, Camera, InstancedMesh, Mesh, NodeId, PerspectiveCamera, Scene, StandardMaterial,
};
use relic_render::{
    EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig, RenderStats, Renderer,
    SmaaConfig, TaaConfig, TargetFormats, ToneMapping, ViewportPool,
};

const W: u32 = 192;
const H: u32 = 128;
/// Supersampling factor of the reference image, per axis.
const SS: u32 = 8;

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

/// No AA, no tone curve: displayed values are the linear HDR values, so averages compare.
fn bare() -> PostProcessConfig {
    PostProcessConfig::new()
        .without_ssao()
        .without_bloom()
        .without_fxaa()
        .with_tone_mapping(ToneMapping::None)
}

fn taa() -> PostProcessConfig {
    bare().with_taa(TaaConfig::new())
}

/// A frame in linear `[0, 1]` RGB.
struct Frame {
    width: u32,
    rgb: Vec<[f32; 3]>,
}

fn srgb_to_linear(c: u8) -> f32 {
    let c = f32::from(c) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

impl Frame {
    fn from_rgba(width: u32, rgba: &[u8]) -> Self {
        let rgb = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| [p[0], p[1], p[2]].map(srgb_to_linear))
            .collect();
        Self { width, rgb }
    }

    fn luma(&self, x: u32, y: u32) -> f32 {
        let [r, g, b] = self.rgb[(y * self.width + x) as usize];
        0.2126 * r + 0.7152 * g + 0.0722 * b
    }

    /// Box-filters `factor × factor` blocks: the supersampled reference.
    fn downsample(&self, factor: u32) -> Self {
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

    /// Mean absolute luma difference to `other`.
    fn error(&self, other: &Frame) -> f32 {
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
    fn energy(&self) -> f32 {
        let n = self.rgb.len() as u32;
        (0..n)
            .map(|i| self.luma(i % self.width, i / self.width))
            .sum()
    }

    /// Largest absolute luma difference to `other`.
    fn max_error(&self, other: &Frame) -> f32 {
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

struct Rig<'a> {
    gpu: &'a GpuContext,
    renderer: Renderer,
    composer: EffectComposer,
    output: OffscreenTarget,
}

impl<'a> Rig<'a> {
    fn new(gpu: &'a GpuContext, width: u32, height: u32, samples: u32) -> Self {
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

    fn render(&mut self, scene: &Scene, camera: &Camera, config: PostProcessConfig) -> Frame {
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
    fn converge(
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

fn camera() -> Camera {
    PerspectiveCamera::new(0.7, W as f32 / H as f32, 0.1, 30.0)
        .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO)
        .into_camera()
}

/// Thin, slightly rotated emissive wires and a tilted slab on black: sub-pixel features and
/// long stair-stepped edges. Their glow stays below display white, so the mean of displayed
/// samples (the supersampled reference) is also the mean of the HDR values TAA accumulates.
fn wires() -> Scene {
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

#[test]
fn taa_off_allocates_nothing_and_leaves_frames_unchanged() {
    let Some(gpu) = gpu() else { return };
    let scene = wires();
    let cam = camera();
    let config = PostProcessConfig::new();

    let mut fresh = Rig::new(&gpu, W, H, 4);
    let expected = fresh.render(&scene, &cam, config);
    let expected_stats: RenderStats = fresh.renderer.stats();
    assert!(!fresh.composer.has_taa_attachments());
    assert!(
        !fresh.composer.has_lazy_stage_pipelines(),
        "TAA off compiles nothing"
    );
    assert_eq!(
        fresh.composer.taa_jittered_camera(&cam),
        cam,
        "no jitter while off"
    );
    assert!(!fresh.composer.taa_settling());

    // A composer that ran TAA and turned it off again returns to the same frame and footprint.
    let mut toggled = Rig::new(&gpu, W, H, 4);
    for _ in 0..3 {
        toggled.render(&scene, &cam, config.with_taa(TaaConfig::new()));
    }
    assert!(toggled.composer.has_taa_attachments());
    let after = toggled.render(&scene, &cam, config);
    assert!(!toggled.composer.has_taa_attachments());
    assert_eq!(
        toggled.composer.estimated_post_attachment_bytes(),
        fresh.composer.estimated_post_attachment_bytes()
    );
    assert_eq!(toggled.renderer.stats(), expected_stats);
    assert_eq!(
        after.max_error(&expected),
        0.0,
        "TAA off must not change a pixel"
    );
}

#[test]
fn converged_taa_is_closer_to_a_supersampled_reference_than_no_aa_and_smaa() {
    let Some(gpu) = gpu() else { return };
    let scene = wires();
    let cam = camera();
    let reference = Rig::new(&gpu, W * SS, H * SS, 1)
        .render(&scene, &cam, bare())
        .downsample(SS);

    let mut rig = Rig::new(&gpu, W, H, 1);
    let aliased = rig.render(&scene, &cam, bare());
    let smaa = rig.render(&scene, &cam, bare().with_smaa(SmaaConfig::new()));
    let (converged, frames) = rig.converge(&scene, &cam, taa());
    assert_eq!(
        frames,
        TaaConfig::new().samples,
        "one pass through the sequence"
    );

    let (e_none, e_smaa, e_taa) = (
        aliased.error(&reference),
        smaa.error(&reference),
        converged.error(&reference),
    );
    eprintln!(
        "mean error vs {SS}x{SS} supersampled: none {e_none:.5}, smaa {e_smaa:.5}, taa {e_taa:.5}"
    );
    assert!(e_taa < 0.6 * e_none, "TAA {e_taa} vs no AA {e_none}");
    assert!(e_taa <= e_smaa, "TAA {e_taa} vs SMAA {e_smaa}");
}

#[test]
fn taa_converges_then_rests_through_redraws_until_the_content_changes() {
    let Some(gpu) = gpu() else { return };
    let mut scene = wires();
    let cam = camera();
    let config = taa().with_taa(TaaConfig::new().with_samples(8));
    let mut rig = Rig::new(&gpu, W, H, 4);
    for frame in 1..8 {
        rig.render(&scene, &cam, config);
        assert!(rig.composer.taa_settling(), "frame {frame}: accumulating");
    }
    let converged = rig.render(&scene, &cam, config);
    assert!(!rig.composer.taa_settling(), "settled after one pass of 8");

    // An unrelated redraw blends one more sample into the history and stays at rest.
    let redraw = rig.render(&scene, &cam, config);
    assert!(
        !rig.composer.taa_settling(),
        "a redraw with nothing changed stays converged"
    );
    let shift = redraw.max_error(&converged);
    // One new sample at weight 1/8 moves a pixel by at most an eighth of the scene's contrast.
    assert!(shift < 0.12, "redraw shifted a pixel by {shift}");

    // A content change reopens accumulation, keeping the history, for one more pass.
    scene.directional_light.intensity *= 2.0;
    rig.render(&scene, &cam, config);
    assert!(
        rig.composer.taa_settling(),
        "a light edit reopens accumulation"
    );
    let (_, frames) = rig.converge(&scene, &cam, config);
    assert_eq!(frames, 8, "one more pass through the sequence");
    scene.directional_light.intensity /= 2.0;

    // Same inputs, same pixels: a second composer replays the identical sequence.
    let (twin, _) = Rig::new(&gpu, W, H, 4).converge(&scene, &cam, config);
    assert_eq!(twin.max_error(&converged), 0.0, "deterministic");

    // A camera cut drops the history and starts over.
    let cut = cam.look_at(Vec3::new(3.0, 0.0, -3.0), Vec3::ZERO);
    rig.render(&scene, &cut, config);
    assert!(rig.composer.taa_settling());
}

/// Luma of pixels at least `margin` pixels away from anything bright in `reference`.
fn background_luma(frame: &Frame, reference: &Frame, margin: i32) -> f32 {
    let (w, h) = (
        reference.width as i32,
        reference.rgb.len() as i32 / reference.width as i32,
    );
    let mut worst: f32 = 0.0;
    for y in 0..h {
        for x in 0..w {
            let near_bright = (-margin..=margin).any(|dy| {
                (-margin..=margin).any(|dx| {
                    let (sx, sy) = ((x + dx).clamp(0, w - 1), (y + dy).clamp(0, h - 1));
                    reference.luma(sx as u32, sy as u32) > 0.02
                })
            });
            if !near_bright {
                worst = worst.max(frame.luma(x as u32, y as u32));
            }
        }
    }
    worst
}

/// A comb of bright bars two pixels wide with two-pixel gaps, under one movable group: detail
/// inside the object that only its own motion, not the camera's, reprojects correctly.
fn comb() -> (Scene, NodeId) {
    let mut scene = Scene::new().with_background(0x000000);
    let group = scene.add_group("comb", Default::default());
    for i in 0..8 {
        scene.add_mesh_to(
            group,
            Mesh::new(
                BoxGeometry::new(0.045, 0.8, 0.1),
                StandardMaterial::emissive_hex(0xffffff, 0.3),
            )
            .with_xyz(-0.315 + i as f32 * 0.09, 0.0, 0.0),
        );
    }
    (scene, group)
}

#[test]
fn a_panning_camera_leaves_no_ghost_trail() {
    let Some(gpu) = gpu() else { return };
    let (scene, _) = comb();
    let mut rig = Rig::new(&gpu, W, H, 1);
    let mut last = None;
    let mut cam = camera();
    for i in 0..24 {
        let x = -1.5 + i as f32 * 0.12;
        cam = camera().look_at(Vec3::new(x, 0.0, 4.0), Vec3::new(x, 0.0, 0.0));
        last = Some(rig.render(&scene, &cam, taa()));
        assert!(
            rig.composer.taa_settling(),
            "moving camera keeps accumulating"
        );
    }
    let Some(last) = last else { return };
    let reference = Rig::new(&gpu, W, H, 1).render(&scene, &cam, bare());
    let trail = background_luma(&last, &reference, 3);
    assert!(trail < 0.06, "ghost trail luma {trail}");
}

#[test]
fn a_moving_object_keeps_accumulation_open_leaves_no_trail_and_then_rests() {
    let Some(gpu) = gpu() else { return };
    let (mut scene, node) = comb();
    let cam = camera();
    let config = taa().with_taa(TaaConfig::new().with_samples(8));
    let mut rig = Rig::new(&gpu, W, H, 4);
    let mut last = None;
    for i in 0..30 {
        if let Some(transform) = scene.transform_mut(node) {
            transform.position = Vec3::new(-1.2 + i as f32 * 0.07, 0.0, 0.0);
            transform.rotation = Quat::from_rotation_z(i as f32 * 0.01);
        }
        last = Some(rig.render(&scene, &cam, config));
        assert!(
            rig.composer.taa_settling(),
            "frame {i}: motion keeps accumulating"
        );
    }
    let Some(last) = last else { return };
    let reference = Rig::new(&gpu, W, H, 4).render(&scene, &cam, bare());
    let trail = background_luma(&last, &reference, 3);
    assert!(trail < 0.06, "ghost trail luma {trail}");
    // The comb's own motion reprojects its bars onto themselves: reprojecting by the camera
    // alone smears them into the gaps (about 0.015 here).
    let error = last.error(&reference);
    assert!(error < 0.009, "moving comb error {error}");

    for _ in 0..8 {
        rig.render(&scene, &cam, config);
    }
    assert!(
        !rig.composer.taa_settling(),
        "rests once the object stopped"
    );
}

#[test]
fn a_viewport_slot_settles_before_a_single_frame_capture() {
    let Some(gpu) = gpu() else { return };
    let scene = wires();
    let cam = camera();
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut pool = ViewportPool::new();

    // Without TAA there is nothing to settle.
    pool.set_default_post_processing(Some(bare()));
    let frames = pool.settle_slot_taa(1, &gpu.device, &gpu.queue, &scene, &cam, (W, H), format);
    assert_eq!(frames, 0);
    assert!(!pool.slot_taa_settling(1));

    pool.set_slot_post_processing(1, Some(taa().with_taa(TaaConfig::new().with_samples(8))));
    let frames = pool.settle_slot_taa(1, &gpu.device, &gpu.queue, &scene, &cam, (W, H), format);
    assert_eq!(frames, 8, "one pass through the sequence");
    assert!(
        !pool.slot_taa_settling(1),
        "converged, so the host may rest"
    );
    let frames = pool.settle_slot_taa(1, &gpu.device, &gpu.queue, &scene, &cam, (W, H), format);
    assert_eq!(frames, 0, "an already converged slot draws nothing more");

    // A reset drops the history: the next capture accumulates a full pass again.
    pool.reset_slot_taa_history(1);
    assert!(pool.slot_taa_settling(1));
    let frames = pool.settle_slot_taa(1, &gpu.device, &gpu.queue, &scene, &cam, (W, H), format);
    assert_eq!(frames, 8, "a reset starts a fresh pass");
}

/// A wire about two thirds of a pixel wide and glints about a pixel across, both brighter than
/// display white, on black. Exposure brings them back into display range without clipping, so
/// the displayed mean is proportional to the HDR mean TAA accumulates.
fn glints() -> (Scene, PostProcessConfig) {
    let mut scene = Scene::new().with_background(0x000000);
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(0.015, 2.4, 0.02),
            StandardMaterial::emissive_hex(0xffffff, 2.0),
        )
        .with_xyz(-0.7, 0.0, 0.0)
        .with_rotation(Quat::from_rotation_z(0.11)),
    );
    for i in 0..5 {
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(0.02, 0.02, 0.02),
                StandardMaterial::emissive_hex(0xffffff, 8.0),
            )
            .with_xyz(0.2 + i as f32 * 0.3, -0.6 + i as f32 * 0.31, 0.0),
        );
    }
    (scene, bare().with_exposure(0.1))
}

#[test]
fn still_taa_keeps_sub_pixel_wires_and_hdr_highlights() {
    let Some(gpu) = gpu() else { return };
    let (scene, config) = glints();
    let cam = camera();
    let reference = Rig::new(&gpu, W * SS, H * SS, 1)
        .render(&scene, &cam, config)
        .downsample(SS);
    let mut rig = Rig::new(&gpu, W, H, 1);
    let aliased = rig.render(&scene, &cam, config);
    let (converged, _) = rig.converge(&scene, &cam, config.with_taa(TaaConfig::new()));
    let kept = converged.energy() / reference.energy();
    let (e_none, e_taa) = (aliased.error(&reference), converged.error(&reference));
    eprintln!("glints: energy kept {kept:.3}, error none {e_none:.5}, taa {e_taa:.5}");
    // The still clip keeps about 0.93 of the energy at a fifth of the aliased error. Clipping as
    // tightly as under motion, with firefly weights, keeps under half the energy of detail that
    // lands in a different pixel every jittered frame, at over 0.8 of the aliased error.
    assert!(kept > 0.8, "TAA kept {kept} of the highlights' energy");
    assert!(e_taa < 0.4 * e_none, "TAA {e_taa} vs no AA {e_none}");
}

#[test]
fn moving_instances_under_a_still_camera_keep_accumulating_without_a_trail() {
    let Some(gpu) = gpu() else { return };
    let mut scene = Scene::new().with_background(0x000000);
    let bars = scene.add_instanced_mesh(InstancedMesh::new(
        BoxGeometry::new(0.045, 0.8, 0.1),
        StandardMaterial::emissive_hex(0xffffff, 0.3),
        8,
    ));
    let place = |scene: &mut Scene, x: f32| {
        if let Some(mesh) = scene.instanced_mesh_mut(bars) {
            for i in 0..8 {
                let at = Vec3::new(x - 0.315 + i as f32 * 0.09, 0.0, 0.0);
                mesh.set_matrix_at(i, Mat4::from_translation(at));
            }
        }
    };
    let cam = camera();
    let config = taa().with_taa(TaaConfig::new().with_samples(8));
    let mut rig = Rig::new(&gpu, W, H, 4);
    place(&mut scene, 0.0);
    rig.converge(&scene, &cam, config);
    let mut last = None;
    for i in 1..=20 {
        place(&mut scene, i as f32 * 0.05);
        last = Some(rig.render(&scene, &cam, config));
        assert!(
            rig.composer.taa_settling(),
            "frame {i}: an instance update keeps accumulating"
        );
    }
    let Some(last) = last else { return };
    let reference = Rig::new(&gpu, W, H, 4).render(&scene, &cam, bare());
    let trail = background_luma(&last, &reference, 3);
    let error = last.error(&reference);
    eprintln!("moving instances: trail {trail:.4}, error {error:.5}");
    assert!(trail < 0.06, "ghost trail luma {trail}");
    // Clipped as at rest, the history drags the bars (about 0.0145 here).
    assert!(error < 0.0135, "moving instances error {error}");
    let (_, frames) = rig.converge(&scene, &cam, config);
    assert!(frames <= 9, "rests once the instances stopped");
}
