//! GPU tests that custom draws given [`EmbeddedViewport::taa_jittered_camera`] land where the
//! TAA resolve puts the scene while TAA upscales: a mesh drawn as a custom draw converges to
//! the same image as the mesh drawn as part of the scene, also on a frame that resizes, and with
//! the plain camera it does not.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::Quat;
use relic_core::{BoxGeometry, Camera, Mesh, Scene, StandardMaterial};
use relic_render::{
    EmbeddedViewport, GpuContext, PostProcessConfig, Renderer, TaaConfig, ViewportPool,
};

mod taa_support;

use taa_support::*;

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// Thin bright bars on black: their edges show any sub-pixel offset.
fn bars() -> Scene {
    let mut scene = Scene::new().with_background(0x000000);
    let white = StandardMaterial::emissive_hex(0xffffff, 0.6);
    for i in 0..5 {
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.035, 1.6, 0.05), white)
                .with_position(relic_core::glam::Vec3::new(-1.0 + i as f32 * 0.5, 0.0, 0.0))
                .with_rotation(Quat::from_rotation_z(0.2)),
        );
    }
    scene
}

fn upscaled() -> PostProcessConfig {
    bare().with_taa(TaaConfig::new().with_upscaling(true))
}

/// What a view draws: its scene, and optionally the bars as a custom draw through a second
/// renderer, with the jittered or the plain camera.
enum Content {
    Scene,
    Custom { jittered: bool },
}

struct View<'a> {
    gpu: &'a GpuContext,
    viewport: EmbeddedViewport,
    custom: Renderer,
    bars: Scene,
    empty: Scene,
}

impl<'a> View<'a> {
    fn new(gpu: &'a GpuContext) -> Self {
        let mut viewport = EmbeddedViewport::with_formats_and_post(
            &gpu.device,
            relic_render::TargetFormats {
                samples: 1,
                ..relic_render::TargetFormats::default()
            },
            Some(upscaled()),
        );
        viewport.set_render_scale(0.5);
        let mut custom = Renderer::new(&gpu.device, viewport.active_scene_formats());
        custom.set_hdr_output(true);
        Self {
            gpu,
            viewport,
            custom,
            bars: bars(),
            empty: Scene::new().with_background(0x000000),
        }
    }

    /// Draws one frame of `content` at `size` and reads the viewport's target back.
    fn frame(&mut self, content: &Content, camera: &Camera, size: (u32, u32)) -> Frame {
        let (device, queue) = (&self.gpu.device, &self.gpu.queue);
        let draw_camera = match content {
            Content::Custom { jittered: true } => {
                self.viewport.taa_jittered_camera(device, camera, size)
            }
            _ => *camera,
        };
        let scene = match content {
            Content::Scene => &self.bars,
            Content::Custom { .. } => {
                self.custom.prepare(device, queue, &self.bars, &draw_camera);
                &self.empty
            }
        };
        let custom = &self.custom;
        let draws_custom = matches!(content, Content::Custom { .. });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        self.viewport.encode_frame_with_custom_draws(
            device,
            queue,
            &mut encoder,
            scene,
            camera,
            size,
            FORMAT,
            |_, pass| {
                if draws_custom {
                    custom.draw(pass);
                }
            },
        );
        queue.submit([encoder.finish()]);
        let target = self.viewport.target().expect("target");
        let rgba = target.read_rgba(device, queue).expect("readback");
        Frame::from_rgba(size.0, &rgba)
    }

    /// Draws `content` until TAA settles.
    fn converge(&mut self, content: &Content, camera: &Camera, size: (u32, u32)) -> Frame {
        let mut frame = self.frame(content, camera, size);
        let mut frames = 1;
        while self.viewport.taa_settling() {
            frame = self.frame(content, camera, size);
            frames += 1;
            assert!(frames < 100, "never settled");
        }
        frame
    }
}

#[test]
fn custom_draws_with_the_jittered_camera_land_where_the_scene_does_while_upscaling() {
    let Some(gpu) = gpu() else { return };
    let cam = camera();
    let reference = View::new(&gpu).converge(&Content::Scene, &cam, (W, H));
    let jittered = View::new(&gpu).converge(&Content::Custom { jittered: true }, &cam, (W, H));
    let plain = View::new(&gpu).converge(&Content::Custom { jittered: false }, &cam, (W, H));
    let (good, off) = (jittered.max_error(&reference), plain.max_error(&reference));
    eprintln!("custom draw vs scene: jittered camera {good:.4}, plain camera {off:.4}");
    assert!(good < 0.01, "with the jittered camera: {good}");
    assert!(off > 0.1, "the plain camera lands elsewhere: {off}");
}

/// The jitter of a frame that resizes is the new size's: the accessor sizes the composer first.
#[test]
fn the_jittered_camera_is_right_on_a_frame_that_resizes() {
    let Some(gpu) = gpu() else { return };
    let cam = camera();
    let small = (W / 2, H / 2);
    let mut scene_view = View::new(&gpu);
    let mut custom_view = View::new(&gpu);
    scene_view.converge(&Content::Scene, &cam, small);
    custom_view.converge(&Content::Custom { jittered: true }, &cam, small);
    for frame in 0..3 {
        let reference = scene_view.frame(&Content::Scene, &cam, (W, H));
        let custom = custom_view.frame(&Content::Custom { jittered: true }, &cam, (W, H));
        let error = custom.max_error(&reference);
        eprintln!("frame {frame} after the resize: {error:.4}");
        assert!(error < 0.01, "frame {frame} after the resize: {error}");
    }
}

#[test]
fn a_pool_slot_hands_out_its_scenes_jittered_camera() {
    let Some(gpu) = gpu() else { return };
    let cam = camera();
    let mut pool = ViewportPool::new();
    pool.set_render_scale(0.5);
    pool.set_default_post_processing(Some(upscaled()));
    let first = pool.slot_taa_jittered_camera(1, &gpu.device, &cam, (W, H));
    let again = pool.slot_taa_jittered_camera(1, &gpu.device, &cam, (W, H));
    assert_ne!(first.jitter, cam.jitter, "TAA jitters the slot's camera");
    assert_eq!(
        first.jitter, again.jitter,
        "asking twice in a frame is fine"
    );
    assert!(pool.slot_upscales(1));

    pool.set_slot_post_processing(2, None);
    let plain = pool.slot_taa_jittered_camera(2, &gpu.device, &cam, (W, H));
    assert_eq!(plain.jitter, cam.jitter, "no jitter without TAA");
}
