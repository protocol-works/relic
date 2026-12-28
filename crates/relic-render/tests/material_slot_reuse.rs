//! A material that was out of view for longer than the renderer keeps its bind group comes back
//! with its own textures, not with those of the material that took its place meanwhile.

use glam::Vec3;
use relic_core::Texture2D;
use relic_core::{BoxGeometry, Camera, Mesh, PerspectiveCamera, Scene, StandardMaterial};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats, TextureBudget};

/// More frames than unused bind groups are kept for.
const LONG: usize = 260;

struct Stage {
    gpu: GpuContext,
    renderer: Renderer,
    target: OffscreenTarget,
    scene: Scene,
}

impl Stage {
    /// A red box to the left (`-X`), a green one to the right, and nothing ahead.
    fn new() -> Option<Self> {
        let gpu = GpuContext::headless().ok()?;
        let target = OffscreenTarget::new(&gpu.device, 32, 32, TargetFormats::single_sample());
        let renderer = Renderer::new(&gpu.device, target.formats());
        let mut scene = Scene::new().with_background(0x000000);
        for (x, colour) in [(-4.0, 0xff0000), (4.0, 0x00ff00)] {
            let map = scene.add_texture(Texture2D::checkerboard(8, 2, colour, colour));
            let material = StandardMaterial::dielectric_hex(0xffffff, 1.0)
                .with_emissive(-1.0)
                .with_albedo_map(map);
            let cube = Mesh::new(BoxGeometry::cube(2.0), material);
            scene.add_mesh(cube.with_position(Vec3::X * x));
        }
        Some(Self {
            gpu,
            renderer,
            target,
            scene,
        })
    }

    fn looking(towards: Vec3) -> Camera {
        PerspectiveCamera::new(0.6, 1.0, 0.1, 20.0)
            .look_at(Vec3::ZERO, towards)
            .into_camera()
    }

    /// Draws `frames` frames, and returns the red and green in the middle of the last one.
    fn look(&mut self, towards: Vec3, frames: usize) -> (u8, u8) {
        let (device, queue) = (&self.gpu.device, &self.gpu.queue);
        let camera = Self::looking(towards);
        for _ in 0..frames {
            self.renderer
                .render(device, queue, &self.scene, &camera, &self.target);
        }
        let rgba = self.target.read_rgba(device, queue).expect("readback");
        let middle = (16 * 32 + 16) * 4;
        (rgba[middle], rgba[middle + 1])
    }
}

#[track_caller]
fn assert_red((red, green): (u8, u8)) {
    assert!(
        red > green.saturating_add(40),
        "not the red box: {red}, {green}"
    );
}

#[track_caller]
fn assert_green((red, green): (u8, u8)) {
    assert!(
        green > red.saturating_add(40),
        "not the green box: {red}, {green}"
    );
}

#[test]
fn a_material_out_of_view_for_long_keeps_its_own_textures() {
    let Some(mut stage) = Stage::new() else {
        return;
    };
    assert_red(stage.look(Vec3::NEG_X, 2));
    stage.look(Vec3::NEG_Z, LONG);
    assert_green(stage.look(Vec3::X, 2));
    assert_red(stage.look(Vec3::NEG_X, 2));
    assert_green(stage.look(Vec3::X, 2));
}

#[test]
fn materials_keep_their_own_textures_when_the_texture_budget_changes() {
    let Some(mut stage) = Stage::new() else {
        return;
    };
    assert_red(stage.look(Vec3::NEG_X, 1));
    assert_green(stage.look(Vec3::X, 1));
    let budget = TextureBudget::new().with_max_texture_dim(4);
    stage.renderer.set_texture_budget(budget);
    assert_green(stage.look(Vec3::X, 1));
    assert_red(stage.look(Vec3::NEG_X, 1));
}
