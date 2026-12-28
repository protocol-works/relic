//! What is drawn for a texture whose pixels are released and which the renderer does not have.

use glam::Vec3;
use relic_core::{
    BoxGeometry, Camera, DirectionalLight, Mesh, PerspectiveCamera, Scene, StandardMaterial,
    Texture2D, TextureId,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

/// More frames than the renderer remembers that a texture was missing.
const LONG: usize = 260;

const SIZE: u32 = 32;

struct Stage {
    gpu: GpuContext,
    renderer: Renderer,
    target: OffscreenTarget,
    scene: Scene,
    camera: Camera,
    /// The texture of each box from left to right, with its pixels.
    maps: Vec<(TextureId, Texture2D)>,
}

impl Stage {
    /// Boxes side by side that fill the view, each with a green texture of its own that is missing.
    fn new(boxes: usize) -> Option<Self> {
        let gpu = GpuContext::headless().ok()?;
        let target = OffscreenTarget::new(&gpu.device, SIZE, SIZE, TargetFormats::single_sample());
        let renderer = Renderer::new(&gpu.device, target.formats());
        let mut scene = Scene::new().with_background(0x000000);
        let mut maps = Vec::new();
        let width = 2.0 / boxes as f32;
        for i in 0..boxes {
            let whole = Texture2D::checkerboard(8, 2, 0x00ff00, 0x00ff00);
            let mut released = whole.clone();
            released.release_pixels();
            let map = scene.add_texture(released);
            maps.push((map, whole));
            let material = StandardMaterial::dielectric_hex(0xffffff, 1.0)
                .with_emissive(-1.0)
                .with_albedo_map(map);
            let x = width * (i as f32 + 0.5) - 1.0;
            let cube = Mesh::new(BoxGeometry::new(width, 2.0, 2.0), material);
            scene.add_mesh(cube.with_position(Vec3::X * x));
        }
        let camera = PerspectiveCamera::new(0.4, 1.0, 0.1, 20.0)
            .look_at(Vec3::Z * 4.0, Vec3::ZERO)
            .into_camera();
        Some(Self {
            gpu,
            renderer,
            target,
            scene,
            camera,
            maps,
        })
    }

    fn draw(&mut self) {
        let (device, queue) = (&self.gpu.device, &self.gpu.queue);
        self.renderer
            .render(device, queue, &self.scene, &self.camera, &self.target);
    }

    /// Gives the texture of box `i` back with its pixels, as the same revision.
    fn give_back(&mut self, i: usize) {
        let (map, whole) = self.maps[i].clone();
        self.scene.replace_texture(map, whole);
    }

    /// How many pixels of the left and of the right half of the picture are green.
    fn green(&self) -> [usize; 2] {
        let (device, queue) = (&self.gpu.device, &self.gpu.queue);
        let rgba = self.target.read_rgba(device, queue).expect("readback");
        let mut halves = [0; 2];
        for (i, p) in rgba.as_chunks::<4>().0.iter().enumerate() {
            if p[1] > p[0].max(p[2]).saturating_add(40) {
                halves[usize::from(i as u32 % SIZE >= SIZE / 2)] += 1;
            }
        }
        halves
    }
}

/// Every pixel of one half of the picture.
const HALF: usize = (SIZE * SIZE / 2) as usize;

#[test]
fn a_missing_texture_is_counted_for_as_long_as_it_is_drawn_and_shown_once_it_is_back() {
    let Some(mut stage) = Stage::new(1) else {
        return;
    };
    for _ in 0..LONG {
        stage.draw();
        assert_eq!(stage.renderer.missing_textures(), 1);
    }
    assert_eq!(stage.renderer.stats().missing_textures, 1);
    assert_eq!(stage.green(), [0, 0], "a checkerboard of magenta and black");

    stage.give_back(0);
    stage.draw();
    assert_eq!(stage.renderer.missing_textures(), 0);
    assert_eq!(stage.green(), [HALF, HALF]);
}

/// Materials with nothing but missing textures share the bind group of the checkerboard.
#[test]
fn each_of_several_missing_textures_is_counted_and_shown_once_it_is_back() {
    for first in [0, 1] {
        let Some(mut stage) = Stage::new(2) else {
            return;
        };
        for _ in 0..LONG {
            stage.draw();
            assert_eq!(stage.renderer.missing_textures(), 2);
        }
        assert_eq!(stage.renderer.stats().missing_textures, 2);
        assert_eq!(stage.green(), [0, 0]);

        stage.give_back(first);
        stage.draw();
        assert_eq!(stage.renderer.missing_textures(), 1);
        let mut shown = [0, 0];
        shown[first] = HALF;
        assert_eq!(stage.green(), shown, "only box {first} is back");

        stage.give_back(1 - first);
        stage.draw();
        assert_eq!(stage.renderer.missing_textures(), 0);
        assert_eq!(stage.green(), [HALF, HALF]);
    }
}

/// A floor under a card that is cut out by `map`, in the sun, drawn a few times so that the shadow
/// maps are reused.
#[test]
fn a_cutout_texture_that_comes_back_also_changes_the_shadow() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (device, queue) = (&gpu.device, &gpu.queue);
    let whole = Texture2D::from_rgba8(8, 8, [0, 255, 0, 0].repeat(64));
    let mut released = whole.clone();
    released.release_pixels();
    let stage = |texture: &Texture2D| {
        let sun = DirectionalLight::new(Vec3::new(0.0, 1.0, 0.2), 2.0).with_cast_shadow(true);
        let mut scene = Scene::new().with_directional_light(sun);
        let map = scene.add_texture(texture.clone());
        let white = StandardMaterial::dielectric_hex(0xffffff, 1.0);
        let card = white.with_albedo_map(map).with_alpha_cutoff(0.5);
        scene.add_mesh(Mesh::new(BoxGeometry::new(6.0, 0.1, 6.0), white));
        let card = Mesh::new(BoxGeometry::new(1.5, 0.05, 1.5), card).with_cast_shadow(true);
        scene.add_mesh(card.with_position(Vec3::Y * 1.5));
        let target = OffscreenTarget::new(device, SIZE, SIZE, TargetFormats::single_sample());
        (scene, map, Renderer::new(device, target.formats()), target)
    };
    let camera = PerspectiveCamera::new(0.8, 1.0, 0.1, 20.0)
        .look_at(Vec3::new(0.0, 3.0, 5.0), Vec3::ZERO)
        .into_camera();
    let draw = |renderer: &mut Renderer, scene: &Scene, target: &OffscreenTarget| {
        for _ in 0..4 {
            renderer.render(device, queue, scene, &camera, target);
        }
        target.read_rgba(device, queue).expect("readback")
    };

    let (scene, _, mut renderer, target) = stage(&whole);
    let expected = draw(&mut renderer, &scene, &target);
    let (mut scene, map, mut renderer, target) = stage(&released);
    let missing = draw(&mut renderer, &scene, &target);
    assert_ne!(missing, expected, "a solid checkerboard and its shadow");
    scene.replace_texture(map, whole);
    let back = draw(&mut renderer, &scene, &target);
    let differ = back.iter().zip(&expected).filter(|(a, b)| a != b).count();
    assert_eq!(differ, 0, "the shadow of the checkerboard stays");
}
