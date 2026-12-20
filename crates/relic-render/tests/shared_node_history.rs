//! A mirror, the reflection in a water surface and its waves outlive the frame they were drawn
//! in, and the renderer finds them again by [`relic_core::NodeId`]. Scenes number their nodes from
//! the start, so after a cut from one scene to another they must not be those of the scene before.

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DirectionalLight, Mesh, Reflector, Scene, StandardMaterial,
    Water, WaterSurface,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

const SIZE: (u32, u32) = (160, 120);

struct Rig {
    ctx: GpuContext,
    target: OffscreenTarget,
}

impl Rig {
    fn new() -> Option<Self> {
        let ctx = GpuContext::headless()
            .inspect_err(|e| eprintln!("skipping GPU test: {e}"))
            .ok()?;
        let target = OffscreenTarget::new(&ctx.device, SIZE.0, SIZE.1, TargetFormats::default());
        Some(Self { ctx, target })
    }

    fn renderer(&self) -> Renderer {
        Renderer::new(&self.ctx.device, TargetFormats::default())
    }

    /// Draws `scene` as it is `frame` frames in, from a camera that stands still.
    fn draw(&self, renderer: &mut Renderer, scene: &mut Scene, frame: u32) -> Vec<u8> {
        let eye = Vec3::new(0.0, 2.2, 6.0);
        let to = Vec3::new(0.0, 0.4, 0.0);
        let camera = Camera::perspective(eye, to, Vec3::Y, 0.9, 4.0 / 3.0, 0.1, 80.0);
        scene.time = frame as f32 / 60.0;
        renderer.render(
            &self.ctx.device,
            &self.ctx.queue,
            scene,
            &camera,
            &self.target,
        );
        self.target
            .read_rgba(&self.ctx.device, &self.ctx.queue)
            .expect("readback target")
    }
}

fn differing(a: &[u8], b: &[u8]) -> usize {
    let pixels = a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0);
    pixels
        .filter(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) > 2))
        .count()
}

/// A box of the color `hex` over what `add` adds, which is the second node of every scene.
fn box_over(hex: u32, add: impl FnOnce(&mut Scene)) -> Scene {
    let mut scene = Scene::new()
        .with_ambient_light(AmbientLight::new(0xffffff, 0.8))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.4, 1.0, 0.5), 1.5));
    scene.add_mesh(
        Mesh::new(BoxGeometry::cube(1.4), StandardMaterial::from_hex(hex)).with_xyz(0.0, 1.4, 0.0),
    );
    add(&mut scene);
    scene
}

fn over_a_mirror(hex: u32) -> Scene {
    box_over(hex, |scene| {
        scene.add_reflector(Reflector::new(8.0, 8.0).with_redraw_interval(4));
    })
}

fn over_water(hex: u32) -> Scene {
    let surface = WaterSurface::lake()
        .with_planar_reflection(true)
        .with_redraw_interval(4);
    box_over(hex, |scene| {
        scene.add_water(Water::new(8.0, 8.0).with_surface(surface));
    })
}

/// Cuts from `first` to `second` and back, five frames each, and compares every frame after the
/// first cut with that of a renderer that starts at the cut. Returns how many reflections the
/// renderer reused after the first cut.
fn assert_cuts_start_over(label: &str, first: &mut Scene, second: &mut Scene) -> Option<u32> {
    let rig = Rig::new()?;
    let mut renderer = rig.renderer();
    let mut before = Vec::new();
    for frame in 0..5 {
        before = rig.draw(&mut renderer, first, frame);
    }
    let mut reused = 0;
    for (cut, scene) in [second, first].into_iter().enumerate() {
        let mut fresh = rig.renderer();
        let mut last = Vec::new();
        for frame in 0..5 {
            let time = 5 * (cut as u32 + 1) + frame;
            let want = rig.draw(&mut fresh, scene, time);
            assert!(
                differing(&before, &want) > 100,
                "{label}: the scenes must look different"
            );
            let got = rig.draw(&mut renderer, scene, time);
            let wrong = differing(&got, &want);
            assert_eq!(
                wrong, 0,
                "{label}, cut {cut}, frame {frame}: {wrong} pixels are wrong"
            );
            reused += renderer.stats().cached_reflections;
            last = want;
        }
        before = last;
    }
    Some(reused)
}

#[test]
fn a_mirror_drawn_at_intervals_never_shows_the_scene_before() {
    let (mut red, mut green) = (over_a_mirror(0xe84030), over_a_mirror(0x30e060));
    let reused = assert_cuts_start_over("mirror", &mut red, &mut green);
    // Drawn in the first and the fifth frame after either cut.
    assert!(
        reused.is_none_or(|n| n == 6),
        "{reused:?} of 10 were reused"
    );
}

#[test]
fn water_drawn_at_intervals_never_reflects_the_scene_before() {
    let (mut red, mut green) = (over_water(0xe84030), over_water(0x30e060));
    let reused = assert_cuts_start_over("water", &mut red, &mut green);
    assert!(
        reused.is_none_or(|n| n == 6),
        "{reused:?} of 10 were reused"
    );
}

/// An app may draw a copy of its scene every frame. That is no cut, so the mirror is still drawn
/// only every fourth frame.
#[test]
fn a_copy_of_the_scene_every_frame_keeps_its_reflection() {
    let Some(rig) = Rig::new() else { return };
    let mut renderer = rig.renderer();
    for scene in [over_a_mirror(0xe84030), over_water(0xe84030)] {
        let reused: Vec<_> = (0..5)
            .map(|frame| {
                rig.draw(&mut renderer, &mut scene.clone(), frame);
                renderer.stats().cached_reflections
            })
            .collect();
        assert_eq!(reused, [0, 1, 1, 1, 0]);
    }
}

/// Both scenes had one splash, so the numbers of their splashes do not tell them apart.
#[cfg(feature = "water-ripples")]
#[test]
fn the_waves_of_one_scene_do_not_reach_the_water_of_another() {
    let splashed = |at: [f32; 2], strength: f32| {
        let surface = WaterSurface::lake().with_ripples_sim(true);
        box_over(0xe84030, |scene| {
            scene.add_water(Water::new(8.0, 8.0).with_surface(surface));
            scene.push_water_ripple(relic_core::WaterRippleImpulse::new(at, 0.5, strength));
        })
    };
    let (mut waves, mut calm) = (splashed([0.0, 2.0], 1.2), splashed([3.6, -3.6], 0.01));
    assert_cuts_start_over("waves", &mut waves, &mut calm);
}
