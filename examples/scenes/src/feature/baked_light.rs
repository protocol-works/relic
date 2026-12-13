//! Feature scene `baked-light`: one room lit by its lights at runtime, or by a lightmap and an
//! irradiance volume that the CPU baker path-traces from the same lights. Optional fog and dust
//! take the light of the baked probes.

use std::f32::consts::{FRAC_PI_2, TAU};

use relic_core::glam::{Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, BakeSettings, BoxGeometry, Fog, Mesh, NodeId, PlaneGeometry, PointLight, Points,
    PointsMaterial, RectAreaLight, Scene, SphereGeometry, SpotLight, StandardMaterial, Transform,
    bake_irradiance_volume, bake_scene_lightmaps,
};

use super::{Control, ControlInput, Detail, FeatureInfo, FeatureScene, Readout};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x0b0d12;
/// Half the side of the square room; its walls are twice this wide and tall.
const ROOM_HALF: f32 = 5.0;
/// Corners of the box the irradiance volume fills, and its probes along each axis.
const VOLUME_MIN: Vec3 = Vec3::new(-4.5, 0.3, -4.5);
const VOLUME_MAX: Vec3 = Vec3::new(4.5, 4.0, 4.5);
const VOLUME_PROBES: [u32; 3] = [10, 5, 10];

/// The moving sphere circles `MOVER_CENTER` at `MOVER_ORBIT` units, `MOVER_RATE` rad/s.
const MOVER_RADIUS: f32 = 0.35;
const MOVER_CENTER: Vec3 = Vec3::new(0.6, MOVER_RADIUS, 1.2);
const MOVER_ORBIT: f32 = 2.6;
const MOVER_RATE: f32 = 0.5;

/// Colour of the fog and the distances over which it thickens.
const FOG_COLOR: [f32; 3] = [0.5, 0.56, 0.66];
const FOG_RANGE: (f32, f32) = (7.0, 22.0);
/// Centre of each cloud of dust: in the tall box's shadow and in the spot light's pool.
const DUST_CLOUDS: [Vec3; 2] = [Vec3::new(-0.7, 0.8, -2.7), Vec3::new(1.5, 0.9, 1.7)];
const DUST_RADIUS: f32 = 0.7;
const DUST_PER_CLOUD: i32 = 220;

const LIGHTING: [&str; 2] = ["Runtime", "Baked"];
/// Diffuse bounces behind each option of the bounce control.
const BOUNCES: [u32; 3] = [0, 1, 3];
const BOUNCE_LABELS: [&str; 3] = ["Direct only", "1 bounce", "3 bounces"];
/// The bounce option a new scene starts on.
const DEFAULT_BOUNCES: usize = 2;

/// Where the room's light comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lighting {
    /// The room's own lights, shaded every frame.
    Runtime,
    /// A baked lightmap and irradiance volume, with every light switched off.
    Baked,
}

/// A copy of the room lit by baked light alone.
#[derive(Clone, Debug)]
struct Bake {
    scene: Scene,
    mover: NodeId,
    dust: NodeId,
    /// Width and height of the lightmap atlas in texels.
    atlas: [u32; 2],
}

/// A room with a spot light, a point light and an area light. Switching to baked lighting
/// path-traces those lights into a lightmap, turns them off, and lights the moving sphere from
/// baked probes.
#[derive(Clone, Debug)]
pub struct BakedLight {
    runtime: Scene,
    runtime_mover: NodeId,
    runtime_dust: NodeId,
    /// One bake per entry of [`BOUNCES`], made the first time it is shown.
    bakes: [Option<Box<Bake>>; BOUNCES.len()],
    lighting: Lighting,
    bounces: usize,
    detail: Detail,
    moving: bool,
    phase: f32,
    /// Whether fog and dust are drawn.
    haze: bool,
    /// Whether the fog and dust of a baked room take the light of its probes.
    probe_haze: bool,
}

impl Default for BakedLight {
    fn default() -> Self {
        Self::new()
    }
}

fn matte(color: [f32; 3]) -> StandardMaterial {
    StandardMaterial::new(color, 0.0, 0.9)
}

/// The static room and its lights, without the moving sphere.
fn room() -> Scene {
    let mut scene = Scene::new()
        .with_background(BACKGROUND_HEX)
        .with_ambient_light(AmbientLight::new(0xbfd4ff, 0.12));
    scene.directional_light.intensity = 0.0;
    scene.add_spot_light(
        SpotLight::new(
            Vec3::new(-2.5, 5.5, 3.0),
            Vec3::new(0.45, -1.0, -0.55),
            0xffe2b8,
            9.0,
            18.0,
            0.6,
        )
        .with_cast_shadow(true),
    );
    scene.add_point_light(PointLight::new(
        Vec3::new(3.2, 1.6, -2.6),
        0x8fb4ff,
        1.2,
        9.0,
    ));
    scene.add_rect_area_light(RectAreaLight::look_at(
        Vec3::new(4.6, 2.6, 1.0),
        Vec3::new(0.0, 0.6, 0.0),
        0xfff1dd,
        1.6,
        1.6,
        2.2,
    ));

    let side = ROOM_HALF * 2.0;
    let wall = |name, rotation: Quat, position: Vec3, color| {
        Mesh::new(PlaneGeometry::new(side, side), matte(color))
            .with_name(name)
            .with_transform(Transform {
                rotation,
                ..Transform::from_translation(position)
            })
    };
    scene.add_mesh(wall(
        "Floor",
        Quat::IDENTITY,
        Vec3::ZERO,
        [0.78, 0.76, 0.72],
    ));
    scene.add_mesh(wall(
        "Back wall",
        Quat::from_rotation_x(FRAC_PI_2),
        Vec3::new(0.0, ROOM_HALF, -ROOM_HALF),
        [0.72, 0.74, 0.78],
    ));
    scene.add_mesh(wall(
        "Red wall",
        Quat::from_rotation_z(-FRAC_PI_2),
        Vec3::new(-ROOM_HALF, ROOM_HALF, 0.0),
        [0.8, 0.12, 0.1],
    ));
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(1.6, 2.4, 1.6), matte([0.85, 0.85, 0.82]))
            .with_name("Tall box")
            .with_xyz(-1.6, 1.2, -1.4)
            .with_rotation(Quat::from_rotation_y(0.5)),
    );
    scene.add_mesh(
        Mesh::new(BoxGeometry::cube(1.1), matte([0.25, 0.5, 0.8]))
            .with_name("Blue box")
            .with_xyz(1.5, 0.55, -0.4)
            .with_rotation(Quat::from_rotation_y(-0.35)),
    );
    scene.add_mesh(
        Mesh::new(SphereGeometry::new(0.8, 40), matte([0.9, 0.75, 0.3]))
            .with_name("Sphere")
            .with_xyz(-0.2, 0.8, 1.4),
    );
    scene
}

/// Adds the sphere that moves through the room. It is never baked, so it shows what an object
/// without a lightmap receives.
fn add_mover(scene: &mut Scene, position: Vec3) -> NodeId {
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(MOVER_RADIUS, 32),
            matte([0.9, 0.9, 0.9]),
        )
        .with_name("Mover")
        .with_position(position),
    )
}

/// Adds the two clouds of dust to `scene`, hidden until the haze is switched on.
fn add_dust(scene: &mut Scene) -> NodeId {
    let positions = DUST_CLOUDS
        .into_iter()
        .enumerate()
        .flat_map(|(cloud, center)| {
            let seed = cloud as i32 * 4;
            (0..DUST_PER_CLOUD).map(move |i| {
                let offset = Vec3::new(hash(i, seed), hash(i, seed + 1), hash(i, seed + 2));
                // Cubing the distance gathers the dust toward the middle of the cloud.
                center + (offset * 2.0 - 1.0) * DUST_RADIUS * hash(i, seed + 3).powi(3).max(0.15)
            })
        })
        .collect();
    let material = PointsMaterial::new([0.95, 0.93, 0.88], 0.07).with_opacity(0.85);
    let dust = scene.add_points(Points::new(positions, material).with_name("Dust"));
    scene.set_visible(dust, false);
    dust
}

/// Shows or hides the fog and the dust of `scene`. With `probe_light` both take the light of
/// the scene's irradiance volume, which only a baked room has.
fn set_haze(scene: &mut Scene, dust: NodeId, haze: bool, probe_light: bool) {
    scene.fog = haze.then(|| {
        Fog::from_linear(FOG_COLOR, FOG_RANGE.0, FOG_RANGE.1).with_probe_light(probe_light)
    });
    scene.set_visible(dust, haze);
    if let Some(points) = scene.points_mut(dust) {
        points.material.probe_light = probe_light;
    }
}

/// Texel density and paths per texel a host of `detail` can afford to wait for.
fn bake_quality(detail: Detail) -> (f32, u32) {
    // The baker runs on one thread in a browser, so the largest bake would stall the page.
    let detail = if cfg!(target_arch = "wasm32") && detail == Detail::High {
        Detail::Balanced
    } else {
        detail
    };
    match detail {
        Detail::Low => (6.0, 24),
        Detail::Balanced => (10.0, 64),
        Detail::High => (14.0, 128),
    }
}

impl BakedLight {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "baked-light",
        title: "Baked Light",
        summary: "One room, lit two ways. Runtime shades a spot, a point and an area light every \
                  frame. Baked path-traces the same lights once on the CPU into a lightmap, then \
                  switches them all off: shadows turn soft, corners darken and the red wall \
                  tints the floor. The moving sphere has no lightmap and is lit by baked probes, \
                  and so are the optional fog and dust.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(-0.9, 1.3, -1.0),
            yaw: 0.3,
            pitch: 0.27,
            distance: 10.0,
            fov_y: 0.7,
        },
    };

    /// Builds the room lit at runtime. Nothing is baked until baked lighting is chosen.
    pub fn new() -> Self {
        let mut runtime = room();
        let runtime_mover = add_mover(&mut runtime, mover_position(0.0));
        let runtime_dust = add_dust(&mut runtime);
        Self {
            runtime,
            runtime_mover,
            runtime_dust,
            bakes: [const { None }; BOUNCES.len()],
            lighting: Lighting::Runtime,
            bounces: DEFAULT_BOUNCES,
            detail: Detail::High,
            moving: true,
            phase: 0.0,
            haze: false,
            probe_haze: true,
        }
    }

    /// The bake being shown, if baked lighting is on.
    fn shown_bake(&self) -> Option<&Bake> {
        match self.lighting {
            Lighting::Runtime => None,
            Lighting::Baked => self.bakes[self.bounces].as_deref(),
        }
    }

    /// Bakes the room for the chosen bounce count unless that bake already exists. Runs the
    /// path tracer, so it is called from a control and never from [`FeatureScene::step`].
    fn ensure_baked(&mut self) {
        if self.lighting != Lighting::Baked || self.bakes[self.bounces].is_some() {
            return;
        }
        let (texels_per_unit, samples) = bake_quality(self.detail);
        let settings = BakeSettings::default()
            .with_texels_per_unit(texels_per_unit)
            .with_samples(samples)
            .with_bounces(BOUNCES[self.bounces]);
        let mut scene = room();
        let Some(texture) = bake_scene_lightmaps(&mut scene, &settings) else {
            // Nothing to bake into: stay on the runtime lights.
            self.lighting = Lighting::Runtime;
            return;
        };
        let atlas = scene
            .texture(texture)
            .map_or([0; 2], |atlas| [atlas.width(), atlas.height()]);
        let volume =
            bake_irradiance_volume(&scene, VOLUME_MIN, VOLUME_MAX, VOLUME_PROBES, &settings);
        // Everything the lights gave is in the bake now.
        scene.clear_extra_lights();
        scene.ambient_light.intensity = 0.0;
        scene.irradiance_volume = Some(volume);
        let mover = add_mover(&mut scene, mover_position(self.phase));
        let dust = add_dust(&mut scene);
        self.bakes[self.bounces] = Some(Box::new(Bake {
            scene,
            mover,
            dust,
            atlas,
        }));
    }

    /// Brings the fog and dust of every copy of the room in line with the haze controls.
    fn sync_haze(&mut self) {
        set_haze(&mut self.runtime, self.runtime_dust, self.haze, false);
        for bake in self.bakes.iter_mut().flatten() {
            set_haze(&mut bake.scene, bake.dust, self.haze, self.probe_haze);
        }
    }

    /// Moves the sphere to its place for the current phase, in every copy of the room.
    fn place_mover(&mut self) {
        let position = mover_position(self.phase);
        if let Some(transform) = self.runtime.transform_mut(self.runtime_mover) {
            transform.position = position;
        }
        for bake in self.bakes.iter_mut().flatten() {
            if let Some(transform) = bake.scene.transform_mut(bake.mover) {
                transform.position = position;
            }
        }
    }
}

/// How many lights `scene` shades each frame, not counting its ambient term.
fn light_count(scene: &Scene) -> usize {
    scene.point_lights().len() + scene.spot_lights().len() + scene.rect_area_lights().len()
}

/// Where the moving sphere is at `phase` radians around its circle.
fn mover_position(phase: f32) -> Vec3 {
    MOVER_CENTER + Vec3::new(phase.cos(), 0.0, phase.sin()) * MOVER_ORBIT
}

impl FeatureScene for BakedLight {
    fn scene(&self) -> &Scene {
        self.shown_bake().map_or(&self.runtime, |bake| &bake.scene)
    }

    fn step(&mut self, dt: f32) {
        if self.moving && dt > 0.0 && dt.is_finite() {
            self.phase = (self.phase + dt * MOVER_RATE).rem_euclid(TAU);
            self.place_mover();
        }
    }

    fn is_animating(&self) -> bool {
        self.moving
    }

    fn set_detail(&mut self, detail: Detail) {
        if self.detail != detail {
            self.detail = detail;
            // Bakes made for another detail no longer match; the shown one is made again.
            self.bakes = [const { None }; BOUNCES.len()];
            self.ensure_baked();
            self.sync_haze();
        }
    }

    fn controls(&self) -> Vec<Control> {
        let lighting = match self.lighting {
            Lighting::Runtime => 0,
            Lighting::Baked => 1,
        };
        vec![
            Control::choice("lighting", "Lighting", &LIGHTING, lighting)
                .with_hint("Baked path-traces the room once, then turns the lights off"),
            Control::choice("bounces", "Baked bounces", &BOUNCE_LABELS, self.bounces)
                .with_hint("How often baked light reflects off the room"),
            Control::toggle("haze", "Fog and dust", self.haze)
                .with_hint("Distance fog and two clouds of dust"),
            Control::toggle("probe-haze", "Probe-lit haze", self.probe_haze)
                .with_hint("Baked only: fog and dust take the light of the probes"),
            Control::toggle("move", "Move sphere", self.moving)
                .with_hint("Off lets the viewport rest at 0% GPU"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("lighting", ControlInput::Choice(0)) => self.lighting = Lighting::Runtime,
            ("lighting", ControlInput::Choice(1)) => self.lighting = Lighting::Baked,
            ("bounces", ControlInput::Choice(index)) if index < BOUNCES.len() => {
                self.bounces = index;
            }
            ("haze", ControlInput::Toggle(on)) => self.haze = on,
            ("probe-haze", ControlInput::Toggle(on)) => self.probe_haze = on,
            ("move", ControlInput::Toggle(on)) => self.moving = on,
            _ => return,
        }
        self.ensure_baked();
        self.sync_haze();
    }

    fn readouts(&self) -> Vec<Readout> {
        let lights = light_count(self.scene());
        let mut readouts = vec![Readout::new("Lights shaded", lights.to_string())];
        if let Some(bake) = self.shown_bake() {
            let [width, height] = bake.atlas;
            readouts.push(Readout::new("Lightmap", format!("{width} × {height}")));
            let probes: u32 = VOLUME_PROBES.iter().product();
            readouts.push(Readout::new("Probes", probes.to_string()));
        }
        readouts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn baked(bounces: usize) -> BakedLight {
        let mut scene = BakedLight::new();
        // The smallest bake keeps unoptimized test runs short.
        scene.set_detail(Detail::Low);
        scene.apply("bounces", ControlInput::Choice(bounces));
        scene.apply("lighting", ControlInput::Choice(1));
        scene
    }

    #[test]
    fn nothing_is_baked_until_baked_lighting_is_chosen() {
        let mut scene = BakedLight::new();
        scene.set_detail(Detail::Low);
        scene.apply("bounces", ControlInput::Choice(0));
        assert!(scene.bakes.iter().all(Option::is_none));
        assert!(scene.scene().irradiance_volume.is_none());
        assert_eq!(scene.readouts().len(), 1);
    }

    #[test]
    fn baked_lighting_replaces_every_light_with_a_lightmap_and_probes() {
        let scene = baked(0);
        let shown = scene.scene();
        assert_eq!(light_count(shown), 0);
        assert_eq!(shown.ambient_light.intensity, 0.0);
        assert!(shown.irradiance_volume.is_some());
        // Every surface of the room carries a lightmap; the moving sphere, added after the
        // bake, does not. The runtime room is left as it was.
        let bake = scene.shown_bake().expect("baked");
        let lightmapped = |scene: &Scene| {
            let meshes = scene.meshes();
            (
                meshes.iter().filter(|m| m.lightmap.is_some()).count(),
                meshes.len(),
            )
        };
        assert_eq!(lightmapped(shown), (6, 7));
        assert!(scene.runtime.meshes().iter().all(|m| m.lightmap.is_none()));
        assert!(bake.atlas[0] > 0 && bake.atlas[1] > 0);
        assert_eq!(scene.readouts().len(), 3);
    }

    #[test]
    fn haze_takes_probe_light_in_a_baked_room_only() {
        let mut scene = baked(0);
        assert!(scene.scene().fog.is_none(), "the haze starts off");
        scene.apply("haze", ControlInput::Toggle(true));

        let lit = |scene: &Scene, dust: NodeId| {
            let fog = scene.fog.expect("fog is on").probe_light;
            let points = scene
                .points()
                .iter()
                .find(|p| p.node == dust)
                .expect("dust");
            assert!(scene.graph().world_visible(dust));
            (fog, points.material.probe_light)
        };
        let bake = scene.shown_bake().expect("baked");
        assert_eq!(lit(&bake.scene, bake.dust), (true, true));
        // The runtime room has no probes, so its haze keeps its own colour.
        assert_eq!(lit(&scene.runtime, scene.runtime_dust), (false, false));

        scene.apply("probe-haze", ControlInput::Toggle(false));
        let bake = scene.shown_bake().expect("baked");
        assert_eq!(lit(&bake.scene, bake.dust), (false, false));

        // A room baked while the haze is on gets it too.
        scene.apply("probe-haze", ControlInput::Toggle(true));
        scene.apply("bounces", ControlInput::Choice(1));
        let bake = scene.shown_bake().expect("baked");
        assert_eq!(lit(&bake.scene, bake.dust), (true, true));

        scene.apply("haze", ControlInput::Toggle(false));
        assert!(scene.scene().fog.is_none());
        assert!(
            !scene
                .scene()
                .graph()
                .world_visible(scene.shown_bake().expect("baked").dust)
        );
    }

    #[test]
    fn runtime_lighting_comes_back_and_a_bake_is_kept_for_the_next_switch() {
        let mut scene = baked(0);
        scene.apply("lighting", ControlInput::Choice(0));
        assert_eq!(light_count(scene.scene()), 3);
        assert!(scene.scene().irradiance_volume.is_none());
        assert!(scene.bakes[0].is_some(), "the bake is kept");

        // A different detail makes kept bakes stale.
        scene.set_detail(Detail::Balanced);
        assert!(scene.bakes.iter().all(Option::is_none));
    }

    #[test]
    fn the_sphere_moves_alike_in_both_rooms_and_rests_when_stopped() {
        let mut scene = baked(0);
        scene.step(1.0);
        let expected = mover_position(MOVER_RATE);
        let bake = scene.shown_bake().expect("baked");
        let in_bake = bake.scene.world_position(bake.mover);
        let in_runtime = scene.runtime.world_position(scene.runtime_mover);
        assert!(in_bake.distance(expected) < 1e-5 && in_runtime.distance(expected) < 1e-5);

        assert!(scene.is_animating());
        scene.apply("move", ControlInput::Toggle(false));
        assert!(!scene.is_animating());
        scene.step(1.0);
        for dt in [f32::NAN, f32::INFINITY, -1.0] {
            scene.step(dt);
        }
        assert!(mover_position(scene.phase).distance(expected) < 1e-5);
    }
}
