//! Feature scene `area-lights`: rectangular panels ([`RectAreaLight`]), circular studio softbox
//! discs ([`DiscAreaLight`]), and neon / fluorescent capsule bars ([`TubeAreaLight`]) shaded with
//! Linearly Transformed Cosines (LTC) over brushed metal, veined dark marble, rough concrete,
//! thin-film iridescence, and volume-attenuating glass.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use relic_core::glam::{Quat, Vec2, Vec3};
use relic_core::helpers::LightHelper;
use relic_core::{
    AmbientLight, BoxGeometry, CylinderGeometry, DirectionalLight, DiscAreaLight, Geometry,
    HemisphereLight, Mesh, NodeId, RectAreaLight, Scene, SphereGeometry, StandardMaterial,
    TextureId, TorusGeometry, TubeAreaLight,
};

#[path = "area_lights_surfaces.rs"]
mod surfaces;
use surfaces::{
    dark_marble_material, dark_marble_texture, rough_concrete_material, rough_concrete_textures,
};

use super::{Control, ControlInput, FeatureInfo, FeatureScene, Readout};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x06070a;
const STAGE_CENTER: Vec3 = Vec3::new(0.0, 0.85, 0.0);
const KEY_ORBIT_RADIUS: f32 = 2.2;
const KEY_HEIGHT: f32 = 4.2;
const KEY_AZIMUTH: f32 = -0.42;
const KEY_SWING: f32 = 0.48;
const SWING_RATE: f32 = 0.68;
const KEY_HEIGHT_EDGE: f32 = 1.35;
const SLAB_DEPTHS: [f32; 3] = [0.12, 0.4, 1.0];

const WIDTH_RANGE: (f32, f32) = (0.4, 4.0);
const DISC_RADIUS_RANGE: (f32, f32) = (0.25, 2.0);
const TUBE_LENGTH_RANGE: (f32, f32) = (0.6, 5.6);
const INTENSITY_RANGE: (f32, f32) = (0.0, 12.0);
const FLOOR_ROUGHNESS_RANGE: (f32, f32) = (0.04, 0.85);
const ANISOTROPY_RANGE: (f32, f32) = (0.0, 1.0);
const BRUSH_ANGLE_RANGE: (f32, f32) = (0.0, PI);
const FILM_RANGE: (f32, f32) = (100.0, 900.0);
const TINT_DISTANCE_RANGE: (f32, f32) = (0.1, 2.0);

const DEFAULT_WIDTH: f32 = 2.3;
const DEFAULT_DISC_RADIUS: f32 = 0.95;
const DEFAULT_TUBE_LENGTH: f32 = 3.2;
const DEFAULT_INTENSITY: f32 = 5.0;
const DEFAULT_FLOOR_ROUGHNESS: f32 = 0.09;
const DEFAULT_ANISOTROPY: f32 = 0.85;
const DEFAULT_FILM: f32 = 420.0;
const DEFAULT_TINT_DISTANCE: f32 = 0.5;

/// Rectangular LTC panel: light slot, glowing box mesh, wireframe helper, and relative gain.
#[derive(Clone, Copy, Debug)]
struct PanelRig {
    light: usize,
    mesh: NodeId,
    helper: NodeId,
    gain: f32,
}

/// Circular LTC softbox disc: light slot, glowing thin-cylinder disc mesh, helper, and gain.
#[derive(Clone, Copy, Debug)]
struct DiscRig {
    light: usize,
    mesh: NodeId,
    helper: NodeId,
    base_pos: Vec3,
    target: Vec3,
    radius_scale: f32,
    gain: f32,
}

/// Capsule / neon tube LTC bar: light slot, shaft + end-cap meshes, helper, and placement.
#[derive(Clone, Copy, Debug)]
struct TubeRig {
    light: usize,
    shaft: NodeId,
    caps: [NodeId; 2],
    helper: NodeId,
    center: Vec3,
    axis: Vec3,
    length_scale: f32,
    radius: f32,
    gain: f32,
}

/// Side-by-side [`RectAreaLight`], [`DiscAreaLight`], and [`TubeAreaLight`] LTC studio over
/// anisotropic brushed metal, veined dark marble, rough architectural concrete, iridescence, and
/// tinted glass.
#[derive(Clone, Debug)]
pub struct AreaLights {
    scene: Scene,
    panels: [PanelRig; 2],
    discs: [DiscRig; 2],
    tubes: [TubeRig; 3],
    marble_tex: TextureId,
    floor: NodeId,
    marble_pedestal: NodeId,
    concrete_nodes: [NodeId; 2],
    brushed: [NodeId; 2],
    bubble: NodeId,
    ring: NodeId,
    slabs: [NodeId; 3],
    rect_enabled: bool,
    disc_enabled: bool,
    tube_enabled: bool,
    width: f32,
    disc_radius: f32,
    tube_length: f32,
    intensity: f32,
    floor_roughness: f32,
    anisotropy: f32,
    brush_angle: f32,
    film: f32,
    tint_distance: f32,
    helpers: bool,
    sway: bool,
    phase: f32,
}

impl Default for AreaLights {
    fn default() -> Self {
        Self::new()
    }
}

impl AreaLights {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "area-lights",
        title: "Area Lights",
        summary: "Rectangular panels, circular studio softbox discs, and neon capsule tubes \
                  shaded analytically with linearly transformed cosines (LTC) over brushed metal, \
                  veined dark marble, rough concrete, thin-film iridescence, and tinted glass.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 0.88, -0.1),
            yaw: 0.04,
            pitch: 0.27,
            distance: 11.6,
            fov_y: 0.56,
        },
    };

    /// Builds the three-bay Rect + Disc + Tube LTC studio.
    pub fn new() -> Self {
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0xffffff, 0.02))
            .with_hemisphere_light(HemisphereLight::new(0x7082a4, 0x0a0908, 0.04))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(-0.35, 0.85, 0.45), 0.45)
                    .with_color_hex(0xfff4e6)
                    .with_cast_shadow(true),
            )
            .with_environment_intensity(0.22);

        let marble_tex = scene.add_texture(dark_marble_texture(128));
        let (concrete_albedo, concrete_normal) = rough_concrete_textures(128);
        let concrete_tex = scene.add_texture(concrete_albedo);
        let concrete_norm = scene.add_texture(concrete_normal);

        // Veined dark marble studio floor spanning all three bays.
        let floor_geom = Geometry::custom(
            BoxGeometry::new(40.0, 0.2, 40.0)
                .to_mesh_data()
                .with_uv_scale(Vec2::splat(9.0)),
        );
        let floor = scene.add(
            Mesh::new(
                floor_geom,
                dark_marble_material(marble_tex, DEFAULT_FLOOR_ROUGHNESS),
            )
            .with_name("Dark marble floor")
            .with_xyz(0.0, -0.1, 0.0),
        );

        // 1. Rectangular LTC panels (key studio softbox over the left brushed-metal bay + warm side strip).
        let rect_specs = [
            (
                "Key rect softbox",
                RectAreaLight::look_at(
                    Vec3::new(-2.1, KEY_HEIGHT, KEY_ORBIT_RADIUS),
                    STAGE_CENTER,
                    0xfff0dc,
                    DEFAULT_INTENSITY,
                    DEFAULT_WIDTH,
                    KEY_HEIGHT_EDGE,
                ),
                0.95,
            ),
            (
                "Warm side panel",
                RectAreaLight::look_at(
                    Vec3::new(-5.7, 1.55, 0.1),
                    Vec3::new(-1.8, 0.85, 0.1),
                    0xff6b8b,
                    DEFAULT_INTENSITY,
                    0.48,
                    2.5,
                ),
                1.15,
            ),
        ];
        let panels = rect_specs.map(|(name, light, gain)| {
            let light = light.with_intensity(DEFAULT_INTENSITY * gain);
            let mesh = scene.add(
                Mesh::new(
                    BoxGeometry::new(1.0, 1.0, 0.02),
                    StandardMaterial::emissive(light.color, light.intensity),
                )
                .with_name(name),
            );
            let helper = scene.add_lines(LightHelper::rect_area(&light));
            PanelRig {
                light: scene.add_rect_area_light(light),
                mesh,
                helper,
                gain,
            }
        });

        // 2. Circular LTC studio softbox discs (overhead key disc over dark marble + two-sided fill disc).
        let disc_specs = [
            (
                "Overhead studio disc",
                Vec3::new(0.55, 3.65, -0.35),
                Vec3::new(0.15, 0.45, 0.15),
                0xdceeff,
                1.0,
                1.15,
                false,
            ),
            (
                "Rim softbox disc",
                Vec3::new(-2.9, 2.55, -2.45),
                Vec3::new(-1.5, 0.75, 0.2),
                0xffcfa8,
                0.62,
                0.85,
                true,
            ),
        ];
        let discs = disc_specs.map(|(name, pos, target, hex, radius_scale, gain, two_sided)| {
            let light = DiscAreaLight::look_at(
                pos,
                target,
                hex,
                DEFAULT_INTENSITY * gain,
                DEFAULT_DISC_RADIUS * radius_scale,
            )
            .with_two_sided(two_sided);
            let mesh = scene.add(
                Mesh::new(
                    CylinderGeometry::uniform(1.0, 0.025, 48),
                    StandardMaterial::emissive(light.color, light.intensity),
                )
                .with_name(name),
            );
            let helper = scene.add_lines(LightHelper::disc_area(&light));
            DiscRig {
                light: scene.add_disc_area_light(light),
                mesh,
                helper,
                base_pos: pos,
                target,
                radius_scale,
                gain,
            }
        });

        // 3. Neon & fluorescent capsule LTC tube bars (overhead cyan fluorescent bar, angled magenta
        // neon bar over rough concrete, and full-stage amber rear horizon neon rail).
        let tube_specs = [
            (
                "Cyan fluorescent bar",
                Vec3::new(2.25, 2.45, -0.15),
                Vec3::new(0.96, -0.14, 0.24),
                0x36ecff,
                1.0,
                0.065,
                1.55,
            ),
            (
                "Magenta neon bar",
                Vec3::new(4.55, 1.35, 0.55),
                Vec3::new(-0.22, 0.88, -0.42),
                0xff3e96,
                0.72,
                0.055,
                1.65,
            ),
            (
                "Amber horizon tube",
                Vec3::new(0.0, 0.62, -2.85),
                Vec3::X,
                0xffa438,
                1.75,
                0.05,
                1.15,
            ),
        ];
        let tubes = tube_specs.map(|(name, center, axis, hex, length_scale, radius, gain)| {
            let light = TubeAreaLight::new(
                center,
                axis,
                hex,
                DEFAULT_INTENSITY * gain,
                DEFAULT_TUBE_LENGTH * length_scale,
                radius,
            );
            let mat = StandardMaterial::emissive(light.color, light.intensity);
            let shaft =
                scene.add(Mesh::new(CylinderGeometry::uniform(1.0, 1.0, 24), mat).with_name(name));
            let caps = [
                scene.add(Mesh::new(SphereGeometry::new(1.0, 18), mat).with_name(name)),
                scene.add(Mesh::new(SphereGeometry::new(1.0, 18), mat).with_name(name)),
            ];
            let helper = scene.add_lines(LightHelper::tube_area(&light));
            TubeRig {
                light: scene.add_tube_area_light(light),
                shaft,
                caps,
                helper,
                center,
                axis: light.unit_axis(),
                length_scale,
                radius,
                gain,
            }
        });

        // Bay 1 (Left): Anisotropic brushed metal sphere & turntable disc + iridescent soap bubble.
        let brushed = [
            scene.add(
                Mesh::new(SphereGeometry::new(0.72, 64), StandardMaterial::chrome())
                    .with_name("Brushed sphere")
                    .with_xyz(-3.65, 0.72, 0.35)
                    .with_rotation(Quat::from_rotation_x(-0.6)),
            ),
            scene.add(
                Mesh::new(
                    CylinderGeometry::uniform(0.64, 0.16, 64),
                    StandardMaterial::chrome(),
                )
                .with_name("Brushed disc")
                .with_xyz(-2.45, 0.08, 1.85),
            ),
        ];
        let bubble = scene.add(
            Mesh::new(
                SphereGeometry::new(0.74, 64),
                StandardMaterial::soap_bubble(),
            )
            .with_name("Soap bubble")
            .with_xyz(-1.55, 1.02, -0.15),
        );

        // Bay 2 (Center): Polished veined dark marble pedestal + thin-film tempered ring beneath the
        // circular studio softbox disc.
        let pedestal_geom = Geometry::custom(
            CylinderGeometry::uniform(1.18, 0.18, 64)
                .to_mesh_data()
                .with_uv_scale(Vec2::splat(1.5)),
        );
        let marble_pedestal = scene.add(
            Mesh::new(
                pedestal_geom,
                dark_marble_material(marble_tex, DEFAULT_FLOOR_ROUGHNESS),
            )
            .with_name("Dark marble pedestal")
            .with_xyz(0.15, 0.09, 0.25),
        );
        let ring = scene.add(
            Mesh::new(
                TorusGeometry::new(0.60, 0.22, 32, 96),
                StandardMaterial::chrome(),
            )
            .with_name("Tempered ring")
            .with_xyz(0.15, 0.96, 0.15)
            .with_rotation(Quat::from_rotation_y(0.45) * Quat::from_rotation_x(0.35)),
        );

        // Bay 3 (Right): Rough pitted concrete plinth & angled architectural monolith + tinted glass
        // slabs under the cyan & magenta neon tube bars.
        let concrete_mat = rough_concrete_material(concrete_tex, concrete_norm);
        let plinth_geom = Geometry::custom(
            BoxGeometry::new(3.15, 0.18, 2.55)
                .to_mesh_data()
                .with_uv_scale(Vec2::new(2.4, 2.0)),
        );
        let monolith_geom = Geometry::custom(
            BoxGeometry::new(0.72, 1.28, 0.72)
                .to_mesh_data()
                .with_uv_scale(Vec2::new(1.2, 1.8)),
        );
        let concrete_nodes = [
            scene.add(
                Mesh::new(plinth_geom, concrete_mat)
                    .with_name("Rough concrete plinth")
                    .with_xyz(3.05, 0.09, 0.25),
            ),
            scene.add(
                Mesh::new(monolith_geom, concrete_mat)
                    .with_name("Rough concrete monolith")
                    .with_xyz(1.95, 0.82, -0.35)
                    .with_rotation(Quat::from_rotation_y(0.38)),
            ),
        ];

        let mut slab_x = 2.65;
        let slabs = SLAB_DEPTHS.map(|depth| {
            let node = scene.add(
                Mesh::new(
                    BoxGeometry::new(0.56, 1.42, depth),
                    StandardMaterial::tinted_glass(0x2fd0a0, depth),
                )
                .with_name("Glass slab")
                .with_xyz(slab_x, 0.89, 0.52)
                .with_rotation(Quat::from_rotation_y(-0.28)),
            );
            slab_x += 0.74;
            node
        });

        let mut area_lights = Self {
            scene,
            panels,
            discs,
            tubes,
            marble_tex,
            floor,
            marble_pedestal,
            concrete_nodes,
            brushed,
            bubble,
            ring,
            slabs,
            rect_enabled: true,
            disc_enabled: true,
            tube_enabled: true,
            width: DEFAULT_WIDTH,
            disc_radius: DEFAULT_DISC_RADIUS,
            tube_length: DEFAULT_TUBE_LENGTH,
            intensity: DEFAULT_INTENSITY,
            floor_roughness: DEFAULT_FLOOR_ROUGHNESS,
            anisotropy: DEFAULT_ANISOTROPY,
            brush_angle: 0.0,
            film: DEFAULT_FILM,
            tint_distance: DEFAULT_TINT_DISTANCE,
            helpers: false,
            sway: true,
            phase: 0.0,
        };
        area_lights.sync_lights();
        area_lights.sync_materials();
        let _ = area_lights.concrete_nodes;
        area_lights
    }

    fn key_azimuth(&self) -> f32 {
        KEY_AZIMUTH + KEY_SWING * self.phase.sin()
    }

    fn sync_lights(&mut self) {
        for index in 0..self.panels.len() {
            self.sync_panel(index);
        }
        for index in 0..self.discs.len() {
            self.sync_disc(index);
        }
        for index in 0..self.tubes.len() {
            self.sync_tube(index);
        }
    }

    fn sync_panel(&mut self, index: usize) {
        let rig = self.panels[index];
        let azimuth = self.key_azimuth();
        let active_intensity = if self.rect_enabled {
            self.intensity * rig.gain
        } else {
            0.0
        };
        let Some(light) = self.scene.rect_area_lights_mut().get_mut(rig.light) else {
            return;
        };
        let mut updated = light.with_intensity(active_intensity);
        if index == 0 {
            let position = Vec3::new(
                -1.85 + azimuth.sin() * KEY_ORBIT_RADIUS,
                KEY_HEIGHT,
                azimuth.cos() * KEY_ORBIT_RADIUS,
            );
            updated = updated
                .with_position(position)
                .with_size(self.width, KEY_HEIGHT_EDGE)
                .aimed_at(STAGE_CENTER);
        }
        *light = updated;

        if let Some(transform) = self.scene.transform_mut(rig.mesh) {
            transform.position = updated.position - updated.direction() * 0.03;
            transform.rotation = updated.rotation;
            transform.scale = Vec3::new(updated.width, updated.height, 1.0);
        }
        if let Some(material) = self.scene.material_mut(rig.mesh) {
            *material = StandardMaterial::emissive(updated.color, updated.intensity);
        }
        self.scene.set_visible(rig.mesh, self.rect_enabled);
        let show_helper = self.helpers && self.rect_enabled;
        if show_helper && let Some(lines) = self.scene.lines_mut(rig.helper) {
            lines.vertices = LightHelper::rect_area(&updated).vertices;
        }
        self.scene.set_visible(rig.helper, show_helper);
    }

    fn sync_disc(&mut self, index: usize) {
        let rig = self.discs[index];
        let wobble = if index == 0 {
            Vec3::new(
                0.45 * (self.phase * 0.8).cos(),
                0.0,
                0.35 * self.phase.sin(),
            )
        } else {
            Vec3::ZERO
        };
        let active_intensity = if self.disc_enabled {
            self.intensity * rig.gain
        } else {
            0.0
        };
        let Some(light) = self.scene.disc_area_lights_mut().get_mut(rig.light) else {
            return;
        };
        let updated = light
            .with_position(rig.base_pos + wobble)
            .with_radius(self.disc_radius * rig.radius_scale)
            .with_intensity(active_intensity)
            .aimed_at(rig.target);
        *light = updated;

        let disc_rot = updated.rotation() * Quat::from_rotation_x(FRAC_PI_2);
        if let Some(transform) = self.scene.transform_mut(rig.mesh) {
            let offset = if updated.two_sided {
                Vec3::ZERO
            } else {
                -updated.direction() * 0.025
            };
            transform.position = updated.position + offset;
            transform.rotation = disc_rot;
            transform.scale = Vec3::new(updated.radius, 1.0, updated.radius);
        }
        if let Some(material) = self.scene.material_mut(rig.mesh) {
            *material = StandardMaterial::emissive(updated.color, updated.intensity);
        }
        self.scene.set_visible(rig.mesh, self.disc_enabled);
        let show_helper = self.helpers && self.disc_enabled;
        if show_helper && let Some(lines) = self.scene.lines_mut(rig.helper) {
            lines.vertices = LightHelper::disc_area(&updated).vertices;
        }
        self.scene.set_visible(rig.helper, show_helper);
    }

    fn sync_tube(&mut self, index: usize) {
        let rig = self.tubes[index];
        let active_intensity = if self.tube_enabled {
            self.intensity * rig.gain
        } else {
            0.0
        };
        let axis = if index == 0 {
            let yaw = 0.22 * (self.phase + 0.6).sin();
            (Quat::from_rotation_y(yaw) * rig.axis).normalize_or_zero()
        } else {
            rig.axis
        };
        let Some(light) = self.scene.tube_area_lights_mut().get_mut(rig.light) else {
            return;
        };
        let updated = light
            .with_position(rig.center)
            .with_axis(axis)
            .with_length(self.tube_length * rig.length_scale)
            .with_radius(rig.radius)
            .with_intensity(active_intensity);
        *light = updated;

        let unit_axis = updated.unit_axis();
        let shaft_rot = Quat::from_rotation_arc(Vec3::Y, unit_axis);
        let mat = StandardMaterial::emissive(updated.color, updated.intensity);
        if let Some(transform) = self.scene.transform_mut(rig.shaft) {
            transform.position = updated.position;
            transform.rotation = shaft_rot;
            transform.scale = Vec3::new(updated.radius, updated.length.max(1e-3), updated.radius);
        }
        if let Some(slot) = self.scene.material_mut(rig.shaft) {
            *slot = mat;
        }
        self.scene.set_visible(rig.shaft, self.tube_enabled);

        for (cap_node, end_pos) in rig.caps.into_iter().zip([updated.start(), updated.end()]) {
            if let Some(transform) = self.scene.transform_mut(cap_node) {
                transform.position = end_pos;
                transform.scale = Vec3::splat(updated.radius);
            }
            if let Some(slot) = self.scene.material_mut(cap_node) {
                *slot = mat;
            }
            self.scene.set_visible(cap_node, self.tube_enabled);
        }

        let show_helper = self.helpers && self.tube_enabled;
        if show_helper && let Some(lines) = self.scene.lines_mut(rig.helper) {
            lines.vertices = LightHelper::tube_area(&updated).vertices;
        }
        self.scene.set_visible(rig.helper, show_helper);
    }

    fn sync_materials(&mut self) {
        let brushed = StandardMaterial::brushed_metal(0xc9ced6, 0.30, self.anisotropy)
            .with_anisotropy(self.anisotropy, self.brush_angle);
        let bubble =
            StandardMaterial::soap_bubble().with_iridescence_thickness(self.film * 0.5, self.film);
        let ring = StandardMaterial::metal_hex(0xc8ccd4, 0.14)
            .with_iridescence(1.0, 1.9)
            .with_iridescence_thickness(self.film * 0.5, self.film);
        let marble = dark_marble_material(self.marble_tex, self.floor_roughness);

        let mut assign = |node: NodeId, material: StandardMaterial| {
            if let Some(slot) = self.scene.material_mut(node) {
                *slot = material;
            }
        };
        assign(self.floor, marble);
        assign(self.marble_pedestal, marble);
        for node in self.brushed {
            assign(node, brushed);
        }
        assign(self.bubble, bubble);
        assign(self.ring, ring);
        for (node, depth) in self.slabs.into_iter().zip(SLAB_DEPTHS) {
            assign(
                node,
                StandardMaterial::tinted_glass(0x2fd0a0, depth)
                    .with_attenuation(0x2fd0a0, self.tint_distance),
            );
        }
    }
}

impl FeatureScene for AreaLights {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if self.sway && dt > 0.0 && dt.is_finite() {
            self.phase = (self.phase + dt * SWING_RATE).rem_euclid(TAU);
            self.sync_panel(0);
            self.sync_disc(0);
            self.sync_tube(0);
        }
    }

    fn is_animating(&self) -> bool {
        self.sway
    }

    fn controls(&self) -> Vec<Control> {
        let slider = |id, label, value, range: (f32, f32)| {
            Control::slider(id, label, value, range.0, range.1)
        };
        vec![
            Control::toggle("rect-lights", "Rect panels", self.rect_enabled)
                .with_hint("LTC spherical-polygon rectangular studio panels"),
            Control::toggle("disc-lights", "Disc softboxes", self.disc_enabled)
                .with_hint("Exact 3D-ellipse quadric-cone LTC circular softbox discs"),
            Control::toggle("tube-lights", "Neon tubes", self.tube_enabled)
                .with_hint("Horizon-clipped LTC capsule & neon tube bars"),
            slider("width", "Rect softbox width", self.width, WIDTH_RANGE),
            slider(
                "disc-radius",
                "Disc radius",
                self.disc_radius,
                DISC_RADIUS_RANGE,
            ),
            slider(
                "tube-length",
                "Tube length",
                self.tube_length,
                TUBE_LENGTH_RANGE,
            ),
            slider("intensity", "Intensity", self.intensity, INTENSITY_RANGE),
            slider(
                "floor-roughness",
                "Marble roughness",
                self.floor_roughness,
                FLOOR_ROUGHNESS_RANGE,
            ),
            slider(
                "anisotropy",
                "Anisotropy",
                self.anisotropy,
                ANISOTROPY_RANGE,
            ),
            slider(
                "brush-angle",
                "Brush angle",
                self.brush_angle,
                BRUSH_ANGLE_RANGE,
            ),
            slider("film", "Film thickness (nm)", self.film, FILM_RANGE),
            slider(
                "tint-distance",
                "Tint distance",
                self.tint_distance,
                TINT_DISTANCE_RANGE,
            ),
            Control::toggle("helpers", "Light helpers", self.helpers),
            Control::toggle("sway", "Animate rig", self.sway)
                .with_hint("Off lets the viewport rest at 0% GPU"),
            Control::action("reset", "Reset"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        let clamp = |value: f32, range: (f32, f32)| value.clamp(range.0, range.1);
        match (control, input) {
            ("rect-lights", ControlInput::Toggle(on)) => self.rect_enabled = on,
            ("disc-lights", ControlInput::Toggle(on)) => self.disc_enabled = on,
            ("tube-lights", ControlInput::Toggle(on)) => self.tube_enabled = on,
            ("width", ControlInput::Slider(v)) if v.is_finite() => {
                self.width = clamp(v, WIDTH_RANGE);
            }
            ("disc-radius", ControlInput::Slider(v)) if v.is_finite() => {
                self.disc_radius = clamp(v, DISC_RADIUS_RANGE);
            }
            ("tube-length", ControlInput::Slider(v)) if v.is_finite() => {
                self.tube_length = clamp(v, TUBE_LENGTH_RANGE);
            }
            ("intensity", ControlInput::Slider(v)) if v.is_finite() => {
                self.intensity = clamp(v, INTENSITY_RANGE);
            }
            ("floor-roughness", ControlInput::Slider(v)) if v.is_finite() => {
                self.floor_roughness = clamp(v, FLOOR_ROUGHNESS_RANGE);
            }
            ("anisotropy", ControlInput::Slider(v)) if v.is_finite() => {
                self.anisotropy = clamp(v, ANISOTROPY_RANGE);
            }
            ("brush-angle", ControlInput::Slider(v)) if v.is_finite() => {
                self.brush_angle = clamp(v, BRUSH_ANGLE_RANGE);
            }
            ("film", ControlInput::Slider(v)) if v.is_finite() => {
                self.film = clamp(v, FILM_RANGE);
            }
            ("tint-distance", ControlInput::Slider(v)) if v.is_finite() => {
                self.tint_distance = clamp(v, TINT_DISTANCE_RANGE);
            }
            ("helpers", ControlInput::Toggle(on)) => self.helpers = on,
            ("sway", ControlInput::Toggle(on)) => self.sway = on,
            ("reset", ControlInput::Action) => {
                *self = Self::new();
                return;
            }
            _ => return,
        }
        self.sync_lights();
        self.sync_materials();
    }

    fn readouts(&self) -> Vec<Readout> {
        let rects: Vec<_> = self
            .scene
            .rect_area_lights()
            .iter()
            .filter(|l| l.intensity > 0.0)
            .collect();
        let discs: Vec<_> = self
            .scene
            .disc_area_lights()
            .iter()
            .filter(|l| l.intensity > 0.0)
            .collect();
        let tubes: Vec<_> = self
            .scene
            .tube_area_lights()
            .iter()
            .filter(|l| l.intensity > 0.0)
            .collect();
        let total = rects.len() + discs.len() + tubes.len();
        let area: f32 = rects.iter().map(|l| l.area()).sum::<f32>()
            + discs.iter().map(|l| l.area()).sum::<f32>()
            + tubes.iter().map(|l| l.area()).sum::<f32>();
        vec![
            Readout::new(
                "Area lights",
                format!(
                    "{total} ({}R · {}D · {}T)",
                    rects.len(),
                    discs.len(),
                    tubes.len()
                ),
            ),
            Readout::new("Emitting area", format!("{area:.1} m²")),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn material_of(scene: &AreaLights, node: NodeId) -> StandardMaterial {
        scene
            .scene
            .meshes()
            .iter()
            .find(|mesh| mesh.node == node)
            .map(|mesh| mesh.material)
            .expect("mesh")
    }

    fn key_rect(scene: &AreaLights) -> RectAreaLight {
        scene.scene.rect_area_lights()[scene.panels[0].light]
    }

    fn key_disc(scene: &AreaLights) -> DiscAreaLight {
        scene.scene.disc_area_lights()[scene.discs[0].light]
    }

    fn key_tube(scene: &AreaLights) -> TubeAreaLight {
        scene.scene.tube_area_lights()[scene.tubes[0].light]
    }

    #[test]
    fn rect_disc_and_tube_emitters_sit_on_their_lights_over_marble_metal_and_concrete() {
        let mut scene = AreaLights::new();
        scene.step(0.4);
        assert_eq!(scene.scene.rect_area_lights().len(), scene.panels.len());
        assert_eq!(scene.scene.disc_area_lights().len(), scene.discs.len());
        assert_eq!(scene.scene.tube_area_lights().len(), scene.tubes.len());

        for panel in scene.panels {
            let light = scene.scene.rect_area_lights()[panel.light];
            let (scale, rotation, position) = scene
                .scene
                .world_matrix(panel.mesh)
                .to_scale_rotation_translation();
            assert!(position.distance(light.position) < 0.05);
            assert!(rotation.angle_between(light.rotation) < 1e-3);
            assert!((scale.x - light.width).abs() < 1e-4);
            assert!((scale.y - light.height).abs() < 1e-4);
        }
        for disc in scene.discs {
            let light = scene.scene.disc_area_lights()[disc.light];
            let (scale, _, position) = scene
                .scene
                .world_matrix(disc.mesh)
                .to_scale_rotation_translation();
            assert!(position.distance(light.position) < 0.05);
            assert!((scale.x - light.radius).abs() < 1e-4);
            assert!((scale.z - light.radius).abs() < 1e-4);
        }
        for tube in scene.tubes {
            let light = scene.scene.tube_area_lights()[tube.light];
            let (scale, _, position) = scene
                .scene
                .world_matrix(tube.shaft)
                .to_scale_rotation_translation();
            assert!(position.distance(light.position) < 1e-4);
            assert!((scale.y - light.length).abs() < 1e-4);
            let (_, _, cap_start) = scene
                .scene
                .world_matrix(tube.caps[0])
                .to_scale_rotation_translation();
            let (_, _, cap_end) = scene
                .scene
                .world_matrix(tube.caps[1])
                .to_scale_rotation_translation();
            assert!(cap_start.distance(light.start()) < 1e-4);
            assert!(cap_end.distance(light.end()) < 1e-4);
        }
        // Dark marble and rough concrete are textured PBR materials at real-world UV scale.
        assert!(material_of(&scene, scene.floor).albedo_map.is_some());
        assert!(
            material_of(&scene, scene.concrete_nodes[0])
                .albedo_map
                .is_some()
        );
        assert!(
            material_of(&scene, scene.concrete_nodes[0])
                .normal_map
                .is_some()
        );
    }

    #[test]
    fn toggles_and_sliders_drive_rect_disc_tube_lights_and_surface_lobes() {
        let mut scene = AreaLights::new();
        scene.apply("width", ControlInput::Slider(3.5));
        scene.apply("disc-radius", ControlInput::Slider(1.6));
        scene.apply("tube-length", ControlInput::Slider(4.4));
        scene.apply("intensity", ControlInput::Slider(2.0));
        assert_eq!(key_rect(&scene).width, 3.5);
        assert!((key_disc(&scene).radius - 1.6).abs() < 1e-5);
        assert!((key_tube(&scene).length - 4.4).abs() < 1e-5);
        assert!((key_rect(&scene).intensity - 2.0 * scene.panels[0].gain).abs() < 1e-5);

        scene.apply("rect-lights", ControlInput::Toggle(false));
        assert_eq!(key_rect(&scene).intensity, 0.0);
        scene.apply("disc-lights", ControlInput::Toggle(false));
        assert_eq!(key_disc(&scene).intensity, 0.0);
        scene.apply("tube-lights", ControlInput::Toggle(false));
        assert_eq!(key_tube(&scene).intensity, 0.0);
        assert!(scene.readouts()[0].value.starts_with("0 "));

        scene.apply("anisotropy", ControlInput::Slider(0.6));
        scene.apply("brush-angle", ControlInput::Slider(1.0));
        let brushed = material_of(&scene, scene.brushed[1]);
        assert_eq!(brushed.anisotropy, 0.6);
        assert_eq!(brushed.anisotropy_rotation, 1.0);

        scene.apply("film", ControlInput::Slider(650.0));
        for node in [scene.bubble, scene.ring] {
            assert_eq!(material_of(&scene, node).iridescence_thickness(), 650.0);
        }

        scene.apply("tint-distance", ControlInput::Slider(0.25));
        for &node in &scene.slabs {
            assert_eq!(material_of(&scene, node).attenuation_distance, 0.25);
        }

        scene.apply("floor-roughness", ControlInput::Slider(0.45));
        assert_eq!(material_of(&scene, scene.floor).roughness, 0.45);
    }

    #[test]
    fn rig_animates_only_while_on_and_reset_restores_initial_state() {
        let mut scene = AreaLights::new();
        let start_rect = key_rect(&scene);
        let start_disc = key_disc(&scene);
        assert!(scene.is_animating());
        scene.step(0.5);
        let moved_rect = key_rect(&scene);
        assert!(moved_rect.position.distance(start_rect.position) > 0.1);
        assert!(key_disc(&scene).position.distance(start_disc.position) > 0.05);
        for dt in [f32::NAN, f32::INFINITY, -1.0] {
            scene.step(dt);
        }
        assert_eq!(key_rect(&scene), moved_rect);

        scene.apply("sway", ControlInput::Toggle(false));
        assert!(!scene.is_animating());
        scene.step(0.5);
        assert_eq!(key_rect(&scene), moved_rect);

        scene.apply("helpers", ControlInput::Toggle(true));
        scene.apply("reset", ControlInput::Action);
        assert_eq!(scene.controls(), AreaLights::new().controls());
        assert_eq!(key_rect(&scene), start_rect);
    }
}
