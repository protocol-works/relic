//! Feature scene `wet-reflections`: rain-slicked twilight courtyard demonstrating roughness- and
//! normal-map-aware 1-spp GGX stochastic Hi-Z temporal screen-space reflections (`SsrConfig`)
//! paired with physical material wetness (`StandardMaterial::with_wetness`) and `DetailMap` relief.

use std::f32::consts::TAU;

use relic_core::glam::{Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, BoxGeometry, CylinderGeometry, DetailMap, DirectionalLight, HemisphereLight,
    Mesh, NodeId, PlaneGeometry, PointLight, Scene, SphereGeometry, StandardMaterial, Texture2D,
    TextureId, TorusGeometry, Transform,
};

use super::{
    AntiAliasing, Control, ControlInput, FeatureInfo, FeatureScene, FeatureSsr, FeatureToneMapping,
    Readout,
};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x0d131d;
const SIDE: u32 = 256;
const FLOOR_SIZE: (f32, f32) = (14.0, 16.0);
const ORBIT_CENTER: Vec3 = Vec3::new(0.0, 0.72, -1.05);
const ORBIT_RADIUS: f32 = 2.15;
const ORBIT_RATE: f32 = 0.45;

const WETNESS_RANGE: (f32, f32) = (0.0, 1.0);
const ROUGHNESS_RANGE: (f32, f32) = (0.08, 0.90);
const NORMAL_RANGE: (f32, f32) = (0.0, 1.6);

const DEFAULT_WETNESS: f32 = 0.72;
const DEFAULT_ROUGHNESS: f32 = 0.62;
const DEFAULT_NORMAL_SCALE: f32 = 1.0;

fn value_noise(x: f32, y: f32, period: i32, seed: i32) -> f32 {
    let (ix, iy) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - x.floor(), y - y.floor());
    let corner = |dx: i32, dy: i32| {
        let cx = (ix + dx).rem_euclid(period);
        let cy = (iy + dy).rem_euclid(period);
        hash(cx + cy * period, seed)
    };
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let top = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * sx;
    let bottom = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * sx;
    top + (bottom - top) * sy
}

fn fbm(x: u32, y: u32, base: i32, octaves: u32, seed: i32) -> f32 {
    let (mut sum, mut weight, mut total) = (0.0, 1.0, 0.0);
    for octave in 0..octaves {
        let cells = base << octave;
        let scale = cells as f32 / SIDE as f32;
        sum += value_noise(
            x as f32 * scale,
            y as f32 * scale,
            cells,
            seed + octave as i32,
        ) * weight;
        total += weight;
        weight *= 0.5;
    }
    sum / total
}

fn bevel_profile(to_joint: f32, bevel: f32) -> f32 {
    let t = (to_joint / bevel).clamp(0.0, 1.0);
    t * (2.0 - t)
}

fn normal_map_with_height(height: &[f32], strength: f32) -> Texture2D {
    let side = SIDE as i64;
    let at = |x: i64, y: i64| height[(y.rem_euclid(side) * side + x.rem_euclid(side)) as usize];
    let mut rgba = Vec::with_capacity(height.len() * 4);
    for y in 0..side {
        for x in 0..side {
            let du = (at(x + 1, y) - at(x - 1, y)) * strength;
            let dv = (at(x, y + 1) - at(x, y - 1)) * strength;
            let n = Vec3::new(-du, -dv, 1.0).normalize();
            for axis in [n.x, n.y, n.z] {
                rgba.push(((axis * 0.5 + 0.5) * 255.0).round() as u8);
            }
            rgba.push((at(x, y).clamp(0.0, 1.0) * 255.0).round() as u8);
        }
    }
    Texture2D::from_linear_rgba8(SIDE, SIDE, rgba).with_anisotropy(8)
}

/// Procedural `4 × 4` slate flagstones with recessed puddle basins in normal-map alpha (`A`),
/// beveled joints, and a spatially varying roughness map (`G`).
fn courtyard_flagstones() -> (Texture2D, Texture2D, Texture2D) {
    let tile = SIDE / 4;
    let mut albedo = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut roughness = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut height = Vec::with_capacity((SIDE * SIDE) as usize);

    for y in 0..SIDE {
        for x in 0..SIDE {
            let (tx, ty) = ((x / tile) as i32, (y / tile) as i32);
            let (lx, ly) = ((x % tile) as f32 + 0.5, (y % tile) as f32 + 0.5);
            let to_joint = lx.min(tile as f32 - lx).min(ly.min(tile as f32 - ly)) - 2.5;
            let id = tx + ty * 4;

            // Broad low basins across tiles where rainwater pools into mirror puddles,
            // contrasted against raised rough slate crowns.
            let basin = fbm(x, y, 2, 3, 71);
            let fine_wear = fbm(x, y, 16, 3, 19) * 0.16;
            let tile_sink = if hash(id, 3) < 0.42 { 0.24 } else { 0.0 };
            let tilt = (hash(id, 9) - 0.5) * 0.0045 * (lx - tile as f32 * 0.5);
            let crown = (0.34 + basin * 0.68 - tile_sink + fine_wear + tilt).clamp(0.08, 1.0);
            let h = if to_joint <= 0.0 {
                0.04
            } else {
                0.04 + bevel_profile(to_joint, 6.0) * (crown - 0.04)
            };
            height.push(h);

            let tone = 0.82 + hash(id, 5) * 0.30;
            let grain = 0.88 + fbm(x, y, 32, 2, 29) * 0.24;
            let slate = [96.0, 104.0, 118.0].map(|c| c * tone * grain);
            let mortar = [46.0, 50.0, 58.0];
            let edge_mix = ((h - 0.04) * 4.5).clamp(0.0, 1.0);
            for (s, m) in slate.into_iter().zip(mortar) {
                albedo.push((m + (s - m) * edge_mix).clamp(0.0, 255.0) as u8);
            }
            albedo.push(255);

            // Chiseled tile margins and high dry crowns stay rougher than worn flagstone centers.
            let rough_texel =
                (0.58 + (1.0 - edge_mix) * 0.28 + (h - 0.45).max(0.0) * 0.36 + fine_wear * 0.35)
                    .clamp(0.28, 1.0);
            let r_byte = (rough_texel * 255.0).round() as u8;
            roughness.extend_from_slice(&[255, r_byte, 255, 255]);
        }
    }

    (
        Texture2D::from_rgba8(SIDE, SIDE, albedo).with_anisotropy(8),
        normal_map_with_height(&height, 6.5),
        Texture2D::from_linear_rgba8(SIDE, SIDE, roughness).with_anisotropy(8),
    )
}

/// Fine pitted stone grain packed into `DetailMap` layout (`R` = albedo, `GB` = tangent normal).
fn stone_grain_detail() -> Texture2D {
    let mut albedo = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut height = Vec::with_capacity((SIDE * SIDE) as usize);
    for y in 0..SIDE {
        for x in 0..SIDE {
            let broad = fbm(x, y, 8, 2, 53) - 0.5;
            let fine = fbm(x, y, 64, 2, 59) - 0.5;
            let grey = (128.0 + broad * 95.0 + fine * 65.0).clamp(0.0, 255.0) as u8;
            albedo.extend_from_slice(&[grey, grey, grey, 255]);
            height.push(fbm(x, y, 32, 3, 61));
        }
    }
    let albedo_tex = Texture2D::from_rgba8(SIDE, SIDE, albedo);
    let normal_tex = normal_map_with_height(&height, 2.8);
    Texture2D::pack_detail_map(&albedo_tex, &normal_tex).map_or_else(
        || Texture2D::solid_rgba8([128, 128, 128, 255], false),
        |tex| tex.with_anisotropy(8),
    )
}

/// Rain-slicked twilight courtyard with beveled normal-mapped flagstones, recessed rainwater
/// puddles, glowing lantern arches, and orbiting glass beacons.
#[derive(Clone, Debug)]
pub struct WetReflections {
    scene: Scene,
    floor: NodeId,
    base_floor: StandardMaterial,
    detail_tex: TextureId,
    lanterns: [NodeId; 4],
    ssr: bool,
    temporal: bool,
    wetness: f32,
    roughness: f32,
    normal_scale: f32,
    orbit: bool,
    phase: f32,
}

impl Default for WetReflections {
    fn default() -> Self {
        Self::new()
    }
}

impl WetReflections {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "wet-reflections",
        title: "Wet Floor & SSR",
        summary: "Rain-slicked slate flagstones reflect a twilight colonnade through 1-spp GGX \
                  stochastic Hi-Z screen-space reflections and temporal reprojection. Recessed \
                  basins pool crisp normal-beveled puddles while drier stone crowns stretch \
                  the glowing lanterns into rough glossy streaks.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 0.76, -1.35),
            yaw: 0.14,
            pitch: 0.145,
            distance: 8.2,
            fov_y: 0.64,
        },
    };

    /// Builds the courtyard with stochastic temporal SSR and pooled rainwater active.
    pub fn new() -> Self {
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0x9ab4dc, 0.22))
            .with_hemisphere_light(HemisphereLight::new(0x7fa6e8, 0x161210, 0.34))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(-0.48, 0.64, -0.60), 1.25)
                    .with_color_hex(0xc4d8ff)
                    .with_cast_shadow(true),
            );

        let (albedo_tex, normal_tex, rough_tex) = courtyard_flagstones();
        let albedo_id = scene.add_texture(albedo_tex);
        let normal_id = scene.add_texture(normal_tex);
        let rough_id = scene.add_texture(rough_tex);
        let detail_tex = scene.add_texture(stone_grain_detail());

        let base_floor = StandardMaterial::new([1.0; 3], 0.0, DEFAULT_ROUGHNESS)
            .with_albedo_map(albedo_id)
            .with_normal_map(normal_id)
            .with_roughness_map(rough_id)
            .with_uv_scale(FLOOR_SIZE.0 / 2.2, FLOOR_SIZE.1 / 2.2)
            .with_rim(0.0);

        let floor = scene.add(
            Mesh::new(PlaneGeometry::new(FLOOR_SIZE.0, FLOOR_SIZE.1), base_floor)
                .with_name("Courtyard flagstones")
                .with_xyz(0.0, 0.0, -1.0),
        );

        // Low basalt perimeter curbing framing the courtyard.
        let basalt = StandardMaterial::dielectric_hex(0x1b2029, 0.74);
        for (x, z, w, d) in [
            (0.0, -6.2, 11.6, 0.45),
            (-5.6, -1.4, 0.45, 10.0),
            (5.6, -1.4, 0.45, 10.0),
        ] {
            scene.add(Mesh::new(BoxGeometry::new(w, 0.55, d), basalt).with_xyz(x, 0.275, z));
        }

        // Three luminous lantern portals along the colonnade (Amber, Cyan, Coral).
        let portals = [
            (-2.85, -3.85, 0xff9a36, "Amber portal"),
            (0.0, -4.45, 0x28e6d8, "Cyan portal"),
            (2.85, -3.85, 0xff3d6e, "Coral portal"),
        ];
        for (px, pz, hex, label) in portals {
            // Framed dark basalt piers and lintel.
            for side in [-0.62, 0.62] {
                scene.add(
                    Mesh::new(BoxGeometry::new(0.26, 3.0, 0.34), basalt).with_xyz(
                        px + side,
                        1.5,
                        pz,
                    ),
                );
            }
            scene.add(Mesh::new(BoxGeometry::new(1.64, 0.28, 0.42), basalt).with_xyz(px, 3.12, pz));
            scene.add(Mesh::new(BoxGeometry::new(1.52, 0.18, 0.52), basalt).with_xyz(px, 0.09, pz));
            // Vertical glowing lantern core.
            scene.add(
                Mesh::new(
                    CylinderGeometry::new(0.24, 0.24, 2.55, 28),
                    StandardMaterial::emissive_hex(hex, 2.8),
                )
                .with_name(label)
                .with_xyz(px, 1.46, pz),
            );
            scene.add_point_light(PointLight::new(
                Vec3::new(px, 1.45, pz + 0.55),
                hex,
                0.75,
                4.8,
            ));
        }

        // Sculpted brushed-gold ring monument on a stepped slate plinth in the courtyard center.
        scene.add(
            Mesh::new(
                CylinderGeometry::new(0.72, 0.84, 0.32, 36),
                StandardMaterial::dielectric_hex(0x232934, 0.42),
            )
            .with_xyz(0.0, 0.16, -2.05),
        );
        scene.add(
            Mesh::new(
                TorusGeometry::new(0.68, 0.16, 28, 56),
                StandardMaterial::metal_hex(0xf3c66f, 0.16),
            )
            .with_name("Gold ring monument")
            .with_position(Vec3::new(0.0, 1.08, -2.05))
            .with_rotation(Quat::from_rotation_y(0.32)),
        );

        // Four orbiting luminous glass lanterns gliding low over the wet tiles.
        let lanterns = [
            (0xffad42, 0.22),
            (0x32e8dc, 0.20),
            (0xff4f7b, 0.22),
            (0xffe49c, 0.18),
        ]
        .map(|(hex, radius)| {
            scene.add(Mesh::new(
                SphereGeometry::new(radius, 28),
                StandardMaterial::dielectric_hex(hex, 0.15).with_emissive(1.85),
            ))
        });

        let mut built = Self {
            scene,
            floor,
            base_floor,
            detail_tex,
            lanterns,
            ssr: true,
            temporal: true,
            wetness: DEFAULT_WETNESS,
            roughness: DEFAULT_ROUGHNESS,
            normal_scale: DEFAULT_NORMAL_SCALE,
            orbit: true,
            phase: 0.35,
        };
        built.sync_floor();
        built.sync_lanterns();
        built
    }

    fn sync_floor(&mut self) {
        let mut mat = self
            .base_floor
            .with_roughness(self.roughness)
            .with_normal_scale(self.normal_scale)
            .with_wetness(self.wetness);
        if self.normal_scale > 0.0 {
            let detail_strength = (self.normal_scale * 0.75).clamp(0.0, 1.0);
            mat = mat.with_detail_map(
                DetailMap::new(self.detail_tex)
                    .with_uv_scale(2.73, 2.73)
                    .with_albedo_strength(0.45 * detail_strength)
                    .with_normal_strength(detail_strength),
            );
        }
        if let Some(slot) = self.scene.material_mut(self.floor) {
            *slot = mat;
        }
    }

    fn sync_lanterns(&mut self) {
        let count = self.lanterns.len() as f32;
        for (i, node) in self.lanterns.into_iter().enumerate() {
            let angle = self.phase + TAU * i as f32 / count;
            let bob = 0.14 * (angle * 2.0).sin();
            let pos = ORBIT_CENTER + Vec3::new(angle.cos() * ORBIT_RADIUS, bob, angle.sin() * 1.35);
            if let Some(transform) = self.scene.transform_mut(node) {
                *transform = Transform::from_translation(pos);
            }
        }
    }
}

impl FeatureScene for WetReflections {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if self.orbit && dt > 0.0 && dt.is_finite() {
            self.phase = (self.phase + dt * ORBIT_RATE).rem_euclid(TAU);
            self.sync_lanterns();
        }
    }

    fn is_animating(&self) -> bool {
        self.orbit
    }

    fn anti_aliasing(&self) -> Option<AntiAliasing> {
        Some(AntiAliasing::Taa)
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn ssr(&self) -> Option<FeatureSsr> {
        self.ssr.then_some(FeatureSsr {
            intensity: 1.35,
            max_distance: 22.0,
            max_roughness: 0.76,
            temporal: self.temporal,
        })
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::toggle("ssr", "Stochastic SSR", self.ssr)
                .with_hint("1-spp GGX importance-sampled Hi-Z rays over normal & roughness maps"),
            Control::toggle("temporal", "Temporal filter", self.temporal)
                .with_hint("Reprojects & variance-clamps rough reflection history across frames"),
            Control::slider(
                "wetness",
                "Floor wetness",
                self.wetness,
                WETNESS_RANGE.0,
                WETNESS_RANGE.1,
            ),
            Control::slider(
                "roughness",
                "Stone roughness",
                self.roughness,
                ROUGHNESS_RANGE.0,
                ROUGHNESS_RANGE.1,
            ),
            Control::slider(
                "normal-scale",
                "Normal relief",
                self.normal_scale,
                NORMAL_RANGE.0,
                NORMAL_RANGE.1,
            ),
            Control::toggle("orbit", "Orbit lanterns", self.orbit)
                .with_hint("Off lets the viewport rest at 0% GPU"),
            Control::action("reset", "Reset"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("ssr", ControlInput::Toggle(on)) => {
                self.ssr = on;
                return;
            }
            ("temporal", ControlInput::Toggle(on)) => {
                self.temporal = on;
                return;
            }
            ("wetness", ControlInput::Slider(v)) if v.is_finite() => {
                self.wetness = v.clamp(WETNESS_RANGE.0, WETNESS_RANGE.1);
            }
            ("roughness", ControlInput::Slider(v)) if v.is_finite() => {
                self.roughness = v.clamp(ROUGHNESS_RANGE.0, ROUGHNESS_RANGE.1);
            }
            ("normal-scale", ControlInput::Slider(v)) if v.is_finite() => {
                self.normal_scale = v.clamp(NORMAL_RANGE.0, NORMAL_RANGE.1);
            }
            ("orbit", ControlInput::Toggle(on)) => {
                self.orbit = on;
                return;
            }
            ("reset", ControlInput::Action) => {
                *self = Self::new();
                return;
            }
            _ => return,
        }
        self.sync_floor();
    }

    fn readouts(&self) -> Vec<Readout> {
        let mode = match (self.ssr, self.temporal) {
            (false, _) => "Off (IBL only)",
            (true, true) => "GGX + Temporal",
            (true, false) => "GGX 1-spp",
        };
        vec![
            Readout::new("SSR mode", mode),
            Readout::new("Wetness", format!("{:.0}%", self.wetness * 100.0)),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn floor_material(scene: &WetReflections) -> StandardMaterial {
        scene
            .scene()
            .meshes()
            .iter()
            .find(|mesh| mesh.node == scene.floor)
            .map(|mesh| mesh.material)
            .expect("floor mesh")
    }

    #[test]
    fn controls_drive_ssr_settings_and_wet_floor_material() {
        let mut scene = WetReflections::new();
        assert_eq!(
            scene.ssr(),
            Some(FeatureSsr {
                intensity: 1.35,
                max_distance: 22.0,
                max_roughness: 0.76,
                temporal: true,
            })
        );
        let initial = floor_material(&scene);
        assert!((initial.wetness - DEFAULT_WETNESS).abs() < 1e-6);
        assert!(initial.detail_map.is_some());

        scene.apply("temporal", ControlInput::Toggle(false));
        assert_eq!(scene.ssr().map(|s| s.temporal), Some(false));

        scene.apply("ssr", ControlInput::Toggle(false));
        assert_eq!(scene.ssr(), None);

        scene.apply("wetness", ControlInput::Slider(0.25));
        scene.apply("roughness", ControlInput::Slider(0.80));
        scene.apply("normal-scale", ControlInput::Slider(0.0));
        scene.apply("wetness", ControlInput::Slider(f32::NAN));
        let updated = floor_material(&scene);
        assert!((updated.wetness - 0.25).abs() < 1e-6);
        assert!((updated.roughness - 0.80).abs() < 1e-6);
        assert!(updated.normal_scale.abs() < 1e-6);
        assert!(updated.detail_map.is_none());

        scene.apply("reset", ControlInput::Action);
        assert_eq!(scene.controls(), WetReflections::new().controls());
        assert_eq!(floor_material(&scene), initial);
    }

    #[test]
    fn lanterns_orbit_and_settle_cleanly_when_paused() {
        let mut scene = WetReflections::new();
        let pos = |s: &WetReflections| s.scene.world_matrix(s.lanterns[0]).w_axis.truncate();
        let start = pos(&scene);
        assert!(scene.is_animating());
        scene.step(0.6);
        let moved = pos(&scene);
        assert!(moved.distance(start) > 0.2);

        for bad_dt in [f32::NAN, f32::INFINITY, -0.5] {
            scene.step(bad_dt);
        }
        assert_eq!(pos(&scene), moved);

        scene.apply("orbit", ControlInput::Toggle(false));
        assert!(!scene.is_animating());
        scene.step(0.6);
        assert_eq!(pos(&scene), moved);
    }
}
