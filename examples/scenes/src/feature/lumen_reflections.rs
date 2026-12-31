//! Feature scene `lumen-reflections`: obsidian-and-brushed-brass architectural gallery showcasing
//! hybrid Screen-Space + World-Space SDF + Surface Radiance Cache specular reflections
//! (`SdfReflectionsConfig` + `SurfaceCacheVolume`).
//!
//! Vivid stained-glass / neon arches and sunlit travertine pillars are placed **behind the camera**
//! (`Z = +9.2..+11.5 m`) and **in a soaring clerestory vault above the view frustum**
//! (`Y = 5.1..8.3 m`). In `SSR Only` mode, screen-space rays miss off the top/edges of the
//! viewport or point backward toward the camera (`r.z > 0`), leaving the obsidian floor, dark
//! glass monoliths, and chrome/brass spheres dark; in `Hybrid SSR + SDF` mode, sphere-traced
//! world-space SDF rays seamlessly reflect the entire 360° off-screen architecture.

mod textures;

use std::f32::consts::TAU;

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, CapsuleGeometry, CylinderGeometry, DirectionalLight,
    HemisphereLight, Mesh, NodeId, PlaneGeometry, PointLight, Scene, SphereGeometry,
    StandardMaterial, SurfaceCacheConfig, Transform,
};

use self::textures::{brushed_brass_maps, fluted_travertine_maps, obsidian_floor_maps};
use super::{
    AntiAliasing, Control, ControlInput, FeatureInfo, FeatureScene, FeatureSdfReflections,
    FeatureSsr, FeatureToneMapping, Readout,
};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x070a11;
const FLOOR_SIZE: (f32, f32) = (17.0, 22.0);
const MOTION_RATE: f32 = 0.55;

const REFLECTION_MODES: &[&str] = &["Off", "SSR Only", "Hybrid SSR + SDF"];
const MODE_SSR_ONLY: usize = 1;
const MODE_HYBRID: usize = 2;

const ROUGHNESS_RANGE: (f32, f32) = (0.02, 0.58);
const EMISSIVE_RANGE: (f32, f32) = (0.5, 6.0);

const DEFAULT_FLOOR_ROUGHNESS: f32 = 0.045;
const DEFAULT_EMISSIVE_INTENSITY: f32 = 3.4;

const ARCH_PALETTE: [(u32, f32); 3] = [
    (0x18f0dc, 1.00), // Electric Cyan-Sapphire
    (0xffa424, 1.15), // Radiant Amber-Gold
    (0xff337a, 1.05), // Vivid Crimson-Rose
];

#[derive(Clone, Copy, Debug)]
struct EmitterEntry {
    node: NodeId,
    hex: u32,
    weight: f32,
}

#[derive(Clone, Copy, Debug)]
struct MovingArchBeacon {
    node: NodeId,
    base: Vec3,
    amp: Vec3,
    freq: f32,
    phase_offset: f32,
}

/// Obsidian-and-brushed-brass architectural gallery reflecting off-screen stained-glass arches and
/// sunlit colonnade pillars via Hybrid SSR + World-Space SDF Reflections.
#[derive(Clone, Debug)]
pub struct LumenReflections {
    scene: Scene,
    floor_node: NodeId,
    base_floor_mat: StandardMaterial,
    emitters: Vec<EmitterEntry>,
    beacons: Vec<MovingArchBeacon>,
    rear_light_indices: [usize; 3],
    reflection_mode: usize,
    floor_roughness: f32,
    arch_motion: bool,
    emissive_intensity: f32,
    phase: f32,
}

impl Default for LumenReflections {
    fn default() -> Self {
        Self::new()
    }
}

impl LumenReflections {
    /// Registry description of this feature scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "lumen-reflections",
        title: "Lumen SDF Reflections",
        summary: "An obsidian-and-brushed-brass gallery whose mirror floor, dark smoked-glass \
                  monoliths, and graduated chrome-to-bronze spheres reflect vivid stained-glass \
                  arches and sunlit pillars standing behind the camera and high above the frustum \
                  via a 64×32×64 World-Space SDF & Surface Radiance Cache.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 0.90, -1.65),
            yaw: 0.03,
            pitch: 0.195,
            distance: 7.15,
            fov_y: 0.58,
        },
    };

    /// Builds the gallery in `Hybrid SSR + SDF` mode with off-screen stained-glass arches active.
    pub fn new() -> Self {
        let cache_cfg = SurfaceCacheConfig::new()
            .with_grid_dims([64, 32, 64])
            .with_bounds(Vec3::new(-9.2, -0.6, -12.4), Vec3::new(9.2, 8.8, 11.4))
            .with_auto_bounds(false)
            .with_bounce_intensity(0.75);

        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_surface_cache(cache_cfg)
            .with_ambient_light(AmbientLight::new(0x1b2638, 0.11))
            .with_hemisphere_light(HemisphereLight::new(0x3a5682, 0x120e0b, 0.18))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(-0.38, 0.56, -0.74), 1.95)
                    .with_color_hex(0xffe2b6)
                    .with_cast_shadow(true),
            );
        scene.studio_fill_intensity = 0.18;
        scene.environment_intensity = 0.20;

        let (floor_alb, floor_nrm, floor_rgh) = obsidian_floor_maps();
        let floor_alb_id = scene.add_texture(floor_alb);
        let floor_nrm_id = scene.add_texture(floor_nrm);
        let floor_rgh_id = scene.add_texture(floor_rgh);

        let (brass_alb, brass_nrm) = brushed_brass_maps();
        let brass_alb_id = scene.add_texture(brass_alb);
        let brass_nrm_id = scene.add_texture(brass_nrm);

        let (stone_alb, stone_nrm) = fluted_travertine_maps();
        let stone_alb_id = scene.add_texture(stone_alb);
        let stone_nrm_id = scene.add_texture(stone_nrm);

        // Smoked metallic-mineral obsidian floor so Fresnel reflection reads vividly across the
        // entire gallery while preserving rich veined stone texture.
        let base_floor_mat =
            StandardMaterial::new([0.46, 0.49, 0.55], 0.62, DEFAULT_FLOOR_ROUGHNESS)
                .with_albedo_map(floor_alb_id)
                .with_normal_map(floor_nrm_id)
                .with_roughness_map(floor_rgh_id)
                .with_normal_scale(0.32)
                .with_uv_scale(FLOOR_SIZE.0 / 3.2, FLOOR_SIZE.1 / 3.2)
                .with_clearcoat(0.55, 0.04)
                .with_rim(0.0);

        let floor_node = scene.add(
            Mesh::new(
                PlaneGeometry::new(FLOOR_SIZE.0, FLOOR_SIZE.1),
                base_floor_mat,
            )
            .with_name("Obsidian gallery floor")
            .with_xyz(0.0, 0.0, 1.8),
        );

        let brass_trim = StandardMaterial::metal_hex(0xe8bc6a, 0.22)
            .with_albedo_map(brass_alb_id)
            .with_normal_map(brass_nrm_id)
            .with_normal_scale(0.45);
        let dark_obsidian_stone = StandardMaterial::dielectric_hex(0x131720, 0.52);
        let sunlit_travertine = StandardMaterial::dielectric_hex(0xefe3ce, 0.44)
            .with_albedo_map(stone_alb_id)
            .with_normal_map(stone_nrm_id)
            .with_normal_scale(0.75)
            .with_uv_scale(1.0, 2.5);

        // Low gallery perimeter curbing & rear backdrop wall behind monoliths (`Z = -5.6`).
        scene.add(
            Mesh::new(BoxGeometry::new(14.6, 0.42, 0.55), dark_obsidian_stone)
                .with_xyz(0.0, 0.21, -5.35),
        );
        scene.add(
            Mesh::new(BoxGeometry::new(14.6, 0.08, 0.16), brass_trim).with_xyz(0.0, 0.44, -5.12),
        );
        for side_x in [-7.1, 7.1] {
            scene.add(
                Mesh::new(BoxGeometry::new(0.48, 0.46, 18.0), dark_obsidian_stone)
                    .with_xyz(side_x, 0.23, 1.5),
            );
        }

        // Three tall smoked obsidian-glass monoliths (`Z = -3.95`), tilted slightly upward and
        // inward so their front faces act as dramatic vertical mirrors of the off-screen rear
        // stained-glass arches and sunlit colonnade behind the camera.
        let smoked_mirror = StandardMaterial::new([0.44, 0.48, 0.56], 0.88, 0.035)
            .with_clearcoat(0.85, 0.025)
            .with_rim(0.0);
        for (mx, yaw, name) in [
            (-3.15, 0.19, "Left obsidian monolith"),
            (0.0, 0.0, "Center obsidian monolith"),
            (3.15, -0.19, "Right obsidian monolith"),
        ] {
            let rot_y = Quat::from_rotation_y(yaw);
            let tilt = rot_y * Quat::from_rotation_x(-0.085);
            scene.add(
                Mesh::new(BoxGeometry::new(1.88, 0.24, 0.82), dark_obsidian_stone)
                    .with_position(Vec3::new(mx, 0.12, -3.95))
                    .with_rotation(rot_y),
            );
            scene.add(
                Mesh::new(BoxGeometry::new(1.76, 0.08, 0.70), brass_trim)
                    .with_position(Vec3::new(mx, 0.28, -3.95))
                    .with_rotation(rot_y),
            );
            scene.add(
                Mesh::new(BoxGeometry::new(1.62, 2.88, 0.22), smoked_mirror)
                    .with_name(name)
                    .with_position(Vec3::new(mx, 1.74, -3.95))
                    .with_rotation(tilt),
            );
            // Brushed-brass crown bar capping each monolith.
            scene.add(
                Mesh::new(BoxGeometry::new(1.70, 0.10, 0.28), brass_trim)
                    .with_position(Vec3::new(mx, 3.20, -4.07))
                    .with_rotation(tilt),
            );
        }

        // Four graduated metallic spheres across the gallery center (`Z = -1.45`) demonstrating
        // roughness-driven cone broadening from razor-sharp chrome to wide satin bronze.
        let spheres = [
            (-2.55, 0xf2f6fc, 0.025, "Mirror chrome sphere"),
            (-0.85, 0xf7c86a, 0.115, "Polished gold sphere"),
            (0.85, 0xd8dfe8, 0.245, "Satin titanium sphere"),
            (2.55, 0xd48756, 0.395, "Brushed bronze sphere"),
        ];
        for (sx, hex, rough, label) in spheres {
            scene.add(
                Mesh::new(
                    CylinderGeometry::new(0.46, 0.54, 0.44, 32),
                    dark_obsidian_stone,
                )
                .with_xyz(sx, 0.22, -1.45),
            );
            scene.add(
                Mesh::new(CylinderGeometry::new(0.49, 0.49, 0.07, 32), brass_trim)
                    .with_xyz(sx, 0.46, -1.45),
            );
            scene.add(
                Mesh::new(
                    SphereGeometry::new(0.56, 48),
                    StandardMaterial::metal_hex(hex, rough).with_rim(0.0),
                )
                .with_name(label)
                .with_xyz(sx, 1.05, -1.45),
            );
        }

        // Two small low on-screen warm brass floor sconces (`Z = -2.65`) so SSR-Only visibly
        // reflects small on-screen fixtures locally while dropping out on all off-screen arches.
        let mut emitters = Vec::new();
        for sx in [-1.72, 1.72] {
            scene.add(
                Mesh::new(CylinderGeometry::new(0.18, 0.22, 0.14, 20), brass_trim)
                    .with_xyz(sx, 0.07, -2.65),
            );
            let node = scene.add(
                Mesh::new(
                    CapsuleGeometry::new(0.09, 0.26, 10, 20),
                    StandardMaterial::emissive_hex(0xffb85c, 1.6),
                )
                .with_xyz(sx, 0.30, -2.65),
            );
            emitters.push(EmitterEntry {
                node,
                hex: 0xffb85c,
                weight: 0.48,
            });
        }

        // =========================================================================================
        // OFF-SCREEN REGION 1: Rear Stained-Glass / Neon Arches & Sunlit Colonnade BEHIND Camera
        // (`Z = +8.8 .. +10.7 m`, completely behind the camera eye at `Z ≈ +5.7 m`).
        // Reflected vividly on the 3 dark-glass monoliths and all 4 chrome/gold/bronze spheres!
        // =========================================================================================
        for px in [-5.2, -1.85, 1.85, 5.2] {
            scene.add(
                Mesh::new(BoxGeometry::new(0.96, 0.45, 0.96), brass_trim)
                    .with_xyz(px, 0.225, 10.45),
            );
            scene.add(
                Mesh::new(
                    CylinderGeometry::new(0.38, 0.42, 5.8, 24),
                    sunlit_travertine,
                )
                .with_name("Off-screen sunlit rear pillar")
                .with_xyz(px, 3.35, 10.45),
            );
            scene.add(
                Mesh::new(BoxGeometry::new(1.02, 0.38, 1.02), brass_trim).with_xyz(px, 6.42, 10.45),
            );
        }
        scene.add(
            Mesh::new(BoxGeometry::new(12.2, 0.55, 0.88), sunlit_travertine)
                .with_xyz(0.0, 6.88, 10.45),
        );

        let mut beacons = Vec::new();
        let rear_arches = [
            (-3.42, 8.95, ARCH_PALETTE[0], 0.0),
            (0.0, 9.15, ARCH_PALETTE[1], 2.1),
            (3.42, 8.95, ARCH_PALETTE[2], 4.2),
        ];
        let mut rear_light_indices = [0_usize; 3];
        for (idx, (ax, az, (hex, weight), phase_off)) in rear_arches.into_iter().enumerate() {
            let mat = StandardMaterial::emissive_hex(hex, DEFAULT_EMISSIVE_INTENSITY * weight);
            // Twin vertical luminous stained-glass jambs + crowned arch lintel standing cleanly in
            // front of the sunlit travertine colonnade.
            for side in [-0.90, 0.90] {
                let jamb = scene.add(
                    Mesh::new(CapsuleGeometry::new(0.24, 4.1, 10, 20), mat).with_xyz(
                        ax + side,
                        2.50,
                        az,
                    ),
                );
                emitters.push(EmitterEntry {
                    node: jamb,
                    hex,
                    weight,
                });
            }
            let crown = scene
                .add(Mesh::new(BoxGeometry::new(2.24, 0.56, 0.48), mat).with_xyz(ax, 4.86, az));
            emitters.push(EmitterEntry {
                node: crown,
                hex,
                weight: weight * 1.1,
            });
            // Glowing stained-glass rose core gliding gently inside the off-screen rear arch.
            let core_base = Vec3::new(ax, 2.75, az - 0.15);
            let core =
                scene.add(Mesh::new(SphereGeometry::new(0.50, 24), mat).with_position(core_base));
            emitters.push(EmitterEntry {
                node: core,
                hex,
                weight: weight * 1.2,
            });
            beacons.push(MovingArchBeacon {
                node: core,
                base: core_base,
                amp: Vec3::new(0.32, 0.72, 0.0),
                freq: 1.0,
                phase_offset: phase_off,
            });

            let light_idx = scene.point_lights().len();
            scene.add_point_light(PointLight::new(
                Vec3::new(ax, 3.2, az - 1.0),
                hex,
                1.8,
                11.0,
            ));
            rear_light_indices[idx] = light_idx;
        }

        // =========================================================================================
        // OFF-SCREEN REGION 2: High Clerestory Stained-Glass Rose Arcade ABOVE View Frustum
        // (`Z = -9.6 .. -11.6 m`, `Y = 4.05 .. 7.10 m` — 100% above the top edge of the camera
        // frustum `Y_top = 3.82 m` at `Z = -10.6 m`, while its virtual floor mirror image projects
        // across `y = 75% .. 99%` of the foreground obsidian floor!).
        // =========================================================================================
        for px in [-6.1, -3.1, 0.0, 3.1, 6.1] {
            scene.add(
                Mesh::new(
                    CylinderGeometry::new(0.36, 0.40, 3.2, 24),
                    sunlit_travertine,
                )
                .with_xyz(px, 6.25, -11.35),
            );
        }
        scene.add(
            Mesh::new(BoxGeometry::new(13.4, 0.52, 0.86), sunlit_travertine)
                .with_xyz(0.0, 8.05, -11.35),
        );

        let clerestory_arches = [
            (-4.55, -10.35, ARCH_PALETTE[0], 0.5),
            (-1.55, -10.55, ARCH_PALETTE[1], 1.9),
            (1.55, -10.55, ARCH_PALETTE[2], 3.3),
            (4.55, -10.35, ARCH_PALETTE[0], 4.7),
        ];
        for (vx, vz, (hex, weight), phase_off) in clerestory_arches {
            let mat =
                StandardMaterial::emissive_hex(hex, DEFAULT_EMISSIVE_INTENSITY * weight * 1.22);
            for side in [-0.95, 0.95] {
                let jamb = scene.add(
                    Mesh::new(CapsuleGeometry::new(0.26, 2.05, 10, 20), mat).with_xyz(
                        vx + side,
                        5.90,
                        vz,
                    ),
                );
                emitters.push(EmitterEntry {
                    node: jamb,
                    hex,
                    weight: weight * 1.22,
                });
            }
            let lintel = scene
                .add(Mesh::new(BoxGeometry::new(2.36, 0.52, 0.58), mat).with_xyz(vx, 7.12, vz));
            emitters.push(EmitterEntry {
                node: lintel,
                hex,
                weight: weight * 1.28,
            });
            let sill = scene.add(Mesh::new(BoxGeometry::new(2.24, 0.42, 0.95), mat).with_xyz(
                vx,
                4.86,
                vz + 0.15,
            ));
            emitters.push(EmitterEntry {
                node: sill,
                hex,
                weight: weight * 1.18,
            });

            // Animated luminous lantern gliding inside each high off-screen clerestory arch.
            let orb_base = Vec3::new(vx, 5.95, vz + 0.15);
            let orb =
                scene.add(Mesh::new(SphereGeometry::new(0.52, 24), mat).with_position(orb_base));
            emitters.push(EmitterEntry {
                node: orb,
                hex,
                weight: weight * 1.35,
            });
            beacons.push(MovingArchBeacon {
                node: orb,
                base: orb_base,
                amp: Vec3::new(0.36, 0.42, 0.35),
                freq: 1.0,
                phase_offset: phase_off,
            });
        }

        let mut built = Self {
            scene,
            floor_node,
            base_floor_mat,
            emitters,
            beacons,
            rear_light_indices,
            reflection_mode: MODE_HYBRID,
            floor_roughness: DEFAULT_FLOOR_ROUGHNESS,
            arch_motion: true,
            emissive_intensity: DEFAULT_EMISSIVE_INTENSITY,
            phase: 0.4,
        };
        built.sync_floor();
        built.sync_emissive();
        built.sync_beacons();
        built
    }

    fn sync_floor(&mut self) {
        if let Some(mat) = self.scene.material_mut(self.floor_node) {
            let clearcoat = (1.0 - (self.floor_roughness - 0.04) * 2.2).clamp(0.0, 0.55);
            *mat = self
                .base_floor_mat
                .with_roughness(self.floor_roughness)
                .with_clearcoat(clearcoat, (self.floor_roughness * 0.85).clamp(0.03, 0.5));
        }
    }

    fn sync_emissive(&mut self) {
        for entry in &self.emitters {
            if let Some(mat) = self.scene.material_mut(entry.node) {
                *mat = StandardMaterial::emissive_hex(
                    entry.hex,
                    self.emissive_intensity * entry.weight,
                );
            }
        }
        let scale = (self.emissive_intensity / DEFAULT_EMISSIVE_INTENSITY).clamp(0.1, 3.0);
        for &li in &self.rear_light_indices {
            if let Some(light) = self.scene.point_lights_mut().get_mut(li) {
                light.intensity = 1.8 * scale;
            }
        }
    }

    fn sync_beacons(&mut self) {
        for b in &self.beacons {
            let t = self.phase * b.freq + b.phase_offset;
            let offset = Vec3::new(
                b.amp.x * t.sin(),
                b.amp.y * (t * 0.85).cos(),
                b.amp.z * t.cos(),
            );
            if let Some(tr) = self.scene.transform_mut(b.node) {
                *tr = Transform::from_translation(b.base + offset);
            }
        }
    }
}

impl FeatureScene for LumenReflections {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if self.arch_motion && dt > 0.0 && dt.is_finite() {
            self.phase = (self.phase + dt * MOTION_RATE).rem_euclid(TAU);
            self.sync_beacons();
        }
    }

    fn is_animating(&self) -> bool {
        self.arch_motion
    }

    fn anti_aliasing(&self) -> Option<AntiAliasing> {
        Some(AntiAliasing::Taa)
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn ssr(&self) -> Option<FeatureSsr> {
        let on = matches!(self.reflection_mode, MODE_SSR_ONLY | MODE_HYBRID);
        Some(FeatureSsr {
            intensity: if on { 1.0 } else { 0.0 },
            max_distance: 16.0,
            max_roughness: 0.65,
            temporal: true,
        })
    }

    fn sdf_reflections(&self) -> Option<FeatureSdfReflections> {
        let on = self.reflection_mode == MODE_HYBRID;
        Some(FeatureSdfReflections {
            enabled: on,
            intensity: 1.15,
            max_distance: 28.0,
            max_steps: 56,
            roughness_cutoff: 0.68,
            sky_fallback: 0.85,
        })
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::choice(
                "reflection-mode",
                "Reflection Mode",
                REFLECTION_MODES,
                self.reflection_mode,
            )
            .with_hint("Compare SSR off-screen dropout against Hybrid SSR + World-Space SDF"),
            Control::slider(
                "floor-roughness",
                "Floor Roughness",
                self.floor_roughness,
                ROUGHNESS_RANGE.0,
                ROUGHNESS_RANGE.1,
            ),
            Control::toggle("arch-motion", "Off-Screen Arch Motion", self.arch_motion)
                .with_hint("Glides off-screen stained-glass beacons; off rests at 0% GPU"),
            Control::slider(
                "emissive-intensity",
                "Emissive Intensity",
                self.emissive_intensity,
                EMISSIVE_RANGE.0,
                EMISSIVE_RANGE.1,
            ),
            Control::action("reset", "Reset"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("reflection-mode", ControlInput::Choice(idx)) if idx < REFLECTION_MODES.len() => {
                self.reflection_mode = idx;
            }
            ("floor-roughness", ControlInput::Slider(v)) if v.is_finite() => {
                self.floor_roughness = v.clamp(ROUGHNESS_RANGE.0, ROUGHNESS_RANGE.1);
                self.sync_floor();
            }
            ("arch-motion", ControlInput::Toggle(on)) => {
                self.arch_motion = on;
            }
            ("emissive-intensity", ControlInput::Slider(v)) if v.is_finite() => {
                self.emissive_intensity = v.clamp(EMISSIVE_RANGE.0, EMISSIVE_RANGE.1);
                self.sync_emissive();
            }
            ("reset", ControlInput::Action) => {
                *self = Self::new();
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        let mode_badge = match self.reflection_mode {
            0 => "Off",
            MODE_SSR_ONLY => "SSR Only",
            _ => "Hybrid SDF",
        };
        vec![
            Readout::new("Reflections", mode_badge),
            Readout::new("SDF Grid", "64 × 32 × 64"),
            Readout::new("Floor Rough", format!("{:.2}", self.floor_roughness)),
            Readout::new("Arch Glow", format!("{:.1}×", self.emissive_intensity)),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lumen_reflections_controls_switch_modes_and_rest_when_motion_off() {
        let mut scene = LumenReflections::new();
        assert!(scene.is_animating());
        assert_eq!(
            scene.sdf_reflections().map(|c| c.enabled),
            Some(true),
            "default mode enables Hybrid SSR + SDF"
        );
        assert!(scene.ssr().is_some_and(|c| c.intensity > 0.0));

        // Switch to SSR Only.
        scene.apply("reflection-mode", ControlInput::Choice(MODE_SSR_ONLY));
        assert_eq!(scene.sdf_reflections().map(|c| c.enabled), Some(false));
        assert!(scene.ssr().is_some_and(|c| c.intensity > 0.0));

        // Switch to Off.
        scene.apply("reflection-mode", ControlInput::Choice(0));
        assert_eq!(scene.sdf_reflections().map(|c| c.enabled), Some(false));
        assert_eq!(scene.ssr().map(|c| c.intensity), Some(0.0));

        // Floor roughness & emissive intensity sliders clamp safely.
        scene.apply("floor-roughness", ControlInput::Slider(0.32));
        assert!((scene.floor_roughness - 0.32).abs() < 1e-5);
        scene.apply("emissive-intensity", ControlInput::Slider(4.8));
        assert!((scene.emissive_intensity - 4.8).abs() < 1e-5);

        // Motion toggle lets host rest when disabled.
        let p0 = scene
            .scene
            .world_matrix(scene.beacons[0].node)
            .w_axis
            .truncate();
        scene.step(0.6);
        let p1 = scene
            .scene
            .world_matrix(scene.beacons[0].node)
            .w_axis
            .truncate();
        assert!(p1.distance(p0) > 0.05);

        scene.apply("arch-motion", ControlInput::Toggle(false));
        assert!(!scene.is_animating());
        scene.step(0.6);
        let p2 = scene
            .scene
            .world_matrix(scene.beacons[0].node)
            .w_axis
            .truncate();
        assert_eq!(p1, p2);
    }
}
