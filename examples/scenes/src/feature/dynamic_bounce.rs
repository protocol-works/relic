//! Feature scene `dynamic-bounce`: dark architectural vault with terracotta red brick, burnished
//! gold relief, deep teal ceramic tile, and a white Carrara marble barrel-vault ceiling where a
//! sweeping expedition searchlight bathes the room in real-time 1-bounce colored indirect GI
//! (`--features dynamic-bounce`, zero extra GPU passes).

mod textures;

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, CylinderGeometry, DirectionalLight, HemisphereLight, Mesh, NodeId,
    Scene, SphereGeometry, SpotLight, StandardMaterial, TorusGeometry, Transform,
};
#[cfg(feature = "dynamic-bounce")]
use relic_core::{DynamicBounceConfig, DynamicBounceSolver};

use super::{
    Control, ControlInput, FeatureDynamicBounce, FeatureInfo, FeatureScene, FeatureSsr, Readout,
};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x05060a;

const CORRIDOR_Z_MIN: f32 = -10.8;
const CORRIDOR_Z_MAX: f32 = 7.6;
const CORRIDOR_LEN: f32 = CORRIDOR_Z_MAX - CORRIDOR_Z_MIN;
const CORRIDOR_CENTER_Z: f32 = (CORRIDOR_Z_MIN + CORRIDOR_Z_MAX) * 0.5;
const HALF_SPAN_X: f32 = 3.20;
const WALL_HEIGHT: f32 = 3.45;
const VAULT_RISE: f32 = 1.90;

/// World-space origin of the articulated brass searchlight head.
const LAMP_ORIGIN: Vec3 = Vec3::new(0.0, 1.32, 0.55);

/// Base angular velocity (`π / 3` rad/s → `phase = 0` hits left terracotta/gold wall at `t = 0.0`,
/// `phase = π` hits right deep-teal ceramic wall at `t = 3.0`).
const BASE_SWEEP_OMEGA: f32 = PI / 3.0;

const BOUNCE_STRENGTH_RANGE: (f32, f32) = (0.0, 3.5);
const BOUNCE_RANGE_LIMITS: (f32, f32) = (3.0, 20.0);
const SWEEP_SPEED_RANGE: (f32, f32) = (0.1, 2.5);
const BEAM_INTENSITY_RANGE: (f32, f32) = (20.0, 320.0);

const DEFAULT_BOUNCE_STRENGTH: f32 = 2.45;
const DEFAULT_BOUNCE_RANGE: f32 = 14.0;
const DEFAULT_SWEEP_SPEED: f32 = 1.0;
const DEFAULT_BEAM_INTENSITY: f32 = 230.0;
const SPOT_RANGE: f32 = 18.0;
const SPOT_INNER_ANGLE: f32 = 0.28;
const SPOT_OUTER_ANGLE: f32 = 0.42;

/// Dark architectural vault showcasing real-time 1-bounce flashlight & spotlight GI.
#[derive(Clone, Debug)]
pub struct DynamicBounce {
    scene: Scene,
    spot_index: usize,
    lamp_head: Option<NodeId>,
    bounce_enabled: bool,
    bounce_strength: f32,
    bounce_range: f32,
    sweep_speed: f32,
    beam_intensity: f32,
    sweep: bool,
    phase: f32,
    #[cfg(feature = "dynamic-bounce")]
    solver: DynamicBounceSolver,
}

impl Default for DynamicBounce {
    fn default() -> Self {
        Self::new()
    }
}

impl DynamicBounce {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "dynamic-bounce",
        title: "Dynamic Bounce",
        summary: "Real-time 1-bounce virtual point light GI from a sweeping searchlight inside a \
                  dark architectural vault: terracotta red brick, burnished gold relief, and deep \
                  teal ceramic tile dynamically bathe the white Carrara marble barrel vault and \
                  central sculptures in colored indirect light with zero extra GPU passes.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 2.18, -2.85),
            yaw: 0.0,
            pitch: 0.03,
            distance: 7.15,
            fov_y: 0.78,
        },
    };

    /// Builds the vaulted corridor, procedural wall & ceiling materials, central marble receivers,
    /// and frame-0 bounce VPL state.
    pub fn new() -> Self {
        let (brick_alb, brick_nrm, brick_rgh) = textures::terracotta_brick_textures();
        let (gold_alb, gold_nrm, gold_rgh) = textures::burnished_gold_relief_textures();
        let (teal_alb, teal_nrm, teal_rgh) = textures::deep_teal_ceramic_textures();
        let (marble_alb, marble_nrm) = textures::white_marble_textures();
        let (floor_alb, floor_nrm, floor_rgh) = textures::vault_floor_stone_textures();

        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0x1b2438, 0.022))
            .with_hemisphere_light(HemisphereLight::new(0x25324c, 0x0c0a09, 0.024))
            .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0))
            .with_environment_intensity(0.02)
            .with_studio_fill_intensity(0.02);

        let t_brick_a = scene.add_texture(brick_alb);
        let t_brick_n = scene.add_texture(brick_nrm);
        let t_brick_r = scene.add_texture(brick_rgh);

        let t_gold_a = scene.add_texture(gold_alb);
        let t_gold_n = scene.add_texture(gold_nrm);
        let t_gold_r = scene.add_texture(gold_rgh);

        let t_teal_a = scene.add_texture(teal_alb);
        let t_teal_n = scene.add_texture(teal_nrm);
        let t_teal_r = scene.add_texture(teal_rgh);

        let t_marble_a = scene.add_texture(marble_alb);
        let t_marble_n = scene.add_texture(marble_nrm);

        let t_floor_a = scene.add_texture(floor_alb);
        let t_floor_n = scene.add_texture(floor_nrm);
        let t_floor_r = scene.add_texture(floor_rgh);

        let terracotta = StandardMaterial::dielectric_hex(0xf0502c, 0.78)
            .with_albedo_map(t_brick_a)
            .with_normal_map(t_brick_n)
            .with_roughness_map(t_brick_r)
            .with_uv_scale(5.5, 1.8)
            .with_rim(0.10);

        let burnished_gold = StandardMaterial::new([0.96, 0.70, 0.20], 0.78, 0.30)
            .with_albedo_map(t_gold_a)
            .with_normal_map(t_gold_n)
            .with_roughness_map(t_gold_r)
            .with_rim(0.22);

        let deep_teal = StandardMaterial::dielectric_hex(0x16c8bc, 0.22)
            .with_albedo_map(t_teal_a)
            .with_normal_map(t_teal_n)
            .with_roughness_map(t_teal_r)
            .with_clearcoat(0.45, 0.10)
            .with_uv_scale(6.0, 2.0)
            .with_rim(0.16);

        let white_marble = StandardMaterial::dielectric_hex(0xf8f6f2, 0.62)
            .with_albedo_map(t_marble_a)
            .with_normal_map(t_marble_n)
            .with_uv_scale(3.5, 1.5)
            .with_rim(0.04);

        let sculpture_marble = StandardMaterial::dielectric_hex(0xf8f6f2, 0.56)
            .with_albedo_map(t_marble_a)
            .with_normal_map(t_marble_n)
            .with_uv_scale(1.5, 1.5)
            .with_rim(0.05);

        let floor_stone = StandardMaterial::dielectric_hex(0xd8d4cc, 0.66)
            .with_albedo_map(t_floor_a)
            .with_normal_map(t_floor_n)
            .with_roughness_map(t_floor_r)
            .with_uv_scale(3.2, 8.5)
            .with_rim(0.08);

        let dark_basalt = StandardMaterial::dielectric_hex(0x232730, 0.72)
            .with_normal_map(t_floor_n)
            .with_uv_scale(2.0, 2.0)
            .with_rim(0.12);

        // Floor & plinth skirting along both walls.
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(HALF_SPAN_X * 2.0 + 1.0, 0.30, CORRIDOR_LEN),
                floor_stone,
            )
            .with_name("VaultFloor")
            .with_xyz(0.0, -0.15, CORRIDOR_CENTER_Z),
        );
        for side in [-1.0_f32, 1.0] {
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.24, 0.28, CORRIDOR_LEN), dark_basalt).with_xyz(
                    side * (HALF_SPAN_X - 0.08),
                    0.14,
                    CORRIDOR_CENTER_Z,
                ),
            );
        }

        // Left wall: Terracotta Red Brick + Burnished Gold Relief frieze panels, medallions & pilasters.
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(0.44, WALL_HEIGHT, CORRIDOR_LEN),
                terracotta,
            )
            .with_name("TerracottaBrickWall")
            .with_xyz(-(HALF_SPAN_X + 0.22), WALL_HEIGHT * 0.5, CORRIDOR_CENTER_Z),
        );
        for &pilaster_z in &[4.2_f32, 1.4, -1.4, -4.2, -7.0, -9.8] {
            scene.add_mesh(
                Mesh::new(
                    BoxGeometry::new(0.20, WALL_HEIGHT - 0.28, 0.42),
                    burnished_gold,
                )
                .with_name("GoldPilaster")
                .with_xyz(
                    -(HALF_SPAN_X - 0.08),
                    WALL_HEIGHT * 0.5 + 0.06,
                    pilaster_z,
                ),
            );
        }
        for &bay_z in &[0.0_f32, -2.8, -5.6, -8.4] {
            // Recessed gold relief frieze plaque & sun medallion centered in each terracotta bay
            // so the beam at t=0 (z = -2.8) strikes both terracotta brickwork and burnished gold relief.
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.09, 1.18, 1.24), burnished_gold)
                    .with_name("GoldReliefPanel")
                    .with_xyz(-(HALF_SPAN_X - 0.045), 2.05, bay_z),
            );
            scene.add_mesh(
                Mesh::new(
                    TorusGeometry::new(0.38, 0.055, 16, 40),
                    burnished_gold.with_roughness(0.22),
                )
                .with_name("GoldMedallionRing")
                .with_transform(
                    Transform::from_xyz(-(HALF_SPAN_X - 0.10), 2.05, bay_z)
                        .with_rotation(Quat::from_rotation_y(FRAC_PI_2)),
                ),
            );
        }

        // Right wall: Glazed Deep Teal Ceramic Tile framed by dark basalt pilasters.
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.44, WALL_HEIGHT, CORRIDOR_LEN), deep_teal)
                .with_name("DeepTealCeramicWall")
                .with_xyz(HALF_SPAN_X + 0.22, WALL_HEIGHT * 0.5, CORRIDOR_CENTER_Z),
        );
        for &pilaster_z in &[4.2_f32, 1.4, -1.4, -4.2, -7.0, -9.8] {
            scene.add_mesh(
                Mesh::new(
                    BoxGeometry::new(0.18, WALL_HEIGHT - 0.28, 0.36),
                    dark_basalt,
                )
                .with_name("TealBayPilaster")
                .with_xyz(HALF_SPAN_X - 0.07, WALL_HEIGHT * 0.5 + 0.06, pilaster_z),
            );
        }

        // White Carrara Marble cornice entablatures, 9-stave barrel vault ceiling, and 6 transverse ribs.
        for side in [-1.0_f32, 1.0] {
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.30, 0.22, CORRIDOR_LEN), white_marble)
                    .with_name("MarbleCornice")
                    .with_xyz(
                        side * (HALF_SPAN_X - 0.10),
                        WALL_HEIGHT + 0.05,
                        CORRIDOR_CENTER_Z,
                    ),
            );
        }
        let staves = 9_usize;
        for i in 0..staves {
            let alpha = PI * (i as f32 + 0.5) / (staves as f32);
            let vx = (HALF_SPAN_X + 0.08) * alpha.cos();
            let vy = WALL_HEIGHT + (VAULT_RISE + 0.08) * alpha.sin();
            let tangent = Vec3::new(
                -(HALF_SPAN_X + 0.08) * alpha.sin(),
                (VAULT_RISE + 0.08) * alpha.cos(),
                0.0,
            )
            .normalize_or(Vec3::X);
            let tilt = tangent.y.atan2(tangent.x);
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(1.24, 0.26, CORRIDOR_LEN), white_marble)
                    .with_name("WhiteMarbleVault")
                    .with_transform(
                        Transform::from_xyz(vx, vy, CORRIDOR_CENTER_Z)
                            .with_rotation(Quat::from_rotation_z(tilt)),
                    ),
            );
            for &rib_z in &[4.2_f32, 1.4, -1.4, -4.2, -7.0, -9.8] {
                let rx = (HALF_SPAN_X - 0.14) * alpha.cos();
                let ry = WALL_HEIGHT + (VAULT_RISE - 0.14) * alpha.sin();
                scene.add_mesh(
                    Mesh::new(BoxGeometry::new(1.06, 0.18, 0.32), sculpture_marble)
                        .with_name("MarbleVaultRib")
                        .with_transform(
                            Transform::from_xyz(rx, ry, rib_z)
                                .with_rotation(Quat::from_rotation_z(tilt)),
                        ),
                );
            }
        }

        // Far apse wall (z = CORRIDOR_Z_MIN) and rear wall behind camera (z = CORRIDOR_Z_MAX).
        let end_wall_h = WALL_HEIGHT + VAULT_RISE + 0.6;
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(HALF_SPAN_X * 2.0 + 1.0, end_wall_h, 0.5),
                white_marble,
            )
            .with_name("FarApseWall")
            .with_xyz(0.0, end_wall_h * 0.5, CORRIDOR_Z_MIN + 0.2),
        );
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(2.2, 3.2, 0.16), burnished_gold)
                .with_name("ApseGoldPortal")
                .with_xyz(0.0, 1.6, CORRIDOR_Z_MIN + 0.48),
        );
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(HALF_SPAN_X * 2.0 + 1.0, end_wall_h, 0.5),
                dark_basalt,
            )
            .with_name("RearVaultWall")
            .with_xyz(0.0, end_wall_h * 0.5, CORRIDOR_Z_MAX - 0.2),
        );

        // Central White Carrara Marble sculptures along the corridor centerline: untouched by the
        // direct spotlight cone at t=0 and t=3, so their directional shading comes purely from the
        // 1-bounce colored VPL!
        add_marble_pedestal_sculpture(&mut scene, -3.05, 0.56, sculpture_marble, dark_basalt);
        add_marble_pedestal_sculpture(&mut scene, -6.55, 0.46, sculpture_marble, dark_basalt);

        // Articulated brass & obsidian expedition searchlight tripod at LAMP_ORIGIN.
        scene.add_mesh(
            Mesh::new(
                CylinderGeometry::new(0.045, 0.18, 1.18, 20),
                dark_basalt.with_metallic(0.4).with_roughness(0.35),
            )
            .with_name("SearchlightTripod")
            .with_xyz(LAMP_ORIGIN.x, 0.59, LAMP_ORIGIN.z),
        );
        let lamp_group =
            scene.add_group("SearchlightHead", Transform::from_translation(LAMP_ORIGIN));
        scene.add_mesh_to(
            lamp_group,
            Mesh::new(
                CylinderGeometry::new(0.14, 0.11, 0.34, 24),
                StandardMaterial::metal_hex(0xd8a24a, 0.26),
            )
            .with_cast_shadow(false)
            .with_pickable(false)
            .with_transform(Transform::IDENTITY.with_rotation(Quat::from_rotation_x(FRAC_PI_2))),
        );
        scene.add_mesh_to(
            lamp_group,
            Mesh::new(
                SphereGeometry::new(0.10, 20),
                StandardMaterial::emissive_hex(0xfff3dc, 3.2),
            )
            .with_cast_shadow(false)
            .with_pickable(false)
            .with_xyz(0.0, 0.0, -0.15),
        );

        let spot_index = scene.add_spot_light(
            SpotLight::look_at(
                LAMP_ORIGIN,
                Vec3::new(-HALF_SPAN_X, 2.05, -2.8),
                0xfff6e8,
                DEFAULT_BEAM_INTENSITY,
                SPOT_RANGE,
                SPOT_OUTER_ANGLE,
            )
            .with_angles(SPOT_INNER_ANGLE, SPOT_OUTER_ANGLE)
            .with_cast_shadow(true),
        );

        #[cfg(feature = "dynamic-bounce")]
        let solver = DynamicBounceSolver::with_config(
            DynamicBounceConfig::new()
                .with_enabled(true)
                .with_rays_per_light(5)
                .with_bounce_strength(DEFAULT_BOUNCE_STRENGTH)
                .with_bounce_range(DEFAULT_BOUNCE_RANGE)
                .with_normal_offset(0.24)
                .with_min_hit_distance(0.36)
                .with_temporal_damping(16.0),
        );

        let mut demo = Self {
            scene,
            spot_index,
            lamp_head: Some(lamp_group),
            bounce_enabled: true,
            bounce_strength: DEFAULT_BOUNCE_STRENGTH,
            bounce_range: DEFAULT_BOUNCE_RANGE,
            sweep_speed: DEFAULT_SWEEP_SPEED,
            beam_intensity: DEFAULT_BEAM_INTENSITY,
            sweep: true,
            phase: 0.0,
            #[cfg(feature = "dynamic-bounce")]
            solver,
        };
        demo.sync_beam_and_bounce(0.0);
        demo
    }

    /// World-space point the searchlight aims at for the current `phase`.
    ///
    /// * `t = 0.0` (`phase = 0`): `(-3.20, 2.05, -2.80)` — left terracotta red brick & gold relief!
    /// * `t = 1.5` (`phase = π/2`): `(0.0, 4.95, -4.40)` — upper white Carrara marble barrel vault!
    /// * `t = 3.0` (`phase = π`): `(+3.20, 2.05, -2.80)` — right glazed deep teal ceramic tile!
    /// * `t = 4.5` (`phase = 3π/2`): `(0.0, 0.85, -4.40)` — midground aisle & lower masonry!
    fn beam_target(&self) -> Vec3 {
        let s = self.phase.sin();
        let c = self.phase.cos();
        let x = -HALF_SPAN_X * c;
        let y = if s >= 0.0 {
            1.95 + 2.65 * s
        } else {
            1.95 + 1.15 * s
        };
        let z = -2.80 - 1.60 * s.abs();
        Vec3::new(x, y, z)
    }

    fn sync_beam_and_bounce(&mut self, dt: f32) {
        let target = self.beam_target();
        let dir = (target - LAMP_ORIGIN).normalize_or(Vec3::NEG_Z);
        if let Some(spot) = self.scene.spot_lights_mut().get_mut(self.spot_index) {
            *spot = SpotLight::new(
                LAMP_ORIGIN,
                dir,
                0xfff6e8,
                self.beam_intensity,
                SPOT_RANGE,
                SPOT_OUTER_ANGLE,
            )
            .with_angles(SPOT_INNER_ANGLE, SPOT_OUTER_ANGLE)
            .with_cast_shadow(true);
        }
        if let Some(head) = self.lamp_head
            && let Some(tf) = self.scene.transform_mut(head)
        {
            tf.rotation = Quat::from_rotation_arc(Vec3::NEG_Z, dir);
        }

        #[cfg(feature = "dynamic-bounce")]
        {
            let cfg = *self.solver.config();
            self.solver.set_config(
                cfg.with_enabled(self.bounce_enabled)
                    .with_bounce_strength(self.bounce_strength)
                    .with_bounce_range(self.bounce_range),
            );
            let _ = self.scene.step_dynamic_bounce(&mut self.solver, dt);
        }
        #[cfg(not(feature = "dynamic-bounce"))]
        {
            let _ = dt;
        }
    }
}

fn add_marble_pedestal_sculpture(
    scene: &mut Scene,
    z: f32,
    orb_radius: f32,
    marble: StandardMaterial,
    plinth_stone: StandardMaterial,
) {
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(1.04, 0.22, 1.04), plinth_stone)
            .with_name("PedestalBase")
            .with_xyz(0.0, 0.11, z),
    );
    scene.add_mesh(
        Mesh::new(CylinderGeometry::new(0.32, 0.36, 0.72, 28), marble)
            .with_name("PedestalColumn")
            .with_xyz(0.0, 0.58, z),
    );
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(0.84, 0.12, 0.84), marble)
            .with_name("PedestalCap")
            .with_xyz(0.0, 1.00, z),
    );
    scene.add_mesh(
        Mesh::new(SphereGeometry::new(orb_radius, 40), marble)
            .with_name("MarbleReceiverOrb")
            .with_xyz(0.0, 1.06 + orb_radius, z),
    );
}

impl FeatureScene for DynamicBounce {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !(dt > 0.0 && dt.is_finite()) {
            return;
        }
        if self.sweep {
            self.phase = (self.phase + dt * self.sweep_speed * BASE_SWEEP_OMEGA).rem_euclid(TAU);
        }
        if self.sweep {
            self.sync_beam_and_bounce(dt);
        }
    }

    fn is_animating(&self) -> bool {
        self.sweep
    }

    fn ssr(&self) -> Option<FeatureSsr> {
        Some(FeatureSsr {
            intensity: 0.25,
            max_distance: 8.0,
            max_roughness: 0.32,
            temporal: true,
        })
    }

    fn dynamic_bounce(&self) -> Option<FeatureDynamicBounce> {
        Some(FeatureDynamicBounce {
            enabled: self.bounce_enabled,
            bounce_strength: self.bounce_strength,
            bounce_range: self.bounce_range,
            rays_per_light: 5,
            normal_offset: 0.24,
            temporal_damping: 16.0,
        })
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::toggle("bounce-enabled", "Dynamic bounce GI", self.bounce_enabled)
                .with_hint("Off shows direct spotlight only without indirect wall bounce"),
            Control::slider(
                "bounce-strength",
                "Bounce strength",
                self.bounce_strength,
                BOUNCE_STRENGTH_RANGE.0,
                BOUNCE_STRENGTH_RANGE.1,
            ),
            Control::slider(
                "bounce-range",
                "Bounce range",
                self.bounce_range,
                BOUNCE_RANGE_LIMITS.0,
                BOUNCE_RANGE_LIMITS.1,
            ),
            Control::slider(
                "sweep-speed",
                "Sweep speed",
                self.sweep_speed,
                SWEEP_SPEED_RANGE.0,
                SWEEP_SPEED_RANGE.1,
            ),
            Control::slider(
                "beam-intensity",
                "Beam intensity",
                self.beam_intensity,
                BEAM_INTENSITY_RANGE.0,
                BEAM_INTENSITY_RANGE.1,
            ),
            Control::toggle("sweep", "Sweep beam", self.sweep)
                .with_hint("Off pauses the searchlight and rests at 0% GPU"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("bounce-enabled", ControlInput::Toggle(on)) => self.bounce_enabled = on,
            ("bounce-strength", ControlInput::Slider(v)) if v.is_finite() => {
                self.bounce_strength = v.clamp(BOUNCE_STRENGTH_RANGE.0, BOUNCE_STRENGTH_RANGE.1);
            }
            ("bounce-range", ControlInput::Slider(v)) if v.is_finite() => {
                self.bounce_range = v.clamp(BOUNCE_RANGE_LIMITS.0, BOUNCE_RANGE_LIMITS.1);
            }
            ("sweep-speed", ControlInput::Slider(v)) if v.is_finite() => {
                self.sweep_speed = v.clamp(SWEEP_SPEED_RANGE.0, SWEEP_SPEED_RANGE.1);
            }
            ("beam-intensity", ControlInput::Slider(v)) if v.is_finite() => {
                self.beam_intensity = v.clamp(BEAM_INTENSITY_RANGE.0, BEAM_INTENSITY_RANGE.1);
            }
            ("sweep", ControlInput::Toggle(on)) => self.sweep = on,
            _ => return,
        }
        self.sync_beam_and_bounce(0.0);
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new(
                "Bounce VPLs",
                if self.bounce_enabled {
                    "1 active (5 cone rays)"
                } else {
                    "Off (direct beam only)"
                },
            ),
            Readout::new(
                "Bounce reach",
                format!("{:.1} m · 0 extra passes", self.bounce_range),
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t0_hits_terracotta_gold_wall_and_t3_hits_deep_teal_wall() {
        let mut vault = DynamicBounce::new();
        assert!(vault.is_animating());
        let target_t0 = vault.beam_target();
        assert!(
            target_t0.x < -3.0 && (target_t0.y - 1.95).abs() < 1e-4,
            "at t=0 beam must hit left terracotta/gold wall: {target_t0}"
        );

        #[cfg(feature = "dynamic-bounce")]
        {
            let vpls_t0 = vault.scene().dynamic_bounce_lights();
            assert_eq!(vpls_t0.len(), 1);
            assert!(
                vpls_t0[0].color[0] > vpls_t0[0].color[2] * 3.0,
                "t=0 bounce VPL must be warm red/gold: {:?}",
                vpls_t0[0].color
            );
        }

        // Step exactly 3.0 seconds (`180 * 1/60s`).
        for _ in 0..180 {
            vault.step(1.0 / 60.0);
        }
        let target_t3 = vault.beam_target();
        assert!(
            target_t3.x > 3.0 && (target_t3.y - 1.95).abs() < 1e-2,
            "at t=3.0 beam must hit right deep-teal ceramic wall: {target_t3}"
        );

        #[cfg(feature = "dynamic-bounce")]
        {
            let vpls_t3 = vault.scene().dynamic_bounce_lights();
            assert_eq!(vpls_t3.len(), 1);
            assert!(
                vpls_t3[0].color[2] > vpls_t3[0].color[0] * 2.5
                    && vpls_t3[0].color[1] > vpls_t3[0].color[0] * 2.5,
                "t=3.0 bounce VPL must be deep teal-cyan: {:?}",
                vpls_t3[0].color
            );

            vault.apply("bounce-enabled", ControlInput::Toggle(false));
            assert!(vault.scene().dynamic_bounce_lights().is_empty());
            vault.apply("bounce-enabled", ControlInput::Toggle(true));
            assert_eq!(vault.scene().dynamic_bounce_lights().len(), 1);
        }

        vault.apply("sweep", ControlInput::Toggle(false));
        assert!(!vault.is_animating());
    }
}
