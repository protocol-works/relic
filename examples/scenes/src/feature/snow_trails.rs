//! Feature scene `snow-trails`: golden-hour alpine mountain observatory terrace blanketed in deep
//! interactive deformable snow ([`DeformableSurfaceField`], [`DeformableSurfaceConfig`]), where
//! two heavy engraved bronze spheres and an articulated twin-runner expedition sled continuously
//! carve deep, berm-rimmed, shadowed trails across sparkling crystalline snow — with live
//! click-to-stamp/roll interaction and `Fresh Snow` / `Wet Sand` / `Soft Mud` material presets.

mod assets;
mod stage;

use std::f32::consts::TAU;

use relic_core::glam::{Quat, Vec2, Vec3};
use relic_core::{
    DeformImprint, DeformableSurfaceConfig, DeformableSurfaceField, DeformableSurfacePreset, Group,
    NodeId, Ray, Scene, TextureId, VfxBlendMode, VfxColorCurve, VfxConfig, VfxEmitter,
    VfxSizeCurve,
};

use self::stage::build_alpine_stage;
use super::{
    AntiAliasing, Control, ControlInput, FeatureInfo, FeatureScene, FeatureSsao,
    FeatureToneMapping, Readout,
};
use crate::perf::CameraPreset;

pub(super) const BACKGROUND_HEX: u32 = 0x162238;

const SNOW_PATCH_SIZE: f32 = 15.6;
pub(super) const SNOW_BASE_Y: f32 = 0.24;
const SNOW_RESOLUTION: u32 = 384;
const SNOW_MESH_SUBDIVISIONS: u32 = 288;

const GLINT_RANGE: (f32, f32) = (0.0, 3.0);
const SNOWFALL_RANGE: (f32, f32) = (0.0, 0.40);
const TRACK_DEPTH_RANGE: (f32, f32) = (0.06, 0.34);

const DEFAULT_GLINT_SPARKLE: f32 = 1.55;
const DEFAULT_SNOWFALL_FILL: f32 = 0.035;
const DEFAULT_TRACK_DEPTH: f32 = 0.23;

pub(super) const ROLLER_A_RADIUS: f32 = 0.56;
pub(super) const ROLLER_B_RADIUS: f32 = 0.40;
pub(super) const CLICK_ROLLER_RADIUS: f32 = 0.46;
pub(super) const SLED_RUNNER_HALF_GAUGE: f32 = 0.42;
pub(super) const SLED_RUNNER_HALF_LEN: f32 = 0.68;

const PREWARM_SECONDS: f32 = 4.6;
const PREWARM_DT: f32 = 1.0 / 30.0;

const PRESET_OPTIONS: &[&str] = &["Fresh Snow", "Wet Sand", "Soft Mud"];

/// Explicit state machine for the interactive click-to-stamp/roll survey boulder.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum ClickRollerState {
    #[default]
    Idle,
    Rolling {
        position: Vec2,
        velocity: Vec2,
        orientation: Quat,
        remaining_secs: f32,
    },
    Settled {
        position: Vec2,
        orientation: Quat,
    },
}

/// Sunlit alpine stone observatory terrace showcasing interactive deformable snow, wet-sand, and
/// soft-mud trails, raking berm self-shadows, cool-blue subsurface wrap scatter, and crystalline
/// micro-facet sparkles.
#[derive(Clone, Debug)]
pub struct SnowTrailsCourtyard {
    scene: Scene,
    preset: DeformableSurfacePreset,
    glint_sparkle: f32,
    snowfall_fill: f32,
    track_depth: f32,
    animate_crawlers: bool,
    crawler_time: f32,
    roller_a_node: NodeId,
    roller_a_prev: Vec3,
    roller_a_rot: Quat,
    roller_b_node: NodeId,
    roller_b_prev: Vec3,
    roller_b_rot: Quat,
    sled_group: Group,
    sled_left_prev: Vec3,
    sled_right_prev: Vec3,
    sled_light_idx: usize,
    click_roller_node: NodeId,
    click_roller: ClickRollerState,
    snowfall_vfx_node: NodeId,
    snowflake_tex: TextureId,
}

impl Default for SnowTrailsCourtyard {
    fn default() -> Self {
        Self::new()
    }
}

impl SnowTrailsCourtyard {
    /// Registry metadata and home camera framing.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "snow-trails",
        title: "Snow Trails",
        summary: "Interactive dual-channel deformable snow, wet sand, and soft mud in an alpine \
                  observatory courtyard — two engraved bronze rollers and an articulated twin-ski \
                  expedition sled carve berm-rimmed grooves shaded with raking self-shadows, \
                  glacial-blue subsurface wrap scatter, and view-dependent diamond micro-glints.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.15, 0.84, -0.65),
            yaw: 0.26,
            pitch: 0.27,
            distance: 13.0,
            fov_y: 0.60,
        },
    };

    /// Builds the alpine observatory terrace, stone parapets, warm corner lanterns, bronze
    /// rollers, articulated twin-runner sled, and pre-warmed snow tracks.
    #[must_use]
    pub fn new() -> Self {
        let a_start = Self::roller_a_xz(0.0);
        let b_start = Self::roller_b_xz(0.0);
        let (sl_start, sr_start, _, _) = Self::sled_pose_xz(0.0);
        let a_pos = Vec3::new(a_start.x, SNOW_BASE_Y, a_start.y);
        let b_pos = Vec3::new(b_start.x, SNOW_BASE_Y, b_start.y);

        let built = build_alpine_stage(a_pos, b_pos);

        let mut demo = Self {
            scene: built.scene,
            preset: DeformableSurfacePreset::FreshSnow,
            glint_sparkle: DEFAULT_GLINT_SPARKLE,
            snowfall_fill: DEFAULT_SNOWFALL_FILL,
            track_depth: DEFAULT_TRACK_DEPTH,
            animate_crawlers: true,
            crawler_time: 0.0,
            roller_a_node: built.roller_a_node,
            roller_a_prev: a_pos,
            roller_a_rot: Quat::IDENTITY,
            roller_b_node: built.roller_b_node,
            roller_b_prev: b_pos,
            roller_b_rot: Quat::IDENTITY,
            sled_group: built.sled_group,
            sled_left_prev: Vec3::new(sl_start.x, SNOW_BASE_Y, sl_start.y),
            sled_right_prev: Vec3::new(sr_start.x, SNOW_BASE_Y, sr_start.y),
            sled_light_idx: built.sled_light_idx,
            click_roller_node: built.click_roller_node,
            click_roller: ClickRollerState::Idle,
            snowfall_vfx_node: built.roller_a_node,
            snowflake_tex: built.snowflake_tex,
        };

        demo.scene
            .set_deformable_surface(Some(DeformableSurfaceField::new(demo.surface_config())));
        demo.snowfall_vfx_node = demo.scene.add_vfx_emitter(
            VfxEmitter::new(demo.snowfall_vfx_config())
                .with_name("alpine-snowfall")
                .with_xyz(0.0, 4.4, 0.0),
        );

        let steps = (PREWARM_SECONDS / PREWARM_DT).round() as u32;
        for _ in 0..steps {
            demo.step_crawlers_and_stamp(PREWARM_DT);
            demo.scene.step_deformable_surface(PREWARM_DT);
            demo.scene.step_vfx(PREWARM_DT);
        }
        demo.sync_crawler_transforms();
        demo
    }

    fn surface_config(&self) -> DeformableSurfaceConfig {
        DeformableSurfaceConfig::from_preset(self.preset)
            .with_center([0.0, 0.0])
            .with_base_height(SNOW_BASE_Y)
            .with_uniform_size(SNOW_PATCH_SIZE)
            .with_resolution(SNOW_RESOLUTION)
            .with_mesh_subdivisions(SNOW_MESH_SUBDIVISIONS)
            .with_max_depth((self.track_depth * 1.38).clamp(0.10, 0.48))
            .with_glint_intensity(self.glint_sparkle)
            .with_recovery_rate(self.snowfall_fill)
    }

    fn snowfall_vfx_config(&self) -> VfxConfig {
        let active_snow =
            self.preset == DeformableSurfacePreset::FreshSnow && self.snowfall_fill > 0.005;
        let rate = if active_snow {
            (18.0 + self.snowfall_fill * 180.0).clamp(0.0, 88.0)
        } else {
            0.0
        };
        VfxConfig::new()
            .with_max_particles(140)
            .with_spawn_rate(rate)
            .with_burst_count(if active_snow { 26 } else { 0 })
            .with_seed(3701)
            .with_spawn_extents(Vec3::new(7.4, 0.8, 7.4))
            .with_lifetime_range(3.2, 5.4)
            .with_initial_velocity(Vec3::new(0.42, -1.05, 0.18))
            .with_velocity_spread(Vec3::new(0.28, 0.18, 0.28))
            .with_gravity(Vec3::new(0.08, -0.12, 0.04))
            .with_drag(0.65)
            .with_turbulence(0.55, 0.85)
            .with_blend_mode(VfxBlendMode::Alpha)
            .with_texture(self.snowflake_tex)
            .with_color_curve(VfxColorCurve::from_keys(&[
                (0.0, [0.95, 0.97, 1.0, 0.0]),
                (0.18, [0.95, 0.97, 1.0, 0.78]),
                (0.82, [0.92, 0.96, 1.0, 0.72]),
                (1.0, [0.92, 0.96, 1.0, 0.0]),
            ]))
            .with_size_curve(VfxSizeCurve::from_keys(&[
                (0.0, 0.055),
                (0.5, 0.075),
                (1.0, 0.045),
            ]))
            .with_soft_fade_distance(0.25)
            .with_lit_factor(0.0)
    }

    fn roller_a_xz(t: f32) -> Vec2 {
        let phase = t * 0.44 + 0.25;
        Vec2::new(phase.cos() * 4.65 + 0.25, (phase * 2.0).sin() * 2.55 - 0.35)
    }

    fn roller_b_xz(t: f32) -> Vec2 {
        let phase = -t * 0.54 + 1.45;
        Vec2::new(phase.cos() * 3.45 + 0.65, phase.sin() * 3.05 + 0.85)
    }

    fn sled_pose_xz(t: f32) -> (Vec2, Vec2, Vec2, Vec2) {
        let s = t * 0.35 + 3.45;
        let pos_at = |u: f32| -> Vec2 {
            let rx = 5.45 + 0.35 * (u * 3.0).cos();
            let rz = 4.65 + 0.35 * (u * 2.0).sin();
            Vec2::new(u.sin() * rx + 0.15, u.cos() * rz - 0.10)
        };
        let center = pos_at(s);
        let ahead = pos_at(s + 0.03);
        let fwd = (ahead - center).normalize_or(Vec2::Y);
        let right = Vec2::new(-fwd.y, fwd.x);
        (
            center - right * SLED_RUNNER_HALF_GAUGE,
            center + right * SLED_RUNNER_HALF_GAUGE,
            center,
            fwd,
        )
    }

    fn advance_rolling_rotation(rot: Quat, delta_xz: Vec2, radius: f32) -> Quat {
        let dist = delta_xz.length();
        if dist <= 1e-5 || radius <= 1e-4 {
            return rot;
        }
        let dir3 = Vec3::new(delta_xz.x / dist, 0.0, delta_xz.y / dist);
        let axis = Vec3::Y.cross(dir3).normalize_or(Vec3::X);
        Quat::from_axis_angle(axis, dist / radius) * rot
    }

    fn sample_snow_y(&self, x: f32, z: f32) -> f32 {
        self.scene
            .deformable_surface()
            .map_or(SNOW_BASE_Y, |f| f.sample_height(x, z))
    }

    fn step_crawlers_and_stamp(&mut self, dt: f32) {
        self.crawler_time += dt;
        let t = self.crawler_time;
        let d = self.track_depth;

        let a_xz = Self::roller_a_xz(t);
        let a_curr = Vec3::new(a_xz.x, SNOW_BASE_Y, a_xz.y);
        let a_delta = Vec2::new(
            a_curr.x - self.roller_a_prev.x,
            a_curr.z - self.roller_a_prev.z,
        );
        self.roller_a_rot =
            Self::advance_rolling_rotation(self.roller_a_rot, a_delta, ROLLER_A_RADIUS);
        self.scene.stamp_deformable_imprint(
            DeformImprint::capsule(self.roller_a_prev, a_curr, ROLLER_A_RADIUS * 0.92, d)
                .with_berm_scale(1.15),
        );
        self.roller_a_prev = a_curr;

        let b_xz = Self::roller_b_xz(t);
        let b_curr = Vec3::new(b_xz.x, SNOW_BASE_Y, b_xz.y);
        let b_delta = Vec2::new(
            b_curr.x - self.roller_b_prev.x,
            b_curr.z - self.roller_b_prev.z,
        );
        self.roller_b_rot =
            Self::advance_rolling_rotation(self.roller_b_rot, b_delta, ROLLER_B_RADIUS);
        self.scene.stamp_deformable_imprint(
            DeformImprint::capsule(self.roller_b_prev, b_curr, ROLLER_B_RADIUS * 0.92, d * 0.86)
                .with_berm_scale(1.05),
        );
        self.roller_b_prev = b_curr;

        let (sl_xz, sr_xz, _, _sled_fwd) = Self::sled_pose_xz(t);
        let sl_curr = Vec3::new(sl_xz.x, SNOW_BASE_Y, sl_xz.y);
        let sr_curr = Vec3::new(sr_xz.x, SNOW_BASE_Y, sr_xz.y);
        for (prev, curr) in [
            (self.sled_left_prev, sl_curr),
            (self.sled_right_prev, sr_curr),
        ] {
            self.scene.stamp_deformable_imprint(
                DeformImprint::capsule(prev, curr, 0.23, d * 0.90).with_berm_scale(1.18),
            );
        }
        self.sled_left_prev = sl_curr;
        self.sled_right_prev = sr_curr;
    }

    fn step_click_roller(&mut self, dt: f32) {
        self.click_roller = match self.click_roller {
            ClickRollerState::Idle => ClickRollerState::Idle,
            ClickRollerState::Settled {
                position,
                orientation,
            } => ClickRollerState::Settled {
                position,
                orientation,
            },
            ClickRollerState::Rolling {
                position,
                velocity,
                orientation,
                remaining_secs,
            } => {
                let bound = SNOW_PATCH_SIZE * 0.5 - 1.1;
                let mut next_pos = position + velocity * dt;
                let mut next_vel = velocity * (-1.15 * dt).exp();
                if next_pos.x.abs() > bound {
                    next_pos.x = next_pos.x.clamp(-bound, bound);
                    next_vel.x = -next_vel.x * 0.5;
                }
                if next_pos.y.abs() > bound {
                    next_pos.y = next_pos.y.clamp(-bound, bound);
                    next_vel.y = -next_vel.y * 0.5;
                }
                let next_rot = Self::advance_rolling_rotation(
                    orientation,
                    next_pos - position,
                    CLICK_ROLLER_RADIUS,
                );
                self.scene.stamp_deformable_imprint(
                    DeformImprint::capsule(
                        Vec3::new(position.x, SNOW_BASE_Y, position.y),
                        Vec3::new(next_pos.x, SNOW_BASE_Y, next_pos.y),
                        CLICK_ROLLER_RADIUS * 0.94,
                        (self.track_depth * 1.05).min(0.34),
                    )
                    .with_berm_scale(1.25),
                );
                let left = remaining_secs - dt;
                if left <= 0.0 || next_vel.length() < 0.08 {
                    ClickRollerState::Settled {
                        position: next_pos,
                        orientation: next_rot,
                    }
                } else {
                    ClickRollerState::Rolling {
                        position: next_pos,
                        velocity: next_vel,
                        orientation: next_rot,
                        remaining_secs: left,
                    }
                }
            }
        };
    }

    fn sync_crawler_transforms(&mut self) {
        let a_y =
            self.sample_snow_y(self.roller_a_prev.x, self.roller_a_prev.z) + ROLLER_A_RADIUS * 0.90;
        if let Some(tf) = self.scene.transform_mut(self.roller_a_node) {
            tf.position = Vec3::new(self.roller_a_prev.x, a_y, self.roller_a_prev.z);
            tf.rotation = self.roller_a_rot;
        }

        let b_y =
            self.sample_snow_y(self.roller_b_prev.x, self.roller_b_prev.z) + ROLLER_B_RADIUS * 0.90;
        if let Some(tf) = self.scene.transform_mut(self.roller_b_node) {
            tf.position = Vec3::new(self.roller_b_prev.x, b_y, self.roller_b_prev.z);
            tf.rotation = self.roller_b_rot;
        }

        let (sl_xz, sr_xz, center_xz, fwd_xz) = Self::sled_pose_xz(self.crawler_time);
        let y_l = self.sample_snow_y(sl_xz.x, sl_xz.y);
        let y_r = self.sample_snow_y(sr_xz.x, sr_xz.y);
        let nose_xz = center_xz + fwd_xz * SLED_RUNNER_HALF_LEN;
        let tail_xz = center_xz - fwd_xz * SLED_RUNNER_HALF_LEN;
        let y_nose = self.sample_snow_y(nose_xz.x, nose_xz.y);
        let y_tail = self.sample_snow_y(tail_xz.x, tail_xz.y);

        let sled_y = 0.5 * (y_l + y_r) + 0.05;
        let yaw = fwd_xz.x.atan2(fwd_xz.y);
        let pitch = -((y_nose - y_tail) / (2.0 * SLED_RUNNER_HALF_LEN)).clamp(-0.25, 0.25);
        let roll = ((y_l - y_r) / (2.0 * SLED_RUNNER_HALF_GAUGE)).clamp(-0.25, 0.25);
        let sled_rot =
            Quat::from_rotation_y(yaw) * Quat::from_rotation_x(pitch) * Quat::from_rotation_z(roll);

        if let Some(tf) = self.scene.transform_mut(self.sled_group) {
            tf.position = Vec3::new(center_xz.x, sled_y, center_xz.y);
            tf.rotation = sled_rot;
        }
        if let Some(light) = self.scene.point_lights_mut().get_mut(self.sled_light_idx) {
            light.position = Vec3::new(center_xz.x, sled_y, center_xz.y)
                + sled_rot * Vec3::new(0.0, 0.88, -0.36);
        }

        match self.click_roller {
            ClickRollerState::Idle => {
                let _ = self.scene.set_visible(self.click_roller_node, false);
            }
            ClickRollerState::Rolling {
                position,
                orientation,
                ..
            }
            | ClickRollerState::Settled {
                position,
                orientation,
            } => {
                let _ = self.scene.set_visible(self.click_roller_node, true);
                let cy = self.sample_snow_y(position.x, position.y) + CLICK_ROLLER_RADIUS * 0.90;
                if let Some(tf) = self.scene.transform_mut(self.click_roller_node) {
                    tf.position = Vec3::new(position.x, cy, position.y);
                    tf.rotation = orientation;
                }
            }
        }
    }

    fn sync_surface_and_vfx_configs(&mut self) {
        let cfg = self.surface_config();
        if let Some(field) = self.scene.deformable_surface_mut() {
            field.set_config(cfg);
        }
        let vfx_cfg = self.snowfall_vfx_config();
        if let Some(em) = self.scene.vfx_emitter_mut(self.snowfall_vfx_node) {
            em.set_config(vfx_cfg);
        }
    }
}

impl FeatureScene for SnowTrailsCourtyard {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let clamped_dt = dt.min(0.1);
        self.scene.time = (self.scene.time + clamped_dt) % (TAU * 1_000.0);
        if self.animate_crawlers {
            self.step_crawlers_and_stamp(clamped_dt);
        }
        self.step_click_roller(clamped_dt);
        self.scene.step_deformable_surface(clamped_dt);
        self.scene.step_vfx(clamped_dt);
        self.sync_crawler_transforms();
    }

    fn is_animating(&self) -> bool {
        let roller_active = matches!(self.click_roller, ClickRollerState::Rolling { .. });
        let recovering = self.snowfall_fill > 0.0
            && self
                .scene
                .deformable_surface()
                .is_some_and(DeformableSurfaceField::has_deformation);
        self.animate_crawlers || roller_active || recovering
    }

    fn click(&mut self, ray: &Ray) -> bool {
        if !ray.origin.is_finite() || !ray.dir.is_finite() || ray.dir.y.abs() < 1e-4 {
            return false;
        }
        let t = (SNOW_BASE_Y - ray.origin.y) / ray.dir.y;
        if !t.is_finite() || t <= 0.0 {
            return false;
        }
        let hit = ray.at(t);
        let bound = SNOW_PATCH_SIZE * 0.5 - 0.95;
        if hit.x.abs() > bound || hit.z.abs() > bound {
            return false;
        }

        let impact_pos = Vec3::new(hit.x, SNOW_BASE_Y, hit.z);
        self.scene.stamp_deformable_imprint(
            DeformImprint::new(
                impact_pos,
                CLICK_ROLLER_RADIUS * 1.05,
                (self.track_depth * 1.15).min(0.35),
            )
            .with_berm_scale(1.45),
        );
        let horiz = Vec2::new(ray.dir.x, ray.dir.z).normalize_or(Vec2::new(0.6, -0.8));
        self.click_roller = ClickRollerState::Rolling {
            position: Vec2::new(hit.x, hit.z),
            velocity: horiz * 2.45,
            orientation: Quat::IDENTITY,
            remaining_secs: 1.85,
        };
        self.sync_crawler_transforms();
        true
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn anti_aliasing(&self) -> Option<AntiAliasing> {
        Some(AntiAliasing::Fxaa)
    }

    fn ssao(&self) -> Option<FeatureSsao> {
        Some(FeatureSsao {
            enabled: true,
            radius: 0.55,
            intensity: 1.15,
            bent_normals: true,
            specular_occlusion: 0.65,
        })
    }

    fn controls(&self) -> Vec<Control> {
        let preset_idx = DeformableSurfacePreset::ALL
            .iter()
            .position(|&p| p == self.preset)
            .unwrap_or(0);
        vec![
            Control::choice(
                "surface-preset",
                "Surface Preset",
                PRESET_OPTIONS,
                preset_idx,
            )
            .with_hint("Switch snow crystal subsurface scatter, wet sand, or soft mud"),
            Control::slider(
                "glint-sparkle",
                "Glint Sparkle",
                self.glint_sparkle,
                GLINT_RANGE.0,
                GLINT_RANGE.1,
            ),
            Control::slider(
                "snowfall-fill",
                "Snowfall Fill",
                self.snowfall_fill,
                SNOWFALL_RANGE.0,
                SNOWFALL_RANGE.1,
            ),
            Control::slider(
                "track-depth",
                "Track Depth",
                self.track_depth,
                TRACK_DEPTH_RANGE.0,
                TRACK_DEPTH_RANGE.1,
            ),
            Control::toggle(
                "animate-crawlers",
                "Animate Crawlers",
                self.animate_crawlers,
            )
            .with_hint("Roll bronze spheres & twin-ski expedition sled (click snow to drop!)"),
            Control::action("clear-tracks", "Clear Tracks"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("surface-preset", ControlInput::Choice(idx)) => {
                if let Some(&preset) = DeformableSurfacePreset::ALL.get(idx) {
                    self.preset = preset;
                    self.glint_sparkle = match preset {
                        DeformableSurfacePreset::FreshSnow => DEFAULT_GLINT_SPARKLE,
                        DeformableSurfacePreset::WetSand => 0.48,
                        DeformableSurfacePreset::SoftMud => 0.16,
                    };
                    self.sync_surface_and_vfx_configs();
                }
            }
            ("glint-sparkle", ControlInput::Slider(v)) if v.is_finite() => {
                self.glint_sparkle = v.clamp(GLINT_RANGE.0, GLINT_RANGE.1);
                self.sync_surface_and_vfx_configs();
            }
            ("snowfall-fill", ControlInput::Slider(v)) if v.is_finite() => {
                self.snowfall_fill = v.clamp(SNOWFALL_RANGE.0, SNOWFALL_RANGE.1);
                self.sync_surface_and_vfx_configs();
            }
            ("track-depth", ControlInput::Slider(v)) if v.is_finite() => {
                self.track_depth = v.clamp(TRACK_DEPTH_RANGE.0, TRACK_DEPTH_RANGE.1);
                self.sync_surface_and_vfx_configs();
            }
            ("animate-crawlers", ControlInput::Toggle(on)) => {
                self.animate_crawlers = on;
            }
            ("clear-tracks", ControlInput::Action) => {
                if let Some(field) = self.scene.deformable_surface_mut() {
                    field.clear();
                }
                self.click_roller = ClickRollerState::Idle;
                self.sync_crawler_transforms();
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        let (dep_vol, berm_vol) = self
            .scene
            .deformable_surface()
            .map_or((0.0, 0.0), DeformableSurfaceField::displaced_volume_stats);
        vec![
            Readout::new("Field", format!("{SNOW_RESOLUTION}x{SNOW_RESOLUTION} 16b")),
            Readout::new("Carved", format!("{dep_vol:.2} m³")),
            Readout::new("Berms", format!("+{berm_vol:.2} m³")),
            Readout::new("Preset", self.preset.label()),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snow_trails_prewarms_tracks_supports_click_stamp_and_clears_cleanly() {
        let mut a = SnowTrailsCourtyard::new();
        let mut b = SnowTrailsCourtyard::new();
        assert_eq!(SnowTrailsCourtyard::INFO.id, "snow-trails");
        assert!(a.is_animating());

        let field_a = a.scene().deformable_surface().expect("deformable field");
        let (dep0, berm0) = field_a.displaced_volume_stats();
        assert!(
            dep0 > 0.35 && berm0 > 0.10,
            "pre-warmed courtyard must start with visible carved tracks and raised berms (dep={dep0}, berm={berm0})"
        );

        for _ in 0..20 {
            a.step(1.0 / 60.0);
            b.step(1.0 / 60.0);
        }
        assert_eq!(
            a.scene().deformable_surface().expect("a").depth_channel(),
            b.scene().deformable_surface().expect("b").depth_channel()
        );

        let ray = Ray::new(
            Vec3::new(0.0, 4.0, 4.0),
            Vec3::new(0.2, -1.0, -0.8).normalize(),
        );
        assert!(a.click(&ray));
        assert!(a.scene().graph().world_visible(a.click_roller_node));

        a.apply("clear-tracks", ControlInput::Action);
        assert!(
            !a.scene()
                .deformable_surface()
                .expect("field")
                .has_deformation()
        );
        assert!(!a.scene().graph().world_visible(a.click_roller_node));
    }
}
