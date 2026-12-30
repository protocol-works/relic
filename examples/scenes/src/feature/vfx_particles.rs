//! Feature scene `vfx-particles`: twilight stone forge courtyard with a blazing iron-bound stone
//! brazier showcasing Wave 33A curve-driven VFX particles ([`VfxEmitter`], [`FlipbookAtlas`]):
//!
//! * **Flipbook-animated fire flames** (`4 × 4` procedural flame sprite sheet with smooth
//!   sub-frame cross-fading and additive HDR glow),
//! * **Rising Beer-Lambert directional-lit smoke plume** (`2 × 2` billowing cloud atlas with
//!   spherical-impostor directional wrap lighting, Henyey-Greenstein silver-lining backlighting,
//!   and depth-buffer soft-fade against the surrounding stone arches and lintels),
//! * **Velocity-stretched glowing sparks & embers** (`VfxAlignment::VelocityStretched` with
//!   blackbody cooling curves and curl turbulence),
//! * **Low courtyard ground mist** (drifting softly across the cobblestone floor, dais steps,
//!   forged anvil plinth, and pillar bases).

mod assets;

use std::f32::consts::PI;

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, AtmosphereConfig, BoxGeometry, CylinderGeometry, DirectionalLight, FlipbookAtlas,
    Fog, HemisphereLight, Mesh, NodeId, PlaneGeometry, PointLight, Scene, SphereGeometry,
    StandardMaterial, TextureId, TorusGeometry, VfxAlignment, VfxBlendMode, VfxColorCurve,
    VfxConfig, VfxEmitter, VfxSizeCurve,
};

use self::assets::shared_courtyard_textures;
use super::{
    AntiAliasing, Control, ControlInput, FeatureInfo, FeatureScene, FeatureToneMapping, Readout,
};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x0b0f18;

const WIND_RANGE: (f32, f32) = (0.0, 2.5);
const EMISSION_RANGE: (f32, f32) = (0.2, 2.5);

const DEFAULT_WIND_TURBULENCE: f32 = 1.0;
const DEFAULT_EMISSION_RATE: f32 = 1.0;

const PREWARM_SECONDS: f32 = 3.2;
const PREWARM_DT: f32 = 1.0 / 30.0;

const SMOKE_SOFT_FADE_M: f32 = 0.78;
const MIST_SOFT_FADE_M: f32 = 0.95;
const FLAME_SOFT_FADE_M: f32 = 0.28;
const SPARK_SOFT_FADE_M: f32 = 0.14;

/// Atmospheric stone forge courtyard showcasing flipbook-animated fire flames, Beer-Lambert
/// directional-lit billowing smoke with depth-buffer soft-fade, velocity-stretched glowing sparks,
/// and low drifting ground mist.
#[derive(Clone, Debug)]
pub struct VfxParticlesCourtyard {
    scene: Scene,
    fire_texture: TextureId,
    smoke_texture: TextureId,
    brazier_fire_node: NodeId,
    left_torch_node: NodeId,
    right_torch_node: NodeId,
    smoke_plume_node: NodeId,
    sparks_node: NodeId,
    ground_mist_node: NodeId,
    brazier_light_idx: usize,
    soft_depth_fade: bool,
    smoke_lighting: bool,
    wind_turbulence: f32,
    emission_rate: f32,
}

impl Default for VfxParticlesCourtyard {
    fn default() -> Self {
        Self::new()
    }
}

impl VfxParticlesCourtyard {
    /// Registry metadata and home camera framing.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "vfx-particles",
        title: "VFX Particles",
        summary: "Curve-driven GPU VFX billboards in a twilight stone forge courtyard — combining \
                  4×4 cross-faded additive flipbook fire, a Beer-Lambert directional-lit smoke \
                  plume soft depth-faded against stone arches, velocity-stretched hot sparks, and \
                  drifting low ground mist.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 1.88, -0.20),
            yaw: 0.24,
            pitch: 0.13,
            distance: 7.2,
            fov_y: 0.62,
        },
    };

    /// Builds the twilight forge courtyard, stone arches, glowing iron-bound brazier, and four
    /// pre-warmed VFX particle layers.
    #[must_use]
    pub fn new() -> Self {
        let mut scene = Scene::new();
        let placeholder_tex = TextureId::from_raw(0);
        let placeholder_node = scene.add_group("vfx-root", relic_core::Transform::IDENTITY);

        let mut demo = Self {
            scene,
            fire_texture: placeholder_tex,
            smoke_texture: placeholder_tex,
            brazier_fire_node: placeholder_node,
            left_torch_node: placeholder_node,
            right_torch_node: placeholder_node,
            smoke_plume_node: placeholder_node,
            sparks_node: placeholder_node,
            ground_mist_node: placeholder_node,
            brazier_light_idx: 0,
            soft_depth_fade: true,
            smoke_lighting: true,
            wind_turbulence: DEFAULT_WIND_TURBULENCE,
            emission_rate: DEFAULT_EMISSION_RATE,
        };
        demo.build_scene();
        demo
    }

    fn brazier_fire_config(&self) -> VfxConfig {
        let wind_x = 0.52 * self.wind_turbulence;
        let wind_z = 0.12 * self.wind_turbulence;
        VfxConfig::new()
            .with_max_particles(180)
            .with_spawn_rate(54.0 * self.emission_rate)
            .with_burst_count(22)
            .with_seed(101)
            .with_emitter_radius(0.38)
            .with_spawn_extents(Vec3::new(0.20, 0.05, 0.20))
            .with_lifetime_range(0.58, 1.12)
            .with_initial_velocity(Vec3::new(wind_x * 0.42, 1.65, wind_z * 0.40))
            .with_velocity_spread(Vec3::new(0.36, 0.38, 0.36))
            .with_gravity(Vec3::new(wind_x * 0.80, 1.10, wind_z * 0.35))
            .with_drag(1.02)
            .with_turbulence(1.25 * self.wind_turbulence, 2.3)
            .with_rotation_range(-0.22, 0.22)
            .with_angular_velocity_range(-0.42, 0.42)
            .with_aspect_ratio(0.74)
            .with_blend_mode(VfxBlendMode::Additive)
            .with_texture(self.fire_texture)
            .with_flipbook(
                FlipbookAtlas::new(4, 4)
                    .with_fps(20.0)
                    .with_looping(true)
                    .with_cross_fade(true),
            )
            .with_color_curve(VfxColorCurve::from_keys(&[
                (0.0, [1.40, 0.92, 0.36, 0.0]),
                (0.18, [1.55, 0.86, 0.26, 0.94]),
                (0.58, [1.35, 0.38, 0.06, 0.78]),
                (1.0, [0.58, 0.07, 0.01, 0.0]),
            ]))
            .with_size_curve(VfxSizeCurve::from_keys(&[
                (0.0, 0.62),
                (0.34, 1.18),
                (0.74, 0.96),
                (1.0, 0.44),
            ]))
            .with_size_scale_range(0.84, 1.24)
            .with_soft_fade_distance(if self.soft_depth_fade {
                FLAME_SOFT_FADE_M
            } else {
                0.0
            })
            .with_emissive_boost(1.95)
            .with_lit_factor(0.0)
            .with_sort_back_to_front(false)
    }

    fn wall_torch_config(&self, seed: i32) -> VfxConfig {
        let wind_x = 0.35 * self.wind_turbulence;
        VfxConfig::new()
            .with_max_particles(64)
            .with_spawn_rate(22.0 * self.emission_rate)
            .with_burst_count(8)
            .with_seed(seed)
            .with_emitter_radius(0.09)
            .with_lifetime_range(0.42, 0.78)
            .with_initial_velocity(Vec3::new(wind_x * 0.35, 0.95, 0.0))
            .with_velocity_spread(Vec3::new(0.14, 0.20, 0.14))
            .with_gravity(Vec3::new(wind_x * 0.5, 0.65, 0.0))
            .with_drag(1.1)
            .with_turbulence(0.75 * self.wind_turbulence, 2.5)
            .with_rotation_range(-0.18, 0.18)
            .with_angular_velocity_range(-0.30, 0.30)
            .with_aspect_ratio(0.72)
            .with_blend_mode(VfxBlendMode::Additive)
            .with_texture(self.fire_texture)
            .with_flipbook(
                FlipbookAtlas::new(4, 4)
                    .with_fps(22.0)
                    .with_looping(true)
                    .with_cross_fade(true),
            )
            .with_color_curve(VfxColorCurve::from_keys(&[
                (0.0, [1.30, 1.05, 0.65, 0.0]),
                (0.20, [1.40, 0.92, 0.44, 0.88]),
                (0.70, [1.10, 0.38, 0.09, 0.60]),
                (1.0, [0.40, 0.08, 0.01, 0.0]),
            ]))
            .with_size_curve(VfxSizeCurve::bell(0.26, 0.35, 0.46, 0.20))
            .with_soft_fade_distance(if self.soft_depth_fade { 0.18 } else { 0.0 })
            .with_emissive_boost(1.9)
            .with_lit_factor(0.0)
            .with_sort_back_to_front(false)
    }

    fn smoke_plume_config(&self) -> VfxConfig {
        let wind_x = 0.76 * self.wind_turbulence;
        let wind_z = -0.38 * self.wind_turbulence;
        let lit = if self.smoke_lighting { 1.0 } else { 0.0 };
        let tint = if self.smoke_lighting {
            [0.50, 0.53, 0.60]
        } else {
            [0.24, 0.26, 0.30]
        };
        VfxConfig::lit_smoke()
            .with_max_particles(220)
            .with_spawn_rate(28.0 * self.emission_rate)
            .with_burst_count(18)
            .with_seed(303)
            .with_emitter_radius(0.32)
            .with_lifetime_range(2.5, 4.2)
            .with_initial_velocity(Vec3::new(wind_x * 0.45, 1.32, wind_z * 0.45))
            .with_velocity_spread(Vec3::new(0.32, 0.24, 0.32))
            .with_gravity(Vec3::new(wind_x * 0.52, 0.38, wind_z * 0.42))
            .with_drag(0.70)
            .with_turbulence(1.18 * self.wind_turbulence, 1.25)
            .with_texture(self.smoke_texture)
            .with_flipbook(FlipbookAtlas::new(2, 2).with_cross_fade(true))
            .with_color_curve(VfxColorCurve::from_keys(&[
                (0.0, [tint[0], tint[1], tint[2], 0.0]),
                (0.14, [tint[0], tint[1], tint[2], 0.64]),
                (0.56, [tint[0] * 0.90, tint[1] * 0.92, tint[2] * 0.96, 0.50]),
                (1.0, [tint[0] * 0.76, tint[1] * 0.80, tint[2] * 0.88, 0.0]),
            ]))
            .with_size_curve(VfxSizeCurve::from_keys(&[
                (0.0, 0.62),
                (0.38, 1.30),
                (0.75, 1.95),
                (1.0, 2.55),
            ]))
            .with_size_scale_range(0.85, 1.22)
            .with_soft_fade_distance(if self.soft_depth_fade {
                SMOKE_SOFT_FADE_M
            } else {
                0.0
            })
            .with_lit_factor(lit)
            .with_backlighting(1.35)
    }

    fn sparks_config(&self) -> VfxConfig {
        let wind_x = 1.45 * self.wind_turbulence;
        let wind_z = -0.35 * self.wind_turbulence;
        VfxConfig::sparks()
            .with_max_particles(260)
            .with_spawn_rate(76.0 * self.emission_rate)
            .with_burst_count(30)
            .with_seed(505)
            .with_emitter_radius(0.36)
            .with_lifetime_range(0.75, 1.60)
            .with_initial_velocity(Vec3::new(wind_x * 0.45, 4.45, wind_z * 0.35))
            .with_velocity_spread(Vec3::new(2.15, 1.55, 2.15))
            .with_gravity(Vec3::new(wind_x * 1.25, -3.20, wind_z * 0.65))
            .with_drag(0.78)
            .with_turbulence(2.65 * (0.35 + 0.65 * self.wind_turbulence), 2.8)
            .with_alignment(VfxAlignment::VelocityStretched)
            .with_velocity_stretch(0.34)
            .with_max_velocity_stretch(9.5)
            .with_color_curve(VfxColorCurve::fire_ember())
            .with_size_curve(VfxSizeCurve::from_keys(&[
                (0.0, 0.056),
                (0.45, 0.044),
                (1.0, 0.016),
            ]))
            .with_soft_fade_distance(if self.soft_depth_fade {
                SPARK_SOFT_FADE_M
            } else {
                0.0
            })
            .with_emissive_boost(2.25)
    }

    fn ground_mist_config(&self) -> VfxConfig {
        let drift_x = 0.34 * (0.25 + 0.75 * self.wind_turbulence);
        let lit = if self.smoke_lighting { 0.85 } else { 0.0 };
        let tint = if self.smoke_lighting {
            [0.54, 0.62, 0.74]
        } else {
            [0.22, 0.25, 0.30]
        };
        VfxConfig::new()
            .with_max_particles(140)
            .with_spawn_rate(18.0 * self.emission_rate)
            .with_burst_count(28)
            .with_seed(707)
            .with_emitter_radius(0.35)
            .with_spawn_extents(Vec3::new(4.2, 0.14, 3.8))
            .with_lifetime_range(3.8, 6.2)
            .with_initial_velocity(Vec3::new(drift_x, 0.04, 0.08))
            .with_velocity_spread(Vec3::new(0.20, 0.03, 0.20))
            .with_gravity(Vec3::new(drift_x * 0.18, 0.0, 0.0))
            .with_drag(0.45)
            .with_turbulence(0.32 * (0.3 + 0.7 * self.wind_turbulence), 0.75)
            .with_angular_velocity_range(-0.14, 0.14)
            .with_aspect_ratio(1.55)
            .with_blend_mode(VfxBlendMode::Alpha)
            .with_texture(self.smoke_texture)
            .with_flipbook(FlipbookAtlas::new(2, 2).with_cross_fade(true))
            .with_color_curve(VfxColorCurve::from_keys(&[
                (0.0, [tint[0], tint[1], tint[2], 0.0]),
                (0.22, [tint[0], tint[1], tint[2], 0.30]),
                (0.72, [tint[0], tint[1], tint[2], 0.24]),
                (1.0, [tint[0], tint[1], tint[2], 0.0]),
            ]))
            .with_size_curve(VfxSizeCurve::from_keys(&[
                (0.0, 1.35),
                (0.5, 2.05),
                (1.0, 2.55),
            ]))
            .with_size_scale_range(0.85, 1.25)
            .with_soft_fade_distance(if self.soft_depth_fade {
                MIST_SOFT_FADE_M
            } else {
                0.0
            })
            .with_lit_factor(lit)
            .with_backlighting(0.55)
    }

    fn sync_emitters(&mut self) {
        let fire_cfg = self.brazier_fire_config();
        let left_cfg = self.wall_torch_config(211);
        let right_cfg = self.wall_torch_config(223);
        let smoke_cfg = self.smoke_plume_config();
        let sparks_cfg = self.sparks_config();
        let mist_cfg = self.ground_mist_config();

        for (node, cfg) in [
            (self.brazier_fire_node, fire_cfg),
            (self.left_torch_node, left_cfg),
            (self.right_torch_node, right_cfg),
            (self.smoke_plume_node, smoke_cfg),
            (self.sparks_node, sparks_cfg),
            (self.ground_mist_node, mist_cfg),
        ] {
            if let Some(em) = self.scene.vfx_emitter_mut(node) {
                em.set_config(cfg);
            }
        }
    }

    fn update_brazier_light(&mut self) {
        let t = self.scene.time;
        let flicker =
            1.0 + 0.14 * (t * 7.3).sin() + 0.08 * (t * 13.7 + 1.1).cos() + 0.05 * (t * 23.1).sin();
        let rate_boost = (0.65 + 0.35 * self.emission_rate).clamp(0.5, 1.5);
        if let Some(light) = self
            .scene
            .point_lights_mut()
            .get_mut(self.brazier_light_idx)
        {
            light.intensity = 13.5 * flicker * rate_boost;
            light.position = Vec3::new(
                0.04 * (t * 5.9).sin(),
                1.56 + 0.03 * (t * 8.4).cos(),
                0.04 * (t * 6.7).cos(),
            );
        }
    }

    fn build_scene(&mut self) {
        let tex = shared_courtyard_textures();

        // Off-axis golden-hour twilight sun (-X, +Y, -Z) casting warm Beer-Lambert silver-lining
        // rims across the rising smoke plume without blowing out the sky dome behind the arches.
        let sun_dir = Vec3::new(-0.84, 0.26, -0.48).normalize();
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0x161f32, 0.18))
            .with_hemisphere_light(HemisphereLight::new(0x5272a6, 0x261810, 0.36))
            .with_directional_light(
                DirectionalLight::new(sun_dir, 3.4)
                    .with_color_hex(0xffa958)
                    .with_csm(3, 34.0)
                    .with_cast_shadow(true),
            )
            .with_atmosphere(
                AtmosphereConfig::golden_hour()
                    .with_turbidity(3.6)
                    .with_exposure(0.18),
            )
            .with_fog(Fog::new(0x0c111c, 15.0, 44.0));
        scene.environment_intensity = 0.28;
        scene.studio_fill_intensity = 0.04;

        let stone_tex = scene.add_texture(tex.stone_albedo.clone());
        let stone_nrm = scene.add_texture(tex.stone_normal.clone());
        let cobble_tex = scene.add_texture(tex.cobble_albedo.clone());
        let cobble_nrm = scene.add_texture(tex.cobble_normal.clone());
        let coal_tex = scene.add_texture(tex.coal_albedo.clone());
        let coal_emi = scene.add_texture(tex.coal_emissive.clone());
        self.fire_texture = scene.add_texture(tex.fire_atlas.clone());
        self.smoke_texture = scene.add_texture(tex.smoke_atlas.clone());

        let cobble_mat = StandardMaterial::default()
            .with_color_hex(0x9a958e)
            .with_albedo_map(cobble_tex)
            .with_normal_map(cobble_nrm)
            .with_normal_scale(0.95)
            .with_uv_scale(7.0, 7.0)
            .with_roughness(0.80)
            .with_metallic(0.03);

        let ashlar_mat = StandardMaterial::default()
            .with_color_hex(0xc4b7a6)
            .with_albedo_map(stone_tex)
            .with_normal_map(stone_nrm)
            .with_normal_scale(0.90)
            .with_uv_scale(2.0, 2.5)
            .with_roughness(0.86)
            .with_metallic(0.02);

        let trim_stone = StandardMaterial::default()
            .with_color_hex(0xa69a8b)
            .with_albedo_map(stone_tex)
            .with_normal_map(stone_nrm)
            .with_normal_scale(0.75)
            .with_uv_scale(1.5, 1.5)
            .with_roughness(0.78)
            .with_metallic(0.04);

        let forged_iron = StandardMaterial::default()
            .with_color_hex(0x2a2d33)
            .with_roughness(0.42)
            .with_metallic(0.88);

        let coal_mat = StandardMaterial::default()
            .with_color_hex(0xffffff)
            .with_albedo_map(coal_tex)
            .with_emissive_map(coal_emi)
            .with_emissive(3.4)
            .with_uv_scale(2.2, 2.2)
            .with_roughness(0.92)
            .with_metallic(0.05);

        self.brazier_light_idx = scene.add_point_light(
            PointLight::new(Vec3::new(0.0, 1.56, 0.0), 0xff7b29, 13.5, 11.0).with_cast_shadow(true),
        );
        scene.add_point_light(PointLight::new(
            Vec3::new(-2.75, 2.25, -2.15),
            0xff8c3a,
            3.6,
            6.5,
        ));
        scene.add_point_light(PointLight::new(
            Vec3::new(2.75, 2.25, -2.15),
            0xff8c3a,
            3.6,
            6.5,
        ));

        // Courtyard cobblestone floor & low perimeter parapet walls.
        scene.add_mesh(Mesh::new(PlaneGeometry::new(22.0, 22.0), cobble_mat));
        for &(x, z, w, d) in &[
            (-6.4, -0.5, 0.75, 13.6),
            (6.4, -0.5, 0.75, 13.6),
            (0.0, -6.9, 13.5, 0.80),
        ] {
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(w, 1.05, d), ashlar_mat).with_xyz(x, 0.525, z),
            );
        }

        // Stepped circular stone dais under the central forge brazier (sits inside ground mist).
        scene.add_mesh(
            Mesh::new(CylinderGeometry::uniform(2.15, 0.16, 32), trim_stone)
                .with_xyz(0.0, 0.08, 0.0),
        );
        scene.add_mesh(
            Mesh::new(CylinderGeometry::uniform(1.62, 0.16, 32), trim_stone)
                .with_xyz(0.0, 0.24, 0.0),
        );

        // Central carved stone & forged-iron brazier (`y = 0.32 .. 1.15`).
        scene.add_mesh(
            Mesh::new(CylinderGeometry::new(0.56, 0.74, 0.46, 24), ashlar_mat)
                .with_xyz(0.0, 0.55, 0.0),
        );
        scene.add_mesh(
            Mesh::new(CylinderGeometry::new(1.04, 0.62, 0.36, 28), forged_iron)
                .with_xyz(0.0, 0.94, 0.0),
        );
        scene.add_mesh(
            Mesh::new(TorusGeometry::new(1.03, 0.065, 16, 40), forged_iron)
                .with_xyz(0.0, 1.12, 0.0)
                .with_rotation(Quat::from_rotation_x(PI * 0.5)),
        );
        for i in 0..4 {
            let a = (i as f32) * (PI * 0.5) + PI * 0.25;
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.12, 0.62, 0.18), forged_iron)
                    .with_xyz(a.cos() * 0.84, 0.82, a.sin() * 0.84)
                    .with_rotation(Quat::from_rotation_y(-a)),
            );
        }
        scene.add_mesh(
            Mesh::new(SphereGeometry::new(0.76, 28), coal_mat)
                .with_xyz(0.0, 1.03, 0.0)
                .with_scale(Vec3::new(1.0, 0.26, 1.0)),
        );

        // Rear 3-bay stone forge cloister arcade (`z = -2.35`) with 7-voussoir semicircular arches
        // framing the twilight horizon while intersecting the wind-drifted smoke plume.
        let pier_xs = [-4.50_f32, -1.50, 1.50, 4.50];
        for &px in &pier_xs {
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.96, 0.36, 0.96), trim_stone).with_xyz(px, 0.18, -2.35),
            );
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.72, 2.74, 0.72), ashlar_mat).with_xyz(px, 1.73, -2.35),
            );
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.98, 0.22, 0.98), trim_stone).with_xyz(px, 3.21, -2.35),
            );
        }
        for &bay_cx in &[-3.0_f32, 0.0, 3.0] {
            let arch_r = 1.24_f32;
            let spring_y = 3.28_f32;
            for step in 0..7 {
                let theta = ((step as f32 + 0.5) / 7.0) * PI;
                let vx = bay_cx - theta.cos() * arch_r;
                let vy = spring_y + theta.sin() * arch_r;
                scene.add_mesh(
                    Mesh::new(BoxGeometry::new(0.36, 0.54, 0.78), trim_stone)
                        .with_xyz(vx, vy, -2.35)
                        .with_rotation(Quat::from_rotation_z(PI * 0.5 - theta)),
                );
            }
        }
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(10.4, 0.42, 0.88), ashlar_mat).with_xyz(0.0, 4.86, -2.35),
        );
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(10.7, 0.18, 1.08), trim_stone).with_xyz(0.0, 5.16, -2.35),
        );

        // Flanking courtyard colonnade wings (`x = -3.65` and `x = 3.65`) framing the courtyard
        // left and right without blocking the central brazier or rising smoke plume.
        for &wx in &[-3.65_f32, 3.65_f32] {
            for &wz in &[-0.35_f32, 1.85_f32] {
                scene.add_mesh(
                    Mesh::new(BoxGeometry::new(0.84, 0.34, 0.84), trim_stone)
                        .with_xyz(wx, 0.17, wz),
                );
                scene.add_mesh(
                    Mesh::new(CylinderGeometry::uniform(0.28, 3.05, 20), ashlar_mat)
                        .with_xyz(wx, 1.86, wz),
                );
                scene.add_mesh(
                    Mesh::new(BoxGeometry::new(0.82, 0.22, 0.82), trim_stone)
                        .with_xyz(wx, 3.49, wz),
                );
            }
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.72, 0.44, 4.85), ashlar_mat).with_xyz(wx, 3.82, -0.15),
            );
        }

        // Blacksmith plinth & forged-iron anvil in the left foreground (`x = -2.05, z = 1.05`).
        scene.add_mesh(
            Mesh::new(CylinderGeometry::new(0.46, 0.52, 0.62, 18), trim_stone)
                .with_xyz(-2.05, 0.31, 1.05),
        );
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.74, 0.28, 0.32), forged_iron)
                .with_xyz(-2.05, 0.76, 1.05)
                .with_rotation(Quat::from_rotation_y(0.42)),
        );
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.42, 0.16, 0.20), forged_iron)
                .with_xyz(-1.74, 0.80, 0.91)
                .with_rotation(Quat::from_rotation_y(0.42)),
        );

        // Stacked stone blocks & water quench barrel on the right (`x = 2.05, z = 0.95`) sitting
        // directly in the drifting low ground mist to showcase smooth soft depth-fade contact.
        scene.add_mesh(
            Mesh::new(CylinderGeometry::new(0.40, 0.36, 0.74, 18), forged_iron)
                .with_xyz(2.05, 0.37, 0.95),
        );
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.68, 0.36, 0.54), trim_stone)
                .with_xyz(2.45, 0.18, 0.20)
                .with_rotation(Quat::from_rotation_y(-0.32)),
        );

        // Iron wall-torch sconces on the inner piers (`x = ±1.50`).
        for &tx in &[-1.50_f32, 1.50_f32] {
            scene.add_mesh(
                Mesh::new(CylinderGeometry::new(0.14, 0.05, 0.38, 14), forged_iron)
                    .with_xyz(tx, 1.96, -1.88)
                    .with_rotation(Quat::from_rotation_x(0.24)),
            );
        }

        self.scene = scene;

        // Attach the VFX emitters and pre-warm deterministically so `t = 0` is already alive.
        self.brazier_fire_node = self.scene.add_vfx_emitter(
            VfxEmitter::new(self.brazier_fire_config())
                .with_name("brazier-flipbook-fire")
                .with_xyz(0.0, 1.16, 0.0),
        );
        self.left_torch_node = self.scene.add_vfx_emitter(
            VfxEmitter::new(self.wall_torch_config(211))
                .with_name("left-sconce-fire")
                .with_xyz(-1.50, 2.16, -1.82),
        );
        self.right_torch_node = self.scene.add_vfx_emitter(
            VfxEmitter::new(self.wall_torch_config(223))
                .with_name("right-sconce-fire")
                .with_xyz(1.50, 2.16, -1.82),
        );
        self.smoke_plume_node = self.scene.add_vfx_emitter(
            VfxEmitter::new(self.smoke_plume_config())
                .with_name("beer-lambert-lit-smoke")
                .with_xyz(0.0, 1.58, 0.0),
        );
        self.sparks_node = self.scene.add_vfx_emitter(
            VfxEmitter::new(self.sparks_config())
                .with_name("velocity-stretched-sparks")
                .with_xyz(0.0, 1.16, 0.0),
        );
        self.ground_mist_node = self.scene.add_vfx_emitter(
            VfxEmitter::new(self.ground_mist_config())
                .with_name("courtyard-ground-mist")
                .with_xyz(0.0, 0.34, 0.35),
        );

        let prewarm_steps = (PREWARM_SECONDS / PREWARM_DT).round() as u32;
        for _ in 0..prewarm_steps {
            self.scene.step_vfx(PREWARM_DT);
        }
        self.update_brazier_light();
    }

    fn total_active_particles(&self) -> usize {
        self.scene
            .vfx_emitters()
            .iter()
            .map(|e| e.emitter.active_count())
            .sum()
    }
}

impl FeatureScene for VfxParticlesCourtyard {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let clamped_dt = dt.min(0.1);
        self.scene.time += clamped_dt;
        self.scene.step_vfx(clamped_dt);
        self.update_brazier_light();
    }

    fn is_animating(&self) -> bool {
        true
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn anti_aliasing(&self) -> Option<AntiAliasing> {
        Some(AntiAliasing::Fxaa)
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::toggle("soft-depth-fade", "Soft depth-fade", self.soft_depth_fade)
                .with_hint("Smoothly fades smoke & mist against stone arches and floor"),
            Control::toggle("smoke-lighting", "Smoke lighting", self.smoke_lighting)
                .with_hint("Directional wrap + Beer-Lambert silver-lining rim scatter"),
            Control::slider(
                "wind-turbulence",
                "Wind & turbulence",
                self.wind_turbulence,
                WIND_RANGE.0,
                WIND_RANGE.1,
            ),
            Control::slider(
                "emission-rate",
                "Emission rate",
                self.emission_rate,
                EMISSION_RANGE.0,
                EMISSION_RANGE.1,
            ),
        ]
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new(
                "Particles",
                format!("{} active", self.total_active_particles()),
            ),
            Readout::new("Flipbook", "4x4 cross-fade"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("soft-depth-fade", ControlInput::Toggle(on)) => {
                self.soft_depth_fade = on;
                self.sync_emitters();
            }
            ("smoke-lighting", ControlInput::Toggle(on)) => {
                self.smoke_lighting = on;
                self.sync_emitters();
            }
            ("wind-turbulence", ControlInput::Slider(v)) if v.is_finite() => {
                self.wind_turbulence = v.clamp(WIND_RANGE.0, WIND_RANGE.1);
                self.sync_emitters();
            }
            ("emission-rate", ControlInput::Slider(v)) if v.is_finite() => {
                self.emission_rate = v.clamp(EMISSION_RANGE.0, EMISSION_RANGE.1);
                self.sync_emitters();
                self.update_brazier_light();
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vfx_courtyard_prewarms_all_four_layers_and_updates_controls_deterministically() {
        let mut a = VfxParticlesCourtyard::new();
        let mut b = VfxParticlesCourtyard::new();
        assert_eq!(VfxParticlesCourtyard::INFO.id, "vfx-particles");
        assert!(a.is_animating());
        assert_eq!(a.scene().vfx_emitters().len(), 6);
        assert!(
            a.total_active_particles() > 120,
            "pre-warmed forge courtyard must already have live flames, smoke, sparks, and mist at t=0"
        );

        // Deterministic replay across two independent instances.
        for _ in 0..30 {
            a.step(1.0 / 60.0);
            b.step(1.0 / 60.0);
        }
        assert_eq!(a.total_active_particles(), b.total_active_particles());
        for (ea, eb) in a
            .scene()
            .vfx_emitters()
            .iter()
            .zip(b.scene().vfx_emitters().iter())
        {
            assert_eq!(ea.emitter.particles(), eb.emitter.particles());
        }

        // Controls mutate underlying emitter configs immediately.
        a.apply("soft-depth-fade", ControlInput::Toggle(false));
        let smoke_cfg = a
            .scene()
            .vfx_emitter(a.smoke_plume_node)
            .expect("smoke emitter")
            .config();
        assert_eq!(smoke_cfg.soft_fade_distance, 0.0);

        a.apply("smoke-lighting", ControlInput::Toggle(false));
        let smoke_cfg = a
            .scene()
            .vfx_emitter(a.smoke_plume_node)
            .expect("smoke emitter")
            .config();
        assert_eq!(smoke_cfg.lit_factor, 0.0);

        a.apply("wind-turbulence", ControlInput::Slider(2.0));
        a.apply("emission-rate", ControlInput::Slider(1.8));
        let sparks_cfg = a
            .scene()
            .vfx_emitter(a.sparks_node)
            .expect("sparks emitter")
            .config();
        assert!((sparks_cfg.spawn_rate - 76.0 * 1.8).abs() < 1e-3);
        assert!(sparks_cfg.turbulence_strength > 3.0);
    }
}
