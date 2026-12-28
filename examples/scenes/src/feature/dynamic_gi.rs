//! Feature scene `dynamic-gi`: Cornell-inspired architectural gallery with vivid crimson, emerald,
//! and cobalt alcoves, a movable sunlit clerestory shutter, an orbiting warm gallery spotlight,
//! a levitating glowing emissive prism, and a thin `0.26 m` dividing partition wall separating a
//! sealed dark inspection chamber — proving real-time off-screen multi-bounce color bleeding and
//! Chebyshev zero-leak wall occlusion (`--features dynamic-gi`).

use std::f32::consts::TAU;

#[cfg(feature = "dynamic-gi")]
use relic_core::DynamicGiConfig;
use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, CylinderGeometry, DirectionalLight, HemisphereLight, Mesh, NodeId,
    PlaneGeometry, Scene, SphereGeometry, SpotLight, StandardMaterial, Texture2D, TextureFilter,
    TextureId, TextureWrap, TorusGeometry,
};

use super::{Control, ControlInput, FeatureInfo, FeatureScene, FeatureToneMapping, Readout};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x07090d;

const INTENSITY_RANGE: (f32, f32) = (0.0, 3.0);
const HYSTERESIS_RANGE: (f32, f32) = (0.0, 0.97);
const MOVE_LIGHT_RANGE: (f32, f32) = (0.0, 1.0);

const DEFAULT_INTENSITY: f32 = 1.55;
const DEFAULT_HYSTERESIS: f32 = 0.86;
const DEFAULT_MOVE_LIGHT: f32 = 0.24;

/// Builds a deterministic `256 × 256` architectural honed travertine tile (`tiles = true`) or
/// troweled Venetian plaster (`tiles = false`) albedo + tangent-space normal texture pair.
fn build_gallery_surface_textures(seed: u32, tiles: bool) -> (Texture2D, Texture2D) {
    const N: usize = 256;
    let mut albedo = vec![0_u8; N * N * 4];
    let mut normal = vec![0_u8; N * N * 4];
    let mut height = vec![0.5_f32; N * N];

    let hash2 = |x: i32, y: i32, s: u32| -> f32 {
        let mut h = (x.wrapping_mul(374_761_393) as u32)
            ^ (y.wrapping_mul(668_265_263) as u32)
            ^ s.wrapping_mul(2_246_822_519);
        h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
        ((h ^ (h >> 16)) & 0x00ff_ffff) as f32 * (1.0 / 16_777_216.0)
    };

    for py in 0..N {
        let v = py as f32 / N as f32;
        for px in 0..N {
            let u = px as f32 / N as f32;
            let coarse = hash2(px as i32 / 8, py as i32 / 8, seed);
            let med = hash2(px as i32 / 3, py as i32 / 3, seed.wrapping_add(37));
            let fine = hash2(px as i32, py as i32, seed.wrapping_add(109));
            let vein = ((u * 5.0 + v * 2.0 + coarse * 0.6) * TAU).sin() * 0.045;

            let (shade, h) = if tiles {
                let gx = (u * 4.0).fract();
                let gy = (v * 4.0).fract();
                let tile_id = hash2(
                    (u * 4.0).floor() as i32,
                    (v * 4.0).floor() as i32,
                    seed ^ 99,
                );
                let grout = gx.min(1.0 - gx) < 0.014 || gy.min(1.0 - gy) < 0.014;
                if grout {
                    (0.66 + 0.08 * fine, 0.22 + 0.08 * fine)
                } else {
                    let s = 0.87 + 0.08 * tile_id + 0.04 * med + 0.03 * fine + vein;
                    (s, 0.56 + 0.16 * tile_id + 0.12 * med + 0.08 * fine + vein)
                }
            } else {
                let trowel = ((u * 3.0 - v * 2.0) * TAU).cos() * 0.035;
                let s = 0.90 + 0.05 * coarse + 0.04 * med + 0.03 * fine + trowel;
                (s, 0.50 + 0.18 * coarse + 0.14 * med + 0.08 * fine + trowel)
            };

            height[py * N + px] = h.clamp(0.0, 1.0);
            let c = (shade.clamp(0.0, 1.0) * 255.0).round() as u8;
            let idx = (py * N + px) * 4;
            albedo[idx] = c;
            albedo[idx + 1] = (f32::from(c) * 0.99) as u8;
            albedo[idx + 2] = (f32::from(c) * 0.97) as u8;
            albedo[idx + 3] = 255;
        }
    }

    let strength = if tiles { 1.8 } else { 1.25 };
    for py in 0..N {
        let ym = (py + N - 1) % N;
        let yp = (py + 1) % N;
        for px in 0..N {
            let xm = (px + N - 1) % N;
            let xp = (px + 1) % N;
            let dx = (height[py * N + xp] - height[py * N + xm]) * strength;
            let dy = (height[yp * N + px] - height[ym * N + px]) * strength;
            let n = Vec3::new(-dx, -dy, 1.0).normalize();
            let idx = (py * N + px) * 4;
            normal[idx] = ((n.x * 0.5 + 0.5) * 255.0) as u8;
            normal[idx + 1] = ((n.y * 0.5 + 0.5) * 255.0) as u8;
            normal[idx + 2] = ((n.z * 0.5 + 0.5) * 255.0) as u8;
            normal[idx + 3] = 255;
        }
    }

    let albedo_tex = Texture2D::from_rgba8(N as u32, N as u32, albedo)
        .with_wrap(TextureWrap::Repeat)
        .with_filter(TextureFilter::Linear)
        .with_anisotropy(8);
    let normal_tex = Texture2D::from_linear_rgba8(N as u32, N as u32, normal)
        .with_wrap(TextureWrap::Repeat)
        .with_filter(TextureFilter::Linear)
        .with_anisotropy(8);
    (albedo_tex, normal_tex)
}

/// Cornell-inspired architectural gallery demonstrating world-space DDGI-lite probe color bleeding
/// and Chebyshev dividing-wall leak suppression.
#[derive(Clone, Debug)]
pub struct DynamicWorldGi {
    scene: Scene,
    intensity: f32,
    hysteresis: f32,
    move_light: f32,
    debug_probes: bool,
    animate: bool,
    shutter_node: Option<NodeId>,
    prism_node: Option<NodeId>,
    lamp_head_node: Option<NodeId>,
    spot_index: usize,
}

impl Default for DynamicWorldGi {
    fn default() -> Self {
        Self::new()
    }
}

impl DynamicWorldGi {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "dynamic-gi",
        title: "Dynamic World GI",
        summary: "World-space clipmap DDGI-lite probe volume (8×8 octahedral irradiance + 16×16 \
                  Chebyshev radial depth moments) in a Cornell-inspired architectural gallery: \
                  multi-bounce crimson, emerald, cobalt, and emissive gold color bleeding with \
                  zero light leak across the thin dividing partition wall.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.15, 2.25, -1.1),
            yaw: -0.04,
            pitch: 0.08,
            distance: 9.2,
            fov_y: 0.68,
        },
    };

    /// Constructs the architectural gallery, vivid alcoves, dividing wall, and probe volume.
    pub fn new() -> Self {
        let mut demo = Self {
            scene: Scene::new(),
            intensity: DEFAULT_INTENSITY,
            hysteresis: DEFAULT_HYSTERESIS,
            move_light: DEFAULT_MOVE_LIGHT,
            debug_probes: false,
            animate: true,
            shutter_node: None,
            prism_node: None,
            lamp_head_node: None,
            spot_index: 0,
        };
        demo.build_scene();
        demo
    }

    fn sync_gi_config(&mut self) {
        #[cfg(feature = "dynamic-gi")]
        {
            let cfg = DynamicGiConfig::new()
                .with_enabled(true)
                .with_grid_dims([10, 4, 8])
                .with_probe_spacing([1.34, 1.38, 1.28])
                .with_origin([0.0, 2.35, -0.9])
                .with_follow_camera(false)
                .with_hysteresis(self.hysteresis)
                .with_irradiance_intensity(self.intensity)
                .with_normal_bias(0.20)
                .with_view_bias(0.18)
                .with_rays_per_probe(64)
                .with_max_ray_distance(20.0)
                .with_sky_intensity(0.35)
                .with_bounce_intensity(0.82)
                .with_debug_probes(self.debug_probes)
                .with_debug_probe_radius(0.13);
            self.scene.set_dynamic_gi(Some(cfg));
        }
    }

    fn sync_dynamic_actors(&mut self) {
        let phase = self.move_light.clamp(0.0, 1.0);
        let angle = phase * TAU;

        // 1. Movable clerestory sun shutter above the left crimson wall (`x = -5.8.. -3.6`):
        //    slides smoothly along Z to modulate direct sun hitting the vivid crimson alcove.
        let shutter_z = -2.2 + angle.cos() * 1.65;
        if let Some(id) = self.shutter_node
            && let Some(mut node) = self.scene.node_mut_by_id(id)
        {
            node.set_position(Vec3::new(-4.55, 5.18, shutter_z));
        }

        // 2. Orbiting / sweeping gallery track flashlight aiming across the Crimson (-X),
        //    Emerald (back-left), and Cobalt (back-right) alcoves while staying strictly left
        //    of the `x = +3.25` dividing wall.
        let lamp_pos = Vec3::new(-0.9 + (angle * 0.5).sin() * 0.65, 4.35, 1.65);
        let sweep_t = 0.5 - 0.5 * angle.cos();
        let aim_target = if sweep_t < 0.5 {
            let u = sweep_t * 2.0;
            Vec3::new(-5.75, 2.2, -1.6).lerp(Vec3::new(-1.05, 2.3, -5.1), u)
        } else {
            let u = (sweep_t - 0.5) * 2.0;
            Vec3::new(-1.05, 2.3, -5.1).lerp(Vec3::new(1.85, 2.2, -5.1), u)
        };
        let spot_dir = (aim_target - lamp_pos).normalize_or(Vec3::NEG_Z);
        if let Some(spot) = self.scene.spot_lights_mut().get_mut(self.spot_index) {
            spot.position = lamp_pos;
            spot.direction = spot_dir;
        }
        if let Some(id) = self.lamp_head_node
            && let Some(mut node) = self.scene.node_mut_by_id(id)
        {
            let rot = Quat::from_rotation_arc(Vec3::NEG_Y, spot_dir);
            node.set_position(lamp_pos).set_rotation(rot);
        }

        // 3. Levitating glowing amber-gold crystal prism inside the cobalt/emerald bay.
        let bob_y = 1.72 + (self.scene.time * 1.6 + phase * TAU).sin() * 0.14;
        let spin = Quat::from_rotation_y(self.scene.time * 0.85 + phase * TAU)
            * Quat::from_rotation_z(0.62)
            * Quat::from_rotation_x(0.62);
        if let Some(id) = self.prism_node
            && let Some(mut node) = self.scene.node_mut_by_id(id)
        {
            node.set_position(Vec3::new(1.85, bob_y, -3.45))
                .set_rotation(spin);
        }
    }

    fn build_scene(&mut self) {
        let (tile_alb, tile_nrm) = build_gallery_surface_textures(0x25a1_7701, true);
        let (plaster_alb, plaster_nrm) = build_gallery_surface_textures(0x9942_cc13, false);

        let tile_tex: TextureId = self.scene.add_texture(tile_alb);
        let tile_normal: TextureId = self.scene.add_texture(tile_nrm);
        let plaster_tex: TextureId = self.scene.add_texture(plaster_alb);
        let plaster_normal: TextureId = self.scene.add_texture(plaster_nrm);

        let travertine_floor = StandardMaterial::dielectric_hex(0xece6da, 0.80)
            .with_albedo_map(tile_tex)
            .with_normal_map(tile_normal)
            .with_normal_scale(0.55)
            .with_uv_scale(5.0, 4.0)
            .with_rim(0.0);

        let pale_plaster = StandardMaterial::dielectric_hex(0xf2eee5, 0.90)
            .with_albedo_map(plaster_tex)
            .with_normal_map(plaster_normal)
            .with_normal_scale(0.42)
            .with_uv_scale(3.0, 2.0)
            .with_rim(0.0);

        let crimson_plaster = StandardMaterial::dielectric_hex(0xdf1d3a, 0.88)
            .with_albedo_map(plaster_tex)
            .with_normal_map(plaster_normal)
            .with_normal_scale(0.45)
            .with_uv_scale(2.5, 2.0)
            .with_rim(0.0);

        let emerald_plaster = StandardMaterial::dielectric_hex(0x14a850, 0.88)
            .with_albedo_map(plaster_tex)
            .with_normal_map(plaster_normal)
            .with_normal_scale(0.45)
            .with_uv_scale(1.8, 2.0)
            .with_rim(0.0);

        let cobalt_plaster = StandardMaterial::dielectric_hex(0x1c58e8, 0.88)
            .with_albedo_map(plaster_tex)
            .with_normal_map(plaster_normal)
            .with_normal_scale(0.45)
            .with_uv_scale(1.8, 2.0)
            .with_rim(0.0);

        let dark_slate = StandardMaterial::dielectric_hex(0x2c313b, 0.82)
            .with_albedo_map(plaster_tex)
            .with_normal_map(plaster_normal)
            .with_normal_scale(0.35)
            .with_uv_scale(2.0, 2.0)
            .with_rim(0.0);

        let brushed_brass = StandardMaterial::metal_hex(0xc89e4b, 0.30);

        let emissive_prism_mat = StandardMaterial::emissive_hex(0xffb83c, 4.2);

        // Restrained low ambient so indirect multi-bounce GI drives shadowed room illumination,
        // while keeping crisp surface texture legibility in the sealed dark inspection chamber.
        let sun_dir = Vec3::new(0.54, 0.81, 0.20).normalize();
        self.scene = std::mem::take(&mut self.scene)
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0x222838, 0.055))
            .with_hemisphere_light(HemisphereLight::new(0x323e56, 0x1a1714, 0.06))
            .with_directional_light(
                DirectionalLight::new(sun_dir, 5.6)
                    .with_color_hex(0xfff1d6)
                    .with_csm(2, 28.0)
                    .with_cast_shadow(true),
            );
        self.scene.environment_intensity = 0.06;
        self.scene.studio_fill_intensity = 0.02;
        self.scene.box_bevel = 0.0;

        // Warm gallery flashlight sweeping across the Crimson / Emerald / Cobalt alcoves.
        self.spot_index = self.scene.add_spot_light(
            SpotLight::look_at(
                Vec3::new(-0.9, 4.35, 1.65),
                Vec3::new(-5.7, 2.2, -1.6),
                0xffe4b5,
                40.0,
                16.0,
                0.56,
            )
            .with_angles(0.24, 0.56)
            .with_cast_shadow(true),
        );

        // Continuous travertine gallery & forecourt floor.
        self.scene.add_mesh(
            Mesh::new(PlaneGeometry::new(15.2, 13.0), travertine_floor).with_xyz(0.0, 0.0, 0.2),
        );

        // Continuous structural back wall sealing the entire gallery (`x in [-6.2, +6.2]`).
        self.scene.add_mesh(
            Mesh::new(BoxGeometry::new(12.5, 5.4, 0.36), pale_plaster).with_xyz(0.0, 2.65, -5.65),
        );

        // Left vivid Crimson alcove wall (`x = -6.0`) receiving direct clerestory sunlight.
        self.scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.42, 5.2, 9.6), crimson_plaster).with_xyz(-6.0, 2.6, -0.8),
        );
        // Back-left Crimson alcove bay (`x in [-5.8, -2.7]`) for lush crimson corner wrap.
        self.scene.add_mesh(
            Mesh::new(BoxGeometry::new(3.1, 5.0, 0.24), crimson_plaster)
                .with_xyz(-4.25, 2.5, -5.42),
        );

        // Back-center Emerald alcove bay & back-right Cobalt alcove bay.
        self.scene.add_mesh(
            Mesh::new(BoxGeometry::new(2.65, 5.0, 0.24), emerald_plaster)
                .with_xyz(-1.15, 2.5, -5.42),
        );
        self.scene.add_mesh(
            Mesh::new(BoxGeometry::new(2.55, 5.0, 0.24), cobalt_plaster).with_xyz(1.78, 2.5, -5.42),
        );
        // Pale travertine pilasters framing all three colored alcoves.
        for &px in &[-5.75, -2.58, 0.34, 3.12] {
            self.scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.34, 5.2, 0.56), pale_plaster).with_xyz(px, 2.6, -5.32),
            );
        }

        // CRITICAL CHEBYSHEV TEST: Thin `0.26 m` pale plaster dividing partition wall at `x = +3.25`
        // separating the vivid Cobalt/Emissive bay (`x < +3.12`) from the sealed shadowed right
        // inspection chamber (`x in [+3.38, +6.0]`). Ends cleanly at `z = +2.4` so the viewer sees
        // both sides of the partition and the inspection sculpture inside the dark right chamber.
        self.scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.26, 5.2, 8.0), pale_plaster).with_xyz(3.25, 2.6, -1.55),
        );

        // Sealed shadowed right inspection chamber (`x in [+3.38, +6.0]`): outer right slate wall.
        self.scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.42, 5.2, 9.6), dark_slate).with_xyz(6.05, 2.6, -0.8),
        );

        // Coffered ceiling roof slab covering `x in [-3.45, +6.25]` completely (leaving a sunlit
        // clerestory skylight slot over `x in [-5.8, -3.5]` so direct sun ONLY strikes the left
        // Crimson wall while the central sculpture & right chamber stay in direct shadow!).
        self.scene.add_mesh(
            Mesh::new(BoxGeometry::new(9.75, 0.42, 9.8), pale_plaster).with_xyz(1.40, 5.32, -0.8),
        );
        // Outer skylight curb beam & upper clerestory light-well fascia framing the sunlit slot.
        self.scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.55, 0.45, 9.8), dark_slate).with_xyz(-6.0, 5.32, -0.8),
        );
        self.scene.add_mesh(
            Mesh::new(BoxGeometry::new(3.2, 1.4, 0.36), pale_plaster).with_xyz(-4.65, 6.0, -5.55),
        );
        self.scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.36, 1.6, 9.8), pale_plaster).with_xyz(-6.05, 6.1, -0.8),
        );
        // Transverse ceiling coffer ribs.
        for &rz in &[-4.2, -1.6, 1.0, 3.4] {
            self.scene.add_mesh(
                Mesh::new(BoxGeometry::new(9.4, 0.28, 0.34), pale_plaster).with_xyz(1.35, 5.02, rz),
            );
        }

        // Movable sunlit clerestory shutter sliding over the left skylight opening.
        self.shutter_node = Some(self.scene.add_mesh(
            Mesh::new(BoxGeometry::new(2.35, 0.24, 3.6), dark_slate).with_xyz(-4.55, 5.18, -1.2),
        ));

        // Central white matte plaster hero sculpture sitting in direct roof shadow:
        // its left side catches warm Crimson bounce while its right side catches Emerald & Cobalt!
        self.scene.add_mesh(
            Mesh::new(BoxGeometry::new(1.55, 0.24, 1.55), pale_plaster).with_xyz(-1.25, 0.12, -1.2),
        );
        self.scene.add_mesh(
            Mesh::new(BoxGeometry::new(1.05, 1.10, 1.05), pale_plaster).with_xyz(-1.25, 0.79, -1.2),
        );
        self.scene.add_mesh(
            Mesh::new(SphereGeometry::new(0.62, 32), pale_plaster).with_xyz(-1.25, 1.96, -1.2),
        );
        self.scene.add_mesh(
            Mesh::new(TorusGeometry::new(0.86, 0.08, 16, 48), pale_plaster)
                .with_xyz(-1.25, 1.96, -1.2)
                .with_rotation(Quat::from_rotation_x(0.82) * Quat::from_rotation_y(0.35)),
        );

        // Low white matte plaster gallery bench in front of the Emerald/Cobalt alcoves.
        self.scene.add_mesh(
            Mesh::new(BoxGeometry::new(2.4, 0.42, 0.85), pale_plaster).with_xyz(0.45, 0.21, -2.95),
        );

        // Levitating glowing amber-gold emissive crystal prism in the Cobalt alcove bay.
        self.prism_node = Some(
            self.scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.56, 0.56, 0.56), emissive_prism_mat)
                    .with_xyz(1.85, 1.72, -3.45)
                    .with_cast_shadow(false),
            ),
        );
        self.scene.add_mesh(
            Mesh::new(CylinderGeometry::uniform(0.34, 0.76, 20), dark_slate)
                .with_xyz(1.85, 0.38, -3.45),
        );

        // White matte plaster inspection column & sphere inside the sealed shadowed right chamber
        // (`x = +4.45, z = +0.55`) visible right beside the `0.26 m` dividing wall: proves zero
        // Chebyshev light leak from the bright gallery next door!
        self.scene.add_mesh(
            Mesh::new(CylinderGeometry::uniform(0.34, 1.35, 24), pale_plaster)
                .with_xyz(4.45, 0.675, 0.55),
        );
        self.scene.add_mesh(
            Mesh::new(SphereGeometry::new(0.44, 28), pale_plaster).with_xyz(4.45, 1.80, 0.55),
        );

        // Articulated brass track-spotlight housing suspended from the ceiling.
        self.lamp_head_node = Some(
            self.scene.add_mesh(
                Mesh::new(CylinderGeometry::uniform(0.16, 0.42, 16), brushed_brass)
                    .with_xyz(-0.9, 4.35, 1.65)
                    .with_cast_shadow(false),
            ),
        );

        self.sync_dynamic_actors();
        self.sync_gi_config();
    }
}

impl FeatureScene for DynamicWorldGi {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !self.animate || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.scene.time += dt;
        self.move_light = (self.move_light + dt * 0.085).fract();
        self.sync_dynamic_actors();
        self.sync_gi_config();
    }

    fn is_animating(&self) -> bool {
        self.animate
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::slider(
                "intensity",
                "Intensity",
                self.intensity,
                INTENSITY_RANGE.0,
                INTENSITY_RANGE.1,
            ),
            Control::slider(
                "hysteresis",
                "Hysteresis",
                self.hysteresis,
                HYSTERESIS_RANGE.0,
                HYSTERESIS_RANGE.1,
            ),
            Control::slider(
                "move-light",
                "Move Light",
                self.move_light,
                MOVE_LIGHT_RANGE.0,
                MOVE_LIGHT_RANGE.1,
            ),
            Control::toggle("debug-probes", "Debug Probes", self.debug_probes)
                .with_hint("Show 3D octahedral irradiance probe spheres"),
            Control::toggle("animate", "Animate", self.animate)
                .with_hint("Sweep shutter, spotlight & emissive prism"),
        ]
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new("Probes", "10×4×8 (320)"),
            Readout::new("Atlases", "8×8 Irr + 16×16 Cheb"),
            Readout::new("Intensity", format!("{:.2}×", self.intensity)),
        ]
    }

    fn apply(&mut self, id: &str, input: ControlInput<'_>) {
        match (id, input) {
            ("intensity", ControlInput::Slider(v)) if v.is_finite() => {
                self.intensity = v.clamp(INTENSITY_RANGE.0, INTENSITY_RANGE.1);
                self.sync_gi_config();
            }
            ("hysteresis", ControlInput::Slider(v)) if v.is_finite() => {
                self.hysteresis = v.clamp(HYSTERESIS_RANGE.0, HYSTERESIS_RANGE.1);
                self.sync_gi_config();
            }
            ("move-light", ControlInput::Slider(v)) if v.is_finite() => {
                self.move_light = v.clamp(MOVE_LIGHT_RANGE.0, MOVE_LIGHT_RANGE.1);
                self.sync_dynamic_actors();
            }
            ("debug-probes", ControlInput::Toggle(on)) => {
                self.debug_probes = on;
                self.sync_gi_config();
            }
            ("animate", ControlInput::Toggle(on)) => {
                self.animate = on;
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_gi_scene_steps_and_updates_all_controls() {
        let mut demo = DynamicWorldGi::new();
        assert_eq!(DynamicWorldGi::INFO.id, "dynamic-gi");
        assert_eq!(DynamicWorldGi::INFO.title, "Dynamic World GI");
        assert!(demo.is_animating());

        demo.step(0.4);
        assert!((demo.scene().time - 0.4).abs() < 1e-5);

        demo.apply("intensity", ControlInput::Slider(2.1));
        demo.apply("hysteresis", ControlInput::Slider(0.75));
        demo.apply("move-light", ControlInput::Slider(0.65));
        demo.apply("debug-probes", ControlInput::Toggle(true));
        demo.apply("animate", ControlInput::Toggle(false));
        assert!(!demo.is_animating());

        #[cfg(feature = "dynamic-gi")]
        {
            let cfg = demo
                .scene()
                .dynamic_gi()
                .expect("dynamic GI config attached");
            assert!((cfg.irradiance_intensity - 2.1).abs() < 1e-5);
            assert!((cfg.hysteresis - 0.75).abs() < 1e-5);
            assert!(cfg.debug_probes);
        }
    }
}
