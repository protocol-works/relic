//! Feature scene `dynamic-gi`: museum-grade architectural gallery with a sunlit Venetian
//! terracotta colonnade wall, deep recessed botanical-emerald and ultramarine-lapis fresco
//! alcoves set into dressed travertine-limestone masonry piers, honed Roman travertine tile floor,
//! coffered ceiling with a movable clerestory sun shutter, ceiling-track articulated bronze
//! spotlight, levitating glowing amber star crystal, and a thin `0.26 m` dividing partition wall
//! isolating a sealed dark right inspection chamber (`--features dynamic-gi`).

use std::f32::consts::{FRAC_PI_2, TAU};

#[cfg(feature = "dynamic-gi")]
use relic_core::DynamicGiConfig;
use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, CylinderGeometry, DirectionalLight, Geometry, HemisphereLight, Mesh,
    NodeId, PlaneGeometry, Scene, SphereGeometry, SpotLight, StandardMaterial, Texture2D,
    TextureFilter, TextureId, TextureWrap, TorusGeometry,
};

use super::{Control, ControlInput, FeatureInfo, FeatureScene, FeatureToneMapping, Readout};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x080b10;
const INTENSITY_RANGE: (f32, f32) = (0.0, 3.0);
const HYSTERESIS_RANGE: (f32, f32) = (0.0, 0.97);
const MOVE_LIGHT_RANGE: (f32, f32) = (0.0, 1.0);

const DEFAULT_INTENSITY: f32 = 1.58;
const DEFAULT_HYSTERESIS: f32 = 0.86;
const DEFAULT_MOVE_LIGHT: f32 = 0.24;

#[derive(Clone, Copy)]
enum SurfacePattern {
    TravertineTiles,
    VenetianPlaster,
    FlutedStone,
}

/// Builds a deterministic `256 × 256` seamless architectural albedo + tangent-space normal map
/// pair for honed Roman travertine tiles, troweled Venetian lime plaster, or dressed fluted stone.
fn build_gallery_surface_textures(seed: u32, pattern: SurfacePattern) -> (Texture2D, Texture2D) {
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

    let smooth_noise = |u: f32, v: f32, freq: i32, s: u32| -> f32 {
        let (fx, fy) = (u * freq as f32, v * freq as f32);
        let (x0, y0) = (fx.floor() as i32, fy.floor() as i32);
        let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
        let (sx, sy) = (tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty));
        let w = |c: i32| c.rem_euclid(freq);
        let a = hash2(w(x0), w(y0), s) + (hash2(w(x0 + 1), w(y0), s) - hash2(w(x0), w(y0), s)) * sx;
        let b = hash2(w(x0), w(y0 + 1), s)
            + (hash2(w(x0 + 1), w(y0 + 1), s) - hash2(w(x0), w(y0 + 1), s)) * sx;
        a + (b - a) * sy
    };

    for py in 0..N {
        let v = py as f32 / N as f32;
        for px in 0..N {
            let u = px as f32 / N as f32;
            let n_low = smooth_noise(u, v, 6, seed);
            let n_mid = smooth_noise(u, v, 18, seed.wrapping_add(53));
            let n_hi = smooth_noise(u, v, 48, seed.wrapping_add(131));
            let grain = hash2(px as i32, py as i32, seed.wrapping_add(211));

            let (shade, h, warm_tint) = match pattern {
                SurfacePattern::TravertineTiles => {
                    let (gx, gy) = ((u * 4.0).fract(), (v * 4.0).fract());
                    let tile_id = hash2(
                        (u * 4.0).floor() as i32,
                        (v * 4.0).floor() as i32,
                        seed ^ 0x5a,
                    );
                    let border = gx.min(1.0 - gx).min(gy.min(1.0 - gy));
                    if border < 0.013 {
                        (0.68 + 0.06 * grain, 0.18 + 0.06 * grain, 0.97)
                    } else {
                        let bevel = ((border - 0.013) * 45.0).clamp(0.0, 1.0);
                        let strata =
                            ((u * 3.0 + v * 7.0 + n_low * 0.85 + tile_id * 1.4) * TAU).sin();
                        let pores = (n_hi - 0.68).max(0.0) * 0.22;
                        let s = 0.86 + 0.06 * tile_id + 0.045 * strata + 0.03 * n_mid - pores
                            + 0.015 * grain;
                        let hh =
                            0.35 + 0.28 * bevel + 0.10 * tile_id + 0.08 * strata + 0.07 * n_mid
                                - pores * 1.4;
                        (s, hh, 0.985 + 0.015 * strata)
                    }
                }
                SurfacePattern::VenetianPlaster => {
                    let sweep1 = ((u * 2.0 - v + n_low * 0.55) * TAU).cos() * 0.032;
                    let sweep2 = ((u * 4.0 + v * 3.0 + n_mid * 0.40) * TAU).sin() * 0.018;
                    let s = 0.91 + 0.045 * n_low + 0.03 * n_mid + 0.02 * n_hi + sweep1 + sweep2;
                    let hh =
                        0.50 + 0.20 * n_low + 0.14 * n_mid + 0.08 * n_hi + (sweep1 + sweep2) * 2.2;
                    (s, hh, 0.99)
                }
                SurfacePattern::FlutedStone => {
                    let carve = (u * 24.0 * TAU).cos() * 0.5 + 0.5;
                    (
                        0.89 + 0.07 * carve + 0.03 * n_mid + 0.015 * grain,
                        0.22 + 0.58 * carve + 0.08 * n_mid + 0.04 * grain,
                        0.99,
                    )
                }
            };

            height[py * N + px] = h.clamp(0.0, 1.0);
            let base_c = shade.clamp(0.0, 1.0) * 255.0;
            let idx = (py * N + px) * 4;
            albedo[idx] = base_c.round() as u8;
            albedo[idx + 1] = (base_c * 0.992).clamp(0.0, 255.0).round() as u8;
            albedo[idx + 2] = (base_c * warm_tint * 0.975).clamp(0.0, 255.0).round() as u8;
            albedo[idx + 3] = 255;
        }
    }

    let strength = match pattern {
        SurfacePattern::TravertineTiles => 1.65,
        SurfacePattern::VenetianPlaster => 1.15,
        SurfacePattern::FlutedStone => 1.85,
    };
    for py in 0..N {
        let (ym, yp) = ((py + N - 1) % N, (py + 1) % N);
        for px in 0..N {
            let (xm, xp) = ((px + N - 1) % N, (px + 1) % N);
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

    let make_tex = |data, srgb: bool| {
        let base = if srgb {
            Texture2D::from_rgba8(N as u32, N as u32, data)
        } else {
            Texture2D::from_linear_rgba8(N as u32, N as u32, data)
        };
        base.with_wrap(TextureWrap::Repeat)
            .with_filter(TextureFilter::Linear)
            .with_anisotropy(8)
    };
    (make_tex(albedo, true), make_tex(normal, false))
}

/// Museum-grade architectural gallery demonstrating world-space DDGI-lite multi-bounce color
/// bleeding and Chebyshev thin-wall leak suppression.
#[derive(Clone, Debug)]
pub struct DynamicWorldGi {
    scene: Scene,
    intensity: f32,
    hysteresis: f32,
    move_light: f32,
    lumen_lite: bool,
    debug_probes: bool,
    animate: bool,
    shutter_node: Option<NodeId>,
    prism_a_node: Option<NodeId>,
    prism_b_node: Option<NodeId>,
    lamp_carriage_node: Option<NodeId>,
    lamp_stem_node: Option<NodeId>,
    lamp_head_node: Option<NodeId>,
    lamp_lens_node: Option<NodeId>,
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
            focus: Vec3::new(0.18, 2.22, -1.15),
            yaw: -0.035,
            pitch: 0.075,
            distance: 9.15,
            fov_y: 0.67,
        },
    };

    /// Constructs the museum gallery, recessed fresco alcoves, dividing wall, and probe volume.
    pub fn new() -> Self {
        let mut demo = Self {
            scene: Scene::new(),
            intensity: DEFAULT_INTENSITY,
            hysteresis: DEFAULT_HYSTERESIS,
            move_light: DEFAULT_MOVE_LIGHT,
            lumen_lite: true,
            debug_probes: false,
            animate: true,
            shutter_node: None,
            prism_a_node: None,
            prism_b_node: None,
            lamp_carriage_node: None,
            lamp_stem_node: None,
            lamp_head_node: None,
            lamp_lens_node: None,
            spot_index: 0,
        };
        demo.build_scene();
        demo
    }

    fn add_box(&mut self, size: [f32; 3], mat: StandardMaterial, pos: [f32; 3]) -> NodeId {
        self.add_part(BoxGeometry::new(size[0], size[1], size[2]), mat, pos)
    }

    fn add_part(&mut self, geom: Geometry, mat: StandardMaterial, pos: [f32; 3]) -> NodeId {
        self.scene
            .add_mesh(Mesh::new(geom, mat).with_xyz(pos[0], pos[1], pos[2]))
    }

    fn add_fixture(&mut self, geom: Geometry, mat: StandardMaterial, pos: [f32; 3]) -> NodeId {
        self.scene.add_mesh(
            Mesh::new(geom, mat)
                .with_xyz(pos[0], pos[1], pos[2])
                .with_cast_shadow(false),
        )
    }

    fn sync_gi_config(&mut self) {
        #[cfg(feature = "dynamic-gi")]
        {
            let cfg = DynamicGiConfig::new()
                .with_enabled(true)
                .with_grid_dims([10, 4, 8])
                .with_probe_spacing([1.22, 1.30, 1.18])
                .with_origin([0.0, 2.40, -1.12])
                .with_follow_camera(false)
                .with_hysteresis(self.hysteresis)
                .with_irradiance_intensity(self.intensity)
                .with_normal_bias(0.18)
                .with_view_bias(0.12)
                .with_rays_per_probe(64)
                .with_max_ray_distance(20.0)
                .with_sky_intensity(0.12)
                .with_bounce_intensity(0.84)
                .with_specular_intensity(if self.lumen_lite { 0.45 } else { 0.0 })
                .with_contact_gi_intensity(if self.lumen_lite { 0.75 } else { 0.0 })
                .with_contact_gi_radius(1.5)
                .with_debug_probes(self.debug_probes)
                .with_debug_probe_radius(0.12);
            self.scene.set_dynamic_gi(Some(cfg));
        }
    }

    fn sync_dynamic_actors(&mut self) {
        let phase = self.move_light.clamp(0.0, 1.0);
        let angle = phase * TAU;

        // 1. Movable clerestory sun shutter riding along the left skylight track (`x = -4.64`):
        //    modulates the golden sun shaft washing the Venetian terracotta colonnade wall.
        let shutter_z = -2.35 + angle.cos() * 1.65;
        if let Some(id) = self.shutter_node
            && let Some(mut node) = self.scene.node_mut_by_id(id)
        {
            node.set_position(Vec3::new(-4.64, 5.28, shutter_z));
        }

        // 2. Ceiling-mounted bronze track spotlight gliding along its rail and sweeping across
        //    the Terracotta (-X), Verdigris Emerald (center), and Ultramarine Lapis (right) alcoves.
        let lamp_x = -0.85 + (angle * 0.5).sin() * 0.72;
        let lamp_pos = Vec3::new(lamp_x, 4.38, 1.55);
        let sweep_t = 0.5 - 0.5 * angle.cos();
        let aim_target = if sweep_t < 0.5 {
            Vec3::new(-5.72, 2.25, -1.55).lerp(Vec3::new(-0.92, 2.35, -5.35), sweep_t * 2.0)
        } else {
            Vec3::new(-0.92, 2.35, -5.35).lerp(Vec3::new(1.86, 2.30, -5.35), (sweep_t - 0.5) * 2.0)
        };
        let spot_dir = (aim_target - lamp_pos).normalize_or(Vec3::NEG_Z);
        if let Some(spot) = self.scene.spot_lights_mut().get_mut(self.spot_index) {
            spot.position = lamp_pos + spot_dir * 0.16;
            spot.direction = spot_dir;
        }
        if let Some(id) = self.lamp_carriage_node
            && let Some(mut node) = self.scene.node_mut_by_id(id)
        {
            node.set_position(Vec3::new(lamp_x, 4.89, 1.55));
        }
        if let Some(id) = self.lamp_stem_node
            && let Some(mut node) = self.scene.node_mut_by_id(id)
        {
            node.set_position(Vec3::new(lamp_x, 4.65, 1.55));
        }
        let head_rot = Quat::from_rotation_arc(Vec3::NEG_Y, spot_dir);
        if let Some(id) = self.lamp_head_node
            && let Some(mut node) = self.scene.node_mut_by_id(id)
        {
            node.set_position(lamp_pos).set_rotation(head_rot);
        }
        if let Some(id) = self.lamp_lens_node
            && let Some(mut node) = self.scene.node_mut_by_id(id)
        {
            node.set_position(lamp_pos + spot_dir * 0.195)
                .set_rotation(head_rot);
        }

        // 3. Compound glowing amber-gold star crystal levitating in the Ultramarine alcove bay.
        let bob_y = 1.72 + (self.scene.time * 1.6 + phase * TAU).sin() * 0.11;
        let base_spin = Quat::from_rotation_y(self.scene.time * 0.85 + phase * TAU);
        let spin_a = base_spin * Quat::from_rotation_z(0.62) * Quat::from_rotation_x(0.62);
        let spin_b = base_spin * Quat::from_rotation_y(0.785) * Quat::from_rotation_x(-0.62);
        if let Some(id) = self.prism_a_node
            && let Some(mut node) = self.scene.node_mut_by_id(id)
        {
            node.set_position(Vec3::new(1.86, bob_y, -3.55))
                .set_rotation(spin_a);
        }
        if let Some(id) = self.prism_b_node
            && let Some(mut node) = self.scene.node_mut_by_id(id)
        {
            node.set_position(Vec3::new(1.86, bob_y, -3.55))
                .set_rotation(spin_b);
        }
    }

    fn build_scene(&mut self) {
        let (tile_alb, tile_nrm) =
            build_gallery_surface_textures(0x25a1_7701, SurfacePattern::TravertineTiles);
        let (plaster_alb, plaster_nrm) =
            build_gallery_surface_textures(0x9942_cc13, SurfacePattern::VenetianPlaster);
        let (flute_alb, flute_nrm) =
            build_gallery_surface_textures(0x61d0_44e9, SurfacePattern::FlutedStone);

        let tile_tex: TextureId = self.scene.add_texture(tile_alb);
        let tile_normal: TextureId = self.scene.add_texture(tile_nrm);
        let plaster_tex: TextureId = self.scene.add_texture(plaster_alb);
        let plaster_normal: TextureId = self.scene.add_texture(plaster_nrm);
        let flute_tex: TextureId = self.scene.add_texture(flute_alb);
        let flute_normal: TextureId = self.scene.add_texture(flute_nrm);

        let mk_plaster = |hex: u32, rough: f32, ns: f32, uvs: (f32, f32)| {
            StandardMaterial::dielectric_hex(hex, rough)
                .with_albedo_map(plaster_tex)
                .with_normal_map(plaster_normal)
                .with_normal_scale(ns)
                .with_uv_scale(uvs.0, uvs.1)
                .with_rim(0.0)
        };
        let mk_fluted = |hex: u32, rough: f32, uvs: (f32, f32)| {
            StandardMaterial::dielectric_hex(hex, rough)
                .with_albedo_map(flute_tex)
                .with_normal_map(flute_normal)
                .with_normal_scale(0.45)
                .with_uv_scale(uvs.0, uvs.1)
                .with_rim(0.0)
        };

        let travertine_floor = StandardMaterial::dielectric_hex(0xede5d7, 0.72)
            .with_albedo_map(tile_tex)
            .with_normal_map(tile_normal)
            .with_normal_scale(0.50)
            .with_uv_scale(4.5, 4.0)
            .with_rim(0.0);
        let ivory_limestone = mk_plaster(0xf2ede3, 0.87, 0.36, (2.8, 2.0));
        let fluted_limestone = mk_fluted(0xf0eadf, 0.84, (1.5, 1.0));
        let carrara_marble = mk_plaster(0xf6f3ec, 0.58, 0.16, (2.0, 2.0));
        let terracotta_fresco = mk_plaster(0xd63226, 0.85, 0.42, (2.4, 2.0));
        let verdigris_fresco = mk_plaster(0x1b8352, 0.85, 0.42, (1.8, 2.0));
        let ultramarine_fresco = mk_plaster(0x1e4dc2, 0.85, 0.42, (1.8, 2.0));
        let charcoal_basalt = mk_plaster(0x303642, 0.78, 0.32, (2.2, 2.0));
        let fluted_basalt = mk_fluted(0x2d333e, 0.74, (1.2, 1.0));

        let aged_bronze = StandardMaterial::metal_hex(0xc4974e, 0.30);
        let track_bronze = StandardMaterial::metal_hex(0x886b40, 0.35);
        let emissive_prism_mat = StandardMaterial::emissive_hex(0xffba42, 3.6);
        let spot_lens_mat = StandardMaterial::emissive_hex(0xffe7bd, 6.5);

        // Tight 16 m CSM frustum keeps the clerestory sun shaft edge crisp on the terracotta wall.
        let sun_dir = Vec3::new(0.57, 0.81, -0.14).normalize();
        self.scene = std::mem::take(&mut self.scene)
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0x2d3444, 0.068))
            .with_hemisphere_light(HemisphereLight::new(0x3e4b64, 0x201d19, 0.068))
            .with_directional_light(
                DirectionalLight::new(sun_dir, 7.8)
                    .with_color_hex(0xfff1d8)
                    .with_csm(2, 16.0)
                    .with_cast_shadow(true),
            );
        self.scene.environment_intensity = 0.055;
        self.scene.studio_fill_intensity = 0.015;
        self.scene.box_bevel = 0.0;

        self.spot_index = self.scene.add_spot_light(
            SpotLight::look_at(
                Vec3::new(-0.85, 4.38, 1.55),
                Vec3::new(-5.72, 2.25, -1.55),
                0xffe4b6,
                46.0,
                16.0,
                0.56,
            )
            .with_angles(0.25, 0.56)
            .with_cast_shadow(true),
        );

        // 1. Honed Roman travertine floor slab & continuous structural back wall (`z = -5.82`).
        self.add_box([13.2, 0.34, 11.6], travertine_floor, [0.0, -0.17, -0.70]);
        self.add_box([12.6, 5.65, 0.36], ivory_limestone, [0.0, 2.74, -5.82]);

        // 2. Single-sided `-Z`-facing architectural fourth-wall cutaway planes: hardware backface
        //    culling keeps them 100% transparent to the viewer camera (`z > 4.4`) while enclosing
        //    probe raytracing (`cs_ddgi_trace`) so main-gallery light bounces naturally off the
        //    fourth wall and the right inspection chamber stays 100% sealed on all 6 sides!
        let inward_z = Quat::from_rotation_x(-FRAC_PI_2);
        self.scene.add_mesh(
            Mesh::new(PlaneGeometry::new(9.10, 5.30), ivory_limestone)
                .with_xyz(-1.35, 2.62, 3.50)
                .with_rotation(inward_z)
                .with_cast_shadow(false),
        );
        self.scene.add_mesh(
            Mesh::new(PlaneGeometry::new(2.74, 5.30), charcoal_basalt)
                .with_xyz(4.64, 2.62, 3.50)
                .with_rotation(inward_z)
                .with_cast_shadow(false),
        );
        self.scene.add_mesh(
            Mesh::new(PlaneGeometry::new(5.30, 0.92), charcoal_basalt)
                .with_xyz(3.38, 2.62, 3.05)
                .with_rotation(Quat::from_rotation_z(-FRAC_PI_2))
                .with_cast_shadow(false),
        );

        // 3. Sunlit left Pompeian Terracotta colonnade wall (`x = -5.96`) + travertine baseboard.
        self.add_box([0.38, 5.36, 10.3], terracotta_fresco, [-5.96, 2.64, -0.75]);
        self.add_box([0.14, 0.24, 10.1], ivory_limestone, [-5.72, 0.12, -0.75]);

        // 4. Deep recessed architectural fresco alcoves (`z = -5.58`) set `0.42 m` back behind
        //    wide travertine masonry piers (`0.54 m`), deep limestone side-jambs, wainscot sill
        //    dado, recessed coffer soffit, and unbroken classical architrave frieze.
        self.add_box([9.10, 0.34, 0.56], ivory_limestone, [-1.30, 0.17, -5.42]);
        self.add_box([9.10, 0.54, 0.58], ivory_limestone, [-1.30, 4.96, -5.40]);
        self.add_box([8.90, 0.16, 0.48], ivory_limestone, [-1.30, 4.62, -5.44]);
        self.add_box([2.60, 4.24, 0.16], terracotta_fresco, [-4.18, 2.44, -5.58]);
        self.add_box([2.26, 4.24, 0.16], verdigris_fresco, [-0.92, 2.44, -5.58]);
        self.add_box([2.12, 4.24, 0.16], ultramarine_fresco, [1.86, 2.44, -5.58]);
        for &(px, pw) in &[(-5.58, 0.38), (-2.55, 0.62), (0.48, 0.58), (3.02, 0.38)] {
            self.add_box([pw, 4.38, 0.52], ivory_limestone, [px, 2.48, -5.42]);
            self.add_box([pw * 0.58, 4.38, 0.60], fluted_limestone, [px, 2.48, -5.36]);
        }

        // Classical Carrara marble museum amphora on a cantilevered stone console centered cleanly
        // inside the Verdigris alcove (`x = -0.72`, unobstructed to the right of the hero rings!).
        let ux = -0.72;
        self.add_box([0.68, 0.11, 0.40], ivory_limestone, [ux, 1.30, -5.30]);
        self.add_box([0.46, 0.14, 0.30], ivory_limestone, [ux, 1.18, -5.35]);
        self.add_part(
            CylinderGeometry::new(0.13, 0.18, 0.14, 40),
            carrara_marble,
            [ux, 1.42, -5.28],
        );
        self.add_part(
            SphereGeometry::new(0.23, 48),
            carrara_marble,
            [ux, 1.70, -5.28],
        );
        self.add_part(
            CylinderGeometry::new(0.12, 0.085, 0.24, 40),
            carrara_marble,
            [ux, 2.00, -5.28],
        );
        self.add_part(
            CylinderGeometry::new(0.16, 0.12, 0.045, 40),
            aged_bronze,
            [ux, 2.14, -5.28],
        );

        // 5. Thin `0.26 m` limestone dividing partition wall (`x = +3.25`) + baseboards.
        self.add_box([0.26, 5.26, 8.30], ivory_limestone, [3.25, 2.61, -1.55]);
        self.add_box([0.34, 0.22, 8.34], ivory_limestone, [3.25, 0.11, -1.55]);

        // 6. Sealed shadowed right inspection chamber (`x in [+3.38, +5.83]`): architectural
        //    slate outer wall, baseboard, and upper proscenium header lintel.
        self.add_box([0.38, 5.36, 10.3], charcoal_basalt, [6.02, 2.64, -0.75]);
        self.add_box([0.12, 0.22, 10.1], charcoal_basalt, [5.79, 0.11, -0.75]);
        self.add_box([2.55, 0.86, 0.30], ivory_limestone, [4.65, 4.78, 2.54]);

        // 7. Coffered ceiling slab & framed clerestory skylight well (`x in [-5.77, -3.56]`):
        //    every coffer rib terminates cleanly into the skylight girder or dividing wall.
        self.add_box([9.74, 0.38, 10.4], ivory_limestone, [1.38, 5.38, -0.75]);
        self.add_box([2.60, 0.38, 0.85], terracotta_fresco, [-4.80, 5.38, -5.52]);
        self.add_box([2.60, 0.38, 1.65], ivory_limestone, [-4.80, 5.38, 3.62]);
        self.add_box([0.28, 0.42, 10.3], ivory_limestone, [-3.48, 5.15, -0.75]);
        self.add_box([0.42, 0.44, 10.3], terracotta_fresco, [-5.96, 5.36, -0.75]);
        self.add_box([2.85, 1.15, 0.34], ivory_limestone, [-4.75, 5.95, -5.72]);
        self.add_box([0.34, 1.25, 10.3], ivory_limestone, [-6.02, 6.00, -0.75]);
        self.add_box([0.24, 0.24, 9.9], ivory_limestone, [-0.12, 5.08, -0.75]);
        for &rz in &[-4.15, -1.70, 0.75, 3.15] {
            self.add_box([6.48, 0.26, 0.30], ivory_limestone, [-0.11, 5.07, rz]);
            self.add_box([2.46, 0.24, 0.30], ivory_limestone, [4.61, 5.08, rz]);
        }

        // Movable clerestory sun shutter modulating the golden sun shaft on the terracotta wall.
        self.shutter_node =
            Some(self.add_box([2.22, 0.16, 2.35], charcoal_basalt, [-4.64, 5.28, -2.2]));

        // 8. Ceiling-mounted champagne-bronze lighting track rail, stanchions, carriage, stem,
        //    articulated spotlight canister, and recessed glowing emitter lens.
        self.add_fixture(
            BoxGeometry::new(2.16, 0.07, 0.11),
            track_bronze,
            [-0.85, 4.94, 1.55],
        );
        for &sx in &[-1.72, 0.02] {
            self.add_fixture(
                CylinderGeometry::uniform(0.028, 0.24, 16),
                track_bronze,
                [sx, 5.08, 1.55],
            );
        }
        self.lamp_carriage_node = Some(self.add_fixture(
            BoxGeometry::new(0.18, 0.08, 0.15),
            track_bronze,
            [-0.85, 4.89, 1.55],
        ));
        self.lamp_stem_node = Some(self.add_fixture(
            CylinderGeometry::uniform(0.032, 0.46, 20),
            track_bronze,
            [-0.85, 4.65, 1.55],
        ));
        self.lamp_head_node = Some(self.add_fixture(
            CylinderGeometry::new(0.13, 0.16, 0.40, 32),
            aged_bronze,
            [-0.85, 4.38, 1.55],
        ));
        self.lamp_lens_node = Some(self.add_fixture(
            CylinderGeometry::uniform(0.125, 0.025, 32),
            spot_lens_mat,
            [-0.85, 4.20, 1.55],
        ));

        // 9. Central Carrara marble hero armillary sculpture on a stepped museum plinth (`-1.62`),
        //    positioned in roof shadow to catch warm terracotta bounce on its left and cool
        //    emerald/ultramarine + amber bounce on its right with clean alcove separation.
        let (hx, hz) = (-1.62, -1.02);
        self.add_box([1.52, 0.18, 1.52], ivory_limestone, [hx, 0.09, hz]);
        self.add_box([1.16, 0.08, 1.16], charcoal_basalt, [hx, 0.22, hz]);
        self.add_box([1.08, 0.94, 1.08], ivory_limestone, [hx, 0.73, hz]);
        self.add_box([1.20, 0.10, 1.20], ivory_limestone, [hx, 1.25, hz]);
        self.add_part(
            CylinderGeometry::new(0.28, 0.38, 0.16, 48),
            carrara_marble,
            [hx, 1.38, hz],
        );
        self.add_part(
            SphereGeometry::new(0.58, 64),
            carrara_marble,
            [hx, 2.02, hz],
        );
        self.scene.add_mesh(
            Mesh::new(TorusGeometry::new(0.82, 0.066, 28, 72), carrara_marble)
                .with_xyz(hx, 2.02, hz)
                .with_rotation(Quat::from_rotation_x(0.80) * Quat::from_rotation_y(0.34)),
        );
        self.scene.add_mesh(
            Mesh::new(TorusGeometry::new(0.69, 0.024, 20, 64), aged_bronze)
                .with_xyz(hx, 2.02, hz)
                .with_rotation(Quat::from_rotation_x(-0.56) * Quat::from_rotation_z(0.46)),
        );

        // 10. Cantilevered limestone & basalt gallery bench.
        for &bx in &[-0.38, 1.06] {
            self.add_box([0.26, 0.32, 0.64], charcoal_basalt, [bx, 0.16, -2.98]);
        }
        self.add_box([2.20, 0.13, 0.78], ivory_limestone, [0.34, 0.385, -2.98]);

        // 11. Compound glowing amber-gold star crystal over a fluted basalt & bronze pedestal.
        self.add_part(
            CylinderGeometry::uniform(0.38, 0.10, 48),
            charcoal_basalt,
            [1.86, 0.05, -3.55],
        );
        self.add_part(
            CylinderGeometry::uniform(0.31, 0.74, 48),
            fluted_basalt,
            [1.86, 0.47, -3.55],
        );
        self.add_part(
            CylinderGeometry::uniform(0.34, 0.05, 48),
            aged_bronze,
            [1.86, 0.865, -3.55],
        );
        self.prism_a_node = Some(self.add_fixture(
            BoxGeometry::new(0.44, 0.44, 0.44),
            emissive_prism_mat,
            [1.86, 1.72, -3.55],
        ));
        self.prism_b_node = Some(self.add_fixture(
            BoxGeometry::new(0.44, 0.44, 0.44),
            emissive_prism_mat,
            [1.86, 1.72, -3.55],
        ));

        // 12. Fluted limestone pedestal & 64-segment Carrara marble inspection sphere inside the
        //     sealed dark right chamber (`x = 4.48, z = 0.42`) right beside the `0.26 m` wall.
        let (rx, rz) = (4.48, 0.42);
        self.add_box([0.84, 0.14, 0.84], ivory_limestone, [rx, 0.07, rz]);
        self.add_part(
            CylinderGeometry::uniform(0.32, 1.16, 64),
            fluted_limestone,
            [rx, 0.72, rz],
        );
        self.add_part(
            CylinderGeometry::new(0.37, 0.33, 0.10, 64),
            ivory_limestone,
            [rx, 1.35, rz],
        );
        self.add_part(
            SphereGeometry::new(0.44, 64),
            carrara_marble,
            [rx, 1.84, rz],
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
            Control::toggle("lumen-lite", "Lumen-lite GI", self.lumen_lite)
                .with_hint("World-space DDGI specular lobe + near-field contact GI"),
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
            ("lumen-lite", ControlInput::Toggle(on)) => {
                self.lumen_lite = on;
                self.sync_gi_config();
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
