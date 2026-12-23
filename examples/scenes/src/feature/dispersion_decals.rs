//! Feature scene `dispersion-decals`: spectral glass dispersion (`KHR_materials_dispersion` 3-tap
//! RGB chromatic refraction) paired with TBDR-friendly porosity & wetness weathering decals
//! (`DecalMode::Weathering`) over textured plaster/brick and concrete surfaces.

use std::f32::consts::{FRAC_PI_2, TAU};

use relic_core::glam::{Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, BoxGeometry, CylinderGeometry, Decal, DirectionalLight, HemisphereLight, Mesh,
    NodeId, PlaneGeometry, PointLight, Scene, SphereGeometry, StandardMaterial, Texture2D,
    TorusGeometry, Transform,
};

use super::{
    AntiAliasing, Control, ControlInput, FeatureInfo, FeatureScene, FeatureToneMapping, Readout,
};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x10151e;
const SIDE: u32 = 256;
const ROTATE_RATE: f32 = 0.42;

const DISPERSION_RANGE: (f32, f32) = (0.0, 5.0);
const IOR_RANGE: (f32, f32) = (1.1, 2.45);
const ROUGHNESS_RANGE: (f32, f32) = (0.04, 0.45);
const WETNESS_RANGE: (f32, f32) = (0.0, 1.0);
const POROSITY_RANGE: (f32, f32) = (0.0, 1.0);

const DEFAULT_DISPERSION: f32 = 2.4;
const DEFAULT_IOR: f32 = 1.85;
const DEFAULT_ROUGHNESS: f32 = 0.04;
const DEFAULT_WETNESS: f32 = 0.85;
const DEFAULT_POROSITY: f32 = 0.80;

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

fn normal_map_from_height(height: &[f32], strength: f32) -> Texture2D {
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
            rgba.push(255);
        }
    }
    Texture2D::from_linear_rgba8(SIDE, SIDE, rgba).with_anisotropy(8)
}

/// Weathered terracotta brick & mortar wall texture pair (albedo + tangent normal).
fn plaster_brick_wall() -> (Texture2D, Texture2D) {
    let mut albedo = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut height = Vec::with_capacity((SIDE * SIDE) as usize);
    let rows = 8_u32;
    let cols = 4_u32;
    let row_h = SIDE / rows;
    let col_w = SIDE / cols;

    for y in 0..SIDE {
        let row = y / row_h;
        let ly = y % row_h;
        let x_off = if row % 2 == 1 { col_w / 2 } else { 0 };
        for x in 0..SIDE {
            let sx = (x + x_off) % SIDE;
            let col = sx / col_w;
            let lx = sx % col_w;
            let id = (row * cols + col) as i32;

            let mortar = ly < 3 || lx < 3;
            let grain = fbm(x, y, 16, 3, 17);
            let plaster = fbm(x, y, 4, 3, 41);
            let h = if mortar {
                0.15 + grain * 0.1
            } else {
                0.55 + grain * 0.25 + plaster * 0.18
            };
            height.push(h);

            let tone = 0.84 + hash(id, 11) * 0.28;
            let base = if mortar {
                [132.0, 126.0, 118.0].map(|c| c * (0.85 + grain * 0.25))
            } else {
                let warm = [174.0, 148.0, 126.0].map(|c| c * tone * (0.86 + grain * 0.24));
                let lime = [196.0, 188.0, 172.0];
                let patch = ((plaster - 0.52) * 3.0).clamp(0.0, 0.72);
                [
                    warm[0] + (lime[0] - warm[0]) * patch,
                    warm[1] + (lime[1] - warm[1]) * patch,
                    warm[2] + (lime[2] - warm[2]) * patch,
                ]
            };
            for c in base {
                albedo.push(c.clamp(0.0, 255.0) as u8);
            }
            albedo.push(255);
        }
    }
    (
        Texture2D::from_rgba8(SIDE, SIDE, albedo).with_anisotropy(8),
        normal_map_from_height(&height, 5.5),
    )
}

/// Weathered poured-concrete floor tiles (albedo + tangent normal).
fn concrete_floor_tiles() -> (Texture2D, Texture2D) {
    let mut albedo = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut height = Vec::with_capacity((SIDE * SIDE) as usize);
    let tile = SIDE / 2;
    for y in 0..SIDE {
        for x in 0..SIDE {
            let (lx, ly) = (x % tile, y % tile);
            let seam = lx < 2 || ly < 2;
            let grit = fbm(x, y, 24, 3, 73);
            let broad = fbm(x, y, 4, 3, 89);
            let h = if seam {
                0.15
            } else {
                0.5 + grit * 0.22 + broad * 0.2
            };
            height.push(h);
            let lum = if seam {
                76.0
            } else {
                134.0 + (broad - 0.5) * 36.0 + (grit - 0.5) * 24.0
            };
            albedo.extend_from_slice(&[
                (lum * 0.98).clamp(0.0, 255.0) as u8,
                (lum * 0.99).clamp(0.0, 255.0) as u8,
                (lum * 1.02).clamp(0.0, 255.0) as u8,
                255,
            ]);
        }
    }
    (
        Texture2D::from_rgba8(SIDE, SIDE, albedo).with_anisotropy(8),
        normal_map_from_height(&height, 4.0),
    )
}

/// Vertical water-leak drip streak mask + matching liquid-bead normal map for wall weathering.
fn water_streak_decal() -> (Texture2D, Texture2D) {
    let mut rgba = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut height = Vec::with_capacity((SIDE * SIDE) as usize);
    for y in 0..SIDE {
        let v = y as f32 / (SIDE - 1) as f32;
        for x in 0..SIDE {
            let u = x as f32 / (SIDE - 1) as f32;
            let dx = (u - 0.5) * 2.0;
            let column = fbm(x, y / 4, 8, 3, 101);
            let drip = (1.0 - (dx * dx * 2.2)).clamp(0.0, 1.0);
            let top_fade = smoothstep(0.0, 0.12, v);
            let bottom_len = 0.52 + column * 0.42;
            let bottom_fade = 1.0 - smoothstep(bottom_len - 0.14, bottom_len, v);
            let rivulet = smoothstep(0.32, 0.72, column * 0.85 + drip * 0.45);
            let mask = (drip * top_fade * bottom_fade * rivulet).clamp(0.0, 1.0);
            let bead = mask * (0.65 + 0.35 * fbm(x, y, 16, 2, 113));
            height.push(bead);
            rgba.extend_from_slice(&[215, 224, 232, (mask * 255.0).round() as u8]);
        }
    }
    (
        Texture2D::from_rgba8(SIDE, SIDE, rgba).with_anisotropy(4),
        normal_map_from_height(&height, 5.0),
    )
}

/// Irregular puddle / oil-slick mask + concentric surface ripple normal map for floor weathering.
fn puddle_decal() -> (Texture2D, Texture2D) {
    let mut rgba = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut height = Vec::with_capacity((SIDE * SIDE) as usize);
    for y in 0..SIDE {
        let v = y as f32 / (SIDE - 1) as f32;
        for x in 0..SIDE {
            let u = x as f32 / (SIDE - 1) as f32;
            let p = Vec3::new((u - 0.5) * 2.0, (v - 0.5) * 2.0, 0.0);
            let r = p.length();
            let warp = (fbm(x, y, 4, 3, 131) - 0.5) * 0.48;
            let mask = (1.0 - smoothstep(0.45, 0.86, r + warp)).clamp(0.0, 1.0);
            let ripple =
                ((r * 22.0).sin() * 0.5 + 0.5) * 0.25 * mask + fbm(x, y, 12, 2, 137) * 0.35 * mask;
            height.push(ripple);
            rgba.extend_from_slice(&[196, 210, 224, (mask * 255.0).round() as u8]);
        }
    }
    (
        Texture2D::from_rgba8(SIDE, SIDE, rgba).with_anisotropy(4),
        normal_map_from_height(&height, 4.5),
    )
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Showcase scene pairing `KHR_materials_dispersion` spectral glass prisms with TBDR-friendly
/// porosity & wetness weathering decals.
pub struct DispersionDecals {
    scene: Scene,
    prisms: [NodeId; 3],
    prism_bases: [Vec3; 3],
    decals: [NodeId; 4],
    dispersion: f32,
    ior: f32,
    roughness: f32,
    wetness: f32,
    porosity: f32,
    animate: bool,
    phase: f32,
}

impl Default for DispersionDecals {
    fn default() -> Self {
        Self::new()
    }
}

impl DispersionDecals {
    /// Registry metadata and home camera framing.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "dispersion-decals",
        title: "Dispersion & Decals",
        summary: "Spectral glass dispersion (KHR_materials_dispersion 3-tap RGB chromatic \
            refraction) alongside porosity & wetness weathering decals that darken porous masonry \
            and lower roughness without overwriting base albedo.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 1.0, -0.65),
            yaw: 0.05,
            pitch: 0.14,
            distance: 6.1,
            fov_y: 0.54,
        },
    };

    /// Builds the dispersive crystal gallery and weathered masonry stage.
    pub fn new() -> Self {
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0x8aa2c0, 0.24))
            .with_hemisphere_light(HemisphereLight::new(0xb8d4f4, 0x26201c, 0.42))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(0.55, 0.85, 0.65), 1.65).with_color_hex(0xfff1dc),
            );

        let (wall_albedo, wall_nrm) = plaster_brick_wall();
        let wall_albedo_id = scene.add_texture(wall_albedo);
        let wall_nrm_id = scene.add_texture(wall_nrm);

        let (floor_albedo, floor_nrm) = concrete_floor_tiles();
        let floor_albedo_id = scene.add_texture(floor_albedo);
        let floor_nrm_id = scene.add_texture(floor_nrm);

        let (streak_mask, streak_nrm) = water_streak_decal();
        let streak_mask_id = scene.add_texture(streak_mask);
        let streak_nrm_id = scene.add_texture(streak_nrm);

        let (puddle_mask, puddle_nrm) = puddle_decal();
        let puddle_mask_id = scene.add_texture(puddle_mask);
        let puddle_nrm_id = scene.add_texture(puddle_nrm);

        // Textured concrete floor (`PlaneGeometry` lies in the XZ plane with `+Y` normal).
        scene.add(
            Mesh::new(
                PlaneGeometry::new(12.0, 10.0),
                StandardMaterial::dielectric_hex(0xffffff, 0.78)
                    .with_albedo_map(floor_albedo_id)
                    .with_normal_map(floor_nrm_id)
                    .with_normal_scale(0.95)
                    .with_uv_scale(4.0, 3.5),
            )
            .with_name("Concrete floor"),
        );

        // Textured plaster/brick back wall.
        scene.add(
            Mesh::new(
                BoxGeometry::new(11.0, 4.4, 0.35),
                StandardMaterial::dielectric_hex(0xffffff, 0.86)
                    .with_albedo_map(wall_albedo_id)
                    .with_normal_map(wall_nrm_id)
                    .with_normal_scale(1.1)
                    .with_uv_scale(3.6, 1.5),
            )
            .with_name("Weathered brick wall")
            .with_xyz(0.0, 2.2, -2.65),
        );

        // High-contrast vertical luminous light slits behind the glass prisms so 3-tap chromatic
        // dispersion fringes stand out clearly.
        for (i, (x, hex)) in [
            (-1.65, 0xffffff),
            (-0.95, 0xffe4b8),
            (-0.25, 0xffffff),
            (0.45, 0xd8f0ff),
            (1.15, 0xffffff),
            (1.85, 0xffd29e),
        ]
        .into_iter()
        .enumerate()
        {
            scene.add(
                Mesh::new(
                    BoxGeometry::new(0.11, 2.5, 0.08),
                    StandardMaterial::emissive_hex(hex, 2.6),
                )
                .with_name(format!("Backlight slit {i}"))
                .with_xyz(x, 1.45, -2.42),
            );
        }

        // Accent point lights grazing the wet decals and crystal facets.
        scene.add_point_light(PointLight::new(
            Vec3::new(-2.4, 2.3, 1.6),
            0xffdfa8,
            1.2,
            9.0,
        ));
        scene.add_point_light(PointLight::new(
            Vec3::new(2.5, 1.9, 1.8),
            0x8cc8ff,
            1.0,
            9.0,
        ));

        // Three dark slate pedestals + dispersive crystal specimens.
        let prism_bases = [
            Vec3::new(-1.55, 1.12, -0.55),
            Vec3::new(0.0, 1.18, -0.35),
            Vec3::new(1.55, 1.12, -0.55),
        ];
        let plinth_mat = StandardMaterial::dielectric_hex(0x22262e, 0.42);
        for (i, base) in prism_bases.iter().enumerate() {
            scene.add(
                Mesh::new(CylinderGeometry::new(0.42, 0.48, 0.42, 32), plinth_mat)
                    .with_name(format!("Prism plinth {i}"))
                    .with_xyz(base.x, 0.21, base.z),
            );
        }

        let glass_mat =
            Self::make_glass_material(DEFAULT_DISPERSION, DEFAULT_IOR, DEFAULT_ROUGHNESS);
        let prism_left = scene.add(
            Mesh::new(CylinderGeometry::new(0.46, 0.46, 1.25, 3), glass_mat)
                .with_name("Triangular crystal prism")
                .with_position(prism_bases[0]),
        );
        let prism_center = scene.add(
            Mesh::new(SphereGeometry::new(0.56, 40), glass_mat)
                .with_name("Dispersive optical lens")
                .with_position(prism_bases[1]),
        );
        let prism_right = scene.add(
            Mesh::new(TorusGeometry::new(0.42, 0.17, 28, 48), glass_mat)
                .with_name("Crystal torus")
                .with_position(prism_bases[2]),
        );

        // Four porosity & wetness weathering decals:
        // 1 & 2: Water-leak damp plaster streaks on the left/right brick wall.
        let wall_streak_left = scene.add_decal(
            Decal::weathering(streak_mask_id)
                .with_name("Damp plaster streak L")
                .with_xyz(-3.15, 1.55, -2.45)
                .with_size(2.1, 2.9, 0.55)
                .with_wetness(DEFAULT_WETNESS)
                .with_porosity(DEFAULT_POROSITY)
                .with_roughness(0.08)
                .with_normal_map(streak_nrm_id)
                .with_normal_scale(1.1),
        );
        let wall_streak_right = scene.add_decal(
            Decal::weathering(streak_mask_id)
                .with_name("Moss & damp streak R")
                .with_xyz(3.15, 1.45, -2.45)
                .with_size(2.0, 2.7, 0.55)
                .with_wetness(DEFAULT_WETNESS)
                .with_porosity(DEFAULT_POROSITY)
                .with_roughness(0.28)
                .with_color_hex(0x3a5a28)
                .with_stain_opacity(0.38)
                .with_normal_map(streak_nrm_id)
                .with_normal_scale(1.2),
        );
        // 3 & 4: Wet puddle & dark oil slick projected onto the foreground concrete floor.
        let floor_puddle_left = scene.add_decal(
            Decal::weathering(puddle_mask_id)
                .with_name("Porous rain puddle")
                .with_xyz(-1.35, 0.02, 1.15)
                .with_rotation(Quat::from_rotation_x(-FRAC_PI_2))
                .with_size(2.4, 2.1, 0.45)
                .with_wetness(DEFAULT_WETNESS)
                .with_porosity(DEFAULT_POROSITY)
                .with_roughness(0.05)
                .with_normal_map(puddle_nrm_id)
                .with_normal_scale(0.9),
        );
        let floor_oil_right = scene.add_decal(
            Decal::weathering(puddle_mask_id)
                .with_name("Oil slick puddle")
                .with_xyz(1.45, 0.02, 1.05)
                .with_rotation(Quat::from_rotation_x(-FRAC_PI_2))
                .with_size(2.2, 1.9, 0.45)
                .with_wetness(DEFAULT_WETNESS)
                .with_porosity(DEFAULT_POROSITY)
                .with_roughness(0.04)
                .with_color_hex(0x1b2636)
                .with_stain_opacity(0.24)
                .with_normal_map(puddle_nrm_id)
                .with_normal_scale(1.1),
        );

        let mut built = Self {
            scene,
            prisms: [prism_left, prism_center, prism_right],
            prism_bases,
            decals: [
                wall_streak_left,
                wall_streak_right,
                floor_puddle_left,
                floor_oil_right,
            ],
            dispersion: DEFAULT_DISPERSION,
            ior: DEFAULT_IOR,
            roughness: DEFAULT_ROUGHNESS,
            wetness: DEFAULT_WETNESS,
            porosity: DEFAULT_POROSITY,
            animate: true,
            phase: 0.4,
        };
        built.sync_prisms();
        built
    }

    fn make_glass_material(dispersion: f32, ior: f32, roughness: f32) -> StandardMaterial {
        let mat = StandardMaterial::refractive_glass(0xffffff, ior, roughness)
            .with_thickness(1.25)
            .with_clearcoat(0.65, 0.04);
        #[cfg(feature = "pbr-dispersion")]
        let mat = mat.with_dispersion(dispersion);
        #[cfg(not(feature = "pbr-dispersion"))]
        let _ = dispersion;
        mat
    }

    fn sync_materials(&mut self) {
        let glass = Self::make_glass_material(self.dispersion, self.ior, self.roughness);
        for node in self.prisms {
            if let Some(slot) = self.scene.material_mut(node) {
                *slot = glass;
            }
        }
        for node in self.decals {
            if let Some(entry) = self.scene.decal_mut(node) {
                entry.wetness = self.wetness;
                entry.porosity = self.porosity;
            }
        }
    }

    fn sync_prisms(&mut self) {
        for (i, (&node, &base)) in self.prisms.iter().zip(self.prism_bases.iter()).enumerate() {
            let yaw = self.phase + i as f32 * 0.7;
            let tilt = 0.18 * (self.phase * 1.3 + i as f32).sin();
            let bob = 0.05 * (self.phase * 1.7 + i as f32 * 1.1).sin();
            if let Some(t) = self.scene.transform_mut(node) {
                *t = Transform::from_translation(base + Vec3::new(0.0, bob, 0.0))
                    .with_rotation(Quat::from_rotation_y(yaw) * Quat::from_rotation_x(tilt));
            }
        }
    }
}

impl FeatureScene for DispersionDecals {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if self.animate && dt > 0.0 && dt.is_finite() {
            self.phase = (self.phase + dt * ROTATE_RATE).rem_euclid(TAU);
            self.sync_prisms();
        }
    }

    fn is_animating(&self) -> bool {
        self.animate
    }

    fn anti_aliasing(&self) -> Option<AntiAliasing> {
        Some(AntiAliasing::Taa)
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::slider(
                "dispersion",
                "Glass dispersion",
                self.dispersion,
                DISPERSION_RANGE.0,
                DISPERSION_RANGE.1,
            ),
            Control::slider("ior", "Glass IOR", self.ior, IOR_RANGE.0, IOR_RANGE.1),
            Control::slider(
                "roughness",
                "Glass roughness",
                self.roughness,
                ROUGHNESS_RANGE.0,
                ROUGHNESS_RANGE.1,
            ),
            Control::slider(
                "wetness",
                "Decal wetness",
                self.wetness,
                WETNESS_RANGE.0,
                WETNESS_RANGE.1,
            ),
            Control::slider(
                "porosity",
                "Decal porosity",
                self.porosity,
                POROSITY_RANGE.0,
                POROSITY_RANGE.1,
            ),
            Control::toggle("animate", "Rotate prisms", self.animate)
                .with_hint("Off lets the viewport rest at 0% GPU"),
            Control::action("reset", "Reset"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("dispersion", ControlInput::Slider(v)) if v.is_finite() => {
                self.dispersion = v.clamp(DISPERSION_RANGE.0, DISPERSION_RANGE.1);
            }
            ("ior", ControlInput::Slider(v)) if v.is_finite() => {
                self.ior = v.clamp(IOR_RANGE.0, IOR_RANGE.1);
            }
            ("roughness", ControlInput::Slider(v)) if v.is_finite() => {
                self.roughness = v.clamp(ROUGHNESS_RANGE.0, ROUGHNESS_RANGE.1);
            }
            ("wetness", ControlInput::Slider(v)) if v.is_finite() => {
                self.wetness = v.clamp(WETNESS_RANGE.0, WETNESS_RANGE.1);
            }
            ("porosity", ControlInput::Slider(v)) if v.is_finite() => {
                self.porosity = v.clamp(POROSITY_RANGE.0, POROSITY_RANGE.1);
            }
            ("animate", ControlInput::Toggle(on)) => {
                self.animate = on;
                return;
            }
            ("reset", ControlInput::Action) => {
                *self = Self::new();
                return;
            }
            _ => return,
        }
        self.sync_materials();
    }

    fn readouts(&self) -> Vec<Readout> {
        let abbe = if self.dispersion > 1e-3 {
            format!("{:.1}", 20.0 / self.dispersion)
        } else {
            String::from("inf")
        };
        vec![
            Readout::new("Abbe V_d", abbe),
            Readout::new("IOR", format!("{:.2}", self.ior)),
            Readout::new("Wetness", format!("{:.0}%", self.wetness * 100.0)),
            Readout::new("Porosity", format!("{:.0}%", self.porosity * 100.0)),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sliders_update_prisms_and_weathering_decals() {
        let mut scene = DispersionDecals::new();
        assert_eq!(scene.scene().decals().len(), 4);

        scene.apply("dispersion", ControlInput::Slider(3.5));
        scene.apply("ior", ControlInput::Slider(2.1));
        scene.apply("roughness", ControlInput::Slider(0.18));
        scene.apply("wetness", ControlInput::Slider(0.4));
        scene.apply("porosity", ControlInput::Slider(0.6));
        scene.apply("dispersion", ControlInput::Slider(f32::NAN));

        let prism_mat = scene
            .scene()
            .meshes()
            .iter()
            .find(|m| m.node == scene.prisms[0])
            .map(|m| m.material)
            .expect("prism mesh");
        assert!((prism_mat.ior - 2.1).abs() < 1e-6);
        assert!((prism_mat.roughness - 0.18).abs() < 1e-6);
        #[cfg(feature = "pbr-dispersion")]
        assert!((prism_mat.dispersion - 3.5).abs() < 1e-6);

        for entry in scene.scene().decals() {
            assert!((entry.wetness - 0.4).abs() < 1e-6);
            assert!((entry.porosity - 0.6).abs() < 1e-6);
        }

        scene.apply("animate", ControlInput::Toggle(false));
        assert!(!scene.is_animating());

        scene.apply("reset", ControlInput::Action);
        assert_eq!(scene.controls(), DispersionDecals::new().controls());
    }
}
