//! Feature scene `velvet-strand`: Art Deco crimson theater velvet drapery & cushion, brushed
//! champagne silk torus, and a golden strand/hair sphere under raking warm + cool rim lights,
//! showcasing opt-in dual-lobe Kajiya–Kay / Marschner anisotropic strand & Charlie microfiber
//! velvet shading (`--features pbr-strand`).

use std::f32::consts::{FRAC_PI_2, TAU};

use relic_core::glam::{EulerRot, Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, BoxGeometry, CylinderGeometry, DirectionalLight, HemisphereLight, Mesh, NodeId,
    PointLight, Scene, SphereGeometry, StandardMaterial, Texture2D, TextureId, TorusGeometry,
    Transform,
};

use super::{
    AntiAliasing, Control, ControlInput, FeatureInfo, FeatureScene, FeatureToneMapping, Readout,
};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x0b090e;
const SIDE: u32 = 256;

const SHIFT_RANGE: (f32, f32) = (-0.45, 0.45);
const GLOSS_RANGE: (f32, f32) = (0.15, 0.98);
const TINT_RANGE: (f32, f32) = (0.0, 1.0);
const FUZZ_RANGE: (f32, f32) = (0.0, 2.0);

const DEFAULT_SHIFT: f32 = -0.18;
const DEFAULT_GLOSS: f32 = 0.78;
const DEFAULT_TINT: f32 = 0.65;
const DEFAULT_FUZZ: f32 = 1.25;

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

/// Fine combed fiber micro-grooves along `+V` (normal map for golden hair & brushed silk).
fn brushed_fiber_normal_map() -> Texture2D {
    let mut height = Vec::with_capacity((SIDE * SIDE) as usize);
    for y in 0..SIDE {
        let v = y as f32 / SIDE as f32;
        for x in 0..SIDE {
            let u = x as f32 / SIDE as f32;
            let fine_strand = (u * 72.0 * TAU).sin() * 0.35 + (u * 144.0 * TAU).cos() * 0.18;
            let bundle = value_noise(u * 48.0, v * 4.0, 48, 101) * 0.55;
            let micro = value_noise(u * 96.0, v * 8.0, 96, 137) * 0.25;
            height.push(0.5 + fine_strand * 0.16 + (bundle - 0.5) * 0.45 + (micro - 0.5) * 0.22);
        }
    }
    normal_map_from_height(&height, 1.9)
}

/// Plush woven theater velvet albedo & fine nap normal map.
fn crimson_velvet_textures() -> (Texture2D, Texture2D) {
    let mut albedo = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut height = Vec::with_capacity((SIDE * SIDE) as usize);
    for y in 0..SIDE {
        let v = y as f32 / SIDE as f32;
        for x in 0..SIDE {
            let u = x as f32 / SIDE as f32;
            let nap = fbm(x, y, 28, 3, 211);
            let crush = fbm(x, y, 6, 3, 241);
            let rib = ((u * 40.0 + v * 6.0) * TAU).sin() * 0.06;
            height.push(0.5 + (nap - 0.5) * 0.32 + (crush - 0.5) * 0.24 + rib);
            let shade = 0.72 + (crush - 0.5) * 0.28 + (nap - 0.5) * 0.14;
            albedo.extend_from_slice(&[
                (118.0 * shade).clamp(0.0, 255.0) as u8,
                (11.0 * shade).clamp(0.0, 255.0) as u8,
                (22.0 * shade).clamp(0.0, 255.0) as u8,
                255,
            ]);
        }
    }
    (
        Texture2D::from_rgba8(SIDE, SIDE, albedo).with_anisotropy(8),
        normal_map_from_height(&height, 1.5),
    )
}

/// Dark Art Deco walnut-slate stage floor texture with subtle inlaid brass-toned grain.
fn theater_floor_textures() -> (Texture2D, Texture2D) {
    let mut albedo = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut height = Vec::with_capacity((SIDE * SIDE) as usize);
    let tile = SIDE / 2;
    for y in 0..SIDE {
        for x in 0..SIDE {
            let seam = (x % tile) < 2 || (y % tile) < 2;
            let grain = fbm(x, y, 16, 3, 307);
            let broad = fbm(x, y, 4, 3, 331);
            height.push(if seam {
                0.2
            } else {
                0.5 + (grain - 0.5) * 0.16 + (broad - 0.5) * 0.14
            });
            let base = if seam {
                18.0
            } else {
                34.0 + (broad - 0.5) * 14.0 + (grain - 0.5) * 8.0
            };
            albedo.extend_from_slice(&[
                (base * 1.06).clamp(0.0, 255.0) as u8,
                (base * 0.96).clamp(0.0, 255.0) as u8,
                (base * 0.92).clamp(0.0, 255.0) as u8,
                255,
            ]);
        }
    }
    (
        Texture2D::from_rgba8(SIDE, SIDE, albedo).with_anisotropy(8),
        normal_map_from_height(&height, 2.2),
    )
}

/// Linear RGB secondary-lobe tint interpolated from cool rose-silver (`0.0`) through warm
/// champagne gold (`0.65`) to deep burnished amber (`1.0`).
#[cfg(feature = "pbr-strand")]
fn secondary_tint_linear(t: f32) -> [f32; 3] {
    let u = t.clamp(0.0, 1.0);
    if u < 0.5 {
        let k = u * 2.0;
        [
            0.82 + (1.00 - 0.82) * k,
            0.78 + (0.84 - 0.78) * k,
            0.96 + (0.56 - 0.96) * k,
        ]
    } else {
        let k = (u - 0.5) * 2.0;
        [1.00, 0.84 + (0.48 - 0.84) * k, 0.56 + (0.14 - 0.56) * k]
    }
}

/// Showcase scene staging Art Deco crimson theater velvet drapery & cushion, a brushed champagne
/// silk torus, and a golden strand/hair sphere under raking warm + cool rim lights.
pub struct VelvetStrand {
    scene: Scene,
    velvet_nodes: Vec<NodeId>,
    silk_torus: NodeId,
    strand_sphere: NodeId,
    velvet_albedo: TextureId,
    velvet_normal: TextureId,
    fiber_normal: TextureId,
    strand_shift: f32,
    primary_gloss: f32,
    secondary_tint: f32,
    velvet_fuzz: f32,
    rotate: bool,
    phase: f32,
}

impl Default for VelvetStrand {
    fn default() -> Self {
        Self::new()
    }
}

impl VelvetStrand {
    /// Menu, description, and framing for the feature registry.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "velvet-strand",
        title: "Velvet & Strand",
        summary: "Dual-lobe Kajiya–Kay / Marschner tangent-shifted anisotropic specular lobes \
                  and grazing Charlie microfiber velvet retro-reflection (--features pbr-strand). \
                  Zero overhead on standard Lean and CoatedSurface PBR materials.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.45, 1.32, -0.10),
            yaw: 0.04,
            pitch: 0.14,
            distance: 6.6,
            fov_y: 0.54,
        },
    };

    /// Builds the Art Deco velvet & strand gallery stage.
    pub fn new() -> Self {
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0x18121c, 0.24))
            .with_hemisphere_light(HemisphereLight::new(0x7c9ce0, 0x1e0e0e, 0.32))
            // Raking warm golden key light from upper-right-front.
            .with_directional_light(
                DirectionalLight::new(Vec3::new(0.68, 0.58, 0.44), 1.85)
                    .with_color_hex(0xffdca8)
                    .with_cast_shadow(true),
            );
        scene.studio_fill_intensity = 0.18;
        // Cool sapphire raking rim light from back-left to ignite velvet silhouettes & dual lobes.
        scene.add_point_light(PointLight::new(
            Vec3::new(-4.4, 2.8, -1.8),
            0x6ea8ff,
            14.5,
            15.0,
        ));
        // Warm theatrical amber rim/accent from back-right.
        scene.add_point_light(PointLight::new(
            Vec3::new(4.4, 2.6, -1.5),
            0xffb464,
            11.0,
            15.0,
        ));
        // Subtle warm footlight lifting the crimson velvet drapery and cushion underside.
        scene.add_point_light(PointLight::new(
            Vec3::new(0.0, 0.72, 3.1),
            0xffe0b8,
            4.2,
            11.0,
        ));

        let (floor_albedo_tex, floor_normal_tex) = theater_floor_textures();
        let floor_albedo = scene.add_texture(floor_albedo_tex);
        let floor_normal = scene.add_texture(floor_normal_tex);
        let (velvet_albedo_tex, velvet_normal_tex) = crimson_velvet_textures();
        let velvet_albedo = scene.add_texture(velvet_albedo_tex);
        let velvet_normal = scene.add_texture(velvet_normal_tex);
        let fiber_normal = scene.add_texture(brushed_fiber_normal_map());

        // Stage floor.
        scene.add(
            Mesh::new(
                BoxGeometry::new(14.0, 0.2, 10.0),
                StandardMaterial::dielectric_hex(0xffffff, 0.42)
                    .with_albedo_map(floor_albedo)
                    .with_normal_map(floor_normal)
                    .with_normal_scale(0.5)
                    .with_uv_scale(6.0, 4.5),
            )
            .with_name("Stage floor")
            .with_xyz(0.0, -0.1, -0.4),
        );

        // Art Deco dark ebony + brushed brass pedestals for the three hero exhibits.
        let ebony = StandardMaterial::dielectric_hex(0x16141a, 0.34);
        let brass = StandardMaterial::metal_hex(0xd8b262, 0.24).with_rim(0.3);
        let pedestal_xs = [-2.05_f32, 0.0, 2.05];
        for (idx, &x) in pedestal_xs.iter().enumerate() {
            scene.add(
                Mesh::new(CylinderGeometry::new(0.66, 0.74, 0.62, 40), ebony)
                    .with_name(format!("Pedestal {idx}"))
                    .with_xyz(x, 0.31, 0.0),
            );
            scene.add(
                Mesh::new(CylinderGeometry::new(0.69, 0.69, 0.045, 40), brass)
                    .with_name(format!("Pedestal trim {idx}"))
                    .with_xyz(x, 0.635, 0.0),
            );
        }

        // Brass curtain rod across the Art Deco proscenium backdrop.
        scene.add(
            Mesh::new(CylinderGeometry::new(0.055, 0.055, 13.6, 24), brass)
                .with_name("Curtain rod")
                .with_xyz(0.0, 4.25, -2.55)
                .with_rotation(Quat::from_rotation_z(FRAC_PI_2)),
        );

        let velvet_mat =
            Self::make_velvet_material(velvet_albedo, velvet_normal, DEFAULT_SHIFT, DEFAULT_FUZZ);
        let silk_mat = Self::make_silk_material(
            fiber_normal,
            DEFAULT_SHIFT,
            DEFAULT_GLOSS,
            DEFAULT_TINT,
            DEFAULT_FUZZ,
        );
        let hair_mat =
            Self::make_hair_material(fiber_normal, DEFAULT_SHIFT, DEFAULT_GLOSS, DEFAULT_TINT);

        // Pleated crimson theater velvet drapery backdrop (17 sinusoidal vertical folds).
        let mut velvet_nodes = Vec::with_capacity(20);
        for i in 0..17 {
            let t = i as f32 / 16.0;
            let x = -5.8 + t * 11.6;
            let wave_z = -2.55 + (i as f32 * 0.95).sin() * 0.22;
            let radius = 0.40 + ((i % 2) as f32) * 0.05;
            let fold = scene.add(
                Mesh::new(
                    CylinderGeometry::new(radius, radius * 1.12, 4.3, 28),
                    velvet_mat,
                )
                .with_name(format!("Velvet drape {i}"))
                .with_xyz(x, 2.15, wave_z),
            );
            velvet_nodes.push(fold);
        }

        // Left hero: tufted crimson theater velvet cushion with brass piping.
        let cushion = scene.add(
            Mesh::new(SphereGeometry::new(0.76, 48), velvet_mat)
                .with_name("Crimson velvet cushion")
                .with_transform(
                    Transform::from_translation(Vec3::new(-2.05, 1.14, 0.0))
                        .with_scale(Vec3::new(1.06, 0.62, 1.06)),
                ),
        );
        velvet_nodes.push(cushion);
        let velvet_bolster = scene.add(
            Mesh::new(CylinderGeometry::new(0.24, 0.24, 1.12, 32), velvet_mat)
                .with_name("Velvet bolster")
                .with_transform(
                    Transform::from_translation(Vec3::new(-2.05, 1.68, -0.18))
                        .with_rotation(Quat::from_euler(EulerRot::XYZ, 0.12, 0.22, FRAC_PI_2)),
                ),
        );
        velvet_nodes.push(velvet_bolster);
        scene.add(
            Mesh::new(TorusGeometry::new(0.78, 0.028, 16, 48), brass)
                .with_name("Cushion brass piping")
                .with_xyz(-2.05, 1.14, 0.0)
                .with_rotation(Quat::from_rotation_x(FRAC_PI_2)),
        );

        // Center hero: brushed champagne silk torus tilted to sweep dual-lobe highlights.
        let silk_torus = scene.add(
            Mesh::new(TorusGeometry::new(0.74, 0.29, 40, 64), silk_mat)
                .with_name("Brushed champagne silk torus")
                .with_transform(
                    Transform::from_translation(Vec3::new(0.0, 1.56, 0.05))
                        .with_rotation(Quat::from_euler(EulerRot::XYZ, 0.48, -0.32, 0.18)),
                ),
        );

        // Right hero: golden strand / hair sphere with combed vertical fiber flow.
        let strand_sphere = scene.add(
            Mesh::new(SphereGeometry::new(0.78, 56), hair_mat)
                .with_name("Golden strand sphere")
                .with_transform(
                    Transform::from_translation(Vec3::new(2.05, 1.48, 0.0))
                        .with_rotation(Quat::from_euler(EulerRot::XYZ, 0.18, -0.35, 0.0)),
                ),
        );

        Self {
            scene,
            velvet_nodes,
            silk_torus,
            strand_sphere,
            velvet_albedo,
            velvet_normal,
            fiber_normal,
            strand_shift: DEFAULT_SHIFT,
            primary_gloss: DEFAULT_GLOSS,
            secondary_tint: DEFAULT_TINT,
            velvet_fuzz: DEFAULT_FUZZ,
            rotate: true,
            phase: 0.0,
        }
    }

    fn make_velvet_material(
        albedo_map: TextureId,
        normal_map: TextureId,
        shift: f32,
        velvet_fuzz: f32,
    ) -> StandardMaterial {
        let mat = StandardMaterial::dielectric_hex(0xffffff, 0.72)
            .with_albedo_map(albedo_map)
            .with_normal_map(normal_map)
            .with_normal_scale(0.65)
            .with_uv_scale(3.0, 3.0)
            .with_sheen(0.85, 0.52, 0xd83a56)
            .with_rim(0.0);
        #[cfg(feature = "pbr-strand")]
        let mat = mat.with_strand(
            relic_core::StrandParams::velvet(velvet_fuzz)
                .with_primary_shift(shift * 0.5)
                .with_secondary_shift(-shift * 0.9)
                .with_secondary_tint(0xe04864)
                .with_tangent_rotation(FRAC_PI_2),
        );
        #[cfg(not(feature = "pbr-strand"))]
        let _ = (shift, velvet_fuzz);
        mat
    }

    fn make_silk_material(
        fiber_normal: TextureId,
        shift: f32,
        primary_gloss: f32,
        secondary_tint: f32,
        velvet_fuzz: f32,
    ) -> StandardMaterial {
        let mat = StandardMaterial::dielectric_hex(0xd6b992, 0.34)
            .with_normal_map(fiber_normal)
            .with_normal_scale(0.42)
            .with_uv_scale(4.0, 2.0)
            .with_sheen(0.45, 0.42, 0xfff0d6)
            .with_rim(0.0);
        #[cfg(feature = "pbr-strand")]
        let mat = mat.with_strand(
            relic_core::StrandParams::silk(primary_gloss, 0xf2c882)
                .with_primary_shift(shift)
                .with_secondary_shift((-shift * 1.65).clamp(-1.0, 1.0))
                .with_secondary_tint_linear(secondary_tint_linear(secondary_tint))
                .with_velvet_fuzz((velvet_fuzz * 0.28).clamp(0.0, 2.0)),
        );
        #[cfg(not(feature = "pbr-strand"))]
        let _ = (shift, primary_gloss, secondary_tint, velvet_fuzz);
        mat
    }

    fn make_hair_material(
        fiber_normal: TextureId,
        shift: f32,
        primary_gloss: f32,
        secondary_tint: f32,
    ) -> StandardMaterial {
        let mat = StandardMaterial::dielectric_hex(0xa8762c, 0.32)
            .with_normal_map(fiber_normal)
            .with_normal_scale(0.55)
            .with_uv_scale(3.0, 2.0)
            .with_rim(0.0);
        #[cfg(feature = "pbr-strand")]
        let mat = mat.with_strand(
            relic_core::StrandParams::hair(shift, primary_gloss, 0xffbe54)
                .with_secondary_tint_linear(secondary_tint_linear(secondary_tint))
                .with_secondary_strength(1.15)
                .with_tangent_rotation(FRAC_PI_2),
        );
        #[cfg(not(feature = "pbr-strand"))]
        let _ = (shift, primary_gloss, secondary_tint);
        mat
    }

    fn sync_materials(&mut self) {
        let velvet = Self::make_velvet_material(
            self.velvet_albedo,
            self.velvet_normal,
            self.strand_shift,
            self.velvet_fuzz,
        );
        for &node in &self.velvet_nodes {
            if let Some(m) = self.scene.material_mut(node) {
                *m = velvet;
            }
        }
        let silk = Self::make_silk_material(
            self.fiber_normal,
            self.strand_shift,
            self.primary_gloss,
            self.secondary_tint,
            self.velvet_fuzz,
        );
        if let Some(m) = self.scene.material_mut(self.silk_torus) {
            *m = silk;
        }
        let hair = Self::make_hair_material(
            self.fiber_normal,
            self.strand_shift,
            self.primary_gloss,
            self.secondary_tint,
        );
        if let Some(m) = self.scene.material_mut(self.strand_sphere) {
            *m = hair;
        }
    }
}

impl FeatureScene for VelvetStrand {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !self.rotate || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.phase = (self.phase + dt) % (TAU * 16.0);
        let yaw = self.phase * 0.42;
        if let Some(t) = self.scene.transform_mut(self.silk_torus) {
            *t = Transform::from_translation(Vec3::new(0.0, 1.56, 0.05)).with_rotation(
                Quat::from_euler(
                    EulerRot::XYZ,
                    0.48 + 0.14 * (yaw * 0.7).sin(),
                    -0.32 + yaw,
                    0.18,
                ),
            );
        }
        if let Some(t) = self.scene.transform_mut(self.strand_sphere) {
            *t = Transform::from_translation(Vec3::new(2.05, 1.48, 0.0)).with_rotation(
                Quat::from_euler(EulerRot::XYZ, 0.18, -0.35 + yaw * 0.75, 0.0),
            );
        }
    }

    fn is_animating(&self) -> bool {
        self.rotate
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::slider(
                "strand-shift",
                "Strand shift",
                self.strand_shift,
                SHIFT_RANGE.0,
                SHIFT_RANGE.1,
            ),
            Control::slider(
                "primary-gloss",
                "Primary gloss",
                self.primary_gloss,
                GLOSS_RANGE.0,
                GLOSS_RANGE.1,
            ),
            Control::slider(
                "secondary-tint",
                "Secondary tint",
                self.secondary_tint,
                TINT_RANGE.0,
                TINT_RANGE.1,
            ),
            Control::slider(
                "velvet-fuzz",
                "Velvet fuzz",
                self.velvet_fuzz,
                FUZZ_RANGE.0,
                FUZZ_RANGE.1,
            ),
            Control::toggle("rotate", "Rotate exhibits", self.rotate),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("strand-shift", ControlInput::Slider(v)) if v.is_finite() => {
                self.strand_shift = v.clamp(SHIFT_RANGE.0, SHIFT_RANGE.1);
                self.sync_materials();
            }
            ("primary-gloss", ControlInput::Slider(v)) if v.is_finite() => {
                self.primary_gloss = v.clamp(GLOSS_RANGE.0, GLOSS_RANGE.1);
                self.sync_materials();
            }
            ("secondary-tint", ControlInput::Slider(v)) if v.is_finite() => {
                self.secondary_tint = v.clamp(TINT_RANGE.0, TINT_RANGE.1);
                self.sync_materials();
            }
            ("velvet-fuzz", ControlInput::Slider(v)) if v.is_finite() => {
                self.velvet_fuzz = v.clamp(FUZZ_RANGE.0, FUZZ_RANGE.1);
                self.sync_materials();
            }
            ("rotate", ControlInput::Toggle(on)) => {
                self.rotate = on;
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        let shift2 = (-self.strand_shift * 1.65).clamp(-1.0, 1.0);
        let tint_label = if self.secondary_tint < 0.33 {
            "Silver Rose"
        } else if self.secondary_tint < 0.67 {
            "Champagne Gold"
        } else {
            "Copper Amber"
        };
        let exp1 = (3.0 + 6.0 * self.primary_gloss).exp2();
        vec![
            Readout::new(
                "Lobe shifts",
                format!("{:+.2} / {:+.2}", self.strand_shift, shift2),
            ),
            Readout::new("Primary exp", format!("{exp1:.0}")),
            Readout::new("Secondary tint", tint_label),
            Readout::new("Velvet fuzz", format!("{:.2}×", self.velvet_fuzz)),
        ]
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn anti_aliasing(&self) -> Option<AntiAliasing> {
        Some(AntiAliasing::Fxaa)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn velvet_strand_controls_update_materials_and_ignore_nan() {
        let mut scene = VelvetStrand::new();
        assert_eq!(VelvetStrand::INFO.id, "velvet-strand");
        assert!(scene.is_animating());

        scene.apply("strand-shift", ControlInput::Slider(0.25));
        scene.apply("primary-gloss", ControlInput::Slider(0.92));
        scene.apply("secondary-tint", ControlInput::Slider(0.9));
        scene.apply("velvet-fuzz", ControlInput::Slider(1.8));
        scene.apply("strand-shift", ControlInput::Slider(f32::NAN));
        scene.apply("rotate", ControlInput::Toggle(false));
        assert!(!scene.is_animating());

        #[cfg(feature = "pbr-strand")]
        {
            let hair = scene
                .scene
                .material_mut(scene.strand_sphere)
                .copied()
                .unwrap_or_default();
            let p = hair.strand.unwrap_or_default();
            assert!((p.primary_shift - 0.25).abs() < 1e-6);
            assert!((p.primary_gloss - 0.92).abs() < 1e-6);

            let velvet = scene
                .scene
                .material_mut(scene.velvet_nodes[0])
                .copied()
                .unwrap_or_default();
            let vp = velvet.strand.unwrap_or_default();
            assert!((vp.velvet_fuzz - 1.8).abs() < 1e-6);
        }
    }

    #[test]
    fn velvet_strand_steps_deterministically() {
        let mut scene = VelvetStrand::new();
        let before = scene
            .scene
            .transform_mut(scene.silk_torus)
            .map(|t| t.rotation)
            .unwrap_or(Quat::IDENTITY);
        scene.step(0.5);
        let after = scene
            .scene
            .transform_mut(scene.silk_torus)
            .map(|t| t.rotation)
            .unwrap_or(Quat::IDENTITY);
        assert_ne!(before, after);
    }
}
