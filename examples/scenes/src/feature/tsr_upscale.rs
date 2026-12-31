//! Feature scene `tsr-upscale`: a sunlit high-frequency architectural atrium showcasing Temporal
//! Super-Resolution (`TSR` / `FSR 2`-grade motion-vector upscaling + reversible HDR `RCAS`
//! sharpening).
//!
//! Combines fine alpha-cutout brass filigree gratings, dozens of sub-pixel vertical mezzanine
//! railings and tension cables, a perspective-foreshortened marble-and-brass checkerboard mosaic
//! floor, and a multi-axis rotating kinetic astrolabe sculpture so differences between internal
//! render resolution and temporally reconstructed native output are immediately legible.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, CylinderGeometry, DirectionalLight, HemisphereLight, Mesh, NodeId,
    PlaneGeometry, PointLight, Scene, SphereGeometry, StandardMaterial, Texture2D, TextureFilter,
    TextureWrap, TorusGeometry, Transform,
};

use super::{Control, ControlInput, FeatureInfo, FeatureScene, FeatureToneMapping, Readout};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x0b0f17;
const REFERENCE_OUTPUT: (u32, u32) = (2560, 1440);
const DEFAULT_PRESET_IDX: usize = 1;
const DEFAULT_SHARPNESS: f32 = 0.38;

const PRESET_LABELS: &[&str] = &["Native", "Quality 67%", "Balanced 58%", "Performance 50%"];

/// Internal render-scale preset requested by a [`FeatureScene`] ([`FeatureScene::tsr`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FeatureTsrPreset {
    /// `1.00×` native output resolution (`100%` shaded pixels).
    Native,
    /// `0.67×` per-axis internal scale (`~44.9%` shaded pixels, `~55.1%` pixel savings).
    #[default]
    Quality,
    /// `0.58×` per-axis internal scale (`~33.6%` shaded pixels, `~66.4%` pixel savings).
    Balanced,
    /// `0.50×` per-axis internal scale (`25.0%` shaded pixels, `75.0%` pixel savings).
    Performance,
}

impl FeatureTsrPreset {
    const ALL: [Self; 4] = [
        Self::Native,
        Self::Quality,
        Self::Balanced,
        Self::Performance,
    ];

    /// Per-axis internal render scale in `0.50..=1.00`.
    #[inline]
    #[must_use]
    pub const fn render_scale(self) -> f32 {
        match self {
            Self::Native => 1.00,
            Self::Quality => 0.67,
            Self::Balanced => 0.58,
            Self::Performance => 0.50,
        }
    }

    /// Base jitter phase count (`8` at native, auto-scaled by `ceil(8 / scale²)`).
    #[inline]
    #[must_use]
    pub fn jitter_phases(self) -> u32 {
        let s = self.render_scale();
        (8.0 / (s * s)).ceil() as u32
    }

    /// Scaled `(render_w, render_h)` for an output of `(out_w, out_h)`.
    #[inline]
    #[must_use]
    pub fn scaled_dimensions(self, out_w: u32, out_h: u32) -> (u32, u32) {
        let s = self.render_scale();
        (
            ((out_w.max(1) as f32 * s).round() as u32).max(1),
            ((out_h.max(1) as f32 * s).round() as u32).max(1),
        )
    }
}

/// Temporal Super-Resolution parameters a [`FeatureScene`] asks its host to apply.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureTsr {
    /// Selected internal render-scale preset.
    pub preset: FeatureTsrPreset,
    /// Reversible HDR `RCAS` edge-preserving sharpening strength (`0.0..=1.0`).
    pub sharpness: f32,
}

/// High-frequency architectural atrium showcasing Temporal Super-Resolution (`TSR`).
#[derive(Clone, Debug)]
pub struct TsrUpscaleAtrium {
    scene: Scene,
    outer_ring: NodeId,
    mid_ring: NodeId,
    inner_ring: NodeId,
    orrery_arm: NodeId,
    preset_idx: usize,
    sharpness: f32,
    animate: bool,
    time: f32,
}

impl Default for TsrUpscaleAtrium {
    fn default() -> Self {
        Self::new()
    }
}

/// Procedural `256 × 256` marble-and-brass inlay checkerboard mosaic albedo + normal map with
/// fine hairline brass borders that severely alias without temporal super-resolution.
fn build_mosaic_floor_textures() -> (Texture2D, Texture2D) {
    const N: usize = 256;
    const TILES: f32 = 8.0;
    let mut albedo = vec![0_u8; N * N * 4];
    let mut normal = vec![0_u8; N * N * 4];
    let mut height = vec![0.5_f32; N * N];

    for py in 0..N {
        let v = (py as f32 + 0.5) / N as f32;
        let tv = v * TILES;
        let iy = tv.floor() as i32;
        let fv = tv.fract();

        for px in 0..N {
            let u = (px as f32 + 0.5) / N as f32;
            let tu = u * TILES;
            let ix = tu.floor() as i32;
            let fu = tu.fract();

            let edge_dist = fu.min(1.0 - fu).min(fv.min(1.0 - fv));
            let is_grout = edge_dist < 0.028;
            let is_brass_inlay = (0.028..0.068).contains(&edge_dist);
            let is_light_tile = ((ix + iy) & 1) == 0;

            let vein = ((u * 26.0 + (v * 18.0).sin() * 1.4).sin() * 0.5 + 0.5).powi(3);
            let (r, g, b, h) = if is_grout {
                (0.09, 0.10, 0.12, 0.15)
            } else if is_brass_inlay {
                (0.83, 0.65, 0.31, 0.62)
            } else if is_light_tile {
                let t = 0.80 - 0.12 * vein;
                (t * 0.98, t * 0.95, t * 0.89, 0.55 - 0.04 * vein)
            } else {
                let t = 0.17 + 0.08 * vein;
                (t * 0.86, t * 0.94, t * 1.08, 0.52 + 0.03 * vein)
            };

            let idx = (py * N + px) * 4;
            albedo[idx] = (r.clamp(0.0, 1.0) * 255.0) as u8;
            albedo[idx + 1] = (g.clamp(0.0, 1.0) * 255.0) as u8;
            albedo[idx + 2] = (b.clamp(0.0, 1.0) * 255.0) as u8;
            albedo[idx + 3] = 255;
            height[py * N + px] = h;
        }
    }

    for py in 0..N {
        let ym = (py + N - 1) % N;
        let yp = (py + 1) % N;
        for px in 0..N {
            let xm = (px + N - 1) % N;
            let xp = (px + 1) % N;
            let dx = (height[py * N + xp] - height[py * N + xm]) * 2.4;
            let dy = (height[yp * N + px] - height[ym * N + px]) * 2.4;
            let n = Vec3::new(-dx, -dy, 1.0).normalize();
            let idx = (py * N + px) * 4;
            normal[idx] = ((n.x * 0.5 + 0.5) * 255.0) as u8;
            normal[idx + 1] = ((n.y * 0.5 + 0.5) * 255.0) as u8;
            normal[idx + 2] = ((n.z * 0.5 + 0.5) * 255.0) as u8;
            normal[idx + 3] = 255;
        }
    }

    (
        Texture2D::from_rgba8(N as u32, N as u32, albedo)
            .with_wrap(TextureWrap::Repeat)
            .with_filter(TextureFilter::Linear),
        Texture2D::from_rgba8(N as u32, N as u32, normal)
            .with_wrap(TextureWrap::Repeat)
            .with_filter(TextureFilter::Linear),
    )
}

/// Procedural `128 × 128` Art-Deco perforated brass lattice RGBA cutout texture (crisp diagonal
/// lattice + vertical bars + circular rosette rings).
fn build_brass_grating_texture() -> Texture2D {
    const N: u32 = 128;
    let size = N as f32;
    let mut rgba = Vec::with_capacity((N * N * 4) as usize);
    for y in 0..N {
        let v = (y as f32 + 0.5) / size;
        for x in 0..N {
            let u = (x as f32 + 0.5) / size;
            // Repeat 2×2 cells per tile for seamless high-frequency perforation.
            let cu = (u * 2.0).fract() - 0.5;
            let cv = (v * 2.0).fract() - 0.5;

            let diag1 = (cu - cv).abs() / std::f32::consts::SQRT_2;
            let diag2 = (cu + cv).abs() / std::f32::consts::SQRT_2;
            let border = (0.5 - cu.abs()).min(0.5 - cv.abs());
            let ring = ((cu * cu + cv * cv).sqrt() - 0.27).abs();

            let min_wire = diag1.min(diag2).min(border * 1.15).min(ring);
            let coverage = ((0.052 - min_wire) * 42.0).clamp(0.0, 1.0);
            let sheen = (0.86 + 0.14 * (1.0 - min_wire * 8.0).clamp(0.0, 1.0)).clamp(0.0, 1.0);
            rgba.extend_from_slice(&[
                (238.0 * sheen) as u8,
                (194.0 * sheen) as u8,
                (106.0 * sheen) as u8,
                (coverage * 255.0) as u8,
            ]);
        }
    }
    Texture2D::from_rgba8(N, N, rgba)
        .with_wrap(TextureWrap::Repeat)
        .with_filter(TextureFilter::Linear)
}

impl TsrUpscaleAtrium {
    /// Registry metadata for the `tsr-upscale` feature scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "tsr-upscale",
        title: "TSR Super-Resolution",
        summary: "Temporal Super-Resolution (TSR) reconstructs fine alpha-cutout brass gratings, \
                  sub-pixel mezzanine railings, a marble mosaic floor, and a kinetic astrolabe \
                  from 50%–67% internal resolution using 3×3 dilated motion vectors, thin-edge \
                  YCoCg variance clipping, and reversible HDR RCAS sharpening.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 1.65, -0.35),
            yaw: 0.34,
            pitch: 0.14,
            distance: 6.4,
            fov_y: 0.72,
        },
    };

    /// Builds the architectural atrium defaulting to [`FeatureTsrPreset::Quality`] (`67%`) with
    /// kinetic animation paused so converged supersampling and idle rest can be inspected first.
    #[must_use]
    pub fn new() -> Self {
        let sun_dir = Vec3::new(-0.46, 0.72, 0.52).normalize();
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0xdbe8ff, 0.24))
            .with_hemisphere_light(HemisphereLight::new(0x9ec5ff, 0x1a1510, 0.42))
            .with_directional_light(
                DirectionalLight::new(sun_dir, 2.5)
                    .with_color_hex(0xffe7c2)
                    .with_cast_shadow(true)
                    .with_csm(3, 32.0),
            );

        scene.add_point_light(PointLight::new(
            Vec3::new(0.0, 1.85, -0.4),
            0xffbe5c,
            3.2,
            9.5,
        ));
        scene.add_point_light(PointLight::new(
            Vec3::new(-3.2, 3.4, 1.6),
            0x7dd3fc,
            2.2,
            10.0,
        ));
        scene.add_point_light(PointLight::new(
            Vec3::new(3.2, 3.4, 1.6),
            0xfbbf24,
            2.0,
            10.0,
        ));
        // Warm amber backlight behind the perforated rear brass filigree screens so every
        // sub-pixel lattice aperture glows cleanly against the deep night-gallery backdrop.
        scene.add_point_light(PointLight::new(
            Vec3::new(0.0, 2.6, -6.2),
            0xffb84d,
            4.2,
            9.0,
        ));

        let (floor_albedo, floor_normal) = build_mosaic_floor_textures();
        let floor_alb_id = scene.add_texture(floor_albedo);
        let floor_nrm_id = scene.add_texture(floor_normal);
        let grate_id = scene.add_texture(build_brass_grating_texture());

        let mosaic_mat = StandardMaterial::from_hex(0xffffff)
            .with_roughness(0.24)
            .with_metallic(0.10)
            .with_clearcoat(0.35, 0.14)
            .with_albedo_map(floor_alb_id)
            .with_normal_map(floor_nrm_id)
            .with_uv_scale(5.5, 5.5);

        let dark_stone = StandardMaterial::from_hex(0x1f2530)
            .with_roughness(0.62)
            .with_metallic(0.06);
        let warm_limestone = StandardMaterial::from_hex(0xc9bca6)
            .with_roughness(0.68)
            .with_metallic(0.02);
        let polished_brass = StandardMaterial::from_hex(0xe8be66)
            .with_metallic(0.94)
            .with_roughness(0.18);
        let brushed_steel = StandardMaterial::from_hex(0xcbd5e1)
            .with_metallic(0.90)
            .with_roughness(0.24);
        let brass_grating_mat = StandardMaterial::from_hex(0xf3cd78)
            .with_metallic(0.92)
            .with_roughness(0.26)
            .with_albedo_map(grate_id)
            .with_uv_scale(5.0, 6.5)
            .with_alpha_cutoff(0.48)
            .with_double_sided(true);

        // 1. Main checkerboard marble-and-brass mosaic floor + recessed grating trenches.
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(13.0, 0.24, 13.0), mosaic_mat)
                .with_name("Mosaic floor")
                .with_xyz(0.0, -0.12, -0.4),
        );
        for z_trench in [-2.6_f32, 1.8] {
            let mut floor_grate = brass_grating_mat;
            floor_grate = floor_grate.with_uv_scale(14.0, 1.6);
            scene.add_mesh(
                Mesh::new(PlaneGeometry::new(8.4, 0.52), floor_grate)
                    .with_name("Floor brass grate")
                    .with_xyz(0.0, 0.008, z_trench),
            );
        }

        // 2. Two-story colonnade piers, mezzanine deck, and tall rear brass filigree screens.
        for side in [-1.0_f32, 1.0] {
            let x_col = side * 4.3;
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.65, 0.28, 10.6), dark_stone)
                    .with_name("Mezzanine beam")
                    .with_xyz(x_col, 2.85, -0.6),
            );
            for i in 0..4 {
                let z = -4.5 + i as f32 * 2.6;
                scene.add_mesh(
                    Mesh::new(CylinderGeometry::uniform(0.24, 5.2, 24), warm_limestone)
                        .with_name("Atrium column")
                        .with_xyz(x_col, 2.6, z),
                );
                scene.add_mesh(
                    Mesh::new(BoxGeometry::new(0.68, 0.20, 0.68), dark_stone)
                        .with_name("Column plinth")
                        .with_xyz(x_col, 0.10, z),
                );
                scene.add_mesh(
                    Mesh::new(CylinderGeometry::uniform(0.27, 0.10, 24), polished_brass)
                        .with_name("Column brass collar")
                        .with_xyz(x_col, 2.72, z),
                );
            }
        }

        // Rear mezzanine gallery bridge + three tall perforated brass grating screens backlit by sky.
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(9.4, 0.26, 1.8), dark_stone)
                .with_name("Rear mezzanine bridge")
                .with_xyz(0.0, 2.85, -4.4),
        );
        for bay in -1..=1 {
            let bx = bay as f32 * 2.65;
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.28, 5.4, 0.42), warm_limestone)
                    .with_name("Screen mullion left")
                    .with_xyz(bx - 1.18, 2.7, -5.35),
            );
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.28, 5.4, 0.42), warm_limestone)
                    .with_name("Screen mullion right")
                    .with_xyz(bx + 1.18, 2.7, -5.35),
            );
            scene.add_mesh(
                Mesh::new(PlaneGeometry::new(2.08, 4.85), brass_grating_mat)
                    .with_name("Arch brass filigree screen")
                    .with_xyz(bx, 2.62, -5.35)
                    .with_rotation(Quat::from_rotation_x(FRAC_PI_2)),
            );
        }
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(9.8, 0.42, 0.56), dark_stone)
                .with_name("Rear architrave")
                .with_xyz(0.0, 5.32, -5.35),
        );

        // 3. High-frequency thin vertical railings along the rear mezzanine & foreground balustrades.
        // Rear mezzanine railing (41 sub-pixel vertical balusters + top/bottom brass rails).
        for y_rail in [3.02_f32, 3.86] {
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(8.2, 0.045, 0.045), polished_brass)
                    .with_name("Mezzanine handrail")
                    .with_xyz(0.0, y_rail, -3.55),
            );
        }
        for i in 0..41 {
            let x = -4.0 + i as f32 * 0.20;
            let mat = if i % 4 == 0 {
                polished_brass
            } else {
                brushed_steel
            };
            let r = if i % 4 == 0 { 0.018 } else { 0.011 };
            scene.add_mesh(
                Mesh::new(CylinderGeometry::uniform(r, 0.84, 10), mat)
                    .with_name("Mezzanine baluster")
                    .with_xyz(x, 3.44, -3.55),
            );
        }

        // Foreground left & right low gallery railings framing the sculpture court.
        for side in [-1.0_f32, 1.0] {
            let cx = side * 2.55;
            for y_rail in [0.16_f32, 0.88] {
                scene.add_mesh(
                    Mesh::new(BoxGeometry::new(2.1, 0.04, 0.04), polished_brass)
                        .with_name("Court rail")
                        .with_xyz(cx, y_rail, 1.05),
                );
            }
            for i in 0..17 {
                let x = cx - 0.96 + i as f32 * 0.12;
                scene.add_mesh(
                    Mesh::new(CylinderGeometry::uniform(0.010, 0.72, 8), brushed_steel)
                        .with_name("Court vertical spindle")
                        .with_xyz(x, 0.52, 1.05),
                );
            }
        }

        // Overhead tension cables spanning the atrium ceiling for sub-pixel diagonal edge stress.
        for i in 0..6 {
            let z = -3.8 + i as f32 * 1.15;
            let tilt = 0.018 * (i as f32 - 2.5);
            scene.add_mesh(
                Mesh::new(CylinderGeometry::uniform(0.010, 8.6, 8), brushed_steel)
                    .with_name("Overhead tension cable")
                    .with_xyz(0.0, 4.75 - (i % 2) as f32 * 0.12, z)
                    .with_rotation(Quat::from_rotation_z(FRAC_PI_2 + tilt)),
            );
        }

        // 4. Stepped centerpiece plinth & multi-axis rotating kinetic astrolabe sculpture.
        scene.add_mesh(
            Mesh::new(CylinderGeometry::new(1.38, 1.52, 0.18, 32), dark_stone)
                .with_name("Sculpture base step")
                .with_xyz(0.0, 0.09, -0.4),
        );
        scene.add_mesh(
            Mesh::new(CylinderGeometry::new(0.95, 1.06, 0.24, 32), warm_limestone)
                .with_name("Sculpture upper plinth")
                .with_xyz(0.0, 0.30, -0.4),
        );
        scene.add_mesh(
            Mesh::new(TorusGeometry::new(0.98, 0.032, 16, 64), polished_brass)
                .with_name("Plinth brass trim")
                .with_xyz(0.0, 0.42, -0.4)
                .with_rotation(Quat::from_rotation_x(FRAC_PI_2)),
        );

        let pivot = Vec3::new(0.0, 1.78, -0.4);
        scene.add_mesh(
            Mesh::new(CylinderGeometry::uniform(0.055, 1.36, 16), dark_stone)
                .with_name("Astrolabe stem")
                .with_xyz(0.0, 1.05, -0.4),
        );
        scene.add_mesh(
            Mesh::new(
                SphereGeometry::new(0.28, 32),
                StandardMaterial::emissive_hex(0xffc966, 2.6),
            )
            .with_name("Astrolabe solar core")
            .with_xyz(pivot.x, pivot.y, pivot.z),
        );

        let outer_ring = scene.add_group("Outer gimbal", Transform::from_translation(pivot));
        scene.add_mesh_to(
            outer_ring,
            Mesh::new(TorusGeometry::new(1.12, 0.042, 20, 72), polished_brass)
                .with_name("Outer brass ring"),
        );
        for spoke in 0..8 {
            let a = spoke as f32 * (PI * 0.25);
            scene.add_mesh_to(
                outer_ring,
                Mesh::new(CylinderGeometry::uniform(0.009, 0.32, 8), brushed_steel)
                    .with_name("Outer Vernier tick")
                    .with_xyz(a.cos() * 0.96, a.sin() * 0.96, 0.0)
                    .with_rotation(Quat::from_rotation_z(a + FRAC_PI_2)),
            );
        }

        let mid_ring = scene.add_group("Middle gimbal", Transform::from_translation(pivot));
        scene.add_mesh_to(
            mid_ring,
            Mesh::new(TorusGeometry::new(0.84, 0.034, 18, 64), brushed_steel)
                .with_name("Middle steel ring"),
        );

        let inner_ring = scene.add_group("Inner gimbal", Transform::from_translation(pivot));
        scene.add_mesh_to(
            inner_ring,
            Mesh::new(TorusGeometry::new(0.56, 0.028, 16, 56), polished_brass)
                .with_name("Inner brass ring"),
        );

        let orrery_arm = scene.add_group("Orrery arm", Transform::from_translation(pivot));
        scene.add_mesh_to(
            orrery_arm,
            Mesh::new(CylinderGeometry::uniform(0.014, 2.55, 10), polished_brass)
                .with_name("Orrery balance rod")
                .with_rotation(Quat::from_rotation_z(FRAC_PI_2)),
        );
        for (x_orb, mat) in [
            (-1.28_f32, StandardMaterial::chrome().with_roughness(0.06)),
            (1.28_f32, StandardMaterial::gold().with_roughness(0.10)),
        ] {
            scene.add_mesh_to(
                orrery_arm,
                Mesh::new(SphereGeometry::new(0.13, 28), mat)
                    .with_name("Orrery counterweight sphere")
                    .with_xyz(x_orb, 0.0, 0.0),
            );
        }

        let mut this = Self {
            scene,
            outer_ring,
            mid_ring,
            inner_ring,
            orrery_arm,
            preset_idx: DEFAULT_PRESET_IDX,
            sharpness: DEFAULT_SHARPNESS,
            animate: false,
            time: 0.35,
        };
        this.sync_kinetic_sculpture();
        this
    }

    /// Currently selected [`FeatureTsrPreset`].
    #[inline]
    #[must_use]
    pub fn preset(&self) -> FeatureTsrPreset {
        FeatureTsrPreset::ALL
            .get(self.preset_idx)
            .copied()
            .unwrap_or_default()
    }

    fn sync_kinetic_sculpture(&mut self) {
        let t = self.time;
        if let Some(tr) = self.scene.transform_mut(self.outer_ring) {
            tr.rotation = Quat::from_rotation_y(t * 0.65) * Quat::from_rotation_x(0.32);
        }
        if let Some(tr) = self.scene.transform_mut(self.mid_ring) {
            tr.rotation = Quat::from_rotation_x(t * 0.92 + 0.5) * Quat::from_rotation_z(0.45);
        }
        if let Some(tr) = self.scene.transform_mut(self.inner_ring) {
            tr.rotation = Quat::from_rotation_z(t * 1.25) * Quat::from_rotation_y(t * 0.55);
        }
        if let Some(tr) = self.scene.transform_mut(self.orrery_arm) {
            tr.rotation = Quat::from_rotation_y(-t * 0.85 + 0.4)
                * Quat::from_rotation_z(0.18 * (t * 1.4).sin());
        }
    }
}

impl FeatureScene for TsrUpscaleAtrium {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if self.animate && dt > 0.0 && dt.is_finite() {
            self.time = (self.time + dt).rem_euclid(TAU * 100.0);
            self.sync_kinetic_sculpture();
        }
    }

    fn is_animating(&self) -> bool {
        self.animate
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn tsr(&self) -> Option<FeatureTsr> {
        Some(FeatureTsr {
            preset: self.preset(),
            sharpness: self.sharpness,
        })
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::choice("preset", "TSR Preset", PRESET_LABELS, self.preset_idx)
                .with_hint("Internal scene scale reconstructed temporally to 100% output"),
            Control::slider("sharpness", "RCAS Sharpness", self.sharpness, 0.0, 1.0),
            Control::toggle("animate", "Animate", self.animate)
                .with_hint("Spins the kinetic astrolabe to exercise 3×3 dilated motion vectors"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("preset", ControlInput::Choice(idx)) if idx < PRESET_LABELS.len() => {
                self.preset_idx = idx;
            }
            ("sharpness", ControlInput::Slider(v)) if v.is_finite() => {
                self.sharpness = v.clamp(0.0, 1.0);
            }
            ("animate", ControlInput::Toggle(on)) => {
                self.animate = on;
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        let preset = self.preset();
        let (nw, nh) = REFERENCE_OUTPUT;
        let (rw, rh) = preset.scaled_dimensions(nw, nh);
        let shaded_pct = (rw as f64 * rh as f64) / (nw as f64 * nh as f64) * 100.0;
        let saved_pct = (100.0 - shaded_pct).max(0.0);
        vec![
            Readout::new("Internal (QHD)", format!("{rw} × {rh}")),
            Readout::new("Native output", format!("{nw} × {nh}")),
            Readout::new(
                "Pixel savings",
                format!("{saved_pct:.0}% saved ({shaded_pct:.0}% shaded)"),
            ),
            Readout::new(
                "Halton phases",
                format!("{} frames", preset.jitter_phases()),
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_controls_update_tsr_request_and_resolution_readouts() {
        let mut atrium = TsrUpscaleAtrium::new();
        assert_eq!(atrium.preset(), FeatureTsrPreset::Quality);
        assert!(!atrium.is_animating());

        let initial_tsr = atrium.tsr().expect("tsr enabled");
        assert_eq!(initial_tsr.preset, FeatureTsrPreset::Quality);
        assert!((initial_tsr.sharpness - DEFAULT_SHARPNESS).abs() < 1e-6);

        // Switch to Performance 50%: 1280 × 720 internal -> 2560 × 1440 native (75% saved, 32 phases).
        atrium.apply("preset", ControlInput::Choice(3));
        assert_eq!(atrium.preset(), FeatureTsrPreset::Performance);
        let readouts = atrium.readouts();
        assert!(readouts.iter().any(|r| r.value == "1280 × 720"));
        assert!(readouts.iter().any(|r| r.value.contains("75% saved")));
        assert!(readouts.iter().any(|r| r.value == "32 frames"));

        // Exercise animation determinism and idle rest.
        atrium.apply("animate", ControlInput::Toggle(true));
        assert!(atrium.is_animating());
        let before = atrium.scene().world_matrix(atrium.outer_ring);
        atrium.step(0.5);
        let after = atrium.scene().world_matrix(atrium.outer_ring);
        assert_ne!(before, after);
    }
}
