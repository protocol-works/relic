//! Feature scene `sdf-shadows`: *Sunlit Sculptural Brutalist Travertine & Warm-Sandstone Pavilion*
//! showcasing Wave 37B Global 3D Signed Distance Field Soft Shadows (`DFSS`), hemisphere cone-
//! marched Distance Field Ambient Occlusion (`DFAO`), and the real-time **SDF Iso-Slice Debug
//! Overlay** (`96 × 48 × 96` `R16Float` 3D volume = `864 KiB`, `wgpu::Features::empty()`).

use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::sync::OnceLock;

use relic_core::glam::{Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, AtmosphereConfig, BoxGeometry, CylinderGeometry, DirectionalLight,
    GlobalSdfConfig, GlobalSdfVolume, HemisphereLight, Mesh, Scene, SphereGeometry,
    StandardMaterial, Texture2D, TextureFilter, TextureWrap, TorusGeometry, Transform,
};

use super::{
    AntiAliasing, Control, ControlInput, FeatureInfo, FeatureScene, FeatureToneMapping, Readout,
};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x161310;
const TEX_SIDE: usize = 256;

const SOFTNESS_RANGE: (f32, f32) = (0.015, 0.36);
const DFAO_RANGE: (f32, f32) = (0.0, 1.50);
const SUN_ELEV_DEG_RANGE: (f32, f32) = (14.0, 72.0);
const SUN_AZIM_DEG_RANGE: (f32, f32) = (-80.0, 80.0);

const DEFAULT_SOFTNESS: f32 = 0.105;
const DEFAULT_DFAO_STRENGTH: f32 = 0.98;
const DEFAULT_SUN_ELEV_DEG: f32 = 28.5;
const DEFAULT_SUN_AZIM_DEG: f32 = -31.0;

#[derive(Clone, Copy)]
enum StoneKind {
    RomanTravertinePavers,
    WarmSandstoneAshlar,
    FlutedTravertineColumn,
}

fn value_noise(x: f32, y: f32, period: i32, seed: i32) -> f32 {
    let (ix, iy) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - x.floor(), y - y.floor());
    let corner = |dx: i32, dy: i32| {
        hash(
            (ix + dx).rem_euclid(period) + (iy + dy).rem_euclid(period) * period,
            seed,
        )
    };
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let top = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * sx;
    let bot = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * sx;
    top + (bot - top) * sy
}

fn fbm2(px: usize, py: usize, base_cells: i32, octaves: u32, seed: i32) -> f32 {
    let (mut sum, mut weight, mut norm) = (0.0_f32, 1.0_f32, 0.0_f32);
    for oct in 0..octaves {
        let cells = base_cells << oct;
        let scale = cells as f32 / TEX_SIDE as f32;
        sum += value_noise(
            px as f32 * scale,
            py as f32 * scale,
            cells,
            seed + oct as i32 * 17,
        ) * weight;
        norm += weight;
        weight *= 0.5;
    }
    sum / norm.max(1.0e-6)
}

/// Generates a deterministic `256 × 256` seamless `(albedo, normal)` pair for honed Roman
/// travertine pavers, warm dressed sandstone ashlar masonry, or fluted colonnade shafts.
fn build_stone_textures(kind: StoneKind, seed: i32) -> (Texture2D, Texture2D) {
    let mut albedo = vec![0_u8; TEX_SIDE * TEX_SIDE * 4];
    let mut height = vec![0.5_f32; TEX_SIDE * TEX_SIDE];

    for py in 0..TEX_SIDE {
        let v = py as f32 / TEX_SIDE as f32;
        for px in 0..TEX_SIDE {
            let u = px as f32 / TEX_SIDE as f32;
            let low = fbm2(px, py, 6, 3, seed);
            let mid = fbm2(px, py, 16, 2, seed + 41);
            let hi = fbm2(px, py, 48, 2, seed + 97);

            let (rgb, h) = match kind {
                StoneKind::RomanTravertinePavers => {
                    let cols = 4_usize;
                    let rows = 4_usize;
                    let row = (py * rows) / TEX_SIDE;
                    let stagger = if (row & 1) == 1 {
                        TEX_SIDE / (cols * 2)
                    } else {
                        0
                    };
                    let sx = (px + stagger) % TEX_SIDE;
                    let col = (sx * cols) / TEX_SIDE;
                    let lx = (sx * cols) % TEX_SIDE;
                    let ly = (py * rows) % TEX_SIDE;
                    let border = lx.min(TEX_SIDE - lx).min(ly.min(TEX_SIDE - ly));
                    let tile_tone = hash((row * cols + col) as i32, seed + 131);
                    if border < 4 {
                        let s = 0.56 + 0.08 * hi;
                        ([206.0 * s, 191.0 * s, 168.0 * s], 0.16 + 0.05 * hi)
                    } else {
                        let bevel = ((border as f32 - 4.0) / 8.0).clamp(0.0, 1.0);
                        let vein = ((u * 2.5 + v * 6.5 + low * 0.9 + tile_tone * 1.3) * TAU).sin();
                        let pores = (hi - 0.64).max(0.0) * 0.30;
                        let s = 0.84 + 0.08 * tile_tone + 0.045 * vein + 0.04 * (mid - 0.5) - pores;
                        (
                            [234.0 * s, 220.0 * s, 196.0 * s],
                            0.36 + 0.26 * bevel + 0.12 * vein + 0.10 * mid - pores * 1.4,
                        )
                    }
                }
                StoneKind::WarmSandstoneAshlar => {
                    let rows = 6_usize;
                    let cols = 3_usize;
                    let row = (py * rows) / TEX_SIDE;
                    let stagger = if (row & 1) == 1 {
                        TEX_SIDE / (cols * 2)
                    } else {
                        0
                    };
                    let sx = (px + stagger) % TEX_SIDE;
                    let col = (sx * cols) / TEX_SIDE;
                    let lx = (sx * cols) % TEX_SIDE;
                    let ly = (py * rows) % TEX_SIDE;
                    let mortar = lx < 4 || ly < 5;
                    let block_var = hash((row * cols + col) as i32, seed + 211);
                    let strata = ((v * 5.0 + low * 0.7) * TAU).sin() * 0.5 + 0.5;
                    if mortar {
                        let s = 0.52 + 0.08 * hi;
                        ([196.0 * s, 162.0 * s, 126.0 * s], 0.14 + 0.05 * hi)
                    } else {
                        let s = 0.76 + 0.14 * block_var + 0.07 * (mid - 0.5) + 0.04 * (hi - 0.5);
                        (
                            [
                                (222.0 + 14.0 * strata) * s,
                                (182.0 + 10.0 * strata) * s,
                                (138.0 + 6.0 * strata) * s,
                            ],
                            0.52 + 0.18 * low + 0.14 * mid + 0.08 * block_var,
                        )
                    }
                }
                StoneKind::FlutedTravertineColumn => {
                    let flute = (u * 20.0 * TAU).cos() * 0.5 + 0.5;
                    let drum_seam = ((v * 4.0).fract() - 0.5).abs() > 0.475;
                    if drum_seam {
                        ([150.0, 138.0, 120.0], 0.15)
                    } else {
                        let pores = (hi - 0.66).max(0.0) * 0.24;
                        let s = 0.80 + 0.11 * flute + 0.05 * (low - 0.5) - pores;
                        (
                            [232.0 * s, 214.0 * s, 186.0 * s],
                            0.24 + 0.56 * flute + 0.10 * mid - pores,
                        )
                    }
                }
            };

            height[py * TEX_SIDE + px] = h.clamp(0.0, 1.0);
            let idx = (py * TEX_SIDE + px) * 4;
            albedo[idx] = rgb[0].clamp(0.0, 255.0).round() as u8;
            albedo[idx + 1] = rgb[1].clamp(0.0, 255.0).round() as u8;
            albedo[idx + 2] = rgb[2].clamp(0.0, 255.0).round() as u8;
            albedo[idx + 3] = 255;
        }
    }

    let strength = match kind {
        StoneKind::RomanTravertinePavers => 2.2,
        StoneKind::WarmSandstoneAshlar => 2.5,
        StoneKind::FlutedTravertineColumn => 2.8,
    };
    let mut normal = vec![0_u8; TEX_SIDE * TEX_SIDE * 4];
    for py in 0..TEX_SIDE {
        let (ym, yp) = ((py + TEX_SIDE - 1) % TEX_SIDE, (py + 1) % TEX_SIDE);
        for px in 0..TEX_SIDE {
            let (xm, xp) = ((px + TEX_SIDE - 1) % TEX_SIDE, (px + 1) % TEX_SIDE);
            let dx = (height[py * TEX_SIDE + xp] - height[py * TEX_SIDE + xm]) * strength;
            let dy = (height[yp * TEX_SIDE + px] - height[ym * TEX_SIDE + px]) * strength;
            let n = Vec3::new(-dx, -dy, 1.0).normalize();
            let i = (py * TEX_SIDE + px) * 4;
            normal[i] = ((n.x * 0.5 + 0.5) * 255.0).round() as u8;
            normal[i + 1] = ((n.y * 0.5 + 0.5) * 255.0).round() as u8;
            normal[i + 2] = ((n.z * 0.5 + 0.5) * 255.0).round() as u8;
            normal[i + 3] = 255;
        }
    }

    let wrap = |tex: Texture2D| {
        tex.with_wrap(TextureWrap::Repeat)
            .with_filter(TextureFilter::Linear)
            .with_anisotropy(8)
    };
    (
        wrap(Texture2D::from_rgba8(
            TEX_SIDE as u32,
            TEX_SIDE as u32,
            albedo,
        )),
        wrap(Texture2D::from_linear_rgba8(
            TEX_SIDE as u32,
            TEX_SIDE as u32,
            normal,
        )),
    )
}

struct CachedPavilionAssets {
    travertine_albedo: Texture2D,
    travertine_normal: Texture2D,
    sandstone_albedo: Texture2D,
    sandstone_normal: Texture2D,
    column_albedo: Texture2D,
    column_normal: Texture2D,
    baked_sdf: GlobalSdfVolume,
}

static PAVILION_CACHE: OnceLock<CachedPavilionAssets> = OnceLock::new();

fn sun_direction_from_angles(elev_deg: f32, azim_deg: f32) -> Vec3 {
    let elev = elev_deg.to_radians();
    let azim = azim_deg.to_radians();
    let cos_e = elev.cos();
    Vec3::new(azim.sin() * cos_e, elev.sin(), azim.cos() * cos_e).normalize_or(Vec3::Y)
}

/// Sunlit sculptural brutalist travertine & warm-sandstone pavilion demonstrating sphere-traced
/// Global 3D SDF Soft Shadows (`DFSS`), Distance Field Ambient Occlusion (`DFAO`), and real-time
/// SDF iso-distance contour visualization.
#[derive(Clone, Debug)]
pub struct SdfShadowsPavilion {
    scene: Scene,
    penumbra_softness: f32,
    dfao_strength: f32,
    sun_elevation_deg: f32,
    sun_azimuth_deg: f32,
    base_azimuth_deg: f32,
    animate_sun: bool,
    debug_slice: bool,
}

impl Default for SdfShadowsPavilion {
    fn default() -> Self {
        Self::new()
    }
}

impl SdfShadowsPavilion {
    /// Registry metadata and home camera framing.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "sdf-shadows",
        title: "Global SDF Shadows",
        summary: "Sphere-traces a 96x48x96 R16Float 3D Global Signed Distance Field volume for \
                  Inigo Quilez contact-hardening to wide-penumbra directional soft shadows (DFSS), \
                  5-tap hemisphere cone-marched Distance Field Ambient Occlusion (DFAO) beneath \
                  brutalist travertine arches, and a live SDF iso-contour slice overlay.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(-0.05, 2.22, -1.15),
            yaw: 0.43,
            pitch: 0.14,
            distance: 15.75,
            fov_y: 0.65,
        },
    };

    /// Constructs the brutalist travertine & sandstone pavilion and attaches the `96 × 48 × 96`
    /// baked 3D [`GlobalSdfVolume`].
    #[must_use]
    pub fn new() -> Self {
        let mut demo = Self {
            scene: Scene::new(),
            penumbra_softness: DEFAULT_SOFTNESS,
            dfao_strength: DEFAULT_DFAO_STRENGTH,
            sun_elevation_deg: DEFAULT_SUN_ELEV_DEG,
            sun_azimuth_deg: DEFAULT_SUN_AZIM_DEG,
            base_azimuth_deg: DEFAULT_SUN_AZIM_DEG,
            animate_sun: false,
            debug_slice: false,
        };
        demo.build_scene();
        demo
    }

    fn populate_architecture(
        scene: &mut Scene,
        travertine_mat: StandardMaterial,
        sandstone_mat: StandardMaterial,
        column_mat: StandardMaterial,
        porphyry_mat: StandardMaterial,
        gilt_bronze: StandardMaterial,
    ) {
        let add_box = |sc: &mut Scene, s: [f32; 3], m: StandardMaterial, p: [f32; 3]| {
            sc.add_mesh(
                Mesh::new(BoxGeometry::new(s[0], s[1], s[2]), m).with_xyz(p[0], p[1], p[2]),
            );
        };
        // 1. Broad honed Roman travertine plaza (`28 x 28 m` at `y = 0.0`) + stepped inner podium.
        add_box(
            scene,
            [28.0, 0.50, 28.0],
            travertine_mat.with_uv_scale(9.0, 9.0),
            [0.0, -0.25, 0.0],
        );
        for &(bx, bz, bw, bd) in &[
            (0.0_f32, -9.6, 17.6, 0.8),
            (0.0, 7.6, 17.6, 0.8),
            (-8.4, -1.0, 0.8, 16.4),
            (8.4, -1.0, 0.8, 16.4),
        ] {
            add_box(
                scene,
                [bw, 0.16, bd],
                porphyry_mat.with_uv_scale(bw * 0.4, bd * 0.4),
                [bx, 0.08, bz],
            );
        }
        add_box(
            scene,
            [4.4, 0.16, 4.4],
            travertine_mat.with_uv_scale(2.0, 2.0),
            [0.0, 0.08, -1.1],
        );
        add_box(
            scene,
            [3.1, 0.18, 3.1],
            porphyry_mat.with_uv_scale(1.5, 1.5),
            [0.0, 0.25, -1.1],
        );

        // 2. Twin Fluted Colonnade Arcades (`x = ±3.8`, 4 bays along `z = -5.7, -2.3, 1.1, 4.5`).
        for &side_x in &[-3.8_f32, 3.8] {
            for &pz in &[-5.7_f32, -2.3, 1.1, 4.5] {
                add_box(
                    scene,
                    [1.06, 0.30, 1.06],
                    sandstone_mat.with_uv_scale(0.8, 0.4),
                    [side_x, 0.15, pz],
                );
                scene.add_mesh(
                    Mesh::new(
                        CylinderGeometry::uniform(0.38, 4.10, 28),
                        column_mat.with_uv_scale(1.0, 1.8),
                    )
                    .with_xyz(side_x, 2.35, pz),
                );
                add_box(
                    scene,
                    [1.02, 0.26, 1.02],
                    sandstone_mat.with_uv_scale(0.8, 0.35),
                    [side_x, 4.53, pz],
                );
            }
            add_box(
                scene,
                [0.88, 0.44, 12.0],
                sandstone_mat.with_uv_scale(1.0, 4.5),
                [side_x, 4.88, -0.6],
            );
        }

        // 3. Three Dramatic Floating Overhead Semicircular Stone Arches spanning the `7.6 m`
        //    courtyard width (`z = -5.7, -1.1, 3.5`), built from radial wedge voussoir blocks!
        for &arch_z in &[-5.7_f32, -1.1, 3.5] {
            let voussoirs = 13_usize;
            let arch_r = 3.80_f32;
            let spring_y = 4.92_f32;
            for i in 0..voussoirs {
                let frac = (i as f32 + 0.5) / voussoirs as f32;
                let theta = frac * PI;
                let vx = -arch_r * theta.cos();
                let vy = spring_y + arch_r * theta.sin() * 0.58;
                let tangent_angle = (0.58 * theta.cos()).atan2(theta.sin());
                let is_keystone = i == voussoirs / 2;
                let block_h = if is_keystone { 0.78 } else { 0.60 };
                let block_mat = if is_keystone {
                    travertine_mat.with_uv_scale(0.6, 0.6)
                } else {
                    sandstone_mat.with_uv_scale(0.7, 0.5)
                };
                scene.add_mesh(
                    Mesh::new(BoxGeometry::new(0.96, block_h, 0.76), block_mat).with_transform(
                        Transform::from_xyz(vx, vy, arch_z)
                            .with_rotation(Quat::from_rotation_z(tangent_angle)),
                    ),
                );
            }
        }

        // 4. Cantilevered Brutalist Pergola Louver Lintels spanning between the twin architraves.
        for idx in 0..6 {
            let lz = -4.2 + idx as f32 * 1.45;
            if (lz - (-1.1)).abs() >= 0.75 {
                add_box(
                    scene,
                    [7.40, 0.22, 0.34],
                    travertine_mat.with_uv_scale(3.2, 0.4),
                    [0.0, 4.96, lz],
                );
            }
        }

        // 5. Recessed Back Cloister Loggia, Left Portal Arch & Right Courtyard Bench (DFAO showcase).
        add_box(
            scene,
            [13.6, 4.8, 0.75],
            sandstone_mat.with_uv_scale(5.0, 2.0),
            [0.0, 2.4, -8.5],
        );
        add_box(
            scene,
            [12.4, 0.48, 2.5],
            travertine_mat.with_uv_scale(4.5, 1.2),
            [0.0, 2.85, -7.25],
        );
        for &pier_x in &[-5.4_f32, -1.8, 1.8, 5.4] {
            add_box(
                scene,
                [0.72, 2.62, 2.2],
                sandstone_mat.with_uv_scale(0.8, 1.2),
                [pier_x, 1.31, -7.25],
            );
        }
        for &dz in &[-1.15_f32, 1.15] {
            add_box(
                scene,
                [1.35, 2.15, 0.62],
                sandstone_mat.with_uv_scale(0.7, 1.0),
                [-5.55, 1.075, 0.6 + dz],
            );
        }
        add_box(
            scene,
            [1.55, 0.46, 3.20],
            travertine_mat.with_uv_scale(0.8, 1.5),
            [-5.55, 2.38, 0.6],
        );
        add_box(
            scene,
            [1.10, 0.20, 3.10],
            travertine_mat.with_uv_scale(0.7, 1.6),
            [5.35, 0.56, 1.4],
        );
        for &dz in &[-1.10_f32, 1.10] {
            add_box(
                scene,
                [0.86, 0.46, 0.36],
                porphyry_mat.with_uv_scale(0.5, 0.4),
                [5.35, 0.23, 1.4 + dz],
            );
        }

        // 6. Central Suspended Geometric Sculpture (`(0.0, 2.45, -1.1)`): interlocking patinated
        //    gilt-bronze armillary torus rings + carved travertine polyhedral core suspended from
        //    the central arch keystone, casting intricate multi-layered soft shadows onto the dais!
        scene.add_mesh(
            Mesh::new(CylinderGeometry::uniform(0.045, 3.95, 14), gilt_bronze)
                .with_xyz(0.0, 4.42, -1.1),
        );
        scene.add_mesh(
            Mesh::new(TorusGeometry::new(1.18, 0.13, 24, 56), gilt_bronze).with_transform(
                Transform::from_xyz(0.0, 2.42, -1.1)
                    .with_rotation(Quat::from_euler_yxz_local(0.42, 0.34, 0.18)),
            ),
        );
        scene.add_mesh(
            Mesh::new(TorusGeometry::new(0.86, 0.105, 22, 48), gilt_bronze).with_transform(
                Transform::from_xyz(0.0, 2.42, -1.1)
                    .with_rotation(Quat::from_euler_yxz_local(-0.68, 1.05, -0.32)),
            ),
        );
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(0.76, 0.76, 0.76),
                travertine_mat.with_uv_scale(0.8, 0.8),
            )
            .with_transform(
                Transform::from_xyz(0.0, 2.42, -1.1).with_rotation(Quat::from_euler_yxz_local(
                    0.78,
                    0.62,
                    FRAC_PI_2 * 0.5,
                )),
            ),
        );
        scene.add_mesh(
            Mesh::new(SphereGeometry::new(0.36, 28), gilt_bronze).with_xyz(0.0, 2.42, -1.1),
        );
    }

    fn cached_assets() -> &'static CachedPavilionAssets {
        PAVILION_CACHE.get_or_init(|| {
            let (travertine_albedo, travertine_normal) =
                build_stone_textures(StoneKind::RomanTravertinePavers, 17);
            let (sandstone_albedo, sandstone_normal) =
                build_stone_textures(StoneKind::WarmSandstoneAshlar, 73);
            let (column_albedo, column_normal) =
                build_stone_textures(StoneKind::FlutedTravertineColumn, 139);

            // Build a lightweight geometry-only template scene once to bake the `96 × 48 × 96`
            // GlobalSdfVolume cleanly and deterministically.
            let mut bake_template = Scene::new();
            let plain = StandardMaterial::dielectric_hex(0xd8ccb8, 0.75);
            Self::populate_architecture(&mut bake_template, plain, plain, plain, plain, plain);
            let sdf_cfg = GlobalSdfConfig::new()
                .with_bounds(Vec3::new(-11.0, -0.8, -10.5), Vec3::new(11.0, 8.2, 9.5))
                .with_resolution([96, 48, 96])
                .with_penumbra_softness(DEFAULT_SOFTNESS)
                .with_shadow_intensity(0.92)
                .with_dfao_radius(3.25)
                .with_dfao_strength(DEFAULT_DFAO_STRENGTH)
                .with_max_trace_steps(24)
                .with_dfao_steps(5)
                .with_debug_slice_height(2.25);
            let baked_sdf = GlobalSdfVolume::bake_scene(sdf_cfg, &bake_template);

            CachedPavilionAssets {
                travertine_albedo,
                travertine_normal,
                sandstone_albedo,
                sandstone_normal,
                column_albedo,
                column_normal,
                baked_sdf,
            }
        })
    }

    fn build_scene(&mut self) {
        let assets = Self::cached_assets();
        let mut scene = Scene::new().with_background(BACKGROUND_HEX);
        scene.studio_fill_intensity = 0.0;
        scene.environment_intensity = 0.52;
        scene.box_bevel = 0.08;

        let trav_alb = scene.add_texture(assets.travertine_albedo.clone());
        let trav_nrm = scene.add_texture(assets.travertine_normal.clone());
        let sand_alb = scene.add_texture(assets.sandstone_albedo.clone());
        let sand_nrm = scene.add_texture(assets.sandstone_normal.clone());
        let col_alb = scene.add_texture(assets.column_albedo.clone());
        let col_nrm = scene.add_texture(assets.column_normal.clone());

        let travertine_mat = StandardMaterial::dielectric_hex(0xf4ecdf, 0.72)
            .with_albedo_map(trav_alb)
            .with_normal_map(trav_nrm)
            .with_normal_scale(0.85);
        let sandstone_mat = StandardMaterial::dielectric_hex(0xe8cba8, 0.80)
            .with_albedo_map(sand_alb)
            .with_normal_map(sand_nrm)
            .with_normal_scale(0.95);
        let column_mat = StandardMaterial::dielectric_hex(0xf0e3ce, 0.68)
            .with_albedo_map(col_alb)
            .with_normal_map(col_nrm)
            .with_normal_scale(0.90);
        let porphyry_mat = StandardMaterial::dielectric_hex(0xa8927c, 0.64)
            .with_albedo_map(trav_alb)
            .with_normal_map(trav_nrm)
            .with_normal_scale(0.75);
        let gilt_bronze = StandardMaterial::from_hex(0xd4a34f)
            .with_metallic(0.88)
            .with_roughness(0.26);

        Self::populate_architecture(
            &mut scene,
            travertine_mat,
            sandstone_mat,
            column_mat,
            porphyry_mat,
            gilt_bronze,
        );

        // Outer acropolis terrace parapet balustrade (excluded from the inner 96x48x96 SDF bake
        // so voxel resolution stays concentrated on the pavilion) framing the golden-hour sky
        // horizon cleanly with zero untextured surfaces or floating slab edges.
        for &(wx, wz, ww, wd) in &[
            (0.0_f32, -13.6, 28.0, 0.55),
            (-13.7, 0.0, 0.55, 27.6),
            (13.7, 0.0, 0.55, 27.6),
        ] {
            scene.add_mesh(
                Mesh::new(
                    BoxGeometry::new(ww, 0.78, wd),
                    sandstone_mat.with_uv_scale((ww * 0.35).max(0.5), (wd * 0.35).max(0.5)),
                )
                .with_cast_shadow(false)
                .with_xyz(wx, 0.39, wz),
            );
            scene.add_mesh(
                Mesh::new(
                    BoxGeometry::new(ww + 0.14, 0.13, wd + 0.14),
                    travertine_mat.with_uv_scale((ww * 0.4).max(0.5), (wd * 0.4).max(0.5)),
                )
                .with_cast_shadow(false)
                .with_xyz(wx, 0.84, wz),
            );
        }
        for &(px, pz) in &[
            (-13.7_f32, -13.6),
            (-4.6, -13.6),
            (4.6, -13.6),
            (13.7, -13.6),
            (-13.7, -4.5),
            (-13.7, 4.5),
            (13.7, -4.5),
            (13.7, 4.5),
        ] {
            scene.add_mesh(
                Mesh::new(
                    BoxGeometry::new(0.86, 1.04, 0.86),
                    travertine_mat.with_uv_scale(0.6, 0.7),
                )
                .with_cast_shadow(false)
                .with_xyz(px, 0.52, pz),
            );
        }

        scene.ambient_light = AmbientLight::new(0xfff3e2, 0.05);
        scene.hemisphere_light = Some(HemisphereLight::new(0x8ec0ff, 0x6e543c, 0.20));
        let mut atmo = AtmosphereConfig::golden_hour();
        atmo.turbidity = 3.4;
        atmo.rayleigh = 1.18;
        atmo.mie_coefficient = 0.008;
        atmo.mie_directional_g = 0.82;
        atmo.ground_albedo = [0.18, 0.15, 0.12];
        atmo.sun_intensity = 20.0;
        atmo.exposure = 0.95;
        scene.atmosphere = Some(atmo);
        scene.global_sdf = Some(assets.baked_sdf.clone());

        self.scene = scene;
        self.sync_lighting_and_sdf();
    }

    fn sync_lighting_and_sdf(&mut self) {
        let sun_dir = sun_direction_from_angles(self.sun_elevation_deg, self.sun_azimuth_deg);
        // Warm golden-hour solar tint shifting richer amber as sun elevation lowers.
        let low_factor = (1.0 - (self.sun_elevation_deg - 14.0) / 58.0).clamp(0.0, 1.0);
        let sun_intensity = 3.65 - 0.35 * low_factor;
        self.scene.directional_light = DirectionalLight::new(sun_dir, sun_intensity)
            .with_color_hex(0xffdfb5)
            .with_cast_shadow(false);

        if let Some(sdf) = &mut self.scene.global_sdf {
            sdf.config.penumbra_softness = self.penumbra_softness;
            sdf.config.dfao_strength = self.dfao_strength;
            sdf.config.debug_slice = self.debug_slice;
        }
    }
}

trait QuatEulerExt {
    fn from_euler_yxz_local(y: f32, x: f32, z: f32) -> Quat;
}

impl QuatEulerExt for Quat {
    #[inline]
    fn from_euler_yxz_local(y: f32, x: f32, z: f32) -> Quat {
        Quat::from_rotation_y(y) * Quat::from_rotation_x(x) * Quat::from_rotation_z(z)
    }
}

impl FeatureScene for SdfShadowsPavilion {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !self.animate_sun || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let clamped = dt.min(0.1);
        self.scene.time += clamped;
        let phase = self.scene.time * 0.42;
        self.sun_azimuth_deg = (self.base_azimuth_deg + 36.0 * phase.sin())
            .clamp(SUN_AZIM_DEG_RANGE.0, SUN_AZIM_DEG_RANGE.1);
        self.sync_lighting_and_sdf();
    }

    fn is_animating(&self) -> bool {
        self.animate_sun
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn anti_aliasing(&self) -> Option<AntiAliasing> {
        Some(AntiAliasing::Fxaa)
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::slider(
                "penumbra-softness",
                "Light Softness (Penumbra)",
                self.penumbra_softness,
                SOFTNESS_RANGE.0,
                SOFTNESS_RANGE.1,
            ),
            Control::slider(
                "dfao-strength",
                "DFAO Strength",
                self.dfao_strength,
                DFAO_RANGE.0,
                DFAO_RANGE.1,
            ),
            Control::slider(
                "sun-elevation",
                "Sun Elevation",
                self.sun_elevation_deg,
                SUN_ELEV_DEG_RANGE.0,
                SUN_ELEV_DEG_RANGE.1,
            ),
            Control::slider(
                "sun-azimuth",
                "Sun Azimuth",
                self.sun_azimuth_deg,
                SUN_AZIM_DEG_RANGE.0,
                SUN_AZIM_DEG_RANGE.1,
            ),
            Control::toggle("animate-sun", "Animate Sun", self.animate_sun)
                .with_hint("Sweeps the directional sun across the colonnade in real time"),
            Control::toggle("sdf-debug-slice", "SDF Debug Slice", self.debug_slice)
                .with_hint("Projects live 3D signed-distance iso-contours across the courtyard"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("penumbra-softness", ControlInput::Slider(v)) if v.is_finite() => {
                self.penumbra_softness = v.clamp(SOFTNESS_RANGE.0, SOFTNESS_RANGE.1);
                self.sync_lighting_and_sdf();
            }
            ("dfao-strength", ControlInput::Slider(v)) if v.is_finite() => {
                self.dfao_strength = v.clamp(DFAO_RANGE.0, DFAO_RANGE.1);
                self.sync_lighting_and_sdf();
            }
            ("sun-elevation", ControlInput::Slider(v)) if v.is_finite() => {
                self.sun_elevation_deg = v.clamp(SUN_ELEV_DEG_RANGE.0, SUN_ELEV_DEG_RANGE.1);
                self.sync_lighting_and_sdf();
            }
            ("sun-azimuth", ControlInput::Slider(v)) if v.is_finite() => {
                let clamped = v.clamp(SUN_AZIM_DEG_RANGE.0, SUN_AZIM_DEG_RANGE.1);
                self.sun_azimuth_deg = clamped;
                self.base_azimuth_deg = clamped;
                self.sync_lighting_and_sdf();
            }
            ("animate-sun", ControlInput::Toggle(on)) => {
                self.animate_sun = on;
            }
            ("sdf-debug-slice", ControlInput::Toggle(on)) => {
                self.debug_slice = on;
                self.sync_lighting_and_sdf();
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new("SDF Volume", "96x48x96 R16F (864 KB)"),
            Readout::new("DFSS + DFAO", "24-step IQ + 5-cone"),
            Readout::new(
                "Penumbra θ",
                format!("{:.1}°", self.penumbra_softness.to_degrees()),
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sdf_shadows_pavilion_builds_and_updates_controls_deterministically() {
        let mut demo = SdfShadowsPavilion::new();
        assert!(!demo.is_animating());
        assert!(!demo.scene().meshes().is_empty());
        let initial_cid = demo
            .scene()
            .global_sdf
            .as_ref()
            .expect("global_sdf attached")
            .content_id();

        demo.apply("penumbra-softness", ControlInput::Slider(0.25));
        demo.apply("dfao-strength", ControlInput::Slider(1.2));
        demo.apply("sdf-debug-slice", ControlInput::Toggle(true));
        let sdf = demo.scene().global_sdf.as_ref().expect("global_sdf");
        assert_eq!(sdf.content_id(), initial_cid);
        assert!((sdf.config.penumbra_softness - 0.25).abs() < 1.0e-6);
        assert!((sdf.config.dfao_strength - 1.2).abs() < 1.0e-6);
        assert!(sdf.config.debug_slice);

        demo.apply("animate-sun", ControlInput::Toggle(true));
        assert!(demo.is_animating());
        let dir0 = demo.scene().directional_light.direction;
        demo.step(0.5);
        assert_ne!(demo.scene().directional_light.direction, dir0);
    }
}
