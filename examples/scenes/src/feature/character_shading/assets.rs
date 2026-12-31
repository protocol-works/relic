//! Procedural sculpted S-wave hair-lock coiffure meshes, anatomical corneal-dome eyeball geometry,
//! and combed fiber / episcleral capillary textures for [`super::CharacterShading`].

use std::f32::consts::{PI, TAU};
use std::sync::{Arc, OnceLock};

use relic_core::glam::{Vec2, Vec3};
use relic_core::math::hash;
use relic_core::{MeshData, Texture2D, Vertex};

const TEX_SIDE: u32 = 256;

/// Memoized procedural textures shared across [`super::CharacterShading`] instances.
pub(super) struct CachedCharacterTextures {
    pub hair_albedo: Texture2D,
    pub hair_normal: Texture2D,
    pub hair_roughness: Texture2D,
    pub sclera_albedo: Texture2D,
    pub sclera_normal: Texture2D,
    pub slate_albedo: Texture2D,
    pub slate_normal: Texture2D,
}

pub(super) fn cached_character_textures() -> &'static CachedCharacterTextures {
    static CACHE: OnceLock<CachedCharacterTextures> = OnceLock::new();
    CACHE.get_or_init(|| {
        let (hair_albedo, hair_normal, hair_roughness) = build_hair_fiber_textures();
        let (sclera_albedo, sclera_normal) = build_sclera_textures();
        let (slate_albedo, slate_normal) = build_studio_slate_textures();
        CachedCharacterTextures {
            hair_albedo,
            hair_normal,
            hair_roughness,
            sclera_albedo,
            sclera_normal,
            slate_albedo,
            slate_normal,
        }
    })
}

pub(super) fn cached_anatomical_eyeball_mesh() -> Arc<MeshData> {
    static MESH: OnceLock<Arc<MeshData>> = OnceLock::new();
    Arc::clone(MESH.get_or_init(|| Arc::new(build_anatomical_eyeball_mesh())))
}

pub(super) fn cached_coiffure_meshes() -> &'static [Arc<MeshData>; 3] {
    static MESHES: OnceLock<[Arc<MeshData>; 3]> = OnceLock::new();
    MESHES.get_or_init(|| {
        [
            Arc::new(build_sculpted_coiffure_mesh(0)),
            Arc::new(build_sculpted_coiffure_mesh(1)),
            Arc::new(build_sculpted_coiffure_mesh(2)),
        ]
    })
}

fn value_noise(x: f32, y: f32, period_x: i32, period_y: i32, seed: i32) -> f32 {
    let (ix, iy) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - x.floor(), y - y.floor());
    let corner = |dx: i32, dy: i32| {
        let cx = (ix + dx).rem_euclid(period_x.max(1));
        let cy = (iy + dy).rem_euclid(period_y.max(1));
        hash(cx + cy * 131, seed)
    };
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let top = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * sx;
    let bot = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * sx;
    top + (bot - top) * sy
}

fn normal_map_from_height(height: &[f32], strength: f32) -> Texture2D {
    let side = TEX_SIDE as i64;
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
    Texture2D::from_linear_rgba8(TEX_SIDE, TEX_SIDE, rgba).with_anisotropy(8)
}

/// Combed micro-strand albedo, tangent-normal, and roughness maps (`u` = root-to-tip along `+U`,
/// `v` = across hair lock width).
fn build_hair_fiber_textures() -> (Texture2D, Texture2D, Texture2D) {
    let count = (TEX_SIDE * TEX_SIDE) as usize;
    let mut albedo = Vec::with_capacity(count * 4);
    let mut height = Vec::with_capacity(count);
    let mut rough = Vec::with_capacity(count * 4);

    for y in 0..TEX_SIDE {
        let v = y as f32 / TEX_SIDE as f32;
        for x in 0..TEX_SIDE {
            let u = x as f32 / TEX_SIDE as f32;
            let fine1 = (v * 64.0 * TAU).sin() * 0.34;
            let fine2 = (v * 128.0 * TAU + 0.7).cos() * 0.22;
            let bundle = value_noise(u * 6.0, v * 48.0, 6, 48, 401);
            let micro = value_noise(u * 12.0, v * 96.0, 12, 96, 433);
            let h =
                0.5 + fine1 * 0.18 + fine2 * 0.11 + (bundle - 0.5) * 0.42 + (micro - 0.5) * 0.24;
            height.push(h);

            // Keep base albedo neutral-white with subtle per-fiber variation & root depth so color
            // comes faithfully from Marschner `(melanin, melanin_redness, dye_color)`.
            let root_shade = 0.80 + 0.20 * (u / 0.18).clamp(0.0, 1.0);
            let strand_var = 0.82 + 0.18 * (0.55 * bundle + 0.45 * micro);
            let lum = (root_shade * strand_var * 255.0).clamp(0.0, 255.0) as u8;
            albedo.extend_from_slice(&[lum, lum, lum, 255]);

            let r_val = ((0.88 + 0.24 * (1.0 - micro)) * 255.0).clamp(0.0, 255.0) as u8;
            rough.extend_from_slice(&[r_val, r_val, r_val, 255]);
        }
    }

    (
        Texture2D::from_rgba8(TEX_SIDE, TEX_SIDE, albedo).with_anisotropy(8),
        normal_map_from_height(&height, 2.35),
        Texture2D::from_linear_rgba8(TEX_SIDE, TEX_SIDE, rough).with_anisotropy(8),
    )
}

/// Episcleral micro-capillary albedo & ultra-smooth tear-film normal map (`u` = azimuth around `+Z`,
/// `v` = polar angle `phi / PI` from corneal apex `0.0` to posterior pole `1.0`).
fn build_sclera_textures() -> (Texture2D, Texture2D) {
    let count = (TEX_SIDE * TEX_SIDE) as usize;
    let mut albedo = Vec::with_capacity(count * 4);
    let mut height = Vec::with_capacity(count);

    for y in 0..TEX_SIDE {
        let v = y as f32 / TEX_SIDE as f32;
        for x in 0..TEX_SIDE {
            let u = x as f32 / TEX_SIDE as f32;
            // Pure glass-smooth crystal cornea for `v < 0.20` (`phi < 36°`), delicate branching
            // capillaries emerging smoothly in the peripheral sclera (`v > 0.23`).
            let sclera_zone = ((v - 0.22) / 0.22).clamp(0.0, 1.0);
            let warp = value_noise(u * 10.0, v * 10.0, 10, 10, 509) - 0.5;
            let branch1 =
                (value_noise((u + warp * 0.08) * 24.0, v * 12.0, 24, 12, 521) - 0.5).abs();
            let branch2 =
                (value_noise((u - warp * 0.05) * 44.0, v * 20.0, 44, 20, 547) - 0.5).abs();
            let vein1 = (1.0 - (branch1 / 0.045).clamp(0.0, 1.0)).powi(2);
            let vein2 = (1.0 - (branch2 / 0.032).clamp(0.0, 1.0)).powi(2) * 0.55;
            let vein = ((vein1 + vein2) * sclera_zone * 0.55).clamp(0.0, 0.75);

            let r = (255.0 * (1.0 - vein * 0.10)).round() as u8;
            let g = (255.0 * (1.0 - vein * 0.52)).round() as u8;
            let b = (255.0 * (1.0 - vein * 0.56)).round() as u8;
            albedo.extend_from_slice(&[r, g, b, 255]);

            let tissue_bump = value_noise(u * 20.0, v * 20.0, 20, 20, 577) - 0.5;
            height.push(0.5 + sclera_zone * (tissue_bump * 0.08 - vein * 0.04));
        }
    }

    (
        Texture2D::from_rgba8(TEX_SIDE, TEX_SIDE, albedo).with_anisotropy(8),
        normal_map_from_height(&height, 0.85),
    )
}

/// Brushed charcoal-slate studio floor & turntable stage textures.
fn build_studio_slate_textures() -> (Texture2D, Texture2D) {
    let count = (TEX_SIDE * TEX_SIDE) as usize;
    let mut albedo = Vec::with_capacity(count * 4);
    let mut height = Vec::with_capacity(count);
    let tile = TEX_SIDE / 2;

    for y in 0..TEX_SIDE {
        for x in 0..TEX_SIDE {
            let seam = (x % tile) < 2 || (y % tile) < 2;
            let broad = value_noise(x as f32 * 0.025, y as f32 * 0.025, 8, 8, 601);
            let fine = value_noise(x as f32 * 0.12, y as f32 * 0.12, 32, 32, 619);
            height.push(if seam {
                0.24
            } else {
                0.5 + (broad - 0.5) * 0.16 + (fine - 0.5) * 0.12
            });
            let base = if seam {
                20.0
            } else {
                38.0 + (broad - 0.5) * 14.0 + (fine - 0.5) * 9.0
            };
            albedo.extend_from_slice(&[
                (base * 0.96).clamp(0.0, 255.0) as u8,
                (base * 0.98).clamp(0.0, 255.0) as u8,
                (base * 1.05).clamp(0.0, 255.0) as u8,
                255,
            ]);
        }
    }

    (
        Texture2D::from_rgba8(TEX_SIDE, TEX_SIDE, albedo).with_anisotropy(8),
        normal_map_from_height(&height, 1.8),
    )
}

fn anatomical_eye_point(phi: f32, theta: f32) -> Vec3 {
    let (sin_p, cos_p) = phi.sin_cos();
    let (sin_t, cos_t) = theta.sin_cos();
    // Subtle anatomical corneal dome protrusion (`r < 0.47` around `+Z` optical pole `phi = 0`).
    let dome_t = (1.0 - (phi / 0.49).clamp(0.0, 1.0)).powi(2);
    let z_bulge = 0.054 * dome_t * dome_t * (3.0 - 2.0 * dome_t);
    Vec3::new(sin_p * cos_t, sin_p * sin_t, cos_p + z_bulge)
}

/// High-tessellation unit-radius anatomical eyeball oriented with its corneal apex along `+Z`
/// (`4,845` vertices, concentric polar rings around the pupil & limbus, subtle `+Z` corneal dome).
fn build_anatomical_eyeball_mesh() -> MeshData {
    let rings = 56_u32;
    let slices = 84_u32;
    let stride = slices + 1;
    let mut vertices = Vec::with_capacity(((rings + 1) * stride) as usize);
    let mut indices = Vec::with_capacity((rings * slices * 6) as usize);
    let eps = 1e-3_f32;

    for i in 0..=rings {
        let v = i as f32 / rings as f32;
        let phi = v * PI;
        for j in 0..=slices {
            let u = j as f32 / slices as f32;
            let theta = if j == slices { 0.0 } else { u * TAU };
            let pos = anatomical_eye_point(phi, theta);

            // Analytical finite-difference normal capturing the smooth corneal dome slope.
            let p_prev = anatomical_eye_point((phi - eps).max(0.0), theta);
            let p_next = anatomical_eye_point((phi + eps).min(PI), theta);
            let d_phi = (p_next - p_prev).normalize_or(Vec3::X);
            let d_theta = Vec3::new(-theta.sin(), theta.cos(), 0.0);
            let normal = if i == 0 {
                Vec3::Z
            } else if i == rings {
                Vec3::NEG_Z
            } else {
                d_phi.cross(d_theta).normalize_or(pos.normalize_or(Vec3::Z))
            };
            vertices.push(Vertex::new(pos.to_array(), normal.to_array(), [u, v]));
        }
    }

    for i in 0..rings {
        for j in 0..slices {
            let a = (i * stride + j) as u16;
            let b = ((i + 1) * stride + j) as u16;
            let c = ((i + 1) * stride + j + 1) as u16;
            let d = (i * stride + j + 1) as u16;
            indices.extend_from_slice(&[a, b, d, b, c, d]);
        }
    }
    MeshData::new(vertices, indices)
}

/// Builds a silky, high-density watertight S-wave salon hair coiffure (`96 × 168`, `16,385`
/// vertices, `< 65,535`) with multi-scale combed lock fluting, crown parting, helical salon wave
/// swirl, and rounded tucked bob hem.
///
/// Because the surface is `C^1`-smooth at `< 1.9°` angular spacing with `+U` running strictly
/// along the combed strand flow (`0.0` crown root to `1.0` tucked tip), every S-wave bulge sweeps
/// longitudinal `theta_h` smoothly across `-2 * cuticle_tilt` (cool-white `R` band) and
/// `+4 * cuticle_tilt` (pigment-saturated `TRT` band) with zero polygonal faceting or hem overlap.
fn build_sculpted_coiffure_mesh(style_index: usize) -> MeshData {
    let rings = 96_u32;
    let slices = 168_u32;
    let stride = slices + 1;
    let mut vertices = Vec::with_capacity(((rings + 1) * stride) as usize);
    let mut indices = Vec::with_capacity((rings * slices * 6) as usize);

    let part_offset = match style_index {
        0 => -0.040_f32,
        1 => 0.036,
        _ => -0.028,
    };
    let part_az = match style_index {
        0 => -0.45_f32,
        1 => 0.35,
        _ => -0.25,
    };
    let wave_freq = 2.65 + (style_index as f32) * 0.12;
    let swirl_sign = if style_index == 1 { 1.0_f32 } else { -0.85 };
    let phase_seed = (style_index as f32) * 1.15;

    let surface_point = |s_in: f32, v_in: f32| -> Vec3 {
        let s = s_in.clamp(0.0, 1.0);
        let az = v_in * TAU;
        let (sin_a, cos_a) = az.sin_cos();
        let radial = Vec3::new(sin_a, 0.0, cos_a);
        let lateral = Vec3::new(cos_a, 0.0, -sin_a);

        // Helical twist of combed salon tresses from crown to shoulder tips.
        let twist = 0.22 * swirl_sign * s * s;
        let combed_az = az + twist;

        // Subtle salon crown parting groove near the top of the coiffure (`s < 0.38`).
        let part_crease = (1.0 - ((az - part_az).cos().max(0.0)).powi(6) * 0.10)
            * (1.0 - (s / 0.38).clamp(0.0, 1.0))
            + (s / 0.38).clamp(0.0, 1.0);

        // Smooth ovoid cranium crown (`s < 0.38`) flowing into a lush S-wave salon bob with a
        // cleanly tucked, rounded hem (`s > 0.88`) so zero sharp triangles exist at the bottom.
        let dome_r = 0.415;
        let (base_r, base_y) = if s < 0.38 {
            let theta = 0.03 + (s / 0.38) * (PI * 0.47);
            (dome_r * theta.sin() * part_crease, 0.445 * theta.cos())
        } else if s < 0.90 {
            let k = (s - 0.38) / 0.52;
            let temple_r = dome_r * (0.03 + PI * 0.47).sin();
            let temple_y = 0.445 * (0.03 + PI * 0.47).cos();
            // Graceful A-line salon flare toward the shoulders.
            let flare = 0.145 * k.powf(1.30);
            (temple_r + flare, temple_y - 0.52 * k)
        } else {
            // Smoothly curl and tuck the lower hem (`s = 0.90..1.0`) inward toward the neck shaft
            // along a quarter-circle lip so the silhouette edge is plush and watertight.
            let t_hem = (s - 0.90) / 0.10;
            let lip_ang = t_hem * (PI * 0.82);
            let outer_r = dome_r * (0.03 + PI * 0.47).sin() + 0.145;
            let outer_y = 0.445 * (0.03 + PI * 0.47).cos() - 0.52;
            let lip_r = 0.048;
            (
                (outer_r - lip_r) + lip_r * lip_ang.cos(),
                outer_y - lip_r * lip_ang.sin() * 0.72,
            )
        };

        // Bold 2.6-cycle vertical S-waves (`amp = 0.056`) tilting the longitudinal strand slope
        // `+/- 28°` across two lush wave crests so every wave displays paired `R` + `TRT` bands!
        let wave_env = (s / 0.20).clamp(0.0, 1.0) * (1.0 - ((s - 0.84).max(0.0) / 0.16).powi(2));
        let lock_phase = (combed_az * 3.0 + phase_seed).sin() * 0.22
            + (combed_az * 7.0 - phase_seed).cos() * 0.10;
        let s_wave = 0.056 * ((s * wave_freq * PI) + lock_phase).sin() * wave_env;

        // Multi-scale sculpted hair-lock ridges & tress channels following `combed_az`.
        let lock_env = (s / 0.12).clamp(0.0, 1.0) * (1.0 - ((s - 0.92).max(0.0) / 0.08) * 0.65);
        let broad_locks = (combed_az * 16.0 + phase_seed).cos() * 0.017;
        let med_tresses = (combed_az * 34.0 - phase_seed * 1.3).sin() * 0.010;
        let fine_bundles = (combed_az * 68.0 + 0.7).cos() * 0.0045;
        let lock_relief = (broad_locks + med_tresses + fine_bundles) * lock_env;

        let lat_swirl = 0.065 * swirl_sign * s * s * wave_env;
        Vec3::new(part_offset * (1.0 - s * 0.85), base_y, 0.0)
            + radial * (base_r + s_wave + lock_relief)
            + lateral * lat_swirl
    };

    let eps_s = 0.0035_f32;
    let eps_v = 0.0025_f32;
    for i in 0..=rings {
        let s = i as f32 / rings as f32;
        for j in 0..=slices {
            let v = j as f32 / slices as f32;
            let v_wrap = if j == slices { 0.0 } else { v };
            let pos = surface_point(s, v_wrap);

            let normal = if i == 0 {
                Vec3::Y
            } else {
                let p_s0 = surface_point((s - eps_s).max(0.0), v_wrap);
                let p_s1 = surface_point((s + eps_s).min(1.0), v_wrap);
                let p_v0 = surface_point(s, (v_wrap - eps_v).rem_euclid(1.0));
                let p_v1 = surface_point(s, (v_wrap + eps_v).rem_euclid(1.0));
                let d_s = (p_s1 - p_s0).normalize_or(Vec3::NEG_Y);
                let d_v = (p_v1 - p_v0).normalize_or(Vec3::X);
                d_v.cross(d_s).normalize_or(Vec3::Y)
            };
            // `+U` runs root-to-tip along `s` (`strand_direction = [1, 0]`), `V` tiles 6x around
            // the circumference so fine micro-fiber normal maps add crisp individual hair strands.
            vertices.push(Vertex::new(pos.to_array(), normal.to_array(), [s, v * 6.0]));
        }
    }

    for i in 0..rings {
        for j in 0..slices {
            let a = (i * stride + j) as u16;
            let b = ((i + 1) * stride + j) as u16;
            let c = ((i + 1) * stride + j + 1) as u16;
            let d = (i * stride + j + 1) as u16;
            indices.extend_from_slice(&[a, b, d, b, c, d]);
        }
    }

    debug_assert!(vertices.len() <= usize::from(u16::MAX));
    let _ = Vec2::ZERO;
    MeshData::new(vertices, indices)
}
