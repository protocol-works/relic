//! Procedural golden-hour alpine valley & terraced hillside height/normal field, crisp 3D
//! terrain-conforming flagstone trail ribbon, winding [`ExclusionZone`]s, and memoized multi-layer
//! valley PBR textures for `biome-scatter`.

use std::sync::{Arc, OnceLock};

use relic_core::glam::{Vec2, Vec3};
use relic_core::math::{clamp01, hash, smoothstep};
use relic_core::{
    CatmullRomCurve2, Curve, ExclusionZone, Geometry, MeshData, Texture2D, Vertex, scatter_fbm_2d,
};

/// Horizontal world-space span (`[-130, +130]` m) of the sculpted alpine valley mesh.
pub(super) const VALLEY_SPAN: f32 = 260.0;
/// Scatter evaluation bounds (`[-114, +114]` m) inside the valley floor and flanking slopes.
pub(super) const SCATTER_EXTENT: f32 = 228.0;
/// Vertex resolution per axis of the terraced valley mesh (`188 × 188` = `35,344` `< 65,535`).
const GRID_VERTS: usize = 188;
/// Resolution per axis of the memoized valley albedo, normal/height, and roughness textures.
const TERRAIN_TEX_SIZE: u32 = 512;
/// Hard exclusion half-width of the winding stone trail for trees.
pub(super) const TRAIL_HALF_WIDTH: f32 = 3.2;
/// Foreground waymarker cairn & lantern clearing center `(x, z)`.
pub(super) const WAYMARKER_XZ: Vec2 = Vec2::new(2.2, 24.5);

/// Centerline waypoints of the winding alpine flagstone path through the valley meadow.
pub(super) fn trail_waypoints() -> Vec<Vec2> {
    vec![
        Vec2::new(3.4, 74.0),
        Vec2::new(4.2, 53.0),
        Vec2::new(2.0, 36.0),
        Vec2::new(-4.4, 18.0),
        Vec2::new(-7.4, -2.0),
        Vec2::new(-0.5, -22.0),
        Vec2::new(6.8, -42.0),
        Vec2::new(2.2, -58.0),
        Vec2::new(-3.5, -72.0),
    ]
}

/// Tree-layer winding stone path [`ExclusionZone`] (`half_width = 3.2 m` + `1.6 m` verge falloff).
pub(super) fn trail_tree_exclusion() -> ExclusionZone {
    ExclusionZone::path(trail_waypoints(), TRAIL_HALF_WIDTH).with_falloff(1.6)
}

/// Rock & shrub winding stone path [`ExclusionZone`] (`half_width = 2.6 m` + `0.8 m` verge).
pub(super) fn trail_understory_exclusion() -> ExclusionZone {
    ExclusionZone::path(trail_waypoints(), 2.6).with_falloff(0.8)
}

/// Wildflower winding stone path [`ExclusionZone`] (`half_width = 2.05 m` so flowers hug the stone edge).
pub(super) fn trail_flower_exclusion() -> ExclusionZone {
    ExclusionZone::path(trail_waypoints(), 2.05).with_falloff(0.35)
}

/// Uncarved natural alpine valley, terraced benches, and twin Dolomite peaks framing a central pass.
fn raw_valley_height(x: f32, z: f32) -> f32 {
    let spine_x = 5.0 * (z * 0.032 + 0.35).sin() - 3.2 * (z * 0.060).cos();
    let dx = (x - spine_x).abs();

    // Gentle valley floor rise toward the distant mountain pass (-Z).
    let longitudinal = smoothstep(75.0, -125.0, z) * 10.5;

    // Flanking terraced hillsides rising into alpine walls on left (-X) and right (+X).
    let flank_t = clamp01((dx - 10.0) / 88.0);
    let flank_curve = flank_t * flank_t * (2.25 - 1.25 * flank_t);
    let raw_flank = flank_curve * 33.0;

    // Glacial bench terracing on mid-slopes so trees form picturesque layered groves.
    let terrace_band = smoothstep(3.5, 21.0, raw_flank) * (1.0 - smoothstep(21.0, 32.0, raw_flank));
    let step_phase = raw_flank * 0.56;
    let stepped = step_phase.floor() + smoothstep(0.18, 0.82, step_phase - step_phase.floor());
    let terraced_flank = raw_flank + ((stepped / 0.56) - raw_flank) * (0.46 * terrace_band);

    // Twin towering snow-capped alpine peaks flanking a sunlit central mountain saddle (`x ~ -2`)
    // so golden-hour Rayleigh+Mie sky glows dramatically above the valley pass!
    let headwall_t = smoothstep(-44.0, -128.0, z);
    let left_peak = (-((x + 62.0).powi(2)) / 1750.0 - ((z + 106.0).powi(2)) / 1450.0).exp() * 34.0;
    let right_peak = (-((x - 58.0).powi(2)) / 1650.0 - ((z + 102.0).powi(2)) / 1400.0).exp() * 30.0;
    let pass_saddle = headwall_t * headwall_t * 7.5;

    let warp_x = (scatter_fbm_2d(x * 0.014, z * 0.014, 3, 19) - 0.5) * 16.0;
    let warp_z = (scatter_fbm_2d(x * 0.014 + 4.1, z * 0.014 - 2.7, 3, 47) - 0.5) * 16.0;
    let macro_fbm = scatter_fbm_2d((x + warp_x) * 0.019, (z + warp_z) * 0.019, 4, 103);
    let ridge_a = 1.0
        - (scatter_fbm_2d((x + warp_x) * 0.028, (z + warp_z) * 0.028, 4, 211) * 2.0 - 1.0).abs();
    let ridge_b = 1.0 - (scatter_fbm_2d(x * 0.055, z * 0.055, 3, 307) * 2.0 - 1.0).abs();
    let micro = scatter_fbm_2d(x * 0.11, z * 0.11, 2, 409) - 0.5;

    let mountain_weight = clamp01(flank_t * 1.1 + headwall_t * 0.9);
    let relief = (macro_fbm - 0.35) * (3.0 + 10.5 * mountain_weight)
        + ridge_a * ridge_a * (1.1 + 13.5 * mountain_weight)
        + ridge_b * (0.4 + 3.2 * mountain_weight)
        + micro * 0.38;

    (1.2 + longitudinal + terraced_flank + pass_saddle + left_peak + right_peak + relief).max(0.2)
}

fn trail_projection(xz: Vec2, waypoints: &[Vec2]) -> (Vec2, f32) {
    let mut best_pt = xz;
    let mut min_d2 = f32::INFINITY;
    for seg in waypoints.windows(2) {
        let ab = seg[1] - seg[0];
        let len_sq = ab.length_squared();
        let t = if len_sq > 1e-8 {
            ((xz - seg[0]).dot(ab) / len_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let proj = seg[0] + ab * t;
        let d2 = xz.distance_squared(proj);
        if d2 < min_d2 {
            min_d2 = d2;
            best_pt = proj;
        }
    }
    (best_pt, min_d2.sqrt())
}

fn cached_waypoints() -> &'static [Vec2] {
    static PTS: OnceLock<Vec<Vec2>> = OnceLock::new();
    PTS.get_or_init(trail_waypoints).as_slice()
}

/// Exact world-space alpine valley elevation `y` at `(x, z)`, including smooth cross-slope
/// benching along the winding stone path.
pub(super) fn sample_valley_height(x: f32, z: f32) -> f32 {
    let raw = raw_valley_height(x, z);
    let (center_pt, dist) = trail_projection(Vec2::new(x, z), cached_waypoints());
    if dist >= 6.2 {
        return raw;
    }
    let center_h = raw_valley_height(center_pt.x, center_pt.y);
    let level_blend = 1.0 - smoothstep(1.5, 6.0, dist);
    raw + (center_h - raw) * (0.88 * level_blend)
}

/// Analytic central-difference valley normal at `(x, z)`.
pub(super) fn sample_valley_normal(x: f32, z: f32) -> Vec3 {
    let eps = 0.35_f32;
    let hl = sample_valley_height(x - eps, z);
    let hr = sample_valley_height(x + eps, z);
    let hd = sample_valley_height(x, z - eps);
    let hu = sample_valley_height(x, z + eps);
    Vec3::new(hl - hr, 2.0 * eps, hd - hu)
        .try_normalize()
        .unwrap_or(Vec3::Y)
}

pub(super) struct MemoizedValleyAssets {
    pub(super) valley_mesh: Geometry,
    pub(super) backdrop_mesh: Geometry,
    pub(super) trail_mesh: Geometry,
    pub(super) albedo: Texture2D,
    pub(super) normal: Texture2D,
    pub(super) roughness: Texture2D,
    pub(super) detail: Texture2D,
    pub(super) paver_albedo: Texture2D,
    pub(super) paver_normal: Texture2D,
    pub(super) paver_roughness: Texture2D,
}

pub(super) fn valley_assets() -> &'static MemoizedValleyAssets {
    static ASSETS: OnceLock<MemoizedValleyAssets> = OnceLock::new();
    ASSETS.get_or_init(build_valley_assets)
}

fn build_valley_assets() -> MemoizedValleyAssets {
    let half = 0.5 * VALLEY_SPAN;
    let inv = 1.0 / (GRID_VERTS - 1) as f32;
    let mut vertices = Vec::with_capacity(GRID_VERTS * GRID_VERTS);
    for iz in 0..GRID_VERTS {
        let v = iz as f32 * inv;
        let z = -half + v * VALLEY_SPAN;
        for ix in 0..GRID_VERTS {
            let u = ix as f32 * inv;
            let x = -half + u * VALLEY_SPAN;
            let y = sample_valley_height(x, z);
            let n = sample_valley_normal(x, z);
            vertices.push(Vertex::new([x, y, z], n.to_array(), [u, v]));
        }
    }

    let quads = GRID_VERTS - 1;
    let mut indices = Vec::with_capacity(quads * quads * 6);
    for iz in 0..quads {
        for ix in 0..quads {
            let i00 = (iz * GRID_VERTS + ix) as u16;
            let i10 = i00 + 1;
            let i01 = ((iz + 1) * GRID_VERTS + ix) as u16;
            let i11 = i01 + 1;
            indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
        }
    }
    let valley_data = MeshData::new(vertices, indices);
    let _ = valley_data.local_aabb();

    let backdrop_mesh = build_backdrop_skirt();
    let trail_mesh = build_flagstone_trail_ribbon();
    let (albedo, normal, roughness) = bake_valley_splat_maps();
    let detail = bake_turf_mineral_detail();
    let (paver_albedo, paver_normal, paver_roughness) = bake_flagstone_trail_maps();

    MemoizedValleyAssets {
        valley_mesh: Geometry::Custom(Arc::new(valley_data)),
        backdrop_mesh,
        trail_mesh,
        albedo,
        normal,
        roughness,
        detail,
        paver_albedo,
        paver_normal,
        paver_roughness,
    }
}

/// Builds a smooth Catmull-Rom 3D flagstone trail ribbon conforming to the valley floor with
/// crowned stone center (`+0.055 m`) and tucked gravel shoulders (`-0.08 m`) so zero z-fighting
/// or floating edges occur while giving `~75 texels/m` close-up stone clarity.
fn build_flagstone_trail_ribbon() -> Geometry {
    let curve = CatmullRomCurve2::new(trail_waypoints());
    let steps = 240_usize;
    let cols = [-1.78_f32, -1.32, -0.65, 0.0, 0.65, 1.32, 1.78];
    let lifts = [-0.09_f32, 0.025, 0.055, 0.065, 0.055, 0.025, -0.09];
    let u_coords = [0.0_f32, 0.12, 0.31, 0.50, 0.69, 0.88, 1.0];

    let mut verts = Vec::with_capacity((steps + 1) * cols.len());
    let mut arc_v = 0.0_f32;
    let mut prev_pt = curve.point_at(0.0);

    for si in 0..=steps {
        let t = si as f32 / steps as f32;
        let pt = curve.point_at(t);
        if si > 0 {
            arc_v += pt.distance(prev_pt) / 3.4;
        }
        prev_pt = pt;
        let tang = curve.tangent_at(t).try_normalize().unwrap_or(Vec2::NEG_Y);
        let right = Vec2::new(-tang.y, tang.x);

        for ci in 0..cols.len() {
            let p2 = pt + right * cols[ci];
            let y = sample_valley_height(p2.x, p2.y) + lifts[ci];
            let base_n = sample_valley_normal(p2.x, p2.y);
            let camber = -cols[ci] * 0.08;
            let n = (base_n + Vec3::new(right.x * camber, 0.0, right.y * camber)).normalize();
            verts.push(Vertex::new(
                [p2.x, y, p2.y],
                n.to_array(),
                [u_coords[ci], arc_v],
            ));
        }
    }

    let stride = cols.len() as u16;
    let mut indices = Vec::with_capacity(steps * (cols.len() - 1) * 6);
    for si in 0..(steps as u16) {
        for ci in 0..((cols.len() - 1) as u16) {
            let i00 = si * stride + ci;
            let i10 = i00 + 1;
            let i01 = i00 + stride;
            let i11 = i01 + 1;
            indices.extend_from_slice(&[i00, i10, i01, i10, i11, i01]);
        }
    }
    let mesh = MeshData::new(verts, indices);
    let _ = mesh.local_aabb();
    Geometry::Custom(Arc::new(mesh))
}

/// Crisp tiling `256 × 256` alpine flagstone pavers with mossy mortar channels and crushed gravel
/// shoulders (`u` near `0` and `1` blends organically into the valley verge).
fn bake_flagstone_trail_maps() -> (Texture2D, Texture2D, Texture2D) {
    let side = 256_u32;
    let n = side as usize;
    let cells_x = 5_i32;
    let cells_y = 6_i32;
    let mut albedo = Vec::with_capacity(n * n * 4);
    let mut rough = Vec::with_capacity(n * n * 4);
    let mut h_buf = vec![0.5_f32; n * n];

    for y in 0..n {
        let v = (y as f32 + 0.5) / side as f32;
        for x in 0..n {
            let u = (x as f32 + 0.5) / side as f32;
            let row_f = v * cells_y as f32;
            let row = row_f.floor() as i32;
            let stag = if row.rem_euclid(2) == 0 { 0.0 } else { 0.5 };
            let col_f = u * cells_x as f32 + stag;
            let col = col_f.floor() as i32;
            let lx = (col_f - col as f32) - 0.5;
            let ly = (row_f - row as f32) - 0.5;

            let id = col.rem_euclid(cells_x) + row.rem_euclid(cells_y) * cells_x;
            let jx = (hash(id, 3) - 0.5) * 0.14;
            let jy = (hash(id, 7) - 0.5) * 0.12;
            let rx = 0.43 + (hash(id, 11) - 0.5) * 0.05;
            let ry = 0.43 + (hash(id, 13) - 0.5) * 0.05;
            let dx = (lx - jx) / rx;
            let dy = (ly - jy) / ry;
            let r4 = (dx * dx * dx * dx + dy * dy * dy * dy).sqrt();
            let dome = clamp01((1.0 - r4) * 3.1);
            let bevel = dome * (2.0 - dome);

            // Fade outer ribbon shoulders (`u < 0.14` or `u > 0.86`) into mossy turf/gravel.
            let center_band = smoothstep(0.03, 0.18, u) * (1.0 - smoothstep(0.82, 0.97, u));
            let grain = hash((x as i32 * 17) ^ (y as i32 * 29), 41);
            let fine = scatter_fbm_2d(u * 14.0, v * 14.0, 3, 607);
            let stone_mask = bevel * center_band;
            let h = clamp01(
                0.08 + stone_mask * (0.72 + 0.16 * fine) + (1.0 - stone_mask) * 0.18 * grain,
            );
            h_buf[y * n + x] = h;

            let tone = 0.82 + 0.30 * hash(id, 23);
            let warm = hash(id, 31);
            let sp = 0.88 + 0.24 * fine;
            let stone = [
                (148.0 + warm * 26.0) * tone * sp,
                (139.0 + warm * 18.0) * tone * sp,
                (125.0 + (1.0 - warm) * 18.0) * tone * sp,
            ];
            let mossy_joint = [
                62.0 + 18.0 * grain,
                82.0 + 22.0 * grain,
                44.0 + 14.0 * grain,
            ];
            for k in 0..3 {
                let c = mossy_joint[k] + (stone[k] - mossy_joint[k]) * stone_mask;
                albedo.push(c.clamp(0.0, 255.0) as u8);
            }
            albedo.push(255);
            let rv = (0.88 - 0.30 * stone_mask + 0.08 * grain).clamp(0.38, 0.96);
            rough.extend_from_slice(&[255, (rv * 255.0).round() as u8, 255, 255]);
        }
    }

    let s = side as i32;
    let at = |x: i32, y: i32| h_buf[(y.rem_euclid(s) as usize) * n + (x.clamp(0, s - 1) as usize)];
    let mut norm = Vec::with_capacity(n * n * 4);
    for y in 0..s {
        for x in 0..s {
            let du = (at(x + 1, y) - at(x - 1, y)) * 5.2;
            let dv = (at(x, y + 1) - at(x, y - 1)) * 5.2;
            let v = Vec3::new(-du, -dv, 1.0).normalize();
            norm.extend_from_slice(&[
                ((v.x * 0.5 + 0.5) * 255.0).round() as u8,
                ((v.y * 0.5 + 0.5) * 255.0).round() as u8,
                ((v.z * 0.5 + 0.5) * 255.0).round() as u8,
                (at(x, y) * 255.0).round() as u8,
            ]);
        }
    }

    (
        Texture2D::from_rgba8(side, side, albedo).with_anisotropy(8),
        Texture2D::from_linear_rgba8(side, side, norm).with_anisotropy(8),
        Texture2D::from_linear_rgba8(side, side, rough).with_anisotropy(8),
    )
}

fn build_backdrop_skirt() -> Geometry {
    let segs = 72_usize;
    let rings = [126.0_f32, 190.0, 285.0, 420.0];
    let mut verts = Vec::with_capacity((segs + 1) * rings.len());
    for (ri, &rad) in rings.iter().enumerate() {
        let ring_t = ri as f32 / (rings.len() - 1) as f32;
        for si in 0..=segs {
            let ang = (si as f32 / segs as f32) * std::f32::consts::TAU;
            let (s, c) = ang.sin_cos();
            let x = c * rad;
            let z = s * rad;
            let edge_h = sample_valley_height(x.clamp(-128.0, 128.0), z.clamp(-128.0, 128.0));
            let ridge_noise = scatter_fbm_2d(x * 0.009, z * 0.009, 4, 811);
            // Carve a wide sunlit alpine pass along `-Z` so golden-hour sky fills the upper vista!
            let pass_dip = (-((x / 88.0).powi(2))).exp() * smoothstep(-20.0, -150.0, z) * 34.0;
            let peak_boost =
                ring_t * (12.0 + 28.0 * ridge_noise) - ring_t * ring_t * 12.0 - pass_dip * ring_t;
            let y = if ri == 0 {
                edge_h - 0.6
            } else {
                (edge_h + peak_boost).max(3.0)
            };
            let n = Vec3::new(-c * 0.34, 0.94, -s * 0.34).normalize();
            verts.push(Vertex::new(
                [x, y, z],
                n.to_array(),
                [si as f32 / segs as f32, ring_t],
            ));
        }
    }
    let stride = segs + 1;
    let mut indices = Vec::with_capacity((rings.len() - 1) * segs * 6);
    for ri in 0..(rings.len() - 1) {
        for si in 0..segs {
            let a = (ri * stride + si) as u16;
            let b = a + 1;
            let c = ((ri + 1) * stride + si) as u16;
            let d = c + 1;
            indices.extend_from_slice(&[a, b, c, b, d, c]);
        }
    }
    Geometry::Custom(Arc::new(MeshData::new(verts, indices)))
}

fn bake_valley_splat_maps() -> (Texture2D, Texture2D, Texture2D) {
    let n = TERRAIN_TEX_SIZE as usize;
    let half = 0.5 * VALLEY_SPAN;
    let inv = 1.0 / (TERRAIN_TEX_SIZE - 1) as f32;
    let pts = cached_waypoints();

    let mut albedo = Vec::with_capacity(n * n * 4);
    let mut roughness = Vec::with_capacity(n * n * 4);
    let mut height_relief = vec![0.5_f32; n * n];

    for iz in 0..n {
        let v = iz as f32 * inv;
        let z = -half + v * VALLEY_SPAN;
        for ix in 0..n {
            let u = ix as f32 * inv;
            let x = -half + u * VALLEY_SPAN;
            let y = sample_valley_height(x, z);
            let nrm = sample_valley_normal(x, z);
            let slope = nrm.y.clamp(-1.0, 1.0).acos();
            let (_, path_dist) = trail_projection(Vec2::new(x, z), pts);

            let f_macro = scatter_fbm_2d(x * 0.055, z * 0.055, 3, 501);
            let f_fine = scatter_fbm_2d(x * 0.34, z * 0.34, 3, 613);
            let f_grain = scatter_fbm_2d(x * 1.15, z * 1.15, 2, 719);

            // Lush golden-hour alpine meadow grass & warm sunlit fescue patches.
            let lush = [52.0, 92.0, 34.0];
            let golden_turf = [114.0, 126.0, 48.0];
            let heather = [80.0, 88.0, 50.0];
            let grass_mix = clamp01(f_macro * 1.15 - 0.1);
            let mut rgb = [
                lush[0] + (golden_turf[0] - lush[0]) * grass_mix,
                lush[1] + (golden_turf[1] - lush[1]) * grass_mix,
                lush[2] + (golden_turf[2] - lush[2]) * grass_mix,
            ];
            let heather_w = smoothstep(12.0, 25.0, y) * clamp01(f_fine * 1.2);
            for k in 0..3 {
                rgb[k] =
                    (rgb[k] + (heather[k] - rgb[k]) * (heather_w * 0.55)) * (0.86 + 0.28 * f_grain);
            }
            let mut rough = 0.86 - 0.10 * f_fine;
            let mut micro_h = 0.42 + 0.24 * f_fine + 0.16 * f_grain;

            // Steep cliff & talus mossy granite rock (`slope > 23°`).
            let rock_w = smoothstep(22.0_f32.to_radians(), 34.0_f32.to_radians(), slope);
            if rock_w > 0.001 {
                let strata = 0.5 + 0.5 * (y * 1.35 + f_macro * 4.0).sin();
                let granite = [
                    (104.0 + 26.0 * strata) * (0.80 + 0.34 * f_grain),
                    (99.0 + 23.0 * strata) * (0.80 + 0.34 * f_grain),
                    (93.0 + 20.0 * strata) * (0.80 + 0.34 * f_grain),
                ];
                let crevice_moss =
                    clamp01((0.52 - f_fine) * 2.4) * (1.0 - smoothstep(19.0, 30.0, y));
                let mossy_rock = [
                    granite[0] * (1.0 - crevice_moss * 0.45) + 46.0 * crevice_moss,
                    granite[1] * (1.0 - crevice_moss * 0.30) + 78.0 * crevice_moss,
                    granite[2] * (1.0 - crevice_moss * 0.55) + 34.0 * crevice_moss,
                ];
                for k in 0..3 {
                    rgb[k] += (mossy_rock[k] - rgb[k]) * rock_w;
                }
                rough += (0.76 - rough) * rock_w;
                micro_h += ((0.30 + 0.52 * strata * f_grain) - micro_h) * rock_w;
            }

            // Crushed gravel & earthy shoulder beneath the 3D flagstone ribbon (`path_dist < 2.6 m`).
            let verge_w = 1.0 - smoothstep(1.55, 2.65, path_dist);
            if verge_w > 0.001 {
                let gravel = [
                    (96.0 + 22.0 * f_grain),
                    (90.0 + 18.0 * f_grain),
                    (74.0 + 16.0 * f_grain),
                ];
                for k in 0..3 {
                    rgb[k] += (gravel[k] - rgb[k]) * (verge_w * 0.85);
                }
                rough += (0.82 - rough) * verge_w;
            }

            height_relief[iz * n + ix] = clamp01(micro_h);
            albedo.extend_from_slice(&[
                rgb[0].clamp(0.0, 255.0) as u8,
                rgb[1].clamp(0.0, 255.0) as u8,
                rgb[2].clamp(0.0, 255.0) as u8,
                255,
            ]);
            roughness.extend_from_slice(&[
                255,
                (rough.clamp(0.25, 0.98) * 255.0).round() as u8,
                255,
                255,
            ]);
        }
    }

    let side = n as i32;
    let at = |x: i32, z: i32| {
        height_relief[z.clamp(0, side - 1) as usize * n + x.clamp(0, side - 1) as usize]
    };
    let mut normal_rgba = Vec::with_capacity(n * n * 4);
    for iz in 0..side {
        for ix in 0..side {
            let du = (at(ix + 1, iz) - at(ix - 1, iz)) * 3.4;
            let dv = (at(ix, iz + 1) - at(ix, iz - 1)) * 3.4;
            let tn = Vec3::new(-du, -dv, 1.0).normalize();
            normal_rgba.extend_from_slice(&[
                ((tn.x * 0.5 + 0.5) * 255.0).round() as u8,
                ((tn.y * 0.5 + 0.5) * 255.0).round() as u8,
                ((tn.z * 0.5 + 0.5) * 255.0).round() as u8,
                (at(ix, iz) * 255.0).round() as u8,
            ]);
        }
    }

    (
        Texture2D::from_rgba8(TERRAIN_TEX_SIZE, TERRAIN_TEX_SIZE, albedo).with_anisotropy(8),
        Texture2D::from_linear_rgba8(TERRAIN_TEX_SIZE, TERRAIN_TEX_SIZE, normal_rgba)
            .with_anisotropy(8),
        Texture2D::from_linear_rgba8(TERRAIN_TEX_SIZE, TERRAIN_TEX_SIZE, roughness)
            .with_anisotropy(8),
    )
}

fn bake_turf_mineral_detail() -> Texture2D {
    let side = 128_u32;
    let n = side as usize;
    let mut albedo = Vec::with_capacity(n * n * 4);
    let mut h_buf = vec![0.5_f32; n * n];
    for y in 0..n {
        for x in 0..n {
            let u = x as f32 / side as f32;
            let v = y as f32 / side as f32;
            let c1 =
                (u * std::f32::consts::TAU * 5.0).sin() * (v * std::f32::consts::TAU * 5.0).cos();
            let fine = hash((x as i32 * 13) ^ (y as i32 * 29), 41) - 0.5;
            let h = clamp01(0.5 + 0.18 * c1 + 0.28 * fine);
            h_buf[y * n + x] = h;
            let g = (128.0 + (h - 0.5) * 86.0).clamp(0.0, 255.0) as u8;
            albedo.extend_from_slice(&[g, g, g, 255]);
        }
    }
    let s = side as i32;
    let at = |x: i32, y: i32| h_buf[(y.rem_euclid(s) as usize) * n + (x.rem_euclid(s) as usize)];
    let mut norm = Vec::with_capacity(n * n * 4);
    for y in 0..s {
        for x in 0..s {
            let du = (at(x + 1, y) - at(x - 1, y)) * 2.2;
            let dv = (at(x, y + 1) - at(x, y - 1)) * 2.2;
            let v = Vec3::new(-du, -dv, 1.0).normalize();
            norm.extend_from_slice(&[
                ((v.x * 0.5 + 0.5) * 255.0).round() as u8,
                ((v.y * 0.5 + 0.5) * 255.0).round() as u8,
                ((v.z * 0.5 + 0.5) * 255.0).round() as u8,
                255,
            ]);
        }
    }
    let a_tex = Texture2D::from_rgba8(side, side, albedo);
    let n_tex = Texture2D::from_linear_rgba8(side, side, norm);
    Texture2D::pack_detail_map(&a_tex, &n_tex).map_or_else(
        || Texture2D::solid_rgba8([128, 128, 128, 255], false),
        |t| t.with_anisotropy(8),
    )
}
