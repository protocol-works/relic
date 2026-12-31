//! Deterministic CPU virtual-texel baker for [`super::TerrainVtClipmap`].
//!
//! Evaluates top-down planar XZ biome splatting (sand, alpine grass, scree rock, snow) plus
//! pre-culled world-space [`TerrainDecal`]s (winding cobble/flagstone [`TerrainDecalShape::RoadRibbon`]s,
//! volcanic scorch [`TerrainDecalShape::Crater`]s, and stone [`TerrainDecalShape::Plaza`]s) into
//! `Rgba8UnormSrgb` (albedo + PBR roughness) and `Rgba8Unorm` (XZ normal perturbation, decal mask,
//! and micro-cavity AO) toroidal rectangles.

use std::sync::OnceLock;

use relic_core::{HeightField, TerrainConfig, TerrainDecal, TerrainDecalShape};

const NOISE_DIM: usize = 256;
const NOISE_MASK: usize = NOISE_DIM - 1;
const SRGB_LUT_LEN: usize = 4096;

struct VtBakeTables {
    srgb_lut: [u8; SRGB_LUT_LEN],
    /// Periodic 256×256 4-channel LUT: `[macro_fbm, micro_grain, paver_relief, paver_tint]`.
    noise_lut: Vec<[f32; 4]>,
}

static BAKE_TABLES: OnceLock<VtBakeTables> = OnceLock::new();

#[inline]
fn hash_periodic(ix: i32, iz: i32, period: i32, seed: u64) -> f32 {
    let wx = ix.rem_euclid(period) as u32 as u64;
    let wz = iz.rem_euclid(period) as u32 as u64;
    let mut h = wx
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(wz.wrapping_mul(0xbf58_476d_1ce4_e5b9))
        ^ seed.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 31;
    ((h >> 40) as f32) * (1.0 / 16_777_215.0)
}

fn periodic_value_noise(u: f32, v: f32, cells: i32, seed: u64) -> f32 {
    let gx = u * cells as f32;
    let gz = v * cells as f32;
    let ix = gx.floor() as i32;
    let iz = gz.floor() as i32;
    let fx = gx - ix as f32;
    let fz = gz - iz as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uz = fz * fz * (3.0 - 2.0 * fz);
    let a = hash_periodic(ix, iz, cells, seed);
    let b = hash_periodic(ix + 1, iz, cells, seed);
    let c = hash_periodic(ix, iz + 1, cells, seed);
    let d = hash_periodic(ix + 1, iz + 1, cells, seed);
    let ab = a + (b - a) * ux;
    let cd = c + (d - c) * ux;
    ab + (cd - ab) * uz
}

/// Evaluates periodic Voronoi cobblestone crown relief and per-stone mineral tint on `[0, 1)²`.
fn periodic_cobble(u: f32, v: f32, cells: i32, seed: u64) -> (f32, f32) {
    let gx = u * cells as f32;
    let gz = v * cells as f32;
    let cx = gx.floor() as i32;
    let cz = gz.floor() as i32;
    let mut best_d1 = 10.0_f32;
    let mut best_d2 = 10.0_f32;
    let mut best_tint = 0.5_f32;
    for dz in -1..=1 {
        for dx in -1..=1 {
            let nx = cx + dx;
            let nz = cz + dz;
            let jx = 0.16 + 0.68 * hash_periodic(nx, nz, cells, seed);
            let jz = 0.16 + 0.68 * hash_periodic(nx, nz, cells, seed ^ 0x51a9);
            let px = nx as f32 + jx;
            let pz = nz as f32 + jz;
            let dist = ((gx - px).powi(2) + (gz - pz).powi(2)).sqrt();
            if dist < best_d1 {
                best_d2 = best_d1;
                best_d1 = dist;
                best_tint = hash_periodic(nx, nz, cells, seed ^ 0x9b71);
            } else if dist < best_d2 {
                best_d2 = dist;
            }
        }
    }
    let edge = (best_d2 - best_d1).clamp(0.0, 0.5);
    let relief = smoothstep(0.03, 0.22, edge);
    (relief, best_tint)
}

fn build_bake_tables() -> VtBakeTables {
    let mut srgb_lut = [0_u8; SRGB_LUT_LEN];
    for (i, slot) in srgb_lut.iter_mut().enumerate() {
        let lin = i as f32 / (SRGB_LUT_LEN - 1) as f32;
        let srgb = if lin <= 0.003_130_8 {
            12.92 * lin
        } else {
            1.055 * lin.powf(1.0 / 2.4) - 0.055
        };
        *slot = (srgb.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    }

    let mut noise_lut = Vec::with_capacity(NOISE_DIM * NOISE_DIM);
    let inv = 1.0 / NOISE_DIM as f32;
    for iz in 0..NOISE_DIM {
        let v = iz as f32 * inv;
        for ix in 0..NOISE_DIM {
            let u = ix as f32 * inv;
            let macro_fbm = 0.55 * periodic_value_noise(u, v, 8, 0x1107)
                + 0.30 * periodic_value_noise(u, v, 16, 0x2293)
                + 0.15 * periodic_value_noise(u, v, 32, 0x33c1);
            let micro_grain = 0.50 * periodic_value_noise(u, v, 32, 0x44a7)
                + 0.32 * periodic_value_noise(u, v, 64, 0x55d9)
                + 0.18 * periodic_value_noise(u, v, 128, 0x66f3);
            let (paver_relief, paver_tint) = periodic_cobble(u, v, 24, 0x77b5);
            noise_lut.push([macro_fbm, micro_grain, paver_relief, paver_tint]);
        }
    }
    VtBakeTables {
        srgb_lut,
        noise_lut,
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-5)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn lerp_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        lerp(a[0], b[0], t),
        lerp(a[1], b[1], t),
        lerp(a[2], b[2], t),
    ]
}

#[inline]
fn linear_to_srgb_u8(lut: &[u8; SRGB_LUT_LEN], c: f32) -> u8 {
    let idx = (c.clamp(0.0, 1.0) * (SRGB_LUT_LEN - 1) as f32 + 0.5) as usize;
    lut[idx.min(SRGB_LUT_LEN - 1)]
}

#[inline]
fn unorm_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[inline]
fn snorm_u8(v: f32) -> u8 {
    ((v.clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0 + 0.5) as u8
}

#[inline]
fn sample_lut(noise_lut: &[[f32; 4]], u_texels: f32, v_texels: f32) -> [f32; 4] {
    let x0 = u_texels.floor() as i32;
    let z0 = v_texels.floor() as i32;
    let fx = u_texels - x0 as f32;
    let fz = v_texels - z0 as f32;
    let ix0 = (x0 as usize) & NOISE_MASK;
    let iz0 = (z0 as usize) & NOISE_MASK;
    let ix1 = (ix0 + 1) & NOISE_MASK;
    let iz1 = (iz0 + 1) & NOISE_MASK;
    let s00 = noise_lut[iz0 * NOISE_DIM + ix0];
    let s10 = noise_lut[iz0 * NOISE_DIM + ix1];
    let s01 = noise_lut[iz1 * NOISE_DIM + ix0];
    let s11 = noise_lut[iz1 * NOISE_DIM + ix1];
    let mut out = [0.0_f32; 4];
    for c in 0..4 {
        let top = s00[c] + (s10[c] - s00[c]) * fx;
        let bot = s01[c] + (s11[c] - s01[c]) * fx;
        out[c] = top + (bot - top) * fz;
    }
    out
}

#[derive(Clone, Copy, Debug)]
struct RoadSegment {
    a: [f32; 2],
    ab: [f32; 2],
    inv_len_sq: f32,
    aabb_min: [f32; 2],
    aabb_max: [f32; 2],
}

#[derive(Clone, Debug)]
enum PreparedShape {
    Road {
        segments: Vec<RoadSegment>,
        half_width: f32,
        shoulder_width: f32,
    },
    Crater {
        center: [f32; 2],
        inner_radius: f32,
        outer_radius: f32,
    },
    Plaza {
        center: [f32; 2],
        half_extents: [f32; 2],
        cos_yaw: f32,
        sin_yaw: f32,
        feather: f32,
    },
}

#[derive(Clone, Debug)]
pub(super) struct PreparedDecal {
    shape: PreparedShape,
    aabb_min: [f32; 2],
    aabb_max: [f32; 2],
    albedo: [f32; 3],
    edge_albedo: [f32; 3],
    roughness: f32,
    detail_scale: f32,
    normal_strength: f32,
    opacity: f32,
}

/// Preprocessed list of world-space decals ready for `O(1)` AABB strip culling during toroidal baking.
#[derive(Clone, Debug, Default)]
pub(super) struct PreparedDecalList {
    decals: Vec<PreparedDecal>,
}

/// Reusable scratch vectors avoiding heap allocations during toroidal strip updates.
#[derive(Debug, Default)]
pub(super) struct VtBakeScratch {
    active_decals: Vec<(usize, usize, usize)>,
    active_segments: Vec<RoadSegment>,
}

impl PreparedDecalList {
    pub(super) fn from_decals(raw: &[TerrainDecal]) -> Self {
        let mut decals = Vec::with_capacity(raw.len());
        for d in raw {
            let clean = d.sanitized();
            let Some((aabb_min, aabb_max)) = clean.world_aabb_xz() else {
                continue;
            };
            let shape = match clean.shape {
                TerrainDecalShape::RoadRibbon {
                    points,
                    half_width,
                    shoulder_width,
                } => {
                    let pad = half_width + shoulder_width;
                    let mut segments = Vec::with_capacity(points.len().saturating_sub(1));
                    for pair in points.windows(2) {
                        let a = pair[0];
                        let b = pair[1];
                        let ab = [b[0] - a[0], b[1] - a[1]];
                        let len_sq = ab[0] * ab[0] + ab[1] * ab[1];
                        let inv_len_sq = if len_sq > 1e-6 { 1.0 / len_sq } else { 0.0 };
                        segments.push(RoadSegment {
                            a,
                            ab,
                            inv_len_sq,
                            aabb_min: [a[0].min(b[0]) - pad, a[1].min(b[1]) - pad],
                            aabb_max: [a[0].max(b[0]) + pad, a[1].max(b[1]) + pad],
                        });
                    }
                    if segments.is_empty() {
                        continue;
                    }
                    PreparedShape::Road {
                        segments,
                        half_width,
                        shoulder_width,
                    }
                }
                TerrainDecalShape::Crater {
                    center,
                    inner_radius,
                    outer_radius,
                } => PreparedShape::Crater {
                    center,
                    inner_radius,
                    outer_radius,
                },
                TerrainDecalShape::Plaza {
                    center,
                    half_extents,
                    yaw_rad,
                    feather,
                } => {
                    let (sin_yaw, cos_yaw) = yaw_rad.sin_cos();
                    PreparedShape::Plaza {
                        center,
                        half_extents,
                        cos_yaw,
                        sin_yaw,
                        feather,
                    }
                }
            };
            decals.push(PreparedDecal {
                shape,
                aabb_min,
                aabb_max,
                albedo: clean.albedo,
                edge_albedo: clean.edge_albedo,
                roughness: clean.roughness,
                detail_scale: clean.detail_scale,
                normal_strength: clean.normal_strength,
                opacity: clean.opacity,
            });
        }
        Self { decals }
    }

    #[inline]
    pub(super) fn len(&self) -> u32 {
        self.decals.len() as u32
    }
}

#[inline]
fn aabb_overlaps(a_min: [f32; 2], a_max: [f32; 2], b_min: [f32; 2], b_max: [f32; 2]) -> bool {
    a_min[0] <= b_max[0] && a_max[0] >= b_min[0] && a_min[1] <= b_max[1] && a_max[1] >= b_min[1]
}

/// Fast direct bilinear height + central-difference world slope `(h_norm, dhdx, dhdz)` from `hf`.
#[inline]
fn sample_height_and_slope(
    hf: &HeightField,
    local_x: f32,
    local_z: f32,
    inv_world: f32,
    max_height: f32,
) -> (f32, f32, f32) {
    let w = hf.width();
    let h = hf.height();
    let samples = hf.samples();
    let max_x = w.saturating_sub(1);
    let max_z = h.saturating_sub(1);
    let u = (local_x * inv_world + 0.5).clamp(0.0, 1.0);
    let v = (local_z * inv_world + 0.5).clamp(0.0, 1.0);
    let gx = u * max_x as f32;
    let gz = v * max_z as f32;
    let x0 = (gx.floor() as u32).min(max_x);
    let z0 = (gz.floor() as u32).min(max_z);
    let x1 = (x0 + 1).min(max_x);
    let z1 = (z0 + 1).min(max_z);
    let fx = gx - x0 as f32;
    let fz = gz - z0 as f32;
    let stride = w as usize;
    let h00 = samples[z0 as usize * stride + x0 as usize];
    let h10 = samples[z0 as usize * stride + x1 as usize];
    let h01 = samples[z1 as usize * stride + x0 as usize];
    let h11 = samples[z1 as usize * stride + x1 as usize];
    let top = h00 + (h10 - h00) * fx;
    let bot = h01 + (h11 - h01) * fx;
    let h_norm = top + (bot - top) * fz;

    // Analytic bilinear derivatives scaled to world slope dh/dx, dh/dz.
    let du_dx = inv_world * max_x as f32;
    let dv_dz = inv_world * max_z as f32;
    let dh_dgx = (h10 - h00) * (1.0 - fz) + (h11 - h01) * fz;
    let dh_dgz = (h01 - h00) * (1.0 - fx) + (h11 - h10) * fx;
    let dhdx = dh_dgx * du_dx * max_height;
    let dhdz = dh_dgz * dv_dz * max_height;
    (h_norm, dhdx, dhdz)
}

/// Bakes a contiguous virtual texel rectangle `[ix0..ix0+width) × [iz0..iz0+height)` at world
/// texel scale `texel_size_m` into tightly packed `albedo_out` (`Rgba8UnormSrgb`) and `normal_out`
/// (`Rgba8Unorm`).
#[expect(
    clippy::too_many_arguments,
    reason = "virtual rect baker takes terrain config, prepared decals, reusable scratch, virtual origin/size, texel scale, and output slices"
)]
pub(super) fn bake_virtual_rect(
    terrain: &TerrainConfig,
    decals: &PreparedDecalList,
    scratch: &mut VtBakeScratch,
    ix0: i32,
    iz0: i32,
    width: u32,
    height: u32,
    texel_size_m: f32,
    albedo_out: &mut [u8],
    normal_out: &mut [u8],
) {
    let tables = BAKE_TABLES.get_or_init(build_bake_tables);
    let rect_min = [ix0 as f32 * texel_size_m, iz0 as f32 * texel_size_m];
    let rect_max = [
        (ix0 + width as i32) as f32 * texel_size_m,
        (iz0 + height as i32) as f32 * texel_size_m,
    ];

    // Pre-cull decals and polyline segments against this strip's world XZ bounding box.
    scratch.active_decals.clear();
    scratch.active_segments.clear();
    for (idx, d) in decals.decals.iter().enumerate() {
        if !aabb_overlaps(rect_min, rect_max, d.aabb_min, d.aabb_max) {
            continue;
        }
        match &d.shape {
            PreparedShape::Road { segments, .. } => {
                let seg_start = scratch.active_segments.len();
                for seg in segments {
                    if aabb_overlaps(rect_min, rect_max, seg.aabb_min, seg.aabb_max) {
                        scratch.active_segments.push(*seg);
                    }
                }
                let seg_end = scratch.active_segments.len();
                if seg_end > seg_start {
                    scratch.active_decals.push((idx, seg_start, seg_end));
                }
            }
            PreparedShape::Crater { .. } | PreparedShape::Plaza { .. } => {
                scratch.active_decals.push((idx, 0, 0));
            }
        }
    }

    let inv_world = 1.0 / terrain.world_size.max(1.0);
    let max_h = terrain.max_height.max(0.0);
    let pal = &terrain.palette;
    let hf = &terrain.heightmap;
    let ox_world = terrain.origin[0];
    let oz_world = terrain.origin[1];

    let w_usize = width as usize;
    for dz in 0..height as usize {
        let wz = (iz0 + dz as i32) as f32 * texel_size_m + 0.5 * texel_size_m;
        let row_base = dz * w_usize * 4;
        for dx in 0..w_usize {
            let wx = (ix0 + dx as i32) as f32 * texel_size_m + 0.5 * texel_size_m;
            let (h_norm, dhdx, dhdz) =
                sample_height_and_slope(hf, wx - ox_world, wz - oz_world, inv_world, max_h);
            let ny = 1.0 / (1.0 + dhdx * dhdx + dhdz * dhdz).sqrt();
            let slope = (1.0 - ny).clamp(0.0, 1.0);

            // Multi-scale top-down XZ biome noise (purely planar XZ: vertical cliff detail comes
            // from world-space XY/ZY triplanar projection in `vt_wgsl.rs`).
            let n_macro = sample_lut(&tables.noise_lut, wx * 0.55, wz * 0.55);
            let n_med = sample_lut(&tables.noise_lut, wx * 4.2, wz * 4.2);
            let n_fine = sample_lut(&tables.noise_lut, wx * 19.5, wz * 19.5);
            let macro_v = n_macro[0] * 0.65 + n_med[0] * 0.35;
            let micro_v = n_med[1] * 0.45 + n_fine[1] * 0.55;

            let sand_base = [
                pal.sand_color[0] * (0.86 + 0.28 * micro_v),
                pal.sand_color[1] * (0.86 + 0.28 * micro_v),
                pal.sand_color[2] * (0.86 + 0.28 * micro_v),
            ];
            let grass_mod = lerp(0.74, 1.26, macro_v * 0.65 + micro_v * 0.35);
            let grass_base = [
                pal.grass_color[0] * grass_mod,
                pal.grass_color[1] * grass_mod,
                pal.grass_color[2] * grass_mod,
            ];
            let rock_mod = lerp(0.78, 1.18, macro_v * 0.55 + micro_v * 0.45);
            let rock_base = [
                pal.rock_color[0] * rock_mod,
                pal.rock_color[1] * rock_mod,
                pal.rock_color[2] * rock_mod,
            ];
            let snow_mod = 0.94 + 0.08 * micro_v;
            let snow_base = [
                pal.snow_color[0] * snow_mod,
                pal.snow_color[1] * snow_mod,
                pal.snow_color[2] * snow_mod,
            ];

            let sand_w = 1.0
                - smoothstep(
                    pal.sandline - 0.04,
                    pal.sandline + 0.06,
                    h_norm + (macro_v - 0.5) * 0.04,
                );
            let mut albedo = lerp_rgb(grass_base, sand_base, sand_w);
            let mut roughness = lerp(0.84, 0.88, sand_w);

            let scree_bias = smoothstep(pal.snowline - 0.22, pal.snowline + 0.08, h_norm) * 0.22;
            let rock_w = smoothstep(
                pal.rock_slope - 0.10,
                pal.rock_slope + 0.14,
                slope + scree_bias + (macro_v - 0.5) * 0.08,
            );
            albedo = lerp_rgb(albedo, rock_base, rock_w);
            roughness = lerp(roughness, 0.90, rock_w);

            let snow_alt = smoothstep(
                pal.snowline - 0.08,
                pal.snowline + 0.10,
                h_norm + (macro_v - 0.5) * 0.11,
            );
            let snow_slope = 1.0 - smoothstep(pal.rock_slope + 0.08, pal.rock_slope + 0.34, slope);
            let snow_w = snow_alt * snow_slope;
            albedo = lerp_rgb(albedo, snow_base, snow_w);
            roughness = lerp(roughness, 0.44, snow_w);

            // Subtle top-down turf/gravel micro-normal perturbation & AO.
            let n_eps_x = sample_lut(&tables.noise_lut, wx * 19.5 + 0.75, wz * 19.5)[1];
            let n_eps_z = sample_lut(&tables.noise_lut, wx * 19.5, wz * 19.5 + 0.75)[1];
            let mut dnx = (n_fine[1] - n_eps_x) * 0.75;
            let mut dnz = (n_fine[1] - n_eps_z) * 0.75;
            let mut ao = lerp(0.84, 1.0, micro_v);
            let mut decal_mask = 0.0_f32;

            // Composite any overlapping world-space decals (0 extra draw calls!).
            for &(d_idx, seg_start, seg_end) in &scratch.active_decals {
                let d = &decals.decals[d_idx];
                match &d.shape {
                    PreparedShape::Road {
                        half_width,
                        shoulder_width,
                        ..
                    } => {
                        let outer = half_width + shoulder_width;
                        let mut min_d2 = outer * outer + 1.0;
                        let mut near_dx = 0.0_f32;
                        let mut near_dz = 0.0_f32;
                        for seg in &scratch.active_segments[seg_start..seg_end] {
                            let apx = wx - seg.a[0];
                            let apz = wz - seg.a[1];
                            let t = if seg.inv_len_sq > 0.0 {
                                ((apx * seg.ab[0] + apz * seg.ab[1]) * seg.inv_len_sq)
                                    .clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            let qx = seg.a[0] + seg.ab[0] * t;
                            let qz = seg.a[1] + seg.ab[1] * t;
                            let rx = wx - qx;
                            let rz = wz - qz;
                            let d2 = rx * rx + rz * rz;
                            if d2 < min_d2 {
                                min_d2 = d2;
                                near_dx = rx;
                                near_dz = rz;
                            }
                        }
                        if min_d2 < outer * outer {
                            let dist = min_d2.sqrt();
                            let w_total = (1.0 - smoothstep(*half_width, outer, dist)) * d.opacity;
                            let core_t = 1.0 - smoothstep(half_width * 0.80, *half_width, dist);
                            let curb = smoothstep(half_width * 0.76, half_width * 0.94, dist)
                                * (1.0 - smoothstep(half_width * 0.94, half_width * 1.12, dist));

                            let mut road_col = lerp_rgb(d.edge_albedo, d.albedo, core_t);
                            let mut road_ao = 0.95;
                            let mut r_nx = 0.0_f32;
                            let mut r_nz = 0.0_f32;
                            if d.detail_scale > 0.01 {
                                let su = wx * d.detail_scale * 9.5;
                                let sv = wz * d.detail_scale * 9.5;
                                let pav = sample_lut(&tables.noise_lut, su, sv);
                                let pav_x = sample_lut(&tables.noise_lut, su + 0.7, sv)[2];
                                let pav_z = sample_lut(&tables.noise_lut, su, sv + 0.7)[2];
                                let mortar = lerp(0.56, 1.08, pav[2]);
                                let stone_tint = lerp(0.88, 1.12, pav[3]);
                                let mod_f = lerp(1.0, mortar * stone_tint, core_t);
                                road_col = [
                                    road_col[0] * mod_f * (1.0 + 0.14 * curb),
                                    road_col[1] * mod_f * (1.0 + 0.12 * curb),
                                    road_col[2] * mod_f * (1.0 + 0.10 * curb),
                                ];
                                road_ao = lerp(0.92, lerp(0.68, 1.0, pav[2]), core_t);
                                r_nx = (pav[2] - pav_x) * 1.45 * d.normal_strength * core_t;
                                r_nz = (pav[2] - pav_z) * 1.45 * d.normal_strength * core_t;
                            }
                            if dist > 1e-3 {
                                let inv_d = 1.0 / dist;
                                let crown = curb * 0.45 * d.normal_strength;
                                r_nx += near_dx * inv_d * crown;
                                r_nz += near_dz * inv_d * crown;
                            }
                            albedo = lerp_rgb(albedo, road_col, w_total);
                            roughness = lerp(
                                roughness,
                                lerp(d.roughness + 0.12, d.roughness, core_t),
                                w_total,
                            );
                            dnx = lerp(dnx, r_nx, w_total);
                            dnz = lerp(dnz, r_nz, w_total);
                            ao = lerp(ao, road_ao, w_total);
                            decal_mask = decal_mask.max(w_total * core_t);
                        }
                    }
                    PreparedShape::Crater {
                        center,
                        inner_radius,
                        outer_radius,
                    } => {
                        let rx = wx - center[0];
                        let rz = wz - center[1];
                        let r2 = rx * rx + rz * rz;
                        if r2 < outer_radius * outer_radius {
                            let r = r2.sqrt();
                            let warp_r = r + (macro_v - 0.5) * (outer_radius - inner_radius) * 0.24;
                            let w_total = (1.0 - smoothstep(*inner_radius, *outer_radius, warp_r))
                                * d.opacity;
                            let rim_band =
                                smoothstep(inner_radius * 0.68, inner_radius * 1.02, warp_r)
                                    * (1.0
                                        - smoothstep(inner_radius * 1.02, *outer_radius, warp_r));
                            let mut c_col = lerp_rgb(d.albedo, d.edge_albedo, rim_band * 1.15);
                            let ash_grain = lerp(0.72, 1.24, micro_v);
                            c_col = [
                                c_col[0] * ash_grain,
                                c_col[1] * ash_grain,
                                c_col[2] * ash_grain,
                            ];
                            let mut c_nx = 0.0_f32;
                            let mut c_nz = 0.0_f32;
                            if r > 1e-3 {
                                let inv_r = 1.0 / r;
                                // Bowl inward slope inside inner_radius, raised rim outward slope beyond.
                                let bowl = if warp_r < *inner_radius {
                                    -0.65 * (warp_r / inner_radius.max(0.5))
                                } else {
                                    0.75 * rim_band
                                } * d.normal_strength;
                                c_nx = rx * inv_r * bowl;
                                c_nz = rz * inv_r * bowl;
                            }
                            let c_ao =
                                lerp(0.52, 0.96, (r / outer_radius.max(0.5)).clamp(0.0, 1.0));
                            let w_full = (w_total + rim_band * 0.65 * d.opacity).clamp(0.0, 1.0);
                            albedo = lerp_rgb(albedo, c_col, w_full);
                            roughness = lerp(roughness, d.roughness, w_full);
                            dnx = lerp(dnx, c_nx, w_full);
                            dnz = lerp(dnz, c_nz, w_full);
                            ao = lerp(ao, c_ao, w_full);
                            decal_mask = decal_mask.max(w_full);
                        }
                    }
                    PreparedShape::Plaza {
                        center,
                        half_extents,
                        cos_yaw,
                        sin_yaw,
                        feather,
                    } => {
                        let dx_p = wx - center[0];
                        let dz_p = wz - center[1];
                        let lx = dx_p * cos_yaw + dz_p * sin_yaw;
                        let lz = -dx_p * sin_yaw + dz_p * cos_yaw;
                        let qx = lx.abs() - half_extents[0];
                        let qz = lz.abs() - half_extents[1];
                        let box_d = qx.max(0.0).hypot(qz.max(0.0)) + qx.max(qz).min(0.0);
                        if box_d < *feather {
                            let w_total =
                                (1.0 - smoothstep(0.0, (*feather).max(0.05), box_d)) * d.opacity;
                            let border = smoothstep(-1.6, -0.15, box_d);
                            let mut p_col = lerp_rgb(d.albedo, d.edge_albedo, border);
                            let mut p_nx = 0.0_f32;
                            let mut p_nz = 0.0_f32;
                            let mut p_ao = 0.96_f32;
                            if d.detail_scale > 0.01 {
                                let gx = (lx * d.detail_scale).fract();
                                let gz = (lz * d.detail_scale).fract();
                                let ux = if gx < 0.0 { gx + 1.0 } else { gx };
                                let uz = if gz < 0.0 { gz + 1.0 } else { gz };
                                let seam_x =
                                    smoothstep(0.0, 0.08, ux) * (1.0 - smoothstep(0.92, 1.0, ux));
                                let seam_z =
                                    smoothstep(0.0, 0.08, uz) * (1.0 - smoothstep(0.92, 1.0, uz));
                                let tile_mask = seam_x * seam_z;
                                let stone_var = lerp(0.90, 1.08, micro_v);
                                let f = lerp(0.64, 1.02, tile_mask) * stone_var;
                                p_col = [p_col[0] * f, p_col[1] * f, p_col[2] * f];
                                p_ao = lerp(0.72, 1.0, tile_mask);
                                let b_lx = (0.5 - ux) * (1.0 - seam_x) * 1.3 * d.normal_strength;
                                let b_lz = (0.5 - uz) * (1.0 - seam_z) * 1.3 * d.normal_strength;
                                p_nx = b_lx * cos_yaw - b_lz * sin_yaw;
                                p_nz = b_lx * sin_yaw + b_lz * cos_yaw;
                            }
                            albedo = lerp_rgb(albedo, p_col, w_total);
                            roughness = lerp(roughness, d.roughness, w_total);
                            dnx = lerp(dnx, p_nx, w_total);
                            dnz = lerp(dnz, p_nz, w_total);
                            ao = lerp(ao, p_ao, w_total);
                            decal_mask = decal_mask.max(w_total);
                        }
                    }
                }
            }

            let dst = row_base + dx * 4;
            albedo_out[dst] = linear_to_srgb_u8(&tables.srgb_lut, albedo[0]);
            albedo_out[dst + 1] = linear_to_srgb_u8(&tables.srgb_lut, albedo[1]);
            albedo_out[dst + 2] = linear_to_srgb_u8(&tables.srgb_lut, albedo[2]);
            albedo_out[dst + 3] = unorm_u8(roughness);

            normal_out[dst] = snorm_u8(dnx);
            normal_out[dst + 1] = snorm_u8(dnz);
            normal_out[dst + 2] = unorm_u8(decal_mask);
            normal_out[dst + 3] = unorm_u8(ao);
        }
    }
}
