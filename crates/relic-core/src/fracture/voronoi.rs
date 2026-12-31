//! Deterministic 3D Voronoi site generation, nearest-neighbor cell clipping, and reciprocal
//! [`FractureBond`] extraction.

use std::collections::BTreeMap;

use glam::{DVec3, Vec3};

use super::clip::{ClipPolyhedron, ContactPatch};
use super::polyhedron::ConvexPolyhedron;
use super::{FractureBond, FractureConfig, FracturePattern, FractureShard};
use crate::math::hash;
use crate::raycast::Aabb;

#[derive(Clone, Copy)]
struct HalfSpace {
    normal: DVec3,
    offset: f64,
}

fn polyhedron_half_spaces(poly: &ConvexPolyhedron) -> Vec<HalfSpace> {
    let mut planes = Vec::with_capacity(poly.faces.len());
    for face in &poly.faces {
        let Some(&idx0) = face.indices.first() else {
            continue;
        };
        let Some(&p0) = poly.vertices.get(idx0) else {
            continue;
        };
        let n = face.normal.as_dvec3().normalize_or(DVec3::Y);
        planes.push(HalfSpace {
            normal: n,
            offset: n.dot(p0.as_dvec3()),
        });
    }
    planes
}

#[inline]
fn is_inside_half_spaces(p: DVec3, planes: &[HalfSpace], margin: f64) -> bool {
    planes.iter().all(|h| h.normal.dot(p) - h.offset <= -margin)
}

/// Projects `p` into the interior of `planes` (`<= -margin`) by pulling toward `interior_center`
/// when outside.
fn clamp_into_polyhedron(
    p: DVec3,
    interior_center: DVec3,
    planes: &[HalfSpace],
    margin: f64,
) -> DVec3 {
    if is_inside_half_spaces(p, planes, margin) {
        return p;
    }
    let dir = p - interior_center;
    let mut t_max = 1.0_f64;
    for h in planes {
        let d_center = h.normal.dot(interior_center) - h.offset;
        let denom = h.normal.dot(dir);
        if denom > 1e-12 {
            let t_hit = ((-margin - d_center) / denom).clamp(0.0, 1.0);
            t_max = t_max.min(t_hit);
        }
    }
    interior_center + dir * t_max
}

#[inline]
fn hash_point_in_aabb(seed: u32, sample_idx: i32, min: DVec3, span: DVec3) -> DVec3 {
    let s = (seed & 0x0000_ffff) as i32;
    let s_hi = ((seed >> 16) & 0x0000_ffff) as i32;
    let base = sample_idx.wrapping_mul(7).wrapping_add(s.wrapping_mul(31));
    let ch = s_hi.wrapping_mul(17);
    let rx = f64::from(hash(base, ch + 1));
    let ry = f64::from(hash(base + 1, ch + 2));
    let rz = f64::from(hash(base + 2, ch + 3));
    min + DVec3::new(rx, ry, rz) * span
}

/// Samples `count` distinct, well-spaced deterministic 3D Voronoi sites inside `poly`, optionally
/// concentrating sites around `config.impact_point`.
fn generate_voronoi_sites(
    poly: &ConvexPolyhedron,
    bounds: Aabb,
    interior_center: DVec3,
    config: &FractureConfig,
) -> Vec<DVec3> {
    let count = config.shard_count.max(1);
    if count == 1 {
        return vec![interior_center];
    }

    let planes = polyhedron_half_spaces(poly);
    let min_d = bounds.min.as_dvec3();
    let span = (bounds.max - bounds.min).as_dvec3().max(DVec3::splat(1e-4));
    let min_extent = span.min_element();
    let margin = (0.03 * min_extent).min(0.01 * span.max_element());
    let min_sep = 1e-3 * min_extent;
    let min_sep_sq = min_sep * min_sep;

    let impact_focus = config
        .impact_point
        .filter(|p| p.is_finite())
        .map(|p| clamp_into_polyhedron(p.as_dvec3(), interior_center, &planes, margin));
    let conc = if config.impact_concentration.is_finite() {
        f64::from(config.impact_concentration.clamp(0.0, 1.0))
    } else {
        0.0
    };

    let mut sites: Vec<DVec3> = Vec::with_capacity(count);
    let mut cursor = 0_i32;

    for idx in 0..count {
        // Mitchell's best-candidate (`k = 3`) over uniform interior points for blue-noise Voronoi spacing.
        let mut best_candidate: Option<(f64, DVec3)> = None;
        for _cand in 0..3 {
            let mut found = None;
            for _try_idx in 0..48 {
                cursor = cursor.wrapping_add(1);
                let p = hash_point_in_aabb(config.seed, cursor, min_d, span);
                if is_inside_half_spaces(p, &planes, margin) {
                    found = Some(p);
                    break;
                }
            }
            let raw = found.unwrap_or_else(|| {
                // Guaranteed interior convex combination fallback for very thin convex shapes.
                cursor = cursor.wrapping_add(1);
                let v_idx = (cursor.unsigned_abs() as usize) % poly.vertices.len();
                let t = 0.15 + 0.70 * f64::from(hash(cursor, (config.seed & 0x7fff) as i32));
                interior_center.lerp(poly.vertices[v_idx].as_dvec3(), t)
            });

            // Apply optional smooth radial attraction toward `impact_focus` for low indices.
            let candidate = if let Some(focus) = impact_focus
                && conc > 0.0
            {
                let frac = (idx as f64) / (count as f64);
                let pull = (conc * 0.88 * (1.0 - frac).powf(1.35)).clamp(0.0, 0.92);
                raw.lerp(focus, pull)
            } else {
                raw
            };

            let nearest_sq = sites
                .iter()
                .map(|&s| (s - candidate).length_squared())
                .fold(f64::INFINITY, f64::min);
            if nearest_sq >= min_sep_sq
                && best_candidate.is_none_or(|(best_d2, _)| nearest_sq > best_d2)
            {
                best_candidate = Some((nearest_sq, candidate));
            }
        }

        let chosen = if let Some((_, p)) = best_candidate {
            p
        } else {
            // Deterministic spiral nudge around `interior_center` if sites are tightly packed.
            let angle = (idx as f64) * 2.399_963_23;
            let z = -0.7 + 1.4 * ((idx as f64 + 0.5) / (count as f64));
            let r = (1.0 - z * z).max(0.0).sqrt();
            let offset = DVec3::new(r * angle.cos(), z, r * angle.sin()) * (0.25 * min_extent);
            clamp_into_polyhedron(interior_center + offset, interior_center, &planes, margin)
        };
        sites.push(chosen);
    }

    sites
}

pub(super) fn fracture_polyhedron(
    poly: &ConvexPolyhedron,
    config: &FractureConfig,
) -> FracturePattern {
    let Some(bounds) = poly.local_aabb() else {
        return FracturePattern {
            shards: Vec::new(),
            bonds: Vec::new(),
            bounds: Aabb::new(Vec3::ZERO, Vec3::ZERO),
            original_volume: 0.0,
        };
    };
    let (original_volume, poly_com) = poly.volume_and_centroid();
    if original_volume <= 0.0 || poly.faces.len() < 4 || poly.vertices.len() < 4 {
        return FracturePattern {
            shards: Vec::new(),
            bonds: Vec::new(),
            bounds,
            original_volume: 0.0,
        };
    }

    let sites = generate_voronoi_sites(poly, bounds, poly_com.as_dvec3(), config);
    let site_count = sites.len();
    let base_clip = ClipPolyhedron::from_convex(poly);
    let uv_scale = if config.interior_uv_scale.is_finite() && config.interior_uv_scale > 0.0 {
        config.interior_uv_scale
    } else {
        1.0
    };

    let mut raw_shards: Vec<Option<(FractureShard, Vec<ContactPatch>)>> =
        Vec::with_capacity(site_count);
    let mut neighbors: Vec<(f64, usize)> = Vec::with_capacity(site_count.saturating_sub(1));

    for (i, &site_i) in sites.iter().enumerate() {
        let mut cell = base_clip.clone();
        neighbors.clear();
        for (j, &site_j) in sites.iter().enumerate() {
            if j != i {
                neighbors.push(((site_j - site_i).length_squared(), j));
            }
        }
        neighbors.sort_by(|a, b| a.0.total_cmp(&b.0));

        for &(dist_sq, j) in &neighbors {
            if cell.is_empty() {
                break;
            }
            let dist = dist_sq.sqrt();
            if dist <= 1e-12 {
                continue;
            }
            // Early exit: if the bisector plane `0.5 * dist` lies strictly beyond the cell's
            // furthest vertex from `site_i`, neither `j` nor any more distant site can clip `cell`.
            let max_r = cell.max_radius_sq_from(site_i).sqrt();
            if 0.5 * dist > max_r + 1e-7 {
                break;
            }
            let site_j = sites[j];
            let normal = (site_j - site_i) / dist;
            let midpoint = 0.5 * (site_i + site_j);
            let offset = normal.dot(midpoint);
            cell.clip_half_space(normal, offset, j, uv_scale);
        }

        raw_shards.push(cell.into_shard_and_contacts(uv_scale));
    }

    // Compact valid shards and remap site indices -> final shard indices (`0..shards.len()`).
    let mut site_to_shard: Vec<Option<usize>> = vec![None; site_count];
    let mut shards: Vec<FractureShard> = Vec::with_capacity(site_count);
    let mut shard_contacts: Vec<(usize, Vec<ContactPatch>)> = Vec::with_capacity(site_count);

    for (site_idx, entry) in raw_shards.into_iter().enumerate() {
        if let Some((shard, contacts)) = entry {
            let new_idx = shards.len();
            site_to_shard[site_idx] = Some(new_idx);
            shards.push(shard);
            shard_contacts.push((new_idx, contacts));
        }
    }

    // Assemble symmetric structural bonds sorted by `(shard_a, shard_b)`.
    // Accumulate `(area_sum, centroid_sum, normal_a_to_b_sum, count)` for both sides `(a->b)` and `(b->a)`.
    let mut pair_accum: BTreeMap<(usize, usize), (f64, DVec3, DVec3, u32)> = BTreeMap::new();
    for (shard_idx, contacts) in shard_contacts {
        for patch in contacts {
            let Some(other_idx) = site_to_shard.get(patch.neighbor_shard).copied().flatten() else {
                continue;
            };
            if shard_idx == other_idx {
                continue;
            }
            let (key, oriented_normal) = if shard_idx < other_idx {
                ((shard_idx, other_idx), patch.normal)
            } else {
                ((other_idx, shard_idx), -patch.normal)
            };
            let slot = pair_accum
                .entry(key)
                .or_insert((0.0, DVec3::ZERO, DVec3::ZERO, 0));
            slot.0 += patch.area;
            slot.1 += patch.centroid;
            slot.2 += oriented_normal;
            slot.3 += 1;
        }
    }

    let mut bonds = Vec::with_capacity(pair_accum.len());
    for ((shard_a, shard_b), (area_sum, centroid_sum, normal_sum, count)) in pair_accum {
        if count == 0 {
            continue;
        }
        let inv = 1.0 / f64::from(count);
        let contact_area = (area_sum * inv) as f32;
        if contact_area <= 1e-7 {
            continue;
        }
        let centroid = (centroid_sum * inv).as_vec3();
        let fallback_dir =
            (shards[shard_b].centroid - shards[shard_a].centroid).normalize_or(Vec3::X);
        let normal = normal_sum.as_vec3().normalize_or(fallback_dir);
        bonds.push(FractureBond {
            shard_a,
            shard_b,
            contact_area,
            centroid,
            normal,
        });
    }

    FracturePattern {
        shards,
        bonds,
        bounds,
        original_volume,
    }
}
