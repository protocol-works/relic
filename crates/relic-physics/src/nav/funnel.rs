//! Simple Stupid Funnel Algorithm (SSFA) corridor string-pulling with boundary-vertex agent
//! clearance and 3D Ramer–Douglas–Peucker slope-crease height draping.

use glam::{Vec2, Vec3};

use super::mesh::{NavMesh, NavPolyId};
use super::path::NavWaypointKind;

const HEIGHT_CREASE_TOL: f32 = 1e-3;

#[derive(Clone, Copy, Debug)]
struct PortalEdge {
    /// Inset left endpoint (viewed from `poly_k` exiting into `poly_{k+1}`).
    left: Vec3,
    /// Inset right endpoint (viewed from `poly_k` exiting into `poly_{k+1}`).
    right: Vec3,
    /// Un-inset full-width left vertex for exact 3D height interpolation.
    raw_left: Vec3,
    /// Un-inset full-width right vertex for exact 3D height interpolation.
    raw_right: Vec3,
}

pub(crate) fn append_surface_span(
    navmesh: &NavMesh,
    corridor: &[NavPolyId],
    span_start: Vec3,
    span_end: Vec3,
    agent_radius: f32,
    out_waypoints: &mut Vec<Vec3>,
    out_kinds: &mut Vec<NavWaypointKind>,
    out_polygons: &mut Vec<NavPolyId>,
) {
    for &p in corridor {
        if out_polygons.last().copied() != Some(p) {
            out_polygons.push(p);
        }
    }

    let portals = extract_corridor_portals(navmesh, corridor, agent_radius);
    let corners = funnel_string_pull(span_start, &portals, span_end);
    let draped = drape_height_creases(&corners, &portals);

    for (idx, pt) in draped.into_iter().enumerate() {
        if idx == 0
            && let Some(&prev) = out_waypoints.last()
            && prev.distance_squared(pt) <= 1e-10
        {
            continue;
        }
        out_waypoints.push(pt);
        out_kinds.push(NavWaypointKind::Surface);
    }
}

fn extract_corridor_portals(
    navmesh: &NavMesh,
    corridor: &[NavPolyId],
    agent_radius: f32,
) -> Vec<PortalEdge> {
    if corridor.len() < 2 {
        return Vec::new();
    }
    let mut portals = Vec::with_capacity(corridor.len() - 1);
    for pair in corridor.windows(2) {
        let pa_id = pair[0];
        let pb_id = pair[1];
        if pa_id == pb_id {
            continue;
        }
        let Some(poly_a) = navmesh.poly(pa_id) else {
            continue;
        };
        let Some(edge_idx) = poly_a.neighbors.iter().position(|&n| n == Some(pb_id)) else {
            continue;
        };
        // In an upward-facing (`normal.y > 0`) CCW triangle `(v0, v1, v2)`, exiting across
        // directed edge `va -> vb` always places `va` on the RIGHT and `vb` on the LEFT.
        let ia = poly_a.vertices[edge_idx] as usize;
        let ib = poly_a.vertices[(edge_idx + 1) % 3] as usize;
        let raw_right = navmesh.vertices[ia];
        let raw_left = navmesh.vertices[ib];

        let mut right = raw_right;
        let mut left = raw_left;
        if agent_radius > 0.0 {
            let len = raw_right.distance(raw_left);
            if len > 1e-5 {
                let inset = agent_radius.min(len * 0.45);
                let dir = (raw_left - raw_right) / len;
                if navmesh.is_boundary_vertex.get(ia).copied().unwrap_or(false) {
                    right += dir * inset;
                }
                if navmesh.is_boundary_vertex.get(ib).copied().unwrap_or(false) {
                    left -= dir * inset;
                }
            }
        }

        portals.push(PortalEdge {
            left,
            right,
            raw_left,
            raw_right,
        });
    }
    portals
}

/// Signed 2D area (`((b - a) × (c - a)).y`) in Relic's right-handed `+Y`-up world frame:
/// positive when `c` lies to the LEFT of `a -> b`, negative when `c` lies to the RIGHT.
#[inline]
fn tri_area2_xz(a: Vec3, b: Vec3, c: Vec3) -> f32 {
    (b.z - a.z) * (c.x - a.x) - (b.x - a.x) * (c.z - a.z)
}

#[inline]
fn vequal_xz(a: Vec3, b: Vec3) -> bool {
    let dx = a.x - b.x;
    let dz = a.z - b.z;
    dx * dx + dz * dz <= 1e-10
}

/// Simple Stupid Funnel Algorithm (SSFA) returning `(waypoint, portal_cursor)` pairs where
/// `portal_cursor` is `0` for `start`, `1..=portals.len()` for `portals[cursor - 1]`, and
/// `portals.len() + 1` for `end`.
fn funnel_string_pull(start: Vec3, portals: &[PortalEdge], end: Vec3) -> Vec<(Vec3, usize)> {
    let total_portals = portals.len() + 2;
    let get_portal = |idx: usize| -> (Vec3, Vec3) {
        if idx == 0 {
            (start, start)
        } else if idx <= portals.len() {
            let p = portals[idx - 1];
            (p.left, p.right)
        } else {
            (end, end)
        }
    };

    let mut pts = Vec::with_capacity(portals.len() + 2);
    pts.push((start, 0));

    if portals.is_empty() {
        if !vequal_xz(start, end) || (start.y - end.y).abs() > 1e-5 {
            pts.push((end, 1));
        }
        return pts;
    }

    let mut apex = start;
    let mut funnel_left = start;
    let mut funnel_right = start;
    let mut left_idx = 0_usize;
    let mut right_idx = 0_usize;

    let mut i = 1_usize;
    let max_iters = total_portals.saturating_mul(4).saturating_add(8);
    let mut iters = 0_usize;

    while i < total_portals && iters < max_iters {
        iters += 1;
        let (left, right) = get_portal(i);

        // 1. Tighten right leg of the funnel (`right` is to the left of or on `apex -> funnel_right`).
        if tri_area2_xz(apex, funnel_right, right) >= 0.0 {
            if vequal_xz(apex, funnel_right) || tri_area2_xz(apex, right, funnel_left) >= 0.0 {
                funnel_right = right;
                right_idx = i;
            } else {
                if !vequal_xz(pts.last().map_or(start, |p| p.0), funnel_left) {
                    pts.push((funnel_left, left_idx));
                }
                apex = funnel_left;
                let apex_idx = left_idx;
                funnel_left = apex;
                funnel_right = apex;
                left_idx = apex_idx;
                right_idx = apex_idx;
                i = apex_idx + 1;
                continue;
            }
        }

        // 2. Tighten left leg of the funnel (`left` is to the right of or on `apex -> funnel_left`).
        if tri_area2_xz(apex, left, funnel_left) >= 0.0 {
            if vequal_xz(apex, funnel_left) || tri_area2_xz(apex, funnel_right, left) >= 0.0 {
                funnel_left = left;
                left_idx = i;
            } else {
                if !vequal_xz(pts.last().map_or(start, |p| p.0), funnel_right) {
                    pts.push((funnel_right, right_idx));
                }
                apex = funnel_right;
                let apex_idx = right_idx;
                funnel_left = apex;
                funnel_right = apex;
                left_idx = apex_idx;
                right_idx = apex_idx;
                i = apex_idx + 1;
                continue;
            }
        }

        i += 1;
    }

    let last_pt = pts.last().map_or(start, |p| p.0);
    if !vequal_xz(last_pt, end) || (last_pt.y - end.y).abs() > 1e-5 {
        pts.push((end, portals.len() + 1));
    }

    pts
}

/// Inserts minimal 3D vertical slope-crease waypoints where a horizontally straight SSFA segment
/// transitions across inclined ramp portals, keeping coplanar spans completely simplified.
fn drape_height_creases(corners: &[(Vec3, usize)], portals: &[PortalEdge]) -> Vec<Vec3> {
    let Some(&(first_pt, _)) = corners.first() else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(corners.len());
    out.push(first_pt);

    for pair in corners.windows(2) {
        let (a, idx_a) = pair[0];
        let (b, idx_b) = pair[1];
        if idx_b <= idx_a + 1 || portals.is_empty() {
            out.push(b);
            continue;
        }

        let a_xz = Vec2::new(a.x, a.z);
        let b_xz = Vec2::new(b.x, b.z);
        let ab_xz = b_xz - a_xz;
        if ab_xz.length_squared() <= 1e-10 {
            out.push(b);
            continue;
        }

        let mut profile = Vec::with_capacity(idx_b - idx_a + 1);
        profile.push(a);

        let hi = (idx_b - 1).min(portals.len());
        for p_cursor in (idx_a + 1)..=hi {
            let portal = portals[p_cursor - 1];
            let l_xz = Vec2::new(portal.raw_left.x, portal.raw_left.z);
            let r_xz = Vec2::new(portal.raw_right.x, portal.raw_right.z);
            if let Some((s, u)) = intersect_segments_2d(a_xz, b_xz, l_xz, r_xz) {
                let xz = a_xz + ab_xz * s;
                let y = portal.raw_left.y + (portal.raw_right.y - portal.raw_left.y) * u;
                let pt = Vec3::new(xz.x, y, xz.y);
                if profile
                    .last()
                    .is_none_or(|prev| prev.distance_squared(pt) > 1e-8)
                {
                    profile.push(pt);
                }
            }
        }
        if profile
            .last()
            .is_none_or(|prev| prev.distance_squared(b) > 1e-8)
        {
            profile.push(b);
        }

        simplify_rdp_3d_into(&profile, HEIGHT_CREASE_TOL, &mut out);
    }

    out
}

fn intersect_segments_2d(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2) -> Option<(f32, f32)> {
    let da = a1 - a0;
    let db = b1 - b0;
    let denom = da.x * db.y - da.y * db.x;
    if denom.abs() <= 1e-10 {
        return None;
    }
    let diff = b0 - a0;
    let s = (diff.x * db.y - diff.y * db.x) / denom;
    let u = (diff.x * da.y - diff.y * da.x) / denom;
    if (-1e-3..=1.001).contains(&s) && (-1e-3..=1.001).contains(&u) {
        Some((s.clamp(0.0, 1.0), u.clamp(0.0, 1.0)))
    } else {
        None
    }
}

fn simplify_rdp_3d_into(pts: &[Vec3], eps: f32, out: &mut Vec<Vec3>) {
    if pts.len() <= 1 {
        return;
    }
    if pts.len() == 2 {
        out.push(pts[1]);
        return;
    }
    let eps_sq = eps * eps;
    let mut keep = vec![false; pts.len()];
    keep[0] = true;
    keep[pts.len() - 1] = true;

    let mut stack = vec![(0_usize, pts.len() - 1)];
    while let Some((lo, hi)) = stack.pop() {
        if hi <= lo + 1 {
            continue;
        }
        let a = pts[lo];
        let b = pts[hi];
        let ab = b - a;
        let ab_len_sq = ab.length_squared();

        let mut max_d2 = 0.0_f32;
        let mut split_idx = lo;
        for (idx, &p) in pts.iter().enumerate().take(hi).skip(lo + 1) {
            let proj = if ab_len_sq > 1e-12 {
                a + ab * ((p - a).dot(ab) / ab_len_sq).clamp(0.0, 1.0)
            } else {
                a
            };
            let d2 = p.distance_squared(proj);
            if d2 > max_d2 {
                max_d2 = d2;
                split_idx = idx;
            }
        }
        if max_d2 > eps_sq && split_idx > lo && split_idx < hi {
            keep[split_idx] = true;
            stack.push((split_idx, hi));
            stack.push((lo, split_idx));
        }
    }

    for (idx, &pt) in pts.iter().enumerate().skip(1) {
        if keep[idx] {
            out.push(pt);
        }
    }
}
