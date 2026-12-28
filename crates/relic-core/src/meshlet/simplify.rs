//! Garland–Heckbert Quadric Error Metric (QEM) interior edge-collapse simplifier with strict
//! boundary locking, manifold link-condition preservation, and normal-flip rejection.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use glam::{DVec3, Vec2, Vec3};

use crate::geometry::Vertex;

use super::cluster::{pos_key, vertex_key};

/// Result of simplifying the interior of a cluster group while keeping all boundary vertices
/// bit-identical.
#[derive(Clone, Debug)]
pub(super) struct SimplifiedGroup {
    pub vertices: Vec<Vertex>,
    pub tris: Vec<[u32; 3]>,
    /// World/local-space geometric approximation error introduced by this simplification step.
    pub error: f32,
}

/// Symmetric `4×4` Garland–Heckbert error quadric stored as 10 `f64` upper-triangular entries:
/// `[a2, ab, ac, ad, b2, bc, bd, c2, cd, d2]`.
#[derive(Clone, Copy, Debug, Default)]
struct Quadric {
    m: [f64; 10],
    weight: f64,
}

impl Quadric {
    #[inline]
    fn from_plane(n: DVec3, d: f64, w: f64) -> Self {
        let (a, b, c) = (n.x, n.y, n.z);
        Self {
            m: [
                w * a * a,
                w * a * b,
                w * a * c,
                w * a * d,
                w * b * b,
                w * b * c,
                w * b * d,
                w * c * c,
                w * c * d,
                w * d * d,
            ],
            weight: w,
        }
    }

    #[inline]
    fn add_assign(&mut self, rhs: &Self) {
        for (dst, &src) in self.m.iter_mut().zip(&rhs.m) {
            *dst += src;
        }
        self.weight += rhs.weight;
    }

    /// Evaluates `(p, 1) * Q * (p, 1)^T >= 0.0`.
    #[inline]
    fn evaluate(&self, p: DVec3) -> f64 {
        let [a2, ab, ac, ad, b2, bc, bd, c2, cd, d2] = self.m;
        let val = a2 * p.x * p.x
            + 2.0 * ab * p.x * p.y
            + 2.0 * ac * p.x * p.z
            + 2.0 * ad * p.x
            + b2 * p.y * p.y
            + 2.0 * bc * p.y * p.z
            + 2.0 * bd * p.y
            + c2 * p.z * p.z
            + 2.0 * cd * p.z
            + d2;
        val.max(0.0)
    }

    /// Solves the `3×3` linear system for the optimal minimizer `p`, returning `None` when the
    /// quadric is nearly singular (coplanar / collinear neighborhood).
    fn solve_optimal(&self) -> Option<DVec3> {
        let [a00, a01, a02, b0, a11, a12, b1, a22, b2, _] = self.m;
        let trace = (a00 + a11 + a22).abs();
        if trace <= 1e-18 {
            return None;
        }
        let c00 = a11 * a22 - a12 * a12;
        let c01 = a02 * a12 - a01 * a22;
        let c02 = a01 * a12 - a02 * a11;
        let det = a00 * c00 + a01 * c01 + a02 * c02;
        let min_det = 1e-9 * trace * trace * trace;
        if !det.is_finite() || det.abs() <= min_det {
            return None;
        }
        let c11 = a00 * a22 - a02 * a02;
        let c12 = a01 * a02 - a00 * a12;
        let c22 = a00 * a11 - a01 * a01;

        let inv_det = 1.0 / det;
        let rx = -(c00 * b0 + c01 * b1 + c02 * b2) * inv_det;
        let ry = -(c01 * b0 + c11 * b1 + c12 * b2) * inv_det;
        let rz = -(c02 * b0 + c12 * b1 + c22 * b2) * inv_det;
        if rx.is_finite() && ry.is_finite() && rz.is_finite() {
            Some(DVec3::new(rx, ry, rz))
        } else {
            None
        }
    }
}

#[derive(Clone, Copy)]
struct CollapseCandidate {
    cost_bits: u64,
    from: u32,
    to: u32,
    rev_from: u32,
    rev_to: u32,
    target: Vertex,
    linear_err: f32,
}

impl PartialEq for CollapseCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cost_bits == other.cost_bits && self.from == other.from && self.to == other.to
    }
}

impl Eq for CollapseCandidate {}

impl PartialOrd for CollapseCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CollapseCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap: reverse ordering on `(cost_bits, from, to)` for 100% determinism.
        other
            .cost_bits
            .cmp(&self.cost_bits)
            .then_with(|| other.from.cmp(&self.from))
            .then_with(|| other.to.cmp(&self.to))
    }
}

/// Simplifies `group_tris` down toward `target_tris` while locking every vertex whose canonical 3D
/// position has `outside_locked[pos_id] == true`, lies on a local boundary/non-manifold edge, or
/// sits on a UV/normal attribute seam.
pub(super) fn simplify_group_interior(
    global_verts: &[Vertex],
    pos_ids: &[u32],
    outside_locked: &[bool],
    group_tris: &[[u32; 3]],
    target_tris: usize,
) -> SimplifiedGroup {
    if group_tris.len() <= target_tris || group_tris.len() < 2 {
        return materialize_unchanged(global_verts, group_tris);
    }

    // 1. Deduplicate identical `(pos, normal, uv)` vertices within the group and detect seam `pos_id`s.
    let mut vkey_to_local: HashMap<[u32; 8], u32> = HashMap::with_capacity(group_tris.len() * 2);
    let mut pkey_first_local: HashMap<[u32; 3], u32> = HashMap::with_capacity(group_tris.len() * 2);
    let mut verts: Vec<Vertex> = Vec::with_capacity(group_tris.len());
    let mut locked: Vec<bool> = Vec::with_capacity(group_tris.len());
    let mut tris: Vec<[u32; 3]> = Vec::with_capacity(group_tris.len());

    for &[g0, g1, g2] in group_tris {
        let mut lt = [0_u32; 3];
        for (k, g) in [g0, g1, g2].into_iter().enumerate() {
            let v = global_verts[g as usize];
            let pid = pos_ids[g as usize] as usize;
            let is_ext_locked = outside_locked.get(pid).copied().unwrap_or(true);
            let vk = vertex_key(&v);
            let pk = pos_key(v.pos);

            let loc = if let Some(&existing) = vkey_to_local.get(&vk) {
                if is_ext_locked {
                    locked[existing as usize] = true;
                }
                existing
            } else {
                let idx = verts.len() as u32;
                verts.push(v);
                let mut is_locked = is_ext_locked;
                if let Some(&other_at_pos) = pkey_first_local.get(&pk) {
                    // Distinct attributes at identical 3D position: lock both sides of the seam.
                    locked[other_at_pos as usize] = true;
                    is_locked = true;
                } else {
                    pkey_first_local.insert(pk, idx);
                }
                locked.push(is_locked);
                vkey_to_local.insert(vk, idx);
                idx
            };
            lt[k] = loc;
        }
        if lt[0] != lt[1] && lt[1] != lt[2] && lt[2] != lt[0] {
            tris.push(lt);
        }
    }

    if tris.len() <= target_tris {
        return SimplifiedGroup {
            vertices: verts,
            tris,
            error: 0.0,
        };
    }

    // 2. Lock every local boundary or non-manifold edge endpoint: an undirected edge `(min, max)`
    //    is strictly interior manifold iff it has exactly 1 `(min -> max)` and 1 `(max -> min)`.
    let mut half_edge_counts: HashMap<(u32, u32), (u16, u16)> =
        HashMap::with_capacity(tris.len() * 2);
    for &[a, b, c] in &tris {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            let entry = half_edge_counts.entry(key).or_insert((0, 0));
            if u < v {
                entry.0 = entry.0.saturating_add(1);
            } else {
                entry.1 = entry.1.saturating_add(1);
            }
        }
    }
    for (&(u, v), &counts) in &half_edge_counts {
        if counts != (1, 1) {
            locked[u as usize] = true;
            locked[v as usize] = true;
        }
    }

    if locked.iter().all(|&l| l) {
        return SimplifiedGroup {
            vertices: verts,
            tris,
            error: 0.0,
        };
    }

    // 3. Initialize area-weighted Garland–Heckbert quadrics + vertex-to-triangle adjacency.
    let v_count = verts.len();
    let mut quadrics = vec![Quadric::default(); v_count];
    let mut vert_tris: Vec<Vec<u32>> = vec![Vec::new(); v_count];
    let mut tri_alive = vec![true; tris.len()];

    for (ti, &[a, b, c]) in tris.iter().enumerate() {
        let p0 = to_dvec3(verts[a as usize].pos);
        let p1 = to_dvec3(verts[b as usize].pos);
        let p2 = to_dvec3(verts[c as usize].pos);
        let cross = (p1 - p0).cross(p2 - p0);
        let double_area = cross.length();
        if double_area > 1e-14 {
            let n = cross / double_area;
            let area = 0.5 * double_area;
            let d = -n.dot(p0);
            let q = Quadric::from_plane(n, d, area);
            quadrics[a as usize].add_assign(&q);
            quadrics[b as usize].add_assign(&q);
            quadrics[c as usize].add_assign(&q);

            // Light perpendicular edge-plane regularization keeps coplanar grids well-shaped.
            let reg_w = area * 1e-3;
            for (ea, eb) in [(p0, p1), (p1, p2), (p2, p0)] {
                let edge_dir = eb - ea;
                let en = edge_dir.cross(n);
                let en_len = en.length();
                if en_len > 1e-12 {
                    let un = en / en_len;
                    let rq = Quadric::from_plane(un, -un.dot(ea), reg_w);
                    quadrics[a as usize].add_assign(&rq);
                    quadrics[b as usize].add_assign(&rq);
                    quadrics[c as usize].add_assign(&rq);
                }
            }
        }
        let ti_u32 = ti as u32;
        vert_tris[a as usize].push(ti_u32);
        vert_tris[b as usize].push(ti_u32);
        vert_tris[c as usize].push(ti_u32);
    }

    let mut vert_alive = vec![true; v_count];
    let mut vert_rev = vec![0_u32; v_count];
    let mut heap = BinaryHeap::with_capacity(half_edge_counts.len());

    for &(u, v) in half_edge_counts.keys() {
        if let Some(cand) = evaluate_edge_candidate(u, v, &verts, &locked, &quadrics, &vert_rev) {
            heap.push(cand);
        }
    }

    let mut active_tris = tris.len();
    let mut max_linear_err = 0.0_f32;
    let mut neighbors_u = Vec::with_capacity(24);
    let mut neighbors_v = Vec::with_capacity(24);

    while active_tris > target_tris {
        let Some(cand) = heap.pop() else {
            break;
        };
        let u = cand.from as usize;
        let v = cand.to as usize;
        if !vert_alive[u]
            || !vert_alive[v]
            || u == v
            || locked[u]
            || vert_rev[u] != cand.rev_from
            || vert_rev[v] != cand.rev_to
        {
            continue;
        }

        // Verify topological link condition: every common vertex neighbor `w` of `u` and `v`
        // MUST form an active triangle `{u, v, w}` so collapsing `(u -> v)` never pinches or folds.
        collect_vertex_neighbors(
            cand.from,
            &vert_tris[u],
            &tris,
            &tri_alive,
            &mut neighbors_u,
        );
        if !neighbors_u.contains(&cand.to) {
            continue;
        }
        collect_vertex_neighbors(cand.to, &vert_tris[v], &tris, &tri_alive, &mut neighbors_v);

        let mut shared_tris_count = 0_usize;
        let mut link_ok = true;
        for &ti_u32 in &vert_tris[u] {
            let ti = ti_u32 as usize;
            if !tri_alive[ti] {
                continue;
            }
            let t = tris[ti];
            if t.contains(&cand.to) {
                shared_tris_count += 1;
            }
        }
        if shared_tris_count != 2 {
            // Interior edge in a manifold patch must share 2 triangles.
            continue;
        }
        for &w in &neighbors_u {
            if w != cand.to && neighbors_v.contains(&w) {
                let forms_tri = vert_tris[u].iter().any(|&ti_u32| {
                    let ti = ti_u32 as usize;
                    tri_alive[ti] && tris[ti].contains(&cand.to) && tris[ti].contains(&w)
                });
                if !forms_tri {
                    link_ok = false;
                    break;
                }
            }
        }
        if !link_ok {
            continue;
        }

        // Verify no surviving incident triangle flips normal or degenerates into a sliver.
        let new_pos = Vec3::from(cand.target.pos);
        if !check_no_normal_flip(
            cand.from,
            cand.to,
            new_pos,
            &vert_tris[u],
            &verts,
            &tris,
            &tri_alive,
        ) {
            continue;
        }
        if !locked[v]
            && !check_no_normal_flip(
                cand.to,
                cand.from,
                new_pos,
                &vert_tris[v],
                &verts,
                &tris,
                &tri_alive,
            )
        {
            continue;
        }

        // Commit collapse `u -> v`. Note: when `locked[v]` is true, `cand.target == verts[v]`,
        // leaving `verts[v]` bit-identical!
        if !locked[v] {
            verts[v] = cand.target;
        }
        let q_u = quadrics[u];
        quadrics[v].add_assign(&q_u);
        vert_alive[u] = false;
        vert_rev[u] = vert_rev[u].wrapping_add(1);
        vert_rev[v] = vert_rev[v].wrapping_add(1);
        max_linear_err = max_linear_err.max(cand.linear_err);

        let u_inc = std::mem::take(&mut vert_tris[u]);
        for ti_u32 in u_inc {
            let ti = ti_u32 as usize;
            if !tri_alive[ti] {
                continue;
            }
            if tris[ti].contains(&cand.to) {
                tri_alive[ti] = false;
                active_tris -= 1;
            } else {
                for corner in &mut tris[ti] {
                    if *corner == cand.from {
                        *corner = cand.to;
                    }
                }
                vert_tris[v].push(ti_u32);
            }
        }
        // Compact dead triangle refs on `v`.
        vert_tris[v].retain(|&ti_u32| tri_alive[ti_u32 as usize]);

        // Re-queue edges incident to `v`.
        collect_vertex_neighbors(cand.to, &vert_tris[v], &tris, &tri_alive, &mut neighbors_v);
        for &nb in &neighbors_v {
            if let Some(next_cand) =
                evaluate_edge_candidate(cand.to, nb, &verts, &locked, &quadrics, &vert_rev)
            {
                heap.push(next_cand);
            }
        }
    }

    // Compact surviving vertices and triangles.
    let mut remap = vec![u32::MAX; v_count];
    let mut out_verts = Vec::with_capacity(v_count);
    let mut out_tris = Vec::with_capacity(active_tris);
    for (ti, &t) in tris.iter().enumerate() {
        if !tri_alive[ti] {
            continue;
        }
        let mut nt = [0_u32; 3];
        for (k, old_v) in t.into_iter().enumerate() {
            let oi = old_v as usize;
            let mut mapped = remap[oi];
            if mapped == u32::MAX {
                mapped = out_verts.len() as u32;
                remap[oi] = mapped;
                out_verts.push(verts[oi]);
            }
            nt[k] = mapped;
        }
        if nt[0] != nt[1] && nt[1] != nt[2] && nt[2] != nt[0] {
            out_tris.push(nt);
        }
    }

    SimplifiedGroup {
        vertices: out_verts,
        tris: out_tris,
        error: max_linear_err,
    }
}

#[inline]
fn to_dvec3(p: [f32; 3]) -> DVec3 {
    DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2]))
}

fn materialize_unchanged(global_verts: &[Vertex], group_tris: &[[u32; 3]]) -> SimplifiedGroup {
    let mut map: HashMap<u32, u32> = HashMap::with_capacity(group_tris.len() * 2);
    let mut vertices = Vec::with_capacity(group_tris.len());
    let mut tris = Vec::with_capacity(group_tris.len());
    for &[a, b, c] in group_tris {
        let mut map_v = |g: u32| -> u32 {
            *map.entry(g).or_insert_with(|| {
                let idx = vertices.len() as u32;
                vertices.push(global_verts[g as usize]);
                idx
            })
        };
        let na = map_v(a);
        let nb = map_v(b);
        let nc = map_v(c);
        if na != nb && nb != nc && nc != na {
            tris.push([na, nb, nc]);
        }
    }
    SimplifiedGroup {
        vertices,
        tris,
        error: 0.0,
    }
}

fn evaluate_edge_candidate(
    a: u32,
    b: u32,
    verts: &[Vertex],
    locked: &[bool],
    quadrics: &[Quadric],
    vert_rev: &[u32],
) -> Option<CollapseCandidate> {
    let la = locked[a as usize];
    let lb = locked[b as usize];
    if la && lb {
        return None;
    }

    let (from, to) = if la {
        // `a` is locked, `b` is unlocked: collapse `b -> a` keeping `a` untouched.
        (b, a)
    } else if lb {
        // `b` is locked, `a` is unlocked: collapse `a -> b` keeping `b` untouched.
        (a, b)
    } else if a < b {
        (a, b)
    } else {
        (b, a)
    };

    let vf = verts[from as usize];
    let vt = verts[to as usize];
    let pf = to_dvec3(vf.pos);
    let pt = to_dvec3(vt.pos);

    let mut q = quadrics[from as usize];
    q.add_assign(&quadrics[to as usize]);

    let (best_p, best_q_cost, t_interp) = if locked[to as usize] {
        (pt, q.evaluate(pt), 1.0_f32)
    } else {
        let mid = (pf + pt) * 0.5;
        let mut best_p = mid;
        let mut best_c = q.evaluate(mid);
        let mut best_t = 0.5_f32;

        for (cand_p, cand_t) in [(pf, 0.0_f32), (pt, 1.0_f32)] {
            let c = q.evaluate(cand_p);
            if c < best_c {
                best_c = c;
                best_p = cand_p;
                best_t = cand_t;
            }
        }
        if let Some(opt_p) = q.solve_optimal() {
            let seg = pt - pf;
            let seg_len_sq = seg.length_squared();
            // Accept analytic optimum only when it stays within the local edge neighborhood.
            if seg_len_sq > 1e-16 && opt_p.distance_squared(mid) <= seg_len_sq * 1.25 {
                let c = q.evaluate(opt_p);
                if c < best_c {
                    best_c = c;
                    best_p = opt_p;
                    best_t = ((opt_p - pf).dot(seg) / seg_len_sq).clamp(0.0, 1.0) as f32;
                }
            }
        }
        (best_p, best_c, best_t)
    };

    let target = if locked[to as usize] {
        vt
    } else {
        let n = Vec3::from(vf.normal)
            .lerp(Vec3::from(vt.normal), t_interp)
            .normalize_or(Vec3::Y);
        let uv = Vec2::from(vf.uv).lerp(Vec2::from(vt.uv), t_interp);
        Vertex::new(
            [best_p.x as f32, best_p.y as f32, best_p.z as f32],
            n.to_array(),
            uv.to_array(),
        )
    };

    let edge_len = pf.distance(pt);
    let q_norm = if q.weight > 1e-14 {
        (best_q_cost / q.weight).sqrt()
    } else {
        0.0
    };
    let disp = pf.distance(best_p).min(edge_len);
    let linear_err = q_norm.max(disp * 0.35) as f32;
    // Combine QEM surface error with a gentle edge-length regularizer so tiny edges collapse first.
    let total_cost = best_q_cost + (edge_len * edge_len) * q.weight.max(1e-8) * 1e-4;
    if !total_cost.is_finite() {
        return None;
    }

    Some(CollapseCandidate {
        cost_bits: total_cost.max(0.0).to_bits(),
        from,
        to,
        rev_from: vert_rev[from as usize],
        rev_to: vert_rev[to as usize],
        target,
        linear_err,
    })
}

fn collect_vertex_neighbors(
    center: u32,
    inc_tris: &[u32],
    tris: &[[u32; 3]],
    tri_alive: &[bool],
    out: &mut Vec<u32>,
) {
    out.clear();
    for &ti_u32 in inc_tris {
        let ti = ti_u32 as usize;
        if !tri_alive[ti] {
            continue;
        }
        for v in tris[ti] {
            if v != center && !out.contains(&v) {
                out.push(v);
            }
        }
    }
}

fn check_no_normal_flip(
    moving_v: u32,
    other_v: u32,
    new_pos: Vec3,
    inc_tris: &[u32],
    verts: &[Vertex],
    tris: &[[u32; 3]],
    tri_alive: &[bool],
) -> bool {
    for &ti_u32 in inc_tris {
        let ti = ti_u32 as usize;
        if !tri_alive[ti] {
            continue;
        }
        let t = tris[ti];
        if t.contains(&other_v) {
            continue;
        }
        let p0_old = Vec3::from(verts[t[0] as usize].pos);
        let p1_old = Vec3::from(verts[t[1] as usize].pos);
        let p2_old = Vec3::from(verts[t[2] as usize].pos);
        let n_old = (p1_old - p0_old).cross(p2_old - p0_old);
        let old_len2 = n_old.length_squared();
        if old_len2 <= 1e-20 {
            continue;
        }

        let p0 = if t[0] == moving_v { new_pos } else { p0_old };
        let p1 = if t[1] == moving_v { new_pos } else { p1_old };
        let p2 = if t[2] == moving_v { new_pos } else { p2_old };
        let n_new = (p1 - p0).cross(p2 - p0);
        let new_len2 = n_new.length_squared();
        if new_len2 <= 1e-18 {
            return false;
        }

        let cos_angle = n_old.dot(n_new) / (old_len2 * new_len2).sqrt();
        if cos_angle < 0.25 {
            return false;
        }

        // Compactness check: `4 * sqrt(3) * area / sum_edge_sq >= 0.04` rejects needle slivers.
        let sum_edge_sq =
            p0.distance_squared(p1) + p1.distance_squared(p2) + p2.distance_squared(p0);
        let area2 = new_len2.sqrt();
        if sum_edge_sq > 1e-16 && (3.464_101_6 * area2) / sum_edge_sq < 0.04 {
            return false;
        }
    }
    true
}
