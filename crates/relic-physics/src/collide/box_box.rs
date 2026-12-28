//! Oriented box vs oriented box (15-axis face-biased SAT + Sutherland–Hodgman 4-point manifold).

use glam::{Mat3, Quat, Vec3};

use super::primitives::closest_points_segment_segment;
use super::{
    ContactManifold, ManifoldPoints, WorldContactCandidate, clip_polygon_into, make_contact_point,
    reduce_candidates_to_manifold,
};
use crate::body::RigidBodyId;

#[derive(Clone, Copy)]
enum BoxAxisKind {
    FaceA(usize),
    FaceB(usize),
}

#[derive(Clone, Copy)]
struct ObbFrame {
    pos: Vec3,
    rot: Quat,
    axes: [Vec3; 3],
    he: [f32; 3],
}

/// Tests the 9 edge–edge cross-product separating axes, returning `Err(())` if separated or
/// `Ok(Some((ei, ej, axis, overlap)))` when a non-separating edge axis exists.
fn find_best_box_edge_axis(
    axes_a: &[Vec3; 3],
    axes_b: &[Vec3; 3],
    he_a_arr: &[f32; 3],
    he_b_arr: &[f32; 3],
    abs_r: &[Vec3; 3],
    t_world: Vec3,
    best_face_overlap: f32,
) -> Result<Option<(usize, usize, Vec3, f32)>, ()> {
    let face_win_limit = (best_face_overlap - 0.002) * (1.0 / 1.05);
    let mut best_edge_overlap = f32::INFINITY;
    let mut best_edge_pair: Option<(usize, usize, Vec3)> = None;

    for (i, &ax_a) in axes_a.iter().enumerate() {
        let i1 = (i + 1) % 3;
        let i2 = (i + 2) % 3;
        for (j, &ax_b) in axes_b.iter().enumerate() {
            let cross = ax_a.cross(ax_b);
            let len_sq = cross.length_squared();
            if len_sq < 1e-5 {
                // Parallel edges are already separated/measured by face axes.
                continue;
            }
            let j1 = (j + 1) % 3;
            let j2 = (j + 2) % 3;
            let proj_u = he_a_arr[i1] * abs_r[i2][j]
                + he_a_arr[i2] * abs_r[i1][j]
                + he_b_arr[j1] * abs_r[i][j2]
                + he_b_arr[j2] * abs_r[i][j1];
            let dist_u = t_world.dot(cross).abs();
            let slack = proj_u * 1e-4 + 1e-6;
            if dist_u > proj_u + slack {
                return Err(());
            }
            if dist_u + slack < proj_u {
                let thresh = best_edge_overlap.min(face_win_limit);
                if thresh <= 0.0 {
                    continue;
                }
                let ov_u = proj_u - dist_u;
                if ov_u * ov_u > (thresh * thresh) * len_sq * 1.002 {
                    continue;
                }
            }
            let axis = cross / len_sq.sqrt();
            let proj_a = he_a_arr[0] * axis.dot(axes_a[0]).abs()
                + he_a_arr[1] * axis.dot(axes_a[1]).abs()
                + he_a_arr[2] * axis.dot(axes_a[2]).abs();
            let proj_b = he_b_arr[0] * axis.dot(axes_b[0]).abs()
                + he_b_arr[1] * axis.dot(axes_b[1]).abs()
                + he_b_arr[2] * axis.dot(axes_b[2]).abs();
            let overlap = proj_a + proj_b - t_world.dot(axis).abs();
            if overlap < 0.0 {
                return Err(());
            }
            if overlap < best_edge_overlap {
                best_edge_overlap = overlap;
                best_edge_pair = Some((i, j, axis));
            }
        }
    }

    Ok(best_edge_pair.map(|(ei, ej, axis)| (ei, ej, axis, best_edge_overlap)))
}

pub(super) fn collide_box_box(
    id_a: RigidBodyId,
    pos_a: Vec3,
    rot_a: Quat,
    he_a: Vec3,
    id_b: RigidBodyId,
    pos_b: Vec3,
    rot_b: Quat,
    he_b: Vec3,
) -> Option<ContactManifold> {
    let ma = Mat3::from_quat(rot_a);
    let mb = Mat3::from_quat(rot_b);
    let axes_a = [ma.x_axis, ma.y_axis, ma.z_axis];
    let axes_b = [mb.x_axis, mb.y_axis, mb.z_axis];
    let he_a_arr = he_a.to_array();
    let he_b_arr = he_b.to_array();
    let t_world = pos_b - pos_a;

    let mut best_face_overlap = f32::INFINITY;
    let mut best_face_kind = BoxAxisKind::FaceA(0);
    let mut best_face_axis = axes_a[0];
    let mut abs_r = [Vec3::ZERO; 3];

    // 3 face axes of Box A (caches `|axes_a[i] · axes_b[j]|` for Box B).
    for (i, row) in abs_r.iter_mut().enumerate() {
        let axis = axes_a[i];
        *row = Vec3::new(
            axis.dot(axes_b[0]),
            axis.dot(axes_b[1]),
            axis.dot(axes_b[2]),
        )
        .abs();
        let overlap = he_a_arr[i] + he_b.dot(*row) - t_world.dot(axis).abs();
        if overlap < 0.0 {
            return None;
        }
        if overlap < best_face_overlap {
            best_face_overlap = overlap;
            best_face_kind = BoxAxisKind::FaceA(i);
            best_face_axis = axis;
        }
    }

    // 3 face axes of Box B (reuses cached `abs_r`).
    for (j, &axis) in axes_b.iter().enumerate() {
        let proj_a = he_a.dot(Vec3::new(abs_r[0][j], abs_r[1][j], abs_r[2][j]));
        let overlap = proj_a + he_b_arr[j] - t_world.dot(axis).abs();
        if overlap < 0.0 {
            return None;
        }
        // Deterministic tie-break: only beat FaceA when strictly shallower by epsilon.
        if overlap + 1e-5 < best_face_overlap {
            best_face_overlap = overlap;
            best_face_kind = BoxAxisKind::FaceB(j);
            best_face_axis = axis;
        }
    }

    let Ok(best_edge) = find_best_box_edge_axis(
        &axes_a,
        &axes_b,
        &he_a_arr,
        &he_b_arr,
        &abs_r,
        t_world,
        best_face_overlap,
    ) else {
        return None;
    };

    // Slight face-axis bias so stacked/resting boxes never jitter onto near-degenerate edge axes.
    if let Some((ei, ej, mut edge_axis, best_edge_overlap)) = best_edge
        && best_edge_overlap * 1.05 + 0.002 < best_face_overlap
    {
        if edge_axis.dot(t_world) < 0.0 {
            edge_axis = -edge_axis;
        }
        let (ea0, ea1) = support_box_edge(pos_a, &axes_a, &he_a_arr, ei, edge_axis);
        let (eb0, eb1) = support_box_edge(pos_b, &axes_b, &he_b_arr, ej, -edge_axis);
        let (_s, _t, world_a, world_b) = closest_points_segment_segment(ea0, ea1, eb0, eb1);
        return Some(ContactManifold {
            body_a: id_a,
            body_b: id_b,
            normal: edge_axis,
            points: ManifoldPoints::from_single(make_contact_point(
                pos_a,
                rot_a,
                pos_b,
                rot_b,
                world_a,
                world_b,
                best_edge_overlap,
            )),
        });
    }

    // Face contact: clip incident face against the 4 side planes of the reference face.
    let mut normal = best_face_axis;
    if normal.dot(t_world) < 0.0 {
        normal = -normal;
    }

    let frame_a = ObbFrame {
        pos: pos_a,
        rot: rot_a,
        axes: axes_a,
        he: he_a_arr,
    };
    let frame_b = ObbFrame {
        pos: pos_b,
        rot: rot_b,
        axes: axes_b,
        he: he_b_arr,
    };
    let points = match best_face_kind {
        BoxAxisKind::FaceA(ref_idx) => {
            build_face_clipped_contacts(frame_a, ref_idx, normal, frame_b, false)
        }
        BoxAxisKind::FaceB(ref_idx) => {
            build_face_clipped_contacts(frame_b, ref_idx, -normal, frame_a, true)
        }
    };

    if points.is_empty() {
        // Fallback deepest center-projected contact if numerical grazing left 0 clipped vertices.
        let mid = 0.5 * (pos_a + pos_b);
        let world_a = mid + normal * (0.5 * best_face_overlap);
        let world_b = mid - normal * (0.5 * best_face_overlap);
        return Some(ContactManifold {
            body_a: id_a,
            body_b: id_b,
            normal,
            points: ManifoldPoints::from_single(make_contact_point(
                pos_a,
                rot_a,
                pos_b,
                rot_b,
                world_a,
                world_b,
                best_face_overlap,
            )),
        });
    }

    Some(ContactManifold {
        body_a: id_a,
        body_b: id_b,
        normal,
        points,
    })
}

fn support_box_edge(
    center: Vec3,
    axes: &[Vec3; 3],
    he: &[f32; 3],
    edge_axis_idx: usize,
    dir: Vec3,
) -> (Vec3, Vec3) {
    let mut base = center;
    for k in 0..3 {
        if k == edge_axis_idx {
            continue;
        }
        let sign = if axes[k].dot(dir) >= 0.0 { 1.0 } else { -1.0 };
        base += axes[k] * (he[k] * sign);
    }
    let delta = axes[edge_axis_idx] * he[edge_axis_idx];
    (base - delta, base + delta)
}

fn build_face_clipped_contacts(
    reference: ObbFrame,
    ref_idx: usize,
    ref_outward_n: Vec3,
    incident: ObbFrame,
    ref_is_b: bool,
) -> ManifoldPoints {
    let ref_pos = reference.pos;
    let ref_rot = reference.rot;
    let ref_axes = &reference.axes;
    let ref_he = &reference.he;
    let inc_pos = incident.pos;
    let inc_rot = incident.rot;
    let inc_axes = &incident.axes;
    let inc_he = &incident.he;
    let ref_center = ref_pos + ref_outward_n * ref_he[ref_idx];
    let u_idx = (ref_idx + 1) % 3;
    let v_idx = (ref_idx + 2) % 3;
    let ref_u = ref_axes[u_idx];
    let ref_v = ref_axes[v_idx];
    let hu = ref_he[u_idx];
    let hv = ref_he[v_idx];

    // Pick incident face most anti-parallel to `ref_outward_n`.
    let mut inc_idx = 0_usize;
    let mut best_abs_dot = -1.0_f32;
    for (k, &ax) in inc_axes.iter().enumerate() {
        let ad = ax.dot(ref_outward_n).abs();
        if ad > best_abs_dot {
            best_abs_dot = ad;
            inc_idx = k;
        }
    }
    let inc_sign = if inc_axes[inc_idx].dot(ref_outward_n) > 0.0 {
        -1.0
    } else {
        1.0
    };
    let inc_n = inc_axes[inc_idx] * inc_sign;
    let inc_center = inc_pos + inc_n * inc_he[inc_idx];
    let iu_idx = (inc_idx + 1) % 3;
    let iv_idx = (inc_idx + 2) % 3;
    let iu = inc_axes[iu_idx] * inc_he[iu_idx];
    let iv = inc_axes[iv_idx] * inc_he[iv_idx];

    let mut poly_a = [Vec3::ZERO; 16];
    let mut poly_b = [Vec3::ZERO; 16];
    poly_a[0] = inc_center + iu + iv;
    poly_a[1] = inc_center - iu + iv;
    poly_a[2] = inc_center - iu - iv;
    poly_a[3] = inc_center + iu - iv;

    // Ping-pong Sutherland-Hodgman clip against the 4 side planes of the reference face.
    let len1 = clip_polygon_into(&poly_a, 4, &mut poly_b, ref_center, ref_u, hu);
    if len1 == 0 {
        return ManifoldPoints::new();
    }
    let len2 = clip_polygon_into(&poly_b, len1, &mut poly_a, ref_center, -ref_u, hu);
    if len2 == 0 {
        return ManifoldPoints::new();
    }
    let len3 = clip_polygon_into(&poly_a, len2, &mut poly_b, ref_center, ref_v, hv);
    if len3 == 0 {
        return ManifoldPoints::new();
    }
    let poly_len = clip_polygon_into(&poly_b, len3, &mut poly_a, ref_center, -ref_v, hv);
    if poly_len == 0 {
        return ManifoldPoints::new();
    }

    let mut raw_candidates = [WorldContactCandidate::default(); 16];
    let mut raw_len = 0_usize;
    for &p_inc in &poly_a[..poly_len] {
        // Depth of incident vertex below the reference face plane along `-ref_outward_n`.
        let pen = (ref_center - p_inc).dot(ref_outward_n);
        if pen >= -1e-4 {
            let clamped_pen = pen.max(0.0);
            let p_ref = p_inc + ref_outward_n * clamped_pen;
            let (world_a, world_b) = if !ref_is_b {
                (p_ref, p_inc)
            } else {
                (p_inc, p_ref)
            };
            if raw_len < raw_candidates.len()
                && raw_candidates[..raw_len]
                    .iter()
                    .all(|c| c.world_a.distance_squared(world_a) > 1e-6)
            {
                raw_candidates[raw_len] = WorldContactCandidate {
                    world_a,
                    world_b,
                    penetration: clamped_pen,
                };
                raw_len += 1;
            }
        }
    }

    if raw_len == 0 {
        return ManifoldPoints::new();
    }
    let (pos_a, rot_a, pos_b, rot_b) = if !ref_is_b {
        (ref_pos, ref_rot, inc_pos, inc_rot)
    } else {
        (inc_pos, inc_rot, ref_pos, ref_rot)
    };
    reduce_candidates_to_manifold(
        &mut raw_candidates[..raw_len],
        ref_outward_n,
        pos_a,
        rot_a,
        pos_b,
        rot_b,
    )
}
