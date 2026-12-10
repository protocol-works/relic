//! Twist-minimizing parallel-transport frames along a space curve.

use glam::{Quat, Vec3};

use super::{Curve, DEFAULT_ARC_DIVISIONS};

/// Orthonormal moving frames sampled at equal arc-length spacing along a [`Curve`] in 3D
/// (`THREE.Curve.computeFrenetFrames`).
///
/// Frames are propagated by **parallel transport**: each normal is the previous one rotated by
/// the minimal rotation between consecutive tangents. Unlike analytic Frenet–Serret frames they
/// never flip at inflection points or straight runs, so sweeps built on them do not pinch.
///
/// Every frame is right-handed with `normal × binormal = tangent`.
#[derive(Clone, Debug, PartialEq)]
pub struct CurveFrames {
    /// Sample positions (`segments + 1` entries).
    pub points: Vec<Vec3>,
    /// Unit tangents along the direction of travel.
    pub tangents: Vec<Vec3>,
    /// Unit normals perpendicular to the tangents.
    pub normals: Vec<Vec3>,
    /// Unit binormals (`tangent × normal`).
    pub binormals: Vec<Vec3>,
}

impl CurveFrames {
    /// Samples `segments + 1` frames at equal arc-length spacing along `curve`.
    ///
    /// When `closed` is `true` the curve is treated as a loop: the residual twist between the
    /// first and last frame is distributed evenly along the curve and the last frame is made
    /// identical to the first, so a swept profile meets itself without a seam.
    pub fn compute(curve: &dyn Curve<Vec3>, segments: u32, closed: bool) -> Self {
        let segments = segments.max(1) as usize;
        let table = curve.arc_lengths(DEFAULT_ARC_DIVISIONS.max(segments as u32));

        let mut points = Vec::with_capacity(segments + 1);
        let mut tangents: Vec<Vec3> = Vec::with_capacity(segments + 1);
        for i in 0..=segments {
            let t = table.t_at(i as f32 / segments as f32);
            points.push(curve.point(t));
            tangents.push(curve.tangent(t));
        }
        repair_degenerate_tangents(&mut tangents);

        let mut normals = Vec::with_capacity(segments + 1);
        let mut binormals = Vec::with_capacity(segments + 1);

        // Seed the first normal from the world axis least aligned with the first tangent.
        let t0 = tangents[0];
        let abs = t0.abs();
        let axis = if abs.x <= abs.y && abs.x <= abs.z {
            Vec3::X
        } else if abs.y <= abs.z {
            Vec3::Y
        } else {
            Vec3::Z
        };
        let side = t0.cross(axis).normalize_or(Vec3::X);
        normals.push(t0.cross(side).normalize_or(Vec3::Y));
        binormals.push(t0.cross(normals[0]));

        for i in 1..=segments {
            let prev_t = tangents[i - 1];
            let cur_t = tangents[i];
            let mut normal: Vec3 = normals[i - 1];
            let axis = prev_t.cross(cur_t);
            if axis.length() > 1e-6 {
                let theta = prev_t.dot(cur_t).clamp(-1.0, 1.0).acos();
                normal = Quat::from_axis_angle(axis.normalize(), theta) * normal;
            }
            // Re-orthogonalize against accumulated drift.
            normal = (normal - cur_t * normal.dot(cur_t)).normalize_or(normals[i - 1]);
            normals.push(normal);
            binormals.push(cur_t.cross(normal));
        }

        if closed {
            let first = normals[0];
            let last = normals[segments];
            let mut twist = first.dot(last).clamp(-1.0, 1.0).acos() / segments as f32;
            if tangents[0].dot(first.cross(last)) > 0.0 {
                twist = -twist;
            }
            for i in 1..segments {
                let tangent = tangents[i];
                let normal = Quat::from_axis_angle(tangent, twist * i as f32) * normals[i];
                normals[i] = normal;
                binormals[i] = tangent.cross(normal);
            }
            points[segments] = points[0];
            tangents[segments] = tangents[0];
            normals[segments] = normals[0];
            binormals[segments] = binormals[0];
        }

        Self {
            points,
            tangents,
            normals,
            binormals,
        }
    }

    /// Number of sampled frames (`segments + 1`).
    #[inline]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Whether no frames were sampled (never the case for [`Self::compute`]).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }
}

/// Replaces zero tangents (stationary samples) with their nearest valid neighbor so every frame
/// stays orthonormal.
fn repair_degenerate_tangents(tangents: &mut [Vec3]) {
    let first_valid = tangents
        .iter()
        .copied()
        .find(|t| t.length_squared() > 1e-12)
        .unwrap_or(Vec3::Z);
    let mut last = first_valid;
    for tangent in tangents.iter_mut() {
        if tangent.length_squared() > 1e-12 {
            *tangent = tangent.normalize();
            last = *tangent;
        } else {
            *tangent = last;
        }
    }
}
