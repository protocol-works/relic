//! Inverse Kinematics and Locomotion Warping:
//!
//! * [`solve_two_bone_ik`] — analytic closed-form law-of-cosines Two-Bone IK with pole target,
//!   axial twist, soft hyper-extension damping, and optional end-effector target orientation
//!   (suitable for terrain foot-planting and VR arm/elbow IK).
//! * [`solve_fabrik`] — Forward And Backward Reaching Inverse Kinematics for multi-bone chains
//!   with configurable iteration cap, convergence tolerance, and optional angular cone limits.
//! * [`solve_look_at_chain`] — distributed spine → neck → head aim/look-at solver with per-bone
//!   weights and local yaw/pitch clamps.
//! * [`apply_stride_warp`] & [`apply_orientation_warp`] — locomotion stride scaling and lower-body
//!   orientation warping to eliminate foot-sliding and turn smoothly into velocity vectors.

use glam::{Quat, Vec3};
use relic_core::MAX_SKIN_JOINTS;

mod warp;
pub use warp::{
    OrientationWarpConfig, StrideWarpConfig, apply_orientation_warp, apply_stride_warp,
};

use crate::math::{
    any_orthogonal_unit, clamp_dir_to_cone, quat_slerp_shortest, safe_normalize_quat,
};
use crate::pose::{LocalPose, ModelPose};
use crate::rig::Rig;

/// Parameters for [`solve_two_bone_ik`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoBoneIkConfig {
    /// Upper limb bone index (e.g. thigh or upper arm).
    pub root_bone: usize,
    /// Hinge joint bone index (e.g. calf/knee or forearm/elbow).
    pub mid_bone: usize,
    /// End-effector bone index (e.g. ankle/foot or wrist/hand).
    pub end_bone: usize,
    /// Desired model-space position of `end_bone`.
    pub target_pos: Vec3,
    /// Optional model-space target rotation for `end_bone`.
    pub target_rot: Option<Quat>,
    /// Model-space pole target guiding the bend plane of `mid_bone`.
    pub pole_target: Vec3,
    /// Additional axial roll around `(target_pos - root_pos)` in radians (default `0.0`).
    pub twist_angle: f32,
    /// Exponential soft-extension margin in model units before `l1 + l2` full lock (`0.0` = exact
    /// full-reach clamping; e.g. `0.03` smoothly cushions the final `3 cm` before hyper-extension).
    pub soft_extension_margin: f32,
    /// Overall IK blend weight (`0.0..=1.0`, default `1.0`).
    pub weight: f32,
}

impl TwoBoneIkConfig {
    /// Creates a Two-Bone IK configuration for `[root_bone, mid_bone, end_bone]` aiming at
    /// `target_pos` with `pole_target`.
    pub const fn new(
        root_bone: usize,
        mid_bone: usize,
        end_bone: usize,
        target_pos: Vec3,
        pole_target: Vec3,
    ) -> Self {
        Self {
            root_bone,
            mid_bone,
            end_bone,
            target_pos,
            target_rot: None,
            pole_target,
            twist_angle: 0.0,
            soft_extension_margin: 0.0,
            weight: 1.0,
        }
    }

    /// Sets an optional model-space target orientation for `end_bone`.
    #[inline]
    #[must_use]
    pub const fn with_target_rotation(mut self, rotation: Quat) -> Self {
        self.target_rot = Some(rotation);
        self
    }

    /// Sets axial twist angle in radians around the root-to-target line.
    #[inline]
    #[must_use]
    pub const fn with_twist(mut self, twist_angle: f32) -> Self {
        self.twist_angle = twist_angle;
        self
    }

    /// Sets the `C^1` exponential soft-extension margin near maximum reach (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_soft_extension(mut self, margin: f32) -> Self {
        self.soft_extension_margin = if margin > 0.0 { margin } else { 0.0 };
        self
    }

    /// Sets overall IK blend weight (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_weight(mut self, weight: f32) -> Self {
        self.weight = weight;
        self
    }
}

/// Solves closed-form analytic Two-Bone IK on `(local, model)` in place (`0` allocations).
///
/// Preserves exact bone segment lengths and propagates updated transforms to all descendants in
/// `model`.
pub fn solve_two_bone_ik(
    rig: &Rig,
    local: &mut LocalPose,
    model: &mut ModelPose,
    cfg: &TwoBoneIkConfig,
) -> bool {
    let n = rig.bone_count();
    if cfg.root_bone >= n
        || cfg.mid_bone >= n
        || cfg.end_bone >= n
        || cfg.root_bone >= cfg.mid_bone
        || cfg.mid_bone >= cfg.end_bone
    {
        return false;
    }
    let w = cfg.weight.clamp(0.0, 1.0);
    if w <= 1e-7 || !cfg.target_pos.is_finite() || !cfg.pole_target.is_finite() {
        return false;
    }

    let tf_a = model.transform(cfg.root_bone);
    let tf_b = model.transform(cfg.mid_bone);
    let tf_c = model.transform(cfg.end_bone);
    let p_a = tf_a.position;
    let p_b = tf_b.position;
    let p_c = tf_c.position;

    let v_ab = p_b - p_a;
    let v_bc = p_c - p_b;
    let l_ab = v_ab.length();
    let l_bc = v_bc.length();
    if l_ab <= 1e-6 || l_bc <= 1e-6 {
        return false;
    }

    let v_at = cfg.target_pos - p_a;
    let d_raw = v_at.length();
    let min_reach = (l_ab - l_bc).abs() + 1e-5;
    let max_reach = (l_ab + l_bc) - 1e-5;
    if max_reach <= min_reach {
        return false;
    }

    let d = clamp_reach_distance(d_raw, min_reach, max_reach, cfg.soft_extension_margin);
    let u_t = if d_raw > 1e-6 {
        v_at / d_raw
    } else {
        (p_c - p_a).try_normalize().unwrap_or(Vec3::Y)
    };

    // Pole bend direction orthogonal to `u_t`.
    let pole_vec = cfg.pole_target - p_a;
    let pole_perp = pole_vec - u_t * pole_vec.dot(u_t);
    let base_pole_dir = pole_perp
        .try_normalize()
        .or_else(|| (v_ab - u_t * v_ab.dot(u_t)).try_normalize())
        .unwrap_or_else(|| any_orthogonal_unit(u_t));
    let bend_dir = if cfg.twist_angle.is_finite() && cfg.twist_angle.abs() > 1e-7 {
        (Quat::from_axis_angle(u_t, cfg.twist_angle) * base_pole_dir)
            .try_normalize()
            .unwrap_or(base_pole_dir)
    } else {
        base_pole_dir
    };

    // Law of cosines at root joint `a`: l_bc^2 = l_ab^2 + d^2 - 2 * l_ab * d * cos(alpha).
    let cos_alpha = ((l_ab * l_ab + d * d - l_bc * l_bc) / (2.0 * l_ab * d)).clamp(-1.0, 1.0);
    let sin_alpha = (1.0 - cos_alpha * cos_alpha).max(0.0).sqrt();

    let desired_b = p_a + u_t * (l_ab * cos_alpha) + bend_dir * (l_ab * sin_alpha);
    let desired_c = p_a + u_t * d;

    // Step 1: Rotate `root_bone` so `(p_b - p_a)` aligns with `(desired_b - p_a)`, plus pure roll
    // around `dir_ab_new` so an already-bent knee/elbow aligns its hinge plane with the new plane.
    let dir_ab_cur = v_ab / l_ab;
    let dir_ab_new = (desired_b - p_a) / l_ab;
    let swing_a = rotation_arc_stable(dir_ab_cur, dir_ab_new);

    let cur_hinge = v_ab.cross(v_bc);
    let new_hinge = (desired_b - p_a).cross(desired_c - desired_b);
    let delta_a = if sin_alpha > 1e-3
        && cur_hinge.length_squared() > 1e-6 * l_ab * l_ab * l_bc * l_bc
        && new_hinge.length_squared() > 1e-8
    {
        let carried_hinge = (swing_a * cur_hinge).normalize_or_zero();
        let target_hinge = new_hinge.normalize_or_zero();
        if carried_hinge.length_squared() > 0.5 && target_hinge.length_squared() > 0.5 {
            let roll_a = rotation_arc_around_axis(carried_hinge, target_hinge, dir_ab_new);
            safe_normalize_quat(roll_a * swing_a)
        } else {
            swing_a
        }
    } else {
        swing_a
    };

    let solved_rot_a = safe_normalize_quat(delta_a * tf_a.rotation);
    set_bone_model_rotation_weighted(rig, local, model, cfg.root_bone, solved_rot_a, w);

    // Step 2: Rotate `mid_bone` from its carried orientation to point directly at `desired_c`.
    let carried_b = model.transform(cfg.mid_bone);
    let carried_c = model.transform(cfg.end_bone);
    let dir_bc_carried = (carried_c.position - carried_b.position)
        .try_normalize()
        .unwrap_or(Vec3::Y);
    let dir_bc_target = if w >= 1.0 - 1e-6 {
        (desired_c - carried_b.position)
            .try_normalize()
            .unwrap_or(dir_bc_carried)
    } else {
        (desired_c - desired_b)
            .try_normalize()
            .unwrap_or(dir_bc_carried)
    };
    let delta_b = rotation_arc_stable(dir_bc_carried, dir_bc_target);
    let solved_rot_b = safe_normalize_quat(delta_b * carried_b.rotation);
    set_bone_model_rotation_weighted(rig, local, model, cfg.mid_bone, solved_rot_b, w);

    // Step 3: Optional end-effector world/model orientation override (e.g. foot slope or VR wrist).
    if let Some(target_rot) = cfg.target_rot
        && target_rot.is_finite()
    {
        set_bone_model_rotation_weighted(
            rig,
            local,
            model,
            cfg.end_bone,
            safe_normalize_quat(target_rot),
            w,
        );
    }

    true
}

#[inline]
fn clamp_reach_distance(d_raw: f32, min_reach: f32, max_reach: f32, soft_margin: f32) -> f32 {
    if d_raw <= min_reach {
        return min_reach;
    }
    let span = max_reach - min_reach;
    let margin = soft_margin.clamp(0.0, 0.5 * span);
    if margin <= 1e-6 {
        return d_raw.min(max_reach);
    }
    // `C^1`-continuous exponential knee cushion starting at `max_reach - margin` with unit slope
    // and asymptoting to `max_reach - 0.1 * margin` so hyper-extended targets never lock flat.
    let soft_start = max_reach - margin;
    if d_raw <= soft_start {
        d_raw
    } else {
        let asymptote_span = 0.9 * margin;
        soft_start + asymptote_span * (1.0 - (-(d_raw - soft_start) / asymptote_span).exp())
    }
}

/// Stable shortest-arc rotation from unit `from` to unit `to` (handles 180-degree antipodal vectors).
#[inline]
fn rotation_arc_stable(from: Vec3, to: Vec3) -> Quat {
    let f = from.try_normalize().unwrap_or(Vec3::Y);
    let t = to.try_normalize().unwrap_or(f);
    let dot = f.dot(t);
    if dot >= 1.0 - 1e-7 {
        Quat::IDENTITY
    } else if dot <= -1.0 + 1e-6 {
        Quat::from_axis_angle(any_orthogonal_unit(f), std::f32::consts::PI)
    } else {
        safe_normalize_quat(Quat::from_rotation_arc(f, t))
    }
}

/// Pure axial rotation around unit `axis` taking orthogonal unit `from` onto `to`.
#[inline]
fn rotation_arc_around_axis(from: Vec3, to: Vec3, axis: Vec3) -> Quat {
    let sin_a = from.cross(to).dot(axis);
    let cos_a = from.dot(to).clamp(-1.0, 1.0);
    let angle = sin_a.atan2(cos_a);
    Quat::from_axis_angle(axis, angle)
}

#[inline]
pub(crate) fn set_bone_model_rotation_weighted(
    rig: &Rig,
    local: &mut LocalPose,
    model: &mut ModelPose,
    bone: usize,
    target_model_rot: Quat,
    weight: f32,
) {
    let parent_rot = match rig.parent(bone) {
        Some(p) => safe_normalize_quat(model.transform(p).rotation),
        None => Quat::IDENTITY,
    };
    let solved_local = safe_normalize_quat(parent_rot.conjugate() * target_model_rot);
    if let Some(slot) = local.get_mut(bone) {
        slot.rotation = if weight >= 1.0 - 1e-6 {
            solved_local
        } else {
            quat_slerp_shortest(slot.rotation, solved_local, weight)
        };
    }
    model.compute_subtree_from(rig, local, bone);
}

/// Configuration for [`solve_fabrik`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FabrikConfig<'a> {
    /// Ordered bone chain `[root, ..., tip]` (`len >= 2`, strictly ascending topological indices).
    pub chain: &'a [usize],
    /// Desired model-space position for the chain's tip bone (`chain[chain.len() - 1]`).
    pub target_pos: Vec3,
    /// Maximum backward-forward FABRIK passes (default `12`).
    pub max_iterations: usize,
    /// Early-exit Euclidean distance tolerance at the tip in model units (default `1e-4`).
    pub tolerance: f32,
    /// Optional uniform angular cone limit in radians at internal joints (`None` = unconstrained).
    pub max_cone_angle: Option<f32>,
    /// Blend weight (`0.0..=1.0`, default `1.0`).
    pub weight: f32,
}

impl<'a> FabrikConfig<'a> {
    /// Creates a FABRIK configuration for `chain` targeting `target_pos`.
    pub const fn new(chain: &'a [usize], target_pos: Vec3) -> Self {
        Self {
            chain,
            target_pos,
            max_iterations: 12,
            tolerance: 1e-4,
            max_cone_angle: None,
            weight: 1.0,
        }
    }

    /// Sets maximum solver iterations.
    #[inline]
    #[must_use]
    pub const fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Sets tip convergence tolerance in model units.
    #[inline]
    #[must_use]
    pub const fn with_tolerance(mut self, tolerance: f32) -> Self {
        self.tolerance = tolerance;
        self
    }

    /// Sets an angular cone limit (in radians) between consecutive bone segments.
    #[inline]
    #[must_use]
    pub const fn with_cone_limit(mut self, max_cone_angle: f32) -> Self {
        self.max_cone_angle = Some(max_cone_angle);
        self
    }

    /// Sets overall IK blend weight (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_weight(mut self, weight: f32) -> Self {
        self.weight = weight;
        self
    }
}

/// Solves multi-bone FABRIK on `(local, model)` in place (`0` heap allocations for chains up to
/// [`MAX_SKIN_JOINTS`] = `64` bones), returning the final tip distance to `cfg.target_pos`.
pub fn solve_fabrik(
    rig: &Rig,
    local: &mut LocalPose,
    model: &mut ModelPose,
    cfg: &FabrikConfig<'_>,
) -> Option<f32> {
    let m = cfg.chain.len();
    if !(2..=MAX_SKIN_JOINTS).contains(&m) || !cfg.target_pos.is_finite() {
        return None;
    }
    let bone_count = rig.bone_count();
    for k in 0..m {
        if cfg.chain[k] >= bone_count || (k > 0 && cfg.chain[k] <= cfg.chain[k - 1]) {
            return None;
        }
    }
    let w = cfg.weight.clamp(0.0, 1.0);
    if w <= 1e-7 {
        return Some(
            model
                .transform(cfg.chain[m - 1])
                .position
                .distance(cfg.target_pos),
        );
    }

    let mut pos = [Vec3::ZERO; MAX_SKIN_JOINTS];
    let mut lengths = [0.0_f32; MAX_SKIN_JOINTS];
    let mut total_len = 0.0_f32;
    for k in 0..m {
        pos[k] = model.transform(cfg.chain[k]).position;
        if k > 0 {
            let seg = (pos[k] - pos[k - 1]).length();
            if seg <= 1e-6 {
                return None;
            }
            lengths[k - 1] = seg;
            total_len += seg;
        }
    }

    let root_origin = pos[0];
    let root_parent_dir = rig
        .parent(cfg.chain[0])
        .and_then(|p| (root_origin - model.transform(p).position).try_normalize());
    let initial_first_dir = (pos[1] - pos[0]).try_normalize().unwrap_or(Vec3::Y);

    let root_to_target = cfg.target_pos - root_origin;
    let dist_to_target = root_to_target.length();
    let tolerance = cfg.tolerance.max(1e-6);

    if dist_to_target >= total_len && cfg.max_cone_angle.is_none() {
        // Unconstrained unreachable target: stretch straight toward `target_pos`.
        let dir = root_to_target.try_normalize().unwrap_or(initial_first_dir);
        for k in 0..(m - 1) {
            pos[k + 1] = pos[k] + dir * lengths[k];
        }
    } else {
        let iters = cfg.max_iterations.max(1);
        for _ in 0..iters {
            if pos[m - 1].distance(cfg.target_pos) <= tolerance {
                break;
            }
            // Backward reaching: pin tip to target, pull ancestors inward.
            pos[m - 1] = cfg.target_pos;
            for k in (0..(m - 1)).rev() {
                let dir = (pos[k] - pos[k + 1])
                    .try_normalize()
                    .unwrap_or(-initial_first_dir);
                pos[k] = pos[k + 1] + dir * lengths[k];
            }

            // Forward reaching: pin root to origin, push descendants outward with optional cone limits.
            pos[0] = root_origin;
            for k in 0..(m - 1) {
                let raw_dir = (pos[k + 1] - pos[k])
                    .try_normalize()
                    .unwrap_or(initial_first_dir);
                let dir = match cfg.max_cone_angle {
                    Some(max_cone) => {
                        let ref_dir = if k == 0 {
                            root_parent_dir.unwrap_or(initial_first_dir)
                        } else {
                            (pos[k] - pos[k - 1])
                                .try_normalize()
                                .unwrap_or(initial_first_dir)
                        };
                        clamp_dir_to_cone(raw_dir, ref_dir, max_cone)
                    }
                    None => raw_dir,
                };
                pos[k + 1] = pos[k] + dir * lengths[k];
            }
        }
    }

    // Reconstruct sequential joint rotations along the solved chain.
    for k in 0..(m - 1) {
        let bone_k = cfg.chain[k];
        let bone_next = cfg.chain[k + 1];
        let cur_tf_k = model.transform(bone_k);
        let cur_pos_next = model.transform(bone_next).position;
        let cur_dir = (cur_pos_next - cur_tf_k.position)
            .try_normalize()
            .unwrap_or(Vec3::Y);
        let solved_dir = (pos[k + 1] - pos[k]).try_normalize().unwrap_or(cur_dir);
        let delta = rotation_arc_stable(cur_dir, solved_dir);
        let solved_rot = safe_normalize_quat(delta * cur_tf_k.rotation);
        set_bone_model_rotation_weighted(rig, local, model, bone_k, solved_rot, w);
    }

    Some(
        model
            .transform(cfg.chain[m - 1])
            .position
            .distance(cfg.target_pos),
    )
}

/// Per-bone weight and angular limits for [`solve_look_at_chain`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LookAtBone {
    /// Bone index in [`Rig`] (ordered ancestor → descendant, e.g. `spine -> neck -> head`).
    pub bone: usize,
    /// Relative contribution weight (`> 0.0`).
    pub weight: f32,
    /// Maximum local horizontal yaw deflection in radians (`>= 0.0`).
    pub max_yaw: f32,
    /// Maximum local vertical pitch deflection in radians (`>= 0.0`).
    pub max_pitch: f32,
}

impl LookAtBone {
    /// Creates a look-at chain entry with symmetric `max_yaw` and `max_pitch` limits in radians.
    #[inline]
    pub const fn new(bone: usize, weight: f32, max_yaw: f32, max_pitch: f32) -> Self {
        Self {
            bone,
            weight,
            max_yaw,
            max_pitch,
        }
    }
}

/// Aim axes and blend weight for [`solve_look_at_chain`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LookAtConfig {
    /// Local forward aim axis of the chain bones (default `Vec3::Z`).
    pub local_forward: Vec3,
    /// Local up axis of the chain bones (default `Vec3::Y`).
    pub local_up: Vec3,
    /// Overall look-at blend weight (`0.0..=1.0`, default `1.0`).
    pub weight: f32,
}

impl Default for LookAtConfig {
    fn default() -> Self {
        Self {
            local_forward: Vec3::Z,
            local_up: Vec3::Y,
            weight: 1.0,
        }
    }
}

impl LookAtConfig {
    /// Creates a default look-at configuration (`+Z` forward, `+Y` up, `weight = 1.0`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Overrides the bone-local forward and up axes.
    #[inline]
    #[must_use]
    pub fn with_axes(mut self, local_forward: Vec3, local_up: Vec3) -> Self {
        self.local_forward = local_forward;
        self.local_up = local_up;
        self
    }

    /// Overrides overall blend weight (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_weight(mut self, weight: f32) -> Self {
        self.weight = weight;
        self
    }
}

/// Distributes yaw and pitch toward `target_pos` smoothly across `chain` (e.g. `spine -> neck -> head`),
/// honoring each [`LookAtBone`]'s relative weight and `(max_yaw, max_pitch)` angular clamps (`0` allocations).
pub fn solve_look_at_chain(
    rig: &Rig,
    local: &mut LocalPose,
    model: &mut ModelPose,
    chain: &[LookAtBone],
    target_pos: Vec3,
    cfg: &LookAtConfig,
) {
    if chain.is_empty() || !target_pos.is_finite() {
        return;
    }
    let overall_w = cfg.weight.clamp(0.0, 1.0);
    if overall_w <= 1e-7 {
        return;
    }
    let fwd_local = cfg.local_forward.try_normalize().unwrap_or(Vec3::Z);
    let up_local = cfg.local_up.try_normalize().unwrap_or(Vec3::Y);
    let right_local = up_local.cross(fwd_local).try_normalize().unwrap_or(Vec3::X);
    let ortho_up_local = fwd_local.cross(right_local).normalize_or(Vec3::Y);

    let tip_bone = chain[chain.len() - 1].bone;
    if tip_bone >= rig.bone_count() {
        return;
    }

    let mut remaining_weight: f32 = chain.iter().map(|b| b.weight.max(0.0)).sum();
    if remaining_weight <= 1e-7 {
        return;
    }

    for entry in chain {
        if entry.bone >= rig.bone_count() || entry.weight <= 0.0 {
            continue;
        }
        let fraction = ((entry.weight / remaining_weight).clamp(0.0, 1.0)) * overall_w;
        remaining_weight = (remaining_weight - entry.weight).max(1e-7);

        let bone_tf = model.transform(entry.bone);
        let tip_tf = model.transform(tip_bone);
        let origin = tip_tf.position;
        let Some(to_target_model) = (target_pos - origin).try_normalize() else {
            break;
        };

        // Express both the tip's current forward vector and `to_target_model` in `entry.bone`'s
        // current local frame so yaw/pitch limits apply cleanly in anatomical bone coordinates.
        let inv_bone_rot = safe_normalize_quat(bone_tf.rotation).conjugate();
        let cur_fwd_in_bone = inv_bone_rot * (tip_tf.rotation * fwd_local);
        let des_dir_in_bone = inv_bone_rot * to_target_model;

        let cur_x = cur_fwd_in_bone.dot(right_local);
        let cur_y = cur_fwd_in_bone.dot(ortho_up_local);
        let cur_z = cur_fwd_in_bone.dot(fwd_local);

        let des_x = des_dir_in_bone.dot(right_local);
        let des_y = des_dir_in_bone.dot(ortho_up_local);
        let des_z = des_dir_in_bone.dot(fwd_local);

        let cur_yaw = cur_x.atan2(cur_z);
        let des_yaw = des_x.atan2(des_z);
        let err_yaw = crate::math::wrap_angle_pi(des_yaw - cur_yaw);

        let cur_horiz = (cur_x * cur_x + cur_z * cur_z).sqrt();
        let des_horiz = (des_x * des_x + des_z * des_z).sqrt();
        let cur_pitch = cur_y.atan2(cur_horiz.max(1e-6));
        let des_pitch = des_y.atan2(des_horiz.max(1e-6));
        let err_pitch = (des_pitch - cur_pitch)
            .clamp(-std::f32::consts::FRAC_PI_2, std::f32::consts::FRAC_PI_2);

        let max_y = entry.max_yaw.max(0.0);
        let max_p = entry.max_pitch.max(0.0);
        let step_yaw = (err_yaw * fraction).clamp(-max_y, max_y);
        let step_pitch = (err_pitch * fraction).clamp(-max_p, max_p);

        // Apply clamped yaw around `ortho_up_local` and pitch around `-right_local` (right-handed:
        // rotating `+fwd` toward `+up` is around `fwd.cross(up) = -right`).
        let pitch_axis = fwd_local.cross(ortho_up_local).normalize_or(-right_local);
        let local_delta = safe_normalize_quat(
            Quat::from_axis_angle(ortho_up_local, step_yaw)
                * Quat::from_axis_angle(pitch_axis, step_pitch),
        );

        if let Some(slot) = local.get_mut(entry.bone) {
            slot.rotation = safe_normalize_quat(slot.rotation * local_delta);
        }
        model.compute_subtree_from(rig, local, entry.bone);
    }
}
