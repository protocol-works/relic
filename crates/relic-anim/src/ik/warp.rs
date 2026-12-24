//! Locomotion Stride Warping and Orientation Warping built on [`super::solve_two_bone_ik`].

use glam::{Quat, Vec3};

use super::{TwoBoneIkConfig, set_bone_model_rotation_weighted, solve_two_bone_ik};
use crate::math::safe_normalize_quat;
use crate::pose::{LocalPose, ModelPose};
use crate::rig::Rig;

/// Parameters for [`apply_stride_warp`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrideWarpConfig {
    /// Pelvis / hips bone index.
    pub hips_bone: usize,
    /// Left leg `[thigh, calf, foot]` bone indices.
    pub left_leg: [usize; 3],
    /// Right leg `[thigh, calf, foot]` bone indices.
    pub right_leg: [usize; 3],
    /// Model-space horizontal locomotion forward direction (default `Vec3::Z`).
    pub forward_dir: Vec3,
    /// Stride length multiplier (`1.0` = authored stride, `< 1.0` = shorter, `> 1.0` = wider).
    pub stride_scale: f32,
    /// Model-space forward pole offset for knee bending (default `Vec3::new(0.0, 0.0, 0.6)`).
    pub knee_pole_offset: Vec3,
    /// Fraction of widened stride converted into slight pelvis drop so legs do not lock straight.
    pub pelvis_drop_weight: f32,
    /// Blend weight (`0.0..=1.0`, default `1.0`).
    pub weight: f32,
}

impl StrideWarpConfig {
    /// Creates a stride-warping descriptor for `hips_bone`, `left_leg`, and `right_leg`.
    pub const fn new(
        hips_bone: usize,
        left_leg: [usize; 3],
        right_leg: [usize; 3],
        stride_scale: f32,
    ) -> Self {
        Self {
            hips_bone,
            left_leg,
            right_leg,
            forward_dir: Vec3::Z,
            stride_scale,
            knee_pole_offset: Vec3::new(0.0, 0.0, 0.6),
            pelvis_drop_weight: 0.25,
            weight: 1.0,
        }
    }

    /// Overrides the horizontal locomotion axis in model space.
    #[inline]
    #[must_use]
    pub const fn with_forward_dir(mut self, forward_dir: Vec3) -> Self {
        self.forward_dir = forward_dir;
        self
    }

    /// Overrides the knee pole offset relative to each knee's current model position.
    #[inline]
    #[must_use]
    pub const fn with_knee_pole_offset(mut self, offset: Vec3) -> Self {
        self.knee_pole_offset = offset;
        self
    }
}

/// Scales left and right foot longitudinal stride offsets along `cfg.forward_dir` to match actual
/// movement speed without foot-sliding, re-solving both legs via [`solve_two_bone_ik`] (`0` allocations).
pub fn apply_stride_warp(
    rig: &Rig,
    local: &mut LocalPose,
    model: &mut ModelPose,
    cfg: &StrideWarpConfig,
) {
    let w = cfg.weight.clamp(0.0, 1.0);
    if w <= 1e-7 || cfg.hips_bone >= rig.bone_count() {
        return;
    }
    let scale = cfg.stride_scale.clamp(0.05, 3.0);
    if (scale - 1.0).abs() <= 1e-5 {
        return;
    }

    let fwd = Vec3::new(cfg.forward_dir.x, 0.0, cfg.forward_dir.z)
        .try_normalize()
        .unwrap_or(Vec3::Z);

    let hips_pos = model.transform(cfg.hips_bone).position;
    let l_foot_tf = model.transform(cfg.left_leg[2]);
    let r_foot_tf = model.transform(cfg.right_leg[2]);
    let l_knee_pos = model.transform(cfg.left_leg[1]).position;
    let r_knee_pos = model.transform(cfg.right_leg[1]).position;

    let l_long = (l_foot_tf.position - hips_pos).dot(fwd);
    let r_long = (r_foot_tf.position - hips_pos).dot(fwd);

    let eff_scale = 1.0 + (scale - 1.0) * w;
    let target_l = l_foot_tf.position + fwd * (l_long * (eff_scale - 1.0));
    let target_r = r_foot_tf.position + fwd * (r_long * (eff_scale - 1.0));

    if eff_scale > 1.0 && cfg.pelvis_drop_weight > 0.0 {
        let max_extra = (l_long.abs().max(r_long.abs())) * (eff_scale - 1.0);
        let drop = max_extra * cfg.pelvis_drop_weight.clamp(0.0, 1.0) * 0.35;
        if drop > 1e-5
            && let Some(hips_local) = local.get_mut(cfg.hips_bone)
        {
            hips_local.position.y -= drop;
            model.compute_range_from(rig, local, cfg.hips_bone);
        }
    }

    let l_ik = TwoBoneIkConfig::new(
        cfg.left_leg[0],
        cfg.left_leg[1],
        cfg.left_leg[2],
        target_l,
        l_knee_pos + cfg.knee_pole_offset,
    )
    .with_target_rotation(l_foot_tf.rotation)
    .with_soft_extension(0.01);
    let _ = solve_two_bone_ik(rig, local, model, &l_ik);

    let r_ik = TwoBoneIkConfig::new(
        cfg.right_leg[0],
        cfg.right_leg[1],
        cfg.right_leg[2],
        target_r,
        r_knee_pos + cfg.knee_pole_offset,
    )
    .with_target_rotation(r_foot_tf.rotation)
    .with_soft_extension(0.01);
    let _ = solve_two_bone_ik(rig, local, model, &r_ik);
}

/// Parameters for [`apply_orientation_warp`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrientationWarpConfig<'a> {
    /// Pelvis / lower-body root bone rotated toward the locomotion velocity direction.
    pub hips_bone: usize,
    /// Upper-body spine bones counter-rotated so the chest continues facing the aim direction.
    pub spine_bones: &'a [usize],
    /// Signed horizontal yaw angle in radians between authored clip travel direction and actual
    /// movement direction relative to character facing.
    pub warp_yaw: f32,
    /// Maximum allowed absolute yaw warp in radians (default `1.05` rad ~ `60°`).
    pub max_warp_yaw: f32,
    /// Fraction of `warp_yaw` counter-rotated across `spine_bones` (`1.0` = chest stays 100% aimed forward).
    pub spine_counter_weight: f32,
}

impl<'a> OrientationWarpConfig<'a> {
    /// Creates an orientation-warping configuration for `hips_bone` and `spine_bones`.
    pub const fn new(hips_bone: usize, spine_bones: &'a [usize], warp_yaw: f32) -> Self {
        Self {
            hips_bone,
            spine_bones,
            warp_yaw,
            max_warp_yaw: 1.05,
            spine_counter_weight: 1.0,
        }
    }
}

/// Rotates `cfg.hips_bone` horizontally into the velocity direction while counter-rotating
/// `cfg.spine_bones` smoothly so the upper body keeps its facing orientation (`0` allocations).
pub fn apply_orientation_warp(
    rig: &Rig,
    local: &mut LocalPose,
    model: &mut ModelPose,
    cfg: &OrientationWarpConfig<'_>,
) {
    if cfg.hips_bone >= rig.bone_count() || !cfg.warp_yaw.is_finite() {
        return;
    }
    let max_yaw = cfg.max_warp_yaw.max(0.0);
    let yaw = cfg.warp_yaw.clamp(-max_yaw, max_yaw);
    if yaw.abs() <= 1e-7 {
        return;
    }

    let hips_model_rot =
        safe_normalize_quat(Quat::from_rotation_y(yaw) * model.transform(cfg.hips_bone).rotation);
    set_bone_model_rotation_weighted(rig, local, model, cfg.hips_bone, hips_model_rot, 1.0);

    if cfg.spine_bones.is_empty() {
        return;
    }
    let counter_total = -yaw * cfg.spine_counter_weight.clamp(0.0, 1.5);
    let per_spine = counter_total / (cfg.spine_bones.len() as f32);
    let counter_q = Quat::from_rotation_y(per_spine);
    for &sb in cfg.spine_bones {
        if sb < rig.bone_count() {
            let cur_rot = model.transform(sb).rotation;
            let target_rot = safe_normalize_quat(counter_q * cur_rot);
            set_bone_model_rotation_weighted(rig, local, model, sb, target_rot, 1.0);
        }
    }
}
