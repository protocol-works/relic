//! Agent self-inspection and biomechanical quality auditing ([`audit_clip`],
//! [`audit_clip_with_thresholds`], [`ClipAuditReport`], [`ClipAuditThresholds`],
//! [`ClipAuditIssue`], [`JointLimitViolation`]) and of the transitions between clips
//! ([`audit_transitions`]).

mod transitions;

use std::fmt;

use relic_core::LoopMode;

use crate::clip::PoseClip;
use crate::humanoid::{HumanoidBone, HumanoidRig, JointAngleRange};
use crate::math::safe_normalize_quat;
use crate::pose::{LocalPose, ModelPose};

pub use transitions::{
    AuditedState, GroundMotion, TransitionAuditConfig, TransitionAuditReport, TransitionQuality,
    audit_transitions,
};

/// Configurable biomechanical quality thresholds for [`audit_clip_with_thresholds`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipAuditThresholds {
    /// Whether to enforce loop-seam continuity between `t = 0` and `t = duration` (default `true`).
    pub check_loop_seam: bool,
    /// Maximum allowed bone position jump at the loop seam in meters (default `0.005` m = `5 mm`).
    pub max_seam_pos_jump_m: f32,
    /// Maximum allowed bone rotation jump at the loop seam in degrees (default `1.0°`).
    pub max_seam_angle_jump_deg: f32,
    /// Maximum allowed peak local angular velocity before flagging a pop (default `900.0` deg/s).
    pub max_angular_velocity_deg_per_sec: f32,
    /// Numerical spline tolerance around [`crate::JointLimits`] in degrees (default `0.75°`).
    pub joint_limit_tolerance_deg: f32,
    /// Maximum allowed vertical spread of a planted foot during its stance phase (default `0.040` m).
    pub max_stance_height_range_m: f32,
    /// Maximum allowed ankle penetration below bind ankle height in meters (default `0.045` m).
    pub max_floor_penetration_m: f32,
    /// Minimum required swing foot clearance when `expected_ground_speed > 0.1` m/s (default `0.025` m).
    pub min_locomotion_swing_clearance_m: f32,
}

impl Default for ClipAuditThresholds {
    fn default() -> Self {
        Self {
            check_loop_seam: true,
            max_seam_pos_jump_m: 0.005,
            max_seam_angle_jump_deg: 1.0,
            max_angular_velocity_deg_per_sec: 900.0,
            joint_limit_tolerance_deg: 0.75,
            max_stance_height_range_m: 0.040,
            max_floor_penetration_m: 0.045,
            min_locomotion_swing_clearance_m: 0.025,
        }
    }
}

/// Anatomical degree-of-freedom axis reported in a [`JointLimitViolation`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum JointAxis {
    /// Sagittal flexion / extension (`pitch_deg`).
    Pitch,
    /// Frontal abduction / raise / lateral roll (`abduct_deg`).
    AbductOrRoll,
    /// Transverse axial twist / yaw (`twist_deg`).
    Twist,
}

impl fmt::Display for JointAxis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pitch => f.write_str("pitch"),
            Self::AbductOrRoll => f.write_str("abduct/roll"),
            Self::Twist => f.write_str("twist"),
        }
    }
}

/// Worst anatomical limit violation recorded for a `(bone, axis)` pair across a clip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointLimitViolation {
    /// Semantic humanoid bone that exceeded its anatomical range.
    pub bone: HumanoidBone,
    /// Violated anatomical degree-of-freedom axis.
    pub axis: JointAxis,
    /// Observed angle in degrees at the worst instant.
    pub observed_deg: f32,
    /// Allowed `[min_deg, max_deg]` anatomical range.
    pub allowed: JointAngleRange,
    /// Magnitude of excess beyond `allowed` in degrees (`> 0.0`).
    pub excess_deg: f32,
    /// Timestamp in seconds where the worst violation occurred.
    pub time: f32,
}

impl fmt::Display for JointLimitViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:?} {} {:.1} deg outside [{:.1}, {:.1}] deg (excess {:.1} deg @ t={:.2}s)",
            self.bone,
            self.axis,
            self.observed_deg,
            self.allowed.min_deg,
            self.allowed.max_deg,
            self.excess_deg,
            self.time
        )
    }
}

/// Actionable biomechanical defect flagged by [`audit_clip`].
#[derive(Clone, Debug, PartialEq)]
pub enum ClipAuditIssue {
    /// Clip duration is zero or non-finite.
    InvalidDuration(f32),
    /// Discontinuity between `t = 0` and `t = duration` will visibly pop when looping.
    LoopSeamDiscontinuity {
        /// Worst position jump across bones in meters.
        pos_jump_m: f32,
        /// Worst rotation jump across bones in degrees.
        angle_jump_deg: f32,
        /// Bone name exhibiting the largest jump.
        bone_name: String,
    },
    /// Frame-to-frame angular velocity exceeded perceptual pop threshold.
    AngularVelocityPop {
        /// Peak angular speed in degrees/second.
        peak_deg_per_sec: f32,
        /// Bone name where the pop occurred.
        bone_name: String,
        /// Timestamp in seconds of the pop.
        time: f32,
    },
    /// A humanoid joint bent beyond human anatomical limits (e.g. backward knee or elbow).
    AnatomicalLimitExceeded(JointLimitViolation),
    /// Stance-phase foot drifted vertically too far or tunneled below the ground plane.
    UnstableStanceFoot {
        /// `"LeftFoot"` or `"RightFoot"`.
        foot: &'static str,
        /// Observed stance-phase vertical spread in meters.
        stance_range_m: f32,
        /// Worst downward floor penetration below bind ankle height in meters (`>= 0.0`).
        floor_penetration_m: f32,
    },
    /// `expected_ground_speed > 0.1` m/s was specified, but feet never lifted/strode cleanly.
    InsufficientLocomotionStride {
        /// Observed vertical swing clearance in meters.
        swing_clearance_m: f32,
        /// Observed longitudinal stride span in meters.
        stride_span_m: f32,
    },
}

impl fmt::Display for ClipAuditIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDuration(d) => write!(f, "invalid clip duration ({d:.4}s)"),
            Self::LoopSeamDiscontinuity {
                pos_jump_m,
                angle_jump_deg,
                bone_name,
            } => write!(
                f,
                "loop seam pop on '{bone_name}': pos jump {pos_jump_m:.4}m, angle jump {angle_jump_deg:.2} deg"
            ),
            Self::AngularVelocityPop {
                peak_deg_per_sec,
                bone_name,
                time,
            } => write!(
                f,
                "angular velocity pop on '{bone_name}': {peak_deg_per_sec:.1} deg/s @ t={time:.2}s"
            ),
            Self::AnatomicalLimitExceeded(v) => write!(f, "joint limit violation: {v}"),
            Self::UnstableStanceFoot {
                foot,
                stance_range_m,
                floor_penetration_m,
            } => write!(
                f,
                "unstable stance on {foot}: vertical range {stance_range_m:.3}m, floor penetration {floor_penetration_m:.3}m"
            ),
            Self::InsufficientLocomotionStride {
                swing_clearance_m,
                stride_span_m,
            } => write!(
                f,
                "insufficient locomotion stride: swing clearance {swing_clearance_m:.3}m, stride span {stride_span_m:.3}m"
            ),
        }
    }
}

/// Self-inspection report produced by [`audit_clip`].
#[derive(Clone, Debug, PartialEq)]
pub struct ClipAuditReport {
    /// Audited clip name.
    pub clip_name: String,
    /// Audited clip duration in seconds.
    pub duration: f32,
    /// Expected character ground travel speed in meters/second supplied to [`audit_clip`].
    pub expected_ground_speed: f32,
    /// Maximum position jump between `t = 0` and `t = duration` across all bones (meters).
    pub max_seam_pos_jump_m: f32,
    /// Maximum rotation jump between `t = 0` and `t = duration` across all bones (degrees).
    pub max_seam_angle_jump_deg: f32,
    /// Peak local angular velocity across the entire clip (degrees/second).
    pub peak_angular_velocity_deg_per_sec: f32,
    /// Bone name that reached [`Self::peak_angular_velocity_deg_per_sec`].
    pub peak_velocity_bone: String,
    /// Timestamp in seconds of [`Self::peak_angular_velocity_deg_per_sec`].
    pub peak_velocity_time: f32,
    /// Worst anatomical joint-limit excess in degrees (`0.0` when all joints stay inside bounds).
    pub max_limit_excess_deg: f32,
    /// Detailed per-`(bone, axis)` anatomical violations.
    pub joint_limit_violations: Vec<JointLimitViolation>,
    /// Vertical spread of the left foot during its lower stance window in meters.
    pub left_stance_height_range_m: f32,
    /// Vertical spread of the right foot during its lower stance window in meters.
    pub right_stance_height_range_m: f32,
    /// Peak vertical swing clearance above stance height across both feet in meters.
    pub max_foot_swing_clearance_m: f32,
    /// Estimated implied ground speed from foot longitudinal excursion in meters/second.
    pub estimated_ground_speed_mps: f32,
    /// List of actionable issues (`empty` when [`Self::is_clean`] is `true`).
    pub issues: Vec<ClipAuditIssue>,
}

impl ClipAuditReport {
    /// Returns `true` when zero seam, velocity-pop, joint-limit, or stance issues were detected.
    #[inline]
    pub fn is_clean(&self) -> bool {
        self.issues.is_empty()
    }
}

impl fmt::Display for ClipAuditReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let status = if self.is_clean() { "CLEAN" } else { "ISSUES" };
        writeln!(
            f,
            "ClipAuditReport(\"{}\", duration={:.2}s, status={status}):",
            self.clip_name, self.duration
        )?;
        writeln!(
            f,
            "  loop seam jump: {:.4} m, {:.2} deg",
            self.max_seam_pos_jump_m, self.max_seam_angle_jump_deg
        )?;
        writeln!(
            f,
            "  peak angular vel: {:.1} deg/s ({} @ {:.2}s)",
            self.peak_angular_velocity_deg_per_sec,
            self.peak_velocity_bone,
            self.peak_velocity_time
        )?;
        writeln!(
            f,
            "  joint limits: {} violations (max excess {:.2} deg)",
            self.joint_limit_violations.len(),
            self.max_limit_excess_deg
        )?;
        writeln!(
            f,
            "  foot stance range: L={:.3} m, R={:.3} m (swing clearance={:.3} m, est speed={:.2} m/s)",
            self.left_stance_height_range_m,
            self.right_stance_height_range_m,
            self.max_foot_swing_clearance_m,
            self.estimated_ground_speed_mps
        )?;
        for issue in &self.issues {
            writeln!(f, "  - {issue}")?;
        }
        Ok(())
    }
}

/// Audits `clip` on `humanoid` using default biomechanical [`ClipAuditThresholds`].
pub fn audit_clip(
    humanoid: &HumanoidRig,
    clip: &PoseClip,
    expected_ground_speed: f32,
) -> ClipAuditReport {
    audit_clip_with_thresholds(
        humanoid,
        clip,
        expected_ground_speed,
        &ClipAuditThresholds::default(),
    )
}

/// Audits `clip` on `humanoid` against custom [`ClipAuditThresholds`].
pub fn audit_clip_with_thresholds(
    humanoid: &HumanoidRig,
    clip: &PoseClip,
    expected_ground_speed: f32,
    thresholds: &ClipAuditThresholds,
) -> ClipAuditReport {
    let rig = humanoid.rig();
    let bone_count = rig.bone_count();

    if !clip.duration.is_finite() || clip.duration <= 1e-6 || bone_count == 0 {
        let mut issues = Vec::new();
        if !clip.duration.is_finite() || clip.duration <= 1e-6 {
            issues.push(ClipAuditIssue::InvalidDuration(clip.duration));
        }
        return ClipAuditReport {
            clip_name: clip.name.clone(),
            duration: clip.duration,
            expected_ground_speed,
            max_seam_pos_jump_m: 0.0,
            max_seam_angle_jump_deg: 0.0,
            peak_angular_velocity_deg_per_sec: 0.0,
            peak_velocity_bone: String::new(),
            peak_velocity_time: 0.0,
            max_limit_excess_deg: 0.0,
            joint_limit_violations: Vec::new(),
            left_stance_height_range_m: 0.0,
            right_stance_height_range_m: 0.0,
            max_foot_swing_clearance_m: 0.0,
            estimated_ground_speed_mps: 0.0,
            issues,
        };
    }

    let mut issues = Vec::new();

    // 1. Loop seam continuity between t = 0 and t = duration.
    let mut pose_start = LocalPose::from_rig(rig);
    let mut pose_end = LocalPose::from_rig(rig);
    clip.sample_into(rig, 0.0, LoopMode::Once, &mut pose_start);
    clip.sample_into(rig, clip.duration, LoopMode::Once, &mut pose_end);

    let mut max_seam_pos_jump_m = 0.0_f32;
    let mut max_seam_angle_jump_deg = 0.0_f32;
    let mut worst_seam_bone = 0_usize;
    for b in 0..bone_count {
        if let (Some(tf0), Some(tf1)) = (pose_start.get(b), pose_end.get(b)) {
            let dp = tf0.position.distance(tf1.position);
            let da = quat_angle_deg(tf0.rotation, tf1.rotation);
            if dp > max_seam_pos_jump_m || da > max_seam_angle_jump_deg {
                if da > max_seam_angle_jump_deg || dp > max_seam_pos_jump_m + 1e-4 {
                    worst_seam_bone = b;
                }
                max_seam_pos_jump_m = max_seam_pos_jump_m.max(dp);
                max_seam_angle_jump_deg = max_seam_angle_jump_deg.max(da);
            }
        }
    }
    if thresholds.check_loop_seam
        && (max_seam_pos_jump_m > thresholds.max_seam_pos_jump_m
            || max_seam_angle_jump_deg > thresholds.max_seam_angle_jump_deg)
    {
        issues.push(ClipAuditIssue::LoopSeamDiscontinuity {
            pos_jump_m: max_seam_pos_jump_m,
            angle_jump_deg: max_seam_angle_jump_deg,
            bone_name: rig.bone_name(worst_seam_bone).unwrap_or("bone").to_owned(),
        });
    }

    // 2. Dense 120 Hz sweep for angular velocity pops, anatomical limits, and foot trajectories.
    let steps = ((clip.duration * 120.0).ceil() as usize).clamp(24, 2400);
    let dt = clip.duration / (steps as f32);

    let mut prev_pose = pose_start;
    let mut cur_pose = LocalPose::from_rig(rig);
    let mut model = ModelPose::from_rig(rig);

    let mut peak_omega = 0.0_f32;
    let mut peak_bone = 0_usize;
    let mut peak_time = 0.0_f32;

    let mut worst_violations: [Option<JointLimitViolation>; HumanoidBone::COUNT * 3] =
        [None; HumanoidBone::COUNT * 3];

    let l_foot_bone = humanoid.bone(HumanoidBone::LeftFoot);
    let r_foot_bone = humanoid.bone(HumanoidBone::RightFoot);
    let hips_bone = humanoid.bone(HumanoidBone::Hips);
    let mut l_foot_y = Vec::with_capacity(steps + 1);
    let mut r_foot_y = Vec::with_capacity(steps + 1);
    let mut l_foot_z_rel = Vec::with_capacity(steps + 1);
    let mut r_foot_z_rel = Vec::with_capacity(steps + 1);

    for k in 0..=steps {
        let t = (k as f32) * dt;
        clip.sample_into(rig, t.min(clip.duration), LoopMode::Once, &mut cur_pose);

        if k > 0 && dt > 1e-7 {
            for b in 0..bone_count {
                if let (Some(p0), Some(p1)) = (prev_pose.get(b), cur_pose.get(b)) {
                    let omega = quat_angle_deg(p0.rotation, p1.rotation) / dt;
                    if omega > peak_omega {
                        peak_omega = omega;
                        peak_bone = b;
                        peak_time = t;
                    }
                }
            }
        }

        // Check anatomical joint limits across all mapped humanoid bones.
        for hb in HumanoidBone::ALL {
            let Some([p, a, tw]) = humanoid.decode_bone_angles(hb, &cur_pose) else {
                continue;
            };
            let lim = humanoid.joint_limits().limit(hb);
            for (axis_idx, (axis, val, range)) in [
                (JointAxis::Pitch, p, lim.pitch_deg),
                (JointAxis::AbductOrRoll, a, lim.abduct_deg),
                (JointAxis::Twist, tw, lim.twist_deg),
            ]
            .into_iter()
            .enumerate()
            {
                let excess = range.signed_excess_deg(val).abs();
                if excess > thresholds.joint_limit_tolerance_deg {
                    let slot = &mut worst_violations[hb.index() * 3 + axis_idx];
                    if slot.is_none_or(|prev| excess > prev.excess_deg) {
                        *slot = Some(JointLimitViolation {
                            bone: hb,
                            axis,
                            observed_deg: val,
                            allowed: range,
                            excess_deg: excess,
                            time: t,
                        });
                    }
                }
            }
        }

        model.compute_from(rig, &cur_pose);
        let hips_z = hips_bone.map_or(0.0, |hb| model.transform(hb).position.z);
        if let Some(lf) = l_foot_bone {
            let pos = model.transform(lf).position;
            l_foot_y.push(pos.y);
            l_foot_z_rel.push(pos.z - hips_z);
        }
        if let Some(rf) = r_foot_bone {
            let pos = model.transform(rf).position;
            r_foot_y.push(pos.y);
            r_foot_z_rel.push(pos.z - hips_z);
        }

        prev_pose.copy_from(&cur_pose);
    }

    let peak_velocity_bone = rig.bone_name(peak_bone).unwrap_or("bone").to_owned();
    if peak_omega > thresholds.max_angular_velocity_deg_per_sec {
        issues.push(ClipAuditIssue::AngularVelocityPop {
            peak_deg_per_sec: peak_omega,
            bone_name: peak_velocity_bone.clone(),
            time: peak_time,
        });
    }

    let mut joint_limit_violations = Vec::new();
    let mut max_limit_excess_deg = 0.0_f32;
    for v in worst_violations.into_iter().flatten() {
        max_limit_excess_deg = max_limit_excess_deg.max(v.excess_deg);
        issues.push(ClipAuditIssue::AnatomicalLimitExceeded(v));
        joint_limit_violations.push(v);
    }

    // 4. Stance-phase foot-height consistency & locomotion stride verification.
    let bind_ankle_y = humanoid.bind_ankle_height();
    let is_locomotion = expected_ground_speed.is_finite() && expected_ground_speed > 0.10;
    let stance_fraction = if !is_locomotion {
        1.0
    } else if expected_ground_speed >= 2.2 {
        0.22
    } else {
        0.28
    };

    let (left_stance_range, l_pen, l_clear) =
        analyze_foot_heights(&l_foot_y, bind_ankle_y, stance_fraction);
    let (right_stance_range, r_pen, r_clear) =
        analyze_foot_heights(&r_foot_y, bind_ankle_y, stance_fraction);

    if !l_foot_y.is_empty()
        && (left_stance_range > thresholds.max_stance_height_range_m
            || l_pen > thresholds.max_floor_penetration_m)
    {
        issues.push(ClipAuditIssue::UnstableStanceFoot {
            foot: "LeftFoot",
            stance_range_m: left_stance_range,
            floor_penetration_m: l_pen,
        });
    }
    if !r_foot_y.is_empty()
        && (right_stance_range > thresholds.max_stance_height_range_m
            || r_pen > thresholds.max_floor_penetration_m)
    {
        issues.push(ClipAuditIssue::UnstableStanceFoot {
            foot: "RightFoot",
            stance_range_m: right_stance_range,
            floor_penetration_m: r_pen,
        });
    }

    let max_foot_swing_clearance_m = l_clear.max(r_clear);
    let l_stride = span_of(&l_foot_z_rel);
    let r_stride = span_of(&r_foot_z_rel);
    let avg_stride = 0.5 * (l_stride + r_stride);
    // Full two-step cycle covers ~2 * stride_span along ground.
    let estimated_ground_speed_mps = (2.0 * avg_stride) / clip.duration.max(1e-4);

    if is_locomotion
        && (!l_foot_y.is_empty() || !r_foot_y.is_empty())
        && (max_foot_swing_clearance_m < thresholds.min_locomotion_swing_clearance_m
            || avg_stride < 0.06)
    {
        issues.push(ClipAuditIssue::InsufficientLocomotionStride {
            swing_clearance_m: max_foot_swing_clearance_m,
            stride_span_m: avg_stride,
        });
    }

    ClipAuditReport {
        clip_name: clip.name.clone(),
        duration: clip.duration,
        expected_ground_speed,
        max_seam_pos_jump_m,
        max_seam_angle_jump_deg,
        peak_angular_velocity_deg_per_sec: peak_omega,
        peak_velocity_bone,
        peak_velocity_time: peak_time,
        max_limit_excess_deg,
        joint_limit_violations,
        left_stance_height_range_m: left_stance_range,
        right_stance_height_range_m: right_stance_range,
        max_foot_swing_clearance_m,
        estimated_ground_speed_mps,
        issues,
    }
}

#[inline]
fn quat_angle_deg(a: glam::Quat, b: glam::Quat) -> f32 {
    let na = safe_normalize_quat(a);
    let nb = safe_normalize_quat(b);
    let dot = na.dot(nb).abs().clamp(0.0, 1.0);
    (2.0 * dot.acos()).to_degrees()
}

fn analyze_foot_heights(
    heights: &[f32],
    bind_ankle_y: f32,
    stance_fraction: f32,
) -> (f32, f32, f32) {
    if heights.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut sorted = heights.to_vec();
    sorted.sort_by(f32::total_cmp);
    let min_y = sorted[0];
    let max_y = sorted[sorted.len() - 1];
    let count = ((sorted.len() as f32 * stance_fraction.clamp(0.1, 1.0)).ceil() as usize)
        .clamp(1, sorted.len());
    let stance_range = sorted[count - 1] - sorted[0];
    let penetration = (bind_ankle_y - min_y).max(0.0);
    let swing_clearance = (max_y - sorted[count / 2]).max(0.0);
    (stance_range, penetration, swing_clearance)
}

fn span_of(vals: &[f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for &v in vals {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    (hi - lo).max(0.0)
}
