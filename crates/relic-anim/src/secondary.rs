//! Secondary motion and procedural bone constraints:
//!
//! * [`apply_twist_bone`] & [`apply_twist_chain`] — swing-twist decomposition distributing forearm,
//!   upper-arm, or thigh longitudinal roll smoothly across helper twist bones.
//! * [`SpringBoneChain`], [`SpringBoneConfig`], and [`SpringBoneCollider`] — deterministic
//!   fixed-substep (`<= 1/120 s`) damped spring chains with gravity, wind, character-movement
//!   inertia, angular cone limits, and sphere/capsule collider push-out (for hair, capes, straps).

use glam::{Quat, Vec3};

use crate::math::{
    clamp_dir_to_cone, quat_from_scaled_angle_axis, quat_to_scaled_angle_axis, safe_normalize_quat,
    swing_twist_decomposition,
};
use crate::pose::{LocalPose, ModelPose};
use crate::rig::Rig;

/// Maximum deterministic integration substep for [`SpringBoneChain`] (`1/120 s`).
const MAX_SPRING_BONE_SUBSTEP: f32 = 1.0 / 120.0;
/// Cap on substeps per frame to prevent spiral-of-death on large hitches.
const MAX_SPRING_BONE_STEPS_PER_FRAME: usize = 16;

/// Helper bone index and twist share weight for [`apply_twist_chain`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwistHelper {
    /// Target twist helper bone index in [`Rig`].
    pub bone: usize,
    /// Fraction of extracted longitudinal twist applied to this helper (e.g. `0.5`).
    pub weight: f32,
}

impl TwistHelper {
    /// Creates a twist helper specification.
    #[inline]
    pub const fn new(bone: usize, weight: f32) -> Self {
        Self { bone, weight }
    }
}

/// Extracts `source_bone`'s longitudinal roll relative to its bind rotation around `local_twist_axis`
/// via swing-twist decomposition and applies `weight * twist` onto `twist_bone` in `local`.
pub fn apply_twist_bone(
    rig: &Rig,
    local: &mut LocalPose,
    source_bone: usize,
    twist_bone: usize,
    local_twist_axis: Vec3,
    weight: f32,
) {
    apply_twist_chain(
        rig,
        local,
        source_bone,
        &[TwistHelper::new(twist_bone, weight)],
        local_twist_axis,
    );
}

/// Distributes `source_bone`'s longitudinal twist around `local_twist_axis` across multiple
/// `helpers` (`0` allocations).
pub fn apply_twist_chain(
    rig: &Rig,
    local: &mut LocalPose,
    source_bone: usize,
    helpers: &[TwistHelper],
    local_twist_axis: Vec3,
) {
    if source_bone >= rig.bone_count() || helpers.is_empty() {
        return;
    }
    let Some(src_tf) = local.get(source_bone).copied() else {
        return;
    };
    let bind_src = rig.bind_transform(source_bone);
    let delta_rot = safe_normalize_quat(bind_src.rotation.conjugate() * src_tf.rotation);
    let (_swing, twist) = swing_twist_decomposition(delta_rot, local_twist_axis);
    let twist_aa = quat_to_scaled_angle_axis(twist);

    for helper in helpers {
        if helper.bone >= rig.bone_count() || !helper.weight.is_finite() {
            continue;
        }
        let bind_helper = rig.bind_transform(helper.bone);
        let scaled_twist = quat_from_scaled_angle_axis(twist_aa * helper.weight);
        if let Some(dst) = local.get_mut(helper.bone) {
            dst.rotation = safe_normalize_quat(bind_helper.rotation * scaled_twist);
        }
    }
}

/// Model-space collision primitive preventing [`SpringBoneChain`] joints from penetrating the body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpringBoneCollider {
    /// Sphere centered at `center` with `radius` in model space.
    Sphere {
        /// Model-space sphere center.
        center: Vec3,
        /// Sphere radius (`>= 0.0`).
        radius: f32,
    },
    /// Line-swept sphere between `start` and `end` with `radius` in model space.
    Capsule {
        /// Model-space segment start.
        start: Vec3,
        /// Model-space segment end.
        end: Vec3,
        /// Capsule radius (`>= 0.0`).
        radius: f32,
    },
}

impl SpringBoneCollider {
    /// Creates a sphere collider.
    #[inline]
    pub const fn sphere(center: Vec3, radius: f32) -> Self {
        Self::Sphere { center, radius }
    }

    /// Creates a capsule collider from `start` to `end` with `radius`.
    #[inline]
    pub const fn capsule(start: Vec3, end: Vec3, radius: f32) -> Self {
        Self::Capsule { start, end, radius }
    }

    /// Pushes `point` (with joint `point_radius`) outside this collider, returning `(resolved_pos, Some(outward_normal))`
    /// when a penetration was corrected or `(point, None)` otherwise.
    #[inline]
    pub fn resolve_penetration(&self, point: Vec3, point_radius: f32) -> (Vec3, Option<Vec3>) {
        let r_extra = point_radius.max(0.0);
        match *self {
            Self::Sphere { center, radius } => {
                resolve_sphere(point, center, radius.max(0.0) + r_extra)
            }
            Self::Capsule { start, end, radius } => {
                let ab = end - start;
                let ab_len_sq = ab.length_squared();
                let closest = if ab_len_sq <= 1e-10 {
                    start
                } else {
                    let t = ((point - start).dot(ab) / ab_len_sq).clamp(0.0, 1.0);
                    start + ab * t
                };
                resolve_sphere(point, closest, radius.max(0.0) + r_extra)
            }
        }
    }
}

#[inline]
fn resolve_sphere(point: Vec3, center: Vec3, combined_radius: f32) -> (Vec3, Option<Vec3>) {
    if combined_radius <= 0.0 {
        return (point, None);
    }
    let delta = point - center;
    let dist_sq = delta.length_squared();
    if dist_sq >= combined_radius * combined_radius {
        return (point, None);
    }
    let normal = if dist_sq > 1e-12 {
        delta / dist_sq.sqrt()
    } else {
        Vec3::Y
    };
    (center + normal * combined_radius, Some(normal))
}

/// Physical parameters governing a [`SpringBoneChain`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpringBoneConfig {
    /// Restoring angular/positional stiffness toward the animated rest pose (`1/s^2`, default `160.0`).
    pub stiffness: f32,
    /// Exponential velocity damping rate (`1/s`, default `14.0`).
    pub damping: f32,
    /// Constant acceleration in model space (default `Vec3::new(0.0, -9.81, 0.0)`).
    pub gravity: Vec3,
    /// External wind acceleration in model space (default `Vec3::ZERO`).
    pub wind: Vec3,
    /// Character root-displacement inertia coupling (`0.0..=1.0`, default `0.75`).
    pub inertia: f32,
    /// Maximum angular cone deflection from the animated rest direction in radians (default `0.95`).
    pub max_cone_angle: f32,
    /// Collision sphere radius around each simulated child joint (default `0.03`).
    pub hit_radius: f32,
}

impl Default for SpringBoneConfig {
    fn default() -> Self {
        Self {
            stiffness: 160.0,
            damping: 14.0,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            wind: Vec3::ZERO,
            inertia: 0.75,
            max_cone_angle: 0.95,
            hit_radius: 0.03,
        }
    }
}

impl SpringBoneConfig {
    /// Creates default spring-bone settings suitable for hair, straps, or capes.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets restoring stiffness (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_stiffness(mut self, stiffness: f32) -> Self {
        self.stiffness = if stiffness > 0.0 { stiffness } else { 0.0 };
        self
    }

    /// Sets velocity damping (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_damping(mut self, damping: f32) -> Self {
        self.damping = if damping > 0.0 { damping } else { 0.0 };
        self
    }

    /// Sets model-space gravity acceleration.
    #[inline]
    #[must_use]
    pub const fn with_gravity(mut self, gravity: Vec3) -> Self {
        self.gravity = gravity;
        self
    }

    /// Sets model-space wind acceleration.
    #[inline]
    #[must_use]
    pub const fn with_wind(mut self, wind: Vec3) -> Self {
        self.wind = wind;
        self
    }

    /// Sets character-movement inertia coupling (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_inertia(mut self, inertia: f32) -> Self {
        self.inertia = inertia;
        self
    }

    /// Sets maximum angular cone deflection in radians (`0.0..=pi`).
    #[inline]
    #[must_use]
    pub const fn with_max_cone_angle(mut self, max_cone_angle: f32) -> Self {
        self.max_cone_angle = max_cone_angle;
        self
    }

    /// Sets per-joint collider push-out radius (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_hit_radius(mut self, hit_radius: f32) -> Self {
        self.hit_radius = if hit_radius > 0.0 { hit_radius } else { 0.0 };
        self
    }
}

/// Deterministic `dt`-driven damped spring bone chain (`[b_0, b_1, ..., b_m]`, `m >= 1` segments).
#[derive(Clone, Debug, PartialEq)]
pub struct SpringBoneChain {
    bones: Vec<usize>,
    config: SpringBoneConfig,
    sim_tips: Vec<Vec3>,
    tip_velocities: Vec<Vec3>,
    rest_local_dirs: Vec<Vec3>,
    segment_lengths: Vec<f32>,
    initialized: bool,
}

impl SpringBoneChain {
    /// Creates a spring-bone chain over ordered `bones` (`[root, child_1, ..., tip]`, length `>= 2`).
    pub fn new(bones: Vec<usize>, config: SpringBoneConfig) -> Self {
        let seg_count = bones.len().saturating_sub(1);
        Self {
            bones,
            config,
            sim_tips: vec![Vec3::ZERO; seg_count],
            tip_velocities: vec![Vec3::ZERO; seg_count],
            rest_local_dirs: vec![Vec3::NEG_Y; seg_count],
            segment_lengths: vec![0.1; seg_count],
            initialized: false,
        }
    }

    /// Mutable access to [`SpringBoneConfig`] (e.g. for updating dynamic wind gusts per frame).
    #[inline]
    pub fn config_mut(&mut self) -> &mut SpringBoneConfig {
        &mut self.config
    }

    /// Current [`SpringBoneConfig`].
    #[inline]
    pub fn config(&self) -> &SpringBoneConfig {
        &self.config
    }

    /// Simulated model-space tip positions of each segment (`bones[1..]`).
    #[inline]
    pub fn simulated_tips(&self) -> &[Vec3] {
        &self.sim_tips
    }

    /// Resets simulated state so the next [`Self::step`] snaps cleanly to the current pose.
    pub fn reset(&mut self) {
        self.initialized = false;
        self.tip_velocities.fill(Vec3::ZERO);
    }

    /// Imparts character world/model displacement `root_delta` so trailing hair/capes lag naturally
    /// behind sudden starts, stops, and jumps according to [`SpringBoneConfig::inertia`].
    pub fn apply_character_displacement(&mut self, root_delta: Vec3) {
        if !self.initialized || !root_delta.is_finite() {
            return;
        }
        let lag = -root_delta * self.config.inertia.clamp(0.0, 1.0);
        for tip in &mut self.sim_tips {
            *tip += lag;
        }
    }

    /// Steps the spring chain deterministically by `dt` seconds against `colliders`, writing solved
    /// rotations into `local` and `model` (`0` steady-state heap allocations).
    pub fn step(
        &mut self,
        dt: f32,
        rig: &Rig,
        local: &mut LocalPose,
        model: &mut ModelPose,
        colliders: &[SpringBoneCollider],
    ) {
        let seg_count = self.bones.len().saturating_sub(1);
        if seg_count == 0 {
            return;
        }
        for &b in &self.bones {
            if b >= rig.bone_count() {
                return;
            }
        }

        // Capture animated rest directions (in parent bone local space) and segment lengths BEFORE
        // overwriting `local`/`model` with simulated spring orientations.
        for k in 0..seg_count {
            let p_bone = self.bones[k];
            let c_bone = self.bones[k + 1];
            let p_tf = model.transform(p_bone);
            let c_tf = model.transform(c_bone);
            let offset = c_tf.position - p_tf.position;
            let len = offset.length();
            self.segment_lengths[k] = len.max(1e-4);
            let model_dir = if len > 1e-6 { offset / len } else { -Vec3::Y };
            let p_inv = safe_normalize_quat(p_tf.rotation).conjugate();
            self.rest_local_dirs[k] = (p_inv * model_dir).normalize_or(-Vec3::Y);
            if !self.initialized {
                self.sim_tips[k] = c_tf.position;
                self.tip_velocities[k] = Vec3::ZERO;
            }
        }
        self.initialized = true;

        if !dt.is_finite() || dt <= 0.0 {
            return;
        }

        let raw_steps = (dt / MAX_SPRING_BONE_SUBSTEP).ceil() as usize;
        let steps = raw_steps.clamp(1, MAX_SPRING_BONE_STEPS_PER_FRAME);
        let sub_dt = (dt / (steps as f32)).min(MAX_SPRING_BONE_SUBSTEP);
        let stiffness = self.config.stiffness.max(0.0);
        let damp_factor = (-self.config.damping.max(0.0) * sub_dt).exp();
        let ext_accel = self.config.gravity + self.config.wind;
        let max_cone = self.config.max_cone_angle.clamp(0.0, std::f32::consts::PI);
        let hit_r = self.config.hit_radius.max(0.0);

        for k in 0..seg_count {
            let p_bone = self.bones[k];
            let p_tf = model.transform(p_bone);
            let p_pos = p_tf.position;
            let len = self.segment_lengths[k];

            // Animated rest direction in current (post-parent-spring) model space.
            let rest_dir = (p_tf.rotation * self.rest_local_dirs[k]).normalize_or(-Vec3::Y);
            let rest_tip = p_pos + rest_dir * len;

            let mut tip = self.sim_tips[k];
            let mut vel = self.tip_velocities[k];

            for _ in 0..steps {
                let prev_tip = tip;
                let accel = (rest_tip - tip) * stiffness + ext_accel;
                vel = (vel + accel * sub_dt) * damp_factor;
                tip += vel * sub_dt;

                // Push out of all sphere/capsule colliders.
                for col in colliders {
                    let (pushed, maybe_n) = col.resolve_penetration(tip, hit_r);
                    if let Some(n) = maybe_n {
                        tip = pushed;
                        let vn = vel.dot(n);
                        if vn < 0.0 {
                            vel -= n * vn;
                        }
                    }
                }

                // Enforce angular cone limit around `rest_dir` and inextensible bone length `len`.
                let dir_raw = (tip - p_pos).try_normalize().unwrap_or(rest_dir);
                let dir_clamped = clamp_dir_to_cone(dir_raw, rest_dir, max_cone);
                let constrained_tip = p_pos + dir_clamped * len;

                // Project velocity onto tangent sphere & cone boundary so energy doesn't accumulate against stops.
                let radial_correction = constrained_tip - tip;
                if radial_correction.length_squared() > 1e-12 && sub_dt > 1e-7 {
                    vel = (constrained_tip - prev_tip) / sub_dt;
                    vel *= damp_factor;
                }
                tip = constrained_tip;
            }

            self.sim_tips[k] = tip;
            self.tip_velocities[k] = vel;

            // Rotate `p_bone` from its current child-pointing direction onto `(tip - p_pos)`.
            let c_cur_pos = model.transform(self.bones[k + 1]).position;
            let cur_dir = (c_cur_pos - p_pos).try_normalize().unwrap_or(rest_dir);
            let solved_dir = (tip - p_pos).try_normalize().unwrap_or(cur_dir);
            let delta_rot = spring_rotation_arc(cur_dir, solved_dir);
            let solved_model_rot = safe_normalize_quat(delta_rot * p_tf.rotation);

            let parent_of_p_rot = match rig.parent(p_bone) {
                Some(anc) => safe_normalize_quat(model.transform(anc).rotation),
                None => Quat::IDENTITY,
            };
            if let Some(slot) = local.get_mut(p_bone) {
                slot.rotation = safe_normalize_quat(parent_of_p_rot.conjugate() * solved_model_rot);
            }
            model.compute_subtree_from(rig, local, p_bone);
        }
    }
}

#[inline]
fn spring_rotation_arc(from: Vec3, to: Vec3) -> Quat {
    let dot = from.dot(to);
    if dot >= 1.0 - 1e-7 {
        Quat::IDENTITY
    } else if dot <= -1.0 + 1e-6 {
        Quat::from_axis_angle(crate::math::any_orthogonal_unit(from), std::f32::consts::PI)
    } else {
        safe_normalize_quat(Quat::from_rotation_arc(from, to))
    }
}
