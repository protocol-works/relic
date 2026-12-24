//! Degree-based, right-handed-safe anatomical [`PoseBuilder`] DSL ([`LegPose`], [`ArmPose`]).
//!
//! Eliminates raw quaternion axis/sign guesswork:
//! * Forward swings, forward torso lean, upward look pitch, knee backward bend, elbow forward bend,
//!   and outward limb abduction/raise are **always positive degrees** across both [`Side::Left`]
//!   and [`Side::Right`].
//! * Lateral pelvis shift (`hips_offset.x`), pelvic sway/twist, torso side-lean/chest-twist, and
//!   head yaw/tilt are positive toward [`Side::Right`] and negative toward [`Side::Left`], so
//!   [`PoseBuilder::mirror_left_right`] reflects any pose across the sagittal plane with exact
//!   geometric symmetry.

use glam::{Quat, Vec3};

use crate::hand_pose::HandPose;
use crate::humanoid::{HumanoidBone, HumanoidRig, Side};
use crate::pose::LocalPose;

/// Semantic degree-based pose for one leg (`Thigh`, `Calf`, `Foot`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LegPose {
    /// Thigh sagittal swing in degrees (`+` swings leg forward `+Z`, `-` extends leg backward `-Z`).
    pub hip_swing_deg: f32,
    /// Thigh frontal abduction in degrees (`+` abducts outward away from midline, `-` crosses inward).
    pub hip_abduct_deg: f32,
    /// Knee flexion in degrees (`0°` = straight, `+90°` = bent backward 90°; clamped `>= 0°` anatomically).
    pub knee_bend_deg: f32,
    /// Ankle pitch in degrees (`+` dorsiflexion lifting toes up, `-` plantarflexion pointing toes down).
    pub ankle_pitch_deg: f32,
}

impl LegPose {
    /// Creates a neutral straight [`LegPose`] (`0°` on all joints).
    #[inline]
    pub const fn new() -> Self {
        Self {
            hip_swing_deg: 0.0,
            hip_abduct_deg: 0.0,
            knee_bend_deg: 0.0,
            ankle_pitch_deg: 0.0,
        }
    }

    /// Sets forward (`+`) / backward (`-`) hip swing in degrees.
    #[inline]
    #[must_use]
    pub const fn with_hip_swing_deg(mut self, deg: f32) -> Self {
        self.hip_swing_deg = deg;
        self
    }

    /// Sets outward (`+`) / inward (`-`) hip abduction in degrees.
    #[inline]
    #[must_use]
    pub const fn with_hip_abduct_deg(mut self, deg: f32) -> Self {
        self.hip_abduct_deg = deg;
        self
    }

    /// Sets backward knee bend in degrees (`0°..=145°`).
    #[inline]
    #[must_use]
    pub const fn with_knee_bend_deg(mut self, deg: f32) -> Self {
        self.knee_bend_deg = deg;
        self
    }

    /// Sets ankle pitch (`+` toes up, `-` toes down) in degrees.
    #[inline]
    #[must_use]
    pub const fn with_ankle_pitch_deg(mut self, deg: f32) -> Self {
        self.ankle_pitch_deg = deg;
        self
    }

    /// Linearly interpolates all leg joint angles toward `other` by `t`.
    #[inline]
    #[must_use]
    pub fn lerp(self, other: Self, t: f32) -> Self {
        Self {
            hip_swing_deg: lerp_f32(self.hip_swing_deg, other.hip_swing_deg, t),
            hip_abduct_deg: lerp_f32(self.hip_abduct_deg, other.hip_abduct_deg, t),
            knee_bend_deg: lerp_f32(self.knee_bend_deg, other.knee_bend_deg, t),
            ankle_pitch_deg: lerp_f32(self.ankle_pitch_deg, other.ankle_pitch_deg, t),
        }
    }
}

/// Semantic degree-based pose for one arm (`UpperArm`, `Forearm`, `Twist`, `Hand`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ArmPose {
    /// Upper-arm sagittal swing in degrees (`+` swings arm forward `+Z`, `-` swings backward `-Z`).
    pub shoulder_swing_deg: f32,
    /// Upper-arm lateral raise in degrees (`0°` = hanging at side, `+90°` = horizontal T-pose, `-` = cross-chest).
    pub shoulder_raise_deg: f32,
    /// Elbow flexion in degrees (`0°` = straight, `+90°` = bent forward 90°; clamped `>= 0°` anatomically).
    pub elbow_bend_deg: f32,
    /// Forearm axial twist in degrees (`+` supination / palm out-up, `-` pronation / palm in-down).
    pub forearm_twist_deg: f32,
    /// Wrist pitch in degrees (`+` dorsal extension, `-` palmar flexion).
    pub wrist_pitch_deg: f32,
}

impl ArmPose {
    /// Creates a neutral hanging [`ArmPose`] (`0°` on all joints).
    #[inline]
    pub const fn new() -> Self {
        Self {
            shoulder_swing_deg: 0.0,
            shoulder_raise_deg: 0.0,
            elbow_bend_deg: 0.0,
            forearm_twist_deg: 0.0,
            wrist_pitch_deg: 0.0,
        }
    }

    /// Sets forward (`+`) / backward (`-`) shoulder swing in degrees.
    #[inline]
    #[must_use]
    pub const fn with_shoulder_swing_deg(mut self, deg: f32) -> Self {
        self.shoulder_swing_deg = deg;
        self
    }

    /// Sets outward (`+`) / inward (`-`) lateral shoulder raise in degrees.
    #[inline]
    #[must_use]
    pub const fn with_shoulder_raise_deg(mut self, deg: f32) -> Self {
        self.shoulder_raise_deg = deg;
        self
    }

    /// Sets forward elbow bend in degrees (`0°..=145°`).
    #[inline]
    #[must_use]
    pub const fn with_elbow_bend_deg(mut self, deg: f32) -> Self {
        self.elbow_bend_deg = deg;
        self
    }

    /// Sets forearm pronation (`-`) / supination (`+`) axial twist in degrees.
    #[inline]
    #[must_use]
    pub const fn with_forearm_twist_deg(mut self, deg: f32) -> Self {
        self.forearm_twist_deg = deg;
        self
    }

    /// Sets wrist extension (`+`) / flexion (`-`) pitch in degrees.
    #[inline]
    #[must_use]
    pub const fn with_wrist_pitch_deg(mut self, deg: f32) -> Self {
        self.wrist_pitch_deg = deg;
        self
    }

    /// Linearly interpolates all arm joint angles toward `other` by `t`.
    #[inline]
    #[must_use]
    pub fn lerp(self, other: Self, t: f32) -> Self {
        Self {
            shoulder_swing_deg: lerp_f32(self.shoulder_swing_deg, other.shoulder_swing_deg, t),
            shoulder_raise_deg: lerp_f32(self.shoulder_raise_deg, other.shoulder_raise_deg, t),
            elbow_bend_deg: lerp_f32(self.elbow_bend_deg, other.elbow_bend_deg, t),
            forearm_twist_deg: lerp_f32(self.forearm_twist_deg, other.forearm_twist_deg, t),
            wrist_pitch_deg: lerp_f32(self.wrist_pitch_deg, other.wrist_pitch_deg, t),
        }
    }
}

/// Ergonomic degree-based anatomical pose builder producing [`LocalPose`] buffers.
#[derive(Clone, Copy, Debug)]
pub struct PoseBuilder<'a> {
    humanoid: Option<&'a HumanoidRig>,
    pub(crate) hips_offset: Vec3,
    pub(crate) hips_sway_deg: f32,
    pub(crate) hips_twist_deg: f32,
    pub(crate) pelvis_tilt_deg: f32,
    pub(crate) lean_forward_deg: f32,
    pub(crate) lean_side_deg: f32,
    pub(crate) chest_twist_deg: f32,
    pub(crate) head_yaw_deg: f32,
    pub(crate) head_pitch_deg: f32,
    pub(crate) head_tilt_deg: f32,
    pub(crate) left_leg: LegPose,
    pub(crate) right_leg: LegPose,
    pub(crate) left_hip_twist_deg: f32,
    pub(crate) right_hip_twist_deg: f32,
    pub(crate) left_arm: ArmPose,
    pub(crate) right_arm: ArmPose,
    pub(crate) left_shoulder_twist_deg: f32,
    pub(crate) right_shoulder_twist_deg: f32,
    pub(crate) left_wrist_roll_deg: f32,
    pub(crate) right_wrist_roll_deg: f32,
    pub(crate) toe_bend_deg: [f32; 2],
    pub(crate) shoulder_lift_deg: [f32; 2],
    pub(crate) hands: [HandPose; 2],
    pub(crate) clamp_anatomy: bool,
}

impl Default for PoseBuilder<'static> {
    fn default() -> Self {
        Self::detached()
    }
}

impl<'a> PoseBuilder<'a> {
    /// Starts a neutral bind-relative [`PoseBuilder`] bound to `humanoid`.
    #[inline]
    pub const fn new(humanoid: &'a HumanoidRig) -> Self {
        Self {
            humanoid: Some(humanoid),
            ..Self::empty_fields()
        }
    }

    const fn empty_fields() -> Self {
        Self {
            humanoid: None,
            hips_offset: Vec3::ZERO,
            hips_sway_deg: 0.0,
            hips_twist_deg: 0.0,
            pelvis_tilt_deg: 0.0,
            lean_forward_deg: 0.0,
            lean_side_deg: 0.0,
            chest_twist_deg: 0.0,
            head_yaw_deg: 0.0,
            head_pitch_deg: 0.0,
            head_tilt_deg: 0.0,
            left_leg: LegPose::new(),
            right_leg: LegPose::new(),
            left_hip_twist_deg: 0.0,
            right_hip_twist_deg: 0.0,
            left_arm: ArmPose::new(),
            right_arm: ArmPose::new(),
            left_shoulder_twist_deg: 0.0,
            right_shoulder_twist_deg: 0.0,
            left_wrist_roll_deg: 0.0,
            right_wrist_roll_deg: 0.0,
            toe_bend_deg: [0.0; 2],
            shoulder_lift_deg: [0.0; 2],
            hands: [HandPose::new(); 2],
            clamp_anatomy: false,
        }
    }

    /// Sets the 3D pelvis translation delta from bind pose (`+x` toward [`Side::Right`], `+y` up, `+z` forward).
    #[inline]
    #[must_use]
    pub const fn hips_offset(mut self, offset: Vec3) -> Self {
        self.hips_offset = offset;
        self
    }

    /// Sets the vertical pelvis height offset `hips_offset.y` in meters (`+` bounce up, `-` crouch).
    #[inline]
    #[must_use]
    pub const fn hips_height_delta(mut self, delta_y: f32) -> Self {
        self.hips_offset.y = delta_y;
        self
    }

    /// Sets frontal-plane pelvic roll/sway in degrees (`+` tilts pelvis top toward [`Side::Right`]).
    #[inline]
    #[must_use]
    pub const fn hips_sway_deg(mut self, deg: f32) -> Self {
        self.hips_sway_deg = deg;
        self
    }

    /// Sets horizontal pelvic yaw/twist in degrees (`+` turns pelvis toward [`Side::Right`], advancing left hip).
    #[inline]
    #[must_use]
    pub const fn hips_twist_deg(mut self, deg: f32) -> Self {
        self.hips_twist_deg = deg;
        self
    }

    /// Sets sagittal pelvic pitch in degrees (`+` anterior forward tilt, `-` posterior backward tilt).
    #[inline]
    #[must_use]
    pub const fn pelvis_tilt_deg(mut self, deg: f32) -> Self {
        self.pelvis_tilt_deg = deg;
        self
    }

    /// Distributes upper-body forward (`+`) / backward (`-`) lean in degrees across `Spine` and `Chest`.
    #[inline]
    #[must_use]
    pub const fn lean_forward_deg(mut self, deg: f32) -> Self {
        self.lean_forward_deg = deg;
        self
    }

    /// Distributes upper-body lateral lean (`+` toward [`Side::Right`], `-` toward [`Side::Left`]) across `Spine` and `Chest`.
    #[inline]
    #[must_use]
    pub const fn lean_side_deg(mut self, deg: f32) -> Self {
        self.lean_side_deg = deg;
        self
    }

    /// Distributes upper-body axial yaw counter-rotation (`+` turns chest toward [`Side::Right`]) across `Spine` and `Chest`.
    #[inline]
    #[must_use]
    pub const fn chest_twist_deg(mut self, deg: f32) -> Self {
        self.chest_twist_deg = deg;
        self
    }

    /// Distributes head gaze `(yaw, pitch, tilt)` in degrees across `Neck` and `Head`
    /// (`+yaw` look right, `+pitch` look up, `+tilt` tilt right ear toward right shoulder).
    #[inline]
    #[must_use]
    pub const fn head_look_deg(mut self, yaw_deg: f32, pitch_deg: f32, tilt_deg: f32) -> Self {
        self.head_yaw_deg = yaw_deg;
        self.head_pitch_deg = pitch_deg;
        self.head_tilt_deg = tilt_deg;
        self
    }

    /// Configures `side`'s leg (`Thigh`, `Calf`, `Foot`) using semantic [`LegPose`] degrees.
    #[inline]
    #[must_use]
    pub const fn leg(mut self, side: Side, pose: LegPose) -> Self {
        match side {
            Side::Left => self.left_leg = pose,
            Side::Right => self.right_leg = pose,
        }
        self
    }

    /// Configures `side`'s arm (`UpperArm`, `Forearm`, `Twist`, `Hand`) using semantic [`ArmPose`] degrees.
    #[inline]
    #[must_use]
    pub const fn arm(mut self, side: Side, pose: ArmPose) -> Self {
        match side {
            Side::Left => self.left_arm = pose,
            Side::Right => self.right_arm = pose,
        }
        self
    }

    /// Sets optional axial upper-arm external (`+`) / internal (`-`) rotation in degrees (e.g. `+80°` raises bent forearm vertical for an overhead wave).
    #[inline]
    #[must_use]
    pub const fn shoulder_twist_deg(mut self, side: Side, deg: f32) -> Self {
        match side {
            Side::Left => self.left_shoulder_twist_deg = deg,
            Side::Right => self.right_shoulder_twist_deg = deg,
        }
        self
    }

    /// Sets optional frontal-plane wrist wave/deviation in degrees (`+` outward, `-` inward).
    #[inline]
    #[must_use]
    pub const fn wrist_roll_deg(mut self, side: Side, deg: f32) -> Self {
        match side {
            Side::Left => self.left_wrist_roll_deg = deg,
            Side::Right => self.right_wrist_roll_deg = deg,
        }
        self
    }

    /// Sets optional axial thigh external turnout (`+`) / internal turn-in (`-`) in degrees.
    #[inline]
    #[must_use]
    pub const fn hip_twist_deg(mut self, side: Side, deg: f32) -> Self {
        match side {
            Side::Left => self.left_hip_twist_deg = deg,
            Side::Right => self.right_hip_twist_deg = deg,
        }
        self
    }

    /// Bends the toes of `side` up at the ball of the foot by `deg` (rigs with a toe bone).
    #[inline]
    #[must_use]
    pub const fn toe_bend_deg(mut self, side: Side, deg: f32) -> Self {
        self.toe_bend_deg[side.index()] = deg;
        self
    }

    /// Lifts the shoulder of `side` by `deg` at the collarbone, as in a shrug.
    ///
    /// The collarbone also follows a raised arm by itself, so most poses need no lift. The
    /// direction of the upper arm never changes, only where it starts.
    #[inline]
    #[must_use]
    pub const fn shoulder_lift_deg(mut self, side: Side, deg: f32) -> Self {
        self.shoulder_lift_deg[side.index()] = deg;
        self
    }

    /// Sets the fingers of the `side` hand (rigs with finger bones).
    #[inline]
    #[must_use]
    pub const fn hand(mut self, side: Side, pose: HandPose) -> Self {
        self.hands[side.index()] = pose;
        self
    }

    /// Sets the fingers of both hands.
    #[inline]
    #[must_use]
    pub const fn hands(self, pose: HandPose) -> Self {
        self.hand(Side::Left, pose).hand(Side::Right, pose)
    }

    /// Requests anatomical [`crate::JointLimits`] clamping when [`Self::build`] produces the [`LocalPose`].
    #[inline]
    #[must_use]
    pub const fn clamped(mut self) -> Self {
        self.clamp_anatomy = true;
        self
    }

    /// Reflects this pose across the character's sagittal plane: swaps [`Side::Left`] and
    /// [`Side::Right`] limbs and negates lateral `X` pelvis shift, yaw/twist, and roll/lean/tilt.
    #[inline]
    #[must_use]
    pub const fn mirror_left_right(&self) -> Self {
        Self {
            humanoid: self.humanoid,
            hips_offset: Vec3::new(-self.hips_offset.x, self.hips_offset.y, self.hips_offset.z),
            hips_sway_deg: -self.hips_sway_deg,
            hips_twist_deg: -self.hips_twist_deg,
            pelvis_tilt_deg: self.pelvis_tilt_deg,
            lean_forward_deg: self.lean_forward_deg,
            lean_side_deg: -self.lean_side_deg,
            chest_twist_deg: -self.chest_twist_deg,
            head_yaw_deg: -self.head_yaw_deg,
            head_pitch_deg: self.head_pitch_deg,
            head_tilt_deg: -self.head_tilt_deg,
            left_leg: self.right_leg,
            right_leg: self.left_leg,
            left_hip_twist_deg: self.right_hip_twist_deg,
            right_hip_twist_deg: self.left_hip_twist_deg,
            left_arm: self.right_arm,
            right_arm: self.left_arm,
            left_shoulder_twist_deg: self.right_shoulder_twist_deg,
            right_shoulder_twist_deg: self.left_shoulder_twist_deg,
            left_wrist_roll_deg: self.right_wrist_roll_deg,
            right_wrist_roll_deg: self.left_wrist_roll_deg,
            toe_bend_deg: [self.toe_bend_deg[1], self.toe_bend_deg[0]],
            shoulder_lift_deg: [self.shoulder_lift_deg[1], self.shoulder_lift_deg[0]],
            hands: [self.hands[1], self.hands[0]],
            clamp_anatomy: self.clamp_anatomy,
        }
    }

    /// Linearly interpolates every anatomical channel between `self` and `other` by `t`.
    #[must_use]
    pub fn lerp(&self, other: &Self, t: f32) -> Self {
        Self {
            humanoid: self.humanoid.or(other.humanoid),
            hips_offset: self.hips_offset.lerp(other.hips_offset, t),
            hips_sway_deg: lerp_f32(self.hips_sway_deg, other.hips_sway_deg, t),
            hips_twist_deg: lerp_f32(self.hips_twist_deg, other.hips_twist_deg, t),
            pelvis_tilt_deg: lerp_f32(self.pelvis_tilt_deg, other.pelvis_tilt_deg, t),
            lean_forward_deg: lerp_f32(self.lean_forward_deg, other.lean_forward_deg, t),
            lean_side_deg: lerp_f32(self.lean_side_deg, other.lean_side_deg, t),
            chest_twist_deg: lerp_f32(self.chest_twist_deg, other.chest_twist_deg, t),
            head_yaw_deg: lerp_f32(self.head_yaw_deg, other.head_yaw_deg, t),
            head_pitch_deg: lerp_f32(self.head_pitch_deg, other.head_pitch_deg, t),
            head_tilt_deg: lerp_f32(self.head_tilt_deg, other.head_tilt_deg, t),
            left_leg: self.left_leg.lerp(other.left_leg, t),
            right_leg: self.right_leg.lerp(other.right_leg, t),
            left_hip_twist_deg: lerp_f32(self.left_hip_twist_deg, other.left_hip_twist_deg, t),
            right_hip_twist_deg: lerp_f32(self.right_hip_twist_deg, other.right_hip_twist_deg, t),
            left_arm: self.left_arm.lerp(other.left_arm, t),
            right_arm: self.right_arm.lerp(other.right_arm, t),
            left_shoulder_twist_deg: lerp_f32(
                self.left_shoulder_twist_deg,
                other.left_shoulder_twist_deg,
                t,
            ),
            right_shoulder_twist_deg: lerp_f32(
                self.right_shoulder_twist_deg,
                other.right_shoulder_twist_deg,
                t,
            ),
            left_wrist_roll_deg: lerp_f32(self.left_wrist_roll_deg, other.left_wrist_roll_deg, t),
            right_wrist_roll_deg: lerp_f32(
                self.right_wrist_roll_deg,
                other.right_wrist_roll_deg,
                t,
            ),
            toe_bend_deg: [0, 1].map(|i| lerp_f32(self.toe_bend_deg[i], other.toe_bend_deg[i], t)),
            shoulder_lift_deg: [0, 1]
                .map(|i| lerp_f32(self.shoulder_lift_deg[i], other.shoulder_lift_deg[i], t)),
            hands: [0, 1].map(|i| self.hands[i].lerp(other.hands[i], t)),
            clamp_anatomy: self.clamp_anatomy || other.clamp_anatomy,
        }
    }

    /// Evaluates this builder into a [`LocalPose`] (using the bound [`HumanoidRig`], or
    /// [`HumanoidRig::standard`] if constructed via [`PoseBuilder::detached`]).
    pub fn build(&self) -> LocalPose {
        match self.humanoid {
            Some(h) => self.build_for(h),
            None => {
                let standard = HumanoidRig::standard();
                self.build_for(&standard)
            }
        }
    }

    /// Evaluates this builder into a [`LocalPose`] for an explicit `humanoid` rig.
    pub fn build_for(&self, humanoid: &HumanoidRig) -> LocalPose {
        let mut pose = LocalPose::from_rig(humanoid.rig());
        self.write_into(humanoid, &mut pose);
        pose
    }

    /// Writes this pose directly into an existing `out` [`LocalPose`] (`0` allocations).
    pub fn write_into(&self, humanoid: &HumanoidRig, out: &mut LocalPose) {
        out.reset_to_bind(humanoid.rig());
        let rx = humanoid.right_x_sign();

        // Pelvis translation + rotation.
        if let Some(hips_idx) = humanoid.bone(HumanoidBone::Hips)
            && let Some(slot) = out.get_mut(hips_idx)
        {
            slot.position += Vec3::new(
                rx * self.hips_offset.x,
                self.hips_offset.y,
                self.hips_offset.z,
            );
        }
        set_rot(
            humanoid,
            out,
            HumanoidBone::Hips,
            self.pelvis_tilt_deg,
            self.hips_sway_deg,
            self.hips_twist_deg,
        );

        // Spine & Chest distributed lean + counter-twist (handles missing Spine or missing Chest gracefully).
        let has_spine = humanoid.bone(HumanoidBone::Spine).is_some();
        let has_chest = humanoid.bone(HumanoidBone::Chest).is_some();
        let (w_spine, w_chest) = match (has_spine, has_chest) {
            (true, true) => (0.45, 0.55),
            (true, false) => (1.0, 0.0),
            (false, true) => (0.0, 1.0),
            (false, false) => (0.0, 0.0),
        };
        let (tw_spine, tw_chest) = if has_spine && has_chest {
            (0.40, 0.60)
        } else {
            (w_spine, w_chest)
        };
        if has_spine {
            set_rot(
                humanoid,
                out,
                HumanoidBone::Spine,
                self.lean_forward_deg * w_spine,
                self.lean_side_deg * w_spine,
                self.chest_twist_deg * tw_spine,
            );
        }
        if has_chest {
            set_rot(
                humanoid,
                out,
                HumanoidBone::Chest,
                self.lean_forward_deg * w_chest,
                self.lean_side_deg * w_chest,
                self.chest_twist_deg * tw_chest,
            );
        }

        // Neck & Head distributed look-at.
        let has_neck = humanoid.bone(HumanoidBone::Neck).is_some();
        let has_head = humanoid.bone(HumanoidBone::Head).is_some();
        let (w_neck, w_head) = match (has_neck, has_head) {
            (true, true) => (0.38, 0.62),
            (true, false) => (1.0, 0.0),
            (false, true) => (0.0, 1.0),
            (false, false) => (0.0, 0.0),
        };
        if has_neck {
            set_rot(
                humanoid,
                out,
                HumanoidBone::Neck,
                self.head_pitch_deg * w_neck,
                self.head_tilt_deg * w_neck,
                self.head_yaw_deg * w_neck,
            );
        }
        if has_head {
            set_rot(
                humanoid,
                out,
                HumanoidBone::Head,
                self.head_pitch_deg * w_head,
                self.head_tilt_deg * w_head,
                self.head_yaw_deg * w_head,
            );
        }

        // Left & Right Legs.
        for (side, leg, hip_tw) in [
            (Side::Left, self.left_leg, self.left_hip_twist_deg),
            (Side::Right, self.right_leg, self.right_hip_twist_deg),
        ] {
            set_rot(
                humanoid,
                out,
                HumanoidBone::thigh(side),
                leg.hip_swing_deg,
                leg.hip_abduct_deg,
                hip_tw,
            );
            set_rot(
                humanoid,
                out,
                HumanoidBone::calf(side),
                leg.knee_bend_deg,
                0.0,
                0.0,
            );
            set_rot(
                humanoid,
                out,
                HumanoidBone::foot(side),
                leg.ankle_pitch_deg,
                0.0,
                0.0,
            );
        }

        // Left & Right Arms (distributing forearm twist across Forearm & Twist helper if Twist is child of Forearm).
        for (side, arm, sh_tw, wr_roll) in [
            (
                Side::Left,
                self.left_arm,
                self.left_shoulder_twist_deg,
                self.left_wrist_roll_deg,
            ),
            (
                Side::Right,
                self.right_arm,
                self.right_shoulder_twist_deg,
                self.right_wrist_roll_deg,
            ),
        ] {
            let carried = self.write_shoulder(humanoid, side, arm.shoulder_raise_deg, out);
            set_rot(
                humanoid,
                out,
                HumanoidBone::upper_arm(side),
                arm.shoulder_swing_deg,
                arm.shoulder_raise_deg - carried,
                sh_tw,
            );
            let (fore_tw, helper_tw) = match (
                humanoid.bone(HumanoidBone::forearm(side)),
                humanoid.bone(HumanoidBone::twist(side)),
            ) {
                (Some(f), Some(tw)) if humanoid.rig().is_ancestor(f, tw) => (
                    arm.forearm_twist_deg * 0.45,
                    Some(arm.forearm_twist_deg * 0.55),
                ),
                (_, Some(_)) => (arm.forearm_twist_deg, Some(arm.forearm_twist_deg * 0.55)),
                _ => (arm.forearm_twist_deg, None),
            };
            set_rot(
                humanoid,
                out,
                HumanoidBone::forearm(side),
                arm.elbow_bend_deg,
                0.0,
                fore_tw,
            );
            if let Some(htw) = helper_tw {
                set_rot(humanoid, out, HumanoidBone::twist(side), 0.0, 0.0, htw);
            }
            set_rot(
                humanoid,
                out,
                HumanoidBone::hand(side),
                arm.wrist_pitch_deg,
                wr_roll,
                0.0,
            );
        }

        for side in Side::ALL {
            let bend = self.toe_bend_deg[side.index()];
            if let Some(toe) = humanoid.toe(side)
                && bend.is_finite()
                && let Some(slot) = out.get_mut(toe)
            {
                let bend = bend.clamp(-35.0, 65.0).to_radians();
                slot.rotation = humanoid.turned_from_bind(toe, Quat::from_rotation_x(-bend));
            }
            humanoid.write_hand_pose(side, self.hands[side.index()], out);
        }
        if self.clamp_anatomy {
            humanoid.clamp_pose_to_anatomy(out);
        }
    }

    /// Turns the collarbone and returns the part of `raise_deg` it carries.
    ///
    /// Past the first 30 degrees the shoulder blade adds one degree for every two of the arm; about
    /// half of that shows as a rise of the collarbone.
    fn write_shoulder(
        &self,
        humanoid: &HumanoidRig,
        side: Side,
        raise_deg: f32,
        out: &mut LocalPose,
    ) -> f32 {
        let Some(clavicle) = humanoid.clavicle(side) else {
            return 0.0;
        };
        let rhythm = 0.18 * (raise_deg - 30.0).clamp(0.0, 150.0);
        let lift = (rhythm + self.shoulder_lift_deg[side.index()]).clamp(-12.0, 38.0);
        if !lift.is_finite() {
            return 0.0;
        }
        let outward = match side {
            Side::Left => humanoid.left_x_sign(),
            Side::Right => humanoid.right_x_sign(),
        };
        if let Some(slot) = out.get_mut(clavicle) {
            let turn = Quat::from_rotation_z(outward * lift.to_radians());
            slot.rotation = humanoid.turned_from_bind(clavicle, turn);
        }
        lift
    }
}

impl PoseBuilder<'static> {
    /// Creates a rig-independent [`PoseBuilder`] suitable for passing directly into [`crate::ClipBuilder::key`].
    #[inline]
    pub const fn detached() -> Self {
        Self::empty_fields()
    }
}

#[inline]
fn set_rot(
    humanoid: &HumanoidRig,
    out: &mut LocalPose,
    bone: HumanoidBone,
    pitch_deg: f32,
    abduct_deg: f32,
    twist_deg: f32,
) {
    if let Some((rig_bone, q)) =
        humanoid.encode_bone_local_rotation(bone, pitch_deg, abduct_deg, twist_deg)
        && let Some(slot) = out.get_mut(rig_bone)
    {
        slot.rotation = q;
    }
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
