//! Joint centers and body scales derived from [`HumanoidBodyParams`].
//!
//! All shape code is written in the frame of one reference adult of 1.76 m. The landmarks map
//! that frame onto the requested proportions, so a measurement appears in the code only once.

use glam::Vec3;

use super::params::HumanoidBodyParams;

/// Stature of the reference body.
const REF_HEIGHT: f32 = 1.76;
const REF_HIP_Y: f32 = 0.915;
const REF_NECK_BASE_Y: f32 = 1.450;
/// Chin to crown of the reference head.
pub(super) const HEAD_HEIGHT: f32 = 0.232;
/// Distance of the head's vertical axis in front of the body's.
const HEAD_AXIS_Z: f32 = 0.014;

/// Finger order used by every per-finger table.
pub(super) const FINGER_NAMES: [&str; 5] = ["thumb", "index", "middle", "ring", "pinky"];

/// How far each shape axis departs from the reference body.
#[derive(Clone, Copy, Debug)]
pub(super) struct Shape {
    /// Femininity, `0.0..=1.0`.
    pub(super) fem: f32,
    /// Muscle relative to an untrained adult, about `-0.5..=0.5`.
    pub(super) muscle: f32,
    /// Soft tissue relative to a lean adult, about `-0.35..=0.65`.
    pub(super) fat: f32,
    /// Aging of posture and tissue: `0.0` up to 35 years, `1.0` at 90.
    pub(super) aged: f32,
}

/// Joints of one arm.
#[derive(Clone, Copy, Debug)]
pub(super) struct ArmJoints {
    pub(super) clavicle: Vec3,
    pub(super) shoulder: Vec3,
    pub(super) elbow: Vec3,
    pub(super) twist: Vec3,
    pub(super) wrist: Vec3,
    /// Knuckles, middle joints, end joints and tips, in the order of [`FINGER_NAMES`].
    pub(super) fingers: [[Vec3; 4]; 5],
    pub(super) hand: HandFrame,
}

/// Orthonormal axes of a hand in the bind pose.
#[derive(Clone, Copy, Debug)]
pub(super) struct HandFrame {
    /// From the wrist towards the knuckles.
    pub(super) along: Vec3,
    /// From the little finger towards the thumb.
    pub(super) thumbward: Vec3,
    /// Out of the palm.
    pub(super) palm: Vec3,
}

/// Joints of one leg.
#[derive(Clone, Copy, Debug)]
pub(super) struct LegJoints {
    pub(super) hip: Vec3,
    pub(super) knee: Vec3,
    pub(super) ankle: Vec3,
    pub(super) ball: Vec3,
}

/// Joint centers and scales of one body. Side `0` is the left (`-X`), side `1` the right.
pub(super) struct Landmarks {
    pub(super) shape: Shape,
    /// Limb and torso scale relative to the reference body.
    pub(super) s: f32,
    /// Head scale: heads vary less than stature does.
    pub(super) hs: f32,
    /// Hand scale.
    pub(super) hand_scale: f32,
    /// Vertical stretch of the torso between hip and neck.
    torso_stretch: f32,
    hip_y: f32,
    pub(super) chin_y: f32,
    head_z: f32,
    pub(super) hips: Vec3,
    pub(super) spine: Vec3,
    pub(super) chest: Vec3,
    pub(super) neck: Vec3,
    pub(super) head: Vec3,
    pub(super) jaw: Vec3,
    /// Eyeball centers.
    pub(super) eyes: [Vec3; 2],
    pub(super) eye_radius: f32,
    pub(super) arms: [ArmJoints; 2],
    pub(super) legs: [LegJoints; 2],
}

/// `-1.0` for the left side, `1.0` for the right.
pub(super) const fn side_sign(side: usize) -> f32 {
    if side == 0 { -1.0 } else { 1.0 }
}

impl Landmarks {
    pub(super) fn new(p: &HumanoidBodyParams) -> Self {
        let shape = Shape {
            fem: p.femininity,
            muscle: p.musculature - 0.5,
            fat: p.weight - 0.35,
            aged: ((p.age - 35.0) / 55.0).clamp(0.0, 1.0),
        };
        let s = p.height / REF_HEIGHT;
        let hs = s.powf(0.4) * p.head_scale;

        let ankle_y = 0.080 * s;
        let knee_y = ankle_y + 0.408 * s * p.leg_ratio;
        let hip_y = knee_y + 0.427 * s * p.leg_ratio;
        let chin_y = p.height - HEAD_HEIGHT * hs;
        let neck_base_y = chin_y - 0.068 * s;
        let torso_stretch = (neck_base_y - hip_y) / (REF_NECK_BASE_Y - REF_HIP_Y);
        let ty = |y: f32| hip_y + (y - REF_HIP_Y) * torso_stretch;
        let head_z = (HEAD_AXIS_Z + 0.022 * shape.aged) * s;

        let face = |x: f32, h: f32, z: f32| Vec3::new(x * hs, chin_y + h * hs, head_z + z * hs);

        let hip_x = (0.088 + 0.004 * shape.fem) * s;
        let shoulder_x = (0.188 - 0.024 * shape.fem + 0.012 * shape.muscle) * s * p.shoulder_ratio;
        let legs = [0, 1].map(|side| {
            let x = side_sign(side);
            LegJoints {
                hip: Vec3::new(x * hip_x, hip_y, 0.0),
                knee: Vec3::new(x * (hip_x + 0.003 * s), knee_y, 0.006 * s),
                ankle: Vec3::new(x * (hip_x + 0.009 * s), ankle_y, -0.018 * s),
                ball: Vec3::new(x * (hip_x + 0.017 * s), 0.024 * s, 0.108 * s),
            }
        });
        let hand_scale = s * (1.0 - 0.07 * shape.fem);
        let arms = [0, 1].map(|side| {
            arm_joints(
                side_sign(side),
                s,
                hand_scale,
                Vec3::new(shoulder_x, ty(1.398), -0.014 * s),
                ty(1.432),
            )
        });

        Self {
            shape,
            s,
            hs,
            hand_scale,
            torso_stretch,
            hip_y,
            chin_y,
            head_z,
            hips: Vec3::new(0.0, ty(0.950), 0.0),
            spine: Vec3::new(0.0, ty(1.075), -0.012 * s),
            chest: Vec3::new(0.0, ty(1.225), -0.020 * s),
            neck: Vec3::new(0.0, ty(1.462), -0.022 * s),
            head: face(0.0, 0.046, -0.020),
            jaw: face(0.0, 0.070, 0.004),
            eyes: [0, 1].map(|side| face(side_sign(side) * 0.0315, 0.1165, 0.0635)),
            eye_radius: 0.0122 * hs,
            arms,
            legs,
        }
    }

    /// Height on this body of the reference torso height `ref_y`.
    pub(super) fn torso_y(&self, ref_y: f32) -> f32 {
        self.hip_y + (ref_y - REF_HIP_Y) * self.torso_stretch
    }

    /// Inverse of [`Self::torso_y`].
    pub(super) fn ref_torso_y(&self, y: f32) -> f32 {
        REF_HIP_Y + (y - self.hip_y) / self.torso_stretch
    }

    /// A point of the torso given in reference coordinates.
    pub(super) fn torso(&self, x: f32, ref_y: f32, z: f32) -> Vec3 {
        Vec3::new(x * self.s, self.torso_y(ref_y), z * self.s)
    }

    /// A point of the head: `x` to the right, `h` above the chin, `z` in front of the head axis.
    pub(super) fn face(&self, x: f32, h: f32, z: f32) -> Vec3 {
        Vec3::new(
            x * self.hs,
            self.chin_y + h * self.hs,
            self.head_z + z * self.hs,
        )
    }

    /// Inverse of [`Self::face`].
    pub(super) fn to_face(&self, p: Vec3) -> Vec3 {
        Vec3::new(p.x, p.y - self.chin_y, p.z - self.head_z) / self.hs
    }
}

/// Knuckle position along and across the hand, and the three phalanx lengths, per finger.
struct FingerSpec {
    along: f32,
    thumbward: f32,
    phalanges: [f32; 3],
    /// Sideways fan of the finger, radians towards the thumb.
    splay: f32,
}

const FINGERS: [FingerSpec; 4] = [
    FingerSpec {
        along: 0.092,
        thumbward: 0.029,
        phalanges: [0.042, 0.026, 0.021],
        splay: 0.11,
    },
    FingerSpec {
        along: 0.096,
        thumbward: 0.0085,
        phalanges: [0.047, 0.030, 0.022],
        splay: 0.03,
    },
    FingerSpec {
        along: 0.091,
        thumbward: -0.0115,
        phalanges: [0.043, 0.028, 0.021],
        splay: -0.06,
    },
    FingerSpec {
        along: 0.082,
        thumbward: -0.030,
        phalanges: [0.034, 0.021, 0.019],
        splay: -0.16,
    },
];

/// Flexion of a relaxed hand at the knuckle, middle and end joints, radians.
const RELAXED_CURL: [f32; 3] = [0.20, 0.26, 0.16];

fn arm_joints(x: f32, s: f32, hand: f32, shoulder: Vec3, clavicle_y: f32) -> ArmJoints {
    let side = |v: Vec3| Vec3::new(v.x * x, v.y, v.z);
    let shoulder = side(shoulder);
    let elbow = shoulder + side(Vec3::new(0.640, -0.766, -0.055)).normalize() * (0.292 * s);
    let fore = side(Vec3::new(0.585, -0.800, 0.110)).normalize();
    let wrist = elbow + fore * (0.250 * s);
    let along = side(Vec3::new(0.540, -0.832, 0.100)).normalize();
    // The palms face the thighs, turned slightly backwards as in a relaxed stance.
    let forward = side(Vec3::new(-0.30, 0.0, 1.0));
    let thumbward = (forward - along * forward.dot(along)).normalize();
    let mut palm = along.cross(thumbward);
    if palm.x * x > 0.0 {
        palm = -palm;
    }
    let frame = HandFrame {
        along,
        thumbward,
        palm,
    };

    let mut fingers = [[Vec3::ZERO; 4]; 5];
    // The thumb starts at the wrist and opposes the fingers.
    let thumb_dirs = [
        along * 0.72 + thumbward * 0.58 + palm * 0.38,
        along * 0.84 + thumbward * 0.44 + palm * 0.30,
        along * 0.92 + thumbward * 0.30 + palm * 0.26,
    ];
    let mut p = wrist + (along * 0.020 + thumbward * 0.019 + palm * 0.006) * hand;
    fingers[0][0] = p;
    for (joint, (dir, len)) in thumb_dirs.iter().zip([0.045, 0.034, 0.027]).enumerate() {
        p += dir.normalize() * (len * hand);
        fingers[0][joint + 1] = p;
    }
    for (slot, spec) in fingers[1..].iter_mut().zip(&FINGERS) {
        let straight = along * spec.splay.cos() + thumbward * spec.splay.sin();
        let mut p = wrist + (along * spec.along + thumbward * spec.thumbward) * hand;
        slot[0] = p;
        let mut bend = 0.0_f32;
        for joint in 0..3 {
            bend += RELAXED_CURL[joint];
            let dir = straight * bend.cos() + palm * bend.sin();
            p += dir * (spec.phalanges[joint] * hand);
            slot[joint + 1] = p;
        }
    }

    ArmJoints {
        clavicle: Vec3::new(x * 0.022 * s, clavicle_y, 0.020 * s),
        shoulder,
        elbow,
        twist: elbow + fore * (0.135 * s),
        wrist,
        fingers,
        hand: frame,
    }
}
