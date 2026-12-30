//! Deterministic Foot-IK grounding against [`PhysicsWorld`] colliders ([`FootGroundSolver`],
//! [`FootGroundSample`], [`FootGroundOutput`]).

use glam::{Quat, Vec3};
use relic_core::Ray;

use crate::body::RigidBodyId;
use crate::world::PhysicsWorld;

/// Grounding probe and smoothed IK target for a single foot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FootGroundSample {
    /// Whether walkable ground was detected within `[max_step_down, max_step_up]` of the foot.
    pub grounded: bool,
    /// Smoothed world-space IK ankle/foot target position (`contact_point.y + ankle_height`).
    pub target_position: Vec3,
    /// Detected world-space surface contact point directly beneath the foot.
    pub contact_point: Vec3,
    /// Smoothed unit world-space surface normal (`Vec3::Y` when ungrounded).
    pub surface_normal: Vec3,
    /// Smoothed vertical height adjustment (`target_position.y - animated_foot_pos.y`).
    pub height_offset: f32,
    /// Supporting rigid body hit by the foot probe, if grounded.
    pub ground_body: Option<RigidBodyId>,
}

impl FootGroundSample {
    /// Minimal-arc rotation tilting an upright (`+Y`) foot sole to align with [`Self::surface_normal`].
    #[inline]
    pub fn foot_tilt_rotation(&self) -> Quat {
        let n = self.surface_normal.normalize_or(Vec3::Y);
        if n.y < -0.999_9 {
            Quat::from_rotation_x(std::f32::consts::PI)
        } else {
            Quat::from_rotation_arc(Vec3::Y, n)
        }
    }
}

/// Combined bipedal Foot-IK grounding output returned by [`FootGroundSolver::solve`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FootGroundOutput {
    /// Grounding target and surface normal for the left foot.
    pub left: FootGroundSample,
    /// Grounding target and surface normal for the right foot.
    pub right: FootGroundSample,
    /// Signed vertical pelvis Y adjustment (`<= 0.0`, equal to `-pelvis_drop`) to add to the
    /// character/ragdoll pelvis height so the lower foot can reach sunken or lower-step ground.
    pub pelvis_offset: f32,
    /// Non-negative downward pelvis drop distance (`>= 0.0`, equal to `-pelvis_offset`).
    pub pelvis_drop: f32,
}

#[derive(Clone, Copy, Debug)]
struct SmoothedFootState {
    height_offset: f32,
    normal: Vec3,
}

impl Default for SmoothedFootState {
    fn default() -> Self {
        Self {
            height_offset: 0.0,
            normal: Vec3::Y,
        }
    }
}

/// Deterministic raycast and sphere-cast Foot-IK grounder against [`PhysicsWorld`] colliders.
///
/// Casts downward probes from above each animated foot position (filtering out any excluded
/// character/ragdoll body IDs), clamps surface slope to `min_walkable_normal_y`, exponentially
/// smooths foot vertical offsets, surface normals, and pelvis drop as a pure function of `dt`,
/// and returns [`FootGroundOutput`].
#[derive(Clone, Debug)]
pub struct FootGroundSolver {
    /// Height of the ankle/foot pivot above the sole (`0.048 m` by default, matching humanoid feet).
    pub ankle_height: f32,
    /// Sphere-cast sole radius used to catch stair ledges near step edges (`0.038 m` by default;
    /// `0.0` uses pure raycasts).
    pub probe_radius: f32,
    /// Maximum upward step height above the animated sole (`0.55 m` by default).
    pub max_step_up: f32,
    /// Maximum downward step drop below the animated sole (`0.55 m` by default).
    pub max_step_down: f32,
    /// Maximum downward pelvis drop distance (`0.45 m` by default).
    pub max_pelvis_drop: f32,
    /// Minimum `normal.y` cosine threshold treated as walkable ground (`0.5`, ~60 deg by default).
    pub min_walkable_normal_y: f32,
    /// Exponential smoothing rate (`1/s`) for foot target heights and surface normals (`18.0` by default).
    pub foot_smoothing: f32,
    /// Exponential smoothing rate (`1/s`) for pelvis drop (`14.0` by default).
    pub pelvis_smoothing: f32,
    /// Whether the very first `solve` call after construction or [`Self::reset`] snaps directly to
    /// the detected ground without startup lag (`true` by default).
    pub snap_first_sample: bool,

    initialized: bool,
    left_state: SmoothedFootState,
    right_state: SmoothedFootState,
    smoothed_pelvis_offset: f32,
}

impl Default for FootGroundSolver {
    fn default() -> Self {
        Self::new()
    }
}

impl FootGroundSolver {
    /// Creates a [`FootGroundSolver`] tuned for human-scale characters (`ankle_height = 0.048 m`,
    /// `probe_radius = 0.038 m`, `max_step_up = 0.55 m`, `max_step_down = 0.55 m`).
    pub fn new() -> Self {
        Self {
            ankle_height: 0.048,
            probe_radius: 0.038,
            max_step_up: 0.55,
            max_step_down: 0.55,
            max_pelvis_drop: 0.45,
            min_walkable_normal_y: 0.5,
            foot_smoothing: 18.0,
            pelvis_smoothing: 14.0,
            snap_first_sample: true,
            initialized: false,
            left_state: SmoothedFootState::default(),
            right_state: SmoothedFootState::default(),
            smoothed_pelvis_offset: 0.0,
        }
    }

    /// Sets the vertical distance from the ground sole to the foot/ankle pivot (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_ankle_height(mut self, ankle_height: f32) -> Self {
        if ankle_height.is_finite() {
            self.ankle_height = ankle_height.max(0.0);
        }
        self
    }

    /// Sets the sphere-cast sole probe radius (`0.0` uses pure raycasting).
    #[inline]
    #[must_use]
    pub fn with_probe_radius(mut self, probe_radius: f32) -> Self {
        if probe_radius.is_finite() {
            self.probe_radius = probe_radius.max(0.0);
        }
        self
    }

    /// Sets `(max_step_up, max_step_down)` vertical grounding reach around the animated sole.
    #[inline]
    #[must_use]
    pub fn with_step_reach(mut self, max_step_up: f32, max_step_down: f32) -> Self {
        if max_step_up.is_finite() {
            self.max_step_up = max_step_up.max(0.01);
        }
        if max_step_down.is_finite() {
            self.max_step_down = max_step_down.max(0.01);
        }
        self
    }

    /// Sets the maximum downward pelvis drop distance (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_max_pelvis_drop(mut self, max_pelvis_drop: f32) -> Self {
        if max_pelvis_drop.is_finite() {
            self.max_pelvis_drop = max_pelvis_drop.max(0.0);
        }
        self
    }

    /// Sets exponential `(foot_smoothing, pelvis_smoothing)` rates in `1/s` (`0.0` = instant).
    #[inline]
    #[must_use]
    pub fn with_smoothing(mut self, foot_smoothing: f32, pelvis_smoothing: f32) -> Self {
        if foot_smoothing.is_finite() {
            self.foot_smoothing = foot_smoothing.max(0.0);
        }
        if pelvis_smoothing.is_finite() {
            self.pelvis_smoothing = pelvis_smoothing.max(0.0);
        }
        self
    }

    /// Configures whether the first sample snaps immediately without startup smoothing lag.
    #[inline]
    #[must_use]
    pub const fn with_snap_first_sample(mut self, snap_first_sample: bool) -> Self {
        self.snap_first_sample = snap_first_sample;
        self
    }

    /// Resets smoothed temporal state so the next [`Self::solve`] starts fresh.
    pub fn reset(&mut self) {
        self.initialized = false;
        self.left_state = SmoothedFootState::default();
        self.right_state = SmoothedFootState::default();
        self.smoothed_pelvis_offset = 0.0;
    }

    /// Probes unsmoothed ground directly beneath a single `animated_foot_pos` (ignoring bodies in
    /// `exclude_bodies`).
    pub fn probe_raw_foot(
        &self,
        world: &PhysicsWorld,
        animated_foot_pos: Vec3,
        exclude_bodies: &[RigidBodyId],
    ) -> FootGroundSample {
        let ankle = self.ankle_height.max(0.0);
        let ref_sole_y = animated_foot_pos.y - ankle;
        let step_up = self.max_step_up.max(0.01);
        let step_down = self.max_step_down.max(0.01);
        let min_ny = self.min_walkable_normal_y.clamp(0.05, 0.999);
        let probe_r = self.probe_radius.max(0.0);

        let cast_start_y = ref_sole_y + step_up + probe_r + 0.05;
        let max_dist = step_up + step_down + probe_r + 0.05;
        let origin = Vec3::new(animated_foot_pos.x, cast_start_y, animated_foot_pos.z);

        // 1. Exact vertical raycast directly through `(foot.x, foot.z)` gives exact planar height
        //    and exact face normal on both flat steps and sloped ramps.
        let ray = Ray::new(origin, Vec3::NEG_Y);
        let ray_hit = world
            .raycast_filter(&ray, max_dist, |id| !exclude_bodies.contains(&id))
            .filter(|h| {
                h.normal.y >= min_ny
                    && h.point.y >= ref_sole_y - step_down - 1e-4
                    && h.point.y <= ref_sole_y + step_up + 1e-4
            });

        // 2. Sphere-cast catches elevated step ledges when the ankle center slightly overhangs a
        //    stair riser without biasing sloped-plane height uphill.
        let sphere_hit = if probe_r > 1e-5 {
            world
                .sweep_sphere_filter(origin, probe_r, Vec3::NEG_Y, max_dist, |id| {
                    !exclude_bodies.contains(&id)
                })
                .filter(|h| {
                    h.distance > 1e-6
                        && h.normal.y >= min_ny
                        && h.point.y >= ref_sole_y - step_down - 1e-4
                        && h.point.y <= ref_sole_y + step_up + 1e-4
                })
        } else {
            None
        };

        let chosen: Option<(RigidBodyId, Vec3, Vec3)> = match (ray_hit, sphere_hit) {
            (Some(rh), Some(sh)) => {
                // Project the sphere hit's tangent plane back to `(foot.x, foot.z)`: on a single
                // continuous slope `plane_y_at_foot == rh.point.y`, whereas on a stair ledge
                // `sh.point.y` sits clearly on a higher supporting step.
                let dx = animated_foot_pos.x - sh.point.x;
                let dz = animated_foot_pos.z - sh.point.z;
                let plane_y_at_foot =
                    sh.point.y - (sh.normal.x * dx + sh.normal.z * dz) / sh.normal.y.max(0.2);
                if sh.point.y > rh.point.y + 0.02 && plane_y_at_foot > rh.point.y + 0.02 {
                    Some((
                        sh.body,
                        Vec3::new(animated_foot_pos.x, sh.point.y, animated_foot_pos.z),
                        sh.normal.normalize_or(Vec3::Y),
                    ))
                } else {
                    Some((rh.body, rh.point, rh.normal.normalize_or(Vec3::Y)))
                }
            }
            (Some(rh), None) => Some((rh.body, rh.point, rh.normal.normalize_or(Vec3::Y))),
            (None, Some(sh)) => Some((
                sh.body,
                Vec3::new(animated_foot_pos.x, sh.point.y, animated_foot_pos.z),
                sh.normal.normalize_or(Vec3::Y),
            )),
            (None, None) => None,
        };

        match chosen {
            Some((body, contact_pt, normal)) => {
                let target_y = contact_pt.y + ankle;
                let offset = target_y - animated_foot_pos.y;
                FootGroundSample {
                    grounded: true,
                    target_position: Vec3::new(animated_foot_pos.x, target_y, animated_foot_pos.z),
                    contact_point: contact_pt,
                    surface_normal: normal,
                    height_offset: offset,
                    ground_body: Some(body),
                }
            }
            None => FootGroundSample {
                grounded: false,
                target_position: animated_foot_pos,
                contact_point: Vec3::new(animated_foot_pos.x, ref_sole_y, animated_foot_pos.z),
                surface_normal: Vec3::Y,
                height_offset: 0.0,
                ground_body: None,
            },
        }
    }

    /// Evaluates deterministic Foot-IK grounding for `(left_foot_pos, right_foot_pos)` over `dt`
    /// seconds, filtering out `exclude_bodies` and returning smoothed foot target positions,
    /// surface normals, and pelvis drop offset.
    pub fn solve(
        &mut self,
        world: &PhysicsWorld,
        left_foot_pos: Vec3,
        right_foot_pos: Vec3,
        exclude_bodies: &[RigidBodyId],
        dt: f32,
    ) -> FootGroundOutput {
        let safe_dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        let raw_l = self.probe_raw_foot(world, left_foot_pos, exclude_bodies);
        let raw_r = self.probe_raw_foot(world, right_foot_pos, exclude_bodies);

        let snap = (!self.initialized && self.snap_first_sample) || safe_dt <= 0.0;
        let foot_alpha = if snap || self.foot_smoothing <= 0.0 {
            1.0
        } else {
            1.0 - (-self.foot_smoothing * safe_dt).exp()
        };
        let pelvis_alpha = if snap || self.pelvis_smoothing <= 0.0 {
            1.0
        } else {
            1.0 - (-self.pelvis_smoothing * safe_dt).exp()
        };
        self.initialized = true;

        let left = smooth_sample(
            &mut self.left_state,
            raw_l,
            left_foot_pos,
            self.ankle_height,
            foot_alpha,
        );
        let right = smooth_sample(
            &mut self.right_state,
            raw_r,
            right_foot_pos,
            self.ankle_height,
            foot_alpha,
        );

        // Compute pelvis drop offset so the lower grounded foot can always reach lower terrain
        // without hyper-extending the leg. When one foot stands elevated above the other (e.g.
        // left on a +0.25m step, right on 0.0m floor) or below animated sole height, we capture
        // both sunken-step reach (`min_offset < 0`) and asymmetric stance height difference!
        let raw_pelvis_offset = match (raw_l.grounded, raw_r.grounded) {
            (true, true) => {
                let min_off = raw_l.height_offset.min(raw_r.height_offset);
                if min_off < 0.0 {
                    min_off
                } else {
                    // If the animated root sits at the lower foot (`min_off == 0`) while the other
                    // foot steps onto a raised plinth (`max_off > 0`), pelvis drops slightly only
                    // when needed; when root is above the lower foot (`min_off < 0`), full drop applies.
                    let step_diff = (raw_l.height_offset - raw_r.height_offset).abs();
                    -0.15 * step_diff
                }
            }
            (true, false) => raw_l.height_offset.min(0.0),
            (false, true) => raw_r.height_offset.min(0.0),
            (false, false) => 0.0,
        }
        .clamp(-self.max_pelvis_drop.max(0.0), 0.0);

        self.smoothed_pelvis_offset +=
            (raw_pelvis_offset - self.smoothed_pelvis_offset) * pelvis_alpha;
        let pelvis_offset = self
            .smoothed_pelvis_offset
            .clamp(-self.max_pelvis_drop.max(0.0), 0.0);

        FootGroundOutput {
            left,
            right,
            pelvis_offset,
            pelvis_drop: (-pelvis_offset).max(0.0),
        }
    }
}

fn smooth_sample(
    state: &mut SmoothedFootState,
    raw: FootGroundSample,
    animated_pos: Vec3,
    ankle_height: f32,
    alpha: f32,
) -> FootGroundSample {
    state.height_offset += (raw.height_offset - state.height_offset) * alpha;
    state.normal = state
        .normal
        .lerp(raw.surface_normal, alpha)
        .normalize_or(Vec3::Y);
    let target_y = animated_pos.y + state.height_offset;
    FootGroundSample {
        grounded: raw.grounded,
        target_position: Vec3::new(animated_pos.x, target_y, animated_pos.z),
        contact_point: if raw.grounded {
            raw.contact_point
        } else {
            Vec3::new(
                animated_pos.x,
                target_y - ankle_height.max(0.0),
                animated_pos.z,
            )
        },
        surface_normal: state.normal,
        height_offset: state.height_offset,
        ground_body: raw.ground_body,
    }
}
