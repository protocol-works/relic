//! Courtyard elevation queries (`stage_height`, `stage_normal`), `LocomotionState` state-machine
//! labels, and the closed `C^1` Catmull-Rom courtyard patrol schedule (`PatrolPath`).

use relic_core::glam::{Vec2, Vec3};

/// Riser height of each stone step (`3 × 0.14 m = 0.42 m` upper overlook elevation).
pub(super) const STEP_RISER: f32 = 0.14;
/// Upper overlook terrace elevation (`0.42 m`).
pub(super) const OVERLOOK_Y: f32 = 0.42;
/// Dividing `z` plane between the foreground 3-step staircase (`z >= STAIR_RAMP_SPLIT_Z`) and the
/// mid-ground sloped return ramp (`z < STAIR_RAMP_SPLIT_Z`).
pub(super) const STAIR_RAMP_SPLIT_Z: f32 = -0.32;
/// Top `-X` threshold and bottom `+X` landing of the mid-ground return ramp.
pub(super) const RAMP_TOP_X: f32 = -0.42;
pub(super) const RAMP_BOT_X: f32 = 1.18;

/// Closed patrol loop duration at `1.0×` nominal patrol speed (`seconds`).
#[cfg(feature = "anim")]
pub(super) const PATROL_PERIOD: f32 = 8.60;

/// Explicit locomotion state driving [`relic_anim::AnimStateMachine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum LocomotionState {
    Idle,
    Walk,
    Climb,
    Run,
}

impl LocomotionState {
    /// Short title shown in Inspector state diagrams and transition readouts.
    #[cfg(feature = "anim")]
    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::Walk => "Walk",
            Self::Climb => "Climb",
            Self::Run => "Run",
        }
    }

    /// Prominent 4-state diagram highlighting the active state (`●`).
    pub(super) const fn diagram(self) -> &'static str {
        match self {
            Self::Idle => "● Idle → Walk → Climb → Run",
            Self::Walk => "Idle → ● Walk → Climb → Run",
            Self::Climb => "Idle → Walk → ● Climb → Run",
            Self::Run => "Idle → Walk → Climb → ● Run",
        }
    }
}

/// Analytical stone surface height under world `(x, z)`.
///
/// * Foreground (`z >= -0.32`): lower flagstone terrace (`0.00 m`) ascending East-to-West via
///   three crisp `0.14 m` × `0.42 m` stone steps (`0.14 m`, `0.28 m`, `0.42 m`) onto the West
///   belvedere overlook (`x < -0.42`, `y = 0.42 m`).
/// * Mid-ground (`z < -0.32`): `C^1`-smooth architectural stone ramp descending West-to-East from
///   `y = 0.42 m` (`x <= -0.42`) down to `y = 0.00 m` (`x >= +1.18`).
pub(super) fn stage_height(x: f32, z: f32) -> f32 {
    if z >= STAIR_RAMP_SPLIT_Z {
        if x >= 0.42 {
            0.0
        } else if x >= 0.0 {
            STEP_RISER
        } else if x >= -0.42 {
            STEP_RISER * 2.0
        } else {
            OVERLOOK_Y
        }
    } else if x <= RAMP_TOP_X {
        OVERLOOK_Y
    } else if x >= RAMP_BOT_X {
        0.0
    } else {
        let u = ((x - RAMP_TOP_X) / (RAMP_BOT_X - RAMP_TOP_X)).clamp(0.0, 1.0);
        let s = u * u * (3.0 - 2.0 * u);
        OVERLOOK_Y * (1.0 - s)
    }
}

/// Analytical surface normal of [`stage_height`] at `(x, z)`.
///
/// Step treads in the foreground staircase zone return exact `Vec3::Y` so planted boots stay
/// horizontally level on each stone tread; the mid-ground return ramp returns the exact analytical
/// slope normal so boots conform cleanly while running downhill.
pub(super) fn stage_normal(x: f32, z: f32) -> Vec3 {
    if z >= STAIR_RAMP_SPLIT_Z || x <= RAMP_TOP_X || x >= RAMP_BOT_X {
        Vec3::Y
    } else {
        let span = RAMP_BOT_X - RAMP_TOP_X;
        let u = ((x - RAMP_TOP_X) / span).clamp(0.0, 1.0);
        let dy_dx = -OVERLOOK_Y * (6.0 * u * (1.0 - u)) / span;
        Vec3::new(-dy_dx, 1.0, 0.0).normalize()
    }
}

/// Twelve closed-loop courtyard control points `(x, z)` in clockwise traversal order.
const WAYPOINTS: [[f32; 2]; 12] = [
    [1.62, -0.20],  // W0: East lower terrace
    [1.62, 0.34],   // W1: South-East lower terrace (`t = 0.5` Walk)
    [1.28, 0.74],   // W2: Foreground turn toward stairs
    [0.72, 0.78],   // W3: Bottom landing in front of Step 1
    [0.21, 0.78],   // W4: Step 1 tread center (`y = 0.14`)
    [-0.21, 0.78],  // W5: Step 2 tread center (`y = 0.28`, `t = 3.2` Climb straddles W4..W5)
    [-0.72, 0.76],  // W6: Step 3 / Upper overlook landing (`y = 0.42`)
    [-1.30, 0.30],  // W7: Overlook astrolabe compass medallion (`Idle` pause)
    [-1.32, -0.52], // W8: North-West overlook Run launch
    [-0.62, -1.08], // W9: Top of return ramp (`y = 0.42`)
    [0.36, -1.08],  // W10: Mid-ramp (`t = 7.0` Run)
    [1.34, -0.94],  // W11: Bottom of return ramp (`y = 0.00`)
];

const SAMPLES_PER_SEG: usize = 20;
const TOTAL_SAMPLES: usize = WAYPOINTS.len() * SAMPLES_PER_SEG;

/// Sampled kinematic state along the closed courtyard patrol loop (`0` per-frame allocations).
#[cfg(feature = "anim")]
#[derive(Clone, Copy, Debug)]
pub(super) struct PatrolSample {
    /// Horizontal world position `(x, z)`.
    pub(super) xz: Vec2,
    /// Unit horizontal forward tangent `(tx, tz)`.
    pub(super) tangent: Vec2,
    /// Instantaneous horizontal travel speed in `m/s` (at `1.0×` speed scale).
    pub(super) ground_speed: f32,
    /// Target animation state for this architectural zone.
    pub(super) state: LocomotionState,
}

/// Precomputed arc-length table for the closed `C^1` Catmull-Rom courtyard patrol path.
pub(super) struct PatrolPath {
    pts: Vec<Vec2>,
    tangents: Vec<Vec2>,
    cum_len: Vec<f32>,
    #[cfg(feature = "anim")]
    waypoint_s: [f32; 13],
    total_len: f32,
}

impl PatrolPath {
    pub(super) fn new() -> Self {
        let n = WAYPOINTS.len();
        let mut pts = Vec::with_capacity(TOTAL_SAMPLES + 1);
        for seg in 0..n {
            let p0 = Vec2::from_array(WAYPOINTS[(seg + n - 1) % n]);
            let p1 = Vec2::from_array(WAYPOINTS[seg]);
            let p2 = Vec2::from_array(WAYPOINTS[(seg + 1) % n]);
            let p3 = Vec2::from_array(WAYPOINTS[(seg + 2) % n]);
            for k in 0..SAMPLES_PER_SEG {
                let t = k as f32 / SAMPLES_PER_SEG as f32;
                pts.push(catmull_rom(p0, p1, p2, p3, t));
            }
        }
        pts.push(pts[0]);

        let mut cum_len = Vec::with_capacity(TOTAL_SAMPLES + 1);
        #[cfg(feature = "anim")]
        let mut waypoint_s = [0.0_f32; 13];
        let mut acc = 0.0_f32;
        cum_len.push(0.0);
        for i in 1..=TOTAL_SAMPLES {
            acc += pts[i].distance(pts[i - 1]);
            cum_len.push(acc);
            #[cfg(feature = "anim")]
            if i % SAMPLES_PER_SEG == 0 {
                waypoint_s[i / SAMPLES_PER_SEG] = acc;
            }
        }

        let mut tangents = Vec::with_capacity(TOTAL_SAMPLES + 1);
        for i in 0..TOTAL_SAMPLES {
            let prev = pts[(i + TOTAL_SAMPLES - 1) % TOTAL_SAMPLES];
            let next = pts[(i + 1) % TOTAL_SAMPLES];
            tangents.push((next - prev).try_normalize().unwrap_or(Vec2::Y));
        }
        tangents.push(tangents[0]);

        Self {
            pts,
            tangents,
            cum_len,
            #[cfg(feature = "anim")]
            waypoint_s,
            total_len: acc.max(1e-4),
        }
    }

    pub(super) fn total_len(&self) -> f32 {
        self.total_len
    }

    /// Evaluates `(position_xz, unit_tangent_xz)` at wrapped arc-length `s` (`0` allocations).
    pub(super) fn position_and_tangent(&self, s: f32) -> (Vec2, Vec2) {
        let wrapped = s.rem_euclid(self.total_len);
        let idx = self
            .cum_len
            .partition_point(|&d| d <= wrapped)
            .saturating_sub(1)
            .min(TOTAL_SAMPLES - 1);
        let d0 = self.cum_len[idx];
        let d1 = self.cum_len[idx + 1];
        let alpha = if d1 > d0 + 1e-6 {
            ((wrapped - d0) / (d1 - d0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let pos = self.pts[idx].lerp(self.pts[idx + 1], alpha);
        let tan = self.tangents[idx]
            .lerp(self.tangents[idx + 1], alpha)
            .try_normalize()
            .unwrap_or(self.tangents[idx]);
        (pos, tan)
    }

    /// Evaluates the scheduled auto-patrol state at loop phase `u in [0, PATROL_PERIOD)`.
    ///
    /// Schedule (`PATROL_PERIOD = 8.60 s`):
    /// * `[0.00, 1.95)` — `Walk` across Lower Flagstone Terrace (`W0 -> W3`, `t = 0.5` at `W1`).
    /// * `[1.95, 4.35)` — `Climb` up the 3-step stone staircase (`W3 -> W6`, `t = 3.2` straddling
    ///   Step 1 `0.14 m` & Step 2 `0.28 m`).
    /// * `[4.35, 4.90)` — `Walk` deceleration onto Upper Overlook compass medallion (`W6 -> W7`).
    /// * `[4.90, 5.80)` — `Idle` pause on the Upper Overlook (`W7`, `y = 0.42 m`).
    /// * `[5.80, 7.70)` — `Run` launch around North-West overlook & full `~2.1 m/s` sprint down
    ///   the sloped return ramp (`W7 -> W11`, `t = 7.0` mid-ramp at `y ~ 0.23 m`).
    /// * `[7.70, 8.60)` — `Walk` deceleration back onto East Lower Terrace (`W11 -> W0`).
    #[cfg(feature = "anim")]
    pub(super) fn sample_schedule(&self, patrol_u: f32) -> PatrolSample {
        let u = patrol_u.rem_euclid(PATROL_PERIOD);
        let s3 = self.waypoint_s[3];
        let s6 = self.waypoint_s[6];
        let s7 = self.waypoint_s[7];
        let s8 = self.waypoint_s[8];
        let s11 = self.waypoint_s[11];
        let s12 = self.total_len;

        let v_climb = (s6 - s3) / (4.45 - 2.05);
        let v_loop = 0.96_f32;
        let v_sprint = 2.08_f32;
        let v_ramp_exit = 1.45_f32;

        let (s, ground_speed, state) = if u < 2.05 {
            let (s, v) = hermite_segment(u, 0.0, 2.05, 0.0, s3, v_loop, v_climb);
            (s, v, LocomotionState::Walk)
        } else if u < 4.45 {
            let frac = (u - 2.05) / (4.45 - 2.05);
            (s3 + frac * (s6 - s3), v_climb, LocomotionState::Climb)
        } else if u < 4.95 {
            let (s, v) = hermite_segment(u, 4.45, 4.95, s6, s7, v_climb, 0.0);
            (s, v, LocomotionState::Walk)
        } else if u < 5.80 {
            (s7, 0.0, LocomotionState::Idle)
        } else if u < 6.30 {
            let (s, v) = hermite_segment(u, 5.80, 6.30, s7, s8, 0.0, v_sprint);
            (s, v, LocomotionState::Run)
        } else if u < 7.70 {
            let (s, v) = hermite_segment(u, 6.30, 7.70, s8, s11, v_sprint, v_ramp_exit);
            (s, v, LocomotionState::Run)
        } else {
            let (s, v) = hermite_segment(u, 7.70, PATROL_PERIOD, s11, s12, v_ramp_exit, v_loop);
            (s, v, LocomotionState::Walk)
        };

        let (xz, mut tangent) = self.position_and_tangent(s);
        if state == LocomotionState::Idle {
            let look_inward = Vec2::new(0.62, 0.78).normalize();
            let blend =
                (((u - 4.90) / 0.22).clamp(0.0, 1.0)) * (((5.80 - u) / 0.22).clamp(0.0, 1.0));
            let smooth = blend * blend * (3.0 - 2.0 * blend);
            tangent = tangent
                .lerp(look_inward, smooth * 0.65)
                .try_normalize()
                .unwrap_or(tangent);
        }

        PatrolSample {
            xz,
            tangent,
            ground_speed: ground_speed.max(0.0),
            state,
        }
    }
}

#[inline]
fn catmull_rom(p0: Vec2, p1: Vec2, p2: Vec2, p3: Vec2, t: f32) -> Vec2 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

#[cfg(feature = "anim")]
#[inline]
fn hermite_segment(u: f32, u0: f32, u1: f32, s0: f32, s1: f32, v0: f32, v1: f32) -> (f32, f32) {
    let span = (u1 - u0).max(1e-5);
    let t = ((u - u0) / span).clamp(0.0, 1.0);
    let t2 = t * t;
    let t3 = t2 * t;
    let m0 = v0 * span;
    let m1 = v1 * span;
    let s = (2.0 * t3 - 3.0 * t2 + 1.0) * s0
        + (t3 - 2.0 * t2 + t) * m0
        + (-2.0 * t3 + 3.0 * t2) * s1
        + (t3 - t2) * m1;
    let ds_du = ((6.0 * t2 - 6.0 * t) * s0
        + (3.0 * t2 - 4.0 * t + 1.0) * m0
        + (-6.0 * t2 + 6.0 * t) * s1
        + (3.0 * t2 - 2.0 * t) * m1)
        / span;
    (s, ds_du)
}
