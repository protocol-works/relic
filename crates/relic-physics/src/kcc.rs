//! Built-in deterministic capsule sweep-and-slide [`KinematicCharacterController`]
//! (`move_and_slide(world, dt, desired_velocity) -> CharacterMoveResult`).
//!
//! Features:
//! * **Exact continuous capsule sweep-and-slide** ([`PhysicsWorld::sweep_capsule`]) with skin-width
//!   separation and two-plane acute-corner crease projection so characters slide smoothly across
//!   multi-box and triangulated `TriMesh` seams without snagging.
//! * **Max walkable slope enforcement (`max_slope_rad`)** — projects horizontal locomotion along
//!   walkable ramps without uphill speed loss or stationary downhill creep, while blocking upward
//!   climbing on unwalkable cliffs and allowing smooth gravity sliding down steep slopes.
//! * **Auto stair step-up (`step_height`) & step-down grounding** — headroom-checked lift,
//!   exact-distance forward sweep, and walkable/flat-tread downward land check.
//! * **Moving-platform velocity inheritance** — inherits both linear and angular (`velocity_at_point`
//!   and exact rigid pose delta) motion from kinematic/dynamic platforms plus optional airborne
//!   momentum preservation on jump/step-off.
//! * **Safe iterative depenetration** — resolves deep initial overlaps without launching grounded
//!   characters upward along vertical walls.

use std::f32::consts::FRAC_PI_2;

use glam::{Quat, Vec3};

use crate::body::{BodyType, RigidBodyId, normalize_quat_safe};
use crate::query::CharacterMoveResult;
use crate::world::PhysicsWorld;

mod sweep;

const MAX_SLIDE_BOUNCES: usize = 4;
const TREAD_PROBE_FORWARD: f32 = 0.025;
const TREAD_PROBE_UP: f32 = 0.05;
const TREAD_PROBE_DIST: f32 = 0.10;
const TREAD_HEIGHT_TOL: f32 = 0.05;

#[derive(Clone, Copy, Debug, PartialEq)]
struct PlatformAnchor {
    body: RigidBodyId,
    body_pos: Vec3,
    body_rot: Quat,
    local_contact: Vec3,
}

/// Deterministic capsule sweep-and-slide kinematic character controller.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KinematicCharacterController {
    /// World-space capsule center position.
    pub position: Vec3,
    /// Capsule hemisphere and cylindrical shaft radius in meters (default `0.35`).
    pub radius: f32,
    /// Half-length of the interior `+Y` capsule segment in meters (default `0.55`, total height `1.80`).
    pub half_height: f32,
    /// Maximum walkable slope angle from horizontal in radians (default `45°`).
    pub max_slope_rad: f32,
    /// Maximum vertical stair/obstacle step-up height in meters (default `0.35`).
    pub step_height: f32,
    /// Maximum vertical step-down grounding snap distance in meters (default `0.35`).
    pub step_down_height: f32,
    /// Contact separation skin width in meters preventing internal-edge seam snagging (default `0.002`).
    pub skin_width: f32,
    /// Vertical offset from the capsule's bottom (feet) to [`CharacterMoveResult::eye_position`] (default `1.65`).
    pub eye_height: f32,
    /// Whether grounded movement automatically snaps down onto walkable treads/ramps within [`Self::step_down_height`] (default `true`).
    pub snap_to_ground: bool,
    /// Whether standing on or jumping off a moving kinematic/dynamic body inherits its velocity (default `true`).
    pub inherit_platform_velocity: bool,
    /// Optional rigid body excluded from all character collision queries.
    pub exclude_body: Option<RigidBodyId>,

    grounded: bool,
    ground_normal: Vec3,
    ground_body: Option<RigidBodyId>,
    platform_velocity: Vec3,
    airborne_platform_momentum: Vec3,
    effective_velocity: Vec3,
    last_platform_pose: Option<PlatformAnchor>,
    hit_wall: bool,
    hit_ceiling: bool,
    depenetrated: bool,
}

impl Default for KinematicCharacterController {
    fn default() -> Self {
        Self::new(0.35, 0.55)
    }
}

impl KinematicCharacterController {
    /// Creates a new upright `+Y` capsule character controller with `(radius, half_height)` centered
    /// at the origin (`feet` at `y = -(radius + half_height)`).
    pub fn new(radius: f32, half_height: f32) -> Self {
        let r = if radius.is_finite() {
            radius.abs().max(1e-3)
        } else {
            0.35
        };
        let hh = if half_height.is_finite() {
            half_height.abs()
        } else {
            0.55
        };
        Self {
            position: Vec3::new(0.0, r + hh, 0.0),
            radius: r,
            half_height: hh,
            max_slope_rad: 45.0_f32.to_radians(),
            step_height: 0.35,
            step_down_height: 0.35,
            skin_width: 0.002,
            eye_height: (2.0 * (r + hh) * 0.92).max(r),
            snap_to_ground: true,
            inherit_platform_velocity: true,
            exclude_body: None,
            grounded: false,
            ground_normal: Vec3::Y,
            ground_body: None,
            platform_velocity: Vec3::ZERO,
            airborne_platform_momentum: Vec3::ZERO,
            effective_velocity: Vec3::ZERO,
            last_platform_pose: None,
            hit_wall: false,
            hit_ceiling: false,
            depenetrated: false,
        }
    }

    /// Sets the initial world-space capsule center position.
    #[inline]
    #[must_use]
    pub const fn with_position(mut self, position: Vec3) -> Self {
        self.position = position;
        self
    }

    /// Sets the initial world-space capsule center `(x, y, z)`.
    #[inline]
    #[must_use]
    pub const fn with_xyz(mut self, x: f32, y: f32, z: f32) -> Self {
        self.position = Vec3::new(x, y, z);
        self
    }

    /// Positions the capsule so its bottom hemisphere (feet) sits at `feet_position`.
    #[inline]
    #[must_use]
    pub fn with_feet_position(mut self, feet_position: Vec3) -> Self {
        self.position = feet_position + Vec3::Y * self.center_offset();
        self
    }

    /// Sets the capsule radius in meters (`> 0.0`).
    #[inline]
    #[must_use]
    pub fn with_radius(mut self, radius: f32) -> Self {
        if radius.is_finite() {
            self.radius = radius.abs().max(1e-3);
        }
        self
    }

    /// Sets the capsule interior segment half-height in meters (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_half_height(mut self, half_height: f32) -> Self {
        if half_height.is_finite() {
            self.half_height = half_height.abs();
        }
        self
    }

    /// Sets the maximum walkable slope angle from horizontal in radians (`0.0..=π/2`).
    #[inline]
    #[must_use]
    pub fn with_max_slope_rad(mut self, max_slope_rad: f32) -> Self {
        if max_slope_rad.is_finite() {
            self.max_slope_rad = max_slope_rad.clamp(0.0, FRAC_PI_2);
        }
        self
    }

    /// Sets both automatic step-up and step-down snap height in meters (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_step_height(mut self, step_height: f32) -> Self {
        if step_height.is_finite() {
            let h = step_height.max(0.0);
            self.step_height = h;
            self.step_down_height = h;
        }
        self
    }

    /// Overrides the vertical step-down snap distance independently of [`Self::step_height`].
    #[inline]
    #[must_use]
    pub fn with_step_down_height(mut self, step_down_height: f32) -> Self {
        if step_down_height.is_finite() {
            self.step_down_height = step_down_height.max(0.0);
        }
        self
    }

    /// Sets the contact skin width in meters.
    #[inline]
    #[must_use]
    pub fn with_skin_width(mut self, skin_width: f32) -> Self {
        if skin_width.is_finite() {
            self.skin_width = skin_width.clamp(1e-4, 0.05);
        }
        self
    }

    /// Sets the eye height above the capsule's bottom (feet) in meters.
    #[inline]
    #[must_use]
    pub fn with_eye_height(mut self, eye_height: f32) -> Self {
        if eye_height.is_finite() {
            self.eye_height = eye_height.max(0.0);
        }
        self
    }

    /// Enables or disables automatic step-down grounding snaps.
    #[inline]
    #[must_use]
    pub const fn with_snap_to_ground(mut self, enabled: bool) -> Self {
        self.snap_to_ground = enabled;
        self
    }

    /// Enables or disables velocity inheritance from moving kinematic/dynamic platforms.
    #[inline]
    #[must_use]
    pub const fn with_platform_velocity_inheritance(mut self, enabled: bool) -> Self {
        self.inherit_platform_velocity = enabled;
        self
    }

    /// Excludes `body` from all character sweep and depenetration queries.
    #[inline]
    #[must_use]
    pub const fn with_exclude_body(mut self, body: Option<RigidBodyId>) -> Self {
        self.exclude_body = body;
        self
    }

    /// Vertical distance from the capsule's bottom (feet) to its center (`radius + half_height`).
    #[inline]
    pub fn center_offset(&self) -> f32 {
        self.radius.abs().max(1e-3) + self.half_height.abs()
    }

    /// Cosine of [`Self::max_slope_rad`].
    #[inline]
    pub fn max_slope_cos(&self) -> f32 {
        self.max_slope_rad.clamp(0.0, FRAC_PI_2).cos()
    }

    /// Current world-space capsule center position.
    #[inline]
    pub const fn position(&self) -> Vec3 {
        self.position
    }

    /// Current world-space bottom-of-capsule (feet) position.
    #[inline]
    pub fn feet_position(&self) -> Vec3 {
        self.position - Vec3::Y * self.center_offset()
    }

    /// Current world-space eye position (`feet_position + Vec3::Y * eye_height`).
    #[inline]
    pub fn eye_position(&self) -> Vec3 {
        self.feet_position() + Vec3::Y * self.eye_height
    }

    /// Whether the character is currently supported by a walkable surface.
    #[inline]
    pub const fn is_grounded(&self) -> bool {
        self.grounded
    }

    /// Unit outward normal of the supporting walkable ground (`Vec3::Y` when ungrounded).
    #[inline]
    pub const fn ground_normal(&self) -> Vec3 {
        self.ground_normal
    }

    /// Supporting rigid body under the character when grounded, if any.
    #[inline]
    pub const fn ground_body(&self) -> Option<RigidBodyId> {
        self.ground_body
    }

    /// World-space point velocity of the supporting platform at the character's feet.
    #[inline]
    pub const fn platform_velocity(&self) -> Vec3 {
        self.platform_velocity
    }

    /// Actual achieved world-space velocity `(new_position - old_position) / dt` from the last step.
    #[inline]
    pub const fn effective_velocity(&self) -> Vec3 {
        self.effective_velocity
    }

    /// Whether the character collided with an unwalkable wall or steep slope during the last step.
    #[inline]
    pub const fn hit_wall(&self) -> bool {
        self.hit_wall
    }

    /// Whether the character collided with an overhead ceiling during the last step.
    #[inline]
    pub const fn hit_ceiling(&self) -> bool {
        self.hit_ceiling
    }

    /// Whether initial or final overlap depenetration pushed the capsule out of geometry last step.
    #[inline]
    pub const fn depenetrated(&self) -> bool {
        self.depenetrated
    }

    /// Teleports the capsule center immediately to `position`, clearing grounded and platform state.
    pub fn teleport(&mut self, position: Vec3) {
        self.position = position;
        self.grounded = false;
        self.ground_normal = Vec3::Y;
        self.ground_body = None;
        self.platform_velocity = Vec3::ZERO;
        self.airborne_platform_momentum = Vec3::ZERO;
        self.effective_velocity = Vec3::ZERO;
        self.last_platform_pose = None;
        self.hit_wall = false;
        self.hit_ceiling = false;
        self.depenetrated = false;
    }

    /// Teleports the character so its bottom hemisphere (feet) sits at `feet_position`.
    pub fn teleport_feet(&mut self, feet_position: Vec3) {
        self.teleport(feet_position + Vec3::Y * self.center_offset());
    }

    /// Pure, deterministic capsule sweep-and-slide movement over `dt` seconds at `desired_velocity`.
    pub fn move_and_slide(
        &mut self,
        world: &PhysicsWorld,
        dt: f32,
        desired_velocity: Vec3,
    ) -> CharacterMoveResult {
        if !dt.is_finite() || dt <= 0.0 {
            return CharacterMoveResult {
                position: self.position,
                eye_position: self.eye_position(),
                grounded: self.grounded,
                ground_normal: self.ground_normal,
                stepped: false,
            };
        }

        let r = self.radius.abs().max(1e-3);
        let hh = self.half_height.abs();
        let skin = self.skin_width.abs().clamp(1e-4, 0.05);
        let max_slope_cos = self.max_slope_cos();
        let step_up_h = self.step_height.max(0.0);
        let step_dn_h = self.step_down_height.max(0.0);

        let start_pos = self.position;
        self.hit_wall = false;
        self.hit_ceiling = false;
        self.depenetrated = false;
        let mut stepped = false;

        let vel = if desired_velocity.is_finite() {
            desired_velocity
        } else {
            Vec3::ZERO
        };

        // Detect an explicit upward jump away from the supporting surface.
        let launching_up = vel.y > 0.25 && (!self.grounded || vel.dot(self.ground_normal) > 0.15);
        if launching_up && self.grounded {
            if self.inherit_platform_velocity {
                self.airborne_platform_momentum = self.platform_velocity;
            }
            self.grounded = false;
            self.ground_body = None;
            self.last_platform_pose = None;
        }

        // Seed ground state on initial frame if standing directly on a walkable surface.
        if !self.grounded
            && !launching_up
            && vel.y <= 1e-4
            && let Some((hit, support_n)) = self.probe_walkable_ground(
                world,
                self.position,
                r,
                hh,
                skin * 3.0 + 0.02,
                max_slope_cos,
            )
        {
            self.grounded = true;
            self.ground_normal = support_n;
            self.ground_body = Some(hit.body);
        }

        // 1. Moving-platform carry BEFORE depenetration when tracking an active platform anchor.
        let mut pre_depen_platform_handled = false;
        if self.grounded
            && self.inherit_platform_velocity
            && let Some(anchor) = self.last_platform_pose
            && Some(anchor.body) == self.ground_body
            && let Some(plat_body) = world.body(anchor.body)
            && plat_body.body_type != BodyType::Static
        {
            let q_cur = normalize_quat_safe(plat_body.rotation);
            if plat_body.position != anchor.body_pos || q_cur != anchor.body_rot {
                let prev_world = anchor.body_pos + anchor.body_rot * anchor.local_contact;
                let curr_world = plat_body.position + q_cur * anchor.local_contact;
                let plat_delta = curr_world - prev_world;
                self.platform_velocity = plat_delta / dt;
                if plat_delta.length_squared() > 1e-12 {
                    self.position = self.sweep_platform_carry(
                        world,
                        self.position,
                        r,
                        hh,
                        skin,
                        plat_delta,
                        anchor.body,
                    );
                }
                pre_depen_platform_handled = true;
            }
        }

        // 2. Safe initial depenetration.
        let pre_depen_pos = self.position;
        if self.safe_depenetrate(world, r, hh, skin * 0.5, max_slope_cos) {
            self.depenetrated = true;
        }
        let depen_delta = self.position - pre_depen_pos;

        // If standing on a moving platform whose pose was not yet advanced (e.g. `move_and_slide`
        // called before `world.step`, or Frame 0, or a stationary conveyor belt with velocity),
        // carry by `velocity_at_point * dt` (compensating for any vertical push depenetration already did).
        if self.grounded
            && self.inherit_platform_velocity
            && !pre_depen_platform_handled
            && let Some(gid) = self.ground_body
            && let Some(plat_body) = world.body(gid)
            && plat_body.body_type != BodyType::Static
        {
            let foot_pt = self.position - Vec3::Y * (r + hh);
            let p_vel = plat_body.velocity_at_point(foot_pt);
            self.platform_velocity = p_vel;
            let mut carry = p_vel * dt;
            if depen_delta.y > 1e-5 && carry.y > 0.0 {
                carry.y = (carry.y - depen_delta.y).max(0.0);
            }
            if carry.length_squared() > 1e-12 {
                self.position =
                    self.sweep_platform_carry(world, self.position, r, hh, skin, carry, gid);
            }
        } else if !self.grounded {
            self.platform_velocity = Vec3::ZERO;
        }

        let was_grounded = self.grounded;
        let airborne_carry = if !was_grounded && self.inherit_platform_velocity {
            self.airborne_platform_momentum * dt
        } else {
            Vec3::ZERO
        };

        // 3. Horizontal sweep-and-slide + automatic stair step-up.
        let horiz_disp = Vec3::new(
            vel.x * dt + airborne_carry.x,
            0.0,
            vel.z * dt + airborne_carry.z,
        );
        let horiz_dist = horiz_disp.length();
        let mut stepped_up = false;

        if horiz_dist > 1e-6 {
            let desired_dir = horiz_disp / horiz_dist;
            let slide_move = if was_grounded
                && self.ground_normal.y >= max_slope_cos
                && self.ground_normal.y < 0.9999
            {
                // Project horizontal velocity tangentially along the walkable slope without losing speed.
                let tangent = (desired_dir
                    - self.ground_normal * desired_dir.dot(self.ground_normal))
                .normalize_or(desired_dir);
                tangent * horiz_dist
            } else {
                horiz_disp
            };

            let mut base_grounded = self.grounded;
            let mut base_gn = self.ground_normal;
            let mut base_gb = self.ground_body;
            let mut base_wall = false;
            let mut base_ceil = false;
            let base_pos = self.sweep_and_slide_capsule(
                world,
                self.position,
                slide_move,
                r,
                hh,
                skin,
                max_slope_cos,
                was_grounded,
                &mut base_grounded,
                &mut base_gn,
                &mut base_gb,
                &mut base_wall,
                &mut base_ceil,
            );

            let base_horiz = Vec3::new(
                base_pos.x - self.position.x,
                0.0,
                base_pos.z - self.position.z,
            );
            let base_progress = base_horiz.dot(desired_dir);

            if base_wall
                && step_up_h > 1e-4
                && (was_grounded || vel.y <= 0.1)
                && base_progress < horiz_dist - 1e-4
                && let Some((stepped_pos, step_n, step_body)) = self.try_step_up(
                    world,
                    self.position,
                    horiz_disp,
                    desired_dir,
                    base_progress,
                    r,
                    hh,
                    skin,
                    step_up_h,
                    max_slope_cos,
                )
            {
                self.position = stepped_pos;
                self.grounded = true;
                self.ground_normal = step_n;
                self.ground_body = Some(step_body);
                stepped = true;
                stepped_up = true;
            } else {
                self.position = base_pos;
                self.grounded = base_grounded;
                self.ground_normal = base_gn;
                self.ground_body = base_gb;
                self.hit_wall |= base_wall;
                self.hit_ceiling |= base_ceil;
            }
        }

        // 4. Vertical movement, slope gravity sliding, and step-down grounding.
        let total_vy_disp = vel.y * dt + airborne_carry.y;
        if !stepped_up {
            if total_vy_disp > 1e-6 {
                // Upward vertical sweep.
                if let Some(hit) = world
                    .sweep_capsule(
                        self.position,
                        Quat::IDENTITY,
                        r,
                        hh,
                        Vec3::Y,
                        total_vy_disp + skin,
                        self.exclude_body,
                    )
                    .filter(|h| h.distance > 1e-6 || h.normal.y < -1e-4)
                {
                    let safe_up = (hit.distance - skin).max(0.0).min(total_vy_disp);
                    self.position.y += safe_up;
                    self.hit_ceiling = true;
                } else {
                    self.position.y += total_vy_disp;
                }
                self.grounded = false;
                self.ground_normal = Vec3::Y;
                self.ground_body = None;
            } else if was_grounded && self.snap_to_ground {
                // Grounded vertical settle / step-down snap: strictly vertical drop onto walkable
                // ground so standing still on ramps or sharp stair lips never creeps downhill.
                let fall_extra = (-total_vy_disp).max(0.0);
                let snap_range = if horiz_dist > 1e-6 {
                    step_dn_h.max(fall_extra)
                } else {
                    (0.05_f32).max(fall_extra)
                };
                if let Some((hit, support_n)) = self.probe_walkable_ground(
                    world,
                    self.position,
                    r,
                    hh,
                    snap_range + skin * 2.0,
                    max_slope_cos,
                ) {
                    let drop = (hit.distance - skin).max(0.0);
                    self.position.y -= drop;
                    if horiz_dist > 1e-6 && drop > 0.015 && fall_extra <= drop + 1e-3 {
                        stepped = true;
                    }
                    self.grounded = true;
                    self.ground_normal = support_n;
                    self.ground_body = Some(hit.body);
                } else {
                    // Stepped off a ledge deeper than `step_down_height` or onto an unwalkable cliff.
                    self.grounded = false;
                    self.ground_normal = Vec3::Y;
                    self.ground_body = None;
                    if total_vy_disp < -1e-6 {
                        self.apply_airborne_fall(world, total_vy_disp, r, hh, skin, max_slope_cos);
                    }
                }
            } else if total_vy_disp < -1e-6 {
                // Airborne descent: lands cleanly on walkable ground without creep, or slides
                // downhill if impacting an unwalkable steep slope (> max_slope_rad)!
                self.apply_airborne_fall(world, total_vy_disp, r, hh, skin, max_slope_cos);
            } else if !was_grounded {
                // Zero vertical input while ungrounded: check if resting directly on walkable ground.
                if let Some((hit, support_n)) = self.probe_walkable_ground(
                    world,
                    self.position,
                    r,
                    hh,
                    skin * 2.5,
                    max_slope_cos,
                ) {
                    self.grounded = true;
                    self.ground_normal = support_n;
                    self.ground_body = Some(hit.body);
                }
            }
        }

        // 5. Final safety depenetration pass.
        if self.safe_depenetrate(world, r, hh, skin * 0.5, max_slope_cos) {
            self.depenetrated = true;
        }

        // 6. Latch supporting platform pose & momentum state.
        if self.grounded {
            self.airborne_platform_momentum = Vec3::ZERO;
            if let Some(gid) = self.ground_body
                && let Some(gbody) = world.body(gid)
                && gbody.body_type != BodyType::Static
            {
                let q_g = normalize_quat_safe(gbody.rotation);
                let foot_world = self.position - Vec3::Y * (r + hh);
                let local_contact = q_g.conjugate() * (foot_world - gbody.position);
                self.last_platform_pose = Some(PlatformAnchor {
                    body: gid,
                    body_pos: gbody.position,
                    body_rot: q_g,
                    local_contact,
                });
                if !pre_depen_platform_handled {
                    self.platform_velocity = gbody.velocity_at_point(foot_world);
                }
            } else {
                self.last_platform_pose = None;
                self.platform_velocity = Vec3::ZERO;
            }
        } else {
            if was_grounded && self.inherit_platform_velocity {
                self.airborne_platform_momentum = self.platform_velocity;
            }
            self.last_platform_pose = None;
            self.platform_velocity = Vec3::ZERO;
        }

        self.effective_velocity = (self.position - start_pos) / dt;

        CharacterMoveResult {
            position: self.position,
            eye_position: self.eye_position(),
            grounded: self.grounded,
            ground_normal: self.ground_normal,
            stepped,
        }
    }
}
