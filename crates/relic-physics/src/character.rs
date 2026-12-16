//! Deterministic kinematic capsule character controller ([`CharacterController`],
//! [`CharacterControllerConfig`], [`CharacterMoveInput`], [`CharacterMoveResult`]).
//!
//! Built on [`PhysicsWorld::move_character`], [`PhysicsWorld::sweep_sphere`], and
//! [`PhysicsWorld::raycast`] with:
//!
//! * **Exact-distance step-up** — lifts by available headroom up to `step_height`, advances by
//!   the exact horizontal move (no horizontal teleport lunge), and drops straight down via
//!   `sweep_sphere` with a walkable slope / flat-tread support check.
//! * **Strictly vertical grounded settle & step-down snap** — uses pure vertical `sweep_sphere`
//!   queries so a character standing on or walking off a sharp stair edge never slides laterally.
//! * **Analytic critically-damped eye-height spring** — smooths vertical eye height with zero
//!   horizontal lag, zero overshoot from rest, and unconditional stability at any `dt`.

use std::f32::consts::FRAC_PI_2;

use glam::Vec3;
use relic_core::Ray;

pub use crate::query::CharacterMoveResult;
use crate::query::SweepHit;
use crate::world::PhysicsWorld;

const SKIN_WIDTH: f32 = 0.002;
const TREAD_PROBE_FORWARD: f32 = 0.02;
const TREAD_PROBE_UP: f32 = 0.05;
const TREAD_PROBE_DIST: f32 = 0.10;
const TREAD_HEIGHT_TOL: f32 = 0.05;

/// Configuration parameters for a kinematic [`CharacterController`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharacterControllerConfig {
    /// Capsule radius in meters (default `0.35`).
    pub radius: f32,
    /// Total standing capsule height from feet to crown in meters (default `1.8`).
    pub height: f32,
    /// Maximum vertical step-up and step-down snap height in meters (default `0.35`).
    pub step_height: f32,
    /// Maximum walkable slope angle from horizontal in radians (default `45°`).
    pub max_slope_angle: f32,
    /// Downward gravitational acceleration magnitude in m/s² (default `9.81`).
    pub gravity: f32,
    /// Target eye height above the feet position in meters (default `1.65`).
    pub eye_height: f32,
    /// Angular frequency `ω` (rad/s) for the critically-damped vertical eye-height spring
    /// (default `18.0`; `<= 0.0` disables smoothing and snaps immediately).
    pub eye_spring_omega: f32,
}

impl Default for CharacterControllerConfig {
    fn default() -> Self {
        Self {
            radius: 0.35,
            height: 1.8,
            step_height: 0.35,
            max_slope_angle: 45.0_f32.to_radians(),
            gravity: 9.81,
            eye_height: 1.65,
            eye_spring_omega: 18.0,
        }
    }
}

impl CharacterControllerConfig {
    /// Creates a configuration with default human-scale dimensions.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the capsule radius in meters.
    #[inline]
    #[must_use]
    pub fn with_radius(mut self, radius: f32) -> Self {
        if radius.is_finite() {
            self.radius = radius.max(1e-3);
        }
        self
    }

    /// Sets the total standing capsule height in meters.
    #[inline]
    #[must_use]
    pub fn with_height(mut self, height: f32) -> Self {
        if height.is_finite() {
            self.height = height.max(1e-3);
        }
        self
    }

    /// Sets the maximum step-up and step-down snap height in meters.
    #[inline]
    #[must_use]
    pub fn with_step_height(mut self, step_height: f32) -> Self {
        if step_height.is_finite() {
            self.step_height = step_height.max(0.0);
        }
        self
    }

    /// Sets the maximum walkable slope angle in radians.
    #[inline]
    #[must_use]
    pub fn with_max_slope_angle(mut self, radians: f32) -> Self {
        if radians.is_finite() {
            self.max_slope_angle = radians.clamp(0.0, FRAC_PI_2);
        }
        self
    }

    /// Sets the downward gravitational acceleration magnitude in m/s².
    #[inline]
    #[must_use]
    pub fn with_gravity(mut self, gravity: f32) -> Self {
        if gravity.is_finite() {
            self.gravity = gravity.max(0.0);
        }
        self
    }

    /// Sets the target eye height above the feet position in meters.
    #[inline]
    #[must_use]
    pub fn with_eye_height(mut self, eye_height: f32) -> Self {
        if eye_height.is_finite() {
            self.eye_height = eye_height.max(0.0);
        }
        self
    }

    /// Sets the critically-damped vertical eye-height spring angular frequency `ω` (rad/s).
    #[inline]
    #[must_use]
    pub fn with_eye_spring_omega(mut self, omega: f32) -> Self {
        if omega.is_finite() {
            self.eye_spring_omega = omega.max(0.0);
        }
        self
    }

    /// Half-height of the upright capsule's cylindrical shaft.
    #[inline]
    pub fn capsule_half_height(&self) -> f32 {
        let r = self.radius.max(1e-3);
        ((self.height - 2.0 * r).max(0.0)) * 0.5
    }

    /// Vertical offset from the feet position to the capsule center (`radius + half_height`).
    #[inline]
    pub fn capsule_center_offset(&self) -> f32 {
        self.radius.max(1e-3) + self.capsule_half_height()
    }

    /// Cosine of [`Self::max_slope_angle`] used to test walkable ground normals (`normal.y >= cos`).
    #[inline]
    pub fn max_slope_cos(&self) -> f32 {
        self.max_slope_angle.clamp(0.0, FRAC_PI_2).cos()
    }
}

/// Per-step movement input for [`CharacterController::step`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CharacterMoveInput {
    /// Desired horizontal world-space displacement for this step (the `y` component is ignored).
    pub horizontal_displacement: Vec3,
    /// Optional upward jump velocity in m/s applied when currently grounded (`<= 0.0` for no jump).
    pub jump_speed: f32,
}

impl CharacterMoveInput {
    /// Creates an input with the given horizontal world-space displacement.
    #[inline]
    pub fn new(horizontal_displacement: Vec3) -> Self {
        Self {
            horizontal_displacement: Vec3::new(
                horizontal_displacement.x,
                0.0,
                horizontal_displacement.z,
            ),
            jump_speed: 0.0,
        }
    }

    /// Creates an input from horizontal `(dx, dz)` world-space displacement components.
    #[inline]
    pub const fn from_xz(dx: f32, dz: f32) -> Self {
        Self {
            horizontal_displacement: Vec3::new(dx, 0.0, dz),
            jump_speed: 0.0,
        }
    }

    /// Adds an upward jump velocity in m/s applied if the character is grounded.
    #[inline]
    #[must_use]
    pub fn with_jump_speed(mut self, speed: f32) -> Self {
        if speed.is_finite() {
            self.jump_speed = speed.max(0.0);
        }
        self
    }
}

/// Deterministic kinematic capsule character controller with exact-distance step-up, strictly
/// vertical ground settle / step-down snap, and an analytic critically-damped eye-height spring.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharacterController {
    config: CharacterControllerConfig,
    position: Vec3,
    vertical_velocity: f32,
    grounded: bool,
    ground_normal: Vec3,
    eye_y: f32,
    eye_y_velocity: f32,
}

impl CharacterController {
    /// Creates a new character controller standing with its feet at `position`.
    pub fn new(position: Vec3, config: CharacterControllerConfig) -> Self {
        Self {
            config,
            position,
            vertical_velocity: 0.0,
            grounded: false,
            ground_normal: Vec3::Y,
            eye_y: position.y + config.eye_height,
            eye_y_velocity: 0.0,
        }
    }

    /// Returns the controller's configuration.
    #[inline]
    pub const fn config(&self) -> &CharacterControllerConfig {
        &self.config
    }

    /// Updates the controller's configuration.
    #[inline]
    pub fn set_config(&mut self, config: CharacterControllerConfig) {
        self.config = config;
    }

    /// Current world-space feet position.
    #[inline]
    pub const fn position(&self) -> Vec3 {
        self.position
    }

    /// Current world-space eye position (exact horizontal `x, z` with smoothed vertical `y`).
    #[inline]
    pub const fn eye_position(&self) -> Vec3 {
        Vec3::new(self.position.x, self.eye_y, self.position.z)
    }

    /// Current vertical velocity in m/s.
    #[inline]
    pub const fn vertical_velocity(&self) -> f32 {
        self.vertical_velocity
    }

    /// Whether the character is currently resting on a walkable surface.
    #[inline]
    pub const fn is_grounded(&self) -> bool {
        self.grounded
    }

    /// Outward unit normal of the supporting ground (`Vec3::Y` when ungrounded).
    #[inline]
    pub const fn ground_normal(&self) -> Vec3 {
        self.ground_normal
    }

    /// Teleports the character's feet immediately to `position`, resetting vertical and eye-spring
    /// velocities.
    pub fn teleport(&mut self, position: Vec3) {
        self.position = position;
        self.vertical_velocity = 0.0;
        self.grounded = false;
        self.ground_normal = Vec3::Y;
        self.eye_y = position.y + self.config.eye_height;
        self.eye_y_velocity = 0.0;
    }

    /// Advances the character deterministically by `dt` seconds against `world`.
    pub fn step(
        &mut self,
        world: &PhysicsWorld,
        input: CharacterMoveInput,
        dt: f32,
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

        let r = self.config.radius.max(1e-3);
        let hh = self.config.capsule_half_height();
        let center_offset = r + hh;
        let max_slope_cos = self.config.max_slope_cos();
        let step_height = self.config.step_height.max(0.0);
        let gravity = self.config.gravity.max(0.0);

        let horiz_move = if input.horizontal_displacement.is_finite() {
            Vec3::new(
                input.horizontal_displacement.x,
                0.0,
                input.horizontal_displacement.z,
            )
        } else {
            Vec3::ZERO
        };
        let horiz_dist = horiz_move.length();

        let jumped = self.grounded && input.jump_speed.is_finite() && input.jump_speed > 0.0;
        if jumped {
            self.vertical_velocity = input.jump_speed;
            self.grounded = false;
            self.ground_normal = Vec3::Y;
        }

        let was_grounded = self.grounded;
        let old_feet_y = self.position.y;
        let mut center = self.position + Vec3::Y * center_offset;
        let mut stepped = false;
        let mut stepped_up = false;

        // 1. Horizontal collide-and-slide + exact-distance step-up.
        if horiz_dist > 1e-6 {
            let desired_dir = horiz_move / horiz_dist;
            let base_res = world.move_character(center, r, hh, horiz_move, max_slope_cos);
            let base_horiz = Vec3::new(
                base_res.position.x - center.x,
                0.0,
                base_res.position.z - center.z,
            );
            let base_progress = base_horiz.dot(desired_dir);

            let mut chosen_center = base_res.position;

            if was_grounded
                && step_height > 1e-4
                && base_progress < horiz_dist - 1e-4
                && let Some((stepped_center, support_normal)) = self.try_step_up(
                    world,
                    center,
                    old_feet_y,
                    horiz_move,
                    desired_dir,
                    base_progress,
                    r,
                    hh,
                    center_offset,
                    step_height,
                    max_slope_cos,
                )
            {
                chosen_center = stepped_center;
                self.grounded = true;
                self.ground_normal = support_normal;
                self.vertical_velocity = 0.0;
                stepped = true;
                stepped_up = true;
            }

            center = chosen_center;
        }

        // 2. Strictly vertical settle, step-down snap, or airborne integration.
        if !stepped_up {
            if self.vertical_velocity > 0.0 {
                // Upward phase of a jump.
                let dy = self.vertical_velocity * dt;
                let top_center = center + Vec3::Y * hh;
                if let Some(hit) =
                    world.sweep_sphere(top_center, r * 0.99, Vec3::Y, dy + SKIN_WIDTH, None)
                {
                    let safe_up = (hit.distance - SKIN_WIDTH).max(0.0).min(dy);
                    center.y += safe_up;
                    self.vertical_velocity = 0.0;
                } else {
                    center.y += dy;
                    self.vertical_velocity -= gravity * dt;
                }
                self.grounded = false;
                self.ground_normal = Vec3::Y;
            } else if was_grounded {
                // Grounded settle or step-down snap: strictly vertical `sweep_sphere` with zero
                // lateral slide so standing on or walking off a sharp corner never drifts.
                let probe_r = (r - 0.0005).max(1e-3);
                let radial_pad = r - probe_r;
                let probe_dist = if horiz_dist > 1e-6 {
                    step_height + radial_pad + SKIN_WIDTH * 2.0
                } else {
                    0.05 + radial_pad + SKIN_WIDTH * 2.0
                };
                let bottom_center = center - Vec3::Y * hh;
                let probe_hit =
                    world.sweep_sphere(bottom_center, probe_r, Vec3::NEG_Y, probe_dist, None);
                let support = probe_hit.and_then(|hit| {
                    walkable_support_normal(world, hit, None, max_slope_cos).map(|n| (hit, n))
                });
                if let Some((hit, support_normal)) = support {
                    let drop = (hit.distance - radial_pad - SKIN_WIDTH).max(0.0);
                    center.y -= drop;
                    if drop > 0.02 {
                        stepped = true;
                    }
                    self.grounded = true;
                    self.ground_normal = support_normal;
                    self.vertical_velocity = 0.0;
                } else {
                    // Walked off a drop deeper than `step_height` or onto an unwalkable surface.
                    self.grounded = false;
                    self.ground_normal = Vec3::Y;
                    self.vertical_velocity -= gravity * dt;
                    self.fall_vertical(world, &mut center, r, hh, max_slope_cos, dt);
                }
            } else {
                // Airborne descent under gravity.
                self.vertical_velocity -= gravity * dt;
                self.fall_vertical(world, &mut center, r, hh, max_slope_cos, dt);
            }
        }

        self.position = center - Vec3::Y * center_offset;

        // 3. Analytic critically-damped vertical eye-height spring (zero horizontal lag).
        let target_eye_y = self.position.y + self.config.eye_height;
        let omega = self.config.eye_spring_omega;
        if omega <= 0.0 || !omega.is_finite() {
            self.eye_y = target_eye_y;
            self.eye_y_velocity = 0.0;
        } else {
            let x0 = self.eye_y - target_eye_y;
            let v0 = self.eye_y_velocity;
            let exp = (-omega * dt).exp();
            let c2 = v0 + omega * x0;
            self.eye_y = target_eye_y + exp * (x0 + c2 * dt);
            self.eye_y_velocity = exp * (v0 - omega * c2 * dt);
        }

        CharacterMoveResult {
            position: self.position,
            eye_position: self.eye_position(),
            grounded: self.grounded,
            ground_normal: self.ground_normal,
            stepped,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal step-up helper passes unpacked capsule geometry and move parameters"
    )]
    fn try_step_up(
        &self,
        world: &PhysicsWorld,
        center: Vec3,
        old_feet_y: f32,
        horiz_move: Vec3,
        desired_dir: Vec3,
        base_progress: f32,
        r: f32,
        hh: f32,
        center_offset: f32,
        step_height: f32,
        max_slope_cos: f32,
    ) -> Option<(Vec3, Vec3)> {
        // 1. Lift by available headroom up to `step_height`.
        let top_center = center + Vec3::Y * hh;
        let lift = match world.sweep_sphere(
            top_center,
            r * 0.99,
            Vec3::Y,
            step_height + SKIN_WIDTH,
            None,
        ) {
            Some(hit) => (hit.distance - SKIN_WIDTH).max(0.0).min(step_height),
            None => step_height,
        };
        if lift <= 1e-3 {
            return None;
        }

        // 2. Advance horizontally by the exact requested displacement (zero teleport lunge).
        let lifted_center = center + Vec3::Y * lift;
        let step_horiz = world.move_character(lifted_center, r, hh, horiz_move, max_slope_cos);
        let step_delta = Vec3::new(
            step_horiz.position.x - center.x,
            0.0,
            step_horiz.position.z - center.z,
        );
        let step_progress = step_delta.dot(desired_dir);
        if step_progress <= base_progress + 1e-4 {
            return None;
        }

        // 3. Pure vertical `sweep_sphere` drop onto the tread with walkable / flat-tread check.
        let probe_r = (r - 0.0005).max(1e-3);
        let radial_pad = r - probe_r;
        let drop_origin = Vec3::new(
            step_horiz.position.x,
            lifted_center.y - hh,
            step_horiz.position.z,
        );
        let drop_hit = world.sweep_sphere(
            drop_origin,
            probe_r,
            Vec3::NEG_Y,
            lift + radial_pad + SKIN_WIDTH * 2.0,
            None,
        )?;
        let support_normal =
            walkable_support_normal(world, drop_hit, Some(desired_dir), max_slope_cos)?;

        let safe_drop = (drop_hit.distance - radial_pad - SKIN_WIDTH).max(0.0);
        let new_center_y = lifted_center.y - safe_drop;
        let new_feet_y = new_center_y - center_offset;

        // Reject ledges taller than `step_height` and non-ascending drops.
        if new_feet_y > old_feet_y + step_height + 1e-3 || new_feet_y <= old_feet_y + 1e-4 {
            return None;
        }

        Some((
            Vec3::new(step_horiz.position.x, new_center_y, step_horiz.position.z),
            support_normal,
        ))
    }

    fn fall_vertical(
        &mut self,
        world: &PhysicsWorld,
        center: &mut Vec3,
        r: f32,
        hh: f32,
        max_slope_cos: f32,
        dt: f32,
    ) {
        let fall_dist = (-self.vertical_velocity * dt).max(0.0);
        let probe_r = (r - 0.0005).max(1e-3);
        let radial_pad = r - probe_r;
        let bottom_center = *center - Vec3::Y * hh;
        if let Some(hit) = world.sweep_sphere(
            bottom_center,
            probe_r,
            Vec3::NEG_Y,
            fall_dist + radial_pad + SKIN_WIDTH,
            None,
        ) {
            let safe_drop = (hit.distance - radial_pad - SKIN_WIDTH)
                .max(0.0)
                .min(fall_dist);
            center.y -= safe_drop;
            if let Some(support_normal) = walkable_support_normal(world, hit, None, max_slope_cos) {
                self.grounded = true;
                self.ground_normal = support_normal;
                self.vertical_velocity = 0.0;
            } else {
                self.grounded = false;
                self.ground_normal = Vec3::Y;
                self.vertical_velocity = 0.0;
            }
        } else {
            center.y -= fall_dist;
            self.grounded = false;
            self.ground_normal = Vec3::Y;
        }
    }
}

/// Validates that a downward `sweep_sphere` hit rests on either a directly walkable slope
/// (`hit.normal.y >= max_slope_cos`) or the sharp lip of a walkable flat tread.
fn walkable_support_normal(
    world: &PhysicsWorld,
    hit: SweepHit,
    preferred_dir: Option<Vec3>,
    max_slope_cos: f32,
) -> Option<Vec3> {
    if hit.normal.y >= max_slope_cos {
        return Some(hit.normal);
    }

    // When a sphere drops onto a 90° stair corner, the contact normal tilts away from `+Y`
    // toward the sphere center. Probe slightly behind the corner into the surface to verify
    // whether it is a flat/walkable tread rather than a steep unwalkable slope.
    let into_surface = match preferred_dir {
        Some(dir) if dir.length_squared() > 1e-6 => {
            Vec3::new(dir.x, 0.0, dir.z).normalize_or_zero()
        }
        _ => Vec3::new(-hit.normal.x, 0.0, -hit.normal.z).normalize_or_zero(),
    };
    if into_surface.length_squared() <= 1e-6 {
        return None;
    }

    let ray_origin = hit.point + into_surface * TREAD_PROBE_FORWARD + Vec3::Y * TREAD_PROBE_UP;
    let ray = Ray::new(ray_origin, Vec3::NEG_Y);
    let ray_hit = world.raycast(&ray, TREAD_PROBE_DIST, None)?;
    if ray_hit.normal.y >= max_slope_cos
        && (ray_hit.point.y - hit.point.y).abs() <= TREAD_HEIGHT_TOL
    {
        Some(ray_hit.normal)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PhysicsShape, RigidBody};

    fn add_box(world: &mut PhysicsWorld, min: Vec3, max: Vec3) {
        let center = (min + max) * 0.5;
        let half = (max - min) * 0.5;
        world.add_body(RigidBody::fixed(PhysicsShape::box_shape(half)).with_position(center));
    }

    /// Builds a narrow staircase: floor at y = 0, then `steps` steps ascending in `-Z`.
    fn staircase_world(steps: usize, riser: f32, tread: f32, width: f32) -> PhysicsWorld {
        let mut world = PhysicsWorld::new();
        let hw = width * 0.5;
        // Landing before stairs: z in [0, 4], top at y = 0.
        add_box(
            &mut world,
            Vec3::new(-hw, -0.5, 0.0),
            Vec3::new(hw, 0.0, 4.0),
        );
        for i in 0..steps {
            let z_front = -(i as f32) * tread;
            let z_back = z_front - tread;
            let top_y = (i + 1) as f32 * riser;
            add_box(
                &mut world,
                Vec3::new(-hw, -0.5, z_back),
                Vec3::new(hw, top_y, z_front),
            );
        }
        // Top landing.
        let top_y = steps as f32 * riser;
        let z_top = -(steps as f32) * tread;
        add_box(
            &mut world,
            Vec3::new(-hw, -0.5, z_top - 4.0),
            Vec3::new(hw, top_y, z_top),
        );
        world
    }

    #[test]
    fn narrow_staircase_ascent_and_descent_with_zero_lunge() {
        let steps = 8;
        let riser = 0.18;
        let tread = 0.28;
        let world = staircase_world(steps, riser, tread, 1.4);
        let config = CharacterControllerConfig::default()
            .with_radius(0.32)
            .with_height(1.8)
            .with_step_height(0.32)
            .with_eye_height(1.65)
            .with_eye_spring_omega(16.0);

        let mut ctrl = CharacterController::new(Vec3::new(0.0, 0.05, 1.5), config);
        let dt = 1.0 / 60.0;
        let speed = 2.4;
        let step_dz = speed * dt;

        // Settle onto the starting floor.
        for _ in 0..10 {
            ctrl.step(&world, CharacterMoveInput::default(), dt);
        }
        assert!(ctrl.is_grounded());
        assert!(ctrl.position().y.abs() < 0.01);

        // Ascend all 8 narrow steps and verify zero horizontal teleport lunge per frame.
        let mut saw_stepped = false;
        let mut max_eye_jump = 0.0_f32;
        let mut prev_eye_y = ctrl.eye_position().y;
        let target_z = -(steps as f32) * tread - 1.0;

        for _ in 0..240 {
            let prev_pos = ctrl.position();
            let res = ctrl.step(&world, CharacterMoveInput::from_xz(0.0, -step_dz), dt);
            let horiz_moved = Vec3::new(
                res.position.x - prev_pos.x,
                0.0,
                res.position.z - prev_pos.z,
            )
            .length();
            assert!(
                horiz_moved <= step_dz + 0.005,
                "horizontal lunge detected during ascent: moved {horiz_moved} > {step_dz}"
            );
            assert!(
                (res.eye_position.x - res.position.x).abs() < 1e-6
                    && (res.eye_position.z - res.position.z).abs() < 1e-6,
                "eye_position must have zero horizontal lag"
            );
            max_eye_jump = max_eye_jump.max((res.eye_position.y - prev_eye_y).abs());
            prev_eye_y = res.eye_position.y;
            saw_stepped |= res.stepped;
            if res.position.z <= target_z {
                break;
            }
        }

        let expected_top = steps as f32 * riser;
        assert!(saw_stepped, "expected step-up flag while climbing stairs");
        assert!(
            (ctrl.position().y - expected_top).abs() < 0.02,
            "expected to reach top landing y={expected_top}, got {}",
            ctrl.position().y
        );
        assert!(
            max_eye_jump < riser * 0.6,
            "eye spring should smooth stair transitions, max jump was {max_eye_jump}"
        );

        // Descend back down to the bottom landing with zero horizontal lunge.
        for _ in 0..240 {
            let prev_pos = ctrl.position();
            let res = ctrl.step(&world, CharacterMoveInput::from_xz(0.0, step_dz), dt);
            let horiz_moved = Vec3::new(
                res.position.x - prev_pos.x,
                0.0,
                res.position.z - prev_pos.z,
            )
            .length();
            assert!(
                horiz_moved <= step_dz + 0.005,
                "horizontal lunge detected during descent: moved {horiz_moved} > {step_dz}"
            );
            if res.position.z >= 1.5 {
                break;
            }
        }
        assert!(ctrl.is_grounded());
        assert!(
            ctrl.position().y.abs() < 0.02,
            "expected to return to bottom landing y=0, got {}",
            ctrl.position().y
        );
    }

    #[test]
    fn stopping_on_sharp_stair_edge_has_zero_lateral_drift() {
        let world = staircase_world(3, 0.2, 0.3, 2.0);
        let config = CharacterControllerConfig::default().with_step_height(0.32);
        let mut ctrl = CharacterController::new(Vec3::new(0.0, 0.02, 0.6), config);
        let dt = 1.0 / 60.0;

        // Settle and walk right onto the sharp lip of step 1 (z = 0.0).
        for _ in 0..10 {
            ctrl.step(&world, CharacterMoveInput::default(), dt);
        }
        for _ in 0..22 {
            ctrl.step(&world, CharacterMoveInput::from_xz(0.0, -0.02), dt);
        }
        assert!(ctrl.position().y > 0.01 && ctrl.position().y < 0.22);

        // Stop completely for 120 frames: must not drift laterally off the sharp corner.
        let stopped_pos = ctrl.position();
        for _ in 0..120 {
            let res = ctrl.step(&world, CharacterMoveInput::default(), dt);
            assert!(
                (res.position.x - stopped_pos.x).abs() < 1e-5
                    && (res.position.z - stopped_pos.z).abs() < 1e-5,
                "lateral drift on sharp edge: started at {stopped_pos:?}, drifted to {:?}",
                res.position
            );
            assert!(res.grounded, "character should stay grounded on stair edge");
        }
    }

    #[test]
    fn tall_ledge_is_rejected() {
        let mut world = PhysicsWorld::new();
        // Floor at y = 0.
        add_box(
            &mut world,
            Vec3::new(-3.0, -0.5, -3.0),
            Vec3::new(3.0, 0.0, 3.0),
        );
        // Tall ledge of height 0.75m (> step_height = 0.35m) starting at z = 0.
        add_box(
            &mut world,
            Vec3::new(-3.0, 0.0, -3.0),
            Vec3::new(3.0, 0.75, 0.0),
        );

        let config = CharacterControllerConfig::default()
            .with_radius(0.35)
            .with_step_height(0.35);
        let mut ctrl = CharacterController::new(Vec3::new(0.0, 0.02, 1.0), config);
        let dt = 1.0 / 60.0;

        for _ in 0..10 {
            ctrl.step(&world, CharacterMoveInput::default(), dt);
        }
        for _ in 0..90 {
            let res = ctrl.step(&world, CharacterMoveInput::from_xz(0.0, -0.04), dt);
            assert!(!res.stepped, "must not step up onto a 0.75m ledge");
        }
        assert!(
            ctrl.position().y < 0.05,
            "character climbed tall ledge to y={}",
            ctrl.position().y
        );
        assert!(
            ctrl.position().z >= config.radius - 0.02,
            "character penetrated tall ledge to z={}",
            ctrl.position().z
        );
    }

    #[test]
    fn eye_spring_is_smooth_bounded_and_overshoot_free() {
        let mut world = PhysicsWorld::new();
        add_box(
            &mut world,
            Vec3::new(-3.0, -0.5, -3.0),
            Vec3::new(3.0, 0.0, 3.0),
        );
        add_box(
            &mut world,
            Vec3::new(-3.0, 0.0, -3.0),
            Vec3::new(3.0, 0.30, 0.0),
        );

        let config = CharacterControllerConfig::default()
            .with_step_height(0.35)
            .with_eye_height(1.65)
            .with_eye_spring_omega(14.0);
        let mut ctrl = CharacterController::new(Vec3::new(0.0, 0.0, 1.0), config);
        let dt = 1.0 / 60.0;

        for _ in 0..5 {
            ctrl.step(&world, CharacterMoveInput::default(), dt);
        }
        let start_eye_y = ctrl.eye_position().y;
        let final_target_eye_y = 0.30 + SKIN_WIDTH + config.eye_height;

        // Walk up onto the 0.30m platform and then stand still so the spring converges.
        for i in 0..120 {
            let input = if i < 35 {
                CharacterMoveInput::from_xz(0.0, -0.05)
            } else {
                CharacterMoveInput::default()
            };
            let res = ctrl.step(&world, input, dt);
            assert!(
                res.eye_position.y >= start_eye_y - 1e-4
                    && res.eye_position.y <= final_target_eye_y + 1e-4,
                "eye_y out of bounds [{}..={}]: {}",
                start_eye_y,
                final_target_eye_y,
                res.eye_position.y
            );
        }
        assert!(
            (ctrl.eye_position().y - (ctrl.position().y + config.eye_height)).abs() < 1e-3,
            "eye spring did not converge: {} vs {}",
            ctrl.eye_position().y,
            ctrl.position().y + config.eye_height
        );
    }

    #[test]
    fn controller_is_bit_deterministic() {
        let world = staircase_world(5, 0.18, 0.3, 1.6);
        let config = CharacterControllerConfig::default();
        let dt = 1.0 / 60.0;

        let run = || {
            let mut ctrl = CharacterController::new(Vec3::new(0.0, 0.1, 1.2), config);
            let mut trace = Vec::new();
            for i in 0..120 {
                let input = if i == 40 {
                    CharacterMoveInput::from_xz(0.0, -0.04).with_jump_speed(3.5)
                } else {
                    CharacterMoveInput::from_xz(0.01 * (i as f32 * 0.1).sin(), -0.04)
                };
                trace.push(ctrl.step(&world, input, dt));
            }
            trace
        };

        assert_eq!(run(), run());
    }
}
