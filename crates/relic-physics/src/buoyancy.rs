//! Multi-point rigid-body Archimedes buoyancy, metacentric pitch/roll self-righting, quadratic
//! hydrodynamic drag, current drift, and two-way [`ShallowWaterField`] wake & splash coupling
//! ([`BuoyancyConfig`], [`BuoyancyPontoon`], [`PontoonProfile`], [`BuoyantBody`],
//! [`BuoyancyStepStats`], [`apply_buoyancy_step`], [`apply_buoyancy_step_with_config`]).

mod config;
#[cfg(test)]
mod tests;

use glam::{Mat3, Quat, Vec2, Vec3};
use relic_core::ShallowWaterField;

use crate::body::{BodyType, PhysicsShape, RigidBody, normalize_quat_safe};
use crate::world::PhysicsWorld;

use config::inferred_hull_radius;
pub use config::{
    BuoyancyConfig, BuoyancyPontoon, BuoyancyStepStats, BuoyantBody, DEFAULT_BUOYANCY_ANGULAR_DRAG,
    DEFAULT_BUOYANCY_FLOW_DRAG, DEFAULT_BUOYANCY_LINEAR_DRAG, DEFAULT_FLUID_DENSITY,
    PontoonProfile, SEAWATER_FLUID_DENSITY,
};

/// Evaluates the current submerged volume fraction (`0.0..=1.0`) of `item` without mutating
/// either `world` or `water`.
pub fn evaluate_body_submergence(
    world: &PhysicsWorld,
    water: &ShallowWaterField,
    item: &BuoyantBody,
    override_cfg: Option<&BuoyancyConfig>,
) -> f32 {
    let Some(body) = world.body(item.body_id) else {
        return 0.0;
    };
    let cfg = override_cfg.unwrap_or(&item.config);
    let grav_len = world.gravity.length();
    let up = if grav_len > 1e-6 {
        -world.gravity / grav_len
    } else {
        Vec3::Y
    };
    let mut fallback_pontoons = Vec::new();
    let pontoons = select_pontoons(item, cfg, &body.shape, &mut fallback_pontoons);
    if pontoons.is_empty() {
        return 0.0;
    }
    let rot = normalize_quat_safe(body.rotation);
    let rot_mat = Mat3::from_quat(rot);

    let mut weight_sum = 0.0_f32;
    let mut sub_sum = 0.0_f32;
    for p in pontoons {
        let w = p.volume_weight.max(1e-5);
        let (world_p, sub) =
            sample_pontoon_submergence(body.position, &rot_mat, up, p, water, cfg.water_level);
        let _ = world_p;
        weight_sum += w;
        sub_sum += w * sub;
    }
    if weight_sum > 0.0 {
        (sub_sum / weight_sum).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Integrates multi-point Archimedes buoyancy, restoring pitch/roll torque, quadratic hydrodynamic
/// drag, and horizontal flow drift on `bodies`, while feeding hull motion and splash impulses back
/// into `water` using each [`BuoyantBody`]'s [`BuoyancyConfig`].
pub fn apply_buoyancy_step(
    world: &mut PhysicsWorld,
    water: &mut ShallowWaterField,
    bodies: &[BuoyantBody],
    dt: f32,
) -> BuoyancyStepStats {
    apply_buoyancy_internal(world, water, bodies, None, dt)
}

/// Like [`apply_buoyancy_step`], applying a shared `override_config` (such as a scene-wide fluid
/// density or waterline setting) across every [`BuoyantBody`] in `bodies`.
pub fn apply_buoyancy_step_with_config(
    world: &mut PhysicsWorld,
    water: &mut ShallowWaterField,
    bodies: &[BuoyantBody],
    override_config: &BuoyancyConfig,
    dt: f32,
) -> BuoyancyStepStats {
    apply_buoyancy_internal(world, water, bodies, Some(override_config), dt)
}

fn select_pontoons<'a>(
    item: &'a BuoyantBody,
    cfg: &'a BuoyancyConfig,
    shape: &PhysicsShape,
    fallback_slot: &'a mut Vec<BuoyancyPontoon>,
) -> &'a [BuoyancyPontoon] {
    if !item.pontoons.is_empty() {
        &item.pontoons
    } else if !cfg.sample_points.is_empty() {
        &cfg.sample_points
    } else {
        *fallback_slot = BuoyancyPontoon::for_shape(shape);
        fallback_slot.as_slice()
    }
}

#[inline]
fn sample_pontoon_submergence(
    body_pos: Vec3,
    rot_mat: &Mat3,
    up: Vec3,
    p: &BuoyancyPontoon,
    water: &ShallowWaterField,
    water_level: f32,
) -> (Vec3, f32) {
    match p.profile {
        PontoonProfile::SphericalCapWorldXz => {
            let world_p = body_pos + Vec3::new(p.local_offset.x, 0.0, p.local_offset.z);
            let r = p.half_extents.y.max(1e-3);
            let surface_y = water_level + water.sample_height(world_p.x, world_p.z);
            let u = ((surface_y - (body_pos.y - r)) / (2.0 * r)).clamp(0.0, 1.0);
            let sub = u * u * (3.0 - 2.0 * u);
            (world_p, sub)
        }
        PontoonProfile::LinearBox => {
            let world_p = body_pos + (*rot_mat) * p.local_offset;
            let he = p.half_extents;
            let half_span = ((rot_mat.x_axis.dot(up)).abs() * he.x
                + (rot_mat.y_axis.dot(up)).abs() * he.y
                + (rot_mat.z_axis.dot(up)).abs() * he.z)
                .max(1e-3);
            let surface_y = water_level + water.sample_height(world_p.x, world_p.z);
            let sub = ((surface_y - (world_p.y - half_span)) / (2.0 * half_span)).clamp(0.0, 1.0);
            (world_p, sub)
        }
    }
}

fn apply_buoyancy_internal(
    world: &mut PhysicsWorld,
    water: &mut ShallowWaterField,
    bodies: &[BuoyantBody],
    override_cfg: Option<&BuoyancyConfig>,
    dt: f32,
) -> BuoyancyStepStats {
    if !dt.is_finite() || dt <= 0.0 || bodies.is_empty() {
        return BuoyancyStepStats::default();
    }
    let dt = dt.min(0.1);
    let grav = world.gravity;
    let g_mag = grav.length();
    let up = if g_mag > 1e-6 { -grav / g_mag } else { Vec3::Y };
    let flow: Vec2 = water.config().flow_velocity;
    let water_calm = water.is_at_rest() && flow.length_squared() <= 1e-8;

    let mut stats = BuoyancyStepStats::default();
    let mut sub_accum = 0.0_f32;
    let mut fallback_pontoons = Vec::new();

    for item in bodies {
        let Some(body_ref) = world.body(item.body_id) else {
            continue;
        };
        if body_ref.body_type != BodyType::Dynamic || body_ref.inv_mass() <= 0.0 {
            continue;
        }
        let cfg = override_cfg.unwrap_or(&item.config);
        let volume = item
            .displaced_volume
            .unwrap_or_else(|| body_ref.shape.volume())
            .max(0.0);
        if volume <= 0.0 || cfg.fluid_density <= 0.0 {
            continue;
        }

        stats.floating_body_count += 1;
        let hull_r = item
            .hull_radius
            .unwrap_or_else(|| inferred_hull_radius(&body_ref.shape));

        fallback_pontoons.clear();
        let pontoons = select_pontoons(item, cfg, &body_ref.shape, &mut fallback_pontoons);
        if pontoons.is_empty() {
            continue;
        }

        let weight_total: f32 = pontoons.iter().map(|p| p.volume_weight.max(1e-5)).sum();
        if weight_total <= 0.0 {
            continue;
        }
        let inv_weight_total = 1.0 / weight_total;

        let body_pos = body_ref.position;
        let body_rot = normalize_quat_safe(body_ref.rotation);
        let rot_mat = Mat3::from_quat(body_rot);
        let body_mass = body_ref.mass();
        let body_grav_scale = body_ref.gravity_scale;
        let body_lin_vel = body_ref.linear_velocity;
        let body_ang_vel = body_ref.angular_velocity;
        let body_sleeping = body_ref.sleeping;
        // The force found here is held for the whole of `dt`, so it is the force where the hull is
        // halfway through it. Taken where the step begins it lags the motion and feeds it: a light
        // flat hull, whose waterline is stiff for its mass, then bobs for ever on calm water.
        let mid_pos = body_pos + body_lin_vel * (0.5 * dt);
        let mid_mat = Mat3::from_quat(normalize_quat_safe(
            Quat::from_scaled_axis(body_ang_vel * (0.5 * dt)) * body_rot,
        ));
        let inv_mass = body_ref.inv_mass();
        let world_inv_i = body_ref.world_inv_inertia();

        let mut total_force = Vec3::ZERO;
        let mut total_torque = Vec3::ZERO;
        let mut body_sub_frac = 0.0_f32;
        let mut drag_force = Vec3::ZERO;
        let mut drag_torque = Vec3::ZERO;

        for p in pontoons {
            let norm_w = p.volume_weight.max(1e-5) * inv_weight_total;
            let (world_p, sub) =
                sample_pontoon_submergence(mid_pos, &mid_mat, up, p, water, cfg.water_level);
            if sub <= 0.0 {
                continue;
            }
            body_sub_frac += norm_w * sub;

            let (_, wave_normal) = water.sample_height_and_normal(world_p.x, world_p.z);
            let wave_vy = water.sample_vertical_velocity(world_p.x, world_p.z);

            // Archimedes upward buoyant force + Froude-Krylov wave-slope surge/pitch tilt.
            let displaced_mass = cfg.fluid_density * volume * norm_w * sub;
            let buoy_mag = displaced_mass * g_mag * body_grav_scale;
            // Preserve exact vertical equilibrium in calm water (wave_normal == Vec3::Y -> up),
            // while tilting horizontal Froude-Krylov pressure force along passing wave slopes.
            let horiz_slope = Vec3::new(wave_normal.x, 0.0, wave_normal.z) * 0.75;
            let f_buoy = up * buoy_mag + horiz_slope * buoy_mag;

            let lever = world_p - mid_pos;
            total_force += f_buoy;
            total_torque += lever.cross(f_buoy);

            // Local pontoon hydrodynamic drag & wave orbital velocity coupling.
            let water_vel = Vec3::new(flow.x, wave_vy, flow.y);
            let point_vel = body_lin_vel + body_ang_vel.cross(lever);
            let rel_vel = point_vel - water_vel;
            let rel_speed = rel_vel.length();
            if rel_speed > 1e-5 {
                let area_scale = volume.cbrt().powi(2).max(1e-3);
                // Viscous linear + quadratic pressure drag scaled by submerged pontoon weight.
                let lin_coeff = cfg.linear_drag * body_mass * 1.4;
                let quad_coeff = 0.32 * cfg.fluid_density * area_scale * cfg.linear_drag;
                let f_p_drag = -rel_vel * ((lin_coeff + quad_coeff * rel_speed) * norm_w * sub);
                drag_force += f_p_drag;
                drag_torque += lever.cross(f_p_drag);
            }

            // Explicit current drift pull toward `flow` when `flow_drag` differs from `linear_drag`.
            if flow.length_squared() > 1e-8 && cfg.flow_drag > 0.0 {
                let horiz_rel = Vec2::new(flow.x - point_vel.x, flow.y - point_vel.z);
                let f_flow = Vec3::new(horiz_rel.x, 0.0, horiz_rel.y)
                    * (cfg.flow_drag * body_mass * norm_w * sub);
                drag_force += f_flow;
                drag_torque += lever.cross(f_flow);
            }
        }

        if body_sub_frac <= 0.0 {
            continue;
        }
        body_sub_frac = body_sub_frac.clamp(0.0, 1.0);
        stats.submerged_body_count += 1;
        sub_accum += body_sub_frac;
        stats.total_buoyant_force += total_force.dot(up).max(0.0);

        // Keel ballast pendulum restoring torque: (R * ballast_offset) x (m * g).
        // Zero when upright (R * (0,-d,0) is parallel to g), and self-rights rolled/pitched hulls
        // without shifting vertical Archimedes draft.
        if item.ballast_offset.length_squared() > 1e-8 {
            let world_ballast = rot_mat * item.ballast_offset;
            let gravity_force = grav * (body_mass * body_grav_scale * body_sub_frac);
            total_torque += world_ballast.cross(gravity_force);
        }

        // Clamp linear hydrodynamic drag against explicit-Euler velocity reversal over `dt`.
        let water_com_vel = Vec3::new(
            flow.x,
            water.sample_vertical_velocity(body_pos.x, body_pos.z) * 0.45,
            flow.y,
        );
        let rel_com = body_lin_vel - water_com_vel;
        let max_drag_impulse_force = (0.82 * body_mass / dt) * rel_com.length();
        let drag_len = drag_force.length();
        if drag_len > max_drag_impulse_force && drag_len > 1e-6 {
            let scale = max_drag_impulse_force / drag_len;
            drag_force *= scale;
            drag_torque *= scale;
        }

        // Rotational hydrodynamic damping opposing angular velocity, clamped against 1-step reversal.
        if body_ang_vel.length_squared() > 1e-10 && cfg.angular_drag > 0.0 {
            let rot_damp_rate = (cfg.angular_drag * 2.4 * body_sub_frac).min(0.82 / dt);
            // Invert world_inv_i action approximately via principal inertia trace scale, or exact 3x3 solve:
            let approx_ang_decel = body_ang_vel * rot_damp_rate;
            let ang_torque = inverse_inertia_torque(&rot_mat, body_ref, approx_ang_decel);
            drag_torque -= ang_torque;
        }

        total_force += drag_force;
        total_torque += drag_torque;

        let net_lin_accel = (total_force + grav * (body_mass * body_grav_scale)) * inv_mass;
        let net_ang_accel = world_inv_i * total_torque;
        let near_hydrostatic_rest = water_calm
            && net_lin_accel.length() < 0.14
            && net_ang_accel.length() < 0.18
            && body_lin_vel.length() < 0.06
            && body_ang_vel.length() < 0.08;

        // Preserve sleeping islands (`0%` CPU/GPU churn) when the basin is calm and hydrostatic
        // equilibrium still holds; wake immediately if fluid density, waterline, current, or waves changed!
        if body_sleeping && near_hydrostatic_rest {
            continue;
        }

        if let Some(body_mut) = world.body_mut(item.body_id) {
            if !near_hydrostatic_rest {
                body_mut.wake_up();
            }
            body_mut.force_accum += total_force;
            body_mut.torque_accum += total_torque;
        }

        // Two-way hull -> shallow-water wake & splash feedback.
        if cfg.wake_coupling > 0.0 {
            let waterline_pos = Vec3::new(body_pos.x, cfg.water_level, body_pos.z);
            let rel_horiz_speed = (Vec2::new(body_lin_vel.x, body_lin_vel.z) - flow).length();
            if rel_horiz_speed >= 0.04 || body_lin_vel.y.abs() >= 0.05 {
                let wake_scale = cfg.wake_coupling * body_sub_frac.sqrt();
                water.add_hull_wake(waterline_pos, body_lin_vel * wake_scale, hull_r, dt);
                stats.wakes_emitted += 1;
            }
        }
    }

    if stats.floating_body_count > 0 {
        stats.mean_submerged_fraction =
            (sub_accum / (stats.floating_body_count as f32)).clamp(0.0, 1.0);
    }
    stats
}

#[inline]
fn inverse_inertia_torque(rot_mat: &Mat3, body: &RigidBody, desired_ang_decel: Vec3) -> Vec3 {
    let inv_local = body.local_inv_inertia();
    let ix = if inv_local.x > 1e-12 {
        1.0 / inv_local.x
    } else {
        0.0
    };
    let iy = if inv_local.y > 1e-12 {
        1.0 / inv_local.y
    } else {
        0.0
    };
    let iz = if inv_local.z > 1e-12 {
        1.0 / inv_local.z
    } else {
        0.0
    };
    let local_w = rot_mat.transpose() * desired_ang_decel;
    let local_tau = Vec3::new(local_w.x * ix, local_w.y * iy, local_w.z * iz);
    (*rot_mat) * local_tau
}
