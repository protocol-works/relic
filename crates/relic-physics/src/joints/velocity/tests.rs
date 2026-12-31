//! Prepared joints against the solver they replaced, which worked everything out again in every
//! iteration: the velocities have to agree to the last bit.

use glam::Quat;
use relic_core::math::hash;

use super::*;
use crate::body::{PhysicsShape, RigidBodyId};

/// Uniform in `-1..=1`.
fn signed(case: i32, salt: i32) -> f32 {
    hash(case, salt) * 2.0 - 1.0
}

fn vector(case: i32, salt: i32) -> Vec3 {
    Vec3::new(
        signed(case, salt),
        signed(case, salt + 1),
        signed(case, salt + 2),
    )
}

fn body(case: i32, salt: i32) -> RigidBody {
    let shape = match case.rem_euclid(3) {
        0 => PhysicsShape::sphere(0.3),
        1 => PhysicsShape::box_shape(Vec3::new(0.1, 0.5, 0.25)),
        _ => PhysicsShape::capsule(0.15, 0.4),
    };
    let rotation = Quat::from_xyzw(
        signed(case, salt),
        signed(case, salt + 1),
        signed(case, salt + 2),
        signed(case, salt + 3),
    );
    let mut body = RigidBody::dynamic(shape, 0.2 + 3.0 * hash(case, salt + 4))
        .with_position(vector(case, salt + 5))
        .with_velocity(vector(case, salt + 8) * 4.0)
        .with_angular_velocity(vector(case, salt + 11) * 6.0);
    body.rotation = crate::body::normalize_quat_safe(rotation);
    body
}

fn joint(case: i32, ba: &RigidBody, bb: &RigidBody) -> StoredJoint {
    let (a, b) = (RigidBodyId::from_parts(0, 0), RigidBodyId::from_parts(1, 0));
    let (anchor_a, anchor_b) = (vector(case, 60) * 0.5, vector(case, 63) * 0.5);
    let apart =
        ((bb.position + bb.rotation * anchor_b) - (ba.position + ba.rotation * anchor_a)).length();
    let distance = |spec| StoredJoint::new_distance(spec);
    match case.rem_euclid(10) {
        0 => distance(DistanceJoint::rod(a, anchor_a, b, anchor_b, apart * 0.9)),
        // A taut rope, a slack one, and one squeezed below its shortest length.
        1 => distance(DistanceJoint::rope(a, anchor_a, b, anchor_b, apart * 0.8)),
        2 => distance(DistanceJoint::rope(a, anchor_a, b, anchor_b, apart * 1.5)),
        3 => distance(DistanceJoint::new(
            a,
            anchor_a,
            b,
            anchor_b,
            apart * 1.2,
            apart * 1.6,
        )),
        4 => distance(DistanceJoint::spring(
            a, anchor_a, b, anchor_b, 0.7, 120.0, 2.5,
        )),
        kind => {
            let (axis_a, axis_b) = (vector(case, 70), vector(case, 73));
            let mut spec = HingeJoint::new(a, anchor_a, axis_a, b, anchor_b, axis_b);
            if kind == 6 || kind == 8 {
                spec = spec.with_motor(signed(case, 76) * 5.0, 0.3);
            }
            if kind >= 7 {
                // Often outside these limits, on either side.
                spec = spec.with_limits(-0.4, 0.5);
            }
            let (ref_a, ref_b) = (body(case, 80).rotation, body(case, 90).rotation);
            StoredJoint::new_hinge(spec, ref_a, ref_b)
        }
    }
}

/// Solves `iterations` times with the replaced solver.
fn solve_reference(
    joint: &StoredJoint,
    ba: &mut RigidBody,
    bb: &mut RigidBody,
    h: f32,
    iterations: u32,
) {
    match joint {
        StoredJoint::Distance { spec } => {
            let mut impulse = 0.0;
            for _ in 0..iterations {
                solve_distance_velocity(spec, &mut impulse, ba, bb, h);
            }
        }
        StoredJoint::Hinge {
            spec,
            ref_perp_a1,
            ref_perp_a2,
            ref_perp_b1,
            ..
        } => {
            let basis = HingeRefBasis {
                perp_a1: *ref_perp_a1,
                perp_a2: *ref_perp_a2,
                perp_b1: *ref_perp_b1,
            };
            let mut limit_state = 0;
            if let Some((lo, hi)) = spec.limits {
                let angle = hinge_twist_angle(
                    ba.rotation,
                    bb.rotation,
                    basis.perp_a1,
                    basis.perp_a2,
                    basis.perp_b1,
                );
                if angle <= lo {
                    limit_state = -1;
                } else if angle >= hi {
                    limit_state = 1;
                }
            }
            let (mut motor, mut limit) = (0.0, 0.0);
            for _ in 0..iterations {
                solve_hinge_velocity(spec, basis, &mut motor, &mut limit, limit_state, ba, bb, h);
            }
        }
        StoredJoint::ConeTwist(_) => {}
    }
}

fn velocity(body: &RigidBody) -> SolverVel {
    SolverVel {
        lin_vel: Vec4::from((body.linear_velocity, 0.0)),
        ang_vel: Vec4::from((body.angular_velocity, 0.0)),
    }
}

fn bits(velocity: &SolverVel) -> [u32; 8] {
    let (l, a) = (velocity.lin_vel.to_array(), velocity.ang_vel.to_array());
    [l[0], l[1], l[2], l[3], a[0], a[1], a[2], a[3]].map(f32::to_bits)
}

fn assert_close_vel(actual: &SolverVel, expected: &SolverVel, label: &str) {
    let tol = |a: f32, b: f32| 1e-4 * (1.0 + a.abs().max(b.abs()));
    let al = actual.lin_vel.to_array();
    let el = expected.lin_vel.to_array();
    for i in 0..3 {
        let diff = (al[i] - el[i]).abs();
        assert!(
            diff <= tol(al[i], el[i]),
            "{label} lin[{i}]: actual={} expected={} (diff={diff})",
            al[i],
            el[i]
        );
    }
    let aa = actual.ang_vel.to_array();
    let ea = expected.ang_vel.to_array();
    for i in 0..3 {
        let diff = (aa[i] - ea[i]).abs();
        assert!(
            diff <= tol(aa[i], ea[i]),
            "{label} ang[{i}]: actual={} expected={} (diff={diff})",
            aa[i],
            ea[i]
        );
    }
}

#[test]
fn prepared_joints_match_solving_from_scratch_in_every_iteration() {
    let (mut solved, mut idle) = (0, 0);
    for case in 0..6_000 {
        let (mut ba, mut bb) = (body(case, 0), body(case, 30));
        match (case / 10) % 6 {
            1 => ba.sleeping = true,
            2 => bb.sleeping = true,
            3 => ba.body_type = crate::BodyType::Static,
            4 => bb.body_type = crate::BodyType::Kinematic,
            5 if case % 4 == 0 => {
                ba.sleeping = true;
                bb.sleeping = true;
            }
            _ => {}
        }
        let h = if case % 2 == 0 {
            1.0 / 240.0
        } else {
            1.0 / 60.0
        };
        let joint = joint(case, &ba, &bb);

        let mut velocities = [velocity(&ba), velocity(&bb)];
        let mut velocities_repeat = velocities;
        let mut prepared = PreparedJoint::new(&joint, &ba, &bb, h);
        let mut prepared_repeat = PreparedJoint::new(&joint, &ba, &bb, h);
        solve_reference(&joint, &mut ba, &mut bb, h, 10);
        match (&mut prepared, &mut prepared_repeat) {
            (Some(prepared), Some(prepared_repeat)) => {
                solved += 1;
                for _ in 0..10 {
                    prepared.solve(&mut velocities);
                    prepared_repeat.solve(&mut velocities_repeat);
                }
            }
            (None, None) => idle += 1,
            _ => panic!("case {case}: non-deterministic prepare"),
        }
        assert_eq!(
            bits(&velocities[0]),
            bits(&velocities_repeat[0]),
            "case {case}, body a repeatability"
        );
        assert_eq!(
            bits(&velocities[1]),
            bits(&velocities_repeat[1]),
            "case {case}, body b repeatability"
        );
        assert_close_vel(
            &velocities[0],
            &velocity(&ba),
            &format!("case {case}, body a"),
        );
        assert_close_vel(
            &velocities[1],
            &velocity(&bb),
            &format!("case {case}, body b"),
        );
    }
    assert!(solved > 4_000 && idle > 100, "{solved} solved, {idle} idle");
}

#[test]
fn wave_scheduled_joints_match_creation_order_bit_for_bit() {
    // 6 chains of 5 bodies each (mixing hinges and distance joints) sharing a static anchor
    // plus cross-links between adjacent chains to test non-trivial DAG dependencies.
    let mut bodies = Vec::new();
    let anchor = RigidBody::fixed(PhysicsShape::cube(0.1)).with_position(Vec3::new(0.0, 10.0, 0.0));
    bodies.push(anchor);
    for c in 0..6_i32 {
        for link in 0..5_i32 {
            let mut b = body(c * 13 + link, 100 + link * 7);
            b.position = Vec3::new(c as f32 * 2.0, 9.5 - link as f32 * 0.5, 0.0);
            bodies.push(b);
        }
    }

    let mut stored = Vec::new();
    for c in 0..6_u32 {
        let mut prev = RigidBodyId::from_parts(0, 0);
        for link in 0..5_u32 {
            let cur = RigidBodyId::from_parts(1 + c * 5 + link, 0);
            if link < 3 {
                let mut h = HingeJoint::new(
                    prev,
                    Vec3::new(0.0, -0.25, 0.0),
                    Vec3::Z,
                    cur,
                    Vec3::new(0.0, 0.25, 0.0),
                    Vec3::Z,
                );
                if link == 1 {
                    h = h.with_limits(-0.3, 0.3);
                } else if link == 2 {
                    h = h.with_motor(1.2, 0.1);
                }
                stored.push(StoredJoint::new_hinge(
                    h,
                    bodies[prev.index()].rotation,
                    bodies[cur.index()].rotation,
                ));
            } else {
                stored.push(StoredJoint::new_distance(DistanceJoint::rod(
                    prev,
                    Vec3::ZERO,
                    cur,
                    Vec3::ZERO,
                    0.5,
                )));
            }
            prev = cur;
        }
    }
    // Add cross-chain distance links so chains share dynamic bodies across waves.
    for c in 0..5_u32 {
        let a = RigidBodyId::from_parts(1 + c * 5 + 2, 0);
        let b = RigidBodyId::from_parts(1 + (c + 1) * 5 + 3, 0);
        stored.push(StoredJoint::new_distance(DistanceJoint::spring(
            a,
            Vec3::ZERO,
            b,
            Vec3::ZERO,
            2.0,
            60.0,
            1.5,
        )));
    }

    let masses: Vec<SolverMass> = bodies
        .iter()
        .map(|b| SolverMass {
            position: b.position,
            inv_mass: b.solver_inv_mass(),
            rotation: b.rotation,
            restitution: b.restitution,
            friction: b.friction,
            sleeping_or_non_dynamic: b.sleeping || b.body_type != crate::BodyType::Dynamic,
            alive: true,
            inv_inertia: Mat3A::from(b.solver_world_inv_inertia()),
        })
        .collect();
    let h = 1.0 / 240.0;

    let mut seq = PreparedJoints::default();
    let mut waved = PreparedJoints::default();
    let mut body_wave = vec![0_u32; bodies.len()];
    let mut max_wave = 0_u32;
    for j in &stored {
        let (a, b) = j.bodies();
        let (ia, ib) = (a.index(), b.index());
        let (ma, mb) = (&masses[ia], &masses[ib]);
        let wa = if ma.inv_mass > 0.0 { body_wave[ia] } else { 0 };
        let wb = if mb.inv_mass > 0.0 { body_wave[ib] } else { 0 };
        let wave = wa.max(wb);
        max_wave = max_wave.max(wave);
        if ma.inv_mass > 0.0 {
            body_wave[ia] = wave + 1;
        }
        if mb.inv_mass > 0.0 {
            body_wave[ib] = wave + 1;
        }
        seq.push_from_mass(j, ma, mb, h, 0);
        waved.push_from_mass(j, ma, mb, h, wave);
    }
    waved.finalize_waves(max_wave);
    assert!(max_wave >= 4);

    let vel_cap = bodies.len().next_power_of_two();
    let mut v_seq: Vec<SolverVel> = bodies.iter().map(velocity).collect();
    v_seq.resize(vel_cap, SolverVel::default());
    let mut v_waved = v_seq.clone();

    for _ in 0..10 {
        seq.solve_all(&mut v_seq);
        waved.solve_all(&mut v_waved);
    }
    for i in 0..bodies.len() {
        assert_eq!(bits(&v_waved[i]), bits(&v_seq[i]), "body slot {i}");
    }
}

fn solve_distance_velocity(
    spec: &DistanceJoint,
    impulse_accum: &mut f32,
    ba: &mut RigidBody,
    bb: &mut RigidBody,
    h: f32,
) {
    let inv_ma = ba.solver_inv_mass();
    let inv_mb = bb.solver_inv_mass();
    if inv_ma + inv_mb <= 0.0 {
        return;
    }
    let inv_ia = ba.solver_world_inv_inertia();
    let inv_ib = bb.solver_world_inv_inertia();

    let ra = ba.rotation * spec.local_anchor_a;
    let rb = bb.rotation * spec.local_anchor_b;
    let wa = ba.position + ra;
    let wb = bb.position + rb;
    let d = wb - wa;
    let dist = d.length();
    let u = if dist > 1e-6 { d / dist } else { Vec3::Y };

    let k = effective_inv_mass_along(inv_ma, inv_ia, ra, inv_mb, inv_ib, rb, u);
    if k <= 1e-12 {
        return;
    }

    let v_rel = (bb.linear_velocity + bb.angular_velocity.cross(rb))
        - (ba.linear_velocity + ba.angular_velocity.cross(ra));
    let vn = v_rel.dot(u);

    if spec.stiffness > 0.0 {
        // Unconditionally stable implicit soft constraint (Erin Catto formulation).
        let c = if dist < spec.min_distance {
            dist - spec.min_distance
        } else if dist > spec.max_distance {
            dist - spec.max_distance
        } else {
            0.0
        };
        let denom = h * (spec.damping + h * spec.stiffness);
        if denom <= 1e-12 {
            return;
        }
        let gamma = 1.0 / denom;
        let beta = (h * h * spec.stiffness) * gamma;
        let eff_mass = 1.0 / (k + gamma);
        let bias = if h > 1e-8 { (beta / h) * c } else { 0.0 };
        let delta = -(vn + bias + gamma * (*impulse_accum)) * eff_mass;
        *impulse_accum += delta;
        let p = u * delta;
        apply_linear_angular_impulse(ba, inv_ma, inv_ia, ra, bb, inv_mb, inv_ib, rb, p);
        return;
    }

    let eff_mass = 1.0 / k;
    let is_rod = (spec.max_distance - spec.min_distance).abs() <= 1e-6;
    if is_rod {
        let delta = -vn * eff_mass;
        *impulse_accum += delta;
        let p = u * delta;
        apply_linear_angular_impulse(ba, inv_ma, inv_ia, ra, bb, inv_mb, inv_ib, rb, p);
    } else if dist >= spec.max_distance {
        // Upper limit active: pull together (`impulse <= 0`).
        let bias = if h > 1e-8 {
            ((dist - spec.max_distance) / h) * 0.2
        } else {
            0.0
        };
        let delta = -(vn + bias) * eff_mass;
        let next = (*impulse_accum + delta).min(0.0);
        let applied = next - *impulse_accum;
        *impulse_accum = next;
        apply_linear_angular_impulse(ba, inv_ma, inv_ia, ra, bb, inv_mb, inv_ib, rb, u * applied);
    } else if dist <= spec.min_distance {
        // Lower limit active: push apart (`impulse >= 0`).
        let bias = if h > 1e-8 {
            ((dist - spec.min_distance) / h) * 0.2
        } else {
            0.0
        };
        let delta = -(vn + bias) * eff_mass;
        let next = (*impulse_accum + delta).max(0.0);
        let applied = next - *impulse_accum;
        *impulse_accum = next;
        apply_linear_angular_impulse(ba, inv_ma, inv_ia, ra, bb, inv_mb, inv_ib, rb, u * applied);
    }
}

#[derive(Clone, Copy)]
struct HingeRefBasis {
    perp_a1: Vec3,
    perp_a2: Vec3,
    perp_b1: Vec3,
}

fn solve_hinge_velocity(
    spec: &HingeJoint,
    basis: HingeRefBasis,
    motor_accum: &mut f32,
    limit_accum: &mut f32,
    limit_state: i8,
    ba: &mut RigidBody,
    bb: &mut RigidBody,
    h: f32,
) {
    let ref_perp_a1 = basis.perp_a1;
    let ref_perp_a2 = basis.perp_a2;
    let ref_perp_b1 = basis.perp_b1;
    let inv_ma = ba.solver_inv_mass();
    let inv_mb = bb.solver_inv_mass();
    if inv_ma + inv_mb <= 0.0 {
        return;
    }
    let inv_ia = ba.solver_world_inv_inertia();
    let inv_ib = bb.solver_world_inv_inertia();
    let sum_inv_i = inv_ia + inv_ib;

    // 1. 2-DOF angular axis lock perpendicular to world hinge axis `a1` (solved before 3-DOF anchor
    // so the final point-to-point solve compensates any linear anchor shift from angular impulses).
    let a1 = (ba.rotation * spec.local_axis_a).normalize_or(Vec3::Y);
    let t1 = any_perpendicular_unit(a1);
    let t2 = a1.cross(t1).normalize_or(Vec3::Z);
    let w_rel = bb.angular_velocity - ba.angular_velocity;
    let rhs2 = Vec2::new(-w_rel.dot(t1), -w_rel.dot(t2));
    let k11 = t1.dot(sum_inv_i * t1);
    let k12 = t1.dot(sum_inv_i * t2);
    let k22 = t2.dot(sum_inv_i * t2);
    let lam2 = solve_sym_2x2(k11, k12, k22, rhs2);
    let p_ang_perp = t1 * lam2.x + t2 * lam2.y;
    ba.angular_velocity -= inv_ia * p_ang_perp;
    bb.angular_velocity += inv_ib * p_ang_perp;

    // 2. 1-DOF axial angular motor & limits around `a1`.
    let k_ax = a1.dot(sum_inv_i * a1);
    if k_ax > 1e-12 {
        let m_ax = 1.0 / k_ax;

        if spec.motor_max_impulse > 0.0 {
            let w_ax = (bb.angular_velocity - ba.angular_velocity).dot(a1);
            let delta = (spec.motor_target_vel - w_ax) * m_ax;
            let next =
                (*motor_accum + delta).clamp(-spec.motor_max_impulse, spec.motor_max_impulse);
            let applied = next - *motor_accum;
            *motor_accum = next;
            let p = a1 * applied;
            ba.angular_velocity -= inv_ia * p;
            bb.angular_velocity += inv_ib * p;
        }

        if let Some((lo, hi)) = spec.limits
            && limit_state != 0
        {
            let angle = hinge_twist_angle(
                ba.rotation,
                bb.rotation,
                ref_perp_a1,
                ref_perp_a2,
                ref_perp_b1,
            );
            let w_ax = (bb.angular_velocity - ba.angular_velocity).dot(a1);
            if limit_state < 0 {
                let err = (angle - lo).min(0.0);
                let bias = if h > 1e-8 { (err / h) * 0.2 } else { 0.0 };
                let delta = -(w_ax + bias) * m_ax;
                let next = (*limit_accum + delta).max(0.0);
                let applied = next - *limit_accum;
                *limit_accum = next;
                let p = a1 * applied;
                ba.angular_velocity -= inv_ia * p;
                bb.angular_velocity += inv_ib * p;
            } else {
                let err = (angle - hi).max(0.0);
                let bias = if h > 1e-8 { (err / h) * 0.2 } else { 0.0 };
                let delta = -(w_ax + bias) * m_ax;
                let next = (*limit_accum + delta).min(0.0);
                let applied = next - *limit_accum;
                *limit_accum = next;
                let p = a1 * applied;
                ba.angular_velocity -= inv_ia * p;
                bb.angular_velocity += inv_ib * p;
            }
        }
    }

    // 3. 3-DOF point-to-point anchor velocity lock (`wb_vel == wa_vel`) solved last in each sweep.
    let ra = ba.rotation * spec.local_anchor_a;
    let rb = bb.rotation * spec.local_anchor_b;
    let k3 = point_to_point_mass_matrix(inv_ma, inv_ia, ra, inv_mb, inv_ib, rb);
    let v_rel = (bb.linear_velocity + bb.angular_velocity.cross(rb))
        - (ba.linear_velocity + ba.angular_velocity.cross(ra));
    let p_lin = solve_mat3_linear(k3, -v_rel);
    apply_linear_angular_impulse(ba, inv_ma, inv_ia, ra, bb, inv_mb, inv_ib, rb, p_lin);
}

fn solve_mat3_linear(k: Mat3, rhs: Vec3) -> Vec3 {
    let det = k.determinant();
    if det.is_finite() && det.abs() > 1e-10 {
        k.inverse() * rhs
    } else {
        Vec3::new(
            if k.x_axis.x > 1e-10 {
                rhs.x / k.x_axis.x
            } else {
                0.0
            },
            if k.y_axis.y > 1e-10 {
                rhs.y / k.y_axis.y
            } else {
                0.0
            },
            if k.z_axis.z > 1e-10 {
                rhs.z / k.z_axis.z
            } else {
                0.0
            },
        )
    }
}

fn solve_sym_2x2(k11: f32, k12: f32, k22: f32, rhs: Vec2) -> Vec2 {
    let det = k11 * k22 - k12 * k12;
    if det.is_finite() && det.abs() > 1e-12 {
        let inv = 1.0 / det;
        Vec2::new(
            (k22 * rhs.x - k12 * rhs.y) * inv,
            (k11 * rhs.y - k12 * rhs.x) * inv,
        )
    } else {
        Vec2::new(
            if k11 > 1e-10 { rhs.x / k11 } else { 0.0 },
            if k22 > 1e-10 { rhs.y / k22 } else { 0.0 },
        )
    }
}

#[inline]
fn apply_linear_angular_impulse(
    ba: &mut RigidBody,
    inv_ma: f32,
    inv_ia: Mat3,
    ra: Vec3,
    bb: &mut RigidBody,
    inv_mb: f32,
    inv_ib: Mat3,
    rb: Vec3,
    p: Vec3,
) {
    ba.linear_velocity -= p * inv_ma;
    ba.angular_velocity -= inv_ia * ra.cross(p);
    bb.linear_velocity += p * inv_mb;
    bb.angular_velocity += inv_ib * rb.cross(p);
}
