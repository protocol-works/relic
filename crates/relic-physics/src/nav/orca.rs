//! Reciprocal Velocity Obstacles (RVO2 / ORCA) half-plane construction and incremental 2D linear
//! programming solver (`O(k)` expected / deterministic bound per agent).

use std::f32::consts::TAU;

use glam::Vec2;
use relic_core::math::hash;

const RVO_EPS: f32 = 1e-6;

/// Directed 2D half-plane constraint in horizontal `(X, Z)` velocity space.
///
/// Permitted velocities `v` lie to the left of (or on) the boundary line passing through
/// [`Self::point`] along unit tangent [`Self::direction`]:
/// `det(direction, v - point) >= 0.0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct OrcaLine {
    pub(crate) point: Vec2,
    pub(crate) direction: Vec2,
}

/// Pairwise parameters for constructing Agent `A`'s reciprocal ORCA constraint against Agent `B`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AgentOrcaInput {
    pub(crate) id_a: u32,
    pub(crate) pos_a: Vec2,
    pub(crate) vel_a: Vec2,
    pub(crate) radius_a: f32,
    pub(crate) id_b: u32,
    pub(crate) pos_b: Vec2,
    pub(crate) vel_b: Vec2,
    pub(crate) radius_b: f32,
    pub(crate) inv_time_horizon: f32,
    pub(crate) inv_dt: f32,
    pub(crate) responsibility: f32,
}

#[inline]
pub(crate) fn det2(a: Vec2, b: Vec2) -> f32 {
    a.x * b.y - a.y * b.x
}

/// Builds the ORCA half-plane constraint for Agent `A` avoiding Agent `B`.
pub(crate) fn compute_agent_orca_line(inp: AgentOrcaInput) -> OrcaLine {
    let rel_pos = inp.pos_b - inp.pos_a;
    let rel_vel = inp.vel_a - inp.vel_b;
    let dist_sq = rel_pos.length_squared();
    let combined_radius = inp.radius_a + inp.radius_b;
    let combined_radius_sq = combined_radius * combined_radius;

    let (direction, u) = if dist_sq > combined_radius_sq {
        // No current overlap: project relative velocity onto truncated Velocity Obstacle cone.
        let w = rel_vel - inp.inv_time_horizon * rel_pos;
        let w_len_sq = w.length_squared();
        let dot1 = w.dot(rel_pos);

        if dot1 < 0.0 && dot1 * dot1 > combined_radius_sq * w_len_sq {
            // Project onto front cutoff circle.
            let w_len = w_len_sq.sqrt();
            let unit_w = if w_len > RVO_EPS {
                w / w_len
            } else {
                (-rel_pos).normalize_or(Vec2::X)
            };
            let dir = Vec2::new(unit_w.y, -unit_w.x);
            let u_vec = (combined_radius * inp.inv_time_horizon - w_len) * unit_w;
            (dir, u_vec)
        } else {
            // Project onto left or right cone leg. Note `det2(rel_pos, w)` has identical sign for
            // both A and B (`det(-rel_pos, -w) == +det(rel_pos, w)`), so `<= 0.0` cooperatively
            // selects the reciprocal right-hand leg on head-on encounters.
            let leg = (dist_sq - combined_radius_sq).max(0.0).sqrt();
            let dir = if det2(rel_pos, w) > 0.0 {
                Vec2::new(
                    rel_pos.x * leg - rel_pos.y * combined_radius,
                    rel_pos.x * combined_radius + rel_pos.y * leg,
                ) / dist_sq
            } else {
                -Vec2::new(
                    rel_pos.x * leg + rel_pos.y * combined_radius,
                    -rel_pos.x * combined_radius + rel_pos.y * leg,
                ) / dist_sq
            };
            let dot2 = rel_vel.dot(dir);
            let u_vec = dot2 * dir - rel_vel;
            (dir, u_vec)
        }
    } else {
        // Overlapping disks: resolve separation within single step `dt`.
        let w = rel_vel - inp.inv_dt * rel_pos;
        let w_len = w.length();
        let unit_w = if w_len > RVO_EPS {
            w / w_len
        } else {
            let angle = hash(inp.id_a as i32, inp.id_b as i32) * TAU;
            let sign = if inp.id_a <= inp.id_b { 1.0 } else { -1.0 };
            Vec2::new(angle.cos(), angle.sin()) * sign
        };
        let dir = Vec2::new(unit_w.y, -unit_w.x);
        let u_vec = (combined_radius * inp.inv_dt - w_len) * unit_w;
        (dir, u_vec)
    };

    OrcaLine {
        point: inp.vel_a + inp.responsibility * u,
        direction,
    }
}

/// Builds a convex tangential half-plane constraint keeping an agent of `radius` from crossing
/// static wall segment `[seg_a, seg_b]` within `inv_horizon`.
pub(crate) fn compute_obstacle_orca_line(
    pos: Vec2,
    radius: f32,
    seg_a: Vec2,
    seg_b: Vec2,
    max_speed: f32,
    time_horizon: f32,
    inv_dt: f32,
) -> Option<OrcaLine> {
    let ab = seg_b - seg_a;
    let ab_len_sq = ab.length_squared();
    let t = if ab_len_sq > 1e-12 {
        ((pos - seg_a).dot(ab) / ab_len_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let closest = seg_a + ab * t;
    let diff = pos - closest;
    let dist_sq = diff.length_squared();
    let range = radius + max_speed * time_horizon;
    if dist_sq > range * range {
        return None;
    }

    let dist = dist_sq.sqrt();
    let outward_n = if dist > RVO_EPS {
        diff / dist
    } else {
        Vec2::new(-ab.y, ab.x).normalize_or(Vec2::Y)
    };
    let clearance = dist - radius;
    let inv_t = if clearance >= 0.0 {
        1.0 / time_horizon.max(1e-3)
    } else {
        inv_dt
    };
    // Permitted half-plane: `v · outward_n >= -clearance * inv_t`.
    let min_normal_vel = -clearance * inv_t;
    Some(OrcaLine {
        point: outward_n * min_normal_vel,
        direction: Vec2::new(outward_n.y, -outward_n.x),
    })
}

/// Solves for the collision-free velocity inside `||v|| <= max_speed` closest to `opt_vel`,
/// falling back to RVO2's minimal-penetration 3D LP relaxation (`linear_program_3`) when dense
/// half-planes become mutually infeasible.
pub(crate) fn solve_orca_velocity(
    lines: &[OrcaLine],
    num_obst_lines: usize,
    max_speed: f32,
    opt_vel: Vec2,
    proj_scratch: &mut Vec<OrcaLine>,
) -> Vec2 {
    match linear_program_2(lines, max_speed, opt_vel, false) {
        Ok(vel) => vel,
        Err((line_fail, mut partial)) => {
            linear_program_3(
                lines,
                num_obst_lines,
                line_fail,
                max_speed,
                &mut partial,
                proj_scratch,
            );
            partial
        }
    }
}

fn linear_program_1(
    lines: &[OrcaLine],
    line_no: usize,
    radius: f32,
    opt_vel: Vec2,
    direction_opt: bool,
) -> Option<Vec2> {
    let line = lines[line_no];
    let dot_product = line.point.dot(line.direction);
    let discriminant = dot_product * dot_product + radius * radius - line.point.length_squared();
    if discriminant < 0.0 {
        return None;
    }

    let sqrt_disc = discriminant.sqrt();
    let mut t_left = -dot_product - sqrt_disc;
    let mut t_right = -dot_product + sqrt_disc;

    for prev in &lines[..line_no] {
        let denom = det2(line.direction, prev.direction);
        let numer = det2(prev.direction, line.point - prev.point);
        if denom.abs() <= RVO_EPS {
            if numer < 0.0 {
                return None;
            }
            continue;
        }
        let t = numer / denom;
        if denom > 0.0 {
            t_right = t_right.min(t);
        } else {
            t_left = t_left.max(t);
        }
        if t_left > t_right {
            return None;
        }
    }

    let t_opt = if direction_opt {
        if opt_vel.dot(line.direction) > 0.0 {
            t_right
        } else {
            t_left
        }
    } else {
        line.direction
            .dot(opt_vel - line.point)
            .clamp(t_left, t_right)
    };

    Some(line.point + t_opt * line.direction)
}

fn linear_program_2(
    lines: &[OrcaLine],
    radius: f32,
    opt_vel: Vec2,
    direction_opt: bool,
) -> Result<Vec2, (usize, Vec2)> {
    let mut result = if direction_opt || opt_vel.length_squared() > radius * radius {
        opt_vel.normalize_or_zero() * radius
    } else {
        opt_vel
    };

    for (i, line) in lines.iter().enumerate() {
        if det2(line.direction, line.point - result) > 0.0 {
            match linear_program_1(lines, i, radius, opt_vel, direction_opt) {
                Some(updated) => result = updated,
                None => return Err((i, result)),
            }
        }
    }

    Ok(result)
}

fn linear_program_3(
    lines: &[OrcaLine],
    num_obst_lines: usize,
    begin_line: usize,
    radius: f32,
    result: &mut Vec2,
    proj_lines: &mut Vec<OrcaLine>,
) {
    let mut distance = 0.0_f32;

    for i in begin_line..lines.len() {
        let li = lines[i];
        if det2(li.direction, li.point - *result) > distance {
            proj_lines.clear();
            let obst_end = num_obst_lines.min(lines.len());
            proj_lines.extend_from_slice(&lines[..obst_end]);

            for &lj in &lines[obst_end..i] {
                let determinant = det2(li.direction, lj.direction);
                let point = if determinant.abs() <= RVO_EPS {
                    if li.direction.dot(lj.direction) > 0.0 {
                        continue;
                    }
                    0.5 * (li.point + lj.point)
                } else {
                    li.point
                        + (det2(lj.direction, li.point - lj.point) / determinant) * li.direction
                };
                let dir = (lj.direction - li.direction).normalize_or_zero();
                if dir.length_squared() > 0.5 {
                    proj_lines.push(OrcaLine {
                        point,
                        direction: dir,
                    });
                }
            }

            let opt_dir = Vec2::new(-li.direction.y, li.direction.x);
            if let Ok(updated) = linear_program_2(proj_lines, radius, opt_dir, true) {
                *result = updated;
            }
            distance = det2(li.direction, li.point - *result);
        }
    }
}
