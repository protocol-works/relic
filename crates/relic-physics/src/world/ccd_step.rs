//! Substep Continuous Collision Detection (CCD) advancement & impulse response, plus sleeping-island
//! introspection and island wake helpers on [`PhysicsWorld`].

use glam::{Mat3A, Quat, Vec3, Vec3A};
use relic_core::Aabb;

use super::PhysicsWorld;
use crate::body::{BodyType, RigidBodyId, normalize_quat_safe};
use crate::ccd::{CcdToiHit, SweptShape, compute_ccd_toi};
use crate::solver::{POSITION_SLOP, SolverMass, SolverPosBody, SolverVel};

const MAX_CCD_SUBSTEP_IMPACTS: usize = 4;
const CCD_SKIN_BACKOFF: f32 = 1e-4;
const CCD_RESTITUTION_THRESHOLD: f32 = 1.0;

#[inline]
fn integrate_pose(pos: Vec3, rot: Quat, lin_vel: Vec3, ang_vel: Vec3, dt: f32) -> (Vec3, Quat) {
    let next_pos = pos + lin_vel * dt;
    let next_rot = if ang_vel.length_squared() <= 1e-12 {
        rot
    } else {
        let dq = Quat::from_xyzw(ang_vel.x, ang_vel.y, ang_vel.z, 0.0) * rot;
        normalize_quat_safe(rot + dq * (0.5 * dt))
    };
    (next_pos, next_rot)
}

#[inline]
fn uf_find_local(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

impl PhysicsWorld {
    /// Rebuilds `active_non_static_slots` and pins solver/broadphase state for sleeping dynamic bodies.
    pub(super) fn refresh_active_non_static_slots(&mut self, norm_passes: u32, sync_aabb: bool) {
        self.scratch.active_non_static_slots.clear();
        self.scratch.any_sleeping_dynamic = false;
        for idx in 0..self.scratch.non_static_slots.len() {
            let slot_idx = self.scratch.non_static_slots[idx];
            let i = slot_idx as usize;
            let entry = &mut self.slots[i];
            let Some(slot) = &mut entry.slot else {
                continue;
            };
            if slot.body.body_type == BodyType::Dynamic && slot.body.sleeping {
                self.scratch.any_sleeping_dynamic = true;
                for _ in 0..norm_passes {
                    let next = normalize_quat_safe(slot.body.rotation);
                    if next.to_array().map(f32::to_bits)
                        == slot.body.rotation.to_array().map(f32::to_bits)
                    {
                        break;
                    }
                    slot.body.rotation = next;
                }
                slot.body.force_accum = Vec3::ZERO;
                slot.body.torque_accum = Vec3::ZERO;
                self.scratch.norm_rots[i] = slot.body.rotation;
                self.scratch.expected_travel[i] = 0.0;
                self.scratch.travel[i] = 0.0;
                self.scratch.body_moved[i] = false;
                self.scratch.vel_bodies[i] = SolverVel::default();
                self.scratch.mass_bodies[i] = SolverMass {
                    position: slot.body.position,
                    inv_mass: 0.0,
                    rotation: slot.body.rotation,
                    restitution: slot.body.restitution,
                    friction: slot.body.friction,
                    sleeping_or_non_dynamic: true,
                    alive: true,
                    inv_inertia: Mat3A::ZERO,
                };
                self.scratch.pos_bodies[i] = SolverPosBody {
                    position: slot.body.position,
                    epoch: 1,
                    rotation: slot.body.rotation,
                    local_inv_inertia: Vec3::ZERO,
                };
                let id = RigidBodyId::from_parts(slot_idx, entry.generation);
                let aabb = sync_aabb.then(|| slot.world_aabb());
                self.scratch
                    .bvh_broadphase
                    .sync_single_slot(i, id, BodyType::Dynamic, true, aabb);
            } else {
                self.scratch.active_non_static_slots.push(slot_idx);
            }
        }
    }

    /// Integrates linear and angular velocities over substep `h`, engaging multi-impact continuous
    /// time-of-impact sweeping (`compute_ccd_toi`) for any awake dynamic body with `body.ccd == true`
    /// whose substep travel exceeds [`POSITION_SLOP`]. Returns `true` if a sleeping body was woken.
    pub(super) fn integrate_positions_with_ccd(&mut self, h: f32) -> bool {
        let mut any_ccd = false;
        for &slot_idx in &self.scratch.active_non_static_slots {
            let i = slot_idx as usize;
            let Some(slot) = &self.slots[i].slot else {
                continue;
            };
            let b = &slot.body;
            if b.ccd && b.body_type == BodyType::Dynamic && !b.sleeping {
                let reach = self.scratch.bound_radius[i];
                let travel = (b.linear_velocity.length() + b.angular_velocity.length() * reach) * h;
                if travel > POSITION_SLOP {
                    any_ccd = true;
                    break;
                }
            }
        }

        // Fast path (zero CCD bodies active): 100% bit-identical to discrete Euler integration.
        if !any_ccd {
            for &slot_idx in &self.scratch.active_non_static_slots {
                let i = slot_idx as usize;
                let Some(slot) = &mut self.slots[i].slot else {
                    continue;
                };
                let b = &mut slot.body;
                let moves = match b.body_type {
                    BodyType::Dynamic => !b.sleeping,
                    BodyType::Kinematic => true,
                    BodyType::Static => false,
                };
                if moves {
                    b.position += b.linear_velocity * h;
                    let w = b.angular_velocity;
                    let dq = Quat::from_xyzw(w.x, w.y, w.z, 0.0) * b.rotation;
                    b.rotation = normalize_quat_safe(b.rotation + dq * (0.5 * h));

                    let reach = self.scratch.bound_radius[i];
                    let speed = b.linear_velocity.length() + w.length() * reach;
                    Self::add_travel(&mut self.scratch.travel, i, speed * h);
                }
            }
            return false;
        }

        // Snapshot pre-integration poses for non-CCD bodies so moving kinematic/dynamic targets are
        // swept in accurate relative time `[0, h]`, then advance non-CCD bodies first.
        let slot_len = self.slots.len();
        self.scratch.ccd_start_poses.clear();
        self.scratch
            .ccd_start_poses
            .resize(slot_len, (Vec3::ZERO, Quat::IDENTITY));
        self.scratch.ccd_slots.clear();

        for &slot_idx in &self.scratch.active_non_static_slots {
            let i = slot_idx as usize;
            let Some(slot) = &mut self.slots[i].slot else {
                continue;
            };
            let b = &mut slot.body;
            self.scratch.ccd_start_poses[i] = (b.position, b.rotation);
            let moves = match b.body_type {
                BodyType::Dynamic => !b.sleeping,
                BodyType::Kinematic => true,
                BodyType::Static => false,
            };
            if !moves {
                continue;
            }
            let reach = self.scratch.bound_radius[i];
            let travel = (b.linear_velocity.length() + b.angular_velocity.length() * reach) * h;
            if b.ccd && b.body_type == BodyType::Dynamic && travel > POSITION_SLOP {
                self.scratch.ccd_slots.push(slot_idx);
            } else {
                let (np, nr) = integrate_pose(
                    b.position,
                    b.rotation,
                    b.linear_velocity,
                    b.angular_velocity,
                    h,
                );
                b.position = np;
                b.rotation = nr;
                slot.aabb_cache = None;
                Self::add_travel(&mut self.scratch.travel, i, travel);
            }
        }

        // Advance each CCD body through up to `MAX_CCD_SUBSTEP_IMPACTS` continuous collisions.
        let mut woke_any = false;
        for ccd_idx in 0..self.scratch.ccd_slots.len() {
            let slot_a = self.scratch.ccd_slots[ccd_idx] as usize;
            woke_any |= self.advance_single_ccd_body(slot_a, h);
        }
        woke_any
    }

    fn advance_single_ccd_body(&mut self, slot_a: usize, substep_h: f32) -> bool {
        let mut woke_any = false;
        let mut elapsed_frac = 0.0_f32;
        let reach_a = self.scratch.bound_radius[slot_a];
        let gen_a = self.slots[slot_a].generation;
        let id_a = RigidBodyId::from_parts(slot_a as u32, gen_a);

        let mut last_hit_normal: Option<(usize, Vec3)> = None;
        for impact_idx in 0..MAX_CCD_SUBSTEP_IMPACTS {
            let rem_frac = 1.0 - elapsed_frac;
            let rem_h = substep_h * rem_frac;
            if rem_h <= 1e-7 {
                break;
            }

            let Some(sa) = self.slots[slot_a].slot.as_ref() else {
                return woke_any;
            };
            let lin_a = sa.body.linear_velocity;
            let ang_a = sa.body.angular_velocity;
            let step_travel = (lin_a.length() + ang_a.length() * reach_a) * rem_h;
            if step_travel <= 1e-5 {
                break;
            }

            // Collect candidate target slots whose swept AABB overlaps `a`'s swept AABB.
            let swept_a_box = SweptShape {
                shape: &sa.body.shape,
                bvh: sa.valid_cached_bvh(),
                start_pos: sa.body.position,
                start_rot: sa.body.rotation,
                lin_vel: lin_a,
                ang_vel: ang_a,
                bound_radius: reach_a,
            }
            .swept_aabb(rem_h);

            self.collect_ccd_candidates(id_a, &swept_a_box);

            // Evaluate exact TOI against all candidate colliders.
            let mut earliest: Option<(usize, CcdToiHit)> = None;
            {
                let Some(sa) = self.slots[slot_a].slot.as_ref() else {
                    return woke_any;
                };
                let swept_a = SweptShape {
                    shape: &sa.body.shape,
                    bvh: sa.valid_cached_bvh(),
                    start_pos: sa.body.position,
                    start_rot: sa.body.rotation,
                    lin_vel: sa.body.linear_velocity,
                    ang_vel: sa.body.angular_velocity,
                    bound_radius: reach_a,
                };

                for cand_i in 0..self.scratch.ccd_candidates.len() {
                    let slot_b = self.scratch.ccd_candidates[cand_i] as usize;
                    let Some(sb) = self.slots.get(slot_b).and_then(|e| e.slot.as_ref()) else {
                        continue;
                    };
                    let id_b =
                        RigidBodyId::from_parts(slot_b as u32, self.slots[slot_b].generation);
                    let pair = if id_a < id_b {
                        (id_a, id_b)
                    } else {
                        (id_b, id_a)
                    };
                    if self
                        .scratch
                        .disabled_joint_pairs
                        .binary_search(&pair)
                        .is_ok()
                    {
                        continue;
                    }

                    // Determine target B's pose at `elapsed_frac * substep_h`.
                    let (b_pos, b_rot, b_lin, b_ang) = if sb.body.body_type == BodyType::Static
                        || (sb.body.body_type == BodyType::Dynamic && sb.body.sleeping)
                    {
                        (sb.body.position, sb.body.rotation, Vec3::ZERO, Vec3::ZERO)
                    } else if self.scratch.ccd_slots.contains(&(slot_b as u32)) {
                        // Another CCD body: use its current pose & velocity.
                        (
                            sb.body.position,
                            sb.body.rotation,
                            sb.body.linear_velocity,
                            sb.body.angular_velocity,
                        )
                    } else {
                        // Already-integrated non-CCD body: interpolate from its substep start pose.
                        let (p0, r0) = self.scratch.ccd_start_poses[slot_b];
                        let (pt, rt) = integrate_pose(
                            p0,
                            r0,
                            sb.body.linear_velocity,
                            sb.body.angular_velocity,
                            elapsed_frac * substep_h,
                        );
                        (pt, rt, sb.body.linear_velocity, sb.body.angular_velocity)
                    };

                    let swept_b = SweptShape {
                        shape: &sb.body.shape,
                        bvh: sb.valid_cached_bvh(),
                        start_pos: b_pos,
                        start_rot: b_rot,
                        lin_vel: b_lin,
                        ang_vel: b_ang,
                        bound_radius: self
                            .scratch
                            .bound_radius
                            .get(slot_b)
                            .copied()
                            .unwrap_or(0.0),
                    };

                    let max_toi = earliest.map_or(1.0, |(_, h)| h.toi);
                    if let Some(hit) = compute_ccd_toi(&swept_a, &swept_b, rem_h, max_toi) {
                        let wins = match earliest {
                            None => true,
                            Some((prev_slot, prev_hit)) => {
                                hit.toi < prev_hit.toi
                                    || (hit.toi <= prev_hit.toi && slot_b < prev_slot)
                            }
                        };
                        if wins {
                            earliest = Some((slot_b, hit));
                        }
                    }
                }
            }

            let Some((slot_b, hit)) = earliest else {
                // Clear path for the remainder of the substep.
                if let Some(sa) = self.slots[slot_a].slot.as_mut() {
                    let b = &mut sa.body;
                    let (np, nr) = integrate_pose(
                        b.position,
                        b.rotation,
                        b.linear_velocity,
                        b.angular_velocity,
                        rem_h,
                    );
                    b.position = np;
                    b.rotation = nr;
                    sa.aabb_cache = None;
                    Self::add_travel(&mut self.scratch.travel, slot_a, step_travel);
                }
                elapsed_frac = 1.0;
                break;
            };

            // Advance `a` up to `toi` (with a tiny backoff so `a` rests cleanly on the front face
            // without crossing thin mid-planes).
            let closing_speed = {
                let sa = self.slots[slot_a].slot.as_ref();
                let sb = self.slots[slot_b].slot.as_ref();
                match (sa, sb) {
                    (Some(a), Some(b)) => (a.body.linear_velocity - b.body.linear_velocity)
                        .dot(hit.normal_a_to_b)
                        .max(1e-4),
                    _ => 1.0,
                }
            };
            let backoff_toi = (CCD_SKIN_BACKOFF / (closing_speed * rem_h)).min(hit.toi * 0.5);
            let safe_toi = (hit.toi - backoff_toi).max(0.0);
            let advance_dt = safe_toi * rem_h;

            if let Some(sa) = self.slots[slot_a].slot.as_mut() {
                let b = &mut sa.body;
                let (np, nr) = integrate_pose(
                    b.position,
                    b.rotation,
                    b.linear_velocity,
                    b.angular_velocity,
                    advance_dt,
                );
                b.position = np;
                b.rotation = nr;
                sa.aabb_cache = None;
                let moved = (b.linear_velocity.length() + b.angular_velocity.length() * reach_a)
                    * advance_dt;
                Self::add_travel(&mut self.scratch.travel, slot_a, moved);
            }

            // Wake `b` (and its connected sleeping island) if `b` was a sleeping dynamic body,
            // then resolve physical restitution + Coulomb friction contact impulse at `hit.point`.
            let b_was_sleeping = self.slots[slot_b]
                .slot
                .as_ref()
                .is_some_and(|s| s.body.body_type == BodyType::Dynamic && s.body.sleeping);
            if b_was_sleeping {
                let id_b = RigidBodyId::from_parts(slot_b as u32, self.slots[slot_b].generation);
                let _ = self.wake_island(id_b);
                woke_any = true;
            }

            self.resolve_ccd_pair_impulse(slot_a, slot_b, hit.point, hit.normal_a_to_b);
            last_hit_normal = Some((slot_b, hit.normal_a_to_b));
            // If this is the final allowed substep impact and center-of-mass still pushes into an
            // immovable/heavy obstacle, clamp inward COM normal velocity so remaining time cannot tunnel.
            if impact_idx + 1 == MAX_CCD_SUBSTEP_IMPACTS {
                let b_inv_m = self.slots[slot_b]
                    .slot
                    .as_ref()
                    .map_or(0.0, |s| s.body.solver_inv_mass());
                let b_vel = self.slots[slot_b]
                    .slot
                    .as_ref()
                    .map_or(Vec3::ZERO, |s| s.body.linear_velocity);
                if b_inv_m == 0.0
                    && let Some(sa_mut) = self.slots[slot_a].slot.as_mut()
                {
                    let inward = (sa_mut.body.linear_velocity - b_vel).dot(hit.normal_a_to_b);
                    if inward > 0.0 {
                        sa_mut.body.linear_velocity -= hit.normal_a_to_b * inward;
                    }
                }
            }
            // Mark `slot_a` as having travelled past `CONTACT_REFRESH_TRAVEL` so the next substep
            // refreshes its discrete manifold at the resting/deflected impact pose.
            Self::add_travel(&mut self.scratch.travel, slot_a, 1.0);

            elapsed_frac += hit.toi.max(1e-3) * rem_frac;
            if elapsed_frac >= 1.0 - 1e-5 {
                last_hit_normal = None;
                break;
            }
        }

        // Advance any remaining safe fraction after clamping inward normal velocity.
        if let Some((_slot_b, _n)) = last_hit_normal {
            let rem_h = substep_h * (1.0 - elapsed_frac).max(0.0);
            if rem_h > 1e-7
                && let Some(sa) = self.slots[slot_a].slot.as_mut()
            {
                let b = &mut sa.body;
                let (np, nr) = integrate_pose(
                    b.position,
                    b.rotation,
                    b.linear_velocity,
                    b.angular_velocity,
                    rem_h,
                );
                b.position = np;
                b.rotation = nr;
                sa.aabb_cache = None;
            }
        }
        woke_any
    }

    fn collect_ccd_candidates(&mut self, exclude_id: RigidBodyId, query_aabb: &Aabb) {
        self.scratch.ccd_candidates.clear();
        let qmin = Vec3A::from(query_aabb.min);
        let qmax = Vec3A::from(query_aabb.max);

        // 1. O(log N_stat) static BVH + wide-statics query.
        let slots = &self.slots;
        let ccd_candidates = &mut self.scratch.ccd_candidates;
        self.scratch
            .bvh_broadphase
            .query_statics_3a(qmin, qmax, |stat_id| {
                if stat_id != exclude_id
                    && slots
                        .get(stat_id.index())
                        .is_some_and(|e| e.generation == stat_id.generation() && e.slot.is_some())
                {
                    ccd_candidates.push(stat_id.raw());
                }
            });

        // 2. Non-static bodies (accounting for full substep start..end swept bounds).
        for &slot_idx in &self.scratch.non_static_slots {
            let i = slot_idx as usize;
            let entry = &self.slots[i];
            let id = RigidBodyId::from_parts(slot_idx, entry.generation);
            if id == exclude_id {
                continue;
            }
            let Some(slot) = &entry.slot else {
                continue;
            };
            let b_aabb = if slot.body.sleeping {
                slot.world_aabb_readonly()
            } else {
                let (p0, r0) = self
                    .scratch
                    .ccd_start_poses
                    .get(i)
                    .copied()
                    .unwrap_or((slot.body.position, slot.body.rotation));
                let a0 = slot
                    .body
                    .shape
                    .world_aabb_with_bvh(p0, r0, slot.valid_cached_bvh());
                let a1 = slot.world_aabb_readonly();
                Aabb {
                    min: a0.min.min(a1.min),
                    max: a0.max.max(a1.max),
                }
            };
            if (Vec3A::from(b_aabb.min).cmple(qmax) & Vec3A::from(b_aabb.max).cmpge(qmin)).all() {
                self.scratch.ccd_candidates.push(slot_idx);
            }
        }
        self.scratch.ccd_candidates.sort_unstable();
        self.scratch.ccd_candidates.dedup();
    }

    /// Applies exact rigid-body normal restitution + Coulomb tangent friction impulse between
    /// dynamic CCD body `slot_a` and collider `slot_b` at `contact_point` along `normal_a_to_b`.
    fn resolve_ccd_pair_impulse(
        &mut self,
        slot_a: usize,
        slot_b: usize,
        contact_point: Vec3,
        normal: Vec3,
    ) {
        if slot_a == slot_b {
            return;
        }
        let (Some(sa), Some(sb)) = (
            self.slots.get(slot_a).and_then(|e| e.slot.as_ref()),
            self.slots.get(slot_b).and_then(|e| e.slot.as_ref()),
        ) else {
            return;
        };

        let inv_ma = sa.body.solver_inv_mass();
        let inv_mb = sb.body.solver_inv_mass();
        if inv_ma + inv_mb <= 0.0 {
            return;
        }
        let inv_ia = sa.body.solver_world_inv_inertia();
        let inv_ib = sb.body.solver_world_inv_inertia();

        let ra = contact_point - sa.body.position;
        let rb = contact_point - sb.body.position;
        let va = sa.body.linear_velocity + sa.body.angular_velocity.cross(ra);
        let vb = sb.body.linear_velocity + sb.body.angular_velocity.cross(rb);
        // `normal` points `A -> B`; approaching means `(vb - va) · normal < 0`.
        let rel_vel = vb - va;
        let vn = rel_vel.dot(normal);
        if vn >= 0.0 {
            return;
        }

        let ra_x_n = ra.cross(normal);
        let rb_x_n = rb.cross(normal);
        let k_normal = inv_ma + inv_mb + ra_x_n.dot(inv_ia * ra_x_n) + rb_x_n.dot(inv_ib * rb_x_n);
        if k_normal <= 1e-12 {
            return;
        }

        let restitution = if -vn > CCD_RESTITUTION_THRESHOLD {
            0.5 * (sa.body.restitution + sb.body.restitution)
        } else {
            0.0
        };
        let friction = (sa.body.friction * sb.body.friction).sqrt();

        let jn = (-(1.0 + restitution) * vn / k_normal).max(0.0);
        let impulse_n = normal * jn;

        // Tangent Coulomb friction impulse.
        let vt_vec = rel_vel - normal * vn;
        let vt_len = vt_vec.length();
        let impulse_t = if vt_len > 1e-6 && friction > 0.0 {
            let tangent = vt_vec / vt_len;
            let ra_x_t = ra.cross(tangent);
            let rb_x_t = rb.cross(tangent);
            let k_tan = inv_ma + inv_mb + ra_x_t.dot(inv_ia * ra_x_t) + rb_x_t.dot(inv_ib * rb_x_t);
            if k_tan > 1e-12 {
                let max_jt = friction * jn;
                let jt = (-vt_len / k_tan).clamp(-max_jt, max_jt);
                tangent * jt
            } else {
                Vec3::ZERO
            }
        } else {
            Vec3::ZERO
        };

        let total_impulse = impulse_n + impulse_t;

        if inv_ma > 0.0
            && let Some(sa_mut) = self.slots[slot_a].slot.as_mut()
        {
            sa_mut.body.linear_velocity -= total_impulse * inv_ma;
            sa_mut.body.angular_velocity -= inv_ia * ra.cross(total_impulse);
        }
        if inv_mb > 0.0
            && let Some(sb_mut) = self.slots[slot_b].slot.as_mut()
        {
            sb_mut.body.linear_velocity += total_impulse * inv_mb;
            sb_mut.body.angular_velocity += inv_ib * rb.cross(total_impulse);
            Self::add_travel(&mut self.scratch.travel, slot_b, 1.0);
        }
    }

    /// Number of dynamic bodies currently in the sleeping state.
    pub fn sleeping_body_count(&self) -> usize {
        self.slots
            .iter()
            .filter_map(|e| e.slot.as_ref())
            .filter(|s| s.body.body_type == BodyType::Dynamic && s.body.sleeping)
            .count()
    }

    /// Number of dynamic bodies currently awake.
    pub fn awake_dynamic_body_count(&self) -> usize {
        self.slots
            .iter()
            .filter_map(|e| e.slot.as_ref())
            .filter(|s| s.body.body_type == BodyType::Dynamic && !s.body.sleeping)
            .count()
    }

    /// Number of distinct connected dynamic sleeping islands currently at rest in the world.
    pub fn sleeping_island_count(&self) -> usize {
        let n = self.slots.len();
        if n == 0 {
            return 0;
        }
        let mut is_sleeping_dyn = vec![false; n];
        let mut any = false;
        for (i, entry) in self.slots.iter().enumerate() {
            if let Some(slot) = &entry.slot
                && slot.body.body_type == BodyType::Dynamic
                && slot.body.sleeping
            {
                is_sleeping_dyn[i] = true;
                any = true;
            }
        }
        if !any {
            return 0;
        }

        let mut parent: Vec<usize> = (0..n).collect();
        let link = |parent: &mut [usize], a: RigidBodyId, b: RigidBodyId| {
            let ia = a.index();
            let ib = b.index();
            if ia < n
                && ib < n
                && self.slots[ia].generation == a.generation()
                && self.slots[ib].generation == b.generation()
                && is_sleeping_dyn[ia]
                && is_sleeping_dyn[ib]
            {
                let ra = uf_find_local(parent, ia);
                let rb = uf_find_local(parent, ib);
                if ra != rb {
                    parent[ra.max(rb)] = ra.min(rb);
                }
            }
        };

        for &(a, b) in self.warm_cache.keys() {
            link(&mut parent, a, b);
        }
        for m in &self.manifolds {
            link(&mut parent, m.body_a, m.body_b);
        }
        for j in self.joints.iter().filter_map(|e| e.joint.as_ref()) {
            let (ja, jb) = j.bodies();
            link(&mut parent, ja, jb);
        }

        (0..n)
            .filter(|&i| is_sleeping_dyn[i] && uf_find_local(&mut parent, i) == i)
            .count()
    }

    /// Wakes `id` together with every dynamic body in its connected contact/joint sleeping island
    /// (without bridging across static geometry), returning the number of sleeping bodies woken.
    pub fn wake_island(&mut self, id: RigidBodyId) -> usize {
        let n = self.slots.len();
        if id.index() >= n
            || self
                .slots
                .get(id.index())
                .is_none_or(|e| e.generation != id.generation() || e.slot.is_none())
        {
            return 0;
        }

        let mut is_dyn = vec![false; n];
        for (i, entry) in self.slots.iter().enumerate() {
            if let Some(slot) = &entry.slot
                && slot.body.body_type == BodyType::Dynamic
            {
                is_dyn[i] = true;
            }
        }
        if !is_dyn[id.index()] {
            return 0;
        }

        let mut parent: Vec<usize> = (0..n).collect();
        let mut try_union = |a: RigidBodyId, b: RigidBodyId| {
            let ia = a.index();
            let ib = b.index();
            if ia < n
                && ib < n
                && self.slots[ia].generation == a.generation()
                && self.slots[ib].generation == b.generation()
                && is_dyn[ia]
                && is_dyn[ib]
            {
                let ra = uf_find_local(&mut parent, ia);
                let rb = uf_find_local(&mut parent, ib);
                if ra != rb {
                    parent[ra.max(rb)] = ra.min(rb);
                }
            }
        };

        for &(a, b) in self.warm_cache.keys() {
            try_union(a, b);
        }
        for m in &self.manifolds {
            try_union(m.body_a, m.body_b);
        }
        for j in self.joints.iter().filter_map(|e| e.joint.as_ref()) {
            let (ja, jb) = j.bodies();
            try_union(ja, jb);
        }

        let target_root = uf_find_local(&mut parent, id.index());
        let mut woken = 0_usize;
        for (i, &dyn_slot) in is_dyn.iter().enumerate() {
            if dyn_slot
                && uf_find_local(&mut parent, i) == target_root
                && let Some(slot) = &mut self.slots[i].slot
                && slot.body.sleeping
            {
                slot.body.wake_up();
                woken += 1;
            }
        }
        if woken > 0 {
            self.settled = false;
            *self.scratch.sync_clean.get_mut() = false;
            self.query_bvh.invalidate();
        }
        woken
    }
}
