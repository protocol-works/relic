//! Spatial queries on [`PhysicsWorld`]: [`PhysicsWorld::raycast`], [`PhysicsWorld::sweep_sphere`],
//! [`PhysicsWorld::sweep_capsule`], [`PhysicsWorld::move_character`], and
//! [`PhysicsWorld::sample_vehicle_wheel`].

use glam::{Quat, Vec3};
use relic_core::{Aabb, Ray};

use super::PhysicsWorld;
use super::body_bvh::QUERY_BVH_MIN_BODIES;
use crate::body::{PhysicsShape, RigidBodyId, normalize_quat_safe};
use crate::collide::{
    ContactManifold, ShapeQueryRef, TriContactScratch, collide_shapes_into_with_scratch,
};
use crate::query::{
    CharacterMoveResult, PhysicsRayHit, SweepHit, WheelSuspensionSample, raycast_shape,
    sweep_capsule_shape, sweep_sphere_shape,
};

impl PhysicsWorld {
    /// Casts `ray` up to `max_distance` against all rigid bodies (optionally skipping `exclude`),
    /// returning the closest [`PhysicsRayHit`].
    pub fn raycast(
        &self,
        ray: &Ray,
        max_distance: f32,
        exclude: Option<RigidBodyId>,
    ) -> Option<PhysicsRayHit> {
        self.raycast_filter(ray, max_distance, |id| exclude != Some(id))
    }

    /// Casts `ray` up to `max_distance` against all rigid bodies accepted by `accept`, returning
    /// the closest [`PhysicsRayHit`].
    pub fn raycast_filter<F>(
        &self,
        ray: &Ray,
        max_distance: f32,
        mut accept: F,
    ) -> Option<PhysicsRayHit>
    where
        F: FnMut(RigidBodyId) -> bool,
    {
        if !max_distance.is_finite() || max_distance < 0.0 || ray.dir.length_squared() < 1e-12 {
            return None;
        }
        let unit_ray = Ray::new(ray.origin, ray.dir);
        let mut best_limit = max_distance;
        let mut best: Option<PhysicsRayHit> = None;

        if self.live_bodies >= QUERY_BVH_MIN_BODIES {
            return self.raycast_bvh_filter(&unit_ray, max_distance, accept);
        }

        for (i, entry) in self.slots.iter().enumerate() {
            let Some(slot) = &entry.slot else {
                continue;
            };
            let id = RigidBodyId::from_parts(i as u32, entry.generation);
            if !accept(id) {
                continue;
            }
            if let Some((dist, point, normal)) = raycast_shape(
                &unit_ray,
                best_limit,
                &slot.body.shape,
                slot.body.position,
                slot.body.rotation,
                slot.valid_cached_bvh(),
                slot.cached_unpadded_aabb(),
            ) {
                let wins = match best {
                    None => true,
                    Some(prev) => dist < prev.distance || (dist <= prev.distance && id < prev.body),
                };
                if wins {
                    best_limit = dist;
                    best = Some(PhysicsRayHit {
                        body: id,
                        distance: dist,
                        point,
                        normal,
                    });
                }
            }
        }

        best
    }

    /// Continuously sweeps a sphere of `radius` from `origin` along `dir` up to `max_distance`
    /// (optionally skipping `exclude`), returning the earliest time-of-impact [`SweepHit`].
    pub fn sweep_sphere(
        &self,
        origin: Vec3,
        radius: f32,
        dir: Vec3,
        max_distance: f32,
        exclude: Option<RigidBodyId>,
    ) -> Option<SweepHit> {
        self.sweep_sphere_filter(origin, radius, dir, max_distance, |id| exclude != Some(id))
    }

    /// Continuously sweeps a sphere of `radius` from `origin` along `dir` up to `max_distance`
    /// against all rigid bodies accepted by `accept`, returning the earliest time-of-impact
    /// [`SweepHit`].
    pub fn sweep_sphere_filter<F>(
        &self,
        origin: Vec3,
        radius: f32,
        dir: Vec3,
        max_distance: f32,
        mut accept: F,
    ) -> Option<SweepHit>
    where
        F: FnMut(RigidBodyId) -> bool,
    {
        if !max_distance.is_finite() || max_distance < 0.0 {
            return None;
        }
        let dir_len = dir.length();
        if dir_len <= 1e-12 {
            return None;
        }
        let unit_dir = dir / dir_len;
        let r = radius.abs();

        let mut best_limit = max_distance;
        let mut best: Option<SweepHit> = None;

        if self.live_bodies >= QUERY_BVH_MIN_BODIES {
            return self.sweep_sphere_bvh_filter(origin, r, unit_dir, max_distance, accept);
        }

        for (i, entry) in self.slots.iter().enumerate() {
            let Some(slot) = &entry.slot else {
                continue;
            };
            let id = RigidBodyId::from_parts(i as u32, entry.generation);
            if !accept(id) {
                continue;
            }
            if let Some((dist, point, normal)) = sweep_sphere_shape(
                origin,
                r,
                unit_dir,
                best_limit,
                &slot.body.shape,
                slot.body.position,
                slot.body.rotation,
                slot.valid_cached_bvh(),
                slot.cached_unpadded_aabb(),
            ) {
                let wins = match best {
                    None => true,
                    Some(prev) => dist < prev.distance || (dist <= prev.distance && id < prev.body),
                };
                if wins {
                    best_limit = dist;
                    let toi = if max_distance > 1e-8 {
                        (dist / max_distance).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    best = Some(SweepHit {
                        body: id,
                        distance: dist,
                        toi,
                        point,
                        normal,
                        center_at_hit: origin + unit_dir * dist,
                    });
                }
            }
        }

        best
    }

    /// Continuously sweeps an oriented capsule (local `+Y` axis rotated by `rotation`, `radius`,
    /// `half_height`) from `origin` along `dir` up to `max_distance` (optionally skipping
    /// `exclude`), returning the exact earliest time-of-impact [`SweepHit`].
    pub fn sweep_capsule(
        &self,
        origin: Vec3,
        rotation: Quat,
        radius: f32,
        half_height: f32,
        dir: Vec3,
        max_distance: f32,
        exclude: Option<RigidBodyId>,
    ) -> Option<SweepHit> {
        if !max_distance.is_finite() || max_distance < 0.0 {
            return None;
        }
        let dir_len = dir.length();
        if dir_len <= 1e-12 {
            return None;
        }
        let unit_dir = dir / dir_len;
        let r = radius.abs();
        let hh = half_height.abs();
        if hh <= 1e-6 {
            return self.sweep_sphere(origin, r, unit_dir, max_distance, exclude);
        }
        let q_cap = normalize_quat_safe(rotation);

        if self.live_bodies >= QUERY_BVH_MIN_BODIES {
            return self.sweep_capsule_bvh(origin, q_cap, r, hh, unit_dir, max_distance, exclude);
        }

        let mut best_limit = max_distance;
        let mut best: Option<SweepHit> = None;

        for (i, entry) in self.slots.iter().enumerate() {
            let Some(slot) = &entry.slot else {
                continue;
            };
            let id = RigidBodyId::from_parts(i as u32, entry.generation);
            if exclude == Some(id) {
                continue;
            }
            if let Some((dist, point, normal)) = sweep_capsule_shape(
                origin,
                q_cap,
                r,
                hh,
                unit_dir,
                best_limit,
                &slot.body.shape,
                slot.body.position,
                slot.body.rotation,
                slot.valid_cached_bvh(),
                slot.cached_unpadded_aabb(),
            ) {
                let wins = match best {
                    None => true,
                    Some(prev) => dist < prev.distance || (dist <= prev.distance && id < prev.body),
                };
                if wins {
                    best_limit = dist;
                    let toi = if max_distance > 1e-8 {
                        (dist / max_distance).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    best = Some(SweepHit {
                        body: id,
                        distance: dist,
                        toi,
                        point,
                        normal,
                        center_at_hit: origin + unit_dir * dist,
                    });
                }
            }
        }

        best
    }

    /// Executes a kinematic collide-and-slide character movement step for an upright `+Y` capsule of
    /// `(radius, half_height)` starting at `position` with `desired_displacement`.
    ///
    /// Surfaces whose outward normal satisfies `normal.y >= max_slope_cos` mark the character
    /// `grounded` and update `ground_normal`.
    pub fn move_character(
        &self,
        position: Vec3,
        radius: f32,
        half_height: f32,
        desired_displacement: Vec3,
        max_slope_cos: f32,
    ) -> CharacterMoveResult {
        const SKIN_WIDTH: f32 = 0.002;
        const MAX_SLIDE_BOUNCES: usize = 3;

        let r = radius.abs().max(1e-4);
        let hh = half_height.abs();
        let mut pos = position;
        let mut grounded = false;
        let mut ground_normal = Vec3::Y;

        // 1. Initial overlap depenetration at starting pose.
        self.depenetrate_character_capsule(
            &mut pos,
            r,
            hh,
            SKIN_WIDTH,
            max_slope_cos,
            None,
            &mut grounded,
            &mut ground_normal,
        );

        // 2. Iterative collide-and-slide along `desired_displacement` using exact `sweep_capsule`.
        let mut remaining = desired_displacement;
        let mut prev_slide_normal: Option<Vec3> = None;

        for _ in 0..MAX_SLIDE_BOUNCES {
            let dist = remaining.length();
            if dist <= 1e-6 {
                break;
            }
            let unit_dir = remaining / dist;
            let search_dist = dist + SKIN_WIDTH;

            let hit = self
                .sweep_capsule(pos, Quat::IDENTITY, r, hh, unit_dir, search_dist, None)
                .filter(|h| h.distance > 1e-6 || h.normal.dot(unit_dir) < -1e-4);

            let Some(hit) = hit else {
                pos += remaining;
                break;
            };

            let safe_advance = (hit.distance - SKIN_WIDTH).max(0.0).min(dist);
            pos += unit_dir * safe_advance;

            let mut slide_n = hit.normal.normalize_or(-unit_dir);
            if slide_n.y >= max_slope_cos {
                grounded = true;
                ground_normal = slide_n;
            } else if grounded && slide_n.y < max_slope_cos && slide_n.y > -0.2 {
                // Keep steep walls purely horizontal when grounded so the player doesn't climb unwalkable walls.
                let horiz = Vec3::new(slide_n.x, 0.0, slide_n.z);
                if horiz.length_squared() > 1e-6 {
                    slide_n = horiz.normalize();
                }
            }

            let leftover = unit_dir * (dist - safe_advance);
            let inward = leftover.dot(slide_n).min(0.0);
            let mut next_rem = leftover - slide_n * inward;

            if let Some(n_prev) = prev_slide_normal
                && next_rem.dot(n_prev) < -1e-4
            {
                let crease = n_prev.cross(slide_n).normalize_or_zero();
                next_rem = crease * leftover.dot(crease);
            }
            prev_slide_normal = Some(slide_n);
            remaining = next_rem;
        }

        // 3. Final exact capsule depenetration & downward ground contact probe.
        self.depenetrate_character_capsule(
            &mut pos,
            r,
            hh,
            SKIN_WIDTH * 0.5,
            max_slope_cos,
            None,
            &mut grounded,
            &mut ground_normal,
        );

        if !grounded {
            let probe_dist = 0.03 + SKIN_WIDTH * 2.0;
            if let Some(floor_hit) =
                self.sweep_sphere(pos - Vec3::Y * hh, r * 0.98, Vec3::NEG_Y, probe_dist, None)
                && floor_hit.normal.y >= max_slope_cos
            {
                grounded = true;
                ground_normal = floor_hit.normal;
            }
        }

        CharacterMoveResult {
            position: pos,
            eye_position: pos,
            grounded,
            ground_normal,
            stepped: false,
        }
    }

    pub(crate) fn depenetrate_character_capsule(
        &self,
        pos: &mut Vec3,
        r: f32,
        hh: f32,
        skin: f32,
        max_slope_cos: f32,
        exclude: Option<RigidBodyId>,
        grounded: &mut bool,
        ground_normal: &mut Vec3,
    ) -> bool {
        let cap_shape = PhysicsShape::Capsule {
            radius: r + skin,
            half_height: hh,
        };
        let sentinel_id = RigidBodyId::SENTINEL;
        let mut manifolds = Vec::new();
        let mut tri_scratch = TriContactScratch::default();
        let mut candidates = Vec::new();
        let use_bvh = self.live_bodies >= QUERY_BVH_MIN_BODIES;
        let bvh = use_bvh.then(|| self.query_bvh.get_or_build(&self.slots));
        let mut any_depenetrated = false;

        for _ in 0..4 {
            let query_aabb = Aabb {
                min: *pos - Vec3::new(r + skin, hh + r + skin, r + skin),
                max: *pos + Vec3::new(r + skin, hh + r + skin, r + skin),
            };
            manifolds.clear();
            if let Some(bvh) = bvh {
                candidates.clear();
                bvh.query_aabb(&query_aabb, |entry| candidates.push(entry));
                candidates.sort_unstable_by_key(|e| e.slot_index);
                for bvh_entry in &candidates {
                    let id = RigidBodyId::from_parts(bvh_entry.slot_index, bvh_entry.generation);
                    if exclude == Some(id) {
                        continue;
                    }
                    let Some(slot) = self
                        .slots
                        .get(bvh_entry.slot_index as usize)
                        .and_then(|e| e.slot.as_ref())
                    else {
                        continue;
                    };
                    collide_shapes_into_with_scratch(
                        ShapeQueryRef {
                            id: sentinel_id,
                            shape: &cap_shape,
                            pos: *pos,
                            rot: Quat::IDENTITY,
                            bvh: None,
                            world_aabb: Some(query_aabb),
                        },
                        ShapeQueryRef {
                            id,
                            shape: &slot.body.shape,
                            pos: slot.body.position,
                            rot: slot.body.rotation,
                            bvh: slot.valid_cached_bvh(),
                            world_aabb: Some(bvh_entry.aabb),
                        },
                        &mut manifolds,
                        &mut tri_scratch,
                    );
                }
            } else {
                for (i, entry) in self.slots.iter().enumerate() {
                    let id = RigidBodyId::from_parts(i as u32, entry.generation);
                    if exclude == Some(id) {
                        continue;
                    }
                    let Some(slot) = &entry.slot else {
                        continue;
                    };
                    let b_aabb = slot.world_aabb_readonly();
                    if query_aabb.min.x > b_aabb.max.x
                        || query_aabb.max.x < b_aabb.min.x
                        || query_aabb.min.y > b_aabb.max.y
                        || query_aabb.max.y < b_aabb.min.y
                        || query_aabb.min.z > b_aabb.max.z
                        || query_aabb.max.z < b_aabb.min.z
                    {
                        continue;
                    }
                    collide_shapes_into_with_scratch(
                        ShapeQueryRef {
                            id: sentinel_id,
                            shape: &cap_shape,
                            pos: *pos,
                            rot: Quat::IDENTITY,
                            bvh: None,
                            world_aabb: Some(query_aabb),
                        },
                        ShapeQueryRef {
                            id,
                            shape: &slot.body.shape,
                            pos: slot.body.position,
                            rot: slot.body.rotation,
                            bvh: slot.valid_cached_bvh(),
                            world_aabb: Some(b_aabb),
                        },
                        &mut manifolds,
                        &mut tri_scratch,
                    );
                }
            }

            if manifolds.is_empty() {
                break;
            }
            let mut moved = false;
            for m in &manifolds {
                let max_pen = m
                    .points
                    .iter()
                    .map(|p| p.penetration)
                    .fold(0.0_f32, f32::max);
                if max_pen > 1e-5 {
                    let push_out_n = -m.normal;
                    *pos += push_out_n * max_pen;
                    if push_out_n.y >= max_slope_cos {
                        *grounded = true;
                        *ground_normal = push_out_n;
                    }
                    moved = true;
                    any_depenetrated = true;
                }
            }
            if !moved {
                break;
            }
        }
        any_depenetrated
    }

    /// Collects narrowphase contact manifolds between an upright character capsule at `pos` and
    /// overlapping bodies in `O(log N)` using the world's query BVH and cached `TriMeshBvh`s.
    pub(crate) fn collect_character_capsule_overlaps(
        &self,
        pos: Vec3,
        cap_radius: f32,
        cap_half_height: f32,
        exclude: Option<RigidBodyId>,
        manifolds: &mut Vec<ContactManifold>,
        tri_scratch: &mut TriContactScratch,
    ) {
        let cap_shape = PhysicsShape::Capsule {
            radius: cap_radius,
            half_height: cap_half_height,
        };
        let query_aabb = Aabb {
            min: pos - Vec3::new(cap_radius, cap_half_height + cap_radius, cap_radius),
            max: pos + Vec3::new(cap_radius, cap_half_height + cap_radius, cap_radius),
        };
        let sentinel_id = RigidBodyId::SENTINEL;
        manifolds.clear();

        if self.live_bodies >= QUERY_BVH_MIN_BODIES {
            let bvh = self.query_bvh.get_or_build(&self.slots);
            let mut candidates = Vec::new();
            bvh.query_aabb(&query_aabb, |entry| candidates.push(entry));
            candidates.sort_unstable_by_key(|e| e.slot_index);
            for bvh_entry in &candidates {
                let id = RigidBodyId::from_parts(bvh_entry.slot_index, bvh_entry.generation);
                if exclude == Some(id) {
                    continue;
                }
                let Some(slot) = self
                    .slots
                    .get(bvh_entry.slot_index as usize)
                    .and_then(|e| e.slot.as_ref())
                else {
                    continue;
                };
                collide_shapes_into_with_scratch(
                    ShapeQueryRef {
                        id: sentinel_id,
                        shape: &cap_shape,
                        pos,
                        rot: Quat::IDENTITY,
                        bvh: None,
                        world_aabb: Some(query_aabb),
                    },
                    ShapeQueryRef {
                        id,
                        shape: &slot.body.shape,
                        pos: slot.body.position,
                        rot: slot.body.rotation,
                        bvh: slot.valid_cached_bvh(),
                        world_aabb: Some(bvh_entry.aabb),
                    },
                    manifolds,
                    tri_scratch,
                );
            }
        } else {
            for (i, entry) in self.slots.iter().enumerate() {
                let id = RigidBodyId::from_parts(i as u32, entry.generation);
                if exclude == Some(id) {
                    continue;
                }
                let Some(slot) = &entry.slot else {
                    continue;
                };
                let b_aabb = slot.world_aabb_readonly();
                if query_aabb.min.x > b_aabb.max.x
                    || query_aabb.max.x < b_aabb.min.x
                    || query_aabb.min.y > b_aabb.max.y
                    || query_aabb.max.y < b_aabb.min.y
                    || query_aabb.min.z > b_aabb.max.z
                    || query_aabb.max.z < b_aabb.min.z
                {
                    continue;
                }
                collide_shapes_into_with_scratch(
                    ShapeQueryRef {
                        id: sentinel_id,
                        shape: &cap_shape,
                        pos,
                        rot: Quat::IDENTITY,
                        bvh: None,
                        world_aabb: Some(query_aabb),
                    },
                    ShapeQueryRef {
                        id,
                        shape: &slot.body.shape,
                        pos: slot.body.position,
                        rot: slot.body.rotation,
                        bvh: slot.valid_cached_bvh(),
                        world_aabb: Some(b_aabb),
                    },
                    manifolds,
                    tri_scratch,
                );
            }
        }
    }

    /// Samples a single raycast vehicle suspension wheel mounted on `chassis_id` at `attach_world`
    /// casting along `down_world` for up to `rest_length + wheel_radius`.
    pub fn sample_vehicle_wheel(
        &self,
        chassis_id: RigidBodyId,
        attach_world: Vec3,
        down_world: Vec3,
        rest_length: f32,
        wheel_radius: f32,
        stiffness: f32,
        damping: f32,
        chassis_vel_at_wheel: Vec3,
    ) -> WheelSuspensionSample {
        let rest = rest_length.max(0.0);
        let radius = wheel_radius.max(0.0);
        let down = down_world.normalize_or(Vec3::NEG_Y);
        let max_ray = rest + radius;
        let ray = Ray::new(attach_world, down);

        let Some(hit) = self.raycast(&ray, max_ray, Some(chassis_id)) else {
            return WheelSuspensionSample {
                grounded: false,
                contact_body: None,
                contact_point: attach_world + down * max_ray,
                contact_normal: -down,
                suspension_length: rest,
                compression: 0.0,
                force_magnitude: 0.0,
                force: Vec3::ZERO,
            };
        };

        let suspension_length = (hit.distance - radius).clamp(0.0, rest);
        let compression = (rest - suspension_length).max(0.0);
        let ground_vel = self
            .body(hit.body)
            .map_or(Vec3::ZERO, |b| b.velocity_at_point(hit.point));
        let rel_vel_n = (chassis_vel_at_wheel - ground_vel).dot(hit.normal);
        let force_magnitude =
            (stiffness.max(0.0) * compression - damping.max(0.0) * rel_vel_n).max(0.0);

        WheelSuspensionSample {
            grounded: true,
            contact_body: Some(hit.body),
            contact_point: hit.point,
            contact_normal: hit.normal,
            suspension_length,
            compression,
            force_magnitude,
            force: hit.normal * force_magnitude,
        }
    }
}
