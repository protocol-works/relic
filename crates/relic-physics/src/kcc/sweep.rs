//! Internal sweep-and-slide, stair step-up, platform carry, and safe depenetration helpers for
//! [`KinematicCharacterController`].

use glam::{Quat, Vec3};
use relic_core::Ray;

use super::{
    KinematicCharacterController, MAX_SLIDE_BOUNCES, TREAD_HEIGHT_TOL, TREAD_PROBE_DIST,
    TREAD_PROBE_FORWARD, TREAD_PROBE_UP,
};
use crate::body::RigidBodyId;
use crate::collide::TriContactScratch;
use crate::query::SweepHit;
use crate::world::PhysicsWorld;

impl KinematicCharacterController {
    pub(super) fn apply_airborne_fall(
        &mut self,
        world: &PhysicsWorld,
        vy_disp: f32,
        r: f32,
        hh: f32,
        skin: f32,
        max_slope_cos: f32,
    ) {
        let fall_dist = (-vy_disp).max(0.0);
        let hit = world
            .sweep_capsule(
                self.position,
                Quat::IDENTITY,
                r,
                hh,
                Vec3::NEG_Y,
                fall_dist + skin,
                self.exclude_body,
            )
            .filter(|h| h.distance > 1e-6 || h.normal.y > 1e-4);

        let Some(hit) = hit else {
            self.position.y -= fall_dist;
            self.grounded = false;
            self.ground_normal = Vec3::Y;
            self.ground_body = None;
            return;
        };

        let safe_drop = (hit.distance - skin).max(0.0).min(fall_dist);
        self.position.y -= safe_drop;

        if let Some(support_n) =
            walkable_tread_or_slope(world, hit, None, max_slope_cos, self.exclude_body)
        {
            self.grounded = true;
            self.ground_normal = support_n;
            self.ground_body = Some(hit.body);
        } else {
            // Unwalkable steep slope: slide downhill along the steep surface!
            self.grounded = false;
            self.ground_normal = Vec3::Y;
            self.ground_body = None;
            self.hit_wall = true;
            let rem_fall = Vec3::new(0.0, -(fall_dist - safe_drop), 0.0);
            if rem_fall.y < -1e-6 {
                let n = hit.normal.normalize_or(Vec3::Y);
                let slide_vec = rem_fall - n * rem_fall.dot(n).min(0.0);
                let mut sg = false;
                let mut sgn = Vec3::Y;
                let mut sgb = None;
                let mut sw = false;
                let mut sc = false;
                self.position = self.sweep_and_slide_capsule(
                    world,
                    self.position,
                    slide_vec,
                    r,
                    hh,
                    skin,
                    max_slope_cos,
                    false,
                    &mut sg,
                    &mut sgn,
                    &mut sgb,
                    &mut sw,
                    &mut sc,
                );
                if sg {
                    self.grounded = true;
                    self.ground_normal = sgn;
                    self.ground_body = sgb;
                }
            }
        }
    }

    pub(super) fn sweep_platform_carry(
        &self,
        world: &PhysicsWorld,
        from: Vec3,
        r: f32,
        hh: f32,
        skin: f32,
        delta: Vec3,
        platform_id: RigidBodyId,
    ) -> Vec3 {
        let dist = delta.length();
        if dist <= 1e-6 {
            return from;
        }
        let unit_dir = delta / dist;
        if let Some(hit) = world
            .sweep_capsule(
                from,
                Quat::IDENTITY,
                r,
                hh,
                unit_dir,
                dist + skin,
                Some(platform_id),
            )
            .filter(|h| {
                Some(h.body) != self.exclude_body
                    && (h.distance > 1e-6 || h.normal.dot(unit_dir) < -1e-4)
            })
        {
            let safe = (hit.distance - skin).max(0.0).min(dist);
            let moved = from + unit_dir * safe;
            let rem = unit_dir * (dist - safe);
            let n = hit.normal.normalize_or(-unit_dir);
            let slide = rem - n * rem.dot(n).min(0.0);
            let slide_len = slide.length();
            if slide_len <= 1e-6 {
                return moved;
            }
            let s_dir = slide / slide_len;
            if let Some(hit2) = world
                .sweep_capsule(
                    moved,
                    Quat::IDENTITY,
                    r,
                    hh,
                    s_dir,
                    slide_len + skin,
                    Some(platform_id),
                )
                .filter(|h| Some(h.body) != self.exclude_body)
            {
                moved + s_dir * (hit2.distance - skin).max(0.0).min(slide_len)
            } else {
                moved + slide
            }
        } else {
            from + delta
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal sweep-and-slide loop updates unpacked contact flags in place"
    )]
    pub(super) fn sweep_and_slide_capsule(
        &self,
        world: &PhysicsWorld,
        start: Vec3,
        displacement: Vec3,
        r: f32,
        hh: f32,
        skin: f32,
        max_slope_cos: f32,
        constrain_walls_horiz: bool,
        grounded: &mut bool,
        ground_normal: &mut Vec3,
        ground_body: &mut Option<RigidBodyId>,
        hit_wall: &mut bool,
        hit_ceiling: &mut bool,
    ) -> Vec3 {
        let mut pos = start;
        let mut remaining = displacement;
        let mut planes: [Vec3; MAX_SLIDE_BOUNCES] = [Vec3::ZERO; MAX_SLIDE_BOUNCES];
        let mut plane_count = 0_usize;

        for _ in 0..MAX_SLIDE_BOUNCES {
            let dist = remaining.length();
            if dist <= 1e-6 {
                break;
            }
            let unit_dir = remaining / dist;

            let hit = world
                .sweep_capsule(
                    pos,
                    Quat::IDENTITY,
                    r,
                    hh,
                    unit_dir,
                    dist + skin,
                    self.exclude_body,
                )
                .filter(|h| h.distance > 1e-6 || h.normal.dot(unit_dir) < -1e-4);

            let Some(hit) = hit else {
                pos += remaining;
                break;
            };

            let safe_advance = (hit.distance - skin).max(0.0).min(dist);
            pos += unit_dir * safe_advance;

            let raw_n = hit.normal.normalize_or(-unit_dir);
            let mut slide_n = raw_n;

            if raw_n.y >= max_slope_cos {
                *grounded = true;
                *ground_normal = raw_n;
                *ground_body = Some(hit.body);
            } else if raw_n.y <= -0.5 {
                *hit_ceiling = true;
            } else {
                *hit_wall = true;
                if constrain_walls_horiz && raw_n.y > -0.2 {
                    let horiz = Vec3::new(raw_n.x, 0.0, raw_n.z);
                    if horiz.length_squared() > 1e-6 {
                        slide_n = horiz.normalize();
                    }
                }
            }

            let leftover = unit_dir * (dist - safe_advance);
            if leftover.length_squared() <= 1e-12 {
                break;
            }

            if planes[..plane_count].iter().all(|p| p.dot(slide_n) < 0.999)
                && plane_count < MAX_SLIDE_BOUNCES
            {
                planes[plane_count] = slide_n;
                plane_count += 1;
            }

            let mut next_rem = leftover - slide_n * leftover.dot(slide_n).min(0.0);
            if plane_count >= 2 {
                for &prev_n in &planes[..plane_count - 1] {
                    if next_rem.dot(prev_n) < -1e-5 {
                        let crease = prev_n.cross(slide_n).normalize_or_zero();
                        next_rem = crease * leftover.dot(crease);
                        if planes[..plane_count]
                            .iter()
                            .any(|&third_n| next_rem.dot(third_n) < -1e-4)
                        {
                            next_rem = Vec3::ZERO;
                        }
                        break;
                    }
                }
            }

            if next_rem.dot(displacement) <= 0.0 && constrain_walls_horiz {
                let flat_disp = Vec3::new(displacement.x, 0.0, displacement.z);
                let flat_next = Vec3::new(next_rem.x, 0.0, next_rem.z);
                if flat_next.dot(flat_disp) < -1e-5 {
                    next_rem = Vec3::ZERO;
                }
            }

            remaining = next_rem;
        }

        pos
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal stair step-up helper takes unpacked capsule and move parameters"
    )]
    pub(super) fn try_step_up(
        &self,
        world: &PhysicsWorld,
        center: Vec3,
        horiz_move: Vec3,
        desired_dir: Vec3,
        base_progress: f32,
        r: f32,
        hh: f32,
        skin: f32,
        step_height: f32,
        max_slope_cos: f32,
    ) -> Option<(Vec3, Vec3, RigidBodyId)> {
        let lift = match world
            .sweep_capsule(
                center,
                Quat::IDENTITY,
                r * 0.995,
                hh,
                Vec3::Y,
                step_height + skin,
                self.exclude_body,
            )
            .filter(|h| h.distance > 1e-6 || h.normal.y < -1e-4)
        {
            Some(hit) => (hit.distance - skin).max(0.0).min(step_height),
            None => step_height,
        };
        if lift <= 1e-3 {
            return None;
        }

        let lifted = center + Vec3::Y * lift;
        let mut sg = false;
        let mut sgn = Vec3::Y;
        let mut sgb = None;
        let mut sw = false;
        let mut sc = false;
        let advanced = self.sweep_and_slide_capsule(
            world,
            lifted,
            horiz_move,
            r,
            hh,
            skin,
            max_slope_cos,
            true,
            &mut sg,
            &mut sgn,
            &mut sgb,
            &mut sw,
            &mut sc,
        );

        let step_delta = Vec3::new(advanced.x - center.x, 0.0, advanced.z - center.z);
        if step_delta.dot(desired_dir) <= base_progress + 1e-3 {
            return None;
        }

        let probe_r = (r - 5e-4).max(1e-3);
        let radial_pad = r - probe_r;
        let drop_hit = world.sweep_capsule(
            advanced,
            Quat::IDENTITY,
            probe_r,
            hh,
            Vec3::NEG_Y,
            lift + radial_pad + skin * 2.0,
            self.exclude_body,
        )?;
        let support_n = walkable_tread_or_slope(
            world,
            drop_hit,
            Some(desired_dir),
            max_slope_cos,
            self.exclude_body,
        )?;

        let safe_drop = (drop_hit.distance - radial_pad - skin).max(0.0);
        let landed_y = advanced.y - safe_drop;
        let rise = landed_y - center.y;
        if rise <= 1e-4 || rise > step_height + 2e-3 {
            return None;
        }
        let tread_pt = drop_hit.point + desired_dir * TREAD_PROBE_FORWARD;
        let stand_center = Vec3::new(tread_pt.x, drop_hit.point.y + r + hh + skin, tread_pt.z);
        let mut head_manifolds = Vec::new();
        let mut head_scratch = TriContactScratch::default();
        world.collect_character_capsule_overlaps(
            stand_center,
            r * 0.95,
            hh,
            self.exclude_body,
            &mut head_manifolds,
            &mut head_scratch,
        );
        if head_manifolds
            .iter()
            .any(|m| m.normal.y > 0.5 && m.points.iter().any(|p| p.penetration > 1e-3))
        {
            return None;
        }

        Some((
            Vec3::new(advanced.x, landed_y, advanced.z),
            support_n,
            drop_hit.body,
        ))
    }

    pub(super) fn probe_walkable_ground(
        &self,
        world: &PhysicsWorld,
        center: Vec3,
        r: f32,
        hh: f32,
        max_drop: f32,
        max_slope_cos: f32,
    ) -> Option<(SweepHit, Vec3)> {
        let probe_r = (r - 5e-4).max(1e-3);
        let radial_pad = r - probe_r;
        let hit = world.sweep_capsule(
            center,
            Quat::IDENTITY,
            probe_r,
            hh,
            Vec3::NEG_Y,
            max_drop + radial_pad,
            self.exclude_body,
        )?;
        let support_n =
            walkable_tread_or_slope(world, hit, None, max_slope_cos, self.exclude_body)?;
        let adjusted = SweepHit {
            distance: (hit.distance - radial_pad).max(0.0),
            ..hit
        };
        Some((adjusted, support_n))
    }

    pub(super) fn safe_depenetrate(
        &mut self,
        world: &PhysicsWorld,
        r: f32,
        hh: f32,
        skin: f32,
        max_slope_cos: f32,
    ) -> bool {
        let mut manifolds = Vec::new();
        let mut tri_scratch = TriContactScratch::default();
        let mut any_moved = false;

        for _ in 0..4 {
            world.collect_character_capsule_overlaps(
                self.position,
                r + skin,
                hh,
                self.exclude_body,
                &mut manifolds,
                &mut tri_scratch,
            );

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
                    let raw_n = -m.normal;
                    if raw_n.y >= max_slope_cos {
                        self.position += raw_n * max_pen;
                        self.grounded = true;
                        self.ground_normal = raw_n;
                        self.ground_body = Some(m.body_b);
                    } else if self.grounded && raw_n.y > -0.2 {
                        let horiz = Vec3::new(raw_n.x, 0.0, raw_n.z);
                        let h_len = horiz.length();
                        if h_len > 0.2 {
                            self.position += (horiz / h_len) * (max_pen / h_len).min(max_pen * 2.0);
                        } else {
                            self.position += raw_n * max_pen;
                        }
                        self.hit_wall = true;
                    } else {
                        self.position += raw_n * max_pen;
                        if raw_n.y <= -0.5 {
                            self.hit_ceiling = true;
                        } else {
                            self.hit_wall = true;
                        }
                    }
                    moved = true;
                    any_moved = true;
                }
            }
            if !moved {
                break;
            }
        }
        any_moved
    }
}

pub(super) fn walkable_tread_or_slope(
    world: &PhysicsWorld,
    hit: SweepHit,
    preferred_dir: Option<Vec3>,
    max_slope_cos: f32,
    exclude: Option<RigidBodyId>,
) -> Option<Vec3> {
    if hit.normal.y >= max_slope_cos {
        return Some(hit.normal);
    }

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
    let ray_hit = world.raycast(&ray, TREAD_PROBE_DIST, exclude)?;
    if ray_hit.normal.y >= max_slope_cos
        && (ray_hit.point.y - hit.point.y).abs() <= TREAD_HEIGHT_TOL
    {
        Some(ray_hit.normal)
    } else {
        None
    }
}
