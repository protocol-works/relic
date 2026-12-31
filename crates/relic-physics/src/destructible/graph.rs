//! Internal structural bond graph, radial blast attenuation, BFS support-island connectivity,
//! and momentum-conserving dynamic shard spawning for [`DestructibleBody`].

use std::sync::Arc;

use glam::Vec3;
use relic_core::math::hash;

use super::{DestructibleBody, DestructibleState, ImpactOutcome, ShardState};
use crate::body::{PhysicsShape, RigidBody, RigidBodyId};
use crate::world::PhysicsWorld;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum BondState {
    Intact {
        capacity: f32,
        remaining_impulse: f32,
    },
    Broken,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum AnchorState {
    Unanchored,
    Anchored {
        capacity: f32,
        remaining_impulse: f32,
    },
    Broken,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WholeColliderState {
    Active(RigidBodyId),
    Split,
}

#[inline]
fn radial_falloff(distance: f32, radius: f32) -> f32 {
    if distance >= radius || radius <= 1e-6 {
        return 0.0;
    }
    let t = (1.0 - distance / radius).clamp(0.0, 1.0);
    t * (0.35 + 0.65 * t)
}

#[inline]
fn shard_collider_half_extents(half_extents: Vec3, shard_volume: f32) -> Vec3 {
    let he = half_extents.max(Vec3::splat(1e-4));
    let aabb_vol = (8.0 * he.x * he.y * he.z).max(1e-9);
    let vol_ratio = (shard_volume.max(1e-9) / aabb_vol).cbrt().clamp(0.56, 0.94);
    (he * vol_ratio).max(Vec3::splat(0.015))
}

pub(super) fn apply_impact_impl(
    body: &mut DestructibleBody,
    world: &mut PhysicsWorld,
    world_point: Vec3,
    impulse: Vec3,
    blast_radius: f32,
) -> ImpactOutcome {
    if !world_point.is_finite()
        || !impulse.is_finite()
        || !blast_radius.is_finite()
        || blast_radius <= 0.0
    {
        return ImpactOutcome {
            broken_bonds: 0,
            broken_anchors: 0,
            spawned_shards: Vec::new(),
            state: body.state,
        };
    }

    let impulse_mag = impulse.length();
    if impulse_mag <= 1e-6 || body.shard_states.is_empty() {
        return ImpactOutcome {
            broken_bonds: 0,
            broken_anchors: 0,
            spawned_shards: Vec::new(),
            state: body.state,
        };
    }

    let radius = blast_radius.max(1e-4);
    let impact_dir = impulse / impulse_mag;
    let elastic_ratio = body.config.elastic_limit_ratio.clamp(0.0, 1.0);

    // 1. Evaluate radial stress on all intact structural bonds between still-attached shards.
    let mut broken_bonds = 0_usize;
    for (bond_idx, bond) in body.pattern.bonds.iter().enumerate() {
        let BondState::Intact {
            capacity,
            mut remaining_impulse,
        } = body.bond_states[bond_idx]
        else {
            continue;
        };
        let bond_world = body.position + body.rotation * bond.centroid;
        let dist = bond_world.distance(world_point);
        let w = radial_falloff(dist, radius);
        if w <= 0.0 {
            continue;
        }
        let delivered = impulse_mag * w;
        if delivered < capacity * elastic_ratio {
            continue;
        }
        if delivered >= remaining_impulse {
            body.bond_states[bond_idx] = BondState::Broken;
            broken_bonds += 1;
        } else {
            remaining_impulse -= delivered;
            body.bond_states[bond_idx] = BondState::Intact {
                capacity,
                remaining_impulse,
            };
        }
    }

    // 2. Evaluate radial stress on anchored bottom-face support shards.
    let mut broken_anchors = 0_usize;
    let base_y = body.pattern.bounds.min.y;
    for (shard_idx, anchor) in body.shard_anchors.iter_mut().enumerate() {
        let AnchorState::Anchored {
            capacity,
            mut remaining_impulse,
        } = *anchor
        else {
            continue;
        };
        if !matches!(body.shard_states[shard_idx], ShardState::Attached { .. }) {
            continue;
        }
        let shard = &body.pattern.shards[shard_idx];
        let com_world = body.position + body.rotation * shard.centroid;
        let foot_local = Vec3::new(shard.centroid.x, base_y, shard.centroid.z);
        let foot_world = body.position + body.rotation * foot_local;
        let dist = com_world
            .distance(world_point)
            .min(foot_world.distance(world_point));
        let w = radial_falloff(dist, radius);
        if w <= 0.0 {
            continue;
        }
        let delivered = impulse_mag * w;
        if delivered < capacity * elastic_ratio {
            continue;
        }
        if delivered >= remaining_impulse {
            *anchor = AnchorState::Broken;
            broken_anchors += 1;
        } else {
            remaining_impulse -= delivered;
            *anchor = AnchorState::Anchored {
                capacity,
                remaining_impulse,
            };
        }
    }

    // 3. Also impart secondary blast impulses to already-detached dynamic shards inside `radius`.
    nudge_existing_dynamic_shards(body, world, world_point, impact_dir, impulse_mag, radius);

    // Fast path: if the body was `Intact` and zero bonds or anchors broke (and bottom is anchored
    // or all bonds remain intact), nothing changes.
    if body.state == DestructibleState::Intact
        && broken_bonds == 0
        && broken_anchors == 0
        && (body.config.anchor_bottom || !body.bond_states.is_empty())
    {
        return ImpactOutcome {
            broken_bonds: 0,
            broken_anchors: 0,
            spawned_shards: Vec::new(),
            state: DestructibleState::Intact,
        };
    }

    // 4. Deterministic BFS connectivity search from all attached shards with unbroken anchors.
    let shard_count = body.shard_states.len();
    let mut supported = vec![false; shard_count];
    let mut queue = Vec::with_capacity(shard_count);

    for (i, sup) in supported.iter_mut().enumerate() {
        if matches!(body.shard_states[i], ShardState::Attached { .. })
            && matches!(body.shard_anchors[i], AnchorState::Anchored { .. })
        {
            *sup = true;
            queue.push(i);
        }
    }

    let mut head = 0_usize;
    while head < queue.len() {
        let u = queue[head];
        head += 1;
        for &(v, bond_idx) in &body.adjacency[u] {
            if !supported[v]
                && matches!(body.shard_states[v], ShardState::Attached { .. })
                && matches!(body.bond_states[bond_idx], BondState::Intact { .. })
            {
                supported[v] = true;
                queue.push(v);
            }
        }
    }

    // Collect newly detached shards in ascending shard-index order.
    let mut detaching: Vec<usize> = Vec::new();
    for (i, &is_sup) in supported.iter().enumerate() {
        if !is_sup && matches!(body.shard_states[i], ShardState::Attached { .. }) {
            detaching.push(i);
        }
    }

    // Break any remaining internal bonds touching newly detached shards so each detached shard
    // simulates independently.
    if !detaching.is_empty() {
        for &u in &detaching {
            for &(_, bond_idx) in &body.adjacency[u] {
                if matches!(body.bond_states[bond_idx], BondState::Intact { .. }) {
                    body.bond_states[bond_idx] = BondState::Broken;
                    broken_bonds += 1;
                }
            }
        }
    }

    // 5. Transition static collider topology if needed:
    // Once any bond breaks or any shard detaches, if we are splitting off some shards while
    // others remain attached, replace the whole static mesh collider with per-shard static
    // `TriMesh` colliders on the surviving attached shards.
    if !detaching.is_empty()
        && let WholeColliderState::Active(whole_id) = body.whole_collider
    {
        world.remove_body(whole_id);
        body.whole_collider = WholeColliderState::Split;
        for (i, &is_sup) in supported.iter().enumerate() {
            if is_sup
                && matches!(
                    body.shard_states[i],
                    ShardState::Attached { static_body: None }
                )
            {
                let shard_world = body.position + body.rotation * body.pattern.shards[i].centroid;
                let st_id = world.add_body(
                    RigidBody::fixed(PhysicsShape::trimesh(Arc::clone(&body.shard_meshes[i])))
                        .with_position(shard_world)
                        .with_rotation(body.rotation)
                        .with_restitution(body.config.material.restitution)
                        .with_friction(body.config.material.friction),
                );
                body.shard_states[i] = ShardState::Attached {
                    static_body: Some(st_id),
                };
            }
        }
    }

    // 6. Spawn dynamic `RigidBody`s for all newly detached shards with momentum-conserving
    // radial + directional blast impulses.
    let density = body.config.material.density.max(0.05);
    let mut weighted_mass_sum = 0.0_f32;
    let mut shard_weights = Vec::with_capacity(detaching.len());

    for &i in &detaching {
        let shard = &body.pattern.shards[i];
        let mass = (shard.volume * density).max(1e-4);
        let world_pos = body.position + body.rotation * shard.centroid;
        let w = radial_falloff(world_pos.distance(world_point), radius);
        weighted_mass_sum += mass * w;
        shard_weights.push((mass, world_pos, w));
    }

    let cushion_mass = (0.30 * body.total_mass).max(0.25);
    let denom = (weighted_mass_sum + cushion_mass).max(1e-4);
    let mut spawned_shards = Vec::with_capacity(detaching.len());

    for (&shard_idx, &(mass, world_pos, w)) in detaching.iter().zip(shard_weights.iter()) {
        if let ShardState::Attached {
            static_body: Some(st_id),
        } = body.shard_states[shard_idx]
        {
            world.remove_body(st_id);
        }

        let shard = &body.pattern.shards[shard_idx];
        let collider_he = shard_collider_half_extents(shard.half_extents, shard.volume);
        let mut rb = RigidBody::dynamic(PhysicsShape::box_shape(collider_he), mass)
            .with_position(world_pos)
            .with_rotation(body.rotation)
            .with_restitution(body.config.material.restitution)
            .with_friction(body.config.material.friction)
            .with_damping(body.config.shard_damping.0, body.config.shard_damping.1)
            .with_ccd(body.config.ccd_shards);

        if let Some(node) = body.shard_nodes[shard_idx] {
            rb = rb.with_scene_node(node);
        }

        if w > 0.0 {
            let offset = world_pos - world_point;
            let dist = offset.length();
            let radial_dir = if dist > 1e-4 {
                (offset / dist + Vec3::Y * 0.22).normalize_or(Vec3::Y)
            } else {
                (impact_dir + Vec3::Y * 0.35).normalize_or(Vec3::Y)
            };
            let share = (mass * w) / denom;
            let shard_impulse = impulse_mag
                * share
                * (radial_dir * body.config.radial_impulse_scale
                    + impact_dir * body.config.directional_impulse_scale);
            let lever_offset = Vec3::new(
                (hash(shard_idx as i32, 11) - 0.5) * collider_he.x * 0.65,
                (hash(shard_idx as i32, 23) - 0.5) * collider_he.y * 0.65,
                (hash(shard_idx as i32, 37) - 0.5) * collider_he.z * 0.65,
            );
            rb.apply_impulse_at_point(shard_impulse, world_pos + lever_offset);
        } else {
            // Unsupported upper-island shard outside `blast_radius`: subtle deterministic
            // structural-release topple perturbation so falling blocks crumble organically on impact.
            let rx = hash(shard_idx as i32, 53) - 0.5;
            let rz = hash(shard_idx as i32, 71) - 0.5;
            let nudge_vel = Vec3::new(rx * 0.35, -0.05, rz * 0.35) + impact_dir * 0.18;
            let spin = Vec3::new(rz * 0.7, (rx - rz) * 0.3, -rx * 0.7);
            rb = rb.with_velocity(nudge_vel).with_angular_velocity(spin);
        }

        let dyn_id = world.add_body(rb);
        body.shard_states[shard_idx] = ShardState::Detached { body_id: dyn_id };
        spawned_shards.push((shard_idx, dyn_id));
    }

    // 7. Recompute macroscopic state (`Intact`, `PartiallyFractured`, `Shattered`).
    let attached_remaining = body.attached_shard_count();
    let any_broken = body.broken_bond_count() > 0
        || body
            .shard_anchors
            .iter()
            .any(|a| matches!(a, AnchorState::Broken));

    body.state = if attached_remaining == 0 {
        if let WholeColliderState::Active(whole_id) = body.whole_collider {
            world.remove_body(whole_id);
            body.whole_collider = WholeColliderState::Split;
        }
        DestructibleState::Shattered
    } else if attached_remaining < shard_count || any_broken {
        DestructibleState::PartiallyFractured
    } else {
        DestructibleState::Intact
    };

    ImpactOutcome {
        broken_bonds,
        broken_anchors,
        spawned_shards,
        state: body.state,
    }
}

fn nudge_existing_dynamic_shards(
    body: &DestructibleBody,
    world: &mut PhysicsWorld,
    world_point: Vec3,
    impact_dir: Vec3,
    impulse_mag: f32,
    radius: f32,
) {
    let denom = (0.35 * body.total_mass).max(0.4);
    for (_, dyn_id) in body.dynamic_shards() {
        let Some(rb) = world.body_mut(dyn_id) else {
            continue;
        };
        let dist = rb.position.distance(world_point);
        let w = radial_falloff(dist, radius);
        if w <= 0.0 {
            continue;
        }
        let radial_dir = if dist > 1e-4 {
            ((rb.position - world_point) / dist + Vec3::Y * 0.25).normalize_or(Vec3::Y)
        } else {
            (impact_dir + Vec3::Y * 0.35).normalize_or(Vec3::Y)
        };
        let share = (rb.mass() * w) / denom;
        let j = impulse_mag
            * share
            * 0.65
            * (radial_dir * body.config.radial_impulse_scale
                + impact_dir * body.config.directional_impulse_scale);
        rb.apply_impulse(j);
    }
}
