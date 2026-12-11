//! Detects when the `TriMesh` bodies of a [`PhysicsWorld`] differ from the ones the GPU collider
//! BVH was last built from.

use std::sync::Arc;

use relic_core::MeshData;
use relic_physics::{PhysicsShape, PhysicsWorld};

/// Everything about one `TriMesh` body that the world-space collider BVH is built from.
#[derive(Clone, Debug)]
struct TriMeshBodyStamp {
    /// Held, not just addressed: a mesh freed and replaced by one allocated at the same address
    /// (a body removed and re-added with a rebuilt mesh) must not compare equal to the old one.
    mesh: Arc<MeshData>,
    vertex_count: usize,
    index_count: usize,
    pose_bits: [u32; 10],
    friction_bits: u32,
    restitution_bits: u32,
}

impl PartialEq for TriMeshBodyStamp {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.mesh, &other.mesh)
            && self.vertex_count == other.vertex_count
            && self.index_count == other.index_count
            && self.pose_bits == other.pose_bits
            && self.friction_bits == other.friction_bits
            && self.restitution_bits == other.restitution_bits
    }
}

/// The `TriMesh` bodies the collider BVH was last built from.
///
/// It keeps those meshes alive until the next [`Self::changed`] that sees a different set, or
/// [`Self::clear`].
#[derive(Debug, Default)]
pub(super) struct TriMeshFingerprint {
    built_from: Option<Vec<TriMeshBodyStamp>>,
    scratch: Vec<TriMeshBodyStamp>,
}

impl TriMeshFingerprint {
    /// Whether the `TriMesh` bodies of `world` differ from the recorded ones (always `true`
    /// after [`Self::clear`]). When they do, they become the recorded ones: the caller must
    /// rebuild the BVH.
    pub(super) fn changed(&mut self, world: &PhysicsWorld) -> bool {
        self.scratch.clear();
        for (_id, body) in world.bodies() {
            if let PhysicsShape::TriMesh { mesh, scale } = &body.shape {
                let (p, r) = (body.position, body.rotation);
                self.scratch.push(TriMeshBodyStamp {
                    mesh: Arc::clone(mesh),
                    vertex_count: mesh.vertices.len(),
                    index_count: mesh.indices.len(),
                    pose_bits: [p.x, p.y, p.z, r.x, r.y, r.z, r.w, scale.x, scale.y, scale.z]
                        .map(f32::to_bits),
                    friction_bits: body.friction.to_bits(),
                    restitution_bits: body.restitution.to_bits(),
                });
            }
        }
        let changed = self.built_from.as_deref() != Some(self.scratch.as_slice());
        if changed {
            std::mem::swap(self.built_from.get_or_insert_default(), &mut self.scratch);
        }
        // Either way the scratch list holds mesh handles that are no longer needed.
        self.scratch.clear();
        changed
    }

    /// Whether the recorded set has no `TriMesh` body.
    pub(super) fn is_empty(&self) -> bool {
        self.built_from.as_ref().is_none_or(Vec::is_empty)
    }

    /// Forgets the recorded bodies and releases their meshes.
    pub(super) fn clear(&mut self) {
        self.built_from = None;
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use relic_core::Vertex;
    use relic_physics::RigidBody;

    use super::*;

    /// One triangle whose apex sits at height `apex`: every such mesh has the same counts.
    fn triangle(apex: f32) -> Arc<MeshData> {
        let vertex = |x: f32, y: f32| Vertex {
            pos: [x, y, 0.0],
            normal: [0.0, 0.0, 1.0],
            uv: [0.0, 0.0],
        };
        Arc::new(MeshData::new(
            vec![vertex(-1.0, 0.0), vertex(1.0, 0.0), vertex(0.0, apex)],
            vec![0, 1, 2],
        ))
    }

    fn ground(apex: f32) -> RigidBody {
        RigidBody::fixed(PhysicsShape::trimesh(triangle(apex)))
    }

    #[test]
    fn an_unchanged_world_is_reported_once() {
        let mut world = PhysicsWorld::new();
        world.add_body(ground(1.0));
        let mut fingerprint = TriMeshFingerprint::default();
        assert!(fingerprint.changed(&world));
        assert!(!fingerprint.changed(&world));
        assert!(!fingerprint.is_empty());

        fingerprint.clear();
        assert!(
            fingerprint.changed(&world),
            "a cleared fingerprint rebuilds"
        );
    }

    #[test]
    fn a_moved_body_and_an_emptied_world_are_changes() {
        let mut world = PhysicsWorld::new();
        let id = world.add_body(ground(1.0));
        let mut fingerprint = TriMeshFingerprint::default();
        fingerprint.changed(&world);

        if let Some(body) = world.body_mut(id) {
            body.position = Vec3::Y;
        }
        assert!(fingerprint.changed(&world));
        world.remove_body(id);
        assert!(fingerprint.changed(&world));
        assert!(fingerprint.is_empty());
        assert!(!fingerprint.changed(&world));
    }

    #[test]
    fn a_body_re_added_with_a_rebuilt_mesh_is_always_a_change() {
        let mut world = PhysicsWorld::new();
        let mut id = world.add_body(ground(1.0));
        let mut fingerprint = TriMeshFingerprint::default();
        fingerprint.changed(&world);
        for step in 1..64 {
            // The old mesh is released with its body before the new one is allocated, so the
            // allocator is free to hand the same address back: same address, counts and pose.
            world.remove_body(id);
            id = world.add_body(ground(1.0 + step as f32));
            assert!(fingerprint.changed(&world), "rebuild {step}");
        }
    }

    #[test]
    fn a_recorded_mesh_is_released_once_the_world_no_longer_has_it() {
        let mut world = PhysicsWorld::new();
        let mesh = triangle(1.0);
        let alive = Arc::downgrade(&mesh);
        let id = world.add_body(RigidBody::fixed(PhysicsShape::trimesh(mesh)));
        let mut fingerprint = TriMeshFingerprint::default();
        fingerprint.changed(&world);

        world.remove_body(id);
        assert!(alive.upgrade().is_some(), "its address stays taken");
        fingerprint.changed(&world);
        assert!(alive.upgrade().is_none());
    }
}
