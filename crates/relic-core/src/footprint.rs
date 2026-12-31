//! Main-memory use of scenes, by kind ([`SceneFootprint`], [`FootprintLedger`]).
//!
//! Several scenes often share meshes and textures through reference-counted handles. A
//! [`FootprintLedger`] counts every shared allocation once, for the first scene that holds it, so
//! the sum over all scenes of an application is what they really occupy.

use std::collections::HashSet;
use std::marker::PhantomData;
use std::ops::AddAssign;
use std::sync::Arc;

use crate::geometry::{Geometry, MeshData};
use crate::instanced::InstancedMesh;
use crate::texture::Texture2D;
use crate::world::Scene;

/// Bytes of main memory that a scene's assets occupy, by kind.
///
/// Counts the bulk data a scene grows by: vertex and index buffers, ray hierarchies, instances
/// and pixels. Names, materials, lights and the node graph are left out. Allocations are counted
/// at their capacity, so room that was reserved and never filled shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SceneFootprint {
    /// Vertices of meshes (positions, normals and UVs), including skin weights and morph targets.
    pub vertices: usize,
    /// Triangle indices of meshes.
    pub indices: usize,
    /// Second UV sets of meshes ([`MeshData::lightmap_uvs`]).
    pub lightmap_uvs: usize,
    /// Cached ray hierarchies of meshes ([`MeshData::bvh`]).
    pub mesh_bvhs: usize,
    /// Matrices and colours of instances.
    pub instances: usize,
    /// Cached hierarchies over instances ([`InstancedMesh::spatial_index`]).
    pub instance_bvhs: usize,
    /// Lines and points.
    pub primitives: usize,
    /// Probes of the irradiance volume.
    pub probes: usize,
    /// Pixels of textures, with stored mip levels and compressed blocks.
    pub textures: usize,
}

impl SceneFootprint {
    /// Everything but [`Self::textures`].
    pub const fn geometry(&self) -> usize {
        self.vertices
            + self.indices
            + self.lightmap_uvs
            + self.mesh_bvhs
            + self.instances
            + self.instance_bvhs
            + self.primitives
            + self.probes
    }

    /// All kinds together.
    pub const fn total(&self) -> usize {
        self.geometry() + self.textures
    }
}

impl AddAssign for SceneFootprint {
    fn add_assign(&mut self, other: Self) {
        self.vertices += other.vertices;
        self.indices += other.indices;
        self.lightmap_uvs += other.lightmap_uvs;
        self.mesh_bvhs += other.mesh_bvhs;
        self.instances += other.instances;
        self.instance_bvhs += other.instance_bvhs;
        self.primitives += other.primitives;
        self.probes += other.probes;
        self.textures += other.textures;
    }
}

/// Counts scenes one after the other, each shared allocation once.
///
/// It tells allocations apart by their address, so it borrows everything it has counted: while it
/// is in use none of that can be freed and its address given to something else.
///
/// ```compile_fail
/// # use relic_core::{FootprintLedger, Scene};
/// let mut ledger = FootprintLedger::default();
/// let scene = Scene::new();
/// ledger.add(&scene);
/// drop(scene);
/// ledger.add(&Scene::new());
/// ```
///
/// ```
/// use relic_core::{FootprintLedger, Scene, Texture2D};
///
/// let picture = Texture2D::checkerboard(64, 8, 0xffffff, 0x000000);
/// let (mut a, mut b) = (Scene::new(), Scene::new());
/// a.add_texture(picture.clone());
/// b.add_texture(picture);
///
/// let mut ledger = FootprintLedger::default();
/// assert_eq!(ledger.add(&a).textures, 64 * 64 * 4);
/// assert_eq!(ledger.add(&b).textures, 0, "already counted for `a`");
/// ```
#[derive(Clone, Debug, Default)]
pub struct FootprintLedger<'a> {
    /// Addresses of the shared allocations counted so far.
    seen: HashSet<usize>,
    counted: PhantomData<&'a Scene>,
}

const fn vec_bytes<T>(v: &Vec<T>) -> usize {
    v.capacity() * size_of::<T>()
}

impl<'a> FootprintLedger<'a> {
    /// What `scene` occupies beyond the scenes added before it.
    pub fn add(&mut self, scene: &'a Scene) -> SceneFootprint {
        let mut sum = SceneFootprint::default();
        for entry in scene.meshes() {
            self.geometry(&entry.geometry, &mut sum);
            self.morphs(&entry.morph_targets, &mut sum);
        }
        for entry in scene.instanced_meshes() {
            self.instanced(&entry.mesh, &mut sum);
        }
        for entry in scene.batched_meshes() {
            for part in 0..entry.mesh.geometry_count() as u32 {
                if let Some(part) = entry.mesh.part(part) {
                    self.instanced(part.instances(), &mut sum);
                }
            }
        }
        for lod in scene.lods() {
            for level in &lod.levels {
                self.geometry(&level.geometry, &mut sum);
            }
        }
        for entry in scene.skinned_meshes() {
            self.mesh(&entry.base_mesh, &mut sum);
            if self.first(Arc::as_ptr(&entry.joints).cast::<u8>()) {
                sum.vertices += size_of_val(&entry.joints[..]) + size_of_val(&entry.weights[..]);
            }
            self.morphs(&entry.morph_targets, &mut sum);
        }
        for lines in scene.lines() {
            sum.primitives += vec_bytes(&lines.vertices);
        }
        for points in scene.points() {
            sum.primitives +=
                vec_bytes(&points.positions) + vec_bytes(&points.colors) + vec_bytes(&points.sizes);
        }
        for entry in scene.vfx_emitters() {
            sum.primitives += entry.emitter.heap_bytes();
        }
        if let Some(surface) = &scene.deformable_surface {
            sum.primitives += surface.heap_bytes();
        }
        if let Some(volume) = &scene.irradiance_volume {
            sum.probes += volume.heap_bytes();
        }
        if let Some(sdf) = &scene.global_sdf {
            sum.probes += sdf.heap_bytes();
        }
        for texture in scene.textures() {
            sum.textures += self.texture(texture);
        }
        sum
    }

    /// What `texture` occupies, or `0` when its pixels are counted already.
    pub fn texture(&mut self, texture: &'a Texture2D) -> usize {
        texture
            .allocations()
            .filter(|(at, _)| self.first(*at))
            .map(|(_, bytes)| bytes)
            .sum()
    }

    /// Whether the allocation at `at` has not been counted yet; it is from now on.
    fn first(&mut self, at: *const u8) -> bool {
        self.seen.insert(at.addr())
    }

    fn geometry(&mut self, geometry: &Geometry, sum: &mut SceneFootprint) {
        if let Geometry::Custom(mesh) = geometry {
            self.mesh(mesh, sum);
        }
    }

    fn mesh(&mut self, mesh: &Arc<MeshData>, sum: &mut SceneFootprint) {
        if !self.first(Arc::as_ptr(mesh).cast::<u8>()) {
            return;
        }
        sum.vertices += vec_bytes(&mesh.vertices);
        sum.indices += vec_bytes(&mesh.indices);
        sum.lightmap_uvs += vec_bytes(&mesh.lightmap_uvs);
        if let Some(bvh) = mesh.cached_bvh()
            && self.first(Arc::as_ptr(bvh).cast::<u8>())
        {
            sum.mesh_bvhs += bvh.heap_bytes();
        }
    }

    fn morphs(&mut self, targets: &Arc<[crate::skin::MorphTarget]>, sum: &mut SceneFootprint) {
        if !targets.is_empty() && self.first(Arc::as_ptr(targets).cast::<u8>()) {
            sum.vertices += targets
                .iter()
                .map(|t| vec_bytes(&t.position_deltas) + vec_bytes(&t.normal_deltas))
                .sum::<usize>();
        }
    }

    fn instanced(&mut self, mesh: &InstancedMesh, sum: &mut SceneFootprint) {
        self.geometry(mesh.geometry(), sum);
        for level in mesh.lod_levels() {
            self.geometry(&level.geometry, sum);
        }
        let (instances, index) = mesh.heap_bytes();
        sum.instances += instances;
        sum.instance_bvhs += index;
    }
}

#[cfg(test)]
mod tests {
    use glam::{Mat4, Vec3};

    use super::*;
    use crate::geometry::sphere_mesh;
    use crate::material::StandardMaterial;
    use crate::world::Mesh;

    #[test]
    fn a_mesh_shared_by_two_scenes_counts_once() {
        let mesh = Arc::new(sphere_mesh(1.0, 16, 16));
        let mut scenes = [Scene::new(), Scene::new()];
        for scene in &mut scenes {
            scene.add(Mesh::new(
                Geometry::from_shared(Arc::clone(&mesh)),
                StandardMaterial::default(),
            ));
        }
        let mut ledger = FootprintLedger::default();
        let first = ledger.add(&scenes[0]);
        assert!(first.vertices >= mesh.vertices.len() * 32);
        assert!(first.indices >= mesh.indices.len() * 2);
        assert_eq!(first.mesh_bvhs, 0, "no ray has been cast yet");
        assert_eq!(ledger.add(&scenes[1]), SceneFootprint::default());

        mesh.warm_bvh();
        let warmed = FootprintLedger::default().add(&scenes[0]);
        assert!(warmed.mesh_bvhs > first.vertices);
        assert_eq!(warmed.total(), first.total() + warmed.mesh_bvhs);
    }

    #[test]
    fn instances_and_their_index_are_counted_apart() {
        let matrices: Vec<Mat4> = (0..100)
            .map(|i| Mat4::from_translation(Vec3::X * i as f32))
            .collect();
        let mesh = InstancedMesh::from_matrices(
            Geometry::Box(Vec3::ONE),
            StandardMaterial::default(),
            matrices,
        );
        let mut scene = Scene::new();
        let node = scene.add_instanced_mesh(mesh);
        let before = FootprintLedger::default().add(&scene);
        assert!(before.instances >= 100 * 64 && before.instance_bvhs == 0);
        let _ = scene
            .instanced_mesh(node)
            .expect("just added")
            .spatial_index();
        let after = FootprintLedger::default().add(&scene);
        assert!(after.instance_bvhs >= 100 * 24);
        assert_eq!(after.instances, before.instances);
    }
}
