//! What temporal anti-aliasing compares between frames to notice edits that motion vectors do
//! not carry.
//!
//! While TAA is on, [`ContentWatch`] keeps the last frame's copy of every scene entry that can be
//! drawn, wherever it is drawn (main view, shadow maps, mirrors, water, render targets, cube
//! cameras), and compares the scene with it once per frame: meshes, skinned, VAT and LOD meshes,
//! sprites, reflectors, water, ribbons and the settings of lines, points, instanced and batched
//! meshes by value; the placement and visibility of every entry's node (and every joint of a
//! skeleton); texture content ids; render targets and cube cameras; the outlined nodes. Large
//! shared buffers (custom geometry, morph targets, skin data, geometry videos) count by identity,
//! as the renderer uploads them by identity; line and point vertices count by
//! [`Scene::primitives_revision`], and instance data by each `InstancedMesh` / `BatchedMesh`
//! version. Every comparison is classified field by field in `relic-core` (`draws_like`,
//! `draw_settings`). It is independent of the camera and costs `O(entries)`, not
//! `O(vertices)`, with one exception: ribbon polylines are compared point by point, as they are
//! short and rebuilt every frame (`clear_ribbons` then `add_ribbon`), so a revision would read
//! each identical rebuild as an edit. It costs nothing while TAA is off; a still scene copies
//! nothing, and an entry that animates is copied into the buffers already kept.

use std::sync::Arc;

use glam::Mat4;
use relic_core::{
    Camera, CubeCamera, CubeCameraId, Geometry, InstanceDraw, LineEntry, LodEntry, MeshEntry,
    NodeId, PointsEntry, ReflectorEntry, RefreshPolicy, RenderTargetId, RibbonCurve, Scene,
    SceneGraph, SkinnedMeshEntry, SpriteEntry, StandardMaterial, VatMeshEntry, WaterEntry,
};

/// A geometry as the renderer tells it apart: shared custom data by identity, shapes by value.
#[derive(Clone, Debug, PartialEq)]
enum GeometryIdentity {
    Shared(usize),
    Shape(Geometry),
}

fn identity(geometry: &Geometry) -> GeometryIdentity {
    match geometry {
        Geometry::Custom(data) => GeometryIdentity::Shared(Arc::as_ptr(data) as usize),
        shape => GeometryIdentity::Shape(shape.clone()),
    }
}

/// Settings of an `InstancedMesh` or one geometry of a `BatchedMesh`; its instance data counts
/// by `version`.
#[derive(Clone, Debug, PartialEq)]
struct InstancesKey {
    node: NodeId,
    version: u64,
    geometry: GeometryIdentity,
    material: StandardMaterial,
    flags: [bool; 5],
    render_order: i32,
}

impl InstancesKey {
    fn new(node: NodeId, draw: InstanceDraw<'_>) -> Self {
        let InstanceDraw {
            geometry,
            material,
            flags,
            render_order,
            version,
        } = draw;
        Self {
            node,
            version,
            geometry: identity(geometry),
            material,
            flags,
            render_order,
        }
    }
}

/// Settings of a render target; what it shows of the main scene is compared with the scene.
#[derive(Clone, Copy, Debug, PartialEq)]
struct TargetKey {
    id: RenderTargetId,
    size: (u32, u32),
    camera: Camera,
    /// Identity of the scene it draws instead of the main one.
    scene: Option<usize>,
    refresh: RefreshPolicy,
    revision: u32,
}

/// How [`sync_entries`] compares an entry with its kept copy and updates the copy.
trait Kept: Clone {
    fn same(&self, other: &Self) -> bool;
    /// Makes `self` equal to `other`; entries that animate every frame reuse their buffers.
    fn copy(&mut self, other: &Self) {
        *self = other.clone();
    }
}

macro_rules! kept_by_value {
    ($($entry:ty),*) => {$(
        impl Kept for $entry {
            fn same(&self, other: &Self) -> bool {
                self == other
            }
        }
    )*};
}

kept_by_value!(
    SpriteEntry,
    ReflectorEntry,
    WaterEntry,
    relic_core::DecalEntry,
    relic_core::OctahedralImpostorEntry
);
#[cfg(feature = "meshlets")]
kept_by_value!(relic_core::MeshletMeshEntry);

impl Kept for RibbonCurve {
    fn same(&self, other: &Self) -> bool {
        self == other
    }
    fn copy(&mut self, other: &Self) {
        self.copy_from(other);
    }
}

impl Kept for MeshEntry {
    fn same(&self, other: &Self) -> bool {
        self.draws_like(other)
    }
    fn copy(&mut self, other: &Self) {
        self.copy_from(other);
    }
}

impl Kept for SkinnedMeshEntry {
    fn same(&self, other: &Self) -> bool {
        self.draws_like(other)
    }
    fn copy(&mut self, other: &Self) {
        self.copy_from(other);
    }
}

impl Kept for VatMeshEntry {
    fn same(&self, other: &Self) -> bool {
        self.draws_like(other)
    }
}

impl Kept for LodEntry {
    fn same(&self, other: &Self) -> bool {
        self.draws_like(other)
    }
}

/// Keeps `kept` equal to `current`, copying only the entries that differ; returns whether any
/// did.
fn sync_entries<T: Kept>(kept: &mut Vec<T>, current: &[T]) -> bool {
    let mut changed = kept.len() != current.len();
    kept.truncate(current.len());
    for (i, entry) in current.iter().enumerate() {
        match kept.get_mut(i) {
            Some(old) if old.same(entry) => {}
            Some(old) => {
                old.copy(entry);
                changed = true;
            }
            None => kept.push(entry.clone()),
        }
    }
    changed
}

/// Keeps `kept` equal to `current`; returns whether it differed. Allocates only to grow.
fn sync_keys<K: PartialEq>(kept: &mut Vec<K>, current: impl Iterator<Item = K>) -> bool {
    let mut changed = false;
    let mut len = 0;
    for key in current {
        match kept.get_mut(len) {
            Some(old) if *old == key => {}
            Some(old) => {
                *old = key;
                changed = true;
            }
            None => {
                kept.push(key);
                changed = true;
            }
        }
        len += 1;
    }
    changed |= kept.len() != len;
    kept.truncate(len);
    changed
}

/// The last observed frame's copy of what [`ContentWatch::observe`] compares.
#[derive(Debug, Default)]
pub(super) struct ContentWatch {
    seen: bool,
    /// Frames compared since TAA was turned on, for tests.
    observed: u64,
    meshes: Vec<MeshEntry>,
    /// [`Scene::meshes_stamp`] of `meshes`.
    meshes_stamp: u64,
    skinned: Vec<SkinnedMeshEntry>,
    vats: Vec<VatMeshEntry>,
    #[cfg(feature = "meshlets")]
    meshlets: Vec<relic_core::MeshletMeshEntry>,
    lods: Vec<LodEntry>,
    sprites: Vec<SpriteEntry>,
    reflectors: Vec<ReflectorEntry>,
    waters: Vec<WaterEntry>,
    decals: Vec<relic_core::DecalEntry>,
    vfx_emitters: Vec<(NodeId, u64)>,
    impostors: Vec<relic_core::OctahedralImpostorEntry>,
    deformable: Option<(u64, relic_core::DeformableSurfaceConfig)>,
    ribbons: Vec<RibbonCurve>,
    lines: Vec<LineEntry>,
    points: Vec<PointsEntry>,
    instances: Vec<InstancesKey>,
    targets: Vec<TargetKey>,
    cube_cameras: Vec<(CubeCameraId, CubeCamera)>,
    /// The content of each texture, and whether it is there: a released one that comes back with its
    /// pixels has the same content, but may have been drawn as a checkerboard until then.
    textures: Vec<(u64, bool)>,
    outlined: Vec<NodeId>,
    primitives: u64,
    /// Placements of `meshes`, and [`relic_core::SceneGraph::placement_stamp`] of the graph they
    /// were read from.
    mesh_placements: Vec<(NodeId, Mat4, bool)>,
    placement_stamp: u64,
    /// Placements of every other drawable node and joint.
    placements: Vec<(NodeId, Mat4, bool)>,
}

impl ContentWatch {
    /// Compares `scene` with the last observed frame and keeps it; whether anything differed.
    /// The first frame after TAA was turned on reports no change.
    pub(super) fn observe(&mut self, scene: &Scene) -> bool {
        self.observed += 1;
        let mut changed = false;
        let meshes_stamp = scene.meshes_stamp();
        let same_meshes = self.seen && meshes_stamp == self.meshes_stamp;
        if !same_meshes {
            self.meshes_stamp = meshes_stamp;
            changed |= sync_entries(&mut self.meshes, scene.meshes());
        }
        changed |= sync_entries(&mut self.skinned, scene.skinned_meshes());
        changed |= sync_entries(&mut self.vats, scene.vat_meshes());
        #[cfg(feature = "meshlets")]
        {
            changed |= sync_entries(&mut self.meshlets, scene.meshlet_meshes());
        }
        changed |= sync_entries(&mut self.lods, scene.lods());
        changed |= sync_entries(&mut self.sprites, scene.sprites());
        changed |= sync_entries(&mut self.reflectors, scene.reflectors());
        changed |= sync_entries(&mut self.waters, scene.waters());
        changed |= sync_entries(&mut self.decals, scene.decals());
        changed |= sync_keys(
            &mut self.vfx_emitters,
            scene
                .vfx_emitters()
                .iter()
                .map(|e| (e.node, e.emitter.revision())),
        );
        changed |= sync_entries(&mut self.impostors, scene.impostors());
        let next_deformable = scene
            .deformable_surface()
            .filter(|f| f.config().enabled)
            .map(|f| (f.revision(), *f.config()));
        if self.deformable != next_deformable {
            self.deformable = next_deformable;
            changed = true;
        }
        changed |= sync_entries(&mut self.ribbons, scene.ribbons());
        changed |= sync_keys(
            &mut self.lines,
            scene.lines().iter().map(LineEntry::draw_settings),
        );
        changed |= sync_keys(
            &mut self.points,
            scene.points().iter().map(PointsEntry::draw_settings),
        );
        let instanced = scene
            .instanced_meshes()
            .iter()
            .map(|e| InstancesKey::new(e.node, e.mesh.draw_settings()));
        let batched = scene.batched_meshes().iter().flat_map(|e| {
            e.mesh
                .draw_settings()
                .map(move |part| InstancesKey::new(e.node, part))
        });
        changed |= sync_keys(&mut self.instances, instanced.chain(batched));
        changed |= sync_keys(
            &mut self.targets,
            scene.render_targets().map(|(id, t)| TargetKey {
                id,
                size: (t.width, t.height),
                camera: t.camera,
                scene: t.scene.as_ref().map(|s| Arc::as_ptr(s) as usize),
                refresh: t.refresh,
                revision: t.revision(),
            }),
        );
        changed |= sync_keys(
            &mut self.cube_cameras,
            scene.cube_cameras().map(|(id, c)| (id, *c)),
        );
        changed |= sync_keys(
            &mut self.textures,
            scene
                .textures()
                .iter()
                .map(|t| (t.content_id(), t.has_pixels())),
        );
        changed |= sync_keys(&mut self.outlined, scene.outlined_nodes().iter().copied());
        let primitives = scene.primitives_revision();
        changed |= std::mem::replace(&mut self.primitives, primitives) != primitives;
        let placement_stamp = scene.graph().placement_stamp();
        if !(same_meshes && placement_stamp == self.placement_stamp) {
            self.placement_stamp = placement_stamp;
            let mut sync = PlacementSync::new(&mut self.mesh_placements, scene);
            for entry in scene.meshes() {
                sync.push(entry.node);
            }
            changed |= sync.finish();
        }
        changed |= sync_other_placements(&mut self.placements, scene);
        let first = !std::mem::replace(&mut self.seen, true);
        changed && !first
    }

    /// Frames compared since TAA was turned on.
    #[cfg(test)]
    pub(super) fn observed(&self) -> u64 {
        self.observed
    }
}

/// Keeps a list equal to the world placement and visibility of the nodes pushed to it.
struct PlacementSync<'a> {
    kept: &'a mut Vec<(NodeId, Mat4, bool)>,
    graph: &'a SceneGraph,
    worlds: &'a [Mat4],
    visible: &'a [bool],
    len: usize,
    changed: bool,
}

impl<'a> PlacementSync<'a> {
    fn new(kept: &'a mut Vec<(NodeId, Mat4, bool)>, scene: &'a Scene) -> Self {
        let graph = scene.graph();
        Self {
            kept,
            graph,
            worlds: graph.world_matrices_slice(),
            visible: graph.world_visibility_slice(),
            len: 0,
            changed: false,
        }
    }

    #[inline]
    fn push(&mut self, node: NodeId) {
        let entry = if self.graph.is_live(node) {
            let idx = node.index();
            (
                node,
                self.worlds.get(idx).copied().unwrap_or(Mat4::IDENTITY),
                self.visible.get(idx).copied().unwrap_or(false),
            )
        } else {
            (node, Mat4::IDENTITY, false)
        };
        match self.kept.get_mut(self.len) {
            Some(old) if *old == entry => {}
            Some(old) => {
                *old = entry;
                self.changed = true;
            }
            None => {
                self.kept.push(entry);
                self.changed = true;
            }
        }
        self.len += 1;
    }

    /// Drops what was not pushed again; returns whether anything differed.
    fn finish(self) -> bool {
        let changed = self.changed || self.kept.len() != self.len;
        self.kept.truncate(self.len);
        changed
    }
}

/// Synchronizes the placement of every drawable entry's node that is not a [`MeshEntry`], and of
/// every skeleton joint, in flat per-slice loops.
fn sync_other_placements(kept: &mut Vec<(NodeId, Mat4, bool)>, scene: &Scene) -> bool {
    let mut sync = PlacementSync::new(kept, scene);
    for e in scene.skinned_meshes() {
        sync.push(e.node);
    }
    for s in scene.skinned_meshes() {
        for &joint in &s.skeleton.joints {
            sync.push(joint);
        }
    }
    for e in scene.vat_meshes() {
        sync.push(e.node);
    }
    #[cfg(feature = "meshlets")]
    for e in scene.meshlet_meshes() {
        sync.push(e.node);
    }
    for e in scene.lods() {
        sync.push(e.node);
    }
    for e in scene.sprites() {
        sync.push(e.node);
    }
    for e in scene.lines() {
        sync.push(e.node);
    }
    for e in scene.points() {
        sync.push(e.node);
    }
    for e in scene.instanced_meshes() {
        sync.push(e.node);
    }
    for e in scene.batched_meshes() {
        sync.push(e.node);
    }
    for e in scene.reflectors() {
        sync.push(e.node);
    }
    for e in scene.waters() {
        sync.push(e.node);
    }
    for e in scene.decals() {
        sync.push(e.node);
    }
    for e in scene.vfx_emitters() {
        sync.push(e.node);
    }
    for e in scene.impostors() {
        sync.push(e.node);
    }
    sync.finish()
}

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use relic_core::{
        BoxGeometry, InstancedMesh, LineSegments, Mesh, Points, PointsMaterial, Sprite,
        StandardMaterial, Texture2D, Water, WaterCourse, WaterSection,
    };

    use super::*;

    /// Each edit is a change once, and the frame after it is not.
    #[test]
    fn every_kind_of_edit_is_a_change_and_an_unchanged_frame_is_not() {
        let mut scene = Scene::new();
        let cube = scene.add_mesh(Mesh::new(
            BoxGeometry::new(1.0, 1.0, 1.0),
            StandardMaterial::default(),
        ));
        let segment = [[Vec3::ZERO, Vec3::X]];
        let wire = scene.add_lines(LineSegments::new(&segment, [1.0; 4]));
        let cloud = scene.add_points(Points::new(vec![Vec3::Y], PointsMaterial::default()));
        let tex = scene.add_texture(Texture2D::checkerboard(8, 2, 0xffffff, 0x000000));
        let probe = scene.add_cube_camera(relic_core::CubeCamera::new(Vec3::Y));
        let pool = scene.add_water(Water::new(1.0, 1.0));
        let crowd = scene.add_instanced_mesh(InstancedMesh::new(
            BoxGeometry::new(1.0, 1.0, 1.0),
            StandardMaterial::default(),
            2,
        ));
        let mut watch = ContentWatch::default();
        assert!(!watch.observe(&scene), "first frame");
        assert!(!watch.observe(&scene), "nothing changed");
        type Edit = Box<dyn Fn(&mut Scene)>;
        let mut edits: Vec<(&str, Edit)> = vec![
            (
                "roughness",
                Box::new(move |s| {
                    if let Some(m) = s.material_mut(cube) {
                        m.roughness = 0.9;
                    }
                }),
            ),
            (
                "placement",
                Box::new(move |s| {
                    if let Some(t) = s.transform_mut(cube) {
                        t.position.x += 1.0;
                    }
                }),
            ),
            (
                "hidden",
                Box::new(move |s| {
                    s.set_visible(cube, false);
                }),
            ),
            (
                "line vertices",
                Box::new(move |s| {
                    if let Some(l) = s.lines_mut(wire) {
                        l.vertices[0].pos[0] = 0.5;
                    }
                }),
            ),
            (
                "point material",
                Box::new(move |s| {
                    if let Some(p) = s.points_mut(cloud) {
                        p.material.size *= 2.0;
                    }
                }),
            ),
            (
                "texture",
                Box::new(move |s| {
                    s.replace_texture(tex, Texture2D::checkerboard(8, 4, 0xff0000, 0x000000));
                }),
            ),
            (
                "sprite added",
                Box::new(|s| {
                    s.add_sprite(Sprite::new(glam::Vec2::ONE, [1.0; 4]));
                }),
            ),
            (
                "instanced added",
                Box::new(|s| {
                    s.add_instanced_mesh(InstancedMesh::new(
                        BoxGeometry::new(1.0, 1.0, 1.0),
                        StandardMaterial::default(),
                        2,
                    ));
                }),
            ),
            (
                "render order",
                Box::new(move |s| {
                    if let Some(m) = s.instanced_mesh_mut(crowd) {
                        m.render_order = -1;
                    }
                }),
            ),
            (
                "water's own clock",
                Box::new(move |s| {
                    if let Some(w) = s.water_mut(pool) {
                        w.surface.clock = Some(3.0);
                    }
                }),
            ),
            (
                "how much history water drops",
                Box::new(move |s| {
                    if let Some(w) = s.water_mut(pool) {
                        w.surface.taa_reactivity = 0.0;
                    }
                }),
            ),
            (
                "water's course",
                Box::new(move |s| {
                    if let Some(w) = s.water_mut(pool) {
                        let course = WaterCourse::new([0.0, 1.0].map(|along| WaterSection {
                            middle: Vec3::Z * along,
                            right: Vec3::NEG_X,
                            along,
                        }));
                        w.course = Some(Arc::new(course));
                    }
                }),
            ),
            ("outline", Box::new(move |s| s.set_outlined_nodes([cube]))),
            (
                "environment probe",
                Box::new(move |s| {
                    if let Some(m) = s.mesh_mut(cube) {
                        m.env_probe = Some(probe);
                    }
                }),
            ),
            (
                "custom shader",
                Box::new(move |s| {
                    if let Some(m) = s.mesh_mut(cube) {
                        m.shader = Some(relic_core::ShaderMaterial::new("// custom"));
                    }
                }),
            ),
            (
                "removed",
                Box::new(move |s| {
                    s.remove_node(cube);
                }),
            ),
        ];
        #[cfg(feature = "wide-lines")]
        edits.insert(
            0,
            (
                "line glow",
                Box::new(move |s| {
                    if let Some(l) = s.lines_mut(wire) {
                        l.glow = Some(relic_core::LineGlow::default());
                    }
                }),
            ),
        );
        for (name, edit) in edits.drain(..) {
            edit(&mut scene);
            assert!(watch.observe(&scene), "{name}");
            assert!(!watch.observe(&scene), "{name}: then still");
        }
    }

    #[test]
    fn entries_that_animate_every_frame_are_kept_without_allocating() {
        let mut scene = Scene::new();
        let mesh = scene.add_mesh(Mesh::new(
            BoxGeometry::new(1.0, 1.0, 1.0),
            StandardMaterial::default(),
        ));
        let ring = |t: f32| {
            let points = (0..32).map(|k| Vec3::new(k as f32, t, 0.0)).collect();
            RibbonCurve::polyline(points, true, 0.05 + 0.01 * t, [1.0; 3], 1.0)
        };
        let mut watch = ContentWatch::default();
        let mut buffers = None;
        for frame in 0..4 {
            let t = frame as f32;
            if let Some(entry) = scene.mesh_mut(mesh) {
                entry.morph_weights = vec![t, t];
            }
            scene.clear_ribbons();
            scene.add_ribbon(ring(t));
            assert_eq!(watch.observe(&scene), frame > 0, "frame {frame}");
            let RibbonCurve::Polyline { points, .. } = &watch.ribbons[0] else {
                panic!("a polyline is kept");
            };
            let now = (watch.meshes[0].morph_weights.as_ptr(), points.as_ptr());
            assert_eq!(
                *buffers.get_or_insert(now),
                now,
                "frame {frame} reallocated"
            );
        }
        assert!(
            !watch.observe(&scene),
            "the kept copies equal the last animated frame"
        );
    }
}
