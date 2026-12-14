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
//! version. The comparison is independent of the camera, so it costs `O(entries)`, never
//! `O(vertices)`, and nothing at all while TAA is off. A still scene copies nothing.

use std::sync::Arc;

use glam::Mat4;
use relic_core::{
    BlendMode, Camera, CubeCamera, CubeCameraId, Geometry, LodEntry, MeshEntry, NodeId,
    PointsMaterial, RefreshPolicy, RenderTargetId, Scene, SkinnedMeshEntry, StandardMaterial,
    VatMeshEntry, VatSource,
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

fn same_geometry(a: &Geometry, b: &Geometry) -> bool {
    match (a, b) {
        (Geometry::Custom(a), Geometry::Custom(b)) => Arc::ptr_eq(a, b),
        (Geometry::Custom(_), _) | (_, Geometry::Custom(_)) => false,
        _ => a == b,
    }
}

fn same_mesh(a: &MeshEntry, b: &MeshEntry) -> bool {
    // Only crate-private caches derived from these fields are left out.
    let MeshEntry {
        node,
        geometry,
        material,
        shader,
        morph_targets,
        morph_weights,
        morph_generation,
        pickable,
        cast_shadow,
        receive_shadow,
        frustum_culled,
        env_probe,
        lightmap,
        ..
    } = a;
    *node == b.node
        && same_geometry(geometry, &b.geometry)
        && *material == b.material
        && *shader == b.shader
        && Arc::ptr_eq(morph_targets, &b.morph_targets)
        && *morph_weights == b.morph_weights
        && *morph_generation == b.morph_generation
        && [*pickable, *cast_shadow, *receive_shadow, *frustum_culled]
            == [
                b.pickable,
                b.cast_shadow,
                b.receive_shadow,
                b.frustum_culled,
            ]
        && *env_probe == b.env_probe
        && *lightmap == b.lightmap
}

fn same_skinned(a: &SkinnedMeshEntry, b: &SkinnedMeshEntry) -> bool {
    let SkinnedMeshEntry {
        node,
        base_mesh,
        joints,
        weights,
        morph_targets,
        morph_weights,
        morph_generation,
        skeleton,
        material,
        cast_shadow,
        receive_shadow,
        pickable,
        frustum_culled,
        lightmap,
        ..
    } = a;
    *node == b.node
        && Arc::ptr_eq(base_mesh, &b.base_mesh)
        && Arc::ptr_eq(joints, &b.joints)
        && Arc::ptr_eq(weights, &b.weights)
        && Arc::ptr_eq(morph_targets, &b.morph_targets)
        && *morph_weights == b.morph_weights
        && *morph_generation == b.morph_generation
        && *skeleton == b.skeleton
        && *material == b.material
        && [*pickable, *cast_shadow, *receive_shadow, *frustum_culled]
            == [
                b.pickable,
                b.cast_shadow,
                b.receive_shadow,
                b.frustum_culled,
            ]
        && *lightmap == b.lightmap
}

fn same_vat_source(a: &VatSource, b: &VatSource) -> bool {
    match (a, b) {
        (
            VatSource::Video {
                video,
                time,
                frequency_cutoff,
            },
            VatSource::Video {
                video: other,
                time: other_time,
                frequency_cutoff: other_cutoff,
            },
        ) => {
            Arc::ptr_eq(video, other)
                && time.to_bits() == other_time.to_bits()
                && frequency_cutoff.to_bits() == other_cutoff.to_bits()
        }
        (VatSource::Texture { .. }, VatSource::Texture { .. }) => a == b,
        _ => false,
    }
}

fn same_vat(a: &VatMeshEntry, b: &VatMeshEntry) -> bool {
    let VatMeshEntry {
        node,
        source,
        subdivision,
        material,
        double_sided,
        pickable,
        cast_shadow,
        receive_shadow,
        frustum_culled,
        outlined,
        lightmap,
        lightmap_uvs,
        ..
    } = a;
    *node == b.node
        && same_vat_source(source, &b.source)
        && *subdivision == b.subdivision
        && *material == b.material
        && [
            *double_sided,
            *pickable,
            *cast_shadow,
            *receive_shadow,
            *frustum_culled,
            *outlined,
        ] == [
            b.double_sided,
            b.pickable,
            b.cast_shadow,
            b.receive_shadow,
            b.frustum_culled,
            b.outlined,
        ]
        && *lightmap == b.lightmap
        && Arc::ptr_eq(lightmap_uvs, &b.lightmap_uvs)
}

fn same_lod(a: &LodEntry, b: &LodEntry) -> bool {
    let LodEntry {
        node,
        levels,
        material,
        hysteresis,
        cast_shadow,
        receive_shadow,
        pickable,
        frustum_culled,
        ..
    } = a;
    *node == b.node
        && levels.len() == b.levels.len()
        && levels.iter().zip(&b.levels).all(|(a, b)| {
            a.min_distance.to_bits() == b.min_distance.to_bits()
                && same_geometry(&a.geometry, &b.geometry)
        })
        && *material == b.material
        && hysteresis.to_bits() == b.hysteresis.to_bits()
        && [*pickable, *cast_shadow, *receive_shadow, *frustum_culled]
            == [
                b.pickable,
                b.cast_shadow,
                b.receive_shadow,
                b.frustum_culled,
            ]
}

/// Settings of an `InstancedMesh` or one geometry of a `BatchedMesh`; its instance data counts
/// by `version`.
#[derive(Clone, Debug, PartialEq)]
struct InstancesKey {
    node: NodeId,
    version: u64,
    geometry: Option<GeometryIdentity>,
    material: StandardMaterial,
    flags: [bool; 4],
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

/// Keeps `kept` equal to `current`, cloning only the entries that differ; returns whether any
/// did.
fn sync_entries<T: Clone>(kept: &mut Vec<T>, current: &[T], same: fn(&T, &T) -> bool) -> bool {
    let mut changed = kept.len() != current.len();
    kept.truncate(current.len());
    for (i, entry) in current.iter().enumerate() {
        match kept.get_mut(i) {
            Some(old) if same(old, entry) => {}
            Some(old) => {
                *old = entry.clone();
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
    skinned: Vec<SkinnedMeshEntry>,
    vats: Vec<VatMeshEntry>,
    lods: Vec<LodEntry>,
    sprites: Vec<relic_core::SpriteEntry>,
    reflectors: Vec<relic_core::ReflectorEntry>,
    waters: Vec<relic_core::WaterEntry>,
    ribbons: Vec<relic_core::RibbonCurve>,
    lines: Vec<(NodeId, BlendMode, bool)>,
    points: Vec<(NodeId, PointsMaterial)>,
    instances: Vec<InstancesKey>,
    targets: Vec<TargetKey>,
    cube_cameras: Vec<(CubeCameraId, CubeCamera)>,
    textures: Vec<u64>,
    outlined: Vec<NodeId>,
    primitives: u64,
    placements: Vec<(NodeId, Mat4, bool)>,
}

impl ContentWatch {
    /// Compares `scene` with the last observed frame and keeps it; whether anything differed.
    /// The first frame after TAA was turned on reports no change.
    pub(super) fn observe(&mut self, scene: &Scene) -> bool {
        self.observed += 1;
        let mut changed = false;
        changed |= sync_entries(&mut self.meshes, scene.meshes(), same_mesh);
        changed |= sync_entries(&mut self.skinned, scene.skinned_meshes(), same_skinned);
        changed |= sync_entries(&mut self.vats, scene.vat_meshes(), same_vat);
        changed |= sync_entries(&mut self.lods, scene.lods(), same_lod);
        changed |= sync_entries(&mut self.sprites, scene.sprites(), PartialEq::eq);
        changed |= sync_entries(&mut self.reflectors, scene.reflectors(), PartialEq::eq);
        changed |= sync_entries(&mut self.waters, scene.waters(), PartialEq::eq);
        changed |= sync_entries(&mut self.ribbons, scene.ribbons(), PartialEq::eq);
        changed |= sync_keys(
            &mut self.lines,
            scene
                .lines()
                .iter()
                .map(|l| (l.node, l.blend_mode, l.depth_write)),
        );
        changed |= sync_keys(
            &mut self.points,
            scene.points().iter().map(|p| (p.node, p.material)),
        );
        let instanced = scene.instanced_meshes().iter().map(|e| {
            let m = &e.mesh;
            InstancesKey {
                node: e.node,
                version: m.version(),
                geometry: Some(identity(m.geometry())),
                material: m.material,
                flags: [
                    m.pickable,
                    m.cast_shadow,
                    m.receive_shadow,
                    m.frustum_culled,
                ],
            }
        });
        let batched = scene.batched_meshes().iter().flat_map(|e| {
            let m = &e.mesh;
            (0..m.geometry_count() as u32)
                .filter_map(|id| m.part(id))
                .map(move |part| InstancesKey {
                    node: e.node,
                    version: part.version(),
                    geometry: Some(identity(part.geometry())),
                    material: m.material,
                    flags: [
                        m.pickable,
                        m.cast_shadow,
                        m.receive_shadow,
                        m.frustum_culled,
                    ],
                })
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
                .map(relic_core::Texture2D::content_id),
        );
        changed |= sync_keys(&mut self.outlined, scene.outlined_nodes().iter().copied());
        let primitives = scene.primitives_revision();
        changed |= std::mem::replace(&mut self.primitives, primitives) != primitives;
        changed |= sync_keys(&mut self.placements, placements(scene));
        let first = !std::mem::replace(&mut self.seen, true);
        changed && !first
    }

    /// Frames compared since TAA was turned on.
    #[cfg(test)]
    pub(super) fn observed(&self) -> u64 {
        self.observed
    }
}

/// The world placement and visibility of every drawable entry's node and every skeleton joint.
fn placements(scene: &Scene) -> impl Iterator<Item = (NodeId, Mat4, bool)> + '_ {
    let graph = scene.graph();
    let joints = scene
        .skinned_meshes()
        .iter()
        .flat_map(|s| s.skeleton.joints.iter().copied());
    scene
        .meshes()
        .iter()
        .map(|e| e.node)
        .chain(scene.skinned_meshes().iter().map(|e| e.node))
        .chain(joints)
        .chain(scene.vat_meshes().iter().map(|e| e.node))
        .chain(scene.lods().iter().map(|e| e.node))
        .chain(scene.sprites().iter().map(|e| e.node))
        .chain(scene.lines().iter().map(|e| e.node))
        .chain(scene.points().iter().map(|e| e.node))
        .chain(scene.instanced_meshes().iter().map(|e| e.node))
        .chain(scene.batched_meshes().iter().map(|e| e.node))
        .chain(scene.reflectors().iter().map(|e| e.node))
        .chain(scene.waters().iter().map(|e| e.node))
        .map(move |node| (node, graph.world_matrix(node), graph.world_visible(node)))
}

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use relic_core::{
        BoxGeometry, InstancedMesh, LineSegments, Mesh, Points, Sprite, StandardMaterial, Texture2D,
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
            ("outline", Box::new(move |s| s.set_outlined_nodes([cube]))),
            (
                "removed",
                Box::new(move |s| {
                    s.remove_node(cube);
                }),
            ),
        ];
        for (name, edit) in edits.drain(..) {
            edit(&mut scene);
            assert!(watch.observe(&scene), "{name}");
            assert!(!watch.observe(&scene), "{name}: then still");
        }
    }

    #[test]
    fn shared_buffers_count_by_identity_and_shapes_by_value() {
        let data = Arc::new(relic_core::sphere_mesh(1.0, 6, 8));
        let shared = Geometry::from_shared(Arc::clone(&data));
        assert!(same_geometry(&shared, &Geometry::from_shared(data)));
        assert!(!same_geometry(
            &shared,
            &Geometry::custom(relic_core::sphere_mesh(1.0, 6, 8))
        ));
        let small = BoxGeometry::new(1.0, 1.0, 1.0);
        assert!(same_geometry(&small, &small.clone()));
        assert!(!same_geometry(&small, &BoxGeometry::new(2.0, 1.0, 1.0)));
    }
}
