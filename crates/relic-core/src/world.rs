//! High-level Three.js-style [`Scene`], [`Group`], [`Mesh`], and [`RibbonCurve`] containers
//! built on [`SceneGraph`].

use glam::{Mat4, Quat, Vec3};

use crate::camera::{Camera, Ray};
use crate::color::{hex_rgb, srgb_to_linear};
use crate::geometry::Geometry;
use crate::material::{AmbientLight, DirectionalLight, Fog, StandardMaterial};
use crate::raycast::{Aabb, Collider, RayHit, Raycaster};
use crate::scene::{NodeId, SceneGraph, Transform};

/// Handle to a transform group node in a [`Scene`] (alias for [`NodeId`]).
pub type Group = NodeId;

/// A renderable 3D object combining [`Geometry`], [`StandardMaterial`], and local [`Transform`].
#[derive(Clone, Debug, PartialEq)]
pub struct Mesh {
    /// Optional debug label.
    pub name: String,
    /// Local geometry.
    pub geometry: Geometry,
    /// Surface material.
    pub material: StandardMaterial,
    /// Transform relative to parent group (or world root).
    pub transform: Transform,
    /// Whether this mesh participates in [`Scene::pick`] raycasting.
    pub pickable: bool,
}

impl Mesh {
    /// Creates a mesh at [`Transform::IDENTITY`].
    pub fn new(geometry: Geometry, material: StandardMaterial) -> Self {
        Self {
            name: String::from("mesh"),
            geometry,
            material,
            transform: Transform::IDENTITY,
            pickable: true,
        }
    }

    /// Sets the debug name.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Replaces the local transform.
    #[must_use]
    pub fn with_transform(mut self, transform: Transform) -> Self {
        self.transform = transform;
        self
    }

    /// Sets local position.
    #[must_use]
    pub fn with_position(mut self, position: Vec3) -> Self {
        self.transform.position = position;
        self
    }

    /// Sets local `(x, y, z)` position.
    #[must_use]
    pub fn with_xyz(mut self, x: f32, y: f32, z: f32) -> Self {
        self.transform.position = Vec3::new(x, y, z);
        self
    }

    /// Sets local rotation.
    #[must_use]
    pub fn with_rotation(mut self, rotation: Quat) -> Self {
        self.transform.rotation = rotation;
        self
    }

    /// Sets local non-uniform scale.
    #[must_use]
    pub fn with_scale(mut self, scale: Vec3) -> Self {
        self.transform.scale = scale;
        self
    }

    /// Sets local uniform scale across all three axes.
    #[must_use]
    pub fn with_uniform_scale(mut self, s: f32) -> Self {
        self.transform.scale = Vec3::splat(s);
        self
    }

    /// Controls whether [`Scene::pick`] tests this mesh.
    #[must_use]
    pub fn with_pickable(mut self, pickable: bool) -> Self {
        self.pickable = pickable;
        self
    }
}

/// A glowing 3D curve rendered by `relic-render`'s `RibbonPass`.
#[derive(Clone, Debug, PartialEq)]
pub enum RibbonCurve {
    /// Quadratic Bézier curve `p0 → ctrl → p1`.
    Bezier {
        /// Start point.
        p0: Vec3,
        /// Control point.
        ctrl: Vec3,
        /// End point.
        p1: Vec3,
        /// World-space ribbon width.
        width: f32,
        /// **Linear** RGBA color.
        color: [f32; 4],
        /// Subdivision segments.
        segments: u32,
    },
    /// Open or closed 3D polyline.
    Polyline {
        /// Polyline vertices.
        points: Vec<Vec3>,
        /// Connect the final vertex back to the first.
        closed: bool,
        /// World-space ribbon width.
        width: f32,
        /// **Linear** RGBA color.
        color: [f32; 4],
    },
}

impl RibbonCurve {
    /// A quadratic Bézier curve with **linear** RGB color and `alpha`.
    pub fn bezier(
        p0: Vec3,
        ctrl: Vec3,
        p1: Vec3,
        width: f32,
        linear_rgb: [f32; 3],
        alpha: f32,
        segments: u32,
    ) -> Self {
        Self::Bezier {
            p0,
            ctrl,
            p1,
            width,
            color: [linear_rgb[0], linear_rgb[1], linear_rgb[2], alpha],
            segments,
        }
    }

    /// A quadratic Bézier curve from an sRGB `0xRRGGBB` hex color and `alpha`.
    pub fn bezier_hex(
        p0: Vec3,
        ctrl: Vec3,
        p1: Vec3,
        width: f32,
        hex_srgb: u32,
        alpha: f32,
        segments: u32,
    ) -> Self {
        Self::bezier(
            p0,
            ctrl,
            p1,
            width,
            srgb_to_linear(hex_rgb(hex_srgb)),
            alpha,
            segments,
        )
    }

    /// A 3D polyline or closed loop with **linear** RGB color and `alpha`.
    pub fn polyline(
        points: Vec<Vec3>,
        closed: bool,
        width: f32,
        linear_rgb: [f32; 3],
        alpha: f32,
    ) -> Self {
        Self::Polyline {
            points,
            closed,
            width,
            color: [linear_rgb[0], linear_rgb[1], linear_rgb[2], alpha],
        }
    }

    /// A 3D polyline or closed loop from an sRGB `0xRRGGBB` hex color and `alpha`.
    pub fn polyline_hex(
        points: Vec<Vec3>,
        closed: bool,
        width: f32,
        hex_srgb: u32,
        alpha: f32,
    ) -> Self {
        Self::polyline(
            points,
            closed,
            width,
            srgb_to_linear(hex_rgb(hex_srgb)),
            alpha,
        )
    }
}

/// Stored mesh attachment for a node in [`Scene`].
#[derive(Clone, Debug, PartialEq)]
pub struct MeshEntry {
    /// Owning scene-graph node.
    pub node: NodeId,
    /// Geometry.
    pub geometry: Geometry,
    /// Surface material.
    pub material: StandardMaterial,
    /// Whether [`Scene::pick`] includes this mesh.
    pub pickable: bool,
}

/// A Three.js-style 3D scene: hierarchical [`SceneGraph`], [`Mesh`] attachments, [`RibbonCurve`]s,
/// background color, [`AmbientLight`], [`DirectionalLight`], and optional [`Fog`].
#[derive(Clone, Debug)]
pub struct Scene {
    graph: SceneGraph,
    meshes: Vec<MeshEntry>,
    ribbons: Vec<RibbonCurve>,
    /// **Linear** RGB background clear color.
    pub background: [f32; 3],
    /// Ambient fill light.
    pub ambient_light: AmbientLight,
    /// Primary directional key light.
    pub directional_light: DirectionalLight,
    /// Optional distance fog.
    pub fog: Option<Fog>,
    /// Studio specular / environment reflection multiplier (`1.0` = default).
    pub environment_intensity: f32,
    /// Edge bevel highlight on box geometries (`0.0` disables; default `0.14`).
    pub box_bevel: f32,
    /// Animation time in seconds passed to animated shaders (such as ribbon pulses).
    pub time: f32,
}

impl Default for Scene {
    fn default() -> Self {
        Self::new()
    }
}

impl Scene {
    /// Creates an empty scene with dark studio background (`0x07080b`) and balanced studio lights.
    pub fn new() -> Self {
        Self {
            graph: SceneGraph::new(),
            meshes: Vec::new(),
            ribbons: Vec::new(),
            background: srgb_to_linear(hex_rgb(0x07080b)),
            ambient_light: AmbientLight::default(),
            directional_light: DirectionalLight::default(),
            fog: None,
            environment_intensity: 1.0,
            box_bevel: 0.14,
            time: 0.0,
        }
    }

    /// Sets the background clear color from an sRGB `0xRRGGBB` hex literal.
    #[must_use]
    pub fn with_background(mut self, hex_srgb: u32) -> Self {
        self.background = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Sets the ambient light.
    #[must_use]
    pub fn with_ambient_light(mut self, light: AmbientLight) -> Self {
        self.ambient_light = light;
        self
    }

    /// Sets the directional key light.
    #[must_use]
    pub fn with_directional_light(mut self, light: DirectionalLight) -> Self {
        self.directional_light = light;
        self
    }

    /// Enables linear distance fog.
    #[must_use]
    pub fn with_fog(mut self, fog: Fog) -> Self {
        self.fog = Some(fog);
        self
    }

    /// Sets studio environment specular / reflection intensity (`1.0` = default).
    #[must_use]
    pub fn with_environment_intensity(mut self, intensity: f32) -> Self {
        self.environment_intensity = intensity.max(0.0);
        self
    }

    /// Sets box-edge bevel strength (`0.0..=0.4`).
    #[must_use]
    pub fn with_box_bevel(mut self, bevel: f32) -> Self {
        self.box_bevel = bevel.max(0.0);
        self
    }

    /// Underlying [`SceneGraph`].
    pub fn graph(&self) -> &SceneGraph {
        &self.graph
    }

    /// Mutable access to the underlying [`SceneGraph`].
    pub fn graph_mut(&mut self) -> &mut SceneGraph {
        &mut self.graph
    }

    /// Adds a root transform group.
    pub fn add_group(&mut self, name: impl Into<String>, transform: Transform) -> Group {
        self.graph.add_root(name, transform)
    }

    /// Adds a child transform group under `parent`.
    pub fn add_group_to(
        &mut self,
        parent: Group,
        name: impl Into<String>,
        transform: Transform,
    ) -> Group {
        self.graph.add_child(parent, name, transform)
    }

    /// Three.js-style alias for [`Self::add_mesh`]: adds a root [`Mesh`] and returns its [`NodeId`].
    #[inline]
    pub fn add(&mut self, mesh: Mesh) -> NodeId {
        self.add_mesh(mesh)
    }

    /// Adds a root [`Mesh`] and returns its [`NodeId`].
    pub fn add_mesh(&mut self, mesh: Mesh) -> NodeId {
        let node = self.graph.add_root(mesh.name, mesh.transform);
        self.meshes.push(MeshEntry {
            node,
            geometry: mesh.geometry,
            material: mesh.material,
            pickable: mesh.pickable,
        });
        node
    }

    /// Adds a [`Mesh`] as a child of `parent` and returns its [`NodeId`].
    pub fn add_mesh_to(&mut self, parent: Group, mesh: Mesh) -> NodeId {
        let node = self.graph.add_child(parent, mesh.name, mesh.transform);
        self.meshes.push(MeshEntry {
            node,
            geometry: mesh.geometry,
            material: mesh.material,
            pickable: mesh.pickable,
        });
        node
    }

    /// Adds a 3D [`RibbonCurve`].
    pub fn add_ribbon(&mut self, ribbon: RibbonCurve) {
        self.ribbons.push(ribbon);
    }

    /// Removes all [`RibbonCurve`]s (preserving capacity for per-frame dynamic curves).
    pub fn clear_ribbons(&mut self) {
        self.ribbons.clear();
    }

    /// Registered meshes.
    pub fn meshes(&self) -> &[MeshEntry] {
        &self.meshes
    }

    /// Registered ribbons.
    pub fn ribbons(&self) -> &[RibbonCurve] {
        &self.ribbons
    }

    /// Mutates a node's local [`Transform`].
    pub fn transform_mut(&mut self, id: NodeId) -> Option<&mut Transform> {
        self.graph.transform_mut(id)
    }

    /// Sets `id`'s local visibility flag (hiding or showing its whole subtree).
    pub fn set_visible(&mut self, id: NodeId, visible: bool) -> bool {
        self.graph.set_visible(id, visible)
    }

    /// Mutates the [`StandardMaterial`] of the mesh attached to `id`.
    pub fn material_mut(&mut self, id: NodeId) -> Option<&mut StandardMaterial> {
        self.meshes
            .iter_mut()
            .find(|m| m.node == id)
            .map(|m| &mut m.material)
    }

    /// Composed world matrix of `id`.
    pub fn world_matrix(&self, id: NodeId) -> Mat4 {
        self.graph.world_matrix(id)
    }

    /// Composed world-space origin of `id` ([`Vec3::ZERO`] for an unknown id).
    pub fn world_position(&self, id: NodeId) -> Vec3 {
        self.graph.world_position(id)
    }

    /// Builds a world-space [`Raycaster`] over every visible, pickable mesh in the scene
    /// (`Sphere` uses exact sphere bounds; `Box`, `Plane`, and `Custom` project local AABBs in
    /// `O(1)` / zero heap allocations per mesh).
    pub fn raycaster(&self) -> Raycaster<NodeId> {
        let worlds = self.graph.world_matrices();
        let mut caster = Raycaster::new();
        for entry in &self.meshes {
            if !entry.pickable || !self.graph.world_visible(entry.node) {
                continue;
            }
            let world = worlds
                .get(entry.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let (scale, rot, pos) = world.to_scale_rotation_translation();
            match &entry.geometry {
                Geometry::Sphere { radius, .. } => {
                    let r = (*radius) * scale.abs().max_element();
                    caster.push(Collider::sphere(entry.node, pos, r));
                }
                Geometry::Box(size) => {
                    let local = Aabb::from_center_half(Vec3::ZERO, size.abs() * 0.5);
                    caster.push(Collider::aabb(
                        entry.node,
                        transformed_aabb(local, pos, rot, scale),
                    ));
                }
                Geometry::Plane(ext) => {
                    let local = Aabb::from_center_half(
                        Vec3::ZERO,
                        Vec3::new(ext.x.abs() * 0.5, 0.0, ext.y.abs() * 0.5),
                    );
                    caster.push(Collider::aabb(
                        entry.node,
                        transformed_aabb(local, pos, rot, scale),
                    ));
                }
                Geometry::Custom(mesh_arc) => {
                    if let Some(local) = mesh_arc.local_aabb() {
                        caster.push(Collider::aabb(
                            entry.node,
                            transformed_aabb(local, pos, rot, scale),
                        ));
                    }
                }
            }
        }
        caster
    }

    /// Raycasts every visible, pickable mesh in the scene and returns the nearest [`RayHit`].
    pub fn pick(&self, ray: &Ray) -> Option<RayHit<NodeId>> {
        self.raycaster().cast(ray)
    }

    /// One-liner screen-space raycast: unprojects `(sx, sy)` inside a `(width, height)` viewport
    /// through `camera` and returns the nearest visible, pickable [`RayHit`].
    pub fn pick_screen(
        &self,
        camera: &Camera,
        sx: f32,
        sy: f32,
        width: f32,
        height: f32,
    ) -> Option<RayHit<NodeId>> {
        self.pick(&camera.screen_ray(sx, sy, width, height))
    }
}

/// Projects a local-space [`Aabb`] through `(world_pos, world_rot, world_scale)` into a
/// conservative world-space [`Aabb`] (`sum |R_ij| * half_j`) with zero allocations.
fn transformed_aabb(local: Aabb, world_pos: Vec3, world_rot: Quat, world_scale: Vec3) -> Aabb {
    let center = world_pos + world_rot * (local.center() * world_scale);
    let half = (local.half_extents() * world_scale).abs();
    let basis = glam::Mat3::from_quat(world_rot);
    let world_half = Vec3::new(
        basis.x_axis.x.abs() * half.x
            + basis.y_axis.x.abs() * half.y
            + basis.z_axis.x.abs() * half.z,
        basis.x_axis.y.abs() * half.x
            + basis.y_axis.y.abs() * half.y
            + basis.z_axis.y.abs() * half.z,
        basis.x_axis.z.abs() * half.x
            + basis.y_axis.z.abs() * half.y
            + basis.z_axis.z.abs() * half.z,
    );
    Aabb::from_center_half(center, world_half)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::PerspectiveCamera;
    use crate::geometry::{BoxGeometry, SphereGeometry};

    #[test]
    fn scene_hierarchy_picks_transformed_child_mesh() {
        let mut scene = Scene::new().with_background(0x07080b);
        let group = scene.add_group("pedestal", Transform::from_xyz(2.0, 1.0, 0.0));
        let sphere_id = scene.add_mesh_to(
            group,
            Mesh::new(SphereGeometry::new(0.6, 24), StandardMaterial::gold())
                .with_xyz(0.0, 1.5, 0.0),
        );
        let _plinth_id = scene.add_mesh_to(
            group,
            Mesh::new(
                BoxGeometry::new(1.2, 0.4, 1.2),
                StandardMaterial::obsidian(),
            ),
        );

        let sphere_world = scene.world_position(sphere_id);
        assert!(sphere_world.distance(Vec3::new(2.0, 2.5, 0.0)) < 1e-5);

        let cam = PerspectiveCamera::new(0.6, 16.0 / 9.0, 0.1, 100.0)
            .look_at(Vec3::new(2.0, 2.5, 8.0), sphere_world);
        assert_eq!(
            scene
                .pick_screen(&cam, 640.0, 360.0, 1280.0, 720.0)
                .map(|h| h.tag),
            Some(sphere_id)
        );
    }

    #[test]
    fn custom_mesh_picking_visibility_and_hex_builders_work_without_cloning() {
        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_environment_intensity(1.5);
        assert!((scene.environment_intensity - 1.5).abs() < 1e-6);

        let custom = Geometry::custom(crate::geometry::box_mesh(Vec3::ONE));
        let ingot = scene.add(
            Mesh::new(custom, StandardMaterial::metal_hex(0xffcb52, 0.08))
                .with_xyz(-1.5, 0.5, 0.0)
                .with_uniform_scale(0.8)
                .with_rotation(Quat::from_rotation_y(0.4)),
        );
        scene.add_ribbon(RibbonCurve::bezier_hex(
            Vec3::ZERO,
            Vec3::Y,
            Vec3::X,
            0.05,
            0xf4c75c,
            0.8,
            12,
        ));

        let target = scene.world_position(ingot);
        let cam =
            PerspectiveCamera::new(0.6, 1.5, 0.1, 50.0).look_at(Vec3::new(-1.5, 0.5, 5.0), target);
        assert_eq!(
            scene
                .pick_screen(&cam, 450.0, 300.0, 900.0, 600.0)
                .map(|h| h.tag),
            Some(ingot)
        );

        assert!(scene.set_visible(ingot, false));
        assert!(
            scene
                .pick_screen(&cam, 450.0, 300.0, 900.0, 600.0)
                .is_none()
        );
    }
}
