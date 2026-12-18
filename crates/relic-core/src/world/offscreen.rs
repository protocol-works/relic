//! Offscreen views of a [`Scene`]: [`RenderTarget`]s, [`Reflector`]s and [`CubeCamera`]s, plus
//! the [`Mesh`] builders that use them.

use std::sync::atomic::{AtomicU64, Ordering};

use super::{Group, Mesh, Scene};
use crate::geometry::Geometry;
use crate::offscreen::{
    CubeCamera, CubeCameraId, Reflector, ReflectorEntry, RenderTarget, RenderTargetId,
    ShadowMaterial,
};
use crate::scene::NodeId;
use crate::texture::{Texture2D, TextureId};

static NEXT_REGISTRY_ID: AtomicU64 = AtomicU64::new(1);

/// Offscreen views registered in a [`Scene`]. Removed targets and cube cameras leave an empty
/// slot, so the handles of the others stay valid.
#[derive(Clone, Debug, Default)]
pub(crate) struct OffscreenViews {
    /// Identity of this registry (`0` while it has never held a target or cube camera).
    id: u64,
    targets: Vec<Option<(RenderTarget, TextureId)>>,
    pub(crate) reflectors: Vec<ReflectorEntry>,
    /// Water surfaces: like mirrors they are attached to a node and may reflect the scene.
    pub(crate) waters: Vec<crate::water::WaterEntry>,
    /// Bounded queue of `(sequence, scene_time, impulse)` entries for 2D shallow-water ripples.
    #[cfg(feature = "water-ripples")]
    pub(crate) water_ripples: Vec<(u64, f32, crate::water::WaterRippleImpulse)>,
    /// Monotonic sequence counter for [`Self::water_ripples`].
    #[cfg(feature = "water-ripples")]
    pub(crate) next_water_ripple_seq: u64,
    cube_cameras: Vec<Option<CubeCamera>>,
}

impl OffscreenViews {
    fn ensure_id(&mut self) {
        if self.id == 0 {
            self.id = NEXT_REGISTRY_ID.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Drops every view. Handles restart from zero, so the registry takes a new identity and a
    /// renderer does not mistake the next views for the old ones.
    pub(crate) fn clear(&mut self) {
        *self = Self::default();
    }

    fn cube_slot(&self, id: CubeCameraId) -> Option<&CubeCamera> {
        if id.registry != self.id {
            return None;
        }
        self.cube_cameras.get(id.index())?.as_ref()
    }

    fn target(&self, id: RenderTargetId) -> Option<&(RenderTarget, TextureId)> {
        self.targets
            .get(id.index())?
            .as_ref()
            .filter(|(_, texture)| *texture == id.texture)
    }
}

impl Mesh {
    /// A ground (or wall) that shows only the shadows cast onto it and is otherwise invisible.
    /// It casts no shadow itself and is skipped by [`Scene::pick`].
    pub fn shadow_catcher(geometry: Geometry, material: ShadowMaterial) -> Self {
        let mut mesh = Self::new(geometry, material.into()).with_name("shadow_catcher");
        mesh.cast_shadow = false;
        mesh.pickable = false;
        mesh
    }

    /// Lights this mesh from the reflection probe `probe` instead of the scene environment.
    ///
    /// Applies to meshes drawn with a [`crate::StandardMaterial`]; the mesh is left out of the
    /// probe's own capture.
    #[must_use]
    pub fn with_env_probe(mut self, probe: CubeCameraId) -> Self {
        self.env_probe = Some(probe);
        self
    }
}

impl Scene {
    /// Registers an offscreen [`RenderTarget`] and returns its handle. Put
    /// [`RenderTargetId::texture`] in a material map to show the view on a surface.
    ///
    /// Until a renderer has drawn the view, and inside the view itself (a target never shows
    /// its own image), the texture is a single black texel, like a screen that is switched off.
    pub fn add_render_target(&mut self, target: RenderTarget) -> RenderTargetId {
        let texture = self.add_texture(Texture2D::from_rgba8(1, 1, vec![0, 0, 0, 255]));
        self.offscreen.ensure_id();
        let index = self.offscreen.targets.len() as u32;
        self.offscreen.targets.push(Some((target, texture)));
        RenderTargetId { index, texture }
    }

    /// Unregisters the [`RenderTarget`] `id` and returns it, so a renderer stops drawing it and
    /// releases its GPU target. Its one-texel placeholder stays registered, like any other
    /// scene texture, so materials that still use it show black.
    pub fn remove_render_target(&mut self, id: RenderTargetId) -> Option<RenderTarget> {
        self.offscreen.target(id)?;
        let slot = self.offscreen.targets.get_mut(id.index())?;
        slot.take().map(|(target, _)| target)
    }

    /// The [`RenderTarget`] registered as `id`.
    pub fn render_target(&self, id: RenderTargetId) -> Option<&RenderTarget> {
        self.offscreen.target(id).map(|(t, _)| t)
    }

    /// Mutable access to the [`RenderTarget`] registered as `id`, e.g. to move its camera.
    pub fn render_target_mut(&mut self, id: RenderTargetId) -> Option<&mut RenderTarget> {
        self.offscreen.target(id)?;
        let slot = self.offscreen.targets.get_mut(id.index())?;
        slot.as_mut().map(|(t, _)| t)
    }

    /// Every registered [`RenderTarget`] with its handle, in registration order.
    pub fn render_targets(&self) -> impl Iterator<Item = (RenderTargetId, &RenderTarget)> {
        self.offscreen
            .targets
            .iter()
            .enumerate()
            .filter_map(|(index, slot)| {
                let (target, texture) = slot.as_ref()?;
                let id = RenderTargetId {
                    index: index as u32,
                    texture: *texture,
                };
                Some((id, target))
            })
    }

    /// Identity of this scene's set of render targets and cube cameras, for renderers that
    /// keep GPU state per view: `0` until the scene first registers one, then a value no other
    /// scene shares, except clones of this one. Removing views keeps it; [`Scene::clear`]
    /// resets it, so the views registered afterwards get a new one.
    pub fn offscreen_views_id(&self) -> u64 {
        self.offscreen.id
    }

    /// Adds a root planar [`Reflector`] mirror and returns its [`NodeId`].
    pub fn add_reflector(&mut self, reflector: Reflector) -> NodeId {
        self.push_reflector(None, reflector)
    }

    /// Adds a planar [`Reflector`] mirror as a child of `parent` and returns its [`NodeId`].
    pub fn add_reflector_to(&mut self, parent: Group, reflector: Reflector) -> NodeId {
        self.push_reflector(Some(parent), reflector)
    }

    fn push_reflector(&mut self, parent: Option<Group>, reflector: Reflector) -> NodeId {
        let node = match parent {
            Some(p) => self.graph.add_child(p, reflector.name, reflector.transform),
            None => self.graph.add_root(reflector.name, reflector.transform),
        };
        self.offscreen.reflectors.push(ReflectorEntry {
            node,
            size: reflector.size,
            color: reflector.color,
            reflectivity: reflector.reflectivity,
            roughness: reflector.roughness,
            resolution_scale: reflector.resolution_scale,
            clip_bias: reflector.clip_bias,
            ripple_strength: reflector.ripple_strength,
            ripple_scale: reflector.ripple_scale,
            ripple_speed: reflector.ripple_speed,
            max_draw_distance: reflector.max_draw_distance,
            cache_motion_threshold: reflector.cache_motion_threshold,
            redraw_interval: reflector.redraw_interval,
        });
        node
    }

    /// Registered planar mirrors.
    pub fn reflectors(&self) -> &[ReflectorEntry] {
        &self.offscreen.reflectors
    }

    /// Mutable access to the [`ReflectorEntry`] attached to `id`.
    pub fn reflector_mut(&mut self, id: NodeId) -> Option<&mut ReflectorEntry> {
        self.offscreen.reflectors.iter_mut().find(|r| r.node == id)
    }

    /// Registers a [`CubeCamera`] reflection probe and returns its handle for
    /// [`Mesh::with_env_probe`].
    pub fn add_cube_camera(&mut self, camera: CubeCamera) -> CubeCameraId {
        self.offscreen.ensure_id();
        let id = CubeCameraId {
            index: self.offscreen.cube_cameras.len() as u32,
            registry: self.offscreen.id,
        };
        self.offscreen.cube_cameras.push(Some(camera));
        id
    }

    /// Unregisters the [`CubeCamera`] `id` and returns it. Meshes still bound to it are lit by
    /// the scene environment again.
    pub fn remove_cube_camera(&mut self, id: CubeCameraId) -> Option<CubeCamera> {
        self.offscreen.cube_slot(id)?;
        self.offscreen.cube_cameras.get_mut(id.index())?.take()
    }

    /// The [`CubeCamera`] registered as `id`.
    pub fn cube_camera(&self, id: CubeCameraId) -> Option<&CubeCamera> {
        self.offscreen.cube_slot(id)
    }

    /// Mutable access to the [`CubeCamera`] registered as `id`, e.g. to move it or request a
    /// new capture.
    pub fn cube_camera_mut(&mut self, id: CubeCameraId) -> Option<&mut CubeCamera> {
        self.offscreen.cube_slot(id)?;
        self.offscreen.cube_cameras.get_mut(id.index())?.as_mut()
    }

    /// Every registered reflection probe with its handle, in registration order.
    pub fn cube_cameras(&self) -> impl Iterator<Item = (CubeCameraId, &CubeCamera)> {
        self.offscreen
            .cube_cameras
            .iter()
            .enumerate()
            .filter_map(|(index, slot)| {
                let id = CubeCameraId {
                    index: index as u32,
                    registry: self.offscreen.id,
                };
                Some((id, slot.as_ref()?))
            })
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use super::*;
    use crate::camera::PerspectiveCamera;
    use crate::geometry::PlaneGeometry;
    use crate::material::StandardMaterial;
    use crate::scene::Transform;

    #[test]
    fn a_render_target_is_addressable_as_a_material_texture() {
        let mut scene = Scene::new();
        let camera = PerspectiveCamera::new(0.8, 1.0, 0.1, 50.0);
        let id = scene.add_render_target(RenderTarget::new(320, 0, camera));
        assert_eq!(
            scene.render_target(id).map(|t| (t.width, t.height)),
            Some((320, 1))
        );
        assert!(
            scene.texture(id.texture()).is_some(),
            "CPU-side placeholder"
        );

        let material = StandardMaterial::default().with_emissive_map(id.into());
        assert_eq!(material.emissive_map, Some(id.texture()));

        let listed: Vec<_> = scene.render_targets().map(|(listed, _)| listed).collect();
        assert_eq!(listed, [id]);

        let before = scene.render_target(id).map(RenderTarget::revision);
        if let Some(target) = scene.render_target_mut(id) {
            target.request_refresh();
        }
        assert_ne!(scene.render_target(id).map(RenderTarget::revision), before);
    }

    #[test]
    fn removing_a_view_keeps_the_other_handles_valid() {
        let mut scene = Scene::new();
        assert_eq!(scene.offscreen_views_id(), 0);
        let camera = PerspectiveCamera::new(0.8, 1.0, 0.1, 50.0);
        let a = scene.add_render_target(RenderTarget::new(8, 8, camera));
        let b = scene.add_render_target(RenderTarget::new(16, 16, camera));
        let p = scene.add_cube_camera(CubeCamera::new(Vec3::X));
        let q = scene.add_cube_camera(CubeCamera::new(Vec3::Y));
        let identity = scene.offscreen_views_id();
        assert_ne!(identity, 0);
        assert_ne!(identity, Scene::new().offscreen_views_id());

        assert_eq!(scene.remove_render_target(a).map(|t| t.width), Some(8));
        assert!(scene.remove_render_target(a).is_none());
        assert!(scene.render_target(a).is_none() && scene.render_target_mut(a).is_none());
        assert_eq!(scene.render_target(b).map(|t| t.width), Some(16));
        let listed: Vec<_> = scene.render_targets().map(|(id, _)| id).collect();
        assert_eq!(listed, [b]);

        assert_eq!(
            scene.remove_cube_camera(p).map(|c| c.position),
            Some(Vec3::X)
        );
        assert!(scene.cube_camera(p).is_none());
        let listed: Vec<_> = scene.cube_cameras().map(|(id, _)| id).collect();
        assert_eq!(listed, [q]);
        assert_eq!(
            scene.offscreen_views_id(),
            identity,
            "removal keeps the identity"
        );
    }

    #[test]
    fn clearing_a_scene_drops_its_views_and_changes_its_identity() {
        let mut scene = Scene::new();
        let camera = PerspectiveCamera::new(0.8, 1.0, 0.1, 50.0);
        let old = scene.add_render_target(RenderTarget::new(8, 8, camera));
        let old_probe = scene.add_cube_camera(CubeCamera::new(Vec3::X));
        let identity = scene.offscreen_views_id();

        scene.clear();
        assert_eq!(scene.render_targets().count(), 0);
        assert_eq!(scene.cube_cameras().count(), 0);
        assert_eq!(scene.offscreen_views_id(), 0);

        // Handles restart from zero: the old ones must not reach the new views.
        let new = scene.add_render_target(RenderTarget::new(32, 32, camera));
        assert_eq!(new.index(), old.index());
        assert!(scene.render_target(old).is_none());
        let new_probe = scene.add_cube_camera(CubeCamera::new(Vec3::Y));
        assert_eq!(new_probe.index(), old_probe.index());
        assert!(scene.cube_camera(old_probe).is_none());
        assert!(scene.remove_cube_camera(old_probe).is_none());
        assert_eq!(
            scene.cube_camera(new_probe).map(|c| c.position),
            Some(Vec3::Y)
        );
        assert_ne!(scene.offscreen_views_id(), identity);
    }

    #[test]
    fn reflectors_follow_their_node_and_leave_with_it() {
        let mut scene = Scene::new();
        let group = scene.add_group("stage", Transform::from_xyz(0.0, 1.0, 0.0));
        let mirror = scene.add_reflector_to(group, Reflector::new(4.0, 2.0).with_roughness(0.3));
        assert_eq!(scene.world_position(mirror), Vec3::new(0.0, 1.0, 0.0));
        assert_eq!(scene.reflectors().len(), 1);
        if let Some(entry) = scene.reflector_mut(mirror) {
            entry.roughness = 0.5;
        }
        assert_eq!(scene.reflectors()[0].roughness, 0.5);

        assert!(scene.remove_node(group));
        assert!(scene.reflectors().is_empty());
    }

    #[test]
    fn shadow_catchers_and_probed_meshes_are_ordinary_meshes() {
        let mut scene = Scene::new();
        let probe = scene.add_cube_camera(CubeCamera::new(Vec3::Y));
        assert_eq!(scene.cube_camera(probe).map(|c| c.position), Some(Vec3::Y));

        let catcher = Mesh::shadow_catcher(PlaneGeometry::new(8.0, 8.0), ShadowMaterial::new());
        assert!(!catcher.cast_shadow && catcher.receive_shadow && !catcher.pickable);
        let node = scene.add_mesh(catcher.with_env_probe(probe));
        let entry = scene.meshes().iter().find(|m| m.node == node);
        assert_eq!(entry.and_then(|m| m.env_probe), Some(probe));
        assert!(entry.is_some_and(|m| m.material.shadow_catcher));
    }
}
