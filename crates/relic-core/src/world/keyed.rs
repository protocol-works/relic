//! Native `Key3d ↔ NodeId` indexing, `O(1)` keyed upserts, environment setters, and the
//! zero-allocation stack cursor [`NodeMut`] for [`Scene`].

use glam::Vec3;

use crate::camera::Camera;
use crate::color::{hex_rgb, srgb_to_linear};
use crate::color_hook::ColorHookValues;
use crate::environment::EnvPreset;
use crate::geometry::Geometry;
use crate::lod::Lod;
use crate::material::{
    AmbientLight, DirectionalLight, Fog, HemisphereLight, ShaderMaterial, StandardMaterial,
};
use crate::scene::{NodeId, Transform};
use crate::skin::next_morph_generation;
use crate::view::Key3d;

use super::{
    AnchorProjection, LineEntry, LineSegments, Mesh, Points, PointsEntry, Scene, Sprite,
    SpriteEntry, VatMesh, VatMeshEntry, VatSource,
};

mod node_mut;
pub use node_mut::NodeMut;

/// `O(1)` dense attachment locator stored per arena [`NodeId`] index inside [`Scene`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NodeAttachment {
    Mesh(usize),
    InstancedMesh(usize),
    BatchedMesh(usize),
    SkinnedMesh(usize),
    VatMesh(usize),
    #[cfg(feature = "meshlets")]
    MeshletMesh(usize),
    Lod(usize),
    Sprite(usize),
    Lines(usize),
    Points(usize),
}

impl Scene {
    #[inline]
    pub(crate) fn node_attachment(&self, id: NodeId) -> Option<NodeAttachment> {
        if !self.graph.is_live(id) {
            return None;
        }
        self.node_attachments.get(id.index()).copied().flatten()
    }

    #[inline]
    pub(crate) fn set_node_attachment(&mut self, id: NodeId, attachment: Option<NodeAttachment>) {
        let idx = id.index();
        if idx >= self.node_attachments.len() {
            if attachment.is_none() {
                return;
            }
            self.node_attachments.resize(idx + 1, None);
        }
        self.node_attachments[idx] = attachment;
    }

    /// Removes any renderable attachment currently bound to `id` in `O(1)` via `swap_remove`,
    /// preserving the dense `node_attachments` index invariant.
    pub(crate) fn detach_node_attachment(&mut self, id: NodeId) {
        let Some(att) = self.node_attachment(id) else {
            return;
        };
        self.set_node_attachment(id, None);
        match att {
            NodeAttachment::Mesh(i) => {
                if i < self.meshes.len() {
                    self.invalidate_mesh_pick_tlas();
                    let removed = self.meshes.swap_remove(i);
                    if removed.material.transmission > 0.0 {
                        self.invalidate_transmissive_materials();
                    }
                    if let Some(swapped) = self.meshes.get(i) {
                        self.set_node_attachment(swapped.node, Some(NodeAttachment::Mesh(i)));
                    }
                }
            }
            NodeAttachment::InstancedMesh(i) => {
                if i < self.instanced_meshes.len() {
                    let removed = self.instanced_meshes.swap_remove(i);
                    if removed.mesh.material.transmission > 0.0 {
                        self.invalidate_transmissive_materials();
                    }
                    if let Some(swapped) = self.instanced_meshes.get(i) {
                        self.set_node_attachment(
                            swapped.node,
                            Some(NodeAttachment::InstancedMesh(i)),
                        );
                    }
                }
            }
            NodeAttachment::BatchedMesh(i) => {
                if i < self.batched_meshes.len() {
                    let removed = self.batched_meshes.swap_remove(i);
                    if removed.mesh.material.transmission > 0.0 {
                        self.invalidate_transmissive_materials();
                    }
                    if let Some(swapped) = self.batched_meshes.get(i) {
                        self.set_node_attachment(
                            swapped.node,
                            Some(NodeAttachment::BatchedMesh(i)),
                        );
                    }
                }
            }
            NodeAttachment::SkinnedMesh(i) => {
                if i < self.skinned_meshes.len() {
                    let removed = self.skinned_meshes.swap_remove(i);
                    if removed.material.transmission > 0.0 {
                        self.invalidate_transmissive_materials();
                    }
                    if let Some(swapped) = self.skinned_meshes.get(i) {
                        self.set_node_attachment(
                            swapped.node,
                            Some(NodeAttachment::SkinnedMesh(i)),
                        );
                    }
                }
            }
            NodeAttachment::VatMesh(i) => {
                if i < self.vat_meshes.len() {
                    let _ = self.vat_meshes.swap_remove(i);
                    if let Some(swapped) = self.vat_meshes.get(i) {
                        self.set_node_attachment(swapped.node, Some(NodeAttachment::VatMesh(i)));
                    }
                }
            }
            #[cfg(feature = "meshlets")]
            NodeAttachment::MeshletMesh(i) => {
                if i < self.meshlet_meshes.len() {
                    let removed = self.meshlet_meshes.swap_remove(i);
                    if removed.material.transmission > 0.0 {
                        self.invalidate_transmissive_materials();
                    }
                    if let Some(swapped) = self.meshlet_meshes.get(i) {
                        self.set_node_attachment(
                            swapped.node,
                            Some(NodeAttachment::MeshletMesh(i)),
                        );
                    }
                }
            }
            NodeAttachment::Lod(i) => {
                if i < self.lods.len() {
                    let removed = self.lods.swap_remove(i);
                    if removed.material.transmission > 0.0 {
                        self.invalidate_transmissive_materials();
                    }
                    if let Some(swapped) = self.lods.get(i) {
                        self.set_node_attachment(swapped.node, Some(NodeAttachment::Lod(i)));
                    }
                }
            }
            NodeAttachment::Sprite(i) => {
                if i < self.sprites.len() {
                    let _ = self.sprites.swap_remove(i);
                    if let Some(swapped) = self.sprites.get(i) {
                        self.set_node_attachment(swapped.node, Some(NodeAttachment::Sprite(i)));
                    }
                }
            }
            NodeAttachment::Lines(i) => {
                self.touch_primitives();
                if i < self.lines.len() {
                    let _ = self.lines.swap_remove(i);
                    if let Some(swapped) = self.lines.get(i) {
                        self.set_node_attachment(swapped.node, Some(NodeAttachment::Lines(i)));
                    }
                }
            }
            NodeAttachment::Points(i) => {
                self.touch_primitives();
                if i < self.points.len() {
                    let _ = self.points.swap_remove(i);
                    if let Some(swapped) = self.points.get(i) {
                        self.set_node_attachment(swapped.node, Some(NodeAttachment::Points(i)));
                    }
                }
            }
        }
    }

    #[inline]
    fn set_node_key(&mut self, id: NodeId, key: Option<Key3d>) -> Option<Key3d> {
        let idx = id.index();
        if idx >= self.node_to_key.len() {
            key.as_ref()?;
            self.node_to_key.resize(idx + 1, None);
        }
        std::mem::replace(&mut self.node_to_key[idx], key)
    }

    #[inline]
    fn take_node_key(&mut self, id: NodeId) -> Option<Key3d> {
        self.node_to_key.get_mut(id.index()).and_then(Option::take)
    }

    pub(crate) fn remove_single_node_inner(&mut self, id: NodeId) -> bool {
        if !self.graph.is_live(id) {
            return false;
        }
        self.detach_node_attachment(id);
        let _ = self.graph.remove(id);
        if self.is_outlined(id) {
            let _ = self.remove_outlined_node(id);
        }
        if !self.offscreen.reflectors.is_empty() {
            self.offscreen.reflectors.retain(|r| r.node != id);
        }
        if !self.offscreen.waters.is_empty() {
            self.offscreen.waters.retain(|w| w.node != id);
        }
        if !self.decals.is_empty() {
            self.decals.retain(|d| d.node != id);
        }
        if !self.vfx_emitters.is_empty() {
            self.vfx_emitters.retain(|e| e.node != id);
        }
        if !self.impostors.is_empty() {
            self.impostors.retain(|imp| imp.node != id);
        }
        if let Some(key) = self.take_node_key(id)
            && self.key_to_node.get(&key) == Some(&id)
        {
            self.key_to_node.remove(&key);
        }
        true
    }

    /// Removes every node, attachment, key binding, selection outline, ribbon, extra light,
    /// render target, and cube camera from the scene while preserving registered
    /// [`crate::Texture2D`] slots and global lighting / environment settings.
    pub fn clear(&mut self) {
        self.graph.clear();
        self.meshes.clear();
        self.instanced_meshes.clear();
        self.batched_meshes.clear();
        self.skinned_meshes.clear();
        self.vat_meshes.clear();
        self.lods.clear();
        self.sprites.clear();
        self.touch_primitives();
        self.lines.clear();
        self.points.clear();
        self.ribbons.clear();
        self.decals.clear();
        self.vfx_emitters.clear();
        self.impostors.clear();
        self.extra_directional_lights.clear();
        self.point_lights.clear();
        #[cfg(feature = "dynamic-bounce")]
        self.dynamic_bounce_lights.clear();
        self.spot_lights.clear();
        self.rect_area_lights.clear();
        self.disc_area_lights.clear();
        self.tube_area_lights.clear();
        self.offscreen.clear();
        self.outlined_nodes.clear();
        self.node_outlined_gen.clear();
        self.key_to_node.clear();
        self.node_to_key.clear();
        self.node_attachments.clear();
        self.has_transmissive_materials = std::sync::OnceLock::from(false);
        self.mesh_pick_tlas.clear();
        self.invalidate_mesh_pick_tlas();
    }

    /// Configures one of Relic's memoized procedural HDR [`EnvPreset`]s (`StudioSoftbox`, `Sunset`,
    /// or `Nebula`) in place, preserving any previously configured skybox blur.
    pub fn set_environment_preset(&mut self, preset: EnvPreset) -> &mut Self {
        let prev_blur = self.environment.as_ref().map(|e| e.background_blur);
        let mut cfg = preset.config();
        if let Some(blur) = prev_blur {
            cfg = cfg.with_background_blur(blur);
        }
        self.environment = Some(cfg);
        self
    }

    /// Builder-style variant of [`Self::set_environment_preset`].
    #[must_use]
    pub fn with_environment_preset(mut self, preset: EnvPreset) -> Self {
        self.set_environment_preset(preset);
        self
    }

    /// Adjusts the HDR skybox mip blur factor (`0.0..=1.0`) when an [`crate::EnvironmentConfig`]
    /// or [`EnvPreset`] is active.
    pub fn set_skybox_blur(&mut self, blur: f32) -> &mut Self {
        if let Some(cfg) = &mut self.environment {
            cfg.background_blur = if blur.is_finite() {
                blur.clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
        self
    }

    /// Builder-style variant of [`Self::set_skybox_blur`].
    #[must_use]
    pub fn with_skybox_blur(mut self, blur: f32) -> Self {
        self.set_skybox_blur(blur);
        self
    }

    /// Sets the background clear color in place from an sRGB `0xRRGGBB` hex literal.
    pub fn set_background(&mut self, hex_srgb: u32) -> &mut Self {
        self.background = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Sets an already-linear RGB background clear color in place.
    pub fn set_background_linear(&mut self, linear_rgb: [f32; 3]) -> &mut Self {
        self.background = linear_rgb;
        self
    }

    /// Replaces the primary directional key light in place.
    pub fn set_directional_light(&mut self, light: DirectionalLight) -> &mut Self {
        self.directional_light = light;
        self
    }

    /// Replaces the ambient fill light in place.
    pub fn set_ambient_light(&mut self, light: AmbientLight) -> &mut Self {
        self.ambient_light = light;
        self
    }

    /// Sets or clears (`None`) the two-color sky/ground [`HemisphereLight`] in place.
    pub fn set_hemisphere_light(&mut self, light: Option<HemisphereLight>) -> &mut Self {
        self.hemisphere_light = light;
        self
    }

    /// Sets or clears (`None`) linear distance [`Fog`] in place.
    pub fn set_fog(&mut self, fog: Option<Fog>) -> &mut Self {
        self.fog = fog;
        self
    }

    /// Sets or clears (`None`) the values for the renderer's colour hook in place. Does nothing
    /// unless the renderer has a hook, and never compiles anything, so they may change every
    /// frame.
    pub fn set_color_hook_values(&mut self, values: Option<ColorHookValues>) -> &mut Self {
        self.color_hook = values;
        self
    }

    /// Sets the **linear** RGB a view is cleared to in place; `None` clears it to
    /// [`Scene::background`]. A colour hook never recolours it.
    pub fn set_clear_color(&mut self, linear: Option<[f32; 3]>) -> &mut Self {
        self.clear_color = linear;
        self
    }

    /// Sets studio environment specular / reflection intensity (`1.0` = default) in place.
    pub fn set_environment_intensity(&mut self, intensity: f32) -> &mut Self {
        self.environment_intensity = if intensity.is_finite() {
            intensity.max(0.0)
        } else {
            1.0
        };
        self
    }

    /// Sets the built-in studio counter-fill and grazing Fresnel rim intensity (`1.0` = default,
    /// `0.0` disables studio fill/rim independently of [`Self::environment_intensity`]) in place.
    pub fn set_studio_fill_intensity(&mut self, intensity: f32) -> &mut Self {
        self.studio_fill_intensity = if intensity.is_finite() {
            intensity.max(0.0)
        } else {
            1.0
        };
        self
    }

    /// Enables or disables Turquin multi-scattering GGX energy compensation (default `true`) in
    /// place.
    pub fn set_multi_scattering_ggx(&mut self, enabled: bool) -> &mut Self {
        self.multi_scattering_ggx = enabled;
        self
    }

    /// Sets box-edge bevel highlight strength (`0.0` disables; default `0.14`) in place.
    pub fn set_box_bevel(&mut self, bevel: f32) -> &mut Self {
        self.box_bevel = if bevel.is_finite() {
            bevel.max(0.0)
        } else {
            0.0
        };
        self
    }

    /// Binds `key` to an existing live `node` (replacing any prior key on `node` or prior binding
    /// for `key`). Returns `false` if `node` is not live in this scene.
    pub fn bind_key(&mut self, key: impl Into<Key3d>, node: NodeId) -> bool {
        if self.graph.node(node).is_none() {
            return false;
        }
        let key = key.into();
        if let Some(prev_node) = self.key_to_node.insert(key.clone(), node)
            && prev_node != node
        {
            let _ = self.take_node_key(prev_node);
        }
        if let Some(prev_key) = self.set_node_key(node, Some(key.clone()))
            && prev_key != key
        {
            self.key_to_node.remove(&prev_key);
        }
        true
    }

    /// Looks up the [`NodeId`] bound to `key` in `O(1)`.
    #[inline]
    pub fn node_id_of(&self, key: impl Into<Key3d>) -> Option<NodeId> {
        let key = key.into();
        self.key_to_node.get(&key).copied()
    }

    /// Looks up the [`Key3d`] bound to `node` in `O(1)`.
    #[inline]
    pub fn key_of(&self, node: NodeId) -> Option<&Key3d> {
        if !self.graph.is_live(node) {
            return None;
        }
        self.node_to_key.get(node.index()).and_then(Option::as_ref)
    }

    /// Number of keyed nodes currently indexed in this scene.
    #[inline]
    pub fn key_count(&self) -> usize {
        self.key_to_node.len()
    }

    /// Collects the leaf-to-root chain of bound [`Key3d`]s along `node`'s ancestor path (starting
    /// with `node`'s own key if bound, followed by any keyed ancestor groups).
    pub fn ancestor_keys(&self, node: NodeId) -> Vec<Key3d> {
        let mut chain = Vec::new();
        let mut cur = Some(node);
        while let Some(nid) = cur {
            if let Some(k) = self.key_of(nid) {
                chain.push(k.clone());
            }
            cur = self.graph.node(nid).and_then(|n| n.parent);
        }
        chain
    }

    /// Opens a zero-allocation mutable [`NodeMut`] cursor for the node bound to `key` in `O(1)`.
    #[inline]
    pub fn node_mut(&mut self, key: impl Into<Key3d>) -> Option<NodeMut<'_>> {
        let id = self.node_id_of(key)?;
        Some(NodeMut { scene: self, id })
    }

    /// Opens a zero-allocation mutable [`NodeMut`] cursor for a live `id` in `O(1)`.
    #[inline]
    pub fn node_mut_by_id(&mut self, id: NodeId) -> Option<NodeMut<'_>> {
        self.graph.node(id)?;
        Some(NodeMut { scene: self, id })
    }

    /// Removes the node bound to `key` along with all of its descendants, attachments, outlines,
    /// and key bindings. Returns `false` if `key` is not present.
    pub fn remove_key(&mut self, key: impl Into<Key3d>) -> bool {
        let key = key.into();
        let Some(id) = self.key_to_node.get(&key).copied() else {
            return false;
        };
        self.remove_node(id)
    }

    /// Projects `local_offset` in `key`'s local space into `(width, height)` logical viewport
    /// coordinates through `camera`, automatically ignoring `key` and its subtree during
    /// line-of-sight occlusion testing.
    pub fn project_key_anchor(
        &self,
        camera: &Camera,
        key: impl Into<Key3d>,
        local_offset: Vec3,
        width: f32,
        height: f32,
    ) -> Option<AnchorProjection> {
        let id = self.node_id_of(key)?;
        self.project_node_anchor(camera, id, local_offset, width, height)
    }

    /// Ensures a live [`NodeId`] exists for `key` under `parent_node`, returning `(node, is_new)`.
    ///
    /// Reuses the existing [`NodeId`] with zero graph churn whenever reparenting preserves arena
    /// topological order (`parent < child`); otherwise replaces the single node cleanly.
    pub(super) fn ensure_keyed_node(
        &mut self,
        parent_node: Option<NodeId>,
        key: Key3d,
        initial_transform: Transform,
    ) -> (NodeId, bool) {
        if let Some(&existing) = self.key_to_node.get(&key)
            && self.graph.node(existing).is_some()
        {
            if self.graph.set_parent(existing, parent_node) {
                return (existing, false);
            }
            self.remove_single_node_inner(existing);
        }
        let label = key.default_label().into_owned();
        let created = match parent_node {
            Some(p) => self.graph.add_child(p, label, initial_transform),
            None => self.graph.add_root(label, initial_transform),
        };
        self.key_to_node.insert(key.clone(), created);
        let _ = self.set_node_key(created, Some(key));
        (created, true)
    }

    fn upsert_group_inner(
        &mut self,
        parent: Option<NodeId>,
        key: Key3d,
        transform: Transform,
    ) -> NodeMut<'_> {
        let (id, is_new) = self.ensure_keyed_node(parent, key, transform);
        if !is_new {
            if self.node_attachment(id).is_some() {
                self.detach_node_attachment(id);
            }
            let _ = self.graph.set_transform_if_changed(id, transform);
        }
        NodeMut { scene: self, id }
    }

    /// Upserts a root transform group bound to `key` at `transform`.
    pub fn upsert_group(&mut self, key: impl Into<Key3d>, transform: Transform) -> NodeMut<'_> {
        self.upsert_group_inner(None, key.into(), transform)
    }

    /// Upserts a child transform group bound to `key` under `parent_key` at `transform`.
    pub fn upsert_group_in(
        &mut self,
        parent_key: impl Into<Key3d>,
        key: impl Into<Key3d>,
        transform: Transform,
    ) -> NodeMut<'_> {
        let parent = self.node_id_of(parent_key);
        self.upsert_group_inner(parent, key.into(), transform)
    }

    fn upsert_mesh_inner(
        &mut self,
        parent: Option<NodeId>,
        key: Key3d,
        geometry: Geometry,
        material: StandardMaterial,
        shader: Option<ShaderMaterial>,
    ) -> NodeMut<'_> {
        let (id, is_new) = self.ensure_keyed_node(parent, key, Transform::IDENTITY);
        if !is_new
            && let Some(NodeAttachment::Mesh(idx)) = self.node_attachment(id)
            && let Some(entry) = self.meshes.get_mut(idx)
        {
            let trans_changed =
                (entry.material.transmission > 0.0) != (material.transmission > 0.0);
            let geom_same = entry.geometry == geometry;
            entry.geometry = geometry;
            entry.material = material;
            entry.shader = shader;
            if !geom_same {
                if !entry.morph_targets.is_empty() {
                    entry.morph_generation = next_morph_generation();
                }
                self.invalidate_mesh_pick_tlas();
            }
            if trans_changed {
                self.invalidate_transmissive_materials();
            }
            return NodeMut { scene: self, id };
        }
        if !is_new {
            self.detach_node_attachment(id);
        }
        let mesh = match shader {
            Some(sh) => Mesh::from_shader(geometry, sh),
            None => Mesh::new(geometry, material),
        };
        self.attach_mesh_on_node(id, mesh);
        NodeMut { scene: self, id }
    }

    /// Upserts a root PBR [`Mesh`] bound to `key` with zero node churn on matching keys.
    pub fn upsert_mesh(
        &mut self,
        key: impl Into<Key3d>,
        geometry: impl Into<Geometry>,
        material: impl Into<StandardMaterial>,
    ) -> NodeMut<'_> {
        self.upsert_mesh_inner(None, key.into(), geometry.into(), material.into(), None)
    }

    /// Upserts a child PBR [`Mesh`] bound to `key` under `parent_key`.
    pub fn upsert_mesh_in(
        &mut self,
        parent_key: impl Into<Key3d>,
        key: impl Into<Key3d>,
        geometry: impl Into<Geometry>,
        material: impl Into<StandardMaterial>,
    ) -> NodeMut<'_> {
        let parent = self.node_id_of(parent_key);
        self.upsert_mesh_inner(parent, key.into(), geometry.into(), material.into(), None)
    }

    /// Upserts a root custom-WGSL [`ShaderMaterial`] mesh bound to `key`.
    pub fn upsert_shader_mesh(
        &mut self,
        key: impl Into<Key3d>,
        geometry: impl Into<Geometry>,
        shader: ShaderMaterial,
    ) -> NodeMut<'_> {
        self.upsert_mesh_inner(
            None,
            key.into(),
            geometry.into(),
            StandardMaterial::default(),
            Some(shader),
        )
    }

    /// Upserts a child custom-WGSL [`ShaderMaterial`] mesh bound to `key` under `parent_key`.
    pub fn upsert_shader_mesh_in(
        &mut self,
        parent_key: impl Into<Key3d>,
        key: impl Into<Key3d>,
        geometry: impl Into<Geometry>,
        shader: ShaderMaterial,
    ) -> NodeMut<'_> {
        let parent = self.node_id_of(parent_key);
        self.upsert_mesh_inner(
            parent,
            key.into(),
            geometry.into(),
            StandardMaterial::default(),
            Some(shader),
        )
    }

    fn upsert_vat_mesh_inner(
        &mut self,
        parent: Option<NodeId>,
        key: Key3d,
        source: VatSource,
        material: StandardMaterial,
    ) -> NodeMut<'_> {
        let (id, is_new) = self.ensure_keyed_node(parent, key, Transform::IDENTITY);
        if !is_new
            && let Some(NodeAttachment::VatMesh(idx)) = self.node_attachment(id)
            && let Some(entry) = self.vat_meshes.get_mut(idx)
        {
            entry.source = source;
            entry.material = material;
            return NodeMut { scene: self, id };
        }
        if !is_new {
            self.detach_node_attachment(id);
        }
        let vat = VatMesh::new(source, material);
        let idx = self.vat_meshes.len();
        self.vat_meshes.push(VatMeshEntry {
            node: id,
            source: vat.source,
            subdivision: vat.subdivision.clamp(1, 4),
            material: vat.material,
            double_sided: vat.double_sided,
            pickable: vat.pickable,
            cast_shadow: vat.cast_shadow,
            receive_shadow: vat.receive_shadow,
            frustum_culled: vat.frustum_culled,
            reflect_in_mirrors: vat.reflect_in_mirrors,
            outlined: vat.outlined,
            lightmap: vat.lightmap,
            lightmap_uvs: vat.lightmap_uvs,
        });
        self.set_node_attachment(id, Some(NodeAttachment::VatMesh(idx)));
        NodeMut { scene: self, id }
    }

    /// Upserts a root zero-compute bicubic [`VatMesh`] bound to `key`.
    pub fn upsert_vat_mesh(
        &mut self,
        key: impl Into<Key3d>,
        source: impl Into<VatSource>,
        material: impl Into<StandardMaterial>,
    ) -> NodeMut<'_> {
        self.upsert_vat_mesh_inner(None, key.into(), source.into(), material.into())
    }

    /// Upserts a child zero-compute bicubic [`VatMesh`] bound to `key` under `parent_key`.
    pub fn upsert_vat_mesh_in(
        &mut self,
        parent_key: impl Into<Key3d>,
        key: impl Into<Key3d>,
        source: impl Into<VatSource>,
        material: impl Into<StandardMaterial>,
    ) -> NodeMut<'_> {
        let parent = self.node_id_of(parent_key);
        self.upsert_vat_mesh_inner(parent, key.into(), source.into(), material.into())
    }

    fn upsert_lod_inner(&mut self, parent: Option<NodeId>, key: Key3d, lod: Lod) -> NodeMut<'_> {
        let transform = lod.transform;
        let (id, is_new) = self.ensure_keyed_node(parent, key, transform);
        if !is_new {
            let _ = self.graph.set_transform_if_changed(id, transform);
            if let Some(NodeAttachment::Lod(idx)) = self.node_attachment(id)
                && let Some(entry) = self.lods.get_mut(idx)
            {
                let trans_changed =
                    (entry.material.transmission > 0.0) != (lod.material.transmission > 0.0);
                *entry = lod.into_entry(id);
                if trans_changed {
                    self.invalidate_transmissive_materials();
                }
                return NodeMut { scene: self, id };
            }
            self.detach_node_attachment(id);
        }
        self.note_added_material(&lod.material);
        let idx = self.lods.len();
        self.lods.push(lod.into_entry(id));
        self.set_node_attachment(id, Some(NodeAttachment::Lod(idx)));
        NodeMut { scene: self, id }
    }

    /// Upserts a root multi-resolution [`Lod`] object bound to `key`.
    pub fn upsert_lod(&mut self, key: impl Into<Key3d>, lod: Lod) -> NodeMut<'_> {
        self.upsert_lod_inner(None, key.into(), lod)
    }

    /// Upserts a child multi-resolution [`Lod`] object bound to `key` under `parent_key`.
    pub fn upsert_lod_in(
        &mut self,
        parent_key: impl Into<Key3d>,
        key: impl Into<Key3d>,
        lod: Lod,
    ) -> NodeMut<'_> {
        let parent = self.node_id_of(parent_key);
        self.upsert_lod_inner(parent, key.into(), lod)
    }

    fn upsert_sprite_inner(
        &mut self,
        parent: Option<NodeId>,
        key: Key3d,
        sprite: Sprite,
    ) -> NodeMut<'_> {
        let transform = sprite.transform;
        let (id, is_new) = self.ensure_keyed_node(parent, key, transform);
        let entry_val = SpriteEntry {
            node: id,
            size: sprite.size,
            color: sprite.color,
            texture: sprite.texture,
            uv_rect: sprite.uv_rect,
            rotation_2d: sprite.rotation_2d,
            blend_mode: sprite.blend_mode,
            depth_write: sprite.depth_write,
            cylindrical: sprite.cylindrical,
            pickable: sprite.pickable,
            frustum_culled: sprite.frustum_culled,
            probe_light: sprite.probe_light,
        };
        if !is_new {
            let _ = self.graph.set_transform_if_changed(id, transform);
            if let Some(NodeAttachment::Sprite(idx)) = self.node_attachment(id)
                && let Some(slot) = self.sprites.get_mut(idx)
            {
                *slot = entry_val;
                return NodeMut { scene: self, id };
            }
            self.detach_node_attachment(id);
        }
        let idx = self.sprites.len();
        self.sprites.push(entry_val);
        self.set_node_attachment(id, Some(NodeAttachment::Sprite(idx)));
        NodeMut { scene: self, id }
    }

    /// Upserts a root camera-facing [`Sprite`] billboard bound to `key`.
    pub fn upsert_sprite(&mut self, key: impl Into<Key3d>, sprite: Sprite) -> NodeMut<'_> {
        self.upsert_sprite_inner(None, key.into(), sprite)
    }

    /// Upserts a child camera-facing [`Sprite`] billboard bound to `key` under `parent_key`.
    pub fn upsert_sprite_in(
        &mut self,
        parent_key: impl Into<Key3d>,
        key: impl Into<Key3d>,
        sprite: Sprite,
    ) -> NodeMut<'_> {
        let parent = self.node_id_of(parent_key);
        self.upsert_sprite_inner(parent, key.into(), sprite)
    }

    fn upsert_lines_inner(
        &mut self,
        parent: Option<NodeId>,
        key: Key3d,
        mut lines: LineSegments,
    ) -> NodeMut<'_> {
        let transform = lines.transform;
        let even_len = lines.vertices.len() & !1;
        lines.vertices.truncate(even_len);
        let (id, is_new) = self.ensure_keyed_node(parent, key, transform);
        let entry_val = LineEntry {
            node: id,
            vertices: lines.vertices,
            blend_mode: lines.blend_mode,
            depth_write: lines.depth_write,
            #[cfg(feature = "wide-lines")]
            width: lines.width,
            #[cfg(feature = "wide-lines")]
            width_world: lines.width_world,
            #[cfg(feature = "wide-lines")]
            emissive: lines.emissive,
            #[cfg(feature = "wide-lines")]
            glow: lines.glow,
        };
        if !is_new {
            let _ = self.graph.set_transform_if_changed(id, transform);
            if let Some(NodeAttachment::Lines(idx)) = self.node_attachment(id)
                && let Some(slot) = self.lines.get_mut(idx)
            {
                // Re-upserting the same data (a sync rerun) is not a change.
                if *slot != entry_val {
                    *slot = entry_val;
                    self.touch_primitives();
                }
                return NodeMut { scene: self, id };
            }
            self.detach_node_attachment(id);
        }
        self.touch_primitives();
        let idx = self.lines.len();
        self.lines.push(entry_val);
        self.set_node_attachment(id, Some(NodeAttachment::Lines(idx)));
        NodeMut { scene: self, id }
    }

    /// Upserts root 3D [`LineSegments`] bound to `key`.
    pub fn upsert_lines(&mut self, key: impl Into<Key3d>, lines: LineSegments) -> NodeMut<'_> {
        self.upsert_lines_inner(None, key.into(), lines)
    }

    /// Upserts child 3D [`LineSegments`] bound to `key` under `parent_key`.
    pub fn upsert_lines_in(
        &mut self,
        parent_key: impl Into<Key3d>,
        key: impl Into<Key3d>,
        lines: LineSegments,
    ) -> NodeMut<'_> {
        let parent = self.node_id_of(parent_key);
        self.upsert_lines_inner(parent, key.into(), lines)
    }

    fn upsert_points_inner(
        &mut self,
        parent: Option<NodeId>,
        key: Key3d,
        points: Points,
    ) -> NodeMut<'_> {
        let transform = points.transform;
        let (id, is_new) = self.ensure_keyed_node(parent, key, transform);
        let entry_val = PointsEntry {
            node: id,
            positions: points.positions,
            colors: points.colors,
            sizes: points.sizes,
            material: points.material,
        };
        if !is_new {
            let _ = self.graph.set_transform_if_changed(id, transform);
            if let Some(NodeAttachment::Points(idx)) = self.node_attachment(id)
                && let Some(slot) = self.points.get_mut(idx)
            {
                // Re-upserting the same data (a sync rerun) is not a change.
                if *slot != entry_val {
                    *slot = entry_val;
                    self.touch_primitives();
                }
                return NodeMut { scene: self, id };
            }
            self.detach_node_attachment(id);
        }
        self.touch_primitives();
        let idx = self.points.len();
        self.points.push(entry_val);
        self.set_node_attachment(id, Some(NodeAttachment::Points(idx)));
        NodeMut { scene: self, id }
    }

    /// Upserts a root instanced 3D [`Points`] cloud bound to `key`.
    pub fn upsert_points(&mut self, key: impl Into<Key3d>, points: Points) -> NodeMut<'_> {
        self.upsert_points_inner(None, key.into(), points)
    }

    /// Upserts a child instanced 3D [`Points`] cloud bound to `key` under `parent_key`.
    pub fn upsert_points_in(
        &mut self,
        parent_key: impl Into<Key3d>,
        key: impl Into<Key3d>,
        points: Points,
    ) -> NodeMut<'_> {
        let parent = self.node_id_of(parent_key);
        self.upsert_points_inner(parent, key.into(), points)
    }
}
