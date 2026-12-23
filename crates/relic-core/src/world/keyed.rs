//! Native `Key3d ↔ NodeId` indexing, `O(1)` keyed upserts, environment setters, and the
//! zero-allocation stack cursor [`NodeMut`] for [`Scene`].

use std::sync::Arc;

use glam::{EulerRot, Quat, Vec2, Vec3};

use crate::camera::Camera;
use crate::color::{hex_rgb, srgb_to_linear};
use crate::environment::EnvPreset;
use crate::geometry::Geometry;
use crate::lightmap::Lightmap;
use crate::lod::Lod;
use crate::material::{
    AmbientLight, DirectionalLight, Fog, HemisphereLight, ShaderMaterial, StandardMaterial,
};
use crate::scene::{NodeId, Transform};
use crate::skin::{MorphTarget, next_morph_generation};
use crate::texture::TextureId;
use crate::view::Key3d;

use super::{
    AnchorProjection, LineEntry, LineSegments, Mesh, Points, PointsEntry, Scene, Sprite,
    SpriteEntry, VatMesh, VatMeshEntry, VatSource,
};

/// `O(1)` dense attachment locator stored per arena [`NodeId`] index inside [`Scene`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NodeAttachment {
    Mesh(usize),
    InstancedMesh(usize),
    BatchedMesh(usize),
    SkinnedMesh(usize),
    VatMesh(usize),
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
        let _ = self.remove_outlined_node(id);
        self.offscreen.reflectors.retain(|r| r.node != id);
        self.offscreen.waters.retain(|w| w.node != id);
        self.decals.retain(|d| d.node != id);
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
        self.extra_directional_lights.clear();
        self.point_lights.clear();
        #[cfg(feature = "dynamic-bounce")]
        self.dynamic_bounce_lights.clear();
        self.spot_lights.clear();
        self.rect_area_lights.clear();
        self.offscreen.clear();
        self.outlined_nodes.clear();
        self.key_to_node.clear();
        self.node_to_key.clear();
        self.node_attachments.clear();
        self.has_transmissive_materials = std::sync::OnceLock::from(false);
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
            if let Some(t) = self.graph.transform_mut(id) {
                *t = transform;
            }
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
            if let Some(t) = self.graph.transform_mut(id) {
                *t = transform;
            }
            if let Some(NodeAttachment::Lod(idx)) = self.node_attachment(id)
                && let Some(entry) = self.lods.get_mut(idx)
            {
                *entry = lod.into_entry(id);
                return NodeMut { scene: self, id };
            }
            self.detach_node_attachment(id);
        }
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
            if let Some(t) = self.graph.transform_mut(id) {
                *t = transform;
            }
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
        };
        if !is_new {
            if let Some(t) = self.graph.transform_mut(id) {
                *t = transform;
            }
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
            if let Some(t) = self.graph.transform_mut(id) {
                *t = transform;
            }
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

/// Zero-allocation stack cursor (`&mut Scene` + [`NodeId`]) for fluent in-place mutation of a
/// retained 3D scene node returned by [`Scene::node_mut`] and [`Scene::upsert_mesh`] et al.
#[derive(Debug)]
pub struct NodeMut<'a> {
    pub(super) scene: &'a mut Scene,
    pub(super) id: NodeId,
}

impl NodeMut<'_> {
    /// Underlying [`NodeId`] of this node.
    #[inline]
    pub fn id(&self) -> NodeId {
        self.id
    }

    /// Bound [`Key3d`] of this node, if any.
    #[inline]
    pub fn key(&self) -> Option<&Key3d> {
        self.scene.key_of(self.id)
    }

    /// Read-only access to the node's local [`Transform`].
    #[inline]
    pub fn transform(&self) -> Option<&Transform> {
        self.scene.graph.node(self.id).map(|n| &n.transform)
    }

    /// Direct mutable access to the node's local [`Transform`].
    #[inline]
    pub fn transform_mut(&mut self) -> Option<&mut Transform> {
        self.scene.graph.transform_mut(self.id)
    }

    /// Direct mutable access to the node's [`StandardMaterial`], if attached.
    #[inline]
    pub fn material_mut(&mut self) -> Option<&mut StandardMaterial> {
        self.scene.material_mut(self.id)
    }

    /// Direct mutable access to the node's custom [`ShaderMaterial`], if attached.
    #[inline]
    pub fn shader_mut(&mut self) -> Option<&mut ShaderMaterial> {
        self.scene.shader_mut(self.id)
    }

    /// Updates the node's debug name in place.
    #[inline]
    pub fn set_name(&mut self, name: impl AsRef<str>) -> &mut Self {
        let _ = self.scene.graph.set_name(self.id, name);
        self
    }

    /// Replaces the local [`Transform`] relative to this node's parent.
    #[inline]
    pub fn set_transform(&mut self, transform: Transform) -> &mut Self {
        if let Some(t) = self.scene.graph.transform_mut(self.id) {
            *t = transform;
        }
        self
    }

    /// Sets local `(x, y, z)` translation relative to this node's parent.
    #[inline]
    pub fn set_xyz(&mut self, x: f32, y: f32, z: f32) -> &mut Self {
        self.set_position(Vec3::new(x, y, z))
    }

    /// Sets local 3D translation relative to this node's parent.
    #[inline]
    pub fn set_position(&mut self, position: Vec3) -> &mut Self {
        if let Some(t) = self.scene.graph.transform_mut(self.id) {
            t.position = position;
        }
        self
    }

    /// Sets local orientation quaternion relative to this node's parent.
    #[inline]
    pub fn set_rotation(&mut self, rotation: Quat) -> &mut Self {
        if let Some(t) = self.scene.graph.transform_mut(self.id) {
            t.rotation = rotation;
        }
        self
    }

    /// Sets local orientation from intrinsic `(rx, ry, rz)` Euler angles in radians.
    #[inline]
    pub fn set_rotation_euler(&mut self, rx: f32, ry: f32, rz: f32) -> &mut Self {
        self.set_rotation(Quat::from_euler(EulerRot::XYZ, rx, ry, rz))
    }

    /// Sets local rotation around `+X` in radians.
    #[inline]
    pub fn set_rotation_x(&mut self, rad: f32) -> &mut Self {
        self.set_rotation(Quat::from_rotation_x(rad))
    }

    /// Sets local rotation around `+Y` in radians.
    #[inline]
    pub fn set_rotation_y(&mut self, rad: f32) -> &mut Self {
        self.set_rotation(Quat::from_rotation_y(rad))
    }

    /// Sets local rotation around `+Z` in radians.
    #[inline]
    pub fn set_rotation_z(&mut self, rad: f32) -> &mut Self {
        self.set_rotation(Quat::from_rotation_z(rad))
    }

    /// Sets non-uniform local `(sx, sy, sz)` scale.
    #[inline]
    pub fn set_scale(&mut self, scale: Vec3) -> &mut Self {
        if let Some(t) = self.scene.graph.transform_mut(self.id) {
            t.scale = scale;
        }
        self
    }

    /// Sets uniform local scale `s` across all three axes.
    #[inline]
    pub fn set_uniform_scale(&mut self, s: f32) -> &mut Self {
        self.set_scale(Vec3::splat(s))
    }

    /// Controls visibility of this node and its entire descendant subtree.
    #[inline]
    pub fn set_visible(&mut self, visible: bool) -> &mut Self {
        let _ = self.scene.set_visible(self.id, visible);
        self
    }

    /// Marks or unmarks this node for post-processing selection outline rendering.
    #[inline]
    pub fn set_outlined(&mut self, outlined: bool) -> &mut Self {
        if outlined {
            self.scene.add_outlined_node(self.id);
        } else {
            let _ = self.scene.remove_outlined_node(self.id);
        }
        if let Some(vat) = self.scene.vat_mesh_mut(self.id) {
            vat.outlined = outlined;
        }
        self
    }

    /// Controls whether [`Scene::pick`] tests this node.
    #[inline]
    pub fn set_pickable(&mut self, pickable: bool) -> &mut Self {
        match self.scene.node_attachment(self.id) {
            Some(NodeAttachment::Mesh(i)) => {
                if let Some(e) = self.scene.meshes.get_mut(i) {
                    e.pickable = pickable;
                }
            }
            Some(NodeAttachment::SkinnedMesh(i)) => {
                if let Some(e) = self.scene.skinned_meshes.get_mut(i) {
                    e.pickable = pickable;
                }
            }
            Some(NodeAttachment::VatMesh(i)) => {
                if let Some(e) = self.scene.vat_meshes.get_mut(i) {
                    e.pickable = pickable;
                }
            }
            Some(NodeAttachment::Lod(i)) => {
                if let Some(e) = self.scene.lods.get_mut(i) {
                    e.pickable = pickable;
                }
            }
            Some(NodeAttachment::Sprite(i)) => {
                if let Some(e) = self.scene.sprites.get_mut(i) {
                    e.pickable = pickable;
                }
            }
            Some(NodeAttachment::InstancedMesh(i)) => {
                if let Some(e) = self.scene.instanced_meshes.get_mut(i) {
                    e.mesh.pickable = pickable;
                }
            }
            _ => {}
        }
        self
    }

    /// Controls whether this node casts shadows into the shadow atlas.
    #[inline]
    pub fn set_cast_shadow(&mut self, cast_shadow: bool) -> &mut Self {
        match self.scene.node_attachment(self.id) {
            Some(NodeAttachment::Mesh(i)) => {
                if let Some(e) = self.scene.meshes.get_mut(i) {
                    e.cast_shadow = cast_shadow;
                }
            }
            Some(NodeAttachment::SkinnedMesh(i)) => {
                if let Some(e) = self.scene.skinned_meshes.get_mut(i) {
                    e.cast_shadow = cast_shadow;
                }
            }
            Some(NodeAttachment::VatMesh(i)) => {
                if let Some(e) = self.scene.vat_meshes.get_mut(i) {
                    e.cast_shadow = cast_shadow;
                }
            }
            Some(NodeAttachment::Lod(i)) => {
                if let Some(e) = self.scene.lods.get_mut(i) {
                    e.cast_shadow = cast_shadow;
                }
            }
            Some(NodeAttachment::InstancedMesh(i)) => {
                if let Some(e) = self.scene.instanced_meshes.get_mut(i) {
                    e.mesh.cast_shadow = cast_shadow;
                }
            }
            _ => {}
        }
        self
    }

    /// Sets (or with `None` removes) the baked [`Lightmap`] of a mesh, skinned mesh or VAT
    /// mesh node.
    #[inline]
    pub fn set_lightmap(&mut self, lightmap: Option<Lightmap>) -> &mut Self {
        let scene = &mut *self.scene;
        let slot = match scene.node_attachment(self.id) {
            Some(NodeAttachment::Mesh(i)) => scene.meshes.get_mut(i).map(|e| &mut e.lightmap),
            Some(NodeAttachment::SkinnedMesh(i)) => {
                scene.skinned_meshes.get_mut(i).map(|e| &mut e.lightmap)
            }
            Some(NodeAttachment::VatMesh(i)) => {
                scene.vat_meshes.get_mut(i).map(|e| &mut e.lightmap)
            }
            _ => None,
        };
        if let Some(slot) = slot {
            *slot = lightmap;
        }
        self
    }

    /// Controls whether this node receives shadows from shadow-casting lights.
    #[inline]
    pub fn set_receive_shadow(&mut self, receive_shadow: bool) -> &mut Self {
        match self.scene.node_attachment(self.id) {
            Some(NodeAttachment::Mesh(i)) => {
                if let Some(e) = self.scene.meshes.get_mut(i) {
                    e.receive_shadow = receive_shadow;
                }
            }
            Some(NodeAttachment::SkinnedMesh(i)) => {
                if let Some(e) = self.scene.skinned_meshes.get_mut(i) {
                    e.receive_shadow = receive_shadow;
                }
            }
            Some(NodeAttachment::VatMesh(i)) => {
                if let Some(e) = self.scene.vat_meshes.get_mut(i) {
                    e.receive_shadow = receive_shadow;
                }
            }
            Some(NodeAttachment::Lod(i)) => {
                if let Some(e) = self.scene.lods.get_mut(i) {
                    e.receive_shadow = receive_shadow;
                }
            }
            Some(NodeAttachment::InstancedMesh(i)) => {
                if let Some(e) = self.scene.instanced_meshes.get_mut(i) {
                    e.mesh.receive_shadow = receive_shadow;
                }
            }
            _ => {}
        }
        self
    }

    /// Controls whether camera frustum culling may skip this node when offscreen.
    #[inline]
    pub fn set_frustum_culled(&mut self, frustum_culled: bool) -> &mut Self {
        match self.scene.node_attachment(self.id) {
            Some(NodeAttachment::Mesh(i)) => {
                if let Some(e) = self.scene.meshes.get_mut(i) {
                    e.frustum_culled = frustum_culled;
                }
            }
            Some(NodeAttachment::SkinnedMesh(i)) => {
                if let Some(e) = self.scene.skinned_meshes.get_mut(i) {
                    e.frustum_culled = frustum_culled;
                }
            }
            Some(NodeAttachment::VatMesh(i)) => {
                if let Some(e) = self.scene.vat_meshes.get_mut(i) {
                    e.frustum_culled = frustum_culled;
                }
            }
            Some(NodeAttachment::Lod(i)) => {
                if let Some(e) = self.scene.lods.get_mut(i) {
                    e.frustum_culled = frustum_culled;
                }
            }
            Some(NodeAttachment::Sprite(i)) => {
                if let Some(e) = self.scene.sprites.get_mut(i) {
                    e.frustum_culled = frustum_culled;
                }
            }
            Some(NodeAttachment::InstancedMesh(i)) => {
                if let Some(e) = self.scene.instanced_meshes.get_mut(i) {
                    e.mesh.frustum_culled = frustum_culled;
                }
            }
            _ => {}
        }
        self
    }

    /// Controls whether planar [`crate::Reflector`] and [`crate::Water`] mirror passes draw this
    /// node (default `true`).
    #[inline]
    pub fn set_reflect_in_mirrors(&mut self, reflect_in_mirrors: bool) -> &mut Self {
        match self.scene.node_attachment(self.id) {
            Some(NodeAttachment::Mesh(i)) => {
                if let Some(e) = self.scene.meshes.get_mut(i) {
                    e.reflect_in_mirrors = reflect_in_mirrors;
                }
            }
            Some(NodeAttachment::SkinnedMesh(i)) => {
                if let Some(e) = self.scene.skinned_meshes.get_mut(i) {
                    e.reflect_in_mirrors = reflect_in_mirrors;
                }
            }
            Some(NodeAttachment::VatMesh(i)) => {
                if let Some(e) = self.scene.vat_meshes.get_mut(i) {
                    e.reflect_in_mirrors = reflect_in_mirrors;
                }
            }
            Some(NodeAttachment::Lod(i)) => {
                if let Some(e) = self.scene.lods.get_mut(i) {
                    e.reflect_in_mirrors = reflect_in_mirrors;
                }
            }
            Some(NodeAttachment::InstancedMesh(i)) => {
                if let Some(e) = self.scene.instanced_meshes.get_mut(i) {
                    e.mesh.reflect_in_mirrors = reflect_in_mirrors;
                }
            }
            Some(NodeAttachment::BatchedMesh(i)) => {
                if let Some(e) = self.scene.batched_meshes.get_mut(i) {
                    e.mesh.reflect_in_mirrors = reflect_in_mirrors;
                }
            }
            _ => {}
        }
        self
    }

    /// Controls double-sided rendering on an attached mesh, VAT or instanced mesh, or LOD surface.
    #[inline]
    pub fn set_double_sided(&mut self, double_sided: bool) -> &mut Self {
        match self.scene.node_attachment(self.id) {
            Some(NodeAttachment::Mesh(i)) => {
                if let Some(e) = self.scene.meshes.get_mut(i) {
                    e.material.double_sided = double_sided;
                    if let Some(sh) = &mut e.shader {
                        sh.double_sided = double_sided;
                    }
                }
            }
            Some(NodeAttachment::VatMesh(i)) => {
                if let Some(e) = self.scene.vat_meshes.get_mut(i) {
                    e.double_sided = double_sided;
                }
            }
            Some(NodeAttachment::Lod(i)) => {
                if let Some(e) = self.scene.lods.get_mut(i) {
                    e.material.double_sided = double_sided;
                }
            }
            Some(NodeAttachment::InstancedMesh(i)) => {
                if let Some(e) = self.scene.instanced_meshes.get_mut(i) {
                    e.mesh.material.double_sided = double_sided;
                }
            }
            _ => {}
        }
        self
    }

    /// Replaces the [`StandardMaterial`] of the attached mesh, skinned, VAT or instanced mesh, or LOD.
    #[inline]
    pub fn set_material(&mut self, material: impl Into<StandardMaterial>) -> &mut Self {
        if let Some(dst) = self.scene.material_mut(self.id) {
            *dst = material.into();
        }
        self
    }

    /// Updates surface wetness / puddle saturation (`0.0..=1.0`) in place on an attached
    /// [`StandardMaterial`].
    #[inline]
    pub fn set_wetness(&mut self, wetness: f32) -> &mut Self {
        if let Some(dst) = self.scene.material_mut(self.id) {
            *dst = dst.with_wetness(wetness);
        }
        self
    }

    /// Replaces or clears (`None`) the custom [`ShaderMaterial`] on an attached mesh. Other
    /// attachments, an instanced mesh included, take no custom shader and are left as they are.
    #[inline]
    pub fn set_shader(&mut self, shader: Option<ShaderMaterial>) -> &mut Self {
        if let Some(mesh) = self.scene.mesh_mut(self.id) {
            mesh.shader = shader;
        }
        self
    }

    /// Replaces the [`Geometry`] on an attached mesh (renewing `morph_generation` if morphed) or
    /// instanced mesh.
    #[inline]
    pub fn set_geometry(&mut self, geometry: impl Into<Geometry>) -> &mut Self {
        let geometry = geometry.into();
        if let Some(instanced) = self.scene.instanced_mesh_mut(self.id) {
            instanced.set_geometry(geometry);
            return self;
        }
        if let Some(mesh) = self.scene.mesh_mut(self.id) {
            let same = mesh.geometry == geometry;
            mesh.geometry = geometry;
            if !same && !mesh.morph_targets.is_empty() {
                mesh.morph_generation = next_morph_generation();
            }
        }
        self
    }

    /// Attaches blend-shape [`MorphTarget`]s and initial `weights` on an attached mesh.
    pub fn set_morph_targets(
        &mut self,
        targets: impl Into<Arc<[MorphTarget]>>,
        mut weights: Vec<f32>,
    ) -> &mut Self {
        let targets = targets.into();
        if !targets.is_empty() {
            weights.resize(targets.len(), 0.0);
        }
        if let Some(mesh) = self.scene.mesh_mut(self.id) {
            let targets_same =
                Arc::ptr_eq(&mesh.morph_targets, &targets) || mesh.morph_targets == targets;
            if !targets_same {
                mesh.morph_targets = targets;
                mesh.morph_generation = next_morph_generation();
            }
        }
        let _ = self.scene.set_morph_weights(self.id, &weights);
        self
    }

    /// Updates blend-shape morph weights in place on an attached mesh or skinned mesh.
    #[inline]
    pub fn set_morph_weights(&mut self, weights: &[f32]) -> &mut Self {
        let _ = self.scene.set_morph_weights(self.id, weights);
        self
    }

    /// Updates playback `time` in seconds on an attached [`VatMesh`] backed by a
    /// [`crate::GeometryVideo`].
    #[inline]
    pub fn set_vat_time(&mut self, time: f32) -> &mut Self {
        if let Some(vat) = self.scene.vat_mesh_mut(self.id)
            && let VatSource::Video { time: dst, .. } = &mut vat.source
        {
            *dst = if time.is_finite() { time } else { 0.0 };
        }
        self
    }

    /// Updates the retained 2D-DCT spatial frequency cutoff (`0.0..=1.0`) on an attached
    /// [`VatMesh`] backed by a [`crate::GeometryVideo`].
    #[inline]
    pub fn set_vat_frequency_cutoff(&mut self, cutoff: f32) -> &mut Self {
        if let Some(vat) = self.scene.vat_mesh_mut(self.id)
            && let VatSource::Video {
                frequency_cutoff: dst,
                ..
            } = &mut vat.source
        {
            *dst = if cutoff.is_finite() {
                cutoff.clamp(0.0, 1.0)
            } else {
                1.0
            };
        }
        self
    }

    /// Updates the Catmull-Rom bicubic render subdivision factor (`1..=4`) on an attached
    /// [`VatMesh`].
    #[inline]
    pub fn set_vat_subdivision(&mut self, subdivision: u32) -> &mut Self {
        if let Some(vat) = self.scene.vat_mesh_mut(self.id) {
            vat.subdivision = subdivision.clamp(1, 4);
        }
        self
    }

    /// Updates the linear RGBA tint on an attached [`Sprite`].
    #[inline]
    pub fn set_sprite_color(&mut self, linear_rgba: [f32; 4]) -> &mut Self {
        if let Some(sprite) = self.scene.sprite_mut(self.id) {
            sprite.color = linear_rgba;
        }
        self
    }

    /// Updates the color and opacity of an attached [`Sprite`] from an sRGB `0xRRGGBB` hex literal.
    #[inline]
    pub fn set_sprite_color_hex(&mut self, hex_srgb: u32, opacity: f32) -> &mut Self {
        let [r, g, b] = srgb_to_linear(hex_rgb(hex_srgb));
        self.set_sprite_color([r, g, b, opacity.clamp(0.0, 1.0)])
    }

    /// Updates the world-space `(width, height)` size of an attached [`Sprite`].
    #[inline]
    pub fn set_sprite_size(&mut self, size: Vec2) -> &mut Self {
        if let Some(sprite) = self.scene.sprite_mut(self.id) {
            sprite.size = size.abs();
        }
        self
    }

    /// Replaces or clears the [`TextureId`] on an attached [`Sprite`].
    #[inline]
    pub fn set_sprite_texture(&mut self, texture: Option<TextureId>) -> &mut Self {
        if let Some(sprite) = self.scene.sprite_mut(self.id) {
            sprite.texture = texture;
        }
        self
    }

    /// Updates the 2D screen-plane roll angle in radians on an attached [`Sprite`].
    #[inline]
    pub fn set_sprite_rotation_2d(&mut self, radians: f32) -> &mut Self {
        if let Some(sprite) = self.scene.sprite_mut(self.id) {
            sprite.rotation_2d = radians;
        }
        self
    }
}
