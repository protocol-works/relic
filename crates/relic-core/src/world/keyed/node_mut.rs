//! Zero-allocation stack cursor [`NodeMut`] for fluent in-place mutation of a retained
//! [`super::super::Scene`] node.

use std::sync::Arc;

use glam::{EulerRot, Quat, Vec2, Vec3};

use crate::color::{hex_rgb, srgb_to_linear};
use crate::geometry::Geometry;
use crate::lightmap::Lightmap;
use crate::material::{ShaderMaterial, StandardMaterial};
use crate::scene::{NodeId, Transform};
use crate::skin::{MorphTarget, next_morph_generation};
use crate::texture::TextureId;
use crate::view::Key3d;

use super::super::{Scene, VatSource};
use super::NodeAttachment;

/// Zero-allocation stack cursor (`&mut Scene` + [`NodeId`]) for fluent in-place mutation of a
/// retained 3D scene node returned by [`Scene::node_mut`] and [`Scene::upsert_mesh`] et al.
#[derive(Debug)]
pub struct NodeMut<'a> {
    pub(in super::super) scene: &'a mut Scene,
    pub(in super::super) id: NodeId,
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
        self.scene.transform_mut(self.id)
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
        let _ = self
            .scene
            .graph
            .set_transform_if_changed(self.id, transform);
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
        let _ = self.scene.graph.set_position_if_changed(self.id, position);
        self
    }

    /// Sets local orientation quaternion relative to this node's parent.
    #[inline]
    pub fn set_rotation(&mut self, rotation: Quat) -> &mut Self {
        let _ = self.scene.graph.set_rotation_if_changed(self.id, rotation);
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
        let _ = self.scene.graph.set_scale_if_changed(self.id, scale);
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
        let next = material.into();
        self.scene.replace_node_material(self.id, next);
        self
    }

    /// Updates surface wetness / puddle saturation (`0.0..=1.0`) in place on an attached
    /// [`StandardMaterial`].
    #[inline]
    pub fn set_wetness(&mut self, wetness: f32) -> &mut Self {
        self.scene.update_node_wetness(self.id, wetness);
        self
    }

    /// Replaces or clears (`None`) the custom [`ShaderMaterial`] on an attached mesh. Other
    /// attachments, an instanced mesh included, take no custom shader and are left as they are.
    #[inline]
    pub fn set_shader(&mut self, shader: Option<ShaderMaterial>) -> &mut Self {
        if let Some(NodeAttachment::Mesh(i)) = self.scene.node_attachment(self.id)
            && let Some(mesh) = self.scene.meshes.get_mut(i)
        {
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
        if let Some(NodeAttachment::Mesh(i)) = self.scene.node_attachment(self.id)
            && let Some(mesh) = self.scene.meshes.get_mut(i)
        {
            let same = mesh.geometry == geometry;
            if !same {
                mesh.geometry = geometry;
                if !mesh.morph_targets.is_empty() {
                    mesh.morph_generation = next_morph_generation();
                }
                self.scene.invalidate_mesh_pick_tlas();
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
                mesh.morph_max_deltas = crate::skin::compute_morph_max_deltas(&targets);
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

    /// Updates playback `time` in seconds on an attached [`crate::VatMesh`] backed by a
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
    /// [`crate::VatMesh`] backed by a [`crate::GeometryVideo`].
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
    /// [`crate::VatMesh`].
    #[inline]
    pub fn set_vat_subdivision(&mut self, subdivision: u32) -> &mut Self {
        if let Some(vat) = self.scene.vat_mesh_mut(self.id) {
            vat.subdivision = subdivision.clamp(1, 4);
        }
        self
    }

    /// Updates the linear RGBA tint on an attached [`crate::Sprite`].
    #[inline]
    pub fn set_sprite_color(&mut self, linear_rgba: [f32; 4]) -> &mut Self {
        if let Some(sprite) = self.scene.sprite_mut(self.id) {
            sprite.color = linear_rgba;
        }
        self
    }

    /// Updates the color and opacity of an attached [`crate::Sprite`] from an sRGB `0xRRGGBB` hex literal.
    #[inline]
    pub fn set_sprite_color_hex(&mut self, hex_srgb: u32, opacity: f32) -> &mut Self {
        let [r, g, b] = srgb_to_linear(hex_rgb(hex_srgb));
        self.set_sprite_color([r, g, b, opacity.clamp(0.0, 1.0)])
    }

    /// Updates the world-space `(width, height)` size of an attached [`crate::Sprite`].
    #[inline]
    pub fn set_sprite_size(&mut self, size: Vec2) -> &mut Self {
        if let Some(sprite) = self.scene.sprite_mut(self.id) {
            sprite.size = size.abs();
        }
        self
    }

    /// Replaces or clears the [`TextureId`] on an attached [`crate::Sprite`].
    #[inline]
    pub fn set_sprite_texture(&mut self, texture: Option<TextureId>) -> &mut Self {
        if let Some(sprite) = self.scene.sprite_mut(self.id) {
            sprite.texture = texture;
        }
        self
    }

    /// Updates the 2D screen-plane roll angle in radians on an attached [`crate::Sprite`].
    #[inline]
    pub fn set_sprite_rotation_2d(&mut self, radians: f32) -> &mut Self {
        if let Some(sprite) = self.scene.sprite_mut(self.id) {
            sprite.rotation_2d = radians;
        }
        self
    }
}
