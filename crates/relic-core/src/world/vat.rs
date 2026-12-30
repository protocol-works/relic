//! Zero-compute Vertex Animation Texture (VAT) scene descriptors ([`VatSource`], [`VatMesh`],
//! [`VatMeshEntry`]) driven by either a pre-packed dual-tile 16-bit [`Texture2D`] or a live
//! 2D-DCT [`GeometryVideo`] stream.

use std::sync::Arc;

use glam::{Quat, Vec3};

use crate::geometry::MeshData;
use crate::geometry_video::{GeometryVideo, control_grid_mesh_data, unpack_vat_position_texture};
use crate::lightmap::Lightmap;
use crate::material::StandardMaterial;
use crate::raycast::Aabb;
use crate::scene::{NodeId, Transform};
use crate::texture::{Texture2D, TextureId};

use super::keyed::NodeAttachment;
use super::{Group, Scene};

/// Position data source driving a zero-compute [`VatMesh`].
#[derive(Clone, Debug, PartialEq)]
pub enum VatSource {
    /// Pre-packed dual-tile `(2 * cols) × rows` 16-bit linear RGBA8 VAT [`Texture2D`] registered
    /// in [`crate::Scene`].
    Texture {
        /// Handle to the `(2 * cols) × rows` linear RGBA8 VAT texture in [`crate::Scene`].
        texture: TextureId,
        /// Control-grid column count (`>= 2`).
        cols: u32,
        /// Control-grid row count (`>= 2`).
        rows: u32,
        /// Local-space axis-aligned bounding box used to dequantize `[0, 1]^3` texels.
        bounds: Aabb,
    },
    /// Live 2D-DCT + DPCM [`GeometryVideo`] stream evaluated at `time` and `frequency_cutoff`.
    Video {
        /// Shared [`GeometryVideo`] stream.
        video: Arc<GeometryVideo>,
        /// Playback timestamp in seconds.
        time: f32,
        /// Retained top-left 2D-DCT spatial frequency fraction in `0.0..=1.0` (`1.0` = full detail).
        frequency_cutoff: f32,
    },
}

impl VatSource {
    /// Creates a [`VatSource::Texture`] referencing a dual-tile `(2 * cols) × rows` 16-bit linear
    /// VAT texture registered in [`crate::Scene`].
    #[inline]
    pub fn from_texture(texture: TextureId, cols: u32, rows: u32, bounds: Aabb) -> Self {
        Self::Texture {
            texture,
            cols: cols.max(2),
            rows: rows.max(2),
            bounds,
        }
    }

    /// Creates a [`VatSource::Video`] at `time = 0.0` and `frequency_cutoff = 1.0`.
    #[inline]
    pub fn from_video(video: Arc<GeometryVideo>) -> Self {
        Self::Video {
            video,
            time: 0.0,
            frequency_cutoff: 1.0,
        }
    }

    /// Sets the playback timestamp in seconds when this source is [`Self::Video`].
    #[inline]
    #[must_use]
    pub fn with_time(mut self, time: f32) -> Self {
        if let Self::Video { time: dst, .. } = &mut self {
            *dst = if time.is_finite() { time } else { 0.0 };
        }
        self
    }

    /// Sets the retained 2D-DCT spatial frequency cutoff (`0.0..=1.0`) when this source is
    /// [`Self::Video`].
    #[inline]
    #[must_use]
    pub fn with_frequency_cutoff(mut self, cutoff: f32) -> Self {
        if let Self::Video {
            frequency_cutoff: dst,
            ..
        } = &mut self
        {
            *dst = if cutoff.is_finite() {
                cutoff.clamp(0.0, 1.0)
            } else {
                1.0
            };
        }
        self
    }

    /// Control-grid column count (`>= 2`).
    #[inline]
    pub fn cols(&self) -> u32 {
        match self {
            Self::Texture { cols, .. } => (*cols).max(2),
            Self::Video { video, .. } => video.cols(),
        }
    }

    /// Control-grid row count (`>= 2`).
    #[inline]
    pub fn rows(&self) -> u32 {
        match self {
            Self::Texture { rows, .. } => (*rows).max(2),
            Self::Video { video, .. } => video.rows(),
        }
    }

    /// Local-space bounding box of the deformed surface.
    #[inline]
    pub fn bounds(&self) -> Aabb {
        match self {
            Self::Texture { bounds, .. } => *bounds,
            Self::Video { video, .. } => video.bounds(),
        }
    }
}

impl From<Arc<GeometryVideo>> for VatSource {
    #[inline]
    fn from(video: Arc<GeometryVideo>) -> Self {
        Self::from_video(video)
    }
}

impl From<&Arc<GeometryVideo>> for VatSource {
    #[inline]
    fn from(video: &Arc<GeometryVideo>) -> Self {
        Self::from_video(Arc::clone(video))
    }
}

/// Hardware-instanced, zero-compute Catmull-Rom bicubic surface mesh driven by a [`VatSource`]
/// (`wgpu::Features::empty()`).
#[derive(Clone, Debug, PartialEq)]
pub struct VatMesh {
    /// Optional debug label.
    pub name: String,
    /// Dual-tile 16-bit VAT texture or [`GeometryVideo`] stream.
    pub source: VatSource,
    /// Bicubic Catmull-Rom render subdivision factor per control cell (`1..=4`, default `2`).
    pub subdivision: u32,
    /// Surface PBR / physical material.
    pub material: StandardMaterial,
    /// Disables backface culling and flips back-facing normals (`true` by default for cloth sheets).
    pub double_sided: bool,
    /// Local transform relative to parent group (or world root).
    pub transform: Transform,
    /// Whether [`crate::Scene::pick`] tests this surface.
    pub pickable: bool,
    /// Whether this surface casts real-time shadows into the shadow atlas (default `true`).
    pub cast_shadow: bool,
    /// Whether this surface receives shadows from shadow-casting lights (default `true`).
    pub receive_shadow: bool,
    /// Whether camera frustum culling may skip this surface when offscreen (default `true`).
    pub frustum_culled: bool,
    /// Whether planar [`crate::Reflector`] and [`crate::Water`] mirror passes draw this surface
    /// (default `true`).
    pub reflect_in_mirrors: bool,
    /// Whether this surface stamps into post-processing selection outlines (default `false`).
    pub outlined: bool,
    /// Baked light this surface receives (see [`Lightmap`]).
    pub lightmap: Option<Lightmap>,
    /// Second UV set addressing the [`Lightmap`]: one entry per control point, row by row, or
    /// empty when the surface has none (the lightmap is then read through the grid's own
    /// `0.0..=1.0` UVs).
    pub lightmap_uvs: Arc<[[f32; 2]]>,
}

impl VatMesh {
    /// Creates a double-sided, `subdivision = 2` bicubic [`VatMesh`] at [`Transform::IDENTITY`].
    pub fn new(source: impl Into<VatSource>, material: impl Into<StandardMaterial>) -> Self {
        Self {
            name: String::from("vat_mesh"),
            source: source.into(),
            subdivision: 2,
            material: material.into(),
            double_sided: true,
            transform: Transform::IDENTITY,
            pickable: true,
            cast_shadow: true,
            receive_shadow: true,
            frustum_culled: true,
            reflect_in_mirrors: true,
            outlined: false,
            lightmap: None,
            lightmap_uvs: Arc::from([]),
        }
    }

    /// Sets the debug name.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Replaces the [`VatSource`].
    #[must_use]
    pub fn with_source(mut self, source: impl Into<VatSource>) -> Self {
        self.source = source.into();
        self
    }

    /// Sets playback `time` in seconds when backed by [`VatSource::Video`].
    #[must_use]
    pub fn with_time(mut self, time: f32) -> Self {
        self.source = self.source.with_time(time);
        self
    }

    /// Sets the retained 2D-DCT spatial `frequency_cutoff` (`0.0..=1.0`) when backed by
    /// [`VatSource::Video`].
    #[must_use]
    pub fn with_frequency_cutoff(mut self, cutoff: f32) -> Self {
        self.source = self.source.with_frequency_cutoff(cutoff);
        self
    }

    /// Sets the bicubic Catmull-Rom render subdivision factor (`1..=4`).
    #[must_use]
    pub fn with_subdivision(mut self, subdivision: u32) -> Self {
        self.subdivision = subdivision.clamp(1, 4);
        self
    }

    /// Replaces the surface [`StandardMaterial`].
    #[must_use]
    pub fn with_material(mut self, material: impl Into<StandardMaterial>) -> Self {
        self.material = material.into();
        self
    }

    /// Controls double-sided rendering (`true` by default for cloth sheets).
    #[must_use]
    pub fn with_double_sided(mut self, double_sided: bool) -> Self {
        self.double_sided = double_sided;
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

    /// Controls whether [`crate::Scene::pick`] tests this surface.
    #[must_use]
    pub fn with_pickable(mut self, pickable: bool) -> Self {
        self.pickable = pickable;
        self
    }

    /// Controls whether this surface casts shadows into shadow maps.
    #[must_use]
    pub fn with_cast_shadow(mut self, cast_shadow: bool) -> Self {
        self.cast_shadow = cast_shadow;
        self
    }

    /// Controls whether this surface receives shadows from shadow-casting lights.
    #[must_use]
    pub fn with_receive_shadow(mut self, receive_shadow: bool) -> Self {
        self.receive_shadow = receive_shadow;
        self
    }

    /// Controls whether camera frustum culling may skip this surface when offscreen.
    #[must_use]
    pub fn with_frustum_culled(mut self, frustum_culled: bool) -> Self {
        self.frustum_culled = frustum_culled;
        self
    }

    /// Controls whether planar [`crate::Reflector`] and [`crate::Water`] mirror passes draw this
    /// surface (default `true`).
    #[must_use]
    pub fn with_reflect_in_mirrors(mut self, reflect_in_mirrors: bool) -> Self {
        self.reflect_in_mirrors = reflect_in_mirrors;
        self
    }

    /// Marks or unmarks this surface for post-processing selection outlines.
    #[must_use]
    pub fn with_outlined(mut self, outlined: bool) -> Self {
        self.outlined = outlined;
        self
    }

    /// Lights this surface with the baked `lightmap`. The bake follows the surface as it
    /// animates, so it suits light that stays valid in every frame.
    #[must_use]
    pub fn with_lightmap(mut self, lightmap: Lightmap) -> Self {
        self.lightmap = Some(lightmap);
        self
    }

    /// Gives the surface a second UV set for a [`Lightmap`]: one entry per control point of
    /// the source grid, row by row. Between control points the UVs are interpolated linearly.
    ///
    /// A set whose length is not `cols × rows` of the source is ignored, and the surface reads
    /// its lightmap through the grid's own UVs.
    ///
    /// The set is meant to stay as it is: the renderer uploads it once and keeps the upload for
    /// as long as the same set is drawn, so replacing it every frame uploads a new buffer every
    /// frame. Surfaces that are given clones of one `VatMesh` share the set and its upload.
    #[must_use]
    pub fn with_lightmap_uvs(mut self, uvs: Vec<[f32; 2]>) -> Self {
        self.lightmap_uvs = Arc::from(uvs);
        self
    }
}

/// Stored [`VatMesh`] attachment for a node in [`crate::Scene`].
#[derive(Clone, Debug, PartialEq)]
pub struct VatMeshEntry {
    /// Owning scene-graph node.
    pub node: NodeId,
    /// Dual-tile 16-bit VAT texture or [`GeometryVideo`] stream.
    pub source: VatSource,
    /// Bicubic Catmull-Rom render subdivision factor (`1..=4`).
    pub subdivision: u32,
    /// Surface PBR / physical material.
    pub material: StandardMaterial,
    /// Double-sided rendering toggle (`true` by default for cloth sheets).
    pub double_sided: bool,
    /// Whether [`crate::Scene::pick`] includes this surface.
    pub pickable: bool,
    /// Whether this surface casts shadows.
    pub cast_shadow: bool,
    /// Whether this surface receives shadows.
    pub receive_shadow: bool,
    /// Whether camera frustum culling applies to this surface.
    pub frustum_culled: bool,
    /// Whether planar mirror passes draw this surface.
    pub reflect_in_mirrors: bool,
    /// Whether this surface stamps into post-processing selection outlines.
    pub outlined: bool,
    /// Baked light this surface receives (see [`Lightmap`]).
    pub lightmap: Option<Lightmap>,
    /// Second UV set addressing the [`Lightmap`], one entry per control point (see
    /// [`VatMesh::with_lightmap_uvs`]).
    pub lightmap_uvs: Arc<[[f32; 2]]>,
}

impl VatMeshEntry {
    /// Effective double-sided flag (`self.double_sided || self.material.double_sided`).
    #[inline]
    pub fn is_double_sided(&self) -> bool {
        self.double_sided || self.material.double_sided
    }

    /// Whether [`Self::lightmap_uvs`] holds one entry per control point of the source grid.
    #[inline]
    pub fn has_lightmap_uvs(&self) -> bool {
        let points = self.source.cols().max(2) as usize * self.source.rows().max(2) as usize;
        self.lightmap_uvs.len() == points
    }

    /// The second UV set at the resolution the surface is drawn at: one UV per vertex of the
    /// `((cols - 1) × subdivision + 1) × ((rows - 1) × subdivision + 1)` grid, row by row,
    /// interpolated linearly between control points. `None` without a valid second UV set.
    pub fn subdivided_lightmap_uvs(&self) -> Option<Vec<[f32; 2]>> {
        if !self.has_lightmap_uvs() {
            return None;
        }
        let cols = self.source.cols().max(2) as usize;
        let rows = self.source.rows().max(2) as usize;
        let step = self.subdivision.clamp(1, 4) as usize;
        let (sub_cols, sub_rows) = ((cols - 1) * step + 1, (rows - 1) * step + 1);
        let at = |c: usize, r: usize| glam::Vec2::from(self.lightmap_uvs[r * cols + c]);
        let mut out = Vec::with_capacity(sub_cols * sub_rows);
        for r in 0..sub_rows {
            let r0 = (r / step).min(rows - 2);
            let tr = (r - r0 * step) as f32 / step as f32;
            for c in 0..sub_cols {
                let c0 = (c / step).min(cols - 2);
                let tc = (c - c0 * step) as f32 / step as f32;
                let top = at(c0, r0).lerp(at(c0 + 1, r0), tc);
                let bottom = at(c0, r0 + 1).lerp(at(c0 + 1, r0 + 1), tc);
                out.push(top.lerp(bottom, tr).to_array());
            }
        }
        Some(out)
    }

    /// Local-space [`Aabb`] of the VAT surface.
    #[inline]
    pub fn local_bounds(&self) -> Aabb {
        self.source.bounds()
    }

    /// Reconstructs the current control-grid [`MeshData`] on CPU using `scene`'s texture table
    /// (for raycasting, CPU export, or wireframe inspection).
    #[inline]
    pub fn to_control_mesh_data(&self, scene: &crate::Scene) -> Option<MeshData> {
        self.decoded_control_mesh(scene.textures())
    }

    /// Reconstructs the current control-grid [`MeshData`] on CPU for exact Möller–Trumbore
    /// triangle raycasting.
    pub(crate) fn decoded_control_mesh(&self, textures: &[Texture2D]) -> Option<MeshData> {
        let mut positions = Vec::new();
        match &self.source {
            VatSource::Video {
                video,
                time,
                frequency_cutoff,
            } => {
                video.decode_positions(*time, *frequency_cutoff, &mut positions);
                control_grid_mesh_data(video.cols(), video.rows(), &positions)
            }
            VatSource::Texture {
                texture,
                cols,
                rows,
                bounds,
            } => {
                let tex = textures.get(texture.index())?;
                if !unpack_vat_position_texture(tex, *cols, *rows, *bounds, &mut positions) {
                    return None;
                }
                control_grid_mesh_data(*cols, *rows, &positions)
            }
        }
    }
}

impl Scene {
    /// Adds a root zero-compute [`VatMesh`] and returns its [`NodeId`].
    pub fn add_vat_mesh(&mut self, mesh: VatMesh) -> NodeId {
        self.push_vat_mesh_entry(None, mesh)
    }

    /// Adds a zero-compute [`VatMesh`] as a child of `parent` and returns its [`NodeId`].
    pub fn add_vat_mesh_to(&mut self, parent: Group, mesh: VatMesh) -> NodeId {
        self.push_vat_mesh_entry(Some(parent), mesh)
    }

    fn push_vat_mesh_entry(&mut self, parent: Option<Group>, mesh: VatMesh) -> NodeId {
        let node = match parent {
            Some(p) => self.graph.add_child(p, &mesh.name, mesh.transform),
            None => self.graph.add_root(&mesh.name, mesh.transform),
        };
        if mesh.outlined {
            self.add_outlined_node(node);
        }
        let idx = self.vat_meshes.len();
        self.vat_meshes.push(VatMeshEntry {
            node,
            source: mesh.source,
            subdivision: mesh.subdivision.clamp(1, 4),
            material: mesh.material,
            double_sided: mesh.double_sided,
            pickable: mesh.pickable,
            cast_shadow: mesh.cast_shadow,
            receive_shadow: mesh.receive_shadow,
            frustum_culled: mesh.frustum_culled,
            reflect_in_mirrors: mesh.reflect_in_mirrors,
            outlined: mesh.outlined,
            lightmap: mesh.lightmap,
            lightmap_uvs: mesh.lightmap_uvs,
        });
        self.set_node_attachment(node, Some(NodeAttachment::VatMesh(idx)));
        node
    }

    /// Registered zero-compute [`VatMeshEntry`] surfaces.
    pub fn vat_meshes(&self) -> &[VatMeshEntry] {
        &self.vat_meshes
    }

    /// Looks up the [`VatMeshEntry`] attached to `id` in `O(1)`.
    pub fn vat_mesh(&self, id: NodeId) -> Option<&VatMeshEntry> {
        match self.node_attachment(id) {
            Some(NodeAttachment::VatMesh(i)) => self.vat_meshes.get(i),
            _ => None,
        }
    }

    /// Mutable access to the [`VatMeshEntry`] attached to `id` in `O(1)`.
    pub fn vat_mesh_mut(&mut self, id: NodeId) -> Option<&mut VatMeshEntry> {
        match self.node_attachment(id) {
            Some(NodeAttachment::VatMesh(i)) => self.vat_meshes.get_mut(i),
            _ => None,
        }
    }

    /// Removes all [`VatMeshEntry`] attachments (preserving vector capacity).
    pub fn clear_vat_meshes(&mut self) {
        for v in &self.vat_meshes {
            if let Some(slot) = self.node_attachments.get_mut(v.node.index()) {
                *slot = None;
            }
        }
        self.vat_meshes.clear();
    }
}
