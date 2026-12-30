//! [`Scene`] attachment methods for [`Sprite`], [`LineSegments`], [`Points`], and [`RibbonCurve`].

use super::{
    Group, LineEntry, LineSegments, NodeAttachment, Points, PointsEntry, RibbonCurve, Scene,
    Sprite, SpriteEntry,
};
use crate::scene::NodeId;

impl Scene {
    /// Adds a root [`Sprite`] billboard and returns its [`NodeId`].
    pub fn add_sprite(&mut self, sprite: Sprite) -> NodeId {
        self.push_sprite_entry(None, sprite)
    }

    /// Adds a [`Sprite`] billboard as a child of `parent` and returns its [`NodeId`].
    pub fn add_sprite_to(&mut self, parent: Group, sprite: Sprite) -> NodeId {
        self.push_sprite_entry(Some(parent), sprite)
    }

    fn push_sprite_entry(&mut self, parent: Option<Group>, sprite: Sprite) -> NodeId {
        let node = match parent {
            Some(p) => self.graph.add_child(p, sprite.name, sprite.transform),
            None => self.graph.add_root(sprite.name, sprite.transform),
        };
        let idx = self.sprites.len();
        self.sprites.push(SpriteEntry {
            node,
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
        });
        self.set_node_attachment(node, Some(NodeAttachment::Sprite(idx)));
        node
    }

    /// Registered sprites.
    pub fn sprites(&self) -> &[SpriteEntry] {
        &self.sprites
    }

    /// Mutable access to the [`SpriteEntry`] attached to `id` in `O(1)`.
    pub fn sprite_mut(&mut self, id: NodeId) -> Option<&mut SpriteEntry> {
        match self.node_attachment(id) {
            Some(NodeAttachment::Sprite(i)) => self.sprites.get_mut(i),
            _ => None,
        }
    }

    /// Removes all [`SpriteEntry`] attachments (preserving vector capacity).
    pub fn clear_sprites(&mut self) {
        for s in &self.sprites {
            if let Some(slot) = self.node_attachments.get_mut(s.node.index()) {
                *slot = None;
            }
        }
        self.sprites.clear();
    }

    /// Adds root [`LineSegments`] and returns its [`NodeId`].
    pub fn add_lines(&mut self, lines: LineSegments) -> NodeId {
        self.push_line_entry(None, lines)
    }

    /// Adds [`LineSegments`] as a child of `parent` and returns its [`NodeId`].
    pub fn add_lines_to(&mut self, parent: Group, lines: LineSegments) -> NodeId {
        self.push_line_entry(Some(parent), lines)
    }

    fn push_line_entry(&mut self, parent: Option<Group>, mut lines: LineSegments) -> NodeId {
        let node = match parent {
            Some(p) => self.graph.add_child(p, lines.name, lines.transform),
            None => self.graph.add_root(lines.name, lines.transform),
        };
        let even_len = lines.vertices.len() & !1;
        lines.vertices.truncate(even_len);
        self.touch_primitives();
        let idx = self.lines.len();
        self.lines.push(LineEntry {
            node,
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
        });
        self.set_node_attachment(node, Some(NodeAttachment::Lines(idx)));
        node
    }

    /// Registered line-segment sets.
    pub fn lines(&self) -> &[LineEntry] {
        &self.lines
    }

    /// Mutable access to the [`LineEntry`] attached to `id` in `O(1)`. Counts as a change to
    /// its data ([`Self::primitives_revision`]).
    pub fn lines_mut(&mut self, id: NodeId) -> Option<&mut LineEntry> {
        self.touch_primitives();
        match self.node_attachment(id) {
            Some(NodeAttachment::Lines(i)) => self.lines.get_mut(i),
            _ => None,
        }
    }

    /// Removes all [`LineEntry`] attachments (preserving vector capacity).
    pub fn clear_lines(&mut self) {
        for l in &self.lines {
            if let Some(slot) = self.node_attachments.get_mut(l.node.index()) {
                *slot = None;
            }
        }
        self.touch_primitives();
        self.lines.clear();
    }

    /// Adds a root [`Points`] cloud and returns its [`NodeId`].
    pub fn add_points(&mut self, points: Points) -> NodeId {
        self.push_points_entry(None, points)
    }

    /// Adds a [`Points`] cloud as a child of `parent` and returns its [`NodeId`].
    pub fn add_points_to(&mut self, parent: Group, points: Points) -> NodeId {
        self.push_points_entry(Some(parent), points)
    }

    fn push_points_entry(&mut self, parent: Option<Group>, points: Points) -> NodeId {
        let node = match parent {
            Some(p) => self.graph.add_child(p, points.name, points.transform),
            None => self.graph.add_root(points.name, points.transform),
        };
        self.touch_primitives();
        let idx = self.points.len();
        self.points.push(PointsEntry {
            node,
            positions: points.positions,
            colors: points.colors,
            sizes: points.sizes,
            material: points.material,
        });
        self.set_node_attachment(node, Some(NodeAttachment::Points(idx)));
        node
    }

    /// Registered point clouds.
    pub fn points(&self) -> &[PointsEntry] {
        &self.points
    }

    /// Mutable access to the [`PointsEntry`] attached to `id` in `O(1)`. Counts as a change to
    /// its data ([`Self::primitives_revision`]).
    pub fn points_mut(&mut self, id: NodeId) -> Option<&mut PointsEntry> {
        self.touch_primitives();
        match self.node_attachment(id) {
            Some(NodeAttachment::Points(i)) => self.points.get_mut(i),
            _ => None,
        }
    }

    /// Removes all [`PointsEntry`] attachments (preserving vector capacity).
    pub fn clear_points(&mut self) {
        for p in &self.points {
            if let Some(slot) = self.node_attachments.get_mut(p.node.index()) {
                *slot = None;
            }
        }
        self.touch_primitives();
        self.points.clear();
    }

    /// A number that changes whenever the vertex data of [`Self::lines`] or [`Self::points`]
    /// may have changed: an entry added, removed or handed out by [`Self::lines_mut`] /
    /// [`Self::points_mut`], or upserted with different data. Re-upserting identical data, as a
    /// UI sync that restates the scene each redraw does, leaves it. Renderers compare it instead
    /// of every vertex, so a large still cloud costs nothing to check.
    pub fn primitives_revision(&self) -> u64 {
        self.primitives_revision
    }

    pub(crate) fn touch_primitives(&mut self) {
        self.primitives_revision = self.primitives_revision.wrapping_add(1);
    }

    /// Adds a 3D [`RibbonCurve`].
    pub fn add_ribbon(&mut self, ribbon: RibbonCurve) {
        self.ribbons.push(ribbon);
    }

    /// Removes all [`RibbonCurve`]s (preserving capacity for per-frame dynamic curves).
    pub fn clear_ribbons(&mut self) {
        self.ribbons.clear();
    }
}
