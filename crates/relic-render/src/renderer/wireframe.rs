//! Wireframe edges of meshes drawn with `StandardMaterial::wireframe`, as line draws.

use glam::{Mat4, Vec3};
use relic_core::{BlendMode, Geometry, MeshData, StandardMaterial};

use super::Renderer;
use super::geo_key::{GeoKey, base_scale};
use crate::line::{LineBlend, LineVertex};

impl Renderer {
    pub(super) fn push_wireframe(
        &mut self,
        geometry: &Geometry,
        material: &StandardMaterial,
        key: GeoKey,
        world: Mat4,
        frame: u64,
    ) {
        let edges = self.edge_cache.edges(key, geometry, frame);
        self.emit_wireframe_edges(
            &edges,
            material,
            world * Mat4::from_scale(base_scale(geometry)),
        );
    }

    pub(super) fn push_mesh_data_wireframe(
        &mut self,
        mesh: &MeshData,
        material: &StandardMaterial,
        world: Mat4,
        scale: Vec3,
    ) {
        let edges = mesh.unique_edges();
        self.emit_wireframe_edges(&edges, material, world * Mat4::from_scale(scale));
    }

    fn emit_wireframe_edges(&mut self, edges: &[[Vec3; 2]], m: &StandardMaterial, transform: Mat4) {
        let color = [m.color[0], m.color[1], m.color[2], m.opacity];
        let start = self.line_verts.len() as u32;
        self.line_verts.reserve(edges.len() * 2);
        for [a, b] in edges {
            self.line_verts
                .push(LineVertex::new(transform.transform_point3(*a), color));
            self.line_verts
                .push(LineVertex::new(transform.transform_point3(*b), color));
        }
        let end = self.line_verts.len() as u32;
        let (blend, depth_write) = if m.is_transparent() {
            let blend = if m.blend_mode == BlendMode::Additive {
                LineBlend::Additive
            } else {
                LineBlend::Alpha
            };
            (blend, m.depth_write)
        } else {
            (LineBlend::Opaque, true)
        };
        Self::push_line_draw(
            &mut self.opaque_line_draws,
            &mut self.transparent_line_draws,
            start..end,
            blend,
            depth_write,
        );
    }
}
