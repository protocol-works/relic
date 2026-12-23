//! Which lightmap UV stream of the VAT pass belongs to which second UV set.

use std::collections::HashMap;
use std::sync::Arc;

use relic_core::VatMeshEntry;

use crate::vat::VatCarrierKey;

/// One second UV set seen by the renderer, tagged with the frame it was last drawn in.
#[derive(Debug)]
struct Seen {
    /// Holding the set keeps its address taken, so another set can never be mistaken for it
    /// by landing in the same allocation.
    _uvs: Arc<[[f32; 2]]>,
    id: u32,
    last_used: u64,
}

/// Stream ids of the VAT pass, keyed by the second UV set and the grid it is subdivided to.
/// Surfaces that share one set and one grid share a stream, and so stay in one draw.
#[derive(Debug, Default)]
pub(in crate::renderer) struct VatLightmapUvs {
    seen: HashMap<(usize, VatCarrierKey), Seen>,
    last_id: u32,
}

impl VatLightmapUvs {
    /// `grid` with the stream id of `entry`'s second UV set, marked as drawn in `frame`; `grid`
    /// unchanged when the entry has no valid second UV set.
    pub(in crate::renderer) fn carrier(
        &mut self,
        entry: &VatMeshEntry,
        grid: VatCarrierKey,
        frame: u64,
    ) -> VatCarrierKey {
        if !entry.has_lightmap_uvs() {
            return grid;
        }
        let key = (Arc::as_ptr(&entry.lightmap_uvs).cast::<u8>() as usize, grid);
        let last_id = &mut self.last_id;
        let seen = self.seen.entry(key).or_insert_with(|| {
            *last_id = last_id.wrapping_add(1).max(1);
            Seen {
                _uvs: Arc::clone(&entry.lightmap_uvs),
                id: *last_id,
                last_used: frame,
            }
        });
        seen.last_used = frame;
        grid.with_lightmap_uvs(seen.id)
    }

    /// Forgets every set whose last-drawn frame fails `fresh`.
    pub(in crate::renderer) fn retain_fresh(&mut self, fresh: impl Fn(u64) -> bool) {
        self.seen.retain(|_, seen| fresh(seen.last_used));
    }
}

#[cfg(test)]
mod tests {
    use relic_core::glam::Vec3;
    use relic_core::{
        Aabb, Lightmap, NodeId, Scene, StandardMaterial, Texture2D, VatMesh, VatSource,
        pack_vat_position_texture,
    };

    use super::super::super::Renderer;
    use super::super::super::material_cache::test_support::{draw, gpu};
    use super::*;

    /// A `2 × 2` VAT sheet with a second UV set, not yet in a scene.
    fn sheet(scene: &mut Scene) -> VatMesh {
        let bounds = Aabb::new(Vec3::splat(-1.0), Vec3::splat(1.0));
        let grid = pack_vat_position_texture(2, 2, bounds, &[Vec3::ZERO; 4]);
        let source = VatSource::from_texture(scene.add_texture(grid), 2, 2, bounds);
        VatMesh::new(source, StandardMaterial::default())
            .with_frustum_culled(false)
            .with_lightmap_uvs(vec![[0.5, 0.5]; 4])
    }

    #[test]
    fn a_second_uv_set_keeps_its_stream_id_until_it_is_replaced_regridded_or_forgotten() {
        let mut scene = Scene::new();
        let sheet = sheet(&mut scene);
        let first = scene.add_vat_mesh(sheet.clone());
        let sharing = scene.add_vat_mesh(sheet.clone());
        // Equal contents in another allocation: the renderer cannot know they stay equal.
        let replaced = scene.add_vat_mesh(sheet.clone().with_lightmap_uvs(vec![[0.5, 0.5]; 4]));
        let without = scene.add_vat_mesh(sheet.with_lightmap_uvs(Vec::new()));
        let (grid, finer) = (VatCarrierKey::new(2, 2, 1), VatCarrierKey::new(2, 2, 2));
        let mut ids = VatLightmapUvs::default();
        let id = |ids: &mut VatLightmapUvs, node: NodeId, grid: VatCarrierKey, frame: u64| {
            let entry = scene.vat_mesh(node).unwrap();
            ids.carrier(entry, grid, frame).lightmap_uvs
        };

        let stream = id(&mut ids, first, grid, 1);
        assert_ne!(stream, 0, "a second UV set gets a stream");
        assert_eq!(
            id(&mut ids, first, grid, 2),
            stream,
            "and keeps it from frame to frame"
        );
        assert_eq!(
            id(&mut ids, sharing, grid, 2),
            stream,
            "surfaces sharing the set share it"
        );
        assert_ne!(
            id(&mut ids, replaced, grid, 2),
            stream,
            "another set is another stream"
        );
        assert_ne!(
            id(&mut ids, first, finer, 2),
            stream,
            "so is the same set on a finer grid"
        );
        assert_eq!(
            id(&mut ids, without, grid, 2),
            0,
            "no second UV set, no stream"
        );

        // Once forgotten, the set must not come back under an id the pass may still hold.
        ids.retain_fresh(|last_used| last_used > 2);
        assert_ne!(id(&mut ids, first, grid, 3), stream);
    }

    #[test]
    fn outlines_of_sheets_that_differ_only_in_their_uv_stream_share_one_draw() {
        let grid = VatCarrierKey::new(2, 2, 1);
        let mut outlines = Vec::new();
        for (instance, stream) in [0, 7, 9].into_iter().enumerate() {
            let carrier = grid.with_lightmap_uvs(stream);
            super::super::push_outline_vat_draw(
                &mut outlines,
                0,
                carrier,
                crate::vat::VatEvalMode::Bicubic,
                instance as u32,
            );
        }
        // An outline reads no lightmap, so the stream must not split the run of instances.
        assert_eq!(outlines.len(), 1);
        assert_eq!(outlines[0].range, 0..3);
        assert_eq!(outlines[0].carrier, grid);
    }

    #[test]
    fn vat_surfaces_sharing_a_second_uv_set_share_one_stream_and_one_draw() {
        let Some(gpu) = gpu() else { return };
        let mut renderer = Renderer::new(&gpu.device, crate::TargetFormats::default());
        let mut scene = Scene::new();
        let map = Lightmap::new(scene.add_texture(Texture2D::from_rgba8(1, 1, vec![255; 4])));
        let sheet = sheet(&mut scene);
        let nodes = [(); 3].map(|()| scene.add_vat_mesh(sheet.clone()));
        let streams = |renderer: &Renderer| {
            let pass = renderer.vat_pass.as_ref();
            pass.map_or(0, crate::VatMeshPass::lightmap_uv_stream_count)
        };

        // A second UV set alone must not cost a stream.
        draw(&gpu, &mut renderer, &scene);
        assert_eq!(streams(&renderer), 0);

        for node in nodes {
            if let Some(mut node) = scene.node_mut_by_id(node) {
                node.set_lightmap(Some(map));
            }
        }
        draw(&gpu, &mut renderer, &scene);
        assert_eq!(streams(&renderer), 1, "one stream for the shared UV set");
        assert_eq!(renderer.vat_state.opaque_draws.len(), 1, "one draw");

        // A surface lightmapped through the grid's own UVs needs no stream of its own.
        scene.add_vat_mesh(sheet.with_lightmap_uvs(Vec::new()).with_lightmap(map));
        draw(&gpu, &mut renderer, &scene);
        assert_eq!(streams(&renderer), 1);
        assert_eq!(renderer.vat_state.opaque_draws.len(), 2);
    }

    #[test]
    fn a_vat_lightmap_uv_stream_lives_while_it_is_drawn_and_is_dropped_once_it_is_not() {
        let Some(gpu) = gpu() else { return };
        let mut renderer = Renderer::new(&gpu.device, crate::TargetFormats::default());
        let mut scene = Scene::new();
        let map = Lightmap::new(scene.add_texture(Texture2D::from_rgba8(1, 1, vec![255; 4])));
        let sheet = sheet(&mut scene).with_lightmap(map);
        let node = scene.add_vat_mesh(sheet);
        let streams = |renderer: &Renderer| {
            let pass = renderer.vat_pass.as_ref();
            pass.map_or(0, crate::VatMeshPass::lightmap_uv_stream_count)
        };
        let past_the_horizon = super::super::EVICT_AFTER_FRAMES + 2;

        // Drawn every frame, the stream is neither dropped nor uploaded again under a new id.
        draw(&gpu, &mut renderer, &scene);
        let id = renderer.vat_state.opaque_draws[0].carrier.lightmap_uvs;
        for _ in 0..past_the_horizon {
            draw(&gpu, &mut renderer, &scene);
        }
        assert_eq!(streams(&renderer), 1);
        assert_eq!(renderer.vat_state.opaque_draws[0].carrier.lightmap_uvs, id);

        // No longer lightmapped, it must not keep its buffer or its UV set alive for good.
        if let Some(mut node) = scene.node_mut_by_id(node) {
            node.set_lightmap(None);
        }
        for _ in 0..past_the_horizon {
            draw(&gpu, &mut renderer, &scene);
        }
        assert_eq!(streams(&renderer), 0, "the GPU stream is dropped");
        assert!(
            renderer.vat_lightmap_uvs.seen.is_empty(),
            "and its id forgotten"
        );
    }
}
