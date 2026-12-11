//! Per-frame [`RenderStats`] tallying for [`Renderer`].

use std::collections::HashMap;

use crate::mesh::{MAX_LIGHTS, SceneLighting};

use super::{GeoBatch, GeoKey, Renderer, SkinnedItem, SortedDraw, TransmissiveDraw};

impl Renderer {
    pub(super) fn finalize_stats(
        &mut self,
        lighting: &SceneLighting,
        skinned_items: &[SkinnedItem],
        shader_tri_counts: &[u64],
    ) {
        let mut draw_calls = 0_u32;
        let mut triangles = 0_u64;

        let batch_tris = |key: &GeoKey, batches: &HashMap<GeoKey, GeoBatch>| -> u64 {
            batches
                .get(key)
                .map_or(0, |b| (b.mesh.indices.len() / 3) as u64)
        };

        // Shadow pass draw calls & triangles.
        for slot in 0..self.shadow_count {
            for d in &self.shadow_draws[slot] {
                let count = d.range.len() as u64;
                let tris = batch_tris(&d.key, &self.batches);
                if count > 0 && tris > 0 {
                    draw_calls = draw_calls.saturating_add(1);
                    triangles = triangles.saturating_add(tris * count);
                }
            }
            for range in &self.skinned_shadow_draws[slot] {
                for item in skinned_items.get(range.clone()).unwrap_or(&[]) {
                    if item.tri_count > 0 {
                        draw_calls = draw_calls.saturating_add(1);
                        triangles = triangles.saturating_add(item.tri_count);
                    }
                }
            }
            for d in &self.vat_state.shadow_draws[slot] {
                let count = d.range.len() as u64;
                let tris = d.carrier.triangle_count();
                if count > 0 && tris > 0 {
                    draw_calls = draw_calls.saturating_add(1);
                    triangles = triangles.saturating_add(tris * count);
                }
            }
        }

        // Opaque camera-pass draws.
        for d in &self.opaque_draws {
            let count = d.range.len() as u64;
            let tris = batch_tris(&d.key, &self.batches);
            if count > 0 && tris > 0 {
                draw_calls = draw_calls.saturating_add(1);
                triangles = triangles.saturating_add(tris * count);
            }
        }
        for d in &self.vat_state.opaque_draws {
            let count = d.range.len() as u64;
            let tris = d.carrier.triangle_count();
            if count > 0 && tris > 0 {
                draw_calls = draw_calls.saturating_add(1);
                triangles = triangles.saturating_add(tris * count);
            }
        }
        for item in skinned_items.iter().take(self.opaque_skinned_count) {
            if item.tri_count > 0 {
                draw_calls = draw_calls.saturating_add(1);
                triangles = triangles.saturating_add(item.tri_count);
            }
        }
        for &tris in shader_tri_counts.iter().take(self.opaque_shader_count) {
            if tris > 0 {
                draw_calls = draw_calls.saturating_add(1);
                triangles = triangles.saturating_add(tris);
            }
        }
        draw_calls = draw_calls.saturating_add(self.opaque_line_draws.len() as u32);
        if self.skybox_active {
            draw_calls = draw_calls.saturating_add(1);
            triangles = triangles.saturating_add(1);
        }

        // Back-to-front sorted refractive transmission draws.
        for draw in &self.transmissive_draws {
            match draw {
                TransmissiveDraw::Mesh(d) => {
                    let count = d.range.len() as u64;
                    let tris = batch_tris(&d.key, &self.batches);
                    if count > 0 && tris > 0 {
                        draw_calls = draw_calls.saturating_add(1);
                        triangles = triangles.saturating_add(tris * count);
                    }
                }
                TransmissiveDraw::Vat(d) => {
                    let count = d.range.len() as u64;
                    let tris = d.carrier.triangle_count();
                    if count > 0 && tris > 0 {
                        draw_calls = draw_calls.saturating_add(1);
                        triangles = triangles.saturating_add(tris * count);
                    }
                }
                TransmissiveDraw::Skinned(range) => {
                    for item in skinned_items.get(range.clone()).unwrap_or(&[]) {
                        if item.tri_count > 0 {
                            draw_calls = draw_calls.saturating_add(1);
                            triangles = triangles.saturating_add(item.tri_count);
                        }
                    }
                }
            }
        }

        // Back-to-front sorted transparent draws.
        for draw in &self.sorted_draws {
            match draw {
                SortedDraw::Mesh(d) => {
                    let count = d.range.len() as u64;
                    let tris = batch_tris(&d.key, &self.batches);
                    if count > 0 && tris > 0 {
                        draw_calls = draw_calls.saturating_add(1);
                        triangles = triangles.saturating_add(tris * count);
                    }
                }
                SortedDraw::Vat(d) => {
                    let count = d.range.len() as u64;
                    let tris = d.carrier.triangle_count();
                    if count > 0 && tris > 0 {
                        draw_calls = draw_calls.saturating_add(1);
                        triangles = triangles.saturating_add(tris * count);
                    }
                }
                SortedDraw::Skinned(range) => {
                    for item in skinned_items.get(range.clone()).unwrap_or(&[]) {
                        if item.tri_count > 0 {
                            draw_calls = draw_calls.saturating_add(1);
                            triangles = triangles.saturating_add(item.tri_count);
                        }
                    }
                }
                SortedDraw::Shader(range) => {
                    for &tris in shader_tri_counts.get(range.clone()).unwrap_or(&[]) {
                        if tris > 0 {
                            draw_calls = draw_calls.saturating_add(1);
                            triangles = triangles.saturating_add(tris);
                        }
                    }
                }
                SortedDraw::Sprite(prim) => {
                    let count = prim.range.len() as u64;
                    if count > 0 {
                        draw_calls = draw_calls.saturating_add(1);
                        triangles = triangles.saturating_add(count * 2);
                    }
                }
            }
        }

        draw_calls = draw_calls.saturating_add(self.transparent_line_draws.len() as u32);
        for d in &self.points_draws {
            let count = d.range.len() as u64;
            if count > 0 {
                draw_calls = draw_calls.saturating_add(1);
                triangles = triangles.saturating_add(count * 2);
            }
        }
        if !self.ribbon_verts.is_empty() {
            draw_calls = draw_calls.saturating_add(1);
            triangles = triangles.saturating_add((self.ribbon_verts.len() / 3) as u64);
        }

        self.stats.draw_calls = draw_calls;
        self.stats.triangles = triangles;
        self.stats.active_lights = lighting.lights.len().min(MAX_LIGHTS) as u32;
        self.stats.shadow_tiles = self.shadow_count as u32;
        self.stats.particles = self.point_instances.len() as u32;
        self.stats.sprites = self.sprite_instances.len() as u32;
        self.stats.lines = (self.line_verts.len() / 2) as u32;
        self.stats.cached_batches = self.batches.len() as u32;
        self.stats.cached_textures = self.textures.map.len() as u32;
    }
}
