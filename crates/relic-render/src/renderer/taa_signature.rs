//! The content signature temporal anti-aliasing compares between frames to notice edits that
//! motion vectors do not carry.
//!
//! While TAA is on, the renderer folds what the main view draws into one hash: every draw list
//! (opaque, transmissive, sorted transparent, VAT, lines, points, sprites, outlines, shadow
//! casters) with each draw's geometry, pipeline and material textures (by content id, so a
//! replaced or swapped texture changes it), the per-instance data of every draw, the vertices of
//! lines and ribbons, and the uniforms of skinned and custom-shader draws. Only the placement of
//! opaque meshes is left out, as the velocity prepass reprojects it. Two frames drawn from the
//! same camera with different signatures have different content. Under a moving camera,
//! culling and sorting change the lists, so the comparison waits for a frame whose camera
//! matches the last one; the moving frames are clipped as motion meanwhile.

use std::hash::{Hash, Hasher};

use glam::Mat4;
use relic_core::Scene;

use super::motion::MotionHistory;
use super::{Renderer, ShaderItem, SkinnedItem, SortedDraw, TransmissiveDraw};
use crate::mesh::InstanceData;

/// A fast word-at-a-time hasher (FxHash-style) for change detection, not for hash tables.
#[derive(Clone, Copy, Debug)]
pub(super) struct FoldHasher(u64);

const SEED: u64 = 0x243F_6A88_85A3_08D3;
const MULTIPLIER: u64 = 0x9E37_79B9_7F4A_7C15;

impl Default for FoldHasher {
    fn default() -> Self {
        Self(SEED)
    }
}

impl FoldHasher {
    #[inline]
    fn add(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(MULTIPLIER);
    }
}

impl Hasher for FoldHasher {
    fn write(&mut self, bytes: &[u8]) {
        let (words, tail) = bytes.as_chunks::<8>();
        for word in words {
            self.add(u64::from_le_bytes(*word));
        }
        let mut last = [0_u8; 8];
        last[..tail.len()].copy_from_slice(tail);
        self.add(u64::from_le_bytes(last) ^ (tail.len() as u64) << 56);
    }

    fn write_u8(&mut self, i: u8) {
        self.add(u64::from(i));
    }

    fn write_u32(&mut self, i: u32) {
        self.add(u64::from(i));
    }

    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }

    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

/// Folds `items` as raw bytes.
fn fold_pod<T: bytemuck::Pod>(hasher: &mut FoldHasher, items: &[T]) {
    hasher.write_usize(items.len());
    hasher.write(bytemuck::cast_slice(items));
}

/// Folds an opaque instance without its placement, which the velocity prepass reprojects.
fn fold_unplaced(hasher: &mut FoldHasher, instance: &InstanceData) {
    hasher.write_u32(instance.pos_emissive[3].to_bits());
    hasher.write_u32(instance.scale_fog[3].to_bits());
    let placement = std::mem::offset_of!(InstanceData, color_metallic);
    hasher.write(&bytemuck::bytes_of(instance)[placement..]);
}

/// The content signature of the frames drawn while TAA is on.
#[derive(Debug, Default)]
pub(super) struct ContentSignature {
    /// The main view's signature so far: reset at the start of every view.
    hasher: FoldHasher,
    /// Unjittered view-projection and signature of the last frame.
    last: Option<(Mat4, u64)>,
}

impl ContentSignature {
    /// Starts one view of the frame.
    pub(super) fn begin_view(&mut self) {
        self.hasher = FoldHasher::default();
    }

    /// Ends the frame drawn from the unjittered `view_proj`: whether its content differs from
    /// the last frame's, which can only be told when both were drawn from the same camera.
    pub(super) fn changed(&mut self, view_proj: Mat4) -> bool {
        let signature = self.hasher.finish();
        let changed = self
            .last
            .is_some_and(|(camera, last)| camera.abs_diff_eq(view_proj, 1e-6) && last != signature);
        self.last = Some((view_proj, signature));
        changed
    }

    /// Folds the skinned and custom-shader draws of the view, which the renderer does not keep.
    pub(super) fn fold_items(
        &mut self,
        scene: &Scene,
        skinned: &[SkinnedItem],
        shaders: &[ShaderItem],
    ) {
        let hasher = &mut self.hasher;
        for item in skinned {
            hasher.write_u64(item.mesh_id);
            fold_pod(hasher, std::slice::from_ref(&item.uniforms));
            item.pipeline.hash(hasher);
            item.tex.hash(hasher);
            hasher.write_u8(u8::from(item.cast_shadow));
        }
        for item in shaders {
            item.key.hash(hasher);
            item.pipeline.hash(hasher);
            item.tex.hash(hasher);
            fold_pod(hasher, &item.world.to_cols_array());
            if let Some(shader) = scene
                .meshes()
                .get(item.entry_index)
                .and_then(|entry| entry.shader.as_ref())
            {
                // By content, like the shader pass's module cache: a source rebuilt each frame
                // is not a change.
                hasher.write(shader.wgsl.as_bytes());
                fold_pod(hasher, &shader.uniforms);
            }
        }
    }
}

impl Renderer {
    /// Folds the draw lists of the main view into its content signature.
    pub(super) fn fold_content_signature(&mut self) {
        let hasher = &mut self.motion.signature.hasher;
        let instances = |key, range: &std::ops::Range<u32>| {
            self.batches
                .get(key)
                .and_then(|batch| {
                    batch
                        .instances
                        .get(range.start as usize..range.end as usize)
                })
                .unwrap_or_default()
        };
        for draw in &self.opaque_draws {
            draw.hash(hasher);
            for instance in instances(&draw.key, &draw.range) {
                fold_unplaced(hasher, instance);
            }
        }
        let vat = &self.vat_state;
        let vat_instances = |range: &std::ops::Range<u32>| {
            vat.instances
                .get(range.start as usize..range.end as usize)
                .unwrap_or_default()
        };
        for draw in &self.transmissive_draws {
            draw.hash(hasher);
            match draw {
                TransmissiveDraw::Mesh(mesh) => fold_pod(hasher, instances(&mesh.key, &mesh.range)),
                TransmissiveDraw::Vat(draw) => fold_pod(hasher, vat_instances(&draw.range)),
                TransmissiveDraw::Skinned(_) => {}
            }
        }
        for draw in &self.sorted_draws {
            draw.hash(hasher);
            match draw {
                SortedDraw::Mesh(mesh) => fold_pod(hasher, instances(&mesh.key, &mesh.range)),
                SortedDraw::Vat(draw) => fold_pod(hasher, vat_instances(&draw.range)),
                SortedDraw::Sprite(sprite) => {
                    let range = sprite.range.start as usize..sprite.range.end as usize;
                    fold_pod(hasher, self.sprite_instances.get(range).unwrap_or_default());
                }
                SortedDraw::Skinned(_) | SortedDraw::Shader(_) => {}
            }
        }
        for draw in &vat.opaque_draws {
            draw.hash(hasher);
            fold_pod(hasher, vat_instances(&draw.range));
        }
        for (source, uniforms) in &vat.sources {
            source.hash(hasher);
            fold_pod(hasher, std::slice::from_ref(uniforms));
        }
        self.opaque_line_draws.hash(hasher);
        self.transparent_line_draws.hash(hasher);
        self.points_draws.hash(hasher);
        self.outline_mesh_draws.hash(hasher);
        self.outline_skinned_draws.hash(hasher);
        self.shadow_draws.hash(hasher);
        fold_pod(hasher, &self.line_verts);
        fold_pod(hasher, &self.point_instances);
        fold_pod(hasher, &self.ribbon_verts);
        hasher.write_u8(u8::from(self.skybox_active));
    }

    /// Folds an opaque shadow caster outside the camera, which no draw list of the main view
    /// holds and whose placement has no motion vectors.
    pub(super) fn fold_offscreen_caster(&mut self, instance: &InstanceData) {
        if self.motion.enabled() {
            fold_pod(
                &mut self.motion.signature.hasher,
                std::slice::from_ref(instance),
            );
        }
    }
}

impl MotionHistory {
    /// Folds the skinned and custom-shader draws of the main view while TAA is on.
    pub(super) fn fold_view_items(
        &mut self,
        scene: &Scene,
        skinned: &[SkinnedItem],
        shaders: &[ShaderItem],
    ) {
        if self.enabled() {
            self.signature.fold_items(scene, skinned, shaders);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_signature_compares_frames_from_the_same_camera_only() {
        let mut signature = ContentSignature::default();
        let fold = |signature: &mut ContentSignature, value: u64| {
            signature.begin_view();
            signature.hasher.write_u64(value);
        };
        let here = Mat4::IDENTITY;
        let there = Mat4::from_translation(glam::Vec3::X);
        fold(&mut signature, 1);
        assert!(!signature.changed(here), "first frame");
        fold(&mut signature, 1);
        assert!(!signature.changed(here), "same content");
        fold(&mut signature, 2);
        assert!(signature.changed(here), "different content, same camera");
        fold(&mut signature, 3);
        assert!(
            !signature.changed(there),
            "the camera moved: not comparable"
        );
        fold(&mut signature, 3);
        assert!(!signature.changed(there));
    }

    #[test]
    fn opaque_placement_is_left_out_and_everything_else_counts() {
        let hash = |instance: &InstanceData| {
            let mut hasher = FoldHasher::default();
            fold_unplaced(&mut hasher, instance);
            hasher.finish()
        };
        let base = InstanceData::new(
            glam::Vec3::ZERO,
            glam::Vec3::ONE,
            glam::Quat::IDENTITY,
            [1.0; 3],
        );
        let moved = InstanceData::new(
            glam::Vec3::X,
            glam::Vec3::splat(2.0),
            glam::Quat::from_rotation_z(0.3),
            [1.0; 3],
        );
        assert_eq!(
            hash(&base),
            hash(&moved),
            "placement is motion, not content"
        );
        let recolored = InstanceData::new(
            glam::Vec3::ZERO,
            glam::Vec3::ONE,
            glam::Quat::IDENTITY,
            [0.5; 3],
        );
        assert_ne!(hash(&base), hash(&recolored));
        let mut glowing = base;
        glowing.pos_emissive[3] = 2.0;
        assert_ne!(
            hash(&base),
            hash(&glowing),
            "emissive shares the position vector"
        );
    }
}
