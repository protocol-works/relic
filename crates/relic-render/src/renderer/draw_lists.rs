//! Appending draws to the renderer's per-frame draw lists, merging each into the previous one
//! when they continue the same batch.

use std::ops::Range;

use super::batch_arena::BatchId;
use super::{LineDraw, MeshDraw, Renderer};
use crate::line::LineBlend;

impl Renderer {
    pub(super) fn push_line_draw(
        opaque: &mut Vec<LineDraw>,
        transparent: &mut Vec<LineDraw>,
        range: Range<u32>,
        blend: LineBlend,
        depth_write: bool,
    ) {
        if range.is_empty() {
            return;
        }
        let list = if blend == LineBlend::Opaque {
            opaque
        } else {
            transparent
        };
        match list.last_mut() {
            Some(last)
                if last.range.end == range.start
                    && last.blend == blend
                    && last.depth_write == depth_write =>
            {
                last.range.end = range.end;
            }
            _ => list.push(LineDraw {
                range,
                blend,
                depth_write,
            }),
        }
    }

    pub(super) fn push_mesh_draw(list: &mut Vec<MeshDraw>, draw: MeshDraw) {
        match list.last_mut() {
            Some(last)
                if !last.is_gpu_indirect()
                    && !draw.is_gpu_indirect()
                    && last.batch_id == draw.batch_id
                    && last.pipeline == draw.pipeline
                    && last.profile == draw.profile
                    && last.tex == draw.tex
                    && last.tbdr_tier == draw.tbdr_tier
                    && last.solid == draw.solid
                    && last.range.end == draw.range.start =>
            {
                last.range.end = draw.range.end;
                last.depth_bucket = last.depth_bucket.min(draw.depth_bucket);
                last.coarse_depth_bucket =
                    super::opaque::coarse_opaque_depth_bucket(last.depth_bucket);
                last.world_aabb = super::opaque::union_opt_aabb(last.world_aabb, draw.world_aabb);
            }
            _ => list.push(draw),
        }
    }

    pub(super) fn push_outline_mesh_draw(
        list: &mut Vec<(BatchId, Range<u32>)>,
        batch_id: BatchId,
        inst_idx: u32,
    ) {
        match list.last_mut() {
            Some((last_id, last_range)) if *last_id == batch_id && last_range.end == inst_idx => {
                last_range.end = inst_idx + 1;
            }
            _ => list.push((batch_id, inst_idx..inst_idx + 1)),
        }
    }

    #[cfg(feature = "skinned")]
    pub(super) fn push_outline_skinned_draw(list: &mut Vec<Range<usize>>, idx: usize) {
        match list.last_mut() {
            Some(last) if last.end == idx => {
                last.end = idx + 1;
            }
            _ => list.push(idx..idx + 1),
        }
    }
}
