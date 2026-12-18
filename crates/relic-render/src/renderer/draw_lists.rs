//! Appending draws to the renderer's per-frame draw lists, merging each into the previous one
//! when they continue the same batch.

use std::ops::Range;

use super::{GeoKey, LineDraw, MeshDraw, Renderer};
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
                if !last.gpu_indirect
                    && !draw.gpu_indirect
                    && last.key == draw.key
                    && last.pipeline == draw.pipeline
                    && last.profile == draw.profile
                    && last.tex == draw.tex
                    && last.solid == draw.solid
                    && last.range.end == draw.range.start =>
            {
                last.range.end = draw.range.end;
                last.depth_bucket = last.depth_bucket.min(draw.depth_bucket);
            }
            _ => list.push(draw),
        }
    }

    pub(super) fn push_outline_mesh_draw(
        list: &mut Vec<(GeoKey, Range<u32>)>,
        key: GeoKey,
        inst_idx: u32,
    ) {
        match list.last_mut() {
            Some((last_key, last_range)) if *last_key == key && last_range.end == inst_idx => {
                last_range.end = inst_idx + 1;
            }
            _ => list.push((key, inst_idx..inst_idx + 1)),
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
