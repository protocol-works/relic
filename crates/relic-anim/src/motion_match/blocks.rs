//! Storage of the normalized features of a [`super::MotionDatabase`] for searching: eight
//! consecutive frames side by side, and boxes around every such block, and around every eight
//! blocks, to skip them unread.

use super::MOTION_FEATURE_DIM;

/// Frames per block, blocks per group, and groups per run.
pub(super) const LANES: usize = 8;

/// Leading dimensions (the trajectory) after which a frame or block is given up if it already
/// costs too much.
const LEADING_DIMS: usize = 12;
/// The dimensions that usually weigh most come first.
const TRAJECTORY_POSITION_DIMS: usize = 6;

type Row = [f32; LANES];

/// One feature per lane, stored dimension by dimension.
#[derive(Clone, Copy, Debug, PartialEq)]
struct FeatureBlock([Row; MOTION_FEATURE_DIM]);

/// Eight boxes side by side: the smallest and largest value of every dimension over the frames
/// each of them holds. A lane without frames holds an empty box, which is infinitely far away.
#[derive(Clone, Copy, Debug, PartialEq)]
struct BoxRow([[Row; 2]; MOTION_FEATURE_DIM]);

impl BoxRow {
    const EMPTY: Self =
        Self([[[f32::INFINITY; LANES], [f32::NEG_INFINITY; LANES]]; MOTION_FEATURE_DIM]);

    /// For every lane, a cost none of the frames in its box is below.
    ///
    /// Each term is at most the frame's own, and rounding keeps that order when terms are squared
    /// and added in the same sequence as in [`FeatureBlocks::costs`], so the bound holds exactly.
    /// It stops early, with smaller bounds, once all of them reach `cutoff`.
    #[inline]
    fn lower_bounds(&self, query: &[f32; MOTION_FEATURE_DIM], cutoff: f32) -> Row {
        let mut sum = [0.0_f32; LANES];
        for (d, ([lo, hi], &q)) in self.0.iter().zip(query).enumerate() {
            if (d == TRAJECTORY_POSITION_DIMS || d == LEADING_DIMS) && all_reach(&sum, cutoff) {
                break;
            }
            for lane in 0..LANES {
                let outside = (lo[lane] - q).max(q - hi[lane]).max(0.0);
                sum[lane] += outside * outside;
            }
        }
        sum
    }

    fn include(&mut self, lane: usize, dim: usize, value: f32) {
        let [los, his] = &mut self.0[dim];
        los[lane] = los[lane].min(value);
        his[lane] = his[lane].max(value);
    }
}

#[inline]
fn all_reach(costs: &Row, cutoff: f32) -> bool {
    costs.iter().fold(true, |all, &cost| all & (cost >= cutoff))
}

/// Normalized features of all frames, in frame order.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct FeatureBlocks {
    len: usize,
    blocks: Vec<FeatureBlock>,
    /// Per group, the boxes of its blocks.
    block_boxes: Vec<BoxRow>,
    /// Per run, the boxes of its groups.
    group_boxes: Vec<BoxRow>,
}

/// Squared distances of the frames of one block to a query.
pub(super) struct BlockCosts {
    /// Over the leading dimensions only.
    pub(super) leading: Row,
    /// Over all dimensions.
    pub(super) full: Row,
}

impl FeatureBlocks {
    pub(super) fn new(features: impl ExactSizeIterator<Item = [f32; MOTION_FEATURE_DIM]>) -> Self {
        let len = features.len();
        let mut blocks =
            vec![FeatureBlock([[0.0; LANES]; MOTION_FEATURE_DIM]); len.div_ceil(LANES)];
        let mut block_boxes = vec![BoxRow::EMPTY; blocks.len().div_ceil(LANES)];
        let mut group_boxes = vec![BoxRow::EMPTY; block_boxes.len().div_ceil(LANES)];
        for (frame, feature) in features.enumerate() {
            let block = frame / LANES;
            let group = block / LANES;
            for (d, &value) in feature.iter().enumerate() {
                blocks[block].0[d][frame % LANES] = value;
                block_boxes[group].include(block % LANES, d, value);
                group_boxes[group / LANES].include(group % LANES, d, value);
            }
        }
        Self {
            len,
            blocks,
            block_boxes,
            group_boxes,
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.len
    }

    /// The feature of one frame.
    pub(super) fn feature(&self, frame: usize) -> Option<[f32; MOTION_FEATURE_DIM]> {
        if frame >= self.len {
            return None;
        }
        let block = self.blocks.get(frame / LANES)?;
        Some(block.0.map(|row| row[frame % LANES]))
    }

    /// Hands `visit` every block, in frame order, that may hold a frame below the cutoff, and those
    /// in `always`. `visit` returns the cutoff for the blocks after it, which starts at `cutoff`.
    #[inline]
    pub(super) fn visit_below(
        &self,
        query: &[f32; MOTION_FEATURE_DIM],
        mut cutoff: f32,
        always: [Option<usize>; 2],
        mut visit: impl FnMut(usize, f32) -> f32,
    ) {
        let always_group = always.map(|block| block.map(|block| block / LANES));
        for (run, group_boxes) in self.group_boxes.iter().enumerate() {
            let group_bounds = group_boxes.lower_bounds(query, cutoff);
            for (lane, &group_bound) in group_bounds.iter().enumerate() {
                let group = run * LANES + lane;
                if group_bound >= cutoff && !always_group.contains(&Some(group)) {
                    continue;
                }
                let Some(block_boxes) = self.block_boxes.get(group) else {
                    break;
                };
                let block_bounds = block_boxes.lower_bounds(query, cutoff);
                for (lane, &block_bound) in block_bounds.iter().enumerate() {
                    let block = group * LANES + lane;
                    if block >= self.blocks.len() {
                        break;
                    }
                    if block_bound < cutoff || always.contains(&Some(block)) {
                        cutoff = visit(block, cutoff);
                    }
                }
            }
        }
    }

    /// Costs of the frames of block `block`, or `None` if all of them reach `cutoff` within the
    /// leading dimensions. Lanes past the last frame hold meaningless costs.
    #[inline]
    pub(super) fn costs(
        &self,
        block: usize,
        query: &[f32; MOTION_FEATURE_DIM],
        cutoff: f32,
    ) -> Option<BlockCosts> {
        let rows = &self.blocks.get(block)?.0;
        let mut sum = [0.0_f32; LANES];
        for (row, &q) in rows[..LEADING_DIMS].iter().zip(query) {
            for lane in 0..LANES {
                let diff = q - row[lane];
                sum[lane] += diff * diff;
            }
        }
        if all_reach(&sum, cutoff) {
            return None;
        }
        let leading = sum;
        for (row, &q) in rows[LEADING_DIMS..].iter().zip(&query[LEADING_DIMS..]) {
            for lane in 0..LANES {
                let diff = q - row[lane];
                sum[lane] += diff * diff;
            }
        }
        Some(BlockCosts { leading, full: sum })
    }
}
