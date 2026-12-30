//! Per-bone blend-weight masks ([`BoneMask`]) for layered skeletal animation.

use crate::rig::Rig;

/// Per-bone blend-weight mask (`0.0..=1.0`) for partial-body animation layers (such as lower-body
/// locomotion composed with upper-body aim, carry, reload, or gesture layers).
#[derive(Clone, Debug, PartialEq)]
pub struct BoneMask {
    weights: Vec<f32>,
}

impl BoneMask {
    /// Creates a mask of `bone_count` entries initialized to `weight` (clamped to `0.0..=1.0`).
    pub fn all(bone_count: usize, weight: f32) -> Self {
        Self {
            weights: vec![sanitize_weight(weight); bone_count],
        }
    }

    /// Creates an all-zero mask of `bone_count` bones.
    pub fn zeros(bone_count: usize) -> Self {
        Self::all(bone_count, 0.0)
    }

    /// Creates an all-one mask of `bone_count` bones.
    pub fn ones(bone_count: usize) -> Self {
        Self::all(bone_count, 1.0)
    }

    /// Builds a mask selecting `root_joint` and all of its descendants in `rig` with `weight`
    /// (clamped to `0.0..=1.0`), leaving all joints outside the subtree at `0.0`.
    pub fn from_subtree(rig: &Rig, root_joint: usize, weight: f32) -> Self {
        Self::from_branch(rig, root_joint, weight, 0.0)
    }

    /// Builds a mask initialized to `default_weight` everywhere except `branch_root` and all of its
    /// descendants in `rig`, which receive `branch_weight` in a single topological pass.
    pub fn from_branch(
        rig: &Rig,
        branch_root: usize,
        branch_weight: f32,
        default_weight: f32,
    ) -> Self {
        let mut mask = Self::all(rig.bone_count(), default_weight);
        mask.set_branch_weight(rig, branch_root, branch_weight);
        mask
    }

    /// Number of bone weights stored.
    #[inline]
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    /// Whether the mask has zero entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    /// Weight for `bone` (`0.0` if out of range).
    #[inline]
    pub fn weight(&self, bone: usize) -> f32 {
        self.weights.get(bone).copied().unwrap_or(0.0)
    }

    /// Underlying per-bone weight slice.
    #[inline]
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// Sets `bone`'s blend weight (clamped to `0.0..=1.0`).
    pub fn set_weight(&mut self, bone: usize, weight: f32) {
        if let Some(slot) = self.weights.get_mut(bone) {
            *slot = sanitize_weight(weight);
        }
    }

    /// Builder override setting `bone`'s blend weight (clamped to `0.0..=1.0`).
    #[must_use]
    pub fn with_weight(mut self, bone: usize, weight: f32) -> Self {
        self.set_weight(bone, weight);
        self
    }

    /// Sets `weight` on `root_joint` and all of its descendants in `rig` in `O(bones)`.
    #[inline]
    pub fn set_subtree_weight(&mut self, rig: &Rig, root_joint: usize, weight: f32) {
        self.set_branch_weight(rig, root_joint, weight);
    }

    /// Builder override setting `weight` on `root_joint` and all of its descendants in `rig`.
    #[must_use]
    pub fn with_subtree(mut self, rig: &Rig, root_joint: usize, weight: f32) -> Self {
        self.set_branch_weight(rig, root_joint, weight);
        self
    }

    /// Returns the complementary mask (`1.0 - weight(i)` for every joint).
    #[must_use]
    pub fn inverted(&self) -> Self {
        Self {
            weights: self
                .weights
                .iter()
                .map(|&w| (1.0 - w).clamp(0.0, 1.0))
                .collect(),
        }
    }

    /// Sets `weight` on `branch_root` and all of its descendants in `rig` in `O(bones)`.
    pub fn set_branch_weight(&mut self, rig: &Rig, branch_root: usize, weight: f32) {
        let n = rig.bone_count().min(self.weights.len());
        if branch_root >= n {
            return;
        }
        let w = sanitize_weight(weight);
        // Temporary bitset via sign-free stack u64 for <= 64 bones.
        if n <= 64 {
            let mut in_branch = 1_u64 << branch_root;
            self.weights[branch_root] = w;
            for b in (branch_root + 1)..n {
                if let Some(p) = rig.parent(b)
                    && (in_branch & (1_u64 << p)) != 0
                {
                    in_branch |= 1_u64 << b;
                    self.weights[b] = w;
                }
            }
        } else {
            self.weights[branch_root] = w;
            for b in (branch_root + 1)..n {
                if rig.is_ancestor(branch_root, b) {
                    self.weights[b] = w;
                }
            }
        }
    }
}

#[inline]
fn sanitize_weight(weight: f32) -> f32 {
    if weight.is_finite() {
        weight.clamp(0.0, 1.0)
    } else {
        0.0
    }
}
