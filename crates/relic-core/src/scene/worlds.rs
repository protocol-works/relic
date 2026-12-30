//! Lazy forward-sweep and incremental dirty-subtree world-matrix & world-visibility evaluation
//! for [`SceneGraph`].

use glam::{Mat4, Quat, Vec3};

use super::{NONE_SLOT, NodeId, SceneGraph, SceneNode, Transform, quat_bits_eq, vec3_bits_eq};

#[inline]
pub(super) fn fast_local_matrix(t: &Transform) -> Mat4 {
    let unit_scale = vec3_bits_eq(t.scale, Vec3::ONE);
    if quat_bits_eq(t.rotation, Quat::IDENTITY) {
        if unit_scale {
            Mat4::from_translation(t.position)
        } else {
            Mat4::from_cols(
                glam::Vec4::new(t.scale.x, 0.0, 0.0, 0.0),
                glam::Vec4::new(0.0, t.scale.y, 0.0, 0.0),
                glam::Vec4::new(0.0, 0.0, t.scale.z, 0.0),
                t.position.extend(1.0),
            )
        }
    } else if unit_scale {
        Mat4::from_rotation_translation(t.rotation, t.position)
    } else {
        Mat4::from_scale_rotation_translation(t.scale, t.rotation, t.position)
    }
}

#[derive(Clone, Copy)]
enum ParentMatrixKind {
    Identity,
    PureTranslation(Vec3),
    General(Mat4),
}

#[inline]
fn classify_parent_matrix(parent: &Mat4) -> ParentMatrixKind {
    if parent.x_axis == glam::Vec4::X
        && parent.y_axis == glam::Vec4::Y
        && parent.z_axis == glam::Vec4::Z
        && parent.w_axis.w.to_bits() == 1.0_f32.to_bits()
    {
        if parent.w_axis.x == 0.0 && parent.w_axis.y == 0.0 && parent.w_axis.z == 0.0 {
            ParentMatrixKind::Identity
        } else {
            ParentMatrixKind::PureTranslation(parent.w_axis.truncate())
        }
    } else {
        ParentMatrixKind::General(*parent)
    }
}

impl SceneGraph {
    /// Cached world matrices for every arena slot, indexed by [`NodeId::index`], computed lazily
    /// in one `O(n)` forward sweep and reused across subsequent queries (`O(1)`, zero allocations)
    /// until the next transform or hierarchy mutation ([`Mat4::IDENTITY`] for vacant slots).
    pub fn world_matrices_slice(&self) -> &[Mat4] {
        self.cached_worlds
            .get_or_init(|| self.compute_world_matrices())
            .as_slice()
    }

    /// Cached world-visibility flags for every arena slot, indexed by [`NodeId::index`], computed
    /// lazily in one `O(n)` forward sweep (`false` for vacant slots or nodes with a hidden
    /// ancestor).
    pub fn world_visibility_slice(&self) -> &[bool] {
        self.cached_visible
            .get_or_init(|| self.compute_world_visibility())
            .as_slice()
    }

    /// Returns whether the cached world-matrix table is currently populated and up to date.
    #[inline]
    pub fn has_cached_world_matrices(&self) -> bool {
        self.cached_worlds.get().is_some()
    }

    #[inline]
    fn compute_slot_world_cached(
        slots: &[Option<SceneNode>],
        node_origins: &[glam::DVec3],
        has_origins: bool,
        worlds: &[Mat4],
        idx: usize,
        cached_parent: &mut (usize, ParentMatrixKind),
    ) -> Mat4 {
        let Some(node) = slots.get(idx).and_then(Option::as_ref) else {
            return Mat4::IDENTITY;
        };
        let mut local = fast_local_matrix(&node.transform);
        if has_origins
            && let Some(&anchor) = node_origins.get(idx)
            && anchor != glam::DVec3::ZERO
        {
            let pos = (anchor + node.transform.position.as_dvec3()).as_vec3();
            local.w_axis = pos.extend(1.0);
        }
        match node.parent {
            None => local,
            Some(p) => {
                let pi = p.index();
                let kind = if cached_parent.0 == pi {
                    cached_parent.1
                } else if let Some(pw) = worlds.get(pi) {
                    let k = classify_parent_matrix(pw);
                    *cached_parent = (pi, k);
                    k
                } else {
                    ParentMatrixKind::Identity
                };
                match kind {
                    ParentMatrixKind::Identity => local,
                    ParentMatrixKind::PureTranslation(t) => {
                        let mut m = local;
                        m.w_axis.x += t.x;
                        m.w_axis.y += t.y;
                        m.w_axis.z += t.z;
                        m
                    }
                    ParentMatrixKind::General(pm) => pm * local,
                }
            }
        }
    }

    fn sweep_worlds_from(&self, start: usize, out: &mut [Mat4]) {
        let len = out.len().min(self.slots.len());
        let has_origins = !self.node_origins.is_empty();
        let mut cached_parent = (usize::MAX, ParentMatrixKind::Identity);
        for i in start..len {
            if cached_parent.0 == i {
                cached_parent.0 = usize::MAX;
            }
            out[i] = Self::compute_slot_world_cached(
                &self.slots,
                &self.node_origins,
                has_origins,
                out,
                i,
                &mut cached_parent,
            );
        }
    }

    fn update_dirty_subtree(&self, root: usize, out: &mut [Mat4], mut on_visit: impl FnMut(u32)) {
        if root >= out.len() {
            return;
        }
        let has_origins = !self.node_origins.is_empty();
        let mut cached_parent = (usize::MAX, ParentMatrixKind::Identity);
        out[root] = Self::compute_slot_world_cached(
            &self.slots,
            &self.node_origins,
            has_origins,
            out,
            root,
            &mut cached_parent,
        );
        let first = self.first_child.get(root).copied().unwrap_or(NONE_SLOT);
        if first == NONE_SLOT {
            return;
        }
        let mut inline_stack = [0_u32; 64];
        let mut sp = 1_usize;
        inline_stack[0] = first;
        let mut overflow: Vec<u32> = Vec::new();

        loop {
            let cur = if let Some(top) = overflow.pop() {
                top
            } else if sp > 0 {
                sp -= 1;
                inline_stack[sp]
            } else {
                break;
            };
            let cur_idx = cur as usize;
            let next_sib = self.next_sibling.get(cur_idx).copied().unwrap_or(NONE_SLOT);
            if next_sib != NONE_SLOT {
                if sp < inline_stack.len() && overflow.is_empty() {
                    inline_stack[sp] = next_sib;
                    sp += 1;
                } else {
                    overflow.push(next_sib);
                }
            }
            if cur_idx < out.len() {
                if cached_parent.0 == cur_idx {
                    cached_parent.0 = usize::MAX;
                }
                out[cur_idx] = Self::compute_slot_world_cached(
                    &self.slots,
                    &self.node_origins,
                    has_origins,
                    out,
                    cur_idx,
                    &mut cached_parent,
                );
                on_visit(cur);
            }
            let kid = self.first_child.get(cur_idx).copied().unwrap_or(NONE_SLOT);
            if kid != NONE_SLOT {
                if sp < inline_stack.len() && overflow.is_empty() {
                    inline_stack[sp] = kid;
                    sp += 1;
                } else {
                    overflow.push(kid);
                }
            }
        }
    }

    fn compute_world_matrices(&self) -> Vec<Mat4> {
        let mut out = self
            .staged_worlds
            .lock()
            .map(|mut g| std::mem::take(&mut *g))
            .unwrap_or_default();

        let len = self.slots.len();
        if !self.full_dirty && !out.is_empty() && out.len() <= len && !self.dirty_roots.is_empty() {
            if out.len() < len {
                out.resize(len, Mat4::IDENTITY);
            }
            if self.dirty_roots.len() == 1 {
                let root = self.dirty_roots[0] as usize;
                let direct_kids = self.child_counts.get(root).copied().unwrap_or(0) as usize;
                if direct_kids.saturating_mul(2) >= len {
                    self.sweep_worlds_from(root, &mut out);
                } else {
                    self.update_dirty_subtree(root, &mut out, |_| {});
                }
                return out;
            }
            if self.dirty_roots.len() <= 64 {
                let mut sorted = [0_u32; 64];
                let raw_len = self.dirty_roots.len();
                sorted[..raw_len].copy_from_slice(&self.dirty_roots);
                sorted[..raw_len].sort_unstable();
                let mut k = 0_usize;
                for idx in 0..raw_len {
                    let v = sorted[idx];
                    if k == 0 || sorted[k - 1] != v {
                        sorted[k] = v;
                        k += 1;
                    }
                }
                let mut done_mask = 0_u64;
                let max_dirty = sorted[k - 1];
                for i in 0..k {
                    if (done_mask & (1_u64 << i)) != 0 {
                        continue;
                    }
                    let tail = &sorted[i + 1..k];
                    let next_min = tail.first().copied().unwrap_or(u32::MAX);
                    self.update_dirty_subtree(sorted[i] as usize, &mut out, |desc| {
                        if desc >= next_min
                            && desc <= max_dirty
                            && let Ok(rel) = tail.binary_search(&desc)
                        {
                            done_mask |= 1_u64 << (i + 1 + rel);
                        }
                    });
                }
                return out;
            }
            let mut sorted = self.dirty_roots.clone();
            sorted.sort_unstable();
            sorted.dedup();
            let k = sorted.len();
            let mut done = vec![false; k];
            let max_dirty = sorted[k - 1];
            for i in 0..k {
                if done[i] {
                    continue;
                }
                let tail = &sorted[i + 1..k];
                let next_min = tail.first().copied().unwrap_or(u32::MAX);
                self.update_dirty_subtree(sorted[i] as usize, &mut out, |desc| {
                    if desc >= next_min
                        && desc <= max_dirty
                        && let Ok(rel) = tail.binary_search(&desc)
                    {
                        done[i + 1 + rel] = true;
                    }
                });
            }
            return out;
        }

        out.resize(len, Mat4::IDENTITY);
        self.sweep_worlds_from(0, &mut out);
        out
    }

    #[inline]
    fn compute_slot_visible(slots: &[Option<SceneNode>], vis: &[bool], idx: usize) -> bool {
        match slots.get(idx).and_then(Option::as_ref) {
            Some(node) => {
                let parent_vis = node
                    .parent
                    .and_then(|p| vis.get(p.index()).copied())
                    .unwrap_or(true);
                node.transform.visible && parent_vis
            }
            None => false,
        }
    }

    fn compute_world_visibility(&self) -> Vec<bool> {
        let mut out = self
            .staged_visible
            .lock()
            .map(|mut g| std::mem::take(&mut *g))
            .unwrap_or_default();

        let len = self.slots.len();
        if !self.full_vis_dirty
            && !out.is_empty()
            && out.len() <= len
            && !self.dirty_vis_roots.is_empty()
        {
            if out.len() < len {
                out.resize(len, false);
            }
            if self.dirty_vis_roots.len() == 1 {
                let root_idx = self.dirty_vis_roots[0] as usize;
                if root_idx < out.len() {
                    let new_vis = Self::compute_slot_visible(&self.slots, &out, root_idx);
                    if out[root_idx] != new_vis {
                        let _ = self.for_each_slot_in_subtree(root_idx, |slot_idx| {
                            if slot_idx < out.len() {
                                out[slot_idx] =
                                    Self::compute_slot_visible(&self.slots, &out, slot_idx);
                            }
                            true
                        });
                    }
                }
                return out;
            }
            let mut sorted = self.dirty_vis_roots.clone();
            sorted.sort_unstable();
            sorted.dedup();
            for &root in &sorted {
                let root_idx = root as usize;
                if root_idx < out.len() {
                    let new_vis = Self::compute_slot_visible(&self.slots, &out, root_idx);
                    if out[root_idx] != new_vis {
                        let _ = self.for_each_slot_in_subtree(root_idx, |slot_idx| {
                            if slot_idx < out.len() {
                                out[slot_idx] =
                                    Self::compute_slot_visible(&self.slots, &out, slot_idx);
                            }
                            true
                        });
                    }
                }
            }
            return out;
        }

        out.resize(len, false);
        let mut cached_parent = (usize::MAX, true);
        for i in 0..len {
            let Some(node) = self.slots[i].as_ref() else {
                out[i] = false;
                continue;
            };
            if !node.transform.visible {
                out[i] = false;
                continue;
            }
            out[i] = match node.parent {
                None => true,
                Some(p) => {
                    let pi = p.index();
                    if cached_parent.0 == pi {
                        cached_parent.1
                    } else if pi < i {
                        let pv = out[pi];
                        cached_parent = (pi, pv);
                        pv
                    } else {
                        true
                    }
                }
            };
        }
        out
    }

    /// World matrices for every arena slot, indexed by [`NodeId::index`], in one O(n) sweep
    /// ([`Mat4::IDENTITY`] for vacant slots). Prefer [`Self::world_matrices_slice`] in hot paths
    /// to borrow the dirty-tracked cache without copying.
    pub fn world_matrices(&self) -> Vec<Mat4> {
        self.world_matrices_slice().to_vec()
    }

    /// Transforms a local box (`position`, `rotation`, `scale`) by `parent`'s world matrix,
    /// returning its world `(position, rotation, scale)`.
    pub fn transform_box(
        &self,
        parent: NodeId,
        local_pos: Vec3,
        local_rot: Quat,
        local_scale: Vec3,
    ) -> (Vec3, Quat, Vec3) {
        let world = self.world_matrix(parent)
            * Mat4::from_scale_rotation_translation(local_scale, local_rot, local_pos);
        let (scale, rot, pos) = world.to_scale_rotation_translation();
        (pos, rot, scale)
    }
}
