//! Retained instance buffers: an [`InstancedMeshPass`] whose instances stay on the GPU across
//! frames and are rewritten a slice at a time, instead of being uploaded whole every frame.

use super::{InstanceData, InstancedMeshPass};

impl InstancedMeshPass {
    /// Whether the instance buffer is kept across frames. A retained pass ignores the instances
    /// handed to [`Self::upload_lit_ibl`], which then only binds the camera and lighting.
    #[inline]
    pub(crate) fn is_retained(&self) -> bool {
        self.retained
    }

    /// Keeps `count` instances across frames. Returns `true` when the buffer was reallocated,
    /// which loses what it held: write every instance again.
    pub(crate) fn retain_instances(&mut self, device: &wgpu::Device, count: usize) -> bool {
        let reallocated = !self.retained || count > self.capacity;
        if !self.retained {
            self.invalidate_uploaded_cache();
        }
        self.retained = true;
        self.ensure_capacity(device, count);
        self.count = count as u32;
        reallocated
    }

    /// Overwrites the retained instances starting at slot `first`. Instances past
    /// [`Self::count`] are dropped.
    pub(crate) fn write_instances(
        &self,
        queue: &wgpu::Queue,
        first: usize,
        instances: &[InstanceData],
    ) {
        let end = (first + instances.len()).min(self.count as usize);
        if first >= end {
            return;
        }
        queue.write_buffer(
            &self.instance_buf,
            (first * std::mem::size_of::<InstanceData>()) as u64,
            bytemuck::cast_slice(&instances[..end - first]),
        );
    }
}
