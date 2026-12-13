//! Lightmap UV streams of [`VatMeshPass`]: the second UV set of a lightmapped VAT surface, one
//! UV per vertex of its subdivided carrier grid.

use wgpu::util::DeviceExt;

use super::{VatCarrierKey, VatMeshPass};
use crate::mesh::lightmap_uv::LIGHTMAP_UV_STRIDE;

/// One uploaded lightmap UV stream and the frame it was last drawn in.
#[derive(Debug)]
pub(super) struct CachedLightmapUvs {
    buffer: wgpu::Buffer,
    pub(super) last_used_frame: u64,
}

impl VatCarrierKey {
    /// Draws the grid with the lightmap UV stream `id` (`0` for none) beside it.
    #[inline]
    #[must_use]
    pub fn with_lightmap_uvs(mut self, id: u32) -> Self {
        self.lightmap_uvs = id;
        self
    }

    /// The grid alone: what the vertex and index buffers, shadows and outlines are keyed by.
    #[inline]
    #[must_use]
    pub fn grid(self) -> Self {
        self.with_lightmap_uvs(0)
    }
}

impl VatMeshPass {
    /// Uploads the lightmap UV stream `key.lightmap_uvs` on first use, stamping `frame` for
    /// eviction by [`Self::evict_stale`]. `uvs` is asked for one UV per vertex of the grid, row
    /// by row, only when the stream is not on the GPU yet; a short answer is zero-padded.
    ///
    /// An id names one set of UVs: reuse it only for the same contents. Id `0` uploads nothing.
    pub fn ensure_lightmap_uvs(
        &mut self,
        device: &wgpu::Device,
        key: VatCarrierKey,
        frame: u64,
        uvs: impl FnOnce() -> Vec<[f32; 2]>,
    ) {
        if key.lightmap_uvs == 0 {
            return;
        }
        let stream = self
            .lightmap_streams
            .entry(key.lightmap_uvs)
            .or_insert_with(|| {
                let mut uvs = uvs();
                uvs.resize(key.vertex_count() as usize, [0.0; 2]);
                let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("relic-vat-lightmap-uvs"),
                    contents: bytemuck::cast_slice(&uvs),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                CachedLightmapUvs {
                    buffer,
                    last_used_frame: frame,
                }
            });
        stream.last_used_frame = frame;
    }

    /// Number of lightmap UV streams on the GPU.
    #[cfg(test)]
    pub(crate) fn lightmap_uv_stream_count(&self) -> usize {
        self.lightmap_streams.len()
    }

    /// Marks the stream of `key` as drawn in `frame`.
    pub(super) fn stamp_lightmap_uvs(&mut self, key: VatCarrierKey, frame: u64) {
        if let Some(stream) = self.lightmap_streams.get_mut(&key.lightmap_uvs) {
            stream.last_used_frame = frame;
        }
    }

    /// The stream of `key`, if it has one that covers every vertex of the grid.
    pub(super) fn lightmap_uv_stream(&self, key: VatCarrierKey) -> Option<&wgpu::Buffer> {
        let stream = self.lightmap_streams.get(&key.lightmap_uvs)?;
        (stream.buffer.size() >= key.vertex_count() * LIGHTMAP_UV_STRIDE).then_some(&stream.buffer)
    }
}
