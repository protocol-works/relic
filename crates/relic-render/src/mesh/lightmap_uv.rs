//! The lightmap UV vertex stream of [`super::InstancedMeshPass`].

use relic_core::MeshData;
use wgpu::util::DeviceExt;

/// Vertices a mesh can address with its `u16` indices: the size of the shared stream bound for
/// meshes that have no lightmap UVs of their own.
pub(crate) const MAX_INDEXED_VERTICES: u64 = 1 << 16;

/// Bytes of one lightmap UV.
pub(crate) const LIGHTMAP_UV_STRIDE: u64 = std::mem::size_of::<[f32; 2]>() as u64;

/// Uploads one lightmap UV per vertex of `mesh` (see [`MeshData::lightmap_uv`]).
pub(crate) fn create_buffer(device: &wgpu::Device, mesh: &MeshData) -> wgpu::Buffer {
    let count = mesh.vertices.len().max(1);
    let uvs: Vec<[f32; 2]> = (0..count).map(|i| mesh.lightmap_uv(i)).collect();
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("relic-mesh-lightmap-uvs"),
        contents: bytemuck::cast_slice(&uvs),
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
    })
}

/// Brings `stream` up to date with `mesh` after its vertices were replaced: rewritten in place
/// while it has room for every vertex, rebuilt when the mesh outgrew it, and created when the
/// mesh gained lightmap UVs.
///
/// Like the vertex buffer beside it, the stream never shrinks, so indices left over from a
/// larger mesh still land inside it.
pub(crate) fn sync(
    stream: &mut Option<wgpu::Buffer>,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mesh: &MeshData,
) {
    let count = mesh.vertices.len().max(1);
    match stream {
        Some(buffer) if buffer.size() >= count as u64 * LIGHTMAP_UV_STRIDE => {
            let uvs: Vec<[f32; 2]> = (0..count).map(|i| mesh.lightmap_uv(i)).collect();
            queue.write_buffer(buffer, 0, bytemuck::cast_slice(&uvs));
        }
        Some(_) => *stream = Some(create_buffer(device, mesh)),
        None if mesh.has_lightmap_uvs() => *stream = Some(create_buffer(device, mesh)),
        None => {}
    }
}

/// A zeroed stream long enough for any mesh, bound when a batch has no lightmap UVs.
pub(crate) fn create_empty_buffer(device: &wgpu::Device) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("relic-mesh-no-lightmap-uvs"),
        size: MAX_INDEXED_VERTICES * LIGHTMAP_UV_STRIDE,
        usage: wgpu::BufferUsages::VERTEX,
        mapped_at_creation: false,
    })
}

#[cfg(test)]
mod tests {
    use relic_core::{Vertex, plane_mesh};

    use super::*;
    use crate::GpuContext;

    /// A fan of `count` vertices with lightmap UVs when `lightmapped`.
    fn mesh(count: u16, lightmapped: bool) -> MeshData {
        let vertices = (0..count)
            .map(|i| Vertex::new([f32::from(i), 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0]))
            .collect();
        let mesh = MeshData::new(vertices, vec![0, 1, 2]);
        if lightmapped {
            mesh.with_lightmap_uvs(vec![[0.5, 0.5]; usize::from(count)])
        } else {
            mesh
        }
    }

    #[test]
    fn sync_creates_keeps_and_grows_the_stream_with_the_mesh() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let size = |stream: &Option<wgpu::Buffer>| stream.as_ref().map(wgpu::Buffer::size);
        let mut stream = None;
        let step = |mesh: &MeshData, stream: &mut Option<wgpu::Buffer>| {
            sync(stream, &gpu.device, &gpu.queue, mesh);
        };

        // A mesh without lightmap UVs needs no stream of its own.
        step(&plane_mesh(1.0, 1.0), &mut stream);
        assert_eq!(size(&stream), None);

        // Gaining lightmap UVs creates one UV per vertex.
        step(&mesh(4, true), &mut stream);
        assert_eq!(size(&stream), Some(4 * LIGHTMAP_UV_STRIDE));

        // A smaller mesh is rewritten in place: leftover indices must stay inside the stream.
        step(&mesh(3, true), &mut stream);
        assert_eq!(size(&stream), Some(4 * LIGHTMAP_UV_STRIDE));

        // A larger mesh gets a stream that holds all of it.
        step(&mesh(6, true), &mut stream);
        assert_eq!(size(&stream), Some(6 * LIGHTMAP_UV_STRIDE));

        // Once a batch has a stream it keeps one, read through the first UV set if need be.
        step(&mesh(6, false), &mut stream);
        assert_eq!(size(&stream), Some(6 * LIGHTMAP_UV_STRIDE));
    }
}
