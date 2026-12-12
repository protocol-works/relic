//! The lightmap UV vertex stream of [`super::InstancedMeshPass`].

use relic_core::MeshData;
use wgpu::util::DeviceExt;

/// Vertices a mesh can address with its `u16` indices: the size of the shared stream bound for
/// meshes that have no lightmap UVs of their own.
pub(crate) const MAX_INDEXED_VERTICES: u64 = 1 << 16;

/// Bytes of one lightmap UV.
pub(crate) const LIGHTMAP_UV_STRIDE: u64 = std::mem::size_of::<[f32; 2]>() as u64;

/// Uploads one lightmap UV per vertex of `mesh` (see [`MeshData::lightmap_uv`]), zero-padded
/// to `capacity` vertices: the length of the vertex buffer the stream is read beside, so every
/// index that buffer can serve lands inside the stream too.
pub(crate) fn create_buffer(
    device: &wgpu::Device,
    mesh: &MeshData,
    capacity: usize,
) -> wgpu::Buffer {
    let mut uvs: Vec<[f32; 2]> = (0..mesh.vertices.len())
        .map(|i| mesh.lightmap_uv(i))
        .collect();
    uvs.resize(uvs.len().max(capacity).max(1), [0.0; 2]);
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
/// `capacity` is the length of the vertex buffer after the update. The stream is never shorter
/// than that buffer and never shrinks, so indices left over from a larger mesh still land
/// inside it.
pub(crate) fn sync(
    stream: &mut Option<wgpu::Buffer>,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mesh: &MeshData,
    capacity: usize,
) {
    let count = mesh.vertices.len();
    match stream {
        Some(buffer) if buffer.size() >= count.max(capacity) as u64 * LIGHTMAP_UV_STRIDE => {
            let uvs: Vec<[f32; 2]> = (0..count).map(|i| mesh.lightmap_uv(i)).collect();
            queue.write_buffer(buffer, 0, bytemuck::cast_slice(&uvs));
        }
        Some(_) => *stream = Some(create_buffer(device, mesh, capacity)),
        None if mesh.has_lightmap_uvs() => *stream = Some(create_buffer(device, mesh, capacity)),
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
        // `capacity` stands for the vertex buffer the stream is read beside.
        let step = |mesh: &MeshData, stream: &mut Option<wgpu::Buffer>| {
            sync(stream, &gpu.device, &gpu.queue, mesh, mesh.vertices.len());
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

    #[test]
    fn a_stream_is_never_shorter_than_the_vertex_buffer_beside_it() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        // The vertex buffer still holds four vertices, and indices from the mesh it was built
        // for may still point at the fourth, so three lightmap UVs are not enough.
        let mut stream = None;
        sync(&mut stream, &gpu.device, &gpu.queue, &mesh(3, true), 4);
        assert_eq!(stream.map(|s| s.size()), Some(4 * LIGHTMAP_UV_STRIDE));

        let late = create_buffer(&gpu.device, &mesh(3, false), 4);
        assert_eq!(late.size(), 4 * LIGHTMAP_UV_STRIDE);

        // A stream that fits the mesh but not the vertex buffer is rebuilt to cover both.
        let mut short = Some(create_buffer(&gpu.device, &mesh(3, true), 3));
        sync(&mut short, &gpu.device, &gpu.queue, &mesh(3, true), 4);
        assert_eq!(short.map(|s| s.size()), Some(4 * LIGHTMAP_UV_STRIDE));
    }
}
