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
/// while it has room for every vertex, and rebuilt when the mesh outgrew it.
///
/// A batch without a stream stays without one, whatever UV sets `mesh` has: the stream is
/// created when an instance is first lightmapped, so a second UV set costs nothing until then.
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
) -> bool {
    let count = mesh.vertices.len();
    match stream {
        Some(buffer) if buffer.size() >= count.max(capacity) as u64 * LIGHTMAP_UV_STRIDE => {
            let uvs: Vec<[f32; 2]> = (0..count).map(|i| mesh.lightmap_uv(i)).collect();
            queue.write_buffer(buffer, 0, bytemuck::cast_slice(&uvs));
            false
        }
        Some(_) => {
            *stream = Some(create_buffer(device, mesh, capacity));
            true
        }
        None => false,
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
    use crate::mesh::InstancedMeshPass;
    use crate::{GpuContext, TargetFormats};

    /// A fan of `count` vertices under six indices, with lightmap UVs when `lightmapped`.
    fn mesh(count: u16, lightmapped: bool) -> MeshData {
        let vertices = (0..count)
            .map(|i| Vertex::new([f32::from(i), 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0]))
            .collect();
        let mesh = MeshData::new(vertices, vec![0, 1, 2, 0, 1, 2]);
        if lightmapped {
            mesh.with_lightmap_uvs(vec![[0.5, 0.5]; usize::from(count)])
        } else {
            mesh
        }
    }

    fn size(stream: &Option<wgpu::Buffer>) -> Option<u64> {
        stream.as_ref().map(wgpu::Buffer::size)
    }

    #[test]
    fn a_second_uv_set_is_not_uploaded_until_the_batch_is_lightmapped() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        // Many meshes carry a second UV set for other maps; it must not cost a stream.
        let quad = plane_mesh(1.0, 1.0).with_lightmap_uvs(vec![[0.5, 0.5]; 4]);
        let mut pass = InstancedMeshPass::new(&gpu.device, TargetFormats::default(), &quad, 1);
        assert_eq!(size(&pass.lightmap_uv_buf), None);
        pass.update_vertices(&gpu.device, &gpu.queue, &quad);
        assert_eq!(size(&pass.lightmap_uv_buf), None);

        pass.ensure_lightmap_uvs(&gpu.device, &quad);
        assert_eq!(size(&pass.lightmap_uv_buf), Some(4 * LIGHTMAP_UV_STRIDE));
    }

    #[test]
    fn sync_keeps_and_grows_the_stream_with_the_mesh() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        // `capacity` stands for the vertex buffer the stream is read beside.
        let step = |mesh: &MeshData, stream: &mut Option<wgpu::Buffer>| {
            sync(stream, &gpu.device, &gpu.queue, mesh, mesh.vertices.len());
        };

        // Without a stream there is nothing to keep up to date.
        let mut stream = None;
        step(&mesh(4, true), &mut stream);
        assert_eq!(size(&stream), None);

        let mut stream = Some(create_buffer(&gpu.device, &mesh(4, true), 4));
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
        let late = create_buffer(&gpu.device, &mesh(3, false), 4);
        assert_eq!(late.size(), 4 * LIGHTMAP_UV_STRIDE);

        // A stream that fits the mesh but not the vertex buffer is rebuilt to cover both.
        let mut short = Some(create_buffer(&gpu.device, &mesh(3, true), 3));
        sync(&mut short, &gpu.device, &gpu.queue, &mesh(3, true), 4);
        assert_eq!(size(&short), Some(4 * LIGHTMAP_UV_STRIDE));
    }

    #[test]
    fn the_stream_of_a_lightmapped_batch_follows_a_mesh_that_shrinks_and_grows_again() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        // Fewer vertices under the same index count keeps the vertex buffer and its capacity.
        let (quad, triangle) = (mesh(4, true), mesh(3, true));
        let mut pass = InstancedMeshPass::new(&gpu.device, TargetFormats::default(), &quad, 1);
        pass.ensure_lightmap_uvs(&gpu.device, &quad);

        // Growing back must not write more UVs than the stream holds; wgpu reports that overrun
        // as a validation error, which fails the test.
        let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        for mesh in [&triangle, &triangle, &quad, &triangle, &quad] {
            pass.update_vertices(&gpu.device, &gpu.queue, mesh);
            assert_eq!(size(&pass.lightmap_uv_buf), Some(4 * LIGHTMAP_UV_STRIDE));
        }
        gpu.queue.submit([]);
        let error = pollster::block_on(scope.pop());
        assert!(
            error.is_none(),
            "lightmap UV stream update failed: {error:?}"
        );
    }
}
