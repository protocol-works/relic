//! Grid tessellation, GPU texture allocation, and light/shadow extraction helpers for
//! [`super::DeformableSurfacePass`].

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use relic_core::Scene;
use wgpu::util::DeviceExt;

use super::MAX_DEFORMABLE_LOCAL_LIGHTS;
use crate::shadow::GpuShadowSlot;

/// Static 2D normalized `[0, 1]^2` grid vertex (8 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct DeformableGridVertex {
    pub(super) grid_uv: [f32; 2],
}

impl DeformableGridVertex {
    pub(super) const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[wgpu::VertexAttribute {
            offset: 0,
            shader_location: 0,
            format: wgpu::VertexFormat::Float32x2,
        }],
    };
}

const _: () = assert!(std::mem::size_of::<DeformableGridVertex>() == 8);

#[derive(Debug)]
pub(super) struct DeformableGridMesh {
    pub(super) subdivisions: u32,
    pub(super) vertex_buf: wgpu::Buffer,
    pub(super) index_buf: wgpu::Buffer,
    pub(super) index_count: u32,
}

#[derive(Debug)]
pub(super) struct DeformableGpuMaps {
    pub(super) resolution: u32,
    pub(super) height_tex: wgpu::Texture,
    pub(super) height_view: wgpu::TextureView,
    pub(super) slope_tex: wgpu::Texture,
    pub(super) slope_view: wgpu::TextureView,
    pub(super) state_tex: wgpu::Texture,
    pub(super) state_view: wgpu::TextureView,
}

pub(super) fn build_grid_mesh(device: &wgpu::Device, subdivisions: u32) -> DeformableGridMesh {
    let n = subdivisions.max(2);
    let stride = n + 1;
    let inv_n = 1.0 / (n as f32);

    let mut vertices = Vec::with_capacity((stride * stride) as usize);
    for iz in 0..=n {
        let v = (iz as f32) * inv_n;
        for ix in 0..=n {
            let u = (ix as f32) * inv_n;
            vertices.push(DeformableGridVertex { grid_uv: [u, v] });
        }
    }

    let mut indices = Vec::with_capacity((n * n * 6) as usize);
    for iz in 0..n {
        let row0 = iz * stride;
        let row1 = (iz + 1) * stride;
        for ix in 0..n {
            let a = row0 + ix;
            let b = row0 + ix + 1;
            let c = row1 + ix;
            let d = row1 + ix + 1;
            if (ix + iz) & 1 == 0 {
                indices.extend_from_slice(&[a, c, b, b, c, d]);
            } else {
                indices.extend_from_slice(&[a, c, d, a, d, b]);
            }
        }
    }

    let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("relic-deformable-surface-vb"),
        contents: bytemuck::cast_slice(&vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("relic-deformable-surface-ib"),
        contents: bytemuck::cast_slice(&indices),
        usage: wgpu::BufferUsages::INDEX,
    });

    DeformableGridMesh {
        subdivisions: n,
        vertex_buf,
        index_buf,
        index_count: indices.len() as u32,
    }
}

pub(super) fn allocate_gpu_maps(device: &wgpu::Device, resolution: u32) -> DeformableGpuMaps {
    let size = wgpu::Extent3d {
        width: resolution,
        height: resolution,
        depth_or_array_layers: 1,
    };
    let make = |label: &str, format: wgpu::TextureFormat| {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    };
    let (height_tex, height_view) =
        make("relic-deformable-height-rg8", wgpu::TextureFormat::Rg8Unorm);
    let (slope_tex, slope_view) = make(
        "relic-deformable-slope-rg16f",
        wgpu::TextureFormat::Rg16Float,
    );
    let (state_tex, state_view) = make(
        "relic-deformable-state-rgba8",
        wgpu::TextureFormat::Rgba8Unorm,
    );
    DeformableGpuMaps {
        resolution,
        height_tex,
        height_view,
        slope_tex,
        slope_view,
        state_tex,
        state_view,
    }
}

pub(super) fn extract_directional_csm_slots(
    lighting: &crate::mesh::SceneLighting,
) -> ([GpuShadowSlot; 4], u32) {
    let mut slots = [GpuShadowSlot::default(); 4];
    if lighting.shadow_count == 0 {
        return (slots, 0);
    }
    for light in &lighting.lights {
        if light.pos_kind[3].abs() < 0.5 && light.spot_shadow[2] >= 0.0 {
            let first = light.spot_shadow[2].round() as usize;
            let count = (light.spot_shadow[0].round() as usize).clamp(1, 4);
            let avail = (lighting.shadow_count as usize).saturating_sub(first);
            let n = count.min(avail).min(4);
            slots[..n].copy_from_slice(&lighting.shadows[first..first + n]);
            return (slots, n as u32);
        }
    }
    (slots, 0)
}

pub(super) fn extract_nearest_point_lights(
    scene: &Scene,
    center_xz: [f32; 2],
    base_y: f32,
    origin_shift: Vec3,
) -> (
    [[f32; 4]; MAX_DEFORMABLE_LOCAL_LIGHTS],
    [[f32; 4]; MAX_DEFORMABLE_LOCAL_LIGHTS],
    usize,
) {
    let mut pos_out = [[0.0_f32; 4]; MAX_DEFORMABLE_LOCAL_LIGHTS];
    let mut col_out = [[0.0_f32; 4]; MAX_DEFORMABLE_LOCAL_LIGHTS];
    let patch_center = Vec3::new(center_xz[0], base_y, center_xz[1]);

    let mut candidates: [(f32, usize); MAX_DEFORMABLE_LOCAL_LIGHTS] =
        [(f32::INFINITY, 0); MAX_DEFORMABLE_LOCAL_LIGHTS];
    let mut count = 0_usize;

    for (idx, light) in scene.point_lights().iter().enumerate() {
        if light.intensity <= 0.0 || light.range <= 0.05 {
            continue;
        }
        let d2 = light.position.distance_squared(patch_center);
        if count < MAX_DEFORMABLE_LOCAL_LIGHTS {
            candidates[count] = (d2, idx);
            count += 1;
        } else if let Some((worst_slot, &(worst_d2, _))) = candidates
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.0.total_cmp(&b.1.0))
            && d2 < worst_d2
        {
            candidates[worst_slot] = (d2, idx);
        }
    }

    candidates[..count].sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let lights = scene.point_lights();
    for (slot, &(_, idx)) in candidates[..count].iter().enumerate() {
        let l = &lights[idx];
        let p = l.position - origin_shift;
        let range = l.range.max(0.1);
        pos_out[slot] = [p.x, p.y, p.z, 1.0 / range];
        col_out[slot] = [
            l.color[0] * l.intensity,
            l.color[1] * l.intensity,
            l.color[2] * l.intensity,
            range,
        ];
    }
    (pos_out, col_out, count)
}
