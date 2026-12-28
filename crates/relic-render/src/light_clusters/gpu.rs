//! Finer-grid WebGPU compute light-cluster & 1D Z-bin binner (`#[cfg(feature = "compute")]`).
//!
//! Uses only baseline WebGPU compute (`wgpu::Features::empty()`, `1` dynamic-offset uniform buffer
//! `<= 9.3 KiB < 16 KiB`, `1` write-only `Rgba32Uint` storage texture `<= 2048 × 2048`, and `0`
//! storage buffers). Replaces CPU tile/slice rasterization and the `1.34 MB` `queue.write_texture`
//! upload with a `< 9.3 KiB` uniform write and a single 32-thread-workgroup compute dispatch while
//! cutting per-tile screen area by `7.1×` (`128 × 72 × 64` + `512` Z-bins vs CPU `48 × 27 × 64`).

use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use relic_core::Camera;

use crate::context::supports_compute;
use crate::mesh::{GpuLight, MAX_LIGHTS};
use crate::upload::BufferUploader;

use super::gpu_wgsl::LIGHT_CLUSTER_BIN_WGSL;
use super::stereo::collect_stereo_spheres;
use super::{
    DepthSlices, Lens, SLICE_COLS, SLICE_ROWS, SLICES, TILE_PAD, Z_BIN_ROWS, Z_BINS, mask_of_first,
    range_sphere,
};

/// Screen tiles per row on the GPU compute finer cluster grid (`16:9`, `128 * 8 = 1024 <= 2048`).
pub(crate) const GPU_TILES_X: usize = 128;
/// Screen tiles per column on the GPU compute finer cluster grid (`16:9`, `72 * 8 + 2 = 578 <= 2048`).
pub(crate) const GPU_TILES_Y: usize = 72;
/// `Rgba32Uint` storage-texture width (`8` depth slices packed horizontally).
pub(crate) const GPU_TEX_WIDTH: u32 = (GPU_TILES_X * SLICE_COLS) as u32;
/// `Rgba32Uint` storage-texture height (`8` depth-slice rows plus `2` Z-bin rows).
pub(crate) const GPU_TEX_HEIGHT: u32 = (GPU_TILES_Y * SLICE_ROWS + Z_BIN_ROWS) as u32;

const RING_SLOTS: u32 = 16;
const FINITE_OPEN_SLAB: f32 = 1.0e30;

const _: () = assert!(GPU_TEX_WIDTH <= 2048 && GPU_TEX_HEIGHT <= 2048);
const _: () = assert!(GPU_TILES_X.div_ceil(8) * GPU_TILES_Y.div_ceil(4) * 32 >= Z_BINS);

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct GpuClusterSphere {
    left_xyzr: [f32; 4],
    right_xyz: [f32; 4],
    depth_span: [f32; 4],
    bins: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct GpuClusterBinUniforms {
    everywhere: [u32; 4],
    grid_counts: [u32; 4],
    flags: [u32; 4],
    left_inv_proj: [f32; 4],
    right_inv_proj: [f32; 4],
    clip_planes: [f32; 4],
    tile_inv_pad: [f32; 4],
    slab_depths: [[f32; 4]; SLICES],
    spheres: [GpuClusterSphere; MAX_LIGHTS],
}

const _: () = assert!(std::mem::size_of::<GpuClusterSphere>() == 64);
const _: () = assert!(std::mem::size_of::<GpuClusterSphere>().is_multiple_of(16));
const _: () = assert!(std::mem::size_of::<GpuClusterBinUniforms>() == 9_328);
const _: () = assert!(std::mem::size_of::<GpuClusterBinUniforms>().is_multiple_of(16));
const _: () = assert!(std::mem::size_of::<GpuClusterBinUniforms>() <= 16_384);

/// Returns `true` when `device` supports running the GPU compute cluster binner.
#[inline]
pub(crate) fn supports_gpu_light_clusters(device: &wgpu::Device) -> bool {
    supports_compute(device) && device.limits().max_storage_textures_per_shader_stage >= 1
}

fn create_gpu_cluster_storage_texture(device: &wgpu::Device) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("relic-gpu-light-clusters"),
        size: wgpu::Extent3d {
            width: GPU_TEX_WIDTH,
            height: GPU_TEX_HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Uint,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

#[derive(Debug)]
pub(crate) struct GpuLightClusterBinner {
    pipeline: wgpu::ComputePipeline,
    uniform_buf: wgpu::Buffer,
    ring_stride: u64,
    ring_cursor: u32,
    bind_group: wgpu::BindGroup,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    scratch_uniforms: Box<GpuClusterBinUniforms>,
}

impl GpuLightClusterBinner {
    pub(crate) fn try_new(device: &wgpu::Device) -> Option<Self> {
        if !supports_gpu_light_clusters(device) {
            return None;
        }
        let struct_size = std::mem::size_of::<GpuClusterBinUniforms>() as u64;
        if device.limits().max_uniform_buffer_binding_size < struct_size {
            return None;
        }
        let align = u64::from(device.limits().min_uniform_buffer_offset_alignment.max(256));
        let ring_stride = struct_size.div_ceil(align) * align;
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-gpu-light-clusters-uniforms"),
            size: ring_stride * u64::from(RING_SLOTS),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (texture, view) = create_gpu_cluster_storage_texture(device);
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-gpu-light-clusters-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: NonZeroU64::new(struct_size),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba32Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-gpu-light-clusters-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &uniform_buf,
                        offset: 0,
                        size: NonZeroU64::new(struct_size),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-gpu-light-clusters-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-gpu-light-clusters-shader"),
            source: wgpu::ShaderSource::Wgsl(LIGHT_CLUSTER_BIN_WGSL.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("relic-gpu-light-clusters-pipeline"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("cs_main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Some(Self {
            pipeline,
            uniform_buf,
            ring_stride,
            ring_cursor: 0,
            bind_group,
            texture,
            view,
            scratch_uniforms: Box::new(GpuClusterBinUniforms::zeroed()),
        })
    }

    #[inline]
    pub(crate) fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }

    /// Populates the per-dispatch uniform block and records the GPU cluster-binning compute pass
    /// directly onto `frame_encoder` (or submits a standalone pass if `frame_encoder` is `None`).
    pub(crate) fn bin_and_dispatch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame_encoder: Option<(&mut crate::upload::StagingBelt, &mut wgpu::CommandEncoder)>,
        camera: &Camera,
        right_camera: Option<&Camera>,
        lights: &[GpuLight],
    ) -> DepthSlices {
        let lights = &lights[..lights.len().min(MAX_LIGHTS)];
        let slices = match right_camera {
            Some(right) => fill_stereo_uniforms(&mut self.scratch_uniforms, camera, right, lights),
            None => fill_monocular_uniforms(&mut self.scratch_uniforms, camera, lights),
        };

        let slot = self.ring_cursor % RING_SLOTS;
        self.ring_cursor = self.ring_cursor.wrapping_add(1);
        let dyn_offset = slot * (self.ring_stride as u32);

        // Only upload the active prefix of `spheres` (112 B header + 1024 B slabs + N * 64 B).
        let active_spheres = (self.scratch_uniforms.grid_counts[3] as usize).min(MAX_LIGHTS);
        let active_bytes =
            112 + SLICES * 16 + active_spheres * std::mem::size_of::<GpuClusterSphere>();
        let raw_bytes = &bytemuck::bytes_of(&*self.scratch_uniforms)[..active_bytes];

        let wg_x = GPU_TILES_X.div_ceil(8) as u32;
        let wg_y = GPU_TILES_Y.div_ceil(4) as u32;
        let wg_z = (SLICES + 1) as u32;

        match frame_encoder {
            Some((belt, enc)) => {
                let mut uploader = BufferUploader::new(belt, Some(enc), queue);
                uploader.write_buffer(&self.uniform_buf, u64::from(dyn_offset), raw_bytes);
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("relic-gpu-light-clusters"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.pipeline);
                cpass.set_bind_group(0, &self.bind_group, &[dyn_offset]);
                cpass.dispatch_workgroups(wg_x, wg_y, wg_z);
            }
            None => {
                queue.write_buffer(&self.uniform_buf, u64::from(dyn_offset), raw_bytes);
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("relic-gpu-light-clusters-standalone"),
                });
                {
                    let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("relic-gpu-light-clusters"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&self.pipeline);
                    cpass.set_bind_group(0, &self.bind_group, &[dyn_offset]);
                    cpass.dispatch_workgroups(wg_x, wg_y, wg_z);
                }
                queue.submit([enc.finish()]);
            }
        }
        let _ = &self.texture;
        slices
    }
}

fn init_header(
    out: &mut GpuClusterBinUniforms,
    everywhere: [u32; 4],
    sphere_count: usize,
    left: Option<&Lens>,
    right: Option<&Lens>,
) {
    out.everywhere = everywhere;
    out.grid_counts = [
        GPU_TILES_X as u32,
        GPU_TILES_Y as u32,
        SLICES as u32,
        sphere_count as u32,
    ];
    out.flags = [
        u32::from(left.is_some_and(|l| l.perspective)),
        u32::from(right.is_some_and(|r| r.perspective)),
        u32::from(right.is_some()),
        Z_BINS as u32,
    ];
    out.left_inv_proj = match left {
        Some(l) => [1.0 / l.scale_x, 1.0 / l.scale_y, l.offset_x, l.offset_y],
        None => [1.0, 1.0, 0.0, 0.0],
    };
    out.right_inv_proj = match right {
        Some(r) => [1.0 / r.scale_x, 1.0 / r.scale_y, r.offset_x, r.offset_y],
        None => [1.0, 1.0, 0.0, 0.0],
    };
    out.clip_planes = [
        left.map_or(0.0, |l| l.near),
        left.map_or(0.0, |l| l.far),
        right.map_or(0.0, |r| r.near),
        right.map_or(0.0, |r| r.far),
    ];
    out.tile_inv_pad = [
        1.0 / GPU_TILES_X as f32,
        1.0 / GPU_TILES_Y as f32,
        TILE_PAD,
        0.0,
    ];
}

fn fill_monocular_uniforms(
    out: &mut GpuClusterBinUniforms,
    camera: &Camera,
    lights: &[GpuLight],
) -> DepthSlices {
    let Some(lens) = Lens::from_camera(camera) else {
        init_header(out, mask_of_first(lights.len()), 0, None, None);
        return DepthSlices::default();
    };

    let mut everywhere = [0_u32; 4];
    let (mut nearest, mut farthest) = (f32::INFINITY, f32::NEG_INFINITY);
    let mut count = 0_usize;

    for (light, gpu_light) in lights.iter().enumerate() {
        let view_sphere = range_sphere(gpu_light).and_then(|(pos, radius)| {
            let v = lens.view.transform_point3(pos);
            let depth = (pos - lens.eye).dot(lens.forward);
            (v.is_finite() && depth.is_finite()).then_some((v, depth, radius))
        });
        match view_sphere {
            None => everywhere[light / 32] |= 1 << (light % 32),
            Some((_, depth, radius)) if depth + radius < lens.near || depth - radius > lens.far => {
            }
            Some((v, depth, radius)) => {
                let lo = (depth - radius).max(lens.near);
                let hi = (depth + radius).min(lens.far);
                nearest = nearest.min(depth - radius);
                farthest = farthest.max(depth + radius);
                out.spheres[count] = GpuClusterSphere {
                    left_xyzr: [v.x, v.y, depth, radius],
                    right_xyz: [0.0; 4],
                    depth_span: [lo, hi, 0.0, 0.0],
                    bins: [light as u32, 0, 0, 0],
                };
                count += 1;
            }
        }
    }

    init_header(out, everywhere, count, Some(&lens), None);
    if count == 0 {
        return DepthSlices::default();
    }

    let slices = DepthSlices::fit(
        nearest.max(lens.near),
        farthest.min(lens.far),
        lens.perspective,
    );
    let (slab_near, slab_far) = slices.slab_tables(lens.near, lens.far);
    for slice in 0..SLICES {
        out.slab_depths[slice] = [slab_near[slice], slab_far[slice], 0.0, 0.0];
    }
    for sphere in &mut out.spheres[..count] {
        let (first_z, last_z, first_slice, last_slice) =
            slices.span_bins(sphere.depth_span[0], sphere.depth_span[1], false);
        sphere.bins[1] = (first_slice as u32) | ((last_slice as u32) << 16);
        sphere.bins[2] = first_z as u32;
        sphere.bins[3] = last_z as u32;
    }
    slices
}

fn fill_stereo_uniforms(
    out: &mut GpuClusterBinUniforms,
    left: &Camera,
    right: &Camera,
    lights: &[GpuLight],
) -> DepthSlices {
    let (Some(left_lens), Some(right_lens)) = (Lens::from_camera(left), Lens::from_camera(right))
    else {
        init_header(out, mask_of_first(lights.len()), 0, None, None);
        return DepthSlices::default();
    };

    let extracted = collect_stereo_spheres(&left_lens, &right_lens, lights);
    let count = extracted.spheres.len();
    init_header(
        out,
        extracted.everywhere,
        count,
        Some(&left_lens),
        Some(&right_lens),
    );
    if count == 0 {
        return DepthSlices::default();
    }

    let slices = extracted.slices;
    let (slab_near, slab_far) = slices.slab_tables(-FINITE_OPEN_SLAB, FINITE_OPEN_SLAB);
    for slice in 0..SLICES {
        out.slab_depths[slice] = [slab_near[slice], slab_far[slice], 0.0, 0.0];
    }
    for (dst, item) in out.spheres[..count].iter_mut().zip(&extracted.spheres) {
        let (first_z, last_z, first_slice, last_slice) =
            slices.span_bins(item.lo_l, item.hi_l, true);
        *dst = GpuClusterSphere {
            left_xyzr: [item.sl.x, item.sl.y, item.sl.depth, item.sl.radius],
            right_xyz: [item.sr.x, item.sr.y, item.sr.depth, 0.0],
            depth_span: [item.lo_l, item.hi_l, item.base_shift, item.cant_pad],
            bins: [
                item.sl.light as u32,
                (first_slice as u32) | ((last_slice as u32) << 16),
                first_z as u32,
                last_z as u32,
            ],
        };
    }
    slices
}
