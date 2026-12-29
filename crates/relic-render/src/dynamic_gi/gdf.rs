//! Global Distance Field (`64 × 32 × 64` `Rgba16Float` 3D SDF clipmap) and ping-pong per-proxy
//! multi-bounce Surface Cache buffers (`--features "dynamic-gi compute"`).

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use wgpu::util::DeviceExt;

use super::gdf_wgsl::{build_gdf_wgsl, build_surface_cache_wgsl};
use super::proxy::GpuGiProxy;
use crate::context::uniform_entry;
use crate::timing::{PassTimer, sub_compute_pass_writes};

pub(super) const GDF_DIM_X: u32 = 64;
pub(super) const GDF_DIM_Y: u32 = 32;
pub(super) const GDF_DIM_Z: u32 = 64;
pub(super) const GDF_VOXEL_COUNT: usize = (GDF_DIM_X * GDF_DIM_Y * GDF_DIM_Z) as usize;
pub(super) const SC_TILES_PER_SIDE: usize = 4;
pub(super) const SC_CARDS_PER_PROXY: usize = 6 * SC_TILES_PER_SIDE * SC_TILES_PER_SIDE;
const GDF_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct GdfBuildUniforms {
    pub gdf_min_voxel: [f32; 4],
    pub voxel_size_band: [f32; 4],
    pub voxel_offset_proxies: [u32; 4],
    pub voxel_dims_packed: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GdfBuildUniforms>() == 64);

/// Reusable `64 × 32 × 64` 3D Global Distance Field volume + incremental dirty-box updater +
/// ping-pong Surface Cache storage buffers.
#[derive(Debug)]
pub(super) struct GdfVolume {
    pub _tex: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub owner_buf: wgpu::Buffer,
    pub quad_buf: wgpu::Buffer,
    pub quad_cap: usize,
    pub surface_cache_buf: [wgpu::Buffer; 2],
    pub cache_proxy_cap: usize,
    build_uniform_buf: wgpu::Buffer,
    build_bgl: wgpu::BindGroupLayout,
    build_pipeline: wgpu::ComputePipeline,
    pub sc_bgl: wgpu::BindGroupLayout,
    pub sc_pipeline: wgpu::ComputePipeline,
    build_bg: Option<wgpu::BindGroup>,
    prev_proxies: Vec<GpuGiProxy>,
    prev_min: Vec3,
    prev_max: Vec3,
    initialized: bool,
    pub gdf_min: Vec3,
    pub gdf_size: Vec3,
    pub voxel_size: Vec3,
    pub sdf_band: f32,
    pub quad_indices: Vec<u32>,
    pending_dirty: Option<([u32; 3], [u32; 3])>,
    pub last_dirty_voxels: u32,
}

impl GdfVolume {
    pub(super) fn new(device: &wgpu::Device, initial_proxy_cap: usize) -> Self {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-ddgi-gdf-3d"),
            size: wgpu::Extent3d {
                width: GDF_DIM_X,
                height: GDF_DIM_Y,
                depth_or_array_layers: GDF_DIM_Z,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: GDF_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D3),
            ..Default::default()
        });
        let owner_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-ddgi-gdf-owner"),
            size: (GDF_VOXEL_COUNT * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let quad_cap = 64_usize;
        let quad_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-ddgi-gdf-quads"),
            size: (quad_cap * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cache_proxy_cap = initial_proxy_cap.max(64);
        let mk_sc = || {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("relic-ddgi-surface-cache"),
                size: (cache_proxy_cap * SC_CARDS_PER_PROXY * 16) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let surface_cache_buf = [mk_sc(), mk_sc()];
        let build_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-ddgi-gdf-build-u"),
            contents: bytemuck::bytes_of(&GdfBuildUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let storage_buf = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let build_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ddgi-gdf-build-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                storage_buf(1, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: GDF_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D3,
                    },
                    count: None,
                },
                storage_buf(3, false),
            ],
        });
        let build_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-ddgi-gdf-build-pl"),
            bind_group_layouts: &[Some(&build_bgl)],
            immediate_size: 0,
        });
        let build_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-ddgi-gdf-build-shader"),
            source: wgpu::ShaderSource::Wgsl(build_gdf_wgsl().into()),
        });
        let build_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("relic-ddgi-gdf-build-pipe"),
            layout: Some(&build_pl),
            module: &build_shader,
            entry_point: Some("cs_gdf_build"),
            compilation_options: Default::default(),
            cache: None,
        });

        let sampled_2d = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let sc_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ddgi-sc-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                storage_buf(1, true),
                sampled_2d(2),
                sampled_2d(3),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                sampled_2d(5),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                storage_buf(7, true),
                storage_buf(8, false),
            ],
        });
        let sc_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-ddgi-sc-pl"),
            bind_group_layouts: &[Some(&sc_bgl)],
            immediate_size: 0,
        });
        let sc_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-ddgi-sc-shader"),
            source: wgpu::ShaderSource::Wgsl(build_surface_cache_wgsl().into()),
        });
        let sc_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("relic-ddgi-sc-pipe"),
            layout: Some(&sc_pl),
            module: &sc_shader,
            entry_point: Some("cs_ddgi_update_surface_cache"),
            compilation_options: Default::default(),
            cache: None,
        });

        Self {
            _tex: tex,
            view,
            owner_buf,
            quad_buf,
            quad_cap,
            surface_cache_buf,
            cache_proxy_cap,
            build_uniform_buf,
            build_bgl,
            build_pipeline,
            sc_bgl,
            sc_pipeline,
            build_bg: None,
            prev_proxies: Vec::new(),
            prev_min: Vec3::ZERO,
            prev_max: Vec3::ZERO,
            initialized: false,
            gdf_min: Vec3::ZERO,
            gdf_size: Vec3::ONE,
            voxel_size: Vec3::ONE,
            sdf_band: 2.0,
            quad_indices: Vec::new(),
            pending_dirty: None,
            last_dirty_voxels: 0,
        }
    }

    pub(super) fn invalidate(&mut self) {
        self.initialized = false;
        self.prev_proxies.clear();
    }

    pub(super) fn invalidate_build_bg(&mut self) {
        self.build_bg = None;
    }

    pub(super) fn ensure_caps(
        &mut self,
        device: &wgpu::Device,
        proxy_cap: usize,
        quad_count: usize,
    ) -> bool {
        let mut reallocated = false;
        if proxy_cap > self.cache_proxy_cap {
            self.cache_proxy_cap = proxy_cap.next_power_of_two().max(64);
            let mk_sc = || {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("relic-ddgi-surface-cache"),
                    size: (self.cache_proxy_cap * SC_CARDS_PER_PROXY * 16) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            };
            self.surface_cache_buf = [mk_sc(), mk_sc()];
            reallocated = true;
        }
        if quad_count > self.quad_cap {
            self.quad_cap = quad_count.next_power_of_two().max(64);
            self.quad_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("relic-ddgi-gdf-quads"),
                size: (self.quad_cap * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            reallocated = true;
        }
        reallocated
    }

    /// Computes volume bounds and an incremental dirty voxel AABB covering only changed proxies
    /// expanded by the SDF band (0 voxels on static converged scenes!).
    pub(super) fn prepare_update(
        &mut self,
        queue: &wgpu::Queue,
        grid_min: Vec3,
        grid_max: Vec3,
        spacing: Vec3,
        proxies: &[GpuGiProxy],
    ) {
        let pad = spacing.max(Vec3::splat(1.0));
        let new_min = grid_min - pad;
        let new_max = grid_max + pad;
        let new_size = (new_max - new_min).max(Vec3::splat(2.0));
        let dims_f = Vec3::new(GDF_DIM_X as f32, GDF_DIM_Y as f32, GDF_DIM_Z as f32);
        let voxel_size = new_size / dims_f;
        let max_voxel = voxel_size.max_element().max(0.05);
        let band = (max_voxel * 10.0).clamp(1.5, 16.0);

        self.gdf_min = new_min;
        self.gdf_size = new_size;
        self.voxel_size = voxel_size;
        self.sdf_band = band;

        self.quad_indices.clear();
        for (i, p) in proxies.iter().enumerate() {
            let kind = p.shape_params[3];
            let flags = (p.albedo_flags[3] + 0.25) as u32;
            if (1.5..2.5).contains(&kind) && (flags & 1) != 0 {
                self.quad_indices.push(i as u32);
            }
        }
        if !self.quad_indices.is_empty() {
            queue.write_buffer(&self.quad_buf, 0, bytemuck::cast_slice(&self.quad_indices));
        }

        let bounds_changed = !self.initialized
            || (new_min - self.prev_min).length_squared() > 1e-4
            || (new_max - self.prev_max).length_squared() > 1e-4
            || self.prev_proxies.len() != proxies.len();

        let dirty = if bounds_changed {
            Some(([0, 0, 0], [GDF_DIM_X, GDF_DIM_Y, GDF_DIM_Z]))
        } else {
            let mut d_lo = Vec3::splat(f32::INFINITY);
            let mut d_hi = Vec3::splat(f32::NEG_INFINITY);
            let mut any_changed = false;
            for (old_p, new_p) in self.prev_proxies.iter().zip(proxies.iter()) {
                if bytemuck::bytes_of(old_p) != bytemuck::bytes_of(new_p) {
                    let old_c = Vec3::new(
                        old_p.world_sphere[0],
                        old_p.world_sphere[1],
                        old_p.world_sphere[2],
                    );
                    let old_r = old_p.world_sphere[3] + band * 0.6;
                    let new_c = Vec3::new(
                        new_p.world_sphere[0],
                        new_p.world_sphere[1],
                        new_p.world_sphere[2],
                    );
                    let new_r = new_p.world_sphere[3] + band * 0.6;
                    d_lo = d_lo
                        .min(old_c - Vec3::splat(old_r))
                        .min(new_c - Vec3::splat(new_r));
                    d_hi = d_hi
                        .max(old_c + Vec3::splat(old_r))
                        .max(new_c + Vec3::splat(new_r));
                    any_changed = true;
                }
            }
            if !any_changed {
                None
            } else {
                let rel_lo = ((d_lo - new_min) / voxel_size).floor();
                let rel_hi = ((d_hi - new_min) / voxel_size).ceil();
                let max_d = Vec3::new(GDF_DIM_X as f32, GDF_DIM_Y as f32, GDF_DIM_Z as f32);
                let vlo = rel_lo.clamp(Vec3::ZERO, max_d - Vec3::ONE);
                let vhi = rel_hi.clamp(vlo + Vec3::ONE, max_d);
                let off = [vlo.x as u32, vlo.y as u32, vlo.z as u32];
                let ext = [
                    (vhi.x - vlo.x) as u32,
                    (vhi.y - vlo.y) as u32,
                    (vhi.z - vlo.z) as u32,
                ];
                Some((off, ext))
            }
        };

        self.pending_dirty = dirty;
        self.last_dirty_voxels = dirty.map_or(0, |(_, d)| d[0] * d[1] * d[2]);
        self.prev_min = new_min;
        self.prev_max = new_max;
        self.prev_proxies.clear();
        self.prev_proxies.extend_from_slice(proxies);
        self.initialized = true;

        if let Some((off, ext)) = dirty {
            let u = GdfBuildUniforms {
                gdf_min_voxel: [new_min.x, new_min.y, new_min.z, max_voxel],
                voxel_size_band: [voxel_size.x, voxel_size.y, voxel_size.z, band],
                voxel_offset_proxies: [off[0], off[1], off[2], proxies.len() as u32],
                voxel_dims_packed: [
                    ext[0],
                    ext[1],
                    ext[2],
                    GDF_DIM_X | (GDF_DIM_Y << 8) | (GDF_DIM_Z << 16),
                ],
            };
            queue.write_buffer(&self.build_uniform_buf, 0, bytemuck::bytes_of(&u));
        }
    }

    pub(super) fn encode_build_if_dirty(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        proxy_buf: &wgpu::Buffer,
        timer: Option<&PassTimer>,
    ) {
        let Some((_, ext)) = self.pending_dirty.take() else {
            return;
        };
        if self.build_bg.is_none() {
            self.build_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-ddgi-gdf-build-bg"),
                layout: &self.build_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.build_uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: proxy_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&self.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.owner_buf.as_entire_binding(),
                    },
                ],
            }));
        }
        let Some(bg) = self.build_bg.as_ref() else {
            return;
        };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("relic-ddgi-gdf-build"),
            timestamp_writes: sub_compute_pass_writes(timer, "dynamic gi", "ddgi:gdf_build"),
        });
        pass.set_pipeline(&self.build_pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(ext[0].div_ceil(4), ext[1].div_ceil(4), ext[2].div_ceil(4));
    }
}
