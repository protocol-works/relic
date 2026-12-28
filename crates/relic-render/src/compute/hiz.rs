//! Hierarchical max-Z depth pyramid ([`HiZPyramid`], `--features compute`).
//!
//! Reduces a `1×` or multisampled (`4×` MSAA) `Depth32Float` depth attachment into a full
//! `R32Float` mip pyramid (`max(w / 2, 1) × max(h / 2, 1)` down to `1 × 1`) using SPD-style
//! multi-mip workgroup shared-memory compute dispatches (up to `4` mip levels per dispatch within
//! WebGPU's `4`-storage-texture limit, zero per-frame allocations).
//!
//! Relic renders standard forward depth in `0.0..=1.0` (`0.0` = near, `1.0` = far, `Less`), so
//! conservative occlusion stores the **maximum** depth across every covered pixel and MSAA sample.
//! On odd dimensions (`src_len = 2 * dst_len + 1`), the final row/column folds the trailing border
//! texel (`2 * dst + 2`) so integer bit-shifted lookups `min(px >> (mip + 1), mip_dim - 1)` bound
//! every source pixel `[0..src_w) × [0..src_h)` across arbitrary non-power-of-two viewports.

use std::num::NonZeroU32;
use std::sync::atomic::AtomicU32;

use bytemuck::{Pod, Zeroable};

use super::{
    UNIFORM_RING_SLOTS, dynamic_uniform_entry, next_ring_offset, supports_compute,
    uniform_ring_stride,
};

/// Texture format of every mip level in a [`HiZPyramid`].
pub const HIZ_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

/// Maximum mip levels reduced in a single SPD compute dispatch (matches WebGPU baseline
/// `max_storage_textures_per_shader_stage == 4`).
const MIPS_PER_PASS: usize = 4;

/// Maximum mip chain depth (`16` covers up to `65,536 × 65,536`).
pub const MAX_HIZ_MIPS: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct HiZPassUniforms {
    /// `[src_w, src_h, sample_count, active_mips]`.
    src_info: [u32; 4],
    /// `[w0, h0, w1, h1]`.
    mip01_dims: [u32; 4],
    /// `[w2, h2, w3, h3]`.
    mip23_dims: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<HiZPassUniforms>() == 48);

#[derive(Debug)]
struct HiZPyramidAllocation {
    src_width: u32,
    src_height: u32,
    layer_count: u32,
    mip_count: u32,
    mip_dims: [[u32; 2]; MAX_HIZ_MIPS],
    texture: wgpu::Texture,
    array_view: wgpu::TextureView,
    layer_views: Vec<wgpu::TextureView>,
    mid_read_bgs: Vec<wgpu::BindGroup>,
    pass_storage_bgs: Vec<wgpu::BindGroup>,
    cached_src_key: Option<(wgpu::TextureView, wgpu::TextureView, u32)>,
    cached_src_bg: Option<wgpu::BindGroup>,
    cached_array_tex: Option<(wgpu::Texture, [wgpu::TextureView; 2])>,
}

/// GPU hierarchical max-Z depth pyramid (`R32Float`, `w/2 × h/2` down to `1×1`, `1` layer for
/// monocular views or `2` layers for stereoscopic left/right views) for conservative compute
/// occlusion culling.
///
/// Requires only [`wgpu::Features::empty()`] and baseline compute limits ([`supports_compute`]).
#[derive(Debug)]
pub struct HiZPyramid {
    src_single_bgl: wgpu::BindGroupLayout,
    src_msaa_bgl: wgpu::BindGroupLayout,
    mid_src_bgl: wgpu::BindGroupLayout,
    dst_bgl: wgpu::BindGroupLayout,
    first_single_pipeline: wgpu::ComputePipeline,
    first_msaa_pipeline: wgpu::ComputePipeline,
    downsample_pipeline: wgpu::ComputePipeline,
    uniform_buf: wgpu::Buffer,
    uniform_stride: u64,
    uniform_cursor: AtomicU32,
    _dummy_storage_tex: [wgpu::Texture; MIPS_PER_PASS],
    dummy_storage_views: [wgpu::TextureView; MIPS_PER_PASS],
    alloc: Option<HiZPyramidAllocation>,
}

/// Whether `device` satisfies all WebGPU limits required by [`HiZPyramid`] (`Features::empty()` +
/// baseline compute limits).
#[inline]
pub(crate) fn supports_hiz(device: &wgpu::Device) -> bool {
    let limits = device.limits();
    supports_compute(device)
        && limits.max_storage_textures_per_shader_stage >= MIPS_PER_PASS as u32
        && limits.max_compute_workgroup_size_x >= 16
        && limits.max_compute_workgroup_size_y >= 16
        && limits.max_compute_invocations_per_workgroup >= 256
        && limits.max_compute_workgroup_storage_size >= 8_400
}

impl HiZPyramid {
    /// Compiles the SPD hierarchical max-Z compute pipelines, returning `None` when `device` does
    /// not satisfy [`supports_compute`] or lacks `4` write-only storage textures in `COMPUTE`.
    pub fn try_new(device: &wgpu::Device) -> Option<Self> {
        if !supports_hiz(device) {
            return None;
        }
        rune_wgsl_gpu::install();

        let depth_entry = |binding: u32, multisampled: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled,
            },
            count: None,
        };
        let src_single_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-hiz-src-1x-bgl"),
            entries: &[
                dynamic_uniform_entry(
                    0,
                    wgpu::ShaderStages::COMPUTE,
                    std::mem::size_of::<HiZPassUniforms>(),
                ),
                depth_entry(1, false),
                depth_entry(2, false),
            ],
        });

        let src_msaa_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-hiz-src-msaa-bgl"),
            entries: &[
                dynamic_uniform_entry(
                    0,
                    wgpu::ShaderStages::COMPUTE,
                    std::mem::size_of::<HiZPassUniforms>(),
                ),
                depth_entry(1, true),
                depth_entry(2, true),
            ],
        });

        let mid_src_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-hiz-mid-src-bgl"),
            entries: &[
                dynamic_uniform_entry(
                    0,
                    wgpu::ShaderStages::COMPUTE,
                    std::mem::size_of::<HiZPassUniforms>(),
                ),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let storage_tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: HIZ_FORMAT,
                view_dimension: wgpu::TextureViewDimension::D2Array,
            },
            count: None,
        };
        let dst_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-hiz-dst-bgl"),
            entries: &[
                storage_tex_entry(0),
                storage_tex_entry(1),
                storage_tex_entry(2),
                storage_tex_entry(3),
            ],
        });

        let make_pipeline = |label: &str, src_bgl: &wgpu::BindGroupLayout, wgsl: &str| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(src_bgl), Some(&dst_bgl)],
                immediate_size: 0,
            });
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("cs_hiz_spd"),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let first_single_pipeline = make_pipeline(
            "relic-hiz-first-1x",
            &src_single_bgl,
            &build_hiz_wgsl(HiZSourceKind::DepthSingle),
        );
        let first_msaa_pipeline = make_pipeline(
            "relic-hiz-first-msaa",
            &src_msaa_bgl,
            &build_hiz_wgsl(HiZSourceKind::DepthMsaa),
        );
        let downsample_pipeline = make_pipeline(
            "relic-hiz-downsample",
            &mid_src_bgl,
            &build_hiz_wgsl(HiZSourceKind::R32Mip),
        );

        let uniform_stride = uniform_ring_stride(device, std::mem::size_of::<HiZPassUniforms>());
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-hiz-uniforms"),
            size: uniform_stride * u64::from(UNIFORM_RING_SLOTS),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Allocate 4 distinct 1×1×2 dummy tail textures so partial tail passes never alias the
        // same subresource across multiple `WriteOnly` `D2Array` storage texture bindings.
        let dummy_storage_tex: [wgpu::Texture; MIPS_PER_PASS] = std::array::from_fn(|_| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("relic-hiz-dummy-tail"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 2,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HIZ_FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        });
        let dummy_storage_views: [wgpu::TextureView; MIPS_PER_PASS] = std::array::from_fn(|i| {
            dummy_storage_tex[i].create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                base_array_layer: 0,
                array_layer_count: Some(2),
                ..Default::default()
            })
        });

        Some(Self {
            src_single_bgl,
            src_msaa_bgl,
            mid_src_bgl,
            dst_bgl,
            first_single_pipeline,
            first_msaa_pipeline,
            downsample_pipeline,
            uniform_buf,
            uniform_stride,
            uniform_cursor: AtomicU32::new(0),
            _dummy_storage_tex: dummy_storage_tex,
            dummy_storage_views,
            alloc: None,
        })
    }

    /// Full-resolution source depth dimensions `(src_width, src_height)` this pyramid currently
    /// matches, or `None` before the first [`Self::encode`] / [`Self::encode_stereo`].
    #[inline]
    pub fn source_dimensions(&self) -> Option<(u32, u32)> {
        self.alloc.as_ref().map(|a| (a.src_width, a.src_height))
    }

    /// Number of array layers in the allocated `R32Float` pyramid (`1` for monocular, `2` for
    /// stereoscopic left/right eyes, or `0` before allocation).
    #[inline]
    pub fn layer_count(&self) -> u32 {
        self.alloc.as_ref().map_or(0, |a| a.layer_count)
    }

    /// Number of mip levels in the allocated `R32Float` pyramid (`w/2 × h/2` down to `1×1`), or
    /// `0` before the first [`Self::encode`].
    #[inline]
    pub fn mip_count(&self) -> u32 {
        self.alloc.as_ref().map_or(0, |a| a.mip_count)
    }

    /// Dimensions `(width, height)` of mip `level`, or `None` if out of range.
    #[inline]
    pub fn mip_dimensions(&self, level: u32) -> Option<(u32, u32)> {
        let alloc = self.alloc.as_ref()?;
        if level >= alloc.mip_count {
            return None;
        }
        let [w, h] = alloc.mip_dims[level as usize];
        Some((w, h))
    }

    /// Full-mip-chain `D2` `R32Float` [`wgpu::TextureView`] of layer `0` (monocular / left eye),
    /// suitable for `textureLoad(hiz, xy, mip)`, or `None` before allocation.
    #[inline]
    pub fn view(&self) -> Option<&wgpu::TextureView> {
        self.layer_view(0)
    }

    /// Full-mip-chain `D2` `R32Float` [`wgpu::TextureView`] of `layer` (`0` = left/monocular,
    /// `1` = right eye in stereo mode), or `None` if unallocated or out of range.
    #[inline]
    pub fn layer_view(&self, layer: u32) -> Option<&wgpu::TextureView> {
        self.alloc
            .as_ref()
            .and_then(|a| a.layer_views.get(layer as usize))
    }

    /// Full-mip-chain `D2Array` `R32Float` [`wgpu::TextureView`] spanning all active layers (`1`
    /// for monocular, `2` for stereo), suitable for `textureLoad(hiz, xy, layer, mip)` in unified
    /// monocular/stereo compute culling shaders, or `None` before allocation.
    #[inline]
    pub fn array_view(&self) -> Option<&wgpu::TextureView> {
        self.alloc.as_ref().map(|a| &a.array_view)
    }

    /// Underlying `R32Float` pyramid texture, or `None` before the first [`Self::encode`].
    #[inline]
    pub fn texture(&self) -> Option<&wgpu::Texture> {
        self.alloc.as_ref().map(|a| &a.texture)
    }

    /// Releases the allocated `R32Float` pyramid texture while keeping compiled compute pipelines
    /// warm.
    pub fn release(&mut self) {
        self.alloc = None;
    }

    /// Ensures the `1`-layer `R32Float` mip chain matches a `(src_width, src_height)` depth
    /// attachment, reallocating only when dimensions or layer count change, and records the SPD
    /// max-Z reduction from `depth_view` (`sample_count` = `1` or MSAA `> 1`) onto `encoder`
    /// inside one compute pass.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        depth_view: &wgpu::TextureView,
        src_width: u32,
        src_height: u32,
        sample_count: u32,
    ) {
        self.encode_timed(
            device,
            queue,
            encoder,
            depth_view,
            src_width,
            src_height,
            sample_count,
            None,
        );
    }

    /// [`Self::encode`] with optional GPU pass timestamp writes.
    pub(crate) fn encode_timed(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        depth_view: &wgpu::TextureView,
        src_width: u32,
        src_height: u32,
        sample_count: u32,
        timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        self.encode_layers_timed(
            device,
            queue,
            encoder,
            &[depth_view],
            src_width,
            src_height,
            sample_count,
            timestamps,
        );
    }

    /// Ensures a `2`-layer stereoscopic `R32Float` mip chain (`layer 0` = left eye, `layer 1` =
    /// right eye) matches `(src_width, src_height)` and records conservative SPD max-Z reductions
    /// from `(left_depth_view, right_depth_view)` (`1×` or MSAA `> 1`) inside a single compute
    /// pass (`wgpu::Features::empty()`).
    pub fn encode_stereo(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        left_depth_view: &wgpu::TextureView,
        right_depth_view: &wgpu::TextureView,
        src_width: u32,
        src_height: u32,
        sample_count: u32,
    ) {
        self.encode_stereo_timed(
            device,
            queue,
            encoder,
            left_depth_view,
            right_depth_view,
            src_width,
            src_height,
            sample_count,
            None,
        );
    }

    /// [`Self::encode_stereo`] with optional GPU pass timestamp writes.
    #[expect(
        clippy::too_many_arguments,
        reason = "stereo Hi-Z reduction takes device, queue, encoder, left/right depth views, dimensions, samples, and optional timestamps"
    )]
    pub(crate) fn encode_stereo_timed(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        left_depth_view: &wgpu::TextureView,
        right_depth_view: &wgpu::TextureView,
        src_width: u32,
        src_height: u32,
        sample_count: u32,
        timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        self.encode_layers_timed(
            device,
            queue,
            encoder,
            &[left_depth_view, right_depth_view],
            src_width,
            src_height,
            sample_count,
            timestamps,
        );
    }

    /// Ensures a `2`-layer stereoscopic `R32Float` mip chain matches `(src_width, src_height)` and
    /// reduces both layers of a `2`-layer `D2Array` multiview depth attachment (`1×`, `2×`, or
    /// `4×` MSAA) inside a single compute pass, caching per-layer `D2` source views across frames.
    pub fn encode_stereo_array(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        depth_array_view: &wgpu::TextureView,
        src_width: u32,
        src_height: u32,
        sample_count: u32,
    ) {
        self.encode_stereo_array_timed(
            device,
            queue,
            encoder,
            depth_array_view,
            src_width,
            src_height,
            sample_count,
            None,
        );
    }

    /// [`Self::encode_stereo_array`] with optional GPU pass timestamp writes.
    pub(crate) fn encode_stereo_array_timed(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        depth_array_view: &wgpu::TextureView,
        src_width: u32,
        src_height: u32,
        sample_count: u32,
        timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let src_w = src_width.max(1);
        let src_h = src_height.max(1);
        self.ensure_allocation(device, src_w, src_h, 2);
        let depth_tex = depth_array_view.texture();
        if depth_tex.depth_or_array_layers() < 2 {
            self.encode_layers_timed(
                device,
                queue,
                encoder,
                &[depth_array_view],
                src_w,
                src_h,
                sample_count,
                timestamps,
            );
            return;
        }
        let views = {
            let Some(alloc) = self.alloc.as_mut() else {
                return;
            };
            let hit = alloc
                .cached_array_tex
                .as_ref()
                .is_some_and(|(t, _)| *t == *depth_tex);
            if !hit {
                let layer_view = |layer: u32| {
                    depth_tex.create_view(&wgpu::TextureViewDescriptor {
                        label: Some("relic-hiz-multiview-depth-layer"),
                        dimension: Some(wgpu::TextureViewDimension::D2),
                        aspect: wgpu::TextureAspect::DepthOnly,
                        base_mip_level: 0,
                        mip_level_count: Some(1),
                        base_array_layer: layer,
                        array_layer_count: Some(1),
                        ..Default::default()
                    })
                };
                alloc.cached_array_tex = Some((depth_tex.clone(), [layer_view(0), layer_view(1)]));
            }
            let Some((_, pair)) = alloc.cached_array_tex.as_ref() else {
                return;
            };
            pair.clone()
        };
        self.encode_layers_timed(
            device,
            queue,
            encoder,
            &[&views[0], &views[1]],
            src_w,
            src_h,
            sample_count,
            timestamps,
        );
    }

    fn encode_layers_timed(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        depth_views: &[&wgpu::TextureView],
        src_width: u32,
        src_height: u32,
        sample_count: u32,
        timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        if depth_views.is_empty() {
            return;
        }
        let layer_count = (depth_views.len() as u32).min(2);
        let src_w = src_width.max(1);
        let src_h = src_height.max(1);
        let samples = sample_count.max(1);
        self.ensure_allocation(device, src_w, src_h, layer_count);

        let Some(alloc) = self.alloc.as_mut() else {
            return;
        };

        let view0 = depth_views[0];
        let view1 = if layer_count > 1 {
            depth_views[1]
        } else {
            view0
        };
        let cache_hit = alloc
            .cached_src_key
            .as_ref()
            .is_some_and(|(v0, v1, s)| *v0 == *view0 && *v1 == *view1 && *s == samples);
        if !cache_hit {
            let src_layout = if samples > 1 {
                &self.src_msaa_bgl
            } else {
                &self.src_single_bgl
            };
            alloc.cached_src_bg = Some(create_dual_src_bind_group(
                device,
                src_layout,
                &self.uniform_buf,
                self.uniform_stride,
                view0,
                view1,
            ));
            alloc.cached_src_key = Some((view0.clone(), view1.clone(), samples));
        }
        let Some(first_src_bg) = alloc.cached_src_bg.as_ref() else {
            return;
        };

        let total_mips = alloc.mip_count as usize;
        let pass_count = total_mips.div_ceil(MIPS_PER_PASS);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(if layer_count > 1 {
                "relic-hiz-stereo-pyramid-pass"
            } else {
                "relic-hiz-pyramid-pass"
            }),
            timestamp_writes: timestamps,
        });

        // Both eye layers execute in a single 3D workgroup grid (`wg.z = 0..layer_count`), cutting
        // stereo SPD compute dispatches and inter-dispatch barriers in half (3 dispatches for up to
        // 12 mip levels, vs 6 separate per-eye dispatches).
        for pass_idx in 0..pass_count {
            let first_mip = pass_idx * MIPS_PER_PASS;
            let active = (total_mips - first_mip).min(MIPS_PER_PASS);
            let [in_w, in_h] = if pass_idx == 0 {
                [src_w, src_h]
            } else {
                alloc.mip_dims[first_mip - 1]
            };
            let dim_at = |offset: usize| -> [u32; 2] {
                if offset < active {
                    alloc.mip_dims[first_mip + offset]
                } else {
                    [1, 1]
                }
            };
            let [w0, h0] = dim_at(0);
            let [w1, h1] = dim_at(1);
            let [w2, h2] = dim_at(2);
            let [w3, h3] = dim_at(3);
            let uniforms = HiZPassUniforms {
                src_info: [in_w, in_h, samples, active as u32],
                mip01_dims: [w0, h0, w1, h1],
                mip23_dims: [w2, h2, w3, h3],
            };
            let dyn_offset = next_ring_offset(&self.uniform_cursor, self.uniform_stride);
            queue.write_buffer(
                &self.uniform_buf,
                u64::from(dyn_offset),
                bytemuck::bytes_of(&uniforms),
            );

            let (pipe, src_bg) = if pass_idx == 0 {
                let p = if samples > 1 {
                    &self.first_msaa_pipeline
                } else {
                    &self.first_single_pipeline
                };
                (p, first_src_bg)
            } else {
                (&self.downsample_pipeline, &alloc.mid_read_bgs[pass_idx - 1])
            };
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, src_bg, &[dyn_offset]);
            pass.set_bind_group(1, &alloc.pass_storage_bgs[pass_idx], &[]);
            pass.dispatch_workgroups(w0.div_ceil(32), h0.div_ceil(32), layer_count);
        }
    }

    fn ensure_allocation(
        &mut self,
        device: &wgpu::Device,
        src_w: u32,
        src_h: u32,
        layer_count: u32,
    ) {
        let layers_n = layer_count.clamp(1, 2);
        if self.alloc.as_ref().is_some_and(|a| {
            a.src_width == src_w && a.src_height == src_h && a.layer_count == layers_n
        }) {
            return;
        }
        let (mip_count, mip_dims) = compute_hiz_mip_chain(src_w, src_h);
        let [w0, h0] = mip_dims[0];
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-hiz-pyramid"),
            size: wgpu::Extent3d {
                width: w0,
                height: h0,
                depth_or_array_layers: layers_n,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HIZ_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let array_view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("relic-hiz-array-view"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(layers_n),
            ..Default::default()
        });

        let mut layer_views = Vec::with_capacity(layers_n as usize);
        for layer_idx in 0..layers_n {
            layer_views.push(texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("relic-hiz-layer-full-view"),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: layer_idx,
                array_layer_count: Some(1),
                ..Default::default()
            }));
        }

        let total = mip_count as usize;
        let pass_count = total.div_ceil(MIPS_PER_PASS);
        let mut mip_array_views = Vec::with_capacity(total);
        for mip in 0..mip_count {
            mip_array_views.push(texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("relic-hiz-mip-array-view"),
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                base_mip_level: mip,
                mip_level_count: Some(1),
                base_array_layer: 0,
                array_layer_count: Some(layers_n),
                ..Default::default()
            }));
        }

        let mut pass_storage_bgs = Vec::with_capacity(pass_count);
        let mut mid_read_bgs = Vec::with_capacity(pass_count.saturating_sub(1));
        for pass_idx in 0..pass_count {
            let first_mip = pass_idx * MIPS_PER_PASS;
            let view_at = |offset: usize| -> &wgpu::TextureView {
                mip_array_views
                    .get(first_mip + offset)
                    .unwrap_or(&self.dummy_storage_views[offset])
            };
            pass_storage_bgs.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-hiz-dst-bg"),
                layout: &self.dst_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view_at(0)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(view_at(1)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(view_at(2)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(view_at(3)),
                    },
                ],
            }));
            if pass_idx > 0 {
                mid_read_bgs.push(create_array_src_bind_group(
                    device,
                    &self.mid_src_bgl,
                    &self.uniform_buf,
                    self.uniform_stride,
                    &mip_array_views[first_mip - 1],
                ));
            }
        }

        self.alloc = Some(HiZPyramidAllocation {
            src_width: src_w,
            src_height: src_h,
            layer_count: layers_n,
            mip_count,
            mip_dims,
            texture,
            array_view,
            layer_views,
            mid_read_bgs,
            pass_storage_bgs,
            cached_src_key: None,
            cached_src_bg: None,
            cached_array_tex: None,
        });
    }
}

fn uniform_binding_size(uniform_stride: u64) -> Option<std::num::NonZeroU64> {
    NonZeroU32::new(std::mem::size_of::<HiZPassUniforms>() as u32)
        .map(|n| u64::from(n.get()).min(uniform_stride))
        .and_then(std::num::NonZeroU64::new)
}

fn create_dual_src_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buf: &wgpu::Buffer,
    uniform_stride: u64,
    src_view0: &wgpu::TextureView,
    src_view1: &wgpu::TextureView,
) -> wgpu::BindGroup {
    let size = uniform_binding_size(uniform_stride);
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("relic-hiz-src-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: uniform_buf,
                    offset: 0,
                    size,
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(src_view0),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(src_view1),
            },
        ],
    })
}

fn create_array_src_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buf: &wgpu::Buffer,
    uniform_stride: u64,
    src_array_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    let size = uniform_binding_size(uniform_stride);
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("relic-hiz-mid-src-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: uniform_buf,
                    offset: 0,
                    size,
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(src_array_view),
            },
        ],
    })
}

/// Computes `(mip_count, mip_dims)` for a `src_w × src_h` depth buffer (`mip 0` =
/// `max(src_w / 2, 1) × max(src_h / 2, 1)` down to `1 × 1`).
pub(crate) fn compute_hiz_mip_chain(src_w: u32, src_h: u32) -> (u32, [[u32; 2]; MAX_HIZ_MIPS]) {
    let mut dims = [[1_u32, 1_u32]; MAX_HIZ_MIPS];
    let mut w = (src_w.max(1) >> 1).max(1);
    let mut h = (src_h.max(1) >> 1).max(1);
    let mut count = 0_usize;
    while count < MAX_HIZ_MIPS {
        dims[count] = [w, h];
        count += 1;
        if w == 1 && h == 1 {
            break;
        }
        w = (w >> 1).max(1);
        h = (h >> 1).max(1);
    }
    (count as u32, dims)
}

#[derive(Clone, Copy)]
enum HiZSourceKind {
    DepthSingle,
    DepthMsaa,
    R32Mip,
}

fn build_hiz_wgsl(kind: HiZSourceKind) -> String {
    let (src_decl, load_fn) = match kind {
        HiZSourceKind::DepthSingle => (
            "@group(0) @binding(1) var src_tex0: texture_depth_2d;\n@group(0) @binding(2) var src_tex1: texture_depth_2d;",
            r#"fn load_src(px: i32, py: i32, layer: u32) -> f32 {
    let cx = clamp(px, 0, i32(u.src_info.x) - 1);
    let cy = clamp(py, 0, i32(u.src_info.y) - 1);
    let coord = vec2<i32>(cx, cy);
    if layer == 0u {
        return textureLoad(src_tex0, coord, 0);
    }
    return textureLoad(src_tex1, coord, 0);
}"#,
        ),
        HiZSourceKind::DepthMsaa => (
            "@group(0) @binding(1) var src_tex0: texture_depth_multisampled_2d;\n@group(0) @binding(2) var src_tex1: texture_depth_multisampled_2d;",
            r#"fn load_src_inbounds(coord: vec2<i32>, layer: u32) -> f32 {
    let n = u.src_info.z;
    if layer == 0u {
        if n == 4u {
            let d0 = textureLoad(src_tex0, coord, 0);
            let d1 = textureLoad(src_tex0, coord, 1);
            let d2 = textureLoad(src_tex0, coord, 2);
            let d3 = textureLoad(src_tex0, coord, 3);
            return max(max(d0, d1), max(d2, d3));
        }
        if n == 2u {
            return max(textureLoad(src_tex0, coord, 0), textureLoad(src_tex0, coord, 1));
        }
        var d = textureLoad(src_tex0, coord, 0);
        for (var s: i32 = 1; s < i32(n); s = s + 1) {
            d = max(d, textureLoad(src_tex0, coord, s));
        }
        return d;
    }
    if n == 4u {
        let d0 = textureLoad(src_tex1, coord, 0);
        let d1 = textureLoad(src_tex1, coord, 1);
        let d2 = textureLoad(src_tex1, coord, 2);
        let d3 = textureLoad(src_tex1, coord, 3);
        return max(max(d0, d1), max(d2, d3));
    }
    if n == 2u {
        return max(textureLoad(src_tex1, coord, 0), textureLoad(src_tex1, coord, 1));
    }
    var d = textureLoad(src_tex1, coord, 0);
    for (var s: i32 = 1; s < i32(n); s = s + 1) {
        d = max(d, textureLoad(src_tex1, coord, s));
    }
    return d;
}

fn load_src(px: i32, py: i32, layer: u32) -> f32 {
    let cx = clamp(px, 0, i32(u.src_info.x) - 1);
    let cy = clamp(py, 0, i32(u.src_info.y) - 1);
    return load_src_inbounds(vec2<i32>(cx, cy), layer);
}"#,
        ),
        HiZSourceKind::R32Mip => (
            "@group(0) @binding(1) var src_tex: texture_2d_array<f32>;",
            r#"fn load_src(px: i32, py: i32, layer: u32) -> f32 {
    let cx = clamp(px, 0, i32(u.src_info.x) - 1);
    let cy = clamp(py, 0, i32(u.src_info.y) - 1);
    return textureLoad(src_tex, vec2<i32>(cx, cy), i32(layer), 0).r;
}"#,
        ),
    };

    format!(
        r#"struct HiZPassUniforms {{
    src_info: vec4<u32>,
    mip01_dims: vec4<u32>,
    mip23_dims: vec4<u32>,
}};

@group(0) @binding(0) var<uniform> u: HiZPassUniforms;
{src_decl}

@group(1) @binding(0) var dst_mip0: texture_storage_2d_array<r32float, write>;
@group(1) @binding(1) var dst_mip1: texture_storage_2d_array<r32float, write>;
@group(1) @binding(2) var dst_mip2: texture_storage_2d_array<r32float, write>;
@group(1) @binding(3) var dst_mip3: texture_storage_2d_array<r32float, write>;

// 40x40 L0 tile + 20x20 L1 tile + 10x10 L2 tile = 2100 f32s (8,400 B <= 16,352 B WebGPU limit),
// holding the up-to-+7 odd-dimension border texels needed when L1/L2/L3 hit the right/bottom edge.
var<workgroup> tile0: array<f32, 1600>;
var<workgroup> tile1: array<f32, 400>;
var<workgroup> tile2: array<f32, 100>;

{load_fn}

fn reduce_src_cell(x0: u32, y0: u32, src_w: u32, src_h: u32, w0: u32, h0: u32, layer: u32) -> f32 {{
    let sx = i32(x0 * 2u);
    let sy = i32(y0 * 2u);
    let extra_x = (x0 + 1u == w0) && ((src_w & 1u) != 0u) && (src_w > 1u);
    let extra_y = (y0 + 1u == h0) && ((src_h & 1u) != 0u) && (src_h > 1u);
    var m = max(
        max(load_src(sx, sy, layer), load_src(sx + 1, sy, layer)),
        max(load_src(sx, sy + 1, layer), load_src(sx + 1, sy + 1, layer)),
    );
    if extra_x {{
        m = max(m, max(load_src(sx + 2, sy, layer), load_src(sx + 2, sy + 1, layer)));
    }}
    if extra_y {{
        m = max(m, max(load_src(sx, sy + 2, layer), load_src(sx + 1, sy + 2, layer)));
    }}
    if extra_x && extra_y {{
        m = max(m, load_src(sx + 2, sy + 2, layer));
    }}
    return m;
}}

@compute @workgroup_size(16, 16, 1)
fn cs_hiz_spd(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
) {{
    let layer = wg.z;
    let layer_i = i32(layer);
    let num_mips = u.src_info.w;
    let src_w = u.src_info.x;
    let src_h = u.src_info.y;
    let w0 = u.mip01_dims.x;
    let h0 = u.mip01_dims.y;
    let base0_x = wg.x * 32u;
    let base0_y = wg.y * 32u;

    let rem0_x = select(0u, w0 - base0_x, w0 > base0_x);
    let rem0_y = select(0u, h0 - base0_y, h0 > base0_y);
    let lim0_x = select(min(32u, rem0_x), rem0_x, rem0_x <= 39u);
    let lim0_y = select(min(32u, rem0_y), rem0_y, rem0_y <= 39u);

    for (var ly: u32 = lid.y; ly < lim0_y; ly = ly + 16u) {{
        for (var lx: u32 = lid.x; lx < lim0_x; lx = lx + 16u) {{
            let gx = base0_x + lx;
            let gy = base0_y + ly;
            let d = reduce_src_cell(gx, gy, src_w, src_h, w0, h0, layer);
            tile0[ly * 40u + lx] = d;
            if lx < 32u && ly < 32u {{
                textureStore(dst_mip0, vec2<i32>(i32(gx), i32(gy)), layer_i, vec4<f32>(d, 0.0, 0.0, 1.0));
            }}
        }}
    }}
    workgroupBarrier();
    if num_mips <= 1u {{
        return;
    }}

    let w1 = u.mip01_dims.z;
    let h1 = u.mip01_dims.w;
    let base1_x = wg.x * 16u;
    let base1_y = wg.y * 16u;
    let rem1_x = select(0u, w1 - base1_x, w1 > base1_x);
    let rem1_y = select(0u, h1 - base1_y, h1 > base1_y);
    let lim1_x = select(min(16u, rem1_x), rem1_x, rem1_x <= 19u);
    let lim1_y = select(min(16u, rem1_y), rem1_y, rem1_y <= 19u);

    for (var ly: u32 = lid.y; ly < lim1_y; ly = ly + 16u) {{
        for (var lx: u32 = lid.x; lx < lim1_x; lx = lx + 16u) {{
            let gx1 = base1_x + lx;
            let gy1 = base1_y + ly;
            let sx = lx * 2u;
            let sy = ly * 2u;
            let sx1 = min(sx + 1u, lim0_x - 1u);
            let sy1 = min(sy + 1u, lim0_y - 1u);
            let extra_x = (gx1 + 1u == w1) && ((w0 & 1u) != 0u) && (w0 > 1u);
            let extra_y = (gy1 + 1u == h1) && ((h0 & 1u) != 0u) && (h0 > 1u);
            var m = max(
                max(tile0[sy * 40u + sx], tile0[sy * 40u + sx1]),
                max(tile0[sy1 * 40u + sx], tile0[sy1 * 40u + sx1]),
            );
            if extra_x {{
                let sx2 = min(sx + 2u, lim0_x - 1u);
                m = max(m, max(tile0[sy * 40u + sx2], tile0[sy1 * 40u + sx2]));
            }}
            if extra_y {{
                let sy2 = min(sy + 2u, lim0_y - 1u);
                m = max(m, max(tile0[sy2 * 40u + sx], tile0[sy2 * 40u + sx1]));
            }}
            if extra_x && extra_y {{
                let sx2 = min(sx + 2u, lim0_x - 1u);
                let sy2 = min(sy + 2u, lim0_y - 1u);
                m = max(m, tile0[sy2 * 40u + sx2]);
            }}
            tile1[ly * 20u + lx] = m;
            if lx < 16u && ly < 16u {{
                textureStore(dst_mip1, vec2<i32>(i32(gx1), i32(gy1)), layer_i, vec4<f32>(m, 0.0, 0.0, 1.0));
            }}
        }}
    }}
    workgroupBarrier();
    if num_mips <= 2u {{
        return;
    }}

    let w2 = u.mip23_dims.x;
    let h2 = u.mip23_dims.y;
    let base2_x = wg.x * 8u;
    let base2_y = wg.y * 8u;
    let rem2_x = select(0u, w2 - base2_x, w2 > base2_x);
    let rem2_y = select(0u, h2 - base2_y, h2 > base2_y);
    let lim2_x = select(min(8u, rem2_x), rem2_x, rem2_x <= 9u);
    let lim2_y = select(min(8u, rem2_y), rem2_y, rem2_y <= 9u);

    if lid.x < lim2_x && lid.y < lim2_y {{
        let gx2 = base2_x + lid.x;
        let gy2 = base2_y + lid.y;
        let sx = lid.x * 2u;
        let sy = lid.y * 2u;
        let sx1 = min(sx + 1u, lim1_x - 1u);
        let sy1 = min(sy + 1u, lim1_y - 1u);
        let extra_x = (gx2 + 1u == w2) && ((w1 & 1u) != 0u) && (w1 > 1u);
        let extra_y = (gy2 + 1u == h2) && ((h1 & 1u) != 0u) && (h1 > 1u);
        var m = max(
            max(tile1[sy * 20u + sx], tile1[sy * 20u + sx1]),
            max(tile1[sy1 * 20u + sx], tile1[sy1 * 20u + sx1]),
        );
        if extra_x {{
            let sx2 = min(sx + 2u, lim1_x - 1u);
            m = max(m, max(tile1[sy * 20u + sx2], tile1[sy1 * 20u + sx2]));
        }}
        if extra_y {{
            let sy2 = min(sy + 2u, lim1_y - 1u);
            m = max(m, max(tile1[sy2 * 20u + sx], tile1[sy2 * 20u + sx1]));
        }}
        if extra_x && extra_y {{
            let sx2 = min(sx + 2u, lim1_x - 1u);
            let sy2 = min(sy + 2u, lim1_y - 1u);
            m = max(m, tile1[sy2 * 20u + sx2]);
        }}
        tile2[lid.y * 10u + lid.x] = m;
        if lid.x < 8u && lid.y < 8u {{
            textureStore(dst_mip2, vec2<i32>(i32(gx2), i32(gy2)), layer_i, vec4<f32>(m, 0.0, 0.0, 1.0));
        }}
    }}
    workgroupBarrier();
    if num_mips <= 3u {{
        return;
    }}

    let w3 = u.mip23_dims.z;
    let h3 = u.mip23_dims.w;
    let base3_x = wg.x * 4u;
    let base3_y = wg.y * 4u;
    let rem3_x = select(0u, w3 - base3_x, w3 > base3_x);
    let rem3_y = select(0u, h3 - base3_y, h3 > base3_y);
    let lim3_x = min(4u, rem3_x);
    let lim3_y = min(4u, rem3_y);

    if lid.x < lim3_x && lid.y < lim3_y {{
        let gx3 = base3_x + lid.x;
        let gy3 = base3_y + lid.y;
        let sx = lid.x * 2u;
        let sy = lid.y * 2u;
        let sx1 = min(sx + 1u, lim2_x - 1u);
        let sy1 = min(sy + 1u, lim2_y - 1u);
        let extra_x = (gx3 + 1u == w3) && ((w2 & 1u) != 0u) && (w2 > 1u);
        let extra_y = (gy3 + 1u == h3) && ((h2 & 1u) != 0u) && (h2 > 1u);
        var m = max(
            max(tile2[sy * 10u + sx], tile2[sy * 10u + sx1]),
            max(tile2[sy1 * 10u + sx], tile2[sy1 * 10u + sx1]),
        );
        if extra_x {{
            let sx2 = min(sx + 2u, lim2_x - 1u);
            m = max(m, max(tile2[sy * 10u + sx2], tile2[sy1 * 10u + sx2]));
        }}
        if extra_y {{
            let sy2 = min(sy + 2u, lim2_y - 1u);
            m = max(m, max(tile2[sy2 * 10u + sx], tile2[sy2 * 10u + sx1]));
        }}
        if extra_x && extra_y {{
            let sx2 = min(sx + 2u, lim2_x - 1u);
            let sy2 = min(sy + 2u, lim2_y - 1u);
            m = max(m, tile2[sy2 * 10u + sx2]);
        }}
        textureStore(dst_mip3, vec2<i32>(i32(gx3), i32(gy3)), layer_i, vec4<f32>(m, 0.0, 0.0, 1.0));
    }}
}}
"#
    )
}
