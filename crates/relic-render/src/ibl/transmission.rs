//! Auto-resizing HDR opaque scene grab pyramid ([`TransmissionGrabChain`]) for screen-space
//! refractive transmission and underwater refraction.

use bytemuck::Zeroable;
use wgpu::util::DeviceExt;

use super::{
    GRAB_CHAIN_WGSL, GrabDownsampleUniforms, IBL_FORMAT, TRANSMISSION_GRAB_MIPS,
    create_fullscreen_ibl_pipeline, create_trilinear_clamp_sampler,
};
use crate::context::{supports_hdr_compact, uniform_entry};
use crate::target::OffscreenTarget;
use crate::texture::sampled_texture_entry;
use crate::timing::{PassTimer, sub_pass_writes};

#[derive(Debug)]
struct GrabAllocation {
    width: u32,
    height: u32,
    mip_count: u32,
    format: wgpu::TextureFormat,
    texture: wgpu::Texture,
    full_view: wgpu::TextureView,
    mip_views: Vec<wgpu::TextureView>,
    mip_sizes: Vec<(u32, u32)>,
    down_bgs: Vec<wgpu::BindGroup>,
}

/// Auto-resizing HDR (`Rgba16Float` or compact `Rg11b10Ufloat`) opaque scene grab pyramid
/// (`mip 0` full-res .. `mip 4` 1/16-res) for roughness-blurred screen-space refractive
/// transmission.
#[derive(Debug)]
pub struct TransmissionGrabChain {
    shader: wgpu::ShaderModule,
    bgl: wgpu::BindGroupLayout,
    pl: wgpu::PipelineLayout,
    copy_pipeline: wgpu::RenderPipeline,
    downsample_pipeline: wgpu::RenderPipeline,
    copy_pipeline_compact: Option<wgpu::RenderPipeline>,
    downsample_pipeline_compact: Option<wgpu::RenderPipeline>,
    sampler: wgpu::Sampler,
    ubos: [wgpu::Buffer; TRANSMISSION_GRAB_MIPS as usize],
    alloc: GrabAllocation,
    cached_copy_bg: Option<(wgpu::TextureView, wgpu::TextureFormat, wgpu::BindGroup)>,
    ubos_uploaded: bool,
}

impl TransmissionGrabChain {
    /// Selects compact `Rg11b10Ufloat` when `target_color` is compact HDR on a device with
    /// [`crate::HDR_COMPACT_FEATURES`], falling back to `Rgba16Float` otherwise.
    #[inline]
    pub(crate) fn select_format(
        device: &wgpu::Device,
        target_color: wgpu::TextureFormat,
    ) -> wgpu::TextureFormat {
        if target_color == wgpu::TextureFormat::Rg11b10Ufloat && supports_hdr_compact(device) {
            wgpu::TextureFormat::Rg11b10Ufloat
        } else {
            IBL_FORMAT
        }
    }

    /// Allocates a [`TransmissionGrabChain`] initially sized to `(width, height)` (auto-resized
    /// on [`Self::ensure_size`] or [`Self::capture`]).
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        Self::new_with_format(device, width, height, IBL_FORMAT, true)
    }

    /// Allocates a [`TransmissionGrabChain`] matched to `target_color` and `with_mips` (allocating
    /// only `mip 0` when no rough transmissive surface requires blurred mips).
    pub(crate) fn new_for_target(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        target_color: wgpu::TextureFormat,
        with_mips: bool,
    ) -> Self {
        let format = Self::select_format(device, target_color);
        Self::new_with_format(device, width, height, format, with_mips)
    }

    fn new_with_format(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        with_mips: bool,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-transmission-grab-shader"),
            source: wgpu::ShaderSource::Wgsl(GRAB_CHAIN_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-transmission-grab-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                sampled_texture_entry(2),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-transmission-grab-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let copy_pipeline = create_fullscreen_ibl_pipeline(
            device,
            "relic-transmission-grab-copy-pipeline",
            &pl,
            &shader,
            "fs_grab_copy",
            IBL_FORMAT,
        );
        let downsample_pipeline = create_fullscreen_ibl_pipeline(
            device,
            "relic-transmission-grab-downsample-pipeline",
            &pl,
            &shader,
            "fs_grab_downsample",
            IBL_FORMAT,
        );
        let sampler = create_trilinear_clamp_sampler(device, "relic-transmission-grab-sampler");
        let ubos = std::array::from_fn(|i| {
            let label = format!("relic-transmission-grab-ub-{i}");
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&label),
                contents: bytemuck::bytes_of(&GrabDownsampleUniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });
        let alloc = Self::allocate(
            device,
            &bgl,
            &sampler,
            &ubos,
            (width, height),
            format,
            with_mips,
        );

        Self {
            shader,
            bgl,
            pl,
            copy_pipeline,
            downsample_pipeline,
            copy_pipeline_compact: None,
            downsample_pipeline_compact: None,
            sampler,
            ubos,
            alloc,
            cached_copy_bg: None,
            ubos_uploaded: false,
        }
    }

    fn allocate(
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        ubos: &[wgpu::Buffer; TRANSMISSION_GRAB_MIPS as usize],
        (width, height): (u32, u32),
        format: wgpu::TextureFormat,
        with_mips: bool,
    ) -> GrabAllocation {
        let w = width.max(1);
        let h = height.max(1);
        let max_valid_mips = w.max(h).ilog2() + 1;
        let mip_count = if with_mips {
            TRANSMISSION_GRAB_MIPS.min(max_valid_mips).max(1)
        } else {
            1
        };

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-transmission-grab-tex"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let full_view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("relic-transmission-grab-full-view"),
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_mip_level: 0,
            mip_level_count: Some(mip_count),
            ..Default::default()
        });

        let mut mip_views = Vec::with_capacity(mip_count as usize);
        let mut mip_sizes = Vec::with_capacity(mip_count as usize);
        let (mut mw, mut mh) = (w, h);
        for level in 0..mip_count {
            mip_sizes.push((mw, mh));
            mip_views.push(texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("relic-transmission-grab-mip-view"),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            }));
            mw = (mw / 2).max(1);
            mh = (mh / 2).max(1);
        }

        let mut down_bgs = Vec::with_capacity(mip_count.saturating_sub(1) as usize);
        for level in 1..(mip_count as usize) {
            down_bgs.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-transmission-grab-down-bg"),
                layout: bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: ubos[level].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&mip_views[level - 1]),
                    },
                ],
            }));
        }

        GrabAllocation {
            width: w,
            height: h,
            mip_count,
            format,
            texture,
            full_view,
            mip_views,
            mip_sizes,
            down_bgs,
        }
    }

    /// Reallocates the 5-mip `Rgba16Float` grab pyramid if `(width, height)` changed.
    /// Returns `true` if reallocated.
    pub fn ensure_size(&mut self, device: &wgpu::Device, width: u32, height: u32) -> bool {
        self.ensure_layout(device, width, height, IBL_FORMAT, true)
    }

    /// Ensures the grab texture matches `(width, height)`, the optimal HDR format for
    /// `target_color` (`Rg11b10Ufloat` when compact HDR is active, `Rgba16Float` otherwise), and
    /// at least the mip depth required by `with_mips`.
    pub(crate) fn ensure_for_target(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        target_color: wgpu::TextureFormat,
        with_mips: bool,
    ) -> bool {
        let format = Self::select_format(device, target_color);
        self.ensure_layout(device, width, height, format, with_mips)
    }

    fn ensure_layout(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        with_mips: bool,
    ) -> bool {
        let (w, h) = (width.max(1), height.max(1));
        let needed_mips = if with_mips {
            TRANSMISSION_GRAB_MIPS.min(w.max(h).ilog2() + 1).max(1)
        } else {
            1
        };
        if self.alloc.width == w
            && self.alloc.height == h
            && self.alloc.format == format
            && self.alloc.mip_count >= needed_mips
        {
            return false;
        }
        self.alloc = Self::allocate(
            device,
            &self.bgl,
            &self.sampler,
            &self.ubos,
            (w, h),
            format,
            with_mips,
        );
        self.cached_copy_bg = None;
        self.ubos_uploaded = false;
        true
    }

    fn encode_mip0_shader_copy(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        src_view: &wgpu::TextureView,
        timer: Option<&PassTimer>,
    ) {
        let fmt = self.alloc.format;
        let copy_hit = self
            .cached_copy_bg
            .as_ref()
            .is_some_and(|(v, f, _)| v == src_view && *f == fmt);
        if !copy_hit {
            let copy_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-transmission-grab-copy-bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.ubos[0].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(src_view),
                    },
                ],
            });
            self.cached_copy_bg = Some((src_view.clone(), fmt, copy_bg));
        }

        let pipeline = if fmt == wgpu::TextureFormat::Rg11b10Ufloat {
            self.copy_pipeline_compact.get_or_insert_with(|| {
                create_fullscreen_ibl_pipeline(
                    device,
                    "relic-transmission-grab-copy-compact-pipeline",
                    &self.pl,
                    &self.shader,
                    "fs_grab_copy",
                    wgpu::TextureFormat::Rg11b10Ufloat,
                )
            })
        } else {
            &self.copy_pipeline
        };

        if let Some((_, _, copy_bg)) = &self.cached_copy_bg {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("relic-transmission-grab-mip0-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.alloc.mip_views[0],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: sub_pass_writes(timer, "transmission", "transmission"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, copy_bg, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    fn encode_downsample_mips(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        timer: Option<&PassTimer>,
    ) {
        if self.alloc.mip_count <= 1 {
            return;
        }
        if !self.ubos_uploaded {
            for level in 1..(self.alloc.mip_count as usize) {
                let (prev_w, prev_h) = self.alloc.mip_sizes[level - 1];
                let u = GrabDownsampleUniforms {
                    inv_src_size: [1.0 / (prev_w as f32), 1.0 / (prev_h as f32), 0.0, 0.0],
                };
                queue.write_buffer(&self.ubos[level], 0, bytemuck::bytes_of(&u));
            }
            self.ubos_uploaded = true;
        }

        let pipeline = if self.alloc.format == wgpu::TextureFormat::Rg11b10Ufloat {
            self.downsample_pipeline_compact.get_or_insert_with(|| {
                create_fullscreen_ibl_pipeline(
                    device,
                    "relic-transmission-grab-downsample-compact-pipeline",
                    &self.pl,
                    &self.shader,
                    "fs_grab_downsample",
                    wgpu::TextureFormat::Rg11b10Ufloat,
                )
            })
        } else {
            &self.downsample_pipeline
        };

        for level in 1..(self.alloc.mip_count as usize) {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("relic-transmission-grab-downsample-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.alloc.mip_views[level],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: sub_pass_writes(timer, "transmission", "transmission"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.alloc.down_bgs[level - 1], &[]);
            pass.draw(0..3, 0..1);
        }
    }

    /// Copies the `1×` resolved opaque scene color `src_view` (`width × height`) into `mip 0`
    /// and downsamples/blurs `mip 1..mip_count` for roughness-blurred refractive glass sampling.
    pub fn capture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        src_view: &wgpu::TextureView,
        width: u32,
        height: u32,
    ) {
        self.ensure_size(device, width, height);
        self.encode_mip0_shader_copy(device, encoder, src_view, None);
        self.encode_downsample_mips(device, queue, encoder, None);
    }

    /// Convenience wrapper capturing [`OffscreenTarget::resolve_view`] at the target's dimensions.
    pub fn capture_target(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenTarget,
    ) {
        self.capture_target_levels(device, queue, encoder, target, true, None);
    }

    /// [`Self::capture_target`], using a zero-shader hardware `copy_texture_to_texture` blit for
    /// `mip 0` whenever `target`'s color format matches the HDR grab format (`Rgba16Float` or
    /// `Rg11b10Ufloat`), and skipping blurred downsample passes unless `with_mips` is `true`.
    pub(crate) fn capture_target_levels(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenTarget,
        with_mips: bool,
        timer: Option<&PassTimer>,
    ) {
        let (w, h) = (target.width(), target.height());
        let target_fmt = target.formats().color;
        self.ensure_for_target(device, w, h, target_fmt, with_mips);

        if target_fmt == self.alloc.format {
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: target.resolve_texture(),
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &self.alloc.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: self.alloc.width,
                    height: self.alloc.height,
                    depth_or_array_layers: 1,
                },
            );
        } else {
            self.encode_mip0_shader_copy(device, encoder, target.resolve_view(), timer);
        }

        if with_mips {
            self.encode_downsample_mips(device, queue, encoder, timer);
        }
    }

    /// Full multi-mip 2D [`wgpu::TextureView`] (`0..self.mip_count()`).
    #[inline]
    pub fn view(&self) -> &wgpu::TextureView {
        &self.alloc.full_view
    }

    /// Trilinear `ClampToEdge` [`wgpu::Sampler`] for sampling across mips `0..self.mip_count()`.
    #[inline]
    pub fn sampler(&self) -> &wgpu::Sampler {
        &self.sampler
    }

    /// Base-mip width in pixels.
    #[inline]
    pub fn width(&self) -> u32 {
        self.alloc.width
    }

    /// Base-mip height in pixels.
    #[inline]
    pub fn height(&self) -> u32 {
        self.alloc.height
    }

    /// Number of allocated mip levels (`1..=5`).
    #[inline]
    pub fn mip_count(&self) -> u32 {
        self.alloc.mip_count
    }

    /// Allocated color format (`Rgba16Float` or compact `Rg11b10Ufloat`).
    #[inline]
    pub fn format(&self) -> wgpu::TextureFormat {
        self.alloc.format
    }
}

#[cfg(test)]
mod tests {
    use super::TransmissionGrabChain;
    use crate::{GpuContext, GpuContextOptions, OffscreenTarget, TargetFormats};

    #[test]
    fn low_roughness_mip0_allocation_upgrades_without_churn_and_selects_compact_hdr() {
        let Ok(gpu) = GpuContext::headless_with(
            GpuContextOptions::default()
                .with_hdr_compact(true)
                .with_shader_f16(true),
        ) else {
            return;
        };
        let compact_formats = TargetFormats::hdr_compact(gpu.device.features(), 1);
        let target = OffscreenTarget::new(&gpu.device, 128, 96, compact_formats);

        let mut grab = TransmissionGrabChain::new_for_target(
            &gpu.device,
            128,
            96,
            compact_formats.color,
            false,
        );
        assert_eq!(grab.mip_count(), 1);
        assert_eq!(grab.format(), compact_formats.color);

        // Repeat mip-0 ensure: zero reallocation churn.
        assert!(!grab.ensure_for_target(&gpu.device, 128, 96, compact_formats.color, false));

        // Rough glass enters view: upgrades from 1 mip to 5 mips.
        assert!(grab.ensure_for_target(&gpu.device, 128, 96, compact_formats.color, true));
        assert_eq!(grab.mip_count(), 5);

        // Rough glass leaves view while clear glass remains: reuses 5-mip allocation without churn.
        assert!(!grab.ensure_for_target(&gpu.device, 128, 96, compact_formats.color, false));
        assert_eq!(grab.mip_count(), 5);

        // Both DMA mip-0 copy and full 5-mip downsample record cleanly without validation errors.
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        grab.capture_target_levels(&gpu.device, &gpu.queue, &mut encoder, &target, false, None);
        grab.capture_target_levels(&gpu.device, &gpu.queue, &mut encoder, &target, true, None);
        gpu.queue.submit([encoder.finish()]);
    }
}
