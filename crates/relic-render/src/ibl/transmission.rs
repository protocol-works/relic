//! Auto-resizing 5-mip `Rgba16Float` opaque scene grab pyramid ([`TransmissionGrabChain`]) for
//! roughness-blurred screen-space refractive transmission.

use bytemuck::Zeroable;
use wgpu::util::DeviceExt;

use super::{
    GRAB_CHAIN_WGSL, GrabDownsampleUniforms, IBL_FORMAT, TRANSMISSION_GRAB_MIPS,
    create_fullscreen_ibl_pipeline, create_trilinear_clamp_sampler,
};
use crate::context::uniform_entry;
use crate::target::OffscreenTarget;
use crate::texture::sampled_texture_entry;

#[derive(Debug)]
struct GrabAllocation {
    width: u32,
    height: u32,
    mip_count: u32,
    _texture: wgpu::Texture,
    full_view: wgpu::TextureView,
    mip_views: Vec<wgpu::TextureView>,
    mip_sizes: Vec<(u32, u32)>,
    down_bgs: Vec<wgpu::BindGroup>,
}

/// Auto-resizing 5-mip `Rgba16Float` opaque scene grab pyramid (`mip 0` full-res .. `mip 4`
/// 1/16-res) for roughness-blurred screen-space refractive transmission.
#[derive(Debug)]
pub struct TransmissionGrabChain {
    bgl: wgpu::BindGroupLayout,
    copy_pipeline: wgpu::RenderPipeline,
    downsample_pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    ubos: [wgpu::Buffer; TRANSMISSION_GRAB_MIPS as usize],
    alloc: GrabAllocation,
    cached_copy_bg: Option<(wgpu::TextureView, wgpu::BindGroup)>,
    ubos_uploaded: bool,
}

impl TransmissionGrabChain {
    /// Allocates a [`TransmissionGrabChain`] initially sized to `(width, height)` (auto-resized
    /// on [`Self::ensure_size`] or [`Self::capture`]).
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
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
        let alloc = Self::allocate(device, &bgl, &sampler, &ubos, width, height);

        Self {
            bgl,
            copy_pipeline,
            downsample_pipeline,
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
        width: u32,
        height: u32,
    ) -> GrabAllocation {
        let w = width.max(1);
        let h = height.max(1);
        let max_valid_mips = w.max(h).ilog2() + 1;
        let mip_count = TRANSMISSION_GRAB_MIPS.min(max_valid_mips).max(1);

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
            format: IBL_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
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
            _texture: texture,
            full_view,
            mip_views,
            mip_sizes,
            down_bgs,
        }
    }

    /// Reallocates the 5-mip `Rgba16Float` grab pyramid if `(width, height)` changed.
    /// Returns `true` if reallocated.
    pub fn ensure_size(&mut self, device: &wgpu::Device, width: u32, height: u32) -> bool {
        let (w, h) = (width.max(1), height.max(1));
        if self.alloc.width == w && self.alloc.height == h {
            return false;
        }
        self.alloc = Self::allocate(device, &self.bgl, &self.sampler, &self.ubos, w, h);
        self.cached_copy_bg = None;
        self.ubos_uploaded = false;
        true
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
        self.capture_levels(device, queue, encoder, src_view, (width, height), true);
    }

    /// [`Self::capture`], skipping the blurred mips unless `with_mips`: a reader of `mip 0`
    /// alone, such as water, needs only the copy.
    fn capture_levels(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        src_view: &wgpu::TextureView,
        (width, height): (u32, u32),
        with_mips: bool,
    ) {
        self.ensure_size(device, width, height);

        let copy_hit = self
            .cached_copy_bg
            .as_ref()
            .is_some_and(|(v, _)| v == src_view);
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
            self.cached_copy_bg = Some((src_view.clone(), copy_bg));
        }

        if let Some((_, copy_bg)) = &self.cached_copy_bg {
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
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.copy_pipeline);
            pass.set_bind_group(0, copy_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        if !with_mips {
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
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.downsample_pipeline);
            pass.set_bind_group(0, &self.alloc.down_bgs[level - 1], &[]);
            pass.draw(0..3, 0..1);
        }
    }

    /// Convenience wrapper capturing [`OffscreenTarget::resolve_view`] at the target's dimensions.
    pub fn capture_target(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenTarget,
    ) {
        self.capture_target_levels(device, queue, encoder, target, true);
    }

    /// [`Self::capture_target`], skipping the blurred mips unless `with_mips`; the mips keep
    /// what they last held.
    pub(crate) fn capture_target_levels(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenTarget,
        with_mips: bool,
    ) {
        let size = (target.width(), target.height());
        self.capture_levels(
            device,
            queue,
            encoder,
            target.resolve_view(),
            size,
            with_mips,
        );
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
}
