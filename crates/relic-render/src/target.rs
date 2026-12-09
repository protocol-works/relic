//! MSAA offscreen render targets with depth, plus CPU readback ([`OffscreenTarget`]).

use std::sync::mpsc;

use crate::context::{RenderError, TargetFormats};

/// A color + depth target. With `samples > 1` it renders into a multisampled texture and
/// resolves into [`Self::resolve_view`], which can be sampled (e.g. by [`crate::BlitPass`])
/// or read back with [`Self::read_rgba`].
#[derive(Debug)]
pub struct OffscreenTarget {
    width: u32,
    height: u32,
    formats: TargetFormats,
    msaa_view: Option<wgpu::TextureView>,
    resolve_texture: wgpu::Texture,
    resolve_view: wgpu::TextureView,
    depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
}

impl OffscreenTarget {
    /// Allocates a `width × height` target (each side clamped to at least 1).
    pub fn new(device: &wgpu::Device, width: u32, height: u32, formats: TargetFormats) -> Self {
        let (width, height) = (width.max(1), height.max(1));
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let texture = |label: &str, samples: u32, format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size,
                mip_level_count: 1,
                sample_count: samples,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let samples = formats.samples.max(1);
        let msaa_view = (samples > 1).then(|| {
            texture(
                "relic-target-msaa",
                samples,
                formats.color,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            )
            .create_view(&Default::default())
        });
        let resolve_texture = texture(
            "relic-target-color",
            1,
            formats.color,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        );
        let resolve_view = resolve_texture.create_view(&Default::default());
        let depth_texture = texture(
            "relic-target-depth",
            samples,
            formats.depth,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let depth_view = depth_texture.create_view(&Default::default());
        Self {
            width,
            height,
            formats: TargetFormats { samples, ..formats },
            msaa_view,
            resolve_texture,
            resolve_view,
            depth_texture,
            depth_view,
        }
    }

    /// Width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Width / height.
    pub fn aspect(&self) -> f32 {
        self.width as f32 / self.height as f32
    }

    /// Reallocates GPU attachments in place only when `(width, height)` (clamped to `>= 1`)
    /// differs from the current dimensions. Returns `true` when reallocated (so callers holding a
    /// [`crate::BlitSource`] over [`Self::resolve_view`] know to rebind).
    pub fn ensure_size(&mut self, device: &wgpu::Device, width: u32, height: u32) -> bool {
        let (w, h) = (width.max(1), height.max(1));
        if self.width == w && self.height == h {
            return false;
        }
        *self = Self::new(device, w, h, self.formats);
        true
    }

    /// The formats passes must be built with to draw into this target.
    pub fn formats(&self) -> TargetFormats {
        self.formats
    }

    /// MSAA sample count (`>= 1`) of the color and depth attachments.
    #[inline]
    pub fn samples(&self) -> u32 {
        self.formats.samples
    }

    /// The single-sample color texture (the MSAA resolve destination).
    pub fn resolve_texture(&self) -> &wgpu::Texture {
        &self.resolve_texture
    }

    /// A view of [`Self::resolve_texture`].
    pub fn resolve_view(&self) -> &wgpu::TextureView {
        &self.resolve_view
    }

    /// The depth attachment texture (`1×` or multisampled matching [`Self::samples`]).
    #[inline]
    pub fn depth_texture(&self) -> &wgpu::Texture {
        &self.depth_texture
    }

    /// A view of [`Self::depth_texture`] suitable for post-processing passes such as SSAO.
    #[inline]
    pub fn depth_view(&self) -> &wgpu::TextureView {
        &self.depth_view
    }

    /// Begins a render pass that clears color to `clear` (in the target's encoding) and
    /// depth to `1.0`, resolving MSAA on completion.
    pub fn begin<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
        clear: wgpu::Color,
    ) -> wgpu::RenderPass<'e> {
        self.begin_with_msaa_store(encoder, clear, false)
    }

    /// Begins a render pass that clears color to `clear` and depth to `1.0`, resolving MSAA on
    /// completion and retaining the multisampled color buffer when `preserve_msaa == true` so a
    /// subsequent [`Self::begin_load`] continuation pass can render over the preserved `1×` or
    /// `4×` MSAA color and depth samples (for example after [`crate::TransmissionGrabChain::capture_target`]).
    pub fn begin_with_msaa_store<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
        clear: wgpu::Color,
        preserve_msaa: bool,
    ) -> wgpu::RenderPass<'e> {
        let (view, resolve_target) = match &self.msaa_view {
            Some(msaa) => (msaa, Some(&self.resolve_view)),
            None => (&self.resolve_view, None),
        };
        let store = if self.msaa_view.is_some() && !preserve_msaa {
            wgpu::StoreOp::Discard
        } else {
            wgpu::StoreOp::Store
        };
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-offscreen-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear),
                    store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    /// Begins a continuation render pass loading existing color (both `1×` and `4×` MSAA) and
    /// depth (`LoadOp::Load`), resolving MSAA into [`Self::resolve_view`] on completion.
    ///
    /// Pair with [`Self::begin_with_msaa_store`]`(..., true)` on the preceding pass when
    /// [`Self::samples`]`() > 1`.
    pub fn begin_load<'e>(&self, encoder: &'e mut wgpu::CommandEncoder) -> wgpu::RenderPass<'e> {
        let (view, resolve_target) = match &self.msaa_view {
            Some(msaa) => (msaa, Some(&self.resolve_view)),
            None => (&self.resolve_view, None),
        };
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-offscreen-load-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    /// Copies the resolved color back to the CPU as tightly packed RGBA8 rows
    /// (`width * height * 4` bytes, top row first). Blocks until the GPU finishes.
    ///
    /// Supports `Rgba8Unorm[Srgb]` and `Bgra8Unorm[Srgb]` (BGRA is swizzled to RGBA).
    /// For `*Srgb` formats the bytes are sRGB-encoded, ready to write to a PNG.
    pub fn read_rgba(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<u8>, RenderError> {
        use wgpu::TextureFormat as F;
        let bgra = match self.formats.color {
            F::Rgba8Unorm | F::Rgba8UnormSrgb => false,
            F::Bgra8Unorm | F::Bgra8UnormSrgb => true,
            other => return Err(RenderError::UnsupportedFormat(other)),
        };
        let row = self.width * 4;
        let padded =
            row.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-readback"),
            size: u64::from(padded) * u64::from(self.height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-readback-encoder"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.resolve_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);

        let (tx, rx) = mpsc::channel();
        buffer.map_async(wgpu::MapMode::Read, .., move |result| {
            // The receiver outlives the poll below; a send error cannot be acted on here.
            let _ = tx.send(result);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| RenderError::Readback(e.to_string()))?;
        rx.recv()
            .map_err(|e| RenderError::Readback(e.to_string()))?
            .map_err(|e| RenderError::Readback(e.to_string()))?;

        let mut out = Vec::with_capacity((row * self.height) as usize);
        {
            let view = buffer
                .get_mapped_range(..)
                .map_err(|e| RenderError::Readback(e.to_string()))?;
            for y in 0..self.height as usize {
                let start = y * padded as usize;
                out.extend_from_slice(&view[start..start + row as usize]);
            }
        }
        buffer.unmap();
        if bgra {
            for px in out.as_chunks_mut::<4>().0 {
                px.swap(0, 2);
            }
        }
        Ok(out)
    }
}
