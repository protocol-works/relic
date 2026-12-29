//! MSAA offscreen render targets with depth, plus CPU readback ([`OffscreenTarget`]).

use std::sync::mpsc;

use crate::context::{DEPTH_FORMAT, RenderError, TargetFormats};

/// A color (+ optional depth) render target.
///
/// With `samples > 1` it renders into a multisampled texture and resolves into
/// [`Self::resolve_view`], which can be sampled (e.g. by [`crate::BlitPass`]) or read back with
/// [`Self::read_rgba`]. When constructed via [`Self::new_color_only`], only the single-sample
/// resolved color texture is allocated — eliminating redundant `4×` MSAA color and depth buffers
/// when an HDR [`crate::EffectComposer`] renders into its own MSAA target first.
#[derive(Debug)]
pub struct OffscreenTarget {
    width: u32,
    height: u32,
    formats: TargetFormats,
    msaa_view: Option<wgpu::TextureView>,
    resolve_texture: wgpu::Texture,
    resolve_view: wgpu::TextureView,
    depth: Option<(wgpu::Texture, wgpu::TextureView)>,
}

impl OffscreenTarget {
    /// Allocates a `width × height` color + depth target (each side clamped to at least 1).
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
            depth: Some((depth_texture, depth_view)),
        }
    }

    /// Allocates a lightweight `1×` color-only `width × height` target (no multisampled color
    /// attachment and no depth attachment) suitable as the resolved LDR destination of
    /// [`crate::EffectComposer`].
    pub fn new_color_only(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        let (width, height) = (width.max(1), height.max(1));
        let resolve_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-target-color"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let resolve_view = resolve_texture.create_view(&Default::default());
        Self {
            width,
            height,
            formats: TargetFormats {
                color: color_format,
                depth: DEPTH_FORMAT,
                samples: 1,
                foveated: false,
            },
            msaa_view: None,
            resolve_texture,
            resolve_view,
            depth: None,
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
    /// differs from the current dimensions, preserving full vs. color-only mode. Returns `true`
    /// when reallocated (so callers holding a [`crate::BlitSource`] over [`Self::resolve_view`]
    /// know to rebind).
    pub fn ensure_size(&mut self, device: &wgpu::Device, width: u32, height: u32) -> bool {
        let (w, h) = (width.max(1), height.max(1));
        if self.width == w && self.height == h {
            return false;
        }
        *self = if self.depth.is_some() {
            Self::new(device, w, h, self.formats)
        } else {
            Self::new_color_only(device, w, h, self.formats.color)
        };
        true
    }

    /// Ensures this target is a lightweight `1×` color-only surface at `(width, height)` with
    /// `color_format`, reallocating only when dimensions, format, or attachment mode differ.
    pub fn ensure_color_only(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        color_format: wgpu::TextureFormat,
    ) -> bool {
        let (w, h) = (width.max(1), height.max(1));
        if self.width == w
            && self.height == h
            && self.formats.color == color_format
            && self.depth.is_none()
            && self.msaa_view.is_none()
        {
            return false;
        }
        *self = Self::new_color_only(device, w, h, color_format);
        true
    }

    /// Ensures this target is a full color + depth target matching `(width, height, formats)`,
    /// reallocating only when dimensions, formats, or attachment mode differ.
    pub fn ensure_full(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        formats: TargetFormats,
    ) -> bool {
        let (w, h) = (width.max(1), height.max(1));
        let normalized = TargetFormats {
            samples: formats.samples.max(1),
            ..formats
        };
        if self.width == w && self.height == h && self.depth.is_some() && self.formats == normalized
        {
            return false;
        }
        *self = Self::new(device, w, h, normalized);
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

    /// Returns `true` if this target allocates a multisampled color buffer (`samples > 1`).
    #[inline]
    pub fn has_msaa(&self) -> bool {
        self.msaa_view.is_some()
    }

    /// Returns `true` if this target allocates a depth buffer (`false` for [`Self::new_color_only`]).
    #[inline]
    pub fn has_depth(&self) -> bool {
        self.depth.is_some()
    }

    /// Estimated GPU texture memory in bytes allocated by this target's color, MSAA, and depth
    /// attachments.
    pub fn estimated_gpu_bytes(&self) -> u64 {
        let pixels = u64::from(self.width) * u64::from(self.height);
        let color_bpp = self
            .formats
            .color
            .block_copy_size(None)
            .map_or(4_u64, u64::from);
        let mut total = pixels * color_bpp;
        if self.msaa_view.is_some() {
            total += pixels * color_bpp * u64::from(self.formats.samples);
        }
        if self.depth.is_some() {
            let depth_bpp = self
                .formats
                .depth
                .block_copy_size(Some(wgpu::TextureAspect::DepthOnly))
                .map_or(4_u64, u64::from);
            total += pixels * depth_bpp * u64::from(self.formats.samples);
        }
        total
    }

    /// The single-sample color texture (the MSAA resolve destination).
    pub fn resolve_texture(&self) -> &wgpu::Texture {
        &self.resolve_texture
    }

    /// A view of [`Self::resolve_texture`].
    pub fn resolve_view(&self) -> &wgpu::TextureView {
        &self.resolve_view
    }

    /// The depth attachment texture (`1×` or multisampled matching [`Self::samples`]), or `None`
    /// on a [`Self::new_color_only`] target.
    #[inline]
    pub fn depth_texture(&self) -> Option<&wgpu::Texture> {
        self.depth.as_ref().map(|(tex, _)| tex)
    }

    /// A view of [`Self::depth_texture`] suitable for post-processing passes such as SSAO, or
    /// `None` on a [`Self::new_color_only`] target.
    #[inline]
    pub fn depth_view(&self) -> Option<&wgpu::TextureView> {
        self.depth.as_ref().map(|(_, view)| view)
    }

    /// Begins a render pass that clears color to `clear` (in the target's encoding) and
    /// depth to `1.0`, resolving MSAA on completion and preserving depth for subsequent passes.
    pub fn begin<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
        clear: wgpu::Color,
    ) -> wgpu::RenderPass<'e> {
        self.begin_with_msaa_and_depth_store(encoder, clear, false, true)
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
        self.begin_with_msaa_and_depth_store(encoder, clear, preserve_msaa, true)
    }

    /// Begins a render pass that clears color to `clear` and depth to `1.0`, resolving MSAA on
    /// completion with explicit tile-memory [`wgpu::StoreOp`] control for both transient MSAA
    /// color (`preserve_msaa`) and depth (`store_depth`).
    ///
    /// Passing `preserve_msaa = false, store_depth = false` lets TBDR GPUs (such as Apple Silicon)
    /// discard both transient `4×` MSAA color and `4×` MSAA depth on-chip without writing them to
    /// DRAM.
    pub fn begin_with_msaa_and_depth_store<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
        clear: wgpu::Color,
        preserve_msaa: bool,
        store_depth: bool,
    ) -> wgpu::RenderPass<'e> {
        self.begin_clear_pass(encoder, clear, preserve_msaa, store_depth, None)
    }

    /// [`Self::begin_with_msaa_and_depth_store`] writing `timestamps` (GPU timings).
    pub(crate) fn begin_clear_pass<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
        clear: wgpu::Color,
        preserve_msaa: bool,
        store_depth: bool,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) -> wgpu::RenderPass<'e> {
        let (view, resolve_target) = match &self.msaa_view {
            Some(msaa) => (msaa, Some(&self.resolve_view)),
            None => (&self.resolve_view, None),
        };
        let color_store = if self.msaa_view.is_some() && !preserve_msaa {
            wgpu::StoreOp::Discard
        } else {
            wgpu::StoreOp::Store
        };
        let depth_store = if store_depth {
            wgpu::StoreOp::Store
        } else {
            wgpu::StoreOp::Discard
        };
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-offscreen-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear),
                    store: color_store,
                },
            })],
            depth_stencil_attachment: self.depth.as_ref().map(|(_, view)| {
                wgpu::RenderPassDepthStencilAttachment {
                    view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: depth_store,
                    }),
                    stencil_ops: None,
                }
            }),
            timestamp_writes: timestamps,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    /// Begins a fragment-free (`color_attachments: &[]`) depth pre-pass clearing depth to `1.0`
    /// and storing it for the color pass ([`Self::begin_after_depth_prepass`]), or returns `None`
    /// on a color-only target.
    pub(crate) fn begin_depth_prepass<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) -> Option<wgpu::RenderPass<'e>> {
        let (_, view) = self.depth.as_ref()?;
        Some(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-depth-prepass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: timestamps,
            occlusion_query_set: None,
            multiview_mask: None,
        }))
    }

    /// Begins a continuation fragment-free depth pre-pass loading the already-populated depth
    /// attachment (`LoadOp::Load`) and storing updated depth (`StoreOp::Store`), used to stamp
    /// late-phase disoccluded indirect draws after Hi-Z pyramid construction.
    #[cfg(any(feature = "compute", feature = "meshlets"))]
    pub(crate) fn begin_depth_prepass_load<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
    ) -> Option<wgpu::RenderPass<'e>> {
        let (_, view) = self.depth.as_ref()?;
        Some(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-depth-prepass-late"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        }))
    }

    /// Begins the main color pass after [`Self::begin_depth_prepass`], clearing color to `clear`
    /// while loading the already-populated depth attachment (`LoadOp::Load`).
    pub(crate) fn begin_after_depth_prepass<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
        clear: wgpu::Color,
        preserve_msaa: bool,
        store_depth: bool,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) -> wgpu::RenderPass<'e> {
        let (view, resolve_target) = match &self.msaa_view {
            Some(msaa) => (msaa, Some(&self.resolve_view)),
            None => (&self.resolve_view, None),
        };
        let color_store = if self.msaa_view.is_some() && !preserve_msaa {
            wgpu::StoreOp::Discard
        } else {
            wgpu::StoreOp::Store
        };
        let depth_store = if store_depth {
            wgpu::StoreOp::Store
        } else {
            wgpu::StoreOp::Discard
        };
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-offscreen-after-prepass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear),
                    store: color_store,
                },
            })],
            depth_stencil_attachment: self.depth.as_ref().map(|(_, view)| {
                wgpu::RenderPassDepthStencilAttachment {
                    view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: depth_store,
                    }),
                    stencil_ops: None,
                }
            }),
            timestamp_writes: timestamps,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    /// Begins a continuation render pass loading existing color (both `1×` and `4×` MSAA) and
    /// depth (`LoadOp::Load`), resolving MSAA into [`Self::resolve_view`] and discarding the
    /// transient multisampled color attachment on completion while preserving depth.
    ///
    /// Pair with [`Self::begin_with_msaa_store`]`(..., true)` on the preceding pass when
    /// [`Self::samples`]`() > 1`.
    pub fn begin_load<'e>(&self, encoder: &'e mut wgpu::CommandEncoder) -> wgpu::RenderPass<'e> {
        self.begin_load_with_depth_store(encoder, true)
    }

    /// Begins a continuation render pass loading existing color and depth (`LoadOp::Load`),
    /// resolving MSAA into [`Self::resolve_view`], discarding transient multisampled color
    /// whenever `samples > 1`, and storing or discarding depth according to `store_depth`.
    pub fn begin_load_with_depth_store<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
        store_depth: bool,
    ) -> wgpu::RenderPass<'e> {
        self.begin_load_pass(encoder, false, store_depth, None)
    }

    /// [`Self::begin_load_with_depth_store`] writing `timestamps` (GPU timings).
    pub(crate) fn begin_load_pass<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
        store_color: bool,
        store_depth: bool,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) -> wgpu::RenderPass<'e> {
        let (view, resolve_target) = match &self.msaa_view {
            Some(msaa) => (msaa, Some(&self.resolve_view)),
            None => (&self.resolve_view, None),
        };
        let color_store = if self.msaa_view.is_some() && !store_color {
            wgpu::StoreOp::Discard
        } else {
            wgpu::StoreOp::Store
        };
        let depth_store = if store_depth {
            wgpu::StoreOp::Store
        } else {
            wgpu::StoreOp::Discard
        };
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-offscreen-load-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: color_store,
                },
            })],
            depth_stencil_attachment: self.depth.as_ref().map(|(_, view)| {
                wgpu::RenderPassDepthStencilAttachment {
                    view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: depth_store,
                    }),
                    stencil_ops: None,
                }
            }),
            timestamp_writes: timestamps,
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
            #[expect(
                clippy::let_underscore_must_use,
                reason = "receiver outlives poll; send error cannot be acted on inside callback"
            )]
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
