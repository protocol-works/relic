//! Scene texture upload cache ([`TextureCache`]) keyed by [`Texture2D::content_id`], plus
//! opt-in upload resolution capping ([`TextureBudget`]).
//!
//! [`Texture2D::content_id`]: relic_core::Texture2D::content_id

use std::sync::OnceLock;

use glam::Vec3;
use relic_core::{
    Scene, Texture2D, TextureFilter, TextureId, TextureStreamingConfig, TextureStreamingStats,
    full_mip_level_count, mip_extent,
};

use super::{Cached, FastHashMap, Renderer};
use crate::texture::{GpuTexture2D, GpuTextureDesc, MipGenerator};

mod kept;
mod streaming;

pub use kept::KeptTextures;
pub(super) use kept::STAND_IN;

/// Residency budget capping the maximum uploaded dimension of 2D scene textures.
///
/// Defaults to [`Self::unlimited`] (`max_texture_dim: None`), uploading textures at full
/// resolution. Setting [`Self::with_max_texture_dim`] deterministically downsamples oversized 2D
/// textures on the GPU (averaging sRGB textures in linear light and re-normalizing tangent-space
/// normal maps, with CPU fallback when source dimensions exceed device limits or carry compressed
/// blocks) to reduce VRAM and upload bandwidth on constrained devices or browsers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TextureBudget {
    /// Maximum width or height (in texels) of uploaded 2D scene textures (`None` = full
    /// resolution).
    pub max_texture_dim: Option<u32>,
}

impl TextureBudget {
    /// Creates an unbounded texture budget (`max_texture_dim: None`).
    #[inline]
    pub const fn new() -> Self {
        Self {
            max_texture_dim: None,
        }
    }

    /// Creates an unbounded texture budget (`max_texture_dim: None`).
    #[inline]
    pub const fn unlimited() -> Self {
        Self::new()
    }

    /// Caps the maximum width or height of uploaded 2D textures to `max_dim` (clamped to `>= 1`).
    #[inline]
    #[must_use]
    pub const fn with_max_texture_dim(mut self, max_dim: u32) -> Self {
        let clamped = if max_dim == 0 { 1 } else { max_dim };
        self.max_texture_dim = Some(clamped);
        self
    }

    /// Normalized budget with any `Some(0)` clamped to `Some(1)`.
    #[inline]
    pub(crate) const fn normalized(self) -> Self {
        match self.max_texture_dim {
            Some(0) => Self {
                max_texture_dim: Some(1),
            },
            _ => self,
        }
    }
}

/// What is left to do for an upload once its first texels are on their way.
#[derive(Debug)]
enum PendingUpload {
    /// Base level `0` is already uploaded; generate mip levels `1..`.
    MipsOnly,
    /// Base level `0` of a tangent-space normal map is uploaded; generate re-normalized mip levels
    /// `1..`.
    NormalMips,
    /// Full-resolution level `0` was uploaded to `staging`; downsample `skip_levels` halvings into
    /// the capped persistent texture's level `0`, then generate its remaining mips.
    Downsample {
        staging: wgpu::Texture,
        skip_levels: u32,
        normal_map: bool,
    },
    /// Copy `level_count` mip levels from `source` (`src_base_level..`) into the destination
    /// texture (`dst_base_level..`) on the GPU.
    CopyMipRange {
        source: wgpu::Texture,
        src_base_level: u32,
        dst_base_level: u32,
        level_count: u32,
    },
    /// Copy the first `levels` levels from `source`, which holds the same texels with the other
    /// sRGB flag, then generate the rest.
    Reread { source: wgpu::Texture, levels: u32 },
}

impl PendingUpload {
    /// Encodes the work that is left on `gpu`.
    fn encode(
        self,
        mips: &MipGenerator,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        gpu: &GpuTexture2D,
    ) {
        let (levels, srgb) = (gpu.mip_level_count(), gpu.format().is_srgb());
        match self {
            Self::MipsOnly => mips.encode_mips(device, encoder, gpu.texture(), levels, srgb),
            Self::NormalMips => mips.encode_normal_mips(device, encoder, gpu.texture(), levels),
            Self::Downsample {
                staging,
                skip_levels,
                normal_map,
            } => {
                mips.encode_downsample_into(
                    device,
                    encoder,
                    &staging,
                    skip_levels,
                    gpu,
                    normal_map,
                );
            }
            Self::CopyMipRange {
                source,
                src_base_level,
                dst_base_level,
                level_count,
            } => {
                gpu.encode_copy_mip_range(
                    encoder,
                    &source,
                    src_base_level,
                    dst_base_level,
                    level_count,
                );
            }
            Self::Reread {
                source,
                levels: copied,
            } => {
                gpu.encode_reread(encoder, &source, copied);
                if copied < levels {
                    mips.encode_mips(device, encoder, gpu.texture(), levels, srgb);
                }
            }
        }
    }
}

#[derive(Debug)]
struct PendingMipWork {
    key: u64,
    work: PendingUpload,
}

/// GPU texture cache keyed by [`relic_core::Texture2D::content_id`].
///
/// Each texture is uploaded once, on first use, together with its mip chain: stored levels are
/// copied as-is and missing ones are rendered by the shared [`MipGenerator`], whose pipelines are
/// compiled the first time a mipmapped texture is uploaded. Like the renderer's other lazily
/// created passes, the generator belongs to one renderer, so each viewport of a pool compiles its
/// own on first use.
///
/// Offscreen render targets live beside the uploads under keys of their own: a [`TextureId`]
/// bound with [`Self::bind_target`] resolves to its target instead of the scene texture.
///
/// A texture that holds data rather than colour can be read through [`Self::resolve_linear`],
/// which uploads an sRGB-flagged one a second time as linear and remembers that copy in
/// `linear_copies`.
///
/// An upload that is the only copy of its texture ([`Renderer::keep_textures`]) stays as long as
/// the texture does. If a texture without pixels is read the other way, as data instead of colour
/// or the reverse, that copy is made from the upload there is; if there is none, the texture
/// resolves to a stand-in.
#[derive(Debug, Default)]
pub(super) struct TextureCache {
    pub(super) map: FastHashMap<u64, Cached<GpuTexture2D>>,
    /// `content_id` of an sRGB-flagged texture → key of its linear copy in `map`.
    linear_copies: FastHashMap<u64, u64>,
    mips: MipGenerator,
    /// Keys in `map` that still need GPU downsampling and/or mip-chain generation encoded.
    pending_mips: Vec<PendingMipWork>,
    budget: TextureBudget,
    streaming: TextureStreamingConfig,
    stream_entries: FastHashMap<u64, streaming::StreamEntry>,
    streaming_stats: TextureStreamingStats,
    streaming_changed_this_frame: bool,
    targets: FastHashMap<u64, GpuTexture2D>,
    bound_targets: FastHashMap<TextureId, u64>,
    hidden_target: Option<u64>,
    kept: kept::Kept,
}

impl TextureCache {
    /// Active upload residency budget.
    #[inline]
    pub(super) fn budget(&self) -> TextureBudget {
        self.budget
    }

    /// Updates the upload residency budget. Returns `true` if the budget changed and cached
    /// uploads were cleared for re-upload at the new cap (all but the kept ones, which nothing can
    /// upload again), or `false` if unchanged.
    pub(super) fn set_budget(&mut self, budget: TextureBudget) -> bool {
        let normalized = budget.normalized();
        if self.budget == normalized {
            return false;
        }
        self.budget = normalized;
        let kept = &self.kept;
        self.map.retain(|key, _| kept.holds(*key));
        self.linear_copies.retain(|_, copy| kept.holds(*copy));
        self.stream_entries.retain(|key, _| kept.holds(*key));
        self.pending_mips.clear();
        self.refresh_live_streaming_counts();
        true
    }

    /// Returns `true` if the texture with `content_id` is already resident on the GPU.
    #[cfg(test)]
    #[inline]
    pub(super) fn is_resident(&self, content_id: u64) -> bool {
        self.map.contains_key(&content_id)
    }

    /// Stamps `last_used = frame` on a resident texture. Returns `true` if [`Self::resolve`] has
    /// nothing to upload for `tex`: it is resident, or known to be missing.
    pub(super) fn touch(&mut self, tex: &Texture2D, frame: u64) -> bool {
        self.stamp(tex.content_id(), frame) || self.is_known_missing(tex, frame)
    }

    /// Stamps `last_used = frame` on the upload under `key`, if there is one. The stand-in for a
    /// missing texture is none: such a texture is resolved each frame, which counts it, and finds
    /// it once it is back.
    pub(super) fn stamp(&mut self, key: u64, frame: u64) -> bool {
        let entry = self.map.get_mut(&key);
        entry.map(|entry| entry.last_used = frame).is_some()
    }

    /// [`Self::touch`] for [`Self::resolve_linear`], which may read a linear copy of `tex`.
    pub(super) fn touch_linear(&mut self, tex: &Texture2D, frame: u64) -> bool {
        if !tex.srgb() {
            return self.touch(tex, frame);
        }
        let copy = self.linear_copies.get(&tex.content_id()).copied();
        copy.is_some_and(|copy| self.stamp(copy, frame)) || self.is_known_missing(tex, frame)
    }

    /// Uploads (on first use) and returns the `content_id` of the texture registered at `id`.
    pub(super) fn resolve(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        id: Option<TextureId>,
        frame: u64,
    ) -> Option<u64> {
        self.resolve_with_kind(device, queue, scene, id, frame, false)
    }

    /// [`Self::resolve`] for a tangent-space normal map: when [`TextureBudget::max_texture_dim`]
    /// downsamples the texture, averaged normal vectors are re-normalized in linear space.
    pub(super) fn resolve_normal(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        id: Option<TextureId>,
        frame: u64,
    ) -> Option<u64> {
        self.resolve_with_kind(device, queue, scene, id, frame, true)
    }

    fn resolve_with_kind(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        id: Option<TextureId>,
        frame: u64,
        normal_map: bool,
    ) -> Option<u64> {
        let id = id?;
        // A target is never sampled by the view being rendered into it; that view, like one
        // drawn before the target exists, reads the scene's placeholder texel instead.
        if !self.bound_targets.is_empty()
            && let Some(&key) = self.bound_targets.get(&id)
            && self.hidden_target != Some(key)
            && self.targets.contains_key(&key)
        {
            return Some(key);
        }
        let tex = scene.texture(id)?;
        let key = tex.content_id();
        if self.stamp(key, frame) {
            return Some(key);
        }
        if !tex.has_pixels() {
            return Some(self.resolve_released(device, queue, tex, false, frame));
        }
        if self.streaming.enabled {
            let kind = if normal_map {
                streaming::StreamTexKind::Normal
            } else {
                streaming::StreamTexKind::Standard
            };
            self.upload_initial_stream_entry(
                device,
                queue,
                id,
                tex,
                key,
                kind,
                "relic-scene-texture",
                frame,
            );
            self.kept.found(key);
            return Some(key);
        }
        let (gpu, pending) = upload_with_budget_deferred(
            &self.mips,
            device,
            queue,
            "relic-scene-texture",
            tex,
            self.budget.max_texture_dim,
            normal_map,
        );
        self.insert(key, gpu, pending, frame);
        self.kept.found(key);
        Some(key)
    }

    /// Takes a new upload in, with the work it still needs.
    fn insert(&mut self, key: u64, gpu: GpuTexture2D, pending: Option<PendingUpload>, frame: u64) {
        self.pending_mips.retain(|item| item.key != key);
        self.map.insert(key, Cached::new(gpu, frame));
        if let Some(work) = pending {
            self.pending_mips.push(PendingMipWork { key, work });
        }
    }

    /// [`Self::resolve`] for a texture whose bytes are data, not colour: an sRGB-flagged texture
    /// is uploaded once more as linear (with its mip chain rebuilt for that flag) and that copy
    /// is returned, so the shader reads the stored bytes whatever the flag says.
    pub(super) fn resolve_linear(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        id: Option<TextureId>,
        frame: u64,
    ) -> Option<u64> {
        let id = id?;
        let tex = scene.texture(id)?;
        if !tex.srgb() || (!self.bound_targets.is_empty() && self.bound_targets.contains_key(&id)) {
            return self.resolve(device, queue, scene, Some(id), frame);
        }
        let key = tex.content_id();
        if let Some(&copy) = self.linear_copies.get(&key)
            && self.stamp(copy, frame)
        {
            return Some(copy);
        }
        if !tex.has_pixels() {
            return Some(self.resolve_released(device, queue, tex, true, frame));
        }
        if self.streaming.enabled {
            let copy = if tex.has_cpu_mipmaps() {
                tex.clone()
                    .with_mip_levels(std::iter::empty::<Vec<u8>>())
                    .with_srgb(false)
                    .content_id()
            } else {
                tex.clone().with_srgb(false).content_id()
            };
            self.upload_initial_stream_entry(
                device,
                queue,
                id,
                tex,
                copy,
                streaming::StreamTexKind::LinearOverride,
                "relic-scene-texture-linear",
                frame,
            );
            self.kept.found(key);
            self.linear_copies.insert(key, copy);
            return Some(copy);
        }
        let linear = tex.clone().with_srgb(false);
        let copy = linear.content_id();
        let (gpu, pending) = upload_with_budget_deferred(
            &self.mips,
            device,
            queue,
            "relic-scene-texture-linear",
            &linear,
            self.budget.max_texture_dim,
            false,
        );
        self.insert(copy, gpu, pending, frame);
        self.kept.found(key);
        self.linear_copies.insert(key, copy);
        Some(copy)
    }

    /// Encodes GPU downsampling and mip-chain generation for every newly uploaded texture into
    /// `encoder`, sharing the caller's command buffer instead of submitting one command buffer per
    /// texture. Transient downsample staging textures are dropped immediately after encoding.
    pub(super) fn flush_pending_mips(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        if self.pending_mips.is_empty() {
            return;
        }
        for item in self.pending_mips.drain(..) {
            if let Some(cached) = self.map.get(&item.key) {
                item.work.encode(&self.mips, device, encoder, &cached.value);
            }
        }
    }

    /// Encodes GPU mip-chain generation for every newly uploaded texture into one shared
    /// [`wgpu::CommandEncoder`] and submits it once (no-op if no textures need mip generation).
    pub(super) fn submit_pending_mips(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.pending_mips.is_empty() {
            return;
        }
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-mipgen-batch-encoder"),
        });
        self.flush_pending_mips(device, &mut encoder);
        queue.submit([encoder.finish()]);
    }

    /// Drops uploads whose `last_used` frame is not `fresh`, except the only copies of textures
    /// still in use, and forgets linear copies so dropped.
    pub(super) fn evict(&mut self, fresh: impl Fn(u64) -> bool) {
        self.kept.evict(&fresh);
        let kept = &self.kept;
        self.map
            .retain(|key, t| fresh(t.last_used) || kept.holds(*key));
        let map = &self.map;
        self.linear_copies.retain(|_, copy| map.contains_key(copy));
        self.stream_entries.retain(|key, _| map.contains_key(key));
        self.pending_mips.retain(|item| map.contains_key(&item.key));
        self.refresh_live_streaming_counts();
    }

    /// Uploads `texture` as a GPU texture the caller keeps, with its mip chain.
    #[cfg(feature = "water")]
    pub(super) fn upload(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        texture: &relic_core::Texture2D,
    ) -> GpuTexture2D {
        upload_with_budget(
            &self.mips,
            device,
            queue,
            label,
            texture,
            self.budget.max_texture_dim,
            false,
        )
    }

    pub(super) fn get(&self, key: Option<u64>) -> Option<&GpuTexture2D> {
        let key = key?;
        match self.map.get(&key) {
            Some(cached) => Some(&cached.value),
            None => self.targets.get(&key).or_else(|| self.kept.stand_in(key)),
        }
    }

    /// Registers the color texture of an offscreen render target under `key`.
    pub(super) fn insert_target(&mut self, key: u64, texture: GpuTexture2D) {
        self.targets.insert(key, texture);
    }

    /// Forgets the render target registered under `key`.
    pub(super) fn remove_target(&mut self, key: u64) {
        self.targets.remove(&key);
    }

    /// Forgets which scene textures stand for render targets (the bindings of the last frame).
    pub(super) fn unbind_targets(&mut self) {
        self.bound_targets.clear();
    }

    /// Makes scene texture `id` resolve to the render target registered under `key`.
    pub(super) fn bind_target(&mut self, id: TextureId, key: u64) {
        self.bound_targets.insert(id, key);
    }

    /// Hides the target under `key` from [`Self::resolve`] while a view is rendered into it
    /// (`None` shows every target again).
    pub(super) fn hide_target(&mut self, key: Option<u64>) {
        self.hidden_target = key;
    }

    /// Whether `id` currently resolves to an offscreen [`relic_core::RenderTarget`].
    pub(super) fn is_bound_target(&self, id: TextureId) -> bool {
        self.bound_targets.contains_key(&id)
    }
}

#[cfg(feature = "water")]
fn upload_with_budget(
    mips: &MipGenerator,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    texture: &Texture2D,
    max_dim: Option<u32>,
    normal_map: bool,
) -> GpuTexture2D {
    let (gpu, pending) =
        upload_with_budget_deferred(mips, device, queue, label, texture, max_dim, normal_map);
    if let Some(work) = pending {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-texture-upload-encoder"),
        });
        work.encode(mips, device, &mut encoder, &gpu);
        queue.submit([encoder.finish()]);
    }
    gpu
}

fn compute_cap_skip(w: u32, h: u32, max_dim: u32) -> Option<(u32, u32, u32)> {
    let cap = max_dim.max(1);
    if w <= cap && h <= cap {
        return None;
    }
    let mut skip_levels = 0_u32;
    let (mut cw, mut ch) = (w, h);
    while cw > cap || ch > cap {
        skip_levels += 1;
        (cw, ch) = mip_extent(w, h, skip_levels);
        if cw == 1 && ch == 1 {
            break;
        }
    }
    Some((skip_levels, cw, ch))
}

fn write_staging_level0(
    queue: &wgpu::Queue,
    staging: &wgpu::Texture,
    width: u32,
    height: u32,
    rgba: &[u8],
) {
    let expected = (width as usize) * (height as usize) * 4;
    let padded;
    let bytes = if rgba.len() == expected {
        rgba
    } else {
        padded = {
            let mut buf = vec![255_u8; expected];
            let copy_len = rgba.len().min(expected);
            buf[..copy_len].copy_from_slice(&rgba[..copy_len]);
            buf
        };
        &padded
    };
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: staging,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * width),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
}

fn upload_with_budget_deferred(
    mips: &MipGenerator,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    texture: &Texture2D,
    max_dim: Option<u32>,
    normal_map: bool,
) -> (GpuTexture2D, Option<PendingUpload>) {
    let _trace = crate::perf_trace::scope_bytes(
        crate::perf_trace::TraceCategory::TextureUpload,
        label.to_owned(),
        u64::from(texture.width()) * u64::from(texture.height()) * 4,
    );
    let Some(cap) = max_dim else {
        let (gpu, needs_mips) = mips.upload_deferred(device, queue, label, texture);
        return (gpu, needs_mips.then_some(PendingUpload::MipsOnly));
    };
    let (w, h) = (texture.width(), texture.height());
    let Some((skip_levels, cw, ch)) = compute_cap_skip(w, h, cap) else {
        let (gpu, needs_mips) = mips.upload_deferred(device, queue, label, texture);
        return (gpu, needs_mips.then_some(PendingUpload::MipsOnly));
    };

    // Reuse precomputed CPU mip levels directly when available on non-normal textures.
    let stored = texture.mip_level_count();
    if !normal_map
        && stored > skip_levels
        && let Some(base) = texture.mip_level(skip_levels)
    {
        let remaining = stored - skip_levels;
        let mip_level_count = if texture.filter() != TextureFilter::Linear {
            1
        } else {
            remaining
        };
        let desc = GpuTextureDesc::new(cw, ch, texture.srgb())
            .with_label(label)
            .with_wrap(texture.wrap().into())
            .with_filter(texture.filter().into())
            .with_mip_level_count(mip_level_count)
            .with_anisotropy(texture.anisotropy());
        let gpu = GpuTexture2D::new(device, queue, desc, base)
            .with_supplied_levels(!texture.has_cpu_mipmaps());
        for level in 1..gpu.mip_level_count() {
            if let Some(bytes) = texture.mip_level(skip_levels + level) {
                gpu.write_mip_level(queue, level, bytes);
            }
        }
        return (gpu, None);
    }

    // Fall back to CPU downsampling when the full-resolution source cannot be uploaded to a
    // transient GPU texture (exceeds device texture dimension limit) or carries compressed blocks.
    let max_gpu_dim = device.limits().max_texture_dimension_2d;
    if w > max_gpu_dim || h > max_gpu_dim || texture.compressed().is_some() {
        if let Some(capped) = cap_texture_to_max_dim(texture, cap, normal_map) {
            let (gpu, needs_mips) = mips.upload_deferred(device, queue, label, &capped);
            return (gpu, needs_mips.then_some(PendingUpload::MipsOnly));
        }
        let (gpu, needs_mips) = mips.upload_deferred(device, queue, label, texture);
        return (gpu, needs_mips.then_some(PendingUpload::MipsOnly));
    }

    // GPU-side downsampling: upload full-res level 0 to a transient staging texture with
    // `skip_levels` levels, allocate the capped persistent `GpuTexture2D` at `(cw, ch)`, and
    // record the downsample + mip-chain passes onto the shared frame encoder.
    let srgb = texture.srgb() && !normal_map;
    let format = if srgb {
        wgpu::TextureFormat::Rgba8UnormSrgb
    } else {
        wgpu::TextureFormat::Rgba8Unorm
    };
    let mut staging_usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
    if skip_levels > 1 {
        staging_usage |= wgpu::TextureUsages::RENDER_ATTACHMENT;
        if !srgb && !normal_map && mips.supports_spd(device) {
            staging_usage |= wgpu::TextureUsages::STORAGE_BINDING;
        }
    }
    let staging = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("relic-texture-budget-staging"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: skip_levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: staging_usage,
        view_formats: &[],
    });
    write_staging_level0(queue, &staging, w, h, texture.rgba());

    let dst_mip_level_count =
        if texture.filter() != TextureFilter::Linear || !texture.generate_mipmaps() {
            1
        } else {
            full_mip_level_count(cw, ch)
        };
    let desc = GpuTextureDesc::new(cw, ch, srgb)
        .with_label(label)
        .with_wrap(texture.wrap().into())
        .with_filter(texture.filter().into())
        .with_mip_level_count(dst_mip_level_count)
        .with_anisotropy(texture.anisotropy());
    let gpu = GpuTexture2D::allocate_uninitialized_with_extra_usage(
        device,
        desc,
        wgpu::TextureUsages::RENDER_ATTACHMENT,
    );
    (
        gpu,
        Some(PendingUpload::Downsample {
            staging,
            skip_levels,
            normal_map,
        }),
    )
}

/// Deterministically downsamples `texture` by mip halvings until `max(width, height) <= max_dim`.
/// Returns `None` when the texture already fits within `max_dim`.
pub(super) fn cap_texture_to_max_dim(
    texture: &Texture2D,
    max_dim: u32,
    normal_map: bool,
) -> Option<Texture2D> {
    let cap = max_dim.max(1);
    let (w, h) = (texture.width(), texture.height());
    if w <= cap && h <= cap {
        return None;
    }

    let mut skip_levels = 0_u32;
    let (mut cw, mut ch) = (w, h);
    while cw > cap || ch > cap {
        skip_levels += 1;
        (cw, ch) = mip_extent(w, h, skip_levels);
        if cw == 1 && ch == 1 {
            break;
        }
    }

    // Reuse precomputed mip levels when present on non-normal textures.
    let stored = texture.mip_level_count();
    let (base_rgba, extra_mips) = if !normal_map
        && stored > skip_levels
        && let Some(base) = texture.mip_level(skip_levels)
    {
        let tail: Vec<Vec<u8>> = (skip_levels + 1..stored)
            .filter_map(|lvl| texture.mip_level(lvl).map(<[u8]>::to_vec))
            .collect();
        (base.to_vec(), tail)
    } else {
        let mut rgba = texture.rgba().to_vec();
        let mut sw = w;
        let mut sh = h;
        let srgb = texture.srgb() && !normal_map;
        for _ in 0..skip_levels {
            let dw = (sw / 2).max(1);
            let dh = (sh / 2).max(1);
            rgba = if normal_map {
                downsample_normal_rgba8(&rgba, (sw, sh), (dw, dh))
            } else {
                downsample_rgba8(&rgba, (sw, sh), (dw, dh), srgb)
            };
            sw = dw;
            sh = dh;
        }
        (rgba, Vec::new())
    };

    let mut out = if texture.srgb() && !normal_map {
        Texture2D::from_rgba8(cw, ch, base_rgba)
    } else {
        Texture2D::from_linear_rgba8(cw, ch, base_rgba)
    };
    out = out
        .with_wrap(texture.wrap())
        .with_filter(texture.filter())
        .with_generate_mipmaps(texture.generate_mipmaps())
        .with_anisotropy(texture.anisotropy());
    if !extra_mips.is_empty() {
        out = out.with_mip_levels(extra_mips);
    }
    Some(out)
}

fn srgb_decode_table() -> &'static [f32; 256] {
    static TABLE: OnceLock<[f32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        std::array::from_fn(|i| relic_core::color::srgb_to_linear([i as f32 / 255.0, 0.0, 0.0])[0])
    })
}

/// First source texel and area weights for destination index `i` reducing `s` -> `d` (matching
/// `relic_core::Texture2D::with_cpu_mipmaps`).
#[inline]
fn axis_footprint(i: usize, s: usize, d: usize) -> (usize, [f32; 3]) {
    let first = i * s / d;
    let inv_s = 1.0 / s as f32;
    let weights = std::array::from_fn(|k| {
        let t = first + k;
        let lo = (i * s).max(t * d);
        let hi = ((i + 1) * s).min((t + 1) * d);
        if hi <= lo {
            0.0
        } else {
            (hi - lo) as f32 * inv_s
        }
    });
    (first, weights)
}

fn downsample_rgba8(src: &[u8], (sw, sh): (u32, u32), (dw, dh): (u32, u32), srgb: bool) -> Vec<u8> {
    let table = srgb_decode_table();
    let (sw, sh, dw, dh) = (sw as usize, sh as usize, dw as usize, dh as usize);
    let columns: Vec<_> = (0..dw).map(|x| axis_footprint(x, sw, dw)).collect();
    let mut out = Vec::with_capacity(dw * dh * 4);
    for y in 0..dh {
        let (first_row, row_weights) = axis_footprint(y, sh, dh);
        for &(first_col, col_weights) in &columns {
            let mut sum = [0.0_f32; 4];
            for (sy, wy) in (first_row..).zip(row_weights) {
                if wy <= 0.0 || sy >= sh {
                    continue;
                }
                for (sx, wx) in (first_col..).zip(col_weights) {
                    let weight = wx * wy;
                    if weight <= 0.0 || sx >= sw {
                        continue;
                    }
                    let px = &src[(sy * sw + sx) * 4..][..4];
                    for c in 0..3 {
                        sum[c] += weight
                            * if srgb {
                                table[px[c] as usize]
                            } else {
                                f32::from(px[c]) / 255.0
                            };
                    }
                    sum[3] += weight * f32::from(px[3]) / 255.0;
                }
            }
            for (c, mean) in sum.into_iter().enumerate() {
                let encoded = if srgb && c < 3 {
                    relic_core::color::linear_to_srgb([mean, 0.0, 0.0])[0]
                } else {
                    mean
                };
                out.push((encoded.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
        }
    }
    out
}

/// Area-weighted linear downsample for tangent-space normal maps that averages unpacked normal
/// vectors and re-normalizes each output texel (preserving alpha linearly, e.g. parallax height).
fn downsample_normal_rgba8(src: &[u8], (sw, sh): (u32, u32), (dw, dh): (u32, u32)) -> Vec<u8> {
    let (sw, sh, dw, dh) = (sw as usize, sh as usize, dw as usize, dh as usize);
    let columns: Vec<_> = (0..dw).map(|x| axis_footprint(x, sw, dw)).collect();
    let mut out = Vec::with_capacity(dw * dh * 4);
    for y in 0..dh {
        let (first_row, row_weights) = axis_footprint(y, sh, dh);
        for &(first_col, col_weights) in &columns {
            let mut sum_n = Vec3::ZERO;
            let mut sum_a = 0.0_f32;
            for (sy, wy) in (first_row..).zip(row_weights) {
                if wy <= 0.0 || sy >= sh {
                    continue;
                }
                for (sx, wx) in (first_col..).zip(col_weights) {
                    let weight = wx * wy;
                    if weight <= 0.0 || sx >= sw {
                        continue;
                    }
                    let px = &src[(sy * sw + sx) * 4..][..4];
                    let n = Vec3::new(
                        f32::from(px[0]) * (2.0 / 255.0) - 1.0,
                        f32::from(px[1]) * (2.0 / 255.0) - 1.0,
                        f32::from(px[2]) * (2.0 / 255.0) - 1.0,
                    );
                    sum_n += n * weight;
                    sum_a += (f32::from(px[3]) / 255.0) * weight;
                }
            }
            let len_sq = sum_n.length_squared();
            let unit = if len_sq > 1e-12 {
                sum_n / len_sq.sqrt()
            } else {
                Vec3::Z
            };
            out.push(((unit.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push(((unit.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push(((unit.z * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push((sum_a.clamp(0.0, 1.0) * 255.0).round() as u8);
        }
    }
    out
}

impl Renderer {
    /// Active 2D texture residency budget (default: [`TextureBudget::unlimited`]).
    #[inline]
    pub fn texture_budget(&self) -> TextureBudget {
        self.textures.budget()
    }

    /// Sets the 2D texture residency budget for scene texture uploads.
    ///
    /// When `budget` differs from [`Self::texture_budget`], previously uploaded scene textures and
    /// material bind groups are invalidated so subsequent frames or [`Self::warm_scene`] calls
    /// upload them at the new cap. Calling this with the current budget is a no-op and avoids
    /// re-uploads.
    pub fn set_texture_budget(&mut self, budget: TextureBudget) {
        if self.textures.set_budget(budget) {
            self.forget_texture_bindings();
        }
    }

    /// Drops every bind group made from the cached textures, after some of them were replaced.
    pub(super) fn forget_texture_bindings(&mut self) {
        self.material_bgs.clear();
        self.material_bg_generation = self.material_bg_generation.wrapping_add(1);
        self.lightmaps.evict(&self.material_bgs);
        self.surface_details.evict(&self.material_bgs);
        self.sprite_bgs.clear();
        self.points_bgs.clear();
    }

    /// Active maximum uploaded 2D texture dimension (`None` = full resolution).
    #[inline]
    pub fn max_texture_dim(&self) -> Option<u32> {
        self.textures.budget().max_texture_dim
    }

    /// Convenience setter for [`TextureBudget::max_texture_dim`].
    ///
    /// Passing `None` restores full-resolution uploads; passing `Some(max_dim)` caps uploaded 2D
    /// textures to at most `max_dim.max(1)` texels per side. Unchanged values do not trigger
    /// re-uploads.
    pub fn set_max_texture_dim(&mut self, max_texture_dim: Option<u32>) {
        self.set_texture_budget(TextureBudget { max_texture_dim });
    }
}

#[cfg(test)]
mod tests {
    use relic_core::{BoxGeometry, Mesh, StandardMaterial};

    use super::*;
    use crate::{GpuContext, TargetFormats, WarmBudget};

    #[test]
    fn cap_texture_preserves_small_textures_and_averages_srgb_in_linear_light() {
        let small = Texture2D::checkerboard(32, 4, 0xffffff, 0x000000);
        assert!(cap_texture_to_max_dim(&small, 64, false).is_none());
        assert!(cap_texture_to_max_dim(&small, 32, false).is_none());

        // 64x32 capped to 16 -> 16x8 (2 halvings, aspect preserved).
        let rect = Texture2D::from_rgba8(64, 32, vec![120_u8; 64 * 32 * 4]);
        let capped = cap_texture_to_max_dim(&rect, 16, false).expect("rect should downsample");
        assert_eq!((capped.width(), capped.height()), (16, 8));

        // 16x16 black-and-white sRGB checker with 16 cells (1px checks) averages to linear 0.5
        // (~188 in sRGB), not naive byte 128.
        let checker = Texture2D::checkerboard(16, 16, 0xffffff, 0x000000);
        let down = cap_texture_to_max_dim(&checker, 8, false).expect("checker should downsample");
        assert_eq!((down.width(), down.height()), (8, 8));
        assert!(
            down.rgba()[0].abs_diff(188) <= 3,
            "expected linear-light sRGB average ~188, got {}",
            down.rgba()[0]
        );
    }

    #[test]
    fn cap_texture_renormalizes_normal_maps_in_linear_space() {
        // 4x4 tangent-space normal map with alternating (+0.6, 0, +0.8) and (-0.6, 0, +0.8).
        // Naive byte average would give (0, 0, 0.8) (len 0.8); linear re-normalization gives (0, 0, 1).
        let pos_x = [
            ((0.6_f32 * 0.5 + 0.5) * 255.0).round() as u8,
            128_u8,
            ((0.8_f32 * 0.5 + 0.5) * 255.0).round() as u8,
            200_u8,
        ];
        let neg_x = [
            ((-0.6_f32 * 0.5 + 0.5) * 255.0).round() as u8,
            128_u8,
            ((0.8_f32 * 0.5 + 0.5) * 255.0).round() as u8,
            200_u8,
        ];
        let mut pixels = Vec::with_capacity(4 * 4 * 4);
        for y in 0..4 {
            for x in 0..4 {
                pixels.extend_from_slice(if (x + y) % 2 == 0 { &pos_x } else { &neg_x });
            }
        }
        let normal = Texture2D::from_linear_rgba8(4, 4, pixels);
        let capped = cap_texture_to_max_dim(&normal, 2, true).expect("normal should downsample");
        assert_eq!((capped.width(), capped.height()), (2, 2));
        assert!(!capped.srgb());
        for px in capped.rgba().as_chunks::<4>().0 {
            assert!(
                px[0].abs_diff(128) <= 1,
                "nx should be ~0 (128), got {:?}",
                px
            );
            assert!(
                px[1].abs_diff(128) <= 1,
                "ny should be ~0 (128), got {:?}",
                px
            );
            assert!(
                px[2].abs_diff(255) <= 1,
                "nz should be re-normalized to +1 (255), got {:?}",
                px
            );
            assert_eq!(px[3], 200, "alpha (height) should average linearly");
        }
    }

    #[test]
    fn renderer_texture_budget_caps_gpu_uploads_and_avoids_reupload_when_unchanged() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let mut scene = Scene::new();
        let albedo_tex = Texture2D::checkerboard(64, 8, 0xffffff, 0x222222);
        let albedo_cid = albedo_tex.content_id();
        let normal_tex = Texture2D::normal_wave(64, 4.0, 0.7);
        let normal_cid = normal_tex.content_id();
        let albedo_id = scene.add_texture(albedo_tex);
        let normal_id = scene.add_texture(normal_tex);
        scene.add_mesh(Mesh::new(
            BoxGeometry::cube(1.0),
            StandardMaterial::default()
                .with_albedo_map(albedo_id)
                .with_normal_map(normal_id),
        ));

        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        assert_eq!(renderer.max_texture_dim(), None);

        renderer.set_max_texture_dim(Some(16));
        assert_eq!(renderer.max_texture_dim(), Some(16));
        let progress =
            renderer.warm_scene(&gpu.device, &gpu.queue, &scene, WarmBudget::unlimited());
        assert!(progress.complete);
        assert_eq!(progress.uploaded_textures, 2);

        let gpu_albedo = renderer
            .textures
            .get(Some(albedo_cid))
            .expect("albedo resident");
        assert_eq!((gpu_albedo.width(), gpu_albedo.height()), (16, 16));
        let gpu_normal = renderer
            .textures
            .get(Some(normal_cid))
            .expect("normal resident");
        assert_eq!((gpu_normal.width(), gpu_normal.height()), (16, 16));

        // Setting the same budget again must not invalidate cached uploads.
        renderer.set_max_texture_dim(Some(16));
        assert!(renderer.textures.is_resident(albedo_cid));
        assert!(renderer.textures.is_resident(normal_cid));
        let noop = renderer.warm_scene(&gpu.device, &gpu.queue, &scene, WarmBudget::unlimited());
        assert_eq!(noop.uploaded_textures, 0);
        assert!(noop.complete);

        // Lifting the cap invalidates and uploads full 64x64 resolution.
        renderer.set_max_texture_dim(None);
        assert!(!renderer.textures.is_resident(albedo_cid));
        let full = renderer.warm_scene(&gpu.device, &gpu.queue, &scene, WarmBudget::unlimited());
        assert_eq!(full.uploaded_textures, 2);
        let gpu_albedo_full = renderer
            .textures
            .get(Some(albedo_cid))
            .expect("albedo full");
        assert_eq!(
            (gpu_albedo_full.width(), gpu_albedo_full.height()),
            (64, 64)
        );
    }

    fn read_mip0_rgba(gpu: &GpuContext, texture: &GpuTexture2D) -> Vec<u8> {
        use crate::context::color_target;
        use crate::{OffscreenTarget, TargetFormats};

        const COPY_WGSL: &str = r#"
@group(0) @binding(0) var src: texture_2d<f32>;
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
}
@fragment
fn fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(src, vec2<u32>(position.xy), 0);
}
"#;
        let device = &gpu.device;
        let (w, h) = (texture.width(), texture.height());
        let formats = TargetFormats {
            color: texture.format(),
            samples: 1,
            ..TargetFormats::default()
        };
        let target = OffscreenTarget::new(device, w, h, formats);
        let view = texture.texture().create_view(&wgpu::TextureViewDescriptor {
            base_mip_level: 0,
            mip_level_count: Some(1),
            ..Default::default()
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("texcache-test-copy"),
            source: wgpu::ShaderSource::Wgsl(COPY_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[crate::texture::sampled_texture_entry(0)],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("texcache-test-copy"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &color_target(formats.color, None),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            }],
        });
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("texcache-test-readback"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target.resolve_view(),
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
        }
        gpu.queue.submit([enc.finish()]);
        target.read_rgba(device, &gpu.queue).expect("readback")
    }

    #[test]
    fn gpu_texture_budget_downsample_matches_linear_srgb_and_normal_renormalization() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let mut scene = Scene::new();

        // 16x16 sRGB 1px black/white checker -> capped to 8x8 -> linear 0.5 (~188 sRGB).
        let checker = Texture2D::checkerboard(16, 16, 0xffffff, 0x000000);
        let checker_id = scene.add_texture(checker);

        // 16x16 alternating (+0.6, 0, +0.8) / (-0.6, 0, +0.8) normal map with alpha=200,
        // capped to 4x4 (skip_levels = 2, testing multi-step staging + dst downsample).
        let pos_x = [
            ((0.6_f32 * 0.5 + 0.5) * 255.0).round() as u8,
            128_u8,
            ((0.8_f32 * 0.5 + 0.5) * 255.0).round() as u8,
            200_u8,
        ];
        let neg_x = [
            ((-0.6_f32 * 0.5 + 0.5) * 255.0).round() as u8,
            128_u8,
            ((0.8_f32 * 0.5 + 0.5) * 255.0).round() as u8,
            200_u8,
        ];
        let mut normal_pixels = Vec::with_capacity(16 * 16 * 4);
        for y in 0..16 {
            for x in 0..16 {
                normal_pixels.extend_from_slice(if (x + y) % 2 == 0 { &pos_x } else { &neg_x });
            }
        }
        let normal = Texture2D::from_linear_rgba8(16, 16, normal_pixels);
        let normal_id = scene.add_texture(normal);

        // Nearest-filtered 1-mip texture (verifies RENDER_ATTACHMENT works even with mip_count=1).
        let nearest = Texture2D::from_linear_rgba8(16, 8, [80_u8, 120, 160, 255].repeat(16 * 8))
            .with_filter(TextureFilter::Nearest);
        let nearest_id = scene.add_texture(nearest);

        let mut cache = TextureCache::default();
        cache.set_budget(TextureBudget::new().with_max_texture_dim(8));
        let checker_key = cache
            .resolve(&gpu.device, &gpu.queue, &scene, Some(checker_id), 1)
            .expect("checker resolved");
        let nearest_key = cache
            .resolve(&gpu.device, &gpu.queue, &scene, Some(nearest_id), 1)
            .expect("nearest resolved");

        // Flush checker + nearest on one shared encoder.
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("texcache-gpu-downsample-test-1"),
            });
        cache.flush_pending_mips(&gpu.device, &mut enc);
        gpu.queue.submit([enc.finish()]);

        let checker_gpu = cache.get(Some(checker_key)).expect("checker gpu");
        assert_eq!((checker_gpu.width(), checker_gpu.height()), (8, 8));
        let checker_px = read_mip0_rgba(&gpu, checker_gpu);
        for px in checker_px.as_chunks::<4>().0 {
            assert!(
                px[0].abs_diff(188) <= 3,
                "GPU sRGB downsample should average in linear light (~188), got {px:?}"
            );
        }

        let nearest_gpu = cache.get(Some(nearest_key)).expect("nearest gpu");
        assert_eq!((nearest_gpu.width(), nearest_gpu.height()), (8, 4));
        assert_eq!(nearest_gpu.mip_level_count(), 1);
        let nearest_px = read_mip0_rgba(&gpu, nearest_gpu);
        assert!(nearest_px[0].abs_diff(80) <= 1);
        assert!(nearest_px[1].abs_diff(120) <= 1);
        assert!(nearest_px[2].abs_diff(160) <= 1);

        // Now test 2-step GPU normal-map re-normalization (16x16 -> 4x4).
        cache.set_budget(TextureBudget::new().with_max_texture_dim(4));
        let normal_key = cache
            .resolve_normal(&gpu.device, &gpu.queue, &scene, Some(normal_id), 2)
            .expect("normal resolved");
        let mut enc2 = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("texcache-gpu-downsample-test-2"),
            });
        cache.flush_pending_mips(&gpu.device, &mut enc2);
        gpu.queue.submit([enc2.finish()]);

        let normal_gpu = cache.get(Some(normal_key)).expect("normal gpu");
        assert_eq!((normal_gpu.width(), normal_gpu.height()), (4, 4));
        assert!(!normal_gpu.format().is_srgb());
        let normal_px = read_mip0_rgba(&gpu, normal_gpu);
        for px in normal_px.as_chunks::<4>().0 {
            assert!(
                px[0].abs_diff(128) <= 2,
                "nx should be ~0 (128), got {px:?}"
            );
            assert!(
                px[1].abs_diff(128) <= 2,
                "ny should be ~0 (128), got {px:?}"
            );
            assert!(
                px[2].abs_diff(255) <= 2,
                "nz should be re-normalized to +1 (255), got {px:?}"
            );
            assert!(
                px[3].abs_diff(200) <= 2,
                "alpha should average linearly (~200), got {px:?}"
            );
        }
    }
}
