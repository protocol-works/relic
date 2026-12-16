//! Scene texture upload cache ([`TextureCache`]) keyed by [`Texture2D::content_id`], plus
//! opt-in upload resolution capping ([`TextureBudget`]).
//!
//! [`Texture2D::content_id`]: relic_core::Texture2D::content_id

use std::collections::HashMap;
use std::sync::OnceLock;

use glam::Vec3;
use relic_core::{Scene, Texture2D, TextureId, mip_extent};

use super::{Cached, Renderer};
use crate::texture::{GpuTexture2D, MipGenerator};

/// Residency budget capping the maximum uploaded dimension of 2D scene textures.
///
/// Defaults to [`Self::unlimited`] (`max_texture_dim: None`), uploading textures at full
/// resolution. Setting [`Self::with_max_texture_dim`] deterministically downsamples oversized 2D
/// textures before GPU upload (averaging sRGB textures in linear light and re-normalizing
/// tangent-space normal maps) to reduce VRAM and upload bandwidth on constrained devices or
/// browsers.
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
#[derive(Debug, Default)]
pub(super) struct TextureCache {
    pub(super) map: HashMap<u64, Cached<GpuTexture2D>>,
    /// `content_id` of an sRGB-flagged texture → key of its linear copy in `map`.
    linear_copies: HashMap<u64, u64>,
    mips: MipGenerator,
    /// Keys in `map` whose base level was uploaded and still need GPU mip generation encoded.
    pending_mips: Vec<u64>,
    budget: TextureBudget,
    targets: HashMap<u64, GpuTexture2D>,
    bound_targets: HashMap<TextureId, u64>,
    hidden_target: Option<u64>,
}

impl TextureCache {
    /// Active upload residency budget.
    #[inline]
    pub(super) fn budget(&self) -> TextureBudget {
        self.budget
    }

    /// Updates the upload residency budget. Returns `true` if the budget changed and cached
    /// uploads were cleared for re-upload at the new cap, or `false` if unchanged.
    pub(super) fn set_budget(&mut self, budget: TextureBudget) -> bool {
        let normalized = budget.normalized();
        if self.budget == normalized {
            return false;
        }
        self.budget = normalized;
        self.map.clear();
        self.linear_copies.clear();
        self.pending_mips.clear();
        true
    }

    /// Returns `true` if the texture with `content_id` is already resident on the GPU.
    #[cfg(test)]
    #[inline]
    pub(super) fn is_resident(&self, content_id: u64) -> bool {
        self.map.contains_key(&content_id)
    }

    /// Stamps `last_used = frame` on a resident texture and returns `true` if found.
    #[inline]
    pub(super) fn touch(&mut self, content_id: u64, frame: u64) -> bool {
        if let Some(entry) = self.map.get_mut(&content_id) {
            entry.last_used = frame;
            true
        } else {
            false
        }
    }

    /// Stamps `last_used = frame` on a resident linear-data texture (or its linear copy) and
    /// returns `true` if already uploaded.
    pub(super) fn touch_linear(&mut self, tex: &Texture2D, frame: u64) -> bool {
        let key = tex.content_id();
        if !tex.srgb() {
            return self.touch(key, frame);
        }
        if let Some(&copy) = self.linear_copies.get(&key) {
            return self.touch(copy, frame);
        }
        false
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
        if let Some(&key) = self.bound_targets.get(&id)
            && self.hidden_target != Some(key)
            && self.targets.contains_key(&key)
        {
            return Some(key);
        }
        let tex = scene.texture(id)?;
        let key = tex.content_id();
        if let Some(entry) = self.map.get_mut(&key) {
            entry.last_used = frame;
            return Some(key);
        }
        let (gpu, needs_gpu_mips) = upload_with_budget_deferred(
            &self.mips,
            device,
            queue,
            "relic-scene-texture",
            tex,
            self.budget.max_texture_dim,
            normal_map,
        );
        self.map.insert(key, Cached::new(gpu, frame));
        if needs_gpu_mips {
            self.pending_mips.push(key);
        }
        Some(key)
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
        let tex = scene.texture(id?)?;
        if !tex.srgb() || id.is_some_and(|id| self.bound_targets.contains_key(&id)) {
            return self.resolve(device, queue, scene, id, frame);
        }
        let key = tex.content_id();
        if let Some(&copy) = self.linear_copies.get(&key)
            && let Some(entry) = self.map.get_mut(&copy)
        {
            entry.last_used = frame;
            return Some(copy);
        }
        let linear = tex.clone().with_srgb(false);
        let copy = linear.content_id();
        let (gpu, needs_gpu_mips) = upload_with_budget_deferred(
            &self.mips,
            device,
            queue,
            "relic-scene-texture-linear",
            &linear,
            self.budget.max_texture_dim,
            false,
        );
        self.map.insert(copy, Cached::new(gpu, frame));
        if needs_gpu_mips {
            self.pending_mips.push(copy);
        }
        self.linear_copies.insert(key, copy);
        Some(copy)
    }

    /// Encodes GPU mip-chain generation for every newly uploaded texture into `encoder`, sharing
    /// the caller's command buffer instead of submitting one command buffer per texture.
    pub(super) fn flush_pending_mips(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        if self.pending_mips.is_empty() {
            return;
        }
        for key in self.pending_mips.drain(..) {
            if let Some(cached) = self.map.get(&key) {
                let gpu = &cached.value;
                self.mips.encode_mips(
                    device,
                    encoder,
                    gpu.texture(),
                    gpu.mip_level_count(),
                    gpu.format().is_srgb(),
                );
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

    /// Drops uploads whose `last_used` frame is not `fresh`, and forgets linear copies so dropped.
    pub(super) fn evict(&mut self, fresh: impl Fn(u64) -> bool) {
        self.map.retain(|_, t| fresh(t.last_used));
        let map = &self.map;
        self.linear_copies.retain(|_, copy| map.contains_key(copy));
    }

    /// Uploads `texture` as a GPU texture the caller keeps, with its mip chain.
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
            None => self.targets.get(&key),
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

fn upload_with_budget(
    mips: &MipGenerator,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    texture: &Texture2D,
    max_dim: Option<u32>,
    normal_map: bool,
) -> GpuTexture2D {
    if let Some(cap) = max_dim
        && let Some(capped) = cap_texture_to_max_dim(texture, cap, normal_map)
    {
        return mips.upload(device, queue, label, &capped);
    }
    mips.upload(device, queue, label, texture)
}

fn upload_with_budget_deferred(
    mips: &MipGenerator,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    texture: &Texture2D,
    max_dim: Option<u32>,
    normal_map: bool,
) -> (GpuTexture2D, bool) {
    if let Some(cap) = max_dim
        && let Some(capped) = cap_texture_to_max_dim(texture, cap, normal_map)
    {
        return mips.upload_deferred(device, queue, label, &capped);
    }
    mips.upload_deferred(device, queue, label, texture)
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
            self.material_bgs.clear();
            self.material_bg_generation = self.material_bg_generation.wrapping_add(1);
            self.lightmaps.evict(&self.material_bgs);
            self.surface_details.evict(&self.material_bgs);
            self.sprite_bgs.clear();
            self.points_bgs.clear();
        }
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
}
