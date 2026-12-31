//! Opt-in fixed-size bindless texture arrays (`binding_array<texture_2d<f32>, N>`) and
//! single-call multi-draw indexed indirect (`RenderPass::multi_draw_indexed_indirect(_count)`).
//!
//! Enable [`crate::BINDLESS_TEXTURE_FEATURES`] (and optionally
//! [`crate::MULTI_DRAW_INDIRECT_COUNT_FEATURES`]) via
//! [`crate::GpuContextOptions::with_bindless_textures`] and
//! [`crate::GpuContextOptions::with_multi_draw_indirect_count`]. Baseline devices created with
//! [`wgpu::Features::empty()`] report [`crate::supports_bindless_textures`] `== false`, and
//! [`BindlessTextureTable::try_new`] / [`BindlessMeshPass::try_new`] return `None` cleanly
//! without validation errors or panics.

use std::num::NonZeroU32;

use crate::context::supports_bindless_textures;
use crate::texture::{GpuFilterMode, GpuTexture2D, GpuTextureDesc, GpuWrapMode, create_sampler};

mod gpu_cull;
#[cfg(feature = "compute")]
mod gpu_cull_compute;
#[cfg(any(feature = "compute", test))]
mod gpu_cull_wgsl;
mod lit_pass;
pub(crate) mod lit_wgsl;
mod pass;
mod wgsl;

pub use gpu_cull::{
    DEFAULT_BINDLESS_LOD_DISTANCES, GpuCullBounds, GpuDrivenBindlessConfig,
    GpuDrivenBindlessCuller, GpuDrivenBindlessStats, MAX_BINDLESS_LOD_LEVELS,
};
#[cfg(test)]
pub(crate) use gpu_cull_wgsl::cross_backend_gpu_cull_wgsl_sources;
pub(crate) use lit_pass::BindlessLitPipelines;
pub use pass::{
    BindlessDrawBatch, BindlessDrawInstance, BindlessLighting, BindlessMeshId, BindlessMeshPass,
};
#[cfg(test)]
pub(crate) use wgsl::cross_backend_wgsl_sources;

/// Default number of texture slots in a [`BindlessTextureTable`]
/// (`binding_array<texture_2d<f32>, 64>`).
pub const BINDLESS_TEXTURE_SLOTS: u32 = 64;

/// Maximum clamped slot count of a [`BindlessTextureTable`].
pub const MAX_BINDLESS_TEXTURE_SLOTS: u32 = 256;

#[inline]
pub(crate) fn clamp_slot_count(requested: u32) -> NonZeroU32 {
    let clamped = requested.clamp(1, MAX_BINDLESS_TEXTURE_SLOTS);
    // `clamped` is guaranteed in `1..=256`; `NonZeroU32::MIN` is an unreachable fallback avoiding
    // `unwrap` / `expect` under Relic's library lints.
    NonZeroU32::new(clamped).unwrap_or(NonZeroU32::MIN)
}

/// Fixed-size WGSL `binding_array<texture_2d<f32>, N>` table + shared sampler at `@group(G)`:
/// - `@binding(0)`: `binding_array<texture_2d<f32>, N>`
/// - `@binding(1)`: `sampler`
///
/// Every unoccupied or cleared slot is pre-filled with a `1 × 1` opaque white fallback view so
/// every array index `0..capacity` is valid on Metal 3 Tier 2 argument buffers, Vulkan descriptor
/// sets (with or without `PARTIALLY_BOUND`), and DX12 SRV tables.
///
/// Slot mutations only set an internal dirty flag; [`Self::prepare`] rebuilds the [`wgpu::BindGroup`]
/// at most once per dirty frame using a stack-allocated view reference buffer (zero steady-state
/// and zero rebuild heap allocations).
#[derive(Debug)]
pub struct BindlessTextureTable {
    capacity: NonZeroU32,
    layout: wgpu::BindGroupLayout,
    fallback: GpuTexture2D,
    sampler: wgpu::Sampler,
    wrap: GpuWrapMode,
    filter: GpuFilterMode,
    anisotropy: u8,
    slots: Vec<wgpu::TextureView>,
    occupied: Vec<bool>,
    occupied_count: u32,
    bind_group: wgpu::BindGroup,
    dirty: bool,
    rebuild_count: u64,
}

impl BindlessTextureTable {
    /// Creates a [`wgpu::BindGroupLayout`] for a `binding_array<texture_2d<f32>, N>` at
    /// `@binding(0)` and a filtering `sampler` at `@binding(1)` (clamping `capacity` to
    /// `1..=MAX_BINDLESS_TEXTURE_SLOTS`), or returns `None` when [`supports_bindless_textures`] is
    /// `false` on `device`.
    pub fn create_bind_group_layout(
        device: &wgpu::Device,
        capacity: u32,
    ) -> Option<wgpu::BindGroupLayout> {
        if !supports_bindless_textures(device) {
            return None;
        }
        let count = clamp_slot_count(capacity);
        Some(create_layout_unchecked(device, count))
    }

    /// Allocates a [`BINDLESS_TEXTURE_SLOTS`]-entry (`64`) bindless texture table with linear
    /// repeat sampling, pre-filling every slot with a `1 × 1` opaque white fallback view.
    ///
    /// Returns `None` when [`supports_bindless_textures`] is `false` on `device`.
    pub fn try_new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        Self::try_with_capacity(device, queue, BINDLESS_TEXTURE_SLOTS)
    }

    /// Allocates a bindless texture table with `capacity` slots (clamped to
    /// `1..=MAX_BINDLESS_TEXTURE_SLOTS`) and linear repeat sampling.
    ///
    /// Returns `None` when [`supports_bindless_textures`] is `false` on `device`.
    pub fn try_with_capacity(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        capacity: u32,
    ) -> Option<Self> {
        Self::try_with_options(
            device,
            queue,
            capacity,
            GpuWrapMode::Repeat,
            GpuFilterMode::Linear,
        )
    }

    /// Allocates a bindless texture table with `capacity` slots (clamped to
    /// `1..=MAX_BINDLESS_TEXTURE_SLOTS`) and explicit `wrap` / `filter` sampler settings.
    ///
    /// Returns `None` when [`supports_bindless_textures`] is `false` on `device`.
    pub fn try_with_options(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        capacity: u32,
        wrap: GpuWrapMode,
        filter: GpuFilterMode,
    ) -> Option<Self> {
        if !supports_bindless_textures(device) {
            return None;
        }
        let count = clamp_slot_count(capacity);
        let len = count.get() as usize;
        let layout = create_layout_unchecked(device, count);
        let fallback = GpuTexture2D::new(
            device,
            queue,
            GpuTextureDesc::srgb(1, 1)
                .with_label("relic-bindless-fallback-white")
                .with_wrap(wrap)
                .with_filter(filter),
            &[255, 255, 255, 255],
        );
        let (sampler, actual_aniso) = create_sampler(
            device,
            &GpuTextureDesc::srgb(1, 1)
                .with_label("relic-bindless-sampler")
                .with_wrap(wrap)
                .with_filter(filter),
        );
        let slots = vec![fallback.view().clone(); len];
        let occupied = vec![false; len];
        let bind_group = build_table_bind_group(device, &layout, fallback.view(), &sampler, &slots);

        Some(Self {
            capacity: count,
            layout,
            fallback,
            sampler,
            wrap,
            filter,
            anisotropy: actual_aniso,
            slots,
            occupied,
            occupied_count: 0,
            bind_group,
            dirty: false,
            rebuild_count: 0,
        })
    }

    #[inline]
    pub(crate) fn capacity_nonzero(&self) -> NonZeroU32 {
        self.capacity
    }

    /// Total fixed slot capacity (`1..=MAX_BINDLESS_TEXTURE_SLOTS`).
    #[inline]
    pub fn capacity(&self) -> u32 {
        self.capacity.get()
    }

    /// Number of slots currently populated with caller-supplied textures rather than the `1 × 1`
    /// white fallback view.
    #[inline]
    pub fn occupied_count(&self) -> u32 {
        self.occupied_count
    }

    /// Returns `true` if `slot` (`< capacity`) currently holds a caller-supplied texture.
    #[inline]
    pub fn is_occupied(&self, slot: u32) -> bool {
        self.occupied.get(slot as usize).copied().unwrap_or(false)
    }

    /// Returns `true` when one or more slots changed since the last [`Self::prepare`].
    #[inline]
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Number of dirty [`wgpu::BindGroup`] rebuilds executed by [`Self::prepare`] since creation.
    #[inline]
    pub fn rebuild_count(&self) -> u64 {
        self.rebuild_count
    }

    /// Bind-group layout (`@binding(0)` texture array + `@binding(1)` sampler).
    #[inline]
    pub fn layout(&self) -> &wgpu::BindGroupLayout {
        &self.layout
    }

    /// The `1 × 1` opaque white sRGB fallback texture filling every unoccupied slot.
    #[inline]
    pub fn fallback_texture(&self) -> &GpuTexture2D {
        &self.fallback
    }

    /// Shared sampler bound at `@binding(1)`.
    #[inline]
    pub fn sampler(&self) -> &wgpu::Sampler {
        &self.sampler
    }

    #[inline]
    pub(crate) const fn sampler_config(&self) -> (GpuWrapMode, GpuFilterMode, u8) {
        (self.wrap, self.filter, self.anisotropy)
    }

    /// Reconfigures the shared `@binding(1)` sampler when `(wrap, filter, anisotropy)` differs
    /// from the active configuration, marking the table dirty so the next [`Self::prepare`]
    /// rebuilds the bind group once.
    pub(crate) fn set_sampler_config(
        &mut self,
        device: &wgpu::Device,
        wrap: GpuWrapMode,
        filter: GpuFilterMode,
        anisotropy: u8,
    ) {
        let clamped_aniso = match filter {
            GpuFilterMode::Linear => anisotropy.clamp(1, relic_core::MAX_ANISOTROPY),
            GpuFilterMode::Nearest => 1,
        };
        if (self.wrap, self.filter, self.anisotropy) == (wrap, filter, clamped_aniso) {
            return;
        }
        let (sampler, actual_aniso) = create_sampler(
            device,
            &GpuTextureDesc::srgb(1, 1)
                .with_label("relic-bindless-sampler")
                .with_wrap(wrap)
                .with_filter(filter)
                .with_anisotropy(clamped_aniso),
        );
        self.sampler = sampler;
        self.wrap = wrap;
        self.filter = filter;
        self.anisotropy = actual_aniso;
        self.dirty = true;
    }

    /// Returns `true` when `slot` is occupied and already points to `view`, avoiding redundant
    /// bind-group rebuilds in steady-state frames.
    #[inline]
    pub(crate) fn has_view(&self, slot: u32, view: &wgpu::TextureView) -> bool {
        let idx = slot as usize;
        self.occupied.get(idx).copied().unwrap_or(false)
            && self.slots.get(idx).is_some_and(|cur| cur == view)
    }

    /// Assigns `texture`'s view to `slot`, marking the table dirty (`false` if
    /// `slot >= self.capacity()`).
    #[inline]
    pub fn set_texture(&mut self, slot: u32, texture: &GpuTexture2D) -> bool {
        self.set_view(slot, texture.view())
    }

    /// Assigns `view` to `slot`, marking the table dirty (`false` if `slot >= self.capacity()`).
    pub fn set_view(&mut self, slot: u32, view: &wgpu::TextureView) -> bool {
        let idx = slot as usize;
        let (Some(dst_view), Some(occ)) = (self.slots.get_mut(idx), self.occupied.get_mut(idx))
        else {
            return false;
        };
        *dst_view = view.clone();
        if !*occ {
            *occ = true;
            self.occupied_count += 1;
        }
        self.dirty = true;
        true
    }

    /// Places `texture` into the lowest unoccupied slot and returns its slot index (`None` when
    /// all [`Self::capacity`] slots are occupied).
    #[inline]
    pub fn insert_texture(&mut self, texture: &GpuTexture2D) -> Option<u32> {
        self.insert_view(texture.view())
    }

    /// Places `view` into the lowest unoccupied slot and returns its slot index (`None` when all
    /// [`Self::capacity`] slots are occupied).
    pub fn insert_view(&mut self, view: &wgpu::TextureView) -> Option<u32> {
        let idx = self.occupied.iter().position(|&used| !used)?;
        let slot = idx as u32;
        if self.set_view(slot, view) {
            Some(slot)
        } else {
            None
        }
    }

    /// Resets `slot` back to the `1 × 1` white fallback view (`false` if `slot >= capacity`).
    /// Marks the table dirty only when `slot` was previously occupied.
    pub fn clear_slot(&mut self, slot: u32) -> bool {
        let idx = slot as usize;
        let (Some(dst_view), Some(occ)) = (self.slots.get_mut(idx), self.occupied.get_mut(idx))
        else {
            return false;
        };
        if *occ {
            *dst_view = self.fallback.view().clone();
            *occ = false;
            self.occupied_count = self.occupied_count.saturating_sub(1);
            self.dirty = true;
        }
        true
    }

    /// Resets every occupied slot back to the `1 × 1` white fallback view, marking the table dirty
    /// only if at least one slot was occupied.
    pub fn clear(&mut self) {
        if self.occupied_count == 0 {
            return;
        }
        let fallback_view = self.fallback.view();
        for (dst_view, occ) in self.slots.iter_mut().zip(&mut self.occupied) {
            if *occ {
                *dst_view = fallback_view.clone();
                *occ = false;
            }
        }
        self.occupied_count = 0;
        self.dirty = true;
    }

    /// Rebuilds the underlying [`wgpu::BindGroup`] if any slot changed since the last call, and
    /// returns a borrow of the up-to-date bind group.
    ///
    /// Steady-state calls (`!self.is_dirty()`) return immediately in `O(1)` with zero GPU or heap
    /// work; dirty calls rebuild once using a stack array with zero heap allocations.
    pub fn prepare(&mut self, device: &wgpu::Device) -> &wgpu::BindGroup {
        if self.dirty {
            self.bind_group = build_table_bind_group(
                device,
                &self.layout,
                self.fallback.view(),
                &self.sampler,
                &self.slots,
            );
            self.dirty = false;
            self.rebuild_count += 1;
        }
        &self.bind_group
    }

    /// Returns the most recently prepared [`wgpu::BindGroup`] without rebuilding (call
    /// [`Self::prepare`] before encoding a render pass after mutating slots).
    #[inline]
    pub fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }
}

fn create_layout_unchecked(device: &wgpu::Device, count: NonZeroU32) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("relic-bindless-textures-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: Some(count),
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn build_table_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    fallback_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    slots: &[wgpu::TextureView],
) -> wgpu::BindGroup {
    let mut view_refs = [fallback_view; MAX_BINDLESS_TEXTURE_SLOTS as usize];
    let len = slots.len().min(MAX_BINDLESS_TEXTURE_SLOTS as usize);
    for (dst, view) in view_refs[..len].iter_mut().zip(&slots[..len]) {
        *dst = view;
    }
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("relic-bindless-textures-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureViewArray(&view_refs[..len]),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

#[cfg(target_arch = "wasm32")]
fn build_table_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    fallback_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    _slots: &[wgpu::TextureView],
) -> wgpu::BindGroup {
    // WebGPU does not expose `BindingResource::TextureViewArray` or
    // `Features::TEXTURE_BINDING_ARRAY`, so `BindlessTextureTable::new` returns `None` on wasm32.
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("relic-bindless-textures-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(fallback_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}
