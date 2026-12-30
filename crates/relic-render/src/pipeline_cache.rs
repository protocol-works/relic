//! Safe opt-in driver pipeline cache ([`RelicPipelineCache`]) wrapping
//! [`wgpu::Device::create_empty_pipeline_cache`].
//!
//! When `device` was created with [`crate::PIPELINE_CACHE_FEATURES`]
//! ([`wgpu::Features::PIPELINE_CACHE`]) enabled — for example via
//! [`crate::GpuContextOptions::with_pipeline_cache`] — [`RelicPipelineCache::new`] creates a fresh,
//! empty driver-managed [`wgpu::PipelineCache`] without loading untrusted binary blobs and without
//! any `unsafe` code. On portable baseline devices ([`wgpu::Features::empty()`]) or backends that
//! do not expose `PIPELINE_CACHE`, [`RelicPipelineCache::new`] degrades gracefully to an inactive
//! (`None`) handle.

use crate::context::supports_pipeline_cache;

/// Safe opt-in wrapper around an empty-initialized [`wgpu::PipelineCache`].
///
/// Created automatically by [`crate::Renderer`] (and usable standalone with
/// [`crate::InstancedMeshPass::with_cache`], [`crate::ShadowPass::with_cache`],
/// [`crate::ShaderPass::with_pipeline_cache`], and
/// [`crate::EffectComposer::with_config_and_cache`]) to deduplicate driver ISA compilation across
/// shader permutations within a session while upholding `#![forbid(unsafe_code)]`.
#[derive(Clone, Debug, Default)]
pub struct RelicPipelineCache {
    cache: Option<wgpu::PipelineCache>,
}

impl RelicPipelineCache {
    /// Creates a safe, empty-initialized driver pipeline cache on `device` when
    /// [`supports_pipeline_cache`] is `true`, or an inactive (`None`) cache otherwise.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let cache = if supports_pipeline_cache(device) {
            Some(device.create_empty_pipeline_cache(Some("relic-pipeline-cache")))
        } else {
            None
        };
        Self { cache }
    }

    /// Returns an explicitly disabled (`None`) pipeline cache handle.
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self { cache: None }
    }

    /// Returns `true` when this cache holds an active [`wgpu::PipelineCache`].
    #[inline]
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.cache.is_some()
    }

    /// Borrows the underlying [`wgpu::PipelineCache`] for [`wgpu::RenderPipelineDescriptor::cache`]
    /// or [`wgpu::ComputePipelineDescriptor::cache`], or `None` when pipeline caching is inactive.
    #[inline]
    #[must_use]
    pub const fn as_wgpu(&self) -> Option<&wgpu::PipelineCache> {
        self.cache.as_ref()
    }

    /// Extracts the serialized driver pipeline-cache bytes accumulated so far, if active and
    /// supported by the backend driver (`None` when inactive or when the backend manages pipeline
    /// caching transparently without exposing raw bytes, such as Metal or DX12).
    #[inline]
    #[must_use]
    pub fn get_data(&self) -> Option<Vec<u8>> {
        self.cache.as_ref().and_then(wgpu::PipelineCache::get_data)
    }
}
