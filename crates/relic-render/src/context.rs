//! Shared GPU context, target formats, camera uniforms, and errors.

mod camera;

use std::fmt;

pub use camera::{CameraBinding, SceneUniforms};
pub(crate) use camera::{color_target, uniform_entry};

/// Default offscreen color format (sRGB-encoded storage, linear blending).
pub const DEFAULT_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
/// Depth format used by every Relic pass.
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Default MSAA sample count.
pub const DEFAULT_SAMPLES: u32 = 4;

/// Optional [`wgpu::Features`] flag enabling rendering into 32-bit packed `Rg11b10Ufloat` HDR
/// attachments (halving HDR color/bloom/post-FX memory bandwidth compared to 64-bit
/// `Rgba16Float`).
pub const HDR_COMPACT_FEATURES: wgpu::Features = wgpu::Features::RG11B10UFLOAT_RENDERABLE;

/// Returns [`HDR_COMPACT_FEATURES`] if `adapter` supports rendering into `Rg11b10Ufloat`, or
/// [`wgpu::Features::empty()`] otherwise.
#[inline]
pub fn supported_hdr_compact_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    adapter.features() & HDR_COMPACT_FEATURES
}

/// Returns `true` when `device` was created with [`HDR_COMPACT_FEATURES`] enabled, allowing
/// `Rg11b10Ufloat` render targets.
#[inline]
pub fn supports_hdr_compact(device: &wgpu::Device) -> bool {
    device.features().contains(HDR_COMPACT_FEATURES)
}

/// Optional [`wgpu::Features`] flags enabling WGSL `enable f16;` half-precision arithmetic
/// (`f16` / `vecN<f16>`) in Relic's PBR fragment BRDF inner loops and post-processing shaders.
///
/// Either flag is enough: `SHADER_F16_ARITHMETIC` allows `f16` values inside a shader, and
/// `SHADER_F16` also allows them in buffers and between the shader stages. Most mobile GPUs
/// (such as Adreno 740 on Quest 3) offer only the first.
pub const SHADER_F16_FEATURES: wgpu::Features =
    wgpu::Features::SHADER_F16.union(wgpu::Features::SHADER_F16_ARITHMETIC);

/// Returns the subset of [`SHADER_F16_FEATURES`] supported by `adapter`, which is empty when it
/// has no WGSL `enable f16;`.
#[inline]
pub fn supported_shader_f16_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    adapter.features() & SHADER_F16_FEATURES
}

/// Returns `true` when `device` was created with any of [`SHADER_F16_FEATURES`] enabled, allowing
/// `enable f16;` PBR BRDF and post-processing fast paths.
#[inline]
pub fn supports_shader_f16(device: &wgpu::Device) -> bool {
    device.features().intersects(SHADER_F16_FEATURES)
}

/// Whether shaders on `device` may also pass `f16` values from the vertex to the fragment stage.
#[inline]
pub(crate) fn supports_shader_f16_varyings(device: &wgpu::Device) -> bool {
    device.features().contains(wgpu::Features::SHADER_F16)
}

/// Optional [`wgpu::Features`] flags enabling subgroup / SIMDgroup collective operations
/// (`subgroupOr`) to scalarize Relic's clustered forward light loops across active lanes.
pub const SUBGROUP_FEATURES: wgpu::Features = wgpu::Features::SUBGROUP;

/// Returns [`SUBGROUP_FEATURES`] if `adapter` supports WGSL `enable subgroups;` collective
/// operations (Apple Metal SIMDgroups, Vulkan 1.1+ subgroup arithmetic, and WebGPU `"subgroups"`),
/// or [`wgpu::Features::empty()`] otherwise.
#[inline]
pub fn supported_subgroup_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    adapter.features() & SUBGROUP_FEATURES
}

/// Returns `true` when `device` was created with [`SUBGROUP_FEATURES`] enabled, allowing
/// `subgroupOr`-scalarized clustered forward light loops.
#[inline]
pub fn supports_subgroups(device: &wgpu::Device) -> bool {
    device.features().contains(SUBGROUP_FEATURES)
}

/// Optional [`wgpu::Features`] flags enabling multisampled `D2Array` color/depth attachments
/// (`2×` and `4×` MSAA on `2`-layer multiview targets via [`wgpu::Features::MULTISAMPLE_ARRAY`]
/// plus [`wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES`] for `2×` MSAA format
/// capabilities).
pub const MULTISAMPLE_ARRAY_FEATURES: wgpu::Features = wgpu::Features::MULTISAMPLE_ARRAY
    .union(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES);

/// Returns the subset of [`MULTISAMPLE_ARRAY_FEATURES`] supported by `adapter`.
///
/// [`wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES`] is included only when the adapter
/// renders the colour, HDR and depth formats at `2×` MSAA: some adapters offer the feature with
/// `4×` and `8×` alone, and a device cannot be asked for its sample counts later.
pub fn supported_multisample_array_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    let mut features = adapter.features() & MULTISAMPLE_ARRAY_FEATURES;
    let formats = [
        DEFAULT_COLOR_FORMAT,
        wgpu::TextureFormat::Rgba16Float,
        DEPTH_FORMAT,
    ];
    if !formats.into_iter().all(|format| {
        adapter
            .get_texture_format_features(format)
            .flags
            .sample_count_supported(2)
    }) {
        features.remove(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES);
    }
    features
}

/// Returns `true` when `device` was created with [`wgpu::Features::MULTISAMPLE_ARRAY`] enabled,
/// allowing multisampled `D2Array` attachments (`4×` MSAA, and `2×` MSAA when
/// [`wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES`] is also enabled).
#[inline]
pub fn supports_multisample_array(device: &wgpu::Device) -> bool {
    device
        .features()
        .contains(wgpu::Features::MULTISAMPLE_ARRAY)
}

/// Optional [`wgpu::Features`] flags enabling single-pass stereoscopic multiview rendering
/// (`VK_KHR_multiview` / `RenderPassDescriptor::multiview_mask`, `@builtin(view_index)`) together
/// with multisampled `2`-layer `D2Array` (`2×`/`4×` MSAA) support where offered by the adapter.
pub const MULTIVIEW_FEATURES: wgpu::Features =
    wgpu::Features::MULTIVIEW.union(MULTISAMPLE_ARRAY_FEATURES);

/// Returns the subset of [`MULTIVIEW_FEATURES`] supported by `adapter` (always masked by
/// `adapter.features()`, so adapters offering `MULTIVIEW` without `MULTISAMPLE_ARRAY` still enable
/// `1×` multiview cleanly).
pub fn supported_multiview_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    (adapter.features() & wgpu::Features::MULTIVIEW) | supported_multisample_array_features(adapter)
}

/// Returns `true` when `device` was created with [`wgpu::Features::MULTIVIEW`] enabled and
/// `max_multiview_view_count >= 2`.
#[inline]
pub fn supports_multiview(device: &wgpu::Device) -> bool {
    device.features().contains(wgpu::Features::MULTIVIEW)
        && device.limits().max_multiview_view_count >= 2
}

/// Normalizes a requested MSAA `samples` count (`1`, `2`, `4`) to the nearest sample count
/// supported on `2`-layer `D2Array` multiview targets by `device`.
///
/// Falls back to `1` when [`supports_multisample_array`] is `false`, to `2` when `samples == 2`
/// and [`wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES`] is enabled, and to `4` for
/// `samples >= 3` (or `samples == 2` without adapter-specific format features).
#[inline]
pub fn normalize_multiview_samples(device: &wgpu::Device, samples: u32) -> u32 {
    if samples <= 1 || !supports_multisample_array(device) {
        return 1;
    }
    if samples == 2
        && device
            .features()
            .contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
    {
        2
    } else {
        4
    }
}

/// Returns `true` when `device` supports single-pass multiview rendering at the exact requested
/// MSAA `samples` count (`0`/`1` = single-sample, `2` = `2×` MSAA, `4` = `4×` MSAA).
#[inline]
pub fn supports_multiview_samples(device: &wgpu::Device, samples: u32) -> bool {
    supports_multiview(device)
        && match samples {
            0 | 1 => true,
            2 => {
                supports_multisample_array(device)
                    && device
                        .features()
                        .contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
            }
            4 => supports_multisample_array(device),
            _ => false,
        }
}

/// Optional [`wgpu::Features`] flag enabling safe driver-managed pipeline caches
/// ([`wgpu::Features::PIPELINE_CACHE`] / [`wgpu::Device::create_empty_pipeline_cache`]).
pub const PIPELINE_CACHE_FEATURES: wgpu::Features = wgpu::Features::PIPELINE_CACHE;

/// Returns [`PIPELINE_CACHE_FEATURES`] if `adapter` supports driver pipeline caching, or
/// [`wgpu::Features::empty()`] otherwise.
#[inline]
pub fn supported_pipeline_cache_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    adapter.features() & PIPELINE_CACHE_FEATURES
}

/// Returns `true` when `device` was created with [`PIPELINE_CACHE_FEATURES`] enabled, allowing
/// [`crate::RelicPipelineCache`] to create a safe driver pipeline cache via
/// [`wgpu::Device::create_empty_pipeline_cache`].
#[inline]
pub fn supports_pipeline_cache(device: &wgpu::Device) -> bool {
    device.features().contains(PIPELINE_CACHE_FEATURES)
}

/// Optional [`wgpu::Features`] flags enabling fixed-size WGSL
/// `binding_array<texture_2d<f32>, N>` bindless texture tables with dynamic / non-uniform
/// per-draw and per-fragment indexing (`NonUniformResourceIndex` on DX12,
/// `SPV_EXT_descriptor_indexing` on Vulkan, Tier 2 argument buffers on Metal 3).
pub const BINDLESS_TEXTURE_FEATURES: wgpu::Features = wgpu::Features::TEXTURE_BINDING_ARRAY
    .union(wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING);

/// Returns the subset of [`BINDLESS_TEXTURE_FEATURES`] supported by `adapter` (always masked by
/// `adapter.features()`).
#[inline]
pub fn supported_bindless_texture_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    adapter.features() & BINDLESS_TEXTURE_FEATURES
}

/// Returns `true` when `device` was created with [`BINDLESS_TEXTURE_FEATURES`] enabled, allowing
/// [`crate::BindlessTextureTable`] and [`crate::BindlessMeshPass`].
#[inline]
pub fn supports_bindless_textures(device: &wgpu::Device) -> bool {
    device.features().contains(BINDLESS_TEXTURE_FEATURES)
}

/// Optional [`wgpu::Features`] flag enabling GPU-driven draw counts via
/// `RenderPass::multi_draw_indirect_count` and `RenderPass::multi_draw_indexed_indirect_count`
/// (`VK_KHR_draw_indirect_count` / D3D12 `ExecuteIndirect` with count buffer).
pub const MULTI_DRAW_INDIRECT_COUNT_FEATURES: wgpu::Features =
    wgpu::Features::MULTI_DRAW_INDIRECT_COUNT;

/// Returns [`MULTI_DRAW_INDIRECT_COUNT_FEATURES`] if `adapter` supports GPU-driven indirect draw
/// counts, or [`wgpu::Features::empty()`] otherwise.
#[inline]
pub fn supported_multi_draw_indirect_count_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    adapter.features() & MULTI_DRAW_INDIRECT_COUNT_FEATURES
}

/// Returns `true` when `device` was created with [`MULTI_DRAW_INDIRECT_COUNT_FEATURES`] enabled,
/// allowing `RenderPass::multi_draw_indexed_indirect_count`.
#[inline]
pub fn supports_multi_draw_indirect_count(device: &wgpu::Device) -> bool {
    device
        .features()
        .contains(MULTI_DRAW_INDIRECT_COUNT_FEATURES)
}

/// Errors raised by `relic-render`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RenderError {
    /// No suitable GPU adapter is available (common on headless CI).
    NoAdapter(String),
    /// The adapter refused to create a device.
    RequestDevice(String),
    /// Reading pixels back from the GPU failed.
    Readback(String),
    /// The operation does not support this texture format.
    UnsupportedFormat(wgpu::TextureFormat),
    /// A Gaussian splat cloud has more splats than one mesh can hold on this device.
    SplatCapacity {
        /// Splats in the cloud.
        splats: usize,
        /// Most splats a mesh can hold.
        capacity: usize,
    },
}

impl fmt::Display for RenderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAdapter(e) => write!(f, "no GPU adapter available: {e}"),
            Self::RequestDevice(e) => write!(f, "failed to create GPU device: {e}"),
            Self::Readback(e) => write!(f, "GPU readback failed: {e}"),
            Self::UnsupportedFormat(fmt_) => write!(f, "unsupported texture format {fmt_:?}"),
            Self::SplatCapacity { splats, capacity } => write!(
                f,
                "splat cloud has {splats} splats but a mesh holds at most {capacity} on this device"
            ),
        }
    }
}

impl std::error::Error for RenderError {}

/// What a headless [`GpuContext`] asks of its adapter beyond Relic's portable baseline.
///
/// The default asks for nothing: [`wgpu::Features::empty()`] and
/// [`wgpu::Limits::downlevel_defaults()`]. Each `with_*` option is independent, so they combine
/// on one device:
///
/// ```no_run
/// use relic_render::{GpuContext, GpuContextOptions};
///
/// let options = GpuContextOptions::new()
///     .with_compute(true)
///     .with_texture_compression(true);
/// let gpu = GpuContext::headless_with(options)?;
/// # Ok::<(), relic_render::RenderError>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuContextOptions {
    compute: bool,
    texture_compression: bool,
    gpu_timings: bool,
    hdr_compact: bool,
    shader_f16: bool,
    subgroups: bool,
    multiview: bool,
    pipeline_cache: bool,
    bindless_textures: bool,
    multi_draw_indirect_count: bool,
}

impl GpuContextOptions {
    /// The portable baseline: no optional features, downlevel limits.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Requests baseline WebGPU limits ([`wgpu::Limits::default()`]) instead of
    /// [`wgpu::Limits::downlevel_defaults()`], which the compute systems behind the `compute`
    /// cargo feature (`GpuParticleSystem`, `GpuSpringCloth`) need. It adds no
    /// [`wgpu::Features`].
    ///
    /// Unlike the other options this one is a requirement: device creation fails with
    /// [`RenderError::RequestDevice`] on an adapter that only reaches downlevel limits.
    #[inline]
    #[must_use]
    pub fn with_compute(mut self, compute: bool) -> Self {
        self.compute = compute;
        self
    }

    /// Enables whichever texture-compression features the adapter offers
    /// ([`crate::TEXTURE_COMPRESSION_FEATURES`]: BC and ASTC), so the renderer uploads
    /// block-compressed textures ([`relic_core::Texture2D::compressed`]) without decoding them
    /// and they stay compressed in GPU memory.
    ///
    /// Nothing is required of the adapter: one that supports neither family yields a device
    /// without the features, and every texture falls back to its RGBA8 pixels.
    #[inline]
    #[must_use]
    pub fn with_texture_compression(mut self, texture_compression: bool) -> Self {
        self.texture_compression = texture_compression;
        self
    }

    /// Enables timestamp queries ([`crate::GPU_TIMING_FEATURES`]) when the adapter offers them,
    /// so [`crate::Renderer::set_gpu_timings`] can measure each pass ([`crate::GpuTimings`]).
    ///
    /// Nothing is required of the adapter: one without timestamps (many browsers) yields a device
    /// without the feature, and timings report as unavailable.
    #[inline]
    #[must_use]
    pub fn with_gpu_timings(mut self, gpu_timings: bool) -> Self {
        self.gpu_timings = gpu_timings;
        self
    }

    /// Whether the adapter's timestamp queries are enabled ([`Self::with_gpu_timings`]).
    #[inline]
    pub fn gpu_timings(&self) -> bool {
        self.gpu_timings
    }

    /// Enables 32-bit packed `Rg11b10Ufloat` HDR rendering ([`HDR_COMPACT_FEATURES`]) when the
    /// adapter offers it, halving HDR color/bloom/TAA memory bandwidth relative to `Rgba16Float`.
    ///
    /// Nothing is required of the adapter: one without `RG11B10UFLOAT_RENDERABLE` yields a device
    /// without the feature and [`TargetFormats::hdr_compact`] falls back cleanly to `Rgba16Float`.
    #[inline]
    #[must_use]
    pub fn with_hdr_compact(mut self, hdr_compact: bool) -> Self {
        self.hdr_compact = hdr_compact;
        self
    }

    /// Whether compact `Rg11b10Ufloat` HDR rendering is requested ([`Self::with_hdr_compact`]).
    #[inline]
    pub fn hdr_compact(&self) -> bool {
        self.hdr_compact
    }

    /// Enables half-precision WGSL `enable f16;` shader execution ([`SHADER_F16_FEATURES`]) when
    /// the adapter offers it, selecting native `f16` fast paths for PBR fragment BRDF inner loops
    /// and post-processing passes while preserving full `f32` precision for world positions,
    /// shadow coordinates, depth, view-Z, texture coordinates, and multi-light radiance
    /// accumulation.
    ///
    /// Nothing is required of the adapter: one without `SHADER_F16` yields a device without the
    /// feature and every pass falls back cleanly to its `f32` WGSL variant.
    #[inline]
    #[must_use]
    pub fn with_shader_f16(mut self, shader_f16: bool) -> Self {
        self.shader_f16 = shader_f16;
        self
    }

    /// Whether half-precision WGSL `enable f16;` execution is requested
    /// ([`Self::with_shader_f16`]).
    #[inline]
    pub fn shader_f16(&self) -> bool {
        self.shader_f16
    }

    /// Enables subgroup collective operations ([`SUBGROUP_FEATURES`]) when the adapter offers
    /// them, scalarizing clustered forward point-light loops via `subgroupOr` so all SIMD lanes
    /// walk the union light mask with uniform constant-buffer loads.
    ///
    /// Nothing is required of the adapter: one without `SUBGROUP` yields a device without the
    /// feature and every forward shader falls back cleanly to per-lane cluster masks.
    #[inline]
    #[must_use]
    pub fn with_subgroups(mut self, subgroups: bool) -> Self {
        self.subgroups = subgroups;
        self
    }

    /// Whether subgroup collective operations are requested ([`Self::with_subgroups`]).
    #[inline]
    pub fn subgroups(&self) -> bool {
        self.subgroups
    }

    /// Enables hardware multiview rendering ([`MULTIVIEW_FEATURES`]) when the adapter offers it,
    /// allowing single-pass stereoscopic rendering into 2-layer `D2Array` targets.
    ///
    /// Nothing is required of the adapter: one without `MULTIVIEW` yields a device without the
    /// feature and stereoscopic callers fall back cleanly to two-pass stereo.
    #[inline]
    #[must_use]
    pub fn with_multiview(mut self, multiview: bool) -> Self {
        self.multiview = multiview;
        self
    }

    /// Whether hardware multiview rendering is requested ([`Self::with_multiview`]).
    #[inline]
    pub fn multiview(&self) -> bool {
        self.multiview
    }

    /// Enables safe driver pipeline caching ([`PIPELINE_CACHE_FEATURES`]) when the adapter offers
    /// it, allowing [`crate::RelicPipelineCache`] and [`crate::Renderer`] to accelerate pipeline
    /// creation via [`wgpu::Device::create_empty_pipeline_cache`] with zero `unsafe`.
    ///
    /// Nothing is required of the adapter: one without `PIPELINE_CACHE` yields a device without
    /// the feature and [`crate::RelicPipelineCache`] falls back cleanly to `None`.
    #[inline]
    #[must_use]
    pub fn with_pipeline_cache(mut self, pipeline_cache: bool) -> Self {
        self.pipeline_cache = pipeline_cache;
        self
    }

    /// Whether safe driver pipeline caching is requested ([`Self::with_pipeline_cache`]).
    #[inline]
    pub fn pipeline_cache(&self) -> bool {
        self.pipeline_cache
    }

    /// Enables fixed-size `binding_array<texture_2d<f32>, N>` bindless texture tables and
    /// non-uniform sampled-texture array indexing ([`BINDLESS_TEXTURE_FEATURES`]) when the adapter
    /// offers them, allowing [`crate::BindlessTextureTable`] and [`crate::BindlessMeshPass`].
    ///
    /// Nothing is required of the adapter: one without descriptor indexing or Tier 2 argument
    /// buffers yields a device without the features and [`supports_bindless_textures`] reports
    /// `false`.
    #[inline]
    #[must_use]
    pub fn with_bindless_textures(mut self, bindless_textures: bool) -> Self {
        self.bindless_textures = bindless_textures;
        self
    }

    /// Whether bindless texture arrays are requested ([`Self::with_bindless_textures`]).
    #[inline]
    pub fn bindless_textures(&self) -> bool {
        self.bindless_textures
    }

    /// Enables GPU-driven multi-draw indirect count ([`MULTI_DRAW_INDIRECT_COUNT_FEATURES`]) when
    /// the adapter offers it, allowing [`crate::BindlessMeshPass`] to issue
    /// `RenderPass::multi_draw_indexed_indirect_count`.
    ///
    /// Nothing is required of the adapter: one without draw-indirect-count (such as Metal) yields
    /// a device without the feature and falls back cleanly to
    /// `RenderPass::multi_draw_indexed_indirect`.
    #[inline]
    #[must_use]
    pub fn with_multi_draw_indirect_count(mut self, multi_draw_indirect_count: bool) -> Self {
        self.multi_draw_indirect_count = multi_draw_indirect_count;
        self
    }

    /// Whether GPU-driven multi-draw indirect count is requested
    /// ([`Self::with_multi_draw_indirect_count`]).
    #[inline]
    pub fn multi_draw_indirect_count(&self) -> bool {
        self.multi_draw_indirect_count
    }

    /// The optional features these options ask of `adapter`, masked to what it offers.
    fn features(&self, adapter: &wgpu::Adapter) -> wgpu::Features {
        let mut features = wgpu::Features::empty();
        if self.texture_compression {
            features |= crate::supported_texture_compression(adapter);
        }
        if self.gpu_timings {
            features |= crate::supported_gpu_timing_features(adapter);
        }
        if self.hdr_compact {
            features |= supported_hdr_compact_features(adapter);
        }
        if self.shader_f16 {
            features |= supported_shader_f16_features(adapter);
        }
        if self.subgroups {
            features |= supported_subgroup_features(adapter);
        }
        if self.multiview {
            features |= supported_multiview_features(adapter);
        }
        if self.pipeline_cache {
            features |= supported_pipeline_cache_features(adapter);
        }
        if self.bindless_textures {
            features |= supported_bindless_texture_features(adapter);
        }
        if self.multi_draw_indirect_count {
            features |= supported_multi_draw_indirect_count_features(adapter);
        }
        features
    }

    /// Whether baseline WebGPU limits are requested ([`Self::with_compute`]).
    #[inline]
    pub fn compute(&self) -> bool {
        self.compute
    }

    /// Whether the adapter's texture-compression features are enabled
    /// ([`Self::with_texture_compression`]).
    #[inline]
    pub fn texture_compression(&self) -> bool {
        self.texture_compression
    }

    fn label(&self) -> &'static str {
        match (self.compute, self.texture_compression) {
            (false, false) => "relic-headless-device",
            (false, true) => "relic-headless-compressed-device",
            (true, false) => "relic-headless-compute-device",
            (true, true) => "relic-headless-compute-compressed-device",
        }
    }
}

/// A device + queue pair created without a window.
#[derive(Debug)]
pub struct GpuContext {
    /// The adapter the device was created from.
    pub adapter: wgpu::Adapter,
    /// The logical device.
    pub device: wgpu::Device,
    /// The submission queue.
    pub queue: wgpu::Queue,
}

impl GpuContext {
    /// Creates a headless context on the default backend for this platform
    /// (Metal on Apple, DX12 on Windows, Vulkan elsewhere) with
    /// [`wgpu::Features::empty()`] — Relic never needs optional GPU features. See
    /// [`Self::headless_with`] to opt in to compute limits and compressed texture uploads.
    ///
    /// Returns [`RenderError::NoAdapter`] when no GPU is reachable, so tests and tools can
    /// skip gracefully.
    pub fn headless() -> Result<Self, RenderError> {
        Self::headless_with(GpuContextOptions::new())
    }

    /// Async form of [`Self::headless`].
    pub async fn headless_async() -> Result<Self, RenderError> {
        Self::headless_with_async(GpuContextOptions::new()).await
    }

    /// Creates a headless context like [`Self::headless`] with the extras selected in `options`
    /// (see [`GpuContextOptions`]), which combine freely on one device.
    ///
    /// Returns [`RenderError::NoAdapter`] when no GPU is reachable, or
    /// [`RenderError::RequestDevice`] when [`GpuContextOptions::with_compute`] is set and the
    /// adapter only supports downlevel non-compute limits.
    pub fn headless_with(options: GpuContextOptions) -> Result<Self, RenderError> {
        pollster::block_on(Self::headless_with_async(options))
    }

    /// Async form of [`Self::headless_with`].
    pub async fn headless_with_async(options: GpuContextOptions) -> Result<Self, RenderError> {
        rune_wgsl_gpu::install();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(|e| RenderError::NoAdapter(e.to_string()))?;
        let required_features = options.features(&adapter);
        let base_limits = if options.compute {
            wgpu::Limits::default()
        } else {
            wgpu::Limits::downlevel_defaults()
        };
        let mut required_limits = base_limits.using_resolution(adapter.limits());
        if required_features.contains(wgpu::Features::MULTIVIEW) {
            required_limits.max_multiview_view_count = adapter.limits().max_multiview_view_count;
        }
        if required_features.contains(BINDLESS_TEXTURE_FEATURES) {
            let adapter_limits = adapter.limits();
            required_limits.max_sampled_textures_per_shader_stage =
                adapter_limits.max_sampled_textures_per_shader_stage;
            required_limits.max_samplers_per_shader_stage =
                adapter_limits.max_samplers_per_shader_stage;
        }
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some(options.label()),
                required_features,
                required_limits,
                ..Default::default()
            })
            .await
            .map_err(|e| RenderError::RequestDevice(e.to_string()))?;
        Ok(Self {
            adapter,
            device,
            queue,
        })
    }

    /// Creates a headless context like [`Self::headless`] that additionally enables whichever
    /// texture-compression features the adapter offers
    /// ([`crate::TEXTURE_COMPRESSION_FEATURES`]: BC and ASTC).
    ///
    /// Shorthand for [`Self::headless_with`] and
    /// [`GpuContextOptions::with_texture_compression`], which also combines with compute limits.
    /// An adapter that supports neither family yields the same device as [`Self::headless`], and
    /// every texture falls back to its RGBA8 pixels; nothing is ever required of the adapter.
    pub fn headless_with_texture_compression() -> Result<Self, RenderError> {
        Self::headless_with(GpuContextOptions::new().with_texture_compression(true))
    }

    /// Async form of [`Self::headless_with_texture_compression`].
    pub async fn headless_with_texture_compression_async() -> Result<Self, RenderError> {
        Self::headless_with_async(GpuContextOptions::new().with_texture_compression(true)).await
    }

    /// Creates a headless context with baseline WebGPU compute and storage-buffer limits unlocked
    /// up to the adapter's resolution (`required_features: wgpu::Features::empty()`,
    /// `required_limits: wgpu::Limits::default().using_resolution(adapter.limits())`).
    ///
    /// Shorthand for [`Self::headless_with`] and [`GpuContextOptions::with_compute`], which also
    /// combines with compressed texture uploads.
    ///
    /// Returns [`RenderError::NoAdapter`] when no GPU is reachable or
    /// [`RenderError::RequestDevice`] when the adapter only supports downlevel non-compute limits.
    #[cfg(feature = "compute")]
    pub fn headless_compute() -> Result<Self, RenderError> {
        Self::headless_with(GpuContextOptions::new().with_compute(true))
    }

    /// Async form of [`Self::headless_compute`].
    #[cfg(feature = "compute")]
    pub async fn headless_compute_async() -> Result<Self, RenderError> {
        Self::headless_with_async(GpuContextOptions::new().with_compute(true)).await
    }
}

/// Returns `true` when `device` was created with WebGPU storage-buffer and compute-shader
/// limits sufficient to run Relic's Tier-4 GPU compute passes
/// (`max_storage_buffers_per_shader_stage >= 4`, `max_compute_workgroup_size_x >= 64`, and
/// `max_compute_workgroups_per_dimension >= 256`).
///
/// Holds on both [`wgpu::Limits::default()`] (`8` storage buffers per stage) and
/// [`wgpu::Limits::downlevel_defaults()`] (`4` storage buffers per stage), while returning `false`
/// on non-compute downlevel adapters such as [`wgpu::Limits::downlevel_webgl2_defaults()`] (`0`
/// storage buffers) so compute systems fall back gracefully without panicking.
#[cfg(feature = "compute")]
pub fn supports_compute(device: &wgpu::Device) -> bool {
    let limits = device.limits();
    limits.max_storage_buffers_per_shader_stage >= 4
        && limits.max_compute_workgroup_size_x >= 64
        && limits.max_compute_workgroups_per_dimension >= 256
}

/// The attachment formats a pass renders into.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TargetFormats {
    /// Color attachment format.
    pub color: wgpu::TextureFormat,
    /// Depth attachment format.
    pub depth: wgpu::TextureFormat,
    /// MSAA sample count (`1` or `4` are universally supported).
    pub samples: u32,
    /// Whether single-pass stereo passes carry a fragment density map (`FoveationMap`), for which
    /// their pipelines must be made. Every other pass ignores it.
    pub foveated: bool,
}

impl Default for TargetFormats {
    fn default() -> Self {
        Self {
            color: DEFAULT_COLOR_FORMAT,
            depth: DEPTH_FORMAT,
            samples: DEFAULT_SAMPLES,
            foveated: false,
        }
    }
}

impl TargetFormats {
    /// Creates a pipeline that draws into passes of these formats, which for single-pass stereo with
    /// [`Self::foveated`] differ from ordinary ones.
    pub(crate) fn create_pipeline(
        &self,
        device: &wgpu::Device,
        desc: &wgpu::RenderPipelineDescriptor<'_>,
    ) -> wgpu::RenderPipeline {
        #[cfg(all(feature = "xr", any(target_os = "linux", target_os = "android")))]
        if self.foveated && desc.multiview_mask.is_some() {
            return device.create_render_pipeline_with_vk_fragment_density_map(
                desc,
                crate::xr::DENSITY_MAP_FORMAT,
            );
        }
        device.create_render_pipeline(desc)
    }

    /// Single-sample (`1×` MSAA) offscreen formats using [`DEFAULT_COLOR_FORMAT`] and
    /// [`DEPTH_FORMAT`].
    ///
    /// Prefer this over [`Self::default`] (`4×` MSAA) when pairing with post-process
    /// anti-aliasing (`FXAA` / `TAA`) or targeting fast WebGPU cold start, as it avoids
    /// allocating multisampled HDR/depth attachments, MSAA resolve passes, and multisampled
    /// shader variants on Frame 1.
    #[inline]
    #[must_use]
    pub const fn single_sample() -> Self {
        Self {
            color: DEFAULT_COLOR_FORMAT,
            depth: DEPTH_FORMAT,
            samples: 1,
            foveated: false,
        }
    }

    /// HDR offscreen formats using 32-bit packed `Rg11b10Ufloat` when
    /// [`wgpu::Features::RG11B10UFLOAT_RENDERABLE`] is present in `adapter_features`, falling back
    /// gracefully to 64-bit `Rgba16Float` otherwise.
    #[inline]
    #[must_use]
    pub fn hdr_compact(adapter_features: wgpu::Features, samples: u32) -> Self {
        let color = if adapter_features.contains(HDR_COMPACT_FEATURES) {
            wgpu::TextureFormat::Rg11b10Ufloat
        } else {
            wgpu::TextureFormat::Rgba16Float
        };
        Self {
            color,
            depth: DEPTH_FORMAT,
            samples: samples.max(1),
            foveated: false,
        }
    }

    pub(crate) fn multisample(&self) -> wgpu::MultisampleState {
        wgpu::MultisampleState {
            count: self.samples,
            mask: !0,
            alpha_to_coverage_enabled: false,
        }
    }

    /// [`Self::multisample`] for a pipeline whose fragment alpha selects the samples it covers.
    pub(crate) fn coverage_multisample(&self) -> wgpu::MultisampleState {
        wgpu::MultisampleState {
            alpha_to_coverage_enabled: true,
            ..self.multisample()
        }
    }

    pub(crate) fn depth_state(
        &self,
        write: bool,
        compare: wgpu::CompareFunction,
    ) -> Option<wgpu::DepthStencilState> {
        Some(wgpu::DepthStencilState {
            format: self.depth,
            depth_write_enabled: Some(write),
            depth_compare: Some(compare),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        })
    }
}

/// Blend of an opaque pipeline with alpha-to-coverage edges: RGB replaces what is there, while
/// the fragment alpha driving sample coverage composites `OVER` destination alpha so a cutout edge
/// leaves an opaque target's alpha channel opaque.
pub(crate) const COVERAGE_BLEND: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent::REPLACE,
    alpha: wgpu::BlendComponent::OVER,
};

#[cfg(test)]
mod tests {
    use super::{DEFAULT_COLOR_FORMAT, DEPTH_FORMAT, GpuContextOptions, TargetFormats};

    #[test]
    fn single_sample_target_formats_uses_one_sample() {
        let fmt = TargetFormats::single_sample();
        assert_eq!(fmt.color, DEFAULT_COLOR_FORMAT);
        assert_eq!(fmt.depth, DEPTH_FORMAT);
        assert_eq!(fmt.samples, 1);
    }

    #[test]
    fn hdr_compact_target_formats_picks_rg11b10_when_supported_else_rgba16f() {
        let compact = TargetFormats::hdr_compact(super::HDR_COMPACT_FEATURES, 4);
        assert_eq!(compact.color, wgpu::TextureFormat::Rg11b10Ufloat);
        assert_eq!(compact.depth, DEPTH_FORMAT);
        assert_eq!(compact.samples, 4);

        let fallback = TargetFormats::hdr_compact(wgpu::Features::empty(), 0);
        assert_eq!(fallback.color, wgpu::TextureFormat::Rgba16Float);
        assert_eq!(fallback.depth, DEPTH_FORMAT);
        assert_eq!(fallback.samples, 1);
    }

    #[test]
    fn each_option_is_set_and_cleared_on_its_own() {
        let none = GpuContextOptions::new();
        assert_eq!(none, GpuContextOptions::default());
        assert!(
            !none.compute()
                && !none.texture_compression()
                && !none.gpu_timings()
                && !none.hdr_compact()
                && !none.shader_f16()
                && !none.subgroups()
                && !none.pipeline_cache()
        );
        let timed = none.with_gpu_timings(true);
        assert!(timed.gpu_timings() && !timed.compute() && !timed.texture_compression());
        assert_eq!(timed.with_gpu_timings(false), none);

        let compact = none.with_hdr_compact(true);
        assert!(compact.hdr_compact() && !compact.compute() && !compact.gpu_timings());
        assert_eq!(compact.with_hdr_compact(false), none);

        let f16_opt = none.with_shader_f16(true);
        assert!(f16_opt.shader_f16() && !f16_opt.compute() && !f16_opt.hdr_compact());
        assert_eq!(f16_opt.with_shader_f16(false), none);

        let sg_opt = none.with_subgroups(true);
        assert!(sg_opt.subgroups() && !sg_opt.shader_f16() && !sg_opt.compute());
        assert_eq!(sg_opt.with_subgroups(false), none);

        let pc_opt = none.with_pipeline_cache(true);
        assert!(pc_opt.pipeline_cache() && !pc_opt.subgroups() && !pc_opt.compute());
        assert_eq!(pc_opt.with_pipeline_cache(false), none);

        let compute = none.with_compute(true);
        assert!(compute.compute() && !compute.texture_compression());
        let compressed = none.with_texture_compression(true);
        assert!(!compressed.compute() && compressed.texture_compression());

        // `false` turns an option back off, as `with_texture_compression(!decoded)` relies on.
        let both = compute.with_texture_compression(true);
        assert_eq!(both.with_compute(false), compressed);
        assert_eq!(both.with_texture_compression(false), compute);

        let bindless = none.with_bindless_textures(true);
        assert!(bindless.bindless_textures() && !bindless.multi_draw_indirect_count());
        assert_eq!(bindless.with_bindless_textures(false), none);

        let mdi_count = none.with_multi_draw_indirect_count(true);
        assert!(mdi_count.multi_draw_indirect_count() && !mdi_count.bindless_textures());
        assert_eq!(mdi_count.with_multi_draw_indirect_count(false), none);
    }
}
