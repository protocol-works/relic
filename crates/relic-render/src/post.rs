//! Portable HDR post-processing composer ([`EffectComposer`]): depth-reconstructed screen-space
//! ambient occlusion ([`SsaoConfig`]) with depth-aware cross-bilateral filtering, Jimenez
//! dual-filter HDR bloom ([`BloomConfig`]), configurable display tone mapping ([`ToneMapping`]:
//! `None`, `Reinhard`, `Aces`, `AgX`), and FXAA 3.11 perceptual-luma anti-aliasing.
//!
//! Further stages are opt-in and lazy: screen-space contact shadows ([`ContactShadowConfig`]),
//! Hi-Z screen-space reflections ([`SsrConfig`]), volumetric light shafts ([`LightShaftConfig`]),
//! physical depth-of-field bokeh ([`BokehConfig`]), and SMAA 1× ([`SmaaConfig`]). Each compiles its
//! pipelines and allocates its render targets only once enabled, and frees the targets as soon
//! as it is disabled.
//!
//! A project's own passes over the HDR picture ([`RenderPassHook`]) run right before or after
//! temporal anti-aliasing.
//!
//! Film grain ([`FilmGrainConfig`]) and a vignette ([`VignetteConfig`]) are opt-in parts of the
//! tone-mapping composite and need no targets of their own.
//!
//! Requires only [`wgpu::Features::empty()`] and [`wgpu::Limits::downlevel_defaults()`], supporting
//! both `1×` and `4×` MSAA HDR scene targets (`Rgba16Float` + `Depth32Float`).

use std::collections::HashMap;
use std::sync::OnceLock;

use bytemuck::Zeroable;
use relic_core::Camera;
use wgpu::util::DeviceExt;

use crate::context::{DEFAULT_SAMPLES, DEPTH_FORMAT, TargetFormats, color_target, uniform_entry};
use crate::target::OffscreenTarget;
use crate::texture::sampled_texture_entry;

mod bloom;
mod bokeh;
mod chain;
#[cfg(feature = "postfx-cinematic")]
mod cinematic;
pub(crate) mod cloud_shadow;
#[cfg(feature = "volumetric-clouds")]
mod clouds;
#[cfg(feature = "volumetric-clouds")]
mod clouds_wgsl;
mod color_hook;
mod composite;
mod config;
mod contact;
mod contact_wgsl;
mod film;
mod froxel;
#[cfg(feature = "volumetric-fog")]
mod froxel_fog;
#[cfg(all(test, feature = "volumetric-fog"))]
pub(crate) fn froxel_fog_wgsl_sources() -> Vec<(&'static str, String)> {
    froxel_fog::cross_backend_wgsl_sources()
}
mod froxel_sources;
mod fused_wgsl;
mod fxaa;
mod introspect;
#[cfg(feature = "lens-flare")]
mod lens_flare;
mod outline;
mod outline_mask;
mod pass_timer;
mod radiance_cascades;
#[cfg(feature = "weather-rain")]
mod rain;
#[cfg(feature = "weather-rain")]
mod rain_wgsl;
mod render_pass;
pub(crate) mod sdf_reflections;
mod sdf_reflections_wgsl;
mod sgsr_f16_wgsl;
pub(crate) mod sgsr_wgsl;
mod shaders;
mod shafts;
mod shafts_config;
#[cfg(feature = "postfx-extended")]
mod shafts_wgsl;
mod smaa;
mod ssao;
mod ssao_bent;
mod ssao_uniforms;
mod ssr;
mod ssr_surface;
mod ssr_surface_detail_wgsl;
mod ssr_surface_wgsl;
#[cfg(test)]
pub(crate) fn ssr_surface_wgsl_sources() -> Vec<(&'static str, String)> {
    vec![
        (
            "post/ssr_surface_base",
            ssr_surface_wgsl::build_ssr_surface_wgsl(false),
        ),
        (
            "post/ssr_surface_detail",
            ssr_surface_wgsl::build_ssr_surface_wgsl(true),
        ),
    ]
}
#[cfg(test)]
pub(crate) fn sdf_reflections_wgsl_sources() -> Vec<(&'static str, String)> {
    sdf_reflections::cross_backend_wgsl_sources()
}
mod ssr_wgsl;
#[cfg(feature = "pbr-sss")]
mod sss;
#[cfg(feature = "pbr-sss")]
mod sss_wgsl;
pub(crate) mod stage;
pub(crate) mod stbn;
mod taa;
mod taa_stage;
mod taa_velocity;
mod taa_watch;
mod taa_wgsl;
mod taa_wgsl_f16;
mod tsr;
mod tsr_stage;
mod tsr_wgsl;
mod upscale;
mod upscale_pass;
mod vbgi;
mod warm;

pub use bokeh::{BOKEH_SENSOR_HEIGHT_M, BokehConfig};
#[cfg(feature = "postfx-cinematic")]
pub use cinematic::{CinematicPostConfig, MAX_MOTION_BLUR_SAMPLES, MIN_MOTION_BLUR_SAMPLES};
pub use cloud_shadow::{CLOUD_SHADOW_MAP_FORMAT, CLOUD_SHADOW_MAP_SIZE};
#[cfg(feature = "volumetric-clouds")]
pub use clouds::VolumetricCloudSources;
pub(crate) use color_hook::HookedScene;
pub use config::{
    BloomConfig, FroxelFogConfig, MAX_RADIANCE_CASCADES, MIN_RADIANCE_CASCADES, OutlineConfig,
    PostProcessConfig, RadianceCascadesConfig, SsaoConfig, ToneMapping,
};
#[cfg(test)]
pub(crate) use contact::compile_every_occlusion_shader;
pub use contact::{ContactShadowConfig, MAX_CONTACT_SHADOW_STEPS, OcclusionIblSources};
pub use film::{FilmGrainConfig, VignetteConfig};
pub use froxel::{
    FROXEL_GRID_X, FROXEL_GRID_Y, FROXEL_GRID_Z, FroxelFogLights, FroxelFogSources,
    MAX_FROXEL_LIGHTS,
};
#[cfg(feature = "volumetric-fog")]
pub use froxel_fog::{
    FroxelFogPass, VOLUMETRIC_FROXEL_X, VOLUMETRIC_FROXEL_Y, VOLUMETRIC_FROXEL_Z,
    VolumetricFogSources, supports_froxel_fog_compute,
};
pub use outline_mask::OutlineMaskPipeline;
#[cfg(feature = "weather-rain")]
pub use relic_core::RainConfig;
#[cfg(feature = "pbr-sss")]
pub use relic_core::{DEFAULT_SSS_FALLOFF, JADE_SSS_FALLOFF, MARBLE_SSS_FALLOFF, SubsurfaceConfig};
#[cfg(feature = "volumetric-fog")]
pub use relic_core::{FogVolume, FogVolumeShape, MAX_FOG_VOLUMES, VolumetricFogConfig};
#[cfg(feature = "lens-flare")]
pub use relic_core::{LensFlareConfig, MAX_LENS_FLARE_GHOSTS};
#[cfg(feature = "volumetric-clouds")]
pub use relic_core::{
    MAX_VOLUMETRIC_CLOUD_STEPS, MIN_VOLUMETRIC_CLOUD_STEPS, VolumetricCloudConfig,
};
pub(crate) use render_pass::RenderPasses;
pub use render_pass::{
    RenderPassFrame, RenderPassHook, RenderPassId, RenderPassSetup, RenderPassStage,
};
pub use sdf_reflections::{MAX_SDF_REFLECTION_STEPS, SdfReflectionsConfig};
pub(crate) use shaders::TONEMAP_AGX_WGSL;
pub use shafts::{
    LightShaftConfig, LightShaftLights, LightShaftSources, MAX_LIGHT_SHAFT_LIGHTS,
    MAX_LIGHT_SHAFT_STEPS,
};
pub use smaa::{MAX_SMAA_SEARCH_STEPS, SmaaConfig};
pub use ssao_bent::{bent_specular_occlusion, specular_occlusion};
pub use ssr::{MAX_SSR_STEPS, SsrConfig};
pub(crate) use ssr_surface::ActiveSurfaceDrawState;
pub use ssr_surface::SsrSurfacePipeline;
pub use stbn::{STBN_LUT_FORMAT, STBN_LUT_SIZE, stbn_tile_rgba8};
#[cfg(any(feature = "compute", feature = "volumetric-fog"))]
pub(crate) use taa::is_camera_cut;
pub use taa::{MAX_TAA_SAMPLES, MAX_TAA_SETTLE_FRAMES, TAA_REACTIVE_MASK_FORMAT, TaaConfig};
pub(crate) use taa_velocity::{TaaPrevInstance, TaaVelocityPipeline};
pub use tsr::{
    DEFAULT_TSR_BASE_JITTER_PHASES, DEFAULT_TSR_DISOCCLUSION_BOOST,
    DEFAULT_TSR_HISTORY_CLAMP_GAMMA, DEFAULT_TSR_SHARPNESS, MAX_TSR_JITTER_PHASES,
    MIN_TSR_RENDER_SCALE, TsrConfig, TsrPreset,
};
pub use tsr_stage::TsrStage;
#[cfg(test)]
pub(crate) use tsr_wgsl::tsr_wgsl_sources;
pub use upscale::{DEFAULT_UPSCALE_SHARPNESS, SpatialUpscalePass, UpscaleConfig, UpscaleFilter};
pub(crate) use upscale::{sanitize_render_scale, scaled_extent};

use bloom::{BloomAttachments, BloomPassUniforms};
use composite::{CompositePipelines, CompositeUniforms};
use fused_wgsl::{
    FusedCompositeBgCache, FusedCompositePipelines, FusedCompositeUniforms, fxaa_shader_source,
};
use fxaa::{FxaaAttachments, FxaaUniforms};
use outline::{
    OutlineAttachments, OutlineOverlayPipelines, OutlineOverlayUniforms, OutlineScissorState,
};
use shaders::{BLOOM_F16_WGSL, BLOOM_WGSL, CompositeKey};
use ssao::{SsaoAttachments, SsaoPipelines, SsaoUniforms};
use ssao_bent::SsaoBentPipelines;
use vbgi::{VbgiAttachments, VbgiPipelines};

/// Maximum number of progressive half-resolution mip levels in [`EffectComposer`]'s HDR bloom chain.
pub const MAX_BLOOM_MIPS: usize = 5;

/// Color attachment format of [`EffectComposer`]'s `1×` selection silhouette mask (`R8Unorm`).
pub const OUTLINE_MASK_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

const HDR_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const AO_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;
const FXAA_INTERMEDIATE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

fn sanitize_samples(samples: u32) -> u32 {
    if samples >= 4 { 4 } else { 1 }
}

#[derive(Debug)]
struct PostAttachments {
    _dummy_ao_tex: wgpu::Texture,
    dummy_ao_view: wgpu::TextureView,
    _dummy_bloom_tex: wgpu::Texture,
    dummy_bloom_view: wgpu::TextureView,
    ssao: Option<SsaoAttachments>,
    vbgi: Option<VbgiAttachments>,
    bloom: Option<BloomAttachments>,
    fxaa: Option<FxaaAttachments>,
    outline: Option<OutlineAttachments>,
    composite_color_view: wgpu::TextureView,
    composite_bg: wgpu::BindGroup,
    composite_bg_alt: Option<(wgpu::TextureView, wgpu::BindGroup)>,
    fused_composite_bg: Option<FusedCompositeBgCache>,
    composite_bg_dirty: bool,
}

fn create_2d_attachment(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        label: Some(label),
        ..Default::default()
    });
    (tex, view)
}

#[cfg(any(
    test,
    feature = "postfx-extended",
    feature = "lens-flare",
    feature = "volumetric-fog"
))]
fn create_fullscreen_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    fs_entry: &str,
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
) -> wgpu::RenderPipeline {
    create_fullscreen_pipeline_cached(device, label, layout, shader, fs_entry, format, blend, None)
}

fn create_fullscreen_pipeline_cached(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    fs_entry: &str,
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
    cache: Option<&wgpu::PipelineCache>,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_fullscreen"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fs_entry),
            compilation_options: Default::default(),
            targets: &color_target(format, blend),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache,
    })
}

/// Multi-stage HDR post-processing pipeline owning an `Rgba16Float` + `Depth32Float` scene
/// [`OffscreenTarget`]: SSAO, dual-filter bloom, ACES / AgX / Reinhard tone mapping and FXAA into
/// any output target or swapchain view, plus the opt-in stages of [`PostProcessConfig`].
#[derive(Debug)]
pub struct EffectComposer {
    device: wgpu::Device,
    pipeline_cache: Option<wgpu::PipelineCache>,
    config: PostProcessConfig,
    hdr_target: OffscreenTarget,
    /// Size of the image the composer writes: [`Self::hdr_target`]'s, or larger while TAA
    /// upscales (`post/upscale.rs`).
    output_size: (u32, u32),
    /// Fraction of the output size the scene renders at while TAA upscales.
    render_scale: f32,
    targets_released: bool,
    linear_sampler: wgpu::Sampler,
    ssao_1x: OnceLock<SsaoPipelines>,
    ssao_msaa: OnceLock<SsaoPipelines>,
    ssao_bent_1x: OnceLock<SsaoBentPipelines>,
    ssao_bent_msaa: OnceLock<SsaoBentPipelines>,
    ssao_uniform_buf: wgpu::Buffer,
    vbgi_1x: OnceLock<VbgiPipelines>,
    vbgi_msaa: OnceLock<VbgiPipelines>,
    bloom_bgl: wgpu::BindGroupLayout,
    bloom_prefilter_pipeline: wgpu::RenderPipeline,
    bloom_downsample_pipeline: wgpu::RenderPipeline,
    bloom_upsample_pipeline: wgpu::RenderPipeline,
    /// Prefilter of a pyramid that starts below half its source, compiled on first use.
    bloom_wide_prefilter_pipeline: OnceLock<wgpu::RenderPipeline>,
    bloom_down_ubos: [wgpu::Buffer; MAX_BLOOM_MIPS],
    bloom_up_ubos: [wgpu::Buffer; MAX_BLOOM_MIPS],
    composite_1x: Option<CompositePipelines>,
    composite_msaa: Option<CompositePipelines>,
    composite_uniform_buf: wgpu::Buffer,
    fused_composite_1x: Option<FusedCompositePipelines>,
    fused_composite_msaa: Option<FusedCompositePipelines>,
    fused_composite_uniform_buf: wgpu::Buffer,
    fxaa_shader: wgpu::ShaderModule,
    fxaa_bgl: wgpu::BindGroupLayout,
    fxaa_pl: wgpu::PipelineLayout,
    fxaa_pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    fxaa_uniform_buf: wgpu::Buffer,
    outline_mask_pipeline: OnceLock<OutlineMaskPipeline>,
    outline_1x: Option<OutlineOverlayPipelines>,
    outline_msaa: Option<OutlineOverlayPipelines>,
    outline_uniform_buf: wgpu::Buffer,
    outline_scissor: OutlineScissorState,
    attachments: PostAttachments,
    lazy: chain::LazyStages,
    pass_timer: Option<crate::timing::PassTimer>,
}

impl EffectComposer {
    /// Allocates an [`EffectComposer`] with [`PostProcessConfig::default()`] and an HDR scene
    /// target of `(width, height)` with `samples` (`1` or `4`).
    pub fn new(device: &wgpu::Device, width: u32, height: u32, samples: u32) -> Self {
        Self::with_config(device, width, height, samples, PostProcessConfig::default())
    }

    /// Allocates an [`EffectComposer`] with [`DEFAULT_SAMPLES`] (`4×` MSAA) and default config.
    pub fn default_hdr(device: &wgpu::Device, width: u32, height: u32) -> Self {
        Self::new(device, width, height, DEFAULT_SAMPLES)
    }

    /// Allocates an [`EffectComposer`] with explicit `(width, height, samples, config)`.
    pub fn with_config(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        samples: u32,
        config: PostProcessConfig,
    ) -> Self {
        Self::with_config_and_cache(device, width, height, samples, config, None)
    }

    /// Allocates an [`EffectComposer`] with explicit `(width, height, samples, config)`,
    /// forwarding an optional driver [`wgpu::PipelineCache`] to all eager and lazily compiled
    /// post-processing pipelines.
    pub fn with_config_and_cache(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        samples: u32,
        config: PostProcessConfig,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        let samples = sanitize_samples(samples);
        let hdr_format = if config.hdr_compact {
            TargetFormats::hdr_compact(device.features(), samples).color
        } else {
            HDR_COLOR_FORMAT
        };
        let hdr_formats = TargetFormats {
            color: hdr_format,
            depth: DEPTH_FORMAT,
            samples,
            foveated: false,
        };
        let output_size = (width.max(1), height.max(1));
        let (hdr_w, hdr_h) = Self::initial_hdr_size(output_size, &config);
        let hdr_target = OffscreenTarget::new(device, hdr_w, hdr_h, hdr_formats);

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("relic-post-linear-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let ssao_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-ssao-ub"),
            contents: bytemuck::bytes_of(&SsaoUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let bloom_wgsl = if crate::context::supports_shader_f16(device) {
            BLOOM_F16_WGSL
        } else {
            BLOOM_WGSL
        };
        let bloom_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-bloom-shader"),
            source: wgpu::ShaderSource::Wgsl(bloom_wgsl.into()),
        });
        let bloom_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-bloom-bgl"),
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
        let bloom_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-bloom-pl"),
            bind_group_layouts: &[Some(&bloom_bgl)],
            immediate_size: 0,
        });
        let bloom_prefilter_pipeline = create_fullscreen_pipeline_cached(
            device,
            "relic-bloom-prefilter-pipeline",
            &bloom_pl,
            &bloom_shader,
            "fs_bloom_prefilter",
            hdr_format,
            None,
            cache,
        );
        let bloom_downsample_pipeline = create_fullscreen_pipeline_cached(
            device,
            "relic-bloom-downsample-pipeline",
            &bloom_pl,
            &bloom_shader,
            "fs_bloom_downsample",
            hdr_format,
            None,
            cache,
        );
        let additive_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let bloom_upsample_pipeline = create_fullscreen_pipeline_cached(
            device,
            "relic-bloom-upsample-pipeline",
            &bloom_pl,
            &bloom_shader,
            "fs_bloom_upsample",
            hdr_format,
            Some(additive_blend),
            cache,
        );

        let bloom_down_ubos = std::array::from_fn(|i| {
            let label = format!("relic-bloom-down-ub-{i}");
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&label),
                contents: bytemuck::bytes_of(&BloomPassUniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });
        let bloom_up_ubos = std::array::from_fn(|i| {
            let label = format!("relic-bloom-up-ub-{i}");
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&label),
                contents: bytemuck::bytes_of(&BloomPassUniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });

        let composite_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-composite-ub"),
            contents: bytemuck::bytes_of(&CompositeUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let fused_composite_uniform_buf =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-fused-composite-ub"),
                contents: bytemuck::bytes_of(&FusedCompositeUniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let multisampled = hdr_target.samples() > 1;
        let initial_comp_key = CompositeKey::predicted(&config, false, false, false);
        let warm_ldr = config.fxaa_active() || config.smaa_active() || config.upscale.active();
        let (composite_1x, composite_msaa) = if multisampled {
            let mut comp = CompositePipelines::new_with_cache(device, true, cache);
            if warm_ldr {
                let _ = comp.pipeline_for(device, FXAA_INTERMEDIATE_FORMAT, initial_comp_key);
            }
            (None, Some(comp))
        } else {
            let mut comp = CompositePipelines::new_with_cache(device, false, cache);
            if warm_ldr {
                let _ = comp.pipeline_for(device, FXAA_INTERMEDIATE_FORMAT, initial_comp_key);
            }
            (Some(comp), None)
        };
        let initial_composite_bgl = if multisampled {
            &composite_msaa
                .as_ref()
                .unwrap_or_else(|| unreachable!())
                .bgl
        } else {
            &composite_1x.as_ref().unwrap_or_else(|| unreachable!()).bgl
        };

        let fxaa_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-fxaa-shader"),
            source: wgpu::ShaderSource::Wgsl(fxaa_shader_source(true).into()),
        });
        let fxaa_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-fxaa-bgl"),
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
        let fxaa_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-fxaa-pl"),
            bind_group_layouts: &[Some(&fxaa_bgl)],
            immediate_size: 0,
        });
        let fxaa_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-fxaa-ub"),
            contents: bytemuck::bytes_of(&FxaaUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let mut fxaa_pipelines = HashMap::new();
        fxaa_pipelines.insert(
            FXAA_INTERMEDIATE_FORMAT,
            create_fullscreen_pipeline_cached(
                device,
                "relic-fxaa-pipeline",
                &fxaa_pl,
                &fxaa_shader,
                "fs_fxaa",
                FXAA_INTERMEDIATE_FORMAT,
                None,
                cache,
            ),
        );

        let outline_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-outline-overlay-ub"),
            contents: bytemuck::bytes_of(&OutlineOverlayUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let (dummy_ao_tex, dummy_ao_view) =
            create_2d_attachment(device, "relic-post-dummy-ao", 1, 1, AO_COLOR_FORMAT);
        let (dummy_bloom_tex, dummy_bloom_view) =
            create_2d_attachment(device, "relic-post-dummy-bloom", 1, 1, hdr_format);
        let hdr_depth = hdr_target.depth_view().unwrap_or_else(|| unreachable!());
        let composite_color_view = hdr_target.resolve_view().clone();
        let composite_bg = Self::build_composite_bg(
            device,
            initial_composite_bgl,
            &composite_uniform_buf,
            &linear_sampler,
            &composite_color_view,
            &dummy_ao_view,
            &dummy_bloom_view,
            &dummy_ao_view,
            hdr_depth,
        );
        let attachments = PostAttachments {
            _dummy_ao_tex: dummy_ao_tex,
            dummy_ao_view,
            _dummy_bloom_tex: dummy_bloom_tex,
            dummy_bloom_view,
            ssao: None,
            vbgi: None,
            bloom: None,
            fxaa: None,
            outline: None,
            composite_color_view,
            composite_bg,
            composite_bg_alt: None,
            fused_composite_bg: None,
            composite_bg_dirty: false,
        };

        Self {
            device: device.clone(),
            pipeline_cache: cache.cloned(),
            config,
            output_size,
            render_scale: 1.0,
            hdr_target,
            targets_released: false,
            linear_sampler,
            ssao_1x: OnceLock::new(),
            ssao_msaa: OnceLock::new(),
            ssao_bent_1x: OnceLock::new(),
            ssao_bent_msaa: OnceLock::new(),
            ssao_uniform_buf,
            vbgi_1x: OnceLock::new(),
            vbgi_msaa: OnceLock::new(),
            bloom_bgl,
            bloom_prefilter_pipeline,
            bloom_downsample_pipeline,
            bloom_upsample_pipeline,
            bloom_wide_prefilter_pipeline: OnceLock::new(),
            bloom_down_ubos,
            bloom_up_ubos,
            composite_1x,
            composite_msaa,
            composite_uniform_buf,
            fused_composite_1x: None,
            fused_composite_msaa: None,
            fused_composite_uniform_buf,
            fxaa_shader,
            fxaa_bgl,
            fxaa_pl,
            fxaa_pipelines,
            fxaa_uniform_buf,
            outline_mask_pipeline: OnceLock::new(),
            outline_1x: None,
            outline_msaa: None,
            outline_uniform_buf,
            outline_scissor: OutlineScissorState::FullTarget,
            attachments,
            lazy: chain::LazyStages::default(),
            pass_timer: None,
        }
    }

    fn build_composite_bg(
        device: &wgpu::Device,
        composite_bgl: &wgpu::BindGroupLayout,
        composite_uniform_buf: &wgpu::Buffer,
        linear_sampler: &wgpu::Sampler,
        hdr_view: &wgpu::TextureView,
        ao_view: &wgpu::TextureView,
        bloom_view: &wgpu::TextureView,
        ao_depth_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-composite-bg"),
            layout: composite_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: composite_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(ao_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(bloom_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(ao_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(depth_view),
                },
            ],
        })
    }

    /// Attaches an optional driver [`wgpu::PipelineCache`] forwarded to future post-processing
    /// pipeline compilations on this composer.
    #[inline]
    #[must_use]
    pub fn with_pipeline_cache(mut self, cache: Option<&wgpu::PipelineCache>) -> Self {
        self.set_pipeline_cache(cache);
        self
    }

    /// Updates or clears (`None`) the driver [`wgpu::PipelineCache`] forwarded to future
    /// post-processing pipeline compilations on this composer.
    pub fn set_pipeline_cache(&mut self, cache: Option<&wgpu::PipelineCache>) {
        self.pipeline_cache = cache.cloned();
        if let Some(comp) = &mut self.composite_1x {
            comp.set_cache(cache);
        }
        if let Some(comp) = &mut self.composite_msaa {
            comp.set_cache(cache);
        }
        if let Some(comp) = &mut self.fused_composite_1x {
            comp.set_cache(cache);
        }
        if let Some(comp) = &mut self.fused_composite_msaa {
            comp.set_cache(cache);
        }
        if let Some(outline) = &mut self.outline_1x {
            outline.set_cache(cache);
        }
        if let Some(outline) = &mut self.outline_msaa {
            outline.set_cache(cache);
        }
    }

    /// Optional driver [`wgpu::PipelineCache`] attached to this composer.
    #[inline]
    pub fn pipeline_cache(&self) -> Option<&wgpu::PipelineCache> {
        self.pipeline_cache.as_ref()
    }

    fn active_composite_pipelines_mut(&mut self, device: &wgpu::Device) -> &mut CompositePipelines {
        let cache = self.pipeline_cache.as_ref();
        if self.hdr_target.samples() > 1 {
            self.composite_msaa
                .get_or_insert_with(|| CompositePipelines::new_with_cache(device, true, cache))
        } else {
            self.composite_1x
                .get_or_insert_with(|| CompositePipelines::new_with_cache(device, false, cache))
        }
    }

    fn ensure_composite_bg(&mut self, device: &wgpu::Device) {
        let cur_color = self.scene_color_view().clone();
        let dirty = self.attachments.composite_bg_dirty;
        if !dirty {
            if self.attachments.composite_color_view == cur_color {
                return;
            }
            if let Some((alt_v, alt_bg)) = self.attachments.composite_bg_alt.take()
                && alt_v == cur_color
            {
                let old_v = std::mem::replace(&mut self.attachments.composite_color_view, alt_v);
                let old_bg = std::mem::replace(&mut self.attachments.composite_bg, alt_bg);
                self.attachments.composite_bg_alt = Some((old_v, old_bg));
                return;
            }
        } else {
            self.attachments.composite_bg_alt = None;
            self.attachments.fused_composite_bg = None;
        }
        let multisampled = self.hdr_target.samples() > 1;
        let cache = self.pipeline_cache.as_ref();
        if multisampled && self.composite_msaa.is_none() {
            self.composite_msaa = Some(CompositePipelines::new_with_cache(device, true, cache));
        } else if !multisampled && self.composite_1x.is_none() {
            self.composite_1x = Some(CompositePipelines::new_with_cache(device, false, cache));
        }
        let composite_bgl = if multisampled {
            &self
                .composite_msaa
                .as_ref()
                .unwrap_or_else(|| unreachable!())
                .bgl
        } else {
            &self
                .composite_1x
                .as_ref()
                .unwrap_or_else(|| unreachable!())
                .bgl
        };
        let (ao_view, ao_depth_view) = if let Some(v) = &self.attachments.vbgi {
            (&v.gi_view, &v.norm_view)
        } else if let Some(s) = &self.attachments.ssao {
            (&s.ao_blur_view, &s.ao_raw_view)
        } else {
            (
                &self.attachments.dummy_ao_view,
                &self.attachments.dummy_ao_view,
            )
        };
        let bloom_view = self
            .attachments
            .bloom
            .as_ref()
            .and_then(|b| b.bloom_mips.first())
            .map_or(&self.attachments.dummy_bloom_view, |m| &m.view);
        let hdr_depth = self
            .hdr_target
            .depth_view()
            .unwrap_or_else(|| unreachable!());
        let bg = Self::build_composite_bg(
            device,
            composite_bgl,
            &self.composite_uniform_buf,
            &self.linear_sampler,
            &cur_color,
            ao_view,
            bloom_view,
            ao_depth_view,
            hdr_depth,
        );
        if dirty {
            self.attachments.composite_color_view = cur_color;
            self.attachments.composite_bg = bg;
            self.attachments.composite_bg_dirty = false;
        } else {
            let old_v = std::mem::replace(&mut self.attachments.composite_color_view, cur_color);
            let old_bg = std::mem::replace(&mut self.attachments.composite_bg, bg);
            self.attachments.composite_bg_alt = Some((old_v, old_bg));
        }
    }

    /// HDR color read by bloom and the composite: the lazy HDR chain's output when a stage ran,
    /// otherwise the resolved scene target.
    fn scene_color_view(&self) -> &wgpu::TextureView {
        self.lazy
            .tail
            .as_ref()
            .unwrap_or_else(|| self.hdr_target.resolve_view())
    }

    fn invalidate_attachments(&mut self, device: &wgpu::Device) {
        self.lazy.invalidate();
        self.attachments.ssao = None;
        self.attachments.vbgi = None;
        self.attachments.bloom = None;
        self.attachments.fxaa = None;
        self.attachments.outline = None;
        self.attachments.composite_bg_dirty = true;
        self.ensure_composite_bg(device);
    }

    /// Releases any allocated selection-outline mask + depth textures when no outlined nodes are
    /// active.
    pub fn release_outline_attachments(&mut self) {
        self.attachments.outline = None;
    }

    /// Rebuilds the HDR scene target with `samples` (`1` or `4`) and returns the updated composer.
    #[must_use]
    pub fn with_samples(mut self, device: &wgpu::Device, samples: u32) -> Self {
        self.set_samples(device, samples);
        self
    }

    /// Updates the MSAA sample count (`1` or `4`) of [`Self::hdr_target`], reallocating attachments
    /// only when the sanitized sample count changes. Returns `true` if reallocated.
    pub fn set_samples(&mut self, device: &wgpu::Device, samples: u32) -> bool {
        let s = sanitize_samples(samples);
        if self.hdr_target.samples() == s {
            return false;
        }
        let formats = TargetFormats {
            samples: s,
            ..self.hdr_target.formats()
        };
        self.hdr_target = OffscreenTarget::new(
            device,
            self.hdr_target.width(),
            self.hdr_target.height(),
            formats,
        );
        self.invalidate_attachments(device);
        self.targets_released = false;
        true
    }

    /// Width of the internal HDR scene target in pixels.
    #[inline]
    pub fn width(&self) -> u32 {
        self.hdr_target.width()
    }

    /// Height of the internal HDR scene target in pixels.
    #[inline]
    pub fn height(&self) -> u32 {
        self.hdr_target.height()
    }

    /// MSAA sample count (`1` or `4`) of the internal HDR scene target.
    #[inline]
    pub fn samples(&self) -> u32 {
        self.hdr_target.samples()
    }

    /// The `Rgba16Float` + `Depth32Float` [`OffscreenTarget`] into which the 3D scene should render
    /// before calling [`Self::encode_post`].
    #[inline]
    pub fn hdr_target(&self) -> &OffscreenTarget {
        &self.hdr_target
    }

    /// [`TargetFormats`] (`Rgba16Float` or opt-in `Rg11b10Ufloat`, `Depth32Float`, `samples`) that
    /// 3D passes must be compiled against when drawing into [`Self::hdr_target`].
    #[inline]
    pub fn hdr_formats(&self) -> TargetFormats {
        self.hdr_target.formats()
    }

    /// Active HDR color texture format (`Rg11b10Ufloat` when [`PostProcessConfig::hdr_compact`] is
    /// enabled on a supported device, or `Rgba16Float` otherwise).
    #[inline]
    pub fn hdr_format(&self) -> wgpu::TextureFormat {
        self.hdr_target.formats().color
    }

    /// Active [`PostProcessConfig`].
    #[inline]
    pub fn config(&self) -> &PostProcessConfig {
        &self.config
    }

    /// Mutable reference to the active [`PostProcessConfig`].
    #[inline]
    pub fn config_mut(&mut self) -> &mut PostProcessConfig {
        &mut self.config
    }

    /// Replaces the active [`PostProcessConfig`], immediately freeing any optional GPU attachments
    /// whose stage is now disabled.
    pub fn set_config(&mut self, config: PostProcessConfig) {
        self.config = config;
        if !config.ssao.ssao_only_active() && self.attachments.ssao.take().is_some() {
            self.attachments.composite_bg_dirty = true;
        }
        if !config.ssao.vbgi_active() && self.attachments.vbgi.take().is_some() {
            self.attachments.composite_bg_dirty = true;
        }
        #[cfg(feature = "lens-flare")]
        let keep_bloom_pyramid =
            (config.bloom.enabled && config.bloom.intensity > 0.0) || config.lens_flare_active();
        #[cfg(not(feature = "lens-flare"))]
        let keep_bloom_pyramid = config.bloom.enabled && config.bloom.intensity > 0.0;
        if !keep_bloom_pyramid && self.attachments.bloom.take().is_some() {
            self.attachments.composite_bg_dirty = true;
        }
        #[cfg(feature = "postfx-cinematic")]
        let keep_ldr = config.fxaa_active()
            || config.smaa_active()
            || config.cinematic_active()
            || config.upscale.active();
        #[cfg(not(feature = "postfx-cinematic"))]
        let keep_ldr = config.fxaa_active() || config.smaa_active() || config.upscale.active();
        if !keep_ldr {
            self.attachments.fxaa = None;
        }
        if !(config.outline.enabled && config.outline.thickness_px > 0.0) {
            self.attachments.outline = None;
        }
        self.release_disabled_lazy_stages();
        self.sync_render_scale_on_config_change();
    }

    /// Resizes for an output of `(width, height)` (clamped to `>= 1`) and invalidates cached
    /// optional post-processing attachments in place when a size changes; returns `true` if it
    /// reallocated. The same as [`Self::ensure_output_size`]: while TAA upscales, the HDR target
    /// is the output scaled by [`Self::render_scale`].
    pub fn ensure_size(&mut self, device: &wgpu::Device, width: u32, height: u32) -> bool {
        self.ensure_output_size(device, width, height)
    }

    /// Releases screen-sized HDR, SSAO, Bloom, FXAA, outline, and opt-in stage textures down to a
    /// minimal `1 × 1` placeholder while keeping all compiled [`wgpu::RenderPipeline`]s, shader
    /// modules, layouts, samplers, and uniform buffers warm for zero-stall resizing on the next
    /// [`Self::ensure_size`].
    pub fn release_targets(&mut self) {
        let device = self.device.clone();
        self.hdr_target.ensure_size(&device, 1, 1);
        self.output_size = (1, 1);
        self.invalidate_attachments(&device);
        self.targets_released = true;
    }

    /// Returns `true` when screen-sized post-processing attachments are resident (i.e. not
    /// currently shrunk by [`Self::release_targets`]).
    #[inline]
    pub fn has_active_targets(&self) -> bool {
        !self.targets_released
    }

    /// Begins the HDR scene render pass on [`Self::hdr_target`], clearing color to `clear` and
    /// depth to `1.0`.
    #[inline]
    pub fn begin_hdr<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
        clear: wgpu::Color,
    ) -> wgpu::RenderPass<'e> {
        self.hdr_target.begin(encoder, clear)
    }

    /// `1×` [`OUTLINE_MASK_FORMAT`] (`R8Unorm`) selection silhouette mask view populated via
    /// [`Self::begin_outline_mask`], or `None` when outline attachments have not been prepared.
    #[inline]
    pub fn outline_mask_view(&self) -> Option<&wgpu::TextureView> {
        self.attachments
            .outline
            .as_ref()
            .map(|o| &o.outline_mask_view)
    }

    /// `1×` `Depth32Float` depth view paired with [`Self::outline_mask_view`] for visible vs
    /// occluded silhouette outline testing, or `None` when outline attachments have not been
    /// prepared.
    #[inline]
    pub fn outline_depth_view(&self) -> Option<&wgpu::TextureView> {
        self.attachments
            .outline
            .as_ref()
            .map(|o| &o.outline_depth_view)
    }

    /// Lazily compiled [`OutlineMaskPipeline`] ready to stamp instanced or skinned meshes inside
    /// [`Self::begin_outline_mask`].
    #[inline]
    pub fn outline_pipeline(&self, device: &wgpu::Device) -> &OutlineMaskPipeline {
        self.outline_mask_pipeline
            .get_or_init(|| OutlineMaskPipeline::with_cache(device, self.pipeline_cache.as_ref()))
    }

    /// Begins the `1×` silhouette mask render pass, clearing `.r` to `0.0` and mask depth to `1.0`.
    ///
    /// Call [`Self::prepare_outline_mask`] first; returns `None` if outline attachments are not
    /// currently allocated.
    pub fn begin_outline_mask<'e>(
        &'e self,
        encoder: &'e mut wgpu::CommandEncoder,
    ) -> Option<wgpu::RenderPass<'e>> {
        let outline = self.attachments.outline.as_ref()?;
        Some(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-outline-mask-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &outline.outline_mask_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &outline.outline_depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: self.timestamps("outline mask"),
            occlusion_query_set: None,
            multiview_mask: None,
        }))
    }

    /// Executes all enabled post-processing stages from [`Self::hdr_target`] into `output`: SSAO +
    /// bilateral blur, the opt-in HDR chain (contact shadows → screen-space reflections → depth
    /// of field), dual-filter HDR bloom, the tone-mapping composite, and FXAA 3.11 or SMAA.
    pub fn encode_post(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &Camera,
        output: &OffscreenTarget,
    ) {
        self.encode_post_to_view_inner(
            device,
            queue,
            encoder,
            None,
            camera,
            output.resolve_view(),
            output.formats().color,
            output.width(),
            output.height(),
        );
    }

    /// Like [`Self::encode_post`], batching per-frame post-FX uniform uploads through `belt`.
    pub(crate) fn encode_post_with_belt(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        belt: &mut crate::upload::StagingBelt,
        camera: &Camera,
        output: &OffscreenTarget,
    ) {
        self.encode_post_to_view_inner(
            device,
            queue,
            encoder,
            Some(belt),
            camera,
            output.resolve_view(),
            output.formats().color,
            output.width(),
            output.height(),
        );
    }

    /// Executes all enabled post-processing stages from [`Self::hdr_target`] into an arbitrary
    /// `1×` destination `dst_view` (`dst_format`, `width × height`).
    pub fn encode_post_to_view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &Camera,
        dst_view: &wgpu::TextureView,
        dst_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) {
        self.encode_post_to_view_inner(
            device, queue, encoder, None, camera, dst_view, dst_format, width, height,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "post-FX pipeline forwards device, queue, encoder, optional staging belt, camera, and target view/format/dimensions"
    )]
    pub(crate) fn encode_post_to_view_inner(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        mut belt: Option<&mut crate::upload::StagingBelt>,
        camera: &Camera,
        dst_view: &wgpu::TextureView,
        dst_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) {
        let _ = (width, height);
        let hdr_w = self.hdr_target.width().max(1) as f32;
        let hdr_h = self.hdr_target.height().max(1) as f32;

        let run_vbgi = self.config.ssao.vbgi_active();
        let run_classic_ssao = self.config.ssao.ssao_only_active();
        let run_ssao = run_vbgi || run_classic_ssao;
        let run_bloom = self.config.bloom.enabled && self.config.bloom.intensity > 0.0;
        #[cfg(feature = "lens-flare")]
        let run_lens_flare = self.config.lens_flare_active();
        #[cfg(not(feature = "lens-flare"))]
        let run_lens_flare = false;
        let need_bloom_pyramid = run_bloom || run_lens_flare;
        let run_smaa = self.config.smaa_active();
        let run_fxaa = self.config.fxaa_active();
        #[cfg(feature = "postfx-cinematic")]
        let run_cinematic = self.config.cinematic_active();
        #[cfg(not(feature = "postfx-cinematic"))]
        let run_cinematic = false;
        // FXAA, SMAA, Cinematic, and Spatial Upscale/RCAS all read a tone-mapped LDR intermediate.
        let run_outline = self.config.outline.enabled
            && self.config.outline.thickness_px > 0.0
            && self.attachments.outline.is_some();

        // Lazily allocate enabled optional stages and release disabled ones immediately.
        if run_vbgi {
            self.ensure_vbgi_attachments(device);
        } else if run_classic_ssao {
            self.ensure_ssao_attachments(device);
        } else {
            if self.attachments.ssao.take().is_some() {
                self.attachments.composite_bg_dirty = true;
            }
            if self.attachments.vbgi.take().is_some() {
                self.attachments.composite_bg_dirty = true;
            }
        }
        self.prepare_hdr_chain(device, queue, camera, run_ssao);
        if need_bloom_pyramid {
            self.ensure_bloom_attachments(device);
        } else if self.attachments.bloom.take().is_some() {
            self.attachments.composite_bg_dirty = true;
        }
        let run_spatial_upscale = self.spatial_upscale_active();
        let run_ldr = run_fxaa || run_smaa || run_cinematic || run_spatial_upscale;
        let write_aa_luma = run_fxaa || run_smaa;
        let ldr_replaced = if run_ldr {
            self.ensure_fxaa_attachments(device)
        } else {
            self.attachments.fxaa = None;
            false
        };
        let aa_dst_format = if run_cinematic || run_spatial_upscale {
            FXAA_INTERMEDIATE_FORMAT
        } else {
            dst_format
        };
        #[cfg(feature = "postfx-cinematic")]
        self.prepare_cinematic(device, run_fxaa || run_smaa);
        let upscale_needs_intermediate = run_fxaa || run_smaa || run_cinematic;
        self.prepare_spatial_upscale(device, run_spatial_upscale, upscale_needs_intermediate);
        self.prepare_smaa(device, aa_dst_format, ldr_replaced);
        if !(self.config.outline.enabled && self.config.outline.thickness_px > 0.0) {
            self.attachments.outline = None;
        }
        self.ensure_composite_bg(device);

        // Stage 1: Classic SSAO or Visibility-Bitmask SSGI (VBGI) + separable bilateral blur.
        if run_vbgi {
            self.encode_vbgi(
                device,
                queue,
                encoder,
                belt.as_deref_mut(),
                camera,
                hdr_w,
                hdr_h,
            );
        } else if run_classic_ssao {
            self.encode_ssao(
                device,
                queue,
                encoder,
                belt.as_deref_mut(),
                camera,
                hdr_w,
                hdr_h,
            );
        }

        // Lazy HDR chain: contact shadows, screen-space reflections, depth of field.
        self.encode_hdr_chain(device, queue, encoder, belt.as_deref_mut(), camera);

        // Stage 2: Dual-Kawase HDR bloom mip pyramid + optional screen-space lens flare
        // (`post/bloom.rs`, `post/lens_flare.rs`).
        let upsample_weight = self.config.bloom.radius.clamp(0.05, 1.5);
        let (_last_upsample_weight, bloom_gain) = self
            .attachments
            .bloom
            .as_ref()
            .map_or((upsample_weight, 1.0), |b| {
                bloom::skipped_level_weights(upsample_weight, b.skipped)
            });
        let fuse_bloom = self.can_fuse_bloom_composite(run_bloom, run_lens_flare);
        if run_bloom {
            let threshold = self.config.bloom.threshold;
            let knee = self.config.bloom.knee;
            self.encode_bloom_downsample(
                queue,
                encoder,
                belt.as_deref_mut(),
                threshold,
                knee,
                MAX_BLOOM_MIPS,
            );
            #[cfg(feature = "lens-flare")]
            if run_lens_flare {
                let wrote_mip2 = self
                    .attachments
                    .bloom
                    .as_ref()
                    .is_some_and(|b| b.bloom_mips.len() >= 3);
                let up_factor = if wrote_mip2 {
                    upsample_weight * _last_upsample_weight
                } else {
                    1.0
                };
                let bloom_eff =
                    (self.config.bloom.intensity.max(0.0) * bloom_gain * up_factor).max(1e-4);
                let extra_threshold =
                    (self.config.lens_flare.threshold - self.config.bloom.threshold).max(0.0);
                let _ = self.encode_lens_flare(
                    device,
                    queue,
                    encoder,
                    belt.as_deref_mut(),
                    1.0 / bloom_eff,
                    extra_threshold,
                    true,
                );
            }
            if fuse_bloom {
                self.encode_bloom_upsample_fused(encoder);
            } else {
                self.encode_bloom_upsample(encoder);
            }
        } else {
            #[cfg(feature = "lens-flare")]
            if run_lens_flare {
                let threshold = self.config.lens_flare.threshold;
                self.encode_bloom_downsample(
                    queue,
                    encoder,
                    belt.as_deref_mut(),
                    threshold,
                    0.25,
                    2,
                );
                let wrote_mip2 = self.encode_lens_flare(
                    device,
                    queue,
                    encoder,
                    belt.as_deref_mut(),
                    1.0 / (upsample_weight * _last_upsample_weight).max(1e-4),
                    0.0,
                    false,
                );
                if wrote_mip2 {
                    self.encode_bloom_upsample_from_level2_replace(encoder);
                }
            }
        }

        // Stage 3: HDR + AO + Bloom/Lens-Flare composite + display Tone Mapping.
        let composite_dst_format = if run_ldr {
            FXAA_INTERMEDIATE_FORMAT
        } else {
            dst_format
        };
        let composite_bloom = run_bloom
            || (run_lens_flare
                && self
                    .attachments
                    .bloom
                    .as_ref()
                    .is_some_and(|b| b.bloom_mips.len() >= 2));
        let apply_ao = run_ssao && !self.lazy.ao_folded;
        let bilateral_ao = apply_ao && self.config.ssao.is_downsampled();
        let mut comp_u =
            CompositeUniforms::new(&self.config, apply_ao, composite_bloom, write_aa_luma);
        if run_bloom {
            comp_u = comp_u.with_bloom_gain(bloom_gain);
        } else {
            #[cfg(feature = "lens-flare")]
            if composite_bloom {
                comp_u = comp_u.with_bloom_intensity(1.0);
            }
        }
        let comp_u = comp_u.with_bilateral_ao(
            bilateral_ao,
            camera.proj_matrix().inverse(),
            self.config.ssao.radius,
            hdr_w,
            hdr_h,
        );
        let comp_key = CompositeKey::new(&self.config, apply_ao, composite_bloom, write_aa_luma);
        let stage3_view = if run_ldr && let Some(fxaa_att) = &self.attachments.fxaa {
            fxaa_att.fxaa_ldr_view.clone()
        } else {
            dst_view.clone()
        };
        self.encode_stage3_composite(
            device,
            queue,
            encoder,
            belt.as_deref_mut(),
            comp_u,
            comp_key,
            fuse_bloom,
            _last_upsample_weight,
            &stage3_view,
            composite_dst_format,
        );

        // Stage 4: FXAA 3.11 perceptual-luma anti-aliasing pass into `dst_view` (or the cinematic
        // / spatial-upscale intermediate when a downstream LDR pass follows).
        let (ldr_w_u32, ldr_h_u32) = self.scene_color_size();
        let (ldr_w, ldr_h) = (ldr_w_u32.max(1) as f32, ldr_h_u32.max(1) as f32);
        if run_fxaa {
            self.ensure_fxaa_pipeline(device, aa_dst_format);
            let fxaa_u = FxaaUniforms {
                texel_size: [1.0 / ldr_w, 1.0 / ldr_h, ldr_w, ldr_h],
            };
            crate::upload::write_buffer_maybe_belt(
                queue,
                encoder,
                belt.as_deref_mut(),
                &self.fxaa_uniform_buf,
                0,
                bytemuck::bytes_of(&fxaa_u),
            );
        }
        let aa_dst_view = {
            #[cfg(feature = "postfx-cinematic")]
            {
                if run_cinematic {
                    self.cinematic_aa_target_view().unwrap_or(dst_view)
                } else if run_spatial_upscale {
                    self.spatial_upscale_intermediate_view().unwrap_or(dst_view)
                } else {
                    dst_view
                }
            }
            #[cfg(not(feature = "postfx-cinematic"))]
            {
                if run_spatial_upscale {
                    self.spatial_upscale_intermediate_view().unwrap_or(dst_view)
                } else {
                    dst_view
                }
            }
        };
        if run_fxaa {
            self.encode_fxaa_pass(encoder, aa_dst_view, aa_dst_format);
        }

        if run_smaa {
            self.encode_smaa(
                queue,
                encoder,
                belt.as_deref_mut(),
                aa_dst_view,
                aa_dst_format,
            );
        }

        #[cfg(feature = "postfx-cinematic")]
        if run_cinematic {
            let (cin_dst_view, cin_dst_format) = if run_spatial_upscale {
                let v = self
                    .spatial_upscale_intermediate_view()
                    .cloned()
                    .unwrap_or_else(|| dst_view.clone());
                (v, FXAA_INTERMEDIATE_FORMAT)
            } else {
                (dst_view.clone(), dst_format)
            };
            self.encode_cinematic(
                device,
                queue,
                encoder,
                belt.as_deref_mut(),
                camera,
                run_fxaa || run_smaa,
                &cin_dst_view,
                cin_dst_format,
            );
        }

        if run_spatial_upscale {
            self.encode_spatial_upscale(
                device,
                queue,
                encoder,
                belt.as_deref_mut(),
                upscale_needs_intermediate,
                dst_view,
                dst_format,
            );
        }

        // Stage 5: Optional anti-aliased multi-pixel ring/SDF selection outline composite.
        if run_outline {
            self.encode_outline_overlay(
                device, queue, encoder, belt, dst_view, dst_format, width, height,
            );
        }
        self.outline_scissor = OutlineScissorState::FullTarget;
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::FRAC_PI_4;

    use glam::{Quat, Vec3};
    use relic_core::{OrthographicCamera, PerspectiveCamera};

    use super::*;
    #[cfg(feature = "skinned")]
    use crate::GpuSkinVertex;
    use crate::{
        GpuContext, InstanceData, InstancedMeshPass, Lighting, SceneLighting, ShadowAtlas,
    };

    #[test]
    fn post_process_gpu_uniform_layouts_are_16_byte_aligned_and_configs_build() {
        assert_eq!(std::mem::size_of::<SsaoUniforms>(), 336);
        assert_eq!(std::mem::size_of::<SsaoUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<BloomPassUniforms>(), 32);
        assert_eq!(std::mem::size_of::<BloomPassUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<FxaaUniforms>(), 16);
        assert_eq!(std::mem::size_of::<FxaaUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<OutlineOverlayUniforms>(), 32);
        assert_eq!(std::mem::size_of::<OutlineOverlayUniforms>() % 16, 0);
        assert!(std::mem::size_of::<OutlineOverlayUniforms>() <= 16_384);

        let expected_gold = relic_core::color::srgb_to_linear([0.96, 0.78, 0.36]);
        let default_outline = OutlineConfig::default();
        assert!(!default_outline.enabled);
        for (got, want) in default_outline.color.into_iter().zip(expected_gold) {
            assert!((got - want).abs() < 1e-5);
        }
        assert!(OutlineConfig::gold(3.0).enabled);

        let cfg = PostProcessConfig::default()
            .with_ssao(
                SsaoConfig::default()
                    .with_radius(0.75)
                    .with_bias(0.03)
                    .with_intensity(1.5),
            )
            .with_bloom(
                BloomConfig::default()
                    .with_threshold(1.1)
                    .with_knee(0.4)
                    .with_intensity(0.55)
                    .with_radius(0.9),
            )
            .with_tone_mapping(ToneMapping::AgX)
            .with_exposure(1.25)
            .with_fxaa(false);
        assert_eq!(cfg.tone_mapping, ToneMapping::AgX);
        assert!((cfg.exposure - 1.25).abs() < 1e-6);
        assert!(!cfg.fxaa);
        assert!((cfg.ssao.radius - 0.75).abs() < 1e-6);
        assert!((cfg.bloom.intensity - 0.55).abs() < 1e-6);

        let stripped = cfg.without_ssao().without_bloom().without_fxaa();
        assert!(!stripped.ssao.enabled);
        assert!(!stripped.bloom.enabled);
        assert!(!stripped.fxaa);
        assert!(!SsaoConfig::disabled().enabled);
        assert!(!BloomConfig::disabled().enabled);
    }

    #[test]
    fn bloom_creates_visible_halo_around_blazing_hdr_sphere_and_zero_halo_when_disabled() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (128_u32, 128_u32);
        let out_target = OffscreenTarget::new(
            &gpu.device,
            w,
            h,
            TargetFormats {
                samples: 1,
                ..TargetFormats::default()
            },
        );
        let cam = OrthographicCamera::new(2.0, 1.0, 0.1, 20.0)
            .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);

        // Sphere of radius 0.22 at origin covers screen radius `(0.22 / 2.0) * 64 = 7.04` pixels
        // around `(64, 64)`. Sample halo at `(64 + 13, 64)` (`~6 px` outside the geometric silhouette!).
        let mut composer = EffectComposer::with_config(
            &gpu.device,
            w,
            h,
            4,
            PostProcessConfig::default()
                .without_ssao()
                .without_fxaa()
                .with_tone_mapping(ToneMapping::Aces),
        );
        let mut spheres =
            InstancedMeshPass::spheres(&gpu.device, composer.hdr_formats(), 20, 28, 2);
        let mut atlas = ShadowAtlas::with_size(&gpu.device, 64);
        atlas.ensure_initialized(&gpu.queue);

        let hdr_lighting = SceneLighting::default().with_hdr_output(true);
        let blazing_sphere = [InstanceData::sphere(Vec3::ZERO, 0.22, [12.0, 9.0, 4.0])
            .emissive()
            .unfogged()];
        spheres.upload_lit(
            &gpu.device,
            &gpu.queue,
            &cam,
            &hdr_lighting,
            atlas.dummy_view(),
            atlas.sampler(),
            &blazing_sphere,
        );

        let render_with_bloom = |comp: &mut EffectComposer, enabled: bool| -> Vec<u8> {
            comp.config_mut().bloom = if enabled {
                BloomConfig::default()
                    .with_threshold(0.85)
                    .with_intensity(0.65)
                    .with_radius(0.95)
            } else {
                BloomConfig::disabled()
            };
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut hdr_pass = comp.begin_hdr(&mut enc, wgpu::Color::BLACK);
                spheres.draw(&mut hdr_pass);
            }
            comp.encode_post(&gpu.device, &gpu.queue, &mut enc, &cam, &out_target);
            gpu.queue.submit([enc.finish()]);
            out_target
                .read_rgba(&gpu.device, &gpu.queue)
                .expect("readback")
        };

        let no_bloom = render_with_bloom(&mut composer, false);
        let with_bloom = render_with_bloom(&mut composer, true);

        let px = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
            let i = ((y * w + x) * 4) as usize;
            [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
        };

        // Outside sphere silhouette (`77, 64` is 13 px from center `64, 64`, well past radius 7.04 px).
        let halo_off = px(&no_bloom, 77, 64);
        let halo_on = px(&with_bloom, 77, 64);
        assert_eq!(
            [halo_off[0], halo_off[1], halo_off[2]],
            [0, 0, 0],
            "outside sphere silhouette must be pure black (0) without bloom, got {halo_off:?}"
        );
        assert!(
            halo_on[0] > 20 && halo_on[1] > 14,
            "bloom must illuminate surrounding halo pixels (> 12), got {halo_on:?}"
        );
    }

    #[test]
    fn ssao_darkens_90_degree_concave_corner_crease_at_1x_and_4x_msaa_while_flat_open_wall_stays_bright()
     {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (128_u32, 128_u32);
        let out_target = OffscreenTarget::new(
            &gpu.device,
            w,
            h,
            TargetFormats {
                samples: 1,
                ..TargetFormats::default()
            },
        );

        // Camera looks down at a 90° concave corner where a floor slab (`y = 0`) meets a vertical
        // back wall slab (`z = 0`) along the crease line `(x, 0, 0)`.
        let cam = PerspectiveCamera::new(0.85, 1.0, 0.2, 30.0)
            .look_at(Vec3::new(0.0, 2.4, 2.4), Vec3::new(0.0, 0.15, 0.15));

        // Pure uniform ambient lighting so without SSAO every pixel on floor and wall has identical brightness.
        let ambient_only = SceneLighting {
            ambient_color: [1.0, 1.0, 1.0],
            ambient_intensity: 0.95,
            environment_intensity: 0.0,
            rim_intensity: 0.0,
            lights: Vec::new(),
            hdr_output: true,
            ..SceneLighting::default()
        };

        let floor = InstanceData::box_at(
            Vec3::new(0.0, -0.25, 1.8),
            Vec3::new(8.0, 0.5, 4.0),
            Quat::IDENTITY,
            [0.88, 0.88, 0.88],
        )
        .with_metallic(0.0)
        .with_roughness(0.9)
        .unfogged();
        let back_wall = InstanceData::box_at(
            Vec3::new(0.0, 1.8, -0.25),
            Vec3::new(8.0, 4.0, 0.5),
            Quat::IDENTITY,
            [0.88, 0.88, 0.88],
        )
        .with_metallic(0.0)
        .with_roughness(0.9)
        .unfogged();

        let mut atlas = ShadowAtlas::with_size(&gpu.device, 64);
        atlas.ensure_initialized(&gpu.queue);

        let crease_pt = cam
            .project_to_screen(Vec3::new(0.0, 0.06, 0.06), w as f32, h as f32)
            .expect("crease in view");
        let open_floor_pt = cam
            .project_to_screen(Vec3::new(0.0, 0.0, 1.35), w as f32, h as f32)
            .expect("open floor in view");

        let avg_luma_3x3 = |rgba: &[u8], pt: [f32; 2]| -> f32 {
            let cx = pt[0].floor() as i32;
            let cy = pt[1].floor() as i32;
            let mut sum = 0.0_f32;
            let mut n = 0.0_f32;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let x = (cx + dx).clamp(0, w as i32 - 1) as u32;
                    let y = (cy + dy).clamp(0, h as i32 - 1) as u32;
                    let i = ((y * w + x) * 4) as usize;
                    sum += 0.2126 * f32::from(rgba[i])
                        + 0.7152 * f32::from(rgba[i + 1])
                        + 0.0722 * f32::from(rgba[i + 2]);
                    n += 1.0;
                }
            }
            sum / n
        };

        for samples in [1_u32, 4_u32] {
            let mut composer = EffectComposer::with_config(
                &gpu.device,
                w,
                h,
                samples,
                PostProcessConfig::default()
                    .without_bloom()
                    .without_fxaa()
                    .with_tone_mapping(ToneMapping::Aces),
            );
            let mut boxes = InstancedMeshPass::boxes(&gpu.device, composer.hdr_formats(), 4);
            boxes.upload_lit(
                &gpu.device,
                &gpu.queue,
                &cam,
                &ambient_only,
                atlas.dummy_view(),
                atlas.sampler(),
                &[floor, back_wall],
            );

            let render = |comp: &mut EffectComposer, ssao: SsaoConfig| -> Vec<u8> {
                comp.config_mut().ssao = ssao;
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                {
                    let mut hdr_pass = comp.begin_hdr(&mut enc, wgpu::Color::BLACK);
                    boxes.draw(&mut hdr_pass);
                }
                comp.encode_post(&gpu.device, &gpu.queue, &mut enc, &cam, &out_target);
                gpu.queue.submit([enc.finish()]);
                out_target
                    .read_rgba(&gpu.device, &gpu.queue)
                    .expect("readback")
            };

            let off = render(&mut composer, SsaoConfig::disabled());
            let on = render(
                &mut composer,
                SsaoConfig::default()
                    .with_radius(0.65)
                    .with_bias(0.02)
                    .with_intensity(1.8),
            );

            let crease_off = avg_luma_3x3(&off, crease_pt);
            let crease_on = avg_luma_3x3(&on, crease_pt);
            let open_off = avg_luma_3x3(&off, open_floor_pt);
            let open_on = avg_luma_3x3(&on, open_floor_pt);

            assert!(
                crease_on + 18.0 < crease_off && crease_on + 18.0 < open_on,
                "{samples}x MSAA: SSAO must darken 90-deg corner crease (crease_off={crease_off:.1}, crease_on={crease_on:.1}, open_on={open_on:.1})"
            );
            assert!(
                (open_off - open_on).abs() < 6.0 && open_on > 150.0,
                "{samples}x MSAA: flat open floor must stay bright without false self-occlusion (open_off={open_off:.1}, open_on={open_on:.1})"
            );
        }
    }

    #[test]
    fn tone_mapping_operators_and_exposure_compress_hdr_and_agx_desaturates_extreme_highlights() {
        use std::f32::consts::FRAC_PI_2;

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (32_u32, 32_u32);
        let out_target = OffscreenTarget::new(
            &gpu.device,
            w,
            h,
            TargetFormats {
                samples: 1,
                ..TargetFormats::default()
            },
        );
        let cam = OrthographicCamera::new(1.0, 1.0, 0.1, 10.0)
            .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);

        let mut composer = EffectComposer::with_config(
            &gpu.device,
            w,
            h,
            1,
            PostProcessConfig::default()
                .without_ssao()
                .without_bloom()
                .without_fxaa(),
        );
        let mut planes = InstancedMeshPass::planes(&gpu.device, composer.hdr_formats(), 2);
        let lighting = Lighting::default();

        let eval_color = |comp: &mut EffectComposer,
                          planes_pass: &mut InstancedMeshPass,
                          hdr_rgb: [f32; 3],
                          tm: ToneMapping,
                          exposure: f32|
         -> [u8; 3] {
            let quad = [InstanceData::new(
                Vec3::ZERO,
                Vec3::splat(4.0),
                Quat::from_rotation_x(FRAC_PI_2),
                hdr_rgb,
            )
            .emissive()
            .unfogged()];
            planes_pass.upload(&gpu.queue, &cam, &lighting, &quad);
            comp.config_mut().tone_mapping = tm;
            comp.config_mut().exposure = exposure;

            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = comp.begin_hdr(&mut enc, wgpu::Color::BLACK);
                planes_pass.draw(&mut pass);
            }
            comp.encode_post(&gpu.device, &gpu.queue, &mut enc, &cam, &out_target);
            gpu.queue.submit([enc.finish()]);
            let rgba = out_target
                .read_rgba(&gpu.device, &gpu.queue)
                .expect("readback");
            let idx = (((h / 2) * w + (w / 2)) * 4) as usize;
            [rgba[idx], rgba[idx + 1], rgba[idx + 2]]
        };

        // 1) High-intensity `[6.0, 2.5, 0.4]` HDR quad:
        //    `None` raw-clips R and G to `[255, 255, ...]`, while `Aces`, `AgX`, and `Reinhard`
        //    compress smoothly below 255 while preserving `R > G > B`.
        let none_px = eval_color(
            &mut composer,
            &mut planes,
            [6.0, 2.5, 0.4],
            ToneMapping::None,
            1.0,
        );
        let reinhard_px = eval_color(
            &mut composer,
            &mut planes,
            [6.0, 2.5, 0.4],
            ToneMapping::Reinhard,
            1.0,
        );
        let aces_px = eval_color(
            &mut composer,
            &mut planes,
            [6.0, 2.5, 0.4],
            ToneMapping::Aces,
            1.0,
        );
        let agx_px = eval_color(
            &mut composer,
            &mut planes,
            [6.0, 2.5, 0.4],
            ToneMapping::AgX,
            1.0,
        );

        assert_eq!(
            (none_px[0], none_px[1]),
            (255, 255),
            "ToneMapping::None must clip >1.0 channels to 255, got {none_px:?}"
        );
        for (label, px) in [
            ("Reinhard", reinhard_px),
            ("Aces", aces_px),
            ("AgX", agx_px),
        ] {
            assert!(
                px[0] < 255 && px[1] < 255 && px[0] > px[1] && px[1] > px[2],
                "{label} must compress [6.0, 2.5, 0.4] smoothly < 255 preserving R > G > B, got {px:?}"
            );
        }

        // 2) Exposure scaling: halving exposure darkens output monotonically.
        let low_exp = eval_color(
            &mut composer,
            &mut planes,
            [1.5, 1.0, 0.5],
            ToneMapping::Aces,
            0.35,
        );
        let high_exp = eval_color(
            &mut composer,
            &mut planes,
            [1.5, 1.0, 0.5],
            ToneMapping::Aces,
            1.4,
        );
        assert!(
            high_exp[0] > low_exp[0] + 45 && high_exp[1] > low_exp[1] + 40,
            "higher exposure must brighten tone-mapped output ({low_exp:?} vs {high_exp:?})"
        );

        // 3) Extreme `[12.0, 3.0, 0.08]` amber highlight: AgX desaturates intense highlights
        //    much closer to clean white (raising the weak blue channel) than raw-clipped `None`.
        let extreme_none = eval_color(
            &mut composer,
            &mut planes,
            [12.0, 3.0, 0.08],
            ToneMapping::None,
            1.0,
        );
        let extreme_agx = eval_color(
            &mut composer,
            &mut planes,
            [12.0, 3.0, 0.08],
            ToneMapping::AgX,
            1.0,
        );
        assert!(
            extreme_agx[2] > extreme_none[2] + 60,
            "AgX must desaturate extreme 12.0 highlight closer to white than None (AgX={extreme_agx:?}, None={extreme_none:?})"
        );
    }

    #[test]
    fn fxaa_anti_aliases_high_contrast_diagonal_staircase_at_1x_msaa_and_composer_resizes() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (96_u32, 96_u32);
        let out_target = OffscreenTarget::new(
            &gpu.device,
            w,
            h,
            TargetFormats {
                samples: 1,
                ..TargetFormats::default()
            },
        );
        let cam = OrthographicCamera::new(1.0, 1.0, 0.1, 10.0)
            .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);

        let mut composer = EffectComposer::with_config(
            &gpu.device,
            48,
            48,
            4,
            PostProcessConfig::default()
                .without_ssao()
                .without_bloom()
                .with_tone_mapping(ToneMapping::None),
        );
        // Exercise `set_samples(1)` and `ensure_size(96, 96)` dynamically.
        assert!(composer.set_samples(&gpu.device, 1));
        assert!(!composer.set_samples(&gpu.device, 1));
        assert!(composer.ensure_size(&gpu.device, w, h));
        assert!(!composer.ensure_size(&gpu.device, w, h));

        // Render a sharp white box rotated by 45 degrees (`FRAC_PI_4`) around Z at 1x MSAA so all 4
        // edges form crisp binary black/white diagonal staircases across the frame.
        let mut boxes = InstancedMeshPass::boxes(&gpu.device, composer.hdr_formats(), 2);
        let diamond = [InstanceData::box_at(
            Vec3::ZERO,
            Vec3::new(1.15, 1.15, 0.2),
            Quat::from_rotation_z(FRAC_PI_4),
            [1.0, 1.0, 1.0],
        )
        .emissive()
        .unfogged()];
        boxes.upload(&gpu.queue, &cam, &Lighting::default(), &diamond);

        let render_diagonal = |comp: &mut EffectComposer, fxaa: bool| -> Vec<u8> {
            comp.config_mut().fxaa = fxaa;
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = comp.begin_hdr(&mut enc, wgpu::Color::BLACK);
                boxes.draw(&mut pass);
            }
            comp.encode_post(&gpu.device, &gpu.queue, &mut enc, &cam, &out_target);
            gpu.queue.submit([enc.finish()]);
            out_target
                .read_rgba(&gpu.device, &gpu.queue)
                .expect("readback")
        };

        let aliased = render_diagonal(&mut composer, false);
        let smoothed = render_diagonal(&mut composer, true);

        let count_intermediate_grays = |rgba: &[u8]| -> usize {
            rgba.as_chunks::<4>()
                .0
                .iter()
                .filter(|px| (20..=235).contains(&px[0]))
                .count()
        };

        let gray_off = count_intermediate_grays(&aliased);
        let gray_on = count_intermediate_grays(&smoothed);
        assert_eq!(
            gray_off, 0,
            "1x MSAA without FXAA must produce binary 0/255 staircase pixels, got {gray_off} grays"
        );
        assert!(
            gray_on >= 120,
            "FXAA must produce intermediate anti-aliased gray blend pixels (20..=235) along diagonal edges, got {gray_on}"
        );
    }

    #[test]
    fn selection_outline_renders_gold_ring_around_sphere_leaving_interior_and_far_background_untinted()
     {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (128_u32, 128_u32);
        let out_target = OffscreenTarget::new(
            &gpu.device,
            w,
            h,
            TargetFormats {
                samples: 1,
                ..TargetFormats::default()
            },
        );
        // Orthographic half_height = 2.0 on 128×128 (`32 px` per world unit).
        // Sphere of radius `0.5` at origin occupies exact screen radius `16.0 px` around `(64, 64)`:
        // - center `(64, 64)` is deep inside the sphere (`r = 0 px`),
        // - ring pixel `(64 + 18, 64) = (82, 64)` sits `2.0 px` outside the `16 px` silhouette,
        // - far background `(116, 64)` sits `36 px` outside the silhouette!
        let cam = OrthographicCamera::new(2.0, 1.0, 0.1, 20.0)
            .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);

        let mut composer = EffectComposer::with_config(
            &gpu.device,
            w,
            h,
            4,
            PostProcessConfig::default()
                .without_ssao()
                .without_bloom()
                .without_fxaa()
                .with_tone_mapping(ToneMapping::None)
                .with_outline(OutlineConfig::gold(2.8)),
        );
        let mut spheres =
            InstancedMeshPass::spheres(&gpu.device, composer.hdr_formats(), 24, 36, 2);
        let blue_sphere = [InstanceData::sphere(Vec3::ZERO, 0.5, [0.05, 0.25, 0.9])
            .emissive()
            .unfogged()];
        spheres.upload(&gpu.queue, &cam, &Lighting::default(), &blue_sphere);

        composer.prepare_outline_mask(&gpu.device);
        composer
            .outline_pipeline(&gpu.device)
            .upload_camera(&gpu.queue, &cam);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut hdr_pass = composer.begin_hdr(&mut enc, wgpu::Color::BLACK);
            spheres.draw(&mut hdr_pass);
        }
        {
            let mut mask_pass = composer
                .begin_outline_mask(&mut enc)
                .expect("prepared outline mask pass");
            composer
                .outline_pipeline(&gpu.device)
                .draw_instanced(&mut mask_pass, &spheres, 0..1);
        }
        composer.encode_post(&gpu.device, &gpu.queue, &mut enc, &cam, &out_target);
        gpu.queue.submit([enc.finish()]);

        let rgba = out_target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("readback");
        let px = |x: u32, y: u32| -> [u8; 3] {
            let i = ((y * w + x) * 4) as usize;
            [rgba[i], rgba[i + 1], rgba[i + 2]]
        };

        let interior = px(64, 64);
        // Rightmost masked pixel center inside `64.0 + 16.0 = 80.0` is `x = 79` (`79.5 <= 80.0`),
        // so `x = 81` sits `2 px` outside the silhouette!
        let ring = px(81, 64);
        let far_bg = px(116, 64);

        // 1) Sphere interior remains pure blue (untinted by gold outline!).
        assert!(
            interior[2] > 200 && interior[0] < 90,
            "sphere interior must remain untinted blue, got {interior:?}"
        );
        // 2) `2 px` outside the silhouette renders bright Relic gold (`R > 210, G > 160, R > B + 100`).
        assert!(
            ring[0] > 210 && ring[1] > 160 && ring[0] > ring[2] + 100,
            "2 px ring outside silhouette must render Relic gold outline, got {ring:?}"
        );
        // 3) Far background remains pure `[0, 0, 0]` black.
        assert_eq!(
            far_bg,
            [0, 0, 0],
            "far background outside outline thickness must stay untinted black, got {far_bg:?}"
        );

        // 4) Occluded silhouette check: place a dark opaque occluder wall in front (`z = +2.0`)
        //    covering the sphere and verify the occluded ring attenuates to `occluded_opacity = 0.22`!
        let mut wall_pass = InstancedMeshPass::boxes(&gpu.device, composer.hdr_formats(), 2);
        let occluder = [InstanceData::box_at(
            Vec3::new(0.0, 0.0, 2.0),
            Vec3::new(3.5, 3.5, 0.2),
            Quat::IDENTITY,
            [0.0, 0.0, 0.0],
        )
        .emissive()
        .unfogged()];
        wall_pass.upload(&gpu.queue, &cam, &Lighting::default(), &occluder);

        let mut enc2 = gpu.device.create_command_encoder(&Default::default());
        {
            let mut hdr_pass = composer.begin_hdr(&mut enc2, wgpu::Color::BLACK);
            spheres.draw(&mut hdr_pass);
            wall_pass.draw(&mut hdr_pass);
        }
        {
            let mut mask_pass = composer
                .begin_outline_mask(&mut enc2)
                .expect("prepared outline mask pass");
            composer
                .outline_pipeline(&gpu.device)
                .draw_instanced(&mut mask_pass, &spheres, 0..1);
        }
        composer.encode_post(&gpu.device, &gpu.queue, &mut enc2, &cam, &out_target);
        gpu.queue.submit([enc2.finish()]);
        let occ_rgba = out_target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("readback");
        let occ_ring_r = occ_rgba[((64 * w + 81) * 4) as usize];
        assert!(
            occ_ring_r > 40 && occ_ring_r + 60 < ring[0],
            "occluded outline ring must draw at attenuated occluded_opacity (visible_r={}, occluded_r={occ_ring_r})",
            ring[0]
        );

        // 5) Skinned `GpuSkinVertex` silhouette outline check via `SkinnedMeshPass::draw_outline_mask_one`.
        #[cfg(feature = "skinned")]
        {
            let mut skinned = crate::SkinnedMeshPass::new(&gpu.device, composer.hdr_formats());
            let skin_quad = [
                GpuSkinVertex::new(
                    [-0.4, -0.4, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, 1.0],
                    [0; 4],
                    [1.0, 0.0, 0.0, 0.0],
                ),
                GpuSkinVertex::new(
                    [0.4, -0.4, 0.0],
                    [0.0, 0.0, 1.0],
                    [1.0, 1.0],
                    [0; 4],
                    [1.0, 0.0, 0.0, 0.0],
                ),
                GpuSkinVertex::new(
                    [0.4, 0.4, 0.0],
                    [0.0, 0.0, 1.0],
                    [1.0, 0.0],
                    [0; 4],
                    [1.0, 0.0, 0.0, 0.0],
                ),
                GpuSkinVertex::new(
                    [-0.4, 0.4, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, 0.0],
                    [0; 4],
                    [1.0, 0.0, 0.0, 0.0],
                ),
            ];
            skinned.upload_mesh(&gpu.device, 7, &skin_quad, &[0, 1, 2, 0, 2, 3]);
            let skin_u = crate::SkinnedDrawUniforms::new(&[glam::Mat4::IDENTITY], [0.1, 0.5, 0.9])
                .emissive()
                .unfogged();
            skinned.prepare(
                &gpu.device,
                &gpu.queue,
                &cam,
                &Lighting::default(),
                &[crate::SkinnedDrawCall::new(7, skin_u)],
            );
            let mut enc3 = gpu.device.create_command_encoder(&Default::default());
            {
                let mut hdr_pass = composer.begin_hdr(&mut enc3, wgpu::Color::BLACK);
                skinned.draw(&mut hdr_pass);
            }
            {
                let mut mask_pass = composer
                    .begin_outline_mask(&mut enc3)
                    .expect("prepared outline mask pass");
                skinned.draw_outline_mask_one(
                    composer.outline_pipeline(&gpu.device),
                    &mut mask_pass,
                    0,
                );
            }
            composer.encode_post(&gpu.device, &gpu.queue, &mut enc3, &cam, &out_target);
            gpu.queue.submit([enc3.finish()]);
            let skin_rgba = out_target
                .read_rgba(&gpu.device, &gpu.queue)
                .expect("readback");
            // Quad half-extent `0.4` covers `0.4 * 32 = 12.8 px` around `64` (`51.2..76.8`, last inside pixel `76`),
            // so `x = 78` (`2 px` outside) must carry the bright Relic gold outline!
            let skin_ring_idx = ((64 * w + 78) * 4) as usize;
            assert!(
                skin_rgba[skin_ring_idx] > 200 && skin_rgba[skin_ring_idx + 1] > 150,
                "skinned GpuSkinVertex draw_outline_mask_one must produce Relic gold outline ring"
            );
        }
    }

    #[test]
    fn post_attachments_are_lazy_and_outline_mask_uses_r8unorm() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        assert_eq!(OUTLINE_MASK_FORMAT, wgpu::TextureFormat::R8Unorm);

        let (w, h) = (128_u32, 96_u32);
        let mut composer =
            EffectComposer::with_config(&gpu.device, w, h, 1, PostProcessConfig::default());
        // Construction allocates zero optional PostFX attachments until first use.
        assert!(!composer.has_ssao_attachments());
        assert!(!composer.has_outline_attachments());
        assert!(!composer.has_bloom_attachments());
        assert!(!composer.has_fxaa_attachments());
        assert_eq!(composer.estimated_post_attachment_bytes(), 0);

        // Encoding a frame with default config lazily allocates SSAO + bloom + fxaa, while outline
        // stays unallocated until `prepare_outline_mask` is actually called.
        let out_target =
            OffscreenTarget::new_color_only(&gpu.device, w, h, wgpu::TextureFormat::Rgba8UnormSrgb);
        let cam = PerspectiveCamera::new(0.7, w as f32 / h as f32, 0.1, 50.0)
            .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO)
            .into_camera();
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let _hdr = composer.begin_hdr(&mut enc, wgpu::Color::BLACK);
        }
        composer.encode_post(&gpu.device, &gpu.queue, &mut enc, &cam, &out_target);
        gpu.queue.submit([enc.finish()]);
        assert!(composer.has_ssao_attachments());
        assert!(!composer.has_outline_attachments());
        assert!(composer.has_bloom_attachments());
        assert!(composer.has_fxaa_attachments());
        let default_bytes = composer.estimated_post_attachment_bytes();
        assert!(default_bytes > 0);

        // Disabling SSAO, bloom, and FXAA frees all their attachments immediately.
        composer.set_config(
            PostProcessConfig::default()
                .with_ssao(SsaoConfig::disabled())
                .with_bloom(BloomConfig::disabled())
                .with_fxaa(false),
        );
        assert!(!composer.has_ssao_attachments());
        assert!(!composer.has_bloom_attachments());
        assert!(!composer.has_fxaa_attachments());
        assert_eq!(composer.estimated_post_attachment_bytes(), 0);

        // Preparing outline allocates R8Unorm mask (1 B/px) + Depth32Float (4 B/px) = 5 B/px,
        // and release_outline_attachments frees them immediately.
        composer.prepare_outline_mask(&gpu.device);
        assert!(composer.has_outline_attachments());
        assert_eq!(
            composer.estimated_post_attachment_bytes(),
            u64::from(w) * u64::from(h) * 5
        );
        composer.release_outline_attachments();
        assert!(!composer.has_outline_attachments());
        assert_eq!(composer.estimated_post_attachment_bytes(), 0);
    }
}
