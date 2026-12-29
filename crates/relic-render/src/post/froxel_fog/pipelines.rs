//! Pipeline & 3D texture builders for [`super::FroxelFogPass`].

use super::shaders::{
    FROXEL_FOG_COMMON_WGSL, FROXEL_FOG_COMPOSITE_WGSL, FROXEL_FOG_FALLBACK_WGSL,
    FROXEL_FOG_INJECT_WGSL, FROXEL_FOG_INTEGRATE_WGSL, FROXEL_FOG_TEMPORAL_WGSL,
};
use super::{
    PREMULTIPLIED_FOG_BLEND, VOLUME_FORMAT, VOLUMETRIC_FROXEL_X, VOLUMETRIC_FROXEL_Y,
    VOLUMETRIC_FROXEL_Z,
};
use crate::color_hook::ColorHookBinding;
use crate::context::uniform_entry;
use crate::post::cloud_shadow::CLOUD_SHADOW_SAMPLE_WGSL;
use crate::post::create_fullscreen_pipeline;
use crate::post::stage::{depth_entry, fullscreen_shader, hooked_fullscreen_shader, sampler_entry};
use crate::post::stbn::STBN_WGSL;
use crate::texture::sampled_texture_entry;

#[derive(Debug)]
pub(super) struct ComputePipelines {
    pub(super) inject_bgl: wgpu::BindGroupLayout,
    pub(super) inject: wgpu::ComputePipeline,
    pub(super) temporal_bgl: wgpu::BindGroupLayout,
    pub(super) temporal: wgpu::ComputePipeline,
    pub(super) integrate_bgl: wgpu::BindGroupLayout,
    pub(super) integrate: wgpu::ComputePipeline,
    pub(super) composite_bgl: wgpu::BindGroupLayout,
    pub(super) composite: wgpu::RenderPipeline,
}

#[derive(Debug)]
pub(super) struct FallbackPipeline {
    pub(super) bgl: wgpu::BindGroupLayout,
    pub(super) pipeline: wgpu::RenderPipeline,
}

#[derive(Debug)]
pub(super) enum FogPipelines {
    Compute {
        msaa: bool,
        hdr_format: wgpu::TextureFormat,
        pipes: Box<ComputePipelines>,
    },
    Fallback {
        msaa: bool,
        hdr_format: wgpu::TextureFormat,
        pipe: FallbackPipeline,
    },
}

impl FogPipelines {
    pub(super) fn matches(
        &self,
        msaa: bool,
        hdr_format: wgpu::TextureFormat,
        use_compute: bool,
    ) -> bool {
        match self {
            Self::Compute {
                msaa: m,
                hdr_format: f,
                ..
            } => use_compute && *m == msaa && *f == hdr_format,
            Self::Fallback {
                msaa: m,
                hdr_format: f,
                ..
            } => !use_compute && *m == msaa && *f == hdr_format,
        }
    }
}

pub(super) fn build_compute_pipelines(
    device: &wgpu::Device,
    msaa: bool,
    hdr_format: wgpu::TextureFormat,
    hook: Option<&ColorHookBinding>,
) -> ComputePipelines {
    let inject_base_entries = [
        uniform_entry(0, wgpu::ShaderStages::COMPUTE),
        wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 3,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 4,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
        storage_3d_write_entry(5),
        wgpu::BindGroupLayoutEntry {
            binding: 6,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 7,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 8,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
    ];
    let inject_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("relic-froxel-fog-inject-bgl"),
        entries: &ColorHookBinding::with_compute_layout_entry(hook, &inject_base_entries),
    });
    let inject_src = format!(
        "{FROXEL_FOG_COMMON_WGSL}\n{STBN_WGSL}\n{CLOUD_SHADOW_SAMPLE_WGSL}\n{FROXEL_FOG_INJECT_WGSL}"
    );
    let inject_shader = crate::shader_module::create(
        device,
        "relic-froxel-fog-inject-shader",
        &inject_src,
        hook.map(|h| h.shader(0)),
        None,
    );
    let inject = make_compute_pipeline(
        device,
        "relic-froxel-fog-inject-pipeline",
        &inject_bgl,
        &inject_shader,
        "cs_froxel_inject",
    );

    let temporal_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("relic-froxel-fog-temporal-bgl"),
        entries: &[
            uniform_entry(0, wgpu::ShaderStages::COMPUTE),
            sampled_3d_entry(1, wgpu::ShaderStages::COMPUTE),
            sampled_3d_entry(2, wgpu::ShaderStages::COMPUTE),
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            storage_3d_write_entry(4),
        ],
    });
    let temporal_src = format!("{FROXEL_FOG_COMMON_WGSL}\n{FROXEL_FOG_TEMPORAL_WGSL}");
    let temporal_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("relic-froxel-fog-temporal-shader"),
        source: wgpu::ShaderSource::Wgsl(temporal_src.into()),
    });
    let temporal = make_compute_pipeline(
        device,
        "relic-froxel-fog-temporal-pipeline",
        &temporal_bgl,
        &temporal_shader,
        "cs_froxel_temporal",
    );

    let integrate_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("relic-froxel-fog-integrate-bgl"),
        entries: &[
            uniform_entry(0, wgpu::ShaderStages::COMPUTE),
            sampled_3d_entry(1, wgpu::ShaderStages::COMPUTE),
            storage_3d_write_entry(2),
        ],
    });
    let integrate_src = format!("{FROXEL_FOG_COMMON_WGSL}\n{FROXEL_FOG_INTEGRATE_WGSL}");
    let integrate_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("relic-froxel-fog-integrate-shader"),
        source: wgpu::ShaderSource::Wgsl(integrate_src.into()),
    });
    let integrate = make_compute_pipeline(
        device,
        "relic-froxel-fog-integrate-pipeline",
        &integrate_bgl,
        &integrate_shader,
        "cs_froxel_integrate",
    );

    let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("relic-froxel-fog-composite-bgl"),
        entries: &[
            uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
            depth_entry(1, msaa),
            sampled_3d_entry(2, wgpu::ShaderStages::FRAGMENT),
            sampler_entry(3),
        ],
    });
    let composite_src = format!("{FROXEL_FOG_COMMON_WGSL}\n{FROXEL_FOG_COMPOSITE_WGSL}");
    let composite_shader = fullscreen_shader(
        device,
        "relic-froxel-fog-composite-shader",
        Some(msaa),
        &composite_src,
    );
    let composite_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-froxel-fog-composite-pl"),
        bind_group_layouts: &[Some(&composite_bgl)],
        immediate_size: 0,
    });
    let composite = create_fullscreen_pipeline(
        device,
        "relic-froxel-fog-composite-pipeline",
        &composite_pl,
        &composite_shader,
        "fs_froxel_fog_composite",
        hdr_format,
        Some(PREMULTIPLIED_FOG_BLEND),
    );

    ComputePipelines {
        inject_bgl,
        inject,
        temporal_bgl,
        temporal,
        integrate_bgl,
        integrate,
        composite_bgl,
        composite,
    }
}

pub(super) fn build_fallback_pipeline(
    device: &wgpu::Device,
    msaa: bool,
    hdr_format: wgpu::TextureFormat,
    hook: Option<&ColorHookBinding>,
) -> FallbackPipeline {
    let base_entries = [
        uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
        depth_entry(1, msaa),
        sampled_texture_entry(2),
        sampler_entry(3),
    ];
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("relic-froxel-fog-fallback-bgl"),
        entries: &ColorHookBinding::with_layout_entry(hook, &base_entries),
    });
    let fallback_src =
        format!("{FROXEL_FOG_COMMON_WGSL}\n{CLOUD_SHADOW_SAMPLE_WGSL}\n{FROXEL_FOG_FALLBACK_WGSL}");
    let shader = hooked_fullscreen_shader(
        device,
        "relic-froxel-fog-fallback-shader",
        Some(msaa),
        &fallback_src,
        hook.map(|h| h.shader(0)),
    );
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-froxel-fog-fallback-pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = create_fullscreen_pipeline(
        device,
        "relic-froxel-fog-fallback-pipeline",
        &pl,
        &shader,
        "fs_froxel_fog_fallback",
        hdr_format,
        Some(PREMULTIPLIED_FOG_BLEND),
    );
    FallbackPipeline { bgl, pipeline }
}

fn sampled_3d_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_3d_write_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: VOLUME_FORMAT,
            view_dimension: wgpu::TextureViewDimension::D3,
        },
        count: None,
    }
}

fn make_compute_pipeline(
    device: &wgpu::Device,
    label: &str,
    bgl: &wgpu::BindGroupLayout,
    shader: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pl),
        module: shader,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    })
}

pub(super) fn create_3d_volume(
    device: &wgpu::Device,
    label: &str,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: VOLUMETRIC_FROXEL_X,
            height: VOLUMETRIC_FROXEL_Y,
            depth_or_array_layers: VOLUMETRIC_FROXEL_Z,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: VOLUME_FORMAT,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        label: Some(label),
        dimension: Some(wgpu::TextureViewDimension::D3),
        ..Default::default()
    });
    (tex, view)
}
