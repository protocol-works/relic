//! Shared-memory compute pipeline (`16×16` workgroup) for [`super::TaaStage`] when `--features
//! compute` is enabled and the output target uses WebGPU-storage-compatible `Rgba16Float`.
//!
//! Compact `Rg11b10Ufloat` targets and non-compute downlevel devices fall back cleanly to the
//! fullscreen fragment resolve in [`super::TaaStage`].

use crate::context::uniform_entry;
use crate::post::HDR_COLOR_FORMAT;
use crate::post::shaders::{SSAO_DEPTH_1X_DECL, SSAO_DEPTH_MSAA_DECL};
use crate::post::stage::{StageCx, buffer_entry, sampler_bind, view_entry};
use crate::post::taa_compute_wgsl::{TAA_RESOLVE_COMPUTE_WGSL, TAA_UPSCALE_COMPUTE_WGSL};
use crate::post::taa_compute_wgsl_f16::{
    TAA_RESOLVE_COMPUTE_F16_WGSL, TAA_UPSCALE_COMPUTE_F16_WGSL,
};

use super::TaaTargets;

const WORKGROUP_SIZE: u32 = 16;

/// Returns `true` when `device` and `format` support the `16×16` shared-memory compute TAA
/// resolve (`Rgba16Float` write-only storage texture + `>= 16_000` B workgroup shared memory).
pub(super) fn supports_taa_compute(device: &wgpu::Device, format: wgpu::TextureFormat) -> bool {
    let limits = device.limits();
    format == HDR_COLOR_FORMAT
        && crate::supports_compute(device)
        && limits.max_storage_textures_per_shader_stage >= 1
        && limits.max_compute_workgroup_storage_size >= 16_000
        && limits.max_compute_invocations_per_workgroup >= WORKGROUP_SIZE * WORKGROUP_SIZE
}

#[derive(Debug)]
pub(super) struct TaaComputePipeline {
    pub(super) msaa: bool,
    bgl: wgpu::BindGroupLayout,
    layout: wgpu::PipelineLayout,
    resolve: wgpu::ComputePipeline,
    upscale: Option<wgpu::ComputePipeline>,
}

impl TaaComputePipeline {
    pub(super) fn new(device: &wgpu::Device, msaa: bool) -> Self {
        let use_f16 = crate::context::supports_shader_f16(device);
        let shader = compile_taa_compute_shader(
            device,
            "relic-taa-compute-shader",
            msaa,
            use_f16,
            if use_f16 {
                TAA_RESOLVE_COMPUTE_F16_WGSL
            } else {
                TAA_RESOLVE_COMPUTE_WGSL
            },
        );
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-taa-compute-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                compute_depth_entry(1, msaa),
                compute_sampled_entry(2),
                compute_sampled_entry(3),
                compute_sampler_entry(4),
                compute_sampled_entry(5),
                compute_depth_entry(6, false),
                compute_sampled_entry(8),
                compute_sampled_entry(9),
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: HDR_COLOR_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-taa-compute-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let resolve = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("relic-taa-compute-pipeline"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("cs_taa"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            msaa,
            bgl,
            layout,
            resolve,
            upscale: None,
        }
    }

    pub(super) fn ensure_upscale(&mut self, device: &wgpu::Device) {
        if self.upscale.is_some() {
            return;
        }
        let use_f16 = crate::context::supports_shader_f16(device);
        let shader = compile_taa_compute_shader(
            device,
            "relic-taa-upscale-compute-shader",
            self.msaa,
            use_f16,
            if use_f16 {
                TAA_UPSCALE_COMPUTE_F16_WGSL
            } else {
                TAA_UPSCALE_COMPUTE_WGSL
            },
        );
        self.upscale = Some(
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("relic-taa-upscale-compute-pipeline"),
                layout: Some(&self.layout),
                module: &shader,
                entry_point: Some("cs_taa_upscale"),
                compilation_options: Default::default(),
                cache: None,
            }),
        );
    }

    pub(super) fn create_bind_group(
        &self,
        cx: &StageCx<'_>,
        ubo: &wgpu::Buffer,
        color: &wgpu::TextureView,
        t: &TaaTargets,
    ) -> wgpu::BindGroup {
        cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-taa-compute-bg"),
            layout: &self.bgl,
            entries: &[
                buffer_entry(0, ubo),
                view_entry(1, cx.depth),
                view_entry(2, color),
                view_entry(3, &t.history.view),
                sampler_bind(4, cx.sampler),
                view_entry(5, &t.velocity.view),
                view_entry(6, &t.motion_depth.view),
                view_entry(8, &t.reactive.view),
                view_entry(9, &t.reactive_prev.view),
                view_entry(10, &t.out.view),
            ],
        })
    }

    pub(super) fn encode(
        &self,
        cx: &StageCx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        bind_group: &wgpu::BindGroup,
        t: &TaaTargets,
    ) {
        let pipeline = match &self.upscale {
            Some(upscale) if t.upscaled() => upscale,
            _ => &self.resolve,
        };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("relic-taa-resolve-compute-pass"),
            timestamp_writes: cx.sub_compute_timestamps("taa resolve", "taa:resolve"),
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(
            t.width.div_ceil(WORKGROUP_SIZE),
            t.height.div_ceil(WORKGROUP_SIZE),
            1,
        );
    }
}

fn compile_taa_compute_shader(
    device: &wgpu::Device,
    label: &str,
    msaa: bool,
    use_f16: bool,
    body: &str,
) -> wgpu::ShaderModule {
    let prefix = if use_f16 { "enable f16;\n" } else { "" };
    let depth_decl = if msaa {
        SSAO_DEPTH_MSAA_DECL
    } else {
        SSAO_DEPTH_1X_DECL
    };
    let src = format!("{prefix}{depth_decl}\n{body}");
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    })
}

fn compute_sampled_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn compute_depth_entry(binding: u32, multisampled: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Depth,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled,
        },
        count: None,
    }
}

fn compute_sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}
