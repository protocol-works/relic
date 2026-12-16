//! Uniform block and MSAA-aware pipelines of [`super::EffectComposer`]'s tone-mapping composite pass.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use glam::Mat4;

use super::config::PostProcessConfig;
use super::film::FILM_WGSL;
use super::shaders::{
    COMPOSITE_DEPTH_1X_DECL, COMPOSITE_DEPTH_MSAA_DECL, COMPOSITE_WGSL, MULTI_BOUNCE_AO_WGSL,
    VBGI_RECEIVER_WGSL,
};
use super::{FXAA_INTERMEDIATE_FORMAT, create_fullscreen_pipeline};
use crate::context::uniform_entry;
use crate::texture::sampled_texture_entry;

/// Uniform block of the tone-mapping composite pass (112 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct CompositeUniforms {
    /// `[exposure, bloom_intensity, ssao_enabled, bloom_enabled]`.
    params: [f32; 4],
    /// `[tone_mapping_code, write_luma_to_alpha, bilateral_ao_upsample, inv_depth_sigma]`.
    mode: [f32; 4],
    /// `[intensity, radius, softness, 0.0]`; an `intensity` of `0.0` skips the vignette.
    vignette: [f32; 4],
    /// `[intensity, size_px, vbgi_gi_intensity, 0.0]`; an `intensity` of `0.0` skips the grain.
    grain: [f32; 4],
    /// `[grain_seed, multi_bounce_ao, vbgi_active, 0]`.
    seed: [u32; 4],
    /// `[inv_proj[2].z, inv_proj[3].z, inv_proj[2].w, inv_proj[3].w]` for view-space Z reconstruction.
    depth_proj: [f32; 4],
    /// `[hdr_w, hdr_h, 1.0 / hdr_w, 1.0 / hdr_h]`.
    viewport: [f32; 4],
}

impl CompositeUniforms {
    /// Packs `config` for a frame whose composite applies ambient occlusion (`apply_ao`) and
    /// bloom (`apply_bloom`) and writes anti-aliasing luma to alpha (`write_luma`).
    pub(super) fn new(
        config: &PostProcessConfig,
        apply_ao: bool,
        apply_bloom: bool,
        write_luma: bool,
    ) -> Self {
        let flag = |on: bool| if on { 1.0 } else { 0.0 };
        let (vignette, grain) = (config.vignette, config.film_grain);
        let vbgi_on = apply_ao && config.ssao.vbgi;
        let vbgi_gi = if vbgi_on {
            config.ssao.gi_intensity.max(0.0)
        } else {
            0.0
        };
        Self {
            params: [
                config.exposure.max(0.0),
                config.bloom.intensity.max(0.0),
                flag(apply_ao),
                flag(apply_bloom),
            ],
            mode: [config.tone_mapping.code(), flag(write_luma), 0.0, 0.0],
            vignette: if vignette.active() {
                [
                    vignette.intensity.min(1.0),
                    vignette.radius.max(0.0),
                    vignette.softness.max(1e-4),
                    0.0,
                ]
            } else {
                [0.0; 4]
            },
            grain: if grain.active() {
                [grain.intensity, grain.size_px.max(1.0), vbgi_gi, 0.0]
            } else {
                [0.0, 0.0, vbgi_gi, 0.0]
            },
            seed: [
                grain.seed,
                u32::from(apply_ao && config.ssao.multi_bounce),
                u32::from(vbgi_on),
                0,
            ],
            depth_proj: [0.0; 4],
            viewport: [1.0, 1.0, 1.0, 1.0],
        }
    }

    /// Scales the bloom intensity by `gain`: the weight of a bloom pyramid that left out its
    /// finest levels (`post/bloom.rs`).
    pub(super) fn with_bloom_gain(mut self, gain: f32) -> Self {
        self.params[1] *= gain;
        self
    }

    /// Populates the HDR scene viewport dimensions and enables depth-aware `2×2` bilateral
    /// upsampling when half-resolution SSAO or VBGI is active.
    pub(super) fn with_bilateral_ao(
        mut self,
        enabled: bool,
        inv_proj: Mat4,
        ao_radius: f32,
        hdr_w: f32,
        hdr_h: f32,
    ) -> Self {
        let w = hdr_w.max(1.0);
        let h = hdr_h.max(1.0);
        self.viewport = [w, h, 1.0 / w, 1.0 / h];
        if enabled {
            self.mode[2] = 1.0;
            self.mode[3] = 1.0 / (ao_radius.max(0.01) * 0.15).max(0.025);
            self.depth_proj = [
                inv_proj.z_axis.z,
                inv_proj.w_axis.z,
                inv_proj.z_axis.w,
                inv_proj.w_axis.w,
            ];
        }
        self
    }
}

/// Shader module, bind-group layout, pipeline layout, and per-output-format pipeline cache for
/// one MSAA variant (`1×` or multisampled) of the tone-mapping composite pass.
#[derive(Debug)]
pub(super) struct CompositePipelines {
    shader: wgpu::ShaderModule,
    pub(super) bgl: wgpu::BindGroupLayout,
    pl: wgpu::PipelineLayout,
    pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
}

impl CompositePipelines {
    pub(super) fn new(device: &wgpu::Device, multisampled: bool) -> Self {
        let depth_decl = if multisampled {
            COMPOSITE_DEPTH_MSAA_DECL
        } else {
            COMPOSITE_DEPTH_1X_DECL
        };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-composite-shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "{FILM_WGSL}\n{MULTI_BOUNCE_AO_WGSL}\n{VBGI_RECEIVER_WGSL}\n{depth_decl}\n{COMPOSITE_WGSL}"
                )
                .into(),
            ),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-composite-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                sampled_texture_entry(2),
                sampled_texture_entry(3),
                sampled_texture_entry(4),
                sampled_texture_entry(5),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled,
                    },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-composite-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let mut pipelines = HashMap::new();
        pipelines.insert(
            FXAA_INTERMEDIATE_FORMAT,
            create_fullscreen_pipeline(
                device,
                "relic-composite-pipeline",
                &pl,
                &shader,
                "fs_composite",
                FXAA_INTERMEDIATE_FORMAT,
                None,
            ),
        );
        Self {
            shader,
            bgl,
            pl,
            pipelines,
        }
    }

    pub(super) fn get(&self, format: wgpu::TextureFormat) -> Option<&wgpu::RenderPipeline> {
        self.pipelines.get(&format)
    }

    pub(super) fn pipeline_for(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> &wgpu::RenderPipeline {
        self.pipelines.entry(format).or_insert_with(|| {
            create_fullscreen_pipeline(
                device,
                "relic-composite-pipeline",
                &self.pl,
                &self.shader,
                "fs_composite",
                format,
                None,
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::post::{FilmGrainConfig, VignetteConfig};

    #[test]
    fn composite_uniforms_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<CompositeUniforms>(), 112);
        assert_eq!(std::mem::size_of::<CompositeUniforms>() % 16, 0);
    }

    #[test]
    fn grain_and_vignette_are_off_by_default_and_upload_nothing_while_off() {
        let config = PostProcessConfig::new();
        assert!(!config.film_grain.enabled && !config.vignette.enabled);
        assert_eq!(FilmGrainConfig::default(), FilmGrainConfig::disabled());
        assert_eq!(VignetteConfig::default(), VignetteConfig::disabled());

        let off = CompositeUniforms::new(&config, true, true, true);
        assert_eq!(off.vignette, [0.0; 4]);
        assert_eq!(off.grain, [0.0; 4]);

        // Zero strength counts as off even when enabled.
        let zero = config
            .with_film_grain(FilmGrainConfig::new().with_intensity(0.0))
            .with_vignette(VignetteConfig::new().with_intensity(0.0));
        let zero = CompositeUniforms::new(&zero, true, true, true);
        assert_eq!((zero.vignette, zero.grain), ([0.0; 4], [0.0; 4]));
    }

    #[test]
    fn enabled_grain_and_vignette_upload_sanitized_parameters() {
        let config = PostProcessConfig::new()
            .with_film_grain(
                FilmGrainConfig::new()
                    .with_intensity(0.1)
                    .with_size_px(0.25)
                    .with_seed(7),
            )
            .with_vignette(
                VignetteConfig::new()
                    .with_intensity(3.0)
                    .with_radius(-1.0)
                    .with_softness(0.0),
            );
        let u = CompositeUniforms::new(&config, false, false, false);
        assert_eq!(u.grain, [0.1, 1.0, 0.0, 0.0]);
        assert_eq!(u.seed, [7, 0, 0, 0]);
        assert_eq!(u.vignette, [1.0, 0.0, 1e-4, 0.0]);
    }

    #[test]
    fn pbr_neutral_tone_mapping_uploads_code_4() {
        let config =
            PostProcessConfig::new().with_tone_mapping(crate::post::ToneMapping::PbrNeutral);
        let u = CompositeUniforms::new(&config, false, false, false);
        assert_eq!(u.mode[0], 4.0);
    }
}
