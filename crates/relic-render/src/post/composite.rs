//! Uniform block and MSAA-aware pipelines of [`super::EffectComposer`]'s tone-mapping composite pass.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use glam::Mat4;

use super::config::PostProcessConfig;
use super::create_fullscreen_pipeline_cached;
use super::shaders::{CompositeKey, build_composite_wgsl};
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

    /// Overrides the composite bloom multiplier directly (used when lens flare writes into
    /// `bloom_mips[0]` with bloom disabled).
    #[cfg(feature = "lens-flare")]
    pub(super) fn with_bloom_intensity(mut self, intensity: f32) -> Self {
        self.params[1] = intensity.max(0.0);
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

/// Shared bind-group layout, pipeline layout, and specialized `(format, CompositeKey)` pipeline
/// cache for one MSAA variant (`1×` or multisampled) of the tone-mapping composite pass.
#[derive(Debug)]
pub(super) struct CompositePipelines {
    multisampled: bool,
    cache: Option<wgpu::PipelineCache>,
    pub(super) bgl: wgpu::BindGroupLayout,
    pl: wgpu::PipelineLayout,
    shaders: HashMap<CompositeKey, wgpu::ShaderModule>,
    pipelines: HashMap<(wgpu::TextureFormat, CompositeKey), wgpu::RenderPipeline>,
}

impl CompositePipelines {
    #[cfg(test)]
    pub(super) fn new(device: &wgpu::Device, multisampled: bool) -> Self {
        Self::new_with_cache(device, multisampled, None)
    }

    pub(super) fn new_with_cache(
        device: &wgpu::Device,
        multisampled: bool,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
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
        Self {
            multisampled,
            cache: cache.cloned(),
            bgl,
            pl,
            shaders: HashMap::new(),
            pipelines: HashMap::new(),
        }
    }

    pub(super) fn set_cache(&mut self, cache: Option<&wgpu::PipelineCache>) {
        self.cache = cache.cloned();
    }

    pub(super) fn get(
        &self,
        format: wgpu::TextureFormat,
        key: CompositeKey,
    ) -> Option<&wgpu::RenderPipeline> {
        self.pipelines.get(&(format, key))
    }

    pub(super) fn build_pipeline(
        &self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        key: CompositeKey,
    ) -> (Option<wgpu::ShaderModule>, wgpu::RenderPipeline) {
        if let Some(shader) = self.shaders.get(&key) {
            let pipeline = create_fullscreen_pipeline_cached(
                device,
                "relic-composite-pipeline",
                &self.pl,
                shader,
                "fs_composite",
                format,
                None,
                self.cache.as_ref(),
            );
            (None, pipeline)
        } else {
            let wgsl = build_composite_wgsl(key, self.multisampled);
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("relic-composite-shader"),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            let pipeline = create_fullscreen_pipeline_cached(
                device,
                "relic-composite-pipeline",
                &self.pl,
                &shader,
                "fs_composite",
                format,
                None,
                self.cache.as_ref(),
            );
            (Some(shader), pipeline)
        }
    }

    pub(super) fn insert_pipeline(
        &mut self,
        format: wgpu::TextureFormat,
        key: CompositeKey,
        shader: Option<wgpu::ShaderModule>,
        pipeline: wgpu::RenderPipeline,
    ) {
        if let Some(shader) = shader {
            self.shaders.entry(key).or_insert(shader);
        }
        self.pipelines.entry((format, key)).or_insert(pipeline);
    }

    pub(super) fn pipeline_for(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        key: CompositeKey,
    ) -> &wgpu::RenderPipeline {
        let multisampled = self.multisampled;
        let pl = &self.pl;
        let cache = self.cache.as_ref();
        let shaders = &mut self.shaders;
        self.pipelines.entry((format, key)).or_insert_with(|| {
            let shader = shaders.entry(key).or_insert_with(|| {
                let wgsl = build_composite_wgsl(key, multisampled);
                device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("relic-composite-shader"),
                    source: wgpu::ShaderSource::Wgsl(wgsl.into()),
                })
            });
            create_fullscreen_pipeline_cached(
                device,
                "relic-composite-pipeline",
                pl,
                shader,
                "fs_composite",
                format,
                None,
                cache,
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

    #[test]
    fn specialized_composite_variants_omit_unused_fetches_and_compile_under_empty_features() {
        use crate::GpuContext;
        use crate::post::FXAA_INTERMEDIATE_FORMAT;
        use crate::post::config::{SsaoConfig, ToneMapping};

        // Full-res SSAO variant must never reference `depth_tex`, `ao_depth_tex`, or bilateral upsampling.
        let full_cfg = PostProcessConfig::new().with_tone_mapping(ToneMapping::Aces);
        let full_key = CompositeKey::new(&full_cfg, true, true, true);
        let full_wgsl = build_composite_wgsl(full_key, true);
        assert!(!full_wgsl.contains("depth_tex"));
        assert!(!full_wgsl.contains("ao_depth_tex"));
        assert!(!full_wgsl.contains("bilateral_upsample"));
        assert!(!full_wgsl.contains("tonemap_agx"));

        // AO-off + bloom-off variant samples only `hdr_tex`.
        let bare_key = CompositeKey::new(&full_cfg, false, false, false);
        let bare_wgsl = build_composite_wgsl(bare_key, false);
        assert!(!bare_wgsl.contains("ao_tex"));
        assert!(!bare_wgsl.contains("bloom_tex"));

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let ao_configs = [
            (false, SsaoConfig::disabled()),
            (true, SsaoConfig::default().with_multi_bounce(true)),
            (true, SsaoConfig::default().with_multi_bounce(false)),
            (
                true,
                SsaoConfig::default()
                    .with_half_res(true)
                    .with_multi_bounce(true),
            ),
            (
                true,
                SsaoConfig::default().with_vbgi(true).with_half_res(false),
            ),
            (
                true,
                SsaoConfig::default().with_vbgi(true).with_half_res(true),
            ),
        ];
        let tonemappers = [
            ToneMapping::None,
            ToneMapping::Reinhard,
            ToneMapping::Aces,
            ToneMapping::AgX,
            ToneMapping::PbrNeutral,
        ];
        for msaa in [false, true] {
            let mut pipes = CompositePipelines::new(&gpu.device, msaa);
            for (apply_ao, ssao) in ao_configs {
                for tm in tonemappers {
                    let cfg = PostProcessConfig::new()
                        .with_ssao(ssao)
                        .with_tone_mapping(tm)
                        .with_vignette(VignetteConfig::new())
                        .with_film_grain(FilmGrainConfig::new());
                    let key = CompositeKey::new(&cfg, apply_ao, apply_ao, !msaa);
                    let _ = pipes.pipeline_for(&gpu.device, FXAA_INTERMEDIATE_FORMAT, key);
                    assert!(pipes.get(FXAA_INTERMEDIATE_FORMAT, key).is_some());
                }
            }
        }
    }
}
