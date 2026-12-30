//! Opt-in bent-normal SSAO pipelines and Jiménez 2016 Ground-Truth Specular Occlusion (`GTSO`)
//! helpers for [`super::EffectComposer`].

use glam::Vec3;

use super::shaders::{
    AO_BENT_BLUR_FORMAT, AO_RAW_FORMAT, BENT_RAW_FORMAT, SSAO_BENT_BLUR_BODY_WGSL,
    SSAO_BENT_BODY_WGSL, SSAO_BENT_TEMPORAL_BODY_WGSL,
};
use super::stage::{depth_entry, fullscreen_pipeline_cached, fullscreen_shader, sampler_entry};
use crate::context::{color_target, uniform_entry};
use crate::texture::sampled_texture_entry;

/// Bytes per SSAO texel when [`super::SsaoConfig::bent_normals`] is enabled:
/// `Rgba8Unorm` raw AO + 24-bit depth (`4` B), `Rg8Unorm` raw octahedral bent normal (`2` B),
/// `Rgba8Unorm` horizontal blur intermediate (`4` B), and `Rgba8Unorm` vertical blur output (`4` B).
pub(super) const SSAO_BENT_BYTES_PER_TEXEL: u64 = 14;

/// Additional bytes per SSAO texel when both bent normals and temporal accumulation are enabled:
/// `Rgba8Unorm` history `(ao, oct_bent)` (`4` B) and `Rgba8Unorm` history depth (`4` B).
pub(super) const SSAO_BENT_TEMPORAL_EXTRA_BYTES_PER_TEXEL: u64 = 8;

/// Jiménez et al. 2016 (*"Practical Realtime Strategies for Accurate Indirect Occlusion"*)
/// Ground-Truth Specular Occlusion (`GTSO`) from `ndotv` (`N · V`), ambient visibility `ao`
/// (`0.0..=1.0`), and perceptual `roughness` (`0.04..=1.0`).
///
/// Preserves `1.0` on unoccluded surfaces (`ao == 1.0`) and `0.0` in fully closed crevices
/// (`ao == 0.0`), while strongly attenuating glossy grazing-angle Fresnel reflections in concave
/// corners.
#[inline]
#[must_use]
pub fn specular_occlusion(ndotv: f32, ao: f32, roughness: f32) -> f32 {
    if !ndotv.is_finite() || !ao.is_finite() || !roughness.is_finite() {
        return 1.0;
    }
    let nv = ndotv.clamp(0.0, 1.0);
    let v = ao.clamp(0.0, 1.0);
    let r = roughness.clamp(0.04, 1.0);
    let exponent = (-16.0 * r - 1.0).exp2();
    ((nv + v).max(1e-5).powf(exponent) - 1.0 + v).clamp(0.0, 1.0)
}

/// Combined Jiménez GTSO and spherical-cap bent-normal reflection cone visibility for reflection
/// vector `refl` against unit `bent_normal`.
#[inline]
#[must_use]
pub fn bent_specular_occlusion(
    refl: Vec3,
    bent_normal: Vec3,
    ndotv: f32,
    ao: f32,
    roughness: f32,
) -> f32 {
    let gtso = specular_occlusion(ndotv, ao, roughness);
    let v = if ao.is_finite() {
        ao.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let r = if roughness.is_finite() {
        roughness.clamp(0.04, 1.0)
    } else {
        0.5
    };
    let cos_v = (1.0 - v).max(0.0).sqrt();
    let lobe_soft = (r * r).max(0.06) + 0.14;
    let cos_rb = refl
        .normalize_or(Vec3::Y)
        .dot(bent_normal.normalize_or(Vec3::Y));
    let t = ((cos_rb - (cos_v - lobe_soft)) / lobe_soft).clamp(0.0, 1.0);
    let cone_vis = t * t * (3.0 - 2.0 * t);
    (gtso * cone_vis).clamp(0.0, 1.0)
}

/// Lazily compiled MRT trace, bilateral blur, and temporal reprojection pipelines for
/// [`super::SsaoConfig::bent_normals`].
#[derive(Debug)]
pub(super) struct SsaoBentPipelines {
    pub(super) ssao_bgl: wgpu::BindGroupLayout,
    pub(super) blur_h_bgl: wgpu::BindGroupLayout,
    pub(super) blur_v_bgl: wgpu::BindGroupLayout,
    pub(super) temporal_bgl: wgpu::BindGroupLayout,
    pub(super) ssao_pipeline: wgpu::RenderPipeline,
    pub(super) blur_h_pipeline: wgpu::RenderPipeline,
    pub(super) blur_v_pipeline: wgpu::RenderPipeline,
    pub(super) temporal_pipeline: wgpu::RenderPipeline,
}

impl SsaoBentPipelines {
    pub(super) fn new(
        device: &wgpu::Device,
        multisampled: bool,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        let trace_shader = fullscreen_shader(
            device,
            "relic-ssao-bent-trace-shader",
            Some(multisampled),
            SSAO_BENT_BODY_WGSL,
        );
        let blur_shader = fullscreen_shader(
            device,
            "relic-ssao-bent-blur-shader",
            None,
            SSAO_BENT_BLUR_BODY_WGSL,
        );
        let temporal_shader = fullscreen_shader(
            device,
            "relic-ssao-bent-temporal-shader",
            None,
            SSAO_BENT_TEMPORAL_BODY_WGSL,
        );

        let scene_depth = depth_entry(1, multisampled);
        let unfilterable_float_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };

        let ssao_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ssao-bent-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                scene_depth,
                unfilterable_float_entry(2),
            ],
        });
        let blur_h_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ssao-bent-blur-h-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                sampled_texture_entry(1),
                sampled_texture_entry(2),
                sampled_texture_entry(3),
            ],
        });
        let blur_v_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ssao-bent-blur-v-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                sampled_texture_entry(1),
                sampled_texture_entry(2),
                sampled_texture_entry(3),
            ],
        });
        let temporal_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ssao-bent-temporal-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                sampled_texture_entry(1),
                sampled_texture_entry(2),
                sampled_texture_entry(3),
                sampled_texture_entry(4),
                sampler_entry(5),
            ],
        });

        let ssao_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-ssao-bent-pl"),
            bind_group_layouts: &[Some(&ssao_bgl)],
            immediate_size: 0,
        });
        let mrt_targets = [
            color_target(AO_RAW_FORMAT, None)[0].clone(),
            color_target(BENT_RAW_FORMAT, None)[0].clone(),
        ];
        let ssao_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-ssao-bent-pipeline"),
            layout: Some(&ssao_pl),
            vertex: wgpu::VertexState {
                module: &trace_shader,
                entry_point: Some("vs_fullscreen"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &trace_shader,
                entry_point: Some("fs_ssao_bent"),
                compilation_options: Default::default(),
                targets: &mrt_targets,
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
        });

        Self {
            ssao_pipeline,
            blur_h_pipeline: fullscreen_pipeline_cached(
                device,
                "relic-ssao-bent-blur-h-pipeline",
                &blur_h_bgl,
                &blur_shader,
                "fs_ssao_blur_h_bent",
                AO_BENT_BLUR_FORMAT,
                cache,
            ),
            blur_v_pipeline: fullscreen_pipeline_cached(
                device,
                "relic-ssao-bent-blur-v-pipeline",
                &blur_v_bgl,
                &blur_shader,
                "fs_ssao_blur_v_bent",
                AO_BENT_BLUR_FORMAT,
                cache,
            ),
            temporal_pipeline: fullscreen_pipeline_cached(
                device,
                "relic-ssao-bent-temporal-pipeline",
                &temporal_bgl,
                &temporal_shader,
                "fs_ssao_temporal_bent",
                AO_BENT_BLUR_FORMAT,
                cache,
            ),
            ssao_bgl,
            blur_h_bgl,
            blur_v_bgl,
            temporal_bgl,
        }
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use super::{bent_specular_occlusion, specular_occlusion};

    #[test]
    fn gtso_preserves_open_and_closed_endpoints_and_crushes_grazing_glossy_crevices() {
        // Unoccluded surface (`ao == 1.0`) is always `1.0` even at extreme grazing incidence.
        for ndotv in [0.02, 0.15, 0.5, 1.0] {
            for roughness in [0.05, 0.25, 0.8] {
                assert!((specular_occlusion(ndotv, 1.0, roughness) - 1.0).abs() < 1e-5);
            }
        }
        // Closed crevice (`ao == 0.0`) is always `0.0`.
        assert_eq!(specular_occlusion(0.8, 0.0, 0.1), 0.0);
        assert_eq!(specular_occlusion(0.1, 0.0, 0.1), 0.0);

        // Grazing glossy crevice (`ndotv = 0.12`, `ao = 0.30`, `roughness = 0.10`) attenuates
        // much more strongly than normal incidence (`ndotv = 0.90`) or scalar `ao`.
        let grazing = specular_occlusion(0.12, 0.30, 0.10);
        let normal = specular_occlusion(0.90, 0.30, 0.10);
        assert!(
            grazing < 0.18 && grazing < normal * 0.55,
            "grazing glossy GTSO must suppress Fresnel crevice glow: grazing={grazing}, normal={normal}"
        );

        // Bent-normal cone occlusion suppresses reflections pointing into an occluding wall
        // while keeping reflections pointing out along the bent normal bright.
        let diag = std::f32::consts::FRAC_1_SQRT_2;
        let bent_n = Vec3::new(0.0, diag, diag).normalize();
        let refl_into_wall = Vec3::new(0.0, 0.25, -0.968).normalize();
        let refl_into_room = Vec3::new(0.0, diag, diag).normalize();
        let occ_wall = bent_specular_occlusion(refl_into_wall, bent_n, 0.35, 0.5, 0.12);
        let occ_open = bent_specular_occlusion(refl_into_room, bent_n, 0.35, 0.5, 0.12);
        assert!(
            occ_wall < 0.02 && occ_open > 0.35,
            "reflection into wall must be extinguished while open reflection survives: wall={occ_wall}, open={occ_open}"
        );
    }

    #[test]
    fn bent_normals_gtso_suppresses_interior_glossy_crevice_leak_while_preserving_open_surface() {
        use relic_core::{
            AmbientLight, BoxGeometry, DirectionalLight, EnvironmentConfig, EnvironmentMap, Mesh,
            PerspectiveCamera, Scene, StandardMaterial,
        };

        use crate::{
            BloomConfig, EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig, Renderer,
            SsaoConfig, TargetFormats,
        };

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (160_u32, 120_u32);
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let out_classic = OffscreenTarget::new(&gpu.device, w, h, formats);
        let out_bent = OffscreenTarget::new(&gpu.device, w, h, formats);
        let mut renderer = Renderer::new(&gpu.device, formats);

        // Bright upper-sky / dark lower-hemisphere HDR environment so roofed interior crevices
        // leak bright zenith sky reflections unless GTSO + bent-normal IBL steering intervene.
        let env = EnvironmentMap::sunset_sky(64, 32, Vec3::new(0.0, 0.85, -0.52).normalize());
        let mut scene = Scene::new()
            .with_environment(EnvironmentConfig::new(env).with_intensity(2.4))
            .with_ambient_light(AmbientLight::new(0xffffff, 0.02))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(0.0, 0.9, -0.4).normalize(), 0.0)
                    .with_cast_shadow(false),
            );
        scene.studio_fill_intensity = 0.0;

        let glossy_slate = StandardMaterial::from_hex(0x242830)
            .with_metallic(0.25)
            .with_roughness(0.10);
        let matte_wall = StandardMaterial::from_hex(0x181a1f).with_roughness(0.9);

        // Glossy floor extending from inside a dark alcove (`z < 0`) out to an open terrace (`z > 1.5`).
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(12.0, 0.4, 12.0), glossy_slate).with_xyz(0.0, -0.2, 1.0),
        );
        // Back wall (`z = -1.2`) and low ceiling overhang (`y = 1.1`) enclosing the interior crease.
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(8.0, 2.6, 0.5), matte_wall).with_xyz(0.0, 1.1, -1.25),
        );
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(8.0, 0.4, 2.8), matte_wall).with_xyz(0.0, 1.35, -0.1),
        );

        let camera = PerspectiveCamera::new(0.75, w as f32 / h as f32, 0.1, 60.0)
            .look_at(Vec3::new(0.0, 0.72, 4.4), Vec3::new(0.0, 0.15, -0.9));

        let base_post = PostProcessConfig::default()
            .with_bloom(BloomConfig::disabled())
            .without_fxaa();
        let mut comp_classic = EffectComposer::with_config(
            &gpu.device,
            w,
            h,
            1,
            base_post.with_ssao(
                SsaoConfig::default()
                    .with_half_res(true)
                    .with_radius(1.1)
                    .with_intensity(1.3)
                    .with_bent_normals(false),
            ),
        );
        let mut comp_bent = EffectComposer::with_config(
            &gpu.device,
            w,
            h,
            1,
            base_post.with_ssao(
                SsaoConfig::default()
                    .with_half_res(true)
                    .with_radius(1.1)
                    .with_intensity(1.3)
                    .with_bent_normals(true)
                    .with_specular_occlusion(1.0),
            ),
        );

        renderer.render_with_composer(
            &mut comp_classic,
            &gpu.device,
            &gpu.queue,
            &scene,
            &camera,
            &out_classic,
        );
        renderer.render_with_composer(
            &mut comp_bent,
            &gpu.device,
            &gpu.queue,
            &scene,
            &camera,
            &out_bent,
        );

        let px_classic = out_classic
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("classic readback");
        let px_bent = out_bent
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("bent readback");

        let crevice_pt = camera
            .project_to_screen(Vec3::new(0.0, 0.02, -0.88), w as f32, h as f32)
            .expect("crevice projects");
        let open_pt = camera
            .project_to_screen(Vec3::new(0.0, 0.0, 2.55), w as f32, h as f32)
            .expect("open floor projects");

        let sample_luma = |buf: &[u8], pt: [f32; 2]| -> f32 {
            let cx = pt[0].floor() as i32;
            let cy = pt[1].floor() as i32;
            let mut sum = 0.0_f32;
            let mut n = 0.0_f32;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let x = (cx + dx).clamp(0, w as i32 - 1) as u32;
                    let y = (cy + dy).clamp(0, h as i32 - 1) as u32;
                    let i = ((y * w + x) * 4) as usize;
                    sum += 0.2126 * f32::from(buf[i])
                        + 0.7152 * f32::from(buf[i + 1])
                        + 0.0722 * f32::from(buf[i + 2]);
                    n += 1.0;
                }
            }
            sum / n
        };

        let crevice_classic = sample_luma(&px_classic, crevice_pt);
        let crevice_bent = sample_luma(&px_bent, crevice_pt);
        let open_classic = sample_luma(&px_classic, open_pt);
        let open_bent = sample_luma(&px_bent, open_pt);

        assert!(
            crevice_bent < crevice_classic * 0.78,
            "GTSO + bent-normal IBL steering must suppress interior glossy crevice sky leak: classic={crevice_classic:.2}, bent={crevice_bent:.2}"
        );
        assert!(
            (open_bent - open_classic).abs() <= 3.0,
            "open unoccluded terrace floor must remain unchanged: classic={open_classic:.2}, bent={open_bent:.2}"
        );
    }

    #[test]
    fn bent_normals_1440p_paired_gpu_pass_timings() {
        use relic_core::{
            AtmosphereConfig, BoxGeometry, DirectionalLight, Mesh, PerspectiveCamera, Scene,
            SphereGeometry, StandardMaterial,
        };

        use crate::{
            EffectComposer, GpuContext, GpuContextOptions, OffscreenTarget, PostProcessConfig,
            Renderer, SsaoConfig, TargetFormats, supports_gpu_timings,
        };

        let Ok(gpu) =
            GpuContext::headless_with(GpuContextOptions::default().with_gpu_timings(true))
        else {
            return;
        };
        if !supports_gpu_timings(&gpu.device) {
            return;
        }
        let (w, h) = (2560_u32, 1440_u32);
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let out = OffscreenTarget::new(&gpu.device, w, h, formats);
        let mut renderer = Renderer::new(&gpu.device, formats);
        renderer.set_detailed_gpu_timings(&gpu.queue, true);
        renderer.set_gpu_timings(&gpu.queue, true);

        let mut scene = Scene::new()
            .with_atmosphere(AtmosphereConfig::golden_hour())
            .with_directional_light(
                DirectionalLight::new(Vec3::new(0.4, 0.25, -0.88).normalize(), 2.4)
                    .with_csm(3, 60.0)
                    .with_cast_shadow(true),
            );
        let slate = StandardMaterial::from_hex(0x232730)
            .with_metallic(0.2)
            .with_roughness(0.14);
        let bronze = StandardMaterial::from_hex(0xc89250)
            .with_metallic(0.9)
            .with_roughness(0.16);
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(20.0, 0.5, 20.0), slate).with_xyz(0.0, -0.25, 0.0),
        );
        for i in 0..8 {
            let x = -5.25 + i as f32 * 1.5;
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.8, 3.2, 0.8), bronze).with_xyz(x, 1.6, -2.5),
            );
            scene
                .add_mesh(Mesh::new(SphereGeometry::new(0.45, 24), bronze).with_xyz(x, 0.45, -1.6));
        }
        let camera = PerspectiveCamera::new(0.72, w as f32 / h as f32, 0.1, 120.0)
            .look_at(Vec3::new(0.0, 1.4, 5.2), Vec3::new(0.0, 0.9, -2.0));

        for bent in [false, true] {
            let mut composer = EffectComposer::with_config(
                &gpu.device,
                w,
                h,
                1,
                PostProcessConfig::default().with_ssao(
                    SsaoConfig::default()
                        .with_half_res(true)
                        .with_bent_normals(bent)
                        .with_specular_occlusion(1.0),
                ),
            );
            for _ in 0..8 {
                renderer.render_with_composer(
                    &mut composer,
                    &gpu.device,
                    &gpu.queue,
                    &scene,
                    &camera,
                    &out,
                );
            }
            let mut trace_ms = Vec::new();
            let mut blur_ms = Vec::new();
            let mut mip_ms = Vec::new();
            let mut occ_ms = Vec::new();
            let mut opaque_ms = Vec::new();
            for _ in 0..24 {
                renderer.render_with_composer(
                    &mut composer,
                    &gpu.device,
                    &gpu.queue,
                    &scene,
                    &camera,
                    &out,
                );
                gpu.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .expect("poll");
                if let Some(t) = renderer.gpu_timings() {
                    if let Some(v) = t.pass_ms("ssao:depth-mip") {
                        mip_ms.push(v);
                    }
                    if let Some(v) = t.pass_ms("ssao:trace") {
                        trace_ms.push(v);
                    }
                    if let Some(v) = t.pass_ms("ssao:blur") {
                        blur_ms.push(v);
                    }
                    if let Some(v) = t.pass_ms("contact shadows") {
                        occ_ms.push(v);
                    }
                    if let Some(v) = t
                        .pass_ms("scene opaque")
                        .or_else(|| t.pass_ms("scene:opaque"))
                        .or_else(|| t.pass_ms("scene"))
                    {
                        opaque_ms.push(v);
                    }
                }
            }
            let med = |mut v: Vec<f64>| -> f64 {
                if v.is_empty() {
                    return 0.0;
                }
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            };
            eprintln!(
                "[ssao_bent={bent} 2560x1440] scene_opaque={:.3} ms, ssao:depth-mip={:.3} ms, ssao:trace={:.3} ms, ssao:blur={:.3} ms, gtso_fold={:.3} ms",
                med(opaque_ms),
                med(mip_ms),
                med(trace_ms),
                med(blur_ms),
                med(occ_ms),
            );
        }
    }
}
