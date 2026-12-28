//! Screen-space contact shadows ([`ContactShadowConfig`]): a short depth raymarch toward the key
//! light that fills the fine crevice shadows a shadow-map texel is too coarse to resolve.
//!
//! The stage also folds SSAO into the HDR color whenever a later HDR stage (SSR, bokeh) runs, so
//! occlusion is reflected and defocused together with the surfaces it darkens.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

use super::config::SsaoConfig;
use super::contact_wgsl::{OcclusionKey, build_occlusion_wgsl};
use super::stage::{
    Attachment, StageCx, buffer_entry, depth_entry, fullscreen_pass, fullscreen_pipeline,
    sampler_bind, sampler_entry, uniform_buffer, view_entry,
};
use crate::color_hook::ColorHookBinding;
use crate::context::uniform_entry;
use crate::ibl::sampled_cube_entry;
use crate::texture::sampled_texture_entry;

/// Active scene IBL cubemaps and fallback ambient parameters supplied to `OcclusionStage` for
/// Jiménez 2016 Ground-Truth Specular Occlusion and bent-normal IBL steering.
#[derive(Clone, Debug, PartialEq)]
pub struct OcclusionIblSources {
    /// Diffuse irradiance cubemap view (`TextureViewDimension::Cube`), or `None` for analytic
    /// hemisphere fallback.
    pub irradiance_view: Option<wgpu::TextureView>,
    /// GGX prefiltered specular cubemap view (`TextureViewDimension::Cube`), or `None` for analytic
    /// fallback.
    pub prefiltered_view: Option<wgpu::TextureView>,
    /// Active cubemap IBL intensity (`0.0` selects analytic fallback).
    pub ibl_intensity: f32,
    /// World-space `+Y` rotation (radians) applied to IBL lookups.
    pub rotation_yaw: f32,
    /// Linear RGB ambient fill (`ambient_color * ambient_intensity`).
    pub ambient_rgb: [f32; 3],
    /// Analytic environment reflection scale.
    pub environment_intensity: f32,
}

/// Maximum raymarch steps of the contact-shadow pass.
pub const MAX_CONTACT_SHADOW_STEPS: u32 = 64;

/// Screen-space contact shadow settings for [`super::EffectComposer`].
///
/// The pass needs the key light direction: [`crate::Renderer`] supplies the scene's primary
/// directional light automatically, unless that light's intensity is zero; standalone composers
/// call [`super::EffectComposer::set_contact_shadow_light`]. Without a direction the pass does
/// not run.
///
/// The shadow darkens the finished HDR color of a pixel, so it also dims ambient light, other
/// lights, and regions the shadow map already shadowed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactShadowConfig {
    /// Whether the contact-shadow raymarch executes each frame.
    pub enabled: bool,
    /// Ray length toward the light in world units (default `0.4`).
    pub max_distance: f32,
    /// Assumed occluder depth thickness in world units (default `0.15`).
    pub thickness: f32,
    /// Shadow darkening strength in `0.0..=1.0` (default `0.8`).
    pub intensity: f32,
    /// Raymarch step count, clamped to `1..=`[`MAX_CONTACT_SHADOW_STEPS`] (default `16`).
    pub steps: u32,
}

impl Default for ContactShadowConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl ContactShadowConfig {
    /// Enabled contact shadows with the default ray length, thickness, and intensity.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: true,
            max_distance: 0.4,
            thickness: 0.15,
            intensity: 0.8,
            steps: 16,
        }
    }

    /// Default settings with the pass disabled.
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self::new().with_enabled(false)
    }

    /// Enables or disables contact shadows.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the ray length toward the light in world units.
    #[inline]
    #[must_use]
    pub const fn with_max_distance(mut self, max_distance: f32) -> Self {
        self.max_distance = max_distance;
        self
    }

    /// Sets the assumed occluder thickness in world units.
    #[inline]
    #[must_use]
    pub const fn with_thickness(mut self, thickness: f32) -> Self {
        self.thickness = thickness;
        self
    }

    /// Sets the shadow darkening strength (clamped to `0.0..=1.0` on upload).
    #[inline]
    #[must_use]
    pub const fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }

    /// Sets the raymarch step count.
    #[inline]
    #[must_use]
    pub const fn with_steps(mut self, steps: u32) -> Self {
        self.steps = steps;
        self
    }

    /// Whether the pass would darken anything.
    pub(super) fn active(&self) -> bool {
        self.enabled && self.intensity > 0.0 && self.max_distance > 0.0
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct OcclusionUniforms {
    proj: [[f32; 4]; 4],
    inv_proj: [[f32; 4]; 4],
    inv_view: [[f32; 4]; 4],
    /// `[width, height, 1.0 / width, 1.0 / height]`.
    viewport: [f32; 4],
    /// `xyz` = view-space unit direction toward the light, `w` = contact shadows enabled.
    light_dir: [f32; 4],
    /// `[max_distance, thickness, intensity, ao_enabled]`.
    params: [f32; 4],
    /// `[steps, multi_bounce_ao, vbgi_active, vbgi_gi_intensity]`.
    params2: [f32; 4],
    /// `[vbgi_half_res, inv_depth_sigma, ao_w, ao_h]`.
    params3: [f32; 4],
    /// `[ibl_intensity, cos_yaw, sin_yaw, gtso_strength]`.
    ibl_params: [f32; 4],
    /// `[ambient_r, ambient_g, ambient_b, env_scale]`.
    ambient_env: [f32; 4],
}

#[derive(Debug)]
struct OcclusionPipeline {
    msaa: bool,
    use_f16: bool,
    hdr_format: wgpu::TextureFormat,
    bgl: wgpu::BindGroupLayout,
    /// Per key, and per whether it calls the colour hook. All have the layout with its block.
    variants: HashMap<(OcclusionKey, bool), wgpu::RenderPipeline>,
}

impl OcclusionPipeline {
    fn new(
        device: &wgpu::Device,
        msaa: bool,
        hdr_format: wgpu::TextureFormat,
        hook: Option<&ColorHookBinding>,
    ) -> Self {
        let use_f16 = crate::context::supports_shader_f16(device);
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-occlusion-bgl"),
            entries: &ColorHookBinding::with_layout_entry(
                hook,
                &[
                    uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                    depth_entry(1, msaa),
                    sampled_texture_entry(2),
                    sampled_texture_entry(3),
                    sampler_entry(4),
                    sampled_texture_entry(5),
                    sampled_cube_entry(6),
                    sampled_cube_entry(7),
                ],
            ),
        });
        Self {
            msaa,
            use_f16,
            hdr_format,
            bgl,
            variants: HashMap::new(),
        }
    }

    fn shader(
        &self,
        device: &wgpu::Device,
        key: OcclusionKey,
        hook: Option<&ColorHookBinding>,
    ) -> wgpu::ShaderModule {
        let hook = hook.map(|hook| hook.shader(0));
        let wgsl = build_occlusion_wgsl(key, self.msaa, self.use_f16);
        crate::shader_module::create(device, "relic-occlusion-shader", &wgsl, hook, None)
    }

    fn ensure_variant(
        &mut self,
        device: &wgpu::Device,
        key: OcclusionKey,
        hook: Option<&ColorHookBinding>,
    ) {
        if self.variants.contains_key(&(key, hook.is_some())) {
            return;
        }
        let shader = self.shader(device, key, hook);
        let pipeline = fullscreen_pipeline(
            device,
            "relic-occlusion-pipeline",
            &self.bgl,
            &shader,
            "fs_occlusion",
            self.hdr_format,
        );
        self.variants.insert((key, hook.is_some()), pipeline);
    }

    /// Compiles what a frame with `key` may draw. Where a colour hook makes a difference, that is
    /// a version with it and one without, for scenes with and without values: a mere branch would
    /// change how a compiler rounds the bilateral upsample. Both at once, so that giving a scene
    /// values compiles nothing.
    fn ensure_key(
        &mut self,
        device: &wgpu::Device,
        key: OcclusionKey,
        hook: Option<&ColorHookBinding>,
    ) {
        self.ensure_variant(device, key, None);
        if key.needs_bent_gtso() && hook.is_some() {
            self.ensure_variant(device, key, hook);
        }
    }

    /// Whether [`Self::ensure_key`] has nothing left to compile.
    fn has_key(&self, key: OcclusionKey, hook: Option<&ColorHookBinding>) -> bool {
        let hooked = key.needs_bent_gtso() && hook.is_some();
        self.variants.contains_key(&(key, false))
            && (!hooked || self.variants.contains_key(&(key, true)))
    }
}

/// Compiles the occlusion variants with contact shadows, which are the longest, and creates the
/// shaders of the others.
#[cfg(test)]
pub(crate) fn compile_every_occlusion_shader(
    device: &wgpu::Device,
    msaa: bool,
    hook: Option<&ColorHookBinding>,
) {
    let mut pipeline = OcclusionPipeline::new(device, msaa, wgpu::TextureFormat::Rgba16Float, hook);
    for key in OcclusionKey::every() {
        if key.contact {
            pipeline.ensure_variant(device, key, hook);
        } else {
            pipeline.shader(device, key, hook);
        }
    }
}

/// Lazy contact-shadow + ambient-occlusion fold stage writing a full-resolution HDR color target.
#[derive(Debug)]
pub(super) struct OcclusionStage {
    ubo: wgpu::Buffer,
    _dummy_cube_tex: wgpu::Texture,
    dummy_cube_view: wgpu::TextureView,
    pipeline: Option<OcclusionPipeline>,
    out: Option<Attachment>,
    bind_group: Option<(
        Option<wgpu::TextureView>,
        Option<wgpu::TextureView>,
        wgpu::BindGroup,
    )>,
}

impl OcclusionStage {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let dummy_cube_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-occlusion-dummy-cube"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dummy_cube_view = dummy_cube_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("relic-occlusion-dummy-cube-view"),
            dimension: Some(wgpu::TextureViewDimension::Cube),
            array_layer_count: Some(6),
            ..Default::default()
        });
        Self {
            ubo: uniform_buffer::<OcclusionUniforms>(device, "relic-occlusion-ub"),
            _dummy_cube_tex: dummy_cube_tex,
            dummy_cube_view,
            pipeline: None,
            out: None,
            bind_group: None,
        }
    }

    /// Whether [`Self::ensure_pipelines`] has nothing left to compile.
    pub(super) fn is_warm(
        &self,
        hdr_format: wgpu::TextureFormat,
        msaa: bool,
        keys: &[OcclusionKey],
        hook: Option<&ColorHookBinding>,
    ) -> bool {
        self.pipeline.as_ref().is_some_and(|p| {
            p.msaa == msaa && p.hdr_format == hdr_format && keys.iter().all(|k| p.has_key(*k, hook))
        })
    }

    /// Compiles the pipelines of `keys`.
    pub(super) fn ensure_pipelines(
        &mut self,
        device: &wgpu::Device,
        hdr_format: wgpu::TextureFormat,
        msaa: bool,
        keys: &[OcclusionKey],
        hook: Option<&ColorHookBinding>,
    ) {
        let fits = |p: &OcclusionPipeline| p.msaa == msaa && p.hdr_format == hdr_format;
        if !self.pipeline.as_ref().is_some_and(fits) {
            self.bind_group = None;
            self.pipeline = None;
        }
        let pipeline = self
            .pipeline
            .get_or_insert_with(|| OcclusionPipeline::new(device, msaa, hdr_format, hook));
        for key in keys {
            pipeline.ensure_key(device, *key, hook);
        }
    }

    /// Allocates the output target and bind group, returning the stage's output color view.
    pub(super) fn prepare(
        &mut self,
        cx: &StageCx<'_>,
        color: &wgpu::TextureView,
        ao: &wgpu::TextureView,
        ao_norm: &wgpu::TextureView,
        ibl: Option<&OcclusionIblSources>,
        contact: bool,
        ao_enabled: bool,
        ssao: &SsaoConfig,
    ) -> wgpu::TextureView {
        let keys = OcclusionKey::of_frame(contact, ao_enabled, ssao);
        self.ensure_pipelines(cx.device, cx.hdr_format, cx.msaa, &keys, cx.hook_binding());
        let irr_opt = ibl.and_then(|s| s.irradiance_view.clone());
        let pref_opt = ibl.and_then(|s| s.prefiltered_view.clone());
        if cx.rebuild
            || self
                .bind_group
                .as_ref()
                .is_some_and(|(k_irr, k_pref, _)| *k_irr != irr_opt || *k_pref != pref_opt)
        {
            self.bind_group = None;
        }
        let out = self.out.get_or_insert_with(|| {
            Attachment::new(
                cx.device,
                "relic-occlusion-color",
                cx.width,
                cx.height,
                cx.hdr_format,
            )
        });
        if self.bind_group.is_none()
            && let Some(pipe) = &self.pipeline
        {
            let irr_view = irr_opt.as_ref().unwrap_or(&self.dummy_cube_view);
            let pref_view = pref_opt.as_ref().unwrap_or(&self.dummy_cube_view);
            let bg = cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-occlusion-bg"),
                layout: &pipe.bgl,
                entries: &ColorHookBinding::with_entry(
                    cx.hook_binding(),
                    &[
                        buffer_entry(0, &self.ubo),
                        view_entry(1, cx.depth),
                        view_entry(2, color),
                        view_entry(3, ao),
                        sampler_bind(4, cx.sampler),
                        view_entry(5, ao_norm),
                        view_entry(6, irr_view),
                        view_entry(7, pref_view),
                    ],
                ),
            });
            self.bind_group = Some((irr_opt, pref_opt, bg));
        }
        out.view.clone()
    }

    /// Records the occlusion pass. `light_dir_world` is the unit direction toward the key light;
    /// `None` disables the contact raymarch while still folding ambient occlusion / GTSO / VBGI.
    pub(super) fn encode(
        &self,
        cx: &StageCx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
        cfg: &ContactShadowConfig,
        light_dir_world: Option<Vec3>,
        ibl: Option<&OcclusionIblSources>,
        ao_enabled: bool,
        ssao: &SsaoConfig,
    ) {
        let (Some(pipe), Some(out), Some((_, _, bind_group))) =
            (&self.pipeline, &self.out, &self.bind_group)
        else {
            return;
        };
        let proj = cx.camera.proj_matrix();
        let view = cx.camera.view_matrix();
        let light_view = light_dir_world
            .map(|d| view.transform_vector3(d).normalize_or_zero())
            .filter(|d| cfg.active() && *d != Vec3::ZERO);
        let dir = light_view.unwrap_or(Vec3::Y);
        let vbgi_on = ao_enabled && ssao.vbgi;
        let inv_sigma = 1.0 / (ssao.radius.max(0.01) * 0.15).max(0.025);
        let res_div = ssao.resolution_divisor();
        let ao_w = cx.width.div_ceil(res_div).max(1) as f32;
        let ao_h = cx.height.div_ceil(res_div).max(1) as f32;
        let key = OcclusionKey::new(light_view.is_some(), ao_enabled, ssao);
        let hooked = key.needs_bent_gtso() && cx.active_hook_binding().is_some();
        let Some(variant_pipeline) = pipe.variants.get(&(key, hooked)) else {
            return;
        };
        let gtso_strength = if ssao.specular_occlusion.is_finite() {
            ssao.specular_occlusion.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let (ibl_intensity, cos_yaw, sin_yaw, ambient_rgb, env_scale) = if let Some(src) = ibl {
            let has_cube = src.irradiance_view.is_some() && src.prefiltered_view.is_some();
            let active_i = if has_cube {
                src.ibl_intensity.max(0.0)
            } else {
                0.0
            };
            (
                active_i,
                src.rotation_yaw.cos(),
                src.rotation_yaw.sin(),
                src.ambient_rgb.map(|c| c.max(0.0)),
                src.environment_intensity.max(0.0),
            )
        } else {
            (0.0, 1.0, 0.0, [0.15, 0.15, 0.15], 1.0)
        };
        let uniforms = OcclusionUniforms {
            proj: proj.to_cols_array_2d(),
            inv_proj: proj.inverse().to_cols_array_2d(),
            inv_view: view.inverse().to_cols_array_2d(),
            viewport: cx.viewport(),
            light_dir: [
                dir.x,
                dir.y,
                dir.z,
                if light_view.is_some() { 1.0 } else { 0.0 },
            ],
            params: [
                cfg.max_distance.max(1e-3),
                cfg.thickness.max(1e-3),
                cfg.intensity.clamp(0.0, 1.0),
                if ao_enabled { 1.0 } else { 0.0 },
            ],
            params2: [
                cfg.steps.clamp(1, MAX_CONTACT_SHADOW_STEPS) as f32,
                if ao_enabled && ssao.multi_bounce {
                    1.0
                } else {
                    0.0
                },
                if vbgi_on { 1.0 } else { 0.0 },
                if vbgi_on {
                    ssao.gi_intensity.max(0.0)
                } else {
                    0.0
                },
            ],
            params3: [
                if ao_enabled && ssao.is_downsampled() {
                    1.0
                } else {
                    0.0
                },
                inv_sigma,
                ao_w,
                ao_h,
            ],
            ibl_params: [ibl_intensity, cos_yaw, sin_yaw, gtso_strength],
            ambient_env: [ambient_rgb[0], ambient_rgb[1], ambient_rgb[2], env_scale],
        };
        crate::upload::write_buffer_maybe_belt(
            cx.queue,
            encoder,
            belt,
            &self.ubo,
            0,
            bytemuck::bytes_of(&uniforms),
        );
        fullscreen_pass(
            encoder,
            "relic-occlusion-pass",
            &out.view,
            variant_pipeline,
            bind_group,
            cx.timestamps("contact shadows"),
        );
    }

    /// Frees the screen-sized output target (the compiled pipeline stays warm).
    pub(super) fn release(&mut self) {
        self.out = None;
        self.bind_group = None;
    }

    pub(super) fn has_attachments(&self) -> bool {
        self.out.is_some()
    }

    pub(super) fn bytes(&self) -> u64 {
        self.out.as_ref().map_or(0, Attachment::bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn occlusion_uniforms_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<OcclusionUniforms>(), 304);
        assert_eq!(std::mem::size_of::<OcclusionUniforms>() % 16, 0);
    }

    #[test]
    fn disabled_or_zero_strength_contact_shadows_are_inactive() {
        assert!(ContactShadowConfig::new().active());
        assert!(!ContactShadowConfig::disabled().active());
        assert!(!ContactShadowConfig::new().with_intensity(0.0).active());
        assert!(!ContactShadowConfig::new().with_max_distance(0.0).active());
    }

    /// With a colour hook, a scene that gets values finds its variant compiled. Without one, and
    /// where no bent normals steer light, there is only the version that knows of no hook.
    #[test]
    fn both_variants_of_a_hooked_frame_are_made_at_once() {
        use crate::{
            ColorHook, EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig, Renderer,
            TargetFormats,
        };
        use relic_core::{ColorHookValues, PerspectiveCamera, Scene};

        let gpu = match GpuContext::headless() {
            Ok(gpu) => gpu,
            Err(e) => {
                eprintln!("skipping GPU test: {e}");
                return;
            }
        };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let plain = "fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> { return rgb; }";
        let hook = ColorHook::new(plain).expect("a valid hook");
        let camera = PerspectiveCamera::new(0.8, 1.0, 0.1, 10.0).into_camera();
        let target = OffscreenTarget::new(device, 32, 32, TargetFormats::default());
        for (bent, hooked, variants) in [(true, true, 2), (true, false, 1), (false, true, 1)] {
            let config = PostProcessConfig::new()
                .with_ssao(SsaoConfig::default().with_bent_normals(bent))
                .with_contact_shadows(ContactShadowConfig::new());
            let mut composer = EffectComposer::with_config(device, 32, 32, 1, config);
            let mut renderer = Renderer::new(device, composer.hdr_formats());
            renderer.set_color_hook(hooked.then(|| hook.clone()));
            let mut scene = Scene::new();
            for values in [None, Some(ColorHookValues::EMPTY)] {
                scene.set_color_hook_values(values);
                renderer.render_with_composer(
                    &mut composer,
                    device,
                    queue,
                    &scene,
                    &camera,
                    &target,
                );
                let stage = composer.lazy.occlusion.as_ref().expect("the stage ran");
                let pipeline = stage.pipeline.as_ref().expect("it has pipelines");
                // Each with and without contact shadows.
                assert_eq!(pipeline.variants.len(), 2 * variants, "bent {bent}");
            }
        }
    }
}
