//! [`SdfReflectionsConfig`], uniform layout, and GPU pipeline builder for
//! [`super::SdfReflectionsStage`].

use bytemuck::{Pod, Zeroable};

use super::SDF_HALF_FORMAT;
use super::volume::MAX_SDF_LIGHTS;
use crate::color_hook::ColorHookBinding;
use crate::context::uniform_entry;
use crate::post::sdf_reflections_wgsl::{
    SDF_REFL_COMPOSITE_WGSL, SDF_REFL_FILTER_WGSL, SDF_REFL_TRACE_WGSL, SDF_REFL_UNIFORMS_WGSL,
};
use crate::post::stage::{
    depth_entry, fullscreen_pipeline, fullscreen_shader, hooked_fullscreen_shader, sampler_entry,
};
use crate::texture::sampled_texture_entry;

/// Upper bound on [`SdfReflectionsConfig::max_steps`].
pub const MAX_SDF_REFLECTION_STEPS: u32 = 128;

/// World-Space SDF + Surface Radiance Cache reflection settings for [`crate::EffectComposer`].
///
/// When enabled alongside [`crate::SsrConfig`], acts as a seamless Lumen-style hybrid fallback
/// resolving every ray that misses on-screen depth or fades near viewport borders; when enabled
/// with SSR off, provides standalone world-space glossy & mirror reflections across `360°`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfReflectionsConfig {
    /// Whether the world-space SDF reflection passes execute each frame.
    pub enabled: bool,
    /// Specular reflection radiance multiplier (default `1.0`).
    pub intensity: f32,
    /// Maximum world-space sphere-trace distance in metres (default `32.0`).
    pub max_distance: f32,
    /// Sphere-tracing step budget per ray, clamped to `4..=`[`MAX_SDF_REFLECTION_STEPS`]
    /// (default `48`).
    pub max_steps: u32,
    /// Perceptual roughness cutoff at or above which surfaces fade to base ambient/IBL
    /// (default `0.65`).
    pub roughness_cutoff: f32,
    /// Multiplier on sky / horizon fallback radiance when an SDF ray escapes scene geometry
    /// (default `1.0`; `0.0` restricts reflections strictly to hit SDF proxies).
    pub sky_fallback: f32,
    /// Enables variance-clamped temporal reflection reprojection across frames (default `true`).
    pub temporal: bool,
    /// Secondary multi-bounce diffuse GI boost at SDF reflection hit points (default `0.35`).
    pub gi_intensity: f32,
}

impl Default for SdfReflectionsConfig {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl SdfReflectionsConfig {
    /// Enabled world-space SDF reflections with balanced gallery/architectural defaults (`48`
    /// steps, `32 m` reach, `0.65` roughness cutoff, `1.0` sky fallback).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: true,
            intensity: 1.0,
            max_distance: 32.0,
            max_steps: 48,
            roughness_cutoff: 0.65,
            sky_fallback: 1.0,
            temporal: true,
            gi_intensity: 0.35,
        }
    }

    /// Disabled world-space SDF reflections (`0` ms GPU cost and `0` bytes VRAM).
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self::new().with_enabled(false)
    }

    /// Enables or disables world-space SDF reflections.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the specular reflection strength multiplier (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }

    /// Sets the maximum world-space sphere-trace distance in metres (`>= 0.5`).
    #[inline]
    #[must_use]
    pub const fn with_max_distance(mut self, max_distance: f32) -> Self {
        self.max_distance = max_distance;
        self
    }

    /// Sets the sphere-tracing step budget (`4..=`[`MAX_SDF_REFLECTION_STEPS`]).
    #[inline]
    #[must_use]
    pub const fn with_max_steps(mut self, max_steps: u32) -> Self {
        self.max_steps = max_steps;
        self
    }

    /// Sets the perceptual roughness cutoff (`0.02..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_roughness_cutoff(mut self, roughness_cutoff: f32) -> Self {
        self.roughness_cutoff = roughness_cutoff;
        self
    }

    /// Sets the sky / environment miss radiance multiplier (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_sky_fallback(mut self, sky_fallback: f32) -> Self {
        self.sky_fallback = sky_fallback;
        self
    }

    /// Enables or disables variance-clamped temporal reflection reprojection (default `true`).
    #[inline]
    #[must_use]
    pub const fn with_temporal(mut self, temporal: bool) -> Self {
        self.temporal = temporal;
        self
    }

    /// Sets the multi-bounce indirect irradiance boost evaluated at SDF hit points (`0.0..=2.0`).
    #[inline]
    #[must_use]
    pub const fn with_gi_intensity(mut self, gi_intensity: f32) -> Self {
        self.gi_intensity = gi_intensity;
        self
    }

    /// Whether the stage contributes reflections this frame.
    #[inline]
    #[must_use]
    pub fn active(&self) -> bool {
        self.enabled
            && self.intensity.is_finite()
            && self.intensity > 0.0
            && self.max_distance.is_finite()
            && self.max_distance > 0.0
            && self.roughness_cutoff.is_finite()
            && self.roughness_cutoff > 0.0
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct SdfReflectionsUniforms {
    pub(super) proj: [[f32; 4]; 4],
    pub(super) inv_proj: [[f32; 4]; 4],
    pub(super) inv_view: [[f32; 4]; 4],
    pub(super) reproject: [[f32; 4]; 4],
    pub(super) viewport: [f32; 4],
    pub(super) half_viewport: [f32; 4],
    pub(super) vol_min: [f32; 4],
    pub(super) vol_max: [f32; 4],
    pub(super) vol_inv_span: [f32; 4],
    pub(super) params: [f32; 4],
    pub(super) params2: [f32; 4],
    pub(super) temporal: [f32; 4],
    pub(super) sun_dir_intensity: [f32; 4],
    pub(super) sun_color_gi: [f32; 4],
    pub(super) sky_up: [f32; 4],
    pub(super) sky_ground: [f32; 4],
    pub(super) lights_pos_range: [[f32; 4]; MAX_SDF_LIGHTS],
    pub(super) lights_color: [[f32; 4]; MAX_SDF_LIGHTS],
}

const _: () = assert!(std::mem::size_of::<SdfReflectionsUniforms>() == 704);
const _: () = assert!(std::mem::size_of::<SdfReflectionsUniforms>().is_multiple_of(16));

#[derive(Debug)]
pub(super) struct SdfReflectionsPipelines {
    pub(super) msaa: bool,
    pub(super) hdr_format: wgpu::TextureFormat,
    pub(super) hooked: bool,
    pub(super) trace_bgl: wgpu::BindGroupLayout,
    pub(super) trace: wgpu::RenderPipeline,
    pub(super) filter_bgl: wgpu::BindGroupLayout,
    pub(super) filter: wgpu::RenderPipeline,
    pub(super) composite_bgl: wgpu::BindGroupLayout,
    pub(super) composite: wgpu::RenderPipeline,
}

impl SdfReflectionsPipelines {
    pub(super) fn build(
        device: &wgpu::Device,
        msaa: bool,
        hdr_format: wgpu::TextureFormat,
        hook: Option<&ColorHookBinding>,
    ) -> Self {
        let frag = wgpu::ShaderStages::FRAGMENT;
        let tex_3d_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: frag,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D3,
                multisampled: false,
            },
            count: None,
        };

        let trace_src = format!("{SDF_REFL_UNIFORMS_WGSL}\n{SDF_REFL_TRACE_WGSL}");
        let trace_shader = fullscreen_shader(
            device,
            "relic-sdf-refl-trace-shader",
            Some(msaa),
            &trace_src,
        );
        let filter_src = format!("{SDF_REFL_UNIFORMS_WGSL}\n{SDF_REFL_FILTER_WGSL}");
        let filter_shader = fullscreen_shader(
            device,
            "relic-sdf-refl-filter-shader",
            Some(msaa),
            &filter_src,
        );
        let composite_src = format!("{SDF_REFL_UNIFORMS_WGSL}\n{SDF_REFL_COMPOSITE_WGSL}");
        let composite_shader = hooked_fullscreen_shader(
            device,
            "relic-sdf-refl-composite-shader",
            Some(msaa),
            &composite_src,
            hook.map(|h| h.shader(0)),
        );

        let trace_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-sdf-refl-trace-bgl"),
            entries: &[
                uniform_entry(0, frag),
                depth_entry(1, msaa),
                sampled_texture_entry(2),
                sampled_texture_entry(3),
                depth_entry(4, false),
                tex_3d_entry(5),
                tex_3d_entry(6),
                tex_3d_entry(7),
                sampler_entry(8),
                sampled_texture_entry(9),
            ],
        });
        let filter_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-sdf-refl-filter-bgl"),
            entries: &[
                uniform_entry(0, frag),
                depth_entry(1, msaa),
                sampled_texture_entry(2),
                sampled_texture_entry(3),
                sampled_texture_entry(4),
                depth_entry(5, false),
                sampled_texture_entry(6),
                sampler_entry(7),
                sampled_texture_entry(8),
                depth_entry(9, false),
            ],
        });
        let composite_entries = ColorHookBinding::with_layout_entry(
            hook,
            &[
                uniform_entry(0, frag),
                depth_entry(1, msaa),
                sampled_texture_entry(2),
                sampled_texture_entry(3),
                sampled_texture_entry(4),
                sampled_texture_entry(5),
                sampled_texture_entry(6),
                depth_entry(7, false),
                sampled_texture_entry(8),
                sampled_texture_entry(9),
                sampler_entry(10),
            ],
        );
        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-sdf-refl-composite-bgl"),
            entries: &composite_entries,
        });

        Self {
            msaa,
            hdr_format,
            hooked: hook.is_some(),
            trace: fullscreen_pipeline(
                device,
                "relic-sdf-refl-trace-pipeline",
                &trace_bgl,
                &trace_shader,
                "fs_sdf_refl_trace",
                SDF_HALF_FORMAT,
            ),
            filter: fullscreen_pipeline(
                device,
                "relic-sdf-refl-filter-pipeline",
                &filter_bgl,
                &filter_shader,
                "fs_sdf_refl_filter",
                SDF_HALF_FORMAT,
            ),
            composite: fullscreen_pipeline(
                device,
                "relic-sdf-refl-composite-pipeline",
                &composite_bgl,
                &composite_shader,
                "fs_sdf_refl_composite",
                hdr_format,
            ),
            trace_bgl,
            filter_bgl,
            composite_bgl,
        }
    }
}
