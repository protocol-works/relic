//! The `@group(2)` bind group of a material's surface detail: its packed
//! [`relic_core::DetailMap`] texture and sampler, and the uniform that holds the detail and
//! [`relic_core::Parallax`] parameters. Only the lit shader's surface-detail variant binds it, so
//! every other pipeline keeps the `@group(1)` material layout and its texture count.

use bytemuck::{Pod, Zeroable};
use relic_core::{DetailMap, MaterialLayer, Parallax, SurfaceWeathering};
use wgpu::util::DeviceExt;

use super::GpuTexture2D;

/// Binding of the packed detail texture.
const DETAIL_BINDING: u32 = 0;
/// Binding of the [`SurfaceDetailUniform`].
const PARAMS_BINDING: u32 = 1;
/// Binding of the detail texture's sampler.
const SAMPLER_BINDING: u32 = 2;

/// What the lit shader's surface-detail variant reads per material: see `SurfaceDetail` in
/// `mesh/surface_detail_wgsl.rs`. All zero switches both layers off.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub(crate) struct SurfaceDetailUniform {
    /// Detail UV scale (`xy`) and offset (`zw`) applied to the base UVs.
    pub(crate) detail_uv: [f32; 4],
    /// `x` albedo strength, `y` normal strength, `z` `1.0` when the roughness map's alpha masks
    /// the detail, `w` `1.0` when a detail texture is bound.
    pub(crate) detail: [f32; 4],
    /// `x` parallax scale in base repeats (`0.0` off), `y` minimum and `z` maximum layers,
    /// `w` `1.0` when Mikkelsen 3-tap hex-tiling anti-repetition is enabled.
    pub(crate) parallax: [f32; 4],
    /// `x` distance where parallax starts to fade, `y` where it is gone.
    pub(crate) parallax_fade: [f32; 4],
    /// Procedural weathering linear RGB deposit color (`xyz`) and coverage amount (`w`).
    pub(crate) weather_color_amount: [f32; 4],
    /// `[slope_min, slope_sharpness, height_min, height_fade]`.
    pub(crate) weather_slope_height: [f32; 4],
    /// `[noise_scale, noise_strength, roughness, cavity_bias]`.
    pub(crate) weather_noise_rough_cavity: [f32; 4],
    /// Secondary height-contrasted PBR layer linear RGB (`xyz`) and coverage (`w`).
    pub(crate) layer_color_coverage: [f32; 4],
    /// `[roughness, metallic, blend_mode_id, blend_contrast]`.
    pub(crate) layer_pbr_mode: [f32; 4],
    /// `[slope_threshold, height_span, noise_scale, noise_strength]`.
    pub(crate) layer_spatial: [f32; 4],
    /// `[normal_flatten, wetness_boost, 0.0, 0.0]`.
    pub(crate) layer_surface: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<SurfaceDetailUniform>() == 176);
const _: () = assert!(std::mem::size_of::<SurfaceDetailUniform>().is_multiple_of(16));
const _: () = assert!(std::mem::align_of::<SurfaceDetailUniform>() == 4);

impl SurfaceDetailUniform {
    /// The parameters of `detail` (bound when `detail_bound`) and `parallax`; an inactive or
    /// absent layer is zeroed, so the shader skips it.
    pub(crate) fn new(
        detail: Option<DetailMap>,
        detail_bound: bool,
        parallax: Option<Parallax>,
    ) -> Self {
        let mut uniform = Self::default();
        if let Some(d) = detail.filter(|d| d.is_active() && detail_bound) {
            let finite = |v: f32| if v.is_finite() { v } else { 0.0 };
            uniform.detail_uv = [
                finite(d.uv_scale[0]),
                finite(d.uv_scale[1]),
                finite(d.uv_offset[0]),
                finite(d.uv_offset[1]),
            ];
            uniform.detail = [
                finite(d.albedo_strength).clamp(0.0, 1.0),
                finite(d.normal_strength).clamp(0.0, 1.0),
                if d.masked { 1.0 } else { 0.0 },
                1.0,
            ];
        }
        if let Some(p) = parallax.filter(Parallax::is_active) {
            let (min, max) = p.step_range();
            uniform.parallax = [p.scale, min as f32, max as f32, 0.0];
            let start = if p.fade_start.is_finite() {
                p.fade_start
            } else {
                f32::MAX
            };
            let end = if p.fade_end.is_finite() {
                p.fade_end
            } else {
                f32::MAX
            };
            // As in `Parallax::fade_at`, an end not past the start cuts the effect off there.
            uniform.parallax_fade = [start, end, 0.0, 0.0];
        }
        uniform
    }

    /// Enables or disables Mikkelsen 3-tap hex-tiling anti-repetition (`parallax.w`).
    #[inline]
    pub(crate) const fn with_hex_tiling(mut self, enabled: bool) -> Self {
        self.parallax[3] = if enabled { 1.0 } else { 0.0 };
        self
    }

    /// Packs an optional procedural world-space [`SurfaceWeathering`] layer.
    #[inline]
    pub(crate) fn with_weathering(mut self, weathering: Option<SurfaceWeathering>) -> Self {
        if let Some(w) = weathering.filter(SurfaceWeathering::is_active) {
            let fin = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
            self.weather_color_amount = [
                fin(w.color[0], 0.5).max(0.0),
                fin(w.color[1], 0.5).max(0.0),
                fin(w.color[2], 0.5).max(0.0),
                fin(w.amount, 0.0).clamp(0.0, 1.0),
            ];
            self.weather_slope_height = [
                fin(w.slope_min, 0.25).clamp(-1.0, 1.0),
                fin(w.slope_sharpness, 0.25).clamp(0.02, 1.0),
                fin(w.height_min, 0.0),
                fin(w.height_fade, 0.0),
            ];
            self.weather_noise_rough_cavity = [
                fin(w.noise_scale, 2.5).clamp(0.05, 64.0),
                fin(w.noise_strength, 0.45).clamp(0.0, 1.0),
                fin(w.roughness, 0.85).clamp(0.04, 1.0),
                fin(w.cavity_bias, 0.35).clamp(0.0, 1.0),
            ];
        }
        self
    }

    /// Packs an optional secondary height-contrasted PBR [`MaterialLayer`].
    #[inline]
    pub(crate) fn with_material_layer(mut self, layer: Option<MaterialLayer>) -> Self {
        if let Some(l) = layer.filter(MaterialLayer::is_active) {
            let fin = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
            self.layer_color_coverage = [
                fin(l.color[0], 0.5).max(0.0),
                fin(l.color[1], 0.5).max(0.0),
                fin(l.color[2], 0.5).max(0.0),
                fin(l.coverage, 0.0).clamp(0.0, 1.0),
            ];
            self.layer_pbr_mode = [
                fin(l.roughness, 0.5).clamp(0.04, 1.0),
                fin(l.metallic, 0.0).clamp(0.0, 1.0),
                l.blend_mode.shader_id() as f32,
                fin(l.blend_contrast, 0.75).clamp(0.0, 1.0),
            ];
            let span = fin(l.height_span, 1.0);
            self.layer_spatial = [
                fin(l.slope_threshold, 0.25),
                if span.abs() > 1e-4 { span } else { 1.0 },
                fin(l.noise_scale, 0.0).clamp(0.0, 128.0),
                fin(l.noise_strength, 0.42).clamp(0.0, 1.0),
            ];
            self.layer_surface = [
                fin(l.normal_flatten, 0.55).clamp(0.0, 1.0),
                fin(l.wetness_boost, 0.0).clamp(0.0, 1.0),
                0.0,
                0.0,
            ];
        }
        self
    }

    /// The uniform's bits, which key the bind group holding it.
    pub(crate) fn bits(&self) -> [u32; 44] {
        bytemuck::cast(*self)
    }
}

/// A [`SurfaceDetailUniform`] in a buffer, owned by the bind group that binds it.
#[derive(Debug)]
pub(crate) struct SurfaceDetailParams {
    buffer: wgpu::Buffer,
}

impl SurfaceDetailParams {
    /// Uploads `uniform`.
    pub(crate) fn new(device: &wgpu::Device, uniform: &SurfaceDetailUniform) -> Self {
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-surface-detail-params"),
            contents: bytemuck::bytes_of(uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        Self { buffer }
    }

    /// Rewrites the uniform in place.
    pub(crate) fn set(&self, queue: &wgpu::Queue, uniform: &SurfaceDetailUniform) {
        queue.write_buffer(&self.buffer, 0, bytemuck::bytes_of(uniform));
    }
}

/// What a surface-detail bind group binds.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SurfaceDetailBinding<'a> {
    /// The packed detail texture; `None` binds `placeholder`, which the shader ignores
    /// (parallax alone needs no detail texture).
    pub(crate) detail: Option<&'a GpuTexture2D>,
    /// Bound when there is no detail texture.
    pub(crate) placeholder: &'a GpuTexture2D,
    /// The detail and parallax parameters.
    pub(crate) params: &'a SurfaceDetailParams,
}

/// The `@group(2)` layout of the surface-detail bind group.
pub(crate) fn create_surface_detail_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("relic-surface-detail-bgl"),
        entries: &[
            super::sampled_texture_entry(DETAIL_BINDING),
            crate::context::uniform_entry(PARAMS_BINDING, wgpu::ShaderStages::FRAGMENT),
            wgpu::BindGroupLayoutEntry {
                binding: SAMPLER_BINDING,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    })
}

/// A surface-detail bind group of `layout` (see [`create_surface_detail_layout`]).
pub(crate) fn create_surface_detail_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    binding: SurfaceDetailBinding<'_>,
) -> wgpu::BindGroup {
    let texture = binding.detail.unwrap_or(binding.placeholder);
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("relic-surface-detail-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: DETAIL_BINDING,
                resource: wgpu::BindingResource::TextureView(texture.view()),
            },
            wgpu::BindGroupEntry {
                binding: PARAMS_BINDING,
                resource: binding.params.buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: SAMPLER_BINDING,
                resource: wgpu::BindingResource::Sampler(texture.sampler()),
            },
        ],
    })
}

#[cfg(test)]
mod tests {
    use relic_core::TextureId;

    use super::*;

    #[test]
    fn absent_or_inactive_layers_are_zeroed() {
        assert_eq!(
            SurfaceDetailUniform::new(None, false, None),
            SurfaceDetailUniform::default()
        );
        let detail = DetailMap::new(TextureId::from_raw(1));
        // A detail map whose texture is not bound changes nothing.
        assert_eq!(
            SurfaceDetailUniform::new(Some(detail), false, Some(Parallax::new(0.0))),
            SurfaceDetailUniform::default()
        );
    }

    #[test]
    fn layers_carry_their_parameters() {
        let detail = DetailMap::new(TextureId::from_raw(1))
            .with_uv_scale(8.0, 6.0)
            .with_uv_offset(0.25, 0.5)
            .with_albedo_strength(0.5)
            .with_normal_strength(2.0)
            .with_mask(true);
        let parallax = Parallax::new(0.05)
            .with_steps(4, 100)
            .with_fade(3.0, f32::INFINITY);
        let u = SurfaceDetailUniform::new(Some(detail), true, Some(parallax));
        assert_eq!(u.detail_uv, [8.0, 6.0, 0.25, 0.5]);
        assert_eq!(u.detail, [0.5, 1.0, 1.0, 1.0]);
        assert_eq!(u.parallax, [0.05, 4.0, 64.0, 0.0]);
        assert_eq!(u.parallax_fade, [3.0, f32::MAX, 0.0, 0.0]);
        // A fade that ends before it starts is kept, so the shader cuts off where the CPU
        // reference does.
        let early = Parallax::new(0.05).with_fade(10.0, 5.0);
        let u = SurfaceDetailUniform::new(None, false, Some(early));
        assert_eq!(u.parallax_fade, [10.0, 5.0, 0.0, 0.0]);

        let moss = MaterialLayer::moss(0.85)
            .with_metallic(0.12)
            .with_wetness_boost(0.35);
        let u_layer = SurfaceDetailUniform::default().with_material_layer(Some(moss));
        assert!((u_layer.layer_color_coverage[3] - 0.85).abs() < 1e-6);
        assert!((u_layer.layer_pbr_mode[1] - 0.12).abs() < 1e-6);
        assert!((u_layer.layer_surface[1] - 0.35).abs() < 1e-6);
        assert_eq!(
            SurfaceDetailUniform::default().with_material_layer(Some(MaterialLayer::moss(0.0))),
            SurfaceDetailUniform::default()
        );
    }
}
