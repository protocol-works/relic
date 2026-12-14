//! The `@group(1)` bindings of a material's surface detail: its packed [`relic_core::DetailMap`]
//! texture and sampler, and the uniform that holds the detail and [`relic_core::Parallax`]
//! parameters.

use bytemuck::{Pod, Zeroable};
use relic_core::{DetailMap, Parallax};
use wgpu::util::DeviceExt;

use super::GpuTexture2D;

/// `@group(1)` binding of the packed detail texture.
pub(crate) const DETAIL_BINDING: u32 = 10;
/// `@group(1)` binding of the [`SurfaceDetailUniform`].
pub(crate) const SURFACE_DETAIL_PARAMS_BINDING: u32 = 11;
/// `@group(1)` binding of the detail texture's sampler.
pub(crate) const DETAIL_SAMPLER_BINDING: u32 = 12;

/// What the lit shader's surface-detail variant reads per material: see `SurfaceDetail` in
/// `mesh/surface_detail_wgsl.rs`. All zero switches both layers off.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SurfaceDetailUniform {
    /// Detail UV scale (`xy`) and offset (`zw`) applied to the base UVs.
    pub detail_uv: [f32; 4],
    /// `x` albedo strength, `y` normal strength, `z` `1.0` when the roughness map's alpha masks
    /// the detail, `w` `1.0` when a detail texture is bound.
    pub detail: [f32; 4],
    /// `x` parallax scale in base repeats (`0.0` off), `y` minimum and `z` maximum layers.
    pub parallax: [f32; 4],
    /// `x` distance where parallax starts to fade, `y` where it is gone.
    pub parallax_fade: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<SurfaceDetailUniform>() == 64);
const _: () = assert!(std::mem::size_of::<SurfaceDetailUniform>().is_multiple_of(16));
const _: () = assert!(std::mem::align_of::<SurfaceDetailUniform>() == 4);

impl SurfaceDetailUniform {
    /// The parameters of `detail` (bound when `detail_bound`) and `parallax`; an inactive or
    /// absent layer is zeroed, so the shader skips it.
    pub fn new(detail: Option<DetailMap>, detail_bound: bool, parallax: Option<Parallax>) -> Self {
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
            uniform.parallax_fade = [start, end.max(start), 0.0, 0.0];
        }
        uniform
    }

    /// The uniform's bits, which key the bind group holding it.
    pub(crate) fn bits(&self) -> [u32; 16] {
        bytemuck::cast(*self)
    }
}

/// A [`SurfaceDetailUniform`] in a buffer, owned by the bind groups that bind it.
#[derive(Debug)]
pub struct SurfaceDetailParams {
    pub(crate) buffer: wgpu::Buffer,
}

impl SurfaceDetailParams {
    /// Uploads `uniform`.
    pub fn new(device: &wgpu::Device, uniform: &SurfaceDetailUniform) -> Self {
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-surface-detail-params"),
            contents: bytemuck::bytes_of(uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        Self { buffer }
    }

    /// Rewrites the uniform.
    pub fn set(&self, queue: &wgpu::Queue, uniform: &SurfaceDetailUniform) {
        queue.write_buffer(&self.buffer, 0, bytemuck::bytes_of(uniform));
    }
}

/// A material's surface detail bound into a `@group(1)` bind group by
/// [`super::DefaultTextures::create_surface_material_bind_group`].
#[derive(Clone, Copy, Debug)]
pub struct SurfaceDetailBinding<'a> {
    /// The packed detail texture and its sampler; `None` binds a placeholder the shader
    /// ignores (parallax alone needs none).
    pub detail: Option<(&'a wgpu::TextureView, &'a wgpu::Sampler)>,
    /// The detail and parallax parameters.
    pub params: &'a SurfaceDetailParams,
}

impl<'a> SurfaceDetailBinding<'a> {
    /// Binds `params` with no detail texture.
    pub fn new(params: &'a SurfaceDetailParams) -> Self {
        Self {
            detail: None,
            params,
        }
    }

    /// Also binds the packed detail texture `texture` with its own sampler.
    #[must_use]
    pub fn with_detail(mut self, texture: &'a GpuTexture2D) -> Self {
        self.detail = Some((texture.view(), texture.sampler()));
        self
    }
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
    }
}
