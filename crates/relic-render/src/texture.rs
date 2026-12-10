//! 2D RGBA8 GPU textures ([`GpuTexture2D`]), sampler modes, and the shared `@group(1)` PBR
//! material bind-group layout with `1×1` fallback maps ([`DefaultTextures`], [`MaterialBindGroup`]).

use std::ops::Deref;
use std::sync::atomic::{AtomicBool, Ordering};

/// Texture coordinate wrapping mode along the `U` and `V` axes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GpuWrapMode {
    /// Tile the texture across integer UV boundaries (`0..1` repeats).
    #[default]
    Repeat,
    /// Clamp UV coordinates to the `[0, 1]` edge texels.
    ClampToEdge,
    /// Mirror-tile the texture across integer UV boundaries.
    MirrorRepeat,
}

impl GpuWrapMode {
    /// Converts to the corresponding [`wgpu::AddressMode`].
    #[inline]
    pub const fn to_wgpu(self) -> wgpu::AddressMode {
        match self {
            Self::Repeat => wgpu::AddressMode::Repeat,
            Self::ClampToEdge => wgpu::AddressMode::ClampToEdge,
            Self::MirrorRepeat => wgpu::AddressMode::MirrorRepeat,
        }
    }
}

/// Texture minification and magnification filter mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GpuFilterMode {
    /// Bilinear filtering between neighboring texels.
    #[default]
    Linear,
    /// Nearest-neighbor point sampling.
    Nearest,
}

impl GpuFilterMode {
    /// Converts to the corresponding [`wgpu::FilterMode`].
    #[inline]
    pub const fn to_wgpu(self) -> wgpu::FilterMode {
        match self {
            Self::Linear => wgpu::FilterMode::Linear,
            Self::Nearest => wgpu::FilterMode::Nearest,
        }
    }
}

/// Descriptor for allocating and uploading a [`GpuTexture2D`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GpuTextureDesc<'a> {
    /// Optional debug label attached to the GPU texture, view, and sampler.
    pub label: Option<&'a str>,
    /// Texture width in pixels (clamped to `>= 1`).
    pub width: u32,
    /// Texture height in pixels (clamped to `>= 1`).
    pub height: u32,
    /// When `true`, uses [`wgpu::TextureFormat::Rgba8UnormSrgb`] (hardware sRGB → linear decode
    /// on sample, right for albedo and emissive maps); when `false`, uses linear
    /// [`wgpu::TextureFormat::Rgba8Unorm`] (right for tangent-space normal and roughness maps).
    pub srgb: bool,
    /// Address wrap mode on both `U` and `V`.
    pub wrap: GpuWrapMode,
    /// Minification and magnification filter mode.
    pub filter: GpuFilterMode,
}

impl<'a> GpuTextureDesc<'a> {
    /// Creates a descriptor with [`GpuWrapMode::Repeat`] and [`GpuFilterMode::Linear`].
    #[inline]
    pub const fn new(width: u32, height: u32, srgb: bool) -> Self {
        Self {
            label: None,
            width,
            height,
            srgb,
            wrap: GpuWrapMode::Repeat,
            filter: GpuFilterMode::Linear,
        }
    }

    /// Creates an sRGB-encoded color texture descriptor (`Rgba8UnormSrgb`).
    #[inline]
    pub const fn srgb(width: u32, height: u32) -> Self {
        Self::new(width, height, true)
    }

    /// Creates a linear data texture descriptor (`Rgba8Unorm`), suitable for normal and roughness maps.
    #[inline]
    pub const fn linear(width: u32, height: u32) -> Self {
        Self::new(width, height, false)
    }

    /// Sets an optional GPU debug label.
    #[inline]
    #[must_use]
    pub const fn with_label(mut self, label: &'a str) -> Self {
        self.label = Some(label);
        self
    }

    /// Sets whether texels are sRGB-encoded (`true`) or linear (`false`).
    #[inline]
    #[must_use]
    pub const fn with_srgb(mut self, srgb: bool) -> Self {
        self.srgb = srgb;
        self
    }

    /// Sets the `U`/`V` coordinate wrap mode.
    #[inline]
    #[must_use]
    pub const fn with_wrap(mut self, wrap: GpuWrapMode) -> Self {
        self.wrap = wrap;
        self
    }

    /// Sets the minification/magnification filter mode.
    #[inline]
    #[must_use]
    pub const fn with_filter(mut self, filter: GpuFilterMode) -> Self {
        self.filter = filter;
        self
    }
}

/// An RGBA8 2D GPU texture, default 2D view, and matching sampler.
#[derive(Debug)]
pub struct GpuTexture2D {
    width: u32,
    height: u32,
    srgb: bool,
    wrap: GpuWrapMode,
    filter: GpuFilterMode,
    format: wgpu::TextureFormat,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    sampler: wgpu::Sampler,
}

impl GpuTexture2D {
    /// Allocates a 2D GPU texture without uploading initial pixels yet (internal helper for
    /// pass initialization where only `device` is available prior to the first `queue` upload).
    pub(crate) fn allocate_uninitialized(device: &wgpu::Device, desc: GpuTextureDesc<'_>) -> Self {
        let width = desc.width.max(1);
        let height = desc.height.max(1);
        let format = if desc.srgb {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: desc.label,
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: desc.label,
            ..Default::default()
        });
        let addr = desc.wrap.to_wgpu();
        let flt = desc.filter.to_wgpu();
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: desc.label,
            address_mode_u: addr,
            address_mode_v: addr,
            address_mode_w: addr,
            mag_filter: flt,
            min_filter: flt,
            ..Default::default()
        });
        Self {
            width,
            height,
            srgb: desc.srgb,
            wrap: desc.wrap,
            filter: desc.filter,
            format,
            texture,
            view,
            sampler,
        }
    }

    /// Creates a 2D RGBA8 texture on the GPU and uploads `rgba` via [`wgpu::Queue::write_texture`].
    ///
    /// If `rgba.len()` does not match `width * height * 4` (after clamping dimensions to `>= 1`),
    /// missing bytes are padded with `255` and excess bytes are ignored rather than panicking.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        desc: GpuTextureDesc<'_>,
        rgba: &[u8],
    ) -> Self {
        let tex = Self::allocate_uninitialized(device, desc);
        let expected = (tex.width as usize) * (tex.height as usize) * 4;
        if rgba.len() == expected {
            tex.write_exact(queue, rgba);
        } else {
            let mut padded = vec![255_u8; expected];
            let copy_len = rgba.len().min(expected);
            padded[..copy_len].copy_from_slice(&rgba[..copy_len]);
            tex.write_exact(queue, &padded);
        }
        tex
    }

    /// Alias for [`Self::new`].
    #[inline]
    pub fn from_rgba8(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        desc: GpuTextureDesc<'_>,
        rgba: &[u8],
    ) -> Self {
        Self::new(device, queue, desc, rgba)
    }

    /// Creates a `1 × 1` solid RGBA8 texture.
    pub fn solid_rgba8(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rgba: [u8; 4],
        srgb: bool,
    ) -> Self {
        Self::new(device, queue, GpuTextureDesc::new(1, 1, srgb), &rgba)
    }

    /// Replaces the texture's RGBA8 texels when `rgba.len() == width * height * 4`.
    ///
    /// Returns `true` if the upload occurred, or `false` if `rgba` did not match the texture's
    /// dimensions.
    pub fn update_rgba8(&self, queue: &wgpu::Queue, rgba: &[u8]) -> bool {
        let expected = (self.width as usize) * (self.height as usize) * 4;
        if rgba.len() != expected {
            return false;
        }
        self.write_exact(queue, rgba);
        true
    }

    fn write_exact(&self, queue: &wgpu::Queue, rgba: &[u8]) {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * self.width),
                rows_per_image: Some(self.height),
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Width in texels.
    #[inline]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height in texels.
    #[inline]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Whether texels are sRGB-encoded (`Rgba8UnormSrgb`) rather than linear (`Rgba8Unorm`).
    #[inline]
    pub fn srgb(&self) -> bool {
        self.srgb
    }

    /// Coordinate wrap mode of [`Self::sampler`].
    #[inline]
    pub fn wrap(&self) -> GpuWrapMode {
        self.wrap
    }

    /// Filter mode of [`Self::sampler`].
    #[inline]
    pub fn filter(&self) -> GpuFilterMode {
        self.filter
    }

    /// Underlying [`wgpu::TextureFormat`].
    #[inline]
    pub fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    /// Underlying [`wgpu::Texture`].
    #[inline]
    pub fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }

    /// Default 2D [`wgpu::TextureView`].
    #[inline]
    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// Matching [`wgpu::Sampler`] configured for `(wrap, filter)`.
    #[inline]
    pub fn sampler(&self) -> &wgpu::Sampler {
        &self.sampler
    }
}

/// Bound `@group(1)` PBR material texture set (filtering sampler + albedo, normal, roughness,
/// emissive, and ambient-occlusion 2D views) ready to pass to
/// [`crate::InstancedMeshPass::draw_styled`].
#[derive(Debug)]
pub struct MaterialBindGroup {
    /// Underlying [`wgpu::BindGroup`] matching [`DefaultTextures::layout`].
    pub bind_group: wgpu::BindGroup,
}

impl MaterialBindGroup {
    /// Builds a material bind group from optional [`GpuTexture2D`] slots, falling back to
    /// `defaults` for any `None` slot and selecting the first provided texture's sampler (or
    /// `defaults`'s linear-repeat sampler when all slots are `None`).
    pub fn from_textures(
        defaults: &DefaultTextures,
        device: &wgpu::Device,
        albedo: Option<&GpuTexture2D>,
        normal: Option<&GpuTexture2D>,
        roughness: Option<&GpuTexture2D>,
        emissive: Option<&GpuTexture2D>,
    ) -> Self {
        Self::from_physical_textures(defaults, device, albedo, normal, roughness, emissive, None)
    }

    /// Builds a physical material bind group including an optional red-channel ambient-occlusion
    /// map (`binding 5`).
    pub fn from_physical_textures(
        defaults: &DefaultTextures,
        device: &wgpu::Device,
        albedo: Option<&GpuTexture2D>,
        normal: Option<&GpuTexture2D>,
        roughness: Option<&GpuTexture2D>,
        emissive: Option<&GpuTexture2D>,
        ao: Option<&GpuTexture2D>,
    ) -> Self {
        let sampler = albedo
            .or(normal)
            .or(roughness)
            .or(emissive)
            .or(ao)
            .map(GpuTexture2D::sampler);
        let bind_group = defaults.create_physical_material_bind_group(
            device,
            sampler,
            albedo.map(GpuTexture2D::view),
            normal.map(GpuTexture2D::view),
            roughness.map(GpuTexture2D::view),
            emissive.map(GpuTexture2D::view),
            ao.map(GpuTexture2D::view),
        );
        Self { bind_group }
    }

    /// Builds a material bind group from raw [`wgpu::TextureView`] slots and an optional sampler
    /// override.
    pub fn from_views(
        defaults: &DefaultTextures,
        device: &wgpu::Device,
        sampler_override: Option<&wgpu::Sampler>,
        albedo: Option<&wgpu::TextureView>,
        normal: Option<&wgpu::TextureView>,
        roughness: Option<&wgpu::TextureView>,
        emissive: Option<&wgpu::TextureView>,
    ) -> Self {
        Self::from_physical_views(
            defaults,
            device,
            sampler_override,
            albedo,
            normal,
            roughness,
            emissive,
            None,
        )
    }

    /// Builds a physical material bind group from raw [`wgpu::TextureView`] slots (including
    /// optional ambient-occlusion view `ao` at `binding 5`) and an optional sampler override.
    pub fn from_physical_views(
        defaults: &DefaultTextures,
        device: &wgpu::Device,
        sampler_override: Option<&wgpu::Sampler>,
        albedo: Option<&wgpu::TextureView>,
        normal: Option<&wgpu::TextureView>,
        roughness: Option<&wgpu::TextureView>,
        emissive: Option<&wgpu::TextureView>,
        ao: Option<&wgpu::TextureView>,
    ) -> Self {
        Self {
            bind_group: defaults.create_physical_material_bind_group(
                device,
                sampler_override,
                albedo,
                normal,
                roughness,
                emissive,
                ao,
            ),
        }
    }

    /// Borrows the underlying [`wgpu::BindGroup`].
    #[inline]
    pub fn as_bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }
}

impl Deref for MaterialBindGroup {
    type Target = wgpu::BindGroup;

    #[inline]
    fn deref(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }
}

impl AsRef<wgpu::BindGroup> for MaterialBindGroup {
    #[inline]
    fn as_ref(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }
}

pub(crate) const fn sampled_texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

/// Shared `@group(1)` PBR material [`wgpu::BindGroupLayout`], `1 × 1` fallback textures, and a
/// pre-built default [`wgpu::BindGroup`] so untextured mesh draws need zero extra allocations.
///
/// Layout bindings (`@group(1)`):
/// * `binding 0`: filtering [`wgpu::Sampler`]
/// * `binding 1`: albedo `texture_2d<f32>` (default [`Self::white_srgb`] → `vec4(1.0)`)
/// * `binding 2`: tangent-space normal `texture_2d<f32>` (default [`Self::flat_normal`] → `(0, 0, +1)`)
/// * `binding 3`: roughness `texture_2d<f32>` (default [`Self::white_linear`] → `sample.g == 1.0`)
/// * `binding 4`: emissive `texture_2d<f32>` (default [`Self::white_linear`] → `vec3(1.0)`)
/// * `binding 5`: ambient occlusion `texture_2d<f32>` (default [`Self::white_linear`] → `sample.r == 1.0`)
#[derive(Debug)]
pub struct DefaultTextures {
    /// Shared `@group(1)` material bind-group layout.
    pub layout: wgpu::BindGroupLayout,
    /// `1 × 1` opaque white sRGB texture (`[255, 255, 255, 255]`, `Rgba8UnormSrgb`).
    pub white_srgb: GpuTexture2D,
    /// `1 × 1` flat tangent-space normal texture (`[128, 128, 255, 255]`, `Rgba8Unorm`).
    pub flat_normal: GpuTexture2D,
    /// `1 × 1` white linear texture (`[255, 255, 255, 255]`, `Rgba8Unorm`) for roughness, emissive, and AO.
    pub white_linear: GpuTexture2D,
    /// Pre-built `@group(1)` bind group binding all five default fallback maps.
    pub default_bind_group: wgpu::BindGroup,
    uploaded: AtomicBool,
}

impl DefaultTextures {
    /// Creates the canonical `@group(1)` PBR material [`wgpu::BindGroupLayout`].
    pub fn create_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-material-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                sampled_texture_entry(1),
                sampled_texture_entry(2),
                sampled_texture_entry(3),
                sampled_texture_entry(4),
                sampled_texture_entry(5),
            ],
        })
    }

    /// Allocates the layout, `1 × 1` fallback textures, and default bind group without writing
    /// pixels yet; call [`Self::ensure_uploaded`] before the first draw.
    pub fn from_device(device: &wgpu::Device) -> Self {
        let layout = Self::create_bind_group_layout(device);
        let white_srgb = GpuTexture2D::allocate_uninitialized(
            device,
            GpuTextureDesc::srgb(1, 1).with_label("relic-default-white-srgb"),
        );
        let flat_normal = GpuTexture2D::allocate_uninitialized(
            device,
            GpuTextureDesc::linear(1, 1).with_label("relic-default-flat-normal"),
        );
        let white_linear = GpuTexture2D::allocate_uninitialized(
            device,
            GpuTextureDesc::linear(1, 1).with_label("relic-default-white-linear"),
        );
        let default_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-default-material-bg"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Sampler(white_srgb.sampler()),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(white_srgb.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(flat_normal.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(white_linear.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(white_linear.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(white_linear.view()),
                },
            ],
        });
        Self {
            layout,
            white_srgb,
            flat_normal,
            white_linear,
            default_bind_group,
            uploaded: AtomicBool::new(false),
        }
    }

    /// Allocates and immediately uploads all `1 × 1` fallback textures.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let mut this = Self::from_device(device);
        this.ensure_uploaded(queue);
        this
    }

    /// Uploads the `1 × 1` fallback texels once if created via [`Self::from_device`].
    pub fn ensure_uploaded(&mut self, queue: &wgpu::Queue) {
        self.ensure_uploaded_shared(queue);
    }

    pub(crate) fn ensure_uploaded_shared(&self, queue: &wgpu::Queue) {
        if self.uploaded.swap(true, Ordering::AcqRel) {
            return;
        }
        self.white_srgb.update_rgba8(queue, &[255, 255, 255, 255]);
        self.flat_normal.update_rgba8(queue, &[128, 128, 255, 255]);
        self.white_linear.update_rgba8(queue, &[255, 255, 255, 255]);
    }

    /// Pre-built `@group(1)` bind group binding all five default fallback maps.
    #[inline]
    pub fn bind_group(&self) -> &wgpu::BindGroup {
        &self.default_bind_group
    }

    /// Creates a `@group(1)` material [`wgpu::BindGroup`], substituting the `1 × 1` defaults for
    /// any `None` texture view or sampler (with default white AO at `binding 5`).
    pub fn create_material_bind_group(
        &self,
        device: &wgpu::Device,
        sampler_override: Option<&wgpu::Sampler>,
        albedo: Option<&wgpu::TextureView>,
        normal: Option<&wgpu::TextureView>,
        roughness: Option<&wgpu::TextureView>,
        emissive: Option<&wgpu::TextureView>,
    ) -> wgpu::BindGroup {
        self.create_physical_material_bind_group(
            device,
            sampler_override,
            albedo,
            normal,
            roughness,
            emissive,
            None,
        )
    }

    /// Creates a `@group(1)` physical material [`wgpu::BindGroup`] including optional red-channel
    /// ambient occlusion (`ao` at `binding 5`), substituting `1 × 1` defaults for any `None` slot.
    pub fn create_physical_material_bind_group(
        &self,
        device: &wgpu::Device,
        sampler_override: Option<&wgpu::Sampler>,
        albedo: Option<&wgpu::TextureView>,
        normal: Option<&wgpu::TextureView>,
        roughness: Option<&wgpu::TextureView>,
        emissive: Option<&wgpu::TextureView>,
        ao: Option<&wgpu::TextureView>,
    ) -> wgpu::BindGroup {
        let sampler = sampler_override.unwrap_or_else(|| self.white_srgb.sampler());
        let albedo_view = albedo.unwrap_or_else(|| self.white_srgb.view());
        let normal_view = normal.unwrap_or_else(|| self.flat_normal.view());
        let roughness_view = roughness.unwrap_or_else(|| self.white_linear.view());
        let emissive_view = emissive.unwrap_or_else(|| self.white_linear.view());
        let ao_view = ao.unwrap_or_else(|| self.white_linear.view());
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-material-bg"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(albedo_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(normal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(roughness_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(emissive_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(ao_view),
                },
            ],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texture_desc_builders_and_mode_conversions_preserve_settings() {
        let srgb = GpuTextureDesc::srgb(64, 32)
            .with_label("albedo")
            .with_wrap(GpuWrapMode::MirrorRepeat)
            .with_filter(GpuFilterMode::Nearest);
        assert_eq!(srgb.label, Some("albedo"));
        assert_eq!((srgb.width, srgb.height), (64, 32));
        assert!(srgb.srgb);
        assert_eq!(srgb.wrap.to_wgpu(), wgpu::AddressMode::MirrorRepeat);
        assert_eq!(srgb.filter.to_wgpu(), wgpu::FilterMode::Nearest);

        let lin = GpuTextureDesc::linear(16, 16).with_wrap(GpuWrapMode::ClampToEdge);
        assert!(!lin.srgb);
        assert_eq!(lin.wrap.to_wgpu(), wgpu::AddressMode::ClampToEdge);
        assert_eq!(lin.filter.to_wgpu(), wgpu::FilterMode::Linear);
    }

    #[test]
    fn gpu_texture_upload_update_and_material_maps_render_expected_pixels() {
        use glam::{Quat, Vec3};
        use relic_core::OrthographicCamera;

        use crate::{
            GpuContext, GpuLight, InstanceData, InstancedMeshPass, MeshPipelineKey,
            OffscreenTarget, SceneLighting, ShadowAtlas, TargetFormats,
        };

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let (w, h) = (64_u32, 64_u32);
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let defaults = DefaultTextures::new(&gpu.device, &gpu.queue);
        let mut atlas = ShadowAtlas::with_size(&gpu.device, 64);
        atlas.ensure_initialized(&gpu.queue);

        // Top-down orthographic camera looking straight down -Y at a 4×4 plane on Y = 0.
        let cam = OrthographicCamera::new(1.5, 1.0, 0.1, 20.0).look_at_with_up(
            Vec3::new(0.0, 5.0, 0.0),
            Vec3::ZERO,
            Vec3::NEG_Z,
        );

        // 1) Albedo texture (left texel red, right texel green) + in-place update_rgba8 to blue.
        let albedo = GpuTexture2D::new(
            &gpu.device,
            &gpu.queue,
            GpuTextureDesc::srgb(2, 1)
                .with_filter(GpuFilterMode::Nearest)
                .with_wrap(GpuWrapMode::ClampToEdge),
            &[255, 0, 0, 255, 0, 255, 0, 255],
        );
        assert!(!albedo.update_rgba8(&gpu.queue, &[255, 0, 0]));
        let mat_bg = MaterialBindGroup::from_textures(
            &defaults,
            &gpu.device,
            Some(&albedo),
            None,
            None,
            None,
        );

        let mut planes = InstancedMeshPass::planes(&gpu.device, formats, 4);
        let unlit_plane = [InstanceData::new(
            Vec3::ZERO,
            Vec3::new(4.0, 1.0, 4.0),
            Quat::IDENTITY,
            [1.0, 1.0, 1.0],
        )
        .emissive()
        .unfogged()];
        let neutral_lighting = SceneLighting::default();
        planes.upload_lit(
            &gpu.device,
            &gpu.queue,
            &cam,
            &neutral_lighting,
            atlas.dummy_view(),
            atlas.sampler(),
            &unlit_plane,
        );

        let render_once = |bg: &wgpu::BindGroup, pass_obj: &InstancedMeshPass| -> Vec<u8> {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = target.begin(&mut enc, wgpu::Color::BLACK);
                pass_obj.draw_styled(&mut pass, MeshPipelineKey::OPAQUE, Some(bg), 0..1);
            }
            gpu.queue.submit([enc.finish()]);
            target.read_rgba(&gpu.device, &gpu.queue).expect("readback")
        };

        let px_at = |rgba: &[u8], x: u32, y: u32| -> [u8; 4] {
            let idx = ((y * w + x) * 4) as usize;
            [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
        };

        let rgba = render_once(&mat_bg, &planes);
        let left = px_at(&rgba, 12, 32);
        let right = px_at(&rgba, 52, 32);
        assert!(
            left[0] > 220 && left[1] < 20,
            "left half should sample red texel, got {left:?}"
        );
        assert!(
            right[1] > 220 && right[0] < 20,
            "right half should sample green texel, got {right:?}"
        );

        assert!(albedo.update_rgba8(&gpu.queue, &[0, 0, 255, 255, 0, 0, 255, 255]));
        let rgba_blue = render_once(&mat_bg, &planes);
        let center_blue = px_at(&rgba_blue, 32, 32);
        assert!(
            center_blue[2] > 220 && center_blue[0] < 20,
            "updated albedo texture should render blue, got {center_blue:?}"
        );

        // 2) Normal map perturbation under a grazing +X directional light.
        let grazing_lighting = SceneLighting {
            ambient_intensity: 0.0,
            environment_intensity: 0.0,
            rim_intensity: 0.0,
            lights: vec![GpuLight::directional(
                Vec3::new(1.0, 0.25, 0.0),
                [1.0, 1.0, 1.0],
                1.4,
            )],
            ..SceneLighting::default()
        };
        // Plane U runs -X (u=0) -> +X (u=1), so tangent +T points along +X.
        // Normal tilted towards +T ([235, 128, 175]) faces the +X light; tilted towards -T ([20, 128, 175]) faces away.
        let normal_towards =
            GpuTexture2D::solid_rgba8(&gpu.device, &gpu.queue, [235, 128, 175, 255], false);
        let normal_away =
            GpuTexture2D::solid_rgba8(&gpu.device, &gpu.queue, [20, 128, 175, 255], false);
        let bg_towards = MaterialBindGroup::from_textures(
            &defaults,
            &gpu.device,
            None,
            Some(&normal_towards),
            None,
            None,
        );
        let bg_away = MaterialBindGroup::from_textures(
            &defaults,
            &gpu.device,
            None,
            Some(&normal_away),
            None,
            None,
        );

        let lit_plane = [InstanceData::new(
            Vec3::ZERO,
            Vec3::new(4.0, 1.0, 4.0),
            Quat::IDENTITY,
            [0.85, 0.85, 0.85],
        )
        .with_metallic(0.0)
        .with_roughness(0.6)
        .with_normal_scale(1.4)
        .unfogged()];
        planes.upload_lit(
            &gpu.device,
            &gpu.queue,
            &cam,
            &grazing_lighting,
            atlas.dummy_view(),
            atlas.sampler(),
            &lit_plane,
        );
        let px_towards = px_at(&render_once(&bg_towards, &planes), 32, 32);
        let px_away = px_at(&render_once(&bg_away, &planes), 32, 32);
        assert!(
            u16::from(px_towards[0]) > u16::from(px_away[0]) + 60,
            "normal tilted towards grazing light must be much brighter ({px_towards:?} vs {px_away:?})"
        );

        // 3) Roughness map: overhead directional light + top-down camera produce an on-axis specular peak
        //    at center that is much brighter for a glossy roughness map than a matte roughness map.
        let overhead_lighting = SceneLighting {
            ambient_intensity: 0.0,
            environment_intensity: 0.0,
            rim_intensity: 0.0,
            lights: vec![GpuLight::directional(Vec3::Y, [1.0, 1.0, 1.0], 0.6)],
            ..SceneLighting::default()
        };
        let glossy_map =
            GpuTexture2D::solid_rgba8(&gpu.device, &gpu.queue, [255, 20, 255, 255], false);
        let matte_map =
            GpuTexture2D::solid_rgba8(&gpu.device, &gpu.queue, [255, 255, 255, 255], false);
        let bg_glossy = MaterialBindGroup::from_textures(
            &defaults,
            &gpu.device,
            None,
            None,
            Some(&glossy_map),
            None,
        );
        let bg_matte = MaterialBindGroup::from_textures(
            &defaults,
            &gpu.device,
            None,
            None,
            Some(&matte_map),
            None,
        );

        let metal_plane = [InstanceData::new(
            Vec3::ZERO,
            Vec3::new(4.0, 1.0, 4.0),
            Quat::IDENTITY,
            [0.5, 0.5, 0.5],
        )
        .with_metallic(0.8)
        .with_roughness(0.85)
        .unfogged()];
        planes.upload_lit(
            &gpu.device,
            &gpu.queue,
            &cam,
            &overhead_lighting,
            atlas.dummy_view(),
            atlas.sampler(),
            &metal_plane,
        );
        let px_glossy = px_at(&render_once(&bg_glossy, &planes), 32, 32);
        let px_matte = px_at(&render_once(&bg_matte, &planes), 32, 32);
        assert!(
            px_glossy[0] > px_matte[0] + 40,
            "low-roughness map must produce a brighter GGX specular highlight ({px_glossy:?} vs {px_matte:?})"
        );
    }
}
