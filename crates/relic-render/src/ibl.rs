//! Image-Based Lighting ([`IblCache`], [`IblEnvironment`]), fullscreen HDR environment skybox
//! ([`SkyboxPass`], [`SkyboxParams`]), and screen-space refractive transmission mip pyramid
//! ([`TransmissionGrabChain`]).
//!
//! Every convolution and pass requires only [`wgpu::Features::empty()`] and
//! [`wgpu::Limits::downlevel_defaults()`]:
//! * **Split-sum BRDF 2D LUT** (`128 × 128`, `Rgba16Float`): 64-sample Hammersley GGX Fresnel
//!   scale (`x`), Fresnel bias (`y`), and Estevez–Kulla Charlie cloth sheen directional albedo (`z`).
//! * **Prefiltered specular cubemap** (`128 × 128 × 6`, 6 roughness mip levels `0.0..=1.0`,
//!   `Rgba16Float`, [`wgpu::TextureViewDimension::Cube`]).
//! * **Diffuse irradiance cubemap** (`32 × 32 × 6`, `Rgba16Float`,
//!   [`wgpu::TextureViewDimension::Cube`]): 128-sample cosine-weighted hemisphere convolution.
//! * The samples of both convolutions read averages from the mips of a cubemap copy of the
//!   environment, up to about 13 degrees wide, so small bright lights neither speckle nor vanish.
//! * **Skybox pass** ([`SkyboxPass`]): fullscreen far-plane (`z = 1.0`, `LessEqual`,
//!   `depth_write = false`) pass with `+Y` yaw rotation, roughness-mip `background_blur`, and
//!   optional LDR filmic rolloff.
//! * **Transmission grab chain** ([`TransmissionGrabChain`]): auto-resizing 5-mip `Rgba16Float`
//!   opaque scene copy and 9-tap tent-blurred downsample pyramid for roughness-blurred screen-space
//!   refraction.

use std::collections::HashMap;
use std::sync::Mutex;

use bytemuck::{Pod, Zeroable};
use relic_core::Camera;
use wgpu::util::DeviceExt;

use crate::color_hook::ColorHookBinding;
use crate::context::{TargetFormats, color_target, uniform_entry};
use crate::shader_module::Patch;
use crate::texture::sampled_texture_entry;

mod transmission;
pub use transmission::TransmissionGrabChain;

/// Side length in texels of the shared 2D split-sum BRDF & sheen LUT (`128 × 128`).
pub const IBL_BRDF_LUT_SIZE: u32 = 128;

/// Base-mip side length in texels of each prefiltered specular cubemap face (`128 × 128`).
pub const IBL_SPECULAR_SIZE: u32 = 128;

/// Number of mip levels in the prefiltered specular cubemap (`128, 64, 32, 16, 8, 4`).
pub const IBL_SPECULAR_MIPS: u32 = 6;

/// Side length in texels of each diffuse irradiance cubemap face (`32 × 32`).
pub const IBL_IRRADIANCE_SIZE: u32 = 32;

/// Maximum number of mip levels in [`TransmissionGrabChain`] (`mip 0` full-res .. `mip 4` 1/16-res).
pub const TRANSMISSION_GRAB_MIPS: u32 = 5;

const IBL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const CUBE_FACES: u32 = 6;
/// Cube passes draw three faces at once, so two passes fill a level. Many small passes would cost
/// more than the filtering, and three attachments fit every device.
const CUBE_HALVES: u32 = 2;
const HALF_FACES: u32 = CUBE_FACES / CUBE_HALVES;
const TOTAL_BAKE_SLOTS: usize = ((IBL_SPECULAR_MIPS + 1) * CUBE_HALVES) as usize;

/// Converts a finite/non-finite `f32` into IEEE-754 binary16 (`u16` bits), clamping non-negative
/// HDR values at the maximum finite `f16` value (`65504.0`, `0x7bff`) so `Inf` or `NaN` texels can
/// never poison GPU cubemap convolutions.
pub(crate) fn f32_to_f16_clamped(value: f32) -> u16 {
    if value.is_nan() {
        return 0;
    }
    let clamped = value.clamp(-65504.0, 65504.0);
    let bits = clamped.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let mut exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x007f_ffff;

    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let sub = (mant | 0x0080_0000) >> (1 - exp);
        return sign | (((sub + 0x0000_1000) >> 13) as u16);
    }
    if exp >= 31 {
        return sign | 0x7bff;
    }
    let rounded = mant + 0x0000_1000;
    if (rounded & 0x0080_0000) != 0 {
        exp += 1;
        if exp >= 31 {
            return sign | 0x7bff;
        }
        return sign | ((exp as u16) << 10);
    }
    sign | ((exp as u16) << 10) | ((rounded >> 13) as u16)
}

pub(crate) const fn sampled_cube_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::Cube,
            multisampled: false,
        },
        count: None,
    }
}

pub(crate) fn create_trilinear_clamp_sampler(device: &wgpu::Device, label: &str) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some(label),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    })
}

fn create_cube_texture(
    device: &wgpu::Device,
    label: &str,
    size: u32,
    mip_level_count: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let s = size.max(1);
    let mips = mip_level_count.max(1);
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: s,
            height: s,
            depth_or_array_layers: CUBE_FACES,
        },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: IBL_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let cube_view = texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some(label),
        dimension: Some(wgpu::TextureViewDimension::Cube),
        base_mip_level: 0,
        mip_level_count: Some(mips),
        base_array_layer: 0,
        array_layer_count: Some(CUBE_FACES),
        ..Default::default()
    });
    (texture, cube_view)
}

fn create_cube_face_mip_view(
    texture: &wgpu::Texture,
    label: &str,
    face: u32,
    mip: u32,
) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some(label),
        dimension: Some(wgpu::TextureViewDimension::D2),
        base_mip_level: mip,
        mip_level_count: Some(1),
        base_array_layer: face,
        array_layer_count: Some(1),
        ..Default::default()
    })
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct CubeBakeUniforms {
    /// `x` = first of the three faces drawn (`0.0` or `3.0`), `y` = perceptual roughness (`0.0..=1.0`),
    /// `z` = equirectangular width, `w` = equirectangular height.
    face_roughness: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct SkyboxUniforms {
    inv_view_proj: [[f32; 4]; 4],
    inv_view_proj_right: [[f32; 4]; 4],
    /// `x` = `background_blur` (`0.0..=1.0`), `y` = `background_intensity`,
    /// `z` = `hdr_output` (`1.0` or `0.0`), `w` = `0.0`.
    params: [f32; 4],
    /// `x` = `cos(rotation_yaw)`, `y` = `sin(rotation_yaw)`, `zw` = `0.0`.
    rotation: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct GrabDownsampleUniforms {
    /// `[1.0 / src_width, 1.0 / src_height, 0.0, 0.0]`.
    inv_src_size: [f32; 4],
}

mod convolve;
mod filter;
#[cfg(test)]
mod filter_tests;
mod latlong;
mod probe;
mod shaders;
use convolve::{HalfCube, create_half_cube_pipeline, cube_halves};
use filter::{CubeFilter, FilterQuality, SourceCube};
use latlong::{EquirectMips, PROJECTION_TAPS, projected_levels};
pub(crate) use probe::{CubeProbe, ProbeBaker};
use shaders::{CUBE_FACE_WGSL, EQUIRECT_TO_CUBE_WGSL, GRAB_CHAIN_WGSL, IBL_BAKE_WGSL, SKYBOX_WGSL};

#[cfg(test)]
pub(crate) fn cross_backend_wgsl_sources() -> Vec<(&'static str, String)> {
    vec![
        ("ibl/bake", IBL_BAKE_WGSL.to_owned()),
        (
            "ibl/equirect_to_cube",
            format!(
                "const SOURCE_SIZE: f32 = {IBL_SPECULAR_SIZE}.0;\n\
                 const TAPS: u32 = {PROJECTION_TAPS}u;\n\
                 {CUBE_FACE_WGSL}{EQUIRECT_TO_CUBE_WGSL}"
            ),
        ),
        (
            "ibl/skybox",
            format!("{}\n{SKYBOX_WGSL}", crate::post::TONEMAP_AGX_WGSL),
        ),
        ("ibl/grab_chain", GRAB_CHAIN_WGSL.to_owned()),
    ]
}

fn create_fullscreen_ibl_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    fs_entry: &str,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let targets = color_target(format, None);
    create_fullscreen_targets_pipeline(device, label, layout, shader, fs_entry, &targets)
}

fn create_fullscreen_targets_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    fs_entry: &str,
    targets: &[Option<wgpu::ColorTargetState>],
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_fullscreen"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fs_entry),
            compilation_options: Default::default(),
            targets,
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

pub(crate) fn encode_brdf_lut_bake(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    dst_view: &wgpu::TextureView,
) {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("relic-ibl-brdf-lut-shader"),
        source: wgpu::ShaderSource::Wgsl(IBL_BAKE_WGSL.into()),
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-ibl-brdf-lut-pl"),
        bind_group_layouts: &[],
        immediate_size: 0,
    });
    let pipeline = create_fullscreen_ibl_pipeline(
        device,
        "relic-ibl-brdf-lut-pipeline",
        &pl,
        &shader,
        "fs_brdf_lut",
        IBL_FORMAT,
    );
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("relic-ibl-brdf-lut-pass"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: dst_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(&pipeline);
    pass.draw(0..3, 0..1);
}

fn create_brdf_lut_texture_and_cmd(
    device: &wgpu::Device,
) -> (wgpu::Texture, wgpu::TextureView, wgpu::CommandEncoder) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("relic-ibl-brdf-lut"),
        size: wgpu::Extent3d {
            width: IBL_BRDF_LUT_SIZE,
            height: IBL_BRDF_LUT_SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: IBL_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        label: Some("relic-ibl-brdf-lut-view"),
        ..Default::default()
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("relic-ibl-brdf-lut-init"),
    });
    encode_brdf_lut_bake(device, &mut encoder, &view);
    (tex, view, encoder)
}

/// Self-contained fallback IBL & transmission resources (`1 × 1 × 6` zeroed `Rgba16Float`
/// cubemaps, `128 × 128` split-sum BRDF 2D LUT, `1 × 1` black `Rgba16Float` grab texture, and
/// trilinear sampler) owned by [`crate::InstancedMeshPass`] and [`crate::SkinnedMeshPass`] so
/// draws without an active [`IblEnvironment`] require zero extra setup.
#[derive(Debug)]
pub struct DummyIbl {
    _irradiance_tex: wgpu::Texture,
    irradiance_view: wgpu::TextureView,
    _prefiltered_tex: wgpu::Texture,
    prefiltered_view: wgpu::TextureView,
    _brdf_lut_tex: wgpu::Texture,
    brdf_lut_view: wgpu::TextureView,
    _grab_tex: wgpu::Texture,
    grab_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    init_cmd: Mutex<Option<wgpu::CommandBuffer>>,
}

fn clear_black_pass(encoder: &mut wgpu::CommandEncoder, label: &str, view: &wgpu::TextureView) {
    let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
}

impl DummyIbl {
    /// Allocates fallback cubemaps, BRDF LUT, `1 × 1` black grab texture, and trilinear sampler,
    /// recording their one-time GPU clear/bake commands for submission on first [`Self::ensure_initialized`].
    pub fn new(device: &wgpu::Device) -> Self {
        let (irradiance_tex, irradiance_view) =
            create_cube_texture(device, "relic-dummy-ibl-irradiance", 1, 1);
        let (prefiltered_tex, prefiltered_view) =
            create_cube_texture(device, "relic-dummy-ibl-prefiltered", 1, 1);
        let (brdf_lut_tex, brdf_lut_view, mut encoder) = create_brdf_lut_texture_and_cmd(device);

        for face in 0..CUBE_FACES {
            let irr_face =
                create_cube_face_mip_view(&irradiance_tex, "relic-dummy-irr-face", face, 0);
            clear_black_pass(&mut encoder, "relic-dummy-irr-clear", &irr_face);
            let pref_face =
                create_cube_face_mip_view(&prefiltered_tex, "relic-dummy-pref-face", face, 0);
            clear_black_pass(&mut encoder, "relic-dummy-pref-clear", &pref_face);
        }

        let grab_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-dummy-transmission-grab"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: IBL_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let grab_view = grab_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("relic-dummy-transmission-grab-view"),
            ..Default::default()
        });
        clear_black_pass(&mut encoder, "relic-dummy-grab-clear", &grab_view);

        let sampler = create_trilinear_clamp_sampler(device, "relic-dummy-ibl-sampler");

        Self {
            _irradiance_tex: irradiance_tex,
            irradiance_view,
            _prefiltered_tex: prefiltered_tex,
            prefiltered_view,
            _brdf_lut_tex: brdf_lut_tex,
            brdf_lut_view,
            _grab_tex: grab_tex,
            grab_view,
            sampler,
            init_cmd: Mutex::new(Some(encoder.finish())),
        }
    }

    /// Flushes the one-time BRDF LUT bake and dummy cubemap/grab clears onto `queue`.
    pub fn ensure_initialized(&mut self, queue: &wgpu::Queue) {
        self.ensure_initialized_shared(queue);
    }

    /// Records the one-time BRDF LUT bake and dummy cubemap/grab clears directly onto `encoder`
    /// if not yet initialized, avoiding a separate [`wgpu::Queue::submit`].
    pub fn encode_init(&self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder) {
        let had_cmd = match self.init_cmd.lock() {
            Ok(mut guard) => guard.take().is_some(),
            Err(poisoned) => poisoned.into_inner().take().is_some(),
        };
        if !had_cmd {
            return;
        }
        encode_brdf_lut_bake(device, encoder, &self.brdf_lut_view);
        for face in 0..CUBE_FACES {
            let irr_face =
                create_cube_face_mip_view(&self._irradiance_tex, "relic-dummy-irr-face", face, 0);
            clear_black_pass(encoder, "relic-dummy-irr-clear", &irr_face);
            let pref_face =
                create_cube_face_mip_view(&self._prefiltered_tex, "relic-dummy-pref-face", face, 0);
            clear_black_pass(encoder, "relic-dummy-pref-clear", &pref_face);
        }
        clear_black_pass(encoder, "relic-dummy-grab-clear", &self.grab_view);
    }

    pub(crate) fn ensure_initialized_shared(&self, queue: &wgpu::Queue) {
        let cmd = match self.init_cmd.lock() {
            Ok(mut guard) => guard.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        };
        if let Some(cmd) = cmd {
            queue.submit([cmd]);
        }
    }

    /// `1 × 1 × 6` zeroed diffuse irradiance cubemap view (`TextureViewDimension::Cube`).
    #[inline]
    pub fn irradiance_view(&self) -> &wgpu::TextureView {
        &self.irradiance_view
    }

    /// `1 × 1 × 6` zeroed prefiltered specular cubemap view (`TextureViewDimension::Cube`).
    #[inline]
    pub fn prefiltered_view(&self) -> &wgpu::TextureView {
        &self.prefiltered_view
    }

    /// `128 × 128` `Rgba16Float` split-sum BRDF & Charlie sheen 2D LUT view.
    #[inline]
    pub fn brdf_lut_view(&self) -> &wgpu::TextureView {
        &self.brdf_lut_view
    }

    /// `1 × 1` black `Rgba16Float` 2D fallback transmission grab view.
    #[inline]
    pub fn grab_view(&self) -> &wgpu::TextureView {
        &self.grab_view
    }

    /// Trilinear `ClampToEdge` filtering sampler.
    #[inline]
    pub fn sampler(&self) -> &wgpu::Sampler {
        &self.sampler
    }
}

/// GPU-convolved Image-Based Lighting cubemap pair (6-mip `128 × 128` GGX prefiltered specular
/// cubemap + `32 × 32` diffuse irradiance cubemap + shared `128 × 128` split-sum BRDF 2D LUT).
#[derive(Debug)]
pub struct IblEnvironment {
    _prefiltered_tex: wgpu::Texture,
    prefiltered_view: wgpu::TextureView,
    _irradiance_tex: wgpu::Texture,
    irradiance_view: wgpu::TextureView,
    brdf_lut_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
}

impl IblEnvironment {
    /// Builds an [`IblEnvironment`] on the GPU from any equirectangular linear `f32` RGB image
    /// (`rgb.len() == (width * height) as usize`; shorter or empty slices are safely padded).
    pub fn from_equirectangular(
        cache: &mut IblCache,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        rgb: &[[f32; 3]],
    ) -> Self {
        cache.bake_equirectangular(device, queue, width, height, rgb)
    }

    /// `128 × 128 × 6` (`6` mips across roughness `0.0..=1.0`) prefiltered specular cubemap view
    /// (`TextureViewDimension::Cube`).
    #[inline]
    pub fn prefiltered_view(&self) -> &wgpu::TextureView {
        &self.prefiltered_view
    }

    /// `32 × 32 × 6` cosine-convolved diffuse irradiance cubemap view
    /// (`TextureViewDimension::Cube`).
    #[inline]
    pub fn irradiance_view(&self) -> &wgpu::TextureView {
        &self.irradiance_view
    }

    /// Shared `128 × 128` `Rgba16Float` split-sum GGX + Charlie sheen BRDF 2D LUT view.
    #[inline]
    pub fn brdf_lut_view(&self) -> &wgpu::TextureView {
        &self.brdf_lut_view
    }

    /// Trilinear `ClampToEdge` sampler for sampling cubemaps and the BRDF LUT.
    #[inline]
    pub fn sampler(&self) -> &wgpu::Sampler {
        &self.sampler
    }
}

#[derive(Debug)]
struct CachedIblEnv {
    env: IblEnvironment,
    last_used_frame: u64,
}

/// GPU convolution pipeline and `content_id`-keyed LRU cache for [`IblEnvironment`] maps plus the
/// shared `128 × 128` split-sum BRDF 2D LUT.
#[derive(Debug)]
pub struct IblCache {
    _brdf_lut_tex: wgpu::Texture,
    brdf_lut_view: wgpu::TextureView,
    lut_init_cmd: std::sync::Mutex<Option<wgpu::CommandBuffer>>,
    sampler: wgpu::Sampler,
    equirect_sampler: wgpu::Sampler,
    slot_bgl: wgpu::BindGroupLayout,
    equirect_bgl: wgpu::BindGroupLayout,
    project_pipeline: wgpu::RenderPipeline,
    filter: CubeFilter,
    /// Scratch cubemap every environment is filtered from.
    source: SourceCube,
    slot_buffers: [wgpu::Buffer; TOTAL_BAKE_SLOTS],
    slot_bgs: [wgpu::BindGroup; TOTAL_BAKE_SLOTS],
    equirect_mips: EquirectMips,
    environments: HashMap<u64, CachedIblEnv>,
}

impl IblCache {
    /// Compiles the BRDF LUT, projection, GGX prefilter, and diffuse irradiance pipelines on `device`
    /// and schedules the one-time `128 × 128` BRDF LUT GPU generation pass.
    pub fn new(device: &wgpu::Device) -> Self {
        rune_wgsl_gpu::install();
        let (brdf_lut_tex, brdf_lut_view, lut_enc) = create_brdf_lut_texture_and_cmd(device);
        let sampler = create_trilinear_clamp_sampler(device, "relic-ibl-trilinear-sampler");
        let equirect_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("relic-ibl-equirect-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let slot_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ibl-bake-slot-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::FRAGMENT)],
        });
        let equirect_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ibl-equirect-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                sampled_texture_entry(1),
            ],
        });
        let bake_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-ibl-bake-pl"),
            bind_group_layouts: &[Some(&slot_bgl), Some(&equirect_bgl)],
            immediate_size: 0,
        });
        let project_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-ibl-project-shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "const SOURCE_SIZE: f32 = {IBL_SPECULAR_SIZE}.0;\n\
                     const TAPS: u32 = {PROJECTION_TAPS}u;\n\
                     {CUBE_FACE_WGSL}{EQUIRECT_TO_CUBE_WGSL}"
                )
                .into(),
            ),
        });
        let project_pipeline = create_half_cube_pipeline(
            device,
            "relic-ibl-project-pipeline",
            &bake_pl,
            &project_shader,
            "fs_project",
            IBL_FORMAT,
        );
        let filter = CubeFilter::new(
            device,
            &slot_bgl,
            IBL_FORMAT,
            FilterQuality {
                specular_samples: 64,
                irradiance_samples: 128,
                captured_faces: false,
            },
        );
        // The narrowest sample of the sharpest filtered level is about one texel of this cube.
        let source = SourceCube::new(device, &filter, IBL_SPECULAR_SIZE);

        let slot_buffers = std::array::from_fn(|idx| {
            let (mip, half) = (idx as u32 / CUBE_HALVES, idx as u32 % CUBE_HALVES);
            // The last two slots are those of the irradiance.
            let roughness = (mip as f32 / (IBL_SPECULAR_MIPS - 1) as f32).min(1.0);
            let face = (half * HALF_FACES) as f32;
            let u = CubeBakeUniforms {
                face_roughness: [face, roughness, 1.0, 1.0],
            };
            let label = format!("relic-ibl-bake-slot-ub-{idx}");
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&label),
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });
        let slot_bgs = std::array::from_fn(|idx| {
            let label = format!("relic-ibl-bake-slot-bg-{idx}");
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&label),
                layout: &slot_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: slot_buffers[idx].as_entire_binding(),
                }],
            })
        });

        let _ = &slot_bgl;

        Self {
            _brdf_lut_tex: brdf_lut_tex,
            brdf_lut_view,
            lut_init_cmd: std::sync::Mutex::new(Some(lut_enc.finish())),
            sampler,
            equirect_sampler,
            slot_bgl,
            equirect_bgl,
            project_pipeline,
            filter,
            source,
            slot_buffers,
            slot_bgs,
            equirect_mips: EquirectMips::default(),
            environments: HashMap::new(),
        }
    }

    /// Submits the one-time BRDF 2D LUT generation pass if not yet flushed.
    pub fn ensure_initialized(&mut self, queue: &wgpu::Queue) {
        if let Some(cmd) = self
            .lut_init_cmd
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            queue.submit([cmd]);
        }
        let _ = (&self.slot_bgl, &self.slot_buffers);
    }

    /// Records the one-time BRDF 2D LUT generation pass directly onto `encoder` if not yet
    /// initialized, avoiding a separate [`wgpu::Queue::submit`].
    pub fn encode_init(&mut self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder) {
        if self
            .lut_init_cmd
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
            .is_some()
        {
            encode_brdf_lut_bake(device, encoder, &self.brdf_lut_view);
        }
        let _ = (&self.slot_bgl, &self.slot_buffers);
    }

    /// Shared `128 × 128` `Rgba16Float` split-sum BRDF 2D LUT view.
    #[inline]
    pub fn brdf_lut_view(&self) -> &wgpu::TextureView {
        &self.brdf_lut_view
    }

    /// Returns a previously baked [`IblEnvironment`] for `content_id` without mutating cache state.
    #[inline]
    pub(crate) fn peek_cached(&self, content_id: u64) -> Option<&IblEnvironment> {
        self.environments.get(&content_id).map(|c| &c.env)
    }

    /// Trilinear `ClampToEdge` sampler shared across IBL textures.
    #[inline]
    pub fn sampler(&self) -> &wgpu::Sampler {
        &self.sampler
    }

    /// Number of [`IblEnvironment`] maps currently cached by `content_id`.
    #[inline]
    pub fn len(&self) -> usize {
        self.environments.len()
    }

    /// Whether zero [`IblEnvironment`] maps are currently cached.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.environments.is_empty()
    }

    /// Retrieves a previously baked [`IblEnvironment`] by `content_id`.
    #[inline]
    pub fn get(&self, content_id: u64) -> Option<&IblEnvironment> {
        self.environments.get(&content_id).map(|c| &c.env)
    }

    /// Marks `content_id` as used during `frame` so [`Self::evict_stale`] retains it.
    #[inline]
    pub fn touch(&mut self, content_id: u64, frame: u64) {
        if let Some(entry) = self.environments.get_mut(&content_id) {
            entry.last_used_frame = frame;
        }
    }

    /// Evicts cached [`IblEnvironment`] cubemaps (`~1.05 MB` VRAM each) not used within the last
    /// `max_idle_frames` frames.
    pub fn evict_stale(&mut self, frame: u64, max_idle_frames: u64) {
        self.environments
            .retain(|_, entry| entry.last_used_frame.saturating_add(max_idle_frames) >= frame);
    }

    /// Evicts a cached [`IblEnvironment`] by `content_id`, returning `true` if present.
    pub fn evict(&mut self, content_id: u64) -> bool {
        self.environments.remove(&content_id).is_some()
    }

    /// Clears all cached [`IblEnvironment`] entries (retaining the shared BRDF LUT and pipelines).
    pub fn clear(&mut self) {
        self.environments.clear();
    }

    /// Returns the cached [`IblEnvironment`] for `content_id`, or uploads `(width, height, rgb)`
    /// and executes the GPU GGX + cosine cubemap convolutions on first sight.
    pub fn get_or_bake(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        content_id: u64,
        width: u32,
        height: u32,
        rgb: &[[f32; 3]],
    ) -> &IblEnvironment {
        self.get_or_bake_stamped(device, queue, content_id, width, height, rgb, 0)
    }

    /// Like [`Self::get_or_bake`], stamping `last_used_frame = frame` for [`Self::evict_stale`].
    pub fn get_or_bake_stamped(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        content_id: u64,
        width: u32,
        height: u32,
        rgb: &[[f32; 3]],
        frame: u64,
    ) -> &IblEnvironment {
        self.get_or_bake_inner(device, queue, None, content_id, width, height, rgb, frame)
    }

    /// Like [`Self::get_or_bake_stamped`], recording the BRDF LUT init and cubemap convolution
    /// passes directly onto `encoder` instead of creating a standalone submission.
    pub fn get_or_encode_bake_stamped(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        content_id: u64,
        width: u32,
        height: u32,
        rgb: &[[f32; 3]],
        frame: u64,
    ) -> &IblEnvironment {
        self.get_or_bake_inner(
            device,
            queue,
            Some(encoder),
            content_id,
            width,
            height,
            rgb,
            frame,
        )
    }

    fn get_or_bake_inner(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut encoder: Option<&mut wgpu::CommandEncoder>,
        content_id: u64,
        width: u32,
        height: u32,
        rgb: &[[f32; 3]],
        frame: u64,
    ) -> &IblEnvironment {
        if let Some(enc) = encoder.as_deref_mut() {
            self.encode_init(device, enc);
        } else {
            self.ensure_initialized(queue);
        }
        if !self.environments.contains_key(&content_id) {
            let baked = match encoder {
                Some(enc) => self.encode_bake_initialized(device, queue, enc, width, height, rgb),
                None => self.bake_initialized(device, queue, width, height, rgb),
            };
            self.environments.insert(
                content_id,
                CachedIblEnv {
                    env: baked,
                    last_used_frame: frame,
                },
            );
        } else if let Some(entry) = self.environments.get_mut(&content_id) {
            entry.last_used_frame = frame;
        }
        let brdf_lut_view = self.brdf_lut_view.clone();
        let sampler = self.sampler.clone();
        &self
            .environments
            .entry(content_id)
            .or_insert_with(|| {
                let (prefiltered_tex, prefiltered_view) =
                    create_cube_texture(device, "relic-ibl-fallback-pref", 1, 1);
                let (irradiance_tex, irradiance_view) =
                    create_cube_texture(device, "relic-ibl-fallback-irr", 1, 1);
                CachedIblEnv {
                    env: IblEnvironment {
                        _prefiltered_tex: prefiltered_tex,
                        prefiltered_view,
                        _irradiance_tex: irradiance_tex,
                        irradiance_view,
                        brdf_lut_view,
                        sampler,
                    },
                    last_used_frame: frame,
                }
            })
            .env
    }

    /// Uploads an equirectangular linear `f32` RGB slice (`width × height`) as an `Rgba16Float`
    /// 2D texture and convolves both the 6-mip `128 × 128` GGX prefiltered specular cubemap and
    /// the `32 × 32` diffuse irradiance cubemap on the GPU.
    pub fn bake_equirectangular(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        rgb: &[[f32; 3]],
    ) -> IblEnvironment {
        self.ensure_initialized(queue);
        self.bake_initialized(device, queue, width, height, rgb)
    }

    /// Like [`Self::bake_equirectangular`], recording the BRDF LUT init and cubemap convolution
    /// passes directly onto `encoder` without submitting.
    pub fn encode_bake_equirectangular(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        width: u32,
        height: u32,
        rgb: &[[f32; 3]],
    ) -> IblEnvironment {
        self.encode_init(device, encoder);
        self.encode_bake_initialized(device, queue, encoder, width, height, rgb)
    }

    fn bake_initialized(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        rgb: &[[f32; 3]],
    ) -> IblEnvironment {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-ibl-bake-encoder"),
        });
        let env = self.encode_bake_initialized(device, queue, &mut encoder, width, height, rgb);
        queue.submit([encoder.finish()]);
        env
    }

    fn encode_bake_initialized(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        width: u32,
        height: u32,
        rgb: &[[f32; 3]],
    ) -> IblEnvironment {
        let w = width.max(1);
        let h = height.max(1);
        let pixel_count = (w as usize) * (h as usize);
        let mut f16_rgba = Vec::with_capacity(pixel_count * 4);
        let one_f16 = f32_to_f16_clamped(1.0);
        let copy_pixels = rgb.len().min(pixel_count);
        for &[r, g, b] in &rgb[..copy_pixels] {
            f16_rgba.push(f32_to_f16_clamped(r.max(0.0)));
            f16_rgba.push(f32_to_f16_clamped(g.max(0.0)));
            f16_rgba.push(f32_to_f16_clamped(b.max(0.0)));
            f16_rgba.push(one_f16);
        }
        for _ in copy_pixels..pixel_count {
            f16_rgba.extend_from_slice(&[0, 0, 0, one_f16]);
        }

        // Only an image much finer than the source cube is read from coarser levels.
        let mip_level_count = projected_levels(w, h, IBL_SPECULAR_SIZE);
        let equirect_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-ibl-equirect-src"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: IBL_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &equirect_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&f16_rgba),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(8 * w),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.equirect_mips.encode(device, encoder, &equirect_tex);
        let equirect_view = equirect_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("relic-ibl-equirect-src-view"),
            ..Default::default()
        });
        let equirect_bg = self.equirect_bind_group(device, &equirect_view);
        let env = self.new_environment(device);
        self.encode_convolution(encoder, &equirect_bg, &env);
        env
    }
}

/// Appearance parameters for [`SkyboxPass`] (`rotation_yaw`, `background_blur`,
/// `background_intensity`, and `hdr_output`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkyboxParams {
    /// Rotation around `+Y` in radians (matches `SceneLighting::ibl_rotation_yaw`).
    pub rotation_yaw: f32,
    /// Backdrop roughness blur in `0.0..=1.0` (`0.0` = sharp mip 0, `1.0` = mip 5 blurred backdrop).
    pub background_blur: f32,
    /// Radiance multiplier applied to the sampled environment skybox (default `1.0`).
    pub background_intensity: f32,
    /// When `true`, preserves raw linear HDR values for [`crate::EffectComposer`]; when `false`,
    /// applies LDR filmic highlight rolloff.
    pub hdr_output: bool,
}

impl Default for SkyboxParams {
    fn default() -> Self {
        Self::new()
    }
}

impl SkyboxParams {
    /// Default sharp (`background_blur = 0.0`), unit-intensity (`1.0`), LDR-rolled-off skybox.
    #[inline]
    pub const fn new() -> Self {
        Self {
            rotation_yaw: 0.0,
            background_blur: 0.0,
            background_intensity: 1.0,
            hdr_output: false,
        }
    }

    /// Sets the `+Y` environment yaw rotation in radians.
    #[inline]
    #[must_use]
    pub const fn with_rotation_yaw(mut self, rotation_yaw: f32) -> Self {
        self.rotation_yaw = rotation_yaw;
        self
    }

    /// Sets the roughness mip blur factor (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_background_blur(mut self, background_blur: f32) -> Self {
        self.background_blur = background_blur;
        self
    }

    /// Sets the skybox radiance multiplier (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_background_intensity(mut self, background_intensity: f32) -> Self {
        self.background_intensity = background_intensity;
        self
    }

    /// Controls whether raw linear HDR (`true`) or LDR filmic rolloff (`false`) is emitted.
    #[inline]
    #[must_use]
    pub const fn with_hdr_output(mut self, hdr_output: bool) -> Self {
        self.hdr_output = hdr_output;
        self
    }
}

/// Fullscreen far-depth (`z = 1.0`, `CompareFunction::LessEqual`, `depth_write = false`) HDR
/// environment skybox pass sampling [`IblEnvironment::prefiltered_view`].
#[derive(Debug)]
pub struct SkyboxPass {
    hook: Option<ColorHookBinding>,
    formats: TargetFormats,
    multiview_mask: Option<std::num::NonZeroU32>,
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    cached_bg: Option<(wgpu::TextureView, wgpu::Sampler, wgpu::BindGroup)>,
}

/// The single-pass stereo version of [`SKYBOX_WGSL`], which finds the rays of both eyes.
fn patch_skybox_wgsl_for_multiview(src: &str) -> String {
    src.replace(
            "@location(0) ndc: vec2<f32>,",
            "@location(0) ndc: vec2<f32>,\n    @location(1) @interpolate(flat) view_index: u32,",
        )
        .replace(
            "fn vs_skybox(@builtin(vertex_index) vi: u32) -> SkyOut",
            "fn vs_skybox(@builtin(vertex_index) vi: u32, @builtin(view_index) view_index: u32) -> SkyOut",
        )
        .replace("out.ndc = ndc;", "out.ndc = ndc;\n    out.view_index = view_index;")
        .replace(
            "let near_h = u.inv_view_proj * vec4<f32>(in.ndc.x, in.ndc.y, 0.0, 1.0);\n    let far_h = u.inv_view_proj * vec4<f32>(in.ndc.x, in.ndc.y, 1.0, 1.0);",
            "var near_h: vec4<f32>;\n    var far_h: vec4<f32>;\n    if (in.view_index == 0u) {\n        near_h = u.inv_view_proj * vec4<f32>(in.ndc.x, in.ndc.y, 0.0, 1.0);\n        far_h = u.inv_view_proj * vec4<f32>(in.ndc.x, in.ndc.y, 1.0, 1.0);\n    } else {\n        near_h = u.inv_view_proj_right * vec4<f32>(in.ndc.x, in.ndc.y, 0.0, 1.0);\n        far_h = u.inv_view_proj_right * vec4<f32>(in.ndc.x, in.ndc.y, 1.0, 1.0);\n    }",
        )
}

impl SkyboxPass {
    /// Compiles the fullscreen skybox pipeline for `formats`.
    pub fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        Self::new_with_multiview(device, formats, None, None)
    }

    pub(crate) fn new_with_multiview(
        device: &wgpu::Device,
        formats: TargetFormats,
        multiview_mask: Option<std::num::NonZeroU32>,
        hook: Option<&ColorHookBinding>,
    ) -> Self {
        let src = format!("{}\n{SKYBOX_WGSL}", crate::post::TONEMAP_AGX_WGSL);
        let patch: Option<Patch<'_>> =
            multiview_mask.map(|_| &patch_skybox_wgsl_for_multiview as _);
        let shader = crate::shader_module::create(
            device,
            "relic-skybox-shader",
            &src,
            hook.map(|hook| hook.shader(0)),
            patch,
        );
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-skybox-bgl"),
            entries: &ColorHookBinding::with_layout_entry(
                hook,
                &[
                    uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    sampled_cube_entry(2),
                ],
            ),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-skybox-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = formats.create_pipeline(
            device,
            &wgpu::RenderPipelineDescriptor {
                label: Some("relic-skybox-pipeline"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_skybox"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_skybox"),
                    compilation_options: Default::default(),
                    targets: &color_target(formats.color, None),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: formats.depth_state(false, wgpu::CompareFunction::LessEqual),
                multisample: formats.multisample(),
                multiview_mask,
                cache: None,
            },
        );
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-skybox-ub"),
            contents: bytemuck::bytes_of(&SkyboxUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        Self {
            hook: hook.cloned(),
            formats,
            multiview_mask,
            bgl,
            pipeline,
            uniform_buf,
            cached_bg: None,
        }
    }

    /// Target attachment formats this skybox pass is compiled against.
    #[inline]
    pub fn formats(&self) -> TargetFormats {
        self.formats
    }

    #[inline]
    pub(crate) fn matches_target(
        &self,
        formats: TargetFormats,
        multiview_mask: Option<std::num::NonZeroU32>,
    ) -> bool {
        self.formats == formats && self.multiview_mask == multiview_mask
    }

    /// Rebuilds the skybox pipeline in place if `formats` differs from [`Self::formats`].
    pub fn ensure_formats(&mut self, device: &wgpu::Device, formats: TargetFormats) {
        self.ensure_formats_with_multiview(device, formats, self.multiview_mask);
    }

    pub(crate) fn ensure_formats_with_multiview(
        &mut self,
        device: &wgpu::Device,
        formats: TargetFormats,
        multiview_mask: Option<std::num::NonZeroU32>,
    ) {
        if self.formats != formats || self.multiview_mask != multiview_mask {
            let hook = self.hook.take();
            *self = Self::new_with_multiview(device, formats, multiview_mask, hook.as_ref());
        }
    }

    /// Uploads `camera` inverse view-projection, `params`, and binds `environment` ready for
    /// [`Self::draw`].
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        environment: &IblEnvironment,
        params: SkyboxParams,
    ) {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.prepare_with(device, &mut uploader, camera, environment, params);
    }

    pub(crate) fn prepare_with(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        camera: &Camera,
        environment: &IblEnvironment,
        params: SkyboxParams,
    ) {
        self.prepare_with_right(device, uploader, camera, None, environment, params);
    }

    pub(crate) fn prepare_with_right(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        camera: &Camera,
        right_camera: Option<&Camera>,
        environment: &IblEnvironment,
        params: SkyboxParams,
    ) {
        // A clip plane skews depth, and the shader finds each pixel's ray between the near and
        // far planes: take them from the plain frustum.
        let inv_vp = camera.unclipped_view_proj().inverse();
        let inv_vp_right = right_camera.map_or(inv_vp, |r| r.unclipped_view_proj().inverse());
        let u = SkyboxUniforms {
            inv_view_proj: inv_vp.to_cols_array_2d(),
            inv_view_proj_right: inv_vp_right.to_cols_array_2d(),
            params: [
                params.background_blur.clamp(0.0, 1.0),
                params.background_intensity.max(0.0),
                if params.hdr_output { 1.0 } else { 0.0 },
                0.0,
            ],
            rotation: [
                params.rotation_yaw.cos(),
                params.rotation_yaw.sin(),
                0.0,
                0.0,
            ],
        };
        uploader.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
        let env_view = environment.prefiltered_view();
        let env_sampler = environment.sampler();
        let cache_hit = self
            .cached_bg
            .as_ref()
            .is_some_and(|(v, s, _)| v == env_view && s == env_sampler);
        if !cache_hit {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-skybox-bg"),
                layout: &self.bgl,
                entries: &ColorHookBinding::with_entry(
                    self.hook.as_ref(),
                    &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(env_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(env_view),
                        },
                    ],
                ),
            });
            self.cached_bg = Some((env_view.clone(), env_sampler.clone(), bg));
        }
    }

    /// Records the fullscreen skybox draw into `pass` (call [`Self::prepare`] first).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        let Some((_, _, bg)) = &self.cached_bg else {
            return;
        };
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use relic_core::PerspectiveCamera;

    use super::*;
    use crate::{GpuContext, OffscreenTarget};

    #[test]
    fn ibl_gpu_uniform_structs_are_16_byte_aligned_and_f16_clamps_cleanly() {
        assert_eq!(std::mem::size_of::<CubeBakeUniforms>(), 16);
        assert_eq!(std::mem::size_of::<CubeBakeUniforms>() % 16, 0);
        assert!(std::mem::size_of::<CubeBakeUniforms>() <= 16_384);

        assert_eq!(std::mem::size_of::<SkyboxUniforms>(), 160);
        assert_eq!(std::mem::size_of::<SkyboxUniforms>() % 16, 0);
        assert!(std::mem::size_of::<SkyboxUniforms>() <= 16_384);

        assert_eq!(std::mem::size_of::<GrabDownsampleUniforms>(), 16);
        assert_eq!(std::mem::size_of::<GrabDownsampleUniforms>() % 16, 0);
        assert!(std::mem::size_of::<GrabDownsampleUniforms>() <= 16_384);

        assert_eq!(f32_to_f16_clamped(0.0), 0x0000);
        assert_eq!(f32_to_f16_clamped(1.0), 0x3c00);
        assert_eq!(f32_to_f16_clamped(2.0), 0x4000);
        assert_eq!(f32_to_f16_clamped(f32::NAN), 0x0000);
        assert_eq!(f32_to_f16_clamped(f32::INFINITY), 0x7bff);
        assert_eq!(f32_to_f16_clamped(100_000.0), 0x7bff);
    }

    #[test]
    fn skybox_pass_renders_hdr_equirect_and_background_blur_smooths_horizon() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let (w, h) = (96_u32, 96_u32);
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);

        // Build a sharp two-hemisphere HDR equirectangular map: blazing golden sky (top half)
        // above a deep dark ground (bottom half) with a razor-sharp equator horizon.
        let (eq_w, eq_h) = (64_u32, 32_u32);
        let mut pixels = Vec::with_capacity((eq_w * eq_h) as usize);
        for y in 0..eq_h {
            let color = if y < eq_h / 2 {
                [3.5, 2.2, 0.8]
            } else {
                [0.01, 0.01, 0.02]
            };
            for _ in 0..eq_w {
                pixels.push(color);
            }
        }

        let mut cache = IblCache::new(&gpu.device);
        let _ = cache.get_or_bake(&gpu.device, &gpu.queue, 42, eq_w, eq_h, &pixels);
        assert_eq!(cache.len(), 1);
        let env = cache.bake_equirectangular(&gpu.device, &gpu.queue, eq_w, eq_h, &pixels);

        let cam = PerspectiveCamera::new(1.0, 1.0, 0.1, 80.0)
            .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::new(0.0, 0.0, 0.0));
        let mut skybox = SkyboxPass::new(&gpu.device, formats);

        let render_sky = |sky: &mut SkyboxPass, blur: f32| -> Vec<u8> {
            sky.prepare(
                &gpu.device,
                &gpu.queue,
                &cam,
                &env,
                SkyboxParams::new().with_background_blur(blur),
            );
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = target.begin(&mut enc, wgpu::Color::BLACK);
                sky.draw(&mut pass);
            }
            gpu.queue.submit([enc.finish()]);
            target.read_rgba(&gpu.device, &gpu.queue).expect("readback")
        };

        let sharp = render_sky(&mut skybox, 0.0);
        let blurred = render_sky(&mut skybox, 0.9);

        let luma_at = |rgba: &[u8], x: u32, y: u32| -> f32 {
            let i = ((y * w + x) * 4) as usize;
            0.2126 * f32::from(rgba[i])
                + 0.7152 * f32::from(rgba[i + 1])
                + 0.0722 * f32::from(rgba[i + 2])
        };

        // Top of frame looks into +Y bright golden sky; bottom looks into -Y dark ground.
        assert!(luma_at(&sharp, 48, 10) > 200.0);
        assert!(luma_at(&sharp, 48, 86) < 35.0);

        // Immediately straddling the horizon (y = 46 vs y = 50), blur = 0.9 must reduce contrast
        // significantly compared to sharp mip 0.
        let sharp_horizon_jump = (luma_at(&sharp, 48, 45) - luma_at(&sharp, 48, 51)).abs();
        let blurred_horizon_jump = (luma_at(&blurred, 48, 45) - luma_at(&blurred, 48, 51)).abs();
        assert!(
            blurred_horizon_jump < sharp_horizon_jump * 0.65,
            "blur=0.9 must smooth horizon contrast (sharp={sharp_horizon_jump:.1}, blurred={blurred_horizon_jump:.1})"
        );

        // Also exercise TransmissionGrabChain 5-mip capture without GPU validation errors.
        let mut grab = TransmissionGrabChain::new(&gpu.device, 32, 32);
        let mut grab_enc = gpu.device.create_command_encoder(&Default::default());
        grab.capture_target(&gpu.device, &gpu.queue, &mut grab_enc, &target);
        gpu.queue.submit([grab_enc.finish()]);
        assert_eq!((grab.width(), grab.height()), (w, h));
        assert_eq!(grab.mip_count(), 5);
    }

    #[test]
    fn single_encoder_ibl_and_dummy_init_bakes_without_extra_submits() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let mut cache = IblCache::new(&gpu.device);
        let dummy = DummyIbl::new(&gpu.device);
        let rgb = vec![[1.0_f32, 0.5, 0.25]; 16 * 8];

        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("single-encoder-ibl-test"),
            });
        dummy.encode_init(&gpu.device, &mut enc);
        let env =
            cache.get_or_encode_bake_stamped(&gpu.device, &gpu.queue, &mut enc, 42, 16, 8, &rgb, 1);
        let mut sky = SkyboxPass::new(&gpu.device, TargetFormats::default());
        let camera = PerspectiveCamera::new(1.0, 1.0, 0.1, 100.0).look_at(Vec3::Z, Vec3::ZERO);
        sky.prepare(&gpu.device, &gpu.queue, &camera, env, SkyboxParams::new());
        let target = OffscreenTarget::new(&gpu.device, 32, 32, TargetFormats::default());
        {
            let mut pass = target.begin(&mut enc, wgpu::Color::BLACK);
            sky.draw(&mut pass);
        }
        gpu.queue.submit([enc.finish()]);

        assert_eq!(cache.len(), 1);
        let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        assert!(
            rgba.as_chunks::<4>().0.iter().any(|px| px[0] > 100),
            "single-encoder IBL bake + skybox draw should produce warm pixels"
        );
    }
}
