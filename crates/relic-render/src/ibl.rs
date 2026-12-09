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
//! * **Skybox pass** ([`SkyboxPass`]): fullscreen far-plane (`z = 1.0`, `LessEqual`,
//!   `depth_write = false`) pass with `+Y` yaw rotation, roughness-mip `background_blur`, and
//!   optional LDR filmic rolloff.
//! * **Transmission grab chain** ([`TransmissionGrabChain`]): auto-resizing 5-mip `Rgba16Float`
//!   opaque scene copy and 9-tap tent-blurred downsample pyramid for roughness-blurred screen-space
//!   refraction.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use relic_core::Camera;
use wgpu::util::DeviceExt;

use crate::context::{TargetFormats, color_target, uniform_entry};
use crate::target::OffscreenTarget;
use crate::texture::sampled_texture_entry;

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
const TOTAL_BAKE_SLOTS: usize = ((IBL_SPECULAR_MIPS + 1) * CUBE_FACES) as usize;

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
    /// `x` = face index (`0.0..=5.0`), `y` = perceptual roughness (`0.0..=1.0`),
    /// `z` = equirectangular width, `w` = equirectangular height.
    face_roughness: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct SkyboxUniforms {
    inv_view_proj: [[f32; 4]; 4],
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

const IBL_BAKE_WGSL: &str = r#"
const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

struct FsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> FsOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var out: FsOut;
    out.position = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

fn radical_inverse_vdc(bits_in: u32) -> f32 {
    var bits = (bits_in << 16u) | (bits_in >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return f32(bits) * 2.3283064365386963e-10;
}

fn hammersley(i: u32, n: u32) -> vec2<f32> {
    return vec2<f32>(f32(i) / f32(n), radical_inverse_vdc(i));
}

fn importance_sample_ggx(xi: vec2<f32>, roughness: f32) -> vec3<f32> {
    let a = roughness * roughness;
    let phi = TAU * xi.x;
    let cos_theta = sqrt(max((1.0 - xi.y) / max(1.0 + (a * a - 1.0) * xi.y, 1e-6), 0.0));
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    return vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
}

fn g_schlick_ibl(ndotv: f32, roughness: f32) -> f32 {
    let k = (roughness * roughness) * 0.5;
    return ndotv / max(ndotv * (1.0 - k) + k, 1e-5);
}

fn g_smith_ibl(ndotv: f32, ndotl: f32, roughness: f32) -> f32 {
    return g_schlick_ibl(ndotv, roughness) * g_schlick_ibl(ndotl, roughness);
}

fn d_charlie(ndoth: f32, alpha: f32) -> f32 {
    let inv_alpha = 1.0 / max(alpha, 0.002);
    let cos2h = ndoth * ndoth;
    let sin2h = max(1.0 - cos2h, 0.0078125);
    return (2.0 + inv_alpha) * pow(sin2h, inv_alpha * 0.5) / TAU;
}

fn v_neubelt(ndotv: f32, ndotl: f32) -> f32 {
    return 1.0 / max(4.0 * (ndotl + ndotv - ndotl * ndotv), 1e-4);
}

@fragment
fn fs_brdf_lut(in: FsOut) -> @location(0) vec4<f32> {
    let ndotv = clamp(in.uv.x, 1e-3, 1.0);
    let roughness = clamp(in.uv.y, 0.02, 1.0);
    let v = vec3<f32>(sqrt(max(1.0 - ndotv * ndotv, 0.0)), 0.0, ndotv);

    var scale = 0.0;
    var bias = 0.0;
    var sheen_sum = 0.0;
    let sheen_alpha = max(roughness * roughness, 0.002);

    const SAMPLES: u32 = 64u;
    for (var i: u32 = 0u; i < SAMPLES; i = i + 1u) {
        let xi = hammersley(i, SAMPLES);
        let h = importance_sample_ggx(xi, roughness);
        let l = normalize(2.0 * dot(v, h) * h - v);

        let ndotl = max(l.z, 0.0);
        let ndoth = max(h.z, 0.0);
        let vdoth = max(dot(v, h), 0.0);

        if ndotl > 0.0 {
            let g = g_smith_ibl(ndotv, ndotl, roughness);
            let g_vis = (g * vdoth) / max(ndoth * ndotv, 1e-5);
            let fc = pow(clamp(1.0 - vdoth, 0.0, 1.0), 5.0);
            scale += (1.0 - fc) * g_vis;
            bias += fc * g_vis;
        }

        // Charlie sheen directional albedo integration over upper hemisphere.
        let cos_s = clamp(1.0 - xi.y, 1e-4, 1.0);
        let sin_s = sqrt(max(1.0 - cos_s * cos_s, 0.0));
        let phi_s = TAU * xi.x;
        let l_s = vec3<f32>(cos(phi_s) * sin_s, sin(phi_s) * sin_s, cos_s);
        let h_s = normalize(v + l_s);
        let ndoth_s = max(h_s.z, 0.0);
        sheen_sum += d_charlie(ndoth_s, sheen_alpha) * v_neubelt(ndotv, cos_s) * cos_s * TAU;
    }

    let inv_n = 1.0 / f32(SAMPLES);
    return vec4<f32>(
        clamp(scale * inv_n, 0.0, 1.0),
        clamp(bias * inv_n, 0.0, 1.0),
        clamp(sheen_sum * inv_n, 0.0, 1.0),
        1.0,
    );
}
"#;

const CUBE_CONVOLVE_WGSL: &str = r#"
const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

struct FsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> FsOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var out: FsOut;
    out.position = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

struct BakeUniforms {
    face_roughness: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: BakeUniforms;
@group(1) @binding(0) var eq_sampler: sampler;
@group(1) @binding(1) var eq_tex: texture_2d<f32>;

fn radical_inverse_vdc(bits_in: u32) -> f32 {
    var bits = (bits_in << 16u) | (bits_in >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return f32(bits) * 2.3283064365386963e-10;
}

fn hammersley(i: u32, n: u32) -> vec2<f32> {
    return vec2<f32>(f32(i) / f32(n), radical_inverse_vdc(i));
}

// WebGPU cubemap face direction matching `TextureViewDimension::Cube`:
// +X (0), -X (1), +Y (2), -Y (3), +Z (4), -Z (5).
fn cube_face_dir(face: u32, uv: vec2<f32>) -> vec3<f32> {
    let s = uv.x * 2.0 - 1.0;
    let t = 1.0 - uv.y * 2.0;
    var d = vec3<f32>(0.0, 0.0, 1.0);
    switch face {
        case 0u: { d = vec3<f32>( 1.0,  t, -s); }
        case 1u: { d = vec3<f32>(-1.0,  t,  s); }
        case 2u: { d = vec3<f32>( s,  1.0, -t); }
        case 3u: { d = vec3<f32>( s, -1.0,  t); }
        case 4u: { d = vec3<f32>( s,  t,  1.0); }
        default: { d = vec3<f32>(-s,  t, -1.0); }
    }
    return normalize(d);
}

fn sample_equirect(dir: vec3<f32>) -> vec3<f32> {
    let eq_u = atan2(dir.z, dir.x) / TAU + 0.5;
    let eq_v = acos(clamp(dir.y, -1.0, 1.0)) / PI;
    let c = textureSampleLevel(eq_tex, eq_sampler, vec2<f32>(eq_u, eq_v), 0.0).rgb;
    return clamp(c, vec3<f32>(0.0), vec3<f32>(65500.0));
}

fn tangent_basis(n: vec3<f32>) -> mat3x3<f32> {
    let up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.z) > 0.999);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return mat3x3<f32>(t, b, n);
}

@fragment
fn fs_prefilter(in: FsOut) -> @location(0) vec4<f32> {
    let face = u32(u.face_roughness.x + 0.5);
    let roughness = clamp(u.face_roughness.y, 0.0, 1.0);
    let n = cube_face_dir(face, in.uv);

    if roughness <= 0.005 {
        return vec4<f32>(sample_equirect(n), 1.0);
    }

    let basis = tangent_basis(n);
    let a = roughness * roughness;
    var acc = vec3<f32>(0.0);
    var total_w = 0.0;

    const SAMPLES: u32 = 64u;
    for (var i: u32 = 0u; i < SAMPLES; i = i + 1u) {
        let xi = hammersley(i, SAMPLES);
        let phi = TAU * xi.x;
        let cos_theta = sqrt(max((1.0 - xi.y) / max(1.0 + (a * a - 1.0) * xi.y, 1e-6), 0.0));
        let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
        let h_local = vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
        let h = normalize(basis * h_local);
        let l = normalize(2.0 * dot(n, h) * h - n);
        let ndotl = max(dot(n, l), 0.0);
        if ndotl > 0.0 {
            acc += sample_equirect(l) * ndotl;
            total_w += ndotl;
        }
    }

    let out_rgb = select(sample_equirect(n), acc / total_w, total_w > 1e-5);
    return vec4<f32>(clamp(out_rgb, vec3<f32>(0.0), vec3<f32>(65500.0)), 1.0);
}

@fragment
fn fs_irradiance(in: FsOut) -> @location(0) vec4<f32> {
    let face = u32(u.face_roughness.x + 0.5);
    let n = cube_face_dir(face, in.uv);
    let basis = tangent_basis(n);

    // Cosine-weighted hemisphere Hammersley sampling (`pdf = cos_theta / PI` -> `E = mean(L)`).
    var acc = vec3<f32>(0.0);
    const SAMPLES: u32 = 128u;
    for (var i: u32 = 0u; i < SAMPLES; i = i + 1u) {
        let xi = hammersley(i, SAMPLES);
        let phi = TAU * xi.x;
        let cos_theta = sqrt(max(1.0 - xi.y, 0.0));
        let sin_theta = sqrt(max(xi.y, 0.0));
        let l_local = vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
        let l = normalize(basis * l_local);
        acc += sample_equirect(l);
    }

    let irradiance = clamp(acc * (1.0 / f32(SAMPLES)), vec3<f32>(0.0), vec3<f32>(65500.0));
    return vec4<f32>(irradiance, 1.0);
}
"#;

const SKYBOX_WGSL: &str = r#"
struct SkyboxUniforms {
    inv_view_proj: mat4x4<f32>,
    params: vec4<f32>,
    rotation: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SkyboxUniforms;
@group(0) @binding(1) var lin_sampler: sampler;
@group(0) @binding(2) var prefiltered_cube: texture_cube<f32>;

struct SkyOut {
    @builtin(position) position: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_skybox(@builtin(vertex_index) vi: u32) -> SkyOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    let ndc = vec2<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0);
    var out: SkyOut;
    out.position = vec4<f32>(ndc.x, ndc.y, 1.0, 1.0);
    out.ndc = ndc;
    return out;
}

fn rotate_env_y(v: vec3<f32>, cos_yaw: f32, sin_yaw: f32) -> vec3<f32> {
    return vec3<f32>(
        v.x * cos_yaw + v.z * sin_yaw,
        v.y,
        -v.x * sin_yaw + v.z * cos_yaw,
    );
}

@fragment
fn fs_skybox(in: SkyOut) -> @location(0) vec4<f32> {
    let near_h = u.inv_view_proj * vec4<f32>(in.ndc.x, in.ndc.y, 0.0, 1.0);
    let far_h = u.inv_view_proj * vec4<f32>(in.ndc.x, in.ndc.y, 1.0, 1.0);
    let near_p = near_h.xyz / select(near_h.w, 1e-6, abs(near_h.w) < 1e-6);
    let far_p = far_h.xyz / select(far_h.w, 1e-6, abs(far_h.w) < 1e-6);
    let world_dir = normalize(far_p - near_p);
    let env_dir = rotate_env_y(world_dir, u.rotation.x, u.rotation.y);

    let mip = clamp(u.params.x, 0.0, 1.0) * 5.0;
    let intensity = max(u.params.y, 0.0);
    let hdr = max(
        textureSampleLevel(prefiltered_cube, lin_sampler, env_dir, mip).rgb,
        vec3<f32>(0.0),
    ) * intensity;

    let ldr = hdr / (vec3<f32>(1.0) + hdr * 0.22);
    let out_rgb = select(ldr, hdr, u.params.z >= 0.5);
    return vec4<f32>(out_rgb, 1.0);
}
"#;

const GRAB_CHAIN_WGSL: &str = r#"
struct FsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> FsOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var out: FsOut;
    out.position = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

struct GrabUniforms {
    inv_src_size: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: GrabUniforms;
@group(0) @binding(1) var lin_sampler: sampler;
@group(0) @binding(2) var src_tex: texture_2d<f32>;

@fragment
fn fs_grab_copy(in: FsOut) -> @location(0) vec4<f32> {
    let c = textureSample(src_tex, lin_sampler, in.uv);
    return vec4<f32>(max(c.rgb, vec3<f32>(0.0)), 1.0);
}

@fragment
fn fs_grab_downsample(in: FsOut) -> @location(0) vec4<f32> {
    let d = u.inv_src_size.xy;
    let uv = in.uv;
    // 9-tap 3x3 tent filter for smooth roughness-mip refraction blur.
    let s0 = textureSample(src_tex, lin_sampler, uv + vec2<f32>(-d.x, -d.y)).rgb;
    let s1 = textureSample(src_tex, lin_sampler, uv + vec2<f32>( 0.0, -d.y)).rgb * 2.0;
    let s2 = textureSample(src_tex, lin_sampler, uv + vec2<f32>( d.x, -d.y)).rgb;
    let s3 = textureSample(src_tex, lin_sampler, uv + vec2<f32>(-d.x,  0.0)).rgb * 2.0;
    let s4 = textureSample(src_tex, lin_sampler, uv).rgb * 4.0;
    let s5 = textureSample(src_tex, lin_sampler, uv + vec2<f32>( d.x,  0.0)).rgb * 2.0;
    let s6 = textureSample(src_tex, lin_sampler, uv + vec2<f32>(-d.x,  d.y)).rgb;
    let s7 = textureSample(src_tex, lin_sampler, uv + vec2<f32>( 0.0,  d.y)).rgb * 2.0;
    let s8 = textureSample(src_tex, lin_sampler, uv + vec2<f32>( d.x,  d.y)).rgb;
    let blurred = max((s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8) * (1.0 / 16.0), vec3<f32>(0.0));
    return vec4<f32>(blurred, 1.0);
}
"#;

fn create_fullscreen_ibl_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    fs_entry: &str,
    format: wgpu::TextureFormat,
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
            targets: &color_target(format, None),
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

fn create_brdf_lut_texture_and_cmd(
    device: &wgpu::Device,
) -> (wgpu::Texture, wgpu::TextureView, wgpu::CommandEncoder) {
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
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-ibl-brdf-lut-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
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
    init_cmd: Option<wgpu::CommandBuffer>,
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
            {
                let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("relic-dummy-irr-clear"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &irr_face,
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
            let pref_face =
                create_cube_face_mip_view(&prefiltered_tex, "relic-dummy-pref-face", face, 0);
            {
                let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("relic-dummy-pref-clear"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &pref_face,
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
        {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("relic-dummy-grab-clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &grab_view,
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
            init_cmd: Some(encoder.finish()),
        }
    }

    /// Flushes the one-time BRDF LUT bake and dummy cubemap/grab clears onto `queue`.
    pub fn ensure_initialized(&mut self, queue: &wgpu::Queue) {
        if let Some(cmd) = self.init_cmd.take() {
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

/// GPU convolution pipeline and `content_id`-keyed cache for [`IblEnvironment`] maps plus the
/// shared `128 × 128` split-sum BRDF 2D LUT.
#[derive(Debug)]
pub struct IblCache {
    _brdf_lut_tex: wgpu::Texture,
    brdf_lut_view: wgpu::TextureView,
    lut_init_cmd: Option<wgpu::CommandBuffer>,
    sampler: wgpu::Sampler,
    equirect_sampler: wgpu::Sampler,
    slot_bgl: wgpu::BindGroupLayout,
    equirect_bgl: wgpu::BindGroupLayout,
    prefilter_pipeline: wgpu::RenderPipeline,
    irradiance_pipeline: wgpu::RenderPipeline,
    slot_buffers: [wgpu::Buffer; TOTAL_BAKE_SLOTS],
    slot_bgs: [wgpu::BindGroup; TOTAL_BAKE_SLOTS],
    environments: HashMap<u64, IblEnvironment>,
}

impl IblCache {
    /// Compiles the BRDF LUT, GGX prefilter, and diffuse irradiance WGSL pipelines on `device`
    /// and schedules the one-time `128 × 128` BRDF LUT GPU generation pass.
    pub fn new(device: &wgpu::Device) -> Self {
        let (brdf_lut_tex, brdf_lut_view, lut_enc) = create_brdf_lut_texture_and_cmd(device);
        let sampler = create_trilinear_clamp_sampler(device, "relic-ibl-trilinear-sampler");
        let equirect_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("relic-ibl-equirect-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let bake_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-ibl-cube-convolve-shader"),
            source: wgpu::ShaderSource::Wgsl(CUBE_CONVOLVE_WGSL.into()),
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
        let prefilter_pipeline = create_fullscreen_ibl_pipeline(
            device,
            "relic-ibl-prefilter-pipeline",
            &bake_pl,
            &bake_shader,
            "fs_prefilter",
            IBL_FORMAT,
        );
        let irradiance_pipeline = create_fullscreen_ibl_pipeline(
            device,
            "relic-ibl-irradiance-pipeline",
            &bake_pl,
            &bake_shader,
            "fs_irradiance",
            IBL_FORMAT,
        );

        let slot_buffers = std::array::from_fn(|idx| {
            let (face, roughness) = if idx < (IBL_SPECULAR_MIPS * CUBE_FACES) as usize {
                let mip = (idx as u32) / CUBE_FACES;
                let face = (idx as u32) % CUBE_FACES;
                let rough = (mip as f32) / ((IBL_SPECULAR_MIPS - 1) as f32);
                (face as f32, rough)
            } else {
                let face = (idx as u32) - IBL_SPECULAR_MIPS * CUBE_FACES;
                (face as f32, 1.0)
            };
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
            lut_init_cmd: Some(lut_enc.finish()),
            sampler,
            equirect_sampler,
            slot_bgl,
            equirect_bgl,
            prefilter_pipeline,
            irradiance_pipeline,
            slot_buffers,
            slot_bgs,
            environments: HashMap::new(),
        }
    }

    /// Submits the one-time BRDF 2D LUT generation pass if not yet flushed.
    pub fn ensure_initialized(&mut self, queue: &wgpu::Queue) {
        if let Some(cmd) = self.lut_init_cmd.take() {
            queue.submit([cmd]);
        }
        let _ = (&self.slot_bgl, &self.slot_buffers);
    }

    /// Shared `128 × 128` `Rgba16Float` split-sum BRDF 2D LUT view.
    #[inline]
    pub fn brdf_lut_view(&self) -> &wgpu::TextureView {
        &self.brdf_lut_view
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
        self.environments.get(&content_id)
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
        self.ensure_initialized(queue);
        if !self.environments.contains_key(&content_id) {
            let baked = self.bake_initialized(device, queue, width, height, rgb);
            self.environments.insert(content_id, baked);
        }
        let fallback_env;
        if !self.environments.contains_key(&content_id) {
            fallback_env = self.bake_initialized(device, queue, 1, 1, &[[0.0; 3]]);
            return self.environments.entry(content_id).or_insert(fallback_env);
        }
        // Key is guaranteed present in `self.environments`; `entry(...).or_insert_with(...)`
        // returns `&IblEnvironment` without `.unwrap()`.
        let brdf_lut_view = self.brdf_lut_view.clone();
        let sampler = self.sampler.clone();
        self.environments.entry(content_id).or_insert_with(|| {
            let (prefiltered_tex, prefiltered_view) =
                create_cube_texture(device, "relic-ibl-fallback-pref", 1, 1);
            let (irradiance_tex, irradiance_view) =
                create_cube_texture(device, "relic-ibl-fallback-irr", 1, 1);
            IblEnvironment {
                _prefiltered_tex: prefiltered_tex,
                prefiltered_view,
                _irradiance_tex: irradiance_tex,
                irradiance_view,
                brdf_lut_view,
                sampler,
            }
        })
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

    fn bake_initialized(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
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

        let equirect_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-ibl-equirect-src"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: IBL_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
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
        let equirect_view = equirect_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("relic-ibl-equirect-src-view"),
            ..Default::default()
        });
        let equirect_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-ibl-equirect-bg"),
            layout: &self.equirect_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Sampler(&self.equirect_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&equirect_view),
                },
            ],
        });

        let (prefiltered_tex, prefiltered_view) = create_cube_texture(
            device,
            "relic-ibl-prefiltered-cube",
            IBL_SPECULAR_SIZE,
            IBL_SPECULAR_MIPS,
        );
        let (irradiance_tex, irradiance_view) =
            create_cube_texture(device, "relic-ibl-irradiance-cube", IBL_IRRADIANCE_SIZE, 1);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-ibl-bake-encoder"),
        });

        // 1) Convolve 6 faces × 6 roughness mip levels of the prefiltered specular cubemap.
        for mip in 0..IBL_SPECULAR_MIPS {
            for face in 0..CUBE_FACES {
                let slot_idx = (mip * CUBE_FACES + face) as usize;
                let dst_view = create_cube_face_mip_view(
                    &prefiltered_tex,
                    "relic-ibl-prefilter-face-mip",
                    face,
                    mip,
                );
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("relic-ibl-prefilter-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &dst_view,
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
                pass.set_pipeline(&self.prefilter_pipeline);
                pass.set_bind_group(0, &self.slot_bgs[slot_idx], &[]);
                pass.set_bind_group(1, &equirect_bg, &[]);
                pass.draw(0..3, 0..1);
            }
        }

        // 2) Convolve 6 faces of the diffuse cosine irradiance cubemap.
        let irr_base_slot = (IBL_SPECULAR_MIPS * CUBE_FACES) as usize;
        for face in 0..CUBE_FACES {
            let slot_idx = irr_base_slot + (face as usize);
            let dst_view =
                create_cube_face_mip_view(&irradiance_tex, "relic-ibl-irradiance-face", face, 0);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("relic-ibl-irradiance-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &dst_view,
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
            pass.set_pipeline(&self.irradiance_pipeline);
            pass.set_bind_group(0, &self.slot_bgs[slot_idx], &[]);
            pass.set_bind_group(1, &equirect_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        queue.submit([encoder.finish()]);

        IblEnvironment {
            _prefiltered_tex: prefiltered_tex,
            prefiltered_view,
            _irradiance_tex: irradiance_tex,
            irradiance_view,
            brdf_lut_view: self.brdf_lut_view.clone(),
            sampler: self.sampler.clone(),
        }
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
    formats: TargetFormats,
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    active_bg: Option<wgpu::BindGroup>,
}

impl SkyboxPass {
    /// Compiles the fullscreen skybox pipeline for `formats`.
    pub fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-skybox-shader"),
            source: wgpu::ShaderSource::Wgsl(SKYBOX_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-skybox-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                sampled_cube_entry(2),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-skybox-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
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
            multiview_mask: None,
            cache: None,
        });
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-skybox-ub"),
            contents: bytemuck::bytes_of(&SkyboxUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        Self {
            formats,
            bgl,
            pipeline,
            uniform_buf,
            active_bg: None,
        }
    }

    /// Target attachment formats this skybox pass is compiled against.
    #[inline]
    pub fn formats(&self) -> TargetFormats {
        self.formats
    }

    /// Rebuilds the skybox pipeline in place if `formats` differs from [`Self::formats`].
    pub fn ensure_formats(&mut self, device: &wgpu::Device, formats: TargetFormats) {
        if self.formats != formats {
            *self = Self::new(device, formats);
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
        let inv_vp = camera.view_proj().inverse();
        let u = SkyboxUniforms {
            inv_view_proj: inv_vp.to_cols_array_2d(),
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
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
        self.active_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-skybox-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(environment.sampler()),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(environment.prefiltered_view()),
                },
            ],
        }));
    }

    /// Records the fullscreen skybox draw into `pass` (call [`Self::prepare`] first).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        let Some(bg) = &self.active_bg else {
            return;
        };
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[derive(Debug)]
struct GrabAllocation {
    width: u32,
    height: u32,
    mip_count: u32,
    _texture: wgpu::Texture,
    full_view: wgpu::TextureView,
    mip_views: Vec<wgpu::TextureView>,
    mip_sizes: Vec<(u32, u32)>,
    down_bgs: Vec<wgpu::BindGroup>,
}

/// Auto-resizing 5-mip `Rgba16Float` opaque scene grab pyramid (`mip 0` full-res .. `mip 4`
/// 1/16-res) for roughness-blurred screen-space refractive transmission.
#[derive(Debug)]
pub struct TransmissionGrabChain {
    bgl: wgpu::BindGroupLayout,
    copy_pipeline: wgpu::RenderPipeline,
    downsample_pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    ubos: [wgpu::Buffer; TRANSMISSION_GRAB_MIPS as usize],
    alloc: GrabAllocation,
}

impl TransmissionGrabChain {
    /// Allocates a [`TransmissionGrabChain`] initially sized to `(width, height)` (auto-resized
    /// on [`Self::ensure_size`] or [`Self::capture`]).
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-transmission-grab-shader"),
            source: wgpu::ShaderSource::Wgsl(GRAB_CHAIN_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-transmission-grab-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                sampled_texture_entry(2),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-transmission-grab-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let copy_pipeline = create_fullscreen_ibl_pipeline(
            device,
            "relic-transmission-grab-copy-pipeline",
            &pl,
            &shader,
            "fs_grab_copy",
            IBL_FORMAT,
        );
        let downsample_pipeline = create_fullscreen_ibl_pipeline(
            device,
            "relic-transmission-grab-downsample-pipeline",
            &pl,
            &shader,
            "fs_grab_downsample",
            IBL_FORMAT,
        );
        let sampler = create_trilinear_clamp_sampler(device, "relic-transmission-grab-sampler");
        let ubos = std::array::from_fn(|i| {
            let label = format!("relic-transmission-grab-ub-{i}");
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&label),
                contents: bytemuck::bytes_of(&GrabDownsampleUniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });
        let alloc = Self::allocate(device, &bgl, &sampler, &ubos, width, height);

        Self {
            bgl,
            copy_pipeline,
            downsample_pipeline,
            sampler,
            ubos,
            alloc,
        }
    }

    fn allocate(
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        ubos: &[wgpu::Buffer; TRANSMISSION_GRAB_MIPS as usize],
        width: u32,
        height: u32,
    ) -> GrabAllocation {
        let w = width.max(1);
        let h = height.max(1);
        let max_valid_mips = w.max(h).ilog2() + 1;
        let mip_count = TRANSMISSION_GRAB_MIPS.min(max_valid_mips).max(1);

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-transmission-grab-tex"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: IBL_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let full_view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("relic-transmission-grab-full-view"),
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_mip_level: 0,
            mip_level_count: Some(mip_count),
            ..Default::default()
        });

        let mut mip_views = Vec::with_capacity(mip_count as usize);
        let mut mip_sizes = Vec::with_capacity(mip_count as usize);
        let (mut mw, mut mh) = (w, h);
        for level in 0..mip_count {
            mip_sizes.push((mw, mh));
            mip_views.push(texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("relic-transmission-grab-mip-view"),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            }));
            mw = (mw / 2).max(1);
            mh = (mh / 2).max(1);
        }

        let mut down_bgs = Vec::with_capacity(mip_count.saturating_sub(1) as usize);
        for level in 1..(mip_count as usize) {
            down_bgs.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-transmission-grab-down-bg"),
                layout: bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: ubos[level].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&mip_views[level - 1]),
                    },
                ],
            }));
        }

        GrabAllocation {
            width: w,
            height: h,
            mip_count,
            _texture: texture,
            full_view,
            mip_views,
            mip_sizes,
            down_bgs,
        }
    }

    /// Reallocates the 5-mip `Rgba16Float` grab pyramid if `(width, height)` changed.
    /// Returns `true` if reallocated.
    pub fn ensure_size(&mut self, device: &wgpu::Device, width: u32, height: u32) -> bool {
        let (w, h) = (width.max(1), height.max(1));
        if self.alloc.width == w && self.alloc.height == h {
            return false;
        }
        self.alloc = Self::allocate(device, &self.bgl, &self.sampler, &self.ubos, w, h);
        true
    }

    /// Copies the `1×` resolved opaque scene color `src_view` (`width × height`) into `mip 0`
    /// and downsamples/blurs `mip 1..mip_count` for roughness-blurred refractive glass sampling.
    pub fn capture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        src_view: &wgpu::TextureView,
        width: u32,
        height: u32,
    ) {
        self.ensure_size(device, width, height);

        let copy_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-transmission-grab-copy-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.ubos[0].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(src_view),
                },
            ],
        });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("relic-transmission-grab-mip0-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.alloc.mip_views[0],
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
            pass.set_pipeline(&self.copy_pipeline);
            pass.set_bind_group(0, &copy_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        for level in 1..(self.alloc.mip_count as usize) {
            let (prev_w, prev_h) = self.alloc.mip_sizes[level - 1];
            let u = GrabDownsampleUniforms {
                inv_src_size: [1.0 / (prev_w as f32), 1.0 / (prev_h as f32), 0.0, 0.0],
            };
            queue.write_buffer(&self.ubos[level], 0, bytemuck::bytes_of(&u));

            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("relic-transmission-grab-downsample-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.alloc.mip_views[level],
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
            pass.set_pipeline(&self.downsample_pipeline);
            pass.set_bind_group(0, &self.alloc.down_bgs[level - 1], &[]);
            pass.draw(0..3, 0..1);
        }
    }

    /// Convenience wrapper capturing [`OffscreenTarget::resolve_view`] at the target's dimensions.
    pub fn capture_target(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenTarget,
    ) {
        self.capture(
            device,
            queue,
            encoder,
            target.resolve_view(),
            target.width(),
            target.height(),
        );
    }

    /// Full multi-mip 2D [`wgpu::TextureView`] (`0..self.mip_count()`).
    #[inline]
    pub fn view(&self) -> &wgpu::TextureView {
        &self.alloc.full_view
    }

    /// Trilinear `ClampToEdge` [`wgpu::Sampler`] for sampling across mips `0..self.mip_count()`.
    #[inline]
    pub fn sampler(&self) -> &wgpu::Sampler {
        &self.sampler
    }

    /// Base-mip width in pixels.
    #[inline]
    pub fn width(&self) -> u32 {
        self.alloc.width
    }

    /// Base-mip height in pixels.
    #[inline]
    pub fn height(&self) -> u32 {
        self.alloc.height
    }

    /// Number of allocated mip levels (`1..=5`).
    #[inline]
    pub fn mip_count(&self) -> u32 {
        self.alloc.mip_count
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use relic_core::PerspectiveCamera;

    use super::*;
    use crate::GpuContext;

    #[test]
    fn ibl_gpu_uniform_structs_are_16_byte_aligned_and_f16_clamps_cleanly() {
        assert_eq!(std::mem::size_of::<CubeBakeUniforms>(), 16);
        assert_eq!(std::mem::size_of::<CubeBakeUniforms>() % 16, 0);
        assert!(std::mem::size_of::<CubeBakeUniforms>() <= 16_384);

        assert_eq!(std::mem::size_of::<SkyboxUniforms>(), 96);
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
}
