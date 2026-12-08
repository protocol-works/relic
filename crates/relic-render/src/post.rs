//! Portable HDR post-processing composer ([`EffectComposer`]): depth-reconstructed screen-space
//! ambient occlusion ([`SsaoConfig`]) with depth-aware cross-bilateral filtering, Jimenez
//! dual-filter HDR bloom ([`BloomConfig`]), configurable display tone mapping ([`ToneMapping`]:
//! `None`, `Reinhard`, `Aces`, `AgX`), and FXAA 3.11 perceptual-luma anti-aliasing.
//!
//! Requires only [`wgpu::Features::empty()`] and [`wgpu::Limits::downlevel_defaults()`], supporting
//! both `1×` and `4×` MSAA HDR scene targets (`Rgba16Float` + `Depth32Float`).

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use relic_core::Camera;
use wgpu::util::DeviceExt;

use crate::context::{DEFAULT_SAMPLES, DEPTH_FORMAT, TargetFormats, color_target, uniform_entry};
use crate::target::OffscreenTarget;
use crate::texture::sampled_texture_entry;

/// Maximum number of progressive half-resolution mip levels in [`EffectComposer`]'s HDR bloom chain.
pub const MAX_BLOOM_MIPS: usize = 5;

const HDR_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const AO_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const FXAA_INTERMEDIATE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

fn sanitize_samples(samples: u32) -> u32 {
    if samples >= 4 { 4 } else { 1 }
}

/// HDR-to-LDR display tone-mapping operator applied by [`EffectComposer`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ToneMapping {
    /// Linear clamp to `[0.0, 1.0]` with no dynamic-range compression.
    None,
    /// Global Reinhard curve (`hdr / (1.0 + hdr)`).
    Reinhard,
    /// Stephen Hill's RRT + ODT fitted ACES Filmic tone-mapping curve.
    #[default]
    Aces,
    /// Troy Sobotka / Benjamin Wrensch AgX display transform with smooth highlight desaturation.
    AgX,
}

impl ToneMapping {
    const fn code(self) -> f32 {
        match self {
            Self::None => 0.0,
            Self::Reinhard => 1.0,
            Self::Aces => 2.0,
            Self::AgX => 3.0,
        }
    }
}

/// Screen-space ambient occlusion settings for [`EffectComposer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SsaoConfig {
    /// Whether depth-reconstructed SSAO and bilateral blur execute each frame.
    pub enabled: bool,
    /// View-space hemisphere sampling radius in world units (default `0.55`).
    pub radius: f32,
    /// View-space depth bias preventing flat-surface self-occlusion acne (default `0.025`).
    pub bias: f32,
    /// Ambient occlusion contrast multiplier (default `1.15`).
    pub intensity: f32,
}

impl Default for SsaoConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            radius: 0.55,
            bias: 0.025,
            intensity: 1.15,
        }
    }
}

impl SsaoConfig {
    /// Returns an [`SsaoConfig`] with SSAO disabled (`enabled = false`).
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            radius: 0.55,
            bias: 0.025,
            intensity: 1.15,
        }
    }

    /// Enables or disables SSAO.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the view-space hemisphere sampling radius (clamped to `>= 0.01` on upload).
    #[inline]
    #[must_use]
    pub const fn with_radius(mut self, radius: f32) -> Self {
        self.radius = radius;
        self
    }

    /// Sets the view-space depth self-occlusion bias.
    #[inline]
    #[must_use]
    pub const fn with_bias(mut self, bias: f32) -> Self {
        self.bias = bias;
        self
    }

    /// Sets the ambient occlusion intensity multiplier.
    #[inline]
    #[must_use]
    pub const fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }
}

/// Dual-filter HDR bloom settings for [`EffectComposer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BloomConfig {
    /// Whether the HDR bloom downsample/upsample chain executes each frame.
    pub enabled: bool,
    /// Linear HDR luminance threshold above which pixels contribute to bloom (default `0.85`).
    pub threshold: f32,
    /// Soft-knee transition width around [`Self::threshold`] (default `0.35`).
    pub knee: f32,
    /// Final additive bloom composite strength (default `0.38`).
    pub intensity: f32,
    /// Tent-filter upsample spread & inter-mip accumulation radius (default `0.85`).
    pub radius: f32,
}

impl Default for BloomConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            threshold: 0.85,
            knee: 0.35,
            intensity: 0.38,
            radius: 0.85,
        }
    }
}

impl BloomConfig {
    /// Returns a [`BloomConfig`] with bloom disabled (`enabled = false`).
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            threshold: 0.85,
            knee: 0.35,
            intensity: 0.38,
            radius: 0.85,
        }
    }

    /// Enables or disables HDR bloom.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the linear HDR brightness threshold.
    #[inline]
    #[must_use]
    pub const fn with_threshold(mut self, threshold: f32) -> Self {
        self.threshold = threshold;
        self
    }

    /// Sets the soft-knee transition width around [`Self::threshold`].
    #[inline]
    #[must_use]
    pub const fn with_knee(mut self, knee: f32) -> Self {
        self.knee = knee;
        self
    }

    /// Sets the final bloom composite intensity multiplier.
    #[inline]
    #[must_use]
    pub const fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }

    /// Sets the tent-filter upsample spread radius.
    #[inline]
    #[must_use]
    pub const fn with_radius(mut self, radius: f32) -> Self {
        self.radius = radius;
        self
    }
}

/// Complete post-processing configuration consumed by [`EffectComposer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PostProcessConfig {
    /// Depth-reconstructed screen-space ambient occlusion configuration.
    pub ssao: SsaoConfig,
    /// Jimenez dual-filter HDR bloom configuration.
    pub bloom: BloomConfig,
    /// HDR-to-LDR display tone-mapping curve (default [`ToneMapping::Aces`]).
    pub tone_mapping: ToneMapping,
    /// Linear pre-tonemap exposure multiplier (default `1.0`).
    pub exposure: f32,
    /// Whether FXAA 3.11 edge anti-aliasing runs after tone mapping (default `true`).
    pub fxaa: bool,
}

impl Default for PostProcessConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl PostProcessConfig {
    /// Default cinematic post-processing preset (SSAO + Bloom + ACES + Exposure `1.0` + FXAA).
    #[inline]
    pub const fn new() -> Self {
        Self {
            ssao: SsaoConfig {
                enabled: true,
                radius: 0.55,
                bias: 0.025,
                intensity: 1.15,
            },
            bloom: BloomConfig {
                enabled: true,
                threshold: 0.85,
                knee: 0.35,
                intensity: 0.38,
                radius: 0.85,
            },
            tone_mapping: ToneMapping::Aces,
            exposure: 1.0,
            fxaa: true,
        }
    }

    /// Replaces the [`SsaoConfig`].
    #[inline]
    #[must_use]
    pub const fn with_ssao(mut self, ssao: SsaoConfig) -> Self {
        self.ssao = ssao;
        self
    }

    /// Replaces the [`BloomConfig`].
    #[inline]
    #[must_use]
    pub const fn with_bloom(mut self, bloom: BloomConfig) -> Self {
        self.bloom = bloom;
        self
    }

    /// Sets the display [`ToneMapping`] operator.
    #[inline]
    #[must_use]
    pub const fn with_tone_mapping(mut self, tone_mapping: ToneMapping) -> Self {
        self.tone_mapping = tone_mapping;
        self
    }

    /// Sets the linear exposure multiplier applied prior to tone mapping.
    #[inline]
    #[must_use]
    pub const fn with_exposure(mut self, exposure: f32) -> Self {
        self.exposure = exposure;
        self
    }

    /// Enables or disables FXAA 3.11 anti-aliasing.
    #[inline]
    #[must_use]
    pub const fn with_fxaa(mut self, fxaa: bool) -> Self {
        self.fxaa = fxaa;
        self
    }

    /// Disables SSAO (`ssao.enabled = false`).
    #[inline]
    #[must_use]
    pub const fn without_ssao(mut self) -> Self {
        self.ssao.enabled = false;
        self
    }

    /// Disables HDR bloom (`bloom.enabled = false`).
    #[inline]
    #[must_use]
    pub const fn without_bloom(mut self) -> Self {
        self.bloom.enabled = false;
        self
    }

    /// Disables FXAA (`fxaa = false`).
    #[inline]
    #[must_use]
    pub const fn without_fxaa(mut self) -> Self {
        self.fxaa = false;
        self
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SsaoUniforms {
    proj: [[f32; 4]; 4],
    inv_proj: [[f32; 4]; 4],
    /// `[width, height, 1.0 / width, 1.0 / height]`.
    viewport: [f32; 4],
    /// `[radius, bias, intensity, 0.0]`.
    params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct BloomPassUniforms {
    /// `[src_inv_w, src_inv_h, threshold, knee]`.
    texel_threshold: [f32; 4],
    /// `[tent_radius, upsample_weight, 0.0, 0.0]`.
    params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct CompositeUniforms {
    /// `[exposure, bloom_intensity, ssao_enabled, bloom_enabled]`.
    params: [f32; 4],
    /// `[tone_mapping_code, 0.0, 0.0, 0.0]`.
    mode: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct FxaaUniforms {
    /// `[1.0 / width, 1.0 / height, width, height]`.
    texel_size: [f32; 4],
}

const FULLSCREEN_VS_WGSL: &str = r#"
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
"#;

const SSAO_DEPTH_1X_DECL: &str = r#"
@group(0) @binding(1) var depth_tex: texture_depth_2d;

fn load_depth(px: vec2<i32>) -> f32 {
    return textureLoad(depth_tex, px, 0);
}
"#;

const SSAO_DEPTH_MSAA_DECL: &str = r#"
@group(0) @binding(1) var depth_tex: texture_depth_multisampled_2d;

fn load_depth(px: vec2<i32>) -> f32 {
    return textureLoad(depth_tex, px, 0);
}
"#;

const SSAO_BODY_WGSL: &str = r#"
struct SsaoUniforms {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    viewport: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SsaoUniforms;

const KERNEL: array<vec3<f32>, 16> = array<vec3<f32>, 16>(
    vec3<f32>( 0.038,  0.022, 0.125),
    vec3<f32>(-0.062,  0.048, 0.140),
    vec3<f32>( 0.045, -0.095, 0.165),
    vec3<f32>(-0.125, -0.055, 0.185),
    vec3<f32>( 0.165,  0.092, 0.210),
    vec3<f32>(-0.088,  0.205, 0.235),
    vec3<f32>(-0.245,  0.042, 0.260),
    vec3<f32>( 0.195, -0.210, 0.280),
    vec3<f32>( 0.055,  0.345, 0.310),
    vec3<f32>(-0.315, -0.225, 0.340),
    vec3<f32>( 0.415,  0.085, 0.370),
    vec3<f32>(-0.165,  0.465, 0.405),
    vec3<f32>( 0.355, -0.440, 0.440),
    vec3<f32>(-0.560,  0.145, 0.480),
    vec3<f32>( 0.220,  0.640, 0.540),
    vec3<f32>(-0.460, -0.590, 0.620),
);

fn clamp_px(px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(px, vec2<i32>(0), max_px);
}

fn px_to_uv(px: vec2<i32>) -> vec2<f32> {
    return (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
}

fn reconstruct_view_pos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let v = u.inv_proj * ndc;
    return v.xyz / max(v.w, 1e-6);
}

@fragment
fn fs_ssao(in: FsOut) -> @location(0) vec4<f32> {
    let px = clamp_px(vec2<i32>(in.position.xy));
    let d_c = load_depth(px);
    if d_c >= 0.99999 {
        return vec4<f32>(1.0, 1.0, 1.0, 1.0);
    }

    let p_c = reconstruct_view_pos(px_to_uv(px), d_c);

    // Reconstruct view-space normal using minimum-depth-delta neighbors so silhouettes
    // never pick background depth jumps and never produce dark halo outlines.
    let px_l = clamp_px(px + vec2<i32>(-1, 0));
    let px_r = clamp_px(px + vec2<i32>( 1, 0));
    let px_u = clamp_px(px + vec2<i32>( 0, -1));
    let px_d = clamp_px(px + vec2<i32>( 0,  1));

    let d_l = load_depth(px_l);
    let d_r = load_depth(px_r);
    let d_u = load_depth(px_u);
    let d_d = load_depth(px_d);

    let p_l = reconstruct_view_pos(px_to_uv(px_l), d_l);
    let p_r = reconstruct_view_pos(px_to_uv(px_r), d_r);
    let p_u = reconstruct_view_pos(px_to_uv(px_u), d_u);
    let p_d = reconstruct_view_pos(px_to_uv(px_d), d_d);

    let dp_dx = select(p_c - p_l, p_r - p_c, abs(d_r - d_c) < abs(d_c - d_l));
    // Note: `px_u` (`y - 1`) is HIGHER on screen (+Y in view space); `px_d` (`y + 1`) is LOWER (-Y).
    let dp_dy = select(p_c - p_d, p_u - p_c, abs(d_u - d_c) < abs(d_c - d_d));

    let raw_n = cross(dp_dx, dp_dy);
    let n_len2 = dot(raw_n, raw_n);
    if n_len2 <= 1e-12 {
        return vec4<f32>(1.0, 1.0, 1.0, 1.0);
    }
    let n = raw_n * inverseSqrt(n_len2);

    // Deterministic per-pixel Interleaved Gradient Noise (IGN) tangent-plane rotation.
    let ign = fract(52.9829189 * fract(0.06711056 * f32(px.x) + 0.00583715 * f32(px.y)));
    let angle = ign * 6.2831853;
    let ca = cos(angle);
    let sa = sin(angle);

    let ref_up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.z) > 0.9);
    let t0 = normalize(cross(ref_up, n));
    let b0 = cross(n, t0);
    let tangent = t0 * ca + b0 * sa;
    let bitangent = -t0 * sa + b0 * ca;

    let radius = max(u.params.x, 0.01);
    let bias = max(u.params.y, 0.0);
    let intensity = max(u.params.z, 0.0);

    var occlusion = 0.0;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let k = KERNEL[i];
        let sample_pos = p_c + (tangent * k.x + bitangent * k.y + n * k.z) * radius;
        let clip = u.proj * vec4<f32>(sample_pos, 1.0);
        if clip.w > 1e-5 {
            let ndc = clip.xyz / clip.w;
            let s_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            if s_uv.x >= 0.0 && s_uv.x <= 1.0 && s_uv.y >= 0.0 && s_uv.y <= 1.0 {
                let s_px = clamp_px(vec2<i32>(s_uv * u.viewport.xy));
                let s_depth = load_depth(s_px);
                if s_depth < 0.99999 {
                    let actual_pos = reconstruct_view_pos(px_to_uv(s_px), s_depth);
                    let dist = abs(p_c.z - actual_pos.z);
                    let range_check = smoothstep(0.0, 1.0, radius / max(dist, 1e-4));
                    if actual_pos.z >= sample_pos.z + bias {
                        occlusion += range_check;
                    }
                }
            }
        }
    }

    let ao = clamp(1.0 - (occlusion / 16.0) * intensity, 0.0, 1.0);
    return vec4<f32>(ao, ao, ao, 1.0);
}
"#;

const SSAO_BLUR_BODY_WGSL: &str = r#"
struct SsaoUniforms {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    viewport: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SsaoUniforms;
@group(0) @binding(2) var ao_raw_tex: texture_2d<f32>;

fn clamp_px(px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(px, vec2<i32>(0), max_px);
}

fn reconstruct_view_z(px: vec2<i32>, depth: f32) -> f32 {
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let v = u.inv_proj * ndc;
    return v.z / max(v.w, 1e-6);
}

@fragment
fn fs_ssao_blur(in: FsOut) -> @location(0) vec4<f32> {
    let px = clamp_px(vec2<i32>(in.position.xy));
    let d_c = load_depth(px);
    if d_c >= 0.99999 {
        return vec4<f32>(1.0, 1.0, 1.0, 1.0);
    }

    let z_c = reconstruct_view_z(px, d_c);
    let depth_sigma = max(u.params.x * 0.15, 0.025);

    var sum_ao = 0.0;
    var sum_w = 0.0;
    for (var dy: i32 = -2; dy <= 2; dy = dy + 1) {
        for (var dx: i32 = -2; dx <= 2; dx = dx + 1) {
            let tap_px = clamp_px(px + vec2<i32>(dx, dy));
            let tap_d = load_depth(tap_px);
            if tap_d < 0.99999 {
                let tap_ao = textureLoad(ao_raw_tex, tap_px, 0).r;
                let tap_z = reconstruct_view_z(tap_px, tap_d);
                let dist2 = f32(dx * dx + dy * dy);
                let w_spatial = exp(-dist2 * 0.28);
                let w_depth = exp(-abs(tap_z - z_c) / depth_sigma);
                let w = w_spatial * w_depth;
                sum_ao += tap_ao * w;
                sum_w += w;
            }
        }
    }

    let blurred = select(1.0, sum_ao / sum_w, sum_w > 1e-5);
    return vec4<f32>(blurred, blurred, blurred, 1.0);
}
"#;

const BLOOM_WGSL: &str = r#"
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

struct BloomUniforms {
    texel_threshold: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: BloomUniforms;
@group(0) @binding(1) var lin_sampler: sampler;
@group(0) @binding(2) var src_tex: texture_2d<f32>;

fn soft_threshold(c: vec3<f32>, threshold: f32, knee: f32) -> vec3<f32> {
    let safe_c = max(c, vec3<f32>(0.0));
    let br = max(safe_c.r, max(safe_c.g, safe_c.b));
    let k = max(knee, 1e-4);
    let soft = clamp(br - threshold + k, 0.0, 2.0 * k);
    let soft_term = (soft * soft) / (4.0 * k);
    let contrib = max(soft_term, br - threshold) / max(br, 1e-4);
    return safe_c * max(contrib, 0.0);
}

fn karis_weight(c: vec3<f32>) -> f32 {
    let luma = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    return 1.0 / (1.0 + max(luma, 0.0));
}

@fragment
fn fs_bloom_prefilter(in: FsOut) -> @location(0) vec4<f32> {
    let dt = u.texel_threshold.xy;
    let uv = in.uv;

    // All 13 Jimenez taps unconditionally in uniform control flow.
    let a = textureSample(src_tex, lin_sampler, uv + vec2<f32>(-1.0, -1.0) * dt).rgb;
    let b = textureSample(src_tex, lin_sampler, uv + vec2<f32>( 1.0, -1.0) * dt).rgb;
    let c = textureSample(src_tex, lin_sampler, uv + vec2<f32>(-1.0,  1.0) * dt).rgb;
    let d = textureSample(src_tex, lin_sampler, uv + vec2<f32>( 1.0,  1.0) * dt).rgb;

    let e = textureSample(src_tex, lin_sampler, uv + vec2<f32>(-2.0, -2.0) * dt).rgb;
    let f = textureSample(src_tex, lin_sampler, uv + vec2<f32>( 2.0, -2.0) * dt).rgb;
    let g = textureSample(src_tex, lin_sampler, uv + vec2<f32>(-2.0,  2.0) * dt).rgb;
    let h = textureSample(src_tex, lin_sampler, uv + vec2<f32>( 2.0,  2.0) * dt).rgb;

    let i = textureSample(src_tex, lin_sampler, uv + vec2<f32>( 0.0, -2.0) * dt).rgb;
    let j = textureSample(src_tex, lin_sampler, uv + vec2<f32>(-2.0,  0.0) * dt).rgb;
    let k = textureSample(src_tex, lin_sampler, uv + vec2<f32>( 2.0,  0.0) * dt).rgb;
    let l = textureSample(src_tex, lin_sampler, uv + vec2<f32>( 0.0,  2.0) * dt).rgb;
    let m = textureSample(src_tex, lin_sampler, uv).rgb;

    let th = u.texel_threshold.z;
    let kn = u.texel_threshold.w;

    let g0 = soft_threshold((a + b + c + d) * 0.25, th, kn);
    let g1 = soft_threshold((e + i + j + m) * 0.25, th, kn);
    let g2 = soft_threshold((i + f + m + k) * 0.25, th, kn);
    let g3 = soft_threshold((j + m + g + l) * 0.25, th, kn);
    let g4 = soft_threshold((m + k + l + h) * 0.25, th, kn);

    let w0 = karis_weight(g0) * 0.5;
    let w1 = karis_weight(g1) * 0.125;
    let w2 = karis_weight(g2) * 0.125;
    let w3 = karis_weight(g3) * 0.125;
    let w4 = karis_weight(g4) * 0.125;
    let w_sum = max(w0 + w1 + w2 + w3 + w4, 1e-5);

    let out_rgb = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / w_sum;
    return vec4<f32>(max(out_rgb, vec3<f32>(0.0)), 1.0);
}

@fragment
fn fs_bloom_downsample(in: FsOut) -> @location(0) vec4<f32> {
    let dt = u.texel_threshold.xy;
    let uv = in.uv;

    let a = max(textureSample(src_tex, lin_sampler, uv + vec2<f32>(-1.0, -1.0) * dt).rgb, vec3<f32>(0.0));
    let b = max(textureSample(src_tex, lin_sampler, uv + vec2<f32>( 1.0, -1.0) * dt).rgb, vec3<f32>(0.0));
    let c = max(textureSample(src_tex, lin_sampler, uv + vec2<f32>(-1.0,  1.0) * dt).rgb, vec3<f32>(0.0));
    let d = max(textureSample(src_tex, lin_sampler, uv + vec2<f32>( 1.0,  1.0) * dt).rgb, vec3<f32>(0.0));

    let e = max(textureSample(src_tex, lin_sampler, uv + vec2<f32>(-2.0, -2.0) * dt).rgb, vec3<f32>(0.0));
    let f = max(textureSample(src_tex, lin_sampler, uv + vec2<f32>( 2.0, -2.0) * dt).rgb, vec3<f32>(0.0));
    let g = max(textureSample(src_tex, lin_sampler, uv + vec2<f32>(-2.0,  2.0) * dt).rgb, vec3<f32>(0.0));
    let h = max(textureSample(src_tex, lin_sampler, uv + vec2<f32>( 2.0,  2.0) * dt).rgb, vec3<f32>(0.0));

    let i = max(textureSample(src_tex, lin_sampler, uv + vec2<f32>( 0.0, -2.0) * dt).rgb, vec3<f32>(0.0));
    let j = max(textureSample(src_tex, lin_sampler, uv + vec2<f32>(-2.0,  0.0) * dt).rgb, vec3<f32>(0.0));
    let k = max(textureSample(src_tex, lin_sampler, uv + vec2<f32>( 2.0,  0.0) * dt).rgb, vec3<f32>(0.0));
    let l = max(textureSample(src_tex, lin_sampler, uv + vec2<f32>( 0.0,  2.0) * dt).rgb, vec3<f32>(0.0));
    let m = max(textureSample(src_tex, lin_sampler, uv).rgb, vec3<f32>(0.0));

    let g0 = (a + b + c + d) * 0.25;
    let g1 = (e + i + j + m) * 0.25;
    let g2 = (i + f + m + k) * 0.25;
    let g3 = (j + m + g + l) * 0.25;
    let g4 = (m + k + l + h) * 0.25;

    let out_rgb = g0 * 0.5 + (g1 + g2 + g3 + g4) * 0.125;
    return vec4<f32>(out_rgb, 1.0);
}

@fragment
fn fs_bloom_upsample(in: FsOut) -> @location(0) vec4<f32> {
    let d = u.texel_threshold.xy * max(u.params.x, 0.1);
    let uv = in.uv;

    // 9-tap 3x3 tent filter ([1, 2, 1; 2, 4, 2; 1, 2, 1] / 16).
    let s0 = textureSample(src_tex, lin_sampler, uv + vec2<f32>(-d.x, -d.y)).rgb;
    let s1 = textureSample(src_tex, lin_sampler, uv + vec2<f32>( 0.0, -d.y)).rgb * 2.0;
    let s2 = textureSample(src_tex, lin_sampler, uv + vec2<f32>( d.x, -d.y)).rgb;
    let s3 = textureSample(src_tex, lin_sampler, uv + vec2<f32>(-d.x,  0.0)).rgb * 2.0;
    let s4 = textureSample(src_tex, lin_sampler, uv).rgb * 4.0;
    let s5 = textureSample(src_tex, lin_sampler, uv + vec2<f32>( d.x,  0.0)).rgb * 2.0;
    let s6 = textureSample(src_tex, lin_sampler, uv + vec2<f32>(-d.x,  d.y)).rgb;
    let s7 = textureSample(src_tex, lin_sampler, uv + vec2<f32>( 0.0,  d.y)).rgb * 2.0;
    let s8 = textureSample(src_tex, lin_sampler, uv + vec2<f32>( d.x,  d.y)).rgb;

    let tent = (s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8) * (1.0 / 16.0);
    return vec4<f32>(max(tent, vec3<f32>(0.0)) * max(u.params.y, 0.0), 1.0);
}
"#;

const COMPOSITE_WGSL: &str = r#"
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

struct CompositeUniforms {
    params: vec4<f32>,
    mode: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: CompositeUniforms;
@group(0) @binding(1) var lin_sampler: sampler;
@group(0) @binding(2) var hdr_tex: texture_2d<f32>;
@group(0) @binding(3) var ao_tex: texture_2d<f32>;
@group(0) @binding(4) var bloom_tex: texture_2d<f32>;

// Stephen Hill's RRT + ODT fitted ACES Filmic curve (explicit row dot products preserve D65 white).
fn tonemap_aces(c: vec3<f32>) -> vec3<f32> {
    let ap1 = vec3<f32>(
        dot(c, vec3<f32>(0.59719, 0.35458, 0.04823)),
        dot(c, vec3<f32>(0.07600, 0.90834, 0.01566)),
        dot(c, vec3<f32>(0.02840, 0.13383, 0.83777)),
    );
    let a = ap1 * (ap1 + vec3<f32>(0.0245786)) - vec3<f32>(0.000090537);
    let b = ap1 * (0.983729 * ap1 + vec3<f32>(0.4329510)) + vec3<f32>(0.238081);
    let v = a / b;
    let out = vec3<f32>(
        dot(v, vec3<f32>( 1.60475, -0.53108, -0.07367)),
        dot(v, vec3<f32>(-0.10208,  1.10813, -0.00605)),
        dot(v, vec3<f32>(-0.00327, -0.07276,  1.07602)),
    );
    return clamp(out, vec3<f32>(0.0), vec3<f32>(1.0));
}

// Troy Sobotka / Benjamin Wrensch AgX minimal display transform returning linear [0..1] RGB.
fn agx_contrast(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2
        - 40.14 * x4 * x
        + 31.96 * x4
        - 6.868 * x2 * x
        + 0.4298 * x2
        + 0.1191 * x
        - vec3<f32>(0.00232);
}

fn tonemap_agx(c: vec3<f32>) -> vec3<f32> {
    let inset = max(
        vec3<f32>(
            dot(c, vec3<f32>(0.84247906, 0.07843360, 0.07922375)),
            dot(c, vec3<f32>(0.04232824, 0.87846864, 0.07916613)),
            dot(c, vec3<f32>(0.04237565, 0.07843360, 0.87914297)),
        ),
        vec3<f32>(1e-10),
    );
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    let ev = clamp((log2(inset) - vec3<f32>(min_ev)) / (max_ev - min_ev), vec3<f32>(0.0), vec3<f32>(1.0));
    let curved = agx_contrast(ev);
    let outset = clamp(
        vec3<f32>(
            dot(curved, vec3<f32>( 1.19687901, -0.09802088, -0.09902974)),
            dot(curved, vec3<f32>(-0.05289685,  1.15190313, -0.09896118)),
            dot(curved, vec3<f32>(-0.05297164, -0.09804345,  1.15107367)),
        ),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    return pow(outset, vec3<f32>(2.2));
}

@fragment
fn fs_composite(in: FsOut) -> @location(0) vec4<f32> {
    // Unconditional texture sampling in uniform control flow.
    let hdr_sample = textureSample(hdr_tex, lin_sampler, in.uv);
    let ao_sample = textureSample(ao_tex, lin_sampler, in.uv).r;
    let bloom_sample = textureSample(bloom_tex, lin_sampler, in.uv).rgb;

    var hdr = max(hdr_sample.rgb, vec3<f32>(0.0));
    if u.params.z > 0.5 {
        // Shield self-luminous / blazing HDR emissive pixels from ambient occlusion darkening.
        let lum = dot(hdr, vec3<f32>(0.2126, 0.7152, 0.0722));
        let shield = clamp((lum - 1.0) * 0.5, 0.0, 1.0);
        hdr = hdr * mix(ao_sample, 1.0, shield);
    }
    if u.params.w > 0.5 {
        hdr = hdr + max(bloom_sample, vec3<f32>(0.0)) * max(u.params.y, 0.0);
    }

    let exposed = hdr * max(u.params.x, 0.0);
    let tm = u.mode.x;
    var ldr = clamp(exposed, vec3<f32>(0.0), vec3<f32>(1.0));
    if tm > 2.5 {
        ldr = tonemap_agx(exposed);
    } else if tm > 1.5 {
        ldr = tonemap_aces(exposed);
    } else if tm > 0.5 {
        ldr = exposed / (vec3<f32>(1.0) + exposed);
    }

    // Store sqrt perceptual luma in `.a` for FXAA 3.11 edge detection (or `1.0` when FXAA is off).
    let perceptual_luma = sqrt(clamp(dot(ldr, vec3<f32>(0.299, 0.587, 0.114)), 0.0, 1.0));
    let out_alpha = select(1.0, perceptual_luma, u.mode.y > 0.5);
    return vec4<f32>(ldr, out_alpha);
}
"#;

const FXAA_WGSL: &str = r#"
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

struct FxaaUniforms {
    texel_size: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FxaaUniforms;
@group(0) @binding(1) var lin_sampler: sampler;
@group(0) @binding(2) var ldr_tex: texture_2d<f32>;

const EDGE_THRESHOLD_MIN: f32 = 0.0312;
const EDGE_THRESHOLD: f32 = 0.125;
const SUBPIXEL_QUALITY: f32 = 0.75;
const STEP_SIZES: array<f32, 8> = array<f32, 8>(1.0, 1.0, 1.0, 1.5, 2.0, 2.0, 2.0, 4.0);

@fragment
fn fs_fxaa(in: FsOut) -> @location(0) vec4<f32> {
    let dt = u.texel_size.xy;
    let uv = in.uv;

    // Sample the 3x3 neighborhood unconditionally at the top of `fs_fxaa`.
    let center = textureSample(ldr_tex, lin_sampler, uv);
    let luma_m  = center.a;
    let luma_n  = textureSample(ldr_tex, lin_sampler, uv + vec2<f32>( 0.0, -dt.y)).a;
    let luma_s  = textureSample(ldr_tex, lin_sampler, uv + vec2<f32>( 0.0,  dt.y)).a;
    let luma_w  = textureSample(ldr_tex, lin_sampler, uv + vec2<f32>(-dt.x,  0.0)).a;
    let luma_e  = textureSample(ldr_tex, lin_sampler, uv + vec2<f32>( dt.x,  0.0)).a;
    let luma_nw = textureSample(ldr_tex, lin_sampler, uv + vec2<f32>(-dt.x, -dt.y)).a;
    let luma_ne = textureSample(ldr_tex, lin_sampler, uv + vec2<f32>( dt.x, -dt.y)).a;
    let luma_sw = textureSample(ldr_tex, lin_sampler, uv + vec2<f32>(-dt.x,  dt.y)).a;
    let luma_se = textureSample(ldr_tex, lin_sampler, uv + vec2<f32>( dt.x,  dt.y)).a;

    let luma_min = min(luma_m, min(min(luma_n, luma_s), min(luma_w, luma_e)));
    let luma_max = max(luma_m, max(max(luma_n, luma_s), max(luma_w, luma_e)));
    let luma_range = luma_max - luma_min;

    if luma_range < max(EDGE_THRESHOLD_MIN, luma_max * EDGE_THRESHOLD) {
        return vec4<f32>(center.rgb, 1.0);
    }

    // Sub-pixel aliasing blend factor.
    let luma_avg = (2.0 * (luma_n + luma_s + luma_w + luma_e) + (luma_nw + luma_ne + luma_sw + luma_se)) * (1.0 / 12.0);
    let subpix_offset = clamp(abs(luma_avg - luma_m) / max(luma_range, 1e-5), 0.0, 1.0);
    let subpix_smooth = smoothstep(0.0, 1.0, subpix_offset);
    let subpix_final = subpix_smooth * subpix_smooth * SUBPIXEL_QUALITY;

    // Edge orientation (horizontal vs vertical).
    let edge_horz = abs(luma_nw - 2.0 * luma_n + luma_ne)
        + 2.0 * abs(luma_w - 2.0 * luma_m + luma_e)
        + abs(luma_sw - 2.0 * luma_s + luma_se);
    let edge_vert = abs(luma_nw - 2.0 * luma_w + luma_sw)
        + 2.0 * abs(luma_n - 2.0 * luma_m + luma_s)
        + abs(luma_ne - 2.0 * luma_e + luma_se);
    let is_horz = edge_horz >= edge_vert;

    let luma1 = select(luma_w, luma_n, is_horz);
    let luma2 = select(luma_e, luma_s, is_horz);
    let grad1 = abs(luma1 - luma_m);
    let grad2 = abs(luma2 - luma_m);
    let is_1_steepest = grad1 >= grad2;
    let grad_scaled = 0.25 * max(grad1, grad2);

    var step_len = select(dt.x, dt.y, is_horz);
    var luma_local_avg = 0.0;
    if is_1_steepest {
        step_len = -step_len;
        luma_local_avg = 0.5 * (luma1 + luma_m);
    } else {
        luma_local_avg = 0.5 * (luma2 + luma_m);
    }

    var edge_uv = uv;
    if is_horz {
        edge_uv.y += step_len * 0.5;
    } else {
        edge_uv.x += step_len * 0.5;
    }

    // 8-step bidirectional edge-end walk using explicit mip-0 `textureSampleLevel`
    // (100% legal in non-uniform control flow across all WebGPU / Naga backends).
    let tangent_step = select(vec2<f32>(0.0, dt.y), vec2<f32>(dt.x, 0.0), is_horz);
    var uv1 = edge_uv - tangent_step;
    var uv2 = edge_uv + tangent_step;
    var luma_end1 = textureSampleLevel(ldr_tex, lin_sampler, uv1, 0.0).a - luma_local_avg;
    var luma_end2 = textureSampleLevel(ldr_tex, lin_sampler, uv2, 0.0).a - luma_local_avg;
    var reached1 = abs(luma_end1) >= grad_scaled;
    var reached2 = abs(luma_end2) >= grad_scaled;

    for (var i: u32 = 1u; i < 8u; i = i + 1u) {
        if reached1 && reached2 {
            break;
        }
        let jump = tangent_step * STEP_SIZES[i];
        if !reached1 {
            uv1 -= jump;
            luma_end1 = textureSampleLevel(ldr_tex, lin_sampler, uv1, 0.0).a - luma_local_avg;
            reached1 = abs(luma_end1) >= grad_scaled;
        }
        if !reached2 {
            uv2 += jump;
            luma_end2 = textureSampleLevel(ldr_tex, lin_sampler, uv2, 0.0).a - luma_local_avg;
            reached2 = abs(luma_end2) >= grad_scaled;
        }
    }

    let dist1 = select(uv.y - uv1.y, uv.x - uv1.x, is_horz);
    let dist2 = select(uv2.y - uv.y, uv2.x - uv.x, is_horz);
    let is_dir1 = dist1 < dist2;
    let dist_min = min(dist1, dist2);
    let span = max(dist1 + dist2, 1e-5);

    let luma_end_near = select(luma_end2, luma_end1, is_dir1);
    let is_luma_m_smaller = luma_m < luma_local_avg;
    let good_span = (luma_end_near < 0.0) != is_luma_m_smaller;
    let edge_offset = select(0.0, 0.5 - dist_min / span, good_span);

    let final_offset = max(edge_offset, subpix_final);
    var final_uv = uv;
    if is_horz {
        final_uv.y += final_offset * step_len;
    } else {
        final_uv.x += final_offset * step_len;
    }

    let aa_rgb = textureSampleLevel(ldr_tex, lin_sampler, final_uv, 0.0).rgb;
    return vec4<f32>(aa_rgb, 1.0);
}
"#;

#[derive(Debug)]
struct SsaoPipelines {
    ssao_bgl: wgpu::BindGroupLayout,
    blur_bgl: wgpu::BindGroupLayout,
    ssao_pipeline: wgpu::RenderPipeline,
    blur_pipeline: wgpu::RenderPipeline,
}

impl SsaoPipelines {
    fn new(device: &wgpu::Device, multisampled: bool) -> Self {
        let depth_decl = if multisampled {
            SSAO_DEPTH_MSAA_DECL
        } else {
            SSAO_DEPTH_1X_DECL
        };
        let ssao_src = format!("{FULLSCREEN_VS_WGSL}\n{depth_decl}\n{SSAO_BODY_WGSL}");
        let blur_src = format!("{FULLSCREEN_VS_WGSL}\n{depth_decl}\n{SSAO_BLUR_BODY_WGSL}");

        let ssao_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-ssao-shader"),
            source: wgpu::ShaderSource::Wgsl(ssao_src.into()),
        });
        let blur_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-ssao-blur-shader"),
            source: wgpu::ShaderSource::Wgsl(blur_src.into()),
        });

        let depth_entry = wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled,
            },
            count: None,
        };

        let ssao_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ssao-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::FRAGMENT), depth_entry],
        });
        let blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ssao-blur-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                depth_entry,
                sampled_texture_entry(2),
            ],
        });

        let ssao_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-ssao-pl"),
            bind_group_layouts: &[Some(&ssao_bgl)],
            immediate_size: 0,
        });
        let blur_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-ssao-blur-pl"),
            bind_group_layouts: &[Some(&blur_bgl)],
            immediate_size: 0,
        });

        let ssao_pipeline = create_fullscreen_pipeline(
            device,
            "relic-ssao-pipeline",
            &ssao_pl,
            &ssao_shader,
            "fs_ssao",
            AO_COLOR_FORMAT,
            None,
        );
        let blur_pipeline = create_fullscreen_pipeline(
            device,
            "relic-ssao-blur-pipeline",
            &blur_pl,
            &blur_shader,
            "fs_ssao_blur",
            AO_COLOR_FORMAT,
            None,
        );

        Self {
            ssao_bgl,
            blur_bgl,
            ssao_pipeline,
            blur_pipeline,
        }
    }
}

#[derive(Debug)]
struct BloomMip {
    width: u32,
    height: u32,
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
}

#[derive(Debug)]
struct PostAttachments {
    _ao_raw_tex: wgpu::Texture,
    ao_raw_view: wgpu::TextureView,
    _ao_blur_tex: wgpu::Texture,
    ao_blur_view: wgpu::TextureView,
    ssao_bg: wgpu::BindGroup,
    ssao_blur_bg: wgpu::BindGroup,
    bloom_mips: Vec<BloomMip>,
    bloom_down_bgs: Vec<wgpu::BindGroup>,
    bloom_up_bgs: Vec<wgpu::BindGroup>,
    _fxaa_ldr_tex: wgpu::Texture,
    fxaa_ldr_view: wgpu::TextureView,
    composite_bg: wgpu::BindGroup,
    fxaa_bg: wgpu::BindGroup,
}

fn create_2d_attachment(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        label: Some(label),
        ..Default::default()
    });
    (tex, view)
}

fn create_fullscreen_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    fs_entry: &str,
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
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
            targets: &color_target(format, blend),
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

/// Multi-stage HDR post-processing pipeline owning an `Rgba16Float` + `Depth32Float` scene
/// [`OffscreenTarget`] and executing SSAO, dual-filter HDR Bloom, ACES / AgX / Reinhard tone
/// mapping, and FXAA 3.11 anti-aliasing into any output target or swapchain view.
#[derive(Debug)]
pub struct EffectComposer {
    config: PostProcessConfig,
    hdr_target: OffscreenTarget,
    linear_sampler: wgpu::Sampler,
    ssao_1x: SsaoPipelines,
    ssao_msaa: SsaoPipelines,
    ssao_uniform_buf: wgpu::Buffer,
    bloom_bgl: wgpu::BindGroupLayout,
    bloom_prefilter_pipeline: wgpu::RenderPipeline,
    bloom_downsample_pipeline: wgpu::RenderPipeline,
    bloom_upsample_pipeline: wgpu::RenderPipeline,
    bloom_down_ubos: [wgpu::Buffer; MAX_BLOOM_MIPS],
    bloom_up_ubos: [wgpu::Buffer; MAX_BLOOM_MIPS],
    composite_shader: wgpu::ShaderModule,
    composite_bgl: wgpu::BindGroupLayout,
    composite_pl: wgpu::PipelineLayout,
    composite_pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    composite_uniform_buf: wgpu::Buffer,
    fxaa_shader: wgpu::ShaderModule,
    fxaa_bgl: wgpu::BindGroupLayout,
    fxaa_pl: wgpu::PipelineLayout,
    fxaa_pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    fxaa_uniform_buf: wgpu::Buffer,
    attachments: PostAttachments,
}

impl EffectComposer {
    /// Allocates an [`EffectComposer`] with [`PostProcessConfig::default()`] and an HDR scene
    /// target of `(width, height)` with `samples` (`1` or `4`).
    pub fn new(device: &wgpu::Device, width: u32, height: u32, samples: u32) -> Self {
        Self::with_config(device, width, height, samples, PostProcessConfig::default())
    }

    /// Allocates an [`EffectComposer`] with [`DEFAULT_SAMPLES`] (`4×` MSAA) and default config.
    pub fn default_hdr(device: &wgpu::Device, width: u32, height: u32) -> Self {
        Self::new(device, width, height, DEFAULT_SAMPLES)
    }

    /// Allocates an [`EffectComposer`] with explicit `(width, height, samples, config)`.
    pub fn with_config(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        samples: u32,
        config: PostProcessConfig,
    ) -> Self {
        let samples = sanitize_samples(samples);
        let hdr_formats = TargetFormats {
            color: HDR_COLOR_FORMAT,
            depth: DEPTH_FORMAT,
            samples,
        };
        let hdr_target = OffscreenTarget::new(device, width, height, hdr_formats);

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("relic-post-linear-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let ssao_1x = SsaoPipelines::new(device, false);
        let ssao_msaa = SsaoPipelines::new(device, true);
        let ssao_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-ssao-ub"),
            contents: bytemuck::bytes_of(&SsaoUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let bloom_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-bloom-shader"),
            source: wgpu::ShaderSource::Wgsl(BLOOM_WGSL.into()),
        });
        let bloom_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-bloom-bgl"),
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
        let bloom_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-bloom-pl"),
            bind_group_layouts: &[Some(&bloom_bgl)],
            immediate_size: 0,
        });
        let bloom_prefilter_pipeline = create_fullscreen_pipeline(
            device,
            "relic-bloom-prefilter-pipeline",
            &bloom_pl,
            &bloom_shader,
            "fs_bloom_prefilter",
            HDR_COLOR_FORMAT,
            None,
        );
        let bloom_downsample_pipeline = create_fullscreen_pipeline(
            device,
            "relic-bloom-downsample-pipeline",
            &bloom_pl,
            &bloom_shader,
            "fs_bloom_downsample",
            HDR_COLOR_FORMAT,
            None,
        );
        let additive_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let bloom_upsample_pipeline = create_fullscreen_pipeline(
            device,
            "relic-bloom-upsample-pipeline",
            &bloom_pl,
            &bloom_shader,
            "fs_bloom_upsample",
            HDR_COLOR_FORMAT,
            Some(additive_blend),
        );

        let bloom_down_ubos = std::array::from_fn(|i| {
            let label = format!("relic-bloom-down-ub-{i}");
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&label),
                contents: bytemuck::bytes_of(&BloomPassUniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });
        let bloom_up_ubos = std::array::from_fn(|i| {
            let label = format!("relic-bloom-up-ub-{i}");
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&label),
                contents: bytemuck::bytes_of(&BloomPassUniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });

        let composite_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-composite-shader"),
            source: wgpu::ShaderSource::Wgsl(COMPOSITE_WGSL.into()),
        });
        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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
            ],
        });
        let composite_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-composite-pl"),
            bind_group_layouts: &[Some(&composite_bgl)],
            immediate_size: 0,
        });
        let composite_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-composite-ub"),
            contents: bytemuck::bytes_of(&CompositeUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let fxaa_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-fxaa-shader"),
            source: wgpu::ShaderSource::Wgsl(FXAA_WGSL.into()),
        });
        let fxaa_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-fxaa-bgl"),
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
        let fxaa_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-fxaa-pl"),
            bind_group_layouts: &[Some(&fxaa_bgl)],
            immediate_size: 0,
        });
        let fxaa_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-fxaa-ub"),
            contents: bytemuck::bytes_of(&FxaaUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let mut composite_pipelines = HashMap::new();
        composite_pipelines.insert(
            FXAA_INTERMEDIATE_FORMAT,
            create_fullscreen_pipeline(
                device,
                "relic-composite-pipeline",
                &composite_pl,
                &composite_shader,
                "fs_composite",
                FXAA_INTERMEDIATE_FORMAT,
                None,
            ),
        );
        let mut fxaa_pipelines = HashMap::new();
        fxaa_pipelines.insert(
            FXAA_INTERMEDIATE_FORMAT,
            create_fullscreen_pipeline(
                device,
                "relic-fxaa-pipeline",
                &fxaa_pl,
                &fxaa_shader,
                "fs_fxaa",
                FXAA_INTERMEDIATE_FORMAT,
                None,
            ),
        );

        let active_ssao = if samples > 1 { &ssao_msaa } else { &ssao_1x };
        let attachments = Self::build_attachments(
            device,
            &hdr_target,
            &linear_sampler,
            active_ssao,
            &ssao_uniform_buf,
            &bloom_bgl,
            &bloom_down_ubos,
            &bloom_up_ubos,
            &composite_bgl,
            &composite_uniform_buf,
            &fxaa_bgl,
            &fxaa_uniform_buf,
        );

        Self {
            config,
            hdr_target,
            linear_sampler,
            ssao_1x,
            ssao_msaa,
            ssao_uniform_buf,
            bloom_bgl,
            bloom_prefilter_pipeline,
            bloom_downsample_pipeline,
            bloom_upsample_pipeline,
            bloom_down_ubos,
            bloom_up_ubos,
            composite_shader,
            composite_bgl,
            composite_pl,
            composite_pipelines,
            composite_uniform_buf,
            fxaa_shader,
            fxaa_bgl,
            fxaa_pl,
            fxaa_pipelines,
            fxaa_uniform_buf,
            attachments,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal attachment builder wires pre-allocated layouts and uniform buffers cleanly"
    )]
    fn build_attachments(
        device: &wgpu::Device,
        hdr_target: &OffscreenTarget,
        linear_sampler: &wgpu::Sampler,
        ssao_pipes: &SsaoPipelines,
        ssao_uniform_buf: &wgpu::Buffer,
        bloom_bgl: &wgpu::BindGroupLayout,
        bloom_down_ubos: &[wgpu::Buffer; MAX_BLOOM_MIPS],
        bloom_up_ubos: &[wgpu::Buffer; MAX_BLOOM_MIPS],
        composite_bgl: &wgpu::BindGroupLayout,
        composite_uniform_buf: &wgpu::Buffer,
        fxaa_bgl: &wgpu::BindGroupLayout,
        fxaa_uniform_buf: &wgpu::Buffer,
    ) -> PostAttachments {
        let (w, h) = (hdr_target.width(), hdr_target.height());

        let (ao_raw_tex, ao_raw_view) =
            create_2d_attachment(device, "relic-ssao-raw", w, h, AO_COLOR_FORMAT);
        let (ao_blur_tex, ao_blur_view) =
            create_2d_attachment(device, "relic-ssao-blur", w, h, AO_COLOR_FORMAT);

        let ssao_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-ssao-bg"),
            layout: &ssao_pipes.ssao_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ssao_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(hdr_target.depth_view()),
                },
            ],
        });
        let ssao_blur_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-ssao-blur-bg"),
            layout: &ssao_pipes.blur_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ssao_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(hdr_target.depth_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&ao_raw_view),
                },
            ],
        });

        let mut bloom_mips = Vec::with_capacity(MAX_BLOOM_MIPS);
        let mut mw = (w / 2).max(1);
        let mut mh = (h / 2).max(1);
        for level in 0..MAX_BLOOM_MIPS {
            let label = format!("relic-bloom-mip-{level}");
            let (tex, view) = create_2d_attachment(device, &label, mw, mh, HDR_COLOR_FORMAT);
            bloom_mips.push(BloomMip {
                width: mw,
                height: mh,
                _texture: tex,
                view,
            });
            if mw == 1 && mh == 1 {
                break;
            }
            mw = (mw / 2).max(1);
            mh = (mh / 2).max(1);
        }

        let mut bloom_down_bgs = Vec::with_capacity(bloom_mips.len());
        for level in 0..bloom_mips.len() {
            let src_view = if level == 0 {
                hdr_target.resolve_view()
            } else {
                &bloom_mips[level - 1].view
            };
            bloom_down_bgs.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-bloom-down-bg"),
                layout: bloom_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: bloom_down_ubos[level].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(src_view),
                    },
                ],
            }));
        }

        let mut bloom_up_bgs = Vec::with_capacity(bloom_mips.len());
        for level in 0..bloom_mips.len() {
            bloom_up_bgs.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-bloom-up-bg"),
                layout: bloom_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: bloom_up_ubos[level].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&bloom_mips[level].view),
                    },
                ],
            }));
        }

        let (fxaa_ldr_tex, fxaa_ldr_view) =
            create_2d_attachment(device, "relic-fxaa-ldr", w, h, FXAA_INTERMEDIATE_FORMAT);

        let composite_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-composite-bg"),
            layout: composite_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: composite_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(hdr_target.resolve_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&ao_blur_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&bloom_mips[0].view),
                },
            ],
        });

        let fxaa_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-fxaa-bg"),
            layout: fxaa_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: fxaa_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&fxaa_ldr_view),
                },
            ],
        });

        PostAttachments {
            _ao_raw_tex: ao_raw_tex,
            ao_raw_view,
            _ao_blur_tex: ao_blur_tex,
            ao_blur_view,
            ssao_bg,
            ssao_blur_bg,
            bloom_mips,
            bloom_down_bgs,
            bloom_up_bgs,
            _fxaa_ldr_tex: fxaa_ldr_tex,
            fxaa_ldr_view,
            composite_bg,
            fxaa_bg,
        }
    }

    fn rebuild_attachments(&mut self, device: &wgpu::Device) {
        let active_ssao = if self.hdr_target.samples() > 1 {
            &self.ssao_msaa
        } else {
            &self.ssao_1x
        };
        self.attachments = Self::build_attachments(
            device,
            &self.hdr_target,
            &self.linear_sampler,
            active_ssao,
            &self.ssao_uniform_buf,
            &self.bloom_bgl,
            &self.bloom_down_ubos,
            &self.bloom_up_ubos,
            &self.composite_bgl,
            &self.composite_uniform_buf,
            &self.fxaa_bgl,
            &self.fxaa_uniform_buf,
        );
    }

    /// Rebuilds the HDR scene target with `samples` (`1` or `4`) and returns the updated composer.
    #[must_use]
    pub fn with_samples(mut self, device: &wgpu::Device, samples: u32) -> Self {
        self.set_samples(device, samples);
        self
    }

    /// Updates the MSAA sample count (`1` or `4`) of [`Self::hdr_target`], reallocating attachments
    /// only when the sanitized sample count changes. Returns `true` if reallocated.
    pub fn set_samples(&mut self, device: &wgpu::Device, samples: u32) -> bool {
        let s = sanitize_samples(samples);
        if self.hdr_target.samples() == s {
            return false;
        }
        let formats = TargetFormats {
            samples: s,
            ..self.hdr_target.formats()
        };
        self.hdr_target = OffscreenTarget::new(
            device,
            self.hdr_target.width(),
            self.hdr_target.height(),
            formats,
        );
        self.rebuild_attachments(device);
        true
    }

    /// Width of the internal HDR scene target in pixels.
    #[inline]
    pub fn width(&self) -> u32 {
        self.hdr_target.width()
    }

    /// Height of the internal HDR scene target in pixels.
    #[inline]
    pub fn height(&self) -> u32 {
        self.hdr_target.height()
    }

    /// MSAA sample count (`1` or `4`) of the internal HDR scene target.
    #[inline]
    pub fn samples(&self) -> u32 {
        self.hdr_target.samples()
    }

    /// The `Rgba16Float` + `Depth32Float` [`OffscreenTarget`] into which the 3D scene should render
    /// before calling [`Self::encode_post`].
    #[inline]
    pub fn hdr_target(&self) -> &OffscreenTarget {
        &self.hdr_target
    }

    /// [`TargetFormats`] (`Rgba16Float`, `Depth32Float`, `samples`) that 3D passes must be
    /// compiled against when drawing into [`Self::hdr_target`].
    #[inline]
    pub fn hdr_formats(&self) -> TargetFormats {
        self.hdr_target.formats()
    }

    /// Active [`PostProcessConfig`].
    #[inline]
    pub fn config(&self) -> &PostProcessConfig {
        &self.config
    }

    /// Mutable reference to the active [`PostProcessConfig`].
    #[inline]
    pub fn config_mut(&mut self) -> &mut PostProcessConfig {
        &mut self.config
    }

    /// Replaces the active [`PostProcessConfig`].
    #[inline]
    pub fn set_config(&mut self, config: PostProcessConfig) {
        self.config = config;
    }

    /// Resizes the HDR target, SSAO buffers, Bloom mip pyramid, and FXAA intermediate target in
    /// place when `(width, height)` (clamped to `>= 1`) changes. Returns `true` if reallocated.
    pub fn ensure_size(&mut self, device: &wgpu::Device, width: u32, height: u32) -> bool {
        if !self.hdr_target.ensure_size(device, width, height) {
            return false;
        }
        self.rebuild_attachments(device);
        true
    }

    /// Begins the HDR scene render pass on [`Self::hdr_target`], clearing color to `clear` and
    /// depth to `1.0`.
    #[inline]
    pub fn begin_hdr<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
        clear: wgpu::Color,
    ) -> wgpu::RenderPass<'e> {
        self.hdr_target.begin(encoder, clear)
    }

    fn ensure_composite_pipeline(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        if self.composite_pipelines.contains_key(&format) {
            return;
        }
        let pipeline = create_fullscreen_pipeline(
            device,
            "relic-composite-pipeline",
            &self.composite_pl,
            &self.composite_shader,
            "fs_composite",
            format,
            None,
        );
        self.composite_pipelines.insert(format, pipeline);
    }

    fn ensure_fxaa_pipeline(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        if self.fxaa_pipelines.contains_key(&format) {
            return;
        }
        let pipeline = create_fullscreen_pipeline(
            device,
            "relic-fxaa-pipeline",
            &self.fxaa_pl,
            &self.fxaa_shader,
            "fs_fxaa",
            format,
            None,
        );
        self.fxaa_pipelines.insert(format, pipeline);
    }

    /// Executes all enabled post-processing stages (SSAO + bilateral blur, dual-filter HDR bloom,
    /// tone-mapping composite, and FXAA 3.11) from [`Self::hdr_target`] into `output`.
    pub fn encode_post(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &Camera,
        output: &OffscreenTarget,
    ) {
        self.encode_post_to_view(
            device,
            queue,
            encoder,
            camera,
            output.resolve_view(),
            output.formats().color,
            output.width(),
            output.height(),
        );
    }

    /// Executes all enabled post-processing stages from [`Self::hdr_target`] into an arbitrary
    /// `1×` destination `dst_view` (`dst_format`, `width × height`).
    pub fn encode_post_to_view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &Camera,
        dst_view: &wgpu::TextureView,
        dst_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) {
        let _ = (width, height);
        let hdr_w = self.hdr_target.width().max(1) as f32;
        let hdr_h = self.hdr_target.height().max(1) as f32;

        let run_ssao = self.config.ssao.enabled && self.config.ssao.intensity > 0.0;
        let run_bloom = self.config.bloom.enabled && self.config.bloom.intensity > 0.0;
        let run_fxaa = self.config.fxaa;

        // Stage 1: Depth-reconstructed SSAO + 5x5 depth-aware cross-bilateral blur.
        if run_ssao {
            let proj = camera.proj_matrix();
            let inv_proj = proj.inverse();
            let ssao_u = SsaoUniforms {
                proj: proj.to_cols_array_2d(),
                inv_proj: inv_proj.to_cols_array_2d(),
                viewport: [hdr_w, hdr_h, 1.0 / hdr_w, 1.0 / hdr_h],
                params: [
                    self.config.ssao.radius.max(0.01),
                    self.config.ssao.bias.max(0.0),
                    self.config.ssao.intensity.max(0.0),
                    0.0,
                ],
            };
            queue.write_buffer(&self.ssao_uniform_buf, 0, bytemuck::bytes_of(&ssao_u));

            let ssao_pipes = if self.hdr_target.samples() > 1 {
                &self.ssao_msaa
            } else {
                &self.ssao_1x
            };

            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("relic-ssao-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.attachments.ao_raw_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&ssao_pipes.ssao_pipeline);
                pass.set_bind_group(0, &self.attachments.ssao_bg, &[]);
                pass.draw(0..3, 0..1);
            }

            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("relic-ssao-blur-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.attachments.ao_blur_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&ssao_pipes.blur_pipeline);
                pass.set_bind_group(0, &self.attachments.ssao_blur_bg, &[]);
                pass.draw(0..3, 0..1);
            }
        }

        // Stage 2: Jimenez 13-tap dual-filter HDR bloom mip pyramid + 9-tap tent additive upsample.
        if run_bloom {
            let mip_count = self.attachments.bloom_mips.len();
            let threshold = self.config.bloom.threshold.max(0.0);
            let knee = self.config.bloom.knee.max(1e-4);
            let tent_radius = self.config.bloom.radius.clamp(0.1, 3.0);
            let upsample_weight = self.config.bloom.radius.clamp(0.05, 1.5);

            for level in 0..mip_count {
                let (src_w, src_h) = if level == 0 {
                    (hdr_w, hdr_h)
                } else {
                    let prev = &self.attachments.bloom_mips[level - 1];
                    (prev.width as f32, prev.height as f32)
                };
                let down_u = BloomPassUniforms {
                    texel_threshold: [1.0 / src_w, 1.0 / src_h, threshold, knee],
                    params: [tent_radius, 1.0, 0.0, 0.0],
                };
                queue.write_buffer(&self.bloom_down_ubos[level], 0, bytemuck::bytes_of(&down_u));

                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("relic-bloom-downsample-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.attachments.bloom_mips[level].view,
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
                if level == 0 {
                    pass.set_pipeline(&self.bloom_prefilter_pipeline);
                } else {
                    pass.set_pipeline(&self.bloom_downsample_pipeline);
                }
                pass.set_bind_group(0, &self.attachments.bloom_down_bgs[level], &[]);
                pass.draw(0..3, 0..1);
            }

            for level in (1..mip_count).rev() {
                let src_mip = &self.attachments.bloom_mips[level];
                let up_u = BloomPassUniforms {
                    texel_threshold: [
                        1.0 / (src_mip.width as f32),
                        1.0 / (src_mip.height as f32),
                        0.0,
                        0.0,
                    ],
                    params: [tent_radius, upsample_weight, 0.0, 0.0],
                };
                queue.write_buffer(&self.bloom_up_ubos[level], 0, bytemuck::bytes_of(&up_u));

                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("relic-bloom-upsample-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.attachments.bloom_mips[level - 1].view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.bloom_upsample_pipeline);
                pass.set_bind_group(0, &self.attachments.bloom_up_bgs[level], &[]);
                pass.draw(0..3, 0..1);
            }
        }

        // Stage 3: HDR + AO + Bloom composite + display Tone Mapping (`None`, `Reinhard`, `Aces`, `AgX`).
        let composite_dst_format = if run_fxaa {
            FXAA_INTERMEDIATE_FORMAT
        } else {
            dst_format
        };
        self.ensure_composite_pipeline(device, composite_dst_format);

        let comp_u = CompositeUniforms {
            params: [
                self.config.exposure.max(0.0),
                self.config.bloom.intensity.max(0.0),
                if run_ssao { 1.0 } else { 0.0 },
                if run_bloom { 1.0 } else { 0.0 },
            ],
            mode: [
                self.config.tone_mapping.code(),
                if run_fxaa { 1.0 } else { 0.0 },
                0.0,
                0.0,
            ],
        };
        queue.write_buffer(&self.composite_uniform_buf, 0, bytemuck::bytes_of(&comp_u));

        if let Some(comp_pipeline) = self.composite_pipelines.get(&composite_dst_format) {
            let stage3_view = if run_fxaa {
                &self.attachments.fxaa_ldr_view
            } else {
                dst_view
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("relic-composite-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: stage3_view,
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
            pass.set_pipeline(comp_pipeline);
            pass.set_bind_group(0, &self.attachments.composite_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        // Stage 4: FXAA 3.11 perceptual-luma anti-aliasing pass into `dst_view`.
        if run_fxaa {
            self.ensure_fxaa_pipeline(device, dst_format);
            let fxaa_u = FxaaUniforms {
                texel_size: [1.0 / hdr_w, 1.0 / hdr_h, hdr_w, hdr_h],
            };
            queue.write_buffer(&self.fxaa_uniform_buf, 0, bytemuck::bytes_of(&fxaa_u));

            if let Some(fxaa_pipeline) = self.fxaa_pipelines.get(&dst_format) {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("relic-fxaa-pass"),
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
                pass.set_pipeline(fxaa_pipeline);
                pass.set_bind_group(0, &self.attachments.fxaa_bg, &[]);
                pass.draw(0..3, 0..1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::FRAC_PI_4;

    use glam::{Quat, Vec3};
    use relic_core::{OrthographicCamera, PerspectiveCamera};

    use super::*;
    use crate::{
        GpuContext, InstanceData, InstancedMeshPass, Lighting, SceneLighting, ShadowAtlas,
    };

    #[test]
    fn post_process_gpu_uniform_layouts_are_16_byte_aligned_and_configs_build() {
        assert_eq!(std::mem::size_of::<SsaoUniforms>(), 160);
        assert_eq!(std::mem::size_of::<SsaoUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<BloomPassUniforms>(), 32);
        assert_eq!(std::mem::size_of::<BloomPassUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<CompositeUniforms>(), 32);
        assert_eq!(std::mem::size_of::<CompositeUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<FxaaUniforms>(), 16);
        assert_eq!(std::mem::size_of::<FxaaUniforms>() % 16, 0);

        let cfg = PostProcessConfig::default()
            .with_ssao(
                SsaoConfig::default()
                    .with_radius(0.75)
                    .with_bias(0.03)
                    .with_intensity(1.5),
            )
            .with_bloom(
                BloomConfig::default()
                    .with_threshold(1.1)
                    .with_knee(0.4)
                    .with_intensity(0.55)
                    .with_radius(0.9),
            )
            .with_tone_mapping(ToneMapping::AgX)
            .with_exposure(1.25)
            .with_fxaa(false);
        assert_eq!(cfg.tone_mapping, ToneMapping::AgX);
        assert!((cfg.exposure - 1.25).abs() < 1e-6);
        assert!(!cfg.fxaa);
        assert!((cfg.ssao.radius - 0.75).abs() < 1e-6);
        assert!((cfg.bloom.intensity - 0.55).abs() < 1e-6);

        let stripped = cfg.without_ssao().without_bloom().without_fxaa();
        assert!(!stripped.ssao.enabled);
        assert!(!stripped.bloom.enabled);
        assert!(!stripped.fxaa);
        assert!(!SsaoConfig::disabled().enabled);
        assert!(!BloomConfig::disabled().enabled);
    }

    #[test]
    fn bloom_creates_visible_halo_around_blazing_hdr_sphere_and_zero_halo_when_disabled() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (128_u32, 128_u32);
        let out_target = OffscreenTarget::new(
            &gpu.device,
            w,
            h,
            TargetFormats {
                samples: 1,
                ..TargetFormats::default()
            },
        );
        let cam = OrthographicCamera::new(2.0, 1.0, 0.1, 20.0)
            .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);

        // Sphere of radius 0.22 at origin covers screen radius `(0.22 / 2.0) * 64 = 7.04` pixels
        // around `(64, 64)`. Sample halo at `(64 + 13, 64)` (`~6 px` outside the geometric silhouette!).
        let mut composer = EffectComposer::with_config(
            &gpu.device,
            w,
            h,
            4,
            PostProcessConfig::default()
                .without_ssao()
                .without_fxaa()
                .with_tone_mapping(ToneMapping::Aces),
        );
        let mut spheres =
            InstancedMeshPass::spheres(&gpu.device, composer.hdr_formats(), 20, 28, 2);
        let mut atlas = ShadowAtlas::with_size(&gpu.device, 64);
        atlas.ensure_initialized(&gpu.queue);

        let hdr_lighting = SceneLighting::default().with_hdr_output(true);
        let blazing_sphere = [InstanceData::sphere(Vec3::ZERO, 0.22, [12.0, 9.0, 4.0])
            .emissive()
            .unfogged()];
        spheres.upload_lit(
            &gpu.device,
            &gpu.queue,
            &cam,
            &hdr_lighting,
            atlas.dummy_view(),
            atlas.sampler(),
            &blazing_sphere,
        );

        let render_with_bloom = |comp: &mut EffectComposer, enabled: bool| -> Vec<u8> {
            comp.config_mut().bloom = if enabled {
                BloomConfig::default()
                    .with_threshold(0.85)
                    .with_intensity(0.65)
                    .with_radius(0.95)
            } else {
                BloomConfig::disabled()
            };
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut hdr_pass = comp.begin_hdr(&mut enc, wgpu::Color::BLACK);
                spheres.draw(&mut hdr_pass);
            }
            comp.encode_post(&gpu.device, &gpu.queue, &mut enc, &cam, &out_target);
            gpu.queue.submit([enc.finish()]);
            out_target
                .read_rgba(&gpu.device, &gpu.queue)
                .expect("readback")
        };

        let no_bloom = render_with_bloom(&mut composer, false);
        let with_bloom = render_with_bloom(&mut composer, true);

        let px = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
            let i = ((y * w + x) * 4) as usize;
            [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
        };

        // Outside sphere silhouette (`77, 64` is 13 px from center `64, 64`, well past radius 7.04 px).
        let halo_off = px(&no_bloom, 77, 64);
        let halo_on = px(&with_bloom, 77, 64);
        assert_eq!(
            [halo_off[0], halo_off[1], halo_off[2]],
            [0, 0, 0],
            "outside sphere silhouette must be pure black (0) without bloom, got {halo_off:?}"
        );
        assert!(
            halo_on[0] > 20 && halo_on[1] > 14,
            "bloom must illuminate surrounding halo pixels (> 12), got {halo_on:?}"
        );
    }

    #[test]
    fn ssao_darkens_90_degree_concave_corner_crease_at_1x_and_4x_msaa_while_flat_open_wall_stays_bright()
     {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (128_u32, 128_u32);
        let out_target = OffscreenTarget::new(
            &gpu.device,
            w,
            h,
            TargetFormats {
                samples: 1,
                ..TargetFormats::default()
            },
        );

        // Camera looks down at a 90° concave corner where a floor slab (`y = 0`) meets a vertical
        // back wall slab (`z = 0`) along the crease line `(x, 0, 0)`.
        let cam = PerspectiveCamera::new(0.85, 1.0, 0.2, 30.0)
            .look_at(Vec3::new(0.0, 2.4, 2.4), Vec3::new(0.0, 0.15, 0.15));

        // Pure uniform ambient lighting so without SSAO every pixel on floor and wall has identical brightness.
        let ambient_only = SceneLighting {
            ambient_color: [1.0, 1.0, 1.0],
            ambient_intensity: 0.95,
            environment_intensity: 0.0,
            rim_intensity: 0.0,
            lights: Vec::new(),
            hdr_output: true,
            ..SceneLighting::default()
        };

        let floor = InstanceData::box_at(
            Vec3::new(0.0, -0.25, 1.8),
            Vec3::new(8.0, 0.5, 4.0),
            Quat::IDENTITY,
            [0.88, 0.88, 0.88],
        )
        .with_metallic(0.0)
        .with_roughness(0.9)
        .unfogged();
        let back_wall = InstanceData::box_at(
            Vec3::new(0.0, 1.8, -0.25),
            Vec3::new(8.0, 4.0, 0.5),
            Quat::IDENTITY,
            [0.88, 0.88, 0.88],
        )
        .with_metallic(0.0)
        .with_roughness(0.9)
        .unfogged();

        let mut atlas = ShadowAtlas::with_size(&gpu.device, 64);
        atlas.ensure_initialized(&gpu.queue);

        let crease_pt = cam
            .project_to_screen(Vec3::new(0.0, 0.06, 0.06), w as f32, h as f32)
            .expect("crease in view");
        let open_floor_pt = cam
            .project_to_screen(Vec3::new(0.0, 0.0, 1.35), w as f32, h as f32)
            .expect("open floor in view");

        let avg_luma_3x3 = |rgba: &[u8], pt: [f32; 2]| -> f32 {
            let cx = pt[0].floor() as i32;
            let cy = pt[1].floor() as i32;
            let mut sum = 0.0_f32;
            let mut n = 0.0_f32;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let x = (cx + dx).clamp(0, w as i32 - 1) as u32;
                    let y = (cy + dy).clamp(0, h as i32 - 1) as u32;
                    let i = ((y * w + x) * 4) as usize;
                    sum += 0.2126 * f32::from(rgba[i])
                        + 0.7152 * f32::from(rgba[i + 1])
                        + 0.0722 * f32::from(rgba[i + 2]);
                    n += 1.0;
                }
            }
            sum / n
        };

        for samples in [1_u32, 4_u32] {
            let mut composer = EffectComposer::with_config(
                &gpu.device,
                w,
                h,
                samples,
                PostProcessConfig::default()
                    .without_bloom()
                    .without_fxaa()
                    .with_tone_mapping(ToneMapping::Aces),
            );
            let mut boxes = InstancedMeshPass::boxes(&gpu.device, composer.hdr_formats(), 4);
            boxes.upload_lit(
                &gpu.device,
                &gpu.queue,
                &cam,
                &ambient_only,
                atlas.dummy_view(),
                atlas.sampler(),
                &[floor, back_wall],
            );

            let render = |comp: &mut EffectComposer, ssao: SsaoConfig| -> Vec<u8> {
                comp.config_mut().ssao = ssao;
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                {
                    let mut hdr_pass = comp.begin_hdr(&mut enc, wgpu::Color::BLACK);
                    boxes.draw(&mut hdr_pass);
                }
                comp.encode_post(&gpu.device, &gpu.queue, &mut enc, &cam, &out_target);
                gpu.queue.submit([enc.finish()]);
                out_target
                    .read_rgba(&gpu.device, &gpu.queue)
                    .expect("readback")
            };

            let off = render(&mut composer, SsaoConfig::disabled());
            let on = render(
                &mut composer,
                SsaoConfig::default()
                    .with_radius(0.65)
                    .with_bias(0.02)
                    .with_intensity(1.8),
            );

            let crease_off = avg_luma_3x3(&off, crease_pt);
            let crease_on = avg_luma_3x3(&on, crease_pt);
            let open_off = avg_luma_3x3(&off, open_floor_pt);
            let open_on = avg_luma_3x3(&on, open_floor_pt);

            assert!(
                crease_on + 18.0 < crease_off && crease_on + 18.0 < open_on,
                "{samples}x MSAA: SSAO must darken 90-deg corner crease (crease_off={crease_off:.1}, crease_on={crease_on:.1}, open_on={open_on:.1})"
            );
            assert!(
                (open_off - open_on).abs() < 6.0 && open_on > 150.0,
                "{samples}x MSAA: flat open floor must stay bright without false self-occlusion (open_off={open_off:.1}, open_on={open_on:.1})"
            );
        }
    }

    #[test]
    fn tone_mapping_operators_and_exposure_compress_hdr_and_agx_desaturates_extreme_highlights() {
        use std::f32::consts::FRAC_PI_2;

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (32_u32, 32_u32);
        let out_target = OffscreenTarget::new(
            &gpu.device,
            w,
            h,
            TargetFormats {
                samples: 1,
                ..TargetFormats::default()
            },
        );
        let cam = OrthographicCamera::new(1.0, 1.0, 0.1, 10.0)
            .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);

        let mut composer = EffectComposer::with_config(
            &gpu.device,
            w,
            h,
            1,
            PostProcessConfig::default()
                .without_ssao()
                .without_bloom()
                .without_fxaa(),
        );
        let mut planes = InstancedMeshPass::planes(&gpu.device, composer.hdr_formats(), 2);
        let lighting = Lighting::default();

        let eval_color = |comp: &mut EffectComposer,
                          planes_pass: &mut InstancedMeshPass,
                          hdr_rgb: [f32; 3],
                          tm: ToneMapping,
                          exposure: f32|
         -> [u8; 3] {
            let quad = [InstanceData::new(
                Vec3::ZERO,
                Vec3::splat(4.0),
                Quat::from_rotation_x(FRAC_PI_2),
                hdr_rgb,
            )
            .emissive()
            .unfogged()];
            planes_pass.upload(&gpu.queue, &cam, &lighting, &quad);
            comp.config_mut().tone_mapping = tm;
            comp.config_mut().exposure = exposure;

            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = comp.begin_hdr(&mut enc, wgpu::Color::BLACK);
                planes_pass.draw(&mut pass);
            }
            comp.encode_post(&gpu.device, &gpu.queue, &mut enc, &cam, &out_target);
            gpu.queue.submit([enc.finish()]);
            let rgba = out_target
                .read_rgba(&gpu.device, &gpu.queue)
                .expect("readback");
            let idx = (((h / 2) * w + (w / 2)) * 4) as usize;
            [rgba[idx], rgba[idx + 1], rgba[idx + 2]]
        };

        // 1) High-intensity `[6.0, 2.5, 0.4]` HDR quad:
        //    `None` raw-clips R and G to `[255, 255, ...]`, while `Aces`, `AgX`, and `Reinhard`
        //    compress smoothly below 255 while preserving `R > G > B`.
        let none_px = eval_color(
            &mut composer,
            &mut planes,
            [6.0, 2.5, 0.4],
            ToneMapping::None,
            1.0,
        );
        let reinhard_px = eval_color(
            &mut composer,
            &mut planes,
            [6.0, 2.5, 0.4],
            ToneMapping::Reinhard,
            1.0,
        );
        let aces_px = eval_color(
            &mut composer,
            &mut planes,
            [6.0, 2.5, 0.4],
            ToneMapping::Aces,
            1.0,
        );
        let agx_px = eval_color(
            &mut composer,
            &mut planes,
            [6.0, 2.5, 0.4],
            ToneMapping::AgX,
            1.0,
        );

        assert_eq!(
            (none_px[0], none_px[1]),
            (255, 255),
            "ToneMapping::None must clip >1.0 channels to 255, got {none_px:?}"
        );
        for (label, px) in [
            ("Reinhard", reinhard_px),
            ("Aces", aces_px),
            ("AgX", agx_px),
        ] {
            assert!(
                px[0] < 255 && px[1] < 255 && px[0] > px[1] && px[1] > px[2],
                "{label} must compress [6.0, 2.5, 0.4] smoothly < 255 preserving R > G > B, got {px:?}"
            );
        }

        // 2) Exposure scaling: halving exposure darkens output monotonically.
        let low_exp = eval_color(
            &mut composer,
            &mut planes,
            [1.5, 1.0, 0.5],
            ToneMapping::Aces,
            0.35,
        );
        let high_exp = eval_color(
            &mut composer,
            &mut planes,
            [1.5, 1.0, 0.5],
            ToneMapping::Aces,
            1.4,
        );
        assert!(
            high_exp[0] > low_exp[0] + 45 && high_exp[1] > low_exp[1] + 40,
            "higher exposure must brighten tone-mapped output ({low_exp:?} vs {high_exp:?})"
        );

        // 3) Extreme `[12.0, 3.0, 0.08]` amber highlight: AgX desaturates intense highlights
        //    much closer to clean white (raising the weak blue channel) than raw-clipped `None`.
        let extreme_none = eval_color(
            &mut composer,
            &mut planes,
            [12.0, 3.0, 0.08],
            ToneMapping::None,
            1.0,
        );
        let extreme_agx = eval_color(
            &mut composer,
            &mut planes,
            [12.0, 3.0, 0.08],
            ToneMapping::AgX,
            1.0,
        );
        assert!(
            extreme_agx[2] > extreme_none[2] + 60,
            "AgX must desaturate extreme 12.0 highlight closer to white than None (AgX={extreme_agx:?}, None={extreme_none:?})"
        );
    }

    #[test]
    fn fxaa_anti_aliases_high_contrast_diagonal_staircase_at_1x_msaa_and_composer_resizes() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (96_u32, 96_u32);
        let out_target = OffscreenTarget::new(
            &gpu.device,
            w,
            h,
            TargetFormats {
                samples: 1,
                ..TargetFormats::default()
            },
        );
        let cam = OrthographicCamera::new(1.0, 1.0, 0.1, 10.0)
            .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);

        let mut composer = EffectComposer::with_config(
            &gpu.device,
            48,
            48,
            4,
            PostProcessConfig::default()
                .without_ssao()
                .without_bloom()
                .with_tone_mapping(ToneMapping::None),
        );
        // Exercise `set_samples(1)` and `ensure_size(96, 96)` dynamically.
        assert!(composer.set_samples(&gpu.device, 1));
        assert!(!composer.set_samples(&gpu.device, 1));
        assert!(composer.ensure_size(&gpu.device, w, h));
        assert!(!composer.ensure_size(&gpu.device, w, h));

        // Render a sharp white box rotated by 45 degrees (`FRAC_PI_4`) around Z at 1x MSAA so all 4
        // edges form crisp binary black/white diagonal staircases across the frame.
        let mut boxes = InstancedMeshPass::boxes(&gpu.device, composer.hdr_formats(), 2);
        let diamond = [InstanceData::box_at(
            Vec3::ZERO,
            Vec3::new(1.15, 1.15, 0.2),
            Quat::from_rotation_z(FRAC_PI_4),
            [1.0, 1.0, 1.0],
        )
        .emissive()
        .unfogged()];
        boxes.upload(&gpu.queue, &cam, &Lighting::default(), &diamond);

        let render_diagonal = |comp: &mut EffectComposer, fxaa: bool| -> Vec<u8> {
            comp.config_mut().fxaa = fxaa;
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = comp.begin_hdr(&mut enc, wgpu::Color::BLACK);
                boxes.draw(&mut pass);
            }
            comp.encode_post(&gpu.device, &gpu.queue, &mut enc, &cam, &out_target);
            gpu.queue.submit([enc.finish()]);
            out_target
                .read_rgba(&gpu.device, &gpu.queue)
                .expect("readback")
        };

        let aliased = render_diagonal(&mut composer, false);
        let smoothed = render_diagonal(&mut composer, true);

        let count_intermediate_grays = |rgba: &[u8]| -> usize {
            rgba.as_chunks::<4>()
                .0
                .iter()
                .filter(|px| (20..=235).contains(&px[0]))
                .count()
        };

        let gray_off = count_intermediate_grays(&aliased);
        let gray_on = count_intermediate_grays(&smoothed);
        assert_eq!(
            gray_off, 0,
            "1x MSAA without FXAA must produce binary 0/255 staircase pixels, got {gray_off} grays"
        );
        assert!(
            gray_on >= 120,
            "FXAA must produce intermediate anti-aliased gray blend pixels (20..=235) along diagonal edges, got {gray_on}"
        );
    }
}
