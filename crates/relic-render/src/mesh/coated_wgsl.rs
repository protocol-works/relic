//! Coated & micro-surface PBR WGSL shader permutation ([`super::MeshShadingProfile::CoatedSurface`])
//! for [`crate::InstancedMeshPass`].
//!
//! Selected automatically by [`crate::Renderer`] whenever a draw uses `clearcoat`, `wetness`,
//! Charlie velvet `sheen`, stochastic `glints`, custom dielectric `ior`, or `@group(2)`
//! `DetailMap` / `Parallax` / `hex_tiling` **without** screen-space refractive `transmission`,
//! thin-surface `translucency`, `anisotropy`, thin-film `iridescence`, or `shadow_catcher`
//! compositing. Drops `transmission_grab`, Beer–Lambert volume absorption, translucency registers,
//! anisotropic tangent frames (`aniso_t`, `aniso_b`, `ggx_d`), and thin-film iridescence varyings.

#[path = "coated_f16_wgsl.rs"]
mod f16_wgsl;

use crate::irradiance_volume::lit_irradiance_volume_wgsl;
use crate::light_clusters::{
    LIGHT_CLUSTER_WGSL, MeshShaderCaps, coated_light_point_tail_loop_wgsl,
    light_cluster_uniform_init_wgsl, light_prefix_loop_wgsl_with, wgsl_enable_directives,
};
use f16_wgsl::{
    COATED_BRDF_F16_NO_LTC_WGSL, COATED_BRDF_F16_WGSL, COATED_FRAGMENT_HEAD_F16_WGSL,
    COATED_FRAGMENT_MID_F16_WGSL, COATED_LIGHT_BODY_F16_NO_LTC_WGSL, COATED_LIGHT_BODY_F16_WGSL,
    COATED_POINT_BODY_F16_WGSL,
};

use super::super::InstanceData;
use super::super::glint_wgsl::GLINT_CORE_WGSL;
use super::super::lighting_ext_wgsl::LIGHTING_EXT_WGSL;
use super::super::lightmap_wgsl::LIGHTMAP_WGSL;
use super::super::shadow_wgsl::SHADOW_SAMPLING_WGSL;
use super::super::surface_detail_wgsl::{
    BASE_ALBEDO_WGSL, BASE_NORMAL_WGSL, BASE_SAMPLES_WGSL, DETAIL_ALBEDO_WGSL, DETAIL_NORMAL_WGSL,
    DETAIL_SAMPLES_WGSL, SURFACE_DETAIL_WGSL,
};
use super::super::wgsl::MESH_PLAIN_POINT_BODY_WGSL;
use super::brdf::{
    LEAN_PERTURB_NORMAL_WGSL, LEAN_SHARED_ENV_WGSL, LEAN_SHARED_LTC_ENV_WGSL,
    MESH_PLAIN_POINT_BODY_F16_WGSL,
};
use crate::mesh::physical_wgsl::ltc_wgsl::{
    ltc_coated_surface_evals_f32_literal, ltc_physical_light_dispatch_literal,
};

/// `10 × vec4<f32>` (`160` B of `192` B stride) instance attributes read by
/// [`super::MeshShadingProfile::CoatedSurface`] (`locations 3..=11` plus `location 14`
/// `lightmap_transform`, skipping `32` B of unused `volume_iridescence` and `aniso_film`).
pub(crate) const COATED_SURFACE_INSTANCE_ATTRS: [wgpu::VertexAttribute; 10] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: std::mem::offset_of!(InstanceData, pos_emissive) as u64,
        shader_location: 3,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: std::mem::offset_of!(InstanceData, scale_fog) as u64,
        shader_location: 4,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: std::mem::offset_of!(InstanceData, rotation) as u64,
        shader_location: 5,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: std::mem::offset_of!(InstanceData, color_metallic) as u64,
        shader_location: 6,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: std::mem::offset_of!(InstanceData, material_params) as u64,
        shader_location: 7,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: std::mem::offset_of!(InstanceData, uv_transform) as u64,
        shader_location: 8,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: std::mem::offset_of!(InstanceData, shadow_flags) as u64,
        shader_location: 9,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: std::mem::offset_of!(InstanceData, physical_params) as u64,
        shader_location: 10,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: std::mem::offset_of!(InstanceData, sheen_params) as u64,
        shader_location: 11,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: std::mem::offset_of!(InstanceData, lightmap_transform) as u64,
        shader_location: 14,
    },
];

pub(crate) const COATED_HEADER_WGSL: &str = r#"
const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

struct GpuLight {
    pos_kind: vec4<f32>,
    dir_range: vec4<f32>,
    color_intensity: vec4<f32>,
    spot_shadow: vec4<f32>,
};

struct ShadowSlot {
    light_view_proj: mat4x4<f32>,
    atlas_rect_bias: vec4<f32>,
};

struct SpotGoboSlot {
    light_view_proj: mat4x4<f32>,
    atlas_rect: vec4<f32>,
};

struct Uniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    fog_color: vec4<f32>,
    env_params: vec4<f32>,
    ambient: vec4<f32>,
    counts: vec4<f32>,
    ibl_params: vec4<f32>,
    csm_splits: vec4<f32>,
    camera_forward: vec4<f32>,
    light_grid: vec4<f32>,
    light_slices: vec4<f32>,
    irr_origin: vec4<f32>,
    irr_inv_size: vec4<f32>,
    irr_counts: vec4<f32>,
    irr_fog: vec4<f32>,
    light_gobo_slots: array<vec4<i32>, 32>,
    lights: array<GpuLight, 128>,
    shadows: array<ShadowSlot, 16>,
    gobos: array<SpotGoboSlot, 8>,
    view_proj_right: mat4x4<f32>,
    camera_pos_right: vec4<f32>,
    shadow_pcss_radii: array<vec4<f32>, 4>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var shadow_atlas: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
@group(0) @binding(3) var ibl_sampler: sampler;
@group(0) @binding(4) var ibl_irradiance: texture_cube<f32>;
@group(0) @binding(5) var ibl_prefiltered: texture_cube<f32>;
@group(0) @binding(6) var brdf_ltc_lut: texture_2d_array<f32>;

fn sample_brdf_lut(uv: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(brdf_ltc_lut, ibl_sampler, uv, 0, 0.0);
}

@group(1) @binding(0) var mat_sampler: sampler;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;
@group(1) @binding(2) var normal_tex: texture_2d<f32>;
@group(1) @binding(3) var roughness_tex: texture_2d<f32>;
@group(1) @binding(4) var emissive_tex: texture_2d<f32>;
@group(1) @binding(5) var ao_tex: texture_2d<f32>;

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn rotate_env_y(v: vec3<f32>, cos_yaw: f32, sin_yaw: f32) -> vec3<f32> {
    return vec3<f32>(
        v.x * cos_yaw + v.z * sin_yaw,
        v.y,
        -v.x * sin_yaw + v.z * cos_yaw,
    );
}

fn decode_oct_normal(e: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    return normalize(n);
}
"#;

const COATED_SOLID_VERTEX_WGSL: &str = r#"
struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal_oct: vec2<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) inst_pos_emissive: vec4<f32>,
    @location(4) inst_scale_fog: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
    @location(6) inst_color_metallic: vec4<f32>,
    @location(7) inst_material: vec4<f32>,
    @location(8) inst_uv_transform: vec4<f32>,
    @location(9) inst_shadow_flags: vec4<f32>,
    @location(10) inst_physical: vec4<f32>,
    @location(11) inst_sheen: vec4<f32>,
    @location(14) inst_lightmap: vec4<f32>,
    @location(15) lightmap_uv: vec2<f32>,
};

struct VertOut {
    @invariant @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) @interpolate(flat) color_metallic: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) @interpolate(flat) emissive_fog_shadow_ao: vec3<f32>,
    @location(5) @interpolate(flat) mat_params: vec4<f32>,
    @location(6) @interpolate(flat) physical_params: vec3<f32>,
    @location(7) @interpolate(flat) sheen_params: vec4<f32>,
    @location(8) @interpolate(flat) ao_glint: vec3<f32>,
    @location(9) lightmap_uv: vec2<f32>,
};

@vertex
fn vs_main(v: VertIn) -> VertOut {
    let scaled = v.pos * v.inst_scale_fog.xyz;
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);
    let safe_scale = max(abs(v.inst_scale_fog.xyz), vec3<f32>(1e-5));
    let local_normal = decode_oct_normal(v.normal_oct);
    let world_normal = normalize(quat_rotate(v.inst_rot, local_normal / safe_scale));
    let ior = clamp(v.inst_physical.w, 1.0, 2.5);
    let ior_r = (ior - 1.0) / (ior + 1.0);
    let base_dielec_f0 = clamp(ior_r * ior_r, 0.0, 0.25);

    var out: VertOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = world_normal;
    out.color_metallic = v.inst_color_metallic;
    out.uv = v.uv * v.inst_uv_transform.xy + v.inst_uv_transform.zw;
    out.emissive_fog_shadow_ao = vec3<f32>(
        v.inst_pos_emissive.w,
        v.inst_scale_fog.w,
        v.inst_shadow_flags.x,
    );
    out.mat_params = v.inst_material;
    out.physical_params = vec3<f32>(v.inst_physical.x, v.inst_physical.y, base_dielec_f0);
    out.sheen_params = v.inst_sheen;
    out.ao_glint = unpack_ao_glint(v.inst_shadow_flags.y);
    out.lightmap_uv = lightmap_atlas_uv(v.lightmap_uv, v.inst_lightmap);
    return out;
}
"#;

const COATED_VERTEX_WGSL: &str = r#"
struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal_oct: vec2<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) inst_pos_emissive: vec4<f32>,
    @location(4) inst_scale_fog: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
    @location(6) inst_color_metallic: vec4<f32>,
    @location(7) inst_material: vec4<f32>,
    @location(8) inst_uv_transform: vec4<f32>,
    @location(9) inst_shadow_flags: vec4<f32>,
    @location(10) inst_physical: vec4<f32>,
    @location(11) inst_sheen: vec4<f32>,
    @location(14) inst_lightmap: vec4<f32>,
    @location(15) lightmap_uv: vec2<f32>,
};

struct VertOut {
    @invariant @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) @interpolate(flat) color_metallic: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) @interpolate(flat) emissive_fog_shadow_ao: vec3<f32>,
    @location(5) @interpolate(flat) mat_params: vec4<f32>,
    @location(6) @interpolate(flat) physical_params: vec3<f32>,
    @location(7) @interpolate(flat) sheen_params: vec4<f32>,
    @location(8) @interpolate(flat) packed_cutoff: f32,
    @location(9) lightmap_uv: vec2<f32>,
    @location(10) @interpolate(flat) ao_glint: vec3<f32>,
};

@vertex
fn vs_main(v: VertIn) -> VertOut {
    let scaled = v.pos * v.inst_scale_fog.xyz;
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);
    let safe_scale = max(abs(v.inst_scale_fog.xyz), vec3<f32>(1e-5));
    let local_normal = decode_oct_normal(v.normal_oct);
    let world_normal = normalize(quat_rotate(v.inst_rot, local_normal / safe_scale));
    let ior = clamp(v.inst_physical.w, 1.0, 2.5);
    let ior_r = (ior - 1.0) / (ior + 1.0);
    let base_dielec_f0 = clamp(ior_r * ior_r, 0.0, 0.25);

    var out: VertOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = world_normal;
    out.color_metallic = v.inst_color_metallic;
    out.uv = v.uv * v.inst_uv_transform.xy + v.inst_uv_transform.zw;
    out.emissive_fog_shadow_ao = vec3<f32>(
        v.inst_pos_emissive.w,
        v.inst_scale_fog.w,
        v.inst_shadow_flags.x,
    );
    out.mat_params = v.inst_material;
    out.physical_params = vec3<f32>(v.inst_physical.x, v.inst_physical.y, base_dielec_f0);
    out.sheen_params = v.inst_sheen;
    out.packed_cutoff = v.inst_shadow_flags.z;
    out.lightmap_uv = lightmap_atlas_uv(v.lightmap_uv, v.inst_lightmap);
    out.ao_glint = unpack_ao_glint(v.inst_shadow_flags.y);
    return out;
}
"#;

pub(crate) const COATED_SOLID_ALPHA_WGSL: &str =
    "    let alpha = clamp(in.mat_params.z * albedo_sample.a, 0.0, 1.0);";

pub(crate) const COATED_CUTOUT_DISCARD_WGSL: &str = r#"    let alpha = clamp(in.mat_params.z * albedo_sample.a, 0.0, 1.0);
    if (cutout_discard_test(alpha, in.packed_cutoff, duv1, duv2, u.irr_fog.y)) {
        discard;
        return vec4<f32>(0.0);
    }"#;

pub(crate) const COATED_CUTOUT_COVERAGE_WGSL: &str = r#"    let raw_cutout_alpha = clamp(in.mat_params.z * albedo_sample.a, 0.0, 1.0);
    let alpha = coverage_alpha(
        raw_cutout_alpha, in.packed_cutoff, duv1, duv2, u.irr_fog.y,
    );
    if ((unpack_alpha_cutoff(in.packed_cutoff).x > 0.0) && (alpha <= 0.0)) {
        discard;
        return vec4<f32>(0.0);
    }"#;

pub(crate) const COATED_CUTOUT_HELPERS_WGSL: &str = r#"
fn unpack_alpha_cutoff(packed: f32) -> vec2<f32> {
    if (packed >= 0.0) {
        return vec2<f32>(packed, 0.0);
    }
    let raw = -packed;
    let q = floor((raw - 1e-5) * 0.5);
    return vec2<f32>(clamp(raw - q * 2.0, 0.0, 1.0), q * (1.0 / 512.0));
}

fn cutout_mip_level(duv1: vec2<f32>, duv2: vec2<f32>, lod_bias: f32) -> f32 {
    let size = vec2<f32>(textureDimensions(albedo_tex, 0));
    let texels = max(dot(duv1 * size, duv1 * size), dot(duv2 * size, duv2 * size));
    return max(0.5 * log2(max(texels, 1e-8)) + lod_bias, 0.0);
}

fn coverage_alpha(
    a: f32,
    packed_cutoff: f32,
    duv1: vec2<f32>,
    duv2: vec2<f32>,
    lod_bias: f32,
) -> f32 {
    let cp = unpack_alpha_cutoff(packed_cutoff);
    let cutoff = cp.x;
    let mip = cutout_mip_level(duv1, duv2, lod_bias);
    let kept = a * (1.0 + cp.y * mip);
    let sharpened = clamp((kept - cutoff) / max(fwidth(kept), 1e-4) + 0.5, 0.0, 1.0);
    return select(sharpened, a, cutoff <= 0.0);
}

fn cutout_discard_test(
    a: f32,
    packed_cutoff: f32,
    duv1: vec2<f32>,
    duv2: vec2<f32>,
    lod_bias: f32,
) -> bool {
    let cp = unpack_alpha_cutoff(packed_cutoff);
    let cutoff = cp.x;
    let mip = cutout_mip_level(duv1, duv2, lod_bias);
    let kept = a * (1.0 + cp.y * mip);
    let sharpened = clamp((kept - cutoff) / max(fwidth(kept), 1e-4) + 0.5, 0.0, 1.0);
    return (cutoff > 0.0) && (sharpened < 0.5);
}
"#;

pub(crate) const COATED_SOLID_SHADOW_FADE_WGSL: &str =
    "    let shadow_mode = in.emissive_fog_shadow_ao.z;";

pub(crate) const COATED_DITHER_SHADOW_FADE_WGSL: &str = r#"    let raw_shadow_fade = in.emissive_fog_shadow_ao.z;
    var shadow_mode = raw_shadow_fade;
    if (abs(raw_shadow_fade) >= 3.5) {
        let mag = abs(raw_shadow_fade) - 4.0;
        shadow_mode = floor(mag);
        let cov = mag - shadow_mode;
        let px = floor(in.clip_pos.xy);
        let ign = fract(52.9829189 * fract(0.06711056 * px.x + 0.00583715 * px.y));
        if (raw_shadow_fade > 0.0) {
            if (ign < (1.0 - cov)) {
                discard;
                return vec4<f32>(0.0);
            }
        } else if (ign >= cov) {
            discard;
            return vec4<f32>(0.0);
        }
    }"#;

macro_rules! coated_brdf_f32_base_wgsl {
    () => {
        r#"
fn d_ggx_a2(ndoth: f32, a2: f32) -> f32 {
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-12);
}

fn f_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    let max_f = max(vec3<f32>(1.0 - roughness), f0);
    return f0 + (max_f - f0) * pow5(clamp(1.0 - cos_theta, 0.0, 1.0));
}

fn d_charlie_inv(ndoth: f32, inv_alpha: f32) -> f32 {
    let sin2h = max(1.0 - ndoth * ndoth, 0.0078125);
    return (2.0 + inv_alpha) * pow(sin2h, inv_alpha * 0.5) / TAU;
}

fn v_neubelt(ndotv: f32, ndotl: f32) -> f32 {
    return 1.0 / max(4.0 * (ndotl + ndotv - ndotl * ndotv), 1e-4);
}

fn specular_aa_roughness(raw_roughness: f32, dn1: vec3<f32>, dn2: vec3<f32>) -> f32 {
    // Tokuyoshi & Kaplanyan: the shading normal's screen-space variance widens the GGX lobe
    // in alpha^2 space (alpha = roughness^2), capped at kappa = 0.18 per pixel.
    let kernel_alpha2 = min(0.5 * (dot(dn1, dn1) + dot(dn2, dn2)), 0.18);
    if (kernel_alpha2 <= 1e-8) {
        return raw_roughness;
    }
    let alpha = raw_roughness * raw_roughness;
    return clamp(sqrt(sqrt(alpha * alpha + kernel_alpha2)), 0.04, 1.0);
}

struct CoatedBrdfSurface {
    n: vec3<f32>,
    v: vec3<f32>,
    albedo_diff: vec3<f32>,
    f0: vec3<f32>,
    ndotv: f32,
    a2: f32,
    k_direct: f32,
    gv: f32,
    vis_v: f32,
    clearcoat: f32,
    cc_alpha2: f32,
    cc_k_direct: f32,
    cc_vis_v: f32,
    sheen_scaled: vec3<f32>,
    sheen_inv_alpha: f32,
    ms_k: f32,
};

fn build_coated_brdf_surface(
    n: vec3<f32>,
    v: vec3<f32>,
    ndotv: f32,
    albedo: vec3<f32>,
    f0: vec3<f32>,
    metallic: f32,
    roughness: f32,
    clearcoat: f32,
    cc_rough: f32,
    sheen_rgb: vec3<f32>,
    sheen_rough: f32,
    ms_k: f32,
) -> CoatedBrdfSurface {
    let alpha = max(roughness * roughness, 0.002);
    let a2 = alpha * alpha;
    let r = roughness + 1.0;
    let k_direct = (r * r) * 0.125;
    let denom_v = max(ndotv * (1.0 - k_direct) + k_direct, 1e-5);
    let gv = ndotv / denom_v;
    let vis_v = (a2 * (0.25 / PI)) / denom_v;
    let active_cc = select(0.0, clearcoat, clearcoat > 1e-4);
    var cc_alpha2 = 0.0;
    var cc_k_direct = 0.0;
    var cc_vis_v = 0.0;
    if (active_cc > 0.0) {
        let cc_alpha = max(cc_rough * cc_rough, 0.002);
        cc_alpha2 = cc_alpha * cc_alpha;
        let cc_r = cc_rough + 1.0;
        cc_k_direct = (cc_r * cc_r) * 0.125;
        cc_vis_v = (cc_alpha2 * (0.25 / PI)) / max(ndotv * (1.0 - cc_k_direct) + cc_k_direct, 1e-5);
    }
    let has_sheen = max(sheen_rgb.x, max(sheen_rgb.y, sheen_rgb.z)) > 1e-4;
    var sheen_inv_alpha = 0.0;
    if (has_sheen) {
        sheen_inv_alpha = 1.0 / max(sheen_rough * sheen_rough, 0.002);
    }
    var surf: CoatedBrdfSurface;
    surf.n = n;
    surf.v = v;
    surf.albedo_diff = albedo * ((1.0 - metallic) * (1.0 / PI));
    surf.f0 = f0;
    surf.ndotv = ndotv;
    surf.a2 = a2;
    surf.k_direct = k_direct;
    surf.gv = gv;
    surf.vis_v = vis_v;
    surf.clearcoat = active_cc;
    surf.cc_alpha2 = cc_alpha2;
    surf.cc_k_direct = cc_k_direct;
    surf.cc_vis_v = cc_vis_v;
    surf.sheen_scaled = select(vec3<f32>(0.0), (1.0 - metallic) * sheen_rgb, has_sheen);
    surf.sheen_inv_alpha = sheen_inv_alpha;
    surf.ms_k = ms_k;
    return surf;
}

fn eval_coated_direct_brdf(
    surf: CoatedBrdfSurface,
    l: vec3<f32>,
    ndotl: f32,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let h = normalize(surf.v + l);
    let ndoth = max(dot(surf.n, h), 0.0);
    let vdoth = max(dot(surf.v, h), 0.0);
    let ndoth2 = ndoth * ndoth;

    let omk = 1.0 - surf.k_direct;
    let denom = ndoth2 * (surf.a2 - 1.0) + 1.0;
    let spec_scalar = surf.vis_v / max((denom * denom) * (ndotl * omk + surf.k_direct), 1e-12);
    let f = f_schlick(vdoth, surf.f0);
    let spec = spec_scalar * f * (vec3<f32>(1.0) + surf.f0 * surf.ms_k);
    var base = (vec3<f32>(1.0) - f) * surf.albedo_diff + spec;

    if (surf.sheen_inv_alpha > 0.0) {
        base += surf.sheen_scaled * (d_charlie_inv(ndoth, surf.sheen_inv_alpha) * v_neubelt(surf.ndotv, ndotl));
    }
    if (surf.clearcoat > 0.0) {
        let cc_omk = 1.0 - surf.cc_k_direct;
        let cc_denom = ndoth2 * (surf.cc_alpha2 - 1.0) + 1.0;
        let cc_spec_scalar = surf.cc_vis_v / max((cc_denom * cc_denom) * (ndotl * cc_omk + surf.cc_k_direct), 1e-12);
        let f_cc = f_schlick(vdoth, vec3<f32>(0.04));
        let spec_cc = (surf.clearcoat * cc_spec_scalar) * f_cc;
        base = base * (vec3<f32>(1.0) - surf.clearcoat * f_cc) + spec_cc;
    }
    return base * (radiance * ndotl);
}
"#
    };
}

const COATED_BRDF_F32_NO_LTC_WGSL: &str = coated_brdf_f32_base_wgsl!();

const COATED_BRDF_F32_WGSL: &str = concat!(
    coated_brdf_f32_base_wgsl!(),
    ltc_coated_surface_evals_f32_literal!(
        "CoatedBrdfSurface",
        "eval_coated_rect_area_light",
        "eval_coated_disc_area_light",
        "eval_coated_tube_area_light"
    ),
);

const COATED_FRAGMENT_HEAD_F32_WGSL: &str = r#"
@fragment
fn fs_main(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
/*MATERIAL_SAMPLES*/
/*CLUSTER_MASK*/
/*ALBEDO*/
/*CUTOUT*/

/*SHADOW_FADE*/

    let glow = in.emissive_fog_shadow_ao.x;
    var shaded = albedo;
//@hook:    var hook_here = vec4<f32>(0.0);
    var shadow_mask = 1.0;

    if (glow >= 0.0) {
        var metallic = clamp(in.color_metallic.w, 0.0, 1.0);
        var base_raw_roughness = clamp(in.mat_params.x * roughness_sample.g, 0.04, 1.0);
        let rim_strength = max(in.mat_params.y, 0.0);
        let normal_scale = in.mat_params.w;
        let receive_shadow = (shadow_mode >= 0.5) && (u.counts.y > 0.0);
        let ao_intensity = in.ao_glint.x;
        let ao = clamp(mix(1.0, ao_sample.r, ao_intensity), 0.0, 1.0);

        var base_clearcoat = clamp(in.physical_params.x, 0.0, 1.0);
        let base_cc_rough = clamp(in.physical_params.y, 0.04, 1.0);
        let base_dielec_f0 = in.physical_params.z;
        let sheen_rgb = max(in.sheen_params.rgb, vec3<f32>(0.0));
        let sheen_rough = clamp(in.sheen_params.w, 0.04, 1.0);

        let face_sign = select(-1.0, 1.0, front_facing);
        let geom_n = unit_world_n * face_sign;
        var extra_wetness = 0.0;
/*NORMAL*/
        let wetness_amount = clamp(
            decode_instance_wetness(in.emissive_fog_shadow_ao.y) + extra_wetness,
            0.0,
            1.0,
        );
        var wet_n = mapped_n;
        var wet_raw_rough = base_raw_roughness;
        var clearcoat = base_clearcoat;
        var wet_cc_rough = base_cc_rough;
        var dielec_f0 = base_dielec_f0;
        if (wetness_amount > 1e-4) {
            let wet = apply_material_wetness(
                wetness_amount, albedo, metallic, base_raw_roughness,
                mapped_n, geom_n, normal_sample.a, ao,
                base_dielec_f0, base_clearcoat, base_cc_rough,
            );
            albedo = wet.albedo;
            wet_n = wet.n;
            wet_raw_rough = wet.raw_roughness;
            clearcoat = wet.clearcoat;
            wet_cc_rough = wet.cc_raw_roughness;
            dielec_f0 = wet.dielec_f0;
        }
        let n = wet_n;
        let roughness = specular_aa_roughness(wet_raw_rough, dn1, dn2);
        let cc_rough = select(
            base_cc_rough,
            specular_aa_roughness(wet_cc_rough, dn1, dn2),
            clearcoat > 1e-4,
        );

        let v = normalize(u.camera_pos.xyz - in.world_pos);
        let ndotv = max(dot(n, v), 1e-4);
        let f0 = mix(vec3<f32>(dielec_f0), albedo, metallic);

        var brdf_lut = vec2<f32>(1.0, 0.0);
        var ms_k = 0.0;
        if ((u.ibl_params.x > 0.0) || (u.irr_fog.w > 0.5)) {
            brdf_lut = sample_brdf_lut(vec2<f32>(ndotv, roughness)).xy;
            let e_ss = max(brdf_lut.x + brdf_lut.y, 0.05);
            ms_k = select(0.0, 1.0 / e_ss - 1.0, u.irr_fog.w > 0.5);
        }
        let surf = build_coated_brdf_surface(
            n, v, ndotv, albedo, f0, metallic, roughness,
            clearcoat, cc_rough, sheen_rgb, sheen_rough, ms_k,
        );

        let env_scale = max(u.env_params.x, 0.0);
        let rim_global = max(u.env_params.y, 0.0);
        let bevel_strength = u.env_params.z;
        let studio_fill = max(u.irr_fog.z, 0.0);

        // The split sum already holds the Fresnel term, and diffuse light gets what it leaves.
        var f_env: vec3<f32>;
        var kd_env: vec3<f32>;
        if u.ibl_params.x > 0.0 {
            f_env = (f0 * brdf_lut.x + vec3<f32>(brdf_lut.y)) * (vec3<f32>(1.0) + f0 * ms_k);
            kd_env = max(vec3<f32>(1.0) - f_env, vec3<f32>(0.0)) * (1.0 - metallic);
        } else {
            f_env = f_schlick_roughness(ndotv, f0, roughness);
            kd_env = (vec3<f32>(1.0) - f_env) * (1.0 - metallic);
        }
        var f_cc_env = 0.0;
        if (surf.clearcoat > 0.0) {
            if (u.ibl_params.x > 0.0) {
                // What the coat reflects of the environment, so the layer below gets the rest.
                let cc_brdf = sample_brdf_lut(vec2<f32>(ndotv, cc_rough)).xy;
                f_cc_env = 0.04 * cc_brdf.x + cc_brdf.y;
            } else {
                f_cc_env = f_schlick_roughness(ndotv, vec3<f32>(0.04), cc_rough).x;
            }
        }
        let cc_atten = 1.0 - clearcoat * f_cc_env;

        var lo = vec3<f32>(0.0);
        lo = baked_diffuse(
            lightmap_sample, kd_env * albedo * ao * cc_atten,
            in.world_pos, n, geom_n,
        ) + in.color_metallic.rgb * emissive_sample.rgb * (glow * 1.15);
        let rim_factor = rim_strength * rim_global * studio_fill;
        if (rim_factor > 0.0) {
            let rim_om = max(1.0 - ndotv, 0.0);
            let rim_om2 = rim_om * rim_om;
            lo += ((rim_om2 * rim_om) * sqrt(rim_om)) * rim_factor
                * mix(vec3<f32>(0.55, 0.65, 0.8), albedo, metallic * 0.75) * ao;
        }

        var hemi_extra = vec3<f32>(0.0);
        var primary_key_dir = normalize(vec3<f32>(-0.45, 0.78, 0.72));
        var primary_key_tint = vec3<f32>(1.0);
        var found_dir = false;
        let shadow_atlas_dim = max(u.counts.z, 1.0);
        let shadow_inv_atlas = 1.0 / shadow_atlas_dim;
        var shadow_cs = vec2<f32>(1.0, 0.0);
        if (receive_shadow) {
            shadow_cs = shadow_ign_cs(in.clip_pos.xy);
        }

"#;

macro_rules! coated_light_body_f32_base_wgsl {
    () => {
        r#"            let light = u.lights[i];
            let pos_kind = light.pos_kind;
            let kind = pos_kind.w;

            if (kind < 0.5) {
                let l = light.dir_range.xyz;
                let color_int = light.color_intensity;
                let l_color = color_int.rgb;
                let l_intensity = color_int.w;
                if (!found_dir) {
                    primary_key_dir = l;
                    primary_key_tint = l_color;
                    found_dir = true;
                }
                let ndotl = dot(n, l);
                if ((l_intensity <= 0.0) || (ndotl <= 0.0)) {
                    continue;
                }
                let spot_shadow = light.spot_shadow;
                var shadow = 1.0;
                if (receive_shadow && (spot_shadow.z >= -0.25)) {
                    if (dot(geom_n, l) <= 0.0) {
                        shadow_mask = 0.0;
                        continue;
                    }
                    let base_slot = u32(spot_shadow.z + 0.5);
                    let cascades = clamp(u32(spot_shadow.x + 0.5), 1u, 4u);
                    if (cascades > 1u) {
                        shadow = sample_csm_shadow_pcf_cs(
                            base_slot, cascades, in.world_pos, geom_n, l,
                            spot_shadow.w, shadow_atlas_dim, shadow_inv_atlas, shadow_cs,
                        );
                    } else {
                        shadow = sample_shadow_pcf_cs(
                            base_slot, in.world_pos, geom_n, l,
                            spot_shadow.w, shadow_atlas_dim, shadow_inv_atlas, shadow_cs,
                        );
                    }
                    shadow_mask *= shadow;
                    if (shadow <= 0.0) {
                        continue;
                    }
                }
                let rad = vec3<f32>(1.0, 0.97, 0.92) * l_color * (l_intensity * 2.35 * shadow);
                lo += eval_coated_direct_brdf(surf, l, ndotl, rad);
            } else if (kind < 1.5) {
                let to_light = pos_kind.xyz - in.world_pos;
                let n_dot_tl = dot(n, to_light);
                if (n_dot_tl <= 0.0) {
                    continue;
                }
                let dr = light.dir_range;
                let dist2 = dot(to_light, to_light);
                if (dist2 >= dr.x) {
                    continue;
                }
                let inv_dist = inverseSqrt(max(dist2, 1e-8));
                let r2 = dist2 * dr.y;
                let win = 1.0 - r2 * r2;
                let atten = min(inv_dist * inv_dist, 25.0) * (win * win);
                let l = to_light * inv_dist;
                let ndotl = min(n_dot_tl * inv_dist, 1.0);
                let spot_shadow = light.spot_shadow;
                var shadow = 1.0;
                if (receive_shadow && (spot_shadow.z >= -0.25)) {
                    if (dot(geom_n, l) <= 0.0) {
                        shadow_mask = 0.0;
                        continue;
                    }
                    shadow = sample_point_shadow_pcf_cs(
                        u32(spot_shadow.z + 0.5), pos_kind.xyz, in.world_pos, geom_n, l,
                        spot_shadow.w, shadow_atlas_dim, shadow_inv_atlas, shadow_cs,
                    );
                    shadow_mask *= shadow;
                    if (shadow <= 0.0) {
                        continue;
                    }
                }
                let rad = light.color_intensity.rgb * (dr.z * atten * shadow);
                lo += eval_coated_direct_brdf(surf, l, ndotl, rad);
            } else if (kind < 2.5) {
                let to_light = pos_kind.xyz - in.world_pos;
                let n_dot_tl = dot(n, to_light);
                if (n_dot_tl <= 0.0) {
                    continue;
                }
                let dir_range = light.dir_range;
                let range = dir_range.w;
                let dist2 = dot(to_light, to_light);
                if ((range > 0.0) && (dist2 >= range * range)) {
                    continue;
                }
                let spot_shadow = light.spot_shadow;
                let inv_dist = inverseSqrt(max(dist2, 1e-8));
                let l = to_light * inv_dist;
                let cos_outer = spot_shadow.y;
                let cos_theta = dot(l, dir_range.xyz);
                if (cos_theta <= cos_outer) {
                    continue;
                }
                let color_int = light.color_intensity;
                let l_intensity = color_int.w;
                if (l_intensity <= 0.0) {
                    continue;
                }
                let ndotl = min(n_dot_tl * inv_dist, 1.0);
                let atten = point_attenuation_inv(dist2, inv_dist, range);
                let cos_inner = spot_shadow.x;
                let cone = smoothstep(cos_outer, max(cos_inner, cos_outer + 1e-4), cos_theta);
                if (atten * cone <= 0.0) {
                    continue;
                }
                var shadow = 1.0;
                if (receive_shadow && (spot_shadow.z >= -0.25)) {
                    if (dot(geom_n, l) <= 0.0) {
                        shadow_mask = 0.0;
                        continue;
                    }
                    shadow = sample_shadow_pcf_cs(
                        u32(spot_shadow.z + 0.5), in.world_pos, geom_n, l,
                        spot_shadow.w, shadow_atlas_dim, shadow_inv_atlas, shadow_cs,
                    );
                    shadow_mask *= shadow;
                    if (shadow <= 0.0) {
                        continue;
                    }
                }
                var gobo_tint = vec3<f32>(1.0);
                if (u.gobos[0].atlas_rect.w >= 0.5) {
                    let gobo_slot = get_light_gobo_slot(i);
                    if (gobo_slot >= 0) {
                        gobo_tint = sample_spot_gobo(u32(gobo_slot), in.world_pos, dp1, dp2);
                        if (max(gobo_tint.x, max(gobo_tint.y, gobo_tint.z)) <= 0.0) {
                            continue;
                        }
                    }
                }
                let rad = color_int.rgb * (l_intensity * 2.35 * atten * cone * shadow) * gobo_tint;
                lo += eval_coated_direct_brdf(surf, l, ndotl, rad);
            } else if (kind < 3.5) {
                let color_int = light.color_intensity;
                if (color_int.w > 0.0) {
                    let hemi_t = dot(n, light.dir_range.xyz) * 0.5 + 0.5;
                    hemi_extra += mix(light.spot_shadow.rgb, color_int.rgb, hemi_t) * color_int.w;
                }
"#
    };
}

const COATED_LIGHT_BODY_F32_NO_LTC_WGSL: &str =
    concat!(coated_light_body_f32_base_wgsl!(), "            }\n");

const COATED_LIGHT_BODY_F32_WGSL: &str = concat!(
    coated_light_body_f32_base_wgsl!(),
    ltc_physical_light_dispatch_literal!(
        "eval_coated_rect_area_light",
        "eval_coated_disc_area_light",
        "eval_coated_tube_area_light"
    ),
);

const COATED_POINT_BODY_F32_WGSL: &str = r#"                            let to_light = u.lights[i].pos_kind.xyz - in.world_pos;
                            let n_dot_tl = dot(surf.n, to_light);
                            if (n_dot_tl <= 0.0) {
                                continue;
                            }
                            let dist2 = dot(to_light, to_light);
                            let dr = u.lights[i].dir_range;
                            if (dist2 >= dr.x) {
                                continue;
                            }
                            let inv_dist = inverseSqrt(max(dist2, 1e-8));
                            let r2 = dist2 * dr.y;
                            let win = 1.0 - r2 * r2;
                            let atten = min(inv_dist * inv_dist, 25.0) * (win * win);
                            let l = to_light * inv_dist;
                            let ndotl = min(n_dot_tl * inv_dist, 1.0);
                            let rad = u.lights[i].color_intensity.rgb * (dr.z * atten);
                            lo += eval_coated_direct_brdf(surf, l, ndotl, rad);
"#;

const COATED_FRAGMENT_MID_F32_WGSL: &str = r#"
        var post_direct = vec3<f32>(0.0);
        let ao_glint_tail = in.ao_glint;
        if (ao_glint_tail.y > 0.0) {
            post_direct += eval_glint_direct_params(
                surf.n, surf.v, surf.f0, surf.ndotv, surf.a2, surf.k_direct, surf.gv,
                in.world_pos, in.uv, dp1, dp2, duv1, duv2,
                ao_glint_tail.y, ao_glint_tail.z, shadow_mask,
            );
        }
        let ms_comp = vec3<f32>(1.0) + f0 * ms_k;
        if ((rim_global > 0.0) && (env_scale > 0.0) && (studio_fill > 0.0)) {
            let fill_dir = normalize(vec3<f32>(-primary_key_dir.x * 0.8, 0.35, -primary_key_dir.z * 0.9));
            let fill_ndotl = dot(n, fill_dir);
            if (fill_ndotl > 0.0) {
                let fill_rad = vec3<f32>(0.72, 0.82, 1.0) * (rim_global * 1.45 * env_scale * studio_fill);
                post_direct += eval_coated_direct_brdf(surf, fill_dir, fill_ndotl, fill_rad);
            }
        }

        let refl = reflect(-v, n);
        let ibl_intensity = u.ibl_params.x;
        var ambient_diff = vec3<f32>(0.0);
        var env_spec = vec3<f32>(0.0);

        if (ibl_intensity > 0.0) {
            let rot_n = rotate_env_y(n, u.ibl_params.y, u.ibl_params.z);
            let rot_refl = rotate_env_y(refl, u.ibl_params.y, u.ibl_params.z);
            let irradiance = textureSampleLevel(ibl_irradiance, ibl_sampler, rot_n, 0.0).rgb * ibl_intensity;
            let prefiltered = textureSampleLevel(ibl_prefiltered, ibl_sampler, rot_refl, roughness * 5.0).rgb * ibl_intensity;

            ambient_diff = kd_env * albedo
                * (irradiance + u.ambient.rgb * u.ambient.w + hemi_extra) * ao * cc_atten;
            env_spec = prefiltered * f_env * ao * cc_atten;

            if (surf.clearcoat > 0.0) {
                let cc_pref = textureSampleLevel(ibl_prefiltered, ibl_sampler, rot_refl, cc_rough * 5.0).rgb * ibl_intensity;
                env_spec += clearcoat * cc_pref * f_cc_env * ao;
            }
            if (surf.sheen_inv_alpha > 0.0) {
                let sheen_alb = sample_brdf_lut(vec2<f32>(ndotv, sheen_rough)).z;
                ambient_diff += surf.sheen_scaled * sheen_alb * irradiance * ao * cc_atten;
            }
        } else {
            let hemi = mix(vec3<f32>(0.32, 0.30, 0.28), vec3<f32>(0.88, 0.92, 1.0), n.y * 0.5 + 0.5);
            ambient_diff = kd_env * albedo
                * (hemi * u.ambient.rgb * u.ambient.w + hemi_extra) * ao * cc_atten;
            env_spec = studio_env(refl, primary_key_dir, primary_key_tint, roughness)
                * f_env * ms_comp * env_scale * ao * cc_atten;
            if (surf.clearcoat > 0.0) {
                env_spec += studio_env(refl, primary_key_dir, primary_key_tint, cc_rough)
                    * (clearcoat * f_cc_env * env_scale * ao);
            }
            if (surf.sheen_inv_alpha > 0.0) {
                let sheen_alb = sample_brdf_lut(vec2<f32>(ndotv, sheen_rough)).z;
                ambient_diff += surf.sheen_scaled * sheen_alb
                    * (hemi * u.ambient.rgb * max(u.ambient.w, 0.25) + vec3<f32>(0.25) * env_scale) * ao * cc_atten;
            }
        }

        var bevel = vec3<f32>(0.0);
        if (bevel_strength > 0.0001) {
            let edge = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
            let ndl = max(dot(n, primary_key_dir), 0.0);
            let b = (1.0 - smoothstep(0.0, 0.07, edge)) * bevel_strength * (0.35 + 0.65 * ndl);
            bevel = mix(albedo, vec3<f32>(1.0, 0.97, 0.9), 0.45) * b;
        }
        lo += ambient_diff + env_spec + bevel + post_direct;

"#;

macro_rules! coated_fragment_tail_body_wgsl {
    () => {
        r#"
//@hook:        hook_here = _relic_hook_at(in.world_pos);
//@hook:        let hdr = _relic_hook_grade(lo, hook_here);
        let hdr = lo; //@nohook
        if (u.fog_color.w >= 0.5) {
            shaded = hdr;
        } else {
            let exposed = hdr * select(-u.fog_color.w, 1.0, u.fog_color.w > -1e-4);
            shaded = tonemap_agx(max(exposed, vec3<f32>(0.0)));
        }
//@hook:    } else {
//@hook:        hook_here = _relic_hook_at(in.world_pos);
//@hook:        shaded = _relic_hook_grade(shaded, hook_here);
    }

    var rgb = shaded;
    let fog_near = u.env_params.w;
    let fog_range = u.counts.w;
    if ((fog_range > 0.0001) && (in.emissive_fog_shadow_ao.y > 0.5)) {
        let dist = length(in.world_pos - u.camera_pos.xyz);
        let fog = clamp((dist - fog_near) / fog_range, 0.0, 1.0);
        if (fog > 0.0) {
//@hook:            let fog_rgb = _relic_hook_grade(fog_color_at(in.world_pos), hook_here);
//@hook:            rgb = mix(shaded, fog_rgb, fog);
            rgb = mix(shaded, fog_color_at(in.world_pos), fog); //@nohook
        }
    }
    return vec4<f32>(rgb, alpha);
}
"#
    };
}

#[cfg(not(feature = "virtual-shadows"))]
pub(crate) const COATED_FRAGMENT_TAIL_WGSL: &str = coated_fragment_tail_body_wgsl!();
#[cfg(feature = "virtual-shadows")]
pub(crate) const COATED_FRAGMENT_TAIL_WGSL: &str = concat!(
    "\n        lo = apply_vsm_debug_overlay(lo, in.world_pos);",
    coated_fragment_tail_body_wgsl!(),
);

/// Whether Linearly Transformed Cosine (`LTC`) area-light evaluation is compiled into a
/// specialized PBR shader variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum AreaLightLtc {
    /// Strips LTC polygon clipping and evaluation functions when a scene has zero area lights.
    Excluded,
    /// Compiles full LTC rectangle, disc, and tube area-light evaluation.
    Included,
}

impl AreaLightLtc {
    #[inline]
    pub(crate) const fn from_bool(enabled: bool) -> Self {
        if enabled {
            Self::Included
        } else {
            Self::Excluded
        }
    }

    #[inline]
    pub(crate) const fn is_included(self) -> bool {
        matches!(self, Self::Included)
    }
}

/// Patches `(header, vertex)` with the opt-in GPU vertex-shader foliage wind uniforms and hooks
/// when `--features foliage-wind` is active, or passes them through unchanged otherwise.
pub(crate) fn apply_foliage_wind_header_and_vertex(
    base_header: &str,
    base_vertex: &str,
) -> (String, &'static str, String) {
    #[cfg(not(feature = "foliage-wind"))]
    {
        (base_header.to_owned(), "", base_vertex.to_owned())
    }
    #[cfg(feature = "foliage-wind")]
    {
        use super::super::wind_wgsl::{WIND_HELPERS_WGSL, WIND_UNIFORM_FIELDS_WGSL};
        (
            base_header.replace(
                "    shadow_pcss_radii: array<vec4<f32>, 4>,\n};",
                &format!(
                    "    shadow_pcss_radii: array<vec4<f32>, 4>,\n{WIND_UNIFORM_FIELDS_WGSL}}};"
                ),
            ),
            WIND_HELPERS_WGSL,
            base_vertex
                .replace(
                    "    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);",
                    "    let rw = unpack_rim_wind(v.inst_material.y);\n    let base_world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);\n    let world_pos = apply_foliage_wind(v.pos, v.uv, base_world_pos, v.inst_pos_emissive.xyz, rw.y);",
                )
                .replace(
                    "    out.mat_params = v.inst_material;",
                    "    out.mat_params = vec4<f32>(v.inst_material.x, rw.x, v.inst_material.z, v.inst_material.w);",
                ),
        )
    }
}

/// [`build_coated_surface_mesh_wgsl`] with explicit adapter `caps`.
pub(crate) fn build_coated_surface_mesh_wgsl_with(
    solid: bool,
    coverage: bool,
    detail: bool,
    caps: MeshShaderCaps,
) -> String {
    build_coated_surface_mesh_wgsl_for(solid, coverage, detail, caps, AreaLightLtc::Included)
}

/// [`build_coated_surface_mesh_wgsl_with`] specialized on whether `ltc` area-light evaluation is
/// compiled into the shader.
pub(crate) fn build_coated_surface_mesh_wgsl_for(
    solid: bool,
    coverage: bool,
    detail: bool,
    caps: MeshShaderCaps,
    ltc: AreaLightLtc,
) -> String {
    let area_lights = ltc.is_included();
    let (cutout, shadow_fade, cutout_helpers) = if solid {
        (COATED_SOLID_ALPHA_WGSL, COATED_SOLID_SHADOW_FADE_WGSL, "")
    } else if coverage {
        (
            COATED_CUTOUT_COVERAGE_WGSL,
            COATED_DITHER_SHADOW_FADE_WGSL,
            COATED_CUTOUT_HELPERS_WGSL,
        )
    } else {
        (
            COATED_CUTOUT_DISCARD_WGSL,
            COATED_DITHER_SHADOW_FADE_WGSL,
            COATED_CUTOUT_HELPERS_WGSL,
        )
    };
    let (samples, albedo, normal, detail_helpers) = if detail {
        (
            DETAIL_SAMPLES_WGSL,
            DETAIL_ALBEDO_WGSL,
            DETAIL_NORMAL_WGSL,
            SURFACE_DETAIL_WGSL,
        )
    } else {
        (BASE_SAMPLES_WGSL, BASE_ALBEDO_WGSL, BASE_NORMAL_WGSL, "")
    };
    let base_vertex = if solid {
        COATED_SOLID_VERTEX_WGSL
    } else {
        COATED_VERTEX_WGSL
    };
    let (header, wind_helpers, vertex) =
        apply_foliage_wind_header_and_vertex(COATED_HEADER_WGSL, base_vertex);
    let enables = wgsl_enable_directives(caps);
    let cluster_init = light_cluster_uniform_init_wgsl(caps.subgroups);
    let shared_env = if area_lights {
        LEAN_SHARED_LTC_ENV_WGSL
    } else {
        LEAN_SHARED_ENV_WGSL
    };
    let (brdf_core, frag_head, light_body, frag_mid, plain_pt_body, coated_pt_body) =
        match (caps.shader_f16, area_lights) {
            (true, true) => (
                COATED_BRDF_F16_WGSL,
                COATED_FRAGMENT_HEAD_F16_WGSL,
                COATED_LIGHT_BODY_F16_WGSL,
                COATED_FRAGMENT_MID_F16_WGSL,
                MESH_PLAIN_POINT_BODY_F16_WGSL,
                COATED_POINT_BODY_F16_WGSL,
            ),
            (true, false) => (
                COATED_BRDF_F16_NO_LTC_WGSL,
                COATED_FRAGMENT_HEAD_F16_WGSL,
                COATED_LIGHT_BODY_F16_NO_LTC_WGSL,
                COATED_FRAGMENT_MID_F16_WGSL,
                MESH_PLAIN_POINT_BODY_F16_WGSL,
                COATED_POINT_BODY_F16_WGSL,
            ),
            (false, true) => (
                COATED_BRDF_F32_WGSL,
                COATED_FRAGMENT_HEAD_F32_WGSL,
                COATED_LIGHT_BODY_F32_WGSL,
                COATED_FRAGMENT_MID_F32_WGSL,
                MESH_PLAIN_POINT_BODY_WGSL,
                COATED_POINT_BODY_F32_WGSL,
            ),
            (false, false) => (
                COATED_BRDF_F32_NO_LTC_WGSL,
                COATED_FRAGMENT_HEAD_F32_WGSL,
                COATED_LIGHT_BODY_F32_NO_LTC_WGSL,
                COATED_FRAGMENT_MID_F32_WGSL,
                MESH_PLAIN_POINT_BODY_WGSL,
                COATED_POINT_BODY_F32_WGSL,
            ),
        };
    format!(
        "{enables}{header}\n{LIGHTMAP_WGSL}\n{GLINT_CORE_WGSL}\n{wind_helpers}\n{vertex}\n{}\n{shared_env}\n{brdf_core}\n{LEAN_PERTURB_NORMAL_WGSL}\n{SHADOW_SAMPLING_WGSL}\n{LIGHTING_EXT_WGSL}\n{LIGHT_CLUSTER_WGSL}\n{}\n{cutout_helpers}{detail_helpers}\n{}{}{frag_mid}{}{COATED_FRAGMENT_TAIL_WGSL}",
        crate::post::TONEMAP_AGX_WGSL,
        lit_irradiance_volume_wgsl(),
        frag_head
            .replace("/*MATERIAL_SAMPLES*/", samples)
            .replace("/*CLUSTER_MASK*/", cluster_init)
            .replace("/*ALBEDO*/", albedo)
            .replace("/*NORMAL*/", normal)
            .replace("/*CUTOUT*/", cutout)
            .replace("/*SHADOW_FADE*/", shadow_fade),
        light_prefix_loop_wgsl_with(light_body, caps.subgroups),
        coated_light_point_tail_loop_wgsl(plain_pt_body, coated_pt_body, caps.shader_f16),
    )
}
