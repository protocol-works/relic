//! Shared multi-light Cook-Torrance GGX + `PhysicalMaterial` (clearcoat, Charlie velvet sheen,
//! screen-space refractive transmission with volume absorption, split-sum IBL) + 16-tile 9-tap
//! PCF CSM/point/spot shadow WGSL shader modules for [`super::InstancedMeshPass`] and
//! [`crate::VatMeshPass`]. Area lights, anisotropy, and iridescence come from
//! [`super::physical_wgsl`], lightmaps from [`super::lightmap_wgsl`], and shadow-atlas reads
//! from [`super::shadow_wgsl`].

pub(crate) use super::glint_wgsl::GLINT_WGSL;
pub(crate) use super::lighting_ext_wgsl::LIGHTING_EXT_WGSL;
pub(crate) use super::lightmap_wgsl::LIGHTMAP_WGSL;
pub(crate) use super::physical_wgsl::PHYSICAL_EXT_WGSL;
pub(crate) use super::shadow_wgsl::SHADOW_SAMPLING_WGSL;
pub(crate) use super::surface_detail_wgsl::BASE_SAMPLES_WGSL;
use super::surface_detail_wgsl::{
    BASE_ALBEDO_WGSL, BASE_NORMAL_WGSL, DETAIL_ALBEDO_WGSL, DETAIL_NORMAL_WGSL,
    DETAIL_SAMPLES_WGSL, SURFACE_DETAIL_WGSL,
};
pub(crate) use super::translucency_wgsl::TRANSLUCENCY_WGSL;

#[path = "wgsl_f16.rs"]
mod wgsl_f16;

use crate::irradiance_volume::lit_irradiance_volume_wgsl;
use crate::light_clusters::{
    LIGHT_CLUSTER_WGSL, MeshShaderCaps, light_cluster_uniform_init_wgsl,
    light_point_tail_loop_wgsl_with, light_prefix_loop_wgsl_with, wgsl_enable_directives,
};

pub(crate) const MESH_COMMON_HEADER_WGSL: &str = r#"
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
@group(0) @binding(7) var transmission_grab: texture_2d<f32>;

fn sample_brdf_lut(uv: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(brdf_ltc_lut, ibl_sampler, uv, 0, 0.0);
}

@group(1) @binding(0) var mat_sampler: sampler;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;
@group(1) @binding(2) var normal_tex: texture_2d<f32>;
@group(1) @binding(3) var roughness_tex: texture_2d<f32>;
@group(1) @binding(4) var emissive_tex: texture_2d<f32>;
@group(1) @binding(5) var ao_tex: texture_2d<f32>;

struct VertOut {
    @invariant @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) @interpolate(flat) color_metallic: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) @interpolate(flat) emissive_fog_shadow_ao: vec4<f32>,
    @location(5) @interpolate(flat) mat_params: vec4<f32>,
    @location(6) @interpolate(flat) physical_params: vec4<f32>,
    @location(7) @interpolate(flat) sheen_params: vec4<f32>,
    @location(8) @interpolate(flat) cutoff_thickness: vec2<f32>,
    @location(9) @interpolate(flat) volume_iridescence: vec4<f32>,
    @location(10) @interpolate(flat) aniso_film: vec4<f32>,
    @location(11) lightmap_uv: vec2<f32>,
};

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
"#;

pub(crate) const MESH_VERTEX_WGSL: &str = r#"
fn decode_oct_normal(e: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    return normalize(n);
}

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
    @location(12) inst_volume_iridescence: vec4<f32>,
    @location(13) inst_aniso_film: vec4<f32>,
    @location(14) inst_lightmap: vec4<f32>,
    @location(15) lightmap_uv: vec2<f32>,
};

@vertex
fn vs_main(v: VertIn) -> VertOut {
    let scaled = v.pos * v.inst_scale_fog.xyz;
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);
    let safe_scale = max(abs(v.inst_scale_fog.xyz), vec3<f32>(1e-5));
    let local_normal = decode_oct_normal(v.normal_oct);
    let world_normal = normalize(quat_rotate(v.inst_rot, local_normal / safe_scale));

    var out: VertOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = world_normal;
    out.color_metallic = v.inst_color_metallic;
    out.uv = v.uv * v.inst_uv_transform.xy + v.inst_uv_transform.zw;
    out.emissive_fog_shadow_ao = vec4<f32>(
        v.inst_pos_emissive.w,
        v.inst_scale_fog.w,
        v.inst_shadow_flags.x,
        v.inst_shadow_flags.y,
    );
    out.mat_params = v.inst_material;
    out.physical_params = v.inst_physical;
    out.sheen_params = v.inst_sheen;
    out.cutoff_thickness = vec2<f32>(v.inst_shadow_flags.z, v.inst_shadow_flags.w);
    out.volume_iridescence = v.inst_volume_iridescence;
    out.aniso_film = v.inst_aniso_film;
    out.lightmap_uv = lightmap_atlas_uv(v.lightmap_uv, v.inst_lightmap);
    return out;
}
"#;

/// Alpha of a solid opaque surface with zero `discard` instructions so hardware Early-Z and
/// TBDR hidden-surface removal stay active.
const SOLID_ALPHA_WGSL: &str =
    "    let alpha = clamp(in.mat_params.z * albedo_sample.a, 0.0, 1.0);";

/// Shadow-mode extraction for a solid surface without IGN-dithered LOD cross-fade `discard`.
const SOLID_SHADOW_FADE_WGSL: &str = "    let shadow_mode = in.emissive_fog_shadow_ao.z;";

/// Shadow-mode extraction with IGN-dithered LOD cross-fade `discard` when packed in `z`.
const DITHER_SHADOW_FADE_WGSL: &str = r#"    let raw_shadow_fade = in.emissive_fog_shadow_ao.z;
    var shadow_mode = raw_shadow_fade;
    if abs(raw_shadow_fade) >= 3.5 {
        let mag = abs(raw_shadow_fade) - 4.0;
        shadow_mode = floor(mag);
        let cov = mag - shadow_mode;
        let px = floor(in.clip_pos.xy);
        let ign = fract(52.9829189 * fract(0.06711056 * px.x + 0.00583715 * px.y));
        if raw_shadow_fade > 0.0 {
            if ign < (1.0 - cov) {
                discard;
                return vec4<f32>(0.0);
            }
        } else if ign >= cov {
            discard;
            return vec4<f32>(0.0);
        }
    }"#;

/// The alpha test of the lit fragment stage: fragments below the cutoff are discarded whole,
/// applying per-material screen-space derivative mip-coverage preservation and `fwidth` sharpening
/// when configured so distant cutouts do not thin out or vanish across mip levels.
const CUTOUT_DISCARD_WGSL: &str = r#"    let alpha = clamp(in.mat_params.z * albedo_sample.a, 0.0, 1.0);
    if cutout_discard_test(alpha, in.cutoff_thickness.x, duv1, duv2, u.irr_fog.y) {
        discard;
        return vec4<f32>(0.0);
    }"#;

/// The alpha test of a pipeline with alpha-to-coverage (see
/// [`super::MeshPipelineKey::with_alpha_to_coverage`]): the alpha is boosted by mip level,
/// sharpened to one pixel around the cutoff via `fwidth`, and returned as multisample coverage.
const CUTOUT_COVERAGE_WGSL: &str = r#"    let raw_cutout_alpha = clamp(in.mat_params.z * albedo_sample.a, 0.0, 1.0);
    let alpha = coverage_alpha(
        raw_cutout_alpha, in.cutoff_thickness.x, duv1, duv2, u.irr_fog.y,
    );
    if unpack_alpha_cutoff(in.cutoff_thickness.x).x > 0.0 && alpha <= 0.0 {
        discard;
        return vec4<f32>(0.0);
    }"#;

/// Shared helpers for [`CUTOUT_DISCARD_WGSL`] and [`CUTOUT_COVERAGE_WGSL`].
const CUTOUT_HELPERS_WGSL: &str = r#"
// Unpacks `(alpha_cutoff, alpha_mip_scale)` encoded by `pack_alpha_cutoff`.
fn unpack_alpha_cutoff(packed: f32) -> vec2<f32> {
    if packed >= 0.0 {
        return vec2<f32>(packed, 0.0);
    }
    let raw = -packed;
    let q = floor((raw - 1e-5) * 0.5);
    return vec2<f32>(clamp(raw - q * 2.0, 0.0, 1.0), q * (1.0 / 512.0));
}

// Effective mip level of `albedo_tex` from screen-space UV derivatives and TAA upscale `lod_bias`.
fn cutout_mip_level(duv1: vec2<f32>, duv2: vec2<f32>, lod_bias: f32) -> f32 {
    let size = vec2<f32>(textureDimensions(albedo_tex, 0));
    let texels = max(dot(duv1 * size, duv1 * size), dot(duv2 * size, duv2 * size));
    return max(0.5 * log2(max(texels, 1e-8)) + lod_bias, 0.0);
}

// Alpha `a` of a cutout as the share of the pixel inside its edge.
//
// A mip level averages alpha, so less of a small-featured texture stays above the cutoff the
// further away it is drawn; the alpha is raised with the level sampled to keep its coverage.
// It is then rescaled with `fwidth` so that it crosses the cutoff over the width of one pixel.
//
// The cutoff varies per instance, so `fwidth` is taken unconditionally in uniform control flow
// and gated with `select`.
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
    return cutoff > 0.0 && sharpened < 0.5;
}
"#;

/// Translucency of the surface being shaded, declared ahead of its BRDF: `transl_rgb` is the
/// diffuse light it lets through per channel (`thickness_slot` is the instance's thickness,
/// negative on a translucent one), `diffuse_loss` the diffuse light it does not reflect, and
/// `transl_diff` its response to light arriving from behind.
pub(crate) const SURFACE_TRANSLUCENCY_WGSL: &str = r#"        let transl_rgb = translucency_of(volume_iridescence.xyz, thickness_slot);
        let transl_amount = max(transl_rgb.x, max(transl_rgb.y, transl_rgb.z));
        let transl_on = transl_amount > 0.0;
        let diffuse_loss = max(transmission, transl_amount);
        let transl_diff = albedo * transl_rgb * ((1.0 - metallic) * (1.0 / PI));"#;

/// Ambient light crossing a translucent surface, added after its reflected ambient light.
pub(crate) const TRANSLUCENT_AMBIENT_WGSL: &str = r#"        if transl_on {
            ambient_diff += kd_env * albedo * transl_rgb * (ao * cc_atten)
                * translucent_ambient(n, in.world_pos, hemi_back);
        }"#;

/// Fragment stage up to the light loop, which [`mesh_fragment_wgsl`] splices in.
const MESH_FRAGMENT_HEAD_WGSL: &str = r#"
fn d_ggx_a2(ndoth: f32, a2: f32) -> f32 {
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-12);
}

fn pow5(x: f32) -> f32 {
    let x2 = x * x;
    return x2 * x2 * x;
}

fn f_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow5(clamp(1.0 - cos_theta, 0.0, 1.0));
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

fn studio_env(refl: vec3<f32>, key_dir: vec3<f32>, key_tint: vec3<f32>, roughness: f32) -> vec3<f32> {
    let sky_t = smoothstep(-0.2, 0.9, refl.y);
    let ground = vec3<f32>(0.025, 0.022, 0.02);
    let zenith = vec3<f32>(0.24, 0.27, 0.34);
    let horizon = vec3<f32>(0.42, 0.40, 0.38) * exp(-abs(refl.y) * 5.0);

    let soft_sharp = mix(28.0, 2.5, roughness);
    let softbox = pow(max(dot(refl, normalize(key_dir + vec3<f32>(0.0, 0.45, 0.0))), 0.0), soft_sharp)
        * (1.6 - 1.05 * roughness) * vec3<f32>(1.0, 0.96, 0.88) * key_tint;
    let cool_panel = pow(max(dot(refl, normalize(vec3<f32>(0.7, 0.35, -0.6))), 0.0), mix(18.0, 2.0, roughness))
        * (0.75 - 0.45 * roughness) * vec3<f32>(0.68, 0.82, 1.0);

    return mix(ground, zenith, sky_t) + horizon * (1.0 - 0.5 * roughness) + softbox + cool_panel;
}

struct BrdfSurface {
    n: vec3<f32>,
    v: vec3<f32>,
    albedo_diff: vec3<f32>,
    f0: vec3<f32>,
    ndotv: f32,
    k_direct: f32,
    gv: f32,
    clearcoat: f32,
    cc_alpha2: f32,
    cc_k_direct: f32,
    gv_cc: f32,
    sheen_scaled: vec3<f32>,
    sheen_inv_alpha: f32,
    aniso_strength: f32,
    aniso_t: vec3<f32>,
    aniso_b: vec3<f32>,
    aniso_at: f32,
    aniso_ab: f32,
    aniso_iso: f32,
    base_f0: vec3<f32>,
    metallic: f32,
    irid_factor: f32,
    irid_ior: f32,
    irid_thickness_nm: f32,
    ms_k: f32,
};

fn build_brdf_surface(
    n: vec3<f32>,
    v: vec3<f32>,
    ndotv: f32,
    albedo: vec3<f32>,
    f0: vec3<f32>,
    metallic: f32,
    roughness: f32,
    transmission: f32,
    clearcoat: f32,
    cc_rough: f32,
    sheen_rgb: vec3<f32>,
    sheen_rough: f32,
) -> BrdfSurface {
    let alpha = max(roughness * roughness, 0.002);
    let r = roughness + 1.0;
    let k_direct = (r * r) * 0.125;
    let gv = ndotv / max(ndotv * (1.0 - k_direct) + k_direct, 1e-5);
    let active_cc = select(0.0, clearcoat, clearcoat > 1e-4);
    var cc_alpha2 = 0.0;
    var cc_k_direct = 0.0;
    var gv_cc = 0.0;
    if active_cc > 0.0 {
        let cc_alpha = max(cc_rough * cc_rough, 0.002);
        cc_alpha2 = cc_alpha * cc_alpha;
        let cc_r = cc_rough + 1.0;
        cc_k_direct = (cc_r * cc_r) * 0.125;
        gv_cc = ndotv / max(ndotv * (1.0 - cc_k_direct) + cc_k_direct, 1e-5);
    }
    let has_sheen = max(sheen_rgb.x, max(sheen_rgb.y, sheen_rgb.z)) > 1e-4;
    var sheen_inv_alpha = 0.0;
    if has_sheen {
        sheen_inv_alpha = 1.0 / max(sheen_rough * sheen_rough, 0.002);
    }
    var surf: BrdfSurface;
    surf.n = n;
    surf.v = v;
    surf.albedo_diff = albedo * ((1.0 - metallic) * (1.0 - transmission) * (1.0 / PI));
    surf.f0 = f0;
    surf.ndotv = ndotv;
    surf.k_direct = k_direct;
    surf.gv = gv;
    surf.clearcoat = active_cc;
    surf.cc_alpha2 = cc_alpha2;
    surf.cc_k_direct = cc_k_direct;
    surf.gv_cc = gv_cc;
    surf.sheen_scaled = select(vec3<f32>(0.0), (1.0 - metallic) * sheen_rgb, has_sheen);
    surf.sheen_inv_alpha = sheen_inv_alpha;
    // Isotropic until `brdf_with_anisotropy` stretches it; see `ggx_d`.
    surf.aniso_strength = 0.0;
    surf.aniso_at = alpha;
    surf.aniso_ab = alpha;
    surf.aniso_iso = alpha * alpha;
    surf.base_f0 = f0;
    surf.metallic = metallic;
    surf.irid_factor = 0.0;
    surf.irid_ior = 1.3;
    surf.irid_thickness_nm = 0.0;
    surf.ms_k = 0.0;
    return surf;
}

fn eval_direct_brdf(
    surf: BrdfSurface,
    l: vec3<f32>,
    ndotl: f32,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let h = normalize(surf.v + l);
    let ndoth = max(dot(surf.n, h), 0.0);
    let vdoth = max(dot(surf.v, h), 0.0);
    let ndoth2 = ndoth * ndoth;

    let d = ggx_d(surf, h, ndoth);
    let omk = 1.0 - surf.k_direct;
    let vis_v = 0.25 / max(surf.ndotv * omk + surf.k_direct, 1e-5);
    let spec_scalar = (d * vis_v) / max(ndotl * omk + surf.k_direct, 1e-5);
    var f = f_schlick(vdoth, surf.f0);
    if surf.irid_factor > 0.0 {
        let f_airy = eval_iridescence_airy(
            vdoth,
            surf.irid_ior,
            surf.irid_thickness_nm,
            surf.base_f0,
            surf.metallic,
        );
        f = mix(f_schlick(vdoth, surf.base_f0), f_airy, surf.irid_factor);
    }
    let spec = spec_scalar * f * (vec3<f32>(1.0) + surf.f0 * surf.ms_k);
    var base = (vec3<f32>(1.0) - f) * surf.albedo_diff + spec;

    if surf.sheen_inv_alpha > 0.0 {
        base += surf.sheen_scaled * (d_charlie_inv(ndoth, surf.sheen_inv_alpha) * v_neubelt(surf.ndotv, ndotl));
    }

    if surf.clearcoat > 0.0 {
        let cc_omk = 1.0 - surf.cc_k_direct;
        let cc_denom = ndoth2 * (surf.cc_alpha2 - 1.0) + 1.0;
        let cc_vis_v = (surf.cc_alpha2 * (0.25 / PI)) / max(surf.ndotv * cc_omk + surf.cc_k_direct, 1e-5);
        let cc_spec_scalar = cc_vis_v / max((cc_denom * cc_denom) * (ndotl * cc_omk + surf.cc_k_direct), 1e-12);
        let f_cc = f_schlick(vdoth, vec3<f32>(0.04));
        let spec_cc = (surf.clearcoat * cc_spec_scalar) * f_cc;
        base = base * (vec3<f32>(1.0) - surf.clearcoat * f_cc) + spec_cc;
    }

    return base * (radiance * ndotl);
}

fn distance_attenuation_sq(dist2: f32, cutoff_range: f32) -> f32 {
    let inv_sq = 1.0 / max(dist2, 0.04);
    if cutoff_range <= 0.0 {
        return inv_sq;
    }
    let r2 = dist2 / (cutoff_range * cutoff_range);
    let window = clamp(1.0 - r2 * r2, 0.0, 1.0);
    return inv_sq * window * window;
}

fn point_attenuation_inv(dist2: f32, inv_dist: f32, cutoff_range: f32) -> f32 {
    let inv_sq = min(inv_dist * inv_dist, 25.0);
    if (cutoff_range <= 0.0) {
        return inv_sq;
    }
    let r2 = dist2 / (cutoff_range * cutoff_range);
    let window = clamp(1.0 - r2 * r2, 0.0, 1.0);
    return inv_sq * window * window;
}

/*SHADOW_SAMPLING*/
fn perturb_normal(
    geom_n: vec3<f32>,
    dp1: vec3<f32>,
    dp2: vec3<f32>,
    duv1: vec2<f32>,
    duv2: vec2<f32>,
    map_rgb: vec3<f32>,
    normal_scale: f32,
) -> vec3<f32> {
    if abs(normal_scale) <= 1e-4 {
        return geom_n;
    }
    // The thresholds are relative to the derivatives' own size: up close a pixel spans
    // little UV and little surface, which is not a degenerate mapping.
    let duv_len2 = dot(duv1, duv1) + dot(duv2, duv2);
    let det = duv1.x * duv2.y - duv1.y * duv2.x;
    if abs(det) <= 1e-6 * duv_len2 {
        return geom_n;
    }
    let sign_det = select(-1.0, 1.0, det >= 0.0);
    let pu = (dp1 * duv2.y - dp2 * duv1.y) * sign_det;
    let pv = (dp2 * duv1.x - dp1 * duv2.x) * sign_det;
    let t_ortho = pu - geom_n * dot(geom_n, pu);
    let b_ortho = pv - geom_n * dot(geom_n, pv);
    let t_len2 = dot(t_ortho, t_ortho);
    let b_len2 = dot(b_ortho, b_ortho);
    let frame_len2 = (dot(dp1, dp1) + dot(dp2, dp2)) * duv_len2;
    if t_len2 <= 1e-8 * frame_len2 || b_len2 <= 1e-8 * frame_len2 {
        return geom_n;
    }
    let t = t_ortho * inverseSqrt(t_len2);
    let b = b_ortho * inverseSqrt(b_len2);
    let ts_n = vec3<f32>(
        (map_rgb.x * 2.0 - 1.0) * normal_scale,
        (map_rgb.y * 2.0 - 1.0) * normal_scale,
        max(map_rgb.z * 2.0 - 1.0, 1e-3),
    );
    return normalize(t * ts_n.x + b * ts_n.y + geom_n * ts_n.z);
}

fn specular_aa_roughness(raw_roughness: f32, dn1: vec3<f32>, dn2: vec3<f32>) -> f32 {
    // Tokuyoshi & Kaplanyan: the shading normal's screen-space variance widens the GGX lobe
    // in alpha^2 space (alpha = roughness^2), capped at kappa = 0.18 per pixel.
    let kernel_alpha2 = min(0.5 * (dot(dn1, dn1) + dot(dn2, dn2)), 0.18);
    let alpha = raw_roughness * raw_roughness;
    return clamp(sqrt(sqrt(alpha * alpha + kernel_alpha2)), 0.04, 1.0);
}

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
    // Light left after every shadow that falls here; a shadow catcher draws its complement.
    var shadow_mask = 1.0;

    if glow >= 0.0 {
        var metallic = clamp(in.color_metallic.w, 0.0, 1.0);
        var base_raw_roughness = clamp(in.mat_params.x * roughness_sample.g, 0.04, 1.0);
        let rim_strength = max(in.mat_params.y, 0.0);
        let normal_scale = in.mat_params.w;
        let receive_shadow = shadow_mode >= 0.5;
        let ao_intensity = unpack_ao_glint(in.emissive_fog_shadow_ao.w).x;
        let ao = clamp(mix(1.0, ao_sample.r, ao_intensity), 0.0, 1.0);

        var base_clearcoat = clamp(in.physical_params.x, 0.0, 1.0);
        let base_cc_rough = clamp(in.physical_params.y, 0.04, 1.0);
        let transmission = clamp(in.physical_params.z, 0.0, 1.0);
        let ior = clamp(in.physical_params.w, 1.0, 2.5);
        let thickness_slot = in.cutoff_thickness.y;
        let thickness = max(thickness_slot, 0.0);
        let sheen_rgb = max(in.sheen_params.rgb, vec3<f32>(0.0));
        let sheen_rough = clamp(in.sheen_params.w, 0.04, 1.0);

        let face_sign = select(-1.0, 1.0, front_facing);
        let geom_n = unit_world_n * face_sign;
        var extra_wetness = 0.0;
/*NORMAL*/
        let ior_ratio = (ior - 1.0) / (ior + 1.0);
        let base_dielec_f0 = clamp(ior_ratio * ior_ratio, 0.0, 0.25);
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
        if wetness_amount > 1e-4 {
            let wet = apply_material_wetness(
                wetness_amount,
                albedo,
                metallic,
                base_raw_roughness,
                mapped_n,
                geom_n,
                normal_sample.a,
                ao,
                base_dielec_f0,
                base_clearcoat,
                base_cc_rough,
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
        let base_f0 = mix(vec3<f32>(dielec_f0), albedo, metallic);
        var f0 = base_f0;
        // `xyz` Beer-Lambert absorption per world unit, `w` iridescence strength.
        let volume_iridescence = in.volume_iridescence;
        // `xy` anisotropy strength * (cos, sin) of its rotation, `z` film IOR, `w` film nm.
        let aniso_film = in.aniso_film;
        var irid_factor = 0.0;
        let irid_ior = max(aniso_film.z, 1.0);
        let irid_thickness_nm = max(aniso_film.w, 0.0);
        if volume_iridescence.w > 1e-4 {
            irid_factor = min(volume_iridescence.w, 1.0);
            let f_airy_v = eval_iridescence_airy(
                ndotv, irid_ior, irid_thickness_nm, base_f0, metallic,
            );
            f0 = mix(base_f0, f_airy_v, irid_factor);
        }

/*TRANSLUCENCY*/
        var surf = build_brdf_surface(
            n, v, ndotv, albedo, f0, metallic, roughness,
            diffuse_loss, clearcoat, cc_rough, sheen_rgb, sheen_rough,
        );
        surf.base_f0 = base_f0;
        surf.irid_factor = irid_factor;
        surf.irid_ior = irid_ior;
        surf.irid_thickness_nm = irid_thickness_nm;
        var brdf_lut = vec2<f32>(1.0, 0.0);
        var ms_k = 0.0;
        if ((u.ibl_params.x > 0.0) || (u.irr_fog.w > 0.5)) {
            brdf_lut = sample_brdf_lut(vec2<f32>(ndotv, roughness)).xy;
            let e_ss = max(brdf_lut.x + brdf_lut.y, 0.05);
            ms_k = select(0.0, 1.0 / e_ss - 1.0, u.irr_fog.w > 0.5);
        }
        surf.ms_k = ms_k;
        let aniso_strength = min(length(aniso_film.xy), 1.0);
        if aniso_strength > 1e-4 {
            let stretch = aniso_direction(n, dp1, dp2, duv1, duv2, aniso_film.xy / aniso_strength);
            surf = brdf_with_anisotropy(surf, stretch, aniso_strength, roughness);
        }

        let env_scale = max(u.env_params.x, 0.0);
        let rim_global = max(u.env_params.y, 0.0);
        let bevel_strength = u.env_params.z;
        let studio_fill = max(u.irr_fog.z, 0.0);

        // The split sum already holds the Fresnel term, and diffuse light gets what it leaves.
        var f_env: vec3<f32>;
        var kd_env: vec3<f32>;
        if u.ibl_params.x > 0.0 {
            if irid_factor > 0.0 {
                let f_base_env = (base_f0 * brdf_lut.x + vec3<f32>(brdf_lut.y)) * (vec3<f32>(1.0) + base_f0 * ms_k);
                let e_ss_irid = brdf_lut.x + brdf_lut.y;
                let f_irid_env = f0 * e_ss_irid * (vec3<f32>(1.0) + f0 * ms_k);
                f_env = mix(f_base_env, f_irid_env, irid_factor);
            } else {
                f_env = (f0 * brdf_lut.x + vec3<f32>(brdf_lut.y)) * (vec3<f32>(1.0) + f0 * ms_k);
            }
            kd_env = max(vec3<f32>(1.0) - f_env, vec3<f32>(0.0)) * (1.0 - metallic);
        } else {
            if irid_factor > 0.0 {
                let f_base_env = f_schlick_roughness(ndotv, base_f0, roughness);
                let f_irid_env = mix(f0, max(vec3<f32>(1.0 - roughness), f0), pow5(clamp(1.0 - ndotv, 0.0, 1.0)) * 0.25);
                f_env = mix(f_base_env, f_irid_env, irid_factor);
            } else {
                f_env = f_schlick_roughness(ndotv, f0, roughness);
            }
            kd_env = max(vec3<f32>(1.0) - f_env, vec3<f32>(0.0)) * (1.0 - metallic);
        }
        var f_cc_env = 0.0;
        if surf.clearcoat > 0.0 {
            if u.ibl_params.x > 0.0 {
                // What the coat reflects of the environment, so the layer below gets the rest.
                let cc_brdf = sample_brdf_lut(vec2<f32>(ndotv, cc_rough)).xy;
                f_cc_env = 0.04 * cc_brdf.x + cc_brdf.y;
            } else {
                f_cc_env = f_schlick_roughness(ndotv, vec3<f32>(0.04), cc_rough).x;
            }
        }
        let cc_atten = 1.0 - clearcoat * f_cc_env;

        // Evaluate lightmap, emissive, and Fresnel rim before the 128-light loop so
        // `lightmap_sample` (7 floats) and `emissive_sample` (3 floats) do not occupy live
        // registers across dynamic light evaluation.
        var lo = vec3<f32>(0.0);
        lo = baked_diffuse(
            lightmap_sample, kd_env * (1.0 - diffuse_loss) * albedo * ao * cc_atten,
            in.world_pos, n, geom_n,
        ) + in.color_metallic.rgb * emissive_sample.rgb * (glow * 1.15);
        let rim_factor = rim_strength * rim_global * studio_fill;
        if rim_factor > 0.0 {
            lo += pow(1.0 - ndotv, 3.5) * rim_factor
                * mix(vec3<f32>(0.55, 0.65, 0.8), albedo, metallic * 0.75) * ao;
        }

        var hemi_extra = vec3<f32>(0.0);
        var hemi_back = vec3<f32>(0.0);
        var primary_key_dir = normalize(vec3<f32>(-0.45, 0.78, 0.72));
        var primary_key_tint = vec3<f32>(1.0);
        var found_dir = false;

"#;

/// Shading of light slot `i`: the body of the loops that [`light_loops_wgsl`] generates, shared
/// with [`crate::SkinnedMeshPass`]. Both fragment stages declare what it reads, among them the
/// translucency terms of [`SURFACE_TRANSLUCENCY_WGSL`].
pub(crate) const MESH_LIGHT_BODY_WGSL: &str = r#"            let light = u.lights[i];
            let pos_kind = light.pos_kind;
            let kind = pos_kind.w;

            if kind < 0.5 {
                let dir_range = light.dir_range;
                let color_int = light.color_intensity;
                let l_color = color_int.rgb;
                let l_intensity = color_int.w;
                let l = normalize(dir_range.xyz);
                if !found_dir {
                    primary_key_dir = l;
                    primary_key_tint = l_color;
                    found_dir = true;
                }
                let ndotl = dot(n, l);
                if l_intensity <= 0.0 || (ndotl <= 0.0 && !transl_on) {
                    continue;
                }
                let spot_shadow = light.spot_shadow;
                var shadow = 1.0;
                if receive_shadow && spot_shadow.z >= -0.25 {
                    let s_n = lit_side_normal(geom_n, l, transl_on);
                    if dot(s_n, l) <= 0.0 {
                        shadow_mask = 0.0;
                        continue;
                    }
                    let base_slot = u32(spot_shadow.z + 0.5);
                    let cascades = clamp(u32(spot_shadow.x + 0.5), 1u, 4u);
                    if cascades > 1u {
                        shadow = sample_csm_shadow_pcf(
                            base_slot,
                            cascades,
                            in.world_pos,
                            s_n,
                            l,
                            spot_shadow.w,
                            in.clip_pos.xy,
                        );
                    } else {
                        shadow = sample_shadow_pcf(
                            base_slot,
                            in.world_pos,
                            s_n,
                            l,
                            spot_shadow.w,
                            in.clip_pos.xy,
                        );
                    }
                    shadow_mask *= shadow;
                    if shadow <= 0.0 {
                        continue;
                    }
                }
                let rad = vec3<f32>(1.0, 0.97, 0.92) * l_color * (l_intensity * 2.35 * shadow);
                lo += eval_direct_light(surf, l, ndotl, rad, transl_diff, transl_on);
            } else if kind < 1.5 {
                let to_light = pos_kind.xyz - in.world_pos;
                let range = light.dir_range.w;
                let dist2 = dot(to_light, to_light);
                if (range > 0.0 && dist2 >= range * range)
                    || (dot(n, to_light) <= 0.0 && !transl_on) {
                    continue;
                }
                let color_int = light.color_intensity;
                let l_intensity = color_int.w;
                if l_intensity <= 0.0 {
                    continue;
                }
                let atten = distance_attenuation_sq(dist2, range);
                if atten <= 0.0 {
                    continue;
                }
                let l = to_light * inverseSqrt(max(dist2, 1e-8));
                let ndotl = dot(n, l);
                let spot_shadow = light.spot_shadow;
                var shadow = 1.0;
                if receive_shadow && spot_shadow.z >= -0.25 {
                    let s_n = lit_side_normal(geom_n, l, transl_on);
                    if dot(s_n, l) <= 0.0 {
                        shadow_mask = 0.0;
                        continue;
                    }
                    shadow = sample_point_shadow_pcf(
                        u32(spot_shadow.z + 0.5),
                        pos_kind.xyz,
                        in.world_pos,
                        s_n,
                        l,
                        spot_shadow.w,
                        in.clip_pos.xy,
                    );
                    shadow_mask *= shadow;
                    if shadow <= 0.0 {
                        continue;
                    }
                }
                let rad = color_int.rgb * (l_intensity * 2.35 * atten * shadow);
                lo += eval_direct_light(surf, l, ndotl, rad, transl_diff, transl_on);
            } else if kind < 2.5 {
                let to_light = pos_kind.xyz - in.world_pos;
                let dir_range = light.dir_range;
                let range = dir_range.w;
                let dist2 = dot(to_light, to_light);
                if (range > 0.0 && dist2 >= range * range)
                    || (dot(n, to_light) <= 0.0 && !transl_on) {
                    continue;
                }
                let spot_shadow = light.spot_shadow;
                let l = to_light * inverseSqrt(max(dist2, 1e-8));
                let cos_outer = spot_shadow.y;
                let cos_theta = dot(l, normalize(dir_range.xyz));
                if cos_theta <= cos_outer {
                    continue;
                }
                let color_int = light.color_intensity;
                let l_intensity = color_int.w;
                if l_intensity <= 0.0 {
                    continue;
                }
                let ndotl = dot(n, l);
                let atten = distance_attenuation_sq(dist2, range);
                let cos_inner = spot_shadow.x;
                let cone = smoothstep(cos_outer, max(cos_inner, cos_outer + 1e-4), cos_theta);
                if atten * cone <= 0.0 {
                    continue;
                }
                var shadow = 1.0;
                if receive_shadow && spot_shadow.z >= -0.25 {
                    let s_n = lit_side_normal(geom_n, l, transl_on);
                    if dot(s_n, l) <= 0.0 {
                        shadow_mask = 0.0;
                        continue;
                    }
                    shadow = sample_shadow_pcf(
                        u32(spot_shadow.z + 0.5),
                        in.world_pos,
                        s_n,
                        l,
                        spot_shadow.w,
                        in.clip_pos.xy,
                    );
                    shadow_mask *= shadow;
                    if shadow <= 0.0 {
                        continue;
                    }
                }
                var gobo_tint = vec3<f32>(1.0);
                let gobo_slot = get_light_gobo_slot(i);
                if gobo_slot >= 0 {
                    gobo_tint = sample_spot_gobo(u32(gobo_slot), in.world_pos, dp1, dp2);
                    if max(gobo_tint.x, max(gobo_tint.y, gobo_tint.z)) <= 0.0 {
                        continue;
                    }
                }
                let rad = color_int.rgb * (l_intensity * 2.35 * atten * cone * shadow) * gobo_tint;
                lo += eval_direct_light(surf, l, ndotl, rad, transl_diff, transl_on);
            } else if kind < 3.5 {
                let color_int = light.color_intensity;
                if color_int.w > 0.0 {
                    let up = normalize(light.dir_range.xyz);
                    let hemi_t = dot(n, up) * 0.5 + 0.5;
                    hemi_extra += mix(light.spot_shadow.rgb, color_int.rgb, hemi_t) * color_int.w;
                    if transl_on {
                        hemi_back += mix(light.spot_shadow.rgb, color_int.rgb, 1.0 - hemi_t)
                            * color_int.w;
                    }
                }
            } else if has_area_lights {
                if kind < 4.5 {
                    let color_int = light.color_intensity;
                    if color_int.w > 0.0 {
                        lo += eval_rect_area_light(
                            surf, roughness, cc_rough, sheen_rough,
                            pos_kind.xyz - in.world_pos,
                            light.dir_range.xyz,
                            light.spot_shadow.xyz,
                            color_int.rgb * color_int.w,
                        );
                    }
                } else if kind < 5.5 {
                    let color_int = light.color_intensity;
                    if color_int.w > 0.0 {
                        lo += eval_disc_area_light(
                            surf, roughness, cc_rough, sheen_rough,
                            pos_kind.xyz - in.world_pos,
                            light.dir_range.xyz,
                            light.spot_shadow.xyz,
                            light.dir_range.w,
                            color_int.rgb * color_int.w,
                        );
                    }
                } else {
                    let color_int = light.color_intensity;
                    if color_int.w > 0.0 {
                        lo += eval_tube_area_light(
                            surf, roughness, cc_rough, sheen_rough,
                            pos_kind.xyz - in.world_pos,
                            light.dir_range.xyz,
                            light.dir_range.w,
                            light.spot_shadow.xyz,
                            light.spot_shadow.w,
                            color_int.rgb * color_int.w,
                        );
                    }
                }
            }
"#;

/// Isotropic standard-PBR (`StandardMaterial`, no clearcoat/sheen/anisotropy/translucency)
/// unshadowed point-light loop body reading only scalar/vec3 locals so extended `BrdfSurface`
/// fields do not occupy live registers across the clustered point-light loop.
pub(crate) const MESH_PLAIN_POINT_BODY_WGSL: &str = r#"                            let to_light = u.lights[i].pos_kind.xyz - in.world_pos;
                            let dr = u.lights[i].dir_range.xyz;
                            let dist2 = dot(to_light, to_light);
                            let n_dot_tl = dot(p_n, to_light);
                            if ((dist2 >= dr.x) || (n_dot_tl <= 0.0)) {
                                continue;
                            }
                            let inv_dist = inverseSqrt(max(dist2, 1e-8));
                            let r2 = dist2 * dr.y;
                            let win = 1.0 - r2 * r2;
                            let atten = min(inv_dist * inv_dist, 25.0) * (win * win);
                            let ndotl = min(n_dot_tl * inv_dist, 1.0);
                            let vdotl = dot(p_v, to_light) * inv_dist;
                            let s2_len = max(2.0 + 2.0 * vdotl, 1e-8);
                            let inv_s = inverseSqrt(s2_len);
                            let ndoth = min((p_ndotv + ndotl) * inv_s, 1.0);
                            let vdoth = clamp(0.5 * s2_len * inv_s, 0.0, 1.0);
                            let denom = ndoth * ndoth * p_a2_m1 + 1.0;
                            let spec_scalar = p_vis_v / max((denom * denom) * (ndotl * p_omk + p_k), 1e-12);
                            let x5 = pow5(1.0 - vdoth);
                            let spec_f = p_spec0 + p_spec_d * x5;
                            let rad = u.lights[i].color_intensity.rgb * (dr.z * atten * ndotl);
                            lo += (p_diff_k * (1.0 - x5) + spec_scalar * spec_f) * rad;
"#;

/// Specialized shading body for the trailing unshadowed point-light slice `pt_start..light_count`
/// when clearcoat, sheen, anisotropy, or translucency is active.
pub(crate) const MESH_UNSHADOWED_POINT_BODY_WGSL: &str = r#"                            let to_light = u.lights[i].pos_kind.xyz - in.world_pos;
            let dr = u.lights[i].dir_range;
            let dist2 = dot(to_light, to_light);
            if ((dist2 >= dr.x)
                || ((dot(surf.n, to_light) <= 0.0) && (!transl_on))) {
                continue;
            }
            let inv_dist = inverseSqrt(max(dist2, 1e-8));
            let r2 = dist2 * dr.y;
            let win = 1.0 - r2 * r2;
            let atten = min(inv_dist * inv_dist, 25.0) * (win * win);
            let l = to_light * inv_dist;
            let ndotl = dot(surf.n, l);
            let rad = u.lights[i].color_intensity.rgb * (dr.z * atten);
            lo += eval_direct_light(surf, l, ndotl, rad, transl_diff, transl_on);
"#;

/// Fragment stage between the prefix light loop (`0..pt_start`) and the trailing unshadowed
/// point-light loop (`pt_start..light_count`), finalizing all non-point terms so their registers
/// die before the clustered point-light loop.
const MESH_FRAGMENT_MID_WGSL: &str = r#"
        var post_direct = vec3<f32>(0.0);
        let ao_glint_tail = unpack_ao_glint(in.emissive_fog_shadow_ao.w);
        if ao_glint_tail.y > 0.0 {
            post_direct += eval_glint_direct(
                surf, in.world_pos, in.uv, dp1, dp2, duv1, duv2,
                ao_glint_tail.y, ao_glint_tail.z, shadow_mask,
            );
        }
        let ms_comp = vec3<f32>(1.0) + f0 * ms_k;
        if rim_global > 0.0 && env_scale > 0.0 && studio_fill > 0.0 {
            let fill_dir = normalize(vec3<f32>(-primary_key_dir.x * 0.8, 0.35, -primary_key_dir.z * 0.9));
            let fill_ndotl = dot(n, fill_dir);
            if fill_ndotl > 0.0 {
                let fill_rad = vec3<f32>(0.72, 0.82, 1.0) * (rim_global * 1.45 * env_scale * studio_fill);
                post_direct += eval_direct_brdf(surf, fill_dir, fill_ndotl, fill_rad);
            }
        }

        var refl = reflect(-v, n);
        if surf.aniso_strength > 0.0 {
            refl = aniso_reflection(surf, roughness);
        }

        let ibl_intensity = u.ibl_params.x;
        var ambient_diff = vec3<f32>(0.0);
        var env_spec = vec3<f32>(0.0);

        if ibl_intensity > 0.0 {
            let rot_n = rotate_env_y(n, u.ibl_params.y, u.ibl_params.z);
            let rot_refl = rotate_env_y(refl, u.ibl_params.y, u.ibl_params.z);
            let irradiance = textureSampleLevel(ibl_irradiance, ibl_sampler, rot_n, 0.0).rgb * ibl_intensity;
            let prefiltered = textureSampleLevel(ibl_prefiltered, ibl_sampler, rot_refl, roughness * 5.0).rgb * ibl_intensity;

            ambient_diff = kd_env * (1.0 - diffuse_loss) * albedo
                * (irradiance + u.ambient.rgb * u.ambient.w + hemi_extra) * ao * cc_atten;
            env_spec = prefiltered * f_env * ao * cc_atten;

            if surf.clearcoat > 0.0 {
                let cc_pref = textureSampleLevel(ibl_prefiltered, ibl_sampler, rot_refl, cc_rough * 5.0).rgb * ibl_intensity;
                env_spec += clearcoat * cc_pref * f_cc_env * ao;
            }
            if surf.sheen_inv_alpha > 0.0 {
                let sheen_alb = sample_brdf_lut(vec2<f32>(ndotv, sheen_rough)).z;
                ambient_diff += surf.sheen_scaled * sheen_alb * irradiance * ao * cc_atten;
            }
        } else {
            let hemi = mix(vec3<f32>(0.32, 0.30, 0.28), vec3<f32>(0.88, 0.92, 1.0), n.y * 0.5 + 0.5);
            ambient_diff = kd_env * (1.0 - diffuse_loss) * albedo
                * (hemi * u.ambient.rgb * u.ambient.w + hemi_extra) * ao * cc_atten;
            env_spec = studio_env(refl, primary_key_dir, primary_key_tint, roughness)
                * f_env * ms_comp * env_scale * ao * cc_atten;
            if surf.clearcoat > 0.0 {
                env_spec += studio_env(refl, primary_key_dir, primary_key_tint, cc_rough)
                    * (clearcoat * f_cc_env * env_scale * ao);
            }
            if surf.sheen_inv_alpha > 0.0 {
                let sheen_alb = sample_brdf_lut(vec2<f32>(ndotv, sheen_rough)).z;
                ambient_diff += surf.sheen_scaled * sheen_alb
                    * (hemi * u.ambient.rgb * max(u.ambient.w, 0.25) + vec3<f32>(0.25) * env_scale) * ao * cc_atten;
            }
        }

/*TRANSLUCENT_AMBIENT*/

        var transmitted = vec3<f32>(0.0);
        if transmission > 0.001 {
            let eta = 1.0 / max(ior, 1.0);
            let raw_refr = refract(-v, n, eta);
            let refr_dir = select(-v, normalize(raw_refr), dot(raw_refr, raw_refr) > 1e-6);
            let exit_pos = in.world_pos + refr_dir * thickness;
            let refr_clip = u.view_proj * vec4<f32>(exit_pos, 1.0);
            let refr_ndc = refr_clip.xy / max(refr_clip.w, 1e-5);
            // What lies past the edge of the picture was never drawn: the picture is mirrored there, for a clamp would
            // draw its last row out into streaks.
            let past_uv = abs(vec2<f32>(refr_ndc.x * 0.5 + 0.5, 0.5 - refr_ndc.y * 0.5));
            let refracted_uv = clamp(
                vec2<f32>(1.0) - abs(vec2<f32>(1.0) - past_uv),
                vec2<f32>(0.001),
                vec2<f32>(0.999),
            );
            let grab_mip = clamp(roughness, 0.0, 1.0) * u.ibl_params.w;
            let grab_rgb = max(
                textureSampleLevel(transmission_grab, ibl_sampler, refracted_uv, grab_mip).rgb,
                vec3<f32>(0.0),
            );
            transmitted = grab_rgb * albedo * transmission
                * (vec3<f32>(1.0) - f_env) * (1.0 - metallic) * cc_atten;
            let sigma_a = max(volume_iridescence.xyz, vec3<f32>(0.0));
            if max(sigma_a.x, max(sigma_a.y, sigma_a.z)) > 0.0 {
                transmitted *= exp(-sigma_a * thickness);
            }
//@hook:            if color_hook_data.eye.w != 0.0 {
//@hook:                // The hook has recoloured the scene behind the surface where it stands, so only the
//@hook:                // surface's filter is recoloured; the tail adds it to the surface's own light.
//@hook:                hook_here = _relic_hook_at(in.world_pos);
//@hook:                let through = albedo * transmission * (vec3<f32>(1.0) - f_env) * (1.0 - metallic)
//@hook:                    * cc_atten * exp(-sigma_a * thickness);
//@hook:                transmitted = grab_rgb * _relic_hook_filter(through, hook_here);
//@hook:            }
        }

        var bevel = vec3<f32>(0.0);
        if bevel_strength > 0.0001 {
            let edge = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
            let ndl = max(dot(n, primary_key_dir), 0.0);
            let b = (1.0 - smoothstep(0.0, 0.07, edge)) * bevel_strength * (0.35 + 0.65 * ndl);
            bevel = mix(albedo, vec3<f32>(1.0, 0.97, 0.9), 0.45) * b;
        }
        lo += ambient_diff + env_spec + bevel + post_direct;

"#;

macro_rules! mesh_fragment_tail_body_wgsl {
    () => {
        r#"
//@hook:        hook_here = _relic_hook_at(in.world_pos);
//@hook:        let hdr = _relic_hook_grade(lo, hook_here);
        let hdr = lo; //@nohook
        // The surface's own light takes the target's highlight roll-off. The scene seen through it
        // already has, so it is added afterwards.
        if u.fog_color.w >= 0.5 {
            shaded = hdr + transmitted;
        } else {
            let exposed = hdr * select(-u.fog_color.w, 1.0, u.fog_color.w > -1e-4);
            shaded = tonemap_agx(max(exposed, vec3<f32>(0.0))) + transmitted;
        }
//@hook:    } else {
//@hook:        hook_here = _relic_hook_at(in.world_pos);
//@hook:        shaded = _relic_hook_grade(shaded, hook_here);
    }

    var rgb = shaded;
    var fog = 0.0;
    let fog_near = u.env_params.w;
    let fog_range = u.counts.w;
    if fog_range > 0.0001 && in.emissive_fog_shadow_ao.y > 0.5 {
        let dist = length(in.world_pos - u.camera_pos.xyz);
        fog = clamp((dist - fog_near) / fog_range, 0.0, 1.0);
        if (fog > 0.0) {
//@hook:            let fog_rgb = _relic_hook_grade(fog_color_at(in.world_pos), hook_here);
//@hook:            rgb = mix(shaded, fog_rgb, fog);
            rgb = mix(shaded, fog_color_at(in.world_pos), fog); //@nohook
        }
    }
    if shadow_mode >= 1.5 {
        // Shadow catcher: its colour where light is blocked, fading out with the fog.
//@hook:        let catcher = _relic_hook_grade(in.color_metallic.rgb, hook_here);
//@hook:        return vec4<f32>(catcher, (1.0 - shadow_mask) * alpha * (1.0 - fog));
        return vec4<f32>(in.color_metallic.rgb, (1.0 - shadow_mask) * alpha * (1.0 - fog)); //@nohook
    }
    return vec4<f32>(rgb, alpha);
}
"#
    };
}

/// Fragment stage after the trailing unshadowed point-light loop.
#[cfg(not(feature = "virtual-shadows"))]
const MESH_FRAGMENT_TAIL_WGSL: &str = mesh_fragment_tail_body_wgsl!();
#[cfg(feature = "virtual-shadows")]
const MESH_FRAGMENT_TAIL_WGSL: &str = concat!(
    "\n        lo = apply_vsm_debug_overlay(lo, in.world_pos);",
    mesh_fragment_tail_body_wgsl!(),
);

/// The lit fragment stage shared by [`super::InstancedMeshPass`] and [`crate::VatMeshPass`].
///
/// With `coverage` its alpha test feeds alpha-to-coverage instead of discarding at the cutoff.
pub(crate) fn mesh_fragment_wgsl(coverage: bool) -> String {
    mesh_fragment_wgsl_variant(coverage, false)
}

/// [`mesh_fragment_wgsl`], with `detail` the surface-detail variant that also reads the
/// material's detail map and parallax height (see [`super::surface_detail_wgsl`]).
pub(crate) fn mesh_fragment_wgsl_variant(coverage: bool, detail: bool) -> String {
    mesh_fragment_wgsl_mode(false, coverage, detail)
}

/// [`mesh_fragment_wgsl_variant`], with `solid` omitting all alpha-cutout and LOD cross-fade
/// `discard` statements for pure opaque Early-Z / TBDR HSR pipelines.
pub(crate) fn mesh_fragment_wgsl_mode(solid: bool, coverage: bool, detail: bool) -> String {
    mesh_fragment_wgsl_mode_with(solid, coverage, detail, MeshShaderCaps::default())
}

/// [`mesh_fragment_wgsl_mode`] with optional mixed-precision `enable f16;` BRDF and `subgroupOr`
/// cluster-mask scalarization.
pub(crate) fn mesh_fragment_wgsl_mode_with(
    solid: bool,
    coverage: bool,
    detail: bool,
    caps: MeshShaderCaps,
) -> String {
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
    mesh_fragment_wgsl_core(
        solid,
        coverage,
        samples,
        albedo,
        normal,
        detail_helpers,
        caps,
    )
}

/// Builds Relic's full PBR + IBL + shadow fragment shader substituting custom material-sampling
/// and analytical-derivative WGSL (`samples_wgsl`) for deferred visibility-buffer resolve passes.
#[cfg(feature = "meshlets")]
pub(crate) fn mesh_fragment_wgsl_custom_samples(solid: bool, custom_samples_wgsl: &str) -> String {
    mesh_fragment_wgsl_core(
        solid,
        false,
        custom_samples_wgsl,
        BASE_ALBEDO_WGSL,
        BASE_NORMAL_WGSL,
        "",
        MeshShaderCaps::default(),
    )
}

fn mesh_fragment_wgsl_core(
    solid: bool,
    coverage: bool,
    samples: &str,
    albedo: &str,
    normal: &str,
    detail_helpers: &str,
    caps: MeshShaderCaps,
) -> String {
    let (cutout, shadow_fade, helpers) = if solid {
        (SOLID_ALPHA_WGSL, SOLID_SHADOW_FADE_WGSL, "")
    } else if coverage {
        (
            CUTOUT_COVERAGE_WGSL,
            DITHER_SHADOW_FADE_WGSL,
            CUTOUT_HELPERS_WGSL,
        )
    } else {
        (
            CUTOUT_DISCARD_WGSL,
            DITHER_SHADOW_FADE_WGSL,
            CUTOUT_HELPERS_WGSL,
        )
    };
    let wgsl = if caps.shader_f16 {
        wgsl_f16::build_full_physical_f16_fragment_wgsl(
            samples,
            albedo,
            normal,
            cutout,
            shadow_fade,
            helpers,
            detail_helpers,
            MESH_FRAGMENT_TAIL_WGSL,
            caps.subgroups,
        )
    } else {
        let cluster_init = light_cluster_uniform_init_wgsl(caps.subgroups);
        format!(
            "{}{}{}{}{}\n{}\n{LIGHT_CLUSTER_WGSL}\n{}\n{PHYSICAL_EXT_WGSL}\n{LIGHTING_EXT_WGSL}\n{GLINT_WGSL}\n{LIGHTMAP_WGSL}{TRANSLUCENCY_WGSL}{helpers}{detail_helpers}",
            MESH_FRAGMENT_HEAD_WGSL
                .replace("/*MATERIAL_SAMPLES*/", samples)
                .replace("/*CLUSTER_MASK*/", cluster_init)
                .replace("/*ALBEDO*/", albedo)
                .replace("/*NORMAL*/", normal)
                .replace("/*CUTOUT*/", cutout)
                .replace("/*SHADOW_FADE*/", shadow_fade)
                .replace("/*TRANSLUCENCY*/", SURFACE_TRANSLUCENCY_WGSL)
                .replace("/*SHADOW_SAMPLING*/", SHADOW_SAMPLING_WGSL),
            light_prefix_loop_wgsl_with(MESH_LIGHT_BODY_WGSL, caps.subgroups),
            MESH_FRAGMENT_MID_WGSL.replace("/*TRANSLUCENT_AMBIENT*/", TRANSLUCENT_AMBIENT_WGSL),
            light_point_tail_loop_wgsl_with(
                MESH_PLAIN_POINT_BODY_WGSL,
                MESH_UNSHADOWED_POINT_BODY_WGSL,
                false,
            ),
            MESH_FRAGMENT_TAIL_WGSL,
            crate::post::TONEMAP_AGX_WGSL,
            lit_irradiance_volume_wgsl()
        )
    };
    #[cfg(feature = "pbr-dispersion")]
    let wgsl = super::dispersion_wgsl::apply_dispersion_wgsl(wgsl);
    #[cfg(feature = "pbr-strand")]
    let wgsl = super::strand_wgsl::apply_strand_wgsl(wgsl);
    wgsl
}

/// The lit mesh shader module; see [`mesh_fragment_wgsl`] for `coverage`.
#[cfg(test)]
pub(crate) fn build_mesh_wgsl(coverage: bool) -> String {
    build_mesh_wgsl_mode(false, coverage, false)
}

/// [`build_mesh_wgsl`], with `detail` the surface-detail variant.
#[cfg(test)]
pub(crate) fn build_mesh_wgsl_variant(coverage: bool, detail: bool) -> String {
    build_mesh_wgsl_mode(false, coverage, detail)
}

/// [`build_mesh_wgsl`], with `solid` omitting `discard` and `detail` reading surface detail.
#[cfg(test)]
pub(crate) fn build_mesh_wgsl_mode(solid: bool, coverage: bool, detail: bool) -> String {
    build_mesh_wgsl_mode_with(solid, coverage, detail, MeshShaderCaps::default())
}

/// [`build_mesh_wgsl_mode`] with optional `enable f16;` BRDF and `subgroupOr` light-loop
/// scalarization.
pub(crate) fn build_mesh_wgsl_mode_with(
    solid: bool,
    coverage: bool,
    detail: bool,
    caps: MeshShaderCaps,
) -> String {
    let enables = wgsl_enable_directives(caps);
    #[cfg(not(feature = "foliage-wind"))]
    {
        format!(
            "{enables}{MESH_COMMON_HEADER_WGSL}\n{MESH_VERTEX_WGSL}\n{}",
            mesh_fragment_wgsl_mode_with(solid, coverage, detail, caps)
        )
    }
    #[cfg(feature = "foliage-wind")]
    {
        use super::wind_wgsl::{WIND_HELPERS_WGSL, WIND_UNIFORM_FIELDS_WGSL};
        let header = MESH_COMMON_HEADER_WGSL.replace(
            "    shadow_pcss_radii: array<vec4<f32>, 4>,\n};",
            &format!("    shadow_pcss_radii: array<vec4<f32>, 4>,\n{WIND_UNIFORM_FIELDS_WGSL}}};"),
        );
        let vertex = MESH_VERTEX_WGSL
            .replace(
                "    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);",
                "    let rw = unpack_rim_wind(v.inst_material.y);\n    let base_world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);\n    let world_pos = apply_foliage_wind(v.pos, v.uv, base_world_pos, v.inst_pos_emissive.xyz, rw.y);",
            )
            .replace(
                "    out.mat_params = v.inst_material;",
                "    out.mat_params = vec4<f32>(v.inst_material.x, rw.x, v.inst_material.z, v.inst_material.w);",
            );
        format!(
            "{enables}{header}\n{WIND_HELPERS_WGSL}\n{vertex}\n{}",
            mesh_fragment_wgsl_mode_with(solid, coverage, detail, caps)
        )
    }
}

#[cfg(test)]
mod tests {
    use relic_core::bake::{
        RUNTIME_DIRECT_LIGHT_SCALE, RUNTIME_DIRECTIONAL_TINT, RUNTIME_EMISSIVE_SCALE,
        RUNTIME_MIN_LIGHT_DISTANCE_SQUARED,
    };

    use super::build_mesh_wgsl;

    /// `relic-core`'s light baker reproduces these terms on the CPU. Changing one here without
    /// its constant there makes baked light disagree with runtime light.
    #[test]
    fn lit_shader_scales_lights_by_the_constants_the_baker_uses() {
        let source = build_mesh_wgsl(false);
        let [r, g, b] = RUNTIME_DIRECTIONAL_TINT.to_array();
        let scale = RUNTIME_DIRECT_LIGHT_SCALE;
        for term in [
            // Directional lights: tint and scale.
            format!(
                "vec3<f32>({r:?}, {g:?}, {b:?}) * l_color * (l_intensity * {scale:?} * shadow)"
            ),
            // Point and spot lights.
            format!("color_int.rgb * (l_intensity * {scale:?} * atten * shadow)"),
            format!("color_int.rgb * (l_intensity * {scale:?} * atten * cone * shadow)"),
            format!("1.0 / max(dist2, {RUNTIME_MIN_LIGHT_DISTANCE_SQUARED:?})"),
            format!("(glow * {RUNTIME_EMISSIVE_SCALE:?})"),
            // The Lambert term the baker folds into a texel.
            "(1.0 - transmission) * (1.0 / PI)".to_owned(),
        ] {
            assert!(
                source.contains(&term),
                "the lit mesh shader no longer has `{term}`"
            );
        }
    }

    /// WGSL only allows derivatives in uniform control flow, and the cutoff is per instance:
    /// a branch or early return on it ahead of `fwidth` is rejected by stricter compilers
    /// (Tint, WebKit) even though naga accepts it.
    #[test]
    fn coverage_alpha_takes_its_derivative_before_any_branch() {
        let source = build_mesh_wgsl(true);
        let start = source
            .find("fn coverage_alpha(")
            .unwrap_or_else(|| panic!("the coverage shader has no `coverage_alpha`"));
        let body = &source[start..];
        let body = &body[..body.find("\n}").unwrap_or(body.len())];
        let derivative = body
            .find("fwidth(")
            .unwrap_or_else(|| panic!("`coverage_alpha` no longer sharpens with `fwidth`"));
        let before = &body[..derivative];
        assert!(
            !before.contains("if ") && !before.contains("return"),
            "`coverage_alpha` branches before its derivative:\n{body}"
        );
        assert_eq!(
            body.matches("return").count(),
            1,
            "`coverage_alpha` returns early:\n{body}"
        );
    }
}
