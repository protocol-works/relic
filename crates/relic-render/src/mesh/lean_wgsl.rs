//! Lean `StandardMaterial` metallic-roughness PBR WGSL shader permutations (`LeanUntextured` and
//! `LeanTextured`) for [`super::InstancedMeshPass`].
//!
//! Selected automatically by [`crate::Renderer`] whenever a draw uses standard metallic-roughness
//! Cook-Torrance GGX shading without extended physical lobes (`clearcoat`, `sheen`, refractive
//! `transmission`, custom `ior != 1.5`, `translucency`, `anisotropy`, `iridescence`, `wetness`,
//! stochastic `glints`, `shadow_catcher`, or `@group(2)` `surface_detail`), producing bit-identical
//! visual output with dramatically lower `VertOut` Tiler Parameter Buffer traffic, fewer vertex
//! attribute fetches, zero `1×1` fallback texture reads when untextured, and a `17`-float
//! isotropic `LeanBrdfSurface` instead of the `34`-float physical `BrdfSurface`.

#[path = "lean_brdf_wgsl.rs"]
pub(crate) mod brdf;
#[path = "coated_wgsl.rs"]
pub(crate) mod coated;
#[path = "lean_translucent_wgsl.rs"]
pub(crate) mod translucent;
#[path = "lean_transmissive_wgsl.rs"]
pub(crate) mod transmissive;
#[path = "unlit_wgsl.rs"]
pub(crate) mod unlit;

use crate::irradiance_volume::lit_irradiance_volume_wgsl;
use crate::light_clusters::{
    LIGHT_CLUSTER_WGSL, MeshShaderCaps, lean_light_point_tail_loop_wgsl_with,
    light_cluster_uniform_init_wgsl, light_prefix_loop_wgsl_with, wgsl_enable_directives,
};
use brdf::{
    LEAN_BRDF_CORE_F16_NO_LTC_WGSL, LEAN_BRDF_CORE_F16_WGSL, LEAN_BRDF_CORE_NO_LTC_WGSL,
    LEAN_BRDF_CORE_WGSL, LEAN_LIGHT_BODY_CS_WGSL, LEAN_LIGHT_BODY_F16_CS_WGSL,
    LEAN_LIGHT_BODY_F16_NO_LTC_WGSL, LEAN_LIGHT_BODY_NO_LTC_WGSL, LEAN_PERTURB_NORMAL_WGSL,
    LEAN_SHARED_ENV_WGSL, LEAN_SHARED_LTC_ENV_WGSL, MESH_PLAIN_POINT_BODY_F16_WGSL,
};

use super::InstanceData;
use super::lighting_ext_wgsl::SPOT_GOBO_WGSL;
use super::lightmap_wgsl::LIGHTMAP_WGSL;
use super::shadow_wgsl::SHADOW_SAMPLING_WGSL;
use super::surface_detail_wgsl::{BASE_ALBEDO_WGSL, BASE_NORMAL_WGSL, BASE_SAMPLES_WGSL};
use super::wgsl::MESH_PLAIN_POINT_BODY_WGSL;

/// Internal PBR shader profile selected automatically per draw from its
/// [`relic_core::StandardMaterial`] and resolved textures, preserving zero public API changes and
/// visually equivalent output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum MeshShadingProfile {
    /// Full `PhysicalMaterial` shader supporting clearcoat, sheen, refractive transmission,
    /// custom dielectric IOR, thin-surface translucency, anisotropy, thin-film iridescence,
    /// wetness, stochastic glints, shadow catchers, and optional `@group(2)` surface detail.
    #[default]
    FullPhysical,
    /// Pipeline-specialized Marschner / Chiang 2016 3-lobe (`R / TT / TRT`) hair fiber shader
    /// with eumelanin/pheomelanin + dye absorption, cuticle tilt shifts, azimuthal caustics,
    /// backlit TT forward-scattering, and Zinke dual-scattering energy compensation.
    MarschnerHair,
    /// Pipeline-specialized anatomical cornea/iris eye shader with Snell corneal dome refraction,
    /// recessed iris anterior-chamber parallax, dilated pupil masking, radial iris stroma fibers,
    /// limbus darkening, key-light concave iris bowl caustics, and wet tear-film meniscus.
    CorneaEye,
    /// Coated and micro-surface PBR shader supporting clearcoat, wetness, Charlie velvet sheen,
    /// stochastic glints, custom dielectric IOR, and optional `@group(2)` `DetailMap` /
    /// `Parallax` / `hex_tiling`, dropping `transmission_grab`, Beer–Lambert volume absorption,
    /// thin-surface translucency, anisotropy tangent frames, and iridescence varyings/registers.
    CoatedSurface,
    /// Lean textured `StandardMaterial` PBR shader plus lightweight thin-surface backlit
    /// translucency (`leaves`, `paper`, `cloth`) using the `17`-float `LeanBrdfSurface` instead
    /// of promoting foliage to the `34`-float `FullPhysical` uber-shader.
    LeanTranslucent,
    /// Lean refractive-transmission PBR shader (`refractive_glass`, `tinted_glass`, `diamond`)
    /// using the `17`-float `LeanBrdfSurface`, custom dielectric IOR, screen-space
    /// `transmission_grab` refraction, and Beer–Lambert volume attenuation without clearcoat,
    /// sheen, translucency, anisotropy, iridescence, wetness, glints, or surface detail.
    LeanTransmissive,
    /// Lean `StandardMaterial` metallic-roughness PBR shader reading `@group(1)` material
    /// textures and lightmaps (`8` varyings instead of `12`, `17`-float isotropic
    /// `LeanBrdfSurface`, zero extended physical lobes).
    LeanTextured,
    /// Lean untextured and unlightmapped `StandardMaterial` PBR shader (`@group(0)` only,
    /// `2` vertex buffers, `6` varyings, zero material or lightmap texture fetches, zero
    /// tangent-frame construction, zero extended physical lobes).
    LeanUntextured,
    /// Minimal unlit shader (`emissive < 0.0`, no surface detail / shadow catcher / transmission):
    /// samples only `albedo_tex`, skipping normal/roughness/emissive/AO/lightmap fetches, light
    /// clusters, dynamic lights, shadows, and IBL.
    Unlit,
}

/// Contiguous `7 × vec4<f32>` (`112` B of `192` B stride) instance attributes read by
/// [`MeshShadingProfile::LeanUntextured`] (`locations 3..=9`).
pub(crate) const LEAN_UNTEXTURED_INSTANCE_ATTRS: [wgpu::VertexAttribute; 7] = wgpu::vertex_attr_array![
    3 => Float32x4,
    4 => Float32x4,
    5 => Float32x4,
    6 => Float32x4,
    7 => Float32x4,
    8 => Float32x4,
    9 => Float32x4
];

/// `8 × vec4<f32>` (`128` B of `192` B stride) instance attributes read by
/// [`MeshShadingProfile::LeanTextured`] (`locations 3..=9` plus `location 14` `lightmap_transform`
/// at byte offset `176`, skipping the `64` B of unused physical-lobe attributes `10..=13`).
pub(crate) const LEAN_TEXTURED_INSTANCE_ATTRS: [wgpu::VertexAttribute; 8] = [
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
        offset: std::mem::offset_of!(InstanceData, lightmap_transform) as u64,
        shader_location: 14,
    },
];

pub(crate) const LEAN_SCENE_HEADER_WGSL: &str = r#"
const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;
const DIELEC_F0_1_5: f32 = (0.5 / 2.5) * (0.5 / 2.5);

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

const LEAN_MATERIAL_GROUP_WGSL: &str = r#"
@group(1) @binding(0) var mat_sampler: sampler;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;
@group(1) @binding(2) var normal_tex: texture_2d<f32>;
@group(1) @binding(3) var roughness_tex: texture_2d<f32>;
@group(1) @binding(4) var emissive_tex: texture_2d<f32>;
@group(1) @binding(5) var ao_tex: texture_2d<f32>;
"#;

const LEAN_UNTEXTURED_VERTEX_WGSL: &str = r#"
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
};

struct VertOut {
    @invariant @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) @interpolate(flat) color_metallic: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) @interpolate(flat) emissive_fog_shadow_ao: vec3<f32>,
    @location(5) @interpolate(flat) mat_params: vec3<f32>,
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
    out.emissive_fog_shadow_ao = vec3<f32>(
        v.inst_pos_emissive.w,
        v.inst_scale_fog.w,
        v.inst_shadow_flags.x,
    );
    out.mat_params = v.inst_material.xyz;
    return out;
}
"#;

const LEAN_TEXTURED_SOLID_VERTEX_WGSL: &str = r#"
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
    @location(14) inst_lightmap: vec4<f32>,
    @location(15) lightmap_uv: vec2<f32>,
};

struct VertOut {
    @invariant @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) @interpolate(flat) color_metallic: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) @interpolate(flat) emissive_fog_shadow_ao: vec4<f32>,
    @location(5) @interpolate(flat) mat_params: vec4<f32>,
    @location(6) lightmap_uv: vec2<f32>,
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
    out.lightmap_uv = lightmap_atlas_uv(v.lightmap_uv, v.inst_lightmap);
    return out;
}
"#;

const LEAN_TEXTURED_VERTEX_WGSL: &str = r#"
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
    @location(14) inst_lightmap: vec4<f32>,
    @location(15) lightmap_uv: vec2<f32>,
};

struct VertOut {
    @invariant @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) @interpolate(flat) color_metallic: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) @interpolate(flat) emissive_fog_shadow_ao: vec4<f32>,
    @location(5) @interpolate(flat) mat_params: vec4<f32>,
    @location(6) @interpolate(flat) packed_cutoff: f32,
    @location(7) lightmap_uv: vec2<f32>,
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
    out.packed_cutoff = v.inst_shadow_flags.z;
    out.lightmap_uv = lightmap_atlas_uv(v.lightmap_uv, v.inst_lightmap);
    return out;
}
"#;

const LEAN_SOLID_SHADOW_FADE_WGSL: &str = "    let shadow_mode = in.emissive_fog_shadow_ao.z;";

const LEAN_DITHER_SHADOW_FADE_WGSL: &str = r#"    let raw_shadow_fade = in.emissive_fog_shadow_ao.z;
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

const LEAN_TEXTURED_SOLID_ALPHA_WGSL: &str =
    "    let alpha = clamp(in.mat_params.z * albedo_sample.a, 0.0, 1.0);";

const LEAN_TEXTURED_CUTOUT_DISCARD_WGSL: &str = r#"    let alpha = clamp(in.mat_params.z * albedo_sample.a, 0.0, 1.0);
    if cutout_discard_test(alpha, in.packed_cutoff, duv1, duv2, u.irr_fog.y) {
        discard;
        return vec4<f32>(0.0);
    }"#;

const LEAN_TEXTURED_CUTOUT_COVERAGE_WGSL: &str = r#"    let raw_cutout_alpha = clamp(in.mat_params.z * albedo_sample.a, 0.0, 1.0);
    let alpha = coverage_alpha(
        raw_cutout_alpha, in.packed_cutoff, duv1, duv2, u.irr_fog.y,
    );
    if unpack_alpha_cutoff(in.packed_cutoff).x > 0.0 && alpha <= 0.0 {
        discard;
        return vec4<f32>(0.0);
    }"#;

const LEAN_CUTOUT_HELPERS_WGSL: &str = r#"
fn unpack_alpha_cutoff(packed: f32) -> vec2<f32> {
    if packed >= 0.0 {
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
    return cutoff > 0.0 && sharpened < 0.5;
}
"#;

const LEAN_UNTEXTURED_FRAGMENT_HEAD_WGSL: &str = r#"
@fragment
fn fs_main(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let unit_world_n = normalize(in.world_normal);
    let dn1 = dpdx(unit_world_n);
    let dn2 = dpdy(unit_world_n);
    var dp1 = vec3<f32>(0.0);
    var dp2 = vec3<f32>(0.0);
    if (u.gobos[0].atlas_rect.w >= 0.5) {
        dp1 = dpdx(in.world_pos);
        dp2 = dpdy(in.world_pos);
    }
/*CLUSTER_MASK*/
    let albedo = in.color_metallic.rgb;
    let alpha = clamp(in.mat_params.z, 0.0, 1.0);
/*SHADOW_FADE*/

    let glow = in.emissive_fog_shadow_ao.x;
    var shaded = albedo;
//@hook:    var hook_here = vec4<f32>(0.0);

    if glow >= 0.0 {
        let metallic = clamp(in.color_metallic.w, 0.0, 1.0);
        let base_raw_roughness = clamp(in.mat_params.x, 0.04, 1.0);
        let rim_strength = max(in.mat_params.y, 0.0);
        let receive_shadow = (shadow_mode >= 0.5) && (u.counts.y > 0.0);
        let ao = 1.0;

        let face_sign = select(-1.0, 1.0, front_facing);
        let geom_n = unit_world_n * face_sign;
        let n = geom_n;
        let roughness = specular_aa_roughness(base_raw_roughness, dn1, dn2);

        let v = normalize(u.camera_pos.xyz - in.world_pos);
        let ndotv = max(dot(n, v), 1e-4);
        let f0 = mix(vec3<f32>(DIELEC_F0_1_5), albedo, metallic);

        let ibl_intensity = u.ibl_params.x;
        var brdf_xy = vec2<f32>(1.0, 0.0);
        var ms_k = 0.0;
        if (ibl_intensity > 0.0 || u.irr_fog.w > 0.5) {
            brdf_xy = sample_brdf_lut(vec2<f32>(ndotv, roughness)).xy;
            let e_ss = max(brdf_xy.x + brdf_xy.y, 0.05);
            ms_k = select(0.0, 1.0 / e_ss - 1.0, u.irr_fog.w > 0.5);
        }
        let surf = build_lean_brdf_surface(n, v, ndotv, albedo, f0, metallic, roughness, ms_k);

        let env_scale = max(u.env_params.x, 0.0);
        let rim_global = max(u.env_params.y, 0.0);
        let bevel_strength = u.env_params.z;
        let studio_fill = max(u.irr_fog.z, 0.0);

        // The split sum already holds the Fresnel term, and diffuse light gets what it leaves.
        var f_env: vec3<f32>;
        var kd_env: vec3<f32>;
        if u.ibl_params.x > 0.0 {
            f_env = (f0 * brdf_xy.x + vec3<f32>(brdf_xy.y)) * (vec3<f32>(1.0) + f0 * ms_k);
            kd_env = max(vec3<f32>(1.0) - f_env, vec3<f32>(0.0)) * (1.0 - metallic);
        } else {
            f_env = f_schlick_roughness(ndotv, f0, roughness);
            kd_env = (vec3<f32>(1.0) - f_env) * (1.0 - metallic);
        }

        var lo = vec3<f32>(0.0);
        lo = kd_env * albedo * irradiance_volume_light(in.world_pos, n)
            + albedo * (glow * 1.15);
        let rim_factor = rim_strength * rim_global * studio_fill;
        if rim_factor > 0.0 {
            let rim_om = max(1.0 - ndotv, 0.0);
            let rim_om2 = rim_om * rim_om;
            lo += ((rim_om2 * rim_om) * sqrt(rim_om)) * rim_factor
                * mix(vec3<f32>(0.55, 0.65, 0.8), albedo, metallic * 0.75);
        }

        var hemi_extra = vec3<f32>(0.0);
        var primary_key_dir = vec3<f32>(-0.3958974, 0.6862222, 0.6334359);
        var primary_key_tint = vec3<f32>(1.0);
        var found_dir = false;
        let shadow_atlas_dim = max(u.counts.z, 1.0);
        let shadow_inv_atlas = 1.0 / shadow_atlas_dim;
        var shadow_cs = vec2<f32>(1.0, 0.0);
        if receive_shadow {
            shadow_cs = shadow_ign_cs(in.clip_pos.xy);
        }

"#;

const LEAN_TEXTURED_FRAGMENT_HEAD_WGSL: &str = r#"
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

    if glow >= 0.0 {
        let metallic = clamp(in.color_metallic.w, 0.0, 1.0);
        let base_raw_roughness = clamp(in.mat_params.x * roughness_sample.g, 0.04, 1.0);
        let rim_strength = max(in.mat_params.y, 0.0);
        let normal_scale = in.mat_params.w;
        let receive_shadow = (shadow_mode >= 0.5) && (u.counts.y > 0.0);
        let ao_intensity = clamp(in.emissive_fog_shadow_ao.w, 0.0, 1.0);
        let ao = clamp(mix(1.0, ao_sample.r, ao_intensity), 0.0, 1.0);

        let face_sign = select(-1.0, 1.0, front_facing);
        let geom_n = unit_world_n * face_sign;
/*NORMAL*/
        let n = mapped_n;
        let roughness = specular_aa_roughness(base_raw_roughness, dn1, dn2);

        let v = normalize(u.camera_pos.xyz - in.world_pos);
        let ndotv = max(dot(n, v), 1e-4);
        let f0 = mix(vec3<f32>(DIELEC_F0_1_5), albedo, metallic);

        let ibl_intensity = u.ibl_params.x;
        var brdf_xy = vec2<f32>(1.0, 0.0);
        var ms_k = 0.0;
        if (ibl_intensity > 0.0 || u.irr_fog.w > 0.5) {
            brdf_xy = sample_brdf_lut(vec2<f32>(ndotv, roughness)).xy;
            let e_ss = max(brdf_xy.x + brdf_xy.y, 0.05);
            ms_k = select(0.0, 1.0 / e_ss - 1.0, u.irr_fog.w > 0.5);
        }
        let surf = build_lean_brdf_surface(n, v, ndotv, albedo, f0, metallic, roughness, ms_k);

        let env_scale = max(u.env_params.x, 0.0);
        let rim_global = max(u.env_params.y, 0.0);
        let bevel_strength = u.env_params.z;
        let studio_fill = max(u.irr_fog.z, 0.0);

        // The split sum already holds the Fresnel term, and diffuse light gets what it leaves.
        var f_env: vec3<f32>;
        var kd_env: vec3<f32>;
        if u.ibl_params.x > 0.0 {
            f_env = (f0 * brdf_xy.x + vec3<f32>(brdf_xy.y)) * (vec3<f32>(1.0) + f0 * ms_k);
            kd_env = max(vec3<f32>(1.0) - f_env, vec3<f32>(0.0)) * (1.0 - metallic);
        } else {
            f_env = f_schlick_roughness(ndotv, f0, roughness);
            kd_env = (vec3<f32>(1.0) - f_env) * (1.0 - metallic);
        }

        var lo = vec3<f32>(0.0);
        lo = baked_diffuse(
            lightmap_sample, kd_env * albedo * ao,
            in.world_pos, n, geom_n,
        ) + in.color_metallic.rgb * emissive_sample.rgb * (glow * 1.15);
        let rim_factor = rim_strength * rim_global * studio_fill;
        if rim_factor > 0.0 {
            let rim_om = max(1.0 - ndotv, 0.0);
            let rim_om2 = rim_om * rim_om;
            lo += ((rim_om2 * rim_om) * sqrt(rim_om)) * rim_factor
                * mix(vec3<f32>(0.55, 0.65, 0.8), albedo, metallic * 0.75) * ao;
        }

        var hemi_extra = vec3<f32>(0.0);
        var primary_key_dir = vec3<f32>(-0.3958974, 0.6862222, 0.6334359);
        var primary_key_tint = vec3<f32>(1.0);
        var found_dir = false;
        let shadow_atlas_dim = max(u.counts.z, 1.0);
        let shadow_inv_atlas = 1.0 / shadow_atlas_dim;
        var shadow_cs = vec2<f32>(1.0, 0.0);
        if receive_shadow {
            shadow_cs = shadow_ign_cs(in.clip_pos.xy);
        }

"#;

pub(crate) const LEAN_FRAGMENT_MID_WGSL: &str = r#"
        var post_direct = vec3<f32>(0.0);
        let ms_comp = vec3<f32>(1.0) + f0 * ms_k;
        if rim_global > 0.0 && env_scale > 0.0 && studio_fill > 0.0 {
            let fill_dir = normalize(vec3<f32>(-primary_key_dir.x * 0.8, 0.35, -primary_key_dir.z * 0.9));
            let fill_ndotl = dot(n, fill_dir);
            if fill_ndotl > 0.0 {
                let fill_rad = vec3<f32>(0.72, 0.82, 1.0) * (rim_global * 1.45 * env_scale * studio_fill);
                post_direct += eval_lean_direct_brdf(surf, fill_dir, fill_ndotl, fill_rad);
            }
        }

        let refl = reflect(-v, n);
        var ambient_diff = vec3<f32>(0.0);
        var env_spec = vec3<f32>(0.0);

        if ibl_intensity > 0.0 {
            let rot_n = rotate_env_y(n, u.ibl_params.y, u.ibl_params.z);
            let rot_refl = rotate_env_y(refl, u.ibl_params.y, u.ibl_params.z);
            let irradiance = textureSampleLevel(ibl_irradiance, ibl_sampler, rot_n, 0.0).rgb * ibl_intensity;
            let prefiltered = textureSampleLevel(ibl_prefiltered, ibl_sampler, rot_refl, roughness * 5.0).rgb * ibl_intensity;

            ambient_diff = kd_env * albedo
                * (irradiance + u.ambient.rgb * u.ambient.w + hemi_extra) * ao;
            env_spec = prefiltered * f_env * ao;
        } else {
            let hemi = mix(vec3<f32>(0.32, 0.30, 0.28), vec3<f32>(0.88, 0.92, 1.0), n.y * 0.5 + 0.5);
            ambient_diff = kd_env * albedo
                * (hemi * u.ambient.rgb * u.ambient.w + hemi_extra) * ao;
            env_spec = studio_env(refl, primary_key_dir, primary_key_tint, roughness)
                * f_env * ms_comp * env_scale * ao;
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

macro_rules! lean_fragment_tail_body_wgsl {
    () => {
        r#"
//@hook:        hook_here = _relic_hook_at(in.world_pos);
//@hook:        lo = _relic_hook_grade(lo, hook_here);
        if u.fog_color.w >= 0.5 {
            shaded = lo;
        } else {
            let exposed = lo * select(-u.fog_color.w, 1.0, u.fog_color.w > -1e-4);
            shaded = tonemap_agx(max(exposed, vec3<f32>(0.0)));
        }
//@hook:    } else {
//@hook:        hook_here = _relic_hook_at(in.world_pos);
//@hook:        shaded = _relic_hook_grade(shaded, hook_here);
    }

    var rgb = shaded;
    let fog_near = u.env_params.w;
    let fog_range = u.counts.w;
    if fog_range > 0.0001 && in.emissive_fog_shadow_ao.y > 0.5 {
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
const LEAN_FRAGMENT_TAIL_WGSL: &str = lean_fragment_tail_body_wgsl!();
#[cfg(feature = "virtual-shadows")]
const LEAN_FRAGMENT_TAIL_WGSL: &str = concat!(
    "\n        lo = apply_vsm_debug_overlay(lo, in.world_pos);",
    lean_fragment_tail_body_wgsl!(),
);

const LEAN_UNTEXTURED_FRAGMENT_HEAD_F16_WGSL: &str = r#"
@fragment
fn fs_main(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let unit_world_n = normalize(in.world_normal);
    let dn1 = dpdx(unit_world_n);
    let dn2 = dpdy(unit_world_n);
    var dp1 = vec3<f32>(0.0);
    var dp2 = vec3<f32>(0.0);
    if (u.gobos[0].atlas_rect.w >= 0.5) {
        dp1 = dpdx(in.world_pos);
        dp2 = dpdy(in.world_pos);
    }
/*CLUSTER_MASK*/
    let albedo = in.color_metallic.rgb;
    let alpha = clamp(in.mat_params.z, 0.0, 1.0);
/*SHADOW_FADE*/

    let glow = in.emissive_fog_shadow_ao.x;
    var shaded = albedo;
//@hook:    var hook_here = vec4<f32>(0.0);

    if (glow >= 0.0) {
        let metallic_h = f16(clamp(in.color_metallic.w, 0.0, 1.0));
        let albedo_h = vec3<f16>(clamp(albedo, vec3<f32>(0.0), vec3<f32>(65504.0)));
        let base_raw_roughness = clamp(in.mat_params.x, 0.045, 1.0);
        let rim_strength = max(in.mat_params.y, 0.0);
        let receive_shadow = (shadow_mode >= 0.5) && (u.counts.y > 0.0);
        let ao = 1.0;

        let face_sign = select(-1.0, 1.0, front_facing);
        let geom_n = unit_world_n * face_sign;
        let n_h = vec3<f16>(geom_n);
        let roughness = specular_aa_roughness_f16_safe(base_raw_roughness, dn1, dn2);
        let roughness_h = f16(roughness);

        let v = normalize(u.camera_pos.xyz - in.world_pos);
        let v_h = vec3<f16>(v);
        let ndotv_h = max(dot(n_h, v_h), 1e-3h);
        let f0_h = mix(vec3<f16>(0.04h), albedo_h, metallic_h);

        let ibl_intensity = u.ibl_params.x;
        var brdf_xy = vec2<f16>(1.0h, 0.0h);
        var ms_k_h = 0.0h;
        if ((ibl_intensity > 0.0) || (u.irr_fog.w > 0.5)) {
            brdf_xy = vec2<f16>(sample_brdf_lut(vec2<f32>(f32(ndotv_h), roughness)).xy);
            let e_ss = max(brdf_xy.x + brdf_xy.y, 0.05h);
            ms_k_h = select(0.0h, 1.0h / e_ss - 1.0h, u.irr_fog.w > 0.5);
        }
        let surf = build_lean_brdf_surface_h(
            n_h, v_h, ndotv_h, albedo_h, f0_h, metallic_h, roughness_h, ms_k_h,
        );

        let env_scale = max(u.env_params.x, 0.0);
        let rim_global = max(u.env_params.y, 0.0);
        let bevel_strength = u.env_params.z;
        let studio_fill = max(u.irr_fog.z, 0.0);

        // The split sum already holds the Fresnel term, and diffuse light gets what it leaves.
        var f_env_h: vec3<f16>;
        var kd_env_h: vec3<f16>;
        if (u.ibl_params.x > 0.0) {
            f_env_h = (f0_h * brdf_xy.x + vec3<f16>(brdf_xy.y)) * (vec3<f16>(1.0h) + f0_h * ms_k_h);
            kd_env_h = max(vec3<f16>(1.0h) - f_env_h, vec3<f16>(0.0h)) * (1.0h - metallic_h);
        } else {
            f_env_h = f_schlick_roughness_h(ndotv_h, f0_h, roughness_h);
            kd_env_h = (vec3<f16>(1.0h) - f_env_h) * (1.0h - metallic_h);
        }

        var lo = vec3<f32>(0.0);
        lo = vec3<f32>(kd_env_h * albedo_h) * irradiance_volume_light(in.world_pos, geom_n)
            + albedo * (glow * 1.15);
        let rim_factor = rim_strength * rim_global * studio_fill;
        if (rim_factor > 0.0) {
            lo += grazing_rim_3p5_h(ndotv_h) * rim_factor
                * vec3<f32>(mix(vec3<f16>(0.55h, 0.65h, 0.8h), albedo_h, metallic_h * 0.75h));
        }

        var hemi_extra = vec3<f32>(0.0);
        var primary_key_dir = vec3<f16>(-0.3959h, 0.6862h, 0.6334h);
        var primary_key_tint = vec3<f16>(1.0h);
        var found_dir = false;
        let shadow_atlas_dim = max(u.counts.z, 1.0);
        let shadow_inv_atlas = 1.0 / shadow_atlas_dim;
        var shadow_cs = vec2<f32>(1.0, 0.0);
        if (receive_shadow) {
            shadow_cs = shadow_ign_cs(in.clip_pos.xy);
        }

"#;

const LEAN_TEXTURED_FRAGMENT_HEAD_F16_WGSL: &str = r#"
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

    if (glow >= 0.0) {
        let metallic_h = f16(clamp(in.color_metallic.w, 0.0, 1.0));
        let albedo_h = vec3<f16>(clamp(albedo, vec3<f32>(0.0), vec3<f32>(65504.0)));
        let base_raw_roughness = clamp(in.mat_params.x * roughness_sample.g, 0.045, 1.0);
        let rim_strength = max(in.mat_params.y, 0.0);
        let normal_scale = in.mat_params.w;
        let receive_shadow = (shadow_mode >= 0.5) && (u.counts.y > 0.0);
        let ao_intensity = clamp(in.emissive_fog_shadow_ao.w, 0.0, 1.0);
        let ao = clamp(mix(1.0, ao_sample.r, ao_intensity), 0.0, 1.0);

        let face_sign = select(-1.0, 1.0, front_facing);
        let geom_n = unit_world_n * face_sign;
/*NORMAL*/
        let n = mapped_n;
        let n_h = vec3<f16>(n);
        let roughness = specular_aa_roughness_f16_safe(base_raw_roughness, dn1, dn2);
        let roughness_h = f16(roughness);

        let v = normalize(u.camera_pos.xyz - in.world_pos);
        let v_h = vec3<f16>(v);
        let ndotv_h = max(dot(n_h, v_h), 1e-3h);
        let f0_h = mix(vec3<f16>(0.04h), albedo_h, metallic_h);

        let ibl_intensity = u.ibl_params.x;
        var brdf_xy = vec2<f16>(1.0h, 0.0h);
        var ms_k_h = 0.0h;
        if ((ibl_intensity > 0.0) || (u.irr_fog.w > 0.5)) {
            brdf_xy = vec2<f16>(sample_brdf_lut(vec2<f32>(f32(ndotv_h), roughness)).xy);
            let e_ss = max(brdf_xy.x + brdf_xy.y, 0.05h);
            ms_k_h = select(0.0h, 1.0h / e_ss - 1.0h, u.irr_fog.w > 0.5);
        }
        let surf = build_lean_brdf_surface_h(
            n_h, v_h, ndotv_h, albedo_h, f0_h, metallic_h, roughness_h, ms_k_h,
        );

        let env_scale = max(u.env_params.x, 0.0);
        let rim_global = max(u.env_params.y, 0.0);
        let bevel_strength = u.env_params.z;
        let studio_fill = max(u.irr_fog.z, 0.0);

        // The split sum already holds the Fresnel term, and diffuse light gets what it leaves.
        var f_env_h: vec3<f16>;
        var kd_env_h: vec3<f16>;
        if (u.ibl_params.x > 0.0) {
            f_env_h = (f0_h * brdf_xy.x + vec3<f16>(brdf_xy.y)) * (vec3<f16>(1.0h) + f0_h * ms_k_h);
            kd_env_h = max(vec3<f16>(1.0h) - f_env_h, vec3<f16>(0.0h)) * (1.0h - metallic_h);
        } else {
            f_env_h = f_schlick_roughness_h(ndotv_h, f0_h, roughness_h);
            kd_env_h = (vec3<f16>(1.0h) - f_env_h) * (1.0h - metallic_h);
        }

        var lo = vec3<f32>(0.0);
        lo = baked_diffuse(
            lightmap_sample, vec3<f32>(kd_env_h * albedo_h) * ao,
            in.world_pos, n, geom_n,
        ) + in.color_metallic.rgb * emissive_sample.rgb * (glow * 1.15);
        let rim_factor = rim_strength * rim_global * studio_fill;
        if (rim_factor > 0.0) {
            lo += grazing_rim_3p5_h(ndotv_h) * rim_factor
                * vec3<f32>(mix(vec3<f16>(0.55h, 0.65h, 0.8h), albedo_h, metallic_h * 0.75h)) * ao;
        }

        var hemi_extra = vec3<f32>(0.0);
        var primary_key_dir = vec3<f16>(-0.3959h, 0.6862h, 0.6334h);
        var primary_key_tint = vec3<f16>(1.0h);
        var found_dir = false;
        let shadow_atlas_dim = max(u.counts.z, 1.0);
        let shadow_inv_atlas = 1.0 / shadow_atlas_dim;
        var shadow_cs = vec2<f32>(1.0, 0.0);
        if (receive_shadow) {
            shadow_cs = shadow_ign_cs(in.clip_pos.xy);
        }

"#;

pub(crate) const LEAN_FRAGMENT_MID_F16_WGSL: &str = r#"
        var post_direct = vec3<f32>(0.0);
        let ms_comp_h = vec3<f16>(1.0h) + surf.f0 * surf.ms_k;
        if ((rim_global > 0.0) && (env_scale > 0.0) && (studio_fill > 0.0)) {
            let fill_dir_h = normalize(vec3<f16>(-primary_key_dir.x * 0.8h, 0.35h, -primary_key_dir.z * 0.9h));
            let fill_ndotl_h = dot(surf.n, fill_dir_h);
            if (fill_ndotl_h > 0.0h) {
                let fill_rad = vec3<f32>(0.72, 0.82, 1.0) * (rim_global * 1.45 * env_scale * studio_fill);
                post_direct += eval_lean_direct_brdf_h(surf, fill_dir_h, fill_ndotl_h, fill_rad);
            }
        }

        let n_env = vec3<f32>(surf.n);
        let refl = reflect(-vec3<f32>(surf.v), n_env);
        var ambient_diff = vec3<f32>(0.0);
        var env_spec = vec3<f32>(0.0);
        let diff_env = vec3<f32>(kd_env_h * albedo_h) * ao;

        if (ibl_intensity > 0.0) {
            let rot_n = rotate_env_y(n_env, u.ibl_params.y, u.ibl_params.z);
            let rot_refl = rotate_env_y(refl, u.ibl_params.y, u.ibl_params.z);
            let irradiance = textureSampleLevel(ibl_irradiance, ibl_sampler, rot_n, 0.0).rgb * ibl_intensity;
            let prefiltered = textureSampleLevel(ibl_prefiltered, ibl_sampler, rot_refl, roughness * 5.0).rgb * ibl_intensity;

            ambient_diff = diff_env * (irradiance + u.ambient.rgb * u.ambient.w + hemi_extra);
            env_spec = prefiltered * vec3<f32>(f_env_h) * ao;
        } else {
            let hemi = mix(vec3<f32>(0.32, 0.30, 0.28), vec3<f32>(0.88, 0.92, 1.0), n_env.y * 0.5 + 0.5);
            ambient_diff = diff_env * (hemi * u.ambient.rgb * u.ambient.w + hemi_extra);
            env_spec = studio_env(refl, vec3<f32>(primary_key_dir), vec3<f32>(primary_key_tint), roughness)
                * vec3<f32>(f_env_h * ms_comp_h) * (env_scale * ao);
        }

        var bevel = vec3<f32>(0.0);
        if (bevel_strength > 0.0001) {
            let edge = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
            let ndl = max(f32(dot(surf.n, primary_key_dir)), 0.0);
            let b = (1.0 - smoothstep(0.0, 0.07, edge)) * bevel_strength * (0.35 + 0.65 * ndl);
            bevel = mix(vec3<f32>(albedo_h), vec3<f32>(1.0, 0.97, 0.9), 0.45) * b;
        }
        lo += ambient_diff + env_spec + bevel + post_direct;

"#;

/// Builds the complete WGSL module for [`MeshShadingProfile::LeanUntextured`] (`f32`, non-subgroup).
#[cfg(test)]
pub(crate) fn build_lean_untextured_mesh_wgsl(solid: bool) -> String {
    build_lean_untextured_mesh_wgsl_with(solid, MeshShaderCaps::default())
}

/// Builds the complete WGSL module for [`MeshShadingProfile::LeanUntextured`] with optional
/// mixed-precision `enable f16;` BRDF and `subgroupOr` cluster-mask scalarization.
pub(crate) fn build_lean_untextured_mesh_wgsl_with(solid: bool, caps: MeshShaderCaps) -> String {
    build_lean_untextured_mesh_wgsl_for(solid, caps, true)
}

/// [`build_lean_untextured_mesh_wgsl_with`] specialized on whether `area_lights` LTC evaluation is
/// compiled into the shader.
pub(crate) fn build_lean_untextured_mesh_wgsl_for(
    solid: bool,
    caps: MeshShaderCaps,
    area_lights: bool,
) -> String {
    let shadow_fade = if solid {
        LEAN_SOLID_SHADOW_FADE_WGSL
    } else {
        LEAN_DITHER_SHADOW_FADE_WGSL
    };
    #[cfg(not(feature = "foliage-wind"))]
    let (header, helpers, vertex) = (LEAN_SCENE_HEADER_WGSL, "", LEAN_UNTEXTURED_VERTEX_WGSL);
    #[cfg(feature = "foliage-wind")]
    let (header, helpers, vertex) = {
        use super::wind_wgsl::{WIND_HELPERS_WGSL, WIND_UNIFORM_FIELDS_WGSL};
        (
            LEAN_SCENE_HEADER_WGSL.replace(
                "    shadow_pcss_radii: array<vec4<f32>, 4>,\n};",
                &format!(
                    "    shadow_pcss_radii: array<vec4<f32>, 4>,\n{WIND_UNIFORM_FIELDS_WGSL}}};"
                ),
            ),
            WIND_HELPERS_WGSL,
            LEAN_UNTEXTURED_VERTEX_WGSL
                .replace(
                    "    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);",
                    "    let rw = unpack_rim_wind(v.inst_material.y);\n    let base_world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);\n    let world_pos = apply_foliage_wind(v.pos, v.uv, base_world_pos, v.inst_pos_emissive.xyz, rw.y);",
                )
                .replace(
                    "    out.mat_params = v.inst_material.xyz;",
                    "    out.mat_params = vec3<f32>(v.inst_material.x, rw.x, v.inst_material.z);",
                ),
        )
    };
    let enables = wgsl_enable_directives(caps);
    let cluster_init = light_cluster_uniform_init_wgsl(caps.subgroups);
    let shared_env = if area_lights {
        LEAN_SHARED_LTC_ENV_WGSL
    } else {
        LEAN_SHARED_ENV_WGSL
    };
    let (brdf_core, frag_head, light_body, frag_mid, point_body) =
        match (caps.shader_f16, area_lights) {
            (true, true) => (
                LEAN_BRDF_CORE_F16_WGSL,
                LEAN_UNTEXTURED_FRAGMENT_HEAD_F16_WGSL,
                LEAN_LIGHT_BODY_F16_CS_WGSL,
                LEAN_FRAGMENT_MID_F16_WGSL,
                MESH_PLAIN_POINT_BODY_F16_WGSL,
            ),
            (true, false) => (
                LEAN_BRDF_CORE_F16_NO_LTC_WGSL,
                LEAN_UNTEXTURED_FRAGMENT_HEAD_F16_WGSL,
                LEAN_LIGHT_BODY_F16_NO_LTC_WGSL,
                LEAN_FRAGMENT_MID_F16_WGSL,
                MESH_PLAIN_POINT_BODY_F16_WGSL,
            ),
            (false, true) => (
                LEAN_BRDF_CORE_WGSL,
                LEAN_UNTEXTURED_FRAGMENT_HEAD_WGSL,
                LEAN_LIGHT_BODY_CS_WGSL,
                LEAN_FRAGMENT_MID_WGSL,
                MESH_PLAIN_POINT_BODY_WGSL,
            ),
            (false, false) => (
                LEAN_BRDF_CORE_NO_LTC_WGSL,
                LEAN_UNTEXTURED_FRAGMENT_HEAD_WGSL,
                LEAN_LIGHT_BODY_NO_LTC_WGSL,
                LEAN_FRAGMENT_MID_WGSL,
                MESH_PLAIN_POINT_BODY_WGSL,
            ),
        };
    format!(
        "{enables}{header}\n{helpers}\n{vertex}\n{}\n{shared_env}\n{brdf_core}\n{SHADOW_SAMPLING_WGSL}\n{SPOT_GOBO_WGSL}\n{LIGHT_CLUSTER_WGSL}\n{}\n{}{}{frag_mid}{}{LEAN_FRAGMENT_TAIL_WGSL}",
        crate::post::TONEMAP_AGX_WGSL,
        lit_irradiance_volume_wgsl(),
        frag_head
            .replace("/*CLUSTER_MASK*/", cluster_init)
            .replace("/*SHADOW_FADE*/", shadow_fade),
        light_prefix_loop_wgsl_with(light_body, caps.subgroups),
        lean_light_point_tail_loop_wgsl_with(point_body, caps.shader_f16),
    )
}

/// Builds the complete WGSL module for [`MeshShadingProfile::LeanTextured`] (`f32`, non-subgroup).
#[cfg(test)]
pub(crate) fn build_lean_textured_mesh_wgsl(solid: bool, coverage: bool) -> String {
    build_lean_textured_mesh_wgsl_with(solid, coverage, MeshShaderCaps::default())
}

/// Builds the complete WGSL module for [`MeshShadingProfile::LeanTextured`] with optional
/// mixed-precision `enable f16;` BRDF and `subgroupOr` cluster-mask scalarization.
pub(crate) fn build_lean_textured_mesh_wgsl_with(
    solid: bool,
    coverage: bool,
    caps: MeshShaderCaps,
) -> String {
    build_lean_textured_mesh_wgsl_for(solid, coverage, caps, true)
}

/// [`build_lean_textured_mesh_wgsl_with`] specialized on whether `area_lights` LTC evaluation is
/// compiled into the shader.
pub(crate) fn build_lean_textured_mesh_wgsl_for(
    solid: bool,
    coverage: bool,
    caps: MeshShaderCaps,
    area_lights: bool,
) -> String {
    let (cutout, shadow_fade, helpers) = if solid {
        (
            LEAN_TEXTURED_SOLID_ALPHA_WGSL,
            LEAN_SOLID_SHADOW_FADE_WGSL,
            "",
        )
    } else if coverage {
        (
            LEAN_TEXTURED_CUTOUT_COVERAGE_WGSL,
            LEAN_DITHER_SHADOW_FADE_WGSL,
            LEAN_CUTOUT_HELPERS_WGSL,
        )
    } else {
        (
            LEAN_TEXTURED_CUTOUT_DISCARD_WGSL,
            LEAN_DITHER_SHADOW_FADE_WGSL,
            LEAN_CUTOUT_HELPERS_WGSL,
        )
    };
    let base_vertex = if solid {
        LEAN_TEXTURED_SOLID_VERTEX_WGSL
    } else {
        LEAN_TEXTURED_VERTEX_WGSL
    };
    #[cfg(not(feature = "foliage-wind"))]
    let (header, wind_helpers, vertex) = (LEAN_SCENE_HEADER_WGSL, "", base_vertex);
    #[cfg(feature = "foliage-wind")]
    let (header, wind_helpers, vertex) = {
        use super::wind_wgsl::{WIND_HELPERS_WGSL, WIND_UNIFORM_FIELDS_WGSL};
        (
            LEAN_SCENE_HEADER_WGSL.replace(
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
    };
    let enables = wgsl_enable_directives(caps);
    let cluster_init = light_cluster_uniform_init_wgsl(caps.subgroups);
    let shared_env = if area_lights {
        LEAN_SHARED_LTC_ENV_WGSL
    } else {
        LEAN_SHARED_ENV_WGSL
    };
    let (brdf_core, frag_head, light_body, frag_mid, point_body) =
        match (caps.shader_f16, area_lights) {
            (true, true) => (
                LEAN_BRDF_CORE_F16_WGSL,
                LEAN_TEXTURED_FRAGMENT_HEAD_F16_WGSL,
                LEAN_LIGHT_BODY_F16_CS_WGSL,
                LEAN_FRAGMENT_MID_F16_WGSL,
                MESH_PLAIN_POINT_BODY_F16_WGSL,
            ),
            (true, false) => (
                LEAN_BRDF_CORE_F16_NO_LTC_WGSL,
                LEAN_TEXTURED_FRAGMENT_HEAD_F16_WGSL,
                LEAN_LIGHT_BODY_F16_NO_LTC_WGSL,
                LEAN_FRAGMENT_MID_F16_WGSL,
                MESH_PLAIN_POINT_BODY_F16_WGSL,
            ),
            (false, true) => (
                LEAN_BRDF_CORE_WGSL,
                LEAN_TEXTURED_FRAGMENT_HEAD_WGSL,
                LEAN_LIGHT_BODY_CS_WGSL,
                LEAN_FRAGMENT_MID_WGSL,
                MESH_PLAIN_POINT_BODY_WGSL,
            ),
            (false, false) => (
                LEAN_BRDF_CORE_NO_LTC_WGSL,
                LEAN_TEXTURED_FRAGMENT_HEAD_WGSL,
                LEAN_LIGHT_BODY_NO_LTC_WGSL,
                LEAN_FRAGMENT_MID_WGSL,
                MESH_PLAIN_POINT_BODY_WGSL,
            ),
        };
    format!(
        "{enables}{header}\n{LEAN_MATERIAL_GROUP_WGSL}\n{LIGHTMAP_WGSL}\n{wind_helpers}\n{vertex}\n{}\n{shared_env}\n{brdf_core}\n{LEAN_PERTURB_NORMAL_WGSL}\n{SHADOW_SAMPLING_WGSL}\n{SPOT_GOBO_WGSL}\n{LIGHT_CLUSTER_WGSL}\n{}\n{helpers}\n{}{}{frag_mid}{}{LEAN_FRAGMENT_TAIL_WGSL}",
        crate::post::TONEMAP_AGX_WGSL,
        lit_irradiance_volume_wgsl(),
        frag_head
            .replace("/*MATERIAL_SAMPLES*/", BASE_SAMPLES_WGSL)
            .replace("/*CLUSTER_MASK*/", cluster_init)
            .replace("/*ALBEDO*/", BASE_ALBEDO_WGSL)
            .replace("/*NORMAL*/", BASE_NORMAL_WGSL)
            .replace("/*CUTOUT*/", cutout)
            .replace("/*SHADOW_FADE*/", shadow_fade),
        light_prefix_loop_wgsl_with(light_body, caps.subgroups),
        lean_light_point_tail_loop_wgsl_with(point_body, caps.shader_f16),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lean_instance_attr_offsets_match_instance_data_layout() {
        assert_eq!(
            LEAN_UNTEXTURED_INSTANCE_ATTRS[0].offset,
            std::mem::offset_of!(InstanceData, pos_emissive) as u64
        );
        assert_eq!(
            LEAN_UNTEXTURED_INSTANCE_ATTRS[6].offset,
            std::mem::offset_of!(InstanceData, shadow_flags) as u64
        );
        assert_eq!(LEAN_UNTEXTURED_INSTANCE_ATTRS[6].shader_location, 9);

        assert_eq!(
            LEAN_TEXTURED_INSTANCE_ATTRS[6].offset,
            std::mem::offset_of!(InstanceData, shadow_flags) as u64
        );
        assert_eq!(
            LEAN_TEXTURED_INSTANCE_ATTRS[7].offset,
            std::mem::offset_of!(InstanceData, lightmap_transform) as u64
        );
        assert_eq!(LEAN_TEXTURED_INSTANCE_ATTRS[7].shader_location, 14);
    }

    #[test]
    fn lean_untextured_shader_omits_group1_textures_and_physical_lobes() {
        let solid = build_lean_untextured_mesh_wgsl(true);
        assert!(
            !solid.contains("/*"),
            "unreplaced template marker in lean untextured WGSL"
        );
        assert!(
            !solid.contains("@group(1)"),
            "untextured WGSL must not declare @group(1)"
        );
        assert!(
            !solid.contains("discard;"),
            "solid untextured WGSL must have zero discard statements"
        );
        for excluded in [
            "albedo_tex",
            "normal_tex",
            "roughness_tex",
            "emissive_tex",
            "ao_tex",
            "lightmap_tex",
            "transmission_grab",
            "eval_glint_direct",
            "apply_material_wetness",
            "iridescent_f0",
            "aniso_direction",
            "d_charlie_inv",
            "translucency_of",
        ] {
            assert!(
                !solid.contains(excluded),
                "lean untextured WGSL unexpectedly contains `{excluded}`"
            );
        }
    }

    #[test]
    fn lean_textured_shader_keeps_material_maps_and_omits_physical_lobes() {
        for (solid, coverage) in [(true, false), (false, false), (false, true)] {
            let src = build_lean_textured_mesh_wgsl(solid, coverage);
            assert!(
                !src.contains("/*"),
                "unreplaced template marker in lean textured WGSL"
            );
            assert!(src.contains("albedo_tex") && src.contains("lightmap_tex"));
            assert_eq!(
                !src.contains("discard;"),
                solid,
                "solid={solid} coverage={coverage} discard; statement presence mismatch"
            );
            for excluded in [
                "transmission_grab",
                "eval_glint_direct",
                "apply_material_wetness",
                "iridescent_f0",
                "aniso_direction",
                "d_charlie_inv",
                "translucency_of",
            ] {
                assert!(
                    !src.contains(excluded),
                    "lean textured WGSL unexpectedly contains `{excluded}`"
                );
            }
        }
    }

    #[test]
    fn coated_surface_instance_attrs_and_wgsl_drop_transmission_aniso_and_iridescence() {
        use super::coated::{COATED_SURFACE_INSTANCE_ATTRS, build_coated_surface_mesh_wgsl_with};

        assert_eq!(COATED_SURFACE_INSTANCE_ATTRS.len(), 10);
        assert_eq!(
            COATED_SURFACE_INSTANCE_ATTRS[7].offset,
            std::mem::offset_of!(InstanceData, physical_params) as u64
        );
        assert_eq!(
            COATED_SURFACE_INSTANCE_ATTRS[8].offset,
            std::mem::offset_of!(InstanceData, sheen_params) as u64
        );
        assert_eq!(
            COATED_SURFACE_INSTANCE_ATTRS[9].offset,
            std::mem::offset_of!(InstanceData, lightmap_transform) as u64
        );
        for (solid, coverage, detail) in [
            (true, false, false),
            (false, false, false),
            (false, true, true),
        ] {
            let src = build_coated_surface_mesh_wgsl_with(
                solid,
                coverage,
                detail,
                MeshShaderCaps::default(),
            );
            assert!(!src.contains("/*"), "unreplaced marker in coated WGSL");
            for required in [
                "apply_material_wetness",
                "eval_glint_direct_params",
                "d_charlie_inv",
            ] {
                assert!(
                    src.contains(required),
                    "coated WGSL missing `{required}` (detail={detail})"
                );
            }
            for excluded in [
                "transmission_grab",
                "iridescent_f0",
                "aniso_direction",
                "translucency_of",
                "inst_volume_iridescence",
                "inst_aniso_film",
            ] {
                assert!(
                    !src.contains(excluded),
                    "coated WGSL unexpectedly contains `{excluded}`"
                );
            }
        }
    }

    #[test]
    fn f16_and_subgroups_permutations_enforce_precision_guards_and_uniform_control_flow() {
        use super::coated::build_coated_surface_mesh_wgsl_with;
        use crate::light_clusters::wgsl_enable_directives_for_target;
        use crate::mesh::wgsl::build_mesh_wgsl_mode_with;

        assert_eq!(
            wgsl_enable_directives_for_target(MeshShaderCaps::default(), true),
            ""
        );
        assert_eq!(
            wgsl_enable_directives_for_target(MeshShaderCaps::default(), false),
            ""
        );
        let sg_only = MeshShaderCaps {
            shader_f16: false,
            subgroups: true,
        };
        assert_eq!(
            wgsl_enable_directives_for_target(sg_only, true),
            "enable subgroups;\n"
        );
        assert_eq!(
            wgsl_enable_directives_for_target(sg_only, false),
            "enable subgroups;\n"
        );
        let both = MeshShaderCaps {
            shader_f16: true,
            subgroups: true,
        };
        assert_eq!(
            wgsl_enable_directives_for_target(both, true),
            "enable f16;\nenable subgroups;\n"
        );
        assert_eq!(
            wgsl_enable_directives_for_target(both, false),
            "enable f16;\nenable subgroups;\n"
        );

        for shader_f16 in [false, true] {
            for subgroups in [false, true] {
                let caps = MeshShaderCaps {
                    shader_f16,
                    subgroups,
                };
                let shaders = [
                    (
                        "lean_untextured",
                        build_lean_untextured_mesh_wgsl_with(false, caps),
                    ),
                    (
                        "lean_textured",
                        build_lean_textured_mesh_wgsl_with(false, false, caps),
                    ),
                    (
                        "coated_detail",
                        build_coated_surface_mesh_wgsl_with(false, false, true, caps),
                    ),
                    (
                        "full_physical",
                        build_mesh_wgsl_mode_with(false, false, true, caps),
                    ),
                ];
                for (name, src) in shaders {
                    assert!(
                        !src.contains("/*"),
                        "{name} (f16={shader_f16}, sg={subgroups}) has unreplaced marker"
                    );
                    assert_eq!(src.starts_with("enable f16;\n"), shader_f16, "{name}");
                    assert_eq!(src.contains("enable subgroups;\n"), subgroups, "{name}");
                    assert_eq!(src.contains("vec3<f16>"), shader_f16, "{name}");
                    if shader_f16 {
                        assert!(
                            src.contains("0.045") && src.contains("var lo = vec3<f32>(0.0);"),
                            "{name} f16 must clamp roughness >= 0.045 and keep lo in f32"
                        );
                    }
                    assert_eq!(src.contains("subgroupOr("), subgroups, "{name}");
                    if subgroups {
                        let sg_pos = src.find("subgroupOr(").unwrap_or(usize::MAX);
                        let glow_pos = src.find("if (glow >= 0.0)").unwrap_or(usize::MAX);
                        let discard_pos = src.find("discard;").unwrap_or(usize::MAX);
                        assert!(
                            sg_pos < glow_pos && sg_pos < discard_pos,
                            "{name} subgroupOr must execute in uniform control flow ahead of glow/discard"
                        );
                    }
                }
            }
        }
    }
}
