//! Specialized WGSL fragment shaders (`f32` and `enable f16;`) for [`super::contact::OcclusionStage`].
//!
//! Specializing [`OcclusionKey`] eliminates the 64-step contact-shadow raymarcher's VGPR footprint
//! and `59 MB` `4×` MSAA depth reads whenever `ContactShadowConfig` is off (the common case when
//! `OcclusionStage` folds SSAO / VBGI into HDR color before TAA), vectorizes `2×2` bilateral AO
//! upsampling with 4-wide `exp2`, and avoids per-pixel `textureDimensions` calls via `u.params3.zw`.

use super::config::SsaoConfig;
use super::shaders::{
    FULLSCREEN_VS_WGSL, GTSO_BENT_IBL_WGSL, MULTI_BOUNCE_AO_WGSL, SSAO_DEPTH_1X_DECL,
    SSAO_DEPTH_MSAA_DECL, VBGI_RECEIVER_WGSL,
};
use crate::film::film_wgsl;

/// Ambient-occlusion mode folded by [`super::contact::OcclusionStage`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum OcclusionAoMode {
    /// Contact shadows only (`ao_enabled == false`).
    Off,
    /// Native-resolution SSAO (`1` exact `textureLoad`, zero `depth_tex` reads when `!contact`).
    FullSsao { multi_bounce: bool },
    /// Half- or quarter-resolution SSAO (`2×2` vectorized depth-aware bilateral upsample).
    BilateralSsao { multi_bounce: bool },
    /// Native-resolution bent-normal SSAO with Jiménez GTSO + bent-normal IBL steering.
    FullBentSsao { multi_bounce: bool },
    /// Half- or quarter-resolution bent-normal SSAO (`2×2` depth-aware bilateral upsample of AO +
    /// octahedral bent normal) with Jiménez GTSO + bent-normal IBL steering.
    BilateralBentSsao { multi_bounce: bool },
    /// Visibility-Bitmask SSGI (`1`-bounce indirect GI + AO).
    Vbgi { bilateral: bool, multi_bounce: bool },
}

/// Specialization key for [`super::contact::OcclusionStage`] pipelines.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct OcclusionKey {
    pub(super) contact: bool,
    pub(super) ao_mode: OcclusionAoMode,
    /// Whether the light that steers bent normals is graded by the scene's film.
    pub(super) film: bool,
}

impl OcclusionKey {
    pub(super) fn new(contact: bool, ao_enabled: bool, ssao: &SsaoConfig) -> Self {
        let ao_mode = if !ao_enabled {
            OcclusionAoMode::Off
        } else if ssao.vbgi {
            OcclusionAoMode::Vbgi {
                bilateral: ssao.is_downsampled(),
                multi_bounce: ssao.multi_bounce,
            }
        } else if ssao.bent_normals {
            if ssao.is_downsampled() {
                OcclusionAoMode::BilateralBentSsao {
                    multi_bounce: ssao.multi_bounce,
                }
            } else {
                OcclusionAoMode::FullBentSsao {
                    multi_bounce: ssao.multi_bounce,
                }
            }
        } else if ssao.is_downsampled() {
            OcclusionAoMode::BilateralSsao {
                multi_bounce: ssao.multi_bounce,
            }
        } else {
            OcclusionAoMode::FullSsao {
                multi_bounce: ssao.multi_bounce,
            }
        };
        Self {
            contact,
            ao_mode,
            film: false,
        }
    }

    /// The variant for a scene with a `film`, which differs only where bent normals steer light.
    pub(super) fn with_film(mut self, film: bool) -> Self {
        self.film = film && self.needs_bent_gtso();
        self
    }

    pub(super) fn needs_depth(self) -> bool {
        self.contact
            || matches!(
                self.ao_mode,
                OcclusionAoMode::BilateralSsao { .. }
                    | OcclusionAoMode::FullBentSsao { .. }
                    | OcclusionAoMode::BilateralBentSsao { .. }
                    | OcclusionAoMode::Vbgi { .. }
            )
    }

    fn needs_bent_gtso(self) -> bool {
        matches!(
            self.ao_mode,
            OcclusionAoMode::FullBentSsao { .. } | OcclusionAoMode::BilateralBentSsao { .. }
        )
    }

    fn needs_multi_bounce(self) -> bool {
        matches!(
            self.ao_mode,
            OcclusionAoMode::FullSsao { multi_bounce: true }
                | OcclusionAoMode::BilateralSsao { multi_bounce: true }
                | OcclusionAoMode::FullBentSsao { multi_bounce: true }
                | OcclusionAoMode::BilateralBentSsao { multi_bounce: true }
                | OcclusionAoMode::Vbgi {
                    multi_bounce: true,
                    ..
                }
        )
    }

    fn needs_vbgi_receiver(self) -> bool {
        matches!(self.ao_mode, OcclusionAoMode::Vbgi { .. })
    }
}

const OCCLUSION_HEADER_WGSL: &str = r#"
struct OcclusionUniforms {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    inv_view: mat4x4<f32>,
    viewport: vec4<f32>,
    light_dir: vec4<f32>,
    params: vec4<f32>,
    params2: vec4<f32>,
    params3: vec4<f32>,
    ibl_params: vec4<f32>,
    ambient_env: vec4<f32>,
    film: array<vec4<f32>, 19>,
};

@group(0) @binding(0) var<uniform> u: OcclusionUniforms;
@group(0) @binding(2) var color_tex: texture_2d<f32>;

fn clamp_px(px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(px, vec2<i32>(0), max_px);
}
"#;

const OCCLUSION_VIEW_Z_WGSL: &str = r#"
fn px_to_uv(px: vec2<i32>) -> vec2<f32> {
    return (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
}

fn has_oblique_occ() -> bool {
    return (abs(u.inv_proj[0].z) + abs(u.inv_proj[1].z) + abs(u.inv_proj[0].w) + abs(u.inv_proj[1].w)) > 1e-7;
}

fn fast_view_z_occ(depth: f32) -> f32 {
    let vz = depth * u.inv_proj[2].z + u.inv_proj[3].z;
    let vw = depth * u.inv_proj[2].w + u.inv_proj[3].w;
    return vz / max(vw, 1e-6);
}

fn view_z_occ(px: vec2<i32>, depth: f32) -> f32 {
    if !has_oblique_occ() {
        return fast_view_z_occ(depth);
    }
    let uv = px_to_uv(px);
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let vz = dot(vec4<f32>(u.inv_proj[0].z, u.inv_proj[1].z, u.inv_proj[2].z, u.inv_proj[3].z), ndc);
    let vw = dot(vec4<f32>(u.inv_proj[0].w, u.inv_proj[1].w, u.inv_proj[2].w, u.inv_proj[3].w), ndc);
    return vz / max(vw, 1e-6);
}
"#;

const CONTACT_RAYMARCH_WGSL: &str = r#"
fn view_pos(px: vec2<i32>, depth: f32) -> vec3<f32> {
    let uv = px_to_uv(px);
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let v = u.inv_proj * ndc;
    return v.xyz / max(v.w, 1e-6);
}

fn contact_shadow(px: vec2<i32>, d_c: f32) -> f32 {
    let p_c = view_pos(px, d_c);

    let px_l = clamp_px(px + vec2<i32>(-1, 0));
    let px_r = clamp_px(px + vec2<i32>( 1, 0));
    let px_u = clamp_px(px + vec2<i32>( 0, -1));
    let px_d = clamp_px(px + vec2<i32>( 0,  1));
    let d_l = load_depth(px_l);
    let d_r = load_depth(px_r);
    let d_u = load_depth(px_u);
    let d_d = load_depth(px_d);
    let use_r = abs(d_r - d_c) < abs(d_c - d_l);
    let use_u = abs(d_u - d_c) < abs(d_c - d_d);
    let p_x = view_pos(select(px_l, px_r, use_r), select(d_l, d_r, use_r));
    let p_y = view_pos(select(px_d, px_u, use_u), select(d_d, d_u, use_u));
    let dp_dx = select(p_c - p_x, p_x - p_c, use_r);
    let dp_dy = select(p_c - p_y, p_y - p_c, use_u);
    let raw_n = cross(dp_dx, dp_dy);
    let n_len2 = dot(raw_n, raw_n);
    if n_len2 <= 1e-14 {
        return 0.0;
    }
    let n = raw_n * inverseSqrt(n_len2);

    let l = u.light_dir.xyz;
    let ndl = dot(n, l);
    if ndl <= 0.0 {
        return 0.0;
    }

    let max_dist = u.params.x;
    let thickness = u.params.y;
    let steps = u32(clamp(u.params2.x, 1.0, 64.0));
    let step_len = max_dist / f32(steps);

    let is_persp = u.proj[3][3] < 0.5;
    let px_size = select(1.0, abs(p_c.z), is_persp) * 2.0 / (abs(u.proj[1][1]) * u.viewport.y);
    let origin = p_c + n * (px_size * 1.5);
    let min_delta = px_size * 0.5;

    let ign = fract(52.9829189 * fract(0.06711056 * f32(px.x) + 0.00583715 * f32(px.y)));
    let t0 = (0.25 + ign * 0.75) * step_len;
    let s0 = origin + l * t0;
    let ds = l * step_len;
    var clip = u.proj * vec4<f32>(s0, 1.0);
    let d_clip = u.proj * vec4<f32>(ds, 0.0);
    var sz = s0.z;
    let dsz = ds.z;
    let oblique = has_oblique_occ();
    let p2z = u.inv_proj[2].z;
    let p3z = u.inv_proj[3].z;
    let p2w = u.inv_proj[2].w;
    let p3w = u.inv_proj[3].w;
    let inv_max_dist = 1.0 / max_dist;
    let ndl_fade = smoothstep(0.0, 0.15, ndl);

    for (var i: u32 = 0u; i < steps; i = i + 1u) {
        if clip.w <= 1e-5 {
            break;
        }
        let inv_w = 1.0 / clip.w;
        let s_uv = vec2<f32>(clip.x * inv_w * 0.5 + 0.5, 0.5 - clip.y * inv_w * 0.5);
        if s_uv.x < 0.0 || s_uv.x > 1.0 || s_uv.y < 0.0 || s_uv.y > 1.0 {
            break;
        }
        let s_px = clamp_px(vec2<i32>(s_uv * u.viewport.xy));
        let s_depth = load_depth(s_px);
        if s_depth < 0.99999 {
            var s_vz: f32;
            if !oblique {
                s_vz = (s_depth * p2z + p3z) / max(s_depth * p2w + p3w, 1e-6);
            } else {
                s_vz = view_z_occ(s_px, s_depth);
            }
            let delta = s_vz - sz;
            if delta > min_delta && delta < thickness {
                let reach = (t0 + f32(i) * step_len) * inv_max_dist;
                return (1.0 - reach * reach) * ndl_fade;
            }
        }
        clip = clip + d_clip;
        sz = sz + dsz;
    }
    return 0.0;
}
"#;

const BILATERAL_SSAO_OCC_WGSL: &str = r#"
const LOG2_E_OCC: f32 = 1.44269504;

fn unpack_ao_depth_occ(texel: vec4<f32>) -> f32 {
    let channels = floor(texel.gba * 255.0 + vec3<f32>(0.5));
    return dot(channels, vec3<f32>(1.0 / 256.0, 1.0 / 65536.0, 1.0 / 16777216.0));
}

fn bilateral_upsample_ao_occ(uv: vec2<f32>, px: vec2<i32>, d_full: f32) -> f32 {
    let ao_dims_f = max(u.params3.zw, vec2<f32>(1.0));
    let max_ao = max(vec2<i32>(ao_dims_f) - vec2<i32>(1), vec2<i32>(0));
    let f = uv * ao_dims_f - vec2<f32>(0.5);
    let base = vec2<i32>(floor(f));
    let frac = clamp(f - vec2<f32>(base), vec2<f32>(0.0), vec2<f32>(1.0));

    let p00 = clamp(base, vec2<i32>(0), max_ao);
    let p10 = clamp(base + vec2<i32>(1, 0), vec2<i32>(0), max_ao);
    let p01 = clamp(base + vec2<i32>(0, 1), vec2<i32>(0), max_ao);
    let p11 = clamp(base + vec2<i32>(1, 1), vec2<i32>(0), max_ao);

    let t00 = textureLoad(ao_norm_tex, p00, 0);
    let t10 = textureLoad(ao_norm_tex, p10, 0);
    let t01 = textureLoad(ao_norm_tex, p01, 0);
    let t11 = textureLoad(ao_norm_tex, p11, 0);
    let d4 = vec4<f32>(
        unpack_ao_depth_occ(t00),
        unpack_ao_depth_occ(t10),
        unpack_ao_depth_occ(t01),
        unpack_ao_depth_occ(t11),
    );
    let ao4 = vec4<f32>(
        textureLoad(ao_tex, p00, 0).r,
        textureLoad(ao_tex, p10, 0).r,
        textureLoad(ao_tex, p01, 0).r,
        textureLoad(ao_tex, p11, 0).r,
    );

    let z_full = view_z_occ(px, d_full);
    let inv_sigma = min(u.params3.y, 1.0 / max(0.025 * abs(z_full), 1e-4));
    var z4: vec4<f32>;
    if !has_oblique_occ() {
        let p2z = u.inv_proj[2].z;
        let p3z = u.inv_proj[3].z;
        let p2w = u.inv_proj[2].w;
        let p3w = u.inv_proj[3].w;
        z4 = (d4 * p2z + vec4<f32>(p3z)) / max(d4 * p2w + vec4<f32>(p3w), vec4<f32>(1e-6));
    } else {
        z4 = vec4<f32>(
            view_z_occ(px, d4.x),
            view_z_occ(px, d4.y),
            view_z_occ(px, d4.z),
            view_z_occ(px, d4.w),
        );
    }
    let wx0 = 1.0 - frac.x;
    let wy0 = 1.0 - frac.y;
    let bilin4 = vec4<f32>(wx0 * wy0, frac.x * wy0, wx0 * frac.y, frac.x * frac.y);
    let dz_log2 = max(-abs(z4 - vec4<f32>(z_full)) * (inv_sigma * LOG2_E_OCC), vec4<f32>(-24.0));
    let w4 = select(vec4<f32>(0.0), bilin4 * exp2(dz_log2), d4 < vec4<f32>(0.99999));
    let sum_w = dot(w4, vec4<f32>(1.0));
    if sum_w > 1e-5 {
        return dot(ao4, w4) / sum_w;
    }
    return textureSampleLevel(ao_tex, lin_sampler, uv, 0.0).r;
}
"#;

const BILATERAL_VBGI_OCC_WGSL: &str = r#"
const LOG2_E_OCC: f32 = 1.44269504;

fn bilateral_vbgi_tap_weight(
    nd: vec4<f32>,
    z_full: f32,
    neg_inv_sigma_log2: f32,
    n_ref: vec3<f32>,
    has_ref: bool,
    bilin_w: f32,
) -> f32 {
    if nd.w >= -1e-4 {
        return 0.0;
    }
    var w_norm = 1.0;
    if has_ref {
        let d_n = clamp(dot(nd.xyz, n_ref), 0.0, 1.0);
        let d_n2 = d_n * d_n;
        w_norm = d_n2 * d_n2;
    }
    return bilin_w * exp2(max(abs(nd.w - z_full) * neg_inv_sigma_log2, -24.0)) * w_norm;
}

fn bilateral_upsample_vbgi_occ(uv: vec2<f32>, px: vec2<i32>, d_full: f32) -> vec4<f32> {
    let z_full = view_z_occ(px, d_full);
    let ao_dims_f = max(u.params3.zw, vec2<f32>(1.0));
    let max_ao = max(vec2<i32>(ao_dims_f) - vec2<i32>(1), vec2<i32>(0));
    let f = uv * ao_dims_f - vec2<f32>(0.5);
    let base = vec2<i32>(floor(f));
    let frac = clamp(f - vec2<f32>(base), vec2<f32>(0.0), vec2<f32>(1.0));
    let neg_inv_sigma_log2 = -min(u.params3.y, 1.0 / max(0.025 * abs(z_full), 1e-4)) * LOG2_E_OCC;

    let p00 = clamp(base, vec2<i32>(0), max_ao);
    let p10 = clamp(base + vec2<i32>(1, 0), vec2<i32>(0), max_ao);
    let p01 = clamp(base + vec2<i32>(0, 1), vec2<i32>(0), max_ao);
    let p11 = clamp(base + vec2<i32>(1, 1), vec2<i32>(0), max_ao);

    let nd00 = textureLoad(ao_norm_tex, p00, 0);
    let nd10 = textureLoad(ao_norm_tex, p10, 0);
    let nd01 = textureLoad(ao_norm_tex, p01, 0);
    let nd11 = textureLoad(ao_norm_tex, p11, 0);

    var best_dz = 1e9;
    var n_ref = vec3<f32>(0.0, 0.0, 1.0);
    var has_ref = false;
    if nd00.w < -1e-4 {
        best_dz = abs(nd00.w - z_full);
        n_ref = nd00.xyz;
        has_ref = true;
    }
    if nd10.w < -1e-4 {
        let dz = abs(nd10.w - z_full);
        if dz < best_dz {
            best_dz = dz;
            n_ref = nd10.xyz;
            has_ref = true;
        }
    }
    if nd01.w < -1e-4 {
        let dz = abs(nd01.w - z_full);
        if dz < best_dz {
            best_dz = dz;
            n_ref = nd01.xyz;
            has_ref = true;
        }
    }
    if nd11.w < -1e-4 {
        let dz = abs(nd11.w - z_full);
        if dz < best_dz {
            n_ref = nd11.xyz;
            has_ref = true;
        }
    }

    let wx0 = 1.0 - frac.x;
    let wy0 = 1.0 - frac.y;
    let w00 = bilateral_vbgi_tap_weight(nd00, z_full, neg_inv_sigma_log2, n_ref, has_ref, wx0 * wy0);
    let w10 = bilateral_vbgi_tap_weight(nd10, z_full, neg_inv_sigma_log2, n_ref, has_ref, frac.x * wy0);
    let w01 = bilateral_vbgi_tap_weight(nd01, z_full, neg_inv_sigma_log2, n_ref, has_ref, wx0 * frac.y);
    let w11 = bilateral_vbgi_tap_weight(nd11, z_full, neg_inv_sigma_log2, n_ref, has_ref, frac.x * frac.y);

    var sum_val = vec4<f32>(0.0);
    if w00 > 0.0 { sum_val += textureLoad(ao_tex, p00, 0) * w00; }
    if w10 > 0.0 { sum_val += textureLoad(ao_tex, p10, 0) * w10; }
    if w01 > 0.0 { sum_val += textureLoad(ao_tex, p01, 0) * w01; }
    if w11 > 0.0 { sum_val += textureLoad(ao_tex, p11, 0) * w11; }
    let sum_w = w00 + w10 + w01 + w11;
    if sum_w > 1e-5 {
        return sum_val / sum_w;
    }
    return textureSampleLevel(ao_tex, lin_sampler, uv, 0.0);
}
"#;

/// The film functions [`GTSO_BENT_IBL_WGSL`] calls, for a scene without a film. A film on a mere
/// branch would change how a compiler rounds the bilateral upsample, and with it pixels at depth
/// edges of scenes that have none.
const NO_FILM_WGSL: &str = r#"
fn film_at(world_pos: vec3<f32>) -> vec2<f32> { return vec2<f32>(0.0, 1.0); }
fn film_filter(factor: vec3<f32>, at: vec2<f32>) -> vec3<f32> { return factor; }
fn film_grade(rgb: vec3<f32>, at: vec2<f32>) -> vec3<f32> { return rgb; }
"#;

pub(super) fn build_occlusion_wgsl(key: OcclusionKey, msaa: bool) -> String {
    let mut src = String::with_capacity(3072);
    src.push_str(FULLSCREEN_VS_WGSL);
    src.push('\n');
    if key.needs_depth() {
        src.push_str(if msaa {
            SSAO_DEPTH_MSAA_DECL
        } else {
            SSAO_DEPTH_1X_DECL
        });
        src.push('\n');
    }
    src.push_str(OCCLUSION_HEADER_WGSL);

    if key.ao_mode != OcclusionAoMode::Off {
        src.push_str("@group(0) @binding(3) var ao_tex: texture_2d<f32>;\n");
    }
    if matches!(
        key.ao_mode,
        OcclusionAoMode::BilateralSsao { .. }
            | OcclusionAoMode::FullBentSsao { .. }
            | OcclusionAoMode::BilateralBentSsao { .. }
            | OcclusionAoMode::Vbgi { .. }
    ) {
        src.push_str("@group(0) @binding(4) var lin_sampler: sampler;\n");
    }
    if matches!(
        key.ao_mode,
        OcclusionAoMode::BilateralSsao { .. }
            | OcclusionAoMode::FullBentSsao { .. }
            | OcclusionAoMode::BilateralBentSsao { .. }
            | OcclusionAoMode::Vbgi {
                bilateral: true,
                ..
            }
    ) {
        src.push_str("@group(0) @binding(5) var ao_norm_tex: texture_2d<f32>;\n");
    }
    if key.needs_bent_gtso() {
        src.push_str(
            "@group(0) @binding(6) var ibl_irr_tex: texture_cube<f32>;\n\
             @group(0) @binding(7) var ibl_pref_tex: texture_cube<f32>;\n",
        );
    }

    if key.needs_multi_bounce() {
        src.push_str(MULTI_BOUNCE_AO_WGSL);
        src.push('\n');
    }
    if key.needs_vbgi_receiver() {
        src.push_str(VBGI_RECEIVER_WGSL);
        src.push('\n');
    }
    if key.needs_depth() {
        src.push_str(OCCLUSION_VIEW_Z_WGSL);
        src.push('\n');
    }
    if key.contact {
        src.push_str(CONTACT_RAYMARCH_WGSL);
        src.push('\n');
    }
    match key.ao_mode {
        OcclusionAoMode::BilateralSsao { .. } => {
            src.push_str(BILATERAL_SSAO_OCC_WGSL);
            src.push('\n');
        }
        OcclusionAoMode::FullBentSsao { .. } | OcclusionAoMode::BilateralBentSsao { .. } => {
            src.push_str(BILATERAL_SSAO_OCC_WGSL);
            src.push('\n');
            if key.film {
                src.push_str(&film_wgsl("u.film"));
            } else {
                src.push_str(NO_FILM_WGSL);
            }
            src.push_str(GTSO_BENT_IBL_WGSL);
            src.push('\n');
        }
        OcclusionAoMode::Vbgi {
            bilateral: true, ..
        } => {
            src.push_str(BILATERAL_VBGI_OCC_WGSL);
            src.push('\n');
        }
        _ => {}
    }

    if key.needs_bent_gtso() {
        src.push_str(
            "@fragment\nfn fs_occlusion(in: FsOut) -> @location(0) vec4<f32> {\n    \
             let px = clamp_px(vec2<i32>(in.position.xy));\n    \
             let color = textureLoad(color_tex, px, 0);\n    \
             let rgb = max(color.rgb, vec3<f32>(0.0));\n    \
             let d_c = load_depth(px);\n    \
             if d_c >= 0.99999 {\n        \
                 return vec4<f32>(rgb, color.a);\n    \
             }\n",
        );
        match key.ao_mode {
            OcclusionAoMode::FullBentSsao { multi_bounce } => {
                src.push_str(
                    "    let ao_s = textureLoad(ao_tex, px, 0);\n    \
                     let ao = ao_s.r;\n    \
                     let bent_v = oct_decode_bent(ao_s.gb);\n",
                );
                if multi_bounce {
                    src.push_str(
                        "    let diff_vis = multi_bounce_ao(ao, estimate_hdr_albedo(rgb));\n",
                    );
                } else {
                    src.push_str("    let diff_vis = vec3<f32>(ao);\n");
                }
            }
            OcclusionAoMode::BilateralBentSsao { multi_bounce } => {
                src.push_str(
                    "    let ao_b = bilateral_upsample_ao_bent_occ(in.uv, px, d_c);\n    \
                     let ao = ao_b.x;\n    \
                     let bent_v = ao_b.yzw;\n",
                );
                if multi_bounce {
                    src.push_str(
                        "    let diff_vis = multi_bounce_ao(ao, estimate_hdr_albedo(rgb));\n",
                    );
                } else {
                    src.push_str("    let diff_vis = vec3<f32>(ao);\n");
                }
            }
            _ => unreachable!(),
        }
        if key.contact {
            src.push_str("    let contact_vis = 1.0 - u.params.z * contact_shadow(px, d_c);\n");
        } else {
            src.push_str("    let contact_vis = 1.0;\n");
        }
        src.push_str(
            "    let out_rgb = apply_gtso_and_bent_ibl(rgb, px, d_c, ao, diff_vis, bent_v, contact_vis);\n    \
             return vec4<f32>(out_rgb, color.a);\n}\n",
        );
        return src;
    }

    src.push_str(
        "@fragment\nfn fs_occlusion(in: FsOut) -> @location(0) vec4<f32> {\n    \
         let px = clamp_px(vec2<i32>(in.position.xy));\n    \
         let color = textureLoad(color_tex, px, 0);\n    \
         let rgb = max(color.rgb, vec3<f32>(0.0));\n    \
         var visibility = vec3<f32>(1.0);\n",
    );
    if key.needs_vbgi_receiver() {
        src.push_str("    var gi_bounce = vec3<f32>(0.0);\n");
    }

    if key.needs_depth() {
        src.push_str("    let d_c = load_depth(px);\n    if d_c < 0.99999 {\n");
        match key.ao_mode {
            OcclusionAoMode::Off
            | OcclusionAoMode::FullBentSsao { .. }
            | OcclusionAoMode::BilateralBentSsao { .. } => {}
            OcclusionAoMode::FullSsao { multi_bounce } => {
                src.push_str("        let ao = textureLoad(ao_tex, px, 0).r;\n");
                if multi_bounce {
                    src.push_str(
                        "        visibility = multi_bounce_ao(ao, estimate_hdr_albedo(rgb));\n",
                    );
                } else {
                    src.push_str("        visibility = vec3<f32>(ao);\n");
                }
            }
            OcclusionAoMode::BilateralSsao { multi_bounce } => {
                src.push_str("        let ao = bilateral_upsample_ao_occ(in.uv, px, d_c);\n");
                if multi_bounce {
                    src.push_str(
                        "        visibility = multi_bounce_ao(ao, estimate_hdr_albedo(rgb));\n",
                    );
                } else {
                    src.push_str("        visibility = vec3<f32>(ao);\n");
                }
            }
            OcclusionAoMode::Vbgi {
                bilateral,
                multi_bounce,
            } => {
                if bilateral {
                    src.push_str(
                        "        let vbgi_val = bilateral_upsample_vbgi_occ(in.uv, px, d_c);\n",
                    );
                } else {
                    src.push_str(
                        "        let vbgi_val = textureSampleLevel(ao_tex, lin_sampler, in.uv, 0.0);\n",
                    );
                }
                src.push_str(
                    "        let ao_val = clamp(vbgi_val.a, 0.0, 1.0);\n        \
                     let gi_rgb = max(vbgi_val.rgb, vec3<f32>(0.0));\n",
                );
                if multi_bounce {
                    src.push_str(
                        "        visibility = multi_bounce_ao(ao_val, estimate_hdr_albedo(rgb));\n",
                    );
                } else {
                    src.push_str("        visibility = vec3<f32>(ao_val);\n");
                }
                src.push_str(
                    "        gi_bounce = vbgi_receiver_albedo(rgb) * gi_rgb * max(u.params2.w, 0.0);\n",
                );
            }
        }
        if key.contact {
            src.push_str(
                "        visibility = visibility * (1.0 - u.params.z * contact_shadow(px, d_c));\n",
            );
        }
        src.push_str("    }\n");
    } else if let OcclusionAoMode::FullSsao { multi_bounce } = key.ao_mode {
        // Native-resolution SSAO without contact shadows: `ao_tex` already equals `1.0` on sky
        // pixels, so a single exact `textureLoad` avoids touching the 4x MSAA depth buffer.
        src.push_str("    let ao = textureLoad(ao_tex, px, 0).r;\n");
        if multi_bounce {
            src.push_str("    visibility = multi_bounce_ao(ao, estimate_hdr_albedo(rgb));\n");
        } else {
            src.push_str("    visibility = vec3<f32>(ao);\n");
        }
    }

    src.push_str(
        "    let lum = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));\n    \
         let shield = clamp((lum - 1.0) * 0.5, 0.0, 1.0);\n",
    );
    if key.needs_vbgi_receiver() {
        src.push_str(
            "    return vec4<f32>(rgb * mix(visibility, vec3<f32>(1.0), shield) + gi_bounce, color.a);\n}\n",
        );
    } else {
        src.push_str(
            "    return vec4<f32>(rgb * mix(visibility, vec3<f32>(1.0), shield), color.a);\n}\n",
        );
    }
    src
}

#[cfg(test)]
mod tests {
    use wgpu::naga::front::wgsl;
    use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

    use super::*;

    #[test]
    fn all_specialized_occlusion_wgsl_variants_validate() {
        let ao_modes = [
            OcclusionAoMode::Off,
            OcclusionAoMode::FullSsao {
                multi_bounce: false,
            },
            OcclusionAoMode::FullSsao { multi_bounce: true },
            OcclusionAoMode::BilateralSsao {
                multi_bounce: false,
            },
            OcclusionAoMode::BilateralSsao { multi_bounce: true },
            OcclusionAoMode::FullBentSsao {
                multi_bounce: false,
            },
            OcclusionAoMode::FullBentSsao { multi_bounce: true },
            OcclusionAoMode::BilateralBentSsao {
                multi_bounce: false,
            },
            OcclusionAoMode::BilateralBentSsao { multi_bounce: true },
            OcclusionAoMode::Vbgi {
                bilateral: false,
                multi_bounce: false,
            },
            OcclusionAoMode::Vbgi {
                bilateral: false,
                multi_bounce: true,
            },
            OcclusionAoMode::Vbgi {
                bilateral: true,
                multi_bounce: false,
            },
            OcclusionAoMode::Vbgi {
                bilateral: true,
                multi_bounce: true,
            },
        ];
        for msaa in [false, true] {
            for contact in [false, true] {
                for (ao_mode, film) in ao_modes.iter().flat_map(|&m| [(m, false), (m, true)]) {
                    let key = OcclusionKey {
                        contact,
                        ao_mode,
                        film: false,
                    }
                    .with_film(film);
                    let src = build_occlusion_wgsl(key, msaa);
                    let module = wgsl::parse_str(&src)
                        .unwrap_or_else(|e| panic!("{key:?} msaa={msaa} parse error: {e}"));
                    Validator::new(ValidationFlags::all(), Capabilities::empty())
                        .validate(&module)
                        .unwrap_or_else(|e| panic!("{key:?} msaa={msaa} validation error: {e:?}"));
                }
            }
        }
    }
}
