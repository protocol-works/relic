//! Mixed-precision (`enable f16;`) fragment stage for [`crate::mesh::MeshShadingProfile::FullPhysical`]
//! (`transmission`, `translucency`, `anisotropy`, `iridescence`, `shadow_catcher`, plus clearcoat,
//! wetness, sheen, glints, and optional `@group(2)` surface detail).
//!
//! Keeps `world_pos`, shadow coordinates, `view_proj` screen-space refraction projection, texture
//! UVs, lightmap UVs, and the multi-light radiance accumulator `lo` strictly in `f32`, clamps
//! `roughness >= 0.045`, and evaluates `BrdfSurface` vectors (`n`, `v`, `h`, `f0`, `albedo_diff`,
//! `sheen_scaled`, `aniso_t`, `aniso_b`) and per-light BRDF terms in `f16` / `vec3<f16>`.

use crate::irradiance_volume::lit_irradiance_volume_wgsl;
use crate::light_clusters::{
    LIGHT_CLUSTER_WGSL, light_cluster_uniform_init_wgsl, light_point_tail_loop_wgsl_with,
    light_prefix_loop_wgsl_with,
};

use crate::mesh::glint_wgsl::GLINT_CORE_WGSL;
use crate::mesh::lean_wgsl::brdf::{
    LEAN_PERTURB_NORMAL_WGSL, LEAN_SHARED_LTC_ENV_WGSL, MESH_PLAIN_POINT_BODY_F16_WGSL,
};
use crate::mesh::lighting_ext_wgsl::LIGHTING_EXT_WGSL;
use crate::mesh::lightmap_wgsl::LIGHTMAP_WGSL;
use crate::mesh::physical_wgsl::ltc_wgsl::{
    ltc_coated_surface_evals_f16_literal, ltc_physical_light_dispatch_literal,
};
use crate::mesh::shadow_wgsl::SHADOW_SAMPLING_WGSL;

const FULL_PHYSICAL_EXT_F16_WGSL: &str = r#"
fn aniso_direction(
    n: vec3<f32>,
    dp1: vec3<f32>,
    dp2: vec3<f32>,
    duv1: vec2<f32>,
    duv2: vec2<f32>,
    dir: vec2<f32>,
) -> vec3<f32> {
    let det = duv1.x * duv2.y - duv1.y * duv2.x;
    let sign_det = select(-1.0, 1.0, det >= 0.0);
    let pu = (dp1 * duv2.y - dp2 * duv1.y) * sign_det;
    let pv = (dp2 * duv1.x - dp1 * duv2.x) * sign_det;
    var t = pu - n * dot(n, pu);
    let len2 = dot(t, t);
    if ((abs(det) > 1e-12) && (len2 > 1e-12)) {
        t = t * inverseSqrt(len2);
    } else {
        let axis = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.9);
        t = normalize(axis - n * dot(axis, n));
    }
    var b = cross(n, t);
    if (dot(b, pv) < 0.0) {
        b = -b;
    }
    return normalize(t * dir.x + b * dir.y);
}

fn irid_sensitivity(opd: f32, shift: vec3<f32>) -> vec3<f32> {
    let phase = 2.0 * PI * opd * 1.0e-9;
    let val = vec3<f32>(5.4856e-13, 4.4201e-13, 5.2481e-13);
    let pos = vec3<f32>(1.6810e+06, 1.7953e+06, 2.2084e+06);
    let vr = vec3<f32>(4.3278e+09, 9.3046e+09, 6.6121e+09);
    var xyz = val * sqrt(2.0 * PI * vr) * cos(pos * phase + shift) * exp(-(phase * phase) * vr);
    xyz.x += 9.7470e-14 * sqrt(2.0 * PI * 4.5282e+09) * cos(2.2399e+06 * phase + shift.x)
        * exp(-4.5282e+09 * phase * phase);
    xyz = xyz / 1.0685e-7;
    return mat3x3<f32>(
        vec3<f32>(3.2404542, -0.9692660, 0.0556434),
        vec3<f32>(-1.5371385, 1.8760108, -0.2040259),
        vec3<f32>(-0.4985314, 0.0415560, 1.0572252),
    ) * xyz;
}

fn irid_airy_polarized(
    r12: f32,
    phi21: f32,
    r23: vec3<f32>,
    phi23: vec3<f32>,
    opd: f32,
) -> vec3<f32> {
    let t121 = 1.0 - r12;
    let r123 = clamp(vec3<f32>(r12) * r23, vec3<f32>(1e-7), vec3<f32>(0.9999));
    let root_r123 = sqrt(r123);
    let rs = (t121 * t121) * r23 / (vec3<f32>(1.0) - r123);
    let phi = vec3<f32>(phi21) + phi23;

    var refl = vec3<f32>(r12) + rs;
    var cm = rs - vec3<f32>(t121);
    for (var m: i32 = 1; m <= 3; m = m + 1) {
        cm = cm * root_r123;
        refl += cm * (2.0 * irid_sensitivity(f32(m) * opd, f32(m) * phi));
    }
    return refl;
}

fn eval_iridescence_airy(
    cos_theta1: f32,
    film_ior_in: f32,
    thickness_nm: f32,
    base_f0: vec3<f32>,
    metallic: f32,
) -> vec3<f32> {
    let cos1 = clamp(cos_theta1, 0.0, 1.0);
    let eta2 = max(mix(1.0, film_ior_in, smoothstep(0.0, 0.03, thickness_nm)), 1.0);
    let sin2_sq = (1.0 - cos1 * cos1) / (eta2 * eta2);
    if (sin2_sq >= 1.0) {
        return vec3<f32>(1.0);
    }
    let cos2 = sqrt(max(1.0 - sin2_sq, 0.0));

    let num21_s = eta2 * cos2 - cos1;
    let den21_s = max(eta2 * cos2 + cos1, 1e-6);
    let r21_s = num21_s / den21_s;
    let r12_s = clamp(r21_s * r21_s, 0.0, 1.0);
    let phi21_s = select(0.0, PI, r21_s < 0.0);

    let num21_p = eta2 * cos1 - cos2;
    let den21_p = max(eta2 * cos1 + cos2, 1e-6);
    let r21_p = num21_p / den21_p;
    let r12_p = clamp(r21_p * r21_p, 0.0, 1.0);
    let phi21_p = select(0.0, PI, r21_p < 0.0);

    let f0_c = clamp(base_f0, vec3<f32>(0.0), vec3<f32>(0.9995));
    let root_f0 = sqrt(f0_c);
    let eta_d = (vec3<f32>(1.0) + root_f0) / max(vec3<f32>(1.0) - root_f0, vec3<f32>(1e-4));
    let eta_m = min(eta_d, vec3<f32>(1.0) + 0.85 * root_f0);
    let eta3 = mix(eta_d, eta_m, clamp(metallic, 0.0, 1.0));
    let e3_p1 = eta3 + vec3<f32>(1.0);
    let e3_m1 = eta3 - vec3<f32>(1.0);
    let kappa3_sq = max(
        (f0_c * (e3_p1 * e3_p1) - (e3_m1 * e3_m1)) / max(vec3<f32>(1.0) - f0_c, vec3<f32>(1e-4)),
        vec3<f32>(0.0),
    );
    let kappa3 = sqrt(kappa3_sq);

    let eta2_sin2_sq = (eta2 * eta2) * sin2_sq;
    let e3_sq = eta3 * eta3;
    let t0 = e3_sq - kappa3_sq - vec3<f32>(eta2_sin2_sq);
    let two_e3_k3 = 2.0 * eta3 * kappa3;
    let ab2 = sqrt(max(t0 * t0 + two_e3_k3 * two_e3_k3, vec3<f32>(0.0)));
    let a = sqrt(max(0.5 * (ab2 + t0), vec3<f32>(0.0)));
    let b = sqrt(max(0.5 * (ab2 - t0), vec3<f32>(0.0)));

    let e2_c2 = vec3<f32>(eta2 * cos2);
    let e2_c2_sq = e2_c2 * e2_c2;
    let ds_m = e2_c2 - a;
    let ds_p = e2_c2 + a;
    let r23_s = clamp((ds_m * ds_m + b * b) / max(ds_p * ds_p + b * b, vec3<f32>(1e-12)), vec3<f32>(0.0), vec3<f32>(1.0));
    let phi23_s = atan2(-2.0 * b * e2_c2, e2_c2_sq - ab2);

    let pr = eta2 * a;
    let pi_v = eta2 * b;
    let qr = (e3_sq - kappa3_sq) * cos2;
    let qi = two_e3_k3 * cos2;
    let dp_mr = pr - qr;
    let dp_mi = pi_v - qi;
    let dp_pr = pr + qr;
    let dp_pi = pi_v + qi;
    let r23_p = clamp(
        (dp_mr * dp_mr + dp_mi * dp_mi) / max(dp_pr * dp_pr + dp_pi * dp_pi, vec3<f32>(1e-12)),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    let re_p = (pr * pr + pi_v * pi_v) - (qr * qr + qi * qi);
    let im_p = 2.0 * (pi_v * qr - pr * qi);
    let phi23_p = atan2(im_p, re_p);

    let opd = 2.0 * eta2 * thickness_nm * cos2;
    let refl_s = irid_airy_polarized(r12_s, phi21_s, r23_s, phi23_s, opd);
    let refl_p = irid_airy_polarized(r12_p, phi21_p, r23_p, phi23_p, opd);
    return clamp(0.5 * (refl_s + refl_p), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn translucency_of(volume: vec3<f32>, thickness: f32) -> vec3<f32> {
    if (thickness >= 0.0) {
        return vec3<f32>(0.0);
    }
    return clamp(volume, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn lit_side_normal(geom_n: vec3<f32>, l: vec3<f32>, translucent: bool) -> vec3<f32> {
    if (translucent && (dot(geom_n, l) < 0.0)) {
        return -geom_n;
    }
    return geom_n;
}

fn translucent_lobe_h(ndotl: f16) -> f16 {
    let wrap = 0.25h;
    return clamp((wrap - ndotl) * 0.64h, 0.0h, 1.0h);
}

fn translucent_ambient(n: vec3<f32>, world_pos: vec3<f32>, hemi_back: vec3<f32>) -> vec3<f32> {
    let back = -n;
    let ibl_intensity = u.ibl_params.x;
    var light = hemi_back + irradiance_volume_light(world_pos, back);
    if (ibl_intensity > 0.0) {
        let rot = rotate_env_y(back, u.ibl_params.y, u.ibl_params.z);
        light += textureSampleLevel(ibl_irradiance, ibl_sampler, rot, 0.0).rgb * ibl_intensity
            + u.ambient.rgb * u.ambient.w;
    } else {
        let hemi = mix(vec3<f32>(0.32, 0.30, 0.28), vec3<f32>(0.88, 0.92, 1.0), back.y * 0.5 + 0.5);
        light += hemi * u.ambient.rgb * u.ambient.w;
    }
    return light;
}
"#;

const FULL_PHYSICAL_HEAD_F16_WGSL: &str = concat!(
    r#"
fn pow5_h(x: f16) -> f16 {
    let x2 = x * x;
    return x2 * x2 * x;
}

fn f_schlick_h(cos_theta: f16, f0: vec3<f16>) -> vec3<f16> {
    return f0 + (vec3<f16>(1.0h) - f0) * pow5_h(clamp(1.0h - cos_theta, 0.0h, 1.0h));
}

fn f_schlick_roughness_h(cos_theta: f16, f0: vec3<f16>, roughness: f16) -> vec3<f16> {
    let max_f = max(vec3<f16>(1.0h - roughness), f0);
    return f0 + (max_f - f0) * pow5_h(clamp(1.0h - cos_theta, 0.0h, 1.0h));
}

fn d_charlie_inv_h(ndoth: f16, inv_alpha: f16) -> f16 {
    let sin2h = max(1.0h - ndoth * ndoth, 0.0078125h);
    return (2.0h + inv_alpha) * pow(sin2h, inv_alpha * 0.5h) * 0.15915494h;
}

fn v_neubelt_h(ndotv: f16, ndotl: f16) -> f16 {
    return 1.0h / max(4.0h * (ndotl + ndotv - ndotl * ndotv), 1e-3h);
}

fn specular_aa_roughness(raw_roughness: f32, dn1: vec3<f32>, dn2: vec3<f32>) -> f32 {
    // Tokuyoshi & Kaplanyan: the shading normal's screen-space variance widens the GGX lobe
    // in alpha^2 space (alpha = roughness^2), capped at kappa = 0.18 per pixel.
    let kernel_alpha2 = min(0.5 * (dot(dn1, dn1) + dot(dn2, dn2)), 0.18);
    if (kernel_alpha2 <= 1e-8) {
        return raw_roughness;
    }
    let alpha = raw_roughness * raw_roughness;
    return clamp(sqrt(sqrt(alpha * alpha + kernel_alpha2)), 0.045, 1.0);
}

struct BrdfSurface {
    n: vec3<f16>,
    v: vec3<f16>,
    albedo_diff: vec3<f16>,
    f0: vec3<f16>,
    ndotv: f16,
    k_direct: f16,
    vis_v: f16,
    clearcoat: f16,
    cc_alpha: f16,
    cc_inv_alpha: f16,
    cc_k_direct: f16,
    vis_v_cc: f16,
    sheen_scaled: vec3<f16>,
    sheen_inv_alpha: f16,
    aniso_strength: f16,
    aniso_t: vec3<f16>,
    aniso_b: vec3<f16>,
    aniso_at: f16,
    aniso_ab: f16,
    base_f0: vec3<f16>,
    metallic: f16,
    irid_factor: f16,
    irid_ior: f32,
    irid_thickness_nm: f32,
    ms_k: f16,
};

fn build_brdf_surface_h(
    n: vec3<f16>,
    v: vec3<f16>,
    ndotv: f16,
    albedo: vec3<f16>,
    f0: vec3<f16>,
    metallic: f16,
    roughness: f16,
    diffuse_loss: f16,
    clearcoat: f16,
    cc_rough: f16,
    sheen_rgb: vec3<f16>,
    sheen_rough: f16,
    ms_k: f16,
) -> BrdfSurface {
    let r_c = max(roughness, 0.045h);
    let alpha = max(r_c * r_c, 0.002025h);
    let r1 = r_c + 1.0h;
    let k_direct = (r1 * r1) * 0.125h;
    let active_cc = select(0.0h, clearcoat, clearcoat > 1e-3h);
    var cc_alpha = 0.002025h;
    var cc_inv_alpha = 493.8h;
    var cc_k_direct = 0.1365h;
    var vis_v_cc = 1.0h;
    if (active_cc > 0.0h) {
        let cc_rc = max(cc_rough, 0.045h);
        cc_alpha = max(cc_rc * cc_rc, 0.002025h);
        cc_inv_alpha = 1.0h / cc_alpha;
        let cc_r1 = cc_rc + 1.0h;
        cc_k_direct = (cc_r1 * cc_r1) * 0.125h;
        vis_v_cc = 1.0h / (ndotv * (1.0h - cc_k_direct) + cc_k_direct);
    }
    let has_sheen = max(sheen_rgb.x, max(sheen_rgb.y, sheen_rgb.z)) > 1e-3h;
    var sheen_inv_alpha = 0.0h;
    if (has_sheen) {
        let sr = max(sheen_rough, 0.045h);
        sheen_inv_alpha = 1.0h / max(sr * sr, 0.002025h);
    }
    var surf: BrdfSurface;
    surf.n = n;
    surf.v = v;
    surf.albedo_diff = albedo * ((1.0h - metallic) * (1.0h - diffuse_loss) * 0.31830989h);
    surf.f0 = f0;
    surf.ndotv = ndotv;
    surf.k_direct = k_direct;
    surf.vis_v = 1.0h / (ndotv * (1.0h - k_direct) + k_direct);
    surf.clearcoat = active_cc;
    surf.cc_alpha = cc_alpha;
    surf.cc_inv_alpha = cc_inv_alpha;
    surf.cc_k_direct = cc_k_direct;
    surf.vis_v_cc = vis_v_cc;
    surf.sheen_scaled = select(vec3<f16>(0.0h), (1.0h - metallic) * sheen_rgb, has_sheen);
    surf.sheen_inv_alpha = sheen_inv_alpha;
    surf.aniso_strength = 0.0h;
    surf.aniso_t = vec3<f16>(0.0h);
    surf.aniso_b = vec3<f16>(0.0h);
    surf.aniso_at = alpha;
    surf.aniso_ab = alpha;
    surf.base_f0 = f0;
    surf.metallic = metallic;
    surf.irid_factor = 0.0h;
    surf.irid_ior = 1.3;
    surf.irid_thickness_nm = 0.0;
    surf.ms_k = ms_k;
    return surf;
}

fn brdf_with_anisotropy_h(
    surf_in: BrdfSurface,
    t: vec3<f32>,
    strength: f32,
    roughness: f32,
) -> BrdfSurface {
    var surf = surf_in;
    let alpha = max(roughness * roughness, 0.002025);
    let t_h = vec3<f16>(t);
    surf.aniso_strength = f16(strength);
    surf.aniso_t = t_h;
    surf.aniso_b = cross(surf.n, t_h);
    surf.aniso_at = f16(mix(alpha, 1.0, strength * strength));
    surf.aniso_ab = f16(alpha);
    return surf;
}

fn aniso_reflection_h(surf: BrdfSurface, roughness: f32) -> vec3<f32> {
    let b_f = vec3<f32>(surf.aniso_b);
    let v_f = vec3<f32>(surf.v);
    let n_f = vec3<f32>(surf.n);
    let aniso_tangent = cross(b_f, v_f);
    let aniso_normal = cross(aniso_tangent, b_f);
    let bend = 1.0 - f32(surf.aniso_strength) * (1.0 - roughness);
    let bend2 = bend * bend;
    let bent = normalize(mix(aniso_normal, n_f, bend2 * bend2));
    return reflect(-v_f, bent);
}

fn eval_direct_brdf_h(
    surf: BrdfSurface,
    l: vec3<f16>,
    ndotl: f16,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let s = surf.v + l;
    let s2 = max(dot(s, s), 1e-6h);
    let inv_s = inverseSqrt(s2);
    let h = s * inv_s;
    let ndoth = max(dot(surf.n, h), 0.0h);
    let vdoth = clamp(0.5h * s2 * inv_s, 0.0h, 1.0h);
    let nxh = cross(surf.n, h);
    let nxh2 = dot(nxh, nxh);
    let ndoth2 = ndoth * ndoth;

    var kv = 0.0h;
    var kl = 0.0h;
    if (surf.aniso_strength > 0.0h) {
        let at = f32(surf.aniso_at);
        let ab = f32(surf.aniso_ab);
        let a2 = at * ab;
        let af = vec3<f32>(
            ab * f32(dot(surf.aniso_t, h)),
            at * f32(dot(surf.aniso_b, h)),
            a2 * f32(ndoth),
        );
        let w = a2 / max(dot(af, af), 1e-20);
        let k = f16(min(sqrt(a2) * w * 0.28209479, 250.0));
        let vis_l = 1.0h / (ndotl * (1.0h - surf.k_direct) + surf.k_direct);
        kv = min(k * surf.vis_v, 180.0h);
        kl = min(k * vis_l, 180.0h);
    } else {
        let alpha = surf.aniso_ab;
        let inv_alpha = 1.0h / alpha;
        let d_root = nxh2 * inv_alpha + ndoth2 * alpha;
        let g_l = ndotl * (1.0h - surf.k_direct) + surf.k_direct;
        let kl_raw = 0.2820948h / (d_root * g_l);
        kv = min(kl_raw * (g_l * surf.vis_v), 180.0h);
        kl = min(kl_raw, 180.0h);
    }
    var f = f_schlick_h(vdoth, surf.f0);
    if (surf.irid_factor > 0.0h) {
        let f_airy = vec3<f16>(eval_iridescence_airy(
            f32(vdoth),
            surf.irid_ior,
            surf.irid_thickness_nm,
            vec3<f32>(surf.base_f0),
            f32(surf.metallic),
        ));
        f = mix(f_schlick_h(vdoth, surf.base_f0), f_airy, surf.irid_factor);
    }
    let spec = (kv * kl) * f * (vec3<f16>(1.0h) + surf.f0 * surf.ms_k);
    var base = (vec3<f16>(1.0h) - f) * surf.albedo_diff + spec;

    if (surf.sheen_inv_alpha > 0.0h) {
        let sh_term = min(d_charlie_inv_h(ndoth, surf.sheen_inv_alpha) * v_neubelt_h(surf.ndotv, ndotl), 1024.0h);
        base += surf.sheen_scaled * sh_term;
    }
    if (surf.clearcoat > 0.0h) {
        let d_root_cc = nxh2 * surf.cc_inv_alpha + ndoth2 * surf.cc_alpha;
        let g_l_cc = ndotl * (1.0h - surf.cc_k_direct) + surf.cc_k_direct;
        let kl_raw_cc = 0.2820948h / (d_root_cc * g_l_cc);
        let kv_cc = min(kl_raw_cc * (g_l_cc * surf.vis_v_cc), 180.0h);
        let kl_cc = min(kl_raw_cc, 180.0h);
        let f_cc = f_schlick_h(vdoth, vec3<f16>(0.04h));
        let spec_cc = (surf.clearcoat * (kv_cc * kl_cc)) * f_cc;
        base = base * (vec3<f16>(1.0h) - surf.clearcoat * f_cc) + spec_cc;
    }
    return vec3<f32>(base) * (radiance * f32(ndotl));
}

fn eval_direct_light_h(
    surf: BrdfSurface,
    l: vec3<f16>,
    ndotl: f16,
    radiance: vec3<f32>,
    through: vec3<f16>,
    translucent: bool,
) -> vec3<f32> {
    var lit = vec3<f32>(0.0);
    if (ndotl > 0.0h) {
        lit = eval_direct_brdf_h(surf, l, ndotl, radiance);
    }
    if (translucent) {
        lit += vec3<f32>(through * translucent_lobe_h(ndotl)) * radiance;
    }
    return lit;
}
"#,
    ltc_coated_surface_evals_f16_literal!(
        "BrdfSurface",
        "eval_rect_area_light_h",
        "eval_disc_area_light_h",
        "eval_tube_area_light_h"
    ),
    r#"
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
        var base_raw_roughness = clamp(in.mat_params.x * roughness_sample.g, 0.045, 1.0);
        let rim_strength = max(in.mat_params.y, 0.0);
        let normal_scale = in.mat_params.w;
        let receive_shadow = (shadow_mode >= 0.5) && (u.counts.y > 0.0);
        let ao_intensity = unpack_ao_glint(in.emissive_fog_shadow_ao.w).x;
        let ao = clamp(mix(1.0, ao_sample.r, ao_intensity), 0.0, 1.0);

        var base_clearcoat = clamp(in.physical_params.x, 0.0, 1.0);
        let base_cc_rough = clamp(in.physical_params.y, 0.045, 1.0);
        let transmission = clamp(in.physical_params.z, 0.0, 1.0);
        let ior = clamp(in.physical_params.w, 1.0, 2.5);
        let thickness_slot = in.cutoff_thickness.y;
        let thickness = max(thickness_slot, 0.0);
        let sheen_rgb = max(in.sheen_params.rgb, vec3<f32>(0.0));
        let sheen_rough = clamp(in.sheen_params.w, 0.045, 1.0);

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
        let base_f0 = mix(vec3<f32>(dielec_f0), albedo, metallic);
        var f0 = base_f0;
        let volume_iridescence = in.volume_iridescence;
        let aniso_film = in.aniso_film;
        var irid_factor = 0.0;
        let irid_ior = max(aniso_film.z, 1.0);
        let irid_thickness_nm = max(aniso_film.w, 0.0);
        if (volume_iridescence.w > 1e-4) {
            irid_factor = min(volume_iridescence.w, 1.0);
            let f_airy_v = eval_iridescence_airy(
                ndotv, irid_ior, irid_thickness_nm, base_f0, metallic,
            );
            f0 = mix(base_f0, f_airy_v, irid_factor);
        }

        let transl_rgb = translucency_of(volume_iridescence.xyz, thickness_slot);
        let transl_amount = max(transl_rgb.x, max(transl_rgb.y, transl_rgb.z));
        let transl_on = transl_amount > 0.0;
        let diffuse_loss = max(transmission, transl_amount);

        let metallic_h = f16(metallic);
        let albedo_h = vec3<f16>(clamp(albedo, vec3<f32>(0.0), vec3<f32>(65504.0)));
        let n_h = vec3<f16>(n);
        let v_h = vec3<f16>(v);
        let ndotv_h = max(dot(n_h, v_h), 1e-3h);
        let base_f0_h = vec3<f16>(clamp(base_f0, vec3<f32>(0.0), vec3<f32>(1.0)));
        let f0_h = vec3<f16>(clamp(f0, vec3<f32>(0.0), vec3<f32>(1.0)));
        let roughness_h = f16(roughness);
        let cc_rough_h = f16(cc_rough);
        let transl_diff_h = albedo_h * vec3<f16>(transl_rgb) * ((1.0h - metallic_h) * 0.31830989h);

        var brdf_lut = vec2<f32>(1.0, 0.0);
        var ms_k_h = 0.0h;
        if ((u.ibl_params.x > 0.0) || (u.irr_fog.w > 0.5)) {
            brdf_lut = sample_brdf_lut(vec2<f32>(ndotv, roughness)).xy;
            let e_ss = max(brdf_lut.x + brdf_lut.y, 0.05);
            ms_k_h = f16(select(0.0, 1.0 / e_ss - 1.0, u.irr_fog.w > 0.5));
        }
        var surf = build_brdf_surface_h(
            n_h, v_h, ndotv_h, albedo_h, f0_h, metallic_h, roughness_h,
            f16(diffuse_loss), f16(clearcoat), cc_rough_h,
            vec3<f16>(min(sheen_rgb, vec3<f32>(65504.0))), f16(sheen_rough), ms_k_h,
        );
        surf.base_f0 = base_f0_h;
        surf.irid_factor = f16(irid_factor);
        surf.irid_ior = irid_ior;
        surf.irid_thickness_nm = irid_thickness_nm;
        let aniso_strength = min(length(aniso_film.xy), 1.0);
        if (aniso_strength > 1e-4) {
            let stretch = aniso_direction(n, dp1, dp2, duv1, duv2, aniso_film.xy / aniso_strength);
            surf = brdf_with_anisotropy_h(surf, stretch, aniso_strength, roughness);
        }

        let env_scale = max(u.env_params.x, 0.0);
        let rim_global = max(u.env_params.y, 0.0);
        let bevel_strength = u.env_params.z;
        let studio_fill = max(u.irr_fog.z, 0.0);

        // The split sum already holds the Fresnel term, and diffuse light gets what it leaves.
        var f_env_h: vec3<f16>;
        var kd_env_h: vec3<f16>;
        if (u.ibl_params.x > 0.0) {
            if (irid_factor > 0.0) {
                let f_base_env = (base_f0_h * f16(brdf_lut.x) + vec3<f16>(f16(brdf_lut.y)))
                    * (vec3<f16>(1.0h) + base_f0_h * ms_k_h);
                let e_ss_h = f16(brdf_lut.x + brdf_lut.y);
                let f_irid_env = f0_h * e_ss_h * (vec3<f16>(1.0h) + f0_h * ms_k_h);
                f_env_h = mix(f_base_env, f_irid_env, f16(irid_factor));
            } else {
                f_env_h = (f0_h * f16(brdf_lut.x) + vec3<f16>(f16(brdf_lut.y))) * (vec3<f16>(1.0h) + f0_h * ms_k_h);
            }
            kd_env_h = max(vec3<f16>(1.0h) - f_env_h, vec3<f16>(0.0h)) * (1.0h - metallic_h);
        } else {
            if (irid_factor > 0.0) {
                let f_base_env = f_schlick_roughness_h(ndotv_h, base_f0_h, roughness_h);
                let f_irid_env = mix(f0_h, max(vec3<f16>(1.0h - roughness_h), f0_h), pow5_h(clamp(1.0h - ndotv_h, 0.0h, 1.0h)) * 0.25h);
                f_env_h = mix(f_base_env, f_irid_env, f16(irid_factor));
            } else {
                f_env_h = f_schlick_roughness_h(ndotv_h, f0_h, roughness_h);
            }
            kd_env_h = max(vec3<f16>(1.0h) - f_env_h, vec3<f16>(0.0h)) * (1.0h - metallic_h);
        }
        let kd_env = vec3<f32>(kd_env_h);
        var f_cc_env = 0.0;
        if (surf.clearcoat > 0.0h) {
            if (u.ibl_params.x > 0.0) {
                // What the coat reflects of the environment, so the layer below gets the rest.
                let cc_brdf = sample_brdf_lut(vec2<f32>(ndotv, cc_rough)).xy;
                f_cc_env = 0.04 * cc_brdf.x + cc_brdf.y;
            } else {
                f_cc_env = f32(f_schlick_roughness_h(ndotv_h, vec3<f16>(0.04h), cc_rough_h).x);
            }
        }
        let cc_atten = 1.0 - clearcoat * f_cc_env;

        var lo = vec3<f32>(0.0);
        lo = baked_diffuse(
            lightmap_sample, kd_env * (1.0 - diffuse_loss) * albedo * ao * cc_atten,
            in.world_pos, n, geom_n,
        ) + in.color_metallic.rgb * emissive_sample.rgb * (glow * 1.15);
        let rim_factor = rim_strength * rim_global * studio_fill;
        if (rim_factor > 0.0) {
            let om_nv = max(1.0h - ndotv_h, 0.0h);
            let rim_p = f32((om_nv * om_nv * om_nv) * sqrt(om_nv));
            lo += rim_p * rim_factor
                * mix(vec3<f32>(0.55, 0.65, 0.8), albedo, metallic * 0.75) * ao;
        }

        var hemi_extra = vec3<f32>(0.0);
        var hemi_back = vec3<f32>(0.0);
        var primary_key_dir = vec3<f16>(-0.3959h, 0.6862h, 0.6334h);
        var primary_key_tint = vec3<f16>(1.0h);
        var found_dir = false;

"#,
);

const FULL_PHYSICAL_LIGHT_BODY_F16_WGSL: &str = concat!(
    r#"            let light = u.lights[i];
            let pos_kind = light.pos_kind;
            let kind = pos_kind.w;

            if (kind < 0.5) {
                let l = light.dir_range.xyz;
                let color_int = light.color_intensity;
                let l_color = color_int.rgb;
                let l_intensity = color_int.w;
                let l_h = vec3<f16>(l);
                if (!found_dir) {
                    primary_key_dir = l_h;
                    primary_key_tint = vec3<f16>(min(l_color, vec3<f32>(65504.0)));
                    found_dir = true;
                }
                let ndotl_h = dot(surf.n, l_h);
                if ((l_intensity <= 0.0) || ((ndotl_h <= 0.0h) && (!transl_on))) {
                    continue;
                }
                let spot_shadow = light.spot_shadow;
                var shadow = 1.0;
                if (receive_shadow && (spot_shadow.z >= -0.25)) {
                    let s_n = lit_side_normal(geom_n, l, transl_on);
                    if (dot(s_n, l) <= 0.0) {
                        shadow_mask = 0.0;
                        continue;
                    }
                    let base_slot = u32(spot_shadow.z + 0.5);
                    let cascades = clamp(u32(spot_shadow.x + 0.5), 1u, 4u);
                    if (cascades > 1u) {
                        shadow = sample_csm_shadow_pcf(
                            base_slot, cascades, in.world_pos,
                            s_n, l,
                            spot_shadow.w, in.clip_pos.xy,
                        );
                    } else {
                        shadow = sample_shadow_pcf(
                            base_slot, in.world_pos,
                            s_n, l,
                            spot_shadow.w, in.clip_pos.xy,
                        );
                    }
                    shadow_mask *= shadow;
                    if (shadow <= 0.0) {
                        continue;
                    }
                }
                let rad = vec3<f32>(1.0, 0.97, 0.92) * l_color * (l_intensity * 2.35 * shadow);
                lo += eval_direct_light_h(surf, l_h, ndotl_h, rad, transl_diff_h, transl_on);
            } else if (kind < 1.5) {
                let to_light = pos_kind.xyz - in.world_pos;
                let dr = light.dir_range;
                let dist2 = dot(to_light, to_light);
                if ((dist2 >= dr.x)
                    || ((dot(n, to_light) <= 0.0) && (!transl_on))) {
                    continue;
                }
                let inv_dist = inverseSqrt(max(dist2, 1e-8));
                let r2 = dist2 * dr.y;
                let win = 1.0 - r2 * r2;
                let atten = min(inv_dist * inv_dist, 25.0) * (win * win);
                let l = to_light * inv_dist;
                let l_h = vec3<f16>(l);
                let ndotl_h = dot(surf.n, l_h);
                let spot_shadow = light.spot_shadow;
                var shadow = 1.0;
                if (receive_shadow && (spot_shadow.z >= -0.25)) {
                    let s_n = lit_side_normal(geom_n, l, transl_on);
                    if (dot(s_n, l) <= 0.0) {
                        shadow_mask = 0.0;
                        continue;
                    }
                    shadow = sample_point_shadow_pcf(
                        u32(spot_shadow.z + 0.5), pos_kind.xyz, in.world_pos,
                        s_n, l,
                        spot_shadow.w, in.clip_pos.xy,
                    );
                    shadow_mask *= shadow;
                    if (shadow <= 0.0) {
                        continue;
                    }
                }
                let rad = light.color_intensity.rgb * (dr.z * atten * shadow);
                lo += eval_direct_light_h(surf, l_h, ndotl_h, rad, transl_diff_h, transl_on);
            } else if (kind < 2.5) {
                let to_light = pos_kind.xyz - in.world_pos;
                let dir_range = light.dir_range;
                let range = dir_range.w;
                let dist2 = dot(to_light, to_light);
                if (((range > 0.0) && (dist2 >= range * range))
                    || ((dot(n, to_light) <= 0.0) && (!transl_on))) {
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
                let l_h = vec3<f16>(l);
                let ndotl_h = dot(surf.n, l_h);
                let atten = point_attenuation_inv(dist2, inv_dist, range);
                let cos_inner = spot_shadow.x;
                let cone = smoothstep(cos_outer, max(cos_inner, cos_outer + 1e-4), cos_theta);
                if (atten * cone <= 0.0) {
                    continue;
                }
                var shadow = 1.0;
                if (receive_shadow && (spot_shadow.z >= -0.25)) {
                    let s_n = lit_side_normal(geom_n, l, transl_on);
                    if (dot(s_n, l) <= 0.0) {
                        shadow_mask = 0.0;
                        continue;
                    }
                    shadow = sample_shadow_pcf(
                        u32(spot_shadow.z + 0.5), in.world_pos,
                        s_n, l,
                        spot_shadow.w, in.clip_pos.xy,
                    );
                    shadow_mask *= shadow;
                    if (shadow <= 0.0) {
                        continue;
                    }
                }
                var gobo_tint = vec3<f32>(1.0);
                let gobo_slot = get_light_gobo_slot(i);
                if (gobo_slot >= 0) {
                    gobo_tint = sample_spot_gobo(u32(gobo_slot), in.world_pos, dp1, dp2);
                    if (max(gobo_tint.x, max(gobo_tint.y, gobo_tint.z)) <= 0.0) {
                        continue;
                    }
                }
                let rad = color_int.rgb * (l_intensity * 2.35 * atten * cone * shadow) * gobo_tint;
                lo += eval_direct_light_h(surf, l_h, ndotl_h, rad, transl_diff_h, transl_on);
            } else if (kind < 3.5) {
                let color_int = light.color_intensity;
                if (color_int.w > 0.0) {
                    let hemi_t = dot(n, light.dir_range.xyz) * 0.5 + 0.5;
                    hemi_extra += mix(light.spot_shadow.rgb, color_int.rgb, hemi_t) * color_int.w;
                    if (transl_on) {
                        hemi_back += mix(light.spot_shadow.rgb, color_int.rgb, 1.0 - hemi_t)
                            * color_int.w;
                    }
                }
"#,
    ltc_physical_light_dispatch_literal!(
        "eval_rect_area_light_h",
        "eval_disc_area_light_h",
        "eval_tube_area_light_h"
    ),
);

const FULL_UNSHADOWED_POINT_BODY_F16_WGSL: &str = r#"                            let to_light = u.lights[i].pos_kind.xyz - in.world_pos;
                            let dr = u.lights[i].dir_range;
                            let dist2 = dot(to_light, to_light);
                            let n_dot_tl = dot(vec3<f32>(surf.n), to_light);
                            if ((dist2 >= dr.x)
                                || ((n_dot_tl <= 0.0) && (!transl_on))) {
                                continue;
                            }
                            let inv_dist = inverseSqrt(max(dist2, 1e-8));
                            let r2 = dist2 * dr.y;
                            let win = 1.0 - r2 * r2;
                            let atten = min(inv_dist * inv_dist, 25.0) * (win * win);
                            let l_h = vec3<f16>(to_light * inv_dist);
                            let ndotl_h = f16(clamp(n_dot_tl * inv_dist, -1.0, 1.0));
                            let rad = u.lights[i].color_intensity.rgb * (dr.z * atten);
                            lo += eval_direct_light_h(surf, l_h, ndotl_h, rad, transl_diff_h, transl_on);
"#;

const FULL_PHYSICAL_MID_F16_WGSL: &str = r#"
        var post_direct = vec3<f32>(0.0);
        let ao_glint_tail = unpack_ao_glint(in.emissive_fog_shadow_ao.w);
        if (ao_glint_tail.y > 0.0) {
            let a_f = f32(surf.aniso_ab);
            let k_f = f32(surf.k_direct);
            let gv_f = ndotv / max(ndotv * (1.0 - k_f) + k_f, 1e-5);
            post_direct += eval_glint_direct_params(
                n, v, f0, ndotv, a_f * a_f, k_f, gv_f,
                in.world_pos, in.uv, dp1, dp2, duv1, duv2,
                ao_glint_tail.y, ao_glint_tail.z, shadow_mask,
            );
        }
        let ms_comp = vec3<f32>(vec3<f16>(1.0h) + surf.f0 * surf.ms_k);
        if ((rim_global > 0.0) && (env_scale > 0.0) && (studio_fill > 0.0)) {
            let fill_dir_h = normalize(vec3<f16>(-primary_key_dir.x * 0.8h, 0.35h, -primary_key_dir.z * 0.9h));
            let fill_ndotl_h = dot(surf.n, fill_dir_h);
            if (fill_ndotl_h > 0.0h) {
                let fill_rad = vec3<f32>(0.72, 0.82, 1.0) * (rim_global * 1.45 * env_scale * studio_fill);
                post_direct += eval_direct_brdf_h(surf, fill_dir_h, fill_ndotl_h, fill_rad);
            }
        }

        var refl = reflect(-v, n);
        if (surf.aniso_strength > 0.0h) {
            refl = aniso_reflection_h(surf, roughness);
        }

        let ibl_intensity = u.ibl_params.x;
        var ambient_diff = vec3<f32>(0.0);
        var env_spec = vec3<f32>(0.0);
        let f_env = vec3<f32>(f_env_h);

        if (ibl_intensity > 0.0) {
            let rot_n = rotate_env_y(n, u.ibl_params.y, u.ibl_params.z);
            let rot_refl = rotate_env_y(refl, u.ibl_params.y, u.ibl_params.z);
            let irradiance = textureSampleLevel(ibl_irradiance, ibl_sampler, rot_n, 0.0).rgb * ibl_intensity;
            let prefiltered = textureSampleLevel(ibl_prefiltered, ibl_sampler, rot_refl, roughness * 5.0).rgb * ibl_intensity;

            ambient_diff = kd_env * (1.0 - diffuse_loss) * albedo
                * (irradiance + u.ambient.rgb * u.ambient.w + hemi_extra) * ao * cc_atten;
            env_spec = prefiltered * f_env * ao * cc_atten;

            if (surf.clearcoat > 0.0h) {
                let cc_pref = textureSampleLevel(ibl_prefiltered, ibl_sampler, rot_refl, cc_rough * 5.0).rgb * ibl_intensity;
                env_spec += clearcoat * cc_pref * f_cc_env * ao;
            }
            if (surf.sheen_inv_alpha > 0.0h) {
                let sheen_alb = sample_brdf_lut(vec2<f32>(ndotv, sheen_rough)).z;
                ambient_diff += vec3<f32>(surf.sheen_scaled) * sheen_alb * irradiance * ao * cc_atten;
            }
        } else {
            let hemi = mix(vec3<f32>(0.32, 0.30, 0.28), vec3<f32>(0.88, 0.92, 1.0), n.y * 0.5 + 0.5);
            ambient_diff = kd_env * (1.0 - diffuse_loss) * albedo
                * (hemi * u.ambient.rgb * u.ambient.w + hemi_extra) * ao * cc_atten;
            let pk_dir = vec3<f32>(primary_key_dir);
            let pk_tint = vec3<f32>(primary_key_tint);
            env_spec = studio_env(refl, pk_dir, pk_tint, roughness)
                * f_env * ms_comp * env_scale * ao * cc_atten;
            if (surf.clearcoat > 0.0h) {
                env_spec += studio_env(refl, pk_dir, pk_tint, cc_rough)
                    * (clearcoat * f_cc_env * env_scale * ao);
            }
            if (surf.sheen_inv_alpha > 0.0h) {
                let sheen_alb = sample_brdf_lut(vec2<f32>(ndotv, sheen_rough)).z;
                ambient_diff += vec3<f32>(surf.sheen_scaled) * sheen_alb
                    * (hemi * u.ambient.rgb * max(u.ambient.w, 0.25) + vec3<f32>(0.25) * env_scale) * ao * cc_atten;
            }
        }

        if (transl_on) {
            ambient_diff += kd_env * albedo * transl_rgb * (ao * cc_atten)
                * translucent_ambient(n, in.world_pos, hemi_back);
        }

        var transmitted = vec3<f32>(0.0);
        if (transmission > 0.001) {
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
            if (max(sigma_a.x, max(sigma_a.y, sigma_a.z)) > 0.0) {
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
        if (bevel_strength > 0.0001) {
            let edge = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
            let ndl = max(f32(dot(surf.n, primary_key_dir)), 0.0);
            let b = (1.0 - smoothstep(0.0, 0.07, edge)) * bevel_strength * (0.35 + 0.65 * ndl);
            bevel = mix(albedo, vec3<f32>(1.0, 0.97, 0.9), 0.45) * b;
        }
        lo += ambient_diff + env_spec + bevel + post_direct;

"#;

pub(super) fn build_full_physical_f16_fragment_wgsl(
    samples: &str,
    albedo: &str,
    normal: &str,
    cutout: &str,
    shadow_fade: &str,
    helpers: &str,
    detail_helpers: &str,
    tail: &str,
    subgroups: bool,
) -> String {
    let cluster_init = light_cluster_uniform_init_wgsl(subgroups);
    format!(
        "{}\n{LEAN_SHARED_LTC_ENV_WGSL}\n{LEAN_PERTURB_NORMAL_WGSL}\n{SHADOW_SAMPLING_WGSL}\n{FULL_PHYSICAL_EXT_F16_WGSL}\n{}\n{}{FULL_PHYSICAL_MID_F16_WGSL}{}{tail}\n{LIGHT_CLUSTER_WGSL}\n{}\n{LIGHTING_EXT_WGSL}\n{GLINT_CORE_WGSL}\n{LIGHTMAP_WGSL}{helpers}{detail_helpers}",
        crate::post::TONEMAP_AGX_WGSL,
        FULL_PHYSICAL_HEAD_F16_WGSL
            .replace("/*MATERIAL_SAMPLES*/", samples)
            .replace("/*CLUSTER_MASK*/", cluster_init)
            .replace("/*ALBEDO*/", albedo)
            .replace("/*NORMAL*/", normal)
            .replace("/*CUTOUT*/", cutout)
            .replace("/*SHADOW_FADE*/", shadow_fade),
        light_prefix_loop_wgsl_with(FULL_PHYSICAL_LIGHT_BODY_F16_WGSL, subgroups),
        light_point_tail_loop_wgsl_with(
            MESH_PLAIN_POINT_BODY_F16_WGSL,
            FULL_UNSHADOWED_POINT_BODY_F16_WGSL,
            true,
        ),
        lit_irradiance_volume_wgsl(),
    )
}
