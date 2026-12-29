//! WGSL shared by the instanced, VAT, and skinned mesh shaders for the lobes layered on top of
//! the base Cook-Torrance surface: rectangular, disc, and tube area lights (Linearly Transformed
//! Cosines), anisotropic GGX, and thin-film iridescence.
//!
//! The chunk reads layer `1` of `brdf_ltc_lut` (`@group(0) @binding(6)`) and relies on the
//! including module for `PI`, `pow5`, `f_schlick`, `BrdfSurface`, `ibl_sampler`, `brdf_ltc_lut`,
//! and `sample_brdf_lut`.

#[path = "ltc_wgsl.rs"]
pub(crate) mod ltc_wgsl;

use ltc_wgsl::{ltc_coated_surface_evals_f32_literal, ltc_common_wgsl_literal};

pub(crate) const PHYSICAL_EXT_WGSL: &str = concat!(
    ltc_common_wgsl_literal!(),
    ltc_coated_surface_evals_f32_literal!(
        "BrdfSurface",
        "eval_rect_area_light",
        "eval_disc_area_light",
        "eval_tube_area_light"
    ),
    r#"
// ---- Anisotropy --------------------------------------------------------------------------

// Unit world-space direction of the anisotropic stretch: the UV tangent turned by `dir`
// (cos, sin) towards the bitangent, or an arbitrary tangent where the UVs are degenerate.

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
    if abs(det) > 1e-12 && len2 > 1e-12 {
        t = t * inverseSqrt(len2);
    } else {
        let axis = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.9);
        t = normalize(axis - n * dot(axis, n));
    }
    var b = cross(n, t);
    if dot(b, pv) < 0.0 {
        b = -b;
    }
    return normalize(t * dir.x + b * dir.y);
}

// Stretches the GGX lobe of `surf` along the unit tangent `t` by `strength` in 0..1.
fn brdf_with_anisotropy(
    surf_in: BrdfSurface,
    t: vec3<f32>,
    strength: f32,
    roughness: f32,
) -> BrdfSurface {
    var surf = surf_in;
    let alpha = max(roughness * roughness, 0.002);
    surf.aniso_strength = strength;
    surf.aniso_t = t;
    surf.aniso_b = cross(surf.n, t);
    surf.aniso_at = mix(alpha, 1.0, strength * strength);
    surf.aniso_ab = alpha;
    surf.aniso_iso = 0.0;
    return surf;
}

// GGX distribution of the base lobe, isotropic or stretched, without a branch: the light loop
// runs it per light, and a branch there costs every surface whether or not it is anisotropic.
// An isotropic surface has zero tangents and `aniso_iso = alpha^2`, which stands in for the two
// tangent terms (`(t.h)^2 + (b.h)^2 = 1 - (n.h)^2`); a stretched one has `aniso_iso = 0`.
fn ggx_d(surf: BrdfSurface, h: vec3<f32>, ndoth: f32) -> f32 {
    let at = surf.aniso_at;
    let ab = surf.aniso_ab;
    let a2 = at * ab;
    let f = vec3<f32>(ab * dot(surf.aniso_t, h), at * dot(surf.aniso_b, h), a2 * ndoth);
    let w2 = a2 / max(dot(f, f) + surf.aniso_iso * (1.0 - ndoth * ndoth), 1e-20);
    return a2 * w2 * w2 / PI;
}

// Environment reflection vector bent towards the plane across the stretch, which smears
// reflections along the stretch the way the anisotropic lobe does.
fn aniso_reflection(surf: BrdfSurface, roughness: f32) -> vec3<f32> {
    let aniso_tangent = cross(surf.aniso_b, surf.v);
    let aniso_normal = cross(aniso_tangent, surf.aniso_b);
    let bend = 1.0 - surf.aniso_strength * (1.0 - roughness);
    let bend2 = bend * bend;
    let bent = normalize(mix(aniso_normal, surf.n, bend2 * bend2));
    return reflect(-surf.v, bent);
}

// ---- Thin-film iridescence (Belcour & Barla, SIGGRAPH 2017) ------------------------------
//
// Analytic Fourier-domain CIE 1931 XYZ Airy multi-bounce summation (`eval_iridescence_airy`)
// with s- and p-polarized Fresnel reflection, physical Brewster-angle phase inversion, and
// dielectric / complex-conductor substrate phase shift across arbitrary film thicknesses.

// Spectral integration of an optical path difference `opd` (in nm) and phase `shift` (in rad)
// against 4-Gaussian analytic Fourier fits of the CIE 1931 XYZ colour-matching functions,
// transformed to linear Rec.709 RGB.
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

// 3-order (`m = 1..=3`) Fourier-domain Airy series for a single polarization (`s` or `p`).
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

// Belcour & Barla (SIGGRAPH 2017) unpolarized spectral Airy thin-film reflectance over a
// dielectric or metallic substrate `(base_f0, metallic)` under a film of `film_ior_in` and
// `thickness_nm` nanometres seen from air (`eta_1 = 1.0`) at cosine `cos_theta1`.
fn eval_iridescence_airy(
    cos_theta1: f32,
    film_ior_in: f32,
    thickness_nm: f32,
    base_f0: vec3<f32>,
    metallic: f32,
) -> vec3<f32> {
    let cos1 = clamp(cos_theta1, 0.0, 1.0);
    // Smoothly fade the film IOR to air (`1.0`) as thickness vanishes (`d -> 0 nm`).
    let eta2 = max(mix(1.0, film_ior_in, smoothstep(0.0, 0.03, thickness_nm)), 1.0);
    let sin2_sq = (1.0 - cos1 * cos1) / (eta2 * eta2);
    if sin2_sq >= 1.0 {
        return vec3<f32>(1.0);
    }
    let cos2 = sqrt(max(1.0 - sin2_sq, 0.0));

    // Air (`eta_1 = 1.0`) <-> Film (`eta_2`): exact s- and p-polarized Fresnel + Brewster flip.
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

    // Film (`eta_2`) -> Base (`eta_3 + i * kappa_3`): exact dielectric + complex-conductor IOR
    // preserving normal-incidence bare reflectance `base_f0` across all `metallic in [0, 1]`.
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

    // Complex refracted cosine `n_hat_3 * cos_theta_3 = a + i * b` (`a >= 0, b >= 0`).
    let eta2_sin2_sq = (eta2 * eta2) * sin2_sq;
    let e3_sq = eta3 * eta3;
    let t0 = e3_sq - kappa3_sq - vec3<f32>(eta2_sin2_sq);
    let two_e3_k3 = 2.0 * eta3 * kappa3;
    let ab2 = sqrt(max(t0 * t0 + two_e3_k3 * two_e3_k3, vec3<f32>(0.0)));
    let a = sqrt(max(0.5 * (ab2 + t0), vec3<f32>(0.0)));
    let b = sqrt(max(0.5 * (ab2 - t0), vec3<f32>(0.0)));

    // s-polarized 2 -> 3 reflection amplitude & continuous phase shift.
    let e2_c2 = vec3<f32>(eta2 * cos2);
    let e2_c2_sq = e2_c2 * e2_c2;
    let ds_m = e2_c2 - a;
    let ds_p = e2_c2 + a;
    let r23_s = clamp((ds_m * ds_m + b * b) / max(ds_p * ds_p + b * b, vec3<f32>(1e-12)), vec3<f32>(0.0), vec3<f32>(1.0));
    let phi23_s = atan2(-2.0 * b * e2_c2, e2_c2_sq - ab2);

    // p-polarized 2 -> 3 reflection amplitude & Brewster / conductor phase shift.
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
"#,
);
