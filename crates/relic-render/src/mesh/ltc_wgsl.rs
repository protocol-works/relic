//! Linearly Transformed Cosine (LTC) WGSL kernels shared across all lit mesh, VAT, and skinned
//! fragment shader profiles for [`relic_core::RectAreaLight`], [`relic_core::DiscAreaLight`], and
//! [`relic_core::TubeAreaLight`].
//!
//! All three emitter shapes are integrated analytically against Relic's existing `64 × 64` LTC
//! inverse-matrix and directional-albedo lookup layer (`layer 1` of `brdf_ltc_lut` at
//! `@group(0) @binding(6)`) with zero extra textures, passes, or uniform bindings:
//!
//! * **Rectangles (`kind == 4.0`):** exact spherical-polygon edge integration (`ltc_polygon`) with
//!   horizon-clipped spherical-cap form factor (`ltc_clipped_form_factor`), Heitz et al. 2016.
//! * **Circular discs (`kind == 5.0`):** exact 3D ellipse quadric-cone secular eigenvalue &
//!   horizon-anisotropic form factor (`ltc_disc_form_factor`), supporting one- and two-sided discs.
//! * **Tubes / capsules (`kind == 6.0`):** view-facing cylinder-silhouette ribbon clipped to the
//!   canonical `z >= 0` horizon (`ltc_quad_clipped_to_horizon`, blended into the exact closed-form
//!   1D analytic LTC line integral for sub-milliradian distant wires) plus perspective-weighted
//!   hemispherical capsule end-caps (`ltc_tube_form_factor`), Heitz, Hill & McGuire 2017.

#[path = "ltc_eval_wgsl.rs"]
mod ltc_eval_wgsl;

pub(crate) use ltc_eval_wgsl::{
    ltc_coated_surface_evals_f16_literal, ltc_coated_surface_evals_f32_literal,
    ltc_lean_light_dispatch_literal, ltc_lean_surface_evals_f16_literal,
    ltc_lean_surface_evals_f32_literal, ltc_physical_light_dispatch_literal,
};

/// Core `f32` LTC geometric & lookup functions (`ltc_edge`, `ltc_clipped_form_factor`,
/// `ltc_polygon`, `ltc_frame`, `ltc_specular`, `ltc_disc_form_factor`, `ltc_disc_specular`,
/// `ltc_tube_form_factor`, and `ltc_tube_specular`).
macro_rules! ltc_common_wgsl_literal {
    () => {
        r#"
// One edge's share of a spherical polygon's vector form factor, `cross(v1, v2) * theta /
// (2 pi sin(theta))`, with a rational fit standing in for the inverse trigonometry.
fn ltc_edge(v1: vec3<f32>, v2: vec3<f32>) -> vec3<f32> {
    let x = dot(v1, v2);
    let y = abs(x);
    let a = 0.8543985 + (0.4965155 + 0.0145206 * y) * y;
    let b = 3.4175940 + (4.1616724 + y) * y;
    let v = a / b;
    var theta_over_sin = v;
    if x <= 0.0 {
        theta_over_sin = 0.5 * inverseSqrt(max(1.0 - x * x, 1e-7)) - v;
    }
    return cross(v1, v2) * theta_over_sin;
}

// Form factor of the sphere whose vector form factor is `f`, clipped by the z = 0 horizon.
// Exact for a shape that is entirely above the horizon, where it reduces to `f.z`.
fn ltc_clipped_form_factor(f: vec3<f32>) -> f32 {
    let len = length(f);
    if len <= 1e-7 {
        return 0.0;
    }
    let cos_t = clamp(f.z / len, -1.0, 1.0);
    let sin2_sigma = min(len, 0.9999);
    if cos_t * cos_t >= sin2_sigma {
        return max(f.z, 0.0);
    }
    let sin_t = sqrt(1.0 - cos_t * cos_t);
    let x = sqrt(1.0 / sin2_sigma - 1.0);
    let y = clamp(-x * (cos_t / sin_t), -1.0, 1.0);
    let s = sin_t * sqrt(max(1.0 - y * y, 0.0));
    return max(((cos_t * acos(y) - x * s) * sin2_sigma + atan(s / x)) / PI, 0.0);
}

// Horizon-clipped form factor of a quad after `m` maps it into a +Z-up frame. The corners are
// relative to the shaded point and wind counter-clockwise around the axis towards the quad.
fn ltc_polygon(m: mat3x3<f32>, c0: vec3<f32>, c1: vec3<f32>, c2: vec3<f32>, c3: vec3<f32>) -> f32 {
    let l0 = normalize(m * c0);
    let l1 = normalize(m * c1);
    let l2 = normalize(m * c2);
    let l3 = normalize(m * c3);
    return ltc_clipped_form_factor(
        ltc_edge(l0, l1) + ltc_edge(l1, l2) + ltc_edge(l2, l3) + ltc_edge(l3, l0),
    );
}

// World -> tangent rotation with the view vector in the +X half of the XZ plane, the frame the
// LTC table was fitted in.
fn ltc_frame(n: vec3<f32>, v: vec3<f32>) -> mat3x3<f32> {
    var t1 = v - n * dot(v, n);
    let len2 = dot(t1, t1);
    if len2 > 1e-8 {
        t1 = t1 * inverseSqrt(len2);
    } else {
        // Head-on the lobe is isotropic, so any tangent works.
        let axis = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.9);
        t1 = normalize(axis - n * dot(axis, n));
    }
    return transpose(mat3x3<f32>(t1, cross(n, t1), n));
}

struct LtcLobe {
    m: mat3x3<f32>,
    albedo: vec2<f32>,
};

fn ltc_sample_lobe(frame: mat3x3<f32>, ndotv: f32, roughness: f32) -> LtcLobe {
    let uv = vec2<f32>(roughness, sqrt(clamp(1.0 - ndotv, 0.0, 1.0))) * (63.0 / 64.0)
        + vec2<f32>(0.5 / 64.0);
    let ltc_y = uv.y * 0.5;
    let t = textureSampleLevel(brdf_ltc_lut, ibl_sampler, vec2<f32>(uv.x * 0.5, ltc_y), 1, 0.0);
    let albedo = textureSampleLevel(brdf_ltc_lut, ibl_sampler, vec2<f32>(uv.x * 0.5 + 0.5, ltc_y), 1, 0.0).xy;
    let m_inv = mat3x3<f32>(
        vec3<f32>(t.x, 0.0, t.y),
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(t.z, 0.0, t.w),
    );
    var out: LtcLobe;
    out.m = m_inv * frame;
    out.albedo = albedo;
    return out;
}

// GGX specular integral over the quad as `(f0 weight, (1 - f0) weight)`.
fn ltc_specular(
    frame: mat3x3<f32>,
    ndotv: f32,
    roughness: f32,
    c0: vec3<f32>,
    c1: vec3<f32>,
    c2: vec3<f32>,
    c3: vec3<f32>,
) -> vec2<f32> {
    let lobe = ltc_sample_lobe(frame, ndotv, roughness);
    return lobe.albedo * ltc_polygon(lobe.m, c0, c1, c2, c3);
}

// ---- Analytic LTC Disc Integration (3D Ellipse Quadric Cone) -----------------------------

// Cancellation-free positive root `eta in (0, 1]` of `eta^2 + (axis2 - 1) * eta - axis2 * c3_2 = 0`.
fn ltc_disc_eta_bound(axis2: f32, c3_2: f32) -> f32 {
    let m = 1.0 - axis2;
    let r = sqrt(m * m + 4.0 * axis2 * c3_2);
    if (m >= 0.0) {
        return 0.5 * (m + r);
    }
    return (2.0 * axis2 * c3_2) / max(r - m, 1e-20);
}

// Exact vector form factor (clipped anisotropically by the z = 0 horizon) of a circular disc
// centred at `rel` with orthogonal world-space radius axes `half_x` and `half_y`, mapped into
// canonical cosine space by `m`.
fn ltc_disc_form_factor(
    m: mat3x3<f32>,
    rel: vec3<f32>,
    half_x: vec3<f32>,
    half_y: vec3<f32>,
) -> f32 {
    let c = m * rel;
    let c_len2 = dot(c, c);
    if (c_len2 <= 1e-12) {
        return 0.0;
    }
    let inv_c = inverseSqrt(c_len2);
    let c_hat = c * inv_c;
    let v1 = (m * half_x) * inv_c;
    let v2 = (m * half_y) * inv_c;

    let d11 = dot(v1, v1);
    let d22 = dot(v2, v2);
    let d12 = dot(v1, v2);
    var e1 = v1;
    var e2 = v2;
    let diff = d11 - d22;
    let h = sqrt(diff * diff + 4.0 * d12 * d12);
    if (h > 1e-12) {
        if (diff >= 0.0) {
            let cos_p = sqrt(0.5 * (1.0 + diff / h));
            let sin_p = d12 / max(h * cos_p, 1e-12);
            e1 = v1 * cos_p + v2 * sin_p;
            e2 = v2 * cos_p - v1 * sin_p;
        } else {
            let s_sign = select(-1.0, 1.0, d12 >= 0.0);
            let sin_p = s_sign * sqrt(0.5 * (1.0 - diff / h));
            let cos_p = abs(d12) / max(h * abs(sin_p), 1e-12);
            e1 = v1 * cos_p + v2 * sin_p;
            e2 = v2 * cos_p - v1 * sin_p;
        }
    }

    let dz = sqrt(e1.z * e1.z + e2.z * e2.z);
    if (c_hat.z + dz <= 0.0) {
        return 0.0;
    }

    let raw_a2 = dot(e1, e1);
    let raw_b2 = dot(e2, e2);
    if (raw_b2 <= 1e-16) {
        return 0.0;
    }
    let u1 = e1 * inverseSqrt(raw_a2);
    let u2 = e2 * inverseSqrt(raw_b2);
    var u3 = cross(u1, u2);
    var c3 = dot(c_hat, u3);
    if (c3 < 0.0) {
        u3 = -u3;
        c3 = -c3;
    }
    if (c3 <= 1e-7) {
        return 0.0;
    }

    let a2 = min(raw_a2, 1e8);
    let b2 = min(raw_b2, 1e8);
    let c1 = dot(c_hat, u1);
    let c2 = dot(c_hat, u2);
    let c1_2 = c1 * c1;
    let c2_2 = c2 * c2;
    let c3_2 = c3 * c3;

    let eta_lo = ltc_disc_eta_bound(a2, c3_2);
    let eta_hi = max(ltc_disc_eta_bound(b2, c3_2), eta_lo);
    var eta = eta_hi;
    if (eta_hi - eta_lo > 1e-6 * eta_hi) {
        // `F(eta) = eta - c1^2*eta/(a2+eta) - c2^2*eta/(b2+eta) - c3^2` is smooth, strictly
        // increasing, and strictly convex on `[eta*, eta_hi]`, so Newton from `eta_hi` converges
        // monotonically and quadratically with zero `1 / eta` pole stalling.
        for (var it: u32 = 0u; it < 3u; it = it + 1u) {
            let inv_a = 1.0 / (a2 + eta);
            let inv_b = 1.0 / (b2 + eta);
            let f_val = eta - (c1_2 * inv_a + c2_2 * inv_b) * eta - c3_2;
            let fp = 1.0 - c1_2 * a2 * inv_a * inv_a - c2_2 * b2 * inv_b * inv_b;
            eta = clamp(eta - f_val / max(fp, 1e-20), eta_lo, eta_hi);
        }
    }

    let mu12 = (a2 * b2 * c3_2) / max(eta, 1e-20);
    let denom = max(eta * max(2.0 * eta - 1.0 + a2 + b2, 0.0) + mu12, 1e-20);
    let f_mag = sqrt(clamp(mu12 / denom, 0.0, 1.0));
    let w_loc = vec3<f32>(
        (c1 * eta) / max(a2 + eta, 1e-20),
        (c2 * eta) / max(b2 + eta, 1e-20),
        c3,
    );
    let dir = normalize(u1 * w_loc.x + u2 * w_loc.y + u3 * w_loc.z);
    if (c_hat.z >= dz) {
        return max(dir.z * f_mag, 0.0);
    }

    // Ellipse genuinely straddles `z = 0`: project its exact vertical meridian semi-axis `sin2_v`
    // via 2D Cayley-Hamilton and scale the clipped spherical cap by Cavalieri's width ratio.
    let g_raw = vec3<f32>(-dir.x * dir.z, -dir.y * dir.z, 1.0 - dir.z * dir.z);
    let g_len2 = dot(g_raw, g_raw);
    if (g_len2 <= 1e-10) {
        return max(dir.z * f_mag, 0.0);
    }
    let g = g_raw * inverseSqrt(g_len2);
    let gc = dot(g, c_hat);
    let gu1 = dot(g, u1);
    let gu2 = dot(g, u2);
    let ge_sum = a2 * gu1 * gu1 + b2 * gu2 * gu2;
    let sin2_v = clamp(
        1.0 - (eta * (2.0 * eta - 1.0 + a2 + b2 + gc * gc - ge_sum)) / denom,
        1e-7,
        0.9999,
    );
    return min((f_mag / sin2_v) * ltc_clipped_form_factor(dir * sin2_v), 1.0);
}

fn ltc_disc_specular(
    frame: mat3x3<f32>,
    ndotv: f32,
    roughness: f32,
    rel: vec3<f32>,
    half_x: vec3<f32>,
    half_y: vec3<f32>,
) -> vec2<f32> {
    let lobe = ltc_sample_lobe(frame, ndotv, roughness);
    return lobe.albedo * ltc_disc_form_factor(lobe.m, rel, half_x, half_y);
}

// ---- Analytic LTC Tube / Capsule Integration ---------------------------------------------

fn ltc_norm_safe(v: vec3<f32>) -> vec3<f32> {
    let len2 = dot(v, v);
    return select(vec3<f32>(0.0, 0.0, 1.0), v * inverseSqrt(len2), len2 > 1e-20);
}

fn ltc_clip_z0_edge(inside: vec3<f32>, outside: vec3<f32>) -> vec3<f32> {
    let t = inside.z / max(inside.z - outside.z, 1e-20);
    return vec3<f32>(mix(inside.xy, outside.xy, t), 0.0);
}

fn ltc_quad_clipped_to_horizon(
    q0: vec3<f32>,
    q1: vec3<f32>,
    q2: vec3<f32>,
    q3: vec3<f32>,
) -> f32 {
    let config = u32(q0.z > 0.0)
        | (u32(q1.z > 0.0) << 1u)
        | (u32(q2.z > 0.0) << 2u)
        | (u32(q3.z > 0.0) << 3u);
    if (config == 0u || config == 5u || config == 10u) {
        return 0.0;
    }

    var v0 = q0;
    var v1 = q1;
    var v2 = q2;
    var v3 = q3;
    var v4 = q0;

    switch config {
        case 1u: {
            v0 = q0;
            v1 = ltc_clip_z0_edge(q0, q1);
            v2 = ltc_clip_z0_edge(q0, q3);
            v3 = v0;
            v4 = v0;
        }
        case 2u: {
            v0 = q1;
            v1 = ltc_clip_z0_edge(q1, q2);
            v2 = ltc_clip_z0_edge(q1, q0);
            v3 = v0;
            v4 = v0;
        }
        case 3u: {
            v0 = q0;
            v1 = q1;
            v2 = ltc_clip_z0_edge(q1, q2);
            v3 = ltc_clip_z0_edge(q0, q3);
            v4 = v0;
        }
        case 4u: {
            v0 = q2;
            v1 = ltc_clip_z0_edge(q2, q3);
            v2 = ltc_clip_z0_edge(q2, q1);
            v3 = v0;
            v4 = v0;
        }
        case 6u: {
            v0 = q1;
            v1 = q2;
            v2 = ltc_clip_z0_edge(q2, q3);
            v3 = ltc_clip_z0_edge(q1, q0);
            v4 = v0;
        }
        case 7u: {
            v0 = q0;
            v1 = q1;
            v2 = q2;
            v3 = ltc_clip_z0_edge(q2, q3);
            v4 = ltc_clip_z0_edge(q0, q3);
        }
        case 8u: {
            v0 = q3;
            v1 = ltc_clip_z0_edge(q3, q0);
            v2 = ltc_clip_z0_edge(q3, q2);
            v3 = v0;
            v4 = v0;
        }
        case 9u: {
            v0 = q3;
            v1 = q0;
            v2 = ltc_clip_z0_edge(q0, q1);
            v3 = ltc_clip_z0_edge(q3, q2);
            v4 = v0;
        }
        case 11u: {
            v0 = q3;
            v1 = q0;
            v2 = q1;
            v3 = ltc_clip_z0_edge(q1, q2);
            v4 = ltc_clip_z0_edge(q3, q2);
        }
        case 12u: {
            v0 = q2;
            v1 = q3;
            v2 = ltc_clip_z0_edge(q3, q0);
            v3 = ltc_clip_z0_edge(q2, q1);
            v4 = v0;
        }
        case 13u: {
            v0 = q2;
            v1 = q3;
            v2 = q0;
            v3 = ltc_clip_z0_edge(q0, q1);
            v4 = ltc_clip_z0_edge(q2, q1);
        }
        case 14u: {
            v0 = q1;
            v1 = q2;
            v2 = q3;
            v3 = ltc_clip_z0_edge(q3, q0);
            v4 = ltc_clip_z0_edge(q1, q0);
        }
        default: {
            v4 = q0;
        }
    }

    let l0 = ltc_norm_safe(v0);
    let l1 = ltc_norm_safe(v1);
    let l2 = ltc_norm_safe(v2);
    let l3 = ltc_norm_safe(v3);
    let l4 = ltc_norm_safe(v4);
    let f = ltc_edge(l0, l1)
        + ltc_edge(l1, l2)
        + ltc_edge(l2, l3)
        + ltc_edge(l3, l4)
        + ltc_edge(l4, l0);
    return max(f.z, 0.0);
}

fn ltc_line_clipped_analytic(
    m: mat3x3<f32>,
    qa_in: vec3<f32>,
    qb_in: vec3<f32>,
    axis: vec3<f32>,
    d_perp_world: f32,
    r_eff: f32,
) -> f32 {
    if (qa_in.z <= 0.0 && qb_in.z <= 0.0) {
        return 0.0;
    }
    var qa = qa_in;
    var qb = qb_in;
    if (qa.z < 0.0) {
        qa = ltc_clip_z0_edge(qb, qa);
    } else if (qb.z < 0.0) {
        qb = ltc_clip_z0_edge(qa, qb);
    }
    let seg = qb - qa;
    let len_o = length(seg);
    let m_axis_len = length(m * axis);
    if (len_o <= 1e-8 || m_axis_len <= 1e-12) {
        return 0.0;
    }
    let to_hat = seg / len_o;
    let u1 = dot(qa, to_hat);
    let u2 = u1 + len_o;
    let p_perp = qa - to_hat * u1;
    let d2 = max(dot(p_perp, p_perp), 1e-12);
    let d = sqrt(d2);

    let r1_2 = d2 + u1 * u1;
    let r2_2 = d2 + u2 * u2;
    let atan_diff = select(
        atan(u2 / d) - atan(u1 / d),
        atan(((u2 - u1) * d) / (d2 + u1 * u2)),
        d2 + u1 * u2 > 0.0,
    );
    let j0 = (0.5 / (d2 * d)) * ((d * u2) / r2_2 - (d * u1) / r1_2 + atan_diff);
    let j1 = 0.5 * (1.0 / r1_2 - 1.0 / r2_2);
    let integral = max(p_perp.z * j0 + to_hat.z * j1, 0.0);
    let scale = (2.0 * r_eff * abs(determinant(m)) * d_perp_world) / (PI * m_axis_len);
    return min(scale * integral, 1.0);
}

fn ltc_tube_cap_sphere(m: mat3x3<f32>, p: vec3<f32>, radius: f32) -> f32 {
    let d2 = dot(p, p);
    if (d2 <= 1e-10) {
        return 0.0;
    }
    let inv_d = inverseSqrt(d2);
    let p_dir = p * inv_d;
    let up_h = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(p_dir.x) > 0.9);
    let tx = normalize(cross(up_h, p_dir));
    let ty = cross(p_dir, tx);
    let p_disk = p_dir * sqrt(max(d2 - radius * radius, 1e-4 * radius * radius));
    return ltc_disc_form_factor(m, p_disk, tx * radius, ty * radius);
}

fn ltc_tube_form_factor(
    m: mat3x3<f32>,
    rel: vec3<f32>,
    half_vec: vec3<f32>,
    axis: vec3<f32>,
    half_len: f32,
    radius: f32,
) -> f32 {
    if (half_len <= 1e-5) {
        return ltc_tube_cap_sphere(m, rel, radius);
    }

    let pa = rel - half_vec;
    let pb = rel + half_vec;
    let da = sqrt(max(dot(pa, pa), 1e-10));
    let db = sqrt(max(dot(pb, pb), 1e-10));
    let w_a = 0.5 * (1.0 + clamp(dot(pa, axis) / da, -1.0, 1.0));
    let w_b = 0.5 * (1.0 + clamp(-dot(pb, axis) / db, -1.0, 1.0));
    let cap_shift = axis * min(0.42441318 * radius, half_len);

    var caps = 0.0;
    if (w_a > 1e-4) {
        caps += w_a * ltc_tube_cap_sphere(m, pa - cap_shift, radius);
    }
    if (w_b > 1e-4) {
        caps += w_b * ltc_tube_cap_sphere(m, pb + cap_shift, radius);
    }

    let cross_pt = cross(pa, axis);
    let d_perp2 = dot(cross_pt, cross_pt);
    if (d_perp2 <= 1e-10) {
        return min(caps, 1.0);
    }
    let inv_d_perp = inverseSqrt(d_perp2);
    let d_perp = d_perp2 * inv_d_perp;
    let w_hat = cross_pt * inv_d_perp;

    let seg_t = clamp(-dot(pa, axis), 0.0, 2.0 * half_len);
    let closest = pa + axis * seg_t;
    let d_seg2 = max(dot(closest, closest), 1e-6);
    let sin2_cyl = min((radius * radius) / d_seg2, 0.99);
    let r_eff = radius * inverseSqrt(1.0 - sin2_cyl);

    let qa = m * pa;
    let qb = m * pb;
    let wo = m * (w_hat * r_eff);
    if (max(qa.z, qb.z) + abs(wo.z) <= 0.0) {
        return min(caps, 1.0);
    }

    let wo_len = length(wo);
    let min_q = sqrt(max(min(dot(qa, qa), dot(qb, qb)), 1e-12));
    let ratio = wo_len / min_q;
    var body = 0.0;
    if (ratio >= 3e-3) {
        body = ltc_quad_clipped_to_horizon(qb + wo, qa + wo, qa - wo, qb - wo);
    } else if (ratio <= 1e-3) {
        body = ltc_line_clipped_analytic(m, qa, qb, axis, d_perp, r_eff);
    } else {
        let quad_ff = ltc_quad_clipped_to_horizon(qb + wo, qa + wo, qa - wo, qb - wo);
        let line_ff = ltc_line_clipped_analytic(m, qa, qb, axis, d_perp, r_eff);
        body = mix(line_ff, quad_ff, smoothstep(1e-3, 3e-3, ratio));
    }
    return min(body + caps, 1.0);
}

fn ltc_tube_specular(
    frame: mat3x3<f32>,
    ndotv: f32,
    roughness: f32,
    rel: vec3<f32>,
    half_vec: vec3<f32>,
    axis: vec3<f32>,
    half_len: f32,
    radius: f32,
) -> vec2<f32> {
    let lobe = ltc_sample_lobe(frame, ndotv, roughness);
    return lobe.albedo * ltc_tube_form_factor(lobe.m, rel, half_vec, axis, half_len, radius);
}
"#
    };
}
pub(crate) use ltc_common_wgsl_literal;
