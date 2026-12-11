//! WGSL shared by the instanced, VAT, and skinned mesh shaders for the lobes layered on top of
//! the base Cook-Torrance surface: rectangular area lights (Linearly Transformed Cosines),
//! anisotropic GGX, and thin-film iridescence.
//!
//! The chunk declares `@group(0) @binding(9)` and relies on the including module for `PI`,
//! `pow5`, `f_schlick`, `BrdfSurface`, `ibl_sampler`, and `ibl_brdf_lut`.

pub(crate) const PHYSICAL_EXT_WGSL: &str = r#"
// 128 x 64 LTC atlas: inverse-matrix terms in the left half, lobe albedo in the right half,
// addressed by (roughness, sqrt(1 - cos(theta))).
@group(0) @binding(9) var ltc_lut: texture_2d<f32>;

// ---- Rectangular area lights -------------------------------------------------------------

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
// Exact for a polygon that is entirely above the horizon, where it reduces to `f.z`.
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
    let uv = vec2<f32>(roughness, sqrt(clamp(1.0 - ndotv, 0.0, 1.0))) * (63.0 / 64.0)
        + vec2<f32>(0.5 / 64.0);
    let t = textureSampleLevel(ltc_lut, ibl_sampler, vec2<f32>(uv.x * 0.5, uv.y), 0.0);
    let albedo = textureSampleLevel(ltc_lut, ibl_sampler, vec2<f32>(uv.x * 0.5 + 0.5, uv.y), 0.0).xy;
    let m_inv = mat3x3<f32>(
        vec3<f32>(t.x, 0.0, t.y),
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(t.z, 0.0, t.w),
    );
    return albedo * ltc_polygon(m_inv * frame, c0, c1, c2, c3);
}

// Outgoing radiance from a one-sided rectangular emitter centred `rel` away from the shaded
// point, spanning `+-half_x +-half_y` and shining along `cross(half_y, half_x)`.
fn eval_rect_area_light(
    surf: BrdfSurface,
    roughness: f32,
    cc_rough: f32,
    sheen_rough: f32,
    rel: vec3<f32>,
    half_x: vec3<f32>,
    half_y: vec3<f32>,
    radiance: vec3<f32>,
) -> vec3<f32> {
    if dot(cross(half_y, half_x), rel) >= 0.0 {
        return vec3<f32>(0.0);
    }
    let c0 = rel + half_x + half_y;
    let c1 = rel - half_x + half_y;
    let c2 = rel - half_x - half_y;
    let c3 = rel + half_x - half_y;
    let frame = ltc_frame(surf.n, surf.v);

    let diffuse = ltc_polygon(frame, c0, c1, c2, c3);
    let spec = ltc_specular(frame, surf.ndotv, roughness, c0, c1, c2, c3);
    let kd = vec3<f32>(1.0) - f_schlick(surf.ndotv, surf.f0);
    var lit = kd * surf.albedo_diff * (PI * diffuse)
        + surf.f0 * spec.x + (vec3<f32>(1.0) - surf.f0) * spec.y;

    if surf.has_sheen {
        let sheen_albedo = textureSampleLevel(
            ibl_brdf_lut, ibl_sampler, vec2<f32>(surf.ndotv, sheen_rough), 0.0,
        ).z;
        lit += surf.sheen_scaled * (sheen_albedo * diffuse);
    }
    if surf.has_clearcoat {
        let coat = ltc_specular(frame, surf.ndotv, cc_rough, c0, c1, c2, c3);
        let f_coat = 0.04 + 0.96 * pow5(clamp(1.0 - surf.ndotv, 0.0, 1.0));
        lit = lit * (1.0 - surf.clearcoat * f_coat)
            + vec3<f32>(surf.clearcoat * (0.04 * coat.x + 0.96 * coat.y));
    }
    return lit * radiance;
}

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
    surf.has_aniso = true;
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

// ---- Thin-film iridescence (Belcour & Barla 2017, as specified by KHR_materials_iridescence)

// Spectral integration of a phase shift against Gaussian fits of the CIE colour matching
// functions, returned as linear Rec.709.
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

// Reflectance of a base with Fresnel `base_f0` under a film of index `film_ior_in` and
// `thickness_nm`, seen from air at `cos1`.
fn irid_fresnel(film_ior_in: f32, cos1: f32, thickness_nm: f32, base_f0: vec3<f32>) -> vec3<f32> {
    // A vanishing film must vanish optically too.
    let film_ior = mix(1.0, film_ior_in, smoothstep(0.0, 0.03, thickness_nm));
    let sin2_sq = (1.0 - cos1 * cos1) / (film_ior * film_ior);
    let cos2_sq = 1.0 - sin2_sq;
    if cos2_sq < 0.0 {
        return vec3<f32>(1.0);
    }
    let cos2 = sqrt(cos2_sq);

    // Air -> film interface.
    let r0_root = (film_ior - 1.0) / (film_ior + 1.0);
    let r0 = r0_root * r0_root;
    let r12 = r0 + (1.0 - r0) * pow5(clamp(1.0 - cos1, 0.0, 1.0));
    let t121 = 1.0 - r12;
    let phi21 = select(PI, 0.0, film_ior < 1.0);

    // Film -> base interface.
    let root_f0 = sqrt(clamp(base_f0, vec3<f32>(0.0), vec3<f32>(0.9999)));
    let base_ior = (vec3<f32>(1.0) + root_f0) / (vec3<f32>(1.0) - root_f0);
    let r1_root = (base_ior - vec3<f32>(film_ior)) / (base_ior + vec3<f32>(film_ior));
    let r1 = r1_root * r1_root;
    let r23 = r1 + (vec3<f32>(1.0) - r1) * pow5(clamp(1.0 - cos2, 0.0, 1.0));
    let phi23 = select(vec3<f32>(0.0), vec3<f32>(PI), base_ior < vec3<f32>(film_ior));

    let opd = 2.0 * film_ior * thickness_nm * cos2;
    let phi = vec3<f32>(phi21) + phi23;

    let r123 = clamp(r12 * r23, vec3<f32>(1e-5), vec3<f32>(0.9999));
    let root_r123 = sqrt(r123);
    let rs = (t121 * t121) * r23 / (vec3<f32>(1.0) - r123);

    var reflectance = vec3<f32>(r12) + rs;
    var cm = rs - vec3<f32>(t121);
    for (var m: i32 = 1; m <= 2; m = m + 1) {
        cm = cm * root_r123;
        reflectance += cm * (2.0 * irid_sensitivity(f32(m) * opd, f32(m) * phi));
    }
    return max(reflectance, vec3<f32>(0.0));
}

// Specular F0 with a thin film of strength `factor` laid over a base of `base_f0`: the film's
// reflectance at the view angle, converted back to the normal-incidence value Schlick expects.
fn iridescent_f0(
    base_f0: vec3<f32>,
    ndotv: f32,
    factor: f32,
    film_ior: f32,
    thickness_nm: f32,
) -> vec3<f32> {
    let fresnel = irid_fresnel(film_ior, ndotv, thickness_nm, base_f0);
    let x5 = pow5(clamp(1.0 - ndotv, 0.0, 1.0));
    let film_f0 = clamp((fresnel - vec3<f32>(x5)) / max(1.0 - x5, 1e-3), vec3<f32>(0.0), vec3<f32>(1.0));
    return mix(base_f0, film_f0, factor);
}
"#;
