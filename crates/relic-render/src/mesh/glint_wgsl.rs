//! Constant-time O(1), memory-free stochastic microfacet glint lobe inspired by Kemppinen et al.
//! (SIGGRAPH Asia 2025, ACM TOG 44(6)) for [`super::InstancedMeshPass`] and [`crate::VatMeshPass`].
//!
//! Relies on the including module for `PI`, `TAU`, and `BrdfSurface`. Takes only pre-computed
//! screen-space UV derivatives (`duv1`, `duv2`) so evaluation is legal inside per-instance
//! branches across every WebGPU / Naga / Tint backend.

/// WGSL helpers for unpacking per-instance AO + glint parameters and evaluating the O(1)
/// multi-scale stochastic microfacet glint NDF.
pub(crate) const GLINT_WGSL: &str = r#"
// Unpacks `(ao_intensity, glint_strength, glint_density)` from `shadow_flags[1]`.
// Non-negative values are plain `ao_intensity` with glints disabled (`strength = 0.0`).
fn unpack_ao_glint(packed: f32) -> vec3<f32> {
    if packed >= 0.0 {
        return vec3<f32>(clamp(packed, 0.0, 1.0), 0.0, 64.0);
    }
    let bits = u32(floor(-packed + 0.5));
    let ao = f32((bits >> 17u) & 127u) * (1.0 / 127.0);
    let strength = f32((bits >> 8u) & 511u) * (4.0 / 511.0);
    let density = exp2(f32(bits & 255u) * (14.0 / 255.0));
    return vec3<f32>(ao, strength, density);
}

// Deterministic PCG-style 3D integer hash returning 3 independent uniform floats in `[0, 1)`.
fn glint_hash3(p: vec3<i32>) -> vec3<f32> {
    var v = bitcast<vec3<u32>>(p);
    v = v * 1664525u + vec3<u32>(1013904223u);
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return vec3<f32>(v & vec3<u32>(0x00ffffffu)) * (1.0 / 16777216.0);
}

// Builds a stable UV-aligned tangent `T` orthogonal to `n` (with an arbitrary orthonormal fallback
// when UVs are degenerate).
fn glint_tangent_frame(
    n: vec3<f32>,
    dp1: vec3<f32>,
    dp2: vec3<f32>,
    duv1: vec2<f32>,
    duv2: vec2<f32>,
) -> vec3<f32> {
    let duv_len2 = dot(duv1, duv1) + dot(duv2, duv2);
    let det = duv1.x * duv2.y - duv1.y * duv2.x;
    if abs(det) > 1e-6 * duv_len2 {
        let sign_det = select(-1.0, 1.0, det >= 0.0);
        let pu = (dp1 * duv2.y - dp2 * duv1.y) * sign_det;
        let t_ortho = pu - n * dot(n, pu);
        let len2 = dot(t_ortho, t_ortho);
        if len2 > 1e-10 {
            return t_ortho * inverseSqrt(len2);
        }
    }
    let axis = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.9);
    return normalize(axis - n * dot(axis, n));
}

// Single-pyramid-level O(1) stochastic microfacet NDF evaluation at integer scale `level`.
// Evaluates a 2x2 bilinear neighborhood of microfacet grid cells in UV space so sparkles vary
// smoothly across cell boundaries while remaining strictly constant-time.
fn eval_glint_level(
    p: vec2<f32>,
    level: i32,
    slope_h: vec2<f32>,
    macro_sigma: f32,
    micro_r2: f32,
) -> f32 {
    let scale = exp2(-f32(level));
    let gp = p * scale;
    let base = vec2<i32>(floor(gp));
    let frac = gp - vec2<f32>(base);

    // Distance-based variance damping: as a pixel covers many cells (`level > 0`), stochastic
    // sparkle contrast smoothly attenuates toward zero to prevent distant aliasing.
    let level_atten = 1.0 / (1.0 + 0.35 * f32(level) * f32(level));

    var accum = 0.0;
    for (var oy: i32 = 0; oy <= 1; oy = oy + 1) {
        let wy = select(1.0 - frac.y, frac.y, oy == 1);
        for (var ox: i32 = 0; ox <= 1; ox = ox + 1) {
            let wx = select(1.0 - frac.x, frac.x, ox == 1);
            let cell = base + vec2<i32>(ox, oy);
            let rnd = glint_hash3(vec3<i32>(cell.x, cell.y, level));

            // Box-Muller Gaussian microfacet slope drawn from the macro roughness distribution.
            let u1 = max(rnd.x, 1e-5);
            let u2 = rnd.y * TAU;
            let rad = macro_sigma * sqrt(-2.0 * log(u1));
            let m_slope = vec2<f32>(cos(u2), sin(u2)) * rad;

            // Sharp Gaussian glint lobe around the stochastic microfacet slope.
            let diff = slope_h - m_slope;
            let dist2 = dot(diff, diff);
            let sparkle = exp(-dist2 / max(2.0 * micro_r2, 1e-5)) * (0.4 + 0.6 * rnd.z);
            accum += (wx * wy) * sparkle;
        }
    }
    return accum * level_atten / max(TAU * micro_r2, 1e-3);
}

// Constant-time O(1) screen-footprint stochastic microfacet glint NDF for half-vector `h`.
fn eval_stochastic_glint_ndf(surf: BrdfSurface, h: vec3<f32>, ndoth: f32) -> f32 {
    if ndoth <= 1e-3 {
        return 0.0;
    }
    let inv_ndoth = 1.0 / max(ndoth, 0.05);
    let slope_h = vec2<f32>(dot(h, surf.glint_t), dot(h, surf.glint_b)) * inv_ndoth;

    let macro_sigma = max(sqrt(surf.alpha2), 0.04) * 0.75;
    // Microfacet angular aperture: tight enough for crisp sparkles, wide enough to remain stable.
    let micro_sigma = clamp(macro_sigma * 0.14, 0.012, 0.08);
    let micro_r2 = micro_sigma * micro_sigma;

    let p = surf.glint_uv * surf.glint_density;
    let fp = max(surf.glint_footprint * surf.glint_density, 1e-4);
    let lod = clamp(log2(fp), 0.0, 12.0);
    let l0 = i32(floor(lod));
    let frac_lod = fract(lod);

    let g0 = eval_glint_level(p, l0, slope_h, macro_sigma, micro_r2);
    let g1 = eval_glint_level(p, l0 + 1, slope_h, macro_sigma, micro_r2);
    // Jacobian from slope space to solid angle: `1 / (ndoth^4)` clamped for grazing stability.
    let ndoth2 = ndoth * ndoth;
    let jacobian = 1.0 / max(ndoth2 * ndoth2, 0.05);
    return mix(g0, g1, frac_lod) * jacobian * 0.035;
}
"#;
