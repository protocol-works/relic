//! Opt-in GPU vertex-shader foliage wind WGSL snippets (compiled only under
//! `#[cfg(feature = "foliage-wind")]`).
//!
//! Displaces foliage vertices directly in the vertex shader (multi-frequency trunk sway,
//! travelling world-space gust waves, and high-frequency leaf flutter, anchored at
//! `local_pos.y <= 0.0`) with zero CPU cost and zero per-frame instance buffer uploads.

/// Trailing uniform fields appended to `struct Uniforms` when `foliage-wind` is enabled.
pub(crate) const WIND_UNIFORM_FIELDS_WGSL: &str = r#"    wind_dir_strength: vec4<f32>,
    wind_params: vec4<f32>,
"#;

/// Values of [`WIND_UNIFORM_FIELDS_WGSL`]: the direction and strength of `wind`, then `time` (wrapped),
/// gust speed, gust frequency and turbulence. What is no number counts as calm.
pub(crate) fn wind_uniforms(wind: &relic_core::WindConfig, time: f32) -> [[f32; 4]; 2] {
    let number = |v: f32| if v.is_finite() { v.max(0.0) } else { 0.0 };
    let d = wind.normalized_direction();
    let time = if time.is_finite() {
        time.rem_euclid(1000.0)
    } else {
        0.0
    };
    [
        [d.x, d.y, d.z, number(wind.strength)],
        [
            time,
            number(wind.gust_speed),
            number(wind.gust_frequency),
            number(wind.turbulence).min(2.0),
        ],
    ]
}

/// Helper functions injected into mesh vertex shaders when `foliage-wind` is enabled.
///
/// All bitwise sub-expressions are explicitly parenthesized to satisfy Chrome Tint's strict
/// WGSL operator-precedence rules.
pub(crate) const WIND_HELPERS_WGSL: &str = r#"
fn unpack_rim_wind(packed: f32) -> vec2<f32> {
    if packed >= 0.0 {
        return vec2<f32>(packed, 0.0);
    }
    let bits = u32(floor(-packed + 0.5));
    let rim = f32((bits & 1023u)) * (2.0 / 1023.0);
    let sway = f32(((bits >> 10u) & 4095u)) * (8.0 / 4095.0);
    return vec2<f32>(rim, sway);
}

fn apply_foliage_wind(
    local_pos: vec3<f32>,
    uv: vec2<f32>,
    world_pos: vec3<f32>,
    inst_origin: vec3<f32>,
    wind_sway: f32,
) -> vec3<f32> {
    let strength = u.wind_dir_strength.w;
    if wind_sway <= 0.0 || strength <= 0.0 {
        return world_pos;
    }
    let h = max(local_pos.y, 0.0);
    if h <= 0.0 {
        return world_pos;
    }
    let wind_dir = u.wind_dir_strength.xyz;
    let cross_dir = vec3<f32>(-wind_dir.z, 0.0, wind_dir.x);
    let t = u.wind_params.x;
    let gust_speed = u.wind_params.y;
    let gust_freq = u.wind_params.z;
    let turb = u.wind_params.w;

    // Quadratic cantilever trunk bend anchored at local y <= 0, capped for tall canopies.
    let trunk_w = h * min(h, 1.5);
    let tip_w = h * (0.35 + 0.65 * clamp(uv.y, 0.0, 1.0));

    // Travelling world-space gust wave across instanced foliage.
    let gust_phase = dot(inst_origin.xz, wind_dir.xz) * gust_freq - t * gust_speed;
    let gust = 0.55 + 0.45 * sin(gust_phase) + 0.20 * sin(gust_phase * 2.13 + 1.3);

    // Per-instance trunk sway along and across the wind direction.
    let inst_phase = dot(inst_origin, vec3<f32>(1.7, 0.9, 2.3));
    let primary = 0.45 + 0.55 * sin(t * (1.4 + gust_speed * 0.35) + inst_phase);
    let sway_along = wind_dir * (trunk_w * primary * gust);
    let sway_cross = cross_dir * (trunk_w * 0.32 * sin(t * 1.9 + inst_phase * 1.7 + gust_phase * 0.5));

    // High-frequency per-vertex leaf flutter.
    let vert_phase = dot(world_pos, vec3<f32>(3.7, 2.3, 4.1));
    let flutter_a = sin(t * 6.3 + vert_phase);
    let flutter_b = cos(t * 8.1 + vert_phase * 1.37);
    let flutter = (wind_dir * flutter_a + cross_dir * flutter_b + vec3<f32>(0.0, 0.35 * flutter_a, 0.0))
        * (tip_w * turb * 0.22);

    let disp = (sway_along + sway_cross + flutter) * (strength * wind_sway);
    let horiz_sq = disp.x * disp.x + disp.z * disp.z;
    let arc_dip = -min(horiz_sq * 0.18, h * 0.25);
    return world_pos + disp + vec3<f32>(0.0, arc_dip, 0.0);
}
"#;
