//! WGSL shaders for the opt-in separable 2-pass (H + V) Jiménez / Burley screen-space subsurface
//! scattering stage (`--features pbr-sss`).

/// Fullscreen fragment body compiled behind `FULLSCREEN_VS_WGSL` and `SSAO_DEPTH_{1X,MSAA}_DECL`.
///
/// Bindings:
/// - `@group(0) @binding(0)`: [`super::sss::SssUniforms`]
/// - `@group(0) @binding(1)`: scene `Depth32Float` (`load_depth(px: vec2<i32>) -> f32`)
/// - `@group(0) @binding(2)`: HDR source color (`texture_2d<f32>`)
/// - `@group(0) @binding(3)`: clamp-to-edge bilinear sampler
pub(super) const SSS_BODY_WGSL: &str = r#"
struct SssUniforms {
    // [width, height, 1.0 / width, 1.0 / height]
    viewport: vec4<f32>,
    // [proj_y, proj_22, proj_32, is_ortho]
    proj_params: vec4<f32>,
    // [strength, world_radius, depth_threshold, max_uv_radius]
    scatter_params: vec4<f32>,
    // [falloff_r, falloff_g, falloff_b, 0.0]
    falloff: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SssUniforms;
@group(0) @binding(2) var src_tex: texture_2d<f32>;
@group(0) @binding(3) var lin_sampler: sampler;

const SKY_DEPTH_CUTOFF: f32 = 0.99999;

// 5-pair (11-tap total) non-uniform importance offsets along the separable axis.
const TAP_OFFSETS: array<f32, 5> = array<f32, 5>(0.12, 0.28, 0.50, 0.75, 1.00);
// Trapezoidal quadrature widths matching TAP_OFFSETS.
const TAP_WIDTHS: array<f32, 5> = array<f32, 5>(0.14, 0.19, 0.23, 0.25, 0.25);

fn clamp_px(px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(px, vec2<i32>(0), max_px);
}

fn linearize_depth(d: f32) -> f32 {
    if u.proj_params.w > 0.5 {
        let denom = min(u.proj_params.y, -1e-6);
        return max((u.proj_params.z - d) / denom, 1e-4);
    }
    let denom = d + u.proj_params.y;
    let safe_denom = select(denom, -1e-6, abs(denom) < 1e-6);
    return max(u.proj_params.z / safe_denom, 1e-4);
}

// Normalized Burley / Jimenez 2-exponential diffusion profile R(r, d) per RGB channel.
fn burley_profile(r: f32, d: vec3<f32>) -> vec3<f32> {
    let inv_d = 1.0 / d;
    return (exp(-r * 2.5 * inv_d) + exp(-r * 0.85 * inv_d)) * inv_d;
}

fn sss_pass(uv: vec2<f32>, axis: vec2<f32>) -> vec4<f32> {
    let center_px = clamp_px(vec2<i32>(floor(uv * u.viewport.xy)));
    let center_color = textureLoad(src_tex, center_px, 0);
    let center_depth = load_depth(center_px);

    // Sky / background pixels stay untouched (zero scatter, zero bleed).
    let strength = u.scatter_params.x;
    if center_depth >= SKY_DEPTH_CUTOFF || strength <= 1e-5 {
        return center_color;
    }

    let z_center = linearize_depth(center_depth);
    let aspect = max(u.viewport.x * u.viewport.w, 0.1);
    let radius_v = select(
        0.5 * u.scatter_params.y * u.proj_params.x / max(z_center, 0.05),
        0.5 * u.scatter_params.y * u.proj_params.x,
        u.proj_params.w > 0.5,
    );
    let max_uv = u.scatter_params.w;
    let uv_radius = vec2<f32>(
        clamp(radius_v / aspect, 0.0, max_uv),
        clamp(radius_v, 0.0, max_uv),
    );
    let step_uv = axis * uv_radius;

    // If the projected scatter width is sub-pixel, skip the tap loop cleanly.
    if dot(step_uv * u.viewport.xy, step_uv * u.viewport.xy) < 0.04 {
        return center_color;
    }

    let d = clamp(u.falloff.xyz, vec3<f32>(0.05), vec3<f32>(1.0));
    let depth_thresh = u.scatter_params.z;
    let half_texel = 0.5 * u.viewport.zw;
    let uv_min = half_texel;
    let uv_max = vec2<f32>(1.0) - half_texel;

    // Center tap weight (strong Burley central peak preserves crisp micro-detail and speculars).
    let w_center = vec3<f32>(0.36) / d;
    var color_sum = center_color.rgb * w_center;
    var weight_sum = w_center;

    for (var i: i32 = 0; i < 5; i = i + 1) {
        let t = TAP_OFFSETS[i];
        let w_tap = burley_profile(t, d) * TAP_WIDTHS[i];
        let delta = step_uv * t;

        // Positive side
        let uv_pos = uv + delta;
        if uv_pos.x >= 0.0 && uv_pos.x <= 1.0 && uv_pos.y >= 0.0 && uv_pos.y <= 1.0 {
            let px_pos = clamp_px(vec2<i32>(floor(uv_pos * u.viewport.xy)));
            let d_pos = load_depth(px_pos);
            if d_pos < SKY_DEPTH_CUTOFF {
                let z_pos = linearize_depth(d_pos);
                let rel_dz = abs(z_pos - z_center) / max(z_center, 0.05);
                if rel_dz < depth_thresh {
                    let bilateral = 1.0 - smoothstep(depth_thresh * 0.3, depth_thresh, rel_dz);
                    let w = w_tap * bilateral;
                    let s_col = textureSampleLevel(
                        src_tex,
                        lin_sampler,
                        clamp(uv_pos, uv_min, uv_max),
                        0.0,
                    ).rgb;
                    color_sum += s_col * w;
                    weight_sum += w;
                }
            }
        }

        // Negative side
        let uv_neg = uv - delta;
        if uv_neg.x >= 0.0 && uv_neg.x <= 1.0 && uv_neg.y >= 0.0 && uv_neg.y <= 1.0 {
            let px_neg = clamp_px(vec2<i32>(floor(uv_neg * u.viewport.xy)));
            let d_neg = load_depth(px_neg);
            if d_neg < SKY_DEPTH_CUTOFF {
                let z_neg = linearize_depth(d_neg);
                let rel_dz = abs(z_neg - z_center) / max(z_center, 0.05);
                if rel_dz < depth_thresh {
                    let bilateral = 1.0 - smoothstep(depth_thresh * 0.3, depth_thresh, rel_dz);
                    let w = w_tap * bilateral;
                    let s_col = textureSampleLevel(
                        src_tex,
                        lin_sampler,
                        clamp(uv_neg, uv_min, uv_max),
                        0.0,
                    ).rgb;
                    color_sum += s_col * w;
                    weight_sum += w;
                }
            }
        }
    }

    let scattered = color_sum / max(weight_sum, vec3<f32>(1e-5));
    let blended = mix(center_color.rgb, scattered, strength);
    return vec4<f32>(blended, center_color.a);
}

@fragment
fn fs_sss_h(in: FsOut) -> @location(0) vec4<f32> {
    return sss_pass(in.uv, vec2<f32>(1.0, 0.0));
}

@fragment
fn fs_sss_v(in: FsOut) -> @location(0) vec4<f32> {
    return sss_pass(in.uv, vec2<f32>(0.0, 1.0));
}
"#;
