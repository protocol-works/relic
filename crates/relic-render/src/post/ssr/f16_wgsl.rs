//! Half-precision (`enable f16;`) WGSL variant for the SSR full-resolution bilateral / Fresnel
//! composite (`wgpu::Features::SHADER_F16`).

/// Full-resolution bilateral + normal-steered mirror composite in `f16` RGB/Fresnel math.
pub(super) const SSR_COMPOSITE_F16_WGSL: &str = r#"
@group(0) @binding(2) var color_tex: texture_2d<f32>;
@group(0) @binding(3) var trace_hit_tex: texture_2d<f32>;
@group(0) @binding(4) var refl_half_tex: texture_2d<f32>;
@group(0) @binding(5) var surface_nr_tex: texture_2d<f32>;
@group(0) @binding(6) var surface_f0_tex: texture_2d<f32>;
@group(0) @binding(7) var surface_depth_tex: texture_depth_2d;
@group(0) @binding(8) var tri_sampler: sampler;

fn pow5_h(x: f16) -> f16 {
    let x2 = x * x;
    return x2 * x2 * x;
}

@fragment
fn fs_ssr_composite(in: FsOut) -> @location(0) vec4<f32> {
    let full_max = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    let px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), full_max);
    let color = textureLoad(color_tex, px, 0);
    let base_rgb = clamp(vec3<f16>(color.rgb), vec3<f16>(0.0h), vec3<f16>(65000.0h));
    let base = vec4<f32>(vec3<f32>(base_rgb), color.a);

    let depth = load_depth(px);
    if depth >= 0.99999 {
        return base;
    }
    let surface = textureLoad(surface_nr_tex, px, 0);
    let roughness = surface.b;
    let max_roughness = u.params.w;
    if surface.a < 0.5 || roughness >= max_roughness {
        return base;
    }
    let surface_f0 = textureLoad(surface_f0_tex, px, 0);
    let receiver_mask = surface_f0.a;
    if receiver_mask <= 1e-3 {
        return base;
    }
    let dist = linear_dist(depth);
    let s_depth = textureLoad(surface_depth_tex, px, 0);
    if abs(s_depth - depth) > 1e-5 && abs(linear_dist(s_depth) - dist) > 0.02 * dist + 0.005 {
        return base;
    }

    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
    let p = view_pos(uv, depth);
    let n = decode_oct_normal_01(surface.xy);
    let n_h = vec3<f16>(n);
    let is_persp = u.proj[3][3] < 0.5;
    let v = select(vec3<f32>(0.0, 0.0, -1.0), normalize(p), is_persp);
    let rough_fade = f16(1.0 - smoothstep(max_roughness * 0.6, max_roughness, roughness));
    let half_max = max(vec2<i32>(u.half_viewport.xy) - vec2<i32>(1), vec2<i32>(0));

    var reflected = vec3<f16>(0.0h);
    var ray_conf = 0.0h;

    if roughness > 0.03 {
        let pos = (vec2<f32>(px) + vec2<f32>(0.5)) * 0.5 - vec2<f32>(0.5);
        let base_h = vec2<i32>(floor(pos));
        let f = vec2<f16>(pos - floor(pos));
        var b_rgb = vec3<f16>(0.0h);
        var b_conf = 0.0h;
        var b_w = 0.0h;
        let depth_scale = 1.0 / max(0.06 * (1.0 - depth) + 1e-4, 1e-4);
        for (var j: i32 = 0; j <= 1; j = j + 1) {
            for (var i: i32 = 0; i <= 1; i = i + 1) {
                let tap_h = clamp(base_h + vec2<i32>(i, j), vec2<i32>(0), half_max);
                let bil = select(1.0h - f.x, f.x, i == 1) * select(1.0h - f.y, f.y, j == 1);
                let sample_refl = vec4<f16>(textureLoad(refl_half_tex, tap_h, 0));
                let rep_px = clamp(tap_h * 2, vec2<i32>(0), full_max);
                let tap_s = textureLoad(surface_nr_tex, rep_px, 0);
                var w = bil;
                if tap_s.a >= 0.5 {
                    let tap_n = vec3<f16>(decode_oct_normal_01(tap_s.xy));
                    let ndot = max(dot(n_h, tap_n), 0.0h);
                    let ndot2 = ndot * ndot;
                    let dw = f16(max(0.0, 1.0 - abs(load_depth(rep_px) - depth) * depth_scale));
                    w *= (ndot2 * ndot2) * dw;
                } else {
                    w *= 0.02h;
                }
                b_rgb += sample_refl.rgb * w;
                b_conf += sample_refl.a * w;
                b_w += w;
            }
        }
        if b_w > 1e-4h {
            let inv_bw = 1.0h / b_w;
            reflected = b_rgb * inv_bw;
            ray_conf = b_conf * inv_bw;
        } else {
            let fb = vec4<f16>(textureSampleLevel(refl_half_tex, tri_sampler, uv, 0.0));
            reflected = fb.rgb;
            ray_conf = fb.a;
        }
    }

    let mirror_blend = f16(1.0 - smoothstep(0.03, 0.075, roughness));
    if mirror_blend > 0.0h {
        let base_h = clamp((px - vec2<i32>(1)) / 2, vec2<i32>(0), half_max);
        var best_hit = vec4<f32>(0.0);
        for (var qy: i32 = 0; qy <= 1; qy = qy + 1) {
            for (var qx: i32 = 0; qx <= 1; qx = qx + 1) {
                let h = textureLoad(trace_hit_tex, clamp(base_h + vec2<i32>(qx, qy), vec2<i32>(0), half_max), 0);
                if h.w > best_hit.w {
                    best_hit = h;
                }
            }
        }
        if best_hit.w > 1e-4 {
            let best_p_hit = view_pos(best_hit.xy, clamp(1.0 - best_hit.z, 0.0, 0.99999));
            let d_mirror = distance(best_p_hit, p);
            let r_mirror = reflect(v, n);
            let steered = project(p + r_mirror * d_mirror);
            var mirror_uv = best_hit.xy;
            if all(steered.xy > vec2<f32>(0.001))
                && all(steered.xy < vec2<f32>(0.999))
                && steered.z > 0.0
                && steered.z < 0.99999
            {
                let steered_px = clamp(vec2<i32>(steered.xy * u.viewport.xy), vec2<i32>(0), full_max);
                let actual_d = linear_dist(load_depth(steered_px));
                let expect_d = linear_dist(steered.z);
                if abs(actual_d - expect_d) <= max(u.params.y * 1.5, 0.08 * dist) {
                    mirror_uv = steered.xy;
                }
            }
            let mirror_rgb = clamp(
                vec3<f16>(textureSampleLevel(color_tex, tri_sampler, mirror_uv, 0.0).rgb),
                vec3<f16>(0.0h),
                vec3<f16>(65000.0h),
            );
            reflected = mix(reflected, mirror_rgb, mirror_blend);
            ray_conf = mix(ray_conf, f16(best_hit.w), mirror_blend);
        } else if roughness <= 0.03 {
            ray_conf = 0.0h;
        }
    }

    let confidence = clamp(ray_conf * rough_fade, 0.0h, 1.0h);
    if confidence <= 1e-4h {
        return base;
    }

    let f0 = vec3<f16>(surface_f0.rgb);
    let rough_h = f16(roughness);
    let ndv = clamp(dot(n_h, vec3<f16>(-v)), 0.0h, 1.0h);
    let fresnel = f0 + (max(vec3<f16>(1.0h - rough_h), f0) - f0) * pow5_h(1.0h - ndv);
    let weight = confidence * f16(max(u.params.z, 0.0) * receiver_mask);
    let k_s = clamp(fresnel * weight, vec3<f16>(0.0h), vec3<f16>(1.0h));
    let base_lum = dot(base_rgb, vec3<f16>(0.2126h, 0.7152h, 0.0722h));
    let direct_shield = clamp((base_lum - 1.0h) * 0.5h, 0.0h, 1.0h);
    let metallic_est = clamp((max(f0.r, max(f0.g, f0.b)) - 0.04h) * f16(1.0 / 0.96), 0.0h, 1.0h);
    let replace_k = k_s * mix(0.25h, 1.0h, metallic_est) * (1.0h - direct_shield);
    let out_rgb = base_rgb * (vec3<f16>(1.0h) - replace_k) + reflected * k_s;
    return vec4<f32>(vec3<f32>(out_rgb), base.a);
}
"#;

#[cfg(test)]
mod tests {
    use wgpu::naga::front::wgsl;
    use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

    use super::*;
    use crate::post::shaders::{FULLSCREEN_VS_WGSL, SSAO_DEPTH_1X_DECL, SSAO_DEPTH_MSAA_DECL};
    use crate::post::ssr_wgsl::SSR_UNIFORMS_WGSL;

    #[test]
    fn ssr_f16_wgsl_passes_validate() {
        for (label, depth_decl) in [("1x", SSAO_DEPTH_1X_DECL), ("msaa", SSAO_DEPTH_MSAA_DECL)] {
            let comp = format!(
                "enable f16;\n{FULLSCREEN_VS_WGSL}\n{depth_decl}\n{SSR_UNIFORMS_WGSL}\n{SSR_COMPOSITE_F16_WGSL}"
            );
            let module = wgsl::parse_str(&comp)
                .unwrap_or_else(|e| panic!("ssr f16 composite ({label}) parse: {e}"));
            Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16)
                .validate(&module)
                .unwrap_or_else(|e| panic!("ssr f16 composite ({label}) validate: {e:?}"));
        }
    }
}
