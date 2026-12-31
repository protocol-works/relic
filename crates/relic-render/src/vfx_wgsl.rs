//! Portable WGSL shader for [`crate::vfx::VfxPass`] (`wgpu::Features::empty()`,
//! `Limits::downlevel_defaults()`, verified across MSL, SPIR-V, and HLSL).
//!
//! Supports camera-facing and velocity-stretched billboards, half-texel-clamped flipbook frame
//! cross-fading (`floor(f)` ↔ `ceil(f)`), linear depth-buffer soft-fade against opaque geometry,
//! directional + hemisphere volumetric puff wrap lighting with Beer-Lambert forward-scatter
//! backlighting, distance fog, project colour-grading hooks, and Khronos PBR Neutral roll-off for
//! direct LDR targets alongside raw linear HDR output for [`crate::EffectComposer`].

pub(super) const VFX_WGSL: &str = r#"
struct VfxUniforms {
    view_proj: mat4x4<f32>,
    camera_pos_hdr: vec4<f32>,
    cam_right_proj_zz: vec4<f32>,
    cam_up_proj_wz: vec4<f32>,
    cam_fwd_ortho: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color_exposure: vec4<f32>,
    hemi_sky: vec4<f32>,
    hemi_ground: vec4<f32>,
    hemi_up: vec4<f32>,
    fog_color: vec4<f32>,
    fog_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: VfxUniforms;
@group(0) @binding(1) var scene_depth: texture_depth_2d;
@group(1) @binding(0) var vfx_sampler: sampler;
@group(1) @binding(1) var vfx_tex: texture_2d<f32>;

struct VertIn {
    @location(0) quad: vec2<f32>,
    @location(1) corner_uv: vec2<f32>,
    @location(2) inst_pos_width: vec4<f32>,
    @location(3) inst_vel_height: vec4<f32>,
    @location(4) inst_color: vec4<f32>,
    @location(5) inst_uv_a: vec4<f32>,
    @location(6) inst_uv_b: vec4<f32>,
    @location(7) inst_params: vec4<f32>,
    @location(8) inst_lighting: vec4<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) local_uv: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv_rect_a: vec4<f32>,
    @location(4) uv_rect_b: vec4<f32>,
    @location(5) basis_right: vec3<f32>,
    @location(6) basis_up: vec3<f32>,
    @location(7) params_a: vec4<f32>,
    @location(8) params_b: vec2<f32>,
};

fn linearize_depth(d: f32) -> f32 {
    if (u.cam_fwd_ortho.w > 0.5) {
        let denom = min(u.cam_right_proj_zz.w, -1e-6);
        return max((u.cam_up_proj_wz.w - d) / denom, 1e-4);
    }
    let denom = d + u.cam_right_proj_zz.w;
    let safe_denom = select(denom, -1e-6, abs(denom) < 1e-6);
    return max(u.cam_up_proj_wz.w / safe_denom, 1e-4);
}

fn hg_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.04);
    return (1.0 - g2) / (4.0 * 3.14159265 * pow(denom, 1.5));
}

fn pbr_neutral_ldr(color_in: vec3<f32>) -> vec3<f32> {
    let start_compression = 0.76;
    let desaturation = 0.15;
    var color = max(color_in, vec3<f32>(0.0));
    let x = min(color.r, min(color.g, color.b));
    let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
    color = color - vec3<f32>(offset);
    let peak = max(color.r, max(color.g, color.b));
    if (peak < start_compression) {
        return max(color, vec3<f32>(0.0));
    }
    let d = 1.0 - start_compression;
    let new_peak = 1.0 - d * d / (peak + d - start_compression);
    color = color * (new_peak / max(peak, 1e-6));
    let g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    return mix(color, vec3<f32>(new_peak), g);
}

fn sample_tile_uv(rect: vec4<f32>, local_uv: vec2<f32>, half_texel: vec2<f32>) -> vec2<f32> {
    let center = (rect.xy + rect.zw) * 0.5;
    let lo = min(rect.xy + half_texel, center);
    let hi = max(rect.zw - half_texel, center);
    return clamp(mix(rect.xy, rect.zw, local_uv), lo, hi);
}

@vertex
fn vs_main(v: VertIn) -> VertOut {
    let center = v.inst_pos_width.xyz;
    let base_w = max(v.inst_pos_width.w, 0.0);
    let base_h = max(v.inst_vel_height.w, 0.0);
    let max_stretch = v.inst_params.z;

    var axis_right = u.cam_right_proj_zz.xyz;
    var axis_up = u.cam_up_proj_wz.xyz;
    var final_w = base_w;
    let final_h = base_h;

    if (max_stretch > 1.0001) {
        let to_cam_raw = u.camera_pos_hdr.xyz - center;
        let to_cam_len = length(to_cam_raw);
        let plane_n = select(
            -u.cam_fwd_ortho.xyz,
            to_cam_raw / max(to_cam_len, 1e-5),
            u.cam_fwd_ortho.w < 0.5 && to_cam_len > 1e-4,
        );
        let scaled_v = v.inst_vel_height.xyz;
        let v_plane = scaled_v - plane_n * dot(scaled_v, plane_n);
        let v_len = length(v_plane);
        if (v_len > 1e-4) {
            let dir_along = v_plane / v_len;
            let perp_raw = cross(plane_n, dir_along);
            let perp_len = length(perp_raw);
            axis_right = dir_along;
            axis_up = select(
                u.cam_up_proj_wz.xyz,
                perp_raw / max(perp_len, 1e-5),
                perp_len > 1e-4,
            );
            final_w = base_w * clamp(1.0 + v_len, 1.0, max_stretch);
        }
    } else {
        let angle = v.inst_params.y;
        let c = cos(angle);
        let s = sin(angle);
        axis_right = u.cam_right_proj_zz.xyz * c + u.cam_up_proj_wz.xyz * s;
        axis_up = -u.cam_right_proj_zz.xyz * s + u.cam_up_proj_wz.xyz * c;
    }

    let world_pos = center + axis_right * (v.quad.x * final_w) + axis_up * (v.quad.y * final_h);

    var out: VertOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.local_uv = v.corner_uv;
    out.color = v.inst_color;
    out.uv_rect_a = v.inst_uv_a;
    out.uv_rect_b = v.inst_uv_b;
    out.basis_right = axis_right;
    out.basis_up = axis_up;
    out.params_a = vec4<f32>(
        v.inst_params.x,
        v.inst_params.w,
        v.inst_lighting.x,
        v.inst_lighting.y,
    );
    out.params_b = vec2<f32>(v.inst_lighting.z, v.inst_lighting.w);
    return out;
}

fn shade_vfx_common(in: VertOut, mode: u32) -> vec4<f32> {
    // Sample both flipbook frames in uniform control flow before any conditional early exit.
    let tex_dims = vec2<f32>(textureDimensions(vfx_tex));
    let half_texel = vec2<f32>(0.5) / max(tex_dims, vec2<f32>(1.0));
    let uv_a = sample_tile_uv(in.uv_rect_a, in.local_uv, half_texel);
    let uv_b = sample_tile_uv(in.uv_rect_b, in.local_uv, half_texel);
    let tex_a = textureSample(vfx_tex, vfx_sampler, uv_a);
    let tex_b = textureSample(vfx_tex, vfx_sampler, uv_b);
    let frame_blend = clamp(in.params_a.x, 0.0, 1.0);
    let tex = mix(tex_a, tex_b, frame_blend);

    let p = in.local_uv * 2.0 - vec2<f32>(1.0);
    let r2 = dot(p, p);
    let procedural = in.params_b.x > 0.5;
    if (procedural && r2 >= 1.0) {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }
    let radial_mask = select(1.0, (1.0 - r2) * (1.0 - r2), procedural);

    // Soft depth-fade against the resolved single-sample scene Depth32Float buffer.
    var soft_fade = 1.0;
    let fade_dist = in.params_a.y;
    if (fade_dist > 1e-5) {
        let depth_dims = vec2<i32>(textureDimensions(scene_depth));
        let px = clamp(
            vec2<i32>(in.clip_pos.xy),
            vec2<i32>(0),
            max(depth_dims - vec2<i32>(1), vec2<i32>(0)),
        );
        let scene_d = textureLoad(scene_depth, px, 0);
        if (scene_d < 0.999999) {
            let z_scene = linearize_depth(scene_d);
            let z_part = linearize_depth(in.clip_pos.z);
            let depth_diff = z_scene - z_part;
            if (depth_diff <= 0.0) {
                return vec4<f32>(0.0, 0.0, 0.0, -1.0);
            }
            soft_fade = smoothstep(0.0, fade_dist, depth_diff);
        }
    }

    let envelope = clamp(in.color.a * radial_mask * soft_fade, 0.0, 1.0);
    let raw_alpha = clamp(tex.a * envelope, 0.0, 1.0);

    if (mode != 2u && raw_alpha <= 0.0005) {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }

    var rgb = tex.rgb * in.color.rgb;

    // Volumetric spherical-impostor directional wrap + hemisphere + Beer-Lambert backlighting.
    let lit_factor = clamp(in.params_a.z, 0.0, 1.0);
    if (lit_factor > 1e-4) {
        let to_cam = u.camera_pos_hdr.xyz - in.world_pos;
        let to_cam_len = length(to_cam);
        let view_dir = select(
            -u.cam_fwd_ortho.xyz,
            to_cam / max(to_cam_len, 1e-5),
            to_cam_len > 1e-4,
        );
        let r2_clamped = clamp(r2, 0.0, 1.0);
        let nz = sqrt(max(1.0 - r2_clamped * 0.82, 0.04));
        let puff_n = normalize(
            in.basis_right * (p.x * 0.75) + in.basis_up * (-p.y * 0.75) + view_dir * nz,
        );

        let hemi_t = clamp(0.5 + 0.5 * dot(puff_n, u.hemi_up.xyz), 0.0, 1.0);
        var lit_rad = mix(u.hemi_ground.rgb, u.hemi_sky.rgb, hemi_t);

        let sun_intensity = u.sun_dir_intensity.w;
        if (sun_intensity > 1e-4) {
            let sun_dir = normalize(u.sun_dir_intensity.xyz);
            let wrap = 0.45;
            let n_dot_l = dot(puff_n, sun_dir);
            let wrapped_diff = pow(clamp((n_dot_l + wrap) / (1.0 + wrap), 0.0, 1.0), 1.35);

            // Beer-Lambert optical thickness attenuation + Henyey-Greenstein silver-lining scatter.
            let optical_density = clamp(tex.a * radial_mask, 0.0, 1.0);
            let transmittance = exp(-optical_density * 2.2);
            let cos_theta = dot(-view_dir, sun_dir);
            let phase = 0.35 + 2.4 * hg_phase(cos_theta, 0.55);
            let backlight = transmittance * phase * max(in.params_a.w, 0.0);

            lit_rad += u.sun_color_exposure.rgb * sun_intensity * (wrapped_diff + backlight);
        }

        rgb *= mix(vec3<f32>(1.0), lit_rad, lit_factor);
    }

    // Distance fog modulation (fades additive glow toward zero; mixes alpha/premul toward fog).
    let fog_weight = clamp(in.params_b.y, 0.0, 1.0);
    if (u.fog_params.y > 1e-4 && fog_weight > 0.0) {
        let dist = length(in.world_pos - u.camera_pos_hdr.xyz);
        let fog = clamp((dist - u.fog_params.x) / u.fog_params.y, 0.0, 1.0) * fog_weight;
        if (mode == 1u) {
            rgb *= (1.0 - fog);
        } else {
            rgb = mix(rgb, u.fog_color.rgb, fog);
        }
    }

    //@hook:    rgb = _relic_hook(rgb, in.world_pos);
    if (u.camera_pos_hdr.w < 0.5) {
        rgb = pbr_neutral_ldr(rgb * max(u.sun_color_exposure.w, 0.0));
    }

    if (mode == 2u) {
        let premul_rgb = max(rgb, vec3<f32>(0.0)) * envelope;
        let peak_rgb = max(premul_rgb.r, max(premul_rgb.g, premul_rgb.b));
        if (envelope <= 0.0005 || (raw_alpha <= 0.0005 && peak_rgb <= 0.0005)) {
            return vec4<f32>(0.0, 0.0, 0.0, -1.0);
        }
        return vec4<f32>(premul_rgb, raw_alpha);
    }

    return vec4<f32>(max(rgb, vec3<f32>(0.0)), raw_alpha);
}

@fragment
fn fs_alpha(in: VertOut) -> @location(0) vec4<f32> {
    let out = shade_vfx_common(in, 0u);
    if (out.a < 0.0) {
        discard;
    }
    return out;
}

@fragment
fn fs_additive(in: VertOut) -> @location(0) vec4<f32> {
    let out = shade_vfx_common(in, 1u);
    if (out.a < 0.0) {
        discard;
    }
    return out;
}

@fragment
fn fs_premultiplied(in: VertOut) -> @location(0) vec4<f32> {
    let out = shade_vfx_common(in, 2u);
    if (out.a < 0.0) {
        discard;
    }
    return out;
}
"#;
