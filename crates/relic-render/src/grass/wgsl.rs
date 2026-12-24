//! WGSL shader source for opt-in instanced analytical Cubic-Bezier grass blades.
//!
//! Portable across `wgpu::Features::empty()` and `wgpu::Limits::downlevel_defaults()`:
//! uses zero vertex buffers, zero instance buffers, zero storage buffers, and zero alpha-cutout
//! overdraw. Each blade is generated in the vertex shader as a 7-vertex tapered triangle strip
//! along an analytical 4-point Cubic Bezier curve with deterministic GPU hash scatter, layered
//! travelling wind gusts, radial sphere trampling, analytic Bezier tangent/normal, CSM sun
//! shadows, backlit subsurface tip translucency, and smooth distance fade.

pub(super) const GRASS_WGSL: &str = r#"
struct ShadowSlot {
    light_view_proj: mat4x4<f32>,
    atlas_rect_bias: vec4<f32>,
};

struct GrassUniforms {
    view_proj: mat4x4<f32>,
    camera_pos_time: vec4<f32>,
    field_center_fade: vec4<f32>,
    area_blade_dims: vec4<f32>,
    wind_params: vec4<f32>,
    scatter_meta: vec4<u32>,
    base_color_trans: vec4<f32>,
    tip_color_pad: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color_hdr: vec4<f32>,
    ambient_color_int: vec4<f32>,
    hemi_sky_int: vec4<f32>,
    hemi_ground_env: vec4<f32>,
    fog_color_near: vec4<f32>,
    fog_far_shadow: vec4<f32>,
    interactor_pos_rad: array<vec4<f32>, 4>,
    interactor_strengths: vec4<f32>,
    csm_splits: vec4<f32>,
    shadow_slots: array<ShadowSlot, 4>,
    film: array<vec4<f32>, 19>,
};

@group(0) @binding(0) var<uniform> u: GrassUniforms;
@group(0) @binding(1) var shadow_atlas: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) blade_t: f32,
    @location(3) blade_tint: f32,
};

fn hash_u32(v_in: u32) -> u32 {
    var v = (v_in ^ 61u) ^ (v_in >> 16u);
    v = v + (v << 3u);
    v = v ^ (v >> 4u);
    v = v * 0x27d4eb2du;
    v = v ^ (v >> 15u);
    return v;
}

fn u32_to_f01(v: u32) -> f32 {
    return f32(v & 0x00ffffffu) * (1.0 / 16777216.0);
}

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VertexOut {
    var out: VertexOut;

    let grid_side = max(u.scatter_meta.y, 1u);
    let gx = iid % grid_side;
    let gz = iid / grid_side;

    let seed_mix = u.scatter_meta.z * 747796405u;
    let h0 = hash_u32((iid ^ seed_mix) + 2891336453u);
    let h1 = hash_u32(h0 ^ 0x9e3779b9u);
    let h2 = hash_u32(h1 ^ 0x85ebca6bu);
    let h3 = hash_u32(h2 ^ 0xc2b2ae35u);

    let jx = u32_to_f01(h0);
    let jz = u32_to_f01(h1);
    let uv_x = (f32(gx) + jx) / f32(grid_side) - 0.5;
    let uv_z = (f32(gz) + jz) / f32(grid_side) - 0.5;

    let root_xz = u.field_center_fade.xz
        + vec2<f32>(uv_x * u.area_blade_dims.x, uv_z * u.area_blade_dims.y);
    let root_pos = vec3<f32>(root_xz.x, u.field_center_fade.y, root_xz.y);

    let cam_dist = length(root_pos - u.camera_pos_time.xyz);
    let fade_end = max(u.field_center_fade.w, 4.0);
    let dist_scale = 1.0 - smoothstep(fade_end * 0.72, fade_end, cam_dist);
    if (dist_scale <= 0.001) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.world_pos = root_pos;
        out.normal = vec3<f32>(0.0, 1.0, 0.0);
        out.blade_t = 0.0;
        out.blade_tint = 0.5;
        return out;
    }

    // 7-vertex tapered triangle strip: rows 0, 1, 2 (left/right pairs) + vertex 6 (pointed tip).
    let row = vid >> 1u;
    let t = min(f32(row) * (1.0 / 3.0), 1.0);
    let side_pair = select(-1.0, 1.0, (vid & 1u) != 0u);
    let side = select(side_pair, 0.0, vid == 6u);

    let yaw = u32_to_f01(h2) * 6.2831853;
    let height_var = mix(0.68, 1.38, u32_to_f01(h3));
    let width_var = mix(0.80, 1.24, u32_to_f01(h0 ^ h2));
    let h = u.area_blade_dims.z * height_var * dist_scale;
    let w = u.area_blade_dims.w * width_var * dist_scale;

    let blade_dir = vec2<f32>(cos(yaw), sin(yaw));
    let blade_right_xz = vec2<f32>(-blade_dir.y, blade_dir.x);
    let rest_lean = blade_dir * (h * mix(0.14, 0.42, u32_to_f01(h1 ^ h3)));

    // Layered travelling wind gusts + oblique turbulence + high-frequency tip flutter.
    let wind_dir = u.wind_params.xy;
    let wind_perp = vec2<f32>(-wind_dir.y, wind_dir.x);
    let wind_str = u.wind_params.z;
    let wt = u.camera_pos_time.w * u.wind_params.w;
    let phase_n = u32_to_f01(h2 ^ h3);

    let gust_wave = sin(
        dot(root_xz, wind_dir) * 0.24 - wt * 1.9
        + sin(dot(root_xz, wind_perp) * 0.14) * 1.25
    );
    let gust_env = 0.52 + 0.48 * sin(dot(root_xz, wind_dir) * 0.10 - wt * 0.85);
    let cross_wave = sin(dot(root_xz, wind_perp) * 0.46 - wt * 2.6 + phase_n * 6.2831853);
    let flutter = sin(wt * 5.2 + phase_n * 6.2831853) * 0.07;
    let wind_along = (0.35 + 0.65 * (gust_wave * 0.5 + 0.5)) * gust_env + flutter;
    let wind_disp = (wind_dir * wind_along + wind_perp * (cross_wave * 0.18))
        * (h * 0.62 * wind_str);

    // Radial trampling bend away from up to 4 dynamic spheres/players.
    var trample_disp = vec2<f32>(0.0, 0.0);
    var trample_squash = 0.0;
    let inter_count = min(u.scatter_meta.w, 4u);
    for (var i = 0u; i < inter_count; i = i + 1u) {
        let inter = u.interactor_pos_rad[i];
        let strength = u.interactor_strengths[i];
        let delta = root_pos - inter.xyz;
        let dist = length(delta);
        let r = max(inter.w, 1e-4);
        let falloff = 1.0 - smoothstep(r * 0.18, r * 1.48, dist);
        if (falloff > 0.001 && strength > 0.001) {
            let push_xz = normalize(delta.xz + vec2<f32>(1e-4, 0.0));
            trample_disp = trample_disp + push_xz * (h * 1.05 * falloff * strength);
            trample_squash = max(trample_squash, falloff * min(strength, 1.0));
        }
    }

    // Arc-length-preserving 4-point Cubic Bezier spine B(t) and analytic tangent B'(t).
    var lean_xz = rest_lean + wind_disp + trample_disp;
    let lean_len = length(lean_xz);
    let max_lean = h * 0.94;
    if (lean_len > max_lean && lean_len > 1e-5) {
        lean_xz = lean_xz * (max_lean / lean_len);
    }
    let tip_y = sqrt(max(h * h - dot(lean_xz, lean_xz), 0.04 * h * h))
        * (1.0 - 0.34 * trample_squash);

    let p1 = vec3<f32>(
        lean_xz.x * 0.22,
        h * 0.36 * (1.0 - 0.22 * trample_squash),
        lean_xz.y * 0.22,
    );
    let p2 = vec3<f32>(
        lean_xz.x * 0.68,
        mix(h * 0.72, tip_y * 0.86, 0.5),
        lean_xz.y * 0.68,
    );
    let p3 = vec3<f32>(lean_xz.x, tip_y, lean_xz.y);

    let u_t = 1.0 - t;
    let spine = (3.0 * u_t * u_t * t) * p1
        + (3.0 * u_t * t * t) * p2
        + (t * t * t) * p3;
    let tangent_raw = (3.0 * u_t * u_t) * p1
        + (6.0 * u_t * t) * (p2 - p1)
        + (3.0 * t * t) * (p3 - p2);
    let tangent = normalize(tangent_raw + vec3<f32>(0.0, 1e-5, 0.0));

    let half_w = 0.5 * w * (1.0 - t * t * 0.88);
    let right_3d = vec3<f32>(blade_right_xz.x, 0.0, blade_right_xz.y);
    let world_pos = root_pos + spine + right_3d * (side * half_w);

    let face_n = normalize(cross(right_3d, tangent));
    let curved_n = normalize(face_n + right_3d * (side * 0.36));

    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.normal = curved_n;
    out.blade_t = t;
    out.blade_tint = u32_to_f01(h0 ^ h1);
    return out;
}

fn sample_shadow_slot(slot: ShadowSlot, world_pos: vec3<f32>, normal: vec3<f32>, sun_dir: vec3<f32>) -> f32 {
    let ndl = max(dot(normal, sun_dir), 0.0);
    let normal_off = normal * (0.02 + 0.06 * (1.0 - ndl));
    let clip = slot.light_view_proj * vec4<f32>(world_pos + normal_off, 1.0);
    if (abs(clip.w) < 1e-6) {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let depth = ndc.z - slot.atlas_rect_bias.w;
    let in_bounds = uv.x >= 0.002 && uv.x <= 0.998 && uv.y >= 0.002 && uv.y <= 0.998 && depth >= 0.0 && depth <= 1.0;
    let atlas_uv = slot.atlas_rect_bias.xy + clamp(uv, vec2<f32>(0.002), vec2<f32>(0.998)) * slot.atlas_rect_bias.z;
    let texel = 1.0 / max(u.fog_far_shadow.w, 1.0);
    let s0 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, atlas_uv, depth);
    let s1 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, atlas_uv + vec2<f32>(texel, 0.0), depth);
    let s2 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, atlas_uv - vec2<f32>(texel, 0.0), depth);
    let s3 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, atlas_uv + vec2<f32>(0.0, texel), depth);
    let s4 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, atlas_uv - vec2<f32>(0.0, texel), depth);
    let pcf = (s0 * 2.0 + s1 + s2 + s3 + s4) * (1.0 / 6.0);
    return select(1.0, pcf, in_bounds);
}

fn evaluate_sun_shadow(world_pos: vec3<f32>, normal: vec3<f32>, sun_dir: vec3<f32>, view_dist: f32) -> f32 {
    let count = i32(u.fog_far_shadow.z + 0.5);
    if (count <= 0) {
        return 1.0;
    }
    if (count == 1 || view_dist <= u.csm_splits.x) {
        return sample_shadow_slot(u.shadow_slots[0], world_pos, normal, sun_dir);
    }
    if (count == 2 || view_dist <= u.csm_splits.y) {
        return sample_shadow_slot(u.shadow_slots[1], world_pos, normal, sun_dir);
    }
    if (count == 3 || view_dist <= u.csm_splits.z) {
        return sample_shadow_slot(u.shadow_slots[2], world_pos, normal, sun_dir);
    }
    if (view_dist <= u.csm_splits.w) {
        return sample_shadow_slot(u.shadow_slots[3], world_pos, normal, sun_dir);
    }
    return 1.0;
}

@fragment
fn fs_main(in: VertexOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let t = clamp(in.blade_t, 0.0, 1.0);
    var n = normalize(in.normal);
    if (!front_facing) {
        n = -n;
    }
    // Gently blend toward world-up so dense meadow blades integrate softly with the soil.
    n = normalize(mix(n, vec3<f32>(0.0, 1.0, 0.0), 0.24));

    let view_vec = u.camera_pos_time.xyz - in.world_pos;
    let view_dist = length(view_vec);
    let v = view_vec / max(view_dist, 1e-4);

    // Base-to-tip meadow color gradient + per-blade tint variation + root self-AO.
    let tint_scale = mix(0.82, 1.20, in.blade_tint);
    let warm_shift = mix(vec3<f32>(0.94, 1.02, 0.92), vec3<f32>(1.10, 1.00, 0.86), in.blade_tint);
    let albedo = mix(u.base_color_trans.rgb, u.tip_color_pad.rgb, pow(t, 1.30)) * tint_scale * warm_shift;
    let root_ao = mix(0.28, 1.0, smoothstep(0.0, 0.52, t));

    // Directional sun PBR diffuse + waxy blade specular + backlit subsurface tip translucency.
    let sun_dir = normalize(u.sun_dir_intensity.xyz);
    let sun_radiance = u.sun_color_hdr.rgb * u.sun_dir_intensity.w;
    let shadow = evaluate_sun_shadow(in.world_pos, n, sun_dir, view_dist);

    let ndl_wrap = clamp((dot(n, sun_dir) + 0.28) / 1.28, 0.0, 1.0);
    let diffuse = albedo * (1.0 / 3.14159265) * ndl_wrap * (0.45 + 0.55 * root_ao);

    let h_vec = normalize(sun_dir + v);
    let ndh = max(dot(n, h_vec), 0.0);
    let spec_pow = pow(ndh, 28.0) * (0.04 + 0.14 * t * t);
    let spec = vec3<f32>(spec_pow);

    let back_view = pow(clamp(dot(-sun_dir, v), 0.0, 1.0), 3.0);
    let sss_tint = mix(albedo, u.tip_color_pad.rgb * vec3<f32>(1.15, 1.08, 0.72), 0.6);
    let sss = sss_tint * ((back_view * 0.85 + 0.18 * t) * t * t * u.base_color_trans.w);

    let direct = (diffuse + spec + sss) * sun_radiance * shadow;

    // Indirect skylight: hemisphere sky/ground + ambient + subtle sky fill, occluded near roots.
    let sky_t = n.y * 0.5 + 0.5;
    let hemi = mix(u.hemi_ground_env.rgb, u.hemi_sky_int.rgb, sky_t) * u.hemi_sky_int.w;
    let ambient = u.ambient_color_int.rgb * u.ambient_color_int.w;
    let env_fill = mix(vec3<f32>(0.06, 0.08, 0.06), vec3<f32>(0.22, 0.34, 0.54), sky_t)
        * (0.30 * u.hemi_ground_env.w);
    let indirect = albedo * (ambient + hemi + env_fill) * root_ao;

    var color = direct + indirect;

    // Distance fog / atmospheric aerial perspective.
    let fog_near = u.fog_color_near.w;
    let fog_far = u.fog_far_shadow.x;
    if (fog_far > fog_near && fog_far > 0.0) {
        let fog_t = smoothstep(fog_near, fog_far, view_dist);
        color = mix(color, u.fog_color_near.rgb, fog_t);
    } else if (u.fog_far_shadow.y > 0.5) {
        let sun_align = max(dot(-v, sun_dir), 0.0);
        let haze_base = mix(vec3<f32>(0.38, 0.54, 0.80), u.sun_color_hdr.rgb * 0.92, pow(sun_align, 5.0) * 0.52);
        let aerial_t = clamp((1.0 - exp(-view_dist * 0.0022)) * 0.45, 0.0, 0.45);
        color = mix(color, haze_base, aerial_t);
    }

    color = film(color, in.world_pos);

    if (u.sun_color_hdr.w < 0.5) {
        color = color / (color + vec3<f32>(1.0));
    }
    return vec4<f32>(color, 1.0);
}
"#;
