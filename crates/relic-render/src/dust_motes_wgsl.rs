//! WGSL shader source for opt-in GPU-instanced illuminated volumetric dust motes
//! ([`crate::DustMotesPass`]).
//!
//! Portable across `wgpu::Features::empty()` and `wgpu::Limits::downlevel_defaults()`:
//! uses zero vertex buffers, zero instance buffers, zero storage buffers, and zero texture assets.
//! Each mote's 3D base position, curl-like convection drift phase, size variation, and glint phase
//! are deterministically hashed from `@builtin(instance_index)` in `vs_main`. The fragment shader
//! evaluates soft radial-glow billboards, smooth linear depth-buffer soft-fade against opaque
//! scene geometry, Henyey-Greenstein Mie forward-scatter sparkle, and CSM directional + spotlight
//! shadow-map visibility modulation.

pub(super) const DUST_MOTES_WGSL: &str = r#"
struct ShadowSlot {
    light_view_proj: mat4x4<f32>,
    atlas_rect_bias: vec4<f32>,
};

struct SpotLightData {
    pos_kind: vec4<f32>,
    dir_range: vec4<f32>,
    color_intensity: vec4<f32>,
    spot_shadow: vec4<f32>,
};

struct DustMotesUniforms {
    view_proj: mat4x4<f32>,
    cam_pos_time: vec4<f32>,
    cam_right_proj_zz: vec4<f32>,
    cam_up_proj_wz: vec4<f32>,
    cam_fwd_ortho: vec4<f32>,
    bounds_min_size: vec4<f32>,
    bounds_max_drift: vec4<f32>,
    tint_glow: vec4<f32>,
    fade_shadow_hdr: vec4<f32>,
    counts_seed: vec4<u32>,
    sun_dir_intensity: vec4<f32>,
    sun_color_amb: vec4<f32>,
    csm_splits: vec4<f32>,
    dir_shadow_slots: array<ShadowSlot, 4>,
    spot_lights: array<SpotLightData, 4>,
    spot_shadow_slots: array<ShadowSlot, 4>,
};

@group(0) @binding(0) var<uniform> u: DustMotesUniforms;
@group(0) @binding(1) var scene_depth: texture_depth_2d;
@group(0) @binding(2) var shadow_atlas: texture_depth_2d;
@group(0) @binding(3) var shadow_sampler: sampler_comparison;

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) quad_uv: vec2<f32>,
    @location(1) mote_center: vec3<f32>,
    @location(2) edge_alpha: f32,
    @location(3) sparkle_phase: f32,
    @location(4) view_depth: f32,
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

fn linearize_depth(d: f32) -> f32 {
    if (u.cam_fwd_ortho.w > 0.5) {
        let denom = min(u.cam_right_proj_zz.w, -1e-6);
        return max((u.cam_up_proj_wz.w - d) / denom, 1e-4);
    }
    let denom = d + u.cam_right_proj_zz.w;
    let safe_denom = select(denom, -1e-6, abs(denom) < 1e-6);
    return max(u.cam_up_proj_wz.w / safe_denom, 1e-4);
}

fn sample_shadow_slot(slot: ShadowSlot, world_pos: vec3<f32>) -> f32 {
    let lp = slot.light_view_proj * vec4<f32>(world_pos, 1.0);
    if (lp.w <= 1e-5) {
        return 1.0;
    }
    let ndc = lp.xyz / lp.w;
    let tile_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let in_bounds = tile_uv.x >= 0.002 && tile_uv.x <= 0.998
        && tile_uv.y >= 0.002 && tile_uv.y <= 0.998
        && ndc.z >= 0.0 && ndc.z <= 1.0;
    let atlas_uv = slot.atlas_rect_bias.xy + clamp(tile_uv, vec2<f32>(0.0), vec2<f32>(1.0)) * slot.atlas_rect_bias.z;
    let cmp_depth = clamp(ndc.z - max(slot.atlas_rect_bias.w, 0.0015), 0.0, 1.0);
    let vis = textureSampleCompareLevel(shadow_atlas, shadow_sampler, atlas_uv, cmp_depth);
    return select(1.0, vis, in_bounds);
}

fn directional_shadow_visibility(world_pos: vec3<f32>, view_depth: f32) -> f32 {
    let slot_count = u.counts_seed.z;
    if (slot_count == 0u) {
        return 1.0;
    }
    var cascade = 0u;
    if (slot_count > 1u && view_depth > u.csm_splits.x) {
        cascade = 1u;
    }
    if (slot_count > 2u && view_depth > u.csm_splits.y) {
        cascade = 2u;
    }
    if (slot_count > 3u && view_depth > u.csm_splits.z) {
        cascade = 3u;
    }
    var vis = 1.0;
    if (cascade == 0u) {
        vis = sample_shadow_slot(u.dir_shadow_slots[0], world_pos);
    } else if (cascade == 1u) {
        vis = sample_shadow_slot(u.dir_shadow_slots[1], world_pos);
    } else if (cascade == 2u) {
        vis = sample_shadow_slot(u.dir_shadow_slots[2], world_pos);
    } else {
        vis = sample_shadow_slot(u.dir_shadow_slots[3], world_pos);
    }
    return vis;
}

fn hg_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.04);
    return (1.0 - g2) / (4.0 * 3.14159265 * pow(denom, 1.5));
}

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VertexOut {
    var out: VertexOut;

    let seed_mix = u.counts_seed.y * 747796405u;
    let h0 = hash_u32((iid ^ seed_mix) + 2891336453u);
    let h1 = hash_u32(h0 ^ 0x9e3779b9u);
    let h2 = hash_u32(h1 ^ 0x85ebca6bu);
    let h3 = hash_u32(h2 ^ 0xc2b2ae35u);
    let h4 = hash_u32(h3 ^ 0x27d4eb2du);

    let bmin = u.bounds_min_size.xyz;
    let bmax = u.bounds_max_drift.xyz;
    let extent = max(bmax - bmin, vec3<f32>(0.05));

    let u0 = vec3<f32>(u32_to_f01(h0), u32_to_f01(h1), u32_to_f01(h2));
    let base_pos = bmin + u0 * extent;

    let t = u.cam_pos_time.w * u.bounds_max_drift.w;
    let p0 = u32_to_f01(h3) * 6.2831853;
    let p1 = u32_to_f01(h4) * 6.2831853;
    let p2 = u32_to_f01(h0 ^ h3) * 6.2831853;
    let f = base_pos * 0.45;

    // Divergence-free-inspired multi-frequency organic swirling drift + gentle thermal lift.
    let drift = vec3<f32>(
        sin(t * 0.71 + p0 + f.y * 1.3 + f.z * 0.7) * 0.46
            + cos(t * 1.13 + p1 - f.z * 1.1) * 0.19,
        sin(t * 0.53 + p1 + f.x * 0.9 - f.z * 0.8) * 0.30
            + cos(t * 0.97 + p2 + f.x * 0.6) * 0.14
            + t * 0.08 * (0.35 + 0.65 * u32_to_f01(h1 ^ h4)),
        cos(t * 0.67 + p2 + f.x * 1.2 + f.y * 0.6) * 0.46
            + sin(t * 1.07 + p0 + f.y * 0.9) * 0.19,
    );

    let wrapped_u = fract((base_pos + drift - bmin) / extent);
    let center = bmin + wrapped_u * extent;

    // Smooth boundary fade near the 6 AABB faces so volume wrapping is invisible.
    let margin = min(wrapped_u, vec3<f32>(1.0) - wrapped_u);
    let box_fade = smoothstep(0.0, 0.10, min(margin.x, min(margin.y, margin.z)));

    let cam_vec = center - u.cam_pos_time.xyz;
    let cam_dist = length(cam_vec);
    let near_fade = smoothstep(0.35, 1.15, cam_dist);
    let view_depth = dot(cam_vec, u.cam_fwd_ortho.xyz);

    if (view_depth <= 0.05 || box_fade <= 0.001 || near_fade <= 0.001) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.quad_uv = vec2<f32>(0.0);
        out.mote_center = center;
        out.edge_alpha = 0.0;
        out.sparkle_phase = 0.0;
        out.view_depth = 0.0;
        return out;
    }

    let size_rand = u32_to_f01(h2 ^ h4);
    let radius = u.bounds_min_size.w * mix(0.52, 1.58, size_rand * size_rand);

    // 4-vertex camera-facing billboard triangle strip: (-1,-1), (1,-1), (-1,1), (1,1).
    let cx = select(-1.0, 1.0, (vid & 1u) != 0u);
    let cy = select(-1.0, 1.0, (vid & 2u) != 0u);
    let world_pos = center + (u.cam_right_proj_zz.xyz * cx + u.cam_up_proj_wz.xyz * cy) * radius;

    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.quad_uv = vec2<f32>(cx, cy);
    out.mote_center = center;
    out.edge_alpha = box_fade * near_fade * mix(0.65, 1.25, u32_to_f01(h0 ^ h4));
    out.sparkle_phase = p0 + u.cam_pos_time.w * mix(1.2, 3.1, u32_to_f01(h1 ^ h3));
    out.view_depth = view_depth;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.quad_uv, in.quad_uv);
    if (r2 >= 1.0 || in.edge_alpha <= 0.001) {
        discard;
    }

    // Smooth depth-buffer soft-fade against opaque walls, columns, and floor.
    let dims = vec2<i32>(textureDimensions(scene_depth));
    let px = clamp(vec2<i32>(in.clip_pos.xy), vec2<i32>(0), max(dims - vec2<i32>(1), vec2<i32>(0)));
    let scene_d = textureLoad(scene_depth, px, 0);
    let z_scene = linearize_depth(scene_d);
    let z_mote = linearize_depth(in.clip_pos.z);
    let depth_diff = z_scene - z_mote;
    if (depth_diff <= 0.0) {
        discard;
    }
    let soft_fade = smoothstep(0.0, max(u.fade_shadow_hdr.x, 0.02), depth_diff);

    // Crisp micro-core + soft atmospheric glow halo.
    let core = exp(-r2 * 9.5);
    let halo = (1.0 - r2) * (1.0 - r2) * 0.42;
    let radial = core + halo;

    let to_mote = normalize(in.mote_center - u.cam_pos_time.xyz);
    let shadow_floor = u.fade_shadow_hdr.y;
    let twinkle = 0.55 + 0.45 * pow(0.5 + 0.5 * sin(in.sparkle_phase), 2.0);

    var radiance = vec3<f32>(0.0);

    // Directional sunbeam contribution with CSM shadow modulation & Mie forward scatter.
    let sun_intensity = u.sun_dir_intensity.w;
    if (sun_intensity > 1e-4) {
        let sun_dir = normalize(u.sun_dir_intensity.xyz);
        let sun_vis = directional_shadow_visibility(in.mote_center, in.view_depth);
        let cos_theta = dot(to_mote, sun_dir);
        let mie = 0.32 + 2.8 * hg_phase(cos_theta, 0.66);
        let glint = 1.0 + 1.35 * pow(max(cos_theta, 0.0), 4.0) * twinkle;
        let vis_factor = mix(shadow_floor, 1.0, sun_vis);
        radiance += u.sun_color_amb.rgb * sun_intensity * vis_factor * mie * glint;
    }

    // Spotlight shaft contributions with cone attenuation, shadow map & Mie scatter.
    let spot_count = min(u.counts_seed.w, 4u);
    for (var i = 0u; i < spot_count; i = i + 1u) {
        let sp = u.spot_lights[i];
        let to_light_vec = sp.pos_kind.xyz - in.mote_center;
        let dist2 = dot(to_light_vec, to_light_vec);
        let dist = sqrt(max(dist2, 1e-6));
        let ldir = to_light_vec / dist;
        let range = sp.dir_range.w;
        var range_att = 1.0 / (1.0 + dist2 * 0.14);
        if (range > 0.0) {
            let ratio = clamp(dist / range, 0.0, 1.0);
            let win = max(1.0 - ratio * ratio * ratio * ratio, 0.0);
            range_att *= win * win;
        }
        let cos_angle = dot(ldir, normalize(sp.dir_range.xyz));
        let cos_inner = sp.spot_shadow.x;
        let cos_outer = sp.spot_shadow.y;
        let cone = smoothstep(cos_outer, max(cos_inner, cos_outer + 1e-4), cos_angle);
        if (cone * range_att > 1e-4) {
            var spot_vis = 1.0;
            if (sp.spot_shadow.z >= 0.0) {
                spot_vis = sample_shadow_slot(u.spot_shadow_slots[i], in.mote_center);
            }
            let cos_theta = dot(to_mote, ldir);
            let mie = 0.35 + 2.6 * hg_phase(cos_theta, 0.64);
            let glint = 1.0 + 1.2 * pow(max(cos_theta, 0.0), 3.0) * twinkle;
            radiance += sp.color_intensity.rgb * sp.color_intensity.w * range_att * cone
                * mix(shadow_floor * 0.5, 1.0, spot_vis) * mie * glint;
        }
    }

    // Subtle ambient floor so motes remain faintly palpable even in dim corners.
    radiance += vec3<f32>(u.sun_color_amb.w * shadow_floor * 0.15);

    //@hook:    let light = _relic_hook(radiance * u.tint_glow.rgb * u.tint_glow.w, in.mote_center);
    //@hook:    var color = light * radial * in.edge_alpha * soft_fade * twinkle;
    var color = radiance * u.tint_glow.rgb * u.tint_glow.w * radial * in.edge_alpha * soft_fade * twinkle; //@nohook
    if (u.fade_shadow_hdr.z < 0.5) {
        color = color / (vec3<f32>(1.0) + color);
    }
    return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}
"#;
