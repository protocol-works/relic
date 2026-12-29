//! Portable WGSL compute and composite shaders for [`super::FroxelFogPass`] (`200 × 112 × 80`
//! frustum-aligned 3D froxel volumetric fog, `--features volumetric-fog`).
//!
//! 1. [`FROXEL_FOG_INJECT_WGSL`] (`cs_froxel_inject`): evaluates global exponential height fog,
//!    optional 2-octave 3D gyroid mist turbulence, up to 32 local world-space
//!    [`relic_core::FogVolume`]s, and dual-lobe Henyey-Greenstein multi-scattering from the
//!    directional sun (with 4-tap 3D sub-froxel RGSS Nyquist CSM shadow filtering), point lights,
//!    spotlights (with cone falloff, soft shadows, and colored stained-glass gobos), and ambient
//!    sky irradiance, plus optional [`crate::ColorHook`] recolouring.
//! 2. [`FROXEL_FOG_TEMPORAL_WGSL`] (`cs_froxel_temporal`): reprojects the previous frame's 3D
//!    froxel history volume via single-matrix `cur_to_prev_clip` with stationary fast-path and
//!    velocity-adaptive 5-tap neighborhood ghost damping.
//! 3. [`FROXEL_FOG_INTEGRATE_WGSL`] (`cs_froxel_integrate`): front-to-back analytical Beer-Lambert
//!    ray-march integration along the 80 shifted-exponential Z slices writing `(in_scattered_rgb,
//!    transmittance)` into the integrated 3D `Rgba16Float` volume.
//! 4. [`FROXEL_FOG_COMPOSITE_WGSL`] (`fs_froxel_fog_composite`): single fullscreen pass sampling
//!    the integrated 3D volume with 4-tap Sigg & Hadwiger C2 cubic B-spline XY + linear Z
//!    filtering and outputting `(inscatter, transmittance)` for hardware premultiplied-alpha
//!    `(src = One, dst = SrcAlpha)` compositing directly onto the HDR scene target.
//! 5. [`FROXEL_FOG_FALLBACK_WGSL`] (`fs_froxel_fog_fallback`): lightweight analytical fullscreen
//!    height-fog fallback used on downlevel devices without compute / 3D storage textures.

/// Shared uniform block and shifted-exponential froxel coordinate helpers (`7184` bytes, `< 16 KiB`
/// WebGPU `Limits::downlevel_defaults()` uniform limit).
pub(super) const FROXEL_FOG_COMMON_WGSL: &str = r#"
struct FroxelLight {
    pos_kind: vec4<f32>,
    dir_range: vec4<f32>,
    color_intensity: vec4<f32>,
    spot_shadow: vec4<f32>,
};

struct FroxelShadowSlot {
    light_view_proj: mat4x4<f32>,
    atlas_rect_bias: vec4<f32>,
};

struct FroxelGoboSlot {
    light_view_proj: mat4x4<f32>,
    atlas_rect: vec4<f32>,
};

struct GpuFogVolume {
    // [center.x, center.y, center.z, shape_kind (0.0 = box, 1.0 = sphere)]
    center_shape: vec4<f32>,
    // Box: [1/ext.x, 1/ext.y, 1/ext.z, falloff_inv_span]
    // Sphere: [1/radius, radius^2, 0.0, falloff_inv_span]
    extents_falloff: vec4<f32>,
    // [albedo.r, albedo.g, albedo.b, density]
    albedo_density: vec4<f32>,
    // [emission.r, emission.g, emission.b, inner_threshold]
    emission_pad: vec4<f32>,
};

struct FroxelFogUniforms {
    inv_view_proj: mat4x4<f32>,
    cur_to_prev_clip: mat4x4<f32>,
    // [cam.x, cam.y, cam.z, fog_bias]
    camera_pos: vec4<f32>,
    // [grid_x (200), grid_y (112), grid_z (80), 1.0 / grid_z]
    grid_dims: vec4<f32>,
    // [1.0 / grid_x, 1.0 / grid_y, 1.0 / shifted_near, 1.0 / prev_shifted_near]
    inv_grid_and_texels: vec4<f32>,
    // [fog_near, fog_far, cam_near, cam_far]
    depth_range: vec4<f32>,
    // [shifted_ratio, 1 / ln(shifted_ratio), prev_shifted_near, 1 / ln(prev_shifted_ratio)]
    depth_ratio: vec4<f32>,
    // [m22, m32, m23, m33] of current projection
    depth_lin: vec4<f32>,
    // [m22, m32, m23, m33] of previous projection
    prev_depth_lin: vec4<f32>,
    // [temporal_blend, has_history, camera_stationary, jitter_scale]
    temporal_params: vec4<f32>,
    // [density, height_falloff, base_height, anisotropy]
    global_fog: vec4<f32>,
    // [albedo_r, albedo_g, albedo_b, ambient_scatter]
    global_albedo_amb: vec4<f32>,
    // [sun_scatter, light_scatter, viewport_w, viewport_h]
    scatter_scales: vec4<f32>,
    // [ambient_r, ambient_g, ambient_b, prev_fog_bias]
    ambient_color: vec4<f32>,
    // [turbulence, turbulence_scale, time * turbulence_speed, slice_step_ratio]
    turbulence_params: vec4<f32>,
    // [light_count, shadow_count, volume_count, frame_index]
    counts: vec4<u32>,
    // [min_x, min_y, min_z, enabled]
    bounds_min: vec4<f32>,
    // [max_x, max_y, max_z, slice_thickness_factor]
    bounds_max: vec4<f32>,
    cloud_shadow_matrix: mat4x4<f32>,
    cloud_shadow_params: vec4<f32>,
    slice_active_bits: vec4<u32>,
    slice_masks: array<vec4<u32>, 40>,
    light_gobo_slots: array<vec4<i32>, 8>,
    lights: array<FroxelLight, 32>,
    shadows: array<FroxelShadowSlot, 16>,
    gobos: array<FroxelGoboSlot, 8>,
    volumes: array<GpuFogVolume, 32>,
};

@group(0) @binding(0) var<uniform> u: FroxelFogUniforms;

fn ff_slice_active(z: u32) -> bool {
    let bit = 1u << (z & 31u);
    switch (z >> 5u) {
        case 0u: { return (u.slice_active_bits.x & bit) != 0u; }
        case 1u: { return (u.slice_active_bits.y & bit) != 0u; }
        default: { return (u.slice_active_bits.z & bit) != 0u; }
    }
}

fn ff_slice_masks(z: u32) -> vec2<u32> {
    let pair = u.slice_masks[min(z >> 1u, 39u)];
    return select(pair.xy, pair.zw, (z & 1u) != 0u);
}

fn ff_slice_depth(s: f32, near_d: f32, bias_d: f32, ratio: f32) -> f32 {
    return (near_d + bias_d) * pow(max(ratio, 1.0001), clamp(s, 0.0, 1.0)) - bias_d;
}

fn ff_view_distance(depth: f32, depth_lin: vec4<f32>) -> f32 {
    let denom = depth * depth_lin.z - depth_lin.x;
    let z = (depth_lin.y - depth * depth_lin.w) / select(denom, 1e-6, abs(denom) < 1e-6);
    return abs(z);
}

fn ff_clip_depth_from_view(d: f32, depth_lin: vec4<f32>) -> f32 {
    let denom = depth_lin.w - d * depth_lin.z;
    return clamp((depth_lin.y - d * depth_lin.x) / select(denom, 1e-6, abs(denom) < 1e-6), 0.0, 1.0);
}

fn ff_depth_to_slice_fast(d: f32, bias_d: f32, inv_shifted_near: f32, inv_log_ratio: f32) -> f32 {
    return log(max((d + bias_d) * inv_shifted_near, 1.0)) * inv_log_ratio;
}

fn ff_world_at_clip(uv: vec2<f32>, clip_z: f32) -> vec3<f32> {
    let w = u.inv_view_proj * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, clip_z, 1.0);
    return w.xyz / select(w.w, 1e-6, abs(w.w) < 1e-6);
}

fn ff_world_at_linear_depth(p_near: vec3<f32>, p_far: vec3<f32>, d: f32) -> vec3<f32> {
    let cam_near = u.depth_range.z;
    let cam_far = u.depth_range.w;
    let t = (d - cam_near) / max(cam_far - cam_near, 1e-4);
    return mix(p_near, p_far, t);
}

fn ff_slab_interval(orig: f32, dir: f32, bmin: f32, bmax: f32) -> vec2<f32> {
    if abs(dir) < 1e-7 {
        if orig < bmin || orig > bmax {
            return vec2<f32>(1.0, -1.0);
        }
        return vec2<f32>(-1e30, 1e30);
    }
    let inv_d = 1.0 / dir;
    let t0 = (bmin - orig) * inv_d;
    let t1 = (bmax - orig) * inv_d;
    return vec2<f32>(min(t0, t1), max(t0, t1));
}

fn ff_intersect_aabb(
    ray_origin: vec3<f32>,
    ray_dir: vec3<f32>,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
) -> vec2<f32> {
    if bmin.x >= bmax.x || bmin.y >= bmax.y || bmin.z >= bmax.z {
        return vec2<f32>(1.0, -1.0);
    }
    let sx = ff_slab_interval(ray_origin.x, ray_dir.x, bmin.x, bmax.x);
    let sy = ff_slab_interval(ray_origin.y, ray_dir.y, bmin.y, bmax.y);
    let sz = ff_slab_interval(ray_origin.z, ray_dir.z, bmin.z, bmax.z);
    let t_enter = max(sx.x, max(sy.x, sz.x));
    let t_exit = min(sx.y, min(sy.y, sz.y));
    return vec2<f32>(t_enter, t_exit);
}

fn ff_hg_lobe(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let inv = inverseSqrt(max(1.0 + g2 - 2.0 * g * cos_theta, 1e-4));
    return (1.0 - g2) * (inv * inv * inv);
}

// Energy-conserving dual-lobe Henyey-Greenstein phase function (75% forward peak + 25% gentle
// back/multiple-scattering lobe; normalized so isotropic `g = 0` equals `1.0` identically).
fn ff_phase_hg(cos_theta: f32, g: f32) -> f32 {
    return 0.78 * ff_hg_lobe(cos_theta, g) + 0.22 * ff_hg_lobe(cos_theta, -0.25 * g);
}
"#;

/// Compute Pass 1 (`cs_froxel_inject`): density + local volumes + 4-tap 3D RGSS shadowed lighting.
pub(super) const FROXEL_FOG_INJECT_WGSL: &str = r#"
@group(0) @binding(1) var shadow_atlas: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
@group(0) @binding(3) var gobo_atlas: texture_2d<f32>;
@group(0) @binding(4) var gobo_sampler: sampler;
@group(0) @binding(5) var raw_out_tex: texture_storage_3d<rgba16float, write>;
@group(0) @binding(6) var cloud_shadow_tex: texture_2d<f32>;
@group(0) @binding(7) var cloud_shadow_sampler: sampler;
@group(0) @binding(8) var stbn_tex: texture_2d<f32>;

fn ff_gobo_slot(light_idx: u32) -> i32 {
    let v = u.light_gobo_slots[min((light_idx >> 2u), 7u)];
    switch (light_idx & 3u) {
        case 0u: { return v.x; }
        case 1u: { return v.y; }
        case 2u: { return v.z; }
        default: { return v.w; }
    }
}

fn ff_sample_gobo(slot_idx: u32, p: vec3<f32>) -> vec3<f32> {
    let slot = u.gobos[min(slot_idx, 7u)];
    let tile_size = slot.atlas_rect.z;
    if slot.atlas_rect.w < 0.5 || tile_size <= 0.0 {
        return vec3<f32>(1.0);
    }
    let clip = slot.light_view_proj * vec4<f32>(p, 1.0);
    if clip.w <= 1e-5 {
        return vec3<f32>(0.0);
    }
    let ndc = clip.xy / clip.w;
    let local_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if local_uv.x < 0.0 || local_uv.x > 1.0 || local_uv.y < 0.0 || local_uv.y > 1.0 {
        return vec3<f32>(0.0);
    }
    let tile_min = slot.atlas_rect.xy;
    let dims = vec2<f32>(max(textureDimensions(gobo_atlas, 0), vec2<u32>(1u)));
    let half_texel = vec2<f32>(0.5) / dims;
    let uv = clamp(
        tile_min + local_uv * tile_size,
        tile_min + half_texel,
        tile_min + vec2<f32>(tile_size) - half_texel,
    );
    let texel = textureSampleLevel(gobo_atlas, gobo_sampler, uv, 0.0);
    return max(texel.rgb, vec3<f32>(0.0)) * clamp(texel.a, 0.0, 1.0);
}

// 4-tap 3D sub-froxel Rotated-Grid Super-Sampling (RGSS) Nyquist shadow filter across the froxel's
// exact world-space cell `(dx_world, dy_world, dz_world)` on the selected CSM cascade.
fn ff_directional_shadow_rgss(
    base_slot: u32,
    cascades: u32,
    p: vec3<f32>,
    dx_world: vec3<f32>,
    dy_world: vec3<f32>,
    dz_world: vec3<f32>,
    sub_jitter: vec3<f32>,
    half_texel: vec2<f32>,
) -> f32 {
    let shadow_count = u.counts.y;
    let margin = select(0.0, 0.02, cascades > 1u);
    let lo = margin;
    let hi = 1.0 - margin;
    var past_far = vec2<f32>(1.0, 0.0);

    for (var c: u32 = 0u; c < cascades; c = c + 1u) {
        let idx = min(base_slot + c, 15u);
        if base_slot + c >= shadow_count {
            break;
        }
        let rect_bias = u.shadows[idx].atlas_rect_bias;
        let tile_size = rect_bias.z;
        let clip = u.shadows[idx].light_view_proj * vec4<f32>(p, 1.0);
        if tile_size <= 0.0 || clip.w <= 1e-6 {
            continue;
        }
        let inv_w = 1.0 / clip.w;
        let ndc = clip.xyz * inv_w;
        let local_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if local_uv.x < lo || local_uv.x > hi || local_uv.y < lo || local_uv.y > hi || ndc.z < lo {
            continue;
        }

        let tile_min = rect_bias.xy;
        let uv_lo = tile_min + half_texel;
        let uv_hi = tile_min + vec2<f32>(tile_size) - half_texel;

        if ndc.z > hi {
            if past_far.y < 0.25 {
                let uv0 = clamp(tile_min + local_uv * tile_size, uv_lo, uv_hi);
                let ref_d = clamp(ndc.z - rect_bias.w, 0.0, 1.0);
                past_far = vec2<f32>(
                    textureSampleCompareLevel(shadow_atlas, shadow_sampler, uv0, ref_d),
                    0.5,
                );
            }
            continue;
        }

        let m = mat3x3<f32>(
            u.shadows[idx].light_view_proj[0].xyz,
            u.shadows[idx].light_view_proj[1].xyz,
            u.shadows[idx].light_view_proj[2].xyz,
        );
        let uvz_scale = vec3<f32>(0.5 * tile_size * inv_w, -0.5 * tile_size * inv_w, inv_w);
        let duvz_x = (m * dx_world) * uvz_scale;
        let duvz_y = (m * dy_world) * uvz_scale;
        let duvz_z = (m * dz_world) * uvz_scale;
        let base_uvz = vec3<f32>(
            tile_min + local_uv * tile_size,
            ndc.z - rect_bias.w,
        ) + duvz_x * sub_jitter.x + duvz_y * sub_jitter.y + duvz_z * sub_jitter.z;

        // Stratified antithetic 3D RGSS pairs: when temporal accumulation is active, alternate
        // orthogonal antithetic pairs (t0, t3) and (t1, t2) across frames (halving shadow-map
        // bandwidth while accumulating 32 stratified 3D rays over 16 frames). On un-accumulated
        // frames, evaluate (t0, t3) first and refine penumbra edges with (t1, t2).
        let temporal_active = u.temporal_params.w > 0.0;
        let odd_frame = (u.counts.w & 1u) != 0u;
        if temporal_active && odd_frame {
            let t1 = base_uvz + 0.125 * duvz_x - 0.375 * duvz_y - 0.10 * duvz_z;
            let t2 = base_uvz - 0.125 * duvz_x + 0.375 * duvz_y + 0.10 * duvz_z;
            let s1 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, clamp(t1.xy, uv_lo, uv_hi), clamp(t1.z, 0.0, 1.0));
            let s2 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, clamp(t2.xy, uv_lo, uv_hi), clamp(t2.z, 0.0, 1.0));
            return 0.5 * (s1 + s2);
        }

        let t0 = base_uvz - 0.375 * duvz_x - 0.125 * duvz_y - 0.30 * duvz_z;
        let t3 = base_uvz + 0.375 * duvz_x + 0.125 * duvz_y + 0.30 * duvz_z;
        let s0 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, clamp(t0.xy, uv_lo, uv_hi), clamp(t0.z, 0.0, 1.0));
        let s3 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, clamp(t3.xy, uv_lo, uv_hi), clamp(t3.z, 0.0, 1.0));
        let pair0 = s0 + s3;
        if temporal_active || pair0 <= 0.001 || pair0 >= 1.999 {
            return 0.5 * pair0;
        }

        let t1 = base_uvz + 0.125 * duvz_x - 0.375 * duvz_y - 0.10 * duvz_z;
        let t2 = base_uvz - 0.125 * duvz_x + 0.375 * duvz_y + 0.10 * duvz_z;
        let s1 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, clamp(t1.xy, uv_lo, uv_hi), clamp(t1.z, 0.0, 1.0));
        let s2 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, clamp(t2.xy, uv_lo, uv_hi), clamp(t2.z, 0.0, 1.0));
        return 0.25 * (pair0 + s1 + s2);
    }
    return past_far.x;
}

fn ff_spot_shadow(idx: u32, p: vec3<f32>, dz_world: vec3<f32>, half_texel: vec2<f32>) -> f32 {
    let shadow_count = u.counts.y;
    if idx >= shadow_count {
        return 1.0;
    }
    let slot = u.shadows[min(idx, 15u)];
    let tile_size = slot.atlas_rect_bias.z;
    if tile_size <= 0.0 {
        return 1.0;
    }
    let tile_min = slot.atlas_rect_bias.xy;
    let uv_lo = tile_min + half_texel;
    let uv_hi = tile_min + vec2<f32>(tile_size) - half_texel;

    var sum = 0.0;
    for (var tap: i32 = -1; tap <= 1; tap = tap + 2) {
        let pt = p + dz_world * (0.22 * f32(tap));
        let clip = slot.light_view_proj * vec4<f32>(pt, 1.0);
        if clip.w <= 1e-6 {
            sum += 1.0;
            continue;
        }
        let ndc = clip.xyz / clip.w;
        let local_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if local_uv.x < 0.0 || local_uv.x > 1.0 || local_uv.y < 0.0 || local_uv.y > 1.0 || ndc.z < 0.0 {
            sum += 1.0;
            continue;
        }
        let uv = clamp(tile_min + local_uv * tile_size, uv_lo, uv_hi);
        let ref_depth = clamp(ndc.z - slot.atlas_rect_bias.w, 0.0, 1.0);
        sum += textureSampleCompareLevel(shadow_atlas, shadow_sampler, uv, ref_depth);
    }
    return 0.5 * sum;
}

fn ff_point_octa_shadow(idx: u32, light_pos: vec3<f32>, p: vec3<f32>, half_texel: vec2<f32>) -> f32 {
    let shadow_count = u.counts.y;
    if idx >= shadow_count {
        return 1.0;
    }
    let slot = u.shadows[min(idx, 15u)];
    let tile_size = slot.atlas_rect_bias.z;
    let inv_far = slot.light_view_proj[0].w;
    if tile_size <= 0.0 || inv_far <= 0.0 {
        return 1.0;
    }
    let rel = p - light_pos;
    let norm_depth = length(rel) * inv_far;
    if norm_depth >= 1.0 {
        return 1.0;
    }
    let is_neg_z = rel.z < 0.0;
    let hemi = select(1.0, -1.0, is_neg_z);
    let h = vec3<f32>(rel.x * hemi, rel.y, rel.z * hemi);
    let hw = abs(h.x) + abs(h.y) + h.z;
    let q = vec2<f32>(h.x + h.y, h.x - h.y) / max(hw, 1e-6);
    let local_uv = vec2<f32>(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5);
    let half_w = tile_size * 0.5;
    let half_min = vec2<f32>(
        slot.atlas_rect_bias.x + select(0.0, half_w, is_neg_z),
        slot.atlas_rect_bias.y,
    );
    let half_size = vec2<f32>(half_w, tile_size);
    let uv = clamp(
        half_min + local_uv * half_size,
        half_min + half_texel,
        half_min + half_size - half_texel,
    );
    let ref_depth = clamp(norm_depth - slot.atlas_rect_bias.w, 0.0, 1.0);
    return textureSampleCompareLevel(shadow_atlas, shadow_sampler, uv, ref_depth);
}

fn ff_distance_attenuation(dist2: f32, cutoff_range: f32) -> f32 {
    let range2 = cutoff_range * cutoff_range;
    if cutoff_range > 0.0 && dist2 >= range2 {
        return 0.0;
    }
    let inv_sq = 1.0 / max(dist2, 0.04);
    if cutoff_range <= 0.0 {
        return inv_sq;
    }
    let r2 = dist2 / range2;
    let window = clamp(1.0 - r2 * r2, 0.0, 1.0);
    return inv_sq * window * window;
}

fn ff_halton(index_in: u32, base: u32) -> f32 {
    var f = 1.0;
    var r = 0.0;
    var i = index_in;
    for (var k: u32 = 0u; k < 5u; k = k + 1u) {
        if i == 0u {
            break;
        }
        f = f / f32(base);
        r = r + f * f32(i % base);
        i = i / base;
    }
    return r;
}

// Spatially uniform per-frame sub-froxel 3D offset inside [-0.125, +0.125]^3 so temporal
// accumulation supersamples the 4-tap RGSS shadow grid to 64 taps without XY polka-dot noise.
fn ff_rgss_temporal_offset(slice_z: u32, frame: u32, scale: f32) -> vec3<f32> {
    if scale <= 0.0 {
        return vec3<f32>(0.0);
    }
    let idx = (frame & 15u) + 1u;
    let jx = ff_halton(idx, 2u) - 0.5;
    let jy = ff_halton(idx, 3u) - 0.5;
    let jz = fract(0.5 + f32(slice_z) * 0.3819660113 + f32(frame & 63u) * 0.6180339887) - 0.5;
    return vec3<f32>(jx, jy, jz) * (0.25 * scale);
}

fn ff_eval_volume_weight_idx(v: u32, p: vec3<f32>) -> f32 {
    let cs = u.volumes[v].center_shape;
    let ef = u.volumes[v].extents_falloff;
    let delta = p - cs.xyz;
    var d_norm = 0.0;
    if cs.w < 0.5 {
        let q = abs(delta) * ef.xyz;
        d_norm = max(q.x, max(q.y, q.z));
        if d_norm >= 1.0 {
            return 0.0;
        }
    } else {
        let d2 = dot(delta, delta);
        if d2 >= ef.y {
            return 0.0;
        }
        d_norm = sqrt(d2) * ef.x;
    }
    let inv_span = ef.w;
    if inv_span <= 0.0 {
        return 1.0;
    }
    let t = clamp((d_norm - u.volumes[v].emission_pad.w) * inv_span, 0.0, 1.0);
    return 1.0 - t * t * (3.0 - 2.0 * t);
}

// Fast branchless 2-octave 3D gyroid convection wisp field (lattice-free, deterministic on `time`,
// mean ~1.0 so room optical depth is preserved).
fn ff_mist_turbulence(p: vec3<f32>, strength: f32, scale: f32, phase: f32) -> f32 {
    let q1 = p * scale + vec3<f32>(0.42, -0.31, 0.27) * phase;
    let g1 = dot(sin(q1), cos(q1.yzx)) * (1.0 / 1.5);
    let q2 = (p.yzx * 2.17 + vec3<f32>(1.7, 3.1, 2.3)) * scale + vec3<f32>(-0.34, -0.53, 0.39) * phase;
    let g2 = dot(sin(q2), cos(q2.yzx)) * (1.0 / 1.5);
    let wisp = 0.65 * g1 + 0.35 * g2;
    return clamp(1.0 + strength * wisp, 0.18, 1.82);
}

@compute @workgroup_size(8, 8, 1)
fn cs_froxel_inject(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec3<u32>(u.grid_dims.xyz);
    if gid.x >= dims.x || gid.y >= dims.y || gid.z >= dims.z {
        return;
    }

    if !ff_slice_active(gid.z) {
        textureStore(raw_out_tex, vec3<i32>(gid), vec4<f32>(0.0));
        return;
    }

    let masks = ff_slice_masks(gid.z);
    let vol_mask_init = masks.x;
    let light_mask_init = masks.y;
    let base_density = u.global_fog.x;

    let inv_grid_xy = u.inv_grid_and_texels.xy;
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) * inv_grid_xy;
    let ndc_xy = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let w0 = u.inv_view_proj * vec4<f32>(ndc_xy, 0.0, 1.0);
    let w1 = w0 + u.inv_view_proj[2];
    let inv_w0 = 1.0 / select(w0.w, 1e-6, abs(w0.w) < 1e-6);
    let inv_w1 = 1.0 / select(w1.w, 1e-6, abs(w1.w) < 1e-6);
    let p_near = w0.xyz * inv_w0;
    let p_far = w1.xyz * inv_w1;

    let ray_vec = p_far - p_near;
    let inv_ray_span = inverseSqrt(max(dot(ray_vec, ray_vec), 1e-12));
    let ray_span = 1.0 / inv_ray_span;
    let ray = ray_vec * inv_ray_span;
    let cam_near = u.depth_range.z;
    let inv_cam_span = 1.0 / max(u.depth_range.w - cam_near, 1e-4);
    let ray_len_scale = max(ray_span * inv_cam_span, 1e-5);

    let jitter_scale = u.temporal_params.w;
    let stbn_frame = select(0u, u.counts.w, jitter_scale > 0.0);
    let stbn = stbn_sample_3d(stbn_tex, gid, stbn_frame);
    let z_stbn = (stbn.z - 0.5) * (0.72 * jitter_scale);

    let near_d = u.depth_range.x;
    let bias_d = u.camera_pos.w;
    let shifted_0 = (near_d + bias_d) * pow(max(u.depth_ratio.x, 1.0001), f32(gid.z) * u.grid_dims.w);
    let shifted_1 = shifted_0 * u.turbulence_params.w;
    let d_edge0 = shifted_0 - bias_d;
    let d_edge1 = shifted_1 - bias_d;
    var d_center = mix(d_edge0, d_edge1, clamp(0.5 + z_stbn, 0.08, 0.92));
    var slice_world_len = (d_edge1 - d_edge0) * ray_len_scale;

    if u.bounds_min.w > 0.5 {
        let origin = mix(p_near, p_far, -cam_near * inv_cam_span);
        let hit = ff_intersect_aabb(origin, ray, u.bounds_min.xyz, u.bounds_max.xyz);
        let clip_t0 = max(d_edge0 * ray_len_scale, max(0.0, hit.x));
        let clip_t1 = min(d_edge1 * ray_len_scale, hit.y);
        if clip_t1 <= clip_t0 + 1e-5 {
            textureStore(raw_out_tex, vec3<i32>(gid), vec4<f32>(0.0));
            return;
        }
        d_center = mix(clip_t0, clip_t1, clamp(0.5 + z_stbn, 0.08, 0.92)) / ray_len_scale;
        slice_world_len = clip_t1 - clip_t0;
    }

    let depth_t = (d_center - cam_near) * inv_cam_span;
    let world_pos = mix(p_near, p_far, depth_t);

    let height_falloff = u.global_fog.y;
    let base_height = u.global_fog.z;
    let g = u.global_fog.w;

    var global_sigma = 0.0;
    if base_density > 1e-7 {
        let height_above = max(world_pos.y - base_height, 0.0);
        global_sigma = base_density * exp(-min(height_falloff * height_above, 40.0));
    }

    var sigma_t = global_sigma;
    var sigma_s = u.global_albedo_amb.rgb * global_sigma;
    var emissive = vec3<f32>(0.0);

    var vm = vol_mask_init;
    while vm != 0u {
        let v = firstTrailingBit(vm);
        vm &= vm - 1u;
        let w = ff_eval_volume_weight_idx(v, world_pos);
        if w > 0.0 {
            let ad = u.volumes[v].albedo_density;
            let vol_sigma = ad.w * w;
            sigma_t += vol_sigma;
            sigma_s += ad.rgb * vol_sigma;
            emissive += u.volumes[v].emission_pad.rgb * vol_sigma;
        }
    }

    if u.turbulence_params.x > 0.0 && sigma_t > 1e-7 {
        let wisp = ff_mist_turbulence(
            world_pos,
            u.turbulence_params.x,
            u.turbulence_params.y,
            u.turbulence_params.z,
        );
        sigma_t *= wisp;
        sigma_s *= wisp;
        emissive *= wisp;
    }

    if sigma_t <= 5e-6 && all(emissive <= vec3<f32>(1e-6)) {
        textureStore(raw_out_tex, vec3<i32>(gid), vec4<f32>(0.0));
        return;
    }

    let w_scale = mix(inv_w0, inv_w1, depth_t);
    let dx_world = u.inv_view_proj[0].xyz * (2.0 * inv_grid_xy.x * w_scale);
    let dy_world = u.inv_view_proj[1].xyz * (-2.0 * inv_grid_xy.y * w_scale);
    let dz_world = ray * slice_world_len;
    let rgss_jitter = (stbn - vec3<f32>(0.5)) * (0.32 * jitter_scale);
    let shadow_half_texel = 0.5 / vec2<f32>(max(textureDimensions(shadow_atlas), vec2<u32>(1u)));
    let cloud_vis = eval_cloud_shadow_map(
        cloud_shadow_tex,
        cloud_shadow_sampler,
        world_pos,
        u.cloud_shadow_matrix,
        u.cloud_shadow_params,
    );

    var irradiance = u.ambient_color.rgb * u.global_albedo_amb.w;
    let sun_scale = u.scatter_scales.x;
    let local_scale = u.scatter_scales.y;
    let shadow_count = u.counts.y;

    var lm = light_mask_init;
    while lm != 0u {
        let i = firstTrailingBit(lm);
        lm &= lm - 1u;
        let pos_kind = u.lights[i].pos_kind;
        let dir_range = u.lights[i].dir_range;
        let kind = pos_kind.w;

        if kind < 0.5 {
            let spot_shadow = u.lights[i].spot_shadow;
            let has_shadow = spot_shadow.z >= -0.25 && shadow_count > 0u;
            let slot = u32(max(spot_shadow.z, 0.0) + 0.5);
            var vis = cloud_vis;
            if vis > 0.0 && has_shadow {
                let cascades = clamp(u32(spot_shadow.x + 0.5), 1u, 4u);
                vis *= ff_directional_shadow_rgss(
                    slot,
                    cascades,
                    world_pos,
                    dx_world,
                    dy_world,
                    dz_world,
                    rgss_jitter,
                    shadow_half_texel,
                );
            }
            if vis > 0.0 {
                let ci = u.lights[i].color_intensity;
                let radiance = ci.rgb * ci.w;
                irradiance += radiance * (sun_scale * vis * ff_phase_hg(dot(ray, dir_range.xyz), g));
            }
        } else if kind < 1.5 {
            let to_light = pos_kind.xyz - world_pos;
            let dist2 = dot(to_light, to_light);
            let falloff = ff_distance_attenuation(dist2, dir_range.w);
            if falloff > 0.0 {
                let l = to_light * inverseSqrt(max(dist2, 1e-8));
                let spot_shadow = u.lights[i].spot_shadow;
                var vis = 1.0;
                if spot_shadow.z >= -0.25 && shadow_count > 0u {
                    let slot = u32(max(spot_shadow.z, 0.0) + 0.5);
                    vis = ff_point_octa_shadow(slot, pos_kind.xyz, world_pos, shadow_half_texel);
                }
                if vis > 0.0 {
                    let ci = u.lights[i].color_intensity;
                    let radiance = ci.rgb * ci.w;
                    irradiance += radiance * (local_scale * falloff * vis * ff_phase_hg(dot(ray, l), g));
                }
            }
        } else if kind < 2.5 {
            let to_light = pos_kind.xyz - world_pos;
            let dist2 = dot(to_light, to_light);
            let falloff_dist = ff_distance_attenuation(dist2, dir_range.w);
            if falloff_dist > 0.0 {
                let l = to_light * inverseSqrt(max(dist2, 1e-8));
                let spot_shadow = u.lights[i].spot_shadow;
                let cos_outer = spot_shadow.y;
                let cos_theta = dot(l, dir_range.xyz);
                if cos_theta > cos_outer {
                    let cone = smoothstep(
                        cos_outer,
                        max(spot_shadow.x, cos_outer + 1e-4),
                        cos_theta,
                    );
                    let falloff = falloff_dist * cone;
                    var vis = 1.0;
                    if spot_shadow.z >= -0.25 && shadow_count > 0u {
                        let slot = u32(max(spot_shadow.z, 0.0) + 0.5);
                        vis = ff_spot_shadow(slot, world_pos, dz_world, shadow_half_texel);
                    }
                    if vis > 0.0 {
                        let ci = u.lights[i].color_intensity;
                        let radiance = ci.rgb * ci.w;
                        var beam = radiance * (local_scale * falloff * vis * ff_phase_hg(dot(ray, l), g));
                        let gobo_slot = ff_gobo_slot(i);
                        if gobo_slot >= 0 {
                            beam *= ff_sample_gobo(u32(gobo_slot), world_pos);
                        }
                        irradiance += beam;
                    }
                }
            }
        }
    }

    let raw_scatter = max(irradiance * sigma_s + emissive, vec3<f32>(0.0));
    let out_scatter = raw_scatter; //@nohook
//@hook:    let out_scatter = _relic_hook(raw_scatter, world_pos);
    let clamped = clamp(out_scatter, vec3<f32>(0.0), vec3<f32>(65000.0));
    textureStore(raw_out_tex, vec3<i32>(gid), vec4<f32>(clamped, min(sigma_t, 65000.0)));
}
"#;

pub(super) use super::shaders_resolve::{
    FROXEL_FOG_COMPOSITE_WGSL, FROXEL_FOG_FALLBACK_WGSL, FROXEL_FOG_INTEGRATE_WGSL,
    FROXEL_FOG_TEMPORAL_WGSL,
};
