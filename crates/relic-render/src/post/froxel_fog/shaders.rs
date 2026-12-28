//! Portable WGSL compute and composite shaders for [`super::FroxelFogPass`] (`160 × 90 × 64`
//! frustum-aligned 3D froxel volumetric fog, `--features volumetric-fog`).
//!
//! 1. [`FROXEL_FOG_INJECT_WGSL`] (`cs_froxel_inject`): evaluates global exponential height fog +
//!    up to 32 local world-space [`relic_core::FogVolume`]s (boxes and spheres with smooth cubic
//!    edge falloff and self-emission) + Henyey-Greenstein phase scattering from the directional
//!    sun (sampling the CSM shadow atlas), point lights (with smooth range falloff and octahedral
//!    shadows), spotlights (with cone falloff, shadows, and colored stained-glass gobos), and
//!    ambient sky irradiance, using spatial-temporal Interleaved Gradient Noise (IGN) depth jitter
//!    and optional [`crate::ColorHook`] recolouring.
//! 2. [`FROXEL_FOG_TEMPORAL_WGSL`] (`cs_froxel_temporal`): reprojects the previous frame's 3D
//!    froxel history volume via `prev_view_proj` with frustum bounds checking and 3D froxel
//!    velocity damping (zero-lag reset on camera cut or history invalidation).
//! 3. [`FROXEL_FOG_INTEGRATE_WGSL`] (`cs_froxel_integrate`): front-to-back analytical Beer-Lambert
//!    ray-march integration along the 64 exponential Z slices writing `(in_scattered_rgb,
//!    transmittance)` into the integrated 3D `Rgba16Float` volume.
//! 4. [`FROXEL_FOG_COMPOSITE_WGSL`] (`fs_froxel_fog_composite`): single fullscreen pass sampling
//!    the integrated 3D volume trilinearly at each pixel's linear view depth and outputting
//!    `(inscatter, transmittance)` for hardware premultiplied-alpha `(src = One, dst = SrcAlpha)`
//!    compositing directly onto the HDR scene target.
//! 5. [`FROXEL_FOG_FALLBACK_WGSL`] (`fs_froxel_fog_fallback`): lightweight analytical fullscreen
//!    height-fog fallback used on downlevel devices without compute / 3D storage textures.

/// Shared uniform block and exponential froxel coordinate helpers (`6496` bytes, `< 16 KiB`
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
    // [extents.x / radius, extents.y / radius, extents.z / radius, edge_falloff]
    extents_falloff: vec4<f32>,
    // [albedo.r, albedo.g, albedo.b, density]
    albedo_density: vec4<f32>,
    // [emission.r, emission.g, emission.b, 0.0]
    emission_pad: vec4<f32>,
};

struct FroxelFogUniforms {
    inv_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    // [cam.x, cam.y, cam.z, 0.0]
    camera_pos: vec4<f32>,
    // [grid_x (160), grid_y (90), grid_z (64), 1.0 / grid_z]
    grid_dims: vec4<f32>,
    // [fog_near, fog_far, cam_near, cam_far]
    depth_range: vec4<f32>,
    // [fog_far / fog_near, 1 / ln(fog_far / fog_near), prev_near, 1 / ln(prev_far / prev_near)]
    depth_ratio: vec4<f32>,
    // [m22, m32, m23, m33] of current projection
    depth_lin: vec4<f32>,
    // [m22, m32, m23, m33] of previous projection
    prev_depth_lin: vec4<f32>,
    // [temporal_blend, has_history, prev_far, jitter_scale]
    temporal_params: vec4<f32>,
    // [density, height_falloff, base_height, anisotropy]
    global_fog: vec4<f32>,
    // [albedo_r, albedo_g, albedo_b, ambient_scatter]
    global_albedo_amb: vec4<f32>,
    // [sun_scatter, light_scatter, viewport_w, viewport_h]
    scatter_scales: vec4<f32>,
    // [ambient_r, ambient_g, ambient_b, 0.0]
    ambient_color: vec4<f32>,
    // [light_count, shadow_count, volume_count, frame_index]
    counts: vec4<u32>,
    // [min_x, min_y, min_z, enabled]
    bounds_min: vec4<f32>,
    // [max_x, max_y, max_z, 0.0]
    bounds_max: vec4<f32>,
    light_gobo_slots: array<vec4<i32>, 8>,
    lights: array<FroxelLight, 32>,
    shadows: array<FroxelShadowSlot, 16>,
    gobos: array<FroxelGoboSlot, 8>,
    volumes: array<GpuFogVolume, 32>,
};

@group(0) @binding(0) var<uniform> u: FroxelFogUniforms;

fn ff_view_distance(depth: f32, depth_lin: vec4<f32>) -> f32 {
    let denom = depth * depth_lin.z - depth_lin.x;
    let z = (depth_lin.y - depth * depth_lin.w) / select(denom, 1e-6, abs(denom) < 1e-6);
    return abs(z);
}

fn ff_slice_depth(s: f32, near_d: f32, ratio: f32) -> f32 {
    return near_d * pow(max(ratio, 1.0001), clamp(s, 0.0, 1.0));
}

fn ff_depth_to_slice(d: f32, near_d: f32, inv_log_ratio: f32) -> f32 {
    return log(max(d, near_d) / max(near_d, 1e-4)) * inv_log_ratio;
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

// Henyey-Greenstein phase function normalized so isotropic scattering (`g = 0`) equals `1.0`.
fn ff_phase_hg(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / pow(max(1.0 + g2 - 2.0 * g * cos_theta, 1e-4), 1.5);
}
"#;

/// Compute Pass 1 (`cs_froxel_inject`): density + local volumes + shadowed lighting injection.
pub(super) const FROXEL_FOG_INJECT_WGSL: &str = r#"
@group(0) @binding(1) var shadow_atlas: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
@group(0) @binding(3) var gobo_atlas: texture_2d<f32>;
@group(0) @binding(4) var gobo_sampler: sampler;
@group(0) @binding(5) var raw_out_tex: texture_storage_3d<rgba16float, write>;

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

fn ff_slot_shadow(idx: u32, p: vec3<f32>, margin: f32) -> vec2<f32> {
    let shadow_count = u.counts.y;
    if idx >= shadow_count {
        return vec2<f32>(1.0, 0.0);
    }
    let slot = u.shadows[min(idx, 15u)];
    let tile_size = slot.atlas_rect_bias.z;
    let clip = slot.light_view_proj * vec4<f32>(p, 1.0);
    if tile_size <= 0.0 || clip.w <= 1e-6 {
        return vec2<f32>(1.0, 0.0);
    }
    let ndc = clip.xyz / clip.w;
    let local_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let lo = margin;
    let hi = 1.0 - margin;
    if local_uv.x < lo || local_uv.x > hi || local_uv.y < lo || local_uv.y > hi || ndc.z < lo {
        return vec2<f32>(1.0, 0.0);
    }
    let tile_min = slot.atlas_rect_bias.xy;
    let half_texel = 0.5 / vec2<f32>(max(textureDimensions(shadow_atlas), vec2<u32>(1u)));
    let uv = clamp(
        tile_min + local_uv * tile_size,
        tile_min + half_texel,
        tile_min + vec2<f32>(tile_size) - half_texel,
    );
    let ref_depth = clamp(ndc.z - slot.atlas_rect_bias.w, 0.0, 1.0);
    let lit = textureSampleCompareLevel(shadow_atlas, shadow_sampler, uv, ref_depth);
    return vec2<f32>(lit, select(1.0, 0.5, ndc.z > hi));
}

fn ff_directional_shadow(base_slot: u32, cascades: u32, p: vec3<f32>) -> f32 {
    var past_far = vec2<f32>(1.0, 0.0);
    for (var c: u32 = 0u; c < cascades; c = c + 1u) {
        let lit = ff_slot_shadow(base_slot + c, p, select(0.0, 0.02, cascades > 1u));
        if lit.y > 0.75 {
            return lit.x;
        }
        if lit.y > 0.25 && past_far.y < 0.25 {
            past_far = lit;
        }
    }
    return past_far.x;
}

fn ff_point_octa_shadow(idx: u32, light_pos: vec3<f32>, p: vec3<f32>) -> f32 {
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
    let half_texel = 0.5 / vec2<f32>(max(textureDimensions(shadow_atlas), vec2<u32>(1u)));
    let uv = clamp(
        half_min + local_uv * half_size,
        half_min + half_texel,
        half_min + half_size - half_texel,
    );
    let ref_depth = clamp(norm_depth - slot.atlas_rect_bias.w, 0.0, 1.0);
    return textureSampleCompareLevel(shadow_atlas, shadow_sampler, uv, ref_depth);
}

fn ff_distance_attenuation(dist2: f32, cutoff_range: f32) -> f32 {
    if cutoff_range > 0.0 && dist2 >= cutoff_range * cutoff_range {
        return 0.0;
    }
    let inv_sq = 1.0 / max(dist2, 0.04);
    if cutoff_range <= 0.0 {
        return inv_sq;
    }
    let r2 = dist2 / (cutoff_range * cutoff_range);
    let window = clamp(1.0 - r2 * r2, 0.0, 1.0);
    return inv_sq * window * window;
}

// Spatially uniform per-frame Halton (2, 3) sub-froxel XY jitter so temporal accumulation
// anti-aliases diagonal sunbeam mullions and spot cones smoothly without XY polka-dot aliasing.
fn ff_halton(index_in: u32, base: u32) -> f32 {
    var f = 1.0;
    var r = 0.0;
    var i = index_in;
    for (var k: u32 = 0u; k < 6u; k = k + 1u) {
        if i == 0u {
            break;
        }
        f = f / f32(base);
        r = r + f * f32(i % base);
        i = i / base;
    }
    return r;
}

fn ff_xy_jitter(frame: u32, scale: f32) -> vec2<f32> {
    if scale <= 0.0 {
        return vec2<f32>(0.0);
    }
    let idx = (frame & 15u) + 1u;
    return (vec2<f32>(ff_halton(idx, 2u), ff_halton(idx, 3u)) - vec2<f32>(0.5)) * scale;
}

// Spatially uniform per-slice temporal golden-ratio Z jitter.
fn ff_ign_jitter(gid: vec3<u32>, frame: u32) -> f32 {
    return fract(0.5 + f32(gid.z) * 0.3819660113 + f32(frame & 63u) * 0.6180339887) - 0.5;
}

fn ff_eval_volume_weight(vol: GpuFogVolume, p: vec3<f32>) -> f32 {
    let delta = p - vol.center_shape.xyz;
    var d_norm = 0.0;
    if vol.center_shape.w < 0.5 {
        let ext = max(vol.extents_falloff.xyz, vec3<f32>(1e-4));
        let q = abs(delta) / ext;
        d_norm = max(q.x, max(q.y, q.z));
    } else {
        let radius = max(vol.extents_falloff.x, 1e-4);
        d_norm = length(delta) / radius;
    }
    if d_norm >= 1.0 {
        return 0.0;
    }
    let falloff = clamp(vol.extents_falloff.w, 0.0, 1.0);
    if falloff <= 1e-4 {
        return 1.0;
    }
    let inner = clamp(1.0 - falloff, 0.0, 0.9999);
    let t = clamp((d_norm - inner) / (1.0 - inner), 0.0, 1.0);
    return 1.0 - t * t * (3.0 - 2.0 * t);
}

@compute @workgroup_size(8, 8, 1)
fn cs_froxel_inject(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec3<u32>(u.grid_dims.xyz);
    if gid.x >= dims.x || gid.y >= dims.y || gid.z >= dims.z {
        return;
    }

    let xy_jitter = ff_xy_jitter(u.counts.w, u.temporal_params.w);
    let uv = clamp((vec2<f32>(gid.xy) + vec2<f32>(0.5) + xy_jitter) / u.grid_dims.xy, vec2<f32>(0.0), vec2<f32>(1.0));
    let p_near = ff_world_at_clip(uv, 0.0);
    let p_far = ff_world_at_clip(uv, 1.0);
    let ray_vec = p_far - p_near;
    let ray_span = length(ray_vec);
    let ray = ray_vec / max(ray_span, 1e-6);

    let near_d = u.depth_range.x;
    let ratio = u.depth_ratio.x;
    let inv_z = u.grid_dims.w;
    let s_center = (f32(gid.z) + 0.5) * inv_z;
    let jitter = ff_ign_jitter(gid, u.counts.w) * (u.temporal_params.w * 0.5);
    let s_jittered = clamp(s_center + jitter * inv_z, 0.0, 1.0);
    let s_tap_a = clamp(s_center + (jitter - 0.25) * inv_z, 0.0, 1.0);
    let s_tap_b = clamp(s_center + (jitter + 0.25) * inv_z, 0.0, 1.0);
    var d_center = ff_slice_depth(s_center, near_d, ratio);
    var d_sample = ff_slice_depth(s_jittered, near_d, ratio);
    var d_tap_a = ff_slice_depth(s_tap_a, near_d, ratio);
    var d_tap_b = ff_slice_depth(s_tap_b, near_d, ratio);

    if u.bounds_min.w > 0.5 {
        let origin = ff_world_at_linear_depth(p_near, p_far, 0.0);
        let cam_span = max(u.depth_range.w - u.depth_range.z, 1e-4);
        let ray_len_scale = max(ray_span / cam_span, 1e-5);
        let hit = ff_intersect_aabb(origin, ray, u.bounds_min.xyz, u.bounds_max.xyz);
        let t_slice0 = ff_slice_depth(f32(gid.z) * inv_z, near_d, ratio) * ray_len_scale;
        let t_slice1 = ff_slice_depth(f32(gid.z + 1u) * inv_z, near_d, ratio) * ray_len_scale;
        let clip_t0 = max(t_slice0, max(0.0, hit.x));
        let clip_t1 = min(t_slice1, hit.y);
        if clip_t1 <= clip_t0 + 1e-5 {
            textureStore(raw_out_tex, vec3<i32>(gid), vec4<f32>(0.0));
            return;
        }
        d_center = clamp(d_center * ray_len_scale, clip_t0, clip_t1) / ray_len_scale;
        d_sample = clamp(d_sample * ray_len_scale, clip_t0, clip_t1) / ray_len_scale;
        d_tap_a = clamp(d_tap_a * ray_len_scale, clip_t0, clip_t1) / ray_len_scale;
        d_tap_b = clamp(d_tap_b * ray_len_scale, clip_t0, clip_t1) / ray_len_scale;
    }

    let density_pos = ff_world_at_linear_depth(p_near, p_far, d_center);
    let world_pos = ff_world_at_linear_depth(p_near, p_far, d_sample);
    let shadow_pos_a = ff_world_at_linear_depth(p_near, p_far, d_tap_a);
    let shadow_pos_b = ff_world_at_linear_depth(p_near, p_far, d_tap_b);

    let base_density = u.global_fog.x;
    let height_falloff = u.global_fog.y;
    let base_height = u.global_fog.z;
    let g = u.global_fog.w;

    let height_above = max(density_pos.y - base_height, 0.0);
    let global_sigma = base_density * exp(-min(height_falloff * height_above, 40.0));

    var sigma_t = global_sigma;
    var sigma_s = u.global_albedo_amb.rgb * global_sigma;
    var emissive = vec3<f32>(0.0);

    let volume_count = min(u.counts.z, 32u);
    for (var v: u32 = 0u; v < volume_count; v = v + 1u) {
        let vol = u.volumes[v];
        let w = ff_eval_volume_weight(vol, density_pos);
        if w > 0.0 {
            let vol_sigma = vol.albedo_density.w * w;
            sigma_t += vol_sigma;
            sigma_s += vol.albedo_density.rgb * vol_sigma;
            emissive += vol.emission_pad.rgb * vol_sigma;
        }
    }

    if sigma_t <= 1e-7 {
        textureStore(raw_out_tex, vec3<i32>(gid), vec4<f32>(0.0));
        return;
    }

    var irradiance = u.ambient_color.rgb * u.global_albedo_amb.w;
    let sun_scale = u.scatter_scales.x;
    let local_scale = u.scatter_scales.y;
    let light_count = min(u.counts.x, 32u);
    let shadow_count = u.counts.y;

    for (var i: u32 = 0u; i < light_count; i = i + 1u) {
        let light = u.lights[i];
        let radiance = light.color_intensity.rgb * light.color_intensity.w;
        let kind = light.pos_kind.w;
        let has_shadow = light.spot_shadow.z >= -0.25 && shadow_count > 0u;
        let slot = u32(max(light.spot_shadow.z, 0.0) + 0.5);

        if kind < 0.5 {
            if sun_scale > 0.0 {
                let l = normalize(light.dir_range.xyz);
                var vis = 1.0;
                if has_shadow {
                    let cascades = clamp(u32(light.spot_shadow.x + 0.5), 1u, 4u);
                    vis = 0.5 * (
                        ff_directional_shadow(slot, cascades, shadow_pos_a)
                        + ff_directional_shadow(slot, cascades, shadow_pos_b)
                    );
                }
                if vis > 0.0 {
                    irradiance += radiance * (sun_scale * vis * ff_phase_hg(dot(ray, l), g));
                }
            }
        } else if kind < 1.5 {
            if local_scale > 0.0 {
                let to_light = light.pos_kind.xyz - world_pos;
                let dist2 = dot(to_light, to_light);
                let falloff = ff_distance_attenuation(dist2, light.dir_range.w);
                if falloff > 0.0 {
                    let l = to_light * inverseSqrt(max(dist2, 1e-8));
                    var vis = 1.0;
                    if has_shadow {
                        vis = ff_point_octa_shadow(slot, light.pos_kind.xyz, world_pos);
                    }
                    if vis > 0.0 {
                        irradiance += radiance * (local_scale * falloff * vis * ff_phase_hg(dot(ray, l), g));
                    }
                }
            }
        } else if kind < 2.5 {
            if local_scale > 0.0 {
                let to_light = light.pos_kind.xyz - world_pos;
                let dist2 = dot(to_light, to_light);
                let falloff_dist = ff_distance_attenuation(dist2, light.dir_range.w);
                if falloff_dist > 0.0 {
                    let l = to_light * inverseSqrt(max(dist2, 1e-8));
                    let cos_outer = light.spot_shadow.y;
                    let cos_theta = dot(l, normalize(light.dir_range.xyz));
                    if cos_theta > cos_outer {
                        let cone = smoothstep(
                            cos_outer,
                            max(light.spot_shadow.x, cos_outer + 1e-4),
                            cos_theta,
                        );
                        let falloff = falloff_dist * cone;
                        var vis = 1.0;
                        if has_shadow {
                            vis = ff_slot_shadow(slot, world_pos, 0.0).x;
                        }
                        if vis > 0.0 {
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
    }

    let raw_scatter = max(irradiance * sigma_s + emissive, vec3<f32>(0.0));
    let out_scatter = raw_scatter; //@nohook
//@hook:    let out_scatter = _relic_hook(raw_scatter, world_pos);
    let clamped = clamp(out_scatter, vec3<f32>(0.0), vec3<f32>(65000.0));
    textureStore(raw_out_tex, vec3<i32>(gid), vec4<f32>(clamped, min(sigma_t, 65000.0)));
}
"#;

/// Compute Pass 2 (`cs_froxel_temporal`): 3D froxel history reprojection via `prev_view_proj`
/// with frustum bounds checking and 3D froxel-velocity damping.
pub(super) const FROXEL_FOG_TEMPORAL_WGSL: &str = r#"
@group(0) @binding(1) var raw_tex: texture_3d<f32>;
@group(0) @binding(2) var history_read_tex: texture_3d<f32>;
@group(0) @binding(3) var linear_sampler: sampler;
@group(0) @binding(4) var history_write_tex: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_froxel_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec3<u32>(u.grid_dims.xyz);
    if gid.x >= dims.x || gid.y >= dims.y || gid.z >= dims.z {
        return;
    }

    let coord = vec3<i32>(gid);
    let max_xy = vec2<i32>(dims.xy) - vec2<i32>(1);
    let c0 = textureLoad(raw_tex, coord, 0);
    // Light 5-tap in-slice pre-filter (`0.72` center, `0.07` neighbors) keeps diagonal sunbeams
    // crisp while smoothing residual sub-froxel aliasing during fast camera motion.
    let cx0 = textureLoad(raw_tex, vec3<i32>(max(coord.x - 1, 0), coord.y, coord.z), 0);
    let cx1 = textureLoad(raw_tex, vec3<i32>(min(coord.x + 1, max_xy.x), coord.y, coord.z), 0);
    let cy0 = textureLoad(raw_tex, vec3<i32>(coord.x, max(coord.y - 1, 0), coord.z), 0);
    let cy1 = textureLoad(raw_tex, vec3<i32>(coord.x, min(coord.y + 1, max_xy.y), coord.z), 0);
    let current = c0 * 0.72 + (cx0 + cx1 + cy0 + cy1) * 0.07;

    let blend = u.temporal_params.x;
    let has_history = u.temporal_params.y;
    if has_history < 0.5 || blend <= 0.0 {
        textureStore(history_write_tex, coord, current);
        return;
    }

    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / u.grid_dims.xy;
    let s_center = (f32(gid.z) + 0.5) * u.grid_dims.w;
    let d_center = ff_slice_depth(s_center, u.depth_range.x, u.depth_ratio.x);
    let p_near = ff_world_at_clip(uv, 0.0);
    let p_far = ff_world_at_clip(uv, 1.0);
    let world_center = ff_world_at_linear_depth(p_near, p_far, d_center);

    var resolved = current;
    let prev_clip = u.prev_view_proj * vec4<f32>(world_center, 1.0);
    if prev_clip.w > 1e-5 {
        let prev_ndc = prev_clip.xyz / prev_clip.w;
        let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
        let prev_d = ff_view_distance(prev_ndc.z, u.prev_depth_lin);
        let prev_w = ff_depth_to_slice(prev_d, u.depth_ratio.z, u.depth_ratio.w);
        let in_bounds = prev_uv.x >= 0.0 && prev_uv.x <= 1.0
            && prev_uv.y >= 0.0 && prev_uv.y <= 1.0
            && prev_ndc.z >= 0.0 && prev_ndc.z <= 1.0
            && prev_w >= 0.0 && prev_w <= 1.0;
        if in_bounds {
            let hist = max(
                textureSampleLevel(
                    history_read_tex,
                    linear_sampler,
                    vec3<f32>(prev_uv, prev_w),
                    0.0,
                ),
                vec4<f32>(0.0),
            );
            // Attenuate history weight smoothly under fast 3D froxel motion and near frustum edges.
            let delta_froxels = (vec3<f32>(prev_uv, prev_w) - vec3<f32>(uv, s_center)) * u.grid_dims.xyz;
            let vel = length(delta_froxels);
            let edge_dist = min(
                min(prev_uv.x, 1.0 - prev_uv.x),
                min(min(prev_uv.y, 1.0 - prev_uv.y), min(prev_w, 1.0 - prev_w)),
            );
            let border_fade = smoothstep(0.0, 0.025, edge_dist);
            let vel_weight = 1.0 / (1.0 + 0.12 * vel);
            let eff_blend = clamp(blend * vel_weight * border_fade, 0.0, 0.95);
            resolved = mix(current, hist, eff_blend);
        }
    }

    textureStore(history_write_tex, coord, resolved);
}
"#;

/// Compute Pass 3 (`cs_froxel_integrate`): front-to-back analytical Beer-Lambert ray-march
/// integration along Z slices writing `(in_scattered_rgb, transmittance)`.
pub(super) const FROXEL_FOG_INTEGRATE_WGSL: &str = r#"
@group(0) @binding(1) var resolved_tex: texture_3d<f32>;
@group(0) @binding(2) var integrated_tex: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_froxel_integrate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec3<u32>(u.grid_dims.xyz);
    if gid.x >= dims.x || gid.y >= dims.y {
        return;
    }

    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / u.grid_dims.xy;
    let p_near = ff_world_at_clip(uv, 0.0);
    let p_far = ff_world_at_clip(uv, 1.0);
    let ray_vec = p_far - p_near;
    let ray_span = length(ray_vec);
    let cam_span = max(u.depth_range.w - u.depth_range.z, 1e-4);
    let ray_len_scale = ray_span / cam_span;

    var aabb_t0 = 0.0;
    var aabb_t1 = 1e30;
    if u.bounds_min.w > 0.5 {
        let origin = ff_world_at_linear_depth(p_near, p_far, 0.0);
        let ray = ray_vec / max(ray_span, 1e-6);
        let hit = ff_intersect_aabb(origin, ray, u.bounds_min.xyz, u.bounds_max.xyz);
        aabb_t0 = max(0.0, hit.x);
        aabb_t1 = hit.y;
    }

    let near_d = u.depth_range.x;
    let ratio = u.depth_ratio.x;
    let inv_z = u.grid_dims.w;

    var accum_scatter = vec3<f32>(0.0);
    var accum_transmittance = 1.0;
    var d0 = near_d;

    for (var z: u32 = 0u; z < dims.z; z = z + 1u) {
        let d1 = ff_slice_depth(f32(z + 1u) * inv_z, near_d, ratio);
        let t0 = d0 * ray_len_scale;
        let t1 = d1 * ray_len_scale;
        d0 = d1;

        let coord = vec3<i32>(i32(gid.x), i32(gid.y), i32(z));
        let data = textureLoad(resolved_tex, coord, 0);
        let slice_len = max(min(t1, aabb_t1) - max(t0, aabb_t0), 0.0);

        if slice_len > 0.0 {
            let scattering = max(data.rgb, vec3<f32>(0.0));
            let extinction = max(data.a, 0.0);
            let slice_trans = exp(-min(extinction * slice_len, 40.0));
            let integ_scatter = scattering * ((1.0 - slice_trans) / max(extinction, 1e-6));
            let slice_inscatter = select(scattering * slice_len, integ_scatter, extinction > 1e-5);

            accum_scatter += accum_transmittance * slice_inscatter;
            accum_transmittance *= slice_trans;
        }

        textureStore(
            integrated_tex,
            coord,
            vec4<f32>(
                clamp(accum_scatter, vec3<f32>(0.0), vec3<f32>(65000.0)),
                clamp(accum_transmittance, 0.0, 1.0),
            ),
        );
    }
}
"#;

/// Render Pass 4 (`fs_froxel_fog_composite`): single trilinear 3D lookup at each pixel's linear
/// depth, returning `(inscatter, transmittance)` for premultiplied-alpha `(src = One,
/// dst = SrcAlpha)` compositing directly onto the HDR scene target.
pub(super) const FROXEL_FOG_COMPOSITE_WGSL: &str = r#"
@group(0) @binding(2) var integrated_tex: texture_3d<f32>;
@group(0) @binding(3) var lin_sampler: sampler;

@fragment
fn fs_froxel_fog_composite(in: FsOut) -> @location(0) vec4<f32> {
    let max_px = max(vec2<i32>(u.scatter_scales.zw) - vec2<i32>(1), vec2<i32>(0));
    let px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), max_px);
    let depth = load_depth(px);

    let near_d = u.depth_range.x;
    let far_d = u.depth_range.y;
    let raw_d = ff_view_distance(depth, u.depth_lin);
    let view_d = select(min(raw_d, far_d), far_d, depth >= 0.99999);

    let w = clamp(ff_depth_to_slice(view_d, near_d, u.depth_ratio.y), 0.0, 1.0);
    let grid_z = u.grid_dims.z;
    let inv_z = u.grid_dims.w;
    let fz = w * grid_z;
    let half_z = 0.5 * inv_z;
    let sample_z = clamp((fz - 0.5) * inv_z, half_z, 1.0 - half_z);
    let fog = textureSampleLevel(integrated_tex, lin_sampler, vec3<f32>(in.uv, sample_z), 0.0);

    // Smoothly interpolate from exact identity (`view_d <= near_d`) across the first slice.
    let near_t = clamp(fz, 0.0, 1.0);
    let inscatter = clamp(max(fog.rgb, vec3<f32>(0.0)) * near_t, vec3<f32>(0.0), vec3<f32>(65000.0));
    let transmittance = mix(1.0, clamp(fog.a, 0.0, 1.0), near_t);
    return vec4<f32>(inscatter, transmittance);
}
"#;

/// Lightweight analytical fullscreen exponential height-fog fallback for downlevel non-compute
/// adapters (`!supports_froxel_fog_compute`), preserving `(src = One, dst = SrcAlpha)` HDR
/// compositing and [`crate::ColorHook`].
pub(super) const FROXEL_FOG_FALLBACK_WGSL: &str = r#"
@fragment
fn fs_froxel_fog_fallback(in: FsOut) -> @location(0) vec4<f32> {
    let max_px = max(vec2<i32>(u.scatter_scales.zw) - vec2<i32>(1), vec2<i32>(0));
    let px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), max_px);
    let depth = load_depth(px);

    let near_d = u.depth_range.x;
    let far_d = u.depth_range.y;
    let p_near = ff_world_at_clip(in.uv, 0.0);
    let p_far = ff_world_at_clip(in.uv, 1.0);
    let ray_vec = p_far - p_near;
    let ray_span = length(ray_vec);
    let ray = ray_vec / max(ray_span, 1e-6);
    let cam_span = max(u.depth_range.w - u.depth_range.z, 1e-4);
    let ray_len_scale = ray_span / cam_span;

    let raw_d = ff_view_distance(depth, u.depth_lin);
    let view_d = select(min(raw_d, far_d), far_d, depth >= 0.99999);
    if view_d <= near_d {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let origin = u.camera_pos.xyz;
    var t0 = near_d * ray_len_scale;
    var t1 = view_d * ray_len_scale;
    if u.bounds_min.w > 0.5 {
        let hit = ff_intersect_aabb(origin, ray, u.bounds_min.xyz, u.bounds_max.xyz);
        t0 = max(t0, max(0.0, hit.x));
        t1 = min(t1, hit.y);
    }
    let span = max(t1 - t0, 0.0);
    if span <= 1e-4 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let density = u.global_fog.x;
    let falloff = u.global_fog.y;
    let base_h = u.global_fog.z;
    let g = u.global_fog.w;
    let p_mid = origin + ray * (0.5 * (t0 + t1));
    let h_mid = max(p_mid.y - base_h, 0.0);
    let sigma = density * exp(-min(falloff * h_mid, 40.0));
    let transmittance = exp(-min(sigma * span, 40.0));

    var irrad = u.ambient_color.rgb * u.global_albedo_amb.w;
    let light_count = min(u.counts.x, 32u);
    for (var i: u32 = 0u; i < light_count; i = i + 1u) {
        let light = u.lights[i];
        if light.pos_kind.w < 0.5 && u.scatter_scales.x > 0.0 {
            let l = normalize(light.dir_range.xyz);
            let rad = light.color_intensity.rgb * light.color_intensity.w;
            irrad += rad * (u.scatter_scales.x * ff_phase_hg(dot(ray, l), g));
        }
    }

    let raw_inscatter = max(irrad * u.global_albedo_amb.rgb, vec3<f32>(0.0)) * (1.0 - transmittance);
    let out_inscatter = raw_inscatter; //@nohook
//@hook:    let out_inscatter = _relic_hook(raw_inscatter, p_mid);
    return vec4<f32>(clamp(out_inscatter, vec3<f32>(0.0), vec3<f32>(65000.0)), transmittance);
}
"#;
