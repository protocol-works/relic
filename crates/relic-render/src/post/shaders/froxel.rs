//! WGSL shaders for [`crate::post::froxel`]: frustum-aligned 3D froxel volumetric fog
//! (Pass 1: light/density injection + temporal reprojection, Pass 2: front-to-back transmittance
//! and in-scattering accumulation, Pass 3: single trilinear 3D HDR composite).

/// Uniform block and depth/math helpers shared by all three froxel volumetric fog passes.
pub(crate) const FROXEL_COMMON_WGSL: &str = r#"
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

struct FroxelUniforms {
    inv_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    // [grid_x, grid_y, grid_z, 0.0]
    grid_dims: vec4<f32>,
    // [fog_near, fog_far, cam_near, cam_far]
    depth_range: vec4<f32>,
    // [m22, m32, m23, m33] of current projection
    depth_lin: vec4<f32>,
    // [m22, m32, m23, m33] of previous projection
    prev_depth_lin: vec4<f32>,
    // [prev_near, prev_far, temporal_blend, has_history]
    temporal: vec4<f32>,
    // [density, height_falloff, base_height, anisotropy]
    fog_params: vec4<f32>,
    // [scattering_r, scattering_g, scattering_b, ambient_intensity]
    scattering_ambient: vec4<f32>,
    // [ambient_r, ambient_g, ambient_b, jitter_z]
    ambient_jitter: vec4<f32>,
    // [light_count, shadow_count, 0.0, 0.0]
    counts: vec4<f32>,
    lights: array<FroxelLight, 32>,
    shadows: array<FroxelShadowSlot, 16>,
};

@group(0) @binding(0) var<uniform> u: FroxelUniforms;

fn froxel_view_distance(depth: f32, depth_lin: vec4<f32>) -> f32 {
    let denom = depth * depth_lin.z - depth_lin.x;
    let z = (depth_lin.y - depth * depth_lin.w) / select(denom, 1e-6, abs(denom) < 1e-6);
    return abs(z);
}

fn froxel_slice_depth(s: f32, near_d: f32, far_d: f32) -> f32 {
    return near_d * pow(max(far_d / max(near_d, 1e-4), 1.0001), clamp(s, 0.0, 1.0));
}

fn froxel_depth_to_slice(d: f32, near_d: f32, far_d: f32) -> f32 {
    let ratio = max(far_d / max(near_d, 1e-4), 1.0001);
    return log(max(d, near_d) / max(near_d, 1e-4)) / log(ratio);
}

fn froxel_world_at_clip(uv: vec2<f32>, clip_z: f32) -> vec3<f32> {
    let w = u.inv_view_proj * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, clip_z, 1.0);
    return w.xyz / select(w.w, 1e-6, abs(w.w) < 1e-6);
}

fn froxel_world_at_linear_depth(p_near: vec3<f32>, p_far: vec3<f32>, d: f32) -> vec3<f32> {
    let cam_near = u.depth_range.z;
    let cam_far = u.depth_range.w;
    let t = (d - cam_near) / max(cam_far - cam_near, 1e-4);
    return mix(p_near, p_far, t);
}
"#;

/// Pass 1 (`cs_inject`): evaluates exponential height-fog density, directional (CSM shadowed),
/// point (octahedral shadowed), spot (shadowed), and ambient in-scattering with Henyey-Greenstein
/// phase function, then blends with reprojected previous-frame froxel history.
pub(crate) const FROXEL_INJECT_WGSL: &str = r#"
@group(0) @binding(1) var history_tex: texture_3d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var shadow_atlas: texture_depth_2d;
@group(0) @binding(4) var shadow_sampler: sampler_comparison;
@group(0) @binding(5) var out_tex: texture_storage_3d<rgba16float, write>;

fn froxel_slot_light(idx: u32, p: vec3<f32>, margin: f32) -> vec2<f32> {
    let shadow_count = u32(u.counts.y);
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
    let half_texel = 0.5 / vec2<f32>(textureDimensions(shadow_atlas));
    let uv = clamp(
        tile_min + local_uv * tile_size,
        tile_min + half_texel,
        tile_min + vec2<f32>(tile_size) - half_texel,
    );
    let ref_depth = clamp(ndc.z - slot.atlas_rect_bias.w, 0.0, 1.0);
    let lit = textureSampleCompareLevel(shadow_atlas, shadow_sampler, uv, ref_depth);
    return vec2<f32>(lit, select(1.0, 0.5, ndc.z > hi));
}

fn froxel_directional_shadow(base_slot: u32, cascades: u32, p: vec3<f32>) -> f32 {
    var past_far = vec2<f32>(1.0, 0.0);
    for (var c: u32 = 0u; c < cascades; c = c + 1u) {
        let lit = froxel_slot_light(base_slot + c, p, select(0.0, 0.02, cascades > 1u));
        if lit.y > 0.75 {
            return lit.x;
        }
        if lit.y > 0.25 && past_far.y < 0.25 {
            past_far = lit;
        }
    }
    return past_far.x;
}

fn froxel_point_octa_light(idx: u32, light_pos: vec3<f32>, p: vec3<f32>) -> f32 {
    let shadow_count = u32(u.counts.y);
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
    let half_texel = 0.5 / vec2<f32>(textureDimensions(shadow_atlas));
    let uv = clamp(
        half_min + local_uv * half_size,
        half_min + half_texel,
        half_min + half_size - half_texel,
    );
    let ref_depth = clamp(norm_depth - slot.atlas_rect_bias.w, 0.0, 1.0);
    return textureSampleCompareLevel(shadow_atlas, shadow_sampler, uv, ref_depth);
}

fn froxel_distance_attenuation(dist2: f32, cutoff_range: f32) -> f32 {
    let inv_sq = 1.0 / max(dist2, 0.04);
    if cutoff_range <= 0.0 {
        return inv_sq;
    }
    let r2 = dist2 / (cutoff_range * cutoff_range);
    let window = clamp(1.0 - r2 * r2, 0.0, 1.0);
    return inv_sq * window * window;
}

// Henyey-Greenstein phase function normalized so isotropic scattering (`g = 0`) equals `1.0`.
fn froxel_phase_hg(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / pow(max(1.0 + g2 - 2.0 * g * cos_theta, 1e-4), 1.5);
}

@compute @workgroup_size(8, 8, 1)
fn cs_inject(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec3<u32>(u.grid_dims.xyz);
    if gid.x >= dims.x || gid.y >= dims.y || gid.z >= dims.z {
        return;
    }

    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / u.grid_dims.xy;
    let p_near = froxel_world_at_clip(uv, 0.0);
    let p_far = froxel_world_at_clip(uv, 1.0);
    let ray = normalize(p_far - p_near);

    let near_d = u.depth_range.x;
    let far_d = u.depth_range.y;
    let s_center = (f32(gid.z) + 0.5) / u.grid_dims.z;
    let s_jittered = clamp((f32(gid.z) + 0.5 + u.ambient_jitter.w) / u.grid_dims.z, 0.0, 1.0);

    let d_center = froxel_slice_depth(s_center, near_d, far_d);
    let d_sample = froxel_slice_depth(s_jittered, near_d, far_d);
    let world_pos = froxel_world_at_linear_depth(p_near, p_far, d_sample);

    let base_density = u.fog_params.x;
    let height_falloff = u.fog_params.y;
    let base_height = u.fog_params.z;
    let g = u.fog_params.w;

    let height_above = max(world_pos.y - base_height, 0.0);
    let density = base_density * exp(-height_falloff * height_above);

    var lighting = u.ambient_jitter.rgb * u.scattering_ambient.w;
    let light_count = u32(u.counts.x);
    let shadow_count = u32(u.counts.y);

    for (var i: u32 = 0u; i < light_count; i = i + 1u) {
        let light = u.lights[i];
        let radiance = light.color_intensity.rgb * light.color_intensity.w;
        let kind = light.pos_kind.w;
        let has_shadow = light.spot_shadow.z >= -0.25 && shadow_count > 0u;
        let slot = u32(max(light.spot_shadow.z, 0.0) + 0.5);

        if kind < 0.5 {
            // Directional light (optional CSM shadows).
            let l = normalize(light.dir_range.xyz);
            var vis = 1.0;
            if has_shadow {
                let cascades = clamp(u32(light.spot_shadow.x + 0.5), 1u, 4u);
                vis = froxel_directional_shadow(slot, cascades, world_pos);
            }
            lighting += radiance * (vis * froxel_phase_hg(dot(ray, l), g));
        } else if kind < 1.5 {
            // Point light (optional 6-face omnidirectional shadows).
            let to_light = light.pos_kind.xyz - world_pos;
            let dist2 = dot(to_light, to_light);
            let falloff = froxel_distance_attenuation(dist2, light.dir_range.w);
            if falloff > 0.0 {
                let l = to_light * inverseSqrt(max(dist2, 1e-8));
                var vis = 1.0;
                if has_shadow {
                    vis = froxel_point_octa_light(slot, light.pos_kind.xyz, world_pos);
                }
                lighting += radiance * (falloff * vis * froxel_phase_hg(dot(ray, l), g));
            }
        } else if kind < 2.5 {
            // Spot light (optional shadow slot).
            let to_light = light.pos_kind.xyz - world_pos;
            let dist2 = dot(to_light, to_light);
            let l = to_light * inverseSqrt(max(dist2, 1e-8));
            let cos_outer = light.spot_shadow.y;
            let cos_theta = dot(l, normalize(light.dir_range.xyz));
            if cos_theta > cos_outer {
                let cone = smoothstep(
                    cos_outer,
                    max(light.spot_shadow.x, cos_outer + 1e-4),
                    cos_theta,
                );
                let falloff = froxel_distance_attenuation(dist2, light.dir_range.w) * cone;
                if falloff > 0.0 {
                    var vis = 1.0;
                    if has_shadow {
                        vis = froxel_slot_light(slot, world_pos, 0.0).x;
                    }
                    lighting += radiance * (falloff * vis * froxel_phase_hg(dot(ray, l), g));
                }
            }
        }
    }

    let scattering = max(lighting, vec3<f32>(0.0)) * u.scattering_ambient.rgb * density;
    var current = vec4<f32>(scattering, density);

    // Temporal reprojection & exponential moving average against previous-frame froxel history.
    let blend = u.temporal.z;
    if u.temporal.w > 0.5 && blend > 0.0 {
        let world_unjittered = froxel_world_at_linear_depth(p_near, p_far, d_center);
        let prev_clip = u.prev_view_proj * vec4<f32>(world_unjittered, 1.0);
        if prev_clip.w > 1e-5 {
            let prev_ndc = prev_clip.xyz / prev_clip.w;
            let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
            let prev_d = froxel_view_distance(prev_ndc.z, u.prev_depth_lin);
            let prev_w = froxel_depth_to_slice(prev_d, u.temporal.x, u.temporal.y);
            let in_bounds = prev_uv.x >= 0.0 && prev_uv.x <= 1.0
                && prev_uv.y >= 0.0 && prev_uv.y <= 1.0
                && prev_ndc.z >= 0.0 && prev_ndc.z <= 1.0
                && prev_w >= 0.0 && prev_w <= 1.0;
            if in_bounds {
                let hist = textureSampleLevel(
                    history_tex,
                    linear_sampler,
                    vec3<f32>(prev_uv, prev_w),
                    0.0,
                );
                current = mix(current, hist, clamp(blend, 0.0, 0.95));
            }
        }
    }

    textureStore(out_tex, vec3<i32>(gid), current);
}
"#;

/// Pass 2 (`cs_accumulate`): front-to-back analytical prefix-sum integration along `z`,
/// computing accumulated in-scattering (`rgb`) and transmittance (`a`).
pub(crate) const FROXEL_ACCUMULATE_WGSL: &str = r#"
@group(0) @binding(1) var scatter_tex: texture_3d<f32>;
@group(0) @binding(2) var integrated_tex: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_accumulate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec3<u32>(u.grid_dims.xyz);
    if gid.x >= dims.x || gid.y >= dims.y {
        return;
    }

    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / u.grid_dims.xy;
    let p_near = froxel_world_at_clip(uv, 0.0);
    let p_far = froxel_world_at_clip(uv, 1.0);
    let cam_span = max(u.depth_range.w - u.depth_range.z, 1e-4);
    let ray_len_scale = length(p_far - p_near) / cam_span;

    let near_d = u.depth_range.x;
    let far_d = u.depth_range.y;
    let inv_z = 1.0 / u.grid_dims.z;

    var accum_scatter = vec3<f32>(0.0);
    var accum_transmittance = 1.0;
    var d0 = near_d;

    for (var z: u32 = 0u; z < dims.z; z = z + 1u) {
        let d1 = froxel_slice_depth(f32(z + 1u) * inv_z, near_d, far_d);
        let slice_len = max((d1 - d0) * ray_len_scale, 0.0);
        d0 = d1;

        let data = textureLoad(scatter_tex, vec3<i32>(i32(gid.x), i32(gid.y), i32(z)), 0);
        let scattering = max(data.rgb, vec3<f32>(0.0));
        let extinction = max(data.a, 0.0);

        let slice_transmittance = exp(-extinction * slice_len);
        let integ_scatter = scattering * ((1.0 - slice_transmittance) / max(extinction, 1e-6));
        let slice_inscatter = select(scattering * slice_len, integ_scatter, extinction > 1e-5);

        accum_scatter += accum_transmittance * slice_inscatter;
        accum_transmittance *= slice_transmittance;

        textureStore(
            integrated_tex,
            vec3<i32>(i32(gid.x), i32(gid.y), i32(z)),
            vec4<f32>(accum_scatter, accum_transmittance),
        );
    }
}
"#;

/// Pass 3 (`fs_froxel_composite`): single trilinear 3D lookup into the integrated froxel volume,
/// compositing `hdr = hdr * transmittance + inscatter` cleanly respecting scene depth.
pub(crate) const FROXEL_COMPOSITE_WGSL: &str = r#"
@group(0) @binding(2) var color_tex: texture_2d<f32>;
@group(0) @binding(3) var integrated_tex: texture_3d<f32>;
@group(0) @binding(4) var lin_sampler: sampler;

@fragment
fn fs_froxel_composite(in: FsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.position.xy);
    let color = textureLoad(color_tex, px, 0);
    let depth = load_depth(px);

    let near_d = u.depth_range.x;
    let far_d = u.depth_range.y;
    let view_d = select(froxel_view_distance(depth, u.depth_lin), far_d, depth >= 0.99999);

    let w = clamp(froxel_depth_to_slice(view_d, near_d, far_d), 0.0, 1.0);
    let grid_z = u.grid_dims.z;
    let fz = w * grid_z;
    let sample_z = clamp((fz - 0.5) / grid_z, 0.0, 1.0);
    let fog = textureSampleLevel(integrated_tex, lin_sampler, vec3<f32>(in.uv, sample_z), 0.0);

    // Smoothly blend from identity across the first half-slice so near-plane geometry has no seam.
    let near_t = clamp(fz * 2.0, 0.0, 1.0);
    let inscatter = max(fog.rgb, vec3<f32>(0.0)) * near_t;
    let transmittance = mix(1.0, clamp(fog.a, 0.0, 1.0), near_t);

    let out_rgb = max(color.rgb, vec3<f32>(0.0)) * transmittance + inscatter;
    return vec4<f32>(out_rgb, color.a);
}
"#;
