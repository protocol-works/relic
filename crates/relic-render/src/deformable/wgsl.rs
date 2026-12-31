//! Portable WGSL shader for [`super::DeformableSurfacePass`]: 16-bit vertex height+berm
//! displacement, filtered `Rg16Float` central-difference normals, heightfield raking self-shadows,
//! track-cavity ambient occlusion, cool-blue snow subsurface wrap scatter (or warm damp darkening
//! in wet sand & mud), local point-light illumination, and multi-scale view-dependent crystalline
//! micro-facet glints.
//!
//! Requires only `wgpu::Features::empty()` and `wgpu::Limits::downlevel_defaults()`, and uses
//! `textureSampleLevel` / `textureSampleCompareLevel` so control flow is 100% portable across
//! Metal (MSL), Vulkan (SPIR-V), DirectX 12 (HLSL), and WebGPU.

pub(super) const DEFORMABLE_SURFACE_WGSL: &str = r#"
struct ShadowSlot {
    light_view_proj: mat4x4<f32>,
    atlas_rect_bias: vec4<f32>,
};

struct DeformableSurfaceUniforms {
    view_proj: mat4x4<f32>,
    camera_pos_time: vec4<f32>,
    patch_center_size: vec4<f32>,
    patch_heights_dims: vec4<f32>,
    texel_steps_preset: vec4<f32>,
    albedo_rough: vec4<f32>,
    cavity_tint_rough: vec4<f32>,
    subsurface_tint_str: vec4<f32>,
    glint_ao_params: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color_hdr: vec4<f32>,
    ambient_color_int: vec4<f32>,
    hemi_sky_int: vec4<f32>,
    hemi_ground_env: vec4<f32>,
    fog_color_near: vec4<f32>,
    fog_far_atmo: vec4<f32>,
    csm_splits: vec4<f32>,
    shadow_slots: array<ShadowSlot, 4>,
    local_light_pos_inv_range: array<vec4<f32>, 8>,
    local_light_color_range: array<vec4<f32>, 8>,
};

@group(0) @binding(0) var<uniform> u: DeformableSurfaceUniforms;
@group(0) @binding(1) var height_tex: texture_2d<f32>;
@group(0) @binding(2) var slope_tex: texture_2d<f32>;
@group(0) @binding(3) var state_tex: texture_2d<f32>;
@group(0) @binding(4) var surface_sampler: sampler;
@group(0) @binding(5) var shadow_atlas: texture_depth_2d;
@group(0) @binding(6) var shadow_sampler: sampler_comparison;

struct VertexIn {
    @location(0) grid_uv: vec2<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) disp: f32,
};

fn decode_disp_texel(coord: vec2<i32>, max_i: vec2<i32>, half_span: f32) -> f32 {
    let c = clamp(coord, vec2<i32>(0, 0), max_i);
    let rg = textureLoad(height_tex, c, 0).rg;
    let q01 = (rg.x * 65280.0 + rg.y * 255.0) * (1.0 / 65535.0);
    return (q01 * 2.0 - 1.0) * half_span;
}

fn sample_displacement_uv(uv: vec2<f32>) -> f32 {
    let res = u.patch_heights_dims.z;
    let half_span = u.patch_heights_dims.y;
    let max_f = max(res - 1.0, 1.0);
    let max_i = vec2<i32>(i32(max_f), i32(max_f));
    let uv_c = clamp(uv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0));
    let g = uv_c * max_f;
    let p0 = vec2<i32>(floor(g));
    let f = g - floor(g);
    let d00 = decode_disp_texel(p0, max_i, half_span);
    let d10 = decode_disp_texel(p0 + vec2<i32>(1, 0), max_i, half_span);
    let d01 = decode_disp_texel(p0 + vec2<i32>(0, 1), max_i, half_span);
    let d11 = decode_disp_texel(p0 + vec2<i32>(1, 1), max_i, half_span);
    let top = mix(d00, d10, f.x);
    let bot = mix(d01, d11, f.x);
    return mix(top, bot, f.y);
}

fn world_xz_to_uv(xz: vec2<f32>) -> vec2<f32> {
    return (xz - u.patch_center_size.xy) / max(u.patch_center_size.zw, vec2<f32>(1e-3)) + vec2<f32>(0.5, 0.5);
}

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    let uv = clamp(in.grid_uv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0));
    let xz = u.patch_center_size.xy + (uv - vec2<f32>(0.5, 0.5)) * u.patch_center_size.zw;
    let disp = sample_displacement_uv(uv);
    let world_pos = vec3<f32>(xz.x, u.patch_heights_dims.x + disp, xz.y);

    var out: VertexOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.uv = uv;
    out.disp = disp;
    return out;
}

fn sample_shadow_slot(slot: ShadowSlot, world_pos: vec3<f32>, normal: vec3<f32>, sun_dir: vec3<f32>) -> f32 {
    let ndl = max(dot(normal, sun_dir), 0.0);
    let normal_off = normal * (0.015 + 0.045 * (1.0 - ndl));
    let clip = slot.light_view_proj * vec4<f32>(world_pos + normal_off, 1.0);
    if (abs(clip.w) < 1e-6) {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let depth = ndc.z - slot.atlas_rect_bias.w;
    let in_bounds = uv.x >= 0.002 && uv.x <= 0.998 && uv.y >= 0.002 && uv.y <= 0.998 && depth >= 0.0 && depth <= 1.0;
    let atlas_uv = slot.atlas_rect_bias.xy + clamp(uv, vec2<f32>(0.002), vec2<f32>(0.998)) * slot.atlas_rect_bias.z;
    let texel = 1.0 / max(u.fog_far_atmo.w, 1.0);
    let s0 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, atlas_uv, depth);
    let s1 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, atlas_uv + vec2<f32>(texel, 0.0), depth);
    let s2 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, atlas_uv - vec2<f32>(texel, 0.0), depth);
    let s3 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, atlas_uv + vec2<f32>(0.0, texel), depth);
    let s4 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, atlas_uv - vec2<f32>(0.0, texel), depth);
    let pcf = (s0 * 2.0 + s1 + s2 + s3 + s4) * (1.0 / 6.0);
    return select(1.0, pcf, in_bounds);
}

fn evaluate_sun_shadow(world_pos: vec3<f32>, normal: vec3<f32>, sun_dir: vec3<f32>, view_dist: f32) -> f32 {
    let count = i32(u.fog_far_atmo.z + 0.5);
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

// High-precision 3-tap heightfield raymarch casting crisp raking shadows from raised berms into
// adjacent carved grooves at sub-centimeter resolution.
fn evaluate_berm_self_shadow(world_pos: vec3<f32>, disp_here: f32, sun_dir: vec3<f32>) -> f32 {
    let xz_len = length(sun_dir.xz);
    if (sun_dir.y <= 0.015 || xz_len <= 1e-4) {
        return 1.0;
    }
    let march_dir = sun_dir.xz / xz_len;
    let tan_elev = sun_dir.y / xz_len;
    let softness = 18.0 / max(u.patch_heights_dims.w, 0.05);

    let d0 = 0.14;
    let h0 = sample_displacement_uv(world_xz_to_uv(world_pos.xz + march_dir * d0));
    let occ0 = clamp(1.0 - max(h0 - (disp_here + d0 * tan_elev), 0.0) * softness, 0.0, 1.0);

    let d1 = 0.34;
    let h1 = sample_displacement_uv(world_xz_to_uv(world_pos.xz + march_dir * d1));
    let occ1 = clamp(1.0 - max(h1 - (disp_here + d1 * tan_elev), 0.0) * (softness * 0.72), 0.0, 1.0);

    let d2 = 0.68;
    let h2 = sample_displacement_uv(world_xz_to_uv(world_pos.xz + march_dir * d2));
    let occ2 = clamp(1.0 - max(h2 - (disp_here + d2 * tan_elev), 0.0) * (softness * 0.48), 0.0, 1.0);

    return min(occ0, min(occ1, occ2));
}

fn pcg3d(v_in: vec3<u32>) -> vec3<u32> {
    var v = v_in * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> vec3<u32>(16u);
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

// Evaluates one crystalline micro-facet grid tier at `scale` cells/meter rotated by `(cos_a, sin_a)`.
fn evaluate_glint_tier(
    xz: vec2<f32>,
    n: vec3<f32>,
    t1: vec3<f32>,
    t2: vec3<f32>,
    half_vec: vec3<f32>,
    scale: f32,
    rot_cs: vec2<f32>,
    sharpness: f32,
    sparsity_gate: f32,
    tier_seed: u32,
) -> vec3<f32> {
    let p_rot = vec2<f32>(
        xz.x * rot_cs.x - xz.y * rot_cs.y,
        xz.x * rot_cs.y + xz.y * rot_cs.x,
    ) * scale;
    let cell_f = floor(p_rot);
    let local = p_rot - cell_f - vec2<f32>(0.5, 0.5);

    let cx = u32(i32(cell_f.x) + 131072);
    let cz = u32(i32(cell_f.y) + 131072);
    let h0 = pcg3d(vec3<u32>(cx, cz, tier_seed));
    let h1 = pcg3d(vec3<u32>(cx ^ 0x9e3779b9u, cz ^ 0x7f4a7c15u, tier_seed + 17u));
    let r0 = vec3<f32>(h0 & vec3<u32>(0xffffu)) * (1.0 / 65535.0);
    let r1 = vec3<f32>(h1 & vec3<u32>(0xffffu)) * (1.0 / 65535.0);

    if (r0.z < sparsity_gate) {
        return vec3<f32>(0.0);
    }

    // Jittered circular crystal platelet footprint inside the Voronoi-like cell (avoids square pixels).
    let center = (r0.xy - vec2<f32>(0.5, 0.5)) * 0.50;
    let dist = length(local - center);
    let spot = 1.0 - smoothstep(0.14, 0.39, dist);
    if (spot <= 0.001) {
        return vec3<f32>(0.0);
    }

    // Random 3D hexagonal crystal platelet normal perturbation in surface tangent frame.
    let phi = r1.x * 6.2831853;
    let tilt_mag = 0.06 + 0.82 * sqrt(r1.y);
    let m_dir = normalize(n + (t1 * cos(phi) + t2 * sin(phi)) * tilt_mag);

    let align = max(dot(m_dir, half_vec), 0.0);
    let flash = pow(align, sharpness) * spot * (0.55 + 1.15 * r1.z);

    // Subtle crystalline ice prismatic dispersion tint on strong flashes.
    let prism_phase = r0.x * 6.2831853;
    let prism = vec3<f32>(
        1.0 + 0.16 * cos(prism_phase),
        1.0 + 0.14 * cos(prism_phase + 2.094),
        1.0 + 0.20 * cos(prism_phase + 4.188),
    );
    return prism * flash;
}

fn ggx_direct_brdf(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, albedo: vec3<f32>, roughness: f32, f0_scalar: f32) -> vec3<f32> {
    let ndl = max(dot(n, l), 0.0);
    if (ndl <= 0.0005) {
        return vec3<f32>(0.0);
    }
    let ndv = max(dot(n, v), 0.001);
    let h = normalize(l + v);
    let ndh = max(dot(n, h), 0.0);
    let vdh = max(dot(v, h), 0.0);

    let a = roughness * roughness;
    let a2 = a * a;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let ndf = a2 / max(3.14159265 * denom * denom, 1e-5);
    let k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
    let gv = ndv / (ndv * (1.0 - k) + k);
    let gl = ndl / (ndl * (1.0 - k) + k);

    let f0 = vec3<f32>(f0_scalar);
    let om = 1.0 - vdh;
    let om2 = om * om;
    let fresnel = f0 + (vec3<f32>(1.0) - f0) * (om2 * om2 * om);
    let spec = (ndf * gv * gl * fresnel) / max(4.0 * ndv * ndl, 1e-4);
    let diffuse = (vec3<f32>(1.0) - fresnel) * albedo * (1.0 / 3.14159265);
    return (diffuse + spec) * ndl;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let res = max(u.patch_heights_dims.z, 2.0);
    // Half-texel center alignment matching vertex grid coordinates [0, res - 1].
    let sample_uv = (in.uv * (res - 1.0) + vec2<f32>(0.5, 0.5)) / res;
    let slope = textureSampleLevel(slope_tex, surface_sampler, sample_uv, 0.0).xy;
    let state = textureSampleLevel(state_tex, surface_sampler, sample_uv, 0.0);

    let cavity_ao = state.x;
    let depth_frac = state.y;
    let berm_frac = state.z;
    let compaction = state.w;

    let xz = in.world_pos.xz;
    let preset = i32(u.texel_steps_preset.z + 0.5);

    // Subtle multi-wave wind-rippled powder / grain micro-normal (smoothed down inside compacted ruts).
    let grain_amp = (1.0 - 0.65 * compaction) * select(0.032, 0.046, preset == 1);
    let ripple_x = cos(xz.x * 2.9 + xz.y * 1.4) * 0.55 + cos(xz.x * 8.7 - xz.y * 6.1) * 0.30;
    let ripple_z = sin(xz.y * 3.3 - xz.x * 1.1) * 0.55 + sin(xz.y * 9.3 + xz.x * 5.7) * 0.30;
    let dh_dx = slope.x + ripple_x * grain_amp;
    let dh_dz = slope.y + ripple_z * grain_amp;
    let n = normalize(vec3<f32>(-dh_dx, 1.0, -dh_dz));

    // Orthonormal surface tangent frame for 3D crystalline micro-facet normal perturbation.
    let up_ref = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.z) > 0.92);
    let t1 = normalize(cross(up_ref, n));
    let t2 = cross(n, t1);

    let view_vec = u.camera_pos_time.xyz - in.world_pos;
    let view_dist = length(view_vec);
    let v = view_vec / max(view_dist, 1e-4);

    // Subtle grain albedo variation + compressed groove tinting (cool glacial blue in snow,
    // damp pore-water darkening in wet sand & soft mud).
    let grain_tone = 0.97 + 0.05 * sin(xz.x * 5.3 + xz.y * 4.1) * cos(xz.y * 6.7 - xz.x * 3.9);
    let base_albedo = u.albedo_rough.rgb * grain_tone;
    let cavity_mix = clamp(compaction * select(0.56, 0.78, preset > 0), 0.0, 0.92);
    let albedo = mix(base_albedo, u.cavity_tint_rough.rgb, cavity_mix);
    let roughness = mix(u.albedo_rough.w, u.cavity_tint_rough.w, compaction);
    let f0_scalar = mix(0.032, select(0.044, 0.052, preset > 0), compaction);

    // 1. Direct sun Cook-Torrance GGX + CSM shadows + 3-tap heightfield berm self-shadowing.
    let sun_dir = normalize(u.sun_dir_intensity.xyz);
    let sun_radiance = u.sun_color_hdr.rgb * u.sun_dir_intensity.w;
    let shadow_csm = evaluate_sun_shadow(in.world_pos, n, sun_dir, view_dist);
    let shadow_berm = evaluate_berm_self_shadow(in.world_pos, in.disp, sun_dir);
    let sun_vis = shadow_csm * shadow_berm;

    var direct = ggx_direct_brdf(n, v, sun_dir, albedo, roughness, f0_scalar) * sun_radiance * sun_vis;

    // 2. Physically-inspired subsurface wrap scatter & backlit snow-berm translucency.
    let sss_strength = u.subsurface_tint_str.w;
    if (sss_strength > 0.001) {
        let raw_ndl = dot(n, sun_dir);
        let wrap = 0.48;
        let ndl_wrap = clamp((raw_ndl + wrap) / (1.0 + wrap), 0.0, 1.0);
        let terminator_band = max(ndl_wrap - max(raw_ndl, 0.0) * 0.72, 0.0);
        // Backlit thin snow/sand berms transmit warm-rimmed subsurface light toward the camera.
        let back_align = pow(max(dot(v, -sun_dir + n * 0.45), 0.0), 3.0);
        let berm_trans = berm_frac * (0.45 + 0.95 * back_align) * (0.35 + 0.65 * shadow_csm);
        let sss_vis = mix(0.32, 1.0, sun_vis);
        let sss_contrib = u.subsurface_tint_str.rgb
            * sss_strength
            * (terminator_band * 0.62 + berm_trans * 0.48)
            * sss_vis
            * u.sun_dir_intensity.w
            * 0.28;
        direct += sss_contrib;
    }

    // 3. View-dependent multi-scale crystalline micro-facet snow / mineral glints.
    let glint_int = u.glint_ao_params.x;
    let glint_dens = u.glint_ao_params.y;
    var glints = vec3<f32>(0.0);
    // Smooth distance attenuation prevents distant sub-pixel aliasing while keeping near/mid sparkles razor-crisp.
    let glint_dist_fade = 1.0 / (1.0 + view_dist * view_dist * 0.0038);
    // Fresh fluffy crests & berms sparkle brightest; compressed ruts sparkle slightly tighter/fainter.
    let surface_crystal_mask = (1.0 - 0.35 * compaction + 0.28 * berm_frac) * glint_int * glint_dist_fade;

    let sun_ndl = max(dot(n, sun_dir), 0.0);
    if (surface_crystal_mask > 0.002 && sun_ndl > 0.01 && sun_vis > 0.04) {
        let h_sun = normalize(sun_dir + v);
        // Tier 0: Larger primary ice crystal platelets (crisp HDR diamond flashes).
        let g0 = evaluate_glint_tier(
            xz, n, t1, t2, h_sun,
            glint_dens * 0.52,
            vec2<f32>(0.9455, 0.3256),
            220.0,
            0.54,
            11u,
        );
        // Tier 1: Finer secondary snow-grain micro-facets rotated 39 deg (lively fine twinkle).
        let g1 = evaluate_glint_tier(
            xz, n, t1, t2, h_sun,
            glint_dens * 1.12,
            vec2<f32>(0.7771, -0.6293),
            145.0,
            0.48,
            97u,
        );
        // Broad subtle ice-sheen micro-shimmer tying individual sparkles to the snow crest.
        let g_shimmer = evaluate_glint_tier(
            xz, n, t1, t2, h_sun,
            glint_dens * 0.32,
            vec2<f32>(0.5299, 0.8480),
            54.0,
            0.32,
            251u,
        ) * 0.16;
        glints += (g0 * 2.35 + g1 * 1.45 + g_shimmer)
            * sun_radiance
            * sun_vis
            * smoothstep(0.0, 0.16, sun_ndl)
            * surface_crystal_mask;
    }

    // 4. Local courtyard point lights (e.g. warm stone lanterns illuminating snowdrifts & triggering local sparkles).
    let local_count = min(i32(u.texel_steps_preset.w + 0.5), 8);
    for (var i: i32 = 0; i < local_count; i = i + 1) {
        let pos_inv = u.local_light_pos_inv_range[i];
        let col_rng = u.local_light_color_range[i];
        let to_light = pos_inv.xyz - in.world_pos;
        let dist_sq = dot(to_light, to_light);
        let dist = sqrt(max(dist_sq, 1e-4));
        let range = max(col_rng.w, 0.1);
        if (dist < range) {
            let l_dir = to_light / dist;
            let norm_d = dist * pos_inv.w;
            let norm_d2 = norm_d * norm_d;
            let window = max(1.0 - norm_d2 * norm_d2, 0.0);
            let atten = (window * window) / (dist_sq + 0.35);
            let l_rad = col_rng.rgb * atten;
            direct += ggx_direct_brdf(n, v, l_dir, albedo, roughness, f0_scalar) * l_rad;

            let l_ndl = max(dot(n, l_dir), 0.0);
            if (surface_crystal_mask > 0.01 && l_ndl > 0.02) {
                let h_loc = normalize(l_dir + v);
                let g_loc = evaluate_glint_tier(
                    xz, n, t1, t2, h_loc,
                    glint_dens * 0.85,
                    vec2<f32>(0.8660, 0.5000),
                    190.0,
                    0.60,
                    43u + u32(i) * 13u,
                );
                glints += g_loc * l_rad * smoothstep(0.0, 0.2, l_ndl) * surface_crystal_mask * 0.65;
            }
        }
    }

    // 5. Indirect skylight + cool alpine cavity scatter + track-cavity ambient occlusion.
    let sky_t = clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
    let hemi = mix(u.hemi_ground_env.rgb, u.hemi_sky_int.rgb, sky_t) * u.hemi_sky_int.w;
    let ambient = u.ambient_color_int.rgb * u.ambient_color_int.w;
    let env_fill = mix(vec3<f32>(0.05, 0.07, 0.11), vec3<f32>(0.22, 0.36, 0.60), sky_t)
        * (0.36 * u.hemi_ground_env.w);
    // In fresh snow, multi-bounce ice scattering tints occluded track grooves toward cool glacial blue
    // rather than muddy grey!
    let ao_colored = mix(
        vec3<f32>(cavity_ao),
        pow(vec3<f32>(cavity_ao), vec3<f32>(1.38, 1.12, 0.78)),
        select(0.0, 0.75, preset == 0),
    );
    let indirect = albedo * (ambient + hemi + env_fill) * ao_colored;

    // Also modulate grazing direct diffuse inside deep ruts slightly so grooves hold rich relief.
    let direct_ao = mix(0.55 + 0.45 * cavity_ao, 1.0, sun_vis * 0.65);
    var color = direct * direct_ao + indirect + glints;

    // 6. Distance fog / atmospheric horizon haze.
    let fog_near = u.fog_color_near.w;
    let fog_far = u.fog_far_atmo.x;
    if (fog_far > fog_near && fog_far > 0.0) {
        let fog_t = smoothstep(fog_near, fog_far, view_dist);
        color = mix(color, u.fog_color_near.rgb, fog_t);
    } else if (u.fog_far_atmo.y > 0.5) {
        let sun_align = max(dot(-v, sun_dir), 0.0);
        let haze_base = mix(vec3<f32>(0.38, 0.54, 0.80), u.sun_color_hdr.rgb * 0.92, pow(sun_align, 5.0) * 0.52);
        let aerial_t = clamp((1.0 - exp(-view_dist * 0.0018)) * 0.55, 0.0, 0.55);
        color = mix(color, haze_base, aerial_t);
    }

    //@hook:    color = _relic_hook(color, in.world_pos);
    if (u.sun_color_hdr.w < 0.5) {
        color = color / (color + vec3<f32>(1.0));
    }
    return vec4<f32>(color, 1.0);
}
"#;
