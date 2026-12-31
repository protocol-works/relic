//! Portable `Features::empty()` WGSL shaders for World-Space SDF + Surface Radiance Cache
//! specular reflections and hybrid SSR fallback ([`super::sdf_reflections`]).
//!
//! All texture reads inside raymarching and conditional paths use explicit `textureLoad` or
//! `textureSampleLevel` so every shader validates cleanly across Metal (MSL), Vulkan (SPIR-V),
//! DirectX 12 (HLSL), and WebGPU (`wasm32-unknown-unknown` / Tint).

/// Shared uniform block and projection / octahedral normal / sky helpers for the SDF reflection
/// trace, spatial-temporal filter, and full-resolution Fresnel composite passes.
pub(super) const SDF_REFL_UNIFORMS_WGSL: &str = r#"
const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

struct SdfReflectionsUniforms {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    inv_view: mat4x4<f32>,
    reproject: mat4x4<f32>,
    viewport: vec4<f32>,
    half_viewport: vec4<f32>,
    vol_min: vec4<f32>,
    vol_max: vec4<f32>,
    vol_inv_span: vec4<f32>,
    params: vec4<f32>,
    params2: vec4<f32>,
    temporal: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color_gi: vec4<f32>,
    sky_up: vec4<f32>,
    sky_ground: vec4<f32>,
    lights_pos_range: array<vec4<f32>, 8>,
    lights_color: array<vec4<f32>, 8>,
};

@group(0) @binding(0) var<uniform> u: SdfReflectionsUniforms;

fn decode_oct_normal_01(e01: vec2<f32>) -> vec3<f32> {
    let e = e01 * 2.0 - vec2<f32>(1.0);
    var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    return normalize(n);
}

fn linear_dist(depth: f32) -> f32 {
    let denom = u.inv_proj[2].w * depth + u.inv_proj[3].w;
    let vz = (u.inv_proj[2].z * depth + u.inv_proj[3].z) / select(denom, 1e-6, abs(denom) < 1e-6);
    return -vz;
}

fn view_pos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    let vx = u.inv_proj[0].x * ndc_x + u.inv_proj[2].x * depth + u.inv_proj[3].x;
    let vy = u.inv_proj[1].y * ndc_y + u.inv_proj[2].y * depth + u.inv_proj[3].y;
    let vz = u.inv_proj[2].z * depth + u.inv_proj[3].z;
    let vw = max(u.inv_proj[2].w * depth + u.inv_proj[3].w, 1e-6);
    return vec3<f32>(vx, vy, vz) * (1.0 / vw);
}

fn project(p: vec3<f32>) -> vec3<f32> {
    let clip = u.proj * vec4<f32>(p, 1.0);
    let inv_w = 1.0 / max(clip.w, 1e-6);
    return vec3<f32>(clip.x * inv_w * 0.5 + 0.5, 0.5 - clip.y * inv_w * 0.5, clip.z * inv_w);
}

fn quad_subpixel(idx: u32) -> vec2<i32> {
    let q = (idx & 3u);
    let x = i32(((q & 1u) ^ ((q >> 1u) & 1u)));
    let y = i32((q & 1u));
    return vec2<i32>(x, y);
}

fn pow5(x: f32) -> f32 {
    let x2 = x * x;
    return x2 * x2 * x;
}

fn eval_sky_radiance(dir_ws: vec3<f32>) -> vec3<f32> {
    let up_t = clamp(dir_ws.y * 0.5 + 0.5, 0.0, 1.0);
    let horizon = mix(u.sky_ground.rgb, u.sky_up.rgb, 0.55) * 1.15;
    let hemi = select(
        mix(horizon, u.sky_ground.rgb, clamp(-dir_ws.y * 1.6, 0.0, 1.0)),
        mix(horizon, u.sky_up.rgb, clamp(dir_ws.y * 1.4, 0.0, 1.0)),
        dir_ws.y >= 0.0,
    );
    var sky = max(hemi, vec3<f32>(0.0));
    if u.sun_dir_intensity.w > 0.0 {
        let sdot = max(dot(dir_ws, u.sun_dir_intensity.xyz), 0.0);
        let sun_glow = pow(sdot, 24.0) * 0.16 + pow(sdot, 128.0) * 0.45;
        sky += u.sun_color_gi.rgb * (u.sun_dir_intensity.w * sun_glow);
    }
    let _ = up_t;
    return sky;
}
"#;

/// Half-resolution World-Space SDF sphere-tracing & Surface Radiance Cache shading pass.
pub(super) const SDF_REFL_TRACE_WGSL: &str = r#"
@group(0) @binding(2) var surface_nr_tex: texture_2d<f32>;
@group(0) @binding(3) var surface_f0_tex: texture_2d<f32>;
@group(0) @binding(4) var surface_depth_tex: texture_depth_2d;
@group(0) @binding(5) var sdf_tex: texture_3d<f32>;
@group(0) @binding(6) var albedo_tex: texture_3d<f32>;
@group(0) @binding(7) var radiance_tex: texture_3d<f32>;
@group(0) @binding(8) var tri_sampler: sampler;
@group(0) @binding(9) var ssr_refl_tex: texture_2d<f32>;

struct SdfReceiver {
    surface: vec4<f32>,
    depth: f32,
    valid: bool,
};

fn load_valid_sdf_receiver(px: vec2<i32>, max_roughness: f32) -> SdfReceiver {
    let invalid = SdfReceiver(vec4<f32>(0.0), 1.0, false);
    let depth = load_depth(px);
    if depth >= 0.99999 {
        return invalid;
    }
    let surface = textureLoad(surface_nr_tex, px, 0);
    if surface.a < 0.5 || surface.b >= max_roughness {
        return invalid;
    }
    let surface_f0 = textureLoad(surface_f0_tex, px, 0);
    if surface_f0.a <= 1e-3 {
        return invalid;
    }
    let s_depth = textureLoad(surface_depth_tex, px, 0);
    if abs(s_depth - depth) <= 1e-5 {
        return SdfReceiver(surface, depth, true);
    }
    let dist = linear_dist(depth);
    if abs(linear_dist(s_depth) - dist) <= 0.02 * dist + 0.005 {
        return SdfReceiver(surface, depth, true);
    }
    return invalid;
}

fn spatial_ign_2d(px: vec2<i32>) -> vec2<f32> {
    let p = vec2<f32>(px);
    let a = fract(52.9829189 * fract(0.06711056 * p.x + 0.00583715 * p.y));
    let b = fract(52.9829189 * fract(0.00583715 * (p.x + 17.0) + 0.06711056 * (p.y + 31.0)));
    return vec2<f32>(a, b);
}

fn build_onb_ws(n: vec3<f32>) -> mat3x3<f32> {
    let up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.z) > 0.9);
    let t1 = normalize(cross(up, n));
    let t2 = cross(n, t1);
    return mat3x3<f32>(t1, t2, n);
}

fn perturb_rough_normal(n_ws: vec3<f32>, roughness: f32, half_px: vec2<i32>) -> vec3<f32> {
    if roughness <= 0.06 {
        return n_ws;
    }
    let xi = spatial_ign_2d(half_px);
    // Gentle stationary spatial lobe jitter: 3D mip cone prefiltering + 5-tap spatial bilateral
    // reuse handle the bulk of cone integration while guaranteeing zero still-camera flicker.
    let spread = (roughness - 0.06) * roughness * 0.24;
    let r = sqrt(xi.x) * spread;
    let phi = TAU * xi.y;
    let onb = build_onb_ws(n_ws);
    return normalize(n_ws + onb[0] * (r * cos(phi)) + onb[1] * (r * sin(phi)));
}

fn intersect_volume_aabb(ro: vec3<f32>, rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
    let safe_rd = vec3<f32>(
        select(rd.x, select(-1e-6, 1e-6, rd.x >= 0.0), abs(rd.x) < 1e-6),
        select(rd.y, select(-1e-6, 1e-6, rd.y >= 0.0), abs(rd.y) < 1e-6),
        select(rd.z, select(-1e-6, 1e-6, rd.z >= 0.0), abs(rd.z) < 1e-6),
    );
    let inv_d = vec3<f32>(1.0) / safe_rd;
    let t0 = (bmin - ro) * inv_d;
    let t1 = (bmax - ro) * inv_d;
    let tsmaller = min(t0, t1);
    let tbigger = max(t0, t1);
    let t_enter = max(max(tsmaller.x, tsmaller.y), max(tsmaller.z, 0.0));
    let t_exit = min(tbigger.x, min(tbigger.y, tbigger.z));
    return vec2<f32>(t_enter, t_exit);
}

fn world_to_uvw(p_ws: vec3<f32>) -> vec3<f32> {
    return clamp((p_ws - u.vol_min.xyz) * u.vol_inv_span.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn sample_sdf_world(p_ws: vec3<f32>) -> f32 {
    let uvw = world_to_uvw(p_ws);
    return textureSampleLevel(sdf_tex, tri_sampler, uvw, 0.0).r;
}

fn eval_sdf_normal(p_ws: vec3<f32>, h: f32) -> vec3<f32> {
    let k0 = vec3<f32>( 1.0, -1.0, -1.0);
    let k1 = vec3<f32>(-1.0, -1.0,  1.0);
    let k2 = vec3<f32>(-1.0,  1.0, -1.0);
    let k3 = vec3<f32>( 1.0,  1.0,  1.0);
    let grad = k0 * sample_sdf_world(p_ws + k0 * h)
             + k1 * sample_sdf_world(p_ws + k1 * h)
             + k2 * sample_sdf_world(p_ws + k2 * h)
             + k3 * sample_sdf_world(p_ws + k3 * h);
    let len2 = dot(grad, grad);
    if len2 <= 1e-10 {
        return vec3<f32>(0.0, 1.0, 0.0);
    }
    return grad * inverseSqrt(len2);
}

fn trace_sdf_sun_shadow(p_ws: vec3<f32>, n_ws: vec3<f32>, sun_dir: vec3<f32>, max_vox: f32) -> f32 {
    var t = max_vox * 1.15;
    var vis = 1.0;
    let origin = p_ws + n_ws * (max_vox * 0.65);
    for (var i: i32 = 0; i < 5; i = i + 1) {
        let sp = origin + sun_dir * t;
        if any(sp < u.vol_min.xyz) || any(sp > u.vol_max.xyz) {
            break;
        }
        let d = sample_sdf_world(sp);
        if d <= 0.02 * max_vox {
            return 0.08;
        }
        vis = min(vis, clamp(4.5 * d / max(t, max_vox * 0.5), 0.08, 1.0));
        t += max(d, max_vox * 0.65);
    }
    return vis;
}

fn eval_sdf_ao(p_ws: vec3<f32>, n_ws: vec3<f32>, max_vox: f32) -> f32 {
    let s1 = max_vox * 0.9;
    let s2 = max_vox * 2.0;
    let d1 = max(sample_sdf_world(p_ws + n_ws * s1), 0.0);
    let d2 = max(sample_sdf_world(p_ws + n_ws * s2), 0.0);
    let occ = clamp((s1 - d1) / max(s1, 1e-3), 0.0, 1.0) * 0.55
            + clamp((s2 - d2) / max(s2, 1e-3), 0.0, 1.0) * 0.30;
    return clamp(1.0 - occ, 0.22, 1.0);
}

fn shade_sdf_hit(
    p_hit: vec3<f32>,
    d_hit: f32,
    r_ws: vec3<f32>,
    travel: f32,
    roughness: f32,
) -> vec3<f32> {
    let min_vox = u.vol_min.w;
    let max_vox = u.vol_max.w;
    let hit_n = eval_sdf_normal(p_hit, max(min_vox * 0.65, 0.025));
    let p_surf = p_hit - hit_n * clamp(d_hit, -max_vox * 0.5, max_vox * 0.5);
    let rough2 = roughness * roughness;
    let cone_width = travel * rough2 * 2.35 + min_vox;
    let cone_mip = clamp(log2(max(cone_width / max(min_vox, 1e-3), 1.0)), 0.0, u.vol_inv_span.w);

    let hit_uvw = world_to_uvw(p_surf - hit_n * (min_vox * 0.24));
    let alb_r = textureSampleLevel(albedo_tex, tri_sampler, hit_uvw, cone_mip);
    let rad_m = textureSampleLevel(radiance_tex, tri_sampler, hit_uvw, cone_mip);

    let albedo = clamp(alb_r.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let hit_rough = clamp(alb_r.a, 0.04, 1.0);
    let emissive_and_bounce = max(rad_m.rgb, vec3<f32>(0.0));
    let hit_metal = clamp(rad_m.a, 0.0, 1.0);

    let ao = eval_sdf_ao(p_surf, hit_n, max_vox);
    let diffuse_albedo = albedo * (1.0 - hit_metal * 0.85);
    let f0_hit = mix(vec3<f32>(0.04), albedo, hit_metal);

    // Sky + ground hemisphere ambient irradiance at the SDF hit.
    let hemi_irr = mix(u.sky_ground.rgb, u.sky_up.rgb, clamp(hit_n.y * 0.5 + 0.5, 0.0, 1.0));
    var lit = emissive_and_bounce + diffuse_albedo * hemi_irr * ao;
    // Metallic surfaces also reflect ambient sky along their reflected bounce vector.
    if hit_metal > 0.02 {
        let r2 = reflect(r_ws, hit_n);
        lit += f0_hit * eval_sky_radiance(r2) * (ao * (1.0 - hit_rough * 0.55) * 0.65);
    }

    // Direct directional sun + soft SDF shadow + Blinn-Phong specular highlight on hit surface.
    let sun_i = u.sun_dir_intensity.w;
    if sun_i > 1e-4 {
        let sun_dir = u.sun_dir_intensity.xyz;
        let ndotl = max(dot(hit_n, sun_dir), 0.0);
        if ndotl > 1e-4 {
            let sun_vis = trace_sdf_sun_shadow(p_surf, hit_n, sun_dir, max_vox);
            let sun_rad = u.sun_color_gi.rgb * (sun_i * sun_vis);
            lit += diffuse_albedo * sun_rad * (ndotl * (1.0 / PI) * 2.4);
            let h_vec = normalize(sun_dir - r_ws);
            let spec_exp = mix(96.0, 6.0, clamp(hit_rough, 0.0, 1.0));
            let spec = pow(max(dot(hit_n, h_vec), 0.0), spec_exp) * ((spec_exp + 2.0) * 0.025);
            lit += f0_hit * sun_rad * (spec * ndotl);
        }
    }

    // Dynamic point & spot lights evaluated at the off-screen SDF hit.
    let n_lights = min(i32(u.temporal.w + 0.5), 8);
    for (var li: i32 = 0; li < n_lights; li = li + 1) {
        let lp = u.lights_pos_range[li];
        let lc = u.lights_color[li].rgb;
        let to_l = lp.xyz - p_surf;
        let d2 = dot(to_l, to_l);
        let range = max(lp.w, 0.1);
        if d2 < range * range && d2 > 1e-5 {
            let d = sqrt(d2);
            let l_dir = to_l * (1.0 / d);
            let ndotl = max(dot(hit_n, l_dir), 0.0);
            if ndotl > 1e-4 {
                let ratio = d / range;
                let window = max(1.0 - ratio * ratio * ratio * ratio, 0.0);
                let atten = (window * window) / (d2 + 0.35);
                lit += (diffuse_albedo + f0_hit * 0.35) * lc * (ndotl * atten);
            }
        }
    }

    // Optional multi-bounce diffuse boost from local surface cache irradiance.
    if u.sun_color_gi.w > 1e-3 {
        let bounce_probe_uvw = world_to_uvw(p_surf + hit_n * (max_vox * 1.4));
        let bounce_env = textureSampleLevel(
            radiance_tex,
            tri_sampler,
            bounce_probe_uvw,
            u.vol_inv_span.w,
        ).rgb;
        lit += diffuse_albedo * max(bounce_env, vec3<f32>(0.0)) * (u.sun_color_gi.w * ao * 0.45);
    }

    return clamp(lit, vec3<f32>(0.0), vec3<f32>(65000.0));
}

@fragment
fn fs_sdf_refl_trace(in: FsOut) -> @location(0) vec4<f32> {
    let half_max = max(vec2<i32>(u.half_viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    let full_max = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    let half_px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), half_max);
    let base_px = half_px * 2;
    let max_roughness = u.params.z;

    // Early-out pixels already fully resolved by high-confidence on-screen SSR.
    if u.params2.y > 0.5 {
        let ssr_sample = textureLoad(ssr_refl_tex, half_px, 0);
        if ssr_sample.a >= 0.985 {
            return vec4<f32>(0.0);
        }
    }

    let sub_seed = u32(half_px.x) ^ (u32(half_px.y) * 3u);
    var px = clamp(base_px + quad_subpixel(sub_seed), vec2<i32>(0), full_max);
    var rec = load_valid_sdf_receiver(px, max_roughness);
    if !rec.valid {
        for (var alt: u32 = 1u; alt < 4u; alt = alt + 1u) {
            let cand = clamp(base_px + quad_subpixel(sub_seed + alt), vec2<i32>(0), full_max);
            let cand_rec = load_valid_sdf_receiver(cand, max_roughness);
            if cand_rec.valid {
                px = cand;
                rec = cand_rec;
                break;
            }
        }
        if !rec.valid {
            return vec4<f32>(0.0);
        }
    }

    let roughness = rec.surface.b;
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
    let p_view = view_pos(uv, rec.depth);
    let n_view = decode_oct_normal_01(rec.surface.xy);
    let is_persp = u.proj[3][3] < 0.5;
    let v_view = select(vec3<f32>(0.0, 0.0, -1.0), normalize(p_view), is_persp);

    let p_ws = (u.inv_view * vec4<f32>(p_view, 1.0)).xyz;
    let n_ws = normalize((u.inv_view * vec4<f32>(n_view, 0.0)).xyz);
    let v_ws = normalize((u.inv_view * vec4<f32>(v_view, 0.0)).xyz);

    let h_ws = perturb_rough_normal(n_ws, roughness, half_px);
    var r_ws = reflect(v_ws, h_ws);
    if dot(n_ws, r_ws) <= 1e-3 {
        r_ws = reflect(v_ws, n_ws);
    }

    let min_vox = u.vol_min.w;
    let max_vox = u.vol_max.w;
    let max_dist = max(u.params.y, min_vox * 2.0);
    let sky_fb = max(u.params.w, 0.0);

    // Offset origin clear of the receiver's own voxelized SDF proxy shell.
    let start_offset = max_vox * 0.92 + min_vox * 0.35;
    let start_ws = p_ws + n_ws * (max_vox * 0.92) + r_ws * (min_vox * 0.35);
    let box_hit = intersect_volume_aabb(start_ws, r_ws, u.vol_min.xyz, u.vol_max.xyz);

    if box_hit.x < box_hit.y && box_hit.x < max_dist {
        var t = max(box_hit.x, 0.02);
        let t_end = min(box_hit.y, max_dist);
        let max_steps = clamp(i32(u.params2.x + 0.5), 4, 128);
        let rough2 = roughness * roughness;
        let min_step = max(min_vox * 0.22, 0.015);

        for (var step: i32 = 0; step < max_steps; step = step + 1) {
            if t > t_end {
                break;
            }
            let pos = start_ws + r_ws * t;
            let d = sample_sdf_world(pos);
            let cone_r = (t + start_offset) * rough2 * 0.25;
            let hit_eps = min_vox * 0.08 + cone_r * 0.06;
            if d <= hit_eps {
                let travel = t + start_offset;
                var rad = shade_sdf_hit(pos, d, r_ws, travel, roughness);
                let dist_fade = 1.0 - smoothstep(max_dist * 0.78, max_dist, travel);
                if sky_fb > 1e-4 {
                    let sky_rad = eval_sky_radiance(r_ws) * sky_fb;
                    rad = mix(sky_rad, rad, dist_fade);
                    return vec4<f32>(rad, max(dist_fade, clamp(sky_fb, 0.0, 1.0) * 0.85));
                }
                return vec4<f32>(rad * dist_fade, dist_fade);
            }
            t += max(d * 0.88, min_step);
        }
    }

    if sky_fb > 1e-4 {
        let sky_rad = eval_sky_radiance(r_ws) * sky_fb;
        return vec4<f32>(clamp(sky_rad, vec3<f32>(0.0), vec3<f32>(65000.0)), clamp(sky_fb, 0.0, 1.0) * 0.85);
    }
    return vec4<f32>(0.0);
}
"#;

/// Half-resolution bilateral roughness-aware spatial filter + YCoCg variance-clamped temporal
/// reprojection pass.
pub(super) const SDF_REFL_FILTER_WGSL: &str = r#"
@group(0) @binding(2) var trace_tex: texture_2d<f32>;
@group(0) @binding(3) var surface_nr_tex: texture_2d<f32>;
@group(0) @binding(4) var surface_f0_tex: texture_2d<f32>;
@group(0) @binding(5) var surface_depth_tex: texture_depth_2d;
@group(0) @binding(6) var history_tex: texture_2d<f32>;
@group(0) @binding(7) var tri_sampler: sampler;
@group(0) @binding(8) var velocity_tex: texture_2d<f32>;
@group(0) @binding(9) var motion_depth_tex: texture_depth_2d;

fn rgb_to_ycocg(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        0.25 * c.r + 0.5 * c.g + 0.25 * c.b,
        0.5 * c.r - 0.5 * c.b,
        -0.25 * c.r + 0.5 * c.g - 0.25 * c.b,
    );
}

fn ycocg_to_rgb(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

fn clip_to_box(lo: vec3<f32>, hi: vec3<f32>, history: vec3<f32>) -> vec3<f32> {
    let center = 0.5 * (hi + lo);
    let extent = max(0.5 * (hi - lo), vec3<f32>(1e-3 + 1e-2 * max(center.x, 0.0)));
    let offset = history - center;
    let units = abs(offset / extent);
    return center + offset / max(max(units.x, max(units.y, units.z)), 1.0);
}

@fragment
fn fs_sdf_refl_filter(in: FsOut) -> @location(0) vec4<f32> {
    let half_max = max(vec2<i32>(u.half_viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    let full_max = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    let half_px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), half_max);
    let base_px = half_px * 2;
    let max_roughness = u.params.z;

    let sub_seed = u32(half_px.x) ^ (u32(half_px.y) * 3u);
    var px = clamp(base_px + quad_subpixel(sub_seed), vec2<i32>(0), full_max);
    var depth = load_depth(px);
    var surface = textureLoad(surface_nr_tex, px, 0);
    var valid = depth < 0.99999 && surface.a >= 0.5 && surface.b < max_roughness;
    if !valid {
        for (var alt: u32 = 1u; alt < 4u; alt = alt + 1u) {
            let cand = clamp(base_px + quad_subpixel(sub_seed + alt), vec2<i32>(0), full_max);
            let cd = load_depth(cand);
            let cs = textureLoad(surface_nr_tex, cand, 0);
            if cd < 0.99999 && cs.a >= 0.5 && cs.b < max_roughness {
                px = cand;
                depth = cd;
                surface = cs;
                valid = true;
                break;
            }
        }
        if !valid {
            return vec4<f32>(0.0);
        }
    }
    if textureLoad(surface_f0_tex, px, 0).a <= 1e-3 {
        return vec4<f32>(0.0);
    }
    let s_depth = textureLoad(surface_depth_tex, px, 0);
    let dist = linear_dist(depth);
    if abs(s_depth - depth) > 1e-5 && abs(linear_dist(s_depth) - dist) > 0.02 * dist + 0.005 {
        return vec4<f32>(0.0);
    }

    let roughness = surface.b;
    let n = decode_oct_normal_01(surface.xy);
    let neighbor_w = mix(0.06, 0.72, smoothstep(0.03, 0.35, roughness));
    let depth_scale = 1.0 / max(0.08 * dist + 0.02, 1e-3);
    let diag = (((u32(half_px.x) + u32(half_px.y)) & 1u) != 0u);

    var sum_rgb = vec3<f32>(0.0);
    var sum_conf = 0.0;
    var sum_w = 0.0;
    var lo = vec3<f32>(1e20);
    var hi = vec3<f32>(-1e20);
    var conf_lo = 1.0;
    var conf_hi = 0.0;

    for (var k: i32 = 0; k < 5; k = k + 1) {
        var off = vec2<i32>(0, 0);
        if k == 1 {
            off = select(vec2<i32>(1, 0), vec2<i32>(1, 1), diag);
        } else if k == 2 {
            off = select(vec2<i32>(-1, 0), vec2<i32>(-1, 1), diag);
        } else if k == 3 {
            off = select(vec2<i32>(0, 1), vec2<i32>(1, -1), diag);
        } else if k == 4 {
            off = select(vec2<i32>(0, -1), vec2<i32>(-1, -1), diag);
        }
        let tap_h = clamp(half_px + off, vec2<i32>(0), half_max);
        let sample_t = textureLoad(trace_tex, tap_h, 0);
        let y = rgb_to_ycocg(sample_t.rgb);
        lo = min(lo, y);
        hi = max(hi, y);
        conf_lo = min(conf_lo, sample_t.a);
        conf_hi = max(conf_hi, sample_t.a);

        var w = select(neighbor_w, 1.0, k == 0);
        if k > 0 {
            let rep_px = clamp(tap_h * 2, vec2<i32>(0), full_max);
            let tap_s = textureLoad(surface_nr_tex, rep_px, 0);
            if tap_s.a >= 0.5 {
                let tap_n = decode_oct_normal_01(tap_s.xy);
                let ndot = max(dot(n, tap_n), 0.0);
                let ndot4 = (ndot * ndot) * (ndot * ndot);
                let tap_dist = linear_dist(load_depth(rep_px));
                let dw = max(0.0, 1.0 - abs(tap_dist - dist) * depth_scale);
                w *= (ndot4 * ndot4) * dw;
            } else {
                w = 0.0;
            }
        }
        sum_rgb += sample_t.rgb * w;
        sum_conf += sample_t.a * w;
        sum_w += w;
    }

    var curr_rgb = vec3<f32>(0.0);
    var curr_conf = 0.0;
    if sum_w > 1e-5 {
        curr_rgb = sum_rgb / sum_w;
        curr_conf = clamp(sum_conf / sum_w, 0.0, 1.0);
    }

    var final_rgb = curr_rgb;
    var final_conf = curr_conf;

    if u.temporal.y > 0.5 && u.temporal.x > 0.0 {
        let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
        let half_uv = (vec2<f32>(half_px) + vec2<f32>(0.5)) * u.half_viewport.zw;
        let ndc_xy = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
        let surf_h = u.reproject * vec4<f32>(ndc_xy, depth, 1.0);
        var prev_uv = vec2<f32>(-1.0);
        if surf_h.w > 1e-6 {
            let s_ndc = surf_h.xy / surf_h.w;
            prev_uv = vec2<f32>(s_ndc.x * 0.5 + 0.5, 0.5 - s_ndc.y * 0.5);
        }
        if u.temporal.z > 0.5 {
            let m_depth = textureLoad(motion_depth_tex, px, 0);
            if m_depth < 1.0 && abs(m_depth - depth) <= 0.02 * max(1.0 - depth, 1e-4) + 1e-5 {
                prev_uv = uv - textureLoad(velocity_tex, px, 0).xy;
            }
        }
        let hist_uv = half_uv + (prev_uv - uv);
        if all(prev_uv >= vec2<f32>(0.0)) && all(prev_uv <= vec2<f32>(1.0)) {
            let hist = textureSampleLevel(history_tex, tri_sampler, clamp(hist_uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);
            let clipped = clip_to_box(
                lo,
                hi,
                rgb_to_ycocg(clamp(hist.rgb, vec3<f32>(0.0), vec3<f32>(65000.0))),
            );
            let hist_rgb = clamp(ycocg_to_rgb(clipped), vec3<f32>(0.0), vec3<f32>(65000.0));
            let hist_conf = clamp(hist.a, max(conf_lo - 0.1, 0.0), min(conf_hi + 0.1, 1.0));
            let motion_px = length((uv - prev_uv) * u.viewport.xy);
            let atten = 1.0 - 0.5 * clamp(motion_px / 18.0, 0.0, 1.0);
            let blend = clamp(u.temporal.x * atten, 0.0, 0.90);
            final_rgb = mix(curr_rgb, hist_rgb, blend);
            final_conf = mix(curr_conf, hist_conf, blend);
        }
    }

    return vec4<f32>(final_rgb, final_conf);
}
"#;

/// Full-resolution normal-steered bilateral Fresnel composite blending World-Space SDF reflections
/// seamlessly into the residual `(1.0 - ssr_confidence)` reflection budget.
pub(super) const SDF_REFL_COMPOSITE_WGSL: &str = r#"
@group(0) @binding(2) var color_tex: texture_2d<f32>;
@group(0) @binding(3) var pre_ssr_color_tex: texture_2d<f32>;
@group(0) @binding(4) var sdf_refl_half_tex: texture_2d<f32>;
@group(0) @binding(5) var surface_nr_tex: texture_2d<f32>;
@group(0) @binding(6) var surface_f0_tex: texture_2d<f32>;
@group(0) @binding(7) var surface_depth_tex: texture_depth_2d;
@group(0) @binding(8) var ssr_trace_hit_tex: texture_2d<f32>;
@group(0) @binding(9) var ssr_refl_half_tex: texture_2d<f32>;
@group(0) @binding(10) var tri_sampler: sampler;

fn eval_ssr_confidence(
    px: vec2<i32>,
    full_max: vec2<i32>,
    half_max: vec2<i32>,
    uv: vec2<f32>,
    depth: f32,
    n: vec3<f32>,
    roughness: f32,
) -> f32 {
    if u.params2.y < 0.5 {
        return 0.0;
    }
    let ssr_max_rough = max(u.params2.z, 1e-3);
    if roughness >= ssr_max_rough {
        return 0.0;
    }
    let ssr_rough_fade = 1.0 - smoothstep(ssr_max_rough * 0.6, ssr_max_rough, roughness);
    var ray_conf = 0.0;

    if roughness > 0.03 {
        let pos = (vec2<f32>(px) + vec2<f32>(0.5)) * 0.5 - vec2<f32>(0.5);
        let base_h = vec2<i32>(floor(pos));
        let f = pos - floor(pos);
        var b_conf = 0.0;
        var b_w = 0.0;
        let depth_scale = 1.0 / max(0.06 * (1.0 - depth) + 1e-4, 1e-4);
        for (var j: i32 = 0; j <= 1; j = j + 1) {
            for (var i: i32 = 0; i <= 1; i = i + 1) {
                let tap_h = clamp(base_h + vec2<i32>(i, j), vec2<i32>(0), half_max);
                let bil = select(1.0 - f.x, f.x, i == 1) * select(1.0 - f.y, f.y, j == 1);
                let sample_refl = textureLoad(ssr_refl_half_tex, tap_h, 0);
                let rep_px = clamp(tap_h * 2, vec2<i32>(0), full_max);
                let tap_s = textureLoad(surface_nr_tex, rep_px, 0);
                var w = bil;
                if tap_s.a >= 0.5 {
                    let tap_n = decode_oct_normal_01(tap_s.xy);
                    let ndot = max(dot(n, tap_n), 0.0);
                    let ndot2 = ndot * ndot;
                    let dw = max(0.0, 1.0 - abs(load_depth(rep_px) - depth) * depth_scale);
                    w *= (ndot2 * ndot2) * dw;
                } else {
                    w *= 0.02;
                }
                b_conf += sample_refl.a * w;
                b_w += w;
            }
        }
        if b_w > 1e-4 {
            ray_conf = b_conf / b_w;
        } else {
            ray_conf = textureSampleLevel(ssr_refl_half_tex, tri_sampler, uv, 0.0).a;
        }
    }

    let mirror_blend = 1.0 - smoothstep(0.03, 0.075, roughness);
    if mirror_blend > 0.0 {
        let base_h = clamp((px - vec2<i32>(1)) / 2, vec2<i32>(0), half_max);
        var best_hit_w = 0.0;
        for (var qy: i32 = 0; qy <= 1; qy = qy + 1) {
            for (var qx: i32 = 0; qx <= 1; qx = qx + 1) {
                let h = textureLoad(
                    ssr_trace_hit_tex,
                    clamp(base_h + vec2<i32>(qx, qy), vec2<i32>(0), half_max),
                    0,
                );
                if h.w > best_hit_w {
                    best_hit_w = h.w;
                }
            }
        }
        if best_hit_w > 1e-4 {
            ray_conf = mix(ray_conf, best_hit_w, mirror_blend);
        } else if roughness <= 0.03 {
            ray_conf = 0.0;
        }
    }

    return clamp(ray_conf * ssr_rough_fade, 0.0, 1.0);
}

@fragment
fn fs_sdf_refl_composite(in: FsOut) -> @location(0) vec4<f32> {
    let full_max = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    let px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), full_max);
    let color = textureLoad(color_tex, px, 0);
    let out_base = vec4<f32>(clamp(color.rgb, vec3<f32>(0.0), vec3<f32>(65000.0)), color.a);

    let depth = load_depth(px);
    if depth >= 0.99999 {
        return out_base;
    }
    let surface = textureLoad(surface_nr_tex, px, 0);
    let roughness = surface.b;
    let max_roughness = u.params.z;
    if surface.a < 0.5 || roughness >= max_roughness {
        return out_base;
    }
    let surface_f0 = textureLoad(surface_f0_tex, px, 0);
    let receiver_mask = surface_f0.a;
    if receiver_mask <= 1e-3 {
        return out_base;
    }
    let dist = linear_dist(depth);
    let s_depth = textureLoad(surface_depth_tex, px, 0);
    if abs(s_depth - depth) > 1e-5 && abs(linear_dist(s_depth) - dist) > 0.02 * dist + 0.005 {
        return out_base;
    }

    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
    let p_view = view_pos(uv, depth);
    let n = decode_oct_normal_01(surface.xy);
    let is_persp = u.proj[3][3] < 0.5;
    let v = select(vec3<f32>(0.0, 0.0, -1.0), normalize(p_view), is_persp);
    let half_max = max(vec2<i32>(u.half_viewport.xy) - vec2<i32>(1), vec2<i32>(0));

    let ssr_conf = eval_ssr_confidence(px, full_max, half_max, uv, depth, n, roughness);
    let sdf_share = clamp(1.0 - ssr_conf, 0.0, 1.0);
    if sdf_share <= 1e-3 {
        return out_base;
    }

    // Full-res normal + depth bilateral upsample of half-res filtered SDF reflection.
    let pos = (vec2<f32>(px) + vec2<f32>(0.5)) * 0.5 - vec2<f32>(0.5);
    let base_h = vec2<i32>(floor(pos));
    let f = pos - floor(pos);
    var b_rgb = vec3<f32>(0.0);
    var b_conf = 0.0;
    var b_w = 0.0;
    let depth_scale = 1.0 / max(0.06 * (1.0 - depth) + 1e-4, 1e-4);
    for (var j: i32 = 0; j <= 1; j = j + 1) {
        for (var i: i32 = 0; i <= 1; i = i + 1) {
            let tap_h = clamp(base_h + vec2<i32>(i, j), vec2<i32>(0), half_max);
            let bil = select(1.0 - f.x, f.x, i == 1) * select(1.0 - f.y, f.y, j == 1);
            let sample_refl = textureLoad(sdf_refl_half_tex, tap_h, 0);
            let rep_px = clamp(tap_h * 2, vec2<i32>(0), full_max);
            let tap_s = textureLoad(surface_nr_tex, rep_px, 0);
            var w = bil;
            if tap_s.a >= 0.5 {
                let tap_n = decode_oct_normal_01(tap_s.xy);
                let ndot = max(dot(n, tap_n), 0.0);
                let ndot2 = ndot * ndot;
                let dw = max(0.0, 1.0 - abs(load_depth(rep_px) - depth) * depth_scale);
                w *= (ndot2 * ndot2) * dw;
            } else {
                w *= 0.02;
            }
            b_rgb += sample_refl.rgb * w;
            b_conf += sample_refl.a * w;
            b_w += w;
        }
    }

    var reflected = vec3<f32>(0.0);
    var sdf_conf = 0.0;
    if b_w > 1e-4 {
        reflected = b_rgb / b_w;
        sdf_conf = b_conf / b_w;
    } else {
        let fb = textureSampleLevel(sdf_refl_half_tex, tri_sampler, uv, 0.0);
        reflected = fb.rgb;
        sdf_conf = fb.a;
    }

    let rough_ratio = clamp(roughness / max(max_roughness, 1e-3), 0.0, 1.0);
    let rough_fade = (1.0 - smoothstep(max_roughness * 0.48, max_roughness, roughness))
        * mix(1.0, 0.44, rough_ratio * rough_ratio);
    let confidence = clamp(sdf_conf * rough_fade * sdf_share, 0.0, 1.0);
    if confidence <= 1e-4 {
        return out_base;
    }

//@hook:    let p_ws = (u.inv_view * vec4<f32>(p_view, 1.0)).xyz;
//@hook:    reflected = _relic_hook(reflected, p_ws);

    let f0 = surface_f0.rgb;
    let ndv = clamp(dot(n, -v), 0.0, 1.0);
    let fresnel = f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * pow5(1.0 - ndv);
    let weight = confidence * max(u.params.x, 0.0) * receiver_mask;
    let k_s = clamp(fresnel * weight, vec3<f32>(0.0), vec3<f32>(1.0));

    let pre_ssr = clamp(textureLoad(pre_ssr_color_tex, px, 0).rgb, vec3<f32>(0.0), vec3<f32>(65000.0));
    let base_lum = dot(pre_ssr, vec3<f32>(0.2126, 0.7152, 0.0722));
    let direct_shield = clamp((base_lum - 1.0) * 0.5, 0.0, 1.0);
    let metallic_est = clamp((max(f0.r, max(f0.g, f0.b)) - 0.04) / 0.96, 0.0, 1.0);
    let replace_k = k_s * mix(0.25, 1.0, metallic_est) * (1.0 - direct_shield);
    let attenuated = max(out_base.rgb - pre_ssr * replace_k, vec3<f32>(0.0));
    return vec4<f32>(attenuated + reflected * k_s, out_base.a);
}
"#;
