//! Fullscreen light-space spectral caustic receiver composite shader (`fs_caustics_composite`) and
//! downlevel non-compute analytical 3-band Cauchy fallback shader (`fs_caustics_fallback`) for
//! [`super::SpectralCausticsPass`].
//!
//! Portable across `wgpu::Features::empty()` and `wgpu::Limits::downlevel_defaults()`, with zero
//! `STORAGE_BINDING` on HDR targets, zero `textureLoad` inside `select()`, and full
//! [`crate::ColorHook`] weaving (`//@hook:` / `//@nohook`).

use super::compute_wgsl::CAUSTICS_HEADER_WGSL;

/// Shared receiver depth/normal reconstruction, CSM shadow evaluation, albedo deconvolution, and
/// downstream below-refractor gating helpers.
const CAUSTICS_COMPOSITE_COMMON_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> u: CausticUniforms;
@group(0) @binding(1) var scene_depth: texture_depth_2d;
@group(0) @binding(2) var opaque_color_tex: texture_2d<f32>;
@group(0) @binding(3) var caustic_map: texture_2d<f32>;
@group(0) @binding(4) var lin_sampler: sampler;
@group(0) @binding(5) var shadow_atlas: texture_depth_2d;
@group(0) @binding(6) var shadow_sampler: sampler_comparison;

struct FsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_caustics_composite(@builtin(vertex_index) vi: u32) -> FsOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var out: FsOut;
    out.position = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

fn clamp_px(px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(px, vec2<i32>(0), max_px);
}

fn px_to_uv(px: vec2<i32>) -> vec2<f32> {
    return (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
}

fn reconstruct_world_pos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let wp = u.inv_view_proj * ndc;
    let inv_w = 1.0 / select(wp.w, 1e-6, abs(wp.w) < 1e-6);
    return wp.xyz * inv_w;
}

fn reconstruct_normal(px: vec2<i32>, world_pos: vec3<f32>, view_dir: vec3<f32>) -> vec3<f32> {
    let px_l = clamp_px(px + vec2<i32>(-1, 0));
    let px_r = clamp_px(px + vec2<i32>(1, 0));
    let px_u = clamp_px(px + vec2<i32>(0, -1));
    let px_d = clamp_px(px + vec2<i32>(0, 1));

    let d_l = textureLoad(scene_depth, px_l, 0);
    let d_r = textureLoad(scene_depth, px_r, 0);
    let d_u = textureLoad(scene_depth, px_u, 0);
    let d_d = textureLoad(scene_depth, px_d, 0);

    var dp_dx = vec3<f32>(0.0);
    var sum_wx = 0.0;
    if d_l < 0.99999 && px_l.x != px.x {
        let t_l = world_pos - reconstruct_world_pos(px_to_uv(px_l), d_l);
        let l2 = dot(t_l, t_l);
        let wl = 1.0 / (1e-6 + l2 * l2 * 25000.0);
        dp_dx += t_l * wl;
        sum_wx += wl;
    }
    if d_r < 0.99999 && px_r.x != px.x {
        let t_r = reconstruct_world_pos(px_to_uv(px_r), d_r) - world_pos;
        let l2 = dot(t_r, t_r);
        let wr = 1.0 / (1e-6 + l2 * l2 * 25000.0);
        dp_dx += t_r * wr;
        sum_wx += wr;
    }

    var dp_dy = vec3<f32>(0.0);
    var sum_wy = 0.0;
    if d_u < 0.99999 && px_u.y != px.y {
        let t_u = world_pos - reconstruct_world_pos(px_to_uv(px_u), d_u);
        let l2 = dot(t_u, t_u);
        let wu = 1.0 / (1e-6 + l2 * l2 * 25000.0);
        dp_dy += t_u * wu;
        sum_wy += wu;
    }
    if d_d < 0.99999 && px_d.y != px.y {
        let t_d = reconstruct_world_pos(px_to_uv(px_d), d_d) - world_pos;
        let l2 = dot(t_d, t_d);
        let wd = 1.0 / (1e-6 + l2 * l2 * 25000.0);
        dp_dy += t_d * wd;
        sum_wy += wd;
    }

    var normal = view_dir;
    if sum_wx > 0.0 && sum_wy > 0.0 {
        let raw_n = cross(dp_dy / sum_wy, dp_dx / sum_wx);
        let n_len2 = dot(raw_n, raw_n);
        if n_len2 > 1e-14 {
            normal = raw_n * inverseSqrt(n_len2);
            if dot(normal, view_dir) < 0.0 {
                normal = -normal;
            }
        }
    }
    return normal;
}

fn project_light_uv(p: vec3<f32>) -> vec2<f32> {
    let clip = u.light_view_proj * vec4<f32>(p, 1.0);
    return vec2<f32>(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5);
}

fn sample_csm_slot(slot: CausticShadowSlot, world_pos: vec3<f32>, normal: vec3<f32>) -> vec2<f32> {
    let clip = slot.light_view_proj * vec4<f32>(world_pos + normal * 0.035, 1.0);
    if abs(clip.w) < 1e-6 {
        return vec2<f32>(1.0, 0.0);
    }
    let ndc = clip.xyz / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let depth = ndc.z - slot.atlas_rect_bias.w - 0.0005;
    let inside = uv.x >= 0.004 && uv.x <= 0.996 && uv.y >= 0.004 && uv.y <= 0.996 && depth >= 0.0 && depth <= 1.0;
    let atlas_uv = slot.atlas_rect_bias.xy + clamp(uv, vec2<f32>(0.004), vec2<f32>(0.996)) * slot.atlas_rect_bias.z;
    // Hardware linear comparison sampler already performs 2x2 bilinear PCF in 1 fetch.
    let pcf = textureSampleCompareLevel(shadow_atlas, shadow_sampler, atlas_uv, depth);
    return vec2<f32>(pcf, select(0.0, 1.0, inside));
}

fn evaluate_csm_visibility(world_pos: vec3<f32>, normal: vec3<f32>) -> f32 {
    let count = min(u.counts.z, 4u);
    if count == 0u {
        return 1.0;
    }
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let res = sample_csm_slot(u.shadows[i], world_pos, normal);
        if res.y > 0.5 {
            return res.x;
        }
    }
    return 1.0;
}

// Deconvolves diffuse receiver reflectance from the forward-shaded opaque scene buffer so caustics
// pick up underlying marble veining, travertine hue, and tile mortar while retaining crisp white
// spectral chromatic fringes even on dark/saturated floors.
fn estimate_caustic_albedo(opaque_rgb: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    let safe = max(opaque_rgb, vec3<f32>(0.0));
    let hemi_t = clamp(normal.y * 0.5 + 0.5, 0.0, 1.0);
    let e_amb = mix(u.sky_ground_exp.rgb, u.sky_up_shadow.rgb, hemi_t);
    let c_sun = max(u.sun_radiance_disp.rgb, vec3<f32>(0.15));
    let ndotl = max(dot(normal, normalize(u.sun_dir_intensity.xyz)), 0.0);
    let denom = max(e_amb + c_sun * (ndotl * 0.85 + 0.12), vec3<f32>(0.08));
    let raw_albedo = clamp(safe / denom, vec3<f32>(0.12), vec3<f32>(0.94));
    // Blend 22% toward neutral white so spectral R/G/B dispersion fringes stay unmistakably vivid
    // even across dark slate or emerald pool tile.
    return mix(raw_albedo, vec3<f32>(0.86), 0.22);
}

struct ReceiverGate {
    glass_gate: f32,
    water_gate: f32,
    glass_penumbra: f32,
};

// Verifies that `world_pos` lies strictly downstream / below at least one active refractive emitter
// (so dry pool coping stones, columns above water, and shelves above glass spheres get zero bleed)
// and computes the geometric refractive-shadow penumbra cast by solid glass spheres/lenses/prisms.
fn evaluate_receiver_gate(world_pos: vec3<f32>, sun_dir: vec3<f32>) -> ReceiverGate {
    let em_count = min(u.counts.x, 16u);
    var glass_gate = 0.0;
    var water_gate = 0.0;
    var glass_penumbra = 0.0;

    for (var i: u32 = 0u; i < em_count; i = i + 1u) {
        let em = u.emitters[i];
        let c = em.pos_kind.xyz;
        let kind = em.pos_kind.w;

        if kind > 2.5 {
            // Water surface: receiver must sit strictly below the water plane (`depth_below > 0`).
            let ax = em.axis_x.xyz;
            let ay = em.axis_y.xyz;
            let az = em.axis_z.xyz;
            let hx = em.axis_x.w;
            let hz = em.axis_z.w;
            let depth_below = dot(c - world_pos, ay);
            if depth_below > 0.01 {
                let sun_elev = max(dot(sun_dir, ay), 0.16);
                let p_surf = world_pos + sun_dir * (depth_below / sun_elev);
                let rel = p_surf - c;
                let spread = depth_below * 0.85 + 0.20;
                let over_x = max(abs(dot(rel, ax)) - (hx + spread), 0.0);
                let over_z = max(abs(dot(rel, az)) - (hz + spread), 0.0);
                let w = smoothstep(0.01, 0.08, depth_below)
                    * (1.0 - smoothstep(0.0, 0.45, max(over_x, over_z)));
                water_gate = max(water_gate, w);
            }
        } else {
            // Solid glass sphere, biconvex lens, or triangular prism.
            let r_bound = max(em.extra.x, 0.02);
            let along_sun = dot(c - world_pos, sun_dir);
            // Reject surfaces upstream of the glass entry face or above its upper hemisphere.
            if along_sun > 0.015 && world_pos.y < c.y + r_bound * 0.32 {
                let perp_vec = (world_pos - c) + sun_dir * along_sun;
                let perp_dist = length(perp_vec);
                // Refracted prism/sphere beams can deflect up to ~62 deg off the sun shadow axis.
                let max_cone = r_bound * 1.35 + along_sun * 1.95 + 0.25;
                if perp_dist < max_cone {
                    let g = smoothstep(0.015, 0.08, along_sun)
                        * (1.0 - smoothstep(max_cone * 0.78, max_cone, perp_dist));
                    glass_gate = max(glass_gate, g);
                }

                // Soft geometric sun-shadow silhouette where the glass body intercepts direct sun
                // before concentrating it into the focal caustic.
                var r_shadow = r_bound;
                if kind > 1.5 {
                    r_shadow = r_bound * 0.76;
                }
                if perp_dist < r_shadow * 1.12 {
                    let pen = (1.0 - smoothstep(r_shadow * 0.68, r_shadow * 1.08, perp_dist))
                        * smoothstep(0.015, 0.08, along_sun)
                        * (1.0 - smoothstep(r_bound * 8.0, r_bound * 18.0, along_sun));
                    glass_penumbra = max(glass_penumbra, pen * em.extra.y);
                }
            }
        }
    }

    return ReceiverGate(glass_gate, water_gate, clamp(glass_penumbra, 0.0, 0.88));
}
"#;

/// Fullscreen receiver composite WGSL sampling the photon-splatted `Rgba16Float` `caustic_map`.
pub(super) fn build_composite_wgsl() -> String {
    format!(
        "{CAUSTICS_HEADER_WGSL}\n{CAUSTICS_COMPOSITE_COMMON_WGSL}\n{}",
        r#"
fn sample_caustic_map_filtered(uv: vec2<f32>) -> vec4<f32> {
    let off = vec2<f32>(0.35, -0.35) * u.grid_params.w;
    let c0 = textureSampleLevel(caustic_map, lin_sampler, uv - off, 0.0);
    let c1 = textureSampleLevel(caustic_map, lin_sampler, uv + off, 0.0);
    return (c0 + c1) * 0.5;
}

@fragment
fn fs_caustics_composite(in: FsOut) -> @location(0) vec4<f32> {
    let px = clamp_px(vec2<i32>(in.position.xy));
    let d_c = textureLoad(scene_depth, px, 0);
    let uv = px_to_uv(px);
    let world_pos = reconstruct_world_pos(uv, d_c);
    // Evaluate quad derivatives in uniform control flow (1 depth load per pixel instead of 5).
    let raw_n = cross(dpdy(world_pos), dpdx(world_pos));

    let intensity = u.sun_dir_intensity.w;
    if intensity <= 1e-5 || u.counts.x == 0u || d_c >= 0.99999 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let sun_dir = normalize(u.sun_dir_intensity.xyz);
    let gate = evaluate_receiver_gate(world_pos, sun_dir);
    let total_gate = max(gate.glass_gate, gate.water_gate);
    if total_gate <= 1e-4 && gate.glass_penumbra <= 1e-4 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let light_uv = project_light_uv(world_pos);
    let edge = min(min(light_uv.x, 1.0 - light_uv.x), min(light_uv.y, 1.0 - light_uv.y));
    if edge <= 0.002 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let domain_fade = smoothstep(0.002, 0.045, edge);

    let to_cam = u.camera_pos_time.xyz - world_pos;
    let view_dir = normalize(select(vec3<f32>(0.0, 0.0, 1.0), to_cam, dot(to_cam, to_cam) > 1e-10));
    let n_len2 = dot(raw_n, raw_n);
    var normal = select(view_dir, raw_n * inverseSqrt(max(n_len2, 1e-14)), n_len2 > 1e-14);
    if dot(normal, view_dir) < 0.0 {
        normal = -normal;
    }

    // Allow upward floors AND vertical submerged walls / plinth sides while rejecting undersides.
    let facing = smoothstep(-0.45, 0.15, max(dot(normal, sun_dir), normal.y * 0.85));
    if facing <= 1e-4 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let csm_vis = evaluate_csm_visibility(world_pos, normal);
    if csm_vis <= 1e-4 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let splat = max(sample_caustic_map_filtered(light_uv), vec4<f32>(0.0));

    // `splat.a` accumulates the tight pointwise upper envelope `max(R, G, B) * max(kr, kg, kb)`
    // exclusively for solid glass photons (`0` for water photons). Clamping dry receivers by
    // `splat.a` preserves 100% of dispersed R/G/B glass caustics while blocking submerged water
    // caustics that share orthographic `light_uv` from bleeding onto elevated benches/pedestals.
    let raw_flux = mix(min(splat.rgb, vec3<f32>(splat.a * 1.04)), splat.rgb, gate.water_gate);
    let eff_glass_gate = gate.glass_gate * smoothstep(0.002, 0.035, splat.a);
    let eff_total_gate = max(eff_glass_gate, gate.water_gate);

    // For water caustics, flat/divergent wave troughs were already culled during photon compaction
    // while converging Jacobian wave crests (`J > 1.12`) carry pure concentrated spectral flux.
    let water_only = gate.water_gate * (1.0 - eff_glass_gate * 0.85);
    let water_focused = raw_flux * (1.0 + 0.65 * water_only);

    let opaque_rgb = textureLoad(opaque_color_tex, px, 0).rgb;
    let albedo = estimate_caustic_albedo(opaque_rgb, normal);
    let sun_rad = u.sun_radiance_disp.rgb;

    let mask = eff_total_gate * domain_fade * facing * csm_vis;
    let caustic_radiance = water_focused * sun_rad * albedo * (intensity * mask);

    // Multiplicative penumbra dimming under solid glass spheres/prisms + subtle water wave troughs.
    let mean_flux = dot(raw_flux, vec3<f32>(0.333333));
    let water_trough_dim = water_only * clamp(0.65 - mean_flux * 0.55, 0.0, 0.34)
        * clamp(intensity * 0.5, 0.0, 1.0);
    let penumbra_dim = clamp(
        (gate.glass_penumbra * 0.82 + water_trough_dim) * domain_fade * csm_vis,
        0.0,
        0.86,
    );
    let penumbra_mul = 1.0 - penumbra_dim;

    if dot(caustic_radiance, vec3<f32>(1.0)) <= 1e-6 && penumbra_dim <= 1e-5 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    //@hook:    var out_rgb = _relic_hook(caustic_radiance, world_pos);
    var out_rgb = caustic_radiance; //@nohook
    if u.sky_ground_exp.w < 0.0 {
        let exp_c = max(out_rgb, vec3<f32>(0.0)) * max(-u.sky_ground_exp.w, 0.01);
        out_rgb = exp_c / (vec3<f32>(1.0) + exp_c);
    }
    return vec4<f32>(max(out_rgb, vec3<f32>(0.0)), penumbra_mul);
}
"#
    )
}

/// Downlevel non-compute analytical 3-band Cauchy (`650 / 532 / 460 nm`) chromatic caustic
/// projection shader (`fs_caustics_fallback`).
pub(super) fn build_fallback_wgsl() -> String {
    format!(
        "{CAUSTICS_HEADER_WGSL}\n{CAUSTICS_COMPOSITE_COMMON_WGSL}\n{}",
        r#"
fn eval_analytic_water_band(p_xz: vec2<f32>, k0: f32, k1: f32, amp: f32, t: f32, depth: f32) -> f32 {
    let d0 = vec2<f32>(0.9363, 0.3511);
    let d1 = vec2<f32>(-0.4104, 0.9119);
    let d2 = vec2<f32>(0.6820, -0.7314);
    let w0 = sqrt(9.81 * k0);
    let w1 = sqrt(9.81 * k1);
    let k2 = k0 * 1.48;
    let w2 = sqrt(9.81 * k2);

    let ph0 = dot(p_xz, d0) * k0 - w0 * t * 0.85;
    let ph1 = dot(p_xz, d1) * k1 - w1 * t * 0.78 + 1.7;
    let ph2 = dot(p_xz, d2) * k2 - w2 * t * 0.92 + 3.1;

    // Positive wave crest curvature (`-d²h/dx² > 0`) converges refracted sun rays onto the bed!
    let curv = (sin(ph0) + 0.55 * sin(2.0 * ph0)) * 0.48
        + (sin(ph1) + 0.50 * sin(2.0 * ph1)) * 0.36
        + (sin(ph2) + 0.45 * sin(2.0 * ph2)) * 0.28;
    let focus_strength = clamp(amp * depth * 0.55, 0.0, 1.35);
    let denom = max(1.0 - curv * focus_strength, 0.11);
    return clamp(1.0 / (denom * denom) - 0.55, 0.0, u.solver_params.x);
}

fn eval_analytic_caustics(world_pos: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
    let em_count = min(u.counts.x, 16u);
    let max_gain = u.solver_params.x;
    var total_rgb = vec3<f32>(0.0);

    for (var i: u32 = 0u; i < em_count; i = i + 1u) {
        let em = u.emitters[i];
        let c = em.pos_kind.xyz;
        let kind = em.pos_kind.w;
        let iors = em.ior_rgb_int.xyz;
        let weight = em.ior_rgb_int.w;
        let tint = em.tint_atten.rgb;

        if kind > 2.5 {
            let ax = em.axis_x.xyz;
            let ay = em.axis_y.xyz;
            let az = em.axis_z.xyz;
            let hx = em.axis_x.w;
            let amp = em.axis_y.w;
            let hz = em.axis_z.w;
            let depth = dot(c - world_pos, ay);
            if depth > 0.01 {
                let sun_elev = max(dot(sun_dir, ay), 0.18);
                let p_surf = world_pos + sun_dir * (depth / sun_elev);
                let rel = p_surf - c;
                let lx = dot(rel, ax);
                let lz = dot(rel, az);
                if abs(lx) <= hx + depth * 0.5 && abs(lz) <= hz + depth * 0.5 {
                    let base_p = vec2<f32>(lx, lz);
                    let lateral = vec2<f32>(dot(sun_dir, ax), dot(sun_dir, az));
                    let disp_dir = select(
                        vec2<f32>(0.82, 0.57),
                        normalize(lateral),
                        dot(lateral, lateral) > 1e-4,
                    );
                    var band_rgb = vec3<f32>(0.0);
                    for (var b: u32 = 0u; b < 3u; b = b + 1u) {
                        let shift = (iors[b] - iors[1]) * (0.65 + depth * 0.95) * 3.2;
                        let cb = eval_analytic_water_band(
                            base_p + disp_dir * shift,
                            em.extra.x,
                            em.extra.y,
                            amp,
                            em.extra.z,
                            depth,
                        );
                        let sigma_b = select(select(1.45, 0.72, b == 1u), 0.52, b == 2u);
                        let atten = exp(-depth * em.tint_atten.w * sigma_b);
                        band_rgb[b] = cb * atten;
                    }
                    total_rgb += band_rgb * tint * weight;
                }
            }
        } else if kind < 1.5 {
            // Sphere or Biconvex Lens analytical 3-band Cauchy focal caustic.
            let r_ap = max(em.axis_x.w, 0.02);
            let r_curv = select(r_ap, max(em.axis_z.w, r_ap), kind > 0.5);
            let along = dot(c - world_pos, sun_dir);
            if along > 0.015 {
                let perp = (world_pos - c) + sun_dir * along;
                let rho = length(perp);
                var band_rgb = vec3<f32>(0.0);
                for (var b: u32 = 0u; b < 3u; b = b + 1u) {
                    let ior = iors[b];
                    let f_len = select(
                        0.5 * r_ap * ior / max(ior - 1.0, 0.08),
                        r_curv / max(2.0 * (ior - 1.0), 0.08),
                        kind > 0.5,
                    );
                    let r_spot = max(r_ap * abs(1.0 - along / max(f_len, 0.03)), r_ap * 0.075);
                    let q = rho / r_spot;
                    if q < 1.35 {
                        let core = exp(-2.4 * q * q);
                        let cusp = exp(-18.0 * (q - 0.82) * (q - 0.82)) * 0.55;
                        let gain = min((r_ap * r_ap) / max(r_spot * r_spot, 1e-5), max_gain);
                        band_rgb[b] = (core + cusp) * gain * 0.65;
                    }
                }
                total_rgb += band_rgb * tint * weight;
            }
        } else {
            // Triangular Prism analytical 3-band lateral Cauchy dispersion beam.
            let ax = em.axis_x.xyz;
            let az = em.axis_z.xyz;
            let hx = max(em.axis_x.w, 0.02);
            let hz = max(em.axis_z.w, 0.02);
            let along = dot(c - world_pos, sun_dir);
            if along > 0.015 {
                let perp = (world_pos - c) + sun_dir * along;
                let px_loc = dot(perp, ax);
                let pz_loc = dot(perp, az);
                if abs(pz_loc) <= hz * 1.15 {
                    let z_fade = 1.0 - smoothstep(hz * 0.85, hz * 1.15, abs(pz_loc));
                    let side = select(1.0, -1.0, dot(sun_dir, ax) > 0.0);
                    var band_rgb = vec3<f32>(0.0);
                    for (var b: u32 = 0u; b < 3u; b = b + 1u) {
                        let dev = (iors[b] - 1.0) * 0.82 * side;
                        let center_x = dev * along;
                        let half_w = max(hx * 0.42, 0.04 + along * 0.05);
                        let dx = (px_loc - center_x) / half_w;
                        band_rgb[b] = exp(-2.2 * dx * dx) * min(hx / half_w, max_gain) * 1.35;
                    }
                    total_rgb += band_rgb * tint * (weight * z_fade);
                }
            }
        }
    }

    return min(total_rgb, vec3<f32>(max_gain));
}

@fragment
fn fs_caustics_fallback(in: FsOut) -> @location(0) vec4<f32> {
    let intensity = u.sun_dir_intensity.w;
    if intensity <= 1e-5 || u.counts.x == 0u {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let px = clamp_px(vec2<i32>(in.position.xy));
    let d_c = textureLoad(scene_depth, px, 0);
    if d_c >= 0.99999 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let uv = px_to_uv(px);
    let world_pos = reconstruct_world_pos(uv, d_c);
    let sun_dir = normalize(u.sun_dir_intensity.xyz);
    let gate = evaluate_receiver_gate(world_pos, sun_dir);
    let total_gate = max(gate.glass_gate, gate.water_gate);
    if total_gate <= 1e-4 && gate.glass_penumbra <= 1e-4 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let to_cam = u.camera_pos_time.xyz - world_pos;
    let view_dir = normalize(select(vec3<f32>(0.0, 0.0, 1.0), to_cam, dot(to_cam, to_cam) > 1e-10));
    let normal = reconstruct_normal(px, world_pos, view_dir);
    let facing = smoothstep(-0.45, 0.15, max(dot(normal, sun_dir), normal.y * 0.85));
    if facing <= 1e-4 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let csm_vis = evaluate_csm_visibility(world_pos, normal);
    if csm_vis <= 1e-4 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let analytic_flux = eval_analytic_caustics(world_pos, sun_dir);
    let opaque_rgb = textureLoad(opaque_color_tex, px, 0).rgb;
    let albedo = estimate_caustic_albedo(opaque_rgb, normal);
    let caustic_radiance = analytic_flux * u.sun_radiance_disp.rgb * albedo
        * (intensity * total_gate * facing * csm_vis);

    let penumbra_dim = clamp(gate.glass_penumbra * 0.82 * csm_vis, 0.0, 0.86);
    let penumbra_mul = 1.0 - penumbra_dim;
    if dot(caustic_radiance, vec3<f32>(1.0)) <= 1e-6 && penumbra_dim <= 1e-5 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    //@hook:    var out_rgb = _relic_hook(caustic_radiance, world_pos);
    var out_rgb = caustic_radiance; //@nohook
    if u.sky_ground_exp.w < 0.0 {
        let exp_c = max(out_rgb, vec3<f32>(0.0)) * max(-u.sky_ground_exp.w, 0.01);
        out_rgb = exp_c / (vec3<f32>(1.0) + exp_c);
    }
    return vec4<f32>(max(out_rgb, vec3<f32>(0.0)), penumbra_mul);
}
"#
    )
}
