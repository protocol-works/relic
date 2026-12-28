//! Isotropic Cook-Torrance GGX BRDF, LTC area-light evaluation, tangent-less `perturb_normal`,
//! and direct prefix light loop WGSL for [`super::MeshShadingProfile::LeanUntextured`] and
//! [`super::MeshShadingProfile::LeanTextured`].

pub(crate) const LEAN_SHARED_LTC_ENV_WGSL: &str = r#"
fn pow5(x: f32) -> f32 {
    let x2 = x * x;
    return x2 * x2 * x;
}

fn f_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow5(clamp(1.0 - cos_theta, 0.0, 1.0));
}

fn studio_env(refl: vec3<f32>, key_dir: vec3<f32>, key_tint: vec3<f32>, roughness: f32) -> vec3<f32> {
    let sky_t = smoothstep(-0.2, 0.9, refl.y);
    let ground = vec3<f32>(0.025, 0.022, 0.02);
    let zenith = vec3<f32>(0.24, 0.27, 0.34);
    let horizon = vec3<f32>(0.42, 0.40, 0.38) * exp(-abs(refl.y) * 5.0);

    let soft_sharp = mix(28.0, 2.5, roughness);
    let softbox = pow(max(dot(refl, normalize(key_dir + vec3<f32>(0.0, 0.45, 0.0))), 0.0), soft_sharp)
        * (1.6 - 1.05 * roughness) * vec3<f32>(1.0, 0.96, 0.88) * key_tint;
    let cool_panel = pow(max(dot(refl, normalize(vec3<f32>(0.7, 0.35, -0.6))), 0.0), mix(18.0, 2.0, roughness))
        * (0.75 - 0.45 * roughness) * vec3<f32>(0.68, 0.82, 1.0);

    return mix(ground, zenith, sky_t) + horizon * (1.0 - 0.5 * roughness) + softbox + cool_panel;
}

fn distance_attenuation_sq(dist2: f32, cutoff_range: f32) -> f32 {
    let inv_sq = 1.0 / max(dist2, 0.04);
    if cutoff_range <= 0.0 {
        return inv_sq;
    }
    let r2 = dist2 / (cutoff_range * cutoff_range);
    let window = clamp(1.0 - r2 * r2, 0.0, 1.0);
    return inv_sq * window * window;
}

fn point_attenuation_inv(dist2: f32, inv_dist: f32, cutoff_range: f32) -> f32 {
    let inv_sq = min(inv_dist * inv_dist, 25.0);
    if (cutoff_range <= 0.0) {
        return inv_sq;
    }
    let r2 = dist2 / (cutoff_range * cutoff_range);
    let window = clamp(1.0 - r2 * r2, 0.0, 1.0);
    return inv_sq * window * window;
}

fn ltc_edge(v1: vec3<f32>, v2: vec3<f32>) -> vec3<f32> {
    let x = dot(v1, v2);
    let y = abs(x);
    let a = 0.8543985 + (0.4965155 + 0.0145206 * y) * y;
    let b = 3.4175940 + (4.1616724 + y) * y;
    let v = a / b;
    var theta_over_sin = v;
    if x <= 0.0 {
        theta_over_sin = 0.5 * inverseSqrt(max(1.0 - x * x, 1e-7)) - v;
    }
    return cross(v1, v2) * theta_over_sin;
}

fn ltc_clipped_form_factor(f: vec3<f32>) -> f32 {
    let len = length(f);
    if len <= 1e-7 {
        return 0.0;
    }
    let cos_t = clamp(f.z / len, -1.0, 1.0);
    let sin2_sigma = min(len, 0.9999);
    if cos_t * cos_t >= sin2_sigma {
        return max(f.z, 0.0);
    }
    let sin_t = sqrt(1.0 - cos_t * cos_t);
    let x = sqrt(1.0 / sin2_sigma - 1.0);
    let y = clamp(-x * (cos_t / sin_t), -1.0, 1.0);
    let s = sin_t * sqrt(max(1.0 - y * y, 0.0));
    return max(((cos_t * acos(y) - x * s) * sin2_sigma + atan(s / x)) / PI, 0.0);
}

fn ltc_polygon(m: mat3x3<f32>, c0: vec3<f32>, c1: vec3<f32>, c2: vec3<f32>, c3: vec3<f32>) -> f32 {
    let l0 = normalize(m * c0);
    let l1 = normalize(m * c1);
    let l2 = normalize(m * c2);
    let l3 = normalize(m * c3);
    return ltc_clipped_form_factor(
        ltc_edge(l0, l1) + ltc_edge(l1, l2) + ltc_edge(l2, l3) + ltc_edge(l3, l0),
    );
}

fn ltc_frame(n: vec3<f32>, v: vec3<f32>) -> mat3x3<f32> {
    var t1 = v - n * dot(v, n);
    let len2 = dot(t1, t1);
    if len2 > 1e-8 {
        t1 = t1 * inverseSqrt(len2);
    } else {
        let axis = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.9);
        t1 = normalize(axis - n * dot(axis, n));
    }
    return transpose(mat3x3<f32>(t1, cross(n, t1), n));
}

fn ltc_specular(
    frame: mat3x3<f32>,
    ndotv: f32,
    roughness: f32,
    c0: vec3<f32>,
    c1: vec3<f32>,
    c2: vec3<f32>,
    c3: vec3<f32>,
) -> vec2<f32> {
    let uv = vec2<f32>(roughness, sqrt(clamp(1.0 - ndotv, 0.0, 1.0))) * (63.0 / 64.0)
        + vec2<f32>(0.5 / 64.0);
    let ltc_y = uv.y * 0.5;
    let t = textureSampleLevel(brdf_ltc_lut, ibl_sampler, vec2<f32>(uv.x * 0.5, ltc_y), 1, 0.0);
    let albedo = textureSampleLevel(brdf_ltc_lut, ibl_sampler, vec2<f32>(uv.x * 0.5 + 0.5, ltc_y), 1, 0.0).xy;
    let m_inv = mat3x3<f32>(
        vec3<f32>(t.x, 0.0, t.y),
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(t.z, 0.0, t.w),
    );
    return albedo * ltc_polygon(m_inv * frame, c0, c1, c2, c3);
}
"#;

pub(super) const LEAN_BRDF_CORE_WGSL: &str = r#"
fn d_ggx_a2(ndoth: f32, a2: f32) -> f32 {
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-12);
}

fn f_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    let max_f = max(vec3<f32>(1.0 - roughness), f0);
    return f0 + (max_f - f0) * pow5(clamp(1.0 - cos_theta, 0.0, 1.0));
}

struct LeanBrdfSurface {
    n: vec3<f32>,
    v: vec3<f32>,
    albedo_diff: vec3<f32>,
    f0: vec3<f32>,
    ndotv: f32,
    a2: f32,
    k_direct: f32,
    gv: f32,
    ms_k: f32,
};

fn build_lean_brdf_surface(
    n: vec3<f32>,
    v: vec3<f32>,
    ndotv: f32,
    albedo: vec3<f32>,
    f0: vec3<f32>,
    metallic: f32,
    roughness: f32,
    ms_k: f32,
) -> LeanBrdfSurface {
    let alpha = max(roughness * roughness, 0.002);
    let r = roughness + 1.0;
    let k_direct = (r * r) * 0.125;
    let gv = ndotv / max(ndotv * (1.0 - k_direct) + k_direct, 1e-5);
    var surf: LeanBrdfSurface;
    surf.n = n;
    surf.v = v;
    surf.albedo_diff = albedo * ((1.0 - metallic) * (1.0 / PI));
    surf.f0 = f0;
    surf.ndotv = ndotv;
    surf.a2 = alpha * alpha;
    surf.k_direct = k_direct;
    surf.gv = gv;
    surf.ms_k = ms_k;
    return surf;
}

fn eval_lean_direct_brdf(
    surf: LeanBrdfSurface,
    l: vec3<f32>,
    ndotl: f32,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let vdotl = dot(surf.v, l);
    let inv_s = inverseSqrt(max(2.0 + 2.0 * vdotl, 1e-8));
    let ndoth = min((surf.ndotv + ndotl) * inv_s, 1.0);
    let vdoth = clamp((1.0 + vdotl) * inv_s, 0.0, 1.0);

    let denom = ndoth * ndoth * (surf.a2 - 1.0) + 1.0;
    let omk = 1.0 - surf.k_direct;
    let vis_v = (surf.a2 * (0.25 / PI)) / max(surf.ndotv * omk + surf.k_direct, 1e-5);
    let spec_scalar = vis_v / max((denom * denom) * (ndotl * omk + surf.k_direct), 1e-12);
    let f = f_schlick(vdoth, surf.f0);
    let spec = spec_scalar * f * (vec3<f32>(1.0) + surf.f0 * surf.ms_k);
    let base = (vec3<f32>(1.0) - f) * surf.albedo_diff + spec;
    return base * (radiance * ndotl);
}

fn specular_aa_roughness(raw_roughness: f32, dn1: vec3<f32>, dn2: vec3<f32>) -> f32 {
    // Tokuyoshi & Kaplanyan: the shading normal's screen-space variance widens the GGX lobe
    // in alpha^2 space (alpha = roughness^2), capped at kappa = 0.18 per pixel.
    let kernel_alpha2 = min(0.5 * (dot(dn1, dn1) + dot(dn2, dn2)), 0.18);
    if (kernel_alpha2 <= 1e-8) {
        return raw_roughness;
    }
    let alpha = raw_roughness * raw_roughness;
    return clamp(sqrt(sqrt(alpha * alpha + kernel_alpha2)), 0.04, 1.0);
}

fn eval_lean_rect_area_light(
    surf: LeanBrdfSurface,
    roughness: f32,
    rel: vec3<f32>,
    half_x: vec3<f32>,
    half_y: vec3<f32>,
    radiance: vec3<f32>,
) -> vec3<f32> {
    if dot(cross(half_y, half_x), rel) >= 0.0 {
        return vec3<f32>(0.0);
    }
    let c0 = rel + half_x + half_y;
    let c1 = rel - half_x + half_y;
    let c2 = rel - half_x - half_y;
    let c3 = rel + half_x - half_y;
    let frame = ltc_frame(surf.n, surf.v);

    let diffuse = ltc_polygon(frame, c0, c1, c2, c3);
    let spec = ltc_specular(frame, surf.ndotv, roughness, c0, c1, c2, c3);
    let kd = vec3<f32>(1.0) - f_schlick(surf.ndotv, surf.f0);
    let lit = kd * surf.albedo_diff * (PI * diffuse)
        + surf.f0 * spec.x + (vec3<f32>(1.0) - surf.f0) * spec.y;
    return lit * radiance;
}
"#;

pub(crate) const LEAN_PERTURB_NORMAL_WGSL: &str = r#"
fn perturb_normal(
    geom_n: vec3<f32>,
    dp1: vec3<f32>,
    dp2: vec3<f32>,
    duv1: vec2<f32>,
    duv2: vec2<f32>,
    map_rgb: vec3<f32>,
    normal_scale: f32,
) -> vec3<f32> {
    if abs(normal_scale) <= 1e-4 {
        return geom_n;
    }
    let duv_len2 = dot(duv1, duv1) + dot(duv2, duv2);
    let det = duv1.x * duv2.y - duv1.y * duv2.x;
    if abs(det) <= 1e-6 * duv_len2 {
        return geom_n;
    }
    let sign_det = select(-1.0, 1.0, det >= 0.0);
    let pu = (dp1 * duv2.y - dp2 * duv1.y) * sign_det;
    let pv = (dp2 * duv1.x - dp1 * duv2.x) * sign_det;
    let t_ortho = pu - geom_n * dot(geom_n, pu);
    let b_ortho = pv - geom_n * dot(geom_n, pv);
    let t_len2 = dot(t_ortho, t_ortho);
    let b_len2 = dot(b_ortho, b_ortho);
    let frame_len2 = (dot(dp1, dp1) + dot(dp2, dp2)) * duv_len2;
    if t_len2 <= 1e-8 * frame_len2 || b_len2 <= 1e-8 * frame_len2 {
        return geom_n;
    }
    let t = t_ortho * inverseSqrt(t_len2);
    let b = b_ortho * inverseSqrt(b_len2);
    let ts_n = vec3<f32>(
        (map_rgb.x * 2.0 - 1.0) * normal_scale,
        (map_rgb.y * 2.0 - 1.0) * normal_scale,
        max(map_rgb.z * 2.0 - 1.0, 1e-3),
    );
    return normalize(t * ts_n.x + b * ts_n.y + geom_n * ts_n.z);
}
"#;

pub(crate) const LEAN_LIGHT_BODY_WGSL: &str = r#"            let light = u.lights[i];
            let pos_kind = light.pos_kind;
            let kind = pos_kind.w;

            if kind < 0.5 {
                let color_int = light.color_intensity;
                let l_color = color_int.rgb;
                let l_intensity = color_int.w;
                let l = light.dir_range.xyz;
                if !found_dir {
                    primary_key_dir = l;
                    primary_key_tint = l_color;
                    found_dir = true;
                }
                let ndotl = dot(n, l);
                if l_intensity <= 0.0 || ndotl <= 0.0 {
                    continue;
                }
                let spot_shadow = light.spot_shadow;
                var shadow = 1.0;
                if receive_shadow && spot_shadow.z >= -0.25 {
                    if dot(geom_n, l) <= 0.0 {
                        continue;
                    }
                    let base_slot = u32(spot_shadow.z + 0.5);
                    let cascades = clamp(u32(spot_shadow.x + 0.5), 1u, 4u);
                    if cascades > 1u {
                        shadow = sample_csm_shadow_pcf(
                            base_slot,
                            cascades,
                            in.world_pos,
                            geom_n,
                            l,
                            spot_shadow.w,
                            in.clip_pos.xy,
                        );
                    } else {
                        shadow = sample_shadow_pcf(
                            base_slot,
                            in.world_pos,
                            geom_n,
                            l,
                            spot_shadow.w,
                            in.clip_pos.xy,
                        );
                    }
                    if shadow <= 0.0 {
                        continue;
                    }
                }
                let rad = vec3<f32>(1.0, 0.97, 0.92) * l_color * (l_intensity * 2.35 * shadow);
                lo += eval_lean_direct_brdf(surf, l, ndotl, rad);
            } else if kind < 1.5 {
                let to_light = pos_kind.xyz - in.world_pos;
                let dr = light.dir_range;
                let dist2 = dot(to_light, to_light);
                if dist2 >= dr.x || dot(n, to_light) <= 0.0 {
                    continue;
                }
                let r2 = dist2 * dr.y;
                let win = 1.0 - r2 * r2;
                let atten = (win * win) / max(dist2, 0.04);
                let l = to_light * inverseSqrt(max(dist2, 1e-8));
                let ndotl = dot(n, l);
                let spot_shadow = light.spot_shadow;
                var shadow = 1.0;
                if receive_shadow && spot_shadow.z >= -0.25 {
                    if dot(geom_n, l) <= 0.0 {
                        continue;
                    }
                    shadow = sample_point_shadow_pcf(
                        u32(spot_shadow.z + 0.5),
                        pos_kind.xyz,
                        in.world_pos,
                        geom_n,
                        l,
                        spot_shadow.w,
                        in.clip_pos.xy,
                    );
                    if shadow <= 0.0 {
                        continue;
                    }
                }
                let rad = light.color_intensity.rgb * (dr.z * atten * shadow);
                lo += eval_lean_direct_brdf(surf, l, ndotl, rad);
            } else if kind < 2.5 {
                let to_light = pos_kind.xyz - in.world_pos;
                let dir_range = light.dir_range;
                let range = dir_range.w;
                let dist2 = dot(to_light, to_light);
                if (range > 0.0 && dist2 >= range * range) || dot(n, to_light) <= 0.0 {
                    continue;
                }
                let spot_shadow = light.spot_shadow;
                let l = to_light * inverseSqrt(max(dist2, 1e-8));
                let cos_outer = spot_shadow.y;
                let cos_theta = dot(l, dir_range.xyz);
                if cos_theta <= cos_outer {
                    continue;
                }
                let color_int = light.color_intensity;
                let l_intensity = color_int.w;
                if l_intensity <= 0.0 {
                    continue;
                }
                let ndotl = dot(n, l);
                let atten = distance_attenuation_sq(dist2, range);
                let cos_inner = spot_shadow.x;
                let cone = smoothstep(cos_outer, max(cos_inner, cos_outer + 1e-4), cos_theta);
                if atten * cone <= 0.0 {
                    continue;
                }
                var shadow = 1.0;
                if receive_shadow && spot_shadow.z >= -0.25 {
                    if dot(geom_n, l) <= 0.0 {
                        continue;
                    }
                    shadow = sample_shadow_pcf(
                        u32(spot_shadow.z + 0.5),
                        in.world_pos,
                        geom_n,
                        l,
                        spot_shadow.w,
                        in.clip_pos.xy,
                    );
                    if shadow <= 0.0 {
                        continue;
                    }
                }
                var gobo_tint = vec3<f32>(1.0);
                if (u.gobos[0].atlas_rect.w >= 0.5) {
                    let gobo_slot = get_light_gobo_slot(i);
                    if gobo_slot >= 0 {
                        gobo_tint = sample_spot_gobo(u32(gobo_slot), in.world_pos, dp1, dp2);
                        if max(gobo_tint.x, max(gobo_tint.y, gobo_tint.z)) <= 0.0 {
                            continue;
                        }
                    }
                }
                let rad = color_int.rgb * (l_intensity * 2.35 * atten * cone * shadow) * gobo_tint;
                lo += eval_lean_direct_brdf(surf, l, ndotl, rad);
            } else if kind < 3.5 {
                let color_int = light.color_intensity;
                if color_int.w > 0.0 {
                    let hemi_t = dot(n, light.dir_range.xyz) * 0.5 + 0.5;
                    hemi_extra += mix(light.spot_shadow.rgb, color_int.rgb, hemi_t) * color_int.w;
                }
            } else {
                let color_int = light.color_intensity;
                if color_int.w > 0.0 {
                    lo += eval_lean_rect_area_light(
                        surf,
                        roughness,
                        pos_kind.xyz - in.world_pos,
                        light.dir_range.xyz,
                        light.spot_shadow.xyz,
                        color_int.rgb * color_int.w,
                    );
                }
            }
"#;

/// Mixed-precision (`enable f16;`) isotropic Cook-Torrance GGX core.
///
/// Uses the Lagrange cross-product identity `|n × h|² + (n · h)² = 1` divided through by `alpha`
/// (`k = (1 / sqrt(4π)) / (|n × h|² / alpha + (n · h)² * alpha)`) together with analytical
/// cancellation of `(n · v) * (n · l)` against the Schlick-GGX geometry numerators
/// (`vis_v = 1 / ((n · v)(1 - k_d) + k_d)`). With `roughness >= 0.045` (`alpha >= 0.002025h`,
/// `inv_alpha <= 493.8h`), every intermediate stays strictly inside normal IEEE-754 `f16` range
/// (`[5.7e-4h, 32400.0h]`) with zero denormal underflows and zero `65504.0h` overflows, while
/// outgoing radiance multiplies and accumulates in full `f32`.
pub(crate) const LEAN_BRDF_CORE_F16_WGSL: &str = r#"
fn pow5_h(x: f16) -> f16 {
    let x2 = x * x;
    return x2 * x2 * x;
}

fn f_schlick_h(cos_theta: f16, f0: vec3<f16>) -> vec3<f16> {
    return f0 + (vec3<f16>(1.0h) - f0) * pow5_h(clamp(1.0h - cos_theta, 0.0h, 1.0h));
}

fn f_schlick_roughness_h(cos_theta: f16, f0: vec3<f16>, roughness: f16) -> vec3<f16> {
    let max_f = max(vec3<f16>(1.0h - roughness), f0);
    return f0 + (max_f - f0) * pow5_h(clamp(1.0h - cos_theta, 0.0h, 1.0h));
}

struct LeanBrdfSurface {
    n: vec3<f16>,
    v: vec3<f16>,
    albedo_diff: vec3<f16>,
    f0: vec3<f16>,
    ndotv: f16,
    alpha: f16,
    inv_alpha: f16,
    k_direct: f16,
    vis_v: f16,
    ms_k: f16,
};

fn build_lean_brdf_surface_h(
    n: vec3<f16>,
    v: vec3<f16>,
    ndotv: f16,
    albedo: vec3<f16>,
    f0: vec3<f16>,
    metallic: f16,
    roughness: f16,
    ms_k: f16,
) -> LeanBrdfSurface {
    let r_clamped = max(roughness, 0.045h);
    let alpha = max(r_clamped * r_clamped, 0.002025h);
    let r1 = r_clamped + 1.0h;
    let k_direct = (r1 * r1) * 0.125h;
    var surf: LeanBrdfSurface;
    surf.n = n;
    surf.v = v;
    surf.albedo_diff = albedo * ((1.0h - metallic) * 0.31830989h);
    surf.f0 = f0;
    surf.ndotv = ndotv;
    surf.alpha = alpha;
    surf.inv_alpha = 1.0h / alpha;
    surf.k_direct = k_direct;
    surf.vis_v = 1.0h / (ndotv * (1.0h - k_direct) + k_direct);
    surf.ms_k = ms_k;
    return surf;
}

fn eval_lean_direct_brdf_h(
    surf: LeanBrdfSurface,
    l: vec3<f16>,
    ndotl: f16,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let s = surf.v + l;
    let s2 = max(dot(s, s), 1e-6h);
    let inv_s = inverseSqrt(s2);
    let h = s * inv_s;
    let ndoth = max(dot(surf.n, h), 0.0h);
    let vdoth = clamp(0.5h * s2 * inv_s, 0.0h, 1.0h);
    let nxh = cross(surf.n, h);
    let d_root = dot(nxh, nxh) * surf.inv_alpha + (ndoth * ndoth) * surf.alpha;
    let g_l = ndotl * (1.0h - surf.k_direct) + surf.k_direct;
    let kl_raw = 0.2820948h / (d_root * g_l);
    let kv = min(kl_raw * (g_l * surf.vis_v), 180.0h);
    let kl = min(kl_raw, 180.0h);
    let f = f0_schlick_one_minus_h(1.0h - vdoth, surf.f0);
    let spec = (kv * kl) * f * (vec3<f16>(1.0h) + surf.f0 * surf.ms_k);
    let base = (vec3<f16>(1.0h) - f) * surf.albedo_diff + spec;
    return vec3<f32>(base) * (radiance * f32(ndotl));
}

fn f0_schlick_one_minus_h(om_cos: f16, f0: vec3<f16>) -> vec3<f16> {
    return f0 + (vec3<f16>(1.0h) - f0) * pow5_h(om_cos);
}

fn grazing_rim_3p5_h(ndotv_h: f16) -> f32 {
    let om = max(1.0h - ndotv_h, 0.0h);
    let om2 = om * om;
    return f32((om2 * om) * sqrt(om));
}

fn specular_aa_roughness_f16_safe(raw_roughness: f32, dn1: vec3<f32>, dn2: vec3<f32>) -> f32 {
    // Tokuyoshi & Kaplanyan: the shading normal's screen-space variance widens the GGX lobe
    // in alpha^2 space (alpha = roughness^2), capped at kappa = 0.18 per pixel.
    let kernel_alpha2 = min(0.5 * (dot(dn1, dn1) + dot(dn2, dn2)), 0.18);
    if (kernel_alpha2 <= 1e-8) {
        return raw_roughness;
    }
    let alpha = raw_roughness * raw_roughness;
    return clamp(sqrt(sqrt(alpha * alpha + kernel_alpha2)), 0.045, 1.0);
}

fn eval_lean_rect_area_light_h(
    surf: LeanBrdfSurface,
    roughness: f32,
    rel: vec3<f32>,
    half_x: vec3<f32>,
    half_y: vec3<f32>,
    radiance: vec3<f32>,
) -> vec3<f32> {
    if (dot(cross(half_y, half_x), rel) >= 0.0) {
        return vec3<f32>(0.0);
    }
    let c0 = rel + half_x + half_y;
    let c1 = rel - half_x + half_y;
    let c2 = rel - half_x - half_y;
    let c3 = rel + half_x - half_y;
    let n_f = vec3<f32>(surf.n);
    let v_f = vec3<f32>(surf.v);
    let ndotv_f = f32(surf.ndotv);
    let f0_f = vec3<f32>(surf.f0);
    let frame = ltc_frame(n_f, v_f);

    let diffuse = ltc_polygon(frame, c0, c1, c2, c3);
    let spec = ltc_specular(frame, ndotv_f, roughness, c0, c1, c2, c3);
    let kd = vec3<f32>(1.0) - f_schlick(ndotv_f, f0_f);
    let lit = kd * vec3<f32>(surf.albedo_diff) * (PI * diffuse)
        + f0_f * spec.x + (vec3<f32>(1.0) - f0_f) * spec.y;
    return lit * radiance;
}
"#;

macro_rules! lean_light_body_f16_impl {
    ($hemi_accum:literal) => {
        concat!(
            r#"            let light = u.lights[i];
            let pos_kind = light.pos_kind;
            let kind = pos_kind.w;

            if (kind < 0.5) {
                let color_int = light.color_intensity;
                let l_color = color_int.rgb;
                let l_intensity = color_int.w;
                let l = light.dir_range.xyz;
                let l_h = vec3<f16>(l);
                if (!found_dir) {
                    primary_key_dir = l_h;
                    primary_key_tint = vec3<f16>(min(l_color, vec3<f32>(65504.0)));
                    found_dir = true;
                }
                let ndotl_h = dot(surf.n, l_h);
                if ((l_intensity <= 0.0) || (ndotl_h <= 0.0h)) {
                    continue;
                }
                let spot_shadow = light.spot_shadow;
                var shadow = 1.0;
                if (receive_shadow && (spot_shadow.z >= -0.25)) {
                    if (dot(geom_n, l) <= 0.0) {
                        continue;
                    }
                    let base_slot = u32(spot_shadow.z + 0.5);
                    let cascades = clamp(u32(spot_shadow.x + 0.5), 1u, 4u);
                    if (cascades > 1u) {
                        shadow = sample_csm_shadow_pcf(
                            base_slot,
                            cascades,
                            in.world_pos,
                            geom_n,
                            l,
                            spot_shadow.w,
                            in.clip_pos.xy,
                        );
                    } else {
                        shadow = sample_shadow_pcf(
                            base_slot,
                            in.world_pos,
                            geom_n,
                            l,
                            spot_shadow.w,
                            in.clip_pos.xy,
                        );
                    }
                    if (shadow <= 0.0) {
                        continue;
                    }
                }
                let rad = vec3<f32>(1.0, 0.97, 0.92) * l_color * (l_intensity * 2.35 * shadow);
                lo += eval_lean_direct_brdf_h(surf, l_h, ndotl_h, rad);
            } else if (kind < 1.5) {
                let to_light = pos_kind.xyz - in.world_pos;
                let dr = light.dir_range;
                let dist2 = dot(to_light, to_light);
                let n_dot_tl = dot(vec3<f32>(surf.n), to_light);
                if ((dist2 >= dr.x) || (n_dot_tl <= 0.0)) {
                    continue;
                }
                let inv_dist = inverseSqrt(max(dist2, 1e-8));
                let l = to_light * inv_dist;
                let l_h = vec3<f16>(l);
                let ndotl_h = max(f16(n_dot_tl * inv_dist), 1e-4h);
                let r2 = dist2 * dr.y;
                let win = 1.0 - r2 * r2;
                let atten = min(inv_dist * inv_dist, 25.0) * (win * win);
                let spot_shadow = light.spot_shadow;
                var shadow = 1.0;
                if (receive_shadow && (spot_shadow.z >= -0.25)) {
                    if (dot(geom_n, l) <= 0.0) {
                        continue;
                    }
                    shadow = sample_point_shadow_pcf(
                        u32(spot_shadow.z + 0.5),
                        pos_kind.xyz,
                        in.world_pos,
                        geom_n,
                        l,
                        spot_shadow.w,
                        in.clip_pos.xy,
                    );
                    if (shadow <= 0.0) {
                        continue;
                    }
                }
                let rad = light.color_intensity.rgb * (dr.z * atten * shadow);
                lo += eval_lean_direct_brdf_h(surf, l_h, ndotl_h, rad);
            } else if (kind < 2.5) {
                let to_light = pos_kind.xyz - in.world_pos;
                let dir_range = light.dir_range;
                let range = dir_range.w;
                let dist2 = dot(to_light, to_light);
                let n_dot_tl = dot(vec3<f32>(surf.n), to_light);
                if (((range > 0.0) && (dist2 >= range * range)) || (n_dot_tl <= 0.0)) {
                    continue;
                }
                let spot_shadow = light.spot_shadow;
                let inv_dist = inverseSqrt(max(dist2, 1e-8));
                let l = to_light * inv_dist;
                let cos_outer = spot_shadow.y;
                let cos_theta = dot(l, dir_range.xyz);
                if (cos_theta <= cos_outer) {
                    continue;
                }
                let color_int = light.color_intensity;
                let l_intensity = color_int.w;
                if (l_intensity <= 0.0) {
                    continue;
                }
                let l_h = vec3<f16>(l);
                let ndotl_h = max(f16(n_dot_tl * inv_dist), 1e-4h);
                let atten = point_attenuation_inv(dist2, inv_dist, range);
                let cos_inner = spot_shadow.x;
                let cone = smoothstep(cos_outer, max(cos_inner, cos_outer + 1e-4), cos_theta);
                if (atten * cone <= 0.0) {
                    continue;
                }
                var shadow = 1.0;
                if (receive_shadow && (spot_shadow.z >= -0.25)) {
                    if (dot(geom_n, l) <= 0.0) {
                        continue;
                    }
                    shadow = sample_shadow_pcf(
                        u32(spot_shadow.z + 0.5),
                        in.world_pos,
                        geom_n,
                        l,
                        spot_shadow.w,
                        in.clip_pos.xy,
                    );
                    if (shadow <= 0.0) {
                        continue;
                    }
                }
                var gobo_tint = vec3<f32>(1.0);
                if (u.gobos[0].atlas_rect.w >= 0.5) {
                    let gobo_slot = get_light_gobo_slot(i);
                    if (gobo_slot >= 0) {
                        gobo_tint = sample_spot_gobo(u32(gobo_slot), in.world_pos, dp1, dp2);
                        if (max(gobo_tint.x, max(gobo_tint.y, gobo_tint.z)) <= 0.0) {
                            continue;
                        }
                    }
                }
                let rad = color_int.rgb * (l_intensity * 2.35 * atten * cone * shadow) * gobo_tint;
                lo += eval_lean_direct_brdf_h(surf, l_h, ndotl_h, rad);
            } else if (kind < 3.5) {
                let color_int = light.color_intensity;
                if (color_int.w > 0.0) {
                    let hemi_t = f32(dot(surf.n, vec3<f16>(light.dir_range.xyz))) * 0.5 + 0.5;
"#,
            $hemi_accum,
            r#"                }
            } else {
                let color_int = light.color_intensity;
                if (color_int.w > 0.0) {
                    lo += eval_lean_rect_area_light_h(
                        surf,
                        roughness,
                        pos_kind.xyz - in.world_pos,
                        light.dir_range.xyz,
                        light.spot_shadow.xyz,
                        color_int.rgb * color_int.w,
                    );
                }
            }
"#,
        )
    };
}

pub(crate) const LEAN_LIGHT_BODY_F16_WGSL: &str = lean_light_body_f16_impl!(
    "                    hemi_extra += mix(light.spot_shadow.rgb, color_int.rgb, hemi_t) * color_int.w;\n"
);

/// Mixed-precision (`enable f16;`) isotropic unshadowed point-light loop body shared across
/// `LeanUntextured`, `LeanTextured`, `CoatedSurface` (`plain_pbr`), and `FullPhysical`
/// (`plain_pbr`).
///
/// Keeps `to_light`, `dist2`, and `distance_attenuation_sq` in `f32`, evaluates `l_h`, `h`, `nxh`,
/// `ndotl`, `ndoth`, `vdoth`, GGX NDF/visibility, Schlick Fresnel, and diffuse+specular BRDF in
/// `f16` / `vec3<f16>`, and accumulates outgoing radiance into `lo: vec3<f32>`.
pub(crate) const MESH_PLAIN_POINT_BODY_F16_WGSL: &str = r#"                            let to_light = u.lights[i].pos_kind.xyz - in.world_pos;
                            let dr = u.lights[i].dir_range;
                            let dist2 = dot(to_light, to_light);
                            let n_dot_tl = dot(vec3<f32>(p_n), to_light);
                            if ((dist2 >= dr.x) || (n_dot_tl <= 0.0)) {
                                continue;
                            }
                            let inv_dist = inverseSqrt(max(dist2, 1e-8));
                            let l_h = vec3<f16>(to_light * inv_dist);
                            let ndotl = max(f16(n_dot_tl * inv_dist), 1e-4h);
                            let r2_h = f16(dist2 * dr.y);
                            let win_h = 1.0h - r2_h * r2_h;
                            let atten = min(inv_dist * inv_dist, 25.0) * f32(win_h * win_h);
                            let s = p_v + l_h;
                            let s2 = max(dot(s, s), 1e-6h);
                            let inv_s = inverseSqrt(s2);
                            let h = s * inv_s;
                            let ndoth = max(dot(p_n, h), 0.0h);
                            let vdoth = clamp(0.5h * s2 * inv_s, 0.0h, 1.0h);
                            let nxh = cross(p_n, h);
                            let d_root = dot(nxh, nxh) * p_inv_alpha + (ndoth * ndoth) * p_alpha;
                            let g_l = ndotl * p_omk + p_k;
                            let kl_raw = 0.2820948h / (d_root * g_l);
                            let kv = min(kl_raw * (g_l * p_vis_v), 180.0h);
                            let kl = min(kl_raw, 180.0h);
                            let x5 = pow5_h(1.0h - vdoth);
                            let spec_f = p_spec0 + p_spec_d * x5;
                            let rad = u.lights[i].color_intensity.rgb * (dr.z * atten * f32(ndotl));
                            lo += vec3<f32>(p_diff_k * (1.0h - x5) + spec_f * (kv * kl)) * rad;
"#;
