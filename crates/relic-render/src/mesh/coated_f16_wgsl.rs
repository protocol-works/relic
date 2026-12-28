//! Mixed-precision (`enable f16;`) fragment stage chunks for
//! [`super::super::MeshShadingProfile::CoatedSurface`].

pub(super) const COATED_BRDF_F16_WGSL: &str = r#"
fn pow5_h(x: f16) -> f16 {
    let x2 = x * x;
    return x2 * x2 * x;
}

fn f_schlick_h(cos_theta: f16, f0: vec3<f16>) -> vec3<f16> {
    return f0 + (vec3<f16>(1.0h) - f0) * pow5_h(clamp(1.0h - cos_theta, 0.0h, 1.0h));
}

fn f0_schlick_one_minus_h(om_cos: f16, f0: vec3<f16>) -> vec3<f16> {
    return f0 + (vec3<f16>(1.0h) - f0) * pow5_h(om_cos);
}

fn grazing_rim_3p5_h(ndotv_h: f16) -> f32 {
    let om = max(1.0h - ndotv_h, 0.0h);
    let om2 = om * om;
    return f32((om2 * om) * sqrt(om));
}

fn f_schlick_roughness_h(cos_theta: f16, f0: vec3<f16>, roughness: f16) -> vec3<f16> {
    let max_f = max(vec3<f16>(1.0h - roughness), f0);
    return f0 + (max_f - f0) * pow5_h(clamp(1.0h - cos_theta, 0.0h, 1.0h));
}

fn d_charlie_inv_h(ndoth: f16, inv_alpha: f16) -> f16 {
    let sin2h = max(1.0h - ndoth * ndoth, 0.0078125h);
    return (2.0h + inv_alpha) * pow(sin2h, inv_alpha * 0.5h) * 0.15915494h;
}

fn v_neubelt_h(ndotv: f16, ndotl: f16) -> f16 {
    return 1.0h / max(4.0h * (ndotl + ndotv - ndotl * ndotv), 1e-3h);
}

fn specular_aa_roughness(raw_roughness: f32, dn1: vec3<f32>, dn2: vec3<f32>) -> f32 {
    // Tokuyoshi & Kaplanyan: the shading normal's screen-space variance widens the GGX lobe
    // in alpha^2 space (alpha = roughness^2), capped at kappa = 0.18 per pixel.
    let kernel_alpha2 = min(0.5 * (dot(dn1, dn1) + dot(dn2, dn2)), 0.18);
    if (kernel_alpha2 <= 1e-8) {
        return raw_roughness;
    }
    let alpha = raw_roughness * raw_roughness;
    return clamp(sqrt(sqrt(alpha * alpha + kernel_alpha2)), 0.045, 1.0);
}

struct CoatedBrdfSurface {
    n: vec3<f16>,
    v: vec3<f16>,
    albedo_diff: vec3<f16>,
    f0: vec3<f16>,
    ndotv: f16,
    alpha: f16,
    inv_alpha: f16,
    k_direct: f16,
    vis_v: f16,
    clearcoat: f16,
    cc_alpha: f16,
    cc_inv_alpha: f16,
    cc_k_direct: f16,
    vis_v_cc: f16,
    sheen_scaled: vec3<f16>,
    sheen_inv_alpha: f16,
    ms_k: f16,
};

fn build_coated_brdf_surface_h(
    n: vec3<f16>,
    v: vec3<f16>,
    ndotv: f16,
    albedo: vec3<f16>,
    f0: vec3<f16>,
    metallic: f16,
    roughness: f16,
    clearcoat: f16,
    cc_rough: f16,
    sheen_rgb: vec3<f16>,
    sheen_rough: f16,
    ms_k: f16,
) -> CoatedBrdfSurface {
    let r_c = max(roughness, 0.045h);
    let alpha = max(r_c * r_c, 0.002025h);
    let r1 = r_c + 1.0h;
    let k_direct = (r1 * r1) * 0.125h;
    let active_cc = select(0.0h, clearcoat, clearcoat > 1e-3h);
    var cc_alpha = 0.002025h;
    var cc_inv_alpha = 493.8h;
    var cc_k_direct = 0.1365h;
    var vis_v_cc = 1.0h;
    if (active_cc > 0.0h) {
        let cc_rc = max(cc_rough, 0.045h);
        cc_alpha = max(cc_rc * cc_rc, 0.002025h);
        cc_inv_alpha = 1.0h / cc_alpha;
        let cc_r1 = cc_rc + 1.0h;
        cc_k_direct = (cc_r1 * cc_r1) * 0.125h;
        vis_v_cc = 1.0h / (ndotv * (1.0h - cc_k_direct) + cc_k_direct);
    }
    let has_sheen = max(sheen_rgb.x, max(sheen_rgb.y, sheen_rgb.z)) > 1e-3h;
    var sheen_inv_alpha = 0.0h;
    if (has_sheen) {
        let sr = max(sheen_rough, 0.045h);
        sheen_inv_alpha = 1.0h / max(sr * sr, 0.002025h);
    }
    var surf: CoatedBrdfSurface;
    surf.n = n;
    surf.v = v;
    surf.albedo_diff = albedo * ((1.0h - metallic) * 0.31830989h);
    surf.f0 = f0;
    surf.ndotv = ndotv;
    surf.alpha = alpha;
    surf.inv_alpha = 1.0h / alpha;
    surf.k_direct = k_direct;
    surf.vis_v = 1.0h / (ndotv * (1.0h - k_direct) + k_direct);
    surf.clearcoat = active_cc;
    surf.cc_alpha = cc_alpha;
    surf.cc_inv_alpha = cc_inv_alpha;
    surf.cc_k_direct = cc_k_direct;
    surf.vis_v_cc = vis_v_cc;
    surf.sheen_scaled = select(vec3<f16>(0.0h), (1.0h - metallic) * sheen_rgb, has_sheen);
    surf.sheen_inv_alpha = sheen_inv_alpha;
    surf.ms_k = ms_k;
    return surf;
}

fn eval_coated_direct_brdf_h(
    surf: CoatedBrdfSurface,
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
    let om_vdoth = 1.0h - vdoth;
    let nxh = cross(surf.n, h);
    let nxh2 = dot(nxh, nxh);
    let ndoth2 = ndoth * ndoth;

    let d_root = nxh2 * surf.inv_alpha + ndoth2 * surf.alpha;
    let g_l = ndotl * (1.0h - surf.k_direct) + surf.k_direct;
    let kl_raw = 0.2820948h / (d_root * g_l);
    let kv = min(kl_raw * (g_l * surf.vis_v), 180.0h);
    let kl = min(kl_raw, 180.0h);
    let f = f0_schlick_one_minus_h(om_vdoth, surf.f0);
    let spec = (kv * kl) * f * (vec3<f16>(1.0h) + surf.f0 * surf.ms_k);
    var base = (vec3<f16>(1.0h) - f) * surf.albedo_diff + spec;

    if (surf.sheen_inv_alpha > 0.0h) {
        let sh_term = min(d_charlie_inv_h(ndoth, surf.sheen_inv_alpha) * v_neubelt_h(surf.ndotv, ndotl), 1024.0h);
        base += surf.sheen_scaled * sh_term;
    }
    if (surf.clearcoat > 0.0h) {
        let d_root_cc = nxh2 * surf.cc_inv_alpha + ndoth2 * surf.cc_alpha;
        let g_l_cc = ndotl * (1.0h - surf.cc_k_direct) + surf.cc_k_direct;
        let kl_raw_cc = 0.2820948h / (d_root_cc * g_l_cc);
        let kv_cc = min(kl_raw_cc * (g_l_cc * surf.vis_v_cc), 180.0h);
        let kl_cc = min(kl_raw_cc, 180.0h);
        let f_cc = f0_schlick_one_minus_h(om_vdoth, vec3<f16>(0.04h));
        let spec_cc = (surf.clearcoat * (kv_cc * kl_cc)) * f_cc;
        base = base * (vec3<f16>(1.0h) - surf.clearcoat * f_cc) + spec_cc;
    }
    return vec3<f32>(base) * (radiance * f32(ndotl));
}

fn eval_coated_rect_area_light_h(
    surf: CoatedBrdfSurface,
    roughness: f32,
    cc_rough: f32,
    sheen_rough: f32,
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
    var lit = kd * vec3<f32>(surf.albedo_diff) * (PI * diffuse)
        + f0_f * spec.x + (vec3<f32>(1.0) - f0_f) * spec.y;

    if (surf.sheen_inv_alpha > 0.0h) {
        let sheen_albedo = sample_brdf_lut(vec2<f32>(ndotv_f, sheen_rough)).z;
        lit += vec3<f32>(surf.sheen_scaled) * (sheen_albedo * diffuse);
    }
    if (surf.clearcoat > 0.0h) {
        let cc_f = f32(surf.clearcoat);
        let coat = ltc_specular(frame, ndotv_f, cc_rough, c0, c1, c2, c3);
        let f_coat = 0.04 + 0.96 * pow5(clamp(1.0 - ndotv_f, 0.0, 1.0));
        lit = lit * (1.0 - cc_f * f_coat)
            + vec3<f32>(cc_f * (0.04 * coat.x + 0.96 * coat.y));
    }
    return lit * radiance;
}
"#;

pub(super) const COATED_FRAGMENT_HEAD_F16_WGSL: &str = r#"
@fragment
fn fs_main(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
/*MATERIAL_SAMPLES*/
/*CLUSTER_MASK*/
/*ALBEDO*/
/*CUTOUT*/

/*SHADOW_FADE*/

    let glow = in.emissive_fog_shadow_ao.x;
    var shaded = albedo;
//@hook:    var hook_here = vec4<f32>(0.0);
    var shadow_mask = 1.0;

    if (glow >= 0.0) {
        let metallic = clamp(in.color_metallic.w, 0.0, 1.0);
        let base_raw_roughness = clamp(in.mat_params.x * roughness_sample.g, 0.045, 1.0);
        let rim_strength = max(in.mat_params.y, 0.0);
        let normal_scale = in.mat_params.w;
        let receive_shadow = (shadow_mode >= 0.5) && (u.counts.y > 0.0);
        let ao_intensity = in.ao_glint.x;
        let ao = clamp(mix(1.0, ao_sample.r, ao_intensity), 0.0, 1.0);

        let base_clearcoat = clamp(in.physical_params.x, 0.0, 1.0);
        let base_cc_rough = clamp(in.physical_params.y, 0.045, 1.0);
        let base_dielec_f0 = in.physical_params.z;
        let sheen_rgb = max(in.sheen_params.rgb, vec3<f32>(0.0));
        let sheen_rough = clamp(in.sheen_params.w, 0.045, 1.0);

        let face_sign = select(-1.0, 1.0, front_facing);
        let geom_n = unit_world_n * face_sign;
/*NORMAL*/
        let wetness_amount = decode_instance_wetness(in.emissive_fog_shadow_ao.y);
        var wet_n = mapped_n;
        var wet_raw_rough = base_raw_roughness;
        var clearcoat = base_clearcoat;
        var wet_cc_rough = base_cc_rough;
        var dielec_f0 = base_dielec_f0;
        if (wetness_amount > 1e-4) {
            let wet = apply_material_wetness(
                wetness_amount, albedo, metallic, base_raw_roughness,
                mapped_n, geom_n, normal_sample.a, ao,
                base_dielec_f0, base_clearcoat, base_cc_rough,
            );
            albedo = wet.albedo;
            wet_n = wet.n;
            wet_raw_rough = wet.raw_roughness;
            clearcoat = wet.clearcoat;
            wet_cc_rough = wet.cc_raw_roughness;
            dielec_f0 = wet.dielec_f0;
        }
        let n = wet_n;
        let roughness = specular_aa_roughness(wet_raw_rough, dn1, dn2);
        let cc_rough = select(
            base_cc_rough,
            specular_aa_roughness(wet_cc_rough, dn1, dn2),
            clearcoat > 1e-4,
        );

        let v = normalize(u.camera_pos.xyz - in.world_pos);
        let ndotv = max(dot(n, v), 1e-4);
        let f0 = mix(vec3<f32>(dielec_f0), albedo, metallic);

        let metallic_h = f16(metallic);
        let albedo_h = vec3<f16>(clamp(albedo, vec3<f32>(0.0), vec3<f32>(65504.0)));
        let n_h = vec3<f16>(n);
        let v_h = vec3<f16>(v);
        let ndotv_h = max(dot(n_h, v_h), 1e-3h);
        let f0_h = vec3<f16>(clamp(f0, vec3<f32>(0.0), vec3<f32>(1.0)));
        let roughness_h = f16(roughness);
        let cc_rough_h = f16(cc_rough);

        let ibl_intensity = u.ibl_params.x;
        var brdf_lut = vec2<f16>(1.0h, 0.0h);
        var ms_k_h = 0.0h;
        if ((ibl_intensity > 0.0) || (u.irr_fog.w > 0.5)) {
            brdf_lut = vec2<f16>(sample_brdf_lut(vec2<f32>(ndotv, roughness)).xy);
            let e_ss = max(brdf_lut.x + brdf_lut.y, 0.05h);
            ms_k_h = select(0.0h, 1.0h / e_ss - 1.0h, u.irr_fog.w > 0.5);
        }
        let surf = build_coated_brdf_surface_h(
            n_h, v_h, ndotv_h, albedo_h, f0_h, metallic_h, roughness_h,
            f16(clearcoat), cc_rough_h,
            vec3<f16>(min(sheen_rgb, vec3<f32>(65504.0))), f16(sheen_rough), ms_k_h,
        );

        let env_scale = max(u.env_params.x, 0.0);
        let rim_global = max(u.env_params.y, 0.0);
        let bevel_strength = u.env_params.z;
        let studio_fill = max(u.irr_fog.z, 0.0);

        // The split sum already holds the Fresnel term, and diffuse light gets what it leaves.
        var f_env_h: vec3<f16>;
        var kd_env_h: vec3<f16>;
        if (u.ibl_params.x > 0.0) {
            f_env_h = (f0_h * brdf_lut.x + vec3<f16>(brdf_lut.y)) * (vec3<f16>(1.0h) + f0_h * ms_k_h);
            kd_env_h = max(vec3<f16>(1.0h) - f_env_h, vec3<f16>(0.0h)) * (1.0h - metallic_h);
        } else {
            f_env_h = f_schlick_roughness_h(ndotv_h, f0_h, roughness_h);
            kd_env_h = (vec3<f16>(1.0h) - f_env_h) * (1.0h - metallic_h);
        }
        var f_cc_env = 0.0;
        if (surf.clearcoat > 0.0h) {
            if (u.ibl_params.x > 0.0) {
                // What the coat reflects of the environment, so the layer below gets the rest.
                let cc_brdf = sample_brdf_lut(vec2<f32>(ndotv, cc_rough)).xy;
                f_cc_env = 0.04 * cc_brdf.x + cc_brdf.y;
            } else {
                f_cc_env = f32(f_schlick_roughness_h(ndotv_h, vec3<f16>(0.04h), cc_rough_h).x);
            }
        }
        let ao_cc = ao * (1.0 - clearcoat * f_cc_env);

        var lo = vec3<f32>(0.0);
        lo = baked_diffuse(
            lightmap_sample, vec3<f32>(kd_env_h * albedo_h) * ao_cc,
            in.world_pos, n, geom_n,
        ) + in.color_metallic.rgb * emissive_sample.rgb * (glow * 1.15);
        let rim_factor = rim_strength * rim_global * studio_fill;
        if (rim_factor > 0.0) {
            lo += grazing_rim_3p5_h(ndotv_h) * rim_factor
                * vec3<f32>(mix(vec3<f16>(0.55h, 0.65h, 0.8h), albedo_h, metallic_h * 0.75h)) * ao;
        }

        var hemi_extra = vec3<f32>(0.0);
        var primary_key_dir = vec3<f16>(-0.3959h, 0.6862h, 0.6334h);
        var primary_key_tint = vec3<f16>(1.0h);
        var found_dir = false;

"#;

pub(super) const COATED_LIGHT_BODY_F16_WGSL: &str = r#"            let light = u.lights[i];
            let pos_kind = light.pos_kind;
            let kind = pos_kind.w;

            if (kind < 0.5) {
                let l = light.dir_range.xyz;
                let color_int = light.color_intensity;
                let l_color = color_int.rgb;
                let l_intensity = color_int.w;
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
                        shadow_mask = 0.0;
                        continue;
                    }
                    let base_slot = u32(spot_shadow.z + 0.5);
                    let cascades = clamp(u32(spot_shadow.x + 0.5), 1u, 4u);
                    if (cascades > 1u) {
                        shadow = sample_csm_shadow_pcf(
                            base_slot, cascades, in.world_pos, geom_n, l,
                            spot_shadow.w, in.clip_pos.xy,
                        );
                    } else {
                        shadow = sample_shadow_pcf(
                            base_slot, in.world_pos, geom_n, l,
                            spot_shadow.w, in.clip_pos.xy,
                        );
                    }
                    shadow_mask *= shadow;
                    if (shadow <= 0.0) {
                        continue;
                    }
                }
                let rad = vec3<f32>(1.0, 0.97, 0.92) * l_color * (l_intensity * 2.35 * shadow);
                lo += eval_coated_direct_brdf_h(surf, l_h, ndotl_h, rad);
            } else if (kind < 1.5) {
                let to_light = pos_kind.xyz - in.world_pos;
                let dr = light.dir_range;
                let dist2 = dot(to_light, to_light);
                let n_dot_tl = dot(vec3<f32>(surf.n), to_light);
                if ((dist2 >= dr.x) || (n_dot_tl <= 0.0)) {
                    continue;
                }
                let inv_dist = inverseSqrt(max(dist2, 1e-8));
                let r2 = dist2 * dr.y;
                let win = 1.0 - r2 * r2;
                let atten = min(inv_dist * inv_dist, 25.0) * (win * win);
                let l = to_light * inv_dist;
                let l_h = vec3<f16>(l);
                let ndotl_h = f16(min(n_dot_tl * inv_dist, 1.0));
                let spot_shadow = light.spot_shadow;
                var shadow = 1.0;
                if (receive_shadow && (spot_shadow.z >= -0.25)) {
                    if (dot(geom_n, l) <= 0.0) {
                        shadow_mask = 0.0;
                        continue;
                    }
                    shadow = sample_point_shadow_pcf(
                        u32(spot_shadow.z + 0.5), pos_kind.xyz, in.world_pos, geom_n, l,
                        spot_shadow.w, in.clip_pos.xy,
                    );
                    shadow_mask *= shadow;
                    if (shadow <= 0.0) {
                        continue;
                    }
                }
                let rad = light.color_intensity.rgb * (dr.z * atten * shadow);
                lo += eval_coated_direct_brdf_h(surf, l_h, ndotl_h, rad);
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
                let ndotl_h = f16(min(n_dot_tl * inv_dist, 1.0));
                let atten = point_attenuation_inv(dist2, inv_dist, range);
                let cos_inner = spot_shadow.x;
                let cone = smoothstep(cos_outer, max(cos_inner, cos_outer + 1e-4), cos_theta);
                if (atten * cone <= 0.0) {
                    continue;
                }
                var shadow = 1.0;
                if (receive_shadow && (spot_shadow.z >= -0.25)) {
                    if (dot(geom_n, l) <= 0.0) {
                        shadow_mask = 0.0;
                        continue;
                    }
                    shadow = sample_shadow_pcf(
                        u32(spot_shadow.z + 0.5), in.world_pos, geom_n, l,
                        spot_shadow.w, in.clip_pos.xy,
                    );
                    shadow_mask *= shadow;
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
                lo += eval_coated_direct_brdf_h(surf, l_h, ndotl_h, rad);
            } else if (kind < 3.5) {
                let color_int = light.color_intensity;
                if (color_int.w > 0.0) {
                    let hemi_t = f32(dot(surf.n, vec3<f16>(light.dir_range.xyz))) * 0.5 + 0.5;
                    hemi_extra += mix(light.spot_shadow.rgb, color_int.rgb, hemi_t) * color_int.w;
                }
            } else {
                let color_int = light.color_intensity;
                if (color_int.w > 0.0) {
                    lo += eval_coated_rect_area_light_h(
                        surf, roughness, cc_rough, sheen_rough,
                        pos_kind.xyz - in.world_pos,
                        light.dir_range.xyz,
                        light.spot_shadow.xyz,
                        color_int.rgb * color_int.w,
                    );
                }
            }
"#;

pub(super) const COATED_POINT_BODY_F16_WGSL: &str = r#"                            let to_light = u.lights[i].pos_kind.xyz - in.world_pos;
                            let dr = u.lights[i].dir_range;
                            let dist2 = dot(to_light, to_light);
                            let n_dot_tl = dot(vec3<f32>(surf.n), to_light);
                            if ((dist2 >= dr.x) || (n_dot_tl <= 0.0)) {
                                continue;
                            }
                            let inv_dist = inverseSqrt(max(dist2, 1e-8));
                            let r2_h = f16(dist2 * dr.y);
                            let win_h = 1.0h - r2_h * r2_h;
                            let atten = min(inv_dist * inv_dist, 25.0) * f32(win_h * win_h);
                            let l_h = vec3<f16>(to_light * inv_dist);
                            let ndotl_h = f16(min(n_dot_tl * inv_dist, 1.0));
                            let rad = u.lights[i].color_intensity.rgb * (dr.z * atten);
                            lo += eval_coated_direct_brdf_h(surf, l_h, ndotl_h, rad);
"#;

pub(super) const COATED_FRAGMENT_MID_F16_WGSL: &str = r#"
        var post_direct = vec3<f32>(0.0);
        let n_env = vec3<f32>(surf.n);
        let v_env = vec3<f32>(surf.v);
        let ndv_f = f32(surf.ndotv);
        if (in.ao_glint.y > 0.0) {
            let a_f = f32(surf.alpha);
            let k_f = f32(surf.k_direct);
            let gv_f = ndv_f / max(ndv_f * (1.0 - k_f) + k_f, 1e-5);
            post_direct += eval_glint_direct_params(
                n_env, v_env, vec3<f32>(surf.f0), ndv_f, a_f * a_f, k_f, gv_f,
                in.world_pos, in.uv, dp1, dp2, duv1, duv2,
                in.ao_glint.y, in.ao_glint.z, shadow_mask,
            );
        }
        let ms_comp_h = vec3<f16>(1.0h) + surf.f0 * surf.ms_k;
        if ((rim_global > 0.0) && (env_scale > 0.0) && (studio_fill > 0.0)) {
            let fill_dir_h = normalize(vec3<f16>(-primary_key_dir.x * 0.8h, 0.35h, -primary_key_dir.z * 0.9h));
            let fill_ndotl_h = dot(surf.n, fill_dir_h);
            if (fill_ndotl_h > 0.0h) {
                let fill_rad = vec3<f32>(0.72, 0.82, 1.0) * (rim_global * 1.45 * env_scale * studio_fill);
                post_direct += eval_coated_direct_brdf_h(surf, fill_dir_h, fill_ndotl_h, fill_rad);
            }
        }

        let refl = reflect(-v_env, n_env);
        var ambient_diff = vec3<f32>(0.0);
        var env_spec = vec3<f32>(0.0);
        let diff_env = vec3<f32>(kd_env_h * albedo_h) * ao_cc;

        if (ibl_intensity > 0.0) {
            let rot_n = rotate_env_y(n_env, u.ibl_params.y, u.ibl_params.z);
            let rot_refl = rotate_env_y(refl, u.ibl_params.y, u.ibl_params.z);
            let irradiance = textureSampleLevel(ibl_irradiance, ibl_sampler, rot_n, 0.0).rgb * ibl_intensity;
            let prefiltered = textureSampleLevel(ibl_prefiltered, ibl_sampler, rot_refl, roughness * 5.0).rgb * ibl_intensity;

            ambient_diff = diff_env * (irradiance + u.ambient.rgb * u.ambient.w + hemi_extra);
            env_spec = prefiltered * vec3<f32>(f_env_h) * ao_cc;

            if (surf.clearcoat > 0.0h) {
                let cc_pref = textureSampleLevel(ibl_prefiltered, ibl_sampler, rot_refl, cc_rough * 5.0).rgb * ibl_intensity;
                env_spec += f32(surf.clearcoat) * cc_pref * f_cc_env * ao;
            }
            if (surf.sheen_inv_alpha > 0.0h) {
                let sheen_alb = sample_brdf_lut(vec2<f32>(ndv_f, sheen_rough)).z;
                ambient_diff += vec3<f32>(surf.sheen_scaled) * (sheen_alb * ao_cc) * irradiance;
            }
        } else {
            let hemi = mix(vec3<f32>(0.32, 0.30, 0.28), vec3<f32>(0.88, 0.92, 1.0), n_env.y * 0.5 + 0.5);
            ambient_diff = diff_env * (hemi * u.ambient.rgb * u.ambient.w + hemi_extra);
            let pk_dir = vec3<f32>(primary_key_dir);
            let pk_tint = vec3<f32>(primary_key_tint);
            env_spec = studio_env(refl, pk_dir, pk_tint, roughness)
                * vec3<f32>(f_env_h * ms_comp_h) * (env_scale * ao_cc);
            if (surf.clearcoat > 0.0h) {
                env_spec += studio_env(refl, pk_dir, pk_tint, cc_rough)
                    * (f32(surf.clearcoat) * f_cc_env * env_scale * ao);
            }
            if (surf.sheen_inv_alpha > 0.0h) {
                let sheen_alb = sample_brdf_lut(vec2<f32>(ndv_f, sheen_rough)).z;
                ambient_diff += vec3<f32>(surf.sheen_scaled) * (sheen_alb * ao_cc)
                    * (hemi * u.ambient.rgb * max(u.ambient.w, 0.25) + vec3<f32>(0.25) * env_scale);
            }
        }

        var bevel = vec3<f32>(0.0);
        if (bevel_strength > 0.0001) {
            let edge = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
            let ndl = max(f32(dot(surf.n, primary_key_dir)), 0.0);
            let b = (1.0 - smoothstep(0.0, 0.07, edge)) * bevel_strength * (0.35 + 0.65 * ndl);
            bevel = mix(vec3<f32>(albedo_h), vec3<f32>(1.0, 0.97, 0.9), 0.45) * b;
        }
        lo += ambient_diff + env_spec + bevel + post_direct;

"#;
