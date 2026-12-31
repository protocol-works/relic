//! Marschner (2003) / d'Eon (2011) / Chiang (2016) 3-lobe (`R / TT / TRT`) hair fiber WGSL chunks
//! for [`crate::mesh::MeshShadingProfile::MarschnerHair`].

pub(super) const MARSCHNER_HAIR_VERTEX_WGSL: &str = r#"
struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal_oct: vec2<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) inst_pos_emissive: vec4<f32>,
    @location(4) inst_scale_fog: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
    @location(6) inst_color_metallic: vec4<f32>,
    @location(7) inst_material: vec4<f32>,
    @location(8) inst_uv_transform: vec4<f32>,
    @location(9) inst_shadow_flags: vec4<f32>,
    @location(10) inst_physical: vec4<f32>,
    @location(11) inst_sheen: vec4<f32>,
    @location(13) inst_aniso_film: vec4<f32>,
    @location(14) inst_lightmap: vec4<f32>,
    @location(15) lightmap_uv: vec2<f32>,
};

struct VertOut {
    @invariant @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) @interpolate(flat) color_metallic: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) @interpolate(flat) emissive_fog_shadow_ao: vec3<f32>,
    @location(5) @interpolate(flat) mat_params: vec4<f32>,
    @location(6) @interpolate(flat) hair_phys: vec4<f32>,
    @location(7) @interpolate(flat) dye_rough: vec4<f32>,
    @location(8) @interpolate(flat) packed_cutoff: f32,
    @location(9) lightmap_uv: vec2<f32>,
    @location(10) @interpolate(flat) ao_glint: vec3<f32>,
    @location(11) @interpolate(flat) strand_tilt: vec3<f32>,
};

@vertex
fn vs_main(v: VertIn) -> VertOut {
    let scaled = v.pos * v.inst_scale_fog.xyz;
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);
    let safe_scale = max(abs(v.inst_scale_fog.xyz), vec3<f32>(1e-5));
    let local_normal = decode_oct_normal(v.normal_oct);
    let world_normal = normalize(quat_rotate(v.inst_rot, local_normal / safe_scale));

    var out: VertOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = world_normal;
    out.color_metallic = v.inst_color_metallic;
    out.uv = v.uv * v.inst_uv_transform.xy + v.inst_uv_transform.zw;
    out.emissive_fog_shadow_ao = vec3<f32>(
        v.inst_pos_emissive.w,
        v.inst_scale_fog.w,
        v.inst_shadow_flags.x,
    );
    out.mat_params = v.inst_material;
    out.hair_phys = v.inst_physical;
    out.dye_rough = v.inst_sheen;
    out.packed_cutoff = v.inst_shadow_flags.z;
    out.lightmap_uv = lightmap_atlas_uv(v.lightmap_uv, v.inst_lightmap);
    out.ao_glint = unpack_ao_glint(v.inst_shadow_flags.y);
    out.strand_tilt = v.inst_aniso_film.xyz;
    return out;
}
"#;

pub(super) const MARSCHNER_HAIR_BRDF_WGSL: &str = r#"
fn specular_aa_roughness(raw_roughness: f32, dn1: vec3<f32>, dn2: vec3<f32>) -> f32 {
    let kernel_alpha2 = min(0.5 * (dot(dn1, dn1) + dot(dn2, dn2)), 0.14);
    if (kernel_alpha2 <= 1e-8) {
        return raw_roughness;
    }
    let alpha = raw_roughness * raw_roughness;
    return clamp(sqrt(sqrt(alpha * alpha + kernel_alpha2)), 0.04, 1.0);
}

fn hair_tangent_direction(
    n: vec3<f32>,
    dp1: vec3<f32>,
    dp2: vec3<f32>,
    duv1: vec2<f32>,
    duv2: vec2<f32>,
    dir: vec2<f32>,
) -> vec3<f32> {
    let det = duv1.x * duv2.y - duv1.y * duv2.x;
    let sign_det = select(-1.0, 1.0, det >= 0.0);
    let pu = (dp1 * duv2.y - dp2 * duv1.y) * sign_det;
    let pv = (dp2 * duv1.x - dp1 * duv2.x) * sign_det;
    var t = pu - n * dot(n, pu);
    let len2 = dot(t, t);
    if ((abs(det) > 1e-12) && (len2 > 1e-12)) {
        t = t * inverseSqrt(len2);
    } else {
        let axis = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.9);
        t = normalize(axis - n * dot(axis, n));
    }
    var b = cross(n, t);
    if (dot(b, pv) < 0.0) {
        b = -b;
    }
    return normalize(t * dir.x + b * dir.y);
}

// Chiang 2016 / d'Eon 2011 fiber interior absorption coefficient `sigma_a` from eumelanin,
// pheomelanin (`melanin_redness`), and Beer-Lambert dye tint.
fn marschner_hair_sigma_a(
    melanin: f32,
    melanin_redness: f32,
    dye_color: vec3<f32>,
) -> vec3<f32> {
    let m = clamp(melanin, 0.0, 1.0);
    let r = clamp(melanin_redness, 0.0, 1.0);
    let conc = m * m * 10.5;
    let sigma_eu = vec3<f32>(0.419, 0.697, 1.370);
    let sigma_pheo = vec3<f32>(0.160, 0.540, 1.320);
    let sigma_pigment = conc * mix(sigma_eu, sigma_pheo, r);
    let safe_dye = clamp(dye_color, vec3<f32>(0.001), vec3<f32>(1.0));
    let sigma_dye = -log(safe_dye) * 0.75;
    return max(sigma_pigment + sigma_dye, vec3<f32>(0.0));
}

fn marschner_gaussian_m(theta_diff: f32, beta: f32) -> f32 {
    let b = max(beta, 0.025);
    let u_ang = theta_diff / b;
    return (0.39894228 / b) * exp(-0.5 * u_ang * u_ang);
}

struct MarschnerHairSurface {
    n: vec3<f32>,
    v: vec3<f32>,
    t: vec3<f32>,
    v_perp: vec3<f32>,
    v_perp_valid: f32,
    theta_r: f32,
    sin_theta_r: f32,
    sigma_a: vec3<f32>,
    ms_albedo: vec3<f32>,
    beta_m: f32,
    beta_n: f32,
    cuticle_tilt: f32,
    ior: f32,
    f0: f32,
    multi_scatter: f32,
};

fn build_marschner_hair_surface(
    n: vec3<f32>,
    v: vec3<f32>,
    t: vec3<f32>,
    albedo_mod: vec3<f32>,
    melanin: f32,
    melanin_redness: f32,
    dye_color: vec3<f32>,
    beta_m_raw: f32,
    beta_n_raw: f32,
    cuticle_tilt: f32,
    ior: f32,
    multi_scatter: f32,
) -> MarschnerHairSurface {
    let sin_tr = clamp(dot(t, v), -1.0, 1.0);
    let vp_raw = v - t * sin_tr;
    let vp_len2 = dot(vp_raw, vp_raw);
    let vp_valid = select(0.0, 1.0, vp_len2 > 1e-6);
    let vp = select(n, vp_raw * inverseSqrt(max(vp_len2, 1e-8)), vp_len2 > 1e-6);

    let sigma_a = marschner_hair_sigma_a(melanin, melanin_redness, dye_color);
    // Energy-conserving Zinke 2008 / Chiang 2016 dual-scattering multi-bounce fiber body albedo:
    // Beer-Lambert single-chord transmittance keeps high-eumelanin Obsidian (`m = 0.95`) true
    // ink-black (`< 0.001`) while capping low-melanin blonde so multi-scatter + R/TT/TRT <= 1.
    let single_scatter = exp(-1.82 * sigma_a);
    let ms_plumage = clamp(
        (0.36 * single_scatter * single_scatter)
            / max(vec3<f32>(1.0) - 0.58 * single_scatter, vec3<f32>(0.12)),
        vec3<f32>(0.0),
        vec3<f32>(0.46),
    ) * clamp(albedo_mod, vec3<f32>(0.05), vec3<f32>(1.5));

    let ior_c = clamp(ior, 1.1, 2.2);
    let ior_r = (ior_c - 1.0) / (ior_c + 1.0);
    // Chiang 2016 perceptual roughness-to-radians mapping (`r ~ 0.22 -> beta_m ~ 0.060 rad / 3.4°`)
    // cleanly resolving the `-2*alpha` primary `R` band from the `+4*alpha` secondary `TRT` band.
    let r_m = clamp(beta_m_raw, 0.04, 1.0);
    let r_n = clamp(beta_n_raw, 0.04, 1.0);

    var surf: MarschnerHairSurface;
    surf.n = n;
    surf.v = v;
    surf.t = t;
    surf.v_perp = vp;
    surf.v_perp_valid = vp_valid;
    surf.theta_r = asin(sin_tr);
    surf.sin_theta_r = sin_tr;
    surf.sigma_a = sigma_a;
    surf.ms_albedo = ms_plumage;
    surf.beta_m = clamp(0.032 + 0.58 * r_m * r_m, 0.032, 0.72);
    surf.beta_n = clamp(0.065 + 0.62 * r_n * r_n, 0.065, 0.75);
    surf.cuticle_tilt = clamp(cuticle_tilt, -0.35, 0.35);
    surf.ior = ior_c;
    surf.f0 = ior_r * ior_r;
    surf.multi_scatter = clamp(multi_scatter, 0.0, 2.0);
    return surf;
}

fn eval_marschner_hair_direct(
    surf: MarschnerHairSurface,
    l: vec3<f32>,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let sin_ti = clamp(dot(surf.t, l), -1.0, 1.0);
    let theta_i = asin(sin_ti);
    let theta_h = 0.5 * (theta_i + surf.theta_r);
    let theta_d = 0.5 * (surf.theta_r - theta_i);
    let cos_td = max(cos(theta_d), 0.14);
    let cos2_td = max(cos_td * cos_td, 0.06);
    let sin_td = sin(theta_d);

    let lp_raw = l - surf.t * sin_ti;
    let lp_len2 = dot(lp_raw, lp_raw);
    let cos_phi = select(
        dot(surf.n, l),
        clamp(dot(lp_raw, surf.v_perp) * inverseSqrt(lp_len2), -1.0, 1.0),
        (lp_len2 > 1e-6) && (surf.v_perp_valid > 0.5),
    );
    let cos_half_phi = sqrt(max(0.5 + 0.5 * cos_phi, 0.0));
    let sin_half_phi = sqrt(max(0.5 - 0.5 * cos_phi, 0.0));

    // Bravais effective refractive index in the azimuthal cross-section plane.
    let eta_prime = sqrt(max(surf.ior * surf.ior - sin_td * sin_td, 1.001)) / cos_td;
    let cos_theta_t = sqrt(max(1.0 - (sin_td * sin_td) / (surf.ior * surf.ior), 0.08));

    // Longitudinal Gaussians shifted by cuticle scale tilt: R (-2a), TT (+a), TRT (+4a).
    // Softly cap peak Gaussian density (`<= 4.2`) so ultra-smooth locks keep rich AgX chroma in
    // TRT instead of desaturating via HDR path-to-white.
    let m_r = min(
        marschner_gaussian_m(theta_h + 2.0 * surf.cuticle_tilt, surf.beta_m),
        5.2,
    );
    let m_tt = min(
        marschner_gaussian_m(theta_h - surf.cuticle_tilt, max(0.68 * surf.beta_m, 0.036)),
        4.4,
    );
    let m_trt = min(
        marschner_gaussian_m(
            theta_h - 4.0 * surf.cuticle_tilt,
            clamp(1.42 * surf.beta_m, 0.055, 0.85),
        ),
        3.8,
    );

    let ndotl = dot(surf.n, l);
    let front_wrap = clamp((ndotl + 0.18) / 1.18, 0.0, 1.0);
    let f0_v = vec3<f32>(surf.f0);

    // 1. R lobe: primary unabsorbed dielectric cuticle reflection (crisp white band toward root).
    let f_r = f_schlick(clamp(cos_td * cos_half_phi, 0.0, 1.0), f0_v);
    let n_r = 0.25 * cos_half_phi * cos_half_phi;
    let lobe_r = f_r * ((m_r * n_r * front_wrap * PI * 1.18) / cos2_td);

    // 2. TT lobe: forward-scattered internal chord transmission (backlit rim halo when ndotl < 0).
    let s_tt = max(0.78 * surf.beta_n, 0.085);
    let n_tt = (0.39894228 * 0.46 / s_tt)
        * exp(-0.5 * (cos_half_phi * cos_half_phi) / (s_tt * s_tt));
    let f_tt_in = f_schlick(clamp(cos_td * sin_half_phi, 0.0, 1.0), f0_v).x;
    let t_tt_fres = (1.0 - f_tt_in) * (1.0 - f_tt_in);
    let cos_gamma_tt = sqrt(
        max(1.0 - (cos_half_phi * cos_half_phi) / (eta_prime * eta_prime), 0.10),
    );
    let abs_tt = exp(-(1.50 * surf.sigma_a * cos_gamma_tt) / cos_theta_t);
    let back_vis = clamp((0.35 - ndotl) / 1.15, 0.0, 1.0);
    let lobe_tt = abs_tt * ((t_tt_fres * m_tt * n_tt * back_vis * 1.15) / cos2_td);

    // 3. TRT lobe: 2-chord pigment-saturated reflection + symmetric Marschner caustic glints.
    let h_c = sqrt(clamp((4.0 - eta_prime * eta_prime) / 3.0, 0.0, 0.96));
    let phi_c = abs(
        6.0 * asin(clamp(h_c / max(eta_prime, 1.01), -0.99, 0.99)) - 2.0 * asin(h_c),
    );
    let abs_phi = acos(cos_phi);
    let w_c = max(0.95 * surf.beta_n, 0.13);
    let d1 = abs_phi - phi_c;
    let d2 = abs_phi + phi_c;
    let caustic_glint = (0.39894228 / w_c)
        * (exp(-0.5 * (d1 * d1) / (w_c * w_c)) + exp(-0.5 * (d2 * d2) / (w_c * w_c)));
    let n_trt = 0.18 * cos_half_phi + 0.24 * caustic_glint;
    let cos_gamma_c = sqrt(max(1.0 - (h_c * h_c) / (eta_prime * eta_prime), 0.10));
    let cos_gamma_ic = sqrt(max(1.0 - h_c * h_c, 0.05));
    let f_trt_edge = f_schlick(clamp(cos_td * cos_gamma_ic, 0.0, 1.0), f0_v).x;
    let f_trt_int = f_schlick(clamp(cos_td * cos_gamma_c, 0.0, 1.0), f0_v).x;
    let trt_fres = (1.0 - f_trt_edge) * (1.0 - f_trt_edge) * (0.18 + 0.82 * f_trt_int);
    let abs_trt = exp(-(2.15 * surf.sigma_a * cos_gamma_c) / cos_theta_t);
    let lobe_trt = abs_trt * ((trt_fres * m_trt * n_trt * front_wrap * 2.10) / cos2_td);

    // 4. Dual-scattering multiple-bounce fiber body (Zinke 2008).
    let cos_ti = sqrt(max(1.0 - sin_ti * sin_ti, 0.02));
    let ms_wrap = (1.0 / PI)
        * (0.62 * cos_ti * front_wrap + 0.38 * clamp((ndotl + 0.30) / 1.30, 0.0, 1.0));
    let lobe_ms = surf.ms_albedo * (surf.multi_scatter * ms_wrap * 0.82);

    let cos_inc = max(cos_ti, 0.15);
    return (lobe_r + lobe_tt + lobe_trt + lobe_ms) * (radiance * cos_inc);
}
"#;

pub(super) const MARSCHNER_HAIR_FRAGMENT_HEAD_WGSL: &str = r#"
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
        var metallic = 0.0;
        var base_raw_roughness = clamp(in.dye_rough.w * roughness_sample.g, 0.04, 1.0);
        var base_clearcoat = 0.0;
        let rim_strength = max(in.mat_params.y, 0.0);
        let normal_scale = in.mat_params.w;
        let receive_shadow = (shadow_mode >= 0.5) && (u.counts.y > 0.0);
        let ao_intensity = in.ao_glint.x;
        let ao = clamp(mix(1.0, ao_sample.r, ao_intensity), 0.0, 1.0);

        let face_sign = select(-1.0, 1.0, front_facing);
        let geom_n = unit_world_n * face_sign;
        var extra_wetness = 0.0;
/*NORMAL*/
        let wetness_amount = clamp(
            decode_instance_wetness(in.emissive_fog_shadow_ao.y) + extra_wetness,
            0.0,
            1.0,
        );
        let n = mapped_n;
        let long_rough = specular_aa_roughness(
            mix(base_raw_roughness, base_raw_roughness * 0.45, wetness_amount),
            dn1 * 0.35,
            dn2 * 0.35,
        );
        let azim_rough = clamp(
            mix(in.hair_phys.y, in.hair_phys.y * 0.55, wetness_amount),
            0.04,
            1.0,
        );

        let v = normalize(u.camera_pos.xyz - in.world_pos);
        let ndotv = max(dot(n, v), 1e-4);

        let dir_raw = in.strand_tilt.xy;
        let dir_len2 = dot(dir_raw, dir_raw);
        let strand_uv_dir = select(
            vec2<f32>(1.0, 0.0),
            dir_raw * inverseSqrt(max(dir_len2, 1e-8)),
            dir_len2 > 1e-6,
        );
        let t_fiber = hair_tangent_direction(n, dp1, dp2, duv1, duv2, strand_uv_dir);

        let melanin = clamp(in.color_metallic.w, 0.0, 1.0);
        let melanin_redness = clamp(in.hair_phys.x, 0.0, 1.0);
        let multi_scatter = clamp(in.hair_phys.z, 0.0, 2.0);
        let hair_ior = clamp(in.hair_phys.w, 1.1, 2.2);
        let dye_color = clamp(in.dye_rough.rgb, vec3<f32>(0.001), vec3<f32>(1.0));
        let cuticle_tilt = in.strand_tilt.z;

        let surf = build_marschner_hair_surface(
            n, v, t_fiber, albedo, melanin, melanin_redness, dye_color,
            long_rough, azim_rough, cuticle_tilt, hair_ior, multi_scatter,
        );

        let env_scale = max(u.env_params.x, 0.0);
        let rim_global = max(u.env_params.y, 0.0);
        let studio_fill = max(u.irr_fog.z, 0.0);

        var lo = baked_diffuse(
            lightmap_sample, surf.ms_albedo * ao, in.world_pos, n, geom_n,
        ) + in.color_metallic.rgb * emissive_sample.rgb * (glow * 1.15);

        let rim_factor = rim_strength * rim_global * studio_fill;
        if (rim_factor > 0.0) {
            let rim_om = max(1.0 - ndotv, 0.0);
            lo += pow(rim_om, 3.4) * (rim_factor * 0.42)
                * mix(vec3<f32>(0.72, 0.78, 0.90), surf.ms_albedo, 0.70) * ao;
        }

        var hemi_extra = vec3<f32>(0.0);
        var primary_key_dir = normalize(vec3<f32>(-0.45, 0.78, 0.72));
        var primary_key_tint = vec3<f32>(1.0);
        var found_dir = false;
"#;

pub(super) const MARSCHNER_HAIR_LIGHT_BODY_WGSL: &str = r#"            let light = u.lights[i];
            let pos_kind = light.pos_kind;
            let kind = pos_kind.w;

            if (kind < 0.5) {
                let l = light.dir_range.xyz;
                let color_int = light.color_intensity;
                let l_color = color_int.rgb;
                let l_intensity = color_int.w;
                if (!found_dir) {
                    primary_key_dir = l;
                    primary_key_tint = l_color;
                    found_dir = true;
                }
                if (l_intensity <= 0.0) {
                    continue;
                }
                let spot_shadow = light.spot_shadow;
                var shadow = 1.0;
                if (receive_shadow && (spot_shadow.z >= -0.25)) {
                    let s_n = select(geom_n, -geom_n, dot(geom_n, l) < 0.0);
                    let base_slot = u32(spot_shadow.z + 0.5);
                    let cascades = clamp(u32(spot_shadow.x + 0.5), 1u, 4u);
                    if (cascades > 1u) {
                        shadow = sample_csm_shadow_pcf(
                            base_slot, cascades, in.world_pos, s_n, l,
                            spot_shadow.w, in.clip_pos.xy,
                        );
                    } else {
                        shadow = sample_shadow_pcf(
                            base_slot, in.world_pos, s_n, l,
                            spot_shadow.w, in.clip_pos.xy,
                        );
                    }
                    shadow_mask *= shadow;
                    if (shadow <= 0.0) {
                        continue;
                    }
                }
                let rad = vec3<f32>(1.0, 0.97, 0.92) * l_color * (l_intensity * 2.35 * shadow);
                lo += eval_marschner_hair_direct(surf, l, rad);
            } else if (kind < 1.5) {
                let to_light = pos_kind.xyz - in.world_pos;
                let dr = light.dir_range;
                let dist2 = dot(to_light, to_light);
                if (dist2 >= dr.x) {
                    continue;
                }
                let inv_dist = inverseSqrt(max(dist2, 1e-8));
                let r2 = dist2 * dr.y;
                let win = 1.0 - r2 * r2;
                let atten = min(inv_dist * inv_dist, 25.0) * (win * win);
                let l = to_light * inv_dist;
                let spot_shadow = light.spot_shadow;
                var shadow = 1.0;
                if (receive_shadow && (spot_shadow.z >= -0.25)) {
                    let s_n = select(geom_n, -geom_n, dot(geom_n, l) < 0.0);
                    shadow = sample_point_shadow_pcf(
                        u32(spot_shadow.z + 0.5), pos_kind.xyz, in.world_pos, s_n, l,
                        spot_shadow.w, in.clip_pos.xy,
                    );
                    shadow_mask *= shadow;
                    if (shadow <= 0.0) {
                        continue;
                    }
                }
                let rad = light.color_intensity.rgb * (dr.z * atten * shadow);
                lo += eval_marschner_hair_direct(surf, l, rad);
            } else if (kind < 2.5) {
                let to_light = pos_kind.xyz - in.world_pos;
                let dir_range = light.dir_range;
                let range = dir_range.w;
                let dist2 = dot(to_light, to_light);
                if ((range > 0.0) && (dist2 >= range * range)) {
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
                let atten = point_attenuation_inv(dist2, inv_dist, range);
                let cos_inner = spot_shadow.x;
                let cone = smoothstep(cos_outer, max(cos_inner, cos_outer + 1e-4), cos_theta);
                if (atten * cone <= 0.0) {
                    continue;
                }
                var shadow = 1.0;
                if (receive_shadow && (spot_shadow.z >= -0.25)) {
                    let s_n = select(geom_n, -geom_n, dot(geom_n, l) < 0.0);
                    shadow = sample_shadow_pcf(
                        u32(spot_shadow.z + 0.5), in.world_pos, s_n, l,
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
                lo += eval_marschner_hair_direct(surf, l, rad);
            } else if (kind < 3.5) {
                let color_int = light.color_intensity;
                if (color_int.w > 0.0) {
                    let hemi_t = dot(n, light.dir_range.xyz) * 0.5 + 0.5;
                    hemi_extra += mix(light.spot_shadow.rgb, color_int.rgb, hemi_t) * color_int.w;
                }
            } else {
                let color_int = light.color_intensity;
                if (color_int.w > 0.0) {
                    let rel = pos_kind.xyz - in.world_pos;
                    let dist2 = max(dot(rel, rel), 0.16);
                    let l_area = rel * inverseSqrt(dist2);
                    let area_rad = color_int.rgb * (color_int.w / (1.0 + 0.35 * dist2));
                    lo += eval_marschner_hair_direct(surf, l_area, area_rad);
                }
            }
"#;

pub(super) const MARSCHNER_HAIR_POINT_BODY_WGSL: &str = r#"                        let to_light = u.lights[i].pos_kind.xyz - in.world_pos;
                        let dr = u.lights[i].dir_range;
                        let dist2 = dot(to_light, to_light);
                        if (dist2 >= dr.x) {
                            continue;
                        }
                        let inv_dist = inverseSqrt(max(dist2, 1e-8));
                        let r2 = dist2 * dr.y;
                        let win = 1.0 - r2 * r2;
                        let atten = min(inv_dist * inv_dist, 25.0) * (win * win);
                        let l = to_light * inv_dist;
                        let rad = u.lights[i].color_intensity.rgb * (dr.z * atten);
                        lo += eval_marschner_hair_direct(surf, l, rad);
"#;

pub(super) const MARSCHNER_HAIR_FRAGMENT_MID_WGSL: &str = r#"
        var post_direct = vec3<f32>(0.0);
        if ((rim_global > 0.0) && (env_scale > 0.0) && (studio_fill > 0.0)) {
            let fill_dir = normalize(vec3<f32>(-primary_key_dir.x * 0.8, 0.35, -primary_key_dir.z * 0.9));
            let fill_rad = vec3<f32>(0.72, 0.82, 1.0) * (rim_global * 1.10 * env_scale * studio_fill);
            post_direct += eval_marschner_hair_direct(surf, fill_dir, fill_rad);
        }

        // Anisotropic bent reflection normal (Kajiya-Kay / McAuley) shifted for R and TRT IBL.
        let cross_tv = cross(surf.t, v);
        let aniso_n_raw = cross(cross_tv, surf.t);
        let aniso_len2 = dot(aniso_n_raw, aniso_n_raw);
        let fiber_n = select(n, aniso_n_raw * inverseSqrt(max(aniso_len2, 1e-8)), aniso_len2 > 1e-6);
        let bent_r_n = normalize(mix(fiber_n, n, surf.beta_m * 0.40) - surf.t * (2.0 * surf.cuticle_tilt));
        let bent_trt_n = normalize(mix(fiber_n, n, surf.beta_m * 0.60) + surf.t * (4.0 * surf.cuticle_tilt));
        let refl_r = reflect(-v, bent_r_n);
        let refl_trt = reflect(-v, bent_trt_n);

        let f_env_r = f_schlick(max(dot(bent_r_n, v), 0.0), vec3<f32>(surf.f0));
        let trt_env_tint = exp(-2.3 * surf.sigma_a) * 0.18;
        let ibl_intensity = u.ibl_params.x;
        var ambient_diff = vec3<f32>(0.0);
        var env_spec = vec3<f32>(0.0);

        if (ibl_intensity > 0.0) {
            let rot_n = rotate_env_y(n, u.ibl_params.y, u.ibl_params.z);
            let rot_r = rotate_env_y(refl_r, u.ibl_params.y, u.ibl_params.z);
            let rot_trt = rotate_env_y(refl_trt, u.ibl_params.y, u.ibl_params.z);
            let irradiance = textureSampleLevel(ibl_irradiance, ibl_sampler, rot_n, 0.0).rgb * ibl_intensity;
            let pref_r = textureSampleLevel(ibl_prefiltered, ibl_sampler, rot_r, clamp(surf.beta_m * 10.0, 0.4, 4.8)).rgb * ibl_intensity;
            let pref_trt = textureSampleLevel(ibl_prefiltered, ibl_sampler, rot_trt, clamp(surf.beta_m * 14.0, 0.8, 5.0)).rgb * ibl_intensity;

            ambient_diff = surf.ms_albedo * (0.26 + 0.50 * surf.multi_scatter)
                * (irradiance + u.ambient.rgb * u.ambient.w + hemi_extra) * ao;
            env_spec = (pref_r * f_env_r * 0.40 + pref_trt * trt_env_tint * 0.65) * ao;
        } else {
            let hemi = mix(vec3<f32>(0.32, 0.30, 0.28), vec3<f32>(0.88, 0.92, 1.0), n.y * 0.5 + 0.5);
            ambient_diff = surf.ms_albedo * (0.26 + 0.50 * surf.multi_scatter)
                * (hemi * u.ambient.rgb * u.ambient.w + hemi_extra) * ao;
            let env_r = studio_env(refl_r, primary_key_dir, primary_key_tint, surf.beta_m);
            let env_trt = studio_env(refl_trt, primary_key_dir, primary_key_tint, min(surf.beta_m * 1.4, 1.0));
            env_spec = (env_r * f_env_r * 0.40 + env_trt * trt_env_tint * 0.65) * (env_scale * ao);
        }

        lo += ambient_diff + env_spec + post_direct;
"#;
