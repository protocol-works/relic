//! Snell-refracted cornea, anterior-chamber recessed iris parallax, dilated pupil, radial stroma,
//! concave iris bowl caustic, and wet sclera meniscus WGSL chunks for
//! [`crate::mesh::MeshShadingProfile::CorneaEye`].

pub(super) const CORNEA_EYE_VERTEX_WGSL: &str = r#"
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
    @location(12) inst_volume_iridescence: vec4<f32>,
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
    @location(6) @interpolate(flat) eye_geom: vec4<f32>,
    @location(7) @interpolate(flat) iris_inner_caustic: vec4<f32>,
    @location(8) @interpolate(flat) packed_cutoff: f32,
    @location(9) lightmap_uv: vec2<f32>,
    @location(10) @interpolate(flat) iris_outer_depth: vec4<f32>,
    @location(11) @interpolate(flat) eye_rot: vec4<f32>,
    @location(12) local_pos_ao: vec4<f32>,
};

@vertex
fn vs_main(v: VertIn) -> VertOut {
    let scaled = v.pos * v.inst_scale_fog.xyz;
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);
    let safe_scale = max(abs(v.inst_scale_fog.xyz), vec3<f32>(1e-5));
    let local_normal = decode_oct_normal(v.normal_oct);
    let world_normal = normalize(quat_rotate(v.inst_rot, local_normal / safe_scale));
    let pos_len2 = dot(v.pos, v.pos);
    let local_unit = select(
        local_normal,
        v.pos * inverseSqrt(max(pos_len2, 1e-8)),
        pos_len2 > 1e-8,
    );
    let ao_val = unpack_ao_glint(v.inst_shadow_flags.y).x;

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
    out.eye_geom = v.inst_physical;
    out.iris_inner_caustic = v.inst_sheen;
    out.packed_cutoff = v.inst_shadow_flags.z;
    out.lightmap_uv = lightmap_atlas_uv(v.lightmap_uv, v.inst_lightmap);
    out.iris_outer_depth = v.inst_volume_iridescence;
    out.eye_rot = v.inst_rot;
    out.local_pos_ao = vec4<f32>(local_unit, ao_val);
    return out;
}
"#;

pub(super) const CORNEA_EYE_BRDF_WGSL: &str = r#"
fn specular_aa_roughness(raw_roughness: f32, dn1: vec3<f32>, dn2: vec3<f32>) -> f32 {
    let kernel_alpha2 = min(0.5 * (dot(dn1, dn1) + dot(dn2, dn2)), 0.18);
    if (kernel_alpha2 <= 1e-8) {
        return raw_roughness;
    }
    let alpha = raw_roughness * raw_roughness;
    return clamp(sqrt(sqrt(alpha * alpha + kernel_alpha2)), 0.02, 1.0);
}

fn eye_hash2(p: vec2<f32>) -> f32 {
    let h = dot(p, vec2<f32>(127.1, 311.7));
    return fract(sin(h) * 43758.5453);
}

fn eye_value_noise2(p: vec2<f32>) -> f32 {
    let ip = floor(p);
    let fp = p - ip;
    let s = fp * fp * (vec2<f32>(3.0) - 2.0 * fp);
    let n00 = eye_hash2(ip);
    let n10 = eye_hash2(ip + vec2<f32>(1.0, 0.0));
    let n01 = eye_hash2(ip + vec2<f32>(0.0, 1.0));
    let n11 = eye_hash2(ip + vec2<f32>(1.0, 1.0));
    return mix(mix(n00, n10, s.x), mix(n01, n11, s.x), s.y);
}

// Seam-free polar radial iris stroma fibers, collarette ring, crypt shadows, and limbus darkening.
fn eval_procedural_iris_albedo(
    iris_q: vec2<f32>,
    pupil_r: f32,
    inner_color: vec3<f32>,
    outer_color: vec3<f32>,
    limbus_darkness: f32,
) -> vec4<f32> {
    let r_norm = length(iris_q);
    let pupil_mask = smoothstep(pupil_r - 0.012, pupil_r + 0.020, r_norm);
    let unit_dir = select(
        vec2<f32>(1.0, 0.0),
        iris_q / max(r_norm, 1e-4),
        r_norm > 1e-4,
    );
    let theta = atan2(unit_dir.y, unit_dir.x);

    // Accordion stroma stretch coordinate `0..1` from dilated pupil margin to limbus.
    let t_stroma = clamp((r_norm - pupil_r) / max(1.0 - pupil_r, 0.08), 0.0, 1.0);

    // Seamless 2D polar noise on `(cos(theta), sin(theta))` avoids any atan2 branch-cut seam.
    let wobble = (eye_value_noise2(unit_dir * 7.5 + vec2<f32>(t_stroma * 3.2)) - 0.5) * 0.14;
    let f_coarse = 0.5 + 0.5 * sin((theta + wobble) * 52.0);
    let f_fine = 0.5 + 0.5 * cos((theta - wobble * 0.65) * 108.0 + 1.1);
    let f_micro = eye_value_noise2(unit_dir * 26.0 + vec2<f32>(t_stroma * 5.0));
    let fiber = clamp(0.46 * f_coarse + 0.34 * f_fine + 0.20 * f_micro, 0.0, 1.0);

    // Jagged collarette ridge around `t_stroma ~ 0.29` + dark Fuchs' crypts.
    let collar_jitter = (eye_value_noise2(unit_dir * 9.0 + vec2<f32>(4.7, 1.9)) - 0.5) * 0.09;
    let collar_pos = 0.29 + collar_jitter;
    let collar_ridge = exp(-48.0 * (t_stroma - collar_pos) * (t_stroma - collar_pos));
    let crypt_noise = eye_value_noise2(unit_dir * 13.5 + vec2<f32>(t_stroma * 8.0, 2.3));
    let crypt_cavity = smoothstep(0.60, 0.88, crypt_noise)
        * exp(-14.0 * (t_stroma - 0.36) * (t_stroma - 0.36));

    // Blend from warm/vivid peripupillary & collarette pigment to deeper outer ciliary stroma,
    // clamping linear reflectance <= 0.80 so HDR post-FX bloom never bleeds into the black pupil.
    let zone_t = smoothstep(collar_pos - 0.08, 0.86, t_stroma);
    var pigment = mix(inner_color, outer_color, zone_t);
    pigment = mix(pigment, inner_color * 1.24 + vec3<f32>(0.03, 0.02, 0.01), collar_ridge * 0.65);
    pigment *= (0.46 + 0.74 * fiber) * (1.0 - 0.56 * crypt_cavity);

    // Peripupillary ruff darkening right at the sphincter edge + corneoscleral limbal ring.
    let ruff = 0.42 + 0.58 * smoothstep(0.0, 0.065, t_stroma);
    let limbus_ring = smoothstep(0.71, 0.99, r_norm);
    let limbus_atten = 1.0 - clamp(limbus_darkness, 0.0, 1.0) * 0.88 * limbus_ring;
    pigment = clamp(pigment * ruff * limbus_atten, vec3<f32>(0.0), vec3<f32>(0.80));

    return vec4<f32>(pigment, pupil_mask);
}

struct CorneaEyeSurface {
    n_outer: vec3<f32>,
    n_sclera: vec3<f32>,
    n_iris: vec3<f32>,
    v: vec3<f32>,
    eye_right: vec3<f32>,
    eye_up: vec3<f32>,
    eye_fwd: vec3<f32>,
    sclera_albedo: vec3<f32>,
    iris_albedo: vec3<f32>,
    iris_q: vec2<f32>,
    pupil_r: f32,
    pupil_mask: f32,
    cornea_blend: f32,
    meniscus_ring: f32,
    cornea_f0: f32,
    cornea_a2: f32,
    cornea_k: f32,
    sclera_a2: f32,
    sclera_k: f32,
    ndotv_outer: f32,
    ndotv_sclera: f32,
    caustic_intensity: f32,
};

fn ggx_spec_scalar(ndoth: f32, ndotv: f32, ndotl: f32, a2: f32, k: f32) -> f32 {
    let omk = 1.0 - k;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let vis_v = (a2 * (0.25 / PI)) / max(ndotv * omk + k, 1e-5);
    return vis_v / max((denom * denom) * (ndotl * omk + k), 1e-12);
}

fn eval_cornea_eye_direct(
    surf: CorneaEyeSurface,
    l: vec3<f32>,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let h_outer = normalize(surf.v + l);
    let vdoth_outer = max(dot(surf.v, h_outer), 0.0);

    // 1. Sclera subsurface-wrapped diffuse + wet tear-film / limbal meniscus specular.
    let ndotl_s = dot(surf.n_sclera, l);
    var sclera_lit = vec3<f32>(0.0);
    if (ndotl_s > -0.35) {
        let wrap = clamp((ndotl_s + 0.30) / 1.30, 0.0, 1.0);
        let sss_tint = mix(vec3<f32>(0.94, 0.42, 0.34), vec3<f32>(1.0), clamp(ndotl_s * 1.4, 0.0, 1.0));
        let f_s = f_schlick(vdoth_outer, vec3<f32>(0.028 + 0.020 * surf.meniscus_ring));
        let diff_s = (vec3<f32>(1.0) - f_s) * surf.sclera_albedo * sss_tint * ((1.0 / PI) * wrap);
        var spec_s = vec3<f32>(0.0);
        if (ndotl_s > 0.0) {
            let h_s = normalize(surf.v + l);
            let ndoth_s = max(dot(surf.n_sclera, h_s), 0.0);
            let s_a2 = mix(surf.sclera_a2, surf.cornea_a2 * 1.25, surf.meniscus_ring);
            let s_k = mix(surf.sclera_k, surf.cornea_k, surf.meniscus_ring);
            spec_s = f_s * ggx_spec_scalar(ndoth_s, surf.ndotv_sclera, ndotl_s, s_a2, s_k) * ndotl_s;
        }
        sclera_lit = (diff_s + spec_s) * radiance;
    }

    // 2. Corneal dome + refracted interior iris stroma + focused concave bowl caustic.
    var cornea_lit = vec3<f32>(0.0);
    if (surf.cornea_blend > 1e-4) {
        let f_c = f_schlick(vdoth_outer, vec3<f32>(surf.cornea_f0));
        let ndotl_c = max(dot(surf.n_outer, l), 0.0);
        var spec_c = vec3<f32>(0.0);
        if (ndotl_c > 0.0) {
            let ndoth_c = max(dot(surf.n_outer, h_outer), 0.0);
            spec_c = f_c
                * ggx_spec_scalar(ndoth_c, surf.ndotv_outer, ndotl_c, surf.cornea_a2, surf.cornea_k)
                * ndotl_c;
        }

        let fwd_l = dot(surf.eye_fwd, l);
        var interior = vec3<f32>(0.0);
        if ((fwd_l > -0.25) && (surf.pupil_mask > 1e-4)) {
            let ndotl_iris = clamp((dot(surf.n_iris, l) + 0.20) / 1.20, 0.0, 1.0);
            let dome_trans = clamp(fwd_l + 0.25, 0.0, 1.0);

            // Opposite-side refractive corneal lens caustic focused onto the concave iris bowl.
            let l_xy = vec2<f32>(dot(l, surf.eye_right), dot(l, surf.eye_up));
            let l_lat = length(l_xy);
            let focus_q = -l_xy * 0.56;
            let dq = surf.iris_q - focus_q;
            let r_norm = length(surf.iris_q);
            let caustic_spot = exp(-3.6 * dot(dq, dq));
            let caustic_ring = smoothstep(surf.pupil_r - 0.01, surf.pupil_r + 0.13, r_norm)
                * (1.0 - smoothstep(0.76, 0.99, r_norm));
            let caustic = surf.caustic_intensity
                * caustic_spot
                * caustic_ring
                * smoothstep(0.05, 0.38, l_lat)
                * dome_trans;

            let iris_radiance = surf.iris_albedo
                * (((1.0 / PI) * ndotl_iris * dome_trans) + caustic * 1.38)
                + surf.iris_albedo * vec3<f32>(1.15, 1.06, 0.88) * (caustic * 0.22);
            interior = iris_radiance * surf.pupil_mask * (vec3<f32>(1.0) - f_c);
        }
        cornea_lit = (interior + spec_c) * radiance;
    }

    return mix(sclera_lit, cornea_lit, surf.cornea_blend);
}
"#;

pub(super) const CORNEA_EYE_FRAGMENT_HEAD_WGSL: &str = r#"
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
        var base_raw_roughness = clamp(in.mat_params.x * roughness_sample.g, 0.04, 1.0);
        var base_clearcoat = 1.0;
        let rim_strength = max(in.mat_params.y, 0.0);
        let normal_scale = in.mat_params.w;
        let receive_shadow = (shadow_mode >= 0.5) && (u.counts.y > 0.0);
        let ao_intensity = in.local_pos_ao.w;
        let ao = clamp(mix(1.0, ao_sample.r, ao_intensity), 0.0, 1.0);

        let face_sign = select(-1.0, 1.0, front_facing);
        let geom_n = unit_world_n * face_sign;
        var extra_wetness = 0.0;
/*NORMAL*/
        let wetness = clamp(in.color_metallic.w + extra_wetness, 0.0, 1.0);
        let v = normalize(u.camera_pos.xyz - in.world_pos);

        // Local eyeball orthonormal optical frame (`+Z` = corneal apex / visual axis).
        let q_rot = normalize(in.eye_rot);
        let eye_right = quat_rotate(q_rot, vec3<f32>(1.0, 0.0, 0.0));
        let eye_up = quat_rotate(q_rot, vec3<f32>(0.0, 1.0, 0.0));
        let eye_fwd = quat_rotate(q_rot, vec3<f32>(0.0, 0.0, 1.0));

        let p_loc = normalize(in.local_pos_ao.xyz);
        let r_trans = length(p_loc.xy);

        let pupil_r = clamp(in.eye_geom.x, 0.08, 0.45);
        let iris_radius = clamp(in.eye_geom.y, 0.15, 0.75);
        let limbus_darkness = clamp(in.eye_geom.z, 0.0, 1.0);
        let cornea_ior = clamp(in.eye_geom.w, 1.0, 1.8);
        let iris_inner = max(in.iris_inner_caustic.rgb, vec3<f32>(0.0));
        let caustic_intensity = clamp(in.iris_inner_caustic.w, 0.0, 2.5);
        let iris_outer = max(in.iris_outer_depth.rgb, vec3<f32>(0.0));
        let iris_depth = clamp(in.iris_outer_depth.w, 0.0, 0.45);

        // Smooth corneal dome mask (`p_loc.z > 0` and `r_trans < iris_radius`) + wet limbal meniscus.
        let front_hemi = smoothstep(0.0, 0.12, p_loc.z);
        let cornea_blend = front_hemi
            * (1.0 - smoothstep(iris_radius - 0.018, iris_radius + 0.016, r_trans));
        let meniscus_ring = front_hemi
            * smoothstep(iris_radius - 0.025, iris_radius + 0.008, r_trans)
            * (1.0 - smoothstep(iris_radius + 0.012, iris_radius + 0.10, r_trans))
            * wetness;

        // Anatomical steeper corneal dome normal (~7.8 mm radius vs 12.2 mm scleral globe).
        let dome_xy = p_loc.xy * (1.38 / max(iris_radius / 0.46, 0.65));
        let dome_z = sqrt(max(1.0 - min(dot(dome_xy, dome_xy), 0.86), 0.14));
        let cornea_world_n = normalize(
            eye_right * dome_xy.x + eye_up * dome_xy.y + eye_fwd * dome_z,
        );
        let n_outer = normalize(mix(mapped_n, cornea_world_n, cornea_blend * 0.82));
        let n_sclera = mapped_n;

        // Snell's law view-ray refraction into the aqueous humor (`eta = 1.0 / cornea_ior`) and
        // exact ray-plane intersection against the recessed iris plane pinned at the limbus.
        let eta = 1.0 / max(cornea_ior, 1.0);
        let raw_refr = refract(-v, n_outer, eta);
        let refr_world = select(-v, normalize(raw_refr), dot(raw_refr, raw_refr) > 1e-6);
        let d_loc = vec3<f32>(
            dot(refr_world, eye_right),
            dot(refr_world, eye_up),
            dot(refr_world, eye_fwd),
        );
        let z_limbus = sqrt(max(1.0 - iris_radius * iris_radius, 0.04));
        let dome_arch = max(1.0 - z_limbus, 0.04);
        let h_chamber = max(p_loc.z - z_limbus, 0.0) * (1.0 + iris_depth / dome_arch);
        let t_hit = h_chamber / max(-d_loc.z, 0.14);
        let u_iris = p_loc.xy + d_loc.xy * t_hit;
        let iris_q = u_iris / max(iris_radius, 0.05);

        // Concave iris bowl normal tilting inward toward the visual axis for opposite-side lighting.
        let n_iris = normalize(
            eye_fwd - eye_right * (iris_q.x * 0.56) - eye_up * (iris_q.y * 0.56),
        );

        var iris_eval = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        if (cornea_blend > 1e-4) {
            iris_eval = eval_procedural_iris_albedo(
                iris_q, pupil_r, iris_inner, iris_outer, limbus_darkness,
            );
        }

        // Subtle organic episcleral peripheral warmth around the outer globe.
        let sclera_periph = clamp((r_trans - iris_radius) / max(1.0 - iris_radius, 0.2), 0.0, 1.0);
        let vein_noise = eye_value_noise2(p_loc.xy * 18.0 + vec2<f32>(p_loc.z * 5.0));
        let vein_warmth = mix(
            vec3<f32>(1.0),
            vec3<f32>(0.99, 0.90, 0.88),
            smoothstep(0.18, 0.85, sclera_periph) * (0.45 + 0.55 * vein_noise),
        );
        let sclera_albedo = albedo * vein_warmth;

        let cornea_rough = specular_aa_roughness(
            mix(0.10, 0.022, wetness),
            dn1 * 0.22,
            dn2 * 0.22,
        );
        let sclera_rough = specular_aa_roughness(
            mix(max(base_raw_roughness, 0.28), 0.085, wetness),
            dn1,
            dn2,
        );
        let c_alpha = max(cornea_rough * cornea_rough, 0.0005);
        let s_alpha = max(sclera_rough * sclera_rough, 0.002);
        let c_r1 = cornea_rough + 1.0;
        let s_r1 = sclera_rough + 1.0;
        let ior_r = (cornea_ior - 1.0) / (cornea_ior + 1.0);
        let cornea_f0 = mix(ior_r * ior_r, 0.036, wetness * 0.65);

        let ndotv_outer = max(dot(n_outer, v), 1e-4);
        let ndotv_sclera = max(dot(n_sclera, v), 1e-4);

        var surf: CorneaEyeSurface;
        surf.n_outer = n_outer;
        surf.n_sclera = n_sclera;
        surf.n_iris = n_iris;
        surf.v = v;
        surf.eye_right = eye_right;
        surf.eye_up = eye_up;
        surf.eye_fwd = eye_fwd;
        surf.sclera_albedo = sclera_albedo;
        surf.iris_albedo = iris_eval.rgb;
        surf.iris_q = iris_q;
        surf.pupil_r = pupil_r;
        surf.pupil_mask = iris_eval.w;
        surf.cornea_blend = cornea_blend;
        surf.meniscus_ring = meniscus_ring;
        surf.cornea_f0 = cornea_f0;
        surf.cornea_a2 = c_alpha * c_alpha;
        surf.cornea_k = (c_r1 * c_r1) * 0.125;
        surf.sclera_a2 = s_alpha * s_alpha;
        surf.sclera_k = (s_r1 * s_r1) * 0.125;
        surf.ndotv_outer = ndotv_outer;
        surf.ndotv_sclera = ndotv_sclera;
        surf.caustic_intensity = caustic_intensity;

        let n = n_outer;
        let ndotv = ndotv_outer;
        let env_scale = max(u.env_params.x, 0.0);
        let rim_global = max(u.env_params.y, 0.0);
        let studio_fill = max(u.irr_fog.z, 0.0);

        let visible_base = mix(sclera_albedo, iris_eval.rgb * iris_eval.w, cornea_blend);
        var lo = baked_diffuse(
            lightmap_sample, visible_base * ao, in.world_pos, n_outer, geom_n,
        ) + in.color_metallic.rgb * emissive_sample.rgb * (glow * 1.15);

        var hemi_extra = vec3<f32>(0.0);
        var primary_key_dir = normalize(vec3<f32>(-0.45, 0.78, 0.72));
        var primary_key_tint = vec3<f32>(1.0);
        var found_dir = false;
"#;

pub(super) const CORNEA_EYE_LIGHT_BODY_WGSL: &str = r#"            let light = u.lights[i];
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
                if ((l_intensity <= 0.0) || (dot(n_outer, l) <= -0.35)) {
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
                lo += eval_cornea_eye_direct(surf, l, rad);
            } else if (kind < 1.5) {
                let to_light = pos_kind.xyz - in.world_pos;
                let dr = light.dir_range;
                let dist2 = dot(to_light, to_light);
                if (dist2 >= dr.x) {
                    continue;
                }
                let inv_dist = inverseSqrt(max(dist2, 1e-8));
                let l = to_light * inv_dist;
                if (dot(n_outer, l) <= -0.35) {
                    continue;
                }
                let r2 = dist2 * dr.y;
                let win = 1.0 - r2 * r2;
                let atten = min(inv_dist * inv_dist, 25.0) * (win * win);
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
                lo += eval_cornea_eye_direct(surf, l, rad);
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
                if ((cos_theta <= cos_outer) || (dot(n_outer, l) <= -0.35)) {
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
                lo += eval_cornea_eye_direct(surf, l, rad);
            } else if (kind < 3.5) {
                let color_int = light.color_intensity;
                if (color_int.w > 0.0) {
                    let hemi_t = dot(n_outer, light.dir_range.xyz) * 0.5 + 0.5;
                    hemi_extra += mix(light.spot_shadow.rgb, color_int.rgb, hemi_t) * color_int.w;
                }
            } else {
                let color_int = light.color_intensity;
                if (color_int.w > 0.0) {
                    let rel = pos_kind.xyz - in.world_pos;
                    let dist2 = max(dot(rel, rel), 0.16);
                    let l_area = rel * inverseSqrt(dist2);
                    let area_rad = color_int.rgb * (color_int.w / (1.0 + 0.35 * dist2));
                    lo += eval_cornea_eye_direct(surf, l_area, area_rad);
                }
            }
"#;

pub(super) const CORNEA_EYE_POINT_BODY_WGSL: &str = r#"                        let to_light = u.lights[i].pos_kind.xyz - in.world_pos;
                        let dr = u.lights[i].dir_range;
                        let dist2 = dot(to_light, to_light);
                        if (dist2 >= dr.x) {
                            continue;
                        }
                        let inv_dist = inverseSqrt(max(dist2, 1e-8));
                        let l = to_light * inv_dist;
                        if (dot(surf.n_outer, l) <= -0.35) {
                            continue;
                        }
                        let r2 = dist2 * dr.y;
                        let win = 1.0 - r2 * r2;
                        let atten = min(inv_dist * inv_dist, 25.0) * (win * win);
                        let rad = u.lights[i].color_intensity.rgb * (dr.z * atten);
                        lo += eval_cornea_eye_direct(surf, l, rad);
"#;

pub(super) const CORNEA_EYE_FRAGMENT_MID_WGSL: &str = r#"
        var post_direct = vec3<f32>(0.0);
        if ((rim_global > 0.0) && (env_scale > 0.0) && (studio_fill > 0.0)) {
            let fill_dir = normalize(vec3<f32>(-primary_key_dir.x * 0.8, 0.35, -primary_key_dir.z * 0.9));
            let fill_rad = vec3<f32>(0.72, 0.82, 1.0) * (rim_global * 1.15 * env_scale * studio_fill);
            post_direct += eval_cornea_eye_direct(surf, fill_dir, fill_rad);
        }

        let refl_outer = reflect(-v, surf.n_outer);
        let refl_sclera = reflect(-v, surf.n_sclera);
        let f_cornea_env = f_schlick(surf.ndotv_outer, vec3<f32>(surf.cornea_f0));
        let f_sclera_env = f_schlick(
            surf.ndotv_sclera,
            vec3<f32>(0.028 + 0.022 * surf.meniscus_ring),
        );
        let eff_sclera_rough = mix(sclera_rough, cornea_rough, surf.meniscus_ring);
        // Dark-camera / photographer lens occlusion at normal corneal incidence so the dilated
        // pupil stays deep velvet-black while off-axis softbox catchlights and grazing Fresnel
        // reflections gleam at full intensity.
        let grazing_c = pow5(clamp(1.0 - surf.ndotv_outer, 0.0, 1.0));
        let pupil_atten = 0.06 + 0.22 * surf.pupil_mask + 0.72 * grazing_c;
        let ibl_intensity = u.ibl_params.x;
        var ambient_diff = vec3<f32>(0.0);
        var env_spec = vec3<f32>(0.0);

        if (ibl_intensity > 0.0) {
            let rot_n = rotate_env_y(surf.n_outer, u.ibl_params.y, u.ibl_params.z);
            let rot_rc = rotate_env_y(refl_outer, u.ibl_params.y, u.ibl_params.z);
            let rot_rs = rotate_env_y(refl_sclera, u.ibl_params.y, u.ibl_params.z);
            let irradiance = textureSampleLevel(ibl_irradiance, ibl_sampler, rot_n, 0.0).rgb * ibl_intensity;
            let pref_c_raw = textureSampleLevel(ibl_prefiltered, ibl_sampler, rot_rc, cornea_rough * 5.0).rgb * ibl_intensity;
            let pref_s = textureSampleLevel(ibl_prefiltered, ibl_sampler, rot_rs, eff_sclera_rough * 5.0).rgb * ibl_intensity;

            let env_irrad = irradiance + u.ambient.rgb * u.ambient.w + hemi_extra;
            let diff_s = (vec3<f32>(1.0) - f_sclera_env) * surf.sclera_albedo * env_irrad;
            let diff_c = (vec3<f32>(1.0) - f_cornea_env) * surf.iris_albedo * surf.pupil_mask * env_irrad;
            ambient_diff = mix(diff_s, diff_c, surf.cornea_blend) * ao;

            let catchlight_ibl = max(pref_c_raw - vec3<f32>(0.85 * ibl_intensity), vec3<f32>(0.0)) * 1.45;
            let pref_c = catchlight_ibl + pref_c_raw * pupil_atten;
            env_spec = mix(pref_s * f_sclera_env, pref_c * f_cornea_env, surf.cornea_blend) * ao;
        } else {
            let hemi = mix(vec3<f32>(0.32, 0.30, 0.28), vec3<f32>(0.88, 0.92, 1.0), surf.n_outer.y * 0.5 + 0.5);
            let env_irrad = hemi * u.ambient.rgb * u.ambient.w + hemi_extra;
            let diff_s = (vec3<f32>(1.0) - f_sclera_env) * surf.sclera_albedo * env_irrad;
            let diff_c = (vec3<f32>(1.0) - f_cornea_env) * surf.iris_albedo * surf.pupil_mask * env_irrad;
            ambient_diff = mix(diff_s, diff_c, surf.cornea_blend) * ao;

            let env_c_raw = studio_env(refl_outer, primary_key_dir, primary_key_tint, cornea_rough);
            let catchlight_c = max(env_c_raw - vec3<f32>(0.55), vec3<f32>(0.0)) * 1.45;
            let env_c = catchlight_c + env_c_raw * pupil_atten;
            let env_s = studio_env(refl_sclera, primary_key_dir, primary_key_tint, eff_sclera_rough);
            env_spec = mix(env_s * f_sclera_env, env_c * f_cornea_env, surf.cornea_blend)
                * (env_scale * ao);
        }

        let rim_factor = rim_strength * rim_global * studio_fill;
        if (rim_factor > 0.0) {
            let rim_om = max(1.0 - ndotv, 0.0);
            lo += pow(rim_om, 3.8) * (rim_factor * 0.35 * (0.4 + 0.6 * wetness))
                * vec3<f32>(0.82, 0.88, 1.0) * ao;
        }

        lo += ambient_diff + env_spec + post_direct;
"#;
