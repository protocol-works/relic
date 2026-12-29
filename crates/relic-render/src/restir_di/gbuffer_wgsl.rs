//! Portable WGSL shaders for [`super::RestirDiPass`]'s `1×` depth resolve and instanced material
//! G-buffer stamp (`Rgb10a2Unorm` octahedral normal + roughness + lit flag, `Rgba8Unorm`
//! sqrt-diffuse + AO, `Rgba8Unorm` sqrt-specular `F0` + metallic).

/// Resolves single-sample or multisampled (`4×` MSAA) scene depth into `RestirDiPass`'s `1×`
/// `Depth32Float` ping-pong buffer (`min` depth across MSAA samples so silhouettes stay crisp).
pub(crate) fn build_depth_copy_wgsl(multisampled: bool) -> String {
    let (src_ty, body) = if multisampled {
        (
            "texture_depth_multisampled_2d",
            r#"    let p = vec2<i32>(pos.xy);
    let n = textureNumSamples(source);
    var d = textureLoad(source, p, 0);
    for (var s = 1u; s < n; s = s + 1u) {
        d = min(d, textureLoad(source, p, i32(s)));
    }
    return d;"#,
        )
    } else {
        (
            "texture_depth_2d",
            "    return textureLoad(source, vec2<i32>(pos.xy), 0);",
        )
    };
    format!(
        r#"@group(0) @binding(0) var source: {src_ty};

@vertex
fn vs_restir_depth(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {{
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}}

@fragment
fn fs_restir_depth(@builtin(position) pos: vec4<f32>) -> @builtin(frag_depth) f32 {{
{body}
}}
"#
    )
}

/// Instanced `1×` PBR material G-buffer stamp WGSL (`vs_restir_gbuf` / `fs_restir_gbuf_solid` /
/// `fs_restir_gbuf_cutout`).
pub(crate) const RESTIR_GBUFFER_WGSL: &str = r#"
const PI: f32 = 3.14159265359;

struct GbufUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: GbufUniforms;

@group(1) @binding(0) var mat_sampler: sampler;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;
@group(1) @binding(2) var normal_tex: texture_2d<f32>;
@group(1) @binding(3) var roughness_tex: texture_2d<f32>;
@group(1) @binding(5) var ao_tex: texture_2d<f32>;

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
    @location(13) inst_aniso_film: vec4<f32>,
    @location(14) inst_lightmap: vec4<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) color_metallic: vec4<f32>,
    @location(4) @interpolate(flat) mat_params: vec4<f32>,
    @location(5) @interpolate(flat) emissive_wet_ao_cut: vec4<f32>,
    @location(6) @interpolate(flat) physical_params: vec4<f32>,
    @location(7) @interpolate(flat) irid_params: vec4<f32>,
};

struct GbufOut {
    @location(0) norm_rough: vec4<f32>,
    @location(1) diff_ao: vec4<f32>,
    @location(2) f0_metal: vec4<f32>,
};

fn oct_sign(v: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(
        select(-1.0, 1.0, v.x >= 0.0),
        select(-1.0, 1.0, v.y >= 0.0),
    );
}

fn decode_oct_normal(e: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0) {
        let folded = (vec2<f32>(1.0) - abs(n.yx)) * oct_sign(n.xy);
        n = vec3<f32>(folded.x, folded.y, n.z);
    }
    return normalize(n);
}

fn encode_oct_01(n: vec3<f32>) -> vec2<f32> {
    let l1 = max(abs(n.x) + abs(n.y) + abs(n.z), 1e-8);
    var p = n.xy / l1;
    if (n.z < 0.0) {
        p = (vec2<f32>(1.0) - abs(p.yx)) * oct_sign(p);
    }
    return clamp(p * 0.5 + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
}

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn unpack_cutoff(packed: f32) -> f32 {
    if (packed >= 0.0) {
        return packed;
    }
    let raw = -packed;
    let q = floor((raw - 1e-5) * 0.5);
    return clamp(raw - q * 2.0, 0.0, 1.0);
}

fn unpack_ao_strength(packed: f32) -> f32 {
    if (packed >= 0.0) {
        return clamp(packed, 0.0, 1.0);
    }
    let code = floor(-packed);
    let frac_part = (-packed) - code;
    return clamp(frac_part * 2.0, 0.0, 1.0);
}

fn decode_wetness(raw: f32) -> f32 {
    if (raw > 1.0) {
        return clamp(raw - 1.0, 0.0, 1.0);
    }
    if (raw < 0.0) {
        return clamp(-raw, 0.0, 1.0);
    }
    return 0.0;
}

fn perturb_normal(
    geom_n: vec3<f32>,
    dp1: vec3<f32>,
    dp2: vec3<f32>,
    duv1: vec2<f32>,
    duv2: vec2<f32>,
    map_rgb: vec3<f32>,
    normal_scale: f32,
) -> vec3<f32> {
    if (abs(normal_scale) <= 1e-4) {
        return geom_n;
    }
    let duv_len2 = dot(duv1, duv1) + dot(duv2, duv2);
    let det = duv1.x * duv2.y - duv1.y * duv2.x;
    if (abs(det) <= 1e-6 * duv_len2) {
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
    if (t_len2 <= 1e-8 * frame_len2 || b_len2 <= 1e-8 * frame_len2) {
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

fn irid_sensitivity(opd: f32, shift: vec3<f32>) -> vec3<f32> {
    let phase = 2.0 * PI * opd * 1.0e-9;
    let val = vec3<f32>(5.4856e-13, 4.4201e-13, 5.2481e-13);
    let pos = vec3<f32>(1.6810e+06, 1.7953e+06, 2.2084e+06);
    let vr = vec3<f32>(4.3278e+09, 9.3046e+09, 6.6121e+09);
    var xyz = val * sqrt(2.0 * PI * vr) * cos(pos * phase + shift) * exp(-(phase * phase) * vr);
    xyz.x += 9.7470e-14 * sqrt(2.0 * PI * 4.5282e+09) * cos(2.2399e+06 * phase + shift.x)
        * exp(-4.5282e+09 * phase * phase);
    xyz = xyz / 1.0685e-7;
    return mat3x3<f32>(
        vec3<f32>(3.2404542, -0.9692660, 0.0556434),
        vec3<f32>(-1.5371385, 1.8760108, -0.2040259),
        vec3<f32>(-0.4985314, 0.0415560, 1.0572252),
    ) * xyz;
}

fn eval_irid_f0(
    cos1_in: f32,
    film_ior_in: f32,
    thickness_nm: f32,
    base_f0: vec3<f32>,
    metallic: f32,
) -> vec3<f32> {
    let cos1 = clamp(cos1_in, 0.0, 1.0);
    let eta2 = max(mix(1.0, film_ior_in, smoothstep(0.0, 0.03, thickness_nm)), 1.0);
    let sin2_sq = (1.0 - cos1 * cos1) / (eta2 * eta2);
    if (sin2_sq >= 1.0) {
        return vec3<f32>(1.0);
    }
    let cos2 = sqrt(max(1.0 - sin2_sq, 0.0));
    let r21 = (eta2 * cos2 - cos1) / max(eta2 * cos2 + cos1, 1e-6);
    let r12 = clamp(r21 * r21, 0.0, 1.0);
    let phi21 = select(0.0, PI, r21 < 0.0);
    let f0_c = clamp(base_f0, vec3<f32>(0.0), vec3<f32>(0.9995));
    let root_f0 = sqrt(f0_c);
    let eta_d = (vec3<f32>(1.0) + root_f0) / max(vec3<f32>(1.0) - root_f0, vec3<f32>(1e-4));
    let eta3 = mix(eta_d, min(eta_d, vec3<f32>(1.0) + 0.85 * root_f0), clamp(metallic, 0.0, 1.0));
    let e3_p1 = eta3 + vec3<f32>(1.0);
    let e3_m1 = eta3 - vec3<f32>(1.0);
    let kappa3_sq = max(
        (f0_c * (e3_p1 * e3_p1) - (e3_m1 * e3_m1)) / max(vec3<f32>(1.0) - f0_c, vec3<f32>(1e-4)),
        vec3<f32>(0.0),
    );
    let e2_c2 = vec3<f32>(eta2 * cos2);
    let t0 = eta3 * eta3 - kappa3_sq - vec3<f32>(eta2 * eta2 * sin2_sq);
    let two_ek = 2.0 * eta3 * sqrt(kappa3_sq);
    let ab2 = sqrt(max(t0 * t0 + two_ek * two_ek, vec3<f32>(0.0)));
    let a = sqrt(max(0.5 * (ab2 + t0), vec3<f32>(0.0)));
    let b = sqrt(max(0.5 * (ab2 - t0), vec3<f32>(0.0)));
    let ds_m = e2_c2 - a;
    let ds_p = e2_c2 + a;
    let r23 = clamp(
        (ds_m * ds_m + b * b) / max(ds_p * ds_p + b * b, vec3<f32>(1e-12)),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    let phi23 = atan2(-2.0 * b * e2_c2, e2_c2 * e2_c2 - ab2);
    let t121 = 1.0 - r12;
    let r123 = clamp(vec3<f32>(r12) * r23, vec3<f32>(1e-7), vec3<f32>(0.9999));
    let root_r123 = sqrt(r123);
    let rs = (t121 * t121) * r23 / (vec3<f32>(1.0) - r123);
    let phi = vec3<f32>(phi21) + phi23;
    let opd = 2.0 * eta2 * thickness_nm * cos2;
    var refl = vec3<f32>(r12) + rs;
    var cm = rs - vec3<f32>(t121);
    for (var m: i32 = 1; m <= 3; m = m + 1) {
        cm = cm * root_r123;
        refl += cm * (2.0 * irid_sensitivity(f32(m) * opd, f32(m) * phi));
    }
    return clamp(refl, vec3<f32>(0.0), vec3<f32>(1.0));
}

@vertex
fn vs_restir_gbuf(v: VertIn) -> VertOut {
    let scaled = v.pos * v.inst_scale_fog.xyz;
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);
    let safe_scale = max(abs(v.inst_scale_fog.xyz), vec3<f32>(1e-5));
    let local_normal = decode_oct_normal(v.normal_oct);
    let world_normal = normalize(quat_rotate(v.inst_rot, local_normal / safe_scale));

    var out: VertOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = world_normal;
    out.uv = v.uv * v.inst_uv_transform.xy + v.inst_uv_transform.zw;
    out.color_metallic = v.inst_color_metallic;
    out.mat_params = v.inst_material;
    out.emissive_wet_ao_cut = vec4<f32>(
        v.inst_pos_emissive.w,
        v.inst_scale_fog.w,
        v.inst_shadow_flags.y,
        v.inst_shadow_flags.z,
    );
    out.physical_params = v.inst_physical;
    out.irid_params = vec4<f32>(
        v.inst_volume_iridescence.w,
        v.inst_aniso_film.z,
        v.inst_aniso_film.w,
        v.inst_shadow_flags.w,
    );
    return out;
}

fn eval_gbuf_common(in: VertOut, front_facing: bool, albedo_sample: vec4<f32>) -> GbufOut {
    let dp1 = dpdx(in.world_pos);
    let dp2 = dpdy(in.world_pos);
    let duv1 = dpdx(in.uv);
    let duv2 = dpdy(in.uv);
    let normal_sample = textureSample(normal_tex, mat_sampler, in.uv);
    let rough_sample = textureSample(roughness_tex, mat_sampler, in.uv);
    let ao_sample = textureSample(ao_tex, mat_sampler, in.uv);

    let glow = in.emissive_wet_ao_cut.x;
    if (glow < 0.0) {
        // Flat unlit emitter: mark alpha = 0 so ReSTIR DI does not add direct shading on top.
        var unlit: GbufOut;
        unlit.norm_rough = vec4<f32>(0.5, 0.5, 1.0, 0.0);
        unlit.diff_ao = vec4<f32>(0.0);
        unlit.f0_metal = vec4<f32>(0.0);
        return unlit;
    }

    var albedo = clamp(in.color_metallic.rgb * albedo_sample.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let metallic = clamp(in.color_metallic.w, 0.0, 1.0);
    var roughness = clamp(in.mat_params.x * rough_sample.g, 0.04, 1.0);
    let ao_strength = unpack_ao_strength(in.emissive_wet_ao_cut.z);
    let ao = clamp(mix(1.0, ao_sample.r, ao_strength), 0.0, 1.0);

    let face_sign = select(-1.0, 1.0, front_facing);
    let geom_n = normalize(in.world_normal) * face_sign;
    var n = perturb_normal(geom_n, dp1, dp2, duv1, duv2, normal_sample.rgb, in.mat_params.w);

    let clearcoat = clamp(in.physical_params.x, 0.0, 1.0);
    let cc_rough = clamp(in.physical_params.y, 0.04, 1.0);
    let transmission = clamp(in.physical_params.z, 0.0, 1.0);
    let ior = clamp(in.physical_params.w, 1.0, 2.5);
    let ior_ratio = (ior - 1.0) / (ior + 1.0);
    var dielec_f0 = clamp(ior_ratio * ior_ratio, 0.0, 0.25);

    let wetness = decode_wetness(in.emissive_wet_ao_cut.y);
    if (wetness > 1e-4) {
        let porosity = (1.0 - metallic) * smoothstep(0.15, 0.85, roughness);
        albedo = albedo * mix(1.0, 0.42, wetness * porosity);
        roughness = mix(roughness, 0.07, wetness * 0.82);
        n = normalize(mix(n, geom_n, wetness * 0.45));
        dielec_f0 = mix(dielec_f0, 0.02, wetness * 0.5);
    }
    if (clearcoat > 0.25) {
        roughness = mix(roughness, min(roughness, cc_rough), clearcoat * 0.35);
    }

    let v = normalize(u.camera_pos.xyz - in.world_pos);
    let ndotv = max(dot(n, v), 1e-4);
    let base_f0 = mix(vec3<f32>(dielec_f0), albedo, metallic);
    var f0 = base_f0;
    if (in.irid_params.x > 1e-4) {
        let f_irid = eval_irid_f0(
            ndotv,
            max(in.irid_params.y, 1.0),
            max(in.irid_params.z, 0.0),
            base_f0,
            metallic,
        );
        f0 = mix(base_f0, f_irid, clamp(in.irid_params.x, 0.0, 1.0));
    }

    let diff_rgb = clamp(
        albedo * ((1.0 - metallic) * (1.0 - transmission) * ao),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    let f0_clamped = clamp(f0, vec3<f32>(0.0), vec3<f32>(1.0));
    let f0_luma = clamp(0.2126 * f0_clamped.x + 0.7152 * f0_clamped.y + 0.0722 * f0_clamped.z, 0.0, 1.0);
    var out: GbufOut;
    out.norm_rough = vec4<f32>(encode_oct_01(n), roughness, 1.0);
    // Pack `sqrt(diff_rgb * ao)` in `.rgb` and `sqrt(f0_luma)` in `.a` so Passes 1-3 never have to
    // sample `f0_metal` at all!
    out.diff_ao = vec4<f32>(sqrt(diff_rgb), sqrt(f0_luma));
    out.f0_metal = vec4<f32>(sqrt(f0_clamped), metallic);
    return out;
}

@fragment
fn fs_restir_gbuf_solid(in: VertOut, @builtin(front_facing) front_facing: bool) -> GbufOut {
    let albedo_sample = textureSample(albedo_tex, mat_sampler, in.uv);
    return eval_gbuf_common(in, front_facing, albedo_sample);
}

@fragment
fn fs_restir_gbuf_cutout(in: VertOut, @builtin(front_facing) front_facing: bool) -> GbufOut {
    let albedo_sample = textureSample(albedo_tex, mat_sampler, in.uv);
    let cutoff = unpack_cutoff(in.emissive_wet_ao_cut.w);
    let alpha = clamp(in.mat_params.z * albedo_sample.a, 0.0, 1.0);
    if (cutoff > 0.0 && alpha < cutoff) {
        discard;
    }
    return eval_gbuf_common(in, front_facing, albedo_sample);
}
"#;
