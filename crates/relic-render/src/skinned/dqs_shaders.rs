//! WGSL Dual-Quaternion Skinning vertex shaders (lit PBR, directional/spot PCF shadow caster,
//! octahedral point-light shadow caster, and selection outline silhouette mask) for
//! [`super::SkinnedMeshPass`].
//!
//! Uses only portable WGSL (`wgpu::Features::empty()`, `wgpu::Limits::downlevel_defaults()`) with
//! `64 × GpuDualQuat` (`2 × vec4<f32>` = `32 B/bone`, `2,048` B palette + `160` B PBR material =
//! `2,208` B uniform block — 50% of the `Mat4` skinning palette size).

/// Uniform declaration replacing the `Mat4` `SkinnedDrawUniforms` header in the DQS lit shader.
pub(super) const SKINNED_DQS_UNIFORM_STRUCT_WGSL: &str = r#"struct GpuDualQuat {
    real: vec4<f32>,
    dual: vec4<f32>,
};

struct SkinnedDrawUniforms {
    joints: array<GpuDualQuat, 64>,
    color_metallic: vec4<f32>,
    material_params: vec4<f32>,
    emissive_fog_shadow: vec4<f32>,
    uv_transform: vec4<f32>,
    physical_params: vec4<f32>,
    sheen_params: vec4<f32>,
    extra_params: vec4<f32>,
    volume_iridescence: vec4<f32>,
    aniso_film: vec4<f32>,
    lightmap_transform: vec4<f32>,
};"#;

/// Shared 4-bone antipodal-aligned Dual-Quaternion Skinning WGSL evaluation helpers for position,
/// normal, and tangent vectors (Kavan et al. 2007).
pub(super) const SKINNED_DQS_EVAL_WGSL: &str = r#"
fn eval_dqs_blend(raw_joints: vec4<u32>, raw_weights: vec4<f32>) -> GpuDualQuat {
    let j = min(raw_joints, vec4<u32>(63u));
    let w_sum = raw_weights.x + raw_weights.y + raw_weights.z + raw_weights.w;
    let w = select(vec4<f32>(1.0, 0.0, 0.0, 0.0), raw_weights / w_sum, w_sum > 1e-6);

    let dq0 = skin.joints[j.x];
    let dq1 = skin.joints[j.y];
    let dq2 = skin.joints[j.z];
    let dq3 = skin.joints[j.w];

    // Antipodal hemisphere alignment (`dot(q0, qi) < 0 => negate`), using the first non-zero
    // weight slot if w.x == 0 so CPU `deform_vertices` and GPU DQS match identically.
    var q_ref = dq0.real;
    if (w.x <= 1e-8) {
        if (w.y > 1e-8) {
            q_ref = dq1.real;
        } else if (w.z > 1e-8) {
            q_ref = dq2.real;
        } else {
            q_ref = dq3.real;
        }
    }

    let s0 = select(w.x, -w.x, dot(q_ref, dq0.real) < 0.0);
    let s1 = select(w.y, -w.y, dot(q_ref, dq1.real) < 0.0);
    let s2 = select(w.z, -w.z, dot(q_ref, dq2.real) < 0.0);
    let s3 = select(w.w, -w.w, dot(q_ref, dq3.real) < 0.0);

    let b_real = s0 * dq0.real + s1 * dq1.real + s2 * dq2.real + s3 * dq3.real;
    let b_dual = s0 * dq0.dual + s1 * dq1.dual + s2 * dq2.dual + s3 * dq3.dual;

    let len_sq = dot(b_real, b_real);
    if (len_sq <= 1e-12) {
        var ident: GpuDualQuat;
        ident.real = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        ident.dual = vec4<f32>(0.0);
        return ident;
    }
    let inv_len = inverseSqrt(len_sq);
    var out_dq: GpuDualQuat;
    out_dq.real = b_real * inv_len;
    out_dq.dual = b_dual * inv_len;
    return out_dq;
}

fn dqs_rotate_vec(q0: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return v + 2.0 * cross(q0.xyz, cross(q0.xyz, v) + q0.w * v);
}

fn dqs_transform_pos(dq: GpuDualQuat, pos: vec3<f32>) -> vec3<f32> {
    let v0 = dq.real.xyz;
    let w0 = dq.real.w;
    let ve = dq.dual.xyz;
    let we = dq.dual.w;
    let rotated = pos + 2.0 * cross(v0, cross(v0, pos) + w0 * pos);
    let trans = 2.0 * (w0 * ve - we * v0 + cross(v0, ve));
    return rotated + trans;
}

fn dqs_transform_normal(q0: vec4<f32>, normal: vec3<f32>) -> vec3<f32> {
    let raw_n = dqs_rotate_vec(q0, normal);
    return normalize(select(vec3<f32>(0.0, 1.0, 0.0), raw_n, dot(raw_n, raw_n) > 1e-12));
}

fn dqs_transform_tangent(q0: vec4<f32>, tangent: vec4<f32>) -> vec4<f32> {
    let raw_t = dqs_rotate_vec(q0, tangent.xyz);
    let unit_t = normalize(select(vec3<f32>(1.0, 0.0, 0.0), raw_t, dot(raw_t, raw_t) > 1e-12));
    return vec4<f32>(unit_t, tangent.w);
}
"#;

/// Lit PBR DQS `@vertex fn vs_main` replacing the LBS matrix blend in `SKINNED_HEAD_WGSL`.
pub(super) const SKINNED_DQS_VS_MAIN_WGSL: &str = r#"@vertex
fn vs_main(v: VertIn) -> VertOut {
    let dq = eval_dqs_blend(v.joints, v.weights);
    let world_pos = dqs_transform_pos(dq, v.pos);
    let world_normal = dqs_transform_normal(dq.real, v.normal);
    _ = dqs_transform_tangent(dq.real, vec4<f32>(1.0, 0.0, 0.0, 1.0));

    var out: VertOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = world_normal;
    out.color_metallic = skin.color_metallic;
    out.uv = v.uv * skin.uv_transform.xy + skin.uv_transform.zw;
    out.emissive_fog_shadow = skin.emissive_fog_shadow.xyz;
    out.mat_params = skin.material_params;
    out.lightmap_uv = lightmap_atlas_uv(v.lightmap_uv, skin.lightmap_transform);
    return out;
}"#;

/// Depth-only directional & spot PCF shadow-caster WGSL shader for Dual-Quaternion Skinning.
pub(super) fn build_skinned_dqs_shadow_wgsl() -> String {
    format!(
        r#"
struct LightUniforms {{
    view_proj: mat4x4<f32>,
}};

{SKINNED_DQS_UNIFORM_STRUCT_WGSL}

@group(0) @binding(0) var<uniform> light: LightUniforms;
@group(1) @binding(0) var<uniform> skin: SkinnedDrawUniforms;

struct VertIn {{
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
}};

{SKINNED_DQS_EVAL_WGSL}

@vertex
fn vs_shadow(v: VertIn) -> @builtin(position) vec4<f32> {{
    let dq = eval_dqs_blend(v.joints, v.weights);
    let world_pos = dqs_transform_pos(dq, v.pos);
    return light.view_proj * vec4<f32>(world_pos, 1.0);
}}
"#
    )
}

/// Dual-hemisphere octahedral point-light shadow-caster WGSL shader for Dual-Quaternion Skinning.
pub(super) fn build_skinned_dqs_octa_shadow_wgsl() -> String {
    format!(
        r#"
struct OctaLightUniforms {{
    light_pos_inv_far: vec4<f32>,
    hemi_params: vec4<f32>,
}};

{SKINNED_DQS_UNIFORM_STRUCT_WGSL}

@group(0) @binding(0) var<uniform> light: OctaLightUniforms;
@group(1) @binding(0) var<uniform> skin: SkinnedDrawUniforms;

struct VertIn {{
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
}};

struct OctaVertOut {{
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) rel_pos: vec3<f32>,
}};

{SKINNED_DQS_EVAL_WGSL}

@vertex
fn vs_octa_shadow(v: VertIn) -> OctaVertOut {{
    let dq = eval_dqs_blend(v.joints, v.weights);
    let world_pos = dqs_transform_pos(dq, v.pos);
    let rel = world_pos - light.light_pos_inv_far.xyz;
    let hemi = light.hemi_params.x;
    let h = vec3<f32>(rel.x * hemi, rel.y, rel.z * hemi);
    let hw = abs(h.x) + abs(h.y) + h.z;
    var out: OctaVertOut;
    out.clip_pos = vec4<f32>(h.x + h.y, h.x - h.y, 0.5 * hw, hw);
    out.rel_pos = rel;
    return out;
}}

@fragment
fn fs_octa_shadow(in: OctaVertOut) -> @builtin(frag_depth) f32 {{
    let dist = length(in.rel_pos);
    if in.rel_pos.z * light.hemi_params.x < -0.35 * dist {{
        discard;
    }}
    return clamp(dist * light.light_pos_inv_far.w, 0.0, 1.0);
}}
"#
    )
}

/// Selection outline silhouette mask WGSL shader for Dual-Quaternion Skinning.
pub(super) fn build_skinned_dqs_outline_mask_wgsl() -> String {
    format!(
        r#"
struct CameraUniforms {{
    view_proj: mat4x4<f32>,
}};

{SKINNED_DQS_UNIFORM_STRUCT_WGSL}

@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(1) @binding(0) var<uniform> skin: SkinnedDrawUniforms;

struct VertIn {{
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
}};

{SKINNED_DQS_EVAL_WGSL}

@vertex
fn vs_skin_mask(v: VertIn) -> @builtin(position) vec4<f32> {{
    let dq = eval_dqs_blend(v.joints, v.weights);
    let world_pos = dqs_transform_pos(dq, v.pos);
    return cam.view_proj * vec4<f32>(world_pos, 1.0);
}}

@fragment
fn fs_skin_mask() -> @location(0) vec4<f32> {{
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}}
"#
    )
}
