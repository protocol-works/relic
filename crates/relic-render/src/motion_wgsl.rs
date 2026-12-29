//! WGSL shaders for per-object screen-space motion vectors (`1× Rg16Float` + `Depth32Float`) and
//! the depth-tested scene reactive mask (`1× R8Unorm`, `BlendOperation::Max`).
//!
//! All shaders target baseline WebGPU (`wgpu::Features::empty()`, `Limits::downlevel_defaults()`)
//! using uniform buffers only, never wrapping `textureLoad` inside `select()`, and avoiding
//! fragment `discard` in the reactive mask pass via `BlendOperation::Max` zero-writes so Apple
//! TBDR hidden-surface removal stays active.

/// Solid and alpha-cutout instanced-mesh velocity prepass WGSL.
///
/// Rasterizes moved instances with `jittered_view_proj` so hardware depth matches the jittered
/// scene pass 1:1, while measuring screen-space UV motion (`curr_uv - prev_uv`) between the
/// unjittered `view_proj` and `prev_view_proj`.
pub(crate) const MOTION_INSTANCED_WGSL: &str = r#"
struct VelocityCamera {
    jittered_view_proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> cam: VelocityCamera;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(3) inst_pos: vec4<f32>,
    @location(4) inst_scale: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
    @location(6) prev_pos: vec4<f32>,
    @location(7) prev_scale: vec4<f32>,
    @location(8) prev_rot: vec4<f32>,
};

struct VertOut {
    @builtin(position) position: vec4<f32>,
    @location(0) cur_clip: vec4<f32>,
    @location(1) prev_clip: vec4<f32>,
};

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

@vertex
fn vs_velocity(v: VertIn) -> VertOut {
    let world = v.inst_pos.xyz + quat_rotate(v.inst_rot, v.pos * v.inst_scale.xyz);
    let prev_world = v.prev_pos.xyz + quat_rotate(v.prev_rot, v.pos * v.prev_scale.xyz);
    var out: VertOut;
    out.position = cam.jittered_view_proj * vec4<f32>(world, 1.0);
    out.cur_clip = cam.view_proj * vec4<f32>(world, 1.0);
    out.prev_clip = cam.prev_view_proj * vec4<f32>(prev_world, 1.0);
    return out;
}

@vertex
fn vs_prev_depth(v: VertIn) -> @builtin(position) vec4<f32> {
    let prev_world = v.prev_pos.xyz + quat_rotate(v.prev_rot, v.pos * v.prev_scale.xyz);
    return cam.prev_view_proj * vec4<f32>(prev_world, 1.0);
}

@fragment
fn fs_velocity(in: VertOut) -> @location(0) vec4<f32> {
    let cur = in.cur_clip.xy / max(in.cur_clip.w, 1e-6);
    // Points behind the previous camera emit a large UV delta sending history off-screen.
    let prev = in.prev_clip.xy / max(in.prev_clip.w, 1e-6);
    let motion_uv = (cur - prev) * vec2<f32>(0.5, -0.5);
    return vec4<f32>(motion_uv, 0.0, 1.0);
}
"#;

/// Alpha-cutout instanced-mesh velocity prepass WGSL (`@group(1)` binds `MaterialBindGroup`).
pub(crate) const MOTION_INSTANCED_CUTOUT_WGSL: &str = r#"
struct VelocityCamera {
    jittered_view_proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> cam: VelocityCamera;
@group(1) @binding(0) var mat_sampler: sampler;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;

struct CutoutVertIn {
    @location(0) pos: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) inst_pos: vec4<f32>,
    @location(4) inst_scale: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
    @location(6) prev_pos: vec4<f32>,
    @location(7) prev_scale: vec4<f32>,
    @location(8) prev_rot: vec4<f32>,
    @location(9) inst_material: vec4<f32>,
    @location(10) inst_uv_transform: vec4<f32>,
    @location(11) inst_shadow_flags: vec4<f32>,
};

struct CutoutVertOut {
    @builtin(position) position: vec4<f32>,
    @location(0) cur_clip: vec4<f32>,
    @location(1) prev_clip: vec4<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) cutout_params: vec3<f32>,
};

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn unpack_alpha_cutoff(packed: f32) -> vec2<f32> {
    if packed >= 0.0 {
        return vec2<f32>(packed, 0.0);
    }
    let raw = -packed;
    let q = floor((raw - 1e-5) * 0.5);
    return vec2<f32>(clamp(raw - q * 2.0, 0.0, 1.0), q * (1.0 / 512.0));
}

@vertex
fn vs_velocity_cutout(v: CutoutVertIn) -> CutoutVertOut {
    let world = v.inst_pos.xyz + quat_rotate(v.inst_rot, v.pos * v.inst_scale.xyz);
    let prev_world = v.prev_pos.xyz + quat_rotate(v.prev_rot, v.pos * v.prev_scale.xyz);
    let cp = unpack_alpha_cutoff(v.inst_shadow_flags.z);
    var out: CutoutVertOut;
    out.position = cam.jittered_view_proj * vec4<f32>(world, 1.0);
    out.cur_clip = cam.view_proj * vec4<f32>(world, 1.0);
    out.prev_clip = cam.prev_view_proj * vec4<f32>(prev_world, 1.0);
    out.uv = v.uv * v.inst_uv_transform.xy + v.inst_uv_transform.zw;
    out.cutout_params = vec3<f32>(clamp(v.inst_material.z, 0.0, 1.0), cp.x, cp.y);
    return out;
}

@vertex
fn vs_prev_depth_cutout(v: CutoutVertIn) -> CutoutVertOut {
    let prev_world = v.prev_pos.xyz + quat_rotate(v.prev_rot, v.pos * v.prev_scale.xyz);
    let prev_clip = cam.prev_view_proj * vec4<f32>(prev_world, 1.0);
    let cp = unpack_alpha_cutoff(v.inst_shadow_flags.z);
    var out: CutoutVertOut;
    out.position = prev_clip;
    out.cur_clip = prev_clip;
    out.prev_clip = prev_clip;
    out.uv = v.uv * v.inst_uv_transform.xy + v.inst_uv_transform.zw;
    out.cutout_params = vec3<f32>(clamp(v.inst_material.z, 0.0, 1.0), cp.x, cp.y);
    return out;
}

@fragment
fn fs_prev_depth_cutout(in: CutoutVertOut) {
    let duv1 = dpdx(in.uv);
    let duv2 = dpdy(in.uv);
    let sample_a = textureSample(albedo_tex, mat_sampler, in.uv).a;
    if in.cutout_params.y > 0.0 {
        var kept = sample_a * in.cutout_params.x;
        if in.cutout_params.z > 0.0 {
            let size = vec2<f32>(textureDimensions(albedo_tex, 0));
            let texels = max(dot(duv1 * size, duv1 * size), dot(duv2 * size, duv2 * size));
            let mip = max(0.5 * log2(max(texels, 1e-8)), 0.0);
            kept *= 1.0 + in.cutout_params.z * mip;
        }
        if kept < in.cutout_params.y {
            discard;
        }
    }
}

@fragment
fn fs_velocity_cutout(in: CutoutVertOut) -> @location(0) vec4<f32> {
    let duv1 = dpdx(in.uv);
    let duv2 = dpdy(in.uv);
    let sample_a = textureSample(albedo_tex, mat_sampler, in.uv).a;
    if in.cutout_params.y > 0.0 {
        var kept = sample_a * in.cutout_params.x;
        if in.cutout_params.z > 0.0 {
            let size = vec2<f32>(textureDimensions(albedo_tex, 0));
            let texels = max(dot(duv1 * size, duv1 * size), dot(duv2 * size, duv2 * size));
            let mip = max(0.5 * log2(max(texels, 1e-8)), 0.0);
            kept *= 1.0 + in.cutout_params.z * mip;
        }
        if kept < in.cutout_params.y {
            discard;
        }
    }
    let cur = in.cur_clip.xy / max(in.cur_clip.w, 1e-6);
    let prev = in.prev_clip.xy / max(in.prev_clip.w, 1e-6);
    let motion_uv = (cur - prev) * vec2<f32>(0.5, -0.5);
    return vec4<f32>(motion_uv, 0.0, 1.0);
}
"#;

/// 4-bone Linear-Blend Skinning velocity prepass WGSL (`4,256` B current palette at `@group(1)` +
/// `4,096` B previous palette at `@group(2)`, within `Limits::downlevel_defaults()` `16 KiB` UBO).
#[cfg(feature = "skinned")]
pub(crate) const MOTION_SKINNED_LBS_WGSL: &str = r#"
struct VelocityCamera {
    jittered_view_proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
};

struct CurrSkinLbs {
    joints: array<mat4x4<f32>, 64>,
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
};

struct PrevSkinLbs {
    joints: array<mat4x4<f32>, 64>,
};

@group(0) @binding(0) var<uniform> cam: VelocityCamera;
@group(1) @binding(0) var<uniform> curr_skin: CurrSkinLbs;
@group(2) @binding(0) var<uniform> prev_skin: PrevSkinLbs;

struct SkinVertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
};

struct VertOut {
    @builtin(position) position: vec4<f32>,
    @location(0) cur_clip: vec4<f32>,
    @location(1) prev_clip: vec4<f32>,
};

fn skin_lbs_curr(p: vec4<f32>, j: vec4<u32>, w: vec4<f32>) -> vec3<f32> {
    return (curr_skin.joints[min(j.x, 63u)] * p).xyz * w.x
         + (curr_skin.joints[min(j.y, 63u)] * p).xyz * w.y
         + (curr_skin.joints[min(j.z, 63u)] * p).xyz * w.z
         + (curr_skin.joints[min(j.w, 63u)] * p).xyz * w.w;
}

fn skin_lbs_prev(p: vec4<f32>, j: vec4<u32>, w: vec4<f32>) -> vec3<f32> {
    return (prev_skin.joints[min(j.x, 63u)] * p).xyz * w.x
         + (prev_skin.joints[min(j.y, 63u)] * p).xyz * w.y
         + (prev_skin.joints[min(j.z, 63u)] * p).xyz * w.z
         + (prev_skin.joints[min(j.w, 63u)] * p).xyz * w.w;
}

@vertex
fn vs_skinned_velocity(v: SkinVertIn) -> VertOut {
    let p = vec4<f32>(v.pos, 1.0);
    let w_sum = v.weights.x + v.weights.y + v.weights.z + v.weights.w;
    let w = select(vec4<f32>(1.0, 0.0, 0.0, 0.0), v.weights / w_sum, w_sum > 1e-6);
    let world = skin_lbs_curr(p, v.joints, w);
    let prev_world = skin_lbs_prev(p, v.joints, w);
    var out: VertOut;
    out.position = cam.jittered_view_proj * vec4<f32>(world, 1.0);
    out.cur_clip = cam.view_proj * vec4<f32>(world, 1.0);
    out.prev_clip = cam.prev_view_proj * vec4<f32>(prev_world, 1.0);
    return out;
}

@vertex
fn vs_skinned_prev_depth(v: SkinVertIn) -> @builtin(position) vec4<f32> {
    let p = vec4<f32>(v.pos, 1.0);
    let w_sum = v.weights.x + v.weights.y + v.weights.z + v.weights.w;
    let w = select(vec4<f32>(1.0, 0.0, 0.0, 0.0), v.weights / w_sum, w_sum > 1e-6);
    let prev_world = skin_lbs_prev(p, v.joints, w);
    return cam.prev_view_proj * vec4<f32>(prev_world, 1.0);
}

@fragment
fn fs_skinned_velocity(in: VertOut) -> @location(0) vec4<f32> {
    let cur = in.cur_clip.xy / max(in.cur_clip.w, 1e-6);
    let prev = in.prev_clip.xy / max(in.prev_clip.w, 1e-6);
    let motion_uv = (cur - prev) * vec2<f32>(0.5, -0.5);
    return vec4<f32>(motion_uv, 0.0, 1.0);
}
"#;

/// 4-bone Dual-Quaternion Skinning velocity prepass WGSL (`2,208` B current palette at `@group(1)`
/// + `2,048` B previous palette at `@group(2)`).
#[cfg(feature = "skinned")]
pub(crate) const MOTION_SKINNED_DQS_WGSL: &str = r#"
struct VelocityCamera {
    jittered_view_proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
};

struct GpuDualQuat {
    real: vec4<f32>,
    dual: vec4<f32>,
};

struct CurrSkinDqs {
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
};

struct PrevSkinDqs {
    joints: array<GpuDualQuat, 64>,
};

@group(0) @binding(0) var<uniform> cam: VelocityCamera;
@group(1) @binding(0) var<uniform> curr_skin: CurrSkinDqs;
@group(2) @binding(0) var<uniform> prev_skin: PrevSkinDqs;

struct SkinVertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
};

struct VertOut {
    @builtin(position) position: vec4<f32>,
    @location(0) cur_clip: vec4<f32>,
    @location(1) prev_clip: vec4<f32>,
};

fn dq_transform(real_in: vec4<f32>, dual_in: vec4<f32>, pos: vec3<f32>) -> vec3<f32> {
    let len = max(length(real_in), 1e-8);
    let r = real_in / len;
    let d = dual_in / len;
    let rot_pos = pos + 2.0 * cross(r.xyz, cross(r.xyz, pos) + r.w * pos);
    let trans = 2.0 * (r.w * d.xyz - d.w * r.xyz + cross(r.xyz, d.xyz));
    return rot_pos + trans;
}

fn blend_dqs_curr(pos: vec3<f32>, j: vec4<u32>, w: vec4<f32>) -> vec3<f32> {
    let dq0 = curr_skin.joints[min(j.x, 63u)];
    let dq1 = curr_skin.joints[min(j.y, 63u)];
    let dq2 = curr_skin.joints[min(j.z, 63u)];
    let dq3 = curr_skin.joints[min(j.w, 63u)];
    let s1 = select(1.0, -1.0, dot(dq0.real, dq1.real) < 0.0);
    let s2 = select(1.0, -1.0, dot(dq0.real, dq2.real) < 0.0);
    let s3 = select(1.0, -1.0, dot(dq0.real, dq3.real) < 0.0);
    let real = dq0.real * w.x + dq1.real * (w.y * s1) + dq2.real * (w.z * s2) + dq3.real * (w.w * s3);
    let dual = dq0.dual * w.x + dq1.dual * (w.y * s1) + dq2.dual * (w.z * s2) + dq3.dual * (w.w * s3);
    return dq_transform(real, dual, pos);
}

fn blend_dqs_prev(pos: vec3<f32>, j: vec4<u32>, w: vec4<f32>) -> vec3<f32> {
    let dq0 = prev_skin.joints[min(j.x, 63u)];
    let dq1 = prev_skin.joints[min(j.y, 63u)];
    let dq2 = prev_skin.joints[min(j.z, 63u)];
    let dq3 = prev_skin.joints[min(j.w, 63u)];
    let s1 = select(1.0, -1.0, dot(dq0.real, dq1.real) < 0.0);
    let s2 = select(1.0, -1.0, dot(dq0.real, dq2.real) < 0.0);
    let s3 = select(1.0, -1.0, dot(dq0.real, dq3.real) < 0.0);
    let real = dq0.real * w.x + dq1.real * (w.y * s1) + dq2.real * (w.z * s2) + dq3.real * (w.w * s3);
    let dual = dq0.dual * w.x + dq1.dual * (w.y * s1) + dq2.dual * (w.z * s2) + dq3.dual * (w.w * s3);
    return dq_transform(real, dual, pos);
}

@vertex
fn vs_skinned_dqs_velocity(v: SkinVertIn) -> VertOut {
    let w_sum = v.weights.x + v.weights.y + v.weights.z + v.weights.w;
    let w = select(vec4<f32>(1.0, 0.0, 0.0, 0.0), v.weights / w_sum, w_sum > 1e-6);
    let world = blend_dqs_curr(v.pos, v.joints, w);
    let prev_world = blend_dqs_prev(v.pos, v.joints, w);
    var out: VertOut;
    out.position = cam.jittered_view_proj * vec4<f32>(world, 1.0);
    out.cur_clip = cam.view_proj * vec4<f32>(world, 1.0);
    out.prev_clip = cam.prev_view_proj * vec4<f32>(prev_world, 1.0);
    return out;
}

@vertex
fn vs_skinned_dqs_prev_depth(v: SkinVertIn) -> @builtin(position) vec4<f32> {
    let w_sum = v.weights.x + v.weights.y + v.weights.z + v.weights.w;
    let w = select(vec4<f32>(1.0, 0.0, 0.0, 0.0), v.weights / w_sum, w_sum > 1e-6);
    let prev_world = blend_dqs_prev(v.pos, v.joints, w);
    return cam.prev_view_proj * vec4<f32>(prev_world, 1.0);
}

@fragment
fn fs_skinned_dqs_velocity(in: VertOut) -> @location(0) vec4<f32> {
    let cur = in.cur_clip.xy / max(in.cur_clip.w, 1e-6);
    let prev = in.prev_clip.xy / max(in.prev_clip.w, 1e-6);
    let motion_uv = (cur - prev) * vec2<f32>(0.5, -0.5);
    return vec4<f32>(motion_uv, 0.0, 1.0);
}
"#;

/// Builds the depth-tested scene reactive mask WGSL (`1× R8Unorm`, `BlendOperation::Max`) for
/// `depth_msaa` (`false` = `texture_depth_2d`, `true` = `texture_depth_multisampled_2d`).
pub(crate) fn build_reactive_mask_wgsl(depth_msaa: bool) -> String {
    let depth_decl = if depth_msaa {
        "@group(0) @binding(1) var scene_depth: texture_depth_multisampled_2d;"
    } else {
        "@group(0) @binding(1) var scene_depth: texture_depth_2d;"
    };
    #[cfg(not(feature = "foliage-wind"))]
    {
        format!("{depth_decl}\n{REACTIVE_MASK_BODY_WGSL}\n{REACTIVE_CALM_WGSL}")
    }
    #[cfg(feature = "foliage-wind")]
    {
        use crate::mesh::wind_wgsl::{WIND_HELPERS_WGSL, WIND_UNIFORM_FIELDS_WGSL};
        let body = REACTIVE_MASK_BODY_WGSL.replace(
            "    motion: vec4<f32>,\n};",
            &format!("    motion: vec4<f32>,\n{WIND_UNIFORM_FIELDS_WGSL}}};"),
        );
        format!("{depth_decl}\n{body}\n{WIND_HELPERS_WGSL}\n{REACTIVE_WIND_WGSL}")
    }
}

/// Without `foliage-wind` a mesh stands where its placement says.
#[cfg(not(feature = "foliage-wind"))]
const REACTIVE_CALM_WGSL: &str = r#"
fn sway_of(packed_rim: f32) -> f32 {
    return 0.0;
}

fn swayed(pos: vec3<f32>, uv: vec2<f32>, world: vec3<f32>, origin: vec3<f32>, sway: f32) -> vec3<f32> {
    return world;
}
"#;

/// Bends meshes as the scene pass does, so that the mark of one that leans towards the eye is not
/// taken for something behind it.
#[cfg(feature = "foliage-wind")]
const REACTIVE_WIND_WGSL: &str = r#"
fn sway_of(packed_rim: f32) -> f32 {
    return select(0.0, unpack_rim_wind(packed_rim).y, u.wind_dir_strength.w > 0.0);
}

fn swayed(pos: vec3<f32>, uv: vec2<f32>, world: vec3<f32>, origin: vec3<f32>, sway: f32) -> vec3<f32> {
    return apply_foliage_wind(pos, uv, world, origin, sway);
}

/// Of meshes that write depth, only those that sway are marked: motion vectors carry the others.
@vertex
fn vs_reactive_swaying(v: MeshVertIn) -> ReactiveOut {
    if sway_of(v.inst_material.y) <= 0.0 {
        var none: ReactiveOut;
        none.position = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        none.weight = 0.0;
        none.moves = 0.0;
        return none;
    }
    return marked_mesh(v);
}
"#;

const REACTIVE_MASK_BODY_WGSL: &str = r#"
struct ReactiveCamera {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    viewport: vec4<f32>,
    /// Clip space of this frame to that of the last one, as TAA reprojects its history.
    reproject: mat4x4<f32>,
    /// `x` is `1.0` when `motion_depth` holds the meshes that moved this frame.
    motion: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: ReactiveCamera;
@group(0) @binding(2) var motion_depth: texture_depth_2d;

/// `weight`, unless something stands before the surface at `frag_pos`, whose depth changes by `slope`
/// from pixel to pixel.
fn unoccluded_weight(frag_pos: vec4<f32>, slope: f32, weight: f32) -> f32 {
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    let px = clamp(vec2<i32>(frag_pos.xy), vec2<i32>(0), max_px);
    let d = textureLoad(scene_depth, px, 0);
    // Far away little depth is left between things: a fixed tolerance would mark what stands well
    // before the surface. `slope` is for depth samples beside the middle of the pixel.
    if frag_pos.z > d + min(0.02 * max(1.0 - d, 1e-4) + 1e-5 + slope, 1.5e-3) {
        return 0.0;
    }
    return weight;
}

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

struct MeshVertIn {
    @location(0) pos: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) inst_pos: vec4<f32>,
    @location(4) inst_scale: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
    @location(6) inst_material: vec4<f32>,
    @location(7) inst_shadow_flags: vec4<f32>,
    @location(8) inst_physical: vec4<f32>,
};

struct ReactiveOut {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) weight: f32,
    /// `1.0` where a mesh sways, which nothing but the mark tells TAA.
    @location(1) @interpolate(flat) moves: f32,
};

fn compute_material_reactive_weight(opacity: f32, packed_cutoff: f32, transmission: f32) -> f32 {
    if transmission > 1e-3 {
        return clamp(0.68 + 0.27 * transmission, 0.68, 0.95);
    }
    if packed_cutoff != 0.0 {
        return 0.45;
    }
    return clamp(0.40 + 0.55 * clamp(opacity, 0.0, 1.0), 0.40, 0.95);
}

fn marked_mesh(v: MeshVertIn) -> ReactiveOut {
    let still = v.inst_pos.xyz + quat_rotate(v.inst_rot, v.pos * v.inst_scale.xyz);
    let sway = sway_of(v.inst_material.y);
    let world = swayed(v.pos, v.uv, still, v.inst_pos.xyz, sway);
    var out: ReactiveOut;
    out.position = u.view_proj * vec4<f32>(world, 1.0);
    out.moves = select(0.0, 1.0, sway > 0.0);
    out.weight = compute_material_reactive_weight(
        v.inst_material.z,
        v.inst_shadow_flags.z,
        v.inst_physical.z,
    );
    return out;
}

@vertex
fn vs_reactive_mesh(v: MeshVertIn) -> ReactiveOut {
    return marked_mesh(v);
}

@fragment
fn fs_reactive_mesh(in: ReactiveOut) -> @location(0) vec4<f32> {
    let slope = fwidth(in.position.z);
    return vec4<f32>(unoccluded_weight(in.position, slope, in.weight), 0.0, 0.0, 1.0);
}

/// Where TAA looks for the history of what `frag_xy` shows at `depth`, in pixels.
fn history_px(frag_xy: vec2<f32>, depth: f32) -> vec2<f32> {
    let uv = frag_xy * u.viewport.zw;
    let h = u.reproject * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    return h.xy / max(h.w, 1e-6) * vec2<f32>(0.5, -0.5) * u.viewport.xy;
}

/// Whether TAA may follow a moved mesh at `px`, as its resolve does within a pixel of one that shows.
fn follows_a_moved_mesh(px: vec2<i32>, depth: f32) -> bool {
    if u.motion.x <= 0.5 {
        return false;
    }
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    var nearest = 1.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let q = clamp(px + vec2<i32>(x, y), vec2<i32>(0), max_px);
            nearest = min(nearest, textureLoad(motion_depth, q, 0));
        }
    }
    return nearest < 1.0 && nearest <= depth + 0.02 * max(1.0 - depth, 1e-4) + 1e-5;
}

/// A film that stands still and writes no depth. TAA follows what shows through it, which is right for
/// the film too while both stay together: only where they part does the film need its mark.
@fragment
fn fs_reactive_film(in: ReactiveOut) -> @location(0) vec4<f32> {
    let slope = fwidth(in.position.z);
    let weight = unoccluded_weight(in.position, slope, in.weight);
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    let px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), max_px);
    let behind = textureLoad(scene_depth, px, 0);
    if in.moves > 0.5 || follows_a_moved_mesh(px, behind) {
        return vec4<f32>(weight, 0.0, 0.0, 1.0);
    }
    let apart = history_px(in.position.xy, in.position.z) - history_px(in.position.xy, behind);
    // A quarter of a pixel a frame is as much as the resolve blurs by itself.
    return vec4<f32>(weight * clamp(4.0 * length(apart), 0.0, 1.0), 0.0, 0.0, 1.0);
}

struct WaterInstIn {
    @location(0) col0: vec4<f32>,
    @location(1) col1: vec4<f32>,
    @location(2) col2: vec4<f32>,
    @location(3) col3: vec4<f32>,
    @location(4) size_weight: vec4<f32>,
};

@vertex
fn vs_reactive_water(@location(5) position: vec3<f32>, inst: WaterInstIn) -> ReactiveOut {
    let size = vec3<f32>(inst.size_weight.x, 1.0, inst.size_weight.y);
    let world_mat = mat4x4<f32>(inst.col0, inst.col1, inst.col2, inst.col3);
    let world = world_mat * vec4<f32>(position * size, 1.0);
    var out: ReactiveOut;
    out.position = u.view_proj * world;
    out.weight = inst.size_weight.z;
    return out;
}

struct SpriteVertIn {
    @location(0) quad: vec2<f32>,
    @location(1) corner_uv: vec2<f32>,
    @location(2) inst_pos_rot: vec4<f32>,
    @location(3) inst_size_flags: vec4<f32>,
    @location(4) inst_color: vec4<f32>,
    @location(5) inst_uv_rect: vec4<f32>,
};

@vertex
fn vs_reactive_sprite(v: SpriteVertIn) -> ReactiveOut {
    _ = v.corner_uv;
    _ = v.inst_uv_rect;
    var out: ReactiveOut;
    if v.inst_color.a < 0.004 {
        out.position = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.weight = 0.0;
        return out;
    }
    let world_center = v.inst_pos_rot.xyz;
    let angle = v.inst_pos_rot.w;
    let size = v.inst_size_flags.xy;
    var right = u.camera_right.xyz;
    var up = u.camera_up.xyz;
    if v.inst_size_flags.z > 0.5 {
        up = vec3<f32>(0.0, 1.0, 0.0);
        let to_cam = u.camera_pos.xyz - world_center;
        let flat_to_cam = vec3<f32>(to_cam.x, 0.0, to_cam.z);
        let flat_len = length(flat_to_cam);
        if flat_len > 1e-5 {
            right = normalize(cross(up, flat_to_cam / flat_len));
        }
    }
    let c = cos(angle);
    let s = sin(angle);
    let rot_right = right * c + up * s;
    let rot_up = -right * s + up * c;
    let world_pos = world_center + rot_right * (v.quad.x * size.x) + rot_up * (v.quad.y * size.y);
    out.position = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.weight = clamp(0.45 + 0.50 * clamp(v.inst_color.a, 0.0, 1.0), 0.45, 0.95);
    return out;
}

struct PointVertIn {
    @location(0) quad: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) inst_pos_size: vec4<f32>,
    @location(3) inst_color: vec4<f32>,
};

struct PointReactiveOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) alpha: f32,
};

@vertex
fn vs_reactive_point(v: PointVertIn) -> PointReactiveOut {
    let world_center = v.inst_pos_size.xyz;
    let size = v.inst_pos_size.w;
    var out: PointReactiveOut;
    out.uv = v.uv;
    out.alpha = clamp(v.inst_color.a, 0.0, 1.0);
    if v.inst_color.a < 0.004 || size == 0.0 {
        out.position = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        return out;
    }
    if size > 0.0 {
        let world_pos = world_center
            + u.camera_right.xyz * (v.quad.x * size)
            + u.camera_up.xyz * (v.quad.y * size);
        out.position = u.view_proj * vec4<f32>(world_pos, 1.0);
    } else {
        let clip = u.view_proj * vec4<f32>(world_center, 1.0);
        if clip.w <= 0.0 || clip.z < 0.0 || clip.z > clip.w {
            out.position = vec4<f32>(0.0, 0.0, 2.0, 1.0);
            return out;
        }
        let vp = max(u.viewport.xy, vec2<f32>(1.0, 1.0));
        let offset = v.quad * ((abs(size) * 2.0) / vp) * clip.w;
        out.position = vec4<f32>(clip.xy + offset, clip.z, clip.w);
    }
    return out;
}

@fragment
fn fs_reactive_point(in: PointReactiveOut) -> @location(0) vec4<f32> {
    let slope = fwidth(in.position.z);
    let r2 = dot(in.uv, in.uv);
    if r2 >= 1.0 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let disc = in.alpha * (1.0 - smoothstep(0.3025, 1.0, r2));
    if disc < 0.004 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let w = clamp(0.45 + 0.50 * disc, 0.45, 0.95);
    return vec4<f32>(unoccluded_weight(in.position, slope, w), 0.0, 0.0, 1.0);
}
"#;
