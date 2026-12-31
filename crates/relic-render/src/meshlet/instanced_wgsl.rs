//! WGSL compute culler and vertex-pulling lit/depth shaders for GPU-driven instanced
//! [`relic_core::MeshletMesh`] batches (`--features compute`).

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use relic_core::{
    Camera, Frustum, MAX_MESHLET_TRIANGLES, MeshletInstance, Projection, decompose_world_cull_scale,
};

use crate::mesh::wgsl::{MESH_COMMON_HEADER_WGSL, mesh_fragment_wgsl, mesh_fragment_wgsl_mode};

use super::types::GpuVisInstance;

/// Maximum vertex count pulled per hardware instance (`MAX_MESHLET_TRIANGLES * 3 = 372`).
pub(super) const MAX_CLUSTER_DRAW_VERTS: u32 = (MAX_MESHLET_TRIANGLES as u32) * 3;

impl GpuVisInstance {
    /// Packs `inst` composed under parent node matrix `parent_world` with resolved global
    /// `material_index`.
    pub(super) fn from_instance_with_material(
        parent_world: Mat4,
        inst: &MeshletInstance,
        material_index: u32,
    ) -> Self {
        let world = parent_world * inst.transform.local_matrix();
        let (max_scale, uniform_pos, _) = decompose_world_cull_scale(world);
        let c0 = world.x_axis.truncate();
        let c1 = world.y_axis.truncate();
        let c2 = world.z_axis.truncate();
        let det = c0.dot(c1.cross(c2));
        let (scale, rot, pos) = if det.is_finite() && det.abs() > 1e-18 {
            world.to_scale_rotation_translation()
        } else {
            (
                glam::Vec3::ONE,
                glam::Quat::IDENTITY,
                world.w_axis.truncate(),
            )
        };
        Self {
            pos_scale_x: [pos.x, pos.y, pos.z, scale.x],
            scale_yz_max: [
                scale.y,
                scale.z,
                max_scale,
                if uniform_pos { 1.0 } else { 0.0 },
            ],
            rotation: rot.to_array(),
            tint_rgb: inst.color,
            material_index,
        }
    }
}

/// Uniform block (`160` bytes, 16-byte aligned) for `cs_cull_instanced_meshlets`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct InstancedMeshletCullUniforms {
    pub frustum_planes: [[f32; 4]; 6],
    pub camera_eye_thresh: [f32; 4],
    pub camera_fwd_proj: [f32; 4],
    pub lod_params: [f32; 4],
    pub counts_flags: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<InstancedMeshletCullUniforms>() == 160);

pub(super) fn build_instanced_cull_uniforms(
    cull_camera: &Camera,
    viewport_height: f32,
    lod_error_threshold_px: f32,
    instance_count: u32,
    cluster_count: u32,
    pair_capacity: u32,
    frustum_culled: bool,
    cone_culled: bool,
) -> InstancedMeshletCullUniforms {
    let frustum = Frustum::from_camera(cull_camera);
    let frustum_planes = frustum
        .planes
        .map(|p| [p.normal.x, p.normal.y, p.normal.z, p.d]);
    let vh = viewport_height.max(1.0);
    let proj_scale = 0.5 * vh * cull_camera.proj_matrix().y_axis.y.abs().max(1e-5);
    let (near, is_ortho) = match cull_camera.projection {
        Projection::Perspective { near, .. } | Projection::AsymmetricPerspective { near, .. } => {
            (near.max(1e-4), 0.0_f32)
        }
        Projection::Orthographic { near, .. } => (near, 1.0_f32),
    };
    let fwd = cull_camera.forward();
    let mut flags = 0_u32;
    if frustum_culled {
        flags |= 1;
    }
    if cone_culled {
        flags |= 2;
    }
    InstancedMeshletCullUniforms {
        frustum_planes,
        camera_eye_thresh: [
            cull_camera.eye.x,
            cull_camera.eye.y,
            cull_camera.eye.z,
            lod_error_threshold_px.max(0.0),
        ],
        camera_fwd_proj: [fwd.x, fwd.y, fwd.z, proj_scale],
        lod_params: [near, is_ortho, 0.0, 0.0],
        counts_flags: [instance_count, cluster_count, pair_capacity, flags],
    }
}

/// GPU compute shader evaluating per-instance continuous DAG LOD, 6-plane frustum, and normal-cone
/// backface culling across all `(instance_idx, cluster_idx)` pairs.
pub(super) const INSTANCED_MESHLET_CULL_WGSL: &str = r#"
struct GpuMeshletCluster {
    bound_sphere: vec4<f32>,
    cone_axis_cutoff: vec4<f32>,
    lod_bound: vec4<f32>,
    parent_bound: vec4<f32>,
    errors_and_indices: vec4<u32>,
};

struct GpuMeshletInstance {
    pos_scale_x: vec4<f32>,
    scale_yz_max: vec4<f32>,
    rotation: vec4<f32>,
    tint_r: f32,
    tint_g: f32,
    tint_b: f32,
    material_index: u32,
};

struct InstancedMeshletCullUniforms {
    frustum_planes: array<vec4<f32>, 6>,
    camera_eye_thresh: vec4<f32>,
    camera_fwd_proj: vec4<f32>,
    lod_params: vec4<f32>,
    counts_flags: vec4<u32>,
};

@group(0) @binding(0) var<uniform> cu: InstancedMeshletCullUniforms;
@group(0) @binding(1) var<storage, read> clusters: array<GpuMeshletCluster>;
@group(0) @binding(2) var<storage, read> instances: array<GpuMeshletInstance>;
@group(0) @binding(3) var<storage, read_write> visible_pairs: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> ctrl: array<atomic<u32>>;

fn quat_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn transform_point(inst: GpuMeshletInstance, p: vec3<f32>) -> vec3<f32> {
    let s = vec3<f32>(inst.pos_scale_x.w, inst.scale_yz_max.x, inst.scale_yz_max.y);
    return inst.pos_scale_x.xyz + quat_rot(inst.rotation, p * s);
}

fn projected_error_px(world_center: vec3<f32>, world_radius: f32, world_err: f32) -> f32 {
    if world_err <= 0.0 {
        return 0.0;
    }
    let proj_scale = cu.camera_fwd_proj.w;
    if cu.lod_params.y > 0.5 {
        return world_err * proj_scale;
    }
    let d = max(length(world_center - cu.camera_eye_thresh.xyz) - world_radius, cu.lod_params.x);
    return (world_err / d) * proj_scale;
}

@compute @workgroup_size(64)
fn cs_cull_instanced_meshlets(@builtin(global_invocation_id) gid: vec3<u32>) {
    let inst_count = cu.counts_flags.x;
    let cluster_count = cu.counts_flags.y;
    let total_pairs = inst_count * cluster_count;
    let tid = gid.x;
    if tid >= total_pairs {
        return;
    }

    let inst_idx = tid / cluster_count;
    let cluster_idx = tid - inst_idx * cluster_count;
    let inst = instances[inst_idx];
    let c = clusters[cluster_idx];
    let max_scale = inst.scale_yz_max.z;
    let thresh = cu.camera_eye_thresh.w;

    atomicAdd(&ctrl[4u], 1u);

    let lod_err_local = bitcast<f32>(c.errors_and_indices.x);
    let parent_err_raw = bitcast<f32>(c.errors_and_indices.y);
    let lod_center = transform_point(inst, c.lod_bound.xyz);
    let lod_px = projected_error_px(lod_center, c.lod_bound.w * max_scale, lod_err_local * max_scale);
    if lod_px > thresh {
        atomicAdd(&ctrl[9u], 1u);
        return;
    }
    if parent_err_raw >= 0.0 {
        let p_center = transform_point(inst, c.parent_bound.xyz);
        let p_px = projected_error_px(p_center, c.parent_bound.w * max_scale, parent_err_raw * max_scale);
        if p_px <= thresh {
            atomicAdd(&ctrl[9u], 1u);
            return;
        }
    }

    let world_center = transform_point(inst, c.bound_sphere.xyz);
    let world_radius = c.bound_sphere.w * max_scale;
    if (cu.counts_flags.w & 1u) != 0u {
        for (var i = 0u; i < 6u; i = i + 1u) {
            let pl = cu.frustum_planes[i];
            if dot(pl.xyz, world_center) + pl.w < -world_radius {
                atomicAdd(&ctrl[7u], 1u);
                return;
            }
        }
    }

    if (cu.counts_flags.w & 2u) != 0u && cu.lod_params.y < 0.5 && inst.scale_yz_max.w > 0.5 {
        let cutoff = c.cone_axis_cutoff.w;
        if cutoff < 0.9999 {
            let world_axis = normalize(quat_rot(inst.rotation, c.cone_axis_cutoff.xyz));
            let to_cam = cu.camera_eye_thresh.xyz - world_center;
            let dist = length(to_cam);
            if dist > world_radius && dot(to_cam / dist, world_axis) < -(cutoff + world_radius / dist) {
                atomicAdd(&ctrl[8u], 1u);
                return;
            }
        }
    }

    let slot = atomicAdd(&ctrl[1u], 1u);
    if slot < cu.counts_flags.z {
        visible_pairs[slot] = vec2<u32>(inst_idx, cluster_idx);
        atomicAdd(&ctrl[5u], 1u);
        atomicAdd(&ctrl[6u], c.errors_and_indices.w);
    }
}
"#;

const INSTANCED_MESHLET_VERTEX_WGSL: &str = r#"
struct GpuInstanceBlock {
    pos_emissive: vec4<f32>,
    scale_fog: vec4<f32>,
    rotation: vec4<f32>,
    color_metallic: vec4<f32>,
    material_params: vec4<f32>,
    uv_transform: vec4<f32>,
    shadow_flags: vec4<f32>,
    physical_params: vec4<f32>,
    sheen_params: vec4<f32>,
    volume_iridescence: vec4<f32>,
    aniso_film: vec4<f32>,
    lightmap_transform: vec4<f32>,
};

struct MeshletDrawUniforms {
    inst: GpuInstanceBlock,
    // [debug_mode, use_mat_table, mat_count, 0]
    debug_flags: vec4<f32>,
    _pad0: vec4<f32>,
    _pad1: vec4<f32>,
    _pad2: vec4<f32>,
};

struct RawMeshletVert {
    px: f32,
    py: f32,
    pz: f32,
    normal_oct: u32,
    uv_f16: u32,
    cluster_meta: u32,
};

struct GpuMeshletCluster {
    bound_sphere: vec4<f32>,
    cone_axis_cutoff: vec4<f32>,
    lod_bound: vec4<f32>,
    parent_bound: vec4<f32>,
    errors_and_indices: vec4<u32>,
};

struct GpuMeshletInstance {
    pos_scale_x: vec4<f32>,
    scale_yz_max: vec4<f32>,
    rotation: vec4<f32>,
    tint_r: f32,
    tint_g: f32,
    tint_b: f32,
    material_index: u32,
};

struct GpuMeshletMaterial {
    albedo_roughness: vec4<f32>,
    emissive_metallic: vec4<f32>,
    coat_params: vec2<f32>,
    material_class: u32,
    detail_kind: u32,
    detail_params: vec4<f32>,
};

@group(2) @binding(0) var<uniform> draw_u: MeshletDrawUniforms;
@group(2) @binding(1) var<storage, read> raw_verts: array<RawMeshletVert>;
@group(2) @binding(2) var<storage, read> dag_indices: array<u32>;
@group(2) @binding(3) var<storage, read> clusters: array<GpuMeshletCluster>;
@group(2) @binding(4) var<storage, read> instances: array<GpuMeshletInstance>;
@group(2) @binding(5) var<storage, read> visible_pairs: array<vec2<u32>>;
@group(2) @binding(6) var<storage, read> inst_materials: array<GpuMeshletMaterial>;

fn decode_oct_normal(e: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    return normalize(n);
}

fn meshlet_hash_rgb(seed: u32) -> vec3<f32> {
    var h = seed * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    let hue = fract(f32(h & 0xffffu) * (1.0 / 65536.0));
    let sat = 0.68 + 0.22 * (f32((h >> 16u) & 0xffu) * (1.0 / 255.0));
    let val = 0.76 + 0.20 * (f32((h >> 24u) & 0xffu) * (1.0 / 255.0));
    let k = vec3<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0);
    let p = abs(fract(vec3<f32>(hue) + k) * 6.0 - vec3<f32>(3.0));
    let srgb = val * mix(
        vec3<f32>(1.0),
        clamp(p - vec3<f32>(1.0), vec3<f32>(0.0), vec3<f32>(1.0)),
        sat,
    );
    return pow(srgb, vec3<f32>(2.2));
}

fn meshlet_debug_rgb(cluster_meta: u32) -> vec3<f32> {
    let cid = cluster_meta & 0x00ffffffu;
    let lod = (cluster_meta >> 24u) & 0xffu;
    return meshlet_hash_rgb(cid ^ (lod * 1013904223u));
}

fn meshlet_class_rgb(cls: u32) -> vec3<f32> {
    if cls == 1u {
        return vec3<f32>(0.96, 0.56, 0.06);
    }
    if cls == 2u {
        return vec3<f32>(0.92, 0.09, 0.52);
    }
    return vec3<f32>(0.06, 0.34, 0.94);
}

@vertex
fn vs_instanced_main(
    @builtin(vertex_index) v_idx: u32,
    @builtin(instance_index) pair_idx: u32,
) -> VertOut {
    var out: VertOut;
    let pair = visible_pairs[pair_idx];
    let c = clusters[pair.y];
    let idx_count = c.errors_and_indices.w * 3u;
    if v_idx >= idx_count {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        return out;
    }

    let vid = dag_indices[c.errors_and_indices.z + v_idx];
    let rv = raw_verts[vid];
    let inst = instances[pair.x];
    let base = draw_u.inst;

    let scale = vec3<f32>(inst.pos_scale_x.w, inst.scale_yz_max.x, inst.scale_yz_max.y);
    let local_pos = vec3<f32>(rv.px, rv.py, rv.pz);
    let world_pos = inst.pos_scale_x.xyz + quat_rotate(inst.rotation, local_pos * scale);
    let safe_scale = max(abs(scale), vec3<f32>(1e-5));
    let local_normal = decode_oct_normal(unpack2x16snorm(rv.normal_oct));
    let world_normal = normalize(quat_rotate(inst.rotation, local_normal / safe_scale));
    let uv = unpack2x16float(rv.uv_f16);
    let tint = vec3<f32>(inst.tint_r, inst.tint_g, inst.tint_b);

    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = world_normal;
    out.uv = uv * base.uv_transform.xy + base.uv_transform.zw;
    out.emissive_fog_shadow_ao = vec4<f32>(
        base.pos_emissive.w,
        base.scale_fog.w,
        base.shadow_flags.x,
        base.shadow_flags.y,
    );
    out.cutoff_thickness = vec2<f32>(base.shadow_flags.z, base.shadow_flags.w);
    out.volume_iridescence = base.volume_iridescence;
    out.aniso_film = base.aniso_film;
    out.lightmap_uv = uv * base.lightmap_transform.xy + base.lightmap_transform.zw;

    let dbg = u32(draw_u.debug_flags.x + 0.5);
    let mat_count = max(u32(draw_u.debug_flags.z + 0.5), 1u);
    let gmat = inst_materials[min(inst.material_index, mat_count - 1u)];
    if dbg == 1u {
        out.color_metallic = vec4<f32>(meshlet_debug_rgb(rv.cluster_meta), 0.04);
        out.mat_params = vec4<f32>(0.52, 0.22, 1.0, 0.0);
        out.physical_params = vec4<f32>(0.0, 0.08, 0.0, 1.5);
        out.sheen_params = vec4<f32>(0.0, 0.0, 0.0, 0.5);
        out.emissive_fog_shadow_ao.x = 0.0;
    } else if dbg == 2u {
        out.color_metallic = vec4<f32>(meshlet_hash_rgb((pair_idx * 128u + v_idx / 3u) * 1664525u), 0.04);
        out.mat_params = vec4<f32>(0.52, 0.22, 1.0, 0.0);
        out.physical_params = vec4<f32>(0.0, 0.08, 0.0, 1.5);
        out.sheen_params = vec4<f32>(0.0, 0.0, 0.0, 0.5);
        out.emissive_fog_shadow_ao.x = 0.0;
    } else if dbg == 3u {
        out.color_metallic = vec4<f32>(meshlet_class_rgb(min(gmat.material_class, 2u)), 0.04);
        out.mat_params = vec4<f32>(0.52, 0.22, 1.0, 0.0);
        out.physical_params = vec4<f32>(0.0, 0.08, 0.0, 1.5);
        out.sheen_params = vec4<f32>(0.0, 0.0, 0.0, 0.5);
        out.emissive_fog_shadow_ao.x = 0.0;
    } else if draw_u.debug_flags.y > 0.5 {
        let em = max(gmat.emissive_metallic.xyz, vec3<f32>(0.0));
        let max_em = max(em.x, max(em.y, em.z));
        let base_alb = max(gmat.albedo_roughness.xyz * tint, vec3<f32>(0.0));
        let eff_alb = select(base_alb, max(base_alb, em / max(max_em, 1e-3)), max_em > 1e-3);
        let max_alb = max(eff_alb.x, max(eff_alb.y, max(eff_alb.z, 1e-3)));
        out.color_metallic = vec4<f32>(eff_alb, clamp(gmat.emissive_metallic.w, 0.0, 1.0));
        out.mat_params = vec4<f32>(clamp(gmat.albedo_roughness.w, 0.04, 1.0), base.material_params.y, 1.0, base.material_params.w);
        out.physical_params = vec4<f32>(clamp(gmat.coat_params.x, 0.0, 1.0), clamp(gmat.coat_params.y, 0.04, 1.0), 0.0, clamp(gmat.detail_params.w, 1.0, 2.5));
        out.sheen_params = base.sheen_params;
        out.emissive_fog_shadow_ao.x = select(0.0, max_em / (max_alb * 1.15), max_em > 1e-3);
    } else {
        out.color_metallic = vec4<f32>(base.color_metallic.rgb * tint, base.color_metallic.a);
        out.mat_params = base.material_params;
        out.physical_params = base.physical_params;
        out.sheen_params = base.sheen_params;
    }
    return out;
}
"#;

/// Depth-only vertex-pulling shader for instanced meshlet camera depth pre-pass.
pub(super) const INSTANCED_MESHLET_DEPTH_WGSL: &str = r#"
struct InstancedDepthUniforms {
    view_proj: mat4x4<f32>,
};

struct RawMeshletVert {
    px: f32,
    py: f32,
    pz: f32,
    normal_oct: u32,
    uv_f16: u32,
    cluster_meta: u32,
};

struct GpuMeshletCluster {
    bound_sphere: vec4<f32>,
    cone_axis_cutoff: vec4<f32>,
    lod_bound: vec4<f32>,
    parent_bound: vec4<f32>,
    errors_and_indices: vec4<u32>,
};

struct GpuMeshletInstance {
    pos_scale_x: vec4<f32>,
    scale_yz_max: vec4<f32>,
    rotation: vec4<f32>,
    tint_r: f32,
    tint_g: f32,
    tint_b: f32,
    material_index: u32,
};

@group(0) @binding(0) var<uniform> du: InstancedDepthUniforms;
@group(0) @binding(1) var<storage, read> raw_verts: array<RawMeshletVert>;
@group(0) @binding(2) var<storage, read> dag_indices: array<u32>;
@group(0) @binding(3) var<storage, read> clusters: array<GpuMeshletCluster>;
@group(0) @binding(4) var<storage, read> instances: array<GpuMeshletInstance>;
@group(0) @binding(5) var<storage, read> visible_pairs: array<vec2<u32>>;

fn quat_rot_d(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

struct DepthOut {
    @invariant @builtin(position) clip_pos: vec4<f32>,
};

@vertex
fn vs_instanced_depth(
    @builtin(vertex_index) v_idx: u32,
    @builtin(instance_index) pair_idx: u32,
) -> DepthOut {
    var out: DepthOut;
    let pair = visible_pairs[pair_idx];
    let c = clusters[pair.y];
    if v_idx >= c.errors_and_indices.w * 3u {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        return out;
    }
    let vid = dag_indices[c.errors_and_indices.z + v_idx];
    let rv = raw_verts[vid];
    let inst = instances[pair.x];
    let scale = vec3<f32>(inst.pos_scale_x.w, inst.scale_yz_max.x, inst.scale_yz_max.y);
    let world_pos = inst.pos_scale_x.xyz + quat_rot_d(inst.rotation, vec3<f32>(rv.px, rv.py, rv.pz) * scale);
    out.clip_pos = du.view_proj * vec4<f32>(world_pos, 1.0);
    return out;
}
"#;

/// Builds the lit vertex-pulling instanced meshlet WGSL module.
pub(super) fn build_instanced_meshlet_lit_wgsl(solid: bool, coverage: bool) -> String {
    if solid {
        format!(
            "{MESH_COMMON_HEADER_WGSL}\n{INSTANCED_MESHLET_VERTEX_WGSL}\n{}",
            mesh_fragment_wgsl_mode(true, false, false)
        )
    } else {
        format!(
            "{MESH_COMMON_HEADER_WGSL}\n{INSTANCED_MESHLET_VERTEX_WGSL}\n{}",
            mesh_fragment_wgsl(coverage)
        )
    }
}
