//! WGSL compute shader sources and uniform builder for [`super::cull_gpu::GpuMeshletCuller`].

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec4};
use relic_core::{Camera, Frustum, Projection, decompose_world_cull_scale};

use super::cull_gpu::{ClusterCullPhase, GpuMeshletDrawSlot};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct MeshletCullUniforms {
    pub world: [[f32; 4]; 4],
    pub frustum_planes: [[f32; 4]; 6],
    /// `xyz` = cull camera eye, `w` = `max_scale`.
    pub camera_eye_scale: [f32; 4],
    /// `xyz` = cull camera forward, `w` = `lod_error_threshold_px`.
    pub camera_fwd_thresh: [f32; 4],
    /// `[proj_scale, near, is_ortho (1.0 or 0.0), 0.0]`.
    pub lod_proj: [f32; 4],
    pub hiz_view: [[f32; 4]; 4],
    /// `[p00, p11, p22, p32]`.
    pub hiz_proj: [f32; 4],
    /// `[p23, p33, off_x, off_y]`.
    pub hiz_proj_ext: [f32; 4],
    /// `[near, depth_eps, is_ortho, require_inside_screen]`.
    pub hiz_clip: [f32; 4],
    /// `[src_w, src_h, hiz_enabled, hiz_mip_count]`.
    pub hiz_info: [u32; 4],
    /// `[cluster_count, cluster_capacity, phase (0..=2), flags (bit0=frustum, bit1=cone)]`.
    pub counts_flags: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<MeshletCullUniforms>() == 352);

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct MeshletPackUniforms {
    /// `[pairs_base_u32, count_ctrl_word (23 = early, 31 = late), max_indices, 0]`.
    pub params: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<MeshletPackUniforms>() == 16);

pub(super) fn cameras_match(a: &Camera, b: &Camera) -> bool {
    let ma = a.view_proj().to_cols_array();
    let mb = b.view_proj().to_cols_array();
    ma.iter()
        .zip(mb.iter())
        .all(|(x, y)| (*x - *y).abs() <= 1e-3)
}

pub(super) fn build_cull_uniforms(
    slot: &GpuMeshletDrawSlot,
    phase: ClusterCullPhase,
    hiz: Option<(&wgpu::TextureView, &Camera, u32, u32, u32)>,
    require_inside_screen: bool,
) -> MeshletCullUniforms {
    let (max_scale, uniform_pos_scale, _) = decompose_world_cull_scale(slot.world);
    let frustum = Frustum::from_camera(&slot.cull_camera);
    let frustum_planes = frustum
        .planes
        .map(|p| [p.normal.x, p.normal.y, p.normal.z, p.d]);

    let vh = slot.viewport_height.max(1.0);
    let proj_scale = 0.5 * vh * slot.cull_camera.proj_matrix().y_axis.y.abs().max(1e-5);
    let (near, is_ortho) = match slot.cull_camera.projection {
        Projection::Perspective { near, .. } | Projection::AsymmetricPerspective { near, .. } => {
            (near.max(1e-4), 0.0_f32)
        }
        Projection::Orthographic { near, .. } => (near, 1.0_f32),
    };
    let fwd = slot.cull_camera.forward();

    let (hiz_view, hiz_proj, hiz_proj_ext, hiz_clip, hiz_info) =
        if let Some((_, hcam, sw, sh, mips)) = hiz {
            let p = hcam.proj_matrix();
            let h_is_ortho = matches!(hcam.projection, Projection::Orthographic { .. });
            let (off_x, off_y) = if h_is_ortho {
                (p.w_axis.x, p.w_axis.y)
            } else {
                (p.z_axis.x, p.z_axis.y)
            };
            let h_near = hcam.projection.near().max(1e-4);
            (
                hcam.view_matrix().to_cols_array_2d(),
                [p.x_axis.x, p.y_axis.y, p.z_axis.z, p.w_axis.z],
                [p.z_axis.w, p.w_axis.w, off_x, off_y],
                [
                    h_near,
                    2.5e-5,
                    if h_is_ortho { 1.0 } else { 0.0 },
                    if require_inside_screen { 1.0 } else { 0.0 },
                ],
                [sw, sh, 1, mips],
            )
        } else {
            (
                Mat4::IDENTITY.to_cols_array_2d(),
                Vec4::ZERO.to_array(),
                Vec4::ZERO.to_array(),
                Vec4::ZERO.to_array(),
                [1, 1, 0, 0],
            )
        };

    let mut flags = 0_u32;
    if slot.frustum_culled {
        flags |= 1;
    }
    if slot.cone_culled && uniform_pos_scale {
        flags |= 2;
    }

    MeshletCullUniforms {
        world: slot.world.to_cols_array_2d(),
        frustum_planes,
        camera_eye_scale: [
            slot.cull_camera.eye.x,
            slot.cull_camera.eye.y,
            slot.cull_camera.eye.z,
            max_scale,
        ],
        camera_fwd_thresh: [fwd.x, fwd.y, fwd.z, slot.lod_error_threshold_px.max(0.0)],
        lod_proj: [proj_scale, near, is_ortho, 0.0],
        hiz_view,
        hiz_proj,
        hiz_proj_ext,
        hiz_clip,
        hiz_info,
        counts_flags: [
            slot.cluster_count,
            slot.cluster_capacity,
            phase as u32,
            flags,
        ],
    }
}

pub(super) const MESHLET_CULL_WGSL: &str = r#"
struct GpuMeshletCluster {
    bound_sphere: vec4<f32>,
    cone_axis_cutoff: vec4<f32>,
    lod_bound: vec4<f32>,
    parent_bound: vec4<f32>,
    errors_and_indices: vec4<u32>,
};

struct MeshletCullUniforms {
    world: mat4x4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
    camera_eye_scale: vec4<f32>,
    camera_fwd_thresh: vec4<f32>,
    lod_proj: vec4<f32>,
    hiz_view: mat4x4<f32>,
    hiz_proj: vec4<f32>,
    hiz_proj_ext: vec4<f32>,
    hiz_clip: vec4<f32>,
    hiz_info: vec4<u32>,
    counts_flags: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: MeshletCullUniforms;
@group(0) @binding(1) var<storage, read> clusters: array<GpuMeshletCluster>;
@group(0) @binding(2) var<storage, read_write> work_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> ctrl_buf: array<atomic<u32>, 32>;
@group(0) @binding(4) var hiz_tex: texture_2d_array<f32>;

fn projected_error_px_exceeds(
    local_sphere: vec4<f32>,
    local_error: f32,
    threshold_px: f32,
) -> bool {
    if local_error < 0.0 {
        return true;
    }
    if local_error == 0.0 {
        return false;
    }
    let scale = u.camera_eye_scale.w;
    let world_err = local_error * scale;
    let proj_scale = u.lod_proj.x;
    if u.lod_proj.z > 0.5 {
        return (world_err * proj_scale) > threshold_px;
    }
    let world_center = (u.world * vec4<f32>(local_sphere.xyz, 1.0)).xyz;
    let world_radius = max(local_sphere.w * scale, 0.0);
    let dist = distance(u.camera_eye_scale.xyz, world_center) - world_radius;
    if dist <= u.lod_proj.y {
        return true;
    }
    return ((world_err * proj_scale) / dist) > threshold_px;
}

fn sphere_in_frustum(center: vec3<f32>, radius: f32) -> bool {
    let neg_r = -max(radius, 0.0);
    for (var i: u32 = 0u; i < 6u; i = i + 1u) {
        let p = u.frustum_planes[i];
        if (dot(p.xyz, center) + p.w) < neg_r {
            return false;
        }
    }
    return true;
}

fn cluster_is_backfacing(center: vec3<f32>, radius: f32, local_axis: vec3<f32>, cutoff: f32) -> bool {
    if cutoff >= 1.0 {
        return false;
    }
    let world_vec = (u.world * vec4<f32>(local_axis, 0.0)).xyz;
    let len_sq = dot(world_vec, world_vec);
    if len_sq <= 1e-16 {
        return false;
    }
    let axis = world_vec * inverseSqrt(len_sq);
    let c = clamp(cutoff, 0.0, 1.0);
    if u.lod_proj.z > 0.5 {
        return dot(u.camera_fwd_thresh.xyz, axis) > c;
    }
    let to_center = center - u.camera_eye_scale.xyz;
    let dist = length(to_center);
    let r = max(radius, 0.0);
    if dist <= r {
        return false;
    }
    return dot(to_center, axis) > (dist * c + r);
}

fn sphere_visible_in_hiz(world_center: vec3<f32>, radius: f32) -> bool {
    if u.hiz_info.z == 0u || u.hiz_info.w == 0u {
        return true;
    }
    let r = max(radius, 0.0);
    let cv = (u.hiz_view * vec4<f32>(world_center, 1.0)).xyz;
    let d = -cv.z;
    let z_near = u.hiz_clip.x;
    let d_near = d - r;
    if d_near <= z_near {
        return true;
    }

    let p00 = u.hiz_proj.x;
    let p11 = u.hiz_proj.y;
    let p22 = u.hiz_proj.z;
    let p32 = u.hiz_proj.w;
    let p23 = u.hiz_proj_ext.x;
    let p33 = u.hiz_proj_ext.y;
    let off_x = u.hiz_proj_ext.z;
    let off_y = u.hiz_proj_ext.w;

    let z_clip = p22 * (-d_near) + p32;
    let w_clip = p23 * (-d_near) + p33;
    if w_clip <= 1e-6 {
        return true;
    }
    let z_min = z_clip / w_clip;
    if z_min <= 0.0 {
        return true;
    }
    let z_test = max(z_min - u.hiz_clip.y, 0.0);

    var ndc_min_x: f32;
    var ndc_max_x: f32;
    var ndc_min_y: f32;
    var ndc_max_y: f32;

    if u.hiz_clip.z > 0.5 {
        let x0 = p00 * (cv.x - r) + off_x;
        let x1 = p00 * (cv.x + r) + off_x;
        let y0 = p11 * (cv.y - r) + off_y;
        let y1 = p11 * (cv.y + r) + off_y;
        ndc_min_x = min(x0, x1);
        ndc_max_x = max(x0, x1);
        ndc_min_y = min(y0, y1);
        ndc_max_y = max(y0, y1);
    } else {
        let denom = d * d - r * r;
        if denom <= 1e-8 {
            return true;
        }
        let inv_denom = 1.0 / denom;
        let ax = sqrt(max(cv.x * cv.x + denom, 0.0));
        let ay = sqrt(max(cv.y * cv.y + denom, 0.0));
        let mx0 = (cv.x * d - r * ax) * inv_denom;
        let mx1 = (cv.x * d + r * ax) * inv_denom;
        let my0 = (cv.y * d - r * ay) * inv_denom;
        let my1 = (cv.y * d + r * ay) * inv_denom;
        ndc_min_x = min(p00 * mx0, p00 * mx1) + off_x;
        ndc_max_x = max(p00 * mx0, p00 * mx1) + off_x;
        ndc_min_y = min(p11 * my0, p11 * my1) + off_y;
        ndc_max_y = max(p11 * my0, p11 * my1) + off_y;
    }

    let u_min_raw = 0.5 * ndc_min_x + 0.5;
    let u_max_raw = 0.5 * ndc_max_x + 0.5;
    let v_min_raw = 0.5 - 0.5 * ndc_max_y;
    let v_max_raw = 0.5 - 0.5 * ndc_min_y;

    if u.hiz_clip.w > 0.5 {
        if u_min_raw < 0.0 || u_max_raw > 1.0 || v_min_raw < 0.0 || v_max_raw > 1.0 {
            return true;
        }
    } else {
        if u_max_raw < 0.0 || u_min_raw > 1.0 || v_max_raw < 0.0 || v_min_raw > 1.0 {
            return false;
        }
    }

    let src_w = u.hiz_info.x;
    let src_h = u.hiz_info.y;
    let fw = f32(src_w);
    let fh = f32(src_h);
    let max_px_x = f32(src_w - 1u);
    let max_px_y = f32(src_h - 1u);

    let px_min = u32(clamp(floor(clamp(u_min_raw, 0.0, 1.0) * fw - 0.5), 0.0, max_px_x));
    let px_max = u32(clamp(ceil(clamp(u_max_raw, 0.0, 1.0) * fw + 0.5), 0.0, max_px_x));
    let py_min = u32(clamp(floor(clamp(v_min_raw, 0.0, 1.0) * fh - 0.5), 0.0, max_px_y));
    let py_max = u32(clamp(ceil(clamp(v_max_raw, 0.0, 1.0) * fh + 0.5), 0.0, max_px_y));

    let span = max(px_max - px_min, py_max - py_min);
    let mip_cap = u.hiz_info.w - 1u;
    var mip = min(select(0u, 31u - countLeadingZeros(span), span > 1u), mip_cap);
    if mip > 0u {
        let finer = mip - 1u;
        let shift_f = finer + 1u;
        if ((px_max >> shift_f) - (px_min >> shift_f) <= 1u)
            && ((py_max >> shift_f) - (py_min >> shift_f) <= 1u) {
            mip = finer;
        }
    }

    let shift = mip + 1u;
    let mip_dims = vec2<u32>(textureDimensions(hiz_tex, i32(mip)));
    let tx0 = min(px_min >> shift, mip_dims.x - 1u);
    let tx1 = min(px_max >> shift, mip_dims.x - 1u);
    let ty0 = min(py_min >> shift, mip_dims.y - 1u);
    let ty1 = min(py_max >> shift, mip_dims.y - 1u);

    let d00 = textureLoad(hiz_tex, vec2<i32>(i32(tx0), i32(ty0)), 0, i32(mip)).r;
    let d10 = textureLoad(hiz_tex, vec2<i32>(i32(tx1), i32(ty0)), 0, i32(mip)).r;
    let d01 = textureLoad(hiz_tex, vec2<i32>(i32(tx0), i32(ty1)), 0, i32(mip)).r;
    let d11 = textureLoad(hiz_tex, vec2<i32>(i32(tx1), i32(ty1)), 0, i32(mip)).r;
    let max_hiz = max(max(d00, d10), max(d01, d11));

    return !(z_test > max_hiz);
}

@compute @workgroup_size(64, 1, 1)
fn cs_cull_clusters(@builtin(global_invocation_id) gid: vec3<u32>) {
    let count = u.counts_flags.x;
    let cap = u.counts_flags.y;
    let phase = u.counts_flags.z;
    let flags = u.counts_flags.w;
    let scale = u.camera_eye_scale.w;

    if phase == 2u {
        let cand_count = min(atomicLoad(&ctrl_buf[19]), cap);
        if gid.x >= cand_count {
            return;
        }
        let cid = work_buf[cap * 4u + gid.x];
        let c = clusters[cid];
        let world_center = (u.world * vec4<f32>(c.bound_sphere.xyz, 1.0)).xyz;
        let world_radius = c.bound_sphere.w * scale;
        if sphere_visible_in_hiz(world_center, world_radius) {
            let tri_count = c.errors_and_indices.w;
            let dst_base = atomicAdd(&ctrl_buf[8], tri_count * 3u);
            let slot = atomicAdd(&ctrl_buf[31], 1u);
            atomicAdd(&ctrl_buf[20], 1u);
            atomicAdd(&ctrl_buf[25], 1u);
            atomicAdd(&ctrl_buf[26], tri_count);
            if slot < cap {
                let pair_off = cap * 2u + slot * 2u;
                work_buf[pair_off] = cid;
                work_buf[pair_off + 1u] = dst_base;
            }
        } else {
            atomicAdd(&ctrl_buf[30], 1u);
        }
        return;
    }

    if gid.x >= count {
        return;
    }
    let cid = gid.x;
    let c = clusters[cid];
    if scale <= 0.0 {
        atomicAdd(&ctrl_buf[27], 1u);
        return;
    }

    let thresh_px = u.camera_fwd_thresh.w;
    let lod_err = bitcast<f32>(c.errors_and_indices.x);
    let parent_err = bitcast<f32>(c.errors_and_indices.y);
    if projected_error_px_exceeds(c.lod_bound, lod_err, thresh_px)
        || !projected_error_px_exceeds(c.parent_bound, parent_err, thresh_px)
    {
        atomicAdd(&ctrl_buf[29], 1u);
        return;
    }

    let world_center = (u.world * vec4<f32>(c.bound_sphere.xyz, 1.0)).xyz;
    let world_radius = c.bound_sphere.w * scale;

    if (flags & 1u) != 0u && !sphere_in_frustum(world_center, world_radius) {
        atomicAdd(&ctrl_buf[27], 1u);
        return;
    }

    if (flags & 2u) != 0u
        && cluster_is_backfacing(
            world_center,
            world_radius,
            c.cone_axis_cutoff.xyz,
            c.cone_axis_cutoff.w,
        )
    {
        atomicAdd(&ctrl_buf[28], 1u);
        return;
    }

    if !sphere_visible_in_hiz(world_center, world_radius) {
        if phase == 1u {
            let cslot = atomicAdd(&ctrl_buf[19], 1u);
            if cslot < cap {
                work_buf[cap * 4u + cslot] = cid;
            }
        } else {
            atomicAdd(&ctrl_buf[30], 1u);
        }
        return;
    }

    let tri_count = c.errors_and_indices.w;
    let dst_base = atomicAdd(&ctrl_buf[0], tri_count * 3u);
    let slot = atomicAdd(&ctrl_buf[23], 1u);
    atomicAdd(&ctrl_buf[16], 1u);
    atomicAdd(&ctrl_buf[25], 1u);
    atomicAdd(&ctrl_buf[26], tri_count);
    if slot < cap {
        let pair_off = slot * 2u;
        work_buf[pair_off] = cid;
        work_buf[pair_off + 1u] = dst_base;
    }
}
"#;

pub(super) const MESHLET_PACK_WGSL: &str = r#"
struct GpuMeshletCluster {
    bound_sphere: vec4<f32>,
    cone_axis_cutoff: vec4<f32>,
    lod_bound: vec4<f32>,
    parent_bound: vec4<f32>,
    errors_and_indices: vec4<u32>,
};

struct MeshletPackUniforms {
    params: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: MeshletPackUniforms;
@group(0) @binding(1) var<storage, read> dag_indices: array<u32>;
@group(0) @binding(2) var<storage, read> clusters: array<GpuMeshletCluster>;
@group(0) @binding(3) var<storage, read> work_buf: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_indices: array<u32>;

@compute @workgroup_size(128, 1, 1)
fn cs_pack_indices(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let pair_off = u.params.x + wgid.x * 2u;
    let cid = work_buf[pair_off];
    let dst_base = work_buf[pair_off + 1u];
    let c = clusters[cid];
    let src_base = c.errors_and_indices.z;
    let tri_count = c.errors_and_indices.w;

    if tid >= tri_count {
        return;
    }
    let out_pos = dst_base + tid * 3u;
    if out_pos + 2u >= u.params.z {
        return;
    }
    let in_pos = src_base + tid * 3u;
    out_indices[out_pos] = dag_indices[in_pos];
    out_indices[out_pos + 1u] = dag_indices[in_pos + 1u];
    out_indices[out_pos + 2u] = dag_indices[in_pos + 2u];
}
"#;
