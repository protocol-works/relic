//! Fused final-substep PBD velocity recovery and 256-byte-row-aligned `Rgba32Float` Geometry-Image
//! staging pack kernel (`cs_finalize_and_pack`) for [`super::cloth::GpuSpringCloth`].

pub(in crate::compute) const CLOTH_FINALIZE_PACK_WGSL: &str = r#"
struct ClothSimNode {
    pos_inv_mass: vec4<f32>,
    prev_or_vel: vec4<f32>,
};

struct ClothSimUniforms {
    grid_counts: vec4<u32>,
    rest_stiff_damp: vec4<f32>,
    gravity_dt: vec4<f32>,
    wind_turb: vec4<f32>,
    sphere: vec4<f32>,
    time_sweep: vec4<f32>,
    origin_frame_dt: vec4<f32>,
    extent_pins: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: ClothSimUniforms;
@group(0) @binding(1) var<storage, read> src_nodes: array<ClothSimNode>;
@group(0) @binding(2) var<storage, read_write> dst_nodes: array<ClothSimNode>;
@group(0) @binding(3) var<storage, read_write> dst_texels: array<vec4<f32>>;

fn recover_vel(vert: ClothSimNode, inv_sub_dt: f32) -> vec3<f32> {
    if vert.pos_inv_mass.w <= 0.0 {
        return vec3<f32>(0.0);
    }
    return ((vert.pos_inv_mass.xyz - vert.prev_or_vel.xyz) * inv_sub_dt) * 0.68;
}

@compute @workgroup_size(64)
fn cs_finalize_and_pack(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let count = u.grid_counts.z;
    if idx >= count {
        return;
    }
    let cols_u = u.grid_counts.x;
    let rows_u = u.grid_counts.y;
    let row_stride = (u.grid_counts.w & 0x7FFFFFFFu) >> 1u;
    let cols = i32(cols_u);
    let rows = i32(rows_u);
    let c_u = idx % cols_u;
    let r_u = idx / cols_u;
    let c = i32(c_u);
    let r = i32(r_u);

    var v = src_nodes[idx];
    if v.pos_inv_mass.w <= 0.0 {
        v.prev_or_vel = vec4<f32>(0.0);
        dst_nodes[idx] = v;
        dst_texels[r_u * row_stride + c_u] = vec4<f32>(v.pos_inv_mass.xyz, 0.0);
        return;
    }

    let inv_sub_dt = 1.0 / max(u.gravity_dt.w, 1e-5);
    var nb_vel_sum = vec3<f32>(0.0);
    var nb_count = 0.0;
    if c > 0 {
        nb_vel_sum += recover_vel(src_nodes[u32(r * cols + (c - 1))], inv_sub_dt);
        nb_count += 1.0;
    }
    if (c + 1) < cols {
        nb_vel_sum += recover_vel(src_nodes[u32(r * cols + (c + 1))], inv_sub_dt);
        nb_count += 1.0;
    }
    if r > 0 {
        nb_vel_sum += recover_vel(src_nodes[u32((r - 1) * cols + c)], inv_sub_dt);
        nb_count += 1.0;
    }
    if (r + 1) < rows {
        nb_vel_sum += recover_vel(src_nodes[u32((r + 1) * cols + c)], inv_sub_dt);
        nb_count += 1.0;
    }

    let tag = bitcast<u32>(v.prev_or_vel.w);
    let has_contact = (tag & 0x1FFu) != 0u;
    let contact_friction = f32(tag & 0xFFu) * (1.0 / 255.0);
    var raw_vel = recover_vel(v, inv_sub_dt);
    if nb_count > 0.0 {
        raw_vel = mix(raw_vel, nb_vel_sum / nb_count, 0.32);
    }
    if contact_friction > 0.0 {
        raw_vel = raw_vel * clamp(1.0 - contact_friction * 0.18, 0.65, 0.98);
    }
    let vel = clamp(raw_vel, vec3<f32>(-15.0), vec3<f32>(15.0));
    let support_flag = select(0.0, 1.0, has_contact);
    v.prev_or_vel = vec4<f32>(vel, support_flag);
    dst_nodes[idx] = v;
    dst_texels[r_u * row_stride + c_u] = vec4<f32>(v.pos_inv_mass.xyz, support_flag);
}
"#;
