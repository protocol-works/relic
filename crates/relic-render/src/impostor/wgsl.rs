//! Portable WGSL shader for hardware-instanced octahedral / hemioctahedral impostors
//! ([`super::ImpostorPass`]).
//!
//! Evaluates 3-cell simplex barycentric blending across octahedral or hemioctahedral view tiles
//! with ray-plane depth parallax, object-to-world normal reconstruction, `@builtin(frag_depth)` 3D
//! depth perturbation, directional CSM shadows, backlit foliage translucency, AgX / HDR output,
//! and distance fog — requiring only [`wgpu::Features::empty()`].

/// Builds the complete WGSL source for [`super::ImpostorPass`] (including AgX tone mapping).
pub(crate) fn build_impostor_wgsl() -> String {
    format!("{IMPOSTOR_BODY_WGSL}\n{}", crate::post::TONEMAP_AGX_WGSL)
}

const IMPOSTOR_BODY_WGSL: &str = r#"
const PI: f32 = 3.14159265359;

struct ShadowSlot {
    light_view_proj: mat4x4<f32>,
    atlas_rect_bias: vec4<f32>,
};

struct ImpostorUniforms {
    view_proj: mat4x4<f32>,
    // xyz = camera eye, w = 1.0 when orthographic else 0.0.
    camera_pos: vec4<f32>,
    // xyz = normalized camera forward, w = direct exposure (> 0) or 1.0.
    camera_forward: vec4<f32>,
    // x = grid_size, y = tile_size, z = 1.0 for FullOctahedral else 0.0, w = alpha_cutoff.
    atlas_params: vec4<f32>,
    // x = parallax_strength, y = depth_scale, z = roughness, w = translucency.
    shading_params: vec4<f32>,
    // xyz = sun direction, w = sun intensity.
    sun_dir_intensity: vec4<f32>,
    // rgb = linear sun color, w = 1.0 for HDR output else 0.0.
    sun_color_hdr: vec4<f32>,
    // rgb = linear ambient color, w = ambient intensity.
    ambient_color_int: vec4<f32>,
    // rgb = linear hemisphere sky color, w = hemisphere intensity.
    hemi_sky_int: vec4<f32>,
    // rgb = linear hemisphere ground color, w = environment intensity.
    hemi_ground_env: vec4<f32>,
    // rgb = linear fog color, w = fog near.
    fog_color_near: vec4<f32>,
    // x = fog range (0 = off), y = CSM slot count, z = shadow atlas size, w = 1.0 for nearest cell.
    fog_range_shadow: vec4<f32>,
    csm_splits: vec4<f32>,
    shadow_slots: array<ShadowSlot, 4>,
};

@group(0) @binding(0) var<uniform> u: ImpostorUniforms;
@group(0) @binding(1) var shadow_atlas: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;

@group(1) @binding(0) var atlas_sampler: sampler;
@group(1) @binding(1) var albedo_atlas: texture_2d<f32>;
@group(1) @binding(2) var normal_depth_atlas: texture_2d<f32>;

struct VertIn {
    @location(0) quad: vec2<f32>,
    @location(1) inst_pos_radius: vec4<f32>,
    @location(2) inst_rot: vec4<f32>,
    @location(3) inst_tint_shadow: vec4<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) p_local: vec3<f32>,
    @location(2) @interpolate(flat) center_radius: vec4<f32>,
    @location(3) @interpolate(flat) inst_rot: vec4<f32>,
    @location(4) @interpolate(flat) tint_shadow: vec4<f32>,
    @location(5) @interpolate(flat) cells_packed: vec4<u32>,
    @location(6) @interpolate(flat) blend_weights: vec4<f32>,
    @location(7) @interpolate(flat) v_local: vec3<f32>,
};

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn quat_rotate_inv(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qc = vec4<f32>(-q.xyz, q.w);
    return quat_rotate(qc, v);
}

fn oct_encode_y(d_in: vec3<f32>) -> vec2<f32> {
    let len2 = dot(d_in, d_in);
    let d = select(vec3<f32>(0.0, 1.0, 0.0), d_in * inverseSqrt(max(len2, 1e-12)), len2 > 1e-12);
    let inv_l1 = 1.0 / max(abs(d.x) + abs(d.y) + abs(d.z), 1e-12);
    var ox = d.x * inv_l1;
    var oz = d.z * inv_l1;
    if (d.y < 0.0) {
        let sx = select(-1.0, 1.0, ox >= 0.0);
        let sz = select(-1.0, 1.0, oz >= 0.0);
        let nx = (1.0 - abs(oz)) * sx;
        let nz = (1.0 - abs(ox)) * sz;
        ox = nx;
        oz = nz;
    }
    return clamp(vec2<f32>(ox, oz), vec2<f32>(-1.0), vec2<f32>(1.0));
}

fn oct_decode_y(e: vec2<f32>) -> vec3<f32> {
    var nx = e.x;
    var nz = e.y;
    let ny = 1.0 - abs(nx) - abs(nz);
    let t = max(-ny, 0.0);
    nx += select(t, -t, nx >= 0.0);
    nz += select(t, -t, nz >= 0.0);
    return normalize(vec3<f32>(nx, ny, nz));
}

fn hemi_oct_encode_y(d_in: vec3<f32>) -> vec2<f32> {
    let clamped = vec3<f32>(d_in.x, max(d_in.y, 0.0), d_in.z);
    let len2 = dot(clamped, clamped);
    let d = select(vec3<f32>(0.0, 1.0, 0.0), clamped * inverseSqrt(max(len2, 1e-12)), len2 > 1e-12);
    let inv_l1 = 1.0 / max(abs(d.x) + d.y + abs(d.z), 1e-12);
    let ox = d.x * inv_l1;
    let oz = d.z * inv_l1;
    return clamp(vec2<f32>(ox + oz, ox - oz), vec2<f32>(-1.0), vec2<f32>(1.0));
}

fn hemi_oct_decode_y(e: vec2<f32>) -> vec3<f32> {
    let dx = 0.5 * (e.x + e.y);
    let dz = 0.5 * (e.x - e.y);
    let dy = max(1.0 - abs(dx) - abs(dz), 0.0);
    return normalize(vec3<f32>(dx, dy, dz));
}

fn encode_mode_uv(dir: vec3<f32>, full_oct: bool) -> vec2<f32> {
    let signed_oct = select(hemi_oct_encode_y(dir), oct_encode_y(dir), full_oct);
    return 0.5 * signed_oct + vec2<f32>(0.5);
}

fn decode_cell_dir(cell: vec2<u32>, grid_size: u32, full_oct: bool) -> vec3<f32> {
    let denom = max(f32(grid_size) - 1.0, 1.0);
    let uv = vec2<f32>(f32(cell.x) / denom, f32(cell.y) / denom);
    let signed_oct = uv * 2.0 - vec2<f32>(1.0);
    return select(hemi_oct_decode_y(signed_oct), oct_decode_y(signed_oct), full_oct);
}

struct CellBasis {
    right: vec3<f32>,
    up: vec3<f32>,
    dir: vec3<f32>,
};

fn build_cell_basis(dir_in: vec3<f32>) -> CellBasis {
    let forward = normalize(dir_in);
    let raw_right = cross(vec3<f32>(0.0, 1.0, 0.0), forward);
    let r_len2 = dot(raw_right, raw_right);
    let right = select(
        vec3<f32>(1.0, 0.0, 0.0),
        raw_right * inverseSqrt(max(r_len2, 1e-12)),
        r_len2 > 1e-8,
    );
    let raw_up = cross(forward, right);
    let u_len2 = dot(raw_up, raw_up);
    let up = select(
        vec3<f32>(0.0, 0.0, -1.0),
        raw_up * inverseSqrt(max(u_len2, 1e-12)),
        u_len2 > 1e-8,
    );
    var b: CellBasis;
    b.right = right;
    b.up = up;
    b.dir = forward;
    return b;
}

@vertex
fn vs_main(v: VertIn) -> VertOut {
    let center = v.inst_pos_radius.xyz;
    let radius = max(v.inst_pos_radius.w, 1e-4);
    var to_eye: vec3<f32>;
    if (u.camera_pos.w >= 0.5) {
        to_eye = normalize(-u.camera_forward.xyz);
    } else {
        let diff = u.camera_pos.xyz - center;
        let d2 = dot(diff, diff);
        to_eye = select(vec3<f32>(0.0, 0.0, 1.0), diff * inverseSqrt(max(d2, 1e-12)), d2 > 1e-12);
    }

    let bb_basis = build_cell_basis(to_eye);
    let world_pos = center + (bb_basis.right * v.quad.x + bb_basis.up * v.quad.y) * radius;
    let p_local = quat_rotate_inv(v.inst_rot, world_pos - center) / radius;
    let v_local = normalize(quat_rotate_inv(v.inst_rot, to_eye));

    let grid_n = clamp(u32(u.atlas_params.x + 0.5), 2u, 16u);
    let full_oct = u.atlas_params.z >= 0.5;
    let uv = encode_mode_uv(v_local, full_oct);
    let scaled = uv * f32(grid_n - 1u);
    let max_base = grid_n - 2u;
    let bx = min(u32(max(floor(scaled.x), 0.0)), max_base);
    let by = min(u32(max(floor(scaled.y), 0.0)), max_base);
    let fx = clamp(scaled.x - f32(bx), 0.0, 1.0);
    let fy = clamp(scaled.y - f32(by), 0.0, 1.0);

    var c0 = vec2<u32>(bx, by);
    var c1: vec2<u32>;
    var c2 = vec2<u32>(bx + 1u, by + 1u);
    var w: vec3<f32>;
    if (fx >= fy) {
        c1 = vec2<u32>(bx + 1u, by);
        w = vec3<f32>(1.0 - fx, fx - fy, fy);
    } else {
        c1 = vec2<u32>(bx, by + 1u);
        w = vec3<f32>(1.0 - fy, fy - fx, fx);
    }
    if (u.fog_range_shadow.w >= 0.5) {
        let nx = min(u32(max(floor(scaled.x + 0.5), 0.0)), grid_n - 1u);
        let ny = min(u32(max(floor(scaled.y + 0.5), 0.0)), grid_n - 1u);
        c0 = vec2<u32>(nx, ny);
        w = vec3<f32>(1.0, 0.0, 0.0);
    }

    var out: VertOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.p_local = p_local;
    out.center_radius = vec4<f32>(center, radius);
    out.inst_rot = v.inst_rot;
    out.tint_shadow = v.inst_tint_shadow;
    out.cells_packed = vec4<u32>(
        c0.x | (c0.y << 16u),
        c1.x | (c1.y << 16u),
        c2.x | (c2.y << 16u),
        grid_n,
    );
    out.blend_weights = vec4<f32>(w, 0.0);
    out.v_local = v_local;
    return out;
}

struct CellSample {
    albedo: vec4<f32>,
    normal: vec3<f32>,
    dir: vec3<f32>,
    lz: f32,
};

fn tile_atlas_uv(cell: vec2<u32>, grid_f: f32, tile_f: f32, proj_xy: vec2<f32>) -> vec2<f32> {
    let half_texel = 0.5 / max(tile_f, 1.0);
    let local_uv = clamp(
        vec2<f32>(0.5 * proj_xy.x + 0.5, 0.5 - 0.5 * proj_xy.y),
        vec2<f32>(half_texel),
        vec2<f32>(1.0 - half_texel),
    );
    return (vec2<f32>(f32(cell.x), f32(cell.y)) + local_uv) / max(grid_f, 1.0);
}

fn sample_impostor_cell(
    packed_cell: u32,
    grid_n: u32,
    p_local: vec3<f32>,
    inc_local: vec3<f32>,
    weight: f32,
) -> CellSample {
    var s: CellSample;
    s.albedo = vec4<f32>(0.0);
    s.normal = vec3<f32>(0.0, 1.0, 0.0);
    s.dir = vec3<f32>(0.0, 1.0, 0.0);
    s.lz = 0.0;
    if (weight <= 1e-4) {
        return s;
    }

    let cell = vec2<u32>(packed_cell & 0xffffu, packed_cell >> 16u);
    let full_oct = u.atlas_params.z >= 0.5;
    let dir_k = decode_cell_dir(cell, grid_n, full_oct);
    let basis = build_cell_basis(dir_k);
    s.dir = basis.dir;

    let denom = min(dot(inc_local, basis.dir), -0.25);
    let p_plane = p_local - inc_local * (dot(p_local, basis.dir) / denom);
    let base_xy = vec2<f32>(dot(p_plane, basis.right), dot(p_plane, basis.up));
    if (max(abs(base_xy.x), abs(base_xy.y)) > 1.25) {
        return s;
    }

    let grid_f = f32(grid_n);
    let tile_f = max(u.atlas_params.y, 1.0);
    let mid_uv = tile_atlas_uv(cell, grid_f, tile_f, base_xy);
    let nd_mid = textureSampleLevel(normal_depth_atlas, atlas_sampler, mid_uv, 0.0);
    let lz_mid = 1.0 - 2.0 * nd_mid.a;

    let slope = vec2<f32>(dot(inc_local, basis.right), dot(inc_local, basis.up)) / denom;
    let par_xy = base_xy + slope * (lz_mid * u.shading_params.x);
    if (max(abs(par_xy.x), abs(par_xy.y)) > 1.0) {
        return s;
    }

    let par_uv = tile_atlas_uv(cell, grid_f, tile_f, par_xy);
    let alb = textureSampleLevel(albedo_atlas, atlas_sampler, par_uv, 0.0);
    let nd = textureSampleLevel(normal_depth_atlas, atlas_sampler, par_uv, 0.0);
    s.albedo = alb;
    s.normal = normalize(nd.xyz * 2.0 - vec3<f32>(1.0));
    s.lz = 1.0 - 2.0 * nd.a;
    return s;
}

fn sample_impostor_csm_shadow(world_pos: vec3<f32>, world_n: vec3<f32>) -> f32 {
    let slot_count = u32(u.fog_range_shadow.y + 0.5);
    if (slot_count == 0u) {
        return 1.0;
    }
    let view_depth = dot(world_pos - u.camera_pos.xyz, u.camera_forward.xyz);
    var slot_idx = 0u;
    if (slot_count > 1u && view_depth > u.csm_splits.x) {
        slot_idx = 1u;
    }
    if (slot_count > 2u && view_depth > u.csm_splits.y) {
        slot_idx = 2u;
    }
    if (slot_count > 3u && view_depth > u.csm_splits.z) {
        slot_idx = 3u;
    }
    let slot = u.shadow_slots[slot_idx];
    let biased = world_pos + world_n * (slot.atlas_rect_bias.w * 2.5);
    let lclip = slot.light_view_proj * vec4<f32>(biased, 1.0);
    if (lclip.w <= 1e-6) {
        return 1.0;
    }
    let ndc = lclip.xyz / lclip.w;
    let local_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (local_uv.x <= 0.002 || local_uv.x >= 0.998 || local_uv.y <= 0.002 || local_uv.y >= 0.998) {
        return 1.0;
    }
    let ref_z = clamp(ndc.z, 0.0, 1.0) - slot.atlas_rect_bias.w;
    let atlas_uv = slot.atlas_rect_bias.xy + local_uv * slot.atlas_rect_bias.z;
    let texel = 1.0 / max(u.fog_range_shadow.z, 1.0);
    let s0 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, atlas_uv + vec2<f32>(-0.5, -0.5) * texel, ref_z);
    let s1 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, atlas_uv + vec2<f32>(0.5, -0.5) * texel, ref_z);
    let s2 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, atlas_uv + vec2<f32>(-0.5, 0.5) * texel, ref_z);
    let s3 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, atlas_uv + vec2<f32>(0.5, 0.5) * texel, ref_z);
    return 0.25 * (s0 + s1 + s2 + s3);
}

struct ImpostorFragOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_main(in: VertOut) -> ImpostorFragOut {
    var inc_world: vec3<f32>;
    if (u.camera_pos.w >= 0.5) {
        inc_world = normalize(u.camera_forward.xyz);
    } else {
        inc_world = normalize(in.world_pos - u.camera_pos.xyz);
    }
    let inc_local = normalize(quat_rotate_inv(in.inst_rot, inc_world));
    let grid_n = in.cells_packed.w;
    let w = in.blend_weights.xyz;

    let s0 = sample_impostor_cell(in.cells_packed.x, grid_n, in.p_local, inc_local, w.x);
    let s1 = sample_impostor_cell(in.cells_packed.y, grid_n, in.p_local, inc_local, w.y);
    let s2 = sample_impostor_cell(in.cells_packed.z, grid_n, in.p_local, inc_local, w.z);

    let alpha = w.x * s0.albedo.a + w.y * s1.albedo.a + w.z * s2.albedo.a;
    if (alpha < u.atlas_params.w) {
        discard;
    }

    let cw0 = w.x * s0.albedo.a;
    let cw1 = w.y * s1.albedo.a;
    let cw2 = w.z * s2.albedo.a;
    let inv_cw = 1.0 / max(cw0 + cw1 + cw2, 1e-5);

    let albedo = (s0.albedo.rgb * cw0 + s1.albedo.rgb * cw1 + s2.albedo.rgb * cw2)
        * inv_cw
        * in.tint_shadow.rgb;
    let n_local = normalize((s0.normal * cw0 + s1.normal * cw1 + s2.normal * cw2) * inv_cw);
    let world_n = normalize(quat_rotate(in.inst_rot, n_local));

    let dz_local = (s0.lz * dot(s0.dir, in.v_local) * cw0
        + s1.lz * dot(s1.dir, in.v_local) * cw1
        + s2.lz * dot(s2.dir, in.v_local) * cw2) * inv_cw;
    let surf_world_pos = in.world_pos - inc_world * (dz_local * in.center_radius.w * u.shading_params.y);
    let surf_clip = u.view_proj * vec4<f32>(surf_world_pos, 1.0);
    let frag_depth = clamp(surf_clip.z / max(surf_clip.w, 1e-6), 0.0, 1.0);

    // Real-time PBR + backlit foliage shading from perturbed 3D world normal & position.
    let v = -inc_world;
    let sun_l = normalize(u.sun_dir_intensity.xyz);
    let sun_int = max(u.sun_dir_intensity.w, 0.0);
    var shadow = 1.0;
    if (in.tint_shadow.w >= 0.5 && sun_int > 0.0) {
        shadow = sample_impostor_csm_shadow(surf_world_pos, world_n);
    }

    let raw_ndl = dot(world_n, sun_l);
    let ndotl = max(raw_ndl, 0.0);
    let back_ndl = max(-raw_ndl, 0.0);
    let sun_rad = vec3<f32>(1.0, 0.97, 0.92) * u.sun_color_hdr.rgb * (sun_int * 2.35 * shadow);

    let roughness = clamp(u.shading_params.z, 0.04, 1.0);
    let translucency = clamp(u.shading_params.w, 0.0, 1.0);
    let h = normalize(v + sun_l);
    let ndoth = max(dot(world_n, h), 0.0);
    let ndotv = max(dot(world_n, v), 1e-3);
    let a = roughness * roughness;
    let a2 = max(a * a, 1e-4);
    let denom_d = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / max(PI * denom_d * denom_d, 1e-8);
    let f_sch = 0.04 + 0.96 * pow(clamp(1.0 - max(dot(v, h), 0.0), 0.0, 1.0), 5.0);
    let spec = vec3<f32>(d_ggx * f_sch * 0.25 / max(ndotv * 0.7 + 0.3, 1e-3)) * ndotl;
    let diff = albedo * ((1.0 / PI) * ((1.0 - translucency * 0.35) * ndotl + translucency * back_ndl));

    let sky_t = clamp(world_n.y * 0.5 + 0.5, 0.0, 1.0);
    var hemi = mix(vec3<f32>(0.32, 0.30, 0.28), vec3<f32>(0.88, 0.92, 1.0), sky_t)
        * u.ambient_color_int.rgb
        * u.ambient_color_int.w;
    if (u.hemi_sky_int.w > 0.0) {
        hemi += mix(u.hemi_ground_env.rgb, u.hemi_sky_int.rgb, sky_t) * u.hemi_sky_int.w;
    }

    var lo = (diff + spec) * sun_rad + albedo * hemi;
//@hook:    let hook_here = _relic_hook_at(surf_world_pos);
//@hook:    lo = _relic_hook_grade(lo, hook_here);

    var shaded: vec3<f32>;
    if (u.sun_color_hdr.w >= 0.5) {
        shaded = lo;
    } else {
        let exposure = select(1.0, u.camera_forward.w, u.camera_forward.w > 1e-4);
        shaded = tonemap_agx(max(lo * exposure, vec3<f32>(0.0)));
    }

    var rgb = shaded;
    if (u.fog_range_shadow.x > 1e-4) {
        let dist = length(surf_world_pos - u.camera_pos.xyz);
        let fog = clamp((dist - u.fog_color_near.w) / u.fog_range_shadow.x, 0.0, 1.0);
        if (fog > 0.0) {
//@hook:            let fog_rgb = _relic_hook_grade(u.fog_color_near.rgb, hook_here);
//@hook:            rgb = mix(shaded, fog_rgb, fog);
            rgb = mix(shaded, u.fog_color_near.rgb, fog); //@nohook
        }
    }

    var out: ImpostorFragOut;
    out.color = vec4<f32>(rgb, 1.0);
    out.depth = frag_depth;
    return out;
}
"#;
