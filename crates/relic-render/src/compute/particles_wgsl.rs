//! WGSL compute integration and hardware-instanced billboard shaders for
//! [`super::GpuParticleSystem`].

pub(super) const PARTICLE_DEPTH_1X_DECL: &str = r#"
@group(1) @binding(0) var scene_depth: texture_depth_2d;

fn load_scene_depth(px: vec2<i32>) -> f32 {
    return textureLoad(scene_depth, px, 0);
}

fn scene_depth_dims() -> vec2<u32> {
    return textureDimensions(scene_depth);
}
"#;

pub(super) const PARTICLE_DEPTH_MSAA_DECL: &str = r#"
@group(1) @binding(0) var scene_depth: texture_depth_multisampled_2d;

fn load_scene_depth(px: vec2<i32>) -> f32 {
    return textureLoad(scene_depth, px, 0);
}

fn scene_depth_dims() -> vec2<u32> {
    return textureDimensions(scene_depth);
}
"#;

pub(super) const PARTICLE_COMPUTE_BINDINGS_WGSL: &str = r#"
const TAU: f32 = 6.28318530718;

struct SimParticle {
    pos_life: vec4<f32>,
    vel_size: vec4<f32>,
    color: vec4<f32>,
};

struct SimUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    emitter_origin_radius: vec4<f32>,
    attractor_pos_strength: vec4<f32>,
    gravity_drag: vec4<f32>,
    curl_time_dt: vec4<f32>,
    size_floor: vec4<f32>,
    counts_flags: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> particles: array<SimParticle>;
@group(0) @binding(4) var<storage, read> bvh_nodes: array<BvhNode>;
@group(0) @binding(5) var<storage, read> bvh_tris: array<BvhTri>;
@group(0) @binding(6) var<uniform> colliders: GpuPrimitiveBank;
"#;

pub(super) const PARTICLE_COMPUTE_BODY_WGSL: &str = r#"
fn pcg_hash(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(state: ptr<function, u32>) -> f32 {
    let next = pcg_hash(*state);
    *state = next;
    return f32(next) * (1.0 / 4294967296.0);
}

fn lattice_potential_hash(hx: u32) -> vec3<f32> {
    let h = pcg_hash(hx);
    let q = vec3<u32>(h & 1023u, (h >> 10u) & 1023u, (h >> 20u) & 1023u);
    return vec3<f32>(q) * (2.0 / 1023.0) - vec3<f32>(1.0);
}

fn curl_noise_3d(p: vec3<f32>) -> vec3<f32> {
    let fl = floor(p);
    let i0 = vec3<i32>(fl);
    let f = p - fl;
    let f2 = f * f;
    let w = f2 * f * (f * (f * 6.0 - 15.0) + 10.0);
    let fm1 = f - vec3<f32>(1.0);
    let dw = 30.0 * f2 * fm1 * fm1;

    let bx0 = u32(i0.x) * 73856093u;
    let bx1 = bx0 + 73856093u;
    let by0 = u32(i0.y) * 19349663u;
    let by1 = by0 + 19349663u;
    let bz0 = u32(i0.z) * 83492791u;
    let bz1 = bz0 + 83492791u;

    let c000 = lattice_potential_hash(bx0 ^ by0 ^ bz0);
    let c100 = lattice_potential_hash(bx1 ^ by0 ^ bz0);
    let c010 = lattice_potential_hash(bx0 ^ by1 ^ bz0);
    let c110 = lattice_potential_hash(bx1 ^ by1 ^ bz0);
    let c001 = lattice_potential_hash(bx0 ^ by0 ^ bz1);
    let c101 = lattice_potential_hash(bx1 ^ by0 ^ bz1);
    let c011 = lattice_potential_hash(bx0 ^ by1 ^ bz1);
    let c111 = lattice_potential_hash(bx1 ^ by1 ^ bz1);

    let dx00 = c100 - c000;
    let dx10 = c110 - c010;
    let dx01 = c101 - c001;
    let dx11 = c111 - c011;

    let x00 = c000 + dx00 * w.x;
    let x10 = c010 + dx10 * w.x;
    let x01 = c001 + dx01 * w.x;
    let x11 = c011 + dx11 * w.x;

    let dpsi_dx = mix(mix(dx00, dx10, w.y), mix(dx01, dx11, w.y), w.z) * dw.x;
    let dy0 = x10 - x00;
    let dy1 = x11 - x01;
    let dpsi_dy = mix(dy0, dy1, w.z) * dw.y;
    let y0 = x00 + dy0 * w.y;
    let y1 = x01 + dy1 * w.y;
    let dpsi_dz = (y1 - y0) * dw.z;

    return vec3<f32>(
        dpsi_dz.y - dpsi_dy.z,
        dpsi_dx.z - dpsi_dz.x,
        dpsi_dy.x - dpsi_dx.y,
    );
}

fn cosmic_color(u_pal: f32, bright: f32) -> vec4<f32> {
    let gold = vec3<f32>(1.00, 0.66, 0.16);
    let cyan = vec3<f32>(0.14, 0.82, 1.00);
    let magenta = vec3<f32>(0.96, 0.22, 0.78);
    var rgb: vec3<f32>;
    if u_pal < 0.5 {
        rgb = mix(gold, cyan, u_pal * 2.0);
    } else {
        rgb = mix(cyan, magenta, (u_pal - 0.5) * 2.0);
    }
    return vec4<f32>(rgb * bright, 0.9);
}

fn unproject_world(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let w = u.inv_view_proj * ndc;
    return w.xyz / max(abs(w.w), 1e-6);
}

fn respawn_particle(idx: u32, epoch: u32) -> SimParticle {
    var rng = pcg_hash(idx ^ (epoch * 2654435761u + 1013904223u));
    let u1 = rand01(&rng);
    let u2 = rand01(&rng);
    let u3 = rand01(&rng);
    let u_life = rand01(&rng);
    let u_size = rand01(&rng);
    let u_pal = rand01(&rng);
    let u_br = rand01(&rng);

    let cos_t = 2.0 * u1 - 1.0;
    let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
    let phi = TAU * u2;
    let dir = vec3<f32>(sin_t * cos(phi), cos_t, sin_t * sin(phi));
    let rad = max(u.emitter_origin_radius.w, 0.0) * pow(max(u3, 1e-6), 0.33333334);
    var pos = u.emitter_origin_radius.xyz + dir * rad;
    let p_radius = max(u.size_floor.x, 1e-4) * (0.75 + 0.5 * u_size);

    if u.counts_flags.y != 0u {
        pos.y = max(pos.y, u.size_floor.y + p_radius);
    }

    let tangent = vec3<f32>(-dir.z, 0.25 * dir.y, dir.x);
    let vel = tangent * 0.65;
    let life = 1.2 + u_life * 4.8;
    let col = cosmic_color(u_pal, 0.8 + 0.45 * u_br);

    var out: SimParticle;
    out.pos_life = vec4<f32>(pos, life);
    out.vel_size = vec4<f32>(vel, p_radius);
    out.color = col;
    return out;
}

@compute @workgroup_size(256)
fn cs_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= u.counts_flags.x {
        return;
    }

    let dt = u.curl_time_dt.w;
    let pos_life = particles[idx].pos_life;
    let vel_size = particles[idx].vel_size;
    let life = pos_life.w - dt;
    if life <= 0.0 {
        particles[idx] = respawn_particle(idx, u.counts_flags.w + 1u);
        return;
    }

    let pos = pos_life.xyz;
    var vel = vel_size.xyz;
    let raw_size = vel_size.w;
    let radius = max(raw_size, 1e-4);

    var curl_acc = vec3<f32>(0.0);
    if u.curl_time_dt.x != 0.0 {
        let time = u.curl_time_dt.z;
        let curl_q = pos * u.curl_time_dt.y + vec3<f32>(0.0, time * 0.22, time * 0.15);
        curl_acc = curl_noise_3d(curl_q) * u.curl_time_dt.x;
    }

    var attr_acc = vec3<f32>(0.0);
    if u.attractor_pos_strength.w != 0.0 {
        let to_attr = u.attractor_pos_strength.xyz - pos;
        let dist2 = dot(to_attr, to_attr) + 0.12;
        let inv_dist = inverseSqrt(dist2);
        attr_acc = to_attr * (inv_dist * u.attractor_pos_strength.w / max(dist2 * 0.25 + 1.0, 0.25));
    }

    let acc = curl_acc + attr_acc + u.gravity_drag.xyz;
    let damping = u.size_floor.w;
    vel = (vel + acc * dt) * damping;

    var next_pos = pos + vel * dt;
    let restitution = u.size_floor.z;

    let prim_count = colliders.counts_pad.x;
    let has_bvh = colliders.counts_pad.y > 0u && colliders.counts_pad.z > 0u;
    if prim_count > 0u || has_bvh {
        let p_skin = max(radius, 0.008);
        var col_state = CollideState(next_pos, vel, vec3<f32>(0.0), 0u, 0.0);
        if prim_count > 0u {
            col_state = resolve_collider_primitives_point(col_state.pos, col_state.vel, p_skin);
        }
        if has_bvh {
            col_state = resolve_trimesh_bvh(pos, col_state, p_skin, false);
        }
        next_pos = col_state.pos;
        vel = col_state.vel;
    }

    if u.counts_flags.z != 0u {
        let clip = u.view_proj * vec4<f32>(next_pos, 1.0);
        if clip.w > 1e-4 {
            let ndc = clip.xyz / clip.w;
            if abs(ndc.x) < 0.995 && abs(ndc.y) < 0.995 && ndc.z > 0.0 && ndc.z < 1.0 {
                let dims_u = scene_depth_dims();
                let dims = vec2<f32>(max(dims_u, vec2<u32>(1u)));
                let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
                let max_px = max(vec2<i32>(dims_u) - vec2<i32>(1), vec2<i32>(0));
                let px = clamp(vec2<i32>(uv * dims), vec2<i32>(0), max_px);
                let scene_d = load_scene_depth(px);

                if scene_d < 0.9999 && ndc.z >= scene_d {
                    let uv_c = (vec2<f32>(px) + vec2<f32>(0.5)) / dims;
                    let surf_c = unproject_world(uv_c, scene_d);
                    let pen = length(next_pos - surf_c);
                    let thickness = max(length(vel) * dt * 4.0 + radius * 4.0, 0.55);

                    if pen <= thickness {
                        let px_r = clamp(px + vec2<i32>(1, 0), vec2<i32>(0), max_px);
                        let px_l = clamp(px + vec2<i32>(-1, 0), vec2<i32>(0), max_px);
                        let px_d = clamp(px + vec2<i32>(0, 1), vec2<i32>(0), max_px);
                        let px_u = clamp(px + vec2<i32>(0, -1), vec2<i32>(0), max_px);

                        let d_r = load_scene_depth(px_r);
                        let d_l = load_scene_depth(px_l);
                        let d_d = load_scene_depth(px_d);
                        let d_u = load_scene_depth(px_u);

                        let use_r = abs(d_r - scene_d) <= abs(d_l - scene_d);
                        let use_d = abs(d_d - scene_d) <= abs(d_u - scene_d);

                        let px_h = select(px_l, px_r, use_r);
                        let d_h = select(d_l, d_r, use_r);
                        let px_v = select(px_u, px_d, use_d);
                        let d_v = select(d_u, d_d, use_d);

                        let surf_h = unproject_world((vec2<f32>(px_h) + vec2<f32>(0.5)) / dims, d_h);
                        let surf_v = unproject_world((vec2<f32>(px_v) + vec2<f32>(0.5)) / dims, d_v);

                        let dh = select(surf_c - surf_h, surf_h - surf_c, use_r);
                        let dv = select(surf_c - surf_v, surf_v - surf_c, use_d);
                        var n = cross(dv, dh);
                        let n_len2 = dot(n, n);
                        let to_cam = u.camera_pos.xyz - surf_c;
                        if n_len2 > 1e-10 {
                            n = n * inverseSqrt(n_len2);
                            if dot(n, to_cam) < 0.0 {
                                n = -n;
                            }
                        } else {
                            n = normalize(select(vec3<f32>(0.0, 0.0, 1.0), to_cam, dot(to_cam, to_cam) > 1e-8));
                        }

                        next_pos = surf_c + n * (radius + 0.006);
                        let vn = dot(vel, n);
                        if vn < 0.0 {
                            vel = vel - (1.0 + restitution) * vn * n;
                        }
                    }
                }
            }
        }
    }

    if u.counts_flags.y != 0u {
        let min_y = u.size_floor.y + radius;
        if next_pos.y < min_y {
            next_pos.y = min_y;
            if vel.y < 0.0 {
                vel.y = -vel.y * restitution;
                vel.x = vel.x * 0.92;
                vel.z = vel.z * 0.92;
            }
        }
    }

    particles[idx].pos_life = vec4<f32>(next_pos, life);
    particles[idx].vel_size = vec4<f32>(vel, raw_size);
}
"#;

pub(in crate::compute) const PARTICLE_RENDER_WGSL: &str = r#"
// Pure-WGSL IEEE-754 half-float pack/unpack shim; remove once `rune-wgsl/src/msl/` lowers
// `{pack,unpack}2x16float` directly to Metal's `as_type<uint>(half2(...))` / `float2(as_type<half2>(...))`.
fn _relic_f32_to_f16_bits(val: f32) -> u32 {
    let b = bitcast<u32>(val);
    let sign = (b >> 16u) & 0x8000u;
    let exp = i32((b >> 23u) & 0xffu) - 112;
    let mant = b & 0x007fffffu;
    if exp <= 0 {
        if exp < -10 { return sign; }
        return sign | ((mant | 0x00800000u) >> u32(14 - exp));
    }
    if exp >= 31 {
        return sign | 0x7c00u | select(0u, 0x0200u, (b & 0x7fffffffu) > 0x7f800000u);
    }
    return sign | (u32(exp) << 10u) | (mant >> 13u);
}

fn _relic_f16_bits_to_f32(h: u32) -> f32 {
    let sign = (h & 0x8000u) << 16u;
    let exp = (h >> 10u) & 0x1fu;
    let mant = h & 0x03ffu;
    if exp == 0u {
        if mant == 0u { return bitcast<f32>(sign); }
        let v = f32(mant) * (1.0 / 16777216.0);
        return select(v, -v, sign != 0u);
    }
    if exp == 31u {
        return bitcast<f32>(sign | 0x7f800000u | (mant << 13u));
    }
    return bitcast<f32>(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

fn _relic_pack2x16float(v: vec2<f32>) -> u32 {
    return _relic_f32_to_f16_bits(v.x) | (_relic_f32_to_f16_bits(v.y) << 16u);
}

fn _relic_unpack2x16float(p: u32) -> vec2<f32> {
    return vec2<f32>(_relic_f16_bits_to_f32(p & 0xffffu), _relic_f16_bits_to_f32(p >> 16u));
}

struct DrawUniforms {
    view_proj: mat4x4<f32>,
    clip_right: vec4<f32>,
    clip_up: vec4<f32>,
    clip_extent_scale: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: DrawUniforms;

struct VertIn {
    @builtin(vertex_index) vid: u32,
    @location(1) pos_life: vec4<f32>,
    @location(2) radius: f32,
    @location(3) color: vec4<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_xy: vec2<f32>,
    @location(1) @interpolate(flat) packed_color: vec2<u32>,
    //PROBE_VARYINGS
    //@hook:    @location(4) @interpolate(flat) center: vec3<f32>,
};

@vertex
fn vs_main(v: VertIn) -> VertOut {
    var out: VertOut;
    let life_fade = clamp(v.pos_life.w * 2.5, 0.0, 1.0);
    let base_a = v.color.a * life_fade;
    let radius = max(v.radius * u.clip_extent_scale.w, 1e-4);
    let center_clip = u.view_proj * vec4<f32>(v.pos_life.xyz, 1.0);
    let pad_xyz = u.clip_extent_scale.xyz * radius;
    let pad_w = (abs(u.clip_right.w) + abs(u.clip_up.w)) * radius;
    let w_max = center_clip.w + pad_w;

    if v.pos_life.w <= 0.0
        || base_a < 0.0021
        || w_max <= 1e-5
        || abs(center_clip.x) > w_max + pad_xyz.x
        || abs(center_clip.y) > w_max + pad_xyz.y
        || center_clip.z + pad_xyz.z < 0.0
        || center_clip.z - pad_xyz.z > w_max
    {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.local_xy = vec2<f32>(0.0);
        out.packed_color = vec2<u32>(0u);
        //@hook:    out.center = vec3<f32>(0.0);
        return out;
    }

    var extent = 0.973;
    if base_a < 0.85 {
        let r2_max = min(0.947, 0.23809524 * log(max(base_a * 483.33334, 1.0)));
        extent = sqrt(max(r2_max, 0.01));
    }
    // Tight equilateral triangle circumscribing the unit disc (`dot(p, p) <= 1.0`):
    // 1 triangle (3 VS invocations) instead of a 2-triangle quad (4 VS invocations),
    // halving TBDR primitive count and eliminating shared-diagonal 2x2 helper-pixel waste.
    let tri = select(
        select(vec2<f32>(1.7320508, -1.0), vec2<f32>(-1.7320508, -1.0), v.vid == 1u),
        vec2<f32>(0.0, 2.0),
        v.vid == 0u,
    );
    let q = tri * extent;

    out.clip_pos = center_clip + (u.clip_right * q.x + u.clip_up * q.y) * radius;
    out.local_xy = q;
    out.packed_color = vec2<u32>(
        _relic_pack2x16float(v.color.rg),
        _relic_pack2x16float(vec2<f32>(v.color.b, base_a)),
    );
    //@hook:    out.center = v.pos_life.xyz;
    //PROBE_VERTEX
    return out;
}

@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.local_xy, in.local_xy);
    if r2 >= 0.947 {
        discard;
    }
    let rg = _relic_unpack2x16float(in.packed_color.x);
    let ba = _relic_unpack2x16float(in.packed_color.y);
    let falloff = exp2(r2 * -4.32808512) * (1.0 - r2);
    let core = exp2(r2 * -13.70560289) * 0.45;
    let alpha = min(ba.y * (falloff + core), 1.0);
    if alpha < 0.003 {
        discard;
    }
    let rgb = vec3<f32>(rg, ba.x)/*PROBE_SURFACE*/ * (1.0 + core);
    //@hook:    return vec4<f32>(_relic_hook(rgb, in.center), alpha);
    return vec4<f32>(rgb, alpha); //@nohook
}

/// TAA reactive mask: the whole disc a particle may cover.
@fragment
fn fs_mask(in: VertOut) -> @location(0) vec4<f32> {
    if dot(in.local_xy, in.local_xy) > 1.0 {
        discard;
    }
    return vec4<f32>(1.0);
}
"#;

pub(in crate::compute) const PARTICLE_RENDER_F16_WGSL: &str = r#"enable f16;

struct DrawUniforms {
    view_proj: mat4x4<f32>,
    clip_right: vec4<f32>,
    clip_up: vec4<f32>,
    clip_extent_scale: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: DrawUniforms;

struct VertIn {
    @builtin(vertex_index) vid: u32,
    @location(1) pos_life: vec4<f32>,
    @location(2) radius: f32,
    @location(3) color: vec4<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_xy: vec2<f16>,
    @location(1) @interpolate(flat) color: vec4<f16>,
    //PROBE_VARYINGS
    //@hook:    @location(4) @interpolate(flat) center: vec3<f32>,
};

@vertex
fn vs_main(v: VertIn) -> VertOut {
    var out: VertOut;
    let life_fade = clamp(v.pos_life.w * 2.5, 0.0, 1.0);
    let base_a = v.color.a * life_fade;
    let radius = max(v.radius * u.clip_extent_scale.w, 1e-4);
    let center_clip = u.view_proj * vec4<f32>(v.pos_life.xyz, 1.0);
    let pad_xyz = u.clip_extent_scale.xyz * radius;
    let pad_w = (abs(u.clip_right.w) + abs(u.clip_up.w)) * radius;
    let w_max = center_clip.w + pad_w;

    if v.pos_life.w <= 0.0
        || base_a < 0.0021
        || w_max <= 1e-5
        || abs(center_clip.x) > w_max + pad_xyz.x
        || abs(center_clip.y) > w_max + pad_xyz.y
        || center_clip.z + pad_xyz.z < 0.0
        || center_clip.z - pad_xyz.z > w_max
    {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.local_xy = vec2<f16>(0.0h);
        out.color = vec4<f16>(0.0h);
        //@hook:    out.center = vec3<f32>(0.0);
        return out;
    }

    var extent = 0.973;
    if base_a < 0.85 {
        let r2_max = min(0.947, 0.23809524 * log(max(base_a * 483.33334, 1.0)));
        extent = sqrt(max(r2_max, 0.01));
    }
    let tri = select(
        select(vec2<f32>(1.7320508, -1.0), vec2<f32>(-1.7320508, -1.0), v.vid == 1u),
        vec2<f32>(0.0, 2.0),
        v.vid == 0u,
    );
    let q = tri * extent;

    out.clip_pos = center_clip + (u.clip_right * q.x + u.clip_up * q.y) * radius;
    out.local_xy = vec2<f16>(q);
    out.color = vec4<f16>(vec3<f16>(v.color.rgb), f16(base_a));
    //@hook:    out.center = v.pos_life.xyz;
    //PROBE_VERTEX
    return out;
}

@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.local_xy, in.local_xy);
    if r2 >= 0.947h {
        discard;
    }
    let falloff = exp2(r2 * -4.328085h) * (1.0h - r2);
    let core = exp2(r2 * -13.705603h) * 0.45h;
    let alpha = min(in.color.a * (falloff + core), 1.0h);
    if alpha < 0.003h {
        discard;
    }
    let rgb = vec3<f32>(in.color.rgb)/*PROBE_SURFACE*/ * f32(1.0h + core);
    //@hook:    return vec4<f32>(_relic_hook(rgb, in.center), f32(alpha));
    return vec4<f32>(rgb, f32(alpha)); //@nohook
}

/// TAA reactive mask: the whole disc a particle may cover.
@fragment
fn fs_mask(in: VertOut) -> @location(0) vec4<f32> {
    if dot(in.local_xy, in.local_xy) > 1.0h {
        discard;
    }
    return vec4<f32>(1.0);
}
"#;
