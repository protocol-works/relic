//! Portable WGSL compute photon-differential tracer (`cs_trace_caustic_photons`) and hardware
//! additive Gaussian splat pass (`vs_caustic_splat` / `fs_caustic_splat`) for
//! [`super::SpectralCausticsPass`].
//!
//! - Traces `N × N` (`256 × 256` = `65,536` default) light-space photons across 3 spectral Cauchy
//!   wavelength bands (`R = 650 nm`, `G = 532 nm`, `B = 460 nm`) through animated Gerstner water
//!   surfaces, refractive glass spheres, symmetric biconvex lenses, and 5-plane triangular prisms.
//! - Uses an `18 × 18` `var<workgroup>` shared-memory tile (`9,072` bytes `< 16 KiB` WebGPU
//!   downlevel limit) so every thread traces **1** ray per spectral band while evaluating exact
//!   2D Jacobian area compression `I = clamp(Area_in / Area_out, 0, max_gain)` with silhouette-safe
//!   one-sided finite differences.
//! - Writes `GpuCausticPhoton` records into a `STORAGE | VERTEX` buffer drawn in a single
//!   hardware-instanced additive render pass (`draw(0..18, 0..photon_count)`) into the `Rgba16Float`
//!   Light-Space Spectral Caustic Map — zero floating-point atomics, zero vertex-stage storage
//!   buffers, and zero `STORAGE_BINDING` on any render target.

/// Shared WGSL struct declarations matching [`super::extract::CausticUniforms`].
pub(super) const CAUSTICS_HEADER_WGSL: &str = r#"
struct CausticShadowSlot {
    light_view_proj: mat4x4<f32>,
    atlas_rect_bias: vec4<f32>,
};

struct GpuCausticEmitter {
    pos_kind: vec4<f32>,
    axis_x: vec4<f32>,
    axis_y: vec4<f32>,
    axis_z: vec4<f32>,
    ior_rgb_int: vec4<f32>,
    tint_atten: vec4<f32>,
    extra: vec4<f32>,
};

struct GpuCausticReceiver {
    min_active: vec4<f32>,
    max_pad: vec4<f32>,
};

struct CausticUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    light_origin: vec4<f32>,
    light_right: vec4<f32>,
    light_up: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_radiance_disp: vec4<f32>,
    sky_up_shadow: vec4<f32>,
    sky_ground_exp: vec4<f32>,
    camera_pos_time: vec4<f32>,
    viewport: vec4<f32>,
    solver_params: vec4<f32>,
    grid_params: vec4<f32>,
    temporal_params: vec4<f32>,
    counts: vec4<u32>,
    shadows: array<CausticShadowSlot, 4>,
    emitters: array<GpuCausticEmitter, 16>,
    receivers: array<GpuCausticReceiver, 24>,
};
"#;

/// Compute shader `cs_trace_caustic_photons` (`@workgroup_size(16, 16, 1)`).
#[cfg(feature = "compute")]
pub(super) const CAUSTICS_TRACE_COMPUTE_WGSL: &str = r#"
struct GpuCausticPhoton {
    uv_rg: vec4<f32>,
    uv_b_rad: vec4<f32>,
    gain_rgb: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: CausticUniforms;
@group(0) @binding(1) var<storage, read_write> photons: array<GpuCausticPhoton>;
@group(0) @binding(2) var<storage, read_write> indirect_args: array<atomic<u32>, 4>;

// 18x18 workgroup tile (16x16 threads + 1-texel halo): 324 * 36 + 8 = 11,672 bytes (< 16 KiB limit).
var<workgroup> wg_uv_r: array<vec2<f32>, 324>;
var<workgroup> wg_uv_g: array<vec2<f32>, 324>;
var<workgroup> wg_uv_b: array<vec2<f32>, 324>;
var<workgroup> wg_trans_rg: array<u32, 324>;
var<workgroup> wg_trans_bk: array<u32, 324>;
var<workgroup> wg_meta: array<u32, 324>;
var<workgroup> wg_active_count: atomic<u32>;
var<workgroup> wg_base_out: u32;

struct RefractedPhoton {
    uv_r: vec2<f32>,
    uv_g: vec2<f32>,
    uv_b: vec2<f32>,
    trans_rgb: vec3<f32>,
    // Bits 0-2: valid bands. Bits 3-7: emitter + 1. Bits 8-28: 7 bits per band for the surface
    // the band landed on.
    tag: u32,
    is_solid_glass: bool,
};

fn project_light_uv(p: vec3<f32>) -> vec2<f32> {
    let clip = u.light_view_proj * vec4<f32>(p, 1.0);
    return vec2<f32>(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5);
}

fn schlick_transmittance(cos_i: f32, ior: f32) -> f32 {
    let r0_s = (1.0 - ior) / (1.0 + ior);
    let r0 = r0_s * r0_s;
    let om = clamp(1.0 - cos_i, 0.0, 1.0);
    let om2 = om * om;
    let f = r0 + (1.0 - r0) * om2 * om2 * om;
    return clamp(1.0 - f, 0.0, 1.0);
}

fn slab_1d(orig: f32, dir: f32, lo: f32, hi: f32) -> vec2<f32> {
    if abs(dir) < 1e-7 {
        if orig < lo || orig > hi {
            return vec2<f32>(1.0, -1.0);
        }
        return vec2<f32>(-1e20, 1e20);
    }
    let inv_d = 1.0 / dir;
    let t0 = (lo - orig) * inv_d;
    let t1 = (hi - orig) * inv_d;
    return vec2<f32>(min(t0, t1), max(t0, t1));
}

struct ReceiverHit {
    pos: vec3<f32>,
    // Path length to the landing point (`0` = nothing hit).
    dist: f32,
    // Number of the surface: receivers whose tops are level share one, and the sides of each
    // receiver have their own (`+ 32` across X, `+ 64` across Z).
    surface: u32,
};

// Intersects refracted ray `(ro, rd)` against scene opaque receiver AABBs (excluding surfaces
// above `ceiling_y`), falling back to horizontal plane `u.solver_params.w`.
fn intersect_receiver(ro: vec3<f32>, rd: vec3<f32>, ceiling_y: f32) -> ReceiverHit {
    let rec_count = min(u.counts.y, 24u);
    var best_t = 1e20;
    var hit = false;
    var surface = 24u;
    let origin = ro + rd * 0.015;

    for (var r: u32 = 0u; r < rec_count; r = r + 1u) {
        let bmin = u.receivers[r].min_active.xyz;
        let bmax = u.receivers[r].max_pad.xyz;
        if bmax.y > ceiling_y + 0.04 {
            continue;
        }
        let sx = slab_1d(origin.x, rd.x, bmin.x, bmax.x);
        let sy = slab_1d(origin.y, rd.y, bmin.y, bmax.y);
        let sz = slab_1d(origin.z, rd.z, bmin.z, bmax.z);
        let t_en = max(sx.x, max(sy.x, sz.x));
        let t_ex = min(sx.y, min(sy.y, sz.y));
        if t_ex >= max(t_en, 0.0) {
            let t_cand = max(t_en, 0.0);
            if t_cand < best_t {
                best_t = t_cand;
                hit = true;
                if t_en <= max(sy.x, 0.0) {
                    surface = u32(u.receivers[r].max_pad.w + 0.5);
                } else {
                    surface = r + select(64u, 32u, sx.x >= sz.x);
                }
            }
        }
    }

    if !hit {
        let floor_y = u.solver_params.w;
        if rd.y < -0.02 && origin.y > floor_y {
            best_t = (floor_y - origin.y) / rd.y;
            hit = best_t >= 0.0 && best_t < 200.0;
        }
    }

    if !hit {
        return ReceiverHit(vec3<f32>(0.0), 0.0, 0u);
    }
    return ReceiverHit(origin + rd * best_t, best_t + 0.015, surface);
}

// Analytical 4-component Gerstner wave height + surface gradient `(dh_dx, dh_dz, height)`.
fn eval_gerstner_surface(lx: f32, lz: f32, k0: f32, k1: f32, amp: f32, amp1_ratio: f32, t: f32) -> vec3<f32> {
    let p = vec2<f32>(lx, lz);
    let d0 = vec2<f32>(0.9363, 0.3511);
    let d1 = vec2<f32>(-0.4104, 0.9119);
    let d2 = vec2<f32>(0.6820, -0.7314);
    let d3 = vec2<f32>(-0.8192, -0.5736);

    let w0 = sqrt(9.81 * k0);
    let w1 = sqrt(9.81 * k1);
    let k2 = k0 * 1.48;
    let k3 = k1 * 1.37;
    let w2 = sqrt(9.81 * k2);
    let w3 = sqrt(9.81 * k3);

    let a0 = (0.048 * amp) / max(sqrt(k0), 0.55);
    let a1 = (0.036 * amp * amp1_ratio) / max(sqrt(k1), 0.55);
    let a2 = a0 * 0.58;
    let a3 = a1 * 0.52;

    let ph0 = dot(p, d0) * k0 - w0 * t * 0.85;
    let ph1 = dot(p, d1) * k1 - w1 * t * 0.78 + 1.7;
    let ph2 = dot(p, d2) * k2 - w2 * t * 0.92 + 3.1;
    let ph3 = dot(p, d3) * k3 - w3 * t * 0.82 + 4.8;

    // Steepened trochoidal crest `(sin + 0.28 * sin(2*ph))` creates realistic sharp caustic webs!
    let s0 = cos(ph0) + 0.52 * cos(2.0 * ph0);
    let s1 = cos(ph1) + 0.48 * cos(2.0 * ph1);
    let s2 = cos(ph2) + 0.42 * cos(2.0 * ph2);
    let s3 = cos(ph3) + 0.38 * cos(2.0 * ph3);

    let grad = d0 * (a0 * k0 * s0)
        + d1 * (a1 * k1 * s1)
        + d2 * (a2 * k2 * s2)
        + d3 * (a3 * k3 * s3);
    let h = a0 * sin(ph0) + a1 * sin(ph1) + a2 * sin(ph2) + a3 * sin(ph3);
    return vec3<f32>(grad.x, grad.y, h);
}

fn sphere_exit_t(p_in_rel: vec3<f32>, d_mid: vec3<f32>, r: f32) -> f32 {
    let b = dot(p_in_rel, d_mid);
    let c = dot(p_in_rel, p_in_rel) - r * r;
    let disc = max(b * b - c, 0.0);
    return max(-b + sqrt(disc), 1e-4);
}

// Traces one collimated light-space photon `(ro, d_in)` across 3 spectral bands (650/532/460 nm).
fn trace_photon_3band(ro: vec3<f32>, d_in: vec3<f32>) -> RefractedPhoton {
    var out = RefractedPhoton(
        vec2<f32>(-2.0),
        vec2<f32>(-2.0),
        vec2<f32>(-2.0),
        vec3<f32>(0.0),
        0u,
        false,
    );

    let em_count = min(u.counts.x, 16u);
    var best_t = 1e20;
    var best_idx = 99u;
    var hit_n_in = vec3<f32>(0.0, 1.0, 0.0);
    var hit_p_in = vec3<f32>(0.0);
    var still_water_y = 0.0;
    var lens_top_first = true;

    for (var i: u32 = 0u; i < em_count; i = i + 1u) {
        let em = u.emitters[i];
        let c = em.pos_kind.xyz;
        let kind = em.pos_kind.w;

        if kind < 0.5 {
            // Shape 0: Solid Glass Sphere
            let r = em.axis_x.w;
            let oc = ro - c;
            let b = dot(oc, d_in);
            let disc = b * b - (dot(oc, oc) - r * r);
            if disc > 1e-6 {
                let t = -b - sqrt(disc);
                if t > 0.0 && t < best_t {
                    best_t = t;
                    best_idx = i;
                    hit_p_in = ro + d_in * t;
                    hit_n_in = normalize(hit_p_in - c);
                }
            }
        } else if kind < 1.5 {
            // Shape 1: Symmetric Biconvex Optical Lens (CSG intersection of 2 spherical caps)
            let ax = em.axis_x.xyz;
            let ay = em.axis_y.xyz;
            let az = em.axis_z.xyz;
            let r_ap = em.axis_x.w;
            let thick = em.axis_y.w;
            let r_curv = em.axis_z.w;

            let rel = ro - c;
            let o_loc = vec3<f32>(dot(rel, ax), dot(rel, ay), dot(rel, az));
            let d_loc = vec3<f32>(dot(d_in, ax), dot(d_in, ay), dot(d_in, az));

            let c_top = vec3<f32>(0.0, 0.5 * thick - r_curv, 0.0);
            let c_bot = vec3<f32>(0.0, -0.5 * thick + r_curv, 0.0);
            let oc1 = o_loc - c_top;
            let oc2 = o_loc - c_bot;
            let b1 = dot(oc1, d_loc);
            let b2 = dot(oc2, d_loc);
            let disc1 = b1 * b1 - (dot(oc1, oc1) - r_curv * r_curv);
            let disc2 = b2 * b2 - (dot(oc2, oc2) - r_curv * r_curv);
            if disc1 > 1e-6 && disc2 > 1e-6 {
                let s1 = sqrt(disc1);
                let s2 = sqrt(disc2);
                let t1_in = -b1 - s1;
                let t1_out = -b1 + s1;
                let t2_in = -b2 - s2;
                let t2_out = -b2 + s2;
                let t_in = max(t1_in, t2_in);
                let t_out = min(t1_out, t2_out);
                if t_in > 0.0 && t_in + 1e-4 < t_out && t_in < best_t {
                    let p_loc = o_loc + d_loc * t_in;
                    if p_loc.x * p_loc.x + p_loc.z * p_loc.z <= r_ap * r_ap {
                        best_t = t_in;
                        best_idx = i;
                        hit_p_in = ro + d_in * t_in;
                        let use_top = t1_in >= t2_in;
                        lens_top_first = use_top;
                        let n_loc = normalize(select(p_loc - c_bot, p_loc - c_top, use_top));
                        hit_n_in = normalize(ax * n_loc.x + ay * n_loc.y + az * n_loc.z);
                    }
                }
            }
        } else if kind < 2.5 {
            // Shape 2: 5-Plane Triangular Wedge Prism (Cyrus-Beck exact convex clipping)
            let ax = em.axis_x.xyz;
            let ay = em.axis_y.xyz;
            let az = em.axis_z.xyz;
            let hx = em.axis_x.w;
            let hy = em.axis_y.w;
            let hz = em.axis_z.w;

            let rel = ro - c;
            let o_loc = vec3<f32>(dot(rel, ax), dot(rel, ay), dot(rel, az));
            let d_loc = vec3<f32>(dot(d_in, ax), dot(d_in, ay), dot(d_in, az));

            let inv_w = inverseSqrt(max(4.0 * hy * hy + hx * hx, 1e-8));
            let n_l = vec3<f32>(-2.0 * hy * inv_w, hx * inv_w, 0.0);
            let n_r = vec3<f32>(2.0 * hy * inv_w, hx * inv_w, 0.0);
            let d_w = hx * hy * inv_w;

            var t_en = -1e20;
            var t_ex = 1e20;
            var n_en = vec3<f32>(0.0, 1.0, 0.0);

            for (var f: u32 = 0u; f < 5u; f = f + 1u) {
                var nf = vec3<f32>(0.0, -1.0, 0.0);
                var df = hy;
                if f == 1u { nf = n_l; df = d_w; }
                else if f == 2u { nf = n_r; df = d_w; }
                else if f == 3u { nf = vec3<f32>(0.0, 0.0, 1.0); df = hz; }
                else if f == 4u { nf = vec3<f32>(0.0, 0.0, -1.0); df = hz; }

                let denom = dot(nf, d_loc);
                let num = df - dot(nf, o_loc);
                if abs(denom) < 1e-7 {
                    if num < 0.0 {
                        t_en = 1e20;
                        t_ex = -1e20;
                    }
                } else {
                    let tf = num / denom;
                    if denom < 0.0 {
                        if tf > t_en {
                            t_en = tf;
                            n_en = nf;
                        }
                    } else {
                        t_ex = min(t_ex, tf);
                    }
                }
            }
            if t_en > 0.0 && t_en + 1e-4 < t_ex && t_en < best_t {
                best_t = t_en;
                best_idx = i;
                hit_p_in = ro + d_in * t_en;
                hit_n_in = normalize(ax * n_en.x + ay * n_en.y + az * n_en.z);
            }
        } else {
            // Shape 3: Animated Gerstner Water Surface
            let ax = em.axis_x.xyz;
            let ay = em.axis_y.xyz;
            let az = em.axis_z.xyz;
            let hx = em.axis_x.w;
            let amp = em.axis_y.w;
            let hz = em.axis_z.w;
            let denom = dot(d_in, ay);
            if denom < -0.05 {
                let t = dot(c - ro, ay) / denom;
                if t > 0.0 && t < best_t {
                    let p_plane = ro + d_in * t;
                    let rel = p_plane - c;
                    let lx = dot(rel, ax);
                    let lz = dot(rel, az);
                    if abs(lx) <= hx && abs(lz) <= hz {
                        let g = eval_gerstner_surface(
                            lx,
                            lz,
                            em.extra.x,
                            em.extra.y,
                            amp,
                            em.extra.w,
                            em.extra.z,
                        );
                        best_t = t;
                        best_idx = i;
                        hit_p_in = p_plane + ay * g.z;
                        still_water_y = p_plane.y;
                        hit_n_in = normalize(ay - ax * g.x - az * g.y);
                    }
                }
            }
        }
    }

    if best_idx >= 16u {
        return out;
    }

    let em = u.emitters[best_idx];
    let c = em.pos_kind.xyz;
    let kind = em.pos_kind.w;
    let iors = em.ior_rgb_int.xyz;
    let em_weight = em.ior_rgb_int.w;
    let tint = em.tint_atten.rgb;
    let cos_in = clamp(-dot(d_in, hit_n_in), 0.0, 1.0);

    var uvs = array<vec2<f32>, 3>(vec2<f32>(-2.0), vec2<f32>(-2.0), vec2<f32>(-2.0));
    var trans = vec3<f32>(0.0);
    var valid_mask = 0u;
    var surfaces = 0u;

    for (var b: u32 = 0u; b < 3u; b = b + 1u) {
        let ior = iors[b];
        let t_in = schlick_transmittance(cos_in, ior);
        let d_mid = refract(d_in, hit_n_in, 1.0 / ior);
        if dot(d_mid, d_mid) < 0.5 {
            continue;
        }

        var p_exit = hit_p_in;
        var d_exit = d_mid;
        var t_out_fresnel = 1.0;
        var ceiling_y = hit_p_in.y - 0.03;

        if kind < 0.5 {
            // Sphere exit refraction
            let r = em.axis_x.w;
            let t_chord = max(-2.0 * dot(hit_p_in - c, d_mid), 1e-4);
            p_exit = hit_p_in + d_mid * t_chord;
            let n_inward = normalize(c - p_exit);
            d_exit = refract(d_mid, n_inward, ior);
            t_out_fresnel = schlick_transmittance(clamp(-dot(d_mid, n_inward), 0.0, 1.0), ior);
            ceiling_y = c.y - r * 0.35;
        } else if kind < 1.5 {
            // Biconvex lens exit refraction
            let ax = em.axis_x.xyz;
            let ay = em.axis_y.xyz;
            let az = em.axis_z.xyz;
            let thick = em.axis_y.w;
            let r_curv = em.axis_z.w;
            let rel_in = hit_p_in - c;
            let p_loc = vec3<f32>(dot(rel_in, ax), dot(rel_in, ay), dot(rel_in, az));
            let dm_loc = vec3<f32>(dot(d_mid, ax), dot(d_mid, ay), dot(d_mid, az));
            let c_top = vec3<f32>(0.0, 0.5 * thick - r_curv, 0.0);
            let c_bot = vec3<f32>(0.0, -0.5 * thick + r_curv, 0.0);
            let t_top_ex = sphere_exit_t(p_loc - c_top, dm_loc, r_curv);
            let t_bot_ex = sphere_exit_t(p_loc - c_bot, dm_loc, r_curv);
            let exit_top = select(t_top_ex < t_bot_ex, false, lens_top_first && t_bot_ex < 1e9);
            let t_ex = select(t_bot_ex, t_top_ex, exit_top);
            let pe_loc = p_loc + dm_loc * t_ex;
            let c_ex = select(c_bot, c_top, exit_top);
            let n_inward_loc = normalize(c_ex - pe_loc);
            let n_inward = normalize(ax * n_inward_loc.x + ay * n_inward_loc.y + az * n_inward_loc.z);
            p_exit = hit_p_in + d_mid * t_ex;
            d_exit = refract(d_mid, n_inward, ior);
            t_out_fresnel = schlick_transmittance(clamp(-dot(d_mid, n_inward), 0.0, 1.0), ior);
            ceiling_y = p_exit.y;
        } else if kind < 2.5 {
            // 5-plane prism exit refraction
            let ax = em.axis_x.xyz;
            let ay = em.axis_y.xyz;
            let az = em.axis_z.xyz;
            let hx = em.axis_x.w;
            let hy = em.axis_y.w;
            let hz = em.axis_z.w;
            let rel_in = hit_p_in - c;
            let p_loc = vec3<f32>(dot(rel_in, ax), dot(rel_in, ay), dot(rel_in, az));
            let dm_loc = vec3<f32>(dot(d_mid, ax), dot(d_mid, ay), dot(d_mid, az));
            let inv_w = inverseSqrt(max(4.0 * hy * hy + hx * hx, 1e-8));
            let n_l = vec3<f32>(-2.0 * hy * inv_w, hx * inv_w, 0.0);
            let n_r = vec3<f32>(2.0 * hy * inv_w, hx * inv_w, 0.0);
            let d_w = hx * hy * inv_w;

            var t_ex = 1e20;
            var n_ex_loc = vec3<f32>(0.0, -1.0, 0.0);
            for (var f: u32 = 0u; f < 5u; f = f + 1u) {
                var nf = vec3<f32>(0.0, -1.0, 0.0);
                var df = hy;
                if f == 1u { nf = n_l; df = d_w; }
                else if f == 2u { nf = n_r; df = d_w; }
                else if f == 3u { nf = vec3<f32>(0.0, 0.0, 1.0); df = hz; }
                else if f == 4u { nf = vec3<f32>(0.0, 0.0, -1.0); df = hz; }
                let denom = dot(nf, dm_loc);
                if denom > 1e-6 {
                    let tf = (df - dot(nf, p_loc)) / denom;
                    if tf > 1e-5 && tf < t_ex {
                        t_ex = tf;
                        n_ex_loc = nf;
                    }
                }
            }
            if t_ex < 1e10 {
                p_exit = hit_p_in + d_mid * t_ex;
                let n_inward = -normalize(ax * n_ex_loc.x + ay * n_ex_loc.y + az * n_ex_loc.z);
                d_exit = refract(d_mid, n_inward, ior);
                t_out_fresnel = schlick_transmittance(clamp(-dot(d_mid, n_inward), 0.0, 1.0), ior);
                ceiling_y = p_exit.y;
            } else {
                d_exit = vec3<f32>(0.0);
            }
        } else {
            // Which receivers lie under water, and where the ray starts looking for them, follow
            // the still surface: by the height of the passing wave, whatever floats on the water
            // or lies just below it would catch a photon in one frame and miss it in the next.
            let ay = em.axis_y.xyz;
            p_exit = hit_p_in + d_mid * (dot(c - hit_p_in, ay) / min(dot(d_mid, ay), -0.1));
            ceiling_y = still_water_y - 0.045;
        }

        if dot(d_exit, d_exit) < 0.5 {
            continue;
        }
        let d_unit = normalize(d_exit);
        let rec_hit = intersect_receiver(p_exit, d_unit, ceiling_y);
        if rec_hit.dist <= 0.0 {
            continue;
        }

        var atten = 1.0;
        if kind > 2.5 && em.tint_atten.w > 0.0 {
            // Spectral Beer-Lambert underwater attenuation (red absorbs faster than emerald/blue).
            let sigma_b = select(select(1.45, 0.72, b == 1u), 0.52, b == 2u);
            atten = exp(-rec_hit.dist * em.tint_atten.w * sigma_b);
        }

        uvs[b] = project_light_uv(rec_hit.pos);
        trans[b] = t_in * t_out_fresnel * tint[b] * em_weight * atten;
        valid_mask = valid_mask | (1u << b);
        surfaces = surfaces | (rec_hit.surface << (8u + 7u * b));
    }

    out.uv_r = uvs[0];
    out.uv_g = uvs[1];
    out.uv_b = uvs[2];
    out.trans_rgb = trans;
    out.is_solid_glass = kind < 2.5;
    if valid_mask != 0u {
        out.tag = surfaces | ((best_idx + 1u) << 3u) | valid_mask;
    }
    return out;
}

fn tile_idx(tx: u32, ty: u32) -> u32 {
    return ty * 18u + tx;
}

fn photon_origin(ix: i32, iy: i32) -> vec3<f32> {
    let inv_n = u.grid_params.y;
    let ext = u.light_origin.w;
    let fx = ((f32(ix) + 0.5) * inv_n - 0.5) * ext;
    let fy = (0.5 - (f32(iy) + 0.5) * inv_n) * ext;
    return u.light_origin.xyz + u.light_right.xyz * fx + u.light_up.xyz * fy;
}

// Whether a neighbour's `band` landed on the same surface, through the same emitter, as the
// photon's own. Only then does the distance between the two say how the light is focused: across
// the edge of a step it is the step that sets it, which would light up as a caustic.
fn same_surface(own: u32, neighbour: u32, band: u32) -> bool {
    let bits = (127u << (8u + 7u * band)) | (31u << 3u) | (1u << band);
    return ((own ^ neighbour) & bits) == 0u;
}

fn jacobian_area(
    center_uv: vec2<f32>,
    right_uv: vec2<f32>,
    left_uv: vec2<f32>,
    down_uv: vec2<f32>,
    up_uv: vec2<f32>,
    has_right: bool,
    has_left: bool,
    has_down: bool,
    has_up: bool,
) -> f32 {
    if (!has_right && !has_left) || (!has_down && !has_up) {
        return -1.0;
    }
    let dx_r = select(center_uv - left_uv, right_uv - center_uv, has_right);
    let dx_l = select(right_uv - center_uv, center_uv - left_uv, has_left);
    let dy_d = select(center_uv - up_uv, down_uv - center_uv, has_down);
    let dy_u = select(down_uv - center_uv, center_uv - up_uv, has_up);
    // Average opposing half-cell Jacobians + central-difference span so moving Gerstner crests
    // and rotating prism edges straddle fold singularities (`det(J) = 0`) without vertex popping.
    let a_rd = abs(dx_r.x * dy_d.y - dx_r.y * dy_d.x);
    let a_lu = abs(dx_l.x * dy_u.y - dx_l.y * dy_u.x);
    let dx_c = 0.5 * (dx_r + dx_l);
    let dy_c = 0.5 * (dy_d + dy_u);
    let a_c = abs(dx_c.x * dy_c.y - dx_c.y * dy_c.x);
    return 0.5 * (0.5 * (a_rd + a_lu) + a_c);
}

@compute @workgroup_size(16, 16, 1)
fn cs_trace_caustic_photons(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    let grid_n = i32(u.counts.w);
    let base_x = i32(wid.x * 16u) - 1;
    let base_y = i32(wid.y * 16u) - 1;
    let d_in = -normalize(u.sun_dir_intensity.xyz);

    if lidx == 0u {
        atomicStore(&wg_active_count, 0u);
    }

    // Cooperatively populate the 18x18 shared-memory tile (324 slots across 256 threads).
    var slot = lidx;
    loop {
        if slot >= 324u {
            break;
        }
        let ty = slot / 18u;
        let tx = slot - ty * 18u;
        let gx = base_x + i32(tx);
        let gy = base_y + i32(ty);
        if gx >= -1 && gx <= grid_n && gy >= -1 && gy <= grid_n {
            let traced = trace_photon_3band(photon_origin(gx, gy), d_in);
            wg_uv_r[slot] = traced.uv_r;
            wg_uv_g[slot] = traced.uv_g;
            wg_uv_b[slot] = traced.uv_b;
            wg_trans_rg[slot] = pack2x16float(traced.trans_rgb.rg);
            wg_trans_bk[slot] = pack2x16float(vec2<f32>(
                traced.trans_rgb.b,
                select(0.5, 1.0, traced.is_solid_glass),
            ));
            wg_meta[slot] = traced.tag;
        } else {
            wg_uv_r[slot] = vec2<f32>(-2.0);
            wg_uv_g[slot] = vec2<f32>(-2.0);
            wg_uv_b[slot] = vec2<f32>(-2.0);
            wg_trans_rg[slot] = 0u;
            wg_trans_bk[slot] = 0u;
            wg_meta[slot] = 0u;
        }
        slot = slot + 256u;
    }
    workgroupBarrier();

    let ix = i32(wid.x * 16u + lid.x);
    let iy = i32(wid.y * 16u + lid.y);
    let tx = lid.x + 1u;
    let ty = lid.y + 1u;
    let c_slot = tile_idx(tx, ty);

    var keep = false;
    var out_photon = GpuCausticPhoton(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));

    if ix < grid_n && iy < grid_n {
        let c_meta = wg_meta[c_slot];
        let c_em = (c_meta >> 3u) & 31u;
        let c_bands = c_meta & 7u;

        if c_em != 0u && c_bands != 0u {
            // Unpack transmission weights cached during cooperative tile population (zero duplicate trace).
            let trg = unpack2x16float(wg_trans_rg[c_slot]);
            let tbk = unpack2x16float(wg_trans_bk[c_slot]);
            let trans_rgb = vec3<f32>(trg.x, trg.y, tbk.x);
            let kind_flag = tbk.y;

            let r_slot = tile_idx(tx + 1u, ty);
            let l_slot = tile_idx(tx - 1u, ty);
            let d_slot = tile_idx(tx, ty + 1u);
            let u_slot = tile_idx(tx, ty - 1u);

            let r_meta = wg_meta[r_slot];
            let l_meta = wg_meta[l_slot];
            let d_meta = wg_meta[d_slot];
            let u_meta = wg_meta[u_slot];

            let inv_n = u.grid_params.y;
            let area_in = inv_n * inv_n;
            let max_gain = u.solver_params.x;
            let is_glass = kind_flag > 0.75;
            let eff_base_rad = select(
                u.solver_params.y * 0.64,
                max(u.solver_params.y * 1.28, inv_n * 1.85),
                is_glass,
            );
            let min_rad_uv = max(1.02 * u.grid_params.w, inv_n * select(0.56, 0.98, is_glass));
            let max_rad_uv = select(
                max(eff_base_rad * 1.32, inv_n * 1.35),
                max(eff_base_rad * 2.60, inv_n * 4.20),
                is_glass,
            );

            var area_r = -1.0;
            if (c_bands & 1u) != 0u {
                area_r = jacobian_area(
                    wg_uv_r[c_slot], wg_uv_r[r_slot], wg_uv_r[l_slot], wg_uv_r[d_slot], wg_uv_r[u_slot],
                    same_surface(c_meta, r_meta, 0u), same_surface(c_meta, l_meta, 0u),
                    same_surface(c_meta, d_meta, 0u), same_surface(c_meta, u_meta, 0u),
                );
            }
            var area_g = -1.0;
            if (c_bands & 2u) != 0u {
                area_g = jacobian_area(
                    wg_uv_g[c_slot], wg_uv_g[r_slot], wg_uv_g[l_slot], wg_uv_g[d_slot], wg_uv_g[u_slot],
                    same_surface(c_meta, r_meta, 1u), same_surface(c_meta, l_meta, 1u),
                    same_surface(c_meta, d_meta, 1u), same_surface(c_meta, u_meta, 1u),
                );
            }
            var area_b = -1.0;
            if (c_bands & 4u) != 0u {
                area_b = jacobian_area(
                    wg_uv_b[c_slot], wg_uv_b[r_slot], wg_uv_b[l_slot], wg_uv_b[d_slot], wg_uv_b[u_slot],
                    same_surface(c_meta, r_meta, 2u), same_surface(c_meta, l_meta, 2u),
                    same_surface(c_meta, d_meta, 2u), same_surface(c_meta, u_meta, 2u),
                );
            }

            // Softened Jacobian denominator floor (`area_in * 0.065`) prevents infinite `1 / 0`
            // fold-singularity spikes when discrete photons cross moving wave crests or prism edges.
            let area_floor = area_in * 0.065;
            let j_r = select(0.0, clamp(area_in / max(area_r, area_floor), 0.0, max_gain), area_r >= 0.0);
            let j_g = select(0.0, clamp(area_in / max(area_g, area_floor), 0.0, max_gain), area_g >= 0.0);
            let j_b = select(0.0, clamp(area_in / max(area_b, area_floor), 0.0, max_gain), area_b >= 0.0);

            // Adaptive C2 Wendland kernel `(1 - r^2)^3` conserving 2D polar flux `pi / 4`.
            let ref_area = select(select(area_r, area_b, area_r < 0.0), area_g, area_g >= 0.0);
            let max_stretch = select(1.22, 2.75, is_glass);
            let stretch = clamp(sqrt(max(ref_area, area_floor) / max(area_in, 1e-9)), 0.62, max_stretch);
            let rad_uv = clamp(eff_base_rad * stretch, min_rad_uv, max_rad_uv);
            let kernel_norm = 1.0 / max(0.78539816 * rad_uv * rad_uv, 1e-9);

            let max_j = max(j_r, max(j_g, j_b));
            // Bands say something about dispersion only where they landed on one surface.
            let surf_g = (c_meta >> 15u) & 127u;
            let r_on_g = area_r >= 0.0 && area_g >= 0.0 && ((c_meta >> 8u) & 127u) == surf_g;
            let b_on_g = area_b >= 0.0 && area_g >= 0.0 && ((c_meta >> 22u) & 127u) == surf_g;
            let split_r = select(0.0, abs(j_r - j_g), r_on_g);
            let split_b = select(0.0, abs(j_b - j_g), b_on_g);
            let split_rb = select(0.0, abs(j_r - j_b), r_on_g && b_on_g);
            let water_crest = max(
                smoothstep(1.06, 1.55, max_j),
                smoothstep(0.10, 0.30, max(split_rb, max(split_r, split_b))),
            );
            let focus_keep = select(water_crest, 1.0, is_glass);
            let new_w = u.temporal_params.w;
            let base_flux = min(area_in * kernel_norm, max_gain) * focus_keep;
            let active_cnt = f32(u32(j_r > 0.0) + u32(j_g > 0.0) + u32(j_b > 0.0));
            let j_ref = max((j_r + j_g + j_b) / max(active_cnt, 1.0), 0.12);
            let band_scale = clamp(vec3<f32>(j_r, j_g, j_b) / j_ref, vec3<f32>(0.0), vec3<f32>(2.2));
            let splat_rgb = min(vec3<f32>(base_flux) * band_scale, vec3<f32>(max_gain)) * trans_rgb * new_w;
            let r_val = select(0.0, splat_rgb.r, (c_bands & 1u) != 0u);
            let g_val = select(0.0, splat_rgb.g, (c_bands & 2u) != 0u);
            let b_val = select(0.0, splat_rgb.b, (c_bands & 4u) != 0u);
            let peak_rgb = max(r_val, max(g_val, b_val));
            let glass_w = select(0.0, peak_rgb, is_glass);

            if peak_rgb > 0.014 * new_w {
                let ur = wg_uv_r[c_slot];
                let ug = wg_uv_g[c_slot];
                let ub = wg_uv_b[c_slot];
                let anchor = select(select(ub, ug, g_val > 1e-5), ur, r_val > 1e-5);
                let br = select(anchor, ur, r_val > 1e-5);
                let bg = select(anchor, ug, g_val > 1e-5);
                let bb = select(anchor, ub, b_val > 1e-5);
                let lo = min(br, min(bg, bb));
                let hi = max(br, max(bg, bb));
                if hi.x >= -0.08 && lo.x <= 1.08 && hi.y >= -0.08 && lo.y <= 1.08 {
                    keep = true;
                    out_photon = GpuCausticPhoton(
                        vec4<f32>(ur, ug),
                        vec4<f32>(ub, rad_uv, glass_w),
                        vec4<f32>(r_val, g_val, b_val, f32(c_bands)),
                    );
                }
            }
        }
    }

    var local_rank = 0u;
    if keep {
        local_rank = atomicAdd(&wg_active_count, 1u);
    }
    workgroupBarrier();

    if lidx == 0u {
        let wg_total = atomicLoad(&wg_active_count);
        if wg_total > 0u {
            wg_base_out = atomicAdd(&indirect_args[1], wg_total);
        }
    }
    workgroupBarrier();

    if keep {
        photons[wg_base_out + local_rank] = out_photon;
    }
}
"#;
