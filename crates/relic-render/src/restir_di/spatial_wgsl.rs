//! Pass 3 Spatial Reservoir Reuse WGSL (`cs_restir_spatial`, `--features compute`).
//!
//! Reads pre-unprojected 16-byte `PackedCellSurface` records from `hist_curr[res_total + idx]`
//! (`0` G-buffer texture loads), culls neighbor lights via a 16-byte `pos_range` range/backface
//! pre-check before touching `color_pdf`/`dir_cos_outer` (cutting out-of-range light bandwidth 4×),
//! rotates the Vogel disk via incremental Golden-Angle 2D rotation (`0` `sin`/`cos` SFU ops inside
//! the loop), and merges reservoirs with Lin et al. (SIGGRAPH 2022) unbiased Pairwise MIS weights.

use super::compute_wgsl::RESTIR_COMMON_WGSL;

/// Builds Pass 3 spatial reuse compute WGSL (`cs_restir_spatial`, `@workgroup_size(8, 8, 1)`).
pub(crate) fn build_spatial_reuse_wgsl() -> String {
    format!(
        "{RESTIR_COMMON_WGSL}\n{}",
        r#"
@group(0) @binding(0) var<uniform> u: RestirUniforms;
@group(0) @binding(1) var<storage, read> lights: array<GpuRestirLight>;
@group(0) @binding(2) var<storage, read> reservoirs_in: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> hist_curr: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> reservoirs_out: array<vec4<u32>>;
@group(0) @binding(5) var stbn_tex: texture_2d<f32>;

// Slim-load target PDF: fetches ONLY 16-byte `pos_range` first, rejecting back-facing or out-of-range
// lights before reading `color_pdf` or spotlight fields.
fn eval_target_pdf_slim(
    world_pos: vec3<f32>,
    n: vec3<f32>,
    refl_v: vec3<f32>,
    diff_term: f32,
    spec_gain: f32,
    light_idx: u32,
) -> f32 {
    let pr = lights[light_idx].pos_range;
    let to_light = pr.xyz - world_pos;
    let n_dot_u = dot(n, to_light);
    if (n_dot_u <= 0.0) {
        return 0.0;
    }
    let dist2 = dot(to_light, to_light);
    let cutoff = pr.w;
    var win = 1.0;
    if (cutoff > 0.0) {
        let c2 = cutoff * cutoff;
        if (dist2 >= c2) {
            return 0.0;
        }
        let ratio2 = dist2 / c2;
        win = max(1.0 - ratio2 * ratio2, 0.0);
    }
    let inv_d = inverseSqrt(max(dist2, 1e-8));
    let l = to_light * inv_d;
    let r_emit = max(lights[light_idx].emitter_radius, 0.05);
    var atten = (win * win) / max(dist2, r_emit * r_emit);

    let dc = lights[light_idx].dir_cos_outer;
    if (dc.w > -1.5) {
        let cos_cone = dot(-l, dc.xyz);
        let t = clamp((cos_cone - dc.w) * lights[light_idx].inv_cone_delta, 0.0, 1.0);
        if (t <= 0.0) {
            return 0.0;
        }
        atten = atten * (t * t * (3.0 - 2.0 * t));
    }

    let luma = luminance_rgb(lights[light_idx].color_pdf.rgb);
    let ndotl = n_dot_u * inv_d;
    let rdotl = max(dot(refl_v, l), 0.0);
    let r2 = rdotl * rdotl;
    let r8 = (r2 * r2) * (r2 * r2);
    return max((diff_term + spec_gain * r8) * (luma * atten * ndotl), 0.0);
}

fn store_spatial_out_with_sample(res_total: u32, linear_idx: u32, r: Reservoir) {
    reservoirs_out[linear_idx] = pack_reservoir_u4(r);
    let spatial_passes = (u.counts_b.z >> 2u) & 3u;
    if ((u.counts_b.w + 1u) < spatial_passes) {
        return;
    }
    let pack_base = 2u * res_total + 2u * linear_idx;
    if (r.weight > 0.0 && r.light_idx < u.counts_a.x) {
        let wl = lights[r.light_idx];
        let w_tag = select(
            max(wl.pos_range.w, 0.0),
            -f32(r.light_idx + 2u),
            wl.dir_cos_outer.w > -1.5,
        );
        reservoirs_out[pack_base] = bitcast<vec4<u32>>(vec4<f32>(wl.pos_range.xyz, w_tag));
        reservoirs_out[pack_base + 1u] = bitcast<vec4<u32>>(vec4<f32>(
            wl.color_pdf.rgb * (r.weight * u.params_a.w),
            max(wl.emitter_radius, 0.05),
        ));
    } else {
        reservoirs_out[pack_base] = empty_packed_light_a();
        reservoirs_out[pack_base + 1u] = vec4<u32>(0u);
    }
}

@compute @workgroup_size(8, 8, 1)
fn cs_restir_spatial(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rw = u.res_dims.x;
    let rh = u.res_dims.y;
    if (gid.x >= rw || gid.y >= rh) {
        return;
    }
    let res_total = rw * rh;
    let linear_idx = gid.y * rw + gid.x;
    let raw_r0 = reservoirs_in[linear_idx];
    let total_taps = clamp(u.counts_b.y, 1u, 9u);
    if (total_taps <= 1u || u.counts_a.x == 0u) {
        store_spatial_out_with_sample(res_total, linear_idx, unpack_reservoir_u4(raw_r0));
        return;
    }

    let cs0 = hist_curr[res_total + linear_idx];
    if (cs0.w == 0u) {
        store_spatial_out_with_sample(res_total, linear_idx, empty_reservoir());
        return;
    }
    let surf0 = unpack_cell_surface_u4(cs0, u.camera_pos_hdr.xyz);
    let refl_v0 = surf0.n * (2.0 * surf0.ndotv) - surf0.v;
    let diff_term0 = (1.0 - surf0.f0_luma) * surf0.diff_luma * (1.0 / PI);
    let spec_gain0 = surf0.f0_luma * min(1.5 / max(surf0.roughness, 0.08), 14.0);
    let r0 = unpack_reservoir_u4(raw_r0);

    let rc = vec2<i32>(i32(gid.x), i32(gid.y));
    let pass_idx = u.counts_b.w;
    let frame = u.counts_b.x;
    var rng = init_rng(gid.xy, frame, 0x27D4EB2Fu + pass_idx * 7919u);
    let stbn_coord = vec2<i32>(
        i32(((gid.x >> 1u) + frame * 11u + pass_idx * 31u) & 63u),
        i32(((gid.y >> 1u) + frame * 23u + pass_idx * 19u) & 63u),
    );
    let stbn = textureLoad(stbn_tex, stbn_coord, 0);
    let base_angle = fract(stbn.y + f32(frame & 255u) * 0.75487766 + f32(pass_idx) * 0.381966) * TAU;
    let radius_cells = max((u.params_a.x * u.params_b.w) / f32(max(u.res_dims.z, 1u)), 1.5);

    let k_neighbors = total_taps - 1u;
    let k_f = f32(k_neighbors);
    let inv_k = 1.0 / k_f;
    let m0_f = f32(r0.m);
    let has_c = r0.weight > 0.0 && r0.light_idx < u.counts_a.x;
    var p0_yc = 0.0;
    if (has_c) {
        p0_yc = eval_target_pdf_slim(
            surf0.world_pos, surf0.n, refl_v0, diff_term0, spec_gain0, r0.light_idx,
        );
    }

    var out_r = empty_reservoir();
    var p_win_0 = 0.0;
    var canonical_mis_sum = 0.0;
    var m_accum = r0.m;
    let res_dims_i = vec2<i32>(i32(rw), i32(rh));
    let plane_limit = u.params_a.y * max(surf0.cam_dist, 0.35);
    let oct0_x = i32(cs0.w & 255u);
    let oct0_y = i32((cs0.w >> 8u) & 255u);
    let rough0_i = i32((cs0.w >> 16u) & 255u);
    var dir_sc = vec2<f32>(cos(base_angle), sin(base_angle));

    for (var tap: u32 = 0u; tap < k_neighbors; tap = tap + 1u) {
        let r_px = radius_cells * sqrt((f32(tap) + 0.5) * inv_k);
        let offset = vec2<i32>(round(dir_sc * r_px));
        dir_sc = vec2<f32>(
            dir_sc.x * -0.73736888 - dir_sc.y * 0.67549029,
            dir_sc.x * 0.67549029 + dir_sc.y * -0.73736888,
        );
        let nb_rc = rc + offset;
        if (nb_rc.x < 0 || nb_rc.x >= res_dims_i.x || nb_rc.y < 0 || nb_rc.y >= res_dims_i.y || (offset.x == 0 && offset.y == 0)) {
            canonical_mis_sum = canonical_mis_sum + 1.0;
            continue;
        }

        let nb_idx = u32(nb_rc.y) * rw + u32(nb_rc.x);
        let cs_nb = hist_curr[res_total + nb_idx];
        if (cs_nb.w == 0u) {
            canonical_mis_sum = canonical_mis_sum + 1.0;
            continue;
        }
        let d_rough_i = abs(rough0_i - i32((cs_nb.w >> 16u) & 255u));
        let d_oct_i = abs(oct0_x - i32(cs_nb.w & 255u)) + abs(oct0_y - i32((cs_nb.w >> 8u) & 255u));
        if (d_rough_i > 89 || d_oct_i > 72) {
            canonical_mis_sum = canonical_mis_sum + 1.0;
            continue;
        }
        let nb_pos = vec3<f32>(bitcast<f32>(cs_nb.x), bitcast<f32>(cs_nb.y), bitcast<f32>(cs_nb.z));
        if (abs(dot(surf0.n, nb_pos - surf0.world_pos)) > plane_limit) {
            canonical_mis_sum = canonical_mis_sum + 1.0;
            continue;
        }

        let ri = unpack_reservoir_u4(reservoirs_in[nb_idx]);
        let mi_clamped = min(ri.m, 16u * max(r0.m, 1u));
        if (mi_clamped == 0u) {
            canonical_mis_sum = canonical_mis_sum + 1.0;
            continue;
        }

        let surf_i = unpack_cell_surface_u4(cs_nb, u.camera_pos_hdr.xyz);
        if (dot(surf0.n, surf_i.n) < u.params_a.z) {
            canonical_mis_sum = canonical_mis_sum + 1.0;
            continue;
        }
        let refl_vi = surf_i.n * (2.0 * surf_i.ndotv) - surf_i.v;
        let diff_termi = (1.0 - surf_i.f0_luma) * surf_i.diff_luma * (1.0 / PI);
        let spec_gaini = surf_i.f0_luma * min(1.5 / max(surf_i.roughness, 0.08), 14.0);

        let mi_f = f32(mi_clamped);
        m_accum = m_accum + mi_clamped;

        var pi_yc = 0.0;
        if (has_c && p0_yc > 1e-7) {
            pi_yc = eval_target_pdf_slim(
                surf_i.world_pos, surf_i.n, refl_vi, diff_termi, spec_gaini, r0.light_idx,
            );
            let denom_c = m0_f * p0_yc + (k_f * mi_f) * pi_yc;
            canonical_mis_sum = canonical_mis_sum + select(1.0, (m0_f * p0_yc) / denom_c, denom_c > 1e-12);
        } else {
            canonical_mis_sum = canonical_mis_sum + 1.0;
        }

        if (ri.weight > 0.0 && ri.light_idx < u.counts_a.x) {
            var p0_yi = 0.0;
            var pi_yi = 0.0;
            if (has_c && ri.light_idx == r0.light_idx) {
                p0_yi = p0_yc;
                pi_yi = pi_yc;
            } else {
                p0_yi = eval_target_pdf_slim(
                    surf0.world_pos, surf0.n, refl_v0, diff_term0, spec_gain0, ri.light_idx,
                );
                if (p0_yi > 1e-7) {
                    pi_yi = eval_target_pdf_slim(
                        surf_i.world_pos, surf_i.n, refl_vi, diff_termi, spec_gaini, ri.light_idx,
                    );
                }
            }
            if (p0_yi > 1e-7) {
                let denom_i = (k_f * mi_f) * pi_yi + m0_f * p0_yi;
                let mis_i = select(0.0, (mi_f * pi_yi) / denom_i, denom_i > 1e-12);
                let wi = mis_i * p0_yi * ri.weight;
                out_r.w_sum = out_r.w_sum + wi;
                if (wi > 0.0 && pcg_next(&rng) * out_r.w_sum < wi) {
                    out_r.light_idx = ri.light_idx;
                    p_win_0 = p0_yi;
                }
            }
        }
    }

    if (has_c && p0_yc > 1e-7) {
        let mis_0 = canonical_mis_sum * inv_k;
        let w0 = mis_0 * p0_yc * r0.weight;
        out_r.w_sum = out_r.w_sum + w0;
        if (w0 > 0.0 && pcg_next(&rng) * out_r.w_sum < w0) {
            out_r.light_idx = r0.light_idx;
            p_win_0 = p0_yc;
        }
    }

    out_r.m = min(m_accum, 2048u);
    if (p_win_0 > 1e-7 && out_r.w_sum > 0.0) {
        out_r.weight = out_r.w_sum / p_win_0;
    } else {
        out_r.w_sum = 0.0;
        out_r.weight = 0.0;
    }
    store_spatial_out_with_sample(res_total, linear_idx, out_r);
}
"#
    )
}
