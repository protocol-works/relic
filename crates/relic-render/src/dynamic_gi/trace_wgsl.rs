//! WGSL compute shader for DDGI Compute Pass 1 (`cs_ddgi_trace`, `--features compute`).
//!
//! Casts `rays_per_probe` quasi-randomly rotated spherical Fibonacci rays per probe against the
//! oriented scene geometry proxy buffer, evaluates direct directional / point / spot / area
//! lighting with shadow-ray occlusion, sky miss radiance, and previous-frame multi-bounce probe
//! irradiance, writing `(radiance_rgb, hit_distance)`.

use super::compute_wgsl::DDGI_COMPUTE_COMMON_WGSL;
use super::gdf_wgsl::GDF_QUERY_WGSL;

/// Builds the WGSL source for Compute Pass 0 (`cs_ddgi_classify_relocate`), which analytically
/// relocates probes out of / away from solid geometry proxies within `±0.44 * probe_spacing` and
/// classifies un-escapable buried probes as inactive (`state.w = 0.0`).
pub(super) fn build_relocate_wgsl() -> String {
    format!(
        "{DDGI_COMPUTE_COMMON_WGSL}\n{}",
        r#"
@group(0) @binding(0) var<uniform> u: DynamicGiUniforms;
@group(0) @binding(1) var<storage, read> proxies: array<GpuGiProxy>;
@group(0) @binding(2) var out_state: texture_storage_2d<rgba16float, write>;

fn escape_bounds_penalty(cand: vec3<f32>, in_lo: vec3<f32>, in_hi: vec3<f32>) -> f32 {
    return select(0.0, 50.0, any(cand < in_lo) || any(cand > in_hi));
}

@compute @workgroup_size(64, 1, 1)
fn cs_ddgi_classify_relocate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let probe_idx = gid.x;
    if (probe_idx >= u.grid_dims.w) {
        return;
    }

    let dims = u.grid_dims.xyz;
    let grid_min = u.grid_min_hysteresis.xyz;
    let spacing = u.probe_spacing_max_dist.xyz;
    let grid_max = grid_min + vec3<f32>(dims - vec3<u32>(1u)) * spacing;
    let p0 = probe_world_pos(probe_idx, grid_min, spacing, dims);
    let max_off = spacing * 0.44;
    let max_off_len = length(max_off);
    let min_sp = min(spacing.x, min(spacing.y, spacing.z));
    let min_clear = min(min_sp * 0.20, 0.24);
    let in_lo = grid_min - spacing * 0.08;
    let in_hi = grid_max + spacing * 0.08;

    var pos = p0;
    let proxy_count = u.counts.y;

    for (var iter = 0u; iter < 3u; iter = iter + 1u) {
        for (var i = 0u; i < proxy_count; i = i + 1u) {
            let p = proxies[i];
            let flags = u32(p.albedo_flags.w + 0.25);
            if ((flags & 1u) == 0u) {
                continue;
            }
            let d_center = distance(pos, p.world_sphere.xyz);
            if (d_center > p.world_sphere.w + min_clear) {
                continue;
            }

            let W = p.inv_world;
            let row0 = vec3<f32>(W[0].x, W[1].x, W[2].x);
            let row1 = vec3<f32>(W[0].y, W[1].y, W[2].y);
            let row2 = vec3<f32>(W[0].z, W[1].z, W[2].z);
            let inv_s = max(vec3<f32>(length(row0), length(row1), length(row2)), vec3<f32>(1e-6));
            let scale = 1.0 / inv_s;
            let ax0 = row0 * scale.x;
            let ax1 = row1 * scale.y;
            let ax2 = row2 * scale.z;
            let P = (W * vec4<f32>(pos, 1.0)).xyz * scale;
            let kind = p.shape_params.w;

            if (kind < 0.5) {
                let H = p.shape_params.xyz * scale;
                let q = abs(P) - H;
                let max_q = max(q.x, max(q.y, q.z));
                if (max_q >= 0.0) {
                    let out_v = max(q, vec3<f32>(0.0));
                    let dist = length(out_v);
                    if (dist < min_clear) {
                        let sgn = vec3<f32>(
                            select(-1.0, 1.0, P.x >= 0.0),
                            select(-1.0, 1.0, P.y >= 0.0),
                            select(-1.0, 1.0, P.z >= 0.0),
                        );
                        var ldir = vec3<f32>(0.0, 1.0, 0.0);
                        if (dist > 1e-5) {
                            ldir = (out_v * sgn) / dist;
                        } else if (q.x >= q.y && q.x >= q.z) {
                            ldir = vec3<f32>(sgn.x, 0.0, 0.0);
                        } else if (q.y >= q.z) {
                            ldir = vec3<f32>(0.0, sgn.y, 0.0);
                        } else {
                            ldir = vec3<f32>(0.0, 0.0, sgn.z);
                        }
                        pos += (ax0 * ldir.x + ax1 * ldir.y + ax2 * ldir.z) * (min_clear - dist);
                    }
                } else {
                    let d_px = H.x - P.x + min_clear;
                    let d_nx = H.x + P.x + min_clear;
                    let d_py = H.y - P.y + min_clear;
                    let d_ny = H.y + P.y + min_clear;
                    let d_pz = H.z - P.z + min_clear;
                    let d_nz = H.z + P.z + min_clear;

                    var best_cost = d_px + escape_bounds_penalty(pos + ax0 * d_px, in_lo, in_hi);
                    var best_push = ax0 * d_px;

                    let c_nx = d_nx + escape_bounds_penalty(pos - ax0 * d_nx, in_lo, in_hi);
                    if (c_nx < best_cost) { best_cost = c_nx; best_push = -ax0 * d_nx; }

                    let c_py = d_py + escape_bounds_penalty(pos + ax1 * d_py, in_lo, in_hi);
                    if (c_py < best_cost) { best_cost = c_py; best_push = ax1 * d_py; }

                    let c_ny = d_ny + escape_bounds_penalty(pos - ax1 * d_ny, in_lo, in_hi);
                    if (c_ny < best_cost) { best_cost = c_ny; best_push = -ax1 * d_ny; }

                    let c_pz = d_pz + escape_bounds_penalty(pos + ax2 * d_pz, in_lo, in_hi);
                    if (c_pz < best_cost) { best_cost = c_pz; best_push = ax2 * d_pz; }

                    let c_nz = d_nz + escape_bounds_penalty(pos - ax2 * d_nz, in_lo, in_hi);
                    if (c_nz < best_cost) { best_push = -ax2 * d_nz; }

                    pos += best_push;
                }
            } else if (kind < 1.5) {
                let R = p.shape_params.x * max(scale.x, max(scale.y, scale.z));
                let r_len = length(P);
                let dist = r_len - R;
                if (dist < min_clear) {
                    let ldir = select(vec3<f32>(0.0, 1.0, 0.0), P / max(r_len, 1e-5), r_len > 1e-5);
                    pos += (ax0 * ldir.x + ax1 * ldir.y + ax2 * ldir.z) * (min_clear - dist);
                }
            } else if (kind < 2.5) {
                let hw = p.shape_params.x * scale.x;
                let hh = p.shape_params.z * scale.z;
                let double_sided = (flags & 2u) != 0u;
                if (abs(P.x) <= hw + min_clear && abs(P.z) <= hh + min_clear) {
                    if (!double_sided) {
                        if (P.y > -max_off_len && P.y < min_clear) {
                            pos += ax1 * (min_clear - P.y);
                        }
                    } else if (abs(P.y) < min_clear) {
                        let sy = select(-1.0, 1.0, P.y >= 0.0);
                        pos += ax1 * (sy * (min_clear - abs(P.y)));
                    }
                }
            } else {
                let R = p.shape_params.x * max(scale.x, scale.z);
                let HH = p.shape_params.y * scale.y;
                let r_xz = length(P.xz);
                let d_rad = r_xz - R;
                let d_ax = abs(P.y) - HH;
                if (d_rad < min_clear && d_ax < min_clear) {
                    let r_dir = select(vec2<f32>(1.0, 0.0), P.xz / max(r_xz, 1e-5), r_xz > 1e-5);
                    let sy = select(-1.0, 1.0, P.y >= 0.0);
                    if (d_rad < 0.0 && d_ax < 0.0) {
                        let esc_r = R - r_xz + min_clear;
                        let esc_y = HH - abs(P.y) + min_clear;
                        if (esc_r <= esc_y) {
                            pos += (ax0 * r_dir.x + ax2 * r_dir.y) * esc_r;
                        } else {
                            pos += ax1 * (sy * esc_y);
                        }
                    } else {
                        let out2 = max(vec2<f32>(d_rad, d_ax), vec2<f32>(0.0));
                        let dist = length(out2);
                        if (dist < min_clear) {
                            var push_l = vec3<f32>(r_dir.x, 0.0, r_dir.y);
                            if (dist > 1e-5) {
                                let w2 = out2 / dist;
                                push_l = vec3<f32>(r_dir.x * w2.x, sy * w2.y, r_dir.y * w2.x);
                            } else if (d_ax > d_rad) {
                                push_l = vec3<f32>(0.0, sy, 0.0);
                            }
                            pos += (ax0 * push_l.x + ax1 * push_l.y + ax2 * push_l.z) * (min_clear - dist);
                        }
                    }
                }
            }
        }
        pos = p0 + clamp(pos - p0, -max_off, max_off);
    }

    let offset = clamp(pos - p0, -max_off, max_off);
    let final_pos = p0 + offset;
    var is_active = 1.0;

    for (var i = 0u; i < proxy_count; i = i + 1u) {
        let p = proxies[i];
        let flags = u32(p.albedo_flags.w + 0.25);
        if ((flags & 1u) == 0u) {
            continue;
        }
        if (distance(final_pos, p.world_sphere.xyz) > p.world_sphere.w + 0.02) {
            continue;
        }
        let W = p.inv_world;
        let row0 = vec3<f32>(W[0].x, W[1].x, W[2].x);
        let row1 = vec3<f32>(W[0].y, W[1].y, W[2].y);
        let row2 = vec3<f32>(W[0].z, W[1].z, W[2].z);
        let scale = 1.0 / max(vec3<f32>(length(row0), length(row1), length(row2)), vec3<f32>(1e-6));
        let P = (W * vec4<f32>(final_pos, 1.0)).xyz * scale;
        let kind = p.shape_params.w;

        if (kind < 0.5) {
            let H = p.shape_params.xyz * scale;
            let q = abs(P) - H;
            if (max(q.x, max(q.y, q.z)) < -0.008) {
                is_active = 0.0;
                break;
            }
        } else if (kind < 1.5) {
            let R = p.shape_params.x * max(scale.x, max(scale.y, scale.z));
            if (length(P) - R < -0.008) {
                is_active = 0.0;
                break;
            }
        } else if (kind >= 2.5) {
            let R = p.shape_params.x * max(scale.x, scale.z);
            let HH = p.shape_params.y * scale.y;
            if (length(P.xz) - R < -0.008 && abs(P.y) - HH < -0.008) {
                is_active = 0.0;
                break;
            }
        }
    }

    let ppr = max(u.counts.w, 1u);
    textureStore(out_state, probe_state_px(probe_idx, ppr), vec4<f32>(offset, is_active));
}
"#
    )
}

/// Builds the WGSL source for Compute Pass 1 (`cs_ddgi_trace`).
pub(super) fn build_trace_wgsl() -> String {
    format!(
        "{DDGI_COMPUTE_COMMON_WGSL}\n{GDF_QUERY_WGSL}\n{}",
        r#"
@group(0) @binding(0) var<uniform> u: DynamicGiUniforms;
@group(0) @binding(1) var<storage, read> proxies: array<GpuGiProxy>;
@group(0) @binding(2) var<storage, read_write> ray_results: array<vec4<f32>>;
@group(0) @binding(3) var prev_irr_atlas: texture_2d<f32>;
@group(0) @binding(4) var prev_mom_atlas: texture_2d<f32>;
@group(0) @binding(5) var lin_sampler: sampler;
@group(0) @binding(6) var cur_state_tex: texture_2d<f32>;
@group(0) @binding(7) var prev_state_tex: texture_2d<f32>;
@group(0) @binding(8) var gdf_tex: texture_3d<f32>;
@group(0) @binding(9) var<storage, read> gdf_owner: array<u32>;
@group(0) @binding(10) var<storage, read> surface_cache: array<vec4<f32>>;
@group(0) @binding(11) var<storage, read> quad_indices: array<u32>;

fn world_normal_from_inv(W: mat4x4<f32>, local_n: vec3<f32>) -> vec3<f32> {
    let wn = vec3<f32>(
        dot(W[0].xyz, local_n),
        dot(W[1].xyz, local_n),
        dot(W[2].xyz, local_n),
    );
    let len2 = dot(wn, wn);
    return select(vec3<f32>(0.0, 1.0, 0.0), wn * inverseSqrt(len2), len2 > 1e-12);
}

fn intersect_proxy(
    p: GpuGiProxy,
    ro: vec3<f32>,
    rd: vec3<f32>,
    max_t: f32,
    shadow_ray: bool,
) -> vec4<f32> {
    // Returns vec4(local_n.xyz, t_hit); t_hit < 0.0 on miss, t_hit == 0.005 on buried interior hit.
    let oc = p.world_sphere.xyz - ro;
    let proj = dot(oc, rd);
    let rad = p.world_sphere.w;
    if (proj + rad <= 0.0 || proj - rad >= max_t) {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }
    let perp2 = dot(oc, oc) - proj * proj;
    if (perp2 > rad * rad) {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }

    let W = p.inv_world;
    let lro = (W * vec4<f32>(ro, 1.0)).xyz;
    let lrd = (W * vec4<f32>(rd, 0.0)).xyz;
    let kind = p.shape_params.w;
    let flags = u32(p.albedo_flags.w + 0.25);
    let casts_shadow = (flags & 1u) != 0u;
    let double_sided = (flags & 2u) != 0u;

    if (kind < 0.5) {
        let half_ext = p.shape_params.xyz;
        let safe_dir = select(
            max(lrd, vec3<f32>(1e-8)),
            min(lrd, vec3<f32>(-1e-8)),
            lrd < vec3<f32>(0.0),
        );
        let inv_d = 1.0 / safe_dir;
        let t0 = (-half_ext - lro) * inv_d;
        let t1 = (half_ext - lro) * inv_d;
        let tmin_v = min(t0, t1);
        let tmax_v = max(t0, t1);
        let t_near = max(tmin_v.x, max(tmin_v.y, tmin_v.z));
        let t_far = min(tmax_v.x, min(tmax_v.y, tmax_v.z));
        if (t_far < 1e-4 || t_near > t_far || t_near >= max_t) {
            return vec4<f32>(0.0, 0.0, 0.0, -1.0);
        }
        if (t_near < 1e-4) {
            if (shadow_ray || !casts_shadow) {
                return vec4<f32>(0.0, 0.0, 0.0, -1.0);
            }
            if (!double_sided) {
                return vec4<f32>(0.0, 1.0, 0.0, 0.005);
            }
            if (t_far >= max_t) {
                return vec4<f32>(0.0, 0.0, 0.0, -1.0);
            }
            var ln = vec3<f32>(0.0);
            if (tmax_v.x <= tmax_v.y && tmax_v.x <= tmax_v.z) {
                ln.x = select(1.0, -1.0, lrd.x >= 0.0);
            } else if (tmax_v.y <= tmax_v.z) {
                ln.y = select(1.0, -1.0, lrd.y >= 0.0);
            } else {
                ln.z = select(1.0, -1.0, lrd.z >= 0.0);
            }
            return vec4<f32>(ln, t_far);
        }
        var ln = vec3<f32>(0.0);
        if (tmin_v.x >= tmin_v.y && tmin_v.x >= tmin_v.z) {
            ln.x = select(1.0, -1.0, lrd.x > 0.0);
        } else if (tmin_v.y >= tmin_v.z) {
            ln.y = select(1.0, -1.0, lrd.y > 0.0);
        } else {
            ln.z = select(1.0, -1.0, lrd.z > 0.0);
        }
        return vec4<f32>(ln, t_near);
    } else if (kind < 1.5) {
        let r = max(p.shape_params.x, 1e-4);
        let a = dot(lrd, lrd);
        if (a <= 1e-12) {
            return vec4<f32>(0.0, 0.0, 0.0, -1.0);
        }
        let half_b = dot(lro, lrd);
        let c = dot(lro, lro) - r * r;
        let disc = half_b * half_b - a * c;
        if (disc < 0.0) {
            return vec4<f32>(0.0, 0.0, 0.0, -1.0);
        }
        let s = sqrt(disc);
        let t_near = (-half_b - s) / a;
        let t_far = (-half_b + s) / a;
        if (t_near >= 1e-4 && t_near < max_t) {
            let hp = lro + lrd * t_near;
            return vec4<f32>(normalize(hp), t_near);
        }
        if (!shadow_ray && casts_shadow && t_near < 1e-4 && t_far > 1e-4) {
            return vec4<f32>(0.0, 1.0, 0.0, 0.005);
        }
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    } else if (kind < 2.5) {
        if (abs(lrd.y) <= 1e-7) {
            return vec4<f32>(0.0, 0.0, 0.0, -1.0);
        }
        let t = -lro.y / lrd.y;
        if (t < 1e-4 || t >= max_t) {
            return vec4<f32>(0.0, 0.0, 0.0, -1.0);
        }
        let hp = lro + lrd * t;
        if (abs(hp.x) > p.shape_params.x || abs(hp.z) > p.shape_params.z) {
            return vec4<f32>(0.0, 0.0, 0.0, -1.0);
        }
        if (!double_sided && lrd.y >= 0.0) {
            if (!shadow_ray && casts_shadow) {
                return vec4<f32>(0.0, 1.0, 0.0, 0.005);
            }
            return vec4<f32>(0.0, 0.0, 0.0, -1.0);
        }
        let ny = select(1.0, -1.0, lrd.y > 0.0);
        return vec4<f32>(0.0, ny, 0.0, t);
    } else {
        let r = max(p.shape_params.x, 1e-4);
        let hh = max(p.shape_params.y, 1e-4);
        var best_t = max_t;
        var best_n = vec3<f32>(0.0, 1.0, 0.0);
        var found = false;

        let a = lrd.x * lrd.x + lrd.z * lrd.z;
        if (a > 1e-10) {
            let half_b = lro.x * lrd.x + lro.z * lrd.z;
            let c = lro.x * lro.x + lro.z * lro.z - r * r;
            let disc = half_b * half_b - a * c;
            if (disc >= 0.0) {
                let s = sqrt(disc);
                let t_side = (-half_b - s) / a;
                if (t_side >= 1e-4 && t_side < best_t) {
                    let y_hit = lro.y + lrd.y * t_side;
                    if (abs(y_hit) <= hh) {
                        best_t = t_side;
                        best_n = normalize(vec3<f32>(lro.x + lrd.x * t_side, 0.0, lro.z + lrd.z * t_side));
                        found = true;
                    }
                } else if (!shadow_ray && casts_shadow && t_side < 1e-4 && ((-half_b + s) / a) > 1e-4 && abs(lro.y) < hh) {
                    return vec4<f32>(0.0, 1.0, 0.0, 0.005);
                }
            }
        }
        if (abs(lrd.y) > 1e-7) {
            for (var sgn = -1; sgn <= 1; sgn = sgn + 2) {
                let cap_y = f32(sgn) * hh;
                let t_cap = (cap_y - lro.y) / lrd.y;
                if (t_cap >= 1e-4 && t_cap < best_t) {
                    let hx = lro.x + lrd.x * t_cap;
                    let hz = lro.z + lrd.z * t_cap;
                    if (hx * hx + hz * hz <= r * r) {
                        best_t = t_cap;
                        best_n = vec3<f32>(0.0, f32(sgn), 0.0);
                        found = true;
                    }
                }
            }
        }
        if (found) {
            return vec4<f32>(best_n, best_t);
        }
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }
}

fn soft_shadow_gdf(ro: vec3<f32>, rd: vec3<f32>, max_t: f32) -> f32 {
    if (u.gdf_dims_quads.x <= 1u) {
        return select(1.0, 0.0, any_shadow_hit(ro, rd, max_t));
    }
    // Check analytic zero-thickness quads first (usually 0..4 entries).
    let qn = u.gdf_dims_quads.w;
    for (var qi = 0u; qi < qn; qi = qi + 1u) {
        let p = proxies[quad_indices[qi]];
        if (intersect_proxy(p, ro, rd, max_t, true).w > 0.0) {
            return 0.0;
        }
    }
    let gdf_min = u.gdf_min_voxel.xyz;
    let gdf_inv_size = u.gdf_inv_size_band.xyz;
    let voxel_m = max(u.gdf_min_voxel.w, 0.08);
    var t = max(voxel_m * 0.85, 0.14);
    var vis = 1.0;
    var exited_gdf = false;
    for (var s = 0u; s < 32u; s = s + 1u) {
        if (t >= max_t) {
            exited_gdf = true;
            break;
        }
        let uvw = gdf_world_to_uvw(ro + rd * t, gdf_min, gdf_inv_size);
        if (!gdf_in_bounds(uvw)) {
            break;
        }
        let d = textureSampleLevel(gdf_tex, lin_sampler, uvw, 0.0).r;
        if (d < 0.008) {
            return 0.0;
        }
        vis = min(vis, clamp((10.0 * d) / max(t, 0.04), 0.0, 1.0));
        t += max(d * 0.90, voxel_m * 0.24);
    }
    if (!exited_gdf && t < max_t && any_shadow_hit(ro, rd, max_t)) {
        return 0.0;
    }
    return smoothstep(0.0, 1.0, vis);
}

fn any_shadow_hit(ro: vec3<f32>, rd: vec3<f32>, max_t: f32) -> bool {
    let n = u.counts.y;
    for (var i = 0u; i < n; i = i + 1u) {
        let p = proxies[i];
        if ((u32(p.albedo_flags.w + 0.25) & 1u) == 0u) {
            continue;
        }
        if (intersect_proxy(p, ro, rd, max_t, true).w > 0.0) {
            return true;
        }
    }
    return false;
}

fn sample_prev_grid_irradiance(world_pos: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    if (u.prev_grid_min_valid.w < 0.5) {
        return vec3<f32>(0.0);
    }
    let dims = u.grid_dims.xyz;
    let prev_min = u.prev_grid_min_valid.xyz;
    let spacing = u.probe_spacing_max_dist.xyz;
    let max_coord = vec3<f32>(dims - vec3<u32>(1u));
    let biased_pos = world_pos + normal * max(u.biases_bounce_sky.x * 0.5, 0.05);
    let rel = (biased_pos - prev_min) * u.inv_probe_spacing_intensity.xyz;
    if (any(rel < vec3<f32>(-0.5)) || any(rel > max_coord + vec3<f32>(0.5))) {
        return vec3<f32>(0.0);
    }
    let clamped = clamp(rel, vec3<f32>(0.0), max_coord);
    let base_f = floor(clamped);
    let alpha = clamped - base_f;
    let base = min(vec3<u32>(base_f), dims - vec3<u32>(1u));
    let max_idx = dims - vec3<u32>(1u);
    let ppr = u.counts.w;
    let inv_irr = u.atlas_inv_sizes.xy;
    let inv_mom = u.atlas_inv_sizes.zw;

    var sum_irr = vec3<f32>(0.0);
    var sum_w = 0.0;
    for (var k = 0u; k < 8u; k = k + 1u) {
        let off = vec3<u32>(k & 1u, (k >> 1u) & 1u, (k >> 2u) & 1u);
        let c = min(base + off, max_idx);
        let pidx = probe_index_from_coord(c, dims);
        let pstate = textureLoad(prev_state_tex, probe_state_px(pidx, ppr), 0);
        if (pstate.w < 0.5) {
            continue;
        }
        let wx = max(select(1.0 - alpha.x, alpha.x, off.x == 1u), 0.005);
        let wy = max(select(1.0 - alpha.y, alpha.y, off.y == 1u), 0.005);
        let wz = max(select(1.0 - alpha.z, alpha.z, off.z == 1u), 0.005);
        let trilin = wx * wy * wz;
        let probe_pos = prev_min + vec3<f32>(c) * spacing + pstate.xyz;
        let true_to_probe = probe_pos - world_pos;
        let true_len = length(true_to_probe);
        let true_dir = select(normal, true_to_probe / max(true_len, 1e-5), true_len > 1e-5);
        let raw_nd = dot(true_dir, normal);
        if (raw_nd <= -0.02) {
            continue;
        }
        let backface_w = smoothstep(-0.02, 0.24, raw_nd);

        let probe_to_biased = biased_pos - probe_pos;
        let dist_to_biased = length(probe_to_biased);
        let dir_from_probe = select(
            -normal,
            probe_to_biased / max(dist_to_biased, 1e-5),
            dist_to_biased > 1e-5,
        );
        let mom = textureSampleLevel(
            prev_mom_atlas,
            lin_sampler,
            moments_atlas_uv(pidx, dir_from_probe, ppr, inv_mom),
            0.0,
        ).xy;
        let dist_check = max(dist_to_biased - 0.02, 0.0);
        var cheb_w = 1.0;
        if (dist_check > mom.x) {
            let variance = abs(mom.y - mom.x * mom.x) + 0.0020;
            let diff = dist_check - mom.x;
            let raw_cheb = variance / (variance + diff * diff);
            let cubed = raw_cheb * raw_cheb * raw_cheb;
            cheb_w = smoothstep(0.08, 1.0, cubed);
        }
        if (cheb_w < 0.20) {
            cheb_w = (cheb_w * cheb_w * cheb_w) * 25.0;
        }
        let vis_w = backface_w * cheb_w;
        let w = trilin * vis_w;
        if (w > 1e-6) {
            let uv = irradiance_atlas_uv(pidx, normal, ppr, inv_irr);
            let irr_s = textureSampleLevel(prev_irr_atlas, lin_sampler, uv, 0.0);
            if (irr_s.a >= 0.5) {
                sum_irr += max(irr_s.rgb, vec3<f32>(0.0)) * w;
                sum_w += w;
            }
        }
    }
    if (sum_w <= 1e-5) {
        return vec3<f32>(0.0);
    }
    return sum_irr / max(sum_w, 1e-3);
}

fn eval_sky_miss(dir: vec3<f32>) -> vec3<f32> {
    let t = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    return mix(u.sky_ground_exposure.rgb, u.sky_up_radius.rgb, t) * u.biases_bounce_sky.w;
}

@compute @workgroup_size(64, 1, 1)
fn cs_ddgi_trace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rays_per_probe = u.counts.x;
    let total_rays = u.grid_dims.w * rays_per_probe;
    let flat_id = gid.x;
    if (flat_id >= total_rays || rays_per_probe == 0u) {
        return;
    }

    let probe_idx = flat_id / rays_per_probe;
    let ray_idx = flat_id - probe_idx * rays_per_probe;
    let cstate = textureLoad(cur_state_tex, probe_state_px(probe_idx, u.counts.w), 0);
    if (cstate.w < 0.5) {
        ray_results[flat_id] = vec4<f32>(0.0, 0.0, 0.0, -1.0);
        return;
    }
    let ro = probe_world_pos(
        probe_idx,
        u.grid_min_hysteresis.xyz,
        u.probe_spacing_max_dist.xyz,
        u.grid_dims.xyz,
    ) + cstate.xyz;
    let rd = spherical_fibonacci_rotated(ray_idx, rays_per_probe, u.rot_row0.xyz, u.rot_row1.xyz, u.rot_row2.xyz);
    let max_dist = u.probe_spacing_max_dist.w;

    var best_t = max_dist;
    var best_local_n = vec3<f32>(0.0, 1.0, 0.0);
    var best_idx = 0u;
    var hit_any = false;
    var buried = false;

    let proxy_count = u.counts.y;
    let use_gdf = u.gdf_dims_quads.x > 1u && proxy_count > 0u;
    var gdf_resolved = false;

    if (use_gdf) {
        let gdf_min = u.gdf_min_voxel.xyz;
        let gdf_inv_size = u.gdf_inv_size_band.xyz;
        let gdf_dims = u.gdf_dims_quads.xyz;
        let voxel_m = max(u.gdf_min_voxel.w, 0.08);
        let hit_eps = max(voxel_m * 0.08, 0.015);
        var t = 0.02;
        var prev_t = 0.0;
        var marched_inside = false;
        let start_uvw = gdf_world_to_uvw(ro, gdf_min, gdf_inv_size);
        if (gdf_in_bounds(start_uvw)) {
            let d0 = textureSampleLevel(gdf_tex, lin_sampler, start_uvw, 0.0).r;
            if (d0 < -0.02) {
                // Probe slightly inside solid voxel: confirm via owning proxy exact hit.
                let o0 = gdf_owner[gdf_owner_index(start_uvw, gdf_dims)];
                if (o0 < proxy_count) {
                    let exact0 = intersect_proxy(proxies[o0], ro, rd, max_dist, false);
                    if (exact0.w > 0.0 && exact0.w <= 0.006) {
                        best_t = exact0.w;
                        best_local_n = exact0.xyz;
                        best_idx = o0;
                        hit_any = true;
                        buried = true;
                        gdf_resolved = true;
                    }
                }
            }
        }
        if (!gdf_resolved) {
            var hit_uvw = start_uvw;
            for (var step = 0u; step < 40u; step = step + 1u) {
                if (t >= max_dist) {
                    break;
                }
                let p = ro + rd * t;
                let uvw = gdf_world_to_uvw(p, gdf_min, gdf_inv_size);
                if (!gdf_in_bounds(uvw)) {
                    break;
                }
                let samp = textureSampleLevel(gdf_tex, lin_sampler, uvw, 0.0);
                if (samp.r < hit_eps) {
                    marched_inside = true;
                    hit_uvw = uvw;
                    break;
                }
                prev_t = t;
                t += max(samp.r * 0.90, voxel_m * 0.18);
            }
            if (marched_inside) {
                // 4-step bisection tightens the sphere-traced crossing onto the surface.
                var lo = prev_t;
                var hi = t;
                for (var bi = 0u; bi < 4u; bi = bi + 1u) {
                    let mid = 0.5 * (lo + hi);
                    let m_uvw = gdf_world_to_uvw(ro + rd * mid, gdf_min, gdf_inv_size);
                    let md = textureSampleLevel(gdf_tex, lin_sampler, m_uvw, 0.0).r;
                    if (md < hit_eps) {
                        hi = mid;
                        hit_uvw = m_uvw;
                    } else {
                        lo = mid;
                    }
                }
                let max_accept = hi + voxel_m * 0.6;
                let owner = gdf_owner[gdf_owner_index(hit_uvw, gdf_dims)];
                if (owner < proxy_count) {
                    let er = intersect_proxy(proxies[owner], ro, rd, best_t, false);
                    if (er.w > 0.0 && er.w <= max_accept && er.w < best_t) {
                        best_t = er.w;
                        best_local_n = er.xyz;
                        best_idx = owner;
                        hit_any = true;
                        buried = er.w <= 0.006;
                        gdf_resolved = true;
                    }
                }
                // Check immediate 6-neighbor voxel owners within `[0, max_accept]` and keep the
                // closest exact intersection so corner/thin-wall intersections never tunnel.
                let base_c = vec3<i32>(clamp(
                    hit_uvw * vec3<f32>(gdf_dims),
                    vec3<f32>(0.0),
                    vec3<f32>(gdf_dims) - vec3<f32>(1.0),
                ));
                for (var ni = 0u; ni < 6u; ni = ni + 1u) {
                    var delta = vec3<i32>(0);
                    if (ni == 0u) { delta.x = 1; }
                    else if (ni == 1u) { delta.x = -1; }
                    else if (ni == 2u) { delta.y = 1; }
                    else if (ni == 3u) { delta.y = -1; }
                    else if (ni == 4u) { delta.z = 1; }
                    else { delta.z = -1; }
                    let nc = clamp(base_c + delta, vec3<i32>(0), vec3<i32>(gdf_dims) - vec3<i32>(1));
                    let nf = (u32(nc.z) * gdf_dims.y + u32(nc.y)) * gdf_dims.x + u32(nc.x);
                    let nb_owner = gdf_owner[nf];
                    if (nb_owner < proxy_count && nb_owner != owner) {
                        let er = intersect_proxy(proxies[nb_owner], ro, rd, best_t, false);
                        if (er.w > 0.0 && er.w <= max_accept && er.w < best_t) {
                            best_t = er.w;
                            best_local_n = er.xyz;
                            best_idx = nb_owner;
                            hit_any = true;
                            buried = er.w <= 0.006;
                            gdf_resolved = true;
                        }
                    }
                }
                // If 1+6 neighbor O(1) owner lookup misses on a grazing corner ray, fall through
                // to the exact proxy scan below rather than approximating `hit_pos` / `hit_n` inside
                // a solid voxel (prevents grazing thin-wall leaks).
            }
            // Check exact analytic quads (zero-thickness single-sided cutaway walls).
            let qn = u.gdf_dims_quads.w;
            for (var qi = 0u; qi < qn; qi = qi + 1u) {
                let qidx = quad_indices[qi];
                let res = intersect_proxy(proxies[qidx], ro, rd, best_t, false);
                if (res.w > 0.0 && res.w < best_t) {
                    best_t = res.w;
                    best_local_n = res.xyz;
                    best_idx = qidx;
                    hit_any = true;
                    buried = res.w <= 0.006;
                    gdf_resolved = true;
                }
            }
        }
        // Only fall back to exact linear scan when the ray escaped GDF without hitting a quad.
        if (!gdf_resolved && !hit_any) {
            for (var i = 0u; i < proxy_count; i = i + 1u) {
                let res = intersect_proxy(proxies[i], ro, rd, best_t, false);
                if (res.w > 0.0 && res.w < best_t) {
                    best_t = res.w;
                    best_local_n = res.xyz;
                    best_idx = i;
                    hit_any = true;
                    buried = res.w <= 0.006;
                    if (buried) {
                        break;
                    }
                }
            }
        }
    } else {
        for (var i = 0u; i < proxy_count; i = i + 1u) {
            let res = intersect_proxy(proxies[i], ro, rd, best_t, false);
            if (res.w > 0.0 && res.w < best_t) {
                best_t = res.w;
                best_local_n = res.xyz;
                best_idx = i;
                hit_any = true;
                buried = res.w <= 0.006;
                if (buried) {
                    break;
                }
            }
        }
    }

    if (!hit_any) {
        ray_results[flat_id] = vec4<f32>(eval_sky_miss(rd), max_dist);
        return;
    }
    if (buried) {
        ray_results[flat_id] = vec4<f32>(0.0, 0.0, 0.0, -0.01);
        return;
    }

    let hit_proxy = proxies[best_idx];
    var hit_n = world_normal_from_inv(hit_proxy.inv_world, best_local_n);
    if (dot(hit_n, rd) > 0.0) {
        hit_n = -hit_n;
    }
    let hit_pos = ro + rd * best_t;
    let albedo = hit_proxy.albedo_flags.rgb;
    var radiance = hit_proxy.emissive_rough.rgb;

    if (dot(albedo, vec3<f32>(1.0)) > 1e-4) {
        let shadow_ro = hit_pos + hit_n * 0.03;
        let light_count = min(u.counts.z, 32u);
        for (var li = 0u; li < light_count; li = li + 1u) {
            let light = u.lights[li];
            let l_kind = light.pos_kind.w;
            let l_col = light.color_intensity.rgb * light.color_intensity.w;
            let casts_shadow = light.cone_params.z > 0.5;

            if (l_kind < 0.5) {
                let l_dir = normalize(light.pos_kind.xyz);
                let ndl = dot(hit_n, l_dir);
                if (ndl > 1e-4) {
                    var vis = 1.0;
                    if (casts_shadow) {
                        vis = soft_shadow_gdf(shadow_ro, l_dir, max_dist);
                    }
                    if (vis > 1e-4) {
                        radiance += (albedo * (1.0 / PI)) * l_col * (ndl * vis);
                    }
                }
            } else if (l_kind < 2.5) {
                let delta = light.pos_kind.xyz - hit_pos;
                let dist2 = dot(delta, delta);
                let dist = sqrt(max(dist2, 1e-5));
                let l_dir = delta / dist;
                let ndl = dot(hit_n, l_dir);
                if (ndl > 1e-4) {
                    var att = 1.0 / max(dist2, 0.04);
                    let range = light.dir_range.w;
                    if (range > 0.0) {
                        if (dist >= range) {
                            att = 0.0;
                        } else {
                            let r2 = (dist / range) * (dist / range);
                            let win = max(1.0 - r2 * r2, 0.0);
                            att *= win * win;
                        }
                    }
                    if (l_kind > 1.5 && att > 1e-5) {
                        let cos_ang = dot(l_dir, normalize(light.dir_range.xyz));
                        let cone = smoothstep(
                            light.cone_params.y,
                            max(light.cone_params.x, light.cone_params.y + 1e-4),
                            cos_ang,
                        );
                        att *= cone;
                    }
                    if (att * ndl > 1e-5) {
                        var vis = 1.0;
                        if (casts_shadow && dist > 0.06) {
                            vis = soft_shadow_gdf(shadow_ro, l_dir, dist - 0.04);
                        }
                        if (vis > 1e-4) {
                            radiance += (albedo * (1.0 / PI)) * l_col * (att * ndl * vis);
                        }
                    }
                }
            } else {
                let delta = light.pos_kind.xyz - hit_pos;
                let dist2 = dot(delta, delta);
                let dist = sqrt(max(dist2, 1e-5));
                let l_dir = delta / dist;
                let ndl = dot(hit_n, l_dir);
                let area_n = normalize(light.dir_range.xyz);
                let emit_cos = select(
                    max(dot(area_n, -l_dir), 0.0),
                    abs(dot(area_n, l_dir)),
                    light.cone_params.y > 0.5,
                );
                if (ndl > 1e-4 && emit_cos > 1e-4) {
                    let solid_angle = (light.cone_params.x * emit_cos) / max(dist2 + light.cone_params.x * 0.25, 0.05);
                    let vis = soft_shadow_gdf(shadow_ro, l_dir, max(dist - 0.05, 0.02));
                    if (vis > 1e-4) {
                        radiance += (albedo * (1.0 / PI)) * l_col * (solid_angle * ndl * vis);
                    }
                }
            }
        }

        let bounce_k = u.biases_bounce_sky.z;
        if (bounce_k > 1e-4) {
            let safe_alb = min(albedo, vec3<f32>(0.85));
            let kind = hit_proxy.shape_params.w;
            var card_idx = gdf_local_face_index(best_local_n) * SC_TILES_PER_FACE;
            if (kind < 0.5 || (kind >= 1.5 && kind < 2.5)) {
                let lhp = (hit_proxy.inv_world * vec4<f32>(hit_pos, 1.0)).xyz;
                let half_ext = select(
                    hit_proxy.shape_params.xyz,
                    vec3<f32>(hit_proxy.shape_params.x, 0.01, hit_proxy.shape_params.z),
                    kind >= 1.5,
                );
                card_idx = gdf_face_tile_index(lhp, best_local_n, half_ext);
            }
            let sc_card = surface_cache[best_idx * SC_CARDS_PER_PROXY + card_idx];
            let prev_irr = sample_prev_grid_irradiance(hit_pos, hit_n);
            // Combine spatially-tiled surface-cache feedback with Chebyshev-guarded probe lookup
            // (zero `max(...)` override so sealed thin-wall rooms never leak).
            let probe_bounce = safe_alb * prev_irr * bounce_k;
            let cache_bounce = select(vec3<f32>(0.0), max(sc_card.rgb, vec3<f32>(0.0)), sc_card.w > 0.5);
            var dfao_hit = 1.0;
            if (u.gdf_dims_quads.x > 1u) {
                dfao_hit = eval_dfao_gdf(
                    gdf_tex,
                    lin_sampler,
                    hit_pos,
                    hit_n,
                    u.gdf_min_voxel.xyz,
                    u.gdf_inv_size_band.xyz,
                    u.gdf_min_voxel.w,
                );
            }
            radiance += mix(probe_bounce, cache_bounce, 0.55) * (0.60 + 0.40 * dfao_hit);
        }
    }

    ray_results[flat_id] = vec4<f32>(clamp(radiance, vec3<f32>(0.0), vec3<f32>(64.0)), best_t);
}
"#
    )
}
