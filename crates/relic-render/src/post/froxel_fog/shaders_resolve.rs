//! Temporal history reprojection (`cs_froxel_temporal`), shifted-exponential Beer-Lambert Z
//! integration (`cs_froxel_integrate`), 4-tap Sigg & Hadwiger C2 cubic B-spline HDR composite
//! (`fs_froxel_fog_composite`), and non-compute analytical height-fog fallback
//! (`fs_froxel_fog_fallback`) WGSL shaders for [`super::FroxelFogPass`].

/// Compute Pass 2 (`cs_froxel_temporal`): 3D froxel history reprojection via single-matrix
/// `cur_to_prev_clip` with stationary fast-path and velocity-adaptive ghost damping.
pub(super) const FROXEL_FOG_TEMPORAL_WGSL: &str = r#"
@group(0) @binding(1) var raw_tex: texture_3d<f32>;
@group(0) @binding(2) var history_read_tex: texture_3d<f32>;
@group(0) @binding(3) var linear_sampler: sampler;
@group(0) @binding(4) var history_write_tex: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn cs_froxel_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec3<u32>(u.grid_dims.xyz);
    if gid.x >= dims.x || gid.y >= dims.y || gid.z >= dims.z {
        return;
    }

    let coord = vec3<i32>(gid);
    let c0 = textureLoad(raw_tex, coord, 0);
    let blend = u.temporal_params.x;
    let has_history = u.temporal_params.y;
    if has_history < 0.5 || blend <= 0.0 {
        textureStore(history_write_tex, coord, c0);
        return;
    }

    // Stationary camera fast-path: exact 1:1 voxel correspondence preserves full Nyquist sharpness
    // of the 64 temporally accumulated RGSS shadow taps with 1 textureLoad and 0 matrix math.
    if u.temporal_params.z > 0.5 {
        let hist_exact = max(textureLoad(history_read_tex, coord, 0), vec4<f32>(0.0));
        textureStore(history_write_tex, coord, mix(c0, hist_exact, blend));
        return;
    }

    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) * u.inv_grid_and_texels.xy;
    let s_center = (f32(gid.z) + 0.5) * u.grid_dims.w;
    let d_center = ff_slice_depth(s_center, u.depth_range.x, u.camera_pos.w, u.depth_ratio.x);
    let cur_clip_z = ff_clip_depth_from_view(d_center, u.depth_lin);
    let prev_clip = u.cur_to_prev_clip * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, cur_clip_z, 1.0);

    var resolved = c0;
    if prev_clip.w > 1e-6 {
        let prev_ndc = prev_clip.xyz / prev_clip.w;
        let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
        let prev_d = ff_view_distance(prev_ndc.z, u.prev_depth_lin);
        let prev_w = ff_depth_to_slice_fast(
            prev_d,
            u.ambient_color.w,
            u.inv_grid_and_texels.w,
            u.depth_ratio.w,
        );
        let in_bounds = prev_uv.x >= 0.0 && prev_uv.x <= 1.0
            && prev_uv.y >= 0.0 && prev_uv.y <= 1.0
            && prev_ndc.z >= 0.0 && prev_ndc.z <= 1.0
            && prev_w >= 0.0 && prev_w <= 1.0;
        if in_bounds {
            var hist = max(
                textureSampleLevel(
                    history_read_tex,
                    linear_sampler,
                    vec3<f32>(prev_uv, prev_w),
                    0.0,
                ),
                vec4<f32>(0.0),
            );
            let delta_froxels = (vec3<f32>(prev_uv, prev_w) - vec3<f32>(uv, s_center)) * u.grid_dims.xyz;
            let vel = length(delta_froxels);
            if vel > 0.25 {
                let max_xy = vec2<i32>(dims.xy) - vec2<i32>(1);
                let cx0 = textureLoad(raw_tex, vec3<i32>(max(coord.x - 1, 0), coord.y, coord.z), 0);
                let cx1 = textureLoad(raw_tex, vec3<i32>(min(coord.x + 1, max_xy.x), coord.y, coord.z), 0);
                let cy0 = textureLoad(raw_tex, vec3<i32>(coord.x, max(coord.y - 1, 0), coord.z), 0);
                let cy1 = textureLoad(raw_tex, vec3<i32>(coord.x, min(coord.y + 1, max_xy.y), coord.z), 0);
                let nmin = min(c0, min(min(cx0, cx1), min(cy0, cy1)));
                let nmax = max(c0, max(max(cx0, cx1), max(cy0, cy1)));
                let pad = (nmax - nmin) * 0.35 + c0 * 0.08 + vec4<f32>(1e-4);
                let clamped_hist = clamp(hist, max(nmin - pad, vec4<f32>(0.0)), nmax + pad);
                hist = mix(hist, clamped_hist, smoothstep(0.25, 2.5, vel));
            }
            let edge_dist = min(
                min(prev_uv.x, 1.0 - prev_uv.x),
                min(min(prev_uv.y, 1.0 - prev_uv.y), min(prev_w, 1.0 - prev_w)),
            );
            let border_fade = smoothstep(0.0, 0.025, edge_dist);
            let vel_weight = 1.0 / (1.0 + 0.14 * vel);
            let eff_blend = clamp(blend * vel_weight * border_fade, 0.0, 0.95);
            resolved = mix(c0, hist, eff_blend);
        }
    }

    textureStore(history_write_tex, coord, resolved);
}
"#;

/// Compute Pass 3 (`cs_froxel_integrate`): front-to-back analytical Beer-Lambert ray-march
/// integration along shifted-exponential Z slices writing `(in_scattered_rgb, transmittance)`.
pub(super) const FROXEL_FOG_INTEGRATE_WGSL: &str = r#"
@group(0) @binding(1) var resolved_tex: texture_3d<f32>;
@group(0) @binding(2) var integrated_tex: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_froxel_integrate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec3<u32>(u.grid_dims.xyz);
    if gid.x >= dims.x || gid.y >= dims.y {
        return;
    }

    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) * u.inv_grid_and_texels.xy;
    let ndc_xy = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let w0 = u.inv_view_proj * vec4<f32>(ndc_xy, 0.0, 1.0);
    let w1 = w0 + u.inv_view_proj[2];
    let p_near = w0.xyz / select(w0.w, 1e-6, abs(w0.w) < 1e-6);
    let p_far = w1.xyz / select(w1.w, 1e-6, abs(w1.w) < 1e-6);
    let ray_vec = p_far - p_near;
    let ray_span = length(ray_vec);
    let cam_span = max(u.depth_range.w - u.depth_range.z, 1e-4);
    let ray_len_scale = ray_span / cam_span;

    var aabb_t0 = 0.0;
    var aabb_t1 = 1e30;
    if u.bounds_min.w > 0.5 {
        let origin = ff_world_at_linear_depth(p_near, p_far, 0.0);
        let ray = ray_vec / max(ray_span, 1e-6);
        let hit = ff_intersect_aabb(origin, ray, u.bounds_min.xyz, u.bounds_max.xyz);
        aabb_t0 = max(0.0, hit.x);
        aabb_t1 = hit.y;
    }

    let near_d = u.depth_range.x;
    let bias_d = u.camera_pos.w;
    let step_ratio = u.turbulence_params.w;

    let first_active = u.slice_active_bits.w & 0xffffu;
    let last_active = u.slice_active_bits.w >> 16u;

    var accum_scatter = vec3<f32>(0.0);
    var accum_transmittance = 1.0;
    var shifted_d = near_d + bias_d;
    var d0 = near_d;
    let col_xy = vec2<i32>(i32(gid.x), i32(gid.y));

    for (var z: u32 = 0u; z < dims.z; z = z + 1u) {
        shifted_d *= step_ratio;
        let d1 = shifted_d - bias_d;
        let t0 = d0 * ray_len_scale;
        let t1 = d1 * ray_len_scale;
        d0 = d1;

        let coord = vec3<i32>(col_xy, i32(z));
        if z >= first_active && z < last_active {
            let slice_len = max(min(t1, aabb_t1) - max(t0, aabb_t0), 0.0);
            if slice_len > 0.0 {
                let data = textureLoad(resolved_tex, coord, 0);
                let extinction = max(data.a, 0.0);
                let scattering = max(data.rgb, vec3<f32>(0.0));
                if extinction > 1e-7 || any(scattering > vec3<f32>(0.0)) {
                    let slice_trans = exp(-min(extinction * slice_len, 40.0));
                    let integ_scatter = scattering * ((1.0 - slice_trans) / max(extinction, 1e-6));
                    let slice_inscatter = select(scattering * slice_len, integ_scatter, extinction > 1e-5);

                    accum_scatter += accum_transmittance * slice_inscatter;
                    accum_transmittance *= slice_trans;
                }
            }
        }

        textureStore(
            integrated_tex,
            coord,
            vec4<f32>(
                clamp(accum_scatter, vec3<f32>(0.0), vec3<f32>(65000.0)),
                clamp(accum_transmittance, 0.0, 1.0),
            ),
        );
    }
}
"#;

/// Render Pass 4 (`fs_froxel_fog_composite`): 4-tap Sigg & Hadwiger C2 cubic B-spline XY + linear
/// Z lookup at each pixel's linear depth, returning `(inscatter, transmittance)` for
/// premultiplied-alpha `(src = One, dst = SrcAlpha)` compositing directly onto the HDR target.
pub(super) const FROXEL_FOG_COMPOSITE_WGSL: &str = r#"
@group(0) @binding(2) var integrated_tex: texture_3d<f32>;
@group(0) @binding(3) var lin_sampler: sampler;

@fragment
fn fs_froxel_fog_composite(in: FsOut) -> @location(0) vec4<f32> {
    let max_px = max(vec2<i32>(u.scatter_scales.zw) - vec2<i32>(1), vec2<i32>(0));
    let px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), max_px);
    let depth = load_depth(px);

    let near_d = u.depth_range.x;
    let far_d = u.depth_range.y;
    let bias_d = u.camera_pos.w;
    let raw_d = ff_view_distance(depth, u.depth_lin);
    let view_d = select(min(raw_d, far_d), far_d, depth >= 0.99999);

    let w = clamp(
        ff_depth_to_slice_fast(view_d, bias_d, u.inv_grid_and_texels.z, u.depth_ratio.y),
        0.0,
        1.0,
    );
    let grid_xy = u.grid_dims.xy;
    let inv_grid_xy = u.inv_grid_and_texels.xy;
    let grid_z = u.grid_dims.z;
    let inv_z = u.grid_dims.w;
    let fz = w * grid_z;
    if fz <= 1e-5 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let half_z = 0.5 * inv_z;
    let sample_z = clamp((fz - 0.5) * inv_z, half_z, 1.0 - half_z);

    // 4-tap Sigg & Hadwiger C2 cubic B-spline XY filter eliminates 8x8 bilinear diamond/staircase
    // blocks on diagonal sunbeams and window mullions with non-negative weights (zero ringing).
    let tc = in.uv * grid_xy - vec2<f32>(0.5);
    let base = floor(tc);
    let f = tc - base;
    let f2 = f * f;
    let f3 = f2 * f;
    let omf = vec2<f32>(1.0) - f;
    let w0 = (omf * omf * omf) * (1.0 / 6.0);
    let w1 = (3.0 * f3 - 6.0 * f2 + vec2<f32>(4.0)) * (1.0 / 6.0);
    let w3 = f3 * (1.0 / 6.0);
    let g0 = w0 + w1;
    let g1 = vec2<f32>(1.0) - g0;
    let inv_g = vec4<f32>(1.0) / max(vec4<f32>(g0, g1), vec4<f32>(1e-6));
    let h0 = (base - vec2<f32>(0.5) + w1 * inv_g.xy) * inv_grid_xy;
    let h1 = (base + vec2<f32>(1.5) + w3 * inv_g.zw) * inv_grid_xy;
    let uv_min = vec2<f32>(0.5) * inv_grid_xy;
    let uv_max = vec2<f32>(1.0) - uv_min;
    let u0 = clamp(h0, uv_min, uv_max);
    let u1 = clamp(h1, uv_min, uv_max);

    let s00 = textureSampleLevel(integrated_tex, lin_sampler, vec3<f32>(u0.x, u0.y, sample_z), 0.0);
    let s10 = textureSampleLevel(integrated_tex, lin_sampler, vec3<f32>(u1.x, u0.y, sample_z), 0.0);
    let s01 = textureSampleLevel(integrated_tex, lin_sampler, vec3<f32>(u0.x, u1.y, sample_z), 0.0);
    let s11 = textureSampleLevel(integrated_tex, lin_sampler, vec3<f32>(u1.x, u1.y, sample_z), 0.0);
    let fog = (s00 * g0.x + s10 * g1.x) * g0.y + (s01 * g0.x + s11 * g1.x) * g1.y;

    let near_t = clamp(fz, 0.0, 1.0);
    let inscatter = clamp(max(fog.rgb, vec3<f32>(0.0)) * near_t, vec3<f32>(0.0), vec3<f32>(65000.0));
    let transmittance = mix(1.0, clamp(fog.a, 0.0, 1.0), near_t);
    return vec4<f32>(inscatter, transmittance);
}
"#;

/// Lightweight analytical fullscreen exponential height-fog fallback for downlevel non-compute
/// adapters (`!supports_froxel_fog_compute`), preserving `(src = One, dst = SrcAlpha)` HDR
/// compositing and [`crate::ColorHook`].
pub(super) const FROXEL_FOG_FALLBACK_WGSL: &str = r#"
@group(0) @binding(2) var cloud_shadow_tex: texture_2d<f32>;
@group(0) @binding(3) var cloud_shadow_sampler: sampler;

@fragment
fn fs_froxel_fog_fallback(in: FsOut) -> @location(0) vec4<f32> {
    let max_px = max(vec2<i32>(u.scatter_scales.zw) - vec2<i32>(1), vec2<i32>(0));
    let px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), max_px);
    let depth = load_depth(px);

    let near_d = u.depth_range.x;
    let far_d = u.depth_range.y;
    let p_near = ff_world_at_clip(in.uv, 0.0);
    let p_far = ff_world_at_clip(in.uv, 1.0);
    let ray_vec = p_far - p_near;
    let ray_span = length(ray_vec);
    let ray = ray_vec / max(ray_span, 1e-6);
    let cam_span = max(u.depth_range.w - u.depth_range.z, 1e-4);
    let ray_len_scale = ray_span / cam_span;

    let raw_d = ff_view_distance(depth, u.depth_lin);
    let view_d = select(min(raw_d, far_d), far_d, depth >= 0.99999);
    if view_d <= near_d {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let origin = u.camera_pos.xyz;
    var t0 = near_d * ray_len_scale;
    var t1 = view_d * ray_len_scale;
    if u.bounds_min.w > 0.5 {
        let hit = ff_intersect_aabb(origin, ray, u.bounds_min.xyz, u.bounds_max.xyz);
        t0 = max(t0, max(0.0, hit.x));
        t1 = min(t1, hit.y);
    }
    let span = max(t1 - t0, 0.0);
    if span <= 1e-4 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let density = u.global_fog.x;
    let falloff = u.global_fog.y;
    let base_h = u.global_fog.z;
    let g = u.global_fog.w;
    let p_mid = origin + ray * (0.5 * (t0 + t1));
    let h_mid = max(p_mid.y - base_h, 0.0);
    let sigma = density * exp(-min(falloff * h_mid, 40.0));
    let transmittance = exp(-min(sigma * span, 40.0));
    let cloud_vis = eval_cloud_shadow_map(
        cloud_shadow_tex,
        cloud_shadow_sampler,
        p_mid,
        u.cloud_shadow_matrix,
        u.cloud_shadow_params,
    );

    var irrad = u.ambient_color.rgb * u.global_albedo_amb.w;
    let light_count = min(u.counts.x, 32u);
    for (var i: u32 = 0u; i < light_count; i = i + 1u) {
        let light = u.lights[i];
        if light.pos_kind.w < 0.5 && u.scatter_scales.x > 0.0 {
            let l = light.dir_range.xyz;
            let rad = light.color_intensity.rgb * light.color_intensity.w;
            irrad += rad * (u.scatter_scales.x * cloud_vis * ff_phase_hg(dot(ray, l), g));
        }
    }

    let raw_inscatter = max(irrad * u.global_albedo_amb.rgb, vec3<f32>(0.0)) * (1.0 - transmittance);
    let out_inscatter = raw_inscatter; //@nohook
//@hook:    let out_inscatter = _relic_hook(raw_inscatter, p_mid);
    return vec4<f32>(clamp(out_inscatter, vec3<f32>(0.0), vec3<f32>(65000.0)), transmittance);
}
"#;
