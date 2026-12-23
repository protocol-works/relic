//! WGSL fragment shader body for [`super::rain::RainStage`] (`--features weather-rain`).
//!
//! Single-pass HDR stage combining:
//! 1. **World-space animated raindrop ripples & dynamic wetness** on upward-facing geometry
//!    (`n_w.y > 0.65`) with discontinuity-aware normal reconstruction (zero silhouette haloing),
//!    porous albedo darkening, expanding concentric ring highlights, and wet sky-sheen specular.
//! 2. **Multi-layer depth-aware parallax rain streaks** with wind slant and soft atmospheric
//!    lighting, strictly occluded by foreground scene geometry in the depth buffer.

pub(super) const RAIN_BODY_WGSL: &str = r#"
struct RainUniforms {
    inv_view_proj: mat4x4<f32>,
    // [cam.x, cam.y, cam.z, time]
    camera_pos_time: vec4<f32>,
    // [right.x, right.y, right.z, near]
    camera_right_near: vec4<f32>,
    // [up.x, up.y, up.z, far]
    camera_up_far: vec4<f32>,
    // [fwd.x, fwd.y, fwd.z, aspect]
    camera_fwd_aspect: vec4<f32>,
    // [width, height, 1/width, 1/height]
    viewport: vec4<f32>,
    // [intensity, wind_slant, ripple_speed, wetness]
    params0: vec4<f32>,
    // [streak_opacity, 0.0, 0.0, 0.0]
    params1: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: RainUniforms;
// @group(0) @binding(1) is `depth_tex` + `load_depth(px)` from SSAO_DEPTH_*_DECL.
@group(0) @binding(2) var color_tex: texture_2d<f32>;

fn clamp_px(px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(px, vec2<i32>(0), max_px);
}

fn reconstruct_world(px: vec2<i32>, depth: f32) -> vec3<f32> {
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let world = u.inv_view_proj * ndc;
    let inv_w = select(1.0, 1.0 / world.w, abs(world.w) > 1e-6);
    return world.xyz * inv_w;
}

fn hash12(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 = p3 + vec3<f32>(dot(p3, p3.yzx + vec3<f32>(33.33)));
    return fract((p3.x + p3.y) * p3.z);
}

fn hash22(p: vec2<f32>) -> vec2<f32> {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * vec3<f32>(0.1031, 0.1030, 0.0973));
    p3 = p3 + vec3<f32>(dot(p3, p3.yzx + vec3<f32>(33.33)));
    return fract((p3.xx + p3.yz) * p3.zy);
}

fn value_noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let s = f * f * (3.0 - 2.0 * f);
    let a = hash12(i);
    let b = hash12(i + vec2<f32>(1.0, 0.0));
    let c = hash12(i + vec2<f32>(0.0, 1.0));
    let d = hash12(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, s.x), mix(c, d, s.x), s.y);
}

// Evaluates one world-space expanding concentric raindrop ripple layer.
// Returns (grad_x, grad_z, crest_highlight).
fn ripple_layer(
    world_xz: vec2<f32>,
    time: f32,
    cell_scale: f32,
    intensity: f32,
    seed_offset: vec2<f32>,
) -> vec3<f32> {
    let p = world_xz * cell_scale + seed_offset;
    let base_cell = floor(p);
    var grad = vec2<f32>(0.0);
    var crest = 0.0;

    let spawn_prob = clamp(0.28 + intensity * 0.58, 0.0, 0.95);
    for (var oy: i32 = -1; oy <= 1; oy = oy + 1) {
        for (var ox: i32 = -1; ox <= 1; ox = ox + 1) {
            let cell = base_cell + vec2<f32>(f32(ox), f32(oy));
            let rnd = hash22(cell);
            let t_cell = time * (0.75 + 0.45 * rnd.x) + rnd.y * 7.31;
            let cycle = floor(t_cell);
            let phase = fract(t_cell);

            // Deterministic per-cycle spawn gate so drops vary across space and time.
            let gate = hash12(cell + vec2<f32>(cycle * 13.7, cycle * 7.3));
            if gate > spawn_prob {
                continue;
            }
            let drop_jitter = hash22(cell + vec2<f32>(cycle * 3.17, cycle * 11.41));
            let center = cell + vec2<f32>(0.18) + drop_jitter * 0.64;
            let delta = p - center;
            let dist = length(delta);

            let max_r = 0.46;
            if dist > max_r {
                continue;
            }
            let ring_r = phase * max_r;
            let diff = dist - ring_r;
            // Concentric expanding packet with 2-3 damped wave crests.
            let packet = exp(-diff * diff * 95.0);
            let life = (1.0 - phase) * (1.0 - phase) * smoothstep(0.0, 0.06, phase);
            let radial_fade = smoothstep(max_r, max_r * 0.45, dist);
            let env = packet * life * radial_fade;
            if env < 1e-4 {
                continue;
            }

            let wave_phase = diff * 36.0;
            let slope = cos(wave_phase) * env;
            let dir = delta / max(dist, 1e-3);
            grad = grad + dir * slope;
            let ring_peak = pow(max(sin(wave_phase + 1.15), 0.0), 3.0) * env;
            crest = crest + ring_peak;
        }
    }
    return vec3<f32>(grad, crest);
}

// Evaluates one depth-stratified parallax rain streak layer.
fn rain_streak_layer(
    proj_xy: vec2<f32>,
    time: f32,
    wind_slant: f32,
    col_freq: f32,
    row_freq: f32,
    fall_speed: f32,
    streak_width: f32,
    density: f32,
    seed: f32,
) -> f32 {
    // Tilt coordinates by wind slant so drops fall along the wind vector.
    let sx = proj_xy.x + proj_xy.y * wind_slant;
    let col_id = floor(sx * col_freq);
    let col_fx = fract(sx * col_freq);

    let col_rnd = hash22(vec2<f32>(col_id + seed * 37.0, seed * 19.3));
    let speed = fall_speed * (0.85 + 0.35 * col_rnd.x);
    let y_scroll = proj_xy.y + time * speed + col_rnd.y * 17.0;
    let row_id = floor(y_scroll * row_freq);
    let row_fy = fract(y_scroll * row_freq);

    let drop_rnd = hash22(vec2<f32>(col_id * 1.37 + seed * 11.0, row_id * 2.91 + seed * 5.0));
    let threshold = clamp(density * 0.72, 0.0, 0.92);
    if drop_rnd.x > threshold {
        return 0.0;
    }

    // Sub-column jitter prevents vertical alignment banding.
    let center_x = 0.2 + 0.6 * drop_rnd.y;
    let dx = abs(col_fx - center_x);
    let across = smoothstep(streak_width, streak_width * 0.15, dx);
    if across <= 1e-4 {
        return 0.0;
    }

    // Tapered raindrop streak: bright lower head, soft fading upper tail.
    let head_fade = smoothstep(0.0, 0.10, row_fy);
    let tail_fade = pow(max(1.0 - row_fy, 0.0), 2.4);
    let brightness = 0.55 + 0.45 * hash12(vec2<f32>(col_id, row_id + seed * 29.0));
    return across * head_fade * tail_fade * brightness;
}

@fragment
fn fs_rain(in: FsOut) -> @location(0) vec4<f32> {
    let px = clamp_px(vec2<i32>(in.uv * u.viewport.xy));
    let base_rgba = textureLoad(color_tex, px, 0);
    var color = base_rgba.rgb;

    let intensity = u.params0.x;
    let wind_slant = u.params0.y;
    let ripple_speed = u.params0.z;
    let wetness = u.params0.w;
    let streak_opacity = u.params1.x;
    let time = u.camera_pos_time.w;
    let cam_pos = u.camera_pos_time.xyz;

    let depth = load_depth(px);
    let is_sky = depth >= 0.99998;

    var scene_dist = 1e6;
    var world_pos = cam_pos;

    // 1. World-space dynamic wetness & expanding raindrop ripples on upward-facing geometry.
    if !is_sky {
        world_pos = reconstruct_world(px, depth);
        let to_cam = cam_pos - world_pos;
        scene_dist = length(to_cam);
        let view_dir = to_cam / max(scene_dist, 1e-5);

        if wetness > 1e-4 && intensity > 1e-4 {
            let px_l = clamp_px(px + vec2<i32>(-1, 0));
            let px_r = clamp_px(px + vec2<i32>(1, 0));
            let px_u = clamp_px(px + vec2<i32>(0, -1));
            let px_d = clamp_px(px + vec2<i32>(0, 1));

            let d_l = load_depth(px_l);
            let d_r = load_depth(px_r);
            let d_u = load_depth(px_u);
            let d_d = load_depth(px_d);

            // Best-pair one-sided derivatives avoid crossing depth discontinuities (zero haloing).
            let use_r = abs(d_r - depth) < abs(d_l - depth);
            let use_d = abs(d_d - depth) < abs(d_u - depth);

            let p_x = select(reconstruct_world(px_l, d_l), reconstruct_world(px_r, d_r), use_r);
            let p_y = select(reconstruct_world(px_u, d_u), reconstruct_world(px_d, d_d), use_d);
            let dx = select(world_pos - p_x, p_x - world_pos, use_r);
            let dy = select(world_pos - p_y, p_y - world_pos, use_d);

            // Suppress wetness at sharp silhouette / depth discontinuities.
            let max_step = max(0.28, scene_dist * 0.065);
            let step_len = max(length(dx), length(dy));
            let continuity = 1.0 - smoothstep(max_step * 0.65, max_step * 1.25, step_len);

            let cross_n = cross(dy, dx);
            let cross_len = length(cross_n);
            if cross_len > 1e-7 && continuity > 1e-4 {
                var n_w = cross_n / cross_len;
                if dot(n_w, view_dir) < 0.0 {
                    n_w = -n_w;
                }

                // Strictly upward-facing surfaces (n_w.y > 0.65).
                let up_mask = smoothstep(0.65, 0.80, n_w.y) * continuity;
                let dist_fade = 1.0 - smoothstep(14.0, 44.0, scene_dist);
                let wet_mask = up_mask * dist_fade * wetness;

                if wet_mask > 1e-4 {
                    // Broad world-space puddle basin variation so stone mixes damp & pooled sheen.
                    let puddle_n = value_noise2(world_pos.xz * 0.42 + vec2<f32>(3.1, -1.7));
                    let puddle_f = smoothstep(0.22, 0.78, puddle_n);

                    // Two staggered world-space concentric ripple grids.
                    let rt = time * ripple_speed;
                    let r0 = ripple_layer(world_pos.xz, rt, 1.15, intensity, vec2<f32>(0.0, 0.0));
                    let r1 = ripple_layer(world_pos.xz, rt * 1.18 + 3.7, 1.95, intensity, vec2<f32>(17.3, -9.4));
                    let ripple_grad = (r0.xy * 0.72 + r1.xy * 0.48) * clamp(intensity, 0.0, 2.0);
                    let ripple_crest = (r0.z * 0.75 + r1.z * 0.55) * clamp(intensity, 0.0, 2.0);

                    // Porous albedo darkening on wet stone/slate.
                    let darken = mix(1.0, 0.56, wet_mask * (0.62 + 0.38 * puddle_f));
                    color = color * darken;

                    // Perturbed wet normal for sky-sheen specular and expanding ring highlights.
                    let n_wet = normalize(n_w + vec3<f32>(ripple_grad.x, 0.0, ripple_grad.y) * (0.42 * (0.45 + 0.55 * puddle_f)));
                    let ndotv = max(dot(n_wet, view_dir), 0.0);
                    let fresnel = 0.03 + 0.97 * pow(1.0 - ndotv, 4.0);

                    let refl = reflect(-view_dir, n_wet);
                    let sky_t = clamp(refl.y * 1.5, 0.0, 1.0);
                    let twilight_sheen = mix(
                        vec3<f32>(0.07, 0.11, 0.19),
                        vec3<f32>(0.22, 0.32, 0.48),
                        sky_t,
                    );

                    // Subtle warm scene-radiance reflection lift so warm lanterns glint on ripples.
                    let local_luma = max(color.r, max(color.g, color.b));
                    let warm_glint = mix(
                        vec3<f32>(0.36, 0.48, 0.66),
                        vec3<f32>(0.95, 0.74, 0.48),
                        clamp(local_luma * 0.75, 0.0, 0.85),
                    );
                    let slope_glint = length(ripple_grad) * (0.18 + 0.48 * fresnel);
                    let ring_spec = (ripple_crest * 0.34 + slope_glint) * warm_glint;
                    let sheen = twilight_sheen * fresnel * (0.38 + 0.62 * puddle_f);

                    color = color + (sheen + ring_spec) * wet_mask;
                }
            }
        }
    }

    // 2. Multi-layer depth-aware parallax rain streaks with wind slant & foreground occlusion.
    if streak_opacity > 1e-4 && intensity > 1e-4 {
        let far_world = reconstruct_world(px, 0.99);
        let ray_dir = normalize(far_world - cam_pos);
        let cam_right = u.camera_right_near.xyz;
        let cam_up = u.camera_up_far.xyz;
        let cam_fwd = u.camera_fwd_aspect.xyz;

        let rx = dot(ray_dir, cam_right);
        let ry = dot(ray_dir, cam_up);
        let rz = max(dot(ray_dir, cam_fwd), 0.18);
        let plane_dir = vec2<f32>(rx / rz, ry / rz);
        let cam_proj = vec2<f32>(dot(cam_pos, cam_right), dot(cam_pos, cam_up));

        // 3 depth-stratified layers (near, mid, far) occluded by scene_dist.
        let d0 = 3.2;
        let occ0 = smoothstep(d0 - 0.65, d0 + 0.65, scene_dist);
        let s0 = select(
            0.0,
            rain_streak_layer(plane_dir * d0 + cam_proj, time, wind_slant, 6.2, 0.72, 12.4, 0.032, intensity * 0.68, 1.0),
            occ0 > 1e-3,
        ) * occ0 * 0.42;

        let d1 = 7.4;
        let occ1 = smoothstep(d1 - 0.95, d1 + 0.95, scene_dist);
        let s1 = select(
            0.0,
            rain_streak_layer(plane_dir * d1 + cam_proj, time, wind_slant, 4.6, 0.54, 10.0, 0.044, intensity * 0.85, 2.0),
            occ1 > 1e-3,
        ) * occ1 * 0.34;

        let d2 = 14.2;
        let occ2 = smoothstep(d2 - 1.4, d2 + 1.4, scene_dist);
        let s2 = select(
            0.0,
            rain_streak_layer(plane_dir * d2 + cam_proj, time, wind_slant, 3.2, 0.38, 8.0, 0.056, intensity, 3.0),
            occ2 > 1e-3,
        ) * occ2 * 0.24;

        let streak_sum = (s0 + s1 + s2) * streak_opacity;
        if streak_sum > 1e-5 {
            // Soft atmospheric lighting: cool moonlit mist + subtle warm local scene light pickup.
            let scene_glow = min(max(base_rgba.rgb, vec3<f32>(0.0)), vec3<f32>(2.4));
            let streak_color = vec3<f32>(0.42, 0.54, 0.72) + scene_glow * 0.38;
            color = color + streak_color * streak_sum;
        }
    }

    return vec4<f32>(max(color, vec3<f32>(0.0)), base_rgba.a);
}
"#;
