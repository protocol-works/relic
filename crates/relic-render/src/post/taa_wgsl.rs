//! WGSL for [`super::taa`]: the velocity prepass and the history resolve.
//!
//! The resolve reads every texture with `textureLoad` or `textureSampleLevel`, so it needs no
//! derivatives and stays valid under WebGPU's uniformity rules.

/// Instanced velocity prepass: rasterized with the jittered matrix so its depth matches the
/// scene's, and measures motion between the unjittered current and previous matrices.
pub(super) const TAA_VELOCITY_WGSL: &str = r#"
struct VelocityCamera {
    jittered_view_proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> cam: VelocityCamera;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(3) inst_pos: vec4<f32>,
    @location(4) inst_scale: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
    @location(6) prev_pos: vec4<f32>,
    @location(7) prev_scale: vec4<f32>,
    @location(8) prev_rot: vec4<f32>,
};

struct VertOut {
    @builtin(position) position: vec4<f32>,
    @location(0) cur_clip: vec4<f32>,
    @location(1) prev_clip: vec4<f32>,
};

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

@vertex
fn vs_velocity(v: VertIn) -> VertOut {
    let world = v.inst_pos.xyz + quat_rotate(v.inst_rot, v.pos * v.inst_scale.xyz);
    let prev_world = v.prev_pos.xyz + quat_rotate(v.prev_rot, v.pos * v.prev_scale.xyz);
    var out: VertOut;
    out.position = cam.jittered_view_proj * vec4<f32>(world, 1.0);
    out.cur_clip = cam.view_proj * vec4<f32>(world, 1.0);
    out.prev_clip = cam.prev_view_proj * vec4<f32>(prev_world, 1.0);
    return out;
}

@fragment
fn fs_velocity(in: VertOut) -> @location(0) vec4<f32> {
    let cur = in.cur_clip.xy / max(in.cur_clip.w, 1e-6);
    // A point behind the previous camera gets a huge motion, which sends its history lookup
    // off screen so the resolve takes the current frame.
    let prev = in.prev_clip.xy / max(in.prev_clip.w, 1e-6);
    let motion_uv = (cur - prev) * vec2<f32>(0.5, -0.5);
    return vec4<f32>(motion_uv, 0.0, 1.0);
}
"#;

/// History resolve: reprojects the history by velocity, clips it to the current 3×3
/// neighbourhood in YCoCg, and blends with luminance-weighted HDR weights; and the present pass
/// of a fading restart. Expects the shared
/// fullscreen vertex stage and the scene `load_depth` declaration at binding `1`.
pub(super) const TAA_RESOLVE_WGSL: &str = r#"
struct TaaUniforms {
    reproject: mat4x4<f32>,
    viewport: vec4<f32>,
    /// `[still weight, motion weight, object motion, reset]`.
    params: vec4<f32>,
    /// `[clip box size in standard deviations, clip to neighbourhood bounds, firefly
    /// suppression, share of the history in the presented image]`.
    clip: vec4<f32>,
    /// `[width, height, 1 / width, 1 / height]` of the output (`viewport` unless upscaling).
    output: vec4<f32>,
    /// Upscaling: `[jitter (input pixels, +Y down), kernel weight a frame adds on average,
    /// history weight kept at rest]`.
    upscale: vec4<f32>,
    /// `[read the reactive mask, read last frame's reactive mask, something moved or changed
    /// this frame, camera reprojection active]`.
    flags: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: TaaUniforms;
@group(0) @binding(2) var color_tex: texture_2d<f32>;
@group(0) @binding(3) var history_tex: texture_2d<f32>;
@group(0) @binding(4) var lin_sampler: sampler;
@group(0) @binding(5) var velocity_tex: texture_2d<f32>;
@group(0) @binding(6) var motion_depth_tex: texture_depth_2d;
@group(0) @binding(7) var backdrop_tex: texture_2d<f32>;
@group(0) @binding(8) var reactive_tex: texture_2d<f32>;
@group(0) @binding(9) var reactive_prev_tex: texture_2d<f32>;
// Depth may not be read through a filtering sampler: browsers refuse the pipeline.
@group(0) @binding(10) var depth_sampler: sampler;

fn clamp_px(px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(px, vec2<i32>(0), max_px);
}

fn rgb_to_ycocg(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        0.25 * c.r + 0.5 * c.g + 0.25 * c.b,
        0.5 * c.r - 0.5 * c.b,
        -0.25 * c.r + 0.5 * c.g - 0.25 * c.b,
    );
}

fn ycocg_to_rgb(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

/// Bicubic Catmull-Rom fetch of `tex` (`size` = `[width, height, 1 / width, 1 / height]`)
/// from five bilinear taps, which keeps the history sharp under sub-pixel reprojection.
fn catmull_rom(tex: texture_2d<f32>, uv: vec2<f32>, size: vec4<f32>) -> vec4<f32> {
    let sample_pos = uv * size.xy;
    let center = floor(sample_pos - vec2<f32>(0.5)) + vec2<f32>(0.5);
    let f = sample_pos - center;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2;
    let uv0 = (center - vec2<f32>(1.0)) * size.zw;
    let uv3 = (center + vec2<f32>(2.0)) * size.zw;
    let uv12 = (center + w2 / w12) * size.zw;
    var sum = textureSampleLevel(tex, lin_sampler, vec2<f32>(uv12.x, uv0.y), 0.0) * (w12.x * w0.y);
    sum += textureSampleLevel(tex, lin_sampler, vec2<f32>(uv0.x, uv12.y), 0.0) * (w0.x * w12.y);
    sum += textureSampleLevel(tex, lin_sampler, uv12, 0.0) * (w12.x * w12.y);
    sum += textureSampleLevel(tex, lin_sampler, vec2<f32>(uv3.x, uv12.y), 0.0) * (w3.x * w12.y);
    sum += textureSampleLevel(tex, lin_sampler, vec2<f32>(uv12.x, uv3.y), 0.0) * (w12.x * w3.y);
    let weight = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return max(sum / max(weight, 1e-4), vec4<f32>(0.0));
}

/// Samples `history_tex` at `history_uv`, skipping all 5 bilinear Catmull-Rom taps when `fresh`
/// and using a single exact `textureLoad` whenever sub-pixel motion is zero (`f == 0`).
fn sample_history(
    out_px: vec2<i32>,
    history_uv: vec2<f32>,
    out_size: vec4<f32>,
    motion: vec2<f32>,
    fresh: bool,
) -> vec4<f32> {
    if fresh {
        return vec4<f32>(0.0);
    }
    if all(abs(motion * out_size.xy) < vec2<f32>(1e-3)) {
        return max(textureLoad(history_tex, out_px, 0), vec4<f32>(0.0));
    }
    return catmull_rom(history_tex, history_uv, out_size);
}

/// Resolves screen-space UV motion around `center_px` over the `3×3` neighbourhood.
/// Skips `4×` MSAA scene depth reads on static tiles when the camera is stationary and skips
/// `motion_depth_tex` / `velocity_tex` reads when no instanced meshes moved.
fn check_closest_depth(q: vec2<i32>, best_d: ptr<function, f32>, best_px: ptr<function, vec2<i32>>) {
    let d = load_depth(q);
    if d < *best_d {
        *best_d = d;
        *best_px = q;
    }
}

fn check_stamped_depth(
    q: vec2<i32>,
    md: f32,
    best_d: ptr<function, f32>,
    best_px: ptr<function, vec2<i32>>,
    best_md: ptr<function, f32>,
) {
    let d = load_depth(q);
    if d < *best_d {
        *best_d = d;
        *best_px = q;
        *best_md = md;
    }
}

fn resolve_motion(
    bx: i32,
    by: i32,
    x0: i32,
    x1: i32,
    x2: i32,
    y0: i32,
    y1: i32,
    y2: i32,
) -> vec2<f32> {
    let cam_reprojects = u.flags.w > 0.5;
    let has_stamped = u.params.z > 0.5;
    if !cam_reprojects && !has_stamped {
        return vec2<f32>(0.0);
    }

    let p00 = vec2<i32>(x0, y0);
    let p10 = vec2<i32>(x1, y0);
    let p20 = vec2<i32>(x2, y0);
    let p01 = vec2<i32>(x0, y1);
    let p11 = vec2<i32>(x1, y1);
    let p21 = vec2<i32>(x2, y1);
    let p02 = vec2<i32>(x0, y2);
    let p12 = vec2<i32>(x1, y2);
    let p22 = vec2<i32>(x2, y2);

    if !cam_reprojects {
        let uv_tl = vec2<f32>(f32(bx), f32(by)) * u.viewport.zw;
        let uv_br = vec2<f32>(f32(bx + 1), f32(by + 1)) * u.viewport.zw;
        let g_tl = textureGather(motion_depth_tex, depth_sampler, uv_tl);
        let g_tr = textureGather(motion_depth_tex, depth_sampler, vec2<f32>(uv_br.x, uv_tl.y));
        let g_bl = textureGather(motion_depth_tex, depth_sampler, vec2<f32>(uv_tl.x, uv_br.y));
        let g_br = textureGather(motion_depth_tex, depth_sampler, uv_br);
        let min4 = min(min(g_tl, g_tr), min(g_bl, g_br));
        if min(min(min4.x, min4.y), min(min4.z, min4.w)) >= 1.0 {
            return vec2<f32>(0.0);
        }
        let m00 = g_tl.w;
        let m10 = g_tl.z;
        let m20 = g_tr.z;
        let m01 = g_tl.x;
        let m11 = g_tl.y;
        let m21 = g_tr.y;
        let m02 = g_bl.x;
        let m12 = g_bl.y;
        let m22 = g_br.y;
        var closest_depth = load_depth(p11);
        var closest_px = p11;
        var closest_md = m11;
        check_stamped_depth(p00, m00, &closest_depth, &closest_px, &closest_md);
        check_stamped_depth(p10, m10, &closest_depth, &closest_px, &closest_md);
        check_stamped_depth(p20, m20, &closest_depth, &closest_px, &closest_md);
        check_stamped_depth(p01, m01, &closest_depth, &closest_px, &closest_md);
        check_stamped_depth(p21, m21, &closest_depth, &closest_px, &closest_md);
        check_stamped_depth(p02, m02, &closest_depth, &closest_px, &closest_md);
        check_stamped_depth(p12, m12, &closest_depth, &closest_px, &closest_md);
        check_stamped_depth(p22, m22, &closest_depth, &closest_px, &closest_md);
        if closest_md < 1.0
            && abs(closest_md - closest_depth) <= 0.02 * max(1.0 - closest_depth, 1e-4) + 1e-6
        {
            return textureLoad(velocity_tex, closest_px, 0).xy;
        }
        return vec2<f32>(0.0);
    }

    var closest_depth = load_depth(p00);
    var closest_px = p00;
    check_closest_depth(p10, &closest_depth, &closest_px);
    check_closest_depth(p20, &closest_depth, &closest_px);
    check_closest_depth(p01, &closest_depth, &closest_px);
    check_closest_depth(p11, &closest_depth, &closest_px);
    check_closest_depth(p21, &closest_depth, &closest_px);
    check_closest_depth(p02, &closest_depth, &closest_px);
    check_closest_depth(p12, &closest_depth, &closest_px);
    check_closest_depth(p22, &closest_depth, &closest_px);

    let closest_uv = (vec2<f32>(closest_px) + vec2<f32>(0.5)) * u.viewport.zw;
    let ndc = vec2<f32>(closest_uv.x * 2.0 - 1.0, 1.0 - closest_uv.y * 2.0);
    let h = u.reproject * vec4<f32>(ndc, closest_depth, 1.0);
    let history_ndc = h.xy / max(h.w, 1e-6);
    let history_closest = vec2<f32>(history_ndc.x * 0.5 + 0.5, 0.5 - history_ndc.y * 0.5);
    var motion = select(vec2<f32>(4.0), closest_uv - history_closest, h.w > 1e-6);
    if has_stamped {
        let stamped_depth = textureLoad(motion_depth_tex, closest_px, 0);
        if stamped_depth < 1.0
            && abs(stamped_depth - closest_depth) <= 0.02 * max(1.0 - closest_depth, 1e-4) + 1e-6
        {
            motion = textureLoad(velocity_tex, closest_px, 0).xy;
        }
    }
    return motion;
}

fn accum_taa_tap(
    q: vec2<i32>,
    m1: ptr<function, vec3<f32>>,
    m2: ptr<function, vec3<f32>>,
    lo: ptr<function, vec3<f32>>,
    hi: ptr<function, vec3<f32>>,
    alpha_lo: ptr<function, f32>,
    alpha_hi: ptr<function, f32>,
) {
    let c = textureLoad(color_tex, q, 0);
    let y = rgb_to_ycocg(max(c.rgb, vec3<f32>(0.0)));
    *m1 = *m1 + y;
    *m2 = *m2 + y * y;
    *lo = min(*lo, y);
    *hi = max(*hi, y);
    *alpha_lo = min(*alpha_lo, c.a);
    *alpha_hi = max(*alpha_hi, c.a);
}
/// Pulls `history` toward the box centre until it lies inside `[lo, hi]`. The extent has a
/// floor: grey content has an all but empty chroma box, and half-float rounding of the history's
/// chroma must not collapse its luma onto the centre.
fn clip_to_box(lo: vec3<f32>, hi: vec3<f32>, history: vec3<f32>) -> vec3<f32> {
    let center = 0.5 * (hi + lo);
    let extent = max(0.5 * (hi - lo), vec3<f32>(1e-3 + 1e-2 * max(center.x, 0.0)));
    let offset = history - center;
    let units = abs(offset / extent);
    return center + offset / max(max(units.x, max(units.y, units.z)), 1.0);
}

@fragment
fn fs_taa(in: FsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.position.xy);
    if u.params.w > 0.5 {
        let c = textureLoad(color_tex, px, 0);
        return vec4<f32>(max(c.rgb, vec3<f32>(0.0)), c.a);
    }

    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    let x0 = max(px.x - 1, 0);
    let x1 = clamp(px.x, 0, max_px.x);
    let x2 = min(px.x + 1, max_px.x);
    let y0 = max(px.y - 1, 0);
    let y1 = clamp(px.y, 0, max_px.y);
    let y2 = min(px.y + 1, max_px.y);

    let motion = resolve_motion(px.x, px.y, x0, x1, x2, y0, y1, y2);
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
    let history_uv = uv - motion;
    let off_screen = any(history_uv < vec2<f32>(0.0)) || any(history_uv > vec2<f32>(1.0));
    if off_screen {
        let c = textureLoad(color_tex, px, 0);
        return vec4<f32>(max(c.rgb, vec3<f32>(0.0)), c.a);
    }

    // Fast motion takes more of the current frame; marked reactive pixels take the current frame.
    let motion_px = length(motion * u.viewport.xy);
    var weight = max(u.params.x, u.params.y * clamp(motion_px, 0.0, 1.0));
    if u.flags.x > 0.5 {
        weight = max(weight, textureLoad(reactive_tex, px, 0).r);
        if u.flags.y > 0.5 {
            weight = max(weight, textureLoad(reactive_prev_tex, px, 0).r);
        }
    }
    if weight >= 1.0 {
        let c = textureLoad(color_tex, px, 0);
        return vec4<f32>(max(c.rgb, vec3<f32>(0.0)), c.a);
    }

    // 3x3 colour neighbourhood: moments and bounds in YCoCg + alpha bounds.

    let current = textureLoad(color_tex, vec2<i32>(x1, y1), 0);
    let cur_rgb = max(current.rgb, vec3<f32>(0.0));
    let cur_y = rgb_to_ycocg(cur_rgb);
    var m1 = cur_y;
    var m2 = cur_y * cur_y;
    var lo = cur_y;
    var hi = cur_y;
    var alpha_lo = current.a;
    var alpha_hi = current.a;
    accum_taa_tap(vec2<i32>(x0, y0), &m1, &m2, &lo, &hi, &alpha_lo, &alpha_hi);
    accum_taa_tap(vec2<i32>(x1, y0), &m1, &m2, &lo, &hi, &alpha_lo, &alpha_hi);
    accum_taa_tap(vec2<i32>(x2, y0), &m1, &m2, &lo, &hi, &alpha_lo, &alpha_hi);
    accum_taa_tap(vec2<i32>(x0, y1), &m1, &m2, &lo, &hi, &alpha_lo, &alpha_hi);
    accum_taa_tap(vec2<i32>(x2, y1), &m1, &m2, &lo, &hi, &alpha_lo, &alpha_hi);
    accum_taa_tap(vec2<i32>(x0, y2), &m1, &m2, &lo, &hi, &alpha_lo, &alpha_hi);
    accum_taa_tap(vec2<i32>(x1, y2), &m1, &m2, &lo, &hi, &alpha_lo, &alpha_hi);
    accum_taa_tap(vec2<i32>(x2, y2), &m1, &m2, &lo, &hi, &alpha_lo, &alpha_hi);

    let history = sample_history(px, history_uv, u.viewport, motion, false);

    // Variance clipping: the moment box, kept inside the neighbourhood's bounds while anything
    // moves and wider while everything holds still.
    let mean = m1 * (1.0 / 9.0);
    let sigma = sqrt(max(m2 * (1.0 / 9.0) - mean * mean, vec3<f32>(0.0)));
    let bounded = u.clip.y > 0.5;
    let ext = u.clip.x * sigma;
    let box_lo = select(mean - ext, max(mean - ext, lo), bounded);
    let box_hi = select(mean + ext, min(mean + ext, hi), bounded);
    let clipped = clip_to_box(box_lo, box_hi, rgb_to_ycocg(history.rgb));
    let history_rgb = max(ycocg_to_rgb(clipped), vec3<f32>(0.0));
    let history_alpha = clamp(history.a, alpha_lo, alpha_hi);

    // While anything moves, a luminance-weighted blend above display white keeps a lone HDR
    // firefly from dominating; at rest the plain mean of the jittered samples is kept.
    let firefly = u.clip.z;
    let w_cur = weight / (1.0 + firefly * max(cur_y.x - 1.0, 0.0));
    let w_hist = (1.0 - weight) / (1.0 + firefly * max(clipped.x - 1.0, 0.0));
    let rgb = (cur_rgb * w_cur + history_rgb * w_hist) / max(w_cur + w_hist, 1e-6);
    return vec4<f32>(rgb, mix(history_alpha, current.a, weight));
}

/// During a fading restart: the image shown when the restart began, faded into the fresh
/// running average the resolve just wrote to the history.
@fragment
fn fs_taa_present(in: FsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.position.xy);
    return mix(textureLoad(backdrop_tex, px, 0), textureLoad(history_tex, px, 0), u.clip.w);
}
"#;

/// Temporal upscaling resolve, appended to [`TAA_RESOLVE_WGSL`]: the scene, its depth and the
/// velocity are at the input size (`u.viewport`), the history and the output at the output size
/// (`u.output`).
pub(super) const TAA_UPSCALE_WGSL: &str = r#"
/// Weight of a sample at squared radial distance `r2` output pixels² from an output pixel's centre:
/// `(1 - r²)²` within one output pixel, zero beyond.
fn upscale_kernel_r2(r2: f32) -> f32 {
    let t = max(1.0 - r2, 0.0);
    return t * t;
}

fn accum_upscale_tap(
    q: vec2<i32>,
    r2: f32,
    m1: ptr<function, vec3<f32>>,
    m2: ptr<function, vec3<f32>>,
    lo: ptr<function, vec3<f32>>,
    hi: ptr<function, vec3<f32>>,
    sum: ptr<function, vec3<f32>>,
    weight_sum: ptr<function, f32>,
) {
    let c = max(textureLoad(color_tex, q, 0).rgb, vec3<f32>(0.0));
    let y = rgb_to_ycocg(c);
    *m1 = *m1 + y;
    *m2 = *m2 + y * y;
    *lo = min(*lo, y);
    *hi = max(*hi, y);
    let w = upscale_kernel_r2(r2);
    *sum = *sum + c * w;
    *weight_sum = *weight_sum + w;
}

/// Unbounded accumulation path (still camera / `u.clip.y <= 0.5`): skips `textureLoad` for every
/// tap outside the radius-1 bump kernel (`r2 >= 1.0`), avoiding 7–8 redundant HDR fetches at 50%.
fn accum_upscale_tap_unbounded(
    q: vec2<i32>,
    r2: f32,
    sum: ptr<function, vec3<f32>>,
    weight_sum: ptr<function, f32>,
) {
    if r2 >= 1.0 {
        return;
    }
    let t = 1.0 - r2;
    let w = t * t;
    let c = max(textureLoad(color_tex, q, 0).rgb, vec3<f32>(0.0));
    *sum = *sum + c * w;
    *weight_sum = *weight_sum + w;
}

@fragment
fn fs_taa_upscale(in: FsOut) -> @location(0) vec4<f32> {
    let out_px = vec2<i32>(in.position.xy);
    let uv = in.position.xy * u.output.zw;
    let centre = uv * u.viewport.xy;
    let jitter = u.upscale.xy;
    let base = vec2<i32>(floor(centre + jitter));
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    let x0 = clamp(base.x - 1, 0, max_px.x);
    let x1 = clamp(base.x,     0, max_px.x);
    let x2 = clamp(base.x + 1, 0, max_px.x);
    let y0 = clamp(base.y - 1, 0, max_px.y);
    let y1 = clamp(base.y,     0, max_px.y);
    let y2 = clamp(base.y + 1, 0, max_px.y);
    let base_px = vec2<i32>(x1, y1);
    let output_per_input = u.output.xy * u.viewport.zw;

    let sample_origin = vec2<f32>(0.5) - jitter - centre;
    let ox0 = (f32(x0) + sample_origin.x) * output_per_input.x;
    let ox1 = (f32(x1) + sample_origin.x) * output_per_input.x;
    let ox2 = (f32(x2) + sample_origin.x) * output_per_input.x;
    let oy0 = (f32(y0) + sample_origin.y) * output_per_input.y;
    let oy1 = (f32(y1) + sample_origin.y) * output_per_input.y;
    let oy2 = (f32(y2) + sample_origin.y) * output_per_input.y;
    let dx0 = ox0 * ox0;
    let dx1 = ox1 * ox1;
    let dx2 = ox2 * ox2;
    let dy0 = oy0 * oy0;
    let dy1 = oy1 * oy1;
    let dy2 = oy2 * oy2;

    let bounded = u.clip.y > 0.5;
    let motion = resolve_motion(base.x, base.y, x0, x1, x2, y0, y1, y2);
    let history_uv = uv - motion;
    let off_screen = any(history_uv < vec2<f32>(0.0)) || any(history_uv > vec2<f32>(1.0));
    let fresh = off_screen || u.params.w > 0.5;
    let history = sample_history(out_px, history_uv, u.output, motion, fresh);
    let history_ycocg = rgb_to_ycocg(history.rgb);

    var sum = vec3<f32>(0.0);
    var weight_sum = 0.0;
    var clipped = history_ycocg;
    var clip_shift = 0.0;
    if bounded {
        // 3x3 input colour neighbourhood: unrolled in SSA registers (zero dynamic array spills).
        var m1 = vec3<f32>(0.0);
        var m2 = vec3<f32>(0.0);
        var lo = vec3<f32>(1e20);
        var hi = vec3<f32>(-1e20);
        accum_upscale_tap(vec2<i32>(x0, y0), dx0 + dy0, &m1, &m2, &lo, &hi, &sum, &weight_sum);
        accum_upscale_tap(vec2<i32>(x1, y0), dx1 + dy0, &m1, &m2, &lo, &hi, &sum, &weight_sum);
        accum_upscale_tap(vec2<i32>(x2, y0), dx2 + dy0, &m1, &m2, &lo, &hi, &sum, &weight_sum);
        accum_upscale_tap(vec2<i32>(x0, y1), dx0 + dy1, &m1, &m2, &lo, &hi, &sum, &weight_sum);
        accum_upscale_tap(vec2<i32>(x1, y1), dx1 + dy1, &m1, &m2, &lo, &hi, &sum, &weight_sum);
        accum_upscale_tap(vec2<i32>(x2, y1), dx2 + dy1, &m1, &m2, &lo, &hi, &sum, &weight_sum);
        accum_upscale_tap(vec2<i32>(x0, y2), dx0 + dy2, &m1, &m2, &lo, &hi, &sum, &weight_sum);
        accum_upscale_tap(vec2<i32>(x1, y2), dx1 + dy2, &m1, &m2, &lo, &hi, &sum, &weight_sum);
        accum_upscale_tap(vec2<i32>(x2, y2), dx2 + dy2, &m1, &m2, &lo, &hi, &sum, &weight_sum);

        let mean = m1 * (1.0 / 9.0);
        let sigma = sqrt(max(m2 * (1.0 / 9.0) - mean * mean, vec3<f32>(0.0)));
        let ext = u.clip.x * sigma;
        let box_lo = max(mean - ext, lo);
        let box_hi = min(mean + ext, hi);
        clipped = clip_to_box(box_lo, box_hi, history_ycocg);
        clip_shift = abs(clipped.x - history_ycocg.x) / max(box_hi.x - box_lo.x, 1e-4);
    } else {
        accum_upscale_tap_unbounded(vec2<i32>(x0, y0), dx0 + dy0, &sum, &weight_sum);
        accum_upscale_tap_unbounded(vec2<i32>(x1, y0), dx1 + dy0, &sum, &weight_sum);
        accum_upscale_tap_unbounded(vec2<i32>(x2, y0), dx2 + dy0, &sum, &weight_sum);
        accum_upscale_tap_unbounded(vec2<i32>(x0, y1), dx0 + dy1, &sum, &weight_sum);
        accum_upscale_tap_unbounded(vec2<i32>(x1, y1), dx1 + dy1, &sum, &weight_sum);
        accum_upscale_tap_unbounded(vec2<i32>(x2, y1), dx2 + dy1, &sum, &weight_sum);
        accum_upscale_tap_unbounded(vec2<i32>(x0, y2), dx0 + dy2, &sum, &weight_sum);
        accum_upscale_tap_unbounded(vec2<i32>(x1, y2), dx1 + dy2, &sum, &weight_sum);
        accum_upscale_tap_unbounded(vec2<i32>(x2, y2), dx2 + dy2, &sum, &weight_sum);
    }

    let per_frame = u.upscale.z;
    let motion_cap = per_frame * (1.0 / max(u.params.y, 1e-3) - 1.0);
    let motion_px = length(motion * u.output.xy);
    let cap = mix(u.upscale.w, min(motion_cap, u.upscale.w), clamp(motion_px, 0.0, 1.0));
    var prior = select(min(history.a, cap), 0.1 * per_frame, fresh);
    var marked = 0.0;
    if u.flags.x > 0.5 {
        marked = textureLoad(reactive_tex, base_px, 0).r;
        if u.flags.y > 0.5 {
            marked = max(marked, textureLoad(reactive_prev_tex, base_px, 0).r);
        }
        marked = clamp(marked, 0.0, 1.0);
        prior *= 1.0 - marked;
    }

    let rejected = select(max(clamp(2.0 * clip_shift, 0.0, 1.0), marked), 1.0, fresh);
    let unsettled = select(0.0, max(clamp(motion_px, 0.0, 1.0), rejected), u.flags.z > 0.5);
    let fill = unsettled * max(per_frame - weight_sum, 0.0);
    let weight_in = weight_sum + fill;

    // Only evaluate the 5-tap bicubic spatial fallback on disoccluded/reset pixels or unsettled
    // sub-pixel sample gaps where `fill > 0`.
    let clipped_rgb = max(ycocg_to_rgb(clipped), vec3<f32>(0.0));
    var prior_rgb = clipped_rgb;
    var current: vec3<f32>;
    if fresh || fill > 1e-6 || weight_in <= 1e-6 {
        let spatial = catmull_rom(color_tex, (centre + jitter) * u.viewport.zw, u.viewport).rgb;
        prior_rgb = select(clipped_rgb, spatial, fresh);
        current = select(spatial, (sum + spatial * fill) / max(weight_in, 1e-6), weight_in > 1e-6);
    } else {
        current = sum / weight_in;
    }

    let total = prior + weight_in;
    let share = select(1.0, weight_in / total, total > 1e-6);
    let firefly = u.clip.z;
    let w_cur = share / (1.0 + firefly * max(rgb_to_ycocg(current).x - 1.0, 0.0));
    let w_prior = (1.0 - share) / (1.0 + firefly * max(rgb_to_ycocg(prior_rgb).x - 1.0, 0.0));
    let rgb = (current * w_cur + prior_rgb * w_prior) / max(w_cur + w_prior, 1e-6);
    return vec4<f32>(rgb, prior + weight_in);
}
"#;
