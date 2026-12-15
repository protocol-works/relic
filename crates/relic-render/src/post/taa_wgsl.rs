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
    /// this frame, unused]`.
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
    let current = textureLoad(color_tex, px, 0);

    // 3x3 neighbourhood: colour moments and bounds in YCoCg, alpha bounds, and the closest depth
    // (its motion is used, so edges of moving objects carry their motion outward).
    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    var lo = vec3<f32>(1e20);
    var hi = vec3<f32>(-1e20);
    var alpha_lo = 1e20;
    var alpha_hi = -1e20;
    var closest_depth = 2.0;
    var closest_px = px;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let q = clamp_px(px + vec2<i32>(dx, dy));
            let c = textureLoad(color_tex, q, 0);
            let y = rgb_to_ycocg(max(c.rgb, vec3<f32>(0.0)));
            m1 += y;
            m2 += y * y;
            lo = min(lo, y);
            hi = max(hi, y);
            alpha_lo = min(alpha_lo, c.a);
            alpha_hi = max(alpha_hi, c.a);
            let d = load_depth(q);
            let closer = d < closest_depth;
            closest_depth = select(closest_depth, d, closer);
            closest_px = select(closest_px, q, closer);
        }
    }

    // Camera motion from depth, unless an object's own motion was stamped at that depth.
    let inv_size = u.viewport.zw;
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * inv_size;
    let closest_uv = (vec2<f32>(closest_px) + vec2<f32>(0.5)) * inv_size;
    let ndc = vec2<f32>(closest_uv.x * 2.0 - 1.0, 1.0 - closest_uv.y * 2.0);
    let h = u.reproject * vec4<f32>(ndc, closest_depth, 1.0);
    let history_ndc = h.xy / max(h.w, 1e-6);
    let history_closest = vec2<f32>(history_ndc.x * 0.5 + 0.5, 0.5 - history_ndc.y * 0.5);
    var motion = select(vec2<f32>(4.0), closest_uv - history_closest, h.w > 1e-6);
    let stamped_depth = textureLoad(motion_depth_tex, closest_px, 0);
    let stamped = u.params.z > 0.5 && stamped_depth < 1.0
        && abs(stamped_depth - closest_depth) <= 0.02 * max(1.0 - closest_depth, 1e-4) + 1e-6;
    motion = select(motion, textureLoad(velocity_tex, closest_px, 0).xy, stamped);

    let history_uv = uv - motion;
    let history = catmull_rom(history_tex, history_uv, u.viewport);
    let off_screen = any(history_uv < vec2<f32>(0.0)) || any(history_uv > vec2<f32>(1.0));

    // Variance clipping: the moment box, kept inside the neighbourhood's bounds while anything
    // moves and wider while everything holds still.
    let mean = m1 / 9.0;
    let sigma = sqrt(max(m2 / 9.0 - mean * mean, vec3<f32>(0.0)));
    let bounded = u.clip.y > 0.5;
    let box_lo = select(mean - u.clip.x * sigma, max(mean - u.clip.x * sigma, lo), bounded);
    let box_hi = select(mean + u.clip.x * sigma, min(mean + u.clip.x * sigma, hi), bounded);
    let clipped = clip_to_box(box_lo, box_hi, rgb_to_ycocg(history.rgb));
    let history_rgb = max(ycocg_to_rgb(clipped), vec3<f32>(0.0));
    let history_alpha = clamp(history.a, alpha_lo, alpha_hi);

    // Fast motion takes more of the current frame; disocclusions and resets take all of it.
    let motion_px = length(motion * u.viewport.xy);
    var weight = max(u.params.x, u.params.y * clamp(motion_px, 0.0, 1.0));
    weight = select(weight, 1.0, off_screen || u.params.w > 0.5);
    // Custom draws that marked this pixel (particles, cloth) have no motion vectors: take them
    // as drawn this frame, and where they were last frame take what is there now, rather than
    // blend in their old positions.
    if u.flags.x > 0.5 {
        weight = max(weight, textureLoad(reactive_tex, px, 0).r);
        if u.flags.y > 0.5 {
            weight = max(weight, textureLoad(reactive_prev_tex, px, 0).r);
        }
    }

    // While anything moves, a luminance-weighted blend above display white keeps a lone HDR
    // firefly from dominating; at rest the plain mean of the jittered samples is kept.
    let cur_rgb = max(current.rgb, vec3<f32>(0.0));
    let firefly = u.clip.z;
    let w_cur = weight / (1.0 + firefly * max(rgb_to_ycocg(cur_rgb).x - 1.0, 0.0));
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
///
/// Each output pixel gathers the 3×3 input pixels around it. Every input pixel is one sample
/// of the scene at a known position (its centre shifted back by this frame's jitter), weighted
/// by a smooth bump of radius one output pixel around the output pixel's centre; the history
/// keeps the running weighted mean in `.rgb` and the summed weight in `.a`. Over a pass of the
/// jitter sequence every output pixel is covered, so the mean converges to the scene filtered by
/// the bump at the output resolution. Where a frame lands no sample near an output pixel, the
/// pixel keeps its (reprojected, clipped) history. The history weight is capped at a full
/// pass's worth while still, and at `1 / motion weight - 1` frames' worth while moving, so a
/// frame enters at the same rate as without upscaling. Without history (a reset, or a
/// reprojection off screen) the pixel starts from a Catmull-Rom upsample of this frame with a
/// small weight, which the samples then replace. While anything moves or changes, a pixel that
/// moves or whose history the clip discarded makes this frame's weight up to the average with
/// that upsample, so pixels that a frame's samples miss still follow the frame and a moving edge
/// does not step on the input grid; at rest the samples alone accumulate.
///
/// Reads with `textureLoad` and `textureSampleLevel` only, like the resolve.
pub(super) const TAA_UPSCALE_WGSL: &str = r#"
/// Weight of a sample `offset` output pixels from an output pixel's centre: `(1 - r²)²` within
/// one output pixel, zero beyond.
fn upscale_kernel(offset: vec2<f32>) -> f32 {
    let t = max(1.0 - dot(offset, offset), 0.0);
    return t * t;
}

@fragment
fn fs_taa_upscale(in: FsOut) -> @location(0) vec4<f32> {
    let uv = in.position.xy * u.output.zw;
    // The output pixel's centre in input pixels where the scene is unjittered, and the input
    // pixel that shows that point this frame.
    let centre = uv * u.viewport.xy;
    let jitter = u.upscale.xy;
    let base = vec2<i32>(floor(centre + jitter));
    let base_px = clamp_px(base);
    let output_per_input = u.output.xy * u.viewport.zw;

    // 3x3 input neighbourhood: colour moments and bounds in YCoCg, the closest depth, and the
    // kernel-weighted samples.
    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    var lo = vec3<f32>(1e20);
    var hi = vec3<f32>(-1e20);
    var closest_depth = 2.0;
    var closest_px = base;
    var sum = vec3<f32>(0.0);
    var weight_sum = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let q = clamp_px(base + vec2<i32>(dx, dy));
            let c = max(textureLoad(color_tex, q, 0).rgb, vec3<f32>(0.0));
            let y = rgb_to_ycocg(c);
            m1 += y;
            m2 += y * y;
            lo = min(lo, y);
            hi = max(hi, y);
            let d = load_depth(q);
            let closer = d < closest_depth;
            closest_depth = select(closest_depth, d, closer);
            closest_px = select(closest_px, q, closer);
            // Where this sample saw the scene, relative to the output pixel's centre.
            let offset = (vec2<f32>(q) + vec2<f32>(0.5) - jitter - centre) * output_per_input;
            let w = upscale_kernel(offset);
            sum += c * w;
            weight_sum += w;
        }
    }

    // Camera motion from depth, unless an object's own motion was stamped at that depth.
    let closest_uv = (vec2<f32>(closest_px) + vec2<f32>(0.5)) * u.viewport.zw;
    let ndc = vec2<f32>(closest_uv.x * 2.0 - 1.0, 1.0 - closest_uv.y * 2.0);
    let h = u.reproject * vec4<f32>(ndc, closest_depth, 1.0);
    let history_ndc = h.xy / max(h.w, 1e-6);
    let history_closest = vec2<f32>(history_ndc.x * 0.5 + 0.5, 0.5 - history_ndc.y * 0.5);
    var motion = select(vec2<f32>(4.0), closest_uv - history_closest, h.w > 1e-6);
    let stamped_depth = textureLoad(motion_depth_tex, closest_px, 0);
    let stamped = u.params.z > 0.5 && stamped_depth < 1.0
        && abs(stamped_depth - closest_depth) <= 0.02 * max(1.0 - closest_depth, 1e-4) + 1e-6;
    motion = select(motion, textureLoad(velocity_tex, closest_px, 0).xy, stamped);

    let history_uv = uv - motion;
    let history = catmull_rom(history_tex, history_uv, u.output);
    let spatial = catmull_rom(color_tex, (centre + jitter) * u.viewport.zw, u.viewport).rgb;
    let off_screen = any(history_uv < vec2<f32>(0.0)) || any(history_uv > vec2<f32>(1.0));
    let fresh = off_screen || u.params.w > 0.5;

    // Variance clipping against the input neighbourhood while anything moves or changes (the
    // bounded clip, see `clip_params`). At rest the history is clipped not at all: nothing in
    // it is stale, and detail thinner than an input pixel is missing from the neighbourhood in
    // many of the frames, which even a wide box would erase.
    let mean = m1 / 9.0;
    let sigma = sqrt(max(m2 / 9.0 - mean * mean, vec3<f32>(0.0)));
    let bounded = u.clip.y > 0.5;
    let box_lo = max(mean - u.clip.x * sigma, lo);
    let box_hi = min(mean + u.clip.x * sigma, hi);
    let history_ycocg = rgb_to_ycocg(history.rgb);
    let clipped = select(history_ycocg, clip_to_box(box_lo, box_hi, history_ycocg), bounded);

    // The weight the history keeps: capped at a pass's worth at rest and at the motion
    // feedback's worth once the pixel moves a full output pixel.
    let per_frame = u.upscale.z;
    let motion_cap = per_frame * (1.0 / max(u.params.y, 1e-3) - 1.0);
    let motion_px = length(motion * u.output.xy);
    let cap = mix(u.upscale.w, min(motion_cap, u.upscale.w), clamp(motion_px, 0.0, 1.0));
    var prior = select(min(history.a, cap), 0.1 * per_frame, fresh);
    // Custom draws that marked the input pixel showing this output pixel (particles, cloth)
    // have no motion vectors: as in `fs_taa`, take them as drawn this frame, and where they
    // were last frame take what is there now. The masks are at the input size.
    var marked = 0.0;
    if u.flags.x > 0.5 {
        marked = textureLoad(reactive_tex, base_px, 0).r;
        if u.flags.y > 0.5 {
            marked = max(marked, textureLoad(reactive_prev_tex, base_px, 0).r);
        }
        marked = clamp(marked, 0.0, 1.0);
        prior *= 1.0 - marked;
    }
    let prior_rgb = select(max(ycocg_to_rgb(clipped), vec3<f32>(0.0)), spatial, fresh);

    // While anything moves or changes, how unsettled the pixel is: its own motion in output
    // pixels, or the share of its history the clip or the reactive mask discarded (a clip that
    // moved the history's luma by half the box or more, or no history at all, counts as all
    // of it).
    let clip_shift = abs(clipped.x - history_ycocg.x) / max(box_hi.x - box_lo.x, 1e-4);
    let rejected = select(max(clamp(2.0 * clip_shift, 0.0, 1.0), marked), 1.0, fresh);
    let unsettled = select(0.0, max(clamp(motion_px, 0.0, 1.0), rejected), u.flags.z > 0.5);
    // This frame's samples weigh little where none lands near the pixel's centre, and their
    // mean then stands for the nearest input pixel. At rest that averages out over the pass;
    // in motion the history keeps only a few frames' worth, so pixels that happened to get a
    // sample jump to it while their neighbours keep the history, and an edge steps on the
    // input grid. Where the pixel is unsettled, the Catmull-Rom upsample of this frame makes
    // the frame's weight up to what a frame adds on average, so every pixel takes about the
    // same share of the frame and the samples' gaps are filled smoothly.
    let fill = unsettled * max(per_frame - weight_sum, 0.0);
    let weight_in = weight_sum + fill;
    let current = select(spatial, (sum + spatial * fill) / max(weight_in, 1e-6), weight_in > 1e-6);

    // While anything moves, the same luminance weighting against fireflies as `fs_taa`.
    // With neither a sample near this pixel nor any history to keep (a marked pixel), it shows
    // the current frame's upsample.
    let total = prior + weight_in;
    let share = select(1.0, weight_in / total, total > 1e-6);
    let firefly = u.clip.z;
    let w_cur = share / (1.0 + firefly * max(rgb_to_ycocg(current).x - 1.0, 0.0));
    let w_prior = (1.0 - share) / (1.0 + firefly * max(rgb_to_ycocg(prior_rgb).x - 1.0, 0.0));
    let rgb = (current * w_cur + prior_rgb * w_prior) / max(w_cur + w_prior, 1e-6);
    return vec4<f32>(rgb, prior + weight_in);
}
"#;
