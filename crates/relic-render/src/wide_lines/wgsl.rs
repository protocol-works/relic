//! WGSL of the wide line pass: screen-space capsules, plain or glowing like a tube.

pub(super) const WIDE_LINE_WGSL: &str = r#"
struct WideLineUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    viewport: vec4<f32>,
    fog_color: vec4<f32>,
    fog_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: WideLineUniforms;

struct SegIn {
    @location(0) start_width: vec4<f32>,
    @location(1) end_emissive: vec4<f32>,
    @location(2) color_start: vec4<f32>,
    @location(3) color_end: vec4<f32>,
    @location(4) glow: vec4<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_px: vec2<f32>,
    @location(1) radius_a_b: vec2<f32>,
    @location(2) seg_len_emissive: vec2<f32>,
    // Both divided by the depth at the vertex, which comes along as its inverse.
    @location(3) color: vec4<f32>,
    @location(4) world_pos: vec3<f32>,
    @location(5) inv_w: f32,
    @location(6) @interpolate(flat) glow: vec3<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, seg: SegIn) -> VertOut {
    var out: VertOut;
    var a_world = seg.start_width.xyz;
    var b_world = seg.end_emissive.xyz;
    var col_a = seg.color_start;
    var col_b = seg.color_end;
    var clip_a = u.view_proj * vec4<f32>(a_world, 1.0);
    var clip_b = u.view_proj * vec4<f32>(b_world, 1.0);

    // Clip segments at the near plane (`w` is the depth from the eye), so that lines extending behind
    // the eye do not invert and nothing is laid out over the millions of pixels right before it.
    let eps = max(u.fog_params.w, 0.001);
    if (clip_a.w < eps) && (clip_b.w < eps) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.local_px = vec2<f32>(0.0, 0.0);
        out.radius_a_b = vec2<f32>(0.5, 0.5);
        out.seg_len_emissive = vec2<f32>(0.0, 0.0);
        out.color = vec4<f32>(0.0);
        out.world_pos = vec3<f32>(0.0);
        out.inv_w = 1.0;
        out.glow = vec3<f32>(0.0);
        return out;
    }
    if clip_a.w < eps {
        let t = (eps - clip_a.w) / max(clip_b.w - clip_a.w, 1e-6);
        clip_a = mix(clip_a, clip_b, t);
        a_world = mix(a_world, b_world, t);
        col_a = mix(col_a, col_b, t);
    } else if clip_b.w < eps {
        let t = (eps - clip_b.w) / max(clip_a.w - clip_b.w, 1e-6);
        clip_b = mix(clip_b, clip_a, t);
        b_world = mix(b_world, a_world, t);
        col_b = mix(col_b, col_a, t);
    }

    let ndc_a = clip_a.xyz / clip_a.w;
    let ndc_b = clip_b.xyz / clip_b.w;
    let px_a = vec2<f32>(
        (ndc_a.x * 0.5 + 0.5) * u.viewport.x,
        (0.5 - ndc_a.y * 0.5) * u.viewport.y,
    );
    let px_b = vec2<f32>(
        (ndc_b.x * 0.5 + 0.5) * u.viewport.x,
        (0.5 - ndc_b.y * 0.5) * u.viewport.y,
    );
    let delta = px_b - px_a;
    let seg_len = length(delta);
    let dir = select(vec2<f32>(1.0, 0.0), delta / seg_len, seg_len > 1e-4);
    let perp = vec2<f32>(-dir.y, dir.x);

    let raw_w = seg.start_width.w;
    var r_a: f32;
    var r_b: f32;
    if raw_w >= 0.0 {
        r_a = max(0.5 * raw_w, 0.25);
        r_b = r_a;
    } else {
        let ww = -raw_w;
        r_a = max(0.5 * ww * u.fog_params.z / max(clip_a.w, 1e-4), 0.25);
        r_b = max(0.5 * ww * u.fog_params.z / max(clip_b.w, 1e-4), 0.25);
    }

    let aa = 1.5;
    // A halo reaches so many widths from the middle, which is twice as many radii.
    let glows = seg.glow.x > 0.0;
    let widest = select(max(r_a, r_b), max(max(r_a, r_b), 0.7) * 2.0 * seg.glow.x, glows);
    let pad = widest + aa;

    // 2 triangles (6 vertices): (0, 1, 2), (2, 1, 3) across (start/end, -/+ perp).
    var is_end = false;
    var v_sign = -1.0;
    if vid == 1u {
        is_end = false;
        v_sign = 1.0;
    } else if vid == 2u {
        is_end = true;
        v_sign = -1.0;
    } else if vid == 3u {
        is_end = true;
        v_sign = -1.0;
    } else if vid == 4u {
        is_end = false;
        v_sign = 1.0;
    } else if vid == 5u {
        is_end = true;
        v_sign = 1.0;
    }

    let along = select(-pad, seg_len + pad, is_end);
    let side = v_sign * pad;
    let pos_px = px_a + dir * along + perp * side;

    let out_ndc_x = (pos_px.x * u.viewport.z) * 2.0 - 1.0;
    let out_ndc_y = 1.0 - (pos_px.y * u.viewport.w) * 2.0;

    let t = clamp(select(0.0, along / seg_len, seg_len > 1e-4), 0.0, 1.0);
    let ndc_z = mix(ndc_a.z, ndc_b.z, t) * 0.99998;
    // The distances in pixels below run evenly over the screen, so the quad is laid flat on it (w = 1)
    // and nothing is bent by perspective; color and world position, which are, carry their own depth.
    let inv_a = 1.0 / clip_a.w;
    let inv_b = 1.0 / clip_b.w;

    out.clip_pos = vec4<f32>(out_ndc_x, out_ndc_y, ndc_z, 1.0);
    out.local_px = vec2<f32>(along, side);
    out.radius_a_b = vec2<f32>(r_a, r_b);
    out.seg_len_emissive = vec2<f32>(seg_len, max(seg.end_emissive.w, 0.0));
    out.color = mix(col_a * inv_a, col_b * inv_b, t);
    out.world_pos = mix(a_world * inv_a, b_world * inv_b, t);
    out.inv_w = mix(inv_a, inv_b, t);
    out.glow = seg.glow.xyz;
    return out;
}

// The light of a segment at `d` from its axis, falling with the fourth and the second power of the
// distance to each of its points: what one of its ends, `t` along the axis from here, adds to the
// integral, as a share of an endless line. Neighbors add up to one line without a seam.
fn sharp_end(t: f32, d2: f32) -> f32 {
    let far = d2 + t * t;
    return t * (3.0 * d2 + 2.0 * t * t) / (4.0 * far * sqrt(far));
}

fn wide_end(t: f32, d2: f32) -> f32 {
    return 0.5 * t / sqrt(d2 + t * t);
}

// The core's light in `x`, the halo's in `y`, and in `z` how near the middle this is, which is the same
// for all pieces of a line and so leaves their sum alone.
fn tube_light(at: vec2<f32>, seg_len: f32, dist: f32, radius: f32, reach: f32) -> vec3<f32> {
    // What is thinner than a pixel stays as wide as one and gets dimmer instead.
    let r = max(radius, 0.7);
    let dim = min(radius / 0.7, 1.0);
    let y2 = at.y * at.y;
    let core = y2 + 1.5 * r * r;
    let ends = sharp_end(at.x, core) + sharp_end(seg_len - at.x, core);
    let peak = 1.5 * r * r / core;
    let edge = 2.0 * reach * r;
    let near = 0.03 * edge * edge;
    let halo = y2 + near;
    let wide = wide_end(at.x, halo) + wide_end(seg_len - at.x, halo);
    let fades = 1.0 - clamp(dist * dist / (edge * edge), 0.0, 1.0);
    let light = vec2<f32>(peak * peak * ends, near / halo * wide * fades * fades);
    return vec3<f32>(max(light, vec2<f32>(0.0)) * dim, peak * peak);
}

@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let seg_len = in.seg_len_emissive.x;
    let cx = clamp(in.local_px.x, 0.0, seg_len);
    let t = select(0.0, cx / seg_len, seg_len > 1e-4);
    let radius = mix(in.radius_a_b.x, in.radius_a_b.y, t);
    let dist_px = length(in.local_px - vec2<f32>(cx, 0.0));
    if in.glow.x > 0.0 {
        let light = tube_light(in.local_px, seg_len, dist_px, radius, in.glow.x);
        let total = light.x + light.y * in.glow.y;
        if total <= 0.0005 {
            discard;
        }
        let color = in.color / in.inv_w;
        let world_pos = in.world_pos / in.inv_w;
        let white = vec3<f32>(max(color.r, max(color.g, color.b)));
        let hot = mix(color.rgb, white, in.glow.z * light.z);
        var shine = (hot * light.x + color.rgb * light.y * in.glow.y) * in.seg_len_emissive.y;
        if u.fog_params.y > 0.0001 {
            // Fog takes light away here; its own is behind the tube already.
            let dist = length(world_pos - u.camera_pos.xyz);
            shine *= 1.0 - clamp((dist - u.fog_params.x) / u.fog_params.y, 0.0, 1.0);
        }
        // The blending multiplies by alpha, which only says how much of the pixel is tube.
        let alpha = clamp(total, 0.0, 1.0);
        //@hook:        return vec4<f32>(_relic_hook(shine / alpha, world_pos), color.a * alpha);
        return vec4<f32>(shine / alpha, color.a * alpha); //@nohook
    }
    let coverage = 1.0 - smoothstep(max(radius - 0.75, 0.0), radius + 0.75, dist_px);
    if coverage <= 0.001 {
        discard;
    }

    let color = in.color / in.inv_w;
    let world_pos = in.world_pos / in.inv_w;
    var rgb = color.rgb * in.seg_len_emissive.y;
    if u.fog_params.y > 0.0001 {
        let dist = length(world_pos - u.camera_pos.xyz);
        let fog = clamp((dist - u.fog_params.x) / u.fog_params.y, 0.0, 1.0);
        rgb = mix(rgb, u.fog_color.rgb, fog);
    }
    //@hook:    return vec4<f32>(_relic_hook(rgb, world_pos), color.a * coverage);
    return vec4<f32>(rgb, color.a * coverage); //@nohook
}
"#;
