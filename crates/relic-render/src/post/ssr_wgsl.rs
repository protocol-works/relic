//! WGSL for [`super::ssr`]: the surface prepass, Hi-Z depth pyramid, HDR color pyramid, and the
//! hierarchical screen-space reflection resolve.

/// Instanced surface prepass: view-space normal + roughness, and specular color (F0).
pub(super) const SSR_SURFACE_WGSL: &str = r#"
struct SurfaceCamera {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> cam: SurfaceCamera;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(3) inst_pos_emissive: vec4<f32>,
    @location(4) inst_scale_fog: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
    @location(6) inst_color_metallic: vec4<f32>,
    @location(7) inst_material: vec4<f32>,
};

struct VertOut {
    @builtin(position) position: vec4<f32>,
    @location(0) view_normal: vec3<f32>,
    @location(1) specular_color: vec3<f32>,
    @location(2) roughness: f32,
};

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

@vertex
fn vs_surface(v: VertIn) -> VertOut {
    let scale = v.inst_scale_fog.xyz;
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, v.pos * scale);
    // Normals transform by the inverse-transpose of the non-uniform scale.
    let safe_scale = select(scale, vec3<f32>(1.0), abs(scale) < vec3<f32>(1e-6));
    let world_normal = quat_rotate(v.inst_rot, v.normal / safe_scale);

    let metallic = clamp(v.inst_color_metallic.w, 0.0, 1.0);
    var out: VertOut;
    out.position = cam.view_proj * vec4<f32>(world_pos, 1.0);
    out.view_normal = (cam.view * vec4<f32>(world_normal, 0.0)).xyz;
    out.specular_color = mix(vec3<f32>(0.04), max(v.inst_color_metallic.rgb, vec3<f32>(0.0)), metallic);
    // Flat unlit instances (`emissive < 0`) never receive reflections.
    out.roughness = select(clamp(v.inst_material.x, 0.0, 1.0), 1.0, v.inst_pos_emissive.w < 0.0);
    return out;
}

struct SurfaceOut {
    @location(0) normal_roughness: vec4<f32>,
    @location(1) specular: vec4<f32>,
};

@fragment
fn fs_surface(in: VertOut, @builtin(front_facing) front_facing: bool) -> SurfaceOut {
    let n = normalize(in.view_normal) * select(-1.0, 1.0, front_facing);
    var out: SurfaceOut;
    out.normal_roughness = vec4<f32>(n, in.roughness);
    out.specular = vec4<f32>(in.specular_color, 1.0);
    return out;
}
"#;

/// Copies scene depth (sample `0` when multisampled) into Hi-Z level `0`. Expects the shared
/// fullscreen vertex stage and `load_depth` declaration.
pub(super) const SSR_HIZ_COPY_WGSL: &str = r#"
@fragment
fn fs_hiz_copy(in: FsOut) -> @builtin(frag_depth) f32 {
    return load_depth(vec2<i32>(in.position.xy));
}
"#;

/// Reduces one Hi-Z level to the next, keeping the closest (minimum) depth. Odd source sizes
/// fold their extra row / column into the last texel so no depth sample is ever dropped.
pub(super) const SSR_HIZ_DOWN_WGSL: &str = r#"
@group(0) @binding(0) var src_tex: texture_depth_2d;

@fragment
fn fs_hiz_down(in: FsOut) -> @builtin(frag_depth) f32 {
    let src_dims = vec2<i32>(textureDimensions(src_tex));
    let max_px = src_dims - vec2<i32>(1);
    let base = vec2<i32>(in.position.xy) * 2;
    let extra = (src_dims & vec2<i32>(1)) * vec2<i32>(i32(src_dims.x > 1), i32(src_dims.y > 1));
    var closest = 1.0;
    for (var dy: i32 = 0; dy < 2 + extra.y; dy = dy + 1) {
        for (var dx: i32 = 0; dx < 2 + extra.x; dx = dx + 1) {
            let px = min(base + vec2<i32>(dx, dy), max_px);
            closest = min(closest, textureLoad(src_tex, px, 0));
        }
    }
    return closest;
}
"#;

/// 4-tap bilinear tent downsample building the HDR color pyramid for rough reflections.
pub(super) const SSR_PYRAMID_DOWN_WGSL: &str = r#"
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var lin_sampler: sampler;

@fragment
fn fs_pyramid_down(in: FsOut) -> @location(0) vec4<f32> {
    let texel = 1.0 / vec2<f32>(textureDimensions(src_tex));
    let o = texel * 1.0;
    let a = textureSampleLevel(src_tex, lin_sampler, in.uv + vec2<f32>(-o.x, -o.y), 0.0).rgb;
    let b = textureSampleLevel(src_tex, lin_sampler, in.uv + vec2<f32>( o.x, -o.y), 0.0).rgb;
    let c = textureSampleLevel(src_tex, lin_sampler, in.uv + vec2<f32>(-o.x,  o.y), 0.0).rgb;
    let d = textureSampleLevel(src_tex, lin_sampler, in.uv + vec2<f32>( o.x,  o.y), 0.0).rgb;
    return vec4<f32>(max((a + b + c + d) * 0.25, vec3<f32>(0.0)), 1.0);
}
"#;

/// Hi-Z raymarched reflection resolve blended over the scene color.
pub(super) const SSR_RESOLVE_WGSL: &str = r#"
struct SsrUniforms {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    viewport: vec4<f32>,
    // [max_distance, thickness, intensity, max_roughness]
    params: vec4<f32>,
    // [max_steps, hiz_max_level, edge_fade, pyramid_max_lod]
    params2: vec4<f32>,
    // [near, 0, 0, 0]
    params3: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SsrUniforms;
@group(0) @binding(1) var color_tex: texture_2d<f32>;
@group(0) @binding(2) var hiz_tex: texture_depth_2d;
@group(0) @binding(3) var surface_nr_tex: texture_2d<f32>;
@group(0) @binding(4) var surface_f0_tex: texture_2d<f32>;
@group(0) @binding(5) var surface_depth_tex: texture_depth_2d;
@group(0) @binding(6) var pyramid_tex: texture_2d<f32>;
@group(0) @binding(7) var tri_sampler: sampler;

// Distance in front of the camera for a `0..1` depth value.
fn linear_dist(depth: f32) -> f32 {
    let vz = (u.inv_proj[2].z * depth + u.inv_proj[3].z)
        / (u.inv_proj[2].w * depth + u.inv_proj[3].w);
    return -vz;
}

fn view_pos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let v = u.inv_proj * ndc;
    return v.xyz / max(v.w, 1e-6);
}

// View-space point to `(uv, depth)`.
fn project(p: vec3<f32>) -> vec3<f32> {
    let clip = u.proj * vec4<f32>(p, 1.0);
    let ndc = clip.xyz / max(clip.w, 1e-6);
    return vec3<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, ndc.z);
}

// Marches the screen-space segment `s0 -> s1` (`uv`, depth) through the Hi-Z pyramid.
// Returns `(hit_px.xy, hit_depth, 1.0)` on a hit, or `w = 0.0` on a miss.
fn trace(s0: vec3<f32>, s1: vec3<f32>) -> vec4<f32> {
    let miss = vec4<f32>(0.0);
    let size = u.viewport.xy;
    let o = vec3<f32>(s0.xy * size, s0.z);
    var d = vec3<f32>((s1.xy - s0.xy) * size, s1.z - s0.z);
    if dot(d.xy, d.xy) < 1.0 {
        // The reflection points straight along the view ray: nothing on screen to find.
        return miss;
    }
    d.x = select(d.x, 1e-5, abs(d.x) < 1e-5);
    d.y = select(d.y, 1e-5, abs(d.y) < 1e-5);

    let toward = d.xy > vec2<f32>(0.0);
    let step01 = select(vec2<f32>(0.0), vec2<f32>(1.0), toward);
    let nudge = select(vec2<f32>(-0.01), vec2<f32>(0.01), toward);

    // Stay on screen and in front of the far plane.
    let screen_exit = (select(vec2<f32>(0.0), size, toward) - o.xy) / d.xy;
    var t_max = min(1.0, min(screen_exit.x, screen_exit.y));
    if d.z > 0.0 {
        t_max = min(t_max, (0.99999 - o.z) / d.z);
    }

    let max_level = i32(u.params2.y);
    let steps = i32(u.params2.x);
    let thickness = u.params.y;

    // Leave the origin texel before testing so the surface cannot hit itself.
    let first = ((floor(o.xy) + step01) + nudge - o.xy) / d.xy;
    var t = max(min(first.x, first.y), 0.0);
    var level = 0;

    for (var i: i32 = 0; i < steps; i = i + 1) {
        if t >= t_max {
            return miss;
        }
        let p = o + d * t;
        let cell_size = f32(1u << u32(level));
        let dims = vec2<i32>(textureDimensions(hiz_tex, level));
        let cell = floor(p.xy / cell_size);
        let icell = clamp(vec2<i32>(cell), vec2<i32>(0), dims - vec2<i32>(1));
        let closest = textureLoad(hiz_tex, icell, level);

        let boundary = (cell + step01) * cell_size + nudge;
        let exit = (boundary - o.xy) / d.xy;
        let t_exit = min(exit.x, exit.y);

        if p.z >= closest {
            // At or behind the closest surface of this cell: refine, or resolve at full detail.
            if level > 0 {
                level = level - 1;
                continue;
            }
            if linear_dist(p.z) - linear_dist(closest) <= thickness {
                return vec4<f32>(p.xy, closest, 1.0);
            }
            // Too far behind: the ray passes under this surface.
            t = t_exit;
            continue;
        }
        if d.z > 0.0 {
            let t_depth = (closest - o.z) / d.z;
            if t_depth < t_exit {
                // Reaches the cell's closest depth before leaving it.
                t = max(t_depth, t);
                if level == 0 {
                    return vec4<f32>((o + d * t).xy, closest, 1.0);
                }
                level = level - 1;
                continue;
            }
        }
        // Clear of everything in this cell: skip it and coarsen.
        t = t_exit;
        level = min(level + 1, max_level);
    }
    return miss;
}

@fragment
fn fs_ssr(in: FsOut) -> @location(0) vec4<f32> {
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    let px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), max_px);
    let color = textureLoad(color_tex, px, 0);
    let base = vec4<f32>(max(color.rgb, vec3<f32>(0.0)), color.a);

    let surface = textureLoad(surface_nr_tex, px, 0);
    let roughness = surface.a;
    let max_roughness = u.params.w;
    let depth = textureLoad(hiz_tex, px, 0);
    if depth >= 0.99999 || roughness >= max_roughness || dot(surface.xyz, surface.xyz) < 0.25 {
        return base;
    }
    // The prepass covers opaque instanced meshes only: skip pixels another pass drew in front.
    let dist = linear_dist(depth);
    let surface_dist = linear_dist(textureLoad(surface_depth_tex, px, 0));
    if abs(surface_dist - dist) > 0.02 * dist + 0.005 {
        return base;
    }

    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.viewport.zw;
    let p = view_pos(uv, depth);
    let n = normalize(surface.xyz);
    let is_persp = u.proj[3][3] < 0.5;
    let v = select(vec3<f32>(0.0, 0.0, -1.0), normalize(p), is_persp);
    let r = reflect(v, n);

    // Offset by a pixel footprint so the ray clears its own surface at any distance.
    let px_size = select(1.0, dist, is_persp) * 2.0 / (abs(u.proj[1][1]) * u.viewport.y);
    let origin = p + n * (px_size * 2.0);
    var len = u.params.x;
    let near = u.params3.x;
    if is_persp && origin.z + r.z * len > -near {
        // Clip the ray against the near plane before projecting it.
        len = (-near - origin.z) / r.z * 0.999;
    }
    if len <= 0.0 {
        return base;
    }

    let hit = trace(project(origin), project(origin + r * len));
    if hit.w < 0.5 {
        return base;
    }
    let hit_uv = hit.xy * u.viewport.zw;
    let hit_pos = view_pos(hit_uv, hit.z);
    let travel = distance(hit_pos, p);

    // Confidence: fade at screen edges, at the end of the ray, and for rays toward the viewer.
    let edge = min(min(hit_uv.x, 1.0 - hit_uv.x), min(hit_uv.y, 1.0 - hit_uv.y));
    var confidence = smoothstep(0.0, max(u.params2.z, 1e-4), edge);
    confidence *= 1.0 - smoothstep(0.8, 1.0, travel / u.params.x);
    confidence *= 1.0 - smoothstep(0.3, 0.7, r.z);
    confidence *= 1.0 - smoothstep(max_roughness * 0.6, max_roughness, roughness);

    // Rougher surfaces read a wider cone: blur with the color pyramid by travelled distance.
    let alpha = roughness * roughness;
    let cone_px = alpha * distance(hit.xy, vec2<f32>(px) + vec2<f32>(0.5));
    let cone_lod = log2(max(cone_px, 1.0));
    let sharp = textureSampleLevel(color_tex, tri_sampler, hit_uv, 0.0).rgb;
    let blurred = textureSampleLevel(
        pyramid_tex,
        tri_sampler,
        hit_uv,
        clamp(cone_lod - 1.0, 0.0, u.params2.w),
    ).rgb;
    let reflected = max(mix(sharp, blurred, clamp(cone_lod, 0.0, 1.0)), vec3<f32>(0.0));

    // Roughness-aware Schlick Fresnel.
    let f0 = textureLoad(surface_f0_tex, px, 0).rgb;
    let ndv = clamp(dot(n, -v), 0.0, 1.0);
    let fresnel = f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * pow(1.0 - ndv, 5.0);
    let weight = confidence * u.params.z;
    // The reflection takes a Fresnel-sized share of the finished pixel. The pass cannot tell
    // image-based specular from direct light or emission, so all of them give up that share.
    let replaced = weight * dot(fresnel, vec3<f32>(1.0 / 3.0));
    return vec4<f32>(base.rgb * (1.0 - replaced) + reflected * fresnel * weight, base.a);
}
"#;
