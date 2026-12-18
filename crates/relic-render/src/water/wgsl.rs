//! WGSL of the water surface and of the scene-depth copy it reads.

/// Vertex and fragment stages of a water surface.
#[cfg(not(feature = "water-caustics"))]
pub(super) const WATER_WGSL: &str = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    mirror_view_proj: mat4x4<f32>,
    world: mat4x4<f32>,
    // xyz = eye, w = distance at which reflected things are assumed to stand.
    camera_distortion: vec4<f32>,
    // xy = local size, z = fog start, w = fog range (0 = no fog).
    size_fog: vec4<f32>,
    // rgb = fog colour, w = 1 when the target takes unbounded radiance.
    fog_hdr: vec4<f32>,
    // Unit world axes of the surface; w = world length of a local unit (x, z), roughness (y).
    axis_x: vec4<f32>,
    axis_y: vec4<f32>,
    axis_z: vec4<f32>,
    // xy = pattern offset in repeats, z = repeats per world unit, w = strength.
    layers: array<vec4<f32>, 2>,
    // rgb = shallow tint, w = 1 / clarity.
    shallow_clarity: vec4<f32>,
    // rgb = deep colour, w = shore softness.
    deep_shore: vec4<f32>,
    // rgb = light on the water body from the sun and the ambient lights.
    body_light: vec4<f32>,
    // xyz = direction towards the sun, w = head-on reflectance.
    sun_dir_f0: vec4<f32>,
    // rgb = sun radiance, w = flags (1 scene behind, 2 planar reflection, 4 environment map).
    sun_flags: vec4<f32>,
    // x = environment intensity, y = cos yaw, z = sin yaw.
    env: vec4<f32>,
    // rgb = colour reflected where there is neither a planar reflection nor an environment.
    background: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var clamp_sampler: sampler;
@group(0) @binding(2) var reflection: texture_2d<f32>;
@group(0) @binding(3) var scene_color: texture_2d<f32>;
@group(0) @binding(4) var scene_depth: texture_depth_2d;
@group(0) @binding(5) var ripple_map: texture_2d<f32>;
@group(0) @binding(6) var ripple_sampler: sampler;
@group(0) @binding(7) var environment: texture_cube<f32>;

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    // Position on the surface in world units along its local X and Z axes.
    @location(1) plane_pos: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertOut {
    // Two counter-clockwise triangles on the local XZ plane, facing +Y.
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-0.5, 0.5), vec2<f32>(0.5, 0.5), vec2<f32>(0.5, -0.5),
        vec2<f32>(-0.5, 0.5), vec2<f32>(0.5, -0.5), vec2<f32>(-0.5, -0.5),
    );
    let corner = corners[vi] * u.size_fog.xy;
    let world = u.world * vec4<f32>(corner.x, 0.0, corner.y, 1.0);
    var out: VertOut;
    out.world_pos = world.xyz;
    out.plane_pos = corner * vec2<f32>(u.axis_x.w, u.axis_z.w);
    out.clip_pos = u.view_proj * world;
    return out;
}

fn has_flag(bit: u32) -> bool {
    return (u32(u.sun_flags.w + 0.5) & bit) != 0u;
}

// Slope of the two ripple layers on the surface plane (x along local X, y along local Z).
fn ripple_slope(plane_pos: vec2<f32>) -> vec2<f32> {
    let uv0 = plane_pos * u.layers[0].z - u.layers[0].xy;
    let n0 = textureSample(ripple_map, ripple_sampler, uv0).xy * 2.0 - 1.0;
    // The second layer is turned, so the two never line up into a visible repeat.
    let turn = mat2x2<f32>(0.8, 0.6, -0.6, 0.8);
    let uv1 = turn * (plane_pos * u.layers[1].z - u.layers[1].xy);
    let n1 = transpose(turn) * (textureSample(ripple_map, ripple_sampler, uv1).xy * 2.0 - 1.0);
    return n0 * u.layers[0].w + n1 * u.layers[1].w;
}

fn screen_uv(world_pos: vec3<f32>) -> vec2<f32> {
    let clip = u.view_proj * vec4<f32>(world_pos, 1.0);
    let ndc = clip.xy / max(clip.w, 1e-6);
    return vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
}

// World position of what the scene behind the water shows at `uv`; `w` = 0 where it shows
// nothing (the far plane).
fn scene_point(uv: vec2<f32>) -> vec4<f32> {
    let size = vec2<f32>(textureDimensions(scene_depth));
    let texel = clamp(vec2<i32>(uv * size), vec2<i32>(0), vec2<i32>(size) - vec2<i32>(1));
    let depth = textureLoad(scene_depth, texel, 0);
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let world = u.inv_view_proj * ndc;
    return vec4<f32>(world.xyz / world.w, select(1.0, 0.0, depth >= 1.0));
}

fn rotate_env_y(v: vec3<f32>, cos_yaw: f32, sin_yaw: f32) -> vec3<f32> {
    return vec3<f32>(
        v.x * cos_yaw + v.z * sin_yaw,
        v.y,
        -v.x * sin_yaw + v.z * cos_yaw,
    );
}

@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let up = u.axis_y.xyz;
    let to_eye = u.camera_distortion.xyz - in.world_pos;
    let dist = length(to_eye);
    let view = to_eye / max(dist, 1e-6);
    let has_scene = has_flag(1u);
    let pixel_uv = in.clip_pos.xy / vec2<f32>(textureDimensions(scene_depth));
    let slope_full = ripple_slope(in.plane_pos);

    // Depth of the water under this fragment, and the shoreline fade it gives.
    var shore = 1.0;
    var bed = vec4<f32>(0.0);
    if has_scene {
        bed = scene_point(pixel_uv);
        let softness = u.deep_shore.w;
        if softness > 1e-5 && bed.w > 0.5 {
            shore = clamp(dot(in.world_pos - bed.xyz, up) / softness, 0.0, 1.0);
        }
    }

    // Ripples flatten out towards the shore, where the water is a film.
    let slope = slope_full * shore;
    let normal = normalize(u.axis_x.xyz * slope.x + u.axis_z.xyz * slope.y + up);
    let ndotv = clamp(dot(normal, view), 0.0, 1.0);
    let f0 = clamp(u.sun_dir_f0.w, 0.0, 1.0);
    let fresnel = f0 + (1.0 - f0) * pow(1.0 - ndotv, 5.0);

    // The reflected ray never dips under the surface.
    var refl = reflect(-view, normal);
    let rise = dot(refl, up);
    if rise < 0.02 {
        refl = normalize(refl + up * (0.02 - rise));
    }

    // What the surface reflects: the mirrored scene, the environment, or the background.
    var seen_reflection = vec3<f32>(0.0);
    var lit_reflection = vec3<f32>(0.0);
    let roughness = clamp(u.axis_y.w, 0.0, 1.0);
    if has_flag(2u) {
        // A point `distortion` away along the rippled ray, seen by the mirrored camera: where
        // the ripples are flat this is the fragment's own mirror image.
        let ahead = in.world_pos + refl * u.camera_distortion.w;
        let clip = u.mirror_view_proj * vec4<f32>(ahead, 1.0);
        let ndc = clip.xy / max(clip.w, 1e-6);
        let uv = clamp(
            vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5),
            vec2<f32>(0.001),
            vec2<f32>(0.999),
        );
        seen_reflection = max(textureSampleLevel(reflection, clamp_sampler, uv, 0.0).rgb, vec3<f32>(0.0));
    } else if has_flag(4u) {
        let dir = rotate_env_y(refl, u.env.y, u.env.z);
        lit_reflection = textureSampleLevel(environment, clamp_sampler, dir, roughness * 5.0).rgb * u.env.x;
    } else {
        seen_reflection = u.background.rgb;
    }

    // The sun's glitter on the rippled surface.
    let sun_dir = u.sun_dir_f0.xyz;
    let ndotl = dot(normal, sun_dir);
    var glitter = vec3<f32>(0.0);
    if ndotl > 0.0 {
        let half_dir = normalize(sun_dir + view);
        let alpha = max(roughness * roughness, 0.002);
        let ndoth = clamp(dot(normal, half_dir), 0.0, 1.0);
        let denom = ndoth * ndoth * (alpha * alpha - 1.0) + 1.0;
        let lobe = alpha * alpha / (3.14159265 * denom * denom);
        let f_half = f0 + (1.0 - f0) * pow(1.0 - clamp(dot(half_dir, view), 0.0, 1.0), 5.0);
        glitter = u.sun_flags.rgb * min(lobe * f_half * 0.25 / max(ndotv, 0.1), 64.0)
            * smoothstep(0.0, 0.05, dot(sun_dir, up));
    }

    // The body: light scattered back by deep water, and the bed seen through shallow water.
    var body_light = u.body_light.rgb;
    if has_flag(4u) {
        let dir = rotate_env_y(up, u.env.y, u.env.z);
        body_light += textureSampleLevel(environment, clamp_sampler, dir, 5.0).rgb * u.env.x;
    }
    var scattered = u.deep_shore.rgb * body_light;
    var seen_through = vec3<f32>(0.0);
    if has_scene {
        // Ripples bend the view of the bed, the more the deeper it lies.
        let below = dot(in.world_pos - bed.xyz, up);
        let reach = min(select(u.camera_distortion.w, below, bed.w > 0.5), u.camera_distortion.w);
        let bent = in.world_pos + (u.axis_x.xyz * slope.x + u.axis_z.xyz * slope.y) * reach * 0.5;
        var uv = clamp(screen_uv(bent), vec2<f32>(0.001), vec2<f32>(0.999));
        var hit = scene_point(uv);
        // Something in front of the water is never seen through it.
        if hit.w > 0.5 && dot(in.world_pos - hit.xyz, up) < 0.0 {
            uv = pixel_uv;
            hit = bed;
        }
        if hit.w > 0.5 {
            let path = distance(in.world_pos, hit.xyz) * u.shallow_clarity.w;
            let clear = exp(-path);
            let tint = mix(u.shallow_clarity.rgb, vec3<f32>(1.0), exp(-path * 4.0));
            let behind = max(textureSampleLevel(scene_color, clamp_sampler, uv, 0.0).rgb, vec3<f32>(0.0));
            seen_through = behind * tint * clear;
            scattered *= 1.0 - clear;
        }
    }

    // Radiance the water adds takes the target's highlight roll-off; what it shows of the
    // scene already has.
    var lit = lit_reflection * fresnel + glitter + scattered * (1.0 - fresnel);
    if u.fog_hdr.w < 0.5 {
        lit = lit / (vec3<f32>(1.0) + lit * 0.22);
    }
    var rgb = lit + seen_reflection * fresnel + seen_through * (1.0 - fresnel);

    let fog_range = u.size_fog.w;
    if fog_range > 0.0001 {
        let fog = clamp((dist - u.size_fog.z) / fog_range, 0.0, 1.0);
        rgb = mix(rgb, u.fog_hdr.rgb, fog);
    }
    if has_scene && shore < 1.0 {
        let dry = textureSampleLevel(scene_color, clamp_sampler, pixel_uv, 0.0).rgb;
        rgb = mix(dry, rgb, shore);
    }
    return vec4<f32>(rgb, 1.0);
}
"#;

/// Vertex and fragment stages of a water surface with opt-in dual-layer animated Voronoi/wave
/// underwater caustics, spectral Beer-Lambert depth absorption, and depth-based shoreline contact
/// foam (`water-caustics` feature).
#[cfg(feature = "water-caustics")]
pub(super) const WATER_WGSL: &str = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    mirror_view_proj: mat4x4<f32>,
    world: mat4x4<f32>,
    // xyz = eye, w = distance at which reflected things are assumed to stand.
    camera_distortion: vec4<f32>,
    // xy = local size, z = fog start, w = fog range (0 = no fog).
    size_fog: vec4<f32>,
    // rgb = fog colour, w = 1 when the target takes unbounded radiance.
    fog_hdr: vec4<f32>,
    // Unit world axes of the surface; w = world length of a local unit (x, z), roughness (y).
    axis_x: vec4<f32>,
    axis_y: vec4<f32>,
    axis_z: vec4<f32>,
    // xy = pattern offset in repeats, z = repeats per world unit, w = strength.
    layers: array<vec4<f32>, 2>,
    // rgb = shallow tint, w = 1 / clarity.
    shallow_clarity: vec4<f32>,
    // rgb = deep colour, w = shore softness.
    deep_shore: vec4<f32>,
    // rgb = light on the water body from the sun and the ambient lights, w = animation time.
    body_light: vec4<f32>,
    // xyz = direction towards the sun, w = head-on reflectance.
    sun_dir_f0: vec4<f32>,
    // rgb = sun radiance, w = flags (1 scene behind, 2 planar reflection, 4 environment map).
    sun_flags: vec4<f32>,
    // x = environment intensity, y = cos yaw, z = sin yaw, w = caustics intensity.
    env: vec4<f32>,
    // rgb = fallback reflection colour, w = shoreline contact foam intensity.
    background: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var clamp_sampler: sampler;
@group(0) @binding(2) var reflection: texture_2d<f32>;
@group(0) @binding(3) var scene_color: texture_2d<f32>;
@group(0) @binding(4) var scene_depth: texture_depth_2d;
@group(0) @binding(5) var ripple_map: texture_2d<f32>;
@group(0) @binding(6) var ripple_sampler: sampler;
@group(0) @binding(7) var environment: texture_cube<f32>;

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    // Position on the surface in world units along its local X and Z axes.
    @location(1) plane_pos: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertOut {
    // Two counter-clockwise triangles on the local XZ plane, facing +Y.
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-0.5, 0.5), vec2<f32>(0.5, 0.5), vec2<f32>(0.5, -0.5),
        vec2<f32>(-0.5, 0.5), vec2<f32>(0.5, -0.5), vec2<f32>(-0.5, -0.5),
    );
    let corner = corners[vi] * u.size_fog.xy;
    let world = u.world * vec4<f32>(corner.x, 0.0, corner.y, 1.0);
    var out: VertOut;
    out.world_pos = world.xyz;
    out.plane_pos = corner * vec2<f32>(u.axis_x.w, u.axis_z.w);
    out.clip_pos = u.view_proj * world;
    return out;
}

fn has_flag(bit: u32) -> bool {
    return (u32(u.sun_flags.w + 0.5) & bit) != 0u;
}

// Slope of the two ripple layers on the surface plane (x along local X, y along local Z).
fn ripple_slope(plane_pos: vec2<f32>) -> vec2<f32> {
    let uv0 = plane_pos * u.layers[0].z - u.layers[0].xy;
    let n0 = textureSample(ripple_map, ripple_sampler, uv0).xy * 2.0 - 1.0;
    // The second layer is turned, so the two never line up into a visible repeat.
    let turn = mat2x2<f32>(0.8, 0.6, -0.6, 0.8);
    let uv1 = turn * (plane_pos * u.layers[1].z - u.layers[1].xy);
    let n1 = transpose(turn) * (textureSample(ripple_map, ripple_sampler, uv1).xy * 2.0 - 1.0);
    return n0 * u.layers[0].w + n1 * u.layers[1].w;
}

fn screen_uv(world_pos: vec3<f32>) -> vec2<f32> {
    let clip = u.view_proj * vec4<f32>(world_pos, 1.0);
    let ndc = clip.xy / max(clip.w, 1e-6);
    return vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
}

// World position of what the scene behind the water shows at `uv`; `w` = 0 where it shows
// nothing (the far plane).
fn scene_point(uv: vec2<f32>) -> vec4<f32> {
    let size = vec2<f32>(textureDimensions(scene_depth));
    let texel = clamp(vec2<i32>(uv * size), vec2<i32>(0), vec2<i32>(size) - vec2<i32>(1));
    let depth = textureLoad(scene_depth, texel, 0);
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let world = u.inv_view_proj * ndc;
    return vec4<f32>(world.xyz / world.w, select(1.0, 0.0, depth >= 1.0));
}

fn rotate_env_y(v: vec3<f32>, cos_yaw: f32, sin_yaw: f32) -> vec3<f32> {
    return vec3<f32>(
        v.x * cos_yaw + v.z * sin_yaw,
        v.y,
        -v.x * sin_yaw + v.z * cos_yaw,
    );
}

// Deterministic 2D hash for procedural Voronoi caustics and foam breakup.
fn hash22(p: vec2<f32>) -> vec2<f32> {
    let q = vec2<f32>(
        dot(p, vec2<f32>(127.1, 311.7)),
        dot(p, vec2<f32>(269.5, 183.3)),
    );
    return fract(sin(q) * 43758.5453);
}

// Animated Voronoi cellular ridge (second-nearest minus nearest feature distance).
fn caustic_voronoi(p: vec2<f32>, t: f32) -> f32 {
    let cell = floor(p);
    let f = fract(p);
    var d1 = 8.0;
    var d2 = 8.0;
    for (var j = -1; j <= 1; j += 1) {
        for (var i = -1; i <= 1; i += 1) {
            let g = vec2<f32>(f32(i), f32(j));
            let h = hash22(cell + g);
            let o = 0.5 + 0.42 * sin(t + 6.2831853 * h);
            let r = g + o - f;
            let d = dot(r, r);
            if d < d1 {
                d2 = d1;
                d1 = d;
            } else if d < d2 {
                d2 = d;
            }
        }
    }
    let edge = sqrt(d2) - sqrt(d1);
    return exp(-7.5 * edge);
}

// Dual-layer counter-drifting animated underwater caustic network.
fn caustic_network(world_xz: vec2<f32>, t: f32) -> f32 {
    let rot = mat2x2<f32>(0.8, 0.6, -0.6, 0.8);
    let p0 = world_xz * 1.15 + vec2<f32>(t * 0.16, -t * 0.11);
    let p1 = rot * (world_xz * 1.65) + vec2<f32>(-t * 0.13, t * 0.19);
    let c0 = caustic_voronoi(p0, t * 0.95);
    let c1 = caustic_voronoi(p1, t * 1.2 + 2.4);
    return clamp(max(c0, c1 * 0.88) + c0 * c1 * 0.75, 0.0, 2.0);
}

@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let up = u.axis_y.xyz;
    let to_eye = u.camera_distortion.xyz - in.world_pos;
    let dist = length(to_eye);
    let view = to_eye / max(dist, 1e-6);
    let has_scene = has_flag(1u);
    let pixel_uv = in.clip_pos.xy / vec2<f32>(textureDimensions(scene_depth));
    let slope_full = ripple_slope(in.plane_pos);
    let anim_time = u.body_light.w;
    let caustics_strength = u.env.w;
    let foam_strength = u.background.w;

    // Depth of the water under this fragment, and the shoreline fade it gives.
    var shore = 1.0;
    var bed = vec4<f32>(0.0);
    var bed_depth = 0.0;
    if has_scene {
        bed = scene_point(pixel_uv);
        if bed.w > 0.5 {
            bed_depth = max(dot(in.world_pos - bed.xyz, up), 0.0);
            let softness = u.deep_shore.w;
            if softness > 1e-5 {
                shore = clamp(bed_depth / softness, 0.0, 1.0);
            }
        }
    }

    // Ripples flatten out towards the shore, where the water is a film.
    let slope = slope_full * shore;
    let normal = normalize(u.axis_x.xyz * slope.x + u.axis_z.xyz * slope.y + up);
    let ndotv = clamp(dot(normal, view), 0.0, 1.0);
    let f0 = clamp(u.sun_dir_f0.w, 0.0, 1.0);
    let fresnel = f0 + (1.0 - f0) * pow(1.0 - ndotv, 5.0);

    // The reflected ray never dips under the surface.
    var refl = reflect(-view, normal);
    let rise = dot(refl, up);
    if rise < 0.02 {
        refl = normalize(refl + up * (0.02 - rise));
    }

    // What the surface reflects: the mirrored scene, the environment, or the background.
    var seen_reflection = vec3<f32>(0.0);
    var lit_reflection = vec3<f32>(0.0);
    let roughness = clamp(u.axis_y.w, 0.0, 1.0);
    if has_flag(2u) {
        let ahead = in.world_pos + refl * u.camera_distortion.w;
        let clip = u.mirror_view_proj * vec4<f32>(ahead, 1.0);
        let ndc = clip.xy / max(clip.w, 1e-6);
        let uv = clamp(
            vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5),
            vec2<f32>(0.001),
            vec2<f32>(0.999),
        );
        seen_reflection = max(textureSampleLevel(reflection, clamp_sampler, uv, 0.0).rgb, vec3<f32>(0.0));
    } else if has_flag(4u) {
        let dir = rotate_env_y(refl, u.env.y, u.env.z);
        lit_reflection = textureSampleLevel(environment, clamp_sampler, dir, roughness * 5.0).rgb * u.env.x;
    } else {
        seen_reflection = u.background.rgb;
    }

    // The sun's glitter on the rippled surface.
    let sun_dir = u.sun_dir_f0.xyz;
    let ndotl = dot(normal, sun_dir);
    var glitter = vec3<f32>(0.0);
    if ndotl > 0.0 {
        let half_dir = normalize(sun_dir + view);
        let alpha = max(roughness * roughness, 0.002);
        let ndoth = clamp(dot(normal, half_dir), 0.0, 1.0);
        let denom = ndoth * ndoth * (alpha * alpha - 1.0) + 1.0;
        let lobe = alpha * alpha / (3.14159265 * denom * denom);
        let f_half = f0 + (1.0 - f0) * pow(1.0 - clamp(dot(half_dir, view), 0.0, 1.0), 5.0);
        glitter = u.sun_flags.rgb * min(lobe * f_half * 0.25 / max(ndotv, 0.1), 64.0)
            * smoothstep(0.0, 0.05, dot(sun_dir, up));
    }

    // The body: light scattered back by deep water, and the bed seen through shallow water.
    var body_light = u.body_light.rgb;
    if has_flag(4u) {
        let dir = rotate_env_y(up, u.env.y, u.env.z);
        body_light += textureSampleLevel(environment, clamp_sampler, dir, 5.0).rgb * u.env.x;
    }
    var scattered = u.deep_shore.rgb * body_light;
    var seen_through = vec3<f32>(0.0);
    if has_scene {
        let below = dot(in.world_pos - bed.xyz, up);
        let reach = min(select(u.camera_distortion.w, below, bed.w > 0.5), u.camera_distortion.w);
        let bent = in.world_pos + (u.axis_x.xyz * slope.x + u.axis_z.xyz * slope.y) * reach * 0.5;
        var uv = clamp(screen_uv(bent), vec2<f32>(0.001), vec2<f32>(0.999));
        var hit = scene_point(uv);
        if hit.w > 0.5 && dot(in.world_pos - hit.xyz, up) < 0.0 {
            uv = pixel_uv;
            hit = bed;
        }
        if hit.w > 0.5 {
            let ray_dist = distance(in.world_pos, hit.xyz);
            let path = ray_dist * u.shallow_clarity.w;
            let behind = max(textureSampleLevel(scene_color, clamp_sampler, uv, 0.0).rgb, vec3<f32>(0.0));
            if caustics_strength > 0.0 {
                // Depth-based Beer-Lambert spectral absorption (red attenuates faster than blue/green).
                let sigma = max(-log(clamp(u.shallow_clarity.rgb, vec3<f32>(0.04), vec3<f32>(0.98))), vec3<f32>(0.08));
                let transmittance = exp(-path * sigma * 1.15);
                let hit_depth = max(dot(in.world_pos - hit.xyz, up), 0.0);
                // Project dual-layer animated Voronoi caustics along the sun ray onto the submerged bed.
                let sun_elev = max(dot(sun_dir, up), 0.2);
                let proj_xz = hit.xz - sun_dir.xz * (hit_depth / sun_elev) * 0.45 + slope * 0.15;
                let c_r = caustic_network(proj_xz + vec2<f32>(0.015, 0.0), anim_time);
                let c_g = caustic_network(proj_xz, anim_time);
                let c_b = caustic_network(proj_xz - vec2<f32>(0.015, 0.01), anim_time);
                let depth_fade = smoothstep(0.0, 0.14, hit_depth) * exp(-path * 0.35);
                let caustic_rgb = vec3<f32>(c_r, c_g, c_b) * u.sun_flags.rgb * caustics_strength * depth_fade * 0.55;
                seen_through = (behind + caustic_rgb) * transmittance;
                scattered *= vec3<f32>(1.0) - transmittance;
            } else {
                let clear = exp(-path);
                let tint = mix(u.shallow_clarity.rgb, vec3<f32>(1.0), exp(-path * 4.0));
                seen_through = behind * tint * clear;
                scattered *= 1.0 - clear;
            }
        }
    }

    // Radiance the water adds takes the target's highlight roll-off; what it shows of the
    // scene already has.
    var lit = lit_reflection * fresnel + glitter + scattered * (1.0 - fresnel);
    if u.fog_hdr.w < 0.5 {
        lit = lit / (vec3<f32>(1.0) + lit * 0.22);
    }
    var rgb = lit + seen_reflection * fresnel + seen_through * (1.0 - fresnel);

    // Depth-based animated shoreline contact foam where shallow water meets geometry.
    var foam_mask = 0.0;
    if has_scene && bed.w > 0.5 && foam_strength > 0.0 {
        let foam_width = max(u.deep_shore.w * 2.5, 0.42);
        if bed_depth < foam_width {
            let shore_t = 1.0 - clamp(bed_depth / foam_width, 0.0, 1.0);
            let foam_cell = caustic_voronoi(in.world_pos.xz * 2.4 + vec2<f32>(anim_time * 0.12, -anim_time * 0.09), anim_time * 0.8);
            let lapping = 0.5 + 0.5 * sin(bed_depth * 22.0 - anim_time * 2.6 + foam_cell * 4.0);
            let contact_ring = smoothstep(0.58, 0.98, shore_t);
            foam_mask = clamp(
                (shore_t * shore_t * lapping * 0.85 + contact_ring * 0.95) * (0.45 + 0.55 * foam_cell) * foam_strength,
                0.0,
                1.0,
            );
            var foam_lit = vec3<f32>(0.92, 0.96, 0.99)
                * (body_light + u.sun_flags.rgb * max(dot(up, sun_dir), 0.0) * 0.45);
            if u.fog_hdr.w < 0.5 {
                foam_lit = foam_lit / (vec3<f32>(1.0) + foam_lit * 0.22);
            }
            rgb = mix(rgb, foam_lit, foam_mask);
        }
    }

    let fog_range = u.size_fog.w;
    if fog_range > 0.0001 {
        let fog = clamp((dist - u.size_fog.z) / fog_range, 0.0, 1.0);
        rgb = mix(rgb, u.fog_hdr.rgb, fog);
    }
    let effective_shore = clamp(shore + foam_mask * 0.85, 0.0, 1.0);
    if has_scene && effective_shore < 1.0 {
        let dry = textureSampleLevel(scene_color, clamp_sampler, pixel_uv, 0.0).rgb;
        rgb = mix(dry, rgb, effective_shore);
    }
    return vec4<f32>(rgb, 1.0);
}
"#;

/// Fullscreen copy of one sample of the scene's depth into a depth target the water can read
/// while it draws. `/*DEPTH*/` is the type of the source texture.
pub(super) const DEPTH_COPY_WGSL: &str = r#"
@group(0) @binding(0) var source: /*DEPTH*/;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @builtin(frag_depth) f32 {
    return textureLoad(source, vec2<i32>(pos.xy), 0);
}
"#;
