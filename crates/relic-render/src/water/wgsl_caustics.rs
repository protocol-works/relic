//! WGSL of the water surface with opt-in dual-layer animated Voronoi caustics, spectral
//! Beer-Lambert depth absorption, shoreline contact foam, analytic Snell's-law refraction, and
//! underwater Snell's-window Total Internal Reflection (`water-caustics`).

/// Vertex and fragment stages of a water surface (`water-caustics` feature).
pub(super) const WATER_WGSL: &str = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    mirror_view_proj: mat4x4<f32>,
    world: mat4x4<f32>,
    // xyz = eye, w = distance at which reflected things are assumed to stand / refraction strength.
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
    // Right-eye view-projection and eye position for single-pass stereo multiview.
    view_proj_right: mat4x4<f32>,
    camera_right: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var clamp_sampler: sampler;
@group(0) @binding(2) var reflection: texture_2d<f32>;
@group(0) @binding(3) var scene_color: texture_2d<f32>;
@group(0) @binding(4) var scene_depth: texture_depth_2d;
@group(0) @binding(5) var ripple_map: texture_2d<f32>;
@group(0) @binding(6) var ripple_sampler: sampler;
@group(0) @binding(7) var environment: texture_cube<f32>;

struct VertIn {
    // Corner of the unit rectangle on the local XZ plane, or a point of a course.
    @location(0) position: vec3<f32>,
    // Local axes of the surface there: +X (towards the left bank) and +Z (downstream).
    @location(1) across: vec3<f32>,
    @location(2) along: vec3<f32>,
    // Where the ripples count it, in multiples of the size.
    @location(3) plane: vec2<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    // Position on the surface in world units along its local X and Z axes.
    @location(1) plane_pos: vec2<f32>,
    // World axes of the surface here; read for a course alone.
    @location(4) across: vec3<f32>,
    @location(5) along: vec3<f32>,
};

@vertex
fn vs_main(vertex: VertIn) -> VertOut {
    let corner = vertex.plane * u.size_fog.xy;
    let size = vec3<f32>(u.size_fog.x, 1.0, u.size_fog.y);
    let world = u.world * vec4<f32>(vertex.position * size, 1.0);
    var out: VertOut;
    out.world_pos = world.xyz;
    out.across = (u.world * vec4<f32>(vertex.across, 0.0)).xyz;
    out.along = (u.world * vec4<f32>(vertex.along, 0.0)).xyz;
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

fn scene_depth_at(texel: vec2<i32>, max_texel: vec2<i32>) -> f32 {
    return textureLoad(scene_depth, clamp(texel, vec2<i32>(0), max_texel), 0);
}

// True if any texel of the 2x2 bilinear footprint at `uv` sits in front of `surface_depth`.
fn has_foreground_in_quad(uv: vec2<f32>, surface_depth: f32) -> bool {
    let size = vec2<f32>(textureDimensions(scene_depth));
    let max_texel = vec2<i32>(size) - vec2<i32>(1);
    let base = vec2<i32>(floor(uv * size - vec2<f32>(0.5)));
    let d00 = scene_depth_at(base, max_texel);
    let d10 = scene_depth_at(base + vec2<i32>(1, 0), max_texel);
    let d01 = scene_depth_at(base + vec2<i32>(0, 1), max_texel);
    let d11 = scene_depth_at(base + vec2<i32>(1, 1), max_texel);
    return min(min(d00, d10), min(d01, d11)) <= surface_depth;
}

fn pow5(x: f32) -> f32 {
    let x2 = x * x;
    return x2 * x2 * x;
}

fn texel_is_underwater(
    texel: vec2<i32>,
    inv_size: vec2<f32>,
    max_texel: vec2<i32>,
    inv_vp_up: vec4<f32>,
    inv_vp_w: vec4<f32>,
    max_under_h: f32,
    surface_depth: f32,
) -> bool {
    let clamped = clamp(texel, vec2<i32>(0), max_texel);
    let depth = textureLoad(scene_depth, clamped, 0);
    if (depth <= surface_depth) || (depth >= 1.0) {
        return false;
    }
    let uv = (vec2<f32>(clamped) + vec2<f32>(0.5)) * inv_size;
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let world_h = dot(ndc, inv_vp_up) / dot(ndc, inv_vp_w);
    return world_h < max_under_h;
}

// Validates that a refracted tap lands inside the viewport, behind the water surface, and below
// the water plane across its 2x2 bilinear footprint so foreground reeds/pillars and above-water
// rims never bleed into water.
fn valid_underwater_tap(
    uv: vec2<f32>,
    surface_pos: vec3<f32>,
    up: vec3<f32>,
    surface_depth: f32,
) -> vec4<f32> {
    if (uv.x < 0.001) || (uv.x > 0.999) || (uv.y < 0.001) || (uv.y > 0.999) {
        return vec4<f32>(0.0);
    }
    let size = vec2<f32>(textureDimensions(scene_depth));
    let inv_size = vec2<f32>(1.0) / size;
    let max_texel = vec2<i32>(size) - vec2<i32>(1);
    let base = vec2<i32>(floor(uv * size - vec2<f32>(0.5)));
    let inv_vp_up = vec4<f32>(
        dot(u.inv_view_proj[0].xyz, up),
        dot(u.inv_view_proj[1].xyz, up),
        dot(u.inv_view_proj[2].xyz, up),
        dot(u.inv_view_proj[3].xyz, up),
    );
    let inv_vp_w = vec4<f32>(
        u.inv_view_proj[0].w,
        u.inv_view_proj[1].w,
        u.inv_view_proj[2].w,
        u.inv_view_proj[3].w,
    );
    let max_under_h = dot(surface_pos, up) - 0.002;
    if !texel_is_underwater(base, inv_size, max_texel, inv_vp_up, inv_vp_w, max_under_h, surface_depth)
        || !texel_is_underwater(base + vec2<i32>(1, 0), inv_size, max_texel, inv_vp_up, inv_vp_w, max_under_h, surface_depth)
        || !texel_is_underwater(base + vec2<i32>(0, 1), inv_size, max_texel, inv_vp_up, inv_vp_w, max_under_h, surface_depth)
        || !texel_is_underwater(base + vec2<i32>(1, 1), inv_size, max_texel, inv_vp_up, inv_vp_w, max_under_h, surface_depth)
    {
        return vec4<f32>(0.0);
    }
    return scene_point(uv);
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
fn fs_main(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    var axis_x = u.axis_x.xyz;
    var axis_z = u.axis_z.xyz;
    var up = u.axis_y.xyz;
    if has_flag(16u) {
        axis_x = normalize(in.across);
        axis_z = normalize(in.along);
        up = normalize(cross(axis_z, axis_x));
    }
    let to_eye = u.camera_distortion.xyz - in.world_pos;
    let dist = length(to_eye);
    let view = to_eye / max(dist, 1e-6);
    let has_scene = has_flag(1u);
    let pixel_uv = in.clip_pos.xy / vec2<f32>(textureDimensions(scene_depth));
    let slope_full = ripple_slope(in.plane_pos);
    let anim_time = u.body_light.w;
    let caustics_strength = u.env.w;
    let foam_strength = u.background.w;
    let roughness = clamp(u.axis_y.w, 0.0, 1.0);
    let f0 = clamp(u.sun_dir_f0.w, 0.0, 1.0);
    let sun_dir = u.sun_dir_f0.xyz;
    //@hook:    // The hook already recoloured the images of the scene (`scene_color`, `reflection`), but not
    //@hook:    // the water's own light and tints.
    //@hook:    let hook_here = _relic_hook_at(in.world_pos);

    // Depth of the water under this fragment, and the shoreline fade it gives (above-water view).
    var shore = 1.0;
    var bed = vec4<f32>(0.0);
    var bed_depth = 0.0;
    if has_scene {
        bed = scene_point(pixel_uv);
        if front_facing && (bed.w > 0.5) {
            bed_depth = max(dot(in.world_pos - bed.xyz, up), 0.0);
            let softness = u.deep_shore.w;
            if softness > 1e-5 {
                shore = clamp(bed_depth / softness, 0.0, 1.0);
            }
        }
    }

    // Ripples flatten out towards the shore, where the water is a film.
    let slope = slope_full * shore;
    let normal = normalize(axis_x * slope.x + axis_z * slope.y + up);

    // Body light from sun, ambient, and environment map.
    var body_light = u.body_light.rgb;
    if has_flag(4u) {
        let dir = rotate_env_y(up, u.env.y, u.env.z);
        body_light += textureSampleLevel(environment, clamp_sampler, dir, 5.0).rgb * u.env.x;
    }

    // Underwater view: Snell's window inside the critical angle (48.6 deg) and Total Internal
    // Reflection (TIR) reflecting the underwater floor & caustics outside it.
    if !front_facing {
        let n_under = -normal;
        let cos_i = clamp(dot(n_under, view), 0.0, 1.0);
        let eta_uw = 1.333;
        let sin2_t = eta_uw * eta_uw * max(1.0 - cos_i * cos_i, 0.0);
        let k = 1.0 - sin2_t;
        let cos_t = sqrt(max(k, 0.0));
        let fresnel_uw = select(1.0, f0 + (1.0 - f0) * pow5(1.0 - cos_t), k > 0.0);
        let sigma = max(-log(clamp(u.shallow_clarity.rgb, vec3<f32>(0.04), vec3<f32>(0.98))), vec3<f32>(0.08));

        var window_lit = vec3<f32>(0.0);
        var window_seen = vec3<f32>(0.0);
        if k > 0.0 {
            let refr_air = normalize(refract(-view, n_under, eta_uw));
            let refr_strength = clamp(u.camera_distortion.w, 0.0, 1.0);
            let air_dir = normalize(mix(-view, refr_air, refr_strength));

            var sky_fallback = u.background.rgb;
            var sky_is_lit = false;
            if has_flag(4u) {
                let env_dir = rotate_env_y(air_dir, u.env.y, u.env.z);
                sky_fallback = textureSampleLevel(environment, clamp_sampler, env_dir, roughness * 3.0).rgb * u.env.x;
                sky_is_lit = true;
            } else {
                let sky_elev = clamp(dot(air_dir, up), 0.0, 1.0);
                sky_fallback = mix(
                    u.background.rgb * 1.15,
                    u.background.rgb * 0.78 + vec3<f32>(0.06, 0.14, 0.24),
                    sky_elev,
                );
            }
    //@hook:            sky_fallback = _relic_hook_sky(sky_fallback, air_dir);

            var scene_weight = 0.0;
            var scene_sky = vec3<f32>(0.0);
            if has_scene {
                let above_dist = select(24.0, clamp(distance(in.world_pos, bed.xyz), 0.5, 24.0), bed.w > 0.5);
                let sky_clip = u.view_proj * vec4<f32>(in.world_pos + air_dir * above_dist, 1.0);
                if sky_clip.w > 0.001 {
                    let sky_ndc = sky_clip.xy / sky_clip.w;
                    let sky_uv = vec2<f32>(sky_ndc.x * 0.5 + 0.5, 0.5 - sky_ndc.y * 0.5);
                    let edge = min(min(sky_uv.x, 1.0 - sky_uv.x), min(sky_uv.y, 1.0 - sky_uv.y));
                    if (edge > 0.002) && !has_foreground_in_quad(sky_uv, in.clip_pos.z) {
                        let sky_hit = scene_point(sky_uv);
                        if (sky_hit.w < 0.5) || (dot(sky_hit.xyz - in.world_pos, up) > -0.02) {
                            scene_sky = max(textureSampleLevel(scene_color, clamp_sampler, sky_uv, 0.0).rgb, vec3<f32>(0.0));
                            scene_weight = smoothstep(0.002, 0.08, edge);
                        }
                    }
                }
                if (scene_weight < 0.001) && !has_foreground_in_quad(pixel_uv, in.clip_pos.z) {
                    if (bed.w < 0.5) || (dot(bed.xyz - in.world_pos, up) > -0.02) {
                        scene_sky = max(textureSampleLevel(scene_color, clamp_sampler, pixel_uv, 0.0).rgb, vec3<f32>(0.0));
                        scene_weight = 1.0;
                    }
                }
            }

            if sky_is_lit {
                window_lit = sky_fallback * (1.0 - scene_weight);
                window_seen = scene_sky * scene_weight;
            } else {
                window_seen = mix(sky_fallback, scene_sky, scene_weight);
            }

            let sun_align = max(dot(air_dir, sun_dir), 0.0);
            let sa2 = sun_align * sun_align;
            let sa4 = sa2 * sa2;
            let sa12 = sa4 * sa4 * sa4;
            let sa24 = sa12 * sa12;
            let sa48 = sa24 * sa24;
            let sa96 = sa48 * sa48;
            let sun_glow = (sa96 * 1.4 + sa12 * 0.14)
                * smoothstep(0.0, 0.08, dot(sun_dir, up));
    //@hook:            window_lit += _relic_hook_sky(u.sun_flags.rgb * sun_glow, air_dir);
            window_lit += u.sun_flags.rgb * sun_glow; //@nohook
        }

        // Total Internal Reflection (TIR): reflect the underwater bed & caustics downward.
        let tir_dir = normalize(reflect(-view, n_under));
        let cam_depth = max(dot(in.world_pos - u.camera_distortion.xyz, up), 0.15);
        let est_floor_depth = max(cam_depth * 1.45, 1.25);
        let tir_down = max(-dot(tir_dir, up), 0.18);
        let tir_travel = min(est_floor_depth / tir_down, 8.0);
        let tir_floor_pos = in.world_pos + tir_dir * tir_travel;

        var tir_seen = vec3<f32>(0.0);
        var tir_screen_weight = 0.0;
        if has_scene {
            let tir_clip = u.view_proj * vec4<f32>(tir_floor_pos, 1.0);
            if tir_clip.w > 0.001 {
                let tir_ndc = tir_clip.xy / tir_clip.w;
                let tir_uv = vec2<f32>(tir_ndc.x * 0.5 + 0.5, 0.5 - tir_ndc.y * 0.5);
                let tir_edge = min(min(tir_uv.x, 1.0 - tir_uv.x), min(tir_uv.y, 1.0 - tir_uv.y));
                if tir_edge > 0.005 {
                    let tir_hit = scene_point(tir_uv);
                    if (tir_hit.w > 0.5) && (dot(in.world_pos - tir_hit.xyz, up) > 0.05) {
                        let floor_col = max(textureSampleLevel(scene_color, clamp_sampler, tir_uv, 0.0).rgb, vec3<f32>(0.0));
                        let hit_path = distance(in.world_pos, tir_hit.xyz) * u.shallow_clarity.w;
                        let hit_trans = exp(-hit_path * sigma * 0.95);
    //@hook:                        tir_seen = floor_col * _relic_hook_filter(hit_trans, hook_here);
                        tir_seen = floor_col * hit_trans; //@nohook
                        tir_screen_weight = smoothstep(0.005, 0.12, tir_edge);
                    }
                }
            }
        }
        let tir_trans = exp(-tir_travel * u.shallow_clarity.w * sigma * 0.95);
        var tir_floor_rad = u.shallow_clarity.rgb * body_light * 0.42;
        if caustics_strength > 0.0 {
            let c_tir = caustic_network(tir_floor_pos.xz + slope * 0.25, anim_time);
            tir_floor_rad += u.sun_flags.rgb * c_tir * caustics_strength * 0.22;
        }
        let tir_analytic = tir_floor_rad * tir_trans + u.deep_shore.rgb * body_light * (vec3<f32>(1.0) - tir_trans);
    //@hook:        let tir_lit = _relic_hook_grade(tir_analytic, hook_here) * (1.0 - tir_screen_weight);
        let tir_lit = tir_analytic * (1.0 - tir_screen_weight); //@nohook
        tir_seen *= tir_screen_weight;

        var lit_uw = window_lit * (1.0 - fresnel_uw) + tir_lit * fresnel_uw;
        if u.fog_hdr.w < 0.5 {
            let exp_s = select(-u.fog_hdr.w, 1.0, u.fog_hdr.w > -1e-4);
            lit_uw = tonemap_agx(max(lit_uw * exp_s, vec3<f32>(0.0)));
        }
        var rgb = lit_uw + window_seen * (1.0 - fresnel_uw) + tir_seen * fresnel_uw;

        // Spectral Beer-Lambert underwater absorption along the ray from surface to camera.
    //@hook:        let eye_trans = _relic_hook_filter(exp(-dist * u.shallow_clarity.w * sigma * 0.55), hook_here);
        let eye_trans = exp(-dist * u.shallow_clarity.w * sigma * 0.55); //@nohook
    //@hook:        var uw_scatter = _relic_hook_grade(u.deep_shore.rgb * body_light, hook_here);
        var uw_scatter = u.deep_shore.rgb * body_light; //@nohook
        if u.fog_hdr.w < 0.5 {
            let exp_s = select(-u.fog_hdr.w, 1.0, u.fog_hdr.w > -1e-4);
            uw_scatter = tonemap_agx(max(uw_scatter * exp_s, vec3<f32>(0.0)));
        }
        rgb = rgb * eye_trans + uw_scatter * (vec3<f32>(1.0) - eye_trans);
        return vec4<f32>(rgb, 1.0);
    }

    let ndotv = clamp(dot(normal, view), 0.0, 1.0);
    let fresnel = f0 + (1.0 - f0) * pow5(1.0 - ndotv);

    // The reflected ray never dips under the surface.
    var refl = reflect(-view, normal);
    let rise = dot(refl, up);
    if rise < 0.02 {
        refl = normalize(refl + up * (0.02 - rise));
    }

    // What the surface reflects: the mirrored scene, the environment, or the background.
    var seen_reflection = vec3<f32>(0.0);
    var lit_reflection = vec3<f32>(0.0);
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
    //@hook:        seen_reflection = _relic_hook_sky(u.background.rgb, refl);
        seen_reflection = u.background.rgb; //@nohook
    }

    // The sun's glitter on the rippled surface.
    let ndotl = dot(normal, sun_dir);
    var glitter = vec3<f32>(0.0);
    if ndotl > 0.0 {
        let half_dir = normalize(sun_dir + view);
        let alpha = max(roughness * roughness, 0.002);
        let ndoth = clamp(dot(normal, half_dir), 0.0, 1.0);
        let denom = ndoth * ndoth * (alpha * alpha - 1.0) + 1.0;
        let lobe = alpha * alpha / (3.14159265 * denom * denom);
        let f_half = f0 + (1.0 - f0) * pow5(1.0 - clamp(dot(half_dir, view), 0.0, 1.0));
        glitter = u.sun_flags.rgb * min(lobe * f_half * 0.25 / max(ndotv, 0.1), 64.0)
            * smoothstep(0.0, 0.05, dot(sun_dir, up));
    }

    // The body: analytic Snell's-law refraction through the water column with depth-aware
    // shoreline and foreground-occluder validation.
    var scattered = u.deep_shore.rgb * body_light;
    var seen_through = vec3<f32>(0.0);
    if has_scene {
        let refr_strength = clamp(u.camera_distortion.w, 0.0, 1.0);
        var uv = pixel_uv;
        var hit = bed;
        if (refr_strength > 0.001) && (bed.w > 0.5) {
            let water_depth = max(dot(in.world_pos - bed.xyz, up), 0.0);
            let snell_dir = refract(-view, normal, 1.0 / 1.333);
            let refr_dir = normalize(mix(-view, snell_dir, refr_strength));
            let down_cos = max(-dot(refr_dir, up), 0.15);
            let d0 = min(water_depth, 8.0);
            let uv0 = screen_uv(in.world_pos + refr_dir * (d0 / down_cos));
            let hit0 = valid_underwater_tap(uv0, in.world_pos, up, in.clip_pos.z);
            if hit0.w > 0.5 {
                uv = uv0;
                hit = hit0;
                let d1 = min(max(dot(in.world_pos - hit0.xyz, up), 0.0), 8.0);
                let uv1 = screen_uv(in.world_pos + refr_dir * (mix(d0, d1, 0.5) / down_cos));
                let hit1 = valid_underwater_tap(uv1, in.world_pos, up, in.clip_pos.z);
                if hit1.w > 0.5 {
                    uv = uv1;
                    hit = hit1;
                }
            } else {
                let uv_half = mix(pixel_uv, uv0, 0.5);
                let hit_half = valid_underwater_tap(uv_half, in.world_pos, up, in.clip_pos.z);
                if hit_half.w > 0.5 {
                    uv = uv_half;
                    hit = hit_half;
                }
            }
        }
        if hit.w > 0.5 {
            let ray_dist = distance(in.world_pos, hit.xyz);
            let path = ray_dist * u.shallow_clarity.w;
            let behind = max(textureSampleLevel(scene_color, clamp_sampler, uv, 0.0).rgb, vec3<f32>(0.0));
            if caustics_strength > 0.0 {
                // Depth-based Beer-Lambert spectral absorption (red attenuates faster than blue/green).
                let sigma = max(-log(clamp(u.shallow_clarity.rgb, vec3<f32>(0.04), vec3<f32>(0.98))), vec3<f32>(0.08));
    //@hook:                let transmittance = _relic_hook_filter(exp(-path * sigma * 1.15), hook_here);
                let transmittance = exp(-path * sigma * 1.15); //@nohook
                let hit_depth = max(dot(in.world_pos - hit.xyz, up), 0.0);
                // Project dual-layer animated Voronoi caustics along the sun ray onto the submerged bed.
                let sun_elev = max(dot(sun_dir, up), 0.2);
                let proj_xz = hit.xz - sun_dir.xz * (hit_depth / sun_elev) * 0.45 + slope * 0.15;
                let c_r = caustic_network(proj_xz + vec2<f32>(0.015, 0.0), anim_time);
                let c_g = caustic_network(proj_xz, anim_time);
                let c_b = caustic_network(proj_xz - vec2<f32>(0.015, 0.01), anim_time);
                let depth_fade = smoothstep(0.0, 0.14, hit_depth) * exp(-path * 0.35);
                let caustic_rgb = vec3<f32>(c_r, c_g, c_b) * u.sun_flags.rgb * caustics_strength * depth_fade * 0.55;
    //@hook:                seen_through = (behind + _relic_hook(caustic_rgb, hit.xyz)) * transmittance;
                seen_through = (behind + caustic_rgb) * transmittance; //@nohook
                scattered *= vec3<f32>(1.0) - transmittance;
            } else {
                let clear = exp(-path);
                let tint = mix(u.shallow_clarity.rgb, vec3<f32>(1.0), exp(-path * 4.0));
    //@hook:                seen_through = behind * _relic_hook_filter(tint, hook_here) * clear;
                seen_through = behind * tint * clear; //@nohook
                scattered *= 1.0 - clear;
            }
        }
    }

    // Radiance the water adds takes the target's highlight roll-off; what it shows of the
    // scene already has.
    var lit = lit_reflection * fresnel + glitter + scattered * (1.0 - fresnel);
    //@hook:    lit = _relic_hook_grade(lit, hook_here);
    if u.fog_hdr.w < 0.5 {
        let exp_s = select(-u.fog_hdr.w, 1.0, u.fog_hdr.w > -1e-4);
        lit = tonemap_agx(max(lit * exp_s, vec3<f32>(0.0)));
    }
    var rgb = lit + seen_reflection * fresnel + seen_through * (1.0 - fresnel);

    // Depth-based animated shoreline contact foam where shallow water meets geometry.
    var foam_mask = 0.0;
    if has_scene && (bed.w > 0.5) && (foam_strength > 0.0) {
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
    //@hook:            foam_lit = _relic_hook_grade(foam_lit, hook_here);
            if u.fog_hdr.w < 0.5 {
                let exp_s = select(-u.fog_hdr.w, 1.0, u.fog_hdr.w > -1e-4);
                foam_lit = tonemap_agx(max(foam_lit * exp_s, vec3<f32>(0.0)));
            }
            rgb = mix(rgb, foam_lit, foam_mask);
        }
    }

    let fog_range = u.size_fog.w;
    if fog_range > 0.0001 {
        let fog = clamp((dist - u.size_fog.z) / fog_range, 0.0, 1.0);
    //@hook:        rgb = mix(rgb, _relic_hook_grade(u.fog_hdr.rgb, hook_here), fog);
        rgb = mix(rgb, u.fog_hdr.rgb, fog); //@nohook
    }
    let effective_shore = clamp(shore + foam_mask * 0.85, 0.0, 1.0);
    if has_scene && (effective_shore < 1.0) {
        let dry = textureSampleLevel(scene_color, clamp_sampler, pixel_uv, 0.0).rgb;
        rgb = mix(dry, rgb, effective_shore);
    }
    return vec4<f32>(rgb, 1.0);
}
"#;
