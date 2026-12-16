//! WGSL shader for screen-space projected [`DecalPass`](super::DecalPass) volumes.

/// Vertex and fragment shader for oriented unit-cube (`[-0.5, 0.5]^3`) projected decals.
///
/// Renders unit-cube backfaces (`CullMode::Front`, `depth_compare: GreaterEqual`, depth-write off),
/// reconstructs world-space position and surface normal from the copied scene depth buffer,
/// transforms into decal box local space, clips outside `[-0.5, 0.5]^3`, applies smooth depth-edge
/// and grazing-angle (`normal_fade`) falloffs, shades with scene directional + ambient/hemisphere
/// lighting and optional wetness sheen, and alpha-blends onto the target color buffer.
pub(super) const DECAL_WGSL: &str = r#"
struct DecalUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    inv_model: mat4x4<f32>,
    // xyz = unit world-space +Z projection axis, w = normal_fade in [0, 1].
    proj_axis: vec4<f32>,
    // rgb = linear tint multiplier, w = opacity in [0, 1].
    color_opacity: vec4<f32>,
    // xyz = camera eye world position, w = 1.0 if HDR target else 0.0.
    camera_hdr: vec4<f32>,
    // xyz = unit direction toward sun, w = wetness in [0, 1].
    sun_dir_wetness: vec4<f32>,
    // rgb = sun linear radiance, w = explicit roughness in [0, 1] or < 0 if unset.
    sun_color_rough: vec4<f32>,
    // rgb = sky/ambient linear radiance.
    ambient_sky: vec4<f32>,
    // rgb = ground/ambient linear radiance.
    ambient_ground: vec4<f32>,
    // rgb = linear fog color, w = fog start distance.
    fog_color_start: vec4<f32>,
    // x = fog range (far - near; 0 disables fog).
    fog_range: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: DecalUniforms;
@group(0) @binding(1) var scene_depth: texture_depth_2d;
@group(0) @binding(2) var albedo_map: texture_2d<f32>;
@group(0) @binding(3) var albedo_sampler: sampler;

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
};

// 36 CCW outward-wound vertices of the unit cube [-0.5, 0.5]^3.
// Rendered with CullMode::Front so only backfaces are rasterized (works when the camera is
// outside or inside the decal volume).
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertOut {
    var cube = array<vec3<f32>, 36>(
        // +Z face
        vec3<f32>(-0.5, -0.5,  0.5), vec3<f32>( 0.5, -0.5,  0.5), vec3<f32>( 0.5,  0.5,  0.5),
        vec3<f32>(-0.5, -0.5,  0.5), vec3<f32>( 0.5,  0.5,  0.5), vec3<f32>(-0.5,  0.5,  0.5),
        // -Z face
        vec3<f32>( 0.5, -0.5, -0.5), vec3<f32>(-0.5, -0.5, -0.5), vec3<f32>(-0.5,  0.5, -0.5),
        vec3<f32>( 0.5, -0.5, -0.5), vec3<f32>(-0.5,  0.5, -0.5), vec3<f32>( 0.5,  0.5, -0.5),
        // +X face
        vec3<f32>( 0.5, -0.5,  0.5), vec3<f32>( 0.5, -0.5, -0.5), vec3<f32>( 0.5,  0.5, -0.5),
        vec3<f32>( 0.5, -0.5,  0.5), vec3<f32>( 0.5,  0.5, -0.5), vec3<f32>( 0.5,  0.5,  0.5),
        // -X face
        vec3<f32>(-0.5, -0.5, -0.5), vec3<f32>(-0.5, -0.5,  0.5), vec3<f32>(-0.5,  0.5,  0.5),
        vec3<f32>(-0.5, -0.5, -0.5), vec3<f32>(-0.5,  0.5,  0.5), vec3<f32>(-0.5,  0.5, -0.5),
        // +Y face
        vec3<f32>(-0.5,  0.5,  0.5), vec3<f32>( 0.5,  0.5,  0.5), vec3<f32>( 0.5,  0.5, -0.5),
        vec3<f32>(-0.5,  0.5,  0.5), vec3<f32>( 0.5,  0.5, -0.5), vec3<f32>(-0.5,  0.5, -0.5),
        // -Y face
        vec3<f32>(-0.5, -0.5, -0.5), vec3<f32>( 0.5, -0.5, -0.5), vec3<f32>( 0.5, -0.5,  0.5),
        vec3<f32>(-0.5, -0.5, -0.5), vec3<f32>( 0.5, -0.5,  0.5), vec3<f32>(-0.5, -0.5,  0.5),
    );
    let world = u.model * vec4<f32>(cube[vi], 1.0);
    var out: VertOut;
    out.clip_pos = u.view_proj * world;
    return out;
}

fn filmic_tonemap(c: vec3<f32>) -> vec3<f32> {
    let x = max(c, vec3<f32>(0.0));
    return (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
}

@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(scene_depth));
    let texel = clamp(
        vec2<i32>(in.clip_pos.xy),
        vec2<i32>(0),
        vec2<i32>(dims) - vec2<i32>(1),
    );
    let depth = textureLoad(scene_depth, texel, 0);
    let uv_screen = in.clip_pos.xy / dims;
    let ndc = vec4<f32>(uv_screen.x * 2.0 - 1.0, 1.0 - uv_screen.y * 2.0, depth, 1.0);
    let wp4 = u.inv_view_proj * ndc;
    let world_pos = wp4.xyz / wp4.w;

    // Derivatives and textureSample must execute in uniform control flow before any discard.
    let dpdx_w = dpdx(world_pos);
    let dpdy_w = dpdy(world_pos);

    let local = (u.inv_model * vec4<f32>(world_pos, 1.0)).xyz;
    let uv = clamp(vec2<f32>(local.x + 0.5, 0.5 - local.y), vec2<f32>(0.0), vec2<f32>(1.0));
    let tex = textureSample(albedo_map, albedo_sampler, uv);

    if (depth >= 0.999999) {
        discard;
    }

    let a = abs(local);
    if (a.x > 0.5 || a.y > 0.5 || a.z > 0.5) {
        discard;
    }

    // Reconstruct outward surface normal from screen-space derivatives of world position.
    let raw_n = cross(dpdy_w, dpdx_w);
    let n_len = length(raw_n);
    let surf_n = select(u.proj_axis.xyz, raw_n / max(n_len, 1e-12), n_len > 1e-10);

    // Smoothly fade near the front/back faces of the projection box and at grazing angles.
    let z_fade = 1.0 - smoothstep(0.38, 0.5, a.z);
    let nf = u.proj_axis.w;
    let cos_angle = abs(dot(surf_n, u.proj_axis.xyz));
    let fade_lo = nf * 0.5;
    let fade_hi = min(fade_lo + 0.35, 0.99);
    let angle_fade = select(1.0, smoothstep(fade_lo, fade_hi, cos_angle), nf > 0.0001);

    let alpha = clamp(tex.a * u.color_opacity.w * z_fade * angle_fade, 0.0, 1.0);
    if (alpha <= 0.001) {
        discard;
    }

    let wetness = u.sun_dir_wetness.w;
    let albedo = tex.rgb * u.color_opacity.rgb * mix(1.0, 0.55, wetness);

    // Direct sun + hemisphere/ambient shading so projected decals integrate with scene lighting.
    let ndotl = max(dot(surf_n, u.sun_dir_wetness.xyz), 0.0);
    let hemi_t = surf_n.y * 0.5 + 0.5;
    let ambient = mix(u.ambient_ground.rgb, u.ambient_sky.rgb, hemi_t);
    let direct = u.sun_color_rough.rgb * ndotl;

    let rough = select(mix(0.85, 0.12, wetness), u.sun_color_rough.w, u.sun_color_rough.w >= 0.0);
    let view_vec = normalize(u.camera_hdr.xyz - world_pos);
    let half_vec = normalize(view_vec + u.sun_dir_wetness.xyz);
    let ndoth = max(dot(surf_n, half_vec), 0.0);
    let spec_pow = mix(96.0, 8.0, rough * rough);
    let spec_strength = mix(0.02, 0.22, wetness) * (1.0 - rough * 0.75);
    let spec = u.sun_color_rough.rgb * (pow(ndoth, spec_pow) * spec_strength * ndotl);

    var color = albedo * (ambient + direct) + spec;

    if (u.fog_range.x > 0.0) {
        let dist = length(u.camera_hdr.xyz - world_pos);
        let fog_t = clamp((dist - u.fog_color_start.w) / u.fog_range.x, 0.0, 1.0);
        color = mix(color, u.fog_color_start.rgb, fog_t);
    }

    if (u.camera_hdr.w < 0.5) {
        color = filmic_tonemap(color);
    }

    return vec4<f32>(color, alpha);
}
"#;
