//! WGSL shader for screen-space projected [`DecalPass`](super::DecalPass) volumes.

/// Vertex and fragment shaders (`fs_main` for standard albedo decals, `fs_weathering` for
/// porosity & wetness weathering decals) for oriented unit-cube (`[-0.5, 0.5]^3`) projected
/// decals.
///
/// Renders unit-cube backfaces (`CullMode::Front`, `depth_compare: GreaterEqual`, depth-write off),
/// reconstructs world-space position and surface normal from the copied scene depth buffer,
/// transforms into decal box local space, clips outside `[-0.5, 0.5]^3`, applies smooth depth-edge
/// and grazing-angle (`normal_fade`) falloffs, and optionally perturbs the shading normal with a
/// tangent-space `normal_map`.
///
/// - `fs_main` (`BlendState::ALPHA_BLENDING`): paints lit decal albedo + specular over the surface.
/// - `fs_weathering` (`BlendState::PREMULTIPLIED_ALPHA_BLENDING`): darkens porous underlying
///   albedo without overwriting its texture, lowers effective roughness for GGX wet specular and
///   grazing Fresnel sky sheen, and supports optional stain / moss / grime tinting.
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
    // xyz = unit world-space +X tangent axis, w = 1.0 if normal_map is bound else 0.0.
    tangent_x: vec4<f32>,
    // x = porosity, y = stain_opacity, z = normal_scale, w = 1.0 for Weathering else 0.0.
    weathering: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: DecalUniforms;
@group(0) @binding(1) var scene_depth: texture_depth_2d;
@group(0) @binding(2) var albedo_map: texture_2d<f32>;
@group(0) @binding(3) var albedo_sampler: sampler;
@group(0) @binding(4) var normal_map: texture_2d<f32>;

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

fn perturb_decal_normal(surf_n: vec3<f32>, nrm_rgb: vec3<f32>, mask: f32) -> vec3<f32> {
    if (u.tangent_x.w < 0.5 || u.weathering.z <= 1e-4) {
        return surf_n;
    }
    let t_raw = u.tangent_x.xyz - surf_n * dot(surf_n, u.tangent_x.xyz);
    let t_len = length(t_raw);
    if (t_len <= 1e-5) {
        return surf_n;
    }
    let t = t_raw / t_len;
    let b = normalize(cross(surf_n, t));
    let scale = u.weathering.z * mask;
    let ts = vec3<f32>(
        (nrm_rgb.x * 2.0 - 1.0) * scale,
        (nrm_rgb.y * 2.0 - 1.0) * scale,
        max(nrm_rgb.z * 2.0 - 1.0, 1e-3),
    );
    return normalize(t * ts.x - b * ts.y + surf_n * ts.z);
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
    let nrm_tex = textureSample(normal_map, albedo_sampler, uv);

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

    let shaded_n = perturb_decal_normal(surf_n, nrm_tex.rgb, alpha);
    let wetness = u.sun_dir_wetness.w;
    let albedo = tex.rgb * u.color_opacity.rgb * mix(1.0, 0.55, wetness);

    // Direct sun + hemisphere/ambient shading so projected decals integrate with scene lighting.
    let ndotl = max(dot(shaded_n, u.sun_dir_wetness.xyz), 0.0);
    let hemi_t = shaded_n.y * 0.5 + 0.5;
    let ambient = mix(u.ambient_ground.rgb, u.ambient_sky.rgb, hemi_t);
    let direct = u.sun_color_rough.rgb * ndotl;

    let rough = select(mix(0.85, 0.12, wetness), u.sun_color_rough.w, u.sun_color_rough.w >= 0.0);
    let view_vec = normalize(u.camera_hdr.xyz - world_pos);
    let half_vec = normalize(view_vec + u.sun_dir_wetness.xyz);
    let ndoth = max(dot(shaded_n, half_vec), 0.0);
    let spec_pow = mix(96.0, 8.0, rough * rough);
    let spec_strength = mix(0.02, 0.22, wetness) * (1.0 - rough * 0.75);
    let spec = u.sun_color_rough.rgb * (pow(ndoth, spec_pow) * spec_strength * ndotl);

    var color = albedo * (ambient + direct) + spec;

    if (u.fog_range.x > 0.0) {
        let dist = length(u.camera_hdr.xyz - world_pos);
        let fog_t = clamp((dist - u.fog_color_start.w) / u.fog_range.x, 0.0, 1.0);
        color = mix(color, u.fog_color_start.rgb, fog_t);
    }

    //@hook:    color = _relic_hook(color, world_pos);
    if (u.camera_hdr.w < 0.5) {
        color = filmic_tonemap(color);
    }

    return vec4<f32>(color, alpha);
}

// Premultiplied-alpha weathering & wetness decal (`dst_new = src.rgb + dst.rgb * (1 - src.a)`).
// Darkens porous underlying albedo via `src.a` without overwriting its texture, adds roughness-
// lowered GGX wet specular + grazing Fresnel sky sheen + optional normal perturbation, and blends
// an optional translucent stain / moss / grime tint via `stain_opacity`.
@fragment
fn fs_weathering(in: VertOut) -> @location(0) vec4<f32> {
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
    let nrm_tex = textureSample(normal_map, albedo_sampler, uv);

    if (depth >= 0.999999) {
        discard;
    }

    let a = abs(local);
    if (a.x > 0.5 || a.y > 0.5 || a.z > 0.5) {
        discard;
    }

    let raw_n = cross(dpdy_w, dpdx_w);
    let n_len = length(raw_n);
    let surf_n = select(u.proj_axis.xyz, raw_n / max(n_len, 1e-12), n_len > 1e-10);

    let z_fade = 1.0 - smoothstep(0.38, 0.5, a.z);
    let nf = u.proj_axis.w;
    let cos_angle = abs(dot(surf_n, u.proj_axis.xyz));
    let fade_lo = nf * 0.5;
    let fade_hi = min(fade_lo + 0.35, 0.99);
    let angle_fade = select(1.0, smoothstep(fade_lo, fade_hi, cos_angle), nf > 0.0001);

    var mask = clamp(tex.a * u.color_opacity.w * z_fade * angle_fade, 0.0, 1.0);
    if (u.fog_range.x > 0.0) {
        let dist = length(u.camera_hdr.xyz - world_pos);
        let fog_t = clamp((dist - u.fog_color_start.w) / u.fog_range.x, 0.0, 1.0);
        mask *= (1.0 - fog_t);
    }
    if (mask <= 0.001) {
        discard;
    }

    let shaded_n = perturb_decal_normal(surf_n, nrm_tex.rgb, mask);
    let wetness = u.sun_dir_wetness.w;
    let porosity = u.weathering.x;
    let stain_opacity = u.weathering.y;

    // Porosity albedo darkening: darkens underlying surface via (1 - darken) in hardware blend.
    let darken = clamp(mask * porosity * mix(0.35, 0.72, wetness), 0.0, 0.82);
    let stain_alpha = clamp(mask * stain_opacity, 0.0, 0.92);
    let out_alpha = clamp(darken + stain_alpha * (1.0 - darken), 0.0, 0.95);

    let sun_dir = u.sun_dir_wetness.xyz;
    let ndotl = max(dot(shaded_n, sun_dir), 0.0);
    let hemi_t = shaded_n.y * 0.5 + 0.5;
    let ambient = mix(u.ambient_ground.rgb, u.ambient_sky.rgb, hemi_t);
    let direct = u.sun_color_rough.rgb * ndotl;

    // Optional tinted stain / moss / grime deposit blended without full opaque overwrite.
    let stain_albedo = tex.rgb * u.color_opacity.rgb * mix(1.0, 0.58, wetness * porosity);
    //@hook:    let stain_lit = stain_albedo * (ambient + direct);
    let stain_lit = stain_albedo * (ambient + direct) * stain_alpha; //@nohook

    // Roughness lowering -> GGX wet direct specular + grazing Fresnel sky sheen.
    let rough = select(mix(0.45, 0.05, wetness), u.sun_color_rough.w, u.sun_color_rough.w >= 0.0);
    let view_vec = normalize(u.camera_hdr.xyz - world_pos);
    let half_vec = normalize(view_vec + sun_dir);
    let ndotv = max(dot(shaded_n, view_vec), 0.001);
    let ndoth = max(dot(shaded_n, half_vec), 0.0);
    let alpha_r = max(rough * rough, 0.0025);
    let a2 = alpha_r * alpha_r;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / (3.14159265 * denom * denom);
    let f0_wet = mix(0.025, 0.055, wetness);
    let one_minus_v = clamp(1.0 - ndotv, 0.0, 1.0);
    let fresnel = f0_wet + (1.0 - f0_wet) * pow(one_minus_v, 5.0);
    let spec_direct = u.sun_color_rough.rgb * (d_ggx * fresnel * 0.25 * ndotl * wetness);

    let refl_n = reflect(-view_vec, shaded_n);
    let refl_sky = mix(u.ambient_ground.rgb, u.ambient_sky.rgb, clamp(refl_n.y * 0.5 + 0.5, 0.0, 1.0));
    let smoothness = 1.0 - rough;
    let env_sheen = refl_sky * (fresnel * wetness * smoothness * smoothness * 0.85);

    //@hook:    // Recoloured before they are weighted by what they cover, or a hook that is not linear would
    //@hook:    // change the coverage.
    //@hook:    let hook_here = _relic_hook_at(world_pos);
    //@hook:    var add_rgb = _relic_hook_grade(spec_direct + env_sheen, hook_here) * mask
    //@hook:        + _relic_hook_grade(stain_lit, hook_here) * stain_alpha;
    var add_rgb = (spec_direct + env_sheen) * mask + stain_lit; //@nohook
    if (u.camera_hdr.w < 0.5) {
        add_rgb = filmic_tonemap(add_rgb);
    }

    return vec4<f32>(add_rgb, out_alpha);
}
"#;
