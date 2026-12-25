//! WGSL shader source for GPU Geometry Clipmaps / CDLOD terrain rendering.
//!
//! Portable across `wgpu::Features::empty()` and `wgpu::Limits::downlevel_defaults()`:
//! samples 16-bit heights packed into `Rg8Unorm` via `textureLoad` + manual bilinear
//! interpolation in both vertex and fragment shaders, morphs ring boundaries smoothly
//! onto coarser rings without T-junctions or popping, reads central-difference slopes from an
//! `Rg16Float` texture (eight bits would step the normal by degrees on tall terrain) and adds
//! procedural rock/grass micro-detail, shades with Cook-Torrance GGX PBR +
//! slope/altitude biome splatting + CSM shadow sampling + aerial perspective / distance fog.

pub(super) const TERRAIN_WGSL: &str = r#"
struct ShadowSlot {
    light_view_proj: mat4x4<f32>,
    atlas_rect_bias: vec4<f32>,
};

struct TerrainUniforms {
    view_proj: mat4x4<f32>,
    camera_pos_time: vec4<f32>,
    terrain_params: vec4<f32>,
    heightmap_dims: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color_hdr: vec4<f32>,
    ambient_color_int: vec4<f32>,
    hemi_sky_int: vec4<f32>,
    hemi_ground_env: vec4<f32>,
    fog_color_near: vec4<f32>,
    fog_far_atmo: vec4<f32>,
    palette_sand: vec4<f32>,
    palette_grass: vec4<f32>,
    palette_rock: vec4<f32>,
    palette_snow: vec4<f32>,
    csm_splits: vec4<f32>,
    shadow_slots: array<ShadowSlot, 4>,
};

@group(0) @binding(0) var<uniform> u: TerrainUniforms;
@group(0) @binding(1) var height_tex: texture_2d<f32>;
@group(0) @binding(2) var shadow_atlas: texture_depth_2d;
@group(0) @binding(3) var shadow_sampler: sampler_comparison;
@group(0) @binding(4) var height_sampler: sampler;
// Slope along X and Z: normalized height per `heightmap_dims.w` world units.
@group(0) @binding(5) var slope_tex: texture_2d<f32>;

struct VertexIn {
    @location(0) grid_xz: vec2<f32>,
    @location(1) origin_scale: vec4<f32>,
    @location(2) morph_params: vec4<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) norm_height: f32,
};

fn decode_height_texel(coord: vec2<i32>, dims_max: vec2<i32>) -> f32 {
    let c = clamp(coord, vec2<i32>(0, 0), dims_max);
    let texel = textureLoad(height_tex, c, 0);
    return (texel.r * 65280.0 + texel.g * 255.0) * (1.0 / 65535.0);
}

fn sample_height_norm(world_xz: vec2<f32>) -> f32 {
    let uv = (world_xz - u.terrain_params.xy) * u.terrain_params.z + vec2<f32>(0.5, 0.5);
    let uv_c = clamp(uv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0));
    let max_f = u.heightmap_dims.xy - vec2<f32>(1.0, 1.0);
    let max_i = vec2<i32>(max_f);
    let g = uv_c * max_f;
    let p0 = vec2<i32>(floor(g));
    let f = g - floor(g);
    let h00 = decode_height_texel(p0, max_i);
    let h10 = decode_height_texel(p0 + vec2<i32>(1, 0), max_i);
    let h01 = decode_height_texel(p0 + vec2<i32>(0, 1), max_i);
    let h11 = decode_height_texel(p0 + vec2<i32>(1, 1), max_i);
    let top = mix(h00, h10, f.x);
    let bot = mix(h01, h11, f.x);
    return mix(top, bot, f.y);
}

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    let snap_xz = in.origin_scale.xy;
    let cell_size = in.origin_scale.z;
    let world_xz_raw = snap_xz + in.grid_xz * cell_size;

    var world_xz = world_xz_raw;
    if (in.morph_params.z < 0.5) {
        let cam_xz = u.camera_pos_time.xz;
        let dist = max(abs(world_xz_raw.x - cam_xz.x), abs(world_xz_raw.y - cam_xz.y));
        let morph = clamp((dist - in.morph_params.x) * in.morph_params.y, 0.0, 1.0);
        // snap_xz is snapped to 2 * cell_size, so local grid parity matches world grid parity.
        let parity = abs(in.grid_xz - floor(in.grid_xz * 0.5) * 2.0);
        world_xz = world_xz_raw - parity * (morph * cell_size);
    }

    let h_norm = sample_height_norm(world_xz);
    let world_y = h_norm * u.terrain_params.w;
    let world_pos = vec3<f32>(world_xz.x, world_y, world_xz.y);

    var out: VertexOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.norm_height = h_norm;
    return out;
}

fn sample_shadow_slot(slot: ShadowSlot, world_pos: vec3<f32>, normal: vec3<f32>, sun_dir: vec3<f32>) -> f32 {
    let ndl = max(dot(normal, sun_dir), 0.0);
    let normal_off = normal * (0.04 + 0.12 * (1.0 - ndl));
    let clip = slot.light_view_proj * vec4<f32>(world_pos + normal_off, 1.0);
    if (abs(clip.w) < 1e-6) {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let depth = ndc.z - slot.atlas_rect_bias.w;
    let in_bounds = uv.x >= 0.002 && uv.x <= 0.998 && uv.y >= 0.002 && uv.y <= 0.998 && depth >= 0.0 && depth <= 1.0;
    let atlas_uv = slot.atlas_rect_bias.xy + clamp(uv, vec2<f32>(0.002), vec2<f32>(0.998)) * slot.atlas_rect_bias.z;
    let texel = 1.0 / max(u.fog_far_atmo.w, 1.0);
    let s0 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, atlas_uv, depth);
    let s1 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, atlas_uv + vec2<f32>(texel, 0.0), depth);
    let s2 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, atlas_uv - vec2<f32>(texel, 0.0), depth);
    let s3 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, atlas_uv + vec2<f32>(0.0, texel), depth);
    let s4 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, atlas_uv - vec2<f32>(0.0, texel), depth);
    let pcf = (s0 * 2.0 + s1 + s2 + s3 + s4) * (1.0 / 6.0);
    return select(1.0, pcf, in_bounds);
}

fn evaluate_sun_shadow(world_pos: vec3<f32>, normal: vec3<f32>, sun_dir: vec3<f32>, view_dist: f32) -> f32 {
    let count = i32(u.fog_far_atmo.z + 0.5);
    if (count <= 0) {
        return 1.0;
    }
    if (count == 1 || view_dist <= u.csm_splits.x) {
        return sample_shadow_slot(u.shadow_slots[0], world_pos, normal, sun_dir);
    }
    if (count == 2 || view_dist <= u.csm_splits.y) {
        return sample_shadow_slot(u.shadow_slots[1], world_pos, normal, sun_dir);
    }
    if (count == 3 || view_dist <= u.csm_splits.z) {
        return sample_shadow_slot(u.shadow_slots[2], world_pos, normal, sun_dir);
    }
    if (view_dist <= u.csm_splits.w) {
        return sample_shadow_slot(u.shadow_slots[3], world_pos, normal, sun_dir);
    }
    return 1.0;
}

fn evaluate_terrain_self_shadow(world_pos: vec3<f32>, sun_dir: vec3<f32>, max_h: f32) -> f32 {
    if (sun_dir.y <= 0.02 || max_h <= 0.01) {
        return 1.0;
    }
    let xz_len = max(length(sun_dir.xz), 1e-4);
    let step_dir = sun_dir.xz / xz_len;
    let tan_elev = sun_dir.y / xz_len;
    // 2 bilinear horizon checks along the sun ray eliminate 4m texel stair-stepping on ridge shadows.
    let d0 = 32.0;
    let h0 = sample_height_norm(world_pos.xz + step_dir * d0) * max_h;
    let v0 = clamp(1.0 - (h0 - (world_pos.y + d0 * tan_elev)) * 0.075, 0.0, 1.0);
    let d1 = 165.0;
    let h1 = sample_height_norm(world_pos.xz + step_dir * d1) * max_h;
    let v1 = clamp(1.0 - (h1 - (world_pos.y + d1 * tan_elev)) * 0.032, 0.0, 1.0);
    return min(v0, v1);
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let max_h = u.terrain_params.w;
    let eps = u.heightmap_dims.w;
    let xz = in.world_pos.xz;

    // One hardware-bilinear tap. Samples lie on the terrain's borders, texels half a texel inside.
    let uv = (xz - u.terrain_params.xy) * u.terrain_params.z + vec2<f32>(0.5, 0.5);
    let uv_c = clamp(uv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0));
    let dims = u.heightmap_dims.xy;
    let slope_uv = (uv_c * (dims - vec2<f32>(1.0, 1.0)) + vec2<f32>(0.5, 0.5)) / dims;
    let grad = textureSampleLevel(slope_tex, height_sampler, slope_uv, 0.0).xy;
    let dhdx = grad.x * max_h;
    let dhdz = grad.y * max_h;
    let n = normalize(vec3<f32>(-dhdx, eps, -dhdz));

    let view_vec = u.camera_pos_time.xyz - in.world_pos;
    let view_dist = length(view_vec);
    let v = view_vec / max(view_dist, 1e-4);

    // Aperiodic 3-wave rotated macro/micro variation (0 hash lookups, no orthogonal waffle grid).
    let w_macro = sin(xz.x * 0.017 + xz.y * 0.011)
        + 0.65 * sin(xz.y * 0.029 - xz.x * 0.019 + 1.7)
        + 0.42 * sin(xz.x * 0.043 + xz.y * 0.037 + 3.1);
    let macro_n = clamp(0.5 + 0.22 * w_macro, 0.0, 1.0);
    let w_micro = sin(xz.x * 0.13 + xz.y * 0.09)
        + 0.72 * sin(xz.y * 0.21 - xz.x * 0.14 + 2.3)
        + 0.48 * sin(xz.x * 0.31 + xz.y * 0.23 + 0.9);
    let micro_n = clamp(0.5 + 0.20 * w_micro, 0.0, 1.0);
    let strata = 0.5 + 0.5 * sin(in.world_pos.y * 0.42 + macro_n * 4.0);

    // Altitude / slope biome splatting: sand -> grass -> rock -> snow.
    let h_norm = clamp(in.norm_height, 0.0, 1.0);
    let slope = clamp(1.0 - n.y, 0.0, 1.0);

    let sandline = u.palette_sand.w;
    let snowline = u.palette_grass.w;
    let rock_slope = u.palette_rock.w;

    let sand_base = u.palette_sand.rgb * (0.86 + 0.28 * micro_n);
    let grass_base = u.palette_grass.rgb * mix(0.76, 1.24, macro_n * 0.65 + micro_n * 0.35);
    let rock_base = u.palette_rock.rgb * mix(0.70, 1.26, strata * 0.55 + micro_n * 0.45);
    let snow_base = u.palette_snow.rgb * (0.94 + 0.08 * micro_n);

    // Sand on low valley floor, transitioning smoothly to alpine grass.
    let sand_w = 1.0 - smoothstep(sandline - 0.04, sandline + 0.06, h_norm + (macro_n - 0.5) * 0.04);
    var albedo = mix(grass_base, sand_base, sand_w);
    var roughness = mix(0.84, 0.88, sand_w);

    // Rock on steep cliffs and high alpine scree.
    let scree_bias = smoothstep(snowline - 0.22, snowline + 0.08, h_norm) * 0.22;
    let rock_w = smoothstep(rock_slope - 0.10, rock_slope + 0.14, slope + scree_bias + (macro_n - 0.5) * 0.08);
    albedo = mix(albedo, rock_base, rock_w);
    roughness = mix(roughness, 0.90, rock_w);

    // Snow above snowline, shedding off very steep cliff faces.
    let snow_alt = smoothstep(snowline - 0.08, snowline + 0.10, h_norm + (macro_n - 0.5) * 0.11);
    let snow_slope = 1.0 - smoothstep(rock_slope + 0.06, rock_slope + 0.32, slope);
    let snow_w = snow_alt * snow_slope;
    albedo = mix(albedo, snow_base, snow_w);
    roughness = mix(roughness, 0.44, snow_w);

    // Cook-Torrance GGX direct sun lighting.
    let sun_dir = normalize(u.sun_dir_intensity.xyz);
    let sun_radiance = u.sun_color_hdr.rgb * u.sun_dir_intensity.w;
    let ndl = max(dot(n, sun_dir), 0.0);
    var direct = vec3<f32>(0.0);
    if (ndl > 0.001) {
        let ndv = max(dot(n, v), 0.001);
        let h_vec = normalize(sun_dir + v);
        let ndh = max(dot(n, h_vec), 0.0);
        let vdh = max(dot(v, h_vec), 0.0);

        let a = roughness * roughness;
        let a2 = a * a;
        let d_denom = ndh * ndh * (a2 - 1.0) + 1.0;
        let ndf = a2 / max(3.14159265 * d_denom * d_denom, 1e-5);
        let k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
        let gv = ndv / (ndv * (1.0 - k) + k);
        let gl = ndl / (ndl * (1.0 - k) + k);
        let f0 = vec3<f32>(0.04, 0.04, 0.04);
        let one_m = 1.0 - vdh;
        let one_m2 = one_m * one_m;
        let fresnel = f0 + (vec3<f32>(1.0) - f0) * (one_m2 * one_m2 * one_m);
        let spec = (ndf * gv * gl * fresnel) / max(4.0 * ndv * ndl, 1e-4);
        let kd = vec3<f32>(1.0) - fresnel;
        let diffuse = kd * albedo * (1.0 / 3.14159265);

        let shadow_csm = evaluate_sun_shadow(in.world_pos, n, sun_dir, view_dist);
        let shadow_ridge = evaluate_terrain_self_shadow(in.world_pos, sun_dir, max_h);
        direct = (diffuse + spec) * sun_radiance * ndl * (shadow_csm * shadow_ridge);
    }

    // Indirect skylight: ambient + hemisphere sky/ground bounce.
    let sky_t = n.y * 0.5 + 0.5;
    let hemi = mix(u.hemi_ground_env.rgb, u.hemi_sky_int.rgb, sky_t) * u.hemi_sky_int.w;
    let ambient = u.ambient_color_int.rgb * u.ambient_color_int.w;
    let env_fill = mix(vec3<f32>(0.07, 0.08, 0.09), vec3<f32>(0.22, 0.34, 0.56), sky_t)
        * (0.38 * u.hemi_ground_env.w);
    let indirect = albedo * (ambient + hemi + env_fill);

    var color = direct + indirect;

    // Distance fog / atmospheric aerial perspective.
    let fog_near = u.fog_color_near.w;
    let fog_far = u.fog_far_atmo.x;
    if (fog_far > fog_near && fog_far > 0.0) {
        let fog_t = smoothstep(fog_near, fog_far, view_dist);
        color = mix(color, u.fog_color_near.rgb, fog_t);
    } else if (u.fog_far_atmo.y > 0.5) {
        // Subtle Rayleigh/Mie horizon haze when AtmosphereConfig is active without explicit Fog.
        let sun_align = max(dot(-v, sun_dir), 0.0);
        let haze_base = mix(vec3<f32>(0.38, 0.54, 0.80), u.sun_color_hdr.rgb * 0.92, pow(sun_align, 5.0) * 0.52);
        let height_atten = exp(-max(in.world_pos.y, 0.0) * 0.0026);
        let aerial_t = clamp((1.0 - exp(-view_dist * 0.00032 * height_atten)) * 0.72, 0.0, 0.72);
        color = mix(color, haze_base, aerial_t);
    }

    //@hook:    color = _relic_hook(color, in.world_pos);
    if (u.sun_color_hdr.w < 0.5) {
        color = color / (color + vec3<f32>(1.0));
    }
    return vec4<f32>(color, 1.0);
}
"#;
