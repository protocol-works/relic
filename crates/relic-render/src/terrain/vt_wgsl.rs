//! WGSL shader source for Clipmap Virtual Terrain & Slope-Adaptive Triplanar Stratified Cliffs.
//!
//! 100% portable across `wgpu::Features::empty()`, `wgpu::Limits::downlevel_defaults()`, Metal,
//! Vulkan, DirectX 12, and `wasm32` WebGPU:
//! - Selects the finest toroidal clipmap ring covering each fragment's world XZ position with
//!   smooth Hermite cross-ring blending and single-tap hardware `AddressMode::Repeat` filtering.
//! - On steep slopes (`1.0 - geom_n.y > triplanar_slope_start`), smoothly blends in **world-space
//!   XY + ZY triplanar stratified cliff projection** (sedimentary horizontal benches, warm iron
//!   sandstone / dolomite mineral bands, offset masonry-style vertical block joints, isotropic
//!   rock grain, and analytic 3D strata normal perturbation) — eliminating vertical UV stretching!
//! - Supports `TerrainVtDebugMode` diagnostic overlays (`Shaded`, `ClipmapRings`, `TriplanarBlend`).

pub(crate) const TERRAIN_VT_WGSL: &str = r#"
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

struct TerrainVtUniforms {
    ring_center_extent: array<vec4<f32>, 6>,
    vt_params: vec4<f32>,
    triplanar_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: TerrainUniforms;
@group(0) @binding(1) var height_tex: texture_2d<f32>;
@group(0) @binding(2) var shadow_atlas: texture_depth_2d;
@group(0) @binding(3) var shadow_sampler: sampler_comparison;
@group(0) @binding(4) var height_sampler: sampler;
@group(0) @binding(5) var slope_tex: texture_2d<f32>;
@group(0) @binding(6) var<uniform> vt: TerrainVtUniforms;
@group(0) @binding(7) var vt_albedo_tex: texture_2d_array<f32>;
@group(0) @binding(8) var vt_normal_tex: texture_2d_array<f32>;
@group(0) @binding(9) var vt_sampler: sampler;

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
    let d0 = 32.0;
    let h0 = sample_height_norm(world_pos.xz + step_dir * d0) * max_h;
    let v0 = clamp(1.0 - (h0 - (world_pos.y + d0 * tan_elev)) * 0.075, 0.0, 1.0);
    let d1 = 165.0;
    let h1 = sample_height_norm(world_pos.xz + step_dir * d1) * max_h;
    let v1 = clamp(1.0 - (h1 - (world_pos.y + d1 * tan_elev)) * 0.032, 0.0, 1.0);
    return min(v0, v1);
}

struct VtSample {
    albedo_rough: vec4<f32>,
    normal_decal_ao: vec4<f32>,
    finest_level: i32,
    ring_blend: f32,
    ring_uv: vec2<f32>,
};

fn evaluate_fallback_splat(xz: vec2<f32>, h_norm: f32, slope: f32) -> vec4<f32> {
    let w_macro = sin(xz.x * 0.017 + xz.y * 0.011)
        + 0.65 * sin(xz.y * 0.029 - xz.x * 0.019 + 1.7)
        + 0.42 * sin(xz.x * 0.043 + xz.y * 0.037 + 3.1);
    let macro_n = clamp(0.5 + 0.22 * w_macro, 0.0, 1.0);
    let sandline = u.palette_sand.w;
    let snowline = u.palette_grass.w;
    let rock_slope = u.palette_rock.w;

    let sand_w = 1.0 - smoothstep(sandline - 0.04, sandline + 0.06, h_norm + (macro_n - 0.5) * 0.04);
    var albedo = mix(u.palette_grass.rgb * mix(0.78, 1.22, macro_n), u.palette_sand.rgb, sand_w);
    var roughness = mix(0.84, 0.88, sand_w);

    let scree_bias = smoothstep(snowline - 0.22, snowline + 0.08, h_norm) * 0.22;
    let rock_w = smoothstep(rock_slope - 0.10, rock_slope + 0.14, slope + scree_bias);
    albedo = mix(albedo, u.palette_rock.rgb * mix(0.82, 1.16, macro_n), rock_w);
    roughness = mix(roughness, 0.90, rock_w);

    let snow_alt = smoothstep(snowline - 0.08, snowline + 0.10, h_norm + (macro_n - 0.5) * 0.11);
    let snow_slope = 1.0 - smoothstep(rock_slope + 0.08, rock_slope + 0.34, slope);
    let snow_w = snow_alt * snow_slope;
    albedo = mix(albedo, u.palette_snow.rgb, snow_w);
    roughness = mix(roughness, 0.44, snow_w);
    return vec4<f32>(albedo, roughness);
}

fn sample_clipmap_vt(xz: vec2<f32>, h_norm: f32, slope: f32) -> VtSample {
    let levels = clamp(i32(vt.vt_params.x + 0.5), 0, 6);
    let fallback_alb = evaluate_fallback_splat(xz, h_norm, slope);
    let fallback_nrm = vec4<f32>(0.5, 0.5, 0.0, 0.94);

    var res: VtSample;
    res.albedo_rough = fallback_alb;
    res.normal_decal_ao = fallback_nrm;
    res.finest_level = levels;
    res.ring_blend = 0.0;
    res.ring_uv = vec2<f32>(0.0, 0.0);

    for (var level: i32 = 0; level < levels; level = level + 1) {
        let ring = vt.ring_center_extent[level];
        let cheb = max(abs(xz.x - ring.x), abs(xz.y - ring.y));
        let half_ext = ring.w;
        if (cheb < half_ext) {
            let uv0 = xz * ring.z;
            let alb0 = textureSampleLevel(vt_albedo_tex, vt_sampler, uv0, level, 0.0);
            let nrm0 = textureSampleLevel(vt_normal_tex, vt_sampler, uv0, level, 0.0);
            let blend_t = smoothstep(half_ext * 0.80, half_ext, cheb);

            var alb = alb0;
            var nrm = nrm0;
            if (blend_t > 0.001) {
                if (level + 1 < levels) {
                    let next_ring = vt.ring_center_extent[level + 1];
                    let next_cheb = max(abs(xz.x - next_ring.x), abs(xz.y - next_ring.y));
                    if (next_cheb < next_ring.w) {
                        let uv1 = xz * next_ring.z;
                        let alb1 = textureSampleLevel(vt_albedo_tex, vt_sampler, uv1, level + 1, 0.0);
                        let nrm1 = textureSampleLevel(vt_normal_tex, vt_sampler, uv1, level + 1, 0.0);
                        alb = mix(alb0, alb1, blend_t);
                        nrm = mix(nrm0, nrm1, blend_t);
                    } else {
                        alb = mix(alb0, fallback_alb, blend_t);
                        nrm = mix(nrm0, fallback_nrm, blend_t);
                    }
                } else {
                    alb = mix(alb0, fallback_alb, blend_t);
                    nrm = mix(nrm0, fallback_nrm, blend_t);
                }
            }
            res.albedo_rough = alb;
            res.normal_decal_ao = nrm;
            res.finest_level = level;
            res.ring_blend = blend_t;
            res.ring_uv = uv0;
            break;
        }
    }
    return res;
}

struct CliffPlaneSample {
    albedo: vec3<f32>,
    roughness: f32,
    ao: f32,
    d_horiz: f32,
    d_vert: f32,
};

// Evaluates organic stratified canyon/mesa sedimentary beds, mineral bands, aperiodic erosion
// fractures, isotropic rock grain, and analytic 2D relief derivatives on one vertical projection
// plane (`uv.x` = horizontal world metres, `uv.y` = vertical elevation world metres).
fn sample_triplanar_cliff_plane(uv: vec2<f32>, base_rock: vec3<f32>) -> CliffPlaneSample {
    // Multi-wave geological dip & fold warp along horizontal coordinate (zero periodic grid).
    let fold = 2.6 * sin(uv.x * 0.017 + 0.6)
        + 1.15 * sin(uv.x * 0.043 - 1.2)
        + 0.45 * sin(uv.x * 0.113 + 2.1);
    let yw = uv.y + fold;

    // Aperiodic incommensurate sedimentary strata harmonics (20 m formations -> 1.3 m ledges).
    let s_form = sin(yw * 0.31 + 0.4);
    let s_major = sin(yw * 0.79 + 0.35 * sin(uv.x * 0.037));
    let c_major = cos(yw * 0.79 + 0.35 * sin(uv.x * 0.037));
    let s_med = sin(yw * 1.93 + 1.1 + 0.55 * sin(uv.x * 0.079 - 0.8));
    let c_med = cos(yw * 1.93 + 1.1 + 0.55 * sin(uv.x * 0.079 - 0.8));
    let s_ledge = sin(yw * 4.65 + 2.3 + 0.40 * sin(uv.x * 0.163));
    let c_ledge = cos(yw * 4.65 + 2.3 + 0.40 * sin(uv.x * 0.163));

    // Aperiodic natural vertical/diagonal erosion chutes & rock fissures (no regular brick grid).
    let chute_wave = 0.52 * sin(uv.x * 0.067 + uv.y * 0.019 + 0.5)
        + 0.31 * sin(uv.x * 0.173 - uv.y * 0.053 + 2.4)
        + 0.17 * sin(uv.x * 0.419 + uv.y * 0.137 + 4.1);
    let fissure = smoothstep(0.58, 0.92, abs(chute_wave));
    let d_chute = cos(uv.x * 0.173 - uv.y * 0.053 + 2.4) * 0.22
        + cos(uv.x * 0.419 + uv.y * 0.137 + 4.1) * 0.18;

    // Fine isotropic 2D rock grain (`0.35 m`..`0.8 m` scale across both axes).
    let grain = 0.5
        + 0.26 * sin(uv.x * 2.7 + uv.y * 2.3)
        + 0.24 * sin(uv.x * 6.9 - uv.y * 6.1 + 1.9);

    // Rich mineral strata palette: warm iron-oxide terracotta, golden sandstone, pale dolomite, dark shale.
    let terracotta = base_rock * vec3<f32>(1.36, 0.86, 0.62);
    let warm_sandstone = base_rock * vec3<f32>(1.24, 1.04, 0.80);
    let pale_dolomite = base_rock * vec3<f32>(1.22, 1.19, 1.12);
    let dark_shale = base_rock * vec3<f32>(0.52, 0.55, 0.62);

    var rock_col = mix(warm_sandstone, terracotta, clamp(0.5 + 0.5 * s_form, 0.0, 1.0));
    let shale_band = smoothstep(0.30, 0.88, -s_major);
    rock_col = mix(rock_col, dark_shale, shale_band * 0.72);
    let dolomite_ledge = smoothstep(0.38, 0.90, s_med);
    rock_col = mix(rock_col, pale_dolomite, dolomite_ledge * 0.58);

    // Crisp horizontal sedimentary bedding recesses & natural fissure shadowing.
    let ledge_shade = mix(0.66, 1.18, 0.5 + 0.5 * s_ledge);
    let grain_shade = mix(0.88, 1.12, grain);
    let fissure_shade = 1.0 - 0.36 * fissure;
    rock_col = rock_col * (ledge_shade * grain_shade * fissure_shade);

    let ao = clamp((0.80 + 0.20 * (0.5 + 0.5 * s_med)) * (1.0 - 0.34 * fissure), 0.28, 1.0);
    let roughness = clamp(0.88 - 0.14 * dolomite_ledge + 0.08 * fissure, 0.55, 0.98);

    // Analytic relief gradient for crisp sunlit horizontal rock shelves & natural erosion gullies.
    let d_vert = c_major * 0.22 + c_med * 0.30 + c_ledge * 0.26;
    let d_horiz = d_chute * (0.35 + 0.65 * fissure) + 0.09 * cos(uv.x * 2.7 + uv.y * 2.3);

    var out: CliffPlaneSample;
    out.albedo = rock_col;
    out.roughness = roughness;
    out.ao = ao;
    out.d_horiz = d_horiz;
    out.d_vert = d_vert;
    return out;
}

fn ring_debug_color(level: i32) -> vec3<f32> {
    if (level == 0) {
        return vec3<f32>(0.10, 0.78, 0.36); // Emerald (Ring 0 finest)
    }
    if (level == 1) {
        return vec3<f32>(0.08, 0.62, 0.94); // Cyan (Ring 1)
    }
    if (level == 2) {
        return vec3<f32>(0.96, 0.62, 0.07); // Amber (Ring 2)
    }
    if (level == 3) {
        return vec3<f32>(0.84, 0.26, 0.92); // Magenta (Ring 3)
    }
    return vec3<f32>(0.36, 0.44, 0.58); // Outer macro fallback
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let max_h = u.terrain_params.w;
    let eps = u.heightmap_dims.w;
    let xz = in.world_pos.xz;

    let uv = (xz - u.terrain_params.xy) * u.terrain_params.z + vec2<f32>(0.5, 0.5);
    let uv_c = clamp(uv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0));
    let dims = u.heightmap_dims.xy;
    let slope_uv = (uv_c * (dims - vec2<f32>(1.0, 1.0)) + vec2<f32>(0.5, 0.5)) / dims;
    let grad = textureSampleLevel(slope_tex, height_sampler, slope_uv, 0.0).xy;
    let dhdx = grad.x * max_h;
    let dhdz = grad.y * max_h;
    let geom_n = normalize(vec3<f32>(-dhdx, eps, -dhdz));

    let h_norm = clamp(in.norm_height, 0.0, 1.0);
    let slope = clamp(1.0 - geom_n.y, 0.0, 1.0);

    // 1. Sample camera-centered toroidal Clipmap Virtual Texture stack (planar XZ + baked decals).
    let vt_s = sample_clipmap_vt(xz, h_norm, slope);
    var albedo = vt_s.albedo_rough.rgb;
    var roughness = vt_s.albedo_rough.a;
    let vt_dn = (vt_s.normal_decal_ao.xy * 2.0 - vec2<f32>(1.0, 1.0)) * 0.42;
    let decal_mask = vt_s.normal_decal_ao.z;
    var ao = vt_s.normal_decal_ao.w;
    var n = normalize(geom_n + vec3<f32>(vt_dn.x, 0.0, vt_dn.y));

    // 2. Slope-adaptive world-space XY + ZY Triplanar Stratified Cliff Projection.
    let raw_tri = clamp((slope - vt.triplanar_params.y) * vt.triplanar_params.w, 0.0, 1.0);
    let smooth_tri = raw_tri * raw_tri * (3.0 - 2.0 * raw_tri);
    // Engineered road/plaza decals remain crisp across moderate grades while vertical cliffs take full triplanar strata.
    let decal_hold = decal_mask * (1.0 - smoothstep(0.58, 0.84, slope));
    let tri_w = select(
        0.0,
        clamp(smooth_tri * (1.0 - 0.78 * decal_hold), 0.0, 1.0),
        vt.triplanar_params.x > 0.5,
    );

    var wx_tri = 0.5;
    if (tri_w > 0.001 || vt.vt_params.w > 1.5) {
        let ax = pow(abs(geom_n.x), 4.0);
        let az = pow(abs(geom_n.z), 4.0);
        let xz_sum = max(ax + az, 1e-5);
        wx_tri = ax / xz_sum;
        let wz_tri = az / xz_sum;

        if (tri_w > 0.001) {
            let p_zy = sample_triplanar_cliff_plane(vec2<f32>(in.world_pos.z, in.world_pos.y), u.palette_rock.rgb);
            let p_xy = sample_triplanar_cliff_plane(vec2<f32>(in.world_pos.x, in.world_pos.y), u.palette_rock.rgb);

            let cliff_albedo = p_zy.albedo * wx_tri + p_xy.albedo * wz_tri;
            let cliff_rough = p_zy.roughness * wx_tri + p_xy.roughness * wz_tri;
            let cliff_ao = p_zy.ao * wx_tri + p_xy.ao * wz_tri;

            // ZY plane horizontal axis is Z, vertical is Y; XY plane horizontal axis is X, vertical is Y.
            let cliff_pert = vec3<f32>(
                p_xy.d_horiz * wz_tri,
                p_zy.d_vert * wx_tri + p_xy.d_vert * wz_tri,
                p_zy.d_horiz * wx_tri,
            );
            let cliff_n = normalize(geom_n + cliff_pert * 0.65);

            albedo = mix(albedo, cliff_albedo, tri_w);
            roughness = mix(roughness, cliff_rough, tri_w);
            ao = mix(ao, cliff_ao, tri_w);
            n = normalize(mix(n, cliff_n, tri_w));
        }
    }

    let sun_dir = normalize(u.sun_dir_intensity.xyz);
    let view_vec = u.camera_pos_time.xyz - in.world_pos;
    let view_dist = length(view_vec);
    let v = view_vec / max(view_dist, 1e-4);

    // 3. Diagnostic visualizations (`1` = ClipmapRings, `2` = TriplanarBlend).
    let debug_mode = i32(vt.vt_params.w + 0.5);
    if (debug_mode == 1) {
        let levels = clamp(i32(vt.vt_params.x + 0.5), 0, 6);
        let c0 = ring_debug_color(vt_s.finest_level);
        let c1 = ring_debug_color(min(vt_s.finest_level + 1, levels));
        var dbg = mix(c0, c1, vt_s.ring_blend);

        if (vt_s.finest_level < levels) {
            let res_f = max(vt.vt_params.y, 64.0);
            let wrapped = fract(vt_s.ring_uv);
            // 16x16 virtual block grid per ring (32x32 texel blocks at R=512).
            let block_f = fract(wrapped * 16.0);
            let block_line = step(0.93, max(block_f.x, block_f.y));
            dbg = mix(dbg, dbg * 1.45 + vec3<f32>(0.10), block_line * 0.45);

            // Bright white/gold toroidal wraparound axis hairlines (`px == 0` or `pz == 0`).
            let wrap_dist = min(min(wrapped.x, 1.0 - wrapped.x), min(wrapped.y, 1.0 - wrapped.y));
            let wrap_line = 1.0 - smoothstep(0.0, 2.2 / res_f, wrap_dist);
            dbg = mix(dbg, vec3<f32>(1.0, 0.96, 0.78), wrap_line * 0.85);
        }
        // Highlight baked decals inside the rings so roads/craters remain clearly readable.
        dbg = mix(dbg, dbg * 0.55 + vec3<f32>(0.95, 0.92, 0.82) * 0.45, decal_mask * 0.55);
        let shade = 0.36 + 0.64 * max(dot(n, sun_dir), 0.0);
        var out_col = dbg * shade * ao;
        if (u.sun_color_hdr.w < 0.5) {
            out_col = out_col / (out_col + vec3<f32>(1.0));
        }
        return vec4<f32>(out_col, 1.0);
    }

    if (debug_mode == 2) {
        // Cool sapphire/teal planar XZ (tri_w = 0) -> warm gold transition -> coral/crimson XY/ZY triplanar cliffs (tri_w = 1).
        let planar_col = mix(vec3<f32>(0.08, 0.36, 0.78), vec3<f32>(0.12, 0.74, 0.68), decal_mask);
        let mid_gold = vec3<f32>(0.98, 0.78, 0.14);
        let cliff_xy = vec3<f32>(0.98, 0.40, 0.10);
        let cliff_zy = vec3<f32>(0.90, 0.14, 0.34);
        let cliff_col = mix(cliff_xy, cliff_zy, wx_tri);
        let low_half = clamp(tri_w * 2.0, 0.0, 1.0);
        let high_half = clamp(tri_w * 2.0 - 1.0, 0.0, 1.0);
        let heat = select(mix(planar_col, mid_gold, low_half), mix(mid_gold, cliff_col, high_half), tri_w > 0.5);
        let shade = 0.34 + 0.66 * max(dot(n, sun_dir), 0.0);
        var out_col = heat * shade * ao;
        if (u.sun_color_hdr.w < 0.5) {
            out_col = out_col / (out_col + vec3<f32>(1.0));
        }
        return vec4<f32>(out_col, 1.0);
    }

    // 4. Full Cook-Torrance GGX PBR lighting + CSM + horizon self-shadow + aerial perspective.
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

        let shadow_csm = evaluate_sun_shadow(in.world_pos, geom_n, sun_dir, view_dist);
        let shadow_ridge = evaluate_terrain_self_shadow(in.world_pos, sun_dir, max_h);
        direct = (diffuse + spec) * sun_radiance * ndl * (shadow_csm * shadow_ridge);
    }

    let sky_t = n.y * 0.5 + 0.5;
    let hemi = mix(u.hemi_ground_env.rgb, u.hemi_sky_int.rgb, sky_t) * u.hemi_sky_int.w;
    let ambient = u.ambient_color_int.rgb * u.ambient_color_int.w;
    let env_fill = mix(vec3<f32>(0.07, 0.08, 0.09), vec3<f32>(0.22, 0.34, 0.56), sky_t)
        * (0.38 * u.hemi_ground_env.w);
    let indirect = albedo * (ambient + hemi + env_fill) * ao;

    var color = direct + indirect;

    let fog_near = u.fog_color_near.w;
    let fog_far = u.fog_far_atmo.x;
    if (fog_far > fog_near && fog_far > 0.0) {
        let fog_t = smoothstep(fog_near, fog_far, view_dist);
        color = mix(color, u.fog_color_near.rgb, fog_t);
    } else if (u.fog_far_atmo.y > 0.5) {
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
