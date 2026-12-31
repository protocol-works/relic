//! WGSL shared by the instanced, VAT, and skinned mesh shaders for reading the shadow atlas:
//! 9-tap IGN-rotated Poisson-disk PCF on one slot, optional IGN-rotated PCSS contact-hardening
//! blocker search (`shadow_light_radius > 0.0`, zero cost when `0.0`), cross-faded cascade
//! selection for cascaded directional lights, and single-tile dual-hemisphere octahedral sampling
//! for omnidirectional point lights.
//!
//! The chunk relies on the including module for `ShadowSlot`, the uniform block `u` (its
//! `shadows`, `shadow_pcss_radii`, and `counts` fields), `shadow_atlas`, and `shadow_sampler`.
//!
//! A shadow map only records the casters inside its light-space box, so a receiver the box does
//! not cover is decided by which side of the box it lies on:
//!
//! - **Beyond the far side** (`ndc.z > 1`): behind everything the map saw along its light ray,
//!   so it is compared at the far plane. Under a recorded caster it is shadowed; under an empty
//!   column it is lit. Treating it as lit instead lets the sun through any roof the box holds
//!   but the floor below falls out of.
//! - **In front of the near side** (`ndc.z < 0`): ahead of every recorded caster, so it is lit.
//! - **Beside the box** (outside the tile in `x` or `y`): the map holds nothing about its light
//!   ray, so it is lit. The box has to reach the receivers for their shadows to show.

macro_rules! shadow_sampling_head_wgsl {
    () => {
        r#"
const SHADOW_POISSON_8: array<vec2<f32>, 8> = array<vec2<f32>, 8>(
    vec2<f32>(-0.7071,  0.2929),
    vec2<f32>( 0.2588,  0.9659),
    vec2<f32>( 0.8660, -0.1500),
    vec2<f32>(-0.2929, -0.8485),
    vec2<f32>(-0.3827,  0.7239),
    vec2<f32>( 0.5412,  0.3827),
    vec2<f32>( 0.3536, -0.6830),
    vec2<f32>(-0.8365, -0.3536),
);

const CSM_EDGE_MIN: f32 = 0.02;
const CSM_BLEND_END: f32 = 0.06;
// Inverse of the default normal offset (0.015 world units).
const CSM_OFFSET_PER_TEXEL: f32 = 66.6667;

// Index the uniform array directly. A 16-way `switch` returning the 80-byte slot by value is
// accepted everywhere but makes browser WebGPU (Tint -> MSL) shade shadowed fragments ~6x slower.
fn get_shadow_slot(idx: u32) -> ShadowSlot {
    return u.shadows[min(idx, 15u)];
}

fn get_shadow_pcss_radius(idx: u32) -> f32 {
    let clamped = min(idx, 15u);
    return u.shadow_pcss_radii[(clamped >> 2u)][(clamped & 3u)];
}

fn shadow_ign_cs(frag_xy: vec2<f32>) -> vec2<f32> {
    let px = floor(frag_xy);
    let ign = fract(52.9829189 * fract(0.06711056 * px.x + 0.00583715 * px.y));
    let angle = ign * TAU;
    return vec2<f32>(cos(angle), sin(angle));
}

fn sample_pcss_penumbra_radius(
    base_uv: vec2<f32>,
    uv_min: vec2<f32>,
    uv_max: vec2<f32>,
    tile_size: vec2<f32>,
    ref_depth: f32,
    atlas_dim: f32,
    cs: vec2<f32>,
    pcss_radius: f32,
    min_radius: vec2<f32>,
) -> vec2<f32> {
    let atlas_max_i = max(i32(atlas_dim) - 1, 0);
    let search_uv = tile_size * pcss_radius;
    var blocker_sum = 0.0;
    var blocker_count = 0.0;
    for (var bi: u32 = 0u; bi < 8u; bi = bi + 1u) {
        let off = SHADOW_POISSON_8[bi];
        let rot = vec2<f32>(off.x * cs.x - off.y * cs.y, off.x * cs.y + off.y * cs.x);
        let buv = clamp(base_uv + rot * search_uv, uv_min, uv_max);
        let texel = clamp(
            vec2<i32>(buv * atlas_dim),
            vec2<i32>(0),
            vec2<i32>(atlas_max_i),
        );
        let d_occ = textureLoad(shadow_atlas, texel, 0);
        if d_occ < ref_depth {
            blocker_sum += d_occ;
            blocker_count += 1.0;
        }
    }
    if blocker_count == 0.0 {
        return vec2<f32>(-1.0);
    }
    let avg_blocker = blocker_sum / blocker_count;
    let penumbra = clamp(
        (ref_depth - avg_blocker) / max(avg_blocker, 0.05),
        0.0,
        1.0,
    );
    return max(min_radius, search_uv * penumbra);
}

// 9-tap IGN-rotated Poisson PCF on an already-projected tile UV (`local_uv` in `[0..1]^2`,
// `ndc_z >= 0`) with precomputed `(inv_atlas, cos(angle), sin(angle))`.
fn sample_shadow_projected_pcf_cs(
    tile_min: vec2<f32>,
    tile_size: vec2<f32>,
    depth_bias: f32,
    local_uv: vec2<f32>,
    ndc_z: f32,
    ndotl: f32,
    atlas_dim: f32,
    inv_atlas: f32,
    cs: vec2<f32>,
    pcss_radius: f32,
) -> f32 {
    let base_uv = tile_min + local_uv * tile_size;
    let half_texel = 0.5 * inv_atlas;
    let uv_min = tile_min + vec2<f32>(half_texel);
    let uv_max = tile_min + tile_size - vec2<f32>(half_texel);
    let slope_bias = depth_bias * (1.0 + 1.5 * (1.0 - ndotl));
    let ref_depth = clamp(ndc_z - slope_bias, 0.0, 1.0);

    // Negative `pcss_radius` encodes lower ShadowQuality tiers:
    // `-2.0` (`<= -1.5`) = 1-tap hardware bilinear comparison (no IGN/trig, no PCSS),
    // `-1.0` (`< -0.5`)  = 4-tap IGN-rotated Poisson PCF (no PCSS).
    if pcss_radius <= -1.5 {
        return textureSampleCompareLevel(
            shadow_atlas,
            shadow_sampler,
            clamp(base_uv, uv_min, uv_max),
            ref_depth,
        );
    }

    if pcss_radius < -0.5 {
        let rx = 1.2 * inv_atlas;
        let ux = vec2<f32>(cs.x * rx, cs.y * rx);
        let uy = vec2<f32>(-cs.y * rx, cs.x * rx);
        let tap1 = clamp(base_uv - 0.7071 * ux + 0.2929 * uy, uv_min, uv_max);
        let tap2 = clamp(base_uv + 0.2588 * ux + 0.9659 * uy, uv_min, uv_max);
        let tap3 = clamp(base_uv + 0.8660 * ux - 0.1500 * uy, uv_min, uv_max);
        let tap4 = clamp(base_uv - 0.2929 * ux - 0.8485 * uy, uv_min, uv_max);
        let sum = textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap1, ref_depth)
            + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap2, ref_depth)
            + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap3, ref_depth)
            + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap4, ref_depth);
        return sum * 0.25;
    }

    var pcf_radius = vec2<f32>(1.35 * inv_atlas);
    if pcss_radius > 0.0 {
        pcf_radius = sample_pcss_penumbra_radius(
            base_uv, uv_min, uv_max, tile_size, ref_depth, atlas_dim, cs, pcss_radius, pcf_radius,
        );
        if pcf_radius.x < 0.0 {
            return 1.0;
        }
    }

    let ux = vec2<f32>(cs.x * pcf_radius.x, cs.y * pcf_radius.y);
    let uy = vec2<f32>(-cs.y * pcf_radius.x, cs.x * pcf_radius.y);
    let tap2 = clamp(base_uv + 0.2588 * ux + 0.9659 * uy, uv_min, uv_max);
    let tap7 = clamp(base_uv + 0.3536 * ux - 0.6830 * uy, uv_min, uv_max);
    let tap8 = clamp(base_uv - 0.8365 * ux - 0.3536 * uy, uv_min, uv_max);
    let sum3 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap2, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap7, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap8, ref_depth);
    if ((pcss_radius <= 0.0) && ((sum3 <= 0.0) || (sum3 >= 3.0))) {
        return select(0.0, 1.0, sum3 >= 1.5);
    }
    let tap0 = clamp(base_uv, uv_min, uv_max);
    let tap1 = clamp(base_uv - 0.7071 * ux + 0.2929 * uy, uv_min, uv_max);
    let tap3 = clamp(base_uv + 0.8660 * ux - 0.1500 * uy, uv_min, uv_max);
    let tap4 = clamp(base_uv - 0.2929 * ux - 0.8485 * uy, uv_min, uv_max);
    let tap5 = clamp(base_uv - 0.3827 * ux + 0.7239 * uy, uv_min, uv_max);
    let tap6 = clamp(base_uv + 0.5412 * ux + 0.3827 * uy, uv_min, uv_max);

    let sum = sum3
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap0, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap1, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap3, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap4, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap5, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap6, ref_depth);
    return sum * (1.0 / 9.0);
}

// 9-tap IGN-rotated Poisson PCF on an already-projected tile UV (`local_uv` in `[0..1]^2`,
// `ndc_z >= 0`), with opt-in PCSS contact-hardening blocker search when `pcss_radius > 0.0`
// (zero extra taps or ALU when `pcss_radius == 0.0`). Shared by single-map, octahedral point,
// and cascaded directional shadows.
fn sample_shadow_projected_pcf(
    tile_min: vec2<f32>,
    tile_size: vec2<f32>,
    depth_bias: f32,
    local_uv: vec2<f32>,
    ndc_z: f32,
    ndotl: f32,
    frag_xy: vec2<f32>,
    pcss_radius: f32,
) -> f32 {
    let atlas_dim = max(u.counts.z, 1.0);
    let inv_atlas = 1.0 / atlas_dim;
    var cs = vec2<f32>(1.0, 0.0);
    if pcss_radius > -1.5 {
        cs = shadow_ign_cs(frag_xy);
    }
    return sample_shadow_projected_pcf_cs(
        tile_min,
        tile_size,
        depth_bias,
        local_uv,
        ndc_z,
        ndotl,
        atlas_dim,
        inv_atlas,
        cs,
        pcss_radius,
    );
}

// Fraction of light reaching `offset_pos` through shadow slot `slot_idx` using precomputed
// `(atlas_dim, inv_atlas, cs)` so fragments receiving multiple shadows evaluate `shadow_ign_cs`
// and `1.0 / atlas_dim` once.
fn sample_shadow_slot_at_cs(
    slot_idx: u32,
    offset_pos: vec3<f32>,
    ndotl: f32,
    atlas_dim: f32,
    inv_atlas: f32,
    cs: vec2<f32>,
) -> f32 {
    let shadow_count = u32(u.counts.y);
    if slot_idx >= shadow_count {
        return 1.0;
    }
    let slot = get_shadow_slot(slot_idx);
    if slot.atlas_rect_bias.z <= 0.0 {
        return 1.0;
    }
    let clip = slot.light_view_proj * vec4<f32>(offset_pos, 1.0);
    if clip.w <= 1e-6 {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    let local_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if local_uv.x < 0.0 || local_uv.x > 1.0 || local_uv.y < 0.0 || local_uv.y > 1.0
        || ndc.z < 0.0 {
        return 1.0;
    }
    let rb = slot.atlas_rect_bias;
    return sample_shadow_projected_pcf_cs(
        rb.xy,
        vec2<f32>(rb.z),
        rb.w,
        local_uv,
        ndc.z,
        ndotl,
        atlas_dim,
        inv_atlas,
        cs,
        get_shadow_pcss_radius(slot_idx),
    );
}

fn sample_shadow_slot_at(
    slot_idx: u32,
    offset_pos: vec3<f32>,
    ndotl: f32,
    frag_xy: vec2<f32>,
) -> f32 {
    let atlas_dim = max(u.counts.z, 1.0);
    let inv_atlas = 1.0 / atlas_dim;
    let pcss = get_shadow_pcss_radius(slot_idx);
    var cs = vec2<f32>(1.0, 0.0);
    if pcss > -1.5 {
        cs = shadow_ign_cs(frag_xy);
    }
    return sample_shadow_slot_at_cs(slot_idx, offset_pos, ndotl, atlas_dim, inv_atlas, cs);
}

fn sample_shadow_pcf_cs(
    slot_idx: u32,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    light_dir: vec3<f32>,
    normal_offset: f32,
    atlas_dim: f32,
    inv_atlas: f32,
    cs: vec2<f32>,
) -> f32 {
    let raw_ndotl = dot(geom_n, light_dir);
    if raw_ndotl <= 0.0 {
        return 0.0;
    }
    let ndotl = min(raw_ndotl, 1.0);
    let offset_pos = world_pos + geom_n * (normal_offset * (1.0 - 0.5 * ndotl));
    return sample_shadow_slot_at_cs(slot_idx, offset_pos, ndotl, atlas_dim, inv_atlas, cs);
}

fn sample_shadow_pcf(
    slot_idx: u32,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    light_dir: vec3<f32>,
    normal_offset: f32,
    frag_xy: vec2<f32>,
) -> f32 {
"#
    };
}

macro_rules! shadow_sampling_tail_wgsl {
    () => {
        r#"    let raw_ndotl = dot(geom_n, light_dir);
    if raw_ndotl <= 0.0 {
        return 0.0;
    }
    let ndotl = min(raw_ndotl, 1.0);
    let offset_pos = world_pos + geom_n * (normal_offset * (1.0 - 0.5 * ndotl));
    return sample_shadow_slot_at(slot_idx, offset_pos, ndotl, frag_xy);
}

// Normal offset in cascade `c` at `clamped_slot`: at least a shadow texel at the default
// setting, so that far cascades, whose texels are larger, do not shadow themselves.
fn csm_normal_offset_idx(
    clamped_slot: u32,
    tile_size: f32,
    normal_offset: f32,
    c: u32,
    inv_atlas: f32,
) -> f32 {
    let across = vec3<f32>(
        u.shadows[clamped_slot].light_view_proj[0].x,
        u.shadows[clamped_slot].light_view_proj[1].x,
        u.shadows[clamped_slot].light_view_proj[2].x,
    );
    let texel = (2.0 * inv_atlas) * inverseSqrt(max(dot(across, across), 1e-12)) / tile_size;
    return normal_offset * max(1.0 + 0.5 * f32(c), texel * CSM_OFFSET_PER_TEXEL);
}

fn sample_csm_shadow_pcf_cs(
    base_slot: u32,
    cascade_count: u32,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    light_dir: vec3<f32>,
    normal_offset: f32,
    atlas_dim: f32,
    inv_atlas: f32,
    cs: vec2<f32>,
) -> f32 {
    let raw_ndotl = dot(geom_n, light_dir);
    if raw_ndotl <= 0.0 {
        return 0.0;
    }
    let shadow_count = u32(u.counts.y);
    let ndotl = min(raw_ndotl, 1.0);
    let base_bias = geom_n * (1.0 - 0.5 * ndotl);
    let ndc_xy_max = 1.0 - 2.0 * CSM_EDGE_MIN;
    var win_c = cascade_count;
    var win_uv = vec2<f32>(0.0);
    var win_z = 0.0;
    var win_in_box = false;
    for (var c: u32 = 0u; c < cascade_count; c = c + 1u) {
        let slot_idx = base_slot + c;
        if slot_idx >= shadow_count {
            break;
        }
        let clamped_slot = min(slot_idx, 15u);
        let tile_size = u.shadows[clamped_slot].atlas_rect_bias.z;
        if tile_size <= 0.0 {
            continue;
        }
        let m = u.shadows[clamped_slot].light_view_proj;
        let raw_w = m[0].w * world_pos.x + m[1].w * world_pos.y + m[2].w * world_pos.z + m[3].w;
        if raw_w <= 1e-6 {
            continue;
        }
        let raw_xy = vec2<f32>(m[0].x, m[0].y) * world_pos.x
            + vec2<f32>(m[1].x, m[1].y) * world_pos.y
            + vec2<f32>(m[2].x, m[2].y) * world_pos.z
            + vec2<f32>(m[3].x, m[3].y);
        if max(abs(raw_xy.x), abs(raw_xy.y)) > 1.04 * raw_w {
            continue;
        }
        let raw_z = m[0].z * world_pos.x + m[1].z * world_pos.y + m[2].z * world_pos.z + m[3].z;
        if raw_z < -0.04 * raw_w || (raw_z > 1.04 * raw_w && win_c < cascade_count) {
            continue;
        }
        let offset_pos = world_pos
            + base_bias * csm_normal_offset_idx(clamped_slot, tile_size, normal_offset, c, inv_atlas);
        let clip = m * vec4<f32>(offset_pos, 1.0);
        if clip.w > 1e-6 {
            let ndc = select(clip.xyz * (1.0 / clip.w), clip.xyz, abs(clip.w - 1.0) < 1e-5);
            if max(abs(ndc.x), abs(ndc.y)) <= ndc_xy_max {
                let local_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
                if ndc.z >= CSM_EDGE_MIN && ndc.z <= 1.0 - CSM_EDGE_MIN {
                    win_c = c;
                    win_uv = local_uv;
                    win_z = ndc.z;
                    win_in_box = true;
                    break;
                }
                if ndc.z > 1.0 - CSM_EDGE_MIN && win_c == cascade_count {
                    win_c = c;
                    win_uv = local_uv;
                    win_z = ndc.z;
                }
            }
        }
    }
    if win_c >= cascade_count {
        return 1.0;
    }
    let slot_idx = base_slot + win_c;
    let rb = u.shadows[min(slot_idx, 15u)].atlas_rect_bias;
    let s0 = sample_shadow_projected_pcf_cs(
        rb.xy,
        vec2<f32>(rb.z),
        rb.w,
        win_uv,
        win_z,
        ndotl,
        atlas_dim,
        inv_atlas,
        cs,
        get_shadow_pcss_radius(slot_idx),
    );
    if !win_in_box {
        return s0;
    }
    let edge_margin = min(
        min(win_uv.x, 1.0 - win_uv.x),
        min(min(win_uv.y, 1.0 - win_uv.y), min(win_z, 1.0 - win_z)),
    );
    let next_idx = slot_idx + 1u;
    if edge_margin < CSM_BLEND_END && win_c + 1u < cascade_count && next_idx < shadow_count {
        let next_clamped = min(next_idx, 15u);
        let nrb = u.shadows[next_clamped].atlas_rect_bias;
        if nrb.z > 0.0 {
            let next_pos = world_pos
                + base_bias * csm_normal_offset_idx(next_clamped, nrb.z, normal_offset, win_c + 1u, inv_atlas);
            let next_clip = u.shadows[next_clamped].light_view_proj * vec4<f32>(next_pos, 1.0);
            if next_clip.w > 1e-6 {
                let next_ndc = next_clip.xyz * (1.0 / next_clip.w);
                if max(abs(next_ndc.x), abs(next_ndc.y)) <= ndc_xy_max && next_ndc.z >= 0.0 {
                    let next_uv = vec2<f32>(next_ndc.x * 0.5 + 0.5, 0.5 - next_ndc.y * 0.5);
                    let blend = 1.0 - smoothstep(CSM_EDGE_MIN, CSM_BLEND_END, edge_margin);
                    let s1 = sample_shadow_projected_pcf_cs(
                        nrb.xy,
                        vec2<f32>(nrb.z),
                        nrb.w,
                        next_uv,
                        next_ndc.z,
                        ndotl,
                        atlas_dim,
                        inv_atlas,
                        cs,
                        get_shadow_pcss_radius(next_idx),
                    );
                    return mix(s0, s1, blend);
                }
            }
        }
    }
    return s0;
}

fn sample_csm_shadow_pcf(
    base_slot: u32,
    cascade_count: u32,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    light_dir: vec3<f32>,
    normal_offset: f32,
    frag_xy: vec2<f32>,
) -> f32 {
    let atlas_dim = max(u.counts.z, 1.0);
    let inv_atlas = 1.0 / atlas_dim;
    let cs = shadow_ign_cs(frag_xy);
    return sample_csm_shadow_pcf_cs(
        base_slot,
        cascade_count,
        world_pos,
        geom_n,
        light_dir,
        normal_offset,
        atlas_dim,
        inv_atlas,
        cs,
    );
}

fn sample_point_shadow_pcf_cs(
    slot_idx: u32,
    light_pos: vec3<f32>,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    light_dir: vec3<f32>,
    normal_offset: f32,
    atlas_dim: f32,
    inv_atlas: f32,
    cs: vec2<f32>,
) -> f32 {
    let raw_ndotl = dot(geom_n, light_dir);
    if raw_ndotl <= 0.0 {
        return 0.0;
    }
    let shadow_count = u32(u.counts.y);
    if slot_idx >= shadow_count {
        return 1.0;
    }
    let clamped_slot = min(slot_idx, 15u);
    let rb = u.shadows[clamped_slot].atlas_rect_bias;
    let tile_size = rb.z;
    let inv_far = u.shadows[clamped_slot].light_view_proj[0].w;
    if tile_size <= 0.0 || inv_far <= 0.0 {
        return 1.0;
    }
    let ndotl = min(raw_ndotl, 1.0);
    let offset_pos = world_pos + geom_n * (normal_offset * (1.0 - 0.5 * ndotl));
    let rel = offset_pos - light_pos;
    let norm_depth = length(rel) * inv_far;
    if norm_depth >= 1.0 {
        return 1.0;
    }
    let is_neg_z = rel.z < 0.0;
    let hemi = select(1.0, -1.0, is_neg_z);
    let h = vec3<f32>(rel.x * hemi, rel.y, rel.z * hemi);
    let hw = abs(h.x) + abs(h.y) + h.z;
    let q = vec2<f32>(h.x + h.y, h.x - h.y) / max(hw, 1e-6);
    let local_uv = vec2<f32>(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5);
    let half_w = tile_size * 0.5;
    let half_min = vec2<f32>(
        rb.x + select(0.0, half_w, is_neg_z),
        rb.y,
    );
    return sample_shadow_projected_pcf_cs(
        half_min,
        vec2<f32>(half_w, tile_size),
        rb.w,
        local_uv,
        norm_depth,
        ndotl,
        atlas_dim,
        inv_atlas,
        cs,
        get_shadow_pcss_radius(slot_idx),
    );
}

// Single-tile dual-hemisphere octahedral omnidirectional point-light shadow sampling.
// Left half of the tile stores the `+Z` hemisphere (`rel.z >= 0`), right half stores `-Z`
// (`rel.z < 0`, rotated 180 deg around `+Y`). Column 0 `.w` of `light_view_proj` holds `1.0 / far`.
fn sample_point_shadow_pcf(
    slot_idx: u32,
    light_pos: vec3<f32>,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    light_dir: vec3<f32>,
    normal_offset: f32,
    frag_xy: vec2<f32>,
) -> f32 {
    let atlas_dim = max(u.counts.z, 1.0);
    let inv_atlas = 1.0 / atlas_dim;
    let pcss = get_shadow_pcss_radius(slot_idx);
    var cs = vec2<f32>(1.0, 0.0);
    if pcss > -1.5 {
        cs = shadow_ign_cs(frag_xy);
    }
    return sample_point_shadow_pcf_cs(
        slot_idx,
        light_pos,
        world_pos,
        geom_n,
        light_dir,
        normal_offset,
        atlas_dim,
        inv_atlas,
        cs,
    );
}
"#
    };
}

#[cfg(not(feature = "virtual-shadows"))]
pub(crate) const SHADOW_SAMPLING_WGSL: &str =
    concat!(shadow_sampling_head_wgsl!(), shadow_sampling_tail_wgsl!(),);

#[cfg(feature = "virtual-shadows")]
pub(crate) const SHADOW_SAMPLING_WGSL: &str = concat!(
    crate::virtual_shadows::wgsl::vsm_sampling_wgsl!(),
    shadow_sampling_head_wgsl!(),
    "    if slot_idx == 16u {\n        return sample_vsm_shadow_pcf(world_pos, geom_n, light_dir, frag_xy);\n    }\n",
    shadow_sampling_tail_wgsl!(),
);

/// What [`SHADOW_SAMPLING_WGSL`] reads the filter tier of a slot with, and what it turns the taps by.
const SLOT_RADIUS: &str = "return u.shadow_pcss_radii[(clamped >> 2u)][(clamped & 3u)];";
const TAP_ROTATION: &str = "return vec2<f32>(cos(angle), sin(angle));";

/// `src`, which includes [`SHADOW_SAMPLING_WGSL`], with the filter of [`crate::ShadowQuality::Low`]
/// alone: the tier is a constant, so that a driver drops the other filters, the blocker search and
/// the per-pixel sine and cosine. A branch at run time does not do that on a tiled mobile GPU, which
/// pays for the registers of the longest path.
pub(crate) fn with_single_tap_shadows(src: &str) -> String {
    src.replace(SLOT_RADIUS, "return -2.0;")
        .replace(TAP_ROTATION, "return vec2<f32>(1.0, 0.0);")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_tap_shadows_leave_no_tier_to_read_and_nothing_to_turn() {
        for part in [SLOT_RADIUS, TAP_ROTATION] {
            assert_eq!(SHADOW_SAMPLING_WGSL.matches(part).count(), 1, "{part}");
        }
        let single = with_single_tap_shadows(SHADOW_SAMPLING_WGSL);
        assert!(!single.contains(SLOT_RADIUS) && !single.contains(TAP_ROTATION));
        assert_eq!(crate::ShadowQuality::Low.encode_pcss_radius(0.02), -2.0);
    }
}
