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
const CSM_BLEND_END: f32 = 0.14;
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
    let tap1 = clamp(base_uv - 0.7071 * ux + 0.2929 * uy, uv_min, uv_max);
    let tap2 = clamp(base_uv + 0.2588 * ux + 0.9659 * uy, uv_min, uv_max);
    let tap3 = clamp(base_uv + 0.8660 * ux - 0.1500 * uy, uv_min, uv_max);
    let tap4 = clamp(base_uv - 0.2929 * ux - 0.8485 * uy, uv_min, uv_max);
    let sum4 = textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap1, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap2, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap3, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap4, ref_depth);
    if ((pcss_radius <= 0.0) && ((sum4 <= 0.0) || (sum4 >= 4.0))) {
        return sum4 * 0.25;
    }
    let tap0 = clamp(base_uv, uv_min, uv_max);
    let tap5 = clamp(base_uv - 0.3827 * ux + 0.7239 * uy, uv_min, uv_max);
    let tap6 = clamp(base_uv + 0.5412 * ux + 0.3827 * uy, uv_min, uv_max);
    let tap7 = clamp(base_uv + 0.3536 * ux - 0.6830 * uy, uv_min, uv_max);
    let tap8 = clamp(base_uv - 0.8365 * ux - 0.3536 * uy, uv_min, uv_max);

    let sum = sum4
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap0, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap5, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap6, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap7, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap8, ref_depth);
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

// Fraction of light reaching `offset_pos` through shadow slot `slot_idx`. Beside the slot's box
// or in front of its near plane is lit; beyond its far plane compares at the far plane, so a
// recorded caster above still shadows it.
fn sample_shadow_slot_at(
    slot_idx: u32,
    offset_pos: vec3<f32>,
    ndotl: f32,
    frag_xy: vec2<f32>,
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
    return sample_shadow_projected_pcf(
        rb.xy,
        vec2<f32>(rb.z),
        rb.w,
        local_uv,
        ndc.z,
        ndotl,
        frag_xy,
        get_shadow_pcss_radius(slot_idx),
    );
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

// Normal offset in cascade `c`, whose light-space box is `slot`: at least a shadow texel at the
// default setting, so that far cascades, whose texels are larger, do not shadow themselves.
fn csm_normal_offset(slot: ShadowSlot, normal_offset: f32, c: u32, inv_atlas: f32) -> f32 {
    let across = vec3<f32>(
        slot.light_view_proj[0].x,
        slot.light_view_proj[1].x,
        slot.light_view_proj[2].x,
    );
    let texel = (2.0 * inv_atlas) * inverseSqrt(max(dot(across, across), 1e-12)) / slot.atlas_rect_bias.z;
    return normal_offset * max(1.0 + 0.5 * f32(c), texel * CSM_OFFSET_PER_TEXEL);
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
    let raw_ndotl = dot(geom_n, light_dir);
    if raw_ndotl <= 0.0 {
        return 0.0;
    }
    let shadow_count = u32(u.counts.y);
    let atlas_dim = max(u.counts.z, 1.0);
    let inv_atlas = 1.0 / atlas_dim;
    let ndotl = min(raw_ndotl, 1.0);
    let base_bias = geom_n * (1.0 - 0.5 * ndotl);
    let ndc_xy_max = 1.0 - 2.0 * CSM_EDGE_MIN;
    // The first cascade that holds the receiver decides (cross-fading into the next cascade near
    // its border); failing that, the first one it lies past the far side of.
    var past_far = cascade_count;
    var past_far_uv = vec2<f32>(0.0);
    var past_far_z = 0.0;
    for (var c: u32 = 0u; c < cascade_count; c = c + 1u) {
        let slot_idx = base_slot + c;
        if slot_idx >= shadow_count {
            break;
        }
        let slot = get_shadow_slot(slot_idx);
        if slot.atlas_rect_bias.z <= 0.0 {
            continue;
        }
        let offset_pos = world_pos + base_bias * csm_normal_offset(slot, normal_offset, c, inv_atlas);
        let clip = slot.light_view_proj * vec4<f32>(offset_pos, 1.0);
        if clip.w > 1e-6 {
            let ndc = clip.xyz * (1.0 / clip.w);
            if max(abs(ndc.x), abs(ndc.y)) <= ndc_xy_max {
                let local_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
                if ndc.z >= CSM_EDGE_MIN && ndc.z <= 1.0 - CSM_EDGE_MIN {
                    let rb = slot.atlas_rect_bias;
                    let pcss0 = get_shadow_pcss_radius(slot_idx);
                    var cs = vec2<f32>(1.0, 0.0);
                    var have_cs = false;
                    if pcss0 > -1.5 {
                        cs = shadow_ign_cs(frag_xy);
                        have_cs = true;
                    }
                    let s0 = sample_shadow_projected_pcf_cs(
                        rb.xy,
                        vec2<f32>(rb.z),
                        rb.w,
                        local_uv,
                        ndc.z,
                        ndotl,
                        atlas_dim,
                        inv_atlas,
                        cs,
                        pcss0,
                    );
                    let edge_margin = min(
                        min(local_uv.x, 1.0 - local_uv.x),
                        min(min(local_uv.y, 1.0 - local_uv.y), min(ndc.z, 1.0 - ndc.z)),
                    );
                    let next_idx = slot_idx + 1u;
                    if edge_margin < CSM_BLEND_END && c + 1u < cascade_count && next_idx < shadow_count {
                        let next_slot = get_shadow_slot(next_idx);
                        if next_slot.atlas_rect_bias.z > 0.0 {
                            let next_pos = world_pos + base_bias * csm_normal_offset(next_slot, normal_offset, c + 1u, inv_atlas);
                            let next_clip = next_slot.light_view_proj * vec4<f32>(next_pos, 1.0);
                            if next_clip.w > 1e-6 {
                                let next_ndc = next_clip.xyz * (1.0 / next_clip.w);
                                if max(abs(next_ndc.x), abs(next_ndc.y)) <= ndc_xy_max
                                    && next_ndc.z >= 0.0
                                {
                                    let next_uv = vec2<f32>(
                                        next_ndc.x * 0.5 + 0.5,
                                        0.5 - next_ndc.y * 0.5,
                                    );
                                    let blend =
                                        1.0 - smoothstep(CSM_EDGE_MIN, CSM_BLEND_END, edge_margin);
                                    let nrb = next_slot.atlas_rect_bias;
                                    let pcss1 = get_shadow_pcss_radius(next_idx);
                                    if !have_cs && pcss1 > -1.5 {
                                        cs = shadow_ign_cs(frag_xy);
                                    }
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
                                        pcss1,
                                    );
                                    return mix(s0, s1, blend);
                                }
                            }
                        }
                    }
                    return s0;
                }
                if ndc.z > 1.0 - CSM_EDGE_MIN && past_far == cascade_count {
                    past_far = c;
                    past_far_uv = local_uv;
                    past_far_z = ndc.z;
                }
            }
        }
    }
    if past_far < cascade_count {
        let pf_idx = base_slot + past_far;
        let slot = get_shadow_slot(pf_idx);
        let rb = slot.atlas_rect_bias;
        return sample_shadow_projected_pcf(
            rb.xy,
            vec2<f32>(rb.z),
            rb.w,
            past_far_uv,
            past_far_z,
            ndotl,
            frag_xy,
            get_shadow_pcss_radius(pf_idx),
        );
    }
    return 1.0;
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
    let raw_ndotl = dot(geom_n, light_dir);
    if raw_ndotl <= 0.0 {
        return 0.0;
    }
    let shadow_count = u32(u.counts.y);
    if slot_idx >= shadow_count {
        return 1.0;
    }
    let slot = get_shadow_slot(slot_idx);
    let tile_size = slot.atlas_rect_bias.z;
    let inv_far = slot.light_view_proj[0].w;
    if tile_size <= 0.0 || inv_far <= 0.0 {
        return 1.0;
    }
    let ndotl = min(raw_ndotl, 1.0);
    let offset_pos = world_pos + geom_n * (normal_offset * (1.0 - 0.5 * ndotl));
    let rel = offset_pos - light_pos;
    let dist = length(rel);
    let norm_depth = dist * inv_far;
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
        slot.atlas_rect_bias.x + select(0.0, half_w, is_neg_z),
        slot.atlas_rect_bias.y,
    );
    return sample_shadow_projected_pcf(
        half_min,
        vec2<f32>(half_w, tile_size),
        slot.atlas_rect_bias.w,
        local_uv,
        norm_depth,
        ndotl,
        frag_xy,
        get_shadow_pcss_radius(slot_idx),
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
