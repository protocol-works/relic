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

pub(crate) const SHADOW_SAMPLING_WGSL: &str = r#"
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

// Index the uniform array directly. A 16-way `switch` returning the 80-byte slot by value is
// accepted everywhere but makes browser WebGPU (Tint -> MSL) shade shadowed fragments ~6x slower.
fn get_shadow_slot(idx: u32) -> ShadowSlot {
    return u.shadows[min(idx, 15u)];
}

fn get_shadow_pcss_radius(idx: u32) -> f32 {
    let clamped = min(idx, 15u);
    return u.shadow_pcss_radii[(clamped >> 2u)][(clamped & 3u)];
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
    let base_uv = tile_min + local_uv * tile_size;
    let atlas_dim = max(u.counts.z, 1.0);
    let inv_atlas = 1.0 / atlas_dim;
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

    let px = floor(frag_xy);
    let ign = fract(52.9829189 * fract(0.06711056 * px.x + 0.00583715 * px.y));
    let angle = ign * TAU;
    let ca = cos(angle);
    let sa = sin(angle);
    if pcss_radius < -0.5 {
        let rx = 1.2 * inv_atlas;
        let tap1 = clamp(base_uv + vec2<f32>((-0.7071 * ca -  0.2929 * sa) * rx, (-0.7071 * sa +  0.2929 * ca) * rx), uv_min, uv_max);
        let tap2 = clamp(base_uv + vec2<f32>(( 0.2588 * ca -  0.9659 * sa) * rx, ( 0.2588 * sa +  0.9659 * ca) * rx), uv_min, uv_max);
        let tap3 = clamp(base_uv + vec2<f32>(( 0.8660 * ca - -0.1500 * sa) * rx, ( 0.8660 * sa + -0.1500 * ca) * rx), uv_min, uv_max);
        let tap4 = clamp(base_uv + vec2<f32>((-0.2929 * ca - -0.8485 * sa) * rx, (-0.2929 * sa + -0.8485 * ca) * rx), uv_min, uv_max);
        let sum = textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap1, ref_depth)
            + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap2, ref_depth)
            + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap3, ref_depth)
            + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap4, ref_depth);
        return sum * 0.25;
    }
    var pcf_radius = vec2<f32>(1.35 * inv_atlas);

    if pcss_radius > 0.0 {
        let atlas_max_i = max(i32(atlas_dim) - 1, 0);
        let search_uv = tile_size * pcss_radius;
        var blocker_sum = 0.0;
        var blocker_count = 0.0;
        for (var bi: u32 = 0u; bi < 8u; bi = bi + 1u) {
            let off = SHADOW_POISSON_8[bi];
            let rot = vec2<f32>(off.x * ca - off.y * sa, off.x * sa + off.y * ca);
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
            return 1.0;
        }
        let avg_blocker = blocker_sum / blocker_count;
        let penumbra = clamp(
            (ref_depth - avg_blocker) / max(avg_blocker, 0.05),
            0.0,
            1.0,
        );
        pcf_radius = max(pcf_radius, search_uv * penumbra);
    }

    let rx = pcf_radius.x;
    let ry = pcf_radius.y;
    let tap0 = clamp(base_uv, uv_min, uv_max);
    let tap1 = clamp(base_uv + vec2<f32>((-0.7071 * ca -  0.2929 * sa) * rx, (-0.7071 * sa +  0.2929 * ca) * ry), uv_min, uv_max);
    let tap2 = clamp(base_uv + vec2<f32>(( 0.2588 * ca -  0.9659 * sa) * rx, ( 0.2588 * sa +  0.9659 * ca) * ry), uv_min, uv_max);
    let tap3 = clamp(base_uv + vec2<f32>(( 0.8660 * ca - -0.1500 * sa) * rx, ( 0.8660 * sa + -0.1500 * ca) * ry), uv_min, uv_max);
    let tap4 = clamp(base_uv + vec2<f32>((-0.2929 * ca - -0.8485 * sa) * rx, (-0.2929 * sa + -0.8485 * ca) * ry), uv_min, uv_max);
    let tap5 = clamp(base_uv + vec2<f32>((-0.3827 * ca -  0.7239 * sa) * rx, (-0.3827 * sa +  0.7239 * ca) * ry), uv_min, uv_max);
    let tap6 = clamp(base_uv + vec2<f32>(( 0.5412 * ca -  0.3827 * sa) * rx, ( 0.5412 * sa +  0.3827 * ca) * ry), uv_min, uv_max);
    let tap7 = clamp(base_uv + vec2<f32>(( 0.3536 * ca - -0.6830 * sa) * rx, ( 0.3536 * sa + -0.6830 * ca) * ry), uv_min, uv_max);
    let tap8 = clamp(base_uv + vec2<f32>((-0.8365 * ca - -0.3536 * sa) * rx, (-0.8365 * sa + -0.3536 * ca) * ry), uv_min, uv_max);

    let sum = textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap0, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap1, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap2, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap3, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap4, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap5, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap6, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap7, ref_depth)
        + textureSampleCompareLevel(shadow_atlas, shadow_sampler, tap8, ref_depth);
    return sum * (1.0 / 9.0);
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
    let ndotl = clamp(dot(geom_n, light_dir), 0.0, 1.0);
    let offset_pos = world_pos + geom_n * (normal_offset * (1.0 - 0.5 * ndotl));
    return sample_shadow_slot_at(slot_idx, offset_pos, ndotl, frag_xy);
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
    let shadow_count = u32(u.counts.y);
    let ndotl = clamp(dot(geom_n, light_dir), 0.0, 1.0);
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
        let offset_scale = 1.0 + 0.5 * f32(c);
        let offset_pos = world_pos + geom_n * (normal_offset * offset_scale * (1.0 - 0.5 * ndotl));
        let clip = slot.light_view_proj * vec4<f32>(offset_pos, 1.0);
        if clip.w > 1e-6 {
            let ndc = clip.xyz / clip.w;
            let local_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            let beside = local_uv.x < CSM_EDGE_MIN || local_uv.x > 1.0 - CSM_EDGE_MIN
                || local_uv.y < CSM_EDGE_MIN || local_uv.y > 1.0 - CSM_EDGE_MIN;
            if !beside && ndc.z >= CSM_EDGE_MIN && ndc.z <= 1.0 - CSM_EDGE_MIN {
                let rb = slot.atlas_rect_bias;
                let s0 = sample_shadow_projected_pcf(
                    rb.xy,
                    vec2<f32>(rb.z),
                    rb.w,
                    local_uv,
                    ndc.z,
                    ndotl,
                    frag_xy,
                    get_shadow_pcss_radius(slot_idx),
                );
                let edge_margin = min(
                    min(local_uv.x, 1.0 - local_uv.x),
                    min(min(local_uv.y, 1.0 - local_uv.y), min(ndc.z, 1.0 - ndc.z)),
                );
                let next_idx = slot_idx + 1u;
                if edge_margin < CSM_BLEND_END && c + 1u < cascade_count && next_idx < shadow_count {
                    let next_slot = get_shadow_slot(next_idx);
                    if next_slot.atlas_rect_bias.z > 0.0 {
                        let next_scale = 1.0 + 0.5 * f32(c + 1u);
                        let next_pos = world_pos
                            + geom_n * (normal_offset * next_scale * (1.0 - 0.5 * ndotl));
                        let next_clip = next_slot.light_view_proj * vec4<f32>(next_pos, 1.0);
                        if next_clip.w > 1e-6 {
                            let next_ndc = next_clip.xyz / next_clip.w;
                            let next_uv = vec2<f32>(
                                next_ndc.x * 0.5 + 0.5,
                                0.5 - next_ndc.y * 0.5,
                            );
                            let next_ok = next_uv.x >= CSM_EDGE_MIN
                                && next_uv.x <= 1.0 - CSM_EDGE_MIN
                                && next_uv.y >= CSM_EDGE_MIN
                                && next_uv.y <= 1.0 - CSM_EDGE_MIN
                                && next_ndc.z >= 0.0;
                            if next_ok {
                                let blend = 1.0 - smoothstep(CSM_EDGE_MIN, CSM_BLEND_END, edge_margin);
                                let nrb = next_slot.atlas_rect_bias;
                                let s1 = sample_shadow_projected_pcf(
                                    nrb.xy,
                                    vec2<f32>(nrb.z),
                                    nrb.w,
                                    next_uv,
                                    next_ndc.z,
                                    ndotl,
                                    frag_xy,
                                    get_shadow_pcss_radius(next_idx),
                                );
                                return mix(s0, s1, blend);
                            }
                        }
                    }
                }
                return s0;
            }
            if !beside && ndc.z > 1.0 - CSM_EDGE_MIN && past_far == cascade_count {
                past_far = c;
                past_far_uv = local_uv;
                past_far_z = ndc.z;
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
    let ndotl = clamp(dot(geom_n, light_dir), 0.0, 1.0);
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
"#;
