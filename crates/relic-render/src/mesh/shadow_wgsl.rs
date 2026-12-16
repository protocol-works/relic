//! WGSL shared by the instanced, VAT, and skinned mesh shaders for reading the shadow atlas:
//! 9-tap IGN-rotated Poisson-disk PCF on one slot, cross-faded cascade selection for cascaded
//! directional lights, and cube-face selection for point lights.
//!
//! The chunk relies on the including module for `ShadowSlot`, the uniform block `u` (its
//! `shadows` array and `counts`), `shadow_atlas`, and `shadow_sampler`.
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

// 9-tap IGN-rotated Poisson PCF on an already-projected tile UV (`local_uv` in `[0..1]^2`,
// `ndc_z >= 0`), shared by single-map, point-cube, and cascaded directional shadows so CSM
// cascade selection runs in pure ALU before issuing one unified SIMDgroup texture clause.
fn sample_shadow_projected_pcf(
    rect_bias: vec4<f32>,
    local_uv: vec2<f32>,
    ndc_z: f32,
    ndotl: f32,
    frag_xy: vec2<f32>,
) -> f32 {
    let tile_min = rect_bias.xy;
    let tile_size = rect_bias.z;
    let base_uv = tile_min + local_uv * tile_size;
    let inv_atlas = 1.0 / max(u.counts.z, 1.0);
    let half_texel = 0.5 * inv_atlas;
    let uv_min = tile_min + vec2<f32>(half_texel);
    let uv_max = tile_min + vec2<f32>(tile_size - half_texel);
    let slope_bias = rect_bias.w * (1.0 + 1.5 * (1.0 - ndotl));
    let ref_depth = clamp(ndc_z - slope_bias, 0.0, 1.0);

    let px = floor(frag_xy);
    let ign = fract(52.9829189 * fract(0.06711056 * px.x + 0.00583715 * px.y));
    let angle = ign * TAU;
    let pcf_radius = 1.35 * inv_atlas;
    let rca = cos(angle) * pcf_radius;
    let rsa = sin(angle) * pcf_radius;

    let tap0 = clamp(base_uv, uv_min, uv_max);
    let tap1 = clamp(base_uv + vec2<f32>(-0.7071 * rca -  0.2929 * rsa, -0.7071 * rsa +  0.2929 * rca), uv_min, uv_max);
    let tap2 = clamp(base_uv + vec2<f32>( 0.2588 * rca -  0.9659 * rsa,  0.2588 * rsa +  0.9659 * rca), uv_min, uv_max);
    let tap3 = clamp(base_uv + vec2<f32>( 0.8660 * rca - -0.1500 * rsa,  0.8660 * rsa + -0.1500 * rca), uv_min, uv_max);
    let tap4 = clamp(base_uv + vec2<f32>(-0.2929 * rca - -0.8485 * rsa, -0.2929 * rsa + -0.8485 * rca), uv_min, uv_max);
    let tap5 = clamp(base_uv + vec2<f32>(-0.3827 * rca -  0.7239 * rsa, -0.3827 * rsa +  0.7239 * rca), uv_min, uv_max);
    let tap6 = clamp(base_uv + vec2<f32>( 0.5412 * rca -  0.3827 * rsa,  0.5412 * rsa +  0.3827 * rca), uv_min, uv_max);
    let tap7 = clamp(base_uv + vec2<f32>( 0.3536 * rca - -0.6830 * rsa,  0.3536 * rsa + -0.6830 * rca), uv_min, uv_max);
    let tap8 = clamp(base_uv + vec2<f32>(-0.8365 * rca - -0.3536 * rsa, -0.8365 * rsa + -0.3536 * rca), uv_min, uv_max);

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
    return sample_shadow_projected_pcf(slot.atlas_rect_bias, local_uv, ndc.z, ndotl, frag_xy);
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
                let s0 = sample_shadow_projected_pcf(
                    slot.atlas_rect_bias, local_uv, ndc.z, ndotl, frag_xy,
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
                                let s1 = sample_shadow_projected_pcf(
                                    next_slot.atlas_rect_bias, next_uv, next_ndc.z, ndotl, frag_xy,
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
        let slot = get_shadow_slot(base_slot + past_far);
        return sample_shadow_projected_pcf(
            slot.atlas_rect_bias, past_far_uv, past_far_z, ndotl, frag_xy,
        );
    }
    return 1.0;
}

fn select_point_cube_face(rel: vec3<f32>) -> u32 {
    let a = abs(rel);
    if a.x >= a.y && a.x >= a.z {
        return select(1u, 0u, rel.x >= 0.0);
    }
    if a.y >= a.z {
        return select(3u, 2u, rel.y >= 0.0);
    }
    return select(5u, 4u, rel.z >= 0.0);
}

fn sample_point_shadow_pcf(
    base_slot: u32,
    light_pos: vec3<f32>,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    light_dir: vec3<f32>,
    normal_offset: f32,
    frag_xy: vec2<f32>,
) -> f32 {
    let ndotl = clamp(dot(geom_n, light_dir), 0.0, 1.0);
    let offset_pos = world_pos + geom_n * (normal_offset * (1.0 - 0.5 * ndotl));
    let face = select_point_cube_face(offset_pos - light_pos);
    return sample_shadow_slot_at(base_slot + face, offset_pos, ndotl, frag_xy);
}
"#;
