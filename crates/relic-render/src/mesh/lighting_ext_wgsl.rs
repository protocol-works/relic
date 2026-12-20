//! WGSL helpers shared by [`super::InstancedMeshPass`], [`crate::VatMeshPass`], and
//! [`crate::SkinnedMeshPass`] for projected spotlight gobo / cookie sampling and height-modulated
//! physical material wetness.

/// Projected spotlight gobo / cookie sampling (`@group(0) @binding(9)` + `@binding(11)`).
pub(crate) const SPOT_GOBO_WGSL: &str = r#"
@group(0) @binding(9) var spot_gobo_atlas: texture_2d<f32>;
@group(0) @binding(11) var spot_gobo_sampler: sampler;

fn get_light_gobo_slot(light_idx: u32) -> i32 {
    let v = u.light_gobo_slots[min(light_idx >> 2u, 31u)];
    switch light_idx & 3u {
        case 0u: { return v.x; }
        case 1u: { return v.y; }
        case 2u: { return v.z; }
        default: { return v.w; }
    }
}

fn sample_spot_gobo(
    slot_idx: u32,
    world_pos: vec3<f32>,
    dp1: vec3<f32>,
    dp2: vec3<f32>,
) -> vec3<f32> {
    var slot = u.gobos[0];
    if slot_idx != 0u {
        slot = u.gobos[min(slot_idx, 7u)];
    }
    let tile_size = slot.atlas_rect.z;
    if slot.atlas_rect.w < 0.5 || tile_size <= 0.0 {
        return vec3<f32>(1.0);
    }
    let clip = slot.light_view_proj * vec4<f32>(world_pos, 1.0);
    if clip.w <= 1e-5 {
        return vec3<f32>(0.0);
    }
    let inv_w = 1.0 / clip.w;
    let ndc = clip.xy * inv_w;
    let local_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if local_uv.x < 0.0 || local_uv.x > 1.0 || local_uv.y < 0.0 || local_uv.y > 1.0 {
        return vec3<f32>(0.0);
    }
    let tile_min = slot.atlas_rect.xy;
    let base_uv = tile_min + local_uv * tile_size;
    if tile_size >= 0.999 {
        if textureNumLevels(spot_gobo_atlas) <= 1u {
            let texel = textureSampleLevel(spot_gobo_atlas, spot_gobo_sampler, base_uv, 0.0);
            return max(texel.rgb, vec3<f32>(0.0)) * clamp(texel.a, 0.0, 1.0);
        }
        let dims = vec2<f32>(max(textureDimensions(spot_gobo_atlas, 0), vec2<u32>(1u)));
        let dclip_dx = slot.light_view_proj * vec4<f32>(dp1, 0.0);
        let dclip_dy = slot.light_view_proj * vec4<f32>(dp2, 0.0);
        let dndc_dx = (dclip_dx.xy - ndc * dclip_dx.w) * inv_w;
        let dndc_dy = (dclip_dy.xy - ndc * dclip_dy.w) * inv_w;
        let px_dx = vec2<f32>(dndc_dx.x * 0.5, -dndc_dx.y * 0.5) * dims;
        let px_dy = vec2<f32>(dndc_dy.x * 0.5, -dndc_dy.y * 0.5) * dims;
        let max_len2 = max(dot(px_dx, px_dx), dot(px_dy, px_dy));
        let mip = max(0.5 * log2(max(max_len2, 1.0)), 0.0);
        let texel = textureSampleLevel(spot_gobo_atlas, spot_gobo_sampler, base_uv, mip);
        return max(texel.rgb, vec3<f32>(0.0)) * clamp(texel.a, 0.0, 1.0);
    }
    let dims = vec2<f32>(max(textureDimensions(spot_gobo_atlas, 0), vec2<u32>(1u)));
    let half_texel = vec2<f32>(0.5) / dims;
    let clamped_uv = clamp(
        base_uv,
        tile_min + half_texel,
        tile_min + vec2<f32>(tile_size) - half_texel,
    );
    let texel = textureSampleLevel(spot_gobo_atlas, spot_gobo_sampler, clamped_uv, 0.0);
    return max(texel.rgb, vec3<f32>(0.0)) * clamp(texel.a, 0.0, 1.0);
}
"#;

/// Projected spotlight gobo / cookie sampling (`@group(0) @binding(9)` + `@binding(11)`) and
/// height/cavity-modulated surface wetness helpers.
pub(crate) const LIGHTING_EXT_WGSL: &str = r#"
@group(0) @binding(9) var spot_gobo_atlas: texture_2d<f32>;
@group(0) @binding(11) var spot_gobo_sampler: sampler;

fn get_light_gobo_slot(light_idx: u32) -> i32 {
    let v = u.light_gobo_slots[min(light_idx >> 2u, 31u)];
    switch light_idx & 3u {
        case 0u: { return v.x; }
        case 1u: { return v.y; }
        case 2u: { return v.z; }
        default: { return v.w; }
    }
}

fn sample_spot_gobo(
    slot_idx: u32,
    world_pos: vec3<f32>,
    dp1: vec3<f32>,
    dp2: vec3<f32>,
) -> vec3<f32> {
    var slot = u.gobos[0];
    if slot_idx != 0u {
        slot = u.gobos[min(slot_idx, 7u)];
    }
    let tile_size = slot.atlas_rect.z;
    if slot.atlas_rect.w < 0.5 || tile_size <= 0.0 {
        return vec3<f32>(1.0);
    }
    let clip = slot.light_view_proj * vec4<f32>(world_pos, 1.0);
    if clip.w <= 1e-5 {
        return vec3<f32>(0.0);
    }
    let inv_w = 1.0 / clip.w;
    let ndc = clip.xy * inv_w;
    let local_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if local_uv.x < 0.0 || local_uv.x > 1.0 || local_uv.y < 0.0 || local_uv.y > 1.0 {
        return vec3<f32>(0.0);
    }
    let tile_min = slot.atlas_rect.xy;
    let base_uv = tile_min + local_uv * tile_size;
    if tile_size >= 0.999 {
        if textureNumLevels(spot_gobo_atlas) <= 1u {
            let texel = textureSampleLevel(spot_gobo_atlas, spot_gobo_sampler, base_uv, 0.0);
            return max(texel.rgb, vec3<f32>(0.0)) * clamp(texel.a, 0.0, 1.0);
        }
        let dims = vec2<f32>(max(textureDimensions(spot_gobo_atlas, 0), vec2<u32>(1u)));
        let dclip_dx = slot.light_view_proj * vec4<f32>(dp1, 0.0);
        let dclip_dy = slot.light_view_proj * vec4<f32>(dp2, 0.0);
        let dndc_dx = (dclip_dx.xy - ndc * dclip_dx.w) * inv_w;
        let dndc_dy = (dclip_dy.xy - ndc * dclip_dy.w) * inv_w;
        let px_dx = vec2<f32>(dndc_dx.x * 0.5, -dndc_dx.y * 0.5) * dims;
        let px_dy = vec2<f32>(dndc_dy.x * 0.5, -dndc_dy.y * 0.5) * dims;
        let max_len2 = max(dot(px_dx, px_dx), dot(px_dy, px_dy));
        let mip = max(0.5 * log2(max(max_len2, 1.0)), 0.0);
        let texel = textureSampleLevel(spot_gobo_atlas, spot_gobo_sampler, base_uv, mip);
        return max(texel.rgb, vec3<f32>(0.0)) * clamp(texel.a, 0.0, 1.0);
    }
    let dims = vec2<f32>(max(textureDimensions(spot_gobo_atlas, 0), vec2<u32>(1u)));
    let half_texel = vec2<f32>(0.5) / dims;
    let clamped_uv = clamp(
        base_uv,
        tile_min + half_texel,
        tile_min + vec2<f32>(tile_size) - half_texel,
    );
    let texel = textureSampleLevel(spot_gobo_atlas, spot_gobo_sampler, clamped_uv, 0.0);
    return max(texel.rgb, vec3<f32>(0.0)) * clamp(texel.a, 0.0, 1.0);
}

struct WetSurface {
    albedo: vec3<f32>,
    raw_roughness: f32,
    n: vec3<f32>,
    dielec_f0: f32,
    clearcoat: f32,
    cc_raw_roughness: f32,
};

fn decode_instance_wetness(raw_fog_wet: f32) -> f32 {
    return clamp(select(-raw_fog_wet, raw_fog_wet - 1.0, raw_fog_wet >= 0.5), 0.0, 1.0);
}

fn apply_material_wetness(
    wetness: f32,
    albedo: vec3<f32>,
    metallic: f32,
    raw_roughness: f32,
    n: vec3<f32>,
    geom_n: vec3<f32>,
    height_alpha: f32,
    ao: f32,
    dielec_f0: f32,
    clearcoat: f32,
    cc_raw_roughness: f32,
) -> WetSurface {
    var out: WetSurface;
    out.albedo = albedo;
    out.raw_roughness = raw_roughness;
    out.n = n;
    out.dielec_f0 = dielec_f0;
    out.clearcoat = clearcoat;
    out.cc_raw_roughness = cc_raw_roughness;
    if wetness <= 1e-4 {
        return out;
    }

    // Cavities from heightmap (normal-map alpha < 1), ambient occlusion, or normal-map micro-slope
    // absorb moisture first and pool standing water deeper than surrounding peaks.
    let height_cavity = 1.0 - clamp(height_alpha, 0.0, 1.0);
    let ao_cavity = 1.0 - clamp(ao, 0.0, 1.0);
    let normal_cavity = clamp((1.0 - clamp(dot(n, geom_n), 0.0, 1.0)) * 2.5, 0.0, 1.0);
    let depression = clamp(
        max(height_cavity, max(ao_cavity * 0.85, normal_cavity * 0.65)),
        0.0,
        1.0,
    );

    let cavity_wick = depression * 0.55;
    let damp = smoothstep(
        0.0,
        0.75,
        clamp(wetness * (1.0 + cavity_wick) + cavity_wick * wetness, 0.0, 1.0),
    );
    let puddle = smoothstep(0.35, 1.0, clamp(wetness * (0.65 + 0.55 * depression), 0.0, 1.0));
    let wet_film = clamp(damp * 0.5 + puddle * 0.5, 0.0, 1.0);

    // Porosity darkening: water filling open pores lowers refractive contrast and increases
    // internal absorption + saturation on rough dielectrics while leaving conductors untouched.
    let porosity = (1.0 - metallic) * clamp(raw_roughness * 1.15, 0.12, 1.0);
    let porous_wet = damp * porosity;
    out.albedo = pow(max(albedo, vec3<f32>(1e-4)), vec3<f32>(1.0 + 0.35 * porous_wet))
        * mix(1.0, 0.42, porous_wet);

    // Sharpen roughness toward mirror-smooth water and flatten micro-normals in pooled puddles.
    out.raw_roughness = mix(raw_roughness, 0.045, clamp(damp * 0.55 + puddle * 0.45, 0.0, 0.96));
    out.n = normalize(mix(n, geom_n, puddle * 0.75));

    // Boost grazing Fresnel F0 and layer an energy-conserving liquid clearcoat film on top.
    out.dielec_f0 = mix(dielec_f0, max(dielec_f0, 0.055), wet_film);
    out.clearcoat = max(clearcoat, wet_film * 0.65);
    let water_coat_rough = mix(0.16, 0.045, puddle);
    out.cc_raw_roughness = select(
        min(cc_raw_roughness, water_coat_rough),
        water_coat_rough,
        clearcoat <= 1e-4,
    );
    return out;
}
"#;
