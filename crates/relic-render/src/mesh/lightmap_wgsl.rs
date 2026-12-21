//! The lightmap WGSL every lit mesh shader shares: [`super::InstancedMeshPass`],
//! [`crate::VatMeshPass`] and [`crate::SkinnedMeshPass`] splice in this one module, so a baked
//! [`relic_core::Lightmap`] lights all three the same way.

/// The lightmap bindings of the `@group(1)` material layout and the three steps of reading
/// one: place the UV in the atlas (vertex stage), sample it, and add it to the diffuse light.
/// A mesh with no lightmap bound reads the scene's irradiance volume instead, so the including
/// module must also splice in [`crate::irradiance_volume::lit_irradiance_volume_wgsl`].
///
/// A lightmap with a direction texture (`w` of the uniform) also rebalances its light per pixel
/// by the normal-mapped normal; see `baked_diffuse`.
///
/// `sample_lightmap` must be called in uniform control flow, before any `discard`.
pub(crate) const LIGHTMAP_WGSL: &str = r#"
@group(1) @binding(6) var lightmap_tex: texture_2d<f32>;
// `x` lightmap intensity, `y` `1.0` when a lightmap is bound, `z` `1.0` to read it bicubically,
// `w` `1.0` when a direction texture is bound.
@group(1) @binding(7) var<uniform> lightmap_params: vec4<f32>;
@group(1) @binding(8) var lightmap_sampler: sampler;
// `rgb` the direction toward the baked light as `direction * 0.5 + 0.5`, `a` its directionality.
@group(1) @binding(9) var lightmap_direction_tex: texture_2d<f32>;

// A lightmap read at one point: its light and, for a directional lightmap, the encoded direction
// (zero without one).
struct LightmapSample {
    light: vec3<f32>,
    direction: vec4<f32>,
}

// A mesh's lightmap UV inside its atlas rectangle `rect` = `(scale.xy, offset.xy)`.
fn lightmap_atlas_uv(uv: vec2<f32>, rect: vec4<f32>) -> vec2<f32> {
    return uv * rect.xy + rect.zw;
}

// `tex` at `uv` through a cubic B-spline over the nearest 4 x 4 texels. Along each axis the two
// outer pairs of texels are blended by placing one bilinear read between each pair, at the
// ratio of their weights, so four reads carry all sixteen.
fn lightmap_bicubic(tex: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {
    let size = vec2<f32>(textureDimensions(tex));
    let texel = uv * size - 0.5;
    let base = floor(texel);
    let f = texel - base;
    let f2 = f * f;
    let f3 = f2 * f;
    let w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0;
    let w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
    let w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
    let w3 = f3 / 6.0;
    let near = w0 + w1;
    let far = w2 + w3;
    // Texel centres sit at `index + 0.5`; `base` indexes the texel below and left of `uv`.
    let low = (base - 0.5 + w1 / near) / size;
    let high = (base + 1.5 + w3 / far) / size;
    let a = textureSample(tex, lightmap_sampler, vec2<f32>(low.x, low.y));
    let b = textureSample(tex, lightmap_sampler, vec2<f32>(high.x, low.y));
    let c = textureSample(tex, lightmap_sampler, vec2<f32>(low.x, high.y));
    let d = textureSample(tex, lightmap_sampler, vec2<f32>(high.x, high.y));
    return (a * near.x + b * far.x) * near.y + (c * near.x + d * far.x) * far.y;
}

// `tex`, laid out like the lightmap, at `uv` through the lightmap's filter. The branch reads a
// uniform, so control flow stays uniform.
fn lightmap_read(tex: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {
    if (u32(lightmap_params.z + 0.5) & 1u) != 0u {
        return lightmap_bicubic(tex, uv);
    }
    return textureSample(tex, lightmap_sampler, uv);
}

// The lightmap at `uv`, and its direction when one is bound.
// `lightmap_params` is a `@group(1)` uniform so both guards stay in uniform control flow.
fn sample_lightmap(uv: vec2<f32>) -> LightmapSample {
    var baked: LightmapSample;
    baked.light = vec3<f32>(0.0);
    baked.direction = vec4<f32>(0.0);
    if lightmap_params.y > 0.5 {
        baked.light = lightmap_read(lightmap_tex, uv).rgb;
        if lightmap_params.w > 0.5 {
            baked.direction = lightmap_read(lightmap_direction_tex, uv);
        }
    }
    return baked;
}

// How much more of a directional lightmap's light a surface with the normal-mapped normal `n`
// receives than one with the unmapped normal `geom_n`: the ratio of their half-Lambert terms
// toward the baked direction, blended toward `1.0` as the light spreads out. Exactly `1.0` where
// `n` is `geom_n` and for a lightmap without a direction.
fn lightmap_direction_scale(direction: vec4<f32>, n: vec3<f32>, geom_n: vec3<f32>) -> f32 {
    let d = direction.xyz * 2.0 - 1.0;
    let length2 = dot(d, d);
    if lightmap_params.w < 0.5 || length2 < 0.0025 {
        return 1.0;
    }
    let toward = d * inverseSqrt(length2);
    let mapped = dot(n, toward) * 0.5 + 0.5;
    let unmapped = max(dot(geom_n, toward) * 0.5 + 0.5, 1e-4);
    return 1.0 + (mapped / unmapped - 1.0) * clamp(direction.w, 0.0, 1.0);
}

// Baked diffuse light on a surface whose response to white ambient light of intensity 1.0 is
// `diffuse`. With a lightmap bound it is the lightmap's light: a texel of 1.0 lights the surface
// like that ambient light, rebalanced by its direction between the normal-mapped normal `n` and
// the unmapped `geom_n`. Without one it is the scene's irradiance volume at `world_pos` for `n`,
// which a mesh that moves can still receive.
fn baked_diffuse(
    baked: LightmapSample,
    diffuse: vec3<f32>,
    world_pos: vec3<f32>,
    n: vec3<f32>,
    geom_n: vec3<f32>,
) -> vec3<f32> {
    if lightmap_params.y > 0.5 {
        let scale = lightmap_direction_scale(baked.direction, n, geom_n);
        return diffuse * (max(baked.light, vec3<f32>(0.0)) * (max(lightmap_params.x, 0.0) * scale));
    }
    return diffuse * irradiance_volume_light(world_pos, n);
}
"#;
