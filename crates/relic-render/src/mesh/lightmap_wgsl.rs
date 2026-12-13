//! The lightmap WGSL every lit mesh shader shares: [`super::InstancedMeshPass`],
//! [`crate::VatMeshPass`] and [`crate::SkinnedMeshPass`] splice in this one module, so a baked
//! [`relic_core::Lightmap`] lights all three the same way.

/// The lightmap bindings of the `@group(1)` material layout and the three steps of reading
/// one: place the UV in the atlas (vertex stage), sample it, and add it to the diffuse light.
/// A mesh with no lightmap bound reads the scene's irradiance volume instead, so the including
/// module must also splice in [`crate::irradiance_volume::lit_irradiance_volume_wgsl`].
///
/// `sample_lightmap` must be called in uniform control flow, before any `discard`.
pub(crate) const LIGHTMAP_WGSL: &str = r#"
@group(1) @binding(6) var lightmap_tex: texture_2d<f32>;
// `x` lightmap intensity, `y` `1.0` when a lightmap is bound, `z` `1.0` to read it bicubically.
@group(1) @binding(7) var<uniform> lightmap_params: vec4<f32>;
@group(1) @binding(8) var lightmap_sampler: sampler;

// A mesh's lightmap UV inside its atlas rectangle `rect` = `(scale.xy, offset.xy)`.
fn lightmap_atlas_uv(uv: vec2<f32>, rect: vec4<f32>) -> vec2<f32> {
    return uv * rect.xy + rect.zw;
}

// The lightmap at `uv` through a cubic B-spline over the nearest 4 x 4 texels. Along each axis
// the two outer pairs of texels are blended by placing one bilinear read between each pair, at
// the ratio of their weights, so four reads carry all sixteen.
fn sample_lightmap_bicubic(uv: vec2<f32>) -> vec3<f32> {
    let size = vec2<f32>(textureDimensions(lightmap_tex));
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
    let a = textureSample(lightmap_tex, lightmap_sampler, vec2<f32>(low.x, low.y)).rgb;
    let b = textureSample(lightmap_tex, lightmap_sampler, vec2<f32>(high.x, low.y)).rgb;
    let c = textureSample(lightmap_tex, lightmap_sampler, vec2<f32>(low.x, high.y)).rgb;
    let d = textureSample(lightmap_tex, lightmap_sampler, vec2<f32>(high.x, high.y)).rgb;
    return (a * near.x + b * far.x) * near.y + (c * near.x + d * far.x) * far.y;
}

// The lightmap texel at `uv`. The branch reads a uniform, so control flow stays uniform.
fn sample_lightmap(uv: vec2<f32>) -> vec3<f32> {
    if lightmap_params.z > 0.5 {
        return sample_lightmap_bicubic(uv);
    }
    return textureSample(lightmap_tex, lightmap_sampler, uv).rgb;
}

// Baked diffuse light on a surface whose response to white ambient light of intensity 1.0 is
// `diffuse`. With a lightmap bound it is the lightmap `texel`: a texel of 1.0 lights the surface
// like that ambient light. Without one it is the scene's irradiance volume at `world_pos` for
// the unit normal `n`, which a mesh that moves can still receive.
fn baked_diffuse(texel: vec3<f32>, diffuse: vec3<f32>, world_pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    if lightmap_params.y > 0.5 {
        return diffuse * (max(texel, vec3<f32>(0.0)) * max(lightmap_params.x, 0.0));
    }
    return diffuse * irradiance_volume_light(world_pos, n);
}
"#;
