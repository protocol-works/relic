//! The lightmap WGSL every lit mesh shader shares: [`super::InstancedMeshPass`],
//! [`crate::VatMeshPass`] and [`crate::SkinnedMeshPass`] splice in this one module, so a baked
//! [`relic_core::Lightmap`] lights all three the same way.

/// The lightmap bindings of the `@group(1)` material layout and the three steps of reading
/// one: place the UV in the atlas (vertex stage), sample it, and add it to the diffuse light.
///
/// `sample_lightmap` must be called in uniform control flow, before any `discard`.
pub(crate) const LIGHTMAP_WGSL: &str = r#"
@group(1) @binding(6) var lightmap_tex: texture_2d<f32>;
// `x` lightmap intensity (`0.0` = no lightmap).
@group(1) @binding(7) var<uniform> lightmap_params: vec4<f32>;
@group(1) @binding(8) var lightmap_sampler: sampler;

// A mesh's lightmap UV inside its atlas rectangle `rect` = `(scale.xy, offset.xy)`.
fn lightmap_atlas_uv(uv: vec2<f32>, rect: vec4<f32>) -> vec2<f32> {
    return uv * rect.xy + rect.zw;
}

fn sample_lightmap(uv: vec2<f32>) -> vec3<f32> {
    return textureSample(lightmap_tex, lightmap_sampler, uv).rgb;
}

// Baked diffuse light on a surface whose response to white ambient light of intensity 1.0 is
// `diffuse`: a texel of 1.0 lights the surface like that ambient light.
fn lightmap_diffuse(texel: vec3<f32>, diffuse: vec3<f32>) -> vec3<f32> {
    let scale = max(lightmap_params.x, 0.0);
    if scale > 0.0 {
        return diffuse * (max(texel, vec3<f32>(0.0)) * scale);
    }
    return vec3<f32>(0.0);
}
"#;
