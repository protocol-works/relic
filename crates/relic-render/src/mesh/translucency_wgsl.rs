//! Thin-surface translucency of the lit shaders (see
//! [`relic_core::StandardMaterial::with_translucency`]): the diffuse light a leaf, a sheet of
//! paper or a cloth lets through from the side facing away from the viewer.

/// WGSL helpers shared by the instanced, vertex-animated and skinned lit shaders. They read the
/// scene uniforms `u` and the image-based lighting bindings those shaders declare.
pub(crate) const TRANSLUCENCY_WGSL: &str = r#"
// Share of the diffuse light that crosses a surface, per colour channel. A translucent instance
// stores it where a refractive one keeps its absorption, and marks that with a negative
// thickness; every other surface lets nothing through.
fn translucency_of(volume: vec3<f32>, thickness: f32) -> vec3<f32> {
    if thickness >= 0.0 {
        return vec3<f32>(0.0);
    }
    return clamp(volume, vec3<f32>(0.0), vec3<f32>(1.0));
}

// Geometric normal on the side of the surface that the light towards `l` reaches. A translucent
// surface lit from behind looks its shadow up from that side, so it is shadowed by what stands
// between it and the light and not by itself.
fn lit_side_normal(geom_n: vec3<f32>, l: vec3<f32>, translucent: bool) -> vec3<f32> {
    if translucent && dot(geom_n, l) < 0.0 {
        return -geom_n;
    }
    return geom_n;
}

// Lambert lobe about the far side of a surface whose near normal makes `ndotl` with the light,
// wrapped a little past the terminator so that light crossing a leaf has no hard edge.
fn translucent_lobe(ndotl: f32) -> f32 {
    let wrap = 0.25;
    return clamp((wrap - ndotl) / ((1.0 + wrap) * (1.0 + wrap)), 0.0, 1.0);
}

// Light of one source leaving the surface towards the viewer: its reflection when the source
// is in front (`ndotl > 0`), plus what crosses the surface when it is translucent, where
// `through` is its diffuse response to transmitted light.
fn eval_direct_light(
    surf: BrdfSurface,
    l: vec3<f32>,
    ndotl: f32,
    radiance: vec3<f32>,
    through: vec3<f32>,
    translucent: bool,
) -> vec3<f32> {
    var lit = vec3<f32>(0.0);
    if ndotl > 0.0 {
        lit = eval_direct_brdf(surf, l, ndotl, radiance);
    }
    if translucent {
        lit += through * radiance * translucent_lobe(ndotl);
    }
    return lit;
}

// Ambient light arriving at the far side of a surface with near normal `n`: the environment
// or the studio hemisphere, the hemisphere lights (`hemi_back`) and the irradiance volume.
fn translucent_ambient(n: vec3<f32>, world_pos: vec3<f32>, hemi_back: vec3<f32>) -> vec3<f32> {
    let back = -n;
    let ibl_intensity = u.ibl_params.x;
    var light = hemi_back + irradiance_volume_light(world_pos, back);
    if ibl_intensity > 0.0 {
        let rot = rotate_env_y(back, u.ibl_params.y, u.ibl_params.z);
        light += textureSampleLevel(ibl_irradiance, ibl_sampler, rot, 0.0).rgb * ibl_intensity
            + u.ambient.rgb * u.ambient.w;
    } else {
        let hemi = mix(vec3<f32>(0.32, 0.30, 0.28), vec3<f32>(0.88, 0.92, 1.0), back.y * 0.5 + 0.5);
        light += hemi * u.ambient.rgb * u.ambient.w;
    }
    return light;
}
"#;
