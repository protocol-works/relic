//! Surface-profile evaluation and light-loop dispatch WGSL macros for rectangular, circular disc,
//! and capsule / tube Linearly Transformed Cosine (LTC) area lights.

/// Generates `f32` rect, disc, and tube area-light shading functions for either `BrdfSurface` or
/// `CoatedBrdfSurface` (`clearcoat` + `sheen` physical lobes).
macro_rules! ltc_coated_surface_evals_f32_literal {
    ($surf_ty:literal, $rect_fn:literal, $disc_fn:literal, $tube_fn:literal) => {
        concat!(
            "\nfn ",
            $rect_fn,
            "(\n    surf: ",
            $surf_ty,
            r#",
    roughness: f32,
    cc_rough: f32,
    sheen_rough: f32,
    rel: vec3<f32>,
    half_x: vec3<f32>,
    half_y: vec3<f32>,
    radiance: vec3<f32>,
) -> vec3<f32> {
    if (dot(cross(half_y, half_x), rel) >= 0.0) {
        return vec3<f32>(0.0);
    }
    let c0 = rel + half_x + half_y;
    let c1 = rel - half_x + half_y;
    let c2 = rel - half_x - half_y;
    let c3 = rel + half_x - half_y;
    let frame = ltc_frame(surf.n, surf.v);

    let diffuse = ltc_polygon(frame, c0, c1, c2, c3);
    let spec = ltc_specular(frame, surf.ndotv, roughness, c0, c1, c2, c3);
    let kd = vec3<f32>(1.0) - f_schlick(surf.ndotv, surf.f0);
    let spec_ms = (surf.f0 * spec.x + (vec3<f32>(1.0) - surf.f0) * spec.y)
        * (vec3<f32>(1.0) + surf.f0 * surf.ms_k);
    var lit = kd * surf.albedo_diff * (PI * diffuse) + spec_ms;

    if (surf.sheen_inv_alpha > 0.0) {
        let sheen_albedo = sample_brdf_lut(vec2<f32>(surf.ndotv, sheen_rough)).z;
        lit += surf.sheen_scaled * (sheen_albedo * diffuse);
    }
    if (surf.clearcoat > 0.0) {
        let coat = ltc_specular(frame, surf.ndotv, cc_rough, c0, c1, c2, c3);
        let f_coat = 0.04 + 0.96 * pow5(clamp(1.0 - surf.ndotv, 0.0, 1.0));
        lit = lit * (1.0 - surf.clearcoat * f_coat)
            + vec3<f32>(surf.clearcoat * (0.04 * coat.x + 0.96 * coat.y));
    }
    return lit * radiance;
}
"#,
            "\nfn ",
            $disc_fn,
            "(\n    surf: ",
            $surf_ty,
            r#",
    roughness: f32,
    cc_rough: f32,
    sheen_rough: f32,
    rel: vec3<f32>,
    half_x: vec3<f32>,
    half_y: vec3<f32>,
    two_sided: f32,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let facing = dot(cross(half_y, half_x), rel);
    if ((two_sided < 0.5 && facing >= 0.0) || abs(facing) <= 1e-7) {
        return vec3<f32>(0.0);
    }
    let hx = select(half_x, -half_x, facing > 0.0);
    let frame = ltc_frame(surf.n, surf.v);

    let diffuse = ltc_disc_form_factor(frame, rel, hx, half_y);
    let spec = ltc_disc_specular(frame, surf.ndotv, roughness, rel, hx, half_y);
    let kd = vec3<f32>(1.0) - f_schlick(surf.ndotv, surf.f0);
    let spec_ms = (surf.f0 * spec.x + (vec3<f32>(1.0) - surf.f0) * spec.y)
        * (vec3<f32>(1.0) + surf.f0 * surf.ms_k);
    var lit = kd * surf.albedo_diff * (PI * diffuse) + spec_ms;

    if (surf.sheen_inv_alpha > 0.0) {
        let sheen_albedo = sample_brdf_lut(vec2<f32>(surf.ndotv, sheen_rough)).z;
        lit += surf.sheen_scaled * (sheen_albedo * diffuse);
    }
    if (surf.clearcoat > 0.0) {
        let coat = ltc_disc_specular(frame, surf.ndotv, cc_rough, rel, hx, half_y);
        let f_coat = 0.04 + 0.96 * pow5(clamp(1.0 - surf.ndotv, 0.0, 1.0));
        lit = lit * (1.0 - surf.clearcoat * f_coat)
            + vec3<f32>(surf.clearcoat * (0.04 * coat.x + 0.96 * coat.y));
    }
    return lit * radiance;
}
"#,
            "\nfn ",
            $tube_fn,
            "(\n    surf: ",
            $surf_ty,
            r#",
    roughness: f32,
    cc_rough: f32,
    sheen_rough: f32,
    rel: vec3<f32>,
    half_vec: vec3<f32>,
    radius: f32,
    axis: vec3<f32>,
    half_len: f32,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let frame = ltc_frame(surf.n, surf.v);

    let diffuse = ltc_tube_form_factor(frame, rel, half_vec, axis, half_len, radius);
    let spec = ltc_tube_specular(frame, surf.ndotv, roughness, rel, half_vec, axis, half_len, radius);
    let kd = vec3<f32>(1.0) - f_schlick(surf.ndotv, surf.f0);
    let spec_ms = (surf.f0 * spec.x + (vec3<f32>(1.0) - surf.f0) * spec.y)
        * (vec3<f32>(1.0) + surf.f0 * surf.ms_k);
    var lit = kd * surf.albedo_diff * (PI * diffuse) + spec_ms;

    if (surf.sheen_inv_alpha > 0.0) {
        let sheen_albedo = sample_brdf_lut(vec2<f32>(surf.ndotv, sheen_rough)).z;
        lit += surf.sheen_scaled * (sheen_albedo * diffuse);
    }
    if (surf.clearcoat > 0.0) {
        let coat = ltc_tube_specular(frame, surf.ndotv, cc_rough, rel, half_vec, axis, half_len, radius);
        let f_coat = 0.04 + 0.96 * pow5(clamp(1.0 - surf.ndotv, 0.0, 1.0));
        lit = lit * (1.0 - surf.clearcoat * f_coat)
            + vec3<f32>(surf.clearcoat * (0.04 * coat.x + 0.96 * coat.y));
    }
    return lit * radiance;
}
"#,
        )
    };
}
pub(crate) use ltc_coated_surface_evals_f32_literal;

/// Generates mixed-precision (`f16` surface) rect, disc, and tube area-light shading functions for
/// either `BrdfSurface` or `CoatedBrdfSurface`.
macro_rules! ltc_coated_surface_evals_f16_literal {
    ($surf_ty:literal, $rect_fn:literal, $disc_fn:literal, $tube_fn:literal) => {
        concat!(
            "\nfn ",
            $rect_fn,
            "(\n    surf: ",
            $surf_ty,
            r#",
    roughness: f32,
    cc_rough: f32,
    sheen_rough: f32,
    rel: vec3<f32>,
    half_x: vec3<f32>,
    half_y: vec3<f32>,
    radiance: vec3<f32>,
) -> vec3<f32> {
    if (dot(cross(half_y, half_x), rel) >= 0.0) {
        return vec3<f32>(0.0);
    }
    let c0 = rel + half_x + half_y;
    let c1 = rel - half_x + half_y;
    let c2 = rel - half_x - half_y;
    let c3 = rel + half_x - half_y;
    let n_f = vec3<f32>(surf.n);
    let v_f = vec3<f32>(surf.v);
    let ndotv_f = f32(surf.ndotv);
    let f0_f = vec3<f32>(surf.f0);
    let frame = ltc_frame(n_f, v_f);

    let diffuse = ltc_polygon(frame, c0, c1, c2, c3);
    let spec = ltc_specular(frame, ndotv_f, roughness, c0, c1, c2, c3);
    let kd = vec3<f32>(1.0) - f_schlick(ndotv_f, f0_f);
    let spec_ms = (f0_f * spec.x + (vec3<f32>(1.0) - f0_f) * spec.y)
        * (vec3<f32>(1.0) + f0_f * f32(surf.ms_k));
    var lit = kd * vec3<f32>(surf.albedo_diff) * (PI * diffuse) + spec_ms;

    if (surf.sheen_inv_alpha > 0.0h) {
        let sheen_albedo = sample_brdf_lut(vec2<f32>(ndotv_f, sheen_rough)).z;
        lit += vec3<f32>(surf.sheen_scaled) * (sheen_albedo * diffuse);
    }
    if (surf.clearcoat > 0.0h) {
        let cc_f = f32(surf.clearcoat);
        let coat = ltc_specular(frame, ndotv_f, cc_rough, c0, c1, c2, c3);
        let f_coat = 0.04 + 0.96 * pow5(clamp(1.0 - ndotv_f, 0.0, 1.0));
        lit = lit * (1.0 - cc_f * f_coat)
            + vec3<f32>(cc_f * (0.04 * coat.x + 0.96 * coat.y));
    }
    return lit * radiance;
}
"#,
            "\nfn ",
            $disc_fn,
            "(\n    surf: ",
            $surf_ty,
            r#",
    roughness: f32,
    cc_rough: f32,
    sheen_rough: f32,
    rel: vec3<f32>,
    half_x: vec3<f32>,
    half_y: vec3<f32>,
    two_sided: f32,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let facing = dot(cross(half_y, half_x), rel);
    if ((two_sided < 0.5 && facing >= 0.0) || abs(facing) <= 1e-7) {
        return vec3<f32>(0.0);
    }
    let hx = select(half_x, -half_x, facing > 0.0);
    let n_f = vec3<f32>(surf.n);
    let v_f = vec3<f32>(surf.v);
    let ndotv_f = f32(surf.ndotv);
    let f0_f = vec3<f32>(surf.f0);
    let frame = ltc_frame(n_f, v_f);

    let diffuse = ltc_disc_form_factor(frame, rel, hx, half_y);
    let spec = ltc_disc_specular(frame, ndotv_f, roughness, rel, hx, half_y);
    let kd = vec3<f32>(1.0) - f_schlick(ndotv_f, f0_f);
    let spec_ms = (f0_f * spec.x + (vec3<f32>(1.0) - f0_f) * spec.y)
        * (vec3<f32>(1.0) + f0_f * f32(surf.ms_k));
    var lit = kd * vec3<f32>(surf.albedo_diff) * (PI * diffuse) + spec_ms;

    if (surf.sheen_inv_alpha > 0.0h) {
        let sheen_albedo = sample_brdf_lut(vec2<f32>(ndotv_f, sheen_rough)).z;
        lit += vec3<f32>(surf.sheen_scaled) * (sheen_albedo * diffuse);
    }
    if (surf.clearcoat > 0.0h) {
        let cc_f = f32(surf.clearcoat);
        let coat = ltc_disc_specular(frame, ndotv_f, cc_rough, rel, hx, half_y);
        let f_coat = 0.04 + 0.96 * pow5(clamp(1.0 - ndotv_f, 0.0, 1.0));
        lit = lit * (1.0 - cc_f * f_coat)
            + vec3<f32>(cc_f * (0.04 * coat.x + 0.96 * coat.y));
    }
    return lit * radiance;
}
"#,
            "\nfn ",
            $tube_fn,
            "(\n    surf: ",
            $surf_ty,
            r#",
    roughness: f32,
    cc_rough: f32,
    sheen_rough: f32,
    rel: vec3<f32>,
    half_vec: vec3<f32>,
    radius: f32,
    axis: vec3<f32>,
    half_len: f32,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let n_f = vec3<f32>(surf.n);
    let v_f = vec3<f32>(surf.v);
    let ndotv_f = f32(surf.ndotv);
    let f0_f = vec3<f32>(surf.f0);
    let frame = ltc_frame(n_f, v_f);

    let diffuse = ltc_tube_form_factor(frame, rel, half_vec, axis, half_len, radius);
    let spec = ltc_tube_specular(frame, ndotv_f, roughness, rel, half_vec, axis, half_len, radius);
    let kd = vec3<f32>(1.0) - f_schlick(ndotv_f, f0_f);
    let spec_ms = (f0_f * spec.x + (vec3<f32>(1.0) - f0_f) * spec.y)
        * (vec3<f32>(1.0) + f0_f * f32(surf.ms_k));
    var lit = kd * vec3<f32>(surf.albedo_diff) * (PI * diffuse) + spec_ms;

    if (surf.sheen_inv_alpha > 0.0h) {
        let sheen_albedo = sample_brdf_lut(vec2<f32>(ndotv_f, sheen_rough)).z;
        lit += vec3<f32>(surf.sheen_scaled) * (sheen_albedo * diffuse);
    }
    if (surf.clearcoat > 0.0h) {
        let cc_f = f32(surf.clearcoat);
        let coat = ltc_tube_specular(frame, ndotv_f, cc_rough, rel, half_vec, axis, half_len, radius);
        let f_coat = 0.04 + 0.96 * pow5(clamp(1.0 - ndotv_f, 0.0, 1.0));
        lit = lit * (1.0 - cc_f * f_coat)
            + vec3<f32>(cc_f * (0.04 * coat.x + 0.96 * coat.y));
    }
    return lit * radiance;
}
"#,
        )
    };
}
pub(crate) use ltc_coated_surface_evals_f16_literal;

/// Isotropic `f32` `LeanBrdfSurface` rect, disc, and tube area-light shading functions.
macro_rules! ltc_lean_surface_evals_f32_literal {
    () => {
        r#"
fn eval_lean_rect_area_light(
    surf: LeanBrdfSurface,
    roughness: f32,
    rel: vec3<f32>,
    half_x: vec3<f32>,
    half_y: vec3<f32>,
    radiance: vec3<f32>,
) -> vec3<f32> {
    if dot(cross(half_y, half_x), rel) >= 0.0 {
        return vec3<f32>(0.0);
    }
    let c0 = rel + half_x + half_y;
    let c1 = rel - half_x + half_y;
    let c2 = rel - half_x - half_y;
    let c3 = rel + half_x - half_y;
    let frame = ltc_frame(surf.n, surf.v);

    let diffuse = ltc_polygon(frame, c0, c1, c2, c3);
    let spec = ltc_specular(frame, surf.ndotv, roughness, c0, c1, c2, c3);
    let kd = vec3<f32>(1.0) - f_schlick(surf.ndotv, surf.f0);
    let spec_ms = (surf.f0 * spec.x + (vec3<f32>(1.0) - surf.f0) * spec.y)
        * (vec3<f32>(1.0) + surf.f0 * surf.ms_k);
    let lit = kd * surf.albedo_diff * (PI * diffuse) + spec_ms;
    return lit * radiance;
}

fn eval_lean_disc_area_light(
    surf: LeanBrdfSurface,
    roughness: f32,
    rel: vec3<f32>,
    half_x: vec3<f32>,
    half_y: vec3<f32>,
    two_sided: f32,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let facing = dot(cross(half_y, half_x), rel);
    if ((two_sided < 0.5 && facing >= 0.0) || abs(facing) <= 1e-7) {
        return vec3<f32>(0.0);
    }
    let hx = select(half_x, -half_x, facing > 0.0);
    let frame = ltc_frame(surf.n, surf.v);

    let diffuse = ltc_disc_form_factor(frame, rel, hx, half_y);
    let spec = ltc_disc_specular(frame, surf.ndotv, roughness, rel, hx, half_y);
    let kd = vec3<f32>(1.0) - f_schlick(surf.ndotv, surf.f0);
    let spec_ms = (surf.f0 * spec.x + (vec3<f32>(1.0) - surf.f0) * spec.y)
        * (vec3<f32>(1.0) + surf.f0 * surf.ms_k);
    let lit = kd * surf.albedo_diff * (PI * diffuse) + spec_ms;
    return lit * radiance;
}

fn eval_lean_tube_area_light(
    surf: LeanBrdfSurface,
    roughness: f32,
    rel: vec3<f32>,
    half_vec: vec3<f32>,
    radius: f32,
    axis: vec3<f32>,
    half_len: f32,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let frame = ltc_frame(surf.n, surf.v);

    let diffuse = ltc_tube_form_factor(frame, rel, half_vec, axis, half_len, radius);
    let spec = ltc_tube_specular(frame, surf.ndotv, roughness, rel, half_vec, axis, half_len, radius);
    let kd = vec3<f32>(1.0) - f_schlick(surf.ndotv, surf.f0);
    let spec_ms = (surf.f0 * spec.x + (vec3<f32>(1.0) - surf.f0) * spec.y)
        * (vec3<f32>(1.0) + surf.f0 * surf.ms_k);
    let lit = kd * surf.albedo_diff * (PI * diffuse) + spec_ms;
    return lit * radiance;
}
"#
    };
}
pub(crate) use ltc_lean_surface_evals_f32_literal;

/// Mixed-precision (`f16` `LeanBrdfSurface`) rect, disc, and tube area-light shading functions.
macro_rules! ltc_lean_surface_evals_f16_literal {
    () => {
        r#"
fn eval_lean_rect_area_light_h(
    surf: LeanBrdfSurface,
    roughness: f32,
    rel: vec3<f32>,
    half_x: vec3<f32>,
    half_y: vec3<f32>,
    radiance: vec3<f32>,
) -> vec3<f32> {
    if (dot(cross(half_y, half_x), rel) >= 0.0) {
        return vec3<f32>(0.0);
    }
    let c0 = rel + half_x + half_y;
    let c1 = rel - half_x + half_y;
    let c2 = rel - half_x - half_y;
    let c3 = rel + half_x - half_y;
    let n_f = vec3<f32>(surf.n);
    let v_f = vec3<f32>(surf.v);
    let ndotv_f = f32(surf.ndotv);
    let f0_f = vec3<f32>(surf.f0);
    let frame = ltc_frame(n_f, v_f);

    let diffuse = ltc_polygon(frame, c0, c1, c2, c3);
    let spec = ltc_specular(frame, ndotv_f, roughness, c0, c1, c2, c3);
    let kd = vec3<f32>(1.0) - f_schlick(ndotv_f, f0_f);
    let spec_ms = (f0_f * spec.x + (vec3<f32>(1.0) - f0_f) * spec.y)
        * (vec3<f32>(1.0) + f0_f * f32(surf.ms_k));
    let lit = kd * vec3<f32>(surf.albedo_diff) * (PI * diffuse) + spec_ms;
    return lit * radiance;
}

fn eval_lean_disc_area_light_h(
    surf: LeanBrdfSurface,
    roughness: f32,
    rel: vec3<f32>,
    half_x: vec3<f32>,
    half_y: vec3<f32>,
    two_sided: f32,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let facing = dot(cross(half_y, half_x), rel);
    if ((two_sided < 0.5 && facing >= 0.0) || abs(facing) <= 1e-7) {
        return vec3<f32>(0.0);
    }
    let hx = select(half_x, -half_x, facing > 0.0);
    let n_f = vec3<f32>(surf.n);
    let v_f = vec3<f32>(surf.v);
    let ndotv_f = f32(surf.ndotv);
    let f0_f = vec3<f32>(surf.f0);
    let frame = ltc_frame(n_f, v_f);

    let diffuse = ltc_disc_form_factor(frame, rel, hx, half_y);
    let spec = ltc_disc_specular(frame, ndotv_f, roughness, rel, hx, half_y);
    let kd = vec3<f32>(1.0) - f_schlick(ndotv_f, f0_f);
    let spec_ms = (f0_f * spec.x + (vec3<f32>(1.0) - f0_f) * spec.y)
        * (vec3<f32>(1.0) + f0_f * f32(surf.ms_k));
    let lit = kd * vec3<f32>(surf.albedo_diff) * (PI * diffuse) + spec_ms;
    return lit * radiance;
}

fn eval_lean_tube_area_light_h(
    surf: LeanBrdfSurface,
    roughness: f32,
    rel: vec3<f32>,
    half_vec: vec3<f32>,
    radius: f32,
    axis: vec3<f32>,
    half_len: f32,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let n_f = vec3<f32>(surf.n);
    let v_f = vec3<f32>(surf.v);
    let ndotv_f = f32(surf.ndotv);
    let f0_f = vec3<f32>(surf.f0);
    let frame = ltc_frame(n_f, v_f);

    let diffuse = ltc_tube_form_factor(frame, rel, half_vec, axis, half_len, radius);
    let spec = ltc_tube_specular(frame, ndotv_f, roughness, rel, half_vec, axis, half_len, radius);
    let kd = vec3<f32>(1.0) - f_schlick(ndotv_f, f0_f);
    let spec_ms = (f0_f * spec.x + (vec3<f32>(1.0) - f0_f) * spec.y)
        * (vec3<f32>(1.0) + f0_f * f32(surf.ms_k));
    let lit = kd * vec3<f32>(surf.albedo_diff) * (PI * diffuse) + spec_ms;
    return lit * radiance;
}
"#
    };
}
pub(crate) use ltc_lean_surface_evals_f16_literal;

/// Light-loop dispatch tail (`kind >= 3.5` -> `4.0` Rect, `5.0` Disc, `6.0` Tube) for coated and
/// full-physical shader profiles.
macro_rules! ltc_physical_light_dispatch_literal {
    ($rect_fn:literal, $disc_fn:literal, $tube_fn:literal) => {
        concat!(
            r#"            } else if (has_area_lights) {
                if (kind < 4.5) {
                    let color_int = light.color_intensity;
                    if (color_int.w > 0.0) {
                        lo += "#,
            $rect_fn,
            r#"(
                            surf, roughness, cc_rough, sheen_rough,
                            pos_kind.xyz - in.world_pos,
                            light.dir_range.xyz,
                            light.spot_shadow.xyz,
                            color_int.rgb * color_int.w,
                        );
                    }
                } else if (kind < 5.5) {
                    let color_int = light.color_intensity;
                    if (color_int.w > 0.0) {
                        lo += "#,
            $disc_fn,
            r#"(
                            surf, roughness, cc_rough, sheen_rough,
                            pos_kind.xyz - in.world_pos,
                            light.dir_range.xyz,
                            light.spot_shadow.xyz,
                            light.dir_range.w,
                            color_int.rgb * color_int.w,
                        );
                    }
                } else {
                    let color_int = light.color_intensity;
                    if (color_int.w > 0.0) {
                        lo += "#,
            $tube_fn,
            r#"(
                            surf, roughness, cc_rough, sheen_rough,
                            pos_kind.xyz - in.world_pos,
                            light.dir_range.xyz,
                            light.dir_range.w,
                            light.spot_shadow.xyz,
                            light.spot_shadow.w,
                            color_int.rgb * color_int.w,
                        );
                    }
                }
            }
"#,
        )
    };
}
pub(crate) use ltc_physical_light_dispatch_literal;

/// Light-loop dispatch tail (`kind >= 3.5` -> `4.0` Rect, `5.0` Disc, `6.0` Tube) for lean
/// isotropic shader profiles.
macro_rules! ltc_lean_light_dispatch_literal {
    ($rect_fn:literal, $disc_fn:literal, $tube_fn:literal) => {
        concat!(
            r#"            } else if (has_area_lights) {
                if (kind < 4.5) {
                    let color_int = light.color_intensity;
                    if (color_int.w > 0.0) {
                        lo += "#,
            $rect_fn,
            r#"(
                            surf,
                            roughness,
                            pos_kind.xyz - in.world_pos,
                            light.dir_range.xyz,
                            light.spot_shadow.xyz,
                            color_int.rgb * color_int.w,
                        );
                    }
                } else if (kind < 5.5) {
                    let color_int = light.color_intensity;
                    if (color_int.w > 0.0) {
                        lo += "#,
            $disc_fn,
            r#"(
                            surf,
                            roughness,
                            pos_kind.xyz - in.world_pos,
                            light.dir_range.xyz,
                            light.spot_shadow.xyz,
                            light.dir_range.w,
                            color_int.rgb * color_int.w,
                        );
                    }
                } else {
                    let color_int = light.color_intensity;
                    if (color_int.w > 0.0) {
                        lo += "#,
            $tube_fn,
            r#"(
                            surf,
                            roughness,
                            pos_kind.xyz - in.world_pos,
                            light.dir_range.xyz,
                            light.dir_range.w,
                            light.spot_shadow.xyz,
                            light.spot_shadow.w,
                            color_int.rgb * color_int.w,
                        );
                    }
                }
            }
"#,
        )
    };
}
pub(crate) use ltc_lean_light_dispatch_literal;
