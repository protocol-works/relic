//! Multi-ray cone tracing, linear surface albedo footprint sampling, and spotlight irradiance
//! integration for [`super::DynamicBounceSolver`].

use std::f32::consts::{FRAC_PI_4, TAU};

use glam::{Vec2, Vec3};

use super::{BounceEmitter, DynamicBounceConfig, MAX_BOUNCE_CONE_RAYS};
use crate::bake::{RUNTIME_DIRECT_LIGHT_SCALE, RUNTIME_MIN_LIGHT_DISTANCE_SQUARED};
use crate::camera::Ray;
use crate::material::{SpotLight, StandardMaterial};
use crate::math::{fract, smoothstep};
use crate::scene::NodeId;
use crate::texture::{Texture2D, TextureWrap, srgb_decode_table};
use crate::world::Scene;

/// Golden angle (`π * (3 - √5)`) used to distribute `> 5` cone rays evenly across a beam disk.
const GOLDEN_ANGLE: f32 = 2.399_963_1;

/// Raw undamped cone-bundle measurement for a single emitter on the current step.
#[derive(Clone, Copy, Debug)]
pub(super) struct RawBounceMeasurement {
    pub(super) hit_node: NodeId,
    pub(super) hit_point: Vec3,
    pub(super) hit_normal: Vec3,
    pub(super) surface_albedo: Vec3,
    pub(super) incoming_irradiance: Vec3,
    pub(super) unit_vpl_rgb: Vec3,
    pub(super) emitter_range: f32,
}

/// Traces `1..=9` cone rays for `emitter` against `scene` and integrates the energy-conserving
/// 1-bounce VPL measurement.
pub(super) fn measure_emitter_bounce(
    scene: &Scene,
    emitter: &BounceEmitter,
    config: &DynamicBounceConfig,
) -> Option<RawBounceMeasurement> {
    let dir = emitter.direction.normalize_or(Vec3::NEG_Y);
    let ref_up = if dir.y.abs() < 0.99 { Vec3::Y } else { Vec3::Z };
    let right = dir.cross(ref_up).normalize_or(Vec3::X);
    let up = right.cross(dir).normalize_or(Vec3::Y);

    let ray_count = config.rays_per_light.clamp(1, MAX_BOUNCE_CONE_RAYS);
    let inv_rays = 1.0 / (ray_count as f32);
    let clearance = config.min_hit_distance.max(0.0).min(emitter.range * 0.25);
    let trace_range = (emitter.range - clearance).max(1e-3);

    let cos_outer = emitter.outer_angle.cos();
    let cos_inner = emitter.inner_angle.cos().max(cos_outer + 1e-4);
    let cos_eff = 0.5 * (emitter.inner_angle.cos() + cos_outer);
    // Cone solid angle Ω = 2π * (1 - cos_eff); dividing by 4π (full-sphere VPL emission) yields
    // `0.5 * (1 - cos_eff)` so `4π * I_vpl <= Φ_spot` holds strictly across all cone angles.
    let sphere_flux_factor = 0.5 * (1.0 - cos_eff).clamp(1e-4, 1.0);
    let emitter_color = Vec3::from(emitter.color).max(Vec3::ZERO);
    let gobo_tex = emitter.gobo.and_then(|id| scene.texture(id));
    let spot_for_gobo = gobo_tex.is_some().then_some(SpotLight {
        position: emitter.position,
        direction: dir,
        color: emitter.color,
        intensity: emitter.intensity,
        range: emitter.range,
        inner_angle: emitter.inner_angle,
        outer_angle: emitter.outer_angle,
        cast_shadow: false,
        shadow_bias: 0.0012,
        shadow_light_radius: 0.0,
        gobo: emitter.gobo,
        world_origin: crate::WorldOrigin::ZERO,
    });

    let mut primary_node: Option<NodeId> = None;
    let mut best_weight = -1.0_f32;
    let mut weight_sum = 0.0_f32;
    let mut weighted_point = Vec3::ZERO;
    let mut weighted_normal = Vec3::ZERO;
    let mut weighted_albedo = Vec3::ZERO;
    let mut accum_irradiance = Vec3::ZERO;
    let mut accum_vpl_rgb = Vec3::ZERO;

    for ray_idx in 0..ray_count {
        let ray_dir = cone_ray_direction(dir, right, up, emitter.outer_angle, ray_idx, ray_count);
        let ray = Ray {
            origin: emitter.position + ray_dir * clearance,
            dir: ray_dir,
        };
        let Some(hit) = scene.trace_bounce_surface_within(&ray, trace_range) else {
            continue;
        };
        let cos_inc = (-ray_dir).dot(hit.normal);
        if cos_inc <= 1e-4 {
            continue;
        }
        let true_dist = clearance + hit.distance;
        let dist2 = true_dist * true_dist;
        if dist2 >= emitter.range * emitter.range {
            continue;
        }
        let r2 = (dist2 / (emitter.range * emitter.range)).clamp(0.0, 1.0);
        let window = 1.0 - r2 * r2;
        let window_atten = window * window;
        let cos_theta = ray_dir.dot(dir).clamp(-1.0, 1.0);
        let cone = smoothstep(cos_outer, cos_inner, cos_theta);
        if cone <= 0.0 || window_atten <= 0.0 {
            continue;
        }

        let mut gobo_filter = Vec3::ONE;
        if let (Some(tex), Some(spot)) = (gobo_tex, &spot_for_gobo) {
            gobo_filter = match spot.project_uv(hit.point) {
                Some([u, v]) => sample_gobo_linear(tex, Vec2::new(u, v)),
                None => Vec3::ZERO,
            };
            if gobo_filter.max_element() <= 0.0 {
                continue;
            }
        }

        let rho = sample_surface_reflectance(scene, hit.material, hit.uv);
        let inv_sq = 1.0 / dist2.max(RUNTIME_MIN_LIGHT_DISTANCE_SQUARED);
        let direct_irrad = emitter_color
            * gobo_filter
            * (emitter.intensity
                * RUNTIME_DIRECT_LIGHT_SCALE
                * inv_sq
                * window_atten
                * cone
                * cos_inc);

        let ray_vpl = rho
            * emitter_color
            * gobo_filter
            * (emitter.intensity * sphere_flux_factor * window_atten * cone * inv_rays);

        let geom_weight = (ray_vpl.x + ray_vpl.y + ray_vpl.z + 1e-4) * cone * window_atten;
        if geom_weight > best_weight {
            best_weight = geom_weight;
            primary_node = Some(hit.node);
        }
        weight_sum += geom_weight;
        weighted_point += hit.point * geom_weight;
        weighted_normal += hit.normal * geom_weight;
        weighted_albedo += rho * geom_weight;
        accum_irradiance += direct_irrad * inv_rays;
        accum_vpl_rgb += ray_vpl;
    }

    let hit_node = primary_node?;
    if weight_sum <= 0.0 {
        return None;
    }
    let inv_w = 1.0 / weight_sum;
    Some(RawBounceMeasurement {
        hit_node,
        hit_point: weighted_point * inv_w,
        hit_normal: (weighted_normal * inv_w).normalize_or(-dir),
        surface_albedo: (weighted_albedo * inv_w).clamp(Vec3::ZERO, Vec3::ONE),
        incoming_irradiance: accum_irradiance.max(Vec3::ZERO),
        unit_vpl_rgb: accum_vpl_rgb.max(Vec3::ZERO),
        emitter_range: emitter.range,
    })
}

#[inline]
fn cone_ray_direction(
    dir: Vec3,
    right: Vec3,
    up: Vec3,
    outer_angle: f32,
    ray_idx: u32,
    ray_count: u32,
) -> Vec3 {
    if ray_idx == 0 || ray_count <= 1 {
        return dir;
    }
    let outer_rays = ray_count - 1;
    let (theta, phi) = if outer_rays <= 4 {
        let frac_angle = outer_angle * 0.52;
        let azimuth = (ray_idx - 1) as f32 * (TAU / outer_rays as f32) + FRAC_PI_4;
        (frac_angle, azimuth)
    } else {
        let r = ((ray_idx as f32 - 0.5) / outer_rays as f32).sqrt() * 0.78;
        (outer_angle * r, ray_idx as f32 * GOLDEN_ANGLE)
    };
    let (sin_t, cos_t) = theta.sin_cos();
    let (sin_p, cos_p) = phi.sin_cos();
    (dir * cos_t + (right * cos_p + up * sin_p) * sin_t).normalize_or(dir)
}

/// Samples effective hemispherical linear RGB bounce reflectance (`0.0..=1.0` per channel) from
/// `material` and its optional `albedo_map` at `hit_uv`.
fn sample_surface_reflectance(scene: &Scene, material: &StandardMaterial, hit_uv: Vec2) -> Vec3 {
    let mut base = Vec3::from(material.color).clamp(Vec3::ZERO, Vec3::ONE);
    if let Some(tex_id) = material.albedo_map
        && let Some(map) = scene.texture(tex_id)
    {
        let uv_scale = Vec2::from(material.uv_scale);
        let uv = hit_uv * uv_scale + Vec2::from(material.uv_offset);
        base *= sample_albedo_footprint_linear(map, uv, uv_scale);
    }
    let metallic = material.metallic.clamp(0.0, 1.0);
    let roughness = material.roughness.clamp(0.0, 1.0);
    // Dielectrics reflect their full Lambertian base albedo; conductors tint reflected bounce light
    // by their metallic F0 (`base`) weighted by microfacet roughness scatter, staying `<= base <= 1`.
    let metal_scatter = 0.35 + 0.65 * roughness;
    let factor = (1.0 - metallic) + metallic * metal_scatter;
    (base * factor).clamp(Vec3::ZERO, Vec3::ONE)
}

/// Five-tap cross footprint sample in linear RGB so thin brick mortar or tile grout joints average
/// smoothly without flickering as a beam sweeps across textured surfaces.
fn sample_albedo_footprint_linear(map: &Texture2D, uv: Vec2, uv_scale: Vec2) -> Vec3 {
    if map.width() <= 4 || map.height() <= 4 {
        return sample_texel_linear(map, uv);
    }
    let du = (0.015 * uv_scale.x.abs().max(1.0)).min(0.06);
    let dv = (0.015 * uv_scale.y.abs().max(1.0)).min(0.06);
    let c = sample_texel_linear(map, uv);
    let s0 = sample_texel_linear(map, uv + Vec2::new(du, dv));
    let s1 = sample_texel_linear(map, uv + Vec2::new(-du, dv));
    let s2 = sample_texel_linear(map, uv + Vec2::new(du, -dv));
    let s3 = sample_texel_linear(map, uv + Vec2::new(-du, -dv));
    (c * 0.36 + (s0 + s1 + s2 + s3) * 0.16).clamp(Vec3::ZERO, Vec3::ONE)
}

#[inline]
fn wrap_coord(t: f32, mode: TextureWrap) -> f32 {
    match mode {
        TextureWrap::Repeat => fract(t),
        TextureWrap::ClampToEdge => t.clamp(0.0, 1.0),
        TextureWrap::MirrorRepeat => {
            let folded = fract(t * 0.5) * 2.0;
            if folded > 1.0 { 2.0 - folded } else { folded }
        }
    }
}

fn sample_texel_linear(map: &Texture2D, uv: Vec2) -> Vec3 {
    let (width, height) = (map.width().max(1), map.height().max(1));
    let x = ((wrap_coord(uv.x, map.wrap()) * width as f32) as u32).min(width - 1);
    let y = ((wrap_coord(uv.y, map.wrap()) * height as f32) as u32).min(height - 1);
    let offset = ((y * width + x) * 4) as usize;
    let Some(texel) = map.rgba().get(offset..offset + 3) else {
        return Vec3::ONE;
    };
    if map.srgb() {
        let lut = srgb_decode_table();
        Vec3::new(
            lut[texel[0] as usize],
            lut[texel[1] as usize],
            lut[texel[2] as usize],
        )
    } else {
        let inv = 1.0 / 255.0;
        Vec3::new(
            f32::from(texel[0]) * inv,
            f32::from(texel[1]) * inv,
            f32::from(texel[2]) * inv,
        )
    }
}

fn sample_gobo_linear(map: &Texture2D, uv: Vec2) -> Vec3 {
    let (width, height) = (map.width().max(1), map.height().max(1));
    let x = ((uv.x.clamp(0.0, 1.0) * width as f32) as u32).min(width - 1);
    let y = ((uv.y.clamp(0.0, 1.0) * height as f32) as u32).min(height - 1);
    let offset = ((y * width + x) * 4) as usize;
    let Some(texel) = map.rgba().get(offset..offset + 4) else {
        return Vec3::ONE;
    };
    let alpha = f32::from(texel[3]) / 255.0;
    if map.srgb() {
        let lut = srgb_decode_table();
        Vec3::new(
            lut[texel[0] as usize],
            lut[texel[1] as usize],
            lut[texel[2] as usize],
        ) * alpha
    } else {
        let scale = alpha / 255.0;
        Vec3::new(
            f32::from(texel[0]) * scale,
            f32::from(texel[1]) * scale,
            f32::from(texel[2]) * scale,
        )
    }
}
