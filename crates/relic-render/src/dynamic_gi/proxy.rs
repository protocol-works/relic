//! Scene geometry proxy & light extraction for [`super::DynamicGiPass`].
//!
//! Converts opaque [`relic_core::Scene`] meshes and instanced geometry into compact 128-byte
//! oriented shape proxies (`OBB`, `Sphere`, `Quad`, `Cylinder`) with cached linear texture-average
//! albedo and emissive radiance, plus up to [`MAX_DYNAMIC_GI_LIGHTS`] direct lights.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use relic_core::{
    Geometry, Scene, StandardMaterial, Texture2D, TextureId, bounding_sphere_of_aabb,
    color::srgb_channel_to_linear, transform_aabb,
};

/// Maximum number of opaque geometry proxies uploaded to the dynamic-GI raytracer per frame.
pub const MAX_DYNAMIC_GI_PROXIES: usize = 512;

/// Maximum number of direct scene lights evaluated at secondary dynamic-GI ray hits.
pub const MAX_DYNAMIC_GI_LIGHTS: usize = 32;

/// Shape tag in [`GpuGiProxy::shape_params`]`[3]`: oriented bounding box (`[-hx..hx, -hy..hy, -hz..hz]`).
pub(crate) const GI_SHAPE_OBB: f32 = 0.0;
/// Shape tag in [`GpuGiProxy::shape_params`]`[3]`: local sphere (`radius = shape_params[0]`).
pub(crate) const GI_SHAPE_SPHERE: f32 = 1.0;
/// Shape tag in [`GpuGiProxy::shape_params`]`[3]`: local `XZ` quad at `y = 0` (`[-hw..hw, 0, -hh..hh]`).
pub(crate) const GI_SHAPE_QUAD: f32 = 2.0;
/// Shape tag in [`GpuGiProxy::shape_params`]`[3]`: local `Y`-axis cylinder (`radius = x`, `half_h = y`).
pub(crate) const GI_SHAPE_CYLINDER: f32 = 3.0;

/// GPU-ready 128-byte oriented surface proxy for world-space probe raytracing.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuGiProxy {
    /// Column-major world → local matrix (`t` along unnormalized local ray equals world metres).
    pub inv_world: [[f32; 4]; 4],
    /// Conservative world-space bounding sphere `[cx, cy, cz, radius]` for 5-ALU ray early-out.
    pub world_sphere: [f32; 4],
    /// Local shape dimensions (`xyz`) and shape kind (`w`: `0` OBB, `1` Sphere, `2` Quad,
    /// `3` Cylinder).
    pub shape_params: [f32; 4],
    /// Linear diffuse reflectance `rgb = base_color * (1 - metallic)` and bitflags `w`
    /// (`bit 0 = cast_shadow`, `bit 1 = double_sided`).
    pub albedo_flags: [f32; 4],
    /// Linear self-emission radiance `rgb` and perceptual roughness `w`.
    pub emissive_rough: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuGiProxy>() == 128);
const _: () = assert!(std::mem::size_of::<GpuGiProxy>().is_multiple_of(16));

/// GPU-ready 64-byte direct light evaluated at probe ray hit points.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuGiLight {
    /// `xyz` = world position (point/spot/area) or unit direction toward light (directional);
    /// `w` = kind (`0.0` directional, `1.0` point, `2.0` spot, `3.0` rect area).
    pub pos_kind: [f32; 4],
    /// `xyz` = unit axis from surface toward spot source (`-spot.direction`) or area outward
    /// normal; `w` = cutoff range (`0.0` = infinite).
    pub dir_range: [f32; 4],
    /// `rgb` = linear light color, `w` = light intensity.
    pub color_intensity: [f32; 4],
    /// `x` = `cos(inner_angle)` (spot) or `area` (rect), `y` = `cos(outer_angle)` (spot) or
    /// `two_sided` (`1.0`/`0.0`), `z` = `1.0` when shadow-occluding else `0.0`, `w` = `0.0`.
    pub cone_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuGiLight>() == 64);
const _: () = assert!(std::mem::size_of::<GpuGiLight>().is_multiple_of(16));

/// Extracted sky/ground ambient radiance, direct-light chromaticity, and light array for one frame.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ExtractedGiLighting {
    pub lights: [GpuGiLight; MAX_DYNAMIC_GI_LIGHTS],
    pub light_count: u32,
    pub sky_up: [f32; 3],
    pub sky_ground: [f32; 3],
    pub direct_chroma: [f32; 3],
}

/// Zero-churn reusable extractor converting a [`Scene`] into [`GpuGiProxy`] and [`GpuGiLight`]
/// slices with bounded texture-average memoization.
#[derive(Debug, Default)]
pub(crate) struct ProxyExtractor {
    proxies: Vec<GpuGiProxy>,
    tex_avg_cache: HashMap<u64, [f32; 3]>,
}

impl ProxyExtractor {
    /// Current extracted proxy slice.
    #[inline]
    pub(crate) fn proxies(&self) -> &[GpuGiProxy] {
        &self.proxies
    }

    /// Rebuilds the proxy list and direct light list for `scene`.
    pub(crate) fn extract(
        &mut self,
        scene: &Scene,
        worlds: &[Mat4],
        render_origin: glam::DVec3,
    ) -> ExtractedGiLighting {
        if self.tex_avg_cache.len() > 256 {
            self.tex_avg_cache.clear();
        }
        self.proxies.clear();

        let visible = scene.graph().world_visibility_slice();

        for entry in scene.meshes() {
            if self.proxies.len() >= MAX_DYNAMIC_GI_PROXIES {
                break;
            }
            let node_idx = entry.node.index();
            if !visible.get(node_idx).copied().unwrap_or(true) {
                continue;
            }
            if entry.shader.is_some() || !is_gi_proxy_material(&entry.material) {
                continue;
            }
            let world = worlds.get(node_idx).copied().unwrap_or(Mat4::IDENTITY);
            if let Some(proxy) = self.build_proxy(
                scene,
                &entry.geometry,
                &entry.material,
                entry.cast_shadow,
                world,
            ) {
                self.proxies.push(proxy);
            }
        }

        for entry in scene.instanced_meshes() {
            if self.proxies.len() >= MAX_DYNAMIC_GI_PROXIES {
                break;
            }
            let node_idx = entry.node.index();
            if !visible.get(node_idx).copied().unwrap_or(true) {
                continue;
            }
            let mat = &entry.mesh.material;
            if !is_gi_proxy_material(mat) {
                continue;
            }
            let parent_world = worlds.get(node_idx).copied().unwrap_or(Mat4::IDENTITY);
            for &inst_mat in entry.mesh.matrices() {
                if self.proxies.len() >= MAX_DYNAMIC_GI_PROXIES {
                    break;
                }
                let world = parent_world * inst_mat;
                if let Some(proxy) = self.build_proxy(
                    scene,
                    entry.mesh.geometry(),
                    mat,
                    entry.mesh.cast_shadow,
                    world,
                ) {
                    self.proxies.push(proxy);
                }
            }
        }

        extract_lighting(scene, render_origin)
    }

    fn build_proxy(
        &mut self,
        scene: &Scene,
        geometry: &Geometry,
        material: &StandardMaterial,
        cast_shadow: bool,
        world: Mat4,
    ) -> Option<GpuGiProxy> {
        if !world.is_finite() {
            return None;
        }
        let local_aabb = geometry.local_aabb()?;
        let (local_offset, shape_params) = classify_geometry(geometry, &local_aabb);
        let effective_world = if local_offset != Vec3::ZERO {
            world * Mat4::from_translation(local_offset)
        } else {
            world
        };
        let det = effective_world.determinant();
        if !det.is_finite() || det.abs() < 1e-10 {
            return None;
        }
        let inv_world = effective_world.inverse();
        if !inv_world.is_finite() {
            return None;
        }

        let world_aabb = transform_aabb(local_aabb, world);
        let (center, radius) = bounding_sphere_of_aabb(world_aabb);
        if !center.is_finite() || !radius.is_finite() || radius <= 1e-5 {
            return None;
        }

        let albedo_tex = self.resolve_tex_avg(scene, material.albedo_map, true);
        let base_rgb = [
            (material.color[0] * albedo_tex[0]).max(0.0),
            (material.color[1] * albedo_tex[1]).max(0.0),
            (material.color[2] * albedo_tex[2]).max(0.0),
        ];
        let dielectric = 1.0 - material.metallic.clamp(0.0, 1.0);
        let diffuse_rgb = [
            (base_rgb[0] * dielectric).min(0.96),
            (base_rgb[1] * dielectric).min(0.96),
            (base_rgb[2] * dielectric).min(0.96),
        ];

        let emissive_strength = if material.emissive.is_finite() {
            material.emissive.abs()
        } else {
            0.0
        };
        let emissive_rgb = if emissive_strength > 1e-4 {
            let em_tex = self.resolve_tex_avg(scene, material.emissive_map, true);
            [
                (material.color[0] * em_tex[0] * emissive_strength).min(64.0),
                (material.color[1] * em_tex[1] * emissive_strength).min(64.0),
                (material.color[2] * em_tex[2] * emissive_strength).min(64.0),
            ]
        } else {
            [0.0; 3]
        };

        let flags =
            (if cast_shadow { 1.0 } else { 0.0 }) + (if material.double_sided { 2.0 } else { 0.0 });

        Some(GpuGiProxy {
            inv_world: inv_world.to_cols_array_2d(),
            world_sphere: [center.x, center.y, center.z, radius + 0.02],
            shape_params,
            albedo_flags: [diffuse_rgb[0], diffuse_rgb[1], diffuse_rgb[2], flags],
            emissive_rough: [
                emissive_rgb[0],
                emissive_rgb[1],
                emissive_rgb[2],
                material.roughness.clamp(0.04, 1.0),
            ],
        })
    }

    fn resolve_tex_avg(
        &mut self,
        scene: &Scene,
        tex_id: Option<TextureId>,
        default_srgb: bool,
    ) -> [f32; 3] {
        let Some(id) = tex_id else {
            return [1.0, 1.0, 1.0];
        };
        let Some(tex) = scene.texture(id) else {
            return [1.0, 1.0, 1.0];
        };
        let cid = tex.content_id();
        if let Some(&avg) = self.tex_avg_cache.get(&cid) {
            return avg;
        }
        let avg = compute_texture_avg_linear(tex, default_srgb);
        self.tex_avg_cache.insert(cid, avg);
        avg
    }
}

#[inline]
fn is_gi_proxy_material(mat: &StandardMaterial) -> bool {
    !mat.wireframe
        && !mat.shadow_catcher
        && mat.opacity >= 0.5
        && mat.transmission < 0.5
        && mat.blend_mode == relic_core::BlendMode::Opaque
}

fn classify_geometry(geometry: &Geometry, aabb: &relic_core::Aabb) -> (Vec3, [f32; 4]) {
    match geometry {
        Geometry::Box(size) => {
            let h = (size.abs() * 0.5).max(Vec3::splat(0.005));
            (Vec3::ZERO, [h.x, h.y, h.z, GI_SHAPE_OBB])
        }
        Geometry::Sphere { radius, .. } => {
            let r = radius.abs().max(0.005);
            (Vec3::ZERO, [r, r, r, GI_SHAPE_SPHERE])
        }
        Geometry::Plane(size) => {
            let hw = (size.x.abs() * 0.5).max(0.005);
            let hh = (size.y.abs() * 0.5).max(0.005);
            (Vec3::ZERO, [hw, 0.01, hh, GI_SHAPE_QUAD])
        }
        Geometry::Cylinder {
            radius_top,
            radius_bottom,
            height,
            ..
        } => {
            let r = (radius_top.abs().max(radius_bottom.abs())).max(0.005);
            let hh = (height.abs() * 0.5).max(0.005);
            (Vec3::ZERO, [r, hh, r, GI_SHAPE_CYLINDER])
        }
        Geometry::Capsule { radius, length, .. } => {
            let r = radius.abs().max(0.005);
            let hh = (length.abs() * 0.5 + r).max(0.005);
            (Vec3::ZERO, [r, hh, r, GI_SHAPE_CYLINDER])
        }
        Geometry::Cone { radius, height, .. } => {
            let r = (radius.abs() * 0.65).max(0.005);
            let hh = (height.abs() * 0.5).max(0.005);
            (Vec3::ZERO, [r, hh, r, GI_SHAPE_CYLINDER])
        }
        Geometry::Torus { .. } | Geometry::Custom(_) => {
            let center = aabb.center();
            let h = aabb.half_extents().max(Vec3::splat(0.01));
            (center, [h.x, h.y, h.z, GI_SHAPE_OBB])
        }
    }
}

fn compute_texture_avg_linear(tex: &Texture2D, srgb: bool) -> [f32; 3] {
    let bytes = tex.rgba();
    if bytes.len() < 4 {
        return [1.0, 1.0, 1.0];
    }
    let total_px = bytes.len() / 4;
    // Stride up to 256 deterministic samples across the texture so even 2048x2048 maps cost < 2 us.
    let step = (total_px / 256).max(1);
    let mut sum = [0.0_f32; 3];
    let mut count = 0_u32;
    let mut idx = 0_usize;
    while idx < total_px {
        let b = &bytes[idx * 4..idx * 4 + 4];
        for c in 0..3 {
            let norm = f32::from(b[c]) * (1.0 / 255.0);
            sum[c] += if srgb {
                srgb_channel_to_linear(norm)
            } else {
                norm
            };
        }
        count += 1;
        idx += step;
    }
    if count == 0 {
        return [1.0, 1.0, 1.0];
    }
    let inv = 1.0 / (count as f32);
    [sum[0] * inv, sum[1] * inv, sum[2] * inv]
}

fn extract_lighting(scene: &Scene, render_origin: glam::DVec3) -> ExtractedGiLighting {
    let mut lights = [GpuGiLight::zeroed(); MAX_DYNAMIC_GI_LIGHTS];
    let mut n = 0_usize;

    let directionals =
        std::iter::once(&scene.directional_light).chain(scene.extra_directional_lights());
    for dir in directionals {
        if n >= MAX_DYNAMIC_GI_LIGHTS {
            break;
        }
        if dir.intensity <= 0.0 || !dir.direction.is_finite() {
            continue;
        }
        let d = dir.direction.normalize_or(Vec3::Y);
        lights[n] = GpuGiLight {
            pos_kind: [d.x, d.y, d.z, 0.0],
            dir_range: [0.0, 0.0, 0.0, 0.0],
            color_intensity: [dir.color[0], dir.color[1], dir.color[2], dir.intensity],
            cone_params: [0.0, 0.0, if dir.cast_shadow { 1.0 } else { 0.0 }, 0.0],
        };
        n += 1;
    }

    for spot in scene.spot_lights() {
        if n >= MAX_DYNAMIC_GI_LIGHTS {
            break;
        }
        let spot_pos = spot.relative_position(render_origin);
        if spot.intensity <= 0.0 || !spot_pos.is_finite() || !spot.direction.is_finite() {
            continue;
        }
        let to_source = (-spot.direction).normalize_or(Vec3::Y);
        let outer = spot.outer_angle.clamp(0.01, 1.55);
        let inner = spot.inner_angle.clamp(0.0, outer);
        lights[n] = GpuGiLight {
            pos_kind: [spot_pos.x, spot_pos.y, spot_pos.z, 2.0],
            dir_range: [to_source.x, to_source.y, to_source.z, spot.range.max(0.0)],
            color_intensity: [spot.color[0], spot.color[1], spot.color[2], spot.intensity],
            cone_params: [
                inner.cos(),
                outer.cos(),
                if spot.cast_shadow { 1.0 } else { 0.0 },
                0.0,
            ],
        };
        n += 1;
    }

    for pt in scene.point_lights() {
        if n >= MAX_DYNAMIC_GI_LIGHTS {
            break;
        }
        let pt_pos = pt.relative_position(render_origin);
        if pt.intensity <= 0.0 || !pt_pos.is_finite() {
            continue;
        }
        lights[n] = GpuGiLight {
            pos_kind: [pt_pos.x, pt_pos.y, pt_pos.z, 1.0],
            dir_range: [0.0, 0.0, 0.0, pt.range.max(0.0)],
            color_intensity: [pt.color[0], pt.color[1], pt.color[2], pt.intensity],
            cone_params: [0.0, 0.0, if pt.cast_shadow { 1.0 } else { 0.0 }, 0.0],
        };
        n += 1;
    }

    let area_shift = scene.world_origin.0 - render_origin;
    for area in scene.rect_area_lights() {
        if n >= MAX_DYNAMIC_GI_LIGHTS {
            break;
        }
        let area_pos = if area_shift == glam::DVec3::ZERO {
            area.position
        } else {
            (area.position.as_dvec3() + area_shift).as_vec3()
        };
        if area.intensity <= 0.0 || area.width <= 0.0 || area.height <= 0.0 || !area_pos.is_finite()
        {
            continue;
        }
        let (hw, hh) = area.half_axes();
        let normal = hw.cross(hh).normalize_or(Vec3::NEG_Z);
        let surface_area = (area.width * area.height).max(0.01);
        lights[n] = GpuGiLight {
            pos_kind: [area_pos.x, area_pos.y, area_pos.z, 3.0],
            dir_range: [normal.x, normal.y, normal.z, 0.0],
            color_intensity: [area.color[0], area.color[1], area.color[2], area.intensity],
            cone_params: [surface_area, 0.0, 1.0, 0.0],
        };
        n += 1;
    }

    let mut chroma_sum = [0.0_f32; 3];
    for light in &lights[..n] {
        let w = light.color_intensity[3].max(0.0);
        chroma_sum[0] += light.color_intensity[0].max(0.0) * w;
        chroma_sum[1] += light.color_intensity[1].max(0.0) * w;
        chroma_sum[2] += light.color_intensity[2].max(0.0) * w;
    }
    let mean_chroma = (chroma_sum[0] + chroma_sum[1] + chroma_sum[2]) * (1.0 / 3.0);
    let direct_chroma = if mean_chroma > 1e-5 {
        let inv_m = 1.0 / mean_chroma;
        [
            (chroma_sum[0] * inv_m).clamp(0.35, 2.2),
            (chroma_sum[1] * inv_m).clamp(0.35, 2.2),
            (chroma_sum[2] * inv_m).clamp(0.35, 2.2),
        ]
    } else {
        [1.0, 1.0, 1.0]
    };

    let amb_i = scene.ambient_light.intensity.max(0.0);
    let amb_rgb = [
        scene.ambient_light.color[0].max(0.0) * amb_i,
        scene.ambient_light.color[1].max(0.0) * amb_i,
        scene.ambient_light.color[2].max(0.0) * amb_i,
    ];
    let has_ibl = scene.environment.is_some() || scene.atmosphere.is_some();
    let (up_hemi, ground_hemi) = if has_ibl {
        ([1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
    } else {
        ([0.88, 0.92, 1.0], [0.32, 0.30, 0.28])
    };
    let mut sky_up = [
        amb_rgb[0] * up_hemi[0],
        amb_rgb[1] * up_hemi[1],
        amb_rgb[2] * up_hemi[2],
    ];
    let mut sky_ground = [
        amb_rgb[0] * ground_hemi[0],
        amb_rgb[1] * ground_hemi[1],
        amb_rgb[2] * ground_hemi[2],
    ];
    if let Some(hemi) = scene.hemisphere_light
        && hemi.intensity > 0.0
    {
        for c in 0..3 {
            sky_up[c] += hemi.sky_color[c].max(0.0) * hemi.intensity;
            sky_ground[c] += hemi.ground_color[c].max(0.0) * hemi.intensity;
        }
    }
    if let Some(env_cfg) = &scene.environment {
        let env_i = (env_cfg.intensity * scene.environment_intensity).max(0.0) * 0.22;
        for c in 0..3 {
            sky_up[c] += env_i;
            sky_ground[c] += env_i * 0.45;
        }
    } else if scene.atmosphere.is_some() {
        let env_i = scene.environment_intensity.max(0.0) * 0.22;
        sky_up[0] += 0.36 * env_i;
        sky_up[1] += 0.52 * env_i;
        sky_up[2] += 0.85 * env_i;
        sky_ground[0] += 0.14 * env_i;
        sky_ground[1] += 0.12 * env_i;
        sky_ground[2] += 0.10 * env_i;
    }

    ExtractedGiLighting {
        lights,
        light_count: n as u32,
        sky_up,
        sky_ground,
        direct_chroma,
    }
}
