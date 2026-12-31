//! Scene geometry proxy extraction for [`super::SurfaceCacheVolume`].

use std::collections::HashMap;

use glam::{Mat4, Quat, Vec3};

use super::{
    MAX_SURFACE_CACHE_PROXIES, SurfaceCacheConfig, SurfaceCacheVolume, SurfaceProxy,
    SurfaceProxyShape,
};
use crate::color::srgb_channel_to_linear;
use crate::geometry::Geometry;
use crate::material::{BlendMode, StandardMaterial};
use crate::texture::{Texture2D, TextureId};
use crate::world::Scene;

impl Scene {
    /// Attaches a world-space SDF [`SurfaceCacheConfig`] to this scene.
    #[inline]
    #[must_use]
    pub fn with_surface_cache(mut self, config: SurfaceCacheConfig) -> Self {
        self.surface_cache = Some(config);
        self
    }

    /// Sets or clears (`None`) the world-space SDF [`SurfaceCacheConfig`] on this scene.
    #[inline]
    pub fn set_surface_cache(&mut self, config: Option<SurfaceCacheConfig>) -> &mut Self {
        self.surface_cache = config;
        self
    }

    /// Returns the attached [`SurfaceCacheConfig`], if any.
    #[inline]
    #[must_use]
    pub fn surface_cache(&self) -> Option<&SurfaceCacheConfig> {
        self.surface_cache.as_ref()
    }

    /// Returns a mutable reference to the attached [`SurfaceCacheConfig`], if any.
    #[inline]
    pub fn surface_cache_mut(&mut self) -> Option<&mut SurfaceCacheConfig> {
        self.surface_cache.as_mut()
    }

    /// Registers an explicit analytic [`SurfaceProxy`] on this scene (merged alongside extracted
    /// scene meshes during surface cache baking).
    #[inline]
    pub fn add_surface_proxy(&mut self, proxy: SurfaceProxy) -> &mut Self {
        self.surface_proxies.push(proxy);
        self
    }

    /// Builder counterpart to [`Self::add_surface_proxy`].
    #[inline]
    #[must_use]
    pub fn with_surface_proxy(mut self, proxy: SurfaceProxy) -> Self {
        self.surface_proxies.push(proxy);
        self
    }

    /// Clears all explicitly registered [`SurfaceProxy`] items on this scene.
    #[inline]
    pub fn clear_surface_proxies(&mut self) {
        self.surface_proxies.clear();
    }

    /// Explicitly registered [`SurfaceProxy`] items on this scene.
    #[inline]
    #[must_use]
    pub fn surface_proxies(&self) -> &[SurfaceProxy] {
        &self.surface_proxies
    }

    /// Extracts up to [`MAX_SURFACE_CACHE_PROXIES`] world-space [`SurfaceProxy`] primitives from
    /// visible opaque meshes, instanced meshes, and explicitly registered proxies.
    #[must_use]
    pub fn extract_surface_proxies(&self) -> Vec<SurfaceProxy> {
        let mut out = Vec::new();
        let mut tex_cache = HashMap::new();
        self.extract_surface_proxies_with_cache(glam::DVec3::ZERO, &mut tex_cache, &mut out);
        out
    }

    /// Zero-allocation counterpart to [`Self::extract_surface_proxies`], reusing `out` and
    /// `tex_avg_cache` across frames and expressing positions relative to `render_origin`.
    pub fn extract_surface_proxies_with_cache(
        &self,
        render_origin: glam::DVec3,
        tex_avg_cache: &mut HashMap<u64, [f32; 3]>,
        out: &mut Vec<SurfaceProxy>,
    ) {
        if tex_avg_cache.len() > 256 {
            tex_avg_cache.clear();
        }
        out.clear();
        let origin_shift = (self.world_origin.0 - render_origin).as_vec3();

        for &proxy in &self.surface_proxies {
            if out.len() >= MAX_SURFACE_CACHE_PROXIES {
                return;
            }
            let mut shifted = proxy;
            shifted.position += origin_shift;
            out.push(shifted);
        }

        let worlds = self.graph().world_matrices_slice();
        let visible = self.graph().world_visibility_slice();

        for entry in self.meshes() {
            if out.len() >= MAX_SURFACE_CACHE_PROXIES {
                break;
            }
            let idx = entry.node.index();
            if !visible.get(idx).copied().unwrap_or(true)
                || entry.shader.is_some()
                || !is_surface_cache_material(&entry.material)
            {
                continue;
            }
            let world = worlds.get(idx).copied().unwrap_or(Mat4::IDENTITY);
            if let Some(mut proxy) = proxy_from_geometry_material(
                self,
                &entry.geometry,
                &entry.material,
                world,
                tex_avg_cache,
            ) {
                proxy.position += origin_shift;
                out.push(proxy);
            }
        }

        for entry in self.instanced_meshes() {
            if out.len() >= MAX_SURFACE_CACHE_PROXIES {
                break;
            }
            let idx = entry.node.index();
            if !visible.get(idx).copied().unwrap_or(true)
                || !is_surface_cache_material(&entry.mesh.material)
            {
                continue;
            }
            let parent = worlds.get(idx).copied().unwrap_or(Mat4::IDENTITY);
            for &inst in entry.mesh.matrices() {
                if out.len() >= MAX_SURFACE_CACHE_PROXIES {
                    break;
                }
                if let Some(mut proxy) = proxy_from_geometry_material(
                    self,
                    entry.mesh.geometry(),
                    &entry.mesh.material,
                    parent * inst,
                    tex_avg_cache,
                ) {
                    proxy.position += origin_shift;
                    out.push(proxy);
                }
            }
        }
    }

    /// Bakes a [`SurfaceCacheVolume`] directly from this scene's meshes, explicit proxies, and
    /// attached [`SurfaceCacheConfig`] (or [`SurfaceCacheConfig::default()`] when none is set).
    #[must_use]
    pub fn bake_surface_cache(&self) -> SurfaceCacheVolume {
        let cfg = self.surface_cache.unwrap_or_default();
        let proxies = self.extract_surface_proxies();
        SurfaceCacheVolume::bake_with_config(&cfg, &proxies)
    }
}

#[inline]
fn is_surface_cache_material(mat: &StandardMaterial) -> bool {
    !mat.wireframe
        && !mat.shadow_catcher
        && mat.opacity >= 0.5
        && mat.transmission < 0.5
        && mat.blend_mode == BlendMode::Opaque
}

fn proxy_from_geometry_material(
    scene: &Scene,
    geometry: &Geometry,
    material: &StandardMaterial,
    world: Mat4,
    tex_cache: &mut HashMap<u64, [f32; 3]>,
) -> Option<SurfaceProxy> {
    if !world.is_finite() || world.determinant().abs() < 1e-10 {
        return None;
    }
    let aabb = geometry.local_aabb()?;
    let (raw_scale, raw_rot, translation) = world.to_scale_rotation_translation();
    if !raw_scale.is_finite() || !translation.is_finite() {
        return None;
    }
    let scale = raw_scale.abs().max(Vec3::splat(1e-4));
    let rotation = if raw_rot.is_finite() && raw_rot.length_squared() > 1e-8 {
        raw_rot.normalize()
    } else {
        Quat::IDENTITY
    };

    let (local_center, shape) = match geometry {
        Geometry::Box(size) => (
            Vec3::ZERO,
            SurfaceProxyShape::Box {
                half_extents: (size.abs() * 0.5 * scale).max(Vec3::splat(0.005)),
            },
        ),
        Geometry::Plane(size) => (
            Vec3::ZERO,
            SurfaceProxyShape::Box {
                half_extents: Vec3::new(
                    (size.x.abs() * 0.5 * scale.x).max(0.005),
                    (0.025 * scale.y).max(0.01),
                    (size.y.abs() * 0.5 * scale.z).max(0.005),
                ),
            },
        ),
        Geometry::Sphere { radius, .. } => {
            let uniform = (scale.x - scale.y).abs() <= 0.1 * scale.x.max(1e-4)
                && (scale.y - scale.z).abs() <= 0.1 * scale.y.max(1e-4);
            if uniform {
                let r = (radius.abs() * ((scale.x + scale.y + scale.z) * (1.0 / 3.0))).max(0.005);
                (Vec3::ZERO, SurfaceProxyShape::Sphere { radius: r })
            } else {
                (
                    Vec3::ZERO,
                    SurfaceProxyShape::Box {
                        half_extents: (Vec3::splat(radius.abs()) * scale).max(Vec3::splat(0.005)),
                    },
                )
            }
        }
        Geometry::Capsule { radius, length, .. } => (
            Vec3::ZERO,
            SurfaceProxyShape::Capsule {
                radius: (radius.abs() * 0.5 * (scale.x + scale.z)).max(0.005),
                half_segment: (length.abs() * 0.5 * scale.y).max(0.0),
            },
        ),
        Geometry::Cylinder {
            radius_top,
            radius_bottom,
            height,
            ..
        } => (
            Vec3::ZERO,
            SurfaceProxyShape::Cylinder {
                radius: (0.5
                    * (radius_top.abs() + radius_bottom.abs())
                    * 0.5
                    * (scale.x + scale.z))
                    .max(0.005),
                half_height: (height.abs() * 0.5 * scale.y).max(0.005),
            },
        ),
        Geometry::Cone { radius, height, .. } => (
            Vec3::ZERO,
            SurfaceProxyShape::Cylinder {
                radius: (radius.abs() * 0.55 * 0.5 * (scale.x + scale.z)).max(0.005),
                half_height: (height.abs() * 0.5 * scale.y).max(0.005),
            },
        ),
        Geometry::Torus { .. } | Geometry::Custom(_) => (
            aabb.center(),
            SurfaceProxyShape::Box {
                half_extents: (aabb.half_extents() * scale).max(Vec3::splat(0.01)),
            },
        ),
    };

    let world_center = translation + rotation * (local_center * scale);
    let albedo_avg = resolve_tex_avg(scene, material.albedo_map, true, tex_cache);
    let albedo = [
        (material.color[0] * albedo_avg[0]).clamp(0.0, 1.0),
        (material.color[1] * albedo_avg[1]).clamp(0.0, 1.0),
        (material.color[2] * albedo_avg[2]).clamp(0.0, 1.0),
    ];
    let em_strength = if material.emissive.is_finite() {
        material.emissive.abs()
    } else {
        0.0
    };
    let emissive = if em_strength > 1e-4 {
        let em_avg = resolve_tex_avg(scene, material.emissive_map, true, tex_cache);
        [
            (material.color[0] * em_avg[0] * em_strength).clamp(0.0, 64.0),
            (material.color[1] * em_avg[1] * em_strength).clamp(0.0, 64.0),
            (material.color[2] * em_avg[2] * em_strength).clamp(0.0, 64.0),
        ]
    } else {
        [0.0; 3]
    };

    Some(SurfaceProxy {
        shape,
        position: world_center,
        rotation,
        albedo,
        emissive,
        roughness: material.roughness.clamp(0.02, 1.0),
        metallic: material.metallic.clamp(0.0, 1.0),
    })
}

fn resolve_tex_avg(
    scene: &Scene,
    tex_id: Option<TextureId>,
    srgb: bool,
    cache: &mut HashMap<u64, [f32; 3]>,
) -> [f32; 3] {
    let Some(id) = tex_id else {
        return [1.0, 1.0, 1.0];
    };
    let Some(tex) = scene.texture(id) else {
        return [1.0, 1.0, 1.0];
    };
    let cid = tex.content_id();
    if let Some(&avg) = cache.get(&cid) {
        return avg;
    }
    let avg = sample_texture_average_linear(tex, srgb);
    cache.insert(cid, avg);
    avg
}

fn sample_texture_average_linear(tex: &Texture2D, srgb: bool) -> [f32; 3] {
    let rgba = tex.rgba();
    if rgba.len() < 4 {
        return [1.0, 1.0, 1.0];
    }
    let total_px = rgba.len() / 4;
    let step = (total_px / 256).max(1);
    let mut sum = [0.0_f32; 3];
    let mut count = 0_u32;
    let mut idx = 0_usize;
    while idx < total_px {
        let px = &rgba[idx * 4..idx * 4 + 4];
        for c in 0..3 {
            let v = f32::from(px[c]) * (1.0 / 255.0);
            sum[c] += if srgb { srgb_channel_to_linear(v) } else { v };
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
