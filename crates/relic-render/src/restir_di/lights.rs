//! Light extraction, `O(N)` Vose alias-table construction, and stackless skip-pointer linear
//! occluder BVH builder for [`super::RestirDiPass`].

use std::collections::HashMap;

#[cfg(any(feature = "compute", test))]
use bytemuck::Zeroable;
use glam::{Mat4, Vec3};
use relic_core::{
    Aabb, BlendMode, Geometry, MAX_RESTIR_DI_LIGHTS, Scene, StandardMaterial, Texture2D, TextureId,
    color::srgb_channel_to_linear, transform_aabb,
};

use super::{GpuRestirBvhNode, GpuRestirLight};

/// Maximum opaque shadow-casting occluder leaves inserted into the ReSTIR visibility BVH.
pub const MAX_RESTIR_BVH_LEAVES: usize = 256;

/// Maximum total nodes (`2 * leaves - 1`) in the stackless preorder skip-pointer BVH.
pub const MAX_RESTIR_BVH_NODES: usize = MAX_RESTIR_BVH_LEAVES * 2;

const LEAF_BOX: u32 = 1;
const LEAF_SPHERE: u32 = 2;

#[derive(Clone, Copy, Debug)]
struct OccluderPrim {
    aabb_min: Vec3,
    aabb_max: Vec3,
    centroid: Vec3,
    kind: u32,
}

/// Reusable zero-churn scene light & occluder BVH extractor for [`super::RestirDiPass`].
#[derive(Debug, Default)]
pub(crate) struct RestirSceneExtractor {
    lights: Vec<GpuRestirLight>,
    powers: Vec<f32>,
    small: Vec<usize>,
    large: Vec<usize>,
    scaled_probs: Vec<f32>,
    occluders: Vec<OccluderPrim>,
    bvh_nodes: Vec<GpuRestirBvhNode>,
    explicit_positions: Vec<(Vec3, f32)>,
    tex_avg_cache: HashMap<u64, [f32; 3]>,
}

impl RestirSceneExtractor {
    #[inline]
    pub(crate) fn lights(&self) -> &[GpuRestirLight] {
        &self.lights
    }

    #[inline]
    pub(crate) fn bvh_nodes(&self) -> &[GpuRestirBvhNode] {
        &self.bvh_nodes
    }

    /// Extracts up to [`MAX_RESTIR_DI_LIGHTS`] dynamic unshadowed point lights, unshadowed
    /// non-gobo spot lights, and optional visible emissive meshes in deterministic scene order,
    /// builds an `O(N)` Vose alias table, and builds a stackless preorder skip-pointer BVH over
    /// opaque shadow-casting scene occluders.
    pub(crate) fn extract(
        &mut self,
        (scene, worlds, render_origin): (&Scene, &[Mat4], glam::DVec3),
        dynamic_bounce_lights: &[relic_core::PointLight],
        include_emissive_meshes: bool,
        build_bvh: bool,
    ) {
        if self.tex_avg_cache.len() > 256 {
            self.tex_avg_cache.clear();
        }
        self.lights.clear();
        self.powers.clear();
        self.explicit_positions.clear();

        // 1. Unshadowed non-gobo spot lights in stable scene order.
        for spot in scene.spot_lights() {
            if self.lights.len() >= MAX_RESTIR_DI_LIGHTS {
                break;
            }
            let spot_pos = spot.relative_position(render_origin);
            if spot.cast_shadow
                || spot.gobo.is_some()
                || spot.intensity <= 0.0
                || !spot.intensity.is_finite()
                || !spot_pos.is_finite()
                || !spot.direction.is_finite()
            {
                continue;
            }
            let axis = spot.direction.normalize_or(Vec3::NEG_Y);
            let outer = spot.outer_angle.clamp(0.01, 1.56);
            let inner = spot.inner_angle.clamp(0.0, outer);
            let cos_outer = outer.cos();
            let cos_inner = inner.cos();
            let inv_cone_delta = 1.0 / (cos_inner - cos_outer).max(1e-4);
            // Match Relic's forward `MESH_LIGHT_BODY_WGSL` photometric scale (`2.35`).
            let scale = spot.intensity * 2.35;
            let rad = [
                spot.color[0].max(0.0) * scale,
                spot.color[1].max(0.0) * scale,
                spot.color[2].max(0.0) * scale,
            ];
            let luma = luminance(rad);
            if luma <= 1e-6 {
                continue;
            }
            let range = if spot.range.is_finite() && spot.range > 0.0 {
                spot.range
            } else {
                0.0
            };
            let cone_solid = (1.0 - cos_outer).clamp(0.05, 2.0);
            let range_boost = if range > 0.0 {
                range.clamp(0.5, 48.0)
            } else {
                12.0
            };
            self.powers
                .push((luma * cone_solid * range_boost).max(1e-5));
            self.explicit_positions.push((spot_pos, 0.25));
            self.lights.push(GpuRestirLight {
                pos_range: [spot_pos.x, spot_pos.y, spot_pos.z, range],
                color_pdf: [rad[0], rad[1], rad[2], 0.0],
                dir_cos_outer: [axis.x, axis.y, axis.z, cos_outer],
                alias_prob: 1.0,
                alias_idx: 0,
                inv_cone_delta,
                // Matches `distance_attenuation_sq`'s `max(dist2, 0.04)` (`0.2 m` clamp).
                emitter_radius: 0.2,
            });
        }

        // 2. Unshadowed point lights (+ optional dynamic bounce VPLs) in stable scene order.
        for pt in scene
            .point_lights()
            .iter()
            .chain(dynamic_bounce_lights.iter())
        {
            if self.lights.len() >= MAX_RESTIR_DI_LIGHTS {
                break;
            }
            let pt_pos = pt.relative_position(render_origin);
            if pt.cast_shadow
                || pt.intensity <= 0.0
                || !pt.intensity.is_finite()
                || !pt_pos.is_finite()
            {
                continue;
            }
            // Match Relic's forward `MESH_LIGHT_BODY_WGSL` photometric scale (`2.35`).
            let scale = pt.intensity * 2.35;
            let rad = [
                pt.color[0].max(0.0) * scale,
                pt.color[1].max(0.0) * scale,
                pt.color[2].max(0.0) * scale,
            ];
            let luma = luminance(rad);
            if luma <= 1e-6 {
                continue;
            }
            let range = if pt.range.is_finite() && pt.range > 0.0 {
                pt.range
            } else {
                0.0
            };
            let range_boost = if range > 0.0 {
                range.clamp(0.5, 48.0)
            } else {
                12.0
            };
            self.powers.push((luma * range_boost).max(1e-5));
            self.explicit_positions.push((pt_pos, 0.25));
            self.lights.push(GpuRestirLight {
                pos_range: [pt_pos.x, pt_pos.y, pt_pos.z, range],
                color_pdf: [rad[0], rad[1], rad[2], 0.0],
                dir_cos_outer: [0.0, -1.0, 0.0, -2.0],
                alias_prob: 1.0,
                alias_idx: 0,
                inv_cone_delta: 0.0,
                // Matches `point_attenuation_inv`'s `min(inv_dist^2, 25.0)` (`0.2 m` clamp).
                emitter_radius: 0.2,
            });
        }

        // 3. Optional emissive scene meshes + opaque shadow-occluder BVH primitives.
        self.occluders.clear();
        self.bvh_nodes.clear();
        if include_emissive_meshes || build_bvh {
            self.extract_geometry(scene, worlds, include_emissive_meshes, build_bvh);
        }

        // 4. Populate Vose alias table across all extracted lights in O(N).
        build_vose_alias_table(
            &mut self.lights,
            &self.powers,
            &mut self.scaled_probs,
            &mut self.small,
            &mut self.large,
        );

        // 5. Build stackless preorder skip-pointer BVH if visibility reuse is active.
        if build_bvh && !self.occluders.is_empty() {
            let count = self.occluders.len();
            build_skip_pointer_bvh(&mut self.occluders[..count], &mut self.bvh_nodes);
        }
    }

    fn extract_geometry(
        &mut self,
        scene: &Scene,
        worlds: &[Mat4],
        include_emissive: bool,
        build_bvh: bool,
    ) {
        let visible = scene.graph().world_visibility_slice();

        for entry in scene.meshes() {
            let node_idx = entry.node.index();
            if !visible.get(node_idx).copied().unwrap_or(true) || entry.shader.is_some() {
                continue;
            }
            let world = worlds.get(node_idx).copied().unwrap_or(Mat4::IDENTITY);
            if !world.is_finite() {
                continue;
            }
            let Some(local_aabb) = entry.geometry.local_aabb() else {
                continue;
            };
            let world_aabb = transform_aabb(local_aabb, world);
            if !world_aabb.min.is_finite() || !world_aabb.max.is_finite() {
                continue;
            }

            let is_emissive =
                entry.material.emissive.is_finite() && entry.material.emissive.abs() > 0.05;
            if include_emissive && is_emissive && self.lights.len() < MAX_RESTIR_DI_LIGHTS {
                self.try_push_emissive_mesh(scene, &entry.material, &world_aabb);
            }
            if build_bvh
                && !is_emissive
                && entry.cast_shadow
                && is_solid_occluder(&entry.material)
                && self.occluders.len() < MAX_RESTIR_BVH_LEAVES
            {
                push_occluder(&mut self.occluders, &entry.geometry, world, &world_aabb);
            }
        }

        for entry in scene.instanced_meshes() {
            let node_idx = entry.node.index();
            if !visible.get(node_idx).copied().unwrap_or(true) {
                continue;
            }
            let mat = &entry.mesh.material;
            let is_emissive = mat.emissive.is_finite() && mat.emissive.abs() > 0.05;
            let want_emit = include_emissive && is_emissive;
            let want_occ =
                build_bvh && !is_emissive && entry.mesh.cast_shadow && is_solid_occluder(mat);
            if !want_emit && !want_occ {
                continue;
            }
            let Some(local_aabb) = entry.mesh.geometry().local_aabb() else {
                continue;
            };
            let parent_world = worlds.get(node_idx).copied().unwrap_or(Mat4::IDENTITY);
            for &inst_mat in entry.mesh.matrices() {
                let world = parent_world * inst_mat;
                if !world.is_finite() {
                    continue;
                }
                let world_aabb = transform_aabb(local_aabb, world);
                if !world_aabb.min.is_finite() || !world_aabb.max.is_finite() {
                    continue;
                }
                if want_emit && self.lights.len() < MAX_RESTIR_DI_LIGHTS {
                    self.try_push_emissive_mesh(scene, mat, &world_aabb);
                }
                if want_occ && self.occluders.len() < MAX_RESTIR_BVH_LEAVES {
                    push_occluder(
                        &mut self.occluders,
                        entry.mesh.geometry(),
                        world,
                        &world_aabb,
                    );
                }
                if (!want_emit || self.lights.len() >= MAX_RESTIR_DI_LIGHTS)
                    && (!want_occ || self.occluders.len() >= MAX_RESTIR_BVH_LEAVES)
                {
                    break;
                }
            }
        }
    }

    fn try_push_emissive_mesh(
        &mut self,
        scene: &Scene,
        material: &StandardMaterial,
        world_aabb: &Aabb,
    ) {
        let center = world_aabb.center();
        let half = world_aabb.half_extents();
        let radius = half.length().clamp(0.05, 8.0);
        // Skip decorative lantern/orb bulb meshes that already enclose an explicit Point/SpotLight
        // so lantern fixtures never double-count their light source.
        let dedup_r = (radius * 1.35).max(0.35);
        let dedup_r2 = dedup_r * dedup_r;
        if self
            .explicit_positions
            .iter()
            .any(|&(p, _)| p.distance_squared(center) <= dedup_r2)
        {
            return;
        }

        let albedo_tex = self.resolve_tex_avg(scene, material.albedo_map);
        let em_tex = self.resolve_tex_avg(scene, material.emissive_map);
        let strength = material.emissive.abs();
        let area_factor = (4.0 * std::f32::consts::PI * radius * radius * 0.35).clamp(0.05, 16.0);
        let rad = [
            (material.color[0] * albedo_tex[0] * em_tex[0] * strength * area_factor).max(0.0),
            (material.color[1] * albedo_tex[1] * em_tex[1] * strength * area_factor).max(0.0),
            (material.color[2] * albedo_tex[2] * em_tex[2] * strength * area_factor).max(0.0),
        ];
        let luma = luminance(rad);
        if luma <= 1e-4 {
            return;
        }
        let range = (radius * 14.0 + luma.sqrt() * 6.0).clamp(3.0, 36.0);
        self.powers.push((luma * range * 0.5).max(1e-5));
        self.lights.push(GpuRestirLight {
            pos_range: [center.x, center.y, center.z, range],
            color_pdf: [rad[0], rad[1], rad[2], 0.0],
            dir_cos_outer: [0.0, -1.0, 0.0, -2.0],
            alias_prob: 1.0,
            alias_idx: 0,
            inv_cone_delta: 0.0,
            emitter_radius: radius.max(0.2),
        });
    }

    fn resolve_tex_avg(&mut self, scene: &Scene, tex_id: Option<TextureId>) -> [f32; 3] {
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
        let avg = sample_tex_avg_linear(tex);
        self.tex_avg_cache.insert(cid, avg);
        avg
    }
}

#[inline]
fn luminance(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

#[inline]
fn is_solid_occluder(mat: &StandardMaterial) -> bool {
    !mat.wireframe
        && !mat.shadow_catcher
        && mat.opacity >= 0.75
        && mat.transmission < 0.25
        && mat.alpha_cutoff <= 0.0
        && mat.blend_mode == BlendMode::Opaque
}

fn push_occluder(out: &mut Vec<OccluderPrim>, geometry: &Geometry, world: Mat4, world_aabb: &Aabb) {
    let ext = world_aabb.max - world_aabb.min;
    // Skip huge ground planes (`thin Y slab`) or tiny sub-2cm pebbles: large floors never block
    // above-ground interior lights and skipping them keeps the occluder BVH tight around real
    // walls, columns, plinths, and sculptures.
    if ext.x.max(ext.y).max(ext.z) < 0.04 || (ext.y < 0.08 && ext.x.min(ext.z) > 16.0) {
        return;
    }
    if let Geometry::Sphere { radius, .. } = geometry {
        let (scale, _, pos) = world.to_scale_rotation_translation();
        let s_min = scale.x.abs().min(scale.y.abs()).min(scale.z.abs());
        let s_max = scale.x.abs().max(scale.y.abs()).max(scale.z.abs());
        if s_max > 0.0 && (s_max - s_min) <= 0.08 * s_max {
            let r = (radius.abs() * 0.5 * (s_min + s_max)).max(0.02);
            let rv = Vec3::splat(r);
            out.push(OccluderPrim {
                aabb_min: pos - rv,
                aabb_max: pos + rv,
                centroid: pos,
                kind: LEAF_SPHERE,
            });
            return;
        }
    }
    // Slightly inset AABB by 3% so curved/rotated meshes do not cast boxy phantom corners.
    let shrink = ext * 0.03;
    let bmin = world_aabb.min + shrink;
    let bmax = world_aabb.max - shrink;
    if bmax.x > bmin.x && bmax.y > bmin.y && bmax.z > bmin.z {
        out.push(OccluderPrim {
            aabb_min: bmin,
            aabb_max: bmax,
            centroid: (bmin + bmax) * 0.5,
            kind: LEAF_BOX,
        });
    }
}

fn sample_tex_avg_linear(tex: &Texture2D) -> [f32; 3] {
    let bytes = tex.rgba();
    if bytes.len() < 4 {
        return [1.0, 1.0, 1.0];
    }
    let total_px = bytes.len() / 4;
    let step = (total_px / 128).max(1);
    let mut sum = [0.0_f32; 3];
    let mut count = 0_u32;
    let mut idx = 0_usize;
    while idx < total_px {
        let b = &bytes[idx * 4..idx * 4 + 4];
        for c in 0..3 {
            sum[c] += srgb_channel_to_linear(f32::from(b[c]) * (1.0 / 255.0));
        }
        count += 1;
        idx += step;
    }
    let inv = 1.0 / (count.max(1) as f32);
    [sum[0] * inv, sum[1] * inv, sum[2] * inv]
}

/// Builds Vose's `O(N)` alias table in place over `lights[..n]`.
pub(crate) fn build_vose_alias_table(
    lights: &mut [GpuRestirLight],
    powers: &[f32],
    scaled: &mut Vec<f32>,
    small: &mut Vec<usize>,
    large: &mut Vec<usize>,
) {
    let n = lights.len();
    if n == 0 {
        return;
    }
    let total_power: f32 = powers.iter().copied().sum::<f32>().max(1e-12);
    let inv_total = 1.0 / total_power;
    let nf = n as f32;

    scaled.clear();
    small.clear();
    large.clear();
    scaled.reserve(n);

    for (i, (light, &p)) in lights.iter_mut().zip(powers.iter()).enumerate() {
        let pmf = (p * inv_total).max(1e-9);
        light.color_pdf[3] = pmf;
        light.alias_idx = i as u32;
        light.alias_prob = 1.0;
        let q = pmf * nf;
        scaled.push(q);
        if q < 1.0 {
            small.push(i);
        } else {
            large.push(i);
        }
    }

    while let (Some(l), Some(g)) = (small.pop(), large.pop()) {
        lights[l].alias_prob = scaled[l].clamp(0.0, 1.0);
        lights[l].alias_idx = g as u32;
        let rem = (scaled[g] + scaled[l]) - 1.0;
        scaled[g] = rem;
        if rem < 1.0 {
            small.push(g);
        } else {
            large.push(g);
        }
    }
    for idx in large.drain(..).chain(small.drain(..)) {
        lights[idx].alias_prob = 1.0;
        lights[idx].alias_idx = idx as u32;
    }
}

/// Builds a stackless preorder skip-pointer BVH in `out`.
fn build_skip_pointer_bvh(prims: &mut [OccluderPrim], out: &mut Vec<GpuRestirBvhNode>) {
    out.clear();
    if prims.is_empty() {
        return;
    }
    emit_bvh_subtree(prims, out);
    let total = out.len() as u32;
    fill_skip_links(out, 0, total);
}

fn emit_bvh_subtree(prims: &mut [OccluderPrim], out: &mut Vec<GpuRestirBvhNode>) -> usize {
    let node_idx = out.len();
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    let mut cmin = Vec3::splat(f32::INFINITY);
    let mut cmax = Vec3::splat(f32::NEG_INFINITY);
    for p in prims.iter() {
        bmin = bmin.min(p.aabb_min);
        bmax = bmax.max(p.aabb_max);
        cmin = cmin.min(p.centroid);
        cmax = cmax.max(p.centroid);
    }

    if prims.len() == 1 {
        let p = prims[0];
        out.push(GpuRestirBvhNode {
            aabb_min: p.aabb_min.to_array(),
            miss_idx: 0,
            aabb_max: p.aabb_max.to_array(),
            primitive_kind: p.kind,
        });
        return node_idx;
    }

    out.push(GpuRestirBvhNode {
        aabb_min: bmin.to_array(),
        miss_idx: 0,
        aabb_max: bmax.to_array(),
        primitive_kind: 0,
    });

    let c_ext = cmax - cmin;
    let axis = if c_ext.x >= c_ext.y && c_ext.x >= c_ext.z {
        0
    } else if c_ext.y >= c_ext.z {
        1
    } else {
        2
    };
    let mid = prims.len() / 2;
    prims.select_nth_unstable_by(mid, |a, b| a.centroid[axis].total_cmp(&b.centroid[axis]));
    let (left, right) = prims.split_at_mut(mid);
    let _left_idx = emit_bvh_subtree(left, out);
    let right_idx = emit_bvh_subtree(right, out);
    // Temporarily stash right-child index in `miss_idx` for `fill_skip_links`.
    out[node_idx].miss_idx = right_idx as u32;
    node_idx
}

fn fill_skip_links(nodes: &mut [GpuRestirBvhNode], idx: usize, parent_miss: u32) {
    if nodes[idx].primitive_kind != 0 {
        nodes[idx].miss_idx = parent_miss;
        return;
    }
    let right_idx = nodes[idx].miss_idx as usize;
    nodes[idx].miss_idx = parent_miss;
    fill_skip_links(nodes, idx + 1, right_idx as u32);
    fill_skip_links(nodes, right_idx, parent_miss);
}

/// Ensures at least one dummy element is available for non-empty GPU `STORAGE` buffer bindings.
#[cfg(feature = "compute")]
#[inline]
pub(crate) fn dummy_light() -> GpuRestirLight {
    GpuRestirLight::zeroed()
}

/// Ensures at least one dummy BVH node is available for non-empty GPU `STORAGE` buffer bindings.
#[cfg(feature = "compute")]
#[inline]
pub(crate) fn dummy_bvh_node() -> GpuRestirBvhNode {
    GpuRestirBvhNode::zeroed()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vose_alias_table_reconstructs_exact_power_weighted_pmf() {
        let powers = [0.5_f32, 4.0, 1.5, 12.0, 0.2, 3.8, 8.0, 2.0];
        let mut lights = vec![GpuRestirLight::zeroed(); powers.len()];
        let (mut scaled, mut small, mut large) = (Vec::new(), Vec::new(), Vec::new());
        build_vose_alias_table(&mut lights, &powers, &mut scaled, &mut small, &mut large);

        let n = lights.len() as f32;
        let mut realized = vec![0.0_f32; lights.len()];
        for (col, entry) in lights.iter().enumerate() {
            let p_primary = entry.alias_prob / n;
            let p_alias = (1.0 - entry.alias_prob) / n;
            realized[col] += p_primary;
            realized[entry.alias_idx as usize] += p_alias;
        }
        let total: f32 = powers.iter().sum();
        for (i, (&got, &power)) in realized.iter().zip(powers.iter()).enumerate() {
            let want = power / total;
            assert!(
                (got - want).abs() < 1e-6,
                "light {i}: alias PMF {got} != target PMF {want}"
            );
            assert!((lights[i].color_pdf[3] - want).abs() < 1e-6);
        }
    }

    #[test]
    fn skip_pointer_bvh_traverses_without_stack_and_hits_true_blockers() {
        let mut prims = vec![
            OccluderPrim {
                aabb_min: Vec3::new(-1.0, 0.0, -0.5),
                aabb_max: Vec3::new(1.0, 2.0, 0.5),
                centroid: Vec3::new(0.0, 1.0, 0.0),
                kind: LEAF_BOX,
            },
            OccluderPrim {
                aabb_min: Vec3::new(4.0, 0.0, -1.0),
                aabb_max: Vec3::new(5.0, 3.0, 1.0),
                centroid: Vec3::new(4.5, 1.5, 0.0),
                kind: LEAF_BOX,
            },
            OccluderPrim {
                aabb_min: Vec3::new(-5.0, 0.0, 2.0),
                aabb_max: Vec3::new(-3.0, 2.0, 4.0),
                centroid: Vec3::new(-4.0, 1.0, 3.0),
                kind: LEAF_SPHERE,
            },
        ];
        let mut nodes = Vec::new();
        build_skip_pointer_bvh(&mut prims, &mut nodes);
        assert_eq!(nodes.len(), 5);

        let trace = |orig: Vec3, dst: Vec3| -> bool {
            let delta = dst - orig;
            let dist = delta.length();
            let dir = delta / dist;
            let inv = Vec3::new(1.0 / dir.x, 1.0 / dir.y, 1.0 / dir.z);
            let max_t = dist - 0.1;
            let mut idx = 0_usize;
            while idx < nodes.len() {
                let n = &nodes[idx];
                let t0 = (Vec3::from(n.aabb_min) - orig) * inv;
                let t1 = (Vec3::from(n.aabb_max) - orig) * inv;
                let tmin = t0.min(t1);
                let tmax = t0.max(t1);
                let t_near = tmin.x.max(tmin.y).max(tmin.z);
                let t_far = tmax.x.min(tmax.y).min(tmax.z);
                if t_far >= 0.025 && t_near < max_t && t_near <= t_far {
                    if n.primitive_kind == LEAF_BOX && t_near >= 0.025 {
                        return false;
                    }
                    idx += 1;
                } else {
                    idx = n.miss_idx as usize;
                }
            }
            true
        };

        // Ray through wall at z = 0 (`z = -3 -> z = +3` at `y = 1.0`) is blocked.
        assert!(!trace(Vec3::new(0.0, 1.0, -3.0), Vec3::new(0.0, 1.0, 3.0)));
        // Ray passing above the wall (`y = 3.0`) is unoccluded.
        assert!(trace(Vec3::new(0.0, 3.0, -3.0), Vec3::new(0.0, 3.0, 3.0)));
    }
}
