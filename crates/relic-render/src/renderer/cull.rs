//! Batched SIMD frustum culling and mesh collection for [`super::Renderer`].

use std::sync::Arc;

use glam::{Mat4, Quat, Vec3, Vec4};
use relic_core::{Aabb, Camera, Frustum, Geometry, MeshData, NodeId, Scene, StandardMaterial};

use super::batch_arena::BatchLookupCache;
use super::geo_key::{GeoKey, base_scale};
use super::material_cache::{MatTexId, NO_TEXTURES};
use super::pipeline_key::{
    is_solid_opaque, mesh_pipeline_key, mesh_shading_profile, pipeline_bucket,
    quantized_front_to_back_depth, shader_pipeline_key,
};
use super::scratch::{
    Bounds, MeshItem, OffscreenCaster, OffscreenCasterKind, PrepareScratch, ShaderItem, SortedItem,
    SortedKind, TransmissiveItem, TransmissiveKind,
};
use super::{NO_SHADER_TEXTURES, Renderer, draw, offscreen};
use crate::mesh::{InstanceData, MeshPipelineKey, MeshShadingProfile};

/// L1-resident SoA tile size for SIMD batch AABB frustum culling.
pub(super) const CULL_TILE: usize = 64;

#[derive(Clone, Copy)]
struct CachedMeshMaterial {
    material: StandardMaterial,
    receive_shadow: bool,
    template: InstanceData,
    tex: MatTexId,
    pipeline: MeshPipelineKey,
    profile: MeshShadingProfile,
    pipeline_bucket: u16,
    solid: bool,
    alpha_masked: bool,
    transmissive: bool,
    transparent: bool,
    needs_mips: bool,
    has_thickness: bool,
}

/// Transforms a local [`Aabb`] by `world` and returns `(center, half_extents)` directly without
/// materializing `(min, max)` until needed; fast-paths origin-centered primitive bounds.
#[inline]
fn transform_aabb_center_half(local: Aabb, world: Mat4) -> (Vec3, Vec3) {
    let lc = (local.min + local.max) * 0.5;
    let lh = (local.max - local.min) * 0.5;
    let c = if lc == Vec3::ZERO {
        world.w_axis.truncate()
    } else {
        world.transform_point3(lc)
    };
    let ax = world.x_axis.truncate().abs();
    let ay = world.y_axis.truncate().abs();
    let az = world.z_axis.truncate().abs();
    let h = ax * lh.x + ay * lh.y + az * lh.z;
    (c, h)
}

#[inline]
fn pure_translation_parent(worlds: &[Mat4], parent: NodeId) -> Option<Vec3> {
    worlds.get(parent.index()).and_then(|pw| {
        (pw.x_axis == Vec4::X
            && pw.y_axis == Vec4::Y
            && pw.z_axis == Vec4::Z
            && pw.w_axis.w.to_bits() == 1.0_f32.to_bits())
        .then(|| pw.w_axis.truncate())
    })
}

/// Fast world-transform decomposition: avoids `Mat4::to_scale_rotation_translation` (3× `sqrt` +
/// `Quat::from_mat3`) when the node sits at the scene root or under an identity / pure-translation
/// parent with positive scale and normalized rotation.
#[inline]
pub(super) fn decompose_world(
    scene: &Scene,
    worlds: &[Mat4],
    node: NodeId,
    world: Mat4,
) -> (Vec3, Quat, Vec3) {
    let mut parent_cache = None;
    decompose_world_cached(scene, worlds, node, world, &mut parent_cache)
}

#[inline]
fn decompose_world_cached(
    scene: &Scene,
    worlds: &[Mat4],
    node: NodeId,
    world: Mat4,
    parent_cache: &mut Option<(NodeId, Option<Vec3>)>,
) -> (Vec3, Quat, Vec3) {
    if let Some(sn) = scene.graph().node(node) {
        let parent_translation = match sn.parent {
            None => Some(Vec3::ZERO),
            Some(p) => match *parent_cache {
                Some((cached_p, cached_pos)) if cached_p == p => cached_pos,
                _ => {
                    let resolved = pure_translation_parent(worlds, p);
                    *parent_cache = Some((p, resolved));
                    resolved
                }
            },
        };
        if let Some(parent_pos) = parent_translation {
            let t = sn.transform;
            if t.scale.x > 0.0 && t.scale.y > 0.0 && t.scale.z > 0.0 && t.rotation.is_normalized() {
                return (t.scale, t.rotation, parent_pos + t.position);
            }
        }
    }
    world.to_scale_rotation_translation()
}

impl Renderer {
    /// Collects all visible [`Scene::meshes`] entries in L1-resident tiles using variable-width
    /// SIMD AABB frustum culling ([`Frustum::intersects_aabbs_batch`]), deferring geometry key,
    /// material texture, and transform decomposition work until after visibility and frustum
    /// rejection.
    #[expect(
        clippy::too_many_arguments,
        reason = "mesh collection receives GPU context, scene/camera/frustum views, pass flags, and scratch outputs"
    )]
    pub(super) fn collect_meshes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        worlds: &[Mat4],
        camera: &Camera,
        camera_frustum: &Frustum,
        mirror_pass: bool,
        collect_shadow_casters: bool,
        max_draw_distance: Option<f32>,
        frame: u64,
        scratch: &mut PrepareScratch,
        caster_bounds: &mut Bounds,
        plane_bounds: &mut Bounds,
    ) {
        let meshes = scene.meshes();
        if meshes.is_empty() {
            return;
        }
        let scene_id = scene.id();
        let samples = self.formats.samples;
        let eye = camera.eye;
        let forward = camera.forward();
        let has_outlines = !scene.outlined_nodes().is_empty();
        let visible_nodes = scene.graph().world_visibility_slice();

        let mut batch_cache = BatchLookupCache::default();
        let mut parent_cache: Option<(NodeId, Option<Vec3>)> = None;
        let mut mat_cache: [Option<CachedMeshMaterial>; 4] = [None; 4];
        let mut mat_cache_mru = 0_usize;
        let mut mat_cache_next = 0_usize;

        // L1-resident per-tile SoA buffers reused across every 64-mesh tile.
        let mut active = [false; CULL_TILE];
        let mut in_camera = [false; CULL_TILE];
        let mut tile_has_aabb = [false; CULL_TILE];
        let mut tile_worlds = [Mat4::IDENTITY; CULL_TILE];
        let mut tile_centers = [Vec3::ZERO; CULL_TILE];
        let mut tile_halves = [Vec3::ZERO; CULL_TILE];
        let mut tile_probes = [None; CULL_TILE];
        let mut tile_morphed: [Option<(u64, Arc<MeshData>)>; CULL_TILE] =
            std::array::from_fn(|_| None);

        let mut cx = [0.0_f32; CULL_TILE];
        let mut cy = [0.0_f32; CULL_TILE];
        let mut cz = [0.0_f32; CULL_TILE];
        let mut hx = [0.0_f32; CULL_TILE];
        let mut hy = [0.0_f32; CULL_TILE];
        let mut hz = [0.0_f32; CULL_TILE];
        let mut batch_slots = [0_usize; CULL_TILE];
        let mut batch_vis = [false; CULL_TILE];

        let mut tile_base = 0;
        while tile_base < meshes.len() {
            let tile_len = (meshes.len() - tile_base).min(CULL_TILE);
            let mut batch_n = 0;

            for slot in 0..tile_len {
                let entry = &meshes[tile_base + slot];
                let probe = offscreen::live_probe(scene, entry);
                if (mirror_pass && !entry.reflect_in_mirrors)
                    || !visible_nodes
                        .get(entry.node.index())
                        .copied()
                        .unwrap_or(false)
                    || self.offscreen.hides(probe)
                    || entry.geometry.is_empty()
                {
                    active[slot] = false;
                    continue;
                }
                let world = worlds
                    .get(entry.node.index())
                    .copied()
                    .unwrap_or(Mat4::IDENTITY);
                let morphed = if entry.has_active_morphs() {
                    self.resolve_morphed_mesh(scene_id, entry, frame)
                } else {
                    None
                };
                let local_aabb = match &morphed {
                    Some((_, mesh_arc)) => mesh_arc.local_aabb(),
                    None => entry.geometry.local_aabb(),
                };
                let (has_aabb, center, half) = match local_aabb {
                    Some(b) => {
                        let (c, h) = transform_aabb_center_half(b, world);
                        (true, c, h)
                    }
                    None => (false, world.w_axis.truncate(), Vec3::ZERO),
                };
                if max_draw_distance.is_some()
                    && !offscreen::within_draw_distance(
                        eye,
                        has_aabb.then(|| Aabb {
                            min: center - half,
                            max: center + half,
                        }),
                        world.w_axis.truncate(),
                        max_draw_distance,
                    )
                {
                    self.stats.culled_meshes += 1;
                    active[slot] = false;
                    continue;
                }

                active[slot] = true;
                tile_has_aabb[slot] = has_aabb;
                tile_worlds[slot] = world;
                tile_centers[slot] = center;
                tile_halves[slot] = half;
                tile_probes[slot] = probe;
                tile_morphed[slot] = morphed;

                if entry.frustum_culled && has_aabb {
                    cx[batch_n] = center.x;
                    cy[batch_n] = center.y;
                    cz[batch_n] = center.z;
                    hx[batch_n] = half.x;
                    hy[batch_n] = half.y;
                    hz[batch_n] = half.z;
                    batch_slots[batch_n] = slot;
                    batch_n += 1;
                } else {
                    in_camera[slot] = true;
                }
            }

            if batch_n > 0 {
                camera_frustum.intersects_aabbs_batch(
                    (&cx[..batch_n], &cy[..batch_n], &cz[..batch_n]),
                    (&hx[..batch_n], &hy[..batch_n], &hz[..batch_n]),
                    &mut batch_vis[..batch_n],
                );
                for k in 0..batch_n {
                    in_camera[batch_slots[k]] = batch_vis[k];
                }
            }

            for slot in 0..tile_len {
                if !active[slot] {
                    continue;
                }
                let entry_index = tile_base + slot;
                let entry = &meshes[entry_index];
                let world = tile_worlds[slot];
                let has_aabb = tile_has_aabb[slot];
                let center = tile_centers[slot];
                let half = tile_halves[slot];
                let probe = tile_probes[slot];
                let morphed = tile_morphed[slot].take();

                if !in_camera[slot] {
                    self.stats.culled_meshes += 1;
                    if collect_shadow_casters
                        && entry.shader.is_none()
                        && !entry.material.wireframe
                        && !entry.material.is_transparent()
                        && !entry.material.is_transmissive()
                        && entry.cast_shadow
                    {
                        if has_aabb {
                            let wb = Aabb {
                                min: center - half,
                                max: center + half,
                            };
                            if morphed.is_none() && matches!(entry.geometry, Geometry::Plane(_)) {
                                plane_bounds.add_aabb(wb);
                            } else {
                                caster_bounds.add_aabb(wb);
                            }
                        }
                        let morph_idx = match morphed {
                            Some(m) => {
                                let idx = scratch.offscreen_morphed.len() as u32;
                                scratch.offscreen_morphed.push(m);
                                idx
                            }
                            None => u32::MAX,
                        };
                        scratch.offscreen_casters.push(OffscreenCaster {
                            kind: OffscreenCasterKind::Mesh {
                                entry_index: entry_index as u32,
                                probe,
                                morph_idx,
                            },
                            bounded: entry.frustum_culled && has_aabb,
                            center,
                            half,
                        });
                    }
                    continue;
                }

                let world_aabb = has_aabb.then(|| Aabb {
                    min: center - half,
                    max: center + half,
                });
                let (key, geom_scale) = match &morphed {
                    Some(_) => (GeoKey::Morphed(scene_id, entry.node), Vec3::ONE),
                    None => (GeoKey::of(&entry.geometry), base_scale(&entry.geometry)),
                };
                let plain =
                    entry.shader.is_none() && !entry.material.wireframe && morphed.is_none();
                let key = self.probed_key(scene_id, entry.node, probe, key, plain);

                if let Some(shader) = &entry.shader {
                    if let Some((morph_gen, ref mesh_arc)) = morphed {
                        self.ensure_morphed_shader_mesh(device, key, mesh_arc, morph_gen, frame);
                    } else {
                        self.ensure_shader_mesh(key, &entry.geometry, frame);
                    }
                    let mut tex = NO_SHADER_TEXTURES;
                    for (tex_slot, id) in tex.iter_mut().zip(shader.textures) {
                        *tex_slot = self.textures.resolve(device, queue, scene, id, frame);
                    }
                    let item = ShaderItem {
                        key,
                        entry_index,
                        world: world * Mat4::from_scale(geom_scale),
                        pipeline: shader_pipeline_key(shader),
                        tex,
                    };
                    self.stats.instances += 1;
                    if shader.is_transparent() {
                        scratch.sorted.push(SortedItem {
                            depth: (center - eye).dot(forward),
                            order: scratch.sorted.len(),
                            kind: SortedKind::Shader(item),
                        });
                    } else {
                        scratch.shader_items.push(item);
                    }
                    continue;
                }

                let material = &entry.material;
                if material.wireframe {
                    if let Some((_, ref mesh_arc)) = morphed {
                        self.push_mesh_data_wireframe(mesh_arc, material, world, Vec3::ONE);
                    } else {
                        self.push_wireframe(&entry.geometry, material, key, world, frame);
                    }
                    continue;
                }

                self.stats.instances += 1;
                let (world_scale, world_rot, world_pos) =
                    decompose_world_cached(scene, worlds, entry.node, world, &mut parent_cache);
                let (batch_id, batch_order) = if let Some((morph_gen, ref mesh_arc)) = morphed {
                    batch_cache.invalidate(&key);
                    self.ensure_morphed_batch(device, queue, key, mesh_arc, morph_gen, frame)
                } else if let Some(hit) = batch_cache.get(&key) {
                    hit
                } else {
                    let resolved = self.ensure_batch(device, key, &entry.geometry, frame);
                    batch_cache.insert(key, resolved.0, resolved.1);
                    resolved
                };

                let mut matched_mat: Option<CachedMeshMaterial> = None;
                if entry.lightmap.is_none() {
                    if let Some(c) = mat_cache[mat_cache_mru]
                        && c.receive_shadow == entry.receive_shadow
                        && c.material == *material
                    {
                        matched_mat = Some(c);
                    } else {
                        for (idx, slot_opt) in mat_cache.iter().enumerate() {
                            if idx != mat_cache_mru
                                && let Some(c) = *slot_opt
                                && c.receive_shadow == entry.receive_shadow
                                && c.material == *material
                            {
                                mat_cache_mru = idx;
                                matched_mat = Some(c);
                                break;
                            }
                        }
                    }
                }

                let (
                    instance,
                    tex,
                    pipeline,
                    profile,
                    pipe_bucket,
                    solid,
                    alpha_masked,
                    transmissive,
                    transparent,
                    needs_mips,
                ) = if let Some(c) = matched_mat {
                    let mut inst = c.template;
                    inst.pos_emissive[..3].copy_from_slice(&world_pos.to_array());
                    inst.scale_fog[..3].copy_from_slice(&(world_scale * geom_scale).to_array());
                    inst.rotation = world_rot.to_array();
                    if c.has_thickness {
                        inst.set_volume_thickness(
                            material.thickness
                                * crate::mesh::instance_ext::volume_scale(world_scale),
                        );
                    }
                    (
                        inst,
                        c.tex,
                        c.pipeline,
                        c.profile,
                        c.pipeline_bucket,
                        c.solid,
                        c.alpha_masked,
                        c.transmissive,
                        c.transparent,
                        c.needs_mips,
                    )
                } else {
                    let tex = self.resolve_mesh_textures(
                        device,
                        queue,
                        scene,
                        material,
                        entry.lightmap,
                        frame,
                    );
                    let pipeline = mesh_pipeline_key(material);
                    let profile = mesh_shading_profile(material, pipeline, tex);
                    let pipe_bucket = pipeline_bucket(pipeline, profile, samples);
                    let solid = is_solid_opaque(material, pipeline, 0.0);
                    let alpha_masked = material.is_alpha_masked();
                    let transmissive = material.is_transmissive();
                    let transparent = material.is_transparent();
                    let needs_mips =
                        transmissive && super::water::material_needs_transmission_mips(material);
                    let inst = if entry.lightmap.is_none() {
                        let template = InstanceData::for_material(
                            material,
                            entry.receive_shadow,
                            Vec3::ZERO,
                            (Vec3::ONE, Vec3::ONE),
                            Quat::IDENTITY,
                        );
                        let has_thickness = material.thickness > 0.0;
                        mat_cache[mat_cache_next] = Some(CachedMeshMaterial {
                            material: *material,
                            receive_shadow: entry.receive_shadow,
                            template,
                            tex,
                            pipeline,
                            profile,
                            pipeline_bucket: pipe_bucket,
                            solid,
                            alpha_masked,
                            transmissive,
                            transparent,
                            needs_mips,
                            has_thickness,
                        });
                        mat_cache_mru = mat_cache_next;
                        mat_cache_next = (mat_cache_next + 1) & 3;
                        let mut inst = template;
                        inst.pos_emissive[..3].copy_from_slice(&world_pos.to_array());
                        inst.scale_fog[..3].copy_from_slice(&(world_scale * geom_scale).to_array());
                        inst.rotation = world_rot.to_array();
                        if has_thickness {
                            inst.set_volume_thickness(
                                material.thickness
                                    * crate::mesh::instance_ext::volume_scale(world_scale),
                            );
                        }
                        inst
                    } else {
                        let raw = InstanceData::for_material(
                            material,
                            entry.receive_shadow,
                            world_pos,
                            (world_scale, geom_scale),
                            world_rot,
                        );
                        self.lightmapped_instance(device, batch_id, raw, entry.lightmap)
                    };
                    (
                        inst,
                        tex,
                        pipeline,
                        profile,
                        pipe_bucket,
                        solid,
                        alpha_masked,
                        transmissive,
                        transparent,
                        needs_mips,
                    )
                };

                let depth = (center - eye).dot(forward);
                let outlined = has_outlines && draw::is_node_outlined(scene, entry.node);
                let item = MeshItem {
                    node: entry.node,
                    batch_id,
                    key,
                    batch_order,
                    instance,
                    pipeline,
                    profile,
                    pipeline_bucket: pipe_bucket,
                    tex,
                    depth_bucket: quantized_front_to_back_depth(depth),
                    solid,
                    alpha_masked,
                    cast_shadow: entry.cast_shadow,
                    frustum_culled: entry.frustum_culled,
                    world_aabb,
                    outlined,
                };
                if transmissive {
                    scratch.transmissive.push(TransmissiveItem {
                        depth,
                        order: scratch.transmissive.len(),
                        needs_mips,
                        kind: TransmissiveKind::Mesh(Box::new(item)),
                    });
                } else if transparent {
                    scratch.sorted.push(SortedItem {
                        depth,
                        order: scratch.sorted.len(),
                        kind: SortedKind::Mesh(item),
                    });
                } else {
                    if tex != NO_TEXTURES {
                        scratch.has_textured_opaque = true;
                    }
                    if entry.cast_shadow
                        && let Some(wb) = world_aabb
                    {
                        if morphed.is_none() && matches!(entry.geometry, Geometry::Plane(_)) {
                            plane_bounds.add_aabb(wb);
                        } else {
                            caster_bounds.add_aabb(wb);
                        }
                    }
                    scratch.opaque.push(item);
                }
            }

            tile_base += tile_len;
        }
    }
}

/// Evaluates `0..shadow_frustums.len()` (`<= 16`) shadow-slot visibility bitmasks in SIMD across a
/// tile of up to [`CULL_TILE`] bounded shadow casters (`batch_slots` maps SoA lanes back to tile
/// indices in `masks`).
pub(super) fn eval_shadow_slot_masks_simd(
    shadow_frustums: &[Frustum],
    cx: &[f32],
    cy: &[f32],
    cz: &[f32],
    hx: &[f32],
    hy: &[f32],
    hz: &[f32],
    batch_slots: &[usize],
    masks: &mut [u16; CULL_TILE],
) {
    let batch_n = batch_slots.len();
    if batch_n == 0 {
        return;
    }
    let mut batch_vis = [false; CULL_TILE];
    for (slot, frustum) in shadow_frustums.iter().enumerate() {
        frustum.intersects_aabbs_batch(
            (&cx[..batch_n], &cy[..batch_n], &cz[..batch_n]),
            (&hx[..batch_n], &hy[..batch_n], &hz[..batch_n]),
            &mut batch_vis[..batch_n],
        );
        let bit = 1_u16 << slot;
        for k in 0..batch_n {
            if batch_vis[k] {
                masks[batch_slots[k]] |= bit;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use relic_core::{
        Geometry, InstancedMesh, Mesh, MeshData, PerspectiveCamera, Scene, StandardMaterial,
        Transform,
    };

    use crate::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

    #[test]
    fn zero_triangle_custom_meshes_are_skipped_without_batches_or_draws() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let mut empty_with_verts = MeshData::default();
        empty_with_verts.vertices.push(relic_core::Vertex::new(
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0],
        ));

        let mut scene = Scene::new();
        scene.add_mesh(Mesh::new(
            Geometry::custom(MeshData::default()),
            StandardMaterial::default(),
        ));
        scene.add_mesh(Mesh::new(
            Geometry::custom(empty_with_verts),
            StandardMaterial::default(),
        ));
        scene.add_instanced_mesh(InstancedMesh::from_transforms(
            Geometry::custom(MeshData::default()),
            StandardMaterial::default(),
            vec![Transform::IDENTITY],
        ));

        let cam = PerspectiveCamera::new(1.0, 1.0, 0.1, 50.0)
            .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO)
            .into_camera();
        let target = OffscreenTarget::new(&gpu.device, 32, 32, TargetFormats::single_sample());
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::single_sample());
        renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);

        let stats = renderer.stats();
        assert_eq!(stats.instances, 0);
        assert_eq!(stats.draw_calls, 0);
        assert_eq!(stats.cached_batches, 0);
    }

    #[test]
    fn frustum_culled_meshes_skip_batch_allocation_unless_inside_active_shadow_frustum() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let cam = PerspectiveCamera::new(0.8, 1.0, 0.1, 50.0)
            .look_at(Vec3::new(0.0, 2.0, 5.0), Vec3::new(0.0, 1.0, -5.0))
            .into_camera();
        let target = OffscreenTarget::new(&gpu.device, 32, 32, TargetFormats::single_sample());
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::single_sample());

        // 1. Unshadowed scene: off-camera custom meshes behind the camera (+Z = 40 m) must
        //    allocate zero GPU geometry batches.
        let mut unshadowed = Scene::new().with_directional_light(
            relic_core::DirectionalLight::new(Vec3::new(0.2, 1.0, 0.3), 1.5)
                .with_cast_shadow(false),
        );
        for i in 0..16_u32 {
            unshadowed.add_mesh(
                Mesh::new(
                    Geometry::custom(relic_core::box_mesh(Vec3::ONE)),
                    StandardMaterial::default(),
                )
                .with_xyz(i as f32 * 2.0, 1.0, 40.0),
            );
        }
        renderer.render(&gpu.device, &gpu.queue, &unshadowed, &cam, &target);
        assert_eq!(renderer.stats().culled_meshes, 16);
        assert_eq!(
            renderer.stats().cached_batches,
            0,
            "unshadowed scene must not allocate batches for frustum-culled meshes"
        );

        // 2. Shadowed 20 m CSM scene: far off-camera casters (200 m away) must still allocate
        //    zero batches, while a near off-camera caster (6 m behind eye) allocates its 1 batch.
        let mut shadowed = Scene::new().with_directional_light(
            relic_core::DirectionalLight::new(Vec3::new(0.2, 1.0, 0.3), 1.5)
                .with_cast_shadow(true)
                .with_csm(1, 20.0),
        );
        for i in 0..8_u32 {
            shadowed.add_mesh(
                Mesh::new(
                    Geometry::custom(relic_core::box_mesh(Vec3::ONE)),
                    StandardMaterial::default(),
                )
                .with_xyz(i as f32 * 3.0, 1.0, 220.0),
            );
        }
        shadowed.add_mesh(
            Mesh::new(
                Geometry::custom(relic_core::box_mesh(Vec3::ONE)),
                StandardMaterial::default(),
            )
            .with_xyz(0.0, 2.0, 11.0),
        );
        renderer.render(&gpu.device, &gpu.queue, &shadowed, &cam, &target);
        assert_eq!(
            renderer.stats().cached_batches,
            1,
            "only the off-camera caster inside the 20 m CSM frustum should allocate a batch"
        );
    }
}
