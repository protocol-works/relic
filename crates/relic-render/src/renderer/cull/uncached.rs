//! Uncached / offscreen / special-material fallback mesh collection for [`super`].

use std::sync::Arc;

use glam::{Mat4, Quat, Vec3};
use relic_core::{Aabb, Camera, Frustum, Geometry, MeshData, MeshEntry, NodeId, Scene};

use super::cache::entry_is_opaque_shadow_caster;
use super::{CULL_TILE, CachedMeshMaterial, decompose_world_cached};
use crate::mesh::InstanceData;
use crate::renderer::batch_arena::BatchLookupCache;
use crate::renderer::geo_key::{GeoKey, base_scale};
use crate::renderer::material_cache::NO_TEXTURES;
use crate::renderer::pipeline_key::{
    is_solid_opaque, mesh_pipeline_key, mesh_shading_profile, pipeline_bucket,
    quantized_front_to_back_depth, shader_pipeline_key,
};
use crate::renderer::scratch::{
    Bounds, MeshItem, OffscreenCaster, OffscreenCasterKind, PrepareScratch, ShaderItem, SortedItem,
    SortedKind, TransmissiveItem, TransmissiveKind, transform_aabb_center_half,
};
use crate::renderer::{NO_SHADER_TEXTURES, Renderer, draw, offscreen, water};

struct UncachedMeshCandidate<'a> {
    entry_index: usize,
    entry: &'a MeshEntry,
    world: Mat4,
    has_aabb: bool,
    center: Vec3,
    half: Vec3,
    probe: Option<relic_core::CubeCameraId>,
    morphed: Option<(u64, Arc<MeshData>)>,
    in_cam: bool,
}

impl Renderer {
    #[expect(
        clippy::too_many_arguments,
        reason = "single-entry fallback preserves exact per-entry ordering with shared caches"
    )]
    pub(super) fn collect_single_fallback_mesh(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        worlds: &[Mat4],
        visible_nodes: &[bool],
        camera_frustum: &Frustum,
        (camera, has_outlines, collect_shadow_casters, frame): (&Camera, bool, bool, u64),
        entry_index: usize,
        (batch_cache, parent_cache): (&mut BatchLookupCache, &mut Option<(NodeId, Option<Vec3>)>),
        (mat_cache, mat_cache_mru, mat_cache_next): (
            &mut [Option<CachedMeshMaterial>; 4],
            &mut usize,
            &mut usize,
        ),
        scratch: &mut PrepareScratch,
        caster_bounds: &mut Bounds,
        plane_bounds: &mut Bounds,
    ) {
        let entry = &scene.meshes()[entry_index];
        if !visible_nodes
            .get(entry.node.index())
            .copied()
            .unwrap_or(false)
            || entry.geometry.is_empty()
        {
            return;
        }
        let scene_id = scene.id();
        let probe = offscreen::live_probe(scene, entry);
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
        let in_cam = !entry.frustum_culled
            || !has_aabb
            || camera_frustum.intersects_aabb(&Aabb {
                min: center - half,
                max: center + half,
            });
        self.emit_uncached_mesh_entry(
            device,
            queue,
            scene,
            worlds,
            (camera, has_outlines, collect_shadow_casters, frame),
            UncachedMeshCandidate {
                entry_index,
                entry,
                world,
                has_aabb,
                center,
                half,
                probe,
                morphed,
                in_cam,
            },
            (batch_cache, parent_cache),
            (mat_cache, mat_cache_mru, mat_cache_next),
            scratch,
            caster_bounds,
            plane_bounds,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "offscreen / render-target tiled fallback receives pass views and scratch outputs"
    )]
    pub(super) fn collect_meshes_uncached(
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
        let scene_id = scene.id();
        let eye = camera.eye;
        let has_outlines = !scene.outlined_nodes().is_empty();
        let visible_nodes = scene.graph().world_visibility_slice();

        let mut batch_cache = BatchLookupCache::default();
        let mut parent_cache: Option<(NodeId, Option<Vec3>)> = None;
        let mut mat_cache: [Option<CachedMeshMaterial>; 4] = [None; 4];
        let mut mat_cache_mru = 0_usize;
        let mut mat_cache_next = 0_usize;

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
                self.emit_uncached_mesh_entry(
                    device,
                    queue,
                    scene,
                    worlds,
                    (camera, has_outlines, collect_shadow_casters, frame),
                    UncachedMeshCandidate {
                        entry_index,
                        entry,
                        world: tile_worlds[slot],
                        has_aabb: tile_has_aabb[slot],
                        center: tile_centers[slot],
                        half: tile_halves[slot],
                        probe: tile_probes[slot],
                        morphed: tile_morphed[slot].take(),
                        in_cam: in_camera[slot],
                    },
                    (&mut batch_cache, &mut parent_cache),
                    (&mut mat_cache, &mut mat_cache_mru, &mut mat_cache_next),
                    scratch,
                    caster_bounds,
                    plane_bounds,
                );
            }

            tile_base += tile_len;
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared uncached emitter handles shaders, wireframes, morphs, probes, lightmaps, and detail maps"
    )]
    fn emit_uncached_mesh_entry(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        worlds: &[Mat4],
        (camera, has_outlines, collect_shadow_casters, frame): (&Camera, bool, bool, u64),
        cand: UncachedMeshCandidate<'_>,
        (batch_cache, parent_cache): (&mut BatchLookupCache, &mut Option<(NodeId, Option<Vec3>)>),
        (mat_cache, mat_cache_mru, mat_cache_next): (
            &mut [Option<CachedMeshMaterial>; 4],
            &mut usize,
            &mut usize,
        ),
        scratch: &mut PrepareScratch,
        caster_bounds: &mut Bounds,
        plane_bounds: &mut Bounds,
    ) {
        let eye = camera.eye;
        let forward = camera.forward();
        let UncachedMeshCandidate {
            entry_index,
            entry,
            world,
            has_aabb,
            center,
            half,
            probe,
            morphed,
            in_cam,
        } = cand;
        let scene_id = scene.id();
        let samples = self.formats.samples;
        if !in_cam {
            self.stats.culled_meshes += 1;
            if collect_shadow_casters && entry_is_opaque_shadow_caster(entry) {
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
            return;
        }

        let world_aabb = has_aabb.then(|| Aabb {
            min: center - half,
            max: center + half,
        });
        let (key, geom_scale) = match &morphed {
            Some(_) => (GeoKey::Morphed(scene_id, entry.node), Vec3::ONE),
            None => (GeoKey::of(&entry.geometry), base_scale(&entry.geometry)),
        };
        let plain = entry.shader.is_none() && !entry.material.wireframe && morphed.is_none();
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
            if self.textures.streaming().enabled {
                let fp = if entry.frustum_culled && has_aabb {
                    relic_core::projected_texture_footprint_px(
                        camera,
                        center,
                        half.length(),
                        self.effective_viewport_height_px(),
                    )
                } else {
                    f32::INFINITY
                };
                for key in tex.into_iter().flatten() {
                    self.textures.record_demand(key, fp, frame);
                }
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
                    rank: 0,
                    depth: (center - eye).dot(forward),
                    order: scratch.sorted.len(),
                    kind: SortedKind::Shader(item),
                });
            } else {
                scratch.shader_items.push(item);
            }
            return;
        }

        let material = &entry.material;
        if material.wireframe {
            if let Some((_, ref mesh_arc)) = morphed {
                self.push_mesh_data_wireframe(mesh_arc, material, world, Vec3::ONE);
            } else {
                self.push_wireframe(&entry.geometry, material, key, world, frame);
            }
            return;
        }

        self.stats.instances += 1;
        let (world_scale, world_rot, world_pos) =
            decompose_world_cached(scene, worlds, entry.node, world, parent_cache);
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
            if let Some(c) = mat_cache[*mat_cache_mru]
                && c.receive_shadow == entry.receive_shadow
                && c.material == *material
            {
                matched_mat = Some(c);
            } else {
                for (idx, slot_opt) in mat_cache.iter().enumerate() {
                    if idx != *mat_cache_mru
                        && let Some(c) = *slot_opt
                        && c.receive_shadow == entry.receive_shadow
                        && c.material == *material
                    {
                        *mat_cache_mru = idx;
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
                    material.thickness * crate::mesh::instance_ext::volume_scale(world_scale),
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
            let tex =
                self.resolve_mesh_textures(device, queue, scene, material, entry.lightmap, frame);
            let pipeline = mesh_pipeline_key(material);
            let profile = mesh_shading_profile(material, pipeline, tex);
            let pipe_bucket = pipeline_bucket(pipeline, profile, samples);
            let solid = is_solid_opaque(material, pipeline, 0.0);
            let alpha_masked = material.is_alpha_masked();
            let transmissive = material.is_transmissive();
            let transparent = material.is_transparent();
            let needs_mips = transmissive && water::material_needs_transmission_mips(material);
            let inst = if entry.lightmap.is_none() {
                let template = InstanceData::for_material(
                    material,
                    entry.receive_shadow,
                    Vec3::ZERO,
                    (Vec3::ONE, Vec3::ONE),
                    Quat::IDENTITY,
                );
                let has_thickness = material.thickness > 0.0;
                mat_cache[*mat_cache_next] = Some(CachedMeshMaterial {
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
                *mat_cache_mru = *mat_cache_next;
                *mat_cache_next = (*mat_cache_next + 1) & 3;
                let mut inst = template;
                inst.pos_emissive[..3].copy_from_slice(&world_pos.to_array());
                inst.scale_fog[..3].copy_from_slice(&(world_scale * geom_scale).to_array());
                inst.rotation = world_rot.to_array();
                if has_thickness {
                    inst.set_volume_thickness(
                        material.thickness * crate::mesh::instance_ext::volume_scale(world_scale),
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

        if self.textures.streaming().enabled && tex != NO_TEXTURES {
            let fp = if entry.frustum_culled && has_aabb {
                relic_core::projected_texture_footprint_px(
                    camera,
                    center,
                    half.length(),
                    self.effective_viewport_height_px(),
                )
            } else {
                f32::INFINITY
            };
            self.record_mat_tex_demand(tex, fp, frame);
        }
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
                rank: 0,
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
}
