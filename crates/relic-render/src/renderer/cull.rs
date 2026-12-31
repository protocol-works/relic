//! Batched SIMD frustum culling, SoA world-AABB & [`InstanceData`] memoization, and mesh
//! collection for [`super::Renderer`].

mod cache;
mod uncached;

use glam::{Mat4, Quat, Vec3, Vec4};
use relic_core::{Aabb, Camera, Frustum, Geometry, NodeId, Scene, StandardMaterial};

use self::cache::sync_and_cull_mesh_cache;
use super::batch_arena::{BatchId, BatchLookupCache};
use super::material_cache::{MatTexId, NO_TEXTURES};
use super::pipeline_key::{
    is_solid_opaque, mesh_pipeline_key, mesh_shading_profile, pipeline_bucket,
    quantized_front_to_back_depth,
};
use super::scratch::{
    Bounds, CachedGeoSlot, CachedInstState, CachedMaterialSlot, CachedOpaqueRef, CachedResolvedMat,
    CachedTrs, MeshItem, PrepareScratch, REF_CAST_SHADOW, REF_FRUSTUM_CULLED, REF_OUTLINED,
    REF_SLOT_OVERFLOW, SortedItem, SortedKind, TransmissiveItem, TransmissiveKind,
    VisOpaquePayload, materialize_cached_instance,
};
use super::{Renderer, draw};
use crate::mesh::{InstanceData, MeshPipelineKey, MeshShadingProfile};

/// L1-resident SoA tile size for SIMD batch AABB frustum culling.
pub(super) const CULL_TILE: usize = 64;

#[derive(Clone, Copy)]
pub(super) struct CachedMeshMaterial {
    pub(super) material: StandardMaterial,
    pub(super) receive_shadow: bool,
    pub(super) template: InstanceData,
    pub(super) tex: MatTexId,
    pub(super) pipeline: MeshPipelineKey,
    pub(super) profile: MeshShadingProfile,
    pub(super) pipeline_bucket: u16,
    pub(super) solid: bool,
    pub(super) alpha_masked: bool,
    pub(super) transmissive: bool,
    pub(super) transparent: bool,
    pub(super) needs_mips: bool,
    pub(super) has_thickness: bool,
}

#[inline]
fn is_pure_translation_parent(worlds: &[Mat4], parent: NodeId) -> bool {
    worlds.get(parent.index()).is_some_and(|pw| {
        pw.x_axis == Vec4::X
            && pw.y_axis == Vec4::Y
            && pw.z_axis == Vec4::Z
            && pw.w_axis.w.to_bits() == 1.0_f32.to_bits()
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
pub(super) fn decompose_world_cached(
    scene: &Scene,
    worlds: &[Mat4],
    node: NodeId,
    world: Mat4,
    parent_cache: &mut Option<(NodeId, bool)>,
) -> (Vec3, Quat, Vec3) {
    if let Some(sn) = scene.graph().node(node) {
        let pure_parent = match sn.parent {
            None => true,
            Some(p) => match *parent_cache {
                Some((cached_p, is_pure)) if cached_p == p => is_pure,
                _ => {
                    let resolved = is_pure_translation_parent(worlds, p);
                    *parent_cache = Some((p, resolved));
                    resolved
                }
            },
        };
        if pure_parent {
            let t = sn.transform;
            if t.scale.x > 0.0 && t.scale.y > 0.0 && t.scale.z > 0.0 && t.rotation.is_normalized() {
                return (t.scale, t.rotation, world.w_axis.truncate());
            }
        }
    }
    world.to_scale_rotation_translation()
}

impl Renderer {
    #[inline]
    pub(super) fn touch_cached_geo_slot(
        &mut self,
        device: &wgpu::Device,
        gs: &mut CachedGeoSlot,
        geometry: &Geometry,
        view_gen: u64,
        frame: u64,
    ) -> (BatchId, usize) {
        if gs.last_touched_view == view_gen {
            return gs.view_batch;
        }
        let resolved = match gs.batch_id.and_then(|id| {
            self.batches
                .touch_existing(id, &mut self.batch_order, frame)
                .map(|ord| (id, ord))
        }) {
            Some(hit) => hit,
            None => self.ensure_batch(device, gs.raw_key, geometry, frame),
        };
        gs.batch_id = Some(resolved.0);
        gs.view_batch = resolved;
        gs.last_touched_view = view_gen;
        resolved
    }

    #[inline]
    pub(super) fn touch_cached_mat_slot(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        ms: &mut CachedMaterialSlot,
        view_gen: u64,
        frame: u64,
    ) -> CachedResolvedMat {
        if ms.last_touched_view == view_gen
            && let Some(res) = ms.resolved
        {
            return res;
        }
        if let Some(res) = ms.resolved
            && res.bind_generation == self.material_bgs.eviction_generation()
            && self
                .material_bgs
                .touch_id_and_textures(res.tex, &mut self.textures, frame)
        {
            ms.last_touched_view = view_gen;
            return res;
        }
        let material = &ms.material;
        let tex = self.resolve_mesh_textures(device, queue, scene, material, None, frame);
        let pipeline = mesh_pipeline_key(material);
        let profile = mesh_shading_profile(material, pipeline, tex);
        let pipe_bucket = pipeline_bucket(pipeline, profile, self.formats.samples);
        let solid = is_solid_opaque(material, pipeline, 0.0);
        let alpha_masked = material.is_alpha_masked();
        let transmissive = material.is_transmissive();
        let transparent = material.is_transparent();
        let needs_mips = transmissive && super::water::material_needs_transmission_mips(material);
        let template = InstanceData::for_material(
            material,
            ms.receive_shadow,
            Vec3::ZERO,
            (Vec3::ONE, Vec3::ONE),
            Quat::IDENTITY,
        );
        let res = CachedResolvedMat {
            template,
            base_thickness: material.thickness,
            tex,
            pipeline,
            profile,
            pipeline_bucket: pipe_bucket,
            solid,
            alpha_masked,
            transmissive,
            transparent,
            needs_mips,
            scales_volume_thickness: !material.is_translucent(),
            bind_generation: self.material_bgs.eviction_generation(),
        };
        ms.resolved = Some(res);
        ms.last_touched_view = view_gen;
        res
    }

    /// Collects all visible [`Scene::meshes`] entries, using persistent SoA world AABBs, SIMD
    /// [`Frustum::intersects_aabbs_batch`], and memoized [`InstanceData`] on primary views while
    /// falling back to tiled collection on offscreen mirror or distance-culled passes.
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
        let cacheable_view = !mirror_pass
            && max_draw_distance.is_none()
            && self.offscreen.pass.is_none()
            && scene.render_targets().next().is_none();
        if meshes.is_empty() {
            if cacheable_view {
                let was_empty = scratch.mesh_cache.valid
                    && scratch.mesh_cache.scene_id == scene.id()
                    && scratch.mesh_cache.entries.is_empty();
                scratch.mesh_cache.invalidate();
                scratch.mesh_cache.valid = true;
                scratch.mesh_cache.active_this_view = true;
                scratch.mesh_cache.unchanged_this_view = was_empty;
                scratch.mesh_cache.has_no_uncached_casters = true;
                scratch.mesh_cache.scene_id = scene.id();
            }
            return;
        }
        if !cacheable_view {
            self.collect_meshes_uncached(
                device,
                queue,
                scene,
                worlds,
                camera,
                camera_frustum,
                mirror_pass,
                collect_shadow_casters,
                max_draw_distance,
                frame,
                scratch,
                caster_bounds,
                plane_bounds,
            );
            return;
        }

        let visible_nodes = scene.graph().world_visibility_slice();
        let origin_bits = self.floating_origin.active_origin.normalized_bits();
        sync_and_cull_mesh_cache(
            &mut scratch.mesh_cache,
            scene,
            worlds,
            visible_nodes,
            (
                camera_frustum,
                self.opaque_reuse
                    .carried_visibility(scene, camera, origin_bits),
            ),
            (
                self.formats_generation,
                self.formats.samples,
                self.batches.eviction_generation(),
                origin_bits,
            ),
        );
        scratch.mesh_cache.active_this_view = true;
        scratch.mesh_cache.view_gen = scratch.mesh_cache.view_gen.wrapping_add(1).max(1);
        let view_gen = scratch.mesh_cache.view_gen;

        if collect_shadow_casters {
            if scratch.mesh_cache.bounds_dirty {
                scratch.mesh_cache.recompute_shadow_bounds();
            }
            caster_bounds.merge(scratch.mesh_cache.caster_bounds);
            plane_bounds.merge(scratch.mesh_cache.plane_bounds);
        }

        self.begin_mesh_collection(
            (device, queue),
            (scene, camera),
            collect_shadow_casters,
            frame,
            scratch,
        );
        let n = scratch.mesh_cache.entries.len();

        let eye = camera.eye;
        let forward = camera.forward();
        let streaming_enabled = self.textures.streaming().enabled;
        let vh_px = self.effective_viewport_height_px();
        let eye_x = Vec4::splat(eye.x);
        let eye_y = Vec4::splat(eye.y);
        let eye_z = Vec4::splat(eye.z);
        let fwd_x = Vec4::splat(forward.x);
        let fwd_y = Vec4::splat(forward.y);
        let fwd_z = Vec4::splat(forward.z);
        let has_outlines = !scene.outlined_nodes().is_empty();
        let mut parent_cache: Option<(NodeId, bool)> = None;
        let mut batch_cache = BatchLookupCache::default();
        let mut mat_cache: [Option<CachedMeshMaterial>; 4] = [None; 4];
        let mut mat_cache_mru = 0_usize;
        let mut mat_cache_next = 0_usize;

        let mut visible_cached = 0_u32;
        let mut vis_buf = [0_usize; 4];
        let mut vis_len = 0_usize;

        let flush_vis = |this: &mut Self,
                         scratch: &mut PrepareScratch,
                         parent_cache: &mut Option<(NodeId, bool)>,
                         buf: &[usize]| {
            let mut vcx = [0.0_f32; 4];
            let mut vcy = [0.0_f32; 4];
            let mut vcz = [0.0_f32; 4];
            for (lane, &ei) in buf.iter().enumerate() {
                vcx[lane] = scratch.mesh_cache.cx[ei];
                vcy[lane] = scratch.mesh_cache.cy[ei];
                vcz[lane] = scratch.mesh_cache.cz[ei];
            }
            let depths_v = (Vec4::from_array(vcx) - eye_x) * fwd_x
                + (Vec4::from_array(vcy) - eye_y) * fwd_y
                + (Vec4::from_array(vcz) - eye_z) * fwd_z;
            let depths = depths_v.to_array();

            for (lane, &ei) in buf.iter().enumerate() {
                let meta = scratch.mesh_cache.entries[ei];
                let (batch_id, batch_order) = {
                    let gs = &mut scratch.mesh_cache.geo_slots[meta.geo_slot as usize];
                    if gs.last_touched_view == view_gen {
                        gs.view_batch
                    } else {
                        this.touch_cached_geo_slot(
                            device,
                            gs,
                            &meshes[ei].geometry,
                            view_gen,
                            frame,
                        )
                    }
                };
                let res = {
                    let ms = &mut scratch.mesh_cache.mat_slots[meta.mat_slot as usize];
                    if ms.last_touched_view == view_gen
                        && let Some(r) = ms.resolved
                    {
                        r
                    } else {
                        this.touch_cached_mat_slot(device, queue, scene, ms, view_gen, frame)
                    }
                };
                if streaming_enabled && res.tex != NO_TEXTURES {
                    let fp = if meta.has_aabb() && meta.is_frustum_culled() {
                        let c = Vec3::new(vcx[lane], vcy[lane], vcz[lane]);
                        let h = Vec3::new(
                            scratch.mesh_cache.hx[ei],
                            scratch.mesh_cache.hy[ei],
                            scratch.mesh_cache.hz[ei],
                        );
                        relic_core::projected_texture_footprint_px(camera, c, h.length(), vh_px)
                    } else {
                        f32::INFINITY
                    };
                    let ms = &mut scratch.mesh_cache.mat_slots[meta.mat_slot as usize];
                    if ms.demand_view != view_gen {
                        ms.demand_view = view_gen;
                        ms.max_footprint_px = fp;
                    } else if fp > ms.max_footprint_px {
                        ms.max_footprint_px = fp;
                    }
                }
                if scratch.mesh_cache.inst_state[ei] != CachedInstState::Ready {
                    let geom_scale =
                        scratch.mesh_cache.geo_slots[meta.geo_slot as usize].geom_scale;
                    let world = worlds
                        .get(meta.node.index())
                        .copied()
                        .unwrap_or(Mat4::IDENTITY);
                    let (ws, wr, _) =
                        decompose_world_cached(scene, worlds, meta.node, world, parent_cache);
                    scratch.mesh_cache.trs[ei] = CachedTrs {
                        scale_geom: (ws * geom_scale).to_array(),
                        volume_scale: crate::mesh::instance_ext::volume_scale(ws),
                        rotation: wr.to_array(),
                    };
                    scratch.mesh_cache.inst_state[ei] = CachedInstState::Ready;
                }

                let depth = depths[lane];
                let depth_bucket = quantized_front_to_back_depth(depth);
                let outlined = has_outlines && draw::is_node_outlined(scene, meta.node);

                if !res.transmissive && !res.transparent {
                    if res.tex != NO_TEXTURES {
                        scratch.has_textured_opaque = true;
                    }
                    let mut ref_flags = 0_u8;
                    if outlined {
                        ref_flags |= REF_OUTLINED;
                    }
                    if meta.is_frustum_culled() {
                        ref_flags |= REF_FRUSTUM_CULLED;
                    }
                    if meta.cast_shadow() {
                        ref_flags |= REF_CAST_SHADOW;
                    }
                    if meta.geo_slot > u32::from(u16::MAX) || meta.mat_slot > u32::from(u16::MAX) {
                        ref_flags |= REF_SLOT_OVERFLOW;
                    }
                    scratch.opaque_cached.push(CachedOpaqueRef {
                        entry_idx: ei as u32,
                        batch_order: batch_order as u32,
                        depth_bucket,
                        geo_slot: meta.geo_slot as u16,
                        mat_slot: meta.mat_slot as u16,
                        flags: ref_flags,
                    });
                    scratch.opaque_vis_payload.push(VisOpaquePayload {
                        center: [vcx[lane], vcy[lane], vcz[lane]],
                        half: [
                            scratch.mesh_cache.hx[ei],
                            scratch.mesh_cache.hy[ei],
                            scratch.mesh_cache.hz[ei],
                        ],
                        trs: scratch.mesh_cache.trs[ei],
                    });
                } else {
                    scratch.blended.push(ei as u32);
                    let key = scratch.mesh_cache.geo_slots[meta.geo_slot as usize].raw_key;
                    let pos = worlds
                        .get(meta.node.index())
                        .map_or([0.0; 3], |w| w.w_axis.truncate().to_array());
                    let trs = &scratch.mesh_cache.trs[ei];
                    let instance = materialize_cached_instance(&res, pos, trs);
                    let world_aabb = meta.has_aabb().then(|| {
                        let c = Vec3::new(vcx[lane], vcy[lane], vcz[lane]);
                        let h = Vec3::new(
                            scratch.mesh_cache.hx[ei],
                            scratch.mesh_cache.hy[ei],
                            scratch.mesh_cache.hz[ei],
                        );
                        Aabb::new(c - h, c + h)
                    });
                    let item = MeshItem {
                        node: meta.node,
                        batch_id,
                        key,
                        batch_order,
                        instance,
                        pipeline: res.pipeline,
                        profile: res.profile,
                        pipeline_bucket: res.pipeline_bucket,
                        tex: res.tex,
                        depth_bucket,
                        solid: res.solid,
                        alpha_masked: res.alpha_masked,
                        cast_shadow: meta.cast_shadow(),
                        frustum_culled: meta.is_frustum_culled(),
                        world_aabb,
                        outlined,
                    };
                    if res.transmissive {
                        scratch.transmissive.push(TransmissiveItem {
                            depth,
                            order: scratch.transmissive.len(),
                            needs_mips: res.needs_mips,
                            kind: TransmissiveKind::Mesh(Box::new(item)),
                        });
                    } else {
                        scratch.sorted.push(SortedItem {
                            rank: 0,
                            depth,
                            order: scratch.sorted.len(),
                            kind: SortedKind::Mesh(item),
                        });
                    }
                }
            }
        };

        let carried = self.opaque_reuse.carries();
        if !carried && scratch.mesh_cache.fallback_indices.is_empty() {
            let mut i = 0;
            while i + 8 <= n {
                if scratch.mesh_cache.in_camera[i..i + 8] == [false; 8] {
                    i += 8;
                    continue;
                }
                for k in 0..8 {
                    if scratch.mesh_cache.in_camera[i + k] {
                        vis_buf[vis_len] = i + k;
                        vis_len += 1;
                        visible_cached += 1;
                        if vis_len == 4 {
                            flush_vis(self, scratch, &mut parent_cache, &vis_buf);
                            vis_len = 0;
                        }
                    }
                }
                i += 8;
            }
            while i < n {
                if scratch.mesh_cache.in_camera[i] {
                    vis_buf[vis_len] = i;
                    vis_len += 1;
                    visible_cached += 1;
                    if vis_len == 4 {
                        flush_vis(self, scratch, &mut parent_cache, &vis_buf);
                        vis_len = 0;
                    }
                }
                i += 1;
            }
            if vis_len > 0 {
                flush_vis(self, scratch, &mut parent_cache, &vis_buf[..vis_len]);
            }
        } else {
            // A carried view still visits what is sorted by depth or prepared outside the cache.
            let mut next = 0;
            let mut next_fallback = 0;
            loop {
                let i = if carried {
                    let Some(i) = next_ascending(
                        (self.opaque_reuse.blended(), &mut next),
                        (&scratch.mesh_cache.fallback_indices, &mut next_fallback),
                    ) else {
                        break;
                    };
                    i as usize
                } else if next < n {
                    next += 1;
                    next - 1
                } else {
                    break;
                };
                if scratch.mesh_cache.entries[i].is_fallback() {
                    if vis_len > 0 {
                        flush_vis(self, scratch, &mut parent_cache, &vis_buf[..vis_len]);
                        vis_len = 0;
                    }
                    self.collect_single_fallback_mesh(
                        device,
                        queue,
                        scene,
                        worlds,
                        visible_nodes,
                        camera_frustum,
                        (camera, has_outlines, collect_shadow_casters, frame),
                        i,
                        (&mut batch_cache, &mut parent_cache),
                        (&mut mat_cache, &mut mat_cache_mru, &mut mat_cache_next),
                        scratch,
                        caster_bounds,
                        plane_bounds,
                    );
                    continue;
                }
                if scratch.mesh_cache.in_camera[i] {
                    vis_buf[vis_len] = i;
                    vis_len += 1;
                    visible_cached += 1;
                    if vis_len == 4 {
                        flush_vis(self, scratch, &mut parent_cache, &vis_buf);
                        vis_len = 0;
                    }
                }
            }
            if vis_len > 0 {
                flush_vis(self, scratch, &mut parent_cache, &vis_buf[..vis_len]);
            }
        }

        if streaming_enabled && !carried {
            for ms in &scratch.mesh_cache.mat_slots {
                if ms.demand_view == view_gen
                    && let Some(res) = ms.resolved
                {
                    self.record_mat_tex_demand(res.tex, ms.max_footprint_px, frame);
                }
            }
        }
        if carried {
            visible_cached = self.opaque_reuse.visible();
        } else {
            self.end_mesh_collection(visible_cached, scratch);
        }
        self.stats.instances += visible_cached;
        self.stats.culled_meshes += scratch
            .mesh_cache
            .active_count
            .saturating_sub(visible_cached);
    }
}

/// The lowest index not visited yet in either of two ascending lists without common indices.
fn next_ascending(a: (&[u32], &mut usize), b: (&[u32], &mut usize)) -> Option<u32> {
    let (from, at) = match (a.0.get(*a.1), b.0.get(*b.1)) {
        (Some(x), Some(y)) if y < x => b,
        (None, _) => b,
        _ => a,
    };
    let index = from.get(*at).copied()?;
    *at += 1;
    Some(index)
}

/// Evaluates shadow-slot visibility bitmasks for `candidate_mask` slots in SIMD across up to
/// [`CULL_TILE`] bounded shadow casters (`batch_slots` maps SoA lanes back to tile indices).
pub(super) fn eval_shadow_slot_masks_filtered_simd(
    shadow_frustums: &[Frustum],
    candidate_mask: u16,
    (cx, cy, cz): (&[f32], &[f32], &[f32]),
    (hx, hy, hz): (&[f32], &[f32], &[f32]),
    batch_slots: &[usize],
    masks: &mut [u16; CULL_TILE],
) {
    let batch_n = batch_slots.len();
    if batch_n == 0 || candidate_mask == 0 {
        return;
    }
    let mut batch_vis = [false; CULL_TILE];
    let mut rem = candidate_mask;
    while rem != 0 {
        let slot = rem.trailing_zeros() as usize;
        rem &= rem - 1;
        let Some(frustum) = shadow_frustums.get(slot) else {
            continue;
        };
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

    #[test]
    fn mesh_prep_cache_matches_fresh_renderer_across_camera_parent_transform_and_material_edits() {
        use glam::Quat;
        use relic_core::{
            BoxGeometry, CylinderGeometry, DirectionalLight, PlaneGeometry, SphereGeometry,
            Texture2D,
        };

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats::single_sample();
        let target_cached = OffscreenTarget::new(&gpu.device, 128, 96, formats);
        let target_fresh = OffscreenTarget::new(&gpu.device, 128, 96, formats);
        let mut renderer = Renderer::new(&gpu.device, formats);

        let mut scene = Scene::new()
            .with_background(0x0b0f18)
            .with_directional_light(
                DirectionalLight::new(Vec3::new(-0.45, 0.85, 0.35), 1.6).with_cast_shadow(true),
            );
        let tex_a = scene.add_texture(Texture2D::checkerboard(16, 4, 0xeeaa55, 0x223344));
        scene.add_mesh(
            Mesh::new(
                PlaneGeometry::new(60.0, 60.0),
                StandardMaterial::dielectric_hex(0x7c828d, 0.75),
            )
            .with_cast_shadow(false),
        );

        let parent = scene.add_group("cluster", Transform::from_xyz(0.0, 0.0, 0.0));
        let mut nodes = Vec::new();
        for i in 0..24_i32 {
            let x = ((i % 6) as f32 - 2.5) * 2.2;
            let z = ((i / 6) as f32 - 1.5) * 3.0;
            let geo = match i % 4 {
                0 => BoxGeometry::new(0.8, 1.3, 0.8),
                1 => SphereGeometry::new(0.55, 16),
                2 => CylinderGeometry::uniform(0.45, 1.2, 16),
                _ => Geometry::custom(relic_core::box_mesh(Vec3::new(0.7, 0.9, 1.1))),
            };
            let mat = if i % 5 == 0 {
                StandardMaterial::from_hex(0xffffff).with_albedo_map(tex_a)
            } else if i == 23 {
                StandardMaterial::from_hex(0x55aaff).transparent(0.55)
            } else {
                StandardMaterial::dielectric_hex(0xd46a4c, 0.45)
            };
            let n = scene.add_mesh_to(
                parent,
                Mesh::new(geo, mat).with_transform(
                    Transform::from_xyz(x, 0.7, z)
                        .with_rotation(Quat::from_rotation_y(i as f32 * 0.3)),
                ),
            );
            nodes.push(n);
        }

        let cam_a = PerspectiveCamera::new(0.85, 128.0 / 96.0, 0.1, 120.0)
            .look_at(Vec3::new(0.0, 4.5, 11.0), Vec3::new(0.0, 0.6, 0.0))
            .into_camera();
        let cam_b = PerspectiveCamera::new(0.85, 128.0 / 96.0, 0.1, 120.0)
            .look_at(Vec3::new(8.5, 5.0, -7.5), Vec3::new(-1.0, 0.5, 1.0))
            .into_camera();

        let assert_exact = |label: &str, r: &mut Renderer, s: &Scene, c: &relic_core::Camera| {
            r.render(&gpu.device, &gpu.queue, s, c, &target_cached);
            let got = target_cached
                .read_rgba(&gpu.device, &gpu.queue)
                .expect("cached readback");
            let mut fresh = Renderer::new(&gpu.device, formats);
            fresh.render(&gpu.device, &gpu.queue, s, c, &target_fresh);
            let expected = target_fresh
                .read_rgba(&gpu.device, &gpu.queue)
                .expect("fresh readback");
            assert_eq!(got, expected, "{label}: cached render diverged from fresh");
        };

        // 1. Cold build, 2. Still frame (ShadowSceneMemo + MeshPrepCache hit), 3. Camera turn.
        assert_exact("cold", &mut renderer, &scene, &cam_a);
        assert_exact("still", &mut renderer, &scene, &cam_a);
        assert_eq!(renderer.stats().cached_shadow_tiles, 1);
        assert_exact("camera_turn", &mut renderer, &scene, &cam_b);

        // 4. Parent pure-translation move.
        if let Some(t) = scene.transform_mut(parent) {
            t.position.x = 1.35;
        }
        assert_exact("parent_translate", &mut renderer, &scene, &cam_a);

        // 5. Individual prop translation + rotation/scale moves.
        if let Some(t) = scene.transform_mut(nodes[2]) {
            t.position.y = 1.65;
        }
        if let Some(t) = scene.transform_mut(nodes[3]) {
            t.rotation = Quat::from_rotation_x(0.65);
            t.scale = Vec3::new(1.3, 0.8, 1.15);
        }
        assert_exact("prop_trs_moves", &mut renderer, &scene, &cam_a);

        // 6. Material edit (including off-camera mesh edited while behind cam_a, then viewed by
        //    turning around), texture replacement, geometry replacement, visibility toggle, and
        //    node addition.
        let behind = scene.add_mesh(
            Mesh::new(
                BoxGeometry::cube(1.2),
                StandardMaterial::dielectric_hex(0xaa3333, 0.5),
            )
            .with_xyz(0.0, 1.0, 35.0),
        );
        assert_exact("with_offscreen_prop", &mut renderer, &scene, &cam_a);
        if let Some(m) = scene.material_mut(behind) {
            *m = StandardMaterial::gold();
        }
        assert_exact(
            "offscreen_mat_edit_still_hidden",
            &mut renderer,
            &scene,
            &cam_a,
        );
        let cam_behind = PerspectiveCamera::new(0.85, 128.0 / 96.0, 0.1, 120.0)
            .look_at(Vec3::new(0.0, 2.5, 28.0), Vec3::new(0.0, 1.0, 35.0))
            .into_camera();
        assert_exact(
            "turn_to_edited_offscreen_prop",
            &mut renderer,
            &scene,
            &cam_behind,
        );

        if let Some(m) = scene.material_mut(nodes[1]) {
            *m = StandardMaterial::gold();
        }
        if let Some(entry) = scene.mesh_mut(nodes[5]) {
            entry.geometry = SphereGeometry::new(0.8, 16);
        }
        scene.replace_texture(tex_a, Texture2D::checkerboard(16, 2, 0x44dd88, 0x111122));
        scene.set_visible(nodes[4], false);
        scene.add_mesh(
            Mesh::new(BoxGeometry::cube(0.9), StandardMaterial::ceramic()).with_xyz(0.2, 1.8, 1.5),
        );
        assert_exact("edits_and_add", &mut renderer, &scene, &cam_a);
    }
}
