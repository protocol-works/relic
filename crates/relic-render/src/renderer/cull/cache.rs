//! Persistent [`MeshPrepCache`] construction and incremental verification for [`super`].

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use glam::{Mat4, Vec3};
use relic_core::{Aabb, Frustum, Geometry, MeshEntry, Scene, StandardMaterial};

use crate::renderer::FastHashMap;
use crate::renderer::batch_arena::BatchId;
use crate::renderer::geo_key::{GeoKey, base_scale};
use crate::renderer::scratch::{
    CachedEntryMeta, CachedGeoSlot, CachedInstState, CachedMaterialSlot, CachedTrs, ENTRY_ACTIVE,
    ENTRY_CAST_SHADOW, ENTRY_FALLBACK, ENTRY_FRUSTUM_CULLED, ENTRY_HAS_AABB, ENTRY_IS_PLANE,
    ENTRY_RECEIVE_SHADOW, ENTRY_REFLECT_IN_MIRRORS, MeshPrepCache, NODE_ENTRY_IDX_MASK,
    NODE_SINGLE_CASTER_BIT, NODE_SINGLE_ORIGIN_FAST_BIT, transform_aabb_center_half,
};
use crate::renderer::shadow_cache::DeterministicHasher;

#[inline]
pub(super) fn is_fallback_entry(entry: &MeshEntry) -> bool {
    entry.shader.is_some()
        || entry.material.wireframe
        || entry.has_active_morphs()
        || entry.env_probe.is_some()
        || entry.lightmap.is_some()
        || entry.material.has_surface_detail()
}

#[inline]
pub(super) fn entry_is_opaque_shadow_caster(entry: &MeshEntry) -> bool {
    entry.cast_shadow
        && entry.shader.is_none()
        && !entry.material.wireframe
        && !entry.material.is_transparent()
        && !entry.material.is_transmissive()
}

#[inline]
fn make_geo_slot(geometry: &Geometry) -> CachedGeoSlot {
    let raw_key = GeoKey::of(geometry);
    let geom_scale = base_scale(geometry);
    let local_aabb = geometry.local_aabb();
    let local_center = local_aabb.map_or(Vec3::ZERO, |b| (b.min + b.max) * 0.5);
    let origin_centered = local_center == Vec3::ZERO;
    let is_empty = geometry.is_empty();
    let is_plane = matches!(geometry, Geometry::Plane(_));
    let _custom_keepalive = match geometry {
        Geometry::Custom(arc) => Some(Arc::clone(arc)),
        _ => None,
    };
    CachedGeoSlot {
        raw_key,
        geom_scale,
        local_aabb,
        local_center,
        origin_centered,
        is_empty,
        is_plane,
        _custom_keepalive,
        batch_id: None,
        view_batch: (BatchId(0), 0),
        last_touched_view: 0,
    }
}

#[inline]
fn pack_entry_flags(entry: &MeshEntry, node_visible: bool, geo: &CachedGeoSlot) -> u16 {
    let has_aabb = geo.local_aabb.is_some();
    let mut flags = 0_u16;
    if node_visible && !geo.is_empty {
        flags |= ENTRY_ACTIVE;
    }
    if entry.frustum_culled && has_aabb {
        flags |= ENTRY_FRUSTUM_CULLED;
    }
    if has_aabb {
        flags |= ENTRY_HAS_AABB;
    }
    if geo.is_plane {
        flags |= ENTRY_IS_PLANE;
    }
    if entry.cast_shadow {
        flags |= ENTRY_CAST_SHADOW;
    }
    if entry.receive_shadow {
        flags |= ENTRY_RECEIVE_SHADOW;
    }
    if entry.reflect_in_mirrors {
        flags |= ENTRY_REFLECT_IN_MIRRORS;
    }
    flags
}

#[inline]
fn hash_material_slot(mat: &StandardMaterial, receive_shadow: bool) -> u64 {
    let mut h = DeterministicHasher::default();
    h.write_bool(receive_shadow);
    h.write_f32_slice(&mat.color);
    h.write_f32_pair(mat.metallic, mat.roughness);
    h.write_f32_pair(mat.emissive, mat.rim);
    h.write_f32_pair(mat.opacity, mat.alpha_cutoff);
    h.write_f32_pair(mat.clearcoat, mat.transmission);
    h.write_f32_slice(&mat.uv_scale);
    mat.blend_mode.hash(&mut h);
    mat.albedo_map.hash(&mut h);
    mat.normal_map.hash(&mut h);
    mat.roughness_map.hash(&mut h);
    mat.emissive_map.hash(&mut h);
    mat.ao_map.hash(&mut h);
    h.finish()
}

fn intern_geo_slot(
    geo_slots: &mut Vec<CachedGeoSlot>,
    geo_map: &mut FastHashMap<(GeoKey, [u32; 3]), u32>,
    geometry: &Geometry,
) -> u32 {
    let raw_key = GeoKey::of(geometry);
    let scale = base_scale(geometry);
    let map_key = (raw_key, scale.to_array().map(f32::to_bits));
    if let Some(&slot) = geo_map.get(&map_key) {
        return slot;
    }
    let slot = geo_slots.len() as u32;
    geo_slots.push(make_geo_slot(geometry));
    geo_map.insert(map_key, slot);
    slot
}

fn intern_mat_slot(
    mat_slots: &mut Vec<CachedMaterialSlot>,
    mat_map: &mut FastHashMap<u64, Vec<u32>>,
    material: &StandardMaterial,
    receive_shadow: bool,
) -> u32 {
    if let Some(last_idx) = mat_slots.len().checked_sub(1) {
        let last = &mat_slots[last_idx];
        if last.receive_shadow == receive_shadow && last.material == *material {
            return last_idx as u32;
        }
    }
    let bucket_key = hash_material_slot(material, receive_shadow);
    let bucket = mat_map.entry(bucket_key).or_default();
    for &idx in bucket.iter() {
        let s = &mat_slots[idx as usize];
        if s.receive_shadow == receive_shadow && s.material == *material {
            return idx;
        }
    }
    let slot = mat_slots.len() as u32;
    mat_slots.push(CachedMaterialSlot {
        material: *material,
        receive_shadow,
        is_opaque_caster_mat: !material.wireframe
            && !material.is_transparent()
            && !material.is_transmissive(),
        is_alpha_masked: material.is_alpha_masked(),
        resolved: None,
        last_touched_view: 0,
        max_footprint_px: 0.0,
        demand_view: 0,
    });
    bucket.push(slot);
    slot
}

pub(super) fn rebuild_mesh_cache(
    cache: &mut MeshPrepCache,
    scene: &Scene,
    worlds: &[Mat4],
    visible_nodes: &[bool],
    (formats_generation, samples, batch_eviction_gen, origin_bits): (u64, u32, u64, [u64; 3]),
) {
    let meshes = scene.meshes();
    let n = meshes.len();
    cache.valid = true;
    cache.placement_stamp = scene.graph().placement_stamp();
    cache.render_origin_bits = origin_bits;
    cache.entries_stamp = scene.meshes_stamp();
    cache.compared_stamp = cache.entries_stamp;
    cache.unchanged_this_view = false;
    cache.has_no_uncached_casters = true;
    cache.scene_id = scene.id();
    cache.formats_generation = formats_generation;
    cache.samples = samples;
    cache.batch_eviction_gen = batch_eviction_gen;
    cache.texture_content_ids.clear();
    cache.texture_content_ids.extend(
        scene
            .textures()
            .iter()
            .map(relic_core::Texture2D::content_id),
    );
    cache.graph_worlds.clear();
    cache.graph_worlds.extend_from_slice(worlds);
    cache.graph_visibility.clear();
    cache.graph_visibility.extend_from_slice(visible_nodes);

    cache.node_to_first_entry.clear();
    cache.node_to_first_entry.resize(worlds.len(), u32::MAX);
    cache.entry_next_on_node.clear();
    cache.entry_next_on_node.resize(n, u32::MAX);

    cache.geo_slots.clear();
    cache.mat_slots.clear();
    cache.entries.clear();
    cache.entries.reserve(n);
    cache.fallback_indices.clear();
    cache.cx.resize(n, 0.0);
    cache.cy.resize(n, 0.0);
    cache.cz.resize(n, 0.0);
    cache.hx.resize(n, 0.0);
    cache.hy.resize(n, 0.0);
    cache.hz.resize(n, 0.0);
    cache.in_camera.resize(n, false);
    cache.inst_state.clear();
    cache.inst_state.resize(n, CachedInstState::Unbuilt);
    cache.trs.resize(n, CachedTrs::default());

    let mut geo_map: FastHashMap<(GeoKey, [u32; 3]), u32> = FastHashMap::default();
    let mut mat_map: FastHashMap<u64, Vec<u32>> = FastHashMap::default();

    for (i, entry) in meshes.iter().enumerate() {
        let node_idx = entry.node.index();
        if node_idx < cache.node_to_first_entry.len() {
            let prev = cache.node_to_first_entry[node_idx];
            cache.entry_next_on_node[i] = if prev == u32::MAX {
                u32::MAX
            } else {
                prev & NODE_ENTRY_IDX_MASK
            };
            cache.node_to_first_entry[node_idx] = i as u32;
        }
        if is_fallback_entry(entry) {
            if entry_is_opaque_shadow_caster(entry) {
                cache.has_no_uncached_casters = false;
            }
            cache.fallback_indices.push(i as u32);
            cache.entries.push(CachedEntryMeta {
                node: entry.node,
                geo_slot: u32::MAX,
                mat_slot: u32::MAX,
                flags: ENTRY_FALLBACK,
            });
            continue;
        }
        let geo_slot = intern_geo_slot(&mut cache.geo_slots, &mut geo_map, &entry.geometry);
        let mat_slot = intern_mat_slot(
            &mut cache.mat_slots,
            &mut mat_map,
            &entry.material,
            entry.receive_shadow,
        );
        let node_vis = visible_nodes.get(node_idx).copied().unwrap_or(false);
        let geo = &cache.geo_slots[geo_slot as usize];
        let flags = pack_entry_flags(entry, node_vis, geo);
        let world = worlds.get(node_idx).copied().unwrap_or(Mat4::IDENTITY);
        let (c, h) = match geo.local_aabb {
            Some(b) => transform_aabb_center_half(b, world),
            None => (world.w_axis.truncate(), Vec3::ZERO),
        };
        cache.cx[i] = c.x;
        cache.cy[i] = c.y;
        cache.cz[i] = c.z;
        cache.hx[i] = h.x;
        cache.hy[i] = h.y;
        cache.hz[i] = h.z;
        cache.entries.push(CachedEntryMeta {
            node: entry.node,
            geo_slot,
            mat_slot,
            flags,
        });
    }
    if n < (NODE_ENTRY_IDX_MASK as usize) {
        let caster_mask = ENTRY_ACTIVE | ENTRY_CAST_SHADOW | ENTRY_HAS_AABB;
        for raw_head in &mut cache.node_to_first_entry {
            if *raw_head == u32::MAX {
                continue;
            }
            let ei = *raw_head as usize;
            if cache.entry_next_on_node[ei] == u32::MAX {
                let meta = cache.entries[ei];
                if !meta.is_fallback() && cache.geo_slots[meta.geo_slot as usize].origin_centered {
                    let mut tagged = (ei as u32) | NODE_SINGLE_ORIGIN_FAST_BIT;
                    if (meta.flags & caster_mask) == caster_mask {
                        tagged |= NODE_SINGLE_CASTER_BIT;
                    }
                    *raw_head = tagged;
                }
            }
        }
    }
    cache.rebuild_non_default_indices();
    cache.bounds_dirty = true;
}

fn cull_cache_frustum(cache: &mut MeshPrepCache, n: usize, camera_frustum: &Frustum) {
    camera_frustum.intersects_aabbs_batch(
        (&cache.cx[..n], &cache.cy[..n], &cache.cz[..n]),
        (&cache.hx[..n], &cache.hy[..n], &cache.hz[..n]),
        &mut cache.in_camera[..n],
    );
    for &raw_idx in &cache.non_default_indices {
        let idx = raw_idx as usize;
        cache.in_camera[idx] = cache.entries[idx].is_active();
    }
}

fn rebuild_and_cull_mesh_cache(
    cache: &mut MeshPrepCache,
    scene: &Scene,
    worlds: &[Mat4],
    visible_nodes: &[bool],
    camera_frustum: &Frustum,
    invalidation: (u64, u32, u64, [u64; 3]),
) {
    rebuild_mesh_cache(cache, scene, worlds, visible_nodes, invalidation);
    cull_cache_frustum(cache, scene.meshes().len(), camera_frustum);
}

fn sync_cache_invalidation(
    cache: &mut MeshPrepCache,
    scene: &Scene,
    formats_generation: u64,
    samples: u32,
    batch_eviction_gen: u64,
) -> bool {
    let tex_slice = scene.textures();
    let textures_match = tex_slice.len() == cache.texture_content_ids.len()
        && tex_slice
            .iter()
            .zip(&cache.texture_content_ids)
            .all(|(t, &cid)| t.content_id() == cid);
    if cache.formats_generation != formats_generation || cache.samples != samples || !textures_match
    {
        for ms in &mut cache.mat_slots {
            ms.resolved = None;
            ms.last_touched_view = 0;
        }
        cache.formats_generation = formats_generation;
        cache.samples = samples;
        if !textures_match {
            cache.texture_content_ids.clear();
            cache
                .texture_content_ids
                .extend(tex_slice.iter().map(relic_core::Texture2D::content_id));
        }
    }
    if cache.batch_eviction_gen != batch_eviction_gen {
        for gs in &mut cache.geo_slots {
            gs.batch_id = None;
            gs.last_touched_view = 0;
        }
        cache.batch_eviction_gen = batch_eviction_gen;
    }
    textures_match
}

enum VerifyOutcome {
    Rebuild,
    Synced {
        entries_unchanged: bool,
        flags_dirty: bool,
    },
}

struct EntryDiff {
    cur_vis: bool,
    geo_ok: bool,
    mat_ok: bool,
    need_full_mat_check: bool,
}

fn update_changed_mesh_entry(
    cache: &mut MeshPrepCache,
    i: usize,
    entry: &MeshEntry,
    meta: CachedEntryMeta,
    diff: EntryDiff,
    worlds: &[Mat4],
    camera_frustum: &Frustum,
) -> bool {
    let EntryDiff {
        cur_vis,
        geo_ok,
        mat_ok,
        need_full_mat_check,
    } = diff;
    let new_geo_slot = if geo_ok {
        meta.geo_slot
    } else {
        let slot = cache.geo_slots.len() as u32;
        cache.geo_slots.push(make_geo_slot(&entry.geometry));
        slot
    };
    let new_mat_slot = if mat_ok {
        meta.mat_slot
    } else {
        cache.update_entry_material(i, &entry.material, entry.receive_shadow)
    };
    let new_gs = &cache.geo_slots[new_geo_slot as usize];
    let new_flags = pack_entry_flags(entry, cur_vis, new_gs);
    let flags_changed = new_flags != meta.flags;
    if !geo_ok {
        let w = worlds
            .get(entry.node.index())
            .copied()
            .unwrap_or(Mat4::IDENTITY);
        let (c, h) = match new_gs.local_aabb {
            Some(b) => transform_aabb_center_half(b, w),
            None => (w.w_axis.truncate(), Vec3::ZERO),
        };
        cache.cx[i] = c.x;
        cache.cy[i] = c.y;
        cache.cz[i] = c.z;
        cache.hx[i] = h.x;
        cache.hy[i] = h.y;
        cache.hz[i] = h.z;
        cache.inst_state[i] = CachedInstState::Unbuilt;
    }
    let new_meta = CachedEntryMeta {
        node: entry.node,
        geo_slot: new_geo_slot,
        mat_slot: new_mat_slot,
        flags: new_flags,
    };
    cache.entries[i] = new_meta;
    if let Some(head) = cache.node_to_first_entry.get_mut(entry.node.index())
        && *head != u32::MAX
    {
        *head &= NODE_ENTRY_IDX_MASK;
    }
    if !geo_ok || flags_changed {
        cache.in_camera[i] = if !new_meta.is_active() {
            false
        } else if !new_meta.is_frustum_culled() {
            true
        } else {
            let c = Vec3::new(cache.cx[i], cache.cy[i], cache.cz[i]);
            let h = Vec3::new(cache.hx[i], cache.hy[i], cache.hz[i]);
            camera_frustum.intersects_aabb(&Aabb::new(c - h, c + h))
        };
        // If geometry expanded this entry into view and we skipped full material check above,
        // verify material equality now that it is visible.
        if cache.in_camera[i] && !need_full_mat_check {
            let ms_now = &cache.mat_slots[new_meta.mat_slot as usize];
            if entry.receive_shadow != ms_now.receive_shadow || entry.material != ms_now.material {
                let fixed_mat =
                    cache.update_entry_material(i, &entry.material, entry.receive_shadow);
                cache.entries[i].mat_slot = fixed_mat;
            }
        }
    }
    cache.bounds_dirty = true;
    flags_changed || !mat_ok
}

fn verify_mesh_entries(
    cache: &mut MeshPrepCache,
    meshes: &[MeshEntry],
    worlds: &[Mat4],
    visible_nodes: &[bool],
    camera_frustum: &Frustum,
    settle: bool,
) -> VerifyOutcome {
    let mut entries_unchanged = true;
    let mut flags_dirty = false;
    for (i, entry) in meshes.iter().enumerate() {
        let meta = cache.entries[i];
        if entry.node != meta.node {
            return VerifyOutcome::Rebuild;
        }
        let is_fb = is_fallback_entry(entry);
        if is_fb != meta.is_fallback() {
            return VerifyOutcome::Rebuild;
        }
        if is_fb {
            if entry_is_opaque_shadow_caster(entry) {
                cache.has_no_uncached_casters = false;
            }
            continue;
        }
        let gs = &cache.geo_slots[meta.geo_slot as usize];
        let geo_ok = GeoKey::of(&entry.geometry) == gs.raw_key
            && base_scale(&entry.geometry) == gs.geom_scale;
        let entry_opaque_caster = !entry.material.wireframe
            && !entry.material.is_transparent()
            && !entry.material.is_transmissive();
        let entry_alpha_masked = entry.material.is_alpha_masked();
        let ms = &cache.mat_slots[meta.mat_slot as usize];
        let need_full_mat_check = settle
            || cache.in_camera[i]
            || entry.receive_shadow != ms.receive_shadow
            || entry_opaque_caster != ms.is_opaque_caster_mat
            || entry_alpha_masked
            || ms.is_alpha_masked;
        let mat_ok = !need_full_mat_check
            || (entry.receive_shadow == ms.receive_shadow && entry.material == ms.material);
        let cur_vis = visible_nodes
            .get(entry.node.index())
            .copied()
            .unwrap_or(false);
        let expected_flags = pack_entry_flags(entry, cur_vis, gs);
        if geo_ok && mat_ok && expected_flags == meta.flags {
            continue;
        }
        entries_unchanged = false;
        flags_dirty |= update_changed_mesh_entry(
            cache,
            i,
            entry,
            meta,
            EntryDiff {
                cur_vis,
                geo_ok,
                mat_ok,
                need_full_mat_check,
            },
            worlds,
            camera_frustum,
        );
    }
    VerifyOutcome::Synced {
        entries_unchanged,
        flags_dirty,
    }
}

/// Synchronizes [`MeshPrepCache`] against `scene`, `worlds`, and `visible_nodes` AND evaluates
/// SIMD `camera_frustum` visibility in `cache.in_camera[..n]` before scanning `scene.meshes()`, so
/// `scene.meshes()` is streamed sequentially at most once per frame and off-camera culled meshes
/// skip 47-field [`StandardMaterial`] equality checks unless their shadow-caster or cutout state
/// changed.
///
/// `carried` entries stay visible while no node changed (see
/// [`OpaqueReuse::carried_visibility`](crate::renderer::opaque_reuse::OpaqueReuse)).
pub(super) fn sync_and_cull_mesh_cache(
    cache: &mut MeshPrepCache,
    scene: &Scene,
    worlds: &[Mat4],
    visible_nodes: &[bool],
    (camera_frustum, carried): (&Frustum, Option<&[bool]>),
    invalidation: (u64, u32, u64, [u64; 3]),
) {
    let (formats_generation, samples, batch_eviction_gen, origin_bits) = invalidation;
    let meshes = scene.meshes();
    let n = meshes.len();
    if !cache.valid || cache.scene_id != scene.id() || cache.entries.len() != n {
        rebuild_and_cull_mesh_cache(
            cache,
            scene,
            worlds,
            visible_nodes,
            camera_frustum,
            invalidation,
        );
        return;
    }

    let textures_match = sync_cache_invalidation(
        cache,
        scene,
        formats_generation,
        samples,
        batch_eviction_gen,
    );

    // 1. Update visibility & world AABBs FIRST so camera frustum culling runs on current bounds.
    let placement_stamp = scene.graph().placement_stamp();
    let origin_changed = origin_bits != cache.render_origin_bits;
    let (vis_unchanged, xform_unchanged) =
        if !origin_changed && placement_stamp == cache.placement_stamp {
            (true, true)
        } else {
            cache.placement_stamp = placement_stamp;
            cache.render_origin_bits = origin_bits;
            (
                cache.sync_graph_visibility(visible_nodes),
                cache.sync_graph_transforms(worlds),
            )
        };
    if !cache.valid {
        rebuild_and_cull_mesh_cache(
            cache,
            scene,
            worlds,
            visible_nodes,
            camera_frustum,
            invalidation,
        );
        return;
    }

    // 2. Pure SIMD SoA frustum cull (~48 us for 50k AABBs).
    cull_cache_frustum(cache, n, camera_frustum);

    if vis_unchanged
        && xform_unchanged
        && let Some(carried) = carried
    {
        for (visible, &before) in cache.in_camera.iter_mut().zip(carried) {
            *visible |= before;
        }
    }

    // 3. Single sequential verification pass over `meshes`: full `StandardMaterial` equality only
    //    for camera-visible or cutout/state-changed entries. Entries that were not written to
    //    since the last pass are compared in full once, and from then on not at all.
    let entries_stamp = scene.meshes_stamp();
    if entries_stamp == cache.entries_stamp {
        cache.unchanged_this_view = vis_unchanged && xform_unchanged && textures_match;
        return;
    }
    let settle = entries_stamp == cache.compared_stamp;
    cache.entries_stamp = 0;
    cache.compared_stamp = entries_stamp;
    match verify_mesh_entries(cache, meshes, worlds, visible_nodes, camera_frustum, settle) {
        VerifyOutcome::Rebuild => rebuild_and_cull_mesh_cache(
            cache,
            scene,
            worlds,
            visible_nodes,
            camera_frustum,
            invalidation,
        ),
        VerifyOutcome::Synced {
            entries_unchanged,
            flags_dirty,
        } => {
            if flags_dirty {
                cache.rebuild_non_default_indices();
            }
            if settle {
                cache.entries_stamp = entries_stamp;
            }
            cache.unchanged_this_view =
                entries_unchanged && vis_unchanged && xform_unchanged && textures_match;
        }
    }
}
