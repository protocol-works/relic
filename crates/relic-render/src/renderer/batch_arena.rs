//! Dense slot-indexed [`GeoBatch`] arena ([`BatchArena`], [`BatchId`]) and per-view fast lookup
//! cache ([`BatchLookupCache`]), eliminating per-draw and per-stat [`GeoKey`] hash lookups on hot
//! render, shadow, bundle, and statistics paths.

use std::sync::Arc;

use relic_core::MeshData;

use super::{FastHashMap, GeoKey};
use crate::mesh::{InstanceData, InstancedMeshPass};

/// Dense 32-bit slot identifier for a [`GeoBatch`] inside [`BatchArena`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct BatchId(pub(crate) u32);

impl BatchId {
    #[inline]
    pub(crate) const fn index(self) -> usize {
        self.0 as usize
    }
}

/// One cached instanced geometry batch.
#[derive(Debug)]
pub(crate) struct GeoBatch {
    pub(crate) id: BatchId,
    pub(crate) key: GeoKey,
    pub(crate) pass: InstancedMeshPass,
    /// Geometry identity backing `pass`; prevents stale reuse across scenes that share a `NodeId`.
    pub(crate) geo_key: GeoKey,
    pub(super) mesh: Arc<MeshData>,
    pub(super) tri_count: u64,
    pub(super) instances: Vec<InstanceData>,
    /// Prefix of `instances` populated by camera-visible draws before offscreen shadow casters are
    /// appended; truncated back when all shadow-atlas tiles hit the static shadow cache.
    pub(super) camera_instance_len: usize,
    /// Bevel highlight applied to this batch (box batches only).
    pub(super) bevel: bool,
    /// Position of this batch in [`super::Renderer::batch_order`] during the current view
    /// (`usize::MAX` while untouched).
    pub(super) order: usize,
    /// Whether this batch binds [`super::Renderer::shared_lit_scene`] at `@group(0)` instead of
    /// its own uniform buffer.
    pub(super) uses_shared_scene_bg: bool,
    pub(super) last_used: u64,
    /// How many `instances` are the ones [`super::opaque_reuse`] recorded, when the current view
    /// starts with them.
    pub(super) carried_len: Option<usize>,
    /// `(buffer, content)` generations of `pass` that hold exactly the recorded instances.
    pub(super) resident: Option<(u64, u64)>,
    /// Bytes written to the instance buffer for the current view, until they are counted.
    pub(super) written_bytes: u64,
}

impl GeoBatch {
    pub(super) fn new(
        pass: InstancedMeshPass,
        geo_key: GeoKey,
        mesh: Arc<MeshData>,
        bevel: bool,
        last_used: u64,
    ) -> Self {
        let tri_count = (mesh.indices.len() / 3) as u64;
        Self {
            id: BatchId(0),
            key: geo_key,
            pass,
            geo_key,
            mesh,
            tri_count,
            instances: Vec::new(),
            camera_instance_len: 0,
            bevel,
            order: usize::MAX,
            uses_shared_scene_bg: false,
            last_used,
            carried_len: None,
            resident: None,
            written_bytes: 0,
        }
    }

    /// Generations that tell what the instance buffer holds, and in which buffer.
    #[inline]
    fn instance_generations(&self) -> (u64, u64) {
        (
            self.pass.buffer_generation(),
            self.pass.instance_content_generation(),
        )
    }

    /// Uploads `instances` for a batch drawn with the shared scene bindings. Recorded instances
    /// the buffer still holds are not even compared with it.
    pub(super) fn upload_instances(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
    ) {
        let recorded = self.carried_len == Some(self.instances.len());
        if recorded
            && self.resident == Some(self.instance_generations())
            && self.pass.count() as usize == self.instances.len()
        {
            return;
        }
        self.track_instance_writes(|batch| {
            batch
                .pass
                .upload_instances_only(device, uploader, &batch.instances);
        });
        if recorded {
            self.resident = Some(self.instance_generations());
        }
    }

    /// Runs `upload` and notes how much it wrote to the instance buffer.
    #[inline]
    pub(super) fn track_instance_writes(&mut self, upload: impl FnOnce(&mut Self)) {
        let before = self.pass.instance_bytes_written();
        upload(self);
        self.written_bytes += self.pass.instance_bytes_written() - before;
    }

    #[inline]
    pub(super) fn set_mesh(&mut self, mesh: Arc<MeshData>) {
        self.tri_count = (mesh.indices.len() / 3) as u64;
        self.mesh = mesh;
    }
}

/// Dense `O(1)` slot-indexed geometry batch arena paired with a [`GeoKey`] map.
///
/// Replacing a batch under an existing [`GeoKey`] reuses the same [`BatchId`] slot in place, so
/// `BatchId` handles remain stable across in-view morphed or instanced geometry updates and are
/// only recycled during end-of-frame eviction.
#[derive(Debug, Default)]
pub(crate) struct BatchArena {
    slots: Vec<Option<GeoBatch>>,
    free_slots: Vec<u32>,
    by_key: FastHashMap<GeoKey, BatchId>,
    eviction_generation: u64,
}

impl BatchArena {
    #[inline]
    pub(crate) const fn eviction_generation(&self) -> u64 {
        self.eviction_generation
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.by_key.len()
    }

    /// Stamps `last_used = frame` on an already-known [`BatchId`] slot and ensures it is assigned
    /// an order index in `batch_order` for the active view, avoiding any [`GeoKey`] hash lookup.
    #[inline]
    pub(super) fn touch_existing(
        &mut self,
        id: BatchId,
        batch_order: &mut Vec<BatchId>,
        frame: u64,
    ) -> Option<usize> {
        let batch = self.slots.get_mut(id.index())?.as_mut()?;
        batch.last_used = frame;
        if batch.order == usize::MAX {
            batch.order = batch_order.len();
            batch_order.push(id);
        }
        Some(batch.order)
    }

    #[inline]
    pub(crate) fn get_id(&self, id: BatchId) -> Option<&GeoBatch> {
        self.slots.get(id.index())?.as_ref()
    }

    #[inline]
    pub(crate) fn get_id_mut(&mut self, id: BatchId) -> Option<&mut GeoBatch> {
        self.slots.get_mut(id.index())?.as_mut()
    }

    #[inline]
    pub(crate) fn contains_key(&self, key: &GeoKey) -> bool {
        self.by_key.contains_key(key)
    }

    #[inline]
    pub(crate) fn get(&self, key: &GeoKey) -> Option<&GeoBatch> {
        let id = *self.by_key.get(key)?;
        self.get_id(id)
    }

    #[inline]
    pub(crate) fn get_mut(&mut self, key: &GeoKey) -> Option<&mut GeoBatch> {
        let id = *self.by_key.get(key)?;
        self.get_id_mut(id)
    }

    fn alloc_slot(&mut self, mut batch: GeoBatch) -> BatchId {
        if let Some(raw) = self.free_slots.pop() {
            let id = BatchId(raw);
            batch.id = id;
            self.slots[id.index()] = Some(batch);
            id
        } else {
            let id = BatchId(self.slots.len() as u32);
            batch.id = id;
            self.slots.push(Some(batch));
            id
        }
    }

    pub(crate) fn insert(&mut self, key: GeoKey, mut batch: GeoBatch) -> BatchId {
        batch.key = key;
        if let Some(&existing) = self.by_key.get(&key) {
            batch.id = existing;
            self.slots[existing.index()] = Some(batch);
            self.eviction_generation = self.eviction_generation.wrapping_add(1);
            existing
        } else {
            let id = self.alloc_slot(batch);
            self.by_key.insert(key, id);
            id
        }
    }

    pub(crate) fn get_or_insert_with(
        &mut self,
        key: GeoKey,
        make: impl FnOnce() -> GeoBatch,
    ) -> &mut GeoBatch {
        let id = match self.by_key.get(&key).copied() {
            Some(id) => id,
            None => {
                let mut batch = make();
                batch.key = key;
                let id = self.alloc_slot(batch);
                self.by_key.insert(key, id);
                id
            }
        };
        match self.slots[id.index()].as_mut() {
            Some(batch) => batch,
            None => unreachable!(),
        }
    }

    pub(crate) fn remove(&mut self, key: &GeoKey) -> Option<GeoBatch> {
        let id = self.by_key.remove(key)?;
        let removed = self.slots.get_mut(id.index())?.take();
        self.free_slots.push(id.0);
        self.eviction_generation = self.eviction_generation.wrapping_add(1);
        removed
    }

    pub(crate) fn retain(&mut self, mut keep: impl FnMut(&GeoKey, &mut GeoBatch) -> bool) {
        let slots = &mut self.slots;
        let free_slots = &mut self.free_slots;
        let mut dropped = false;
        self.by_key.retain(|key, &mut id| {
            let retain_entry = slots
                .get_mut(id.index())
                .and_then(Option::as_mut)
                .is_some_and(|b| keep(key, b));
            if !retain_entry {
                if let Some(slot) = slots.get_mut(id.index()) {
                    *slot = None;
                }
                free_slots.push(id.0);
                dropped = true;
            }
            retain_entry
        });
        if dropped {
            self.eviction_generation = self.eviction_generation.wrapping_add(1);
        }
    }

    #[cfg(test)]
    pub(crate) fn iter(&self) -> impl Iterator<Item = (&GeoKey, &GeoBatch)> {
        self.by_key
            .iter()
            .filter_map(|(k, &id)| Some((k, self.get_id(id)?)))
    }

    pub(crate) fn values_mut(&mut self) -> impl Iterator<Item = &mut GeoBatch> {
        self.slots.iter_mut().filter_map(Option::as_mut)
    }
}

/// 32-slot direct-mapped per-view lookup cache mapping [`GeoKey`] to `(BatchId, batch_order)`.
///
/// Built-in shapes (`Box`, `Sphere`, `Plane`, `Cylinder`, `Cone`, `Torus`, `Capsule`) hash to
/// disjoint primary slots so multi-shape scenes achieve a 100% hit rate without touching
/// [`BatchArena`]'s hash table.
pub(super) struct BatchLookupCache {
    entries: [Option<(GeoKey, BatchId, usize)>; 32],
}

impl Default for BatchLookupCache {
    #[inline]
    fn default() -> Self {
        Self {
            entries: [None; 32],
        }
    }
}

impl BatchLookupCache {
    #[inline]
    fn slot_of(key: &GeoKey) -> usize {
        let mix = |tag: u32, payload: u32| -> usize {
            let h = tag.wrapping_add(payload.wrapping_mul(0x9e37_79b9));
            ((h ^ (h >> 11)) as usize) & 31
        };
        match *key {
            GeoKey::Box => 0,
            GeoKey::Sphere => 1,
            GeoKey::Plane => 2,
            GeoKey::Cylinder {
                top,
                height,
                segments,
                ..
            } => 3 ^ (((top ^ height ^ segments).wrapping_mul(0x9e37_79b9) >> 27) as usize & 24),
            GeoKey::Cone {
                radius,
                height,
                segments,
                ..
            } => 4 ^ (((radius ^ height ^ segments).wrapping_mul(0x9e37_79b9) >> 27) as usize & 24),
            GeoKey::Torus {
                radius,
                tube,
                tubular,
                ..
            } => 5 ^ (((radius ^ tube ^ tubular).wrapping_mul(0x9e37_79b9) >> 27) as usize & 24),
            GeoKey::Capsule {
                radius,
                length,
                radial,
                ..
            } => 6 ^ (((radius ^ length ^ radial).wrapping_mul(0x9e37_79b9) >> 27) as usize & 24),
            GeoKey::Custom(ptr) => mix(7, (ptr >> 4) as u32),
            GeoKey::Morphed(s, n) => mix(11, (s as u32) ^ (n.index() as u32)),
            GeoKey::Probed(s, n) => mix(15, (s as u32) ^ (n.index() as u32)),
            GeoKey::Instanced(s, n) => mix(19, (s as u32) ^ (n.index() as u32)),
            GeoKey::InstancedLod(s, n, t) => mix(23, (s as u32) ^ (n.index() as u32) ^ t),
            GeoKey::Batched(s, n, g) => mix(27, (s as u32) ^ (n.index() as u32) ^ g),
        }
    }

    #[inline]
    pub(super) fn get(&self, key: &GeoKey) -> Option<(BatchId, usize)> {
        let slot = Self::slot_of(key);
        match self.entries[slot] {
            Some((cached_key, id, order)) if cached_key == *key => Some((id, order)),
            _ => None,
        }
    }

    #[inline]
    pub(super) fn insert(&mut self, key: GeoKey, id: BatchId, order: usize) {
        let slot = Self::slot_of(&key);
        self.entries[slot] = Some((key, id, order));
    }

    #[inline]
    pub(super) fn invalidate(&mut self, key: &GeoKey) {
        let slot = Self::slot_of(key);
        if self.entries[slot].is_some_and(|(k, _, _)| k == *key) {
            self.entries[slot] = None;
        }
    }
}
