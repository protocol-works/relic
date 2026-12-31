//! Drawing of [`relic_core::InstancedMesh`] and [`relic_core::BatchedMesh`] nodes.
//!
//! An instanced node owns one batch, a batched node one per geometry. A batch's instance buffer
//! is retained on the GPU in the slot order of the [`relic_core::InstanceBvh`] of its
//! instances. A frame uploads only the chunks written since the last one, then walks the
//! hierarchy against the camera and each shadow frustum to draw the slot ranges in view.
//!
//! The node's world matrix and its material are baked into every instance, so a frame in which
//! either changed, like one after the index was rebuilt, writes every instance of the batch
//! again ([`plan_sync`]). An index is rebuilt after enough instances moved, after the count
//! changed, and (for a batched node) after an instance joined or left the geometry. Any other
//! frame visits chunks, not instances.

use std::ops::Range;
use std::sync::Arc;

use glam::{Mat4, Quat, Vec3, Vec4};
use relic_core::{
    Aabb, BatchPart, Camera, Frustum, Geometry, InstanceBvh, InstancedMesh, NodeId, Scene,
    StandardMaterial, bounding_sphere_of_aabb, transform_aabb,
};

use super::batch_arena::{BatchArena, BatchId};
use super::opaque::{GpuIndirectKind, classify_opaque_tbdr_tier, coarse_opaque_depth_bucket};
use super::shadow_cache::DeterministicHasher;
use super::{
    Bounds, FastHashMap, GeoBatch, GeoKey, MatTexId, MeshDraw, Renderer, ShadowBatchDraw,
    SortedItem, SortedKind, TransmissiveItem, TransmissiveKind, base_mesh, base_scale,
    draw::is_node_outlined, is_solid_blended, is_solid_opaque, mesh_pipeline_key,
    mesh_shading_profile, pipeline_bucket, pipeline_key::quantized_front_to_back_depth,
};
use crate::mesh::instance_ext::volume_scale;
use crate::mesh::{InstanceData, InstancedMeshPass};
use crate::shadow::MAX_SHADOW_MAPS;

/// What a retained instance buffer was last written from.
#[derive(Debug)]
pub(super) struct InstancedState {
    pub(super) index_id: u64,
    pub(super) version: u64,
    pub(super) geometry: GeoKey,
    pub(super) world: Mat4,
    pub(super) material: StandardMaterial,
    pub(super) receive_shadow: bool,
    /// World-space bounds of the instances: the union of the chunk bounds, which stays tight
    /// under a rotated node where the bounds of the whole mesh would not.
    pub(super) world_aabb: Option<Aabb>,
}

/// Upload state of every retained batch, with scratch buffers reused across batches and frames.
#[derive(Debug, Default)]
pub(super) struct InstancedCache {
    pub(super) states: FastHashMap<GeoKey, InstancedState>,
    scratch: Vec<InstanceData>,
    pub(super) ranges: Vec<Range<u32>>,
    culled_ranges: Vec<Range<u32>>,
    /// Shadow casters of the frame being prepared.
    pub(super) casters: Vec<InstancedCaster>,
    /// Persistent per-tier instance buckets reused across multi-LOD `InstancedMesh` nodes.
    pub(super) lod_buckets: Vec<Vec<InstanceData>>,
    /// How far away every translucent instance in those is, squared, and its place in them.
    pub(super) lod_depths: Vec<Vec<(f32, u32)>>,
    /// The bucket that is being put in order.
    pub(super) lod_sorted: Vec<InstanceData>,
    /// Persistent per-tier `base_scale` cache reused across multi-LOD `InstancedMesh` nodes.
    pub(super) lod_tier_scales: Vec<Vec3>,
    /// Last authored geometry key uploaded for each [`GeoKey::InstancedLod`] batch.
    pub(super) lod_geo_keys: FastHashMap<GeoKey, GeoKey>,
}

impl InstancedCache {
    /// Drops cached upload state for retained batches evicted by [`Renderer::evict_stale`].
    pub(super) fn evict_stale(&mut self, live_batches: &BatchArena) {
        self.states.retain(|key, _| live_batches.contains_key(key));
        self.lod_geo_keys
            .retain(|key, _| live_batches.contains_key(key));
    }
    /// Hashes the retained GPU instance state of `key` for deterministic shadow-tile caching
    /// in `O(1)` without scanning per-instance matrices.
    pub(super) fn hash_retained_shadow(&self, key: GeoKey, h: &mut DeterministicHasher) {
        use std::hash::Hash;
        if let Some(state) = self.states.get(&key) {
            h.mix_u64(1);
            h.mix_u64(state.index_id);
            h.mix_u64(state.version);
            state.geometry.hash(h);
            h.write_mat4(state.world);
            h.write_bool(state.material.double_sided);
            h.write_f32_norm(state.material.opacity);
            h.write_f32_norm(state.material.alpha_cutoff);
            h.write_f32_slice(&state.material.uv_scale);
            h.write_f32_slice(&state.material.uv_offset);
        } else {
            h.mix_u64(0);
        }
    }
}

/// What a frame writes to a retained instance buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Sync {
    /// The buffer already holds this frame's instances.
    Nothing,
    /// Only the chunks stamped after the version the buffer was written from.
    StaleChunks,
    /// Every instance.
    Everything,
}

/// Decides what to write from the state the buffer was `previous`ly written from, the
/// `current` one, and whether the buffer was `reallocated` (which loses its contents).
///
/// The buffer is laid out in the slot order of one spatial index and holds instances composed
/// with the node's world matrix, material and shadow flag, so a change to any of those leaves
/// no slot valid.
pub(super) fn plan_sync(
    previous: Option<&InstancedState>,
    current: &InstancedState,
    reallocated: bool,
) -> Sync {
    match previous {
        Some(p)
            if !reallocated
                && p.index_id == current.index_id
                && p.geometry == current.geometry
                && p.world == current.world
                && p.material == current.material
                && p.receive_shadow == current.receive_shadow =>
        {
            if p.version == current.version {
                Sync::Nothing
            } else {
                Sync::StaleChunks
            }
        }
        _ => Sync::Everything,
    }
}

/// What one retained batch is written from: a geometry and the instances that draw it.
#[derive(Clone, Copy)]
pub(super) struct Instances<'a> {
    pub(super) geometry: &'a Geometry,
    pub(super) matrices: &'a [Mat4],
    pub(super) colors: Option<&'a [[f32; 3]]>,
    pub(super) version: u64,
    pub(super) index: &'a InstanceBvh,
}

impl Instances<'_> {
    pub(super) fn count(&self) -> usize {
        self.matrices.len()
    }
}

impl<'a> From<&'a InstancedMesh> for Instances<'a> {
    fn from(mesh: &'a InstancedMesh) -> Self {
        Self {
            geometry: mesh.geometry(),
            matrices: mesh.matrices(),
            colors: mesh.colors(),
            version: mesh.version(),
            index: mesh.spatial_index(),
        }
    }
}

impl<'a> From<BatchPart<'a>> for Instances<'a> {
    fn from(part: BatchPart<'a>) -> Self {
        Self {
            geometry: part.geometry(),
            matrices: part.matrices(),
            colors: part.colors(),
            version: part.version(),
            index: part.spatial_index(),
        }
    }
}

/// Instances retained in one batch: an [`InstancedMesh`], or the instances of one geometry of
/// a [`relic_core::BatchedMesh`] under the material and flags of the batch.
pub(super) struct Part<'a> {
    pub(super) key: GeoKey,
    pub(super) node: NodeId,
    pub(super) instances: Instances<'a>,
    pub(super) instanced_lod: Option<&'a InstancedMesh>,
    pub(super) material: &'a StandardMaterial,
    pub(super) cast_shadow: bool,
    pub(super) receive_shadow: bool,
    pub(super) frustum_culled: bool,
    reflect_in_mirrors: bool,
    pub(super) render_order: i32,
}

/// The parts of every instanced and batched node of `scene`.
fn parts(scene: &Scene) -> impl Iterator<Item = Part<'_>> {
    let scene_id = scene.id();
    let instanced = scene.instanced_meshes().iter().map(move |entry| Part {
        key: GeoKey::Instanced(scene_id, entry.node),
        node: entry.node,
        instances: Instances::from(&entry.mesh),
        instanced_lod: (!entry.mesh.lod_levels().is_empty()).then_some(&entry.mesh),
        material: &entry.mesh.material,
        cast_shadow: entry.mesh.cast_shadow,
        receive_shadow: entry.mesh.receive_shadow,
        frustum_culled: entry.mesh.frustum_culled,
        reflect_in_mirrors: entry.mesh.reflect_in_mirrors,
        render_order: entry.mesh.render_order,
    });
    let batched = scene.batched_meshes().iter().flat_map(move |entry| {
        let batch = &entry.mesh;
        (0..batch.geometry_count() as u32).filter_map(move |geometry| {
            Some(Part {
                key: GeoKey::Batched(scene_id, entry.node, geometry),
                node: entry.node,
                instances: batch.part(geometry)?.into(),
                instanced_lod: None,
                material: &batch.material,
                cast_shadow: batch.cast_shadow,
                receive_shadow: batch.receive_shadow,
                frustum_culled: batch.frustum_culled,
                reflect_in_mirrors: batch.reflect_in_mirrors,
                render_order: 0,
            })
        })
    });
    instanced.chain(batched)
}

/// The instances behind a retained batch key, and whether they are culled.
pub(super) fn instances_of(scene: &Scene, key: GeoKey) -> Option<(Instances<'_>, bool)> {
    match key {
        GeoKey::Instanced(_, node) => {
            let mesh = scene.instanced_mesh(node)?;
            Some((mesh.into(), mesh.frustum_culled))
        }
        GeoKey::Batched(_, node, geometry) => {
            let batch = scene.batched_mesh(node)?;
            Some((batch.part(geometry)?.into(), batch.frustum_culled))
        }
        _ => None,
    }
}

/// An opaque retained batch that casts shadows this frame.
#[derive(Debug)]
pub(super) struct InstancedCaster {
    pub(super) node: NodeId,
    pub(super) batch_id: BatchId,
    pub(super) key: GeoKey,
    pub(super) cutout: Option<(MatTexId, bool)>,
}

impl InstancedCaster {
    pub(super) fn new(
        node: NodeId,
        batch_id: BatchId,
        key: GeoKey,
        cutout: Option<(MatTexId, bool)>,
    ) -> Self {
        Self {
            node,
            batch_id,
            key,
            cutout,
        }
    }
}

/// Turns local instance matrices into the GPU instances of one mesh.
struct Composer<'a> {
    template: InstanceData,
    material: &'a StandardMaterial,
    world: Mat4,
    geom_scale: Vec3,
    matrices: &'a [Mat4],
    colors: Option<&'a [[f32; 3]]>,
}

#[inline]
fn decompose_fast(m: Mat4) -> (Vec3, Quat, Vec3) {
    if m.x_axis.y == 0.0
        && m.x_axis.z == 0.0
        && m.x_axis.w == 0.0
        && m.y_axis.x == 0.0
        && m.y_axis.z == 0.0
        && m.y_axis.w == 0.0
        && m.z_axis.x == 0.0
        && m.z_axis.y == 0.0
        && m.z_axis.w == 0.0
        && m.x_axis.x > 0.0
        && m.y_axis.y > 0.0
        && m.z_axis.z > 0.0
        && m.w_axis.w.to_bits() == 1.0_f32.to_bits()
    {
        return (
            Vec3::new(m.x_axis.x, m.y_axis.y, m.z_axis.z),
            Quat::IDENTITY,
            m.w_axis.truncate(),
        );
    }
    m.to_scale_rotation_translation()
}

impl Composer<'_> {
    #[inline]
    fn compose_one(
        &self,
        index: u32,
        world_is_identity: bool,
        world_is_translation: bool,
        world_pos: Vec3,
        has_thickness: bool,
    ) -> InstanceData {
        let i = index as usize;
        let local = self.matrices.get(i).copied().unwrap_or(Mat4::IDENTITY);
        let (scale, rotation, mut position) = if world_is_identity || world_is_translation {
            decompose_fast(local)
        } else {
            decompose_fast(self.world * local)
        };
        if world_is_translation {
            position += world_pos;
        }
        // A collapsed instance (zero scale is the usual way to hide one) has no rotation.
        let rotation = if rotation.is_finite() {
            rotation
        } else {
            Quat::IDENTITY
        };
        let scale = if scale.is_finite() { scale } else { Vec3::ZERO };
        let mut instance = self.template;
        instance.pos_emissive[..3].copy_from_slice(&position.to_array());
        instance.scale_fog[..3].copy_from_slice(&(scale * self.geom_scale).to_array());
        instance.rotation = rotation.to_array();
        if let Some(colors) = self.colors
            && let Some(&tint) = colors.get(i)
        {
            instance.color_metallic[0] = self.material.color[0] * tint[0];
            instance.color_metallic[1] = self.material.color[1] * tint[1];
            instance.color_metallic[2] = self.material.color[2] * tint[2];
        }
        if has_thickness {
            instance.set_volume_thickness(self.material.thickness * volume_scale(scale));
        }
        instance
    }

    /// Fills `out` with the instances of `slots`, in slot order.
    fn fill(&self, index: &InstanceBvh, slots: Range<u32>, out: &mut Vec<InstanceData>) {
        out.clear();
        let slice = &index.order()[slots.start as usize..slots.end as usize];
        out.reserve(slice.len());
        let world_is_identity = self.world == Mat4::IDENTITY;
        let world_is_translation = !world_is_identity
            && self.world.x_axis == Vec4::X
            && self.world.y_axis == Vec4::Y
            && self.world.z_axis == Vec4::Z
            && self.world.w_axis.w.to_bits() == 1.0_f32.to_bits();
        let world_pos = self.world.w_axis.truncate();
        let has_thickness = self.material.thickness > 0.0;
        out.extend(slice.iter().map(|&inst| {
            self.compose_one(
                inst,
                world_is_identity,
                world_is_translation,
                world_pos,
                has_thickness,
            )
        }));
    }
}

/// Minimum contiguous run of culled instance slots required before splitting a visible draw
/// range into two draw calls (leading and trailing culled slots are always trimmed for free).
const MIN_CULLED_GAP: u32 = 8;

/// Refines BVH-visible slot `ranges` on the main camera view by testing each instance's
/// world-space bounding sphere against `frustum` in L1-resident SoA tiles via
/// [`Frustum::intersects_spheres_batch`], trimming leading/trailing culled slots and splitting
/// across runs of at least [`MIN_CULLED_GAP`] culled slots.
fn cull_instance_ranges_by_sphere(
    frustum: &Frustum,
    world: Mat4,
    mesh: Instances<'_>,
    local_aabb: Aabb,
    ranges: &[Range<u32>],
    out: &mut Vec<Range<u32>>,
) {
    const TILE: usize = 64;
    out.clear();
    let (local_center, local_radius) = bounding_sphere_of_aabb(local_aabb);
    let is_identity = world == Mat4::IDENTITY;
    let center_is_zero = local_center == Vec3::ZERO;
    let order = mesh.index.order();
    let matrices = mesh.matrices;
    let order_len = order.len() as u32;
    let radius_v = Vec4::splat(local_radius);

    let mut cx_tile = [0.0_f32; TILE];
    let mut cy_tile = [0.0_f32; TILE];
    let mut cz_tile = [0.0_f32; TILE];
    let mut r_tile = [0.0_f32; TILE];
    let mut vis_tile = [false; TILE];

    for range in ranges {
        let end = range.end.min(order_len);
        let mut open_start: Option<u32> = None;
        let mut last_visible = range.start;
        let mut tile_start = range.start;

        while tile_start < end {
            let tile_len = ((end - tile_start) as usize).min(TILE);
            let mut k = 0;

            while k + 4 <= tile_len {
                let mut sx = [0.0_f32; 4];
                let mut sy = [0.0_f32; 4];
                let mut sz = [0.0_f32; 4];
                for lane in 0..4 {
                    let slot = tile_start as usize + k + lane;
                    let inst_idx = order[slot];
                    let local = matrices
                        .get(inst_idx as usize)
                        .copied()
                        .unwrap_or(Mat4::IDENTITY);
                    let m = if is_identity { local } else { world * local };
                    let c = if center_is_zero {
                        m.w_axis.truncate()
                    } else {
                        m.transform_point3(local_center)
                    };
                    cx_tile[k + lane] = c.x;
                    cy_tile[k + lane] = c.y;
                    cz_tile[k + lane] = c.z;
                    sx[lane] = m.x_axis.truncate().length_squared();
                    sy[lane] = m.y_axis.truncate().length_squared();
                    sz[lane] = m.z_axis.truncate().length_squared();
                }
                let max_scale = Vec4::from_array(sx)
                    .max(Vec4::from_array(sy))
                    .max(Vec4::from_array(sz))
                    .sqrt();
                let positive = max_scale.cmpgt(Vec4::ZERO);
                let radii = (max_scale * radius_v).to_array();
                let pos_mask = positive.bitmask();
                for lane in 0..4 {
                    if ((pos_mask >> lane) & 1) != 0 {
                        r_tile[k + lane] = radii[lane];
                    } else {
                        // Zero/non-finite scale hides the instance; NaN center ensures culling.
                        cx_tile[k + lane] = f32::NAN;
                        r_tile[k + lane] = 0.0;
                    }
                }
                k += 4;
            }

            while k < tile_len {
                let slot = tile_start as usize + k;
                let inst_idx = order[slot];
                let local = matrices
                    .get(inst_idx as usize)
                    .copied()
                    .unwrap_or(Mat4::IDENTITY);
                let m = if is_identity { local } else { world * local };
                let sx = m.x_axis.truncate().length_squared();
                let sy = m.y_axis.truncate().length_squared();
                let sz = m.z_axis.truncate().length_squared();
                let max_scale = sx.max(sy).max(sz).sqrt();
                if max_scale > 0.0 {
                    let c = if center_is_zero {
                        m.w_axis.truncate()
                    } else {
                        m.transform_point3(local_center)
                    };
                    cx_tile[k] = c.x;
                    cy_tile[k] = c.y;
                    cz_tile[k] = c.z;
                    r_tile[k] = local_radius * max_scale;
                } else {
                    cx_tile[k] = f32::NAN;
                    cy_tile[k] = 0.0;
                    cz_tile[k] = 0.0;
                    r_tile[k] = 0.0;
                }
                k += 1;
            }

            frustum.intersects_spheres_batch(
                &cx_tile[..tile_len],
                &cy_tile[..tile_len],
                &cz_tile[..tile_len],
                &r_tile[..tile_len],
                &mut vis_tile[..tile_len],
            );

            for (offset, &visible) in vis_tile[..tile_len].iter().enumerate() {
                let slot = tile_start + offset as u32;
                if visible {
                    if open_start.is_none() {
                        open_start = Some(slot);
                    }
                    last_visible = slot;
                } else if let Some(start) = open_start
                    && slot - last_visible >= MIN_CULLED_GAP
                {
                    out.push(start..last_visible + 1);
                    open_start = None;
                }
            }

            tile_start += tile_len as u32;
        }

        if let Some(start) = open_start {
            out.push(start..last_visible + 1);
        }
    }
}

impl Renderer {
    /// Brings the retained instance buffer of every visible [`relic_core::InstancedMesh`] and
    /// [`relic_core::BatchedMesh`] geometry up to date and queues the slot ranges `camera`
    /// sees: opaque ones straight into the opaque phase, translucent and refractive ones into
    /// `sorted` and `transmissive`.
    ///
    /// Batches that cast shadows are kept for [`Self::assign_instanced_shadow_draws`], their
    /// bounds added to `caster_bounds`, or to `plane_bounds` for a plane, like any other mesh.
    pub(super) fn collect_instanced(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        (scene, worlds, camera, camera_frustum): (&Scene, &[Mat4], &Camera, &Frustum),
        use_gpu_cull: bool,
        (caster_bounds, plane_bounds): (&mut Bounds, &mut Bounds),
        (sorted, transmissive): (&mut Vec<SortedItem>, &mut Vec<TransmissiveItem>),
    ) {
        let batches = &self.batches;
        self.instanced
            .states
            .retain(|key, _| batches.contains_key(key));
        self.instanced
            .lod_geo_keys
            .retain(|key, _| batches.contains_key(key));
        let mut casters = std::mem::take(&mut self.instanced.casters);
        casters.clear();
        let frame = self.frame;
        let frustum = *camera_frustum;
        let forward = camera.forward();
        let visible_nodes = scene.graph().world_visibility_slice();
        let has_outlines = !scene.outlined_nodes().is_empty();
        let mut ranges = std::mem::take(&mut self.instanced.ranges);
        let mut culled_ranges = std::mem::take(&mut self.instanced.culled_ranges);

        let mirror_pass = self.offscreen.is_mirror_pass();
        let max_draw_distance = self.offscreen.max_draw_distance();
        let main_view = self.offscreen.pass.is_none();
        for part in parts(scene) {
            if mirror_pass && !part.reflect_in_mirrors {
                continue;
            }
            let mesh = part.instances;
            let count = mesh.count();
            let (key, material) = (part.key, part.material);
            if count == 0
                || material.wireframe
                || !visible_nodes
                    .get(part.node.index())
                    .copied()
                    .unwrap_or(false)
                || (part.instanced_lod.is_none() && mesh.geometry.is_empty())
            {
                continue;
            }
            let world = worlds
                .get(part.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            if main_view
                && self.try_collect_bindless_instanced_part(
                    (device, queue),
                    scene,
                    &part,
                    world,
                    has_outlines,
                    &mut casters,
                    (caster_bounds, plane_bounds),
                )
            {
                continue;
            }
            if let Some(lod_mesh) = part.instanced_lod {
                self.collect_instanced_lod(
                    (device, queue),
                    (scene, camera, &frustum),
                    &part,
                    lod_mesh,
                    world,
                    main_view,
                    &mut ranges,
                    &mut casters,
                    (caster_bounds, plane_bounds),
                    (sorted, transmissive),
                );
                continue;
            }
            let tex = self.resolve_material_textures(device, queue, scene, material, frame);
            let pipeline = mesh_pipeline_key(material);
            let profile = mesh_shading_profile(material, pipeline, tex);
            let pipe_bucket = pipeline_bucket(pipeline, profile, self.formats.samples);
            let opaque = !material.is_transparent() && !material.is_transmissive();
            let solid =
                is_solid_opaque(material, pipeline, 0.0) || is_solid_blended(material, pipeline);
            let part_gpu_cull = use_gpu_cull && opaque;
            #[cfg(feature = "compute")]
            let (batch_id, world_aabb) = if part_gpu_cull {
                self.sync_instanced_gpu(device, queue, &part, world, solid && opaque, frame)
            } else {
                self.sync_instanced(device, queue, &part, world, frame)
            };
            #[cfg(not(feature = "compute"))]
            let (batch_id, world_aabb) = {
                let _ = part_gpu_cull;
                self.sync_instanced(device, queue, &part, world, frame)
            };

            if !super::offscreen::within_draw_distance(
                camera.eye,
                world_aabb,
                world.w_axis.truncate(),
                max_draw_distance,
            ) {
                self.stats.culled_meshes += 1;
                continue;
            }

            let index = mesh.index;

            ranges.clear();
            if part.frustum_culled {
                let batch_in_frustum = !main_view
                    || world_aabb.is_none_or(|aabb| {
                        let (center, radius) = bounding_sphere_of_aabb(aabb);
                        frustum.intersects_sphere(center, radius)
                    });
                if batch_in_frustum {
                    index.visible_slots(&frustum, world, &mut ranges);
                    if main_view
                        && !part_gpu_cull
                        && !ranges.is_empty()
                        && let Some(local_aabb) = mesh.geometry.local_aabb()
                    {
                        cull_instance_ranges_by_sphere(
                            &frustum,
                            world,
                            mesh,
                            local_aabb,
                            &ranges,
                            &mut culled_ranges,
                        );
                        std::mem::swap(&mut ranges, &mut culled_ranges);
                    }
                }
            } else {
                ranges.push(0..count as u32);
            }
            let visible: u32 = ranges.iter().map(|r| r.len() as u32).sum();
            self.stats.instances += visible;
            self.stats.culled_meshes += count as u32 - visible;
            if visible > 0 && self.textures.streaming().enabled && tex != MatTexId::NONE {
                let fp = match (
                    world_aabb.filter(|_| part.frustum_culled),
                    mesh.geometry.local_aabb(),
                ) {
                    (Some(cluster_aabb), Some(local_aabb)) => {
                        let (_, local_r) = bounding_sphere_of_aabb(local_aabb);
                        let world_scale = world
                            .x_axis
                            .truncate()
                            .length_squared()
                            .max(world.y_axis.truncate().length_squared())
                            .max(world.z_axis.truncate().length_squared())
                            .sqrt()
                            .max(1.0);
                        relic_core::projected_aabb_instance_footprint_px(
                            camera,
                            cluster_aabb,
                            local_r * world_scale,
                            self.effective_viewport_height_px(),
                        )
                    }
                    _ => f32::INFINITY,
                };
                self.record_mat_tex_demand(tex, fp, frame);
            }

            if main_view && opaque && visible > 0 && self.motion.is_enabled() {
                self.motion.record_instanced_part(
                    scene.id(),
                    key,
                    index,
                    mesh.matrices,
                    mesh.version,
                    world,
                    base_scale(mesh.geometry),
                    &ranges,
                );
            }

            if opaque && part.cast_shadow {
                match world_aabb {
                    Some(aabb) if matches!(mesh.geometry, Geometry::Plane(_)) => {
                        plane_bounds.add_aabb(aabb);
                    }
                    Some(aabb) => caster_bounds.add_aabb(aabb),
                    None => {}
                }
                casters.push(InstancedCaster {
                    node: part.node,
                    batch_id,
                    key,
                    cutout: material
                        .is_alpha_masked()
                        .then_some((tex, material.double_sided)),
                });
            }

            let outlined = has_outlines && is_node_outlined(scene, part.node);
            let center = world_aabb.map_or_else(|| world.w_axis.truncate(), |b| b.center());
            let depth = (center - camera.eye).dot(forward);
            let depth_bucket = quantized_front_to_back_depth(depth);
            let coarse_depth_bucket = coarse_opaque_depth_bucket(depth_bucket);
            let tbdr_tier = classify_opaque_tbdr_tier(solid, pipeline, self.formats.samples);
            let draw_bounds = if part.frustum_culled {
                world_aabb
            } else {
                None
            };
            #[cfg(feature = "compute")]
            if part_gpu_cull {
                if outlined {
                    for range in &ranges {
                        self.outline_mesh_draws.push((batch_id, range.clone()));
                    }
                }
                if visible > 0 {
                    if let Some(culler) = self.gpu_cull.culler.as_mut() {
                        culler.mark_camera_drawn(key, solid && opaque);
                    }
                    let draw = MeshDraw {
                        batch_id,
                        key,
                        range: 0..visible,
                        pipeline,
                        profile,
                        pipeline_bucket: pipe_bucket,
                        tex,
                        tbdr_tier,
                        coarse_depth_bucket,
                        depth_bucket,
                        solid,
                        world_aabb: draw_bounds,
                        gpu_indirect: GpuIndirectKind::RetainedCompacted,
                        bindless_collapsed: false,
                    };
                    if material.is_transmissive() {
                        transmissive.push(TransmissiveItem {
                            depth,
                            order: transmissive.len(),
                            needs_mips: super::water::material_needs_transmission_mips(material),
                            kind: TransmissiveKind::Batch(draw),
                        });
                    } else if material.is_transparent() {
                        sorted.push(SortedItem {
                            rank: part.render_order,
                            depth,
                            order: sorted.len(),
                            kind: SortedKind::Batch(draw),
                        });
                    } else {
                        Self::push_mesh_draw(&mut self.opaque_draws, draw);
                    }
                }
                continue;
            }
            for range in &ranges {
                if outlined {
                    self.outline_mesh_draws.push((batch_id, range.clone()));
                }
                let draw = MeshDraw {
                    batch_id,
                    key,
                    range: range.clone(),
                    pipeline,
                    profile,
                    pipeline_bucket: pipe_bucket,
                    tex,
                    tbdr_tier,
                    coarse_depth_bucket,
                    depth_bucket,
                    solid,
                    world_aabb: draw_bounds,
                    gpu_indirect: GpuIndirectKind::Direct,
                    bindless_collapsed: false,
                };
                if material.is_transmissive() {
                    transmissive.push(TransmissiveItem {
                        depth,
                        order: transmissive.len(),
                        needs_mips: super::water::material_needs_transmission_mips(material),
                        kind: TransmissiveKind::Batch(draw),
                    });
                } else if material.is_transparent() {
                    sorted.push(SortedItem {
                        rank: part.render_order,
                        depth,
                        order: sorted.len(),
                        kind: SortedKind::Batch(draw),
                    });
                } else {
                    Self::push_mesh_draw(&mut self.opaque_draws, draw);
                }
            }
        }
        self.instanced.ranges = ranges;
        self.instanced.culled_ranges = culled_ranges;
        self.instanced.casters = casters;
    }

    /// Uploads what changed in `part` since its instance buffer was last written: nothing,
    /// the chunks holding rewritten instances, or (after a new spatial index, material, node
    /// transform or buffer) every instance. Returns the world-space bounds of the instances.
    pub(super) fn sync_instanced(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        part: &Part<'_>,
        world: Mat4,
        frame: u64,
    ) -> (BatchId, Option<Aabb>) {
        let mesh = part.instances;
        let geometry = mesh.geometry;
        let geo = GeoKey::of(geometry);
        let key = part.key;
        let index = mesh.index;
        let count = mesh.count();
        let previous = self.instanced.states.get(&key);
        if previous.is_some_and(|s| s.geometry != geo)
            || self.batches.get(&key).is_some_and(|b| b.geo_key != geo)
        {
            self.batches.remove(&key);
        }

        let mesh_shared = &self.mesh_shared;
        let batch = self.batches.get_or_insert_with(key, || {
            let base = base_mesh(geometry);
            GeoBatch::new(
                InstancedMeshPass::with_shared(device, Arc::clone(mesh_shared), &base, count),
                geo,
                base,
                geo == GeoKey::Box,
                frame,
            )
        });
        let batch_id = batch.id;
        batch.last_used = frame;
        if batch.order == usize::MAX {
            batch.order = self.batch_order.len();
            self.batch_order.push(batch_id);
        }
        let reallocated = batch.pass.retain_instances(device, count);

        let current = InstancedState {
            index_id: index.id(),
            version: mesh.version,
            geometry: geo,
            world,
            material: *part.material,
            receive_shadow: part.receive_shadow,
            world_aabb: None,
        };
        let plan = plan_sync(previous, &current, reallocated);
        let written_from = previous.map_or(0, |state| state.version);
        if plan == Sync::Nothing {
            return (batch_id, previous.and_then(|state| state.world_aabb));
        }
        if previous.is_some() {
            // Moved, edited or restyled instances, which carry no motion vectors.
            self.motion.note_change();
        }

        let composer = Composer {
            template: InstanceData::for_material(
                part.material,
                part.receive_shadow,
                Vec3::ZERO,
                (Vec3::ONE, Vec3::ONE),
                Quat::IDENTITY,
            ),
            material: part.material,
            world,
            geom_scale: base_scale(geometry),
            matrices: mesh.matrices,
            colors: mesh.colors,
        };
        let scratch = &mut self.instanced.scratch;
        match plan {
            Sync::Everything => {
                composer.fill(index, 0..count as u32, scratch);
                batch.pass.write_instances(queue, 0, scratch);
                self.stats.uploaded_instances += scratch.len() as u32;
            }
            Sync::Nothing => {}
            Sync::StaleChunks => {
                // Neighbouring stale chunks go up in one write.
                let stale = |chunk: usize| index.chunk_version(chunk) > written_from;
                let mut chunk = 0;
                while chunk < index.chunk_count() {
                    if !stale(chunk) {
                        chunk += 1;
                        continue;
                    }
                    let first = chunk;
                    while chunk < index.chunk_count() && stale(chunk) {
                        chunk += 1;
                    }
                    let slots = index.chunk_slots(first).start..index.chunk_slots(chunk - 1).end;
                    composer.fill(index, slots.clone(), scratch);
                    batch
                        .pass
                        .write_instances(queue, slots.start as usize, scratch);
                    self.stats.uploaded_instances += scratch.len() as u32;
                }
            }
        }
        let world_aabb = (0..index.chunk_count())
            .filter_map(|chunk| index.chunk_aabb(chunk))
            .map(|aabb| transform_aabb(aabb, world))
            .reduce(|a, b| Aabb::new(a.min.min(b.min), a.max.max(b.max)));
        self.instanced.states.insert(
            key,
            InstancedState {
                world_aabb,
                ..current
            },
        );
        (batch_id, world_aabb)
    }

    /// Queues, for every shadow slot, the slot ranges of each retained caster that the slot's
    /// frustum sees.
    pub(super) fn assign_instanced_shadow_draws(
        &mut self,
        scene: &Scene,
        worlds: &[Mat4],
        shadow_frustums: &[Frustum; MAX_SHADOW_MAPS],
    ) {
        if self.shadow_count == 0 || self.instanced.casters.is_empty() {
            return;
        }
        let casters = std::mem::take(&mut self.instanced.casters);
        let mut ranges = std::mem::take(&mut self.instanced.ranges);
        for caster in &casters {
            let Some((mesh, frustum_culled)) = instances_of(scene, caster.key) else {
                continue;
            };
            let world = worlds
                .get(caster.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let index = mesh.index;
            for (slot, frustum) in shadow_frustums.iter().enumerate().take(self.shadow_count) {
                ranges.clear();
                if frustum_culled {
                    index.visible_slots(frustum, world, &mut ranges);
                } else {
                    ranges.push(0..mesh.count() as u32);
                }
                self.shadow_draws[slot].extend(ranges.iter().map(|range| ShadowBatchDraw {
                    batch_id: caster.batch_id,
                    range: range.clone(),
                    cutout: caster.cutout,
                }));
            }
        }
        self.instanced.ranges = ranges;
        self.instanced.casters = casters;
    }

    /// Computes an `O(casters)` deterministic signature over active retained [`InstancedMesh`] and
    /// [`relic_core::BatchedMesh`] shadow casters for fast per-view shadow-cache memoization.
    pub(super) fn instanced_shadow_casters_signature(&self, scene: &Scene) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = DeterministicHasher::default();
        h.mix_u64(self.instanced.casters.len() as u64);
        for caster in &self.instanced.casters {
            h.mix_u64(caster.node.index() as u64);
            h.mix_u64(u64::from(caster.node.generation()));
            h.mix_u64(u64::from(caster.batch_id.0));
            caster.key.hash(&mut h);
            let frustum_culled = instances_of(scene, caster.key).is_some_and(|(_, fc)| fc);
            h.write_bool(frustum_culled);
            match caster.cutout {
                None => h.mix_u64(0),
                Some((tex_id, double_sided)) => {
                    h.mix_u64(1 + u64::from(double_sided));
                    self.material_bgs.albedo_content_id(tex_id).hash(&mut h);
                }
            }
            self.instanced.hash_retained_shadow(caster.key, &mut h);
        }
        h.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(index_id: u64, version: u64) -> InstancedState {
        InstancedState {
            index_id,
            version,
            geometry: GeoKey::Box,
            world: Mat4::IDENTITY,
            material: StandardMaterial::default(),
            receive_shadow: true,
            world_aabb: None,
        }
    }

    #[test]
    fn an_unchanged_mesh_writes_nothing_and_instance_writes_only_their_chunks() {
        let written = state(7, 3);
        assert_eq!(
            plan_sync(Some(&written), &state(7, 3), false),
            Sync::Nothing
        );
        assert_eq!(
            plan_sync(Some(&written), &state(7, 4), false),
            Sync::StaleChunks
        );
    }

    #[test]
    fn anything_baked_into_every_slot_rewrites_every_instance() {
        let written = state(7, 3);
        // A buffer that was never written, or was reallocated, holds nothing to keep.
        assert_eq!(plan_sync(None, &state(7, 3), false), Sync::Everything);
        assert_eq!(
            plan_sync(Some(&written), &state(7, 3), true),
            Sync::Everything
        );
        // A new spatial index puts every instance in a new slot.
        assert_eq!(
            plan_sync(Some(&written), &state(8, 3), false),
            Sync::Everything
        );

        let changes: [fn(&mut InstancedState); 4] = [
            |s| s.geometry = GeoKey::Sphere,
            |s| s.world = Mat4::from_translation(Vec3::X),
            |s| s.material.roughness += 0.25,
            |s| s.receive_shadow = false,
        ];
        for change in changes {
            let mut current = state(7, 3);
            change(&mut current);
            assert_eq!(
                plan_sync(Some(&written), &current, false),
                Sync::Everything,
                "{current:?}"
            );
        }
    }

    #[test]
    fn main_view_bounding_sphere_culling_trims_instanced_and_batched_draws_while_preserving_shadows()
     {
        use relic_core::{
            BatchedMesh, BoxGeometry, DirectionalLight, PerspectiveCamera, SphereGeometry,
        };

        use crate::{GpuContext, TargetFormats};

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let mut scene = Scene::new().with_directional_light(
            DirectionalLight::new(Vec3::new(-0.3, -1.0, -0.2), 1.5).with_cast_shadow(true),
        );

        // 1. InstancedMesh with 128 boxes: 32 in front of the camera (z = -6), 96 behind (z = +20).
        let mut inst = InstancedMesh::new(BoxGeometry::cube(0.5), StandardMaterial::gold(), 128)
            .with_cast_shadow(true);
        for i in 0..128 {
            let x = ((i % 16) as f32 - 7.5) * 0.4;
            let z = if i < 32 { -6.0 } else { 20.0 };
            inst.set_matrix_at(i, Mat4::from_translation(Vec3::new(x, 0.0, z)));
        }
        scene.add_instanced_mesh(inst);

        // 2. BatchedMesh with two parts: part 0 completely off-camera (x = 500), part 1 in view.
        let mut batch = BatchedMesh::new(StandardMaterial::obsidian()).with_cast_shadow(true);
        let g_far = batch.add_geometry(SphereGeometry::new(0.4, 12));
        let g_near = batch.add_geometry(BoxGeometry::cube(0.4));
        for i in 0..32 {
            batch.add_instance(
                g_far,
                Mat4::from_translation(Vec3::new(500.0 + i as f32, 0.0, -5.0)),
            );
        }
        for i in 0..16 {
            batch.add_instance(
                g_near,
                Mat4::from_translation(Vec3::new((i as f32 - 7.5) * 0.3, 1.0, -6.0)),
            );
        }
        scene.add_batched_mesh(batch);

        let camera = PerspectiveCamera::new(0.7, 16.0 / 9.0, 0.1, 100.0)
            .look_at(Vec3::new(0.0, 0.5, 4.0), Vec3::new(0.0, 0.5, -6.0))
            .into_camera();
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        renderer.prepare(&gpu.device, &gpu.queue, &scene, &camera);

        // Total authored instances = 128 + 32 + 16 = 176; only the 32 + 16 = 48 in-view instances
        // should be drawn on the main camera view, and at least 128 culled!
        assert_eq!(renderer.stats().instances, 48);
        assert_eq!(renderer.stats().culled_meshes, 128);

        // Shadow casters must still be queued for shadow rendering (not dropped by main-view cull).
        assert!(renderer.shadow_count > 0);
        assert!(
            !renderer.shadow_draws[0].is_empty(),
            "instanced/batched shadow draws must be preserved"
        );
    }
}
