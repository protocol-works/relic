//! Renderer-wide opt-in bindless texture-array (`binding_array<texture_2d<f32>, N>`) and
//! single-call `RenderPass::multi_draw_indexed_indirect(_count)` fast path for solid opaque
//! [`relic_core::Mesh`] draws ([`Renderer::with_bindless_opaque`],
//! [`Renderer::set_bindless_opaque`]).
//!
//! When opted in on a device supporting [`crate::supports_bindless_textures`], eligible solid
//! opaque `StandardMaterial` meshes carrying distinct `albedo_map` textures are automatically
//! routed into a retained [`BindlessTextureTable`], [`BindlessDrawBatch`], and
//! [`BindlessMeshPass`], collapsing `N` per-material bind-group switches and `N` indexed draw
//! calls into **1** bindless texture-array bind group and **1** `multi_draw_indexed_indirect` (or
//! `multi_draw_indexed_indirect_count`) dispatch in both the camera depth pre-pass and main PBR
//! color pass.
//!
//! Baseline [`wgpu::Features::empty()`] devices (and `wasm32`) report
//! [`Renderer::bindless_opaque_active`] `== false` and execute the portable per-material path
//! completely unchanged.

use std::sync::Arc;

use relic_core::Scene;

use super::batch_arena::{BatchArena, BatchId};
use super::geo_key::GeoKey;
use super::material_cache::MaterialBindCache;
use super::texture_cache::TextureCache;
use super::{EVICT_AFTER_FRAMES, FastHashMap, MeshDraw, Renderer};
use crate::bindless::{
    BindlessDrawBatch, BindlessDrawInstance, BindlessLitPipelines, BindlessMeshId,
    BindlessMeshPass, BindlessTextureTable, MAX_BINDLESS_TEXTURE_SLOTS,
};
use crate::context::{TargetFormats, supports_bindless_textures};
use crate::mesh::{MeshShadingProfile, SharedMeshResources};
use crate::texture::{GpuFilterMode, GpuWrapMode};

type BindlessSamplerKey = (GpuWrapMode, GpuFilterMode, u8);

#[derive(Clone, Copy, Debug)]
struct EligibleBindlessDraw {
    batch_id: BatchId,
    albedo_key: u64,
    emissive_uses_albedo: bool,
    sampler_cfg: BindlessSamplerKey,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct CachedTexSlot {
    pub(super) slot: u32,
    pub(super) last_used: u64,
}

#[derive(Clone, Copy, Debug)]
struct CachedMeshSlice {
    id: BindlessMeshId,
    mesh_ptr: usize,
    last_used: u64,
}

#[derive(Clone, Copy, Debug)]
struct CollapsedCandidate {
    mesh_id: BindlessMeshId,
    draw_index: u32,
    texture_slot: u32,
    emissive_uses_albedo: bool,
}

#[derive(Debug)]
pub(super) struct BindlessOpaqueGpu {
    pub(super) table: BindlessTextureTable,
    pub(super) batch: BindlessDrawBatch,
    pub(super) pass: BindlessMeshPass,
    pub(super) lit_pipelines: Option<BindlessLitPipelines>,
    uploaded_instances: Vec<BindlessDrawInstance>,
    uploaded_indirect: Vec<wgpu::DrawIndexedIndirectArgs>,
    uploaded_geo_rev: u64,
}

#[derive(Debug, Default)]
pub(super) struct BindlessOpaqueState {
    enabled: bool,
    pub(super) gpu: Option<BindlessOpaqueGpu>,
    pub(super) tex_slots: FastHashMap<u64, CachedTexSlot>,
    pub(super) slot_keys: Vec<Option<u64>>,
    mesh_ids: FastHashMap<GeoKey, CachedMeshSlice>,
    atlas_needs_compaction: bool,
    candidates: Vec<CollapsedCandidate>,
    pub(super) gpu_driven: super::bindless_gpu_cull::BindlessGpuDrivenState,
    extra_gpu_instances: Vec<BindlessDrawInstance>,
    extra_gpu_bounds: Vec<crate::bindless::GpuCullBounds>,
    pub(super) active_this_view: bool,
    pub(super) active_double_sided: bool,
    pub(super) collapsed_draws: u32,
    pub(super) collapsed_triangles: u64,
    pub(super) written_bytes: u64,
}

impl BindlessOpaqueState {
    #[inline]
    pub(super) const fn enabled(&self) -> bool {
        self.enabled
    }

    pub(super) fn set_enabled(&mut self, enabled: bool) -> bool {
        if self.enabled == enabled {
            return false;
        }
        self.enabled = enabled;
        if !enabled {
            self.reset_frame();
        }
        true
    }

    #[inline]
    pub(super) const fn is_active_this_view(&self) -> bool {
        self.active_this_view
    }

    #[inline]
    pub(super) const fn mdi_calls(&self) -> u32 {
        if self.active_this_view { 1 } else { 0 }
    }

    #[inline]
    pub(super) const fn collapsed_draws(&self) -> u32 {
        self.collapsed_draws
    }

    #[inline]
    pub(super) const fn collapsed_triangles(&self) -> u64 {
        self.collapsed_triangles
    }

    #[inline]
    pub(super) fn take_written_bytes(&mut self) -> u64 {
        std::mem::take(&mut self.written_bytes)
    }

    pub(super) fn reset_frame(&mut self) {
        self.gpu_driven.begin_view();
        self.reset_collapsed_view();
    }

    fn reset_collapsed_view(&mut self) {
        self.active_this_view = false;
        self.active_double_sided = false;
        self.collapsed_draws = 0;
        self.collapsed_triangles = 0;
        self.written_bytes = 0;
        self.candidates.clear();
        self.extra_gpu_instances.clear();
        self.extra_gpu_bounds.clear();
        if let Some(gpu) = &mut self.gpu {
            gpu.pass.clear_active_draws();
        }
    }

    pub(super) fn invalidate_pipelines(&mut self) {
        if let Some(gpu) = &mut self.gpu {
            gpu.lit_pipelines = None;
        }
    }

    pub(super) fn compiled_pipeline_count(&self) -> usize {
        self.gpu.as_ref().map_or(0, |gpu| {
            1 + gpu
                .lit_pipelines
                .as_ref()
                .map_or(0, BindlessLitPipelines::compiled_pipeline_count)
        })
    }

    pub(super) fn evict_stale(
        &mut self,
        frame: u64,
        batches: &BatchArena,
        textures: &TextureCache,
    ) {
        self.gpu_driven.evict_stale(frame, 0);
        let Some(gpu) = &mut self.gpu else {
            return;
        };
        let fresh = |last_used: u64| last_used.saturating_add(EVICT_AFTER_FRAMES) >= frame;
        let slot_keys = &mut self.slot_keys;
        let table = &mut gpu.table;
        self.tex_slots.retain(|&key, entry| {
            let keep = fresh(entry.last_used) && textures.get(Some(key)).is_some();
            if !keep {
                table.clear_slot(entry.slot);
                if let Some(slot_ref) = slot_keys.get_mut(entry.slot as usize) {
                    *slot_ref = None;
                }
            }
            keep
        });

        let any_stale_mesh = self.mesh_ids.iter().any(|(key, entry)| {
            !key.is_persistent() && (!batches.contains_key(key) || !fresh(entry.last_used))
        });
        if any_stale_mesh {
            self.atlas_needs_compaction = true;
        }
        if self.atlas_needs_compaction && !self.active_this_view {
            gpu.batch.clear_meshes();
            gpu.uploaded_geo_rev = 0;
            self.mesh_ids.clear();
            self.gpu_driven.clear_atlas_caches();
            self.atlas_needs_compaction = false;
        }
    }

    pub(super) fn ensure_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        formats: TargetFormats,
    ) -> Option<&mut BindlessOpaqueGpu> {
        if self.gpu.is_none() {
            let table =
                BindlessTextureTable::try_with_capacity(device, queue, MAX_BINDLESS_TEXTURE_SLOTS)?;
            let pass = BindlessMeshPass::try_new(device, formats, &table)?;
            self.slot_keys.clear();
            self.slot_keys.resize(table.capacity() as usize, None);
            self.tex_slots.clear();
            self.mesh_ids.clear();
            self.gpu_driven.clear_atlas_caches();
            self.atlas_needs_compaction = false;
            self.gpu = Some(BindlessOpaqueGpu {
                table,
                batch: BindlessDrawBatch::new(),
                pass,
                lit_pipelines: None,
                uploaded_instances: Vec::new(),
                uploaded_indirect: Vec::new(),
                uploaded_geo_rev: 0,
            });
        }
        self.gpu.as_mut()
    }

    pub(super) fn alloc_or_update_texture_slot(
        table: &mut BindlessTextureTable,
        tex_slots: &mut FastHashMap<u64, CachedTexSlot>,
        slot_keys: &mut [Option<u64>],
        content_id: u64,
        view: &wgpu::TextureView,
        frame: u64,
    ) -> Option<u32> {
        if let Some(entry) = tex_slots.get_mut(&content_id) {
            entry.last_used = frame;
            if !table.has_view(entry.slot, view) {
                table.set_view(entry.slot, view);
            }
            return Some(entry.slot);
        }
        // First try an unoccupied slot.
        if let Some(free_idx) = slot_keys.iter().position(Option::is_none) {
            let slot = free_idx as u32;
            if table.set_view(slot, view) {
                slot_keys[free_idx] = Some(content_id);
                tex_slots.insert(
                    content_id,
                    CachedTexSlot {
                        slot,
                        last_used: frame,
                    },
                );
                return Some(slot);
            }
        }
        // Otherwise evict the least-recently-used slot from a prior frame (< frame).
        let mut oldest: Option<(u64, u32, u64)> = None;
        for (&k, entry) in tex_slots.iter() {
            if entry.last_used < frame {
                match oldest {
                    None => oldest = Some((k, entry.slot, entry.last_used)),
                    Some((_, _, best_frame)) if entry.last_used < best_frame => {
                        oldest = Some((k, entry.slot, entry.last_used));
                    }
                    _ => {}
                }
            }
        }
        let (evict_key, slot, _) = oldest?;
        tex_slots.remove(&evict_key);
        table.set_view(slot, view);
        if let Some(slot_ref) = slot_keys.get_mut(slot as usize) {
            *slot_ref = Some(content_id);
        }
        tex_slots.insert(
            content_id,
            CachedTexSlot {
                slot,
                last_used: frame,
            },
        );
        Some(slot)
    }
}

impl Renderer {
    /// Builder variant of [`Self::set_bindless_opaque`]: opts into (`true`) or out of (`false`,
    /// the default) collapsing eligible textured solid opaque [`relic_core::Mesh`] draws into a
    /// retained [`BindlessTextureTable`], [`BindlessDrawBatch`], and [`BindlessMeshPass`]
    /// single-call `multi_draw_indexed_indirect` (or `_count`) dispatch when
    /// [`supports_bindless_textures`] holds on the device.
    ///
    /// On baseline [`wgpu::Features::empty()`] devices (and `wasm32`), enabling this flag is a
    /// safe no-op that leaves the portable per-material draw path completely unchanged.
    #[inline]
    #[must_use]
    pub fn with_bindless_opaque(mut self, enabled: bool) -> Self {
        self.set_bindless_opaque(enabled);
        self
    }

    /// Enables or disables the opt-in bindless texture-array + multi-draw indexed indirect fast
    /// path for solid opaque [`relic_core::Mesh`] draws (default `false`; see
    /// [`Self::with_bindless_opaque`]).
    pub fn set_bindless_opaque(&mut self, enabled: bool) {
        if self.bindless_opaque.set_enabled(enabled) {
            self.opaque_bundle.invalidate();
        }
    }

    /// Whether bindless opaque multi-draw indirect batching has been requested on this renderer
    /// (see [`Self::set_bindless_opaque`]).
    #[inline]
    pub fn bindless_opaque(&self) -> bool {
        self.bindless_opaque.enabled()
    }

    /// Whether bindless opaque multi-draw indirect batching is both enabled via
    /// [`Self::set_bindless_opaque`] and supported by the underlying GPU device
    /// ([`supports_bindless_textures`]).
    #[inline]
    pub fn bindless_opaque_active(&self) -> bool {
        self.bindless_opaque.enabled() && supports_bindless_textures(&self.device)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "borrows disjoint Renderer subsystems alongside BufferUploader without reborrowing self"
    )]
    pub(super) fn prepare_and_upload_bindless_opaque(
        bindless: &mut BindlessOpaqueState,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        scene: &Scene,
        camera: &relic_core::Camera,
        has_encoder: bool,
        formats: TargetFormats,
        depth_prepass: bool,
        in_offscreen_or_stereo: bool,
        frame: u64,
        solid_opaque_count: usize,
        opaque_draws: &mut [MeshDraw],
        batches: &BatchArena,
        material_bgs: &MaterialBindCache,
        textures: &TextureCache,
        offscreen: &super::offscreen::OffscreenViews,
        resources: &SharedMeshResources,
    ) {
        bindless.reset_collapsed_view();
        if !bindless.enabled() || in_offscreen_or_stereo || !supports_bindless_textures(device) {
            return;
        }
        let has_retained_gpu_parts = bindless.gpu_driven.has_active_parts();
        if solid_opaque_count == 0 && !has_retained_gpu_parts {
            return;
        }

        let scene_box_bevel = scene.box_bevel.max(0.0);
        let is_eligible_draw = |draw: &MeshDraw| -> Option<EligibleBindlessDraw> {
            if !draw.solid
                || draw.is_gpu_indirect()
                || draw.pipeline.surface_detail
                || draw.range.is_empty()
                || !matches!(
                    draw.profile,
                    MeshShadingProfile::LeanTextured | MeshShadingProfile::Unlit
                )
            {
                return None;
            }
            let batch = batches.get_id(draw.batch_id)?;
            if batch.pass.is_retained()
                || batch.tri_count == 0
                || offscreen.probe_env(&batch.key).is_some()
            {
                return None;
            }
            let (albedo_key, emissive_uses_albedo) = material_bgs.bindless_albedo_only(draw.tex)?;
            let gpu_tex = textures.get(Some(albedo_key))?;
            let sampler_cfg = (gpu_tex.wrap(), gpu_tex.filter(), gpu_tex.anisotropy());
            Some(EligibleBindlessDraw {
                batch_id: draw.batch_id,
                albedo_key,
                emissive_uses_albedo,
                sampler_cfg,
            })
        };

        // Quick scan before allocating any bindless GPU resources: find dominant cull mode and
        // sampler configuration among eligible solid opaque draws.
        let solid_slice = &opaque_draws[..solid_opaque_count.min(opaque_draws.len())];
        let mut first_sampler: Option<BindlessSamplerKey> = None;
        let mut any_single_sided = false;
        let mut any_double_sided = false;
        for draw in solid_slice {
            if let Some(elig) = is_eligible_draw(draw) {
                if first_sampler.is_none() {
                    first_sampler = Some(elig.sampler_cfg);
                }
                if draw.pipeline.double_sided {
                    any_double_sided = true;
                } else {
                    any_single_sided = true;
                }
            }
        }
        let Some(first_sampler_cfg) = first_sampler else {
            if has_retained_gpu_parts {
                bindless.finish_gpu_driven_prepare(
                    device,
                    uploader,
                    camera,
                    formats,
                    depth_prepass,
                    has_encoder,
                    &[],
                    &[],
                    0,
                    0,
                    resources,
                );
            }
            return;
        };
        let target_double_sided = !has_retained_gpu_parts && !any_single_sided && any_double_sided;

        let queue = uploader.queue();
        if bindless.ensure_gpu(device, queue, formats).is_none() {
            return;
        }

        // Check whether any stale or mutated custom/morphed MeshData requires compacting the
        // retained vertex/index atlas before packing this frame's draws.
        for draw in &opaque_draws[..solid_opaque_count.min(opaque_draws.len())] {
            if draw.pipeline.double_sided != target_double_sided {
                continue;
            }
            if let Some(elig) = is_eligible_draw(draw)
                && let Some(batch) = batches.get_id(elig.batch_id)
                && let Some(cached) = bindless.mesh_ids.get(&draw.key)
                && cached.mesh_ptr != Arc::as_ptr(&batch.mesh) as usize
            {
                bindless.atlas_needs_compaction = true;
                break;
            }
        }

        let BindlessOpaqueState {
            gpu: Some(gpu),
            tex_slots,
            slot_keys,
            mesh_ids,
            atlas_needs_compaction,
            candidates,
            gpu_driven,
            extra_gpu_instances,
            extra_gpu_bounds,
            active_this_view,
            active_double_sided,
            collapsed_draws,
            collapsed_triangles,
            written_bytes,
            ..
        } = bindless
        else {
            return;
        };

        if *atlas_needs_compaction && !gpu_driven.has_active_parts() {
            gpu.batch.clear_meshes();
            gpu.uploaded_geo_rev = 0;
            mesh_ids.clear();
            gpu_driven.clear_atlas_caches();
            *atlas_needs_compaction = false;
        }

        // Adapt the table's shared sampler if the table is empty or no eligible draw in this view
        // uses the previously configured sampler.
        let current_sampler = gpu.table.sampler_config();
        let any_matches_current_sampler = gpu.table.occupied_count() > 0
            && opaque_draws[..solid_opaque_count.min(opaque_draws.len())]
                .iter()
                .filter(|d| d.pipeline.double_sided == target_double_sided)
                .filter_map(is_eligible_draw)
                .any(|elig| elig.sampler_cfg == current_sampler);
        if !any_matches_current_sampler {
            gpu.table.set_sampler_config(
                device,
                first_sampler_cfg.0,
                first_sampler_cfg.1,
                first_sampler_cfg.2,
            );
        }
        let active_sampler = gpu.table.sampler_config();

        candidates.clear();
        let mut total_instances = 0_usize;
        let solid_end = solid_opaque_count.min(opaque_draws.len());
        for (draw_idx, draw) in opaque_draws[..solid_end].iter_mut().enumerate() {
            if draw.pipeline.double_sided != target_double_sided {
                continue;
            }
            let Some(EligibleBindlessDraw {
                batch_id,
                albedo_key,
                emissive_uses_albedo,
                sampler_cfg,
            }) = is_eligible_draw(draw)
            else {
                continue;
            };
            if sampler_cfg != active_sampler {
                continue;
            }
            let Some(batch) = batches.get_id(batch_id) else {
                continue;
            };
            let inst_slice_end = (draw.range.end as usize).min(batch.instances.len());
            let inst_slice_start = (draw.range.start as usize).min(inst_slice_end);
            let inst_count = inst_slice_end - inst_slice_start;
            if inst_count == 0 {
                continue;
            }
            let Some(gpu_tex) = textures.get(Some(albedo_key)) else {
                continue;
            };
            let Some(texture_slot) = BindlessOpaqueState::alloc_or_update_texture_slot(
                &mut gpu.table,
                tex_slots,
                slot_keys,
                albedo_key,
                gpu_tex.view(),
                frame,
            ) else {
                continue;
            };
            let mesh_ptr = Arc::as_ptr(&batch.mesh) as usize;
            let mesh_id = if let Some(cached) = mesh_ids.get_mut(&draw.key) {
                cached.last_used = frame;
                cached.id
            } else {
                let Some(new_id) = gpu.batch.add_mesh(&batch.mesh) else {
                    continue;
                };
                mesh_ids.insert(
                    draw.key,
                    CachedMeshSlice {
                        id: new_id,
                        mesh_ptr,
                        last_used: frame,
                    },
                );
                new_id
            };

            draw.bindless_collapsed = true;
            *collapsed_draws = collapsed_draws.saturating_add(1);
            *collapsed_triangles =
                collapsed_triangles.saturating_add(batch.tri_count * (inst_count as u64));
            total_instances = total_instances.saturating_add(inst_count);
            candidates.push(CollapsedCandidate {
                mesh_id,
                draw_index: draw_idx as u32,
                texture_slot,
                emissive_uses_albedo,
            });
        }

        if candidates.is_empty() {
            if gpu_driven.has_active_parts() {
                bindless.finish_gpu_driven_prepare(
                    device,
                    uploader,
                    camera,
                    formats,
                    depth_prepass,
                    has_encoder,
                    &[],
                    &[],
                    0,
                    0,
                    resources,
                );
            }
            return;
        }

        if gpu_driven.has_active_parts() {
            extra_gpu_instances.clear();
            extra_gpu_bounds.clear();
            extra_gpu_instances.reserve(total_instances);
            extra_gpu_bounds.reserve(total_instances);
            let extra_draws = *collapsed_draws;
            let extra_tris = *collapsed_triangles;

            for cand in candidates.iter() {
                let draw = &opaque_draws[cand.draw_index as usize];
                let Some(batch) = batches.get_id(draw.batch_id) else {
                    continue;
                };
                let bevel = if batch.bevel { scene_box_bevel } else { 0.0 };
                let local_aabb = batch.mesh.local_aabb().unwrap_or_else(|| {
                    relic_core::Aabb::new(glam::Vec3::splat(-0.5), glam::Vec3::splat(0.5))
                });
                let end = (draw.range.end as usize).min(batch.instances.len());
                let start = (draw.range.start as usize).min(end);
                for inst in &batch.instances[start..end] {
                    let local_idx = extra_gpu_instances.len() as u32;
                    let b_inst = BindlessDrawInstance::from_pbr_instance(
                        inst,
                        cand.texture_slot,
                        cand.emissive_uses_albedo,
                        bevel,
                    );
                    let m = glam::Mat4::from_cols_array_2d(&[
                        b_inst.model_col0,
                        b_inst.model_col1,
                        b_inst.model_col2,
                        b_inst.model_col3,
                    ]);
                    let w_aabb = draw
                        .world_aabb
                        .filter(|_| end - start == 1)
                        .unwrap_or_else(|| relic_core::transform_aabb(local_aabb, m));
                    let skip_frustum = draw.world_aabb.is_none();
                    extra_gpu_instances.push(b_inst);
                    extra_gpu_bounds.push(
                        crate::bindless::GpuCullBounds::single_lod(
                            w_aabb,
                            cand.mesh_id,
                            cand.texture_slot,
                            local_idx,
                        )
                        .with_frustum_culled(!skip_frustum),
                    );
                }
            }
            let extra_i = std::mem::take(extra_gpu_instances);
            let extra_b = std::mem::take(extra_gpu_bounds);
            bindless.finish_gpu_driven_prepare(
                device,
                uploader,
                camera,
                formats,
                depth_prepass,
                has_encoder,
                &extra_i,
                &extra_b,
                extra_draws,
                extra_tris,
                resources,
            );
            bindless.extra_gpu_instances = extra_i;
            bindless.extra_gpu_bounds = extra_b;
            return;
        }

        // Group collapsed draws by `BindlessMeshId` so differently-textured meshes sharing the
        // same geometry coalesce into a single multi-instance indirect sub-draw inside the MDI
        // command buffer.
        candidates.sort_unstable_by_key(|c| (c.mesh_id, c.draw_index));
        gpu.batch.clear_draws();
        gpu.batch.reserve_draws(candidates.len(), total_instances);

        let mut cursor = 0;
        while cursor < candidates.len() {
            let group_mesh = candidates[cursor].mesh_id;
            let group_start = cursor;
            cursor += 1;
            while cursor < candidates.len() && candidates[cursor].mesh_id == group_mesh {
                cursor += 1;
            }
            let group = &candidates[group_start..cursor];
            let ok = gpu.batch.push_instanced_with(group_mesh, |dst| {
                for cand in group {
                    let draw = &opaque_draws[cand.draw_index as usize];
                    let Some(batch) = batches.get_id(draw.batch_id) else {
                        continue;
                    };
                    let bevel = if batch.bevel { scene_box_bevel } else { 0.0 };
                    let end = (draw.range.end as usize).min(batch.instances.len());
                    let start = (draw.range.start as usize).min(end);
                    for inst in &batch.instances[start..end] {
                        dst.push(BindlessDrawInstance::from_pbr_instance(
                            inst,
                            cand.texture_slot,
                            cand.emissive_uses_albedo,
                            bevel,
                        ));
                    }
                }
            });
            if !ok {
                // Revert collapse flags cleanly if `u32` indirect capacity ever overflowed.
                for cand in candidates.iter() {
                    opaque_draws[cand.draw_index as usize].bindless_collapsed = false;
                }
                *collapsed_draws = 0;
                *collapsed_triangles = 0;
                gpu.batch.clear_draws();
                gpu.pass.clear_active_draws();
                return;
            }
        }

        let _ = gpu.table.prepare(device);
        let need_new_pipelines = gpu
            .lit_pipelines
            .as_ref()
            .is_none_or(|p| !p.matches(resources, formats, &gpu.table));
        if need_new_pipelines {
            gpu.lit_pipelines = Some(BindlessLitPipelines::new(
                device, resources, formats, &gpu.table,
            ));
        }
        if let Some(pipes) = &gpu.lit_pipelines {
            if depth_prepass {
                let _ = pipes.depth_pipeline(device, resources, target_double_sided);
            }
            let _ = pipes.color_pipeline(device, depth_prepass, target_double_sided);
            // Also warm the non-prepass variant when callers may invoke `Renderer::draw` directly.
            if depth_prepass {
                let _ = pipes.color_pipeline(device, false, target_double_sided);
            }
        }

        // Skip redundant GPU buffer writes on still frames where geometry, instances, and
        // indirect records match what is already resident on `gpu.pass`.
        let cur_geo_rev = gpu.batch.geometry_revision();
        let same_resident = gpu.uploaded_geo_rev == cur_geo_rev
            && gpu.uploaded_instances.len() == gpu.batch.instances().len()
            && gpu.uploaded_indirect.len() == gpu.batch.indirect_args().len()
            && bytemuck::cast_slice::<_, u8>(&gpu.uploaded_instances)
                == bytemuck::cast_slice::<_, u8>(gpu.batch.instances())
            && bytemuck::cast_slice::<_, u8>(&gpu.uploaded_indirect)
                == bytemuck::cast_slice::<_, u8>(gpu.batch.indirect_args());
        if same_resident {
            gpu.pass.set_active_draw_count(gpu.batch.draw_count());
        } else {
            *written_bytes = gpu.pass.upload_batch_only(device, uploader, &gpu.batch);
            gpu.uploaded_instances.clear();
            gpu.uploaded_instances
                .extend_from_slice(gpu.batch.instances());
            gpu.uploaded_indirect.clear();
            gpu.uploaded_indirect
                .extend_from_slice(gpu.batch.indirect_args());
            gpu.uploaded_geo_rev = cur_geo_rev;
        }

        *active_this_view = gpu.pass.active_draw_count() > 0;
        *active_double_sided = target_double_sided;
    }

    pub(super) fn draw_bindless_depth_prepass(&self, pass: &mut wgpu::RenderPass<'_>) {
        if !self.bindless_opaque.is_active_this_view() {
            return;
        }
        let Some(gpu) = &self.bindless_opaque.gpu else {
            return;
        };
        let Some(pipes) = &gpu.lit_pipelines else {
            return;
        };
        let double_sided = self.bindless_opaque.active_double_sided;
        let pipeline =
            pipes.depth_pipeline(&self.device, self.mesh_shared.resources(), double_sided);
        gpu.pass
            .draw_with_depth_pipeline(pass, pipeline, &self.depth_camera_bg);
    }

    pub(super) fn draw_bindless_opaque(&self, pass: &mut wgpu::RenderPass<'_>, prepass_ran: bool) {
        if !self.bindless_opaque.is_active_this_view() {
            return;
        }
        let Some(gpu) = &self.bindless_opaque.gpu else {
            return;
        };
        let Some(pipes) = &gpu.lit_pipelines else {
            return;
        };
        let Some(scene_bg) = self.shared_lit_scene.bind_group() else {
            return;
        };
        let double_sided = self.bindless_opaque.active_double_sided;
        let pipeline = pipes.color_pipeline(&self.device, prepass_ran, double_sided);
        gpu.pass
            .draw_with_lit_pipeline(pass, pipeline, scene_bg, gpu.table.bind_group());
    }
}
