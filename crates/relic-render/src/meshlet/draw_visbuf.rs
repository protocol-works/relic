//! DAG upload, visibility-buffer staging, shadow/depth/lit render-pass recording, and
//! `16×16` tile-classified deferred shading dispatch for [`super::MeshletPass`].

use glam::{Quat, Vec3};
use relic_core::MeshletDag;
use wgpu::util::DeviceExt;

use crate::mesh::MeshPipelineKey;

#[cfg(feature = "compute")]
use super::GpuMeshletCluster;
use super::MeshletPass;
#[cfg(feature = "compute")]
use super::cull_gpu;
use super::draw::MeshletPrepareItem;
use super::types::{
    GpuMeshletVertex, GpuVisInstance, MeshletDepthUniforms, MeshletDrawUniforms, PendingCpuVisPair,
    UploadedMeshletDag,
};

impl MeshletPass {
    pub(super) fn stage_single_visbuf_draw(
        &mut self,
        item: &MeshletPrepareItem<'_>,
        draw_u: MeshletDrawUniforms,
        (pos, scale, rot): (Vec3, Vec3, Quat),
        material_index: u32,
        dbg_active: bool,
        has_gpu_slot: bool,
        cpu_visible_clusters: &[u32],
    ) -> (u32, u32) {
        let mat_tag = if dbg_active { None } else { item.mat_tex_slot };
        let slot_plus_1 = mat_tag.map_or(0_u32, |s| (s as u32).saturating_add(1));
        if !self.vis_staging.mat_slots.contains(&mat_tag) {
            self.vis_staging.mat_slots.push(mat_tag);
        }
        let mut vis_draw = draw_u;
        vis_draw.pad[0] = [
            f32::from_bits(slot_plus_1),
            f32::from_bits(u32::from(item.pipeline_key.double_sided)),
            0.0,
            0.0,
        ];
        let dslot = self.vis_staging.draws.len() as u32;
        self.vis_staging.draws.push(vis_draw);
        let iidx = self.vis_staging.instances.len() as u32;
        self.vis_staging.instances.push(GpuVisInstance {
            pos_scale_x: [pos.x, pos.y, pos.z, scale.x],
            scale_yz_max: [scale.y, scale.z, 1.0, 1.0],
            rotation: rot.to_array(),
            tint_rgb: [1.0, 1.0, 1.0],
            material_index,
        });
        self.vis_staging.needed_dags.push(item.dag.id());
        if item.pipeline_key.double_sided {
            self.vis_staging.has_back = true;
        } else {
            self.vis_staging.has_front = true;
        }
        if has_gpu_slot {
            self.vis_staging.use_indirect = true;
            let c_len = item.dag.clusters.len() as u32;
            self.vis_staging.max_gpu_emit = self.vis_staging.max_gpu_emit.max(c_len);
            self.vis_staging.sum_gpu_emit = self.vis_staging.sum_gpu_emit.saturating_add(c_len);
        } else {
            for &cid in cpu_visible_clusters {
                if let Some(c) = item.dag.clusters.get(cid as usize) {
                    self.vis_staging.cpu_pairs.push(PendingCpuVisPair {
                        dag_id: item.dag.id(),
                        idx_off: c.index_offset,
                        inst_idx: iidx,
                        tri_count: c.triangle_count,
                        draw_slot: dslot,
                        double_sided: item.pipeline_key.double_sided,
                    });
                }
            }
        }
        (iidx, dslot)
    }

    /// Encodes the thin `R32Uint` visibility-buffer geometry pass and (under `--features compute`)
    /// the `16×16` tile classifier + specialized tile-binned deferred shading pass.
    pub(crate) fn encode_visbuf_pass(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        width: u32,
        height: u32,
        seed_depth: Option<&wgpu::TextureView>,
    ) {
        if !self.has_visbuf_draws() {
            return;
        }
        let formats = self.formats;
        let shared = &self.shared;
        let device = &self.device;
        if self.visbuf.is_none() {
            self.visbuf = super::visbuf::VisBufferPass::try_new(device, formats, shared);
        }
        let Some(vb) = self.visbuf.as_mut() else {
            return;
        };
        vb.ensure_formats(device, formats);
        vb.ensure_arena(device, encoder, &self.dags, &self.vis_staging.needed_dags);
        vb.ensure_targets(device, width, height);

        let mut front_pairs: Vec<[u32; 4]> = Vec::new();
        let mut back_pairs: Vec<[u32; 4]> = Vec::new();
        for p in &self.vis_staging.cpu_pairs {
            let Some(span) = vb.arena_spans.get(&p.dag_id).copied() else {
                continue;
            };
            let entry = [
                span.idx_base + p.idx_off,
                span.vert_base,
                p.inst_idx,
                (p.tri_count << 16) | (p.draw_slot & 0xffff),
            ];
            if p.double_sided {
                back_pairs.push(entry);
            } else {
                front_pairs.push(entry);
            }
        }
        let pair_half_needed = (front_pairs.len().max(back_pairs.len()) as u32)
            .max(self.vis_staging.sum_gpu_emit)
            .max(self.vis_staging.max_gpu_emit.saturating_mul(2))
            .max(256);
        vb.ensure_dynamic_caps(
            device,
            pair_half_needed,
            self.vis_staging.instances.len() as u32,
            self.vis_staging.draws.len() as u32,
            self.vis_staging.materials.len().max(1) as u32,
            self.vis_staging.mat_slots.len().max(1),
        );
        vb.write_frame_buffers(
            queue,
            self.vis_staging.view_proj,
            bytemuck::cast_slice(&self.vis_staging.instances),
            bytemuck::cast_slice(&self.vis_staging.draws),
            &self.vis_staging.materials,
            &front_pairs,
            &back_pairs,
            self.vis_staging.use_indirect,
            self.vis_staging.mat_slots.clone(),
            self.vis_staging.debug_mode,
            self.vis_staging.has_front,
            self.vis_staging.has_back,
        );

        #[cfg(feature = "compute")]
        if self.vis_staging.use_indirect {
            let mut reqs: Vec<super::visbuf::VisEmitRequest<'_>> = Vec::new();
            if let Some(culler) = self.gpu_culler.as_ref() {
                for d in &self.opaque_draws {
                    if !d.use_visbuf {
                        continue;
                    }
                    if let Some(slot_idx) = d.gpu_slot
                        && let Some(gslot) = culler.slots.get(slot_idx)
                    {
                        reqs.push(super::visbuf::VisEmitRequest {
                            dag_id: d.dag_id,
                            inst_or_pair_base: d.vis_inst_idx,
                            draw_slot: d.vis_draw_slot,
                            double_sided: d.pipeline_key.double_sided,
                            src_pair_offset: 0,
                            count_ctrl_word: 23,
                            is_instanced: false,
                            src_pairs: &gslot.work_buf,
                            src_ctrl: &gslot.ctrl_buf,
                        });
                        if gslot.two_phase_active {
                            reqs.push(super::visbuf::VisEmitRequest {
                                dag_id: d.dag_id,
                                inst_or_pair_base: d.vis_inst_idx,
                                draw_slot: d.vis_draw_slot,
                                double_sided: d.pipeline_key.double_sided,
                                src_pair_offset: gslot.cluster_capacity * 2,
                                count_ctrl_word: 31,
                                is_instanced: false,
                                src_pairs: &gslot.work_buf,
                                src_ctrl: &gslot.ctrl_buf,
                            });
                        }
                    }
                }
            }
            if let Some(ic) = self.instanced_culler.as_ref() {
                for slot in &ic.slots[..ic.active_slot_count] {
                    if !slot.use_visbuf {
                        continue;
                    }
                    reqs.push(super::visbuf::VisEmitRequest {
                        dag_id: slot.dag_id,
                        inst_or_pair_base: slot.vis_inst_base,
                        draw_slot: slot.vis_draw_slot,
                        double_sided: slot.pipeline_key.double_sided,
                        src_pair_offset: 0,
                        count_ctrl_word: 1,
                        is_instanced: true,
                        src_pairs: &slot.visible_pairs_buf,
                        src_ctrl: &slot.ctrl_buf,
                    });
                }
            }
            vb.encode_emit_pairs(
                device,
                queue,
                encoder,
                &self.dags,
                &reqs,
                self.vis_staging.max_gpu_emit,
            );
        }

        vb.encode_geometry_pass(device, encoder, seed_depth);

        #[cfg(feature = "compute")]
        {
            let scene_key = self.cached_lit_scene_bg.as_ref().map(|(k, _)| k);
            let run_shade =
                self.config.compute_tile_shading && !self.vis_staging.has_textured_draws;
            vb.encode_tile_classify_and_shade(
                device,
                queue,
                encoder,
                shared,
                &self.scene_uniform_buf,
                scene_key,
                run_shade,
            );
        }
    }

    /// Ensures `dag` is uploaded into cached GPU buffers and stamps `last_used_frame = frame`.
    pub fn ensure_dag_uploaded(&mut self, dag: &MeshletDag, frame: u64) {
        if dag.is_empty() {
            return;
        }
        if let Some(existing) = self.dags.get_mut(&dag.id()) {
            existing.last_used_frame = frame;
            return;
        }

        let mut gpu_verts = Vec::with_capacity(dag.vertices.len());
        for cluster in &dag.clusters {
            let start = cluster.vertex_offset as usize;
            let end = start + cluster.vertex_count as usize;
            for v in &dag.vertices[start..end] {
                gpu_verts.push(GpuMeshletVertex::from_vertex(
                    v,
                    cluster.id,
                    cluster.lod_level,
                ));
            }
        }
        let mut vert_usage = wgpu::BufferUsages::VERTEX;
        if self.supports_visibility_buffer() {
            vert_usage |= wgpu::BufferUsages::COPY_SRC;
        }
        #[cfg(feature = "compute")]
        if self.instanced_culler.is_some() {
            vert_usage |= wgpu::BufferUsages::STORAGE;
        }
        let vertex_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-meshlet-vertices"),
                contents: bytemuck::cast_slice(&gpu_verts),
                usage: vert_usage,
            });
        let vertex_count = gpu_verts.len() as u32;

        let mut shadow_indices = Vec::new();
        for c in &dag.clusters {
            if !c.parent_error.is_finite() {
                let s = c.index_offset as usize;
                let e = s + (c.triangle_count as usize) * 3;
                shadow_indices.extend_from_slice(&dag.indices[s..e]);
            }
        }
        if shadow_indices.is_empty() {
            shadow_indices.push(0);
        }
        let shadow_index_count = if dag.clusters.is_empty() {
            0
        } else {
            shadow_indices.len() as u32
        };
        let shadow_index_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-meshlet-shadow-indices"),
                contents: bytemuck::cast_slice(&shadow_indices),
                usage: wgpu::BufferUsages::INDEX,
            });

        #[cfg(feature = "compute")]
        let (cluster_buf, dag_index_buf) = if self.gpu_culler.is_some() {
            let gpu_clusters: Vec<GpuMeshletCluster> = dag
                .clusters
                .iter()
                .map(GpuMeshletCluster::from_cluster)
                .collect();
            let cb = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("relic-meshlet-clusters"),
                    contents: bytemuck::cast_slice(&gpu_clusters),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let ib = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("relic-meshlet-dag-indices"),
                    contents: bytemuck::cast_slice(&dag.indices),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            (Some(cb), Some(ib))
        } else {
            (None, None)
        };

        let (vis_index_buf, vis_index_count) =
            if self.supports_visibility_buffer() && !dag.indices.is_empty() {
                let ib = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("relic-meshlet-vis-indices"),
                        contents: bytemuck::cast_slice(&dag.indices),
                        usage: wgpu::BufferUsages::COPY_SRC,
                    });
                (Some(ib), dag.indices.len() as u32)
            } else {
                (None, 0)
            };

        self.dags.insert(
            dag.id(),
            UploadedMeshletDag {
                vertex_buf,
                vertex_count,
                #[cfg(feature = "compute")]
                cluster_buf,
                #[cfg(feature = "compute")]
                dag_index_buf,
                vis_index_buf,
                vis_index_count,
                shadow_index_buf,
                shadow_index_count,
                last_used_frame: frame,
            },
        );
    }

    pub(super) fn ensure_draw_uniform_capacity(&mut self, needed: usize) {
        if needed <= self.draw_uniform_cap {
            return;
        }
        self.draw_uniform_cap = needed.next_power_of_two().max(32);
        self.draw_uniform_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-meshlet-draw-uniforms"),
            size: self.draw_uniform_stride * (self.draw_uniform_cap as u64),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.draw_bg = Self::make_dynamic_bg(
            &self.device,
            &self.draw_bgl,
            &self.draw_uniform_buf,
            std::mem::size_of::<MeshletDrawUniforms>() as u64,
        );
    }

    pub(super) fn ensure_depth_uniform_capacity(&mut self, needed: usize) {
        if needed <= self.depth_uniform_cap {
            return;
        }
        self.depth_uniform_cap = needed.next_power_of_two().max(128);
        self.depth_uniform_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-meshlet-depth-uniforms"),
            size: self.depth_uniform_stride * (self.depth_uniform_cap as u64),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.depth_bg = Self::make_dynamic_bg(
            &self.device,
            &self.depth_bgl,
            &self.depth_uniform_buf,
            std::mem::size_of::<MeshletDepthUniforms>() as u64,
        );
    }

    /// Draws coarse meshlet shadow casters into shadow-atlas `slot`.
    pub(crate) fn draw_shadow_slot(&self, pass: &mut wgpu::RenderPass<'_>, slot: usize) {
        let Some(draws) = self.shadow_draws.get(slot) else {
            return;
        };
        if draws.is_empty() {
            return;
        }
        let mut active_ds: Option<bool> = None;
        for d in draws {
            let Some(uploaded) = self.dags.get(&d.dag_id) else {
                continue;
            };
            if uploaded.shadow_index_count == 0 {
                continue;
            }
            if active_ds != Some(d.double_sided) {
                pass.set_pipeline(self.shadow_pipeline(d.double_sided));
                active_ds = Some(d.double_sided);
            }
            pass.set_bind_group(0, &self.depth_bg, &[d.depth_uniform_offset]);
            pass.set_vertex_buffer(0, uploaded.vertex_buf.slice(..));
            pass.set_index_buffer(
                uploaded.shadow_index_buf.slice(..),
                wgpu::IndexFormat::Uint32,
            );
            pass.draw_indexed(0..uploaded.shadow_index_count, 0, 0..1);
        }
    }

    /// Draws solid opaque meshlet clusters into the camera depth pre-pass.
    pub(crate) fn draw_depth_prepass(&self, pass: &mut wgpu::RenderPass<'_>) {
        let mut active_ds: Option<bool> = None;
        for d in &self.opaque_draws {
            if !d.solid_opaque || d.use_visbuf {
                continue;
            }
            let Some(uploaded) = self.dags.get(&d.dag_id) else {
                continue;
            };
            let ds = d.pipeline_key.double_sided;
            if active_ds != Some(ds) {
                pass.set_pipeline(self.prepass_pipeline(ds));
                active_ds = Some(ds);
            }
            pass.set_bind_group(0, &self.depth_bg, &[d.depth_uniform_offset]);
            pass.set_vertex_buffer(0, uploaded.vertex_buf.slice(..));

            #[cfg(feature = "compute")]
            if let (Some(slot_idx), Some(culler)) = (d.gpu_slot, self.gpu_culler.as_ref())
                && let Some(gslot) = culler.slots.get(slot_idx)
            {
                pass.set_index_buffer(gslot.early_index_buf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed_indirect(&gslot.ctrl_buf, cull_gpu::EARLY_INDIRECT_OFFSET);
                continue;
            }

            if let Some(cslot) = d.cpu_slot
                && let Some(cbuf) = self.cpu_buffers.get(cslot)
                && cbuf.index_count > 0
            {
                pass.set_index_buffer(cbuf.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..cbuf.index_count, 0, 0..1);
            }
        }
        #[cfg(feature = "compute")]
        if let Some(inst) = self.instanced_culler.as_ref() {
            inst.draw_depth_prepass(&self.device, pass);
        }
    }

    /// Draws all prepared lit meshlet surfaces in the main color render pass.
    pub(crate) fn draw_lit<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'_>,
        resolve_mat_bg: impl Fn(usize) -> Option<&'a wgpu::BindGroup>,
    ) {
        if !self.has_draws() {
            return;
        }
        let Some((_, scene_bg)) = self.cached_lit_scene_bg.as_ref() else {
            return;
        };
        let default_mat_bg = self.shared.defaults.bind_group();
        let mut active_pipe: Option<(MeshPipelineKey, bool)> = None;

        for d in &self.opaque_draws {
            if d.use_visbuf {
                continue;
            }
            let Some(uploaded) = self.dags.get(&d.dag_id) else {
                continue;
            };
            let pkey = (d.pipeline_key, d.solid_opaque);
            if active_pipe != Some(pkey) {
                pass.set_pipeline(self.lit_pipeline(d.pipeline_key, d.solid_opaque));
                pass.set_bind_group(0, scene_bg, &[]);
                active_pipe = Some(pkey);
            }
            let mat_bg = if d.debug_cluster_colors {
                default_mat_bg
            } else {
                d.mat_tex_slot
                    .and_then(&resolve_mat_bg)
                    .unwrap_or(default_mat_bg)
            };
            pass.set_bind_group(1, mat_bg, &[]);
            pass.set_bind_group(2, &self.draw_bg, &[d.draw_uniform_offset]);
            pass.set_vertex_buffer(0, uploaded.vertex_buf.slice(..));

            #[cfg(feature = "compute")]
            if let (Some(slot_idx), Some(culler)) = (d.gpu_slot, self.gpu_culler.as_ref())
                && let Some(gslot) = culler.slots.get(slot_idx)
            {
                pass.set_index_buffer(gslot.early_index_buf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed_indirect(&gslot.ctrl_buf, cull_gpu::EARLY_INDIRECT_OFFSET);
                if gslot.two_phase_active {
                    pass.set_index_buffer(
                        gslot.late_index_buf.slice(..),
                        wgpu::IndexFormat::Uint32,
                    );
                    pass.draw_indexed_indirect(&gslot.ctrl_buf, cull_gpu::LATE_INDIRECT_OFFSET);
                }
                continue;
            }

            if let Some(cslot) = d.cpu_slot
                && let Some(cbuf) = self.cpu_buffers.get(cslot)
                && cbuf.index_count > 0
            {
                pass.set_index_buffer(cbuf.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..cbuf.index_count, 0, 0..1);
            }
        }
        #[cfg(feature = "compute")]
        if let Some(inst) = self.instanced_culler.as_ref() {
            inst.draw_lit(
                &self.device,
                pass,
                scene_bg,
                default_mat_bg,
                &resolve_mat_bg,
            );
        }
        if let Some(vb) = self.visbuf.as_ref() {
            vb.draw_resolve(pass, scene_bg, default_mat_bg, &resolve_mat_bg);
        }
    }
}
