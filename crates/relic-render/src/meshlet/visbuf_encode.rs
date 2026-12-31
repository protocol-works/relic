//! Per-frame buffer uploads, indirect pair emission, `R32Uint` visibility-buffer geometry pass
//! recording, `16×16` compute tile classification/shading dispatch, and color/depth resolve for
//! [`super::visbuf::VisBufferPass`].

#[cfg(feature = "compute")]
use std::collections::HashMap;

use relic_core::{GpuMeshletMaterial, MeshletVisDebugMode};

#[cfg(feature = "compute")]
use crate::mesh::SceneBindGroupKey;
#[cfg(feature = "compute")]
use crate::mesh::SharedMeshResources;

use super::types::MeshletDrawUniforms;
#[cfg(feature = "compute")]
use super::types::UploadedMeshletDag;
use super::visbuf::{
    INITIAL_DRAW_CAP, INITIAL_INSTANCE_CAP, INITIAL_MATERIAL_CAP, INITIAL_PAIR_HALF_CAP,
    MAX_CLUSTER_DRAW_VERTS, VisBufferPass, VisCameraUniforms, VisResolveUniforms,
};
#[cfg(feature = "compute")]
use super::visbuf::{VisEmitRequest, VisEmitUniforms};

fn bg_buf(binding: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buf.as_entire_binding(),
    }
}

impl VisBufferPass {
    pub(super) fn ensure_dynamic_caps(
        &mut self,
        device: &wgpu::Device,
        pair_half_needed: u32,
        inst_needed: u32,
        draw_needed: u32,
        mat_needed: u32,
        resolve_passes_needed: usize,
    ) {
        if pair_half_needed > self.pair_half_cap {
            self.pair_half_cap = pair_half_needed
                .next_power_of_two()
                .max(INITIAL_PAIR_HALF_CAP);
            self.pairs_buf = Self::alloc_storage(
                device,
                "relic-meshlet-visbuf-pairs",
                u64::from(self.pair_half_cap) * 2 * 16,
                wgpu::BufferUsages::COPY_DST,
            );
            self.invalidate_bgs();
        }
        if inst_needed > self.instances_cap {
            self.instances_cap = inst_needed.next_power_of_two().max(INITIAL_INSTANCE_CAP);
            self.instances_buf = Self::alloc_storage(
                device,
                "relic-meshlet-visbuf-instances",
                u64::from(self.instances_cap) * 64,
                wgpu::BufferUsages::COPY_DST,
            );
            self.invalidate_bgs();
        }
        if draw_needed > self.draws_cap {
            self.draws_cap = draw_needed.next_power_of_two().max(INITIAL_DRAW_CAP);
            self.draws_buf = Self::alloc_storage(
                device,
                "relic-meshlet-visbuf-draws",
                u64::from(self.draws_cap) * (std::mem::size_of::<MeshletDrawUniforms>() as u64),
                wgpu::BufferUsages::COPY_DST,
            );
            self.resolve_bg = None;
            #[cfg(feature = "compute")]
            if let Some(tg) = self.tile_gpu.as_mut() {
                tg.invalidate_bindings();
            }
        }
        if mat_needed > self.materials_cap {
            self.materials_cap = mat_needed.next_power_of_two().max(INITIAL_MATERIAL_CAP);
            self.materials_buf = Self::alloc_storage(
                device,
                "relic-meshlet-visbuf-materials",
                u64::from(self.materials_cap) * (std::mem::size_of::<GpuMeshletMaterial>() as u64),
                wgpu::BufferUsages::COPY_DST,
            );
            self.resolve_bg = None;
            #[cfg(feature = "compute")]
            if let Some(tg) = self.tile_gpu.as_mut() {
                tg.invalidate_bindings();
            }
        }
        if resolve_passes_needed > self.resolve_u_cap {
            self.resolve_u_cap = resolve_passes_needed.next_power_of_two().max(16);
            self.resolve_u_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("relic-meshlet-visbuf-resolve-u"),
                size: self.resolve_u_stride * (self.resolve_u_cap as u64),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.resolve_bg = None;
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "uploads visibility-buffer camera, instance, draw, material, pair, and resolve-filter buffers together"
    )]
    pub(super) fn write_frame_buffers(
        &mut self,
        queue: &wgpu::Queue,
        view_proj: [[f32; 4]; 4],
        instances_bytes: &[u8],
        draws_bytes: &[u8],
        materials: &[GpuMeshletMaterial],
        front_pairs: &[[u32; 4]],
        back_pairs: &[[u32; 4]],
        use_indirect: bool,
        mat_slots: Vec<Option<usize>>,
        debug_mode: MeshletVisDebugMode,
        has_front: bool,
        has_back: bool,
    ) {
        self.use_indirect = use_indirect;
        self.active_mat_slots = mat_slots;
        self.active_debug_mode = debug_mode;
        self.active_has_front = has_front;
        self.active_has_back = has_back;
        self.cpu_front_count = front_pairs.len() as u32;
        self.cpu_back_count = back_pairs.len() as u32;

        let cam_f = VisCameraUniforms {
            view_proj,
            pair_offset: [0, 0, 0, 0],
        };
        let cam_b = VisCameraUniforms {
            view_proj,
            pair_offset: [self.pair_half_cap, 0, 0, 0],
        };
        queue.write_buffer(&self.cam_buf_front, 0, bytemuck::bytes_of(&cam_f));
        queue.write_buffer(&self.cam_buf_back, 0, bytemuck::bytes_of(&cam_b));
        if !instances_bytes.is_empty() {
            queue.write_buffer(&self.instances_buf, 0, instances_bytes);
        }
        if !draws_bytes.is_empty() {
            queue.write_buffer(&self.draws_buf, 0, draws_bytes);
        }
        if materials.is_empty() {
            let fallback = [GpuMeshletMaterial::default()];
            self.active_material_count = 1;
            queue.write_buffer(&self.materials_buf, 0, bytemuck::cast_slice(&fallback));
        } else {
            self.active_material_count = materials.len() as u32;
            queue.write_buffer(&self.materials_buf, 0, bytemuck::cast_slice(materials));
        }
        if !front_pairs.is_empty() {
            queue.write_buffer(&self.pairs_buf, 0, bytemuck::cast_slice(front_pairs));
        }
        if !back_pairs.is_empty() {
            let off = u64::from(self.pair_half_cap) * 16;
            queue.write_buffer(&self.pairs_buf, off, bytemuck::cast_slice(back_pairs));
        }
        let init_ctrl: [u32; 8] = [
            MAX_CLUSTER_DRAW_VERTS,
            0,
            0,
            0,
            MAX_CLUSTER_DRAW_VERTS,
            0,
            0,
            0,
        ];
        queue.write_buffer(&self.ctrl_buf, 0, bytemuck::cast_slice(&init_ctrl));

        let filter_enabled = u32::from(self.active_mat_slots.len() > 1);
        let (wf, hf) = (
            self.target_size.0.max(1) as f32,
            self.target_size.1.max(1) as f32,
        );
        let pass_count = self.active_mat_slots.len().max(1);
        for i in 0..pass_count {
            let slot_tag = self
                .active_mat_slots
                .get(i)
                .copied()
                .flatten()
                .map_or(0_u32, |s| (s as u32).saturating_add(1));
            let ru = VisResolveUniforms {
                viewport: [wf, hf, 1.0 / wf, 1.0 / hf],
                filter_params: [
                    filter_enabled,
                    slot_tag,
                    self.active_debug_mode.as_u32(),
                    self.active_material_count.max(1),
                ],
            };
            queue.write_buffer(
                &self.resolve_u_buf,
                (i as u64) * self.resolve_u_stride,
                bytemuck::bytes_of(&ru),
            );
        }
    }

    #[cfg(feature = "compute")]
    pub(super) fn encode_emit_pairs(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dags: &HashMap<u64, UploadedMeshletDag>,
        requests: &[VisEmitRequest<'_>],
        max_dispatches_per_req: u32,
    ) {
        let (Some(bgl), Some(pipe)) = (self.emit_bgl.as_ref(), self.emit_pipeline.as_ref()) else {
            return;
        };
        if requests.is_empty() {
            return;
        }
        if requests.len() > self.emit_u_cap {
            self.emit_u_cap = requests.len().next_power_of_two().max(64);
            self.emit_u_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("relic-meshlet-visbuf-emit-u"),
                size: self.emit_u_stride * (self.emit_u_cap as u64),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let Some(u_buf) = self.emit_u_buf.as_ref() else {
            return;
        };
        let workgroups = max_dispatches_per_req.div_ceil(64).max(1);

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("relic-meshlet-visbuf-emit"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipe);
        for (i, req) in requests.iter().enumerate() {
            let Some(span) = self.arena_spans.get(&req.dag_id).copied() else {
                continue;
            };
            let Some(cluster_buf) = dags.get(&req.dag_id).and_then(|d| d.cluster_buf.as_ref())
            else {
                continue;
            };
            let eu = VisEmitUniforms {
                bases: [
                    span.idx_base,
                    span.vert_base,
                    req.inst_or_pair_base,
                    req.draw_slot,
                ],
                ctrl_info: [
                    req.src_pair_offset,
                    req.count_ctrl_word,
                    if req.double_sided {
                        self.pair_half_cap
                    } else {
                        0
                    },
                    self.pair_half_cap,
                ],
                mode: [
                    if req.double_sided { 4 } else { 0 },
                    u32::from(req.is_instanced),
                    0,
                    0,
                ],
            };
            let off = (i as u64) * self.emit_u_stride;
            queue.write_buffer(u_buf, off, bytemuck::bytes_of(&eu));
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-meshlet-visbuf-emit-bg"),
                layout: bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: u_buf,
                            offset: 0,
                            size: wgpu::BufferSize::new(
                                std::mem::size_of::<VisEmitUniforms>() as u64
                            ),
                        }),
                    },
                    bg_buf(1, cluster_buf),
                    bg_buf(2, req.src_pairs),
                    bg_buf(3, req.src_ctrl),
                    bg_buf(4, &self.pairs_buf),
                    bg_buf(5, &self.ctrl_buf),
                ],
            });
            pass.set_bind_group(0, &bg, &[off as u32]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
    }

    fn ensure_draw_bgs(&mut self, device: &wgpu::Device) {
        let make_geom = |cam_buf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-meshlet-visbuf-geom-bg"),
                layout: &self.geom_bgl,
                entries: &[
                    bg_buf(0, cam_buf),
                    bg_buf(1, &self.arena_verts),
                    bg_buf(2, &self.arena_indices),
                    bg_buf(3, &self.pairs_buf),
                    bg_buf(4, &self.instances_buf),
                ],
            })
        };
        if self.geom_bg_front.is_none() {
            self.geom_bg_front = Some(make_geom(&self.cam_buf_front));
        }
        if self.geom_bg_back.is_none() {
            self.geom_bg_back = Some(make_geom(&self.cam_buf_back));
        }
        if self.resolve_bg.is_none()
            && let Some(vis_view) = self.vis_view.as_ref()
        {
            self.resolve_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-meshlet-visbuf-resolve-bg"),
                layout: &self.resolve_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &self.resolve_u_buf,
                            offset: 0,
                            size: wgpu::BufferSize::new(
                                std::mem::size_of::<VisResolveUniforms>() as u64
                            ),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(vis_view),
                    },
                    bg_buf(2, &self.arena_verts),
                    bg_buf(3, &self.arena_indices),
                    bg_buf(4, &self.pairs_buf),
                    bg_buf(5, &self.instances_buf),
                    bg_buf(6, &self.draws_buf),
                    bg_buf(7, &self.materials_buf),
                ],
            }));
        }
    }

    pub(super) fn encode_geometry_pass(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        seed_depth: Option<&wgpu::TextureView>,
    ) {
        if !self.has_draws() {
            return;
        }
        self.ensure_draw_bgs(device);
        let (Some(vis_view), Some(vis_depth_view)) =
            (self.vis_view.as_ref(), self.vis_depth_view.as_ref())
        else {
            return;
        };
        let seeded = if let Some(src_depth) = seed_depth {
            let copy = self
                .depth_seed
                .get_or_insert_with(|| crate::depth_copy::SceneDepthCopy::new(device, 1));
            copy.copy_view_into(device, encoder, src_depth, vis_depth_view);
            true
        } else {
            false
        };

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-meshlet-visbuf-geom"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: vis_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: vis_depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: if seeded {
                        wgpu::LoadOp::Load
                    } else {
                        wgpu::LoadOp::Clear(1.0)
                    },
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        if self.active_has_front
            && let Some(bg) = self.geom_bg_front.as_ref()
        {
            pass.set_pipeline(&self.geom_pipe_front);
            pass.set_bind_group(0, bg, &[]);
            if self.use_indirect {
                pass.draw_indirect(&self.ctrl_buf, 0);
            } else if self.cpu_front_count > 0 {
                pass.draw(0..MAX_CLUSTER_DRAW_VERTS, 0..self.cpu_front_count);
            }
        }
        if self.active_has_back
            && let Some(bg) = self.geom_bg_back.as_ref()
        {
            pass.set_pipeline(&self.geom_pipe_back);
            pass.set_bind_group(0, bg, &[]);
            if self.use_indirect {
                pass.draw_indirect(&self.ctrl_buf, 16);
            } else if self.cpu_back_count > 0 {
                pass.draw(0..MAX_CLUSTER_DRAW_VERTS, 0..self.cpu_back_count);
            }
        }
    }

    #[cfg(feature = "compute")]
    pub(super) fn encode_tile_classify_and_shade(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        shared: &SharedMeshResources,
        scene_uniform_buf: &wgpu::Buffer,
        scene_key: Option<&SceneBindGroupKey>,
        run_compute_shade: bool,
    ) {
        if !self.has_draws() {
            return;
        }
        let (Some(tg), Some(vis_view), Some(vis_depth_view)) = (
            self.tile_gpu.as_mut(),
            self.vis_view.as_ref(),
            self.vis_depth_view.as_ref(),
        ) else {
            return;
        };
        tg.encode_classify_and_shade(
            device,
            queue,
            encoder,
            shared,
            scene_uniform_buf,
            scene_key,
            vis_view,
            vis_depth_view,
            &self.arena_verts,
            &self.arena_indices,
            &self.pairs_buf,
            &self.instances_buf,
            &self.draws_buf,
            &self.materials_buf,
            self.active_material_count,
            self.active_debug_mode,
            run_compute_shade,
        );
    }

    pub(super) fn draw_resolve<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'_>,
        scene_bg: &'a wgpu::BindGroup,
        default_mat_bg: &'a wgpu::BindGroup,
        resolve_mat_bg: &impl Fn(usize) -> Option<&'a wgpu::BindGroup>,
    ) {
        if !self.has_draws() {
            return;
        }
        #[cfg(feature = "compute")]
        if let Some(tg) = self.tile_gpu.as_ref()
            && tg.draw_composite(pass)
        {
            return;
        }

        let Some(rbg) = self.resolve_bg.as_ref() else {
            return;
        };
        pass.set_pipeline(&self.resolve_pipeline);
        pass.set_bind_group(0, scene_bg, &[]);
        if self.active_mat_slots.is_empty() {
            pass.set_bind_group(1, default_mat_bg, &[]);
            pass.set_bind_group(2, rbg, &[0]);
            pass.draw(0..3, 0..1);
            return;
        }
        for (i, &slot) in self.active_mat_slots.iter().enumerate() {
            let mat_bg = slot.and_then(resolve_mat_bg).unwrap_or(default_mat_bg);
            pass.set_bind_group(1, mat_bg, &[]);
            pass.set_bind_group(2, rbg, &[(i as u32) * (self.resolve_u_stride as u32)]);
            pass.draw(0..3, 0..1);
        }
    }
}
