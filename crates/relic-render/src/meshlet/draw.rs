//! Per-frame draw preparation, CPU fallback cut upload, shadow/depth pre-pass stamping, and lit
//! PBR draw recording for [`super::MeshletPass`].

use glam::{Mat4, Quat, Vec3};
use relic_core::{Camera, MeshletCullParams, MeshletDag, select_dag_cut};

use crate::ibl::IblEnvironment;
use crate::irradiance_volume::LitFrameBindings;
use crate::mesh::{InstanceData, MeshPipelineKey, SceneLighting};
use crate::shadow::MAX_SHADOW_MAPS;

#[cfg(feature = "compute")]
use super::cull_gpu::{self, ClusterCullPhase};
use super::{
    CpuFallbackDrawBuffer, MeshletDepthUniforms, MeshletDrawUniforms, MeshletPass,
    PreparedMeshletDraw, PreparedMeshletShadowDraw,
};

pub(crate) struct MeshletPrepareItem<'a> {
    pub dag: &'a MeshletDag,
    pub material: &'a relic_core::StandardMaterial,
    pub world: Mat4,
    pub instances: &'a [relic_core::MeshletInstance],
    pub world_aabb: Option<relic_core::Aabb>,
    pub in_camera: bool,
    pub lod_error_threshold_px: f32,
    pub debug_cluster_colors: bool,
    pub cull_camera: Option<Camera>,
    pub receive_shadow: bool,
    pub cast_shadow: bool,
    pub frustum_culled: bool,
    pub pipeline_key: MeshPipelineKey,
    pub solid_opaque: bool,
    pub mat_tex_slot: Option<usize>,
}

fn decompose_trs(world: Mat4) -> (Vec3, Quat, Vec3) {
    let c0 = world.x_axis.truncate();
    let c1 = world.y_axis.truncate();
    let c2 = world.z_axis.truncate();
    let det = c0.dot(c1.cross(c2));
    if !det.is_finite() || det.abs() <= 1e-18 {
        return (Vec3::ZERO, Quat::IDENTITY, world.w_axis.truncate());
    }
    world.to_scale_rotation_translation()
}

impl MeshletPass {
    fn upload_cpu_cut(&mut self, queue: &wgpu::Queue, slot: usize, dag: &MeshletDag, cids: &[u32]) {
        let mut packed: Vec<u32> = Vec::with_capacity(cids.len() * 192);
        for &cid in cids {
            if let Some(c) = dag.clusters.get(cid as usize) {
                let s = c.index_offset as usize;
                let e = s + (c.triangle_count as usize) * 3;
                if let Some(slice) = dag.indices.get(s..e) {
                    packed.extend_from_slice(slice);
                }
            }
        }
        let index_count = packed.len() as u32;
        if packed.is_empty() {
            packed.push(0);
        }
        let req_cap = packed.len() as u32;
        if slot >= self.cpu_buffers.len() {
            let cap = req_cap.max(384).next_power_of_two();
            let index_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("relic-meshlet-cpu-cut-indices"),
                size: u64::from(cap) * 4,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.cpu_buffers.push(CpuFallbackDrawBuffer {
                index_buf,
                capacity: cap,
                index_count: 0,
            });
        }
        let entry = &mut self.cpu_buffers[slot];
        if req_cap > entry.capacity {
            entry.capacity = req_cap.next_power_of_two();
            entry.index_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("relic-meshlet-cpu-cut-indices"),
                size: u64::from(entry.capacity) * 4,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        entry.index_count = index_count;
        if index_count > 0 {
            queue.write_buffer(&entry.index_buf, 0, bytemuck::cast_slice(&packed));
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "prepares shared scene lighting bind group, per-draw uniforms, shadow tiles, and CPU/GPU cluster cuts"
    )]
    pub(crate) fn prepare_scene_draws(
        &mut self,
        queue: &wgpu::Queue,
        uploader: &mut crate::upload::BufferUploader<'_>,
        camera: &Camera,
        right_camera: Option<&Camera>,
        lighting: &SceneLighting,
        lit: &LitFrameBindings,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        ibl_env: Option<&IblEnvironment>,
        grab_view: Option<&wgpu::TextureView>,
        viewport_height: f32,
        use_gpu_cull: bool,
        items: &[MeshletPrepareItem<'_>],
        shadow_frustums: &[relic_core::Frustum],
        shadow_is_octa: &[bool; MAX_SHADOW_MAPS],
    ) {
        self.clear_frame();
        if items.is_empty() {
            return;
        }

        self.frame_bindings = lit.clone();
        let _ = self.shared.update_lit_scene_bg_with_right(
            &self.device,
            uploader,
            &self.scene_uniform_buf,
            &mut self.cached_lit_scene_bg,
            camera,
            right_camera,
            lighting,
            shadow_view,
            shadow_sampler,
            ibl_env,
            grab_view,
            &self.frame_bindings,
        );

        let shadow_slots = shadow_frustums.len().min(MAX_SHADOW_MAPS);
        let can_gpu_cull = use_gpu_cull && self.supports_gpu_cull();
        #[cfg(feature = "compute")]
        let can_inst_gpu = can_gpu_cull && self.instanced_culler.is_some();
        #[cfg(not(feature = "compute"))]
        let can_inst_gpu = false;

        let total_draws: usize = items
            .iter()
            .map(|it| {
                if it.instances.is_empty() || can_inst_gpu {
                    1
                } else {
                    it.instances.len()
                }
            })
            .sum();
        self.ensure_draw_uniform_capacity(total_draws);
        self.ensure_depth_uniform_capacity(total_draws * (1 + shadow_slots));

        self.used_gpu_cull_last_frame = can_gpu_cull;

        let cam_vp = camera.view_proj().to_cols_array_2d();
        let mut draw_cursor = 0_usize;
        let mut depth_cursor = 0_usize;
        #[cfg(feature = "compute")]
        let mut gpu_slot_cursor = 0_usize;
        #[cfg(feature = "compute")]
        let mut inst_slot_cursor = 0_usize;
        let mut cpu_slot_cursor = 0_usize;

        for item in items {
            if !item.instances.is_empty() {
                let draw_off = (draw_cursor as u64) * self.draw_uniform_stride;
                let cull_cam = item.cull_camera.unwrap_or(*camera);
                let cone_culled = !item.pipeline_key.double_sided;

                #[cfg(feature = "compute")]
                if can_inst_gpu
                    && item.in_camera
                    && let Some(ic) = self.instanced_culler.as_mut()
                {
                    let draw_u = MeshletDrawUniforms {
                        instance: InstanceData::for_material(
                            item.material,
                            item.receive_shadow,
                            Vec3::ZERO,
                            (Vec3::ONE, Vec3::ONE),
                            Quat::IDENTITY,
                        ),
                        debug_flags: [
                            if item.debug_cluster_colors { 1.0 } else { 0.0 },
                            0.0,
                            0.0,
                            0.0,
                        ],
                        pad: [[0.0; 4]; 3],
                    };
                    uploader.write_buffer(
                        &self.draw_uniform_buf,
                        draw_off,
                        bytemuck::bytes_of(&draw_u),
                    );
                    draw_cursor += 1;

                    let sidx = inst_slot_cursor;
                    inst_slot_cursor += 1;
                    ic.prepare_slot(
                        &self.device,
                        queue,
                        sidx,
                        item.dag.id(),
                        item.dag.clusters.len() as u32,
                        item.world,
                        item.instances,
                        camera,
                        &cull_cam,
                        viewport_height,
                        item.lod_error_threshold_px,
                        item.frustum_culled,
                        cone_culled,
                        draw_off as u32,
                        item.pipeline_key,
                        item.solid_opaque,
                        item.debug_cluster_colors,
                        item.mat_tex_slot,
                    );
                    ic.active_slot_count = inst_slot_cursor;
                    continue;
                }

                // Deterministic CPU fallback for instanced meshlets on downlevel / non-compute.
                if item.in_camera {
                    for inst in item.instances {
                        let inst_world = item.world * inst.transform.local_matrix();
                        let (scale, rot, pos) = decompose_trs(inst_world);
                        let mut mat = *item.material;
                        mat.color = [
                            mat.color[0] * inst.color[0],
                            mat.color[1] * inst.color[1],
                            mat.color[2] * inst.color[2],
                        ];
                        let inst_draw_off = (draw_cursor as u64) * self.draw_uniform_stride;
                        let draw_u = MeshletDrawUniforms {
                            instance: InstanceData::for_material(
                                &mat,
                                item.receive_shadow,
                                pos,
                                (scale, Vec3::ONE),
                                rot,
                            ),
                            debug_flags: [
                                if item.debug_cluster_colors { 1.0 } else { 0.0 },
                                0.0,
                                0.0,
                                0.0,
                            ],
                            pad: [[0.0; 4]; 3],
                        };
                        uploader.write_buffer(
                            &self.draw_uniform_buf,
                            inst_draw_off,
                            bytemuck::bytes_of(&draw_u),
                        );
                        draw_cursor += 1;

                        let cam_depth_u = MeshletDepthUniforms {
                            view_proj: cam_vp,
                            pos_scale_x: [pos.x, pos.y, pos.z, scale.x],
                            scale_yz_pad: [scale.y, scale.z, 0.0, 0.0],
                            rotation: rot.to_array(),
                        };
                        let cam_depth_off = (depth_cursor as u64) * self.depth_uniform_stride;
                        uploader.write_buffer(
                            &self.depth_uniform_buf,
                            cam_depth_off,
                            bytemuck::bytes_of(&cam_depth_u),
                        );
                        depth_cursor += 1;

                        let cpu_params = MeshletCullParams::new(
                            inst_world,
                            cull_cam,
                            viewport_height,
                            item.lod_error_threshold_px,
                        )
                        .with_frustum_cull(item.frustum_culled)
                        .with_backface_cone_cull(cone_culled);
                        let cpu_cut = select_dag_cut(item.dag, &cpu_params);
                        self.last_stats.accumulate(cpu_cut.stats);
                        if cpu_cut.visible_clusters.is_empty() {
                            continue;
                        }
                        let cidx = cpu_slot_cursor;
                        cpu_slot_cursor += 1;
                        self.upload_cpu_cut(queue, cidx, item.dag, &cpu_cut.visible_clusters);
                        self.opaque_draws.push(PreparedMeshletDraw {
                            dag_id: item.dag.id(),
                            draw_uniform_offset: inst_draw_off as u32,
                            depth_uniform_offset: cam_depth_off as u32,
                            pipeline_key: item.pipeline_key,
                            solid_opaque: item.solid_opaque,
                            debug_cluster_colors: item.debug_cluster_colors,
                            mat_tex_slot: item.mat_tex_slot,
                            #[cfg(feature = "compute")]
                            gpu_slot: None,
                            cpu_slot: Some(cidx),
                        });
                    }
                }
                continue;
            }

            let draw_idx = draw_cursor;
            draw_cursor += 1;
            let (scale, rot, pos) = decompose_trs(item.world);
            let draw_u = MeshletDrawUniforms {
                instance: InstanceData::for_material(
                    item.material,
                    item.receive_shadow,
                    pos,
                    (scale, Vec3::ONE),
                    rot,
                ),
                debug_flags: [
                    if item.debug_cluster_colors { 1.0 } else { 0.0 },
                    0.0,
                    0.0,
                    0.0,
                ],
                pad: [[0.0; 4]; 3],
            };
            let draw_off = (draw_idx as u64) * self.draw_uniform_stride;
            uploader.write_buffer(
                &self.draw_uniform_buf,
                draw_off,
                bytemuck::bytes_of(&draw_u),
            );

            let cam_depth_u = MeshletDepthUniforms {
                view_proj: cam_vp,
                pos_scale_x: [pos.x, pos.y, pos.z, scale.x],
                scale_yz_pad: [scale.y, scale.z, 0.0, 0.0],
                rotation: rot.to_array(),
            };
            let cam_depth_off = (depth_cursor as u64) * self.depth_uniform_stride;
            uploader.write_buffer(
                &self.depth_uniform_buf,
                cam_depth_off,
                bytemuck::bytes_of(&cam_depth_u),
            );
            depth_cursor += 1;

            if item.cast_shadow && item.solid_opaque {
                for slot in 0..shadow_slots {
                    if shadow_is_octa[slot] {
                        continue;
                    }
                    if let Some(wb) = item.world_aabb
                        && item.frustum_culled
                        && !shadow_frustums[slot].intersects_aabb(&wb)
                    {
                        continue;
                    }
                    let sh_u = MeshletDepthUniforms {
                        view_proj: lighting.shadows[slot].light_view_proj,
                        pos_scale_x: [pos.x, pos.y, pos.z, scale.x],
                        scale_yz_pad: [scale.y, scale.z, 0.0, 0.0],
                        rotation: rot.to_array(),
                    };
                    let sh_off = (depth_cursor as u64) * self.depth_uniform_stride;
                    uploader.write_buffer(
                        &self.depth_uniform_buf,
                        sh_off,
                        bytemuck::bytes_of(&sh_u),
                    );
                    self.shadow_draws[slot].push(PreparedMeshletShadowDraw {
                        dag_id: item.dag.id(),
                        depth_uniform_offset: sh_off as u32,
                        double_sided: item.pipeline_key.double_sided,
                    });
                    depth_cursor += 1;
                }
            }

            if !item.in_camera {
                continue;
            }

            let cull_cam = item.cull_camera.unwrap_or(*camera);
            let cone_culled = !item.pipeline_key.double_sided;

            let cpu_params = MeshletCullParams::new(
                item.world,
                cull_cam,
                viewport_height,
                item.lod_error_threshold_px,
            )
            .with_frustum_cull(item.frustum_culled)
            .with_backface_cone_cull(cone_culled);
            let cpu_cut = select_dag_cut(item.dag, &cpu_params);
            self.last_stats.accumulate(cpu_cut.stats);

            #[cfg(feature = "compute")]
            let gpu_slot = if can_gpu_cull && let Some(culler) = self.gpu_culler.as_mut() {
                let sidx = gpu_slot_cursor;
                gpu_slot_cursor += 1;
                culler.prepare_slot(
                    &self.device,
                    sidx,
                    item.dag.id(),
                    item.dag.clusters.len() as u32,
                    item.dag.indices.len() as u32,
                    item.world,
                    cull_cam,
                    viewport_height,
                    item.lod_error_threshold_px,
                    item.frustum_culled,
                    cone_culled,
                    item.cull_camera.is_some(),
                );
                culler.active_slot_count = gpu_slot_cursor;
                Some(sidx)
            } else {
                None
            };
            #[cfg(not(feature = "compute"))]
            let gpu_slot: Option<usize> = None;

            let cpu_slot = if gpu_slot.is_none() {
                let cidx = cpu_slot_cursor;
                cpu_slot_cursor += 1;
                self.upload_cpu_cut(queue, cidx, item.dag, &cpu_cut.visible_clusters);
                Some(cidx)
            } else {
                None
            };

            self.opaque_draws.push(PreparedMeshletDraw {
                dag_id: item.dag.id(),
                draw_uniform_offset: draw_off as u32,
                depth_uniform_offset: cam_depth_off as u32,
                pipeline_key: item.pipeline_key,
                solid_opaque: item.solid_opaque,
                debug_cluster_colors: item.debug_cluster_colors,
                mat_tex_slot: item.mat_tex_slot,
                #[cfg(feature = "compute")]
                gpu_slot,
                cpu_slot,
            });
        }
    }

    #[cfg(feature = "compute")]
    pub(crate) fn prior_hiz_valid(&self, dims: (u32, u32)) -> bool {
        self.gpu_culler
            .as_ref()
            .is_some_and(|c| c.prior_hiz_valid(dims))
    }

    #[cfg(feature = "compute")]
    pub(crate) fn any_frozen_cull(&self) -> bool {
        self.gpu_culler
            .as_ref()
            .is_some_and(cull_gpu::GpuMeshletCuller::any_frozen_cull)
    }

    #[cfg(feature = "compute")]
    pub(crate) fn encode_gpu_cull(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        phase: ClusterCullPhase,
        use_hiz: bool,
    ) {
        if let Some(culler) = self.gpu_culler.as_mut() {
            culler.encode_cull_phase(&self.device, queue, encoder, &self.dags, phase, use_hiz);
        }
        if matches!(
            phase,
            ClusterCullPhase::SinglePhase | ClusterCullPhase::TwoPhaseEarly
        ) && let Some(inst) = self.instanced_culler.as_mut()
        {
            inst.encode_cull(&self.device, encoder, &self.dags, &self.draw_uniform_buf);
        }
    }

    #[cfg(feature = "compute")]
    pub(crate) fn build_hiz_from_depth(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        depth_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        samples: u32,
        camera: &Camera,
    ) {
        if let Some(culler) = self.gpu_culler.as_mut() {
            culler.build_hiz_from_depth(
                &self.device,
                queue,
                encoder,
                depth_view,
                width,
                height,
                samples,
                camera,
            );
        }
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
            if !d.solid_opaque {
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
    }
}
