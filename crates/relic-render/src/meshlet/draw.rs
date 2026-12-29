//! Per-frame draw preparation, CPU fallback cut upload, shadow/depth pre-pass stamping, and lit
//! PBR draw recording for [`super::MeshletPass`].

use glam::{Mat4, Quat, Vec3};
use relic_core::{Camera, MeshletCullParams, MeshletDag, MeshletVisibilityMode, select_dag_cut};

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
    pub visibility_mode: MeshletVisibilityMode,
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

    pub(in crate::meshlet) fn visbuf_for_item(
        &self,
        item_mode: MeshletVisibilityMode,
        solid_opaque: bool,
    ) -> bool {
        solid_opaque
            && self.supports_visibility_buffer()
            && (self.config.visibility_mode == MeshletVisibilityMode::VisibilityBuffer
                || item_mode == MeshletVisibilityMode::VisibilityBuffer)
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
        self.vis_staging.view_proj = cam_vp;
        let mut draw_cursor = 0_usize;
        let mut depth_cursor = 0_usize;
        #[cfg(feature = "compute")]
        let mut gpu_slot_cursor = 0_usize;
        #[cfg(feature = "compute")]
        let mut inst_slot_cursor = 0_usize;
        let mut cpu_slot_cursor = 0_usize;

        for item in items {
            if !item.instances.is_empty() {
                #[cfg(feature = "compute")]
                let draw_off = (draw_cursor as u64) * self.draw_uniform_stride;
                let cull_cam = item.cull_camera.unwrap_or(*camera);
                let cone_culled = !item.pipeline_key.double_sided;
                let use_visbuf = self.visbuf_for_item(item.visibility_mode, item.solid_opaque);

                #[cfg(feature = "compute")]
                if can_inst_gpu
                    && item.in_camera
                    && let Some(ic) = self.instanced_culler.as_mut()
                {
                    let mut draw_u = MeshletDrawUniforms {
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
                        use_visbuf,
                        item.mat_tex_slot,
                    );
                    ic.active_slot_count = inst_slot_cursor;
                    if use_visbuf {
                        let mat_tag = if item.debug_cluster_colors {
                            None
                        } else {
                            item.mat_tex_slot
                        };
                        let slot_plus_1 = mat_tag.map_or(0_u32, |s| (s as u32).saturating_add(1));
                        if !self.vis_staging.mat_slots.contains(&mat_tag) {
                            self.vis_staging.mat_slots.push(mat_tag);
                        }
                        let vis_draw_slot = self.vis_staging.draws.len() as u32;
                        draw_u.pad[0] = [
                            f32::from_bits(slot_plus_1),
                            f32::from_bits(u32::from(item.pipeline_key.double_sided)),
                            0.0,
                            0.0,
                        ];
                        self.vis_staging.draws.push(draw_u);
                        let inst_base = self.vis_staging.instances.len() as u32;
                        for raw_i in &ic.slots[sidx].packed_instances {
                            self.vis_staging.instances.push(*bytemuck::cast_ref(raw_i));
                        }
                        ic.slots[sidx].vis_inst_base = inst_base;
                        ic.slots[sidx].vis_draw_slot = vis_draw_slot;
                        self.vis_staging.needed_dags.push(item.dag.id());
                        if item.pipeline_key.double_sided {
                            self.vis_staging.has_back = true;
                        } else {
                            self.vis_staging.has_front = true;
                        }
                        self.vis_staging.use_indirect = true;
                        let pair_total = (item.instances.len() as u32)
                            .saturating_mul(item.dag.clusters.len() as u32);
                        self.vis_staging.max_gpu_emit =
                            self.vis_staging.max_gpu_emit.max(pair_total);
                        self.vis_staging.sum_gpu_emit =
                            self.vis_staging.sum_gpu_emit.saturating_add(pair_total);
                    }
                    continue;
                }

                // Deterministic CPU fallback for instanced meshlets on downlevel / non-compute.
                if item.in_camera {
                    let mat_tag = if item.debug_cluster_colors {
                        None
                    } else {
                        item.mat_tex_slot
                    };
                    let vis_draw_slot = if use_visbuf {
                        let slot_plus_1 = mat_tag.map_or(0_u32, |s| (s as u32).saturating_add(1));
                        if !self.vis_staging.mat_slots.contains(&mat_tag) {
                            self.vis_staging.mat_slots.push(mat_tag);
                        }
                        let mut draw_u = MeshletDrawUniforms {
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
                        draw_u.pad[0] = [
                            f32::from_bits(slot_plus_1),
                            f32::from_bits(u32::from(item.pipeline_key.double_sided)),
                            0.0,
                            0.0,
                        ];
                        let s = self.vis_staging.draws.len() as u32;
                        self.vis_staging.draws.push(draw_u);
                        self.vis_staging.needed_dags.push(item.dag.id());
                        s
                    } else {
                        0
                    };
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
                        self.last_cpu_only_stats.accumulate(cpu_cut.stats);
                        if cpu_cut.visible_clusters.is_empty() {
                            continue;
                        }
                        if use_visbuf {
                            let inst_idx = self.vis_staging.instances.len() as u32;
                            self.vis_staging.instances.push([
                                pos.x,
                                pos.y,
                                pos.z,
                                scale.x,
                                scale.y,
                                scale.z,
                                1.0,
                                0.0,
                                rot.x,
                                rot.y,
                                rot.z,
                                rot.w,
                                inst.color[0],
                                inst.color[1],
                                inst.color[2],
                                1.0,
                            ]);
                            for &cid in &cpu_cut.visible_clusters {
                                if let Some(c) = item.dag.clusters.get(cid as usize) {
                                    self.vis_staging.cpu_pairs.push(
                                        super::types::PendingCpuVisPair {
                                            dag_id: item.dag.id(),
                                            idx_off: c.index_offset,
                                            inst_idx,
                                            tri_count: c.triangle_count,
                                            draw_slot: vis_draw_slot,
                                            double_sided: item.pipeline_key.double_sided,
                                        },
                                    );
                                }
                            }
                            if item.pipeline_key.double_sided {
                                self.vis_staging.has_back = true;
                            } else {
                                self.vis_staging.has_front = true;
                            }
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
                            use_visbuf: false,
                            #[cfg(feature = "compute")]
                            vis_inst_idx: 0,
                            #[cfg(feature = "compute")]
                            vis_draw_slot: 0,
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
                self.last_cpu_only_stats.accumulate(cpu_cut.stats);
                let cidx = cpu_slot_cursor;
                cpu_slot_cursor += 1;
                self.upload_cpu_cut(queue, cidx, item.dag, &cpu_cut.visible_clusters);
                Some(cidx)
            } else {
                None
            };

            let use_visbuf = self.visbuf_for_item(item.visibility_mode, item.solid_opaque);
            let _vis_ids = if use_visbuf {
                let mat_tag = if item.debug_cluster_colors {
                    None
                } else {
                    item.mat_tex_slot
                };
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
                self.vis_staging.instances.push([
                    pos.x, pos.y, pos.z, scale.x, scale.y, scale.z, 1.0, 0.0, rot.x, rot.y, rot.z,
                    rot.w, 1.0, 1.0, 1.0, 1.0,
                ]);
                self.vis_staging.needed_dags.push(item.dag.id());
                if item.pipeline_key.double_sided {
                    self.vis_staging.has_back = true;
                } else {
                    self.vis_staging.has_front = true;
                }
                if gpu_slot.is_some() {
                    self.vis_staging.use_indirect = true;
                    let c_len = item.dag.clusters.len() as u32;
                    self.vis_staging.max_gpu_emit = self.vis_staging.max_gpu_emit.max(c_len);
                    self.vis_staging.sum_gpu_emit =
                        self.vis_staging.sum_gpu_emit.saturating_add(c_len);
                } else {
                    for &cid in &cpu_cut.visible_clusters {
                        if let Some(c) = item.dag.clusters.get(cid as usize) {
                            self.vis_staging
                                .cpu_pairs
                                .push(super::types::PendingCpuVisPair {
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
            } else {
                (0, 0)
            };

            self.opaque_draws.push(PreparedMeshletDraw {
                dag_id: item.dag.id(),
                draw_uniform_offset: draw_off as u32,
                depth_uniform_offset: cam_depth_off as u32,
                pipeline_key: item.pipeline_key,
                solid_opaque: item.solid_opaque,
                debug_cluster_colors: item.debug_cluster_colors,
                use_visbuf,
                #[cfg(feature = "compute")]
                vis_inst_idx: _vis_ids.0,
                #[cfg(feature = "compute")]
                vis_draw_slot: _vis_ids.1,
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

    /// Encodes the thin `R32Uint` visibility-buffer geometry pass when any solid opaque draw
    /// opted into [`MeshletVisibilityMode::VisibilityBuffer`].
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
            self.vis_staging.mat_slots.len().max(1),
        );
        vb.write_frame_buffers(
            queue,
            self.vis_staging.view_proj,
            bytemuck::cast_slice(&self.vis_staging.instances),
            bytemuck::cast_slice(&self.vis_staging.draws),
            &front_pairs,
            &back_pairs,
            self.vis_staging.use_indirect,
            self.vis_staging.mat_slots.clone(),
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
