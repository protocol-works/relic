//! Per-frame draw preparation, unified [`GpuMeshletMaterial`] table assembly, CPU fallback cut
//! upload, shadow/depth pre-pass stamping, and lit PBR draw recording for [`super::MeshletPass`].

use glam::{Mat4, Quat, Vec3};
use relic_core::{
    Camera, GpuMeshletMaterial, MeshletCullParams, MeshletDag, MeshletVisDebugMode,
    MeshletVisibilityMode, select_dag_cut,
};

use crate::ibl::IblEnvironment;
use crate::irradiance_volume::LitFrameBindings;
use crate::mesh::{InstanceData, MeshPipelineKey, SceneLighting};
use crate::shadow::MAX_SHADOW_MAPS;

#[cfg(feature = "compute")]
use super::cull_gpu::{self, ClusterCullPhase};
use super::types::GpuVisInstance;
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
    pub debug_mode: MeshletVisDebugMode,
    pub material_index: Option<u32>,
    pub materials: &'a [GpuMeshletMaterial],
    pub cull_camera: Option<Camera>,
    pub receive_shadow: bool,
    pub cast_shadow: bool,
    pub frustum_culled: bool,
    pub visibility_mode: MeshletVisibilityMode,
    pub pipeline_key: MeshPipelineKey,
    pub solid_opaque: bool,
    pub mat_tex_slot: Option<usize>,
}

#[derive(Clone, Copy)]
struct ItemMatSpan {
    base: u32,
    len: u32,
    use_table: bool,
    eff_dbg: MeshletVisDebugMode,
}

impl ItemMatSpan {
    #[inline]
    fn resolve(self, local_idx: u32) -> u32 {
        self.base + local_idx.min(self.len.saturating_sub(1))
    }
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

    fn build_item_material_spans(&mut self, items: &[MeshletPrepareItem<'_>]) -> Vec<ItemMatSpan> {
        self.vis_staging.materials.clear();
        if !self.custom_materials.is_empty() {
            self.vis_staging
                .materials
                .extend_from_slice(&self.custom_materials);
        }
        let custom_len = self.custom_materials.len() as u32;
        self.vis_staging.debug_mode = self.config.debug_mode;

        let mut spans = Vec::with_capacity(items.len());
        for item in items {
            let eff_dbg = if self.config.debug_mode != MeshletVisDebugMode::Shaded {
                self.config.debug_mode
            } else if item.debug_mode != MeshletVisDebugMode::Shaded {
                item.debug_mode
            } else if item.debug_cluster_colors {
                MeshletVisDebugMode::Clusters
            } else {
                MeshletVisDebugMode::Shaded
            };
            if eff_dbg != MeshletVisDebugMode::Shaded
                && self.vis_staging.debug_mode == MeshletVisDebugMode::Shaded
            {
                self.vis_staging.debug_mode = eff_dbg;
            }
            let has_custom_tex =
                eff_dbg == MeshletVisDebugMode::Shaded && item.mat_tex_slot.is_some_and(|s| s > 0);
            if has_custom_tex && self.visbuf_for_item(item.visibility_mode, item.solid_opaque) {
                self.vis_staging.has_textured_draws = true;
            }

            let (base, len) = if !item.materials.is_empty() {
                let b = self.vis_staging.materials.len() as u32;
                self.vis_staging.materials.extend_from_slice(item.materials);
                (b, item.materials.len() as u32)
            } else if custom_len > 0
                && (item.material_index.is_some()
                    || item.instances.iter().any(|i| i.material_index > 0))
            {
                (0, custom_len)
            } else {
                let b = self.vis_staging.materials.len() as u32;
                self.vis_staging
                    .materials
                    .push(GpuMeshletMaterial::from_standard_material(item.material));
                (b, 1)
            };
            spans.push(ItemMatSpan {
                base,
                len,
                use_table: !has_custom_tex,
                eff_dbg,
            });
        }
        if self.vis_staging.materials.is_empty() {
            self.vis_staging
                .materials
                .push(GpuMeshletMaterial::default());
        }
        spans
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

        let spans = self.build_item_material_spans(items);
        let total_mat_count = self.vis_staging.materials.len() as f32;
        #[cfg(feature = "compute")]
        if let Some(ic) = self.instanced_culler.as_mut() {
            ic.upload_materials(&self.device, queue, &self.vis_staging.materials);
        }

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

        for (item, &span) in items.iter().zip(&spans) {
            let dbg_active = span.eff_dbg != MeshletVisDebugMode::Shaded;
            let dbg_code = span.eff_dbg.as_u32() as f32;
            let use_tbl_f = if span.use_table { 1.0 } else { 0.0 };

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
                        debug_flags: [dbg_code, use_tbl_f, total_mat_count, 0.0],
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
                        |local| span.resolve(local),
                        camera,
                        &cull_cam,
                        viewport_height,
                        item.lod_error_threshold_px,
                        item.frustum_culled,
                        cone_culled,
                        draw_off as u32,
                        item.pipeline_key,
                        item.solid_opaque,
                        dbg_active,
                        use_visbuf,
                        item.mat_tex_slot,
                    );
                    ic.active_slot_count = inst_slot_cursor;
                    if use_visbuf {
                        let mat_tag = if dbg_active { None } else { item.mat_tex_slot };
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
                        self.vis_staging
                            .instances
                            .extend_from_slice(&ic.slots[sidx].packed_instances);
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

                if item.in_camera {
                    let mat_tag = if dbg_active { None } else { item.mat_tex_slot };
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
                            debug_flags: [dbg_code, use_tbl_f, 0.0, 0.0],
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
                        let resolved_midx = span.resolve(inst.material_index);
                        let gmat = self.vis_staging.materials[resolved_midx as usize];
                        let mut mat = if span.use_table
                            && (!item.materials.is_empty() || inst.material_index > 0)
                        {
                            gmat.to_standard_material()
                        } else {
                            *item.material
                        };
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
                            debug_flags: [dbg_code, use_tbl_f, gmat.material_class as f32, 0.0],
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
                            self.vis_staging.instances.push(GpuVisInstance {
                                pos_scale_x: [pos.x, pos.y, pos.z, scale.x],
                                scale_yz_max: [scale.y, scale.z, 1.0, 1.0],
                                rotation: rot.to_array(),
                                tint_rgb: inst.color,
                                material_index: resolved_midx,
                            });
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
                            debug_cluster_colors: dbg_active,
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
            let single_midx = span.resolve(item.material_index.unwrap_or(0));
            let single_gmat = self.vis_staging.materials[single_midx as usize];
            let std_override;
            let fwd_mat = if span.use_table
                && (!item.materials.is_empty() || item.material_index.is_some())
            {
                std_override = single_gmat.to_standard_material();
                &std_override
            } else {
                item.material
            };
            let draw_u = MeshletDrawUniforms {
                instance: InstanceData::for_material(
                    fwd_mat,
                    item.receive_shadow,
                    pos,
                    (scale, Vec3::ONE),
                    rot,
                ),
                debug_flags: [dbg_code, use_tbl_f, single_gmat.material_class as f32, 0.0],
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
                self.stage_single_visbuf_draw(
                    item,
                    draw_u,
                    (pos, scale, rot),
                    single_midx,
                    dbg_active,
                    gpu_slot.is_some(),
                    &cpu_cut.visible_clusters,
                )
            } else {
                (0, 0)
            };

            self.opaque_draws.push(PreparedMeshletDraw {
                dag_id: item.dag.id(),
                draw_uniform_offset: draw_off as u32,
                depth_uniform_offset: cam_depth_off as u32,
                pipeline_key: item.pipeline_key,
                solid_opaque: item.solid_opaque,
                debug_cluster_colors: dbg_active,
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
}
