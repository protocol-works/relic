//! Two-phase GPU compute cluster culler (`DAG LOD cut` + `6-plane frustum` + `normal-cone backface`
//! + `Hi-Z max-depth pyramid occlusion`) and indirect index-buffer compactor (`--features compute`).

use std::sync::atomic::AtomicU32;

use glam::{Mat4, Vec3};
use relic_core::{Camera, MeshletStats};

use crate::compute::{
    HiZPyramid, UNIFORM_RING_SLOTS, dynamic_uniform_entry, next_ring_offset, uniform_ring_stride,
};
use crate::context::supports_compute;

use super::cull_wgsl::{
    MESHLET_CULL_WGSL, MESHLET_PACK_WGSL, MeshletCullUniforms, MeshletPackUniforms,
    build_cull_uniforms, cameras_match,
};

/// Byte offset of `early` `DrawIndexedIndirectArgs` in [`GpuMeshletDrawSlot::ctrl_buf`].
pub(super) const EARLY_INDIRECT_OFFSET: wgpu::BufferAddress = 0;
/// Byte offset of `late` `DrawIndexedIndirectArgs` in [`GpuMeshletDrawSlot::ctrl_buf`].
pub(super) const LATE_INDIRECT_OFFSET: wgpu::BufferAddress = 32;
/// Byte offset of `early` `DispatchIndirectArgs` in [`GpuMeshletDrawSlot::ctrl_buf`].
const EARLY_DISPATCH_OFFSET: wgpu::BufferAddress = 64;
/// Byte offset of `late` `DispatchIndirectArgs` in [`GpuMeshletDrawSlot::ctrl_buf`].
const LATE_DISPATCH_OFFSET: wgpu::BufferAddress = 80;
/// Byte offset of the 7 `u32` [`MeshletStats`] counters in [`GpuMeshletDrawSlot::ctrl_buf`].
const STATS_BYTE_OFFSET: u64 = 96;
/// Total byte size of `ctrl_buf` (`32 × u32 = 128` bytes).
const CTRL_BUF_BYTES: u64 = 128;

/// Cluster culling execution mode in `cs_cull_clusters`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ClusterCullPhase {
    /// Single-phase cull (DAG cut + frustum + normal-cone + optional current-frame Hi-Z).
    SinglePhase = 0,
    /// Two-phase Phase 1 (Early): DAG cut + frustum + normal-cone + prior-frame Hi-Z (`prev_hiz`);
    /// clusters occluded by `prev_hiz` are queued into `phase2_candidates`.
    TwoPhaseEarly = 1,
    /// Two-phase Phase 2 (Late Disocclusion): tests `phase2_candidates` against current-frame
    /// `cur_hiz`, emitting newly disoccluded clusters into `late_index_buf` and counting still-
    /// occluded clusters toward `culled_hiz`.
    TwoPhaseLate = 2,
}

/// Per-draw GPU indirect index & telemetry buffers reused across frames with zero allocations.
#[derive(Debug)]
pub(super) struct GpuMeshletDrawSlot {
    pub dag_id: u64,
    pub cluster_count: u32,
    pub cluster_capacity: u32,
    pub index_capacity: u32,
    pub early_index_buf: wgpu::Buffer,
    pub late_index_buf: wgpu::Buffer,
    pub work_buf: wgpu::Buffer,
    pub ctrl_buf: wgpu::Buffer,
    pub two_phase_active: bool,
    pub world: Mat4,
    pub cull_camera: Camera,
    pub viewport_height: f32,
    pub lod_error_threshold_px: f32,
    pub frustum_culled: bool,
    pub cone_culled: bool,
    pub uses_frozen_cull: bool,
}

impl GpuMeshletDrawSlot {
    fn new(device: &wgpu::Device, dag_id: u64, cluster_count: u32, max_indices: u32) -> Self {
        let cluster_capacity = cluster_count.max(64).next_power_of_two();
        let index_capacity = max_indices.max(384).next_power_of_two();
        let early_index_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-meshlet-early-indices"),
            size: u64::from(index_capacity) * 4,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let late_index_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-meshlet-late-indices"),
            size: u64::from(index_capacity) * 4,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let work_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-meshlet-cull-work"),
            size: u64::from(cluster_capacity) * 5 * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let ctrl_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-meshlet-indirect-ctrl"),
            size: CTRL_BUF_BYTES,
            usage: wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            dag_id,
            cluster_count,
            cluster_capacity,
            index_capacity,
            early_index_buf,
            late_index_buf,
            work_buf,
            ctrl_buf,
            two_phase_active: false,
            world: Mat4::IDENTITY,
            cull_camera: Camera::perspective(Vec3::Z, Vec3::ZERO, Vec3::Y, 1.0, 1.0, 0.1, 100.0),
            viewport_height: 720.0,
            lod_error_threshold_px: 1.5,
            frustum_culled: true,
            cone_culled: true,
            uses_frozen_cull: false,
        }
    }

    fn ensure_capacity(
        &mut self,
        device: &wgpu::Device,
        dag_id: u64,
        cluster_count: u32,
        max_indices: u32,
    ) {
        if cluster_count > self.cluster_capacity || max_indices > self.index_capacity {
            *self = Self::new(
                device,
                dag_id,
                cluster_count.max(self.cluster_capacity),
                max_indices.max(self.index_capacity),
            );
        } else {
            self.dag_id = dag_id;
            self.cluster_count = cluster_count;
        }
    }
}

/// GPU compute pipelines, uniform rings, `HiZPyramid`, and slot pool for meshlet cluster culling.
#[derive(Debug)]
pub(super) struct GpuMeshletCuller {
    cull_bgl: wgpu::BindGroupLayout,
    pack_bgl: wgpu::BindGroupLayout,
    cull_pipeline: wgpu::ComputePipeline,
    pack_pipeline: wgpu::ComputePipeline,
    cull_uniform_buf: wgpu::Buffer,
    cull_uniform_stride: u64,
    cull_cursor: AtomicU32,
    pack_uniform_buf: wgpu::Buffer,
    pack_uniform_stride: u64,
    pack_cursor: AtomicU32,
    ctrl_init_buf: wgpu::Buffer,
    ctrl_init_cursor: AtomicU32,
    dummy_hiz_view: wgpu::TextureView,
    pub hiz: Option<HiZPyramid>,
    pub hiz_camera: Option<Camera>,
    pub hiz_dims: Option<(u32, u32)>,
    pub slots: Vec<GpuMeshletDrawSlot>,
    pub active_slot_count: usize,
}

impl GpuMeshletCuller {
    pub(super) fn is_supported(device: &wgpu::Device) -> bool {
        let lim = device.limits();
        supports_compute(device)
            && lim.max_storage_buffers_per_shader_stage >= 4
            && lim.max_compute_workgroup_size_x >= 128
            && lim.max_compute_invocations_per_workgroup >= 128
    }

    pub(super) fn try_new(device: &wgpu::Device) -> Option<Self> {
        if !Self::is_supported(device) {
            return None;
        }
        let storage_entry = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let cull_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-meshlet-cull-bgl"),
            entries: &[
                dynamic_uniform_entry(
                    0,
                    wgpu::ShaderStages::COMPUTE,
                    std::mem::size_of::<MeshletCullUniforms>(),
                ),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pack_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-meshlet-pack-bgl"),
            entries: &[
                dynamic_uniform_entry(
                    0,
                    wgpu::ShaderStages::COMPUTE,
                    std::mem::size_of::<MeshletPackUniforms>(),
                ),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
            ],
        });

        let cull_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-meshlet-cull-wgsl"),
            source: wgpu::ShaderSource::Wgsl(MESHLET_CULL_WGSL.into()),
        });
        let cull_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-meshlet-cull-pl"),
            bind_group_layouts: &[Some(&cull_bgl)],
            immediate_size: 0,
        });
        let cull_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("relic-meshlet-cull-pipe"),
            layout: Some(&cull_layout),
            module: &cull_module,
            entry_point: Some("cs_cull_clusters"),
            compilation_options: Default::default(),
            cache: None,
        });

        let pack_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-meshlet-pack-wgsl"),
            source: wgpu::ShaderSource::Wgsl(MESHLET_PACK_WGSL.into()),
        });
        let pack_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-meshlet-pack-pl"),
            bind_group_layouts: &[Some(&pack_bgl)],
            immediate_size: 0,
        });
        let pack_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("relic-meshlet-pack-pipe"),
            layout: Some(&pack_layout),
            module: &pack_module,
            entry_point: Some("cs_pack_indices"),
            compilation_options: Default::default(),
            cache: None,
        });

        let cull_uniform_stride =
            uniform_ring_stride(device, std::mem::size_of::<MeshletCullUniforms>());
        let cull_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-meshlet-cull-uniforms"),
            size: cull_uniform_stride * u64::from(UNIFORM_RING_SLOTS),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pack_uniform_stride =
            uniform_ring_stride(device, std::mem::size_of::<MeshletPackUniforms>());
        let pack_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-meshlet-pack-uniforms"),
            size: pack_uniform_stride * u64::from(UNIFORM_RING_SLOTS),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ctrl_init_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-meshlet-ctrl-init-ring"),
            size: CTRL_BUF_BYTES * u64::from(UNIFORM_RING_SLOTS),
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let dummy_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-meshlet-dummy-hiz"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dummy_hiz_view = dummy_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });

        Some(Self {
            cull_bgl,
            pack_bgl,
            cull_pipeline,
            pack_pipeline,
            cull_uniform_buf,
            cull_uniform_stride,
            cull_cursor: AtomicU32::new(0),
            pack_uniform_buf,
            pack_uniform_stride,
            pack_cursor: AtomicU32::new(0),
            ctrl_init_buf,
            ctrl_init_cursor: AtomicU32::new(0),
            dummy_hiz_view,
            hiz: HiZPyramid::try_new(device),
            hiz_camera: None,
            hiz_dims: None,
            slots: Vec::new(),
            active_slot_count: 0,
        })
    }

    pub(super) fn reset_history(&mut self) {
        self.hiz_camera = None;
        self.hiz_dims = None;
    }

    pub(super) fn prior_hiz_valid(&self, dims: (u32, u32)) -> bool {
        self.hiz_camera.is_some()
            && self.hiz_dims == Some(dims)
            && self
                .hiz
                .as_ref()
                .is_some_and(|h| h.source_dimensions() == Some(dims) && h.mip_count() > 0)
    }

    pub(super) fn any_frozen_cull(&self) -> bool {
        self.slots[..self.active_slot_count]
            .iter()
            .any(|s| s.uses_frozen_cull)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "allocates/reuses one pooled GPU indirect slot with its frame cull parameters"
    )]
    pub(super) fn prepare_slot(
        &mut self,
        device: &wgpu::Device,
        slot_idx: usize,
        dag_id: u64,
        cluster_count: u32,
        leaf_index_capacity: u32,
        world: Mat4,
        cull_camera: Camera,
        viewport_height: f32,
        lod_error_threshold_px: f32,
        frustum_culled: bool,
        cone_culled: bool,
        uses_frozen_cull: bool,
    ) {
        if slot_idx >= self.slots.len() {
            self.slots.push(GpuMeshletDrawSlot::new(
                device,
                dag_id,
                cluster_count,
                leaf_index_capacity,
            ));
        } else {
            self.slots[slot_idx].ensure_capacity(
                device,
                dag_id,
                cluster_count,
                leaf_index_capacity,
            );
        }
        let s = &mut self.slots[slot_idx];
        s.two_phase_active = false;
        s.world = world;
        s.cull_camera = cull_camera;
        s.viewport_height = viewport_height;
        s.lod_error_threshold_px = lod_error_threshold_px;
        s.frustum_culled = frustum_culled;
        s.cone_culled = cone_culled;
        s.uses_frozen_cull = uses_frozen_cull;
    }

    pub(super) fn build_hiz_from_depth(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        depth_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        samples: u32,
        camera: &Camera,
    ) {
        if self.any_frozen_cull() && self.hiz_camera.is_some() {
            return;
        }
        let Some(hiz) = self.hiz.as_mut() else {
            return;
        };
        hiz.encode(device, queue, encoder, depth_view, width, height, samples);
        self.hiz_camera = Some(*camera);
        self.hiz_dims = Some((width, height));
    }

    pub(super) fn encode_cull_phase(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dags: &std::collections::HashMap<u64, super::UploadedMeshletDag>,
        phase: ClusterCullPhase,
        use_hiz: bool,
    ) {
        if self.active_slot_count == 0 {
            return;
        }
        if phase != ClusterCullPhase::TwoPhaseLate {
            for slot in &mut self.slots[..self.active_slot_count] {
                slot.two_phase_active = phase == ClusterCullPhase::TwoPhaseEarly;
                let mut init = [0_u32; 32];
                init[1] = 1;
                init[9] = 1;
                init[17] = 1;
                init[18] = 1;
                init[21] = 1;
                init[22] = 1;
                init[24] = slot.cluster_count;
                let ring_off = u64::from(next_ring_offset(&self.ctrl_init_cursor, CTRL_BUF_BYTES));
                queue.write_buffer(&self.ctrl_init_buf, ring_off, bytemuck::bytes_of(&init));
                encoder.copy_buffer_to_buffer(
                    &self.ctrl_init_buf,
                    ring_off,
                    &slot.ctrl_buf,
                    0,
                    CTRL_BUF_BYTES,
                );
            }
        }

        let hiz_state = if use_hiz {
            self.hiz
                .as_ref()
                .zip(self.hiz_camera.as_ref())
                .and_then(|(hiz, cam)| {
                    let (sw, sh) = hiz.source_dimensions()?;
                    let view = hiz.array_view()?;
                    let mips = hiz.mip_count();
                    (mips > 0).then_some((view, cam, sw, sh, mips))
                })
        } else {
            None
        };

        let is_late = phase == ClusterCullPhase::TwoPhaseLate;
        let dispatch_off = if is_late {
            LATE_DISPATCH_OFFSET
        } else {
            EARLY_DISPATCH_OFFSET
        };
        let mut pack_dispatches: Vec<(usize, wgpu::BindGroup, u32)> =
            Vec::with_capacity(self.active_slot_count);

        // Pass A: `cs_cull_clusters` writes surviving cluster pairs into `work_buf` and indirect
        // dispatch/draw counts into `ctrl_buf`. Closing `cull_pass` before `pack_pass` guarantees a
        // full `STORAGE_READ_WRITE -> INDIRECT + STORAGE_READ` memory barrier on Metal/Vulkan/WebGPU.
        {
            let mut cull_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(match phase {
                    ClusterCullPhase::SinglePhase => "relic-meshlet-cull-1phase",
                    ClusterCullPhase::TwoPhaseEarly => "relic-meshlet-cull-early",
                    ClusterCullPhase::TwoPhaseLate => "relic-meshlet-cull-late",
                }),
                timestamp_writes: None,
            });
            cull_pass.set_pipeline(&self.cull_pipeline);

            for slot_idx in 0..self.active_slot_count {
                let slot = &self.slots[slot_idx];
                let Some(uploaded) = dags.get(&slot.dag_id) else {
                    continue;
                };
                let (Some(cluster_buf), Some(dag_index_buf)) = (
                    uploaded.cluster_buf.as_ref(),
                    uploaded.dag_index_buf.as_ref(),
                ) else {
                    continue;
                };
                if slot.cluster_count == 0 {
                    continue;
                }

                let slot_hiz = hiz_state.filter(|(_, hcam, _, _, _)| {
                    !slot.uses_frozen_cull || cameras_match(&slot.cull_camera, hcam)
                });
                let require_inside_screen = phase == ClusterCullPhase::TwoPhaseEarly;
                let cull_u = build_cull_uniforms(slot, phase, slot_hiz, require_inside_screen);
                let cull_off = next_ring_offset(&self.cull_cursor, self.cull_uniform_stride);
                queue.write_buffer(
                    &self.cull_uniform_buf,
                    u64::from(cull_off),
                    bytemuck::bytes_of(&cull_u),
                );

                let hiz_view = slot_hiz.map_or(&self.dummy_hiz_view, |(v, _, _, _, _)| v);
                let cull_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-meshlet-cull-bg"),
                    layout: &self.cull_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &self.cull_uniform_buf,
                                offset: 0,
                                size: wgpu::BufferSize::new(
                                    std::mem::size_of::<MeshletCullUniforms>() as u64,
                                ),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: cluster_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: slot.work_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: slot.ctrl_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(hiz_view),
                        },
                    ],
                });

                cull_pass.set_bind_group(0, &cull_bg, &[cull_off]);
                cull_pass.dispatch_workgroups(slot.cluster_count.div_ceil(64), 1, 1);

                let pack_u = MeshletPackUniforms {
                    params: [
                        if is_late {
                            slot.cluster_capacity * 2
                        } else {
                            0
                        },
                        if is_late { 31 } else { 23 },
                        slot.index_capacity,
                        0,
                    ],
                };
                let pack_off = next_ring_offset(&self.pack_cursor, self.pack_uniform_stride);
                queue.write_buffer(
                    &self.pack_uniform_buf,
                    u64::from(pack_off),
                    bytemuck::bytes_of(&pack_u),
                );

                let out_idx_buf = if is_late {
                    &slot.late_index_buf
                } else {
                    &slot.early_index_buf
                };
                let pack_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-meshlet-pack-bg"),
                    layout: &self.pack_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &self.pack_uniform_buf,
                                offset: 0,
                                size: wgpu::BufferSize::new(
                                    std::mem::size_of::<MeshletPackUniforms>() as u64,
                                ),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: dag_index_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: cluster_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: slot.work_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: out_idx_buf.as_entire_binding(),
                        },
                    ],
                });
                pack_dispatches.push((slot_idx, pack_bg, pack_off));
            }
        }

        // Pass B: indirect index compaction (`1` workgroup of `128` threads per surviving cluster).
        if !pack_dispatches.is_empty() {
            let mut pack_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(if is_late {
                    "relic-meshlet-pack-late"
                } else {
                    "relic-meshlet-pack-early"
                }),
                timestamp_writes: None,
            });
            pack_pass.set_pipeline(&self.pack_pipeline);
            for (slot_idx, pack_bg, pack_off) in &pack_dispatches {
                pack_pass.set_bind_group(0, pack_bg, &[*pack_off]);
                pack_pass
                    .dispatch_workgroups_indirect(&self.slots[*slot_idx].ctrl_buf, dispatch_off);
            }
        }
    }

    pub(super) fn read_stats(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<MeshletStats, crate::RenderError> {
        if self.active_slot_count == 0 {
            return Ok(MeshletStats::default());
        }
        let chunk_bytes = 32_u64;
        let total_bytes = (self.active_slot_count as u64) * chunk_bytes;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-meshlet-stats-readback"),
            size: total_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-meshlet-stats-copy"),
        });
        for (i, slot) in self.slots[..self.active_slot_count].iter().enumerate() {
            enc.copy_buffer_to_buffer(
                &slot.ctrl_buf,
                STATS_BYTE_OFFSET,
                &readback,
                (i as u64) * chunk_bytes,
                chunk_bytes,
            );
        }
        queue.submit([enc.finish()]);

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            #[expect(
                clippy::let_underscore_must_use,
                reason = "receiver outlives poll; send error cannot be acted on inside callback"
            )]
            let _ = tx.send(res);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| crate::RenderError::Readback(e.to_string()))?;
        rx.recv()
            .map_err(|e| crate::RenderError::Readback(e.to_string()))?
            .map_err(|e| crate::RenderError::Readback(e.to_string()))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| crate::RenderError::Readback(e.to_string()))?;
        let words: &[u32] = bytemuck::cast_slice(&mapped);
        let mut total = MeshletStats::default();
        for chunk in words.as_chunks::<8>().0 {
            total.accumulate(MeshletStats {
                total_clusters: chunk[0],
                drawn_clusters: chunk[1],
                drawn_triangles: chunk[2],
                culled_frustum: chunk[3],
                culled_cone: chunk[4],
                culled_lod: chunk[5],
                culled_hiz: chunk[6],
                ..MeshletStats::default()
            });
        }
        drop(mapped);
        readback.unmap();
        Ok(total)
    }
}
