//! Indirect (`draw_indexed_indirect`) drawing helpers on [`super::InstancedMeshPass`] for
//! GPU-driven compute frustum and Hi-Z occlusion culling (`--features compute`).

#[cfg(feature = "compute")]
use super::{
    ActiveMeshDrawState, InstancedMeshPass, LitPipelineLayoutKind, MeshColorMode, MeshDrawEncoder,
    MeshPipelineKey, OpaqueColorMode, lit_layout_kind,
};

pub(super) fn instance_buffer_usages(device: &wgpu::Device) -> wgpu::BufferUsages {
    #[cfg(feature = "compute")]
    if crate::supports_compute(device) {
        return wgpu::BufferUsages::VERTEX
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::STORAGE;
    }
    let _ = device;
    wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST
}

#[cfg(feature = "compute")]
impl InstancedMeshPass {
    #[expect(
        clippy::too_many_arguments,
        reason = "indirect mesh draw binds pipeline mode, scene/material/detail bind groups, compacted buffer(s), and indirect args explicitly"
    )]
    pub(crate) fn draw_detailed_indirect_with_state<'a, E: MeshDrawEncoder<'a>>(
        &'a self,
        pass: &mut E,
        key: MeshPipelineKey,
        mode: MeshColorMode,
        scene_bg_override: Option<&'a wgpu::BindGroup>,
        material_bg: Option<&'a wgpu::BindGroup>,
        detail_bg: Option<&'a wgpu::BindGroup>,
        early_instances: &'a wgpu::Buffer,
        late_instances: Option<&'a wgpu::Buffer>,
        indirect_args: &'a wgpu::Buffer,
        early_offset: wgpu::BufferAddress,
        late_offset: wgpu::BufferAddress,
        state: &mut ActiveMeshDrawState,
    ) {
        if self.count == 0 || self.index_count == 0 {
            return;
        }
        let scene_bg = scene_bg_override.unwrap_or_else(|| {
            if self.use_lit_scene_bg {
                self.cached_lit_scene_bg
                    .as_ref()
                    .map_or_else(|| self.default_scene_bg(), |(_, bg)| bg)
            } else {
                self.default_scene_bg()
            }
        });
        let resources = self.shared.resources();
        let next_layout = lit_layout_kind(key, mode.profile);

        if state.pipeline != Some((key, mode)) {
            let prev_layout = state
                .pipeline
                .map(|(prev_k, prev_m)| lit_layout_kind(prev_k, prev_m.profile));
            if prev_layout != Some(next_layout) {
                state.bg0_ptr = 0;
                state.bg1_ptr = 0;
                state.bg2_ptr = 0;
            }
            pass.set_mesh_pipeline(self.shared.pipeline_for_mode(key, mode));
            state.pipeline = Some((key, mode));
        }
        let bg0_ptr = std::ptr::from_ref(scene_bg) as usize;
        if state.bg0_ptr != bg0_ptr {
            pass.set_mesh_bind_group(0, scene_bg);
            state.bg0_ptr = bg0_ptr;
        }
        if next_layout != LitPipelineLayoutKind::LeanUntextured {
            let mat_bg = material_bg.unwrap_or_else(|| resources.defaults.bind_group());
            let bg1_ptr = std::ptr::from_ref(mat_bg) as usize;
            if state.bg1_ptr != bg1_ptr {
                pass.set_mesh_bind_group(1, mat_bg);
                state.bg1_ptr = bg1_ptr;
            }
            if next_layout == LitPipelineLayoutKind::Detail {
                let det_bg = detail_bg.unwrap_or_else(|| resources.no_detail_bind_group());
                let bg2_ptr = std::ptr::from_ref(det_bg) as usize;
                if state.bg2_ptr != bg2_ptr {
                    pass.set_mesh_bind_group(2, det_bg);
                    state.bg2_ptr = bg2_ptr;
                }
            }
        }
        pass.set_mesh_vertex_buffer(0, self.vertex_buf.slice(..));
        if next_layout != LitPipelineLayoutKind::LeanUntextured {
            let lightmap_uvs = self
                .lightmap_uv_buf
                .as_ref()
                .unwrap_or_else(|| resources.no_lightmap_uvs());
            pass.set_mesh_vertex_buffer(2, lightmap_uvs.slice(..));
        }
        pass.set_mesh_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
        pass.set_mesh_vertex_buffer(1, early_instances.slice(..));
        pass.draw_mesh_indexed_indirect(indirect_args, early_offset);
        if let Some(late_buf) = late_instances {
            // Phase-2 disoccluded survivors were not in the early depth pre-pass: shade and write
            // their depth directly in tile SRAM with `OpaqueColorMode::Solid` (`Less`, depth-write
            // on), avoiding an entire second full-screen MSAA depth pre-pass load/store.
            let late_mode = match mode.opaque {
                OpaqueColorMode::SolidAfterPrepass => {
                    MeshColorMode::new(OpaqueColorMode::Solid, mode.profile)
                }
                _ => mode,
            };
            if late_mode != mode {
                pass.set_mesh_pipeline(self.shared.pipeline_for_mode(key, late_mode));
                state.pipeline = Some((key, late_mode));
            }
            pass.set_mesh_vertex_buffer(1, late_buf.slice(..));
            pass.draw_mesh_indexed_indirect(indirect_args, late_offset);
        }
        // Invalidate `batch_ptr` because slot 1 was bound to the compacted buffer rather than
        // `self.instance_buf`.
        state.batch_ptr = 0;
    }

    /// Whole-draw GPU-culled indirect draw (`DrawIndexedIndirectArgs.instance_count = 0 | N`,
    /// `first_instance = 0`) binding `self.instance_buf[instance_range]` directly without copying
    /// instances.
    #[expect(
        clippy::too_many_arguments,
        reason = "whole-draw indirect helper binds pipeline mode, bind groups, instance sub-slice, and early/late indirect offsets explicitly"
    )]
    pub(crate) fn draw_detailed_indirect_slice_with_state<'a, E: MeshDrawEncoder<'a>>(
        &'a self,
        pass: &mut E,
        key: MeshPipelineKey,
        mode: MeshColorMode,
        scene_bg_override: Option<&'a wgpu::BindGroup>,
        material_bg: Option<&'a wgpu::BindGroup>,
        detail_bg: Option<&'a wgpu::BindGroup>,
        instance_range: std::ops::Range<u32>,
        indirect_args: &'a wgpu::Buffer,
        early_offset: wgpu::BufferAddress,
        late_offset: Option<wgpu::BufferAddress>,
        state: &mut ActiveMeshDrawState,
    ) {
        let start = instance_range.start.min(self.count);
        let end = instance_range.end.min(self.count);
        if start >= end || self.index_count == 0 {
            return;
        }
        let scene_bg = scene_bg_override.unwrap_or_else(|| {
            if self.use_lit_scene_bg {
                self.cached_lit_scene_bg
                    .as_ref()
                    .map_or_else(|| self.default_scene_bg(), |(_, bg)| bg)
            } else {
                self.default_scene_bg()
            }
        });
        let resources = self.shared.resources();
        let next_layout = lit_layout_kind(key, mode.profile);

        if state.pipeline != Some((key, mode)) {
            let prev_layout = state
                .pipeline
                .map(|(prev_k, prev_m)| lit_layout_kind(prev_k, prev_m.profile));
            if prev_layout != Some(next_layout) {
                state.bg0_ptr = 0;
                state.bg1_ptr = 0;
                state.bg2_ptr = 0;
            }
            pass.set_mesh_pipeline(self.shared.pipeline_for_mode(key, mode));
            state.pipeline = Some((key, mode));
        }
        let bg0_ptr = std::ptr::from_ref(scene_bg) as usize;
        if state.bg0_ptr != bg0_ptr {
            pass.set_mesh_bind_group(0, scene_bg);
            state.bg0_ptr = bg0_ptr;
        }
        if next_layout != LitPipelineLayoutKind::LeanUntextured {
            let mat_bg = material_bg.unwrap_or_else(|| resources.defaults.bind_group());
            let bg1_ptr = std::ptr::from_ref(mat_bg) as usize;
            if state.bg1_ptr != bg1_ptr {
                pass.set_mesh_bind_group(1, mat_bg);
                state.bg1_ptr = bg1_ptr;
            }
            if next_layout == LitPipelineLayoutKind::Detail {
                let det_bg = detail_bg.unwrap_or_else(|| resources.no_detail_bind_group());
                let bg2_ptr = std::ptr::from_ref(det_bg) as usize;
                if state.bg2_ptr != bg2_ptr {
                    pass.set_mesh_bind_group(2, det_bg);
                    state.bg2_ptr = bg2_ptr;
                }
            }
        }
        let stride = std::mem::size_of::<super::InstanceData>() as u64;
        pass.set_mesh_vertex_buffer(0, self.vertex_buf.slice(..));
        if next_layout != LitPipelineLayoutKind::LeanUntextured {
            let lightmap_uvs = self
                .lightmap_uv_buf
                .as_ref()
                .unwrap_or_else(|| resources.no_lightmap_uvs());
            pass.set_mesh_vertex_buffer(2, lightmap_uvs.slice(..));
        }
        pass.set_mesh_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
        pass.set_mesh_vertex_buffer(
            1,
            self.instance_buf
                .slice(u64::from(start) * stride..u64::from(end) * stride),
        );
        pass.draw_mesh_indexed_indirect(indirect_args, early_offset);
        if let Some(late_off) = late_offset {
            let late_mode = match mode.opaque {
                OpaqueColorMode::SolidAfterPrepass => {
                    MeshColorMode::new(OpaqueColorMode::Solid, mode.profile)
                }
                _ => mode,
            };
            if late_mode != mode {
                pass.set_mesh_pipeline(self.shared.pipeline_for_mode(key, late_mode));
                state.pipeline = Some((key, late_mode));
            }
            pass.draw_mesh_indexed_indirect(indirect_args, late_off);
        }
        state.batch_ptr = 0;
    }

    /// Draws GPU-compacted early (+ optional late) instances into an auxiliary `@group(0) + @group(1)`
    /// material G-buffer pass (`RestirDiPass`).
    #[expect(
        clippy::too_many_arguments,
        reason = "binds material bind group, compacted early/late buffers, indirect args, and deduplication trackers explicitly"
    )]
    pub(crate) fn draw_material_indirect_tracked(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        material_bg: Option<&wgpu::BindGroup>,
        early_instances: &wgpu::Buffer,
        late_instances: Option<&wgpu::Buffer>,
        indirect_args: &wgpu::Buffer,
        early_offset: wgpu::BufferAddress,
        late_offset: wgpu::BufferAddress,
        active_batch_ptr: &mut usize,
        active_mat_ptr: &mut usize,
    ) {
        if self.count == 0 || self.index_count == 0 {
            return;
        }
        let mat_bg = material_bg.unwrap_or_else(|| self.shared.resources().defaults.bind_group());
        let mat_ptr = std::ptr::from_ref(mat_bg) as usize;
        if *active_mat_ptr != mat_ptr {
            pass.set_bind_group(1, mat_bg, &[]);
            *active_mat_ptr = mat_ptr;
        }
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
        pass.set_vertex_buffer(1, early_instances.slice(..));
        pass.draw_indexed_indirect(indirect_args, early_offset);
        if let Some(late_buf) = late_instances {
            pass.set_vertex_buffer(1, late_buf.slice(..));
            pass.draw_indexed_indirect(indirect_args, late_offset);
        }
        *active_batch_ptr = 0;
    }

    /// Draws a whole-draw GPU-culled instance slice into an auxiliary `@group(0) + @group(1)`
    /// material G-buffer pass (`RestirDiPass`).
    pub(crate) fn draw_material_indirect_slice_tracked(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        material_bg: Option<&wgpu::BindGroup>,
        instance_range: std::ops::Range<u32>,
        indirect_args: &wgpu::Buffer,
        early_offset: wgpu::BufferAddress,
        late_offset: Option<wgpu::BufferAddress>,
        active_batch_ptr: &mut usize,
        active_mat_ptr: &mut usize,
    ) {
        let start = instance_range.start.min(self.count);
        let end = instance_range.end.min(self.count);
        if start >= end || self.index_count == 0 {
            return;
        }
        let mat_bg = material_bg.unwrap_or_else(|| self.shared.resources().defaults.bind_group());
        let mat_ptr = std::ptr::from_ref(mat_bg) as usize;
        if *active_mat_ptr != mat_ptr {
            pass.set_bind_group(1, mat_bg, &[]);
            *active_mat_ptr = mat_ptr;
        }
        let stride = std::mem::size_of::<super::InstanceData>() as u64;
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
        pass.set_vertex_buffer(
            1,
            self.instance_buf
                .slice(u64::from(start) * stride..u64::from(end) * stride),
        );
        pass.draw_indexed_indirect(indirect_args, early_offset);
        if let Some(late_off) = late_offset {
            pass.draw_indexed_indirect(indirect_args, late_off);
        }
        *active_batch_ptr = 0;
    }
}
