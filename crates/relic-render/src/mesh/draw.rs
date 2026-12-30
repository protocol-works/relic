//! Draw recording helpers (`draw`, `draw_styled`, `draw_detailed_with_state`, `draw_wboit`, and
//! shadow-pass draw entry points) for [`super::InstancedMeshPass`].

use std::ops::Range;

use super::{
    ActiveMeshDrawState, InstancedMeshPass, LitPipelineLayoutKind, MeshColorMode, MeshDrawEncoder,
    MeshPipelineKey, lit_layout_kind,
};

impl InstancedMeshPass {
    /// Records an opaque, untextured instanced draw of all uploaded instances (`0..self.count()`).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_styled(pass, MeshPipelineKey::OPAQUE, None, 0..self.count);
    }

    /// Records an instanced draw for `instance_range` using pipeline permutation `key` and
    /// optional `@group(1)` `material_bg` (`None` binds the `1 × 1` fallback textures).
    pub fn draw_styled(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        key: MeshPipelineKey,
        material_bg: Option<&wgpu::BindGroup>,
        instance_range: Range<u32>,
    ) {
        self.draw_detailed(pass, key, material_bg, None, instance_range);
    }

    /// [`Self::draw_styled`] that also binds the `@group(2)` surface detail `detail_bg` when
    /// `key` reads it (`None` binds detail with both layers off).
    pub(crate) fn draw_detailed(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        key: MeshPipelineKey,
        material_bg: Option<&wgpu::BindGroup>,
        detail_bg: Option<&wgpu::BindGroup>,
        instance_range: Range<u32>,
    ) {
        let mut state = ActiveMeshDrawState::default();
        self.draw_detailed_with_state(
            pass,
            key,
            MeshColorMode::STANDARD,
            None,
            material_bg,
            detail_bg,
            instance_range,
            &mut state,
        );
    }

    pub(crate) fn draw_detailed_with_state<'a, E: MeshDrawEncoder<'a>>(
        &'a self,
        pass: &mut E,
        key: MeshPipelineKey,
        mode: MeshColorMode,
        scene_bg_override: Option<&'a wgpu::BindGroup>,
        material_bg: Option<&'a wgpu::BindGroup>,
        detail_bg: Option<&'a wgpu::BindGroup>,
        instance_range: Range<u32>,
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
                if prev_layout == Some(LitPipelineLayoutKind::LeanUntextured) {
                    state.batch_ptr = 0;
                }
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
        let batch_ptr = std::ptr::from_ref(self) as usize;
        if state.batch_ptr != batch_ptr {
            pass.set_mesh_vertex_buffer(0, self.vertex_buf.slice(..));
            pass.set_mesh_vertex_buffer(1, self.instance_buf.slice(..));
            if next_layout != LitPipelineLayoutKind::LeanUntextured {
                let lightmap_uvs = self
                    .lightmap_uv_buf
                    .as_ref()
                    .unwrap_or_else(|| resources.no_lightmap_uvs());
                pass.set_mesh_vertex_buffer(2, lightmap_uvs.slice(..));
            }
            pass.set_mesh_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
            state.batch_ptr = batch_ptr;
        }
        pass.draw_mesh_indexed(0..self.index_count, 0, start..end);
    }

    /// Records `instance_range` of this mesh batch into the WBOIT MRT accumulation pass.
    pub(crate) fn draw_wboit<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        pipeline: &'a wgpu::RenderPipeline,
        layout_kind: LitPipelineLayoutKind,
        scene_bg_override: Option<&'a wgpu::BindGroup>,
        material_bg: Option<&'a wgpu::BindGroup>,
        detail_bg: Option<&'a wgpu::BindGroup>,
        instance_range: Range<u32>,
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
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, scene_bg, &[]);
        if layout_kind != LitPipelineLayoutKind::LeanUntextured {
            let mat_bg = material_bg.unwrap_or_else(|| resources.defaults.bind_group());
            pass.set_bind_group(1, mat_bg, &[]);
            if layout_kind == LitPipelineLayoutKind::Detail {
                let det_bg = detail_bg.unwrap_or_else(|| resources.no_detail_bind_group());
                pass.set_bind_group(2, det_bg, &[]);
            }
        }
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.set_vertex_buffer(1, self.instance_buf.slice(..));
        if layout_kind != LitPipelineLayoutKind::LeanUntextured {
            let lightmap_uvs = self
                .lightmap_uv_buf
                .as_ref()
                .unwrap_or_else(|| resources.no_lightmap_uvs());
            pass.set_vertex_buffer(2, lightmap_uvs.slice(..));
        }
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..self.index_count, 0, start..end);
    }

    /// Records `instance_range` of this mesh batch into an active [`crate::ShadowPass`] render
    /// pass (call [`crate::ShadowPass::bind_pipeline`] and
    /// [`crate::ShadowAtlas::set_tile_viewport`] first) using zero extra vertex buffers.
    pub fn draw_shadow(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        slot_bind_group: &wgpu::BindGroup,
        instance_range: Range<u32>,
    ) {
        let start = instance_range.start.min(self.count);
        let end = instance_range.end.min(self.count);
        if start >= end || self.index_count == 0 {
            return;
        }
        pass.set_bind_group(0, slot_bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.set_vertex_buffer(1, self.instance_buf.slice(..));
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..self.index_count, 0, start..end);
    }

    /// Records alpha-masked (`alpha_cutoff > 0.0`) instances into an active [`crate::ShadowPass`]
    /// render pass (call [`crate::ShadowPass::bind_cutout_pipeline`] and
    /// [`crate::ShadowAtlas::set_tile_viewport`] first).
    pub fn draw_shadow_cutout(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        slot_bind_group: &wgpu::BindGroup,
        material_bg: Option<&wgpu::BindGroup>,
        instance_range: Range<u32>,
    ) {
        let start = instance_range.start.min(self.count);
        let end = instance_range.end.min(self.count);
        if start >= end || self.index_count == 0 {
            return;
        }
        let mat_bg = material_bg.unwrap_or_else(|| self.shared.resources().defaults.bind_group());
        pass.set_bind_group(0, slot_bind_group, &[]);
        pass.set_bind_group(1, mat_bg, &[]);
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.set_vertex_buffer(1, self.instance_buf.slice(..));
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..self.index_count, 0, start..end);
    }

    /// Tracked shadow draw inside a slot where `@group(0)` is already bound for the active shadow
    /// pipeline, skipping redundant vertex/index buffer binds across consecutive BVH ranges.
    pub(crate) fn draw_shadow_tracked(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        instance_range: Range<u32>,
        active_batch_ptr: &mut usize,
    ) {
        let start = instance_range.start.min(self.count);
        let end = instance_range.end.min(self.count);
        if start >= end || self.index_count == 0 {
            return;
        }
        let batch_ptr = std::ptr::from_ref(self) as usize;
        if *active_batch_ptr != batch_ptr {
            pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
            pass.set_vertex_buffer(1, self.instance_buf.slice(..));
            pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
            *active_batch_ptr = batch_ptr;
        }
        pass.draw_indexed(0..self.index_count, 0, start..end);
    }

    /// Tracked alpha-cutout shadow draw inside a slot where `@group(0)` is already bound,
    /// deduplicating `@group(1)` and vertex/index buffer binds across consecutive ranges.
    pub(crate) fn draw_shadow_cutout_tracked(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        material_bg: Option<&wgpu::BindGroup>,
        instance_range: Range<u32>,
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
        let batch_ptr = std::ptr::from_ref(self) as usize;
        if *active_batch_ptr != batch_ptr {
            pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
            pass.set_vertex_buffer(1, self.instance_buf.slice(..));
            pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
            *active_batch_ptr = batch_ptr;
        }
        pass.draw_indexed(0..self.index_count, 0, start..end);
    }
}
