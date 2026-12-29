//! Dual-Quaternion Skinning pipeline compilation and palette-upload methods on
//! [`super::SkinnedMeshPass`].

use relic_core::{Camera, SkinningMode};
use wgpu::util::DeviceExt;

use super::{
    PooledSkinSlot, PreparedSkinDraw, PreparedSkinPalette, SkinnedBatchDraw, SkinnedDqsDrawCall,
    SkinnedDqsDrawUniforms, SkinnedFragmentProfile, SkinnedMeshPass, SkinnedUniformsRef,
    dqs_shaders, lightmap, shaders, shadow_shader,
};
use crate::context::{COVERAGE_BLEND, DEPTH_FORMAT, color_target};
use crate::ibl::IblEnvironment;
use crate::mesh::{Lighting, MeshPipelineKey, MeshUniforms, SceneLighting};

impl SkinnedMeshPass {
    pub(super) fn dqs_pbr_shader(&self) -> &wgpu::ShaderModule {
        self.dqs_shader.get_or_init(|| {
            let shader_f16 = crate::context::supports_shader_f16(&self.device);
            let wgsl = shaders::build_skinned_dqs_wgsl(shader_f16);
            self.lit_shader("relic-skinned-dqs-mesh-shader", &wgsl)
        })
    }

    /// Whether the skinned pipeline permutation for `(mode, key, profile)` has already been compiled.
    #[inline]
    pub(crate) fn has_pipeline_for_mode(
        &self,
        mode: SkinningMode,
        key: MeshPipelineKey,
        profile: SkinnedFragmentProfile,
    ) -> bool {
        match mode {
            SkinningMode::LinearBlend => self.has_pipeline_for(key, profile),
            SkinningMode::DualQuaternion => self.dqs_pipelines[profile as usize][key.index()]
                .get()
                .is_some(),
        }
    }

    /// Eagerly compiles and caches the skinned pipeline permutation for `(mode, key, profile)`.
    #[inline]
    pub(crate) fn warm_pipeline_for_mode(
        &self,
        mode: SkinningMode,
        key: MeshPipelineKey,
        profile: SkinnedFragmentProfile,
    ) {
        match mode {
            SkinningMode::LinearBlend => self.warm_pipeline_for(key, profile),
            SkinningMode::DualQuaternion => {
                let _ = self.dqs_pipeline_for(key, profile);
            }
        }
    }

    pub(super) fn dqs_pipeline_for(
        &self,
        key: MeshPipelineKey,
        profile: SkinnedFragmentProfile,
    ) -> &wgpu::RenderPipeline {
        self.dqs_pipelines[profile as usize][key.index()].get_or_init(|| {
            let shader = self.dqs_pbr_shader();
            let buffers = lightmap::lit_vertex_buffers();
            let compare = wgpu::CompareFunction::LessEqual;
            let cull_mode = if key.double_sided {
                None
            } else {
                Some(wgpu::Face::Back)
            };
            let (blend, multisample) = if profile == SkinnedFragmentProfile::Coverage {
                (Some(COVERAGE_BLEND), self.formats.coverage_multisample())
            } else {
                (key.blend.to_blend_state(), self.formats.multisample())
            };
            self.formats.create_pipeline(
                &self.device,
                &wgpu::RenderPipelineDescriptor {
                    label: Some("relic-skinned-dqs-mesh-pipeline"),
                    layout: Some(&self.pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: shader,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &buffers,
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: shader,
                        entry_point: Some(profile.entry_point()),
                        compilation_options: Default::default(),
                        targets: &color_target(self.formats.color, blend),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode,
                        ..Default::default()
                    },
                    depth_stencil: self.formats.depth_state(key.depth_write, compare),
                    multisample,
                    multiview_mask: self.multiview_mask,
                    cache: None,
                },
            )
        })
    }

    pub(super) fn dqs_shadow_pipeline(&self) -> &wgpu::RenderPipeline {
        self.dqs_shadow_pipeline.get_or_init(|| {
            let shadow_shader = self.dqs_shadow_shader.get_or_init(|| {
                let wgsl = dqs_shaders::build_skinned_dqs_shadow_wgsl();
                self.device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("relic-skinned-dqs-shadow-shader"),
                        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
                    })
            });
            let buffers = Self::vertex_buffers();
            self.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("relic-skinned-dqs-shadow-pipeline"),
                    layout: Some(&self.shadow_pl),
                    vertex: wgpu::VertexState {
                        module: shadow_shader,
                        entry_point: Some("vs_shadow"),
                        compilation_options: Default::default(),
                        buffers: &buffers,
                    },
                    fragment: None,
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode: Some(wgpu::Face::Back),
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: DEPTH_FORMAT,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::LessEqual),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState {
                            constant: 2,
                            slope_scale: 2.0,
                            clamp: 0.0,
                        },
                    }),
                    multisample: wgpu::MultisampleState {
                        count: 1,
                        mask: !0,
                        alpha_to_coverage_enabled: false,
                    },
                    multiview_mask: None,
                    cache: None,
                })
        })
    }

    pub(super) fn dqs_octa_shadow_pipeline(&self) -> &wgpu::RenderPipeline {
        self.dqs_octa_shadow_pipeline.get_or_init(|| {
            let shader = self.dqs_octa_shadow_shader.get_or_init(|| {
                let wgsl = dqs_shaders::build_skinned_dqs_octa_shadow_wgsl();
                self.device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("relic-skinned-dqs-octa-shadow-shader"),
                        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
                    })
            });
            let buffers = Self::vertex_buffers();
            shadow_shader::create_octa_shadow_pipeline(
                &self.device,
                &self.octa_shadow_pl,
                shader,
                &buffers,
            )
        })
    }

    pub(super) fn dqs_outline_pipeline(
        &self,
        cam_bgl: &wgpu::BindGroupLayout,
    ) -> &wgpu::RenderPipeline {
        self.dqs_outline_pipeline.get_or_init(|| {
            let wgsl = dqs_shaders::build_skinned_dqs_outline_mask_wgsl();
            let shader = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("relic-outline-mask-skinned-dqs-shader"),
                    source: wgpu::ShaderSource::Wgsl(wgsl.into()),
                });
            let pl = self
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("relic-outline-mask-skin-dqs-pl"),
                    bind_group_layouts: &[Some(cam_bgl), Some(&self.skin_bgl)],
                    immediate_size: 0,
                });
            let buffers = Self::vertex_buffers();
            self.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("relic-outline-mask-skinned-dqs-pipeline"),
                    layout: Some(&pl),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_skin_mask"),
                        compilation_options: Default::default(),
                        buffers: &buffers,
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some("fs_skin_mask"),
                        compilation_options: Default::default(),
                        targets: &color_target(crate::post::OUTLINE_MASK_FORMAT, None),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: DEPTH_FORMAT,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::LessEqual),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                })
        })
    }

    fn ensure_dqs_pool_slot(&mut self, device: &wgpu::Device, slot_index: usize) {
        while self.dqs_draw_pool.len() <= slot_index {
            let idx = self.dqs_draw_pool.len();
            let ub_label = format!("relic-skinned-dqs-draw-ub-{idx}");
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&ub_label),
                contents: bytemuck::bytes_of(&SkinnedDqsDrawUniforms::default()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let bg_label = format!("relic-skinned-dqs-draw-bg-{idx}");
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&bg_label),
                layout: &self.skin_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                }],
            });
            self.dqs_draw_pool
                .push(PooledSkinSlot { buffer, bind_group });
        }
    }

    fn upload_dqs_draw_list(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        calls: &[SkinnedDqsDrawCall<'_>],
    ) {
        self.prepared.clear();
        for (slot_idx, call) in calls.iter().enumerate() {
            self.ensure_dqs_pool_slot(device, slot_idx);
            uploader.write_buffer(
                &self.dqs_draw_pool[slot_idx].buffer,
                0,
                bytemuck::bytes_of(&call.uniforms),
            );
            self.prepared.push(PreparedSkinDraw {
                mesh_id: call.mesh_id,
                key: call.key,
                profile: call
                    .uniforms
                    .fragment_profile_for(call.key, self.formats.samples),
                palette: PreparedSkinPalette::DualQuaternion(slot_idx),
                material_bg: call.material_bg.cloned(),
                cast_shadow: call.cast_shadow,
            });
        }
    }

    fn upload_batch_draw_list(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        calls: &[SkinnedBatchDraw<'_>],
    ) {
        self.prepared.clear();
        let mut lbs_slot = 0_usize;
        let mut dqs_slot = 0_usize;
        for call in calls {
            let (palette, profile) = match call.uniforms {
                SkinnedUniformsRef::LinearBlend(u) => {
                    let slot = lbs_slot;
                    lbs_slot += 1;
                    self.ensure_pool_slot(device, slot);
                    uploader.write_buffer(&self.draw_pool[slot].buffer, 0, bytemuck::bytes_of(u));
                    (
                        PreparedSkinPalette::LinearBlend(slot),
                        u.fragment_profile_for(call.key, self.formats.samples),
                    )
                }
                SkinnedUniformsRef::DualQuaternion(u) => {
                    let slot = dqs_slot;
                    dqs_slot += 1;
                    self.ensure_dqs_pool_slot(device, slot);
                    uploader.write_buffer(
                        &self.dqs_draw_pool[slot].buffer,
                        0,
                        bytemuck::bytes_of(u),
                    );
                    (
                        PreparedSkinPalette::DualQuaternion(slot),
                        u.fragment_profile_for(call.key, self.formats.samples),
                    )
                }
            };
            self.prepared.push(PreparedSkinDraw {
                mesh_id: call.mesh_id,
                key: call.key,
                profile,
                palette,
                material_bg: call.material_bg.cloned(),
                cast_shadow: call.cast_shadow,
            });
        }
    }

    /// Uploads camera, legacy single-sun [`Lighting`], and pooled compact `2,208`-byte
    /// Dual-Quaternion joint palettes (`50%` bone-palette bandwidth) for `calls`.
    pub fn prepare_dqs(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        lighting: &Lighting,
        calls: &[SkinnedDqsDrawCall<'_>],
    ) {
        let _ = self.default_scene_bg();
        self.flush_fallback_init(queue);
        let scene_lighting = SceneLighting::from_legacy(lighting);
        let uniforms = MeshUniforms::from_scene_lighting(camera, &scene_lighting);
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        self.use_lit_scene_bg = false;
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.upload_dqs_draw_list(device, &mut uploader, calls);
    }

    /// Uploads camera, multi-light [`SceneLighting`] (`MAX_LIGHTS = 128`), bound shadow-atlas view
    /// & comparison sampler, and pooled compact `2,208`-byte Dual-Quaternion joint palettes for
    /// `calls`.
    pub fn prepare_lit_dqs(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        scene_lighting: &SceneLighting,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        calls: &[SkinnedDqsDrawCall<'_>],
    ) {
        self.prepare_lit_ibl_dqs(
            device,
            queue,
            camera,
            scene_lighting,
            shadow_view,
            shadow_sampler,
            None,
            None,
            calls,
        );
    }

    /// Uploads camera, multi-light [`SceneLighting`], shadow-atlas view & sampler, optional
    /// split-sum [`IblEnvironment`], optional [`crate::TransmissionGrabChain`] view, and pooled
    /// compact `2,208`-byte Dual-Quaternion joint palettes for `calls`.
    #[expect(
        clippy::too_many_arguments,
        reason = "low-level skinned preparation binds camera, lighting, shadow atlas, IBL environment, and transmission grab explicitly"
    )]
    pub fn prepare_lit_ibl_dqs(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        scene_lighting: &SceneLighting,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        ibl: Option<&IblEnvironment>,
        grab_view: Option<&wgpu::TextureView>,
        calls: &[SkinnedDqsDrawCall<'_>],
    ) {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        let _ = self.shared.update_lit_scene_bg_with_right(
            device,
            &mut uploader,
            &self.uniform_buf,
            &mut self.cached_lit_scene_bg,
            camera,
            None,
            scene_lighting,
            shadow_view,
            shadow_sampler,
            ibl,
            grab_view,
            &self.frame,
        );
        self.use_lit_scene_bg = true;
        self.upload_dqs_draw_list(device, &mut uploader, calls);
    }

    /// Uploads camera (with optional right-eye multiview stereo camera), scene lighting, shadow
    /// atlas, IBL, transmission grab, and a borrowed mixed LBS + DQS draw batch with zero extra
    /// uniform struct copies.
    #[expect(
        clippy::too_many_arguments,
        reason = "low-level skinned preparation binds stereo cameras, lighting, shadow atlas, IBL environment, and transmission grab explicitly"
    )]
    pub(crate) fn prepare_batch_lit_ibl_with_right(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        camera: &Camera,
        right_camera: Option<&Camera>,
        scene_lighting: &SceneLighting,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        ibl: Option<&IblEnvironment>,
        grab_view: Option<&wgpu::TextureView>,
        calls: &[SkinnedBatchDraw<'_>],
    ) {
        let _ = self.shared.update_lit_scene_bg_with_right(
            device,
            uploader,
            &self.uniform_buf,
            &mut self.cached_lit_scene_bg,
            camera,
            right_camera,
            scene_lighting,
            shadow_view,
            shadow_sampler,
            ibl,
            grab_view,
            &self.frame,
        );
        self.use_lit_scene_bg = true;
        self.upload_batch_draw_list(device, uploader, calls);
    }

    /// Returns `(is_dqs, skin_bgl, curr_skin_bg, vertex_buf, index_buf, index_count)` for a
    /// prepared skinned draw at `draw_index`, used by the TAA velocity prepass.
    pub(crate) fn prepared_velocity_draw(
        &self,
        draw_index: usize,
    ) -> Option<(
        bool,
        &wgpu::BindGroupLayout,
        &wgpu::BindGroup,
        &wgpu::Buffer,
        &wgpu::Buffer,
        u32,
    )> {
        let item = self.prepared.get(draw_index)?;
        let mesh = self.meshes.get(&item.mesh_id)?;
        if mesh.index_count == 0 {
            return None;
        }
        let (is_dqs, bg) = match item.palette {
            PreparedSkinPalette::LinearBlend(slot) => (false, &self.draw_pool[slot].bind_group),
            PreparedSkinPalette::DualQuaternion(slot) => {
                (true, &self.dqs_draw_pool[slot].bind_group)
            }
        };
        Some((
            is_dqs,
            &self.skin_bgl,
            bg,
            &mesh.vertex_buf,
            &mesh.index_buf,
            mesh.index_count,
        ))
    }
}
