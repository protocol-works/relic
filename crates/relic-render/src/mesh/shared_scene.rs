//! Shared `@group(0)` lit scene bind-group cache ([`SharedLitScene`]), active draw state
//! tracking ([`ActiveMeshDrawState`]), and [`MeshDrawEncoder`] abstraction.

use bytemuck::Zeroable;
use relic_core::Camera;
use wgpu::util::DeviceExt;

use crate::color_hook::ColorHookBinding;
use crate::ibl::IblEnvironment;
use crate::irradiance_volume::{IRRADIANCE_VOLUME_BINDING, LitFrameBindings};
use crate::light_clusters::LIGHT_CLUSTER_BINDING;

use super::super::depth_wgsl::MeshColorMode;
use super::super::{
    MeshPipelineKey, MeshUniforms, SPOT_GOBO_BINDING, SPOT_GOBO_SAMPLER_BINDING, SceneLighting,
};
use super::SharedMeshResources;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SceneBindGroupKey {
    pub(crate) shadow_view: wgpu::TextureView,
    pub(crate) shadow_sampler: wgpu::Sampler,
    pub(crate) ibl_sampler: wgpu::Sampler,
    pub(crate) irr_view: wgpu::TextureView,
    pub(crate) pref_view: wgpu::TextureView,
    pub(crate) lut_view: wgpu::TextureView,
    pub(crate) grab_view: wgpu::TextureView,
    pub(crate) clusters_view: wgpu::TextureView,
    pub(crate) volume_view: wgpu::TextureView,
    pub(crate) gobo_view: wgpu::TextureView,
    pub(crate) gobo_sampler: wgpu::Sampler,
    #[cfg(feature = "virtual-shadows")]
    pub(crate) vsm_buffer: wgpu::Buffer,
}

impl SceneBindGroupKey {
    #[inline]
    pub(crate) fn matches(
        &self,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        ibl_sampler: &wgpu::Sampler,
        irr_view: &wgpu::TextureView,
        pref_view: &wgpu::TextureView,
        lut_view: &wgpu::TextureView,
        grab_view: &wgpu::TextureView,
    ) -> bool {
        self.shadow_view == *shadow_view
            && self.shadow_sampler == *shadow_sampler
            && self.ibl_sampler == *ibl_sampler
            && self.irr_view == *irr_view
            && self.pref_view == *pref_view
            && self.lut_view == *lut_view
            && self.grab_view == *grab_view
    }
}

impl SharedMeshResources {
    #[cfg(feature = "vat")]
    #[expect(
        clippy::too_many_arguments,
        reason = "scene bind group key checks shadow atlas, IBL environment, grab mip chain, clusters, and irradiance volume explicitly"
    )]
    pub(crate) fn update_lit_scene_bg<'a>(
        &self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        uniform_buf: &wgpu::Buffer,
        cached_bg: &'a mut Option<(SceneBindGroupKey, wgpu::BindGroup)>,
        camera: &Camera,
        scene_lighting: &SceneLighting,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        ibl: Option<&IblEnvironment>,
        grab_view: Option<&wgpu::TextureView>,
        frame: &LitFrameBindings,
    ) -> (&'a wgpu::BindGroup, bool) {
        self.update_lit_scene_bg_with_right(
            device,
            uploader,
            uniform_buf,
            cached_bg,
            camera,
            None,
            scene_lighting,
            shadow_view,
            shadow_sampler,
            ibl,
            grab_view,
            frame,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "scene bind group key checks shadow atlas, IBL environment, grab mip chain, clusters, and irradiance volume explicitly"
    )]
    pub(crate) fn update_lit_scene_bg_with_right<'a>(
        &self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        uniform_buf: &wgpu::Buffer,
        cached_bg: &'a mut Option<(SceneBindGroupKey, wgpu::BindGroup)>,
        camera: &Camera,
        right_camera: Option<&Camera>,
        scene_lighting: &SceneLighting,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        ibl: Option<&IblEnvironment>,
        grab_view: Option<&wgpu::TextureView>,
        frame: &LitFrameBindings,
    ) -> (&'a wgpu::BindGroup, bool) {
        #[cfg(not(feature = "xr"))]
        let _ = right_camera;
        #[cfg_attr(
            not(feature = "xr"),
            expect(
                unused_mut,
                reason = "mutated when `xr` multiview right-eye camera is set"
            )
        )]
        let mut uniforms = MeshUniforms::from_scene_lighting_with_ibl(
            camera,
            scene_lighting,
            ibl.is_some(),
            grab_view.is_some(),
        )
        .with_frame_bindings(frame);
        #[cfg(feature = "xr")]
        if let Some(right) = right_camera {
            uniforms = uniforms.with_right_eye(right);
        }
        uploader.write_buffer(uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let (ibl_sampler, irr_view, pref_view) = match ibl {
            Some(env) => (env.sampler(), env.irradiance_view(), env.prefiltered_view()),
            None => {
                let dummy_ibl = self.dummy_ibl();
                (
                    dummy_ibl.sampler(),
                    dummy_ibl.irradiance_view(),
                    dummy_ibl.prefiltered_view(),
                )
            }
        };
        let lut_view = self.ltc_lut.view();
        let active_grab = grab_view.unwrap_or_else(|| self.dummy_ibl().grab_view());
        let clusters_view = frame.clusters_view(self);
        let volume_view = frame.irradiance_view(self);
        let gobo_view = frame.gobo_view(self);
        let gobo_sampler = frame.gobo_sampler(self);
        #[cfg(feature = "virtual-shadows")]
        let vsm_buffer = frame.vsm_buffer(self);
        self.flush_fallback_init(uploader.queue());

        let cache_hit = cached_bg.as_ref().is_some_and(|(key, _)| {
            let base_match = key.matches(
                shadow_view,
                shadow_sampler,
                ibl_sampler,
                irr_view,
                pref_view,
                lut_view,
                active_grab,
            ) && key.clusters_view == *clusters_view
                && key.volume_view == *volume_view
                && key.gobo_view == *gobo_view
                && key.gobo_sampler == *gobo_sampler;
            #[cfg(feature = "virtual-shadows")]
            let base_match = base_match && key.vsm_buffer == *vsm_buffer;
            base_match
        });
        if !cache_hit {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-mesh-lit-scene-bg"),
                layout: &self.scene_bgl,
                entries: &ColorHookBinding::with_entry(
                    self.hook.as_ref(),
                    &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(shadow_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(shadow_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::Sampler(ibl_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(irr_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::TextureView(pref_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::TextureView(lut_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: wgpu::BindingResource::TextureView(active_grab),
                        },
                        wgpu::BindGroupEntry {
                            binding: LIGHT_CLUSTER_BINDING,
                            resource: wgpu::BindingResource::TextureView(clusters_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: SPOT_GOBO_BINDING,
                            resource: wgpu::BindingResource::TextureView(gobo_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: IRRADIANCE_VOLUME_BINDING,
                            resource: wgpu::BindingResource::TextureView(volume_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: SPOT_GOBO_SAMPLER_BINDING,
                            resource: wgpu::BindingResource::Sampler(gobo_sampler),
                        },
                        #[cfg(feature = "virtual-shadows")]
                        wgpu::BindGroupEntry {
                            binding: crate::virtual_shadows::VSM_UNIFORM_BINDING,
                            resource: vsm_buffer.as_entire_binding(),
                        },
                    ],
                ),
            });
            let key = SceneBindGroupKey {
                shadow_view: shadow_view.clone(),
                shadow_sampler: shadow_sampler.clone(),
                ibl_sampler: ibl_sampler.clone(),
                irr_view: irr_view.clone(),
                pref_view: pref_view.clone(),
                lut_view: lut_view.clone(),
                grab_view: active_grab.clone(),
                clusters_view: clusters_view.clone(),
                volume_view: volume_view.clone(),
                gobo_view: gobo_view.clone(),
                gobo_sampler: gobo_sampler.clone(),
                #[cfg(feature = "virtual-shadows")]
                vsm_buffer: vsm_buffer.clone(),
            };
            *cached_bg = Some((key, bg));
        }
        match cached_bg.as_ref() {
            Some((_, bg)) => (bg, !cache_hit),
            None => unreachable!(),
        }
    }
}

/// Renderer-owned `@group(0)` uniform buffer and cached bind group shared across all standard lit
/// [`super::super::InstancedMeshPass`] batches in a view.
#[derive(Debug, Default)]
pub(crate) struct SharedLitScene {
    uniform_buf: Option<wgpu::Buffer>,
    cached_bg: Option<(SceneBindGroupKey, wgpu::BindGroup)>,
    bg_generation: u64,
}

impl SharedLitScene {
    #[cfg(feature = "xr")]
    #[expect(
        clippy::too_many_arguments,
        reason = "uploads shared scene lighting, shadow atlas, IBL environment, grab mip chain, and frame bindings in one place"
    )]
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        resources: &SharedMeshResources,
        camera: &Camera,
        scene_lighting: &SceneLighting,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        ibl: Option<&IblEnvironment>,
        grab_view: Option<&wgpu::TextureView>,
        frame: &LitFrameBindings,
    ) {
        self.prepare_with_right(
            device,
            uploader,
            resources,
            camera,
            None,
            scene_lighting,
            shadow_view,
            shadow_sampler,
            ibl,
            grab_view,
            frame,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "uploads shared scene lighting, optional right-eye stereo camera, shadow atlas, IBL, grab, and frame bindings"
    )]
    pub(crate) fn prepare_with_right(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        resources: &SharedMeshResources,
        camera: &Camera,
        right_camera: Option<&Camera>,
        scene_lighting: &SceneLighting,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        ibl: Option<&IblEnvironment>,
        grab_view: Option<&wgpu::TextureView>,
        frame: &LitFrameBindings,
    ) {
        let uniform_buf = self.uniform_buf.get_or_insert_with(|| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-shared-mesh-uniforms"),
                contents: bytemuck::bytes_of(&MeshUniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });
        let (_, rebuilt) = resources.update_lit_scene_bg_with_right(
            device,
            uploader,
            uniform_buf,
            &mut self.cached_bg,
            camera,
            right_camera,
            scene_lighting,
            shadow_view,
            shadow_sampler,
            ibl,
            grab_view,
            frame,
        );
        if rebuilt {
            self.bg_generation = self.bg_generation.wrapping_add(1);
        }
    }

    /// Drops the bind group, whose layout belongs to shared resources that were replaced.
    pub(crate) fn drop_bind_group(&mut self) {
        self.cached_bg = None;
        self.bg_generation = self.bg_generation.wrapping_add(1);
    }

    #[inline]
    pub(crate) fn bind_group(&self) -> Option<&wgpu::BindGroup> {
        self.cached_bg.as_ref().map(|(_, bg)| bg)
    }

    /// Monotonic generation incremented whenever the cached `@group(0)` bind group is rebuilt.
    #[inline]
    pub(crate) fn bg_generation(&self) -> u64 {
        self.bg_generation
    }
}

/// Active render-pass state across consecutive [`super::super::InstancedMeshPass`] draws so
/// redundant pipeline, bind-group, and vertex/index buffer commands are skipped.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ActiveMeshDrawState {
    pub(crate) pipeline: Option<(MeshPipelineKey, MeshColorMode)>,
    pub(crate) bg0_ptr: usize,
    pub(crate) bg1_ptr: usize,
    pub(crate) bg2_ptr: usize,
    pub(crate) batch_ptr: usize,
}

/// Minimal draw-command encoder abstraction shared between [`wgpu::RenderPass`] and
/// [`wgpu::RenderBundleEncoder`] so direct draws and cached render bundles emit identical commands.
pub(crate) trait MeshDrawEncoder<'a> {
    fn set_mesh_pipeline(&mut self, pipeline: &'a wgpu::RenderPipeline);
    fn set_mesh_bind_group(&mut self, index: u32, bind_group: &'a wgpu::BindGroup);
    fn set_mesh_vertex_buffer(&mut self, slot: u32, buffer_slice: wgpu::BufferSlice<'a>);
    fn set_mesh_index_buffer(
        &mut self,
        buffer_slice: wgpu::BufferSlice<'a>,
        index_format: wgpu::IndexFormat,
    );
    fn draw_mesh_indexed(
        &mut self,
        indices: std::ops::Range<u32>,
        base_vertex: i32,
        instances: std::ops::Range<u32>,
    );
    #[cfg(feature = "compute")]
    fn draw_mesh_indexed_indirect(
        &mut self,
        indirect_buffer: &'a wgpu::Buffer,
        indirect_offset: wgpu::BufferAddress,
    );
}

impl<'a> MeshDrawEncoder<'a> for wgpu::RenderPass<'_> {
    #[inline]
    fn set_mesh_pipeline(&mut self, pipeline: &'a wgpu::RenderPipeline) {
        self.set_pipeline(pipeline);
    }

    #[inline]
    fn set_mesh_bind_group(&mut self, index: u32, bind_group: &'a wgpu::BindGroup) {
        self.set_bind_group(index, bind_group, &[]);
    }

    #[inline]
    fn set_mesh_vertex_buffer(&mut self, slot: u32, buffer_slice: wgpu::BufferSlice<'a>) {
        self.set_vertex_buffer(slot, buffer_slice);
    }

    #[inline]
    fn set_mesh_index_buffer(
        &mut self,
        buffer_slice: wgpu::BufferSlice<'a>,
        index_format: wgpu::IndexFormat,
    ) {
        self.set_index_buffer(buffer_slice, index_format);
    }

    #[inline]
    fn draw_mesh_indexed(
        &mut self,
        indices: std::ops::Range<u32>,
        base_vertex: i32,
        instances: std::ops::Range<u32>,
    ) {
        self.draw_indexed(indices, base_vertex, instances);
    }

    #[cfg(feature = "compute")]
    #[inline]
    fn draw_mesh_indexed_indirect(
        &mut self,
        indirect_buffer: &'a wgpu::Buffer,
        indirect_offset: wgpu::BufferAddress,
    ) {
        self.draw_indexed_indirect(indirect_buffer, indirect_offset);
    }
}

impl<'a> MeshDrawEncoder<'a> for wgpu::RenderBundleEncoder<'a> {
    #[inline]
    fn set_mesh_pipeline(&mut self, pipeline: &'a wgpu::RenderPipeline) {
        self.set_pipeline(pipeline);
    }

    #[inline]
    fn set_mesh_bind_group(&mut self, index: u32, bind_group: &'a wgpu::BindGroup) {
        self.set_bind_group(index, bind_group, &[]);
    }

    #[inline]
    fn set_mesh_vertex_buffer(&mut self, slot: u32, buffer_slice: wgpu::BufferSlice<'a>) {
        self.set_vertex_buffer(slot, buffer_slice);
    }

    #[inline]
    fn set_mesh_index_buffer(
        &mut self,
        buffer_slice: wgpu::BufferSlice<'a>,
        index_format: wgpu::IndexFormat,
    ) {
        self.set_index_buffer(buffer_slice, index_format);
    }

    #[inline]
    fn draw_mesh_indexed(
        &mut self,
        indices: std::ops::Range<u32>,
        base_vertex: i32,
        instances: std::ops::Range<u32>,
    ) {
        self.draw_indexed(indices, base_vertex, instances);
    }

    #[cfg(feature = "compute")]
    #[inline]
    fn draw_mesh_indexed_indirect(
        &mut self,
        indirect_buffer: &'a wgpu::Buffer,
        indirect_offset: wgpu::BufferAddress,
    ) {
        self.draw_indexed_indirect(indirect_buffer, indirect_offset);
    }
}
