//! Per-frame GPU upload, lighting/shadow orchestration, custom shader & ribbon upload, and
//! GPU-cull / render-bundle finalization helpers for [`super::Renderer`].

#[cfg(any(feature = "skinned", feature = "vat"))]
use std::sync::Arc;

use relic_core::{Camera, Fog, RibbonCurve, Scene};

use super::atmosphere::{BackdropView, prepare_backdrop_and_ibl};
use super::scratch::{Bounds, PrepareScratch};
use super::shadow_cache::PrepareEyeMode;
use super::{Renderer, water};
use crate::ibl::{IblEnvironment, TransmissionGrabChain};
use crate::irradiance_volume::LitFrameBindings;
#[cfg(feature = "skinned")]
use crate::mesh::GpuBlendMode;
use crate::mesh::SceneLighting;
use crate::ribbon::{RibbonPass, push_polyline_ribbon, push_ribbon};
use crate::shader_pass::{RelicScene, ShaderDrawCall, ShaderPass};
#[cfg(feature = "skinned")]
use crate::skinned::{SkinnedBatchDraw, SkinnedMeshPass};
use crate::texture::GpuTexture2D;
#[cfg(feature = "vat")]
use crate::vat::VatMeshPass;

impl Renderer {
    /// Builds or rebinds scene lighting and populates per-slot shadow-caster draw lists.
    #[expect(
        clippy::too_many_arguments,
        reason = "orchestrates monocular or stereoscopic lighting extraction and shadow-caster assignment"
    )]
    pub(super) fn prepare_lighting_and_shadows(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: Option<&mut wgpu::CommandEncoder>,
        (scene, worlds): (&Scene, &[glam::Mat4]),
        camera: &Camera,
        right_camera: Option<&Camera>,
        target_size: Option<[u32; 2]>,
        eye_mode: PrepareEyeMode<'_>,
        frame: u64,
        caster_bounds: &Bounds,
        plane_bounds: &Bounds,
        scratch: &mut PrepareScratch,
    ) -> (SceneLighting, LitFrameBindings) {
        match eye_mode {
            #[cfg(feature = "xr")]
            PrepareEyeMode::StereoSecondary {
                shared_lighting,
                shared_lit,
            } => {
                let lit = self.rebind_shared_lighting_for_right_eye(
                    device,
                    queue,
                    encoder,
                    camera,
                    target_size,
                    shared_lighting,
                    shared_lit,
                );
                (shared_lighting.clone(), lit)
            }
            other => {
                let shadow_cam = other.shadow_camera(camera);
                let fit = caster_bounds.sphere().or_else(|| plane_bounds.sphere());
                #[cfg(feature = "virtual-shadows")]
                let mut encoder = encoder;
                #[cfg(feature = "virtual-shadows")]
                let lighting_enc = encoder.as_deref_mut();
                #[cfg(not(feature = "virtual-shadows"))]
                let lighting_enc = encoder;
                let (lighting, shadow_frustums, lit) = self.build_lighting_with_shadow_camera(
                    device,
                    queue,
                    lighting_enc,
                    scene,
                    camera,
                    right_camera,
                    shadow_cam,
                    fit,
                    target_size,
                    std::mem::take(&mut scratch.lights),
                );
                self.populate_shadow_draws_and_cache(
                    device,
                    queue,
                    (scene, worlds),
                    frame,
                    &shadow_frustums,
                    scratch,
                );
                #[cfg(feature = "virtual-shadows")]
                let mut lit = lit;
                #[cfg(feature = "virtual-shadows")]
                self.prepare_virtual_shadows(
                    device,
                    queue,
                    encoder,
                    (scene, worlds),
                    shadow_cam,
                    frame,
                    &mut lit,
                    scratch,
                );
                #[cfg(feature = "meshlets")]
                {
                    scratch.shadow_frustums.clear();
                    scratch.shadow_frustums.extend_from_slice(
                        &shadow_frustums[..self.shadow_count.min(crate::shadow::MAX_SHADOW_MAPS)],
                    );
                }
                #[cfg(feature = "xr")]
                if let PrepareEyeMode::StereoPrimary { out_shared, .. } = other {
                    *out_shared = Some((lighting.clone(), lit.clone()));
                }
                (lighting, lit)
            }
        }
    }

    /// Uploads IBL/backdrop, transmission grab chain, water, decals, PBR mesh batches, VAT, and
    /// skinned passes for the prepared frame.
    #[expect(
        clippy::too_many_arguments,
        reason = "uploads shared scene lighting, IBL/backdrop, and all geometry passes onto one encoder"
    )]
    pub(super) fn upload_scene_geometry_passes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut encoder: Option<&mut wgpu::CommandEncoder>,
        (scene, worlds): (&Scene, &[glam::Mat4]),
        camera: &Camera,
        right_camera: Option<&Camera>,
        lighting: &SceneLighting,
        lit: &LitFrameBindings,
        frame: u64,
        #[cfg_attr(
            not(feature = "meshlets"),
            expect(
                unused_variables,
                reason = "target_size is read when `meshlets` is enabled"
            )
        )]
        target_size: Option<[u32; 2]>,
        #[cfg_attr(
            not(any(feature = "skinned", feature = "meshlets")),
            expect(
                unused_variables,
                reason = "scratch is read when `skinned` or `meshlets` is enabled"
            )
        )]
        scratch: &PrepareScratch,
    ) {
        #[cfg(feature = "vat")]
        self.bind_active_vat_source_slots(device, queue, encoder.as_deref_mut());
        if self.scene_capture.any() {
            let gw = (self.viewport[0].round() as u32).max(1);
            let gh = (self.viewport[1].round() as u32).max(1);
            let want_mips = self.scene_capture.needs_mips();
            let color_fmt = self.formats.color;
            let grab = self.transmission_grab.get_or_insert_with(|| {
                TransmissionGrabChain::new_for_target(device, gw, gh, color_fmt, want_mips)
            });
            grab.ensure_for_target(device, gw, gh, color_fmt, want_mips);
            self.transmission_last_used_frame = frame;
        }
        let formats = self.formats;
        let hdr_output = self.hdr_output;
        #[cfg(feature = "meshlets")]
        let meshlet_use_gpu_cull =
            self.use_gpu_cull_for_view(target_size) && right_camera.is_none();
        #[cfg(feature = "meshlets")]
        let meshlet_vh = target_size
            .map_or(self.viewport[1], |[_, h]| h as f32)
            .max(1.0);
        if let Some(enc) = encoder.as_deref_mut()
            && let Some(cache) = self.ibl_cache.get_mut()
        {
            cache.encode_init(device, enc);
        }
        let (ibl_env, backdrop) = prepare_backdrop_and_ibl(
            device,
            queue,
            encoder.as_deref_mut(),
            &mut self.staging_belt,
            BackdropView {
                formats,
                multiview_mask: self.multiview_mask,
                right_camera,
                hdr_output,
                frame,
                color_hook: self.color_hook.as_ref(),
            },
            scene,
            camera,
            &mut self.ibl_cache,
            &mut self.skybox,
            &mut self.atmosphere,
        );
        self.backdrop = backdrop;
        if let Some(enc) = encoder.as_deref_mut() {
            self.mesh_shared
                .resources()
                .encode_fallback_init(queue, enc, ibl_env.is_none());
        }
        let grab_view = (self.scene_capture.any())
            .then(|| {
                self.transmission_grab
                    .as_ref()
                    .map(TransmissionGrabChain::view)
            })
            .flatten();

        let main_view = self.offscreen.pass.is_none();
        #[cfg(feature = "water-ripples")]
        if main_view && let Some(enc) = encoder.as_deref_mut() {
            self.offscreen.water.step_ripples(
                device,
                &mut self.staging_belt,
                enc,
                (scene, worlds),
                frame,
            );
        }

        let has_encoder = encoder.is_some();
        let mut uploader =
            crate::upload::BufferUploader::new(&mut self.staging_belt, encoder, queue);
        self.offscreen.water.upload(
            device,
            &mut uploader,
            (scene, worlds),
            camera,
            main_view,
            water::WaterFrame {
                environment: ibl_env,
                grab: self.transmission_grab.as_ref(),
                textures: &self.textures,
                right_camera,
                hdr_output,
                direct_exposure: self.direct_exposure,
                frame,
            },
        );
        self.decals.upload(
            device,
            &mut uploader,
            (scene, worlds),
            camera,
            &self.textures,
            &self.mesh_shared.resources().defaults,
            hdr_output,
            frame,
        );

        #[cfg(feature = "virtual-shadows")]
        let shadow_view = match self.virtual_shadows.as_ref().filter(|v| v.is_active()) {
            Some(vsm) => vsm.atlas_view(),
            None => self.shadow_atlas.view_for_count(self.shadow_count),
        };
        #[cfg(not(feature = "virtual-shadows"))]
        let shadow_view = self.shadow_atlas.view_for_count(self.shadow_count);
        let shadow_sampler = self.shadow_atlas.sampler();
        let in_offscreen_or_stereo =
            !main_view || right_camera.is_some() || self.multiview_mask.is_some();
        Self::prepare_and_upload_bindless_opaque(
            &mut self.bindless_opaque,
            device,
            &mut uploader,
            scene,
            camera,
            has_encoder,
            formats,
            self.depth_prepass,
            in_offscreen_or_stereo,
            frame,
            self.solid_opaque_count,
            &mut self.opaque_draws,
            &self.batches,
            &self.material_bgs,
            &self.textures,
            &self.offscreen,
            self.mesh_shared.resources(),
        );
        #[cfg(feature = "virtual-shadows")]
        let vsm_active = self
            .virtual_shadows
            .as_ref()
            .is_some_and(crate::VirtualShadowPass::is_active);
        #[cfg(not(feature = "virtual-shadows"))]
        let vsm_active = false;
        let skip_unretained_batches = self.bindless_opaque.is_active_this_view()
            && !self.opaque_draws.is_empty()
            && self.opaque_draws.iter().all(|d| d.bindless_collapsed)
            && self.transmissive_draws.is_empty()
            && self.sorted_draws.is_empty()
            && (self.shadow_count == 0 || self.shadow_cache.dirty_count() == 0)
            && !vsm_active
            && !self.motion.is_enabled()
            && self.outline_mesh_draws.is_empty()
            && self.restir_di.is_none();
        Self::upload_mesh_batches(
            device,
            &mut uploader,
            scene,
            camera,
            right_camera,
            lighting,
            lit,
            shadow_view,
            shadow_sampler,
            ibl_env,
            grab_view,
            self.bindless_opaque.is_active_this_view(),
            skip_unretained_batches,
            &self.batch_order,
            &mut self.batches,
            &self.offscreen,
            &self.mesh_shared,
            &mut self.shared_lit_scene,
        );

        #[cfg(feature = "vat")]
        if !self.vat_state.instances.is_empty() {
            let shared = Arc::clone(self.mesh_shared.resources());
            let vat_pass = self
                .vat_pass
                .get_or_insert_with(|| VatMeshPass::with_shared_resources(device, formats, shared));
            vat_pass.set_frame_bindings(lit);
            vat_pass.upload_lit_ibl_with(
                device,
                &mut uploader,
                camera,
                lighting,
                shadow_view,
                shadow_sampler,
                ibl_env,
                grab_view,
                &self.vat_state.instances,
            );
        }

        #[cfg(feature = "skinned")]
        Self::upload_skinned_pass(
            device,
            &mut uploader,
            camera,
            right_camera,
            lighting,
            lit,
            shadow_view,
            shadow_sampler,
            ibl_env,
            grab_view,
            formats,
            self.multiview_mask,
            &self.mesh_shared,
            &self.material_bgs,
            &mut self.skinned_pass,
            scratch,
        );

        #[cfg(feature = "meshlets")]
        Self::upload_meshlet_pass(
            queue,
            &mut uploader,
            scene,
            camera,
            right_camera,
            lighting,
            lit,
            shadow_view,
            shadow_sampler,
            ibl_env,
            grab_view,
            formats,
            meshlet_vh,
            meshlet_use_gpu_cull,
            &self.shadow_is_octa,
            &scratch.collected_meshlets,
            &scratch.shadow_frustums,
            &mut self.meshlet_pass,
            &mut self.stats,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "uploads shared scene bind group and per-batch instance buffers without reborrowing Renderer"
    )]
    fn upload_mesh_batches(
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        scene: &Scene,
        camera: &Camera,
        right_camera: Option<&Camera>,
        lighting: &SceneLighting,
        lit: &LitFrameBindings,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        ibl_env: Option<&IblEnvironment>,
        grab_view: Option<&wgpu::TextureView>,
        force_shared_scene: bool,
        skip_unretained_batches: bool,
        batch_order: &[super::BatchId],
        batches: &mut super::BatchArena,
        offscreen: &super::offscreen::OffscreenViews,
        mesh_shared: &crate::mesh::SharedMeshPipelines,
        shared_lit_scene: &mut crate::mesh::SharedLitScene,
    ) {
        let mut shared_scene_prepared = false;
        if force_shared_scene {
            shared_lit_scene.prepare_with_right(
                device,
                uploader,
                mesh_shared.resources(),
                camera,
                right_camera,
                lighting,
                shadow_view,
                shadow_sampler,
                ibl_env,
                grab_view,
                lit,
            );
            shared_scene_prepared = true;
        }
        for &batch_id in batch_order {
            let Some(batch) = batches.get_id_mut(batch_id) else {
                continue;
            };
            if batch.instances.is_empty() && !batch.pass.is_retained() {
                continue;
            }
            if skip_unretained_batches && !batch.pass.is_retained() {
                continue;
            }
            let probe_env = offscreen.probe_env(&batch.key);
            let needs_bevel = batch.bevel && scene.box_bevel.abs() > 1e-6;
            if !needs_bevel && probe_env.is_none() {
                if !shared_scene_prepared {
                    shared_lit_scene.prepare_with_right(
                        device,
                        uploader,
                        mesh_shared.resources(),
                        camera,
                        right_camera,
                        lighting,
                        shadow_view,
                        shadow_sampler,
                        ibl_env,
                        grab_view,
                        lit,
                    );
                    shared_scene_prepared = true;
                }
                batch.uses_shared_scene_bg = true;
                batch.upload_instances(device, uploader);
            } else {
                batch.uses_shared_scene_bg = false;
                let mut batch_lighting = lighting.clone();
                if needs_bevel {
                    batch_lighting.bevel = scene.box_bevel;
                } else {
                    batch_lighting =
                        batch_lighting.with_ibl(scene.environment_intensity.max(0.0), 0.0);
                }
                batch.pass.set_frame_bindings(lit);
                batch.track_instance_writes(|batch| {
                    batch.pass.upload_lit_ibl_with_right(
                        device,
                        uploader,
                        camera,
                        right_camera,
                        &batch_lighting,
                        shadow_view,
                        shadow_sampler,
                        probe_env.or(ibl_env),
                        grab_view,
                        &batch.instances,
                    );
                });
            }
        }
    }

    #[cfg(feature = "skinned")]
    #[expect(
        clippy::too_many_arguments,
        reason = "uploads SkinnedMeshPass scene lighting and per-character joint palettes without reborrowing Renderer"
    )]
    fn upload_skinned_pass(
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        camera: &Camera,
        right_camera: Option<&Camera>,
        lighting: &SceneLighting,
        lit: &LitFrameBindings,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        ibl_env: Option<&IblEnvironment>,
        grab_view: Option<&wgpu::TextureView>,
        formats: crate::TargetFormats,
        multiview_mask: Option<std::num::NonZeroU32>,
        mesh_shared: &crate::mesh::SharedMeshPipelines,
        material_bgs: &super::MaterialBindCache,
        skinned_pass_slot: &mut Option<SkinnedMeshPass>,
        scratch: &PrepareScratch,
    ) {
        if !scratch.skinned_items.is_empty() {
            let skin_calls: Vec<SkinnedBatchDraw<'_>> = scratch
                .skinned_items
                .iter()
                .map(|item| SkinnedBatchDraw {
                    mesh_id: item.mesh_id,
                    uniforms: item.uniforms.as_ref(),
                    key: item.pipeline,
                    material_bg: material_bgs.get(item.tex),
                    cast_shadow: item.cast_shadow && item.pipeline.blend == GpuBlendMode::Opaque,
                })
                .collect();
            let shared = Arc::clone(mesh_shared.resources());
            let skinned_pass = skinned_pass_slot.get_or_insert_with(|| {
                SkinnedMeshPass::with_shared_resources_multiview(
                    device,
                    formats,
                    multiview_mask,
                    shared,
                )
            });
            skinned_pass.ensure_formats_with_multiview(formats, multiview_mask);
            skinned_pass.set_frame_bindings(lit);
            skinned_pass.prepare_batch_lit_ibl_with_right(
                device,
                uploader,
                camera,
                right_camera,
                lighting,
                shadow_view,
                shadow_sampler,
                ibl_env,
                grab_view,
                &skin_calls,
            );
        } else if let Some(skinned_pass) = skinned_pass_slot {
            skinned_pass.prepare_batch_lit_ibl_with_right(
                device,
                uploader,
                camera,
                right_camera,
                lighting,
                shadow_view,
                shadow_sampler,
                ibl_env,
                grab_view,
                &[],
            );
        }
    }

    /// Uploads custom WGSL `ShaderMaterial` draw calls (opaque + sorted transparent).
    #[expect(
        clippy::too_many_arguments,
        reason = "prepares custom ShaderPass uniforms, textures, and stereo lighting"
    )]
    pub(super) fn upload_custom_shaders(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: Option<&mut wgpu::CommandEncoder>,
        scene: &Scene,
        camera: &Camera,
        right_camera: Option<&Camera>,
        bg: [f32; 3],
        fog: Option<Fog>,
        frame: u64,
        lit: &LitFrameBindings,
        scratch: &mut PrepareScratch,
    ) {
        if scratch.shader_items.is_empty() {
            if let Some(shader_pass) = &mut self.shader_pass {
                shader_pass.clear_prepared();
            }
            return;
        }
        let (fog_color, fog_near, fog_far) = match fog {
            Some(f) => (f.color, f.near, f.far),
            None => (bg, 0.0, 0.0),
        };
        let relic_scene = RelicScene::from_camera(camera, fog_color, fog_near, fog_far, scene.time);
        let right_relic_scene = right_camera
            .map(|rc| RelicScene::from_camera(rc, fog_color, fog_near, fog_far, scene.time));
        let shader_direct_exposure =
            (!self.hdr_output && self.direct_exposure_configured).then_some(self.direct_exposure);
        let meshes = scene.meshes();
        let calls: Vec<ShaderDrawCall<'_>> = scratch
            .shader_items
            .iter()
            .filter_map(|item| {
                let shader = meshes.get(item.entry_index)?.shader.as_ref()?;
                let (mesh_id, _, mesh) = &self.shader_meshes.get(&item.key)?.value;
                scratch
                    .shader_tri_counts
                    .push((mesh.indices.len() / 3) as u64);
                let mut textures = [None; 4];
                for (slot, key) in textures.iter_mut().zip(item.tex) {
                    *slot = self.textures.get(key).map(GpuTexture2D::view);
                }
                let sampler = item
                    .tex
                    .iter()
                    .find_map(|k| self.textures.get(*k))
                    .map(GpuTexture2D::sampler);
                Some(ShaderDrawCall {
                    mesh_id: *mesh_id,
                    mesh,
                    wgsl: &shader.wgsl,
                    is_fragment_only: shader.is_fragment_only,
                    key: item.pipeline,
                    world: item.world,
                    custom: shader.uniforms,
                    sampler,
                    textures,
                })
            })
            .collect();
        let mut uploader =
            crate::upload::BufferUploader::new(&mut self.staging_belt, encoder, queue);
        let formats = self.formats;
        let multiview_mask = self.multiview_mask;
        let cache = self.pipeline_cache.as_wgpu();
        let shader_pass = self.shader_pass.get_or_insert_with(|| {
            ShaderPass::with_hook(device, formats, multiview_mask, self.color_hook.as_ref())
                .with_pipeline_cache(cache)
        });
        shader_pass.ensure_formats_with_multiview(formats, multiview_mask);
        #[cfg(feature = "audio-reactive")]
        shader_pass.update_audio_spectrum_with(&mut uploader, scene.audio_spectrum());
        shader_pass.prepare_stereo_lit_with(
            device,
            &mut uploader,
            &relic_scene,
            right_relic_scene.as_ref(),
            shader_direct_exposure,
            &calls,
            frame,
            lit,
        );
    }

    /// Tessellates and uploads camera-facing 3D ribbon curves for the current frame.
    pub(super) fn upload_ribbons(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: Option<&mut wgpu::CommandEncoder>,
        scene: &Scene,
        camera: &Camera,
    ) {
        let shift = scene.world_origin.0 - self.floating_origin.active_origin.0;
        let shift_pt = |p: glam::Vec3| {
            if shift == glam::DVec3::ZERO {
                p
            } else {
                (p.as_dvec3() + shift).as_vec3()
            }
        };
        for curve in scene.ribbons() {
            match curve {
                RibbonCurve::Bezier {
                    p0,
                    ctrl,
                    p1,
                    width,
                    color,
                    segments,
                } => push_ribbon(
                    &mut self.ribbon_verts,
                    shift_pt(*p0),
                    shift_pt(*ctrl),
                    shift_pt(*p1),
                    *width,
                    *color,
                    *segments,
                    camera.eye,
                ),
                RibbonCurve::Polyline {
                    points,
                    closed,
                    width,
                    color,
                } => {
                    if shift == glam::DVec3::ZERO {
                        push_polyline_ribbon(
                            &mut self.ribbon_verts,
                            points,
                            *closed,
                            *width,
                            *color,
                            camera.eye,
                        );
                    } else {
                        let shifted: Vec<glam::Vec3> =
                            points.iter().map(|p| shift_pt(*p)).collect();
                        push_polyline_ribbon(
                            &mut self.ribbon_verts,
                            &shifted,
                            *closed,
                            *width,
                            *color,
                            camera.eye,
                        );
                    }
                }
            }
        }
        let mut uploader =
            crate::upload::BufferUploader::new(&mut self.staging_belt, encoder, queue);
        if !self.ribbon_verts.is_empty() {
            let cap = self.ribbon_vertex_capacity;
            let formats = self.formats;
            let camera_binding = &self.camera_binding;
            let ribbons = self.ribbons.get_or_insert_with(|| {
                RibbonPass::with_hook(
                    device,
                    camera_binding,
                    formats,
                    cap,
                    self.color_hook.as_ref(),
                )
            });
            ribbons.ensure_capacity(device, self.ribbon_verts.len());
            ribbons.upload_with(&mut uploader, &self.ribbon_verts);
        } else if let Some(ribbons) = &mut self.ribbons {
            ribbons.upload_with(&mut uploader, &[]);
        }
    }

    /// Finalizes GPU-driven culling indirect batches and static opaque [`wgpu::RenderBundle`]s.
    pub(super) fn finalize_gpu_cull_and_bundles(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        target_size: Option<[u32; 2]>,
        gpu_cull_mode: Option<Option<&Camera>>,
    ) {
        match gpu_cull_mode {
            Some(None) => {
                self.promote_opaque_batches_to_gpu_cull(device, queue, camera, None, target_size);
                self.prepare_gpu_cull_for_bundle(device, camera, None, target_size);
                self.prepare_opaque_bundle(device);
            }
            Some(Some(stereo_right)) => {
                self.opaque_bundle.pause_for_view();
                self.promote_opaque_batches_to_gpu_cull(
                    device,
                    queue,
                    camera,
                    Some(stereo_right),
                    target_size,
                );
                self.prepare_gpu_cull_for_bundle(device, camera, Some(stereo_right), target_size);
            }
            None => {
                self.opaque_bundle.pause_for_view();
            }
        }
    }
}
