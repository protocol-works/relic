//! [`Renderer`] integration for [`crate::meshlet::MeshletPass`] (`--features meshlets`):
//! collection, texture & shadow-caster registration, two-phase GPU Hi-Z cluster culling, depth
//! pre-pass stamping, lit PBR drawing, and [`relic_core::MeshletStats`] readback.

use std::sync::Arc;

use glam::Mat4;
use relic_core::{Camera, Frustum, MeshletStats, Scene, transform_aabb};

use super::material_cache::MatTexId;
use super::pipeline_key::{is_solid_opaque, mesh_pipeline_key};
use super::scratch::Bounds;
use super::{Renderer, offscreen};
#[cfg(feature = "compute")]
use crate::meshlet::ClusterCullPhase;
use crate::meshlet::{MeshletPass, MeshletPrepareItem};
use crate::target::OffscreenTarget;

#[derive(Debug)]
pub(super) struct CollectedMeshlet {
    pub entry_index: usize,
    pub world: Mat4,
    pub world_aabb: Option<relic_core::Aabb>,
    pub in_camera: bool,
    pub tex: Option<MatTexId>,
    pub pipeline_key: crate::mesh::MeshPipelineKey,
    pub solid_opaque: bool,
}

impl Renderer {
    /// Whether a [`MeshletPass`] has been lazily allocated on this renderer (remains `false` with
    /// zero VRAM / zero pipelines while a scene contains no [`relic_core::MeshletMesh`] entries).
    #[inline]
    pub fn has_meshlet_pass(&self) -> bool {
        self.meshlet_pass.is_some()
    }

    /// Synchronous [`MeshletStats`] from the most recently prepared frame's CPU DAG cut (exact on
    /// CPU fallback; use [`Self::read_meshlet_stats`] after submission to read back exact GPU
    /// compute Hi-Z & cone culling counters).
    #[inline]
    pub fn meshlet_stats(&self) -> MeshletStats {
        self.meshlet_pass
            .as_ref()
            .map_or_else(MeshletStats::default, MeshletPass::last_stats)
    }

    /// Sets the default [`relic_core::MeshletVisibilityMode`] for solid opaque meshlet draws.
    pub fn set_meshlet_visibility_mode(&mut self, mode: relic_core::MeshletVisibilityMode) {
        self.meshlet_pass
            .get_or_insert_with(|| {
                MeshletPass::with_shared_resources(
                    &self.device,
                    self.formats,
                    Arc::clone(self.mesh_shared.resources()),
                )
            })
            .set_visibility_mode(mode);
    }

    /// Returns whether the active adapter supports the packed `R32Uint` visibility-buffer
    /// deferred PBR resolve path (`max_storage_buffers_per_shader_stage >= 6`).
    #[inline]
    pub fn supports_meshlet_visibility_buffer(&self) -> bool {
        self.device.limits().max_storage_buffers_per_shader_stage >= 6
    }

    /// Returns the renderer's active default [`relic_core::MeshletVisibilityMode`].
    #[inline]
    pub fn meshlet_visibility_mode(&self) -> relic_core::MeshletVisibilityMode {
        self.meshlet_pass.as_ref().map_or(
            relic_core::MeshletVisibilityMode::Forward,
            MeshletPass::visibility_mode,
        )
    }

    /// Sets the pass-wide [`relic_core::MeshletVisDebugMode`] override on the internal
    /// [`MeshletPass`].
    pub fn set_meshlet_debug_mode(&mut self, mode: relic_core::MeshletVisDebugMode) {
        self.meshlet_pass
            .get_or_insert_with(|| {
                MeshletPass::with_shared_resources(
                    &self.device,
                    self.formats,
                    Arc::clone(self.mesh_shared.resources()),
                )
            })
            .set_debug_mode(mode);
    }

    /// Returns the active pass-wide [`relic_core::MeshletVisDebugMode`].
    #[inline]
    pub fn meshlet_debug_mode(&self) -> relic_core::MeshletVisDebugMode {
        self.meshlet_pass.as_ref().map_or(
            relic_core::MeshletVisDebugMode::Shaded,
            MeshletPass::debug_mode,
        )
    }

    /// Enables or disables the `16×16` compute tile-classified deferred visibility-buffer shading
    /// fast path (`--features compute`, default `true`; `false` forces the portable fullscreen
    /// fragment resolve path).
    pub fn set_meshlet_compute_tile_shading(&mut self, enabled: bool) {
        let pass = self.meshlet_pass.get_or_insert_with(|| {
            MeshletPass::with_shared_resources(
                &self.device,
                self.formats,
                Arc::clone(self.mesh_shared.resources()),
            )
        });
        let cfg = pass.config().with_compute_tile_shading(enabled);
        pass.set_config(cfg);
    }

    /// Returns whether `16×16` compute tile-classified deferred visibility-buffer shading is
    /// enabled in [`MeshletConfig`].
    #[inline]
    pub fn meshlet_compute_tile_shading(&self) -> bool {
        self.meshlet_pass
            .as_ref()
            .is_none_or(|p| p.config().compute_tile_shading)
    }

    /// Returns whether the `16×16` visibility-buffer tile classifier uses `subgroupOr`
    /// (`wgpu::Features::SUBGROUP`).
    #[inline]
    pub fn uses_subgroup_visbuf_tile_classifier(&self) -> bool {
        self.meshlet_pass
            .as_ref()
            .is_some_and(MeshletPass::uses_subgroup_tile_classifier)
    }

    /// Registers a pass-level [`relic_core::GpuMeshletMaterial`] palette indexed by
    /// [`relic_core::MeshletInstance::material_index`].
    pub fn set_meshlet_materials(&mut self, materials: &[relic_core::GpuMeshletMaterial]) {
        self.meshlet_pass
            .get_or_insert_with(|| {
                MeshletPass::with_shared_resources(
                    &self.device,
                    self.formats,
                    Arc::clone(self.mesh_shared.resources()),
                )
            })
            .set_materials(materials);
    }

    /// Reads back exact [`MeshletStats`] (`total_clusters`, `drawn_clusters`, `drawn_triangles`,
    /// `culled_frustum`, `culled_cone`, `culled_lod`, `culled_hiz`) from the most recently
    /// submitted frame.
    pub fn read_meshlet_stats(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<MeshletStats, crate::RenderError> {
        let Some(pass) = self.meshlet_pass.as_ref() else {
            return Ok(MeshletStats::default());
        };
        pass.read_stats(device, queue)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "collects visible and off-camera shadow-casting MeshletMesh entries in a single pass"
    )]
    pub(super) fn collect_meshlets(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        worlds: &[Mat4],
        camera: &Camera,
        camera_frustum: &Frustum,
        collect_shadow_casters: bool,
        frame: u64,
        caster_bounds: &mut Bounds,
        out: &mut Vec<CollectedMeshlet>,
    ) {
        out.clear();
        let entries = scene.meshlet_meshes();
        if entries.is_empty() {
            if let Some(pass) = self.meshlet_pass.as_mut() {
                pass.clear_frame();
            }
            return;
        }

        let visible_nodes = scene.graph().world_visibility_slice();
        let max_draw_distance = self.offscreen.max_draw_distance();
        let formats = self.formats;
        let shared = Arc::clone(self.mesh_shared.resources());

        for (idx, entry) in entries.iter().enumerate() {
            if entry.dag.is_empty()
                || !visible_nodes
                    .get(entry.node.index())
                    .copied()
                    .unwrap_or(false)
            {
                continue;
            }
            let world = worlds
                .get(entry.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let world_aabb = entry.local_bounds().map(|b| transform_aabb(b, world));
            if !offscreen::within_draw_distance(
                camera.eye,
                world_aabb,
                world.w_axis.truncate(),
                max_draw_distance,
            ) {
                self.stats.culled_meshes += 1;
                continue;
            }

            let cull_frustum = entry
                .cull_camera
                .as_ref()
                .map_or(*camera_frustum, Frustum::from_camera);
            let in_camera = !entry.frustum_culled
                || world_aabb.is_none_or(|b| cull_frustum.intersects_aabb(&b));

            let mut pipeline_key = mesh_pipeline_key(&entry.material);
            pipeline_key.double_sided = entry.is_double_sided();
            let solid_opaque = is_solid_opaque(&entry.material, pipeline_key, 0.0);

            if !in_camera {
                self.stats.culled_meshes += 1;
                if !(collect_shadow_casters && entry.cast_shadow && solid_opaque) {
                    continue;
                }
            }

            if collect_shadow_casters
                && entry.cast_shadow
                && solid_opaque
                && let Some(wb) = world_aabb
            {
                caster_bounds.add_aabb(wb);
            }

            let tex = if in_camera
                && entry.effective_debug_mode() == relic_core::MeshletVisDebugMode::Shaded
            {
                let resolved =
                    self.resolve_material_textures(device, queue, scene, &entry.material, frame);
                if self.textures.streaming().enabled
                    && resolved != super::material_cache::NO_TEXTURES
                {
                    let fp = match world_aabb.filter(|_| entry.frustum_culled) {
                        Some(wb) => {
                            let (c, r) = relic_core::bounding_sphere_of_aabb(wb);
                            relic_core::projected_texture_footprint_px(
                                camera,
                                c,
                                r,
                                self.effective_viewport_height_px(),
                            )
                        }
                        None => f32::INFINITY,
                    };
                    self.record_mat_tex_demand(resolved, fp, frame);
                }
                Some(resolved)
            } else {
                None
            };

            self.meshlet_pass
                .get_or_insert_with(|| {
                    MeshletPass::with_shared_resources(device, formats, Arc::clone(&shared))
                })
                .ensure_dag_uploaded(&entry.dag, frame);

            out.push(CollectedMeshlet {
                entry_index: idx,
                world,
                world_aabb,
                in_camera,
                tex,
                pipeline_key,
                solid_opaque,
            });
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "uploads prepared MeshletPass scene lighting, draw uniforms, shadow tiles, and CPU/GPU cluster cuts without reborrowing Renderer"
    )]
    pub(super) fn upload_meshlet_pass(
        queue: &wgpu::Queue,
        uploader: &mut crate::upload::BufferUploader<'_>,
        scene: &Scene,
        camera: &Camera,
        right_camera: Option<&Camera>,
        lighting: &crate::mesh::SceneLighting,
        lit: &crate::irradiance_volume::LitFrameBindings,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        ibl_env: Option<&crate::ibl::IblEnvironment>,
        grab_view: Option<&wgpu::TextureView>,
        formats: crate::TargetFormats,
        viewport_height: f32,
        use_gpu_cull: bool,
        shadow_is_octa: &[bool; crate::shadow::MAX_SHADOW_MAPS],
        collected: &[CollectedMeshlet],
        shadow_frustums: &[Frustum],
        meshlet_pass_slot: &mut Option<MeshletPass>,
        stats: &mut crate::RenderStats,
    ) {
        let Some(pass) = meshlet_pass_slot.as_mut() else {
            return;
        };
        pass.ensure_formats(formats);
        if collected.is_empty() {
            pass.clear_frame();
            return;
        }
        let entries = scene.meshlet_meshes();
        let vh = viewport_height.max(1.0);

        let items: Vec<MeshletPrepareItem<'_>> = collected
            .iter()
            .filter_map(|c| {
                let e = entries.get(c.entry_index)?;
                Some(MeshletPrepareItem {
                    dag: &e.dag,
                    material: &e.material,
                    world: c.world,
                    instances: &e.instances,
                    world_aabb: c.world_aabb,
                    in_camera: c.in_camera,
                    lod_error_threshold_px: e.lod_error_threshold_px,
                    debug_cluster_colors: e.debug_cluster_colors,
                    debug_mode: e.effective_debug_mode(),
                    material_index: e.material_index,
                    materials: &e.materials,
                    cull_camera: e.cull_camera,
                    receive_shadow: e.receive_shadow,
                    cast_shadow: e.cast_shadow,
                    frustum_culled: e.frustum_culled,
                    visibility_mode: e.visibility_mode,
                    pipeline_key: c.pipeline_key,
                    solid_opaque: c.solid_opaque,
                    mat_tex_slot: c.tex.map(|t| t.raw() as usize),
                })
            })
            .collect();

        pass.prepare_scene_draws(
            queue,
            uploader,
            camera,
            right_camera,
            lighting,
            lit,
            shadow_view,
            shadow_sampler,
            ibl_env,
            grab_view,
            vh,
            use_gpu_cull,
            &items,
            shadow_frustums,
            shadow_is_octa,
        );

        let mstats = pass.last_stats();
        let camera_draws = items.iter().filter(|i| i.in_camera).count() as u32;
        stats.instances = stats.instances.saturating_add(camera_draws);
        stats.draw_calls = stats.draw_calls.saturating_add(camera_draws);
        stats.triangles = stats
            .triangles
            .saturating_add(u64::from(mstats.drawn_triangles));
    }

    /// Executes single-phase or disocclusion-safe two-phase GPU Hi-Z meshlet cluster culling
    /// unified with the camera opaque depth pre-pass.
    pub(super) fn encode_cull_and_depth_prepass_with_meshlets(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &Camera,
        target: &OffscreenTarget,
    ) -> bool {
        let has_meshlets = self
            .meshlet_pass
            .as_ref()
            .is_some_and(MeshletPass::has_draws);
        if !has_meshlets {
            return self.encode_cull_and_depth_prepass(device, queue, encoder, camera, target);
        }

        #[cfg(feature = "compute")]
        if self.offscreen.pass.is_none()
            && self
                .meshlet_pass
                .as_ref()
                .is_some_and(MeshletPass::has_gpu_culled_draws)
        {
            return self.encode_gpu_meshlet_two_phase(device, queue, encoder, camera, target);
        }

        // Non-compute / CPU-cut fallback: run standard depth prepass, then stamp solid meshlets
        // into depth if depth_prepass is enabled.
        let mut prepass_ran =
            self.encode_cull_and_depth_prepass(device, queue, encoder, camera, target);
        if self.depth_prepass && target.has_depth() {
            if prepass_ran {
                if let Some(mut pass) = target.begin_depth_prepass_load(encoder)
                    && let Some(mp) = self.meshlet_pass.as_ref()
                {
                    mp.draw_depth_prepass(&mut pass);
                }
            } else if let Some(mut pass) =
                target.begin_depth_prepass(encoder, self.pass_timestamps("depth prepass"))
            {
                if let Some(mp) = self.meshlet_pass.as_ref() {
                    mp.draw_depth_prepass(&mut pass);
                }
                prepass_ran = true;
            }
        }
        if let Some(mp) = self.meshlet_pass.as_mut()
            && mp.has_visbuf_draws()
        {
            let seed = if target.samples() == 1 && prepass_ran {
                target.depth_view()
            } else {
                None
            };
            mp.encode_visbuf_pass(queue, encoder, target.width(), target.height(), seed);
        }
        prepass_ran
    }

    #[cfg(feature = "compute")]
    fn encode_gpu_meshlet_two_phase(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &Camera,
        target: &OffscreenTarget,
    ) -> bool {
        let (w, h, samples) = (target.width(), target.height(), target.samples());
        if !self.depth_prepass || !target.has_depth() {
            let _ = self.encode_cull_and_depth_prepass(device, queue, encoder, camera, target);
            if let Some(mp) = self.meshlet_pass.as_mut() {
                mp.encode_gpu_cull(queue, encoder, ClusterCullPhase::SinglePhase, false);
                if mp.has_visbuf_draws() {
                    mp.encode_visbuf_pass(queue, encoder, w, h, None);
                }
            }
            return false;
        }

        let (two_phase, frozen) = self.meshlet_pass.as_ref().map_or((false, false), |mp| {
            (mp.prior_hiz_valid((w, h)), mp.any_frozen_cull())
        });

        if frozen && two_phase {
            // Frozen cull camera: test directly against the frozen camera's preserved Hi-Z pyramid!
            let prepass_ran =
                self.encode_cull_and_depth_prepass(device, queue, encoder, camera, target);
            if let Some(mp) = self.meshlet_pass.as_mut() {
                mp.encode_gpu_cull(queue, encoder, ClusterCullPhase::SinglePhase, true);
            }
            let out = self.stamp_meshlets_into_depth(encoder, target, prepass_ran);
            if let Some(mp) = self.meshlet_pass.as_mut()
                && mp.has_visbuf_draws()
            {
                let seed = if samples == 1 && out {
                    target.depth_view()
                } else {
                    None
                };
                mp.encode_visbuf_pass(queue, encoder, w, h, seed);
            }
            return out;
        }

        if two_phase {
            // True Two-Phase GPU Hi-Z Culling:
            // 1. Phase 1 (Early): cull against `cur_frustum` + `cur_cone` + `prev_hiz`.
            if let Some(mp) = self.meshlet_pass.as_mut() {
                mp.encode_gpu_cull(queue, encoder, ClusterCullPhase::TwoPhaseEarly, true);
            }
            // 2. Run regular depth prepass + stamp Phase-1 early meshlet survivors into depth.
            let reg_prepass =
                self.encode_cull_and_depth_prepass(device, queue, encoder, camera, target);
            let prepass_ran = self.stamp_meshlets_into_depth(encoder, target, reg_prepass);
            // 3. Build current-frame `HiZPyramid` from the combined depth buffer.
            if let (Some(depth_view), Some(mp)) = (target.depth_view(), self.meshlet_pass.as_mut())
            {
                mp.build_hiz_from_depth(queue, encoder, depth_view, w, h, samples, camera);
                // 4. Phase 2 (Late Disocclusion): test Phase-1 occluded candidates against `cur_hiz`.
                mp.encode_gpu_cull(queue, encoder, ClusterCullPhase::TwoPhaseLate, true);
                if mp.has_visbuf_draws() {
                    let seed = if samples == 1 && prepass_ran {
                        target.depth_view()
                    } else {
                        None
                    };
                    mp.encode_visbuf_pass(queue, encoder, w, h, seed);
                }
            }
            return prepass_ran;
        }

        // Frame 0 / resize (no prior meshlet Hi-Z yet):
        // Run regular depth prepass first (walls/floors/occluders). If regular geometry wrote depth,
        // build `cur_hiz` immediately so walls occlude hidden meshlet clusters even on Frame 0!
        let reg_prepass =
            self.encode_cull_and_depth_prepass(device, queue, encoder, camera, target);
        if reg_prepass {
            if let (Some(depth_view), Some(mp)) = (target.depth_view(), self.meshlet_pass.as_mut())
            {
                mp.build_hiz_from_depth(queue, encoder, depth_view, w, h, samples, camera);
                mp.encode_gpu_cull(queue, encoder, ClusterCullPhase::SinglePhase, true);
            }
            let prepass_ran = self.stamp_meshlets_into_depth(encoder, target, true);
            if let Some(mp) = self.meshlet_pass.as_mut()
                && mp.has_visbuf_draws()
            {
                let seed = if samples == 1 && prepass_ran {
                    target.depth_view()
                } else {
                    None
                };
                mp.encode_visbuf_pass(queue, encoder, w, h, seed);
            }
            if let (Some(depth_view), Some(mp)) = (target.depth_view(), self.meshlet_pass.as_mut())
            {
                mp.build_hiz_from_depth(queue, encoder, depth_view, w, h, samples, camera);
            }
            prepass_ran
        } else {
            if let Some(mp) = self.meshlet_pass.as_mut() {
                mp.encode_gpu_cull(queue, encoder, ClusterCullPhase::SinglePhase, false);
            }
            let prepass_ran = self.stamp_meshlets_into_depth(encoder, target, false);
            if let Some(mp) = self.meshlet_pass.as_mut()
                && mp.has_visbuf_draws()
            {
                let seed = if samples == 1 && prepass_ran {
                    target.depth_view()
                } else {
                    None
                };
                mp.encode_visbuf_pass(queue, encoder, w, h, seed);
            }
            if prepass_ran
                && let (Some(depth_view), Some(mp)) =
                    (target.depth_view(), self.meshlet_pass.as_mut())
            {
                mp.build_hiz_from_depth(queue, encoder, depth_view, w, h, samples, camera);
            }
            prepass_ran
        }
    }

    #[cfg(feature = "compute")]
    fn stamp_meshlets_into_depth(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenTarget,
        depth_already_initialized: bool,
    ) -> bool {
        let Some(mp) = self.meshlet_pass.as_ref() else {
            return depth_already_initialized;
        };
        if depth_already_initialized {
            if let Some(mut pass) = target.begin_depth_prepass_load(encoder) {
                mp.draw_depth_prepass(&mut pass);
            }
            true
        } else if let Some(mut pass) =
            target.begin_depth_prepass(encoder, self.pass_timestamps("depth prepass"))
        {
            mp.draw_depth_prepass(&mut pass);
            true
        } else {
            false
        }
    }
}
