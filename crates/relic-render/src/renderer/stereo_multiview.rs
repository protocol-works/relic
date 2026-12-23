//! Single-pass stereoscopic (`VK_KHR_multiview`), hidden-area visibility mask
//! (`XR_KHR_visibility_mask`), and quarter-resolution Application SpaceWarp (`XR_FB_space_warp`)
//! entry points on [`Renderer`].

use glam::Vec3;
use relic_core::{Camera, Scene, XrEye, XrStereoViews};

#[cfg(feature = "compute")]
use super::opaque::GpuIndirectKind;
use super::shadow_cache::PrepareEyeMode;
use super::{GeoBatch, Renderer};
#[cfg(feature = "compute")]
use crate::compute::cull::{EARLY_INDIRECT_OFFSET, LATE_INDIRECT_OFFSET};
use crate::xr::{
    MultiviewTarget, STEREO_MULTIVIEW_MASK, SpaceWarpMotionTarget, begin_space_warp_pass,
};

/// Angular radius (radians) below which a static single-instance mesh is left out of the
/// Application SpaceWarp pass: half a texel of a motion-vector image at the roughly
/// quarter-of-eye resolution OpenXR runtimes recommend (about `0.45°` per texel). The surface
/// behind it supplies the depth and motion there, which differ by less than the texel resolves.
const SPACE_WARP_MIN_ANGULAR_RADIUS: f32 = 0.0035;

/// Whether instance `index` of `batch` is a sub-texel speck seen from `eye`: its bounding sphere
/// about the instance origin subtends less than [`SPACE_WARP_MIN_ANGULAR_RADIUS`].
fn sub_texel_instance(batch: &GeoBatch, index: u32, eye: Vec3) -> bool {
    let (Some(instance), Some(aabb)) =
        (batch.instances.get(index as usize), batch.mesh.local_aabb())
    else {
        return false;
    };
    subtends_under_half_texel(
        aabb,
        Vec3::from_slice(&instance.scale_fog[..3]),
        Vec3::from_slice(&instance.pos_emissive[..3]),
        eye,
    )
}

/// Whether a mesh with local bounds `aabb`, per-axis `scale` and origin `center` subtends less
/// than [`SPACE_WARP_MIN_ANGULAR_RADIUS`] from `eye`. The bounding sphere about the origin holds
/// whatever the rotation.
fn subtends_under_half_texel(aabb: relic_core::Aabb, scale: Vec3, center: Vec3, eye: Vec3) -> bool {
    let radius = (aabb.min.abs().max(aabb.max.abs()) * scale.abs()).length();
    radius < center.distance(eye) * SPACE_WARP_MIN_ANGULAR_RADIUS
}

/// Orders `(double_sided, batch_order, start, end)` draws by sidedness, batch and first instance,
/// then merges each run of contiguous instance ranges of one batch into a single draw.
fn coalesce_space_warp_runs(runs: &mut Vec<(bool, u32, u32, u32)>) {
    runs.sort_unstable();
    let mut merged = 0_usize;
    for i in 0..runs.len() {
        let run = runs[i];
        if let Some(last) = merged.checked_sub(1).and_then(|m| runs.get_mut(m))
            && last.0 == run.0
            && last.1 == run.1
            && last.3 == run.2
        {
            last.3 = run.3;
            continue;
        }
        runs[merged] = run;
        merged += 1;
    }
    runs.truncate(merged);
}

impl Renderer {
    /// Clears previous-frame camera and per-object motion history used by
    /// [`Self::encode_space_warp_motion_into`].
    ///
    /// Call on scene cuts, zone transitions, or instant teleports so Application SpaceWarp emits
    /// zero motion vectors on the first frame of the new view instead of smearing across the cut.
    pub fn reset_space_warp_history(&mut self) {
        self.space_warp.reset_history();
        self.motion.begin_frame(false);
    }

    /// Records the quarter-resolution Application SpaceWarp (`XR_FB_space_warp`) motion-vector
    /// (`Rgba16Float`) and depth (`Depth32Float`) pass over the opaque meshes prepared by the
    /// immediately preceding [`Self::encode_stereo_multiview_into`] or [`Self::encode_stereo_into`]
    /// call.
    ///
    /// Emits OpenXR-NDC motion deltas (`curr_ndc - prev_ndc`, `+X` right, `+Y` up, `+Z` `0..=1`)
    /// and hardware depth (`0.0` near to `1.0` far) for static geometry, redraws dynamic moved
    /// instances with their previous-frame transforms (hands, held items, moving props), and fills
    /// uncovered sky pixels with rotation-only far-plane motion.
    pub fn encode_space_warp_motion_into(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        stereo_views: &XrStereoViews,
        target: SpaceWarpMotionTarget<'_>,
    ) {
        let left_cam = stereo_views.left_camera();
        let right_cam = stereo_views.right_camera();
        let curr_vp = [left_cam.view_proj(), right_cam.view_proj()];
        let sky_vp = |cam: &Camera| {
            let mut view_rot = cam.view_matrix();
            view_rot.w_axis = glam::Vec4::W;
            cam.proj_matrix() * view_rot
        };
        let curr_sky_vp = [sky_vp(&left_cam), sky_vp(&right_cam)];
        let is_multiview = matches!(target, SpaceWarpMotionTarget::Multiview { .. });
        let has_moved = self.motion.has_moved();
        if has_moved {
            self.motion.upload_with_queue(device, queue);
        }
        self.space_warp
            .prepare(device, queue, curr_vp, curr_sky_vp, is_multiview, has_moved);

        // The motion pass binds no material textures, so draws the opaque phase keeps apart by
        // texture share one pipeline here: order them by sidedness, batch and first instance,
        // then merge contiguous instance ranges into one draw.
        let eye = stereo_views.center_camera().eye;
        let mut runs = std::mem::take(&mut self.space_warp.runs);
        runs.clear();
        for draw in self.solid_opaque_draws() {
            if draw.is_gpu_indirect() || draw.range.start >= draw.range.end {
                continue;
            }
            let Some(batch) = self.batches.get(&draw.key) else {
                continue;
            };
            let Ok(order) = u32::try_from(batch.order) else {
                continue;
            };
            if draw.range.end - draw.range.start == 1
                && sub_texel_instance(batch, draw.range.start, eye)
            {
                continue;
            }
            runs.push((
                draw.pipeline.double_sided,
                order,
                draw.range.start,
                draw.range.end,
            ));
        }
        coalesce_space_warp_runs(&mut runs);

        let Some(bg) = self.space_warp.bind_group() else {
            self.space_warp.runs = runs;
            return;
        };

        let draw_opaque_and_sky =
            |pass: &mut wgpu::RenderPass<'_>,
             pipes: &[wgpu::RenderPipeline; 2],
             dyn_pipes: Option<&[wgpu::RenderPipeline; 2]>,
             sky_pipe: Option<&wgpu::RenderPipeline>| {
                let mut active_ds: Option<bool> = None;
                let mut active_batch_ptr: usize = 0;
                pass.set_bind_group(0, bg, &[]);
                for &(ds, order, start, end) in &runs {
                    let Some(batch) = self
                        .batch_order
                        .get(order as usize)
                        .and_then(|key| self.batches.get(key))
                    else {
                        continue;
                    };
                    if active_ds != Some(ds) {
                        pass.set_pipeline(&pipes[usize::from(ds)]);
                        active_ds = Some(ds);
                    }
                    batch
                        .pass
                        .draw_shadow_tracked(pass, start..end, &mut active_batch_ptr);
                }
                #[cfg(feature = "compute")]
                for draw in self.solid_opaque_draws() {
                    if !draw.is_gpu_indirect() {
                        continue;
                    }
                    let (Some(batch), Some(culler)) =
                        (self.batches.get(&draw.key), self.gpu_cull.culler.as_ref())
                    else {
                        continue;
                    };
                    let ds = draw.pipeline.double_sided;
                    if active_ds != Some(ds) {
                        pass.set_pipeline(&pipes[usize::from(ds)]);
                        active_ds = Some(ds);
                    }
                    match draw.gpu_indirect {
                        GpuIndirectKind::Direct => {}
                        GpuIndirectKind::RetainedCompacted => {
                            if let Some(cb) = culler.batch(&draw.key) {
                                batch.pass.draw_depth_prepass_indirect(
                                    pass,
                                    &cb.early_instance_buf,
                                    &cb.indirect_args_buf,
                                    EARLY_INDIRECT_OFFSET,
                                    &mut active_batch_ptr,
                                );
                                if cb.two_phase_this_frame
                                    && let Some(late_buf) = cb.late_instance_buf.as_ref()
                                {
                                    batch.pass.draw_depth_prepass_indirect(
                                        pass,
                                        late_buf,
                                        &cb.indirect_args_buf,
                                        LATE_INDIRECT_OFFSET,
                                        &mut active_batch_ptr,
                                    );
                                }
                            }
                        }
                        GpuIndirectKind::AutoBatchCompacted(slot) => {
                            if let Some(aslot) = culler.auto_batches.slot(slot) {
                                batch.pass.draw_depth_prepass_indirect(
                                    pass,
                                    &aslot.early_instance_buf,
                                    &aslot.indirect_args_buf,
                                    EARLY_INDIRECT_OFFSET,
                                    &mut active_batch_ptr,
                                );
                                if aslot.two_phase_this_frame
                                    && let Some(late_buf) = aslot.late_instance_buf.as_ref()
                                {
                                    batch.pass.draw_depth_prepass_indirect(
                                        pass,
                                        late_buf,
                                        &aslot.indirect_args_buf,
                                        LATE_INDIRECT_OFFSET,
                                        &mut active_batch_ptr,
                                    );
                                }
                            }
                        }
                        GpuIndirectKind::WholeDrawIndirect(slot) => {
                            let (early_off, late_off) =
                                self.whole_draw_indirect_offsets(slot, draw.solid);
                            batch.pass.draw_depth_prepass_indirect_slice(
                                pass,
                                draw.range.clone(),
                                &culler.whole_draws.indirect_args_buf,
                                early_off,
                                &mut active_batch_ptr,
                            );
                            if let Some(l_off) = late_off {
                                batch.pass.draw_depth_prepass_indirect_slice(
                                    pass,
                                    draw.range.clone(),
                                    &culler.whole_draws.indirect_args_buf,
                                    l_off,
                                    &mut active_batch_ptr,
                                );
                            }
                        }
                    }
                }
                if has_moved && let Some(dyn_p) = dyn_pipes {
                    let mut dyn_ds: Option<bool> = None;
                    let mut dyn_batch_ptr: usize = 0;
                    for draw in self.solid_opaque_draws() {
                        let (Some(batch), Some((prev_buf, moved))) = (
                            self.batches.get(&draw.key),
                            self.motion.moved_batch(&draw.key),
                        ) else {
                            continue;
                        };
                        let mut moved_runs =
                            super::motion::runs_within(moved, draw.range.clone()).peekable();
                        if moved_runs.peek().is_none() {
                            continue;
                        }
                        let ds = draw.pipeline.double_sided;
                        if dyn_ds != Some(ds) {
                            pass.set_pipeline(&dyn_p[usize::from(ds)]);
                            dyn_ds = Some(ds);
                        }
                        pass.set_vertex_buffer(2, prev_buf.slice(..));
                        for run in moved_runs {
                            batch
                                .pass
                                .draw_shadow_tracked(pass, run, &mut dyn_batch_ptr);
                        }
                    }
                }
                if let Some(sky) = sky_pipe {
                    pass.set_pipeline(sky);
                    pass.draw(0..3, 0..1);
                }
            };

        match target {
            SpaceWarpMotionTarget::Multiview {
                motion_array,
                depth_array,
            } => {
                if let Some(pipes) = self.space_warp.multiview_pipelines() {
                    let mut pass = begin_space_warp_pass(
                        encoder,
                        motion_array,
                        depth_array,
                        STEREO_MULTIVIEW_MASK,
                        None,
                    );
                    draw_opaque_and_sky(
                        &mut pass,
                        pipes,
                        self.space_warp.dynamic_multiview_pipelines(),
                        self.space_warp.sky_multiview_pipeline(),
                    );
                }
            }
            SpaceWarpMotionTarget::Stereo {
                left_motion,
                right_motion,
                left_depth,
                right_depth,
            } => {
                if let Some(pipes) = self.space_warp.eye_pipelines(XrEye::Left) {
                    let mut pass =
                        begin_space_warp_pass(encoder, left_motion, left_depth, None, None);
                    draw_opaque_and_sky(
                        &mut pass,
                        pipes,
                        self.space_warp.dynamic_eye_pipelines(XrEye::Left),
                        self.space_warp.sky_eye_pipeline(XrEye::Left),
                    );
                }
                if let Some(pipes) = self.space_warp.eye_pipelines(XrEye::Right) {
                    let mut pass =
                        begin_space_warp_pass(encoder, right_motion, right_depth, None, None);
                    draw_opaque_and_sky(
                        &mut pass,
                        pipes,
                        self.space_warp.dynamic_eye_pipelines(XrEye::Right),
                        self.space_warp.sky_eye_pipeline(XrEye::Right),
                    );
                }
            }
        }
        self.space_warp.runs = runs;
    }

    /// Configures (or clears) per-eye hidden-area visibility mask meshes (`XR_KHR_visibility_mask`)
    /// drawn at `z = 0.0` (`ColorWrites::EMPTY`) at the start of every stereo eye pass so TBDR
    /// early-Z / LRZ skips fragment shading in the occluded lens corners.
    ///
    /// Vertices are tangent-space `[tan_x, tan_y]` coordinates on the `z = -1` view plane, indexed
    /// as a triangle list. Pass `(None, None)` to disable hidden-area masking.
    pub fn set_hidden_area_masks(
        &mut self,
        left: Option<(&[[f32; 2]], &[u32])>,
        right: Option<(&[[f32; 2]], &[u32])>,
    ) {
        self.hidden_area_mask.set_masks(left, right);
    }

    /// Pre-configures internal pipeline caches (`SharedMeshPipelines`, `SkyboxPass`,
    /// `AtmosphereState`, `SkinnedMeshPass`, `ShaderPass`) for single-pass stereoscopic
    /// `VK_KHR_multiview` (`multiview_mask = 0b11`) targeting `formats` (supporting `1×`, `2×`,
    /// and `4×` MSAA when [`crate::supports_multisample_array`] is active on `device`).
    ///
    /// Call this (alongside [`Self::set_hdr_output`]`(false)` / [`Self::set_direct_exposure`] when
    /// rendering Direct LDR) before [`Self::warm_scene`] so startup and transition pre-warming
    /// compiles the exact multiview pipelines used by [`Self::encode_stereo_multiview_into`] rather
    /// than monocular pipelines that would be discarded on the first stereo frame.
    pub fn configure_stereo_multiview(
        &mut self,
        device: &wgpu::Device,
        formats: crate::context::TargetFormats,
    ) {
        if crate::supports_multiview(device) {
            let samples = crate::normalize_multiview_samples(device, formats.samples);
            let mv_formats = crate::context::TargetFormats { samples, ..formats };
            self.ensure_formats_with_multiview(device, mv_formats, STEREO_MULTIVIEW_MASK);
        } else {
            self.ensure_formats(device, formats);
        }
    }

    /// Returns `true` when `device` supports [`wgpu::Features::MULTIVIEW`] at the renderer's
    /// active target sample count (`1×`, or `2×`/`4×` MSAA with
    /// [`wgpu::Features::MULTISAMPLE_ARRAY`]), and `scene` only uses render passes supported by
    /// [`Self::encode_stereo_multiview_into`] (standard/instanced PBR meshes, skinned meshes,
    /// custom WGSL shaders, skybox/atmosphere backdrop, points, and non-capturing water).
    ///
    /// Callers can check this before choosing between single-pass stereo multiview and the
    /// two-pass [`Self::encode_stereo_into`] fallback (for example when planar mirrors, decals,
    /// ribbons, or screen-space refractive transmission are active).
    pub fn can_encode_stereo_multiview(&self, device: &wgpu::Device, scene: &Scene) -> bool {
        self.can_encode_stereo_multiview_with_samples(device, scene, self.formats.samples)
    }

    /// Like [`Self::can_encode_stereo_multiview`], checking support against an explicit candidate
    /// MSAA `samples` count (`1`, `2`, or `4`) rather than the renderer's currently configured
    /// [`crate::TargetFormats::samples`].
    pub fn can_encode_stereo_multiview_with_samples(
        &self,
        device: &wgpu::Device,
        scene: &Scene,
        samples: u32,
    ) -> bool {
        if !crate::supports_multiview_samples(device, samples) {
            return false;
        }
        if scene.cube_cameras().next().is_some() {
            return false;
        }
        if scene
            .reflectors()
            .iter()
            .any(|r| scene.graph().world_visible(r.node))
        {
            return false;
        }
        if !scene.ribbons().is_empty() {
            return false;
        }
        if scene
            .lines()
            .iter()
            .any(|l| scene.graph().world_visible(l.node))
        {
            return false;
        }
        if scene
            .sprites()
            .iter()
            .any(|s| scene.graph().world_visible(s.node))
        {
            return false;
        }
        if scene
            .decals()
            .iter()
            .any(|d| scene.graph().world_visible(d.node))
        {
            return false;
        }
        if scene.waters().iter().any(|w| {
            scene.graph().world_visible(w.node)
                && (self.water_scene_capture || w.surface.planar_reflection)
        }) {
            return false;
        }
        if scene.has_transmissive_materials() {
            if scene
                .meshes()
                .iter()
                .any(|m| scene.graph().world_visible(m.node) && m.material.transmission > 0.0)
            {
                return false;
            }
            if scene
                .instanced_meshes()
                .iter()
                .any(|m| scene.graph().world_visible(m.node) && m.mesh.material.transmission > 0.0)
            {
                return false;
            }
            if scene
                .batched_meshes()
                .iter()
                .any(|m| scene.graph().world_visible(m.node) && m.mesh.material.transmission > 0.0)
            {
                return false;
            }
            if scene
                .lods()
                .iter()
                .any(|l| scene.graph().world_visible(l.node) && l.material.transmission > 0.0)
            {
                return false;
            }
            #[cfg(feature = "skinned")]
            if scene
                .skinned_meshes()
                .iter()
                .any(|m| scene.graph().world_visible(m.node) && m.material.transmission > 0.0)
            {
                return false;
            }
        }
        #[cfg(feature = "vat")]
        if scene
            .vat_meshes()
            .iter()
            .any(|m| scene.graph().world_visible(m.node))
        {
            return false;
        }
        #[cfg(feature = "terrain-clipmaps")]
        if scene.terrain.as_ref().is_some_and(|t| t.active()) {
            return false;
        }
        #[cfg(feature = "grass-blades")]
        if scene.grass.as_ref().is_some_and(|g| g.active()) {
            return false;
        }
        true
    }

    /// Single-pass stereoscopic render using `VK_KHR_multiview` (`multiview_mask = 0b11`):
    /// prepares lighting, shadows, and union-frustum geometry **once**, then encodes a **single**
    /// multiview render pass into `target`'s 2-layer `D2Array` color/depth views.
    ///
    /// Check [`Self::can_encode_stereo_multiview`] before calling and fall back to
    /// [`Self::encode_stereo_into`] when `false`.
    pub fn encode_stereo_multiview_into(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        stereo_views: &XrStereoViews,
        target: MultiviewTarget<'_>,
    ) {
        let left_cam = stereo_views.left_camera();
        let right_cam = stereo_views.right_camera();
        let center_cam = stereo_views.center_camera();

        self.begin_timed_frame(encoder, None);
        self.motion.begin_frame(true);
        self.ensure_formats_with_multiview(device, target.formats, STEREO_MULTIVIEW_MASK);
        let active_size = target.active_extent();
        self.set_viewport_size(active_size[0], active_size[1]);
        self.render_offscreen_views(device, queue, Some(encoder), scene, &center_cam);

        self.prepare_for_mode(
            device,
            queue,
            Some(encoder),
            scene,
            &left_cam,
            Some(active_size),
            PrepareEyeMode::StereoMultiview {
                center_camera: &center_cam,
                right_camera: &right_cam,
            },
        );
        self.last_stereo_lighting_builds = 1;
        self.textures.flush_pending_mips(device, encoder);
        self.encode_gpu_cull_syncs(device, queue, encoder);
        let shadow_will_render = self.shadow_count > 0
            && self.shadow_pass.is_some()
            && self.shadow_cache.dirty_count() > 0;
        self.encode_shadows(encoder);
        self.last_stereo_shadow_passes = u32::from(shadow_will_render);

        if self.hidden_area_mask.is_active() {
            let mut uploader =
                crate::upload::BufferUploader::new(&mut self.staging_belt, Some(encoder), queue);
            self.hidden_area_mask.prepare(
                device,
                &mut uploader,
                target.formats,
                STEREO_MULTIVIEW_MASK,
                left_cam.proj_matrix(),
                right_cam.proj_matrix(),
            );
        }

        #[cfg(feature = "compute")]
        let prepass_ran = self.encode_multiview_cull_and_depth_prepass(
            device, queue, encoder, &left_cam, &right_cam, target,
        );
        #[cfg(not(feature = "compute"))]
        let prepass_ran = false;

        let clear = wgpu::Color {
            r: f64::from(scene.background[0]),
            g: f64::from(scene.background[1]),
            b: f64::from(scene.background[2]),
            a: 1.0,
        };
        {
            let ts = self.pass_timestamps("scene multiview");
            #[cfg(feature = "compute")]
            let mut pass = if prepass_ran {
                target.begin_after_depth_prepass(encoder, clear, ts)
            } else {
                target.begin_clear_pass(encoder, clear, ts)
            };
            #[cfg(not(feature = "compute"))]
            let mut pass = target.begin_clear_pass(encoder, clear, ts);
            if let Some([vw, vh]) = target.clamped_viewport() {
                pass.set_viewport(0.0, 0.0, vw as f32, vh as f32, 0.0, 1.0);
                pass.set_scissor_rect(0, 0, vw, vh);
            }
            self.hidden_area_mask.draw_multiview(&mut pass);
            self.draw_opaque_phase_with_prepass(&mut pass, prepass_ran);
            self.draw_transmissive_and_transparent_phase(&mut pass);
        }

        self.staging_belt.finish_and_recall_on_submit(encoder);
        self.end_timed_frame();
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use relic_core::Aabb;

    use super::{coalesce_space_warp_runs, subtends_under_half_texel};

    #[test]
    fn space_warp_runs_merge_contiguous_ranges_of_one_batch_across_texture_splits() {
        // The opaque phase splits batch 3 by texture into 0..4 and 4..9, interleaved with batch 1
        // and a double-sided batch 3 range; the motion pass needs one draw per contiguous run.
        let mut runs = vec![
            (false, 3, 4, 9),
            (false, 1, 0, 2),
            (true, 3, 9, 12),
            (false, 3, 0, 4),
            (false, 1, 5, 6),
        ];
        coalesce_space_warp_runs(&mut runs);
        assert_eq!(
            runs,
            [
                (false, 1, 0, 2),
                (false, 1, 5, 6),
                (false, 3, 0, 9),
                (true, 3, 9, 12)
            ]
        );
    }

    #[test]
    fn only_props_smaller_than_half_a_motion_texel_are_left_out() {
        let unit = Aabb::new(Vec3::splat(-0.5), Vec3::splat(0.5));
        let eye = Vec3::ZERO;
        // A 2 cm bolt 10 m away subtends ~1.7 mrad: under half a texel.
        assert!(subtends_under_half_texel(
            unit,
            Vec3::splat(0.02),
            Vec3::new(0.0, 0.0, -10.0),
            eye
        ));
        // The same bolt at arm's length, and a 1 m crate at 10 m, both stay in the pass.
        assert!(!subtends_under_half_texel(
            unit,
            Vec3::splat(0.02),
            Vec3::new(0.0, 0.0, -0.6),
            eye
        ));
        assert!(!subtends_under_half_texel(
            unit,
            Vec3::ONE,
            Vec3::new(0.0, 0.0, -10.0),
            eye
        ));
        // A long thin rail is kept by its length, whatever its thickness or a mirrored scale.
        assert!(!subtends_under_half_texel(
            unit,
            Vec3::new(-4.0, 0.01, 0.01),
            Vec3::new(0.0, 0.0, -10.0),
            eye
        ));
    }
}
