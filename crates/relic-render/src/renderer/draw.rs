//! Recording of a prepared frame: the shadow-atlas pass and the opaque, transmissive and
//! transparent phases of the main pass.

use relic_core::{NodeId, Scene};

use super::bundles::TrackedMeshEncoder;
use super::{ActiveBackdrop, LineDraw, MeshDraw, Renderer, SortedDraw, TransmissiveDraw};
use crate::mesh::{
    ActiveMeshDrawState, MeshColorMode, MeshDrawEncoder, OpaqueColorMode, lit_layout_kind,
};
use crate::target::OffscreenTarget;

/// Whether `node` or one of its ancestors is marked for the selection outline.
pub(super) fn is_node_outlined(scene: &Scene, mut node: NodeId) -> bool {
    if scene.outlined_nodes().is_empty() {
        return false;
    }
    loop {
        if scene.is_outlined(node) {
            return true;
        }
        match scene.graph().node(node).and_then(|n| n.parent) {
            Some(parent) => node = parent,
            None => return false,
        }
    }
}

impl Renderer {
    /// Enables or disables the camera opaque depth pre-pass (default `true`).
    ///
    /// When enabled, [`Self::encode_into`] and everything built on it record a fragment-free
    /// (`fragment: None`, `CompareFunction::Less`) depth pass over purely opaque meshes before
    /// shading opaque color with `CompareFunction::Equal` and `depth_write_enabled: false`, while
    /// alpha-cutout (`AlphaMode::Mask`), dithered LOD cross-fade, skeletal, VAT, and custom-shader
    /// draws execute in the color pass with `CompareFunction::LessEqual` and depth writing.
    ///
    /// [`Self::prepare`] + [`Self::draw`] into a caller-owned render pass always shade in a single
    /// pass without requiring a preceding depth pre-pass.
    pub fn set_depth_prepass(&mut self, enabled: bool) {
        self.depth_prepass = enabled;
    }

    /// Whether the camera opaque depth pre-pass is enabled (see [`Self::set_depth_prepass`]).
    #[inline]
    pub fn depth_prepass(&self) -> bool {
        self.depth_prepass
    }

    /// Sets the shadow-map receiver filtering tier (default [`crate::ShadowQuality::High`]).
    ///
    /// [`crate::ShadowQuality::Medium`] switches to 4-tap IGN-rotated PCF without PCSS blocker
    /// search, and [`crate::ShadowQuality::Low`] uses a single hardware bilinear comparison tap.
    pub fn set_shadow_quality(&mut self, quality: crate::ShadowQuality) {
        self.shadow_quality = quality;
        self.single_tap_shadows = matches!(quality, crate::ShadowQuality::Low);
    }

    /// Active shadow-map receiver filtering tier (see [`Self::set_shadow_quality`]).
    #[inline]
    pub fn shadow_quality(&self) -> crate::ShadowQuality {
        self.shadow_quality
    }

    /// Sets the linear exposure multiplier applied before the built-in AgX tone mapping when
    /// rendering directly without [`crate::EffectComposer`] (default `1.0`).
    ///
    /// Ignored when rendering through [`crate::EffectComposer`] (which applies its own HDR
    /// exposure and tone-mapping operator).
    pub fn set_direct_exposure(&mut self, exposure: f32) {
        self.direct_exposure_configured = true;
        self.direct_exposure = if exposure.is_finite() && exposure > 0.0 {
            exposure
        } else {
            1.0
        };
    }

    /// Active direct-mode linear exposure multiplier (see [`Self::set_direct_exposure`]).
    #[inline]
    pub fn direct_exposure(&self) -> f32 {
        self.direct_exposure
    }

    /// Sets a base texture mip-level bias (`-2.0..=2.0`, default `0.0`) applied to material
    /// texture lookups in the main view.
    ///
    /// A slight negative bias (for example `-0.5` paired with `4×–8×` anisotropic filtering)
    /// sharpens textures in VR / sub-native render-scale modes at zero extra GPU pass cost.
    pub fn set_texture_lod_bias(&mut self, bias: f32) {
        self.lit_frame.base_texture_lod_bias = if bias.is_finite() {
            bias.clamp(-2.0, 2.0)
        } else {
            0.0
        };
    }

    /// Active base texture mip-level bias (see [`Self::set_texture_lod_bias`]).
    #[expect(
        clippy::misnamed_getters,
        reason = "returns the caller-configured base_texture_lod_bias rather than the transient per-frame TAA upscaling bias"
    )]
    #[inline]
    pub fn texture_lod_bias(&self) -> f32 {
        self.lit_frame.base_texture_lod_bias
    }

    /// Sets the square pixel dimension of the internal [`crate::ShadowAtlas`] (default
    /// [`crate::SHADOW_ATLAS_SIZE`] = `4096`, clamped to `2..=max_texture_dimension_2d`).
    ///
    /// Lowering this to `1024` or `2048` on mobile / VR GPUs cuts shadow rasterization fill-rate
    /// and shadow texture cache footprint by `4×–16×`.
    pub fn set_shadow_atlas_size(&mut self, size: u32) {
        self.shadow_atlas.set_size(&self.device, size);
        self.shadow_cache.invalidate();
    }

    /// Current square pixel dimension of the internal [`crate::ShadowAtlas`].
    #[inline]
    pub fn shadow_atlas_size(&self) -> u32 {
        self.shadow_atlas.size()
    }

    /// Enables or disables opaque-scene color and depth capture behind [`relic_core::Water`]
    /// surfaces (default `true`).
    ///
    /// Disabling this on mobile / VR TBDR GPUs keeps water rendering inside a single render pass
    /// (`StoreOp::Discard` on MSAA color and depth) without splitting the pass or copying the
    /// scene color/depth buffers per eye, shading water with its deep color and environment
    /// reflections instead of underwater refraction.
    pub fn set_water_scene_capture(&mut self, enabled: bool) {
        self.water_scene_capture = enabled;
    }

    /// Whether opaque-scene capture behind water surfaces is enabled (see
    /// [`Self::set_water_scene_capture`]).
    #[inline]
    pub fn water_scene_capture(&self) -> bool {
        self.water_scene_capture
    }

    /// Whether a GPU Geometry Clipmaps [`crate::TerrainPass`] has been lazily allocated on this
    /// renderer (remains `false` with zero VRAM / zero pipelines while no terrain is active).
    #[cfg(feature = "terrain-clipmaps")]
    #[inline]
    pub fn has_terrain_pass(&self) -> bool {
        self.terrain.is_some()
    }

    /// Live toroidal Clipmap Virtual Texture diagnostics from [`crate::TerrainPass`], when active.
    #[cfg(feature = "terrain-clipmaps")]
    #[inline]
    pub fn terrain_vt_stats(&self) -> Option<crate::terrain::TerrainVtStats> {
        self.terrain
            .as_ref()
            .and_then(crate::terrain::TerrainPass::vt_stats)
    }

    /// Whether an analytical Cubic-Bezier [`crate::GrassPass`] has been lazily allocated on this
    /// renderer (remains `false` with zero VRAM / zero pipelines while no grass field is active).
    #[cfg(feature = "grass-blades")]
    #[inline]
    pub fn has_grass_pass(&self) -> bool {
        self.grass.is_some()
    }

    /// Whether an illuminated volumetric [`crate::DustMotesPass`] has been lazily allocated on this
    /// renderer (remains `false` with zero VRAM / zero pipelines while dust motes are disabled).
    #[cfg(feature = "dust-motes")]
    #[inline]
    pub fn has_dust_motes_pass(&self) -> bool {
        self.dust_motes.is_some()
    }

    #[cfg(feature = "dust-motes")]
    pub(super) fn prepare_dust_motes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        camera: &relic_core::Camera,
        lighting: &crate::mesh::SceneLighting,
        target_size: [u32; 2],
    ) {
        if let Some(motes_cfg) = scene.dust_motes.as_ref().filter(|m| m.active()) {
            let light_info = crate::dust_motes::DustMotesLightInfo::from_lighting(lighting);
            let pass = self.dust_motes.get_or_insert_with(|| {
                crate::dust_motes::DustMotesPass::with_hook(
                    device,
                    self.formats,
                    self.color_hook.as_ref(),
                )
            });
            pass.prepare(
                device,
                queue,
                scene,
                motes_cfg,
                camera,
                self.formats,
                target_size,
                &self.shadow_atlas,
                light_info,
                self.hdr_output,
            );
        } else if let Some(pass) = &mut self.dust_motes {
            pass.clear_frame();
        }
    }

    #[cfg(feature = "grass-blades")]
    pub(super) fn prepare_grass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        camera: &relic_core::Camera,
        lighting: &crate::mesh::SceneLighting,
    ) {
        if let Some(grass_cfg) = scene.grass.as_ref().filter(|g| g.active()) {
            let shadow_info = crate::grass::GrassShadowInfo::from_lighting(lighting);
            let pass = self.grass.get_or_insert_with(|| {
                crate::grass::GrassPass::with_hook(device, self.formats, self.color_hook.as_ref())
            });
            pass.prepare(
                device,
                queue,
                scene,
                grass_cfg,
                camera,
                self.formats,
                &self.shadow_atlas,
                shadow_info,
                self.hdr_output,
            );
        } else if let Some(pass) = &mut self.grass {
            pass.clear_frame();
        }
    }

    #[cfg(feature = "terrain-clipmaps")]
    pub(super) fn prepare_terrain(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        camera: &relic_core::Camera,
        lighting: &crate::mesh::SceneLighting,
    ) {
        if let Some(terrain_cfg) = scene.terrain.as_ref().filter(|t| t.active()) {
            let shadow_info = crate::terrain::TerrainShadowInfo::from_lighting(lighting);
            let pass = self.terrain.get_or_insert_with(|| {
                crate::terrain::TerrainPass::with_hook(
                    device,
                    self.formats,
                    self.color_hook.as_ref(),
                )
            });
            pass.prepare(
                device,
                queue,
                scene,
                terrain_cfg,
                camera,
                self.formats,
                &self.shadow_atlas,
                shadow_info,
                self.hdr_output,
            );
        } else if let Some(pass) = &mut self.terrain {
            pass.clear_frame();
        }
    }

    /// Records the camera opaque depth pre-pass onto `encoder` when enabled and `target` owns a
    /// depth attachment and at least one solid opaque draw is queued, returning `true` when the
    /// depth buffer was initialized by the pre-pass.
    pub(super) fn encode_depth_prepass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenTarget,
    ) -> bool {
        if !self.depth_prepass || !target.has_depth() || !self.has_solid_opaque_draws() {
            return false;
        }
        let timestamps = self.pass_timestamps("depth prepass");
        let Some(mut pass) = target.begin_depth_prepass(encoder, timestamps) else {
            return false;
        };
        self.record_depth_prepass_draws(&mut pass);
        true
    }

    #[cfg(feature = "xr")]
    pub(super) fn encode_depth_prepass_eye(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: crate::xr::EyeTarget<'_>,
        viewport: Option<[u32; 2]>,
    ) -> bool {
        if !self.depth_prepass || !target.has_depth() || !self.has_solid_opaque_draws() {
            return false;
        }
        let timestamps = self.pass_timestamps("depth prepass");
        let Some(mut pass) = target.begin_depth_prepass(encoder, timestamps) else {
            return false;
        };
        if let Some([vw, vh]) = viewport {
            pass.set_viewport(0.0, 0.0, vw as f32, vh as f32, 0.0, 1.0);
            pass.set_scissor_rect(0, 0, vw, vh);
        }
        self.record_depth_prepass_draws(&mut pass);
        true
    }

    fn record_depth_prepass_draws(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_bind_group(0, &self.depth_camera_bg, &[]);
        let mut active_double_sided: Option<bool> = None;
        let mut active_batch_ptr = 0usize;
        for draw in self.solid_opaque_draws() {
            if draw.bindless_collapsed {
                continue;
            }
            let Some(batch) = self.batches.get_id(draw.batch_id) else {
                continue;
            };
            let ds = draw.pipeline.double_sided;
            if active_double_sided != Some(ds) {
                pass.set_pipeline(self.mesh_shared.depth_pipeline(ds));
                active_double_sided = Some(ds);
            }
            batch
                .pass
                .draw_depth_prepass_tracked(pass, draw.range.clone(), &mut active_batch_ptr);
        }
        self.draw_bindless_depth_prepass(pass);
    }

    /// Records the shadow-atlas depth pass for the prepared frame onto `encoder` (a no-op when
    /// no light casts shadows), rendering both instanced static/LOD/morphed casters and
    /// [`crate::SkinnedMeshPass`] skeletal casters culled per shadow slot.
    ///
    /// [`Self::encode_into`] calls this automatically; when driving [`Self::prepare`] +
    /// [`Self::draw`] yourself, call it on the frame encoder *before* beginning the render pass
    /// that calls [`Self::draw`].
    pub fn encode_shadows(&mut self, encoder: &mut wgpu::CommandEncoder) {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum ActiveShadowPipe {
            None,
            DepthOnly,
            Cutout(bool),
        }

        self.shadow_atlas.ensure_dummy_cleared(encoder);
        #[cfg(feature = "virtual-shadows")]
        let vsm_cohosting = {
            let pass_name = if self.offscreen.pass.is_some() {
                "offscreen views"
            } else {
                "shadow maps"
            };
            let mut cohosting = false;
            if let Some(vsm) = &mut self.virtual_shadows {
                cohosting = vsm.is_cohosting_spot_shadows();
                if vsm.has_raster_work() {
                    let vsm_ts = crate::timing::pass_writes(
                        self.gpu_timer.as_ref().map(crate::timing::GpuTimer::passes),
                        pass_name,
                    );
                    vsm.encode_raster(encoder, &self.batches, &self.material_bgs, vsm_ts);
                }
            }
            cohosting
        };
        #[cfg(not(feature = "virtual-shadows"))]
        let vsm_cohosting = false;
        let count = self.shadow_count;
        if count == 0 {
            return;
        }
        let Some(shadow_pass) = &self.shadow_pass else {
            return;
        };
        let dirty_count = self.shadow_cache.dirty_count();
        if dirty_count == 0 {
            return;
        }
        let partial_update = vsm_cohosting || dirty_count < count;
        let load_op = if partial_update {
            wgpu::LoadOp::Load
        } else {
            wgpu::LoadOp::Clear(1.0)
        };
        let timestamps = if vsm_cohosting {
            None
        } else {
            self.pass_timestamps("shadow maps")
        };
        #[cfg(feature = "virtual-shadows")]
        let mut pass = match (vsm_cohosting, self.virtual_shadows.as_ref()) {
            (true, Some(vsm)) => vsm.begin_cohosted_spot_pass(encoder, timestamps),
            _ => self
                .shadow_atlas
                .begin_timed_pass_with_load(encoder, load_op, timestamps),
        };
        #[cfg(not(feature = "virtual-shadows"))]
        let mut pass = self
            .shadow_atlas
            .begin_timed_pass_with_load(encoder, load_op, timestamps);
        for slot in 0..count {
            if partial_update && !self.shadow_cache.is_dirty(slot) {
                continue;
            }
            if self.shadow_is_octa[slot] {
                if partial_update {
                    #[cfg(feature = "virtual-shadows")]
                    if vsm_cohosting {
                        crate::VirtualShadowPass::set_cohosted_tile_viewport(
                            &mut pass, slot, count,
                        );
                    } else {
                        self.shadow_atlas.set_tile_viewport(&mut pass, slot, count);
                    }
                    #[cfg(not(feature = "virtual-shadows"))]
                    self.shadow_atlas.set_tile_viewport(&mut pass, slot, count);
                    shadow_pass.clear_tile(&mut pass);
                }
                for hemi in 0..2 {
                    #[cfg(feature = "virtual-shadows")]
                    if vsm_cohosting {
                        crate::VirtualShadowPass::set_cohosted_hemisphere_viewport(
                            &mut pass, slot, count, hemi,
                        );
                    } else {
                        self.shadow_atlas
                            .set_tile_hemisphere_viewport(&mut pass, slot, count, hemi);
                    }
                    #[cfg(not(feature = "virtual-shadows"))]
                    self.shadow_atlas
                        .set_tile_hemisphere_viewport(&mut pass, slot, count, hemi);
                    if !self.shadow_draws[slot].is_empty() {
                        let slot_bg = shadow_pass.octa_slot_bind_group(slot, hemi);
                        let mut active_pipe = ActiveShadowPipe::None;
                        let mut active_batch_ptr = 0usize;
                        let mut active_mat_ptr = 0usize;
                        for draw in &self.shadow_draws[slot] {
                            let Some(batch) = self.batches.get_id(draw.batch_id) else {
                                continue;
                            };
                            if let Some((tex, double_sided)) = draw.cutout {
                                if active_pipe != ActiveShadowPipe::Cutout(double_sided) {
                                    shadow_pass.bind_octa_cutout_pipeline(&mut pass, double_sided);
                                    pass.set_bind_group(0, slot_bg, &[]);
                                    active_pipe = ActiveShadowPipe::Cutout(double_sided);
                                    active_mat_ptr = 0;
                                }
                                let mat_bg = self.material_bgs.get(tex);
                                batch.pass.draw_shadow_cutout_tracked(
                                    &mut pass,
                                    mat_bg,
                                    draw.range.clone(),
                                    &mut active_batch_ptr,
                                    &mut active_mat_ptr,
                                );
                            } else {
                                if active_pipe != ActiveShadowPipe::DepthOnly {
                                    shadow_pass.bind_octa_pipeline(&mut pass);
                                    pass.set_bind_group(0, slot_bg, &[]);
                                    active_pipe = ActiveShadowPipe::DepthOnly;
                                }
                                batch.pass.draw_shadow_tracked(
                                    &mut pass,
                                    draw.range.clone(),
                                    &mut active_batch_ptr,
                                );
                            }
                        }
                    }
                    #[cfg(feature = "skinned")]
                    if let Some(skinned_pass) = &self.skinned_pass {
                        for range in &self.skinned_shadow_draws[slot] {
                            skinned_pass.draw_octa_shadow_range(
                                &mut pass,
                                slot,
                                hemi,
                                range.clone(),
                            );
                        }
                    }
                    #[cfg(feature = "vat")]
                    if let Some(vat_pass) = &self.vat_pass {
                        for d in &self.vat_state.shadow_draws[slot] {
                            vat_pass.draw_octa_shadow(
                                &mut pass,
                                slot,
                                hemi,
                                d.double_sided,
                                d.carrier,
                                d.source_slot,
                                d.range.clone(),
                                d.eval_mode,
                            );
                        }
                    }
                }
                continue;
            }
            #[cfg(feature = "virtual-shadows")]
            if vsm_cohosting {
                crate::VirtualShadowPass::set_cohosted_tile_viewport(&mut pass, slot, count);
            } else {
                self.shadow_atlas.set_tile_viewport(&mut pass, slot, count);
            }
            #[cfg(not(feature = "virtual-shadows"))]
            self.shadow_atlas.set_tile_viewport(&mut pass, slot, count);
            if partial_update {
                shadow_pass.clear_tile(&mut pass);
            }
            if !self.shadow_draws[slot].is_empty() {
                let slot_bg = shadow_pass.slot_bind_group(slot);
                let mut active_pipe = ActiveShadowPipe::None;
                let mut active_batch_ptr = 0usize;
                let mut active_mat_ptr = 0usize;
                for draw in &self.shadow_draws[slot] {
                    let Some(batch) = self.batches.get_id(draw.batch_id) else {
                        continue;
                    };
                    if let Some((tex, double_sided)) = draw.cutout {
                        if active_pipe != ActiveShadowPipe::Cutout(double_sided) {
                            shadow_pass.bind_cutout_pipeline(&mut pass, double_sided);
                            pass.set_bind_group(0, slot_bg, &[]);
                            active_pipe = ActiveShadowPipe::Cutout(double_sided);
                            active_mat_ptr = 0;
                        }
                        let mat_bg = self.material_bgs.get(tex);
                        batch.pass.draw_shadow_cutout_tracked(
                            &mut pass,
                            mat_bg,
                            draw.range.clone(),
                            &mut active_batch_ptr,
                            &mut active_mat_ptr,
                        );
                    } else {
                        if active_pipe != ActiveShadowPipe::DepthOnly {
                            shadow_pass.bind_pipeline(&mut pass);
                            pass.set_bind_group(0, slot_bg, &[]);
                            active_pipe = ActiveShadowPipe::DepthOnly;
                        }
                        batch.pass.draw_shadow_tracked(
                            &mut pass,
                            draw.range.clone(),
                            &mut active_batch_ptr,
                        );
                    }
                }
            }
            #[cfg(feature = "skinned")]
            if let Some(skinned_pass) = &self.skinned_pass {
                for range in &self.skinned_shadow_draws[slot] {
                    skinned_pass.draw_shadow_range(&mut pass, slot, range.clone());
                }
            }
            #[cfg(feature = "vat")]
            if let Some(vat_pass) = &self.vat_pass {
                for d in &self.vat_state.shadow_draws[slot] {
                    vat_pass.draw_shadow_mode(
                        &mut pass,
                        slot,
                        d.double_sided,
                        d.carrier,
                        d.source_slot,
                        d.range.clone(),
                        d.eval_mode,
                    );
                }
            }
            #[cfg(feature = "meshlets")]
            if let Some(meshlet_pass) = &self.meshlet_pass {
                meshlet_pass.draw_shadow_slot(&mut pass, slot);
            }
        }
        drop(pass);
        self.shadow_cache.commit_rendered();
    }

    pub(super) fn draw_mesh_with_state<'a, E: MeshDrawEncoder<'a>>(
        &'a self,
        pass: &mut E,
        draw: &MeshDraw,
        mode: OpaqueColorMode,
        state: &mut ActiveMeshDrawState,
    ) {
        let color_mode = MeshColorMode::new(mode, draw.profile)
            .with_area_lights(self.lit_frame.has_area_lights)
            .with_single_tap_shadows(self.single_tap_shadows);
        #[cfg(feature = "compute")]
        if draw.is_gpu_indirect() {
            self.draw_gpu_indirect_mesh_with_state(pass, draw, color_mode, state);
            return;
        }
        let Some(batch) = self.batches.get_id(draw.batch_id) else {
            return;
        };
        let scene_bg = batch
            .uses_shared_scene_bg
            .then(|| self.shared_lit_scene.bind_group())
            .flatten();
        let material_bg = self.material_bgs.get(draw.tex);
        let detail_bg = self.detail_bind_group(draw.tex);
        batch.pass.draw_detailed_with_state(
            pass,
            draw.pipeline,
            color_mode,
            scene_bg,
            material_bg,
            detail_bg,
            draw.range.clone(),
            state,
        );
    }

    fn draw_lines(&self, pass: &mut wgpu::RenderPass<'_>, draws: &[LineDraw]) {
        if draws.is_empty() {
            return;
        }
        let Some(lines) = &self.lines else {
            return;
        };
        for d in draws {
            lines.draw_range(pass, d.range.clone(), d.blend, d.depth_write);
        }
    }

    pub(super) fn draw_opaque_phase(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_opaque_phase_with_prepass(pass, false);
    }

    pub(super) fn draw_opaque_phase_with_prepass(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        prepass_ran: bool,
    ) {
        self.draw_bindless_opaque(pass, prepass_ran);
        if let Some(bundle) = self.opaque_bundle.active_bundle_for(prepass_ran) {
            pass.execute_bundles(std::iter::once(bundle));
        } else {
            let mut mesh_state = ActiveMeshDrawState::default();
            let mut tracked = TrackedMeshEncoder::new(pass);
            let solid_mode = if prepass_ran {
                OpaqueColorMode::SolidAfterPrepass
            } else {
                OpaqueColorMode::Solid
            };
            for draw in self.solid_opaque_draws() {
                if draw.bindless_collapsed {
                    continue;
                }
                tracked.notify_layout(lit_layout_kind(draw.pipeline, draw.profile));
                self.draw_mesh_with_state(&mut tracked, draw, solid_mode, &mut mesh_state);
            }
            for draw in self.nonsolid_opaque_draws() {
                if draw.bindless_collapsed {
                    continue;
                }
                tracked.notify_layout(lit_layout_kind(draw.pipeline, draw.profile));
                self.draw_mesh_with_state(
                    &mut tracked,
                    draw,
                    OpaqueColorMode::Standard,
                    &mut mesh_state,
                );
            }
        }
        #[cfg(feature = "vat")]
        for draw in &self.vat_state.opaque_draws {
            self.draw_vat(pass, draw);
        }
        #[cfg(feature = "meshlets")]
        if let Some(meshlet_pass) = &self.meshlet_pass {
            meshlet_pass.draw_lit(pass, |raw_id| {
                self.material_bgs
                    .get(super::material_cache::MatTexId::from_raw(raw_id as u32))
            });
        }
        #[cfg(feature = "skinned")]
        if self.opaque_skinned_count > 0
            && let Some(skinned_pass) = &self.skinned_pass
        {
            skinned_pass.draw_range(pass, 0..self.opaque_skinned_count);
        }
        if self.opaque_shader_count > 0
            && let Some(shader_pass) = &self.shader_pass
        {
            shader_pass.draw_range(pass, 0..self.opaque_shader_count);
        }
        self.draw_lines(pass, &self.opaque_line_draws);
        #[cfg(feature = "wide-lines")]
        self.wide_lines.draw_opaque(pass);
        self.offscreen.draw_mirrors(pass);
        #[cfg(feature = "terrain-clipmaps")]
        if let Some(terrain) = &self.terrain {
            terrain.draw(pass);
        }
        if let Some(deformable) = &self.deformable {
            deformable.draw(pass);
        }
        #[cfg(feature = "grass-blades")]
        if let Some(grass) = &self.grass {
            grass.draw(pass);
        }
        self.draw_impostors(pass);
        match self.backdrop {
            ActiveBackdrop::None => {}
            ActiveBackdrop::Cubemap => {
                if let Some(skybox) = &self.skybox {
                    skybox.draw(pass);
                }
            }
            #[cfg(feature = "atmosphere")]
            ActiveBackdrop::Atmosphere => {
                self.atmosphere.draw_sky(pass);
            }
        }
    }

    pub(super) fn draw_transmissive_and_transparent_phase(&self, pass: &mut wgpu::RenderPass<'_>) {
        // Water covers the opaque scene it shows, and what is transparent blends over it.
        self.offscreen.water.draw(pass);
        self.draw_over_water(pass);
    }

    /// What lies on the opaque scene and reads the copies taken of it: decals, ReSTIR DI, and indirect light.
    pub(super) fn draw_over_opaque(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.offscreen.pass.is_none()
            && !self.scene_capture.any()
            && let Some(restir_di) = &self.restir_di
        {
            restir_di.draw_resolve(pass);
        }
        if self.offscreen.pass.is_none()
            && let Some(sdf_shadows) = &self.sdf_shadows
        {
            sdf_shadows.draw(pass);
        }
        self.decals.draw(pass);
        #[cfg(feature = "dynamic-gi")]
        if self.offscreen.pass.is_none()
            && let Some(dynamic_gi) = &self.dynamic_gi
        {
            dynamic_gi.draw_composite(pass);
        }
    }

    /// What [`Self::draw_transmissive_and_transparent_phase`] draws after the water.
    pub(super) fn draw_over_water(&self, pass: &mut wgpu::RenderPass<'_>) {
        let mut mesh_state = ActiveMeshDrawState::default();
        let mut tracked = TrackedMeshEncoder::new(pass);
        for draw in &self.transmissive_draws {
            match draw {
                TransmissiveDraw::Mesh(mesh) => {
                    tracked.notify_layout(lit_layout_kind(mesh.pipeline, mesh.profile));
                    self.draw_mesh_with_state(
                        &mut tracked,
                        mesh,
                        OpaqueColorMode::Standard,
                        &mut mesh_state,
                    );
                }
                #[cfg(feature = "vat")]
                TransmissiveDraw::Vat(vat) => {
                    self.draw_vat(tracked.inner_mut_and_reset(&mut mesh_state), vat);
                }
                #[cfg(feature = "skinned")]
                TransmissiveDraw::Skinned(range) => {
                    if let Some(skinned_pass) = &self.skinned_pass {
                        skinned_pass.draw_range(
                            tracked.inner_mut_and_reset(&mut mesh_state),
                            range.clone(),
                        );
                    }
                }
            }
        }

        for draw in &self.sorted_draws {
            match draw {
                SortedDraw::Mesh(mesh) => {
                    let mode = if mesh.solid {
                        OpaqueColorMode::Blended
                    } else {
                        OpaqueColorMode::Standard
                    };
                    tracked.notify_layout(lit_layout_kind(mesh.pipeline, mesh.profile));
                    self.draw_mesh_with_state(&mut tracked, mesh, mode, &mut mesh_state);
                }
                #[cfg(feature = "vat")]
                SortedDraw::Vat(vat) => {
                    self.draw_vat(tracked.inner_mut_and_reset(&mut mesh_state), vat);
                }
                #[cfg(feature = "skinned")]
                SortedDraw::Skinned(range) => {
                    if let Some(skinned_pass) = &self.skinned_pass {
                        skinned_pass.draw_range(
                            tracked.inner_mut_and_reset(&mut mesh_state),
                            range.clone(),
                        );
                    }
                }
                SortedDraw::Shader(range) => {
                    if let Some(shader_pass) = &self.shader_pass {
                        shader_pass.draw_range(
                            tracked.inner_mut_and_reset(&mut mesh_state),
                            range.clone(),
                        );
                    }
                }
                SortedDraw::Sprite(sprite) => {
                    if let Some(sprites) = &self.sprites {
                        let bg = sprite
                            .tex
                            .and_then(|k| self.sprite_bgs.get(&k))
                            .map(|c| &c.value);
                        sprites.draw_range_probe_lit(
                            tracked.inner_mut_and_reset(&mut mesh_state),
                            sprite.range.clone(),
                            bg,
                            sprite.additive,
                            sprite.depth_write,
                            sprite.probe_lit,
                        );
                    }
                }
            }
        }

        let pass = tracked.into_inner();
        self.draw_transparent_primitives_tail(pass);
    }

    pub(super) fn draw_transparent_primitives_tail(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_lines(pass, &self.transparent_line_draws);
        #[cfg(feature = "wide-lines")]
        self.wide_lines.draw_transparent(pass);
        if let Some(points) = &self.points {
            for draw in &self.points_draws {
                let bg = draw
                    .tex
                    .and_then(|k| self.points_bgs.get(&k))
                    .map(|c| &c.value);
                points.draw_range_probe_lit(
                    pass,
                    draw.range.clone(),
                    bg,
                    draw.additive,
                    draw.depth_write,
                    draw.probe_lit,
                );
            }
        }
        if !self.ribbon_verts.is_empty()
            && let Some(ribbons) = &self.ribbons
        {
            ribbons.draw(pass, &self.camera_binding);
        }
        self.vfx.draw(pass);
        #[cfg(feature = "dust-motes")]
        if let Some(dust_motes) = &self.dust_motes {
            dust_motes.draw(pass);
        }
    }

    /// Records all prepared draws into `pass`: opaque meshes, opaque skinned meshes, opaque custom
    /// shaders, opaque lines, and optional HDR [`crate::SkyboxPass`], then back-to-front transmissive and
    /// transparent draws, translucent lines, point clouds, and ribbons (call [`Self::prepare`] and
    /// [`Self::encode_shadows`] first).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_opaque_phase(pass);
        self.draw_transmissive_and_transparent_phase(pass);
    }
}
