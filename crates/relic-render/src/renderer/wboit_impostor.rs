//! [`Renderer`] integration for Weighted Blended Order-Independent Transparency ([`OitMode`]) and
//! hardware-instanced Octahedral Impostors ([`crate::ImpostorPass`]).

use std::ops::Range;
use std::sync::Arc;

use glam::{Mat4, Vec3};
use relic_core::{Camera, Frustum, OitMode, Scene};

use crate::impostor::{GpuImpostorInstance, ImpostorDrawParams, ImpostorPass, build_uniforms};
use crate::mesh::{ActiveMeshDrawState, GpuBlendMode, OpaqueColorMode, lit_layout_kind};
use crate::shadow::GpuShadowSlot;
use crate::target::OffscreenTarget;
use crate::wboit::WboitState;

use super::bundles::TrackedMeshEncoder;
use super::{Cached, Renderer, SortedDraw};

/// One queued [`ImpostorPass`] draw range for the active camera view.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct ImpostorDraw {
    pub(super) atlas_key: (u64, u64),
    pub(super) uniform_slot: usize,
    pub(super) range: Range<u32>,
}

#[inline]
pub(super) const fn is_wboit_sorted_draw(draw: &SortedDraw) -> bool {
    match draw {
        SortedDraw::Mesh(mesh) => matches!(mesh.pipeline.blend, GpuBlendMode::Alpha),
        SortedDraw::Sprite(sprite) => !sprite.additive,
        _ => false,
    }
}

fn extract_directional_csm_slots(
    lighting: &crate::mesh::SceneLighting,
) -> ([GpuShadowSlot; 4], u32, [f32; 4], f32) {
    let mut slots = [GpuShadowSlot::default(); 4];
    let mut slot_count = 0_u32;
    if lighting.shadow_count > 0 {
        for light in &lighting.lights {
            if light.pos_kind[3].abs() < 0.5 && light.spot_shadow[2] >= 0.0 {
                let first = light.spot_shadow[2].round() as usize;
                let count = (light.spot_shadow[0].round() as usize).clamp(1, 4);
                let avail = (lighting.shadow_count as usize).saturating_sub(first);
                let n = count.min(avail).min(4);
                slots[..n].copy_from_slice(&lighting.shadows[first..(first + n)]);
                slot_count = n as u32;
                break;
            }
        }
    }
    (
        slots,
        slot_count,
        lighting.csm_splits,
        lighting.shadow_atlas_size.max(1.0),
    )
}

impl Renderer {
    /// Configures the renderer's transparency compositing mode ([`OitMode`], default
    /// [`OitMode::Sorted`]).
    ///
    /// When either [`Self::oit_mode`] or [`Scene::oit_mode`] is [`OitMode::WeightedBlended`],
    /// translucent alpha-blended meshes and non-additive sprites render through McGuire & Bavoil
    /// (2013) Weighted Blended Order-Independent Transparency (`Rgba16Float` + `R8Unorm` MRT +
    /// fullscreen composite).
    pub fn set_oit_mode(&mut self, mode: OitMode) {
        self.oit_mode = mode;
    }

    /// Transparency compositing mode configured on this renderer (default [`OitMode::Sorted`]).
    #[inline]
    pub fn oit_mode(&self) -> OitMode {
        self.oit_mode
    }

    /// Whether reusable WBOIT MRT attachments (`Rgba16Float` + `R8Unorm`) are currently allocated
    /// on this renderer (stays `false` with zero VRAM while only [`OitMode::Sorted`] is used).
    #[inline]
    pub fn has_wboit_targets(&self) -> bool {
        self.wboit.as_ref().is_some_and(|w| w.targets.is_some())
    }

    /// Whether an [`ImpostorPass`] has been lazily allocated on this renderer (stays `false` with
    /// zero VRAM and zero compiled pipelines while no octahedral impostors are rendered).
    #[inline]
    pub fn has_impostor_pass(&self) -> bool {
        self.impostors.is_some()
    }

    #[inline]
    pub(super) fn wboit_active_for(&self, scene: &Scene) -> bool {
        (self.oit_mode.is_weighted_blended() || scene.oit_mode.is_weighted_blended())
            && self.sorted_draws.iter().any(is_wboit_sorted_draw)
    }

    #[inline]
    pub(super) fn has_pre_wboit_transparent_work(&self, water_first: bool) -> bool {
        if water_first {
            !self.transmissive_draws.is_empty()
        } else {
            let has_over_opaque = self.decals.has_draws()
                || self.has_active_sdf_shadows()
                || (self.offscreen.pass.is_none()
                    && !self.scene_capture.any()
                    && self
                        .restir_di
                        .as_ref()
                        .is_some_and(crate::restir_di::RestirDiPass::has_draws))
                || {
                    #[cfg(feature = "dynamic-gi")]
                    {
                        self.offscreen.pass.is_none()
                            && self
                                .dynamic_gi
                                .as_ref()
                                .is_some_and(crate::dynamic_gi::DynamicGiPass::has_draws)
                    }
                    #[cfg(not(feature = "dynamic-gi"))]
                    {
                        false
                    }
                };
            has_over_opaque
                || self.offscreen.water.draw_count() > 0
                || !self.transmissive_draws.is_empty()
        }
    }

    pub(super) fn draw_pre_wboit_phase(&self, pass: &mut wgpu::RenderPass<'_>, water_first: bool) {
        if !water_first {
            self.draw_over_opaque(pass);
            self.offscreen.water.draw(pass);
        }
        let mut mesh_state = ActiveMeshDrawState::default();
        let mut tracked = TrackedMeshEncoder::new(pass);
        for draw in &self.transmissive_draws {
            match draw {
                super::TransmissiveDraw::Mesh(mesh) => {
                    tracked.notify_layout(lit_layout_kind(mesh.pipeline, mesh.profile));
                    self.draw_mesh_with_state(
                        &mut tracked,
                        mesh,
                        OpaqueColorMode::Standard,
                        &mut mesh_state,
                    );
                }
                #[cfg(feature = "vat")]
                super::TransmissiveDraw::Vat(vat) => {
                    self.draw_vat(tracked.inner_mut_and_reset(&mut mesh_state), vat);
                }
                #[cfg(feature = "skinned")]
                super::TransmissiveDraw::Skinned(range) => {
                    if let Some(skinned_pass) = &self.skinned_pass {
                        skinned_pass.draw_range(
                            tracked.inner_mut_and_reset(&mut mesh_state),
                            range.clone(),
                        );
                    }
                }
            }
        }
    }

    /// Records the WBOIT MRT accumulation + revealage pass onto `encoder` against `target`'s depth
    /// buffer.
    pub(super) fn encode_wboit_accum_pass(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenTarget,
    ) {
        let resources = Arc::clone(self.mesh_shared.resources());
        let formats = self.formats;
        let frame = self.frame;
        let wboit = self
            .wboit
            .get_or_insert_with(|| WboitState::new(device, Arc::clone(&resources), formats));
        wboit.ensure_matching(device, &resources, formats);
        let _ = wboit.ensure_targets(
            device,
            target.width(),
            target.height(),
            target.samples(),
            frame,
        );

        let Some(wboit_ref) = self.wboit.as_ref() else {
            return;
        };
        let Some(targets) = wboit_ref.targets.as_ref() else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-wboit-accum-pass"),
            color_attachments: &[
                Some(targets.accum_attachment()),
                Some(targets.reveal_attachment()),
            ],
            depth_stencil_attachment: target.depth_view().map(|view| {
                wgpu::RenderPassDepthStencilAttachment {
                    view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        for draw in &self.sorted_draws {
            match draw {
                SortedDraw::Mesh(mesh) if matches!(mesh.pipeline.blend, GpuBlendMode::Alpha) => {
                    let Some(batch) = self.batches.get_id(mesh.batch_id) else {
                        continue;
                    };
                    let pipeline = wboit_ref.mesh_pipeline(mesh.pipeline, mesh.profile);
                    let layout_kind = lit_layout_kind(mesh.pipeline, mesh.profile);
                    let scene_bg = batch
                        .uses_shared_scene_bg
                        .then(|| self.shared_lit_scene.bind_group())
                        .flatten();
                    let material_bg = self.material_bgs.get(mesh.tex);
                    let detail_bg = self.detail_bind_group(mesh.tex);
                    batch.pass.draw_wboit(
                        &mut pass,
                        pipeline,
                        layout_kind,
                        scene_bg,
                        material_bg,
                        detail_bg,
                        mesh.range.clone(),
                    );
                }
                SortedDraw::Sprite(sprite) if !sprite.additive => {
                    if let Some(sprites) = &self.sprites {
                        let bg = sprite
                            .tex
                            .and_then(|k| self.sprite_bgs.get(&k))
                            .map(|c| &c.value);
                        sprites.draw_range_wboit(
                            device,
                            &mut pass,
                            sprite.range.clone(),
                            bg,
                            sprite.probe_lit,
                        );
                    }
                }
                _ => {}
            }
        }
    }

    /// Composites the resolved WBOIT buffer over `pass` and draws any remaining non-WBOIT
    /// transparent items (additive glows, custom shaders, lines, points, ribbons, dust motes).
    pub(super) fn draw_wboit_resolve_and_remainder(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        has_depth: bool,
    ) {
        if let Some(wboit) = &self.wboit {
            wboit.draw_resolve(pass, has_depth);
        }
        let mut mesh_state = ActiveMeshDrawState::default();
        let mut tracked = TrackedMeshEncoder::new(pass);
        for draw in &self.sorted_draws {
            if is_wboit_sorted_draw(draw) {
                continue;
            }
            match draw {
                SortedDraw::Mesh(mesh) => {
                    tracked.notify_layout(lit_layout_kind(mesh.pipeline, mesh.profile));
                    self.draw_mesh_with_state(
                        &mut tracked,
                        mesh,
                        OpaqueColorMode::Standard,
                        &mut mesh_state,
                    );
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

    #[expect(
        clippy::too_many_arguments,
        reason = "octahedral impostor preparation takes GPU handles, scene transform/visibility slices, frustum, camera, lighting, and frame counter"
    )]
    pub(super) fn prepare_impostors(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        worlds: &[Mat4],
        visible_nodes: &[bool],
        camera_frustum: &Frustum,
        camera: &Camera,
        lighting: &crate::mesh::SceneLighting,
        frame: u64,
    ) {
        self.impostor_draws.clear();
        self.impostor_instance_count = 0;
        let entries = scene.impostors();
        if entries.is_empty() {
            return;
        }

        let formats = self.formats;
        let hook = self.color_hook.as_ref();
        let pass = self
            .impostors
            .get_or_insert_with(|| ImpostorPass::with_hook(device, formats, 256, hook));
        pass.ensure_formats(device, formats);

        let (shadow_slots, shadow_slot_count, csm_splits, shadow_atlas_size) =
            extract_directional_csm_slots(lighting);
        let sun = &scene.directional_light;
        let mut gpu_instances = Vec::new();
        let mut slot_uniforms = Vec::with_capacity(entries.len());

        for entry in entries {
            if !visible_nodes
                .get(entry.node.index())
                .copied()
                .unwrap_or(false)
                || entry.instances.is_empty()
            {
                continue;
            }
            let world = worlds
                .get(entry.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let atlas_key = (
                entry.atlas.albedo_alpha.content_id(),
                entry.atlas.normal_depth.content_id(),
            );
            let cached_atlas = self.impostor_atlases.entry(atlas_key).or_insert_with(|| {
                Cached::new(pass.upload_atlas(device, queue, &entry.atlas), frame)
            });
            cached_atlas.last_used = frame;

            let start = gpu_instances.len() as u32;
            for inst in &entry.instances {
                let gpu_inst = GpuImpostorInstance::from_instance(
                    &entry.atlas,
                    world,
                    inst,
                    entry.receive_shadow,
                );
                let center = Vec3::new(
                    gpu_inst.pos_radius[0],
                    gpu_inst.pos_radius[1],
                    gpu_inst.pos_radius[2],
                );
                let radius = gpu_inst.pos_radius[3];
                if entry.frustum_culled && !camera_frustum.intersects_sphere(center, radius) {
                    self.stats.culled_meshes += 1;
                    continue;
                }
                gpu_instances.push(gpu_inst);
            }
            let end = gpu_instances.len() as u32;
            if start >= end {
                continue;
            }

            let params = ImpostorDrawParams {
                alpha_cutoff: entry.alpha_cutoff,
                parallax_strength: entry.parallax_strength,
                depth_scale: entry.depth_scale,
                roughness: entry.roughness,
                translucency: entry.translucency,
                sun_direction: sun.direction,
                sun_color: sun.color,
                sun_intensity: sun.intensity,
                ambient: (scene.ambient_light.color, scene.ambient_light.intensity),
                hemisphere: scene.hemisphere_light,
                fog: scene.fog,
                hdr_output: self.hdr_output,
                direct_exposure: self.direct_exposure,
                blend_views: entry.blend_views,
            };
            let uniform_slot = slot_uniforms.len();
            slot_uniforms.push(build_uniforms(
                camera,
                &cached_atlas.value,
                &params,
                shadow_slots,
                if entry.receive_shadow {
                    shadow_slot_count
                } else {
                    0
                },
                csm_splits,
                shadow_atlas_size,
            ));
            self.impostor_draws.push(ImpostorDraw {
                atlas_key,
                uniform_slot,
                range: start..end,
            });
        }

        if gpu_instances.is_empty() {
            return;
        }
        pass.ensure_instance_capacity(device, gpu_instances.len());
        pass.ensure_uniform_slots(device, slot_uniforms.len());
        let shadow_src =
            (self.shadow_count > 0 && self.shadow_atlas.has_atlas()).then_some(&self.shadow_atlas);
        pass.bind_shadow_source(device, shadow_src);
        pass.upload_instances_and_slot_uniforms(queue, &gpu_instances, &slot_uniforms);
        self.impostor_instance_count = gpu_instances.len() as u32;
    }

    pub(super) fn draw_impostors(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.impostor_draws.is_empty() {
            return;
        }
        let Some(impostors) = &self.impostors else {
            return;
        };
        for draw in &self.impostor_draws {
            if let Some(atlas) = self.impostor_atlases.get(&draw.atlas_key) {
                impostors.draw_slot(pass, &atlas.value, draw.uniform_slot, draw.range.clone());
            }
        }
    }
}
