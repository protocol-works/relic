//! Sprite collection and back-to-front sorting/coalescing for transmissive and transparent
//! draw lists in [`super::Renderer`].

use glam::{Mat4, Vec2, Vec3};
use relic_core::{BlendMode, Frustum, Scene};

use super::scratch::{MeshItem, PrepareScratch, SortedItem, SortedKind, TransmissiveKind};
#[cfg(feature = "vat")]
use super::vat_encode::{VatDraw, push_outline_vat_draw};
use super::{MeshDraw, PrimDraw, Renderer, SortedDraw, TransmissiveDraw, opaque};
use crate::sprite::SpriteInstance;

impl Renderer {
    /// Collects visible 3D billboard sprites into `scratch.sorted` with conservative sphere
    /// frustum culling.
    #[expect(
        clippy::too_many_arguments,
        reason = "sprite collection takes GPU handles, scene data, camera culling inputs, frame, and scratch"
    )]
    pub(super) fn collect_sprites(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        worlds: &[Mat4],
        visible_nodes: &[bool],
        camera: &relic_core::Camera,
        camera_frustum: &Frustum,
        frame: u64,
        scratch: &mut PrepareScratch,
    ) {
        let eye: Vec3 = camera.eye;
        let forward: Vec3 = camera.forward();
        for entry in scene.sprites() {
            if !visible_nodes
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
            let (scale, _, pos) = world.to_scale_rotation_translation();
            let size = entry.size * Vec2::new(scale.x.abs(), scale.y.abs());
            let bound_radius = 0.5 * size.length();
            if entry.frustum_culled && !camera_frustum.intersects_sphere(pos, bound_radius) {
                self.stats.culled_meshes += 1;
                continue;
            }
            let instance = SpriteInstance::new(pos, size, entry.color)
                .with_rotation(entry.rotation_2d)
                .with_cylindrical(entry.cylindrical)
                .with_uv_rect(entry.uv_rect);
            let tex = self
                .textures
                .resolve(device, queue, scene, entry.texture, frame);
            if let Some(key) = tex {
                self.ensure_prim_bind_group(device, key, true, frame);
                if self.textures.streaming().enabled {
                    let fp = if entry.frustum_culled {
                        relic_core::projected_texture_footprint_px(
                            camera,
                            pos,
                            bound_radius,
                            self.effective_viewport_height_px(),
                        )
                    } else {
                        f32::INFINITY
                    };
                    self.textures.record_demand(key, fp, frame);
                }
            }
            let additive = entry.blend_mode == BlendMode::Additive;
            scratch.sorted.push(SortedItem {
                rank: 0,
                depth: (pos - eye).dot(forward),
                order: scratch.sorted.len(),
                kind: SortedKind::Sprite(
                    instance,
                    tex,
                    [additive, entry.depth_write, entry.probe_light],
                ),
            });
        }
    }

    /// Sorts `scratch.transmissive` back-to-front and coalesces adjacent compatible draws.
    /// Returns whether any transmissive surface requires a mipmapped scene-capture chain.
    pub(super) fn sort_and_coalesce_transmissive(&mut self, scratch: &mut PrepareScratch) -> bool {
        scratch
            .transmissive
            .sort_by(|a, b| b.depth.total_cmp(&a.depth).then(a.order.cmp(&b.order)));
        self.opaque_shader_count = scratch.shader_items.len();
        #[cfg(feature = "skinned")]
        {
            self.opaque_skinned_count = scratch.skinned_items.len();
            for (idx, item) in scratch.skinned_items.iter().enumerate() {
                if item.outlined {
                    Self::push_outline_skinned_draw(&mut self.outline_skinned_draws, idx);
                }
            }
        }

        let mut transmissive_needs_mips = false;
        for item in scratch.transmissive.drain(..) {
            transmissive_needs_mips |= item.needs_mips;
            match item.kind {
                TransmissiveKind::Batch(draw) => {
                    self.transmissive_draws.push(TransmissiveDraw::Mesh(draw));
                }
                TransmissiveKind::Mesh(mesh) => {
                    if let Some(draw) = self.append_sorted_mesh_instance(*mesh) {
                        Self::push_or_coalesce_transmissive_mesh(
                            &mut self.transmissive_draws,
                            draw,
                        );
                    }
                }
                #[cfg(feature = "vat")]
                TransmissiveKind::Vat(vat) => {
                    let draw = self.append_sorted_vat_instance(*vat);
                    match self.transmissive_draws.last_mut() {
                        Some(TransmissiveDraw::Vat(last)) if can_coalesce_vat(last, &draw) => {
                            last.range.end = draw.range.end;
                        }
                        _ => self.transmissive_draws.push(TransmissiveDraw::Vat(draw)),
                    }
                }
                #[cfg(feature = "skinned")]
                TransmissiveKind::Skinned(skinned) => {
                    let index = scratch.skinned_items.len();
                    if skinned.outlined {
                        Self::push_outline_skinned_draw(&mut self.outline_skinned_draws, index);
                    }
                    scratch.skinned_items.push(*skinned);
                    match self.transmissive_draws.last_mut() {
                        Some(TransmissiveDraw::Skinned(last)) if last.end == index => {
                            last.end = index + 1;
                        }
                        _ => self
                            .transmissive_draws
                            .push(TransmissiveDraw::Skinned(index..index + 1)),
                    }
                }
            }
        }
        transmissive_needs_mips
    }

    /// Sorts `scratch.sorted` by rank, then back-to-front, and coalesces adjacent compatible transparent draws.
    pub(super) fn sort_and_coalesce_transparent(&mut self, scratch: &mut PrepareScratch) {
        scratch.sorted.sort_by(|a, b| {
            (a.rank.cmp(&b.rank))
                .then(b.depth.total_cmp(&a.depth))
                .then(a.order.cmp(&b.order))
        });

        for item in scratch.sorted.drain(..) {
            match item.kind {
                SortedKind::Batch(draw) => self.sorted_draws.push(SortedDraw::Mesh(draw)),
                SortedKind::Mesh(mesh) => {
                    let (node, instance) = (mesh.node, mesh.instance);
                    if let Some(draw) = self.append_sorted_mesh_instance(mesh) {
                        self.motion.record_film(node, &draw, instance);
                        Self::push_or_coalesce_sorted_mesh(&mut self.sorted_draws, draw);
                    }
                }
                #[cfg(feature = "vat")]
                SortedKind::Vat(vat) => {
                    let draw = self.append_sorted_vat_instance(vat);
                    match self.sorted_draws.last_mut() {
                        Some(SortedDraw::Vat(last)) if can_coalesce_vat(last, &draw) => {
                            last.range.end = draw.range.end;
                        }
                        _ => self.sorted_draws.push(SortedDraw::Vat(draw)),
                    }
                }
                #[cfg(feature = "skinned")]
                SortedKind::Skinned(skinned) => {
                    let index = scratch.skinned_items.len();
                    if skinned.outlined {
                        Self::push_outline_skinned_draw(&mut self.outline_skinned_draws, index);
                    }
                    scratch.skinned_items.push(*skinned);
                    match self.sorted_draws.last_mut() {
                        Some(SortedDraw::Skinned(last)) if last.end == index => {
                            last.end = index + 1;
                        }
                        _ => self
                            .sorted_draws
                            .push(SortedDraw::Skinned(index..index + 1)),
                    }
                }
                SortedKind::Shader(shader) => {
                    let index = scratch.shader_items.len();
                    scratch.shader_items.push(shader);
                    match self.sorted_draws.last_mut() {
                        Some(SortedDraw::Shader(last)) if last.end == index => {
                            last.end = index + 1;
                        }
                        _ => self.sorted_draws.push(SortedDraw::Shader(index..index + 1)),
                    }
                }
                SortedKind::Sprite(instance, tex, [additive, depth_write, probe_lit]) => {
                    let start = self.sprite_instances.len() as u32;
                    self.sprite_instances.push(instance);
                    let draw = PrimDraw {
                        range: start..start + 1,
                        tex,
                        additive,
                        depth_write,
                        probe_lit,
                    };
                    match self.sorted_draws.last_mut() {
                        Some(SortedDraw::Sprite(last))
                            if last.tex == tex
                                && last.additive == additive
                                && last.depth_write == depth_write
                                && last.probe_lit == probe_lit
                                && last.range.end == start =>
                        {
                            last.range.end = start + 1;
                        }
                        _ => self.sorted_draws.push(SortedDraw::Sprite(draw)),
                    }
                }
            }
        }
    }

    fn append_sorted_mesh_instance(&mut self, mesh: MeshItem) -> Option<MeshDraw> {
        let batch = self.batches.get_id_mut(mesh.batch_id)?;
        let start = batch.instances.len() as u32;
        batch.instances.push(mesh.instance);
        if mesh.outlined {
            Self::push_outline_mesh_draw(&mut self.outline_mesh_draws, mesh.batch_id, start);
        }
        Some(MeshDraw {
            batch_id: mesh.batch_id,
            key: mesh.key,
            range: start..start + 1,
            pipeline: mesh.pipeline,
            profile: mesh.profile,
            pipeline_bucket: mesh.pipeline_bucket,
            tex: mesh.tex,
            tbdr_tier: opaque::OpaqueTbdrTier::AlphaMaskDiscard,
            coarse_depth_bucket: opaque::coarse_opaque_depth_bucket(mesh.depth_bucket),
            depth_bucket: mesh.depth_bucket,
            solid: false,
            world_aabb: None,
            gpu_indirect: opaque::GpuIndirectKind::Direct,
            bindless_collapsed: false,
        })
    }

    fn push_or_coalesce_transmissive_mesh(draws: &mut Vec<TransmissiveDraw>, draw: MeshDraw) {
        match draws.last_mut() {
            Some(TransmissiveDraw::Mesh(last)) if can_coalesce_mesh(last, &draw) => {
                last.range.end = draw.range.end;
            }
            _ => draws.push(TransmissiveDraw::Mesh(draw)),
        }
    }

    fn push_or_coalesce_sorted_mesh(draws: &mut Vec<SortedDraw>, draw: MeshDraw) {
        match draws.last_mut() {
            Some(SortedDraw::Mesh(last)) if can_coalesce_mesh(last, &draw) => {
                last.range.end = draw.range.end;
            }
            _ => draws.push(SortedDraw::Mesh(draw)),
        }
    }

    #[cfg(feature = "vat")]
    fn append_sorted_vat_instance(&mut self, vat: super::vat_encode::VatItem) -> VatDraw {
        let start = self.vat_state.instances.len() as u32;
        self.vat_state.instances.push(vat.instance);
        if vat.outlined {
            push_outline_vat_draw(
                &mut self.vat_state.outline_draws,
                vat.source_slot,
                vat.carrier,
                vat.eval_mode,
                start,
            );
        }
        VatDraw {
            source_slot: vat.source_slot,
            carrier: vat.carrier,
            range: start..start + 1,
            pipeline: vat.pipeline,
            tex: vat.tex,
            eval_mode: vat.eval_mode,
        }
    }
}

#[inline]
fn can_coalesce_mesh(last: &MeshDraw, draw: &MeshDraw) -> bool {
    !last.is_gpu_indirect()
        && last.batch_id == draw.batch_id
        && last.pipeline == draw.pipeline
        && last.profile == draw.profile
        && last.tex == draw.tex
        && last.range.end == draw.range.start
}

#[cfg(feature = "vat")]
#[inline]
fn can_coalesce_vat(last: &VatDraw, draw: &VatDraw) -> bool {
    last.source_slot == draw.source_slot
        && last.carrier == draw.carrier
        && last.pipeline == draw.pipeline
        && last.tex == draw.tex
        && last.eval_mode == draw.eval_mode
        && last.range.end == draw.range.start
}
