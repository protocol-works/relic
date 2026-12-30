//! Lazy [`VfxPass`] state, frustum-culled emitter collection, back-to-front sorting, and depth-copy
//! management inside [`Renderer`].
//!
//! When [`Scene::vfx_emitters`] is empty (or all emitters have zero live particles), zero GPU
//! pipelines, buffers, or depth-copy textures are allocated.

use std::ops::Range;

use glam::Mat4;
use relic_core::{Camera, Frustum, Scene, VfxBlendMode};

use super::{Cached, FastHashMap, Renderer};
use crate::color_hook::ColorHookBinding;
use crate::context::TargetFormats;
use crate::depth_copy::SceneDepthCopy;
use crate::target::OffscreenTarget;
use crate::vfx::{VfxInstance, VfxPass, VfxUniforms};

#[derive(Clone, Debug, PartialEq)]
struct VfxDrawBatch {
    range: Range<u32>,
    tex_key: Option<u64>,
    blend_mode: VfxBlendMode,
}

/// Internal lazy VFX rendering state owned by [`Renderer`].
#[derive(Debug, Default)]
pub(super) struct VfxState {
    pass: Option<VfxPass>,
    depth_copy: Option<SceneDepthCopy>,
    tex_bgs: FastHashMap<u64, Cached<wgpu::BindGroup>>,
    instances: Vec<VfxInstance>,
    draws: Vec<VfxDrawBatch>,
    needs_depth_copy: bool,
    last_used: u64,
}

impl VfxState {
    #[inline]
    pub(super) fn has_draws(&self) -> bool {
        !self.draws.is_empty()
    }

    #[inline]
    pub(super) fn needs_depth_copy(&self) -> bool {
        self.needs_depth_copy && !self.draws.is_empty()
    }

    #[inline]
    pub(super) fn has_pass(&self) -> bool {
        self.pass.is_some()
    }

    #[inline]
    pub(super) fn compiled_pipeline_count(&self) -> usize {
        if self.pass.is_some() { 3 } else { 0 }
    }

    #[inline]
    pub(super) fn draw_count(&self) -> u32 {
        self.draws.len() as u32
    }

    #[inline]
    pub(super) fn particle_count(&self) -> u32 {
        self.instances.len() as u32
    }

    #[inline]
    pub(super) fn triangle_count(&self) -> u64 {
        (self.instances.len() as u64) * 2
    }

    pub(super) fn is_warm(&self, formats: TargetFormats) -> bool {
        self.pass.as_ref().is_some_and(|p| p.formats() == formats)
            && self
                .depth_copy
                .as_ref()
                .is_some_and(|d| d.reads(formats.samples))
    }

    pub(super) fn warm(
        &mut self,
        device: &wgpu::Device,
        formats: TargetFormats,
        hook: Option<&ColorHookBinding>,
    ) {
        if self.pass.as_ref().is_none_or(|p| p.formats() != formats) {
            self.pass = Some(VfxPass::with_hook(device, formats, 256, hook));
            self.tex_bgs.clear();
        }
        if self
            .depth_copy
            .as_ref()
            .is_none_or(|d| !d.reads(formats.samples))
        {
            self.depth_copy = Some(SceneDepthCopy::new(device, formats.samples));
        }
    }

    pub(super) fn clear_frame(&mut self) {
        self.instances.clear();
        self.draws.clear();
        self.needs_depth_copy = false;
    }

    pub(super) fn ensure_formats(
        &mut self,
        device: &wgpu::Device,
        formats: TargetFormats,
        _hook: Option<&ColorHookBinding>,
    ) {
        if let Some(pass) = &mut self.pass {
            pass.ensure_formats(device, formats);
        }
        if self
            .depth_copy
            .as_ref()
            .is_some_and(|d| !d.reads(formats.samples))
        {
            self.depth_copy = Some(SceneDepthCopy::new(device, formats.samples));
        }
    }

    pub(super) fn drop_hooked(&mut self) {
        self.pass = None;
        self.tex_bgs.clear();
    }

    pub(super) fn evict(&mut self, fresh: impl Fn(u64) -> bool) {
        self.tex_bgs.retain(|_, bg| fresh(bg.last_used));
        if !fresh(self.last_used)
            && let Some(depth) = &mut self.depth_copy
        {
            depth.release_texture();
        }
    }

    pub(super) fn release_transient_targets(&mut self) {
        if let Some(depth) = &mut self.depth_copy {
            depth.release_texture();
        }
    }

    pub(super) fn capture_depth(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenTarget,
    ) {
        if self.needs_depth_copy
            && !self.draws.is_empty()
            && let Some(depth) = &mut self.depth_copy
        {
            depth.capture(device, encoder, target);
        }
    }

    pub(super) fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        let Some(vfx_pass) = &self.pass else {
            return;
        };
        for batch in &self.draws {
            let tex_bg = batch
                .tex_key
                .and_then(|k| self.tex_bgs.get(&k))
                .map(|c| &c.value);
            vfx_pass.draw_range(pass, batch.range.clone(), tex_bg, batch.blend_mode);
        }
    }
}

impl Renderer {
    /// Whether a hardware-instanced [`crate::VfxPass`] has been lazily allocated on this renderer
    /// (remains `false` while [`Scene::vfx_emitters`] is empty or inactive).
    #[inline]
    pub fn has_vfx_pass(&self) -> bool {
        self.vfx.has_pass()
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "vfx collection reads device/queue, scene, camera, frustum, world matrices, visibility slice, target size, and frame stamp"
    )]
    pub(super) fn collect_vfx(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        camera: &Camera,
        camera_frustum: &Frustum,
        worlds: &[Mat4],
        visible_nodes: &[bool],
        target_size: Option<[u32; 2]>,
        frame: u64,
    ) {
        self.vfx.clear_frame();
        let entries = scene.vfx_emitters();
        if entries.is_empty() {
            return;
        }

        let cam_fwd = camera.forward();
        let mut any_soft_fade = false;

        for entry in entries {
            if entry.emitter.is_empty()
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
            if entry.emitter.frustum_culled
                && let Some(bounds) = entry.emitter.world_bounds(world)
                && !camera_frustum.intersects_aabb(&bounds)
            {
                continue;
            }

            let cfg = entry.emitter.config();
            let tex_key = self
                .textures
                .resolve(device, queue, scene, cfg.texture, frame);
            let apply_node = !entry.emitter.is_simulated_in_world();
            let node_scale = if apply_node && world != Mat4::IDENTITY {
                world.to_scale_rotation_translation().0.abs().max_element()
            } else {
                1.0
            };

            let start = self.vfx.instances.len();
            self.vfx.instances.reserve(entry.emitter.active_count());
            for p in entry.emitter.particles() {
                if p.size <= 0.0
                    || (p.color[3] <= 0.0005 && cfg.blend_mode != VfxBlendMode::Premultiplied)
                {
                    continue;
                }
                let inst = VfxInstance::from_particle(p, cfg, world, node_scale, apply_node);
                any_soft_fade |= inst.soft_fade_distance() > 1e-5;
                self.vfx.instances.push(inst);
            }
            let end = self.vfx.instances.len();
            if start >= end {
                continue;
            }

            if cfg.sort_back_to_front
                && end - start > 1
                && matches!(
                    cfg.blend_mode,
                    VfxBlendMode::Alpha | VfxBlendMode::Premultiplied
                )
            {
                self.vfx.instances[start..end].sort_unstable_by(|a, b| {
                    let da = a.position().dot(cam_fwd);
                    let db = b.position().dot(cam_fwd);
                    db.total_cmp(&da)
                });
            }

            let range = (start as u32)..(end as u32);
            match self.vfx.draws.last_mut() {
                Some(last)
                    if last.range.end == range.start
                        && last.tex_key == tex_key
                        && last.blend_mode == cfg.blend_mode =>
                {
                    last.range.end = range.end;
                }
                _ => self.vfx.draws.push(VfxDrawBatch {
                    range,
                    tex_key,
                    blend_mode: cfg.blend_mode,
                }),
            }
        }

        if self.vfx.draws.is_empty() {
            return;
        }

        self.vfx.last_used = frame;
        let formats = self.formats;
        let needed = self.vfx.instances.len();
        let hook = self.color_hook.as_ref();
        let pass = self
            .vfx
            .pass
            .get_or_insert_with(|| VfxPass::with_hook(device, formats, needed.max(256), hook));
        pass.ensure_formats(device, formats);
        pass.ensure_capacity(device, needed);

        for batch in &self.vfx.draws {
            if let Some(key) = batch.tex_key
                && let Some(gpu_tex) = self.textures.get(Some(key))
            {
                let cached = self.vfx.tex_bgs.entry(key).or_insert_with(|| {
                    Cached::new(
                        pass.bind_texture(device, gpu_tex.view(), gpu_tex.sampler()),
                        frame,
                    )
                });
                cached.last_used = frame;
            }
        }

        if any_soft_fade && let Some([w, h]) = target_size {
            let depth = match self.vfx.depth_copy.take() {
                Some(existing) if existing.reads(formats.samples) => existing,
                _ => SceneDepthCopy::new(device, formats.samples),
            };
            let depth = self.vfx.depth_copy.insert(depth);
            depth.ensure_size(device, w, h);
            self.vfx.needs_depth_copy = true;
        }
    }

    pub(super) fn upload_vfx(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: Option<&mut wgpu::CommandEncoder>,
        scene: &Scene,
        camera: &Camera,
    ) {
        let Some(pass) = &mut self.vfx.pass else {
            return;
        };
        if self.vfx.draws.is_empty() {
            return;
        }
        let uniforms =
            VfxUniforms::from_scene(scene, camera, self.hdr_output, self.direct_exposure);
        let depth_view = if self.vfx.needs_depth_copy {
            self.vfx.depth_copy.as_ref().and_then(SceneDepthCopy::view)
        } else {
            None
        };
        let mut uploader =
            crate::upload::BufferUploader::new(&mut self.staging_belt, encoder, queue);
        pass.upload_with(
            device,
            &mut uploader,
            &uniforms,
            &self.vfx.instances,
            depth_view,
        );
    }
}
