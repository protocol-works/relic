//! Projected [`relic_core::Decal`] state and collection inside [`Renderer`].
//!
//! Lazily compiles [`DecalPass`] and [`SceneDepthCopy`] only when at least one visible decal
//! intersects the camera frustum, keeping `scene.decals().is_empty()` at zero GPU cost.

#[cfg(feature = "decals")]
use std::collections::HashMap;

#[cfg(feature = "decals")]
use glam::Vec3;
#[cfg(feature = "decals")]
use relic_core::{Aabb, Frustum, NodeId, transform_aabb};
use relic_core::{Camera, Scene};

use super::Renderer;
use super::texture_cache::TextureCache;
use crate::color_hook::ColorHookBinding;
use crate::context::TargetFormats;
#[cfg(feature = "decals")]
use crate::decal::{DecalGpu, DecalPass, DecalUniforms};
#[cfg(feature = "decals")]
use crate::depth_copy::SceneDepthCopy;
use crate::target::OffscreenTarget;
use crate::texture::DefaultTextures;

#[cfg(feature = "decals")]
#[derive(Debug)]
struct DecalSlot {
    gpu: DecalGpu,
    last_used: u64,
}

/// Projected decal pass state owned by [`Renderer`].
#[cfg(feature = "decals")]
#[derive(Debug, Default)]
pub(super) struct DecalState {
    pass: Option<DecalPass>,
    depth: Option<SceneDepthCopy>,
    slots: HashMap<NodeId, DecalSlot>,
    draws: Vec<(NodeId, Option<u64>, Option<u64>)>,
    last_used: u64,
}

/// Zero-sized stub when the `decals` feature is disabled.
#[cfg(not(feature = "decals"))]
#[derive(Debug, Default)]
pub(super) struct DecalState {}

#[cfg(feature = "decals")]
impl DecalState {
    /// Whether the prepared view has any visible decals to draw.
    #[inline]
    pub(super) fn has_draws(&self) -> bool {
        !self.draws.is_empty()
    }

    /// Whether [`Self::ensure_pass`] has nothing left to compile.
    pub(super) fn is_warm(&self, formats: TargetFormats) -> bool {
        self.pass.as_ref().is_some_and(|p| p.formats() == formats)
            && self
                .depth
                .as_ref()
                .is_some_and(|d| d.reads(formats.samples))
    }

    /// Creates the pipelines for `formats`, unless they are there, and returns the copy of the
    /// depth that they read.
    pub(super) fn ensure_pass(
        &mut self,
        device: &wgpu::Device,
        formats: TargetFormats,
        hook: Option<&ColorHookBinding>,
    ) -> &mut SceneDepthCopy {
        if self.pass.as_ref().is_none_or(|p| p.formats() != formats) {
            self.pass = Some(DecalPass::with_hook(device, formats, hook));
        }
        let depth = match self.depth.take() {
            Some(existing) if existing.reads(formats.samples) => existing,
            _ => SceneDepthCopy::new(device, formats.samples),
        };
        self.depth.insert(depth)
    }

    /// Rebuilds the decal pipeline only if it has already been lazily initialized and `formats`
    /// changed.
    pub(super) fn ensure_formats(
        &mut self,
        device: &wgpu::Device,
        formats: TargetFormats,
        hook: Option<&ColorHookBinding>,
    ) {
        if self.pass.as_ref().is_some_and(|p| p.formats() != formats) {
            self.pass = Some(DecalPass::with_hook(device, formats, hook));
        }
        if self
            .depth
            .as_ref()
            .is_some_and(|d| !d.reads(formats.samples))
        {
            self.depth = Some(SceneDepthCopy::new(device, formats.samples));
        }
    }

    /// Drops the pipelines and the bind groups made for another colour hook.
    pub(super) fn drop_hooked(&mut self) {
        self.pass = None;
        self.slots.clear();
    }

    /// Evicts per-decal GPU buffers and the depth-copy texture after the idle frame horizon.
    pub(super) fn evict(&mut self, fresh: impl Fn(u64) -> bool) {
        self.slots.retain(|_, slot| fresh(slot.last_used));
        if !fresh(self.last_used)
            && let Some(depth) = &mut self.depth
        {
            depth.release_texture();
        }
    }

    /// Records the single-sample copy of `target`'s depth (handling `1×` and `4×` MSAA) when
    /// decals are active this frame.
    pub(super) fn capture_depth(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenTarget,
    ) {
        if !self.draws.is_empty()
            && let Some(depth) = &mut self.depth
        {
            depth.capture(device, encoder, target);
        }
    }

    /// Records all prepared decals into `pass`.
    pub(super) fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        let Some(decal_pass) = &self.pass else {
            return;
        };
        for (node, _, _) in &self.draws {
            if let Some(slot) = self.slots.get(node) {
                decal_pass.draw(pass, &slot.gpu);
            }
        }
    }

    /// Clears prepared draw list for a fresh frame.
    pub(super) fn clear_draws(&mut self) {
        self.draws.clear();
    }

    /// Uploads uniforms and bind groups for all collected decals in the current view.
    pub(super) fn upload(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        (scene, worlds): (&Scene, &[glam::Mat4]),
        camera: &Camera,
        textures: &TextureCache,
        defaults: &DefaultTextures,
        hdr_output: bool,
        frame: u64,
    ) {
        let (Some(pass), Some(depth_view)) = (
            &self.pass,
            self.depth.as_ref().and_then(SceneDepthCopy::view),
        ) else {
            return;
        };
        if self.draws.is_empty() {
            return;
        }
        for &(node, tex_key, nrm_key) in &self.draws {
            let Some(entry) = scene.decals().iter().find(|d| d.node == node) else {
                continue;
            };
            let world = worlds
                .get(node.index())
                .copied()
                .unwrap_or(glam::Mat4::IDENTITY);
            let uniforms = DecalUniforms::new(entry, world, scene, camera, hdr_output);
            let (albedo_view, albedo_sampler) = match textures.get(tex_key) {
                Some(gpu_tex) => (gpu_tex.view(), gpu_tex.sampler()),
                None => (defaults.white_srgb.view(), defaults.white_srgb.sampler()),
            };
            let normal_view = match textures.get(nrm_key) {
                Some(gpu_tex) => gpu_tex.view(),
                None => defaults.flat_normal.view(),
            };
            let slot = self.slots.entry(node).or_insert_with(|| DecalSlot {
                gpu: pass.create_decal(device),
                last_used: frame,
            });
            slot.last_used = frame;
            slot.gpu.upload_with(
                device,
                uploader,
                pass,
                &uniforms,
                depth_view,
                albedo_view,
                normal_view,
                albedo_sampler,
            );
        }
    }
}

#[cfg(not(feature = "decals"))]
impl DecalState {
    #[inline]
    pub(super) fn has_draws(&self) -> bool {
        false
    }

    pub(super) fn ensure_formats(
        &mut self,
        _device: &wgpu::Device,
        _formats: TargetFormats,
        _hook: Option<&ColorHookBinding>,
    ) {
    }

    pub(super) fn drop_hooked(&mut self) {}

    pub(super) fn evict(&mut self, _fresh: impl Fn(u64) -> bool) {}

    pub(super) fn capture_depth(
        &mut self,
        _device: &wgpu::Device,
        _encoder: &mut wgpu::CommandEncoder,
        _target: &OffscreenTarget,
    ) {
    }

    pub(super) fn draw(&self, _pass: &mut wgpu::RenderPass<'_>) {}

    pub(super) fn clear_draws(&mut self) {}

    pub(super) fn upload(
        &mut self,
        _device: &wgpu::Device,
        _uploader: &mut crate::upload::BufferUploader<'_>,
        _scene_and_worlds: (&Scene, &[glam::Mat4]),
        _camera: &Camera,
        _textures: &TextureCache,
        _defaults: &DefaultTextures,
        _hdr_output: bool,
        _frame: u64,
    ) {
    }
}

#[cfg(feature = "decals")]
impl Renderer {
    /// Collects visible, frustum-culled decals for the current view, lazily initializing
    /// [`DecalPass`] and [`SceneDepthCopy`] only when at least one decal is drawn.
    pub(super) fn collect_decals(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        worlds: &[glam::Mat4],
        camera: &Camera,
        target_size: Option<[u32; 2]>,
    ) {
        self.decals.draws.clear();
        if scene.decals().is_empty() {
            return;
        }
        let Some([width, height]) = target_size else {
            return;
        };

        let frustum = Frustum::from_camera(camera);
        let frame = self.frame;
        let half = Vec3::splat(0.5);
        let visible_nodes = scene.graph().world_visibility_slice();

        for entry in scene.decals() {
            if entry.opacity <= 0.001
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
                .unwrap_or(glam::Mat4::IDENTITY);
            if world.determinant().abs() <= 1e-12 {
                continue;
            }
            let world_aabb = transform_aabb(Aabb::new(-half, half), world);
            if !frustum.intersects_aabb(&world_aabb) {
                continue;
            }
            let tex_key =
                self.textures
                    .resolve(device, queue, scene, Some(entry.albedo_map), frame);
            let nrm_key = self
                .textures
                .resolve(device, queue, scene, entry.normal_map, frame);
            if self.textures.streaming().enabled {
                let (c, r) = relic_core::bounding_sphere_of_aabb(world_aabb);
                let fp = relic_core::projected_texture_footprint_px(
                    camera,
                    c,
                    r,
                    self.effective_viewport_height_px(),
                );
                for key in [tex_key, nrm_key].into_iter().flatten() {
                    self.textures.record_demand(key, fp, frame);
                }
            }
            self.decals.draws.push((entry.node, tex_key, nrm_key));
        }

        if self.decals.draws.is_empty() {
            return;
        }

        self.decals.last_used = frame;
        let formats = self.formats;
        self.decals
            .ensure_pass(device, formats, self.color_hook.as_ref())
            .ensure_size(device, width, height);
    }
}

#[cfg(not(feature = "decals"))]
impl Renderer {
    pub(super) fn collect_decals(
        &mut self,
        _device: &wgpu::Device,
        _queue: &wgpu::Queue,
        _scene: &Scene,
        _worlds: &[glam::Mat4],
        _camera: &Camera,
        _target_size: Option<[u32; 2]>,
    ) {
    }
}
