//! The lazy temporal anti-aliasing stage of [`EffectComposer`] ([`super::TaaConfig`]): its
//! screen-sized targets, the history state, and the composer entry points that jitter the
//! camera, feed the velocity prepass, and report whether accumulation has settled.
//!
//! The resolve writes a stable output texture that bloom and the composite bind once, then copies
//! it into the history texture the next frame reads. Copying instead of alternating two history
//! textures keeps every downstream bind group unchanged from frame to frame.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2};
use relic_core::{Camera, Scene};

use super::stage::{
    StageCx, buffer_entry, depth_entry, fullscreen_pass, fullscreen_pipeline, fullscreen_shader,
    sampler_bind, sampler_entry, uniform_buffer, view_entry,
};
use super::taa::{TaaConfig, TaaHistory, is_camera_cut, reprojection_matrix, taa_jitter_ndc};
use super::taa_velocity::{TaaVelocityPipeline, VELOCITY_FORMAT};
use super::taa_wgsl::TAA_RESOLVE_WGSL;
use super::{EffectComposer, HDR_COLOR_FORMAT};
use crate::context::{DEPTH_FORMAT, uniform_entry};
use crate::texture::sampled_texture_entry;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct TaaUniforms {
    reproject: [[f32; 4]; 4],
    /// `[width, height, 1 / width, 1 / height]`.
    viewport: [f32; 4],
    /// `[still weight, motion weight, object motion, reset]`.
    params: [f32; 4],
    /// `[clip box size in standard deviations, clip to neighbourhood bounds, firefly
    /// suppression, unused]`.
    clip: [f32; 4],
}

/// History clipping while anything moves: a tight variance box inside the neighbourhood's
/// bounds, with luminance weighting against fireflies.
const MOVING_CLIP: [f32; 4] = [1.25, 1.0, 1.0, 0.0];
/// History clipping while camera and objects hold still and nothing animates without motion
/// vectors: a wider box, so detail thinner than a pixel (which lands in a different pixel every
/// jittered frame) keeps more of its accumulated coverage, and a plain mean, so HDR highlights
/// keep their energy.
const STILL_CLIP: [f32; 4] = [4.0, 0.0, 0.0, 0.0];

#[derive(Debug)]
struct ResolvePipeline {
    msaa: bool,
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}

/// A screen-sized texture of the stage.
#[derive(Debug)]
struct Target {
    view: wgpu::TextureView,
    texture: wgpu::Texture,
}

impl Target {
    fn new(
        device: &wgpu::Device,
        label: &str,
        (width, height): (u32, u32),
        format: wgpu::TextureFormat,
        extra: wgpu::TextureUsages,
    ) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | extra,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self { view, texture }
    }
}

#[derive(Debug)]
struct TaaTargets {
    width: u32,
    height: u32,
    /// Resolve output: the HDR chain's tail, read by bloom and the composite.
    out: Target,
    /// Last frame's resolve output.
    history: Target,
    /// Screen-space motion of moved instanced meshes.
    velocity: Target,
    /// Depth of the velocity prepass, compared with scene depth to tell whose motion a pixel
    /// shows.
    motion_depth: Target,
}

impl TaaTargets {
    /// Bytes per pixel: two `Rgba16Float` colors, `Rg16Float` velocity and `Depth32Float`.
    const BYTES_PER_PIXEL: u64 = 8 + 8 + 4 + 4;

    fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let size = (width.max(1), height.max(1));
        let none = wgpu::TextureUsages::empty();
        Self {
            width: size.0,
            height: size.1,
            out: Target::new(
                device,
                "relic-taa-out",
                size,
                HDR_COLOR_FORMAT,
                wgpu::TextureUsages::COPY_SRC,
            ),
            history: Target::new(
                device,
                "relic-taa-history",
                size,
                HDR_COLOR_FORMAT,
                wgpu::TextureUsages::COPY_DST,
            ),
            velocity: Target::new(device, "relic-taa-velocity", size, VELOCITY_FORMAT, none),
            motion_depth: Target::new(device, "relic-taa-motion-depth", size, DEPTH_FORMAT, none),
        }
    }
}

/// Lazy TAA stage: resolve pipeline, velocity prepass, targets, and accumulation state.
#[derive(Debug)]
pub(super) struct TaaStage {
    ubo: wgpu::Buffer,
    pipeline: Option<ResolvePipeline>,
    velocity: TaaVelocityPipeline,
    targets: Option<TaaTargets>,
    bind_group: Option<wgpu::BindGroup>,
    history: TaaHistory,
    /// Sequence length the history was accumulated with.
    samples: u32,
    /// Unjittered camera of the last resolved frame.
    prev_camera: Option<Camera>,
    /// Whether an instanced mesh moved this frame.
    objects_moved: bool,
    /// Whether the velocity prepass ran this frame.
    stamped: bool,
    /// Scene time of the last frame, to notice time-driven animation.
    prev_time: Option<f32>,
    /// Whether the scene may animate in ways velocity does not capture (skinned or VAT meshes,
    /// a changing scene time), so history is clipped as tightly as under motion.
    unvectored: bool,
}

impl TaaStage {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        Self {
            ubo: uniform_buffer::<TaaUniforms>(device, "relic-taa-ub"),
            pipeline: None,
            velocity: TaaVelocityPipeline::new(device),
            targets: None,
            bind_group: None,
            history: TaaHistory::default(),
            samples: 0,
            prev_camera: None,
            objects_moved: false,
            stamped: false,
            prev_time: None,
            unvectored: false,
        }
    }

    /// Drops the history when it cannot be reprojected into `camera` (unjittered): first frame,
    /// released targets, a changed sequence length, or a camera cut.
    fn check_continuity(&mut self, camera: &Camera, samples: u32) {
        let cut = self
            .prev_camera
            .is_none_or(|prev| is_camera_cut(&prev, camera));
        if cut || self.targets.is_none() || self.samples != samples {
            self.history.reset();
            self.prev_camera = None;
            self.samples = samples;
        }
    }

    fn ensure_targets(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let fits = self
            .targets
            .as_ref()
            .is_some_and(|t| t.width == width.max(1) && t.height == height.max(1));
        if !fits {
            self.targets = Some(TaaTargets::new(device, width, height));
            self.bind_group = None;
            self.history.reset();
            self.prev_camera = None;
        }
    }

    /// Allocates the targets and bind group for resolving `color`, returning the stage's output.
    pub(super) fn prepare(
        &mut self,
        cx: &StageCx<'_>,
        color: &wgpu::TextureView,
    ) -> wgpu::TextureView {
        if self.pipeline.as_ref().is_none_or(|p| p.msaa != cx.msaa) {
            self.pipeline = Some(Self::build_pipeline(cx.device, cx.msaa));
            self.bind_group = None;
        }
        if cx.rebuild {
            self.bind_group = None;
        }
        self.ensure_targets(cx.device, cx.width, cx.height);
        let (Some(pipe), Some(t)) = (&self.pipeline, &self.targets) else {
            return color.clone();
        };
        if self.bind_group.is_none() {
            self.bind_group = Some(cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-taa-bg"),
                layout: &pipe.bgl,
                entries: &[
                    buffer_entry(0, &self.ubo),
                    view_entry(1, cx.depth),
                    view_entry(2, color),
                    view_entry(3, &t.history.view),
                    sampler_bind(4, cx.sampler),
                    view_entry(5, &t.velocity.view),
                    view_entry(6, &t.motion_depth.view),
                ],
            }));
        }
        t.out.view.clone()
    }

    /// Advances the history, resolves this frame into the output, and copies the output into
    /// the history for the next frame. `cx.camera` is the jittered camera the scene was drawn
    /// with.
    pub(super) fn encode(
        &mut self,
        cx: &StageCx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        cfg: &TaaConfig,
    ) {
        let samples = cfg.sample_count();
        let camera = cx.camera.with_jitter(Vec2::ZERO);
        self.check_continuity(&camera, samples);
        let view_proj = camera.view_proj();
        let prev_view_proj = self.prev_camera.map_or(view_proj, |c| c.view_proj());
        let moving = !matrices_close(prev_view_proj, view_proj) || self.objects_moved;
        let blend = self.history.advance(samples, moving);
        let stamped = std::mem::take(&mut self.stamped);
        self.objects_moved = false;
        self.prev_camera = Some(camera);
        let (Some(pipe), Some(t), Some(bind_group)) =
            (&self.pipeline, &self.targets, &self.bind_group)
        else {
            return;
        };
        let uniforms = TaaUniforms {
            reproject: reprojection_matrix(cx.camera.view_proj(), prev_view_proj, cx.camera.jitter)
                .to_cols_array_2d(),
            viewport: cx.viewport(),
            params: [
                blend.weight,
                cfg.motion_weight(),
                if stamped { 1.0 } else { 0.0 },
                if blend.reset { 1.0 } else { 0.0 },
            ],
            clip: if moving || self.unvectored {
                MOVING_CLIP
            } else {
                STILL_CLIP
            },
        };
        cx.queue
            .write_buffer(&self.ubo, 0, bytemuck::bytes_of(&uniforms));
        fullscreen_pass(
            encoder,
            "relic-taa-resolve-pass",
            &t.out.view,
            &pipe.pipeline,
            bind_group,
        );
        encoder.copy_texture_to_texture(
            t.out.texture.as_image_copy(),
            t.history.texture.as_image_copy(),
            wgpu::Extent3d {
                width: t.width,
                height: t.height,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Frees the screen-sized targets and the history (the compiled pipelines stay warm).
    pub(super) fn release(&mut self) {
        self.targets = None;
        self.bind_group = None;
        self.history.reset();
        self.prev_camera = None;
        self.objects_moved = false;
        self.stamped = false;
        self.prev_time = None;
        self.unvectored = false;
    }

    pub(super) fn has_attachments(&self) -> bool {
        self.targets.is_some()
    }

    pub(super) fn bytes(&self) -> u64 {
        self.targets.as_ref().map_or(0, |t| {
            u64::from(t.width) * u64::from(t.height) * TaaTargets::BYTES_PER_PIXEL
        })
    }

    fn build_pipeline(device: &wgpu::Device, msaa: bool) -> ResolvePipeline {
        let shader = fullscreen_shader(device, "relic-taa-shader", Some(msaa), TAA_RESOLVE_WGSL);
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-taa-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                depth_entry(1, msaa),
                sampled_texture_entry(2),
                sampled_texture_entry(3),
                sampler_entry(4),
                sampled_texture_entry(5),
                depth_entry(6, false),
            ],
        });
        let pipeline = fullscreen_pipeline(
            device,
            "relic-taa-pipeline",
            &bgl,
            &shader,
            "fs_taa",
            HDR_COLOR_FORMAT,
        );
        ResolvePipeline {
            msaa,
            bgl,
            pipeline,
        }
    }
}

/// Whether two view-projection matrices are equal up to float noise.
fn matrices_close(a: Mat4, b: Mat4) -> bool {
    a.abs_diff_eq(b, 1e-6)
}

impl EffectComposer {
    /// Returns `camera` with this frame's sub-pixel jitter while TAA ([`super::TaaConfig`]) is
    /// enabled, or `camera` unchanged otherwise. Call it once per frame before rendering the
    /// scene into [`Self::hdr_target`], and render and post-process with the returned camera.
    ///
    /// [`crate::Renderer::encode_with_composer`] does this for you. Overlays that must not
    /// wobble, such as gizmos drawn on the final image, use the original camera.
    pub fn taa_jittered_camera(&mut self, camera: &Camera) -> Camera {
        let cfg = self.config.taa;
        if !cfg.enabled {
            return *camera;
        }
        let device = self.device.clone();
        let (w, h) = (self.hdr_target.width(), self.hdr_target.height());
        let stage = self
            .lazy
            .taa
            .get_or_insert_with(|| Box::new(TaaStage::new(&device)));
        let samples = cfg.sample_count();
        stage.check_continuity(&camera.with_jitter(Vec2::ZERO), samples);
        camera.with_jitter(taa_jitter_ndc(stage.history.jitter_index(), samples, w, h))
    }

    /// Returns `true` while TAA is enabled and its history has not yet converged, so the host
    /// should draw another frame. A still scene converges after [`super::TaaConfig::samples`]
    /// frames; any later frame starts one more pass through the jitter sequence.
    pub fn taa_settling(&self) -> bool {
        self.config.taa.enabled
            && !self
                .lazy
                .taa
                .as_ref()
                .is_some_and(|s| s.has_attachments() && s.history.converged())
    }

    /// Drops the TAA history, so the next frame starts accumulating from scratch. Call it on a
    /// cut the automatic check misses, such as switching to an unrelated scene under a camera
    /// that did not move.
    pub fn reset_taa_history(&mut self) {
        if let Some(stage) = &mut self.lazy.taa {
            stage.history.reset();
            stage.prev_camera = None;
        }
    }

    /// Returns `true` if the TAA output, history, velocity and motion-depth targets are
    /// allocated.
    pub fn has_taa_attachments(&self) -> bool {
        self.lazy.taa.as_ref().is_some_and(|s| s.has_attachments())
    }

    /// Records whether an instanced mesh moved this frame and, if one did, readies the velocity
    /// prepass for the jittered `camera` the scene was drawn with. Returns `true` when the
    /// renderer should stamp moved meshes with [`Self::taa_velocity_pipeline`] into
    /// [`Self::begin_taa_velocity`].
    pub(crate) fn prepare_taa_velocity(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        objects_moved: bool,
    ) -> bool {
        let (w, h) = (self.hdr_target.width(), self.hdr_target.height());
        let Some(stage) = self.lazy.taa.as_mut().filter(|_| self.config.taa.enabled) else {
            return false;
        };
        stage.objects_moved = objects_moved;
        if !objects_moved {
            return false;
        }
        stage.ensure_targets(device, w, h);
        let unjittered = camera.with_jitter(Vec2::ZERO).view_proj();
        let prev = stage.prev_camera.map_or(unjittered, |c| c.view_proj());
        stage
            .velocity
            .upload_camera(queue, camera.view_proj(), unjittered, prev);
        stage.stamped = true;
        true
    }

    /// Notes whether `scene` may animate in ways the velocity prepass does not capture (skinned
    /// or VAT meshes, a changing scene time); TAA then clips its history as under motion.
    pub(crate) fn note_taa_scene(&mut self, scene: &Scene) {
        let Some(stage) = self.lazy.taa.as_mut().filter(|_| self.config.taa.enabled) else {
            return;
        };
        let time_changed = stage
            .prev_time
            .is_some_and(|t| t.to_bits() != scene.time.to_bits());
        stage.prev_time = Some(scene.time);
        stage.unvectored =
            time_changed || !scene.skinned_meshes().is_empty() || !scene.vat_meshes().is_empty();
    }

    /// The velocity prepass pipeline, once TAA has been enabled.
    pub(crate) fn taa_velocity_pipeline(&self) -> Option<&TaaVelocityPipeline> {
        self.lazy.taa.as_ref().map(|s| &s.velocity)
    }

    /// Begins the velocity prepass, clearing motion to zero and depth to the far plane. Returns
    /// `None` before [`Self::prepare_taa_velocity`] allocated the targets.
    pub(crate) fn begin_taa_velocity<'e>(
        &'e self,
        encoder: &'e mut wgpu::CommandEncoder,
    ) -> Option<wgpu::RenderPass<'e>> {
        let t = self.lazy.taa.as_ref()?.targets.as_ref()?;
        Some(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-taa-velocity-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &t.velocity.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &t.motion_depth.view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn taa_uniforms_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<TaaUniforms>(), 112);
        assert_eq!(std::mem::size_of::<TaaUniforms>() % 16, 0);
    }
}
