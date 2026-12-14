//! The lazy temporal anti-aliasing stage of [`EffectComposer`] ([`super::TaaConfig`]): its
//! screen-sized targets, the history state, and the composer entry points that jitter the
//! camera, feed the velocity prepass, and report whether accumulation has settled.
//!
//! The resolve writes a stable output texture that bloom and the composite bind once, then copies
//! it into the history texture the next frame reads. Copying instead of alternating two history
//! textures keeps every downstream bind group unchanged from frame to frame.
//!
//! While TAA upscales, the velocity prepass and everything the resolve reads run at the scene's
//! scaled size, and the output, history and fade backdrop are output-sized; the upscaling
//! resolve (`fs_taa_upscale`) is compiled on first use.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2};
use relic_core::{Camera, Scene};

use super::stage::{
    StageCx, buffer_entry, depth_entry, fullscreen_pass, fullscreen_pipeline, fullscreen_shader,
    sampler_bind, sampler_entry, uniform_buffer, view_entry,
};
use super::taa::{TaaChange, TaaHistory, is_camera_cut, reprojection_matrix, taa_jitter_ndc};
use super::taa_velocity::{TaaVelocityPipeline, VELOCITY_FORMAT};
use super::taa_watch::{SceneChange, SceneWatch, UpstreamConfig, clip_params};
use super::taa_wgsl::{TAA_RESOLVE_WGSL, TAA_UPSCALE_WGSL};
use super::{EffectComposer, HDR_COLOR_FORMAT, PostProcessConfig};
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
    /// suppression, share of the history in the presented image]`.
    clip: [f32; 4],
    /// `[width, height, 1 / width, 1 / height]` of the output, which is [`Self::viewport`]
    /// unless upscaling.
    output: [f32; 4],
    /// Upscaling only: `[jitter x, jitter y (input pixels, +Y down), expected kernel weight per
    /// frame, history weight kept at rest]` (see `fs_taa_upscale`).
    upscale: [f32; 4],
    /// `[read the reactive mask, read last frame's reactive mask, unused, unused]`.
    reactive: [f32; 4],
}

/// Radius-one bump kernel of the upscaling resolve integrated over the plane (`π / 3` output
/// pixels²): times the input's pixel density per output pixel, the kernel weight one jittered
/// frame adds to an output pixel on average.
const UPSCALE_KERNEL_AREA: f32 = std::f32::consts::PI / 3.0;

#[derive(Debug)]
struct ResolvePipeline {
    msaa: bool,
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    /// The upscaling resolve, on the same layout, compiled the first time TAA upscales.
    upscale: Option<wgpu::RenderPipeline>,
    /// Fades the captured image into the history during a fading restart.
    present_bgl: wgpu::BindGroupLayout,
    present: wgpu::RenderPipeline,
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
    /// Size of the output, history and backdrop.
    width: u32,
    height: u32,
    /// Size of the scene the resolve reads, and of the velocity prepass: the output size
    /// unless upscaling.
    input: (u32, u32),
    /// Resolve output: the HDR chain's tail, read by bloom and the composite.
    out: Target,
    /// The running average: last frame's resolve output.
    history: Target,
    /// The image presented when a fading restart began (`TaaPhase::Fading`), allocated on the
    /// first restart: a view that converges and stays still never needs it.
    backdrop: Option<Target>,
    /// Screen-space motion of moved instanced meshes.
    velocity: Target,
    /// Depth of the velocity prepass, compared with scene depth to tell whose motion a pixel
    /// shows.
    motion_depth: Target,
    /// Pixels custom draws marked this frame ([`super::TAA_REACTIVE_MASK_FORMAT`]): the
    /// resolve takes the current frame there.
    reactive: Target,
    /// Last frame's reactive mask: where marked content was, its history is stale too.
    reactive_prev: Target,
}

impl TaaTargets {
    /// Bytes per output pixel: two `Rgba16Float` colors.
    const OUTPUT_BYTES_PER_PIXEL: u64 = 8 + 8;
    /// Bytes per input pixel: `Rg16Float` velocity, `Depth32Float` and two `R8Unorm` reactive
    /// masks.
    const INPUT_BYTES_PER_PIXEL: u64 = 4 + 4 + 1 + 1;
    /// Bytes per pixel of the `Rgba16Float` backdrop, once allocated.
    const BACKDROP_BYTES_PER_PIXEL: u64 = 8;

    fn new(device: &wgpu::Device, input: (u32, u32), output: (u32, u32)) -> Self {
        let size = (output.0.max(1), output.1.max(1));
        let input = (input.0.max(1), input.1.max(1));
        let none = wgpu::TextureUsages::empty();
        Self {
            width: size.0,
            height: size.1,
            input,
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
            backdrop: None,
            velocity: Target::new(device, "relic-taa-velocity", input, VELOCITY_FORMAT, none),
            motion_depth: Target::new(device, "relic-taa-motion-depth", input, DEPTH_FORMAT, none),
            // Drawn by custom draws over the scene, so at the scene's (input) size.
            reactive: Target::new(
                device,
                "relic-taa-reactive",
                input,
                super::TAA_REACTIVE_MASK_FORMAT,
                wgpu::TextureUsages::COPY_SRC,
            ),
            reactive_prev: Target::new(
                device,
                "relic-taa-reactive-prev",
                input,
                super::TAA_REACTIVE_MASK_FORMAT,
                wgpu::TextureUsages::COPY_DST,
            ),
        }
    }

    /// Whether the resolve reconstructs a larger output than the scene it reads.
    fn upscaled(&self) -> bool {
        self.input != (self.width, self.height)
    }

    fn bytes(&self) -> u64 {
        let pixels = |(w, h): (u32, u32)| u64::from(w) * u64::from(h);
        let output = Self::OUTPUT_BYTES_PER_PIXEL
            + self
                .backdrop
                .as_ref()
                .map_or(0, |_| Self::BACKDROP_BYTES_PER_PIXEL);
        pixels((self.width, self.height)) * output
            + pixels(self.input) * Self::INPUT_BYTES_PER_PIXEL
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
    present_bind_group: Option<wgpu::BindGroup>,
    history: TaaHistory,
    /// Sequence length the history was accumulated with.
    samples: u32,
    /// Unjittered camera of the last resolved frame.
    prev_camera: Option<Camera>,
    /// Whether an instanced mesh moved this frame.
    objects_moved: bool,
    /// Whether the renderer saw an entry of the scene change since the last frame (its content
    /// watch, `renderer/taa_signature.rs`).
    content_changed: bool,
    /// Settings of the post stages before the resolve, last frame.
    upstream: Option<UpstreamConfig>,
    /// Set by [`EffectComposer::note_taa_content_changed`] for what the renderer cannot see.
    external_change: bool,
    /// Whether the velocity prepass ran this frame.
    stamped: bool,
    /// Whether custom draws marked pixels in the reactive mask this frame.
    reactive: bool,
    /// Whether they did in the last resolved frame, whose mask is then in `reactive_prev`.
    reactive_last: bool,
    /// Scene-level changes since the last frame.
    watch: SceneWatch,
    scene: SceneChange,
}

impl TaaStage {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        Self {
            ubo: uniform_buffer::<TaaUniforms>(device, "relic-taa-ub"),
            pipeline: None,
            velocity: TaaVelocityPipeline::new(device),
            targets: None,
            bind_group: None,
            present_bind_group: None,
            history: TaaHistory::default(),
            samples: 0,
            prev_camera: None,
            objects_moved: false,
            content_changed: false,
            upstream: None,
            external_change: false,
            stamped: false,
            reactive: false,
            reactive_last: false,
            watch: SceneWatch::default(),
            scene: SceneChange::default(),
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

    /// Allocates the targets for resolving an `input`-sized scene into an `output`-sized image,
    /// dropping the history when either size changed.
    fn ensure_targets(&mut self, device: &wgpu::Device, input: (u32, u32), output: (u32, u32)) {
        let (input, output) = (
            (input.0.max(1), input.1.max(1)),
            (output.0.max(1), output.1.max(1)),
        );
        let fits = self
            .targets
            .as_ref()
            .is_some_and(|t| t.input == input && (t.width, t.height) == output);
        if !fits {
            self.targets = Some(TaaTargets::new(device, input, output));
            self.bind_group = None;
            self.present_bind_group = None;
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
            self.present_bind_group = None;
        }
        if cx.rebuild {
            self.bind_group = None;
            self.present_bind_group = None;
        }
        self.ensure_targets(cx.device, (cx.width, cx.height), cx.taa_output);
        if let (Some(pipe), Some(t)) = (&mut self.pipeline, &self.targets)
            && t.upscaled()
            && pipe.upscale.is_none()
        {
            pipe.upscale = Some(Self::build_upscale_pipeline(cx.device, pipe));
        }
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
                    view_entry(8, &t.reactive.view),
                    view_entry(9, &t.reactive_prev.view),
                ],
            }));
        }
        t.out.view.clone()
    }

    /// Allocates the backdrop of a fading restart, and the present pass's bind group, unless
    /// they exist.
    fn ensure_backdrop(&mut self, device: &wgpu::Device) {
        let (Some(pipe), Some(t)) = (&self.pipeline, &mut self.targets) else {
            return;
        };
        let backdrop = t.backdrop.get_or_insert_with(|| {
            self.present_bind_group = None;
            Target::new(
                device,
                "relic-taa-backdrop",
                (t.width, t.height),
                HDR_COLOR_FORMAT,
                wgpu::TextureUsages::COPY_DST,
            )
        });
        if self.present_bind_group.is_none() {
            self.present_bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-taa-present-bg"),
                layout: &pipe.present_bgl,
                entries: &[
                    buffer_entry(0, &self.ubo),
                    view_entry(3, &t.history.view),
                    view_entry(7, &backdrop.view),
                ],
            }));
        }
    }

    /// Advances the history, resolves this frame into the output, and copies the output into
    /// the history for the next frame. `cx.camera` is the jittered camera the scene was drawn
    /// with; `area` is the scene's pixel count relative to the output's (`1` unless upscaling).
    pub(super) fn encode(
        &mut self,
        cx: &StageCx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        post: &PostProcessConfig,
        area: f32,
    ) {
        let cfg = &post.taa;
        let samples = cfg.sample_count_at(area);
        let camera = cx.camera.with_jitter(Vec2::ZERO);
        self.check_continuity(&camera, samples);
        let view_proj = camera.view_proj();
        let prev_view_proj = self.prev_camera.map_or(view_proj, |c| c.view_proj());
        let moved =
            !matrices_close(prev_view_proj, view_proj) | std::mem::take(&mut self.objects_moved);
        let upstream = UpstreamConfig::of(post);
        let restyled = self
            .upstream
            .replace(upstream)
            .is_some_and(|u| u != upstream);
        let reactive = std::mem::take(&mut self.reactive);
        let reactive_last = std::mem::replace(&mut self.reactive_last, reactive);
        let content = reactive
            | std::mem::take(&mut self.content_changed)
            | std::mem::take(&mut self.external_change)
            | self.scene.changed
            | restyled;
        let change = match (content, moved) {
            (true, _) => TaaChange::Content,
            (false, true) => TaaChange::Motion,
            (false, false) => TaaChange::None,
        };
        let blend = self.history.advance(samples, change);
        let stamped = std::mem::take(&mut self.stamped);
        self.prev_camera = Some(camera);
        if blend.hold {
            // The output still holds the converged image this frame would only disturb.
            return;
        }
        if blend.capture {
            self.ensure_backdrop(cx.device);
        }
        let (Some(pipe), Some(t), Some(bind_group)) =
            (&self.pipeline, &self.targets, &self.bind_group)
        else {
            return;
        };
        let output = {
            let (w, h) = (t.width as f32, t.height as f32);
            [w, h, 1.0 / w, 1.0 / h]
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
            clip: {
                let [size, bounded, firefly, _] =
                    clip_params(change != TaaChange::None, self.scene.unvectored);
                [size, bounded, firefly, blend.present]
            },
            output,
            upscale: upscale_params(cx, area, samples),
            reactive: [
                if reactive { 1.0 } else { 0.0 },
                if reactive_last { 1.0 } else { 0.0 },
                0.0,
                0.0,
            ],
        };
        cx.queue
            .write_buffer(&self.ubo, 0, bytemuck::bytes_of(&uniforms));
        let size = wgpu::Extent3d {
            width: t.width,
            height: t.height,
            depth_or_array_layers: 1,
        };
        // The output still holds the image presented last frame.
        if blend.capture
            && let Some(backdrop) = &t.backdrop
        {
            encoder.copy_texture_to_texture(
                t.out.texture.as_image_copy(),
                backdrop.texture.as_image_copy(),
                size,
            );
        }
        if blend.adopt {
            encoder.copy_texture_to_texture(
                t.out.texture.as_image_copy(),
                t.history.texture.as_image_copy(),
                size,
            );
        }
        let resolve = match &pipe.upscale {
            Some(upscale) if t.upscaled() => upscale,
            _ => &pipe.pipeline,
        };
        fullscreen_pass(
            encoder,
            "relic-taa-resolve-pass",
            &t.out.view,
            resolve,
            bind_group,
        );
        encoder.copy_texture_to_texture(
            t.out.texture.as_image_copy(),
            t.history.texture.as_image_copy(),
            size,
        );
        if blend.present < 1.0
            && let Some(present_bind_group) = &self.present_bind_group
        {
            fullscreen_pass(
                encoder,
                "relic-taa-present-pass",
                &t.out.view,
                &pipe.present,
                present_bind_group,
            );
        }
    }

    /// Frees the screen-sized targets and the history (the compiled pipelines stay warm).
    pub(super) fn release(&mut self) {
        self.targets = None;
        self.bind_group = None;
        self.present_bind_group = None;
        self.history.reset();
        self.prev_camera = None;
        self.objects_moved = false;
        self.content_changed = false;
        self.external_change = false;
        self.upstream = None;
        self.stamped = false;
        self.reactive = false;
        self.reactive_last = false;
        self.watch.reset();
        self.scene = SceneChange::default();
    }

    pub(super) fn has_attachments(&self) -> bool {
        self.targets.is_some()
    }

    pub(super) fn bytes(&self) -> u64 {
        self.targets.as_ref().map_or(0, TaaTargets::bytes)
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
                sampled_texture_entry(8),
                sampled_texture_entry(9),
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
        let present_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-taa-present-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                sampled_texture_entry(3),
                sampled_texture_entry(7),
            ],
        });
        let present = fullscreen_pipeline(
            device,
            "relic-taa-present-pipeline",
            &present_bgl,
            &shader,
            "fs_taa_present",
            HDR_COLOR_FORMAT,
        );
        ResolvePipeline {
            msaa,
            bgl,
            pipeline,
            upscale: None,
            present_bgl,
            present,
        }
    }

    /// The upscaling resolve on `pipe`'s bind-group layout, so it binds the same group.
    fn build_upscale_pipeline(
        device: &wgpu::Device,
        pipe: &ResolvePipeline,
    ) -> wgpu::RenderPipeline {
        let body = format!("{TAA_RESOLVE_WGSL}\n{TAA_UPSCALE_WGSL}");
        let shader = fullscreen_shader(device, "relic-taa-upscale-shader", Some(pipe.msaa), &body);
        fullscreen_pipeline(
            device,
            "relic-taa-upscale-pipeline",
            &pipe.bgl,
            &shader,
            "fs_taa_upscale",
            HDR_COLOR_FORMAT,
        )
    }
}

/// The resolve's `upscale` uniform for this frame: the jitter in input pixels, the kernel
/// weight a frame adds to an output pixel on average, and the history weight kept at rest, a
/// full sequence's worth, so the history is the mean of one pass and a later pass blends in at
/// `1 / samples` per frame as without upscaling. Zero unless upscaling.
fn upscale_params(cx: &StageCx<'_>, area: f32, samples: u32) -> [f32; 4] {
    if area >= 1.0 {
        return [0.0; 4];
    }
    let jitter = cx.camera.jitter;
    let per_frame = UPSCALE_KERNEL_AREA * area;
    [
        0.5 * jitter.x * cx.width as f32,
        -0.5 * jitter.y * cx.height as f32,
        per_frame,
        per_frame * samples as f32,
    ]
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
        let samples = cfg.sample_count_at(self.taa_input_area());
        let stage = self
            .lazy
            .taa
            .get_or_insert_with(|| Box::new(TaaStage::new(&device)));
        stage.check_continuity(&camera.with_jitter(Vec2::ZERO), samples);
        camera.with_jitter(taa_jitter_ndc(stage.history.jitter_index(), samples, w, h))
    }

    /// Returns `true` while TAA is enabled and its history has not yet converged, so the host
    /// should draw another frame. A still scene converges after [`super::TaaConfig::samples`]
    /// frames, or the longer [`super::TaaConfig::sample_count_at`] while TAA upscales. A later
    /// frame in which nothing moved or changed keeps it converged; motion starts one more pass
    /// through the jitter sequence, and a change of the scene's content one more after the
    /// quiet frame that ends it (at most [`super::MAX_TAA_SETTLE_FRAMES`] in all, upscaled or
    /// not).
    pub fn taa_settling(&self) -> bool {
        self.config.taa.enabled
            && !self
                .lazy
                .taa
                .as_ref()
                .is_some_and(|s| s.has_attachments() && s.history.converged() && !s.external_change)
    }

    /// Tells TAA that the next frame's image differs from the last for a reason the renderer
    /// cannot see, so its history is stale: what custom draws
    /// ([`crate::Renderer::encode_with_composer_and_custom_draws`]), splats or compute particles
    /// draw, other GPU-side writes, a separate render-target scene changed in place, or
    /// [`crate::Renderer::ibl_cache_mut`] settings. TAA then clips its history as under motion
    /// and, once such changes stop, accumulates a fresh pass, and [`Self::taa_settling`] turns
    /// `true` until it has. The scene, the camera and the post settings before the resolve are
    /// compared every frame without this call (ARCHITECTURE.md lists what is compared). Does
    /// nothing while TAA is off.
    pub fn note_taa_content_changed(&mut self) {
        if let Some(stage) = self.lazy.taa.as_mut().filter(|_| self.config.taa.enabled) {
            stage.external_change = true;
        }
    }

    /// Drops the TAA history, so the next frame starts accumulating from scratch. Call it on a
    /// cut the automatic check misses, such as switching to an unrelated scene under a camera
    /// that did not move.
    pub fn reset_taa_history(&mut self) {
        if let Some(stage) = &mut self.lazy.taa {
            stage.history.reset();
            stage.prev_camera = None;
            stage.watch.reset();
        }
    }

    /// Returns `true` if TAA's screen-sized targets are allocated.
    pub fn has_taa_attachments(&self) -> bool {
        self.lazy.taa.as_ref().is_some_and(|s| s.has_attachments())
    }

    /// Records whether a mesh with motion vectors moved this frame and whether the renderer saw
    /// a content change (see `TaaStage::content_changed`) and, if a mesh moved, readies the
    /// velocity prepass for the jittered `camera` the scene was drawn with. Returns `true` when
    /// the renderer should stamp moved meshes with [`Self::taa_velocity_pipeline`] into
    /// [`Self::begin_taa_velocity`].
    pub(crate) fn prepare_taa_velocity(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        objects_moved: bool,
        content_changed: bool,
    ) -> bool {
        let input = (self.hdr_target.width(), self.hdr_target.height());
        let output = self.taa_output_size();
        let Some(stage) = self.lazy.taa.as_mut().filter(|_| self.config.taa.enabled) else {
            return false;
        };
        stage.objects_moved = objects_moved;
        stage.content_changed = content_changed;
        if !objects_moved {
            return false;
        }
        stage.ensure_targets(device, input, output);
        let unjittered = camera.with_jitter(Vec2::ZERO).view_proj();
        let prev = stage.prev_camera.map_or(unjittered, |c| c.view_proj());
        stage
            .velocity
            .upload_camera(queue, camera.view_proj(), unjittered, prev);
        stage.stamped = true;
        true
    }

    /// Compares `scene`'s scene-wide state with the last frame (see `SceneWatch`) and notes
    /// whether it holds skinned or VAT meshes; TAA then treats a difference as a content change
    /// and clips its history as under motion while such meshes are present.
    pub(crate) fn note_taa_scene(&mut self, scene: &Scene) {
        let Some(stage) = self.lazy.taa.as_mut().filter(|_| self.config.taa.enabled) else {
            return;
        };
        stage.scene = stage.watch.observe(scene);
    }

    /// Readies the reactive mask at the size the scene renders at (the internal size while
    /// upscaling) and returns `true` while TAA is enabled, so [`Self::begin_taa_reactive_mask`]
    /// can open it.
    pub(crate) fn prepare_taa_reactive_mask(&mut self, device: &wgpu::Device) -> bool {
        let input = (self.hdr_target.width(), self.hdr_target.height());
        let output = self.taa_output_size();
        let Some(stage) = self.lazy.taa.as_mut().filter(|_| self.config.taa.enabled) else {
            return false;
        };
        stage.ensure_targets(device, input, output);
        true
    }

    /// Begins the reactive mask pass, cleared to zero: `1×`, no depth attachment, one
    /// [`super::TAA_REACTIVE_MASK_FORMAT`] colour target. `None` while TAA is off.
    pub(crate) fn begin_taa_reactive_mask<'e>(
        &'e self,
        encoder: &'e mut wgpu::CommandEncoder,
    ) -> Option<wgpu::RenderPass<'e>> {
        let stage = self.lazy.taa.as_ref()?;
        let t = stage.targets.as_ref()?;
        if stage.reactive_last {
            // Keep last frame's marks: the history there shows where marked content was.
            encoder.copy_texture_to_texture(
                t.reactive.texture.as_image_copy(),
                t.reactive_prev.texture.as_image_copy(),
                wgpu::Extent3d {
                    width: t.input.0,
                    height: t.input.1,
                    depth_or_array_layers: 1,
                },
            );
        }
        Some(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-taa-reactive-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &t.reactive.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        }))
    }

    /// Records whether custom draws marked moving content in the reactive mask this frame: the
    /// resolve then takes the current frame where they did, and the frame counts as a content
    /// change, so TAA keeps settling while they move.
    pub(crate) fn note_taa_reactive(&mut self, marked: bool) {
        if let Some(stage) = self.lazy.taa.as_mut().filter(|_| self.config.taa.enabled) {
            stage.reactive = marked;
        }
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
        assert_eq!(std::mem::size_of::<TaaUniforms>(), 160);
        assert_eq!(std::mem::size_of::<TaaUniforms>() % 16, 0);
    }
}
