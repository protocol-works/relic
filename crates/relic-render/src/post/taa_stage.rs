//! The lazy temporal anti-aliasing stage of [`EffectComposer`] ([`super::TaaConfig`]): its
//! screen-sized targets, the history state, and the composer entry points that jitter the
//! camera, feed the velocity prepass, and report whether accumulation has settled.
//!
//! The resolve ping-pongs between two output-sized targets (`frames: [Target; 2]`) so the
//! previous frame's resolved history is read directly on the next frame with zero per-frame
//! `copy_texture_to_texture` blits, while bloom and the composite swap between two cached bind
//! groups at zero steady-state allocation cost.
//!
//! While TAA upscales, the velocity prepass and everything the resolve reads run at the scene's
//! scaled size, and the output, history and fade backdrop are output-sized; the upscaling
//! resolve (`fs_taa_upscale`) is compiled on first use.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2};
use relic_core::Camera;

#[cfg(doc)]
use super::EffectComposer;
use super::stage::{
    StageCx, buffer_entry, depth_entry, fullscreen_pass, fullscreen_pipeline,
    fullscreen_shader_maybe_f16, sampler_bind, sampler_entry, uniform_buffer, view_entry,
};
use super::taa::{TaaChange, TaaHistory, is_camera_cut, reprojection_matrix};
use super::taa_velocity::{TaaVelocityPipeline, VELOCITY_FORMAT};
use super::taa_watch::{SceneChange, SceneWatch, UpstreamConfig, clip_params};
use super::taa_wgsl::{TAA_RESOLVE_WGSL, TAA_UPSCALE_WGSL};
use super::taa_wgsl_f16::{TAA_RESOLVE_F16_WGSL, TAA_UPSCALE_F16_WGSL};
use super::{HDR_COLOR_FORMAT, PostProcessConfig};
use crate::context::{DEPTH_FORMAT, uniform_entry};
use crate::texture::sampled_texture_entry;

mod composer;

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
    /// `[read the reactive mask, read last frame's reactive mask, something moved or changed
    /// this frame, camera reprojection active]`.
    flags: [f32; 4],
    /// Conservative input-pixel bounding rect `[min_x, min_y, max_x, max_y]` covering all
    /// stamped current- and previous-frame dynamic motion silhouettes (padded for 3×3 dilation).
    motion_rect: [f32; 4],
}

/// Radius-one bump kernel of the upscaling resolve integrated over the plane (`π / 3` output
/// pixels²): times the input's pixel density per output pixel, the kernel weight one jittered
/// frame adds to an output pixel on average.
const UPSCALE_KERNEL_AREA: f32 = std::f32::consts::PI / 3.0;

#[derive(Debug)]
struct ResolvePipeline {
    msaa: bool,
    format: wgpu::TextureFormat,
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
    /// Size of `frames` and `backdrop`.
    width: u32,
    height: u32,
    /// Texture format of `frames` and `backdrop`.
    format: wgpu::TextureFormat,
    /// Size of the scene the resolve reads, and of the velocity prepass: the output size
    /// unless upscaling.
    input: (u32, u32),
    /// Two ping-pong output-sized HDR targets alternating between history and resolve/present
    /// output, avoiding per-frame `copy_texture_to_texture` blits.
    frames: [Target; 2],
    /// The image presented when a fading restart began (`TaaPhase::Fading`), allocated on the
    /// first restart: a view that converges and stays still never needs it.
    backdrop: Option<Target>,
    /// Screen-space motion of moved instanced and skinned meshes (`1× Rg16Float`).
    velocity: Target,
    /// Ping-pong depth targets of the velocity prepass (`[curr, prev]`), compared with scene depth
    /// for 3×3 foreground dilation and previous-frame disocclusion detection.
    motion_depth: [Target; 2],
    /// Pixels marked reactive this frame ([`super::TAA_REACTIVE_MASK_FORMAT`]).
    reactive: Target,
    /// Last frame's reactive mask: where marked content was, its history is reduced too.
    reactive_prev: Target,
}

impl TaaTargets {
    /// Bytes per input pixel: `Rg16Float` velocity (`4`), two `Depth32Float` motion-depth targets
    /// (`8`), and two `R8Unorm` reactive masks (`2`).
    const INPUT_BYTES_PER_PIXEL: u64 = 4 + 4 + 4 + 1 + 1;

    fn new(
        device: &wgpu::Device,
        input: (u32, u32),
        output: (u32, u32),
        format: wgpu::TextureFormat,
    ) -> Self {
        let size = (output.0.max(1), output.1.max(1));
        let input = (input.0.max(1), input.1.max(1));
        let none = wgpu::TextureUsages::empty();
        Self {
            width: size.0,
            height: size.1,
            format,
            input,
            frames: [
                Target::new(
                    device,
                    "relic-taa-frame-0",
                    size,
                    format,
                    wgpu::TextureUsages::COPY_SRC,
                ),
                Target::new(
                    device,
                    "relic-taa-frame-1",
                    size,
                    format,
                    wgpu::TextureUsages::COPY_SRC,
                ),
            ],
            backdrop: None,
            velocity: Target::new(device, "relic-taa-velocity", input, VELOCITY_FORMAT, none),
            motion_depth: [
                Target::new(
                    device,
                    "relic-taa-motion-depth-0",
                    input,
                    DEPTH_FORMAT,
                    none,
                ),
                Target::new(
                    device,
                    "relic-taa-motion-depth-1",
                    input,
                    DEPTH_FORMAT,
                    none,
                ),
            ],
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
        let color_bpp = super::stage::bytes_per_pixel(self.format);
        let output = 2 * color_bpp + self.backdrop.as_ref().map_or(0, |_| color_bpp);
        pixels((self.width, self.height)) * output
            + pixels(self.input) * Self::INPUT_BYTES_PER_PIXEL
    }
}

#[derive(Clone, Copy, Debug)]
struct TaaFramePlan {
    uniforms: TaaUniforms,
    capture_src: Option<usize>,
    src_hist_slot: usize,
    curr_md_slot: usize,
    resolve_dst: usize,
    present_dst: Option<usize>,
}

/// Lazy TAA stage: resolve pipeline, velocity prepass, targets, and accumulation state.
#[derive(Debug)]
pub(super) struct TaaStage {
    ubo: wgpu::Buffer,
    /// Reads depth. WebGPU allows no filtering sampler there, though native drivers accept one.
    depth_sampler: wgpu::Sampler,
    pipeline: Option<ResolvePipeline>,
    velocity: TaaVelocityPipeline,
    targets: Option<TaaTargets>,
    /// Cached resolve bind groups indexed by `[src_hist_slot][curr_md_slot]`, paired with the
    /// bound upstream `color` view.
    bind_groups: [[Option<(wgpu::TextureView, wgpu::BindGroup)>; 2]; 2],
    /// Cached present bind groups indexed by `resolve_dst` (`0` or `1`), reading
    /// `frames[resolve_dst]` as history and `backdrop`.
    present_bind_groups: [Option<wgpu::BindGroup>; 2],
    /// Slot in `TaaTargets::frames` holding the current running average.
    avg_slot: usize,
    /// Slot in `TaaTargets::frames` holding the most recently presented output.
    tail_slot: usize,
    /// Next slot in `TaaTargets::motion_depth` to stamp in `begin_taa_velocity`.
    motion_depth_slot: usize,
    /// Slot in `TaaTargets::motion_depth` most recently stamped this frame (for SSR/Cinematic).
    active_motion_depth_slot: usize,
    /// Frame plan computed in [`Self::prepare`] and consumed in [`Self::encode`].
    plan: Option<TaaFramePlan>,
    history: TaaHistory,
    /// Sequence length the history was accumulated with.
    samples: u32,
    /// Unjittered camera of the last resolved frame.
    prev_camera: Option<Camera>,
    /// Whether an instanced or skinned mesh moved this frame.
    objects_moved: bool,
    /// Whether the renderer saw an entry of the scene change since the last frame (its content
    /// watch, `renderer/taa_signature.rs`).
    content_changed: bool,
    /// Settings of the post stages before the resolve, last frame.
    upstream: Option<UpstreamConfig>,
    /// Set by [`EffectComposer::note_taa_content_changed`] for what the renderer cannot see.
    external_change: bool,
    /// Whether the velocity prepass ran this frame (consumed in `prepare`).
    stamped: bool,
    /// Whether the velocity prepass ran on the active frame (retained across `prepare`..`encode`).
    active_stamped: bool,
    /// Whether the velocity prepass ran on the previous resolved frame.
    stamped_last: bool,
    /// Conservative input-pixel bounding rect of current-frame dynamic movers.
    motion_rect: [f32; 4],
    /// Conservative input-pixel bounding rect of previous-frame dynamic movers.
    prev_motion_rect: [f32; 4],
    /// Whether custom draws marked moving content in the reactive mask this frame.
    reactive: bool,
    /// Whether built-in scene reactive surfaces were stamped into the reactive mask this frame.
    builtin_reactive: bool,
    /// Whether reactive pixels were stamped in the last resolved frame (`reactive_prev`).
    reactive_last: bool,
    /// Scene-level changes since the last frame.
    watch: SceneWatch,
    scene: SceneChange,
}

impl TaaStage {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        Self {
            ubo: uniform_buffer::<TaaUniforms>(device, "relic-taa-ub"),
            depth_sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("relic-taa-depth-sampler"),
                ..Default::default()
            }),
            pipeline: None,
            velocity: TaaVelocityPipeline::new(device),
            targets: None,
            bind_groups: [[None, None], [None, None]],
            present_bind_groups: [None, None],
            avg_slot: 0,
            tail_slot: 0,
            motion_depth_slot: 0,
            active_motion_depth_slot: 0,
            plan: None,
            history: TaaHistory::default(),
            samples: 0,
            prev_camera: None,
            objects_moved: false,
            content_changed: false,
            upstream: None,
            external_change: false,
            stamped: false,
            active_stamped: false,
            stamped_last: false,
            motion_rect: [0.0, 0.0, 1e9, 1e9],
            prev_motion_rect: [0.0, 0.0, 1e9, 1e9],
            reactive: false,
            builtin_reactive: false,
            reactive_last: false,
            watch: SceneWatch::default(),
            scene: SceneChange::default(),
        }
    }

    /// Velocity target written by the TAA velocity prepass (`Rg16Float`, UV motion), if stamped
    /// this frame.
    #[cfg(feature = "postfx-cinematic")]
    pub(super) fn velocity_view(&self) -> Option<&wgpu::TextureView> {
        self.active_stamped
            .then(|| self.targets.as_ref().map(|t| &t.velocity.view))
            .flatten()
    }

    /// Velocity and motion-depth targets of the TAA velocity prepass, plus whether moving objects
    /// were stamped this frame.
    #[cfg(feature = "postfx-extended")]
    pub(super) fn motion_views(&self) -> Option<(&wgpu::TextureView, &wgpu::TextureView, bool)> {
        let t = self.targets.as_ref()?;
        let md = &t.motion_depth[self.active_motion_depth_slot & 1].view;
        Some((&t.velocity.view, md, self.active_stamped))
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
            self.stamped_last = false;
            self.reactive_last = false;
            self.samples = samples;
        }
    }

    /// Allocates the targets for resolving an `input`-sized scene into an `output`-sized image,
    /// dropping the history when either size or format changed.
    ///
    /// Upscaling stores the accumulated sample weight in `history.a`, so it requires `Rgba16Float`
    /// even when compact `Rg11b10Ufloat` HDR is enabled for the scene/bloom/native-TAA targets.
    fn ensure_targets(
        &mut self,
        device: &wgpu::Device,
        input: (u32, u32),
        output: (u32, u32),
        hdr_format: wgpu::TextureFormat,
    ) {
        let (input, output) = (
            (input.0.max(1), input.1.max(1)),
            (output.0.max(1), output.1.max(1)),
        );
        let format = if input != output {
            HDR_COLOR_FORMAT
        } else {
            hdr_format
        };
        let fits = self.targets.as_ref().is_some_and(|t| {
            t.input == input && (t.width, t.height) == output && t.format == format
        });
        if !fits {
            self.targets = Some(TaaTargets::new(device, input, output, format));
            self.bind_groups = [[None, None], [None, None]];
            self.present_bind_groups = [None, None];
            self.avg_slot = 0;
            self.tail_slot = 0;
            self.motion_depth_slot = 0;
            self.active_motion_depth_slot = 0;
            self.stamped_last = false;
            self.reactive_last = false;
            self.plan = None;
            self.history.reset();
            self.prev_camera = None;
        }
    }

    /// Allocates the targets and bind groups, advances the temporal state machine, and returns
    /// the ping-pong target view this frame presents to bloom and the composite.
    pub(super) fn prepare(
        &mut self,
        cx: &StageCx<'_>,
        color: &wgpu::TextureView,
        post: &PostProcessConfig,
        area: f32,
    ) -> wgpu::TextureView {
        let input = (cx.width.max(1), cx.height.max(1));
        let output = (cx.taa_output.0.max(1), cx.taa_output.1.max(1));
        let format = if input != output {
            HDR_COLOR_FORMAT
        } else {
            cx.hdr_format
        };
        if self
            .pipeline
            .as_ref()
            .is_none_or(|p| p.msaa != cx.msaa || p.format != format)
        {
            self.pipeline = Some(Self::build_pipeline(cx.device, cx.msaa, format));
            self.bind_groups = [[None, None], [None, None]];
            self.present_bind_groups = [None, None];
        }
        if cx.rebuild {
            self.bind_groups = [[None, None], [None, None]];
            self.present_bind_groups = [None, None];
        }
        self.ensure_targets(
            cx.device,
            (cx.width, cx.height),
            cx.taa_output,
            cx.hdr_format,
        );
        if let (Some(pipe), Some(t)) = (&mut self.pipeline, &self.targets)
            && t.upscaled()
            && pipe.upscale.is_none()
        {
            pipe.upscale = Some(Self::build_upscale_pipeline(cx.device, pipe));
        }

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
        let custom_reactive = std::mem::take(&mut self.reactive);
        let builtin_reactive = std::mem::take(&mut self.builtin_reactive);
        let any_reactive = custom_reactive | builtin_reactive;
        let reactive_last = std::mem::replace(&mut self.reactive_last, any_reactive);
        let content = custom_reactive
            | std::mem::take(&mut self.content_changed)
            | std::mem::take(&mut self.external_change)
            | self.scene.changed
            | restyled;
        let change = match (content, moved) {
            (true, _) => TaaChange::Content,
            (false, true) => TaaChange::Motion,
            (false, false) => TaaChange::None,
        };
        let camera_reprojects = self.prev_camera.is_some_and(|prev| prev != camera);
        let blend = self.history.advance(samples, change);
        let stamped = std::mem::take(&mut self.stamped);
        self.active_stamped = stamped;
        let curr_md_slot = self.motion_depth_slot & 1;
        self.active_motion_depth_slot = curr_md_slot;
        if stamped {
            self.motion_depth_slot = 1 - curr_md_slot;
        }
        let prev_stamped = std::mem::replace(&mut self.stamped_last, stamped) && !blend.reset;
        let curr_rect = if stamped {
            self.motion_rect
        } else {
            [1e9, 1e9, -1e9, -1e9]
        };
        let prev_rect = std::mem::replace(&mut self.prev_motion_rect, curr_rect);
        let union_rect = match (stamped, prev_stamped) {
            (true, true) => [
                curr_rect[0].min(prev_rect[0]),
                curr_rect[1].min(prev_rect[1]),
                curr_rect[2].max(prev_rect[2]),
                curr_rect[3].max(prev_rect[3]),
            ],
            (true, false) => curr_rect,
            (false, true) => prev_rect,
            (false, false) => [1e9, 1e9, -1e9, -1e9],
        };
        self.prev_camera = Some(camera);

        if blend.hold {
            self.plan = None;
            return self.targets.as_ref().map_or_else(
                || color.clone(),
                |t| t.frames[self.tail_slot & 1].view.clone(),
            );
        }

        let prev_tail = self.tail_slot & 1;
        let src_hist_slot = if blend.adopt || blend.capture {
            prev_tail
        } else {
            self.avg_slot & 1
        };
        let resolve_dst = 1 - src_hist_slot;
        let present_dst = (blend.present < 1.0).then_some(1 - resolve_dst);
        let next_tail = present_dst.unwrap_or(resolve_dst);
        self.avg_slot = resolve_dst;
        self.tail_slot = next_tail;

        if blend.capture || present_dst.is_some() {
            self.ensure_backdrop_for(cx.device, resolve_dst);
        }

        let (Some(pipe), Some(t)) = (&self.pipeline, &self.targets) else {
            self.plan = None;
            return color.clone();
        };
        let prev_md_slot = 1 - curr_md_slot;
        let needs_bg = self.bind_groups[src_hist_slot][curr_md_slot]
            .as_ref()
            .is_none_or(|(v, _)| v != color);
        if needs_bg {
            let bg = cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-taa-bg"),
                layout: &pipe.bgl,
                entries: &[
                    buffer_entry(0, &self.ubo),
                    view_entry(1, cx.depth),
                    view_entry(2, color),
                    view_entry(3, &t.frames[src_hist_slot].view),
                    sampler_bind(4, cx.sampler),
                    view_entry(5, &t.velocity.view),
                    view_entry(6, &t.motion_depth[curr_md_slot].view),
                    view_entry(8, &t.reactive.view),
                    view_entry(9, &t.reactive_prev.view),
                    sampler_bind(10, &self.depth_sampler),
                    view_entry(11, &t.motion_depth[prev_md_slot].view),
                ],
            });
            self.bind_groups[src_hist_slot][curr_md_slot] = Some((color.clone(), bg));
        }

        let output_wh = {
            let (w, h) = (t.width as f32, t.height as f32);
            [w, h, 1.0 / w, 1.0 / h]
        };
        let motion_bits = u32::from(stamped) | (u32::from(prev_stamped) << 1);
        let uniforms = TaaUniforms {
            reproject: reprojection_matrix(cx.camera.view_proj(), prev_view_proj, cx.camera.jitter)
                .to_cols_array_2d(),
            viewport: cx.viewport(),
            params: [
                blend.weight,
                cfg.motion_weight(),
                motion_bits as f32,
                if blend.reset { 1.0 } else { 0.0 },
            ],
            clip: {
                let [size, bounded, firefly, _] =
                    clip_params(change != TaaChange::None, self.scene.unvectored);
                [size, bounded, firefly, blend.present]
            },
            output: output_wh,
            upscale: upscale_params(cx, area, samples),
            flags: [
                if any_reactive { 1.0 } else { 0.0 },
                if reactive_last { 1.0 } else { 0.0 },
                if change == TaaChange::None { 0.0 } else { 1.0 },
                if camera_reprojects { 1.0 } else { 0.0 },
            ],
            motion_rect: union_rect,
        };
        self.plan = Some(TaaFramePlan {
            uniforms,
            capture_src: blend.capture.then_some(prev_tail),
            src_hist_slot,
            curr_md_slot,
            resolve_dst,
            present_dst,
        });
        t.frames[next_tail].view.clone()
    }

    /// Allocates the backdrop of a fading restart and the present bind group for `resolve_dst`.
    fn ensure_backdrop_for(&mut self, device: &wgpu::Device, resolve_dst: usize) {
        let (Some(pipe), Some(t)) = (&self.pipeline, &mut self.targets) else {
            return;
        };
        let backdrop = t.backdrop.get_or_insert_with(|| {
            self.present_bind_groups = [None, None];
            Target::new(
                device,
                "relic-taa-backdrop",
                (t.width, t.height),
                t.format,
                wgpu::TextureUsages::COPY_DST,
            )
        });
        let slot = resolve_dst & 1;
        if self.present_bind_groups[slot].is_none() {
            self.present_bind_groups[slot] =
                Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-taa-present-bg"),
                    layout: &pipe.present_bgl,
                    entries: &[
                        buffer_entry(0, &self.ubo),
                        view_entry(3, &t.frames[slot].view),
                        view_entry(7, &backdrop.view),
                    ],
                }));
        }
    }

    /// Encodes the planned TAA resolve (and optional fade backdrop capture / present) with zero
    /// normal-frame history copy blits.
    pub(super) fn encode(
        &mut self,
        cx: &StageCx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
    ) {
        let Some(plan) = self.plan.take() else {
            return;
        };
        let (Some(pipe), Some(t), Some((_, bind_group))) = (
            &self.pipeline,
            &self.targets,
            self.bind_groups[plan.src_hist_slot][plan.curr_md_slot].as_ref(),
        ) else {
            return;
        };
        crate::upload::write_buffer_maybe_belt(
            cx.queue,
            encoder,
            belt,
            &self.ubo,
            0,
            bytemuck::bytes_of(&plan.uniforms),
        );
        if let (Some(src_slot), Some(backdrop)) = (plan.capture_src, &t.backdrop) {
            encoder.copy_texture_to_texture(
                t.frames[src_slot].texture.as_image_copy(),
                backdrop.texture.as_image_copy(),
                wgpu::Extent3d {
                    width: t.width,
                    height: t.height,
                    depth_or_array_layers: 1,
                },
            );
        }
        let resolve = match &pipe.upscale {
            Some(upscale) if t.upscaled() => upscale,
            _ => &pipe.pipeline,
        };
        fullscreen_pass(
            encoder,
            "relic-taa-resolve-pass",
            &t.frames[plan.resolve_dst].view,
            resolve,
            bind_group,
            cx.sub_timestamps("taa resolve", "taa:resolve"),
        );
        if let Some(present_dst) = plan.present_dst
            && let Some(present_bg) = self.present_bind_groups[plan.resolve_dst].as_ref()
        {
            fullscreen_pass(
                encoder,
                "relic-taa-present-pass",
                &t.frames[present_dst].view,
                &pipe.present,
                present_bg,
                cx.sub_timestamps("taa resolve", "taa:present"),
            );
        }
    }

    /// Frees the screen-sized targets and the history (the compiled pipelines stay warm).
    pub(super) fn release(&mut self) {
        self.targets = None;
        self.bind_groups = [[None, None], [None, None]];
        self.present_bind_groups = [None, None];
        self.avg_slot = 0;
        self.tail_slot = 0;
        self.motion_depth_slot = 0;
        self.active_motion_depth_slot = 0;
        self.plan = None;
        self.history.reset();
        self.prev_camera = None;
        self.objects_moved = false;
        self.content_changed = false;
        self.external_change = false;
        self.upstream = None;
        self.stamped = false;
        self.active_stamped = false;
        self.stamped_last = false;
        self.reactive = false;
        self.builtin_reactive = false;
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

    fn build_pipeline(
        device: &wgpu::Device,
        msaa: bool,
        format: wgpu::TextureFormat,
    ) -> ResolvePipeline {
        let use_f16 = crate::context::supports_shader_f16(device);
        let shader = fullscreen_shader_maybe_f16(
            device,
            "relic-taa-shader",
            Some(msaa),
            use_f16,
            if use_f16 {
                TAA_RESOLVE_F16_WGSL
            } else {
                TAA_RESOLVE_WGSL
            },
        );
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
                wgpu::BindGroupLayoutEntry {
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    ..sampler_entry(10)
                },
                depth_entry(11, false),
            ],
        });
        let pipeline = fullscreen_pipeline(
            device,
            "relic-taa-pipeline",
            &bgl,
            &shader,
            "fs_taa",
            format,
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
            format,
        );
        ResolvePipeline {
            msaa,
            format,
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
        let use_f16 = crate::context::supports_shader_f16(device);
        let body = if use_f16 {
            format!("{TAA_RESOLVE_F16_WGSL}\n{TAA_UPSCALE_F16_WGSL}")
        } else {
            format!("{TAA_RESOLVE_WGSL}\n{TAA_UPSCALE_WGSL}")
        };
        let shader = fullscreen_shader_maybe_f16(
            device,
            "relic-taa-upscale-shader",
            Some(pipe.msaa),
            use_f16,
            &body,
        );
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

#[cfg(test)]
mod tests {
    use super::super::stage::fullscreen_source;
    use super::*;

    #[test]
    fn taa_uniforms_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<TaaUniforms>(), 160);
        assert_eq!(std::mem::size_of::<TaaUniforms>() % 16, 0);
    }

    /// A browser refuses a pipeline that reads depth through a filtering sampler, and with it every
    /// frame. Native validation lets it pass.
    #[test]
    fn depth_is_never_read_through_the_filtering_sampler() {
        use std::collections::HashSet;

        use rune_wgsl::ast::{Expr, Stmt};

        fn visit_expr(
            expr: &Expr,
            depth_globals: &HashSet<&str>,
            sampler_globals: &HashSet<&str>,
            depth_reads: &mut usize,
        ) {
            match expr {
                Expr::Lit(_) | Expr::Ident(_) => {}
                Expr::Unary { expr, .. } | Expr::Member { base: expr, .. } => {
                    visit_expr(expr, depth_globals, sampler_globals, depth_reads);
                }
                Expr::Binary { left, right, .. }
                | Expr::Index {
                    base: left,
                    index: right,
                } => {
                    visit_expr(left, depth_globals, sampler_globals, depth_reads);
                    visit_expr(right, depth_globals, sampler_globals, depth_reads);
                }
                Expr::Call { args, .. } => {
                    let mut depth_arg: Option<&str> = None;
                    let mut sampler_arg: Option<&str> = None;
                    for arg in args {
                        if let Expr::Ident(name) = arg {
                            if depth_globals.contains(name.as_str()) {
                                depth_arg = Some(name.as_str());
                            }
                            if sampler_globals.contains(name.as_str()) {
                                sampler_arg = Some(name.as_str());
                            }
                        }
                        visit_expr(arg, depth_globals, sampler_globals, depth_reads);
                    }
                    if let (Some(depth_name), Some(sampler_name)) = (depth_arg, sampler_arg) {
                        assert_eq!(sampler_name, "depth_sampler", "{depth_name}");
                        *depth_reads += 1;
                    }
                }
            }
        }

        fn visit_stmts(
            stmts: &[Stmt],
            depth_globals: &HashSet<&str>,
            sampler_globals: &HashSet<&str>,
            depth_reads: &mut usize,
        ) {
            for stmt in stmts {
                match stmt {
                    Stmt::Block(inner) => {
                        visit_stmts(inner, depth_globals, sampler_globals, depth_reads);
                    }
                    Stmt::Let { init, .. } | Stmt::Const { init, .. } => {
                        visit_expr(init, depth_globals, sampler_globals, depth_reads);
                    }
                    Stmt::Var { init: Some(e), .. }
                    | Stmt::PhonyAssign { rhs: e, .. }
                    | Stmt::Return { value: Some(e), .. }
                    | Stmt::Expr(e) => {
                        visit_expr(e, depth_globals, sampler_globals, depth_reads);
                    }
                    Stmt::Var { init: None, .. }
                    | Stmt::Return { value: None, .. }
                    | Stmt::Break(_)
                    | Stmt::Continue(_)
                    | Stmt::Discard(_) => {}
                    Stmt::Assign { lhs, rhs, .. } => {
                        visit_expr(lhs, depth_globals, sampler_globals, depth_reads);
                        visit_expr(rhs, depth_globals, sampler_globals, depth_reads);
                    }
                    Stmt::IncrDecr { lhs, .. } => {
                        visit_expr(lhs, depth_globals, sampler_globals, depth_reads);
                    }
                    Stmt::If {
                        cond,
                        then_body,
                        else_body,
                        ..
                    } => {
                        visit_expr(cond, depth_globals, sampler_globals, depth_reads);
                        visit_stmts(then_body, depth_globals, sampler_globals, depth_reads);
                        if let Some(eb) = else_body {
                            visit_stmts(eb, depth_globals, sampler_globals, depth_reads);
                        }
                    }
                    Stmt::For {
                        init,
                        cond,
                        update,
                        body,
                        ..
                    } => {
                        if let Some(i) = init {
                            visit_stmts(
                                std::slice::from_ref(i),
                                depth_globals,
                                sampler_globals,
                                depth_reads,
                            );
                        }
                        if let Some(c) = cond {
                            visit_expr(c, depth_globals, sampler_globals, depth_reads);
                        }
                        if let Some(u) = update {
                            visit_stmts(
                                std::slice::from_ref(u),
                                depth_globals,
                                sampler_globals,
                                depth_reads,
                            );
                        }
                        visit_stmts(body, depth_globals, sampler_globals, depth_reads);
                    }
                    Stmt::While { cond, body, .. } => {
                        visit_expr(cond, depth_globals, sampler_globals, depth_reads);
                        visit_stmts(body, depth_globals, sampler_globals, depth_reads);
                    }
                    Stmt::Loop {
                        body, continuing, ..
                    } => {
                        visit_stmts(body, depth_globals, sampler_globals, depth_reads);
                        if let Some(cont) = continuing {
                            visit_stmts(cont, depth_globals, sampler_globals, depth_reads);
                        }
                    }
                    Stmt::Switch {
                        selector, cases, ..
                    } => {
                        visit_expr(selector, depth_globals, sampler_globals, depth_reads);
                        for case in cases {
                            for sel in &case.selectors {
                                visit_expr(sel, depth_globals, sampler_globals, depth_reads);
                            }
                            visit_stmts(&case.body, depth_globals, sampler_globals, depth_reads);
                        }
                    }
                }
            }
        }

        let bodies = [
            (false, TAA_RESOLVE_WGSL, TAA_UPSCALE_WGSL),
            (true, TAA_RESOLVE_F16_WGSL, TAA_UPSCALE_F16_WGSL),
        ];
        for (f16, resolve, upscale) in bodies {
            let source = fullscreen_source(Some(false), f16, &format!("{resolve}\n{upscale}"));
            let validated = rune_wgsl::parse_and_validate_with_caps(
                &source,
                rune_wgsl::WgslCapabilities::empty(),
            )
            .expect("the resolve validates");
            let ast = rune_wgsl::parser::parse_module(&source).expect("the resolve parses");
            let depth_globals: HashSet<&str> = validated
                .globals()
                .iter()
                .filter(|g| matches!(g.ty, rune_wgsl::Type::TextureDepth2d))
                .map(|g| g.name.as_str())
                .collect();
            let sampler_globals: HashSet<&str> = validated
                .globals()
                .iter()
                .filter(|g| {
                    matches!(
                        g.ty,
                        rune_wgsl::Type::Sampler | rune_wgsl::Type::SamplerComparison
                    )
                })
                .map(|g| g.name.as_str())
                .collect();
            let mut depth_reads = 0;
            for func in &ast.functions {
                visit_stmts(
                    &func.body,
                    &depth_globals,
                    &sampler_globals,
                    &mut depth_reads,
                );
            }
            assert!(depth_reads > 0, "nothing was checked");
        }
    }
}
