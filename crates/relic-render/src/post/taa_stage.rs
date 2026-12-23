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
#[cfg(feature = "compute")]
mod compute;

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
    /// Size of the output, history and backdrop.
    width: u32,
    height: u32,
    /// Texture format of `out`, `history`, and `backdrop`.
    format: wgpu::TextureFormat,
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
    /// Bytes per input pixel: `Rg16Float` velocity, `Depth32Float` and two `R8Unorm` reactive
    /// masks.
    const INPUT_BYTES_PER_PIXEL: u64 = 4 + 4 + 1 + 1;

    fn new(
        device: &wgpu::Device,
        input: (u32, u32),
        output: (u32, u32),
        format: wgpu::TextureFormat,
    ) -> Self {
        let size = (output.0.max(1), output.1.max(1));
        let input = (input.0.max(1), input.1.max(1));
        let none = wgpu::TextureUsages::empty();
        #[cfg(feature = "compute")]
        let out_extra = if compute::supports_taa_compute(device, format) {
            wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::STORAGE_BINDING
        } else {
            wgpu::TextureUsages::COPY_SRC
        };
        #[cfg(not(feature = "compute"))]
        let out_extra = wgpu::TextureUsages::COPY_SRC;
        Self {
            width: size.0,
            height: size.1,
            format,
            input,
            out: Target::new(device, "relic-taa-out", size, format, out_extra),
            history: Target::new(
                device,
                "relic-taa-history",
                size,
                format,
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
        let color_bpp = super::stage::bytes_per_pixel(self.format);
        let output = 2 * color_bpp + self.backdrop.as_ref().map_or(0, |_| color_bpp);
        pixels((self.width, self.height)) * output
            + pixels(self.input) * Self::INPUT_BYTES_PER_PIXEL
    }
}

/// Lazy TAA stage: resolve pipeline, velocity prepass, targets, and accumulation state.
#[derive(Debug)]
pub(super) struct TaaStage {
    ubo: wgpu::Buffer,
    pipeline: Option<ResolvePipeline>,
    #[cfg(feature = "compute")]
    compute: Option<compute::TaaComputePipeline>,
    velocity: TaaVelocityPipeline,
    targets: Option<TaaTargets>,
    bind_group: Option<wgpu::BindGroup>,
    #[cfg(feature = "compute")]
    compute_bind_group: Option<wgpu::BindGroup>,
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
            #[cfg(feature = "compute")]
            compute: None,
            velocity: TaaVelocityPipeline::new(device),
            targets: None,
            bind_group: None,
            #[cfg(feature = "compute")]
            compute_bind_group: None,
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

    /// Velocity target written by the TAA velocity prepass (`Rg16Float`, UV motion), if stamped
    /// this frame.
    #[cfg(feature = "postfx-cinematic")]
    pub(super) fn velocity_view(&self) -> Option<&wgpu::TextureView> {
        self.stamped
            .then(|| self.targets.as_ref().map(|t| &t.velocity.view))
            .flatten()
    }

    /// Velocity and motion-depth targets of the TAA velocity prepass, plus whether moving objects
    /// were stamped this frame.
    #[cfg(feature = "postfx-extended")]
    pub(super) fn motion_views(&self) -> Option<(&wgpu::TextureView, &wgpu::TextureView, bool)> {
        let t = self.targets.as_ref()?;
        Some((&t.velocity.view, &t.motion_depth.view, self.stamped))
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
            self.bind_group = None;
            #[cfg(feature = "compute")]
            {
                self.compute_bind_group = None;
            }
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
            self.bind_group = None;
            self.present_bind_group = None;
        }
        #[cfg(feature = "compute")]
        let use_compute = compute::supports_taa_compute(cx.device, format);
        #[cfg(feature = "compute")]
        if use_compute {
            if self.compute.as_ref().is_none_or(|c| c.msaa != cx.msaa) {
                self.compute = Some(compute::TaaComputePipeline::new(cx.device, cx.msaa));
                self.compute_bind_group = None;
            }
        } else {
            self.compute_bind_group = None;
        }
        if cx.rebuild {
            self.bind_group = None;
            #[cfg(feature = "compute")]
            {
                self.compute_bind_group = None;
            }
            self.present_bind_group = None;
        }
        self.ensure_targets(
            cx.device,
            (cx.width, cx.height),
            cx.taa_output,
            cx.hdr_format,
        );
        #[cfg(feature = "compute")]
        if use_compute && let (Some(comp), Some(t)) = (&mut self.compute, &self.targets) {
            if t.upscaled() {
                comp.ensure_upscale(cx.device);
            }
            if self.compute_bind_group.is_none() {
                self.compute_bind_group = Some(comp.create_bind_group(cx, &self.ubo, color, t));
            }
            return t.out.view.clone();
        }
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
                t.format,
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
        belt: Option<&mut wgpu::util::StagingBelt>,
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
        let camera_reprojects = self.prev_camera.is_some_and(|prev| prev != camera);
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
        let (Some(pipe), Some(t)) = (&self.pipeline, &self.targets) else {
            return;
        };
        #[cfg(feature = "compute")]
        let has_resolve_bg = self.compute_bind_group.is_some() || self.bind_group.is_some();
        #[cfg(not(feature = "compute"))]
        let has_resolve_bg = self.bind_group.is_some();
        if !has_resolve_bg {
            return;
        }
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
            flags: [
                if reactive { 1.0 } else { 0.0 },
                if reactive_last { 1.0 } else { 0.0 },
                if change == TaaChange::None { 0.0 } else { 1.0 },
                if camera_reprojects { 1.0 } else { 0.0 },
            ],
        };
        crate::upload::write_buffer_maybe_belt(
            cx.queue,
            encoder,
            belt,
            &self.ubo,
            0,
            bytemuck::bytes_of(&uniforms),
        );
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
        #[cfg(feature = "compute")]
        let resolved_on_compute =
            if let (Some(comp), Some(comp_bg)) = (&self.compute, &self.compute_bind_group) {
                comp.encode(cx, encoder, comp_bg, t);
                true
            } else {
                false
            };
        #[cfg(not(feature = "compute"))]
        let resolved_on_compute = false;
        if !resolved_on_compute && let Some(bind_group) = &self.bind_group {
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
                cx.sub_timestamps("taa resolve", "taa:resolve"),
            );
        }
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
                cx.sub_timestamps("taa resolve", "taa:present"),
            );
        }
    }

    /// Frees the screen-sized targets and the history (the compiled pipelines stay warm).
    pub(super) fn release(&mut self) {
        self.targets = None;
        self.bind_group = None;
        #[cfg(feature = "compute")]
        {
            self.compute_bind_group = None;
        }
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
    use super::*;

    #[test]
    fn taa_uniforms_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<TaaUniforms>(), 160);
        assert_eq!(std::mem::size_of::<TaaUniforms>() % 16, 0);
    }
}
