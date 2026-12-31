//! Temporal Super-Resolution (`TSR`) GPU reconstruction stage ([`TsrStage`]).
//!
//! Owns the internal-resolution (`render_width × render_height`) dynamic velocity, motion-depth,
//! and reactive-mask targets together with the native-resolution (`out_width × out_height`)
//! ping-pong HDR history targets and reversible HDR `RCAS` sharpening target.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2};
use relic_core::Camera;

use super::stage::{StageCx, buffer_entry, sampler_bind, uniform_buffer, view_entry};
use super::taa::{TaaChange, TaaHistory, is_camera_cut, reprojection_matrix};
use super::taa_velocity::{TaaVelocityPipeline, VELOCITY_FORMAT};
use super::taa_watch::{SceneChange, SceneWatch, UpstreamConfig};
use super::{HDR_COLOR_FORMAT, PostProcessConfig};
use crate::context::DEPTH_FORMAT;

mod composer;
mod pipelines;

/// Integrated weight of the `max(1 - r², 0)²` sub-pixel accumulation kernel over the unit disk
/// (`π / 3` output pixels²).
const TSR_KERNEL_AREA: f32 = std::f32::consts::PI / 3.0;

/// Default motion feedback factor (`0.90` -> `0.10` current-frame motion blend weight).
const TSR_MOTION_WEIGHT: f32 = 0.10;

/// GPU uniform block for [`TsrStage`] (`192` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct TsrUniforms {
    reproject: [[f32; 4]; 4],
    /// `[render_w, render_h, 1 / render_w, 1 / render_h]`.
    render_size: [f32; 4],
    /// `[out_w, out_h, 1 / out_w, 1 / out_h]`.
    output_size: [f32; 4],
    /// `[jitter_px_x, jitter_px_y (+Y down), per_frame_weight, rest_cap_weight]`.
    jitter_kernel: [f32; 4],
    /// `[still_weight, motion_weight, bit0=stamped_curr | bit1=stamped_prev, reset_flag]`.
    temporal: [f32; 4],
    /// `[history_clamp_gamma, disocclusion_boost, rcas_sharpness, fade_present_share]`.
    tuning: [f32; 4],
    /// `[read_reactive, read_prev_reactive, active_motion_or_change, camera_reprojects]`.
    flags: [f32; 4],
    /// Conservative input-pixel bounding rect `[min_x, min_y, max_x, max_y]`.
    motion_rect: [f32; 4],
    /// `[is_upscaled, unvectored_deform, firefly_suppression, 0.0]`.
    extra: [f32; 4],
}

#[derive(Debug)]
struct TsrPipelines {
    msaa: bool,
    out_format: wgpu::TextureFormat,
    accum_bgl: wgpu::BindGroupLayout,
    accum_pipeline: wgpu::RenderPipeline,
    rcas_bgl: wgpu::BindGroupLayout,
    rcas_pipeline: wgpu::RenderPipeline,
}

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
                width: width.max(1),
                height: height.max(1),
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
struct TsrTargets {
    /// Native output resolution `(out_width, out_height)`.
    output: (u32, u32),
    /// Internal render resolution `(render_width, render_height)`.
    input: (u32, u32),
    /// Format of the final `rcas_output` texture (`Rgba16Float` or opt-in `Rg11b10Ufloat`).
    out_format: wgpu::TextureFormat,
    /// Two ping-pong `Rgba16Float` output-resolution history targets (`.rgb` = linear HDR
    /// radiance, `.a` = accumulated sample confidence weight).
    frames: [Target; 2],
    /// Dedicated output-resolution HDR target written by `fs_tsr_rcas` so sharpening never
    /// compounds inside `frames`. Allocated lazily when `RCAS` or a fade restart is active.
    rcas_output: Option<Target>,
    /// Output-resolution backdrop captured at the start of a fading content-edit restart.
    backdrop: Option<Target>,
    /// Internal-resolution `1× Rg16Float` velocity target for dynamic movers.
    velocity: Target,
    /// Ping-pong internal-resolution `Depth32Float` motion-depth targets (`[curr, prev]`).
    motion_depth: [Target; 2],
    /// Current- and previous-frame internal-resolution `R8Unorm` reactive masks.
    reactive: Target,
    reactive_prev: Target,
    /// `1×1` placeholder backdrop bound to `fs_tsr_rcas` until a fading restart actually occurs.
    dummy_backdrop: Target,
}

impl TsrTargets {
    /// Bytes per internal render pixel: `Rg16Float` velocity (`4`) + two `Depth32Float`
    /// motion-depth targets (`8`) + two `R8Unorm` reactive masks (`2`).
    const INPUT_BYTES_PER_PIXEL: u64 = 4 + 4 + 4 + 1 + 1;

    fn new(
        device: &wgpu::Device,
        input: (u32, u32),
        output: (u32, u32),
        out_format: wgpu::TextureFormat,
    ) -> Self {
        let input = (input.0.max(1), input.1.max(1));
        let output = (output.0.max(1), output.1.max(1));
        let none = wgpu::TextureUsages::empty();
        Self {
            output,
            input,
            out_format,
            frames: [
                Target::new(
                    device,
                    "relic-tsr-history-0",
                    output,
                    HDR_COLOR_FORMAT,
                    wgpu::TextureUsages::COPY_SRC,
                ),
                Target::new(
                    device,
                    "relic-tsr-history-1",
                    output,
                    HDR_COLOR_FORMAT,
                    wgpu::TextureUsages::COPY_SRC,
                ),
            ],
            rcas_output: None,
            backdrop: None,
            velocity: Target::new(device, "relic-tsr-velocity", input, VELOCITY_FORMAT, none),
            motion_depth: [
                Target::new(
                    device,
                    "relic-tsr-motion-depth-0",
                    input,
                    DEPTH_FORMAT,
                    none,
                ),
                Target::new(
                    device,
                    "relic-tsr-motion-depth-1",
                    input,
                    DEPTH_FORMAT,
                    none,
                ),
            ],
            reactive: Target::new(
                device,
                "relic-tsr-reactive",
                input,
                super::TAA_REACTIVE_MASK_FORMAT,
                wgpu::TextureUsages::COPY_SRC,
            ),
            reactive_prev: Target::new(
                device,
                "relic-tsr-reactive-prev",
                input,
                super::TAA_REACTIVE_MASK_FORMAT,
                wgpu::TextureUsages::COPY_DST,
            ),
            dummy_backdrop: Target::new(
                device,
                "relic-tsr-dummy-backdrop",
                (1, 1),
                HDR_COLOR_FORMAT,
                none,
            ),
        }
    }

    fn upscaled(&self) -> bool {
        self.input != self.output
    }

    fn bytes(&self) -> u64 {
        let pixels = |(w, h): (u32, u32)| u64::from(w) * u64::from(h);
        let hist_bpp = super::stage::bytes_per_pixel(HDR_COLOR_FORMAT);
        let out_bpp = super::stage::bytes_per_pixel(self.out_format);
        let out_total = 2 * hist_bpp
            + self.rcas_output.as_ref().map_or(0, |_| out_bpp)
            + self.backdrop.as_ref().map_or(0, |_| hist_bpp);
        pixels(self.output) * out_total + pixels(self.input) * Self::INPUT_BYTES_PER_PIXEL
    }
}

#[derive(Clone, Copy, Debug)]
struct TsrFramePlan {
    uniforms: TsrUniforms,
    run_accumulate: bool,
    capture_src: Option<usize>,
    src_hist_slot: usize,
    curr_md_slot: usize,
    resolve_dst: usize,
    run_rcas: bool,
}

/// Temporal Super-Resolution (`TSR`) reconstruction stage owned lazily by
/// [`super::EffectComposer`].
///
/// Combines render-resolution Halton(2, 3) sub-pixel projection jitter, `3×3` closest-depth
/// velocity dilation, `5`-tap bicubic Catmull-Rom native-resolution history reprojection,
/// thin-edge-expanded / disocclusion-tightened YCoCg variance clipping, reactive-mask blending,
/// and reversible HDR Lottes `RCAS` sharpening under [`wgpu::Features::empty()`].
#[derive(Debug)]
pub struct TsrStage {
    ubo: wgpu::Buffer,
    depth_sampler: wgpu::Sampler,
    pipelines: Option<TsrPipelines>,
    pub(super) velocity: TaaVelocityPipeline,
    targets: Option<TsrTargets>,
    accum_bind_groups: [[Option<(wgpu::TextureView, wgpu::BindGroup)>; 2]; 2],
    rcas_bind_groups: [Option<wgpu::BindGroup>; 2],
    avg_slot: usize,
    tail_slot: usize,
    last_used_rcas: bool,
    last_sharpness_bits: u32,
    motion_depth_slot: usize,
    active_motion_depth_slot: usize,
    plan: Option<TsrFramePlan>,
    pub(super) history: TaaHistory,
    phases: u32,
    pub(super) prev_camera: Option<Camera>,
    pub(super) objects_moved: bool,
    pub(super) content_changed: bool,
    upstream: Option<UpstreamConfig>,
    pub(super) external_change: bool,
    pub(super) stamped: bool,
    pub(super) active_stamped: bool,
    pub(super) stamped_last: bool,
    pub(super) motion_rect: [f32; 4],
    prev_motion_rect: [f32; 4],
    pub(super) reactive: bool,
    pub(super) builtin_reactive: bool,
    pub(super) reactive_last: bool,
    pub(super) watch: SceneWatch,
    pub(super) scene: SceneChange,
}

impl TsrStage {
    /// Creates a [`TsrStage`] with uniform buffer, non-filtering depth sampler, and dynamic
    /// velocity prepass pipeline. Screen-sized targets are allocated lazily on first frame.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            ubo: uniform_buffer::<TsrUniforms>(device, "relic-tsr-ub"),
            depth_sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("relic-tsr-depth-sampler"),
                ..Default::default()
            }),
            pipelines: None,
            velocity: TaaVelocityPipeline::new(device),
            targets: None,
            accum_bind_groups: [[None, None], [None, None]],
            rcas_bind_groups: [None, None],
            avg_slot: 0,
            tail_slot: 0,
            last_used_rcas: false,
            last_sharpness_bits: 0,
            motion_depth_slot: 0,
            active_motion_depth_slot: 0,
            plan: None,
            history: TaaHistory::default(),
            phases: 0,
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

    /// Returns `true` when TSR's internal- and output-resolution GPU targets are allocated.
    #[inline]
    #[must_use]
    pub fn has_attachments(&self) -> bool {
        self.targets.is_some()
    }

    /// Estimated GPU memory in bytes of all targets currently held by this stage (`0` while
    /// released or disabled).
    #[inline]
    #[must_use]
    pub fn estimated_gpu_bytes(&self) -> u64 {
        self.targets.as_ref().map_or(0, TsrTargets::bytes)
    }

    /// Active internal `(render_width, render_height)` in pixels, if allocated.
    #[inline]
    #[must_use]
    pub fn render_resolution(&self) -> Option<(u32, u32)> {
        self.targets.as_ref().map(|t| t.input)
    }

    /// Active native `(out_width, out_height)` in pixels, if allocated.
    #[inline]
    #[must_use]
    pub fn output_resolution(&self) -> Option<(u32, u32)> {
        self.targets.as_ref().map(|t| t.output)
    }

    /// Returns `true` while temporal accumulation has not yet converged across its jitter phases.
    #[inline]
    #[must_use]
    pub fn is_settling(&self) -> bool {
        !(self.has_attachments() && self.history.converged() && !self.external_change)
    }

    /// Resets temporal accumulation history so the next frame starts cleanly at jitter phase `0`.
    pub fn reset_history(&mut self) {
        self.history.reset();
        self.prev_camera = None;
        self.stamped_last = false;
        self.reactive_last = false;
        self.watch.reset();
    }

    /// Frees all screen-sized GPU targets and resets temporal history while keeping compiled
    /// pipelines warm.
    pub fn release(&mut self) {
        self.targets = None;
        self.accum_bind_groups = [[None, None], [None, None]];
        self.rcas_bind_groups = [None, None];
        self.avg_slot = 0;
        self.tail_slot = 0;
        self.last_used_rcas = false;
        self.last_sharpness_bits = 0;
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

    pub(super) fn bytes(&self) -> u64 {
        self.estimated_gpu_bytes()
    }

    #[cfg(feature = "postfx-cinematic")]
    pub(super) fn velocity_view(&self) -> Option<&wgpu::TextureView> {
        self.active_stamped
            .then(|| self.targets.as_ref().map(|t| &t.velocity.view))
            .flatten()
    }

    #[cfg(feature = "postfx-extended")]
    pub(super) fn motion_views(&self) -> Option<(&wgpu::TextureView, &wgpu::TextureView, bool)> {
        let t = self.targets.as_ref()?;
        let md = &t.motion_depth[self.active_motion_depth_slot & 1].view;
        Some((&t.velocity.view, md, self.active_stamped))
    }

    pub(super) fn check_continuity(&mut self, camera: &Camera, phases: u32) {
        let cut = self
            .prev_camera
            .is_none_or(|prev| is_camera_cut(&prev, camera));
        if cut || self.targets.is_none() || self.phases != phases {
            self.history.reset();
            self.prev_camera = None;
            self.stamped_last = false;
            self.reactive_last = false;
            self.phases = phases;
        }
    }

    pub(super) fn ensure_targets(
        &mut self,
        device: &wgpu::Device,
        input: (u32, u32),
        output: (u32, u32),
        out_format: wgpu::TextureFormat,
    ) {
        let input = (input.0.max(1), input.1.max(1));
        let output = (output.0.max(1), output.1.max(1));
        let fits = self
            .targets
            .as_ref()
            .is_some_and(|t| t.input == input && t.output == output && t.out_format == out_format);
        if !fits {
            self.targets = Some(TsrTargets::new(device, input, output, out_format));
            self.accum_bind_groups = [[None, None], [None, None]];
            self.rcas_bind_groups = [None, None];
            self.avg_slot = 0;
            self.tail_slot = 0;
            self.last_used_rcas = false;
            self.last_sharpness_bits = 0;
            self.motion_depth_slot = 0;
            self.active_motion_depth_slot = 0;
            self.stamped_last = false;
            self.reactive_last = false;
            self.plan = None;
            self.history.reset();
            self.prev_camera = None;
        }
    }

    pub(super) fn prepare(
        &mut self,
        cx: &StageCx<'_>,
        color: &wgpu::TextureView,
        post: &PostProcessConfig,
        area: f32,
    ) -> wgpu::TextureView {
        let input = (cx.width.max(1), cx.height.max(1));
        let output = (cx.taa_output.0.max(1), cx.taa_output.1.max(1));
        let out_format = cx.hdr_format;
        if self
            .pipelines
            .as_ref()
            .is_none_or(|p| p.msaa != cx.msaa || p.out_format != out_format)
        {
            self.pipelines = Some(Self::build_pipelines(cx.device, cx.msaa, out_format));
            self.accum_bind_groups = [[None, None], [None, None]];
            self.rcas_bind_groups = [None, None];
        }
        if cx.rebuild {
            self.accum_bind_groups = [[None, None], [None, None]];
            self.rcas_bind_groups = [None, None];
        }
        self.ensure_targets(cx.device, input, output, out_format);

        let cfg = &post.tsr;
        let phases = cfg.jitter_phases_for_area(area);
        let sharpness = cfg.sanitized_sharpness();
        let camera = cx.camera.with_jitter(Vec2::ZERO);
        self.check_continuity(&camera, phases);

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
        let blend = self.history.advance(phases, change);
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

        let want_rcas = sharpness > 0.0 || blend.present < 1.0;
        if blend.hold {
            if sharpness.to_bits() == self.last_sharpness_bits && want_rcas == self.last_used_rcas {
                self.plan = None;
                return self.current_output_view(color);
            }
            // Only `sharpness` changed at rest: re-run Pass 2 (`fs_tsr_rcas`) on the already
            // converged history slot without discarding accumulation!
            let held_slot = self.avg_slot & 1;
            if want_rcas {
                self.ensure_rcas_for(cx.device, held_slot, false);
            }
            self.last_used_rcas = want_rcas;
            self.last_sharpness_bits = sharpness.to_bits();
            if let Some(t) = &self.targets {
                let (ow, oh) = (t.output.0 as f32, t.output.1 as f32);
                self.plan = want_rcas.then_some(TsrFramePlan {
                    uniforms: TsrUniforms {
                        output_size: [ow, oh, 1.0 / ow, 1.0 / oh],
                        tuning: [
                            cfg.sanitized_history_clamp_gamma(),
                            cfg.sanitized_disocclusion_boost(),
                            sharpness,
                            1.0,
                        ],
                        ..TsrUniforms::zeroed()
                    },
                    run_accumulate: false,
                    capture_src: None,
                    src_hist_slot: held_slot,
                    curr_md_slot,
                    resolve_dst: held_slot,
                    run_rcas: true,
                });
            }
            return self.current_output_view(color);
        }

        let prev_tail = self.tail_slot & 1;
        let src_hist_slot = if blend.adopt || blend.capture {
            prev_tail
        } else {
            self.avg_slot & 1
        };
        let resolve_dst = 1 - src_hist_slot;
        self.avg_slot = resolve_dst;
        self.tail_slot = resolve_dst;
        self.last_used_rcas = want_rcas;
        self.last_sharpness_bits = sharpness.to_bits();

        if want_rcas || blend.capture {
            self.ensure_rcas_for(cx.device, resolve_dst, blend.capture || blend.present < 1.0);
        }

        let (Some(pipe), Some(t)) = (&self.pipelines, &self.targets) else {
            self.plan = None;
            return color.clone();
        };
        let prev_md_slot = 1 - curr_md_slot;
        let needs_bg = self.accum_bind_groups[src_hist_slot][curr_md_slot]
            .as_ref()
            .is_none_or(|(v, _)| v != color);
        if needs_bg {
            let bg = cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-tsr-accum-bg"),
                layout: &pipe.accum_bgl,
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
            self.accum_bind_groups[src_hist_slot][curr_md_slot] = Some((color.clone(), bg));
        }

        let (ow, oh) = (t.output.0 as f32, t.output.1 as f32);
        let motion_bits = u32::from(stamped) | (u32::from(prev_stamped) << 1);
        let changing = change != TaaChange::None;
        let firefly = if changing || self.scene.unvectored {
            1.0
        } else {
            0.0
        };
        let uniforms = TsrUniforms {
            reproject: reprojection_matrix(cx.camera.view_proj(), prev_view_proj, cx.camera.jitter)
                .to_cols_array_2d(),
            render_size: cx.viewport(),
            output_size: [ow, oh, 1.0 / ow, 1.0 / oh],
            jitter_kernel: tsr_jitter_kernel(cx, area, phases),
            temporal: [
                blend.weight,
                TSR_MOTION_WEIGHT,
                motion_bits as f32,
                if blend.reset { 1.0 } else { 0.0 },
            ],
            tuning: [
                cfg.sanitized_history_clamp_gamma(),
                cfg.sanitized_disocclusion_boost(),
                sharpness,
                blend.present,
            ],
            flags: [
                if any_reactive { 1.0 } else { 0.0 },
                if reactive_last { 1.0 } else { 0.0 },
                if changing { 1.0 } else { 0.0 },
                if camera_reprojects { 1.0 } else { 0.0 },
            ],
            motion_rect: union_rect,
            extra: [
                if t.upscaled() { 1.0 } else { 0.0 },
                if self.scene.unvectored { 1.0 } else { 0.0 },
                firefly,
                0.0,
            ],
        };
        self.plan = Some(TsrFramePlan {
            uniforms,
            run_accumulate: true,
            capture_src: blend.capture.then_some(prev_tail),
            src_hist_slot,
            curr_md_slot,
            resolve_dst,
            run_rcas: want_rcas,
        });
        self.current_output_view(color)
    }
}

fn tsr_jitter_kernel(cx: &StageCx<'_>, area: f32, phases: u32) -> [f32; 4] {
    let jitter = cx.camera.jitter;
    let per_frame = TSR_KERNEL_AREA * area.clamp(1e-4, 1.0);
    [
        0.5 * jitter.x * cx.width as f32,
        -0.5 * jitter.y * cx.height as f32,
        per_frame,
        per_frame * phases as f32,
    ]
}

pub(super) fn matrices_close(a: Mat4, b: Mat4) -> bool {
    a.abs_diff_eq(b, 1e-6)
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use rune_wgsl::ast::{Expr, Stmt};

    use super::*;

    #[test]
    fn tsr_uniforms_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<TsrUniforms>(), 192);
        assert_eq!(std::mem::size_of::<TsrUniforms>() % 16, 0);
    }

    #[test]
    fn tsr_shaders_never_read_depth_through_a_filtering_sampler() {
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

        for (label, source) in super::super::tsr_wgsl::tsr_wgsl_sources() {
            let validated = rune_wgsl::parse_and_validate_with_caps(
                &source,
                rune_wgsl::WgslCapabilities::empty(),
            )
            .unwrap_or_else(|e| panic!("[{label}] validate failed: {e}"));
            let ast = rune_wgsl::parser::parse_module(&source)
                .unwrap_or_else(|e| panic!("[{label}] parse failed: {e}"));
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
            if label.contains("accumulate") {
                assert!(depth_reads > 0, "{label}: expected depth gathers");
            }
        }
    }
}
