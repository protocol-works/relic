//! Physical depth-of-field ([`BokehConfig`]): a thin-lens circle of confusion drives a half-
//! resolution golden-angle gather that keeps blurred backgrounds from bleeding onto in-focus
//! foreground surfaces, then recombines with the sharp full-resolution image.

#[cfg(feature = "postfx-extended")]
use bytemuck::{Pod, Zeroable};

#[cfg(feature = "postfx-extended")]
use super::HDR_COLOR_FORMAT;
#[cfg(feature = "postfx-extended")]
use super::stage::{
    Attachment, StageCx, buffer_entry, depth_entry, fullscreen_pass, fullscreen_pipeline,
    fullscreen_shader, sampler_bind, sampler_entry, uniform_buffer, view_entry,
};
#[cfg(feature = "postfx-extended")]
use crate::context::uniform_entry;
#[cfg(feature = "postfx-extended")]
use crate::texture::sampled_texture_entry;

/// Sensor height in meters used to convert the thin-lens circle of confusion to pixels
/// (full-frame `24 mm`).
pub const BOKEH_SENSOR_HEIGHT_M: f32 = 0.024;

/// Depth-of-field bokeh settings for [`super::EffectComposer`], in photographic units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BokehConfig {
    /// Whether the depth-of-field passes execute each frame.
    pub enabled: bool,
    /// Distance from the camera to the plane of perfect focus, in world units (default `5.0`).
    /// The lens model treats one world unit as one meter.
    pub focus_distance: f32,
    /// Lens focal length in millimeters (default `50.0`).
    pub focal_length: f32,
    /// Aperture f-number; smaller values blur more (default `2.8`).
    pub aperture_fstop: f32,
    /// Largest blur radius as a fraction of the viewport height (default `0.015`). The radius
    /// never exceeds `32` pixels, which bounds the cost of the blur on tall viewports.
    pub max_blur: f32,
}

impl Default for BokehConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl BokehConfig {
    /// Enabled depth of field: a `50 mm` lens at `f/2.8` focused `5` world units away.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: true,
            focus_distance: 5.0,
            focal_length: 50.0,
            aperture_fstop: 2.8,
            max_blur: 0.015,
        }
    }

    /// Default settings with the pass disabled.
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self::new().with_enabled(false)
    }

    /// Enables or disables depth of field.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the focus plane distance in world units.
    #[inline]
    #[must_use]
    pub const fn with_focus_distance(mut self, focus_distance: f32) -> Self {
        self.focus_distance = focus_distance;
        self
    }

    /// Sets the lens focal length in millimeters.
    #[inline]
    #[must_use]
    pub const fn with_focal_length(mut self, focal_length: f32) -> Self {
        self.focal_length = focal_length;
        self
    }

    /// Sets the aperture f-number.
    #[inline]
    #[must_use]
    pub const fn with_aperture_fstop(mut self, aperture_fstop: f32) -> Self {
        self.aperture_fstop = aperture_fstop;
        self
    }

    /// Sets the largest blur radius as a fraction of the viewport height.
    #[inline]
    #[must_use]
    pub const fn with_max_blur(mut self, max_blur: f32) -> Self {
        self.max_blur = max_blur;
        self
    }

    /// Whether the pass would blur anything.
    pub(super) fn active(&self) -> bool {
        self.enabled && self.max_blur > 0.0 && self.focal_length > 0.0
    }

    /// Thin-lens circle-of-confusion radius in pixels for a surface `distance` world units from
    /// the camera on a viewport `viewport_height` pixels tall. Negative in front of the focus
    /// plane, positive behind it, and clamped to the [`Self::max_blur`] radius and its pixel cap.
    /// `distance` is in world units, read as meters.
    #[must_use]
    pub fn coc_radius_px(&self, distance: f32, viewport_height: f32) -> f32 {
        let max_px = self.max_blur_px(viewport_height);
        let distance = distance.max(1e-4);
        (self.coc_scale_px(viewport_height) * (distance - self.focus()) / distance)
            .clamp(-max_px, max_px)
    }

    fn focus(&self) -> f32 {
        // The focus plane must sit beyond the focal length for a real image to form.
        self.focus_distance.max(self.focal_m() * 1.01)
    }

    fn focal_m(&self) -> f32 {
        self.focal_length.max(1e-3) * 1e-3
    }

    /// Circle-of-confusion radius in pixels of a surface at infinity.
    fn coc_scale_px(&self, viewport_height: f32) -> f32 {
        let f = self.focal_m();
        let diameter_m = f * f / (self.aperture_fstop.max(0.1) * (self.focus() - f));
        0.5 * diameter_m / BOKEH_SENSOR_HEIGHT_M * viewport_height
    }

    fn max_blur_px(&self, viewport_height: f32) -> f32 {
        (self.max_blur.max(0.0) * viewport_height).min(MAX_BLUR_RADIUS_PX)
    }
}

/// Upper bound on the blur radius in full-resolution pixels (bounds the gather tap count).
const MAX_BLUR_RADIUS_PX: f32 = 32.0;

#[cfg(feature = "postfx-extended")]
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct BokehUniforms {
    inv_proj: [[f32; 4]; 4],
    /// `[width, height, 1.0 / width, 1.0 / height]` of the full-resolution scene.
    viewport: [f32; 4],
    /// `[focus_distance, coc_scale_px, max_blur_px, 0.0]`.
    params: [f32; 4],
}

#[cfg(feature = "postfx-extended")]
#[derive(Debug)]
struct BokehPipelines {
    msaa: bool,
    hdr_format: wgpu::TextureFormat,
    prefilter_bgl: wgpu::BindGroupLayout,
    prefilter: wgpu::RenderPipeline,
    gather_bgl: wgpu::BindGroupLayout,
    gather: wgpu::RenderPipeline,
    combine_bgl: wgpu::BindGroupLayout,
    combine: wgpu::RenderPipeline,
}

#[cfg(feature = "postfx-extended")]
#[derive(Debug)]
struct BokehTargets {
    /// Half-resolution color with the signed circle of confusion in `.a`.
    prefilter: Attachment,
    /// Half-resolution gathered bokeh with the spread foreground blur radius in `.a`.
    gather: Attachment,
    /// Full-resolution recombined output.
    out: Attachment,
}

#[cfg(feature = "postfx-extended")]
#[derive(Debug)]
struct BokehBindGroups {
    prefilter: wgpu::BindGroup,
    gather: wgpu::BindGroup,
    combine: wgpu::BindGroup,
}

/// Lazy depth-of-field stage.
#[cfg(feature = "postfx-extended")]
#[derive(Debug)]
pub(super) struct BokehStage {
    ubo: wgpu::Buffer,
    pipelines: Option<BokehPipelines>,
    targets: Option<BokehTargets>,
    bind_groups: Option<BokehBindGroups>,
}

#[cfg(feature = "postfx-extended")]
impl BokehStage {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        Self {
            ubo: uniform_buffer::<BokehUniforms>(device, "relic-bokeh-ub"),
            pipelines: None,
            targets: None,
            bind_groups: None,
        }
    }

    /// Whether the stage's GPU pipelines are already compiled for `(msaa, hdr_format)`.
    pub(super) fn has_pipelines_for(&self, msaa: bool, hdr_format: wgpu::TextureFormat) -> bool {
        self.pipelines
            .as_ref()
            .is_some_and(|p| p.msaa == msaa && p.hdr_format == hdr_format)
    }

    /// Pre-compiles the stage's GPU bokeh pipelines for `(msaa, hdr_format)`.
    pub(super) fn warm_pipelines(
        &mut self,
        device: &wgpu::Device,
        msaa: bool,
        hdr_format: wgpu::TextureFormat,
    ) {
        if !self.has_pipelines_for(msaa, hdr_format) {
            self.pipelines = Some(Self::build_pipelines(device, msaa, hdr_format));
            self.bind_groups = None;
        }
    }

    /// Allocates targets and bind groups, returning the stage's output color view.
    pub(super) fn prepare(
        &mut self,
        cx: &StageCx<'_>,
        color: &wgpu::TextureView,
    ) -> wgpu::TextureView {
        if self
            .pipelines
            .as_ref()
            .is_none_or(|p| p.msaa != cx.msaa || p.hdr_format != cx.hdr_format)
        {
            self.pipelines = Some(Self::build_pipelines(cx.device, cx.msaa, cx.hdr_format));
            self.bind_groups = None;
        }
        if cx.rebuild {
            self.bind_groups = None;
        }
        let targets = self.targets.get_or_insert_with(|| {
            let (hw, hh) = (cx.width.div_ceil(2), cx.height.div_ceil(2));
            BokehTargets {
                prefilter: Attachment::new(
                    cx.device,
                    "relic-bokeh-prefilter",
                    hw,
                    hh,
                    HDR_COLOR_FORMAT,
                ),
                gather: Attachment::new(cx.device, "relic-bokeh-gather", hw, hh, HDR_COLOR_FORMAT),
                out: Attachment::new(
                    cx.device,
                    "relic-bokeh-color",
                    cx.width,
                    cx.height,
                    cx.hdr_format,
                ),
            }
        });
        if self.bind_groups.is_none()
            && let Some(pipes) = &self.pipelines
        {
            let bind = |label, layout, entries: &[wgpu::BindGroupEntry<'_>]| {
                cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout,
                    entries,
                })
            };
            self.bind_groups = Some(BokehBindGroups {
                prefilter: bind(
                    "relic-bokeh-prefilter-bg",
                    &pipes.prefilter_bgl,
                    &[
                        buffer_entry(0, &self.ubo),
                        view_entry(1, cx.depth),
                        view_entry(2, color),
                    ],
                ),
                gather: bind(
                    "relic-bokeh-gather-bg",
                    &pipes.gather_bgl,
                    &[
                        buffer_entry(0, &self.ubo),
                        view_entry(2, &targets.prefilter.view),
                    ],
                ),
                combine: bind(
                    "relic-bokeh-combine-bg",
                    &pipes.combine_bgl,
                    &[
                        buffer_entry(0, &self.ubo),
                        view_entry(1, cx.depth),
                        view_entry(2, color),
                        view_entry(3, &targets.gather.view),
                        sampler_bind(4, cx.sampler),
                        view_entry(5, &targets.prefilter.view),
                    ],
                ),
            });
        }
        targets.out.view.clone()
    }

    /// Records the prefilter, gather, and recombine passes.
    pub(super) fn encode(
        &self,
        cx: &StageCx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
        cfg: &BokehConfig,
    ) {
        let (Some(pipes), Some(targets), Some(bgs)) =
            (&self.pipelines, &self.targets, &self.bind_groups)
        else {
            return;
        };
        let height = cx.height.max(1) as f32;
        let uniforms = BokehUniforms {
            inv_proj: cx.camera.proj_matrix().inverse().to_cols_array_2d(),
            viewport: cx.viewport(),
            params: [
                cfg.focus(),
                cfg.coc_scale_px(height),
                cfg.max_blur_px(height),
                0.0,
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
        fullscreen_pass(
            encoder,
            "relic-bokeh-prefilter-pass",
            &targets.prefilter.view,
            &pipes.prefilter,
            &bgs.prefilter,
            cx.sub_timestamps("depth of field", "dof:prefilter"),
        );
        fullscreen_pass(
            encoder,
            "relic-bokeh-gather-pass",
            &targets.gather.view,
            &pipes.gather,
            &bgs.gather,
            cx.sub_timestamps("depth of field", "dof:gather"),
        );
        fullscreen_pass(
            encoder,
            "relic-bokeh-combine-pass",
            &targets.out.view,
            &pipes.combine,
            &bgs.combine,
            cx.sub_timestamps("depth of field", "dof:combine"),
        );
    }

    /// Frees the screen-sized targets (compiled pipelines stay warm).
    pub(super) fn release(&mut self) {
        self.targets = None;
        self.bind_groups = None;
    }

    pub(super) fn has_attachments(&self) -> bool {
        self.targets.is_some()
    }

    pub(super) fn bytes(&self) -> u64 {
        self.targets.as_ref().map_or(0, |t| {
            t.prefilter.bytes() + t.gather.bytes() + t.out.bytes()
        })
    }

    fn build_pipelines(
        device: &wgpu::Device,
        msaa: bool,
        hdr_format: wgpu::TextureFormat,
    ) -> BokehPipelines {
        let frag = wgpu::ShaderStages::FRAGMENT;
        let depth_shader = |label, body: &str| {
            let depth_decl = if msaa {
                BOKEH_DEPTH_MSAA_WGSL
            } else {
                BOKEH_DEPTH_1X_WGSL
            };
            let source = format!("{depth_decl}\n{BOKEH_COMMON_WGSL}\n{body}");
            fullscreen_shader(device, label, None, &source)
        };
        let prefilter_shader = depth_shader("relic-bokeh-prefilter-shader", BOKEH_PREFILTER_WGSL);
        let combine_shader = depth_shader("relic-bokeh-combine-shader", BOKEH_COMBINE_WGSL);
        let gather_shader = fullscreen_shader(
            device,
            "relic-bokeh-gather-shader",
            None,
            &format!("{BOKEH_COMMON_WGSL}\n{BOKEH_GATHER_WGSL}"),
        );

        let prefilter_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-bokeh-prefilter-bgl"),
            entries: &[
                uniform_entry(0, frag),
                depth_entry(1, msaa),
                sampled_texture_entry(2),
            ],
        });
        let gather_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-bokeh-gather-bgl"),
            entries: &[uniform_entry(0, frag), sampled_texture_entry(2)],
        });
        let combine_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-bokeh-combine-bgl"),
            entries: &[
                uniform_entry(0, frag),
                depth_entry(1, msaa),
                sampled_texture_entry(2),
                sampled_texture_entry(3),
                sampler_entry(4),
                sampled_texture_entry(5),
            ],
        });
        let pipeline = |label, bgl, shader, entry, format| {
            fullscreen_pipeline(device, label, bgl, shader, entry, format)
        };
        BokehPipelines {
            msaa,
            hdr_format,
            prefilter: pipeline(
                "relic-bokeh-prefilter-pipeline",
                &prefilter_bgl,
                &prefilter_shader,
                "fs_bokeh_prefilter",
                HDR_COLOR_FORMAT,
            ),
            gather: pipeline(
                "relic-bokeh-gather-pipeline",
                &gather_bgl,
                &gather_shader,
                "fs_bokeh_gather",
                HDR_COLOR_FORMAT,
            ),
            combine: pipeline(
                "relic-bokeh-combine-pipeline",
                &combine_bgl,
                &combine_shader,
                "fs_bokeh_combine",
                hdr_format,
            ),
            prefilter_bgl,
            gather_bgl,
            combine_bgl,
        }
    }
}

#[cfg(feature = "postfx-extended")]
const BOKEH_DEPTH_1X_WGSL: &str = r#"
@group(0) @binding(1) var depth_tex: texture_depth_2d;

fn load_depth(px: vec2<i32>) -> f32 {
    return textureLoad(depth_tex, px, 0);
}
"#;

/// With MSAA the resolved color of an edge pixel mixes two surfaces: the closest sample decides
/// which one it belongs to, so a sharp silhouette is never treated as blurred background.
#[cfg(feature = "postfx-extended")]
const BOKEH_DEPTH_MSAA_WGSL: &str = r#"
@group(0) @binding(1) var depth_tex: texture_depth_multisampled_2d;

fn load_depth(px: vec2<i32>) -> f32 {
    var closest = 1.0;
    let samples = i32(textureNumSamples(depth_tex));
    for (var i: i32 = 0; i < samples; i = i + 1) {
        closest = min(closest, textureLoad(depth_tex, px, i));
    }
    return closest;
}
"#;

#[cfg(feature = "postfx-extended")]
const BOKEH_COMMON_WGSL: &str = r#"
struct BokehUniforms {
    inv_proj: mat4x4<f32>,
    viewport: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: BokehUniforms;

fn clamp_px(px: vec2<i32>) -> vec2<i32> {
    let max_px = max(vec2<i32>(u.viewport.xy) - vec2<i32>(1), vec2<i32>(0));
    return clamp(px, vec2<i32>(0), max_px);
}

// Signed thin-lens circle-of-confusion radius in full-resolution pixels (negative = foreground).
fn coc_from_depth(depth: f32) -> f32 {
    let d = min(depth, 0.99999);
    let vz = (u.inv_proj[2].z * d + u.inv_proj[3].z) / (u.inv_proj[2].w * d + u.inv_proj[3].w);
    let dist = max(-vz, 1e-4);
    return clamp(u.params.y * (dist - u.params.x) / dist, -u.params.z, u.params.z);
}
"#;

#[cfg(feature = "postfx-extended")]
const BOKEH_PREFILTER_WGSL: &str = r#"
@group(0) @binding(2) var color_tex: texture_2d<f32>;

@fragment
fn fs_bokeh_prefilter(in: FsOut) -> @location(0) vec4<f32> {
    let base = vec2<i32>(in.position.xy) * 2;
    var sum = vec3<f32>(0.0);
    var sum_w = 0.0;
    var nearest_depth = 2.0;
    for (var i: i32 = 0; i < 4; i = i + 1) {
        let px = clamp_px(base + vec2<i32>(i & 1, i >> 1));
        let c = max(textureLoad(color_tex, px, 0).rgb, vec3<f32>(0.0));
        // Karis luma weight keeps a single blazing texel from dominating the bokeh disc.
        let w = 1.0 / (1.0 + dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)));
        sum += c * w;
        sum_w += w;
        nearest_depth = min(nearest_depth, load_depth(px));
    }
    // The closest surface owns the texel so foreground silhouettes keep their own blur radius.
    return vec4<f32>(sum / max(sum_w, 1e-5), coc_from_depth(nearest_depth));
}
"#;

#[cfg(feature = "postfx-extended")]
const BOKEH_GATHER_WGSL: &str = r#"
@group(0) @binding(2) var src_tex: texture_2d<f32>;

const GOLDEN_ANGLE: f32 = 2.39996323;
const RAD_SCALE: f32 = 0.75;
const MAX_TAPS: i32 = 192;

@fragment
fn fs_bokeh_gather(in: FsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(src_tex));
    let center_px = vec2<i32>(in.position.xy);
    let center = textureLoad(src_tex, center_px, 0);
    // Radii below are in half-resolution texels.
    let center_coc = center.a * 0.5;
    let center_size = abs(center_coc);
    let max_radius = u.params.z * 0.5;

    var color = center.rgb;
    // Foreground blur radius, spread outward so near objects defocus over what is behind them.
    var spread = max(-center_coc, 0.0);
    var total = 1.0;
    var radius = RAD_SCALE;
    var angle = 0.0;
    for (var i: i32 = 0; i < MAX_TAPS; i = i + 1) {
        if radius >= max_radius {
            break;
        }
        // Point taps: filtering would blend a sharp texel's color and radius into its neighbor.
        let offset = vec2<i32>(round(vec2<f32>(cos(angle), sin(angle)) * radius));
        let tap_px = clamp(center_px + offset, vec2<i32>(0), dims - vec2<i32>(1));
        let tap = textureLoad(src_tex, tap_px, 0);
        let tap_coc = tap.a * 0.5;
        var tap_size = abs(tap_coc);
        if tap_coc > center_coc {
            // A tap behind the center may not smear onto a sharper surface in front of it.
            tap_size = min(tap_size, center_size * 2.0);
        }
        let m = smoothstep(radius - 0.5, radius + 0.5, tap_size);
        color += mix(color / total, tap.rgb, m);
        spread += mix(spread / total, max(-tap_coc, 0.0), m);
        total += 1.0;
        radius += RAD_SCALE / radius;
        angle += GOLDEN_ANGLE;
    }
    // `.a` returns the spread foreground blur radius in full-resolution pixels.
    return vec4<f32>(color / total, spread / total * 2.0);
}
"#;

#[cfg(feature = "postfx-extended")]
const BOKEH_COMBINE_WGSL: &str = r#"
@group(0) @binding(2) var color_tex: texture_2d<f32>;
@group(0) @binding(3) var bokeh_tex: texture_2d<f32>;
@group(0) @binding(4) var lin_sampler: sampler;
@group(0) @binding(5) var prefilter_tex: texture_2d<f32>;

// Bilinear upsample of the half-resolution bokeh that only trusts texels whose own circle of
// confusion matches this pixel's, so a sharp surface never leaks into the blur beside it.
fn bokeh_color(uv: vec2<f32>, coc: f32) -> vec3<f32> {
    let dims = vec2<i32>(textureDimensions(bokeh_tex));
    let pos = uv * vec2<f32>(dims) - vec2<f32>(0.5);
    let base = vec2<i32>(floor(pos));
    let f = fract(pos);
    let tolerance = max(abs(coc), 1.0);
    var sum = vec3<f32>(0.0);
    var sum_w = 0.0;
    for (var i: i32 = 0; i < 4; i = i + 1) {
        let o = vec2<i32>(i & 1, i >> 1);
        let px = clamp(base + o, vec2<i32>(0), dims - vec2<i32>(1));
        let bilinear = mix(1.0 - f.x, f.x, f32(o.x)) * mix(1.0 - f.y, f.y, f32(o.y));
        let texel_coc = textureLoad(prefilter_tex, px, 0).a;
        let similar = clamp(1.0 - abs(texel_coc - coc) / tolerance, 0.0, 1.0);
        let w = bilinear * (similar + 1e-3);
        sum += textureLoad(bokeh_tex, px, 0).rgb * w;
        sum_w += w;
    }
    return sum / max(sum_w, 1e-6);
}

@fragment
fn fs_bokeh_combine(in: FsOut) -> @location(0) vec4<f32> {
    let px = clamp_px(vec2<i32>(in.position.xy));
    let sharp = textureLoad(color_tex, px, 0);
    let coc = coc_from_depth(load_depth(px));
    // The gathered foreground radius lets near blur spread over in-focus pixels, while an
    // in-focus surface in front of a blurred background keeps its own (zero) radius.
    let near_spread = textureSampleLevel(bokeh_tex, lin_sampler, in.uv, 0.0).a;
    let amount = smoothstep(0.5, 2.0, max(abs(coc), near_spread));
    let blurred = bokeh_color(in.uv, coc);
    return vec4<f32>(mix(max(sharp.rgb, vec3<f32>(0.0)), blurred, amount), sharp.a);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "postfx-extended")]
    #[test]
    fn bokeh_uniforms_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<BokehUniforms>(), 96);
        assert_eq!(std::mem::size_of::<BokehUniforms>() % 16, 0);
    }

    #[test]
    fn circle_of_confusion_is_zero_at_focus_and_signed_around_it() {
        let cfg = BokehConfig::new()
            .with_focus_distance(4.0)
            .with_max_blur(0.05);
        let h = 1080.0;
        assert!(cfg.coc_radius_px(4.0, h).abs() < 1e-4);
        assert!(cfg.coc_radius_px(1.0, h) < 0.0, "foreground is negative");
        assert!(cfg.coc_radius_px(50.0, h) > 0.0, "background is positive");
        assert!(cfg.coc_radius_px(50.0, h) > cfg.coc_radius_px(6.0, h));
    }

    #[test]
    fn wider_aperture_and_longer_lens_blur_more_and_max_blur_clamps() {
        let h = 1080.0;
        let base = BokehConfig::new().with_max_blur(1.0);
        let wide = base.with_aperture_fstop(1.4);
        let long = base.with_focal_length(85.0);
        assert!(wide.coc_radius_px(100.0, h) > base.coc_radius_px(100.0, h));
        assert!(long.coc_radius_px(100.0, h) > base.coc_radius_px(100.0, h));

        let clamped = BokehConfig::new()
            .with_aperture_fstop(0.5)
            .with_max_blur(0.005);
        assert!((clamped.coc_radius_px(1000.0, h) - 0.005 * h).abs() < 1e-3);
        assert!((clamped.coc_radius_px(0.01, h) + 0.005 * h).abs() < 1e-3);
    }

    #[test]
    fn disabled_or_zero_blur_bokeh_is_inactive() {
        assert!(BokehConfig::new().active());
        assert!(!BokehConfig::disabled().active());
        assert!(!BokehConfig::new().with_max_blur(0.0).active());
    }
}
