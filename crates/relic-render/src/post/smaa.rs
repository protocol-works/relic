//! SMAA 1× morphological anti-aliasing ([`SmaaConfig`]) in three passes: perceptual-luma edge
//! detection with local contrast adaptation, analytic coverage weights for each edge line
//! (L, Z, and U patterns found by an exact per-pixel search), and a neighborhood blend.
//!
//! Coverage is integrated analytically, so the stage needs no precomputed area or search lookup
//! textures. Diagonal and corner pattern refinement is not implemented.

#[cfg(feature = "postfx-extended")]
use std::collections::HashMap;

#[cfg(feature = "postfx-extended")]
use bytemuck::{Pod, Zeroable};

#[cfg(feature = "postfx-extended")]
use super::stage::{
    Attachment, buffer_entry, fullscreen_pass, fullscreen_pipeline, fullscreen_shader,
    sampler_bind, sampler_entry, uniform_buffer, view_entry,
};
#[cfg(feature = "postfx-extended")]
use crate::context::uniform_entry;
#[cfg(feature = "postfx-extended")]
use crate::texture::sampled_texture_entry;
#[cfg(feature = "postfx-extended")]
use crate::timing::{PassTimer, sub_pass_writes};

/// Upper bound on [`SmaaConfig::max_search_steps`].
pub const MAX_SMAA_SEARCH_STEPS: u32 = 32;

#[cfg(feature = "postfx-extended")]
const EDGES_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg8Unorm;
#[cfg(feature = "postfx-extended")]
const WEIGHTS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// SMAA 1× settings for [`super::EffectComposer`]. While enabled, SMAA replaces FXAA.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SmaaConfig {
    /// Whether the three SMAA passes execute each frame.
    pub enabled: bool,
    /// Perceptual-luma contrast that counts as an edge, in `0.0..=0.5` (default `0.1`).
    pub threshold: f32,
    /// Longest edge line searched in each direction, in pixels, clamped to
    /// `1..=`[`MAX_SMAA_SEARCH_STEPS`] (default `16`).
    pub max_search_steps: u32,
}

impl Default for SmaaConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl SmaaConfig {
    /// Enabled SMAA with the reference "high" preset (`threshold = 0.1`, `16` search steps).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: true,
            threshold: 0.1,
            max_search_steps: 16,
        }
    }

    /// Default settings with the pass disabled.
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self::new().with_enabled(false)
    }

    /// Enables or disables SMAA.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the edge-detection luma contrast threshold.
    #[inline]
    #[must_use]
    pub const fn with_threshold(mut self, threshold: f32) -> Self {
        self.threshold = threshold;
        self
    }

    /// Sets the longest edge line searched in each direction, in pixels.
    #[inline]
    #[must_use]
    pub const fn with_max_search_steps(mut self, max_search_steps: u32) -> Self {
        self.max_search_steps = max_search_steps;
        self
    }
}

#[cfg(feature = "postfx-extended")]
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct SmaaUniforms {
    /// `[threshold, max_search_steps, width, height]`.
    params: [f32; 4],
}

#[cfg(feature = "postfx-extended")]
#[derive(Debug)]
struct SmaaTargets {
    edges: Attachment,
    weights: Attachment,
    edges_bg: wgpu::BindGroup,
    weights_bg: wgpu::BindGroup,
    blend_bg: wgpu::BindGroup,
}

/// Lazy SMAA stage reading the tone-mapped LDR intermediate (perceptual luma in `.a`).
#[cfg(feature = "postfx-extended")]
#[derive(Debug)]
pub(super) struct SmaaStage {
    ubo: wgpu::Buffer,
    luma_bgl: wgpu::BindGroupLayout,
    blend_bgl: wgpu::BindGroupLayout,
    edges_pipeline: wgpu::RenderPipeline,
    weights_pipeline: wgpu::RenderPipeline,
    blend_shader: wgpu::ShaderModule,
    blend_pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    targets: Option<SmaaTargets>,
}

#[cfg(feature = "postfx-extended")]
impl SmaaStage {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let frag = wgpu::ShaderStages::FRAGMENT;
        // Edge detection and weight calculation each read one texture with `textureLoad`.
        let luma_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-smaa-load-bgl"),
            entries: &[uniform_entry(0, frag), sampled_texture_entry(1)],
        });
        let blend_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-smaa-blend-bgl"),
            entries: &[
                uniform_entry(0, frag),
                sampled_texture_entry(1),
                sampled_texture_entry(2),
                sampler_entry(3),
            ],
        });
        let shader = |label, body: &str| {
            fullscreen_shader(device, label, None, &format!("{SMAA_COMMON_WGSL}\n{body}"))
        };
        let edges_shader = shader("relic-smaa-edges-shader", SMAA_EDGES_WGSL);
        let weights_shader = shader("relic-smaa-weights-shader", SMAA_WEIGHTS_WGSL);
        let blend_shader = shader("relic-smaa-blend-shader", SMAA_BLEND_WGSL);
        Self {
            ubo: uniform_buffer::<SmaaUniforms>(device, "relic-smaa-ub"),
            edges_pipeline: fullscreen_pipeline(
                device,
                "relic-smaa-edges-pipeline",
                &luma_bgl,
                &edges_shader,
                "fs_smaa_edges",
                EDGES_FORMAT,
            ),
            weights_pipeline: fullscreen_pipeline(
                device,
                "relic-smaa-weights-pipeline",
                &luma_bgl,
                &weights_shader,
                "fs_smaa_weights",
                WEIGHTS_FORMAT,
            ),
            luma_bgl,
            blend_bgl,
            blend_shader,
            blend_pipelines: HashMap::new(),
            targets: None,
        }
    }

    /// Allocates the edge and weight targets for the `width × height` LDR intermediate `ldr`.
    /// `rebuild` drops bind groups that reference a replaced `ldr` view.
    pub(super) fn prepare(
        &mut self,
        device: &wgpu::Device,
        sampler: &wgpu::Sampler,
        ldr: &wgpu::TextureView,
        width: u32,
        height: u32,
        dst_format: wgpu::TextureFormat,
        rebuild: bool,
    ) {
        if rebuild {
            self.targets = None;
        }
        if !self.blend_pipelines.contains_key(&dst_format) {
            let pipeline = fullscreen_pipeline(
                device,
                "relic-smaa-blend-pipeline",
                &self.blend_bgl,
                &self.blend_shader,
                "fs_smaa_blend",
                dst_format,
            );
            self.blend_pipelines.insert(dst_format, pipeline);
        }
        if self.targets.is_some() {
            return;
        }
        let edges = Attachment::new(device, "relic-smaa-edges", width, height, EDGES_FORMAT);
        let weights = Attachment::new(device, "relic-smaa-weights", width, height, WEIGHTS_FORMAT);
        let load_bg = |label, view: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &self.luma_bgl,
                entries: &[buffer_entry(0, &self.ubo), view_entry(1, view)],
            })
        };
        let edges_bg = load_bg("relic-smaa-edges-bg", ldr);
        let weights_bg = load_bg("relic-smaa-weights-bg", &edges.view);
        let blend_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-smaa-blend-bg"),
            layout: &self.blend_bgl,
            entries: &[
                buffer_entry(0, &self.ubo),
                view_entry(1, ldr),
                view_entry(2, &weights.view),
                sampler_bind(3, sampler),
            ],
        });
        self.targets = Some(SmaaTargets {
            edges,
            weights,
            edges_bg,
            weights_bg,
            blend_bg,
        });
    }

    /// Records the edge, weight, and blend passes, resolving into `dst_view`.
    pub(super) fn encode(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
        cfg: &SmaaConfig,
        dst_view: &wgpu::TextureView,
        dst_format: wgpu::TextureFormat,
        timer: Option<&PassTimer>,
    ) {
        let (Some(targets), Some(blend_pipeline)) =
            (&self.targets, self.blend_pipelines.get(&dst_format))
        else {
            return;
        };
        let uniforms = SmaaUniforms {
            params: [
                cfg.threshold.clamp(0.0, 0.5),
                cfg.max_search_steps.clamp(1, MAX_SMAA_SEARCH_STEPS) as f32,
                targets.edges.width as f32,
                targets.edges.height as f32,
            ],
        };
        crate::upload::write_buffer_maybe_belt(
            queue,
            encoder,
            belt,
            &self.ubo,
            0,
            bytemuck::bytes_of(&uniforms),
        );
        fullscreen_pass(
            encoder,
            "relic-smaa-edges-pass",
            &targets.edges.view,
            &self.edges_pipeline,
            &targets.edges_bg,
            sub_pass_writes(timer, "smaa", "smaa:edges"),
        );
        fullscreen_pass(
            encoder,
            "relic-smaa-weights-pass",
            &targets.weights.view,
            &self.weights_pipeline,
            &targets.weights_bg,
            sub_pass_writes(timer, "smaa", "smaa:weights"),
        );
        fullscreen_pass(
            encoder,
            "relic-smaa-blend-pass",
            dst_view,
            blend_pipeline,
            &targets.blend_bg,
            sub_pass_writes(timer, "smaa", "smaa:blend"),
        );
    }

    /// Frees the screen-sized edge and weight targets (compiled pipelines stay warm).
    pub(super) fn release(&mut self) {
        self.targets = None;
    }

    pub(super) fn has_attachments(&self) -> bool {
        self.targets.is_some()
    }

    pub(super) fn bytes(&self) -> u64 {
        self.targets
            .as_ref()
            .map_or(0, |t| t.edges.bytes() + t.weights.bytes())
    }
}

#[cfg(feature = "postfx-extended")]
const SMAA_COMMON_WGSL: &str = r#"
struct SmaaUniforms {
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SmaaUniforms;

fn in_bounds(px: vec2<i32>) -> bool {
    let dims = vec2<i32>(u.params.zw);
    return px.x >= 0 && px.y >= 0 && px.x < dims.x && px.y < dims.y;
}
"#;

#[cfg(feature = "postfx-extended")]
const SMAA_EDGES_WGSL: &str = r#"
@group(0) @binding(1) var ldr_tex: texture_2d<f32>;

// Perceptual luma written to `.a` by the tone-mapping composite.
fn luma(px: vec2<i32>) -> f32 {
    let max_px = max(vec2<i32>(u.params.zw) - vec2<i32>(1), vec2<i32>(0));
    return textureLoad(ldr_tex, clamp(px, vec2<i32>(0), max_px), 0).a;
}

// `.r` marks an edge on the pixel's left boundary, `.g` on its top boundary.
@fragment
fn fs_smaa_edges(in: FsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.position.xy);
    let threshold = u.params.x;
    let l = luma(px);
    let l_left = luma(px + vec2<i32>(-1, 0));
    let l_top = luma(px + vec2<i32>(0, -1));
    let delta = abs(vec2<f32>(l) - vec2<f32>(l_left, l_top));
    var edges = step(vec2<f32>(threshold), delta);
    if edges.x + edges.y == 0.0 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    // Local contrast adaptation: drop an edge dwarfed by a much stronger neighboring one.
    let l_right = luma(px + vec2<i32>(1, 0));
    let l_bottom = luma(px + vec2<i32>(0, 1));
    let l_left2 = luma(px + vec2<i32>(-2, 0));
    let l_top2 = luma(px + vec2<i32>(0, -2));
    var max_delta = max(delta.x, delta.y);
    max_delta = max(max_delta, max(abs(l - l_right), abs(l - l_bottom)));
    max_delta = max(max_delta, max(abs(l_left - l_left2), abs(l_top - l_top2)));
    edges = edges * step(vec2<f32>(max_delta), 2.0 * delta);
    return vec4<f32>(edges, 0.0, 1.0);
}
"#;

#[cfg(feature = "postfx-extended")]
const SMAA_WEIGHTS_WGSL: &str = r#"
@group(0) @binding(1) var edges_tex: texture_2d<f32>;

fn edges_at(px: vec2<i32>) -> vec2<f32> {
    if !in_bounds(px) {
        return vec2<f32>(0.0);
    }
    return textureLoad(edges_tex, px, 0).rg;
}

// Whether `px` carries the edge line being followed (top boundary for a horizontal line,
// left boundary for a vertical one).
fn on_line(px: vec2<i32>, vertical: bool) -> bool {
    let e = edges_at(px);
    return select(e.g, e.r, vertical) > 0.5;
}

// Whether a perpendicular edge crosses the line at the leading boundary of `px`.
fn crossing(px: vec2<i32>, vertical: bool) -> bool {
    let e = edges_at(px);
    return select(e.r, e.g, vertical) > 0.5;
}

// Height of the re-vectorized line at one end: a crossing edge on the far side of the line
// (`across`) lifts it by half a pixel, one on the near side lowers it, both or neither pin it.
fn end_height(near: bool, far: bool) -> f32 {
    return select(0.0, 0.5, far) - select(0.0, 0.5, near);
}

// Signed area between the edge line and the segment `(xa, ya) -> (xb, yb)` inside the pixel
// column `[x0, x0 + 1]`: `.x` above the line (far side), `.y` below it (near side).
fn segment_area(xa: f32, ya: f32, xb: f32, yb: f32, x0: f32) -> vec2<f32> {
    let l = max(x0, xa);
    let r = min(x0 + 1.0, xb);
    if r <= l {
        return vec2<f32>(0.0);
    }
    let k = (yb - ya) / (xb - xa);
    let y1 = ya + k * (l - xa);
    let y2 = ya + k * (r - xa);
    let len = r - l;
    if y1 * y2 >= 0.0 {
        let a = 0.5 * (y1 + y2) * len;
        return vec2<f32>(max(a, 0.0), max(-a, 0.0));
    }
    let t = abs(y1) / (abs(y1) + abs(y2));
    let a1 = 0.5 * abs(y1) * t * len;
    let a2 = 0.5 * abs(y2) * (1.0 - t) * len;
    return select(vec2<f32>(a2, a1), vec2<f32>(a1, a2), y1 > 0.0);
}

// Coverage weights for the edge line through `px`: `.x` blends this pixel toward its neighbor
// across the edge, `.y` blends that neighbor toward this pixel.
fn line_weights(px: vec2<i32>, along: vec2<i32>, across: vec2<i32>, vertical: bool) -> vec2<f32> {
    let max_steps = i32(clamp(u.params.y, 1.0, 32.0));

    var d_start = max_steps;
    var y_start = 0.0;
    for (var i: i32 = 0; i < max_steps; i = i + 1) {
        let q = px - along * i;
        let near = crossing(q, vertical);
        let far = crossing(q + across, vertical);
        if near || far {
            d_start = i;
            y_start = end_height(near, far);
            break;
        }
        if !on_line(q - along, vertical) {
            d_start = i;
            break;
        }
    }

    var d_end = max_steps;
    var y_end = 0.0;
    for (var i: i32 = 0; i < max_steps; i = i + 1) {
        let q = px + along * (i + 1);
        let near = crossing(q, vertical);
        let far = crossing(q + across, vertical);
        if near || far {
            d_end = i;
            y_end = end_height(near, far);
            break;
        }
        if !on_line(q, vertical) {
            d_end = i;
            break;
        }
    }

    if y_start == 0.0 && y_end == 0.0 {
        return vec2<f32>(0.0);
    }
    let len = f32(d_start + d_end + 1);
    let x0 = f32(d_start);
    var area = vec2<f32>(0.0);
    if y_start * y_end < 0.0 {
        // Z pattern: one straight line between the two opposite ends.
        area = segment_area(0.0, y_start, len, y_end, x0);
    } else {
        // L and U patterns: each raised end falls to the line at the midpoint.
        let mid = len * 0.5;
        if y_start != 0.0 {
            area += segment_area(0.0, y_start, mid, 0.0, x0);
        }
        if y_end != 0.0 {
            area += segment_area(mid, 0.0, len, y_end, x0);
        }
    }
    return vec2<f32>(area.y, area.x);
}

// `.r`: this pixel toward the one above; `.g`: the one above toward this pixel;
// `.b`: this pixel toward the one on its left; `.a`: the one on its left toward this pixel.
@fragment
fn fs_smaa_weights(in: FsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.position.xy);
    let e = edges_at(px);
    var out = vec4<f32>(0.0);
    if e.g > 0.5 {
        let w = line_weights(px, vec2<i32>(1, 0), vec2<i32>(0, -1), false);
        out.r = w.x;
        out.g = w.y;
    }
    if e.r > 0.5 {
        let w = line_weights(px, vec2<i32>(0, 1), vec2<i32>(-1, 0), true);
        out.b = w.x;
        out.a = w.y;
    }
    return out;
}
"#;

#[cfg(feature = "postfx-extended")]
const SMAA_BLEND_WGSL: &str = r#"
@group(0) @binding(1) var ldr_tex: texture_2d<f32>;
@group(0) @binding(2) var weights_tex: texture_2d<f32>;
@group(0) @binding(3) var lin_sampler: sampler;

fn weights_at(px: vec2<i32>) -> vec4<f32> {
    if !in_bounds(px) {
        return vec4<f32>(0.0);
    }
    return textureLoad(weights_tex, px, 0);
}

@fragment
fn fs_smaa_blend(in: FsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.position.xy);
    let texel = 1.0 / u.params.zw;
    let own = weights_at(px);
    let w_top = own.r;
    let w_left = own.b;
    let w_bottom = weights_at(px + vec2<i32>(0, 1)).g;
    let w_right = weights_at(px + vec2<i32>(1, 0)).a;

    let horizontal = max(w_left, w_right);
    let vertical = max(w_top, w_bottom);
    // A bilinear tap offset by the weight blends the pixel with its neighbor in one fetch.
    var offset_a = vec2<f32>(0.0, -w_top);
    var offset_b = vec2<f32>(0.0, w_bottom);
    var weight_a = w_top;
    var weight_b = w_bottom;
    if horizontal > vertical {
        offset_a = vec2<f32>(-w_left, 0.0);
        offset_b = vec2<f32>(w_right, 0.0);
        weight_a = w_left;
        weight_b = w_right;
    }
    let sum = weight_a + weight_b;
    let center = textureSampleLevel(ldr_tex, lin_sampler, in.uv, 0.0).rgb;
    let tap_a = textureSampleLevel(ldr_tex, lin_sampler, in.uv + offset_a * texel, 0.0).rgb;
    let tap_b = textureSampleLevel(ldr_tex, lin_sampler, in.uv + offset_b * texel, 0.0).rgb;
    if sum < 1e-5 {
        return vec4<f32>(center, 1.0);
    }
    return vec4<f32>((tap_a * weight_a + tap_b * weight_b) / sum, 1.0);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "postfx-extended")]
    #[test]
    fn smaa_uniforms_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<SmaaUniforms>(), 16);
    }

    #[test]
    fn smaa_is_opt_in() {
        assert!(SmaaConfig::new().enabled);
        assert!(!SmaaConfig::disabled().enabled);
        assert_eq!(SmaaConfig::default().max_search_steps, 16);
    }
}
