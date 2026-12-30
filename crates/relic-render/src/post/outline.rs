//! The selection outline overlay of [`EffectComposer`]: the ring drawn around the silhouettes
//! stamped into the outline mask, faded where the outlined surface is hidden by the scene.
//!
//! The ring needs each pixel's distance to the nearest mask pixel within the outline's reach.
//! That search is split in two: a span pass records, per pixel, the nearest mask pixel in its
//! own row, and the overlay pass then reads one span from each row in reach. The cost per pixel
//! grows with the reach instead of with its square.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use relic_core::{Aabb, NodeId, Scene};

use super::shaders::{
    FULLSCREEN_VS_WGSL, OUTLINE_OVERLAY_BODY_WGSL, SSAO_DEPTH_1X_DECL, SSAO_DEPTH_MSAA_DECL,
};
use super::{
    EffectComposer, FXAA_INTERMEDIATE_FORMAT, OUTLINE_MASK_FORMAT, OutlineMaskPipeline,
    create_2d_attachment, create_fullscreen_pipeline_cached,
};
use crate::context::{DEPTH_FORMAT, uniform_entry};
use crate::texture::sampled_texture_entry;

/// Format of the span pass target: one byte holding a biased horizontal offset.
const OUTLINE_SPAN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

/// Shared by the span and overlay shaders. A span stores `0` for "no mask pixel in reach" and
/// otherwise the offset plus this bias, which keeps every offset in the largest reach positive.
const SPAN_BIAS_WGSL: &str = "const SPAN_BIAS: i32 = 9;";

/// For every pixel, finds the nearest mask pixel in the same row within the outline's reach.
/// Of two equally near pixels the left one wins.
const OUTLINE_SPAN_BODY_WGSL: &str = r#"
struct OutlineUniforms {
    color_occluded: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: OutlineUniforms;
@group(0) @binding(1) var outline_mask_tex: texture_2d<f32>;

fn mask_at(px: vec2<i32>) -> bool {
    let max_px = max(vec2<i32>(u.params.xy) - vec2<i32>(1), vec2<i32>(0));
    return textureLoad(outline_mask_tex, clamp(px, vec2<i32>(0), max_px), 0).r >= 0.5;
}

@fragment
fn fs_outline_span(in: FsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.uv * u.params.xy);
    // The overlay's reach in mask pixels (`u.params.w` mask pixels per output pixel), plus one
    // for its sub-pixel offset while upscaling.
    let scale = clamp(u.params.w, 0.01, 1.0);
    let reach = (clamp(u.params.z, 0.5, 8.0) + 0.6) * scale + 0.5 - 0.5 * scale;
    let search_r = i32(reach + select(0.0, 1.0, scale < 1.0));
    var span = 0;
    if mask_at(px) {
        span = SPAN_BIAS;
    } else {
        for (var k: i32 = 1; k <= search_r; k = k + 1) {
            if mask_at(px - vec2<i32>(k, 0)) {
                span = SPAN_BIAS - k;
                break;
            }
            if mask_at(px + vec2<i32>(k, 0)) {
                span = SPAN_BIAS + k;
                break;
            }
        }
    }
    return vec4<f32>(f32(span) / 255.0, 0.0, 0.0, 1.0);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct OutlineOverlayUniforms {
    /// `[r, g, b, occluded_opacity]`.
    pub(super) color_occluded: [f32; 4],
    /// `[mask width, mask height, thickness_px, mask pixels per output pixel]`.
    pub(super) params: [f32; 4],
}

#[derive(Debug)]
pub(super) struct OutlineOverlayPipelines {
    cache: Option<wgpu::PipelineCache>,
    pub(super) shader: wgpu::ShaderModule,
    pub(super) bgl: wgpu::BindGroupLayout,
    pub(super) pl: wgpu::PipelineLayout,
    pub(super) pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    span_bgl: wgpu::BindGroupLayout,
    span_pipeline: wgpu::RenderPipeline,
}

impl OutlineOverlayPipelines {
    pub(super) fn new_with_cache(
        device: &wgpu::Device,
        multisampled_scene_depth: bool,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        let depth_decl = if multisampled_scene_depth {
            SSAO_DEPTH_MSAA_DECL
        } else {
            SSAO_DEPTH_1X_DECL
        };
        let src = format!(
            "{FULLSCREEN_VS_WGSL}\n{depth_decl}\n{SPAN_BIAS_WGSL}\n{OUTLINE_OVERLAY_BODY_WGSL}"
        );
        let span_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-outline-span-shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{FULLSCREEN_VS_WGSL}\n{SPAN_BIAS_WGSL}\n{OUTLINE_SPAN_BODY_WGSL}").into(),
            ),
        });
        let span_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-outline-span-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                sampled_texture_entry(1),
            ],
        });
        let span_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-outline-span-pl"),
            bind_group_layouts: &[Some(&span_bgl)],
            immediate_size: 0,
        });
        let span_pipeline = create_fullscreen_pipeline_cached(
            device,
            "relic-outline-span-pipeline",
            &span_pl,
            &span_shader,
            "fs_outline_span",
            OUTLINE_SPAN_FORMAT,
            None,
            cache,
        );
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-outline-overlay-shader"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-outline-overlay-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: multisampled_scene_depth,
                    },
                    count: None,
                },
                sampled_texture_entry(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-outline-overlay-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let mut pipelines = HashMap::new();
        pipelines.insert(
            FXAA_INTERMEDIATE_FORMAT,
            create_fullscreen_pipeline_cached(
                device,
                "relic-outline-overlay-pipeline",
                &pl,
                &shader,
                "fs_outline",
                FXAA_INTERMEDIATE_FORMAT,
                Some(wgpu::BlendState::ALPHA_BLENDING),
                cache,
            ),
        );
        Self {
            cache: cache.cloned(),
            shader,
            bgl,
            pl,
            pipelines,
            span_bgl,
            span_pipeline,
        }
    }

    pub(super) fn set_cache(&mut self, cache: Option<&wgpu::PipelineCache>) {
        self.cache = cache.cloned();
    }

    pub(super) fn has_format(&self, format: wgpu::TextureFormat) -> bool {
        self.pipelines.contains_key(&format)
    }

    pub(super) fn build_format_pipeline(
        &self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> wgpu::RenderPipeline {
        create_fullscreen_pipeline_cached(
            device,
            "relic-outline-overlay-pipeline",
            &self.pl,
            &self.shader,
            "fs_outline",
            format,
            Some(wgpu::BlendState::ALPHA_BLENDING),
            self.cache.as_ref(),
        )
    }

    pub(super) fn insert_format_pipeline(
        &mut self,
        format: wgpu::TextureFormat,
        pipeline: wgpu::RenderPipeline,
    ) {
        self.pipelines.entry(format).or_insert(pipeline);
    }

    pub(super) fn ensure_format(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        if self.pipelines.contains_key(&format) {
            return;
        }
        let pipeline = self.build_format_pipeline(device, format);
        self.pipelines.insert(format, pipeline);
    }
}

/// Frame-scoped world-space bounds of outlined geometry observed from [`Scene`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) enum OutlineScissorState {
    /// Standalone [`EffectComposer`] caller did not observe a [`Scene`]; shade the full target.
    #[default]
    FullTarget,
    /// All outlined geometry in the observed [`Scene`] lies within `world_aabb`.
    WorldBounds(Aabb),
    /// Observed [`Scene`] contains no outlined geometry with vertices.
    Empty,
}

impl OutlineScissorState {
    /// Computes conservative world-space bounds for every outlined node (and VAT mesh marked
    /// `outlined`) in `scene`.
    pub(super) fn from_scene(scene: &Scene) -> Self {
        let has_vat_outlined = scene.vat_meshes().iter().any(|v| v.outlined);
        if scene.outlined_nodes().is_empty() && !has_vat_outlined {
            return Self::Empty;
        }
        let mut union: Option<Aabb> = None;
        let mut extend = |aabb: Aabb| {
            union = Some(match union {
                None => aabb,
                Some(acc) => Aabb::new(acc.min.min(aabb.min), acc.max.max(aabb.max)),
            });
        };
        let pad_vat = |node: NodeId, aabb: Aabb| -> Aabb {
            // Bicubic Catmull-Rom VAT subdivision (`subdivision > 1`) can overshoot control-point
            // bounds by at most `1/8` (`12.5%`) of the control span; pad by `15%`.
            let subdiv_vat = scene
                .vat_meshes()
                .iter()
                .any(|v| v.node == node && v.subdivision > 1);
            if subdiv_vat {
                let pad = (aabb.max - aabb.min).max(Vec3::ZERO) * 0.15;
                Aabb::new(aabb.min - pad, aabb.max + pad)
            } else {
                aabb
            }
        };

        let graph = scene.graph();
        let mut overflow = Vec::new();
        for &root in scene.outlined_nodes() {
            if !graph.is_live(root) {
                continue;
            }
            let direct = scene.node_world_aabb(root);
            if let Some(aabb) = direct {
                extend(pad_vat(root, aabb));
            }
            // `node_world_aabb` already unions descendants when `root` has no direct attachment;
            // only walk children explicitly when `root` had both a direct attachment and children.
            if direct.is_some() && graph.has_children(root) {
                let mut inline_stack = [root; 32];
                let mut sp = 0_usize;
                for kid in graph.children(root) {
                    if sp < inline_stack.len() && overflow.is_empty() {
                        inline_stack[sp] = kid;
                        sp += 1;
                    } else {
                        overflow.push(kid);
                    }
                }
                loop {
                    let cur = if let Some(top) = overflow.pop() {
                        top
                    } else if sp > 0 {
                        sp -= 1;
                        inline_stack[sp]
                    } else {
                        break;
                    };
                    if let Some(aabb) = scene.node_world_aabb(cur) {
                        extend(pad_vat(cur, aabb));
                    }
                    if graph.has_children(cur) {
                        for kid in graph.children(cur) {
                            if sp < inline_stack.len() && overflow.is_empty() {
                                inline_stack[sp] = kid;
                                sp += 1;
                            } else {
                                overflow.push(kid);
                            }
                        }
                    }
                }
            }
        }
        for vat in scene.vat_meshes() {
            if vat.outlined
                && let Some(aabb) = scene.node_world_aabb(vat.node)
            {
                let pad = if vat.subdivision > 1 {
                    (aabb.max - aabb.min).max(Vec3::ZERO) * 0.15
                } else {
                    Vec3::ZERO
                };
                extend(Aabb::new(aabb.min - pad, aabb.max + pad));
            }
        }
        match union {
            Some(aabb) if aabb.min.is_finite() && aabb.max.is_finite() => Self::WorldBounds(aabb),
            Some(_) => Self::FullTarget,
            None => Self::Empty,
        }
    }
}

/// Clips a convex homogeneous polygon `poly[..len]` against the half-space `eval(v) >= 0`.
fn clip_poly_plane(
    poly: &[Vec4; 12],
    len: usize,
    eval: impl Fn(Vec4) -> f32,
) -> ([Vec4; 12], usize) {
    let mut out = [Vec4::ZERO; 12];
    if len == 0 {
        return (out, 0);
    }
    let mut out_len = 0_usize;
    let mut prev = poly[len - 1];
    let mut prev_d = eval(prev);
    for &curr in &poly[..len] {
        let curr_d = eval(curr);
        if (prev_d >= 0.0) != (curr_d >= 0.0) {
            let denom = prev_d - curr_d;
            let t = if denom.abs() > 1e-12 {
                (prev_d / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            if out_len < out.len() {
                out[out_len] = prev.lerp(curr, t);
                out_len += 1;
            }
        }
        if curr_d >= 0.0 && out_len < out.len() {
            out[out_len] = curr;
            out_len += 1;
        }
        prev = curr;
        prev_d = curr_d;
    }
    (out, out_len)
}

/// Projects `aabb` through `view_proj` into conservative normalized screen UV bounds
/// `[u_min, v_min, u_max, v_max]` in `[0.0..=1.0]`, returning `None` if `aabb` lies completely
/// outside the `[0, 1]` clip frustum.
fn project_aabb_uv_rect(aabb: Aabb, view_proj: Mat4) -> Option<[f32; 4]> {
    let (mn, mx) = (aabb.min, aabb.max);
    let corners = [
        Vec3::new(mn.x, mn.y, mn.z),
        Vec3::new(mx.x, mn.y, mn.z),
        Vec3::new(mn.x, mx.y, mn.z),
        Vec3::new(mx.x, mx.y, mn.z),
        Vec3::new(mn.x, mn.y, mx.z),
        Vec3::new(mx.x, mn.y, mx.z),
        Vec3::new(mn.x, mx.y, mx.z),
        Vec3::new(mx.x, mx.y, mx.z),
    ];
    let clip: [Vec4; 8] = corners.map(|p| view_proj * Vec4::new(p.x, p.y, p.z, 1.0));
    if clip.iter().all(|c| c.x < -c.w)
        || clip.iter().all(|c| c.x > c.w)
        || clip.iter().all(|c| c.y < -c.w)
        || clip.iter().all(|c| c.y > c.w)
        || clip.iter().all(|c| c.z < 0.0)
        || clip.iter().all(|c| c.z > c.w)
    {
        return None;
    }

    let mut u_min = 1.0_f32;
    let mut v_min = 1.0_f32;
    let mut u_max = 0.0_f32;
    let mut v_max = 0.0_f32;
    let mut any_point = false;

    if clip.iter().all(|c| c.w > 1e-5) {
        for c in clip {
            let inv_w = 1.0 / c.w;
            let u = (c.x * inv_w) * 0.5 + 0.5;
            let v = 0.5 - (c.y * inv_w) * 0.5;
            u_min = u_min.min(u);
            v_min = v_min.min(v);
            u_max = u_max.max(u);
            v_max = v_max.max(v);
        }
        any_point = true;
    } else {
        // Near-plane / w <= 0 straddle (including camera inside the box): clip all 6 quad faces
        // against the 6 homogeneous frustum half-spaces.
        const FACES: [[usize; 4]; 6] = [
            [0, 1, 3, 2],
            [4, 6, 7, 5],
            [0, 2, 6, 4],
            [1, 5, 7, 3],
            [0, 4, 5, 1],
            [2, 3, 7, 6],
        ];
        for face in FACES {
            let mut poly = [Vec4::ZERO; 12];
            for (dst, &idx) in poly.iter_mut().zip(&face) {
                *dst = clip[idx];
            }
            let mut len = 4;
            (poly, len) = clip_poly_plane(&poly, len, |c| c.w - 1e-5);
            (poly, len) = clip_poly_plane(&poly, len, |c| c.z);
            (poly, len) = clip_poly_plane(&poly, len, |c| c.w - c.z);
            (poly, len) = clip_poly_plane(&poly, len, |c| c.x + c.w);
            (poly, len) = clip_poly_plane(&poly, len, |c| c.w - c.x);
            (poly, len) = clip_poly_plane(&poly, len, |c| c.y + c.w);
            (poly, len) = clip_poly_plane(&poly, len, |c| c.w - c.y);
            for c in &poly[..len] {
                let inv_w = 1.0 / c.w.max(1e-5);
                let u = (c.x * inv_w) * 0.5 + 0.5;
                let v = 0.5 - (c.y * inv_w) * 0.5;
                u_min = u_min.min(u);
                v_min = v_min.min(v);
                u_max = u_max.max(u);
                v_max = v_max.max(v);
                any_point = true;
            }
        }
    }
    if !any_point || u_max < 0.0 || u_min > 1.0 || v_max < 0.0 || v_min > 1.0 {
        return None;
    }
    let u0 = u_min.clamp(0.0, 1.0);
    let v0 = v_min.clamp(0.0, 1.0);
    let u1 = u_max.clamp(0.0, 1.0);
    let v1 = v_max.clamp(0.0, 1.0);
    Some([u0, v0, u1, v1])
}

/// Converts normalized `[u0, v0, u1, v1]` bounds to an integer `(x, y, w, h)` scissor rectangle
/// on a `(target_w, target_h)` attachment padded by `(pad_x, pad_y)` pixels.
fn padded_scissor_rect(
    uv_rect: [f32; 4],
    target_w: u32,
    target_h: u32,
    pad_x: i32,
    pad_y: i32,
) -> Option<[u32; 4]> {
    if target_w == 0 || target_h == 0 {
        return None;
    }
    let tw = target_w as f32;
    let th = target_h as f32;
    let x0 = ((uv_rect[0] * tw).floor() as i32 - pad_x).clamp(0, target_w as i32);
    let y0 = ((uv_rect[1] * th).floor() as i32 - pad_y).clamp(0, target_h as i32);
    let x1 = ((uv_rect[2] * tw).ceil() as i32 + pad_x).clamp(0, target_w as i32);
    let y1 = ((uv_rect[3] * th).ceil() as i32 + pad_y).clamp(0, target_h as i32);
    (x1 > x0 && y1 > y0).then(|| [x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32])
}

#[derive(Debug)]
pub(super) struct OutlineAttachments {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) _outline_mask_tex: wgpu::Texture,
    pub(super) outline_mask_view: wgpu::TextureView,
    pub(super) _outline_depth_tex: wgpu::Texture,
    pub(super) outline_depth_view: wgpu::TextureView,
    span_view: wgpu::TextureView,
    span_bg: wgpu::BindGroup,
    pub(super) outline_bg: wgpu::BindGroup,
}

impl EffectComposer {
    #[inline]
    pub(super) fn active_outline_pipelines_mut(
        &mut self,
        device: &wgpu::Device,
    ) -> &mut OutlineOverlayPipelines {
        let cache = self.pipeline_cache.as_ref();
        if self.hdr_target.samples() > 1 {
            self.outline_msaa
                .get_or_insert_with(|| OutlineOverlayPipelines::new_with_cache(device, true, cache))
        } else {
            self.outline_1x.get_or_insert_with(|| {
                OutlineOverlayPipelines::new_with_cache(device, false, cache)
            })
        }
    }

    /// Lazily allocates the `1×` [`OUTLINE_MASK_FORMAT`] (`R8Unorm`) + `Depth32Float` silhouette
    /// mask attachments and initializes [`OutlineMaskPipeline`] prior to calling
    /// [`Self::begin_outline_mask`].
    pub fn prepare_outline_mask(&mut self, device: &wgpu::Device) {
        let _ = self
            .outline_mask_pipeline
            .get_or_init(|| OutlineMaskPipeline::with_cache(device, self.pipeline_cache.as_ref()));
        if self.attachments.outline.is_some() {
            return;
        }
        let (w, h) = (self.hdr_target.width(), self.hdr_target.height());
        let (outline_mask_tex, outline_mask_view) =
            create_2d_attachment(device, "relic-outline-mask", w, h, OUTLINE_MASK_FORMAT);
        let (outline_depth_tex, outline_depth_view) =
            create_2d_attachment(device, "relic-outline-depth", w, h, DEPTH_FORMAT);
        let _ = self.active_outline_pipelines_mut(device);
        let (_, span_view) =
            create_2d_attachment(device, "relic-outline-span", w, h, OUTLINE_SPAN_FORMAT);
        let outline_pipes = if self.hdr_target.samples() > 1 {
            self.outline_msaa.as_ref().unwrap_or_else(|| unreachable!())
        } else {
            self.outline_1x.as_ref().unwrap_or_else(|| unreachable!())
        };
        let outline_bgl = &outline_pipes.bgl;
        let span_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-outline-span-bg"),
            layout: &outline_pipes.span_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.outline_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&outline_mask_view),
                },
            ],
        });
        let hdr_depth = self
            .hdr_target
            .depth_view()
            .unwrap_or_else(|| unreachable!());
        let outline_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-outline-overlay-bg"),
            layout: outline_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.outline_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(hdr_depth),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&span_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&outline_depth_view),
                },
            ],
        });
        self.attachments.outline = Some(OutlineAttachments {
            width: w,
            height: h,
            _outline_mask_tex: outline_mask_tex,
            outline_mask_view,
            _outline_depth_tex: outline_depth_tex,
            outline_depth_view,
            span_view,
            span_bg,
            outline_bg,
        });
    }

    /// Mask pixels per output pixel: below `1` while temporal or spatial upscaling is active,
    /// since the mask is drawn at the scene's size and the ring over the larger output.
    fn outline_mask_per_output_pixel(&self) -> f32 {
        if !self.upscaling() {
            return 1.0;
        }
        let (output_w, _) = self.output_size();
        (self.hdr_target.width() as f32 / output_w.max(1) as f32).min(1.0)
    }

    /// Draws the outline ring over `dst_view` (`dst_width × dst_height`) from the stamped mask,
    /// restricting both the horizontal span pass and the overlay pass to the tight screen-space
    /// scissor rectangle of the outlined geometry whenever scene bounds are available.
    pub(super) fn encode_outline_overlay(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
        dst_view: &wgpu::TextureView,
        dst_format: wgpu::TextureFormat,
        dst_width: u32,
        dst_height: u32,
    ) {
        let mask_w = self.hdr_target.width().max(1);
        let mask_h = self.hdr_target.height().max(1);
        let out_w = if dst_width > 0 {
            dst_width
        } else {
            self.output_size().0.max(1)
        };
        let out_h = if dst_height > 0 {
            dst_height
        } else {
            self.output_size().1.max(1)
        };
        let thickness = self.config.outline.thickness_px.clamp(0.5, 8.0);
        let scale = self.outline_mask_per_output_pixel().clamp(0.01, 1.0);
        let reach = (thickness + 0.6) * scale + 0.5 - 0.5 * scale;
        let search_r = (reach + if scale < 1.0 { 1.0 } else { 0.0 }) as i32;

        let scissors = match self.outline_scissor {
            OutlineScissorState::Empty => return,
            OutlineScissorState::WorldBounds(aabb) => {
                if let Some(vp) = self
                    .outline_mask_pipeline
                    .get()
                    .and_then(OutlineMaskPipeline::last_view_proj)
                {
                    let Some(uv_rect) = project_aabb_uv_rect(aabb, vp) else {
                        return;
                    };
                    let mask_pad = search_r + 3;
                    let out_pad = (((search_r + 3) as f32) / scale).ceil() as i32 + 3;
                    let Some(span_sc) =
                        padded_scissor_rect(uv_rect, mask_w, mask_h, mask_pad, mask_pad)
                    else {
                        return;
                    };
                    let Some(over_sc) =
                        padded_scissor_rect(uv_rect, out_w, out_h, out_pad, out_pad)
                    else {
                        return;
                    };
                    Some((span_sc, over_sc))
                } else {
                    None
                }
            }
            OutlineScissorState::FullTarget => None,
        };

        let outline_u = OutlineOverlayUniforms {
            color_occluded: [
                self.config.outline.color[0].max(0.0),
                self.config.outline.color[1].max(0.0),
                self.config.outline.color[2].max(0.0),
                self.config.outline.occluded_opacity.clamp(0.0, 1.0),
            ],
            params: [mask_w as f32, mask_h as f32, thickness, scale],
        };
        crate::upload::write_buffer_maybe_belt(
            queue,
            encoder,
            belt,
            &self.outline_uniform_buf,
            0,
            bytemuck::bytes_of(&outline_u),
        );

        self.active_outline_pipelines_mut(device)
            .ensure_format(device, dst_format);
        let pipes = if self.hdr_target.samples() > 1 {
            self.outline_msaa.as_ref()
        } else {
            self.outline_1x.as_ref()
        };
        let outline_pipeline = pipes.and_then(|p| p.pipelines.get(&dst_format));
        let span_pipeline = pipes.map(|p| &p.span_pipeline);
        if let (Some(outline_pipeline), Some(outline_att)) =
            (outline_pipeline, &self.attachments.outline)
        {
            if let Some(span_pipeline) = span_pipeline {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("relic-outline-span-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &outline_att.span_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: self.sub_timestamps("outline", "outline:span"),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                if let Some((sc, _)) = scissors {
                    pass.set_scissor_rect(sc[0], sc[1], sc[2], sc[3]);
                }
                pass.set_pipeline(span_pipeline);
                pass.set_bind_group(0, &outline_att.span_bg, &[]);
                pass.draw(0..3, 0..1);
            }
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("relic-outline-overlay-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: dst_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: self.sub_timestamps("outline", "outline:overlay"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if let Some((_, sc)) = scissors {
                pass.set_scissor_rect(sc[0], sc[1], sc[2], sc[3]);
            }
            pass.set_pipeline(outline_pipeline);
            pass.set_bind_group(0, &outline_att.outline_bg, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use glam::{Quat, Vec3};
    use relic_core::OrthographicCamera;

    use crate::post::{OutlineConfig, PostProcessConfig, ToneMapping};
    use crate::{
        EffectComposer, GpuContext, InstanceData, InstancedMeshPass, Lighting, OffscreenTarget,
        TargetFormats,
    };

    const SIZE: u32 = 96;

    /// Renders three emissive spheres on black with a `thickness_px` outline (or none), without
    /// multisampling, so a pixel is in the outline mask exactly when the plain render shows the
    /// sphere there. One sphere crosses the left and top screen edges and one is under two
    /// pixels wide. A black wall behind the spheres fills the screen, so the scene depth beside
    /// a sphere is nearer than the cleared mask depth: the ring is drawn unfaded only if it
    /// compares against the depth of the mask pixel it actually found.
    fn render(gpu: &GpuContext, thickness_px: Option<f32>) -> Vec<u8> {
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let target = OffscreenTarget::new(&gpu.device, SIZE, SIZE, formats);
        let cam = OrthographicCamera::new(2.0, 1.0, 0.1, 20.0)
            .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);
        let config = PostProcessConfig::default()
            .without_ssao()
            .without_bloom()
            .without_fxaa()
            .with_tone_mapping(ToneMapping::None);
        let config = match thickness_px {
            Some(thickness_px) => config.with_outline(OutlineConfig::gold(thickness_px)),
            None => config,
        };
        let mut composer = EffectComposer::with_config(&gpu.device, SIZE, SIZE, 1, config);
        let mut spheres =
            InstancedMeshPass::spheres(&gpu.device, composer.hdr_formats(), 24, 36, 4);
        let blue = [0.05, 0.25, 0.9];
        let instances = [
            InstanceData::sphere(Vec3::new(0.3, -0.2, 0.0), 0.6, blue),
            InstanceData::sphere(Vec3::new(-1.9, 1.8, 0.0), 0.5, blue),
            InstanceData::sphere(Vec3::new(1.3, 1.1, 0.0), 0.035, blue),
        ]
        .map(|instance| instance.emissive().unfogged());
        spheres.upload(&gpu.queue, &cam, &Lighting::default(), &instances);
        let mut wall = InstancedMeshPass::boxes(&gpu.device, composer.hdr_formats(), 1);
        let backdrop = [InstanceData::box_at(
            Vec3::new(0.0, 0.0, -2.0),
            Vec3::new(6.0, 6.0, 0.2),
            Quat::IDENTITY,
            [0.0, 0.0, 0.0],
        )
        .emissive()
        .unfogged()];
        wall.upload(&gpu.queue, &cam, &Lighting::default(), &backdrop);

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut hdr_pass = composer.begin_hdr(&mut enc, wgpu::Color::BLACK);
            spheres.draw(&mut hdr_pass);
            wall.draw(&mut hdr_pass);
        }
        if thickness_px.is_some() {
            composer.prepare_outline_mask(&gpu.device);
            composer
                .outline_pipeline(&gpu.device)
                .upload_camera(&gpu.queue, &cam);
            let mut mask_pass = composer
                .begin_outline_mask(&mut enc)
                .expect("prepared outline mask pass");
            composer
                .outline_pipeline(&gpu.device)
                .draw_instanced(&mut mask_pass, &spheres, 0..3);
        }
        composer.encode_post(&gpu.device, &gpu.queue, &mut enc, &cam, &target);
        gpu.queue.submit([enc.finish()]);
        target.read_rgba(&gpu.device, &gpu.queue).expect("readback")
    }

    /// Squared distance from `(x, y)` to the nearest mask pixel within `reach` pixels on each
    /// axis, searched exhaustively. Offsets past the screen edge read the edge pixel.
    fn nearest_mask_dist2(mask: &[bool], x: i32, y: i32, reach: i32) -> Option<i32> {
        let at = |x: i32, y: i32| {
            let (x, y) = (x.clamp(0, SIZE as i32 - 1), y.clamp(0, SIZE as i32 - 1));
            mask[(y * SIZE as i32 + x) as usize]
        };
        (-reach..=reach)
            .flat_map(|dy| (-reach..=reach).map(move |dx| (dx, dy)))
            .filter(|&(dx, dy)| at(x + dx, y + dy))
            .map(|(dx, dy)| dx * dx + dy * dy)
            .min()
    }

    #[test]
    fn the_outline_follows_the_exact_distance_to_the_nearest_mask_pixel() {
        // The ring is found in two passes, along rows and then down columns. Its result must be
        // the same as searching every pixel in reach: a pixel is tinted exactly when the nearest
        // mask pixel is inside the ring's outer edge, and its tint depends on that distance only
        // (nothing here hides a sphere, so no part of the ring is faded).
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let plain = render(&gpu, None);
        let mask: Vec<bool> = plain
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| px[2] > 100)
            .collect();
        let masked = mask.iter().filter(|&&m| m).count();
        assert!(
            masked > 500,
            "the spheres are on screen: {masked} mask pixels"
        );

        for thickness_px in [1.0_f32, 2.5, 8.0] {
            let outlined = render(&gpu, Some(thickness_px));
            let outer_edge = thickness_px + 0.6;
            let inner_edge = (thickness_px - 0.5).max(0.0);
            let mut tint_by_dist2: HashMap<i32, [u8; 3]> = HashMap::new();
            let mut tinted_pixels = 0;
            for y in 0..SIZE as i32 {
                for x in 0..SIZE as i32 {
                    let i = (y * SIZE as i32 + x) as usize;
                    let rgb = [outlined[i * 4], outlined[i * 4 + 1], outlined[i * 4 + 2]];
                    if mask[i] {
                        assert!(
                            rgb[2] > 100,
                            "({x}, {y}) inside the mask is not tinted: {rgb:?}"
                        );
                        continue;
                    }
                    let dist = nearest_mask_dist2(&mask, x, y, outer_edge as i32)
                        .map(|d2| (d2, (d2 as f32).sqrt()))
                        .filter(|&(_, dist)| dist < outer_edge);
                    let Some((dist2, dist)) = dist else {
                        assert_eq!(rgb, [0, 0, 0], "({x}, {y}) is out of reach of the mask");
                        continue;
                    };
                    // Opacity falls from 1 at the inner edge to 0 at the outer edge. Skip the
                    // faintest sliver, where an 8-bit target may round the tint away.
                    let t = ((dist - inner_edge) / (outer_edge - inner_edge)).clamp(0.0, 1.0);
                    let opacity = 1.0 - t * t * (3.0 - 2.0 * t);
                    if opacity < 0.05 {
                        continue;
                    }
                    assert!(rgb[0] > 0, "({x}, {y}) at distance {dist} is not tinted");
                    let tint = *tint_by_dist2.entry(dist2).or_insert(rgb);
                    assert_eq!(rgb, tint, "({x}, {y}) at squared distance {dist2}");
                    tinted_pixels += 1;
                }
            }
            assert!(
                tinted_pixels > 100,
                "thickness {thickness_px}: {tinted_pixels} ring pixels"
            );
            assert!(
                tint_by_dist2.len() > 1,
                "thickness {thickness_px}: one tint"
            );
        }
    }

    #[test]
    fn outline_scissor_projects_tightly_clips_near_plane_and_skips_offscreen_bounds() {
        use relic_core::{Aabb, Camera, Scene};

        use super::{OutlineScissorState, padded_scissor_rect, project_aabb_uv_rect};

        let empty_scene = Scene::new();
        assert_eq!(
            OutlineScissorState::from_scene(&empty_scene),
            OutlineScissorState::Empty
        );

        let cam = Camera::perspective(
            Vec3::new(0.0, 0.0, 10.0),
            Vec3::ZERO,
            Vec3::Y,
            60.0_f32.to_radians(),
            16.0 / 9.0,
            0.5,
            100.0,
        );
        let vp = cam.view_proj();

        // Small centered object projects to a small central scissor rect.
        let center_box = Aabb::new(Vec3::splat(-0.5), Vec3::splat(0.5));
        let uv = project_aabb_uv_rect(center_box, vp).expect("visible center box");
        let sc = padded_scissor_rect(uv, 2560, 1440, 11, 11).expect("non-empty scissor");
        assert!(sc[2] < 400 && sc[3] < 400, "tight central scissor: {sc:?}");
        assert!(sc[0] > 1000 && sc[1] > 500, "centered scissor: {sc:?}");

        // Object completely behind the camera or off to the side is skipped (`None`).
        let behind_box = Aabb::new(Vec3::new(-1.0, -1.0, 12.0), Vec3::new(1.0, 1.0, 15.0));
        assert!(project_aabb_uv_rect(behind_box, vp).is_none());
        let far_right_box = Aabb::new(Vec3::new(80.0, -1.0, -5.0), Vec3::new(85.0, 1.0, -3.0));
        assert!(project_aabb_uv_rect(far_right_box, vp).is_none());

        // Object straddling the near plane (`z = 9.5`) clips against `z >= 0` cleanly.
        let straddle_box = Aabb::new(Vec3::new(-0.5, -0.5, 4.0), Vec3::new(0.5, 0.5, 11.0));
        let straddle_uv = project_aabb_uv_rect(straddle_box, vp).expect("near-plane straddle");
        assert!(straddle_uv[2] > straddle_uv[0] && straddle_uv[3] > straddle_uv[1]);
    }
}
