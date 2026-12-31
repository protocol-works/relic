//! Fused PostFX shaders and pipelines for [`super::EffectComposer`]:
//!
//! 1. **Fused Bloom final upsample + Tone-Mapping Composite**: eliminates the largest
//!    (`half_w × half_h` `Rgba16Float`) additive bloom upsample render pass (`level 1 -> 0`) by
//!    evaluating the 8-tap Dual-Kawase tent filter on `bloom_mips[1]` directly inside the
//!    tone-mapping composite pass alongside `bloom_mips[0]`.
//! 2. **Gather-optimized FXAA 3.11** ([`FXAA_GATHER_WGSL`]): replaces 9 unconditional
//!    `textureSample` fetches with 2 `textureGather(3, ...)` calls for the `3×3` luma
//!    neighborhood, early-exiting with a single `textureLoad` on low-contrast pixels and only
//!    fetching the two remaining diagonal lumas on edge pixels.
//!
//! Both paths require only [`wgpu::Features::empty()`] and
//! [`wgpu::Limits::downlevel_defaults()`].

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};

use super::composite::CompositeUniforms;
#[cfg(test)]
use super::create_fullscreen_pipeline;
use super::shaders::{CompositeKey, build_composite_wgsl};
use super::{EffectComposer, create_fullscreen_pipeline_cached};
use crate::context::uniform_entry;
use crate::texture::sampled_texture_entry;

/// Uniform block for the fused bloom-upsample + tone-mapping composite pass (`128` bytes,
/// 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct FusedCompositeUniforms {
    /// Base tone-mapping composite uniforms (`112` bytes).
    pub(super) base: CompositeUniforms,
    /// `[tent_dx, tent_dy, last_upsample_weight, 0.0]` for the fused `bloom_mips[1]` tent filter.
    pub(super) bloom_up: [f32; 4],
}

/// Cached bind group for the fused bloom-upsample + tone-mapping composite pass, with an
/// alternate slot for TAA ping-pong outputs.
#[derive(Debug)]
pub(super) struct FusedCompositeBgCache {
    pub(super) color_view: wgpu::TextureView,
    pub(super) bg: wgpu::BindGroup,
    pub(super) alt: Option<(wgpu::TextureView, wgpu::BindGroup)>,
}

/// Bind-group layout, pipeline layout, and specialized `(format, CompositeKey)` pipeline cache
/// for the fused bloom-upsample + tone-mapping composite pass.
#[derive(Debug)]
pub(super) struct FusedCompositePipelines {
    multisampled: bool,
    cache: Option<wgpu::PipelineCache>,
    pub(super) bgl: wgpu::BindGroupLayout,
    pl: wgpu::PipelineLayout,
    shaders: HashMap<CompositeKey, wgpu::ShaderModule>,
    pipelines: HashMap<(wgpu::TextureFormat, CompositeKey), wgpu::RenderPipeline>,
}

impl FusedCompositePipelines {
    #[cfg(test)]
    pub(super) fn new(device: &wgpu::Device, multisampled: bool) -> Self {
        Self::new_with_cache(device, multisampled, None)
    }

    pub(super) fn new_with_cache(
        device: &wgpu::Device,
        multisampled: bool,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-fused-composite-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                sampled_texture_entry(2),
                sampled_texture_entry(3),
                sampled_texture_entry(4),
                sampled_texture_entry(5),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled,
                    },
                    count: None,
                },
                sampled_texture_entry(7),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-fused-composite-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        Self {
            multisampled,
            cache: cache.cloned(),
            bgl,
            pl,
            shaders: HashMap::new(),
            pipelines: HashMap::new(),
        }
    }

    pub(super) fn set_cache(&mut self, cache: Option<&wgpu::PipelineCache>) {
        self.cache = cache.cloned();
    }

    pub(super) fn get(
        &self,
        format: wgpu::TextureFormat,
        key: CompositeKey,
    ) -> Option<&wgpu::RenderPipeline> {
        self.pipelines.get(&(format, key))
    }

    pub(super) fn build_pipeline(
        &self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        key: CompositeKey,
    ) -> (Option<wgpu::ShaderModule>, wgpu::RenderPipeline) {
        if let Some(shader) = self.shaders.get(&key) {
            let pipeline = create_fullscreen_pipeline_cached(
                device,
                "relic-fused-composite-pipeline",
                &self.pl,
                shader,
                "fs_composite",
                format,
                None,
                self.cache.as_ref(),
            );
            (None, pipeline)
        } else {
            let wgsl = build_fused_composite_wgsl(key, self.multisampled);
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("relic-fused-composite-shader"),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            let pipeline = create_fullscreen_pipeline_cached(
                device,
                "relic-fused-composite-pipeline",
                &self.pl,
                &shader,
                "fs_composite",
                format,
                None,
                self.cache.as_ref(),
            );
            (Some(shader), pipeline)
        }
    }

    pub(super) fn insert_pipeline(
        &mut self,
        format: wgpu::TextureFormat,
        key: CompositeKey,
        shader: Option<wgpu::ShaderModule>,
        pipeline: wgpu::RenderPipeline,
    ) {
        if let Some(shader) = shader {
            self.shaders.entry(key).or_insert(shader);
        }
        self.pipelines.entry((format, key)).or_insert(pipeline);
    }

    pub(super) fn pipeline_for(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        key: CompositeKey,
    ) -> &wgpu::RenderPipeline {
        let multisampled = self.multisampled;
        let pl = &self.pl;
        let cache = self.cache.as_ref();
        let shaders = &mut self.shaders;
        self.pipelines.entry((format, key)).or_insert_with(|| {
            let shader = shaders.entry(key).or_insert_with(|| {
                let wgsl = build_fused_composite_wgsl(key, multisampled);
                device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("relic-fused-composite-shader"),
                    source: wgpu::ShaderSource::Wgsl(wgsl.into()),
                })
            });
            create_fullscreen_pipeline_cached(
                device,
                "relic-fused-composite-pipeline",
                pl,
                shader,
                "fs_composite",
                format,
                None,
                cache,
            )
        })
    }
}

const UNIFORM_ANCHOR: &str = "    viewport: vec4<f32>,\n};";
const UNIFORM_REPLACEMENT: &str = "    viewport: vec4<f32>,\n    bloom_up: vec4<f32>,\n};";

const BLOOM_DECL_ANCHOR: &str = "@group(0) @binding(4) var bloom_tex: texture_2d<f32>;\n";
const BLOOM_DECL_REPLACEMENT: &str = "@group(0) @binding(4) var bloom_tex: texture_2d<f32>;\n\
@group(0) @binding(7) var bloom_mip1_tex: texture_2d<f32>;\n";

const BLOOM_ADD_ANCHOR: &str =
    "    hdr = hdr + max(bloom_sample, vec3<f32>(0.0)) * max(u.params.y, 0.0);\n";
const BLOOM_ADD_REPLACEMENT: &str = r#"    let bhd = u.bloom_up.xy * 0.57735027;
    let bs0 = textureSampleLevel(bloom_mip1_tex, lin_sampler, in.uv + vec2<f32>(-bhd.x, -bhd.y), 0.0).rgb;
    let bs1 = textureSampleLevel(bloom_mip1_tex, lin_sampler, in.uv + vec2<f32>( bhd.x, -bhd.y), 0.0).rgb;
    let bs2 = textureSampleLevel(bloom_mip1_tex, lin_sampler, in.uv + vec2<f32>(-bhd.x,  bhd.y), 0.0).rgb;
    let bs3 = textureSampleLevel(bloom_mip1_tex, lin_sampler, in.uv + vec2<f32>( bhd.x,  bhd.y), 0.0).rgb;
    let bloom_tent = (bs0 + bs1 + bs2 + bs3) * 0.25;
    let bloom_total = max(bloom_sample, vec3<f32>(0.0)) + max(bloom_tent, vec3<f32>(0.0)) * max(u.bloom_up.z, 0.0);
    hdr = hdr + bloom_total * max(u.params.y, 0.0);
"#;

/// Builds the fused bloom-upsample + tone-mapping composite WGSL shader for `key` (which must
/// have `key.bloom == true`).
pub(super) fn build_fused_composite_wgsl(key: CompositeKey, multisampled: bool) -> String {
    debug_assert!(
        key.bloom,
        "fused bloom composite requires key.bloom == true"
    );
    let base = build_composite_wgsl(key, multisampled);
    let with_uniform = base.replacen(UNIFORM_ANCHOR, UNIFORM_REPLACEMENT, 1);
    let with_decl = with_uniform.replacen(BLOOM_DECL_ANCHOR, BLOOM_DECL_REPLACEMENT, 1);
    with_decl.replacen(BLOOM_ADD_ANCHOR, BLOOM_ADD_REPLACEMENT, 1)
}

/// Selects the gather-optimized FXAA 3.11 shader (`gather = true`) or the reference 9-tap
/// shader (`gather = false`).
#[inline]
pub(super) fn fxaa_shader_source(gather: bool) -> &'static str {
    if gather {
        FXAA_GATHER_WGSL
    } else {
        super::shaders::FXAA_WGSL
    }
}

/// Gather-optimized FXAA 3.11 perceptual-luma anti-aliasing shader (`wgpu::Features::empty()`).
///
/// Uses two `textureGather(3, ...)` calls to fetch 7 of the 9 luma values (including the entire
/// 5-tap cross `m, n, s, w, e`), exits immediately with a single `textureLoad` on low-contrast
/// pixels, and only samples the two remaining diagonal lumas (`ne, sw`) on edge pixels.
pub(super) const FXAA_GATHER_WGSL: &str = r#"
struct FsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> FsOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var out: FsOut;
    out.position = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

struct FxaaUniforms {
    texel_size: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FxaaUniforms;
@group(0) @binding(1) var lin_sampler: sampler;
@group(0) @binding(2) var ldr_tex: texture_2d<f32>;

const EDGE_THRESHOLD_MIN: f32 = 0.0312;
const EDGE_THRESHOLD: f32 = 0.125;
const SUBPIXEL_QUALITY: f32 = 0.75;
const STEP_SIZES: array<f32, 8> = array<f32, 8>(1.0, 1.0, 1.0, 1.5, 2.0, 2.0, 2.0, 4.0);

@fragment
fn fs_fxaa(in: FsOut) -> @location(0) vec4<f32> {
    let dt = u.texel_size.xy;
    let half_dt = dt * 0.5;
    let uv = in.uv;

    // Two alpha gathers cover {nw, n, w, m} and {m, e, s, se}:
    // WGSL textureGather returns (bottom-left, bottom-right, top-right, top-left).
    let g_nw = textureGather(3, ldr_tex, lin_sampler, uv - half_dt);
    let g_se = textureGather(3, ldr_tex, lin_sampler, uv + half_dt);

    let luma_nw = g_nw.w;
    let luma_n  = g_nw.z;
    let luma_w  = g_nw.x;
    let luma_m  = g_nw.y;
    let luma_e  = g_se.z;
    let luma_s  = g_se.x;
    let luma_se = g_se.y;

    let luma_min = min(luma_m, min(min(luma_n, luma_s), min(luma_w, luma_e)));
    let luma_max = max(luma_m, max(max(luma_n, luma_s), max(luma_w, luma_e)));
    let luma_range = luma_max - luma_min;

    if luma_range < max(EDGE_THRESHOLD_MIN, luma_max * EDGE_THRESHOLD) {
        let px = clamp(
            vec2<i32>(in.position.xy),
            vec2<i32>(0),
            max(vec2<i32>(u.texel_size.zw) - vec2<i32>(1), vec2<i32>(0)),
        );
        return vec4<f32>(textureLoad(ldr_tex, px, 0).rgb, 1.0);
    }

    let luma_ne = textureSampleLevel(ldr_tex, lin_sampler, uv + vec2<f32>( dt.x, -dt.y), 0.0).a;
    let luma_sw = textureSampleLevel(ldr_tex, lin_sampler, uv + vec2<f32>(-dt.x,  dt.y), 0.0).a;

    // Sub-pixel aliasing blend factor.
    let luma_avg = (2.0 * (luma_n + luma_s + luma_w + luma_e) + (luma_nw + luma_ne + luma_sw + luma_se)) * (1.0 / 12.0);
    let subpix_offset = clamp(abs(luma_avg - luma_m) / max(luma_range, 1e-5), 0.0, 1.0);
    let subpix_smooth = smoothstep(0.0, 1.0, subpix_offset);
    let subpix_final = subpix_smooth * subpix_smooth * SUBPIXEL_QUALITY;

    // Edge orientation (horizontal vs vertical).
    let edge_horz = abs(luma_nw - 2.0 * luma_n + luma_ne)
        + 2.0 * abs(luma_w - 2.0 * luma_m + luma_e)
        + abs(luma_sw - 2.0 * luma_s + luma_se);
    let edge_vert = abs(luma_nw - 2.0 * luma_w + luma_sw)
        + 2.0 * abs(luma_n - 2.0 * luma_m + luma_s)
        + abs(luma_ne - 2.0 * luma_e + luma_se);
    let is_horz = edge_horz >= edge_vert;

    let luma1 = select(luma_w, luma_n, is_horz);
    let luma2 = select(luma_e, luma_s, is_horz);
    let grad1 = abs(luma1 - luma_m);
    let grad2 = abs(luma2 - luma_m);
    let is_1_steepest = grad1 >= grad2;
    let grad_scaled = 0.25 * max(grad1, grad2);

    var step_len = select(dt.x, dt.y, is_horz);
    var luma_local_avg = 0.0;
    if is_1_steepest {
        step_len = -step_len;
        luma_local_avg = 0.5 * (luma1 + luma_m);
    } else {
        luma_local_avg = 0.5 * (luma2 + luma_m);
    }

    var edge_uv = uv;
    if is_horz {
        edge_uv.y += step_len * 0.5;
    } else {
        edge_uv.x += step_len * 0.5;
    }

    // 8-step bidirectional edge-end walk using explicit mip-0 `textureSampleLevel`.
    let tangent_step = select(vec2<f32>(0.0, dt.y), vec2<f32>(dt.x, 0.0), is_horz);
    var uv1 = edge_uv - tangent_step;
    var uv2 = edge_uv + tangent_step;
    var luma_end1 = textureSampleLevel(ldr_tex, lin_sampler, uv1, 0.0).a - luma_local_avg;
    var luma_end2 = textureSampleLevel(ldr_tex, lin_sampler, uv2, 0.0).a - luma_local_avg;
    var reached1 = abs(luma_end1) >= grad_scaled;
    var reached2 = abs(luma_end2) >= grad_scaled;

    for (var i: u32 = 1u; i < 8u; i = i + 1u) {
        if reached1 && reached2 {
            break;
        }
        let jump = tangent_step * STEP_SIZES[i];
        if !reached1 {
            uv1 -= jump;
            luma_end1 = textureSampleLevel(ldr_tex, lin_sampler, uv1, 0.0).a - luma_local_avg;
            reached1 = abs(luma_end1) >= grad_scaled;
        }
        if !reached2 {
            uv2 += jump;
            luma_end2 = textureSampleLevel(ldr_tex, lin_sampler, uv2, 0.0).a - luma_local_avg;
            reached2 = abs(luma_end2) >= grad_scaled;
        }
    }

    let dist1 = select(uv.y - uv1.y, uv.x - uv1.x, is_horz);
    let dist2 = select(uv2.y - uv.y, uv2.x - uv.x, is_horz);
    let is_dir1 = dist1 < dist2;
    let dist_min = min(dist1, dist2);
    let span = max(dist1 + dist2, 1e-5);

    let luma_end_near = select(luma_end2, luma_end1, is_dir1);
    let is_luma_m_smaller = luma_m < luma_local_avg;
    let good_span = (luma_end_near < 0.0) != is_luma_m_smaller;
    let edge_offset = select(0.0, 0.5 - dist_min / span, good_span);

    let final_offset = max(edge_offset, subpix_final);
    var final_uv = uv;
    if is_horz {
        final_uv.y += final_offset * step_len;
    } else {
        final_uv.x += final_offset * step_len;
    }

    let aa_rgb = textureSampleLevel(ldr_tex, lin_sampler, final_uv, 0.0).rgb;
    return vec4<f32>(aa_rgb, 1.0);
}
"#;

impl EffectComposer {
    /// Returns `true` when the final bloom upsample (`bloom_mips[1] -> bloom_mips[0]`) can be
    /// fused into the tone-mapping composite pass.
    ///
    /// Skipped when `bloom.skipped > 0` (TAA upscaling), where `bloom_mips[0]` is already at most
    /// quarter-resolution of the output and the standalone upsample pass is cheaper than 4 extra
    /// taps per full-resolution output pixel.
    #[inline]
    pub(super) fn can_fuse_bloom_composite(&self, run_bloom: bool, run_lens_flare: bool) -> bool {
        run_bloom
            && !run_lens_flare
            && self
                .attachments
                .bloom
                .as_ref()
                .is_some_and(|b| b.skipped == 0 && b.bloom_mips.len() >= 2)
    }

    /// Encodes all bloom upsample passes *except* the final `level 1 -> 0` pass, which is fused
    /// into the tone-mapping composite pass.
    pub(super) fn encode_bloom_upsample_fused(&self, encoder: &mut wgpu::CommandEncoder) {
        let Some(bloom_att) = &self.attachments.bloom else {
            return;
        };
        let mip_count = bloom_att.bloom_mips.len();
        for level in (2..mip_count).rev() {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("relic-bloom-upsample-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &bloom_att.bloom_mips[level - 1].view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: self.sub_timestamps("bloom", "bloom:up"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.bloom_upsample_pipeline);
            pass.set_bind_group(0, &bloom_att.bloom_up_bgs[level], &[]);
            pass.draw(0..3, 0..1);
        }
    }

    fn active_fused_composite_pipelines_mut(
        &mut self,
        device: &wgpu::Device,
    ) -> &mut FusedCompositePipelines {
        let cache = self.pipeline_cache.as_ref();
        if self.hdr_target.samples() > 1 {
            self.fused_composite_msaa
                .get_or_insert_with(|| FusedCompositePipelines::new_with_cache(device, true, cache))
        } else {
            self.fused_composite_1x.get_or_insert_with(|| {
                FusedCompositePipelines::new_with_cache(device, false, cache)
            })
        }
    }

    pub(super) fn ensure_fused_composite_bg(&mut self, device: &wgpu::Device) {
        let cur_color = self.scene_color_view().clone();
        if let Some(cache) = &mut self.attachments.fused_composite_bg {
            if cache.color_view == cur_color {
                return;
            }
            if let Some((alt_v, alt_bg)) = cache.alt.take()
                && alt_v == cur_color
            {
                let old_v = std::mem::replace(&mut cache.color_view, alt_v);
                let old_bg = std::mem::replace(&mut cache.bg, alt_bg);
                cache.alt = Some((old_v, old_bg));
                return;
            }
        }
        let multisampled = self.hdr_target.samples() > 1;
        let pcache = self.pipeline_cache.as_ref();
        if multisampled && self.fused_composite_msaa.is_none() {
            self.fused_composite_msaa = Some(FusedCompositePipelines::new_with_cache(
                device, true, pcache,
            ));
        } else if !multisampled && self.fused_composite_1x.is_none() {
            self.fused_composite_1x = Some(FusedCompositePipelines::new_with_cache(
                device, false, pcache,
            ));
        }
        let bgl = if multisampled {
            &self
                .fused_composite_msaa
                .as_ref()
                .unwrap_or_else(|| unreachable!())
                .bgl
        } else {
            &self
                .fused_composite_1x
                .as_ref()
                .unwrap_or_else(|| unreachable!())
                .bgl
        };
        let (ao_view, ao_depth_view) = if let Some(v) = &self.attachments.vbgi {
            (&v.gi_view, &v.norm_view)
        } else if let Some(s) = &self.attachments.ssao {
            (&s.ao_blur_view, &s.ao_raw_view)
        } else {
            (
                &self.attachments.dummy_ao_view,
                &self.attachments.dummy_ao_view,
            )
        };
        let bloom_mip0 = self
            .attachments
            .bloom
            .as_ref()
            .and_then(|b| b.bloom_mips.first())
            .map_or(&self.attachments.dummy_bloom_view, |m| &m.view);
        let bloom_mip1 = self
            .attachments
            .bloom
            .as_ref()
            .and_then(|b| b.bloom_mips.get(1))
            .map_or(&self.attachments.dummy_bloom_view, |m| &m.view);
        let hdr_depth = self
            .hdr_target
            .depth_view()
            .unwrap_or_else(|| unreachable!());
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-fused-composite-bg"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.fused_composite_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&cur_color),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(ao_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(bloom_mip0),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(ao_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(hdr_depth),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(bloom_mip1),
                },
            ],
        });
        if self.attachments.fused_composite_bg.is_none() {
            self.attachments.fused_composite_bg = Some(FusedCompositeBgCache {
                color_view: cur_color,
                bg,
                alt: None,
            });
        } else if let Some(cache) = &mut self.attachments.fused_composite_bg {
            let old_v = std::mem::replace(&mut cache.color_view, cur_color);
            let old_bg = std::mem::replace(&mut cache.bg, bg);
            cache.alt = Some((old_v, old_bg));
        }
    }

    /// Uploads uniforms and encodes Stage 3 (tone-mapping composite), using the fused
    /// bloom-upsample + tone-mapping path when `fuse_bloom` is `true` and falling back cleanly
    /// to the unfused composite otherwise.
    #[expect(
        clippy::too_many_arguments,
        reason = "forwards device, queue, encoder, optional staging belt, uniforms, pipeline key, fusion toggle, and target view/format"
    )]
    pub(super) fn encode_stage3_composite(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
        comp_u: CompositeUniforms,
        comp_key: CompositeKey,
        fuse_bloom: bool,
        last_upsample_weight: f32,
        stage3_view: &wgpu::TextureView,
        composite_dst_format: wgpu::TextureFormat,
    ) {
        if fuse_bloom {
            self.encode_fused_composite(
                device,
                queue,
                encoder,
                belt,
                comp_u,
                comp_key,
                last_upsample_weight,
                stage3_view,
                composite_dst_format,
            );
            return;
        }
        crate::upload::write_buffer_maybe_belt(
            queue,
            encoder,
            belt,
            &self.composite_uniform_buf,
            0,
            bytemuck::bytes_of(&comp_u),
        );
        let _ = self.active_composite_pipelines_mut(device).pipeline_for(
            device,
            composite_dst_format,
            comp_key,
        );
        let comp_pipeline = if self.hdr_target.samples() > 1 {
            self.composite_msaa
                .as_ref()
                .and_then(|c| c.get(composite_dst_format, comp_key))
        } else {
            self.composite_1x
                .as_ref()
                .and_then(|c| c.get(composite_dst_format, comp_key))
        };
        if let Some(comp_pipeline) = comp_pipeline {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("relic-composite-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: stage3_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: self.timestamps("tone map"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(comp_pipeline);
            pass.set_bind_group(0, &self.attachments.composite_bg, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    /// Uploads uniforms and encodes the fused bloom-upsample + tone-mapping composite pass.
    #[expect(
        clippy::too_many_arguments,
        reason = "forwards device, queue, encoder, optional staging belt, uniforms, pipeline key, and target view/format"
    )]
    pub(super) fn encode_fused_composite(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
        comp_u: CompositeUniforms,
        comp_key: CompositeKey,
        last_upsample_weight: f32,
        stage3_view: &wgpu::TextureView,
        composite_dst_format: wgpu::TextureFormat,
    ) {
        self.ensure_fused_composite_bg(device);
        let tent_radius = self.config.bloom.radius.clamp(0.1, 3.0);
        let (mip1_w, mip1_h) = self
            .attachments
            .bloom
            .as_ref()
            .and_then(|b| b.bloom_mips.get(1))
            .map_or((1.0_f32, 1.0_f32), |m| {
                (m.width.max(1) as f32, m.height.max(1) as f32)
            });
        let fused_u = FusedCompositeUniforms {
            base: comp_u,
            bloom_up: [
                tent_radius / mip1_w,
                tent_radius / mip1_h,
                last_upsample_weight,
                0.0,
            ],
        };
        crate::upload::write_buffer_maybe_belt(
            queue,
            encoder,
            belt,
            &self.fused_composite_uniform_buf,
            0,
            bytemuck::bytes_of(&fused_u),
        );
        let _ = self
            .active_fused_composite_pipelines_mut(device)
            .pipeline_for(device, composite_dst_format, comp_key);
        let pipeline = if self.hdr_target.samples() > 1 {
            self.fused_composite_msaa
                .as_ref()
                .and_then(|c| c.get(composite_dst_format, comp_key))
        } else {
            self.fused_composite_1x
                .as_ref()
                .and_then(|c| c.get(composite_dst_format, comp_key))
        };
        if let (Some(pipeline), Some(bg_cache)) = (pipeline, &self.attachments.fused_composite_bg) {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("relic-fused-composite-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: stage3_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: self.timestamps("tone map"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bg_cache.bg, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::post::config::{BloomConfig, PostProcessConfig, SsaoConfig, ToneMapping};
    use crate::post::{FXAA_INTERMEDIATE_FORMAT, FilmGrainConfig, VignetteConfig};
    use crate::{
        GpuContext, InstanceData, InstancedMeshPass, OffscreenTarget, SceneLighting, ShadowAtlas,
        TargetFormats,
    };
    use glam::Vec3;
    use relic_core::OrthographicCamera;

    fn psnr_rgba8(a: &[u8], b: &[u8]) -> (f64, u8) {
        assert_eq!(a.len(), b.len());
        let mut mse = 0.0_f64;
        let mut max_diff = 0_u8;
        let mut channels = 0_u64;
        for (ca, cb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()) {
            for k in 0..3 {
                let d = ca[k].abs_diff(cb[k]);
                max_diff = max_diff.max(d);
                mse += f64::from(d) * f64::from(d);
                channels += 1;
            }
        }
        if mse == 0.0 {
            return (f64::INFINITY, 0);
        }
        mse /= channels as f64;
        let psnr = 10.0 * (255.0_f64 * 255.0 / mse).log10();
        (psnr, max_diff)
    }

    #[test]
    fn fused_composite_uniforms_are_128_bytes_and_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<FusedCompositeUniforms>(), 128);
        assert_eq!(std::mem::size_of::<FusedCompositeUniforms>() % 16, 0);
    }

    #[test]
    fn fused_bloom_composite_and_gather_fxaa_match_unfused_reference_above_55db_psnr() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (256_u32, 256_u32);
        let out_fmt = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let out_fused = OffscreenTarget::new(&gpu.device, w, h, out_fmt);
        let out_ref = OffscreenTarget::new(&gpu.device, w, h, out_fmt);

        let cam = OrthographicCamera::new(2.0, 1.0, 0.1, 20.0)
            .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);

        let cfg = PostProcessConfig::default()
            .without_ssao()
            .with_bloom(
                BloomConfig::default()
                    .with_threshold(0.85)
                    .with_intensity(0.55)
                    .with_radius(0.85),
            )
            .with_tone_mapping(ToneMapping::Aces)
            .with_fxaa(true);

        let mut composer = EffectComposer::with_config(&gpu.device, w, h, 4, cfg);
        let mut spheres =
            InstancedMeshPass::spheres(&gpu.device, composer.hdr_formats(), 24, 32, 4);
        let mut atlas = ShadowAtlas::with_size(&gpu.device, 64);
        atlas.ensure_initialized(&gpu.queue);
        let hdr_lighting = SceneLighting::default().with_hdr_output(true);
        let instances = [
            InstanceData::sphere(Vec3::new(-0.35, 0.15, 0.0), 0.24, [10.0, 7.0, 3.0])
                .emissive()
                .unfogged(),
            InstanceData::sphere(Vec3::new(0.40, -0.20, 0.0), 0.30, [0.4, 0.6, 0.95]),
            InstanceData::sphere(Vec3::new(0.0, -0.55, 0.2), 0.18, [2.5, 8.0, 6.0])
                .emissive()
                .unfogged(),
        ];
        spheres.upload_lit(
            &gpu.device,
            &gpu.queue,
            &cam,
            &hdr_lighting,
            atlas.dummy_view(),
            atlas.sampler(),
            &instances,
        );

        // Render HDR scene once.
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = composer.begin_hdr(&mut enc, wgpu::Color::BLACK);
            spheres.draw(&mut pass);
        }
        // Encode fused PostFX into `out_fused`.
        composer.encode_post(&gpu.device, &gpu.queue, &mut enc, &cam, &out_fused);
        gpu.queue.submit([enc.finish()]);
        let fused_rgba = out_fused
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("read fused");

        // Now render unfused reference (full bloom upsample + regular composite + reference FXAA).
        let mut ref_composer = EffectComposer::with_config(&gpu.device, w, h, 4, cfg);
        // Swap FXAA shader to reference 9-tap FXAA for a strict end-to-end comparison.
        ref_composer.fxaa_shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("ref-fxaa-shader"),
                source: wgpu::ShaderSource::Wgsl(fxaa_shader_source(false).into()),
            });
        ref_composer.fxaa_pipelines.clear();

        let mut enc_ref = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = ref_composer.begin_hdr(&mut enc_ref, wgpu::Color::BLACK);
            spheres.draw(&mut pass);
        }
        ref_composer.ensure_bloom_attachments(&gpu.device);
        ref_composer.ensure_fxaa_attachments(&gpu.device);
        ref_composer.ensure_composite_bg(&gpu.device);
        ref_composer.encode_bloom_downsample(
            &gpu.queue,
            &mut enc_ref,
            None,
            cfg.bloom.threshold,
            cfg.bloom.knee,
            super::super::MAX_BLOOM_MIPS,
        );
        ref_composer.encode_bloom_upsample(&mut enc_ref);
        let comp_u = CompositeUniforms::new(&cfg, false, true, true);
        let comp_key = CompositeKey::new(&cfg, false, true, true);
        let ldr_view = ref_composer
            .attachments
            .fxaa
            .as_ref()
            .expect("fxaa ldr")
            .fxaa_ldr_view
            .clone();
        ref_composer.encode_stage3_composite(
            &gpu.device,
            &gpu.queue,
            &mut enc_ref,
            None,
            comp_u,
            comp_key,
            false,
            cfg.bloom.radius,
            &ldr_view,
            FXAA_INTERMEDIATE_FORMAT,
        );
        ref_composer.ensure_fxaa_pipeline(&gpu.device, out_fmt.color);
        let fxaa_u = super::super::FxaaUniforms {
            texel_size: [1.0 / w as f32, 1.0 / h as f32, w as f32, h as f32],
        };
        gpu.queue.write_buffer(
            &ref_composer.fxaa_uniform_buf,
            0,
            bytemuck::bytes_of(&fxaa_u),
        );
        {
            let mut pass = enc_ref.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ref-fxaa-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: out_ref.resolve_view(),
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&ref_composer.fxaa_pipelines[&out_fmt.color]);
            pass.set_bind_group(
                0,
                &ref_composer
                    .attachments
                    .fxaa
                    .as_ref()
                    .expect("fxaa")
                    .fxaa_bg,
                &[],
            );
            pass.draw(0..3, 0..1);
        }
        gpu.queue.submit([enc_ref.finish()]);
        let ref_rgba = out_ref
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("read ref");

        let (psnr, max_diff) = psnr_rgba8(&fused_rgba, &ref_rgba);
        assert!(
            psnr > 55.0,
            "fused bloom+tonemap + gather FXAA PSNR={psnr:.2} dB (max_diff={max_diff}) must exceed 55 dB"
        );
    }

    #[test]
    fn fused_composite_variants_and_gather_fxaa_compile_under_empty_features() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        // Verify gather FXAA compiles cleanly.
        let fxaa_shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("test-fxaa-gather-shader"),
                source: wgpu::ShaderSource::Wgsl(FXAA_GATHER_WGSL.into()),
            });
        let fxaa_bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("test-fxaa-bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    sampled_texture_entry(2),
                ],
            });
        let fxaa_pl = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("test-fxaa-pl"),
                bind_group_layouts: &[Some(&fxaa_bgl)],
                immediate_size: 0,
            });
        let _ = create_fullscreen_pipeline(
            &gpu.device,
            "test-fxaa-gather-pipeline",
            &fxaa_pl,
            &fxaa_shader,
            "fs_fxaa",
            FXAA_INTERMEDIATE_FORMAT,
            None,
        );

        // Verify all fused bloom+tonemap composite variants transform and compile cleanly.
        let ao_configs = [
            (false, SsaoConfig::disabled()),
            (true, SsaoConfig::default().with_multi_bounce(true)),
            (true, SsaoConfig::default().with_half_res(true)),
            (true, SsaoConfig::default().with_vbgi(true)),
            (
                true,
                SsaoConfig::default().with_vbgi(true).with_half_res(true),
            ),
        ];
        let tonemappers = [
            ToneMapping::None,
            ToneMapping::Reinhard,
            ToneMapping::Aces,
            ToneMapping::AgX,
            ToneMapping::PbrNeutral,
        ];
        for msaa in [false, true] {
            let mut pipes = FusedCompositePipelines::new(&gpu.device, msaa);
            for (apply_ao, ssao) in ao_configs {
                for tm in tonemappers {
                    let cfg = PostProcessConfig::new()
                        .with_ssao(ssao)
                        .with_tone_mapping(tm)
                        .with_vignette(VignetteConfig::new())
                        .with_film_grain(FilmGrainConfig::new());
                    let key = CompositeKey::new(&cfg, apply_ao, true, !msaa);
                    let wgsl = build_fused_composite_wgsl(key, msaa);
                    assert!(wgsl.contains("bloom_mip1_tex"));
                    assert!(wgsl.contains("u.bloom_up"));
                    let _ = pipes.pipeline_for(&gpu.device, FXAA_INTERMEDIATE_FORMAT, key);
                    assert!(pipes.get(FXAA_INTERMEDIATE_FORMAT, key).is_some());
                }
            }
        }
    }
}
