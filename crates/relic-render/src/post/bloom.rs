//! The sizes, attachments, and encoding of [`super::EffectComposer`]'s dual-filter HDR bloom
//! pyramid, and the wide prefilter that starts it below half the image it reads.
//!
//! Bloom reads the HDR image that reaches the composite: the scene, or the TAA resolve's
//! output. Its pyramid halves that image's size level by level ([`MAX_BLOOM_MIPS`] levels at
//! most). While TAA upscales, that image is the output, larger than the scene the frame
//! rendered; the pyramid then keeps only the levels no larger than half the scene's size, as
//! when the scene renders at that size without upscaling, and its first level is filtered
//! straight from the output with [`BLOOM_WIDE_PREFILTER_WGSL`].

use bytemuck::{Pod, Zeroable};

use super::shaders::{BLOOM_F16_WGSL, BLOOM_WGSL, BLOOM_WIDE_PREFILTER_F16_WGSL};
use super::{EffectComposer, MAX_BLOOM_MIPS, create_fullscreen_pipeline_cached};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct BloomPassUniforms {
    /// `[src_inv_w, src_inv_h, threshold, knee]`.
    pub(super) texel_threshold: [f32; 4],
    /// `[tent_radius, upsample_weight, wide_steps, 0.0]`.
    pub(super) params: [f32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BloomUniformKey {
    source: (u32, u32),
    threshold_bits: u32,
    knee_bits: u32,
    tent_radius_bits: u32,
    upsample_weight_bits: u32,
    skipped: u32,
}

#[derive(Debug)]
pub(super) struct BloomMip {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) view: wgpu::TextureView,
}

#[derive(Debug)]
pub(super) struct BloomAttachments {
    pub(super) _pyramid_tex: wgpu::Texture,
    pub(super) bloom_mips: Vec<BloomMip>,
    /// Finest levels of the full pyramid left out because they exceed half the scene's size;
    /// `0` unless TAA upscales.
    pub(super) skipped: u32,
    pub(super) uploaded_key: Option<BloomUniformKey>,
    pub(super) down0_src: wgpu::TextureView,
    pub(super) down0_alt: Option<(wgpu::TextureView, wgpu::BindGroup)>,
    pub(super) bloom_down_bgs: Vec<wgpu::BindGroup>,
    pub(super) bloom_up_bgs: Vec<wgpu::BindGroup>,
}

/// The levels of the bloom pyramid over a `source`-sized image whose scene rendered at
/// `scene` size: each half the size of the one before, from half the source size down to
/// `1 × 1` or [`MAX_BLOOM_MIPS`] levels, less the leading levels larger than half the scene's
/// size (at least one level is kept). Returns the sizes kept and how many were left out.
pub(super) fn bloom_levels(source: (u32, u32), scene: (u32, u32)) -> (Vec<(u32, u32)>, u32) {
    let mut levels = Vec::with_capacity(MAX_BLOOM_MIPS);
    let (mut w, mut h) = ((source.0 / 2).max(1), (source.1 / 2).max(1));
    for _ in 0..MAX_BLOOM_MIPS {
        levels.push((w, h));
        if w == 1 && h == 1 {
            break;
        }
        (w, h) = ((w / 2).max(1), (h / 2).max(1));
    }
    let limit = (scene.0.div_ceil(2), scene.1.div_ceil(2));
    let skipped = levels
        .iter()
        .take(levels.len() - 1)
        .take_while(|(w, h)| *w > limit.0 || *h > limit.1)
        .count();
    levels.drain(..skipped);
    (levels, skipped as u32)
}

/// How the composite and the last upsample weigh a pyramid that left out its `skipped` finest
/// levels, for the upsample weight `weight` between levels.
pub(super) fn skipped_level_weights(weight: f32, skipped: u32) -> (f32, f32) {
    if skipped == 0 {
        return (weight, 1.0);
    }
    let gain = (0..=skipped).map(|i| weight.powi(i as i32)).sum::<f32>();
    let kept = weight.powi(skipped as i32);
    (weight * kept / gain, gain)
}

/// Texels of the full pyramid's first level per axis of a first level kept after `skipped`
/// levels were left out.
pub(super) fn wide_prefilter_steps(skipped: u32) -> u32 {
    1_u32 << skipped.min(8)
}

/// Wide prefilter for pyramids starting more than twice below their source (`skipped >= 1`).
/// Specializes the common `n == 2` (`skipped == 1`, 50% and 67% TAA upscaling) case to evaluate
/// the 13 unique Dual-Kawase taps once instead of 20 redundant taps in a nested loop.
pub(super) const BLOOM_WIDE_PREFILTER_WGSL: &str = r#"
fn karis_mix5(c: vec4<f32>, k0: vec4<f32>, k1: vec4<f32>, k2: vec4<f32>, k3: vec4<f32>) -> vec3<f32> {
    let acc = c * 0.5 + (k0 + k1 + k2 + k3) * 0.125;
    return max(acc.rgb / max(acc.w, 1e-5), vec3<f32>(0.0));
}

fn prefilter_at(uv: vec2<f32>, dt: vec2<f32>, tp: ThresholdParams) -> vec3<f32> {
    let r_c = textureSampleLevel(src_tex, lin_sampler, uv, 0.0).rgb;
    let r_0 = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-dt.x, -dt.y), 0.0).rgb;
    let r_1 = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( dt.x, -dt.y), 0.0).rgb;
    let r_2 = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-dt.x,  dt.y), 0.0).rgb;
    let r_3 = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( dt.x,  dt.y), 0.0).rgb;
    return karis_mix5(
        prefilter_weighted(r_c, tp),
        prefilter_weighted(r_0, tp),
        prefilter_weighted(r_1, tp),
        prefilter_weighted(r_2, tp),
        prefilter_weighted(r_3, tp),
    );
}

@fragment
fn fs_bloom_prefilter_wide(in: FsOut) -> @location(0) vec4<f32> {
    let dt = u.texel_threshold.xy;
    let tp = make_threshold_params(u.texel_threshold.z, u.texel_threshold.w);
    let n = max(i32(u.params.z), 1);
    if n == 2 {
        let uv = in.uv;
        let dt2 = dt * 2.0;
        // Evaluate in top and bottom strips so only the shared middle row (`a01, a11, a21`) stays
        // live across both halves (cutting peak live registers from ~91 scalars down to ~28).
        let a01 = prefilter_weighted(textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-dt2.x, 0.0), 0.0).rgb, tp);
        let a11 = prefilter_weighted(textureSampleLevel(src_tex, lin_sampler, uv, 0.0).rgb, tp);
        let a21 = prefilter_weighted(textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( dt2.x, 0.0), 0.0).rgb, tp);

        let a00 = prefilter_weighted(textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-dt2.x, -dt2.y), 0.0).rgb, tp);
        let a10 = prefilter_weighted(textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(   0.0, -dt2.y), 0.0).rgb, tp);
        let a20 = prefilter_weighted(textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( dt2.x, -dt2.y), 0.0).rgb, tp);
        let b00 = prefilter_weighted(textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-dt.x, -dt.y), 0.0).rgb, tp);
        let b10 = prefilter_weighted(textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( dt.x, -dt.y), 0.0).rgb, tp);
        let top_sum = karis_mix5(b00, a00, a10, a01, a11) + karis_mix5(b10, a10, a20, a11, a21);

        let a02 = prefilter_weighted(textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-dt2.x, dt2.y), 0.0).rgb, tp);
        let a12 = prefilter_weighted(textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(   0.0, dt2.y), 0.0).rgb, tp);
        let a22 = prefilter_weighted(textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( dt2.x, dt2.y), 0.0).rgb, tp);
        let b01 = prefilter_weighted(textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-dt.x, dt.y), 0.0).rgb, tp);
        let b11 = prefilter_weighted(textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( dt.x, dt.y), 0.0).rgb, tp);
        let bot_sum = karis_mix5(b01, a01, a11, a02, a12) + karis_mix5(b11, a11, a21, a12, a22);

        return vec4<f32>((top_sum + bot_sum) * 0.25, 1.0);
    }

    let first = 2.0 * dt;
    let corner = in.uv - 0.5 * f32(n) * first;
    var sum = vec3<f32>(0.0);
    for (var y = 0; y < n; y = y + 1) {
        for (var x = 0; x < n; x = x + 1) {
            sum = sum + prefilter_at(corner + (vec2<f32>(f32(x), f32(y)) + 0.5) * first, dt, tp);
        }
    }
    return vec4<f32>(sum / f32(n * n), 1.0);
}
"#;

/// Compiles the prefilter of [`BLOOM_WIDE_PREFILTER_WGSL`] against the bloom bind group layout.
pub(super) fn wide_prefilter_pipeline(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    hdr_format: wgpu::TextureFormat,
    cache: Option<&wgpu::PipelineCache>,
) -> wgpu::RenderPipeline {
    let wgsl = if crate::context::supports_shader_f16(device) {
        format!("{BLOOM_F16_WGSL}\n{BLOOM_WIDE_PREFILTER_F16_WGSL}")
    } else {
        format!("{BLOOM_WGSL}\n{BLOOM_WIDE_PREFILTER_WGSL}")
    };
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("relic-bloom-wide-prefilter-shader"),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-bloom-wide-prefilter-pl"),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    create_fullscreen_pipeline_cached(
        device,
        "relic-bloom-wide-prefilter-pipeline",
        &layout,
        &shader,
        "fs_bloom_prefilter_wide",
        hdr_format,
        None,
        cache,
    )
}

impl EffectComposer {
    pub(super) fn ensure_bloom_attachments(&mut self, device: &wgpu::Device) {
        let cur_src = self.scene_color_view().clone();
        if let Some(bloom_att) = &mut self.attachments.bloom {
            if bloom_att.down0_src != cur_src && !bloom_att.bloom_down_bgs.is_empty() {
                if let Some((alt_v, alt_bg)) = bloom_att.down0_alt.take()
                    && alt_v == cur_src
                {
                    let old_v = std::mem::replace(&mut bloom_att.down0_src, alt_v);
                    let old_bg = std::mem::replace(&mut bloom_att.bloom_down_bgs[0], alt_bg);
                    bloom_att.down0_alt = Some((old_v, old_bg));
                } else {
                    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("relic-bloom-down-bg"),
                        layout: &self.bloom_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: self.bloom_down_ubos[0].as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(&cur_src),
                            },
                        ],
                    });
                    let old_v = std::mem::replace(&mut bloom_att.down0_src, cur_src);
                    let old_bg = std::mem::replace(&mut bloom_att.bloom_down_bgs[0], bg);
                    bloom_att.down0_alt = Some((old_v, old_bg));
                }
            }
            return;
        }
        let scene = (self.hdr_target.width(), self.hdr_target.height());
        let (levels, skipped) = bloom_levels(self.scene_color_size(), scene);
        let hdr_format = self.hdr_format();
        if skipped > 0 {
            self.bloom_wide_prefilter_pipeline.get_or_init(|| {
                wide_prefilter_pipeline(
                    device,
                    &self.bloom_bgl,
                    hdr_format,
                    self.pipeline_cache.as_ref(),
                )
            });
        }
        let (base_w, base_h) = levels.first().copied().unwrap_or((1, 1));
        let pyramid_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-bloom-pyramid"),
            size: wgpu::Extent3d {
                width: base_w.max(1),
                height: base_h.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: levels.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: hdr_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let mut bloom_mips = Vec::with_capacity(levels.len());
        for (level, (mw, mh)) in levels.into_iter().enumerate() {
            let view = pyramid_tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some("relic-bloom-mip"),
                base_mip_level: level as u32,
                mip_level_count: Some(1),
                ..Default::default()
            });
            bloom_mips.push(BloomMip {
                width: mw,
                height: mh,
                view,
            });
        }

        let mut bloom_down_bgs = Vec::with_capacity(bloom_mips.len());
        for level in 0..bloom_mips.len() {
            let src_view = if level == 0 {
                self.scene_color_view()
            } else {
                &bloom_mips[level - 1].view
            };
            bloom_down_bgs.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-bloom-down-bg"),
                layout: &self.bloom_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.bloom_down_ubos[level].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(src_view),
                    },
                ],
            }));
        }

        let mut bloom_up_bgs = Vec::with_capacity(bloom_mips.len());
        for (level, mip) in bloom_mips.iter().enumerate() {
            bloom_up_bgs.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-bloom-up-bg"),
                layout: &self.bloom_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.bloom_up_ubos[level].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&mip.view),
                    },
                ],
            }));
        }

        self.attachments.bloom = Some(BloomAttachments {
            _pyramid_tex: pyramid_tex,
            bloom_mips,
            skipped,
            uploaded_key: None,
            down0_src: cur_src,
            down0_alt: None,
            bloom_down_bgs,
            bloom_up_bgs,
        });
        #[cfg(feature = "lens-flare")]
        if let Some(stage) = &mut self.lazy.lens_flare {
            stage.release();
        }
        self.attachments.composite_bg_dirty = true;
    }

    pub(super) fn encode_bloom_downsample(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        mut belt: Option<&mut crate::upload::StagingBelt>,
        threshold: f32,
        knee: f32,
        max_levels: usize,
    ) {
        let source_size = self.scene_color_size();
        let threshold = threshold.max(0.0);
        let knee = knee.max(1e-4);
        let tent_radius = self.config.bloom.radius.clamp(0.1, 3.0);
        let upsample_weight = self.config.bloom.radius.clamp(0.05, 1.5);

        if let Some(bloom_att) = &mut self.attachments.bloom {
            let mip_count = bloom_att.bloom_mips.len();
            let skipped = bloom_att.skipped;
            let (last_upsample_weight, _) = skipped_level_weights(upsample_weight, skipped);
            let wide_on = self.bloom_wide_prefilter_pipeline.get().is_some() && skipped > 0;
            let key = BloomUniformKey {
                source: source_size,
                threshold_bits: threshold.to_bits(),
                knee_bits: knee.to_bits(),
                tent_radius_bits: tent_radius.to_bits(),
                upsample_weight_bits: upsample_weight.to_bits(),
                skipped,
            };
            if bloom_att.uploaded_key != Some(key) {
                for level in 0..mip_count {
                    let (src_w, src_h) = if level == 0 {
                        (source_size.0 as f32, source_size.1 as f32)
                    } else {
                        let prev = &bloom_att.bloom_mips[level - 1];
                        (prev.width as f32, prev.height as f32)
                    };
                    let mut down_u = BloomPassUniforms {
                        texel_threshold: [1.0 / src_w, 1.0 / src_h, threshold, knee],
                        params: [tent_radius, 1.0, 0.0, 0.0],
                    };
                    if level == 0 && wide_on {
                        down_u.params[2] = wide_prefilter_steps(skipped) as f32;
                    }
                    crate::upload::write_buffer_maybe_belt(
                        queue,
                        encoder,
                        belt.as_deref_mut(),
                        &self.bloom_down_ubos[level],
                        0,
                        bytemuck::bytes_of(&down_u),
                    );
                }
                for level in (1..mip_count).rev() {
                    let src_mip = &bloom_att.bloom_mips[level];
                    let up_u = BloomPassUniforms {
                        texel_threshold: [
                            1.0 / (src_mip.width as f32),
                            1.0 / (src_mip.height as f32),
                            0.0,
                            0.0,
                        ],
                        params: [
                            tent_radius,
                            if level == 1 {
                                last_upsample_weight
                            } else {
                                upsample_weight
                            },
                            0.0,
                            0.0,
                        ],
                    };
                    crate::upload::write_buffer_maybe_belt(
                        queue,
                        encoder,
                        belt.as_deref_mut(),
                        &self.bloom_up_ubos[level],
                        0,
                        bytemuck::bytes_of(&up_u),
                    );
                }
                bloom_att.uploaded_key = Some(key);
            }
        }

        let Some(bloom_att) = &self.attachments.bloom else {
            return;
        };
        let down_levels = bloom_att.bloom_mips.len().min(max_levels);
        let wide_prefilter = self
            .bloom_wide_prefilter_pipeline
            .get()
            .filter(|_| bloom_att.skipped > 0);

        for level in 0..down_levels {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("relic-bloom-downsample-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &bloom_att.bloom_mips[level].view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: self.sub_timestamps(
                    "bloom",
                    if level == 0 {
                        "bloom:prefilter"
                    } else {
                        "bloom:down"
                    },
                ),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if level == 0 {
                pass.set_pipeline(wide_prefilter.unwrap_or(&self.bloom_prefilter_pipeline));
            } else {
                pass.set_pipeline(&self.bloom_downsample_pipeline);
            }
            pass.set_bind_group(0, &bloom_att.bloom_down_bgs[level], &[]);
            pass.draw(0..3, 0..1);
        }
    }

    pub(super) fn encode_bloom_upsample(&self, encoder: &mut wgpu::CommandEncoder) {
        let Some(bloom_att) = &self.attachments.bloom else {
            return;
        };
        let mip_count = bloom_att.bloom_mips.len();
        for level in (1..mip_count).rev() {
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

    /// Tent-upsamples `bloom_mips[2] -> bloom_mips[1] -> bloom_mips[0]` with cleared destinations
    /// (used when lens flare runs at 1/8 resolution with bloom disabled).
    #[cfg(feature = "lens-flare")]
    pub(super) fn encode_bloom_upsample_from_level2_replace(
        &self,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        let Some(bloom_att) = &self.attachments.bloom else {
            return;
        };
        if bloom_att.bloom_mips.len() < 3 {
            return;
        }
        for level in [2_usize, 1_usize] {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("relic-lens-flare-upsample-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &bloom_att.bloom_mips[level - 1].view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: self.sub_timestamps("lens flare", "lens flare:up"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.bloom_upsample_pipeline);
            pass.set_bind_group(0, &bloom_att.bloom_up_bgs[level], &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pyramid_halves_its_source_and_skips_levels_larger_than_half_the_scene() {
        let (levels, skipped) = bloom_levels((2560, 1440), (2560, 1440));
        assert_eq!(skipped, 0);
        assert_eq!(
            levels,
            [(1280, 720), (640, 360), (320, 180), (160, 90), (80, 45)]
        );
        let (levels, skipped) = bloom_levels((2560, 1440), (1280, 720));
        assert_eq!(skipped, 1);
        assert_eq!(levels, [(640, 360), (320, 180), (160, 90), (80, 45)]);
        assert_eq!(bloom_levels((2560, 1440), (1715, 965)).1, 1);
        let (levels, skipped) = bloom_levels((2560, 1440), (640, 360));
        assert_eq!((levels[0], skipped), ((320, 180), 2));
        let (levels, skipped) = bloom_levels((4, 4), (1, 1));
        assert_eq!((levels.as_slice(), skipped), (&[(1, 1)][..], 1));
    }

    #[test]
    fn the_first_kept_level_carries_the_weight_of_the_levels_left_out() {
        assert_eq!(skipped_level_weights(0.85, 0), (0.85, 1.0));
        for skipped in 1..=3 {
            let w = 0.85_f32;
            let (last, gain) = skipped_level_weights(w, skipped);
            let first: f32 = (0..=skipped).map(|i| w.powi(i as i32)).sum();
            assert!((gain - first).abs() < 1e-6);
            let next = gain * last;
            assert!(
                (next - w.powi(skipped as i32 + 1)).abs() < 1e-6,
                "{skipped}"
            );
        }
    }

    #[test]
    fn a_kept_level_covers_two_to_the_skipped_first_level_texels_per_axis() {
        assert_eq!(wide_prefilter_steps(0), 1);
        assert_eq!(wide_prefilter_steps(1), 2);
        assert_eq!(wide_prefilter_steps(2), 4);
    }
}
