//! Mips of an equirectangular image in which every texel is the average over its solid angle.
//!
//! The rows of such an image shrink toward the poles. A plain box filter counts them alike, so a
//! sun straight above would gain several times its light.

use std::f32::consts::PI;
use std::sync::OnceLock;

use super::{IBL_FORMAT, create_fullscreen_ibl_pipeline};
use crate::texture::{BOX_SHARE_WGSL, sampled_texture_entry};

/// Taps along each axis of a source cube texel, each of which averages its part of the texel.
pub(super) const PROJECTION_TAPS: u32 = 4;

/// Draws the next coarser level (after [`BOX_SHARE_WGSL`]).
const HALVE_EQUIRECT_WGSL: &str = r#"
const PI: f32 = 3.14159265359;

@group(0) @binding(0) var finer: texture_2d<f32>;

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
}

// Solid angle, up to a factor, of the part of row `t` of `s` that lies in row `i` of `d`: the
// difference of the cosines of its edges, as a product that stays exact in narrow rows.
fn row_weight(i: u32, t: u32, s: u32, d: u32) -> f32 {
    let lo = max(i * s, t * d);
    let hi = min((i + 1u) * s, (t + 1u) * d);
    if hi <= lo {
        return 0.0;
    }
    let half_angle = 0.5 * PI / f32(s * d);
    return sin(f32(lo + hi) * half_angle) * sin(f32(hi - lo) * half_angle);
}

@fragment
fn fs_halve(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let s = textureDimensions(finer);
    let d = max(s / 2u, vec2<u32>(1u));
    let i = vec2<u32>(position.xy);
    let first = i * s / d;
    // Summing differences to one texel keeps a constant image exactly constant.
    let base = textureLoad(finer, first, 0).rgb;
    var sum = vec3<f32>(0.0);
    var total = 0.0;
    for (var ky = 0u; ky < 3u; ky += 1u) {
        let wy = row_weight(i.y, first.y + ky, s.y, d.y);
        for (var kx = 0u; kx < 3u; kx += 1u) {
            let w = wy * share(i.x, first.x + kx, s.x, d.x);
            let texel = min(first + vec2<u32>(kx, ky), s - vec2<u32>(1u));
            sum += w * (textureLoad(finer, texel, 0).rgb - base);
            total += w;
        }
    }
    return vec4<f32>(base + sum / total, 1.0);
}
"#;

/// How many levels of a `width` by `height` image the projection onto a cube with faces
/// `cube_size` texels wide reads, the first included.
pub(super) fn projected_levels(width: u32, height: u32, cube_size: u32) -> u32 {
    // The widest taps are those in the middle of a face.
    let tap = 2.0 / (cube_size * PROJECTION_TAPS) as f32;
    let coarsest = (tap * height as f32 / PI).log2().max(0.0).ceil() as u32;
    (coarsest + 1).min(relic_core::full_mip_level_count(width, height))
}

/// Fills the mips of equirectangular images. Compiles its pipeline for the first image that has
/// any.
#[derive(Debug, Default)]
pub(super) struct EquirectMips {
    pipeline: OnceLock<(wgpu::BindGroupLayout, wgpu::RenderPipeline)>,
}

impl EquirectMips {
    fn pipeline(&self, device: &wgpu::Device) -> &(wgpu::BindGroupLayout, wgpu::RenderPipeline) {
        self.pipeline.get_or_init(|| {
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("relic-ibl-equirect-mips-bgl"),
                entries: &[sampled_texture_entry(0)],
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("relic-ibl-equirect-mips-pl"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("relic-ibl-equirect-mips-shader"),
                source: wgpu::ShaderSource::Wgsl(
                    format!("{BOX_SHARE_WGSL}{HALVE_EQUIRECT_WGSL}").into(),
                ),
            });
            let label = "relic-ibl-equirect-mips-pipeline";
            let pipeline = create_fullscreen_ibl_pipeline(
                device, label, &layout, &shader, "fs_halve", IBL_FORMAT,
            );
            (bgl, pipeline)
        })
    }

    /// Records the passes that fill every level of `image` past the first.
    pub(super) fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        image: &wgpu::Texture,
    ) {
        let level_view = |level| {
            image.create_view(&wgpu::TextureViewDescriptor {
                label: Some("relic-ibl-equirect-level"),
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        for level in 1..image.mip_level_count() {
            let (bgl, pipeline) = self.pipeline(device);
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-ibl-equirect-mips-bg"),
                layout: bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&level_view(level - 1)),
                }],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("relic-ibl-equirect-mips-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &level_view(level),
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
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}
