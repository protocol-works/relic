//! Compute active-tile classification and indirect `16×16` tile-quad rasterization for
//! [`super::outline`] (`--features compute`).
//!
//! Selection outlines typically cover `< 2%` of a `2560×1440` viewport, yet a fullscreen overlay
//! triangle forces fragment execution, vertical `outline_span_tex` neighborhood loops, and `4×`
//! MSAA `depth_tex` reads across all `3.68M` pixels.
//!
//! When compute is supported, [`OutlineTileClassifier`] scans `outline_span_tex` (early in
//! `encode_post`, overlapping SSAO / TAA / Bloom / Tone Mapping on tiled GPUs) and appends only the
//! `16×16` output tiles that both lie within vertical reach of a mask pixel (`span != 0`) and
//! contain at least one exterior pixel (`span != SPAN_BIAS`) into a compact tile list +
//! `DrawIndirectArgs` buffer. The final `outline:overlay` render pass then issues a single
//! `draw_indirect` of `6`-vertex screen-aligned tile quads, shading zero empty tiles while running
//! the exact same `fs_outline` fragment body for bit-identical output.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::context::uniform_entry;
use crate::texture::sampled_texture_entry;

pub(super) const OUTLINE_TILE_SIZE: u32 = 16;

/// Returns `true` when `device` supports storage buffers and compute workgroups for active-tile
/// outline indirect drawing (requires zero storage textures and zero optional `wgpu::Features`).
pub(super) fn supports_outline_tile_compute(device: &wgpu::Device) -> bool {
    crate::supports_compute(device) && device.limits().max_compute_invocations_per_workgroup >= 128
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct OutlineTileUniforms {
    /// `[out_w, out_h, mask_w, mask_h]`.
    pub(super) dims: [u32; 4],
    /// `[search_r, tiles_x, tiles_y, capacity_tiles]`.
    pub(super) params: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<OutlineTileUniforms>() == 32);

/// WGSL vertex shader drawing `16×16` output-pixel quads indexed by `active_tiles[instance_index]`,
/// producing the exact `FsOut { position, uv }` expected by `fs_outline`.
pub(super) const OUTLINE_TILE_VS_WGSL: &str = r#"
struct FsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct OutlineTileUniforms {
    dims: vec4<u32>,
    params: vec4<u32>,
};

@group(1) @binding(0) var<storage, read> active_tiles: array<u32>;
@group(1) @binding(1) var<uniform> u_tile: OutlineTileUniforms;

@vertex
fn vs_outline_tile(
    @builtin(vertex_index) vi: u32,
    @builtin(instance_index) ii: u32,
) -> FsOut {
    let packed = active_tiles[ii];
    let tile_x = (packed & 0xffffu);
    let tile_y = (packed >> 16u);
    let cx = select(0u, 1u, (vi == 1u) || (vi == 4u) || (vi == 5u));
    let cy = select(0u, 1u, (vi >= 2u) && (vi != 4u));
    let px_x = f32(min((tile_x + cx) * 16u, u_tile.dims.x));
    let px_y = f32(min((tile_y + cy) * 16u, u_tile.dims.y));
    let out_dims = vec2<f32>(max(vec2<u32>(u_tile.dims.xy), vec2<u32>(1u)));
    let uv = vec2<f32>(px_x, px_y) / out_dims;
    var out: FsOut;
    out.position = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    out.uv = uv;
    return out;
}
"#;

/// Compute shader classifying `16×16` output tiles against `outline_span_tex`.
/// Expects `const SPAN_BIAS: i32 = 9;` prepended.
pub(super) const OUTLINE_TILE_CLASSIFY_WGSL: &str = r#"
struct OutlineTileUniforms {
    dims: vec4<u32>,
    params: vec4<u32>,
};

struct DrawIndirectArgs {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
};

@group(0) @binding(0) var<uniform> u_tile: OutlineTileUniforms;
@group(0) @binding(1) var outline_span_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> indirect: DrawIndirectArgs;
@group(0) @binding(3) var<storage, read_write> active_tiles: array<u32>;

var<workgroup> wg_flags: atomic<u32>;

@compute @workgroup_size(16, 8, 1)
fn cs_outline_tiles(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    if lidx == 0u {
        atomicStore(&wg_flags, 0u);
    }
    workgroupBarrier();

    let tile_x = wgid.x;
    let tile_y = wgid.y;
    if tile_x < u_tile.params.y && tile_y < u_tile.params.z {
        let out_dims = vec2<f32>(max(vec2<u32>(u_tile.dims.xy), vec2<u32>(1u)));
        let mask_dims = vec2<f32>(max(vec2<u32>(u_tile.dims.zw), vec2<u32>(1u)));
        let max_mask = max(vec2<i32>(u_tile.dims.zw) - vec2<i32>(1), vec2<i32>(0));

        let out_min = vec2<f32>(f32(tile_x * 16u), f32(tile_y * 16u));
        let out_max = vec2<f32>(
            f32(min((tile_x + 1u) * 16u, u_tile.dims.x)),
            f32(min((tile_y + 1u) * 16u, u_tile.dims.y)),
        );
        let core_min = clamp(
            vec2<i32>(floor((out_min / out_dims) * mask_dims)) - vec2<i32>(1, 1),
            vec2<i32>(0),
            max_mask,
        );
        let core_max = clamp(
            vec2<i32>(ceil((out_max / out_dims) * mask_dims)) + vec2<i32>(1, 1),
            vec2<i32>(0),
            max_mask,
        );
        let sr = i32(u_tile.params.x);
        let y_lo = max(core_min.y - sr, 0);
        let y_hi = min(core_max.y + sr, max_mask.y);

        var local_bits: u32 = 0u;
        for (var y: i32 = y_lo + i32(lid.y); y <= y_hi; y = y + 8) {
            let in_core_y = (y >= core_min.y) && (y <= core_max.y);
            for (var x: i32 = core_min.x + i32(lid.x); x <= core_max.x; x = x + 16) {
                let span = i32(textureLoad(outline_span_tex, vec2<i32>(x, y), 0).r * 255.0 + 0.5);
                if span != 0 {
                    local_bits = (local_bits | 1u);
                }
                if in_core_y && (span != SPAN_BIAS) {
                    local_bits = (local_bits | 2u);
                }
            }
        }
        if local_bits != 0u {
            atomicOr(&wg_flags, local_bits);
        }
    }
    workgroupBarrier();

    if lidx == 0u {
        let flags = atomicLoad(&wg_flags);
        if ((flags & 3u) == 3u) {
            let slot = atomicAdd(&indirect.instance_count, 1u);
            if slot < u_tile.params.w {
                active_tiles[slot] = ((tile_y << 16u) | tile_x);
            }
        }
    }
}
"#;

#[derive(Debug)]
pub(super) struct OutlineTileClassifier {
    pub(super) classify_bgl: wgpu::BindGroupLayout,
    pub(super) classify_pipeline: wgpu::ComputePipeline,
    pub(super) draw_bgl: wgpu::BindGroupLayout,
    pub(super) tile_shader: wgpu::ShaderModule,
    pub(super) tile_pl: wgpu::PipelineLayout,
}

impl OutlineTileClassifier {
    pub(super) fn new(
        device: &wgpu::Device,
        overlay_bgl: &wgpu::BindGroupLayout,
        depth_decl: &str,
        span_bias_wgsl: &str,
        overlay_body_wgsl: &str,
    ) -> Self {
        let classify_src = format!("{span_bias_wgsl}\n{OUTLINE_TILE_CLASSIFY_WGSL}");
        let classify_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-outline-tile-classify-shader"),
            source: wgpu::ShaderSource::Wgsl(classify_src.into()),
        });
        let classify_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-outline-tile-classify-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                storage_rw_entry(2),
                storage_rw_entry(3),
            ],
        });
        let classify_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-outline-tile-classify-pl"),
            bind_group_layouts: &[Some(&classify_bgl)],
            immediate_size: 0,
        });
        let classify_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("relic-outline-tile-classify-pipeline"),
            layout: Some(&classify_pl),
            module: &classify_shader,
            entry_point: Some("cs_outline_tiles"),
            compilation_options: Default::default(),
            cache: None,
        });

        let draw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-outline-tile-draw-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                uniform_entry(1, wgpu::ShaderStages::VERTEX),
            ],
        });
        let tile_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-outline-tile-overlay-pl"),
            bind_group_layouts: &[Some(overlay_bgl), Some(&draw_bgl)],
            immediate_size: 0,
        });
        let tile_src =
            format!("{OUTLINE_TILE_VS_WGSL}\n{depth_decl}\n{span_bias_wgsl}\n{overlay_body_wgsl}");
        let tile_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-outline-tile-overlay-shader"),
            source: wgpu::ShaderSource::Wgsl(tile_src.into()),
        });
        let _ = sampled_texture_entry;
        Self {
            classify_bgl,
            classify_pipeline,
            draw_bgl,
            tile_shader,
            tile_pl,
        }
    }

    pub(super) fn build_tile_draw_pipeline(
        &self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> wgpu::RenderPipeline {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-outline-tile-overlay-pipeline"),
            layout: Some(&self.tile_pl),
            vertex: wgpu::VertexState {
                module: &self.tile_shader,
                entry_point: Some("vs_outline_tile"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &self.tile_shader,
                entry_point: Some("fs_outline"),
                compilation_options: Default::default(),
                targets: &crate::context::color_target(
                    format,
                    Some(wgpu::BlendState::ALPHA_BLENDING),
                ),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        })
    }
}

#[derive(Debug)]
pub(super) struct OutlineTileBuffers {
    pub(super) capacity_tiles: u32,
    pub(super) ubo: wgpu::Buffer,
    pub(super) indirect_buf: wgpu::Buffer,
    pub(super) _tiles_buf: wgpu::Buffer,
    pub(super) classify_bg: wgpu::BindGroup,
    pub(super) draw_bg: wgpu::BindGroup,
}

impl OutlineTileBuffers {
    pub(super) fn new(
        device: &wgpu::Device,
        classifier: &OutlineTileClassifier,
        span_view: &wgpu::TextureView,
        capacity_tiles: u32,
    ) -> Self {
        let capacity_tiles = capacity_tiles.max(256);
        let ubo = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-outline-tile-ub"),
            contents: bytemuck::bytes_of(&OutlineTileUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let indirect_init: [u32; 4] = [6, 0, 0, 0];
        let indirect_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-outline-tile-indirect"),
            contents: bytemuck::bytes_of(&indirect_init),
            usage: wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST,
        });
        let tiles_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-outline-active-tiles"),
            size: u64::from(capacity_tiles) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let classify_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-outline-tile-classify-bg"),
            layout: &classifier.classify_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(span_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: indirect_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: tiles_buf.as_entire_binding(),
                },
            ],
        });
        let draw_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-outline-tile-draw-bg"),
            layout: &classifier.draw_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: tiles_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: ubo.as_entire_binding(),
                },
            ],
        });
        Self {
            capacity_tiles,
            ubo,
            indirect_buf,
            _tiles_buf: tiles_buf,
            classify_bg,
            draw_bg,
        }
    }
}

/// Vertical reach in mask rows (`+ 1` conservative slack) for `cs_outline_tiles`.
pub(super) fn tile_search_reach(thickness_px: f32, mask_per_output: f32) -> u32 {
    let scale = mask_per_output.clamp(0.01, 1.0);
    let upscaled = scale < 1.0;
    let inset = 0.5 - 0.5 * scale;
    let max_edge = (thickness_px.clamp(0.5, 8.0) + 0.6) * scale + inset;
    (max_edge + if upscaled { 1.0 } else { 0.0 }) as u32 + 1
}

fn storage_rw_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[cfg(test)]
mod tests {
    use wgpu::naga::front::wgsl;
    use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

    use super::*;
    use crate::post::shaders::{
        OUTLINE_OVERLAY_BODY_WGSL, SSAO_DEPTH_1X_DECL, SSAO_DEPTH_MSAA_DECL,
    };

    #[test]
    fn outline_tile_classify_and_overlay_wgsl_validate() {
        let span_bias = "const SPAN_BIAS: i32 = 9;";
        let classify_src = format!("{span_bias}\n{OUTLINE_TILE_CLASSIFY_WGSL}");
        let classify_mod =
            wgsl::parse_str(&classify_src).expect("parse outline tile classify WGSL");
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&classify_mod)
            .expect("validate outline tile classify WGSL");

        for (label, depth_decl) in [("1x", SSAO_DEPTH_1X_DECL), ("msaa", SSAO_DEPTH_MSAA_DECL)] {
            let draw_src = format!(
                "{OUTLINE_TILE_VS_WGSL}\n{depth_decl}\n{span_bias}\n{OUTLINE_OVERLAY_BODY_WGSL}"
            );
            let draw_mod = wgsl::parse_str(&draw_src)
                .unwrap_or_else(|e| panic!("parse outline tile draw ({label}): {e}"));
            Validator::new(ValidationFlags::all(), Capabilities::empty())
                .validate(&draw_mod)
                .unwrap_or_else(|e| panic!("validate outline tile draw ({label}): {e:?}"));
        }
    }
}
