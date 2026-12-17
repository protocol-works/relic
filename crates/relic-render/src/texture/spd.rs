//! Compute Single-Pass Downsampler (SPD) mipmap generator (`--features compute`).
//!
//! Inspired by AMD FidelityFX SPD: an `8×8` compute workgroup loads a `16×16` source tile into
//! workgroup shared memory (`workgroupBarrier()`) and generates up to 4 consecutive mip levels
//! per dispatch (`8×8` → `4×4` → `2×2` → `1×1`) for `Rgba8Unorm` and `Rgba16Float` textures.
//!
//! Requires only [`wgpu::Features::empty()`] and baseline WebGPU compute limits
//! (`max_storage_textures_per_shader_stage >= 4`), falling back cleanly to the fragment mipgen
//! path when compute is unavailable, the format is unsupported (e.g. `Rgba8UnormSrgb`), the
//! texture lacks [`wgpu::TextureUsages::STORAGE_BINDING`], or a level has odd dimensions `> 1`.

use std::sync::OnceLock;

use bytemuck::{Pod, Zeroable};
use relic_core::mip_extent;
use wgpu::util::DeviceExt;

use crate::context::{supports_compute, uniform_entry};

/// Maximum number of mip levels produced by a single `8×8` SPD dispatch (fits within WebGPU's
/// baseline `max_storage_textures_per_shader_stage == 4` limit).
pub(crate) const SPD_MAX_MIPS_PER_DISPATCH: u32 = 4;

/// Uniform block for one SPD dispatch (32 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SpdUniforms {
    src_size: [u32; 2],
    dst1_size: [u32; 2],
    num_mips: u32,
    _pad: [u32; 3],
}

const _: () = assert!(std::mem::size_of::<SpdUniforms>() == 32);

/// Returns `true` when `device` supports the compute SPD mipmap generator (`Features::empty()`).
pub(crate) fn supports_spd(device: &wgpu::Device) -> bool {
    let limits = device.limits();
    supports_compute(device)
        && limits.max_storage_textures_per_shader_stage >= SPD_MAX_MIPS_PER_DISPATCH
        && limits.max_compute_workgroup_size_x >= 8
        && limits.max_compute_workgroup_size_y >= 8
        && limits.max_compute_invocations_per_workgroup >= 64
        && limits.max_compute_workgroup_storage_size >= 2048
}

/// Returns `true` when `format` has a native SPD compute pipeline.
pub(crate) const fn supports_spd_format(format: wgpu::TextureFormat) -> bool {
    matches!(
        format,
        wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba16Float
    )
}

/// Returns how many consecutive mip levels (`0..=4`) starting at `src_level` (`src_level + 1 ..=`)
/// can be downsampled exactly by `2×2` box filtering without odd-dimension truncation.
pub(crate) fn exact_spd_batch_len(
    base_width: u32,
    base_height: u32,
    src_level: u32,
    mip_level_count: u32,
) -> u32 {
    let max_levels = mip_level_count
        .saturating_sub(src_level + 1)
        .min(SPD_MAX_MIPS_PER_DISPATCH);
    let (mut w, mut h) = mip_extent(base_width, base_height, src_level);
    let mut count = 0;
    while count < max_levels {
        let even_w = w == 1 || w.is_multiple_of(2);
        let even_h = h == 1 || h.is_multiple_of(2);
        if !even_w || !even_h {
            break;
        }
        w = (w / 2).max(1);
        h = (h / 2).max(1);
        count += 1;
    }
    count
}

fn spd_wgsl(storage_format: &str) -> String {
    format!(
        r#"
struct SpdUniforms {{
    src_size: vec2<u32>,
    dst1_size: vec2<u32>,
    num_mips: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}};

@group(0) @binding(0) var<uniform> u: SpdUniforms;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var dst_mip1: texture_storage_2d<{storage_format}, write>;
@group(0) @binding(3) var dst_mip2: texture_storage_2d<{storage_format}, write>;
@group(0) @binding(4) var dst_mip3: texture_storage_2d<{storage_format}, write>;
@group(0) @binding(5) var dst_mip4: texture_storage_2d<{storage_format}, write>;

var<workgroup> lds_a: array<vec4<f32>, 64>;
var<workgroup> lds_b: array<vec4<f32>, 16>;
var<workgroup> lds_c: array<vec4<f32>, 4>;

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {{
    let lx = local_id.x;
    let ly = local_id.y;
    let g1 = wg_id.xy * vec2<u32>(8u) + local_id.xy;

    let g1_clamped = min(g1, u.dst1_size - vec2<u32>(1u));
    let src_max = u.src_size - vec2<u32>(1u);
    let base = g1_clamped * vec2<u32>(2u);
    let s00 = textureLoad(src_tex, min(base + vec2<u32>(0u, 0u), src_max), 0);
    let s10 = textureLoad(src_tex, min(base + vec2<u32>(1u, 0u), src_max), 0);
    let s01 = textureLoad(src_tex, min(base + vec2<u32>(0u, 1u), src_max), 0);
    let s11 = textureLoad(src_tex, min(base + vec2<u32>(1u, 1u), src_max), 0);
    let v1 = 0.25 * (s00 + s10 + s01 + s11);

    if g1.x < u.dst1_size.x && g1.y < u.dst1_size.y {{
        textureStore(dst_mip1, g1, v1);
    }}
    lds_a[ly * 8u + lx] = v1;
    workgroupBarrier();

    if u.num_mips < 2u {{
        return;
    }}

    let dst2_size = max(u.dst1_size / vec2<u32>(2u), vec2<u32>(1u));
    if (lx & 1u) == 0u && (ly & 1u) == 0u {{
        let lx1 = min(wg_id.x * 8u + lx + 1u, u.dst1_size.x - 1u) - wg_id.x * 8u;
        let ly1 = min(wg_id.y * 8u + ly + 1u, u.dst1_size.y - 1u) - wg_id.y * 8u;
        let v2 = 0.25 * (
            lds_a[ly * 8u + lx]
            + lds_a[ly * 8u + lx1]
            + lds_a[ly1 * 8u + lx]
            + lds_a[ly1 * 8u + lx1]
        );
        let g2 = wg_id.xy * vec2<u32>(4u) + vec2<u32>(lx >> 1u, ly >> 1u);
        if g2.x < dst2_size.x && g2.y < dst2_size.y {{
            textureStore(dst_mip2, g2, v2);
        }}
        lds_b[(ly >> 1u) * 4u + (lx >> 1u)] = v2;
    }}
    workgroupBarrier();

    if u.num_mips < 3u {{
        return;
    }}

    let dst3_size = max(dst2_size / vec2<u32>(2u), vec2<u32>(1u));
    if lx < 2u && ly < 2u {{
        let sx = lx * 2u;
        let sy = ly * 2u;
        let sx1 = min(wg_id.x * 4u + sx + 1u, dst2_size.x - 1u) - wg_id.x * 4u;
        let sy1 = min(wg_id.y * 4u + sy + 1u, dst2_size.y - 1u) - wg_id.y * 4u;
        let v3 = 0.25 * (
            lds_b[sy * 4u + sx]
            + lds_b[sy * 4u + sx1]
            + lds_b[sy1 * 4u + sx]
            + lds_b[sy1 * 4u + sx1]
        );
        let g3 = wg_id.xy * vec2<u32>(2u) + vec2<u32>(lx, ly);
        if g3.x < dst3_size.x && g3.y < dst3_size.y {{
            textureStore(dst_mip3, g3, v3);
        }}
        lds_c[ly * 2u + lx] = v3;
    }}
    workgroupBarrier();

    if u.num_mips < 4u {{
        return;
    }}

    let dst4_size = max(dst3_size / vec2<u32>(2u), vec2<u32>(1u));
    if lx == 0u && ly == 0u {{
        let cx1 = min(wg_id.x * 2u + 1u, dst3_size.x - 1u) - wg_id.x * 2u;
        let cy1 = min(wg_id.y * 2u + 1u, dst3_size.y - 1u) - wg_id.y * 2u;
        let v4 = 0.25 * (
            lds_c[0u]
            + lds_c[cx1]
            + lds_c[cy1 * 2u]
            + lds_c[cy1 * 2u + cx1]
        );
        let g4 = wg_id.xy;
        if g4.x < dst4_size.x && g4.y < dst4_size.y {{
            textureStore(dst_mip4, g4, v4);
        }}
    }}
}}
"#
    )
}

#[derive(Debug)]
struct FormatPipeline {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    /// Distinct 1×1 dummy storage texture per destination slot so partial tail dispatches
    /// (`num_mips < 4`) never alias two `WriteOnly` storage bindings to the same subresource.
    dummy_views: [wgpu::TextureView; 4],
}

impl FormatPipeline {
    fn new(device: &wgpu::Device, format: wgpu::TextureFormat, wgsl_format: &str) -> Self {
        let storage_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-spd-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                storage_entry(2),
                storage_entry(3),
                storage_entry(4),
                storage_entry(5),
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-spd-shader"),
            source: wgpu::ShaderSource::Wgsl(spd_wgsl(wgsl_format).into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-spd-pl"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("relic-spd-pipeline"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let dummy_views: [wgpu::TextureView; 4] = std::array::from_fn(|_| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("relic-spd-dummy"),
                    size: wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::STORAGE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        });
        Self {
            layout,
            pipeline,
            dummy_views,
        }
    }
}

/// Lazily initialized compute SPD pipelines for `Rgba8Unorm` and `Rgba16Float`.
#[derive(Debug, Default)]
pub(crate) struct SpdMipGenerator {
    rgba8: OnceLock<FormatPipeline>,
    rgba16f: OnceLock<FormatPipeline>,
}

impl SpdMipGenerator {
    pub(crate) const fn new() -> Self {
        Self {
            rgba8: OnceLock::new(),
            rgba16f: OnceLock::new(),
        }
    }

    fn pipeline_for(
        &self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> Option<&FormatPipeline> {
        match format {
            wgpu::TextureFormat::Rgba8Unorm => Some(
                self.rgba8
                    .get_or_init(|| FormatPipeline::new(device, format, "rgba8unorm")),
            ),
            wgpu::TextureFormat::Rgba16Float => Some(
                self.rgba16f
                    .get_or_init(|| FormatPipeline::new(device, format, "rgba16float")),
            ),
            _ => None,
        }
    }

    /// Encodes one SPD compute dispatch generating `num_mips` (`1..=4`) mip levels starting at
    /// `src_level + 1` from `src_level` of `texture`.
    pub(crate) fn encode_batch(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        texture: &wgpu::Texture,
        format: wgpu::TextureFormat,
        src_level: u32,
        num_mips: u32,
    ) {
        debug_assert!((1..=SPD_MAX_MIPS_PER_DISPATCH).contains(&num_mips));
        let Some(fp) = self.pipeline_for(device, format) else {
            return;
        };
        let (base_w, base_h) = (texture.width(), texture.height());
        let (src_w, src_h) = mip_extent(base_w, base_h, src_level);
        let (dst1_w, dst1_h) = mip_extent(base_w, base_h, src_level + 1);

        let uniforms = SpdUniforms {
            src_size: [src_w, src_h],
            dst1_size: [dst1_w, dst1_h],
            num_mips,
            _pad: [0; 3],
        };
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-spd-uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let level_view = |level: u32| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("relic-spd-level"),
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        let src_view = level_view(src_level);
        let dst_views: [Option<wgpu::TextureView>; 4] = std::array::from_fn(|i| {
            ((i as u32) < num_mips).then(|| level_view(src_level + 1 + i as u32))
        });
        let dst_ref = |idx: usize| dst_views[idx].as_ref().unwrap_or(&fp.dummy_views[idx]);

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-spd-bg"),
            layout: &fp.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(dst_ref(0)),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(dst_ref(1)),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(dst_ref(2)),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(dst_ref(3)),
                },
            ],
        });

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("relic-spd-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&fp.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(dst1_w.div_ceil(8), dst1_h.div_ceil(8), 1);
    }
}
