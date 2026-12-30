//! Projected spotlight gobo resolution and multi-gobo 2D atlas cache ([`GoboAtlasCache`]).
//!
//! * **0 active gobos**: binds the renderer's `1 × 1` white fallback texture with zero passes and
//!   zero allocations.
//! * **1 unique gobo texture** (across one or many spotlights): binds that [`GpuTexture2D`]'s view
//!   directly with `atlas_rect = [0.0, 0.0, 1.0, 1.0]` — zero extra passes, zero duplicate VRAM,
//!   and full native mipmap filtering.
//! * **2..=[`MAX_SPOT_GOBOS`] distinct gobo textures** in one view: packs unique gobo textures
//!   into a cached `Rgba16Float` 2D tile grid (`2 × 2` or `3 × 3`), re-blitting only when the set
//!   of active `content_id`s changes or an animated offscreen [`relic_core::RenderTarget`] is used
//!   as a gobo.

use glam::Mat4;

use super::super::texture_cache::TextureCache;
use crate::context::color_target;
use crate::irradiance_volume::SpotGoboBinding;
use crate::mesh::{GpuSpotGobo, MAX_LIGHTS, MAX_SPOT_GOBOS};
use crate::texture::{GpuFilterMode, sampled_texture_entry};

const GOBO_ATLAS_SIZE: u32 = 1024;
const GOBO_ATLAS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

const GOBO_BLIT_WGSL: &str = r#"
struct FsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> FsOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var out: FsOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

@fragment
fn fs_main(in: FsOut) -> @location(0) vec4<f32> {
    return textureSampleLevel(src_tex, src_sampler, in.uv, 0.0);
}
"#;

/// One spotlight gobo request collected during [`super::Renderer::build_lighting`].
#[derive(Clone, Copy, Debug)]
pub(super) struct PendingSpotGobo {
    pub(super) light_index: usize,
    pub(super) texture_key: u64,
    pub(super) is_dynamic_target: bool,
    pub(super) view_proj: Mat4,
}

#[derive(Debug)]
struct GoboBlitPipeline {
    bgl: wgpu::BindGroupLayout,
    linear_sampler: wgpu::Sampler,
    nearest_sampler: wgpu::Sampler,
    pipeline: wgpu::RenderPipeline,
}

impl GoboBlitPipeline {
    fn new(device: &wgpu::Device) -> Self {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-gobo-blit-bgl"),
            entries: &[
                sampled_texture_entry(0),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-gobo-blit-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-gobo-blit-shader"),
            source: wgpu::ShaderSource::Wgsl(GOBO_BLIT_WGSL.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-gobo-blit-pipeline"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &color_target(GOBO_ATLAS_FORMAT, None),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let sampler = |label: &str, filter: wgpu::FilterMode| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some(label),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: filter,
                min_filter: filter,
                mipmap_filter: wgpu::MipmapFilterMode::Nearest,
                ..Default::default()
            })
        };
        Self {
            bgl,
            linear_sampler: sampler("relic-gobo-blit-linear", wgpu::FilterMode::Linear),
            nearest_sampler: sampler("relic-gobo-blit-nearest", wgpu::FilterMode::Nearest),
            pipeline,
        }
    }
}

#[derive(Debug)]
struct MultiGoboAtlas {
    size: u32,
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    cached_keys: Vec<u64>,
}

/// Per-renderer spotlight gobo resolver and lazy multi-gobo atlas cache.
#[derive(Debug, Default)]
pub(super) struct GoboAtlasCache {
    blit: Option<GoboBlitPipeline>,
    atlas: Option<MultiGoboAtlas>,
}

impl GoboAtlasCache {
    /// Forces a multi-gobo atlas re-blit if any cached gobo texture is in `changed_keys`.
    pub(super) fn invalidate_keys(&mut self, changed_keys: &[u64]) {
        if let Some(atlas) = &mut self.atlas
            && atlas.cached_keys.iter().any(|k| changed_keys.contains(k))
        {
            atlas.cached_keys.clear();
        }
    }

    /// Resolves `pending` gobo requests into uniform slots (`gobos`, `light_gobo_slots`) and an
    /// optional `@group(0)` texture binding (`None` when no gobo is active).
    pub(super) fn resolve(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: Option<&mut wgpu::CommandEncoder>,
        textures: &TextureCache,
        pending: &[PendingSpotGobo],
        gobos_out: &mut [GpuSpotGobo; MAX_SPOT_GOBOS],
        light_slots_out: &mut [i32; MAX_LIGHTS],
    ) -> Option<SpotGoboBinding> {
        *gobos_out = [GpuSpotGobo::default(); MAX_SPOT_GOBOS];
        light_slots_out.fill(-1);
        if pending.is_empty() {
            return None;
        }

        let mut unique_keys: Vec<u64> = Vec::with_capacity(pending.len().min(MAX_SPOT_GOBOS));
        let mut any_dynamic = false;
        for req in pending.iter().take(MAX_SPOT_GOBOS) {
            if textures.get(Some(req.texture_key)).is_none() {
                continue;
            }
            any_dynamic |= req.is_dynamic_target;
            if !unique_keys.contains(&req.texture_key) {
                unique_keys.push(req.texture_key);
            }
        }
        if unique_keys.is_empty() {
            return None;
        }

        // Fast path: a single unique gobo texture binds directly with zero extra passes.
        if unique_keys.len() == 1 {
            let only_key = unique_keys[0];
            let gpu_tex = textures.get(Some(only_key))?;
            let mut count = 0usize;
            for req in pending.iter().take(MAX_SPOT_GOBOS) {
                if req.texture_key == only_key && req.light_index < MAX_LIGHTS {
                    gobos_out[count] = GpuSpotGobo::new(req.view_proj, [0.0, 0.0], 1.0);
                    light_slots_out[req.light_index] = count as i32;
                    count += 1;
                }
            }
            return Some(SpotGoboBinding {
                view: gpu_tex.view().clone(),
                nearest: gpu_tex.filter() == GpuFilterMode::Nearest,
            });
        }

        // Multi-gobo path (2..=MAX_SPOT_GOBOS distinct textures): pack into a cached 2D grid.
        let grid = if unique_keys.len() <= 4 { 2_u32 } else { 3_u32 };
        let atlas_size = GOBO_ATLAS_SIZE
            .min(device.limits().max_texture_dimension_2d)
            .max(grid * 4);
        let tile_px = atlas_size / grid;
        let tile_uv = (tile_px as f32) / (atlas_size as f32);

        let needs_alloc = self.atlas.as_ref().is_none_or(|a| a.size != atlas_size);
        if needs_alloc {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("relic-spot-gobo-atlas"),
                size: wgpu::Extent3d {
                    width: atlas_size,
                    height: atlas_size,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: GOBO_ATLAS_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.atlas = Some(MultiGoboAtlas {
                size: atlas_size,
                _texture: texture,
                view,
                cached_keys: Vec::new(),
            });
        }

        let atlas = self.atlas.as_mut()?;
        if any_dynamic || atlas.cached_keys != unique_keys {
            let blit = self
                .blit
                .get_or_insert_with(|| GoboBlitPipeline::new(device));
            let encode_blit = |enc: &mut wgpu::CommandEncoder| {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("relic-spot-gobo-atlas-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &atlas.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&blit.pipeline);
                for (tile_idx, &tex_key) in unique_keys.iter().enumerate() {
                    let Some(src) = textures.get(Some(tex_key)) else {
                        continue;
                    };
                    let col = (tile_idx as u32) % grid;
                    let row = (tile_idx as u32) / grid;
                    let px_x = col * tile_px;
                    let px_y = row * tile_px;
                    let samp = if src.filter() == GpuFilterMode::Nearest {
                        &blit.nearest_sampler
                    } else {
                        &blit.linear_sampler
                    };
                    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("relic-gobo-tile-bg"),
                        layout: &blit.bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(src.view()),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::Sampler(samp),
                            },
                        ],
                    });
                    pass.set_viewport(
                        px_x as f32,
                        px_y as f32,
                        tile_px as f32,
                        tile_px as f32,
                        0.0,
                        1.0,
                    );
                    pass.set_scissor_rect(px_x, px_y, tile_px, tile_px);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.draw(0..3, 0..1);
                }
            };
            if let Some(enc) = encoder {
                encode_blit(enc);
            } else {
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("relic-spot-gobo-atlas-blit"),
                });
                encode_blit(&mut enc);
                queue.submit([enc.finish()]);
            }
            atlas.cached_keys.clear();
            atlas.cached_keys.extend_from_slice(&unique_keys);
        }

        let mut count = 0usize;
        for req in pending.iter().take(MAX_SPOT_GOBOS) {
            let Some(tile_idx) = unique_keys.iter().position(|&k| k == req.texture_key) else {
                continue;
            };
            if req.light_index >= MAX_LIGHTS {
                continue;
            }
            let col = (tile_idx as u32) % grid;
            let row = (tile_idx as u32) / grid;
            let uv_offset = [(col as f32) * tile_uv, (row as f32) * tile_uv];
            gobos_out[count] = GpuSpotGobo::new(req.view_proj, uv_offset, tile_uv);
            light_slots_out[req.light_index] = count as i32;
            count += 1;
        }
        let all_nearest = unique_keys.iter().all(|&k| {
            textures
                .get(Some(k))
                .is_some_and(|t| t.filter() == GpuFilterMode::Nearest)
        });
        Some(SpotGoboBinding {
            view: atlas.view.clone(),
            nearest: all_nearest,
        })
    }
}
