//! Portable 2D PCF shadow-map atlas ([`ShadowAtlas`]), depth-only caster pass ([`ShadowPass`]),
//! and directional/spot light projection helpers ([`directional_shadow_matrix`],
//! [`spot_shadow_matrix`]).
//!
//! All up to [`MAX_SHADOW_MAPS`] shadow-casting lights render into tiles of a single
//! `2048 × 2048` `Depth32Float` 2D texture inside **one** depth-only render pass using viewport
//! and scissor rectangles — requiring only [`wgpu::Features::empty()`] and zero texture arrays.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;

use crate::context::{DEPTH_FORMAT, uniform_entry};
use crate::mesh::{GpuVertex, InstanceData};

/// Maximum number of simultaneous shadow-casting lights packed into a [`ShadowAtlas`].
pub const MAX_SHADOW_MAPS: usize = 4;

/// Default side length in pixels of the square 2D [`ShadowAtlas`] (`2048 × 2048`).
pub const SHADOW_ATLAS_SIZE: u32 = 2048;

/// Default receiver depth bias in `[0..1]` clip depth units.
pub const DEFAULT_SHADOW_BIAS: f32 = 0.002;

/// GPU uniform record describing one shadow-map tile in the [`ShadowAtlas`] (80 bytes,
/// 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuShadowSlot {
    /// World → light clip-space projection matrix (`depth` in `0.0..=1.0`).
    pub light_view_proj: [[f32; 4]; 4],
    /// `xy` = tile UV minimum in `[0..1]`, `z` = tile UV width/height (`1.0` or `0.5`),
    /// `w` = receiver depth bias.
    pub atlas_rect_bias: [f32; 4],
}

impl Default for GpuShadowSlot {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl GpuShadowSlot {
    /// Packs `light_view_proj`, tile UV bounds, and receiver `depth_bias` into a GPU slot record.
    #[inline]
    pub fn new(light_view_proj: Mat4, uv_offset: [f32; 2], uv_scale: f32, depth_bias: f32) -> Self {
        Self {
            light_view_proj: light_view_proj.to_cols_array_2d(),
            atlas_rect_bias: [uv_offset[0], uv_offset[1], uv_scale, depth_bias.max(0.0)],
        }
    }
}

/// Pixel viewport and normalized UV rectangle of one tile inside a [`ShadowAtlas`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowTile {
    /// Tile top-left `X` coordinate in atlas pixels.
    pub px_x: u32,
    /// Tile top-left `Y` coordinate in atlas pixels.
    pub px_y: u32,
    /// Square tile side length in atlas pixels.
    pub px_size: u32,
    /// Tile top-left UV origin in `[0.0, 1.0]`.
    pub uv_offset: [f32; 2],
    /// Square tile UV side length (`1.0` for 1 active caster, `0.5` for 2..=4 casters).
    pub uv_scale: f32,
}

/// Builds an orthographic `view_proj` matrix for a shadow-casting directional light covering a
/// sphere of `radius` around `focus_center`.
///
/// `direction_towards_light` points *from* the scene *towards* the light source (matching
/// [`relic_core::DirectionalLight::direction`]).
pub fn directional_shadow_matrix(
    direction_towards_light: Vec3,
    focus_center: Vec3,
    radius: f32,
) -> Mat4 {
    let r = radius.abs().max(0.5);
    let dir = direction_towards_light.normalize_or(Vec3::Y);
    let up = if dir.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
    let eye = focus_center + dir * (r * 2.0);
    Mat4::orthographic_rh(-r, r, -r, r, 0.1, r * 4.0) * Mat4::look_at_rh(eye, focus_center, up)
}

/// Builds a perspective `view_proj` matrix for a shadow-casting spot light at `position` shining
/// along `shine_direction` with cone half-angle `outer_half_angle` (in radians).
pub fn spot_shadow_matrix(
    position: Vec3,
    shine_direction: Vec3,
    outer_half_angle: f32,
    near: f32,
    far: f32,
) -> Mat4 {
    let dir = shine_direction.normalize_or(Vec3::NEG_Y);
    let up = if dir.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
    let safe_near = near.max(0.05);
    let safe_far = far.max(safe_near + 0.1);
    let fov = (outer_half_angle * 2.0).clamp(0.05, 3.0);
    Mat4::perspective_rh(fov, 1.0, safe_near, safe_far)
        * Mat4::look_at_rh(position, position + dir, up)
}

pub(crate) fn create_depth_texture(
    device: &wgpu::Device,
    label: &str,
    size: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let s = size.max(1);
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: s,
            height: s,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        label: Some(label),
        ..Default::default()
    });
    (tex, view)
}

pub(crate) fn create_shadow_comparison_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("relic-shadow-comparison-sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        compare: Some(wgpu::CompareFunction::LessEqual),
        ..Default::default()
    })
}

pub(crate) fn record_depth_clear_pass(
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    label: &str,
) {
    let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(1.0),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
}

/// Portable 2D `Depth32Float` shadow-map atlas (`2048 × 2048` by default) plus a `1 × 1`
/// cleared dummy depth texture for zero-shadow scenes and a linear `LessEqual` comparison sampler.
///
/// Tile layout:
/// * `active_count == 1`: slot `0` occupies the full `[0.0, 0.0, 1.0]` (`2048 × 2048`) atlas.
/// * `active_count` in `2..=4`: `2 × 2` grid of `1024 × 1024` tiles (`uv_scale = 0.5`).
#[derive(Debug)]
pub struct ShadowAtlas {
    size: u32,
    _atlas_texture: wgpu::Texture,
    atlas_view: wgpu::TextureView,
    _dummy_texture: wgpu::Texture,
    dummy_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    dummy_init_cmd: Option<wgpu::CommandBuffer>,
}

impl ShadowAtlas {
    /// Allocates a `2048 × 2048` [`ShadowAtlas`], its `1 × 1` dummy depth texture, and its
    /// hardware PCF comparison sampler.
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with_size(device, SHADOW_ATLAS_SIZE)
    }

    /// Allocates a square `size × size` [`ShadowAtlas`] (`size` is rounded up to an even `>= 2`
    /// pixel count so `2 × 2` tile subdivision aligns cleanly to integer pixels).
    pub fn with_size(device: &wgpu::Device, size: u32) -> Self {
        let clamped = size.max(2);
        let even_size = clamped + (clamped & 1);
        let (atlas_texture, atlas_view) =
            create_depth_texture(device, "relic-shadow-atlas", even_size);
        let (dummy_texture, dummy_view) = create_depth_texture(device, "relic-shadow-dummy", 1);
        let sampler = create_shadow_comparison_sampler(device);

        let mut init_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-shadow-dummy-init"),
        });
        record_depth_clear_pass(&mut init_enc, &dummy_view, "relic-shadow-dummy-clear");
        let dummy_init_cmd = Some(init_enc.finish());

        Self {
            size: even_size,
            _atlas_texture: atlas_texture,
            atlas_view,
            _dummy_texture: dummy_texture,
            dummy_view,
            sampler,
            dummy_init_cmd,
        }
    }

    /// Submits the one-time `1.0` depth clear for [`Self::dummy_view`] if not yet flushed.
    pub fn ensure_initialized(&mut self, queue: &wgpu::Queue) {
        if let Some(cmd) = self.dummy_init_cmd.take() {
            queue.submit([cmd]);
        }
    }

    /// Records the one-time `1.0` depth clear for [`Self::dummy_view`] directly onto `encoder`
    /// if not yet flushed.
    pub fn ensure_dummy_cleared(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if self.dummy_init_cmd.take().is_some() {
            record_depth_clear_pass(encoder, &self.dummy_view, "relic-shadow-dummy-clear");
        }
    }

    /// Atlas side length in pixels (`2048` by default).
    #[inline]
    pub fn size(&self) -> u32 {
        self.size
    }

    /// 2D view of the full shadow atlas texture.
    #[inline]
    pub fn view(&self) -> &wgpu::TextureView {
        &self.atlas_view
    }

    /// 2D view of the `1 × 1` `1.0`-cleared dummy depth texture for zero-shadow scenes.
    #[inline]
    pub fn dummy_view(&self) -> &wgpu::TextureView {
        &self.dummy_view
    }

    /// Returns [`Self::dummy_view`] when `active_count == 0`, otherwise [`Self::view`].
    #[inline]
    pub fn view_for_count(&self, active_count: usize) -> &wgpu::TextureView {
        if active_count == 0 {
            &self.dummy_view
        } else {
            &self.atlas_view
        }
    }

    /// Hardware PCF comparison sampler (`CompareFunction::LessEqual`, `FilterMode::Linear`).
    #[inline]
    pub fn sampler(&self) -> &wgpu::Sampler {
        &self.sampler
    }

    /// Computes the pixel viewport and UV rectangle for `slot` (`0..MAX_SHADOW_MAPS`) given
    /// `active_count` (`1..=MAX_SHADOW_MAPS`).
    pub fn tile(&self, slot: usize, active_count: usize) -> ShadowTile {
        let clamped_slot = slot.min(MAX_SHADOW_MAPS - 1);
        if active_count <= 1 {
            ShadowTile {
                px_x: 0,
                px_y: 0,
                px_size: self.size,
                uv_offset: [0.0, 0.0],
                uv_scale: 1.0,
            }
        } else {
            let col = (clamped_slot % 2) as u32;
            let row = (clamped_slot / 2) as u32;
            let half = self.size / 2;
            ShadowTile {
                px_x: col * half,
                px_y: row * half,
                px_size: half,
                uv_offset: [col as f32 * 0.5, row as f32 * 0.5],
                uv_scale: 0.5,
            }
        }
    }

    /// Builds the [`GpuShadowSlot`] uniform descriptor for `slot` (`0..active_count`).
    pub fn slot_descriptor(
        &self,
        slot: usize,
        active_count: usize,
        light_view_proj: Mat4,
        depth_bias: f32,
    ) -> GpuShadowSlot {
        let tile = self.tile(slot, active_count);
        GpuShadowSlot::new(light_view_proj, tile.uv_offset, tile.uv_scale, depth_bias)
    }

    /// Begins a single depth-only render pass clearing the entire atlas to `1.0`.
    ///
    /// Record each active shadow caster into its tile inside this pass by calling
    /// [`Self::set_tile_viewport`] and [`crate::InstancedMeshPass::draw_shadow`].
    pub fn begin_pass<'e>(&'e self, encoder: &'e mut wgpu::CommandEncoder) -> wgpu::RenderPass<'e> {
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-shadow-atlas-pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.atlas_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    /// Sets both viewport and scissor rectangle on `pass` to the tile for `(slot, active_count)`.
    pub fn set_tile_viewport(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        slot: usize,
        active_count: usize,
    ) {
        let tile = self.tile(slot, active_count);
        pass.set_viewport(
            tile.px_x as f32,
            tile.px_y as f32,
            tile.px_size as f32,
            tile.px_size as f32,
            0.0,
            1.0,
        );
        pass.set_scissor_rect(tile.px_x, tile.px_y, tile.px_size, tile.px_size);
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ShadowSlotUniforms {
    view_proj: [[f32; 4]; 4],
}

const SHADOW_VERTEX_ATTRS: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x3];
const SHADOW_INSTANCE_ATTRS: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![
    3 => Float32x4,
    4 => Float32x4,
    5 => Float32x4
];

const SHADOW_WGSL: &str = r#"
struct LightUniforms {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> light: LightUniforms;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(3) inst_pos_emissive: vec4<f32>,
    @location(4) inst_scale_fog: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
};

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

@vertex
fn vs_main(v: VertIn) -> @builtin(position) vec4<f32> {
    let scaled = v.pos * v.inst_scale_fog.xyz;
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);
    return light.view_proj * vec4<f32>(world_pos, 1.0);
}
"#;

/// Depth-only caster pipeline sharing [`crate::InstancedMeshPass`]'s vertex and instance buffers,
/// with [`MAX_SHADOW_MAPS`] pre-allocated per-slot uniform buffers so all shadow tiles record in
/// a single render pass without overwriting uniforms.
#[derive(Debug)]
pub struct ShadowPass {
    pipeline: wgpu::RenderPipeline,
    slot_buffers: [wgpu::Buffer; MAX_SHADOW_MAPS],
    slot_bind_groups: [wgpu::BindGroup; MAX_SHADOW_MAPS],
}

impl ShadowPass {
    /// Compiles the depth-only shadow pipeline (`Depth32Float`, backface culling, hardware
    /// slope-scaled depth bias) and allocates the [`MAX_SHADOW_MAPS`] per-slot uniform bindings.
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-shadow-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADOW_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-shadow-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX)],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-shadow-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &SHADOW_VERTEX_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<InstanceData>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &SHADOW_INSTANCE_ATTRS,
            }),
        ];
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-shadow-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &buffers,
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache: None,
        });

        let slot_buffers = std::array::from_fn(|i| {
            let label = format!("relic-shadow-slot-ub-{i}");
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&label),
                contents: bytemuck::bytes_of(&ShadowSlotUniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });
        let slot_bind_groups = std::array::from_fn(|i| {
            let label = format!("relic-shadow-slot-bg-{i}");
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&label),
                layout: &bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: slot_buffers[i].as_entire_binding(),
                }],
            })
        });

        Self {
            pipeline,
            slot_buffers,
            slot_bind_groups,
        }
    }

    /// Uploads `light_view_proj` into the uniform buffer for `slot` (`0..MAX_SHADOW_MAPS`).
    ///
    /// Out-of-range slot indices are ignored safely.
    pub fn upload_slot(&self, queue: &wgpu::Queue, slot: usize, light_view_proj: Mat4) {
        let Some(buf) = self.slot_buffers.get(slot) else {
            return;
        };
        let uniforms = ShadowSlotUniforms {
            view_proj: light_view_proj.to_cols_array_2d(),
        };
        queue.write_buffer(buf, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Returns the `@group(0)` uniform [`wgpu::BindGroup`] for `slot` (clamped to
    /// `0..MAX_SHADOW_MAPS`).
    #[inline]
    pub fn slot_bind_group(&self, slot: usize) -> &wgpu::BindGroup {
        &self.slot_bind_groups[slot.min(MAX_SHADOW_MAPS - 1)]
    }

    /// Underlying depth-only [`wgpu::RenderPipeline`].
    #[inline]
    pub fn pipeline(&self) -> &wgpu::RenderPipeline {
        &self.pipeline
    }

    /// Sets the depth-only shadow pipeline on `pass`.
    #[inline]
    pub fn bind_pipeline(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.pipeline);
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec4;

    use super::*;

    #[test]
    fn gpu_shadow_slot_is_80_bytes_and_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<GpuShadowSlot>(), 80);
        assert_eq!(std::mem::size_of::<GpuShadowSlot>() % 16, 0);
        assert_eq!(std::mem::size_of::<ShadowSlotUniforms>(), 64);
        assert_eq!(std::mem::size_of::<ShadowSlotUniforms>() % 16, 0);
    }

    #[test]
    fn directional_and_spot_shadow_matrices_handle_vertical_directions_without_nan() {
        // Straight-down overhead directional light (parallel to +Y) must not produce NaN.
        let dir_vp = directional_shadow_matrix(Vec3::Y, Vec3::ZERO, 10.0);
        let center_clip = dir_vp * Vec4::new(0.0, 0.0, 0.0, 1.0);
        assert!(center_clip.is_finite());
        let center_ndc = center_clip.truncate() / center_clip.w;
        assert!(center_ndc.x.abs() < 1e-5 && center_ndc.y.abs() < 1e-5);
        assert!((0.0..=1.0).contains(&center_ndc.z));

        // Straight-down spotlight (parallel to -Y) must also project target cleanly inside [0..1] depth.
        let spot_vp = spot_shadow_matrix(Vec3::new(0.0, 6.0, 0.0), Vec3::NEG_Y, 0.65, 0.5, 20.0);
        let target_clip = spot_vp * Vec4::new(0.0, 0.0, 0.0, 1.0);
        assert!(target_clip.is_finite());
        assert!(target_clip.w > 0.0);
        let target_ndc = target_clip.truncate() / target_clip.w;
        assert!(target_ndc.x.abs() < 1e-5 && target_ndc.y.abs() < 1e-5);
        assert!((0.0..=1.0).contains(&target_ndc.z));
    }

    #[test]
    fn shadow_atlas_subdivides_full_for_one_caster_and_quadrants_for_multi_casters() {
        let Ok(gpu) = crate::GpuContext::headless() else {
            return;
        };
        let atlas = ShadowAtlas::new(&gpu.device);
        assert_eq!(atlas.size(), 2048);

        let full = atlas.tile(0, 1);
        assert_eq!((full.px_x, full.px_y, full.px_size), (0, 0, 2048));
        assert_eq!(full.uv_offset, [0.0, 0.0]);
        assert!((full.uv_scale - 1.0).abs() < 1e-6);

        let expected = [
            (0, 0, [0.0, 0.0]),
            (1024, 0, [0.5, 0.0]),
            (0, 1024, [0.0, 0.5]),
            (1024, 1024, [0.5, 0.5]),
        ];
        for (slot, (px_x, px_y, uv_off)) in expected.into_iter().enumerate() {
            let t = atlas.tile(slot, 4);
            assert_eq!((t.px_x, t.px_y, t.px_size), (px_x, px_y, 1024));
            assert_eq!(t.uv_offset, uv_off);
            assert!((t.uv_scale - 0.5).abs() < 1e-6);
        }
    }
}
