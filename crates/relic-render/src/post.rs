//! Portable HDR post-processing composer ([`EffectComposer`]): depth-reconstructed screen-space
//! ambient occlusion ([`SsaoConfig`]) with depth-aware cross-bilateral filtering, Jimenez
//! dual-filter HDR bloom ([`BloomConfig`]), configurable display tone mapping ([`ToneMapping`]:
//! `None`, `Reinhard`, `Aces`, `AgX`), and FXAA 3.11 perceptual-luma anti-aliasing.
//!
//! Requires only [`wgpu::Features::empty()`] and [`wgpu::Limits::downlevel_defaults()`], supporting
//! both `1×` and `4×` MSAA HDR scene targets (`Rgba16Float` + `Depth32Float`).

use std::collections::HashMap;
use std::ops::Range;
use std::sync::OnceLock;

use bytemuck::{Pod, Zeroable};
use relic_core::Camera;
use wgpu::util::DeviceExt;

use crate::context::{DEFAULT_SAMPLES, DEPTH_FORMAT, TargetFormats, color_target, uniform_entry};
use crate::mesh::{GpuVertex, InstanceData, InstancedMeshPass};
use crate::skinned::{GpuSkinVertex, SKIN_VERTEX_ATTRS};
use crate::target::OffscreenTarget;
use crate::texture::sampled_texture_entry;

mod shaders;
use shaders::{
    BLOOM_WGSL, COMPOSITE_WGSL, FULLSCREEN_VS_WGSL, FXAA_WGSL, OUTLINE_MASK_INSTANCED_WGSL,
    OUTLINE_MASK_SKINNED_WGSL, OUTLINE_OVERLAY_BODY_WGSL, SSAO_BLUR_BODY_WGSL, SSAO_BODY_WGSL,
    SSAO_DEPTH_1X_DECL, SSAO_DEPTH_MSAA_DECL,
};

/// Maximum number of progressive half-resolution mip levels in [`EffectComposer`]'s HDR bloom chain.
pub const MAX_BLOOM_MIPS: usize = 5;

/// Color attachment format of [`EffectComposer`]'s `1×` selection silhouette mask (`R8Unorm`).
pub const OUTLINE_MASK_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

const HDR_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const AO_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;
const FXAA_INTERMEDIATE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// Default Relic selection-outline gold in linear RGB (`srgb_to_linear([0.96, 0.78, 0.36])`).
const RELIC_GOLD_LINEAR: [f32; 3] = [0.911_407_6, 0.570_481_9, 0.106_539_24];

fn sanitize_samples(samples: u32) -> u32 {
    if samples >= 4 { 4 } else { 1 }
}

/// HDR-to-LDR display tone-mapping operator applied by [`EffectComposer`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ToneMapping {
    /// Linear clamp to `[0.0, 1.0]` with no dynamic-range compression.
    None,
    /// Global Reinhard curve (`hdr / (1.0 + hdr)`).
    Reinhard,
    /// Stephen Hill's RRT + ODT fitted ACES Filmic tone-mapping curve.
    #[default]
    Aces,
    /// Troy Sobotka / Benjamin Wrensch AgX display transform with smooth highlight desaturation.
    AgX,
}

impl ToneMapping {
    const fn code(self) -> f32 {
        match self {
            Self::None => 0.0,
            Self::Reinhard => 1.0,
            Self::Aces => 2.0,
            Self::AgX => 3.0,
        }
    }
}

/// Screen-space ambient occlusion settings for [`EffectComposer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SsaoConfig {
    /// Whether depth-reconstructed SSAO and bilateral blur execute each frame.
    pub enabled: bool,
    /// View-space hemisphere sampling radius in world units (default `0.55`).
    pub radius: f32,
    /// View-space depth bias preventing flat-surface self-occlusion acne (default `0.025`).
    pub bias: f32,
    /// Ambient occlusion contrast multiplier (default `1.15`).
    pub intensity: f32,
}

impl Default for SsaoConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            radius: 0.55,
            bias: 0.025,
            intensity: 1.15,
        }
    }
}

impl SsaoConfig {
    /// Returns an [`SsaoConfig`] with SSAO disabled (`enabled = false`).
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            radius: 0.55,
            bias: 0.025,
            intensity: 1.15,
        }
    }

    /// Enables or disables SSAO.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the view-space hemisphere sampling radius (clamped to `>= 0.01` on upload).
    #[inline]
    #[must_use]
    pub const fn with_radius(mut self, radius: f32) -> Self {
        self.radius = radius;
        self
    }

    /// Sets the view-space depth self-occlusion bias.
    #[inline]
    #[must_use]
    pub const fn with_bias(mut self, bias: f32) -> Self {
        self.bias = bias;
        self
    }

    /// Sets the ambient occlusion intensity multiplier.
    #[inline]
    #[must_use]
    pub const fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }
}

/// Dual-filter HDR bloom settings for [`EffectComposer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BloomConfig {
    /// Whether the HDR bloom downsample/upsample chain executes each frame.
    pub enabled: bool,
    /// Linear HDR luminance threshold above which pixels contribute to bloom (default `0.85`).
    pub threshold: f32,
    /// Soft-knee transition width around [`Self::threshold`] (default `0.35`).
    pub knee: f32,
    /// Final additive bloom composite strength (default `0.38`).
    pub intensity: f32,
    /// Tent-filter upsample spread & inter-mip accumulation radius (default `0.85`).
    pub radius: f32,
}

impl Default for BloomConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            threshold: 0.85,
            knee: 0.35,
            intensity: 0.38,
            radius: 0.85,
        }
    }
}

impl BloomConfig {
    /// Returns a [`BloomConfig`] with bloom disabled (`enabled = false`).
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            threshold: 0.85,
            knee: 0.35,
            intensity: 0.38,
            radius: 0.85,
        }
    }

    /// Enables or disables HDR bloom.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the linear HDR brightness threshold.
    #[inline]
    #[must_use]
    pub const fn with_threshold(mut self, threshold: f32) -> Self {
        self.threshold = threshold;
        self
    }

    /// Sets the soft-knee transition width around [`Self::threshold`].
    #[inline]
    #[must_use]
    pub const fn with_knee(mut self, knee: f32) -> Self {
        self.knee = knee;
        self
    }

    /// Sets the final bloom composite intensity multiplier.
    #[inline]
    #[must_use]
    pub const fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }

    /// Sets the tent-filter upsample spread radius.
    #[inline]
    #[must_use]
    pub const fn with_radius(mut self, radius: f32) -> Self {
        self.radius = radius;
        self
    }
}

/// Post-processing silhouette selection outline configuration for [`EffectComposer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutlineConfig {
    /// Whether the selection outline composite executes (`false` by default).
    pub enabled: bool,
    /// **Linear** RGB outline tint (defaults to Relic gold `srgb_to_linear([0.96, 0.78, 0.36])`).
    pub color: [f32; 3],
    /// Anti-aliased ring width outside the silhouette in pixels (default `2.5`).
    pub thickness_px: f32,
    /// Outline opacity (`0.0..=1.0`) where scene geometry occludes the selected silhouette
    /// (default `0.22`).
    pub occluded_opacity: f32,
}

impl Default for OutlineConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

impl OutlineConfig {
    /// Disabled selection outline configuration with default Relic gold styling.
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            color: RELIC_GOLD_LINEAR,
            thickness_px: 2.5,
            occluded_opacity: 0.22,
        }
    }

    /// Enabled Relic gold (`srgb_to_linear([0.96, 0.78, 0.36])`) selection outline of
    /// `thickness_px` pixels.
    #[inline]
    #[must_use]
    pub const fn gold(thickness_px: f32) -> Self {
        Self {
            enabled: true,
            color: RELIC_GOLD_LINEAR,
            thickness_px,
            occluded_opacity: 0.22,
        }
    }

    /// Enabled selection outline from a **linear** RGB color and `thickness_px`.
    #[inline]
    #[must_use]
    pub const fn from_linear(color: [f32; 3], thickness_px: f32) -> Self {
        Self {
            enabled: true,
            color,
            thickness_px,
            occluded_opacity: 0.22,
        }
    }

    /// Enabled selection outline from an sRGB `0xRRGGBB` hex color and `thickness_px`.
    #[inline]
    #[must_use]
    pub fn from_hex(hex_srgb: u32, thickness_px: f32) -> Self {
        let linear = relic_core::color::srgb_to_linear(relic_core::color::hex_rgb(hex_srgb));
        Self::from_linear(linear, thickness_px)
    }

    /// Enables or disables the selection outline pass.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the **linear** RGB outline color.
    #[inline]
    #[must_use]
    pub const fn with_color(mut self, color: [f32; 3]) -> Self {
        self.color = color;
        self
    }

    /// Sets the outline color from an sRGB `0xRRGGBB` hex literal.
    #[inline]
    #[must_use]
    pub fn with_color_hex(mut self, hex_srgb: u32) -> Self {
        self.color = relic_core::color::srgb_to_linear(relic_core::color::hex_rgb(hex_srgb));
        self
    }

    /// Sets the outline ring thickness in pixels.
    #[inline]
    #[must_use]
    pub const fn with_thickness_px(mut self, thickness_px: f32) -> Self {
        self.thickness_px = thickness_px;
        self
    }

    /// Sets the opacity (`0.0..=1.0`) applied to occluded silhouette edges.
    #[inline]
    #[must_use]
    pub const fn with_occluded_opacity(mut self, occluded_opacity: f32) -> Self {
        self.occluded_opacity = occluded_opacity;
        self
    }
}

/// Complete post-processing configuration consumed by [`EffectComposer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PostProcessConfig {
    /// Depth-reconstructed screen-space ambient occlusion configuration.
    pub ssao: SsaoConfig,
    /// Jimenez dual-filter HDR bloom configuration.
    pub bloom: BloomConfig,
    /// HDR-to-LDR display tone-mapping curve (default [`ToneMapping::Aces`]).
    pub tone_mapping: ToneMapping,
    /// Linear pre-tonemap exposure multiplier (default `1.0`).
    pub exposure: f32,
    /// Whether FXAA 3.11 edge anti-aliasing runs after tone mapping (default `true`).
    pub fxaa: bool,
    /// Optional silhouette selection outline configuration (`enabled = false` by default).
    pub outline: OutlineConfig,
}

impl Default for PostProcessConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl PostProcessConfig {
    /// Default cinematic post-processing preset (SSAO + Bloom + ACES + Exposure `1.0` + FXAA,
    /// selection outline disabled until [`Self::with_outline`] is configured).
    #[inline]
    pub const fn new() -> Self {
        Self {
            ssao: SsaoConfig {
                enabled: true,
                radius: 0.55,
                bias: 0.025,
                intensity: 1.15,
            },
            bloom: BloomConfig {
                enabled: true,
                threshold: 0.85,
                knee: 0.35,
                intensity: 0.38,
                radius: 0.85,
            },
            tone_mapping: ToneMapping::Aces,
            exposure: 1.0,
            fxaa: true,
            outline: OutlineConfig::disabled(),
        }
    }

    /// Replaces the [`SsaoConfig`].
    #[inline]
    #[must_use]
    pub const fn with_ssao(mut self, ssao: SsaoConfig) -> Self {
        self.ssao = ssao;
        self
    }

    /// Replaces the [`BloomConfig`].
    #[inline]
    #[must_use]
    pub const fn with_bloom(mut self, bloom: BloomConfig) -> Self {
        self.bloom = bloom;
        self
    }

    /// Sets the display [`ToneMapping`] operator.
    #[inline]
    #[must_use]
    pub const fn with_tone_mapping(mut self, tone_mapping: ToneMapping) -> Self {
        self.tone_mapping = tone_mapping;
        self
    }

    /// Sets the linear exposure multiplier applied prior to tone mapping.
    #[inline]
    #[must_use]
    pub const fn with_exposure(mut self, exposure: f32) -> Self {
        self.exposure = exposure;
        self
    }

    /// Enables or disables FXAA 3.11 anti-aliasing.
    #[inline]
    #[must_use]
    pub const fn with_fxaa(mut self, fxaa: bool) -> Self {
        self.fxaa = fxaa;
        self
    }

    /// Disables SSAO (`ssao.enabled = false`).
    #[inline]
    #[must_use]
    pub const fn without_ssao(mut self) -> Self {
        self.ssao.enabled = false;
        self
    }

    /// Disables HDR bloom (`bloom.enabled = false`).
    #[inline]
    #[must_use]
    pub const fn without_bloom(mut self) -> Self {
        self.bloom.enabled = false;
        self
    }

    /// Disables FXAA (`fxaa = false`).
    #[inline]
    #[must_use]
    pub const fn without_fxaa(mut self) -> Self {
        self.fxaa = false;
        self
    }

    /// Replaces the [`OutlineConfig`].
    #[inline]
    #[must_use]
    pub const fn with_outline(mut self, outline: OutlineConfig) -> Self {
        self.outline = outline;
        self
    }

    /// Disables the selection outline pass (`outline.enabled = false`).
    #[inline]
    #[must_use]
    pub const fn without_outline(mut self) -> Self {
        self.outline.enabled = false;
        self
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SsaoUniforms {
    proj: [[f32; 4]; 4],
    inv_proj: [[f32; 4]; 4],
    /// `[width, height, 1.0 / width, 1.0 / height]`.
    viewport: [f32; 4],
    /// `[radius, bias, intensity, 0.0]`.
    params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct BloomPassUniforms {
    /// `[src_inv_w, src_inv_h, threshold, knee]`.
    texel_threshold: [f32; 4],
    /// `[tent_radius, upsample_weight, 0.0, 0.0]`.
    params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct CompositeUniforms {
    /// `[exposure, bloom_intensity, ssao_enabled, bloom_enabled]`.
    params: [f32; 4],
    /// `[tone_mapping_code, 0.0, 0.0, 0.0]`.
    mode: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct FxaaUniforms {
    /// `[1.0 / width, 1.0 / height, width, height]`.
    texel_size: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct OutlineCameraUniforms {
    view_proj: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct OutlineOverlayUniforms {
    /// `[r, g, b, occluded_opacity]`.
    color_occluded: [f32; 4],
    /// `[width, height, thickness_px, 0.0]`.
    params: [f32; 4],
}

const OUTLINE_MASK_VERTEX_ATTRS: [wgpu::VertexAttribute; 1] =
    wgpu::vertex_attr_array![0 => Float32x3];
const OUTLINE_MASK_INSTANCE_ATTRS: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![
    3 => Float32x4,
    4 => Float32x4,
    5 => Float32x4
];

/// Lightweight silhouette mask stamp pipeline rendering instanced `(GpuVertex, InstanceData)`
/// meshes and skeletal [`GpuSkinVertex`] meshes into [`EffectComposer::begin_outline_mask`]
/// (`OUTLINE_MASK_FORMAT` `.r = 1.0` + `Depth32Float`).
#[derive(Debug)]
pub struct OutlineMaskPipeline {
    instanced_pipeline: wgpu::RenderPipeline,
    skinned_pipeline: wgpu::RenderPipeline,
    skin_bgl: wgpu::BindGroupLayout,
    camera_buf: wgpu::Buffer,
    camera_bg: wgpu::BindGroup,
}

impl OutlineMaskPipeline {
    /// Compiles both the instanced static-mesh and 4-bone skeletal-mesh silhouette mask pipelines.
    pub fn new(device: &wgpu::Device) -> Self {
        let inst_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-outline-mask-instanced-shader"),
            source: wgpu::ShaderSource::Wgsl(OUTLINE_MASK_INSTANCED_WGSL.into()),
        });
        let skin_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-outline-mask-skinned-shader"),
            source: wgpu::ShaderSource::Wgsl(OUTLINE_MASK_SKINNED_WGSL.into()),
        });

        let cam_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-outline-mask-cam-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX)],
        });
        let skin_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-outline-mask-skin-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });

        let inst_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-outline-mask-inst-pl"),
            bind_group_layouts: &[Some(&cam_bgl)],
            immediate_size: 0,
        });
        let skin_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-outline-mask-skin-pl"),
            bind_group_layouts: &[Some(&cam_bgl), Some(&skin_bgl)],
            immediate_size: 0,
        });

        let depth_stencil = Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        });

        let inst_buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &OUTLINE_MASK_VERTEX_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<InstanceData>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &OUTLINE_MASK_INSTANCE_ATTRS,
            }),
        ];
        let instanced_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-outline-mask-instanced-pipeline"),
            layout: Some(&inst_pl),
            vertex: wgpu::VertexState {
                module: &inst_shader,
                entry_point: Some("vs_mask"),
                compilation_options: Default::default(),
                buffers: &inst_buffers,
            },
            fragment: Some(wgpu::FragmentState {
                module: &inst_shader,
                entry_point: Some("fs_mask"),
                compilation_options: Default::default(),
                targets: &color_target(OUTLINE_MASK_FORMAT, None),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: depth_stencil.clone(),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let skin_buffers = [Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuSkinVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &SKIN_VERTEX_ATTRS,
        })];
        let skinned_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-outline-mask-skinned-pipeline"),
            layout: Some(&skin_pl),
            vertex: wgpu::VertexState {
                module: &skin_shader,
                entry_point: Some("vs_skin_mask"),
                compilation_options: Default::default(),
                buffers: &skin_buffers,
            },
            fragment: Some(wgpu::FragmentState {
                module: &skin_shader,
                entry_point: Some("fs_skin_mask"),
                compilation_options: Default::default(),
                targets: &color_target(OUTLINE_MASK_FORMAT, None),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let camera_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-outline-mask-cam-ub"),
            contents: bytemuck::bytes_of(&OutlineCameraUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let camera_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-outline-mask-cam-bg"),
            layout: &cam_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buf.as_entire_binding(),
            }],
        });

        Self {
            instanced_pipeline,
            skinned_pipeline,
            skin_bgl,
            camera_buf,
            camera_bg,
        }
    }

    /// Uploads `camera.view_proj()` prior to recording silhouette mask draws.
    pub fn upload_camera(&self, queue: &wgpu::Queue, camera: &Camera) {
        let u = OutlineCameraUniforms {
            view_proj: camera.view_proj().to_cols_array_2d(),
        };
        queue.write_buffer(&self.camera_buf, 0, bytemuck::bytes_of(&u));
    }

    /// `@group(1)` [`crate::SkinnedDrawUniforms`] bind-group layout for skinned mask draws.
    #[inline]
    pub fn skin_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.skin_bgl
    }

    /// Creates a `@group(1)` skinned-draw bind group over a [`crate::SkinnedDrawUniforms`] buffer.
    pub fn create_skin_bind_group(
        &self,
        device: &wgpu::Device,
        skin_uniform_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-outline-mask-skin-bg"),
            layout: &self.skin_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: skin_uniform_buf.as_entire_binding(),
            }],
        })
    }

    /// Stamps `instance_range` of an [`InstancedMeshPass`] into an active outline mask pass
    /// (call [`Self::upload_camera`] and [`EffectComposer::begin_outline_mask`] first).
    pub fn draw_instanced(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        mesh_pass: &InstancedMeshPass,
        instance_range: Range<u32>,
    ) {
        let start = instance_range.start.min(mesh_pass.count());
        let end = instance_range.end.min(mesh_pass.count());
        self.draw_instanced_buffers(
            pass,
            mesh_pass.vertex_buffer(),
            mesh_pass.index_buffer(),
            mesh_pass.index_count(),
            mesh_pass.instance_buffer(),
            start..end,
        );
    }

    /// Stamps `instance_range` from raw `(GpuVertex, u16 index, InstanceData)` buffers into `pass`.
    pub fn draw_instanced_buffers(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        vertex_buf: &wgpu::Buffer,
        index_buf: &wgpu::Buffer,
        index_count: u32,
        instance_buf: &wgpu::Buffer,
        instance_range: Range<u32>,
    ) {
        if instance_range.start >= instance_range.end || index_count == 0 {
            return;
        }
        pass.set_pipeline(&self.instanced_pipeline);
        pass.set_bind_group(0, &self.camera_bg, &[]);
        pass.set_vertex_buffer(0, vertex_buf.slice(..));
        pass.set_vertex_buffer(1, instance_buf.slice(..));
        pass.set_index_buffer(index_buf.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..index_count, 0, instance_range);
    }

    /// Stamps a [`GpuSkinVertex`] mesh using `skin_bind_group` into an active outline mask pass.
    pub fn draw_skinned_buffers(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        skin_bind_group: &wgpu::BindGroup,
        vertex_buf: &wgpu::Buffer,
        index_buf: &wgpu::Buffer,
        index_count: u32,
    ) {
        if index_count == 0 {
            return;
        }
        pass.set_pipeline(&self.skinned_pipeline);
        pass.set_bind_group(0, &self.camera_bg, &[]);
        pass.set_bind_group(1, skin_bind_group, &[]);
        pass.set_vertex_buffer(0, vertex_buf.slice(..));
        pass.set_index_buffer(index_buf.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..index_count, 0, 0..1);
    }
}

#[derive(Debug)]
struct OutlineOverlayPipelines {
    shader: wgpu::ShaderModule,
    bgl: wgpu::BindGroupLayout,
    pl: wgpu::PipelineLayout,
    pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
}

impl OutlineOverlayPipelines {
    fn new(device: &wgpu::Device, multisampled_scene_depth: bool) -> Self {
        let depth_decl = if multisampled_scene_depth {
            SSAO_DEPTH_MSAA_DECL
        } else {
            SSAO_DEPTH_1X_DECL
        };
        let src = format!("{FULLSCREEN_VS_WGSL}\n{depth_decl}\n{OUTLINE_OVERLAY_BODY_WGSL}");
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
            create_fullscreen_pipeline(
                device,
                "relic-outline-overlay-pipeline",
                &pl,
                &shader,
                "fs_outline",
                FXAA_INTERMEDIATE_FORMAT,
                Some(wgpu::BlendState::ALPHA_BLENDING),
            ),
        );
        Self {
            shader,
            bgl,
            pl,
            pipelines,
        }
    }

    fn ensure_format(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        if self.pipelines.contains_key(&format) {
            return;
        }
        let pipeline = create_fullscreen_pipeline(
            device,
            "relic-outline-overlay-pipeline",
            &self.pl,
            &self.shader,
            "fs_outline",
            format,
            Some(wgpu::BlendState::ALPHA_BLENDING),
        );
        self.pipelines.insert(format, pipeline);
    }
}

#[derive(Debug)]
struct SsaoPipelines {
    ssao_bgl: wgpu::BindGroupLayout,
    blur_bgl: wgpu::BindGroupLayout,
    ssao_pipeline: wgpu::RenderPipeline,
    blur_pipeline: wgpu::RenderPipeline,
}

impl SsaoPipelines {
    fn new(device: &wgpu::Device, multisampled: bool) -> Self {
        let depth_decl = if multisampled {
            SSAO_DEPTH_MSAA_DECL
        } else {
            SSAO_DEPTH_1X_DECL
        };
        let ssao_src = format!("{FULLSCREEN_VS_WGSL}\n{depth_decl}\n{SSAO_BODY_WGSL}");
        let blur_src = format!("{FULLSCREEN_VS_WGSL}\n{depth_decl}\n{SSAO_BLUR_BODY_WGSL}");

        let ssao_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-ssao-shader"),
            source: wgpu::ShaderSource::Wgsl(ssao_src.into()),
        });
        let blur_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-ssao-blur-shader"),
            source: wgpu::ShaderSource::Wgsl(blur_src.into()),
        });

        let depth_entry = wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled,
            },
            count: None,
        };

        let ssao_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ssao-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::FRAGMENT), depth_entry],
        });
        let blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ssao-blur-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                depth_entry,
                sampled_texture_entry(2),
            ],
        });

        let ssao_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-ssao-pl"),
            bind_group_layouts: &[Some(&ssao_bgl)],
            immediate_size: 0,
        });
        let blur_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-ssao-blur-pl"),
            bind_group_layouts: &[Some(&blur_bgl)],
            immediate_size: 0,
        });

        let ssao_pipeline = create_fullscreen_pipeline(
            device,
            "relic-ssao-pipeline",
            &ssao_pl,
            &ssao_shader,
            "fs_ssao",
            AO_COLOR_FORMAT,
            None,
        );
        let blur_pipeline = create_fullscreen_pipeline(
            device,
            "relic-ssao-blur-pipeline",
            &blur_pl,
            &blur_shader,
            "fs_ssao_blur",
            AO_COLOR_FORMAT,
            None,
        );

        Self {
            ssao_bgl,
            blur_bgl,
            ssao_pipeline,
            blur_pipeline,
        }
    }
}

#[derive(Debug)]
struct BloomMip {
    width: u32,
    height: u32,
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
}

#[derive(Debug)]
struct SsaoAttachments {
    width: u32,
    height: u32,
    _ao_raw_tex: wgpu::Texture,
    ao_raw_view: wgpu::TextureView,
    _ao_blur_tex: wgpu::Texture,
    ao_blur_view: wgpu::TextureView,
    ssao_bg: wgpu::BindGroup,
    ssao_blur_bg: wgpu::BindGroup,
}

#[derive(Debug)]
struct BloomAttachments {
    bloom_mips: Vec<BloomMip>,
    bloom_down_bgs: Vec<wgpu::BindGroup>,
    bloom_up_bgs: Vec<wgpu::BindGroup>,
}

#[derive(Debug)]
struct FxaaAttachments {
    width: u32,
    height: u32,
    _fxaa_ldr_tex: wgpu::Texture,
    fxaa_ldr_view: wgpu::TextureView,
    fxaa_bg: wgpu::BindGroup,
}

#[derive(Debug)]
struct OutlineAttachments {
    width: u32,
    height: u32,
    _outline_mask_tex: wgpu::Texture,
    outline_mask_view: wgpu::TextureView,
    _outline_depth_tex: wgpu::Texture,
    outline_depth_view: wgpu::TextureView,
    outline_bg: wgpu::BindGroup,
}

#[derive(Debug)]
struct PostAttachments {
    _dummy_ao_tex: wgpu::Texture,
    dummy_ao_view: wgpu::TextureView,
    _dummy_bloom_tex: wgpu::Texture,
    dummy_bloom_view: wgpu::TextureView,
    ssao: Option<SsaoAttachments>,
    bloom: Option<BloomAttachments>,
    fxaa: Option<FxaaAttachments>,
    outline: Option<OutlineAttachments>,
    composite_bg: wgpu::BindGroup,
    composite_bg_dirty: bool,
}

fn create_2d_attachment(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        label: Some(label),
        ..Default::default()
    });
    (tex, view)
}

fn create_fullscreen_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    fs_entry: &str,
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_fullscreen"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fs_entry),
            compilation_options: Default::default(),
            targets: &color_target(format, blend),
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

/// Multi-stage HDR post-processing pipeline owning an `Rgba16Float` + `Depth32Float` scene
/// [`OffscreenTarget`] and executing SSAO, dual-filter HDR Bloom, ACES / AgX / Reinhard tone
/// mapping, and FXAA 3.11 anti-aliasing into any output target or swapchain view.
#[derive(Debug)]
pub struct EffectComposer {
    device: wgpu::Device,
    config: PostProcessConfig,
    hdr_target: OffscreenTarget,
    targets_released: bool,
    linear_sampler: wgpu::Sampler,
    ssao_1x: OnceLock<SsaoPipelines>,
    ssao_msaa: OnceLock<SsaoPipelines>,
    ssao_uniform_buf: wgpu::Buffer,
    bloom_bgl: wgpu::BindGroupLayout,
    bloom_prefilter_pipeline: wgpu::RenderPipeline,
    bloom_downsample_pipeline: wgpu::RenderPipeline,
    bloom_upsample_pipeline: wgpu::RenderPipeline,
    bloom_down_ubos: [wgpu::Buffer; MAX_BLOOM_MIPS],
    bloom_up_ubos: [wgpu::Buffer; MAX_BLOOM_MIPS],
    composite_shader: wgpu::ShaderModule,
    composite_bgl: wgpu::BindGroupLayout,
    composite_pl: wgpu::PipelineLayout,
    composite_pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    composite_uniform_buf: wgpu::Buffer,
    fxaa_shader: wgpu::ShaderModule,
    fxaa_bgl: wgpu::BindGroupLayout,
    fxaa_pl: wgpu::PipelineLayout,
    fxaa_pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    fxaa_uniform_buf: wgpu::Buffer,
    outline_mask_pipeline: OnceLock<OutlineMaskPipeline>,
    outline_1x: Option<OutlineOverlayPipelines>,
    outline_msaa: Option<OutlineOverlayPipelines>,
    outline_uniform_buf: wgpu::Buffer,
    attachments: PostAttachments,
}

impl EffectComposer {
    /// Allocates an [`EffectComposer`] with [`PostProcessConfig::default()`] and an HDR scene
    /// target of `(width, height)` with `samples` (`1` or `4`).
    pub fn new(device: &wgpu::Device, width: u32, height: u32, samples: u32) -> Self {
        Self::with_config(device, width, height, samples, PostProcessConfig::default())
    }

    /// Allocates an [`EffectComposer`] with [`DEFAULT_SAMPLES`] (`4×` MSAA) and default config.
    pub fn default_hdr(device: &wgpu::Device, width: u32, height: u32) -> Self {
        Self::new(device, width, height, DEFAULT_SAMPLES)
    }

    /// Allocates an [`EffectComposer`] with explicit `(width, height, samples, config)`.
    pub fn with_config(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        samples: u32,
        config: PostProcessConfig,
    ) -> Self {
        let samples = sanitize_samples(samples);
        let hdr_formats = TargetFormats {
            color: HDR_COLOR_FORMAT,
            depth: DEPTH_FORMAT,
            samples,
        };
        let hdr_target = OffscreenTarget::new(device, width, height, hdr_formats);

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("relic-post-linear-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let ssao_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-ssao-ub"),
            contents: bytemuck::bytes_of(&SsaoUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let bloom_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-bloom-shader"),
            source: wgpu::ShaderSource::Wgsl(BLOOM_WGSL.into()),
        });
        let bloom_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-bloom-bgl"),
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
        let bloom_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-bloom-pl"),
            bind_group_layouts: &[Some(&bloom_bgl)],
            immediate_size: 0,
        });
        let bloom_prefilter_pipeline = create_fullscreen_pipeline(
            device,
            "relic-bloom-prefilter-pipeline",
            &bloom_pl,
            &bloom_shader,
            "fs_bloom_prefilter",
            HDR_COLOR_FORMAT,
            None,
        );
        let bloom_downsample_pipeline = create_fullscreen_pipeline(
            device,
            "relic-bloom-downsample-pipeline",
            &bloom_pl,
            &bloom_shader,
            "fs_bloom_downsample",
            HDR_COLOR_FORMAT,
            None,
        );
        let additive_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let bloom_upsample_pipeline = create_fullscreen_pipeline(
            device,
            "relic-bloom-upsample-pipeline",
            &bloom_pl,
            &bloom_shader,
            "fs_bloom_upsample",
            HDR_COLOR_FORMAT,
            Some(additive_blend),
        );

        let bloom_down_ubos = std::array::from_fn(|i| {
            let label = format!("relic-bloom-down-ub-{i}");
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&label),
                contents: bytemuck::bytes_of(&BloomPassUniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });
        let bloom_up_ubos = std::array::from_fn(|i| {
            let label = format!("relic-bloom-up-ub-{i}");
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&label),
                contents: bytemuck::bytes_of(&BloomPassUniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });

        let composite_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-composite-shader"),
            source: wgpu::ShaderSource::Wgsl(COMPOSITE_WGSL.into()),
        });
        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-composite-bgl"),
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
            ],
        });
        let composite_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-composite-pl"),
            bind_group_layouts: &[Some(&composite_bgl)],
            immediate_size: 0,
        });
        let composite_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-composite-ub"),
            contents: bytemuck::bytes_of(&CompositeUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let fxaa_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-fxaa-shader"),
            source: wgpu::ShaderSource::Wgsl(FXAA_WGSL.into()),
        });
        let fxaa_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-fxaa-bgl"),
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
        let fxaa_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-fxaa-pl"),
            bind_group_layouts: &[Some(&fxaa_bgl)],
            immediate_size: 0,
        });
        let fxaa_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-fxaa-ub"),
            contents: bytemuck::bytes_of(&FxaaUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let mut composite_pipelines = HashMap::new();
        composite_pipelines.insert(
            FXAA_INTERMEDIATE_FORMAT,
            create_fullscreen_pipeline(
                device,
                "relic-composite-pipeline",
                &composite_pl,
                &composite_shader,
                "fs_composite",
                FXAA_INTERMEDIATE_FORMAT,
                None,
            ),
        );
        let mut fxaa_pipelines = HashMap::new();
        fxaa_pipelines.insert(
            FXAA_INTERMEDIATE_FORMAT,
            create_fullscreen_pipeline(
                device,
                "relic-fxaa-pipeline",
                &fxaa_pl,
                &fxaa_shader,
                "fs_fxaa",
                FXAA_INTERMEDIATE_FORMAT,
                None,
            ),
        );

        let outline_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-outline-overlay-ub"),
            contents: bytemuck::bytes_of(&OutlineOverlayUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let (dummy_ao_tex, dummy_ao_view) =
            create_2d_attachment(device, "relic-post-dummy-ao", 1, 1, AO_COLOR_FORMAT);
        let (dummy_bloom_tex, dummy_bloom_view) =
            create_2d_attachment(device, "relic-post-dummy-bloom", 1, 1, HDR_COLOR_FORMAT);
        let composite_bg = Self::build_composite_bg(
            device,
            &composite_bgl,
            &composite_uniform_buf,
            &linear_sampler,
            hdr_target.resolve_view(),
            &dummy_ao_view,
            &dummy_bloom_view,
        );
        let attachments = PostAttachments {
            _dummy_ao_tex: dummy_ao_tex,
            dummy_ao_view,
            _dummy_bloom_tex: dummy_bloom_tex,
            dummy_bloom_view,
            ssao: None,
            bloom: None,
            fxaa: None,
            outline: None,
            composite_bg,
            composite_bg_dirty: false,
        };

        Self {
            device: device.clone(),
            config,
            hdr_target,
            targets_released: false,
            linear_sampler,
            ssao_1x: OnceLock::new(),
            ssao_msaa: OnceLock::new(),
            ssao_uniform_buf,
            bloom_bgl,
            bloom_prefilter_pipeline,
            bloom_downsample_pipeline,
            bloom_upsample_pipeline,
            bloom_down_ubos,
            bloom_up_ubos,
            composite_shader,
            composite_bgl,
            composite_pl,
            composite_pipelines,
            composite_uniform_buf,
            fxaa_shader,
            fxaa_bgl,
            fxaa_pl,
            fxaa_pipelines,
            fxaa_uniform_buf,
            outline_mask_pipeline: OnceLock::new(),
            outline_1x: None,
            outline_msaa: None,
            outline_uniform_buf,
            attachments,
        }
    }

    fn build_composite_bg(
        device: &wgpu::Device,
        composite_bgl: &wgpu::BindGroupLayout,
        composite_uniform_buf: &wgpu::Buffer,
        linear_sampler: &wgpu::Sampler,
        hdr_view: &wgpu::TextureView,
        ao_view: &wgpu::TextureView,
        bloom_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-composite-bg"),
            layout: composite_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: composite_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(ao_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(bloom_view),
                },
            ],
        })
    }

    #[inline]
    fn active_ssao_pipelines(&self, device: &wgpu::Device) -> &SsaoPipelines {
        if self.hdr_target.samples() > 1 {
            self.ssao_msaa
                .get_or_init(|| SsaoPipelines::new(device, true))
        } else {
            self.ssao_1x
                .get_or_init(|| SsaoPipelines::new(device, false))
        }
    }

    #[inline]
    fn active_outline_pipelines_mut(
        &mut self,
        device: &wgpu::Device,
    ) -> &mut OutlineOverlayPipelines {
        if self.hdr_target.samples() > 1 {
            self.outline_msaa
                .get_or_insert_with(|| OutlineOverlayPipelines::new(device, true))
        } else {
            self.outline_1x
                .get_or_insert_with(|| OutlineOverlayPipelines::new(device, false))
        }
    }

    fn ensure_ssao_attachments(&mut self, device: &wgpu::Device) {
        if self.attachments.ssao.is_some() {
            return;
        }
        let (w, h) = (self.hdr_target.width(), self.hdr_target.height());
        let (ao_w, ao_h) = (w.div_ceil(2).max(1), h.div_ceil(2).max(1));
        let hdr_depth = self
            .hdr_target
            .depth_view()
            .unwrap_or_else(|| unreachable!());
        let (ao_raw_tex, ao_raw_view) =
            create_2d_attachment(device, "relic-ssao-raw", ao_w, ao_h, AO_COLOR_FORMAT);
        let (ao_blur_tex, ao_blur_view) =
            create_2d_attachment(device, "relic-ssao-blur", ao_w, ao_h, AO_COLOR_FORMAT);
        let ssao_pipes = self.active_ssao_pipelines(device);
        let ssao_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-ssao-bg"),
            layout: &ssao_pipes.ssao_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.ssao_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(hdr_depth),
                },
            ],
        });
        let ssao_blur_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-ssao-blur-bg"),
            layout: &ssao_pipes.blur_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.ssao_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(hdr_depth),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&ao_raw_view),
                },
            ],
        });
        self.attachments.ssao = Some(SsaoAttachments {
            width: ao_w,
            height: ao_h,
            _ao_raw_tex: ao_raw_tex,
            ao_raw_view,
            _ao_blur_tex: ao_blur_tex,
            ao_blur_view,
            ssao_bg,
            ssao_blur_bg,
        });
        self.attachments.composite_bg_dirty = true;
    }

    fn ensure_bloom_attachments(&mut self, device: &wgpu::Device) {
        if self.attachments.bloom.is_some() {
            return;
        }
        let (w, h) = (self.hdr_target.width(), self.hdr_target.height());
        let mut bloom_mips = Vec::with_capacity(MAX_BLOOM_MIPS);
        let mut mw = (w / 2).max(1);
        let mut mh = (h / 2).max(1);
        for level in 0..MAX_BLOOM_MIPS {
            let label = format!("relic-bloom-mip-{level}");
            let (tex, view) = create_2d_attachment(device, &label, mw, mh, HDR_COLOR_FORMAT);
            bloom_mips.push(BloomMip {
                width: mw,
                height: mh,
                _texture: tex,
                view,
            });
            if mw == 1 && mh == 1 {
                break;
            }
            mw = (mw / 2).max(1);
            mh = (mh / 2).max(1);
        }

        let mut bloom_down_bgs = Vec::with_capacity(bloom_mips.len());
        for level in 0..bloom_mips.len() {
            let src_view = if level == 0 {
                self.hdr_target.resolve_view()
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
            bloom_mips,
            bloom_down_bgs,
            bloom_up_bgs,
        });
        self.attachments.composite_bg_dirty = true;
    }

    fn ensure_fxaa_attachments(&mut self, device: &wgpu::Device) {
        if self.attachments.fxaa.is_some() {
            return;
        }
        let (w, h) = (self.hdr_target.width(), self.hdr_target.height());
        let (fxaa_ldr_tex, fxaa_ldr_view) =
            create_2d_attachment(device, "relic-fxaa-ldr", w, h, FXAA_INTERMEDIATE_FORMAT);
        let fxaa_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-fxaa-bg"),
            layout: &self.fxaa_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.fxaa_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&fxaa_ldr_view),
                },
            ],
        });
        self.attachments.fxaa = Some(FxaaAttachments {
            width: w,
            height: h,
            _fxaa_ldr_tex: fxaa_ldr_tex,
            fxaa_ldr_view,
            fxaa_bg,
        });
    }

    fn ensure_composite_bg(&mut self, device: &wgpu::Device) {
        if !self.attachments.composite_bg_dirty {
            return;
        }
        let ao_view = self
            .attachments
            .ssao
            .as_ref()
            .map_or(&self.attachments.dummy_ao_view, |s| &s.ao_blur_view);
        let bloom_view = self
            .attachments
            .bloom
            .as_ref()
            .and_then(|b| b.bloom_mips.first())
            .map_or(&self.attachments.dummy_bloom_view, |m| &m.view);
        self.attachments.composite_bg = Self::build_composite_bg(
            device,
            &self.composite_bgl,
            &self.composite_uniform_buf,
            &self.linear_sampler,
            self.hdr_target.resolve_view(),
            ao_view,
            bloom_view,
        );
        self.attachments.composite_bg_dirty = false;
    }

    fn invalidate_attachments(&mut self, device: &wgpu::Device) {
        self.attachments.ssao = None;
        self.attachments.bloom = None;
        self.attachments.fxaa = None;
        self.attachments.outline = None;
        self.attachments.composite_bg_dirty = true;
        self.ensure_composite_bg(device);
    }

    /// Lazily allocates the `1×` [`OUTLINE_MASK_FORMAT`] (`R8Unorm`) + `Depth32Float` silhouette
    /// mask attachments and initializes [`OutlineMaskPipeline`] prior to calling
    /// [`Self::begin_outline_mask`].
    pub fn prepare_outline_mask(&mut self, device: &wgpu::Device) {
        let _ = self
            .outline_mask_pipeline
            .get_or_init(|| OutlineMaskPipeline::new(device));
        if self.attachments.outline.is_some() {
            return;
        }
        let (w, h) = (self.hdr_target.width(), self.hdr_target.height());
        let (outline_mask_tex, outline_mask_view) =
            create_2d_attachment(device, "relic-outline-mask", w, h, OUTLINE_MASK_FORMAT);
        let (outline_depth_tex, outline_depth_view) =
            create_2d_attachment(device, "relic-outline-depth", w, h, DEPTH_FORMAT);
        let _ = self.active_outline_pipelines_mut(device);
        let outline_bgl = if self.hdr_target.samples() > 1 {
            &self
                .outline_msaa
                .as_ref()
                .unwrap_or_else(|| unreachable!())
                .bgl
        } else {
            &self
                .outline_1x
                .as_ref()
                .unwrap_or_else(|| unreachable!())
                .bgl
        };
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
                    resource: wgpu::BindingResource::TextureView(&outline_mask_view),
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
            outline_bg,
        });
    }

    /// Releases any allocated selection-outline mask + depth textures when no outlined nodes are
    /// active.
    pub fn release_outline_attachments(&mut self) {
        self.attachments.outline = None;
    }

    /// Returns `true` if half-resolution SSAO attachments are currently allocated on the GPU.
    #[inline]
    pub fn has_ssao_attachments(&self) -> bool {
        self.attachments.ssao.is_some()
    }

    /// Returns `true` if the HDR bloom mip pyramid is currently allocated on the GPU.
    #[inline]
    pub fn has_bloom_attachments(&self) -> bool {
        self.attachments.bloom.is_some()
    }

    /// Returns `true` if the intermediate FXAA LDR texture is currently allocated on the GPU.
    #[inline]
    pub fn has_fxaa_attachments(&self) -> bool {
        self.attachments.fxaa.is_some()
    }

    /// Returns `true` if the `R8Unorm` outline mask + depth textures are currently allocated.
    #[inline]
    pub fn has_outline_attachments(&self) -> bool {
        self.attachments.outline.is_some()
    }

    /// Returns `true` if either `1×` or `4×` MSAA SSAO render pipelines have been compiled.
    #[inline]
    pub fn has_ssao_pipelines(&self) -> bool {
        self.ssao_1x.get().is_some() || self.ssao_msaa.get().is_some()
    }

    /// Returns `true` if outline mask or overlay render pipelines have been compiled.
    #[inline]
    pub fn has_outline_pipelines(&self) -> bool {
        self.outline_mask_pipeline.get().is_some()
            || self.outline_1x.is_some()
            || self.outline_msaa.is_some()
    }

    /// Estimated GPU memory in bytes of currently allocated optional post-processing attachments
    /// (SSAO, Bloom, FXAA, and Outline mask/depth, excluding the base [`Self::hdr_target`]).
    pub fn estimated_post_attachment_bytes(&self) -> u64 {
        let mut total = 0_u64;
        if let Some(s) = &self.attachments.ssao {
            total += u64::from(s.width) * u64::from(s.height) * 2;
        }
        if let Some(b) = &self.attachments.bloom {
            for m in &b.bloom_mips {
                total += u64::from(m.width) * u64::from(m.height) * 8;
            }
        }
        if let Some(f) = &self.attachments.fxaa {
            total += u64::from(f.width) * u64::from(f.height) * 4;
        }
        if let Some(o) = &self.attachments.outline {
            // R8Unorm mask (1 Bpp) + Depth32Float (4 Bpp).
            total += u64::from(o.width) * u64::from(o.height) * 5;
        }
        total
    }

    /// Rebuilds the HDR scene target with `samples` (`1` or `4`) and returns the updated composer.
    #[must_use]
    pub fn with_samples(mut self, device: &wgpu::Device, samples: u32) -> Self {
        self.set_samples(device, samples);
        self
    }

    /// Updates the MSAA sample count (`1` or `4`) of [`Self::hdr_target`], reallocating attachments
    /// only when the sanitized sample count changes. Returns `true` if reallocated.
    pub fn set_samples(&mut self, device: &wgpu::Device, samples: u32) -> bool {
        let s = sanitize_samples(samples);
        if self.hdr_target.samples() == s {
            return false;
        }
        let formats = TargetFormats {
            samples: s,
            ..self.hdr_target.formats()
        };
        self.hdr_target = OffscreenTarget::new(
            device,
            self.hdr_target.width(),
            self.hdr_target.height(),
            formats,
        );
        self.invalidate_attachments(device);
        self.targets_released = false;
        true
    }

    /// Width of the internal HDR scene target in pixels.
    #[inline]
    pub fn width(&self) -> u32 {
        self.hdr_target.width()
    }

    /// Height of the internal HDR scene target in pixels.
    #[inline]
    pub fn height(&self) -> u32 {
        self.hdr_target.height()
    }

    /// MSAA sample count (`1` or `4`) of the internal HDR scene target.
    #[inline]
    pub fn samples(&self) -> u32 {
        self.hdr_target.samples()
    }

    /// The `Rgba16Float` + `Depth32Float` [`OffscreenTarget`] into which the 3D scene should render
    /// before calling [`Self::encode_post`].
    #[inline]
    pub fn hdr_target(&self) -> &OffscreenTarget {
        &self.hdr_target
    }

    /// [`TargetFormats`] (`Rgba16Float`, `Depth32Float`, `samples`) that 3D passes must be
    /// compiled against when drawing into [`Self::hdr_target`].
    #[inline]
    pub fn hdr_formats(&self) -> TargetFormats {
        self.hdr_target.formats()
    }

    /// Active [`PostProcessConfig`].
    #[inline]
    pub fn config(&self) -> &PostProcessConfig {
        &self.config
    }

    /// Mutable reference to the active [`PostProcessConfig`].
    #[inline]
    pub fn config_mut(&mut self) -> &mut PostProcessConfig {
        &mut self.config
    }

    /// Replaces the active [`PostProcessConfig`], immediately freeing any optional GPU attachments
    /// whose stage is now disabled.
    pub fn set_config(&mut self, config: PostProcessConfig) {
        self.config = config;
        if !(config.ssao.enabled && config.ssao.intensity > 0.0)
            && self.attachments.ssao.take().is_some()
        {
            self.attachments.composite_bg_dirty = true;
        }
        if !(config.bloom.enabled && config.bloom.intensity > 0.0)
            && self.attachments.bloom.take().is_some()
        {
            self.attachments.composite_bg_dirty = true;
        }
        if !config.fxaa {
            self.attachments.fxaa = None;
        }
        if !(config.outline.enabled && config.outline.thickness_px > 0.0) {
            self.attachments.outline = None;
        }
    }

    /// Resizes the HDR target and invalidates cached optional post-processing attachments in
    /// place when `(width, height)` (clamped to `>= 1`) changes. Returns `true` if reallocated.
    pub fn ensure_size(&mut self, device: &wgpu::Device, width: u32, height: u32) -> bool {
        self.targets_released = false;
        if !self.hdr_target.ensure_size(device, width, height) {
            return false;
        }
        self.invalidate_attachments(device);
        true
    }

    /// Releases screen-sized HDR, SSAO, Bloom, FXAA, and outline offscreen textures down to a
    /// minimal `1 × 1` placeholder while keeping all compiled [`wgpu::RenderPipeline`]s, shader
    /// modules, layouts, samplers, and uniform buffers warm for zero-stall resizing on the next
    /// [`Self::ensure_size`].
    pub fn release_targets(&mut self) {
        let device = self.device.clone();
        self.hdr_target.ensure_size(&device, 1, 1);
        self.invalidate_attachments(&device);
        self.targets_released = true;
    }

    /// Returns `true` when screen-sized post-processing attachments are resident (i.e. not
    /// currently shrunk by [`Self::release_targets`]).
    #[inline]
    pub fn has_active_targets(&self) -> bool {
        !self.targets_released
    }

    /// Begins the HDR scene render pass on [`Self::hdr_target`], clearing color to `clear` and
    /// depth to `1.0`.
    #[inline]
    pub fn begin_hdr<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
        clear: wgpu::Color,
    ) -> wgpu::RenderPass<'e> {
        self.hdr_target.begin(encoder, clear)
    }

    /// `1×` [`OUTLINE_MASK_FORMAT`] (`R8Unorm`) selection silhouette mask view populated via
    /// [`Self::begin_outline_mask`], or `None` when outline attachments have not been prepared.
    #[inline]
    pub fn outline_mask_view(&self) -> Option<&wgpu::TextureView> {
        self.attachments
            .outline
            .as_ref()
            .map(|o| &o.outline_mask_view)
    }

    /// `1×` `Depth32Float` depth view paired with [`Self::outline_mask_view`] for visible vs
    /// occluded silhouette outline testing, or `None` when outline attachments have not been
    /// prepared.
    #[inline]
    pub fn outline_depth_view(&self) -> Option<&wgpu::TextureView> {
        self.attachments
            .outline
            .as_ref()
            .map(|o| &o.outline_depth_view)
    }

    /// Lazily compiled [`OutlineMaskPipeline`] ready to stamp instanced or skinned meshes inside
    /// [`Self::begin_outline_mask`].
    #[inline]
    pub fn outline_pipeline(&self, device: &wgpu::Device) -> &OutlineMaskPipeline {
        self.outline_mask_pipeline
            .get_or_init(|| OutlineMaskPipeline::new(device))
    }

    /// Begins the `1×` silhouette mask render pass, clearing `.r` to `0.0` and mask depth to `1.0`.
    ///
    /// Call [`Self::prepare_outline_mask`] first; returns `None` if outline attachments are not
    /// currently allocated.
    pub fn begin_outline_mask<'e>(
        &'e self,
        encoder: &'e mut wgpu::CommandEncoder,
    ) -> Option<wgpu::RenderPass<'e>> {
        let outline = self.attachments.outline.as_ref()?;
        Some(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-outline-mask-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &outline.outline_mask_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &outline.outline_depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        }))
    }

    fn ensure_composite_pipeline(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        if self.composite_pipelines.contains_key(&format) {
            return;
        }
        let pipeline = create_fullscreen_pipeline(
            device,
            "relic-composite-pipeline",
            &self.composite_pl,
            &self.composite_shader,
            "fs_composite",
            format,
            None,
        );
        self.composite_pipelines.insert(format, pipeline);
    }

    fn ensure_fxaa_pipeline(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        if self.fxaa_pipelines.contains_key(&format) {
            return;
        }
        let pipeline = create_fullscreen_pipeline(
            device,
            "relic-fxaa-pipeline",
            &self.fxaa_pl,
            &self.fxaa_shader,
            "fs_fxaa",
            format,
            None,
        );
        self.fxaa_pipelines.insert(format, pipeline);
    }

    /// Executes all enabled post-processing stages (SSAO + bilateral blur, dual-filter HDR bloom,
    /// tone-mapping composite, and FXAA 3.11) from [`Self::hdr_target`] into `output`.
    pub fn encode_post(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &Camera,
        output: &OffscreenTarget,
    ) {
        self.encode_post_to_view(
            device,
            queue,
            encoder,
            camera,
            output.resolve_view(),
            output.formats().color,
            output.width(),
            output.height(),
        );
    }

    /// Executes all enabled post-processing stages from [`Self::hdr_target`] into an arbitrary
    /// `1×` destination `dst_view` (`dst_format`, `width × height`).
    pub fn encode_post_to_view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &Camera,
        dst_view: &wgpu::TextureView,
        dst_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) {
        let _ = (width, height);
        let hdr_w = self.hdr_target.width().max(1) as f32;
        let hdr_h = self.hdr_target.height().max(1) as f32;

        let run_ssao = self.config.ssao.enabled && self.config.ssao.intensity > 0.0;
        let run_bloom = self.config.bloom.enabled && self.config.bloom.intensity > 0.0;
        let run_fxaa = self.config.fxaa;
        let run_outline = self.config.outline.enabled
            && self.config.outline.thickness_px > 0.0
            && self.attachments.outline.is_some();

        // Lazily allocate enabled optional stages and release disabled ones immediately.
        if run_ssao {
            self.ensure_ssao_attachments(device);
        } else if self.attachments.ssao.take().is_some() {
            self.attachments.composite_bg_dirty = true;
        }
        if run_bloom {
            self.ensure_bloom_attachments(device);
        } else if self.attachments.bloom.take().is_some() {
            self.attachments.composite_bg_dirty = true;
        }
        if run_fxaa {
            self.ensure_fxaa_attachments(device);
        } else {
            self.attachments.fxaa = None;
        }
        if !(self.config.outline.enabled && self.config.outline.thickness_px > 0.0) {
            self.attachments.outline = None;
        }
        self.ensure_composite_bg(device);

        // Stage 1: Depth-reconstructed SSAO + 5x5 depth-aware cross-bilateral blur.
        if run_ssao && let Some(ssao_att) = &self.attachments.ssao {
            let proj = camera.proj_matrix();
            let inv_proj = proj.inverse();
            let ssao_u = SsaoUniforms {
                proj: proj.to_cols_array_2d(),
                inv_proj: inv_proj.to_cols_array_2d(),
                viewport: [hdr_w, hdr_h, 1.0 / hdr_w, 1.0 / hdr_h],
                params: [
                    self.config.ssao.radius.max(0.01),
                    self.config.ssao.bias.max(0.0),
                    self.config.ssao.intensity.max(0.0),
                    0.0,
                ],
            };
            queue.write_buffer(&self.ssao_uniform_buf, 0, bytemuck::bytes_of(&ssao_u));

            let ssao_pipes = self.active_ssao_pipelines(device);

            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("relic-ssao-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &ssao_att.ao_raw_view,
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
                pass.set_pipeline(&ssao_pipes.ssao_pipeline);
                pass.set_bind_group(0, &ssao_att.ssao_bg, &[]);
                pass.draw(0..3, 0..1);
            }

            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("relic-ssao-blur-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &ssao_att.ao_blur_view,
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
                pass.set_pipeline(&ssao_pipes.blur_pipeline);
                pass.set_bind_group(0, &ssao_att.ssao_blur_bg, &[]);
                pass.draw(0..3, 0..1);
            }
        }

        // Stage 2: Jimenez 13-tap dual-filter HDR bloom mip pyramid + 9-tap tent additive upsample.
        if run_bloom && let Some(bloom_att) = &self.attachments.bloom {
            let mip_count = bloom_att.bloom_mips.len();
            let threshold = self.config.bloom.threshold.max(0.0);
            let knee = self.config.bloom.knee.max(1e-4);
            let tent_radius = self.config.bloom.radius.clamp(0.1, 3.0);
            let upsample_weight = self.config.bloom.radius.clamp(0.05, 1.5);

            for level in 0..mip_count {
                let (src_w, src_h) = if level == 0 {
                    (hdr_w, hdr_h)
                } else {
                    let prev = &bloom_att.bloom_mips[level - 1];
                    (prev.width as f32, prev.height as f32)
                };
                let down_u = BloomPassUniforms {
                    texel_threshold: [1.0 / src_w, 1.0 / src_h, threshold, knee],
                    params: [tent_radius, 1.0, 0.0, 0.0],
                };
                queue.write_buffer(&self.bloom_down_ubos[level], 0, bytemuck::bytes_of(&down_u));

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
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                if level == 0 {
                    pass.set_pipeline(&self.bloom_prefilter_pipeline);
                } else {
                    pass.set_pipeline(&self.bloom_downsample_pipeline);
                }
                pass.set_bind_group(0, &bloom_att.bloom_down_bgs[level], &[]);
                pass.draw(0..3, 0..1);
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
                    params: [tent_radius, upsample_weight, 0.0, 0.0],
                };
                queue.write_buffer(&self.bloom_up_ubos[level], 0, bytemuck::bytes_of(&up_u));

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
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.bloom_upsample_pipeline);
                pass.set_bind_group(0, &bloom_att.bloom_up_bgs[level], &[]);
                pass.draw(0..3, 0..1);
            }
        }

        // Stage 3: HDR + AO + Bloom composite + display Tone Mapping (`None`, `Reinhard`, `Aces`, `AgX`).
        let composite_dst_format = if run_fxaa {
            FXAA_INTERMEDIATE_FORMAT
        } else {
            dst_format
        };
        self.ensure_composite_pipeline(device, composite_dst_format);

        let comp_u = CompositeUniforms {
            params: [
                self.config.exposure.max(0.0),
                self.config.bloom.intensity.max(0.0),
                if run_ssao { 1.0 } else { 0.0 },
                if run_bloom { 1.0 } else { 0.0 },
            ],
            mode: [
                self.config.tone_mapping.code(),
                if run_fxaa { 1.0 } else { 0.0 },
                0.0,
                0.0,
            ],
        };
        queue.write_buffer(&self.composite_uniform_buf, 0, bytemuck::bytes_of(&comp_u));

        if let Some(comp_pipeline) = self.composite_pipelines.get(&composite_dst_format) {
            let stage3_view = if run_fxaa && let Some(fxaa_att) = &self.attachments.fxaa {
                &fxaa_att.fxaa_ldr_view
            } else {
                dst_view
            };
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
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(comp_pipeline);
            pass.set_bind_group(0, &self.attachments.composite_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        // Stage 4: FXAA 3.11 perceptual-luma anti-aliasing pass into `dst_view`.
        if run_fxaa {
            self.ensure_fxaa_pipeline(device, dst_format);
            let fxaa_u = FxaaUniforms {
                texel_size: [1.0 / hdr_w, 1.0 / hdr_h, hdr_w, hdr_h],
            };
            queue.write_buffer(&self.fxaa_uniform_buf, 0, bytemuck::bytes_of(&fxaa_u));

            if let (Some(fxaa_pipeline), Some(fxaa_att)) =
                (self.fxaa_pipelines.get(&dst_format), &self.attachments.fxaa)
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("relic-fxaa-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: dst_view,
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
                pass.set_pipeline(fxaa_pipeline);
                pass.set_bind_group(0, &fxaa_att.fxaa_bg, &[]);
                pass.draw(0..3, 0..1);
            }
        }

        // Stage 5: Optional anti-aliased multi-pixel ring/SDF selection outline composite.
        if run_outline {
            let outline_u = OutlineOverlayUniforms {
                color_occluded: [
                    self.config.outline.color[0].max(0.0),
                    self.config.outline.color[1].max(0.0),
                    self.config.outline.color[2].max(0.0),
                    self.config.outline.occluded_opacity.clamp(0.0, 1.0),
                ],
                params: [
                    hdr_w,
                    hdr_h,
                    self.config.outline.thickness_px.clamp(0.5, 8.0),
                    0.0,
                ],
            };
            queue.write_buffer(&self.outline_uniform_buf, 0, bytemuck::bytes_of(&outline_u));

            self.active_outline_pipelines_mut(device)
                .ensure_format(device, dst_format);
            let outline_pipeline = if self.hdr_target.samples() > 1 {
                self.outline_msaa
                    .as_ref()
                    .and_then(|p| p.pipelines.get(&dst_format))
            } else {
                self.outline_1x
                    .as_ref()
                    .and_then(|p| p.pipelines.get(&dst_format))
            };
            if let (Some(outline_pipeline), Some(outline_att)) =
                (outline_pipeline, &self.attachments.outline)
            {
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
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(outline_pipeline);
                pass.set_bind_group(0, &outline_att.outline_bg, &[]);
                pass.draw(0..3, 0..1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::FRAC_PI_4;

    use glam::{Quat, Vec3};
    use relic_core::{OrthographicCamera, PerspectiveCamera};

    use super::*;
    use crate::{
        GpuContext, InstanceData, InstancedMeshPass, Lighting, SceneLighting, ShadowAtlas,
    };

    #[test]
    fn post_process_gpu_uniform_layouts_are_16_byte_aligned_and_configs_build() {
        assert_eq!(std::mem::size_of::<SsaoUniforms>(), 160);
        assert_eq!(std::mem::size_of::<SsaoUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<BloomPassUniforms>(), 32);
        assert_eq!(std::mem::size_of::<BloomPassUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<CompositeUniforms>(), 32);
        assert_eq!(std::mem::size_of::<CompositeUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<FxaaUniforms>(), 16);
        assert_eq!(std::mem::size_of::<FxaaUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<OutlineCameraUniforms>(), 64);
        assert_eq!(std::mem::size_of::<OutlineCameraUniforms>() % 16, 0);
        assert!(std::mem::size_of::<OutlineCameraUniforms>() <= 16_384);
        assert_eq!(std::mem::size_of::<OutlineOverlayUniforms>(), 32);
        assert_eq!(std::mem::size_of::<OutlineOverlayUniforms>() % 16, 0);
        assert!(std::mem::size_of::<OutlineOverlayUniforms>() <= 16_384);

        let expected_gold = relic_core::color::srgb_to_linear([0.96, 0.78, 0.36]);
        let default_outline = OutlineConfig::default();
        assert!(!default_outline.enabled);
        for (got, want) in default_outline.color.into_iter().zip(expected_gold) {
            assert!((got - want).abs() < 1e-5);
        }
        assert!(OutlineConfig::gold(3.0).enabled);

        let cfg = PostProcessConfig::default()
            .with_ssao(
                SsaoConfig::default()
                    .with_radius(0.75)
                    .with_bias(0.03)
                    .with_intensity(1.5),
            )
            .with_bloom(
                BloomConfig::default()
                    .with_threshold(1.1)
                    .with_knee(0.4)
                    .with_intensity(0.55)
                    .with_radius(0.9),
            )
            .with_tone_mapping(ToneMapping::AgX)
            .with_exposure(1.25)
            .with_fxaa(false);
        assert_eq!(cfg.tone_mapping, ToneMapping::AgX);
        assert!((cfg.exposure - 1.25).abs() < 1e-6);
        assert!(!cfg.fxaa);
        assert!((cfg.ssao.radius - 0.75).abs() < 1e-6);
        assert!((cfg.bloom.intensity - 0.55).abs() < 1e-6);

        let stripped = cfg.without_ssao().without_bloom().without_fxaa();
        assert!(!stripped.ssao.enabled);
        assert!(!stripped.bloom.enabled);
        assert!(!stripped.fxaa);
        assert!(!SsaoConfig::disabled().enabled);
        assert!(!BloomConfig::disabled().enabled);
    }

    #[test]
    fn bloom_creates_visible_halo_around_blazing_hdr_sphere_and_zero_halo_when_disabled() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (128_u32, 128_u32);
        let out_target = OffscreenTarget::new(
            &gpu.device,
            w,
            h,
            TargetFormats {
                samples: 1,
                ..TargetFormats::default()
            },
        );
        let cam = OrthographicCamera::new(2.0, 1.0, 0.1, 20.0)
            .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);

        // Sphere of radius 0.22 at origin covers screen radius `(0.22 / 2.0) * 64 = 7.04` pixels
        // around `(64, 64)`. Sample halo at `(64 + 13, 64)` (`~6 px` outside the geometric silhouette!).
        let mut composer = EffectComposer::with_config(
            &gpu.device,
            w,
            h,
            4,
            PostProcessConfig::default()
                .without_ssao()
                .without_fxaa()
                .with_tone_mapping(ToneMapping::Aces),
        );
        let mut spheres =
            InstancedMeshPass::spheres(&gpu.device, composer.hdr_formats(), 20, 28, 2);
        let mut atlas = ShadowAtlas::with_size(&gpu.device, 64);
        atlas.ensure_initialized(&gpu.queue);

        let hdr_lighting = SceneLighting::default().with_hdr_output(true);
        let blazing_sphere = [InstanceData::sphere(Vec3::ZERO, 0.22, [12.0, 9.0, 4.0])
            .emissive()
            .unfogged()];
        spheres.upload_lit(
            &gpu.device,
            &gpu.queue,
            &cam,
            &hdr_lighting,
            atlas.dummy_view(),
            atlas.sampler(),
            &blazing_sphere,
        );

        let render_with_bloom = |comp: &mut EffectComposer, enabled: bool| -> Vec<u8> {
            comp.config_mut().bloom = if enabled {
                BloomConfig::default()
                    .with_threshold(0.85)
                    .with_intensity(0.65)
                    .with_radius(0.95)
            } else {
                BloomConfig::disabled()
            };
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut hdr_pass = comp.begin_hdr(&mut enc, wgpu::Color::BLACK);
                spheres.draw(&mut hdr_pass);
            }
            comp.encode_post(&gpu.device, &gpu.queue, &mut enc, &cam, &out_target);
            gpu.queue.submit([enc.finish()]);
            out_target
                .read_rgba(&gpu.device, &gpu.queue)
                .expect("readback")
        };

        let no_bloom = render_with_bloom(&mut composer, false);
        let with_bloom = render_with_bloom(&mut composer, true);

        let px = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
            let i = ((y * w + x) * 4) as usize;
            [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
        };

        // Outside sphere silhouette (`77, 64` is 13 px from center `64, 64`, well past radius 7.04 px).
        let halo_off = px(&no_bloom, 77, 64);
        let halo_on = px(&with_bloom, 77, 64);
        assert_eq!(
            [halo_off[0], halo_off[1], halo_off[2]],
            [0, 0, 0],
            "outside sphere silhouette must be pure black (0) without bloom, got {halo_off:?}"
        );
        assert!(
            halo_on[0] > 20 && halo_on[1] > 14,
            "bloom must illuminate surrounding halo pixels (> 12), got {halo_on:?}"
        );
    }

    #[test]
    fn ssao_darkens_90_degree_concave_corner_crease_at_1x_and_4x_msaa_while_flat_open_wall_stays_bright()
     {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (128_u32, 128_u32);
        let out_target = OffscreenTarget::new(
            &gpu.device,
            w,
            h,
            TargetFormats {
                samples: 1,
                ..TargetFormats::default()
            },
        );

        // Camera looks down at a 90° concave corner where a floor slab (`y = 0`) meets a vertical
        // back wall slab (`z = 0`) along the crease line `(x, 0, 0)`.
        let cam = PerspectiveCamera::new(0.85, 1.0, 0.2, 30.0)
            .look_at(Vec3::new(0.0, 2.4, 2.4), Vec3::new(0.0, 0.15, 0.15));

        // Pure uniform ambient lighting so without SSAO every pixel on floor and wall has identical brightness.
        let ambient_only = SceneLighting {
            ambient_color: [1.0, 1.0, 1.0],
            ambient_intensity: 0.95,
            environment_intensity: 0.0,
            rim_intensity: 0.0,
            lights: Vec::new(),
            hdr_output: true,
            ..SceneLighting::default()
        };

        let floor = InstanceData::box_at(
            Vec3::new(0.0, -0.25, 1.8),
            Vec3::new(8.0, 0.5, 4.0),
            Quat::IDENTITY,
            [0.88, 0.88, 0.88],
        )
        .with_metallic(0.0)
        .with_roughness(0.9)
        .unfogged();
        let back_wall = InstanceData::box_at(
            Vec3::new(0.0, 1.8, -0.25),
            Vec3::new(8.0, 4.0, 0.5),
            Quat::IDENTITY,
            [0.88, 0.88, 0.88],
        )
        .with_metallic(0.0)
        .with_roughness(0.9)
        .unfogged();

        let mut atlas = ShadowAtlas::with_size(&gpu.device, 64);
        atlas.ensure_initialized(&gpu.queue);

        let crease_pt = cam
            .project_to_screen(Vec3::new(0.0, 0.06, 0.06), w as f32, h as f32)
            .expect("crease in view");
        let open_floor_pt = cam
            .project_to_screen(Vec3::new(0.0, 0.0, 1.35), w as f32, h as f32)
            .expect("open floor in view");

        let avg_luma_3x3 = |rgba: &[u8], pt: [f32; 2]| -> f32 {
            let cx = pt[0].floor() as i32;
            let cy = pt[1].floor() as i32;
            let mut sum = 0.0_f32;
            let mut n = 0.0_f32;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let x = (cx + dx).clamp(0, w as i32 - 1) as u32;
                    let y = (cy + dy).clamp(0, h as i32 - 1) as u32;
                    let i = ((y * w + x) * 4) as usize;
                    sum += 0.2126 * f32::from(rgba[i])
                        + 0.7152 * f32::from(rgba[i + 1])
                        + 0.0722 * f32::from(rgba[i + 2]);
                    n += 1.0;
                }
            }
            sum / n
        };

        for samples in [1_u32, 4_u32] {
            let mut composer = EffectComposer::with_config(
                &gpu.device,
                w,
                h,
                samples,
                PostProcessConfig::default()
                    .without_bloom()
                    .without_fxaa()
                    .with_tone_mapping(ToneMapping::Aces),
            );
            let mut boxes = InstancedMeshPass::boxes(&gpu.device, composer.hdr_formats(), 4);
            boxes.upload_lit(
                &gpu.device,
                &gpu.queue,
                &cam,
                &ambient_only,
                atlas.dummy_view(),
                atlas.sampler(),
                &[floor, back_wall],
            );

            let render = |comp: &mut EffectComposer, ssao: SsaoConfig| -> Vec<u8> {
                comp.config_mut().ssao = ssao;
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                {
                    let mut hdr_pass = comp.begin_hdr(&mut enc, wgpu::Color::BLACK);
                    boxes.draw(&mut hdr_pass);
                }
                comp.encode_post(&gpu.device, &gpu.queue, &mut enc, &cam, &out_target);
                gpu.queue.submit([enc.finish()]);
                out_target
                    .read_rgba(&gpu.device, &gpu.queue)
                    .expect("readback")
            };

            let off = render(&mut composer, SsaoConfig::disabled());
            let on = render(
                &mut composer,
                SsaoConfig::default()
                    .with_radius(0.65)
                    .with_bias(0.02)
                    .with_intensity(1.8),
            );

            let crease_off = avg_luma_3x3(&off, crease_pt);
            let crease_on = avg_luma_3x3(&on, crease_pt);
            let open_off = avg_luma_3x3(&off, open_floor_pt);
            let open_on = avg_luma_3x3(&on, open_floor_pt);

            assert!(
                crease_on + 18.0 < crease_off && crease_on + 18.0 < open_on,
                "{samples}x MSAA: SSAO must darken 90-deg corner crease (crease_off={crease_off:.1}, crease_on={crease_on:.1}, open_on={open_on:.1})"
            );
            assert!(
                (open_off - open_on).abs() < 6.0 && open_on > 150.0,
                "{samples}x MSAA: flat open floor must stay bright without false self-occlusion (open_off={open_off:.1}, open_on={open_on:.1})"
            );
        }
    }

    #[test]
    fn tone_mapping_operators_and_exposure_compress_hdr_and_agx_desaturates_extreme_highlights() {
        use std::f32::consts::FRAC_PI_2;

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (32_u32, 32_u32);
        let out_target = OffscreenTarget::new(
            &gpu.device,
            w,
            h,
            TargetFormats {
                samples: 1,
                ..TargetFormats::default()
            },
        );
        let cam = OrthographicCamera::new(1.0, 1.0, 0.1, 10.0)
            .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);

        let mut composer = EffectComposer::with_config(
            &gpu.device,
            w,
            h,
            1,
            PostProcessConfig::default()
                .without_ssao()
                .without_bloom()
                .without_fxaa(),
        );
        let mut planes = InstancedMeshPass::planes(&gpu.device, composer.hdr_formats(), 2);
        let lighting = Lighting::default();

        let eval_color = |comp: &mut EffectComposer,
                          planes_pass: &mut InstancedMeshPass,
                          hdr_rgb: [f32; 3],
                          tm: ToneMapping,
                          exposure: f32|
         -> [u8; 3] {
            let quad = [InstanceData::new(
                Vec3::ZERO,
                Vec3::splat(4.0),
                Quat::from_rotation_x(FRAC_PI_2),
                hdr_rgb,
            )
            .emissive()
            .unfogged()];
            planes_pass.upload(&gpu.queue, &cam, &lighting, &quad);
            comp.config_mut().tone_mapping = tm;
            comp.config_mut().exposure = exposure;

            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = comp.begin_hdr(&mut enc, wgpu::Color::BLACK);
                planes_pass.draw(&mut pass);
            }
            comp.encode_post(&gpu.device, &gpu.queue, &mut enc, &cam, &out_target);
            gpu.queue.submit([enc.finish()]);
            let rgba = out_target
                .read_rgba(&gpu.device, &gpu.queue)
                .expect("readback");
            let idx = (((h / 2) * w + (w / 2)) * 4) as usize;
            [rgba[idx], rgba[idx + 1], rgba[idx + 2]]
        };

        // 1) High-intensity `[6.0, 2.5, 0.4]` HDR quad:
        //    `None` raw-clips R and G to `[255, 255, ...]`, while `Aces`, `AgX`, and `Reinhard`
        //    compress smoothly below 255 while preserving `R > G > B`.
        let none_px = eval_color(
            &mut composer,
            &mut planes,
            [6.0, 2.5, 0.4],
            ToneMapping::None,
            1.0,
        );
        let reinhard_px = eval_color(
            &mut composer,
            &mut planes,
            [6.0, 2.5, 0.4],
            ToneMapping::Reinhard,
            1.0,
        );
        let aces_px = eval_color(
            &mut composer,
            &mut planes,
            [6.0, 2.5, 0.4],
            ToneMapping::Aces,
            1.0,
        );
        let agx_px = eval_color(
            &mut composer,
            &mut planes,
            [6.0, 2.5, 0.4],
            ToneMapping::AgX,
            1.0,
        );

        assert_eq!(
            (none_px[0], none_px[1]),
            (255, 255),
            "ToneMapping::None must clip >1.0 channels to 255, got {none_px:?}"
        );
        for (label, px) in [
            ("Reinhard", reinhard_px),
            ("Aces", aces_px),
            ("AgX", agx_px),
        ] {
            assert!(
                px[0] < 255 && px[1] < 255 && px[0] > px[1] && px[1] > px[2],
                "{label} must compress [6.0, 2.5, 0.4] smoothly < 255 preserving R > G > B, got {px:?}"
            );
        }

        // 2) Exposure scaling: halving exposure darkens output monotonically.
        let low_exp = eval_color(
            &mut composer,
            &mut planes,
            [1.5, 1.0, 0.5],
            ToneMapping::Aces,
            0.35,
        );
        let high_exp = eval_color(
            &mut composer,
            &mut planes,
            [1.5, 1.0, 0.5],
            ToneMapping::Aces,
            1.4,
        );
        assert!(
            high_exp[0] > low_exp[0] + 45 && high_exp[1] > low_exp[1] + 40,
            "higher exposure must brighten tone-mapped output ({low_exp:?} vs {high_exp:?})"
        );

        // 3) Extreme `[12.0, 3.0, 0.08]` amber highlight: AgX desaturates intense highlights
        //    much closer to clean white (raising the weak blue channel) than raw-clipped `None`.
        let extreme_none = eval_color(
            &mut composer,
            &mut planes,
            [12.0, 3.0, 0.08],
            ToneMapping::None,
            1.0,
        );
        let extreme_agx = eval_color(
            &mut composer,
            &mut planes,
            [12.0, 3.0, 0.08],
            ToneMapping::AgX,
            1.0,
        );
        assert!(
            extreme_agx[2] > extreme_none[2] + 60,
            "AgX must desaturate extreme 12.0 highlight closer to white than None (AgX={extreme_agx:?}, None={extreme_none:?})"
        );
    }

    #[test]
    fn fxaa_anti_aliases_high_contrast_diagonal_staircase_at_1x_msaa_and_composer_resizes() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (96_u32, 96_u32);
        let out_target = OffscreenTarget::new(
            &gpu.device,
            w,
            h,
            TargetFormats {
                samples: 1,
                ..TargetFormats::default()
            },
        );
        let cam = OrthographicCamera::new(1.0, 1.0, 0.1, 10.0)
            .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);

        let mut composer = EffectComposer::with_config(
            &gpu.device,
            48,
            48,
            4,
            PostProcessConfig::default()
                .without_ssao()
                .without_bloom()
                .with_tone_mapping(ToneMapping::None),
        );
        // Exercise `set_samples(1)` and `ensure_size(96, 96)` dynamically.
        assert!(composer.set_samples(&gpu.device, 1));
        assert!(!composer.set_samples(&gpu.device, 1));
        assert!(composer.ensure_size(&gpu.device, w, h));
        assert!(!composer.ensure_size(&gpu.device, w, h));

        // Render a sharp white box rotated by 45 degrees (`FRAC_PI_4`) around Z at 1x MSAA so all 4
        // edges form crisp binary black/white diagonal staircases across the frame.
        let mut boxes = InstancedMeshPass::boxes(&gpu.device, composer.hdr_formats(), 2);
        let diamond = [InstanceData::box_at(
            Vec3::ZERO,
            Vec3::new(1.15, 1.15, 0.2),
            Quat::from_rotation_z(FRAC_PI_4),
            [1.0, 1.0, 1.0],
        )
        .emissive()
        .unfogged()];
        boxes.upload(&gpu.queue, &cam, &Lighting::default(), &diamond);

        let render_diagonal = |comp: &mut EffectComposer, fxaa: bool| -> Vec<u8> {
            comp.config_mut().fxaa = fxaa;
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = comp.begin_hdr(&mut enc, wgpu::Color::BLACK);
                boxes.draw(&mut pass);
            }
            comp.encode_post(&gpu.device, &gpu.queue, &mut enc, &cam, &out_target);
            gpu.queue.submit([enc.finish()]);
            out_target
                .read_rgba(&gpu.device, &gpu.queue)
                .expect("readback")
        };

        let aliased = render_diagonal(&mut composer, false);
        let smoothed = render_diagonal(&mut composer, true);

        let count_intermediate_grays = |rgba: &[u8]| -> usize {
            rgba.as_chunks::<4>()
                .0
                .iter()
                .filter(|px| (20..=235).contains(&px[0]))
                .count()
        };

        let gray_off = count_intermediate_grays(&aliased);
        let gray_on = count_intermediate_grays(&smoothed);
        assert_eq!(
            gray_off, 0,
            "1x MSAA without FXAA must produce binary 0/255 staircase pixels, got {gray_off} grays"
        );
        assert!(
            gray_on >= 120,
            "FXAA must produce intermediate anti-aliased gray blend pixels (20..=235) along diagonal edges, got {gray_on}"
        );
    }

    #[test]
    fn selection_outline_renders_gold_ring_around_sphere_leaving_interior_and_far_background_untinted()
     {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (128_u32, 128_u32);
        let out_target = OffscreenTarget::new(
            &gpu.device,
            w,
            h,
            TargetFormats {
                samples: 1,
                ..TargetFormats::default()
            },
        );
        // Orthographic half_height = 2.0 on 128×128 (`32 px` per world unit).
        // Sphere of radius `0.5` at origin occupies exact screen radius `16.0 px` around `(64, 64)`:
        // - center `(64, 64)` is deep inside the sphere (`r = 0 px`),
        // - ring pixel `(64 + 18, 64) = (82, 64)` sits `2.0 px` outside the `16 px` silhouette,
        // - far background `(116, 64)` sits `36 px` outside the silhouette!
        let cam = OrthographicCamera::new(2.0, 1.0, 0.1, 20.0)
            .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);

        let mut composer = EffectComposer::with_config(
            &gpu.device,
            w,
            h,
            4,
            PostProcessConfig::default()
                .without_ssao()
                .without_bloom()
                .without_fxaa()
                .with_tone_mapping(ToneMapping::None)
                .with_outline(OutlineConfig::gold(2.8)),
        );
        let mut spheres =
            InstancedMeshPass::spheres(&gpu.device, composer.hdr_formats(), 24, 36, 2);
        let blue_sphere = [InstanceData::sphere(Vec3::ZERO, 0.5, [0.05, 0.25, 0.9])
            .emissive()
            .unfogged()];
        spheres.upload(&gpu.queue, &cam, &Lighting::default(), &blue_sphere);

        composer.prepare_outline_mask(&gpu.device);
        composer
            .outline_pipeline(&gpu.device)
            .upload_camera(&gpu.queue, &cam);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut hdr_pass = composer.begin_hdr(&mut enc, wgpu::Color::BLACK);
            spheres.draw(&mut hdr_pass);
        }
        {
            let mut mask_pass = composer
                .begin_outline_mask(&mut enc)
                .expect("prepared outline mask pass");
            composer
                .outline_pipeline(&gpu.device)
                .draw_instanced(&mut mask_pass, &spheres, 0..1);
        }
        composer.encode_post(&gpu.device, &gpu.queue, &mut enc, &cam, &out_target);
        gpu.queue.submit([enc.finish()]);

        let rgba = out_target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("readback");
        let px = |x: u32, y: u32| -> [u8; 3] {
            let i = ((y * w + x) * 4) as usize;
            [rgba[i], rgba[i + 1], rgba[i + 2]]
        };

        let interior = px(64, 64);
        // Rightmost masked pixel center inside `64.0 + 16.0 = 80.0` is `x = 79` (`79.5 <= 80.0`),
        // so `x = 81` sits `2 px` outside the silhouette!
        let ring = px(81, 64);
        let far_bg = px(116, 64);

        // 1) Sphere interior remains pure blue (untinted by gold outline!).
        assert!(
            interior[2] > 200 && interior[0] < 90,
            "sphere interior must remain untinted blue, got {interior:?}"
        );
        // 2) `2 px` outside the silhouette renders bright Relic gold (`R > 210, G > 160, R > B + 100`).
        assert!(
            ring[0] > 210 && ring[1] > 160 && ring[0] > ring[2] + 100,
            "2 px ring outside silhouette must render Relic gold outline, got {ring:?}"
        );
        // 3) Far background remains pure `[0, 0, 0]` black.
        assert_eq!(
            far_bg,
            [0, 0, 0],
            "far background outside outline thickness must stay untinted black, got {far_bg:?}"
        );

        // 4) Occluded silhouette check: place a dark opaque occluder wall in front (`z = +2.0`)
        //    covering the sphere and verify the occluded ring attenuates to `occluded_opacity = 0.22`!
        let mut wall_pass = InstancedMeshPass::boxes(&gpu.device, composer.hdr_formats(), 2);
        let occluder = [InstanceData::box_at(
            Vec3::new(0.0, 0.0, 2.0),
            Vec3::new(3.5, 3.5, 0.2),
            Quat::IDENTITY,
            [0.0, 0.0, 0.0],
        )
        .emissive()
        .unfogged()];
        wall_pass.upload(&gpu.queue, &cam, &Lighting::default(), &occluder);

        let mut enc2 = gpu.device.create_command_encoder(&Default::default());
        {
            let mut hdr_pass = composer.begin_hdr(&mut enc2, wgpu::Color::BLACK);
            spheres.draw(&mut hdr_pass);
            wall_pass.draw(&mut hdr_pass);
        }
        {
            let mut mask_pass = composer
                .begin_outline_mask(&mut enc2)
                .expect("prepared outline mask pass");
            composer
                .outline_pipeline(&gpu.device)
                .draw_instanced(&mut mask_pass, &spheres, 0..1);
        }
        composer.encode_post(&gpu.device, &gpu.queue, &mut enc2, &cam, &out_target);
        gpu.queue.submit([enc2.finish()]);
        let occ_rgba = out_target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("readback");
        let occ_ring_r = occ_rgba[((64 * w + 81) * 4) as usize];
        assert!(
            occ_ring_r > 40 && occ_ring_r + 60 < ring[0],
            "occluded outline ring must draw at attenuated occluded_opacity (visible_r={}, occluded_r={occ_ring_r})",
            ring[0]
        );

        // 5) Skinned `GpuSkinVertex` silhouette outline check via `SkinnedMeshPass::draw_outline_mask_one`.
        let mut skinned = crate::SkinnedMeshPass::new(&gpu.device, composer.hdr_formats());
        let skin_quad = [
            GpuSkinVertex::new(
                [-0.4, -0.4, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 1.0],
                [0; 4],
                [1.0, 0.0, 0.0, 0.0],
            ),
            GpuSkinVertex::new(
                [0.4, -0.4, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0],
                [0; 4],
                [1.0, 0.0, 0.0, 0.0],
            ),
            GpuSkinVertex::new(
                [0.4, 0.4, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0],
                [0; 4],
                [1.0, 0.0, 0.0, 0.0],
            ),
            GpuSkinVertex::new(
                [-0.4, 0.4, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0],
                [0; 4],
                [1.0, 0.0, 0.0, 0.0],
            ),
        ];
        skinned.upload_mesh(&gpu.device, 7, &skin_quad, &[0, 1, 2, 0, 2, 3]);
        let skin_u = crate::SkinnedDrawUniforms::new(&[glam::Mat4::IDENTITY], [0.1, 0.5, 0.9])
            .emissive()
            .unfogged();
        skinned.prepare(
            &gpu.device,
            &gpu.queue,
            &cam,
            &Lighting::default(),
            &[crate::SkinnedDrawCall::new(7, skin_u)],
        );
        let mut enc3 = gpu.device.create_command_encoder(&Default::default());
        {
            let mut hdr_pass = composer.begin_hdr(&mut enc3, wgpu::Color::BLACK);
            skinned.draw(&mut hdr_pass);
        }
        {
            let mut mask_pass = composer
                .begin_outline_mask(&mut enc3)
                .expect("prepared outline mask pass");
            skinned.draw_outline_mask_one(
                composer.outline_pipeline(&gpu.device),
                &mut mask_pass,
                0,
            );
        }
        composer.encode_post(&gpu.device, &gpu.queue, &mut enc3, &cam, &out_target);
        gpu.queue.submit([enc3.finish()]);
        let skin_rgba = out_target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("readback");
        // Quad half-extent `0.4` covers `0.4 * 32 = 12.8 px` around `64` (`51.2..76.8`, last inside pixel `76`),
        // so `x = 78` (`2 px` outside) must carry the bright Relic gold outline!
        let skin_ring_idx = ((64 * w + 78) * 4) as usize;
        assert!(
            skin_rgba[skin_ring_idx] > 200 && skin_rgba[skin_ring_idx + 1] > 150,
            "skinned GpuSkinVertex draw_outline_mask_one must produce Relic gold outline ring"
        );
    }

    #[test]
    fn post_attachments_are_lazy_and_outline_mask_uses_r8unorm() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        assert_eq!(OUTLINE_MASK_FORMAT, wgpu::TextureFormat::R8Unorm);

        let (w, h) = (128_u32, 96_u32);
        let mut composer =
            EffectComposer::with_config(&gpu.device, w, h, 1, PostProcessConfig::default());
        // Construction allocates zero optional PostFX attachments until first use.
        assert!(!composer.has_ssao_attachments());
        assert!(!composer.has_outline_attachments());
        assert!(!composer.has_bloom_attachments());
        assert!(!composer.has_fxaa_attachments());
        assert_eq!(composer.estimated_post_attachment_bytes(), 0);

        // Encoding a frame with default config lazily allocates SSAO + bloom + fxaa, while outline
        // stays unallocated until `prepare_outline_mask` is actually called.
        let out_target =
            OffscreenTarget::new_color_only(&gpu.device, w, h, wgpu::TextureFormat::Rgba8UnormSrgb);
        let cam = PerspectiveCamera::new(0.7, w as f32 / h as f32, 0.1, 50.0)
            .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO)
            .into_camera();
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let _hdr = composer.begin_hdr(&mut enc, wgpu::Color::BLACK);
        }
        composer.encode_post(&gpu.device, &gpu.queue, &mut enc, &cam, &out_target);
        gpu.queue.submit([enc.finish()]);
        assert!(composer.has_ssao_attachments());
        assert!(!composer.has_outline_attachments());
        assert!(composer.has_bloom_attachments());
        assert!(composer.has_fxaa_attachments());
        let default_bytes = composer.estimated_post_attachment_bytes();
        assert!(default_bytes > 0);

        // Disabling SSAO, bloom, and FXAA frees all their attachments immediately.
        composer.set_config(
            PostProcessConfig::default()
                .with_ssao(SsaoConfig::disabled())
                .with_bloom(BloomConfig::disabled())
                .with_fxaa(false),
        );
        assert!(!composer.has_ssao_attachments());
        assert!(!composer.has_bloom_attachments());
        assert!(!composer.has_fxaa_attachments());
        assert_eq!(composer.estimated_post_attachment_bytes(), 0);

        // Preparing outline allocates R8Unorm mask (1 B/px) + Depth32Float (4 B/px) = 5 B/px,
        // and release_outline_attachments frees them immediately.
        composer.prepare_outline_mask(&gpu.device);
        assert!(composer.has_outline_attachments());
        assert_eq!(
            composer.estimated_post_attachment_bytes(),
            u64::from(w) * u64::from(h) * 5
        );
        composer.release_outline_attachments();
        assert!(!composer.has_outline_attachments());
        assert_eq!(composer.estimated_post_attachment_bytes(), 0);
    }
}
