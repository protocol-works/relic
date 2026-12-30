//! Shared plumbing for [`super::EffectComposer`]'s lazy, opt-in stages (contact shadows, SSR,
//! light shafts, bokeh, SMAA): the per-frame [`StageCx`], fullscreen-pass helpers, and bind-group layout entries.

use bytemuck::{Pod, Zeroable};
use relic_core::Camera;
use wgpu::util::DeviceExt;

use super::shaders::{FULLSCREEN_VS_WGSL, SSAO_DEPTH_1X_DECL, SSAO_DEPTH_MSAA_DECL};
use super::{create_2d_attachment, create_fullscreen_pipeline_cached};
use crate::color_hook::ColorHookBinding;
#[cfg(any(
    feature = "aerial-perspective",
    feature = "volumetric-clouds",
    feature = "volumetric-fog"
))]
use crate::color_hook::HookShader;
#[cfg(any(feature = "compute", feature = "volumetric-fog"))]
use crate::timing::sub_compute_pass_writes;
use crate::timing::{PassTimer, pass_writes, sub_pass_writes};

/// Per-frame inputs shared by every lazy stage.
pub(crate) struct StageCx<'a> {
    pub(crate) device: &'a wgpu::Device,
    pub(crate) queue: &'a wgpu::Queue,
    pub(crate) camera: &'a Camera,
    /// HDR scene size in pixels: the size every stage before the TAA resolve works at.
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// Size the TAA resolve writes: the HDR size, or the output size while TAA upscales.
    pub(crate) taa_output: (u32, u32),
    /// Whether [`Self::depth`] is a `4×` multisampled depth view.
    pub(crate) msaa: bool,
    /// HDR color attachment format (`Rgba16Float` or opt-in `Rg11b10Ufloat`).
    pub(crate) hdr_format: wgpu::TextureFormat,
    /// Scene `Depth32Float` view (`1×` or multisampled).
    pub(crate) depth: &'a wgpu::TextureView,
    /// Clamp-to-edge bilinear sampler.
    pub(crate) sampler: &'a wgpu::Sampler,
    /// `true` when an upstream view changed identity and cached bind groups must be rebuilt.
    pub(crate) rebuild: bool,
    /// The renderer's colour hook, for stages that shade surfaces or skies.
    pub(crate) color_hook: Option<StageHook<'a>>,
    /// GPU timer of the frame being drawn, or `None` while timings are off.
    pub(crate) timer: Option<&'a PassTimer>,
}

/// The colour hook as a stage sees it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StageHook<'a> {
    pub(crate) binding: &'a ColorHookBinding,
    /// Whether the scene has values, so that the hook changes this picture.
    pub(crate) active: bool,
}

impl StageCx<'_> {
    /// The hook that this frame's shaders are woven with, whether or not it is active.
    pub(crate) fn hook_binding(&self) -> Option<&ColorHookBinding> {
        self.color_hook.map(|hook| hook.binding)
    }

    /// The hook if it changes this picture, for a stage that has a second variant without it.
    pub(crate) fn active_hook_binding(&self) -> Option<&ColorHookBinding> {
        self.color_hook
            .filter(|hook| hook.active)
            .map(|hook| hook.binding)
    }

    /// `[width, height, 1 / width, 1 / height]` of the full-resolution HDR scene target.
    pub(crate) fn viewport(&self) -> [f32; 4] {
        let (w, h) = (self.width.max(1) as f32, self.height.max(1) as f32);
        [w, h, 1.0 / w, 1.0 / h]
    }

    /// Timestamp writes for a render pass of the stage named `name` (GPU timings).
    pub(crate) fn timestamps(
        &self,
        name: &'static str,
    ) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        pass_writes(self.timer, name)
    }

    /// Timestamp writes for a render sub-pass, recording `coarse` in
    /// [`crate::GpuTimingDetail::Coarse`] mode and `detailed` in
    /// [`crate::GpuTimingDetail::Detailed`] mode.
    pub(crate) fn sub_timestamps(
        &self,
        coarse: &'static str,
        detailed: &'static str,
    ) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        sub_pass_writes(self.timer, coarse, detailed)
    }

    /// Timestamp writes for a compute sub-pass, recording `coarse` in
    /// [`crate::GpuTimingDetail::Coarse`] mode and `detailed` in
    /// [`crate::GpuTimingDetail::Detailed`] mode.
    #[cfg(any(feature = "compute", feature = "volumetric-fog"))]
    pub(crate) fn sub_compute_timestamps(
        &self,
        coarse: &'static str,
        detailed: &'static str,
    ) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        sub_compute_pass_writes(self.timer, coarse, detailed)
    }
}

/// A screen-sized color attachment owned by a lazy stage.
#[derive(Debug)]
pub(crate) struct Attachment {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: wgpu::TextureFormat,
    pub(crate) view: wgpu::TextureView,
    _texture: wgpu::Texture,
}

impl Attachment {
    pub(crate) fn new(
        device: &wgpu::Device,
        label: &str,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> Self {
        let (width, height) = (width.max(1), height.max(1));
        let (texture, view) = create_2d_attachment(device, label, width, height, format);
        Self {
            width,
            height,
            format,
            view,
            _texture: texture,
        }
    }

    /// Estimated GPU bytes of this single-mip attachment.
    pub(crate) fn bytes(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height) * bytes_per_pixel(self.format)
    }
}

/// Bytes per pixel of the attachment formats used by the lazy stages.
pub(crate) fn bytes_per_pixel(format: wgpu::TextureFormat) -> u64 {
    match format {
        wgpu::TextureFormat::R8Unorm => 1,
        wgpu::TextureFormat::Rg8Unorm => 2,
        wgpu::TextureFormat::Rgba16Float => 8,
        _ => 4,
    }
}

/// Zero-initialized uniform buffer for a `Pod` uniform struct.
pub(crate) fn uniform_buffer<T: Pod + Zeroable>(
    device: &wgpu::Device,
    label: &str,
) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::bytes_of(&T::zeroed()),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    })
}

/// Bind-group layout entry for the scene depth texture (`1×` or multisampled).
pub(crate) fn depth_entry(binding: u32, multisampled: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Depth,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled,
        },
        count: None,
    }
}

/// Bind-group layout entry for a filtering sampler.
pub(crate) fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

/// Texture-view bind-group entry.
pub(crate) fn view_entry(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

/// Uniform-buffer bind-group entry.
pub(crate) fn buffer_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// Sampler bind-group entry.
pub(crate) fn sampler_bind(binding: u32, sampler: &wgpu::Sampler) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Sampler(sampler),
    }
}

/// Compiles `body` behind the shared fullscreen vertex stage. `depth_msaa` selects the scene
/// depth declaration (`@group(0) @binding(1)` + `load_depth`) when the body reads scene depth.
pub(crate) fn fullscreen_shader(
    device: &wgpu::Device,
    label: &str,
    depth_msaa: Option<bool>,
    body: &str,
) -> wgpu::ShaderModule {
    fullscreen_shader_maybe_f16(device, label, depth_msaa, false, body)
}

/// Like [`fullscreen_shader`], woven with `hook`.
#[cfg(any(
    feature = "aerial-perspective",
    feature = "volumetric-clouds",
    feature = "volumetric-fog"
))]
pub(crate) fn hooked_fullscreen_shader(
    device: &wgpu::Device,
    label: &str,
    depth_msaa: Option<bool>,
    body: &str,
    hook: Option<HookShader<'_>>,
) -> wgpu::ShaderModule {
    let source = fullscreen_source(depth_msaa, false, body);
    crate::shader_module::create(device, label, &source, hook, None)
}

/// Compiles `body` behind the shared fullscreen vertex stage, prepending `enable f16;` at the
/// top of the WGSL translation unit when `f16_enabled` is `true`.
pub(crate) fn fullscreen_shader_maybe_f16(
    device: &wgpu::Device,
    label: &str,
    depth_msaa: Option<bool>,
    f16_enabled: bool,
    body: &str,
) -> wgpu::ShaderModule {
    let source = fullscreen_source(depth_msaa, f16_enabled, body);
    crate::shader_module::create(device, label, &source, None, None)
}

pub(crate) fn fullscreen_source(depth_msaa: Option<bool>, f16_enabled: bool, body: &str) -> String {
    let prefix = if f16_enabled { "enable f16;\n" } else { "" };
    let depth_decl = match depth_msaa {
        Some(true) => SSAO_DEPTH_MSAA_DECL,
        Some(false) => SSAO_DEPTH_1X_DECL,
        None => "",
    };
    format!("{prefix}{FULLSCREEN_VS_WGSL}\n{depth_decl}\n{body}")
}

/// Bind-group layout plus a fullscreen pipeline writing one color target.
pub(crate) fn fullscreen_pipeline(
    device: &wgpu::Device,
    label: &str,
    bgl: &wgpu::BindGroupLayout,
    shader: &wgpu::ShaderModule,
    fs_entry: &str,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    fullscreen_pipeline_cached(device, label, bgl, shader, fs_entry, format, None)
}

/// Like [`fullscreen_pipeline`], forwarding an optional driver [`wgpu::PipelineCache`].
pub(crate) fn fullscreen_pipeline_cached(
    device: &wgpu::Device,
    label: &str,
    bgl: &wgpu::BindGroupLayout,
    shader: &wgpu::ShaderModule,
    fs_entry: &str,
    format: wgpu::TextureFormat,
    cache: Option<&wgpu::PipelineCache>,
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    create_fullscreen_pipeline_cached(
        device, label, &layout, shader, fs_entry, format, None, cache,
    )
}

/// Records one fullscreen triangle into `view` (cleared to black first), writing `timestamps`.
pub(crate) fn fullscreen_pass(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    view: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
    timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: timestamps,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.draw(0..3, 0..1);
}

/// Near-plane distance of `camera`'s projection.
#[cfg(feature = "postfx-extended")]
pub(crate) fn camera_near(camera: &Camera) -> f32 {
    camera.projection.near()
}
