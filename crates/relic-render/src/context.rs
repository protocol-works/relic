//! Shared GPU context, target formats, camera uniforms, and errors.

use std::fmt;

use bytemuck::{Pod, Zeroable};
use relic_core::Camera;
use wgpu::util::DeviceExt;

/// Default offscreen color format (sRGB-encoded storage, linear blending).
pub const DEFAULT_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
/// Depth format used by every Relic pass.
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Default MSAA sample count.
pub const DEFAULT_SAMPLES: u32 = 4;

/// Errors raised by `relic-render`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RenderError {
    /// No suitable GPU adapter is available (common on headless CI).
    NoAdapter(String),
    /// The adapter refused to create a device.
    RequestDevice(String),
    /// Reading pixels back from the GPU failed.
    Readback(String),
    /// The operation does not support this texture format.
    UnsupportedFormat(wgpu::TextureFormat),
    /// A Gaussian splat cloud has more splats than one mesh can hold on this device.
    SplatCapacity {
        /// Splats in the cloud.
        splats: usize,
        /// Most splats a mesh can hold.
        capacity: usize,
    },
}

impl fmt::Display for RenderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAdapter(e) => write!(f, "no GPU adapter available: {e}"),
            Self::RequestDevice(e) => write!(f, "failed to create GPU device: {e}"),
            Self::Readback(e) => write!(f, "GPU readback failed: {e}"),
            Self::UnsupportedFormat(fmt_) => write!(f, "unsupported texture format {fmt_:?}"),
            Self::SplatCapacity { splats, capacity } => write!(
                f,
                "splat cloud has {splats} splats but a mesh holds at most {capacity} on this device"
            ),
        }
    }
}

impl std::error::Error for RenderError {}

/// A device + queue pair created without a window.
#[derive(Debug)]
pub struct GpuContext {
    /// The adapter the device was created from.
    pub adapter: wgpu::Adapter,
    /// The logical device.
    pub device: wgpu::Device,
    /// The submission queue.
    pub queue: wgpu::Queue,
}

impl GpuContext {
    /// Creates a headless context on the default backend for this platform
    /// (Metal on Apple, DX12 on Windows, Vulkan elsewhere) with
    /// [`wgpu::Features::empty()`] — Relic never needs optional GPU features. See
    /// [`Self::headless_with_texture_compression`] to opt in to compressed texture uploads.
    ///
    /// Returns [`RenderError::NoAdapter`] when no GPU is reachable, so tests and tools can
    /// skip gracefully.
    pub fn headless() -> Result<Self, RenderError> {
        pollster::block_on(Self::headless_async())
    }

    /// Async form of [`Self::headless`].
    pub async fn headless_async() -> Result<Self, RenderError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(|e| RenderError::NoAdapter(e.to_string()))?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("relic-headless-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults()
                    .using_resolution(adapter.limits()),
                ..Default::default()
            })
            .await
            .map_err(|e| RenderError::RequestDevice(e.to_string()))?;
        Ok(Self {
            adapter,
            device,
            queue,
        })
    }

    /// Creates a headless context like [`Self::headless`] that additionally enables whichever
    /// texture-compression features the adapter offers
    /// ([`crate::TEXTURE_COMPRESSION_FEATURES`]: BC and ASTC).
    ///
    /// With them the renderer uploads block-compressed textures
    /// ([`relic_core::Texture2D::compressed`]) without decoding, which keeps them compressed in
    /// GPU memory. An adapter that supports neither family yields the same device as
    /// [`Self::headless`], and every texture falls back to its RGBA8 pixels; nothing is ever
    /// required of the adapter.
    pub fn headless_with_texture_compression() -> Result<Self, RenderError> {
        pollster::block_on(Self::headless_with_texture_compression_async())
    }

    /// Async form of [`Self::headless_with_texture_compression`].
    pub async fn headless_with_texture_compression_async() -> Result<Self, RenderError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(|e| RenderError::NoAdapter(e.to_string()))?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("relic-headless-compressed-device"),
                required_features: crate::supported_texture_compression(&adapter),
                required_limits: wgpu::Limits::downlevel_defaults()
                    .using_resolution(adapter.limits()),
                ..Default::default()
            })
            .await
            .map_err(|e| RenderError::RequestDevice(e.to_string()))?;
        Ok(Self {
            adapter,
            device,
            queue,
        })
    }

    /// Creates a headless context with baseline WebGPU compute and storage-buffer limits unlocked
    /// up to the adapter's resolution (`required_features: wgpu::Features::empty()`,
    /// `required_limits: wgpu::Limits::default().using_resolution(adapter.limits())`).
    ///
    /// Returns [`RenderError::NoAdapter`] when no GPU is reachable or
    /// [`RenderError::RequestDevice`] when the adapter only supports downlevel non-compute limits.
    #[cfg(feature = "compute")]
    pub fn headless_compute() -> Result<Self, RenderError> {
        pollster::block_on(Self::headless_compute_async())
    }

    /// Async form of [`Self::headless_compute`].
    #[cfg(feature = "compute")]
    pub async fn headless_compute_async() -> Result<Self, RenderError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(|e| RenderError::NoAdapter(e.to_string()))?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("relic-headless-compute-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default().using_resolution(adapter.limits()),
                ..Default::default()
            })
            .await
            .map_err(|e| RenderError::RequestDevice(e.to_string()))?;
        Ok(Self {
            adapter,
            device,
            queue,
        })
    }
}

/// Returns `true` when `device` was created with WebGPU storage-buffer and compute-shader
/// limits sufficient to run Relic's Tier-4 GPU compute passes
/// (`max_storage_buffers_per_shader_stage >= 4`, `max_compute_workgroup_size_x >= 64`, and
/// `max_compute_workgroups_per_dimension >= 256`).
///
/// Holds on both [`wgpu::Limits::default()`] (`8` storage buffers per stage) and
/// [`wgpu::Limits::downlevel_defaults()`] (`4` storage buffers per stage), while returning `false`
/// on non-compute downlevel adapters such as [`wgpu::Limits::downlevel_webgl2_defaults()`] (`0`
/// storage buffers) so compute systems fall back gracefully without panicking.
#[cfg(feature = "compute")]
pub fn supports_compute(device: &wgpu::Device) -> bool {
    let limits = device.limits();
    limits.max_storage_buffers_per_shader_stage >= 4
        && limits.max_compute_workgroup_size_x >= 64
        && limits.max_compute_workgroups_per_dimension >= 256
}

/// The attachment formats a pass renders into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetFormats {
    /// Color attachment format.
    pub color: wgpu::TextureFormat,
    /// Depth attachment format.
    pub depth: wgpu::TextureFormat,
    /// MSAA sample count (`1` or `4` are universally supported).
    pub samples: u32,
}

impl Default for TargetFormats {
    fn default() -> Self {
        Self {
            color: DEFAULT_COLOR_FORMAT,
            depth: DEPTH_FORMAT,
            samples: DEFAULT_SAMPLES,
        }
    }
}

impl TargetFormats {
    pub(crate) fn multisample(&self) -> wgpu::MultisampleState {
        wgpu::MultisampleState {
            count: self.samples,
            mask: !0,
            alpha_to_coverage_enabled: false,
        }
    }

    pub(crate) fn depth_state(
        &self,
        write: bool,
        compare: wgpu::CompareFunction,
    ) -> Option<wgpu::DepthStencilState> {
        Some(wgpu::DepthStencilState {
            format: self.depth,
            depth_write_enabled: Some(write),
            depth_compare: Some(compare),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        })
    }
}

/// Shared camera/scene uniform block bound at group 0, binding 0 (WGSL `Camera`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SceneUniforms {
    /// World → clip.
    pub view_proj: [[f32; 4]; 4],
    /// Eye position (`w = 1`).
    pub camera_pos: [f32; 4],
    /// Linear background / fog color (`w = 1`).
    pub fog_color: [f32; 4],
    /// `x`: time in seconds; `yzw`: reserved.
    pub params: [f32; 4],
}

impl SceneUniforms {
    /// Builds the block from a camera, a **linear** fog color, and a time in seconds.
    pub fn new(camera: &Camera, fog_linear: [f32; 3], time: f32) -> Self {
        Self {
            view_proj: camera.view_proj().to_cols_array_2d(),
            camera_pos: [camera.eye.x, camera.eye.y, camera.eye.z, 1.0],
            fog_color: [fog_linear[0], fog_linear[1], fog_linear[2], 1.0],
            params: [time, 0.0, 0.0, 0.0],
        }
    }
}

/// A uniform buffer holding [`SceneUniforms`] plus its bind group (group 0, binding 0).
#[derive(Debug)]
pub struct CameraBinding {
    /// The uniform buffer.
    pub buffer: wgpu::Buffer,
    /// Layout: one uniform buffer visible to vertex and fragment stages.
    pub layout: wgpu::BindGroupLayout,
    /// Bind group over [`Self::buffer`].
    pub bind_group: wgpu::BindGroup,
}

impl CameraBinding {
    /// Allocates the buffer and bind group.
    pub fn new(device: &wgpu::Device) -> Self {
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-camera-uniforms"),
            contents: bytemuck::bytes_of(&SceneUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-camera-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-camera-bg"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });
        Self {
            buffer,
            layout,
            bind_group,
        }
    }

    /// Uploads new camera uniforms.
    pub fn write(&self, queue: &wgpu::Queue, uniforms: &SceneUniforms) {
        queue.write_buffer(&self.buffer, 0, bytemuck::bytes_of(uniforms));
    }
}

pub(crate) fn uniform_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(crate) fn color_target(
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
) -> [Option<wgpu::ColorTargetState>; 1] {
    [Some(wgpu::ColorTargetState {
        format,
        blend,
        write_mask: wgpu::ColorWrites::ALL,
    })]
}
