//! Desktop / viewport stereoscopic display presentation (`StereoDisplayMode` and
//! `StereoCompositePass`) combining left and right eye views into Side-by-Side, Dubois Red-Cyan
//! Anaglyph, or single-eye preview targets.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::context::{DEFAULT_COLOR_FORMAT, color_target, uniform_entry};
use crate::post::sgsr_wgsl::SGSR_RCAS_COMMON_WGSL;
use crate::post::{UpscaleConfig, UpscaleFilter};
use crate::target::OffscreenTarget;

/// Desktop / viewport presentation layout for previewing a stereoscopic
/// [`super::StereoOffscreenTargets`] pair on a single flat screen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StereoDisplayMode {
    /// Left eye on the left half (`x < 0.5`), right eye on the right half (`x >= 0.5`), separated
    /// by a subtle hairline divider.
    #[default]
    SideBySide,
    /// Dubois-weighted Red-Cyan 3D anaglyph composite combining left and right eye views across
    /// the full viewport.
    RedCyanAnaglyph,
    /// Full-viewport left-eye asymmetric frustum view.
    LeftEye,
    /// Full-viewport right-eye asymmetric frustum view.
    RightEye,
}

impl StereoDisplayMode {
    /// Mode code passed to [`StereoCompositePass`]'s WGSL shader.
    #[inline]
    const fn shader_mode(self) -> u32 {
        match self {
            Self::SideBySide => 0,
            Self::RedCyanAnaglyph => 1,
            Self::LeftEye => 2,
            Self::RightEye => 3,
        }
    }

    /// Per-eye aspect ratio (`eye_width / eye_height`) that avoids horizontal stretching when
    /// displayed inside a viewport of `viewport_aspect`.
    #[inline]
    pub fn eye_aspect(self, viewport_aspect: f32) -> f32 {
        let a = if viewport_aspect.is_finite() {
            viewport_aspect.max(1.0e-4)
        } else {
            1.0
        };
        match self {
            Self::SideBySide => (a * 0.5).max(1.0e-4),
            Self::RedCyanAnaglyph | Self::LeftEye | Self::RightEye => a,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct StereoCompositeUniforms {
    /// `x`: mode (`0` SBS, `1` Dubois anaglyph, `2` left, `3` right); `y`: output width px;
    /// `z`: output height px; `w`: sRGB output encoding (`1.0` when target is non-sRGB, `0.0` when
    /// hardware sRGB attachment handles linear-to-sRGB).
    params: [f32; 4],
    /// `x`: [`UpscaleFilter`] code (`0` None, `1` Bilinear, `2` SpatialEdge); `y`: `RCAS`
    /// sharpness (`0.0..=1.0`); `zw`: optional explicit source eye sub-viewport `[src_w, src_h]`
    /// (`0.0` uses `textureDimensions`).
    upscale: [f32; 4],
}

/// Fullscreen compositor combining left and right eye [`wgpu::TextureView`]s into a single
/// viewport target in [`StereoDisplayMode::SideBySide`], [`StereoDisplayMode::RedCyanAnaglyph`],
/// [`StereoDisplayMode::LeftEye`], or [`StereoDisplayMode::RightEye`] mode, with optional
/// single-pass 12-tap `SGSR 1` edge-aware spatial upscaling and `FSR RCAS` sharpening.
#[derive(Debug)]
pub struct StereoCompositePass {
    bgl: wgpu::BindGroupLayout,
    layout: wgpu::PipelineLayout,
    shader: wgpu::ShaderModule,
    sampler: wgpu::Sampler,
    uniform_buf: wgpu::Buffer,
    pipeline: Option<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
    cached_bg: Option<(wgpu::TextureView, wgpu::TextureView, wgpu::BindGroup)>,
    upscale: UpscaleConfig,
}

impl StereoCompositePass {
    /// Creates a [`StereoCompositePass`], compiling pipelines lazily per destination format.
    pub fn new(device: &wgpu::Device) -> Self {
        let wgsl = format!("{SGSR_RCAS_COMMON_WGSL}\n{STEREO_COMPOSITE_WGSL}");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-stereo-composite-shader"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-stereo-composite-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-stereo-composite-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("relic-stereo-composite-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-stereo-composite-ub"),
            contents: bytemuck::bytes_of(&StereoCompositeUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let mut this = Self {
            bgl,
            layout,
            shader,
            sampler,
            uniform_buf,
            pipeline: None,
            cached_bg: None,
            upscale: UpscaleConfig::disabled(),
        };
        this.ensure_format(device, DEFAULT_COLOR_FORMAT);
        this
    }

    /// Configures single-pass `SGSR 1` spatial upscaling and `FSR RCAS` sharpening applied when
    /// compositing scaled (`0.50×–0.75×`) left/right eye views into the output target.
    #[inline]
    #[must_use]
    pub const fn with_upscale(mut self, upscale: UpscaleConfig) -> Self {
        self.upscale = upscale;
        self
    }

    /// Updates the active [`UpscaleConfig`] used by [`Self::encode`] and [`Self::encode_to_view`].
    #[inline]
    pub fn set_upscale(&mut self, upscale: UpscaleConfig) {
        self.upscale = upscale;
    }

    /// Active [`UpscaleConfig`] (`UpscaleConfig::disabled()` by default).
    #[inline]
    #[must_use]
    pub const fn upscale(&self) -> UpscaleConfig {
        self.upscale
    }

    fn ensure_format(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        if self.pipeline.as_ref().is_some_and(|(f, _)| *f == format) {
            return;
        }
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-stereo-composite-pipeline"),
            layout: Some(&self.layout),
            vertex: wgpu::VertexState {
                module: &self.shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &self.shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &color_target(format, None),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        self.pipeline = Some((format, pipe));
    }

    /// Composites `(left_view, right_view)` into `dst` (`OffscreenTarget`) using `mode`.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        left_view: &wgpu::TextureView,
        right_view: &wgpu::TextureView,
        mode: StereoDisplayMode,
        dst: &OffscreenTarget,
    ) {
        self.encode_to_view(
            device,
            queue,
            encoder,
            None,
            left_view,
            right_view,
            mode,
            dst.resolve_view(),
            dst.formats().color,
            dst.width(),
            dst.height(),
        );
    }

    /// Composites `(left_view, right_view)` into an arbitrary `1×` destination `dst_view`.
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit GPU context, optional staging belt, left/right eye views, mode, and destination view metadata"
    )]
    pub fn encode_to_view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
        left_view: &wgpu::TextureView,
        right_view: &wgpu::TextureView,
        mode: StereoDisplayMode,
        dst_view: &wgpu::TextureView,
        dst_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) {
        self.encode_scaled_to_view(
            device, queue, encoder, belt, left_view, right_view, None, mode, dst_view, dst_format,
            width, height,
        );
    }

    /// Like [`Self::encode_to_view`], restricting sampling of `left_view` and `right_view` to an
    /// active Dynamic Resolution Scaling sub-viewport `src_eye_extent` (`Some((vw, vh))`), or the
    /// full eye texture dimensions when `None`.
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit GPU context, optional staging belt, left/right eye views + optional DRS extent, mode, and destination view metadata"
    )]
    pub fn encode_scaled_to_view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
        left_view: &wgpu::TextureView,
        right_view: &wgpu::TextureView,
        src_eye_extent: Option<(u32, u32)>,
        mode: StereoDisplayMode,
        dst_view: &wgpu::TextureView,
        dst_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) {
        self.ensure_format(device, dst_format);
        let (src_w, src_h) =
            src_eye_extent.map_or((0.0, 0.0), |(w, h)| (w.max(1) as f32, h.max(1) as f32));
        let filter_code = match self.upscale.filter {
            UpscaleFilter::None => 0.0,
            UpscaleFilter::Bilinear => 1.0,
            UpscaleFilter::SpatialEdge => 2.0,
        };
        let u = StereoCompositeUniforms {
            params: [
                mode.shader_mode() as f32,
                width.max(1) as f32,
                height.max(1) as f32,
                if dst_format.is_srgb() { 0.0 } else { 1.0 },
            ],
            upscale: [
                filter_code,
                self.upscale.sanitized_sharpness(),
                src_w,
                src_h,
            ],
        };
        crate::upload::write_buffer_maybe_belt(
            queue,
            encoder,
            belt,
            &self.uniform_buf,
            0,
            bytemuck::bytes_of(&u),
        );
        let needs_bg = self
            .cached_bg
            .as_ref()
            .is_none_or(|(lv, rv, _)| lv != left_view || rv != right_view);
        if needs_bg {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-stereo-composite-bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(left_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(right_view),
                    },
                ],
            });
            self.cached_bg = Some((left_view.clone(), right_view.clone(), bg));
        }
        let (Some((_, pipe)), Some((_, _, bg))) = (&self.pipeline, &self.cached_bg) else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-stereo-composite-pass"),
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
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, bg, &[]);
        pass.draw(0..3, 0..1);
    }
}

const STEREO_COMPOSITE_WGSL: &str = r#"
struct CompositeUniforms {
    params: vec4<f32>,
    upscale: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: CompositeUniforms;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var left_tex: texture_2d<f32>;
@group(0) @binding(3) var right_tex: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32(vid >> 1u) * 4 - 1);
    var out: VsOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

fn sample_eye_tex(tex: texture_2d<f32>, uv: vec2<f32>, eye_out_dims: vec2<f32>) -> vec3<f32> {
    let filter_mode = u32(round(u.upscale.x));
    let sharpness = clamp(u.upscale.y, 0.0, 1.0);
    let tex_dims = vec2<f32>(max(textureDimensions(tex), vec2<u32>(1u)));
    let src_dims = select(tex_dims, min(u.upscale.zw, tex_dims), u.upscale.z > 0.5 && u.upscale.w > 0.5);

    if filter_mode == 0u && sharpness <= 0.0 {
        let sub_uv = uv * (src_dims / tex_dims);
        return textureSampleLevel(tex, samp, sub_uv, 0.0).rgb;
    }

    let same_size = all(vec2<i32>(src_dims) == vec2<i32>(eye_out_dims));
    if same_size {
        let max_px = max(vec2<i32>(src_dims) - vec2<i32>(1), vec2<i32>(0));
        let px = clamp(vec2<i32>(uv * src_dims), vec2<i32>(0), max_px);
        let c = textureLoad(tex, px, 0).rgb;
        if sharpness <= 0.0 {
            return c;
        }
        let n = textureLoad(tex, clamp(px + vec2<i32>(0, -1), vec2<i32>(0), max_px), 0).rgb;
        let s = textureLoad(tex, clamp(px + vec2<i32>(0, 1), vec2<i32>(0), max_px), 0).rgb;
        let w_px = textureLoad(tex, clamp(px + vec2<i32>(-1, 0), vec2<i32>(0), max_px), 0).rgb;
        let e = textureLoad(tex, clamp(px + vec2<i32>(1, 0), vec2<i32>(0), max_px), 0).rgb;
        return sgsr_rcas_apply(c, n, s, w_px, e, sharpness);
    }

    return sgsr_sample_2d(tex, uv, src_dims, filter_mode, sharpness).rgb;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let mode = u32(round(u.params.x));
    let full_dims = max(u.params.yz, vec2<f32>(1.0));
    let sbs_dims = vec2<f32>(max(floor(full_dims.x * 0.5), 1.0), full_dims.y);
    var rgb: vec3<f32>;

    if (mode == 0u) {
        // Side-by-Side stereo with a subtle center viewport divider.
        let seam_px = abs(in.uv.x - 0.5) * u.params.y;
        if (seam_px < 1.0) {
            rgb = vec3<f32>(0.18, 0.24, 0.34);
        } else if (in.uv.x < 0.5) {
            let luv = vec2<f32>(in.uv.x * 2.0, in.uv.y);
            rgb = sample_eye_tex(left_tex, luv, sbs_dims);
        } else {
            let ruv = vec2<f32>((in.uv.x - 0.5) * 2.0, in.uv.y);
            rgb = sample_eye_tex(right_tex, ruv, sbs_dims);
        }
    } else if (mode == 1u) {
        // Dubois least-squares Red-Cyan anaglyph matrix evaluated in perceptual sRGB space and
        // converted back to linear for sRGB render targets.
        let l_lin = sample_eye_tex(left_tex, in.uv, full_dims);
        let r_lin = sample_eye_tex(right_tex, in.uv, full_dims);
        let l = sgsr_linear_to_srgb(l_lin);
        let r = sgsr_linear_to_srgb(r_lin);
        let out_srgb = clamp(
            vec3<f32>(
                dot(l, vec3<f32>(0.4561, 0.500484, 0.176381))
                    + dot(r, vec3<f32>(-0.0434706, -0.0879388, -0.00155529)),
                dot(l, vec3<f32>(-0.0400822, -0.0378246, -0.0157589))
                    + dot(r, vec3<f32>(0.378476, 0.73364, -0.0184503)),
                dot(l, vec3<f32>(-0.0152161, -0.0205971, -0.00546856))
                    + dot(r, vec3<f32>(-0.0721527, -0.112961, 1.2264))
            ),
            vec3<f32>(0.0),
            vec3<f32>(1.0)
        );
        // Decode back to linear so hardware sRGB attachments (or manual non-sRGB branch below)
        // store exact perceptual Dubois colors without double-gamma.
        rgb = pow(out_srgb, vec3<f32>(2.2));
    } else if (mode == 2u) {
        rgb = sample_eye_tex(left_tex, in.uv, full_dims);
    } else {
        rgb = sample_eye_tex(right_tex, in.uv, full_dims);
    }

    if (u.params.w > 0.5) {
        rgb = sgsr_linear_to_srgb(rgb);
    }
    return vec4<f32>(rgb, 1.0);
}
"#;
