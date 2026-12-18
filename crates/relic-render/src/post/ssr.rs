//! Screen-space reflections ([`SsrConfig`]): a hierarchical-depth (Hi-Z) raymarch resolved against
//! the HDR scene color, blurred by roughness through an HDR color pyramid, and faded back to the
//! surface's existing image-based specular at screen edges and on rough surfaces.
//!
//! Receivers come from a lazy surface prepass ([`SsrSurfacePipeline`]) that stamps the
//! normal-mapped view-space normal, roughness (respecting material normal and roughness maps),
//! specular color, and emissive receiver mask of opaque instanced meshes. Skinned,
//! vertex-animated, and custom-shader geometry still appears *in* reflections but does not receive
//! them.

#[cfg(feature = "postfx-extended")]
use bytemuck::{Pod, Zeroable};

#[cfg(feature = "postfx-extended")]
use super::ssr_surface::{SURFACE_NORMAL_FORMAT, SURFACE_SPECULAR_FORMAT, SsrSurfacePipeline};
#[cfg(feature = "postfx-extended")]
use super::ssr_wgsl::{
    SSR_HIZ_COPY_WGSL, SSR_HIZ_DOWN_WGSL, SSR_PYRAMID_DOWN_WGSL, SSR_RESOLVE_WGSL,
};
#[cfg(feature = "postfx-extended")]
use super::stage::{
    Attachment, StageCx, buffer_entry, camera_near, depth_entry, fullscreen_pass,
    fullscreen_pipeline, fullscreen_shader, sampler_bind, sampler_entry, uniform_buffer,
    view_entry,
};
#[cfg(feature = "postfx-extended")]
use crate::context::{DEPTH_FORMAT, uniform_entry};
#[cfg(feature = "postfx-extended")]
use crate::texture::sampled_texture_entry;
#[cfg(feature = "postfx-extended")]
use crate::timing::{PassTimer, pass_writes};

/// Upper bound on [`SsrConfig::max_steps`].
pub const MAX_SSR_STEPS: u32 = 128;

/// Most Hi-Z levels built (the coarsest cell spans `64` pixels).
#[cfg(feature = "postfx-extended")]
const MAX_HIZ_LEVELS: u32 = 7;
/// Most HDR color pyramid levels built for rough reflections.
#[cfg(feature = "postfx-extended")]
const MAX_PYRAMID_LEVELS: u32 = 5;

/// Screen-space reflection settings for [`super::EffectComposer`].
///
/// Where a reflection is found, it is blended into the pixel's specular reflection using
/// roughness-aware Schlick Fresnel in an energy-conserving pass that preserves emissive surfaces
/// and direct lighting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SsrConfig {
    /// Whether the reflection passes execute each frame.
    pub enabled: bool,
    /// Reflection strength multiplier (default `1.0`).
    pub intensity: f32,
    /// Longest reflection ray in world units (default `8.0`).
    pub max_distance: f32,
    /// Assumed depth thickness of on-screen surfaces in world units (default `0.3`).
    pub thickness: f32,
    /// Surfaces at or above this roughness keep their image-based reflection (default `0.6`).
    pub max_roughness: f32,
    /// Hi-Z traversal step budget, clamped to `1..=`[`MAX_SSR_STEPS`] (default `48`).
    pub max_steps: u32,
    /// Screen-edge fade width as a fraction of the viewport (default `0.12`).
    pub edge_fade: f32,
}

impl Default for SsrConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl SsrConfig {
    /// Enabled reflections with the default ray length, thickness, and roughness cutoff.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: true,
            intensity: 1.0,
            max_distance: 8.0,
            thickness: 0.3,
            max_roughness: 0.6,
            max_steps: 48,
            edge_fade: 0.12,
        }
    }

    /// Default settings with the pass disabled.
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self::new().with_enabled(false)
    }

    /// Enables or disables reflections.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the reflection strength multiplier.
    #[inline]
    #[must_use]
    pub const fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }

    /// Sets the longest reflection ray in world units.
    #[inline]
    #[must_use]
    pub const fn with_max_distance(mut self, max_distance: f32) -> Self {
        self.max_distance = max_distance;
        self
    }

    /// Sets the assumed surface depth thickness in world units.
    #[inline]
    #[must_use]
    pub const fn with_thickness(mut self, thickness: f32) -> Self {
        self.thickness = thickness;
        self
    }

    /// Sets the roughness at which reflections fully fade to the image-based fallback.
    #[inline]
    #[must_use]
    pub const fn with_max_roughness(mut self, max_roughness: f32) -> Self {
        self.max_roughness = max_roughness;
        self
    }

    /// Sets the Hi-Z traversal step budget.
    #[inline]
    #[must_use]
    pub const fn with_max_steps(mut self, max_steps: u32) -> Self {
        self.max_steps = max_steps;
        self
    }

    /// Sets the screen-edge fade width as a fraction of the viewport.
    #[inline]
    #[must_use]
    pub const fn with_edge_fade(mut self, edge_fade: f32) -> Self {
        self.edge_fade = edge_fade;
        self
    }

    /// Whether the pass would add any reflection.
    pub(super) fn active(&self) -> bool {
        self.enabled && self.intensity > 0.0 && self.max_distance > 0.0 && self.max_roughness > 0.0
    }
}

#[cfg(feature = "postfx-extended")]
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct SsrUniforms {
    proj: [[f32; 4]; 4],
    inv_proj: [[f32; 4]; 4],
    /// `[width, height, 1.0 / width, 1.0 / height]`.
    viewport: [f32; 4],
    /// `[max_distance, thickness, intensity, max_roughness]`.
    params: [f32; 4],
    /// `[max_steps, hiz_max_level, edge_fade, pyramid_max_lod]`.
    params2: [f32; 4],
    /// `[near, 0.0, 0.0, 0.0]`.
    params3: [f32; 4],
}

/// Surface prepass render targets.
#[cfg(feature = "postfx-extended")]
#[derive(Debug)]
struct SurfaceTargets {
    normal_roughness: Attachment,
    specular: Attachment,
    depth: Attachment,
}

#[cfg(feature = "postfx-extended")]
#[derive(Debug)]
struct SsrPipelines {
    msaa: bool,
    hdr_format: wgpu::TextureFormat,
    hiz_copy_bgl: wgpu::BindGroupLayout,
    hiz_copy: wgpu::RenderPipeline,
    hiz_down_bgl: wgpu::BindGroupLayout,
    hiz_down: wgpu::RenderPipeline,
    pyramid_bgl: wgpu::BindGroupLayout,
    pyramid_down: wgpu::RenderPipeline,
    resolve_bgl: wgpu::BindGroupLayout,
    resolve: wgpu::RenderPipeline,
}

/// A mip chain rendered one level at a time and sampled as a whole.
#[cfg(feature = "postfx-extended")]
#[derive(Debug)]
struct MipChain {
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    levels: Vec<wgpu::TextureView>,
    full: wgpu::TextureView,
    _texture: wgpu::Texture,
}

#[cfg(feature = "postfx-extended")]
impl MipChain {
    fn new(
        device: &wgpu::Device,
        label: &str,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        max_levels: u32,
    ) -> Self {
        let (width, height) = (width.max(1), height.max(1));
        let level_count = (u32::BITS - width.max(height).leading_zeros()).min(max_levels);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: level_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let levels = (0..level_count)
            .map(|level| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some(label),
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let full = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some(label),
            ..Default::default()
        });
        Self {
            width,
            height,
            format,
            levels,
            full,
            _texture: texture,
        }
    }

    /// Estimated GPU bytes across every level.
    fn bytes(&self) -> u64 {
        let bpp = super::stage::bytes_per_pixel(self.format);
        (0..self.levels.len() as u32)
            .map(|l| u64::from((self.width >> l).max(1)) * u64::from((self.height >> l).max(1)))
            .sum::<u64>()
            * bpp
    }
}

#[cfg(feature = "postfx-extended")]
#[derive(Debug)]
struct SsrTargets {
    hiz: MipChain,
    pyramid: MipChain,
    out: Attachment,
}

#[cfg(feature = "postfx-extended")]
#[derive(Debug)]
struct SsrBindGroups {
    hiz_copy: wgpu::BindGroup,
    /// `hiz_down[i]` reads Hi-Z level `i` to write level `i + 1`.
    hiz_down: Vec<wgpu::BindGroup>,
    /// `pyramid_down[0]` reads the scene color; `pyramid_down[i]` reads pyramid level `i - 1`.
    pyramid_down: Vec<wgpu::BindGroup>,
    resolve: wgpu::BindGroup,
}

/// Lazy screen-space reflection stage.
#[cfg(feature = "postfx-extended")]
#[derive(Debug)]
pub(super) struct SsrStage {
    surface_pipeline: SsrSurfacePipeline,
    ubo: wgpu::Buffer,
    trilinear_sampler: wgpu::Sampler,
    pipelines: Option<SsrPipelines>,
    surface: Option<SurfaceTargets>,
    targets: Option<SsrTargets>,
    bind_groups: Option<SsrBindGroups>,
}

#[cfg(feature = "postfx-extended")]
impl SsrStage {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        Self {
            surface_pipeline: SsrSurfacePipeline::new(device),
            ubo: uniform_buffer::<SsrUniforms>(device, "relic-ssr-ub"),
            trilinear_sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("relic-ssr-trilinear-sampler"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            }),
            pipelines: None,
            surface: None,
            targets: None,
            bind_groups: None,
        }
    }

    pub(super) fn surface_pipeline(&self) -> &SsrSurfacePipeline {
        &self.surface_pipeline
    }

    /// Allocates the `width × height` surface prepass targets.
    pub(super) fn prepare_surface(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        if self.surface.is_some() {
            return;
        }
        self.surface = Some(SurfaceTargets {
            normal_roughness: Attachment::new(
                device,
                "relic-ssr-surface-normal",
                width,
                height,
                SURFACE_NORMAL_FORMAT,
            ),
            specular: Attachment::new(
                device,
                "relic-ssr-surface-specular",
                width,
                height,
                SURFACE_SPECULAR_FORMAT,
            ),
            depth: Attachment::new(
                device,
                "relic-ssr-surface-depth",
                width,
                height,
                DEPTH_FORMAT,
            ),
        });
        self.bind_groups = None;
    }

    pub(super) fn has_surface(&self) -> bool {
        self.surface.is_some()
    }

    /// Begins the surface prepass, clearing to "no receiver" (`roughness = 1`).
    pub(super) fn begin_surface<'e>(
        &'e self,
        encoder: &'e mut wgpu::CommandEncoder,
        timer: Option<&PassTimer>,
    ) -> Option<wgpu::RenderPass<'e>> {
        let surface = self.surface.as_ref()?;
        let clear = |view, color| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(color),
                    store: wgpu::StoreOp::Store,
                },
            })
        };
        let no_receiver = wgpu::Color {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 1.0,
        };
        Some(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-ssr-surface-pass"),
            color_attachments: &[
                clear(&surface.normal_roughness.view, no_receiver),
                clear(&surface.specular.view, wgpu::Color::BLACK),
            ],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &surface.depth.view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: pass_writes(timer, "ssr surface"),
            occlusion_query_set: None,
            multiview_mask: None,
        }))
    }

    /// Allocates targets and bind groups, returning the stage's output color view. Returns
    /// `None` when the surface prepass has not been prepared.
    pub(super) fn prepare(
        &mut self,
        cx: &StageCx<'_>,
        color: &wgpu::TextureView,
    ) -> Option<wgpu::TextureView> {
        let surface = self.surface.as_ref()?;
        if self
            .pipelines
            .as_ref()
            .is_none_or(|p| p.msaa != cx.msaa || p.hdr_format != cx.hdr_format)
        {
            self.pipelines = Some(Self::build_pipelines(cx.device, cx.msaa, cx.hdr_format));
            self.bind_groups = None;
        }
        if cx.rebuild {
            self.bind_groups = None;
        }
        let targets = self.targets.get_or_insert_with(|| SsrTargets {
            hiz: MipChain::new(
                cx.device,
                "relic-ssr-hiz",
                cx.width,
                cx.height,
                DEPTH_FORMAT,
                MAX_HIZ_LEVELS,
            ),
            pyramid: MipChain::new(
                cx.device,
                "relic-ssr-color-pyramid",
                cx.width.div_ceil(2),
                cx.height.div_ceil(2),
                cx.hdr_format,
                MAX_PYRAMID_LEVELS,
            ),
            out: Attachment::new(
                cx.device,
                "relic-ssr-color",
                cx.width,
                cx.height,
                cx.hdr_format,
            ),
        });
        if self.bind_groups.is_none()
            && let Some(pipes) = &self.pipelines
        {
            let bind = |label, layout, entries: &[wgpu::BindGroupEntry<'_>]| {
                cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout,
                    entries,
                })
            };
            let hiz_down = targets.hiz.levels[..targets.hiz.levels.len() - 1]
                .iter()
                .map(|src| {
                    bind(
                        "relic-ssr-hiz-down-bg",
                        &pipes.hiz_down_bgl,
                        &[view_entry(0, src)],
                    )
                })
                .collect();
            let pyramid_down = std::iter::once(color)
                .chain(&targets.pyramid.levels[..targets.pyramid.levels.len() - 1])
                .map(|src| {
                    bind(
                        "relic-ssr-pyramid-down-bg",
                        &pipes.pyramid_bgl,
                        &[view_entry(0, src), sampler_bind(1, cx.sampler)],
                    )
                })
                .collect();
            self.bind_groups = Some(SsrBindGroups {
                hiz_copy: bind(
                    "relic-ssr-hiz-copy-bg",
                    &pipes.hiz_copy_bgl,
                    &[view_entry(1, cx.depth)],
                ),
                hiz_down,
                pyramid_down,
                resolve: bind(
                    "relic-ssr-resolve-bg",
                    &pipes.resolve_bgl,
                    &[
                        buffer_entry(0, &self.ubo),
                        view_entry(1, color),
                        view_entry(2, &targets.hiz.full),
                        view_entry(3, &surface.normal_roughness.view),
                        view_entry(4, &surface.specular.view),
                        view_entry(5, &surface.depth.view),
                        view_entry(6, &targets.pyramid.full),
                        sampler_bind(7, &self.trilinear_sampler),
                    ],
                ),
            });
        }
        Some(targets.out.view.clone())
    }

    /// Records the Hi-Z build, color pyramid build, and reflection resolve.
    pub(super) fn encode(
        &self,
        cx: &StageCx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut wgpu::util::StagingBelt>,
        cfg: &SsrConfig,
    ) {
        let (Some(pipes), Some(targets), Some(bgs)) =
            (&self.pipelines, &self.targets, &self.bind_groups)
        else {
            return;
        };
        let proj = cx.camera.proj_matrix();
        let uniforms = SsrUniforms {
            proj: proj.to_cols_array_2d(),
            inv_proj: proj.inverse().to_cols_array_2d(),
            viewport: cx.viewport(),
            params: [
                cfg.max_distance.max(1e-3),
                cfg.thickness.max(1e-3),
                cfg.intensity.max(0.0),
                cfg.max_roughness.clamp(1e-3, 1.0),
            ],
            params2: [
                cfg.max_steps.clamp(1, MAX_SSR_STEPS) as f32,
                (targets.hiz.levels.len() - 1) as f32,
                cfg.edge_fade.clamp(1e-4, 0.5),
                (targets.pyramid.levels.len() - 1) as f32,
            ],
            params3: [camera_near(cx.camera).max(1e-4), 0.0, 0.0, 0.0],
        };
        crate::upload::write_buffer_maybe_belt(
            cx.queue,
            encoder,
            belt,
            &self.ubo,
            0,
            bytemuck::bytes_of(&uniforms),
        );

        depth_pass(
            encoder,
            "relic-ssr-hiz-copy-pass",
            &targets.hiz.levels[0],
            &pipes.hiz_copy,
            &bgs.hiz_copy,
            cx.timestamps("ssr"),
        );
        for (dst, bg) in targets.hiz.levels[1..].iter().zip(&bgs.hiz_down) {
            let ts = cx.timestamps("ssr");
            depth_pass(
                encoder,
                "relic-ssr-hiz-down-pass",
                dst,
                &pipes.hiz_down,
                bg,
                ts,
            );
        }
        for (dst, bg) in targets.pyramid.levels.iter().zip(&bgs.pyramid_down) {
            fullscreen_pass(
                encoder,
                "relic-ssr-pyramid-down-pass",
                dst,
                &pipes.pyramid_down,
                bg,
                cx.timestamps("ssr"),
            );
        }
        fullscreen_pass(
            encoder,
            "relic-ssr-resolve-pass",
            &targets.out.view,
            &pipes.resolve,
            &bgs.resolve,
            cx.timestamps("ssr"),
        );
    }

    /// Frees every screen-sized target, including the surface prepass (pipelines stay warm).
    pub(super) fn release(&mut self) {
        self.surface = None;
        self.targets = None;
        self.bind_groups = None;
    }

    pub(super) fn has_attachments(&self) -> bool {
        self.surface.is_some() || self.targets.is_some()
    }

    pub(super) fn bytes(&self) -> u64 {
        let surface = self.surface.as_ref().map_or(0, |s| {
            s.normal_roughness.bytes() + s.specular.bytes() + s.depth.bytes()
        });
        let targets = self
            .targets
            .as_ref()
            .map_or(0, |t| t.hiz.bytes() + t.pyramid.bytes() + t.out.bytes());
        surface + targets
    }

    fn build_pipelines(
        device: &wgpu::Device,
        msaa: bool,
        hdr_format: wgpu::TextureFormat,
    ) -> SsrPipelines {
        let frag = wgpu::ShaderStages::FRAGMENT;
        let hiz_copy_shader = fullscreen_shader(
            device,
            "relic-ssr-hiz-copy-shader",
            Some(msaa),
            SSR_HIZ_COPY_WGSL,
        );
        let hiz_down_shader =
            fullscreen_shader(device, "relic-ssr-hiz-down-shader", None, SSR_HIZ_DOWN_WGSL);
        let pyramid_shader = fullscreen_shader(
            device,
            "relic-ssr-pyramid-shader",
            None,
            SSR_PYRAMID_DOWN_WGSL,
        );
        let resolve_shader =
            fullscreen_shader(device, "relic-ssr-resolve-shader", None, SSR_RESOLVE_WGSL);

        let hiz_copy_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ssr-hiz-copy-bgl"),
            entries: &[depth_entry(1, msaa)],
        });
        let hiz_down_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ssr-hiz-down-bgl"),
            entries: &[depth_entry(0, false)],
        });
        let pyramid_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ssr-pyramid-bgl"),
            entries: &[sampled_texture_entry(0), sampler_entry(1)],
        });
        let resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ssr-resolve-bgl"),
            entries: &[
                uniform_entry(0, frag),
                sampled_texture_entry(1),
                depth_entry(2, false),
                sampled_texture_entry(3),
                sampled_texture_entry(4),
                depth_entry(5, false),
                sampled_texture_entry(6),
                sampler_entry(7),
            ],
        });
        SsrPipelines {
            msaa,
            hdr_format,
            hiz_copy: depth_pipeline(
                device,
                "relic-ssr-hiz-copy-pipeline",
                &hiz_copy_bgl,
                &hiz_copy_shader,
                "fs_hiz_copy",
            ),
            hiz_down: depth_pipeline(
                device,
                "relic-ssr-hiz-down-pipeline",
                &hiz_down_bgl,
                &hiz_down_shader,
                "fs_hiz_down",
            ),
            pyramid_down: fullscreen_pipeline(
                device,
                "relic-ssr-pyramid-pipeline",
                &pyramid_bgl,
                &pyramid_shader,
                "fs_pyramid_down",
                hdr_format,
            ),
            resolve: fullscreen_pipeline(
                device,
                "relic-ssr-resolve-pipeline",
                &resolve_bgl,
                &resolve_shader,
                "fs_ssr",
                hdr_format,
            ),
            hiz_copy_bgl,
            hiz_down_bgl,
            pyramid_bgl,
            resolve_bgl,
        }
    }
}

/// Fullscreen pipeline writing only `frag_depth` into a `Depth32Float` attachment.
#[cfg(feature = "postfx-extended")]
fn depth_pipeline(
    device: &wgpu::Device,
    label: &str,
    bgl: &wgpu::BindGroupLayout,
    shader: &wgpu::ShaderModule,
    fs_entry: &str,
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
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
            targets: &[],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

/// Records one fullscreen triangle into the depth-only attachment `view`, writing `timestamps`.
#[cfg(feature = "postfx-extended")]
fn depth_pass(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    view: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
    timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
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
        timestamp_writes: timestamps,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.draw(0..3, 0..1);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "postfx-extended")]
    #[test]
    fn ssr_uniforms_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<SsrUniforms>(), 192);
        assert_eq!(std::mem::size_of::<SsrUniforms>() % 16, 0);
    }

    #[test]
    fn disabled_or_zero_strength_ssr_is_inactive() {
        assert!(SsrConfig::new().active());
        assert!(!SsrConfig::disabled().active());
        assert!(!SsrConfig::new().with_intensity(0.0).active());
        assert!(!SsrConfig::new().with_max_roughness(0.0).active());
    }
}
