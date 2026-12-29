//! Analytical Rayleigh + Mie procedural sky dome pass and cached GPU PMREM/IBL cubemap baker for
//! [`relic_core::AtmosphereConfig`].

use std::num::NonZeroU32;
use std::sync::OnceLock;

#[cfg(feature = "atmosphere")]
use bytemuck::{Pod, Zeroable};
#[cfg(feature = "atmosphere")]
use glam::{Mat4, Vec3};
#[cfg(feature = "atmosphere")]
use relic_core::AtmosphereConfig;
use relic_core::{Camera, Scene};
#[cfg(feature = "atmosphere")]
use wgpu::util::DeviceExt;

use crate::color_hook::ColorHookBinding;
use crate::context::TargetFormats;
#[cfg(feature = "atmosphere")]
use crate::context::{color_target, uniform_entry};
use crate::ibl::{IblCache, IblEnvironment, SkyboxParams, SkyboxPass};
#[cfg(feature = "atmosphere")]
use crate::shader_module::Patch;

use super::Renderer;

#[cfg(feature = "atmosphere")]
const ATMOSPHERE_EQUIRECT_WIDTH: u32 = 256;
#[cfg(feature = "atmosphere")]
const ATMOSPHERE_EQUIRECT_HEIGHT: u32 = 128;
#[cfg(feature = "atmosphere")]
const MAX_CACHED_ATMOSPHERE_IBLS: usize = 4;
#[cfg(feature = "atmosphere")]
const EQUIRECT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Active far-plane sky backdrop selected for the prepared view.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum ActiveBackdrop {
    /// No skybox pass draws; background clear color remains visible.
    #[default]
    None,
    /// Explicit HDRI cubemap [`SkyboxPass`].
    Cubemap,
    /// Analytical per-pixel Rayleigh + Mie procedural sky dome.
    #[cfg(feature = "atmosphere")]
    Atmosphere,
}

impl ActiveBackdrop {
    #[inline]
    pub(super) const fn is_active(self) -> bool {
        !matches!(self, Self::None)
    }
}

#[cfg(feature = "atmosphere")]
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct AtmosphereUniforms {
    inv_view_proj: [[f32; 4]; 4],
    /// Right-eye inverse view-projection matrix used when multiview is active.
    inv_view_proj_right: [[f32; 4]; 4],
    /// `[sun_dir.x, sun_dir.y, sun_dir.z, sun_intensity]`.
    sun_dir_intensity: [f32; 4],
    /// `[turbidity, rayleigh, mie_coefficient, mie_directional_g]`.
    scatter_params: [f32; 4],
    /// `[ground_albedo.r, ground_albedo.g, ground_albedo.b, exposure]`.
    ground_exposure: [f32; 4],
    /// `[hdr_output, disc_mode (1.0 = crisp sky dome, 2.0 = IBL equirect), 0.0, 0.0]`.
    mode: [f32; 4],
}

#[cfg(feature = "atmosphere")]
impl AtmosphereUniforms {
    fn from_config(
        inv_view_proj: Mat4,
        inv_view_proj_right: Mat4,
        config: &AtmosphereConfig,
        sun_dir: Vec3,
        hdr_output: bool,
        disc_mode: f32,
    ) -> Self {
        let cfg = config.sanitized();
        let sun = sun_dir.normalize_or(Vec3::Y);
        Self {
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            inv_view_proj_right: inv_view_proj_right.to_cols_array_2d(),
            sun_dir_intensity: [sun.x, sun.y, sun.z, cfg.sun_intensity],
            scatter_params: [
                cfg.turbidity,
                cfg.rayleigh,
                cfg.mie_coefficient,
                cfg.mie_directional_g,
            ],
            ground_exposure: [
                cfg.ground_albedo[0],
                cfg.ground_albedo[1],
                cfg.ground_albedo[2],
                cfg.exposure,
            ],
            mode: [if hdr_output { 1.0 } else { 0.0 }, disc_mode, 0.0, 0.0],
        }
    }
}

#[cfg(feature = "atmosphere")]
#[derive(Debug)]
pub(super) struct AtmosphereSkyPass {
    formats: TargetFormats,
    multiview_mask: Option<NonZeroU32>,
    pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

/// The single-pass stereo version of [`ATMOSPHERE_WGSL`], which finds the rays of both eyes.
#[cfg(feature = "atmosphere")]
fn patch_sky_wgsl_for_multiview(src: &str) -> String {
    src.replace(
            "struct SkyOut {\n    @builtin(position) position: vec4<f32>,\n    @location(0) ndc: vec2<f32>,\n};",
            "struct SkyOut {\n    @builtin(position) position: vec4<f32>,\n    @location(0) ndc: vec2<f32>,\n    @location(1) @interpolate(flat) view_index: u32,\n};",
        )
        .replace(
            "fn vs_sky_dome(@builtin(vertex_index) vi: u32) -> SkyOut {",
            "fn vs_sky_dome(@builtin(vertex_index) vi: u32, @builtin(view_index) view_index: u32) -> SkyOut {",
        )
        .replace(
            "    out.ndc = ndc;\n    return out;",
            "    out.ndc = ndc;\n    out.view_index = view_index;\n    return out;",
        )
        .replace(
            "    let near_h = u.inv_view_proj * vec4<f32>(in.ndc.x, in.ndc.y, 0.0, 1.0);\n    let far_h = u.inv_view_proj * vec4<f32>(in.ndc.x, in.ndc.y, 1.0, 1.0);",
            "    var inv_vp = u.inv_view_proj;\n    if (in.view_index != 0u) {\n        inv_vp = u.inv_view_proj_right;\n    }\n    let near_h = inv_vp * vec4<f32>(in.ndc.x, in.ndc.y, 0.0, 1.0);\n    let far_h = inv_vp * vec4<f32>(in.ndc.x, in.ndc.y, 1.0, 1.0);",
        )
}

#[cfg(feature = "atmosphere")]
impl AtmosphereSkyPass {
    fn new(
        device: &wgpu::Device,
        formats: TargetFormats,
        multiview_mask: Option<NonZeroU32>,
        hook: Option<&ColorHookBinding>,
    ) -> Self {
        let src = format!("{}\n{ATMOSPHERE_WGSL}", crate::post::TONEMAP_AGX_WGSL);
        let patch: Option<Patch<'_>> = multiview_mask.map(|_| &patch_sky_wgsl_for_multiview as _);
        let shader = crate::shader_module::create(
            device,
            "relic-atmosphere-sky-shader",
            &src,
            hook.map(|hook| hook.shader(0)),
            patch,
        );
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-atmosphere-sky-bgl"),
            entries: &ColorHookBinding::with_layout_entry(
                hook,
                &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
            ),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-atmosphere-sky-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = formats.create_pipeline(
            device,
            &wgpu::RenderPipelineDescriptor {
                label: Some("relic-atmosphere-sky-pipeline"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_sky_dome"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_sky_dome"),
                    compilation_options: Default::default(),
                    targets: &color_target(formats.color, None),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: formats.depth_state(false, wgpu::CompareFunction::LessEqual),
                multisample: formats.multisample(),
                multiview_mask,
                cache: None,
            },
        );
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-atmosphere-sky-ub"),
            contents: bytemuck::bytes_of(&AtmosphereUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-atmosphere-sky-bg"),
            layout: &bgl,
            entries: &ColorHookBinding::with_entry(
                hook,
                &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                }],
            ),
        });
        Self {
            formats,
            multiview_mask,
            pipeline,
            uniform_buf,
            bind_group,
        }
    }

    fn ensure_formats(
        &mut self,
        device: &wgpu::Device,
        formats: TargetFormats,
        multiview_mask: Option<NonZeroU32>,
        hook: Option<&ColorHookBinding>,
    ) {
        if self.formats != formats || self.multiview_mask != multiview_mask {
            *self = Self::new(device, formats, multiview_mask, hook);
        }
    }

    fn prepare_with(
        &self,
        uploader: &mut crate::upload::BufferUploader<'_>,
        camera: &Camera,
        right_camera: Option<&Camera>,
        config: &AtmosphereConfig,
        sun_dir: Vec3,
        hdr_output: bool,
    ) {
        let inv_vp = camera.unclipped_view_proj().inverse();
        let inv_vp_right = right_camera
            .map(|c| c.unclipped_view_proj().inverse())
            .unwrap_or(inv_vp);
        let u =
            AtmosphereUniforms::from_config(inv_vp, inv_vp_right, config, sun_dir, hdr_output, 1.0);
        uploader.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
    }

    fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// Compiles the sky dome.
#[cfg(all(test, feature = "atmosphere"))]
pub(crate) fn compile_sky_shader(
    device: &wgpu::Device,
    formats: TargetFormats,
    multiview_mask: Option<NonZeroU32>,
    hook: Option<&ColorHookBinding>,
) {
    AtmosphereSkyPass::new(device, formats, multiview_mask, hook);
}

#[cfg(feature = "atmosphere")]
#[derive(Debug)]
pub(super) struct AtmosphereIblBaker {
    pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    _equirect_tex: wgpu::Texture,
    equirect_view: wgpu::TextureView,
    equirect_bg: wgpu::BindGroup,
}

#[cfg(feature = "atmosphere")]
impl AtmosphereIblBaker {
    fn new(device: &wgpu::Device, ibl_cache: &IblCache) -> Self {
        let equirect_src = format!("{}\n{}", crate::post::TONEMAP_AGX_WGSL, ATMOSPHERE_WGSL);
        let shader = crate::shader_module::create(
            device,
            "relic-atmosphere-equirect-shader",
            &equirect_src,
            None, // Baked light keeps its colour.
            None,
        );
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-atmosphere-equirect-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::FRAGMENT)],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-atmosphere-equirect-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-atmosphere-equirect-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_equirect"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_equirect"),
                compilation_options: Default::default(),
                targets: &color_target(EQUIRECT_FORMAT, None),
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
        });
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-atmosphere-equirect-ub"),
            contents: bytemuck::bytes_of(&AtmosphereUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-atmosphere-equirect-bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });
        let equirect_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-atmosphere-equirect-tex"),
            size: wgpu::Extent3d {
                width: ATMOSPHERE_EQUIRECT_WIDTH,
                height: ATMOSPHERE_EQUIRECT_HEIGHT,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: EQUIRECT_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let equirect_view = equirect_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("relic-atmosphere-equirect-view"),
            ..Default::default()
        });
        let equirect_bg = ibl_cache.equirect_bind_group(device, &equirect_view);
        Self {
            pipeline,
            uniform_buf,
            bind_group,
            _equirect_tex: equirect_tex,
            equirect_view,
            equirect_bg,
        }
    }
}

#[cfg(feature = "atmosphere")]
#[derive(Debug)]
struct CachedAtmosphereIbl {
    key: u64,
    env: IblEnvironment,
    last_used_frame: u64,
}

/// Persistent GPU state for procedural [`AtmosphereConfig`] sky rendering and cached IBL cubemaps.
#[cfg(feature = "atmosphere")]
#[derive(Debug, Default)]
pub(super) struct AtmosphereState {
    sky_pass: Option<AtmosphereSkyPass>,
    ibl_baker: Option<AtmosphereIblBaker>,
    cached_ibls: Vec<CachedAtmosphereIbl>,
    bake_count: u64,
    #[cfg(feature = "aerial-perspective")]
    aerial_lut: Option<crate::atmosphere_lut::AerialPerspectiveLut>,
}

/// Zero-sized stub when the `atmosphere` feature is disabled.
#[cfg(not(feature = "atmosphere"))]
#[derive(Debug, Default)]
pub(super) struct AtmosphereState {}

#[cfg(feature = "atmosphere")]
impl AtmosphereState {
    pub(super) fn ensure_formats(
        &mut self,
        device: &wgpu::Device,
        formats: TargetFormats,
        multiview_mask: Option<NonZeroU32>,
        hook: Option<&ColorHookBinding>,
    ) {
        if let Some(sky) = &mut self.sky_pass {
            sky.ensure_formats(device, formats, multiview_mask, hook);
        }
    }

    /// Drops the sky made for another colour hook. Baked light has no hook and stays.
    pub(super) fn drop_sky(&mut self) {
        self.sky_pass = None;
    }

    pub(super) fn is_sky_warm(
        &self,
        formats: TargetFormats,
        multiview_mask: Option<NonZeroU32>,
    ) -> bool {
        self.sky_pass
            .as_ref()
            .is_some_and(|p| p.formats == formats && p.multiview_mask == multiview_mask)
    }

    pub(super) fn build_sky(
        device: &wgpu::Device,
        formats: TargetFormats,
        multiview_mask: Option<NonZeroU32>,
        hook: Option<&ColorHookBinding>,
    ) -> AtmosphereSkyPass {
        AtmosphereSkyPass::new(device, formats, multiview_mask, hook)
    }

    pub(super) fn install_sky(&mut self, pass: AtmosphereSkyPass) {
        self.sky_pass = Some(pass);
    }

    pub(super) fn is_ibl_baker_warm(&self) -> bool {
        self.ibl_baker.is_some()
    }

    pub(super) fn build_ibl_baker(
        device: &wgpu::Device,
        ibl_cache: &IblCache,
    ) -> AtmosphereIblBaker {
        AtmosphereIblBaker::new(device, ibl_cache)
    }

    pub(super) fn install_ibl_baker(&mut self, baker: AtmosphereIblBaker) {
        self.ibl_baker = Some(baker);
    }

    #[inline]
    pub(super) fn compiled_pipeline_count(&self) -> usize {
        usize::from(self.sky_pass.is_some()) + usize::from(self.ibl_baker.is_some())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "atmosphere sky preparation takes explicit GPU context, uploader, formats, multiview mask, stereo cameras, config, and lighting"
    )]
    pub(super) fn prepare_sky_with(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        formats: TargetFormats,
        multiview_mask: Option<NonZeroU32>,
        camera: &Camera,
        right_camera: Option<&Camera>,
        config: &AtmosphereConfig,
        sun_dir: Vec3,
        hdr_output: bool,
        hook: Option<&ColorHookBinding>,
    ) {
        let pass = self
            .sky_pass
            .get_or_insert_with(|| AtmosphereSkyPass::new(device, formats, multiview_mask, hook));
        pass.ensure_formats(device, formats, multiview_mask, hook);
        pass.prepare_with(uploader, camera, right_camera, config, sun_dir, hdr_output);
    }

    pub(super) fn draw_sky(&self, pass: &mut wgpu::RenderPass<'_>) {
        if let Some(sky) = &self.sky_pass {
            sky.draw(pass);
        }
    }

    pub(super) fn get_or_bake_ibl(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut encoder: Option<&mut wgpu::CommandEncoder>,
        ibl_cache: &mut IblCache,
        config: &AtmosphereConfig,
        sun_dir: Vec3,
        frame: u64,
    ) -> &IblEnvironment {
        let key = config.cache_key(sun_dir);
        if let Some(idx) = self.cached_ibls.iter().position(|e| e.key == key) {
            self.cached_ibls[idx].last_used_frame = frame;
            return &self.cached_ibls[idx].env;
        }
        let _trace = crate::perf_trace::scope(
            crate::perf_trace::TraceCategory::IblBake,
            "atmosphere-ibl-bake",
        );

        if let Some(enc) = encoder.as_deref_mut() {
            ibl_cache.encode_init(device, enc);
        } else {
            ibl_cache.ensure_initialized(queue);
        }
        let baker = self
            .ibl_baker
            .get_or_insert_with(|| AtmosphereIblBaker::new(device, ibl_cache));

        let quantized_sun = AtmosphereConfig::quantized_sun_vector(sun_dir);
        let u = AtmosphereUniforms::from_config(
            Mat4::IDENTITY,
            Mat4::IDENTITY,
            config,
            quantized_sun,
            true,
            2.0,
        );
        queue.write_buffer(&baker.uniform_buf, 0, bytemuck::bytes_of(&u));

        let slot_idx = if self.cached_ibls.len() < MAX_CACHED_ATMOSPHERE_IBLS {
            let env = ibl_cache.new_environment(device);
            self.cached_ibls.push(CachedAtmosphereIbl {
                key,
                env,
                last_used_frame: frame,
            });
            self.cached_ibls.len() - 1
        } else {
            let lru_idx = self
                .cached_ibls
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used_frame)
                .map_or(0, |(i, _)| i);
            self.cached_ibls[lru_idx].key = key;
            self.cached_ibls[lru_idx].last_used_frame = frame;
            lru_idx
        };

        let encode_passes = |enc: &mut wgpu::CommandEncoder| {
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("relic-atmosphere-equirect-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &baker.equirect_view,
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
                pass.set_pipeline(&baker.pipeline);
                pass.set_bind_group(0, &baker.bind_group, &[]);
                pass.draw(0..3, 0..1);
            }
            ibl_cache.encode_convolution(enc, &baker.equirect_bg, &self.cached_ibls[slot_idx].env);
        };
        if let Some(enc) = encoder {
            encode_passes(enc);
        } else {
            let mut standalone = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("relic-atmosphere-ibl-bake-encoder"),
            });
            encode_passes(&mut standalone);
            queue.submit([standalone.finish()]);
        }

        self.bake_count += 1;
        &self.cached_ibls[slot_idx].env
    }

    pub(super) fn evict_stale(&mut self, frame: u64, max_idle_frames: u64) {
        self.cached_ibls
            .retain(|entry| entry.last_used_frame.saturating_add(max_idle_frames) >= frame);
    }

    pub(super) fn touch_ibl(&mut self, config: &AtmosphereConfig, sun_dir: Vec3, frame: u64) {
        let key = config.cache_key(sun_dir);
        if let Some(entry) = self.cached_ibls.iter_mut().find(|e| e.key == key) {
            entry.last_used_frame = frame;
        }
    }

    #[inline]
    pub(super) const fn bake_count(&self) -> u64 {
        self.bake_count
    }

    pub(super) fn peek_cached_ibl(
        &self,
        config: &AtmosphereConfig,
        sun_dir: Vec3,
    ) -> Option<&IblEnvironment> {
        let key = config.cache_key(sun_dir);
        self.cached_ibls
            .iter()
            .find(|e| e.key == key)
            .map(|e| &e.env)
    }

    #[cfg(feature = "aerial-perspective")]
    pub(super) fn resolve_aerial_perspective(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: Option<&mut wgpu::CommandEncoder>,
        timer: Option<&crate::timing::PassTimer>,
        config: &AtmosphereConfig,
        sun_dir: Vec3,
    ) -> Option<crate::atmosphere_lut::AerialPerspectiveSources> {
        config.aerial_cache_key(sun_dir)?;
        let lut = self
            .aerial_lut
            .get_or_insert_with(|| crate::atmosphere_lut::AerialPerspectiveLut::new(device));
        lut.get_or_bake(device, queue, encoder, timer, config, sun_dir)
    }

    #[cfg(feature = "aerial-perspective")]
    #[inline]
    pub(super) fn aerial_bake_count(&self) -> u64 {
        self.aerial_lut.as_ref().map_or(0, |l| l.bake_count())
    }
}

#[cfg(not(feature = "atmosphere"))]
impl AtmosphereState {
    pub(super) fn ensure_formats(
        &mut self,
        _device: &wgpu::Device,
        _formats: TargetFormats,
        _multiview_mask: Option<NonZeroU32>,
        _hook: Option<&ColorHookBinding>,
    ) {
    }

    pub(super) fn drop_sky(&mut self) {}

    pub(super) fn evict_stale(&mut self, _frame: u64, _max_idle_frames: u64) {}

    #[inline]
    pub(super) const fn bake_count(&self) -> u64 {
        0
    }

    #[inline]
    pub(super) const fn compiled_pipeline_count(&self) -> usize {
        0
    }
}

pub(super) struct BackdropView<'a> {
    pub(super) formats: TargetFormats,
    pub(super) multiview_mask: Option<NonZeroU32>,
    pub(super) right_camera: Option<&'a Camera>,
    pub(super) hdr_output: bool,
    pub(super) frame: u64,
    pub(super) color_hook: Option<&'a ColorHookBinding>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "backdrop and IBL resolution takes explicit GPU context, staging belt, view state, scene, camera, and renderer caches"
)]
pub(super) fn prepare_backdrop_and_ibl<'a>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mut encoder: Option<&mut wgpu::CommandEncoder>,
    belt: &mut crate::upload::StagingBelt,
    view: BackdropView<'_>,
    scene: &Scene,
    camera: &Camera,
    ibl_cache: &'a mut OnceLock<IblCache>,
    skybox: &mut Option<SkyboxPass>,
    atmosphere: &'a mut AtmosphereState,
) -> (Option<&'a IblEnvironment>, ActiveBackdrop) {
    let BackdropView {
        formats,
        multiview_mask,
        right_camera,
        hdr_output,
        frame,
        color_hook,
    } = view;
    if let Some(cfg) = scene.environment() {
        let _ = ibl_cache.get_or_init(|| IblCache::new(device));
        let Some(cache) = ibl_cache.get_mut() else {
            unreachable!();
        };
        let env = match encoder.as_deref_mut() {
            Some(enc) => cache.get_or_encode_bake_stamped(
                device,
                queue,
                enc,
                cfg.map.content_id(),
                cfg.map.width(),
                cfg.map.height(),
                cfg.map.pixels(),
                frame,
            ),
            None => cache.get_or_bake_stamped(
                device,
                queue,
                cfg.map.content_id(),
                cfg.map.width(),
                cfg.map.height(),
                cfg.map.pixels(),
                frame,
            ),
        };
        let backdrop = if cfg.render_skybox {
            let pass = skybox.get_or_insert_with(|| {
                SkyboxPass::new_with_multiview(device, formats, multiview_mask, color_hook)
            });
            pass.ensure_formats_with_multiview(device, formats, multiview_mask);
            let mut uploader = crate::upload::BufferUploader::new(belt, encoder, queue);
            pass.prepare_with_right(
                device,
                &mut uploader,
                camera,
                right_camera,
                env,
                SkyboxParams::new()
                    .with_rotation_yaw(cfg.rotation_yaw)
                    .with_background_blur(cfg.background_blur)
                    .with_background_intensity(cfg.background_intensity)
                    .with_hdr_output(hdr_output),
            );
            ActiveBackdrop::Cubemap
        } else {
            #[cfg(feature = "atmosphere")]
            if let Some(atmo) = scene.atmosphere() {
                let mut uploader = crate::upload::BufferUploader::new(belt, encoder, queue);
                atmosphere.prepare_sky_with(
                    device,
                    &mut uploader,
                    formats,
                    multiview_mask,
                    camera,
                    right_camera,
                    atmo,
                    scene.directional_light.direction,
                    hdr_output,
                    color_hook,
                );
                ActiveBackdrop::Atmosphere
            } else {
                ActiveBackdrop::None
            }
            #[cfg(not(feature = "atmosphere"))]
            {
                let _ = (atmosphere, belt);
                ActiveBackdrop::None
            }
        };
        (Some(env), backdrop)
    } else {
        #[cfg(feature = "atmosphere")]
        if let Some(atmo) = scene.atmosphere() {
            let _ = ibl_cache.get_or_init(|| IblCache::new(device));
            let Some(cache) = ibl_cache.get_mut() else {
                unreachable!();
            };
            let sun_dir = scene.directional_light.direction;
            {
                let mut uploader =
                    crate::upload::BufferUploader::new(belt, encoder.as_deref_mut(), queue);
                atmosphere.prepare_sky_with(
                    device,
                    &mut uploader,
                    formats,
                    multiview_mask,
                    camera,
                    right_camera,
                    atmo,
                    sun_dir,
                    hdr_output,
                    color_hook,
                );
            }
            let env =
                atmosphere.get_or_bake_ibl(device, queue, encoder, cache, atmo, sun_dir, frame);
            return (Some(env), ActiveBackdrop::Atmosphere);
        }
        #[cfg(not(feature = "atmosphere"))]
        let _ = (atmosphere, belt);
        (None, ActiveBackdrop::None)
    }
}

impl Renderer {
    /// Total number of procedural [`AtmosphereConfig`] PMREM/IBL cubemap bakes executed by this
    /// renderer since construction.
    ///
    /// Remains constant (`0` per-frame delta) whenever `scene.atmosphere` and the quantized
    /// `scene.directional_light.direction` hit the cached cubemap.
    #[inline]
    pub fn atmosphere_bake_count(&self) -> u64 {
        self.atmosphere.bake_count()
    }

    /// Total number of `32 × 32 × 32` `Rgba16Float` Hillaire 2020 Aerial Perspective Volume LUT
    /// rebuilds executed by this renderer since construction (`--features aerial-perspective`).
    ///
    /// Remains constant (`0` steady-state delta, even while orbiting/moving the camera) whenever
    /// [`AtmosphereConfig::aerial_cache_key`] hits the cached volume.
    #[cfg(feature = "aerial-perspective")]
    #[inline]
    pub fn aerial_perspective_bake_count(&self) -> u64 {
        self.atmosphere.aerial_bake_count()
    }
}

#[cfg(feature = "atmosphere")]
const ATMOSPHERE_WGSL: &str = r#"
const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

const TOTAL_RAYLEIGH: vec3<f32> = vec3<f32>(5.804543e-6, 1.3562911e-5, 3.0265902e-5);
const MIE_PER_TURBIDITY: vec3<f32> = vec3<f32>(1.5971129e-3, 2.4128685e-3, 3.5406136e-3);
const RAYLEIGH_ZENITH_LENGTH: f32 = 8400.0;
const MIE_ZENITH_LENGTH: f32 = 1250.0;
const RADIANCE_SCALE: f32 = 2.5;
const SUN_CUTOFF_ANGLE: f32 = 1.6110732;
const SUN_STEEPNESS: f32 = 1.5;

struct AtmosphereUniforms {
    inv_view_proj: mat4x4<f32>,
    inv_view_proj_right: mat4x4<f32>,
    sun_dir_intensity: vec4<f32>,
    scatter_params: vec4<f32>,
    ground_exposure: vec4<f32>,
    mode: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: AtmosphereUniforms;

struct SkyOut {
    @builtin(position) position: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

struct EquirectOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_sky_dome(@builtin(vertex_index) vi: u32) -> SkyOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    let ndc = vec2<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0);
    var out: SkyOut;
    out.position = vec4<f32>(ndc.x, ndc.y, 1.0, 1.0);
    out.ndc = ndc;
    return out;
}

@vertex
fn vs_equirect(@builtin(vertex_index) vi: u32) -> EquirectOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var out: EquirectOut;
    out.position = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

struct UpperScatter {
    rgb: vec3<f32>,
    f_ex: vec3<f32>,
};

fn eval_upper_sky(
    ray: vec3<f32>,
    sun: vec3<f32>,
    beta_r: vec3<f32>,
    beta_m: vec3<f32>,
    g: f32,
    e_sun: f32,
    sunset_t: f32,
    exposure: f32,
) -> UpperScatter {
    let cos_z = max(ray.y, 0.0);
    let z_deg = acos(clamp(cos_z, 0.0, 1.0)) * (180.0 / PI);
    let denom = max(cos_z + 0.15 * pow(max(93.885 - z_deg, 0.5), -1.253), 1e-4);
    let s_r = RAYLEIGH_ZENITH_LENGTH / denom;
    let s_m = MIE_ZENITH_LENGTH / denom;
    let f_ex = exp(-(beta_r * s_r + beta_m * s_m));

    let cos_theta = clamp(dot(ray, sun), -1.0, 1.0);
    let r_phase = (3.0 / (16.0 * PI)) * (1.0 + cos_theta * cos_theta);
    let g2 = g * g;
    let m_phase = (1.0 / (4.0 * PI)) * (1.0 - g2) / pow(max(1.0 - 2.0 * g * cos_theta + g2, 1e-4), 1.5);

    let beta_sum = beta_r + beta_m;
    let safe_sum = max(beta_sum, vec3<f32>(1e-10));
    let raw_scatter = (beta_r * r_phase + beta_m * m_phase) / safe_sum;
    let scatter = select(vec3<f32>(0.0), raw_scatter, beta_sum > vec3<f32>(1e-10));

    let base = pow(max(e_sun * scatter * (vec3<f32>(1.0) - f_ex), vec3<f32>(0.0)), vec3<f32>(1.5));
    let sunset_mul = max(
        vec3<f32>(1.0) + sunset_t * (sqrt(max(e_sun * scatter * f_ex, vec3<f32>(0.0))) - vec3<f32>(1.0)),
        vec3<f32>(0.0),
    );
    let night_floor = vec3<f32>(0.002, 0.0025, 0.004);
    var res: UpperScatter;
    res.rgb = (base * sunset_mul * RADIANCE_SCALE + night_floor) * exposure;
    res.f_ex = f_ex;
    return res;
}

fn eval_atmosphere_sky(world_dir: vec3<f32>) -> vec3<f32> {
    let exposure = max(u.ground_exposure.w, 0.0);
    if exposure <= 0.0 {
        return vec3<f32>(0.0);
    }
    let sun = normalize(u.sun_dir_intensity.xyz);
    let sun_intensity = max(u.sun_dir_intensity.w, 0.0);
    let turbidity = max(u.scatter_params.x, 0.1);
    let rayleigh = max(u.scatter_params.y, 0.0);
    let mie_coeff = max(u.scatter_params.z, 0.0);
    let g = clamp(u.scatter_params.w, -0.995, 0.995);
    let ground_albedo = clamp(u.ground_exposure.xyz, vec3<f32>(0.0), vec3<f32>(1.0));

    let sun_fade = exp(min(sun.y, 0.0) * 5.0);
    let rayleigh_coeff = max(rayleigh - (1.0 - sun_fade), 0.0);
    let beta_r = TOTAL_RAYLEIGH * rayleigh_coeff;
    let beta_m = MIE_PER_TURBIDITY * (turbidity * mie_coeff);

    let sun_zenith = acos(clamp(sun.y, -1.0, 1.0));
    let e_sun = sun_intensity * max(1.0 - exp(-((SUN_CUTOFF_ANGLE - sun_zenith) / SUN_STEEPNESS)), 0.0);
    let sl = clamp(1.0 - sun.y, 0.0, 1.0);
    let sl2 = sl * sl;
    let sunset_t = sl2 * sl2 * sl;

    var rgb = vec3<f32>(0.0);
    if world_dir.y >= 0.0 {
        let upper = eval_upper_sky(world_dir, sun, beta_r, beta_m, g, e_sun, sunset_t, exposure);
        let cos_theta = clamp(dot(world_dir, sun), -1.0, 1.0);
        let horizon_mask = smoothstep(-0.015, 0.015, world_dir.y);
        var disc_boost = 0.0;
        if u.mode.y > 1.5 {
            disc_boost = smoothstep(0.9945, 0.9990, cos_theta) * 1.8;
        } else if u.mode.y > 0.5 {
            disc_boost = smoothstep(0.99972, 0.99992, cos_theta) * 3.2;
        }
        rgb = upper.rgb + upper.f_ex * (disc_boost * e_sun * exposure * horizon_mask);
    } else {
        let horiz_raw = vec3<f32>(world_dir.x, 0.015, world_dir.z);
        let horiz_len2 = dot(horiz_raw, horiz_raw);
        let horiz_dir = select(vec3<f32>(0.0, 1.0, 0.0), horiz_raw * inverseSqrt(horiz_len2), horiz_len2 > 1e-8);
        let horiz = eval_upper_sky(horiz_dir, sun, beta_r, beta_m, g, e_sun, sunset_t, exposure);
        let zenith = eval_upper_sky(vec3<f32>(0.0, 1.0, 0.0), sun, beta_r, beta_m, g, e_sun, sunset_t, exposure);
        let sun_clamp_dir = normalize(vec3<f32>(sun.x, max(sun.y, 0.02), sun.z));
        let sun_upper = eval_upper_sky(sun_clamp_dir, sun, beta_r, beta_m, g, e_sun, sunset_t, exposure);
        let direct_ground = sun_upper.f_ex * (e_sun * 0.08 * max(sun.y, 0.0) * exposure);
        let ground_lit = ground_albedo * (horiz.rgb * 0.55 + zenith.rgb * 0.45 + direct_ground);
        let t_ground = smoothstep(0.0, 0.16, -world_dir.y);
        rgb = mix(horiz.rgb, ground_lit, t_ground);
    }
    return clamp(rgb, vec3<f32>(0.0), vec3<f32>(65000.0));
}

@fragment
fn fs_sky_dome(in: SkyOut) -> @location(0) vec4<f32> {
    let near_h = u.inv_view_proj * vec4<f32>(in.ndc.x, in.ndc.y, 0.0, 1.0);
    let far_h = u.inv_view_proj * vec4<f32>(in.ndc.x, in.ndc.y, 1.0, 1.0);
    let near_p = near_h.xyz / select(near_h.w, 1e-6, abs(near_h.w) < 1e-6);
    let far_p = far_h.xyz / select(far_h.w, 1e-6, abs(far_h.w) < 1e-6);
    let world_dir = normalize(far_p - near_p);

    //@hook:    let hdr = _relic_hook_sky(eval_atmosphere_sky(world_dir), world_dir);
    let hdr = eval_atmosphere_sky(world_dir); //@nohook
    let ldr = tonemap_agx(max(hdr, vec3<f32>(0.0)));
    let out_rgb = select(ldr, hdr, u.mode.x >= 0.5);
    return vec4<f32>(out_rgb, 1.0);
}

@fragment
fn fs_equirect(in: EquirectOut) -> @location(0) vec4<f32> {
    let phi = (in.uv.x - 0.5) * TAU;
    let theta = clamp(in.uv.y, 0.0, 1.0) * PI;
    let sin_t = sin(theta);
    let dir = vec3<f32>(sin_t * cos(phi), cos(theta), sin_t * sin(phi));
    return vec4<f32>(eval_atmosphere_sky(dir), 1.0);
}
"#;

#[cfg(all(test, feature = "atmosphere"))]
mod tests {
    use relic_core::{
        BoxGeometry, EnvironmentConfig, EnvironmentMap, Mesh, PerspectiveCamera, StandardMaterial,
        Texture2D,
    };

    use super::*;
    use crate::{GpuContext, OffscreenTarget};

    #[test]
    fn atmosphere_uniforms_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<AtmosphereUniforms>(), 192);
        assert_eq!(std::mem::size_of::<AtmosphereUniforms>() % 16, 0);
    }

    #[test]
    fn renderer_encode_into_bakes_atmosphere_ibl_and_capped_textures_in_single_encoder() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let mut scene = Scene::new();
        scene.set_atmosphere(Some(AtmosphereConfig::default()));
        let albedo_id = scene.add_texture(Texture2D::checkerboard(64, 8, 0xffffff, 0x333333));
        let normal_id = scene.add_texture(Texture2D::normal_wave(64, 4.0, 0.7));
        scene.add_mesh(Mesh::new(
            BoxGeometry::cube(1.5),
            StandardMaterial::default()
                .with_albedo_map(albedo_id)
                .with_normal_map(normal_id)
                .with_roughness(0.35),
        ));

        let formats = TargetFormats::default();
        let target = OffscreenTarget::new(&gpu.device, 64, 64, formats);
        let camera = PerspectiveCamera::new(1.0, 1.0, 0.1, 100.0)
            .look_at(Vec3::new(0.0, 1.0, 3.5), Vec3::ZERO);
        let mut renderer = Renderer::new(&gpu.device, formats);
        renderer.set_max_texture_dim(Some(16));

        // Frame 1: fresh renderer with Atmosphere IBL bake + LTC/shadow/IBL init + GPU texture
        // downsampling all encoded onto one caller-owned CommandEncoder.
        let mut enc1 = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("single-encoder-atmosphere-frame"),
            });
        renderer.encode_into(&gpu.device, &gpu.queue, &mut enc1, &scene, &camera, &target);
        gpu.queue.submit([enc1.finish()]);

        assert_eq!(renderer.atmosphere_bake_count(), 1);
        let rgba1 = target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("readback 1");
        assert!(
            rgba1
                .as_chunks::<4>()
                .0
                .iter()
                .any(|px| px[0] > 20 || px[2] > 20),
            "single-encoder atmosphere frame should render visible sky & lit mesh"
        );

        // Frame 2: switch to equirectangular EnvironmentMap and bake on a single encoder.
        let env_map = EnvironmentMap::from_rgb_f32(16, 8, vec![[0.8, 0.6, 0.4]; 16 * 8]);
        scene.set_environment(Some(EnvironmentConfig::new(env_map)));
        let mut enc2 = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("single-encoder-envmap-frame"),
            });
        renderer.encode_into(&gpu.device, &gpu.queue, &mut enc2, &scene, &camera, &target);
        gpu.queue.submit([enc2.finish()]);

        let rgba2 = target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("readback 2");
        assert!(
            rgba2.as_chunks::<4>().0.iter().any(|px| px[0] > 20),
            "single-encoder envmap frame should render visible skybox & lit mesh"
        );
    }
}
