//! Opt-in temporal 1/4-pixel (`2×2` Bayer checkerboard) half-resolution procedural volumetric
//! sky cloud stage (`--features volumetric-clouds`).
//!
//! Renders billowy Perlin–Worley / FBM clouds with Beer–Lambert transmittance, Schneider powder
//! attenuation, and dual-lobe Henyey–Greenstein silver-lining scattering behind scene geometry
//! (sky pixels only). Requires only `wgpu::Features::empty()` and `Limits::downlevel_defaults()`.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use relic_core::{Camera, Scene, VolumetricCloudConfig};

use super::cloud_shadow::{
    CLOUD_SHADOW_SAMPLE_WGSL, CloudShadowBinding, CloudShadowFallback, CloudShadowMap,
};
use super::clouds_wgsl::{
    CLOUDS_COMMON_WGSL, CLOUDS_COMPOSITE_WGSL, CLOUDS_MARCH_WGSL, CLOUDS_REPROJECT_WGSL,
};
use super::stage::{
    Attachment, StageCx, buffer_entry, depth_entry, fullscreen_pass, fullscreen_pipeline,
    fullscreen_shader, hooked_fullscreen_shader, sampler_bind, sampler_entry, uniform_buffer,
    view_entry,
};
use super::taa::is_camera_cut;
use crate::color_hook::ColorHookBinding;
use crate::context::uniform_entry;
use crate::texture::sampled_texture_entry;

/// Per-frame sky, sun, and animation inputs consumed by the volumetric cloud stage.
///
/// [`crate::Renderer`] constructs and feeds this automatically from [`Scene::volumetric_clouds`],
/// [`Scene::directional_light`], [`Scene::atmosphere`], and [`Scene::time`]. Standalone
/// [`super::EffectComposer`] callers can supply it directly via
/// [`super::EffectComposer::set_volumetric_clouds`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VolumetricCloudSources {
    /// Cloud layer configuration (coverage, density, altitude shell, wind, scattering, steps).
    pub config: VolumetricCloudConfig,
    /// Unit world-space direction pointing *toward* the sun.
    pub sun_dir: Vec3,
    /// Linear HDR solar radiance illuminating the cloud tops and silver linings.
    pub sun_color: [f32; 3],
    /// Linear HDR zenith sky radiance for top-of-cloud ambient fill.
    pub sky_zenith: [f32; 3],
    /// Linear HDR horizon sky radiance for cloud-base bounce and aerial perspective.
    pub sky_horizon: [f32; 3],
    /// Scene animation time in seconds driving horizontal wind advection.
    pub time: f32,
}

impl VolumetricCloudSources {
    /// Builds [`VolumetricCloudSources`] from a [`Scene`] when [`Scene::volumetric_clouds`] is
    /// present and active, returning `None` otherwise.
    #[must_use]
    pub fn from_scene(scene: &Scene) -> Option<Self> {
        let config = scene.volumetric_clouds?.sanitized();
        if !config.active() {
            return None;
        }
        let sun_dir = scene
            .directional_light
            .direction
            .normalize_or(Vec3::new(0.4, 0.5, 0.7).normalize());
        let light_rgb = scene
            .directional_light
            .color
            .map(|c| (c * scene.directional_light.intensity.max(0.0)).max(0.0));

        let (sun_color, sky_zenith, sky_horizon) = if let Some(atmo) = scene.atmosphere {
            let zenith = atmo.sample_sky_without_sun_disc(Vec3::Y, sun_dir);
            let horiz_dir = Vec3::new(sun_dir.x, 0.08, sun_dir.z).normalize_or(Vec3::X);
            let horizon = atmo.sample_sky_without_sun_disc(horiz_dir, sun_dir);
            // Warm the cloud sunlight smoothly as the sun approaches the golden-hour horizon.
            let elev = sun_dir.y.clamp(0.0, 1.0);
            let sunset_t = (1.0 - elev).powi(4);
            let tint = [
                1.0 + 0.35 * sunset_t,
                1.0 - 0.18 * sunset_t,
                1.0 - 0.55 * sunset_t,
            ];
            let sun_fade = (sun_dir.y * 5.0).clamp(0.0, 1.0);
            let sun_col = [
                light_rgb[0] * tint[0] * sun_fade,
                light_rgb[1] * tint[1] * sun_fade,
                light_rgb[2] * tint[2] * sun_fade,
            ];
            (sun_col, zenith, horizon)
        } else {
            let zenith = scene
                .hemisphere_light
                .map_or(scene.background, |h| h.sky_color.map(|c| c * h.intensity));
            (light_rgb, zenith, scene.background)
        };

        Some(Self {
            config,
            sun_dir,
            sun_color,
            sky_zenith,
            sky_horizon,
            time: if scene.time.is_finite() {
                scene.time
            } else {
                0.0
            },
        })
    }

    /// Whether these cloud sources will render visible clouds.
    #[inline]
    #[must_use]
    pub fn active(&self) -> bool {
        self.config.active()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct CloudUniforms {
    inv_view_proj: [[f32; 4]; 4],
    prev_view_proj: [[f32; 4]; 4],
    /// `[cam.x, cam.y, cam.z, time]`.
    camera_pos_time: [f32; 4],
    /// `[width, height, 1/width, 1/height]` full resolution.
    viewport: [f32; 4],
    /// `[hw, hh, 1/hw, 1/hh]` half resolution.
    half_viewport: [f32; 4],
    /// `[sun_dir.x, sun_dir.y, sun_dir.z, silver_lining]`.
    sun_dir_silver: [f32; 4],
    /// `[sun_r, sun_g, sun_b, ambient_scale]`.
    sun_color_ambient: [f32; 4],
    /// `[zenith_r, zenith_g, zenith_b, coverage]`.
    sky_zenith_cov: [f32; 4],
    /// `[horizon_r, horizon_g, horizon_b, density]`.
    sky_horizon_dens: [f32; 4],
    /// `[altitude_bottom, altitude_top, wind_x * wind_speed, wind_z * wind_speed]`.
    shell_wind: [f32; 4],
    /// `[frame_index, history_valid, steps, 0.0]`.
    temporal: [f32; 4],
    /// `[qw, qh, 1/qw, 1/qh]` 1/4-pixel (`hw/2 × hh/2`) march target.
    quarter_viewport: [f32; 4],
    /// World → sun-space orthographic clip matrix for foreground cloud-shadow modulation.
    cloud_shadow_matrix: [[f32; 4]; 4],
    /// `[enabled, shadow_strength, surface_shadow, shadow_extent]`.
    cloud_shadow_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<CloudUniforms>() == 368);
const _: () = assert!(std::mem::size_of::<CloudUniforms>().is_multiple_of(16));

#[derive(Debug)]
struct CloudPipelines {
    msaa: bool,
    hdr_format: wgpu::TextureFormat,
    march_bgl: wgpu::BindGroupLayout,
    march: wgpu::RenderPipeline,
    reproject_bgl: wgpu::BindGroupLayout,
    reproject: wgpu::RenderPipeline,
    composite_bgl: wgpu::BindGroupLayout,
    composite: wgpu::RenderPipeline,
}

#[derive(Debug)]
struct CloudTargets {
    /// 1/4-pixel (`hw/2 × hh/2`) coherent raymarch output (`Rgba16Float`).
    quarter: Attachment,
    /// Ping-pong half-resolution `(radiance.rgb, transmittance)` buffers (`Rgba16Float`).
    history: [Attachment; 2],
    /// Full-resolution HDR color target with sky clouds composited behind foreground geometry.
    out: Attachment,
}

#[derive(Debug)]
struct CloudBindGroups {
    shadow_view: Option<wgpu::TextureView>,
    march: wgpu::BindGroup,
    /// Entry `i` reads `history[1 - i]` + `quarter` in `reproject`, writes `history[i]`, and
    /// composites `history[i]` over the upstream HDR color.
    pair: [(wgpu::BindGroup, wgpu::BindGroup); 2],
}

/// Lazy temporal volumetric sky cloud stage owned by [`super::EffectComposer`].
#[derive(Debug)]
pub(super) struct CloudStage {
    ubo: wgpu::Buffer,
    shadow_map: CloudShadowMap,
    shadow_fallback: CloudShadowFallback,
    pipelines: Option<CloudPipelines>,
    targets: Option<CloudTargets>,
    bind_groups: Option<CloudBindGroups>,
    prev_camera: Option<Camera>,
    prev_view_proj: Mat4,
    prev_config: Option<VolumetricCloudConfig>,
    prev_sun_dir: Option<Vec3>,
    frame_index: u32,
    history_idx: usize,
    history_valid: bool,
}

impl CloudStage {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        Self {
            ubo: uniform_buffer::<CloudUniforms>(device, "relic-clouds-ub"),
            shadow_map: CloudShadowMap::new(device),
            shadow_fallback: CloudShadowFallback::new(device, "relic-clouds-shadow-fallback"),
            pipelines: None,
            targets: None,
            bind_groups: None,
            prev_camera: None,
            prev_view_proj: Mat4::IDENTITY,
            prev_config: None,
            prev_sun_dir: None,
            frame_index: 0,
            history_idx: 0,
            history_valid: false,
        }
    }

    /// Whether the pipelines for this output are compiled.
    pub(super) fn is_warm(&self, hdr_format: wgpu::TextureFormat, msaa: bool) -> bool {
        self.pipelines
            .as_ref()
            .is_some_and(|p| p.msaa == msaa && p.hdr_format == hdr_format)
    }

    /// Compiles the pipelines unless [`Self::is_warm`].
    pub(super) fn ensure_pipelines(
        &mut self,
        device: &wgpu::Device,
        hdr_format: wgpu::TextureFormat,
        msaa: bool,
        hook: Option<&ColorHookBinding>,
    ) {
        if !self.is_warm(hdr_format, msaa) {
            self.pipelines = Some(Self::build_pipelines(device, msaa, hdr_format, hook));
            self.bind_groups = None;
        }
    }

    /// Allocates half-res ping-pong history + full-res composite targets + `512 × 512` `R16Float`
    /// sun-space cloud shadow map and bind groups, returning the stage's output HDR color view.
    pub(super) fn prepare(
        &mut self,
        cx: &StageCx<'_>,
        color: &wgpu::TextureView,
        sources: Option<&VolumetricCloudSources>,
    ) -> wgpu::TextureView {
        self.ensure_pipelines(cx.device, cx.hdr_format, cx.msaa, cx.hook_binding());
        self.shadow_fallback.ensure_uploaded(cx.queue);
        let shadow_binding =
            sources.and_then(|s| self.shadow_map.prepare(cx.device, cx.camera.eye, s));
        let shadow_view_opt = shadow_binding.as_ref().map(|b| b.view.clone());
        let (hw, hh) = (cx.width.div_ceil(2), cx.height.div_ceil(2));
        let (qw, qh) = (hw.div_ceil(2), hh.div_ceil(2));
        let hdr_format = cx.hdr_format;
        let targets = self.targets.get_or_insert_with(|| {
            let half =
                |label| Attachment::new(cx.device, label, hw, hh, wgpu::TextureFormat::Rgba16Float);
            self.history_valid = false;
            self.history_idx = 0;
            CloudTargets {
                quarter: Attachment::new(
                    cx.device,
                    "relic-clouds-quarter",
                    qw,
                    qh,
                    wgpu::TextureFormat::Rgba16Float,
                ),
                history: [
                    half("relic-clouds-history-0"),
                    half("relic-clouds-history-1"),
                ],
                out: Attachment::new(
                    cx.device,
                    "relic-clouds-color",
                    cx.width,
                    cx.height,
                    hdr_format,
                ),
            }
        });
        if cx.rebuild
            || self
                .bind_groups
                .as_ref()
                .is_some_and(|bg| bg.shadow_view != shadow_view_opt)
        {
            self.bind_groups = None;
        }
        if self.bind_groups.is_none()
            && let Some(pipes) = &self.pipelines
        {
            let shadow_tex_view = shadow_view_opt
                .as_ref()
                .unwrap_or_else(|| self.shadow_fallback.view());
            let group = |label, layout, entries: &[wgpu::BindGroupEntry<'_>]| {
                cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout,
                    entries,
                })
            };
            let (ubo, depth) = (buffer_entry(0, &self.ubo), view_entry(1, cx.depth));
            let march = group(
                "relic-clouds-march-bg",
                &pipes.march_bgl,
                &ColorHookBinding::with_entry(cx.hook_binding(), &[ubo.clone(), depth.clone()]),
            );
            let pair = std::array::from_fn(|i| {
                let prev = &targets.history[1 - i].view;
                let curr = &targets.history[i].view;
                let reproj_bg = group(
                    "relic-clouds-reproject-bg",
                    &pipes.reproject_bgl,
                    &[
                        ubo.clone(),
                        view_entry(1, &targets.quarter.view),
                        view_entry(2, prev),
                        sampler_bind(3, cx.sampler),
                    ],
                );
                let comp_bg = group(
                    "relic-clouds-composite-bg",
                    &pipes.composite_bgl,
                    &[
                        ubo.clone(),
                        depth.clone(),
                        view_entry(2, curr),
                        view_entry(3, color),
                        sampler_bind(4, cx.sampler),
                        view_entry(5, shadow_tex_view),
                    ],
                );
                (reproj_bg, comp_bg)
            });
            self.bind_groups = Some(CloudBindGroups {
                shadow_view: shadow_view_opt,
                march,
                pair,
            });
        }
        targets.out.view.clone()
    }

    #[inline]
    pub(super) fn shadow_binding(&self) -> Option<&CloudShadowBinding> {
        self.shadow_map.latest_binding()
    }

    /// Uploads per-frame cloud uniforms and records the half-res temporal march + full-res
    /// depth-masked sky composite passes.
    pub(super) fn encode(
        &mut self,
        cx: &StageCx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        mut belt: Option<&mut crate::upload::StagingBelt>,
        sources: &VolumetricCloudSources,
    ) {
        self.shadow_map.encode(
            cx.queue,
            encoder,
            belt.as_deref_mut(),
            cx.camera.eye,
            sources,
            cx.timer,
        );
        let (Some(pipes), Some(targets), Some(bgs)) =
            (&self.pipelines, &self.targets, &self.bind_groups)
        else {
            return;
        };

        let cfg = sources.config.sanitized();
        let curr_vp = cx.camera.proj_matrix() * cx.camera.view_matrix();
        let inv_vp = curr_vp.inverse();
        let cut = self
            .prev_camera
            .as_ref()
            .is_none_or(|prev| is_camera_cut(prev, cx.camera));
        // Reset history immediately when major cloud or sun sliders change so UI edits feel instant.
        let cfg_changed = self.prev_config.is_none_or(|prev| {
            (prev.coverage - cfg.coverage).abs() > 1e-4
                || (prev.density - cfg.density).abs() > 1e-4
                || (prev.altitude_bottom - cfg.altitude_bottom).abs() > 1e-2
                || (prev.altitude_top - cfg.altitude_top).abs() > 1e-2
                || (prev.silver_lining - cfg.silver_lining).abs() > 1e-3
                || (prev.ambient_scale - cfg.ambient_scale).abs() > 1e-3
        }) || self
            .prev_sun_dir
            .is_none_or(|prev_sun| prev_sun.dot(sources.sun_dir) < 0.9998);
        let history_valid = self.history_valid && !cut && !cfg_changed;
        let prev_vp = if history_valid {
            self.prev_view_proj
        } else {
            curr_vp
        };

        let (hw, hh) = (
            targets.history[0].width as f32,
            targets.history[0].height as f32,
        );
        let (qw, qh) = (targets.quarter.width as f32, targets.quarter.height as f32);
        let wind_vel = cfg.wind_direction * cfg.wind_speed;
        let uniforms = CloudUniforms {
            inv_view_proj: inv_vp.to_cols_array_2d(),
            prev_view_proj: prev_vp.to_cols_array_2d(),
            camera_pos_time: [
                cx.camera.eye.x,
                cx.camera.eye.y,
                cx.camera.eye.z,
                sources.time,
            ],
            viewport: cx.viewport(),
            half_viewport: [hw, hh, 1.0 / hw.max(1.0), 1.0 / hh.max(1.0)],
            sun_dir_silver: [
                sources.sun_dir.x,
                sources.sun_dir.y,
                sources.sun_dir.z,
                cfg.silver_lining,
            ],
            sun_color_ambient: [
                sources.sun_color[0],
                sources.sun_color[1],
                sources.sun_color[2],
                cfg.ambient_scale,
            ],
            sky_zenith_cov: [
                sources.sky_zenith[0],
                sources.sky_zenith[1],
                sources.sky_zenith[2],
                cfg.coverage,
            ],
            sky_horizon_dens: [
                sources.sky_horizon[0],
                sources.sky_horizon[1],
                sources.sky_horizon[2],
                cfg.density,
            ],
            shell_wind: [
                cfg.altitude_bottom,
                cfg.altitude_top,
                wind_vel.x,
                wind_vel.y,
            ],
            temporal: [
                self.frame_index as f32,
                if history_valid { 1.0 } else { 0.0 },
                cfg.steps as f32,
                0.0,
            ],
            quarter_viewport: [qw, qh, 1.0 / qw.max(1.0), 1.0 / qh.max(1.0)],
            cloud_shadow_matrix: self
                .shadow_map
                .latest_binding()
                .map_or(Mat4::IDENTITY.to_cols_array_2d(), |b| b.matrix),
            cloud_shadow_params: self
                .shadow_map
                .latest_binding()
                .map_or([0.0; 4], |b| b.params),
        };
        crate::upload::write_buffer_maybe_belt(
            cx.queue,
            encoder,
            belt,
            &self.ubo,
            0,
            bytemuck::bytes_of(&uniforms),
        );

        let idx = self.history_idx;
        let (reproj_bg, comp_bg) = &bgs.pair[idx];
        fullscreen_pass(
            encoder,
            "relic-clouds-march",
            &targets.quarter.view,
            &pipes.march,
            &bgs.march,
            cx.timestamps("clouds"),
        );
        fullscreen_pass(
            encoder,
            "relic-clouds-reproject",
            &targets.history[idx].view,
            &pipes.reproject,
            reproj_bg,
            cx.timestamps("clouds"),
        );
        fullscreen_pass(
            encoder,
            "relic-clouds-composite",
            &targets.out.view,
            &pipes.composite,
            comp_bg,
            cx.timestamps("clouds"),
        );

        self.prev_camera = Some(*cx.camera);
        self.prev_view_proj = curr_vp;
        self.prev_config = Some(cfg);
        self.prev_sun_dir = Some(sources.sun_dir);
        self.history_valid = true;
        self.history_idx = 1 - idx;
        self.frame_index = self.frame_index.wrapping_add(1);
    }

    pub(super) fn release(&mut self) {
        self.shadow_map.release();
        self.targets = None;
        self.bind_groups = None;
        self.reset_history();
    }

    /// Forgets the clouds accumulated so far: the next frame starts them over.
    pub(super) fn reset_history(&mut self) {
        self.prev_camera = None;
        self.prev_config = None;
        self.prev_sun_dir = None;
        self.frame_index = 0;
        self.history_valid = false;
        self.history_idx = 0;
    }

    pub(super) fn has_attachments(&self) -> bool {
        self.targets.is_some()
    }

    pub(super) fn bytes(&self) -> u64 {
        self.shadow_map.bytes()
            + self.targets.as_ref().map_or(0, |t| {
                t.quarter.bytes() + t.history[0].bytes() + t.history[1].bytes() + t.out.bytes()
            })
    }

    fn build_pipelines(
        device: &wgpu::Device,
        msaa: bool,
        hdr_format: wgpu::TextureFormat,
        hook: Option<&ColorHookBinding>,
    ) -> CloudPipelines {
        let ubo = uniform_entry(0, wgpu::ShaderStages::FRAGMENT);
        let depth = depth_entry(1, msaa);
        let march_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-clouds-march-bgl"),
            entries: &ColorHookBinding::with_layout_entry(hook, &[ubo, depth]),
        });
        let reproject_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-clouds-reproject-bgl"),
            entries: &[
                ubo,
                sampled_texture_entry(1),
                sampled_texture_entry(2),
                sampler_entry(3),
            ],
        });
        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-clouds-composite-bgl"),
            entries: &[
                ubo,
                depth,
                sampled_texture_entry(2),
                sampled_texture_entry(3),
                sampler_entry(4),
                sampled_texture_entry(5),
            ],
        });

        let march_src = format!("{CLOUDS_COMMON_WGSL}\n{CLOUDS_MARCH_WGSL}");
        let reproj_src = format!("{CLOUDS_COMMON_WGSL}\n{CLOUDS_REPROJECT_WGSL}");
        let comp_src =
            format!("{CLOUDS_COMMON_WGSL}\n{CLOUD_SHADOW_SAMPLE_WGSL}\n{CLOUDS_COMPOSITE_WGSL}");
        let march_shader = hooked_fullscreen_shader(
            device,
            "relic-clouds-march",
            Some(msaa),
            &march_src,
            hook.map(|hook| hook.shader(0)),
        );
        let reproj_shader = fullscreen_shader(device, "relic-clouds-reproject", None, &reproj_src);
        let comp_shader =
            fullscreen_shader(device, "relic-clouds-composite", Some(msaa), &comp_src);

        CloudPipelines {
            msaa,
            hdr_format,
            march: fullscreen_pipeline(
                device,
                "relic-clouds-march",
                &march_bgl,
                &march_shader,
                "fs_clouds_march",
                wgpu::TextureFormat::Rgba16Float,
            ),
            march_bgl,
            reproject: fullscreen_pipeline(
                device,
                "relic-clouds-reproject",
                &reproject_bgl,
                &reproj_shader,
                "fs_clouds_reproject",
                wgpu::TextureFormat::Rgba16Float,
            ),
            reproject_bgl,
            composite: fullscreen_pipeline(
                device,
                "relic-clouds-composite",
                &composite_bgl,
                &comp_shader,
                "fs_clouds_composite",
                hdr_format,
            ),
            composite_bgl,
        }
    }
}

#[cfg(test)]
mod tests {
    use relic_core::{
        AtmosphereConfig, BoxGeometry, DirectionalLight, Mesh, PerspectiveCamera, Scene,
        StandardMaterial, VolumetricCloudConfig,
    };

    use crate::{
        EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig, Renderer, TargetFormats,
    };

    #[test]
    fn clouds_disabled_allocates_nothing_and_enabled_modifies_sky_only() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (128, 96);
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let mut renderer = Renderer::new(&gpu.device, formats);
        let mut composer = EffectComposer::new(&gpu.device, w, h, 1);
        composer.set_config(PostProcessConfig::default());
        let out_clear = OffscreenTarget::new(&gpu.device, w, h, formats);
        let out_clouds = OffscreenTarget::new(&gpu.device, w, h, formats);

        let mut scene = Scene::new()
            .with_atmosphere(AtmosphereConfig::golden_hour())
            .with_directional_light(
                DirectionalLight::new(glam::Vec3::new(0.45, 0.22, -0.86).normalize(), 2.8)
                    .with_color_hex(0xffd296),
            );
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(6.0, 1.0, 6.0),
                StandardMaterial::from_hex(0x3a3632),
            )
            .with_xyz(0.0, -2.0, -4.0),
        );
        let camera = PerspectiveCamera::new(0.75, w as f32 / h as f32, 0.1, 200.0).look_at(
            glam::Vec3::new(0.0, 1.0, 4.0),
            glam::Vec3::new(0.0, 3.0, -10.0),
        );

        // 1) Disabled: zero pipelines compiled and zero attachments allocated.
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &camera,
            &out_clear,
        );
        assert!(!composer.has_volumetric_cloud_attachments());
        assert!(!composer.has_lazy_stage_pipelines());

        // 2) Enabled: allocates targets and visibly paints clouds into sky pixels.
        scene.set_volumetric_clouds(Some(
            VolumetricCloudConfig::new()
                .with_coverage(0.68)
                .with_density(1.1),
        ));
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &camera,
            &out_clouds,
        );
        assert!(composer.has_volumetric_cloud_attachments());

        let clear_px = out_clear
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("readback clear");
        let cloud_px = out_clouds
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("readback clouds");
        let mut sky_diff = 0_u64;
        for (a, b) in clear_px
            .as_chunks::<4>()
            .0
            .iter()
            .zip(cloud_px.as_chunks::<4>().0.iter())
        {
            sky_diff += u64::from(a[0].abs_diff(b[0]))
                + u64::from(a[1].abs_diff(b[1]))
                + u64::from(a[2].abs_diff(b[2]));
        }
        assert!(
            sky_diff > 10_000,
            "enabled volumetric clouds must visibly alter sky pixels (diff={sky_diff})"
        );

        // 3) Re-disabling releases all cloud attachments.
        scene.set_volumetric_clouds(None);
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &camera,
            &out_clear,
        );
        assert!(!composer.has_volumetric_cloud_attachments());
    }

    #[test]
    fn clouds_temporal_1440p_gpu_timing() {
        let Ok(gpu) =
            GpuContext::headless_with(crate::GpuContextOptions::default().with_gpu_timings(true))
        else {
            return;
        };
        if !crate::supports_gpu_timings(&gpu.device) {
            return;
        }
        let (w, h) = (2560_u32, 1440_u32);
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let mut renderer = Renderer::new(&gpu.device, formats);
        renderer.set_gpu_timings(&gpu.queue, true);
        let mut composer = EffectComposer::new(&gpu.device, w, h, 1);
        composer.set_config(PostProcessConfig::default());
        let out = OffscreenTarget::new(&gpu.device, w, h, formats);

        let mut scene = Scene::new()
            .with_atmosphere(AtmosphereConfig::golden_hour())
            .with_directional_light(
                DirectionalLight::new(glam::Vec3::new(0.62, 0.22, -0.78).normalize(), 2.2)
                    .with_color_hex(0xffbe74),
            )
            .with_volumetric_clouds(VolumetricCloudConfig::new());
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(8.0, 1.0, 8.0),
                StandardMaterial::from_hex(0x6e665c),
            )
            .with_xyz(0.0, -2.5, -4.0),
        );
        let camera = PerspectiveCamera::new(0.72, w as f32 / h as f32, 0.1, 200.0).look_at(
            glam::Vec3::new(0.0, 1.5, 5.0),
            glam::Vec3::new(0.0, 3.0, -6.0),
        );

        // Warm up 20 frames so the 4x4 Bayer temporal checkerboard is in steady state.
        for i in 0..20 {
            scene.time = i as f32 / 60.0;
            renderer.render_with_composer(
                &mut composer,
                &gpu.device,
                &gpu.queue,
                &scene,
                &camera,
                &out,
            );
        }
        let mut samples = Vec::with_capacity(32);
        for i in 20..52 {
            scene.time = i as f32 / 60.0;
            renderer.render_with_composer(
                &mut composer,
                &gpu.device,
                &gpu.queue,
                &scene,
                &camera,
                &out,
            );
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll");
            if let Some(timings) = renderer.gpu_timings()
                && let Some((_, ms)) = timings.passes().iter().find(|(name, _)| *name == "clouds")
            {
                samples.push(*ms);
            }
        }
        if !samples.is_empty() {
            samples.sort_by(f64::total_cmp);
            let median = samples[samples.len() / 2];
            let p90 = samples[(samples.len() * 9) / 10];
            eprintln!(
                "[clouds 2560x1440 Metal] median={median:.3} ms, p90={p90:.3} ms (n={})",
                samples.len()
            );
        }
    }

    #[test]
    fn clouds_stationary_frames_converge_without_temporal_boiling() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (w, h) = (320, 180);
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let mut renderer = Renderer::new(&gpu.device, formats);
        let mut composer = EffectComposer::new(&gpu.device, w, h, 1);
        composer.set_config(PostProcessConfig::default());
        let out_a = OffscreenTarget::new(&gpu.device, w, h, formats);
        let out_b = OffscreenTarget::new(&gpu.device, w, h, formats);

        let scene = Scene::new()
            .with_atmosphere(AtmosphereConfig::golden_hour())
            .with_directional_light(
                DirectionalLight::new(glam::Vec3::new(0.62, 0.22, -0.78).normalize(), 2.2)
                    .with_color_hex(0xffbe74),
            )
            .with_volumetric_clouds(
                VolumetricCloudConfig::new()
                    .with_coverage(0.62)
                    .with_density(1.1)
                    .with_wind_speed(0.0),
            );
        let camera = PerspectiveCamera::new(0.72, w as f32 / h as f32, 0.1, 200.0).look_at(
            glam::Vec3::new(0.0, 1.5, 5.0),
            glam::Vec3::new(0.0, 3.0, -6.0),
        );

        for _ in 0..24 {
            renderer.render_with_composer(
                &mut composer,
                &gpu.device,
                &gpu.queue,
                &scene,
                &camera,
                &out_a,
            );
        }
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &camera,
            &out_a,
        );
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &camera,
            &out_b,
        );

        let px_a = out_a.read_rgba(&gpu.device, &gpu.queue).expect("read a");
        let px_b = out_b.read_rgba(&gpu.device, &gpu.queue).expect("read b");
        let mut total_abs = 0_u64;
        let mut max_abs = 0_u8;
        for (a, b) in px_a
            .as_chunks::<4>()
            .0
            .iter()
            .zip(px_b.as_chunks::<4>().0.iter())
        {
            for ch in 0..3 {
                let d = a[ch].abs_diff(b[ch]);
                total_abs += u64::from(d);
                max_abs = max_abs.max(d);
            }
        }
        let mean_abs = total_abs as f64 / (f64::from(w) * f64::from(h) * 3.0);
        assert!(
            mean_abs < 0.75 && max_abs <= 4,
            "stationary volumetric clouds must not boil across consecutive frames (mean_abs={mean_abs:.3}, max_abs={max_abs})"
        );
    }
}
