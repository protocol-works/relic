//! What `rune-embed` provides to feature scenes beyond rendering their `Scene`: a lettering
//! font, scene-owned cameras and viewport gestures, and a Gaussian splat pass drawn inside the
//! scene pass.

use std::path::Path;
use std::sync::OnceLock;

use relic_example_scenes::{
    AntiAliasing, ControlInput, ControlKind, Detail, FeatureBokeh, FeatureCinematic, FeatureDeck,
    FeatureDynamicBounce, FeatureFroxelFog, FeatureGpuDrivenBindless, FeatureId, FeatureLensFlare,
    FeatureRain, FeatureScene, FeatureSdfReflections, FeatureSsao, FeatureSsr, FeatureStereoMode,
    FeatureSubsurface, FeatureToneMapping, FeatureTsr, FeatureTsrPreset, FeatureVbgi, Gesture,
    HostSetup, LightShafts, SceneKind,
};
use relic_rune::prelude::*;

use super::quality::QualityPreset;
use super::{AppState, ORBIT_SENSITIVITY};

/// `config` with the light shafts a feature scene asks for switched on.
fn with_light_shafts(config: PostProcessConfig, shafts: Option<LightShafts>) -> PostProcessConfig {
    let Some(shafts) = shafts else {
        return config;
    };
    let mut ls = LightShaftConfig::new()
        .with_intensity(shafts.intensity)
        .with_density(shafts.density)
        .with_max_distance(shafts.max_distance)
        .with_anisotropy(shafts.anisotropy);
    if let Some((min, max)) = shafts.bounds {
        ls = ls.with_bounds(min, max);
    }
    config.with_light_shafts(ls)
}

/// `config` with the anti-aliasing mode a feature scene asks for, in place of the default FXAA.
fn with_anti_aliasing(config: PostProcessConfig, mode: Option<AntiAliasing>) -> PostProcessConfig {
    let Some(mode) = mode else {
        return config;
    };
    config
        .with_fxaa(mode == AntiAliasing::Fxaa)
        .with_smaa(SmaaConfig::new().with_enabled(mode == AntiAliasing::Smaa))
        .with_taa(TaaConfig::new().with_enabled(mode == AntiAliasing::Taa))
}

/// `config` with the Temporal Super-Resolution (`TSR`) preset and `RCAS` sharpness a feature scene
/// asks for.
fn with_tsr(config: PostProcessConfig, tsr: Option<FeatureTsr>) -> PostProcessConfig {
    let Some(tsr) = tsr else {
        return config;
    };
    let preset = match tsr.preset {
        FeatureTsrPreset::Native => TsrPreset::Native,
        FeatureTsrPreset::Quality => TsrPreset::Quality,
        FeatureTsrPreset::Balanced => TsrPreset::Balanced,
        FeatureTsrPreset::Performance => TsrPreset::Performance,
    };
    config.with_tsr(TsrConfig::from_preset(preset).with_sharpness(tsr.sharpness))
}

/// `config` with the tone mapping operator a feature scene asks for.
fn with_tone_mapping(
    config: PostProcessConfig,
    tone: Option<FeatureToneMapping>,
) -> PostProcessConfig {
    let Some(tone) = tone else {
        return config;
    };
    config.with_tone_mapping(match tone {
        FeatureToneMapping::Aces => ToneMapping::Aces,
        FeatureToneMapping::AgX => ToneMapping::AgX,
        FeatureToneMapping::PbrNeutral => ToneMapping::PbrNeutral,
        FeatureToneMapping::Reinhard => ToneMapping::Reinhard,
        FeatureToneMapping::None => ToneMapping::None,
    })
}

/// `config` with the Visibility-Bitmask SSGI settings a feature scene asks for.
fn with_vbgi(config: PostProcessConfig, vbgi: Option<FeatureVbgi>) -> PostProcessConfig {
    let Some(vbgi) = vbgi else {
        return config;
    };
    let ssao = config
        .ssao
        .with_enabled(true)
        .with_half_res(true)
        .with_vbgi(vbgi.enabled)
        .with_gi_intensity(vbgi.gi_intensity)
        .with_radius(vbgi.radius);
    config.with_ssao(ssao)
}

/// `config` with the SSAO, octahedral bent-normal, and Jiménez GTSO settings a feature scene asks
/// for.
fn with_ssao(config: PostProcessConfig, ssao_req: Option<FeatureSsao>) -> PostProcessConfig {
    let Some(req) = ssao_req else {
        return config;
    };
    let ssao = config
        .ssao
        .with_enabled(req.enabled)
        .with_half_res(true)
        .with_vbgi(false)
        .with_radius(req.radius)
        .with_intensity(req.intensity)
        .with_bent_normals(req.bent_normals)
        .with_specular_occlusion(req.specular_occlusion);
    config.with_ssao(ssao)
}

/// `config` with the froxel volumetric fog a feature scene asks for.
fn with_froxel_fog(config: PostProcessConfig, fog: Option<FeatureFroxelFog>) -> PostProcessConfig {
    let Some(fog) = fog else {
        return config;
    };
    config.with_froxel_fog(
        FroxelFogConfig::new()
            .with_density(fog.density)
            .with_anisotropy(fog.anisotropy)
            .with_max_distance(fog.max_distance)
            .with_scattering_color(fog.color),
    )
}

/// `config` with the opt-in cinematic post-processing a feature scene asks for.
fn with_cinematic(
    config: PostProcessConfig,
    cinematic: Option<FeatureCinematic>,
) -> PostProcessConfig {
    let Some(c) = cinematic else {
        return config;
    };
    config.with_cinematic(
        CinematicPostConfig::new()
            .with_chromatic_aberration(c.chromatic_aberration)
            .with_scanline_intensity(c.scanline_intensity)
            .with_scanline_density(c.scanline_density)
            .with_phosphor_grid(c.phosphor_grid)
            .with_crt_curvature(c.crt_curvature)
            .with_motion_blur(c.motion_blur),
    )
}

/// `config` with the screen-space anamorphic lens flare a feature scene asks for.
fn with_lens_flare(
    config: PostProcessConfig,
    flare: Option<FeatureLensFlare>,
) -> PostProcessConfig {
    let Some(flare) = flare else {
        return config;
    };
    config.with_lens_flare(
        LensFlareConfig::new()
            .with_enabled(flare.enabled)
            .with_intensity(flare.intensity)
            .with_threshold(flare.threshold)
            .with_ghost_count(flare.ghost_count)
            .with_ghost_dispersal(flare.ghost_dispersal)
            .with_halo_width(flare.halo_width)
            .with_anamorphic_stretch(flare.anamorphic_stretch)
            .with_chromatic_distortion(flare.chromatic_distortion),
    )
}

/// `config` with the separable screen-space subsurface scattering a feature scene asks for.
fn with_subsurface(config: PostProcessConfig, sss: Option<FeatureSubsurface>) -> PostProcessConfig {
    let Some(sss) = sss else {
        return config;
    };
    config.with_subsurface(
        SubsurfaceConfig::new()
            .with_enabled(sss.enabled)
            .with_strength(sss.strength)
            .with_radius(sss.radius)
            .with_falloff(sss.falloff)
            .with_depth_threshold(sss.depth_threshold),
    )
}

/// `config` with the single-pass HDR rain & wetness ripples a feature scene asks for.
fn with_rain(config: PostProcessConfig, rain: Option<FeatureRain>) -> PostProcessConfig {
    let Some(rain) = rain else {
        return config;
    };
    config.with_rain(
        RainConfig::new()
            .with_enabled(rain.enabled)
            .with_intensity(rain.intensity)
            .with_wind_slant(rain.wind_slant)
            .with_ripple_speed(rain.ripple_speed)
            .with_wetness(rain.wetness)
            .with_streak_opacity(rain.streak_opacity)
            .with_time(rain.time),
    )
}

/// Converts a feature scene's [`FeatureDynamicBounce`] request into a [`DynamicBounceConfig`].
pub(crate) fn dynamic_bounce_config(bounce: FeatureDynamicBounce) -> DynamicBounceConfig {
    DynamicBounceConfig::new()
        .with_enabled(bounce.enabled)
        .with_bounce_strength(bounce.bounce_strength)
        .with_bounce_range(bounce.bounce_range)
        .with_rays_per_light(bounce.rays_per_light)
        .with_normal_offset(bounce.normal_offset)
        .with_temporal_damping(bounce.temporal_damping)
}

/// `config` with the stochastic screen-space reflections a feature scene asks for.
fn with_ssr(config: PostProcessConfig, ssr: Option<FeatureSsr>) -> PostProcessConfig {
    let Some(ssr) = ssr else {
        return config;
    };
    config.with_ssr(
        SsrConfig::new()
            .with_enabled(ssr.intensity > 0.0)
            .with_intensity(ssr.intensity)
            .with_max_distance(ssr.max_distance)
            .with_max_roughness(ssr.max_roughness)
            .with_temporal(ssr.temporal),
    )
}

/// `config` with the physical thin-lens depth-of-field bokeh a feature scene asks for.
fn with_bokeh(config: PostProcessConfig, bokeh: Option<FeatureBokeh>) -> PostProcessConfig {
    let Some(b) = bokeh else {
        return config;
    };
    config.with_bokeh(
        BokehConfig::new()
            .with_enabled(b.max_blur > 0.0)
            .with_focus_distance(b.focus_distance)
            .with_focal_length(b.focal_length_mm)
            .with_aperture_fstop(b.aperture_fstop)
            .with_max_blur(b.max_blur),
    )
}

/// `config` with the World-Space SDF + Surface Radiance Cache reflections a feature scene asks for.
fn with_sdf_reflections(
    config: PostProcessConfig,
    sdf: Option<FeatureSdfReflections>,
) -> PostProcessConfig {
    let Some(sdf) = sdf else {
        return config;
    };
    config.with_sdf_reflections(
        SdfReflectionsConfig::new()
            .with_enabled(sdf.enabled && sdf.intensity > 0.0)
            .with_intensity(sdf.intensity)
            .with_max_distance(sdf.max_distance)
            .with_max_steps(sdf.max_steps)
            .with_roughness_cutoff(sdf.roughness_cutoff)
            .with_sky_fallback(sdf.sky_fallback),
    )
}

static FONT: OnceLock<Option<relic::core::Font>> = OnceLock::new();

/// Loads the lettering font once at startup: `path` if given, else [`default_font`].
pub(crate) fn install_font(path: Option<&Path>) {
    let font = match path {
        Some(path) => match relic::core::load_font_from_path(path) {
            Ok(font) => Some(font),
            Err(err) => {
                eprintln!("rune-embed: --font {}: {err}", path.display());
                None
            }
        },
        None => default_font(),
    };
    let _ = FONT.get_or_init(|| font);
}

/// The font used when `--font` names none: the first common system font found.
#[cfg(not(target_arch = "wasm32"))]
fn default_font() -> Option<relic::core::Font> {
    relic_example_scenes::find_system_font()
}

/// The font used in the browser, which has no font files to read: the page fetches one and
/// leaves its bytes in `globalThis.RELIC_STUDIO_FONT` (a `Uint8Array`) before it starts the app
/// (`web/index.html`). `None` when the page left nothing or the bytes are not a font.
#[cfg(target_arch = "wasm32")]
fn default_font() -> Option<relic::core::Font> {
    let value = js_sys::Reflect::get(&js_sys::global(), &"RELIC_STUDIO_FONT".into()).ok()?;
    if !value.is_object() {
        return None;
    }
    let bytes = js_sys::Uint8Array::new(&value).to_vec();
    relic::core::Font::from_bytes(bytes).ok()
}

/// The widest vertical field of view [`portrait_fit`] opens the lens to, in radians.
const MAX_PORTRAIT_FOV: f32 = 1.55;

/// The furthest [`portrait_fit`] backs the camera away, as a multiple of its distance.
const MAX_PORTRAIT_PULL: f32 = 1.15;

/// The narrowest window `scene`'s home camera shows whole: a scene laid out in a row needs
/// more width than one gathered around its centre.
const fn framed_aspect(scene: SceneKind) -> f32 {
    match scene {
        SceneKind::Sculpture | SceneKind::Materials | SceneKind::Feature(_) => 1.65,
        _ => 1.2,
    }
}

/// Fits `camera` to a window narrower than `framed` (width / height), so what a wide window
/// shows side to side a phone held upright shows too.
///
/// It widens the lens, up to [`MAX_PORTRAIT_FOV`], and backs away only for what is left, and
/// then by no more than [`MAX_PORTRAIT_PULL`]. Distance is the wrong tool here: the scenes fade
/// into distance fog, some to black, well inside the distance a phone would need.
pub(crate) fn portrait_fit(mut camera: Camera, aspect: f32, framed: f32) -> Camera {
    if !(aspect.is_finite() && aspect > 0.0 && aspect < framed) {
        return camera;
    }
    let mut left = framed / aspect;
    if let Projection::Perspective { fov_y_rad, .. } = &mut camera.projection {
        let before = (*fov_y_rad * 0.5).tan();
        let limit = (MAX_PORTRAIT_FOV * 0.5).tan().max(before);
        let after = (before * left).min(limit);
        *fov_y_rad = 2.0 * after.atan();
        left *= before / after;
    }
    let pull = left.min(MAX_PORTRAIT_PULL);
    camera.eye = camera.target + (camera.eye - camera.target) * pull;
    camera
}

static SETTINGS: OnceLock<Vec<String>> = OnceLock::new();

/// Refuses `--set` arguments that have no feature scene to reach: without `--scene`, or with an
/// engine scene, they would be dropped without a word.
pub(crate) fn settings_have_a_scene(
    settings: &[String],
    scene: Option<SceneKind>,
) -> Result<(), String> {
    if settings.is_empty() || matches!(scene, Some(SceneKind::Feature(_))) {
        return Ok(());
    }
    Err("--set needs --scene with a feature scene (for example --scene geometry)".into())
}

/// The `--set CONTROL=VALUE` arguments given on the command line, in order.
pub(crate) fn startup_settings() -> &'static [String] {
    SETTINGS.get().map_or(&[], Vec::as_slice)
}

/// Keeps the `--set CONTROL=VALUE` arguments for [`startup_settings`]. Ends the run if the
/// start `scene` gives them nothing to reach (see [`settings_have_a_scene`]).
pub(crate) fn install_settings(settings: Vec<String>, scene: Option<SceneKind>) {
    if let Err(error) = settings_have_a_scene(&settings, scene) {
        eprintln!("rune-embed: {error}");
        std::process::exit(2);
    }
    let _ = SETTINGS.get_or_init(|| settings);
}

/// Applies one `CONTROL=VALUE` setting to `scene`, as if the user had operated that control:
/// a number for a slider, `on` / `off` for a toggle, an option's label or index for a choice,
/// the text for a text field, and a file path for a file button (an open-file control reads it,
/// a save-file control writes it). An action takes no value.
fn apply_setting(scene: &mut dyn FeatureScene, setting: &str) -> Result<(), String> {
    let (name, value) = setting.split_once('=').unwrap_or((setting, ""));
    let control = scene
        .controls()
        .into_iter()
        .find(|control| control.id == name)
        .ok_or_else(|| format!("this scene has no control '{name}'"))?;
    match control.kind {
        ControlKind::Slider { min, max, .. } => {
            let number = value
                .parse::<f32>()
                .ok()
                .filter(|number| number.is_finite())
                .ok_or_else(|| format!("'{name}' takes a number from {min} to {max}"))?;
            scene.apply(name, ControlInput::Slider(number.clamp(min, max)));
        }
        ControlKind::Toggle { .. } => {
            let on = match value.to_ascii_lowercase().as_str() {
                "on" | "true" | "1" => true,
                "off" | "false" | "0" => false,
                _ => return Err(format!("'{name}' takes on or off")),
            };
            scene.apply(name, ControlInput::Toggle(on));
        }
        ControlKind::Choice { options, .. } => {
            let index = options
                .iter()
                .position(|option| option.eq_ignore_ascii_case(value))
                .or_else(|| value.parse().ok().filter(|index| *index < options.len()))
                .ok_or_else(|| format!("'{name}' takes one of: {}", options.join(", ")))?;
            scene.apply(name, ControlInput::Choice(index));
        }
        ControlKind::Action => scene.apply(name, ControlInput::Action),
        ControlKind::Text { .. } => scene.apply(name, ControlInput::Text(value)),
        ControlKind::OpenFile { .. } => {
            scene.apply(name, ControlInput::File(Path::new(value)));
            if scene.file_failed() {
                return Err(scene
                    .status()
                    .unwrap_or_else(|| format!("'{name}' could not use {value}")));
            }
        }
        ControlKind::SaveFile => {
            let export = scene
                .export(name)
                .ok_or_else(|| format!("'{name}' has nothing to save"))?;
            std::fs::write(value, export.bytes)
                .map_err(|error| format!("could not write {value}: {error}"))?;
        }
    }
    Ok(())
}

/// This host: a HUD around the viewport, the font from [`install_font`] if there is one, and a
/// splat pass unless `draws_splats` is `false`.
fn host_setup(draws_splats: bool) -> HostSetup<'static> {
    HostSetup {
        hud: true,
        draws_splats,
        font: FONT.get().and_then(Option::as_ref),
    }
}

/// Every feature scene, configured for this host.
pub(crate) fn feature_deck() -> FeatureDeck {
    FeatureDeck::for_host(&host_setup(true))
}

/// What a feature scene should size its own content for under `preset`.
const fn detail_for(preset: QualityPreset) -> Detail {
    match preset {
        QualityPreset::Low => Detail::Low,
        QualityPreset::Medium => Detail::Balanced,
        QualityPreset::High | QualityPreset::Ultra => Detail::High,
    }
}

impl AppState {
    /// Carries the quality settings into the scenes that own a budget of their own: the
    /// Physics scene's particles, and the content of feature scenes that scale with the
    /// preset. Settings changed by hand match no preset and leave the feature scenes alone.
    pub(crate) fn apply_quality_to_scenes(&mut self) {
        let settings = *self.quality.settings();
        self.tier4.set_compute_particle_count(settings.particle_cap);
        if let Some(preset) = settings.preset() {
            self.features.set_detail(detail_for(preset));
        }
        self.refresh_cpu_render_stats();
    }

    /// Applies the `--set` arguments to the feature scene the app starts on. A snapshot of a
    /// control state that was not reached would be a wrong image delivered as a success, so a
    /// setting that fails ends the run.
    pub(crate) fn apply_startup_settings(&mut self, id: FeatureId) {
        if let Err(error) = self.apply_settings(id, startup_settings()) {
            eprintln!("rune-embed: --set {error}");
            std::process::exit(2);
        }
    }

    /// Applies `settings` (`CONTROL=VALUE` each), in order, to feature scene `id`. Stops at the
    /// first one that fails and returns it with the reason.
    pub(crate) fn apply_settings(
        &mut self,
        id: FeatureId,
        settings: &[String],
    ) -> Result<(), String> {
        for setting in settings {
            apply_setting(self.features.get_mut(id), setting)
                .map_err(|error| format!("{setting}: {error}"))?;
        }
        Ok(())
    }

    /// `config` with the effects the active scene itself asks for.
    pub(crate) fn scene_postfx(&self, config: PostProcessConfig) -> PostProcessConfig {
        match self.scene {
            SceneKind::Feature(id) => {
                let scene = self.features.get(id);
                let config = with_light_shafts(config, scene.light_shafts());
                let config = with_anti_aliasing(config, scene.anti_aliasing());
                let config = with_tsr(config, scene.tsr());
                let config = with_tone_mapping(config, scene.tone_mapping());
                let config = with_vbgi(config, scene.vbgi());
                let config = with_ssao(config, scene.ssao());
                let config = with_froxel_fog(config, scene.froxel_fog());
                let config = with_cinematic(config, scene.cinematic());
                let config = with_lens_flare(config, scene.lens_flare());
                let config = with_subsurface(config, scene.subsurface());
                let config = with_rain(config, scene.rain());
                let config = with_bokeh(config, scene.bokeh());
                let config = if !scene.scene().outlined_nodes().is_empty() {
                    config.with_outline(OutlineConfig::gold(2.4))
                } else {
                    config
                };
                let config = with_ssr(config, scene.ssr());
                with_sdf_reflections(config, scene.sdf_reflections())
            }
            _ => config,
        }
    }

    /// Real-time 1-bounce flashlight / spotlight GI config requested by the active feature scene.
    pub(crate) fn scene_dynamic_bounce(&self) -> Option<DynamicBounceConfig> {
        match self.scene {
            SceneKind::Feature(id) => self
                .features
                .get(id)
                .dynamic_bounce()
                .map(dynamic_bounce_config),
            _ => None,
        }
    }

    /// Unified GPU-driven bindless Hi-Z + frustum + LOD config requested by the active feature scene.
    pub(crate) fn scene_gpu_driven_bindless(&self) -> Option<FeatureGpuDrivenBindless> {
        match self.scene {
            SceneKind::Feature(id) => self.features.get(id).gpu_driven_bindless(),
            _ => None,
        }
    }

    /// The active camera: the feature scene's own if it has one, else the orbit camera, pulled
    /// back in a tall window so the scene still fits its width.
    pub(crate) fn camera(&self, aspect: f32) -> Camera {
        if let SceneKind::Feature(id) = self.scene
            && let Some(camera) = self.features.get(id).camera(aspect)
        {
            return camera;
        }
        portrait_fit(self.rig.camera(aspect), aspect, framed_aspect(self.scene))
    }

    /// Stereoscopic XR views and composite mode requested by the active feature scene, if any.
    pub(crate) fn stereo_view(&self, aspect: f32) -> Option<(XrStereoViews, StereoDisplayMode)> {
        let SceneKind::Feature(id) = self.scene else {
            return None;
        };
        let stereo = self.features.get(id).stereo(aspect)?;
        let mode = match stereo.mode {
            FeatureStereoMode::SideBySide => StereoDisplayMode::SideBySide,
            FeatureStereoMode::RedCyanAnaglyph => StereoDisplayMode::RedCyanAnaglyph,
            FeatureStereoMode::LeftEye => StereoDisplayMode::LeftEye,
            FeatureStereoMode::RightEye => StereoDisplayMode::RightEye,
        };
        Some((stereo.views, mode))
    }

    /// Casts a world-space pointer ray for the active feature scene, accounting for Side-by-Side
    /// stereo viewports by shooting through the left or right eye's off-axis frustum.
    pub(crate) fn feature_screen_ray(
        &self,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
    ) -> relic::core::Ray {
        let aspect = (width / height.max(1.0)).max(1.0e-4);
        if let Some((views, StereoDisplayMode::SideBySide)) = self.stereo_view(aspect) {
            let half_w = (width * 0.5).max(1.0);
            if x < half_w {
                return views.left_camera().screen_ray(x, y, half_w, height);
            }
            return views
                .right_camera()
                .screen_ray(x - half_w, y, half_w, height);
        }
        self.camera(aspect).screen_ray(x, y, width, height)
    }

    /// Tells the active feature scene that the pointer is at `(x, y)` in a `width × height`
    /// viewport.
    pub(crate) fn feature_hover_at(&mut self, x: f32, y: f32, width: f32, height: f32) {
        let ray = self.feature_screen_ray(x, y, width, height);
        self.clear_hover();
        if let SceneKind::Feature(id) = self.scene {
            self.features.get_mut(id).hover(Some(&ray));
        }
    }

    /// Offers a click at `(x, y)` in a `width × height` viewport to the active feature scene.
    /// Returns `1` if it was used.
    pub(crate) fn feature_click_at(&mut self, x: f32, y: f32, width: f32, height: f32) -> usize {
        let ray = self.feature_screen_ray(x, y, width, height);
        match self.scene {
            SceneKind::Feature(id) => usize::from(self.features.get_mut(id).click(&ray)),
            _ => 0,
        }
    }

    /// Offers navigation / interaction keys (`WASD`, arrows, `Space`) to the active feature scene
    /// when no text field is focused. Returns `true` if the scene consumed the key.
    pub(crate) fn feature_key(&mut self, ev: &KeyEvent, typing: bool) -> bool {
        if typing {
            return false;
        }
        let SceneKind::Feature(id) = self.scene else {
            return false;
        };
        let key_name = match &ev.key {
            Key::Text(k) if k.eq_ignore_ascii_case("w") => "w",
            Key::Text(k) if k.eq_ignore_ascii_case("a") => "a",
            Key::Text(k) if k.eq_ignore_ascii_case("s") => "s",
            Key::Text(k) if k.eq_ignore_ascii_case("d") => "d",
            Key::Text(k) if k == " " => " ",
            Key::Up => "ArrowUp",
            Key::Down => "ArrowDown",
            Key::Left => "ArrowLeft",
            Key::Right => "ArrowRight",
            _ => return false,
        };
        self.features.get_mut(id).key(key_name)
    }

    /// Offers `gesture` to the active feature scene. Returns whether it was consumed.
    pub(crate) fn feature_gesture(&mut self, gesture: Gesture) -> bool {
        match self.scene {
            SceneKind::Feature(id) => self.features.get_mut(id).gesture(gesture),
            _ => false,
        }
    }

    pub(crate) fn orbit_drag(&mut self, dx: f32, dy: f32) {
        if self.tier3.is_dragging_gizmo() || self.feature_gesture(Gesture::Orbit { dx, dy }) {
            return;
        }
        self.rig
            .orbit_by(-dx * ORBIT_SENSITIVITY, dy * ORBIT_SENSITIVITY);
    }

    pub(crate) fn pan_drag(&mut self, dx: f32, dy: f32, _viewport_w: f32, viewport_h: f32) {
        let gesture = Gesture::Pan {
            dx,
            dy,
            viewport_height: viewport_h,
        };
        if !self.feature_gesture(gesture) {
            self.rig.pan_pixels(dx, dy, viewport_h);
        }
    }

    pub(crate) fn zoom_wheel(&mut self, factor: f32) {
        if !self.feature_gesture(Gesture::Zoom { factor }) {
            self.rig.zoom_by(factor);
        }
    }

    /// Turns the view by `radians` for the turntable, through whichever camera is active.
    pub(crate) fn turntable(&mut self, radians: f32) {
        self.orbit_drag(-radians / ORBIT_SENSITIVITY, 0.0);
    }
}

/// GPU side of [`FeatureScene::splats`]: one
/// [`SplatPass`] per scene-pass format and the uploaded cloud of the scene last shown.
#[derive(Default)]
pub(crate) struct FeatureSplats {
    pass: Option<(TargetFormats, SplatPass)>,
    /// The uploaded cloud, with the scene and revision it came from.
    mesh: Option<(FeatureId, u64, SplatMesh)>,
    /// Whether [`Self::prepare`] sorted `mesh` for the frame being drawn.
    ready: bool,
}

impl FeatureSplats {
    pub(crate) fn reset(&mut self) {
        *self = Self::default();
    }

    /// Marks this frame as having no splats to draw.
    pub(crate) fn skip(&mut self) {
        self.ready = false;
    }

    /// Uploads the active feature scene's splat layer if it is new, then depth-sorts it for
    /// `camera`. A scene whose cloud cannot be uploaded is told to fall back to what the plain
    /// renderer can show.
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        formats: TargetFormats,
        state: &mut AppState,
        camera: &Camera,
        viewport: [f32; 2],
    ) {
        self.ready = false;
        let SceneKind::Feature(id) = state.scene else {
            return;
        };
        let Some(layer) = state.features.get(id).splats() else {
            return;
        };
        if self
            .pass
            .as_ref()
            .is_none_or(|(built, _)| *built != formats)
        {
            self.pass = Some((formats, SplatPass::new(device, formats)));
            self.mesh = None;
        }
        let Some((_, pass)) = &mut self.pass else {
            return;
        };
        let (transform, revision) = (layer.transform, layer.revision);
        let current = self
            .mesh
            .as_ref()
            .is_some_and(|(scene, uploaded, _)| *scene == id && *uploaded == revision);
        if !current {
            match pass.upload(device, queue, layer.cloud) {
                Ok(mesh) => self.mesh = Some((id, revision, mesh)),
                Err(err) => {
                    eprintln!("rune-embed: splat pass unavailable ({err}); showing points");
                    self.mesh = None;
                    state.features.get_mut(id).configure(&host_setup(false));
                    return;
                }
            }
        }
        if let Some((_, _, mesh)) = &mut self.mesh {
            mesh.set_transform(transform);
            pass.prepare(queue, encoder, mesh, camera, viewport);
            self.ready = true;
        }
    }

    /// Draws the sorted splats into the open scene pass, if [`Self::prepare`] readied any.
    pub(crate) fn draw_into(&self, renderer: &mut Renderer, pass: &mut wgpu::RenderPass<'_>) {
        if !self.ready {
            return;
        }
        if let (Some((_, splats)), Some((_, _, mesh))) = (&self.pass, &self.mesh) {
            splats.draw(pass, mesh);
            renderer.add_external_stats(1, mesh.len() as u64 * 2, 0);
        }
    }
}

/// Host-side [`DynamicBounceSolver`] runner for feature scenes requesting
/// [`FeatureScene::dynamic_bounce`] that have not already injected bounce lights onto their own
/// [`Scene`].
#[derive(Default)]
pub(crate) struct FeatureDynamicBounceHost {
    solver: DynamicBounceSolver,
    last_scene: Option<SceneKind>,
}

impl FeatureDynamicBounceHost {
    pub(crate) fn sync(&mut self, state: &AppState, renderer: &mut Renderer, dt: f32) {
        if self.last_scene != Some(state.scene) {
            self.last_scene = Some(state.scene);
            self.solver.reset();
        }
        let Some(cfg) = state.scene_dynamic_bounce() else {
            renderer.clear_dynamic_bounce_lights();
            return;
        };
        let active_scene = state.active_scene();
        if !active_scene.dynamic_bounce_lights().is_empty() {
            // Scene already stepped its own `DynamicBounceSolver` onto `Scene`; avoid double VPLs.
            renderer.clear_dynamic_bounce_lights();
            return;
        }
        self.solver.set_config(cfg);
        let _ = renderer.step_dynamic_bounce(&mut self.solver, active_scene, dt);
    }
}

/// Applies the active feature scene's [`FeatureGpuDrivenBindless`] request onto `renderer` (or
/// restores defaults when viewing any other scene).
pub(crate) fn sync_gpu_driven_bindless(state: &AppState, renderer: &mut Renderer) {
    match state.scene_gpu_driven_bindless() {
        Some(req) => {
            renderer.set_gpu_driven_bindless_config(
                GpuDrivenBindlessConfig::new()
                    .with_frustum_cull(req.frustum_cull)
                    .with_hiz_occlusion(req.hiz_occlusion)
                    .with_lod_distances(req.lod_distances)
                    .with_freeze_cull_camera(req.freeze_cull_camera),
            );
            renderer.set_bindless_frozen_cull_camera(req.frozen_camera);
        }
        None => {
            if renderer.gpu_driven_bindless_config() != GpuDrivenBindlessConfig::default() {
                renderer.set_gpu_driven_bindless_config(GpuDrivenBindlessConfig::default());
            }
            if renderer.bindless_frozen_cull_camera().is_some() {
                renderer.set_bindless_frozen_cull_camera(None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use relic_example_scenes::FeatureId;
    use rune::{Env, Mods, Runtime};

    use super::*;
    use crate::feature_panel::control_key;
    use crate::hud::HudPanel;
    use crate::scene_menu::menu_key;
    use crate::{on_key, view};

    fn pick_scene(rt: &mut Runtime<AppState>, scene: SceneKind) {
        if rt.state.panel != HudPanel::Scenes {
            click(rt, "btn-scenes");
        }
        click(rt, crate::scene_menu::scene_category(scene).filter_key());
        click(rt, &menu_key(scene));
    }

    fn open(name: &str) -> (Runtime<AppState>, FeatureId) {
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(AppState::default(), view, (1408.0, 768.0), env);
        rt.on_key = Some(on_key);
        rt.frame(0.0);
        let id = FeatureId::parse(name).unwrap_or_else(|| panic!("{name} is not registered"));
        pick_scene(&mut rt, SceneKind::Feature(id));
        settle(&mut rt);
        (rt, id)
    }

    fn click(rt: &mut Runtime<AppState>, key: &str) {
        let (x, y) = rt
            .find(key)
            .unwrap_or_else(|| panic!("missing UI element {key}"));
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(1.0 / 60.0);
    }

    fn settle(rt: &mut Runtime<AppState>) {
        for _ in 0..1200 {
            rt.state.step(1.0 / 60.0);
        }
    }

    #[test]
    fn a_scene_owned_rig_takes_the_viewport_gestures_and_reset_returns_it_home() {
        let (mut rt, id) = open("camera-rigs");
        let home = rt.state.camera(1.6).view_matrix();
        let orbit_yaw = rt.state.rig.yaw.target;

        // Option 3 of the rig choice is Fly.
        click(&mut rt, &format!("{}-3", control_key(id, "rig")));
        assert!(rt.state.camera(1.6).view_matrix().abs_diff_eq(home, 1e-3));

        rt.state.orbit_drag(120.0, 0.0);
        rt.state.zoom_wheel(0.8);
        assert!(rt.state.is_moving(), "the rig keeps the viewport animating");
        settle(&mut rt);
        assert!(!rt.state.is_moving(), "and lets it rest once settled");
        assert!(
            !rt.state.camera(1.6).view_matrix().abs_diff_eq(home, 1e-3),
            "the gestures moved the fly rig"
        );
        assert_eq!(
            rt.state.rig.yaw.target.to_bits(),
            orbit_yaw.to_bits(),
            "the orbit camera stayed out of it"
        );

        rt.key(KeyEvent {
            key: Key::Text("0".into()),
            mods: Mods::default(),
        });
        rt.frame(1.0 / 60.0);
        settle(&mut rt);
        assert!(rt.state.camera(1.6).view_matrix().abs_diff_eq(home, 1e-3));
    }

    #[test]
    fn orbit_gestures_fall_through_to_the_host_camera() {
        let (mut rt, _) = open("camera-rigs");
        let yaw = rt.state.rig.yaw.target;
        rt.state.orbit_drag(100.0, 0.0);
        assert!((rt.state.rig.yaw.target - (yaw - 100.0 * ORBIT_SENSITIVITY)).abs() < 1e-5);

        // Scenes without a camera of their own never see the gesture.
        let (mut rt, _) = open("geometry");
        let distance = rt.state.rig.distance.target;
        rt.state.zoom_wheel(0.5);
        assert!(rt.state.rig.distance.target < distance);
    }

    #[test]
    fn the_turntable_turns_whichever_camera_is_active() {
        let (mut rt, id) = open("camera-rigs");
        click(&mut rt, &format!("{}-1", control_key(id, "rig")));
        let before = rt.state.camera(1.6).view_matrix();
        rt.state.auto_orbit = true;
        for _ in 0..60 {
            rt.state.step(1.0 / 60.0);
        }
        assert!(!rt.state.camera(1.6).view_matrix().abs_diff_eq(before, 1e-3));
    }

    #[test]
    fn this_host_is_offered_the_splat_layer_until_points_are_chosen() {
        let (mut rt, id) = open("splats");
        let layer = rt.state.features.get(id).splats().expect("a splat layer");
        assert!(!layer.cloud.is_empty());

        click(&mut rt, &format!("{}-1", control_key(id, "mode")));
        assert!(rt.state.features.get(id).splats().is_none());
    }

    #[test]
    fn command_line_settings_operate_controls_of_every_kind_and_reject_bad_values() {
        let mut deck = feature_deck();
        let value = |deck: &FeatureDeck, id: FeatureId, name: &str| {
            deck.get(id)
                .controls()
                .into_iter()
                .find(|control| control.id == name)
                .map(|control| control.kind)
        };

        let id = FeatureId::parse("geometry").expect("geometry");
        let scene = deck.get_mut(id);
        for setting in ["wireframe=on", "depth=0.5", "bevel=chamfer", "detail=2"] {
            apply_setting(scene, setting).unwrap_or_else(|e| panic!("{setting}: {e}"));
        }
        assert_eq!(
            value(&deck, id, "wireframe"),
            Some(ControlKind::Toggle { on: true })
        );
        assert!(matches!(
            value(&deck, id, "depth"),
            Some(ControlKind::Slider { value, .. }) if (value - 0.5).abs() < 1e-6
        ));
        assert!(matches!(
            value(&deck, id, "bevel"),
            Some(ControlKind::Choice { selected: 1, .. })
        ));
        assert!(matches!(
            value(&deck, id, "detail"),
            Some(ControlKind::Choice { selected: 2, .. })
        ));
        let before = deck.get(id).controls();
        let scene = deck.get_mut(id);
        for setting in [
            "nope=1",
            "depth=deep",
            "wireframe=maybe",
            "bevel=9",
            "bevel",
        ] {
            assert!(apply_setting(scene, setting).is_err(), "{setting}");
        }
        assert_eq!(deck.get(id).controls(), before);

        let id = FeatureId::parse("text").expect("text");
        apply_setting(deck.get_mut(id), "text=a=b").expect("text");
        assert!(matches!(
            value(&deck, id, "text"),
            Some(ControlKind::Text { value, .. }) if value == "a=b"
        ));

        // A save-file control writes its export; an open-file control reads it back.
        let id = FeatureId::parse("gltf-export").expect("gltf-export");
        let file = std::env::temp_dir().join(format!("relic-set-{}.glb", std::process::id()));
        let path = file.display();
        apply_setting(deck.get_mut(id), &format!("export={path}")).expect("export");
        apply_setting(deck.get_mut(id), &format!("import={path}")).expect("import");
        let status = deck.get(id).status();
        #[expect(
            clippy::let_underscore_must_use,
            reason = "best-effort cleanup of temp test file"
        )]
        let _ = std::fs::remove_file(&file);
        assert!(status.is_some_and(|status| status.starts_with("Showing ")));
    }

    #[test]
    fn startup_settings_reach_the_scene_in_order_and_the_first_bad_one_is_reported() {
        let (mut rt, id) = open("geometry");
        let settings = |list: &[&str]| list.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        let toggle = |rt: &Runtime<AppState>, name: &str| {
            rt.state
                .features
                .get(id)
                .controls()
                .into_iter()
                .find(|control| control.id == name)
                .map(|control| control.kind)
        };

        rt.state
            .apply_settings(
                id,
                &settings(&["wireframe=on", "spin=off", "wireframe=off"]),
            )
            .expect("valid settings");
        assert_eq!(
            toggle(&rt, "wireframe"),
            Some(ControlKind::Toggle { on: false })
        );
        assert_eq!(toggle(&rt, "spin"), Some(ControlKind::Toggle { on: false }));
        for (word, on) in [("true", true), ("0", false), ("ON", true), ("false", false)] {
            rt.state
                .apply_settings(id, &settings(&[&format!("spin={word}")]))
                .expect(word);
            assert_eq!(
                toggle(&rt, "spin"),
                Some(ControlKind::Toggle { on }),
                "{word}"
            );
        }

        let error = rt
            .state
            .apply_settings(id, &settings(&["spin=on", "depth=nan", "wireframe=on"]))
            .expect_err("a number that is not one");
        assert!(error.starts_with("depth=nan: "), "{error}");
        assert_eq!(toggle(&rt, "spin"), Some(ControlKind::Toggle { on: true }));
        assert_eq!(
            toggle(&rt, "wireframe"),
            Some(ControlKind::Toggle { on: false }),
            "nothing after the failure is applied"
        );
        for bad in ["depth=inf", "nope=1", "spin=maybe"] {
            assert!(
                rt.state.apply_settings(id, &settings(&[bad])).is_err(),
                "{bad}"
            );
        }

        // An export that cannot be written is a failure too.
        let (mut rt, id) = open("gltf-export");
        let missing = std::env::temp_dir()
            .join(format!("relic-no-such-dir-{}", std::process::id()))
            .join("out.glb");
        let error = rt
            .state
            .apply_settings(id, &settings(&[&format!("export={}", missing.display())]))
            .expect_err("the folder does not exist");
        assert!(error.contains("could not write"), "{error}");

        // A file the scene cannot show is a failure with the scene's own reason, not a
        // snapshot of the scene it fell back to.
        let error = rt
            .state
            .apply_settings(id, &settings(&[&format!("import={}", missing.display())]))
            .expect_err("there is no such file");
        assert!(error.contains("Could not read out.glb"), "{error}");
    }

    #[test]
    fn a_scene_owned_rig_gets_each_gesture_and_the_host_camera_gets_none_of_them() {
        let (mut rt, id) = open("camera-rigs");
        // Option 1 is Map.
        click(&mut rt, &format!("{}-1", control_key(id, "rig")));
        let host = |rt: &Runtime<AppState>| {
            (
                rt.state.rig.yaw.target.to_bits(),
                rt.state.rig.distance.target.to_bits(),
                rt.state.rig.focus.target,
            )
        };
        let host_before = host(&rt);
        type Drag = fn(&mut AppState);
        let drags: [(&str, Drag); 3] = [
            ("orbit", |s| s.orbit_drag(90.0, 20.0)),
            ("pan", |s| s.pan_drag(60.0, 0.0, 1408.0, 768.0)),
            ("zoom", |s| s.zoom_wheel(0.7)),
        ];
        for (name, drag) in drags {
            let before = rt.state.camera(1.6).view_matrix();
            drag(&mut rt.state);
            settle(&mut rt);
            assert!(
                !rt.state.camera(1.6).view_matrix().abs_diff_eq(before, 1e-3),
                "the rig never saw the {name}"
            );
            assert_eq!(
                host(&rt),
                host_before,
                "the {name} also moved the orbit camera"
            );
        }
    }

    #[test]
    fn dynamic_bounce_scene_exposes_live_vpl_config_and_toggles_cleanly() {
        let (mut rt, id) = open("dynamic-bounce");
        let cfg = rt
            .state
            .scene_dynamic_bounce()
            .expect("dynamic-bounce config");
        assert!(cfg.enabled);
        assert_eq!(rt.state.active_scene().dynamic_bounce_lights().len(), 1);

        click(&mut rt, &control_key(id, "bounce-enabled"));
        let disabled = rt
            .state
            .scene_dynamic_bounce()
            .expect("dynamic-bounce config");
        assert!(!disabled.enabled);
        assert!(rt.state.active_scene().dynamic_bounce_lights().is_empty());
    }
}
