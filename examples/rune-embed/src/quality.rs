//! Render quality for the studio: the settings the quality pane edits, the presets that fill
//! them in, the device profile a preset is recommended from, and the governor that steps the
//! automatic choice down when frames stay slow.
//!
//! Everything here is plain data and pure functions; `main.rs` applies the settings to the
//! viewport pool and the scenes, and [`host_hints`] is the only part that reads the platform.

use relic_rune::prelude::*;

/// A named set of [`QualitySettings`], from cheapest to the studio's full look.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QualityPreset {
    Low,
    Balanced,
    High,
}

impl QualityPreset {
    pub(crate) const ALL: [Self; 3] = [Self::Low, Self::Balanced, Self::High];

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Low => "Low",
            Self::Balanced => "Balanced",
            Self::High => "High",
        }
    }

    /// Reads a preset name as `--quality` and the page's `?quality=` spell it.
    pub(crate) fn parse(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|preset| preset.label().eq_ignore_ascii_case(name.trim()))
    }

    /// The next cheaper preset, if there is one.
    pub(crate) const fn lower(self) -> Option<Self> {
        match self {
            Self::High => Some(Self::Balanced),
            Self::Balanced => Some(Self::Low),
            Self::Low => None,
        }
    }

    pub(crate) const fn settings(self) -> QualitySettings {
        match self {
            Self::Low => QualitySettings {
                render_scale: 0.5,
                msaa: false,
                postfx: true,
                bloom: false,
                ssao: false,
                fxaa: true,
                particle_cap: PARTICLE_CAPS[0],
            },
            Self::Balanced => QualitySettings {
                render_scale: 0.75,
                msaa: false,
                postfx: true,
                bloom: true,
                ssao: false,
                fxaa: true,
                particle_cap: PARTICLE_CAPS[1],
            },
            Self::High => QualitySettings {
                render_scale: 1.0,
                // Browser WebGPU viewports already run FXAA (and optional TAA) at high-DPI CSS
                // backing sizes, where 4× MSAA adds ~40% GPU frame time; the quality pane's MSAA
                // switch remains available when requested explicitly.
                msaa: !cfg!(target_arch = "wasm32"),
                postfx: true,
                bloom: true,
                ssao: true,
                fxaa: true,
                particle_cap: PARTICLE_CAPS[2],
            },
        }
    }
}

/// The render scales the pane offers, as fractions of the viewport's pixel size.
pub(crate) const RENDER_SCALES: [f32; 4] = [0.5, 0.67, 0.75, 1.0];

/// The GPU particle counts the pane offers for the Physics scene.
pub(crate) const PARTICLE_CAPS: [u32; 3] = [65_536, 262_144, 1_048_576];

/// What the quality pane switches. Post-processing switches mask the effects a scene asks
/// for: an effect draws when both the scene and these settings have it on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct QualitySettings {
    /// Fraction of the viewport's pixel size the 3D passes render at.
    pub(crate) render_scale: f32,
    /// 4× MSAA on the scene pass.
    pub(crate) msaa: bool,
    /// HDR post-processing as a whole (tone mapping included).
    pub(crate) postfx: bool,
    pub(crate) bloom: bool,
    pub(crate) ssao: bool,
    pub(crate) fxaa: bool,
    /// GPU compute particles in the Physics scene.
    pub(crate) particle_cap: u32,
}

impl QualitySettings {
    /// The preset these settings equal, or `None` once something was changed by hand.
    pub(crate) fn preset(&self) -> Option<QualityPreset> {
        QualityPreset::ALL
            .into_iter()
            .find(|preset| preset.settings() == *self)
    }

    pub(crate) const fn samples(&self) -> u32 {
        if self.msaa { 4 } else { 1 }
    }

    /// Sets `pool`'s render scale and sample count. Returns whether the sample count changed,
    /// which drops every slot and leaves pipelines built for the old count stale.
    pub(crate) fn apply_to(&self, pool: &mut ViewportPool) -> bool {
        pool.set_render_scale(self.render_scale);
        pool.set_samples(self.samples())
    }

    /// `scene`'s post-processing with the effects these settings switch off removed.
    pub(crate) fn mask_postfx(
        &self,
        scene: Option<PostProcessConfig>,
    ) -> Option<PostProcessConfig> {
        let mut cfg = scene.filter(|_| self.postfx)?;
        cfg.bloom.enabled &= self.bloom;
        cfg.ssao.enabled &= self.ssao;
        cfg.fxaa &= self.fxaa;
        Some(cfg)
    }
}

/// Temporal anti-aliasing as the quality pane sets it. Upscaling is a way of running TAA, so
/// it cannot be on while TAA is off.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum TemporalAa {
    /// Whatever the scene asks for.
    #[default]
    Off,
    /// TAA at the render scale, stretched to the viewport like any other frame.
    Native,
    /// TAA reconstructing the viewport's full size from the render scale.
    Upscaled,
}

impl TemporalAa {
    pub(crate) const fn taa(self) -> bool {
        !matches!(self, Self::Off)
    }

    pub(crate) const fn upscaling(self) -> bool {
        matches!(self, Self::Upscaled)
    }

    /// The pane's TAA switch: on at native resolution, or off, taking upscaling with it.
    #[must_use]
    pub(crate) const fn toggle_taa(self) -> Self {
        match self {
            Self::Off => Self::Native,
            Self::Native | Self::Upscaled => Self::Off,
        }
    }

    /// The pane's upscaling switch: on turns TAA on too, off leaves TAA on at native resolution.
    #[must_use]
    pub(crate) const fn toggle_upscaling(self) -> Self {
        match self {
            Self::Off | Self::Native => Self::Upscaled,
            Self::Upscaled => Self::Native,
        }
    }

    /// `cfg` anti-aliased as this asks: the scene's own TAA settings if it has TAA on, the
    /// defaults otherwise. FXAA and SMAA go off, since TAA already smooths the edges and either
    /// would only soften its image. `Off` leaves `cfg` alone.
    fn apply(self, cfg: PostProcessConfig) -> PostProcessConfig {
        if !self.taa() {
            return cfg;
        }
        let taa = if cfg.taa.enabled {
            cfg.taa
        } else {
            TaaConfig::new()
        };
        cfg.with_fxaa(false)
            .with_smaa(SmaaConfig::new().with_enabled(false))
            .with_taa(taa.with_upscaling(self.upscaling()))
    }
}

/// Finishing effects the quality pane adds on top of whatever a scene asks for: an effect
/// draws when the scene or the pane has it on. They are a look rather than a cost, so presets
/// and automatic tuning leave them alone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FilmLook {
    pub(crate) grain: bool,
    pub(crate) vignette: bool,
    /// Grain pattern in use. It steps while the scene moves and keeps its value at rest.
    seed: u32,
    /// Fraction of a grain step gathered from motion so far, in `0.0..1.0`.
    phase: f32,
}

impl FilmLook {
    /// Grain patterns per second of motion, the cadence of film.
    const GRAIN_FPS: f32 = 24.0;

    /// Both effects off.
    const fn off() -> Self {
        Self {
            grain: false,
            vignette: false,
            seed: 0,
            phase: 0.0,
        }
    }

    /// Moves the grain on by `dt` seconds of a scene that is already animating. A scene at
    /// rest leaves it alone, so grain never asks for a frame of its own.
    fn advance(&mut self, dt: f32, moving: bool) {
        if !moving || !dt.is_finite() {
            return;
        }
        self.phase += dt.clamp(0.0, 0.1) * Self::GRAIN_FPS;
        let steps = self.phase.floor();
        self.phase -= steps;
        self.seed = self.seed.wrapping_add(steps as u32);
    }

    /// `cfg` with the chosen effects on as well. Grain the pane switches on moves with this
    /// look's seed; grain only the scene asked for keeps the scene's.
    fn apply(self, mut cfg: PostProcessConfig) -> PostProcessConfig {
        if self.grain {
            cfg.film_grain.enabled = true;
            cfg.film_grain.seed = self.seed;
        }
        cfg.vignette.enabled |= self.vignette;
        cfg
    }
}

/// The kind of GPU the studio is drawing on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GpuClass {
    Discrete,
    /// Apple silicon: an integrated GPU by type, a discrete one by speed.
    Apple,
    Integrated,
    /// A CPU rasterizer (llvmpipe, SwiftShader, WARP, a browser's fallback adapter).
    Software,
    Unknown,
}

impl GpuClass {
    const fn label(self) -> &'static str {
        match self {
            Self::Discrete => "discrete GPU",
            Self::Apple => "Apple GPU",
            Self::Integrated => "integrated GPU",
            Self::Software => "software renderer",
            Self::Unknown => "GPU",
        }
    }
}

/// What the platform says about the device, beside what the GPU adapter reports: the browser
/// page fills this in (`web/index.html`), a native build knows only its target and core count.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct HostHints {
    /// A phone or tablet.
    pub(crate) mobile: bool,
    pub(crate) cores: Option<u32>,
    pub(crate) memory_gb: Option<f32>,
    /// GPU vendor and model as the browser names them (lowercase, often empty).
    pub(crate) gpu_vendor: String,
    pub(crate) gpu_model: String,
    /// The browser picked its fallback (CPU) adapter.
    pub(crate) software: bool,
}

/// Everything a preset is recommended from.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DeviceProfile {
    pub(crate) gpu: GpuClass,
    /// Adapter name for the pane; empty when nothing reports one.
    pub(crate) name: String,
    pub(crate) mobile: bool,
    pub(crate) cores: Option<u32>,
    pub(crate) memory_gb: Option<f32>,
}

impl DeviceProfile {
    /// Combines the adapter's own report (`device_type`, `adapter_name`) with `hints`. The
    /// adapter wins where it says something; a browser's adapter usually says nothing, and
    /// there the page's vendor string decides.
    pub(crate) fn classify(
        device_type: wgpu::DeviceType,
        adapter_name: &str,
        hints: &HostHints,
    ) -> Self {
        let name = if adapter_name.trim().is_empty() {
            format!("{} {}", hints.gpu_vendor, hints.gpu_model)
                .trim()
                .to_string()
        } else {
            adapter_name.trim().to_string()
        };
        let lower = name.to_ascii_lowercase();
        let has = |words: &[&str]| words.iter().any(|word| lower.contains(word));
        let gpu = if hints.software
            || device_type == wgpu::DeviceType::Cpu
            || has(&[
                "llvmpipe",
                "swiftshader",
                "softpipe",
                "software",
                "basic render",
            ]) {
            GpuClass::Software
        } else if has(&["apple"]) {
            GpuClass::Apple
        } else {
            match device_type {
                wgpu::DeviceType::DiscreteGpu => GpuClass::Discrete,
                wgpu::DeviceType::IntegratedGpu => GpuClass::Integrated,
                _ if has(&["nvidia", "geforce", "radeon rx", "amd"]) => GpuClass::Discrete,
                _ if has(&[
                    "intel", "qualcomm", "adreno", "arm", "mali", "powervr", "img",
                ]) =>
                {
                    GpuClass::Integrated
                }
                _ => GpuClass::Unknown,
            }
        };
        Self {
            gpu,
            name,
            mobile: hints.mobile,
            cores: hints.cores,
            memory_gb: hints.memory_gb,
        }
    }

    /// The preset this device should start on. It errs toward the cheaper one where the
    /// profile says little, because [`AutoTune`] only ever steps down.
    pub(crate) fn recommended(&self) -> QualityPreset {
        if self.gpu == GpuClass::Software {
            return QualityPreset::Low;
        }
        if self.mobile {
            let weak =
                self.cores.is_some_and(|c| c <= 4) || self.memory_gb.is_some_and(|m| m <= 4.0);
            return if weak {
                QualityPreset::Low
            } else {
                QualityPreset::Balanced
            };
        }
        match self.gpu {
            GpuClass::Discrete | GpuClass::Apple => QualityPreset::High,
            GpuClass::Unknown if self.cores.is_some_and(|c| c >= 8) => QualityPreset::High,
            _ => QualityPreset::Balanced,
        }
    }

    /// One line for the pane: `Apple M2 Pro · Apple GPU`, `Phone · integrated GPU`.
    pub(crate) fn summary(&self) -> String {
        let kind = if self.mobile { "Mobile" } else { "Desktop" };
        if self.name.is_empty() {
            format!("{kind} · {}", self.gpu.label())
        } else {
            format!("{} · {}", self.name, self.gpu.label())
        }
    }
}

/// Counts slow frames over a window and reports when most of the window was slow.
///
/// A frame is slow below about 27 FPS, so a display or a power-saving mode that caps at 30 FPS
/// does not count. Gaps longer than a quarter second (a hidden tab, a pipeline compiling) are
/// not frames at all and are skipped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AutoTune {
    seen: u16,
    slow: u16,
}

impl AutoTune {
    const WINDOW: u16 = 120;
    const SLOW_SHARE: u16 = 90;
    const SLOW_DT: f32 = 1.0 / 27.0;
    const GAP_DT: f32 = 0.25;

    pub(crate) fn reset(&mut self) {
        *self = Self::default();
    }

    /// Records a frame that took `dt` seconds. Returns `true` when a window just ended with
    /// most of its frames slow; the next window starts empty either way.
    pub(crate) fn observe(&mut self, dt: f32) -> bool {
        if !(dt > 0.0 && dt <= Self::GAP_DT) {
            return false;
        }
        self.seen += 1;
        self.slow += u16::from(dt > Self::SLOW_DT);
        if self.seen < Self::WINDOW {
            return false;
        }
        let struggling = self.slow >= Self::SLOW_SHARE;
        self.reset();
        struggling
    }
}

/// Who decides the settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QualityMode {
    /// The device's recommended preset, stepped down by [`AutoTune`] while frames stay slow.
    Auto,
    /// A preset the user picked, or settings they changed by hand.
    Manual,
}

/// The studio's quality state: the settings in force and how they were chosen.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Quality {
    mode: QualityMode,
    settings: QualitySettings,
    profile: Option<DeviceProfile>,
    tuner: AutoTune,
    /// Film grain and vignette, switched from the quality pane.
    pub(crate) look: FilmLook,
    /// TAA and temporal upscaling, switched from the quality pane. Presets and automatic
    /// tuning only move the render scale, so both stay as set across them.
    pub(crate) temporal: TemporalAa,
}

impl Default for Quality {
    /// The studio's full look, fixed: what headless renders and tests get.
    fn default() -> Self {
        Self::fixed(QualityPreset::High)
    }
}

impl Quality {
    /// `preset`, kept until the user changes it.
    pub(crate) const fn fixed(preset: QualityPreset) -> Self {
        Self {
            mode: QualityMode::Manual,
            settings: preset.settings(),
            profile: None,
            tuner: AutoTune { seen: 0, slow: 0 },
            look: FilmLook::off(),
            temporal: TemporalAa::Off,
        }
    }

    /// Automatic: the full look until [`Self::detect`] has a device to recommend from.
    pub(crate) fn auto() -> Self {
        Self {
            mode: QualityMode::Auto,
            ..Self::fixed(QualityPreset::High)
        }
    }

    pub(crate) const fn mode(&self) -> QualityMode {
        self.mode
    }

    pub(crate) const fn settings(&self) -> &QualitySettings {
        &self.settings
    }

    /// `scene`'s post-processing as it is drawn: the effects the settings switch off removed,
    /// TAA (and upscaling) and the film look added. `None` while post-processing is off, which
    /// drops both too.
    pub(crate) fn postfx(&self, scene: Option<PostProcessConfig>) -> Option<PostProcessConfig> {
        let cfg = self.settings.mask_postfx(scene)?;
        Some(self.look.apply(self.temporal.apply(cfg)))
    }

    pub(crate) const fn profile(&self) -> Option<&DeviceProfile> {
        self.profile.as_ref()
    }

    /// Whether [`Self::detect`] still has to run.
    pub(crate) const fn needs_profile(&self) -> bool {
        self.profile.is_none()
    }

    /// Records the device. In automatic mode this picks its recommended preset.
    pub(crate) fn detect(&mut self, profile: DeviceProfile) {
        if self.mode == QualityMode::Auto {
            self.settings = profile.recommended().settings();
        }
        self.profile = Some(profile);
        self.tuner.reset();
    }

    /// Hands the choice back to the device's recommendation.
    pub(crate) fn choose_auto(&mut self) {
        self.mode = QualityMode::Auto;
        if let Some(profile) = &self.profile {
            self.settings = profile.recommended().settings();
        }
        self.tuner.reset();
    }

    pub(crate) fn choose_preset(&mut self, preset: QualityPreset) {
        self.mode = QualityMode::Manual;
        self.settings = preset.settings();
    }

    /// Changes settings by hand, which ends automatic mode.
    pub(crate) fn edit(&mut self, change: impl FnOnce(&mut QualitySettings)) {
        self.mode = QualityMode::Manual;
        change(&mut self.settings);
    }

    /// Starts the slow-frame window over, for a change of scene.
    pub(crate) fn restart_tuning(&mut self) {
        self.tuner.reset();
    }

    /// Feeds a frame time to the governor and the film grain. In automatic mode, a window of
    /// mostly slow frames steps down to the next cheaper preset; returns whether the settings
    /// changed.
    ///
    /// `continuous` says the frame followed straight on from the one before, because the scene
    /// was moving. A frame drawn for a pointer move over a scene at rest comes whenever the
    /// pointer does, and its `dt` says nothing about the device.
    pub(crate) fn observe_frame(&mut self, dt: f32, continuous: bool) -> bool {
        self.look.advance(dt, continuous);
        if self.mode != QualityMode::Auto || !continuous || !self.tuner.observe(dt) {
            return false;
        }
        let Some(lower) = self.settings.preset().and_then(QualityPreset::lower) else {
            return false;
        };
        self.settings = lower.settings();
        true
    }

    /// `Auto · Balanced`, `High`, `Custom`.
    pub(crate) fn label(&self) -> String {
        let preset = self
            .settings
            .preset()
            .map_or("Custom", QualityPreset::label);
        match self.mode {
            QualityMode::Auto => format!("Auto · {preset}"),
            QualityMode::Manual => preset.to_string(),
        }
    }
}

/// What a native build knows about its host beside the adapter.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn host_hints() -> HostHints {
    HostHints {
        mobile: cfg!(any(target_os = "ios", target_os = "android")),
        cores: std::thread::available_parallelism()
            .ok()
            .and_then(|n| u32::try_from(n.get()).ok()),
        ..HostHints::default()
    }
}

/// The preset a native build was asked to start on outside its command line: none.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn host_preset() -> Option<QualityPreset> {
    None
}

/// A field of `globalThis.RELIC_STUDIO_DEVICE`, which the page fills in before it starts the
/// app (`web/index.html`).
#[cfg(target_arch = "wasm32")]
fn device_field(name: &str) -> Option<js_sys::wasm_bindgen::JsValue> {
    let device = js_sys::Reflect::get(&js_sys::global(), &"RELIC_STUDIO_DEVICE".into()).ok()?;
    if !device.is_object() {
        return None;
    }
    js_sys::Reflect::get(&device, &name.into()).ok()
}

/// What the browser page learned about the device.
#[cfg(target_arch = "wasm32")]
pub(crate) fn host_hints() -> HostHints {
    let number = |name: &str| {
        device_field(name)
            .and_then(|v| v.as_f64())
            .filter(|n| *n > 0.0)
    };
    let string = |name: &str| {
        device_field(name)
            .and_then(|v| v.as_string())
            .unwrap_or_default()
            .to_ascii_lowercase()
    };
    let flag = |name: &str| {
        device_field(name)
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
    };
    HostHints {
        mobile: flag("mobile"),
        cores: number("cores").map(|n| n as u32),
        memory_gb: number("memoryGb").map(|n| n as f32),
        gpu_vendor: string("vendor"),
        gpu_model: string("model"),
        software: flag("software"),
    }
}

/// The preset the page's address asked for (`?quality=low`).
#[cfg(target_arch = "wasm32")]
pub(crate) fn host_preset() -> Option<QualityPreset> {
    device_field("quality")
        .and_then(|v| v.as_string())
        .and_then(|name| QualityPreset::parse(&name))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(gpu: wgpu::DeviceType, name: &str, hints: HostHints) -> DeviceProfile {
        DeviceProfile::classify(gpu, name, &hints)
    }

    #[test]
    fn presets_round_trip_and_get_cheaper_toward_low() {
        for preset in QualityPreset::ALL {
            assert_eq!(preset.settings().preset(), Some(preset));
            assert_eq!(QualityPreset::parse(preset.label()), Some(preset));
        }
        assert_eq!(
            QualityPreset::parse(" balanced "),
            Some(QualityPreset::Balanced)
        );
        assert_eq!(QualityPreset::parse("ultra"), None);
        let [low, balanced, high] = QualityPreset::ALL.map(QualityPreset::settings);
        assert!(
            low.render_scale < balanced.render_scale && balanced.render_scale < high.render_scale
        );
        assert!(
            low.particle_cap < balanced.particle_cap && balanced.particle_cap < high.particle_cap
        );
        assert_eq!(high.msaa, !cfg!(target_arch = "wasm32"));
        assert!(!low.msaa);
        assert_eq!(QualityPreset::Low.lower(), None);
    }

    #[test]
    fn upscaling_needs_taa_so_the_switches_move_together() {
        use TemporalAa::{Native, Off, Upscaled};
        assert_eq!(Off.toggle_taa(), Native);
        assert_eq!(Native.toggle_taa(), Off);
        assert_eq!(
            Upscaled.toggle_taa(),
            Off,
            "TAA off takes upscaling with it"
        );
        assert_eq!(
            Off.toggle_upscaling(),
            Upscaled,
            "upscaling on turns TAA on"
        );
        assert_eq!(Native.toggle_upscaling(), Upscaled);
        assert_eq!(
            Upscaled.toggle_upscaling(),
            Native,
            "TAA stays on at native size"
        );
    }

    #[test]
    fn pane_taa_keeps_a_scenes_own_settings_and_drops_edge_filters() {
        let tuned = TaaConfig::new().with_samples(8).with_feedback(0.8);
        let scene = PostProcessConfig::new()
            .with_smaa(SmaaConfig::new())
            .with_taa(tuned);
        let drawn = |temporal, scene| {
            let mut quality = Quality::fixed(QualityPreset::Low);
            quality.temporal = temporal;
            quality.postfx(Some(scene)).expect("post-processing is on")
        };

        let upscaled = drawn(TemporalAa::Upscaled, scene);
        assert_eq!(upscaled.taa, tuned.with_upscaling(true));
        assert!(!upscaled.fxaa && !upscaled.smaa.enabled);
        let native = drawn(TemporalAa::Native, scene);
        assert_eq!(native.taa, tuned, "the scene's TAA, without upscaling");
        assert!(!native.fxaa && !native.smaa.enabled);
        let off = drawn(TemporalAa::Off, scene);
        assert_eq!(
            (off.taa, off.smaa, off.fxaa),
            (scene.taa, scene.smaa, scene.fxaa),
            "off leaves the scene's anti-aliasing alone"
        );

        let plain = drawn(TemporalAa::Native, PostProcessConfig::new());
        assert_eq!(
            plain.taa,
            TaaConfig::new(),
            "default TAA where the scene has none"
        );
    }

    #[test]
    fn settings_mask_scene_post_processing_without_adding_effects() {
        let scene = PostProcessConfig::new()
            .with_bloom(BloomConfig::default())
            .with_ssao(SsaoConfig::default())
            .with_fxaa(false);
        let high = QualityPreset::High.settings().mask_postfx(Some(scene));
        assert_eq!(high, Some(scene), "High leaves the scene's choice alone");
        assert!(
            high.is_some_and(|cfg| !cfg.fxaa),
            "an effect the scene has off stays off"
        );

        let low = QualityPreset::Low.settings().mask_postfx(Some(scene));
        assert!(low.is_some_and(|cfg| !cfg.bloom.enabled && !cfg.ssao.enabled));

        let mut off = QualityPreset::High.settings();
        off.postfx = false;
        assert_eq!(off.mask_postfx(Some(scene)), None);
        assert_eq!(QualityPreset::High.settings().mask_postfx(None), None);
    }

    #[test]
    fn device_class_comes_from_the_adapter_then_the_page() {
        use wgpu::DeviceType as T;
        let none = HostHints::default;
        assert_eq!(
            profile(T::DiscreteGpu, "NVIDIA GeForce RTX 4070", none()).gpu,
            GpuClass::Discrete
        );
        assert_eq!(
            profile(T::IntegratedGpu, "Apple M2 Pro", none()).gpu,
            GpuClass::Apple
        );
        assert_eq!(
            profile(T::IntegratedGpu, "Intel(R) UHD Graphics 620", none()).gpu,
            GpuClass::Integrated
        );
        assert_eq!(
            profile(T::Cpu, "llvmpipe (LLVM 17)", none()).gpu,
            GpuClass::Software
        );
        assert_eq!(profile(T::Other, "", none()).gpu, GpuClass::Unknown);

        let page = |vendor: &str, software| HostHints {
            gpu_vendor: vendor.into(),
            software,
            ..HostHints::default()
        };
        assert_eq!(
            profile(T::Other, "", page("nvidia", false)).gpu,
            GpuClass::Discrete
        );
        assert_eq!(
            profile(T::Other, "", page("qualcomm", false)).gpu,
            GpuClass::Integrated
        );
        assert_eq!(
            profile(T::Other, "", page("nvidia", true)).gpu,
            GpuClass::Software
        );
    }

    #[test]
    fn recommendation_follows_gpu_class_and_form_factor() {
        use wgpu::DeviceType as T;
        let hints = |mobile, cores, memory_gb| HostHints {
            mobile,
            cores,
            memory_gb,
            ..HostHints::default()
        };
        let pick = |gpu, name: &str, h| profile(gpu, name, h).recommended();
        assert_eq!(
            pick(T::DiscreteGpu, "", hints(false, None, None)),
            QualityPreset::High
        );
        assert_eq!(
            pick(T::IntegratedGpu, "Apple M1", hints(false, None, None)),
            QualityPreset::High
        );
        assert_eq!(
            pick(T::IntegratedGpu, "Intel UHD", hints(false, Some(8), None)),
            QualityPreset::Balanced
        );
        assert_eq!(
            pick(T::Other, "", hints(false, Some(12), None)),
            QualityPreset::High
        );
        assert_eq!(
            pick(T::Other, "", hints(false, Some(4), None)),
            QualityPreset::Balanced
        );
        assert_eq!(
            pick(T::Cpu, "", hints(false, Some(32), None)),
            QualityPreset::Low
        );
        // A phone never starts on High, however its GPU is named.
        assert_eq!(
            pick(T::IntegratedGpu, "Apple A17", hints(true, Some(6), None)),
            QualityPreset::Balanced
        );
        assert_eq!(
            pick(T::Other, "", hints(true, Some(8), Some(4.0))),
            QualityPreset::Low
        );
        assert_eq!(
            pick(T::Other, "", hints(true, Some(4), Some(8.0))),
            QualityPreset::Low
        );
    }

    #[test]
    fn governor_wants_a_window_of_mostly_slow_frames() {
        let mut tune = AutoTune::default();
        for _ in 0..AutoTune::WINDOW * 3 {
            assert!(!tune.observe(1.0 / 60.0), "fast frames never trip it");
        }
        for _ in 0..AutoTune::WINDOW * 3 {
            assert!(
                !tune.observe(1.0 / 30.0),
                "a 30 FPS cap is not a struggling device"
            );
        }
        for _ in 0..1000 {
            assert!(!tune.observe(2.0), "long gaps are not frames");
            assert!(!tune.observe(0.0));
        }
        let mut tune = AutoTune::default();
        let tripped: Vec<bool> = (0..AutoTune::WINDOW)
            .map(|_| tune.observe(1.0 / 15.0))
            .collect();
        assert_eq!(tripped.iter().filter(|t| **t).count(), 1);
        assert_eq!(
            tripped.last(),
            Some(&true),
            "it reports at the end of the window"
        );
        assert_eq!(tune, AutoTune::default(), "and starts the next one empty");
    }

    #[test]
    fn automatic_mode_follows_the_device_and_only_steps_down() {
        let desktop = profile(wgpu::DeviceType::DiscreteGpu, "GPU", HostHints::default());
        let mut q = Quality::auto();
        assert!(q.needs_profile());
        q.detect(desktop.clone());
        assert_eq!(q.label(), "Auto · High");
        q.look.vignette = true;

        let slow_window = |q: &mut Quality| {
            (0..AutoTune::WINDOW)
                .filter(|_| q.observe_frame(0.1, true))
                .count()
        };
        for _ in 0..AutoTune::WINDOW * 2 {
            assert!(
                !q.observe_frame(0.1, false),
                "frames of a scene at rest are not timed"
            );
        }
        assert_eq!(slow_window(&mut q), 1);
        assert_eq!(q.label(), "Auto · Balanced");
        assert_eq!(slow_window(&mut q), 1);
        assert_eq!(slow_window(&mut q), 0, "Low is the floor");
        assert_eq!(q.settings().preset(), Some(QualityPreset::Low));
        assert!(q.look.vignette, "stepping down keeps the film look");

        q.choose_preset(QualityPreset::High);
        assert_eq!(slow_window(&mut q), 0, "a picked preset is left alone");
        q.edit(|s| s.bloom = false);
        assert_eq!(
            (q.mode(), q.label().as_str()),
            (QualityMode::Manual, "Custom")
        );
        q.choose_auto();
        assert_eq!(
            q.label(),
            "Auto · High",
            "Auto returns to the recommendation"
        );

        let mut fixed = Quality::fixed(QualityPreset::Low);
        fixed.detect(desktop);
        assert_eq!(
            fixed.label(),
            "Low",
            "detection informs a fixed preset, it does not replace it"
        );
    }

    /// The grain seed `q` draws with, over a scene that asks for no grain of its own.
    fn grain_seed(q: &Quality) -> u32 {
        let cfg = q.postfx(Some(PostProcessConfig::new())).expect("postfx on");
        cfg.film_grain.seed
    }

    fn with_grain() -> Quality {
        let mut q = Quality::default();
        q.look.grain = true;
        q
    }

    #[test]
    fn grain_steps_at_film_cadence_whatever_the_frame_rate() {
        for fps in [60, 120] {
            let mut q = with_grain();
            for _ in 0..fps {
                q.observe_frame(1.0 / fps as f32, true);
            }
            let moved = grain_seed(&q);
            assert!(
                (23..=25).contains(&moved),
                "a second of motion at {fps} fps is 24 patterns, got {moved}"
            );
        }
    }

    #[test]
    fn grain_holds_still_while_the_scene_is_at_rest() {
        let mut q = with_grain();
        q.observe_frame(0.1, true);
        let moved = grain_seed(&q);
        for dt in [1.0 / 60.0, 5.0] {
            q.observe_frame(dt, false);
        }
        assert_eq!(grain_seed(&q), moved);

        q.choose_preset(QualityPreset::Low);
        assert_eq!(grain_seed(&q), moved, "a preset change keeps the pattern");
    }

    #[test]
    fn grain_ignores_broken_frame_times_and_bounds_a_stall() {
        let mut q = with_grain();
        for dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0, 0.0] {
            q.observe_frame(dt, true);
        }
        assert_eq!(grain_seed(&q), 0, "no usable time passed");

        // A half-minute stall counts as one long frame, not hundreds of patterns.
        q.observe_frame(30.0, true);
        assert!((1..=3).contains(&grain_seed(&q)));
    }

    #[test]
    fn the_film_look_adds_to_what_the_scene_asks_for() {
        let own_grain = PostProcessConfig::new()
            .with_film_grain(FilmGrainConfig::new().with_seed(7))
            .with_vignette(VignetteConfig::new());
        let mut q = Quality::default();
        q.observe_frame(0.1, true);

        // Pane off: the scene's own grain, seed and vignette stand.
        let scene_only = q.postfx(Some(own_grain)).expect("postfx on");
        assert_eq!(scene_only, own_grain);

        // Pane on over a plain scene: both effects come on, and nothing else changes.
        q.look.grain = true;
        q.look.vignette = true;
        assert_eq!(
            q.postfx(Some(own_grain))
                .expect("postfx on")
                .film_grain
                .seed,
            grain_seed(&q),
            "grain the pane switches on moves with the pane's seed, whatever the scene set"
        );
        let plain = PostProcessConfig::new();
        let added = q.postfx(Some(plain)).expect("postfx on");
        assert!(added.film_grain.enabled && added.vignette.enabled);
        assert_eq!(
            added
                .with_film_grain(plain.film_grain)
                .with_vignette(plain.vignette),
            plain
        );

        // The look goes with post-processing as a whole.
        q.edit(|s| s.postfx = false);
        assert_eq!(q.postfx(Some(plain)), None);
    }
}
