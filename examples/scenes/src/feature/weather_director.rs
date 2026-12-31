//! Feature scene `weather-director`: *Unified Dynamic Time-of-Day & Weather Director* — a scenic
//! alpine sanctuary courtyard with vaulted limestone colonnades, a hero bronze armillary guardian
//! statue, evergreen pine trees, cobblestone plaza, and reflective flagstones driven by a single
//! deterministic [`WorldEnvironmentDirector`].

mod courtyard;

use relic_core::glam::Vec3;
use relic_core::math::smoothstep;
use relic_core::{Scene, WeatherPreset, WeatherState, WorldEnvironmentDirector};

use self::courtyard::{CourtyardHandles, build_alpine_courtyard};
use super::{
    Control, ControlInput, FeatureInfo, FeatureRain, FeatureScene, FeatureSsr, FeatureToneMapping,
    Readout,
};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x161c28;
const CYCLE_HOURS_PER_SEC: f32 = 0.85;

const PRESET_OPTIONS: &[&str] = &[
    "Dawn Mist",
    "Golden Hour",
    "Clear Noon",
    "Monsoon Storm",
    "Alpine Blizzard",
    "Starlit Night",
];

/// Explicit lifecycle phase distinguishing pre-frame startup configuration (`--set` on frame 0)
/// from live interactive stepping (smooth critically-damped preset transitions).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DirectorRunPhase {
    /// Before the first positive `step(dt)`: control edits snap immediately so CLI `--snap` /
    /// `--ui-snap --set ...` renders the exact requested preset on frame 0.
    Startup,
    /// Live interactive frames: preset selection glides smoothly via critically-damped springs
    /// and settles back to `0%` GPU idle when `Cycle Time` is off.
    Live,
}

/// Scenic alpine sanctuary courtyard driven by [`WorldEnvironmentDirector`].
#[derive(Clone, Debug)]
pub struct WeatherDirectorShowcase {
    scene: Scene,
    director: WorldEnvironmentDirector,
    handles: CourtyardHandles,
    selected_preset: usize,
    ui_time_hours: f32,
    cycle_time: bool,
    rain_time: f32,
    phase: DirectorRunPhase,
}

impl Default for WeatherDirectorShowcase {
    fn default() -> Self {
        Self::new()
    }
}

impl WeatherDirectorShowcase {
    /// Registry metadata and home camera framing for `--scene weather-director`.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "weather-director",
        title: "Weather Director",
        summary: "A single physically-coupled WorldEnvironmentDirector drives solar astronomy, \
                  Planckian Kelvin sunlight & lunar fill, Rayleigh+Mie sky, volumetric clouds, \
                  froxel fog, rain streaks, wet cobblestone puddles, alpine snow accumulation, \
                  and conifer wind across an alpine sanctuary courtyard.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(-0.25, 1.85, -2.8),
            yaw: 0.50,
            pitch: 0.14,
            distance: 11.4,
            fov_y: 0.68,
        },
    };

    /// Builds the alpine sanctuary courtyard settled at [`WeatherPreset::GoldenHour`] (`0%` GPU
    /// idle until interacted with or `Cycle Time` is enabled).
    #[must_use]
    pub fn new() -> Self {
        let mut scene = Scene::new().with_background(BACKGROUND_HEX);
        let handles = build_alpine_courtyard(&mut scene);
        let preset = WeatherPreset::GoldenHour;
        let director = WorldEnvironmentDirector::from_preset(preset);
        let ui_time_hours = director.target().time_of_day_hours;

        let mut demo = Self {
            scene,
            director,
            handles,
            selected_preset: preset.index(),
            ui_time_hours,
            cycle_time: false,
            rain_time: 0.0,
            phase: DirectorRunPhase::Startup,
        };
        demo.sync_scene_from_director();
        demo
    }

    fn sync_scene_from_director(&mut self) {
        let env = self.director.evaluate();
        env.apply_to_scene(&mut self.scene);

        // Smoothly bring up warm sanctuary lanterns during dusk, night, and dark overcast storms.
        let sin_elev = env.sun_direction.y;
        let darkness = 1.0 - smoothstep(-0.10, 0.28, sin_elev);
        let storm_gloom = smoothstep(0.55, 0.92, env.cloud_coverage) * 0.78;
        let lantern_factor = darkness.max(storm_gloom).clamp(0.08, 1.0);
        let point_intensity = 0.35 + 4.45 * lantern_factor;
        let core_emissive = 0.85 + 5.60 * lantern_factor;

        for (idx, &light_idx) in self.handles.lantern_lights.iter().enumerate() {
            if let Some(light) = self.scene.point_lights_mut().get_mut(light_idx) {
                let scale = if idx >= 4 { 0.78 } else { 1.0 };
                light.intensity = point_intensity * scale;
            }
        }
        for &node in &self.handles.lantern_cores {
            if let Some(mat) = self.scene.material_mut(node) {
                mat.emissive = core_emissive;
            }
        }
    }

    fn commit_target_state(&mut self, next: WeatherState, smooth_in_live: bool) {
        match self.phase {
            DirectorRunPhase::Startup => self.director.snap_to(next),
            DirectorRunPhase::Live if smooth_in_live => self.director.set_target(next),
            DirectorRunPhase::Live => self.director.snap_to(next),
        }
        self.sync_scene_from_director();
    }
}

impl FeatureScene for WeatherDirectorShowcase {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.phase = DirectorRunPhase::Live;
        if self.director.is_settled() {
            return;
        }
        let clamped = dt.min(0.1);
        self.director.step(clamped);
        if self.cycle_time {
            self.ui_time_hours = self.director.target().time_of_day_hours;
            self.scene.time += clamped;
        } else if !self.director.is_settled() {
            self.scene.time += clamped;
        }
        if self.director.evaluated().rain_intensity > 0.01 {
            self.rain_time += clamped;
        }
        self.sync_scene_from_director();
    }

    fn is_animating(&self) -> bool {
        !self.director.is_settled()
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn ssr(&self) -> Option<FeatureSsr> {
        let wetness = self.director.evaluated().surface_wetness;
        Some(FeatureSsr {
            intensity: (0.20 + 0.68 * wetness).clamp(0.0, 0.88),
            max_distance: 28.0,
            max_roughness: (0.42 + 0.20 * wetness).clamp(0.25, 0.65),
            temporal: true,
        })
    }

    fn rain(&self) -> Option<FeatureRain> {
        let env = self.director.evaluated();
        let active = env.rain_intensity > 0.01;
        Some(FeatureRain {
            enabled: active,
            intensity: env.rain_intensity,
            wind_slant: env.rain_wind_slant,
            ripple_speed: 0.90 + 0.50 * self.director.current().precipitation,
            wetness: env.surface_wetness,
            streak_opacity: (0.38 + 0.50 * self.director.current().precipitation).clamp(0.0, 1.0),
            time: self.rain_time,
        })
    }

    fn controls(&self) -> Vec<Control> {
        let tgt = self.director.target();
        vec![
            Control::choice(
                "preset",
                "Weather Preset",
                PRESET_OPTIONS,
                self.selected_preset,
            )
            .with_hint("Critically-damped transition across coupled sky, clouds, rain & snow"),
            Control::slider(
                "time-of-day",
                "Time of Day (h)",
                self.ui_time_hours,
                0.0,
                24.0,
            ),
            Control::slider(
                "cloud-coverage",
                "Cloud Coverage",
                tgt.cloud_coverage,
                0.0,
                1.0,
            ),
            Control::slider(
                "precipitation",
                "Precipitation",
                tgt.precipitation,
                0.0,
                1.0,
            ),
            Control::slider(
                "snow-accumulation",
                "Snow Accumulation",
                tgt.snow_factor,
                0.0,
                1.0,
            ),
            Control::toggle("cycle-time", "Cycle Time", self.cycle_time)
                .with_hint("Continuously advances solar & lunar arc (0% GPU when off & settled)"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("preset", ControlInput::Choice(idx)) => {
                let Some(preset) = WeatherPreset::from_index(idx) else {
                    return;
                };
                self.selected_preset = idx;
                let next = WeatherState::from_preset(preset);
                self.ui_time_hours = next.time_of_day_hours;
                self.commit_target_state(next, true);
            }
            ("time-of-day", ControlInput::Slider(v)) if v.is_finite() => {
                let clamped = v.clamp(0.0, 24.0);
                self.ui_time_hours = clamped;
                let next = self.director.target().with_time_of_day_hours(clamped);
                self.commit_target_state(next, false);
            }
            ("cloud-coverage", ControlInput::Slider(v)) if v.is_finite() => {
                let next = self
                    .director
                    .target()
                    .with_cloud_coverage(v.clamp(0.0, 1.0));
                self.commit_target_state(next, false);
            }
            ("precipitation", ControlInput::Slider(v)) if v.is_finite() => {
                let next = self.director.target().with_precipitation(v.clamp(0.0, 1.0));
                self.commit_target_state(next, false);
            }
            ("snow-accumulation", ControlInput::Slider(v)) if v.is_finite() => {
                let next = self.director.target().with_snow_factor(v.clamp(0.0, 1.0));
                self.commit_target_state(next, false);
            }
            ("cycle-time", ControlInput::Toggle(on)) => {
                self.cycle_time = on;
                self.director
                    .set_time_scale(if on { CYCLE_HOURS_PER_SEC } else { 0.0 });
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        let env = self.director.evaluated();
        vec![
            Readout::new(
                "Solar Elevation",
                format!("{:+.1}°", env.solar_elevation_rad.to_degrees()),
            ),
            Readout::new("Sun Kelvin", format!("{:.0} K", env.sun_kelvin)),
            Readout::new(
                "Wetness / Snow",
                format!(
                    "{:.0}% / {:.0}%",
                    env.surface_wetness * 100.0,
                    env.snow_accumulation * 100.0
                ),
            ),
            Readout::new("Lighting Phase", env.lighting_phase.label()),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weather_director_showcase_rests_at_idle_and_transitions_across_presets() {
        let mut demo = WeatherDirectorShowcase::new();
        assert!(
            !demo.is_animating(),
            "showcase must start settled at 0% GPU idle when Cycle Time is off"
        );
        assert!(!demo.scene().meshes().is_empty());
        assert_eq!(demo.readouts().len(), 4);

        // Startup `--set` preset selection snaps immediately for frame-0 headless captures.
        demo.apply(
            "preset",
            ControlInput::Choice(WeatherPreset::MonsoonStorm.index()),
        );
        assert!(!demo.is_animating());
        assert!(demo.rain().expect("rain").enabled);

        // Entering live interactive mode: selecting Alpine Blizzard transitions smoothly and then
        // settles back to 0% GPU idle (`is_animating() == false`).
        demo.step(1.0 / 60.0);
        demo.apply(
            "preset",
            ControlInput::Choice(WeatherPreset::AlpineBlizzard.index()),
        );
        assert!(demo.is_animating());
        for _ in 0..180 {
            demo.step(1.0 / 60.0);
        }
        assert!(
            !demo.is_animating(),
            "preset transition must settle back to 0% GPU idle"
        );
        assert!(!demo.rain().expect("rain").enabled);
        assert!(demo.director.evaluated().snow_accumulation > 0.90);

        // Toggling Cycle Time animates solar progression and stops immediately when toggled off.
        demo.apply("cycle-time", ControlInput::Toggle(true));
        assert!(demo.is_animating());
        let h0 = demo.ui_time_hours;
        demo.step(0.5);
        assert!((demo.ui_time_hours - h0).abs() > 1e-3);
        demo.apply("cycle-time", ControlInput::Toggle(false));
        assert!(!demo.is_animating());
    }
}
