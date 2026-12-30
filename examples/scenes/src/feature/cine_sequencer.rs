//! Feature scene `cine-sequencer`: a golden-hour Helios Orrery sculpture pavilion driven by a
//! deterministic 3-shot [`CineSequencer`] (sweeping crane → low-angle bullet-time dolly past
//! spinning golden rings → orbital thin-lens rack-focus reveal) with an interactive 3D spline
//! camera rail and live animated camera frustum wireframe.

mod pavilion;

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    Camera, CameraShake, CatmullRomCurve3, CineEvent, CineSequencer, CineShot, LineSegments,
    NodeId, PerspectiveCamera, Scene, TimeDilationKey, frustum_line_segments,
};

use super::{
    AntiAliasing, Control, ControlInput, FeatureBokeh, FeatureInfo, FeatureScene, FeatureSsr,
    FeatureToneMapping, LightShafts, Readout,
};
use crate::perf::CameraPreset;

use pavilion::{BACKGROUND_HEX, PavilionHandles, build_pavilion_scene};

/// Total timeline length in seconds across all three shots.
const SEQUENCE_DURATION: f32 = 12.0;

/// Trauma added when pressing the `Trigger Shake` button.
const TRIGGER_SHAKE_TRAUMA: f32 = 0.85;

/// Viewport camera selection for [`CineSequencerScene`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CineViewMode {
    /// Looks directly through the animated [`CineSequencer`] camera with thin-lens DoF rack focus.
    #[default]
    DirectorCam = 0,
    /// Uses the host orbit camera so the 3D Catmull-Rom spline rail and live animated camera
    /// frustum wireframe can be inspected from outside.
    OverviewRail = 1,
}

impl CineViewMode {
    const OPTIONS: [&'static str; 2] = ["Director Cam", "Overview Rail"];

    const fn from_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Self::DirectorCam),
            1 => Some(Self::OverviewRail),
            _ => None,
        }
    }

    const fn hint(self) -> &'static str {
        match self {
            Self::DirectorCam => "Through the sequenced cinema lens with live DoF rack focus",
            Self::OverviewRail => "Orbit outside to inspect the 3D spline rail & frustum",
        }
    }
}

fn style_rail_lines(lines: LineSegments) -> LineSegments {
    #[cfg(feature = "wide-lines")]
    {
        lines.with_width_px(3.2).with_emissive(2.35)
    }
    #[cfg(not(feature = "wide-lines"))]
    {
        lines
    }
}

fn style_frustum_lines(lines: LineSegments) -> LineSegments {
    #[cfg(feature = "wide-lines")]
    {
        lines.with_width_px(2.8).with_emissive(2.65)
    }
    #[cfg(not(feature = "wide-lines"))]
    {
        lines
    }
}

fn build_pavilion_sequencer() -> CineSequencer {
    // Shot 1 (0.0s..4.0s): Sweeping golden-hour establishing crane descending toward the pavilion.
    let shot_crane = CineShot::new(
        "1 · Sweeping Crane",
        0.0,
        4.0,
        CatmullRomCurve3::new(vec![
            Vec3::new(-5.8, 4.65, 6.9),
            Vec3::new(-4.1, 3.15, 5.2),
            Vec3::new(-2.4, 1.85, 3.8),
            Vec3::new(-1.35, 1.32, 3.05),
        ]),
        CatmullRomCurve3::new(vec![
            Vec3::new(0.0, 1.85, -0.4),
            Vec3::new(0.0, 2.08, -0.1),
            Vec3::new(0.0, 2.24, 0.0),
        ]),
    )
    .with_fov_key(0.0, 0.84)
    .with_fov_key(1.0, 0.66)
    .with_aperture(2.8);

    // Shot 2 (4.0s..8.2s): Low-angle bullet-time dolly gliding beneath the spinning golden rings.
    let shot_dolly = CineShot::new(
        "2 · Bullet-Time Dolly",
        4.0,
        8.2,
        CatmullRomCurve3::new(vec![
            Vec3::new(-2.55, 0.92, 2.45),
            Vec3::new(-0.75, 1.02, 1.98),
            Vec3::new(0.95, 1.16, 2.04),
            Vec3::new(2.55, 1.38, 2.52),
        ]),
        CatmullRomCurve3::new(vec![
            Vec3::new(-0.15, 2.22, 0.0),
            Vec3::new(0.0, 2.30, 0.0),
            Vec3::new(0.15, 2.24, 0.0),
        ]),
    )
    .with_fov_key(0.0, 0.72)
    .with_fov_key(0.5, 0.64)
    .with_fov_key(1.0, 0.68)
    .with_aperture(2.0)
    .with_roll(0.085);

    // Shot 3 (8.2s..12.0s): Orbital telephoto rack-focus reveal from foreground bronze finial
    // (`2.22, 1.62, 2.52`) to background Helios Orrery (`0.0, 2.28, 0.0`).
    let shot_rack = CineShot::new(
        "3 · Rack-Focus Orbit",
        8.2,
        SEQUENCE_DURATION,
        CatmullRomCurve3::new(vec![
            Vec3::new(3.62, 1.64, 3.88),
            Vec3::new(3.26, 1.78, 4.34),
            Vec3::new(2.68, 1.94, 4.72),
        ]),
        CatmullRomCurve3::new(vec![
            Vec3::new(1.05, 1.84, 1.15),
            Vec3::new(0.45, 2.08, 0.42),
            Vec3::new(0.05, 2.24, 0.0),
        ]),
    )
    .with_fov_key(0.0, 0.54)
    .with_fov_key(1.0, 0.48)
    .with_focus_key(0.0, 1.95)
    .with_focus_key(0.35, 2.05)
    .with_focus_key(0.85, 5.25)
    .with_focus_key(1.0, 5.35)
    .with_aperture_key(0.0, 1.45)
    .with_aperture_key(1.0, 1.8);

    let mut seq = CineSequencer::new()
        .with_looping(true)
        .with_shot(shot_crane)
        .with_shot(shot_dolly)
        .with_shot(shot_rack)
        .with_time_dilation(TimeDilationKey::new(0.0, 1.0))
        .with_time_dilation(TimeDilationKey::new(3.8, 1.0))
        .with_time_dilation(TimeDilationKey::new(4.55, 0.16))
        .with_time_dilation(TimeDilationKey::new(7.35, 0.16))
        .with_time_dilation(TimeDilationKey::new(8.2, 1.0))
        .with_time_dilation(TimeDilationKey::new(SEQUENCE_DURATION, 1.0))
        .with_event(CineEvent::new("Shot 1: Crane", 0.0))
        .with_event(CineEvent::new("Shot 2: Dolly", 4.0))
        .with_event(CineEvent::new("Bullet-Time 0.16x", 4.55))
        .with_event(CineEvent::new("Resume 1.0x", 7.8))
        .with_event(CineEvent::new("Shot 3: Rack Focus", 8.2))
        .with_event(CineEvent::new("Focus -> Orrery", 10.1))
        .with_shake(
            CameraShake::new()
                .with_seed(19)
                .with_decay_rate(2.1)
                .with_frequency(15.5),
        );
    seq.play();
    seq
}

/// Interactive golden-hour sculpture pavilion showcasing [`CineSequencer`], bullet-time slow-mo,
/// trauma-squared 6-DoF camera shake, thin-lens rack focus, and 3D spline rail + frustum preview.
#[derive(Clone, Debug)]
pub struct CineSequencerScene {
    scene: Scene,
    handles: PavilionHandles,
    rail_node: NodeId,
    frustum_node: NodeId,
    sequencer: CineSequencer,
    view_mode: CineViewMode,
    show_rail_frustum: bool,
    sculpture_time: f32,
    last_event: &'static str,
    last_focus_distance: f32,
    last_f_stop: f32,
    last_fov_rad: f32,
    active_shot_index: usize,
}

impl Default for CineSequencerScene {
    fn default() -> Self {
        Self::new()
    }
}

impl CineSequencerScene {
    /// Registry description and `Overview Rail` home camera framing.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "cine-sequencer",
        title: "Cine Sequencer",
        summary: "Deterministic 3-shot cinematic camera sequencer over a golden-hour Helios \
                  Orrery pavilion: sweeping establishing crane, low-angle 0.16x bullet-time dolly \
                  past spinning golden rings, and orbital thin-lens rack-focus reveal with 6-DoF \
                  trauma camera shake and live 3D spline rail & frustum preview.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(-0.15, 1.95, 0.95),
            yaw: 0.44,
            pitch: 0.30,
            distance: 13.4,
            fov_y: 0.58,
        },
    };

    /// Builds the golden-hour sculpture pavilion with playback active in [`CineViewMode::DirectorCam`].
    #[must_use]
    pub fn new() -> Self {
        let (mut scene, handles) = build_pavilion_scene();
        let sequencer = build_pavilion_sequencer();

        let rail_lines = style_rail_lines(sequencer.rail_line_segments(36));
        let rail_node = scene.add_lines(rail_lines);

        let init_eval = sequencer.evaluate();
        let preview_cam = Self::build_preview_camera(&sequencer, init_eval.focus_distance);
        let frustum_lines = style_frustum_lines(frustum_line_segments(&preview_cam));
        let frustum_node = scene.add_lines(frustum_lines);

        let mut this = Self {
            scene,
            handles,
            rail_node,
            frustum_node,
            sequencer,
            view_mode: CineViewMode::DirectorCam,
            show_rail_frustum: true,
            sculpture_time: 0.0,
            last_event: "Shot 1: Crane",
            last_focus_distance: init_eval.focus_distance,
            last_f_stop: init_eval.f_stop,
            last_fov_rad: init_eval.fov_rad,
            active_shot_index: init_eval.active_shot.unwrap_or(0),
        };
        this.sync_scene_poses(&init_eval);
        this.sync_overlay_visibility();
        this
    }

    fn build_preview_camera(sequencer: &CineSequencer, focus_distance: f32) -> PerspectiveCamera {
        let preview_far = focus_distance.clamp(1.75, 3.35);
        let mut cam = PerspectiveCamera::new(0.65, 16.0 / 9.0, 0.24, preview_far);
        sequencer.apply_to_camera(&mut cam);
        cam
    }

    fn sync_overlay_visibility(&mut self) {
        let visible = self.view_mode == CineViewMode::OverviewRail && self.show_rail_frustum;
        self.scene.set_visible(self.rail_node, visible);
        self.scene.set_visible(self.frustum_node, visible);
        self.scene.set_visible(self.handles.cam_rig_group, visible);
    }

    fn sync_scene_poses(&mut self, eval: &relic_core::CineStepOutput) {
        let t = self.sculpture_time;
        self.scene.time = t;

        if let Some(tr) = self.scene.transform_mut(self.handles.ring_outer) {
            tr.rotation = Quat::from_rotation_y(t * 1.65)
                * Quat::from_rotation_z(0.32 + (t * 0.7).sin() * 0.18);
        }
        if let Some(tr) = self.scene.transform_mut(self.handles.ring_mid) {
            tr.rotation = Quat::from_rotation_x(t * -2.35 + 0.5) * Quat::from_rotation_y(t * 0.85);
        }
        if let Some(tr) = self.scene.transform_mut(self.handles.ring_inner) {
            tr.rotation = Quat::from_rotation_z(t * 3.10) * Quat::from_rotation_x(0.75);
        }
        if let Some(tr) = self.scene.transform_mut(self.handles.core_orb) {
            let pulse = 1.0 + (t * 3.2).sin() * 0.045;
            tr.scale = Vec3::splat(pulse);
        }
        if let Some(tr) = self.scene.transform_mut(self.handles.finial_ring) {
            tr.rotation = Quat::from_rotation_y(t * 0.95 + 0.4) * Quat::from_rotation_z(0.24);
        }
        if let Some(tr) = self.scene.transform_mut(self.handles.cam_rig_group) {
            *tr = eval.camera_pose.to_transform();
        }

        if self.view_mode == CineViewMode::OverviewRail && self.show_rail_frustum {
            let preview_cam = Self::build_preview_camera(&self.sequencer, eval.focus_distance);
            let fresh = frustum_line_segments(&preview_cam);
            if let Some(entry) = self.scene.lines_mut(self.frustum_node) {
                entry.vertices.clear();
                entry.vertices.extend_from_slice(&fresh.vertices);
            }
        }
    }

    fn record_event_label(&mut self, name: &str) {
        self.last_event = match name {
            "Shot 1: Crane" => "Shot 1: Crane",
            "Shot 2: Dolly" => "Shot 2: Dolly",
            "Bullet-Time 0.16x" => "Bullet-Time 0.16x",
            "Resume 1.0x" => "Resume 1.0x",
            "Shot 3: Rack Focus" => "Shot 3: Rack Focus",
            "Focus -> Orrery" => "Focus -> Orrery",
            _ => self.last_event,
        };
    }
}

impl FeatureScene for CineSequencerScene {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        let out = self.sequencer.step(dt);
        self.sculpture_time = (self.sculpture_time + out.scene_dt) % 10_000.0;
        self.last_focus_distance = out.focus_distance;
        self.last_f_stop = out.f_stop;
        self.last_fov_rad = out.fov_rad;
        self.active_shot_index = out.active_shot.unwrap_or(0);
        for ev in &out.events {
            self.record_event_label(&ev.name);
        }
        self.sync_scene_poses(&out);
    }

    fn is_animating(&self) -> bool {
        self.sequencer.is_animating()
    }

    fn camera(&self, aspect: f32) -> Option<Camera> {
        if self.view_mode != CineViewMode::DirectorCam {
            return None;
        }
        let mut cam = PerspectiveCamera::new(self.last_fov_rad, aspect.max(1e-4), 0.12, 90.0);
        self.sequencer.apply_to_camera(&mut cam);
        Some(cam.into_camera())
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::choice(
                "camera-view",
                "Camera View",
                &CineViewMode::OPTIONS,
                self.view_mode as usize,
            )
            .with_hint(self.view_mode.hint()),
            Control::toggle(
                "play-pause",
                "Play / Pause",
                self.sequencer.playback().is_playing(),
            )
            .with_hint("Advance or freeze the 3-shot timeline"),
            Control::slider(
                "timeline-scrub",
                "Timeline Scrub",
                self.sequencer.time().clamp(0.0, SEQUENCE_DURATION),
                0.0,
                SEQUENCE_DURATION,
            ),
            Control::toggle(
                "bullet-time",
                "Bullet-Time",
                self.sequencer.time_dilation_enabled(),
            )
            .with_hint("Smooth 0.16x slow-mo curve through Shot 2"),
            Control::toggle("show-rail", "Show Rail & Frustum", self.show_rail_frustum)
                .with_hint("3D spline rail & live frustum in Overview Rail"),
            Control::action("trigger-shake", "Trigger Shake"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("camera-view", ControlInput::Choice(idx)) => {
                if let Some(mode) = CineViewMode::from_index(idx) {
                    self.view_mode = mode;
                    self.sync_overlay_visibility();
                    let eval = self.sequencer.evaluate();
                    self.sync_scene_poses(&eval);
                }
            }
            ("play-pause", ControlInput::Toggle(play)) => {
                if play {
                    self.sequencer.play();
                } else {
                    self.sequencer.pause();
                }
            }
            ("timeline-scrub", ControlInput::Slider(value)) if value.is_finite() => {
                let target = value.clamp(0.0, SEQUENCE_DURATION);
                let prev = self.sequencer.time();
                self.sequencer.seek(target);
                self.sculpture_time = (target * 0.85).max(0.0);
                let eval = self.sequencer.evaluate();
                self.last_focus_distance = eval.focus_distance;
                self.last_f_stop = eval.f_stop;
                self.last_fov_rad = eval.fov_rad;
                self.active_shot_index = eval.active_shot.unwrap_or(0);
                if (target - prev).abs() > 1e-4 {
                    self.last_event = match self.active_shot_index {
                        0 => "Shot 1: Crane",
                        1 => "Shot 2: Dolly",
                        _ => "Shot 3: Rack Focus",
                    };
                }
                self.sync_scene_poses(&eval);
            }
            ("bullet-time", ControlInput::Toggle(on)) => {
                self.sequencer.set_time_dilation_enabled(on);
            }
            ("show-rail", ControlInput::Toggle(on)) => {
                self.show_rail_frustum = on;
                self.sync_overlay_visibility();
                let eval = self.sequencer.evaluate();
                self.sync_scene_poses(&eval);
            }
            ("trigger-shake", ControlInput::Action) => {
                self.sequencer.add_trauma(TRIGGER_SHAKE_TRAUMA);
                let eval = self.sequencer.evaluate();
                self.sync_scene_poses(&eval);
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        let shot_label = format!("S{}/3", self.active_shot_index + 1);
        let rate_label = format!("{:.2}x", self.sequencer.current_time_dilation());
        let lens_label = format!(
            "f/{:.1} @{:.1}m",
            self.last_f_stop, self.last_focus_distance
        );
        vec![
            Readout::new("Shot", shot_label),
            Readout::new("Rate", rate_label),
            Readout::new("Lens", lens_label),
        ]
    }

    fn light_shafts(&self) -> Option<LightShafts> {
        Some(LightShafts {
            intensity: 0.16,
            density: 0.009,
            max_distance: 22.0,
            anisotropy: 0.72,
            bounds: Some(([-9.0, 0.0, -9.0], [9.0, 5.8, 7.0])),
        })
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn anti_aliasing(&self) -> Option<AntiAliasing> {
        Some(AntiAliasing::Taa)
    }

    fn ssr(&self) -> Option<FeatureSsr> {
        Some(FeatureSsr {
            intensity: 0.34,
            max_distance: 16.0,
            max_roughness: 0.42,
            temporal: true,
        })
    }

    fn bokeh(&self) -> Option<FeatureBokeh> {
        if self.view_mode != CineViewMode::DirectorCam {
            return None;
        }
        let half_tan = (self.last_fov_rad * 0.5).tan().max(0.05);
        let focal_length_mm = (12.0 / half_tan).clamp(18.0, 120.0);
        Some(FeatureBokeh {
            focus_distance: self.last_focus_distance,
            focal_length_mm,
            aperture_fstop: self.last_f_stop,
            max_blur: 0.014,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cine_sequencer_scene_switches_views_scrubs_pauses_to_rest_and_shakes() {
        let mut scene = CineSequencerScene::new();
        assert!(scene.is_animating(), "starts playing in Director Cam");
        assert!(scene.camera(16.0 / 9.0).is_some());
        assert!(scene.bokeh().is_some());

        // Step into Shot 2 bullet-time window and verify slow-mo rate < 0.25x.
        scene.apply("timeline-scrub", ControlInput::Slider(5.2));
        scene.step(1.0 / 60.0);
        assert_eq!(scene.active_shot_index, 1);
        assert!(scene.sequencer.current_time_dilation() < 0.25);

        // Switch to Overview Rail: yields host camera (`None`), disables bokeh, enables rail lines.
        scene.apply("camera-view", ControlInput::Choice(1));
        assert!(scene.camera(16.0 / 9.0).is_none());
        assert!(scene.bokeh().is_none());
        assert!(scene.scene().graph().world_visible(scene.rail_node));
        assert!(scene.scene().graph().world_visible(scene.frustum_node));

        // Trigger trauma shake, pause playback, and verify shake keeps animating until decayed.
        scene.apply("play-pause", ControlInput::Toggle(false));
        assert!(!scene.is_animating());
        scene.apply("trigger-shake", ControlInput::Action);
        assert!(scene.is_animating());
        for _ in 0..420 {
            scene.step(1.0 / 60.0);
        }
        assert!(
            !scene.is_animating(),
            "paused sequencer settles strictly to rest"
        );
    }
}
