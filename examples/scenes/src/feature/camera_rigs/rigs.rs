//! Camera rig switcher for [`CameraRigs`](super::CameraRigs): routes the host's orbit / pan /
//! zoom gestures to `MapControls`, `ArcballControls`, or `FlyControls`.

use relic_core::Camera;
use relic_core::glam::{Quat, Vec2, Vec3};
use relic_physics::{ArcballControls, FlyControls, FlyInput, MapControls};

use crate::perf::CameraPreset;

/// Radians of rotation per pixel of drag.
const DRAG_SENSITIVITY: f32 = 0.0072;
/// Distance limits shared by the focus-based rigs.
const DISTANCE_LIMITS: (f32, f32) = (2.6, 42.0);

/// Which camera rig drives the view.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RigKind {
    /// The host's own damped orbit camera (`SpringCamera`).
    #[default]
    Orbit,
    /// `MapControls`: drag slides the ground, the horizon stays level.
    Map,
    /// `ArcballControls`: a free trackball with no preferred up axis.
    Arcball,
    /// `FlyControls`: a free-flying first-person camera.
    Fly,
}

impl RigKind {
    /// Every rig, in switcher order.
    pub const ALL: [Self; 4] = [Self::Orbit, Self::Map, Self::Arcball, Self::Fly];

    /// Short display label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Orbit => "Orbit",
            Self::Map => "Map",
            Self::Arcball => "Arcball",
            Self::Fly => "Fly",
        }
    }

    /// One line describing what drag, pan-drag, and the wheel do under this rig.
    pub const fn hint(self) -> &'static str {
        match self {
            Self::Orbit => "Drag orbits · pan mode slides · wheel dollies",
            Self::Map => "Drag turns the map · pan mode slides the ground · wheel dollies",
            Self::Arcball => "Drag tumbles freely, poles included · wheel dollies",
            Self::Fly => "Drag looks around · pan mode strafes · wheel thrusts",
        }
    }

    /// The `relic-physics` type behind this rig.
    pub const fn type_name(self) -> &'static str {
        match self {
            Self::Orbit => "SpringCamera",
            Self::Map => "MapControls",
            Self::Arcball => "ArcballControls",
            Self::Fly => "FlyControls",
        }
    }
}

/// The three `relic-physics` camera rigs plus the selection between them and the host's orbit
/// camera. Gesture methods return `false` when [`RigKind::Orbit`] is selected, meaning the host
/// should apply the gesture to its own camera.
#[derive(Clone, Debug)]
pub(super) struct RigSet {
    home: CameraPreset,
    kind: RigKind,
    map: MapControls,
    arcball: ArcballControls,
    fly: FlyControls,
    /// Look delta gathered from drags since the last [`Self::step`].
    pending_look: Vec2,
}

impl RigSet {
    /// Builds every rig at the `home` framing.
    pub(super) fn new(home: CameraPreset) -> Self {
        let map = home_map(home);
        let fly = home_fly(home, &map);
        Self {
            home,
            kind: RigKind::default(),
            arcball: home_arcball(home),
            map,
            fly,
            pending_look: Vec2::ZERO,
        }
    }

    /// The selected rig.
    pub(super) const fn kind(&self) -> RigKind {
        self.kind
    }

    /// Selects `kind` and returns that rig to the home framing.
    pub(super) fn select(&mut self, kind: RigKind) {
        self.kind = kind;
        self.reset();
    }

    /// Returns the selected rig to the home framing.
    pub(super) fn reset(&mut self) {
        self.pending_look = Vec2::ZERO;
        match self.kind {
            RigKind::Orbit => {}
            RigKind::Map => self.map = home_map(self.home),
            RigKind::Arcball => self.arcball = home_arcball(self.home),
            RigKind::Fly => self.fly = home_fly(self.home, &home_map(self.home)),
        }
    }

    /// The selected rig's camera, or `None` under [`RigKind::Orbit`] (the host's camera).
    pub(super) fn camera(&self, aspect: f32) -> Option<Camera> {
        match self.kind {
            RigKind::Orbit => None,
            RigKind::Map => Some(self.map.camera(aspect)),
            RigKind::Arcball => Some(self.arcball.camera(aspect)),
            RigKind::Fly => Some(self.fly.camera(aspect)),
        }
    }

    /// Applies a rotate drag of `(dx, dy)` pixels. Returns whether a rig consumed it.
    pub(super) fn orbit_drag(&mut self, dx: f32, dy: f32) -> bool {
        match self.kind {
            RigKind::Orbit => return false,
            RigKind::Map => self
                .map
                .rotate_by(-dx * DRAG_SENSITIVITY, dy * DRAG_SENSITIVITY),
            RigKind::Arcball => self.arcball.rotate_by(
                Quat::from_rotation_y(-dx * DRAG_SENSITIVITY)
                    * Quat::from_rotation_x(-dy * DRAG_SENSITIVITY),
            ),
            RigKind::Fly => self.pending_look += Vec2::new(dx, dy),
        }
        true
    }

    /// Applies a pan drag of `(dx, dy)` pixels in a viewport `viewport_height` pixels tall.
    /// Returns whether a rig consumed it.
    pub(super) fn pan_drag(&mut self, dx: f32, dy: f32, viewport_height: f32) -> bool {
        let height = viewport_height.max(1.0);
        match self.kind {
            RigKind::Orbit => return false,
            RigKind::Map => {
                let world_per_px =
                    self.map.distance.target * 2.0 * (self.map.fov_y * 0.5).tan() / height;
                // The ground follows the cursor, so the focus moves against the drag.
                self.map.pan_by(-dx * world_per_px, dy * world_per_px);
            }
            RigKind::Arcball => self.arcball.pan_pixels(dx, dy, height),
            RigKind::Fly => {
                let world_per_px = self.fly.speed / height;
                self.fly.position +=
                    self.fly.orientation() * Vec3::new(-dx, dy, 0.0) * world_per_px;
            }
        }
        true
    }

    /// Applies a wheel zoom `factor` (`< 1` moves in). Returns whether a rig consumed it.
    pub(super) fn zoom(&mut self, factor: f32) -> bool {
        match self.kind {
            RigKind::Orbit => return false,
            RigKind::Map => self.map.zoom_by(factor),
            RigKind::Arcball => self.arcball.zoom_by(factor),
            RigKind::Fly => {
                // A wheel notch is a burst of speed that the rig's own damping bleeds off.
                let push = -factor.max(1e-3).ln() * self.fly.speed * 6.0;
                self.fly.velocity += self.fly.forward() * push;
            }
        }
        true
    }

    /// Advances the selected rig by `dt` seconds.
    pub(super) fn step(&mut self, dt: f32) {
        match self.kind {
            RigKind::Orbit => {}
            RigKind::Map => self.map.step(dt),
            RigKind::Arcball => self.arcball.step(dt),
            RigKind::Fly => {
                let input = FlyInput {
                    look: std::mem::take(&mut self.pending_look),
                    ..FlyInput::default()
                };
                self.fly.step(&input, dt);
            }
        }
    }

    /// Whether the selected rig has come to rest (always `true` under [`RigKind::Orbit`], whose
    /// camera the host tracks itself).
    pub(super) fn is_settled(&self, eps: f32) -> bool {
        match self.kind {
            RigKind::Orbit => true,
            RigKind::Map => self.map.is_settled(eps),
            RigKind::Arcball => self.arcball.is_settled(eps),
            RigKind::Fly => self.pending_look == Vec2::ZERO && self.fly.is_settled(eps),
        }
    }
}

fn home_map(home: CameraPreset) -> MapControls {
    MapControls::new(home.focus, home.distance)
        // Low enough to look across the plaza, never under the ground.
        .with_pitch_limits(0.06, 1.45)
        .with_yaw_pitch(home.yaw, home.pitch)
        .with_fov_y(home.fov_y)
        .with_distance_limits(DISTANCE_LIMITS.0, DISTANCE_LIMITS.1)
        // The map plane sits at the focus height, so the rig starts on the home framing.
        .with_ground_height(home.focus.y)
}

fn home_arcball(home: CameraPreset) -> ArcballControls {
    ArcballControls::new(home.focus, home.distance)
        .with_yaw_pitch(home.yaw, home.pitch)
        .with_fov_y(home.fov_y)
        .with_distance_limits(DISTANCE_LIMITS.0, DISTANCE_LIMITS.1)
}

fn home_fly(home: CameraPreset, map: &MapControls) -> FlyControls {
    FlyControls::new(map.eye(), home.focus)
        .with_fov_y(home.fov_y)
        .with_speed(6.0)
        .with_upright(true)
}
