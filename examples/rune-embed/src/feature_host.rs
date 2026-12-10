//! What `rune-embed` provides to feature scenes beyond rendering their `Scene`: a lettering
//! font, scene-owned cameras and viewport gestures, and a Gaussian splat pass drawn inside the
//! scene pass.

use std::path::Path;
use std::sync::OnceLock;

use relic_example_scenes::{
    FeatureDeck, FeatureId, Gesture, HostSetup, SceneKind, find_system_font,
};
use relic_rune::prelude::*;

use super::{AppState, ORBIT_SENSITIVITY};

static FONT: OnceLock<Option<relic::core::Font>> = OnceLock::new();

/// Loads the lettering font once at startup: `path` if given, else the first system font found.
pub(crate) fn install_font(path: Option<&Path>) {
    let font = match path {
        Some(path) => match relic::core::load_font_from_path(path) {
            Ok(font) => Some(font),
            Err(err) => {
                eprintln!("rune-embed: --font {}: {err}", path.display());
                None
            }
        },
        None => find_system_font(),
    };
    let _ = FONT.set(font);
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

impl AppState {
    /// The active camera: the feature scene's own if it has one, else the orbit camera.
    pub(crate) fn camera(&self, aspect: f32) -> Camera {
        if let SceneKind::Feature(id) = self.scene
            && let Some(camera) = self.features.get(id).camera(aspect)
        {
            return camera;
        }
        self.rig.camera(aspect)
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

/// GPU side of [`FeatureScene::splats`](relic_example_scenes::FeatureScene::splats): one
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
    #[allow(clippy::too_many_arguments)]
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

#[cfg(test)]
mod tests {
    use relic_example_scenes::FeatureId;
    use rune::{Env, Mods, Runtime};

    use super::*;
    use crate::feature_panel::control_key;
    use crate::scene_menu::menu_key;
    use crate::{on_key, view};

    fn open(name: &str) -> (Runtime<AppState>, FeatureId) {
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(AppState::default(), view, (1408.0, 768.0), env);
        rt.on_key = Some(on_key);
        rt.frame(0.0);
        let id = FeatureId::parse(name).unwrap_or_else(|| panic!("{name} is not registered"));
        click(&mut rt, &menu_key(SceneKind::Feature(id)));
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
}
