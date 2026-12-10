//! Host glue for Scene 7 (`Showcase`): the Gaussian splat pass drawn inside the scene pass, the
//! camera rig switcher, the optional lettering font, and the floating HUD card.

use std::path::Path;
use std::sync::OnceLock;

use relic_example_scenes::{RigKind, SceneKind, Showcase, SplatMode, format_compact_u64};
use relic_rune::prelude::*;

use super::{
    AppState, ORBIT_SENSITIVITY, font_style, glass_shadow, inspector_row, keycap_pill, occlude_3d,
    postfx_toggle_row, seg_pill, stat_chip, sync_startup_postfx, ui_color,
};

/// Fonts tried in order for the title and captions when `--font` is not given. Lettering is
/// skipped when none of them exists.
const SYSTEM_FONTS: [&str; 8] = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "C:\\Windows\\Fonts\\arialbd.ttf",
    "C:\\Windows\\Fonts\\arial.ttf",
];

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
        None => SYSTEM_FONTS
            .iter()
            .find_map(|path| relic::core::load_font_from_path(path).ok()),
    };
    let _ = FONT.set(font);
}

/// Adds the title and captions to `showcase` if [`install_font`] found a font.
pub(crate) fn apply_font(showcase: &mut Showcase) {
    if let Some(Some(font)) = FONT.get() {
        showcase.set_font(font);
    }
}

/// GPU side of the splat cloud: one [`SplatPass`] and the uploaded [`SplatMesh`], rebuilt when
/// the scene pass formats change (post-processing on or off).
#[derive(Default)]
pub(crate) struct ShowcaseGpu {
    formats: Option<TargetFormats>,
    splats: Option<(SplatPass, SplatMesh)>,
}

impl ShowcaseGpu {
    pub(crate) fn reset(&mut self) {
        *self = Self::default();
    }

    /// Uploads the cloud on first use for `formats`, then depth-sorts it for `camera`. Falls
    /// back to the scene's own point preview if the cloud cannot be uploaded.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        formats: TargetFormats,
        showcase: &mut Showcase,
        camera: &Camera,
        viewport: [f32; 2],
    ) {
        if showcase.splat_mode() != SplatMode::Gaussians {
            return;
        }
        if self.formats != Some(formats) {
            self.formats = Some(formats);
            let pass = SplatPass::new(device, formats);
            self.splats = match pass.upload(device, queue, showcase.splat_cloud()) {
                Ok(mesh) => Some((pass, mesh)),
                Err(err) => {
                    eprintln!("rune-embed: splat pass unavailable ({err}); showing points");
                    showcase.set_splat_mode(SplatMode::Points);
                    None
                }
            };
        }
        if let Some((pass, mesh)) = &mut self.splats {
            pass.prepare(queue, encoder, mesh, camera, viewport);
        }
    }

    /// Draws the sorted splats into the open scene pass.
    pub(crate) fn draw_into(
        &self,
        renderer: &mut Renderer,
        pass: &mut wgpu::RenderPass<'_>,
        showcase: &Showcase,
    ) {
        if showcase.splat_mode() != SplatMode::Gaussians {
            return;
        }
        if let Some((splats, mesh)) = &self.splats {
            splats.draw(pass, mesh);
            renderer.add_external_stats(1, mesh.len() as u64 * 2, 0);
        }
    }
}

impl AppState {
    /// The active camera: the showcase's selected rig, else the orbit camera.
    pub(crate) fn camera(&self, aspect: f32) -> Camera {
        let rig = (self.scene == SceneKind::Showcase)
            .then(|| self.showcase.rigs.camera(aspect))
            .flatten();
        rig.unwrap_or_else(|| self.rig.camera(aspect))
    }

    fn showcase_active(&self) -> bool {
        self.scene == SceneKind::Showcase
    }

    pub(crate) fn orbit_drag(&mut self, dx: f32, dy: f32) {
        if self.tier3.is_dragging_gizmo()
            || (self.showcase_active() && self.showcase.rigs.orbit_drag(dx, dy))
        {
            return;
        }
        self.rig
            .orbit_by(-dx * ORBIT_SENSITIVITY, dy * ORBIT_SENSITIVITY);
    }

    pub(crate) fn pan_drag(&mut self, dx: f32, dy: f32, _viewport_w: f32, viewport_h: f32) {
        if self.showcase_active() && self.showcase.rigs.pan_drag(dx, dy, viewport_h) {
            return;
        }
        self.rig.pan_pixels(dx, dy, viewport_h);
    }

    pub(crate) fn zoom_wheel(&mut self, factor: f32) {
        if self.showcase_active() && self.showcase.rigs.zoom(factor) {
            return;
        }
        self.rig.zoom_by(factor);
    }

    /// Switches the showcase camera rig, starting it from the home framing.
    pub(crate) fn select_rig(&mut self, kind: RigKind) {
        self.showcase.rigs.select(kind);
        self.reset_camera();
    }

    /// Swaps between the anisotropic splat pass and the isotropic point preview.
    pub(crate) fn toggle_splat_mode(&mut self) {
        let next = match self.showcase.splat_mode() {
            SplatMode::Gaussians => SplatMode::Points,
            SplatMode::Points => SplatMode::Gaussians,
        };
        self.showcase.set_splat_mode(next);
        self.refresh_cpu_render_stats();
    }
}

/// Showcase-only shortcuts: `N` cycles the camera rig, `G` swaps Gaussians and points.
pub(crate) fn on_key(s: &mut AppState, ev: &KeyEvent) -> bool {
    if s.scene != SceneKind::Showcase {
        return false;
    }
    match &ev.key {
        Key::Text(k) if k.eq_ignore_ascii_case("n") => {
            s.select_rig(s.showcase.rigs.kind().next());
            true
        }
        Key::Text(k) if k.eq_ignore_ascii_case("g") => {
            s.toggle_splat_mode();
            true
        }
        _ => false,
    }
}

/// Rune snapshot scene `showcase`.
pub(crate) fn scene_showcase(s: &mut AppState) {
    s.set_scene(SceneKind::Showcase);
    sync_startup_postfx(s);
    let home = SceneKind::Showcase.home_camera_with_hud(true);
    s.rig
        .snap_to(home.focus, home.yaw, home.pitch, home.distance);
    s.step(1.0 / 60.0);
}

/// Rune snapshot scene `showcase-points`: the isotropic point preview instead of the splat pass.
pub(crate) fn scene_showcase_points(s: &mut AppState) {
    scene_showcase(s);
    s.showcase.set_splat_mode(SplatMode::Points);
}

/// Rune snapshot scene `showcase-fly`: the fly rig after a look drag and a burst of thrust.
pub(crate) fn scene_showcase_fly(s: &mut AppState) {
    scene_showcase(s);
    if s.showcase.rigs.kind() != RigKind::Fly {
        s.select_rig(RigKind::Fly);
        s.orbit_drag(-150.0, 35.0);
        s.zoom_wheel(0.55);
        for _ in 0..90 {
            s.step(1.0 / 60.0);
        }
    }
}

/// Floating obsidian-glass card for Scene 7: asset telemetry, camera rig switcher, splat toggle.
pub(crate) fn build_showcase_card(s: &AppState) -> El {
    const CARD_W: f32 = 292.0;

    let showcase = &s.showcase;
    let subtle_border = ui_color(0xffffff, 0.10);
    let fg = ui_color(0xf5f7fa, 1.0);
    let fg_muted = ui_color(0x98a1b2, 0.92);
    let kilobytes = |bytes: usize| format!("{:.0} KB", bytes as f32 / 1024.0);

    let telemetry_row = row()
        .w_full()
        .gap(5.0)
        .child(stat_chip(
            "showcase-triangles",
            "Triangles",
            format_compact_u64(showcase.exhibit_triangles() as u64),
        ))
        .child(stat_chip(
            "showcase-splats",
            "Splats",
            format_compact_u64(showcase.splat_cloud().len() as u64),
        ))
        .child(stat_chip(
            "showcase-glb",
            ".glb",
            showcase
                .glb()
                .map_or_else(|| "failed".to_string(), |glb| kilobytes(glb.bytes)),
        ))
        .child(stat_chip(
            "showcase-ply",
            ".ply",
            kilobytes(showcase.splat_ply_bytes()),
        ));

    let active_rig = showcase.rigs.kind();
    let mut rig_row = row().w_full().gap(4.0);
    for kind in RigKind::ALL {
        rig_row = rig_row.child(seg_pill(
            &format!("showcase-rig-{}", kind.label().to_ascii_lowercase()),
            kind.label(),
            kind == active_rig,
            move |s: &mut AppState| s.select_rig(kind),
        ));
    }

    let gaussians = showcase.splat_mode() == SplatMode::Gaussians;
    let lettering = if showcase.has_typography() {
        "TrueType outlines + SDF atlas"
    } else {
        "no font found (pass --font)"
    };

    occlude_3d(
        col()
            .key("showcase-card")
            .w(CARD_W)
            .px(14.0)
            .py(9.5)
            .gap(5.5)
            .radius(15.0)
            .fill(ui_color(0x090b10, 0.86))
            .border(1.0, ui_color(0xffe8af, 0.20))
            .box_shadow(glass_shadow())
            .child(
                text("Geometry, Text, glTF & Splats")
                    .font(font_style(11.5, 680.0))
                    .color(fg),
            )
            .child(telemetry_row)
            .child(el().w_full().h(1.0).fill(subtle_border))
            .child(
                row()
                    .w_full()
                    .center_y()
                    .child(
                        text("Camera Rig")
                            .font(font_style(10.5, 580.0))
                            .color(fg)
                            .grow(1.0),
                    )
                    .child(keycap_pill("N", false)),
            )
            .child(rig_row)
            .child(
                text(active_rig.hint())
                    .key("showcase-rig-hint")
                    .font(font_style(9.2, 440.0))
                    .color(fg_muted),
            )
            .child(el().w_full().h(1.0).fill(subtle_border))
            .child(postfx_toggle_row(
                "showcase-toggle-splats",
                "Gaussian Splat Pass",
                "Oriented ellipses vs. point preview [G]",
                gaussians,
                |s: &mut AppState| s.toggle_splat_mode(),
            ))
            .child(inspector_row(
                "showcase-lettering",
                "Lettering",
                lettering.to_string(),
                showcase.has_typography(),
            )),
    )
}

#[cfg(test)]
mod tests {
    use rune::{Env, Mods, Runtime};

    use super::*;
    use crate::{on_key, view};

    fn runtime() -> Runtime<AppState> {
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(AppState::default(), view, (1408.0, 768.0), env);
        rt.on_key = Some(on_key);
        rt.frame(0.0);
        rt
    }

    fn press(rt: &mut Runtime<AppState>, key: &str) {
        rt.key(KeyEvent {
            key: Key::Text(key.into()),
            mods: Mods::default(),
        });
        rt.frame(1.0 / 60.0);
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
    fn key_7_and_the_tab_open_the_showcase_with_its_card() {
        let mut rt = runtime();
        assert!(rt.find("showcase-card").is_none());
        press(&mut rt, "7");
        assert_eq!(rt.state.scene, SceneKind::Showcase);
        assert!(rt.find("showcase-card").is_some());

        click(&mut rt, "tab-sculpture");
        assert!(rt.find("showcase-card").is_none());
        click(&mut rt, "tab-showcase");
        assert_eq!(rt.state.scene, SceneKind::Showcase);
    }

    #[test]
    fn rig_pills_and_n_switch_the_rig_that_gestures_drive() {
        let mut rt = runtime();
        press(&mut rt, "7");
        settle(&mut rt);
        let home = rt.state.camera(1.6).view_matrix();
        let orbit_yaw = rt.state.rig.yaw.target;

        click(&mut rt, "showcase-rig-fly");
        assert_eq!(rt.state.showcase.rigs.kind(), RigKind::Fly);
        rt.state.orbit_drag(120.0, 0.0);
        settle(&mut rt);
        assert!(
            !rt.state.camera(1.6).view_matrix().abs_diff_eq(home, 1e-3),
            "the drag turned the fly rig"
        );
        assert_eq!(
            rt.state.rig.yaw.target.to_bits(),
            orbit_yaw.to_bits(),
            "the orbit camera stayed out of it"
        );

        // Fly is last in the order, so `N` wraps to the orbit camera, back at home.
        press(&mut rt, "n");
        assert_eq!(rt.state.showcase.rigs.kind(), RigKind::Orbit);
        settle(&mut rt);
        assert!(rt.state.camera(1.6).view_matrix().abs_diff_eq(home, 1e-3));
    }

    #[test]
    fn showcase_stops_animating_once_its_rig_settles() {
        let mut rt = runtime();
        press(&mut rt, "7");
        settle(&mut rt);
        assert!(!rt.state.is_moving(), "an untouched showcase is at rest");

        for kind in [RigKind::Map, RigKind::Arcball, RigKind::Fly] {
            rt.state.select_rig(kind);
            rt.state.zoom_wheel(0.8);
            assert!(rt.state.is_moving(), "{kind:?} reacts to the wheel");
            settle(&mut rt);
            assert!(!rt.state.is_moving(), "{kind:?} comes back to rest");
        }
    }

    #[test]
    fn g_swaps_the_splat_pass_for_the_point_preview_only_in_the_showcase() {
        let mut rt = runtime();
        assert_eq!(rt.state.showcase.splat_mode(), SplatMode::Gaussians);
        press(&mut rt, "g");
        assert_eq!(rt.state.showcase.splat_mode(), SplatMode::Gaussians);

        press(&mut rt, "7");
        press(&mut rt, "g");
        assert_eq!(rt.state.showcase.splat_mode(), SplatMode::Points);
        click(&mut rt, "showcase-toggle-splats");
        assert_eq!(rt.state.showcase.splat_mode(), SplatMode::Gaussians);
    }
}
