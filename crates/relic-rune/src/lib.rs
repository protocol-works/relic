//! # relic-rune
//!
//! First-class, modifier-based integration between [Relic](https://github.com/protocol-works/relic)
//! 3D scenes and [Rune](https://github.com/anomalyco/rune) desktop UIs.
//!
//! Upgrade any standard Rune application to `4×` MSAA + HDR 3D with two modifiers —
//! [`.with_relic()`](RelicAppExt::with_relic) on [`rune::App`] and
//! [`.with_scene3d(key, build)`](RelicElExt::with_scene3d) (or [`canvas3d`]) inside your single
//! `view()` function:
//!
//! ```no_run
//! use relic_rune::prelude::*;
//!
//! #[derive(Default)]
//! struct AppState {
//!     selected: usize,
//! }
//!
//! fn view(_s: &AppState, _cx: &mut Cx<AppState>) -> El {
//!     el().w_full()
//!         .h_full()
//!         .with_scene3d("main", |s: &AppState, cx| {
//!             let t = cx.time();
//!             scene3d()
//!                 .environment_preset(EnvPreset::StudioSoftbox)
//!                 .orbit(Vec3::ZERO, 5.5)
//!                 .child(
//!                     mesh3d("orb", SphereGeometry::new(0.8, 48), StandardMaterial::gold())
//!                         .rotation_y(t)
//!                         .outlined(s.selected == 1)
//!                         .on_click(|s: &mut AppState, _| s.selected ^= 1),
//!                 )
//!         })
//! }
//!
//! fn main() {
//!     App::new(AppSpec::new("Relic × Rune", (1280.0, 720.0), AppState::default, view))
//!         .with_relic()
//!         .run();
//! }
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod compositor;
mod elements;
mod mailbox;

pub use compositor::{RelicAppExt, RelicCompositor, RelicConfig, RelicFrame, eval_relic_frame};
pub use elements::{
    Canvas3d, DEFAULT_CLICK_DRAG_THRESHOLD_PX, DEFAULT_ORBIT_SENSITIVITY,
    DEFAULT_ZOOM_WHEEL_SENSITIVITY, RelicElExt, ViewportSlot, anchor_pin, canvas3d, occlude_orbit,
    occlude_orbit_and_hover, rune_srgb_color, viewport_slot,
};
pub use mailbox::{scene_anchor, scene_is_hovered, scene_stats, scene_window_anchor};
pub use relic;
pub use rune;

/// Single-import prelude combining `relic::prelude::*` (`El3d`, `EnvPreset`, `scene3d`, `mesh3d`,
/// `group3d`, `StandardMaterial`, `PhysicalMaterial`, `Geometry`, `Vec3`, ...), core Rune UI
/// builders (`App`, `AppSpec`, `Cx`, `El`, `col`, `row`, `el`, `text`, `Color`, `Cursor`, ...), and
/// `relic-rune`'s modifiers and HUD helpers (`RelicAppExt`, `RelicElExt`, `Canvas3d`, `canvas3d`,
/// `occlude_orbit`, `anchor_pin`, `scene_anchor`, `rune_srgb_color`).
pub mod prelude {
    pub use crate::{
        Canvas3d, RelicAppExt, RelicCompositor, RelicConfig, RelicElExt, RelicFrame, ViewportSlot,
        anchor_pin, canvas3d, eval_relic_frame, occlude_orbit, occlude_orbit_and_hover,
        rune_srgb_color, scene_anchor, scene_is_hovered, scene_stats, scene_window_anchor,
        viewport_slot,
    };
    pub use relic::prelude::*;
    pub use rune::{
        App, AppSpec, Color, Cursor, Cx, El, Env, Key, KeyEvent, Mods, Runtime, Shadow, col, el,
        row, text,
    };
}

#[cfg(test)]
mod tests {
    use super::prelude::*;
    use crate::DEFAULT_ORBIT_SENSITIVITY;
    use rune::compose::Compositor;

    #[derive(Default)]
    struct TestApp {
        clicks: usize,
        selected: Option<usize>,
        hover_enters: usize,
        hover_leaves: usize,
        bg_clicks: usize,
        hud_presses: usize,
    }

    fn declarative_ui(s: &TestApp, _cx: &mut Cx<TestApp>) -> El {
        let mut root = canvas3d("main", |s: &TestApp, _cx| {
            scene3d()
                .environment_preset(EnvPreset::StudioSoftbox)
                .orbit(Vec3::ZERO, 6.0)
                .on_background_click(|s: &mut TestApp, _ray| s.bg_clicks += 1)
                .child(
                    group3d("cluster")
                        .on_click(|s: &mut TestApp, _ev| {
                            s.clicks += 10;
                        })
                        .child(
                            mesh3d(
                                ("orb", 0),
                                SphereGeometry::new(0.85, 32),
                                StandardMaterial::gold(),
                            )
                            .xyz(-1.4, 0.0, 0.0)
                            .outlined(s.selected == Some(0))
                            .on_hover_enter(|s: &mut TestApp, _| s.hover_enters += 1)
                            .on_hover_leave(|s: &mut TestApp| s.hover_leaves += 1)
                            .on_click(|s: &mut TestApp, _| {
                                s.clicks += 1;
                                s.selected = Some(0);
                            }),
                        )
                        .child(
                            mesh3d(
                                ("orb", 1),
                                SphereGeometry::new(0.85, 32),
                                StandardMaterial::obsidian(),
                            )
                            .xyz(1.4, 0.0, 0.0),
                        ),
                )
        })
        .key("main-3d");

        if let Some(sel) = s.selected
            && let Some(pin) = anchor_pin(
                scene_anchor("main", ("orb", sel), Vec3::new(0.0, 1.0, 0.0)),
                [-24.0, -18.0],
                |_proj| {
                    row()
                        .key("selected-anchor-badge")
                        .px(8.0)
                        .py(4.0)
                        .child(text(format!("Orb #{sel}")))
                },
            )
        {
            root = root.child(pin);
        }

        // Floating 2D glass HUD card in top-right corner protected by `occlude_orbit`.
        let hud_card = occlude_orbit(
            col()
                .key("floating-hud-card")
                .absolute(560.0, 20.0)
                .size(220.0, 140.0)
                .fill(rune_srgb_color(0x090b10, 0.88))
                .child(
                    row()
                        .key("hud-btn")
                        .size(120.0, 32.0)
                        .on_press(|s: &mut TestApp| s.hud_presses += 1)
                        .child(text("Action")),
                ),
        );

        root.child(hud_card).into_el()
    }

    #[test]
    fn declarative_scene3d_click_bubbling_hover_cursor_orbit_occlusion_and_anchors() {
        let mut rt = Runtime::new(
            TestApp::default(),
            declarative_ui,
            (800.0, 600.0),
            Env::new(true, 2.0),
        );
        let mut comp = RelicCompositor::<TestApp>::new();
        comp.step_headless(&mut rt, 0.0);

        // Static scene that did not call `cx.time()` rests when camera is settled.
        assert!(!comp.animating());

        let cam = comp.slot_camera("main").unwrap_or_else(|| unreachable!());
        let left_proj = cam
            .project_to_screen(Vec3::new(-1.4, 0.0, 0.0), 800.0, 600.0)
            .unwrap_or([0.0, 0.0]);
        let right_proj = cam
            .project_to_screen(Vec3::new(1.4, 0.0, 0.0), 800.0, 600.0)
            .unwrap_or([0.0, 0.0]);

        // 1. Hovering Orb #0 fires `on_hover_enter`, marks `scene_is_hovered`, and switches cursor.
        rt.pointer_move(left_proj[0], left_proj[1]);
        comp.step_headless(&mut rt, 1.0 / 60.0);
        assert_eq!(rt.state.hover_enters, 1);
        assert_eq!(rt.state.hover_leaves, 0);
        assert!(scene_is_hovered("main", ("orb", 0)));
        assert!(scene_is_hovered("main", "cluster"));
        assert_eq!(rt.cursor(), Cursor::Pointer);

        // 2. Clicking Orb #0 fires leaf `.on_click`, updates state, and mounts 2D `anchor_pin` badge!
        rt.pointer_down(left_proj[0], left_proj[1]);
        rt.pointer_up(left_proj[0], left_proj[1]);
        comp.step_headless(&mut rt, 1.0 / 60.0);
        assert_eq!(rt.state.clicks, 1);
        assert_eq!(rt.state.selected, Some(0));
        assert!(
            rt.find("selected-anchor-badge").is_some(),
            "2D anchor badge mounted above selected 3D orb in the same frame"
        );
        let badge_rect = rt
            .presented("selected-anchor-badge")
            .map(|(r, _)| r)
            .unwrap_or([0.0; 4]);
        let expected_anchor = scene_anchor("main", ("orb", 0), Vec3::new(0.0, 1.0, 0.0))
            .unwrap_or_else(|| unreachable!());
        assert!((badge_rect[0] - (expected_anchor.screen[0] - 24.0)).abs() < 1.5);
        assert!((badge_rect[1] - (expected_anchor.screen[1] - 18.0)).abs() < 1.5);

        // 3. Clicking Orb #1 (which has no leaf `.on_click`) bubbles up to `group3d("cluster")`!
        rt.pointer_move(right_proj[0], right_proj[1]);
        rt.pointer_down(right_proj[0], right_proj[1]);
        rt.pointer_up(right_proj[0], right_proj[1]);
        comp.step_headless(&mut rt, 1.0 / 60.0);
        assert_eq!(
            rt.state.hover_leaves, 1,
            "leaving Orb #0 fired on_hover_leave"
        );
        assert_eq!(
            rt.state.clicks, 11,
            "click on Orb #1 bubbled to parent group3d"
        );

        // 4. Clicking empty background space fires `.on_background_click`.
        rt.pointer_move(12.0, 580.0);
        rt.pointer_down(12.0, 580.0);
        rt.pointer_up(12.0, 580.0);
        comp.step_headless(&mut rt, 1.0 / 60.0);
        assert_eq!(rt.state.bg_clicks, 1);
        assert_eq!(rt.cursor(), Cursor::Grab);

        // 5. Dragging 100px across the 3D viewport orbits `SpringCamera` linearly without clicking!
        let clicks_before_drag = rt.state.clicks;
        let bg_before_drag = rt.state.bg_clicks;
        let yaw_before = comp
            .slot_orbit_rig("main")
            .map_or(0.0, |rig| rig.yaw.target);
        rt.pointer_down(300.0, 300.0);
        comp.step_headless(&mut rt, 1.0 / 60.0);
        for step in 1..=5 {
            rt.pointer_move(300.0 + step as f32 * 20.0, 300.0);
            comp.step_headless(&mut rt, 1.0 / 60.0);
        }
        rt.pointer_up(400.0, 300.0);
        comp.step_headless(&mut rt, 1.0 / 60.0);

        let yaw_after = comp
            .slot_orbit_rig("main")
            .map_or(0.0, |rig| rig.yaw.target);
        let expected_yaw = yaw_before - 100.0 * DEFAULT_ORBIT_SENSITIVITY;
        assert!(
            (yaw_after - expected_yaw).abs() < 1e-4,
            "expected linear yaw target {expected_yaw}, got {yaw_after}"
        );
        assert_eq!(rt.state.clicks, clicks_before_drag);
        assert_eq!(rt.state.bg_clicks, bg_before_drag);
        assert!(
            comp.animating(),
            "damped SpringCamera keeps compositor animating until spring settles"
        );

        // 6. Dragging over the `occlude_orbit` floating HUD card does NOT orbit the 3D camera!
        let yaw_hud_before = comp
            .slot_orbit_rig("main")
            .map_or(0.0, |rig| rig.yaw.target);
        rt.pointer_move(650.0, 110.0);
        rt.pointer_down(650.0, 110.0);
        rt.pointer_move(730.0, 110.0);
        rt.pointer_up(730.0, 110.0);
        comp.step_headless(&mut rt, 1.0 / 60.0);
        let yaw_hud_after = comp
            .slot_orbit_rig("main")
            .map_or(0.0, |rig| rig.yaw.target);
        assert!(
            (yaw_hud_after - yaw_hud_before).abs() < 1e-6,
            "occlude_orbit must block 3D camera orbit drags behind floating 2D HUD cards"
        );

        // 2D button inside the occluded HUD card remains clickable!
        let btn_center = rt.find("hud-btn").unwrap_or((600.0, 35.0));
        rt.pointer_down(btn_center.0, btn_center.1);
        rt.pointer_up(btn_center.0, btn_center.1);
        comp.step_headless(&mut rt, 1.0 / 60.0);
        assert_eq!(rt.state.hud_presses, 1);
    }

    #[test]
    fn multi_slot_with_scene3d_split_panes_and_cx_time_liveness() {
        fn split_view(_s: &(), _cx: &mut Cx<()>) -> El {
            row()
                .w_full()
                .h_full()
                .child(
                    el().grow(1.0)
                        .h_full()
                        .with_scene3d("left-static", |_: &(), _cx| {
                            scene3d().child(mesh3d(
                                "cube",
                                BoxGeometry::cube(1.0),
                                StandardMaterial::gold(),
                            ))
                        })
                        .orbit(Vec3::ZERO, 4.0),
                )
                .child(
                    el().grow(1.0)
                        .h_full()
                        .with_scene3d("right-animated", |_: &(), cx| {
                            let t = cx.time();
                            scene3d().orbit(Vec3::new(0.0, 0.5, 0.0), 5.0).child(
                                mesh3d(
                                    "spinner",
                                    BoxGeometry::cube(1.0),
                                    StandardMaterial::obsidian(),
                                )
                                .rotation_y(t),
                            )
                        }),
                )
        }

        let mut rt = Runtime::new((), split_view, (1000.0, 500.0), Env::new(true, 1.0));
        let mut comp = RelicCompositor::<()>::new();
        comp.step_headless(&mut rt, 0.25);

        assert!(
            comp.animating(),
            "right-animated calling cx.time() keeps display link animating"
        );
        let left_local = scene_anchor("left-static", "cube", Vec3::ZERO);
        let right_local = scene_anchor("right-animated", "spinner", Vec3::ZERO);
        let right_win = scene_window_anchor("right-animated", "spinner", Vec3::ZERO);
        assert!(left_local.is_some());
        assert!(right_local.is_some());
        assert!(right_win.is_some());
        if let (Some(rl), Some(rw)) = (right_local, right_win) {
            assert!(
                (rw.screen[0] - (rl.screen[0] + 500.0)).abs() < 1.0,
                "window anchor offsets right split-pane by +500pt: local={:?}, window={:?}",
                rl.screen,
                rw.screen
            );
        }
    }

    #[test]
    fn dynamic_orbit_target_fly_to_and_on_tick_hook_advance_smoothly() {
        #[derive(Default)]
        struct FlyState {
            ticks: u32,
            focus_x: f32,
        }

        fn fly_view(s: &FlyState, _cx: &mut Cx<FlyState>) -> El {
            let fx = s.focus_x;
            el().w_full()
                .h_full()
                .with_scene3d("fly-slot", move |_: &FlyState, _cx| {
                    scene3d().orbit(Vec3::new(fx, 0.0, 0.0), 5.0).child(mesh3d(
                        "target",
                        SphereGeometry::new(0.5, 24),
                        StandardMaterial::gold(),
                    ))
                })
        }

        let mut rt = Runtime::new(
            FlyState::default(),
            fly_view,
            (640.0, 480.0),
            Env::new(true, 1.0),
        );
        let cfg = RelicConfig::<FlyState>::new().on_tick(|s, _dt| s.ticks += 1);
        let mut comp = RelicCompositor::with_config(cfg);
        comp.step_headless(&mut rt, 0.0);
        assert_eq!(rt.state.ticks, 1);
        assert!(!comp.animating());

        // Mutating the authored `.orbit(target, distance)` triggers a smooth damped `fly_to`!
        rt.state.focus_x = 3.0;
        rt.invalidate();
        comp.step_headless(&mut rt, 1.0 / 60.0);
        assert!(comp.animating(), "SpringCamera fly_to keeps slot animating");
        let target_x = comp
            .slot_orbit_rig("fly-slot")
            .map_or(0.0, |rig| rig.focus.target.x);
        assert!((target_x - 3.0).abs() < 1e-5);
    }

    #[test]
    fn app_headless_relic_runtime_and_drag_return_to_origin_suppresses_false_click() {
        #[derive(Default)]
        struct DragApp {
            clicks: usize,
            gizmo_active: bool,
            gizmo_moves: usize,
            gizmo_ends: usize,
            orbit_dx: f32,
        }

        fn drag_view(_s: &DragApp, _cx: &mut Cx<DragApp>) -> El {
            row()
                .w_full()
                .h_full()
                .child(
                    el().w(400.0)
                        .h(400.0)
                        .with_scene3d("decl-drag", |_: &DragApp, _cx| {
                            scene3d().orbit(Vec3::ZERO, 5.0).child(
                                mesh3d(
                                    "orb",
                                    SphereGeometry::new(0.8, 24),
                                    StandardMaterial::gold(),
                                )
                                .on_click(|s: &mut DragApp, _| s.clicks += 1),
                            )
                        }),
                )
                .child(
                    viewport_slot::<DragApp>(7)
                        .key("gizmo-slot")
                        .size(400.0, 400.0)
                        .gizmo_interceptor(
                            |s, x, _y, _w, _h| {
                                if x < 100.0 {
                                    s.gizmo_active = true;
                                    true
                                } else {
                                    false
                                }
                            },
                            |s, _x, _y, _w, _h| s.gizmo_moves += 1,
                            |s| {
                                s.gizmo_active = false;
                                s.gizmo_ends += 1;
                            },
                        )
                        .on_orbit_drag(|s, dx, _dy| s.orbit_dx += dx)
                        .on_click_local(|s, _x, _y, _w, _h| s.clicks += 100)
                        .build(),
                )
        }

        let (mut rt, mut comp) = App::new(AppSpec::new(
            "Headless Relic Test",
            (800.0, 400.0),
            DragApp::default,
            drag_view,
        ))
        .headless_relic_runtime((800.0, 400.0), Env::new(true, 1.0));
        comp.step_headless(&mut rt, 0.0);

        // 1. Dragging out 40pt past `DEFAULT_CLICK_DRAG_THRESHOLD_PX` and returning to the exact
        //    starting pixel transitions `PrimaryPress -> Orbit` and must NOT fire a 3D click.
        rt.pointer_down(200.0, 200.0);
        comp.step_headless(&mut rt, 1.0 / 60.0);
        rt.pointer_move(240.0, 200.0);
        comp.step_headless(&mut rt, 1.0 / 60.0);
        rt.pointer_move(200.0, 200.0);
        comp.step_headless(&mut rt, 1.0 / 60.0);
        rt.pointer_up(200.0, 200.0);
        comp.step_headless(&mut rt, 1.0 / 60.0);
        assert_eq!(rt.state.clicks, 0);

        // 2. Gizmo claim on `viewport_slot(7)` suppresses orbit and click across the gesture.
        rt.pointer_down(450.0, 200.0);
        comp.step_headless(&mut rt, 1.0 / 60.0);
        assert!(rt.state.gizmo_active);
        rt.pointer_move(452.0, 200.0);
        comp.step_headless(&mut rt, 1.0 / 60.0);
        rt.pointer_up(452.0, 200.0);
        comp.step_headless(&mut rt, 1.0 / 60.0);
        assert!(!rt.state.gizmo_active);
        assert_eq!(rt.state.gizmo_moves, 1);
        assert_eq!(rt.state.gizmo_ends, 1);
        assert_eq!(rt.state.orbit_dx, 0.0);
        assert_eq!(rt.state.clicks, 0);
    }
}
