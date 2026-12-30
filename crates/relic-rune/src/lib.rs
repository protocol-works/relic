//! # relic-rune
//!
//! First-class, modifier-based integration between [Relic](https://github.com/protocol-works/relic)
//! zero-allocation retained keyed 3D scenes and [Rune](https://github.com/anomalyco/rune) desktop UIs.
//!
//! Upgrade any standard Rune application to `4×` MSAA + HDR 3D with two modifiers —
//! [`.with_relic()`](RelicAppExt::with_relic) on [`rune::App`] and
//! [`.with_scene3d(key, |v| ...)`](RelicElExt::with_scene3d) (or [`canvas3d`]) inside your single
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
//!         .with_scene3d("main", |v: Scene3d<AppState>| {
//!             v.orbit(Vec3::ZERO, 5.5)
//!                 .init(|cx| {
//!                     cx.set_environment_preset(EnvPreset::StudioSoftbox);
//!                     cx.upsert_mesh("orb", SphereGeometry::new(0.8, 48), StandardMaterial::gold());
//!                 })
//!                 .sync(|s, cx| {
//!                     let t = cx.time();
//!                     if let Some(mut orb) = cx.node("orb") {
//!                         orb.set_rotation_y(t).set_outlined(s.selected == 1);
//!                     }
//!                 })
//!                 .on_click(|s, hit| {
//!                     if hit.is_key("orb") {
//!                         s.selected ^= 1;
//!                     }
//!                 })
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
#![warn(clippy::expect_used, clippy::panic)]

mod compositor;
mod elements;
mod mailbox;
pub mod perf;

pub use compositor::{RelicAppExt, RelicCompositor, RelicConfig, RelicFrame, eval_relic_frame};
pub use elements::{
    Canvas3d, DEFAULT_CLICK_DRAG_THRESHOLD_PX, DEFAULT_ORBIT_SENSITIVITY,
    DEFAULT_ZOOM_WHEEL_SENSITIVITY, RelicElExt, Scene3d, ViewportSlot, anchor_pin, canvas3d,
    occlude_orbit, occlude_orbit_and_hover, rune_srgb_color, viewport_slot,
};
pub use mailbox::{
    scene_anchor, scene_is_hovered, scene_perf, scene_stats, scene_window_anchor,
    set_scene_gpu_timing_mode,
};
pub use perf::{
    CpuPhaseBreakdown, FrameTrace, GpuPassBucket, GpuPassSample, GpuTimingMode,
    INLINE_LABEL_CAPACITY, InlineLabel, MAX_PERF_TOP_PASSES, PERF_TRACE_ENABLED, SlotPerfSnapshot,
    StallSummary, TraceCategory, TraceEvent,
};
pub use relic;
pub use rune;

/// Single-import prelude combining `relic::prelude::*` (`Scene`, `SceneHost`, `Cx3d`, `NodeMut`,
/// `Key3d`, `HitEvent`, `EnvPreset`, `StandardMaterial`, `PhysicalMaterial`, `Geometry`, `Vec3`,
/// ...), core Rune UI builders (`App`, `AppSpec`, `Cx`, `El`, `col`, `row`, `el`, `text`, `Color`,
/// `Cursor`, ...), and `relic-rune`'s modifiers and HUD helpers (`RelicAppExt`, `RelicElExt`,
/// `Scene3d`, `Canvas3d`, `canvas3d`, `occlude_orbit`, `anchor_pin`, `scene_anchor`,
/// `rune_srgb_color`, `SlotPerfSnapshot`).
pub mod prelude {
    pub use crate::{
        Canvas3d, CpuPhaseBreakdown, FrameTrace, GpuPassBucket, GpuPassSample, GpuTimingMode,
        INLINE_LABEL_CAPACITY, InlineLabel, MAX_PERF_TOP_PASSES, PERF_TRACE_ENABLED, RelicAppExt,
        RelicCompositor, RelicConfig, RelicElExt, RelicFrame, Scene3d, SlotPerfSnapshot,
        StallSummary, TraceCategory, TraceEvent, ViewportSlot, anchor_pin, canvas3d,
        eval_relic_frame, occlude_orbit, occlude_orbit_and_hover, rune_srgb_color, scene_anchor,
        scene_is_hovered, scene_perf, scene_stats, scene_window_anchor, set_scene_gpu_timing_mode,
        viewport_slot,
    };
    pub use relic::prelude::*;
    pub use rune::{
        App, AppSpec, Color, Cursor, Cx, El, Env, Key, KeyEvent, Mods, Runtime, Shadow, col, el,
        row, text,
    };
}

#[cfg(test)]
mod audit_tests;
#[cfg(test)]
mod perf_tests;
#[cfg(test)]
mod taa_tests;

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::rc::Rc;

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

    fn retained_ui(s: &TestApp, _cx: &mut Cx<TestApp>) -> El {
        let mut root = canvas3d::<TestApp>("main")
            .orbit(Vec3::ZERO, 6.0)
            .init(|cx| {
                cx.set_environment_preset(EnvPreset::StudioSoftbox);
                cx.upsert_group("cluster", Transform::IDENTITY);
                cx.upsert_mesh_in(
                    "cluster",
                    ("orb", 0),
                    SphereGeometry::new(0.85, 32),
                    StandardMaterial::gold(),
                )
                .set_xyz(-1.4, 0.0, 0.0);
                cx.upsert_mesh_in(
                    "cluster",
                    ("orb", 1),
                    SphereGeometry::new(0.85, 32),
                    StandardMaterial::obsidian(),
                )
                .set_xyz(1.4, 0.0, 0.0);
            })
            .sync(|s, cx| {
                if let Some(mut orb0) = cx.node(("orb", 0)) {
                    orb0.set_outlined(s.selected == Some(0));
                }
            })
            .on_background_click(|s, _ray| s.bg_clicks += 1)
            .on_hover_change(|s, ev| match ev {
                Some(hit) if hit.is_key(("orb", 0)) => s.hover_enters += 1,
                _ => {
                    if s.hover_enters > s.hover_leaves {
                        s.hover_leaves += 1;
                    }
                }
            })
            .on_click(|s, hit| {
                if hit.is_key(("orb", 0)) {
                    s.clicks += 1;
                    s.selected = Some(0);
                } else if hit.has_ancestor("cluster") {
                    s.clicks += 10;
                }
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
    fn retained_scene3d_click_delegation_hover_cursor_orbit_occlusion_and_anchors() {
        let mut rt = Runtime::new(
            TestApp::default(),
            retained_ui,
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

        // 1. Hovering Orb #0 fires `on_hover_change`, marks `scene_is_hovered`, and switches cursor.
        rt.pointer_move(left_proj[0], left_proj[1]);
        comp.step_headless(&mut rt, 1.0 / 60.0);
        assert_eq!(rt.state.hover_enters, 1);
        assert_eq!(rt.state.hover_leaves, 0);
        assert!(scene_is_hovered("main", ("orb", 0)));
        assert!(scene_is_hovered("main", "cluster"));
        assert_eq!(rt.cursor(), Cursor::Pointer);

        // 2. Clicking Orb #0 fires `.on_click`, updates state, and mounts 2D `anchor_pin` badge!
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

        // 3. Clicking Orb #1 delegates to `cluster` ancestor check in key-delegated `.on_click`!
        rt.pointer_move(right_proj[0], right_proj[1]);
        rt.pointer_down(right_proj[0], right_proj[1]);
        rt.pointer_up(right_proj[0], right_proj[1]);
        comp.step_headless(&mut rt, 1.0 / 60.0);
        assert_eq!(
            rt.state.hover_leaves, 1,
            "leaving Orb #0 fired on_hover_change"
        );
        assert_eq!(
            rt.state.clicks, 11,
            "click on Orb #1 matched ancestor key `cluster`"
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
    fn orbit_inertia_and_dead_air_pointer_move_skip_sync_and_ui_rebuilds() {
        struct Counters {
            view_runs: Rc<Cell<usize>>,
            init_runs: Rc<Cell<usize>>,
            sync_runs: Rc<Cell<usize>>,
            clicks: usize,
        }

        let view_runs = Rc::new(Cell::new(0));
        let init_runs = Rc::new(Cell::new(0));
        let sync_runs = Rc::new(Cell::new(0));

        let state = Counters {
            view_runs: Rc::clone(&view_runs),
            init_runs: Rc::clone(&init_runs),
            sync_runs: Rc::clone(&sync_runs),
            clicks: 0,
        };

        fn perf_view(s: &Counters, _cx: &mut Cx<Counters>) -> El {
            s.view_runs.set(s.view_runs.get() + 1);
            let init_c = Rc::clone(&s.init_runs);
            let sync_c = Rc::clone(&s.sync_runs);
            el().w_full()
                .h_full()
                .with_scene3d("perf-slot", move |v: Scene3d<Counters>| {
                    v.orbit(Vec3::ZERO, 6.0)
                        .init(move |cx| {
                            init_c.set(init_c.get() + 1);
                            cx.upsert_mesh(
                                "orb",
                                SphereGeometry::new(0.8, 24),
                                StandardMaterial::gold(),
                            );
                        })
                        .sync(move |st, cx| {
                            sync_c.set(sync_c.get() + 1);
                            if let Some(mut orb) = cx.node("orb") {
                                orb.set_outlined(st.clicks > 0);
                            }
                        })
                        .on_click(|st, hit| {
                            if hit.is_key("orb") {
                                st.clicks += 1;
                            }
                        })
                })
        }

        let mut rt = Runtime::new(state, perf_view, (800.0, 600.0), Env::new(true, 1.0));
        // Disable Rune's debug-only periodic `live_only` self-check so commit counts match release.
        rt.check_live_only(false);
        let mut comp = RelicCompositor::<Counters>::new();
        comp.step_headless(&mut rt, 0.0);

        assert_eq!(init_runs.get(), 1, ".init runs exactly once on mount");
        assert_eq!(sync_runs.get(), 1, ".sync runs once on mount");
        assert!(!comp.animating());

        let views_after_mount = view_runs.get();

        // 1. Dead-air PointerMove without any hover observer must NOT invoke `.sync` or rebuild 2D UI.
        for i in 0..10 {
            rt.pointer_move(40.0 + i as f32 * 5.0, 40.0);
            comp.step_headless(&mut rt, 1.0 / 60.0);
        }
        assert_eq!(init_runs.get(), 1);
        assert_eq!(
            sync_runs.get(),
            1,
            "PointerMove with no hover observer must not invoke .sync"
        );
        assert_eq!(
            view_runs.get(),
            views_after_mount,
            "PointerMove with no hover observer must not re-layout 2D UI"
        );

        // 2. Orbit drag + 20 damped camera inertia coast frames must NEVER call `.init`, `.sync`,
        //    or re-evaluate Rune's 2D `view()`!
        rt.pointer_down(200.0, 200.0);
        comp.step_headless(&mut rt, 1.0 / 60.0);
        for step in 1..=5 {
            rt.pointer_move(200.0 + step as f32 * 18.0, 200.0);
            comp.step_headless(&mut rt, 1.0 / 60.0);
        }
        rt.pointer_up(290.0, 200.0);
        comp.step_headless(&mut rt, 1.0 / 60.0);
        assert!(comp.animating(), "orbit inertia is active");
        for _ in 0..20 {
            comp.step_headless(&mut rt, 1.0 / 60.0);
        }
        assert_eq!(init_runs.get(), 1);
        assert_eq!(
            sync_runs.get(),
            1,
            "pure orbit drag + inertia frames must invoke .sync 0 times"
        );
        assert_eq!(
            view_runs.get(),
            views_after_mount,
            "pure orbit drag + inertia without 2D anchors must not rebuild Rune UI"
        );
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
                        .with_scene3d("left-static", |v: Scene3d<()>| {
                            v.orbit(Vec3::ZERO, 4.0).init(|cx| {
                                cx.upsert_mesh(
                                    "cube",
                                    BoxGeometry::cube(1.0),
                                    StandardMaterial::gold(),
                                );
                            })
                        }),
                )
                .child(
                    el().grow(1.0)
                        .h_full()
                        .with_scene3d("right-animated", |v: Scene3d<()>| {
                            v.orbit(Vec3::new(0.0, 0.5, 0.0), 5.0)
                                .init(|cx| {
                                    cx.upsert_mesh(
                                        "spinner",
                                        BoxGeometry::cube(1.0),
                                        StandardMaterial::obsidian(),
                                    );
                                })
                                .sync(|_, cx| {
                                    let t = cx.time();
                                    if let Some(mut spinner) = cx.node("spinner") {
                                        spinner.set_rotation_y(t);
                                    }
                                })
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
                .with_scene3d("fly-slot", move |v: Scene3d<FlyState>| {
                    v.orbit(Vec3::new(fx, 0.0, 0.0), 5.0).init(|cx| {
                        cx.upsert_mesh(
                            "target",
                            SphereGeometry::new(0.5, 24),
                            StandardMaterial::gold(),
                        );
                    })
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
                        .with_scene3d("decl-drag", |v: Scene3d<DragApp>| {
                            v.orbit(Vec3::ZERO, 5.0)
                                .init(|cx| {
                                    cx.upsert_mesh(
                                        "orb",
                                        SphereGeometry::new(0.8, 24),
                                        StandardMaterial::gold(),
                                    );
                                })
                                .on_click(|s, hit| {
                                    if hit.is_key("orb") {
                                        s.clicks += 1;
                                    }
                                })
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

    #[test]
    fn bgra_swapchain_offscreen_layer_renders_non_black_frame0() {
        use rune::compose::Frame;
        use rune::render::{Gpu, Renderer};
        use rune::wgpu;

        #[derive(Default)]
        struct LayerApp;

        fn layer_view(_s: &LayerApp, _cx: &mut Cx<LayerApp>) -> El {
            // `opacity(0.95)` forces Rune to composite the subtree through `ui.layer_format()`
            // (`Rgba8UnormSrgb`), which differs from macOS Metal's `Bgra8UnormSrgb` swapchain.
            el().w_full().h_full().opacity(0.95).with_scene3d(
                "layer-orb",
                |v: Scene3d<LayerApp>| {
                    v.orbit(Vec3::ZERO, 3.6).init(|cx| {
                        cx.set_background(0x050608);
                        cx.set_ambient_light(AmbientLight::new(0xffffff, 1.2));
                        cx.set_directional_light(DirectionalLight::new(
                            Vec3::new(0.4, 0.7, 1.0),
                            2.5,
                        ));
                        cx.upsert_mesh(
                            "orb",
                            SphereGeometry::new(1.1, 32),
                            StandardMaterial::dielectric([0.95, 0.85, 0.6], 0.35),
                        );
                    })
                },
            )
        }

        let mut comp = RelicCompositor::<LayerApp>::new();
        let Ok(gpu) = Gpu::try_with_features(Gpu::instance(), None, comp.features()) else {
            return;
        };

        let swapchain_fmt = wgpu::TextureFormat::Bgra8UnormSrgb;
        let (w, h) = (320_u32, 240_u32);
        let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-rune-bgra-layer-test"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: swapchain_fmt,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view_tex = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let row_bytes = (w * 4).div_ceil(256) * 256;
        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-rune-bgra-layer-readback"),
            size: u64::from(row_bytes * h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut rt = Runtime::new(
            LayerApp,
            layer_view,
            (w as f32, h as f32),
            Env::new(true, 1.0),
        );
        let mut ui = Renderer::new(&gpu.device, swapchain_fmt);
        ui.attach_text(&mut rt.text.atlas);

        rt.frame(1.0 / 60.0);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let mut frame = Frame {
            device: &gpu.device,
            queue: &gpu.queue,
            encoder: &mut encoder,
            target: &view_tex,
            format: swapchain_fmt,
            size: (w, h),
            dt: 1.0 / 60.0,
            update_ms: 0.0,
            rt: &mut rt,
            ui: &mut ui,
        };
        comp.render(&mut frame);
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row_bytes),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        ui.submit(&gpu.queue, encoder);

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().expect("readback channel").expect("readback map");
        let mapped = slice.get_mapped_range().expect("mapped view");
        let mut lit = 0usize;
        for y in 0..h {
            let row = (y * row_bytes) as usize;
            for x in 0..w {
                let off = row + (x * 4) as usize;
                let (b, g, r) = (mapped[off], mapped[off + 1], mapped[off + 2]);
                if r > 40 || g > 40 || b > 40 {
                    lit += 1;
                }
            }
        }
        drop(mapped);
        readback.unmap();
        assert!(
            lit > 1_000,
            "3D viewport inside an offscreen layer on Bgra8UnormSrgb must render non-black on frame 0 (lit={lit})"
        );
    }

    #[test]
    fn orbit_and_on_tick_camera_changes_sync_anchor_pin_with_zero_frame_lag() {
        #[derive(Default)]
        struct AnchorSyncApp {
            cam_x: f32,
            tick_cam_x: Option<f32>,
        }

        fn anchor_view(s: &AnchorSyncApp, _cx: &mut Cx<AnchorSyncApp>) -> El {
            let mut root =
                el().w_full()
                    .h_full()
                    .with_scene3d("sync-vp", |v: Scene3d<AnchorSyncApp>| {
                        let v = v.init(|cx| {
                            cx.upsert_mesh(
                                "beacon",
                                SphereGeometry::new(0.5, 16),
                                StandardMaterial::gold(),
                            )
                            .set_xyz(0.0, 0.4, 1.5);
                        });
                        if s.tick_cam_x.is_some() {
                            v.sync(|st, cx| {
                                let aspect = cx.aspect();
                                cx.set_camera(Camera::perspective(
                                    Vec3::new(st.cam_x, 0.5, 5.0),
                                    Vec3::ZERO,
                                    Vec3::Y,
                                    45.0_f32.to_radians(),
                                    aspect,
                                    0.1,
                                    100.0,
                                ));
                            })
                        } else {
                            v.orbit(Vec3::ZERO, 5.0)
                        }
                    });

            if let Some(pin) = anchor_pin(
                scene_anchor("sync-vp", "beacon", Vec3::ZERO),
                [-20.0, -10.0],
                |_| el().key("beacon-label").size(40.0, 20.0),
            ) {
                root = root.child(pin);
            }
            root
        }

        // 1. Orbit drag must move the 2D `anchor_pin` on the EXACT same frame (0-frame lag).
        let (mut rt, mut comp) = App::new(AppSpec::new(
            "Anchor Zero-Lag Orbit",
            (800.0, 600.0),
            AnchorSyncApp::default,
            anchor_view,
        ))
        .headless_relic_runtime((800.0, 600.0), Env::new(true, 1.0));

        comp.step_headless(&mut rt, 0.0);
        let initial_anchor = scene_anchor("sync-vp", "beacon", Vec3::ZERO).expect("frame 0 anchor");
        let (initial_rect, _) = rt.presented("beacon-label").expect("frame 0 beacon-label");
        assert!((initial_rect[0] - (initial_anchor.screen[0] - 20.0)).abs() < 0.75);
        assert!((initial_rect[1] - (initial_anchor.screen[1] - 10.0)).abs() < 0.75);

        // Orbit drag horizontally: first move crosses drag threshold, second orbits significantly;
        // on EVERY frame the 2D `anchor_pin` must match Frame N's projection with 0-frame lag.
        rt.pointer_down(400.0, 300.0);
        comp.step_headless(&mut rt, 1.0 / 60.0);
        rt.pointer_move(440.0, 300.0);
        comp.step_headless(&mut rt, 1.0 / 60.0);
        rt.pointer_move(660.0, 300.0);
        comp.step_headless(&mut rt, 1.0 / 30.0);

        let moved_anchor =
            scene_anchor("sync-vp", "beacon", Vec3::ZERO).expect("orbit frame anchor");
        assert!(
            (moved_anchor.screen[0] - initial_anchor.screen[0]).abs() > 5.0,
            "orbit drag must visibly shift projected 2D anchor (before={}, after={})",
            initial_anchor.screen[0],
            moved_anchor.screen[0]
        );
        let (moved_rect, _) = rt
            .presented("beacon-label")
            .expect("orbit frame beacon-label");
        assert!(
            (moved_rect[0] - (moved_anchor.screen[0] - 20.0)).abs() < 0.75
                && (moved_rect[1] - (moved_anchor.screen[1] - 10.0)).abs() < 0.75,
            "2D anchor_pin lagged behind Frame-N orbit projection: rect={moved_rect:?}, expected=[{}, {}]",
            moved_anchor.screen[0] - 20.0,
            moved_anchor.screen[1] - 10.0
        );
        drop((rt, comp));

        // 2. `on_tick` camera change must also update `anchor_pin` on that exact frame (0-frame lag).
        let cfg = RelicConfig::<AnchorSyncApp>::new().on_tick(|st, _dt| {
            if let Some(target_x) = st.tick_cam_x {
                st.cam_x = target_x;
            }
        });
        let mut rt2 = Runtime::new(
            AnchorSyncApp {
                cam_x: 0.0,
                tick_cam_x: Some(0.0),
            },
            anchor_view,
            (800.0, 600.0),
            Env::new(true, 1.0),
        );
        let mut comp2 = RelicCompositor::with_config(cfg);
        comp2.step_headless(&mut rt2, 0.0);
        let before_anchor =
            scene_anchor("sync-vp", "beacon", Vec3::ZERO).expect("initial tick anchor");

        rt2.state.tick_cam_x = Some(2.0);
        comp2.step_headless(&mut rt2, 1.0 / 60.0);
        let after_anchor =
            scene_anchor("sync-vp", "beacon", Vec3::ZERO).expect("moved tick anchor");
        assert!(
            (after_anchor.screen[0] - before_anchor.screen[0]).abs() > 20.0,
            "camera shift must visibly move projected 2D anchor"
        );
        let (after_rect, _) = rt2
            .presented("beacon-label")
            .expect("moved tick beacon-label");
        assert!(
            (after_rect[0] - (after_anchor.screen[0] - 20.0)).abs() < 0.75
                && (after_rect[1] - (after_anchor.screen[1] - 10.0)).abs() < 0.75,
            "2D anchor_pin lagged behind Frame-N on_tick camera shift: rect={after_rect:?}, expected=[{}, {}]",
            after_anchor.screen[0] - 20.0,
            after_anchor.screen[1] - 10.0
        );
    }

    #[test]
    fn compositor_prewarm_hook_and_texture_budget_config_are_opt_in_and_idle_safe() {
        let comp = RelicCompositor::<TestApp>::new();
        assert!(!comp.has_prewarm_hook());
        assert_eq!(comp.pool().texture_budget(), TextureBudget::unlimited());

        let cfg = RelicConfig::<TestApp>::new()
            .texture_budget(TextureBudget::new().with_max_texture_dim(512))
            .on_prewarm(|_state, _frame| {});
        let mut comp2 = RelicCompositor::with_config(cfg);
        assert!(comp2.has_prewarm_hook());
        assert_eq!(
            comp2.pool().texture_budget(),
            TextureBudget::new().with_max_texture_dim(512)
        );
        comp2.clear_prewarm_hook();
        assert!(!comp2.has_prewarm_hook());
        comp2.set_prewarm_hook(|_state, _frame| {});
        assert!(comp2.has_prewarm_hook());

        // Zero-GPU headless step works cleanly with a pre-warm hook registered and rests idle.
        let mut rt = Runtime::new(
            TestApp::default(),
            retained_ui,
            (800.0, 600.0),
            Env::new(true, 1.0),
        );
        comp2.step_headless(&mut rt, 0.0);
        assert!(!comp2.animating());
    }

    #[test]
    fn three_d_only_animation_does_not_rebuild_rune_ui_tree() {
        use std::cell::Cell;
        use std::rc::Rc;

        #[derive(Default)]
        struct AnimApp {
            rebuilds: Rc<Cell<usize>>,
        }

        fn ui(s: &AnimApp, _cx: &mut Cx<AnimApp>) -> El {
            s.rebuilds.set(s.rebuilds.get() + 1);
            rune::col()
                .size(320.0, 240.0)
                .with_scene3d("anim-only", |v| {
                    v.init(|cx| {
                        cx.upsert_mesh("cube", BoxGeometry::cube(1.0), StandardMaterial::gold());
                    })
                    .sync(|_s: &AnimApp, cx: &mut Cx3d<'_>| {
                        let _t = cx.time();
                    })
                })
        }

        let rebuilds = Rc::new(Cell::new(0));
        let cfg = RelicConfig::<AnimApp>::new().is_animating(|_| true);
        let mut rt = Runtime::new(
            AnimApp {
                rebuilds: Rc::clone(&rebuilds),
            },
            ui,
            (400.0, 300.0),
            Env::new(true, 1.0),
        );
        let mut comp = RelicCompositor::with_config(cfg);

        // Frame 0 bootstraps the retained 3D slot (one initial build + one Frame-0 sync).
        comp.step_headless(&mut rt, 0.0);
        assert!(comp.animating());
        let after_bootstrap = rebuilds.get();

        // Subsequent 3D-only animation frames keep `animating() == true` without rebuilding UI.
        for _ in 0..10 {
            comp.step_headless(&mut rt, 1.0 / 60.0);
            assert!(comp.animating());
        }
        assert_eq!(
            rebuilds.get(),
            after_bootstrap,
            "3D-only animation must not trigger Rune UI tree rebuilds"
        );
    }

    #[test]
    fn web_config_preset_uses_single_sample_and_lightweight_postfx() {
        let cfg = RelicConfig::<TestApp>::web();
        assert_eq!(cfg.formats, TargetFormats::single_sample());
        assert_eq!(cfg.features, wgpu::Features::empty());
        let post = cfg
            .default_post_processing
            .expect("web preset enables HDR bloom + FXAA");
        assert!(!post.ssao.enabled);
        assert!(post.bloom.enabled);
        assert!(post.fxaa);
        assert!(!post.outline.enabled);
        assert!(!post.hdr_compact);
    }

    #[test]
    fn relic_config_with_hdr_compact_and_render_scale_preserve_portable_defaults() {
        use relic::render::{HDR_COMPACT_FEATURES, SHADER_F16_FEATURES, SUBGROUP_FEATURES};

        let default_cfg = RelicConfig::<TestApp>::new();
        assert_eq!(default_cfg.features, wgpu::Features::empty());
        assert!(
            !default_cfg
                .default_post_processing
                .expect("default postfx")
                .hdr_compact
        );

        let compact_cfg = RelicConfig::<TestApp>::web()
            .features(TEXTURE_COMPRESSION_FEATURES)
            .with_hdr_compact(true)
            .with_shader_f16(true)
            .with_subgroups(true)
            .render_scale(0.75);
        assert!(compact_cfg.features.contains(HDR_COMPACT_FEATURES));
        assert!(compact_cfg.features.contains(SHADER_F16_FEATURES));
        assert!(compact_cfg.features.contains(SUBGROUP_FEATURES));
        assert!(compact_cfg.features.contains(TEXTURE_COMPRESSION_FEATURES));
        assert!(
            compact_cfg
                .default_post_processing
                .expect("compact postfx")
                .hdr_compact
        );

        let comp = RelicCompositor::with_config(compact_cfg);
        assert!((comp.pool().render_scale() - 0.75).abs() < 1e-6);

        let disabled = RelicConfig::<TestApp>::new()
            .features(TEXTURE_COMPRESSION_FEATURES)
            .with_hdr_compact(true)
            .with_shader_f16(true)
            .with_subgroups(true)
            .with_hdr_compact(false)
            .with_shader_f16(false)
            .with_subgroups(false);
        assert!(!disabled.features.contains(HDR_COMPACT_FEATURES));
        assert!(!disabled.features.contains(SHADER_F16_FEATURES));
        assert!(!disabled.features.contains(SUBGROUP_FEATURES));
        assert!(disabled.features.contains(TEXTURE_COMPRESSION_FEATURES));
        assert!(
            !disabled
                .default_post_processing
                .expect("disabled compact postfx")
                .hdr_compact
        );
    }

    #[test]
    fn occlude_orbit_and_hover_drag_skips_ui_rebuilds_and_blocks_camera() {
        #[derive(Default)]
        struct OccludeState {
            rebuilds: Rc<Cell<usize>>,
            hover_clears: usize,
        }

        fn ui(s: &OccludeState, _cx: &mut Cx<OccludeState>) -> El {
            s.rebuilds.set(s.rebuilds.get() + 1);
            let panel = occlude_orbit_and_hover(
                el().key("hud-occluder")
                    .absolute(400.0, 40.0)
                    .size(200.0, 200.0),
                |st: &mut OccludeState| st.hover_clears += 1,
            );
            canvas3d::<OccludeState>("occlude-vp")
                .orbit(Vec3::ZERO, 6.0)
                .init(|cx| {
                    cx.upsert_mesh(
                        "orb",
                        SphereGeometry::new(0.8, 16),
                        StandardMaterial::gold(),
                    );
                })
                .child(panel)
                .into_el()
        }

        let rebuilds = Rc::new(Cell::new(0));
        let mut rt = Runtime::new(
            OccludeState {
                rebuilds: Rc::clone(&rebuilds),
                hover_clears: 0,
            },
            ui,
            (800.0, 600.0),
            Env::new(true, 1.0),
        );
        rt.check_live_only(false);
        let mut comp = RelicCompositor::<OccludeState>::new();
        comp.step_headless(&mut rt, 0.0);
        let yaw_before = comp
            .slot_orbit_rig("occlude-vp")
            .map_or(0.0, |rig| rig.yaw.target);

        // Entering `occlude_orbit_and_hover` fires `on_occlude` once to clear custom hover state.
        rt.pointer_move(450.0, 100.0);
        comp.step_headless(&mut rt, 1.0 / 60.0);
        assert_eq!(rt.state.hover_clears, 1);
        let after_enter = rebuilds.get();

        // Subsequent pointer moves and drags inside `occlude_orbit_and_hover` must neither orbit
        // the 3D camera nor rebuild the Rune 2D UI tree.
        for step in 1..=4 {
            rt.pointer_move(450.0 + step as f32 * 4.0, 100.0);
            comp.step_headless(&mut rt, 1.0 / 60.0);
        }
        rt.pointer_down(466.0, 100.0);
        comp.step_headless(&mut rt, 1.0 / 60.0);
        for step in 1..=5 {
            rt.pointer_move(466.0 + step as f32 * 12.0, 100.0);
            comp.step_headless(&mut rt, 1.0 / 60.0);
        }
        rt.pointer_up(526.0, 100.0);
        comp.step_headless(&mut rt, 1.0 / 60.0);

        let yaw_after = comp
            .slot_orbit_rig("occlude-vp")
            .map_or(0.0, |rig| rig.yaw.target);
        assert!((yaw_after - yaw_before).abs() < 1e-6);
        assert_eq!(rt.state.hover_clears, 1);
        assert_eq!(
            rebuilds.get(),
            after_enter,
            "moving/dragging inside occlude_orbit_and_hover must not rebuild the Rune UI tree"
        );
    }

    #[test]
    fn mailbox_coalesces_consecutive_orbit_pan_and_zoom_inputs() {
        use crate::mailbox::{SlotInput, intern_slot_key, pull_slot_frame, push_slot_input};

        let slot = intern_slot_key("coalesce-test".into());
        push_slot_input(slot, SlotInput::Orbit { dx: 2.0, dy: -1.0 });
        push_slot_input(slot, SlotInput::Orbit { dx: 3.5, dy: 4.0 });
        push_slot_input(
            slot,
            SlotInput::Pan {
                dx: 1.0,
                dy: 2.0,
                viewport_h: 400.0,
            },
        );
        push_slot_input(
            slot,
            SlotInput::Pan {
                dx: -0.5,
                dy: 3.0,
                viewport_h: 600.0,
            },
        );
        push_slot_input(slot, SlotInput::Zoom { factor: 0.9 });
        push_slot_input(slot, SlotInput::Zoom { factor: 0.8 });

        let (_, inputs) = pull_slot_frame::<()>(slot);
        assert_eq!(inputs.len(), 3);
        match inputs[0] {
            SlotInput::Orbit { dx, dy } => {
                assert!((dx - 5.5).abs() < 1e-6);
                assert!((dy - 3.0).abs() < 1e-6);
            }
            other => panic!("expected coalesced Orbit, got {other:?}"),
        }
        match inputs[1] {
            SlotInput::Pan { dx, dy, viewport_h } => {
                assert!((dx - 0.5).abs() < 1e-6);
                assert!((dy - 5.0).abs() < 1e-6);
                assert!((viewport_h - 600.0).abs() < 1e-6);
            }
            other => panic!("expected coalesced Pan, got {other:?}"),
        }
        match inputs[2] {
            SlotInput::Zoom { factor } => {
                assert!((factor - 0.72).abs() < 1e-6);
            }
            other => panic!("expected coalesced Zoom, got {other:?}"),
        }
    }
}
