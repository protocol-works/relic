//! Temporal anti-aliasing through the bridge: a slot asks for frames while TAA settles, through
//! [`ViewportPool`] directly and through the real [`Compositor::render`] path of a
//! [`RelicConfig::on_frame`] hook, and lets the app rest once it has converged.

use rune::compose::{Compositor, Frame};
use rune::render::{OFFSCREEN_FORMAT, Offscreen, Renderer as UiRenderer};

use crate::compositor::taa_wants_frames;
use crate::prelude::*;

const SLOT: u32 = 7;
const SAMPLES: u32 = 8;

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

fn taa() -> PostProcessConfig {
    PostProcessConfig::new().with_taa(TaaConfig::new().with_samples(SAMPLES))
}

fn cube() -> (Scene, Camera) {
    let mut scene = Scene::new();
    scene.add_mesh(Mesh::new(
        BoxGeometry::new(1.0, 1.0, 1.0),
        StandardMaterial::gold(),
    ));
    let camera = PerspectiveCamera::new(0.8, 1.5, 0.1, 50.0)
        .look_at(Vec3::new(0.0, 1.0, 4.0), Vec3::ZERO)
        .into_camera();
    (scene, camera)
}

#[test]
fn a_ui_only_redraw_after_taa_converged_does_not_keep_the_app_animating() {
    let gpu = match GpuContext::headless() {
        Ok(gpu) => gpu,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return;
        }
    };
    let (scene, camera) = cube();
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut pool = ViewportPool::new();
    let samples = 8;
    pool.set_slot_post_processing(
        7,
        Some(PostProcessConfig::new().with_taa(TaaConfig::new().with_samples(samples))),
    );
    let redraw = |pool: &mut ViewportPool| {
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        pool.begin_frame();
        pool.encode_slot(
            7,
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &scene,
            &camera,
            (96, 64),
            format,
        );
        gpu.queue.submit(Some(encoder.finish()));
        taa_wants_frames(pool, 7, false)
    };
    assert!(taa_wants_frames(&pool, 7, false));
    for frame in 1..samples {
        assert!(redraw(&mut pool), "frame {frame}: still accumulating");
    }
    assert!(!redraw(&mut pool), "converged after one pass");
    for _ in 0..3 {
        assert!(
            !redraw(&mut pool),
            "a redraw for the UI alone lets the app rest"
        );
    }
    assert!(
        !taa_wants_frames(&pool, 7, true),
        "headless captures never ask for frames"
    );
}

/// App state of the on_frame test: the scene custom-drawn into [`SLOT`], and whether the next
/// frame's custom draws change.
struct Hybrid {
    scene: Scene,
    camera: Camera,
    custom_draws_changed: bool,
    /// Whether the custom draws report marked motion in TAA's reactive mask.
    reactive_moving: bool,
}

fn hybrid_view(_: &Hybrid, _: &mut Cx<Hybrid>) -> El {
    rune::effect(SLOT).size(96.0, 64.0)
}

#[test]
fn an_on_frame_slot_animates_while_taa_settles_then_rests() {
    let Some(gpu) = gpu() else { return };
    let (scene, camera) = cube();
    let state = Hybrid {
        scene,
        camera,
        custom_draws_changed: false,
        reactive_moving: false,
    };
    let config = RelicConfig::new().on_frame(|st: &mut Hybrid, f| {
        if std::mem::take(&mut st.custom_draws_changed) {
            f.note_taa_content_changed(SLOT);
        }
        let moving = st.reactive_moving;
        f.present_scene_with_reactive_draws(
            SLOT,
            &st.scene,
            &st.camera,
            Some(taa()),
            |_, _| {},
            |_, _| moving,
        );
    });
    let mut comp = RelicCompositor::with_config(config);
    let mut rt = Runtime::new(state, hybrid_view, (128.0, 96.0), Env::new(true, 1.0));
    rt.frame(0.0);
    let mut ui = UiRenderer::new(&gpu.device, OFFSCREEN_FORMAT);
    let target = Offscreen::new(&gpu.device, 128, 96);
    let mut render = |rt: &mut Runtime<Hybrid>, comp: &mut RelicCompositor<Hybrid>| {
        rt.frame(1.0 / 60.0);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        comp.render(&mut Frame {
            device: &gpu.device,
            queue: &gpu.queue,
            encoder: &mut encoder,
            target: &target.view,
            format: OFFSCREEN_FORMAT,
            size: (128, 96),
            dt: 1.0 / 60.0,
            update_ms: 0.0,
            rt,
            ui: &mut ui,
        });
        gpu.queue.submit(Some(encoder.finish()));
        comp.animating()
    };
    for frame in 1..SAMPLES {
        assert!(
            render(&mut rt, &mut comp),
            "frame {frame}: TAA still settling"
        );
    }
    assert!(!render(&mut rt, &mut comp), "converged after one pass");
    for _ in 0..3 {
        assert!(
            !render(&mut rt, &mut comp),
            "a redraw at rest stays at rest"
        );
    }
    rt.state.custom_draws_changed = true;
    assert!(
        render(&mut rt, &mut comp),
        "noted custom draws reopen accumulation"
    );
    let mut frames = 1;
    while render(&mut rt, &mut comp) {
        frames += 1;
        assert!(frames < 3 * SAMPLES, "settles again");
    }
    assert!(!render(&mut rt, &mut comp), "and rests");

    // Reactive draws reporting motion (particles stepping) keep the slot animating, without
    // a note; once they report none (paused), it settles and rests.
    rt.state.reactive_moving = true;
    for frame in 0..4 {
        assert!(
            render(&mut rt, &mut comp),
            "frame {frame}: marked motion keeps animating"
        );
    }
    rt.state.reactive_moving = false;
    let mut frames = 1;
    while render(&mut rt, &mut comp) {
        frames += 1;
        assert!(frames < 3 * SAMPLES, "settles once paused");
    }
    assert!(!render(&mut rt, &mut comp), "and rests");
}

/// App state of the jitter test: the scene drawn into [`SLOT`], and the cameras `on_frame` got
/// back from [`RelicFrame::taa_jittered_camera`].
struct Jittered {
    scene: Scene,
    camera: Camera,
    with_taa: Vec<Camera>,
}

fn jittered_view(_: &Jittered, _: &mut Cx<Jittered>) -> El {
    rune::effect(SLOT).size(96.0, 64.0)
}

#[test]
fn on_frame_custom_draws_get_the_scenes_jittered_camera() {
    let Some(gpu) = gpu() else { return };
    let (scene, camera) = cube();
    let state = Jittered {
        scene,
        camera,
        with_taa: Vec::new(),
    };
    let config = RelicConfig::new().on_frame(|st: &mut Jittered, f| {
        let jittered = f.taa_jittered_camera(SLOT, &st.camera, Some(taa()));
        st.with_taa.push(jittered);
        f.present_scene_with_reactive_draws(
            SLOT,
            &st.scene,
            &st.camera,
            Some(taa()),
            |_, _| {},
            |_, _| false,
        );
    });
    let mut comp = RelicCompositor::with_config(config);
    let mut rt = Runtime::new(state, jittered_view, (128.0, 96.0), Env::new(true, 1.0));
    rt.frame(0.0);
    let mut ui = UiRenderer::new(&gpu.device, OFFSCREEN_FORMAT);
    let target = Offscreen::new(&gpu.device, 128, 96);
    for _ in 0..3 {
        rt.frame(1.0 / 60.0);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        comp.render(&mut Frame {
            device: &gpu.device,
            queue: &gpu.queue,
            encoder: &mut encoder,
            target: &target.view,
            format: OFFSCREEN_FORMAT,
            size: (128, 96),
            dt: 1.0 / 60.0,
            update_ms: 0.0,
            rt: &mut rt,
            ui: &mut ui,
        });
        gpu.queue.submit(Some(encoder.finish()));
    }
    let st = &rt.state;
    assert_eq!(st.with_taa.len(), 3, "on_frame ran every frame");
    assert!(
        st.with_taa.iter().all(|c| c.jitter != Vec2::ZERO),
        "TAA jitters the camera"
    );
    assert_ne!(
        st.with_taa[1].jitter, st.with_taa[2].jitter,
        "a new sub-pixel offset every frame"
    );
}

#[test]
fn taa_settling_and_prewarm_do_not_rebuild_rune_ui_tree() {
    use std::cell::Cell;
    use std::rc::Rc;

    let Some(gpu) = gpu() else { return };
    let (scene, camera) = cube();
    let mut upcoming = Scene::new();
    upcoming.add_mesh(Mesh::new(
        SphereGeometry::new(0.5, 16),
        StandardMaterial::copper(),
    ));
    upcoming.add_mesh(Mesh::new(
        CylinderGeometry::new(0.3, 0.3, 1.0, 16),
        StandardMaterial::obsidian(),
    ));

    struct State {
        scene: Scene,
        upcoming: Scene,
        camera: Camera,
        rebuilds: Rc<Cell<usize>>,
        request_ui: bool,
    }

    fn view(st: &State, _: &mut Cx<State>) -> El {
        st.rebuilds.set(st.rebuilds.get() + 1);
        rune::effect(SLOT).size(96.0, 64.0)
    }

    let rebuilds = Rc::new(Cell::new(0));
    let state = State {
        scene,
        upcoming,
        camera,
        rebuilds: Rc::clone(&rebuilds),
        request_ui: false,
    };
    let config = RelicConfig::new()
        .on_frame(|st: &mut State, f| {
            f.present_scene(SLOT, &st.scene, &st.camera, Some(taa()));
            if std::mem::take(&mut st.request_ui) {
                f.invalidate_ui();
            }
        })
        .on_prewarm(|st: &mut State, f| {
            let _ = f.warm_scene(
                SLOT,
                &st.upcoming,
                WarmBudget::new()
                    .with_max_textures(1)
                    .with_max_meshes(1)
                    .with_max_pipelines(1),
            );
        });

    let mut comp = RelicCompositor::with_config(config);
    let mut rt = Runtime::new(state, view, (128.0, 96.0), Env::new(true, 1.0));
    rt.frame(0.0);
    assert_eq!(rebuilds.get(), 1, "initial view build");

    let mut ui = UiRenderer::new(&gpu.device, OFFSCREEN_FORMAT);
    let target = Offscreen::new(&gpu.device, 128, 96);
    let mut render = |rt: &mut Runtime<State>, comp: &mut RelicCompositor<State>| {
        rt.frame(1.0 / 60.0);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        comp.render(&mut Frame {
            device: &gpu.device,
            queue: &gpu.queue,
            encoder: &mut encoder,
            target: &target.view,
            format: OFFSCREEN_FORMAT,
            size: (128, 96),
            dt: 1.0 / 60.0,
            update_ms: 0.0,
            rt,
            ui: &mut ui,
        });
        gpu.queue.submit(Some(encoder.finish()));
        comp.animating()
    };

    let mut animating_frames = 0usize;
    for _ in 0..(SAMPLES * 3) {
        if render(&mut rt, &mut comp) {
            animating_frames += 1;
        } else {
            break;
        }
    }
    assert!(
        animating_frames >= (SAMPLES as usize - 1),
        "TAA + prewarm kept compositor animating ({animating_frames} frames)"
    );
    assert!(!comp.animating(), "settled to 0% idle GPU");
    assert_eq!(
        rebuilds.get(),
        1,
        "TAA settling and warm_scene must not rebuild the Rune UI tree"
    );

    // Opt-in `frame.invalidate_ui()` still triggers a UI rebuild on the next frame.
    rt.state.request_ui = true;
    let _ = render(&mut rt, &mut comp);
    rt.frame(1.0 / 60.0);
    assert_eq!(rebuilds.get(), 2, "explicit invalidate_ui rebuilt UI once");
}
