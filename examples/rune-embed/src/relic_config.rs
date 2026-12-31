//! The `RelicConfig` of the app: per-frame stepping, quality, GPU compute and splats, and the
//! 3D viewport's draw.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use relic_example_scenes::SceneKind;
use relic_rune::prelude::*;

use super::compute_gpu::Tier4ComputeGpu;
use super::feature_host::{FeatureDynamicBounceHost, FeatureSplats, sync_gpu_driven_bindless};
use super::profiler_hud::snapshot_from_gpu_stats;
use super::quality::{self, DeviceProfile};
use super::{AppState, RELIC_SLOT};

/// The app's [`RelicConfig`].
pub(crate) fn build_relic_config() -> RelicConfig<AppState> {
    let compute = Rc::new(RefCell::new(Tier4ComputeGpu::default()));
    let compute_release = Rc::clone(&compute);
    let splats = Rc::new(RefCell::new(FeatureSplats::default()));
    let splats_release = Rc::clone(&splats);
    let bounce_host = Rc::new(RefCell::new(FeatureDynamicBounceHost::default()));
    // The scene last drawn, so switching scenes drops the TAA history.
    let drawn_scene = Cell::new(None);

    #[cfg(target_arch = "wasm32")]
    let base = RelicConfig::<AppState>::web();
    #[cfg(not(target_arch = "wasm32"))]
    let base = RelicConfig::<AppState>::new();

    base
        // Optional: timestamp queries time each pass for the performance overlay (`F3`),
        // `RG11B10UFLOAT_RENDERABLE` lets the Compact HDR toggle halve HDR bandwidth on devices
        // that support it, and `with_bindless_opaque` enables bindless texture arrays + single-call
        // MDI opaque batching on desktop adapters (all masked with adapter features).
        .features(GPU_TIMING_FEATURES | relic_rune::relic::render::HDR_COMPACT_FEATURES)
        .with_bindless_opaque(true)
        .on_release_gpu(move || {
            compute_release.borrow_mut().reset();
            splats_release.borrow_mut().reset();
        })
        .on_frame(move |state: &mut AppState, frame| {
            if let Some(rect) = frame.slot_rect(RELIC_SLOT) {
                state.resize_viewport(rect[2], rect[3]);
            }

            if state.quality.needs_profile() {
                let info = frame.device().adapter_info();
                state.detect_device(DeviceProfile::classify(
                    info.device_type,
                    &info.name,
                    &quality::host_hints(),
                ));
            }
            let dt = frame.dt();
            let ui_was_animating = state.ui_is_animating();
            let prev_feature_readouts = match (state.panel, state.scene) {
                (super::HudPanel::Controls, SceneKind::Feature(id)) => {
                    Some(state.features.get(id).readouts())
                }
                _ => None,
            };
            state.step(dt);
            let feature_readouts_changed = prev_feature_readouts
                .zip(match (state.panel, state.scene) {
                    (super::HudPanel::Controls, SceneKind::Feature(id)) => {
                        Some(state.features.get(id).readouts())
                    }
                    _ => None,
                })
                .is_some_and(|(before, after)| before != after);
            if ui_was_animating || state.ui_is_animating() || feature_readouts_changed {
                frame.invalidate_ui();
            }
            // After the step, which may have stepped the automatic preset down.
            if state.quality.settings().apply_to(frame.pool_mut()) {
                compute.borrow_mut().reset();
                splats.borrow_mut().reset();
            }
            frame.set_animating(state.is_moving());

            if state.tier4_needs_gpu_reset {
                state.tier4_needs_gpu_reset = false;
                compute.borrow_mut().reset();
            }

            let Some((px_w, px_h)) = frame.slot_render_size(RELIC_SLOT) else {
                // Not laid out yet, so nothing was drawn: ask for the frame that will be, or a
                // scene at rest would leave its first, empty frame on screen until an input.
                frame.set_animating(true);
                return;
            };
            let aspect = px_w.clamp(64, 3840) as f32 / px_h.clamp(64, 2160).max(1) as f32;
            let camera = state.camera(aspect);
            if state.scene == SceneKind::Tier3Studio {
                state.tier3.sync_overlays(&camera);
            }

            let postfx = state.active_postfx();
            if drawn_scene.replace(Some(state.scene)) != Some(state.scene) {
                frame.pool_mut().reset_slot_taa_history(RELIC_SLOT);
            }
            let is_tier4 = state.scene == SceneKind::Tier4Arena;
            if is_tier4 {
                let scene_formats = frame.active_scene_formats(RELIC_SLOT, postfx);
                let (device, queue, encoder) = frame.gpu_parts();
                compute.borrow_mut().prepare_and_step(
                    device,
                    queue,
                    encoder,
                    scene_formats,
                    &state.tier4,
                    dt,
                );
            }

            if matches!(state.scene, SceneKind::Feature(_)) {
                let formats = frame.active_scene_formats(RELIC_SLOT, postfx);
                let (device, queue, encoder) = frame.gpu_parts();
                let viewport = [px_w as f32, px_h as f32];
                splats
                    .borrow_mut()
                    .prepare(device, queue, encoder, formats, state, &camera, viewport);
            } else {
                splats.borrow_mut().skip();
            }

            // Per-pass GPU timings cost nothing until the performance overlay asks for them.
            let desired_timing = state.profiler.begin_frame(state.show_perf_overlay);
            let effective_timing = frame.set_slot_gpu_timing_mode(RELIC_SLOT, desired_timing);
            let device = frame.device();
            let slot = frame.pool_mut().viewport_mut(device, RELIC_SLOT);
            bounce_host
                .borrow_mut()
                .sync(state, slot.renderer_mut(), dt);
            sync_gpu_driven_bindless(state, slot.renderer_mut());

            // In a single-frame headless `--ui-snap --perf` capture, pump two warmup encodes on
            // the query ring (`Record -> Resolve+Map`) and poll before the final encode collects
            // real GPU pass timestamps into `SlotPerfSnapshot`.
            let headless_capture = state.headless_ui_snap || rune::is_headless();
            let mut prev_stall = state.profiler.snapshot.last_stall;
            if headless_capture
                && state.show_perf_overlay
                && effective_timing.is_enabled()
                && state.profiler.snapshot.gpu_frame == 0
                && let Some(px_size) = frame.slot_pixel_size(RELIC_SLOT)
            {
                let surface_format = frame.surface_format();
                let active_scene = state.active_scene();
                for _ in 0..2 {
                    let (dev, q) = (frame.device(), frame.queue());
                    let mut warm_enc =
                        dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("relic-profiler-headless-timing-warm"),
                        });
                    frame
                        .pool_mut()
                        .set_slot_post_processing(RELIC_SLOT, postfx);
                    frame.pool_mut().encode_slot(
                        RELIC_SLOT,
                        dev,
                        q,
                        &mut warm_enc,
                        active_scene,
                        &camera,
                        px_size,
                        surface_format,
                    );
                    q.submit([warm_enc.finish()]);
                    if let Some(warm_perf) = frame.slot_perf(RELIC_SLOT, prev_stall) {
                        prev_stall = warm_perf.last_stall;
                    }
                }
                #[expect(
                    clippy::let_underscore_must_use,
                    reason = "headless capture waits once for warmup timestamp map callback"
                )]
                let _ = frame.device().poll(wgpu::PollType::wait_indefinitely());
            }

            // Particles and cloth take the scene's jittered camera, so they land where the scene
            // does while TAA (and upscaling) is on.
            let draw_camera = frame.taa_jittered_camera(RELIC_SLOT, &camera, postfx);
            let queue_ref = frame.queue();
            let compute_ref = compute.borrow();
            let splats_ref = splats.borrow();
            let tier4_ref = &state.tier4;
            let active_scene = state.active_scene();
            if let Some((stereo_views, display_mode)) = state.stereo_view(aspect) {
                if let Some(stats) = frame.present_stereo_scene(
                    RELIC_SLOT,
                    active_scene,
                    &stereo_views,
                    display_mode,
                    postfx,
                ) {
                    state.render_stats = snapshot_from_gpu_stats(stats);
                }
            } else {
                // Particles and cloth carry no motion vectors: marking them keeps TAA from trailing
                // them, and keeps the slot animating while they move.
                if let Some(stats) = frame.present_scene_with_reactive_draws(
                    RELIC_SLOT,
                    active_scene,
                    &camera,
                    postfx,
                    |renderer, pass| {
                        if is_tier4 {
                            compute_ref.draw_into(
                                queue_ref,
                                renderer,
                                pass,
                                &draw_camera,
                                tier4_ref,
                            );
                        }
                        splats_ref.draw_into(renderer, pass);
                    },
                    |_, pass| {
                        is_tier4
                            && compute_ref.draw_taa_mask(queue_ref, pass, &draw_camera, tier4_ref)
                    },
                ) {
                    state.render_stats = snapshot_from_gpu_stats(stats);
                }
            }
            let moving = state.is_moving();
            if let Some(perf) = frame.slot_perf(RELIC_SLOT, prev_stall) {
                let (keep_animating, perf_invalidate) =
                    state
                        .profiler
                        .finish_frame(state.show_perf_overlay, moving, perf);
                if keep_animating && !headless_capture {
                    frame.set_animating(true);
                }
                if headless_capture && state.show_perf_overlay {
                    frame.invalidate_ui_immediate();
                } else if perf_invalidate {
                    frame.invalidate_ui();
                }
            }
            if state.scene == SceneKind::Tier3Studio && moving {
                frame.invalidate_ui();
            }
        })
}
