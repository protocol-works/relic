//! Regression tests and `--release` micro-benchmarks for `relic-rune` algorithmic and
//! per-frame allocation optimizations.
//!
//! Run micro-benchmarks with:
//! `cargo test --offline --manifest-path examples/rune-embed/Cargo.toml -p relic-rune --release --lib audit_tests::bench_ -- --ignored --nocapture`

use std::hint::black_box;
use std::time::Instant;

use rune::theme::srgb_decode;

use crate::mailbox::{
    SlotInput, broadcast_occluder_hover_clear, intern_slot_key, pull_slot_frame_into,
    push_slot_input,
};
use crate::prelude::*;

#[test]
fn pull_slot_frame_into_reuses_caller_scratch_capacity() {
    let slot = intern_slot_key("reuse-cap-test".into());
    let mut scratch = Vec::with_capacity(8);
    let initial_ptr = scratch.as_ptr();
    let initial_cap = scratch.capacity();

    for step in 0..16_u32 {
        push_slot_input(
            slot,
            SlotInput::Orbit {
                dx: step as f32,
                dy: 1.0,
            },
        );
        let _ = pull_slot_frame_into::<()>(slot, &mut scratch);
        assert_eq!(scratch.len(), 1);
        assert_eq!(scratch.as_ptr(), initial_ptr);
        assert_eq!(scratch.capacity(), initial_cap);
    }
}

#[test]
fn occluder_hover_clear_tracks_hover_transitions_and_compositor_drop() {
    #[derive(Default)]
    struct HoverState {
        enters: usize,
        leaves: usize,
    }

    fn view(_s: &HoverState, _cx: &mut Cx<HoverState>) -> El {
        el().w_full()
            .h_full()
            .with_scene3d("hover-count-vp", |v: Scene3d<HoverState>| {
                v.orbit(Vec3::ZERO, 4.0)
                    .init(|cx| {
                        cx.upsert_mesh(
                            "orb",
                            SphereGeometry::new(1.0, 16),
                            StandardMaterial::gold(),
                        );
                    })
                    .on_hover_change(|s, hit| {
                        if hit.is_some() {
                            s.enters += 1;
                        } else {
                            s.leaves += 1;
                        }
                    })
            })
    }

    let mut rt = Runtime::new(
        HoverState::default(),
        view,
        (400.0, 400.0),
        Env::new(true, 1.0),
    );
    let mut comp = RelicCompositor::<HoverState>::new();
    comp.step_headless(&mut rt, 0.0);

    // No slot hovered yet: broadcast is a no-op.
    broadcast_occluder_hover_clear();
    comp.step_headless(&mut rt, 1.0 / 60.0);
    assert_eq!(rt.state.enters, 0);
    assert_eq!(rt.state.leaves, 0);

    // Move over center orb to enter hover.
    rt.pointer_move(200.0, 200.0);
    comp.step_headless(&mut rt, 1.0 / 60.0);
    assert_eq!(rt.state.enters, 1);
    assert!(scene_is_hovered("hover-count-vp", "orb"));

    // Broadcast occluder clear must queue PointerLeave and fire leave callback.
    broadcast_occluder_hover_clear();
    comp.step_headless(&mut rt, 1.0 / 60.0);
    assert_eq!(rt.state.leaves, 1);
    assert!(!scene_is_hovered("hover-count-vp", "orb"));

    // Re-hover and drop compositor: ensures `hovered_slot_count` stays balanced.
    rt.pointer_move(201.0, 200.0);
    comp.step_headless(&mut rt, 1.0 / 60.0);
    assert_eq!(rt.state.enters, 2);
    drop(comp);
    broadcast_occluder_hover_clear();
}

#[test]
fn rune_srgb_color_matches_rune_srgb_decode_for_all_256_levels() {
    for v in 0..=255_u32 {
        let hex = (v << 16) | (v << 8) | v;
        let c = rune_srgb_color(hex, 0.5);
        let expected = srgb_decode(v as f32 / 255.0);
        assert!(
            (c.r - expected).abs() < 1e-6
                && (c.g - expected).abs() < 1e-6
                && (c.b - expected).abs() < 1e-6,
            "sRGB LUT mismatch at {v}: got {:?}, expected {expected}",
            c
        );
        assert!((c.a - 0.5).abs() < 1e-6);
    }
    // Non-finite alpha falls back to 1.0; out-of-range clamps to [0, 1].
    assert_eq!(rune_srgb_color(0x123456, f32::NAN).a, 1.0);
    assert_eq!(rune_srgb_color(0x123456, -0.5).a, 0.0);
    assert_eq!(rune_srgb_color(0x123456, 2.0).a, 1.0);
}

#[test]
#[ignore = "micro-benchmark; run with -- --ignored --nocapture"]
fn bench_relic_rune_hot_paths() {
    // 1. `rune_srgb_color` 1M calls
    {
        let iters = 1_000_000_u32;
        let t0 = Instant::now();
        let mut acc = 0.0_f32;
        for i in 0..iters {
            let c = rune_srgb_color(black_box(i.wrapping_mul(0x010305) & 0x00ff_ffff), 0.9);
            acc += c.r + c.g + c.b;
        }
        black_box(acc);
        let ns = t0.elapsed().as_nanos() as f64 / f64::from(iters);
        println!("rune_srgb_color (1M calls)           = {ns:7.2} ns/call");
    }

    // 2. `broadcast_occluder_hover_clear` across 64 slots when 0 are hovered
    {
        for i in 0..64_u32 {
            let _ = intern_slot_key(("bench-occlude-slot", i as usize).into());
        }
        let iters = 200_000_u32;
        let t0 = Instant::now();
        for _ in 0..iters {
            broadcast_occluder_hover_clear();
        }
        let ns = t0.elapsed().as_nanos() as f64 / f64::from(iters);
        println!("occluder_hover_clear (64 idle slots) = {ns:7.2} ns/call");
    }

    // 3. `RelicCompositor::step_headless` continuous orbit drag + inertia
    {
        #[derive(Default)]
        struct BenchApp;
        fn view(_s: &BenchApp, _cx: &mut Cx<BenchApp>) -> El {
            el().w_full()
                .h_full()
                .with_scene3d("bench-vp", |v: Scene3d<BenchApp>| {
                    v.orbit(Vec3::ZERO, 6.0).init(|cx| {
                        cx.upsert_mesh(
                            "orb",
                            SphereGeometry::new(0.8, 16),
                            StandardMaterial::gold(),
                        );
                    })
                })
        }
        let mut rt = Runtime::new(BenchApp, view, (800.0, 600.0), Env::new(true, 1.0));
        rt.check_live_only(false);
        let mut comp = RelicCompositor::<BenchApp>::new();
        comp.step_headless(&mut rt, 0.0);

        // Start a drag
        rt.pointer_down(400.0, 300.0);
        comp.step_headless(&mut rt, 1.0 / 60.0);

        let frames = 5_000_u32;
        let t0 = Instant::now();
        for i in 0..frames {
            let x = 400.0 + ((i % 200) as f32 - 100.0);
            rt.pointer_move(black_box(x), 300.0);
            comp.step_headless(&mut rt, 1.0 / 60.0);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / f64::from(frames);
        println!("step_headless (orbit drag, 5k)       = {us:7.2} us/frame");

        // 4. `scene_anchor` + `scene_is_hovered` queries
        let queries = 200_000_u32;
        let t0 = Instant::now();
        let mut hits = 0_usize;
        for _ in 0..queries {
            if scene_anchor("bench-vp", "orb", Vec3::ZERO).is_some() {
                hits += 1;
            }
            if scene_is_hovered("bench-vp", "orb") {
                hits += 1;
            }
        }
        black_box(hits);
        let ns = t0.elapsed().as_nanos() as f64 / f64::from(queries);
        println!("scene_anchor + is_hovered (200k)     = {ns:7.2} ns/pair");
    }
}
