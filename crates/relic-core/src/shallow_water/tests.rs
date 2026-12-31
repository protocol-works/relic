use glam::{Vec2, Vec3};

use super::*;

#[test]
fn config_builders_clamp_invalid_and_extreme_values() {
    let cfg = ShallowWaterConfig::new()
        .with_grid(2, 99_999)
        .with_world_size(Vec2::new(-0.01, f32::NAN))
        .with_wave_speed(500.0)
        .with_damping(-3.0)
        .with_flow_velocity(Vec2::new(f32::INFINITY, -40.0))
        .with_rest_epsilon(0.0)
        .with_boundary(ShallowWaterBoundary::Absorbing)
        .with_foam_decay(-1.0)
        .with_max_amplitude(100.0);

    assert_eq!(cfg.grid_x, MIN_SHALLOW_WATER_GRID);
    assert_eq!(cfg.grid_z, MAX_SHALLOW_WATER_GRID);
    assert!(cfg.world_size.x >= 0.1 && cfg.world_size.y >= 0.1);
    assert_eq!(cfg.wave_speed, 50.0);
    assert_eq!(cfg.damping, 0.0);
    assert_eq!(cfg.flow_velocity, Vec2::new(0.0, -25.0));
    assert_eq!(cfg.rest_epsilon, 1e-6);
    assert_eq!(cfg.boundary, ShallowWaterBoundary::Absorbing);
    assert_eq!(cfg.foam_decay, 0.05);
    assert_eq!(cfg.max_amplitude, 20.0);
}

#[test]
fn calm_field_starts_at_rest_and_short_circuits_step_at_zero_churn() {
    let mut field = ShallowWaterField::default();
    assert!(field.is_at_rest());
    assert_eq!(field.peak_wave_height(), 0.0);
    assert_eq!(field.total_energy(), 0.0);
    assert_eq!(field.sample_height_and_normal(0.5, -1.2), (0.0, Vec3::Y));
    assert_eq!(field.sample_foam(0.5, -1.2), 0.0);
    assert_eq!(field.step(1.0 / 60.0), 0);
    assert_eq!(field.step(f32::NAN), 0);
    assert_eq!(field.step(-0.5), 0);
}

#[test]
fn impulse_propagates_radially_and_tilts_surface_normals_outward() {
    let cfg = ShallowWaterConfig::new()
        .with_grid(64, 64)
        .with_world_size(Vec2::new(10.0, 10.0))
        .with_wave_speed(3.0)
        .with_damping(0.05);
    let mut field = ShallowWaterField::new(cfg);

    field.add_impulse(0.0, 0.0, 0.9, 0.32);
    assert!(!field.is_at_rest());
    let (h0, n0) = field.sample_height_and_normal(0.0, 0.0);
    assert!(h0 > 0.28, "center crest expected > 0.28, got {h0}");
    assert!(
        n0.y > 0.98,
        "apex normal should point nearly straight up: {n0:?}"
    );

    // On the +X flank of a positive crest (dh/dx < 0), outward normal (-dh/dx, 1, 0) leans +X.
    let (_, flank_n) = field.sample_height_and_normal(0.45, 0.0);
    assert!(
        flank_n.x > 0.02,
        "expected +X normal tilt on +X flank, got {flank_n:?}"
    );
    assert!(field.sample_foam(0.0, 0.0) > 0.1);

    // Advance 0.75 s: wave ring travels outward to radius ~ c * t = 2.25 m symmetrically.
    for _ in 0..45 {
        assert!(field.step(1.0 / 60.0) >= 1);
    }
    let h_pos_x = field.sample_height(2.1, 0.0);
    let h_neg_x = field.sample_height(-2.1, 0.0);
    let h_pos_z = field.sample_height(0.0, 2.1);
    let h_neg_z = field.sample_height(0.0, -2.1);
    assert!(
        h_pos_x.abs() > 0.015,
        "wave failed to reach r=2.1m: {h_pos_x}"
    );
    assert!(
        (h_pos_x - h_neg_x).abs() < 1e-5,
        "X symmetry broken: {h_pos_x} vs {h_neg_x}"
    );
    assert!(
        (h_pos_z - h_neg_z).abs() < 1e-5,
        "Z symmetry broken: {h_pos_z} vs {h_neg_z}"
    );
    assert!(
        (h_pos_x - h_pos_z).abs() < 1e-4,
        "4-fold symmetry broken: {h_pos_x} vs {h_pos_z}"
    );
}

#[test]
fn undamped_reflective_wave_conserves_energy_while_absorbing_boundary_dissipates_it() {
    let base = ShallowWaterConfig::new()
        .with_grid(64, 64)
        .with_world_size(Vec2::new(8.0, 8.0))
        .with_wave_speed(3.2)
        .with_damping(0.0);

    let mut reflective =
        ShallowWaterField::new(base.with_boundary(ShallowWaterBoundary::Reflective));
    let mut absorbing = ShallowWaterField::new(base.with_boundary(ShallowWaterBoundary::Absorbing));

    reflective.add_impulse(0.0, 0.0, 0.85, 0.25);
    absorbing.add_impulse(0.0, 0.0, 0.85, 0.25);

    // Measure initial energy right after the first small step settles symplectic half-step pairing.
    reflective.step(1.0 / 120.0);
    absorbing.step(1.0 / 120.0);
    let e0_ref = reflective.total_energy();
    assert!(e0_ref > 1e-3);

    // Run long enough (3.5 s at c = 3.2 m/s -> 11.2 m travel > 4 m half-width) for waves to hit walls.
    for _ in 0..210 {
        reflective.step(1.0 / 60.0);
        absorbing.step(1.0 / 60.0);
    }

    let e_end_ref = reflective.total_energy();
    let e_end_abs = absorbing.total_energy();
    let rel_drift = ((e_end_ref - e0_ref) / e0_ref).abs();
    assert!(
        rel_drift < 0.06,
        "undamped reflective symplectic solver drifted too far: e0={e0_ref}, end={e_end_ref} (rel={rel_drift})"
    );
    assert!(
        e_end_abs < e_end_ref * 0.35,
        "absorbing boundary should radiate/absorb most outgoing energy: abs={e_end_abs}, ref={e_end_ref}"
    );
}

#[test]
fn damped_waves_settle_cleanly_to_is_at_rest() {
    let cfg = ShallowWaterConfig::new()
        .with_grid(48, 48)
        .with_world_size(Vec2::new(8.0, 8.0))
        .with_damping(2.4)
        .with_foam_decay(2.6)
        .with_rest_epsilon(5e-4);
    let mut field = ShallowWaterField::new(cfg);
    field.add_impulse(0.6, -0.4, 0.9, -0.35);
    assert!(!field.is_at_rest());

    for _ in 0..360 {
        field.step(1.0 / 60.0);
        if field.is_at_rest() {
            break;
        }
    }
    assert!(
        field.is_at_rest(),
        "damped field should settle to rest; remaining peak={}",
        field.peak_wave_height()
    );
    assert_eq!(field.peak_wave_height(), 0.0);
    assert_eq!(field.step(1.0 / 60.0), 0);
}

#[test]
fn hull_wake_and_flow_advection_carve_bow_crest_stern_trough_and_foam() {
    let cfg = ShallowWaterConfig::new()
        .with_grid(64, 64)
        .with_world_size(Vec2::new(12.0, 12.0))
        .with_flow_velocity(Vec2::new(0.6, 0.0));
    let mut field = ShallowWaterField::new(cfg);

    // Hull moving along +X faster than current (3.0 m/s > 0.6 m/s) creates +X bow crest & -X stern trough.
    for i in 0..12 {
        let x = -1.5 + (i as f32) * (3.0 / 60.0);
        field.add_hull_wake(
            Vec3::new(x, 0.0, 0.0),
            Vec3::new(3.0, -0.8, 0.0),
            0.55,
            1.0 / 60.0,
        );
        field.step(1.0 / 60.0);
    }

    assert!(!field.is_at_rest());
    assert!(field.peak_wave_height() > 0.01);
    let max_foam = field.foam().iter().copied().fold(0.0_f32, f32::max);
    assert!(max_foam > 0.08, "expected wake foam trail, got {max_foam}");
}

#[test]
fn mesh_and_texture_updaters_stay_in_bounds_even_above_u16_grid_resolutions() {
    // 300 * 300 = 90_000 > u16::MAX: mesh_dimensions must clamp to <= 255 * 255 so u16 indices never wrap!
    let cfg = ShallowWaterConfig::new()
        .with_grid(300, 300)
        .with_world_size(Vec2::new(10.0, 8.0));
    let mut field = ShallowWaterField::new(cfg);
    field.add_impulse(1.0, -0.5, 1.2, 0.4);
    field.step(1.0 / 60.0);

    let (mx, mz) = field.mesh_dimensions();
    assert!((mx as usize) * (mz as usize) <= usize::from(u16::MAX));

    let mut mesh = field.build_water_mesh();
    assert_eq!(mesh.vertices.len(), (mx as usize) * (mz as usize));
    let ptr_before = mesh.vertices.as_ptr();
    field.step(1.0 / 60.0);
    field.update_water_mesh(&mut mesh);
    assert_eq!(
        mesh.vertices.as_ptr(),
        ptr_before,
        "update_water_mesh must reuse buffer in place"
    );

    let surf_tex = field.encode_surface_texture();
    assert_eq!((surf_tex.width(), surf_tex.height()), (300, 300));
    let foam_tex = field.encode_foam_texture();
    assert_eq!((foam_tex.width(), foam_tex.height()), (300, 300));
}

#[test]
fn shallow_water_simulation_is_bit_exact_across_runs() {
    let run = || {
        let cfg = ShallowWaterConfig::new()
            .with_grid(64, 64)
            .with_world_size(Vec2::new(10.0, 10.0))
            .with_flow_velocity(Vec2::new(0.35, -0.2));
        let mut f = ShallowWaterField::new(cfg);
        f.add_impulse(-1.2, 0.8, 0.75, -0.3);
        f.add_directional_wave(Vec2::new(-3.0, 0.0), Vec2::new(1.0, 0.2), 4.0, 1.4, 0.18);
        for step in 0..50 {
            let t = step as f32 / 60.0;
            f.add_hull_wake(
                Vec3::new(-2.0 + t * 2.5, 0.0, 0.4),
                Vec3::new(2.5, -0.2, 0.1),
                0.5,
                1.0 / 60.0,
            );
            f.step(1.0 / 60.0);
        }
        (
            f.heights().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            f.foam().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        )
    };
    assert_eq!(run(), run());
}
