use glam::{Vec2, Vec3};

use super::*;

fn assert_close(a: Vec2, b: Vec2, eps: f32, what: &str) {
    assert!((a - b).length() <= eps, "{what}: {a} != {b}");
}

/// The tangent-space direction toward a viewer `degrees` away from the normal, looking along
/// `-u` (so the viewer sits on the `+u` side).
fn viewer(degrees: f32) -> Vec3 {
    let (s, c) = degrees.to_radians().sin_cos();
    Vec3::new(s, 0.0, c)
}

#[test]
fn neutral_detail_changes_neither_albedo_nor_normal() {
    for weight in [0.0, 0.3, 1.0] {
        assert_eq!(detail_albedo_factor(DETAIL_NEUTRAL, weight), 1.0);
        assert_eq!(
            decode_detail_normal(DETAIL_NEUTRAL, DETAIL_NEUTRAL, weight),
            Vec3::Z
        );
    }
    // Zero weight switches any texel off.
    assert_eq!(detail_albedo_factor(0, 0.0), 1.0);
    assert_eq!(decode_detail_normal(255, 0, 0.0), Vec3::Z);
}

#[test]
fn detail_albedo_scales_around_mid_grey() {
    assert_eq!(detail_albedo_factor(0, 1.0), 0.0);
    assert_eq!(detail_albedo_factor(64, 1.0), 0.5);
    assert!((detail_albedo_factor(255, 1.0) - 255.0 / 128.0).abs() < 1e-6);
    // Half the weight goes half the way.
    assert_eq!(detail_albedo_factor(64, 0.5), 0.75);
}

#[test]
fn detail_normal_decodes_to_a_unit_vector_tilted_by_its_weight() {
    let full = decode_detail_normal(255, DETAIL_NEUTRAL, 1.0);
    assert!((full.length() - 1.0).abs() < 1e-5);
    assert!(full.x > 0.99, "{full}");
    let half = decode_detail_normal(255, DETAIL_NEUTRAL, 0.5);
    assert!(half.x > 0.0 && half.x < full.x, "{half}");
}

#[test]
fn reoriented_blend_keeps_either_side_when_the_other_is_flat() {
    let tilted = Vec3::new(0.3, -0.2, 0.9).normalize();
    assert!((blend_detail_normal(tilted, Vec3::Z) - tilted).length() < 1e-6);
    assert!((blend_detail_normal(Vec3::Z, tilted) - tilted).length() < 1e-6);
}

#[test]
fn reoriented_blend_follows_the_base_slope() {
    // A detail bump on a sloped base leans further than either alone: the blend rotates the
    // detail onto the base instead of averaging the two.
    let base = Vec3::new(0.4, 0.0, 1.0).normalize();
    let detail = Vec3::new(0.4, 0.0, 1.0).normalize();
    let blended = blend_detail_normal(base, detail);
    assert!((blended.length() - 1.0).abs() < 1e-5);
    let angle = |n: Vec3| n.x.atan2(n.z);
    assert!(
        (angle(blended) - 2.0 * angle(base)).abs() < 1e-5,
        "{blended}: angles add"
    );
}

#[test]
fn more_steps_at_grazing_angles() {
    let parallax = Parallax::new(0.05).with_steps(8, 32);
    assert_eq!(parallax.steps_for(1.0), 8);
    assert_eq!(parallax.steps_for(0.0), 32);
    assert_eq!(parallax.steps_for(0.5), 20);
    let mut last = u32::MAX;
    for i in 0..=20 {
        let steps = parallax.steps_for(i as f32 / 20.0);
        assert!(steps <= last, "steps rise toward head-on views");
        last = steps;
    }
}

#[test]
fn step_counts_stay_in_range() {
    assert_eq!(Parallax::new(0.1).with_steps(0, 0).step_range(), (1, 1));
    assert_eq!(Parallax::new(0.1).with_steps(40, 10).step_range(), (40, 40));
    assert_eq!(
        Parallax::new(0.1).with_steps(8, 1000).step_range(),
        (8, MAX_PARALLAX_STEPS)
    );
}

#[test]
fn fades_out_between_its_distances() {
    let parallax = Parallax::new(0.05).with_fade(10.0, 20.0);
    assert_eq!(parallax.fade_at(0.0), 1.0);
    assert_eq!(parallax.fade_at(10.0), 1.0);
    assert_eq!(parallax.fade_at(15.0), 0.5);
    assert_eq!(parallax.fade_at(20.0), 0.0);
    assert_eq!(parallax.fade_at(100.0), 0.0);
    // A zero-width fade is a hard cut.
    let cut = Parallax::new(0.05).with_fade(5.0, 5.0);
    assert_eq!((cut.fade_at(4.9), cut.fade_at(5.0)), (1.0, 0.0));
    // So is one that ends before it starts, at its end.
    let early = Parallax::new(0.05).with_fade(10.0, 5.0);
    assert_eq!((early.fade_at(4.9), early.fade_at(7.0)), (1.0, 0.0));
}

#[test]
fn a_surface_at_full_height_does_not_shift() {
    let parallax = Parallax::new(0.1);
    let uv = Vec2::new(0.3, 0.6);
    assert_eq!(parallax.trace(|_| 1.0, uv, viewer(70.0)), uv);
}

#[test]
fn a_uniformly_recessed_surface_shifts_by_scale_times_tangent() {
    let parallax = Parallax::new(0.1);
    for degrees in [0.0_f32, 30.0, 60.0, 75.0] {
        let uv = Vec2::new(0.5, 0.5);
        let hit = parallax.trace(|_| 0.0, uv, viewer(degrees));
        // Seen from the `+u` side, the ray travels toward `-u` as it sinks.
        let expected = uv - Vec2::new(0.1 * degrees.to_radians().tan(), 0.0);
        assert_close(hit, expected, 1e-5, &format!("{degrees} degrees"));
    }
}

#[test]
fn zero_scale_is_off() {
    let parallax = Parallax::new(0.0);
    assert!(!parallax.is_active());
    let uv = Vec2::new(0.25, 0.75);
    assert_eq!(parallax.trace(|_| 0.0, uv, viewer(60.0)), uv);
}

#[test]
fn refinement_finds_a_sloped_floor_between_layers() {
    // A floor sinking linearly toward `-u`, depth 2 (0.5 - u), seen from the `+u` side at 45
    // degrees with 4 layers. From u = 0.4 the ray is at u = 0.4 - 0.2 d and the floor at depth
    // 0.2 + 0.4 d: they meet at d = 1/3, between the layers at 0.25 and 0.5.
    let height = |p: Vec2| (1.0 - 2.0 * (0.5 - p.x)).clamp(0.0, 1.0);
    let parallax = Parallax::new(0.2).with_steps(4, 4);
    let hit = parallax.trace(height, Vec2::new(0.4, 0.5), viewer(45.0));
    let exact = Vec2::new(0.4 - 0.2 / 3.0, 0.5);
    assert_close(hit, exact, 1e-4, "refined hit");
    // The layer the march stops at, d = 0.5, is a third of a layer short of it.
    let stopped = Vec2::new(0.4 - 0.1, 0.5);
    assert!((stopped - exact).length() > 0.03);
}

#[test]
fn a_step_hides_the_floor_behind_its_wall() {
    // High (surface) for u < 0.5, recessed beyond. A viewer on the `+u` side looking toward
    // the wall sees the wall's top colour for entry points up to `scale * tan` past the edge.
    let height = |p: Vec2| if p.x < 0.5 { 1.0 } else { 0.0 };
    let parallax = Parallax::new(0.1).with_steps(64, 64);
    let view = viewer(60.0);
    let reach = 0.1 * 60.0_f32.to_radians().tan();
    let layer = reach / 64.0;
    let hidden = parallax.trace(height, Vec2::new(0.5 + reach - 2.0 * layer, 0.5), view);
    // The refinement blends depths, not positions, so at a vertical wall it lands within a
    // layer of the edge rather than on it.
    assert!(
        hidden.x < 0.5 + layer,
        "inside the reach the wall is hit: {hidden}"
    );
    let seen = parallax.trace(height, Vec2::new(0.5 + reach + 2.0 * layer, 0.5), view);
    assert!(seen.x > 0.5, "past the reach the floor is seen: {seen}");
}

#[test]
fn surface_detail_needs_an_active_layer() {
    let texture = TextureId::from_raw(3);
    let normal = TextureId::from_raw(4);
    let plain = StandardMaterial::default();
    assert!(!plain.has_surface_detail());
    assert!(
        plain
            .with_detail_map(DetailMap::new(texture))
            .has_surface_detail()
    );
    let off = DetailMap::new(texture)
        .with_albedo_strength(0.0)
        .with_normal_strength(0.0);
    assert!(!plain.with_detail_map(off).has_surface_detail());
    // Parallax reads the normal map's alpha, so it needs one, and a non-zero scale.
    assert!(
        !plain
            .with_parallax(Parallax::new(0.05))
            .has_surface_detail()
    );
    let mapped = plain.with_normal_map(normal);
    assert!(
        mapped
            .with_parallax(Parallax::new(0.05))
            .has_surface_detail()
    );
    assert!(
        !mapped
            .with_parallax(Parallax::new(0.0))
            .has_surface_detail()
    );
}
