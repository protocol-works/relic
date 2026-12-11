use std::f32::consts::{FRAC_PI_2, PI};

use glam::{Quat, Vec2, Vec3};

use super::arcball::ArcballEffect;
use super::map::MapEffect;
use super::*;

const VIEWPORT: Vec2 = Vec2::new(1280.0, 720.0);
const ASPECT: f32 = 1280.0 / 720.0;

fn press(button: PointerButton, x: f32, y: f32) -> PointerEvent {
    PointerEvent::Press {
        button,
        cursor: Vec2::new(x, y),
    }
}

fn move_to(x: f32, y: f32) -> PointerEvent {
    PointerEvent::Move {
        cursor: Vec2::new(x, y),
    }
}

fn settle_map(map: &mut MapControls) {
    for _ in 0..600 {
        map.step(1.0 / 60.0);
    }
    assert!(map.is_settled(1e-3), "{map:?}");
}

fn settle_arcball(arcball: &mut ArcballControls) {
    for _ in 0..600 {
        arcball.step(1.0 / 60.0);
    }
    assert!(arcball.is_settled(1e-4), "{arcball:?}");
}

/// Where `world` lands on screen for the settled camera, in pixels.
fn on_screen(camera: &relic_core::Camera, world: Vec3) -> Vec2 {
    let [x, y] = camera
        .project_to_screen(world, VIEWPORT.x, VIEWPORT.y)
        .expect("point is in front of the camera");
    Vec2::new(x, y)
}

// ---------------------------------------------------------------------------------------------
// MapControls
// ---------------------------------------------------------------------------------------------

#[test]
fn map_pan_keeps_the_grabbed_ground_point_under_the_cursor() {
    let mut map = MapControls::new(Vec3::new(3.0, 0.0, -2.0), 25.0).with_yaw_pitch(0.7, 0.8);
    let start = Vec2::new(500.0, 420.0);
    let grabbed = map.ground_point(start, VIEWPORT).unwrap();
    assert!(grabbed.y.abs() < 1e-6);

    map.pointer(press(PointerButton::Primary, start.x, start.y), VIEWPORT);
    assert_eq!(map.drag(), MapDrag::Panning { anchor: grabbed });
    // Several moves, as a real drag delivers them; each one re-anchors exactly.
    for cursor in [(560.0, 400.0), (700.0, 380.0), (905.0, 515.0)] {
        map.pointer(move_to(cursor.0, cursor.1), VIEWPORT);
    }
    map.pointer(PointerEvent::Release, VIEWPORT);
    assert_eq!(map.drag(), MapDrag::Idle);
    settle_map(&mut map);

    let screen = on_screen(&map.camera(ASPECT), grabbed);
    assert!(
        screen.distance(Vec2::new(905.0, 515.0)) < 0.5,
        "grabbed point is at {screen}, cursor at (905, 515)"
    );
    // Panning slides along the ground and changes nothing else.
    assert!(map.focus.value.y.abs() < 1e-6);
    assert!((map.yaw.value - 0.7).abs() < 1e-6 && (map.pitch.value - 0.8).abs() < 1e-6);
    assert!((map.distance.value - 25.0).abs() < 1e-4);
}

#[test]
fn map_zoom_keeps_the_ground_under_the_cursor_fixed() {
    let mut map = MapControls::new(Vec3::ZERO, 40.0).with_yaw_pitch(-0.4, 1.0);
    let cursor = Vec2::new(980.0, 250.0);
    let pivot = map.ground_point(cursor, VIEWPORT).unwrap();

    for _ in 0..5 {
        map.zoom_at(cursor, VIEWPORT, 0.75);
    }
    settle_map(&mut map);
    assert!((map.distance.value - 40.0 * 0.75f32.powi(5)).abs() < 1e-3);
    let screen = on_screen(&map.camera(ASPECT), pivot);
    assert!(screen.distance(cursor) < 0.5, "pivot drifted to {screen}");
    assert!(
        map.focus.value.distance(pivot) < Vec3::ZERO.distance(pivot),
        "the view moved toward the cursor"
    );

    // Hitting a distance limit scales by what was actually applied, so the pivot still holds.
    let mut limited = MapControls::new(Vec3::ZERO, 40.0).with_distance_limits(30.0, 50.0);
    let pivot = limited.ground_point(cursor, VIEWPORT).unwrap();
    limited.zoom_at(cursor, VIEWPORT, 0.1);
    settle_map(&mut limited);
    assert!((limited.distance.value - 30.0).abs() < 1e-3);
    assert!(on_screen(&limited.camera(ASPECT), pivot).distance(cursor) < 0.5);

    // Over the sky there is no pivot: the distance changes and the focus stays put.
    let mut low = MapControls::new(Vec3::ZERO, 40.0).with_yaw_pitch(0.0, 0.25);
    assert_eq!(low.ground_point(Vec2::new(640.0, 5.0), VIEWPORT), None);
    low.zoom_at(Vec2::new(640.0, 5.0), VIEWPORT, 0.5);
    assert_eq!(low.focus.target, Vec3::ZERO);
    assert!((low.distance.target - 20.0).abs() < 1e-5);
}

#[test]
fn map_rotation_respects_pitch_limits_and_stays_above_ground() {
    let mut map = MapControls::new(Vec3::new(0.0, 2.0, 0.0), 10.0).with_pitch_limits(0.3, 1.2);
    assert!((map.ground_height() - 2.0).abs() < f32::EPSILON);

    map.pointer(press(PointerButton::Secondary, 600.0, 300.0), VIEWPORT);
    map.pointer(move_to(400.0, 5000.0), VIEWPORT);
    assert!(
        (map.pitch.target - 1.2).abs() < 1e-6,
        "dragging down tilts toward top-down"
    );
    assert!(
        (map.yaw.target - 1.0).abs() < 1e-5,
        "200 px left at 0.005 rad/px"
    );
    map.pointer(move_to(400.0, -9000.0), VIEWPORT);
    assert!((map.pitch.target - 0.3).abs() < 1e-6);
    map.pointer(PointerEvent::Release, VIEWPORT);

    for _ in 0..600 {
        map.step(1.0 / 60.0);
        assert!(
            map.eye().y > 2.0,
            "the eye never dips below the ground plane"
        );
    }
    // Limits passed in the wrong order or out of range are repaired.
    let repaired = MapControls::new(Vec3::ZERO, 10.0).with_pitch_limits(9.0, -1.0);
    assert!(repaired.pitch_limits.0 < repaired.pitch_limits.1);
    assert!(repaired.pitch_limits.1 < FRAC_PI_2);
}

#[test]
fn map_keyboard_pan_follows_the_heading() {
    let mut north = MapControls::new(Vec3::ZERO, 10.0);
    north.pan_by(2.0, 5.0);
    assert!(
        north
            .focus
            .target
            .abs_diff_eq(Vec3::new(2.0, 0.0, -5.0), 1e-6)
    );

    // Facing east (the eye sits to the west), "forward" is +X and "right" is +Z.
    let mut east = MapControls::new(Vec3::ZERO, 10.0).with_yaw_pitch(-FRAC_PI_2, 0.9);
    east.pan_by(2.0, 5.0);
    assert!(
        east.focus
            .target
            .abs_diff_eq(Vec3::new(5.0, 0.0, 2.0), 1e-5)
    );

    let raised = MapControls::new(Vec3::ZERO, 10.0).with_ground_height(4.0);
    assert!((raised.focus.value.y - 4.0).abs() < f32::EPSILON);
    let hit = raised.ground_point(VIEWPORT * 0.5, VIEWPORT).unwrap();
    assert!(hit.abs_diff_eq(Vec3::new(0.0, 4.0, 0.0), 1e-3), "{hit}");
}

#[test]
fn map_drag_transitions_are_pure_and_phase_valid() {
    let ground = |cursor: Vec2| (cursor.y > 100.0).then_some(Vec3::new(cursor.x, 0.0, cursor.y));
    let idle = MapDrag::Idle;

    assert_eq!(
        idle.transition(move_to(1.0, 2.0), ground),
        (idle, MapEffect::None)
    );
    assert_eq!(
        idle.transition(PointerEvent::Release, ground),
        (idle, MapEffect::None)
    );

    // A press over the sky has nothing to hold on to.
    let sky = idle.transition(press(PointerButton::Primary, 300.0, 50.0), ground);
    assert_eq!(sky, (idle, MapEffect::None));

    let (panning, effect) = idle.transition(press(PointerButton::Primary, 300.0, 200.0), ground);
    let anchor = Vec3::new(300.0, 0.0, 200.0);
    assert_eq!(
        (panning, effect),
        (MapDrag::Panning { anchor }, MapEffect::None)
    );
    let (still, effect) = panning.transition(move_to(310.0, 260.0), ground);
    assert_eq!(still, panning, "the anchor is fixed for the whole drag");
    assert_eq!(effect, MapEffect::Pan(Vec3::new(-10.0, 0.0, -60.0)));
    // Sweeping over the sky mid-drag pauses the pan without ending it.
    assert_eq!(
        panning.transition(move_to(310.0, 20.0), ground),
        (panning, MapEffect::None)
    );
    assert_eq!(
        panning.transition(PointerEvent::Release, ground),
        (idle, MapEffect::None)
    );

    let (rotating, _) = idle.transition(press(PointerButton::Secondary, 10.0, 10.0), ground);
    let (next, effect) = rotating.transition(move_to(25.0, 4.0), ground);
    assert_eq!(
        next,
        MapDrag::Rotating {
            last: Vec2::new(25.0, 4.0)
        }
    );
    assert_eq!(effect, MapEffect::Rotate(Vec2::new(15.0, -6.0)));
}

#[test]
fn map_eases_to_its_goal_and_then_rests() {
    let mut map = MapControls::new(Vec3::ZERO, 20.0);
    assert!(map.is_settled(1e-4), "a new rig is at rest");
    map.rotate_by(1.0, 0.2);
    map.zoom_by(0.5);
    assert!(!map.is_settled(1e-4));

    let mut previous = map.distance.value;
    map.step(1.0 / 60.0);
    assert!(
        map.distance.value < previous && map.distance.value > 10.0,
        "eased, not snapped"
    );
    for _ in 0..600 {
        previous = map.distance.value;
        map.step(1.0 / 60.0);
        assert!(map.distance.value <= previous + 1e-5, "no overshoot");
    }
    assert!(map.is_settled(1e-4));
    assert!((map.yaw.value - 1.0).abs() < 1e-4);
}

#[test]
fn map_is_unsettled_while_any_one_component_is_moving() {
    // A host stops redrawing on `is_settled`, so each spring has to keep it awake on its own.
    let rest = MapControls::new(Vec3::ZERO, 20.0);
    assert!(rest.is_settled(1e-4));

    let mut turning = rest;
    turning.rotate_by(0.5, 0.0);
    assert!(!turning.is_settled(1e-4), "yaw alone");

    let mut tilting = rest;
    tilting.rotate_by(0.0, 0.3);
    assert!(!tilting.is_settled(1e-4), "pitch alone");

    let mut zooming = rest;
    zooming.zoom_by(0.5);
    assert!(!zooming.is_settled(1e-4), "distance alone");

    let mut panning = rest;
    panning.pan_by(3.0, 0.0);
    assert!(!panning.is_settled(1e-4), "focus alone");
}

#[test]
fn map_ignores_ground_hits_beyond_its_reach() {
    // Just under the horizon one pixel spans hundreds of units of ground; a pan or zoom anchored
    // there would fling the view away.
    let mut map = MapControls::new(Vec3::ZERO, 10.0).with_yaw_pitch(0.0, 0.25);
    let near_horizon = Vec2::new(640.0, 128.0);
    let ray = map
        .camera(ASPECT)
        .screen_ray(near_horizon.x, near_horizon.y, VIEWPORT.x, VIEWPORT.y);
    let distance = ray
        .intersect_plane(Vec3::Y, 0.0)
        .expect("the cursor is below the horizon");
    assert!(distance > 60.0 * 10.0, "hit {distance} units away");

    assert_eq!(map.ground_point(near_horizon, VIEWPORT), None);
    map.pointer(
        press(PointerButton::Primary, near_horizon.x, near_horizon.y),
        VIEWPORT,
    );
    assert_eq!(map.drag(), MapDrag::Idle, "nothing close enough to hold");
    assert!(
        map.ground_point(Vec2::new(640.0, 200.0), VIEWPORT)
            .is_some()
    );
}

#[test]
fn map_starting_pitch_is_clamped_to_the_limits() {
    let steep = MapControls::new(Vec3::ZERO, 10.0).with_yaw_pitch(0.0, 3.0);
    assert!(
        (steep.pitch.value - 1.5).abs() < 1e-6,
        "{}",
        steep.pitch.value
    );

    let flat = MapControls::new(Vec3::ZERO, 10.0).with_yaw_pitch(0.0, -1.0);
    assert!(
        (flat.pitch.value - 0.2).abs() < 1e-6,
        "{}",
        flat.pitch.value
    );
    assert!(flat.eye().y > 0.0, "the eye starts above the ground");
}

#[test]
fn map_skips_time_steps_that_are_not_finite_and_positive() {
    // One bad frame time from a host must not poison the pose for good.
    let mut map = MapControls::new(Vec3::ZERO, 20.0);
    map.rotate_by(0.4, 0.1);
    map.zoom_by(0.5);
    map.pan_by(2.0, 1.0);
    let before = map;

    for dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0, 0.0] {
        map.step(dt);
        assert_eq!(map, before, "step({dt}) changed the rig");
    }
    settle_map(&mut map);
    assert!(map.camera(ASPECT).view_matrix().is_finite());
}

#[test]
fn map_drops_pointer_events_with_a_non_finite_cursor() {
    let mut map = MapControls::new(Vec3::ZERO, 20.0);
    map.pointer(press(PointerButton::Secondary, 600.0, 300.0), VIEWPORT);
    let rotating = MapDrag::Rotating {
        last: Vec2::new(600.0, 300.0),
    };

    for bad in [f32::NAN, f32::INFINITY] {
        map.pointer(move_to(bad, 300.0), VIEWPORT);
        map.pointer(press(PointerButton::Primary, 640.0, bad), VIEWPORT);
        assert_eq!(
            map.drag(),
            rotating,
            "the drag carries on from the last good cursor"
        );
        assert!(map.yaw.target.is_finite() && map.pitch.target.is_finite());
    }

    map.pointer(move_to(500.0, 300.0), VIEWPORT);
    assert!(
        (map.yaw.target - 0.5).abs() < 1e-6,
        "100 px left of the last good cursor, got {}",
        map.yaw.target
    );
}

#[test]
fn map_limits_written_in_any_order_never_panic() {
    // The limit fields are public, so nothing stops a host from writing them backwards.
    let mut map = MapControls::new(Vec3::ZERO, 20.0);
    map.pitch_limits = (1.2, 0.3);
    map.rotate_by(0.0, 5.0);
    assert!((map.pitch.target - 1.2).abs() < 1e-6);
    map.rotate_by(0.0, -5.0);
    assert!((map.pitch.target - 0.3).abs() < 1e-6);

    map.distance_limits = (50.0, 5.0);
    map.zoom_by(100.0);
    assert!((map.distance.target - 50.0).abs() < 1e-6);
    map.zoom_by(1e-6);
    assert!((map.distance.target - 5.0).abs() < 1e-6);

    let mut backwards = MapControls::new(Vec3::ZERO, 20.0);
    backwards.pitch_limits = (1.2, 0.3);
    assert!((backwards.with_yaw_pitch(0.0, 2.0).pitch.value - 1.2).abs() < 1e-6);

    // Out-of-range limits are pulled in: the eye stays above the ground, off the vertical, and
    // at least `1e-3` from the focus.
    map.pitch_limits = (-1.0, 9.0);
    map.rotate_by(0.0, 9.0);
    assert!((map.pitch.target - 1.56).abs() < 1e-6);
    map.rotate_by(0.0, -18.0);
    assert!((map.pitch.target - 0.01).abs() < 1e-6);
    map.distance_limits = (0.0, 10.0);
    map.zoom_by(0.0);
    assert!((map.distance.target - 1e-3).abs() < 1e-9);

    // A NaN bound means no bound on that side; it does not drag the other bound along.
    let open_below = MapControls::new(Vec3::ZERO, 20.0).with_distance_limits(f32::NAN, 50.0);
    assert!((open_below.distance.value - 20.0).abs() < 1e-6);
    assert!((open_below.distance_limits.1 - 50.0).abs() < 1e-6);
    let open_above = MapControls::new(Vec3::ZERO, 20.0).with_pitch_limits(0.5, f32::NAN);
    assert_eq!(open_above.pitch_limits, (0.5, 1.56));

    let no_bounds = MapControls::new(Vec3::ZERO, 20.0).with_pitch_limits(f32::NAN, f32::NAN);
    assert_eq!(no_bounds.pitch_limits, (0.01, 1.56));
    assert!(no_bounds.pitch.value.is_finite());
    let mut no_field = MapControls::new(Vec3::ZERO, 20.0);
    no_field.pitch_limits = (f32::NAN, f32::NAN);
    no_field.distance_limits = (f32::NAN, f32::NAN);
    no_field.rotate_by(0.0, 0.1);
    no_field.zoom_by(0.5);
    assert!((no_field.pitch.target - 1.0).abs() < 1e-6);
    assert!((no_field.distance.target - 10.0).abs() < 1e-6);
}

// ---------------------------------------------------------------------------------------------
// ArcballControls
// ---------------------------------------------------------------------------------------------

#[test]
fn arcball_points_lie_on_a_continuous_unit_surface() {
    let center = arcball_point(VIEWPORT * 0.5, VIEWPORT);
    assert!(center.abs_diff_eq(Vec3::Z, 1e-6));

    // 360 px is the ball's radius: right on the rim the point lies in the screen plane's sheet.
    let right = arcball_point(Vec2::new(640.0 + 180.0, 360.0), VIEWPORT);
    assert!(right.x > 0.0 && right.y.abs() < 1e-6 && right.z > 0.0);
    let up = arcball_point(Vec2::new(640.0, 360.0 - 180.0), VIEWPORT);
    assert!(up.y > 0.0, "screen up is +Y");

    let mut previous = center;
    for step in 1..=200 {
        let cursor = Vec2::new(640.0 + step as f32 * 6.0, 360.0);
        let point = arcball_point(cursor, VIEWPORT);
        assert!((point.length() - 1.0).abs() < 1e-5);
        assert!(
            point.z > 0.0,
            "the sheet never reaches the back of the ball"
        );
        assert!(point.angle_between(previous) < 0.05, "no jump at {cursor}");
        previous = point;
    }
    assert!(arcball_point(Vec2::ZERO, Vec2::ZERO).is_finite());
}

#[test]
fn arcball_drag_carries_the_grabbed_point_to_the_cursor() {
    let start = Quat::from_euler(glam::EulerRot::YXZ, 0.6, -0.4, 0.2);
    let mut arcball = ArcballControls::new(Vec3::new(1.0, 2.0, 3.0), 8.0).with_orientation(start);
    let from = Vec2::new(520.0, 300.0);
    let to = Vec2::new(760.0, 455.0);
    let grabbed_world = start * arcball_point(from, VIEWPORT);

    arcball.pointer(press(PointerButton::Primary, from.x, from.y), VIEWPORT);
    arcball.pointer(move_to(600.0, 340.0), VIEWPORT);
    arcball.pointer(move_to(to.x, to.y), VIEWPORT);
    arcball.pointer(PointerEvent::Release, VIEWPORT);
    settle_arcball(&mut arcball);

    let in_camera = arcball.orientation().inverse() * grabbed_world;
    assert!(
        in_camera.abs_diff_eq(arcball_point(to, VIEWPORT), 1e-4),
        "grabbed direction ended at {in_camera}"
    );
    // Turning never moves the focus or changes the distance.
    assert!((arcball.eye().distance(Vec3::new(1.0, 2.0, 3.0)) - 8.0).abs() < 1e-4);
    assert_eq!(arcball.focus.value, Vec3::new(1.0, 2.0, 3.0));
}

#[test]
fn arcball_turns_through_the_poles_without_locking() {
    let mut arcball = ArcballControls::new(Vec3::ZERO, 5.0);
    arcball.responsiveness = 0.0;
    let stroke = Quat::from_rotation_arc(
        arcball_point(Vec2::new(640.0, 360.0), VIEWPORT),
        arcball_point(Vec2::new(640.0, 180.0), VIEWPORT),
    )
    .inverse();
    let mut expected = Quat::IDENTITY;

    // Forty upward strokes: more than three full turns over the top.
    let mut previous_up = Vec3::Y;
    for _ in 0..40 {
        arcball.pointer(press(PointerButton::Primary, 640.0, 360.0), VIEWPORT);
        arcball.pointer(move_to(640.0, 180.0), VIEWPORT);
        arcball.pointer(PointerEvent::Release, VIEWPORT);
        arcball.step(1.0 / 60.0);
        expected = (expected * stroke).normalize();

        let camera = arcball.camera(ASPECT);
        assert!(camera.view_matrix().is_finite());
        assert!((arcball.orientation().length() - 1.0).abs() < 1e-5);
        let forward = (camera.target - camera.eye).normalize();
        assert!(
            camera.up.dot(forward).abs() < 1e-4,
            "up stays perpendicular to the view"
        );
        assert!(
            camera.up.x.abs() < 1e-4,
            "a vertical stroke never yaws or rolls"
        );
        assert!(
            camera.up.angle_between(previous_up) < 0.6,
            "each stroke turns by the same angle"
        );
        previous_up = camera.up;
    }
    assert!(arcball.orientation().angle_between(expected) < 1e-3);
    assert!(stroke.to_axis_angle().1 * 40.0 > 3.0 * 2.0 * PI);
}

#[test]
fn arcball_roll_pan_and_zoom() {
    let mut arcball = ArcballControls::new(Vec3::ZERO, 10.0).with_distance_limits(2.0, 20.0);
    arcball.responsiveness = 0.0;

    arcball.roll_by(FRAC_PI_2);
    arcball.step(0.0);
    let camera = arcball.camera(ASPECT);
    assert!(
        camera.eye.abs_diff_eq(Vec3::new(0.0, 0.0, 10.0), 1e-5),
        "rolling keeps the eye"
    );
    assert!(
        camera.up.abs_diff_eq(Vec3::NEG_X, 1e-5),
        "up is now {}",
        camera.up
    );

    // With the view rolled a quarter turn, dragging right on screen moves the focus along world
    // -Y... as seen from the rolled camera, whose right axis is world +Y.
    arcball.pointer(press(PointerButton::Secondary, 100.0, 100.0), VIEWPORT);
    arcball.pointer(move_to(172.0, 100.0), VIEWPORT);
    arcball.pointer(PointerEvent::Release, VIEWPORT);
    let world_per_px = 10.0 * 2.0 * (0.75f32 * 0.5).tan() / 720.0;
    assert!(
        arcball
            .focus
            .target
            .abs_diff_eq(Vec3::new(0.0, -72.0 * world_per_px, 0.0), 1e-5),
        "{}",
        arcball.focus.target
    );

    arcball.zoom_by(0.01);
    assert!((arcball.distance.target - 2.0).abs() < 1e-6);
    arcball.zoom_by(1e6);
    assert!((arcball.distance.target - 20.0).abs() < 1e-6);

    let tilted = ArcballControls::new(Vec3::ZERO, 4.0).with_yaw_pitch(0.5, 0.3);
    let expected = Vec3::new(
        0.5f32.sin() * 0.3f32.cos(),
        0.3f32.sin(),
        0.5f32.cos() * 0.3f32.cos(),
    );
    assert!(
        tilted.eye().abs_diff_eq(expected * 4.0, 1e-5),
        "same angles as SpringCamera"
    );
}

#[test]
fn arcball_drag_transitions_are_pure_and_phase_valid() {
    let idle = ArcballDrag::Idle;
    let q = Quat::from_rotation_y(0.3);
    assert_eq!(
        idle.transition(move_to(5.0, 5.0), q, VIEWPORT),
        (idle, ArcballEffect::None)
    );

    let (rotating, effect) =
        idle.transition(press(PointerButton::Primary, 640.0, 360.0), q, VIEWPORT);
    assert_eq!(effect, ArcballEffect::None);
    assert_eq!(
        rotating,
        ArcballDrag::Rotating {
            anchor: Vec3::Z,
            start: q
        }
    );

    // Moves are measured from the press, so returning to it restores the start exactly.
    let (still, away) = rotating.transition(move_to(900.0, 200.0), Quat::IDENTITY, VIEWPORT);
    assert_eq!(still, rotating);
    assert!(matches!(away, ArcballEffect::Orient(o) if o.angle_between(q) > 0.3));
    let (_, back) = rotating.transition(move_to(640.0, 360.0), Quat::IDENTITY, VIEWPORT);
    assert!(matches!(back, ArcballEffect::Orient(o) if o.angle_between(q) < 1e-6));

    let (panning, _) = idle.transition(press(PointerButton::Secondary, 10.0, 20.0), q, VIEWPORT);
    let (next, effect) = panning.transition(move_to(13.0, 16.0), q, VIEWPORT);
    assert_eq!(
        next,
        ArcballDrag::Panning {
            last: Vec2::new(13.0, 16.0)
        }
    );
    assert_eq!(effect, ArcballEffect::Pan(Vec2::new(3.0, -4.0)));
    assert_eq!(
        next.transition(PointerEvent::Release, q, VIEWPORT),
        (idle, ArcballEffect::None)
    );
}

#[test]
fn arcball_easing_is_independent_of_step_size_and_comes_to_rest() {
    let goal = Quat::from_euler(glam::EulerRot::XYZ, 1.0, -2.0, 0.5);
    let mut coarse = ArcballControls::new(Vec3::ZERO, 5.0);
    coarse.rotate_by(goal);
    let mut fine = coarse;
    assert!(!coarse.is_settled(1e-4));

    coarse.step(0.1);
    for _ in 0..10 {
        fine.step(0.01);
    }
    assert!(coarse.orientation().angle_between(fine.orientation()) < 1e-4);
    let remaining = coarse.orientation().angle_between(goal);
    assert!(
        remaining > 0.01 && remaining < goal.to_axis_angle().1,
        "partway there"
    );

    settle_arcball(&mut coarse);
    assert_eq!(
        coarse.orientation(),
        coarse.goal_orientation(),
        "snaps exactly onto the goal"
    );
    assert!(
        ArcballControls::new(Vec3::ZERO, 5.0)
            .with_orientation(Quat::from_xyzw(0.0, 0.0, 0.0, 0.0))
            .camera(1.0)
            .view_matrix()
            .is_finite()
    );
}

#[test]
fn arcball_comes_to_rest_from_any_orientation() {
    // Hosts idle on `is_settled(1e-4)`. A unit quaternion whose length rounds just under one must
    // not read as a residual angle, or the view redraws forever.
    for i in 0..600 {
        let t = i as f32;
        let start = Quat::from_euler(glam::EulerRot::YXZ, t * 0.731, t * 0.377, t * 0.193);
        let turn = Quat::from_euler(glam::EulerRot::XYZ, t * 0.211, -t * 0.587, t * 0.449);

        let mut arcball = ArcballControls::new(Vec3::ZERO, 5.0).with_orientation(start);
        assert!(arcball.is_settled(0.0), "a new rig is at rest (pose {i})");

        arcball.rotate_by(turn);
        for _ in 0..600 {
            arcball.step(1.0 / 60.0);
        }
        assert!(arcball.is_settled(1e-4), "pose {i}: {arcball:?}");
        assert!(arcball.is_settled(0.0), "pose {i} snapped onto its goal");
    }
}

#[test]
fn arcball_is_unsettled_while_any_one_component_is_moving() {
    let rest = ArcballControls::new(Vec3::ZERO, 10.0);
    assert!(rest.is_settled(1e-4));

    let mut turning = rest;
    turning.rotate_by(Quat::from_rotation_y(0.5));
    assert!(!turning.is_settled(1e-4), "orientation alone");

    let mut zooming = rest;
    zooming.zoom_by(0.5);
    assert!(!zooming.is_settled(1e-4), "distance alone");

    let mut panning = rest;
    panning.pan_pixels(80.0, 0.0, VIEWPORT.y);
    assert!(!panning.is_settled(1e-4), "focus alone");
}

#[test]
fn arcball_rotation_is_applied_in_camera_space() {
    // Yawed a quarter turn, the eye sits on world +X. A pitch about the camera's own right axis
    // lifts the eye off that axis; the same rotation about world +X would leave it where it is.
    let mut arcball = ArcballControls::new(Vec3::ZERO, 10.0).with_yaw_pitch(FRAC_PI_2, 0.0);
    arcball.responsiveness = 0.0;
    assert!(arcball.eye().abs_diff_eq(Vec3::new(10.0, 0.0, 0.0), 1e-5));

    arcball.rotate_by(Quat::from_rotation_x(-0.5));
    arcball.step(1.0 / 60.0);
    let expected = Vec3::new(0.5f32.cos(), 0.5f32.sin(), 0.0) * 10.0;
    assert!(
        arcball.eye().abs_diff_eq(expected, 1e-4),
        "{}",
        arcball.eye()
    );
}

#[test]
fn arcball_skips_time_steps_that_are_not_finite_and_positive() {
    let mut arcball = ArcballControls::new(Vec3::ZERO, 10.0);
    arcball.rotate_by(Quat::from_rotation_y(0.8));
    arcball.zoom_by(0.5);
    arcball.pan_pixels(40.0, -25.0, VIEWPORT.y);
    let before = arcball;

    for dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0, 0.0] {
        arcball.step(dt);
        assert_eq!(arcball, before, "step({dt}) changed the rig");
    }
    settle_arcball(&mut arcball);
    assert!(arcball.camera(ASPECT).view_matrix().is_finite());
}

#[test]
fn arcball_drops_pointer_events_with_a_non_finite_cursor() {
    let mut arcball = ArcballControls::new(Vec3::ZERO, 10.0);
    arcball.pointer(press(PointerButton::Secondary, 100.0, 100.0), VIEWPORT);
    let panning = ArcballDrag::Panning {
        last: Vec2::new(100.0, 100.0),
    };

    for bad in [f32::NAN, f32::INFINITY] {
        arcball.pointer(move_to(bad, 100.0), VIEWPORT);
        arcball.pointer(press(PointerButton::Primary, 640.0, bad), VIEWPORT);
        assert_eq!(
            arcball.drag(),
            panning,
            "the drag carries on from the last good cursor"
        );
        assert_eq!(arcball.focus.target, Vec3::ZERO);
        assert_eq!(arcball.goal_orientation(), Quat::IDENTITY);
    }

    arcball.pointer(move_to(172.0, 100.0), VIEWPORT);
    assert!(arcball.focus.target.x < 0.0 && arcball.focus.target.is_finite());
}

#[test]
fn arcball_distance_limits_written_in_any_order_never_panic() {
    let mut arcball = ArcballControls::new(Vec3::ZERO, 20.0);
    arcball.distance_limits = (50.0, 5.0);
    arcball.zoom_by(100.0);
    assert!((arcball.distance.target - 50.0).abs() < 1e-6);
    arcball.zoom_by(1e-6);
    assert!((arcball.distance.target - 5.0).abs() < 1e-6);

    arcball.distance_limits = (f32::NAN, f32::NAN);
    arcball.zoom_by(2.0);
    assert!((arcball.distance.target - 10.0).abs() < 1e-6);
}

// ---------------------------------------------------------------------------------------------
// FlyControls
// ---------------------------------------------------------------------------------------------

fn thrust(x: f32, y: f32, z: f32) -> FlyInput {
    FlyInput {
        thrust: Vec3::new(x, y, z),
        ..FlyInput::default()
    }
}

#[test]
fn fly_thrust_moves_along_the_camera_axes() {
    let mut fly =
        FlyControls::new(Vec3::new(0.0, 2.0, 0.0), Vec3::new(10.0, 2.0, 0.0)).with_speed(6.0);
    assert!(fly.forward().abs_diff_eq(Vec3::X, 1e-6));
    assert!(fly.is_settled(0.0));

    for _ in 0..240 {
        fly.step(&thrust(0.0, 0.0, 1.0), 1.0 / 60.0);
    }
    assert!(
        fly.velocity.abs_diff_eq(Vec3::new(6.0, 0.0, 0.0), 1e-3),
        "{}",
        fly.velocity
    );
    assert!(fly.position.x > 20.0 && (fly.position.y - 2.0).abs() < 1e-5);

    // Facing +X, "right" is +Z and "up" is +Y; a diagonal is no faster than an axis.
    let mut strafe = FlyControls::new(Vec3::ZERO, Vec3::X).with_speed(6.0);
    strafe.response = 0.0;
    strafe.step(&thrust(1.0, 1.0, 0.0), 1.0);
    let expected = Vec3::new(0.0, 1.0, 1.0).normalize() * 6.0;
    assert!(
        strafe.position.abs_diff_eq(expected, 1e-5),
        "{}",
        strafe.position
    );

    let mut boosted = FlyControls::new(Vec3::ZERO, Vec3::X).with_speed(6.0);
    boosted.response = 0.0;
    boosted.step(
        &FlyInput {
            boost: true,
            ..thrust(0.0, 0.0, 1.0)
        },
        0.5,
    );
    assert!(
        boosted
            .position
            .abs_diff_eq(Vec3::new(12.0, 0.0, 0.0), 1e-5)
    );
}

#[test]
fn fly_straight_path_does_not_depend_on_the_step_size() {
    // Steady thrust with no look or roll: the one case the closed-form integration makes exact.
    let input = thrust(0.3, -0.2, 1.0);
    let mut coarse = FlyControls::new(Vec3::ZERO, Vec3::new(1.0, 0.5, -2.0));
    let mut fine = coarse;

    for _ in 0..4 {
        coarse.step(&input, 0.25);
    }
    for _ in 0..400 {
        fine.step(&input, 0.0025);
    }
    assert!(
        coarse.position.abs_diff_eq(fine.position, 1e-3),
        "{} vs {}",
        coarse.position,
        fine.position
    );
    assert!(coarse.velocity.abs_diff_eq(fine.velocity, 1e-3));

    // Negative, zero, and non-finite time steps leave the camera where it is.
    let before = coarse;
    for dt in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        coarse.step(&FlyInput::default(), dt);
    }
    assert_eq!(coarse.position, before.position);
}

#[test]
fn fly_coasts_to_a_stop_when_thrust_is_released() {
    let mut fly = FlyControls::new(Vec3::ZERO, Vec3::NEG_Z);
    for _ in 0..60 {
        fly.step(&thrust(0.0, 0.0, 1.0), 1.0 / 60.0);
    }
    assert!(!fly.is_settled(1e-3));
    let released_at = fly.position;

    let mut speed = fly.velocity.length();
    for _ in 0..600 {
        fly.step(&FlyInput::default(), 1.0 / 60.0);
        assert!(fly.velocity.length() <= speed, "it only slows down");
        speed = fly.velocity.length();
    }
    assert_eq!(
        fly.velocity,
        Vec3::ZERO,
        "residual drift is cut off so the host can idle"
    );
    assert!(fly.is_settled(0.0));
    let coast = released_at.distance(fly.position);
    assert!(
        coast > 0.1 && coast < 5.0 / 8.0 + 1e-3,
        "coasts speed / response at most, got {coast}"
    );
}

#[test]
fn fly_look_turns_the_way_the_cursor_moves() {
    let look = |x: f32, y: f32| FlyInput {
        look: Vec2::new(x, y),
        ..FlyInput::default()
    };
    let mut fly = FlyControls::new(Vec3::ZERO, Vec3::NEG_Z);

    fly.step(&look(100.0, 0.0), 1.0 / 60.0);
    assert!(
        fly.forward().x > 0.25 && fly.forward().y.abs() < 1e-6,
        "cursor right looks right"
    );
    fly.step(&look(-100.0, 0.0), 1.0 / 60.0);
    fly.step(&look(0.0, 100.0), 1.0 / 60.0);
    assert!(fly.forward().y < -0.25, "cursor down looks down");
    assert!(
        fly.position == Vec3::ZERO,
        "looking does not move the camera"
    );

    // Free flight can pitch straight through vertical and come out upside down.
    let mut looping = FlyControls::new(Vec3::ZERO, Vec3::NEG_Z);
    for _ in 0..105 {
        looping.step(&look(0.0, -10.0), 1.0 / 60.0);
    }
    let camera = looping.camera(1.0);
    assert!(
        looping.forward().z > 0.9,
        "it now faces backward, {}",
        looping.forward()
    );
    assert!(camera.up.y < -0.9, "and is inverted");
    assert!(camera.view_matrix().is_finite());

    // Roll tilts the horizon clockwise for positive input and leaves the view direction alone.
    let mut rolling = FlyControls::new(Vec3::ZERO, Vec3::NEG_Z);
    rolling.step(
        &FlyInput {
            roll: 1.0,
            ..FlyInput::default()
        },
        0.5,
    );
    assert!(rolling.forward().abs_diff_eq(Vec3::NEG_Z, 1e-6));
    let up = rolling.camera(1.0).up;
    assert!(
        up.x > 0.5 && up.y > 0.5,
        "the camera's up leans right, {up}"
    );
}

#[test]
fn fly_upright_mode_keeps_a_level_horizon_and_clamps_pitch() {
    let look = |x: f32, y: f32, roll: f32| FlyInput {
        look: Vec2::new(x, y),
        roll,
        ..FlyInput::default()
    };
    let mut walk = FlyControls::new(Vec3::ZERO, Vec3::new(1.0, 0.0, -1.0)).with_upright(true);
    assert!(walk.is_upright());

    for i in 0..500 {
        walk.step(
            &look(37.0, if i % 2 == 0 { -90.0 } else { 55.0 }, 1.0),
            1.0 / 60.0,
        );
        let right = walk.orientation() * Vec3::X;
        assert!(right.y.abs() < 1e-4, "the horizon tilted: {right}");
        assert!(walk.camera(1.0).up.y > 0.0, "never inverted");
    }
    for _ in 0..200 {
        walk.step(&look(0.0, -400.0, 0.0), 1.0 / 60.0);
    }
    let pitch = walk.forward().y.asin();
    assert!(
        (pitch - 1.5).abs() < 1e-3,
        "pitch stops at the limit, got {pitch}"
    );

    // Switching a rolled free camera to upright levels it without changing where it looks.
    let mut rolled = FlyControls::new(Vec3::ZERO, Vec3::new(0.3, 0.2, -1.0));
    rolled.step(&look(0.0, 0.0, 1.0), 0.7);
    let forward = rolled.forward();
    let levelled = rolled.with_upright(true);
    assert!(levelled.forward().abs_diff_eq(forward, 1e-5));
    assert!((levelled.orientation() * Vec3::X).y.abs() < 1e-5);
}

#[test]
fn fly_ignores_look_and_thrust_that_are_not_finite() {
    let mut fly = FlyControls::new(Vec3::new(1.0, 2.0, 3.0), Vec3::new(4.0, 2.0, -1.0));
    let before = fly;

    for bad in [f32::NAN, f32::INFINITY] {
        fly.step(
            &FlyInput {
                look: Vec2::new(bad, 12.0),
                ..FlyInput::default()
            },
            1.0 / 60.0,
        );
        assert_eq!(fly.orientation(), before.orientation(), "look {bad}");

        fly.step(&thrust(0.0, bad, 1.0), 1.0 / 60.0);
        assert_eq!(fly.position, before.position, "thrust {bad}");
        assert_eq!(fly.velocity, Vec3::ZERO);
    }
}
