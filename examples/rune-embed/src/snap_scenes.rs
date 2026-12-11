//! Rune named snapshot scenes (`--scene <name>`, `--list-scenes`): each puts the app in a settled
//! state of one engine scene for `--ui-snap` and `--tree`.

use super::*;

pub(crate) fn sync_startup_postfx(s: &mut AppState) {
    if let Some(postfx) = START_CONFIG.get().and_then(|c| c.postfx) {
        s.postfx_enabled = postfx;
    }
}

pub(crate) fn scene_sculpture(s: &mut AppState) {
    s.set_scene(SceneKind::Sculpture);
    sync_startup_postfx(s);
    s.rig.step(2.0);
    s.step(1.0 / 60.0);
}

pub(crate) fn scene_shattered(s: &mut AppState) {
    s.set_scene(SceneKind::Sculpture);
    sync_startup_postfx(s);
    s.rig.step(2.0);
    let p0 = s.relic.tiles()[42].home_pos;
    let p1 = s.relic.tiles()[186].home_pos;
    let _ = s.relic.shatter_around(42, p0, SHATTER_BITE);
    let _ = s.relic.shatter_around(186, p1, SHATTER_BITE);
    for _ in 0..14 {
        s.step(1.0 / 60.0);
    }
}

pub(crate) fn scene_materials(s: &mut AppState) {
    s.set_scene(SceneKind::Materials);
    sync_startup_postfx(s);
    s.rig.step(2.0);
    s.step(1.0 / 60.0);
}

pub(crate) fn scene_materials_custom(s: &mut AppState) {
    s.set_scene(SceneKind::Materials);
    sync_startup_postfx(s);
    s.focus_swatch(2);
    s.gallery.set_albedo_tint(0x2ec486);
    s.gallery.set_param(PbrParam::Metallic, 0.92);
    s.gallery.set_param(PbrParam::Roughness, 0.14);
    s.gallery.set_param(PbrParam::Rim, 0.68);
    s.gallery.set_param(PbrParam::Emissive, 0.08);
    for _ in 0..40 {
        s.step(1.0 / 60.0);
    }
}

/// Aims a ray from the current camera eye at `target` (exact, independent of viewport size).
pub(crate) fn eye_ray(s: &AppState, target: Vec3) -> Ray {
    let origin = s.rig.eye();
    Ray {
        origin,
        dir: (target - origin).normalize_or(Vec3::NEG_Z),
    }
}

pub(crate) fn scene_tier1(s: &mut AppState) {
    s.set_scene(SceneKind::Tier1Lab);
    sync_startup_postfx(s);
    let home = SceneKind::Tier1Lab.home_camera_with_hud(true);
    s.rig
        .snap_to(home.focus, home.yaw, home.pitch, home.distance);
    if s.frame_stats.frames() <= 2 {
        for _ in 0..60 {
            s.frame_stats.record_frame(1.0 / 120.0);
        }
    }
    s.step(1.0 / 120.0);
    let ray = eye_ray(s, s.lab.torus_ring_point());
    let readout = s.lab.pick(&ray);
    s.lab.pin_hit(readout);
    s.refresh_cpu_render_stats();
}

pub(crate) fn scene_tier1_wireframe(s: &mut AppState) {
    scene_tier1(s);
    s.toggle_lab(LabToggle::Wireframe);
}

pub(crate) fn scene_tier2(s: &mut AppState) {
    s.set_scene(SceneKind::Tier2Lab);
    sync_startup_postfx(s);
    let home = SceneKind::Tier2Lab.home_camera_with_hud(true);
    s.rig
        .snap_to(home.focus, home.yaw, home.pitch, home.distance);
    if s.frame_stats.frames() <= 2 {
        for _ in 0..60 {
            s.frame_stats.record_frame(1.0 / 120.0);
        }
    }
    s.step(1.0 / 120.0);
    let ray = eye_ray(s, s.tier2.bvh_knot_pick_point());
    let readout = s.tier2.pick(&ray);
    s.tier2.pin_hit(readout);
    s.refresh_cpu_render_stats();
}

pub(crate) fn scene_tier3(s: &mut AppState) {
    s.set_scene(SceneKind::Tier3Studio);
    sync_startup_postfx(s);
    let home = SceneKind::Tier3Studio.home_camera_with_hud(true);
    s.rig
        .snap_to(home.focus, home.yaw, home.pitch, home.distance);
    if s.frame_stats.frames() <= 2 {
        for _ in 0..60 {
            s.frame_stats.record_frame(1.0 / 120.0);
        }
    }
    s.step(1.0 / 120.0);
    let cam = s.rig.camera(s.aspect());
    s.tier3.sync_overlays(&cam);
    s.refresh_cpu_render_stats();
}

pub(crate) fn scene_tier4(s: &mut AppState) {
    s.set_scene(SceneKind::Tier4Arena);
    sync_startup_postfx(s);
    let home = SceneKind::Tier4Arena.home_camera_with_hud(true);
    s.rig
        .snap_to(home.focus, home.yaw, home.pitch, home.distance);
    // Only advance the rigid-body warmup once on initial snapshot entry so Rune's multi-pass
    // UI snapshot harness observes a crisp, dynamic mid-impact pose.
    if s.frame_stats.frames() <= 2 {
        for _ in 0..36 {
            s.tier4.step(1.0 / 60.0);
        }
        for _ in 0..60 {
            s.frame_stats.record_frame(1.0 / 120.0);
        }
    }
    s.refresh_cpu_render_stats();
}
