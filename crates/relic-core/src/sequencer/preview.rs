//! 3D wireframe visualizers for [`super::CineSequencer`] spline camera rails and live camera
//! view frusta ([`frustum_line_segments`]).

use glam::{Vec3, Vec4};

use crate::camera::Camera;
use crate::color::{hex_rgb, srgb_to_linear};
use crate::curve::Curve;
use crate::world::{LineSegments, LineVertexData};

use super::tracks::CineShot;

/// Palette cycled across consecutive [`CineShot`] rails (liquid gold, sky cyan, warm coral, mint).
const SHOT_RAIL_PALETTE_HEX: [u32; 4] = [0xffcb52, 0x38bdf8, 0xfb923c, 0x34d399];

/// Default sRGB hex color for camera frustum wireframe pyramids.
const FRUSTUM_WIRE_HEX: u32 = 0xffe082;

/// Accent sRGB hex color for the frustum's near frame and top "+Y up" orientation roof.
const FRUSTUM_UP_ACCENT_HEX: u32 = 0x38bdf8;

#[inline]
fn rgba_from_hex(hex_srgb: u32, opacity: f32) -> [f32; 4] {
    let [r, g, b] = srgb_to_linear(hex_rgb(hex_srgb));
    [r, g, b, opacity.clamp(0.0, 1.0)]
}

#[inline]
fn push_segment(out: &mut Vec<LineVertexData>, a: Vec3, b: Vec3, color: [f32; 4]) {
    if a.is_finite() && b.is_finite() {
        out.push(LineVertexData::new(a, color));
        out.push(LineVertexData::new(b, color));
    }
}

/// Builds a small 3-axis diamond/crosshair marker at a Catmull-Rom control point.
fn push_waypoint_marker(out: &mut Vec<LineVertexData>, center: Vec3, radius: f32, color: [f32; 4]) {
    let r = radius.max(0.02);
    let px = center + Vec3::X * r;
    let nx = center - Vec3::X * r;
    let py = center + Vec3::Y * r;
    let ny = center - Vec3::Y * r;
    let pz = center + Vec3::Z * r;
    let nz = center - Vec3::Z * r;
    for (a, b) in [
        (py, px),
        (py, nx),
        (py, pz),
        (py, nz),
        (ny, px),
        (ny, nx),
        (ny, pz),
        (ny, nz),
    ] {
        push_segment(out, a, b, color);
    }
}

pub(super) fn build_rail_line_segments(
    shots: &[CineShot],
    samples_per_shot: usize,
) -> LineSegments {
    if shots.is_empty() {
        return LineSegments::from_colored_vertices(Vec::new()).with_name("cine_rail");
    }
    let steps = samples_per_shot.max(2);
    let mut vertices = Vec::with_capacity(shots.len() * (steps * 2 + 48));

    for (shot_idx, shot) in shots.iter().enumerate() {
        let hex = SHOT_RAIL_PALETTE_HEX[shot_idx % SHOT_RAIL_PALETTE_HEX.len()];
        let rail_color = rgba_from_hex(hex, 1.0);
        let sight_color = rgba_from_hex(hex, 0.45);
        let marker_color = rgba_from_hex(0xfff4d2, 1.0);

        let mut prev = shot.position_spline.point(0.0);
        for step in 1..=steps {
            let t = step as f32 / steps as f32;
            let cur = shot.position_spline.point(t);
            push_segment(&mut vertices, prev, cur, rail_color);
            prev = cur;
        }

        // Control-point diamond markers along the camera rail.
        for &cp in shot.position_spline.control_points() {
            push_waypoint_marker(&mut vertices, cp, 0.11, marker_color);
        }

        // Periodic sightline ticks toward the shot's look-at target spline so direction & convergence
        // are readable in 3D overview mode without cluttering the scene.
        let ticks = 4_usize;
        for tick in 0..=ticks {
            let u = tick as f32 / ticks as f32;
            let eye = shot.position_spline.point(u);
            let target = shot.target_spline.point(u);
            let dir = (target - eye).normalize_or_zero();
            let reach = (target - eye).length().min(0.65);
            if reach > 0.05 {
                push_segment(&mut vertices, eye, eye + dir * reach, sight_color);
            }
        }
    }

    LineSegments::from_colored_vertices(vertices).with_name("cine_rail")
}

/// Unprojects an NDC point `(x, y, z)` (`x, y ∈ -1..=1`, wgpu depth `z ∈ 0..=1`) into world space.
#[inline]
fn unproject_ndc(inv_view_proj: glam::Mat4, x: f32, y: f32, z: f32) -> Vec3 {
    let h = inv_view_proj * Vec4::new(x, y, z, 1.0);
    if h.w.abs() > 1e-7 {
        h.truncate() / h.w
    } else {
        h.truncate()
    }
}

/// Builds world-space 3D wireframe [`LineSegments`] visualizing `camera`'s view frustum:
/// near and far clip rectangles, 4 side edges, 4 apex rays from `camera.eye` to the near plane,
/// a central optical-axis sightline, and a "+Y up" orientation roof chevron above the top edge.
#[must_use]
pub fn frustum_line_segments(cam: &Camera) -> LineSegments {
    let inv_vp = cam.unclipped_view_proj().inverse();

    // Near plane (`z = 0.0`) and far plane (`z = 1.0`) corners in CCW order: BL, BR, TR, TL.
    let near = [
        unproject_ndc(inv_vp, -1.0, -1.0, 0.0),
        unproject_ndc(inv_vp, 1.0, -1.0, 0.0),
        unproject_ndc(inv_vp, 1.0, 1.0, 0.0),
        unproject_ndc(inv_vp, -1.0, 1.0, 0.0),
    ];
    let far = [
        unproject_ndc(inv_vp, -1.0, -1.0, 1.0),
        unproject_ndc(inv_vp, 1.0, -1.0, 1.0),
        unproject_ndc(inv_vp, 1.0, 1.0, 1.0),
        unproject_ndc(inv_vp, -1.0, 1.0, 1.0),
    ];

    let wire = rgba_from_hex(FRUSTUM_WIRE_HEX, 1.0);
    let accent = rgba_from_hex(FRUSTUM_UP_ACCENT_HEX, 1.0);
    let axis_col = rgba_from_hex(FRUSTUM_UP_ACCENT_HEX, 0.65);

    let mut vertices = Vec::with_capacity(40);
    for i in 0..4 {
        let next = (i + 1) % 4;
        // Near plane frame (cyan accent).
        push_segment(&mut vertices, near[i], near[next], accent);
        // Far plane frame (warm gold).
        push_segment(&mut vertices, far[i], far[next], wire);
        // Near -> far pyramid frustum edges.
        push_segment(&mut vertices, near[i], far[i], wire);
        // Camera eye apex -> near plane corners.
        push_segment(&mut vertices, cam.eye, near[i], accent);
    }

    // "+Y up" roof triangle above the top far edge (`far[3]..far[2]`) so Dutch-tilt roll is
    // unmistakable in 3D space.
    let top_mid = (far[2] + far[3]) * 0.5;
    let far_up = (far[2] - far[1]).normalize_or(Vec3::Y);
    let top_span = far[2].distance(far[3]);
    let roof_peak = top_mid + far_up * (top_span * 0.22);
    push_segment(&mut vertices, far[3], roof_peak, accent);
    push_segment(&mut vertices, roof_peak, far[2], accent);

    // Central optical axis from camera eye to the center of the far plane.
    let far_center = (far[0] + far[1] + far[2] + far[3]) * 0.25;
    push_segment(&mut vertices, cam.eye, far_center, axis_col);

    LineSegments::from_colored_vertices(vertices).with_name("camera_frustum")
}
