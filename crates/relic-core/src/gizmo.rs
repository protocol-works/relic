//! Interactive Three.js-style 3D [`TransformControls`] gizmo (`Translate`, `Rotate`, `Scale`)
//! with exact raycast handle hit-testing, parent-aware world/local pointer drag math, zero-state
//! [`LineSegments`] rendering, and persistent non-pickable 3D scene-mesh synchronization.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use glam::{Mat3, Mat4, Quat, Vec3};

use crate::camera::{Camera, Projection, Ray};
use crate::color::{hex_rgb, srgb_to_linear};
use crate::geometry::{BoxGeometry, ConeGeometry, CylinderGeometry, PlaneGeometry, TorusGeometry};
use crate::material::StandardMaterial;
use crate::raycast::ColliderShape;
use crate::scene::{NodeId, Transform};
use crate::world::{Group, LineSegments, LineVertexData, Mesh, Scene};

/// Signature Relic coral sRGB hex color for `+X` / `YZ` gizmo handles (`0xff5566`).
pub const GIZMO_COLOR_X: u32 = 0xff5566;

/// Signature Relic emerald sRGB hex color for `+Y` / `XZ` gizmo handles (`0x38d996`).
pub const GIZMO_COLOR_Y: u32 = 0x38d996;

/// Signature Relic azure sRGB hex color for `+Z` / `XY` gizmo handles (`0x4da3ff`).
pub const GIZMO_COLOR_Z: u32 = 0x4da3ff;

/// Neutral silver-white sRGB hex color for the uniform center `XYZ` scale cube (`0xe8edf5`).
pub const GIZMO_COLOR_XYZ: u32 = 0xe8edf5;

/// Bright Relic gold sRGB hex highlight color for hovered or actively dragged handles (`0xffd86b`).
pub const GIZMO_COLOR_HIGHLIGHT: u32 = 0xffd86b;

const GIZMO_ROOT_NAME: &str = "__relic_transform_gizmo";
const MIN_SCALE_CLAMP: f32 = 0.02;

/// Manipulation mode of [`TransformControls`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GizmoMode {
    /// Linear translation along single axes (`X`, `Y`, `Z`) or dual-axis planes (`XY`, `XZ`, `YZ`).
    #[default]
    Translate,
    /// Angular rotation around orthogonal 3D rings (`X`, `Y`, `Z`).
    Rotate,
    /// Axis-aligned (`X`, `Y`, `Z`) or uniform center (`XYZ`) scaling.
    Scale,
}

/// Coordinate frame orienting [`TransformControls`] handles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GizmoSpace {
    /// Aligns handles with world axes ([`Quat::IDENTITY`]).
    #[default]
    World,
    /// Aligns handles with the attached target node's composed world orientation.
    Local,
}

/// Interactive axis or plane handle of [`TransformControls`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GizmoAxis {
    /// `+X` axis handle.
    X,
    /// `+Y` axis handle.
    Y,
    /// `+Z` axis handle.
    Z,
    /// `XY` plane handle (normal along `Z`).
    XY,
    /// `XZ` plane handle (normal along `Y`).
    XZ,
    /// `YZ` plane handle (normal along `X`).
    YZ,
    /// Center uniform `XYZ` handle.
    XYZ,
}

impl GizmoAxis {
    /// Base sRGB `0xRRGGBB` color of this handle when unhighlighted.
    #[inline]
    pub const fn base_color_hex(self) -> u32 {
        match self {
            Self::X | Self::YZ => GIZMO_COLOR_X,
            Self::Y | Self::XZ => GIZMO_COLOR_Y,
            Self::Z | Self::XY => GIZMO_COLOR_Z,
            Self::XYZ => GIZMO_COLOR_XYZ,
        }
    }

    /// Effective sRGB `0xRRGGBB` color of this handle given the current `highlighted` handle.
    #[inline]
    pub fn display_color_hex(self, highlighted: Option<Self>) -> u32 {
        if self.is_highlighted_by(highlighted) {
            GIZMO_COLOR_HIGHLIGHT
        } else {
            self.base_color_hex()
        }
    }

    /// Returns `true` when `highlighted` activates this handle (including constituent axes when a
    /// planar or uniform `XYZ` handle is hovered or dragged).
    #[inline]
    pub fn is_highlighted_by(self, highlighted: Option<Self>) -> bool {
        let Some(h) = highlighted else {
            return false;
        };
        if self == h {
            return true;
        }
        match h {
            Self::XY => matches!(self, Self::X | Self::Y),
            Self::XZ => matches!(self, Self::X | Self::Z),
            Self::YZ => matches!(self, Self::Y | Self::Z),
            Self::XYZ => matches!(self, Self::X | Self::Y | Self::Z),
            Self::X | Self::Y | Self::Z => false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct DragSession {
    target: NodeId,
    axis: GizmoAxis,
    mode: GizmoMode,
    initial_local: Transform,
    parent_world: Mat4,
    parent_inv_world: Mat4,
    parent_rot: Quat,
    initial_world_origin: Vec3,
    initial_world_rot: Quat,
    basis: Quat,
    handle_len: f32,
    camera_forward: Vec3,
    camera_up: Vec3,
    initial_axis_param: f32,
    initial_plane_hit: Vec3,
    prev_ring_angle: f32,
    accum_ring_angle: f32,
}

#[derive(Clone, Copy, Debug)]
struct GizmoSceneHandles {
    root: Group,
    translate_group: Group,
    translate_x_shaft: NodeId,
    translate_x_cone: NodeId,
    translate_y_shaft: NodeId,
    translate_y_cone: NodeId,
    translate_z_shaft: NodeId,
    translate_z_cone: NodeId,
    translate_xy_quad: NodeId,
    translate_xz_quad: NodeId,
    translate_yz_quad: NodeId,
    rotate_group: Group,
    rotate_x_ring: NodeId,
    rotate_y_ring: NodeId,
    rotate_z_ring: NodeId,
    scale_group: Group,
    scale_x_shaft: NodeId,
    scale_x_box: NodeId,
    scale_y_shaft: NodeId,
    scale_y_box: NodeId,
    scale_z_shaft: NodeId,
    scale_z_box: NodeId,
    scale_xyz_box: NodeId,
}

/// Interactive Three.js-style 3D transform gizmo controller (`THREE.TransformControls` analogue).
#[derive(Clone, Debug)]
pub struct TransformControls {
    target: Option<NodeId>,
    /// Active manipulation mode (`Translate`, `Rotate`, or `Scale`).
    pub mode: GizmoMode,
    /// Coordinate frame (`World` or `Local`) used to orient gizmo handles.
    pub space: GizmoSpace,
    /// Constant apparent screen-size factor relative to camera distance or orthographic height
    /// (defaults to `0.16`).
    pub screen_size: f32,
    /// Optional world-unit quantization increment for [`GizmoMode::Translate`].
    pub snap_translate: Option<f32>,
    /// Optional radian quantization increment for [`GizmoMode::Rotate`].
    pub snap_rotate_rad: Option<f32>,
    /// Optional scale-factor quantization increment for [`GizmoMode::Scale`].
    pub snap_scale: Option<f32>,
    /// Handle currently under the pointer from the latest [`Self::hover`] query.
    pub hovered_axis: Option<GizmoAxis>,
    /// Handle currently being dragged between [`Self::begin_drag`] and [`Self::end_drag`].
    pub active_axis: Option<GizmoAxis>,
    drag: Option<DragSession>,
    scene_handles: Option<GizmoSceneHandles>,
    last_synced_visual: Option<(GizmoMode, Option<GizmoAxis>)>,
}

impl Default for TransformControls {
    fn default() -> Self {
        Self::new()
    }
}

impl TransformControls {
    /// Creates an unattached [`TransformControls`] in [`GizmoMode::Translate`] and
    /// [`GizmoSpace::World`] with `screen_size = 0.16`.
    pub fn new() -> Self {
        Self {
            target: None,
            mode: GizmoMode::Translate,
            space: GizmoSpace::World,
            screen_size: 0.16,
            snap_translate: None,
            snap_rotate_rad: None,
            snap_scale: None,
            hovered_axis: None,
            active_axis: None,
            drag: None,
            scene_handles: None,
            last_synced_visual: None,
        }
    }

    /// Attaches the gizmo to `node`, cancelling any active drag on a previous target.
    pub fn attach(&mut self, node: NodeId) {
        if self.target != Some(node) {
            self.end_drag();
            self.hovered_axis = None;
            self.target = Some(node);
        }
    }

    /// Detaches the gizmo from its current target and cancels any active drag.
    pub fn detach(&mut self) {
        self.end_drag();
        self.hovered_axis = None;
        self.target = None;
    }

    /// Currently attached target [`NodeId`], if any.
    #[inline]
    pub fn target(&self) -> Option<NodeId> {
        self.target
    }

    /// Builder attaching an initial `node`.
    #[must_use]
    pub fn with_target(mut self, node: NodeId) -> Self {
        self.attach(node);
        self
    }

    /// Sets [`Self::mode`], cancelling any in-progress drag if the mode changed.
    pub fn set_mode(&mut self, mode: GizmoMode) {
        if self.mode != mode {
            self.end_drag();
            self.hovered_axis = None;
            self.mode = mode;
        }
    }

    /// Builder setting [`Self::mode`].
    #[must_use]
    pub fn with_mode(mut self, mode: GizmoMode) -> Self {
        self.mode = mode;
        self
    }

    /// Sets [`Self::space`], cancelling any in-progress drag if the coordinate space changed.
    pub fn set_space(&mut self, space: GizmoSpace) {
        if self.space != space {
            self.end_drag();
            self.space = space;
        }
    }

    /// Builder setting [`Self::space`].
    #[must_use]
    pub fn with_space(mut self, space: GizmoSpace) -> Self {
        self.space = space;
        self
    }

    /// Sets the apparent screen-size scale factor (`> 0.0`, default `0.16`).
    pub fn set_screen_size(&mut self, screen_size: f32) {
        if screen_size.is_finite() {
            self.screen_size = screen_size.abs().max(0.01);
        }
    }

    /// Builder setting [`Self::screen_size`].
    #[must_use]
    pub fn with_screen_size(mut self, screen_size: f32) -> Self {
        self.set_screen_size(screen_size);
        self
    }

    /// Builder configuring optional translation snap step in world units.
    #[must_use]
    pub const fn with_snap_translate(mut self, snap: Option<f32>) -> Self {
        self.snap_translate = snap;
        self
    }

    /// Builder configuring optional rotation snap step in radians.
    #[must_use]
    pub const fn with_snap_rotate_rad(mut self, snap_rad: Option<f32>) -> Self {
        self.snap_rotate_rad = snap_rad;
        self
    }

    /// Builder configuring optional scale snap increment.
    #[must_use]
    pub const fn with_snap_scale(mut self, snap: Option<f32>) -> Self {
        self.snap_scale = snap;
        self
    }

    /// Returns `true` while an interactive drag is active between [`Self::begin_drag`] and [`Self::end_drag`].
    #[inline]
    pub fn is_dragging(&self) -> bool {
        self.active_axis.is_some() && self.drag.is_some()
    }

    /// Persistent root [`Group`] created inside `scene` by [`Self::sync_to_scene`], if initialized.
    #[inline]
    pub fn gizmo_root(&self) -> Option<Group> {
        self.scene_handles.map(|h| h.root)
    }

    /// Computes the world-space handle length `L` at `origin` that maintains constant apparent
    /// viewport size for both perspective and orthographic `camera` projections.
    pub fn gizmo_scale(&self, origin: Vec3, camera: &Camera) -> f32 {
        let factor = if self.screen_size.is_finite() {
            self.screen_size.abs().max(0.01)
        } else {
            0.16
        };
        match camera.projection {
            Projection::Perspective { .. } | Projection::AsymmetricPerspective { .. } => {
                (camera.eye.distance(origin).max(1e-3) * factor).max(1e-3)
            }
            Projection::Orthographic { half_height, .. } => {
                (2.0 * half_height.abs().max(1e-3) * factor).max(1e-3)
            }
        }
    }

    fn target_pose(&self, scene: &Scene, camera: &Camera) -> Option<(NodeId, Vec3, Quat, f32)> {
        let target = self.target?;
        scene.graph().node(target)?;
        if !scene.graph().world_visible(target) {
            return None;
        }
        let world = scene.world_matrix(target);
        let origin = world.w_axis.truncate();
        let world_rot = extract_orthonormal_rotation(world);
        let basis = match self.space {
            GizmoSpace::World => Quat::IDENTITY,
            GizmoSpace::Local => world_rot,
        };
        let handle_len = self.gizmo_scale(origin, camera);
        Some((target, origin, basis, handle_len))
    }

    /// Pure raycast handle hit-test returning the frontmost [`GizmoAxis`] pierced by `ray` without
    /// mutating [`Self::hovered_axis`].
    pub fn pick_axis(&self, ray: &Ray, scene: &Scene, camera: &Camera) -> Option<GizmoAxis> {
        if ray.dir.length_squared() < 1e-12 {
            return None;
        }
        let (_, origin, basis, len) = self.target_pose(scene, camera)?;
        let ax = basis * Vec3::X;
        let ay = basis * Vec3::Y;
        let az = basis * Vec3::Z;

        match self.mode {
            GizmoMode::Translate => pick_translate_axis(ray, origin, [ax, ay, az], len),
            GizmoMode::Rotate => pick_rotate_axis(ray, origin, [ax, ay, az], len),
            GizmoMode::Scale => pick_scale_axis(ray, origin, basis, [ax, ay, az], len),
        }
    }

    /// Raycasts the active gizmo handles against `ray`, updating and returning [`Self::hovered_axis`].
    pub fn hover(&mut self, ray: &Ray, scene: &Scene, camera: &Camera) -> Option<GizmoAxis> {
        let hit = self.pick_axis(ray, scene, camera);
        self.hovered_axis = hit;
        hit
    }

    /// Starts an interactive pointer drag if `ray` hits a gizmo handle, snapshotting the target's
    /// local [`Transform`], parent inverse world matrix, and initial grab parameter.
    pub fn begin_drag(&mut self, ray: &Ray, scene: &Scene, camera: &Camera) -> bool {
        let Some(axis) = self.hover(ray, scene, camera) else {
            return false;
        };
        let Some(target) = self.target else {
            return false;
        };
        let Some(node) = scene.graph().node(target) else {
            return false;
        };
        let initial_local = node.transform;
        let parent_world = node
            .parent
            .map_or(Mat4::IDENTITY, |p| scene.world_matrix(p));
        let parent_inv_world = if parent_world.determinant().abs() > 1e-12 {
            parent_world.inverse()
        } else {
            Mat4::IDENTITY
        };
        let parent_rot = extract_orthonormal_rotation(parent_world);
        let full_world = parent_world * initial_local.local_matrix();
        let initial_world_origin = full_world.w_axis.truncate();
        let initial_world_rot = extract_orthonormal_rotation(full_world);
        let basis = match self.space {
            GizmoSpace::World => Quat::IDENTITY,
            GizmoSpace::Local => initial_world_rot,
        };
        let handle_len = self.gizmo_scale(initial_world_origin, camera);
        let camera_forward = camera.forward();
        let camera_up = camera.up.normalize_or(Vec3::Y);

        let mut initial_axis_param = 0.0_f32;
        let mut initial_plane_hit = initial_world_origin;
        let mut prev_ring_angle = 0.0_f32;

        match self.mode {
            GizmoMode::Translate => match axis {
                GizmoAxis::X | GizmoAxis::Y | GizmoAxis::Z => {
                    let dir = (basis * unit_vector_for_axis(axis)).normalize_or(Vec3::X);
                    initial_axis_param =
                        project_ray_onto_axis(ray, initial_world_origin, dir, handle_len)
                            .unwrap_or(0.0);
                }
                GizmoAxis::XY | GizmoAxis::XZ | GizmoAxis::YZ => {
                    let (_, _, plane_n) = plane_axes_for_handle(axis, basis);
                    let Some(hit_pt) =
                        intersect_ray_plane_point(ray, initial_world_origin, plane_n)
                    else {
                        return false;
                    };
                    initial_plane_hit = hit_pt;
                }
                GizmoAxis::XYZ => return false,
            },
            GizmoMode::Rotate => {
                let Some(angle) = compute_ring_grab_angle(
                    ray,
                    initial_world_origin,
                    axis,
                    basis,
                    camera_forward,
                    handle_len,
                ) else {
                    return false;
                };
                prev_ring_angle = angle;
            }
            GizmoMode::Scale => match axis {
                GizmoAxis::X | GizmoAxis::Y | GizmoAxis::Z => {
                    let dir = (basis * unit_vector_for_axis(axis)).normalize_or(Vec3::X);
                    let s0 = project_ray_onto_axis(ray, initial_world_origin, dir, handle_len)
                        .unwrap_or(handle_len * 0.5);
                    initial_axis_param = if s0.abs() > 0.05 * handle_len {
                        s0
                    } else {
                        handle_len * 0.5
                    };
                }
                GizmoAxis::XYZ => {
                    let hit = intersect_ray_plane_point(ray, initial_world_origin, -camera_forward)
                        .unwrap_or(initial_world_origin);
                    initial_plane_hit = hit;
                }
                GizmoAxis::XY | GizmoAxis::XZ | GizmoAxis::YZ => return false,
            },
        }

        self.active_axis = Some(axis);
        self.drag = Some(DragSession {
            target,
            axis,
            mode: self.mode,
            initial_local,
            parent_world,
            parent_inv_world,
            parent_rot,
            initial_world_origin,
            initial_world_rot,
            basis,
            handle_len,
            camera_forward,
            camera_up,
            initial_axis_param,
            initial_plane_hit,
            prev_ring_angle,
            accum_ring_angle: 0.0,
        });
        true
    }

    /// Updates the attached target's [`Transform`] in `scene` from the current pointer `ray` during
    /// an active drag. Returns `false` if no drag is active or `ray` is degenerate.
    pub fn update_drag(&mut self, ray: &Ray, scene: &mut Scene) -> bool {
        if ray.dir.length_squared() < 1e-12 {
            return false;
        }
        let Some(mut session) = self.drag else {
            return false;
        };
        if scene.graph().node(session.target).is_none() {
            self.end_drag();
            return false;
        }

        match session.mode {
            GizmoMode::Translate => {
                let max_span = 50.0 * session.handle_len;
                let new_world_pos = match session.axis {
                    GizmoAxis::X | GizmoAxis::Y | GizmoAxis::Z => {
                        let dir = (session.basis * unit_vector_for_axis(session.axis))
                            .normalize_or(Vec3::X);
                        let Some(cur_s) = project_ray_onto_axis(
                            ray,
                            session.initial_world_origin,
                            dir,
                            session.handle_len,
                        ) else {
                            return false;
                        };
                        let mut delta =
                            (cur_s - session.initial_axis_param).clamp(-max_span, max_span);
                        if let Some(snap) =
                            self.snap_translate.filter(|&v| v.is_finite() && v > 1e-6)
                        {
                            delta = (delta / snap).round() * snap;
                        }
                        session.initial_world_origin + dir * delta
                    }
                    GizmoAxis::XY | GizmoAxis::XZ | GizmoAxis::YZ => {
                        let (u_dir, v_dir, plane_n) =
                            plane_axes_for_handle(session.axis, session.basis);
                        let Some(cur_hit) =
                            intersect_ray_plane_point(ray, session.initial_world_origin, plane_n)
                        else {
                            return false;
                        };
                        let raw = cur_hit - session.initial_plane_hit;
                        let mut du = raw.dot(u_dir).clamp(-max_span, max_span);
                        let mut dv = raw.dot(v_dir).clamp(-max_span, max_span);
                        if let Some(snap) =
                            self.snap_translate.filter(|&v| v.is_finite() && v > 1e-6)
                        {
                            du = (du / snap).round() * snap;
                            dv = (dv / snap).round() * snap;
                        }
                        session.initial_world_origin + u_dir * du + v_dir * dv
                    }
                    GizmoAxis::XYZ => return false,
                };

                let new_local_pos = session.parent_inv_world.transform_point3(new_world_pos);
                let Some(tf) = scene.transform_mut(session.target) else {
                    return false;
                };
                tf.position = new_local_pos;
                true
            }
            GizmoMode::Rotate => {
                let Some(cur_angle) = compute_ring_grab_angle(
                    ray,
                    session.initial_world_origin,
                    session.axis,
                    session.basis,
                    session.camera_forward,
                    session.handle_len,
                ) else {
                    return false;
                };
                let step_delta = shortest_angle_diff(session.prev_ring_angle, cur_angle);
                session.prev_ring_angle = cur_angle;
                session.accum_ring_angle += step_delta;
                self.drag = Some(session);

                let mut applied_angle = session.accum_ring_angle;
                if let Some(snap) = self.snap_rotate_rad.filter(|&v| v.is_finite() && v > 1e-6) {
                    applied_angle = (applied_angle / snap).round() * snap;
                }

                let ring_axis_world =
                    (session.basis * unit_vector_for_axis(session.axis)).normalize_or(Vec3::Y);
                let world_delta = Quat::from_axis_angle(ring_axis_world, applied_angle);
                let new_local_rot = (session.parent_rot.conjugate()
                    * world_delta
                    * session.parent_rot
                    * session.initial_local.rotation)
                    .normalize();

                let Some(tf) = scene.transform_mut(session.target) else {
                    return false;
                };
                tf.rotation = new_local_rot;
                let _ = session.parent_world;
                true
            }
            GizmoMode::Scale => {
                let mut ratio = match session.axis {
                    GizmoAxis::X | GizmoAxis::Y | GizmoAxis::Z => {
                        let dir = (session.basis * unit_vector_for_axis(session.axis))
                            .normalize_or(Vec3::X);
                        let Some(cur_s) = project_ray_onto_axis(
                            ray,
                            session.initial_world_origin,
                            dir,
                            session.handle_len,
                        ) else {
                            return false;
                        };
                        cur_s / session.initial_axis_param
                    }
                    GizmoAxis::XYZ => {
                        let Some(cur_hit) = intersect_ray_plane_point(
                            ray,
                            session.initial_world_origin,
                            -session.camera_forward,
                        ) else {
                            return false;
                        };
                        let cam_right = session
                            .camera_forward
                            .cross(session.camera_up)
                            .normalize_or(Vec3::X);
                        let cam_up_ortho = cam_right
                            .cross(session.camera_forward)
                            .normalize_or(Vec3::Y);
                        let diag = (cam_right + cam_up_ortho).normalize_or(Vec3::X);
                        let delta = cur_hit - session.initial_plane_hit;
                        1.0 + delta.dot(diag) / session.handle_len.max(1e-3)
                    }
                    GizmoAxis::XY | GizmoAxis::XZ | GizmoAxis::YZ => return false,
                };

                if let Some(snap) = self.snap_scale.filter(|&v| v.is_finite() && v > 1e-6) {
                    ratio = 1.0 + ((ratio - 1.0) / snap).round() * snap;
                }
                ratio = ratio.clamp(0.0, 100.0);

                let new_scale = match session.axis {
                    GizmoAxis::XYZ => clamp_scale_vec(session.initial_local.scale * ratio),
                    GizmoAxis::X | GizmoAxis::Y | GizmoAxis::Z => {
                        let unit = unit_vector_for_axis(session.axis);
                        let world_dir = (session.basis * unit).normalize_or(unit);
                        let local_dir =
                            (session.initial_world_rot.conjugate() * world_dir).normalize_or(unit);
                        let weights = local_dir * local_dir;
                        let factor = Vec3::ONE + (ratio - 1.0) * weights;
                        clamp_scale_vec(session.initial_local.scale * factor)
                    }
                    GizmoAxis::XY | GizmoAxis::XZ | GizmoAxis::YZ => return false,
                };

                let Some(tf) = scene.transform_mut(session.target) else {
                    return false;
                };
                tf.scale = new_scale;
                true
            }
        }
    }

    /// Finishes any active pointer drag, clearing [`Self::active_axis`]. Returns `true` if a drag
    /// was in progress.
    pub fn end_drag(&mut self) -> bool {
        let was_dragging = self.is_dragging();
        self.active_axis = None;
        self.drag = None;
        was_dragging
    }

    /// Builds a zero-state world-space [`LineSegments`] representation of the active gizmo mode at
    /// constant screen size, highlighting the hovered or dragged handle in Relic gold (`0xffd86b`).
    pub fn build_lines(&self, scene: &Scene, camera: &Camera) -> Option<LineSegments> {
        let (_, origin, basis, len) = self.target_pose(scene, camera)?;
        let ax = basis * Vec3::X;
        let ay = basis * Vec3::Y;
        let az = basis * Vec3::Z;
        let highlighted = self.active_axis.or(self.hovered_axis);

        let mut vertices = Vec::with_capacity(256);
        match self.mode {
            GizmoMode::Translate => {
                for (axis, dir, perp_a, perp_b) in [
                    (GizmoAxis::X, ax, ay, az),
                    (GizmoAxis::Y, ay, az, ax),
                    (GizmoAxis::Z, az, ax, ay),
                ] {
                    let col = rgba_from_hex(axis.display_color_hex(highlighted), 1.0);
                    let shaft_start = origin + dir * (0.10 * len);
                    let cone_base = origin + dir * (0.82 * len);
                    let tip = origin + dir * (1.04 * len);
                    vertices.push(LineVertexData::new(shaft_start, col));
                    vertices.push(LineVertexData::new(cone_base, col));

                    let r = 0.055 * len;
                    let c0 = cone_base + perp_a * r;
                    let c1 = cone_base + perp_b * r;
                    let c2 = cone_base - perp_a * r;
                    let c3 = cone_base - perp_b * r;
                    for c in [c0, c1, c2, c3] {
                        vertices.push(LineVertexData::new(tip, col));
                        vertices.push(LineVertexData::new(c, col));
                    }
                    for (a, b) in [(c0, c1), (c1, c2), (c2, c3), (c3, c0)] {
                        vertices.push(LineVertexData::new(a, col));
                        vertices.push(LineVertexData::new(b, col));
                    }
                }

                for (plane_axis, u, v) in [
                    (GizmoAxis::XY, ax, ay),
                    (GizmoAxis::XZ, ax, az),
                    (GizmoAxis::YZ, ay, az),
                ] {
                    let is_hi = plane_axis.is_highlighted_by(highlighted);
                    let col = rgba_from_hex(
                        plane_axis.display_color_hex(highlighted),
                        if is_hi { 1.0 } else { 0.85 },
                    );
                    let lo = 0.24 * len;
                    let hi = 0.46 * len;
                    let q0 = origin + u * lo + v * lo;
                    let q1 = origin + u * hi + v * lo;
                    let q2 = origin + u * hi + v * hi;
                    let q3 = origin + u * lo + v * hi;
                    for (a, b) in [(q0, q1), (q1, q2), (q2, q3), (q3, q0)] {
                        vertices.push(LineVertexData::new(a, col));
                        vertices.push(LineVertexData::new(b, col));
                    }
                }
            }
            GizmoMode::Rotate => {
                for (axis, u, v) in [
                    (GizmoAxis::X, ay, az),
                    (GizmoAxis::Y, az, ax),
                    (GizmoAxis::Z, ax, ay),
                ] {
                    let col = rgba_from_hex(axis.display_color_hex(highlighted), 1.0);
                    let segs = 48_u32;
                    for i in 0..segs {
                        let a0 = (i as f32 / segs as f32) * TAU;
                        let a1 = ((i + 1) as f32 / segs as f32) * TAU;
                        let (s0, c0) = a0.sin_cos();
                        let (s1, c1) = a1.sin_cos();
                        let p0 = origin + (u * c0 + v * s0) * len;
                        let p1 = origin + (u * c1 + v * s1) * len;
                        vertices.push(LineVertexData::new(p0, col));
                        vertices.push(LineVertexData::new(p1, col));
                    }
                }
            }
            GizmoMode::Scale => {
                for (axis, dir) in [(GizmoAxis::X, ax), (GizmoAxis::Y, ay), (GizmoAxis::Z, az)] {
                    let col = rgba_from_hex(axis.display_color_hex(highlighted), 1.0);
                    let start = origin + dir * (0.14 * len);
                    let end = origin + dir * (0.88 * len);
                    vertices.push(LineVertexData::new(start, col));
                    vertices.push(LineVertexData::new(end, col));
                    push_oriented_cube_lines(
                        origin + dir * (0.95 * len),
                        [ax, ay, az],
                        0.065 * len,
                        col,
                        &mut vertices,
                    );
                }
                let xyz_col = rgba_from_hex(GizmoAxis::XYZ.display_color_hex(highlighted), 1.0);
                push_oriented_cube_lines(origin, [ax, ay, az], 0.09 * len, xyz_col, &mut vertices);
            }
        }

        Some(
            LineSegments::from_colored_vertices(vertices)
                .with_name("transform_controls")
                .with_depth_write(false),
        )
    }

    /// Creates or updates a persistent non-pickable, non-shadow-casting, non-frustum-culled 3D
    /// gizmo mesh hierarchy inside `scene` (cylinders, cones, planar quads, toruses, and boxes)
    /// colored in X-coral (`0xff5566`), Y-emerald (`0x38d996`), Z-azure (`0x4da3ff`), and
    /// Relic gold (`0xffd86b`) when hovered or dragged.
    pub fn sync_to_scene(&mut self, scene: &mut Scene, camera: &Camera) -> Option<Group> {
        let handles = self.ensure_scene_handles(scene);
        let Some((_, origin, basis, len)) = self.target_pose(scene, camera) else {
            scene.set_visible(handles.root, false);
            return None;
        };

        if let Some(tf) = scene.transform_mut(handles.root) {
            tf.position = origin;
            tf.rotation = basis;
            tf.scale = Vec3::splat(len);
            tf.visible = true;
        }

        let hi = self.active_axis.or(self.hovered_axis);
        let visual_state = (self.mode, hi);
        if self.last_synced_visual != Some(visual_state) {
            scene.set_visible(handles.translate_group, self.mode == GizmoMode::Translate);
            scene.set_visible(handles.rotate_group, self.mode == GizmoMode::Rotate);
            scene.set_visible(handles.scale_group, self.mode == GizmoMode::Scale);

            match self.mode {
                GizmoMode::Translate => {
                    set_gizmo_solid_material(scene, handles.translate_x_shaft, GizmoAxis::X, hi);
                    set_gizmo_solid_material(scene, handles.translate_x_cone, GizmoAxis::X, hi);
                    set_gizmo_solid_material(scene, handles.translate_y_shaft, GizmoAxis::Y, hi);
                    set_gizmo_solid_material(scene, handles.translate_y_cone, GizmoAxis::Y, hi);
                    set_gizmo_solid_material(scene, handles.translate_z_shaft, GizmoAxis::Z, hi);
                    set_gizmo_solid_material(scene, handles.translate_z_cone, GizmoAxis::Z, hi);
                    set_gizmo_quad_material(scene, handles.translate_xy_quad, GizmoAxis::XY, hi);
                    set_gizmo_quad_material(scene, handles.translate_xz_quad, GizmoAxis::XZ, hi);
                    set_gizmo_quad_material(scene, handles.translate_yz_quad, GizmoAxis::YZ, hi);
                }
                GizmoMode::Rotate => {
                    set_gizmo_solid_material(scene, handles.rotate_x_ring, GizmoAxis::X, hi);
                    set_gizmo_solid_material(scene, handles.rotate_y_ring, GizmoAxis::Y, hi);
                    set_gizmo_solid_material(scene, handles.rotate_z_ring, GizmoAxis::Z, hi);
                }
                GizmoMode::Scale => {
                    set_gizmo_solid_material(scene, handles.scale_x_shaft, GizmoAxis::X, hi);
                    set_gizmo_solid_material(scene, handles.scale_x_box, GizmoAxis::X, hi);
                    set_gizmo_solid_material(scene, handles.scale_y_shaft, GizmoAxis::Y, hi);
                    set_gizmo_solid_material(scene, handles.scale_y_box, GizmoAxis::Y, hi);
                    set_gizmo_solid_material(scene, handles.scale_z_shaft, GizmoAxis::Z, hi);
                    set_gizmo_solid_material(scene, handles.scale_z_box, GizmoAxis::Z, hi);
                    set_gizmo_solid_material(scene, handles.scale_xyz_box, GizmoAxis::XYZ, hi);
                }
            }
            self.last_synced_visual = Some(visual_state);
        }

        Some(handles.root)
    }

    /// Alias for [`Self::sync_to_scene`]: synchronizes persistent 3D gizmo meshes inside `scene`.
    #[inline]
    pub fn sync_gizmo_meshes(&mut self, scene: &mut Scene, camera: &Camera) -> Option<Group> {
        self.sync_to_scene(scene, camera)
    }

    fn ensure_scene_handles(&mut self, scene: &mut Scene) -> GizmoSceneHandles {
        if let Some(existing) = self.scene_handles
            && scene
                .graph()
                .node(existing.root)
                .is_some_and(|n| n.name == GIZMO_ROOT_NAME)
        {
            return existing;
        }
        self.last_synced_visual = None;

        let root = scene.add_group(GIZMO_ROOT_NAME, Transform::IDENTITY);

        // Translate sub-group
        let translate_group = scene.add_group_to(root, "gizmo_translate", Transform::IDENTITY);
        let shaft_geom = CylinderGeometry::uniform(0.018, 0.72, 14);
        let cone_geom = ConeGeometry::new(0.058, 0.22, 16);
        let quad_geom = PlaneGeometry::new(0.22, 0.22);

        let rot_to_x = Quat::from_rotation_z(-FRAC_PI_2);
        let rot_to_z = Quat::from_rotation_x(FRAC_PI_2);

        let translate_x_shaft = scene.add_mesh_to(
            translate_group,
            gizmo_mesh("tx_shaft", shaft_geom.clone(), GIZMO_COLOR_X)
                .with_rotation(rot_to_x)
                .with_xyz(0.46, 0.0, 0.0),
        );
        let translate_x_cone = scene.add_mesh_to(
            translate_group,
            gizmo_mesh("tx_cone", cone_geom.clone(), GIZMO_COLOR_X)
                .with_rotation(rot_to_x)
                .with_xyz(0.93, 0.0, 0.0),
        );
        let translate_y_shaft = scene.add_mesh_to(
            translate_group,
            gizmo_mesh("ty_shaft", shaft_geom.clone(), GIZMO_COLOR_Y).with_xyz(0.0, 0.46, 0.0),
        );
        let translate_y_cone = scene.add_mesh_to(
            translate_group,
            gizmo_mesh("ty_cone", cone_geom.clone(), GIZMO_COLOR_Y).with_xyz(0.0, 0.93, 0.0),
        );
        let translate_z_shaft = scene.add_mesh_to(
            translate_group,
            gizmo_mesh("tz_shaft", shaft_geom, GIZMO_COLOR_Z)
                .with_rotation(rot_to_z)
                .with_xyz(0.0, 0.0, 0.46),
        );
        let translate_z_cone = scene.add_mesh_to(
            translate_group,
            gizmo_mesh("tz_cone", cone_geom, GIZMO_COLOR_Z)
                .with_rotation(rot_to_z)
                .with_xyz(0.0, 0.0, 0.93),
        );

        let translate_xy_quad = scene.add_mesh_to(
            translate_group,
            gizmo_quad_mesh("txy_quad", quad_geom.clone(), GIZMO_COLOR_Z)
                .with_rotation(Quat::from_rotation_x(FRAC_PI_2))
                .with_xyz(0.35, 0.35, 0.0),
        );
        let translate_xz_quad = scene.add_mesh_to(
            translate_group,
            gizmo_quad_mesh("txz_quad", quad_geom.clone(), GIZMO_COLOR_Y).with_xyz(0.35, 0.0, 0.35),
        );
        let translate_yz_quad = scene.add_mesh_to(
            translate_group,
            gizmo_quad_mesh("tyz_quad", quad_geom, GIZMO_COLOR_X)
                .with_rotation(Quat::from_rotation_z(-FRAC_PI_2))
                .with_xyz(0.0, 0.35, 0.35),
        );

        // Rotate sub-group
        let rotate_group = scene.add_group_to(root, "gizmo_rotate", Transform::IDENTITY);
        let ring_geom = TorusGeometry::new(1.0, 0.018, 12, 64);
        let rotate_x_ring = scene.add_mesh_to(
            rotate_group,
            gizmo_mesh("rx_ring", ring_geom.clone(), GIZMO_COLOR_X)
                .with_rotation(Quat::from_rotation_y(FRAC_PI_2)),
        );
        let rotate_y_ring = scene.add_mesh_to(
            rotate_group,
            gizmo_mesh("ry_ring", ring_geom.clone(), GIZMO_COLOR_Y)
                .with_rotation(Quat::from_rotation_x(FRAC_PI_2)),
        );
        let rotate_z_ring = scene.add_mesh_to(
            rotate_group,
            gizmo_mesh("rz_ring", ring_geom, GIZMO_COLOR_Z),
        );

        // Scale sub-group
        let scale_group = scene.add_group_to(root, "gizmo_scale", Transform::IDENTITY);
        let scale_shaft_geom = CylinderGeometry::uniform(0.018, 0.74, 14);
        let tip_box_geom = BoxGeometry::cube(0.13);
        let center_box_geom = BoxGeometry::cube(0.18);

        let scale_x_shaft = scene.add_mesh_to(
            scale_group,
            gizmo_mesh("sx_shaft", scale_shaft_geom.clone(), GIZMO_COLOR_X)
                .with_rotation(rot_to_x)
                .with_xyz(0.51, 0.0, 0.0),
        );
        let scale_x_box = scene.add_mesh_to(
            scale_group,
            gizmo_mesh("sx_box", tip_box_geom.clone(), GIZMO_COLOR_X).with_xyz(0.95, 0.0, 0.0),
        );
        let scale_y_shaft = scene.add_mesh_to(
            scale_group,
            gizmo_mesh("sy_shaft", scale_shaft_geom.clone(), GIZMO_COLOR_Y)
                .with_xyz(0.0, 0.51, 0.0),
        );
        let scale_y_box = scene.add_mesh_to(
            scale_group,
            gizmo_mesh("sy_box", tip_box_geom.clone(), GIZMO_COLOR_Y).with_xyz(0.0, 0.95, 0.0),
        );
        let scale_z_shaft = scene.add_mesh_to(
            scale_group,
            gizmo_mesh("sz_shaft", scale_shaft_geom, GIZMO_COLOR_Z)
                .with_rotation(rot_to_z)
                .with_xyz(0.0, 0.0, 0.51),
        );
        let scale_z_box = scene.add_mesh_to(
            scale_group,
            gizmo_mesh("sz_box", tip_box_geom, GIZMO_COLOR_Z).with_xyz(0.0, 0.0, 0.95),
        );
        let scale_xyz_box = scene.add_mesh_to(
            scale_group,
            gizmo_mesh("sxyz_box", center_box_geom, GIZMO_COLOR_XYZ),
        );

        let handles = GizmoSceneHandles {
            root,
            translate_group,
            translate_x_shaft,
            translate_x_cone,
            translate_y_shaft,
            translate_y_cone,
            translate_z_shaft,
            translate_z_cone,
            translate_xy_quad,
            translate_xz_quad,
            translate_yz_quad,
            rotate_group,
            rotate_x_ring,
            rotate_y_ring,
            rotate_z_ring,
            scale_group,
            scale_x_shaft,
            scale_x_box,
            scale_y_shaft,
            scale_y_box,
            scale_z_shaft,
            scale_z_box,
            scale_xyz_box,
        };
        self.scene_handles = Some(handles);
        handles
    }
}

#[inline]
fn rgba_from_hex(hex_srgb: u32, opacity: f32) -> [f32; 4] {
    let [r, g, b] = srgb_to_linear(hex_rgb(hex_srgb));
    [r, g, b, opacity.clamp(0.0, 1.0)]
}

fn gizmo_mesh(name: &str, geometry: crate::geometry::Geometry, hex_srgb: u32) -> Mesh {
    Mesh::new(geometry, StandardMaterial::emissive_hex(hex_srgb, 0.95))
        .with_name(name)
        .with_pickable(false)
        .with_cast_shadow(false)
        .with_receive_shadow(false)
        .with_frustum_culled(false)
}

fn gizmo_quad_mesh(name: &str, geometry: crate::geometry::Geometry, hex_srgb: u32) -> Mesh {
    Mesh::new(
        geometry,
        StandardMaterial::emissive_hex(hex_srgb, 0.85)
            .with_double_sided(true)
            .transparent(0.55),
    )
    .with_name(name)
    .with_pickable(false)
    .with_cast_shadow(false)
    .with_receive_shadow(false)
    .with_frustum_culled(false)
}

fn set_gizmo_solid_material(
    scene: &mut Scene,
    node: NodeId,
    axis: GizmoAxis,
    highlighted: Option<GizmoAxis>,
) {
    let is_hi = axis.is_highlighted_by(highlighted);
    let hex = axis.display_color_hex(highlighted);
    let strength = if is_hi { 1.45 } else { 0.95 };
    if let Some(mat) = scene.material_mut(node) {
        *mat = StandardMaterial::emissive_hex(hex, strength);
    }
}

fn set_gizmo_quad_material(
    scene: &mut Scene,
    node: NodeId,
    axis: GizmoAxis,
    highlighted: Option<GizmoAxis>,
) {
    let is_hi = axis.is_highlighted_by(highlighted);
    let hex = axis.display_color_hex(highlighted);
    let (strength, opacity) = if is_hi { (1.45, 0.88) } else { (0.85, 0.55) };
    if let Some(mat) = scene.material_mut(node) {
        *mat = StandardMaterial::emissive_hex(hex, strength)
            .with_double_sided(true)
            .transparent(opacity);
    }
}

fn push_oriented_cube_lines(
    center: Vec3,
    axes: [Vec3; 3],
    half: f32,
    color: [f32; 4],
    out: &mut Vec<LineVertexData>,
) {
    let [ax, ay, az] = axes;
    let dx = ax * half;
    let dy = ay * half;
    let dz = az * half;
    let corners = [
        center - dx - dy - dz,
        center + dx - dy - dz,
        center + dx + dy - dz,
        center - dx + dy - dz,
        center - dx - dy + dz,
        center + dx - dy + dz,
        center + dx + dy + dz,
        center - dx + dy + dz,
    ];
    const EDGES: [(usize, usize); 12] = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    for (i, j) in EDGES {
        out.push(LineVertexData::new(corners[i], color));
        out.push(LineVertexData::new(corners[j], color));
    }
}

#[inline]
fn extract_orthonormal_rotation(m: Mat4) -> Quat {
    let x = m.x_axis.truncate().normalize_or(Vec3::X);
    let y_raw = m.y_axis.truncate();
    let y_orth = y_raw - x * y_raw.dot(x);
    let y = if y_orth.length_squared() > 1e-8 {
        y_orth.normalize()
    } else if x.y.abs() < 0.9 {
        (Vec3::Y - x * x.y).normalize_or(Vec3::Y)
    } else {
        (Vec3::Z - x * x.z).normalize_or(Vec3::Z)
    };
    let z = x.cross(y).normalize_or(Vec3::Z);
    Quat::from_mat3(&Mat3::from_cols(x, y, z)).normalize()
}

#[inline]
fn unit_vector_for_axis(axis: GizmoAxis) -> Vec3 {
    match axis {
        GizmoAxis::X | GizmoAxis::YZ => Vec3::X,
        GizmoAxis::Y | GizmoAxis::XZ => Vec3::Y,
        GizmoAxis::Z | GizmoAxis::XY => Vec3::Z,
        GizmoAxis::XYZ => Vec3::ONE,
    }
}

#[inline]
fn plane_axes_for_handle(axis: GizmoAxis, basis: Quat) -> (Vec3, Vec3, Vec3) {
    let ax = (basis * Vec3::X).normalize_or(Vec3::X);
    let ay = (basis * Vec3::Y).normalize_or(Vec3::Y);
    let az = (basis * Vec3::Z).normalize_or(Vec3::Z);
    match axis {
        GizmoAxis::XY => (ax, ay, az),
        GizmoAxis::XZ => (ax, az, ay),
        GizmoAxis::YZ => (ay, az, ax),
        GizmoAxis::X | GizmoAxis::Y | GizmoAxis::Z | GizmoAxis::XYZ => (ax, ay, az),
    }
}

/// Exact closest distance and ray parameter `(dist, ray_t)` between `ray` (`t >= 0`) and finite 3D
/// line segment `[p0, p1]`.
#[inline]
fn ray_segment_closest(ray: &Ray, p0: Vec3, p1: Vec3) -> (f32, f32) {
    let seg = p1 - p0;
    let e = seg.length_squared();
    let r = ray.origin - p0;
    if e <= 1e-12 {
        let t = (-ray.dir.dot(r)).max(0.0);
        return (ray.at(t).distance(p0), t);
    }
    let b = ray.dir.dot(seg);
    let c = ray.dir.dot(r);
    let f = seg.dot(r);
    let denom = e - b * b;

    let mut u = if denom > 1e-8 {
        ((f - b * c) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut t = b * u - c;
    if t < 0.0 {
        t = 0.0;
        u = (f / e).clamp(0.0, 1.0);
    }
    let pt_ray = ray.at(t);
    let pt_seg = p0 + seg * u;
    (pt_ray.distance(pt_seg), t)
}

fn pick_translate_axis(ray: &Ray, origin: Vec3, axes: [Vec3; 3], len: f32) -> Option<GizmoAxis> {
    let [ax, ay, az] = axes;
    let mut best: Option<(f32, GizmoAxis)> = None;

    // 1. Planar squares [0.22*L .. 0.48*L]^2 on XY, XZ, YZ.
    let q_lo = 0.22 * len;
    let q_hi = 0.48 * len;
    for (plane_axis, u_dir, v_dir, normal) in [
        (GizmoAxis::XY, ax, ay, az),
        (GizmoAxis::XZ, ax, az, ay),
        (GizmoAxis::YZ, ay, az, ax),
    ] {
        let denom = ray.dir.dot(normal);
        if denom.abs() <= 1e-5 {
            continue;
        }
        let t = (origin - ray.origin).dot(normal) / denom;
        if t < 0.0 {
            continue;
        }
        let rel = ray.at(t) - origin;
        let u = rel.dot(u_dir);
        let v = rel.dot(v_dir);
        if (q_lo..=q_hi).contains(&u)
            && (q_lo..=q_hi).contains(&v)
            && best.is_none_or(|(bt, _)| t < bt)
        {
            best = Some((t, plane_axis));
        }
    }

    // 2. Axis arrow capsules [0.12*L .. 1.06*L] with pick radius 0.075*L.
    let cap_radius = 0.075 * len;
    for (axis, dir) in [(GizmoAxis::X, ax), (GizmoAxis::Y, ay), (GizmoAxis::Z, az)] {
        let p0 = origin + dir * (0.12 * len);
        let p1 = origin + dir * (1.06 * len);
        let (dist, t) = ray_segment_closest(ray, p0, p1);
        if dist <= cap_radius && best.is_none_or(|(bt, _)| t < bt) {
            best = Some((t, axis));
        }
    }

    best.map(|(_, axis)| axis)
}

fn pick_rotate_axis(ray: &Ray, origin: Vec3, axes: [Vec3; 3], len: f32) -> Option<GizmoAxis> {
    let [ax, ay, az] = axes;
    let ring_tol = 0.085 * len;
    let edge_tube_tol = 0.07 * len;
    let mut best: Option<(f32, GizmoAxis)> = None;

    for (axis, normal, u_dir, v_dir) in [
        (GizmoAxis::X, ax, ay, az),
        (GizmoAxis::Y, ay, az, ax),
        (GizmoAxis::Z, az, ax, ay),
    ] {
        let denom = ray.dir.dot(normal);
        let mut ring_hit_t: Option<f32> = None;
        if denom.abs() >= 0.08 {
            let t = (origin - ray.origin).dot(normal) / denom;
            if t >= 0.0 {
                let r = (ray.at(t) - origin).length();
                if (r - len).abs() <= ring_tol {
                    ring_hit_t = Some(t);
                }
            }
        }

        // Edge-on polyline torus tube fallback when viewed nearly parallel to the ring plane.
        if ring_hit_t.is_none() {
            let segs = 32_u32;
            let mut best_seg_t: Option<f32> = None;
            for i in 0..segs {
                let a0 = (i as f32 / segs as f32) * TAU;
                let a1 = ((i + 1) as f32 / segs as f32) * TAU;
                let (s0, c0) = a0.sin_cos();
                let (s1, c1) = a1.sin_cos();
                let p0 = origin + (u_dir * c0 + v_dir * s0) * len;
                let p1 = origin + (u_dir * c1 + v_dir * s1) * len;
                let (dist, t) = ray_segment_closest(ray, p0, p1);
                if dist <= edge_tube_tol && best_seg_t.is_none_or(|bt| t < bt) {
                    best_seg_t = Some(t);
                }
            }
            ring_hit_t = best_seg_t;
        }

        if let Some(t) = ring_hit_t
            && best.is_none_or(|(bt, _)| t < bt)
        {
            best = Some((t, axis));
        }
    }

    best.map(|(_, axis)| axis)
}

fn pick_scale_axis(
    ray: &Ray,
    origin: Vec3,
    basis: Quat,
    axes: [Vec3; 3],
    len: f32,
) -> Option<GizmoAxis> {
    let [ax, ay, az] = axes;
    let mut best: Option<(f32, GizmoAxis)> = None;

    // 1. Center uniform XYZ OBB cube.
    let center_obb = ColliderShape::Obb {
        half_extents: Vec3::splat(0.11 * len),
        world: Mat4::from_rotation_translation(basis, origin),
    };
    if let Some(t) = center_obb.raycast(ray) {
        best = Some((t, GizmoAxis::XYZ));
    }

    // 2. Cube-tipped X, Y, Z handles (shaft capsule + tip OBB).
    let shaft_radius = 0.07 * len;
    let tip_half = Vec3::splat(0.085 * len);
    for (axis, dir) in [(GizmoAxis::X, ax), (GizmoAxis::Y, ay), (GizmoAxis::Z, az)] {
        let p0 = origin + dir * (0.16 * len);
        let p1 = origin + dir * (0.90 * len);
        let (dist, cap_t) = ray_segment_closest(ray, p0, p1);
        if dist <= shaft_radius && best.is_none_or(|(bt, _)| cap_t < bt) {
            best = Some((cap_t, axis));
        }
        let tip_obb = ColliderShape::Obb {
            half_extents: tip_half,
            world: Mat4::from_rotation_translation(basis, origin + dir * (0.95 * len)),
        };
        if let Some(tip_t) = tip_obb.raycast(ray)
            && best.is_none_or(|(bt, _)| tip_t < bt)
        {
            best = Some((tip_t, axis));
        }
    }

    best.map(|(_, axis)| axis)
}

/// Closest-point coordinate `s` along infinite axis line `origin + s * axis_dir` from `ray`,
/// clamped safely at grazing view angles (`sin^2(theta) >= 1e-3`).
fn project_ray_onto_axis(ray: &Ray, origin: Vec3, axis_dir: Vec3, handle_len: f32) -> Option<f32> {
    let a = axis_dir.normalize_or_zero();
    if a.length_squared() < 0.5 {
        return None;
    }
    let d = ray.dir;
    let r = ray.origin - origin;
    let b = a.dot(d);
    let raw_denom = 1.0 - b * b;
    let safe_denom = raw_denom.max(1e-3);
    let d_dot_r = d.dot(r);
    let a_dot_r = a.dot(r);

    let ray_t = (b * a_dot_r - d_dot_r) / safe_denom;
    if ray_t < -0.5 * handle_len {
        return None;
    }
    let s = (a_dot_r - b * d_dot_r) / safe_denom;
    s.is_finite().then_some(s)
}

fn intersect_ray_plane_point(ray: &Ray, plane_origin: Vec3, plane_normal: Vec3) -> Option<Vec3> {
    let denom = ray.dir.dot(plane_normal);
    if denom.abs() <= 1e-5 {
        return None;
    }
    let t = (plane_origin - ray.origin).dot(plane_normal) / denom;
    if t < 0.0 || !t.is_finite() {
        return None;
    }
    Some(ray.at(t))
}

fn compute_ring_grab_angle(
    ray: &Ray,
    origin: Vec3,
    axis: GizmoAxis,
    basis: Quat,
    camera_forward: Vec3,
    handle_len: f32,
) -> Option<f32> {
    let ax = (basis * Vec3::X).normalize_or(Vec3::X);
    let ay = (basis * Vec3::Y).normalize_or(Vec3::Y);
    let az = (basis * Vec3::Z).normalize_or(Vec3::Z);
    let (ring_n, tan_u, tan_v) = match axis {
        GizmoAxis::X => (ax, ay, az),
        GizmoAxis::Y => (ay, az, ax),
        GizmoAxis::Z => (az, ax, ay),
        GizmoAxis::XY | GizmoAxis::XZ | GizmoAxis::YZ | GizmoAxis::XYZ => return None,
    };

    let denom = ray.dir.dot(ring_n);
    if denom.abs() >= 0.05 {
        let t = (origin - ray.origin).dot(ring_n) / denom;
        if t >= 0.0 && t.is_finite() {
            let rel = ray.at(t) - origin;
            let x = rel.dot(tan_u);
            let y = rel.dot(tan_v);
            if x * x + y * y > 1e-10 {
                return Some(y.atan2(x));
            }
        }
    }

    // Grazing-angle fallback: project onto the camera-facing plane and measure tangent motion.
    let hit = intersect_ray_plane_point(ray, origin, -camera_forward)?;
    let tangent = ring_n.cross(camera_forward).normalize_or(tan_u);
    Some(((hit - origin).dot(tangent)) / handle_len.max(1e-3))
}

#[inline]
fn shortest_angle_diff(from_rad: f32, to_rad: f32) -> f32 {
    let mut diff = (to_rad - from_rad) % TAU;
    if diff > PI {
        diff -= TAU;
    } else if diff <= -PI {
        diff += TAU;
    }
    diff
}

#[inline]
fn clamp_scale_vec(v: Vec3) -> Vec3 {
    let clamp_axis = |c: f32| -> f32 {
        if !c.is_finite() {
            1.0
        } else if c < 0.0 {
            c.min(-MIN_SCALE_CLAMP)
        } else {
            c.max(MIN_SCALE_CLAMP)
        }
    };
    Vec3::new(clamp_axis(v.x), clamp_axis(v.y), clamp_axis(v.z))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::PerspectiveCamera;

    #[test]
    fn translate_x_and_xz_on_child_inside_rotated_scaled_parent_group() {
        let mut scene = Scene::new();
        let parent = scene.add_group(
            "rotated_parent",
            Transform::from_xyz(2.0, 1.0, -3.0)
                .with_rotation(Quat::from_rotation_y(FRAC_PI_2))
                .with_uniform_scale(2.0),
        );
        let child = scene.add_mesh_to(
            parent,
            Mesh::new(BoxGeometry::cube(0.5), StandardMaterial::gold()).with_xyz(1.0, 0.0, 0.0),
        );
        // Initial world pos: (2, 1, -3) + R_y(90°) * (2 * (1, 0, 0)) = (2, 1, -5).
        let start_world = scene.world_position(child);
        assert!(start_world.distance(Vec3::new(2.0, 1.0, -5.0)) < 1e-5);

        let cam = PerspectiveCamera::new(0.7, 16.0 / 9.0, 0.1, 100.0)
            .look_at(Vec3::new(2.0, 6.0, 2.0), start_world)
            .into_camera();

        let mut gizmo = TransformControls::new()
            .with_target(child)
            .with_mode(GizmoMode::Translate)
            .with_space(GizmoSpace::World);
        let len = gizmo.gizmo_scale(start_world, &cam);

        // Miss test far away from handles.
        let miss_ray = Ray::new(cam.eye, Vec3::new(-10.0, 8.0, -5.0) - cam.eye);
        assert_eq!(gizmo.hover(&miss_ray, &scene, &cam), None);
        assert!(!gizmo.begin_drag(&miss_ray, &scene, &cam));

        // 1. Hover & drag +X arrow by +3.0 world units.
        let grab_x = start_world + Vec3::X * (0.55 * len);
        let ray_x0 = Ray::new(cam.eye, grab_x - cam.eye);
        assert_eq!(gizmo.hover(&ray_x0, &scene, &cam), Some(GizmoAxis::X));
        assert!(gizmo.begin_drag(&ray_x0, &scene, &cam));
        assert!(gizmo.is_dragging());
        assert_eq!(gizmo.active_axis, Some(GizmoAxis::X));

        let ray_x1 = Ray::new(cam.eye, (grab_x + Vec3::X * 3.0) - cam.eye);
        assert!(gizmo.update_drag(&ray_x1, &mut scene));
        assert!(gizmo.end_drag());
        assert!(!gizmo.is_dragging());

        let after_x = scene.world_position(child);
        assert!(
            after_x.distance(Vec3::new(5.0, 1.0, -5.0)) < 1e-4,
            "expected world (5, 1, -5), got {after_x}"
        );

        // 2. Hover & drag XZ planar quad by (-1.5, 0.0, +2.5) with snap_translate = 0.5.
        gizmo.snap_translate = Some(0.5);
        let len2 = gizmo.gizmo_scale(after_x, &cam);
        let grab_xz = after_x + (Vec3::X + Vec3::Z) * (0.35 * len2);
        let ray_xz0 = Ray::new(cam.eye, grab_xz - cam.eye);
        assert_eq!(gizmo.hover(&ray_xz0, &scene, &cam), Some(GizmoAxis::XZ));
        assert!(gizmo.begin_drag(&ray_xz0, &scene, &cam));

        let ray_xz1 = Ray::new(cam.eye, (grab_xz + Vec3::new(-1.48, 0.0, 2.52)) - cam.eye);
        assert!(gizmo.update_drag(&ray_xz1, &mut scene));
        assert!(gizmo.end_drag());

        let after_xz = scene.world_position(child);
        assert!(
            after_xz.distance(Vec3::new(3.5, 1.0, -2.5)) < 1e-4,
            "expected snapped world (3.5, 1.0, -2.5), got {after_xz}"
        );

        // Visual builders emit valid lines and non-pickable scene meshes without polluting Scene::pick.
        let lines = gizmo.build_lines(&scene, &cam).expect("gizmo lines");
        assert!(!lines.vertices.is_empty());
        assert_eq!(lines.vertices.len() % 2, 0);

        let gizmo_root = gizmo.sync_to_scene(&mut scene, &cam).expect("gizmo root");
        assert!(scene.graph().world_visible(gizmo_root));
        // Ray right through a gizmo handle still ignores non-pickable gizmo meshes in Scene::pick!
        assert_ne!(scene.pick(&ray_xz0).map(|h| h.tag), Some(gizmo_root));
    }

    #[test]
    fn rotate_90_degrees_around_y_and_scale_along_z_and_uniform_xyz() {
        let mut scene = Scene::new();
        let node = scene.add_mesh(Mesh::new(
            BoxGeometry::new(1.0, 1.0, 1.0),
            StandardMaterial::chrome(),
        ));
        let cam = PerspectiveCamera::new(0.7, 1.5, 0.1, 100.0)
            .look_at(Vec3::new(3.5, 4.5, 5.5), Vec3::ZERO)
            .into_camera();

        // 1. Rotate 90 degrees (+FRAC_PI_2) around +Y ring (XZ plane).
        let mut gizmo = TransformControls::new()
            .with_target(node)
            .with_mode(GizmoMode::Rotate);
        let len = gizmo.gizmo_scale(Vec3::ZERO, &cam);

        let a0 = 0.35_f32;
        let a1 = a0 + FRAC_PI_2;
        let ring_start = Vec3::new(len * a0.sin(), 0.0, len * a0.cos());
        let ring_end = Vec3::new(len * a1.sin(), 0.0, len * a1.cos());
        let r0 = Ray::new(cam.eye, ring_start - cam.eye);
        let r1 = Ray::new(cam.eye, ring_end - cam.eye);

        assert_eq!(gizmo.hover(&r0, &scene, &cam), Some(GizmoAxis::Y));
        assert!(gizmo.begin_drag(&r0, &scene, &cam));
        assert!(gizmo.update_drag(&r1, &mut scene));
        assert!(gizmo.end_drag());

        let rot = scene.graph().node(node).expect("node").transform.rotation;
        let rotated_z = rot * Vec3::Z;
        assert!(
            rotated_z.distance(Vec3::X) < 1e-4,
            "expected +Z rotated +90° around +Y to +X, got {rotated_z}"
        );

        // Reset rotation to identity and switch to Scale mode.
        scene.transform_mut(node).expect("tf").rotation = Quat::IDENTITY;
        gizmo.set_mode(GizmoMode::Scale);
        let scale_lines = gizmo.build_lines(&scene, &cam).expect("scale lines");
        assert_eq!(scale_lines.vertices.len() % 2, 0);
        assert!(gizmo.sync_gizmo_meshes(&mut scene, &cam).is_some());

        // 2. Scale along +Z to 2.0x by dragging from 0.8*L out to 1.6*L.
        let z_grab = Vec3::new(0.0, 0.0, 0.8 * len);
        let z_pull = Vec3::new(0.0, 0.0, 1.6 * len);
        let sz0 = Ray::new(cam.eye, z_grab - cam.eye);
        let sz1 = Ray::new(cam.eye, z_pull - cam.eye);
        assert_eq!(gizmo.hover(&sz0, &scene, &cam), Some(GizmoAxis::Z));
        assert!(gizmo.begin_drag(&sz0, &scene, &cam));
        assert!(gizmo.update_drag(&sz1, &mut scene));
        assert!(gizmo.end_drag());

        let sc_z = scene.graph().node(node).expect("node").transform.scale;
        assert!((sc_z.x - 1.0).abs() < 1e-4);
        assert!((sc_z.y - 1.0).abs() < 1e-4);
        assert!(
            (sc_z.z - 2.0).abs() < 1e-4,
            "expected scale.z == 2.0, got {sc_z}"
        );

        // 3. Uniform XYZ center cube scale up and minimum >= 0.02 clamp!
        let center_ray = Ray::new(cam.eye, Vec3::ZERO - cam.eye);
        assert_eq!(gizmo.hover(&center_ray, &scene, &cam), Some(GizmoAxis::XYZ));
        assert!(gizmo.begin_drag(&center_ray, &scene, &cam));

        let cam_right = cam.forward().cross(cam.up).normalize();
        let cam_up = cam_right.cross(cam.forward()).normalize();
        let diag = (cam_right + cam_up).normalize();

        // Drag +len along screen diagonal -> ratio = 2.0 -> (2.0, 2.0, 4.0).
        let up_ray = Ray::new(cam.eye, (diag * len) - cam.eye);
        assert!(gizmo.update_drag(&up_ray, &mut scene));
        let sc_up = scene.graph().node(node).expect("node").transform.scale;
        assert!(
            (sc_up - Vec3::new(2.0, 2.0, 4.0)).length() < 1e-3,
            "got {sc_up}"
        );

        // Drag far negative along screen diagonal -> clamps cleanly to >= 0.02!
        let crush_ray = Ray::new(cam.eye, (-diag * (5.0 * len)) - cam.eye);
        assert!(gizmo.update_drag(&crush_ray, &mut scene));
        assert!(gizmo.end_drag());
        let sc_min = scene.graph().node(node).expect("node").transform.scale;
        assert!((sc_min - Vec3::splat(MIN_SCALE_CLAMP)).length() < 1e-5);
    }

    #[test]
    fn local_space_orthographic_snapping_grazing_and_detach_lifecycle() {
        let mut scene = Scene::new();
        let node = scene.add_mesh(
            Mesh::new(BoxGeometry::cube(1.0), StandardMaterial::gold())
                .with_rotation(Quat::from_rotation_y(FRAC_PI_2)),
        );
        let ortho = crate::camera::OrthographicCamera::new(4.0, 1.5, 0.1, 100.0)
            .look_at(Vec3::new(4.0, 5.0, 6.0), Vec3::ZERO)
            .into_camera();

        let mut gizmo = TransformControls::new()
            .with_target(node)
            .with_space(GizmoSpace::Local)
            .with_screen_size(0.2);
        let len = gizmo.gizmo_scale(Vec3::ZERO, &ortho);
        // Orthographic scale depends on half_height (2 * 4.0 * 0.2 = 1.6), independent of eye distance.
        assert!((len - 1.6).abs() < 1e-5);

        // Local +X of a +90° Y-rotated node points along world -Z!
        let local_x_world = Vec3::NEG_Z;
        let grab_pt = local_x_world * (0.6 * len);
        let r0 = Ray::new(grab_pt - ortho.forward() * 10.0, ortho.forward());
        assert_eq!(gizmo.hover(&r0, &scene, &ortho), Some(GizmoAxis::X));
        assert!(gizmo.begin_drag(&r0, &scene, &ortho));

        let r1 = Ray::new(
            (grab_pt + local_x_world * 2.5) - ortho.forward() * 10.0,
            ortho.forward(),
        );
        assert!(gizmo.update_drag(&r1, &mut scene));
        // Near-parallel grazing ray stays finite and clamped without NaN blowup.
        let grazing = Ray::new(Vec3::new(0.0, 0.01, 5.0), Vec3::new(0.0, -0.0005, -1.0));
        assert!(gizmo.update_drag(&grazing, &mut scene));
        assert!(scene.world_position(node).is_finite());
        assert!(gizmo.end_drag());

        // Detaching hides the synced 3D gizmo root group cleanly.
        let root = gizmo.sync_to_scene(&mut scene, &ortho).expect("synced");
        assert!(scene.graph().world_visible(root));
        gizmo.detach();
        assert_eq!(gizmo.target(), None);
        assert_eq!(gizmo.sync_to_scene(&mut scene, &ortho), None);
        assert!(!scene.graph().world_visible(root));
    }
}
