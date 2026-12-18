//! GPU- and runtime-free stereo & XR primitives: OpenXR-convention asymmetric frustum angles
//! ([`XrFov`]), 6-DoF rigid poses ([`XrPose`]), stereo eye views ([`XrEye`], [`XrView`],
//! [`XrStereoViews`]), and tracked hand controller input ([`XrHand`], [`XrButtons`],
//! [`XrControllerState`]).
//!
//! Conventions match the rest of Relic and OpenXR:
//! - Right-handed world and view space: `+X` right, `+Y` up, `+Z` toward viewer (cameras and aim
//!   rays look down `-Z` at identity orientation).
//! - Clip-space depth in `0..=1` (`wgpu` / WebGPU), with `+Y` up in NDC (no Vulkan Y-flip).
//! - All angles in radians; [`XrFov`] follows OpenXR's `XrFovf` signed half-angle convention
//!   (`angle_left < 0 < angle_right` and `angle_down < 0 < angle_up` for a centered frustum).

use std::f32::consts::FRAC_PI_4;

use glam::{Mat4, Quat, Vec3, Vec4};

use crate::camera::{Camera, Ray};

mod input;
pub use input::{XrButtons, XrControllerState, XrHand};

/// Average human interpupillary distance (`64 mm`) in meters.
pub const DEFAULT_XR_IPD_METERS: f32 = 0.064;

/// Default near clip plane distance for XR views (`5 cm`) in meters.
pub const DEFAULT_XR_NEAR: f32 = 0.05;

/// Default far clip plane distance for XR views (`200 m`) in meters.
pub const DEFAULT_XR_FAR: f32 = 200.0;

/// Maximum safe half-angle magnitude (`~89.38°`) before `tan` approaches singularity.
const MAX_HALF_FOV_RAD: f32 = 1.56;

/// Minimum angular span between opposite frustum sides (`angle_right - angle_left`) in radians.
const MIN_FOV_SPAN_RAD: f32 = 1.0e-4;

/// Minimum positive near plane distance in meters.
const MIN_NEAR_PLANE: f32 = 1.0e-4;

/// Minimum separation between `far` and `near` clip planes in meters.
const MIN_CLIP_SPAN: f32 = 1.0e-3;

/// Asymmetric perspective field-of-view half-angles in radians (OpenXR `XrFovf` convention).
///
/// Angles are measured from the view's forward `-Z` optical axis:
/// - `angle_left`: negative to the left of `-Z`, positive to the right.
/// - `angle_right`: positive to the right of `-Z`, negative to the left (`angle_right > angle_left`).
/// - `angle_up`: positive above `-Z`, negative below (`angle_up > angle_down`).
/// - `angle_down`: negative below `-Z`, positive above.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct XrFov {
    /// Left frustum plane angle from `-Z`, in radians (typically negative).
    pub angle_left: f32,
    /// Right frustum plane angle from `-Z`, in radians (typically positive).
    pub angle_right: f32,
    /// Top frustum plane angle from `-Z`, in radians (typically positive).
    pub angle_up: f32,
    /// Bottom frustum plane angle from `-Z`, in radians (typically negative).
    pub angle_down: f32,
}

impl Default for XrFov {
    /// Symmetric `90° × 90°` (`±π/4` radians) field of view.
    #[inline]
    fn default() -> Self {
        Self {
            angle_left: -FRAC_PI_4,
            angle_right: FRAC_PI_4,
            angle_up: FRAC_PI_4,
            angle_down: -FRAC_PI_4,
        }
    }
}

impl XrFov {
    /// Creates an [`XrFov`] from explicit signed OpenXR half-angles in radians.
    #[inline]
    pub const fn new(angle_left: f32, angle_right: f32, angle_up: f32, angle_down: f32) -> Self {
        Self {
            angle_left,
            angle_right,
            angle_up,
            angle_down,
        }
    }

    /// Creates a centered symmetric [`XrFov`] matching a pinhole camera with vertical field of
    /// view `fov_y_rad` and `aspect` (`width / height`).
    pub fn symmetric(fov_y_rad: f32, aspect: f32) -> Self {
        let half_y = if fov_y_rad.is_finite() {
            (fov_y_rad * 0.5).clamp(MIN_FOV_SPAN_RAD, MAX_HALF_FOV_RAD)
        } else {
            FRAC_PI_4
        };
        let safe_aspect = if aspect.is_finite() {
            aspect.max(1.0e-4)
        } else {
            1.0
        };
        let tan_y = half_y.tan();
        let half_x = (tan_y * safe_aspect)
            .atan()
            .clamp(MIN_FOV_SPAN_RAD, MAX_HALF_FOV_RAD);
        Self {
            angle_left: -half_x,
            angle_right: half_x,
            angle_up: half_y,
            angle_down: -half_y,
        }
    }

    /// Creates a per-eye stereo [`XrFov`] whose horizontal frustum shifts outward (temporally) by
    /// `outward_asymmetry` as a fraction of the half horizontal tangent span while preserving the
    /// exact `aspect` ratio and vertical `fov_y_rad`.
    ///
    /// Positive `outward_asymmetry` widens the temporal (outer) peripheral angle and narrows the
    /// nasal (inner) angle, matching commercial VR headsets; `0.0` yields [`Self::symmetric`].
    pub fn stereo_eye(eye: XrEye, fov_y_rad: f32, aspect: f32, outward_asymmetry: f32) -> Self {
        let base = Self::symmetric(fov_y_rad, aspect);
        let asym = if outward_asymmetry.is_finite() {
            outward_asymmetry.clamp(-0.85, 0.85)
        } else {
            0.0
        };
        if asym.abs() <= 1.0e-7 {
            return base;
        }
        let half_tan_x = base.angle_right.tan();
        let shift = match eye {
            XrEye::Left => -asym * half_tan_x,
            XrEye::Right => asym * half_tan_x,
        };
        let left = (-half_tan_x + shift)
            .atan()
            .clamp(-MAX_HALF_FOV_RAD, MAX_HALF_FOV_RAD);
        let right = (half_tan_x + shift)
            .atan()
            .clamp(-MAX_HALF_FOV_RAD, MAX_HALF_FOV_RAD);
        Self {
            angle_left: left,
            angle_right: right,
            angle_up: base.angle_up,
            angle_down: base.angle_down,
        }
        .sanitized()
    }

    /// Clamps non-finite, inverted, or near-`±90°` angles to a well-formed frustum.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let clamp_angle = |a: f32, fallback: f32| {
            if a.is_finite() {
                a.clamp(-MAX_HALF_FOV_RAD, MAX_HALF_FOV_RAD)
            } else {
                fallback
            }
        };
        let mut left = clamp_angle(self.angle_left, -FRAC_PI_4);
        let mut right = clamp_angle(self.angle_right, FRAC_PI_4);
        if right < left + MIN_FOV_SPAN_RAD {
            let mid = ((left + right) * 0.5).clamp(
                -MAX_HALF_FOV_RAD + MIN_FOV_SPAN_RAD,
                MAX_HALF_FOV_RAD - MIN_FOV_SPAN_RAD,
            );
            left = mid - 0.5 * MIN_FOV_SPAN_RAD;
            right = mid + 0.5 * MIN_FOV_SPAN_RAD;
        }
        let mut down = clamp_angle(self.angle_down, -FRAC_PI_4);
        let mut up = clamp_angle(self.angle_up, FRAC_PI_4);
        if up < down + MIN_FOV_SPAN_RAD {
            let mid = ((down + up) * 0.5).clamp(
                -MAX_HALF_FOV_RAD + MIN_FOV_SPAN_RAD,
                MAX_HALF_FOV_RAD - MIN_FOV_SPAN_RAD,
            );
            down = mid - 0.5 * MIN_FOV_SPAN_RAD;
            up = mid + 0.5 * MIN_FOV_SPAN_RAD;
        }
        Self {
            angle_left: left,
            angle_right: right,
            angle_up: up,
            angle_down: down,
        }
    }

    /// Total horizontal angular span (`angle_right - angle_left`) in radians.
    #[inline]
    pub fn horizontal_fov_rad(self) -> f32 {
        let s = self.sanitized();
        s.angle_right - s.angle_left
    }

    /// Total vertical angular span (`angle_up - angle_down`) in radians.
    #[inline]
    pub fn vertical_fov_rad(self) -> f32 {
        let s = self.sanitized();
        s.angle_up - s.angle_down
    }

    /// Effective frustum aspect ratio `(tan(right) - tan(left)) / (tan(up) - tan(down))`.
    #[inline]
    pub fn aspect(self) -> f32 {
        let (tan_l, tan_r, tan_u, tan_d) = self.tan_bounds();
        ((tan_r - tan_l) / (tan_u - tan_d).max(1.0e-6)).max(1.0e-4)
    }

    /// Returns a copy whose horizontal tangent bounds are scaled to `new_aspect`, preserving both
    /// the vertical angles and the horizontal asymmetry ratio.
    #[must_use]
    pub fn with_aspect(self, new_aspect: f32) -> Self {
        let target_aspect = if new_aspect.is_finite() {
            new_aspect.max(1.0e-4)
        } else {
            1.0
        };
        let s = self.sanitized();
        let (tan_l, tan_r, tan_u, tan_d) = s.tan_bounds();
        let cur_w = (tan_r - tan_l).max(1.0e-6);
        let target_w = target_aspect * (tan_u - tan_d).max(1.0e-6);
        let scale = target_w / cur_w;
        Self {
            angle_left: (tan_l * scale).atan(),
            angle_right: (tan_r * scale).atan(),
            angle_up: s.angle_up,
            angle_down: s.angle_down,
        }
        .sanitized()
    }

    /// Outer angular union enclosing both `self` and `other` (used to form a cyclopean frustum
    /// covering both stereo eyes for shared CSM shadow fitting).
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        let a = self.sanitized();
        let b = other.sanitized();
        Self {
            angle_left: a.angle_left.min(b.angle_left),
            angle_right: a.angle_right.max(b.angle_right),
            angle_up: a.angle_up.max(b.angle_up),
            angle_down: a.angle_down.min(b.angle_down),
        }
        .sanitized()
    }

    /// Tangent half-spans `(tan_left, tan_right, tan_up, tan_down)` of the sanitized angles.
    #[inline]
    pub fn tan_bounds(self) -> (f32, f32, f32, f32) {
        let s = self.sanitized();
        (
            s.angle_left.tan(),
            s.angle_right.tan(),
            s.angle_up.tan(),
            s.angle_down.tan(),
        )
    }

    /// Right-handed (`+X` right, `+Y` up, `-Z` forward) off-axis perspective projection matrix
    /// mapping view-space `z = -near` to clip depth `0.0` and `z = -far` to clip depth `1.0`
    /// (`wgpu` / WebGPU convention, `+Y` up in NDC).
    pub fn projection_matrix(self, near: f32, far: f32) -> Mat4 {
        let (tan_l, tan_r, tan_u, tan_d) = self.tan_bounds();
        let n = if near.is_finite() {
            near.max(MIN_NEAR_PLANE)
        } else {
            DEFAULT_XR_NEAR
        };
        let f = if far.is_finite() {
            far.max(n + MIN_CLIP_SPAN)
        } else {
            (n + DEFAULT_XR_FAR).max(n + MIN_CLIP_SPAN)
        };
        let tan_w = (tan_r - tan_l).max(1.0e-6);
        let tan_h = (tan_u - tan_d).max(1.0e-6);
        let z_range = f - n;

        Mat4::from_cols(
            Vec4::new(2.0 / tan_w, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 2.0 / tan_h, 0.0, 0.0),
            Vec4::new(
                (tan_r + tan_l) / tan_w,
                (tan_u + tan_d) / tan_h,
                -f / z_range,
                -1.0,
            ),
            Vec4::new(0.0, 0.0, -(f * n) / z_range, 0.0),
        )
    }
}

/// Rigid 6-DoF pose (`position` in meters + unit `orientation` quaternion) in right-handed world
/// or tracking space (`+X` right, `+Y` up, `-Z` forward at identity).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct XrPose {
    /// Position in meters.
    pub position: Vec3,
    /// Orientation quaternion (`Quat::IDENTITY` looks along `-Z` with `+Y` up).
    pub orientation: Quat,
}

impl Default for XrPose {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl XrPose {
    /// Identity pose at the origin looking down `-Z` with `+Y` up.
    pub const IDENTITY: Self = Self {
        position: Vec3::ZERO,
        orientation: Quat::IDENTITY,
    };

    /// Creates a pose, normalizing `orientation` (falling back to [`Quat::IDENTITY`] if degenerate).
    #[inline]
    pub fn new(position: Vec3, orientation: Quat) -> Self {
        Self {
            position: if position.is_finite() {
                position
            } else {
                Vec3::ZERO
            },
            orientation: sanitize_quat(orientation),
        }
    }

    /// Creates an unrotated pose at `position`.
    #[inline]
    pub fn from_position(position: Vec3) -> Self {
        Self::new(position, Quat::IDENTITY)
    }

    /// Creates a pose positioned at `eye` looking toward `target` with `up` hint.
    pub fn look_at(eye: Vec3, target: Vec3, up: Vec3) -> Self {
        let forward = (target - eye).normalize_or(Vec3::NEG_Z);
        let up_hint = up.normalize_or(Vec3::Y);
        let mut right = forward.cross(up_hint);
        if right.length_squared() < 1.0e-8 {
            let fallback_up = if forward.y.abs() < 0.99 {
                Vec3::Y
            } else {
                Vec3::Z
            };
            right = forward.cross(fallback_up);
        }
        let right = right.normalize_or(Vec3::X);
        let ortho_up = right.cross(forward).normalize_or(Vec3::Y);
        let rot_mat = glam::Mat3::from_cols(right, ortho_up, -forward);
        Self::new(eye, Quat::from_mat3(&rot_mat))
    }

    #[inline]
    fn unit_orientation(self) -> Quat {
        sanitize_quat(self.orientation)
    }

    /// Unit forward direction (`orientation * -Z`).
    #[inline]
    pub fn forward(self) -> Vec3 {
        self.unit_orientation() * Vec3::NEG_Z
    }

    /// Unit right direction (`orientation * +X`).
    #[inline]
    pub fn right(self) -> Vec3 {
        self.unit_orientation() * Vec3::X
    }

    /// Unit up direction (`orientation * +Y`).
    #[inline]
    pub fn up(self) -> Vec3 {
        self.unit_orientation() * Vec3::Y
    }

    /// Local-to-world rigid `4 × 4` transform matrix.
    #[inline]
    pub fn to_matrix(self) -> Mat4 {
        let pos = if self.position.is_finite() {
            self.position
        } else {
            Vec3::ZERO
        };
        Mat4::from_rotation_translation(self.unit_orientation(), pos)
    }

    /// World-to-view rigid `4 × 4` matrix (`Self::to_matrix().inverse()` without general matrix
    /// inversion drift).
    #[inline]
    pub fn view_matrix(self) -> Mat4 {
        let inv_rot = self.unit_orientation().conjugate();
        let pos = if self.position.is_finite() {
            self.position
        } else {
            Vec3::ZERO
        };
        Mat4::from_rotation_translation(inv_rot, -(inv_rot * pos))
    }

    /// Composes `self` (parent / stage-to-world origin) with a child `local` tracking-space pose.
    #[inline]
    #[must_use]
    pub fn transform_pose(self, local: Self) -> Self {
        let q = self.unit_orientation();
        let p = if self.position.is_finite() {
            self.position
        } else {
            Vec3::ZERO
        };
        let lp = if local.position.is_finite() {
            local.position
        } else {
            Vec3::ZERO
        };
        Self::new(p + q * lp, q * local.unit_orientation())
    }

    /// Forward ray originating at `self.position` along [`Self::forward`].
    #[inline]
    pub fn ray(self) -> Ray {
        Ray::new(self.position, self.forward())
    }
}

#[inline]
fn sanitize_quat(q: Quat) -> Quat {
    if q.is_finite() && q.length_squared() > 1.0e-12 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

/// Eye selector in a stereoscopic XR view configuration (`PRIMARY_STEREO`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum XrEye {
    /// Left eye (`index == 0`).
    Left,
    /// Right eye (`index == 1`).
    Right,
}

impl XrEye {
    /// Both stereo eyes in OpenXR view order (`[Left, Right]`).
    pub const ALL: [Self; 2] = [Self::Left, Self::Right];

    /// Zero-based eye index (`0` for [`Self::Left`], `1` for [`Self::Right`]).
    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::Left => 0,
            Self::Right => 1,
        }
    }

    /// Signed half-IPD multiplier along the head's `+X` right axis (`-0.5` for [`Self::Left`],
    /// `+0.5` for [`Self::Right`]).
    #[inline]
    pub const fn ipd_offset_factor(self) -> f32 {
        match self {
            Self::Left => -0.5,
            Self::Right => 0.5,
        }
    }
}

/// Single-eye XR view combining eye identity, 6-DoF [`XrPose`], and asymmetric [`XrFov`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct XrView {
    /// Which eye this view represents.
    pub eye: XrEye,
    /// Eye pose in world or tracking space.
    pub pose: XrPose,
    /// Per-eye off-axis field-of-view half-angles in radians.
    pub fov: XrFov,
}

impl XrView {
    /// Creates an [`XrView`] for `eye` with `pose` and `fov`.
    #[inline]
    pub const fn new(eye: XrEye, pose: XrPose, fov: XrFov) -> Self {
        Self { eye, pose, fov }
    }

    /// Converts this XR view into a Relic [`Camera`] with clip planes `(near, far)`.
    #[inline]
    pub fn to_camera(&self, near: f32, far: f32) -> Camera {
        Camera::from_xr_view(self.pose, self.fov, near, far)
    }

    /// Transforms this view's pose from tracking space into world space via `origin`.
    #[inline]
    #[must_use]
    pub fn transformed_by(mut self, origin: XrPose) -> Self {
        self.pose = origin.transform_pose(self.pose);
        self
    }
}

/// Stereoscopic pair of left and right [`XrView`]s plus shared `(near, far)` clip planes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct XrStereoViews {
    /// Left eye view.
    pub left: XrView,
    /// Right eye view.
    pub right: XrView,
    /// Near clip distance in meters (`> 0`).
    pub near: f32,
    /// Far clip distance in meters (`> near`).
    pub far: f32,
}

impl Default for XrStereoViews {
    fn default() -> Self {
        Self::from_head_pose(XrPose::IDENTITY, DEFAULT_XR_IPD_METERS, 1.57, 1.0)
    }
}

impl XrStereoViews {
    /// Wraps `left` and `right` views with [`DEFAULT_XR_NEAR`] and [`DEFAULT_XR_FAR`].
    #[inline]
    pub const fn new(left: XrView, right: XrView) -> Self {
        Self {
            left,
            right,
            near: DEFAULT_XR_NEAR,
            far: DEFAULT_XR_FAR,
        }
    }

    /// Synthesizes a stereo view pair from a center `head_pose`, interpupillary distance
    /// `ipd_meters`, vertical `fov_y_rad`, and per-eye `aspect`.
    pub fn from_head_pose(head_pose: XrPose, ipd_meters: f32, fov_y_rad: f32, aspect: f32) -> Self {
        Self::from_head_pose_asymmetric(head_pose, ipd_meters, fov_y_rad, aspect, 0.0)
    }

    /// Synthesizes a stereo view pair from a center `head_pose`, `ipd_meters`, vertical
    /// `fov_y_rad`, per-eye `aspect`, and outward horizontal frustum asymmetry
    /// (`outward_asymmetry`, see [`XrFov::stereo_eye`]).
    pub fn from_head_pose_asymmetric(
        head_pose: XrPose,
        ipd_meters: f32,
        fov_y_rad: f32,
        aspect: f32,
        outward_asymmetry: f32,
    ) -> Self {
        let ipd = if ipd_meters.is_finite() {
            ipd_meters.max(0.0)
        } else {
            DEFAULT_XR_IPD_METERS
        };
        let right_axis = head_pose.right();
        let left_pose = XrPose::new(
            head_pose.position + right_axis * (XrEye::Left.ipd_offset_factor() * ipd),
            head_pose.orientation,
        );
        let right_pose = XrPose::new(
            head_pose.position + right_axis * (XrEye::Right.ipd_offset_factor() * ipd),
            head_pose.orientation,
        );
        Self::new(
            XrView::new(
                XrEye::Left,
                left_pose,
                XrFov::stereo_eye(XrEye::Left, fov_y_rad, aspect, outward_asymmetry),
            ),
            XrView::new(
                XrEye::Right,
                right_pose,
                XrFov::stereo_eye(XrEye::Right, fov_y_rad, aspect, outward_asymmetry),
            ),
        )
    }

    /// Sets the near and far clip distances in meters.
    #[inline]
    #[must_use]
    pub fn with_clip_planes(mut self, near: f32, far: f32) -> Self {
        let n = if near.is_finite() {
            near.max(MIN_NEAR_PLANE)
        } else {
            DEFAULT_XR_NEAR
        };
        let f = if far.is_finite() {
            far.max(n + MIN_CLIP_SPAN)
        } else {
            (n + DEFAULT_XR_FAR).max(n + MIN_CLIP_SPAN)
        };
        self.near = n;
        self.far = f;
        self
    }

    /// Transforms both eye poses from local/stage tracking space into world space via `origin`.
    #[inline]
    #[must_use]
    pub fn transformed_by(mut self, origin: XrPose) -> Self {
        self.left = self.left.transformed_by(origin);
        self.right = self.right.transformed_by(origin);
        self
    }

    /// Returns the view for `eye`.
    #[inline]
    pub const fn view(&self, eye: XrEye) -> &XrView {
        match eye {
            XrEye::Left => &self.left,
            XrEye::Right => &self.right,
        }
    }

    /// Builds the Relic [`Camera`] for `eye`.
    #[inline]
    pub fn camera(&self, eye: XrEye) -> Camera {
        self.view(eye).to_camera(self.near, self.far)
    }

    /// Builds the left-eye Relic [`Camera`].
    #[inline]
    pub fn left_camera(&self) -> Camera {
        self.left.to_camera(self.near, self.far)
    }

    /// Builds the right-eye Relic [`Camera`].
    #[inline]
    pub fn right_camera(&self) -> Camera {
        self.right.to_camera(self.near, self.far)
    }

    /// Builds a cyclopean midpoint [`Camera`] whose frustum is the outer angular union of both
    /// eyes, suitable for shared single-pass CSM directional shadow fitting and offscreen mirrors.
    pub fn center_camera(&self) -> Camera {
        let mid_pos = (self.left.pose.position + self.right.pose.position) * 0.5;
        let q_left = sanitize_quat(self.left.pose.orientation);
        let mut q_right = sanitize_quat(self.right.pose.orientation);
        if q_left.dot(q_right) < 0.0 {
            q_right = -q_right;
        }
        let mid_rot = sanitize_quat(q_left.lerp(q_right, 0.5));
        let center_pose = XrPose::new(mid_pos, mid_rot);
        let union_fov = self.left.fov.union(self.right.fov);
        Camera::from_xr_view(center_pose, union_fov, self.near, self.far)
    }

    /// Measured interpupillary distance (`|right.position - left.position|`) in meters.
    #[inline]
    pub fn ipd_meters(&self) -> f32 {
        self.left.pose.position.distance(self.right.pose.position)
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_3, FRAC_PI_6};

    use glam::Vec2;
    use glam::camera::rh::proj::directx;

    use super::*;
    use crate::cull::Frustum;

    #[test]
    fn symmetric_xr_fov_matches_standard_directx_perspective_matrix() {
        let (fov_y, aspect, near, far) = (0.92, 16.0 / 9.0, 0.05, 150.0);
        let xr_proj = XrFov::symmetric(fov_y, aspect).projection_matrix(near, far);
        let dx_proj = directx::perspective(fov_y, aspect, near, far);
        assert!(
            xr_proj.abs_diff_eq(dx_proj, 1.0e-6),
            "symmetric XrFov matrix {xr_proj:?} must match directx::perspective {dx_proj:?}"
        );
    }

    #[test]
    fn asymmetric_off_axis_frustum_maps_exact_corners_to_right_handed_wgpu_clip_space() {
        // Deliberately skewed off-axis frustum: wider temporal left (-50°), narrower nasal right
        // (+32°), asymmetric vertical (+38° up, -44° down).
        let fov = XrFov::new(
            -50.0_f32.to_radians(),
            32.0_f32.to_radians(),
            38.0_f32.to_radians(),
            -44.0_f32.to_radians(),
        );
        let (near, far) = (0.1, 80.0);
        let proj = fov.projection_matrix(near, far);

        let project_ndc = |v: Vec3| -> Vec3 {
            let clip = proj * Vec4::new(v.x, v.y, v.z, 1.0);
            assert!(clip.w > 0.0, "points in front (-Z) must have positive w");
            clip.truncate() / clip.w
        };

        // Near-plane bottom-left corner -> (-1, -1, 0).
        let near_bl = Vec3::new(
            near * fov.angle_left.tan(),
            near * fov.angle_down.tan(),
            -near,
        );
        assert!(project_ndc(near_bl).distance(Vec3::new(-1.0, -1.0, 0.0)) < 1.0e-5);

        // Near-plane top-right corner -> (+1, +1, 0).
        let near_tr = Vec3::new(
            near * fov.angle_right.tan(),
            near * fov.angle_up.tan(),
            -near,
        );
        assert!(project_ndc(near_tr).distance(Vec3::new(1.0, 1.0, 0.0)) < 1.0e-5);

        // Far-plane bottom-left corner -> (-1, -1, 1).
        let far_bl = Vec3::new(far * fov.angle_left.tan(), far * fov.angle_down.tan(), -far);
        assert!(project_ndc(far_bl).distance(Vec3::new(-1.0, -1.0, 1.0)) < 1.0e-5);

        // Far-plane top-right corner -> (+1, +1, 1).
        let far_tr = Vec3::new(far * fov.angle_right.tan(), far * fov.angle_up.tan(), -far);
        assert!(project_ndc(far_tr).distance(Vec3::new(1.0, 1.0, 1.0)) < 1.0e-5);

        // Forward `-Z` axis projects to positive NDC.x because left side is wider than right side,
        // and +Y maps to +Y (no Vulkan Y-flip).
        let forward_ndc = project_ndc(Vec3::new(0.0, 0.0, -2.0));
        assert!(
            forward_ndc.x > 0.1,
            "wider left frustum shifts straight-ahead -Z right of NDC center, got {}",
            forward_ndc.x
        );
        let above_ndc = project_ndc(Vec3::new(0.0, 0.5, -2.0));
        assert!(above_ndc.y > forward_ndc.y, "+Y view must map to +Y NDC");
        assert!(forward_ndc.z > 0.0 && forward_ndc.z < 1.0);
    }

    #[test]
    fn camera_from_xr_view_preserves_full_6dof_roll_pitch_yaw_and_picking_rays() {
        let poses = [
            XrPose::new(
                Vec3::new(-0.032, 1.68, 2.4),
                Quat::from_euler(glam::EulerRot::YXZ, 0.42, -0.31, 0.55),
            ),
            // Straight-up +90° pitch + roll (would gimbal-lock a naive world-Y look_at!).
            XrPose::new(
                Vec3::new(1.2, 0.8, -0.5),
                Quat::from_rotation_z(0.7) * Quat::from_rotation_x(FRAC_PI_2),
            ),
            // Upside-down roll.
            XrPose::new(
                Vec3::new(0.0, 2.0, 0.0),
                Quat::from_euler(glam::EulerRot::YXZ, -1.1, 0.25, 2.9),
            ),
        ];
        let fov = XrFov::new(-FRAC_PI_3, FRAC_PI_6, 0.72, -0.84);

        for pose in poses {
            let cam = Camera::from_xr_view(pose, fov, 0.05, 120.0);
            assert!(
                cam.view_matrix().abs_diff_eq(pose.view_matrix(), 1.0e-5),
                "Camera::from_xr_view view_matrix must match exact 6-DoF XrPose::view_matrix"
            );

            // Round-trip projection & screen_ray under off-axis frustum and head roll.
            let world_pt = pose.position + pose.forward() * 4.0 + pose.right() * (-0.5);
            let [sx, sy] = cam
                .project_to_screen(world_pt, 1440.0, 1584.0)
                .expect("point inside asymmetric frustum");
            let ray = cam.screen_ray(sx, sy, 1440.0, 1584.0);
            let t = ray
                .intersect_sphere(world_pt, 0.01)
                .expect("ray hits projected point");
            assert!(ray.at(t).distance(world_pt) < 0.02);

            // Gribb-Hartmann frustum culling accepts inside point and rejects point behind head.
            let frustum = Frustum::from_camera(&cam);
            assert!(frustum.intersects_sphere(world_pt, 0.05));
            assert!(!frustum.intersects_sphere(pose.position - pose.forward() * 2.0, 0.1));
        }
    }

    #[test]
    fn stereo_views_separate_eyes_by_ipd_and_produce_positive_horizontal_parallax() {
        let head = XrPose::new(Vec3::new(0.0, 1.6, 0.0), Quat::IDENTITY);
        let views = XrStereoViews::from_head_pose_asymmetric(head, 0.064, 1.4, 1.0, 0.18)
            .with_clip_planes(0.05, 100.0);

        assert!((views.ipd_meters() - 0.064).abs() < 1.0e-6);
        assert!((views.left.pose.position.x - (-0.032)).abs() < 1.0e-6);
        assert!((views.right.pose.position.x - 0.032).abs() < 1.0e-6);
        // Outward temporal asymmetry: left eye sees farther left, right eye sees farther right.
        assert!(views.left.fov.angle_left.abs() > views.left.fov.angle_right.abs());
        assert!(views.right.fov.angle_right.abs() > views.right.fov.angle_left.abs());

        let left_cam = views.left_camera();
        let right_cam = views.right_camera();
        let target = Vec3::new(0.0, 1.6, -2.0);
        let [lx, _] = left_cam
            .project_to_screen(target, 1000.0, 1000.0)
            .expect("visible in left eye");
        let [rx, _] = right_cam
            .project_to_screen(target, 1000.0, 1000.0)
            .expect("visible in right eye");
        assert!(
            lx > rx,
            "an object in front of the nose projects further right in the left eye ({lx}) than the right eye ({rx})"
        );

        // Cyclopean center camera encloses peripheral points visible to either eye.
        let center_frustum = Frustum::from_camera(&views.center_camera());
        let far_left_edge = views.left.pose.position
            + Vec3::new(3.0 * (views.left.fov.angle_left * 0.95).tan(), 0.0, -3.0);
        let far_right_edge = views.right.pose.position
            + Vec3::new(3.0 * (views.right.fov.angle_right * 0.95).tan(), 0.0, -3.0);
        assert!(center_frustum.intersects_sphere(far_left_edge, 0.05));
        assert!(center_frustum.intersects_sphere(far_right_edge, 0.05));
    }

    #[test]
    fn controller_state_clamps_analog_axes_and_transforms_aim_ray() {
        let stage = XrPose::new(Vec3::new(2.0, 0.0, 3.0), Quat::from_rotation_y(FRAC_PI_2));
        let ctrl = XrControllerState::new(XrHand::Right)
            .with_aim_pose(Some(XrPose::from_position(Vec3::new(0.2, 1.1, -0.3))))
            .with_trigger(1.4)
            .with_squeeze(-0.3)
            .with_thumbstick(Vec2::new(2.5, -1.5))
            .with_buttons(XrButtons::PRIMARY | XrButtons::TRIGGER_CLICK)
            .transformed_by(stage);

        assert!((ctrl.trigger - 1.0).abs() < 1.0e-6);
        assert!(ctrl.squeeze.abs() < 1.0e-6);
        assert_eq!(ctrl.thumbstick, Vec2::new(1.0, -1.0));
        assert!(ctrl.buttons.contains(XrButtons::PRIMARY));
        assert!(!ctrl.buttons.contains(XrButtons::MENU));

        let ray = ctrl.aim_ray().expect("tracked aim ray");
        // Rotating -Z by +90° around +Y yields -X.
        assert!(ray.dir.distance(Vec3::NEG_X) < 1.0e-5);
    }
}
