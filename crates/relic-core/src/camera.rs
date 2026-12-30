//! Perspective and orthographic cameras, 3D → 2D projection, and 2D → 3D picking rays.
//!
//! Conventions: right-handed, `+Y` up, clip-space depth in `0..=1` (wgpu / WebGPU),
//! screen coordinates in logical pixels with the origin at the top-left.

use std::ops::{Deref, DerefMut};

use glam::camera::rh::{proj::directx, view::look_at_mat4};
use glam::{Mat4, Vec2, Vec3, Vec4};

use crate::origin::WorldOrigin;
use crate::xr::{XrFov, XrPose};

/// Camera projection mode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Projection {
    /// Pinhole perspective with a vertical field of view in radians.
    Perspective {
        /// Vertical field of view in radians.
        fov_y_rad: f32,
        /// Viewport width / height.
        aspect: f32,
        /// Near clip distance (`> 0`).
        near: f32,
        /// Far clip distance.
        far: f32,
    },
    /// Off-axis asymmetric perspective projection parameterized by OpenXR-convention half-angles
    /// ([`XrFov`]).
    AsymmetricPerspective {
        /// Per-side tangent half-angles in radians.
        fov: XrFov,
        /// Near clip distance (`> 0`).
        near: f32,
        /// Far clip distance.
        far: f32,
    },
    /// Parallel projection sized by its half height in world units.
    Orthographic {
        /// Half of the visible world height.
        half_height: f32,
        /// Viewport width / height.
        aspect: f32,
        /// Near clip distance.
        near: f32,
        /// Far clip distance.
        far: f32,
    },
}

impl Projection {
    /// Near clip distance.
    #[inline]
    pub const fn near(&self) -> f32 {
        match *self {
            Self::Perspective { near, .. }
            | Self::AsymmetricPerspective { near, .. }
            | Self::Orthographic { near, .. } => near,
        }
    }

    /// Far clip distance.
    #[inline]
    pub const fn far(&self) -> f32 {
        match *self {
            Self::Perspective { far, .. }
            | Self::AsymmetricPerspective { far, .. }
            | Self::Orthographic { far, .. } => far,
        }
    }

    /// Effective horizontal-to-vertical aspect ratio (`width / height`).
    #[inline]
    pub fn aspect(&self) -> f32 {
        match *self {
            Self::Perspective { aspect, .. } | Self::Orthographic { aspect, .. } => aspect,
            Self::AsymmetricPerspective { fov, .. } => fov.aspect(),
        }
    }

    /// Vertical field of view in radians for perspective projections, or `None` for orthographic.
    #[inline]
    pub fn vertical_fov_rad(&self) -> Option<f32> {
        match *self {
            Self::Perspective { fov_y_rad, .. } => Some(fov_y_rad),
            Self::AsymmetricPerspective { fov, .. } => Some(fov.vertical_fov_rad()),
            Self::Orthographic { .. } => None,
        }
    }
}

/// A look-at camera with either perspective or orthographic projection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    /// Eye position in world space.
    pub eye: Vec3,
    /// Point the camera looks at.
    pub target: Vec3,
    /// World up hint (usually [`Vec3::Y`]).
    pub up: Vec3,
    /// Projection parameters.
    pub projection: Projection,
    /// Optional world-space clip plane `(normal, d)` that replaces the near plane: only points
    /// with `normal · p + d >= 0` are drawn (see [`Self::with_clip_plane`]).
    pub clip_plane: Option<Vec4>,
    /// Sub-pixel offset added to the projected position, in normalized device coordinates
    /// (`2 / width` across is one pixel). Temporal anti-aliasing sets it for one frame at a time;
    /// it is `Vec2::ZERO` otherwise (see [`Self::with_jitter`]).
    pub jitter: Vec2,
    /// Optional double-precision (`f64`) floating-origin coordinate anchor (default
    /// [`WorldOrigin::ZERO`], zero cost when zero; see [`Self::with_world_origin`] and
    /// [`Self::look_at_f64`]).
    pub world_origin: WorldOrigin,
}

impl Camera {
    /// Creates a perspective camera.
    pub fn perspective(
        eye: Vec3,
        target: Vec3,
        up: Vec3,
        fov_y_rad: f32,
        aspect: f32,
        near: f32,
        far: f32,
    ) -> Self {
        Self {
            eye,
            target,
            up,
            projection: Projection::Perspective {
                fov_y_rad,
                aspect: aspect.max(1e-4),
                near,
                far,
            },
            clip_plane: None,
            jitter: Vec2::ZERO,
            world_origin: WorldOrigin::ZERO,
        }
    }

    /// Creates an off-axis asymmetric perspective camera from explicit [`XrFov`] half-angles.
    pub fn asymmetric_perspective(
        eye: Vec3,
        target: Vec3,
        up: Vec3,
        fov: XrFov,
        near: f32,
        far: f32,
    ) -> Self {
        Self {
            eye,
            target,
            up,
            projection: Projection::AsymmetricPerspective {
                fov: fov.sanitized(),
                near,
                far,
            },
            clip_plane: None,
            jitter: Vec2::ZERO,
            world_origin: WorldOrigin::ZERO,
        }
    }

    /// Creates an off-axis asymmetric perspective camera directly from a 6-DoF [`XrPose`] and
    /// OpenXR [`XrFov`] half-angles.
    ///
    /// Preserves full 6-DoF head roll, pitch, and yaw without gimbal lock (`up` rotates with
    /// `pose.orientation * +Y`, `target = pose.position + pose.orientation * -Z`).
    pub fn from_xr_view(pose: XrPose, fov: XrFov, near: f32, far: f32) -> Self {
        let eye = if pose.position.is_finite() {
            pose.position
        } else {
            Vec3::ZERO
        };
        Self::asymmetric_perspective(eye, eye + pose.forward(), pose.up(), fov, near, far)
    }

    /// Creates an orthographic camera whose view spans `2 * half_height` world units vertically.
    pub fn orthographic(
        eye: Vec3,
        target: Vec3,
        up: Vec3,
        half_height: f32,
        aspect: f32,
        near: f32,
        far: f32,
    ) -> Self {
        Self {
            eye,
            target,
            up,
            projection: Projection::Orthographic {
                half_height: half_height.max(1e-4),
                aspect: aspect.max(1e-4),
                near,
                far,
            },
            clip_plane: None,
            jitter: Vec2::ZERO,
            world_origin: WorldOrigin::ZERO,
        }
    }

    /// Positions the camera at `eye` looking towards `target` (keeping `self.up`).
    #[must_use]
    pub fn look_at(mut self, eye: Vec3, target: Vec3) -> Self {
        self.eye = eye;
        self.target = target;
        self
    }

    /// Positions the camera at `eye` looking towards `target` with an explicit `up` vector.
    #[must_use]
    pub fn look_at_with_up(mut self, eye: Vec3, target: Vec3, up: Vec3) -> Self {
        self.eye = eye;
        self.target = target;
        self.up = up;
        self
    }

    /// Returns a copy with the projection's aspect ratio replaced.
    #[must_use]
    pub fn with_aspect(mut self, new_aspect: f32) -> Self {
        let a = new_aspect.max(1e-4);
        match &mut self.projection {
            Projection::Perspective { aspect, .. } | Projection::Orthographic { aspect, .. } => {
                *aspect = a;
            }
            Projection::AsymmetricPerspective { fov, .. } => {
                *fov = fov.with_aspect(a);
            }
        }
        self
    }

    /// Clips everything behind the world-space plane `(normal, d)`, keeping points with
    /// `normal · p + d >= 0`, by skewing the projection so its near plane lies on that plane
    /// (oblique near-plane clipping). Planar mirrors use it to hide what is behind the mirror.
    ///
    /// The plane takes effect only while the eye is behind it; otherwise, and for `None`, the
    /// projection is the ordinary one. Depth is no longer linear in view distance while clipped.
    #[must_use]
    pub fn with_clip_plane(mut self, plane: Option<Vec4>) -> Self {
        self.clip_plane = plane;
        self
    }

    /// Shifts the projected image by `ndc` normalized device coordinates (`+X` right, `+Y` up),
    /// so that every pixel samples the scene at a sub-pixel offset. [`Self::proj_matrix`] and
    /// [`Self::view_proj`] include the shift; the `unclipped_*` matrices, which culling and shadow
    /// fitting use, do not. `Vec2::ZERO` removes it.
    #[must_use]
    pub fn with_jitter(mut self, ndc: Vec2) -> Self {
        self.jitter = ndc;
        self
    }

    /// Unit forward vector (`target - eye`).
    pub fn forward(&self) -> Vec3 {
        (self.target - self.eye).normalize_or(Vec3::NEG_Z)
    }

    /// World → view matrix.
    pub fn view_matrix(&self) -> Mat4 {
        look_at_mat4(self.eye, self.target, self.up)
    }

    /// View → clip matrix (depth `0..=1`), with its near plane moved onto
    /// [`Self::clip_plane`] when one is set.
    pub fn proj_matrix(&self) -> Mat4 {
        let proj = self.unclipped_proj_matrix();
        let proj = match self.clip_plane {
            Some(plane) => oblique_projection(proj, self.view_matrix(), plane),
            None => proj,
        };
        if self.jitter == Vec2::ZERO {
            proj
        } else {
            jitter_matrix(self.jitter) * proj
        }
    }

    /// World → clip matrix ignoring [`Self::clip_plane`]. A clip plane skews clip depth, so
    /// anything that unprojects the near and far planes or slices the frustum by depth uses this.
    pub fn unclipped_view_proj(&self) -> Mat4 {
        self.unclipped_proj_matrix() * self.view_matrix()
    }

    /// View → clip matrix (depth `0..=1`) ignoring [`Self::clip_plane`]: the full view frustum,
    /// which is what culling tests against.
    pub fn unclipped_proj_matrix(&self) -> Mat4 {
        match self.projection {
            Projection::Perspective {
                fov_y_rad,
                aspect,
                near,
                far,
            } => directx::perspective(fov_y_rad, aspect, near, far),
            Projection::AsymmetricPerspective { fov, near, far } => {
                fov.projection_matrix(near, far)
            }
            Projection::Orthographic {
                half_height,
                aspect,
                near,
                far,
            } => {
                let half_w = half_height * aspect;
                directx::orthographic(-half_w, half_w, -half_height, half_height, near, far)
            }
        }
    }

    /// World → clip matrix.
    pub fn view_proj(&self) -> Mat4 {
        self.proj_matrix() * self.view_matrix()
    }

    /// Projects a world-space point to logical viewport pixels, or `None` when it is
    /// behind the camera or outside the depth range.
    pub fn project_to_screen(&self, world: Vec3, width: f32, height: f32) -> Option<[f32; 2]> {
        let clip = self.view_proj() * Vec4::new(world.x, world.y, world.z, 1.0);
        if clip.w.abs() < 1e-6 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        if !(0.0..=1.0).contains(&ndc.z) {
            return None;
        }
        Some([(ndc.x * 0.5 + 0.5) * width, (0.5 - ndc.y * 0.5) * height])
    }

    /// Casts a world-space picking ray through logical viewport pixel `(sx, sy)`.
    ///
    /// Works for both projections: perspective rays fan out from the eye, orthographic
    /// rays are parallel and start on the near plane.
    pub fn screen_ray(&self, sx: f32, sy: f32, width: f32, height: f32) -> Ray {
        let ndc_x = (sx / width.max(1.0)) * 2.0 - 1.0;
        let ndc_y = 1.0 - (sy / height.max(1.0)) * 2.0;
        self.ndc_ray(ndc_x, ndc_y)
    }

    /// Casts a world-space ray through normalized device coordinates (`-1..=1`, `+Y` up).
    pub fn ndc_ray(&self, ndc_x: f32, ndc_y: f32) -> Ray {
        let inv_vp = self.view_proj().inverse();
        let near_h = inv_vp * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let far_h = inv_vp * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        let near = near_h.truncate() / near_h.w;
        let far = far_h.truncate() / far_h.w;
        Ray::new(near, far - near)
    }
}

/// Clip-space translation by `ndc` scaled by `w`, which shifts projected points by exactly `ndc`
/// after the perspective divide and leaves depth unchanged.
fn jitter_matrix(ndc: Vec2) -> Mat4 {
    Mat4::from_translation(ndc.extend(0.0))
}

/// Skews `proj` so that its near plane coincides with the world-space plane `(normal, d)`
/// (Lengyel's oblique near-plane clipping for a `0..=1` depth range). Returns `proj` unchanged
/// when the eye is not strictly behind the plane or the result would be degenerate.
fn oblique_projection(proj: Mat4, view: Mat4, world_plane: Vec4) -> Mat4 {
    let plane = view.inverse().transpose() * world_plane;
    if !plane.is_finite() || plane.w >= 0.0 {
        return proj;
    }
    let inv_proj = proj.inverse();
    let clip_plane = inv_proj.transpose() * plane;
    // The frustum corner farthest along the plane normal: the far plane is kept through it.
    let corner = inv_proj * Vec4::new(clip_plane.x.signum(), clip_plane.y.signum(), 1.0, 1.0);
    let reach = plane.dot(corner);
    if !reach.is_finite() || reach.abs() < 1e-9 {
        return proj;
    }
    let row = plane * (proj.row(3).dot(corner) / reach);
    let mut out = proj;
    out.x_axis.z = row.x;
    out.y_axis.z = row.y;
    out.z_axis.z = row.z;
    out.w_axis.z = row.w;
    out
}

impl AsRef<Camera> for Camera {
    #[inline]
    fn as_ref(&self) -> &Camera {
        self
    }
}

/// Three.js-style perspective camera builder (`PerspectiveCamera::new(fov, aspect, near, far).look_at(eye, target)`).
///
/// Dereferences to [`Camera`], so it can be passed anywhere `&Camera` is expected.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerspectiveCamera(pub Camera);

impl PerspectiveCamera {
    /// Creates a perspective camera at `(0, 0, 5)` looking at the origin with `+Y` up.
    pub fn new(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Self {
        Self(Camera::perspective(
            Vec3::new(0.0, 0.0, 5.0),
            Vec3::ZERO,
            Vec3::Y,
            fov_y_rad,
            aspect,
            near,
            far,
        ))
    }

    /// Sets `eye` and `target`.
    #[must_use]
    pub fn look_at(mut self, eye: Vec3, target: Vec3) -> Self {
        self.0 = self.0.look_at(eye, target);
        self
    }

    /// Unwraps into the underlying [`Camera`].
    #[inline]
    pub fn into_camera(self) -> Camera {
        self.0
    }
}

impl Deref for PerspectiveCamera {
    type Target = Camera;
    #[inline]
    fn deref(&self) -> &Camera {
        &self.0
    }
}

impl DerefMut for PerspectiveCamera {
    #[inline]
    fn deref_mut(&mut self) -> &mut Camera {
        &mut self.0
    }
}

impl AsRef<Camera> for PerspectiveCamera {
    #[inline]
    fn as_ref(&self) -> &Camera {
        &self.0
    }
}

impl From<PerspectiveCamera> for Camera {
    #[inline]
    fn from(c: PerspectiveCamera) -> Self {
        c.0
    }
}

/// Three.js-style orthographic camera builder (`OrthographicCamera::new(half_h, aspect, near, far).look_at(eye, target)`).
///
/// Dereferences to [`Camera`], so it can be passed anywhere `&Camera` is expected.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrthographicCamera(pub Camera);

impl OrthographicCamera {
    /// Creates an orthographic camera at `(0, 0, 5)` looking at the origin with `+Y` up.
    pub fn new(half_height: f32, aspect: f32, near: f32, far: f32) -> Self {
        Self(Camera::orthographic(
            Vec3::new(0.0, 0.0, 5.0),
            Vec3::ZERO,
            Vec3::Y,
            half_height,
            aspect,
            near,
            far,
        ))
    }

    /// Sets `eye` and `target`.
    #[must_use]
    pub fn look_at(mut self, eye: Vec3, target: Vec3) -> Self {
        self.0 = self.0.look_at(eye, target);
        self
    }

    /// Unwraps into the underlying [`Camera`].
    #[inline]
    pub fn into_camera(self) -> Camera {
        self.0
    }
}

impl Deref for OrthographicCamera {
    type Target = Camera;
    #[inline]
    fn deref(&self) -> &Camera {
        &self.0
    }
}

impl DerefMut for OrthographicCamera {
    #[inline]
    fn deref_mut(&mut self) -> &mut Camera {
        &mut self.0
    }
}

impl AsRef<Camera> for OrthographicCamera {
    #[inline]
    fn as_ref(&self) -> &Camera {
        &self.0
    }
}

impl From<OrthographicCamera> for Camera {
    #[inline]
    fn from(c: OrthographicCamera) -> Self {
        c.0
    }
}

/// A half-line in world space. `dir` is always unit length (or zero for a degenerate ray).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    /// Ray origin.
    pub origin: Vec3,
    /// Unit direction.
    pub dir: Vec3,
}

impl Ray {
    /// Creates a ray, normalizing `dir`.
    pub fn new(origin: Vec3, dir: Vec3) -> Self {
        Self {
            origin,
            dir: dir.normalize_or_zero(),
        }
    }

    /// Point at distance `t` along the ray.
    #[inline]
    pub fn at(&self, t: f32) -> Vec3 {
        self.origin + self.dir * t
    }

    /// Nearest non-negative distance at which the ray meets a sphere.
    pub fn intersect_sphere(&self, center: Vec3, radius: f32) -> Option<f32> {
        let oc = self.origin - center;
        let b = oc.dot(self.dir);
        let c = oc.dot(oc) - radius * radius;
        let disc = b * b - c;
        if disc < 0.0 {
            return None;
        }
        let sqrt_d = disc.sqrt();
        let t0 = -b - sqrt_d;
        if t0 >= 0.0 {
            return Some(t0);
        }
        let t1 = -b + sqrt_d;
        (t1 >= 0.0).then_some(t1)
    }

    /// Distance along the ray to the plane `dot(normal, p) = offset`, if hit in front.
    pub fn intersect_plane(&self, normal: Vec3, offset: f32) -> Option<f32> {
        let denom = normal.dot(self.dir);
        if denom.abs() < 1e-7 {
            return None;
        }
        let t = (offset - normal.dot(self.origin)) / denom;
        (t >= 0.0).then_some(t)
    }

    /// Returns this ray expressed in the local space of `world` (the inverse transform is
    /// applied to origin and direction; `dir` is renormalized).
    pub fn to_local(&self, world: Mat4) -> Ray {
        let inv = world.inverse();
        Ray::new(
            inv.transform_point3(self.origin),
            inv.transform_vector3(self.dir),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projected_center_ray_hits_the_target() {
        let (w, h) = (800.0, 600.0);
        for cam in [
            PerspectiveCamera::new(0.9, w / h, 0.1, 100.0)
                .look_at(Vec3::new(3.0, 4.0, 5.0), Vec3::ZERO)
                .into_camera(),
            OrthographicCamera::new(4.0, w / h, 0.1, 100.0)
                .look_at(Vec3::new(3.0, 4.0, 5.0), Vec3::ZERO)
                .into_camera(),
        ] {
            let p = Vec3::new(0.4, 0.2, -0.3);
            let [sx, sy] = cam.project_to_screen(p, w, h).expect("in view");
            let ray = cam.screen_ray(sx, sy, w, h);
            let t = ray
                .intersect_sphere(p, 0.01)
                .expect("ray passes through point");
            assert!(ray.at(t).distance(p) < 0.02);
        }
    }

    #[test]
    fn points_behind_the_camera_do_not_project() {
        let cam = PerspectiveCamera::new(1.0, 1.0, 0.1, 10.0).look_at(Vec3::ZERO, Vec3::NEG_Z);
        assert!(
            cam.project_to_screen(Vec3::new(0.0, 0.0, 2.0), 100.0, 100.0)
                .is_none()
        );
    }

    #[test]
    fn right_handed_wgpu_clip_depth_maps_near_to_zero_far_to_one_and_y_up() {
        let (near, far) = (0.25, 25.0);
        for cam in [
            PerspectiveCamera::new(1.0, 16.0 / 9.0, near, far)
                .look_at(Vec3::ZERO, Vec3::NEG_Z)
                .into_camera(),
            OrthographicCamera::new(2.0, 16.0 / 9.0, near, far)
                .look_at(Vec3::ZERO, Vec3::NEG_Z)
                .into_camera(),
        ] {
            let sample_view = cam
                .view_matrix()
                .transform_point3(Vec3::new(1.0, 2.0, -3.0));
            assert!(sample_view.distance(Vec3::new(1.0, 2.0, -3.0)) < 1e-6);

            let near_clip = cam.view_proj() * Vec4::new(0.0, 0.0, -near, 1.0);
            let near_ndc = near_clip.truncate() / near_clip.w;
            assert!(
                near_ndc.z.abs() < 1e-6,
                "near plane must map to NDC z = 0, got {}",
                near_ndc.z
            );

            let far_clip = cam.view_proj() * Vec4::new(0.0, 0.0, -far, 1.0);
            let far_ndc = far_clip.truncate() / far_clip.w;
            assert!(
                (far_ndc.z - 1.0).abs() < 1e-6,
                "far plane must map to NDC z = 1, got {}",
                far_ndc.z
            );

            let up_clip = cam.view_proj() * Vec4::new(0.0, 0.2, -1.0, 1.0);
            let up_ndc = up_clip.truncate() / up_clip.w;
            assert!(
                up_ndc.y > 0.0,
                "+Y world must map to +Y NDC (no Vulkan Y-flip)"
            );
            assert!(up_ndc.z > 0.0 && up_ndc.z < 1.0);
        }
    }

    #[test]
    fn jitter_shifts_projected_points_by_the_same_ndc_offset_at_every_depth() {
        let jitter = Vec2::new(0.25 * 2.0 / 640.0, -0.125 * 2.0 / 360.0);
        for cam in [
            Camera::perspective(
                Vec3::new(1.0, 2.0, 6.0),
                Vec3::ZERO,
                Vec3::Y,
                0.9,
                16.0 / 9.0,
                0.1,
                50.0,
            ),
            Camera::orthographic(
                Vec3::new(0.0, 3.0, 8.0),
                Vec3::ZERO,
                Vec3::Y,
                4.0,
                1.5,
                0.1,
                40.0,
            ),
        ] {
            let jittered = cam.with_jitter(jitter);
            for p in [
                Vec3::new(0.3, -0.2, 0.1),
                Vec3::new(-2.0, 1.0, -9.0),
                Vec3::new(4.0, 0.5, -20.0),
            ] {
                let a = cam.view_proj().project_point3(p);
                let b = jittered.view_proj().project_point3(p);
                assert!((b.truncate() - a.truncate() - jitter).length() < 1e-6);
                assert!((b.z - a.z).abs() < 1e-7, "jitter must not change depth");
            }
            // Culling and shadow fitting stay on the unjittered frustum.
            assert_eq!(jittered.unclipped_view_proj(), cam.unclipped_view_proj());
            assert_eq!(jittered.with_jitter(Vec2::ZERO), cam);
        }
    }
}
