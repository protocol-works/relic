//! CPU-side screen-space ellipse projection for [`super::SplatPass`].

use glam::{Mat3, Mat4, Vec2, Vec3};

use super::LOW_PASS;

/// Where one splat lands on screen: the CPU mirror of the vertex shader's projection.
///
/// Useful for picking, screen-space bounds, and for checking rendered output. Pixels have their
/// origin at the top-left with `+y` down.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SplatFootprint {
    /// Projected center in pixels.
    pub center: Vec2,
    /// One-standard-deviation half-axis along the ellipse's long direction, in pixels.
    pub major: Vec2,
    /// One-standard-deviation half-axis along the short direction, perpendicular to `major`.
    pub minor: Vec2,
}

impl SplatFootprint {
    /// Projects a splat with model-space `center` and `covariance` through `view_model` and
    /// `proj` onto a `viewport` (in pixels).
    ///
    /// Returns `None` when the center is outside the near/far range. The footprint includes the
    /// same sub-pixel blur the renderer adds. The renderer draws each splat out to three sigma.
    pub fn project(
        view_model: &Mat4,
        proj: &Mat4,
        viewport: Vec2,
        center: Vec3,
        covariance: Mat3,
    ) -> Option<Self> {
        let clip = *proj * (*view_model * center.extend(1.0));
        if clip.w.is_nan() || clip.w <= 0.0 || clip.z < 0.0 || clip.z > clip.w {
            return None;
        }
        let ndc = clip.truncate().truncate() / clip.w;
        // Linearize far off-axis splats at the edge of a slightly enlarged frustum.
        let at = ndc.clamp(Vec2::splat(-1.3), Vec2::splat(1.3));
        let half_viewport = viewport * 0.5;
        let row_w = proj.row(3).truncate();
        let jx = (proj.row(0).truncate() - at.x * row_w) * (half_viewport.x / clip.w);
        let jy = (proj.row(1).truncate() - at.y * row_w) * (half_viewport.y / clip.w);

        let basis = Mat3::from_mat4(*view_model);
        let view_cov = basis * covariance * basis.transpose();
        let a = jx.dot(view_cov * jx) + LOW_PASS;
        let b = jx.dot(view_cov * jy);
        let c = jy.dot(view_cov * jy) + LOW_PASS;

        let mid = 0.5 * (a + c);
        let radius = Vec2::new(0.5 * (a - c), b).length();
        let lambda_major = mid + radius;
        let lambda_minor = (mid - radius).max(0.5 * LOW_PASS);
        let axis = Vec2::new(b, lambda_major - a)
            .try_normalize()
            .unwrap_or(if a >= c { Vec2::X } else { Vec2::Y });

        // The Jacobian is in pixels with +y up; flip to the +y down pixel frame.
        let flip = Vec2::new(1.0, -1.0);
        Some(Self {
            center: (ndc * flip * 0.5 + 0.5) * viewport,
            major: axis * flip * lambda_major.sqrt(),
            minor: axis.perp() * flip * lambda_minor.sqrt(),
        })
    }
}
