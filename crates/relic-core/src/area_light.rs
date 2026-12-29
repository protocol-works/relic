//! Area lights ([`RectAreaLight`], [`DiscAreaLight`], and [`TubeAreaLight`]) shaded with Linearly
//! Transformed Cosines (LTC) for studio softboxes, light panels, circular ceiling fixtures, and
//! neon or fluorescent tubes.

use std::f32::consts::{PI, TAU};

use glam::{Mat3, Quat, Vec3};

use crate::color::{hex_rgb, srgb_to_linear};

/// Smallest accepted edge length or radius of an area light in world units.
const MIN_EDGE: f32 = 1e-3;

#[inline]
fn clean_non_negative(value: f32) -> f32 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    }
}

#[inline]
fn clean_extent(value: f32) -> f32 {
    if value.is_finite() {
        value.max(MIN_EDGE)
    } else {
        MIN_EDGE
    }
}

#[inline]
fn forward_basis(forward: Vec3) -> (Vec3, Vec3, Vec3) {
    let fwd = forward.try_normalize().unwrap_or(Vec3::NEG_Z);
    let up_hint = if fwd.y.abs() < 0.999 {
        Vec3::Y
    } else {
        Vec3::Z
    };
    let right = fwd.cross(up_hint).normalize_or(Vec3::X);
    let up = right.cross(fwd);
    (right, up, fwd)
}

/// One-sided rectangular emitter that lights surfaces with soft, shape-correct highlights.
///
/// The rectangle is centred on [`Self::position`], spans [`Self::width`] along its local `+X` and
/// [`Self::height`] along its local `+Y`, and shines along its local `-Z` axis (the same
/// convention as `THREE.RectAreaLight`). Nothing is emitted from the back face.
///
/// [`Self::intensity`] is the emitted radiance, so making the panel larger makes the scene
/// brighter, exactly as a real softbox does. A surface that sees nothing but the panel receives
/// `color × intensity`.
///
/// Area lights do not cast shadows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RectAreaLight {
    /// World-space centre of the rectangle.
    pub position: Vec3,
    /// World-space orientation; the panel shines along `rotation * -Z`.
    pub rotation: Quat,
    /// Edge length along the local `+X` axis in world units (`> 0.0`).
    pub width: f32,
    /// Edge length along the local `+Y` axis in world units (`> 0.0`).
    pub height: f32,
    /// **Linear** RGB tint.
    pub color: [f32; 3],
    /// Emitted radiance multiplier (`>= 0.0`).
    pub intensity: f32,
}

impl Default for RectAreaLight {
    fn default() -> Self {
        Self::from_linear(Vec3::ZERO, [1.0; 3], 1.0, 1.0, 1.0)
    }
}

impl RectAreaLight {
    /// Creates a panel at `position` facing `-Z` from an sRGB `0xRRGGBB` color, `intensity`,
    /// `width`, and `height`.
    pub fn new(position: Vec3, hex_srgb: u32, intensity: f32, width: f32, height: f32) -> Self {
        Self::from_linear(
            position,
            srgb_to_linear(hex_rgb(hex_srgb)),
            intensity,
            width,
            height,
        )
    }

    /// Alias for [`Self::new`] constructing a panel from an sRGB `0xRRGGBB` hex literal.
    #[inline]
    pub fn from_hex(
        position: Vec3,
        hex_srgb: u32,
        intensity: f32,
        width: f32,
        height: f32,
    ) -> Self {
        Self::new(position, hex_srgb, intensity, width, height)
    }

    /// Creates a panel at `position` facing `-Z` from an already-linear RGB triple.
    pub fn from_linear(
        position: Vec3,
        color: [f32; 3],
        intensity: f32,
        width: f32,
        height: f32,
    ) -> Self {
        Self {
            position,
            rotation: Quat::IDENTITY,
            width: width.max(MIN_EDGE),
            height: height.max(MIN_EDGE),
            color,
            intensity: intensity.max(0.0),
        }
    }

    /// Creates a panel at `position` aimed at `target`, keeping its `+Y` edge as upright as the
    /// aim allows.
    pub fn look_at(
        position: Vec3,
        target: Vec3,
        hex_srgb: u32,
        intensity: f32,
        width: f32,
        height: f32,
    ) -> Self {
        Self::new(position, hex_srgb, intensity, width, height).aimed_at(target)
    }

    /// Re-aims the panel from its current [`Self::position`] at `target` (unchanged when `target`
    /// coincides with the position).
    #[must_use]
    pub fn aimed_at(mut self, target: Vec3) -> Self {
        let Some(forward) = (target - self.position).try_normalize() else {
            return self;
        };
        let (right, up, fwd) = forward_basis(forward);
        self.rotation = Quat::from_mat3(&Mat3::from_cols(right, up, -fwd)).normalize();
        self
    }

    /// Replaces the world-space centre.
    #[inline]
    #[must_use]
    pub const fn with_position(mut self, position: Vec3) -> Self {
        self.position = position;
        self
    }

    /// Replaces the world-space orientation (normalized; identity when degenerate).
    #[must_use]
    pub fn with_rotation(mut self, rotation: Quat) -> Self {
        self.rotation = if rotation.length_squared() > 1e-12 {
            rotation.normalize()
        } else {
            Quat::IDENTITY
        };
        self
    }

    /// Replaces the edge lengths (`> 0.0`).
    #[must_use]
    pub fn with_size(mut self, width: f32, height: f32) -> Self {
        self.width = width.max(MIN_EDGE);
        self.height = height.max(MIN_EDGE);
        self
    }

    /// Replaces the emitted radiance multiplier (`>= 0.0`).
    #[must_use]
    pub fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity.max(0.0);
        self
    }

    /// Tints the panel from an sRGB `0xRRGGBB` hex color.
    #[must_use]
    pub fn with_color_hex(mut self, hex_srgb: u32) -> Self {
        self.color = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Tints the panel from an already-linear RGB triple.
    #[inline]
    #[must_use]
    pub const fn with_color_linear(mut self, color: [f32; 3]) -> Self {
        self.color = color;
        self
    }

    /// Unit direction the panel shines along (`rotation * -Z`).
    #[inline]
    pub fn direction(&self) -> Vec3 {
        self.rotation * Vec3::NEG_Z
    }

    /// World-space half-edge vectors `(half_width, half_height)` along the local `+X` and `+Y`
    /// axes.
    #[inline]
    pub fn half_axes(&self) -> (Vec3, Vec3) {
        (
            self.rotation * Vec3::X * (self.width * 0.5),
            self.rotation * Vec3::Y * (self.height * 0.5),
        )
    }

    /// World-space corners `[+x +y, -x +y, -x -y, +x -y]` in panel space: counter-clockwise
    /// around the panel's `+Z` axis, so clockwise as seen from the lit side.
    pub fn corners(&self) -> [Vec3; 4] {
        let (hx, hy) = self.half_axes();
        [
            self.position + hx + hy,
            self.position - hx + hy,
            self.position - hx - hy,
            self.position + hx - hy,
        ]
    }

    /// Emitting area in square world units.
    #[inline]
    pub fn area(&self) -> f32 {
        self.width * self.height
    }
}

/// Circular disc area emitter (one-sided by default, optionally two-sided) that lights surfaces
/// with exact elliptical Linearly Transformed Cosine (LTC) integration.
///
/// The disc is centred on [`Self::position`], spans [`Self::radius`] in the plane perpendicular to
/// [`Self::normal`], and emits along [`Self::normal`] (or from both faces when
/// [`Self::two_sided`] is `true`).
///
/// [`Self::intensity`] is the emitted radiance, matching [`RectAreaLight`]: doubling the radius
/// quadruples the emitting area and brightens the scene accordingly, while a surface seeing nothing
/// but the disc receives `color × intensity`.
///
/// Area lights do not cast shadows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiscAreaLight {
    /// World-space centre of the disc.
    pub position: Vec3,
    /// Unit world-space normal along which the primary face of the disc shines.
    pub normal: Vec3,
    /// Disc radius in world units (`> 0.0`).
    pub radius: f32,
    /// **Linear** RGB tint.
    pub color: [f32; 3],
    /// Emitted radiance multiplier (`>= 0.0`).
    pub intensity: f32,
    /// When `true`, both faces of the disc emit radiance (`false` by default).
    pub two_sided: bool,
}

impl Default for DiscAreaLight {
    fn default() -> Self {
        Self::from_linear(Vec3::ZERO, Vec3::NEG_Z, [1.0; 3], 1.0, 0.5)
    }
}

impl DiscAreaLight {
    /// Creates a one-sided disc at `position` shining along `normal` from an sRGB `0xRRGGBB`
    /// color, `intensity`, and `radius`.
    pub fn new(position: Vec3, normal: Vec3, hex_srgb: u32, intensity: f32, radius: f32) -> Self {
        Self::from_hex(position, normal, hex_srgb, intensity, radius)
    }

    /// Creates a one-sided disc at `position` shining along `normal` from an sRGB `0xRRGGBB` hex
    /// literal.
    pub fn from_hex(
        position: Vec3,
        normal: Vec3,
        hex_srgb: u32,
        intensity: f32,
        radius: f32,
    ) -> Self {
        Self::from_linear(
            position,
            normal,
            srgb_to_linear(hex_rgb(hex_srgb)),
            intensity,
            radius,
        )
    }

    /// Creates a one-sided disc at `position` shining along `normal` from an already-linear RGB
    /// triple.
    pub fn from_linear(
        position: Vec3,
        normal: Vec3,
        color: [f32; 3],
        intensity: f32,
        radius: f32,
    ) -> Self {
        Self {
            position,
            normal: normal.try_normalize().unwrap_or(Vec3::NEG_Z),
            radius: clean_extent(radius),
            color,
            intensity: clean_non_negative(intensity),
            two_sided: false,
        }
    }

    /// Creates a one-sided disc at `position` aimed at `target` from an sRGB `0xRRGGBB` color,
    /// `intensity`, and `radius`.
    pub fn look_at(
        position: Vec3,
        target: Vec3,
        hex_srgb: u32,
        intensity: f32,
        radius: f32,
    ) -> Self {
        let normal = (target - position).try_normalize().unwrap_or(Vec3::NEG_Z);
        Self::from_hex(position, normal, hex_srgb, intensity, radius)
    }

    /// Re-aims the disc from its current [`Self::position`] at `target` (unchanged when `target`
    /// coincides with the position).
    #[must_use]
    pub fn aimed_at(mut self, target: Vec3) -> Self {
        if let Some(normal) = (target - self.position).try_normalize() {
            self.normal = normal;
        }
        self
    }

    /// Replaces the world-space centre.
    #[inline]
    #[must_use]
    pub const fn with_position(mut self, position: Vec3) -> Self {
        self.position = position;
        self
    }

    /// Alias for [`Self::with_position`].
    #[inline]
    #[must_use]
    pub const fn with_center(self, center: Vec3) -> Self {
        self.with_position(center)
    }

    /// Replaces the emitting normal (normalized; falls back to [`Vec3::NEG_Z`] when degenerate).
    #[must_use]
    pub fn with_normal(mut self, normal: Vec3) -> Self {
        self.normal = normal.try_normalize().unwrap_or(Vec3::NEG_Z);
        self
    }

    /// Replaces the disc radius (`> 0.0`).
    #[must_use]
    pub fn with_radius(mut self, radius: f32) -> Self {
        self.radius = clean_extent(radius);
        self
    }

    /// Replaces the emitted radiance multiplier (`>= 0.0`).
    #[must_use]
    pub fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = clean_non_negative(intensity);
        self
    }

    /// Tints the disc from an sRGB `0xRRGGBB` hex color.
    #[must_use]
    pub fn with_color_hex(mut self, hex_srgb: u32) -> Self {
        self.color = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Tints the disc from an already-linear RGB triple.
    #[inline]
    #[must_use]
    pub const fn with_color_linear(mut self, color: [f32; 3]) -> Self {
        self.color = color;
        self
    }

    /// Configures whether both faces of the disc emit light (`false` by default).
    #[inline]
    #[must_use]
    pub const fn with_two_sided(mut self, two_sided: bool) -> Self {
        self.two_sided = two_sided;
        self
    }

    /// World-space centre of the disc.
    #[inline]
    pub const fn center(&self) -> Vec3 {
        self.position
    }

    /// Unit direction the primary face of the disc shines along.
    #[inline]
    pub fn direction(&self) -> Vec3 {
        self.normal.try_normalize().unwrap_or(Vec3::NEG_Z)
    }

    /// World-space orientation quaternion whose local `-Z` axis aligns with [`Self::direction`].
    pub fn rotation(&self) -> Quat {
        let (right, up, fwd) = forward_basis(self.direction());
        Quat::from_mat3(&Mat3::from_cols(right, up, -fwd)).normalize()
    }

    /// Two orthogonal radius vectors `(half_x, half_y)` of length [`Self::radius`] in the disc
    /// plane such that `half_y.cross(half_x)` points along [`Self::direction`].
    #[inline]
    pub fn half_axes(&self) -> (Vec3, Vec3) {
        let (right, up, _) = forward_basis(self.direction());
        let r = clean_extent(self.radius);
        (right * r, up * r)
    }

    /// Total emitting surface area in square world units (`π r²`, or `2π r²` when
    /// [`Self::two_sided`] is `true`).
    #[inline]
    pub fn area(&self) -> f32 {
        let r = self.radius.max(0.0);
        let one_side = PI * r * r;
        if self.two_sided {
            2.0 * one_side
        } else {
            one_side
        }
    }
}

/// Omnidirectional capsule / tube area emitter (a glowing cylinder capped by hemispheres at both
/// ends) shaded with Linearly Transformed Cosines (LTC).
///
/// The tube is centred on [`Self::position`], extends [`Self::length`] along [`Self::axis`]
/// (from [`Self::start`] to [`Self::end`]) with physical cross-section [`Self::radius`], and
/// emits uniform radiance `color × intensity` in all `360°` directions around its spine. When
/// `length == 0.0`, it reduces seamlessly to a spherical area light of [`Self::radius`].
///
/// Area lights do not cast shadows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TubeAreaLight {
    /// World-space centre of the tube spine segment.
    pub position: Vec3,
    /// Unit world-space axis along the tube spine segment.
    pub axis: Vec3,
    /// End-to-end spine segment length in world units (`>= 0.0`; `0.0` is a sphere of
    /// [`Self::radius`]).
    pub length: f32,
    /// Capsule / tube radius in world units (`> 0.0`).
    pub radius: f32,
    /// **Linear** RGB tint.
    pub color: [f32; 3],
    /// Emitted radiance multiplier (`>= 0.0`).
    pub intensity: f32,
}

impl Default for TubeAreaLight {
    fn default() -> Self {
        Self::from_linear(Vec3::ZERO, Vec3::X, [1.0; 3], 1.0, 1.0, 0.05)
    }
}

impl TubeAreaLight {
    /// Creates a tube light centred on `position` along `axis` from an sRGB `0xRRGGBB` color,
    /// `intensity`, spine `length`, and `radius`.
    pub fn new(
        position: Vec3,
        axis: Vec3,
        hex_srgb: u32,
        intensity: f32,
        length: f32,
        radius: f32,
    ) -> Self {
        Self::from_hex(position, axis, hex_srgb, intensity, length, radius)
    }

    /// Creates a tube light centred on `position` along `axis` from an sRGB `0xRRGGBB` hex
    /// literal.
    pub fn from_hex(
        position: Vec3,
        axis: Vec3,
        hex_srgb: u32,
        intensity: f32,
        length: f32,
        radius: f32,
    ) -> Self {
        Self::from_linear(
            position,
            axis,
            srgb_to_linear(hex_rgb(hex_srgb)),
            intensity,
            length,
            radius,
        )
    }

    /// Creates a tube light centred on `position` along `axis` from an already-linear RGB triple.
    pub fn from_linear(
        position: Vec3,
        axis: Vec3,
        color: [f32; 3],
        intensity: f32,
        length: f32,
        radius: f32,
    ) -> Self {
        Self {
            position,
            axis: axis.try_normalize().unwrap_or(Vec3::X),
            length: clean_non_negative(length),
            radius: clean_extent(radius),
            color,
            intensity: clean_non_negative(intensity),
        }
    }

    /// Creates a tube light spanning world-space spine endpoints `start` and `end` with sRGB
    /// `0xRRGGBB` color, `intensity`, and `radius`.
    pub fn from_endpoints(
        start: Vec3,
        end: Vec3,
        hex_srgb: u32,
        intensity: f32,
        radius: f32,
    ) -> Self {
        Self::from_endpoints_linear(
            start,
            end,
            srgb_to_linear(hex_rgb(hex_srgb)),
            intensity,
            radius,
        )
    }

    /// Creates a tube light spanning world-space spine endpoints `start` and `end` from an
    /// already-linear RGB triple.
    pub fn from_endpoints_linear(
        start: Vec3,
        end: Vec3,
        color: [f32; 3],
        intensity: f32,
        radius: f32,
    ) -> Self {
        let delta = end - start;
        let len = delta.length();
        let (axis, length) = if len.is_finite() && len > 1e-6 {
            (delta / len, len)
        } else {
            (Vec3::X, 0.0)
        };
        Self::from_linear((start + end) * 0.5, axis, color, intensity, length, radius)
    }

    /// Replaces the world-space centre of the tube spine.
    #[inline]
    #[must_use]
    pub const fn with_position(mut self, position: Vec3) -> Self {
        self.position = position;
        self
    }

    /// Alias for [`Self::with_position`].
    #[inline]
    #[must_use]
    pub const fn with_center(self, center: Vec3) -> Self {
        self.with_position(center)
    }

    /// Replaces the tube spine axis (normalized; falls back to [`Vec3::X`] when degenerate).
    #[must_use]
    pub fn with_axis(mut self, axis: Vec3) -> Self {
        self.axis = axis.try_normalize().unwrap_or(Vec3::X);
        self
    }

    /// Replaces the centre, axis, and length from world-space endpoints `start` and `end`
    /// (preserving the previous axis if `start` and `end` coincide).
    #[must_use]
    pub fn with_endpoints(mut self, start: Vec3, end: Vec3) -> Self {
        let delta = end - start;
        let len = delta.length();
        self.position = (start + end) * 0.5;
        if len.is_finite() && len > 1e-6 {
            self.axis = delta / len;
            self.length = len;
        } else {
            self.length = 0.0;
        }
        self
    }

    /// Replaces the spine segment length (`>= 0.0`).
    #[must_use]
    pub fn with_length(mut self, length: f32) -> Self {
        self.length = clean_non_negative(length);
        self
    }

    /// Replaces the tube / capsule radius (`> 0.0`).
    #[must_use]
    pub fn with_radius(mut self, radius: f32) -> Self {
        self.radius = clean_extent(radius);
        self
    }

    /// Replaces the emitted radiance multiplier (`>= 0.0`).
    #[must_use]
    pub fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = clean_non_negative(intensity);
        self
    }

    /// Tints the tube from an sRGB `0xRRGGBB` hex color.
    #[must_use]
    pub fn with_color_hex(mut self, hex_srgb: u32) -> Self {
        self.color = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Tints the tube from an already-linear RGB triple.
    #[inline]
    #[must_use]
    pub const fn with_color_linear(mut self, color: [f32; 3]) -> Self {
        self.color = color;
        self
    }

    /// World-space centre of the tube spine.
    #[inline]
    pub const fn center(&self) -> Vec3 {
        self.position
    }

    /// Unit world-space axis along the tube spine.
    #[inline]
    pub fn unit_axis(&self) -> Vec3 {
        self.axis.try_normalize().unwrap_or(Vec3::X)
    }

    /// Half-segment vector `unit_axis * (length * 0.5)` from [`Self::position`] to [`Self::end`].
    #[inline]
    pub fn half_vector(&self) -> Vec3 {
        self.unit_axis() * (clean_non_negative(self.length) * 0.5)
    }

    /// World-space start endpoint of the tube spine (`position - half_vector()`).
    #[inline]
    pub fn start(&self) -> Vec3 {
        self.position - self.half_vector()
    }

    /// World-space end endpoint of the tube spine (`position + half_vector()`).
    #[inline]
    pub fn end(&self) -> Vec3 {
        self.position + self.half_vector()
    }

    /// World-space `(start, end)` spine endpoints.
    #[inline]
    pub fn endpoints(&self) -> (Vec3, Vec3) {
        let half = self.half_vector();
        (self.position - half, self.position + half)
    }

    /// Unit rotation quaternion mapping local `+Y` (the axis of [`crate::CapsuleGeometry`] and
    /// [`crate::CylinderGeometry`]) onto [`Self::unit_axis`].
    pub fn rotation(&self) -> Quat {
        let axis = self.unit_axis();
        if axis.y < -0.999_9 {
            Quat::from_rotation_x(PI)
        } else {
            Quat::from_rotation_arc(Vec3::Y, axis).normalize()
        }
    }

    /// Capsule surface area in square world units (`2π r L + 4π r²`).
    #[inline]
    pub fn area(&self) -> f32 {
        let r = self.radius.max(0.0);
        let l = clean_non_negative(self.length);
        TAU * r * (l + 2.0 * r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_panel_faces_negative_z_and_clamps_its_parameters() {
        let light = RectAreaLight::new(Vec3::ZERO, 0xffffff, -2.0, 0.0, -4.0);
        assert!((light.direction() - Vec3::NEG_Z).length() < 1e-6);
        assert_eq!(light.intensity, 0.0);
        assert!(light.width > 0.0 && light.height > 0.0);

        let sized = light.with_size(2.0, 3.0).with_intensity(4.0);
        assert_eq!(sized.area(), 6.0);
        assert_eq!(sized.intensity, 4.0);
        assert_eq!(
            RectAreaLight::from_hex(Vec3::ONE, 0xff8040, 2.0, 1.5, 2.5),
            RectAreaLight::new(Vec3::ONE, 0xff8040, 2.0, 1.5, 2.5)
        );
    }

    #[test]
    fn look_at_aims_the_emitting_face_at_the_target_and_stays_upright() {
        let light = RectAreaLight::look_at(
            Vec3::new(3.0, 4.0, 5.0),
            Vec3::new(0.0, 1.0, 0.0),
            0xffe0c0,
            5.0,
            2.0,
            1.0,
        );
        let expected = (Vec3::new(0.0, 1.0, 0.0) - light.position).normalize();
        assert!((light.direction() - expected).length() < 1e-5);
        let (half_width, half_height) = light.half_axes();
        assert!(half_width.y.abs() < 1e-5, "the width edge stays level");
        assert!(half_height.y > 0.0, "the height edge points up");
        assert!((half_width.length() - 1.0).abs() < 1e-5);
        assert!((half_height.length() - 0.5).abs() < 1e-5);
    }

    #[test]
    fn straight_down_and_degenerate_aims_stay_finite() {
        let down = RectAreaLight::look_at(Vec3::Y * 4.0, Vec3::ZERO, 0xffffff, 1.0, 1.0, 1.0);
        assert!((down.direction() - Vec3::NEG_Y).length() < 1e-5);
        assert!(down.rotation.is_finite());

        let unmoved = down.aimed_at(down.position);
        assert_eq!(unmoved.rotation, down.rotation);
        assert_eq!(
            down.with_rotation(Quat::from_xyzw(0.0, 0.0, 0.0, 0.0))
                .rotation,
            Quat::IDENTITY
        );
    }

    #[test]
    fn corners_wind_counter_clockwise_around_the_axis_opposing_the_beam() {
        let light = RectAreaLight::look_at(
            Vec3::new(1.0, 2.0, 3.0),
            Vec3::ZERO,
            0xffffff,
            1.0,
            2.0,
            1.5,
        );
        let [a, b, c, _] = light.corners();
        let winding_normal = (b - a).cross(c - b).normalize();
        assert!((winding_normal + light.direction()).length() < 1e-5);
    }

    #[test]
    fn disc_area_light_builders_aim_half_axes_and_two_sided_area() {
        let disc = DiscAreaLight::from_hex(Vec3::ZERO, Vec3::ZERO, 0xffffff, -3.0, -1.0);
        assert_eq!(disc.direction(), Vec3::NEG_Z);
        assert_eq!(disc.intensity, 0.0);
        assert!(disc.radius >= MIN_EDGE);
        assert!(!disc.two_sided);

        let aimed = DiscAreaLight::look_at(
            Vec3::new(2.0, 4.0, 3.0),
            Vec3::new(0.0, 1.0, 0.0),
            0xffe8c8,
            6.0,
            1.5,
        );
        let expected_dir = (Vec3::new(0.0, 1.0, 0.0) - aimed.center()).normalize();
        assert!((aimed.direction() - expected_dir).length() < 1e-5);
        assert!(((aimed.rotation() * Vec3::NEG_Z) - expected_dir).length() < 1e-5);

        let (hx, hy) = aimed.half_axes();
        assert!(hx.dot(hy).abs() < 1e-5);
        assert!((hx.length() - 1.5).abs() < 1e-5);
        assert!((hy.length() - 1.5).abs() < 1e-5);
        assert!((hy.cross(hx).normalize() - expected_dir).length() < 1e-5);

        let one_side = aimed.area();
        assert!((one_side - PI * 2.25).abs() < 1e-5);
        let two_sided = aimed.with_two_sided(true);
        assert!(two_sided.two_sided);
        assert!((two_sided.area() - 2.0 * one_side).abs() < 1e-5);
    }

    #[test]
    fn tube_area_light_endpoints_round_trip_and_handle_zero_length_sphere_limit() {
        let a = Vec3::new(-1.5, 2.0, 0.5);
        let b = Vec3::new(2.5, 2.0, -2.5);
        let tube = TubeAreaLight::from_endpoints(a, b, 0x40e0ff, 8.0, 0.08);
        assert!(tube.start().distance(a) < 1e-5);
        assert!(tube.end().distance(b) < 1e-5);
        assert!((tube.length - a.distance(b)).abs() < 1e-5);
        assert!(((tube.rotation() * Vec3::Y) - tube.unit_axis()).length() < 1e-5);

        // Zero-length endpoint tube cleanly degenerates to a sphere of `radius` without NaN.
        let sphere_limit = TubeAreaLight::from_endpoints(a, a, 0xffffff, 3.0, 0.5);
        assert_eq!(sphere_limit.length, 0.0);
        assert!(sphere_limit.unit_axis().is_finite());
        assert!((sphere_limit.area() - 4.0 * PI * 0.25).abs() < 1e-5);

        // Preserves previous axis when collapsed via `with_endpoints(p, p)` and re-extended.
        let kept = tube
            .with_axis(Vec3::NEG_Y)
            .with_endpoints(Vec3::ONE, Vec3::ONE)
            .with_length(2.0);
        assert_eq!(kept.unit_axis(), Vec3::NEG_Y);
        assert!(((kept.rotation() * Vec3::Y) - Vec3::NEG_Y).length() < 1e-5);
    }
}
