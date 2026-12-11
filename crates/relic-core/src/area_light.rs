//! Rectangular area lights ([`RectAreaLight`], the `THREE.RectAreaLight` analogue) for studio
//! softboxes, light panels, windows, and screens.

use glam::{Mat3, Quat, Vec3};

use crate::color::{hex_rgb, srgb_to_linear};

/// Smallest accepted edge length of a [`RectAreaLight`] in world units.
const MIN_EDGE: f32 = 1e-3;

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
        // A panel aimed straight up or down has no upright edge; fall back to a fixed one.
        let up_hint = if forward.y.abs() < 0.999 {
            Vec3::Y
        } else {
            Vec3::Z
        };
        let right = forward.cross(up_hint).normalize_or(Vec3::X);
        let up = right.cross(forward);
        self.rotation = Quat::from_mat3(&Mat3::from_cols(right, up, -forward)).normalize();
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
}
