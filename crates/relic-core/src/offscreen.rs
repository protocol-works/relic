//! Views a scene renders besides the main camera: [`RenderTarget`] textures, planar
//! [`Reflector`] mirrors, [`CubeCamera`] reflection probes, and the [`ShadowMaterial`] shadow
//! catcher.
//!
//! These types only describe the views. `relic-render` draws them on the GPU, before the main
//! view of each frame, and never reads pixels back.

use std::sync::Arc;

use glam::{Vec2, Vec3, Vec4};

use crate::camera::Camera;
use crate::color::{hex_rgb, srgb_to_linear};
use crate::material::{BlendMode, StandardMaterial};
use crate::scene::{NodeId, Transform};
use crate::texture::TextureId;
use crate::world::Scene;

/// When an offscreen view is drawn again.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RefreshPolicy {
    /// Every frame the main view renders.
    #[default]
    EveryFrame,
    /// Once, then only after `request_refresh` on the owning view.
    ///
    /// The one draw captures what exists at that moment: a render target that shows another
    /// target registered after it sees that one still black, and needs a `request_refresh`
    /// a frame later.
    Once,
    /// Every `n`-th frame (`0` and `1` both mean every frame).
    Interval(u32),
}

impl RefreshPolicy {
    /// Whether a view last drawn `frames_since_last` frames ago (`None` = never) is due.
    pub fn is_due(self, frames_since_last: Option<u32>) -> bool {
        match (self, frames_since_last) {
            (_, None) | (Self::EveryFrame, _) => true,
            (Self::Once, Some(_)) => false,
            (Self::Interval(n), Some(since)) => since >= n.max(1),
        }
    }
}

/// Handle to a [`RenderTarget`] registered with [`Scene::add_render_target`].
///
/// [`Self::texture`] is the [`TextureId`] to put in a material map; the handle also converts
/// into one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RenderTargetId {
    pub(crate) index: u32,
    pub(crate) texture: TextureId,
}

impl RenderTargetId {
    /// Zero-based index into [`Scene::render_targets`].
    #[inline]
    pub const fn index(self) -> usize {
        self.index as usize
    }

    /// The texture that shows this target: bind it as `albedo_map`, `emissive_map` or a
    /// [`crate::ShaderMaterial`] texture slot.
    #[inline]
    pub const fn texture(self) -> TextureId {
        self.texture
    }
}

impl From<RenderTargetId> for TextureId {
    fn from(id: RenderTargetId) -> Self {
        id.texture
    }
}

/// An offscreen view rendered into a texture that materials can sample: portals, monitors,
/// instrument gauges, picture-in-picture.
///
/// By default it shows the scene it is registered in, from [`Self::camera`]. Give it its own
/// scene with [`Self::with_scene`] to show something else. Inside the target's own view its
/// texture is a black texel, so a monitor in front of its camera cannot feed back into itself.
///
/// The view is redrawn as its [`RefreshPolicy`] says whether or not anything shows it; remove
/// the target, or set it to [`RefreshPolicy::Once`], when it is not needed.
#[derive(Clone, Debug)]
pub struct RenderTarget {
    /// Width in pixels (at least 1).
    pub width: u32,
    /// Height in pixels (at least 1).
    pub height: u32,
    /// Camera the view is rendered from. Its aspect ratio is set from `width / height`.
    pub camera: Camera,
    /// Scene to render instead of the one this target is registered in.
    pub scene: Option<Arc<Scene>>,
    /// When the view is drawn again.
    pub refresh: RefreshPolicy,
    revision: u32,
}

impl RenderTarget {
    /// A `width × height` view of the owning scene from `camera`, refreshed every frame.
    pub fn new(width: u32, height: u32, camera: impl Into<Camera>) -> Self {
        Self {
            width: width.max(1),
            height: height.max(1),
            camera: camera.into(),
            scene: None,
            refresh: RefreshPolicy::EveryFrame,
            revision: 0,
        }
    }

    /// Renders `scene` instead of the scene this target is registered in.
    #[must_use]
    pub fn with_scene(mut self, scene: impl Into<Arc<Scene>>) -> Self {
        self.scene = Some(scene.into());
        self
    }

    /// Sets when the view is drawn again.
    #[must_use]
    pub fn with_refresh(mut self, refresh: RefreshPolicy) -> Self {
        self.refresh = refresh;
        self
    }

    /// Asks for one more draw; how a [`RefreshPolicy::Once`] target picks up a change.
    pub fn request_refresh(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }

    /// Counter bumped by [`Self::request_refresh`].
    #[inline]
    pub fn revision(&self) -> u32 {
        self.revision
    }
}

/// A planar mirror: a rectangle on its local `XZ` plane that reflects the scene on its `+Y`
/// side.
///
/// The renderer draws the scene once more from the mirrored camera, clipped at the mirror
/// plane, and shows that image on the rectangle. The mirror itself is unlit and receives no
/// shadows; lay a [`ShadowMaterial`] plane just above it for a floor that does.
#[derive(Clone, Debug, PartialEq)]
pub struct Reflector {
    /// Optional debug label.
    pub name: String,
    /// Width (`X`) and depth (`Z`) of the rectangle in local units.
    pub size: Vec2,
    /// Transform relative to the parent group (or world root).
    pub transform: Transform,
    /// **Linear** RGB tint multiplied into the reflection. The mirror shows nothing else: where
    /// it reflects little, it is dark.
    pub color: [f32; 3],
    /// Reflectance looking straight at the mirror (`0.0..=1.0`); it rises to `1.0` at grazing
    /// angles. `1.0` is a perfect mirror.
    pub reflectivity: f32,
    /// Blur of the reflection (`0.0` = sharp, `1.0` = fully blurred).
    pub roughness: f32,
    /// Resolution of the reflection relative to the main view (`0.05..=1.0`).
    pub resolution_scale: f32,
    /// Distance the clip plane is pushed behind the mirror, hiding seams where geometry touches
    /// it.
    pub clip_bias: f32,
    /// Amplitude of procedural animated surface ripples (`0.0` = flat mirror, default `0.0`).
    pub ripple_strength: f32,
    /// Spatial frequency of procedural surface ripples in cycles per local unit (default `4.0`).
    pub ripple_scale: f32,
    /// Animation speed multiplier applied to [`crate::Scene::time`] for surface ripples (default
    /// `1.0`).
    pub ripple_speed: f32,
    /// Optional maximum distance from the mirrored camera beyond which meshes are culled from the
    /// reflection pass (`None` = unlimited, default `None`).
    pub max_draw_distance: Option<f32>,
    /// Optional `(position_eps, angle_rad_eps)` motion threshold for reusing the last rendered
    /// reflection texture when the mirrored camera moved less than the threshold and the reflected
    /// scene is unchanged (`None` = always redraw, default `None`).
    pub cache_motion_threshold: Option<(f32, f32)>,
    /// Minimum number of frames between reflection redraws while moving (`1` = every frame,
    /// default `1`; `2` = redraw every 2nd frame unless a camera cut or plane/target change
    /// forces an immediate redraw).
    pub redraw_interval: u32,
}

impl Reflector {
    /// A perfect, sharp mirror of `width × depth` local units at [`Transform::IDENTITY`].
    pub fn new(width: f32, depth: f32) -> Self {
        Self {
            name: String::from("reflector"),
            size: Vec2::new(width, depth),
            transform: Transform::IDENTITY,
            color: [1.0; 3],
            reflectivity: 1.0,
            roughness: 0.0,
            resolution_scale: 1.0,
            clip_bias: 0.003,
            ripple_strength: 0.0,
            ripple_scale: 4.0,
            ripple_speed: 1.0,
            max_draw_distance: None,
            cache_motion_threshold: None,
            redraw_interval: 1,
        }
    }

    /// Sets the debug name.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Replaces the local transform.
    #[must_use]
    pub fn with_transform(mut self, transform: Transform) -> Self {
        self.transform = transform;
        self
    }

    /// Sets the local position.
    #[must_use]
    pub fn with_position(mut self, position: Vec3) -> Self {
        self.transform.position = position;
        self
    }

    /// Sets the tint from an sRGB `0xRRGGBB` literal.
    #[must_use]
    pub fn with_color_hex(mut self, hex_srgb: u32) -> Self {
        self.color = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Sets the head-on reflectance (`0.0..=1.0`).
    #[must_use]
    pub fn with_reflectivity(mut self, reflectivity: f32) -> Self {
        self.reflectivity = reflectivity.clamp(0.0, 1.0);
        self
    }

    /// Sets the reflection blur (`0.0..=1.0`).
    #[must_use]
    pub fn with_roughness(mut self, roughness: f32) -> Self {
        self.roughness = roughness.clamp(0.0, 1.0);
        self
    }

    /// Sets the reflection resolution relative to the main view (`0.05..=1.0`).
    #[must_use]
    pub fn with_resolution_scale(mut self, scale: f32) -> Self {
        self.resolution_scale = scale.clamp(0.05, 1.0);
        self
    }

    /// Sets how far the clip plane sits behind the mirror.
    #[must_use]
    pub fn with_clip_bias(mut self, clip_bias: f32) -> Self {
        self.clip_bias = clip_bias;
        self
    }

    /// Enables subtle animated surface ripple distortion on the reflection (`strength = 0.0`
    /// disables ripples; `scale` is wave frequency per local unit, `speed` scales `scene.time`).
    #[must_use]
    pub fn with_ripples(mut self, strength: f32, scale: f32, speed: f32) -> Self {
        self.ripple_strength = if strength.is_finite() {
            strength.clamp(0.0, 0.5)
        } else {
            0.0
        };
        self.ripple_scale = if scale.is_finite() {
            scale.max(1e-3)
        } else {
            4.0
        };
        self.ripple_speed = if speed.is_finite() { speed } else { 0.0 };
        self
    }

    /// Sets the animated ripple distortion amplitude (`0.0..=0.5`, `0.0` = flat mirror).
    #[must_use]
    pub fn with_ripple_strength(mut self, strength: f32) -> Self {
        self.ripple_strength = if strength.is_finite() {
            strength.clamp(0.0, 0.5)
        } else {
            0.0
        };
        self
    }

    /// Limits the reflection pass to geometry whose bounding box lies within `distance` world
    /// units of the mirrored camera, culling distant detail to cut reflection draw and triangle
    /// counts. Non-positive or non-finite values disable distance culling (`None`).
    #[must_use]
    pub fn with_max_draw_distance(mut self, distance: f32) -> Self {
        self.max_draw_distance = (distance.is_finite() && distance > 0.0).then_some(distance);
        self
    }

    /// Enables motion-bounded reflection caching: reuses the cached reflection texture when the
    /// mirrored camera moves by at most `position_eps` world units and rotates by at most
    /// `angle_rad_eps` radians while the reflected scene is unchanged. Negative or non-finite
    /// values disable motion-bounded caching (`None`, the default).
    #[must_use]
    pub fn with_cache_motion_threshold(mut self, position_eps: f32, angle_rad_eps: f32) -> Self {
        self.cache_motion_threshold = (position_eps.is_finite()
            && position_eps >= 0.0
            && angle_rad_eps.is_finite()
            && angle_rad_eps >= 0.0)
            .then_some((position_eps, angle_rad_eps));
        self
    }

    /// Amortizes reflection redraws while moving by redrawing at most once every `frames` frames
    /// (`0` and `1` both mean every frame, the default; `2` redraws every 2nd frame). Camera cuts,
    /// target resizes, and reflector plane/config changes still force an immediate redraw.
    #[must_use]
    pub fn with_redraw_interval(mut self, frames: u32) -> Self {
        self.redraw_interval = frames.max(1);
        self
    }
}

/// A [`Reflector`] registered in a [`Scene`], attached to `node`.
#[derive(Clone, Debug, PartialEq)]
pub struct ReflectorEntry {
    /// Node whose world transform places the mirror.
    pub node: NodeId,
    /// Width (`X`) and depth (`Z`) of the rectangle in local units.
    pub size: Vec2,
    /// **Linear** RGB tint of the reflection (see [`Reflector::color`]).
    pub color: [f32; 3],
    /// Head-on reflectance (see [`Reflector::reflectivity`]).
    pub reflectivity: f32,
    /// Reflection blur (see [`Reflector::roughness`]).
    pub roughness: f32,
    /// Reflection resolution relative to the main view.
    pub resolution_scale: f32,
    /// Distance the clip plane is pushed behind the mirror.
    pub clip_bias: f32,
    /// Procedural ripple distortion amplitude (`0.0` = flat mirror).
    pub ripple_strength: f32,
    /// Procedural ripple spatial frequency per local unit.
    pub ripple_scale: f32,
    /// Procedural ripple animation speed multiplier on [`crate::Scene::time`].
    pub ripple_speed: f32,
    /// Optional maximum distance from the mirrored camera for culling distant geometry in the
    /// reflection pass (`None` = unlimited).
    pub max_draw_distance: Option<f32>,
    /// Optional `(position_eps, angle_rad_eps)` motion threshold for reflection caching
    /// (see [`Reflector::cache_motion_threshold`]).
    pub cache_motion_threshold: Option<(f32, f32)>,
    /// Minimum frames between reflection redraws while moving (see [`Reflector::redraw_interval`]).
    pub redraw_interval: u32,
}

/// The camera that sees what a mirror on the plane through `point` with unit `normal` shows to
/// `camera`: eye, target and up are reflected in the plane, and everything behind the plane
/// (pushed back by `clip_bias`) is clipped.
///
/// A world position on the mirror projects, through the returned camera, to the pixel of the
/// mirrored image that it reflects. Returns `None` when `camera` is not in front of the mirror
/// or `normal` is degenerate.
pub fn mirror_camera(camera: &Camera, point: Vec3, normal: Vec3, clip_bias: f32) -> Option<Camera> {
    let n = normal.try_normalize()?;
    let height = n.dot(camera.eye - point);
    if !height.is_finite() || height <= 1e-5 {
        return None;
    }
    let reflect_point = |p: Vec3| p - 2.0 * n.dot(p - point) * n;
    let mut mirrored = *camera;
    mirrored.eye = reflect_point(camera.eye);
    mirrored.target = reflect_point(camera.target);
    mirrored.up = camera.up - 2.0 * n.dot(camera.up) * n;
    mirrored.clip_plane = Some(Vec4::new(n.x, n.y, n.z, clip_bias - n.dot(point)));
    Some(mirrored)
}

/// A transparent material that shows only the shadows falling on it: a ground plane that lets
/// the backdrop (a skybox, or UI behind a transparent viewport) show through everywhere else.
///
/// It draws [`Self::color`] with alpha `(1 - light) × opacity`, where `light` is how much of the
/// shadow-casting lights reaches the surface. Use it through [`crate::Mesh::shadow_catcher`] or
/// convert it into a [`StandardMaterial`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowMaterial {
    /// **Linear** RGB color of the shadow.
    pub color: [f32; 3],
    /// Alpha of a fully shadowed point (`0.0..=1.0`).
    pub opacity: f32,
}

impl Default for ShadowMaterial {
    fn default() -> Self {
        Self::new()
    }
}

impl ShadowMaterial {
    /// Black shadows at half opacity.
    pub const fn new() -> Self {
        Self {
            color: [0.0; 3],
            opacity: 0.5,
        }
    }

    /// Sets the shadow color from an sRGB `0xRRGGBB` literal.
    #[must_use]
    pub fn with_color_hex(mut self, hex_srgb: u32) -> Self {
        self.color = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Sets the alpha of a fully shadowed point (`0.0..=1.0`).
    #[must_use]
    pub const fn with_opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity.clamp(0.0, 1.0);
        self
    }
}

impl From<ShadowMaterial> for StandardMaterial {
    fn from(shadow: ShadowMaterial) -> Self {
        let mut material = Self::new(shadow.color, 0.0, 1.0);
        material.opacity = shadow.opacity;
        material.blend_mode = BlendMode::Alpha;
        material.depth_write = false;
        material.shadow_catcher = true;
        material
    }
}

/// Handle to a [`CubeCamera`] registered with [`Scene::add_cube_camera`]. It stops addressing
/// anything once the camera is removed or the scene is cleared.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CubeCameraId {
    pub(crate) index: u32,
    /// Identity of the registry the camera was added to ([`Scene::offscreen_views_id`]).
    pub(crate) registry: u64,
}

impl CubeCameraId {
    /// Zero-based position of the camera among those registered in its scene.
    #[inline]
    pub const fn index(self) -> usize {
        self.index as usize
    }
}

/// Forward and up axes of the six [`CubeCamera`] faces, in the order `+X, -X, +Y, -Y, +Z, -Z`.
pub const CUBE_CAMERA_FACES: [(Vec3, Vec3); 6] = [
    (Vec3::X, Vec3::Y),
    (Vec3::NEG_X, Vec3::Y),
    (Vec3::Y, Vec3::Z),
    (Vec3::NEG_Y, Vec3::NEG_Z),
    (Vec3::Z, Vec3::Y),
    (Vec3::NEG_Z, Vec3::Y),
];

/// A reflection probe: the scene captured in six directions from one point and filtered into
/// local image-based lighting.
///
/// Meshes opt in with [`crate::Mesh::with_env_probe`]; they are then lit and reflect from this
/// capture instead of the scene environment, and are left out of the capture themselves.
///
/// The capture is linear and uses the renderer's color format: with an HDR target (a renderer
/// feeding an `EffectComposer`) it keeps highlights, with an 8-bit target it clamps them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CubeCamera {
    /// World-space position the scene is captured from.
    pub position: Vec3,
    /// Edge length of each captured face in pixels.
    pub resolution: u32,
    /// Near clip distance of the capture.
    pub near: f32,
    /// Far clip distance of the capture.
    pub far: f32,
    /// When the capture is taken again.
    pub refresh: RefreshPolicy,
    revision: u32,
}

impl CubeCamera {
    /// A probe at `position` capturing `256`-pixel faces once.
    pub const fn new(position: Vec3) -> Self {
        Self {
            position,
            resolution: 256,
            near: 0.05,
            far: 200.0,
            refresh: RefreshPolicy::Once,
            revision: 0,
        }
    }

    /// Sets the face edge length in pixels (`16..=1024`).
    #[must_use]
    pub fn with_resolution(mut self, resolution: u32) -> Self {
        self.resolution = resolution.clamp(16, 1024);
        self
    }

    /// Sets the near and far clip distances of the capture.
    #[must_use]
    pub const fn with_clip(mut self, near: f32, far: f32) -> Self {
        self.near = near;
        self.far = far;
        self
    }

    /// Sets when the capture is taken again.
    #[must_use]
    pub const fn with_refresh(mut self, refresh: RefreshPolicy) -> Self {
        self.refresh = refresh;
        self
    }

    /// Asks for one more capture; how a [`RefreshPolicy::Once`] probe picks up a change.
    pub fn request_refresh(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }

    /// Counter bumped by [`Self::request_refresh`].
    #[inline]
    pub fn revision(&self) -> u32 {
        self.revision
    }

    /// The square, 90° camera of face `face` (see [`CUBE_CAMERA_FACES`]; indices wrap).
    pub fn face_camera(&self, face: usize) -> Camera {
        let (forward, up) = CUBE_CAMERA_FACES[face % CUBE_CAMERA_FACES.len()];
        Camera::perspective(
            self.position,
            self.position + forward,
            up,
            std::f32::consts::FRAC_PI_2,
            1.0,
            self.near,
            self.far,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::PerspectiveCamera;

    fn floor_camera() -> Camera {
        PerspectiveCamera::new(0.8, 1.5, 0.1, 100.0)
            .look_at(Vec3::new(1.0, 2.0, 5.0), Vec3::new(0.0, 0.5, 0.0))
            .into_camera()
    }

    #[test]
    fn refresh_policies_decide_when_a_view_is_due() {
        for policy in [
            RefreshPolicy::EveryFrame,
            RefreshPolicy::Once,
            RefreshPolicy::Interval(4),
        ] {
            assert!(policy.is_due(None), "{policy:?} draws a view it never drew");
        }
        assert!(RefreshPolicy::EveryFrame.is_due(Some(1)));
        assert!(!RefreshPolicy::Once.is_due(Some(10_000)));
        assert!(!RefreshPolicy::Interval(4).is_due(Some(3)));
        assert!(RefreshPolicy::Interval(4).is_due(Some(4)));
        assert!(RefreshPolicy::Interval(0).is_due(Some(1)));
    }

    #[test]
    fn a_point_and_its_mirror_image_share_a_pixel_on_the_mirror() {
        let camera = floor_camera();
        let mirrored = mirror_camera(&camera, Vec3::ZERO, Vec3::Y, 0.0).expect("in front");
        assert_eq!(mirrored.eye, Vec3::new(1.0, -2.0, 5.0));

        // The camera sees `object` reflected at the floor point where the line of sight to the
        // object's mirror image crosses the floor.
        let object = Vec3::new(-0.6, 1.2, -1.0);
        let image = Vec3::new(object.x, -object.y, object.z);
        let t = camera.eye.y / (camera.eye.y - image.y);
        let on_floor = camera.eye + (image - camera.eye) * t;
        assert!(on_floor.y.abs() < 1e-5);

        let ndc = |p: Vec3| mirrored.view_proj().project_point3(p).truncate();
        assert!((ndc(on_floor) - ndc(object)).length() < 1e-4);
    }

    #[test]
    fn the_mirrored_camera_clips_at_the_mirror_plane() {
        let camera = floor_camera();
        let mirrored = mirror_camera(&camera, Vec3::ZERO, Vec3::Y, 0.0).expect("in front");
        let depth = |p: Vec3| mirrored.view_proj().project_point3(p).z;
        assert!(depth(Vec3::new(0.3, 0.0, 0.4)).abs() < 1e-4, "on the plane");
        assert!(depth(Vec3::new(0.3, -0.5, 0.4)) < 0.0, "behind the mirror");
        let above = depth(Vec3::new(0.3, 1.0, 0.4));
        assert!(
            above > 0.0 && above < 1.0,
            "in front of the mirror: {above}"
        );

        // The clip plane moves the near plane only: screen positions stay put.
        let unclipped = mirrored.with_clip_plane(None);
        let p = Vec3::new(-1.0, 0.7, -2.0);
        let a = mirrored.view_proj().project_point3(p).truncate();
        let b = unclipped.view_proj().project_point3(p).truncate();
        assert!((a - b).length() < 1e-5);
    }

    #[test]
    fn a_camera_behind_the_mirror_has_no_reflection() {
        let camera = floor_camera().look_at(Vec3::new(0.0, -1.0, 3.0), Vec3::ZERO);
        assert!(mirror_camera(&camera, Vec3::ZERO, Vec3::Y, 0.0).is_none());
        assert!(mirror_camera(&floor_camera(), Vec3::ZERO, Vec3::ZERO, 0.0).is_none());
    }

    #[test]
    fn a_clip_plane_in_front_of_the_eye_leaves_the_projection_alone() {
        let camera = floor_camera();
        // The eye is on the kept side, so the plane cannot stand in for the near plane.
        let clipped = camera.with_clip_plane(Some(Vec4::new(0.0, 1.0, 0.0, 0.0)));
        assert_eq!(clipped.proj_matrix(), camera.proj_matrix());
    }

    #[test]
    fn reflector_max_draw_distance_defaults_none_and_sanitizes() {
        let r = Reflector::new(4.0, 4.0);
        assert_eq!(r.max_draw_distance, None);
        assert_eq!(
            r.clone().with_max_draw_distance(25.0).max_draw_distance,
            Some(25.0)
        );
        assert_eq!(
            r.clone().with_max_draw_distance(0.0).max_draw_distance,
            None
        );
        assert_eq!(
            r.clone().with_max_draw_distance(-5.0).max_draw_distance,
            None
        );
        assert_eq!(r.with_max_draw_distance(f32::NAN).max_draw_distance, None);
    }

    #[test]
    fn reflector_caching_builders_default_off_and_sanitize() {
        let r = Reflector::new(4.0, 4.0);
        assert_eq!(r.cache_motion_threshold, None);
        assert_eq!(r.redraw_interval, 1);

        let tuned = r
            .clone()
            .with_cache_motion_threshold(0.05, 0.01)
            .with_redraw_interval(2);
        assert_eq!(tuned.cache_motion_threshold, Some((0.05, 0.01)));
        assert_eq!(tuned.redraw_interval, 2);

        assert_eq!(
            r.clone()
                .with_cache_motion_threshold(0.0, 0.0)
                .cache_motion_threshold,
            Some((0.0, 0.0))
        );
        assert_eq!(
            r.clone()
                .with_cache_motion_threshold(-0.01, 0.01)
                .cache_motion_threshold,
            None
        );
        assert_eq!(
            r.clone()
                .with_cache_motion_threshold(0.01, f32::NAN)
                .cache_motion_threshold,
            None
        );
        assert_eq!(r.with_redraw_interval(0).redraw_interval, 1);
    }

    #[test]
    fn cube_camera_faces_cover_every_direction_with_right_handed_views() {
        let probe = CubeCamera::new(Vec3::new(1.0, 2.0, 3.0));
        for (face, (forward, up)) in CUBE_CAMERA_FACES.iter().enumerate() {
            let camera = probe.face_camera(face);
            assert_eq!(camera.forward(), *forward);
            assert!(forward.dot(*up).abs() < 1e-6);
            let ahead = camera
                .view_proj()
                .project_point3(probe.position + *forward * 3.0);
            assert!(
                ahead.truncate().length() < 1e-5,
                "face {face} looks along its axis"
            );
        }
        let sum: Vec3 = CUBE_CAMERA_FACES.iter().map(|(f, _)| *f).sum();
        assert_eq!(sum, Vec3::ZERO);
    }

    #[test]
    fn a_shadow_material_becomes_a_blended_catcher_that_keeps_depth() {
        let material: StandardMaterial = ShadowMaterial::new().with_opacity(0.7).into();
        assert!(material.shadow_catcher);
        assert!(material.is_transparent());
        assert!(!material.depth_write);
        assert_eq!(material.opacity, 0.7);
        assert!(!StandardMaterial::default().shadow_catcher);
    }
}
