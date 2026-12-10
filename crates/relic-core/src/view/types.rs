//! Core identity, event, camera, and orbit framing types for keyed [`crate::Scene`]s and
//! [`crate::SceneHost`] controllers.

use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;

use glam::{Vec2, Vec3};

use crate::camera::{Camera, OrthographicCamera, PerspectiveCamera};
use crate::raycast::RayHit;
use crate::scene::NodeId;

/// Stable declarative identity key for 3D view nodes, memoized meshes, and memoized textures.
///
/// Static string literals (`"hero"`), integer indices (`42_u64`), and loop-indexed pairs
/// (`("orb", i)`) perform zero heap allocations; dynamic runtime strings use [`Arc<str>`] so
/// cloning a [`Key3d`] is always `O(1)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Key3d {
    /// Zero-allocation static string literal key (e.g. `"pedestal"`).
    Static(&'static str),
    /// Zero-allocation 64-bit integer key (e.g. `0_u64` or `0_usize`).
    Index(u64),
    /// Zero-allocation `(tag, index)` pair for keyed loop items (e.g. `("orb", i)`).
    Indexed(&'static str, u64),
    /// Reference-counted dynamic string key when labels are built at runtime.
    Owned(Arc<str>),
}

impl Key3d {
    pub(crate) fn default_label(&self) -> Cow<'_, str> {
        match self {
            Self::Static(s) => Cow::Borrowed(s),
            Self::Index(i) => Cow::Owned(i.to_string()),
            Self::Indexed(tag, i) => Cow::Owned(format!("{tag}:{i}")),
            Self::Owned(s) => Cow::Borrowed(s.as_ref()),
        }
    }
}

impl fmt::Display for Key3d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Static(s) => f.write_str(s),
            Self::Index(i) => write!(f, "{i}"),
            Self::Indexed(tag, i) => write!(f, "{tag}:{i}"),
            Self::Owned(s) => f.write_str(s),
        }
    }
}

impl From<&'static str> for Key3d {
    #[inline]
    fn from(s: &'static str) -> Self {
        Self::Static(s)
    }
}

impl From<u64> for Key3d {
    #[inline]
    fn from(index: u64) -> Self {
        Self::Index(index)
    }
}

impl From<usize> for Key3d {
    #[inline]
    fn from(index: usize) -> Self {
        Self::Index(index as u64)
    }
}

impl From<u32> for Key3d {
    #[inline]
    fn from(index: u32) -> Self {
        Self::Index(u64::from(index))
    }
}

impl From<i32> for Key3d {
    #[inline]
    fn from(index: i32) -> Self {
        Self::Index(index as u64)
    }
}

impl From<(&'static str, u64)> for Key3d {
    #[inline]
    fn from((tag, index): (&'static str, u64)) -> Self {
        Self::Indexed(tag, index)
    }
}

impl From<(&'static str, usize)> for Key3d {
    #[inline]
    fn from((tag, index): (&'static str, usize)) -> Self {
        Self::Indexed(tag, index as u64)
    }
}

impl From<(&'static str, u32)> for Key3d {
    #[inline]
    fn from((tag, index): (&'static str, u32)) -> Self {
        Self::Indexed(tag, u64::from(index))
    }
}

impl From<(&'static str, i32)> for Key3d {
    #[inline]
    fn from((tag, index): (&'static str, i32)) -> Self {
        Self::Indexed(tag, index as u64)
    }
}

impl From<String> for Key3d {
    #[inline]
    fn from(s: String) -> Self {
        Self::Owned(Arc::from(s))
    }
}

impl From<Arc<str>> for Key3d {
    #[inline]
    fn from(s: Arc<str>) -> Self {
        Self::Owned(s)
    }
}

impl From<&Key3d> for Key3d {
    #[inline]
    fn from(key: &Key3d) -> Self {
        key.clone()
    }
}

/// Pointer raycast hit payload passed to key-delegated 3D interaction handlers
/// ([`crate::SceneHost::on_click`], [`crate::SceneHost::on_hover`], and
/// [`crate::SceneHost::on_hover_change`]).
#[derive(Clone, Debug, PartialEq)]
pub struct HitEvent {
    /// Key bound to the intersected leaf 3D node inside [`crate::Scene`], if any.
    pub key: Option<Key3d>,
    /// Leaf-to-root chain of bound [`Key3d`]s along the intersected node's ancestor path
    /// (starting with [`Self::key`] when present, followed by keyed ancestor groups).
    pub ancestor_keys: Vec<Key3d>,
    /// Underlying [`NodeId`] of the intersected 3D node inside [`crate::Scene`].
    pub node: NodeId,
    /// Exact world-space raycast hit (`distance`, `point`, `normal`, `uv`, `face_index`).
    pub hit: RayHit,
    /// Logical `[x, y]` pointer coordinates inside the viewport (pixels from top-left).
    pub pointer: Vec2,
    /// Logical `[width, height]` viewport dimensions in pixels.
    pub viewport_size: Vec2,
}

impl HitEvent {
    /// Returns `true` if the intersected leaf node is directly bound to `key`.
    #[inline]
    pub fn is_key(&self, key: impl Into<Key3d>) -> bool {
        let target = key.into();
        self.key.as_ref() == Some(&target)
    }

    /// Returns `true` if `key` appears anywhere on the intersected node's leaf-to-root
    /// [`Self::ancestor_keys`] chain (either the leaf itself or an ancestor group).
    #[inline]
    pub fn has_ancestor(&self, key: impl Into<Key3d>) -> bool {
        let target = key.into();
        self.ancestor_keys.contains(&target)
    }

    /// Finds the first [`Key3d::Indexed`] matching `tag` along [`Self::ancestor_keys`] (leaf-first)
    /// and returns its `u64` index.
    #[inline]
    pub fn indexed(&self, tag: &'static str) -> Option<u64> {
        self.ancestor_keys.iter().find_map(|k| match k {
            Key3d::Indexed(t, idx) if *t == tag => Some(*idx),
            _ => None,
        })
    }

    /// Convenience wrapper over [`Self::indexed`] converting the matched index to `usize`.
    #[inline]
    pub fn indexed_usize(&self, tag: &'static str) -> Option<usize> {
        self.indexed(tag).and_then(|i| usize::try_from(i).ok())
    }
}

/// Viewport-aspect-aware camera descriptor for a retained [`crate::SceneHost`].
///
/// [`Self::Perspective`] and [`Self::Orthographic`] resolve their projection aspect ratio
/// automatically against the active [`crate::Cx3d::aspect`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CameraView {
    /// Explicit pre-configured [`Camera`] used verbatim.
    Explicit(Camera),
    /// Perspective look-at camera whose horizontal aspect ratio resolves from the viewport.
    Perspective {
        /// World-space eye position.
        eye: Vec3,
        /// World-space look-at target point.
        target: Vec3,
        /// World-space up vector (typically [`Vec3::Y`]).
        up: Vec3,
        /// Vertical field of view in radians.
        fov_y: f32,
        /// Near clip plane distance (`> 0.0`).
        near: f32,
        /// Far clip plane distance.
        far: f32,
    },
    /// Orthographic look-at camera resolving `half_width = half_height * viewport_aspect`.
    Orthographic {
        /// World-space eye position.
        eye: Vec3,
        /// World-space look-at target point.
        target: Vec3,
        /// World-space up vector (typically [`Vec3::Y`]).
        up: Vec3,
        /// Half of the visible vertical world height (`> 0.0`).
        half_height: f32,
        /// Near clip plane distance.
        near: f32,
        /// Far clip plane distance.
        far: f32,
    },
}

impl Default for CameraView {
    fn default() -> Self {
        Self::perspective_look_at(Vec3::new(0.0, 2.0, 6.0), Vec3::ZERO, 0.7)
    }
}

impl CameraView {
    /// Creates an auto-aspect perspective camera looking from `eye` toward `target` with `+Y` up
    /// and default clip planes `0.1..100.0`.
    #[inline]
    pub const fn perspective_look_at(eye: Vec3, target: Vec3, fov_y: f32) -> Self {
        Self::Perspective {
            eye,
            target,
            up: Vec3::Y,
            fov_y,
            near: 0.1,
            far: 100.0,
        }
    }

    /// Creates an auto-aspect orthographic camera looking from `eye` toward `target` with `+Y` up
    /// and default clip planes `0.1..100.0`.
    #[inline]
    pub const fn orthographic_look_at(eye: Vec3, target: Vec3, half_height: f32) -> Self {
        Self::Orthographic {
            eye,
            target,
            up: Vec3::Y,
            half_height,
            near: 0.1,
            far: 100.0,
        }
    }

    /// Replaces the `up` vector on [`Self::Perspective`], [`Self::Orthographic`], or
    /// [`Self::Explicit`].
    #[must_use]
    pub fn with_up(self, new_up: Vec3) -> Self {
        match self {
            Self::Explicit(mut cam) => {
                cam.up = new_up;
                Self::Explicit(cam)
            }
            Self::Perspective {
                eye,
                target,
                fov_y,
                near,
                far,
                ..
            } => Self::Perspective {
                eye,
                target,
                up: new_up,
                fov_y,
                near,
                far,
            },
            Self::Orthographic {
                eye,
                target,
                half_height,
                near,
                far,
                ..
            } => Self::Orthographic {
                eye,
                target,
                up: new_up,
                half_height,
                near,
                far,
            },
        }
    }

    /// Replaces the `(near, far)` clip distances on [`Self::Perspective`] or [`Self::Orthographic`].
    #[must_use]
    pub const fn with_clip_planes(self, new_near: f32, new_far: f32) -> Self {
        match self {
            Self::Explicit(cam) => Self::Explicit(cam),
            Self::Perspective {
                eye,
                target,
                up,
                fov_y,
                ..
            } => Self::Perspective {
                eye,
                target,
                up,
                fov_y,
                near: new_near,
                far: new_far,
            },
            Self::Orthographic {
                eye,
                target,
                up,
                half_height,
                ..
            } => Self::Orthographic {
                eye,
                target,
                up,
                half_height,
                near: new_near,
                far: new_far,
            },
        }
    }

    /// Resolves this camera specification into a concrete [`Camera`] for `aspect` (`width / height`).
    pub fn resolve(&self, aspect: f32) -> Camera {
        let safe_aspect = if aspect.is_finite() && aspect > 1e-4 {
            aspect
        } else {
            1.0
        };
        match *self {
            Self::Explicit(camera) => camera,
            Self::Perspective {
                eye,
                target,
                up,
                fov_y,
                near,
                far,
            } => Camera::perspective(eye, target, up, fov_y, safe_aspect, near, far),
            Self::Orthographic {
                eye,
                target,
                up,
                half_height,
                near,
                far,
            } => Camera::orthographic(eye, target, up, half_height, safe_aspect, near, far),
        }
    }
}

impl From<Camera> for CameraView {
    #[inline]
    fn from(camera: Camera) -> Self {
        Self::Explicit(camera)
    }
}

impl From<PerspectiveCamera> for CameraView {
    #[inline]
    fn from(camera: PerspectiveCamera) -> Self {
        Self::Explicit(camera.0)
    }
}

impl From<OrthographicCamera> for CameraView {
    #[inline]
    fn from(camera: OrthographicCamera) -> Self {
        Self::Explicit(camera.0)
    }
}

/// Orbit camera framing (`target`, `distance`, `yaw`, `pitch`, `fov_y`).
///
/// Used by [`crate::Cx3d::orbit`] / [`crate::Cx3d::set_orbit`] (and UI host integrations such as
/// `relic-rune`) to frame a 3D focus point with sensible studio defaults while driving damped
/// interactive orbit/pan/zoom rigs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrbitSpec {
    /// World-space focus point orbited by the camera.
    pub target: Vec3,
    /// Initial camera distance from `target` in world units (`>= 0.05`).
    pub distance: f32,
    /// Initial horizontal azimuth angle around world `+Y` in radians (`0.42` by default).
    pub yaw: f32,
    /// Initial elevation angle above the horizon in radians (`0.32` by default).
    pub pitch: f32,
    /// Vertical field of view in radians (`45°` by default).
    pub fov_y: f32,
}

impl OrbitSpec {
    /// Default studio horizontal azimuth in radians.
    pub const DEFAULT_YAW: f32 = 0.42;
    /// Default studio elevation pitch in radians.
    pub const DEFAULT_PITCH: f32 = 0.32;
    /// Default vertical field of view in radians (`45°`).
    pub const DEFAULT_FOV_Y: f32 = std::f32::consts::FRAC_PI_4;

    /// Frames `target` from `distance` world units using studio default angles and `45°` vertical
    /// field of view.
    #[inline]
    pub fn new(target: Vec3, distance: f32) -> Self {
        let d = if distance.is_finite() {
            distance.max(0.05)
        } else {
            6.0
        };
        let t = if target.is_finite() {
            target
        } else {
            Vec3::ZERO
        };
        Self {
            target: t,
            distance: d,
            yaw: Self::DEFAULT_YAW,
            pitch: Self::DEFAULT_PITCH,
            fov_y: Self::DEFAULT_FOV_Y,
        }
    }

    /// Overrides the initial `(yaw, pitch)` angles in radians.
    #[inline]
    #[must_use]
    pub fn with_angles(mut self, yaw: f32, pitch: f32) -> Self {
        if yaw.is_finite() {
            self.yaw = yaw;
        }
        if pitch.is_finite() {
            self.pitch = pitch.clamp(-1.5, 1.5);
        }
        self
    }

    /// Overrides the vertical field of view in radians.
    #[inline]
    #[must_use]
    pub fn with_fov_y(mut self, fov_y: f32) -> Self {
        if fov_y.is_finite() && fov_y > 0.01 {
            self.fov_y = fov_y;
        }
        self
    }

    /// Computes the world-space camera eye position corresponding to `(target, distance, yaw, pitch)`.
    #[inline]
    pub fn eye(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        self.target + Vec3::new(sy * cp, sp, cy * cp) * self.distance.max(0.05)
    }

    /// Converts this orbit framing into an auto-aspect perspective [`CameraView`].
    #[inline]
    pub fn to_camera_view(&self) -> CameraView {
        let d = self.distance.max(0.1);
        CameraView::Perspective {
            eye: self.eye(),
            target: self.target,
            up: Vec3::Y,
            fov_y: self.fov_y,
            near: (d * 0.01).max(0.01),
            far: d * 20.0 + 50.0,
        }
    }
}

impl Default for OrbitSpec {
    fn default() -> Self {
        Self::new(Vec3::ZERO, 6.0)
    }
}
