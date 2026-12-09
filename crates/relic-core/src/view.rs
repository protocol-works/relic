//! Rune-style declarative 3D view tree ([`SceneView`], [`Node3d`], [`Cx3d`], [`CameraView`]) and
//! stateful keyed scene-graph reconciler ([`SceneReconciler`]).
//!
//! Build reactive 3D scenes as pure functions `fn(&S, &mut Cx3d<'_>) -> SceneView<S>` with stable
//! [`Key3d`] node identity, `O(1)` memoized procedural [`Texture2D`]s and [`MeshData`] buffers,
//! hierarchical [`PointLight`] / [`SpotLight`] parenting, 3D pointer hover/click bubbling, and
//! keyed 3D-to-2D UI [`AnchorProjection`]s — without manual [`NodeId`] bookkeeping.
//!
//! ```
//! use relic_core::{
//!     BoxGeometry, Cx3d, Key3d, SceneReconciler, SceneView, SphereGeometry, StandardMaterial,
//!     group3d, mesh3d, point_light3d, scene3d, PointLight,
//! };
//! use glam::Vec3;
//!
//! #[derive(Default)]
//! struct AppState {
//!     clicks: u32,
//! }
//!
//! fn view(state: &AppState, cx: &mut Cx3d<'_>) -> SceneView<AppState> {
//!     let hovered = cx.is_hovered("orb");
//!     let mat = if hovered {
//!         StandardMaterial::amber_core()
//!     } else {
//!         StandardMaterial::gold()
//!     };
//!     scene3d()
//!         .background(0x07080b)
//!         .perspective_look_at(Vec3::new(0.0, 1.5, 5.0), Vec3::new(0.0, 0.8, 0.0), 0.65)
//!         .child(
//!             group3d("pedestal")
//!                 .xyz(0.0, 0.3, 0.0)
//!                 .child(mesh3d("base", BoxGeometry::new(1.4, 0.3, 1.4), StandardMaterial::obsidian()))
//!                 .child(
//!                     mesh3d("orb", SphereGeometry::new(0.6, 32), mat)
//!                         .xyz(0.0, 0.5 + state.clicks as f32 * 0.05, 0.0)
//!                         .on_click(|s: &mut AppState, _ev| s.clicks += 1),
//!                 )
//!                 .child(point_light3d(
//!                     "accent",
//!                     PointLight::new(Vec3::new(1.2, 1.5, 1.0), 0xffc46b, 2.5, 8.0),
//!                 )),
//!         )
//! }
//!
//! let mut state = AppState::default();
//! let mut reconciler = SceneReconciler::new();
//! reconciler.set_viewport_size(800.0, 600.0);
//! reconciler.reconcile_with(&state, view);
//! assert_eq!(reconciler.click(&mut state, 400.0, 300.0), Some(Key3d::from("orb")));
//! assert_eq!(state.clicks, 1);
//! ```

use std::borrow::Cow;
use std::cell::Cell;
use std::collections::HashMap;
use std::fmt;
use std::rc::Rc;
use std::sync::Arc;

use glam::{EulerRot, Quat, Vec2, Vec3};

use crate::camera::{Camera, OrthographicCamera, PerspectiveCamera, Ray};
use crate::color::{hex_rgb, srgb_to_linear};
use crate::environment::{EnvPreset, EnvironmentConfig, EnvironmentMap};
use crate::geometry::{Geometry, MeshData};
use crate::lod::Lod;
use crate::material::{
    AmbientLight, DirectionalLight, Fog, HemisphereLight, PointLight, ShaderMaterial, SpotLight,
    StandardMaterial,
};
use crate::raycast::RayHit;
use crate::scene::{NodeId, Transform};
use crate::skin::MorphTarget;
use crate::texture::{Texture2D, TextureId};
use crate::world::{
    AnchorProjection, LineSegments, Mesh, Points, RibbonCurve, Scene, Sprite, SpriteEntry,
};

const DEFAULT_VIEWPORT_WIDTH: f32 = 1280.0;
const DEFAULT_VIEWPORT_HEIGHT: f32 = 720.0;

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
    fn default_label(&self) -> Cow<'_, str> {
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

/// Pointer raycast hit payload passed to [`Node3d`] interaction handlers ([`Node3d::on_click`],
/// [`Node3d::on_hover`], and [`Node3d::on_hover_enter`]).
#[derive(Clone, Debug, PartialEq)]
pub struct HitEvent {
    /// Declarative key of the intersected 3D node.
    pub key: Key3d,
    /// Underlying [`NodeId`] of the intersected 3D node inside [`SceneReconciler::scene`].
    pub node: NodeId,
    /// Exact world-space raycast hit (`distance`, `point`, `normal`, `uv`, `face_index`).
    pub hit: RayHit,
    /// Logical `[x, y]` pointer coordinates inside the viewport (pixels from top-left).
    pub pointer: Vec2,
    /// Logical `[width, height]` viewport dimensions in pixels.
    pub viewport_size: Vec2,
}

/// Viewport-aspect-aware camera descriptor for a declarative [`SceneView`].
///
/// [`Self::Perspective`] and [`Self::Orthographic`] resolve their projection aspect ratio
/// automatically against the active [`Cx3d::aspect`] during [`SceneReconciler::reconcile`].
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

/// Declarative orbit camera framing (`target`, `distance`, `yaw`, `pitch`, `fov_y`).
///
/// Used by [`SceneView::orbit`] (and UI host integrations such as `relic-rune`) to frame a 3D focus
/// point with sensible studio defaults while driving damped interactive orbit/pan/zoom rigs.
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

/// Declarative 3D build context passed to `fn(&S, &mut Cx3d<'_>) -> SceneView<S>` during
/// [`SceneReconciler::reconcile_with`].
///
/// Provides logical viewport sizing, elapsed animation clock (`cx.time()`), `O(1)` content-addressed
/// and key-memoized [`Texture2D`] / [`MeshData`] registration, hover state queries, and 3D-to-2D
/// [`AnchorProjection`] lookups.
pub struct Cx3d<'a> {
    scene: &'a mut Scene,
    camera: Camera,
    viewport_size: Vec2,
    elapsed_time: f32,
    time_requested: Cell<bool>,
    textures_by_content_id: &'a mut HashMap<u64, TextureId>,
    memo_textures: &'a mut HashMap<Key3d, TextureId>,
    memo_meshes: &'a mut HashMap<Key3d, Arc<MeshData>>,
    memo_environments: &'a mut HashMap<Key3d, EnvironmentMap>,
    key_to_node: &'a HashMap<Key3d, NodeId>,
    hovered_key: Option<&'a Key3d>,
    hovered_chain: &'a [Key3d],
}

impl fmt::Debug for Cx3d<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Cx3d")
            .field("viewport_size", &self.viewport_size)
            .field("elapsed_time", &self.elapsed_time)
            .field("hovered_key", &self.hovered_key)
            .finish()
    }
}

impl Cx3d<'_> {
    /// Current logical viewport `[width, height]` in pixels.
    #[inline]
    pub fn viewport_size(&self) -> Vec2 {
        self.viewport_size
    }

    /// Logical viewport aspect ratio (`width.max(1.0) / height.max(1.0)`).
    #[inline]
    pub fn aspect(&self) -> f32 {
        self.viewport_size.x.max(1.0) / self.viewport_size.y.max(1.0)
    }

    /// Elapsed animation clock in seconds managed by the owning [`SceneReconciler`].
    ///
    /// Reading `cx.time()` marks this view frame as continuously animated
    /// ([`SceneReconciler::uses_continuous_time`]), allowing UI compositors such as `relic-rune`
    /// to keep their display link active at `60–120 FPS` automatically while idle scenes that do
    /// not call `cx.time()` rest at `0%` GPU usage.
    #[inline]
    pub fn time(&self) -> f32 {
        self.time_requested.set(true);
        self.elapsed_time
    }

    /// Registers `tex` in the reconciler's [`Scene`], deduplicating by [`Texture2D::content_id`] in
    /// `O(1)` so repeated frames reuse the same [`TextureId`] without duplicating texture slots.
    pub fn texture(&mut self, tex: &Texture2D) -> TextureId {
        let cid = tex.content_id();
        if let Some(&id) = self.textures_by_content_id.get(&cid) {
            return id;
        }
        let id = self.scene.add_texture(tex.clone());
        self.textures_by_content_id.insert(cid, id);
        id
    }

    /// Memoizes procedural or loaded [`Texture2D`] construction by [`Key3d`].
    ///
    /// `init` runs **only once** on the first frame `key` is requested; every subsequent frame
    /// returns the cached [`TextureId`] in `O(1)` without invoking `init`.
    pub fn texture_with(
        &mut self,
        key: impl Into<Key3d>,
        init: impl FnOnce() -> Texture2D,
    ) -> TextureId {
        let key = key.into();
        if let Some(&id) = self.memo_textures.get(&key) {
            return id;
        }
        let tex = init();
        let id = self.texture(&tex);
        self.memo_textures.insert(key, id);
        id
    }

    /// Memoizes custom procedural or loaded [`MeshData`] construction by [`Key3d`].
    ///
    /// `init` runs **only once** on the first frame `key` is requested, and the returned
    /// [`Arc<MeshData>`] preserves an identical [`Arc::as_ptr`] across frames so `relic-render`'s
    /// GPU vertex buffer cache stays hot with zero re-uploads.
    pub fn mesh_with(
        &mut self,
        key: impl Into<Key3d>,
        init: impl FnOnce() -> MeshData,
    ) -> Arc<MeshData> {
        let key = key.into();
        if let Some(existing) = self.memo_meshes.get(&key) {
            return Arc::clone(existing);
        }
        let arc = Arc::new(init());
        self.memo_meshes.insert(key, Arc::clone(&arc));
        arc
    }

    /// Memoizes procedural or loaded HDR [`EnvironmentMap`] construction by [`Key3d`] so GPU IBL
    /// convolution caches remain hot across frames.
    pub fn environment_with(
        &mut self,
        key: impl Into<Key3d>,
        init: impl FnOnce() -> EnvironmentMap,
    ) -> EnvironmentMap {
        let key = key.into();
        if let Some(existing) = self.memo_environments.get(&key) {
            return existing.clone();
        }
        let env = init();
        self.memo_environments.insert(key, env.clone());
        env
    }

    /// Projects `local_offset` in `key`'s local coordinate space into 2D logical `[x, y]` viewport
    /// coordinates using the latest reconciled scene, active camera, and viewport dimensions.
    ///
    /// Returns `None` if `key` has not been reconciled yet or if the projected point lies behind
    /// the camera / outside the `0.0..=1.0` clip depth range.
    pub fn anchor(&self, key: impl Into<Key3d>, local_offset: Vec3) -> Option<AnchorProjection> {
        let key = key.into();
        let &node = self.key_to_node.get(&key)?;
        self.scene.project_node_anchor(
            &self.camera,
            node,
            local_offset,
            self.viewport_size.x,
            self.viewport_size.y,
        )
    }

    /// Returns `true` if `key` (or a pickable descendant inside `key`'s [`group3d`] subtree) is
    /// currently hovered by the pointer.
    pub fn is_hovered(&self, key: impl Into<Key3d>) -> bool {
        let key = key.into();
        self.hovered_chain.contains(&key)
    }

    /// Declarative key of the leaf 3D node currently under the pointer, if any.
    #[inline]
    pub fn hovered_key(&self) -> Option<&Key3d> {
        self.hovered_key
    }
}

type HitCallback<S> = Rc<dyn Fn(&mut S, HitEvent)>;
type LeaveCallback<S> = Rc<dyn Fn(&mut S)>;
type BackgroundClickCallback<S> = Rc<dyn Fn(&mut S, Ray)>;

struct NodeCallbacks<S> {
    on_click: Option<HitCallback<S>>,
    on_hover: Option<HitCallback<S>>,
    on_hover_enter: Option<HitCallback<S>>,
    on_hover_leave: Option<LeaveCallback<S>>,
}

impl<S> Default for NodeCallbacks<S> {
    fn default() -> Self {
        Self {
            on_click: None,
            on_hover: None,
            on_hover_enter: None,
            on_hover_leave: None,
        }
    }
}

#[derive(Clone, Debug)]
struct MeshPayload {
    geometry: Geometry,
    material: StandardMaterial,
    shader: Option<ShaderMaterial>,
    morph_targets: Arc<[MorphTarget]>,
    morph_weights: Vec<f32>,
}

#[derive(Clone, Debug)]
struct LodPayload {
    material: StandardMaterial,
    levels: Vec<(f32, Geometry)>,
    hysteresis: f32,
}

#[derive(Clone, Debug)]
enum NodePayload {
    Group,
    Mesh(Box<MeshPayload>),
    Lod(Box<LodPayload>),
    Sprite(Box<Sprite>),
    Lines(LineSegments),
    Points(Points),
    PointLight(PointLight),
    SpotLight(SpotLight),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReconciledKind {
    Group,
    Mesh,
    Lod,
    Sprite,
    Lines,
    Points,
    PointLight,
    SpotLight,
}

impl NodePayload {
    const fn kind(&self) -> ReconciledKind {
        match self {
            Self::Group => ReconciledKind::Group,
            Self::Mesh(_) => ReconciledKind::Mesh,
            Self::Lod(_) => ReconciledKind::Lod,
            Self::Sprite(_) => ReconciledKind::Sprite,
            Self::Lines(_) => ReconciledKind::Lines,
            Self::Points(_) => ReconciledKind::Points,
            Self::PointLight(_) => ReconciledKind::PointLight,
            Self::SpotLight(_) => ReconciledKind::SpotLight,
        }
    }
}

/// Declarative keyed 3D scene node constructed via [`group3d`], [`mesh3d`], [`shader_mesh3d`],
/// [`lod3d`], [`sprite3d`], [`lines3d`], [`points3d`], [`point_light3d`], or [`spot_light3d`].
pub struct Node3d<S = ()> {
    key: Key3d,
    name: Option<String>,
    transform: Transform,
    pickable: bool,
    cast_shadow: bool,
    receive_shadow: bool,
    frustum_culled: bool,
    outlined: bool,
    payload: NodePayload,
    children: Vec<Node3d<S>>,
    callbacks: NodeCallbacks<S>,
}

impl<S> fmt::Debug for Node3d<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Node3d")
            .field("key", &self.key)
            .field("name", &self.name)
            .field("transform", &self.transform)
            .field("pickable", &self.pickable)
            .field("cast_shadow", &self.cast_shadow)
            .field("receive_shadow", &self.receive_shadow)
            .field("frustum_culled", &self.frustum_culled)
            .field("outlined", &self.outlined)
            .field("kind", &self.payload.kind())
            .field("children_len", &self.children.len())
            .finish()
    }
}

impl<S> Node3d<S> {
    fn new(key: Key3d, payload: NodePayload) -> Self {
        Self {
            key,
            name: None,
            transform: Transform::IDENTITY,
            pickable: true,
            cast_shadow: true,
            receive_shadow: true,
            frustum_culled: true,
            outlined: false,
            payload,
            children: Vec::new(),
            callbacks: NodeCallbacks::default(),
        }
    }

    /// Stable identity key of this 3D view node.
    #[inline]
    pub fn key(&self) -> &Key3d {
        &self.key
    }

    /// Appends a child [`Node3d`] under this node's transform hierarchy.
    #[must_use]
    pub fn child(mut self, child: Node3d<S>) -> Self {
        self.children.push(child);
        self
    }

    /// Appends an iterator of child [`Node3d`]s under this node's transform hierarchy.
    #[must_use]
    pub fn children(mut self, children: impl IntoIterator<Item = Node3d<S>>) -> Self {
        self.children.extend(children);
        self
    }

    /// Attaches blend-shape [`MorphTarget`]s and blend `weights` when this node is a [`mesh3d`] or
    /// [`shader_mesh3d`].
    #[must_use]
    pub fn morph_targets(
        mut self,
        targets: impl Into<Arc<[MorphTarget]>>,
        weights: Vec<f32>,
    ) -> Self {
        if let NodePayload::Mesh(mesh) = &mut self.payload {
            mesh.morph_targets = targets.into();
            mesh.morph_weights = weights;
        }
        self
    }

    /// Updates blend-shape morph `weights` when this node is a [`mesh3d`] or [`shader_mesh3d`].
    #[must_use]
    pub fn morph_weights(mut self, weights: Vec<f32>) -> Self {
        if let NodePayload::Mesh(mesh) = &mut self.payload {
            mesh.morph_weights = weights;
        }
        self
    }

    /// Adds a distance detail tier (`min_distance >= 0.0`) when this node is a [`lod3d`].
    #[must_use]
    pub fn level(mut self, min_distance: f32, geometry: impl Into<Geometry>) -> Self {
        if let NodePayload::Lod(lod) = &mut self.payload {
            lod.levels.push((min_distance, geometry.into()));
        }
        self
    }

    /// Sets the switching distance deadband (`>= 0.0`) when this node is a [`lod3d`].
    #[must_use]
    pub fn hysteresis(mut self, deadband: f32) -> Self {
        if let NodePayload::Lod(lod) = &mut self.payload {
            lod.hysteresis = if deadband.is_finite() {
                deadband.max(0.0)
            } else {
                0.0
            };
        }
        self
    }

    /// Sets an explicit debug label on the reconciled [`crate::SceneNode`].
    #[must_use]
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Replaces the local [`Transform`] relative to this node's parent.
    #[must_use]
    pub fn transform(mut self, transform: Transform) -> Self {
        self.transform = transform;
        self
    }

    /// Sets the local 3D translation relative to this node's parent.
    #[must_use]
    pub fn position(mut self, position: Vec3) -> Self {
        self.transform.position = position;
        self
    }

    /// Sets the local `(x, y, z)` translation relative to this node's parent.
    #[must_use]
    pub fn xyz(mut self, x: f32, y: f32, z: f32) -> Self {
        self.transform.position = Vec3::new(x, y, z);
        self
    }

    /// Sets the local orientation quaternion relative to this node's parent.
    #[must_use]
    pub fn rotation(mut self, rotation: Quat) -> Self {
        self.transform.rotation = rotation;
        self
    }

    /// Sets the local rotation around `+X` in radians.
    #[must_use]
    pub fn rotation_x(mut self, rad: f32) -> Self {
        self.transform.rotation = Quat::from_rotation_x(rad);
        self
    }

    /// Sets the local rotation around `+Y` in radians.
    #[must_use]
    pub fn rotation_y(mut self, rad: f32) -> Self {
        self.transform.rotation = Quat::from_rotation_y(rad);
        self
    }

    /// Sets the local rotation around `+Z` in radians.
    #[must_use]
    pub fn rotation_z(mut self, rad: f32) -> Self {
        self.transform.rotation = Quat::from_rotation_z(rad);
        self
    }

    /// Sets the local orientation from intrinsic `(rx, ry, rz)` Euler angles in radians.
    #[must_use]
    pub fn rotation_euler(mut self, rx: f32, ry: f32, rz: f32) -> Self {
        self.transform.rotation = Quat::from_euler(EulerRot::XYZ, rx, ry, rz);
        self
    }

    /// Sets non-uniform local `(sx, sy, sz)` scale.
    #[must_use]
    pub fn scale(mut self, scale: Vec3) -> Self {
        self.transform.scale = scale;
        self
    }

    /// Sets uniform local scale `s` across all three axes.
    #[must_use]
    pub fn uniform_scale(mut self, s: f32) -> Self {
        self.transform.scale = Vec3::splat(s);
        self
    }

    /// Controls visibility of this node and its entire descendant subtree.
    #[must_use]
    pub fn visible(mut self, visible: bool) -> Self {
        self.transform.visible = visible;
        self
    }

    /// Controls whether [`Scene::pick`] and [`SceneReconciler`] pointer queries test this node.
    #[must_use]
    pub fn pickable(mut self, pickable: bool) -> Self {
        self.pickable = pickable;
        self
    }

    /// Controls whether this node casts shadows into shadow maps.
    #[must_use]
    pub fn cast_shadow(mut self, cast_shadow: bool) -> Self {
        self.cast_shadow = cast_shadow;
        self
    }

    /// Controls whether this node receives shadows from shadow-casting lights.
    #[must_use]
    pub fn receive_shadow(mut self, receive_shadow: bool) -> Self {
        self.receive_shadow = receive_shadow;
        self
    }

    /// Controls whether camera frustum culling may skip this node when offscreen.
    #[must_use]
    pub fn frustum_culled(mut self, frustum_culled: bool) -> Self {
        self.frustum_culled = frustum_culled;
        self
    }

    /// Marks or unmarks this node (and any mesh descendants if a group) for post-processing
    /// selection outline rendering.
    #[must_use]
    pub fn outlined(mut self, outlined: bool) -> Self {
        self.outlined = outlined;
        self
    }

    /// Registers a click callback invoked by [`SceneReconciler::click`] when this node (or a
    /// descendant without its own click handler) is clicked.
    #[must_use]
    pub fn on_click(mut self, handler: impl Fn(&mut S, HitEvent) + 'static) -> Self {
        self.callbacks.on_click = Some(Rc::new(handler));
        self
    }

    /// Registers a continuous hover callback invoked on [`SceneReconciler::pointer_move`] while
    /// this node (or a descendant without its own hover handler) is under the pointer.
    #[must_use]
    pub fn on_hover(mut self, handler: impl Fn(&mut S, HitEvent) + 'static) -> Self {
        self.callbacks.on_hover = Some(Rc::new(handler));
        self
    }

    /// Registers a callback invoked once when the pointer enters this node (or its subtree).
    #[must_use]
    pub fn on_hover_enter(mut self, handler: impl Fn(&mut S, HitEvent) + 'static) -> Self {
        self.callbacks.on_hover_enter = Some(Rc::new(handler));
        self
    }

    /// Registers a callback invoked once when the pointer leaves this node (and its subtree).
    #[must_use]
    pub fn on_hover_leave(mut self, handler: impl Fn(&mut S) + 'static) -> Self {
        self.callbacks.on_hover_leave = Some(Rc::new(handler));
        self
    }
}

/// Creates a declarative transform group node (`THREE.Group` analogue) identified by `key`.
pub fn group3d<S>(key: impl Into<Key3d>) -> Node3d<S> {
    Node3d::new(key.into(), NodePayload::Group)
}

/// Creates a declarative PBR-shaded 3D mesh node identified by `key`.
pub fn mesh3d<S>(
    key: impl Into<Key3d>,
    geometry: impl Into<Geometry>,
    material: impl Into<StandardMaterial>,
) -> Node3d<S> {
    Node3d::new(
        key.into(),
        NodePayload::Mesh(Box::new(MeshPayload {
            geometry: geometry.into(),
            material: material.into(),
            shader: None,
            morph_targets: Arc::from([]),
            morph_weights: Vec::new(),
        })),
    )
}

/// Creates a declarative custom-WGSL [`ShaderMaterial`] 3D mesh node identified by `key`.
pub fn shader_mesh3d<S>(
    key: impl Into<Key3d>,
    geometry: impl Into<Geometry>,
    shader: ShaderMaterial,
) -> Node3d<S> {
    Node3d::new(
        key.into(),
        NodePayload::Mesh(Box::new(MeshPayload {
            geometry: geometry.into(),
            material: StandardMaterial::default(),
            shader: Some(shader),
            morph_targets: Arc::from([]),
            morph_weights: Vec::new(),
        })),
    )
}

/// Creates a declarative discrete distance Level-of-Detail ([`Lod`]) node identified by `key`.
///
/// Chain [`.level(min_distance, geometry)`](Node3d::level) to populate its detail tiers.
pub fn lod3d<S>(key: impl Into<Key3d>, material: impl Into<StandardMaterial>) -> Node3d<S> {
    Node3d::new(
        key.into(),
        NodePayload::Lod(Box::new(LodPayload {
            material: material.into(),
            levels: Vec::new(),
            hysteresis: 0.0,
        })),
    )
}

/// Creates a declarative camera-facing [`Sprite`] billboard node identified by `key`, inheriting
/// `sprite.transform`, `sprite.pickable`, and `sprite.frustum_culled` as initial node settings.
pub fn sprite3d<S>(key: impl Into<Key3d>, sprite: Sprite) -> Node3d<S> {
    let transform = sprite.transform;
    let pickable = sprite.pickable;
    let frustum_culled = sprite.frustum_culled;
    let mut node = Node3d::new(key.into(), NodePayload::Sprite(Box::new(sprite)));
    node.transform = transform;
    node.pickable = pickable;
    node.frustum_culled = frustum_culled;
    node
}

/// Creates a declarative 3D [`LineSegments`] node identified by `key`, inheriting
/// `lines.transform` as its initial local transform.
pub fn lines3d<S>(key: impl Into<Key3d>, lines: LineSegments) -> Node3d<S> {
    let transform = lines.transform;
    let mut node = Node3d::new(key.into(), NodePayload::Lines(lines));
    node.transform = transform;
    node
}

/// Creates a declarative instanced 3D [`Points`] particle-cloud node identified by `key`,
/// inheriting `points.transform` as its initial local transform.
pub fn points3d<S>(key: impl Into<Key3d>, points: Points) -> Node3d<S> {
    let transform = points.transform;
    let mut node = Node3d::new(key.into(), NodePayload::Points(points));
    node.transform = transform;
    node
}

/// Creates a declarative [`PointLight`] node identified by `key`.
///
/// During reconciliation, `light.position` is transformed by any ancestor [`group3d`] (and local
/// node) world matrix, and hidden subtrees suppress the light automatically.
pub fn point_light3d<S>(key: impl Into<Key3d>, light: PointLight) -> Node3d<S> {
    Node3d::new(key.into(), NodePayload::PointLight(light))
}

/// Creates a declarative [`SpotLight`] node identified by `key`.
///
/// During reconciliation, `light.position` is transformed and `light.direction` is rotated by any
/// ancestor [`group3d`] (and local node) world matrix, and hidden subtrees suppress the light.
pub fn spot_light3d<S>(key: impl Into<Key3d>, light: SpotLight) -> Node3d<S> {
    Node3d::new(key.into(), NodePayload::SpotLight(light))
}

/// Ergonomic Rune-style alias for a declarative 3D scene element ([`Node3d`]).
pub type El3d<S = ()> = Node3d<S>;

/// Complete declarative description of a 3D [`Scene`] and [`CameraView`] for one frame,
/// constructed with [`scene3d`].
pub struct SceneView<S = ()> {
    background: [f32; 3],
    ambient_light: AmbientLight,
    hemisphere_light: Option<HemisphereLight>,
    directional_light: DirectionalLight,
    extra_directional_lights: Vec<DirectionalLight>,
    fog: Option<Fog>,
    environment: Option<EnvironmentConfig>,
    environment_intensity: f32,
    box_bevel: f32,
    explicit_time: Option<f32>,
    camera: CameraView,
    has_explicit_camera: bool,
    orbit: Option<OrbitSpec>,
    ribbons: Vec<RibbonCurve>,
    children: Vec<Node3d<S>>,
    on_background_click: Option<BackgroundClickCallback<S>>,
}

impl<S> fmt::Debug for SceneView<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SceneView")
            .field("background", &self.background)
            .field("camera", &self.camera)
            .field("orbit", &self.orbit)
            .field("time", &self.explicit_time)
            .field("ribbons_len", &self.ribbons.len())
            .field("children_len", &self.children.len())
            .finish()
    }
}

impl<S> Default for SceneView<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S> SceneView<S> {
    /// Creates an empty declarative scene view matching [`Scene::new`] studio defaults.
    pub fn new() -> Self {
        Self {
            background: srgb_to_linear(hex_rgb(0x07080b)),
            ambient_light: AmbientLight::default(),
            hemisphere_light: None,
            directional_light: DirectionalLight::default(),
            extra_directional_lights: Vec::new(),
            fog: None,
            environment: None,
            environment_intensity: 1.0,
            box_bevel: 0.14,
            explicit_time: None,
            camera: CameraView::default(),
            has_explicit_camera: false,
            orbit: None,
            ribbons: Vec::new(),
            children: Vec::new(),
            on_background_click: None,
        }
    }

    /// Sets the background clear color from an sRGB `0xRRGGBB` hex literal.
    #[must_use]
    pub fn background(mut self, hex_srgb: u32) -> Self {
        self.background = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Sets an already-linear RGB background clear color.
    #[must_use]
    pub fn background_linear(mut self, linear_rgb: [f32; 3]) -> Self {
        self.background = linear_rgb;
        self
    }

    /// Sets the uniform [`AmbientLight`].
    #[must_use]
    pub fn ambient_light(mut self, light: AmbientLight) -> Self {
        self.ambient_light = light;
        self
    }

    /// Sets the two-color sky/ground [`HemisphereLight`].
    #[must_use]
    pub fn hemisphere_light(mut self, light: HemisphereLight) -> Self {
        self.hemisphere_light = Some(light);
        self
    }

    /// Sets the primary [`DirectionalLight`].
    #[must_use]
    pub fn directional_light(mut self, light: DirectionalLight) -> Self {
        self.directional_light = light;
        self
    }

    /// Appends an additional secondary [`DirectionalLight`].
    #[must_use]
    pub fn extra_directional_light(mut self, light: DirectionalLight) -> Self {
        self.extra_directional_lights.push(light);
        self
    }

    /// Configures linear distance [`Fog`].
    #[must_use]
    pub fn fog(mut self, fog: Fog) -> Self {
        self.fog = Some(fog);
        self
    }

    /// Configures an HDR equirectangular [`EnvironmentConfig`] (or [`EnvironmentMap`]) for IBL
    /// reflections and skybox rendering.
    #[must_use]
    pub fn environment(mut self, env: impl Into<EnvironmentConfig>) -> Self {
        self.environment = Some(env.into());
        self
    }

    /// Configures one of Relic's memoized procedural HDR [`EnvPreset`]s (`StudioSoftbox`, `Sunset`,
    /// or `Nebula`) for instant Image-Based Lighting and HDR skybox reflections.
    #[must_use]
    pub fn environment_preset(mut self, preset: EnvPreset) -> Self {
        let prev_blur = self.environment.as_ref().map(|e| e.background_blur);
        let mut cfg = preset.config();
        if let Some(blur) = prev_blur {
            cfg = cfg.with_background_blur(blur);
        }
        self.environment = Some(cfg);
        self
    }

    /// Adjusts the HDR skybox mip blur factor (`0.0..=1.0`) when an [`EnvironmentConfig`] or
    /// [`EnvPreset`] is configured.
    #[must_use]
    pub fn skybox_blur(mut self, blur: f32) -> Self {
        if let Some(cfg) = &mut self.environment {
            cfg.background_blur = if blur.is_finite() {
                blur.clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
        self
    }

    /// Sets studio specular / environment reflection multiplier (`1.0` = default).
    #[must_use]
    pub fn environment_intensity(mut self, intensity: f32) -> Self {
        self.environment_intensity = if intensity.is_finite() {
            intensity.max(0.0)
        } else {
            1.0
        };
        self
    }

    /// Sets box-edge bevel highlight strength (`0.0` disables; default `0.14`).
    #[must_use]
    pub fn box_bevel(mut self, bevel: f32) -> Self {
        self.box_bevel = if bevel.is_finite() {
            bevel.max(0.0)
        } else {
            0.0
        };
        self
    }

    /// Sets the animation clock in seconds forwarded to shaders and ribbons, overriding the
    /// reconciler's automatic elapsed clock.
    #[must_use]
    pub fn time(mut self, time: f32) -> Self {
        self.explicit_time = Some(if time.is_finite() { time } else { 0.0 });
        self
    }

    /// Sets an explicit [`Camera`] (or [`PerspectiveCamera`] / [`OrthographicCamera`]).
    #[must_use]
    pub fn camera(mut self, camera: impl Into<Camera>) -> Self {
        self.camera = CameraView::Explicit(camera.into());
        self.has_explicit_camera = true;
        self
    }

    /// Sets a viewport-aspect-aware [`CameraView`].
    #[must_use]
    pub fn camera_view(mut self, camera_view: CameraView) -> Self {
        self.camera = camera_view;
        self.has_explicit_camera = true;
        self
    }

    /// Configures an auto-aspect perspective look-at camera (`up = Vec3::Y`, `near = 0.1`,
    /// `far = 100.0`).
    #[must_use]
    pub fn perspective_look_at(mut self, eye: Vec3, target: Vec3, fov_y: f32) -> Self {
        self.camera = CameraView::perspective_look_at(eye, target, fov_y);
        self.has_explicit_camera = true;
        self
    }

    /// Configures an auto-aspect orthographic look-at camera (`up = Vec3::Y`, `near = 0.1`,
    /// `far = 100.0`).
    #[must_use]
    pub fn orthographic_look_at(mut self, eye: Vec3, target: Vec3, half_height: f32) -> Self {
        self.camera = CameraView::orthographic_look_at(eye, target, half_height);
        self.has_explicit_camera = true;
        self
    }

    /// Configures an interactive damped orbit camera framing `target` at `distance` world units.
    ///
    /// When no explicit camera has been set on this [`SceneView`], this also configures an
    /// auto-aspect perspective fallback camera matching [`OrbitSpec::new(target, distance)`].
    #[must_use]
    pub fn orbit(self, target: Vec3, distance: f32) -> Self {
        self.orbit_with(OrbitSpec::new(target, distance))
    }

    /// Configures an interactive damped orbit camera with custom initial [`OrbitSpec`] parameters.
    #[must_use]
    pub fn orbit_with(mut self, spec: OrbitSpec) -> Self {
        self.orbit = Some(spec);
        if !self.has_explicit_camera {
            self.camera = spec.to_camera_view();
        }
        self
    }

    /// Declarative [`OrbitSpec`] configured on this view, if any.
    #[inline]
    pub fn orbit_spec(&self) -> Option<OrbitSpec> {
        self.orbit
    }

    /// Returns `true` if an explicit camera (`camera`, `camera_view`, `perspective_look_at`, or
    /// `orthographic_look_at`) was set on this view.
    #[inline]
    pub fn has_explicit_camera(&self) -> bool {
        self.has_explicit_camera
    }

    /// Appends a glowing 3D [`RibbonCurve`].
    #[must_use]
    pub fn ribbon(mut self, ribbon: RibbonCurve) -> Self {
        self.ribbons.push(ribbon);
        self
    }

    /// Appends an iterator of 3D [`RibbonCurve`]s.
    #[must_use]
    pub fn ribbons(mut self, ribbons: impl IntoIterator<Item = RibbonCurve>) -> Self {
        self.ribbons.extend(ribbons);
        self
    }

    /// Appends a root [`Node3d`] to the scene hierarchy.
    #[must_use]
    pub fn child(mut self, child: Node3d<S>) -> Self {
        self.children.push(child);
        self
    }

    /// Appends an iterator of root [`Node3d`]s to the scene hierarchy.
    #[must_use]
    pub fn children(mut self, children: impl IntoIterator<Item = Node3d<S>>) -> Self {
        self.children.extend(children);
        self
    }

    /// Registers a callback fired by [`SceneReconciler::click`] when a click ray misses all
    /// visible, pickable 3D objects in the scene.
    #[must_use]
    pub fn on_background_click(mut self, handler: impl Fn(&mut S, Ray) + 'static) -> Self {
        self.on_background_click = Some(Rc::new(handler));
        self
    }
}

/// Creates a new declarative [`SceneView`] with Relic's default studio lighting and background.
#[inline]
pub fn scene3d<S>() -> SceneView<S> {
    SceneView::new()
}

#[derive(Clone, Copy)]
struct NodeAttrs {
    transform: Transform,
    pickable: bool,
    cast_shadow: bool,
    receive_shadow: bool,
    frustum_culled: bool,
}

struct ReconciledRecord<S> {
    node: NodeId,
    kind: ReconciledKind,
    parent_key: Option<Key3d>,
    seen_frame: u64,
    callbacks: NodeCallbacks<S>,
}

/// Stateful reconciler maintaining a persistent [`Scene`], memoized [`Texture2D`] / [`MeshData`]
/// caches, stable `Key3d ↔ NodeId` bindings, active [`Camera`], and pointer hover/click state
/// across declarative [`SceneView`] frames.
pub struct SceneReconciler<S = ()> {
    scene: Scene,
    camera_view: CameraView,
    camera: Camera,
    camera_override: Option<Camera>,
    orbit_spec: Option<OrbitSpec>,
    has_explicit_camera: bool,
    viewport_size: Vec2,
    elapsed_time: f32,
    used_time_last_reconcile: bool,
    textures_by_content_id: HashMap<u64, TextureId>,
    memo_textures: HashMap<Key3d, TextureId>,
    memo_meshes: HashMap<Key3d, Arc<MeshData>>,
    memo_environments: HashMap<Key3d, EnvironmentMap>,
    records: HashMap<Key3d, ReconciledRecord<S>>,
    key_to_node: HashMap<Key3d, NodeId>,
    node_to_key: HashMap<NodeId, Key3d>,
    hovered_key: Option<Key3d>,
    hovered_chain: Vec<Key3d>,
    on_background_click: Option<BackgroundClickCallback<S>>,
    reconcile_frame: u64,
}

impl<S> fmt::Debug for SceneReconciler<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SceneReconciler")
            .field("viewport_size", &self.viewport_size)
            .field("camera", &self.camera)
            .field("node_count", &self.records.len())
            .field("hovered_key", &self.hovered_key)
            .field("reconcile_frame", &self.reconcile_frame)
            .finish()
    }
}

impl<S> Default for SceneReconciler<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S> SceneReconciler<S> {
    /// Creates a new reconciler owning an empty [`Scene`] at a `1280 × 720` default logical
    /// viewport size.
    pub fn new() -> Self {
        let viewport_size = Vec2::new(DEFAULT_VIEWPORT_WIDTH, DEFAULT_VIEWPORT_HEIGHT);
        let camera_view = CameraView::default();
        let aspect = viewport_size.x / viewport_size.y;
        let camera = camera_view.resolve(aspect);
        Self {
            scene: Scene::new(),
            camera_view,
            camera,
            camera_override: None,
            orbit_spec: None,
            has_explicit_camera: false,
            viewport_size,
            elapsed_time: 0.0,
            used_time_last_reconcile: false,
            textures_by_content_id: HashMap::new(),
            memo_textures: HashMap::new(),
            memo_meshes: HashMap::new(),
            memo_environments: HashMap::new(),
            records: HashMap::new(),
            key_to_node: HashMap::new(),
            node_to_key: HashMap::new(),
            hovered_key: None,
            hovered_chain: Vec::new(),
            on_background_click: None,
            reconcile_frame: 0,
        }
    }

    /// Updates the logical `[width, height]` viewport size in pixels (clamped to `>= 1.0`) and
    /// re-resolves the active [`Camera`] aspect ratio when no external camera override is active.
    pub fn set_viewport_size(&mut self, width: f32, height: f32) {
        let w = if width.is_finite() {
            width.max(1.0)
        } else {
            DEFAULT_VIEWPORT_WIDTH
        };
        let h = if height.is_finite() {
            height.max(1.0)
        } else {
            DEFAULT_VIEWPORT_HEIGHT
        };
        self.viewport_size = Vec2::new(w, h);
        if let Some(over) = self.camera_override {
            self.camera = over;
        } else {
            self.camera = self.camera_view.resolve(self.aspect());
        }
    }

    /// Advances the reconciler's elapsed animation clock by `dt` seconds (clamping negative or
    /// non-finite deltas to `0.0`).
    #[inline]
    pub fn advance_time(&mut self, dt: f32) {
        if dt.is_finite() && dt > 0.0 {
            self.elapsed_time += dt;
        }
    }

    /// Sets the reconciler's elapsed animation clock in seconds.
    #[inline]
    pub fn set_time(&mut self, time: f32) {
        self.elapsed_time = if time.is_finite() { time } else { 0.0 };
    }

    /// Current elapsed animation clock in seconds.
    #[inline]
    pub fn time(&self) -> f32 {
        self.elapsed_time
    }

    /// Returns `true` if the most recent [`Self::reconcile_with`] build called [`Cx3d::time`].
    #[inline]
    pub fn uses_continuous_time(&self) -> bool {
        self.used_time_last_reconcile
    }

    /// Overrides the active [`Camera`] (for example from a UI host's damped orbit `SpringCamera`)
    /// so subsequent [`Self::pointer_move`], [`Self::click`], [`Self::project_anchor`], and render
    /// queries all share the exact interactive camera.
    #[inline]
    pub fn set_camera_override(&mut self, camera: Option<Camera>) {
        self.camera_override = camera;
        self.camera = camera.unwrap_or_else(|| self.camera_view.resolve(self.aspect()));
    }

    /// Latest [`OrbitSpec`] declared on the reconciled [`SceneView`], if any.
    #[inline]
    pub fn orbit_spec(&self) -> Option<OrbitSpec> {
        self.orbit_spec
    }

    /// Returns `true` if the latest reconciled [`SceneView`] set an explicit camera.
    #[inline]
    pub fn has_explicit_camera(&self) -> bool {
        self.has_explicit_camera
    }

    /// Current logical `[width, height]` viewport dimensions in pixels.
    #[inline]
    pub fn viewport_size(&self) -> Vec2 {
        self.viewport_size
    }

    /// Current logical viewport aspect ratio (`width.max(1.0) / height.max(1.0)`).
    #[inline]
    pub fn aspect(&self) -> f32 {
        self.viewport_size.x.max(1.0) / self.viewport_size.y.max(1.0)
    }

    /// Builds a [`SceneView`] via `build(state, &mut cx)` and reconciles it into [`Self::scene`],
    /// returning the updated `(&Scene, Camera)` pair ready for rendering.
    pub fn reconcile_with(
        &mut self,
        state: &S,
        build: impl FnOnce(&S, &mut Cx3d<'_>) -> SceneView<S>,
    ) -> (&Scene, Camera) {
        let (view, used_time) = {
            let mut cx = Cx3d {
                scene: &mut self.scene,
                camera: self.camera,
                viewport_size: self.viewport_size,
                elapsed_time: self.elapsed_time,
                time_requested: Cell::new(false),
                textures_by_content_id: &mut self.textures_by_content_id,
                memo_textures: &mut self.memo_textures,
                memo_meshes: &mut self.memo_meshes,
                memo_environments: &mut self.memo_environments,
                key_to_node: &self.key_to_node,
                hovered_key: self.hovered_key.as_ref(),
                hovered_chain: &self.hovered_chain,
            };
            let built = build(state, &mut cx);
            (built, cx.time_requested.get())
        };
        self.used_time_last_reconcile = used_time;
        self.reconcile_inner(view)
    }

    /// Reconciles an already-built [`SceneView`] into [`Self::scene`], preserving [`NodeId`]s for
    /// matching keys, removing unreferenced nodes, transforming hierarchical lights, and resolving
    /// [`Self::camera`].
    pub fn reconcile(&mut self, view: SceneView<S>) -> (&Scene, Camera) {
        self.used_time_last_reconcile = false;
        self.reconcile_inner(view)
    }

    fn reconcile_inner(&mut self, view: SceneView<S>) -> (&Scene, Camera) {
        self.reconcile_frame = self.reconcile_frame.wrapping_add(1).max(1);
        let frame = self.reconcile_frame;

        self.scene.background = view.background;
        self.scene.ambient_light = view.ambient_light;
        self.scene.hemisphere_light = view.hemisphere_light;
        self.scene.directional_light = view.directional_light;
        self.scene.fog = view.fog;
        self.scene.environment = view.environment;
        self.scene.environment_intensity = view.environment_intensity;
        self.scene.box_bevel = view.box_bevel;
        self.scene.time = view.explicit_time.unwrap_or(self.elapsed_time);

        self.scene.clear_extra_lights();
        for light in view.extra_directional_lights {
            self.scene.add_directional_light(light);
        }

        self.scene.clear_ribbons();
        for ribbon in view.ribbons {
            self.scene.add_ribbon(ribbon);
        }

        self.on_background_click = view.on_background_click;
        self.orbit_spec = view.orbit;
        self.has_explicit_camera = view.has_explicit_camera;
        self.camera_view = view.camera;
        self.camera = match self.camera_override {
            Some(over) if !view.has_explicit_camera => over,
            _ => self.camera_view.resolve(self.aspect()),
        };

        let mut outlined = Vec::new();
        for child in view.children {
            self.reconcile_node(child, None, None, frame, &mut outlined);
        }

        // Remove every node whose key did not appear in this frame's SceneView.
        let mut stale_nodes = Vec::new();
        self.records.retain(|key, rec| {
            let keep = rec.seen_frame == frame;
            if !keep {
                stale_nodes.push((key.clone(), rec.node));
            }
            keep
        });
        for (key, node) in stale_nodes {
            self.key_to_node.remove(&key);
            self.node_to_key.remove(&node);
            self.scene.remove_node(node);
        }

        self.scene.set_outlined_nodes(outlined);

        // Keep hovered ancestor chain aligned with the reconciled hierarchy (or clear if despawned).
        if let Some(hk) = self.hovered_key.clone() {
            if self.records.contains_key(&hk) {
                self.hovered_chain = self.ancestor_chain(&hk);
            } else {
                self.hovered_key = None;
                self.hovered_chain.clear();
            }
        }

        (&self.scene, self.camera)
    }

    fn reconcile_node(
        &mut self,
        node3d: Node3d<S>,
        parent_node: Option<NodeId>,
        parent_key: Option<&Key3d>,
        frame: u64,
        outlined: &mut Vec<NodeId>,
    ) {
        let desired_kind = node3d.payload.kind();
        let label_cow = match &node3d.name {
            Some(explicit) => Cow::Borrowed(explicit.as_str()),
            None => node3d.key.default_label(),
        };

        let existing = self.records.get(&node3d.key).map(|r| (r.node, r.kind));
        let can_reuse = existing.is_some_and(|(existing_node, existing_kind)| {
            existing_kind == desired_kind
                && self
                    .scene
                    .graph_mut()
                    .set_parent(existing_node, parent_node)
        });

        let attrs = NodeAttrs {
            transform: node3d.transform,
            pickable: node3d.pickable,
            cast_shadow: node3d.cast_shadow,
            receive_shadow: node3d.receive_shadow,
            frustum_culled: node3d.frustum_culled,
        };

        let node_id = if let (true, Some((existing_node, _))) = (can_reuse, existing) {
            self.scene
                .graph_mut()
                .set_name(existing_node, label_cow.as_ref());
            if let Some(t) = self.scene.transform_mut(existing_node) {
                *t = attrs.transform;
            }
            self.update_existing_payload(existing_node, &label_cow, attrs, node3d.payload);
            existing_node
        } else {
            if let Some((old_node, _)) = existing {
                self.node_to_key.remove(&old_node);
                self.scene.remove_node(old_node);
            }
            let created = self.create_node_with_payload(
                parent_node,
                label_cow.into_owned(),
                attrs,
                node3d.payload,
            );
            self.key_to_node.insert(node3d.key.clone(), created);
            self.node_to_key.insert(created, node3d.key.clone());
            created
        };

        if node3d.outlined {
            outlined.push(node_id);
        }

        let key = node3d.key;
        self.records.insert(
            key.clone(),
            ReconciledRecord {
                node: node_id,
                kind: desired_kind,
                parent_key: parent_key.cloned(),
                seen_frame: frame,
                callbacks: node3d.callbacks,
            },
        );

        for child in node3d.children {
            self.reconcile_node(child, Some(node_id), Some(&key), frame, outlined);
        }
    }

    fn update_existing_payload(
        &mut self,
        node_id: NodeId,
        label: &str,
        attrs: NodeAttrs,
        payload: NodePayload,
    ) {
        match payload {
            NodePayload::Group => {}
            NodePayload::Mesh(mp) => {
                let mesh = Mesh {
                    name: String::new(),
                    geometry: mp.geometry,
                    material: mp.material,
                    shader: mp.shader,
                    morph_targets: mp.morph_targets,
                    morph_weights: mp.morph_weights,
                    transform: attrs.transform,
                    pickable: attrs.pickable,
                    cast_shadow: attrs.cast_shadow,
                    receive_shadow: attrs.receive_shadow,
                    frustum_culled: attrs.frustum_culled,
                };
                self.scene.update_mesh_on_node(node_id, mesh);
            }
            NodePayload::Lod(lp) => {
                let mut lod = Lod::new(lp.material)
                    .with_name(label)
                    .with_transform(attrs.transform)
                    .with_hysteresis(lp.hysteresis)
                    .with_pickable(attrs.pickable)
                    .with_cast_shadow(attrs.cast_shadow)
                    .with_receive_shadow(attrs.receive_shadow)
                    .with_frustum_culled(attrs.frustum_culled);
                for (min_dist, geom) in lp.levels {
                    lod.push_level(min_dist, geom);
                }
                if let Some(entry) = self.scene.lod_mut(node_id) {
                    *entry = lod.into_entry(node_id);
                }
            }
            NodePayload::Sprite(sprite) => {
                if let Some(entry) = self.scene.sprite_mut(node_id) {
                    *entry = SpriteEntry {
                        node: node_id,
                        size: sprite.size,
                        color: sprite.color,
                        texture: sprite.texture,
                        uv_rect: sprite.uv_rect,
                        rotation_2d: sprite.rotation_2d,
                        blend_mode: sprite.blend_mode,
                        depth_write: sprite.depth_write,
                        cylindrical: sprite.cylindrical,
                        pickable: attrs.pickable,
                        frustum_culled: attrs.frustum_culled,
                    };
                }
            }
            NodePayload::Lines(mut lines) => {
                let even_len = lines.vertices.len() & !1;
                lines.vertices.truncate(even_len);
                if let Some(entry) = self.scene.lines_mut(node_id) {
                    entry.vertices = lines.vertices;
                    entry.blend_mode = lines.blend_mode;
                    entry.depth_write = lines.depth_write;
                }
            }
            NodePayload::Points(points) => {
                if let Some(entry) = self.scene.points_mut(node_id) {
                    entry.positions = points.positions;
                    entry.colors = points.colors;
                    entry.sizes = points.sizes;
                    entry.material = points.material;
                }
            }
            NodePayload::PointLight(light) => {
                self.emit_world_point_light(node_id, light);
            }
            NodePayload::SpotLight(light) => {
                self.emit_world_spot_light(node_id, light);
            }
        }
    }

    fn create_node_with_payload(
        &mut self,
        parent: Option<NodeId>,
        name: String,
        attrs: NodeAttrs,
        payload: NodePayload,
    ) -> NodeId {
        match payload {
            NodePayload::Group => match parent {
                Some(p) => self.scene.add_group_to(p, name, attrs.transform),
                None => self.scene.add_group(name, attrs.transform),
            },
            NodePayload::Mesh(mp) => {
                let mesh = Mesh {
                    name,
                    geometry: mp.geometry,
                    material: mp.material,
                    shader: mp.shader,
                    morph_targets: mp.morph_targets,
                    morph_weights: mp.morph_weights,
                    transform: attrs.transform,
                    pickable: attrs.pickable,
                    cast_shadow: attrs.cast_shadow,
                    receive_shadow: attrs.receive_shadow,
                    frustum_culled: attrs.frustum_culled,
                };
                match parent {
                    Some(p) => self.scene.add_mesh_to(p, mesh),
                    None => self.scene.add_mesh(mesh),
                }
            }
            NodePayload::Lod(lp) => {
                let mut lod = Lod::new(lp.material)
                    .with_name(name)
                    .with_transform(attrs.transform)
                    .with_hysteresis(lp.hysteresis)
                    .with_pickable(attrs.pickable)
                    .with_cast_shadow(attrs.cast_shadow)
                    .with_receive_shadow(attrs.receive_shadow)
                    .with_frustum_culled(attrs.frustum_culled);
                for (min_dist, geom) in lp.levels {
                    lod.push_level(min_dist, geom);
                }
                match parent {
                    Some(p) => self.scene.add_lod_to(p, lod),
                    None => self.scene.add_lod(lod),
                }
            }
            NodePayload::Sprite(mut sprite) => {
                sprite.name = name;
                sprite.transform = attrs.transform;
                sprite.pickable = attrs.pickable;
                sprite.frustum_culled = attrs.frustum_culled;
                match parent {
                    Some(p) => self.scene.add_sprite_to(p, *sprite),
                    None => self.scene.add_sprite(*sprite),
                }
            }
            NodePayload::Lines(mut lines) => {
                lines.name = name;
                lines.transform = attrs.transform;
                match parent {
                    Some(p) => self.scene.add_lines_to(p, lines),
                    None => self.scene.add_lines(lines),
                }
            }
            NodePayload::Points(mut points) => {
                points.name = name;
                points.transform = attrs.transform;
                match parent {
                    Some(p) => self.scene.add_points_to(p, points),
                    None => self.scene.add_points(points),
                }
            }
            NodePayload::PointLight(light) => {
                let node_id = match parent {
                    Some(p) => self.scene.add_group_to(p, name, attrs.transform),
                    None => self.scene.add_group(name, attrs.transform),
                };
                self.emit_world_point_light(node_id, light);
                node_id
            }
            NodePayload::SpotLight(light) => {
                let node_id = match parent {
                    Some(p) => self.scene.add_group_to(p, name, attrs.transform),
                    None => self.scene.add_group(name, attrs.transform),
                };
                self.emit_world_spot_light(node_id, light);
                node_id
            }
        }
    }

    fn emit_world_point_light(&mut self, node_id: NodeId, mut light: PointLight) {
        if !self.scene.graph().world_visible(node_id) {
            return;
        }
        let world = self.scene.world_matrix(node_id);
        light.position = world.transform_point3(light.position);
        self.scene.add_point_light(light);
    }

    fn emit_world_spot_light(&mut self, node_id: NodeId, mut light: SpotLight) {
        if !self.scene.graph().world_visible(node_id) {
            return;
        }
        let world = self.scene.world_matrix(node_id);
        light.position = world.transform_point3(light.position);
        let transformed_dir = world.transform_vector3(light.direction);
        light.direction = if transformed_dir.length_squared() > 1e-12 {
            transformed_dir.normalize()
        } else {
            let (_, rot, _) = world.to_scale_rotation_translation();
            (rot * light.direction).normalize_or(light.direction)
        };
        self.scene.add_spot_light(light);
    }

    fn ancestor_chain(&self, start: &Key3d) -> Vec<Key3d> {
        let mut chain = Vec::new();
        let max_depth = self.records.len().saturating_add(1);
        let mut current = Some(start.clone());
        while let Some(key) = current {
            if chain.len() >= max_depth {
                break;
            }
            let next = self.records.get(&key).and_then(|r| r.parent_key.clone());
            chain.push(key);
            current = next;
        }
        chain
    }

    /// Underlying reconciled [`Scene`].
    #[inline]
    pub fn scene(&self) -> &Scene {
        &self.scene
    }

    /// Mutable access to the underlying [`Scene`] (for imperative overlays such as
    /// [`crate::TransformControls::sync_to_scene`] or [`crate::AnimationMixer::update`]).
    #[inline]
    pub fn scene_mut(&mut self) -> &mut Scene {
        &mut self.scene
    }

    /// Active [`Camera`] resolved during the most recent reconciliation or viewport resize.
    #[inline]
    pub fn camera(&self) -> Camera {
        self.camera
    }

    /// Looks up the current [`NodeId`] bound to `key`, if present in the latest reconciled view.
    #[inline]
    pub fn node_id(&self, key: &Key3d) -> Option<NodeId> {
        self.key_to_node.get(key).copied()
    }

    /// Looks up the [`Key3d`] bound to `node`, if `node` belongs to the latest reconciled view.
    #[inline]
    pub fn key_of(&self, node: NodeId) -> Option<&Key3d> {
        self.node_to_key.get(&node)
    }

    /// Declarative key of the leaf 3D node currently hovered by the pointer, if any.
    #[inline]
    pub fn hovered_key(&self) -> Option<&Key3d> {
        self.hovered_key.as_ref()
    }

    /// Returns `true` if `key` (or a pickable descendant inside `key`'s [`group3d`] subtree) is
    /// currently hovered by the pointer.
    #[inline]
    pub fn is_hovered(&self, key: impl Into<Key3d>) -> bool {
        let key = key.into();
        self.hovered_chain.contains(&key)
    }

    /// Leaf-to-root chain of declarative keys currently hovered by the pointer (empty when no 3D
    /// object is hovered).
    #[inline]
    pub fn hovered_chain(&self) -> &[Key3d] {
        &self.hovered_chain
    }

    /// Current `Key3d -> NodeId` lookup table from the latest reconciled [`SceneView`].
    #[inline]
    pub fn key_map(&self) -> &HashMap<Key3d, NodeId> {
        &self.key_to_node
    }

    /// Projects `local_offset` in `key`'s local coordinate space into 2D logical `[x, y]` viewport
    /// pixels using [`Self::scene`], [`Self::camera`], and [`Self::viewport_size`].
    pub fn project_anchor(
        &self,
        key: impl Into<Key3d>,
        local_offset: Vec3,
    ) -> Option<AnchorProjection> {
        let key = key.into();
        let node = self.node_id(&key)?;
        self.scene.project_node_anchor(
            &self.camera,
            node,
            local_offset,
            self.viewport_size.x,
            self.viewport_size.y,
        )
    }

    /// Raycasts [`Self::scene`] at logical viewport coordinates `(x, y)`, updating hover state,
    /// firing [`Node3d::on_hover_leave`] / [`Node3d::on_hover_enter`] across entered and exited
    /// subtrees, and firing [`Node3d::on_hover`] on the nearest interactive target.
    ///
    /// Returns the hovered leaf [`Key3d`], or `None` when `(x, y)` misses all pickable 3D objects.
    pub fn pointer_move(&mut self, state: &mut S, x: f32, y: f32) -> Option<Key3d> {
        let vp = self.viewport_size;
        let pointer = Vec2::new(x, y);
        let resolved = self
            .scene
            .pick_screen(&self.camera, x, y, vp.x, vp.y)
            .and_then(|hit| {
                let key = self.node_to_key.get(&hit.tag)?.clone();
                Some((key, hit.tag, hit))
            });

        let new_chain = match &resolved {
            Some((leaf_key, _, _)) => self.ancestor_chain(leaf_key),
            None => Vec::new(),
        };
        let old_chain = std::mem::take(&mut self.hovered_chain);

        let mut leave_cbs = Vec::new();
        for old_key in &old_chain {
            if !new_chain.contains(old_key)
                && let Some(cb) = self
                    .records
                    .get(old_key)
                    .and_then(|r| r.callbacks.on_hover_leave.clone())
            {
                leave_cbs.push(cb);
            }
        }

        let mut enter_cbs = Vec::new();
        for new_key in &new_chain {
            if !old_chain.contains(new_key)
                && let Some(cb) = self
                    .records
                    .get(new_key)
                    .and_then(|r| r.callbacks.on_hover_enter.clone())
            {
                enter_cbs.push(cb);
            }
        }

        let hover_cb = new_chain.iter().find_map(|k| {
            self.records
                .get(k)
                .and_then(|r| r.callbacks.on_hover.clone())
        });

        self.hovered_key = resolved.as_ref().map(|(k, _, _)| k.clone());
        self.hovered_chain = new_chain;

        for cb in leave_cbs {
            cb(state);
        }

        if let Some((ref leaf_key, node, hit)) = resolved {
            let event = HitEvent {
                key: leaf_key.clone(),
                node,
                hit,
                pointer,
                viewport_size: vp,
            };
            for cb in enter_cbs {
                cb(state, event.clone());
            }
            if let Some(cb) = hover_cb {
                cb(state, event);
            }
        }

        resolved.map(|(k, _, _)| k)
    }

    /// Clears current pointer hover state, firing [`Node3d::on_hover_leave`] on any currently
    /// hovered node and its ancestors.
    pub fn pointer_leave(&mut self, state: &mut S) {
        let old_chain = std::mem::take(&mut self.hovered_chain);
        self.hovered_key = None;

        let mut leave_cbs = Vec::new();
        for old_key in &old_chain {
            if let Some(cb) = self
                .records
                .get(old_key)
                .and_then(|r| r.callbacks.on_hover_leave.clone())
            {
                leave_cbs.push(cb);
            }
        }
        for cb in leave_cbs {
            cb(state);
        }
    }

    /// Raycasts [`Self::scene`] at logical viewport coordinates `(x, y)` and dispatches
    /// [`Node3d::on_click`] on the hit node (bubbling up to the nearest ancestor [`group3d`] with
    /// [`Node3d::on_click`] if the leaf has none), or fires [`SceneView::on_background_click`]
    /// when the ray misses all pickable 3D objects.
    ///
    /// Returns the hit leaf [`Key3d`], or `None` on a background miss.
    pub fn click(&mut self, state: &mut S, x: f32, y: f32) -> Option<Key3d> {
        let vp = self.viewport_size;
        let pointer = Vec2::new(x, y);
        let resolved = self
            .scene
            .pick_screen(&self.camera, x, y, vp.x, vp.y)
            .and_then(|hit| {
                let key = self.node_to_key.get(&hit.tag)?.clone();
                Some((key, hit.tag, hit))
            });

        match resolved {
            Some((leaf_key, node, hit)) => {
                let chain = self.ancestor_chain(&leaf_key);
                let click_cb = chain.iter().find_map(|k| {
                    self.records
                        .get(k)
                        .and_then(|r| r.callbacks.on_click.clone())
                });
                if let Some(cb) = click_cb {
                    let event = HitEvent {
                        key: leaf_key.clone(),
                        node,
                        hit,
                        pointer,
                        viewport_size: vp,
                    };
                    cb(state, event);
                }
                Some(leaf_key)
            }
            None => {
                if let Some(bg_cb) = self.on_background_click.clone() {
                    let ray = self.camera.screen_ray(x, y, vp.x, vp.y);
                    bg_cb(state, ray);
                }
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::f32::consts::FRAC_PI_2;

    use super::*;
    use crate::camera::Projection;
    use crate::geometry::{BoxGeometry, SphereGeometry, box_mesh};
    use crate::world::PointsMaterial;

    #[test]
    fn key3d_conversions_ordering_and_reconciliation_keep_node_ids_and_memos_stable() {
        #[derive(Default)]
        struct SimState {
            frame: usize,
            spawn_extra: bool,
        }

        let k_static = Key3d::from("orb");
        let k_u64 = Key3d::from(7_u64);
        let k_usize = Key3d::from(7_usize);
        let k_pair_usize = Key3d::from(("item", 3_usize));
        let k_pair_u64 = Key3d::from(("item", 3_u64));
        let k_owned = Key3d::from(String::from("dynamic-node"));
        assert_eq!(k_u64, k_usize);
        assert_eq!(k_pair_usize, k_pair_u64);
        assert!(k_static < k_owned);
        assert_eq!(k_pair_usize.to_string(), "item:3");

        let tex_inits = Rc::new(Cell::new(0_u32));
        let mesh_inits = Rc::new(Cell::new(0_u32));
        let shared_tex = Texture2D::checkerboard(8, 2, 0xffffff, 0x111111);

        let mut state = SimState {
            frame: 0,
            spawn_extra: true,
        };
        let mut reconciler = SceneReconciler::<SimState>::new();
        reconciler.set_viewport_size(1000.0, 500.0);

        let mut prev_hero_id = None;
        let mut prev_custom_ptr = None;
        let mut prev_tex_id = None;
        let mut prev_shared_tex_id = None;

        for step in 0..10 {
            state.frame = step;
            state.spawn_extra = step % 2 == 0;
            let tex_counter = Rc::clone(&tex_inits);
            let mesh_counter = Rc::clone(&mesh_inits);
            let shared_ref = &shared_tex;

            reconciler.reconcile_with(&state, |s, cx| {
                let proc_tex = cx.texture_with("checker", || {
                    tex_counter.set(tex_counter.get() + 1);
                    Texture2D::uv_grid(16, 4, 1, 0xffaa00, 0x101218)
                });
                let dedup_tex = cx.texture(shared_ref);
                let custom_mesh = cx.mesh_with("ingot-mesh", || {
                    mesh_counter.set(mesh_counter.get() + 1);
                    box_mesh(Vec3::new(1.2, 0.8, 0.6))
                });

                if let Some(prev) = prev_tex_id {
                    assert_eq!(proc_tex, prev);
                }
                if let Some(prev) = prev_shared_tex_id {
                    assert_eq!(dedup_tex, prev);
                }
                let ptr = Arc::as_ptr(&custom_mesh) as usize;
                if let Some(prev_ptr) = prev_custom_ptr {
                    assert_eq!(
                        ptr, prev_ptr,
                        "memoized Arc<MeshData> pointer must stay identical"
                    );
                }
                prev_tex_id = Some(proc_tex);
                prev_shared_tex_id = Some(dedup_tex);
                prev_custom_ptr = Some(ptr);

                let mat = StandardMaterial::gold()
                    .with_albedo_map(proc_tex)
                    .with_roughness(0.1 + s.frame as f32 * 0.05);
                let mut root = group3d("stage").child(
                    mesh3d("hero", Geometry::from_shared(custom_mesh), mat)
                        .xyz(s.frame as f32 * 0.25, 0.0, 0.0)
                        .outlined(s.frame % 3 == 0),
                );
                if s.spawn_extra {
                    for i in 0..4 {
                        root = root.child(
                            mesh3d(
                                ("orb", i),
                                SphereGeometry::new(0.4, 16),
                                StandardMaterial::chrome(),
                            )
                            .xyz(0.0, 2.0 + i as f32, 0.0),
                        );
                    }
                }
                scene3d()
                    .background(0x050608)
                    .perspective_look_at(Vec3::new(0.0, 0.0, 6.0), Vec3::ZERO, 0.7)
                    .time(s.frame as f32 * 0.1)
                    .child(root)
            });

            let hero_id = reconciler
                .node_id(&Key3d::from("hero"))
                .expect("hero NodeId present");
            assert_eq!(reconciler.key_of(hero_id), Some(&Key3d::from("hero")));
            if let Some(prev_id) = prev_hero_id {
                assert_eq!(
                    hero_id, prev_id,
                    "hero NodeId must stay stable across mutations"
                );
            }
            prev_hero_id = Some(hero_id);

            let expected_meshes = if state.spawn_extra { 5 } else { 1 };
            assert_eq!(reconciler.scene().meshes().len(), expected_meshes);
            // stage group + hero + optional 4 orbs (zero leaked graph nodes!).
            assert_eq!(reconciler.scene().graph().len(), 1 + expected_meshes);

            let orb_ray = Ray::new(Vec3::new(0.0, 2.0, 5.0), Vec3::NEG_Z);
            if state.spawn_extra {
                assert!(reconciler.scene().pick(&orb_ray).is_some());
            } else {
                assert!(
                    reconciler.scene().pick(&orb_ray).is_none(),
                    "despawned mesh3d must stop raycast-picking immediately"
                );
                assert!(reconciler.node_id(&Key3d::from(("orb", 0_usize))).is_none());
            }
        }

        assert_eq!(
            tex_inits.get(),
            1,
            "texture_with init must run exactly once"
        );
        assert_eq!(mesh_inits.get(), 1, "mesh_with init must run exactly once");
        assert_eq!(
            reconciler.scene().textures().len(),
            2,
            "cx.texture_with and cx.texture must never duplicate Scene textures across frames"
        );
    }

    #[test]
    fn hierarchical_group3d_transforms_meshes_point_lights_and_spot_lights() {
        let mut reconciler = SceneReconciler::<()>::new();
        let view = scene3d()
            .child(
                group3d("rig")
                    .xyz(10.0, 2.0, 0.0)
                    .rotation_y(FRAC_PI_2)
                    .child(
                        mesh3d(
                            "child-box",
                            BoxGeometry::cube(1.0),
                            StandardMaterial::ceramic(),
                        )
                        .xyz(3.0, 0.0, 0.0),
                    )
                    .child(point_light3d(
                        "lamp",
                        PointLight::new(Vec3::new(2.0, 1.0, 0.0), 0xffaa44, 4.0, 12.0),
                    ))
                    .child(spot_light3d(
                        "beam",
                        SpotLight::new(
                            Vec3::new(1.0, 0.0, 0.0),
                            Vec3::X,
                            0x66ccff,
                            5.0,
                            18.0,
                            0.45,
                        ),
                    )),
            )
            .child(group3d("hidden-rig").visible(false).child(point_light3d(
                "hidden-lamp",
                PointLight::new(Vec3::ZERO, 0xff0000, 3.0, 5.0),
            )));

        let _ = reconciler.reconcile(view);

        // +X rotated +90° around +Y becomes -Z, plus parent translation (10, 2, 0).
        let box_id = reconciler
            .node_id(&Key3d::from("child-box"))
            .expect("child-box node");
        let scene = reconciler.scene();
        assert!(
            scene
                .world_position(box_id)
                .distance(Vec3::new(10.0, 2.0, -3.0))
                < 1e-4
        );

        assert_eq!(
            scene.point_lights().len(),
            1,
            "hidden group3d must suppress descendant lights"
        );
        let point = scene.point_lights()[0];
        assert!(
            point.position.distance(Vec3::new(10.0, 3.0, -2.0)) < 1e-4,
            "point light position {:?} expected (10, 3, -2)",
            point.position
        );

        assert_eq!(scene.spot_lights().len(), 1);
        let spot = scene.spot_lights()[0];
        assert!(
            spot.position.distance(Vec3::new(10.0, 2.0, -1.0)) < 1e-4,
            "spot light position {:?} expected (10, 2, -1)",
            spot.position
        );
        assert!(
            spot.direction.distance(Vec3::NEG_Z) < 1e-4,
            "spot light direction {:?} expected -Z after +90° Y parent rotation",
            spot.direction
        );
    }

    #[test]
    fn pointer_hover_lifecycle_click_bubbling_background_click_auto_aspect_and_anchors_work() {
        #[derive(Default)]
        struct UiState {
            events: Vec<String>,
            bg_rays: usize,
            observed_anchor: Option<AnchorProjection>,
            leaf_hovered_in_view: bool,
            group_hovered_in_view: bool,
        }

        fn build_view(s: &UiState, cx: &mut Cx3d<'_>) -> SceneView<UiState> {
            let _ = s;
            scene3d::<UiState>()
                .perspective_look_at(Vec3::new(0.0, 0.0, 6.0), Vec3::ZERO, 0.8)
                .on_background_click(|st, ray| {
                    assert!(ray.dir.z < -0.5);
                    st.bg_rays += 1;
                    st.events.push(String::from("bg_click"));
                })
                .child(
                    mesh3d(
                        "left",
                        SphereGeometry::new(0.7, 24),
                        StandardMaterial::gold(),
                    )
                    .xyz(-1.5, 0.0, 0.0)
                    .on_hover_enter(|st: &mut UiState, ev| {
                        st.events.push(format!("enter:{}", ev.key));
                    })
                    .on_hover(|st: &mut UiState, ev| {
                        st.events.push(format!("hover:{}", ev.key));
                    })
                    .on_hover_leave(|st: &mut UiState| {
                        st.events.push(String::from("leave:left"));
                    })
                    .on_click(|st: &mut UiState, ev| {
                        st.events.push(format!("click:{}", ev.key));
                    }),
                )
                .child(
                    group3d("right-group")
                        .xyz(1.5, 0.0, 0.0)
                        .on_hover_enter(|st: &mut UiState, ev| {
                            st.events.push(format!("group_enter:{}", ev.key));
                        })
                        .on_hover_leave(|st: &mut UiState| {
                            st.events.push(String::from("group_leave"));
                        })
                        .on_click(|st: &mut UiState, ev| {
                            st.events.push(format!("group_bubble:{}", ev.key));
                        })
                        .child(mesh3d(
                            "right-leaf",
                            BoxGeometry::cube(1.2),
                            StandardMaterial::chrome(),
                        )),
                )
                .child(
                    // Exercise remaining declarative node builders in the same reconciled scene.
                    group3d("aux")
                        .xyz(0.0, -20.0, 0.0)
                        .pickable(false)
                        .child(
                            lod3d("aux-lod", StandardMaterial::obsidian())
                                .level(0.0, SphereGeometry::new(0.2, 8))
                                .level(10.0, BoxGeometry::cube(0.2))
                                .pickable(false),
                        )
                        .child(
                            shader_mesh3d(
                                "aux-shader",
                                BoxGeometry::cube(0.2),
                                ShaderMaterial::from_fragment("@fragment fn fs_main() {}"),
                            )
                            .pickable(false),
                        )
                        .child(
                            sprite3d("aux-sprite", Sprite::from_hex(0.2, 0.2, 0xffffff, 0.5))
                                .pickable(false),
                        )
                        .child(lines3d("aux-lines", LineSegments::axes(0.5)))
                        .child(points3d(
                            "aux-points",
                            Points::new(vec![Vec3::ZERO], PointsMaterial::default()),
                        )),
                )
                .time(cx.aspect())
        }

        let mut state = UiState::default();
        let mut reconciler = SceneReconciler::new();
        reconciler.set_viewport_size(1200.0, 600.0);
        reconciler.reconcile_with(&state, build_view);

        // 1. CameraView::Perspective resolved aspect automatically to 1200 / 600 = 2.0.
        match reconciler.camera().projection {
            Projection::Perspective { aspect, .. } => {
                assert!(
                    (aspect - 2.0).abs() < 1e-5,
                    "expected aspect 2.0, got {aspect}"
                );
            }
            Projection::Orthographic { .. } => panic!("expected perspective camera"),
        }
        // Also verify CameraView::Orthographic resolves half_height & aspect cleanly.
        let ortho = CameraView::orthographic_look_at(Vec3::Z * 5.0, Vec3::ZERO, 3.0).resolve(2.0);
        match ortho.projection {
            Projection::Orthographic {
                half_height,
                aspect,
                ..
            } => {
                assert!((half_height - 3.0).abs() < 1e-5);
                assert!((aspect - 2.0).abs() < 1e-5);
            }
            Projection::Perspective { .. } => panic!("expected orthographic camera"),
        }

        // 2. Project screen coordinates of "left" and "right-leaf" via project_anchor.
        let left_anchor = reconciler
            .project_anchor("left", Vec3::ZERO)
            .expect("left anchor");
        let right_anchor = reconciler
            .project_anchor("right-leaf", Vec3::ZERO)
            .expect("right anchor");
        assert!(!left_anchor.occluded);
        assert!(!right_anchor.occluded);

        // 3. Hover enter -> continuous hover -> direct leaf click on "left".
        let [lx, ly] = left_anchor.screen;
        assert_eq!(
            reconciler.pointer_move(&mut state, lx, ly),
            Some(Key3d::from("left"))
        );
        assert_eq!(reconciler.hovered_key(), Some(&Key3d::from("left")));
        assert_eq!(
            reconciler.pointer_move(&mut state, lx + 1.0, ly),
            Some(Key3d::from("left"))
        );
        assert_eq!(
            reconciler.click(&mut state, lx, ly),
            Some(Key3d::from("left"))
        );
        assert_eq!(
            state.events,
            vec!["enter:left", "hover:left", "hover:left", "click:left"]
        );
        state.events.clear();

        // 4. Move directly from "left" onto "right-leaf": fires leave on "left", enter on
        //    "right-group", marks both "right-leaf" and "right-group" hovered in Cx3d, and bubbles
        //    click from "right-leaf" up to "right-group"!
        let [rx, ry] = right_anchor.screen;
        assert_eq!(
            reconciler.pointer_move(&mut state, rx, ry),
            Some(Key3d::from("right-leaf"))
        );
        reconciler.reconcile_with(&state, |s, cx| {
            let _ = s;
            assert!(cx.is_hovered("right-leaf"));
            assert!(cx.is_hovered("right-group"));
            assert!(!cx.is_hovered("left"));
            assert!(cx.anchor("left", Vec3::Y * 0.5).is_some());
            build_view(s, cx)
        });
        state.leaf_hovered_in_view = true;
        state.group_hovered_in_view = true;
        assert!(state.leaf_hovered_in_view && state.group_hovered_in_view);

        assert_eq!(
            reconciler.click(&mut state, rx, ry),
            Some(Key3d::from("right-leaf"))
        );
        assert_eq!(
            state.events,
            vec![
                "leave:left",
                "group_enter:right-leaf",
                "group_bubble:right-leaf"
            ]
        );
        state.events.clear();

        // 5. Pointer leave & background click miss.
        reconciler.pointer_leave(&mut state);
        assert_eq!(reconciler.hovered_key(), None);
        assert_eq!(reconciler.click(&mut state, 4.0, 4.0), None);
        assert_eq!(state.bg_rays, 1);
        assert_eq!(state.events, vec!["group_leave", "bg_click"]);

        // Read back anchor inside Cx3d as well.
        let mut anchor_in_cx = None;
        reconciler.reconcile_with(&state, |s, cx| {
            anchor_in_cx = cx.anchor("right-leaf", Vec3::ZERO);
            build_view(s, cx)
        });
        state.observed_anchor = anchor_in_cx;
        assert_eq!(state.observed_anchor, Some(right_anchor));
    }

    #[test]
    fn el3d_cx_time_env_preset_memoization_and_orbit_spec_work_cleanly() {
        let mut reconciler = SceneReconciler::<()>::new();
        reconciler.set_viewport_size(1000.0, 500.0);

        // Static view that does NOT read cx.time() reports uses_continuous_time() == false.
        reconciler.reconcile_with(&(), |_, _cx| {
            let elem: El3d = mesh3d(
                "orb",
                crate::SphereGeometry::new(0.5, 16),
                StandardMaterial::gold(),
            );
            scene3d()
                .environment_preset(EnvPreset::StudioSoftbox)
                .skybox_blur(0.25)
                .orbit(Vec3::new(0.0, 1.0, 0.0), 5.0)
                .child(elem)
        });
        assert!(!reconciler.uses_continuous_time());
        assert_eq!(
            reconciler.orbit_spec(),
            Some(OrbitSpec::new(Vec3::new(0.0, 1.0, 0.0), 5.0))
        );
        assert!(!reconciler.has_explicit_camera());

        let env_cfg = reconciler.scene().environment().cloned();
        assert!(env_cfg.is_some());
        if let Some(cfg) = env_cfg {
            assert!((cfg.background_blur - 0.25).abs() < 1e-6);
            assert!(Arc::ptr_eq(&cfg.map, &EnvPreset::StudioSoftbox.map()));
        }
        for preset in EnvPreset::ALL {
            assert!(Arc::ptr_eq(&preset.map(), &preset.map()));
            assert_eq!(preset.map().content_id(), preset.config().map.content_id());
            assert!(!preset.label().is_empty());
        }

        // Advancing time and reading cx.time() marks uses_continuous_time() == true and forwards clock.
        reconciler.advance_time(0.5);
        reconciler.advance_time(0.25);
        reconciler.reconcile_with(&(), |_, cx| {
            let t = cx.time();
            scene3d().child(
                mesh3d(
                    "orb",
                    crate::SphereGeometry::new(0.5, 16),
                    StandardMaterial::gold(),
                )
                .xyz(0.0, t, 0.0),
            )
        });
        assert!(reconciler.uses_continuous_time());
        assert!((reconciler.time() - 0.75).abs() < 1e-6);
        assert!((reconciler.scene().time - 0.75).abs() < 1e-6);
    }
}
