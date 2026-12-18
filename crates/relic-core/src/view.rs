//! Zero-allocation retained keyed [`Scene`] host ([`SceneHost`]), build context ([`Cx3d`]),
//! and key-delegated 3D interaction primitives ([`Key3d`], [`HitEvent`], [`CameraView`],
//! [`OrbitSpec`]).
//!
//! Instead of allocating a throwaway virtual 3D tree every frame, scenes populate static geometry
//! once in [`SceneHost::init_with`] and mutate only the `O(k)` changing nodes in place via
//! [`SceneHost::sync_with`] and [`NodeMut`] — with `O(1)` memoized textures/meshes/environments,
//! epoch-based [`Cx3d::prune_scope`] dynamic lists, key-delegated hover/click events, and
//! 3D-to-2D UI [`AnchorProjection`] lookups.
//!
//! ```
//! use relic_core::{
//!     BoxGeometry, Key3d, SceneHost, SphereGeometry, StandardMaterial, Transform,
//! };
//! use glam::Vec3;
//!
//! #[derive(Default)]
//! struct AppState {
//!     clicks: u32,
//! }
//!
//! let mut state = AppState::default();
//! let mut host = SceneHost::<AppState>::new();
//! host.set_viewport_size(800.0, 600.0);
//! host.on_click(|s, hit| {
//!     if hit.is_key("orb") {
//!         s.clicks += 1;
//!     }
//! });
//! host.init_with(|cx| {
//!     cx.set_background(0x07080b);
//!     cx.perspective_look_at(Vec3::new(0.0, 1.5, 5.0), Vec3::new(0.0, 0.8, 0.0), 0.65);
//!     cx.upsert_group("pedestal", Transform::from_xyz(0.0, 0.3, 0.0));
//!     cx.upsert_mesh_in(
//!         "pedestal",
//!         "base",
//!         BoxGeometry::new(1.4, 0.3, 1.4),
//!         StandardMaterial::obsidian(),
//!     );
//!     cx.upsert_mesh_in(
//!         "pedestal",
//!         "orb",
//!         SphereGeometry::new(0.6, 32),
//!         StandardMaterial::gold(),
//!     )
//!     .set_xyz(0.0, 0.5, 0.0);
//! });
//! host.sync_with(&state, |s, cx| {
//!     if let Some(mut orb) = cx.node("orb") {
//!         orb.set_xyz(0.0, 0.5 + s.clicks as f32 * 0.05, 0.0);
//!     }
//! });
//! assert_eq!(host.click(&mut state, 400.0, 300.0), Some(Key3d::from("orb")));
//! assert_eq!(state.clicks, 1);
//! ```

use std::cell::Cell;
use std::collections::HashMap;
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::rc::Rc;
use std::sync::Arc;

use glam::{Vec2, Vec3};

use crate::camera::{Camera, Ray};
use crate::environment::EnvironmentMap;
use crate::geometry::{Geometry, MeshData};
use crate::lod::Lod;
use crate::material::{ShaderMaterial, StandardMaterial};
use crate::scene::{NodeId, Transform};
use crate::texture::{Texture2D, TextureId};
use crate::world::{AnchorProjection, LineSegments, NodeMut, Points, Scene, Sprite, VatSource};

const DEFAULT_VIEWPORT_WIDTH: f32 = 1280.0;
const DEFAULT_VIEWPORT_HEIGHT: f32 = 720.0;

mod types;

pub use types::{CameraView, HitEvent, Key3d, OrbitSpec};

/// Type-erased shared click/hover hit handler stored on [`SceneHost`].
pub type HitHandler<S> = Rc<dyn Fn(&mut S, HitEvent)>;

/// Type-erased shared hover-change handler stored on [`SceneHost`].
pub type HoverChangeHandler<S> = Rc<dyn Fn(&mut S, Option<HitEvent>)>;

/// Type-erased shared background-click handler stored on [`SceneHost`].
pub type BackgroundClickHandler<S> = Rc<dyn Fn(&mut S, Ray)>;

#[derive(Default)]
struct PruneScope {
    epoch: u64,
    keys: HashMap<Key3d, u64>,
}

/// Retained 3D mutation context passed to [`SceneHost::init_with`] and [`SceneHost::sync_with`].
///
/// Dereferences directly to [`Scene`] so callers mutate retained nodes in place with zero
/// intermediate virtual tree allocations, while adding viewport sizing, elapsed animation clock
/// tracking (`cx.time()`), `O(1)` memoized textures/meshes/environments, epoch-based
/// [`Self::prune_scope`] dynamic collections, hover queries, and 3D-to-2D [`AnchorProjection`]
/// lookups.
pub struct Cx3d<'a> {
    scene: &'a mut Scene,
    camera_view: &'a mut CameraView,
    camera: &'a mut Camera,
    camera_override: Option<Camera>,
    orbit_spec: &'a mut Option<OrbitSpec>,
    has_explicit_camera: &'a mut bool,
    viewport_size: Vec2,
    elapsed_time: f32,
    time_requested: Cell<bool>,
    hover_observed: Cell<bool>,
    textures_by_content_id: &'a mut HashMap<u64, TextureId>,
    memo_textures: &'a mut HashMap<Key3d, TextureId>,
    memo_meshes: &'a mut HashMap<Key3d, Arc<MeshData>>,
    memo_environments: &'a mut HashMap<Key3d, EnvironmentMap>,
    prune_scopes: &'a mut HashMap<Key3d, PruneScope>,
    active_scopes: Vec<(Key3d, u64)>,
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

impl Deref for Cx3d<'_> {
    type Target = Scene;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.scene
    }
}

impl DerefMut for Cx3d<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.scene
    }
}

impl Cx3d<'_> {
    /// Read-only access to the retained [`Scene`].
    #[inline]
    pub fn scene(&self) -> &Scene {
        self.scene
    }

    /// Direct mutable access to the retained [`Scene`].
    #[inline]
    pub fn scene_mut(&mut self) -> &mut Scene {
        self.scene
    }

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

    /// Active resolved [`Camera`] for this viewport.
    #[inline]
    pub fn camera(&self) -> Camera {
        *self.camera
    }

    /// Sets an explicit [`Camera`], [`crate::PerspectiveCamera`], [`crate::OrthographicCamera`],
    /// or viewport-aspect-aware [`CameraView`] on the owning [`SceneHost`].
    pub fn set_camera(&mut self, camera: impl Into<CameraView>) -> &mut Self {
        *self.camera_view = camera.into();
        *self.has_explicit_camera = true;
        *self.camera = self.camera_view.resolve(self.aspect());
        self
    }

    /// Configures an auto-aspect perspective look-at camera (`up = Vec3::Y`, `near = 0.1`,
    /// `far = 100.0`).
    pub fn perspective_look_at(&mut self, eye: Vec3, target: Vec3, fov_y: f32) -> &mut Self {
        self.set_camera(CameraView::perspective_look_at(eye, target, fov_y))
    }

    /// Configures an auto-aspect orthographic look-at camera (`up = Vec3::Y`, `near = 0.1`,
    /// `far = 100.0`).
    pub fn orthographic_look_at(&mut self, eye: Vec3, target: Vec3, half_height: f32) -> &mut Self {
        self.set_camera(CameraView::orthographic_look_at(eye, target, half_height))
    }

    /// Configures an interactive damped orbit camera framing `spec` on the owning [`SceneHost`].
    pub fn set_orbit(&mut self, spec: OrbitSpec) -> &mut Self {
        *self.orbit_spec = Some(spec);
        if !*self.has_explicit_camera {
            *self.camera_view = spec.to_camera_view();
            *self.camera = self
                .camera_override
                .unwrap_or_else(|| self.camera_view.resolve(self.aspect()));
        }
        self
    }

    /// Shorthand for [`Self::set_orbit`]`(OrbitSpec::new(target, distance))`.
    pub fn orbit(&mut self, target: Vec3, distance: f32) -> &mut Self {
        self.set_orbit(OrbitSpec::new(target, distance))
    }

    /// Elapsed animation clock in seconds managed by the owning [`SceneHost`].
    ///
    /// Reading `cx.time()` marks this slot as continuously animated
    /// ([`SceneHost::uses_continuous_time`]), allowing UI compositors such as `relic-rune` to keep
    /// their display link running automatically while static scenes rest at `0%` GPU usage.
    #[inline]
    pub fn time(&self) -> f32 {
        self.time_requested.set(true);
        self.elapsed_time
    }

    /// Registers `tex` in the retained [`Scene`], deduplicating by [`Texture2D::content_id`] in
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
    /// `init` runs **only once** on the first call for `key`; every subsequent call returns the
    /// cached [`TextureId`] in `O(1)` without invoking `init`.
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

    /// Allocates a single persistent [`TextureId`] slot for `key` on first use and replaces its
    /// [`Texture2D`] in place via [`Scene::replace_texture`] whenever `tex.content_id()` changes,
    /// keeping [`Scene::textures`] bounded across animated frames.
    pub fn dynamic_texture(&mut self, key: impl Into<Key3d>, tex: Texture2D) -> TextureId {
        let key = key.into();
        if let Some(&id) = self.memo_textures.get(&key) {
            if self
                .scene
                .texture(id)
                .is_none_or(|cur| cur.content_id() != tex.content_id())
            {
                self.scene.replace_texture(id, tex);
            }
            return id;
        }
        let id = self.scene.add_texture(tex);
        self.memo_textures.insert(key, id);
        id
    }

    /// Memoizes custom procedural or loaded [`MeshData`] construction by [`Key3d`].
    ///
    /// `init` runs **only once** for `key`, and the returned [`Arc<MeshData>`] preserves an
    /// identical [`Arc::as_ptr`] across frames so `relic-render`'s GPU vertex buffer cache stays
    /// hot with zero re-uploads.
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
    /// coordinates using the retained scene, active camera, and viewport dimensions.
    pub fn anchor(&self, key: impl Into<Key3d>, local_offset: Vec3) -> Option<AnchorProjection> {
        self.scene.project_key_anchor(
            self.camera,
            key,
            local_offset,
            self.viewport_size.x,
            self.viewport_size.y,
        )
    }

    /// Returns `true` if `key` (or a pickable descendant inside `key`'s group subtree) is currently
    /// hovered by the pointer.
    ///
    /// Calling this method marks this slot as observing hover state so compositors enable pointer
    /// hover picking automatically.
    pub fn is_hovered(&self, key: impl Into<Key3d>) -> bool {
        self.hover_observed.set(true);
        let key = key.into();
        self.hovered_chain.contains(&key)
    }

    /// Key of the leaf 3D node currently under the pointer, if any.
    ///
    /// Calling this method marks this slot as observing hover state.
    #[inline]
    pub fn hovered_key(&self) -> Option<&Key3d> {
        self.hover_observed.set(true);
        self.hovered_key
    }

    /// Leaf-to-root chain of bound [`Key3d`]s currently under the pointer.
    ///
    /// Calling this method marks this slot as observing hover state.
    #[inline]
    pub fn hovered_chain(&self) -> &[Key3d] {
        self.hover_observed.set(true);
        self.hovered_chain
    }

    /// Runs `build(cx)` inside an epoch-tracked pruning scope identified by `scope`.
    ///
    /// Every key upserted or accessed via [`Self::node`] / [`Self::touch`] inside `build` is
    /// stamped with the new epoch in `O(1)` with zero intermediate tree allocations; any key that
    /// belonged to `scope` on an earlier run and was not visited during `build` is automatically
    /// removed from [`Scene`] on exit.
    pub fn prune_scope<R>(
        &mut self,
        scope: impl Into<Key3d>,
        build: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let scope_key = scope.into();
        let epoch = {
            let entry = self.prune_scopes.entry(scope_key.clone()).or_default();
            entry.epoch = entry.epoch.wrapping_add(1).max(1);
            entry.epoch
        };
        self.active_scopes.push((scope_key.clone(), epoch));
        let result = build(self);
        let _ = self.active_scopes.pop();

        let mut stale = Vec::new();
        if let Some(entry) = self.prune_scopes.get_mut(&scope_key) {
            entry.keys.retain(|key, seen| {
                if *seen == epoch {
                    true
                } else {
                    stale.push(key.clone());
                    false
                }
            });
        }
        for key in stale {
            let _ = self.scene.remove_key(key);
        }
        result
    }

    #[inline]
    fn touch_active_scope(&mut self, key: &Key3d) {
        if let Some((scope_key, epoch)) = self.active_scopes.last()
            && let Some(scope) = self.prune_scopes.get_mut(scope_key)
        {
            if let Some(seen) = scope.keys.get_mut(key) {
                *seen = *epoch;
            } else {
                scope.keys.insert(key.clone(), *epoch);
            }
        }
    }

    /// Explicitly marks `key` as alive in the innermost active [`Self::prune_scope`].
    #[inline]
    pub fn touch(&mut self, key: impl Into<Key3d>) {
        if !self.active_scopes.is_empty() {
            let key = key.into();
            self.touch_active_scope(&key);
        }
    }

    /// Opens a zero-allocation [`NodeMut`] cursor for `key` in `O(1)`, marking `key` alive if
    /// called inside [`Self::prune_scope`].
    #[inline]
    pub fn node(&mut self, key: impl Into<Key3d>) -> Option<NodeMut<'_>> {
        let key = key.into();
        self.touch_active_scope(&key);
        self.scene.node_mut(key)
    }

    /// Scope-aware wrapper around [`Scene::upsert_group`].
    pub fn upsert_group(&mut self, key: impl Into<Key3d>, transform: Transform) -> NodeMut<'_> {
        let key = key.into();
        self.touch_active_scope(&key);
        self.scene.upsert_group(key, transform)
    }

    /// Scope-aware wrapper around [`Scene::upsert_group_in`].
    pub fn upsert_group_in(
        &mut self,
        parent_key: impl Into<Key3d>,
        key: impl Into<Key3d>,
        transform: Transform,
    ) -> NodeMut<'_> {
        let key = key.into();
        self.touch_active_scope(&key);
        self.scene.upsert_group_in(parent_key, key, transform)
    }

    /// Scope-aware wrapper around [`Scene::upsert_mesh`].
    pub fn upsert_mesh(
        &mut self,
        key: impl Into<Key3d>,
        geometry: impl Into<Geometry>,
        material: impl Into<StandardMaterial>,
    ) -> NodeMut<'_> {
        let key = key.into();
        self.touch_active_scope(&key);
        self.scene.upsert_mesh(key, geometry, material)
    }

    /// Scope-aware wrapper around [`Scene::upsert_mesh_in`].
    pub fn upsert_mesh_in(
        &mut self,
        parent_key: impl Into<Key3d>,
        key: impl Into<Key3d>,
        geometry: impl Into<Geometry>,
        material: impl Into<StandardMaterial>,
    ) -> NodeMut<'_> {
        let key = key.into();
        self.touch_active_scope(&key);
        self.scene
            .upsert_mesh_in(parent_key, key, geometry, material)
    }

    /// Scope-aware wrapper around [`Scene::upsert_shader_mesh`].
    pub fn upsert_shader_mesh(
        &mut self,
        key: impl Into<Key3d>,
        geometry: impl Into<Geometry>,
        shader: ShaderMaterial,
    ) -> NodeMut<'_> {
        let key = key.into();
        self.touch_active_scope(&key);
        self.scene.upsert_shader_mesh(key, geometry, shader)
    }

    /// Scope-aware wrapper around [`Scene::upsert_shader_mesh_in`].
    pub fn upsert_shader_mesh_in(
        &mut self,
        parent_key: impl Into<Key3d>,
        key: impl Into<Key3d>,
        geometry: impl Into<Geometry>,
        shader: ShaderMaterial,
    ) -> NodeMut<'_> {
        let key = key.into();
        self.touch_active_scope(&key);
        self.scene
            .upsert_shader_mesh_in(parent_key, key, geometry, shader)
    }

    /// Scope-aware wrapper around [`Scene::upsert_vat_mesh`].
    pub fn upsert_vat_mesh(
        &mut self,
        key: impl Into<Key3d>,
        source: impl Into<VatSource>,
        material: impl Into<StandardMaterial>,
    ) -> NodeMut<'_> {
        let key = key.into();
        self.touch_active_scope(&key);
        self.scene.upsert_vat_mesh(key, source, material)
    }

    /// Scope-aware wrapper around [`Scene::upsert_vat_mesh_in`].
    pub fn upsert_vat_mesh_in(
        &mut self,
        parent_key: impl Into<Key3d>,
        key: impl Into<Key3d>,
        source: impl Into<VatSource>,
        material: impl Into<StandardMaterial>,
    ) -> NodeMut<'_> {
        let key = key.into();
        self.touch_active_scope(&key);
        self.scene
            .upsert_vat_mesh_in(parent_key, key, source, material)
    }

    /// Scope-aware wrapper around [`Scene::upsert_lod`].
    pub fn upsert_lod(&mut self, key: impl Into<Key3d>, lod: Lod) -> NodeMut<'_> {
        let key = key.into();
        self.touch_active_scope(&key);
        self.scene.upsert_lod(key, lod)
    }

    /// Scope-aware wrapper around [`Scene::upsert_lod_in`].
    pub fn upsert_lod_in(
        &mut self,
        parent_key: impl Into<Key3d>,
        key: impl Into<Key3d>,
        lod: Lod,
    ) -> NodeMut<'_> {
        let key = key.into();
        self.touch_active_scope(&key);
        self.scene.upsert_lod_in(parent_key, key, lod)
    }

    /// Scope-aware wrapper around [`Scene::upsert_sprite`].
    pub fn upsert_sprite(&mut self, key: impl Into<Key3d>, sprite: Sprite) -> NodeMut<'_> {
        let key = key.into();
        self.touch_active_scope(&key);
        self.scene.upsert_sprite(key, sprite)
    }

    /// Scope-aware wrapper around [`Scene::upsert_sprite_in`].
    pub fn upsert_sprite_in(
        &mut self,
        parent_key: impl Into<Key3d>,
        key: impl Into<Key3d>,
        sprite: Sprite,
    ) -> NodeMut<'_> {
        let key = key.into();
        self.touch_active_scope(&key);
        self.scene.upsert_sprite_in(parent_key, key, sprite)
    }

    /// Scope-aware wrapper around [`Scene::upsert_lines`].
    pub fn upsert_lines(&mut self, key: impl Into<Key3d>, lines: LineSegments) -> NodeMut<'_> {
        let key = key.into();
        self.touch_active_scope(&key);
        self.scene.upsert_lines(key, lines)
    }

    /// Scope-aware wrapper around [`Scene::upsert_lines_in`].
    pub fn upsert_lines_in(
        &mut self,
        parent_key: impl Into<Key3d>,
        key: impl Into<Key3d>,
        lines: LineSegments,
    ) -> NodeMut<'_> {
        let key = key.into();
        self.touch_active_scope(&key);
        self.scene.upsert_lines_in(parent_key, key, lines)
    }

    /// Scope-aware wrapper around [`Scene::upsert_points`].
    pub fn upsert_points(&mut self, key: impl Into<Key3d>, points: Points) -> NodeMut<'_> {
        let key = key.into();
        self.touch_active_scope(&key);
        self.scene.upsert_points(key, points)
    }

    /// Scope-aware wrapper around [`Scene::upsert_points_in`].
    pub fn upsert_points_in(
        &mut self,
        parent_key: impl Into<Key3d>,
        key: impl Into<Key3d>,
        points: Points,
    ) -> NodeMut<'_> {
        let key = key.into();
        self.touch_active_scope(&key);
        self.scene.upsert_points_in(parent_key, key, points)
    }
}

/// Outcome returned by [`SceneHost::dispatch_pointer_move`] and [`SceneHost::dispatch_click`].
#[derive(Clone, Debug, PartialEq)]
pub struct PointerOutcome {
    /// Intersected 3D node payload, if the pointer ray hit a visible pickable object.
    pub hit: Option<HitEvent>,
    /// `true` if the hovered 3D node or key changed during this pointer event.
    pub hover_changed: bool,
    /// `true` if a registered user callback was invoked on `&mut S`.
    pub callback_fired: bool,
}

/// GPU-free, Rune-free retained 3D scene host owning a persistent keyed [`Scene`], resolved
/// [`Camera`] / [`OrbitSpec`], animation clock, `O(1)` asset memoization caches, epoch-based
/// pruning scopes, hover tracking, and key-delegated interaction handlers.
pub struct SceneHost<S = ()> {
    scene: Scene,
    camera_view: CameraView,
    camera: Camera,
    camera_override: Option<Camera>,
    orbit_spec: Option<OrbitSpec>,
    has_explicit_camera: bool,
    viewport_size: Vec2,
    elapsed_time: f32,
    used_time_in_init: bool,
    used_time_in_sync: bool,
    hover_observed_in_init: bool,
    hover_observed_in_sync: bool,
    textures_by_content_id: HashMap<u64, TextureId>,
    memo_textures: HashMap<Key3d, TextureId>,
    memo_meshes: HashMap<Key3d, Arc<MeshData>>,
    memo_environments: HashMap<Key3d, EnvironmentMap>,
    prune_scopes: HashMap<Key3d, PruneScope>,
    hovered_node: Option<NodeId>,
    hovered_key: Option<Key3d>,
    hovered_chain: Vec<Key3d>,
    on_click: Option<HitHandler<S>>,
    on_background_click: Option<BackgroundClickHandler<S>>,
    on_hover: Option<HitHandler<S>>,
    on_hover_change: Option<HoverChangeHandler<S>>,
}

impl<S> fmt::Debug for SceneHost<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SceneHost")
            .field("viewport_size", &self.viewport_size)
            .field("camera", &self.camera)
            .field("key_count", &self.scene.key_count())
            .field("hovered_key", &self.hovered_key)
            .field("uses_continuous_time", &self.uses_continuous_time())
            .finish()
    }
}

impl<S> Default for SceneHost<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S> SceneHost<S> {
    /// Creates a new retained scene host with an empty [`Scene`] at a `1280 × 720` default logical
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
            used_time_in_init: false,
            used_time_in_sync: false,
            hover_observed_in_init: false,
            hover_observed_in_sync: false,
            textures_by_content_id: HashMap::new(),
            memo_textures: HashMap::new(),
            memo_meshes: HashMap::new(),
            memo_environments: HashMap::new(),
            prune_scopes: HashMap::new(),
            hovered_node: None,
            hovered_key: None,
            hovered_chain: Vec::new(),
            on_click: None,
            on_background_click: None,
            on_hover: None,
            on_hover_change: None,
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

    /// Advances the host's elapsed animation clock by `dt` seconds (clamping negative or non-finite
    /// deltas to `0.0`) and forwards it to [`Scene::time`].
    #[inline]
    pub fn advance_time(&mut self, dt: f32) {
        if dt.is_finite() && dt > 0.0 {
            self.elapsed_time += dt;
            self.scene.time = self.elapsed_time;
        }
    }

    /// Sets the host's elapsed animation clock in seconds and forwards it to [`Scene::time`].
    #[inline]
    pub fn set_time(&mut self, time: f32) {
        self.elapsed_time = if time.is_finite() { time } else { 0.0 };
        self.scene.time = self.elapsed_time;
    }

    /// Current elapsed animation clock in seconds.
    #[inline]
    pub fn time(&self) -> f32 {
        self.elapsed_time
    }

    /// Returns `true` if [`Self::init_with`] or the most recent [`Self::sync_with`] called
    /// [`Cx3d::time`].
    #[inline]
    pub fn uses_continuous_time(&self) -> bool {
        self.used_time_in_init || self.used_time_in_sync
    }

    /// Returns `true` if any key-delegated hover handler (`on_hover` or `on_hover_change`) is
    /// currently registered on this host.
    #[inline]
    pub fn has_hover_handlers(&self) -> bool {
        self.on_hover.is_some() || self.on_hover_change.is_some()
    }

    /// Returns `true` if any key-delegated click handler (`on_click` or `on_background_click`) is
    /// currently registered on this host.
    #[inline]
    pub fn has_click_handlers(&self) -> bool {
        self.on_click.is_some() || self.on_background_click.is_some()
    }

    /// Returns `true` if this host has hover handlers OR `.init`/`.sync` queried [`Cx3d::is_hovered`]
    /// / [`Cx3d::hovered_key`] / [`Cx3d::hovered_chain`].
    ///
    /// Compositors use this flag to skip 3D raycasts on `PointerMove` when nothing observes hover.
    #[inline]
    pub fn observes_hover(&self) -> bool {
        self.hover_observed_in_init || self.hover_observed_in_sync || self.has_hover_handlers()
    }

    /// Overrides the active [`Camera`] (for example from a UI host's damped orbit `SpringCamera`)
    /// so pointer queries, [`Self::project_anchor`], and rendering share the exact interactive
    /// camera.
    #[inline]
    pub fn set_camera_override(&mut self, camera: Option<Camera>) {
        self.camera_override = camera;
        self.camera = camera.unwrap_or_else(|| self.camera_view.resolve(self.aspect()));
    }

    /// Latest [`OrbitSpec`] configured via [`Cx3d::orbit`] / [`Cx3d::set_orbit`], if any.
    #[inline]
    pub fn orbit_spec(&self) -> Option<OrbitSpec> {
        self.orbit_spec
    }

    /// Returns `true` if [`Cx3d::set_camera`], [`Cx3d::perspective_look_at`], or
    /// [`Cx3d::orthographic_look_at`] configured an explicit camera.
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

    /// Registers a key-delegated click handler invoked when [`Self::click`] hits a 3D object.
    pub fn on_click(&mut self, handler: impl Fn(&mut S, HitEvent) + 'static) -> &mut Self {
        self.on_click = Some(Rc::new(handler));
        self
    }

    /// Registers a handler invoked when [`Self::click`] misses all visible pickable 3D objects.
    pub fn on_background_click(&mut self, handler: impl Fn(&mut S, Ray) + 'static) -> &mut Self {
        self.on_background_click = Some(Rc::new(handler));
        self
    }

    /// Registers a continuous hover handler invoked on [`Self::pointer_move`] while a 3D object is
    /// under the pointer.
    pub fn on_hover(&mut self, handler: impl Fn(&mut S, HitEvent) + 'static) -> &mut Self {
        self.on_hover = Some(Rc::new(handler));
        self
    }

    /// Registers a hover-transition handler invoked whenever the hovered 3D node changes
    /// (`Some(hit)` on enter/switch, `None` when leaving all pickable geometry).
    pub fn on_hover_change(
        &mut self,
        handler: impl Fn(&mut S, Option<HitEvent>) + 'static,
    ) -> &mut Self {
        self.on_hover_change = Some(Rc::new(handler));
        self
    }

    /// Replaces or clears (`None`) the key-delegated click handler.
    pub fn set_on_click(&mut self, handler: Option<HitHandler<S>>) {
        self.on_click = handler;
    }

    /// Replaces or clears (`None`) the background-click handler.
    pub fn set_on_background_click(&mut self, handler: Option<BackgroundClickHandler<S>>) {
        self.on_background_click = handler;
    }

    /// Replaces or clears (`None`) the continuous hover handler.
    pub fn set_on_hover(&mut self, handler: Option<HitHandler<S>>) {
        self.on_hover = handler;
    }

    /// Replaces or clears (`None`) the hover-change handler.
    pub fn set_on_hover_change(&mut self, handler: Option<HoverChangeHandler<S>>) {
        self.on_hover_change = handler;
    }

    fn run_cx(&mut self, f: impl FnOnce(&mut Cx3d<'_>)) -> (bool, bool) {
        self.scene.time = self.elapsed_time;
        let (used_time, hover_observed) = {
            let mut cx = Cx3d {
                scene: &mut self.scene,
                camera_view: &mut self.camera_view,
                camera: &mut self.camera,
                camera_override: self.camera_override,
                orbit_spec: &mut self.orbit_spec,
                has_explicit_camera: &mut self.has_explicit_camera,
                viewport_size: self.viewport_size,
                elapsed_time: self.elapsed_time,
                time_requested: Cell::new(false),
                hover_observed: Cell::new(false),
                textures_by_content_id: &mut self.textures_by_content_id,
                memo_textures: &mut self.memo_textures,
                memo_meshes: &mut self.memo_meshes,
                memo_environments: &mut self.memo_environments,
                prune_scopes: &mut self.prune_scopes,
                active_scopes: Vec::new(),
                hovered_key: self.hovered_key.as_ref(),
                hovered_chain: &self.hovered_chain,
            };
            f(&mut cx);
            (cx.time_requested.get(), cx.hover_observed.get())
        };
        self.reconcile_hovered_after_mutation();
        (used_time, hover_observed)
    }

    fn reconcile_hovered_after_mutation(&mut self) {
        if let Some(node) = self.hovered_node {
            if self.scene.graph().node(node).is_some() {
                self.hovered_key = self.scene.key_of(node).cloned();
                self.hovered_chain = self.scene.ancestor_keys(node);
            } else {
                self.hovered_node = None;
                self.hovered_key = None;
                self.hovered_chain.clear();
            }
        }
    }

    /// Runs a one-time initialization pass `init(&mut cx)` directly against the retained [`Scene`].
    pub fn init_with(&mut self, init: impl FnOnce(&mut Cx3d<'_>)) -> (&Scene, Camera) {
        let (used_time, hover_observed) = self.run_cx(init);
        self.used_time_in_init = used_time;
        self.hover_observed_in_init = hover_observed;
        (&self.scene, self.camera)
    }

    /// Runs an `O(k)` state-synchronization pass `sync(state, &mut cx)` directly against the
    /// retained [`Scene`].
    pub fn sync_with(
        &mut self,
        state: &S,
        sync: impl FnOnce(&S, &mut Cx3d<'_>),
    ) -> (&Scene, Camera) {
        let (used_time, hover_observed) = self.run_cx(|cx| sync(state, cx));
        self.used_time_in_sync = used_time;
        self.hover_observed_in_sync = hover_observed;
        (&self.scene, self.camera)
    }

    /// Underlying retained [`Scene`].
    #[inline]
    pub fn scene(&self) -> &Scene {
        &self.scene
    }

    /// Mutable access to the underlying retained [`Scene`].
    #[inline]
    pub fn scene_mut(&mut self) -> &mut Scene {
        &mut self.scene
    }

    /// Active [`Camera`] resolved for this host.
    #[inline]
    pub fn camera(&self) -> Camera {
        self.camera
    }

    /// Looks up the current [`NodeId`] bound to `key` in `O(1)`.
    #[inline]
    pub fn node_id(&self, key: impl Into<Key3d>) -> Option<NodeId> {
        self.scene.node_id_of(key)
    }

    /// Looks up the [`Key3d`] bound to `node` in `O(1)`.
    #[inline]
    pub fn key_of(&self, node: NodeId) -> Option<&Key3d> {
        self.scene.key_of(node)
    }

    /// Key of the leaf 3D node currently hovered by the pointer, if any.
    #[inline]
    pub fn hovered_key(&self) -> Option<&Key3d> {
        self.hovered_key.as_ref()
    }

    /// [`NodeId`] of the leaf 3D node currently hovered by the pointer, if any.
    #[inline]
    pub fn hovered_node(&self) -> Option<NodeId> {
        self.hovered_node
    }

    /// Returns `true` if `key` (or a pickable descendant inside `key`'s group subtree) is currently
    /// hovered by the pointer.
    #[inline]
    pub fn is_hovered(&self, key: impl Into<Key3d>) -> bool {
        let key = key.into();
        self.hovered_chain.contains(&key)
    }

    /// Leaf-to-root chain of bound [`Key3d`]s currently hovered by the pointer.
    #[inline]
    pub fn hovered_chain(&self) -> &[Key3d] {
        &self.hovered_chain
    }

    /// Projects `local_offset` in `key`'s local coordinate space into 2D logical `[x, y]` viewport
    /// pixels using [`Self::scene`], [`Self::camera`], and [`Self::viewport_size`].
    pub fn project_anchor(
        &self,
        key: impl Into<Key3d>,
        local_offset: Vec3,
    ) -> Option<AnchorProjection> {
        self.scene.project_key_anchor(
            &self.camera,
            key,
            local_offset,
            self.viewport_size.x,
            self.viewport_size.y,
        )
    }

    fn build_hit_event(&self, x: f32, y: f32) -> Option<HitEvent> {
        let vp = self.viewport_size;
        let hit = self.scene.pick_screen(&self.camera, x, y, vp.x, vp.y)?;
        let node = hit.tag;
        let key = self.scene.key_of(node).cloned();
        let ancestor_keys = self.scene.ancestor_keys(node);
        Some(HitEvent {
            key,
            ancestor_keys,
            node,
            hit,
            pointer: Vec2::new(x, y),
            viewport_size: vp,
        })
    }

    /// Raycasts [`Self::scene`] at logical viewport coordinates `(x, y)`, updates hover tracking,
    /// invokes [`Self::on_hover_change`] when the hovered node/key changes and [`Self::on_hover`]
    /// while hovering an object, and returns a [`PointerOutcome`].
    pub fn dispatch_pointer_move(&mut self, state: &mut S, x: f32, y: f32) -> PointerOutcome {
        let hit_event = self.build_hit_event(x, y);
        let new_node = hit_event.as_ref().map(|e| e.node);
        let new_key = hit_event.as_ref().and_then(|e| e.key.clone());
        let hover_changed = self.hovered_node != new_node || self.hovered_key != new_key;

        if hover_changed {
            self.hovered_node = new_node;
            self.hovered_key = new_key;
            self.hovered_chain = hit_event
                .as_ref()
                .map_or_else(Vec::new, |e| e.ancestor_keys.clone());
        }

        let mut callback_fired = false;
        if hover_changed && let Some(cb) = self.on_hover_change.clone() {
            cb(state, hit_event.clone());
            callback_fired = true;
        }
        if let Some(ev) = hit_event.clone()
            && let Some(cb) = self.on_hover.clone()
        {
            cb(state, ev);
            callback_fired = true;
        }

        PointerOutcome {
            hit: hit_event,
            hover_changed,
            callback_fired,
        }
    }

    /// Convenience wrapper over [`Self::dispatch_pointer_move`] returning the hovered leaf
    /// [`Key3d`], if any.
    pub fn pointer_move(&mut self, state: &mut S, x: f32, y: f32) -> Option<Key3d> {
        self.dispatch_pointer_move(state, x, y)
            .hit
            .and_then(|e| e.key)
    }

    /// Clears current hover state, invoking [`Self::on_hover_change`]`(state, None)` if a node was
    /// previously hovered. Returns `true` if hover state changed.
    pub fn dispatch_pointer_leave(&mut self, state: &mut S) -> bool {
        if self.hovered_node.is_none() && self.hovered_key.is_none() {
            return false;
        }
        self.hovered_node = None;
        self.hovered_key = None;
        self.hovered_chain.clear();
        if let Some(cb) = self.on_hover_change.clone() {
            cb(state, None);
        }
        true
    }

    /// Convenience wrapper over [`Self::dispatch_pointer_leave`].
    pub fn pointer_leave(&mut self, state: &mut S) {
        let _ = self.dispatch_pointer_leave(state);
    }

    /// Raycasts [`Self::scene`] at logical viewport coordinates `(x, y)` and invokes
    /// [`Self::on_click`] on a hit or [`Self::on_background_click`] on a miss.
    pub fn dispatch_click(&mut self, state: &mut S, x: f32, y: f32) -> PointerOutcome {
        let hit_event = self.build_hit_event(x, y);
        let mut callback_fired = false;
        match &hit_event {
            Some(ev) => {
                if let Some(cb) = self.on_click.clone() {
                    cb(state, ev.clone());
                    callback_fired = true;
                }
            }
            None => {
                if let Some(cb) = self.on_background_click.clone() {
                    let vp = self.viewport_size;
                    let ray = self.camera.screen_ray(x, y, vp.x, vp.y);
                    cb(state, ray);
                    callback_fired = true;
                }
            }
        }
        PointerOutcome {
            hit: hit_event,
            hover_changed: false,
            callback_fired,
        }
    }

    /// Convenience wrapper over [`Self::dispatch_click`] returning the hit leaf [`Key3d`], if any.
    pub fn click(&mut self, state: &mut S, x: f32, y: f32) -> Option<Key3d> {
        self.dispatch_click(state, x, y).hit.and_then(|e| e.key)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::f32::consts::FRAC_PI_2;

    use glam::Quat;

    use super::*;
    use crate::camera::Projection;
    use crate::environment::EnvPreset;
    use crate::geometry::{BoxGeometry, SphereGeometry, box_mesh};
    use crate::material::StandardMaterial;
    use crate::world::{PointsMaterial, VatSource};

    #[test]
    fn key3d_conversions_native_indexing_memos_and_prune_scope_work() {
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
        let mut host = SceneHost::<SimState>::new();
        host.set_viewport_size(1000.0, 500.0);

        let mut prev_hero_id = None;
        let mut prev_custom_ptr = None;
        let mut prev_tex_id = None;
        let mut prev_shared_tex_id = None;

        host.init_with(|cx| {
            cx.set_background(0x050608);
            cx.perspective_look_at(Vec3::new(0.0, 0.0, 6.0), Vec3::ZERO, 0.7);
            cx.upsert_group("stage", Transform::IDENTITY);
        });

        for step in 0..10 {
            state.frame = step;
            state.spawn_extra = step % 2 == 0;
            let tex_counter = Rc::clone(&tex_inits);
            let mesh_counter = Rc::clone(&mesh_inits);
            let shared_ref = &shared_tex;

            host.sync_with(&state, |s, cx| {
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
                cx.upsert_mesh_in("stage", "hero", Geometry::from_shared(custom_mesh), mat)
                    .set_xyz(s.frame as f32 * 0.25, 0.0, 0.0)
                    .set_outlined(s.frame % 3 == 0);

                cx.prune_scope("dynamic-orbs", |cx| {
                    if s.spawn_extra {
                        for i in 0..4 {
                            cx.upsert_mesh_in(
                                "stage",
                                ("orb", i),
                                SphereGeometry::new(0.4, 16),
                                StandardMaterial::chrome(),
                            )
                            .set_xyz(0.0, 2.0 + i as f32, 0.0);
                        }
                    }
                });
            });

            let hero_id = host.node_id("hero").expect("hero NodeId present");
            assert_eq!(host.key_of(hero_id), Some(&Key3d::from("hero")));
            if let Some(prev_id) = prev_hero_id {
                assert_eq!(
                    hero_id, prev_id,
                    "hero NodeId must stay stable across mutations"
                );
            }
            prev_hero_id = Some(hero_id);

            let expected_meshes = if state.spawn_extra { 5 } else { 1 };
            assert_eq!(host.scene().meshes().len(), expected_meshes);
            assert_eq!(host.scene().graph().len(), 1 + expected_meshes);

            let orb_ray = Ray::new(Vec3::new(0.0, 2.0, 5.0), Vec3::NEG_Z);
            if state.spawn_extra {
                assert!(host.scene().pick(&orb_ray).is_some());
            } else {
                assert!(
                    host.scene().pick(&orb_ray).is_none(),
                    "pruned mesh must stop raycast-picking immediately"
                );
                assert!(host.node_id(("orb", 0_usize)).is_none());
            }
        }

        assert_eq!(tex_inits.get(), 1, "texture_with init must run once");
        assert_eq!(mesh_inits.get(), 1, "mesh_with init must run once");
        assert_eq!(host.scene().textures().len(), 2);
    }

    #[test]
    fn key_delegated_hover_click_ancestors_background_and_anchors_work() {
        #[derive(Default)]
        struct UiState {
            events: Vec<String>,
            bg_rays: usize,
        }

        let mut state = UiState::default();
        let mut host = SceneHost::<UiState>::new();
        host.set_viewport_size(1200.0, 600.0);
        host.on_background_click(|st, ray| {
            assert!(ray.dir.z < -0.5);
            st.bg_rays += 1;
            st.events.push(String::from("bg_click"));
        })
        .on_hover_change(|st, ev| match ev {
            Some(hit) => st.events.push(format!(
                "hover_change:{}",
                hit.key
                    .as_ref()
                    .map_or_else(|| String::from("none"), ToString::to_string)
            )),
            None => st.events.push(String::from("hover_change:none")),
        })
        .on_hover(|st, ev| {
            if ev.is_key("left") {
                st.events.push(String::from("hover:left"));
            }
        })
        .on_click(|st, ev| {
            if ev.is_key("left") {
                st.events.push(String::from("click:left"));
            } else if ev.has_ancestor("right-group") {
                st.events.push(format!(
                    "group_click:{}",
                    ev.key
                        .as_ref()
                        .map_or_else(|| String::from("none"), ToString::to_string)
                ));
            }
        });

        host.init_with(|cx| {
            cx.perspective_look_at(Vec3::new(0.0, 0.0, 6.0), Vec3::ZERO, 0.8);
            cx.upsert_mesh(
                "left",
                SphereGeometry::new(0.7, 24),
                StandardMaterial::gold(),
            )
            .set_xyz(-1.5, 0.0, 0.0);
            cx.upsert_group("right-group", Transform::from_xyz(1.5, 0.0, 0.0));
            cx.upsert_mesh_in(
                "right-group",
                "right-leaf",
                BoxGeometry::cube(1.2),
                StandardMaterial::chrome(),
            );
            cx.upsert_group("aux", Transform::from_xyz(0.0, -20.0, 0.0));
            cx.upsert_lod_in(
                "aux",
                "aux-lod",
                Lod::new(StandardMaterial::obsidian())
                    .with_level(0.0, SphereGeometry::new(0.2, 8))
                    .with_level(10.0, BoxGeometry::cube(0.2))
                    .with_pickable(false),
            );
            cx.upsert_shader_mesh_in(
                "aux",
                "aux-shader",
                BoxGeometry::cube(0.2),
                ShaderMaterial::from_fragment("@fragment fn fs_main() {}"),
            )
            .set_pickable(false);
            cx.upsert_sprite_in(
                "aux",
                "aux-sprite",
                Sprite::from_hex(0.2, 0.2, 0xffffff, 0.5).with_pickable(false),
            );
            cx.upsert_lines_in("aux", "aux-lines", LineSegments::axes(0.5));
            cx.upsert_points_in(
                "aux",
                "aux-points",
                Points::new(vec![Vec3::ZERO], PointsMaterial::default()),
            );
        });

        match host.camera().projection {
            Projection::Perspective { aspect, .. } => assert!((aspect - 2.0).abs() < 1e-5),
            Projection::AsymmetricPerspective { .. } | Projection::Orthographic { .. } => {
                panic!("expected perspective camera")
            }
        }

        let left_anchor = host
            .project_anchor("left", Vec3::ZERO)
            .expect("left anchor");
        let right_anchor = host
            .project_anchor("right-leaf", Vec3::ZERO)
            .expect("right anchor");
        assert!(!left_anchor.occluded);
        assert!(!right_anchor.occluded);

        let [lx, ly] = left_anchor.screen;
        assert_eq!(
            host.pointer_move(&mut state, lx, ly),
            Some(Key3d::from("left"))
        );
        assert_eq!(host.hovered_key(), Some(&Key3d::from("left")));
        let repeat = host.dispatch_pointer_move(&mut state, lx + 1.0, ly);
        assert!(!repeat.hover_changed);
        assert!(repeat.callback_fired);
        assert_eq!(host.click(&mut state, lx, ly), Some(Key3d::from("left")));
        assert_eq!(
            state.events,
            vec![
                "hover_change:left",
                "hover:left",
                "hover:left",
                "click:left"
            ]
        );
        state.events.clear();

        let [rx, ry] = right_anchor.screen;
        assert_eq!(
            host.pointer_move(&mut state, rx, ry),
            Some(Key3d::from("right-leaf"))
        );
        host.sync_with(&state, |_, cx| {
            assert!(cx.is_hovered("right-leaf"));
            assert!(cx.is_hovered("right-group"));
            assert!(!cx.is_hovered("left"));
            assert_eq!(cx.anchor("right-leaf", Vec3::ZERO), Some(right_anchor));
        });
        assert_eq!(
            host.click(&mut state, rx, ry),
            Some(Key3d::from("right-leaf"))
        );
        assert_eq!(
            state.events,
            vec!["hover_change:right-leaf", "group_click:right-leaf"]
        );
        state.events.clear();

        host.pointer_leave(&mut state);
        assert_eq!(host.hovered_key(), None);
        assert_eq!(host.click(&mut state, 4.0, 4.0), None);
        assert_eq!(state.bg_rays, 1);
        assert_eq!(state.events, vec!["hover_change:none", "bg_click"]);
    }

    #[test]
    fn retained_ten_thousand_static_meshes_and_three_moving_nodes_stay_ok_and_o1() {
        struct BenchState {
            phase: f32,
        }

        const STATIC_COUNT: usize = 10_000;
        const MOVING_COUNT: usize = 3;

        let mut host = SceneHost::<BenchState>::new();
        host.set_viewport_size(1280.0, 720.0);

        let init_runs = Rc::new(Cell::new(0_usize));
        let init_runs_c = Rc::clone(&init_runs);
        host.init_with(|cx| {
            init_runs_c.set(init_runs_c.get() + 1);
            cx.set_environment_preset(EnvPreset::StudioSoftbox)
                .set_skybox_blur(0.25);
            cx.orbit(Vec3::ZERO, 12.0);
            let box_geom = BoxGeometry::cube(0.2);
            let mat = StandardMaterial::obsidian();
            for i in 0..STATIC_COUNT {
                let x = (i % 100) as f32 * 0.5;
                let z = (i / 100) as f32 * 0.5;
                cx.upsert_mesh(("static", i), box_geom.clone(), mat)
                    .set_xyz(x, 0.0, z);
            }
            for i in 0..MOVING_COUNT {
                cx.upsert_mesh(
                    ("mover", i),
                    SphereGeometry::new(0.4, 16),
                    StandardMaterial::gold(),
                )
                .set_xyz(i as f32 * 2.0, 1.0, 0.0);
            }
        });

        assert_eq!(init_runs.get(), 1);
        assert_eq!(host.scene().meshes().len(), STATIC_COUNT + MOVING_COUNT);
        assert!(!host.uses_continuous_time());
        assert!(!host.observes_hover());

        // Capture exact NodeIds & transforms of sampled static meshes before sync frames.
        let static_0 = host.node_id(("static", 0_usize)).expect("static 0");
        let static_mid = host.node_id(("static", 5_000_usize)).expect("static 5000");
        let static_last = host
            .node_id(("static", STATIC_COUNT - 1))
            .expect("static last");
        let static_mid_pos = host.scene().world_position(static_mid);

        // Run 20 O(k) sync frames updating ONLY the 3 moving nodes in place.
        let mut state = BenchState { phase: 0.0 };
        for step in 1..=20 {
            state.phase = step as f32 * 0.25;
            host.sync_with(&state, |s, cx| {
                for i in 0..MOVING_COUNT {
                    if let Some(mut m) = cx.node(("mover", i)) {
                        m.set_xyz(i as f32 * 2.0, 1.0 + s.phase, 0.0)
                            .set_outlined(i == 1);
                    }
                }
            });
        }

        // Static meshes were never recreated, removed, or moved, and total node count stayed exact.
        assert_eq!(init_runs.get(), 1);
        assert_eq!(host.scene().meshes().len(), STATIC_COUNT + MOVING_COUNT);
        assert_eq!(host.node_id(("static", 0_usize)), Some(static_0));
        assert_eq!(host.node_id(("static", 5_000_usize)), Some(static_mid));
        assert_eq!(
            host.node_id(("static", STATIC_COUNT - 1)),
            Some(static_last)
        );
        assert_eq!(host.scene().world_position(static_mid), static_mid_pos);

        let mover1 = host.node_id(("mover", 1_usize)).expect("mover 1");
        assert!(
            host.scene()
                .world_position(mover1)
                .distance(Vec3::new(2.0, 6.0, 0.0))
                < 1e-5
        );
        assert!(host.scene().is_outlined(mover1));

        // Pure camera orbit override updates camera without touching any scene nodes.
        let orbited_cam = OrbitSpec::new(Vec3::ZERO, 14.0)
            .with_angles(1.1, 0.4)
            .to_camera_view()
            .resolve(host.aspect());
        host.set_camera_override(Some(orbited_cam));
        assert_eq!(host.camera(), orbited_cam);
        assert_eq!(host.scene().meshes().len(), STATIC_COUNT + MOVING_COUNT);
    }

    #[test]
    fn remove_node_cleans_up_descendant_keys_and_clear_resets_scene() {
        let mut scene = Scene::new().with_environment_preset(EnvPreset::Nebula);
        scene.set_skybox_blur(0.4);
        assert!(
            scene
                .environment()
                .is_some_and(|e| (e.background_blur - 0.4).abs() < 1e-6)
        );

        let rig_id = scene
            .upsert_group(
                "rig",
                Transform::from_xyz(10.0, 2.0, 0.0).with_rotation(Quat::from_rotation_y(FRAC_PI_2)),
            )
            .id();
        let child_id = scene
            .upsert_mesh_in(
                "rig",
                "child-box",
                BoxGeometry::cube(1.0),
                StandardMaterial::gold(),
            )
            .set_xyz(3.0, 0.0, 0.0)
            .id();
        assert!(
            scene
                .world_position(child_id)
                .distance(Vec3::new(10.0, 2.0, -3.0))
                < 1e-4
        );
        assert_eq!(
            scene.ancestor_keys(child_id),
            vec![Key3d::from("child-box"), Key3d::from("rig")]
        );

        // Removing parent group removes descendant mesh and cleans up both keys!
        assert!(scene.remove_node(rig_id));
        assert_eq!(scene.node_id_of("rig"), None);
        assert_eq!(scene.node_id_of("child-box"), None);
        assert_eq!(scene.key_of(child_id), None);
        assert!(scene.meshes().is_empty());
        assert!(scene.graph().is_empty());

        // Re-populate and verify Scene::clear cleans up all keys and nodes.
        scene.upsert_mesh("a", BoxGeometry::cube(1.0), StandardMaterial::chrome());
        scene.upsert_mesh("b", SphereGeometry::new(0.5, 16), StandardMaterial::gold());
        assert_eq!(scene.key_count(), 2);
        scene.clear();
        assert_eq!(scene.key_count(), 0);
        assert_eq!(scene.node_id_of("a"), None);
        assert!(scene.meshes().is_empty());
        assert!(scene.graph().is_empty());
    }

    #[test]
    fn vat_mesh_upsert_setters_and_dynamic_texture_replace_in_place() {
        use crate::geometry_video::{GeometryVideo, GeometryVideoConfig};

        let frame: Vec<Vec3> = (0..16)
            .map(|i| {
                let u = (i % 4) as f32 / 3.0;
                let v = (i / 4) as f32 / 3.0;
                Vec3::new((u - 0.5) * 2.0, (0.5 - v) * 2.0, 0.0)
            })
            .collect();
        let video = Arc::new(
            GeometryVideo::encode(4, 4, &[frame], GeometryVideoConfig::new()).expect("video"),
        );

        let mut host = SceneHost::<f32>::new();
        host.set_viewport_size(800.0, 600.0);
        host.init_with(|cx| {
            cx.perspective_look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO, 0.75);
            cx.upsert_vat_mesh("cloth", Arc::clone(&video), StandardMaterial::gold());
        });

        let mut first_tex = None;
        for step in 0..3 {
            let cutoff = 0.25 + step as f32 * 0.35;
            host.advance_time(0.1);
            host.sync_with(&cutoff, |&cut, cx| {
                let t = cx.time();
                let preview = cx.dynamic_texture("pip", video.decode_rgb_preview_texture(t, cut));
                if let Some(prev) = first_tex {
                    assert_eq!(preview, prev, "dynamic_texture must reuse one TextureId");
                }
                first_tex = Some(preview);
                if let Some(mut cloth) = cx.node("cloth") {
                    cloth
                        .set_vat_time(t)
                        .set_vat_frequency_cutoff(cut)
                        .set_vat_subdivision(3)
                        .set_outlined(true);
                }
            });
        }

        assert!(host.uses_continuous_time());
        assert_eq!(host.scene().textures().len(), 1);
        assert_eq!(host.scene().vat_meshes().len(), 1);
        let entry = &host.scene().vat_meshes()[0];
        assert_eq!(entry.subdivision, 3);
        assert!(entry.outlined);
        assert!(matches!(
            entry.source,
            VatSource::Video {
                frequency_cutoff,
                ..
            } if (frequency_cutoff - 0.95).abs() < 1e-4
        ));
        assert_eq!(
            host.click(&mut 1.0, 400.0, 300.0),
            Some(Key3d::from("cloth"))
        );
    }
}
