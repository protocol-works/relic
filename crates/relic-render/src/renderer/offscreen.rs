//! Offscreen views a [`Renderer`] draws before the main view of a frame: user
//! [`relic_core::RenderTarget`]s, planar [`relic_core::Reflector`] mirrors, the mirrored views
//! of [`relic_core::Water`], and [`relic_core::CubeCamera`] reflection probes.
//!
//! Views of the scene being rendered are drawn by the same renderer, so they share its meshes
//! and textures. Each one is submitted on its own before the next is prepared, because a view
//! re-uploads the uniform and instance buffers the previous one drew from. A render target with
//! a scene of its own gets a nested renderer instead. Nothing is read back, and a view that goes
//! unused is released after the renderer's usual idle horizon.

use std::collections::HashMap;
use std::sync::{Arc, Weak};

use glam::Vec3;
#[cfg(any(feature = "reflector", feature = "water"))]
use relic_core::ColorHookValues;
use relic_core::{
    Aabb, Camera, CubeCamera, CubeCameraId, MeshEntry, NodeId, RefreshPolicy, RenderTarget, Scene,
};
#[cfg(feature = "reflector")]
use relic_core::{Frustum, mirror_camera, transform_aabb};

#[cfg(any(feature = "reflector", feature = "water"))]
use super::reflector_cache::scene_reflection_signature;
#[cfg(feature = "reflector")]
use super::reflector_cache::{ReflectionCachePolicy, ReflectionCacheState, ReflectionKey};
use super::texture_cache::TextureCache;
use super::water::WaterState;
use super::{GeoKey, RenderStats, Renderer};
use crate::context::TargetFormats;
use crate::ibl::{CubeProbe, IblEnvironment, ProbeBaker, TransmissionGrabChain};
use crate::irradiance_volume::LitFrameBindings;
#[cfg(feature = "reflector")]
use crate::reflector::{MAX_REFLECTORS, ReflectorPass, ReflectorSurface, ReflectorUniforms};
use crate::target::OffscreenTarget;
use crate::texture::GpuTexture2D;

/// How deep render targets with their own scene nest: such a scene may hold offscreen views of
/// its own, and the scenes of those may not.
const MAX_VIEW_DEPTH: u8 = 2;

/// What the offscreen view being drawn leaves out.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ViewPass {
    /// Index of the reflection probe being captured: meshes lit by it are not drawn into it.
    pub(super) hide_probe: Option<usize>,
    /// Whether this view is a planar mirror or water reflection pass, which skips objects with
    /// `reflect_in_mirrors = false`.
    pub(super) mirror: bool,
    /// Optional maximum distance from the view's camera beyond which geometry is culled (`None` =
    /// unlimited). Used by planar mirror and water reflection passes.
    pub(super) max_draw_distance: Option<f32>,
}

/// Returns `true` when an object (with optional `world_aabb` and fallback `world_pos`) lies
/// within `max_draw_distance` of `eye` (or when `max_draw_distance` is `None`).
///
/// Uses the closest point on `world_aabb` to `eye` so large architectural meshes whose center is
/// far away are never popped out prematurely while distant props are culled cleanly.
#[inline]
pub(super) fn within_draw_distance(
    eye: Vec3,
    world_aabb: Option<Aabb>,
    world_pos: Vec3,
    max_draw_distance: Option<f32>,
) -> bool {
    let Some(max_d) = max_draw_distance else {
        return true;
    };
    let closest = match world_aabb {
        Some(b) => eye.clamp(b.min, b.max),
        None => world_pos,
    };
    closest.distance_squared(eye) <= max_d * max_d
}

/// A view slot: the identity of the scene's registry ([`Scene::offscreen_views_id`]) and the
/// view's index in it, so two scenes drawn by one renderer never share a capture.
type ViewKey = (u64, u32);

/// What a render target was last drawn from; structural changes (and camera changes outside
/// multi-frame [`RefreshPolicy::Interval`] throttling) redraw it immediately.
#[derive(Debug)]
struct TargetState {
    camera: Camera,
    revision: u32,
    /// The target's own scene. Holding it weakly keeps its address from being reused.
    scene: Option<Weak<Scene>>,
}

impl TargetState {
    fn of(camera: Camera, desc: &RenderTarget) -> Self {
        Self {
            camera,
            revision: desc.revision(),
            scene: desc.scene.as_ref().map(Arc::downgrade),
        }
    }

    fn matches(&self, camera: &Camera, desc: &RenderTarget) -> bool {
        let same_scene = match (&self.scene, &desc.scene) {
            (None, None) => true,
            (Some(drawn), Some(now)) => std::ptr::eq(drawn.as_ptr(), Arc::as_ptr(now)),
            _ => false,
        };
        let camera_ok =
            matches!(desc.refresh, RefreshPolicy::Interval(n) if n > 1) || self.camera == *camera;
        camera_ok && self.revision == desc.revision() && same_scene
    }
}

#[derive(Debug)]
struct TargetSlot {
    target: OffscreenTarget,
    /// Key of the target's color texture in the [`TextureCache`].
    key: u64,
    grab: Option<TransmissionGrabChain>,
    nested: Option<Box<Renderer>>,
    state: Option<TargetState>,
    since: Option<u32>,
    last_used: u64,
}

#[cfg(feature = "reflector")]
#[derive(Debug)]
struct MirrorSlot {
    target: OffscreenTarget,
    grab: Option<TransmissionGrabChain>,
    /// Blurred mip pyramid of the reflection, kept only while the mirror is rough.
    pyramid: Option<TransmissionGrabChain>,
    surface: ReflectorSurface,
    cache: Option<ReflectionCacheState>,
    last_used: u64,
}

#[derive(Debug)]
struct ProbeSlot {
    probe: CubeProbe,
    /// Target the faces are rendered into; released once a capture-once probe is baked.
    face_target: Option<OffscreenTarget>,
    grab: Option<TransmissionGrabChain>,
    state: Option<CubeCamera>,
    since: Option<u32>,
    last_used: u64,
}

/// Offscreen view state of a [`Renderer`].
#[derive(Debug, Default)]
pub(super) struct OffscreenViews {
    /// Nesting depth of this renderer (`0` for one the application drives).
    depth: u8,
    /// Set while this renderer draws one of its offscreen views.
    pub(super) pass: Option<ViewPass>,
    /// Registry identity of the scene being drawn.
    scene: u64,
    targets: HashMap<ViewKey, TargetSlot>,
    #[cfg(feature = "reflector")]
    mirrors: HashMap<NodeId, MirrorSlot>,
    probes: HashMap<ViewKey, ProbeSlot>,
    #[cfg(feature = "reflector")]
    mirror_pass: Option<ReflectorPass>,
    /// Mirrors to draw in the main view of the current frame.
    #[cfg(feature = "reflector")]
    mirror_draws: Vec<NodeId>,
    /// Water surfaces, some of which reflect a mirrored view of their own.
    pub(super) water: WaterState,
    probe_baker: Option<ProbeBaker>,
    /// Dedicated single-sample, low-shadow-atlas renderer for reflection probes so capturing 6
    /// cube faces neither pays 4x MSAA nor invalidates the main camera's cached shadow atlas.
    probe_renderer: Option<Box<Renderer>>,
    probe_used: Vec<bool>,
    /// Per probed `(scene_id, node)`: the key of the geometry its batch was built from, and its
    /// probe.
    probed_geometry: HashMap<(u64, NodeId), (GeoKey, ViewKey)>,
    next_key: u64,
    views: u32,
    #[cfg(any(feature = "reflector", feature = "water"))]
    pub(super) cached_reflections: u32,
    #[cfg(any(feature = "reflector", feature = "water"))]
    frame_scene_sig: Option<u64>,
    draw_calls: u32,
    triangles: u64,
    uploaded_instances: u32,
}

impl OffscreenViews {
    /// A key for a render-target texture, counting down from `u64::MAX` to stay clear of the
    /// content ids of uploaded textures.
    fn fresh_key(&mut self) -> u64 {
        self.next_key += 1;
        u64::MAX - self.next_key
    }

    fn count(&mut self, stats: RenderStats) {
        self.views += 1 + stats.offscreen_views;
        self.draw_calls = self.draw_calls.saturating_add(stats.draw_calls);
        self.triangles = self.triangles.saturating_add(stats.triangles);
        self.uploaded_instances = self
            .uploaded_instances
            .saturating_add(stats.uploaded_instances);
    }

    #[cfg(feature = "xr")]
    #[inline]
    pub(super) fn reset_frame_counters(&mut self) {
        self.views = 0;
        #[cfg(any(feature = "reflector", feature = "water"))]
        {
            self.cached_reflections = 0;
            self.frame_scene_sig = None;
        }
        self.draw_calls = 0;
        self.triangles = 0;
        self.uploaded_instances = 0;
    }

    /// Lazily computes and memoizes the scene reflection signature for the current frame.
    /// Lazily computes and memoizes the scene reflection signature for the current frame.
    #[cfg(any(feature = "reflector", feature = "water"))]
    pub(super) fn scene_reflection_signature(
        &mut self,
        scene: &Scene,
        worlds: &[glam::Mat4],
        render_origin: glam::DVec3,
        hook_values: Option<&ColorHookValues>,
    ) -> u64 {
        *self.frame_scene_sig.get_or_insert_with(|| {
            scene_reflection_signature(scene, worlds, render_origin, hook_values)
        })
    }

    /// Whether a mesh lit by `probe` is left out of the view being drawn. `probe` is a handle
    /// the scene still resolves (see [`live_probe`]).
    #[inline]
    pub(super) fn hides(&self, probe: Option<CubeCameraId>) -> bool {
        match (self.pass, probe) {
            (Some(pass), Some(probe)) => pass.hide_probe == Some(probe.index()),
            _ => false,
        }
    }

    /// Whether the view currently being prepared is a planar mirror or water reflection pass.
    #[inline]
    pub(super) fn is_mirror_pass(&self) -> bool {
        self.pass.is_some_and(|p| p.mirror)
    }

    /// Optional maximum draw distance for the active offscreen pass (`None` on the main view).
    #[inline]
    pub(super) fn max_draw_distance(&self) -> Option<f32> {
        self.pass.and_then(|p| p.max_draw_distance)
    }

    /// The probe environment that lights the batch `key`, if it is a probed mesh.
    #[inline]
    pub(super) fn probe_env(&self, key: &GeoKey) -> Option<&IblEnvironment> {
        let GeoKey::Probed(scene_id, node) = *key else {
            return None;
        };
        let (_, probe) = self.probed_geometry.get(&(scene_id, node))?;
        self.probes.get(probe).map(|slot| slot.probe.env())
    }

    /// Points the mirrors of the main view at the probe volume of `lit`.
    pub(super) fn set_mirror_probe_light(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        lit: &LitFrameBindings,
    ) {
        #[cfg(feature = "reflector")]
        if let Some(mirror_pass) = &mut self.mirror_pass {
            mirror_pass.set_probe_light(device, uploader, lit.irradiance.as_ref(), lit.tints_fog());
        }
        #[cfg(not(feature = "reflector"))]
        let _ = (device, uploader, lit);
    }

    /// Records the mirrors of the main view into `pass`.
    pub(super) fn draw_mirrors(&self, pass: &mut wgpu::RenderPass<'_>) {
        #[cfg(feature = "reflector")]
        {
            let Some(mirror_pass) = &self.mirror_pass else {
                return;
            };
            for node in &self.mirror_draws {
                if let Some(slot) = self.mirrors.get(node) {
                    mirror_pass.draw(pass, &slot.surface);
                }
            }
        }
        #[cfg(not(feature = "reflector"))]
        let _ = pass;
    }

    /// Adds the offscreen views of this frame, and the mirrors drawn in the main view, to the
    /// main view's `stats`.
    pub(super) fn fold_stats(&self, stats: &mut RenderStats) {
        if self.pass.is_some() {
            return;
        }
        #[cfg(feature = "reflector")]
        let mirrors = if self.mirror_pass.is_some() {
            self.mirror_draws.len() as u32
        } else {
            0
        };
        #[cfg(not(feature = "reflector"))]
        let mirrors = 0u32;
        // Like a mirror, a water surface is one quad.
        let mirrors = mirrors + self.water.draw_count();
        stats.offscreen_views = self.views;
        #[cfg(any(feature = "reflector", feature = "water"))]
        {
            stats.cached_reflections = self.cached_reflections;
        }
        stats.draw_calls = stats
            .draw_calls
            .saturating_add(self.draw_calls)
            .saturating_add(mirrors);
        stats.triangles = stats
            .triangles
            .saturating_add(self.triangles)
            .saturating_add(u64::from(mirrors) * 2);
        // An instanced mesh is written by the first view that draws it, which may be offscreen.
        stats.uploaded_instances = stats
            .uploaded_instances
            .saturating_add(self.uploaded_instances);
    }

    /// Releases the views whose `last_used` frame is no longer `fresh`.
    pub(super) fn evict(&mut self, fresh: impl Fn(u64) -> bool, textures: &mut TextureCache) {
        self.targets.retain(|_, slot| {
            let keep = fresh(slot.last_used);
            if !keep {
                textures.remove_target(slot.key);
            }
            keep
        });
        #[cfg(feature = "reflector")]
        self.mirrors.retain(|_, slot| fresh(slot.last_used));
        self.water.evict(&fresh);
        self.probes.retain(|_, slot| fresh(slot.last_used));
        // While a probe is captured its slot is out of the map; its meshes keep their records.
        if self.pass.is_none() {
            let probes = &self.probes;
            self.probed_geometry
                .retain(|_, (_, probe)| probes.contains_key(probe));
        }
    }

    /// Releases every view and pipeline, for example when the target formats change. Water
    /// keeps its pipelines, which rebuild themselves for new formats.
    pub(super) fn release(&mut self, textures: &mut TextureCache) {
        for slot in self.targets.values() {
            textures.remove_target(slot.key);
        }
        textures.unbind_targets();
        self.targets.clear();
        #[cfg(feature = "reflector")]
        self.mirrors.clear();
        self.probes.clear();
        self.probe_renderer = None;
        #[cfg(feature = "reflector")]
        self.mirror_draws.clear();
        self.probed_geometry.clear();
        #[cfg(feature = "reflector")]
        {
            self.mirror_pass = None;
        }
        self.water.release_views();
    }

    #[cfg(feature = "reflector")]
    pub(super) fn is_mirror_pass_warm(&self) -> bool {
        self.mirror_pass.is_some()
    }

    /// Creates the pass that draws mirrors, unless there is one.
    #[cfg(feature = "reflector")]
    pub(super) fn warm_mirror_pass(
        &mut self,
        device: &wgpu::Device,
        formats: TargetFormats,
        hook: Option<&crate::ColorHookBinding>,
    ) {
        let _ = self
            .mirror_pass
            .get_or_insert_with(|| ReflectorPass::with_hook(device, formats, hook));
    }

    /// Number of offscreen views currently holding GPU targets.
    pub(super) fn live_views(&self) -> usize {
        #[cfg(feature = "reflector")]
        let mirrors = self.mirrors.len();
        #[cfg(not(feature = "reflector"))]
        let mirrors = 0;
        self.targets.len() + mirrors + self.probes.len() + self.water.live_views()
    }
}

fn normalized(formats: TargetFormats) -> TargetFormats {
    TargetFormats {
        samples: formats.samples.max(1),
        ..formats
    }
}

fn view_encoder(device: &wgpu::Device) -> wgpu::CommandEncoder {
    device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("relic-offscreen-view"),
    })
}

/// The reflection probe `entry` is bound to, if `scene` still holds it. A handle from another
/// scene, or one whose camera was removed, binds the mesh to nothing.
#[inline]
pub(super) fn live_probe(scene: &Scene, entry: &MeshEntry) -> Option<CubeCameraId> {
    entry
        .env_probe
        .filter(|probe| scene.cube_camera(*probe).is_some())
}

impl Renderer {
    /// Number of offscreen views (render targets, mirrors, reflection probes) that currently
    /// hold GPU targets. A view unused for the renderer's idle horizon is released.
    pub fn offscreen_view_count(&self) -> usize {
        self.offscreen.live_views()
    }

    /// The batch key of the mesh at `node`: one of its own when the baked reflection probe
    /// `probe` lights it, since image-based lighting is bound per batch. `probe` is a handle the
    /// scene still resolves (see [`live_probe`]); `plain` says the mesh is drawn as an ordinary,
    /// unmorphed [`relic_core::StandardMaterial`] surface.
    pub(super) fn probed_key(
        &mut self,
        scene_id: u64,
        node: NodeId,
        probe: Option<CubeCameraId>,
        key: GeoKey,
        plain: bool,
    ) -> GeoKey {
        let Some(probe) = probe else {
            return key;
        };
        let probe = (self.offscreen.scene, probe.index() as u32);
        if !plain || !self.offscreen.probes.contains_key(&probe) {
            return key;
        }
        let probed = GeoKey::Probed(scene_id, node);
        let previous = self
            .offscreen
            .probed_geometry
            .insert((scene_id, node), (key, probe));
        if previous.is_some_and(|(geometry, _)| geometry != key) {
            self.batches.remove(&probed);
        }
        probed
    }

    /// Draws every offscreen view of `scene` that is due, ahead of the main view from `camera`.
    ///
    /// When `frame_encoder` is provided, offscreen passes that do not alias `self`'s uniform or
    /// instance buffers (such as nested-scene [`RenderTarget`]s when no subsequent mid-frame
    /// submit reads them) record directly into `frame_encoder` to avoid extra `queue.submit`
    /// flushes.
    pub(super) fn render_offscreen_views(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame_encoder: Option<&mut wgpu::CommandEncoder>,
        scene: &Scene,
        camera: &Camera,
    ) {
        if self.offscreen.pass.is_some() {
            return;
        }
        #[cfg(feature = "reflector")]
        self.offscreen.mirror_draws.clear();
        self.offscreen.views = 0;
        #[cfg(any(feature = "reflector", feature = "water"))]
        {
            self.offscreen.cached_reflections = 0;
            self.offscreen.frame_scene_sig = None;
        }
        self.offscreen.draw_calls = 0;
        self.offscreen.triangles = 0;
        self.offscreen.uploaded_instances = 0;
        self.textures.unbind_targets();
        self.offscreen.scene = scene.offscreen_views_id();
        if self.offscreen.depth >= MAX_VIEW_DEPTH {
            return;
        }
        let frame = self.frame + 1;
        // Nested-scene render targets can share the frame's command encoder only when no later
        // mid-frame submit (probes, mirrors, or planar water reflections) could sample them first.
        let targets_can_share = scene.cube_cameras().next().is_none()
            && scene.reflectors().is_empty()
            && !scene
                .waters()
                .iter()
                .any(|w| w.surface.planar_reflection && w.course.is_none());
        let target_encoder = if targets_can_share {
            frame_encoder
        } else {
            None
        };
        self.render_targets(device, queue, target_encoder, scene, frame);
        self.render_probes(device, queue, scene, frame);
        self.render_mirrors(device, queue, scene, camera, frame);
        self.render_water_reflections(device, queue, scene, camera, frame);
    }

    /// Computes (or returns the memoized per-frame) reflection signature of `scene`.
    #[cfg(any(feature = "reflector", feature = "water"))]
    pub(super) fn scene_reflection_signature(
        &mut self,
        scene: &Scene,
        hook_values: Option<&ColorHookValues>,
    ) -> u64 {
        let worlds = if self.floating_origin.has_shifted_worlds_for(scene) {
            self.floating_origin.rel_worlds.as_slice()
        } else {
            scene.graph().world_matrices_slice()
        };
        let ro = self.floating_origin.active_origin.0;
        self.offscreen
            .scene_reflection_signature(scene, worlds, ro, hook_values)
    }

    /// Draws `scene` from `camera` into `target` with this renderer and submits it. `grab` is
    /// the view's own refraction pyramid, swapped in so views of other sizes do not resize the
    /// main one. `after` records what must follow the view in the same submission.
    #[expect(
        clippy::too_many_arguments,
        reason = "one offscreen view: its scene, camera, target, and what it hides"
    )]
    pub(super) fn draw_view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        camera: &Camera,
        target: &OffscreenTarget,
        grab: &mut Option<TransmissionGrabChain>,
        pass: ViewPass,
        hide_target: Option<u64>,
        linear: bool,
        after: impl FnOnce(&Self, &mut wgpu::CommandEncoder),
    ) {
        let saved = (
            self.viewport,
            self.hdr_output,
            self.light_culling,
            self.depth_prepass,
            self.transmission_last_used_frame,
        );
        std::mem::swap(&mut self.transmission_grab, grab);
        self.hdr_output |= linear;
        #[cfg(feature = "compute")]
        let swap_offscreen_clusters = self.light_culling
            && (scene.point_lights().len() + scene.spot_lights().len() > 8)
            && crate::light_clusters::supports_gpu_light_clusters(device);
        #[cfg(feature = "compute")]
        if swap_offscreen_clusters {
            std::mem::swap(
                &mut self.lit_frame.clusters,
                &mut self.lit_frame.offscreen_clusters,
            );
        } else {
            self.light_culling = false;
        }
        #[cfg(not(feature = "compute"))]
        {
            // CPU clusters are binned for the main camera; avoid 1.34 MB write_texture per view.
            self.light_culling = false;
        }
        // Skip the separate depth pre-pass in offscreen reflection/probe views to avoid
        // storing and reloading multisampled depth on TBDR GPUs.
        self.depth_prepass = false;
        self.offscreen.pass = Some(pass);
        self.textures.hide_target(hide_target);

        let saved_origin = self.save_floating_origin_view_state();
        if !pass.mirror {
            self.floating_origin.camera_already_relative = false;
        }
        let mut encoder = view_encoder(device);
        self.encode_into_with_custom_draws_inner(
            device,
            queue,
            &mut encoder,
            scene,
            camera,
            target,
            |_| false,
            |_, _| {},
        );
        after(self, &mut encoder);
        self.staging_belt.finish();
        queue.submit([encoder.finish()]);
        self.staging_belt.recall();

        self.textures.hide_target(None);
        self.offscreen.pass = None;
        self.restore_floating_origin_view_state(saved_origin, false);
        self.offscreen.count(self.stats);
        #[cfg(feature = "compute")]
        if swap_offscreen_clusters {
            std::mem::swap(
                &mut self.lit_frame.clusters,
                &mut self.lit_frame.offscreen_clusters,
            );
        }
        std::mem::swap(&mut self.transmission_grab, grab);
        (
            self.viewport,
            self.hdr_output,
            self.light_culling,
            self.depth_prepass,
            self.transmission_last_used_frame,
        ) = saved;
    }

    fn render_targets(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut frame_encoder: Option<&mut wgpu::CommandEncoder>,
        scene: &Scene,
        frame: u64,
    ) {
        let formats = if self.multiview_mask.is_some() {
            TargetFormats {
                samples: 1,
                ..self.formats
            }
        } else {
            self.formats
        };
        let max_size = device.limits().max_texture_dimension_2d;
        let registry = scene.offscreen_views_id();
        // A target removed from the scene gives its texture back at once.
        let textures = &mut self.textures;
        self.offscreen.targets.retain(|&(owner, index), slot| {
            let live = owner != registry
                || scene
                    .render_targets()
                    .any(|(id, _)| id.index() as u32 == index);
            if !live {
                textures.remove_target(slot.key);
            }
            live
        });
        // Every target that already holds an image is visible to every view, whatever the order
        // they are drawn in: a view sees the others as they were last drawn.
        for (id, _) in scene.render_targets() {
            if let Some(slot) = self.offscreen.targets.get(&(registry, id.index() as u32)) {
                self.textures.bind_target(id.texture(), slot.key);
            }
        }
        for (id, desc) in scene.render_targets() {
            let index = (registry, id.index() as u32);
            let (width, height) = (
                desc.width.clamp(1, max_size),
                desc.height.clamp(1, max_size),
            );
            let reusable = |slot: &TargetSlot| {
                slot.target.width() == width
                    && slot.target.height() == height
                    && slot.target.formats() == normalized(formats)
            };
            let mut slot = match self.offscreen.targets.remove(&index) {
                Some(slot) if reusable(&slot) => slot,
                stale => {
                    if let Some(old) = stale {
                        self.textures.remove_target(old.key);
                    }
                    let target = OffscreenTarget::new(device, width, height, formats);
                    let key = self.offscreen.fresh_key();
                    self.textures.insert_target(
                        key,
                        GpuTexture2D::from_render_target(
                            device,
                            target.resolve_texture(),
                            target.resolve_view(),
                        ),
                    );
                    TargetSlot {
                        target,
                        key,
                        grab: None,
                        nested: None,
                        state: None,
                        since: None,
                        last_used: frame,
                    }
                }
            };
            slot.last_used = frame;
            self.textures.bind_target(id.texture(), slot.key);

            let camera = desc.camera.with_aspect(slot.target.aspect());
            let since = slot.since.map(|n| n.saturating_add(1));
            let changed = !slot
                .state
                .as_ref()
                .is_some_and(|s| s.matches(&camera, desc));
            if desc.refresh.is_due(since) || changed {
                match &desc.scene {
                    None if self.multiview_mask.is_none() => {
                        slot.nested = None;
                        self.draw_view(
                            device,
                            queue,
                            scene,
                            &camera,
                            &slot.target,
                            &mut slot.grab,
                            ViewPass::default(),
                            Some(slot.key),
                            false,
                            |_, _| {},
                        );
                    }
                    other_opt => {
                        let other = other_opt.as_deref().unwrap_or(scene);
                        let depth = self.offscreen.depth + 1;
                        let nested = slot.nested.get_or_insert_with(|| {
                            let mut renderer = Box::new(Self::new(device, formats));
                            renderer.offscreen.depth = depth;
                            renderer
                        });
                        nested.set_color_hook(self.color_hook().cloned());
                        nested.set_hdr_output(self.hdr_output);
                        nested.set_depth_prepass(self.depth_prepass);
                        nested.set_shadow_quality(self.shadow_quality);
                        if let Some(encoder) = frame_encoder.as_deref_mut() {
                            nested.encode_into(
                                device,
                                queue,
                                encoder,
                                other,
                                &camera,
                                &slot.target,
                            );
                        } else {
                            let mut encoder = view_encoder(device);
                            nested.encode_into(
                                device,
                                queue,
                                &mut encoder,
                                other,
                                &camera,
                                &slot.target,
                            );
                            queue.submit([encoder.finish()]);
                        }
                        self.offscreen.count(nested.stats());
                    }
                }
                slot.since = Some(0);
                slot.state = Some(TargetState::of(camera, desc));
            } else {
                slot.since = since;
            }
            self.offscreen.targets.insert(index, slot);
        }
    }

    fn render_probes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        frame: u64,
    ) {
        let registry = scene.offscreen_views_id();
        // A probe removed from the scene stops lighting its meshes at once.
        self.offscreen.probes.retain(|&(owner, index), _| {
            owner != registry
                || scene
                    .cube_cameras()
                    .any(|(id, _)| id.index() as u32 == index)
        });
        if scene.cube_cameras().next().is_none() {
            return;
        }
        // Only probes that light a mesh are captured.
        let mut used = std::mem::take(&mut self.offscreen.probe_used);
        used.clear();
        for probe in scene.meshes().iter().filter_map(|m| live_probe(scene, m)) {
            if probe.index() >= used.len() {
                used.resize(probe.index() + 1, false);
            }
            used[probe.index()] = true;
        }

        let use_probe_renderer = scene.render_targets().next().is_none();
        let formats = if use_probe_renderer || self.multiview_mask.is_some() {
            TargetFormats {
                samples: 1,
                ..self.formats
            }
        } else {
            self.formats
        };
        for (id, cube) in scene.cube_cameras() {
            if !used.get(id.index()).is_some_and(|used| *used) {
                continue;
            }
            let index = (registry, id.index() as u32);
            let _ = self.ibl_cache_mut();
            let baker = self.offscreen.probe_baker.as_ref();
            if !baker.is_some_and(|baker| baker.matches(formats.color)) {
                let baker = ProbeBaker::new(device, self.ibl_cache(), formats.color);
                self.offscreen.probe_baker = Some(baker);
            }
            let resolution = cube
                .resolution
                .clamp(1, device.limits().max_texture_dimension_2d);
            let mut slot = match (
                self.offscreen.probes.remove(&index),
                &self.offscreen.probe_baker,
            ) {
                (Some(slot), _) if slot.probe.matches(resolution, formats.color) => slot,
                (_, Some(baker)) => ProbeSlot {
                    probe: CubeProbe::new(device, self.ibl_cache(), baker, resolution),
                    face_target: None,
                    grab: None,
                    state: None,
                    since: None,
                    last_used: frame,
                },
                (_, None) => continue,
            };
            slot.last_used = frame;

            let since = slot.since.map(|n| n.saturating_add(1));
            if cube.refresh.is_due(since) || slot.state != Some(*cube) {
                let face_target = slot.face_target.get_or_insert_with(|| {
                    OffscreenTarget::new(device, resolution, resolution, formats)
                });
                face_target.ensure_full(device, resolution, resolution, formats);
                let face_target = &*face_target;
                let probe = &slot.probe;
                if use_probe_renderer {
                    let mut pr = self.offscreen.probe_renderer.take().unwrap_or_else(|| {
                        let mut r = Box::new(Self::new(device, formats));
                        r.offscreen.depth = MAX_VIEW_DEPTH;
                        r.set_depth_prepass(false);
                        r.set_shadow_quality(crate::ShadowQuality::Low);
                        r.set_shadow_atlas_size(512);
                        r
                    });
                    pr.set_color_hook(self.color_hook().cloned());
                    pr.set_hdr_output(true);
                    pr.set_light_culling(self.light_culling);
                    pr.floating_origin.explicit_origin = self.floating_origin.explicit_origin;
                    pr.floating_origin.camera_relative = self.floating_origin.camera_relative;
                    for face in 0..6_u32 {
                        let ibl_cache = self.ibl_cache();
                        let baker = self.offscreen.probe_baker.as_ref();
                        pr.draw_view(
                            device,
                            queue,
                            scene,
                            &cube.face_camera(face as usize),
                            face_target,
                            &mut slot.grab,
                            ViewPass {
                                hide_probe: Some(id.index()),
                                mirror: false,
                                max_draw_distance: None,
                            },
                            None,
                            true,
                            |_, encoder| {
                                probe.encode_face_copy(
                                    encoder,
                                    face_target.resolve_texture(),
                                    face,
                                );
                                if face == 5
                                    && let Some(baker) = baker
                                {
                                    probe.encode_bake(encoder, ibl_cache, baker);
                                }
                            },
                        );
                        self.offscreen.count(pr.stats());
                    }
                    self.offscreen.probe_renderer = Some(pr);
                } else {
                    let saved_shadow_quality = self.shadow_quality;
                    self.shadow_quality = crate::ShadowQuality::Low;
                    for face in 0..6_u32 {
                        self.draw_view(
                            device,
                            queue,
                            scene,
                            &cube.face_camera(face as usize),
                            face_target,
                            &mut slot.grab,
                            ViewPass {
                                hide_probe: Some(id.index()),
                                mirror: false,
                                max_draw_distance: None,
                            },
                            None,
                            true,
                            |renderer, encoder| {
                                probe.encode_face_copy(
                                    encoder,
                                    face_target.resolve_texture(),
                                    face,
                                );
                                if face == 5
                                    && let Some(baker) = &renderer.offscreen.probe_baker
                                {
                                    probe.encode_bake(encoder, renderer.ibl_cache(), baker);
                                }
                            },
                        );
                    }
                    self.shadow_quality = saved_shadow_quality;
                }
                slot.since = Some(0);
                slot.state = Some(*cube);
                if cube.refresh == RefreshPolicy::Once {
                    slot.face_target = None;
                    slot.grab = None;
                }
            } else {
                slot.since = since;
            }
            self.offscreen.probes.insert(index, slot);
        }
        self.offscreen.probe_used = used;
    }

    #[cfg(feature = "reflector")]
    fn render_mirrors(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        camera: &Camera,
        frame: u64,
    ) {
        if scene.reflectors().is_empty() {
            return;
        }
        let formats = if self.multiview_mask.is_some() {
            TargetFormats {
                samples: 1,
                ..self.formats
            }
        } else {
            self.formats
        };
        let [view_w, view_h] = self.viewport;
        let frustum = Frustum::from_camera(camera);
        // The pass is taken out while the reflections render, so no view draws a mirror.
        let mirror_pass =
            self.offscreen.mirror_pass.take().unwrap_or_else(|| {
                ReflectorPass::with_hook(device, formats, self.color_hook.as_ref())
            });

        let hook_values = self.active_hook_values(scene);
        let visible_nodes = scene.graph().world_visibility_slice();
        for entry in scene.reflectors() {
            if self.offscreen.mirror_draws.len() >= MAX_REFLECTORS {
                break;
            }
            if !visible_nodes
                .get(entry.node.index())
                .copied()
                .unwrap_or(false)
            {
                continue;
            }
            let world = self.scene_world_matrix(scene, entry.node);
            let half = Vec3::new(entry.size.x * 0.5, 0.0, entry.size.y * 0.5);
            if !frustum.intersects_aabb(&transform_aabb(Aabb::new(-half, half), world)) {
                continue;
            }
            let point = world.transform_point3(Vec3::ZERO);
            let normal = world.transform_vector3(Vec3::Y);
            let Some(mirrored) = mirror_camera(camera, point, normal, entry.clip_bias) else {
                continue;
            };

            let scale = entry.resolution_scale.clamp(0.05, 1.0);
            let width = ((view_w * scale).round() as u32).max(1);
            let height = ((view_h * scale).round() as u32).max(1);
            let mut slot = self
                .offscreen
                .mirrors
                .remove(&entry.node)
                .unwrap_or_else(|| MirrorSlot {
                    target: OffscreenTarget::new(device, width, height, formats),
                    grab: None,
                    pyramid: None,
                    surface: mirror_pass.create_surface(device),
                    cache: None,
                    last_used: frame,
                });
            slot.last_used = frame;

            let has_pyramid = entry.roughness > 1e-3;
            let policy = ReflectionCachePolicy {
                motion_threshold: entry.cache_motion_threshold,
                redraw_interval: entry.redraw_interval,
            };
            let scene_sig = policy
                .needs_scene_signature()
                .then(|| self.scene_reflection_signature(scene, hook_values));
            let key = ReflectionKey {
                scene: scene.id(),
                mirrored,
                width,
                height,
                formats: normalized(formats),
                plane_point: point,
                plane_normal: normal.normalize_or(Vec3::Y),
                clip_bias: entry.clip_bias,
                max_draw_distance: entry.max_draw_distance,
                has_pyramid,
                scene_sig,
            };

            let reused = slot
                .cache
                .as_mut()
                .is_some_and(|cache| cache.should_reuse(&key, policy));
            let sample_mirrored = if reused {
                self.offscreen.cached_reflections += 1;
                slot.cache
                    .as_ref()
                    .map_or(mirrored, |cache| *cache.mirrored())
            } else {
                slot.target.ensure_full(device, width, height, formats);
                if has_pyramid {
                    slot.pyramid
                        .get_or_insert_with(|| TransmissionGrabChain::new(device, width, height));
                } else {
                    slot.pyramid = None;
                }

                let (target, pyramid) = (&slot.target, &mut slot.pyramid);
                self.draw_view(
                    device,
                    queue,
                    scene,
                    &mirrored,
                    target,
                    &mut slot.grab,
                    ViewPass {
                        hide_probe: None,
                        mirror: true,
                        max_draw_distance: entry.max_draw_distance,
                    },
                    None,
                    false,
                    |_, encoder| {
                        if let Some(pyramid) = pyramid {
                            pyramid.capture_target(device, queue, encoder, target);
                        }
                    },
                );
                slot.cache = Some(ReflectionCacheState::from_key(&key));
                mirrored
            };

            let (reflection, sampler, mips) = match &slot.pyramid {
                Some(pyramid) => (pyramid.view(), pyramid.sampler(), pyramid.mip_count()),
                None => (slot.target.resolve_view(), mirror_pass.sampler(), 1),
            };
            let uniforms =
                ReflectorUniforms::new(entry, world, camera, &sample_mirrored, mips, scene.fog)
                    .with_time(scene.time);
            slot.surface
                .upload(device, queue, &mirror_pass, &uniforms, reflection, sampler);
            self.offscreen.mirror_draws.push(entry.node);
            self.offscreen.mirrors.insert(entry.node, slot);
        }
        self.offscreen.mirror_pass = Some(mirror_pass);
    }

    #[cfg(not(feature = "reflector"))]
    fn render_mirrors(
        &mut self,
        _device: &wgpu::Device,
        _queue: &wgpu::Queue,
        _scene: &Scene,
        _camera: &Camera,
        _frame: u64,
    ) {
    }
}
