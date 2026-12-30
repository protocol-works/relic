//! Water surfaces of a frame ([`relic_core::Water`]): which are in view, the mirrored views
//! some of them reflect, and the copy of the scene behind them. Which views show the scene
//! through the water is described on [`relic_core::Water`].

#[cfg(feature = "water")]
use std::collections::HashMap;

#[cfg(feature = "water")]
use glam::{Mat4, Vec3};
#[cfg(feature = "water")]
use relic_core::{Aabb, Frustum, NodeId, WaterEntry, mirror_camera, transform_aabb};
use relic_core::{Camera, Scene};

use super::Renderer;
#[cfg(feature = "water")]
use super::offscreen::ViewPass;
#[cfg(feature = "water")]
use super::reflector_cache::{ReflectionCachePolicy, ReflectionCacheState, ReflectionKey};
use super::texture_cache::TextureCache;
#[cfg(feature = "water")]
use crate::color_hook::ColorHookBinding;
#[cfg(feature = "water")]
use crate::context::TargetFormats;
#[cfg(feature = "water")]
use crate::depth_copy::SceneDepthCopy;
use crate::ibl::{IblEnvironment, TransmissionGrabChain};
use crate::target::OffscreenTarget;
#[cfg(feature = "water")]
use crate::texture::GpuTexture2D;
#[cfg(feature = "water-ripples")]
use crate::water::ripples::{WaterRippleSim, WaterRippleSimPass};
#[cfg(feature = "water")]
use crate::water::{MAX_WATER_REFLECTIONS, WaterInputs, WaterPass, WaterSurfaceGpu, WaterUniforms};

/// Texels along each side of the built-in ripple normal map.
#[cfg(feature = "water")]
const RIPPLE_MAP_SIZE: u32 = 256;

#[cfg(feature = "water")]
#[derive(Debug)]
struct SurfaceSlot {
    gpu: WaterSurfaceGpu,
    last_used: u64,
}

#[cfg(feature = "water")]
#[derive(Debug)]
struct ReflectionSlot {
    target: OffscreenTarget,
    grab: Option<TransmissionGrabChain>,
    cache: Option<ReflectionCacheState>,
    last_used: u64,
}

/// Minimum base perceptual roughness on a transmissive material before blurred downsample mips
/// (`mip 1..=4`) are generated on [`TransmissionGrabChain`]. Clear glass / prisms / diamonds
/// (`roughness < 0.08`, no roughness map) sample `mip 0` directly, skipping all 4 mip passes.
pub(super) const TRANSMISSIVE_MIP_ROUGHNESS_MIN: f32 = 0.08;

/// Returns `true` when a transmissive material requires the blurred [`TransmissionGrabChain`]
/// mip pyramid rather than `mip 0` alone.
#[inline]
pub(super) const fn material_needs_transmission_mips(m: &relic_core::StandardMaterial) -> bool {
    m.roughness_map.is_some() || m.roughness >= TRANSMISSIVE_MIP_ROUGHNESS_MIN
}

/// How much of the opaque scene a frame copies for what it draws over it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum SceneCapture {
    /// Nothing reads the opaque scene.
    #[default]
    None,
    /// Only `mip 0` is read (water or clear low-roughness `< 0.08` refractive glass): copies the
    /// resolved opaque scene without running the blurred mip-downsample passes.
    Copy,
    /// Rough refractive meshes (`roughness >= 0.08` or roughness-mapped) read the blurred mip
    /// pyramid: copies `mip 0` and downsamples `mip 1..=4`.
    Pyramid,
}

impl SceneCapture {
    /// What a frame needs when `transmissive` meshes (`transmissive_needs_mips` if any has
    /// `roughness >= 0.08` or a roughness map) and water that `water_captures` are drawn.
    pub(super) const fn of(
        transmissive: bool,
        transmissive_needs_mips: bool,
        water_captures: bool,
    ) -> Self {
        match (transmissive, transmissive_needs_mips, water_captures) {
            (true, true, _) => Self::Pyramid,
            (true, false, _) | (false, _, true) => Self::Copy,
            (false, _, false) => Self::None,
        }
    }

    /// Whether the frame copies the opaque scene at all, which splits its main pass in two.
    pub(super) const fn any(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Whether the copy needs its blurred mips.
    pub(super) const fn needs_mips(self) -> bool {
        matches!(self, Self::Pyramid)
    }
}

/// Water state of a [`Renderer`].
///
/// The pipelines and the built-in ripple map outlive the waters: they are built once and kept
/// when the views are released, while each surface's buffers, the mirrored views and the depth
/// copy's texture go with the water.
#[cfg(feature = "water")]
#[derive(Debug, Default)]
pub(super) struct WaterState {
    /// Rebuilt when the target formats change.
    pass: Option<WaterPass>,
    /// The built-in ripple normal map, uploaded when the first water comes into view.
    ripples: Option<GpuTexture2D>,
    depth: Option<SceneDepthCopy>,
    surfaces: HashMap<NodeId, SurfaceSlot>,
    reflections: HashMap<NodeId, ReflectionSlot>,
    #[cfg(feature = "water-ripples")]
    ripple_sim_pass: Option<WaterRippleSimPass>,
    #[cfg(feature = "water-ripples")]
    ripple_sims: HashMap<NodeId, WaterRippleSim>,
    /// Waters whose mirrored view was drawn this frame, with that view's world → clip matrix.
    reflected: Vec<(NodeId, Mat4)>,
    /// Waters in the view being prepared, with the key of their own ripple map if they have one.
    draws: Vec<(NodeId, Option<u64>)>,
    /// The water whose mirrored view is being drawn; it is left out of that view.
    reflecting: Option<NodeId>,
    /// Whether the view being prepared captures the scene behind its water.
    captures: bool,
    /// Whether refractive meshes are to show the water of that view (see `WaterSurface::behind_glass`).
    behind_glass: bool,
    last_used: u64,
}

/// Zero-sized stub when the `water` feature is disabled.
#[cfg(not(feature = "water"))]
#[derive(Debug, Default)]
pub(super) struct WaterState {}

/// What the frame offers the water of the view being uploaded.
#[cfg_attr(
    not(feature = "water"),
    expect(
        dead_code,
        reason = "fields are read only when the `water` feature is enabled"
    )
)]
pub(super) struct WaterFrame<'a> {
    pub(super) environment: Option<&'a IblEnvironment>,
    pub(super) grab: Option<&'a TransmissionGrabChain>,
    pub(super) textures: &'a TextureCache,
    pub(super) right_camera: Option<&'a Camera>,
    pub(super) hdr_output: bool,
    pub(super) direct_exposure: f32,
    pub(super) frame: u64,
}

/// World matrix of `entry` if it is shown and inside `frustum`.
#[cfg(feature = "water")]
fn in_view(scene: &Scene, worlds: &[Mat4], entry: &WaterEntry, frustum: &Frustum) -> Option<Mat4> {
    let graph = scene.graph();
    if !graph
        .world_visibility_slice()
        .get(entry.node.index())
        .copied()
        .unwrap_or(false)
    {
        return None;
    }
    let world = worlds
        .get(entry.node.index())
        .copied()
        .unwrap_or(Mat4::IDENTITY);
    let local = entry.course.as_ref().map_or_else(
        || {
            let half = Vec3::new(entry.size.x * 0.5, 0.0, entry.size.y * 0.5);
            Aabb::new(-half, half)
        },
        |course| course.bounds(),
    );
    frustum
        .intersects_aabb(&transform_aabb(local, world))
        .then_some(world)
}

#[cfg(feature = "water")]
impl WaterState {
    /// Number of mirrored views currently holding GPU targets.
    pub(super) fn live_views(&self) -> usize {
        self.reflections.len()
    }

    /// Number of water surfaces drawn in the view last prepared.
    pub(super) fn draw_count(&self) -> u32 {
        self.draws.len() as u32
    }

    /// Nodes of the water surfaces drawn in the view last prepared.
    pub(super) fn drawn_nodes(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.draws.iter().map(|&(node, _)| node)
    }

    /// The vertices of each of [`Self::drawn_nodes`], `None` where there are none to draw.
    pub(super) fn drawn_vertices(&self) -> impl Iterator<Item = Option<(&wgpu::Buffer, u32)>> {
        self.draws.iter().map(|(node, _)| {
            let slot = self.surfaces.get(node)?;
            self.pass.as_ref()?.vertices(&slot.gpu)
        })
    }

    pub(super) fn compiled_pipeline_count(&self) -> usize {
        let base = usize::from(self.pass.is_some());
        #[cfg(feature = "water-ripples")]
        let base = base + usize::from(self.ripple_sim_pass.is_some());
        base
    }

    #[inline]
    pub(super) fn touch(&mut self, frame: u64) {
        self.last_used = frame;
    }

    #[inline]
    pub(super) fn is_pass_warm(
        &self,
        formats: TargetFormats,
        multiview_mask: Option<std::num::NonZeroU32>,
    ) -> bool {
        self.pass
            .as_ref()
            .is_some_and(|pass| pass.draws_into(formats, multiview_mask))
    }

    pub(super) fn build_pass(
        device: &wgpu::Device,
        formats: TargetFormats,
        multiview_mask: Option<std::num::NonZeroU32>,
        hook: Option<&ColorHookBinding>,
    ) -> WaterPass {
        WaterPass::new_with_multiview(device, formats, multiview_mask, hook)
    }

    /// Drops the pipeline made for another colour hook, which [`Self::release_views`] keeps.
    pub(super) fn drop_pass(&mut self) {
        self.pass = None;
    }

    pub(super) fn install_pass(&mut self, pass: WaterPass) {
        self.pass = Some(pass);
    }

    #[inline]
    pub(super) fn has_ripples(&self) -> bool {
        self.ripples.is_some()
    }

    pub(super) fn ensure_ripples(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        textures: &TextureCache,
    ) {
        if self.ripples.is_none() {
            self.ripples = Some(textures.upload(
                device,
                queue,
                "relic-water-ripples",
                &relic_core::ripple_normal_map(RIPPLE_MAP_SIZE),
            ));
        }
    }

    #[cfg(feature = "water-ripples")]
    #[inline]
    pub(super) fn is_ripple_sim_warm(&self) -> bool {
        self.ripple_sim_pass.is_some()
    }

    #[cfg(feature = "water-ripples")]
    pub(super) fn build_ripple_sim(device: &wgpu::Device) -> WaterRippleSimPass {
        WaterRippleSimPass::new(device)
    }

    #[cfg(feature = "water-ripples")]
    pub(super) fn install_ripple_sim(&mut self, pass: WaterRippleSimPass) {
        self.ripple_sim_pass = Some(pass);
    }

    /// Releases what has not been used since a frame that is no longer `fresh`.
    pub(super) fn evict(&mut self, fresh: impl Fn(u64) -> bool) {
        self.surfaces.retain(|_, slot| fresh(slot.last_used));
        self.reflections.retain(|_, slot| fresh(slot.last_used));
        #[cfg(feature = "water-ripples")]
        self.ripple_sims.retain(|_, sim| fresh(sim.last_used));
        if !fresh(self.last_used)
            && let Some(depth) = &mut self.depth
        {
            depth.release_texture();
        }
    }

    /// Releases every surface, mirrored view and the depth copy's texture, and keeps the
    /// pipelines and the built-in ripple map for the next water.
    pub(super) fn release_views(&mut self) {
        self.surfaces.clear();
        self.reflections.clear();
        #[cfg(feature = "water-ripples")]
        self.ripple_sims.clear();
        self.reflected.clear();
        self.draws.clear();
        self.reflecting = None;
        self.captures = false;
        if let Some(depth) = &mut self.depth {
            depth.release_texture();
        }
    }

    /// Steps the 2D shallow-water ripple simulation for each visible water surface with
    /// [`relic_core::WaterSurface::ripples_sim`] enabled. Does zero work and allocates nothing
    /// when no visible surface enables ripple simulation.
    #[cfg(feature = "water-ripples")]
    pub(super) fn step_ripples(
        &mut self,
        device: &wgpu::Device,
        belt: &mut crate::upload::StagingBelt,
        encoder: &mut wgpu::CommandEncoder,
        (scene, worlds): (&Scene, &[Mat4]),
        frame: u64,
    ) {
        let mut any_sim = false;
        for (node, _) in &self.draws {
            let Some(entry) = scene.waters().iter().find(|w| w.node == *node) else {
                continue;
            };
            if entry.surface.ripples_sim && entry.course.is_none() {
                any_sim = true;
            } else {
                self.ripple_sims.remove(node);
            }
        }
        if !any_sim {
            return;
        }
        let sim_pass = self
            .ripple_sim_pass
            .get_or_insert_with(|| WaterRippleSimPass::new(device));
        let pending = scene.water_ripples();
        let latest_seq = scene.water_ripple_seq();
        for (node, _) in &self.draws {
            let Some(entry) = scene.waters().iter().find(|w| w.node == *node) else {
                continue;
            };
            if !entry.surface.ripples_sim || entry.course.is_some() {
                continue;
            }
            let sim = self
                .ripple_sims
                .entry(*node)
                .or_insert_with(|| sim_pass.create_sim(device, scene.id(), frame));
            let world = worlds.get(node.index()).copied().unwrap_or(Mat4::IDENTITY);
            sim.advance(
                belt,
                encoder,
                sim_pass,
                entry,
                world,
                scene.id(),
                entry.surface.time(scene.time),
                latest_seq,
                pending,
                frame,
            );
        }
    }

    /// Writes the uniforms of the waters in view and binds the images each one reads.
    /// `main_view` says the view is the one the mirrored views of this frame were drawn for.
    pub(super) fn upload(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        (scene, worlds): (&Scene, &[Mat4]),
        camera: &Camera,
        main_view: bool,
        frame: WaterFrame<'_>,
    ) {
        let (Some(pass), Some(ripples)) = (&self.pass, &self.ripples) else {
            return;
        };
        for (node, ripple_key) in &self.draws {
            let Some(entry) = scene.waters().iter().find(|w| w.node == *node) else {
                continue;
            };
            let ripple_map = frame.textures.get(*ripple_key).unwrap_or(ripples);
            let mut views = pass.views(ripple_map.view());
            let mut inputs = WaterInputs {
                hdr_output: frame.hdr_output,
                direct_exposure: frame.direct_exposure,
                ..WaterInputs::default()
            };
            let mirrored = self.reflected.iter().find(|(n, _)| n == node);
            if main_view
                && let Some((_, view_proj)) = mirrored
                && let Some(slot) = self.reflections.get(node)
            {
                views.reflection = slot.target.resolve_view().clone();
                inputs.mirror_view_proj = Some(*view_proj);
            }
            if self.captures
                && let (Some(grab), Some(depth)) = (
                    frame.grab,
                    self.depth.as_ref().and_then(SceneDepthCopy::view),
                )
            {
                views.scene_color = grab.view().clone();
                views.scene_depth = depth.clone();
                inputs.scene_behind = true;
            }
            if let Some(environment) = frame.environment {
                views.environment = environment.prefiltered_view().clone();
                inputs.environment = true;
            }
            #[cfg(feature = "water-ripples")]
            if entry.surface.ripples_sim
                && let Some(sim) = self.ripple_sims.get(node)
            {
                views.sim_ripples = sim.current_view().clone();
                inputs.ripples_sim = true;
            }
            let world = worlds.get(node.index()).copied().unwrap_or(Mat4::IDENTITY);
            let mut uniforms = WaterUniforms::new(entry, world, scene, camera, inputs);
            if let Some(right_cam) = frame.right_camera {
                uniforms = uniforms.with_right_eye(right_cam);
            }
            let slot = self.surfaces.entry(*node).or_insert_with(|| SurfaceSlot {
                gpu: pass.create_surface(device),
                last_used: frame.frame,
            });
            slot.last_used = frame.frame;
            slot.gpu.follow(device, entry.course.as_ref());
            slot.gpu.upload(
                device,
                uploader,
                pass,
                &uniforms,
                views,
                ripple_map.sampler(),
            );
        }
    }

    /// Records the copy of `target`'s depth the water of this view reads.
    pub(super) fn capture_depth(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenTarget,
    ) {
        if self.captures
            && let Some(depth) = &mut self.depth
        {
            depth.capture(device, encoder, target);
        }
    }

    /// Whether refractive meshes of the view last prepared are to show its water.
    pub(super) const fn is_behind_glass(&self) -> bool {
        self.captures && self.behind_glass
    }

    /// Records the waters of the view last prepared into `pass`.
    pub(super) fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        let Some(water_pass) = &self.pass else {
            return;
        };
        for (node, _) in &self.draws {
            if let Some(slot) = self.surfaces.get(node) {
                water_pass.draw(pass, &slot.gpu);
            }
        }
    }
}

#[cfg(not(feature = "water"))]
impl WaterState {
    pub(super) fn live_views(&self) -> usize {
        0
    }

    pub(super) fn draw_count(&self) -> u32 {
        0
    }

    #[inline]
    pub(super) const fn compiled_pipeline_count(&self) -> usize {
        0
    }

    pub(super) fn evict(&mut self, _fresh: impl Fn(u64) -> bool) {}

    pub(super) fn release_views(&mut self) {}

    pub(super) fn drop_pass(&mut self) {}

    pub(super) fn upload(
        &mut self,
        _device: &wgpu::Device,
        _uploader: &mut crate::upload::BufferUploader<'_>,
        _scene_and_worlds: (&Scene, &[glam::Mat4]),
        _camera: &Camera,
        _main_view: bool,
        _frame: WaterFrame<'_>,
    ) {
    }

    pub(super) fn capture_depth(
        &mut self,
        _device: &wgpu::Device,
        _encoder: &mut wgpu::CommandEncoder,
        _target: &OffscreenTarget,
    ) {
    }

    pub(super) const fn is_behind_glass(&self) -> bool {
        false
    }

    pub(super) fn draw(&self, _pass: &mut wgpu::RenderPass<'_>) {}
}

#[cfg(feature = "water")]
impl Renderer {
    /// Draws the mirrored view of each water in view that reflects the scene itself.
    pub(super) fn render_water_reflections(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        camera: &Camera,
        frame: u64,
    ) {
        self.offscreen.water.reflected.clear();
        if scene.waters().is_empty() {
            return;
        }
        let formats = self.formats;
        let hook_values = self.active_hook_values(scene);
        let [view_w, view_h] = self.viewport;
        let frustum = Frustum::from_camera(camera);
        for entry in scene.waters() {
            if !entry.surface.planar_reflection || entry.course.is_some() {
                continue;
            }
            if self.offscreen.water.reflected.len() >= MAX_WATER_REFLECTIONS {
                break;
            }
            let Some(world) = in_view(scene, self.scene_worlds(scene), entry, &frustum) else {
                continue;
            };
            let point = world.transform_point3(Vec3::ZERO);
            let normal = world.transform_vector3(Vec3::Y);
            let Some(mirrored) = mirror_camera(camera, point, normal, entry.surface.clip_bias)
            else {
                continue;
            };
            let scale = entry.surface.resolution_scale.clamp(0.05, 1.0);
            let width = ((view_w * scale).round() as u32).max(1);
            let height = ((view_h * scale).round() as u32).max(1);
            let mut slot = self
                .offscreen
                .water
                .reflections
                .remove(&entry.node)
                .unwrap_or_else(|| ReflectionSlot {
                    target: OffscreenTarget::new(device, width, height, formats),
                    grab: None,
                    cache: None,
                    last_used: frame,
                });
            slot.last_used = frame;

            let policy = ReflectionCachePolicy {
                motion_threshold: entry.surface.cache_motion_threshold,
                redraw_interval: entry.surface.redraw_interval,
            };
            let scene_sig = policy
                .needs_scene_signature()
                .then(|| self.scene_reflection_signature(scene, hook_values));
            let normalized_formats = TargetFormats {
                samples: formats.samples.max(1),
                ..formats
            };
            let key = ReflectionKey {
                scene: scene.id(),
                mirrored,
                width,
                height,
                formats: normalized_formats,
                plane_point: point,
                plane_normal: normal.normalize_or(Vec3::Y),
                clip_bias: entry.surface.clip_bias,
                max_draw_distance: entry.surface.max_draw_distance,
                has_pyramid: false,
                scene_sig,
            };

            let reused = slot
                .cache
                .as_mut()
                .is_some_and(|cache| cache.should_reuse(&key, policy));
            let sample_view_proj = if reused {
                self.offscreen.cached_reflections += 1;
                slot.cache
                    .as_ref()
                    .map_or(mirrored.view_proj(), |cache| cache.mirrored().view_proj())
            } else {
                slot.target.ensure_full(device, width, height, formats);
                self.offscreen.water.reflecting = Some(entry.node);
                self.draw_view(
                    device,
                    queue,
                    scene,
                    &mirrored,
                    &slot.target,
                    &mut slot.grab,
                    ViewPass {
                        hide_probe: None,
                        mirror: true,
                        max_draw_distance: entry.surface.max_draw_distance,
                    },
                    None,
                    false,
                    |_, _| {},
                );
                self.offscreen.water.reflecting = None;
                slot.cache = Some(ReflectionCacheState::from_key(&key));
                mirrored.view_proj()
            };
            self.offscreen
                .water
                .reflected
                .push((entry.node, sample_view_proj));
            self.offscreen.water.reflections.insert(entry.node, slot);
        }
    }

    /// Finds the waters `camera` sees and readies what drawing them needs. `capture` says the
    /// frame is drawn into a full target, whose opaque scene can be copied for the water to
    /// show; the result is whether that copy is wanted.
    pub(super) fn collect_water(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        worlds: &[Mat4],
        camera: &Camera,
        capture: bool,
    ) -> bool {
        let frame = self.frame;
        let formats: TargetFormats = self.formats;
        let main_view = self.offscreen.pass.is_none();
        let water = &mut self.offscreen.water;
        water.draws.clear();
        water.captures = false;
        water.behind_glass = false;
        if scene.waters().is_empty() {
            return false;
        }
        let frustum = Frustum::from_camera(camera);
        for entry in scene.waters() {
            if water.reflecting == Some(entry.node)
                || in_view(scene, worlds, entry, &frustum).is_none()
            {
                continue;
            }
            let ripple_key =
                self.textures
                    .resolve(device, queue, scene, entry.surface.normal_map, frame);
            if let Some(key) = ripple_key {
                self.textures.record_demand(key, f32::INFINITY, frame);
            }
            water.draws.push((entry.node, ripple_key));
            water.behind_glass |= entry.surface.behind_glass;
        }
        if water.draws.is_empty() {
            return false;
        }
        water.last_used = frame;
        if !water
            .pass
            .as_ref()
            .is_some_and(|pass| pass.draws_into(formats, self.multiview_mask))
        {
            water.pass = Some(WaterPass::new_with_multiview(
                device,
                formats,
                self.multiview_mask,
                self.color_hook.as_ref(),
            ));
        }
        if water.ripples.is_none() {
            water.ripples = Some(self.textures.upload(
                device,
                queue,
                "relic-water-ripples",
                &relic_core::ripple_normal_map(RIPPLE_MAP_SIZE),
            ));
        }
        if capture && main_view && self.water_scene_capture {
            let width = (self.viewport[0].round() as u32).max(1);
            let height = (self.viewport[1].round() as u32).max(1);
            let samples = formats.samples.max(1);
            let depth = match water.depth.take() {
                Some(depth) if depth.reads(samples) => depth,
                _ => SceneDepthCopy::new(device, samples),
            };
            water.depth.insert(depth).ensure_size(device, width, height);
            water.captures = true;
        }
        water.captures
    }
}

#[cfg(not(feature = "water"))]
impl Renderer {
    pub(super) fn render_water_reflections(
        &mut self,
        _device: &wgpu::Device,
        _queue: &wgpu::Queue,
        _scene: &Scene,
        _camera: &Camera,
        _frame: u64,
    ) {
    }

    pub(super) fn collect_water(
        &mut self,
        _device: &wgpu::Device,
        _queue: &wgpu::Queue,
        _scene: &Scene,
        _worlds: &[glam::Mat4],
        _camera: &Camera,
        _capture: bool,
    ) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::SceneCapture;

    #[test]
    fn water_and_clear_glass_copy_mip0_only_while_rough_glass_builds_blurred_mips() {
        use relic_core::StandardMaterial;

        assert_eq!(SceneCapture::of(false, false, false), SceneCapture::None);
        assert!(!SceneCapture::None.any());
        let water = SceneCapture::of(false, false, true);
        assert!(water.any() && !water.needs_mips(), "water reads mip 0 only");

        let clear_glass = StandardMaterial::refractive_glass(0xd8f3ff, 1.52, 0.04);
        assert!(!super::material_needs_transmission_mips(&clear_glass));
        let frosted_glass = StandardMaterial::refractive_glass(0xd8f3ff, 1.52, 0.22);
        assert!(super::material_needs_transmission_mips(&frosted_glass));

        for water_captures in [false, true] {
            let clear = SceneCapture::of(true, false, water_captures);
            assert!(
                clear.any() && !clear.needs_mips(),
                "clear glass (roughness < 0.08) reads mip 0 without downsample mips"
            );
            let rough = SceneCapture::of(true, true, water_captures);
            assert!(
                rough.any() && rough.needs_mips(),
                "frosted glass blurs by roughness across the mip pyramid"
            );
        }
    }
}
