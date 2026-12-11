//! Scene selection presets, camera framing, 60-frame rolling frame-time sparkline stats, and
//! [`RenderStatsSnapshot`] telemetry shared across `demo` and `rune-embed`.

use relic_core::glam::{Mat4, Vec2, Vec3};
use relic_core::{Camera, Frustum, Geometry, Scene, transform_aabb};

use crate::catalog::SceneGroup;
use crate::feature::FeatureId;
use crate::materials::MATERIALS_BG_HEX;
use crate::sculpture::RELIC_BG_HEX;
use crate::tier1_lab::TIER1_BG_HEX;
use crate::tier2_lab::TIER2_BG_HEX;
use crate::tier3_studio::TIER3_BG_HEX;
use crate::tier4_arena::TIER4_BG_HEX;

/// Number of frame-time samples retained in [`FrameStats`]'s rolling sparkline ring buffer.
pub const FRAME_HISTORY_LEN: usize = 60;

/// Stacks and slices matching `relic-render`'s shared unit sphere batch (`44 × 68 × 2` triangles).
const RENDERER_SPHERE_TRIANGLES: u64 = 44 * 68 * 2;

/// Camera orbit target and lens preset for a showcase scene.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraPreset {
    /// World-space orbit target (`SpringCamera` focus).
    pub focus: Vec3,
    /// Horizontal orbit yaw in radians.
    pub yaw: f32,
    /// Vertical elevation pitch in radians.
    pub pitch: f32,
    /// Distance from [`Self::focus`] to the camera eye.
    pub distance: f32,
    /// Vertical field of view in radians.
    pub fov_y: f32,
}

impl CameraPreset {
    /// This framing moved aside for a host with a scene menu on the left and a wider control
    /// panel on the right: the subject shifts left of center and the camera backs off so it
    /// still fits between them.
    #[must_use]
    pub fn beside_hud(self) -> Self {
        self.shifted(1.2, 0.055)
    }

    /// This framing moved aside for a host with a scene menu on the left: the subject shifts a
    /// little right and the camera backs off so nothing at the left edge sits under the menu.
    #[must_use]
    pub fn beside_menu(self) -> Self {
        self.shifted(1.07, -0.034)
    }

    /// Scales the distance and slides the focus along camera right by `slide × distance`
    /// (positive moves the subject left on screen).
    fn shifted(self, distance_scale: f32, slide: f32) -> Self {
        let distance = self.distance * distance_scale;
        let right = Vec3::new(self.yaw.cos(), 0.0, -self.yaw.sin());
        Self {
            focus: self.focus + right * (distance * slide),
            distance,
            ..self
        }
    }
}

/// Active interactive showcase scene shared across `examples/demo` and `examples/rune-embed`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SceneKind {
    /// Scene 1 (`Sculpture`): 492-ingot 3D beveled liquid-gold `RELIC` sculpture with shatter and spiral rebuild.
    #[default]
    Sculpture,
    /// Scene 2 (`Materials`): 6-sphere Cook-Torrance GGX PBR Materials Studio with click-to-focus inspection.
    Materials,
    /// Scene 3 (`Raycast`): exact triangle raycast inspector, shadows, custom WGSL plasma, and `0..=128` lights / `0..=250k` particles.
    Tier1Lab,
    /// Scene 4 (`PostFX`): animated glTF/GLB rig, OBJ crystal, morph orb, LODs, culling, and HDR Bloom/SSAO/ACES/AgX PostFX.
    Tier2Lab,
    /// Scene 5 (`Studio`): HDR IBL skybox, physical clearcoat/refraction/sheen/cutout, CSM & point shadows, 3D gizmos, decals, outlines, and 2D HUD anchors.
    Tier3Studio,
    /// Scene 6 (`Physics`): deterministic `PhysicsWorld` rigid bodies & joints plus opt-in 1,048,576 zero-copy WebGPU compute particles & PBD spring cloth.
    Tier4Arena,
    /// A single-topic scene from the [feature registry](crate::feature::FEATURES).
    Feature(FeatureId),
}

impl SceneKind {
    /// Parses CLI scene names (`1`/`relic`/`sculpture`, `2`/`materials`, `3`/`raycast`/`lighting`,
    /// `4`/`postfx`/`animation`, `5`/`studio`/`ibl`, `6`/`physics`/`arena`/`compute`, plus legacy
    /// `tier1..tier4` and `tier-1..tier-4` aliases).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "relic" | "sculpture" => Some(Self::Sculpture),
            "2" | "materials" => Some(Self::Materials),
            "3" | "raycast" | "lighting" | "tier1" | "tier-1" | "lab" => Some(Self::Tier1Lab),
            "4" | "postfx" | "animation" | "tier2" | "tier-2" => Some(Self::Tier2Lab),
            "5" | "studio" | "ibl" | "tier3" | "tier-3" => Some(Self::Tier3Studio),
            "6" | "physics" | "arena" | "compute" | "tier4" | "tier-4" => Some(Self::Tier4Arena),
            // Feature scenes: `7`–`9` by position, or their registry id.
            other => other
                .parse::<u32>()
                .ok()
                .and_then(Self::from_digit)
                .or_else(|| FeatureId::parse(other).map(Self::Feature)),
        }
    }

    /// Short display title for window headers and HUD tabs.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Sculpture => "Sculpture",
            Self::Materials => "Materials",
            Self::Tier1Lab => "Raycast",
            Self::Tier2Lab => "PostFX",
            Self::Tier3Studio => "Studio",
            Self::Tier4Arena => "Physics",
            Self::Feature(id) => id.info().title,
        }
    }

    /// Background clear color as `0xRRGGBB` sRGB hex.
    pub const fn background_hex(self) -> u32 {
        match self {
            Self::Sculpture => RELIC_BG_HEX,
            Self::Materials => MATERIALS_BG_HEX,
            Self::Tier1Lab => TIER1_BG_HEX,
            Self::Tier2Lab => TIER2_BG_HEX,
            Self::Tier3Studio => TIER3_BG_HEX,
            Self::Tier4Arena => TIER4_BG_HEX,
            Self::Feature(id) => id.info().background_hex,
        }
    }

    /// Default home camera preset (unified 1:1 for [`Self::Sculpture`] and [`Self::Tier1Lab`]).
    pub fn home_camera(self) -> CameraPreset {
        self.home_camera_with_hud(false)
    }

    /// Home camera preset. With `hud` set it leaves room for `rune-embed`'s floating panels: the
    /// scene menu on the left ([`CameraPreset::beside_menu`]) and the scene's card on the right.
    pub fn home_camera_with_hud(self, hud: bool) -> CameraPreset {
        let preset = self.full_bleed_or_card_home(hud);
        if hud && self.group() == SceneGroup::Engine {
            preset.beside_menu()
        } else {
            preset
        }
    }

    /// The framing before the scene menu is accounted for: full-bleed, or shifted for the scene's
    /// right-hand card. Feature scenes apply both panels at once via [`CameraPreset::beside_hud`].
    fn full_bleed_or_card_home(self, right_hud_card: bool) -> CameraPreset {
        match self {
            Self::Sculpture => CameraPreset {
                focus: Vec3::new(0.0, -0.26, -0.35),
                yaw: 0.0,
                pitch: 0.015,
                distance: 14.3,
                fov_y: 0.53,
            },
            Self::Materials if right_hud_card => CameraPreset {
                focus: Vec3::new(1.85, 1.32, 0.0),
                yaw: 0.06,
                pitch: 0.22,
                distance: 15.2,
                fov_y: 0.60,
            },
            Self::Materials => CameraPreset {
                focus: Vec3::new(0.0, 1.32, 0.0),
                yaw: 0.08,
                pitch: 0.22,
                distance: 12.8,
                fov_y: 0.60,
            },
            // Unified camera framing for `Tier1Lab`: slight `+X` focus target (`x = 1.12`) places
            // the circular obsidian stage comfortably centered in full-bleed `demo` while keeping
            // every sculpture and the golden stage rim completely clear of `rune-embed`'s right-hand
            // floating glass HUD card.
            Self::Tier1Lab => CameraPreset {
                focus: Vec3::new(1.12, 1.04, -0.12),
                yaw: 0.11,
                pitch: 0.23,
                distance: 13.4,
                fov_y: 0.56,
            },
            // Unified left-framed camera for `Tier2Lab`: keeps the stepped SSAO plinth, animated
            // GLB kinetic arm, OBJ crystal, morph orb, HDR neon rings, and inner LOD pillars
            // cleanly left-of-center, completely unobstructed by Rune's right-hand PostFX card.
            Self::Tier2Lab => CameraPreset {
                focus: Vec3::new(1.28, 1.18, -0.10),
                yaw: 0.16,
                pitch: 0.24,
                distance: 13.2,
                fov_y: 0.55,
            },
            // Unified left-framed camera for `Tier3Studio`: centers the PhysicalMaterial lineup,
            // patterned refraction backdrop, 3D TransformControls gizmo, and cutout lattice cleanly
            // inside the left-center viewport clear of Rune's right-hand studio HUD card.
            Self::Tier3Studio => CameraPreset {
                focus: Vec3::new(1.18, 1.24, -0.22),
                yaw: 0.12,
                pitch: 0.19,
                distance: 12.2,
                fov_y: 0.54,
            },
            // Unified left-framed camera for `Tier4Arena`: frames the concave TriMesh basin
            // (`y = -1.75`), stacked gold & obsidian towers, wrecking-ball pendulum, swinging gate,
            // flagpole spring-cloth banner, and 1.05M curl-noise particle vortex clear of HUD cards.
            Self::Tier4Arena => CameraPreset {
                focus: Vec3::new(1.52, -0.22, -0.10),
                yaw: 0.14,
                pitch: 0.25,
                distance: 13.8,
                fov_y: 0.55,
            },
            Self::Feature(id) if right_hud_card => id.info().home.beside_hud(),
            Self::Feature(id) => id.info().home,
        }
    }
}

/// Per-frame GPU draw, culling, LOD, geometry, lighting, and cache counters displayed in the
/// performance HUD (`1:1` mirror of `relic_render::RenderStats`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderStatsSnapshot {
    /// Total GPU draw calls issued for the frame (including shadow-atlas draws).
    pub draw_calls: u32,
    /// Visible 3D mesh, skinned-mesh, custom-shader, and LOD instances submitted.
    pub instances: u32,
    /// Camera-frustum-culled mesh, skinned-mesh, LOD, and sprite objects skipped this frame.
    pub culled_meshes: u32,
    /// Visible [`relic_core::LodEntry`] objects evaluated in the camera pass.
    pub active_lods: u32,
    /// Total rasterized triangles (opaque + shadow passes + transparent + particles + sprites).
    pub triangles: u64,
    /// Active non-zero dynamic lights in the scene (`Directional` + `Spot` + `Hemisphere` + `Point`).
    pub active_lights: u32,
    /// Active PCF shadow-atlas tiles rendered this frame.
    pub shadow_tiles: u32,
    /// Visible instanced GPU point-cloud particles.
    pub particles: u32,
    /// Visible camera-facing 3D billboard sprites.
    pub sprites: u32,
    /// Visible 3D line segments (grids + wireframe overlays).
    pub lines: u32,
    /// Cached hardware-instanced geometry batches in `Renderer`.
    pub cached_batches: u32,
    /// Cached 2D textures uploaded to `Renderer`.
    pub cached_textures: u32,
}

impl RenderStatsSnapshot {
    /// Estimates [`RenderStatsSnapshot`] from `scene` without a camera frustum (used before the
    /// first GPU `Renderer::stats()` readback when no camera is supplied).
    pub fn from_scene(
        scene: &Scene,
        shadow_tiles: usize,
        cached_batches: usize,
        cached_textures: usize,
    ) -> Self {
        Self::from_scene_with_camera(scene, None, shadow_tiles, cached_batches, cached_textures)
    }

    /// Computes [`RenderStatsSnapshot`] from `scene` and an optional `camera` (evaluating exact
    /// [`Frustum`] culling and [`relic_core::Lod`] tier selection prior to the first GPU frame;
    /// live frames overwrite this `1:1` with `Renderer::stats()`).
    pub fn from_scene_with_camera(
        scene: &Scene,
        camera: Option<&Camera>,
        shadow_tiles: usize,
        cached_batches: usize,
        cached_textures: usize,
    ) -> Self {
        let graph = scene.graph();
        let worlds = graph.world_matrices();
        let world_of =
            |id: relic_core::NodeId| worlds.get(id.index()).copied().unwrap_or(Mat4::IDENTITY);
        let frustum = camera.map(Frustum::from_camera);
        let eye = camera.map_or(Vec3::ZERO, |c| c.eye);
        let shadow_tiles_u32 = shadow_tiles as u32;

        let mut instances = 0_u32;
        let mut culled_meshes = 0_u32;
        let mut active_lods = 0_u32;
        let mut triangles = 0_u64;
        let mut lines = 0_u32;
        let mut opaque_meshes = 0_u32;
        let mut transparent_meshes = 0_u32;
        let mut shader_meshes = 0_u32;
        let mut skinned_draws = 0_u32;
        let mut shadow_caster_meshes = 0_u32;

        for entry in scene.meshes() {
            if !graph.world_visible(entry.node) {
                continue;
            }
            let world = world_of(entry.node);
            if let Some(f) = &frustum
                && entry.frustum_culled
                && let Some(local_b) = entry.geometry.local_aabb()
                && !f.intersects_aabb(&transform_aabb(local_b, world))
            {
                culled_meshes = culled_meshes.saturating_add(1);
                continue;
            }
            if entry.shader.is_some() {
                instances = instances.saturating_add(1);
                shader_meshes = shader_meshes.saturating_add(1);
                triangles = triangles.saturating_add(geometry_triangle_count(&entry.geometry));
                continue;
            }
            if entry.material.wireframe {
                lines = lines.saturating_add(geometry_triangle_count(&entry.geometry) as u32 * 2);
                continue;
            }
            instances = instances.saturating_add(1);
            let tris = geometry_triangle_count(&entry.geometry);
            triangles = triangles.saturating_add(tris);
            if entry.material.is_transparent() || entry.material.is_transmissive() {
                transparent_meshes = transparent_meshes.saturating_add(1);
            } else {
                opaque_meshes = opaque_meshes.saturating_add(1);
                if entry.cast_shadow && shadow_tiles_u32 > 0 {
                    shadow_caster_meshes = shadow_caster_meshes.saturating_add(1);
                    triangles = triangles.saturating_add(tris * u64::from(shadow_tiles_u32));
                }
            }
        }

        for lod in scene.lods() {
            if !graph.world_visible(lod.node) {
                continue;
            }
            let world = world_of(lod.node);
            let world_pos = world.w_axis.truncate();
            let Some((_, geometry)) = lod.select_level(eye, world_pos) else {
                continue;
            };
            if let Some(f) = &frustum
                && lod.frustum_culled
                && let Some(local_b) = geometry.local_aabb().or_else(|| lod.local_aabb())
                && !f.intersects_aabb(&transform_aabb(local_b, world))
            {
                culled_meshes = culled_meshes.saturating_add(1);
                continue;
            }
            active_lods = active_lods.saturating_add(1);
            instances = instances.saturating_add(1);
            let tris = geometry_triangle_count(geometry);
            triangles = triangles.saturating_add(tris);
            if lod.material.is_transparent() || lod.material.is_transmissive() {
                transparent_meshes = transparent_meshes.saturating_add(1);
            } else {
                opaque_meshes = opaque_meshes.saturating_add(1);
                if lod.cast_shadow && shadow_tiles_u32 > 0 {
                    shadow_caster_meshes = shadow_caster_meshes.saturating_add(1);
                    triangles = triangles.saturating_add(tris * u64::from(shadow_tiles_u32));
                }
            }
        }

        for entry in scene.skinned_meshes() {
            if !graph.world_visible(entry.node) || entry.base_mesh.is_empty() {
                continue;
            }
            if let Some(f) = &frustum
                && entry.frustum_culled
                && let Some(wb) = entry.world_aabb(&worlds)
                && !f.intersects_aabb(&wb)
            {
                culled_meshes = culled_meshes.saturating_add(1);
                continue;
            }
            instances = instances.saturating_add(1);
            skinned_draws = skinned_draws.saturating_add(1);
            let tris = (entry.base_mesh.indices.len() / 3) as u64;
            triangles = triangles.saturating_add(tris);
            if !entry.material.is_transparent()
                && !entry.material.is_transmissive()
                && entry.cast_shadow
                && shadow_tiles_u32 > 0
            {
                triangles = triangles.saturating_add(tris * u64::from(shadow_tiles_u32));
                skinned_draws = skinned_draws.saturating_add(shadow_tiles_u32);
            }
        }

        let mut sprites = 0_u32;
        for s in scene.sprites() {
            if !graph.world_visible(s.node) {
                continue;
            }
            if let Some(f) = &frustum
                && s.frustum_culled
            {
                let world = world_of(s.node);
                let (scale, _, pos) = world.to_scale_rotation_translation();
                let size = s.size * Vec2::new(scale.x.abs(), scale.y.abs());
                if !f.intersects_sphere(pos, 0.5 * size.length()) {
                    culled_meshes = culled_meshes.saturating_add(1);
                    continue;
                }
            }
            sprites = sprites.saturating_add(1);
        }
        triangles = triangles.saturating_add(u64::from(sprites) * 2);

        for entry in scene.lines() {
            if graph.world_visible(entry.node) {
                lines = lines.saturating_add((entry.vertices.len() / 2) as u32);
            }
        }

        let mut particles = 0_u32;
        let mut visible_point_clouds = 0_u32;
        for entry in scene.points() {
            if graph.world_visible(entry.node) && !entry.positions.is_empty() {
                particles = particles.saturating_add(entry.positions.len() as u32);
                visible_point_clouds = visible_point_clouds.saturating_add(1);
            }
        }
        triangles = triangles.saturating_add(u64::from(particles) * 2);

        let active_lights = u32::from(scene.directional_light.intensity > 0.0)
            + scene
                .extra_directional_lights()
                .iter()
                .filter(|l| l.intensity > 0.0)
                .count() as u32
            + scene
                .spot_lights()
                .iter()
                .filter(|l| l.intensity > 0.0)
                .count() as u32
            + u32::from(scene.hemisphere_light.is_some_and(|h| h.intensity > 0.0))
            + scene
                .point_lights()
                .iter()
                .filter(|l| l.intensity > 0.0)
                .count() as u32;

        // Approximate batched GPU draw calls before Wave 2 hooks `Renderer::stats()` directly.
        let batch_draws = (cached_batches as u32).max(1).min(opaque_meshes);
        let shadow_draws = if shadow_caster_meshes > 0 {
            shadow_tiles_u32 * batch_draws.max(1)
        } else {
            0
        };
        let draw_calls = shadow_draws
            + batch_draws
            + skinned_draws
            + transparent_meshes
            + shader_meshes
            + u32::from(sprites > 0)
            + u32::from(lines > 0)
            + u32::from(visible_point_clouds > 0)
            + u32::from(!scene.ribbons().is_empty());

        Self {
            draw_calls,
            instances,
            culled_meshes,
            active_lods,
            triangles,
            active_lights: active_lights.min(128),
            shadow_tiles: shadow_tiles_u32,
            particles,
            sprites,
            lines,
            cached_batches: cached_batches as u32,
            cached_textures: cached_textures as u32,
        }
    }
}

/// Fast `O(1)` triangle count for any [`Geometry`] without materializing new vertex/index buffers.
pub fn geometry_triangle_count(geometry: &Geometry) -> u64 {
    match geometry {
        Geometry::Box(_) => 12,
        Geometry::Plane(_) => 2,
        Geometry::Sphere { .. } => RENDERER_SPHERE_TRIANGLES,
        Geometry::Cylinder {
            radial_segments,
            open_ended,
            ..
        } => {
            let segs = u64::from((*radial_segments).max(3));
            if *open_ended { segs * 2 } else { segs * 4 }
        }
        Geometry::Cone {
            radial_segments,
            open_ended,
            ..
        } => {
            let segs = u64::from((*radial_segments).max(3));
            if *open_ended { segs } else { segs * 2 }
        }
        Geometry::Torus {
            radial_segments,
            tubular_segments,
            ..
        } => u64::from((*radial_segments).max(3)) * u64::from((*tubular_segments).max(3)) * 2,
        Geometry::Capsule {
            cap_segments,
            radial_segments,
            ..
        } => {
            let rings = 2 * u64::from((*cap_segments).max(1)) + 1;
            rings * u64::from((*radial_segments).max(3)) * 2
        }
        Geometry::Custom(mesh) => (mesh.indices.len() / 3) as u64,
    }
}

/// Combined frame-timing + GPU render-counter snapshot for HUD overlays and window titles.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PerfSnapshot {
    /// Exponentially smoothed frames per second.
    pub smoothed_fps: f32,
    /// Arithmetic mean frame time (ms) across the active 60-frame rolling window.
    pub avg_ms: f32,
    /// Worst-case peak frame time (ms) across the active 60-frame rolling window.
    pub max_ms: f32,
    /// Render pass, primitive, lighting, and cache counters.
    pub render: RenderStatsSnapshot,
}

/// Deterministic 60-frame rolling frame-time buffer and exponential-moving-average FPS tracker.
///
/// Accepts caller-supplied `dt_secs` deltas without touching `std::time::Instant`.
#[derive(Clone, Copy, Debug)]
pub struct FrameStats {
    ema_dt: f32,
    alpha: f32,
    frames: u64,
    filled: usize,
    /// Chronologically ordered `[oldest .. newest]` frame times in milliseconds (`0.0` for unfilled
    /// leading slots before 60 samples have been recorded).
    ordered_ms: [f32; FRAME_HISTORY_LEN],
}

impl Default for FrameStats {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameStats {
    /// Creates an empty 60-frame rolling tracker with EMA smoothing factor `alpha = 0.12`.
    pub const fn new() -> Self {
        Self::with_smoothing(0.12)
    }

    /// Creates an empty 60-frame rolling tracker with custom EMA smoothing `alpha` in `(0.0, 1.0]`.
    pub const fn with_smoothing(alpha: f32) -> Self {
        let clamped = if alpha < 0.01 {
            0.01
        } else if alpha > 1.0 {
            1.0
        } else {
            alpha
        };
        Self {
            ema_dt: 0.0,
            alpha: clamped,
            frames: 0,
            filled: 0,
            ordered_ms: [0.0; FRAME_HISTORY_LEN],
        }
    }

    /// Records one completed frame delta `dt_secs` (ignoring non-finite or `<= 0.0` samples).
    pub fn record_frame(&mut self, dt_secs: f32) {
        if !dt_secs.is_finite() || dt_secs <= 0.0 {
            return;
        }
        let sample = dt_secs.min(2.0);
        if self.frames == 0 {
            self.ema_dt = sample;
        } else {
            self.ema_dt += self.alpha * (sample - self.ema_dt);
        }
        self.frames = self.frames.saturating_add(1);

        self.ordered_ms.copy_within(1..FRAME_HISTORY_LEN, 0);
        self.ordered_ms[FRAME_HISTORY_LEN - 1] = sample * 1_000.0;
        if self.filled < FRAME_HISTORY_LEN {
            self.filled += 1;
        }
    }

    /// Total valid positive frame samples recorded since creation.
    pub const fn frames(&self) -> u64 {
        self.frames
    }

    /// Number of populated samples in [`Self::recent_ms`] (`0..=60`).
    pub const fn sample_count(&self) -> usize {
        self.filled
    }

    /// Exponentially smoothed frames per second (`0.0` before the first valid sample).
    pub fn smoothed_fps(&self) -> f32 {
        if self.frames > 0 && self.ema_dt > 1e-6 {
            1.0 / self.ema_dt
        } else {
            0.0
        }
    }

    /// Alias for [`Self::smoothed_fps`].
    pub fn fps(&self) -> f32 {
        self.smoothed_fps()
    }

    /// Exponentially smoothed milliseconds per frame (`0.0` before the first valid sample).
    pub fn frame_ms(&self) -> f32 {
        if self.frames > 0 {
            self.ema_dt * 1_000.0
        } else {
            0.0
        }
    }

    /// Arithmetic mean frame time (ms) across the populated samples in the 60-frame rolling window.
    pub fn avg_ms(&self) -> f32 {
        if self.filled == 0 {
            return 0.0;
        }
        let active = &self.ordered_ms[FRAME_HISTORY_LEN - self.filled..];
        let sum: f32 = active.iter().sum();
        sum / self.filled as f32
    }

    /// Peak frame time (ms) across the populated samples in the 60-frame rolling window.
    pub fn max_ms(&self) -> f32 {
        if self.filled == 0 {
            return 0.0;
        }
        let active = &self.ordered_ms[FRAME_HISTORY_LEN - self.filled..];
        active.iter().copied().fold(0.0_f32, f32::max)
    }

    /// Ordered 60-bar slice (`oldest -> newest`) in milliseconds for sparkline rendering.
    pub const fn recent_ms(&self) -> &[f32; FRAME_HISTORY_LEN] {
        &self.ordered_ms
    }

    /// Bundles current smoothed FPS, rolling avg/max ms, and `render` into a [`PerfSnapshot`].
    pub fn snapshot(&self, render: RenderStatsSnapshot) -> PerfSnapshot {
        PerfSnapshot {
            smoothed_fps: self.smoothed_fps(),
            avg_ms: self.avg_ms(),
            max_ms: self.max_ms(),
            render,
        }
    }
}

/// Estimates active shadow-atlas tile count for `scene` (accounting for CSM cascades, spot lights,
/// and 6-face omnidirectional point lights up to `16` tiles).
pub fn estimate_scene_shadow_tiles(scene: &Scene) -> usize {
    let mut used = 0_usize;
    let directionals =
        std::iter::once(&scene.directional_light).chain(scene.extra_directional_lights());
    for light in directionals {
        if light.cast_shadow && light.intensity > 0.0 && used < 16 {
            let k = (light.csm_cascades as usize).clamp(1, 4).min(16 - used);
            used += k;
        }
    }
    for spot in scene.spot_lights() {
        if spot.cast_shadow && spot.intensity > 0.0 && used < 16 {
            used += 1;
        }
    }
    for pt in scene.point_lights() {
        if pt.cast_shadow && pt.intensity > 0.0 && used + 6 <= 16 {
            used += 6;
        }
    }
    used
}

/// Formats a particle count compactly for window titles and HUD pills (`1200`, `10.0k`, `250.0k`, `1.05M`).
pub fn format_particle_count(count: usize) -> String {
    if count >= 1_000_000 {
        format!("{:.2}M", count as f64 / 1_000_000.0)
    } else if count >= 10_000 {
        format!("{:.1}k", count as f32 / 1_000.0)
    } else {
        count.to_string()
    }
}

/// Formats large `u64` triangle/primitive counts compactly (`842`, `18.4k`, `1.42M`).
pub fn format_compact_u64(value: u64) -> String {
    if value >= 1_000_000 {
        format!("{:.2}M", value as f64 / 1_000_000.0)
    } else if value >= 10_000 {
        format!("{:.1}k", value as f64 / 1_000.0)
    } else {
        value.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_stats_tracks_60_sample_ring_avg_max_and_smoothed_fps() {
        let mut stats = FrameStats::new();
        assert_eq!(stats.frames(), 0);
        assert_eq!(stats.sample_count(), 0);
        assert!(stats.smoothed_fps().abs() < 1e-6);
        assert!(stats.avg_ms().abs() < 1e-6);
        assert!(stats.max_ms().abs() < 1e-6);

        stats.record_frame(0.0);
        stats.record_frame(-0.016);
        stats.record_frame(f32::NAN);
        assert_eq!(stats.frames(), 0);

        // Push 59 frames at 10ms (100 FPS) and 1 spike frame at 25ms.
        for _ in 0..59 {
            stats.record_frame(0.010);
        }
        stats.record_frame(0.025);
        assert_eq!(stats.sample_count(), FRAME_HISTORY_LEN);
        let expected_avg = (59.0 * 10.0 + 25.0) / 60.0;
        assert!((stats.avg_ms() - expected_avg).abs() < 0.02);
        assert!((stats.max_ms() - 25.0).abs() < 0.02);
        assert!((stats.recent_ms()[0] - 10.0).abs() < 0.01);
        assert!((stats.recent_ms()[59] - 25.0).abs() < 0.01);

        // Pushing 60 more 8.333ms frames rolls the 25ms spike completely out of the 60-frame window.
        for _ in 0..60 {
            stats.record_frame(1.0 / 120.0);
        }
        assert!((stats.max_ms() - 8.333_3).abs() < 0.05);
        assert!((stats.smoothed_fps() - 120.0).abs() < 0.5);
    }

    #[test]
    fn format_helpers_compact_large_numbers_cleanly() {
        assert_eq!(format_particle_count(0), "0");
        assert_eq!(format_particle_count(1_200), "1200");
        assert_eq!(format_particle_count(10_000), "10.0k");
        assert_eq!(format_particle_count(250_000), "250.0k");
        assert_eq!(format_particle_count(1_048_576), "1.05M");
        assert_eq!(format_compact_u64(950), "950");
        assert_eq!(format_compact_u64(48_500), "48.5k");
        assert_eq!(format_compact_u64(1_500_000), "1.50M");
    }

    /// Where the subject lands on screen: its offset along camera right, as a fraction of the
    /// camera distance (positive is right of center).
    fn subject_offset(original: CameraPreset, moved: CameraPreset) -> f32 {
        let right = Vec3::new(original.yaw.cos(), 0.0, -original.yaw.sin());
        (original.focus - moved.focus).dot(right) / moved.distance
    }

    #[test]
    fn hud_framings_back_off_and_move_the_subject_clear_of_the_panels() {
        let home = CameraPreset {
            focus: Vec3::new(0.4, 1.0, -0.3),
            yaw: 0.6,
            pitch: 0.2,
            distance: 10.0,
            fov_y: 0.6,
        };

        // Scene menu on the left only: a little farther back, subject a little right of center.
        let menu = home.beside_menu();
        assert!((menu.distance - 10.7).abs() < 1e-4);
        assert!((subject_offset(home, menu) - 0.034).abs() < 1e-4);

        // Menu on the left and a wider panel on the right: farther back, subject left of center.
        let hud = home.beside_hud();
        assert!((hud.distance - 12.0).abs() < 1e-4);
        assert!((subject_offset(home, hud) + 0.055).abs() < 1e-4);

        for moved in [menu, hud] {
            assert_eq!(moved.focus.y, home.focus.y, "the subject keeps its height");
            assert_eq!(
                (moved.yaw, moved.pitch, moved.fov_y),
                (home.yaw, home.pitch, home.fov_y)
            );
        }
    }

    #[test]
    fn engine_scenes_frame_beside_the_menu_and_feature_scenes_beside_both_panels() {
        for scene in SceneKind::all() {
            let framed = scene.home_camera_with_hud(true);
            match scene {
                SceneKind::Feature(id) => {
                    assert_eq!(framed, id.info().home.beside_hud(), "{}", scene.name());
                    assert_eq!(scene.home_camera(), id.info().home);
                }
                _ => {
                    let card = scene.full_bleed_or_card_home(true);
                    assert_eq!(framed, card.beside_menu(), "{}", scene.name());
                    assert_ne!(framed, card, "{} ignores the menu", scene.name());
                    // The `winit` demo has no panels and keeps the full-bleed framing.
                    assert_eq!(scene.home_camera(), scene.full_bleed_or_card_home(false));
                }
            }
        }
    }

    #[test]
    fn scene_kind_labels_and_aliases_are_descriptive_and_backwards_compatible() {
        assert_eq!(SceneKind::Sculpture.label(), "Sculpture");
        assert_eq!(SceneKind::Materials.label(), "Materials");
        assert_eq!(SceneKind::Tier1Lab.label(), "Raycast");
        assert_eq!(SceneKind::Tier2Lab.label(), "PostFX");
        assert_eq!(SceneKind::Tier3Studio.label(), "Studio");
        assert_eq!(SceneKind::Tier4Arena.label(), "Physics");

        for alias in ["1", "relic", "sculpture", "SCULPTURE"] {
            assert_eq!(SceneKind::parse(alias), Some(SceneKind::Sculpture));
        }
        for alias in ["2", "materials"] {
            assert_eq!(SceneKind::parse(alias), Some(SceneKind::Materials));
        }
        for alias in ["3", "raycast", "lighting", "lab", "tier1", "tier-1"] {
            assert_eq!(SceneKind::parse(alias), Some(SceneKind::Tier1Lab));
        }
        for alias in ["4", "postfx", "animation", "tier2", "tier-2"] {
            assert_eq!(SceneKind::parse(alias), Some(SceneKind::Tier2Lab));
        }
        for alias in ["5", "studio", "ibl", "tier3", "tier-3"] {
            assert_eq!(SceneKind::parse(alias), Some(SceneKind::Tier3Studio));
        }
        for alias in [
            "6", "physics", "arena", "compute", "tier4", "tier-4", "PHYSICS",
        ] {
            assert_eq!(SceneKind::parse(alias), Some(SceneKind::Tier4Arena));
        }
        assert_eq!(SceneKind::parse("unknown"), None);
    }
}
