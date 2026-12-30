//! Deterministic curve-driven CPU VFX emitter simulation ([`VfxConfig`], [`VfxEmitter`],
//! [`VfxParticle`], [`VfxColorCurve`], [`VfxSizeCurve`], [`VfxBlendMode`], [`VfxAlignment`],
//! [`FlipbookAtlas`]).
//!
//! Uses only [`crate::math::hash`] for pseudo-randomness (zero global RNG, bit-identical replay
//! across platforms for identical `dt` sequences) and pre-allocates its particle arena up front so
//! steady-state [`VfxEmitter::step`] calls perform zero heap allocations.

mod curves;

use glam::{Mat4, Quat, Vec3};

use crate::math::hash;
use crate::raycast::Aabb;
use crate::scene::{NodeId, Transform};
use crate::texture::TextureId;

pub use curves::{
    FlipbookAtlas, MAX_VFX_CURVE_KEYS, VfxAlignment, VfxBlendMode, VfxColorCurve, VfxSizeCurve,
};

/// Hard upper bound on [`VfxConfig::max_particles`] per emitter (`65,536`).
pub const MAX_VFX_PARTICLES: usize = 65_536;

/// Declarative configuration for a [`VfxEmitter`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VfxConfig {
    /// Maximum concurrent live particles pre-allocated by [`VfxEmitter::new`] (`1..=65,536`).
    pub max_particles: usize,
    /// Continuous emission rate in particles per second (`>= 0.0`).
    pub spawn_rate: f32,
    /// Optional one-shot burst emitted on the first [`VfxEmitter::step`] (`0` disables).
    pub burst_count: u32,
    /// Deterministic hash seed driving per-particle spawn jitter and turbulence phases.
    pub seed: i32,
    /// Spherical spawn radius around the emitter origin in metres (`>= 0.0`).
    pub emitter_radius: f32,
    /// Additional axis-aligned box spawn half-extents around the emitter origin in metres.
    pub spawn_extents: Vec3,
    /// `[min, max]` particle lifetime in seconds (`> 0.0`).
    pub lifetime_range: [f32; 2],
    /// Mean launch velocity in m/s.
    pub initial_velocity: Vec3,
    /// Random launch velocity half-extents (`[-spread, +spread]`) in m/s.
    pub velocity_spread: Vec3,
    /// Constant external acceleration (such as gravity or buoyancy) in m/s².
    pub gravity: Vec3,
    /// Exponential linear air-resistance damping rate in `1/s` (`>= 0.0`).
    pub drag: f32,
    /// Procedural 3D curl-like turbulence acceleration amplitude in m/s² (`>= 0.0`).
    pub turbulence_strength: f32,
    /// Spatial and temporal frequency multiplier for procedural turbulence (`> 0.0`).
    pub turbulence_frequency: f32,
    /// Piecewise-linear **linear** RGBA color and opacity curve over normalized age `0..=1`.
    pub color_curve: VfxColorCurve,
    /// Piecewise-linear world-space billboard size curve (in metres) over normalized age `0..=1`.
    pub size_curve: VfxSizeCurve,
    /// Per-particle random size multiplier range `[min, max]` sampled at spawn.
    pub size_scale_range: [f32; 2],
    /// Width-to-height aspect ratio (`1.0` = square billboard).
    pub aspect_ratio: f32,
    /// Initial 2D roll angle range `[min, max]` in radians.
    pub rotation_range: [f32; 2],
    /// 2D angular spin velocity range `[min, max]` in rad/s.
    pub angular_velocity_range: [f32; 2],
    /// Surface blending mode (`Alpha`, `Additive`, or `Premultiplied`).
    pub blend_mode: VfxBlendMode,
    /// Billboard orientation mode (`CameraFacing` or `VelocityStretched`).
    pub alignment: VfxAlignment,
    /// Additional length stretch factor per m/s of camera-plane speed when
    /// [`VfxAlignment::VelocityStretched`] is active (`>= 0.0`).
    pub velocity_stretch: f32,
    /// Maximum length-to-width stretch ratio when [`VfxAlignment::VelocityStretched`] is active
    /// (`>= 1.0`).
    pub max_velocity_stretch: f32,
    /// Sprite-sheet grid layout and frame progression (`1 × 1` by default).
    pub flipbook: FlipbookAtlas,
    /// Optional sprite or flipbook texture (`None` renders a smooth procedural radial puff/glow).
    pub texture: Option<TextureId>,
    /// Linear depth-difference ramp distance in metres (`> 0.0` smoothly fades opacity near
    /// intersecting opaque geometry; `0.0` performs a hard depth test).
    pub soft_fade_distance: f32,
    /// Blend weight in `0.0..=1.0` between unlit/emissive (`0.0`) and directional + hemisphere
    /// volumetric puff lighting (`1.0`).
    pub lit_factor: f32,
    /// Beer-Lambert forward/back-scatter silver-lining rim transmittance strength (`>= 0.0`,
    /// active proportionally to [`Self::lit_factor`]).
    pub backlighting: f32,
    /// Linear HDR radiance multiplier applied to RGB (`>= 0.0`, values `> 1.0` drive HDR bloom).
    pub emissive_boost: f32,
    /// Distance fog participation weight in `0.0..=1.0` (default `1.0`).
    pub fog_weight: f32,
    /// Whether [`crate::Scene::step_vfx`] spawns particles in world space so moving nodes leave
    /// detached world-space trails (default `true`).
    pub world_space: bool,
    /// Sorts particles back-to-front along the camera view axis before upload for `Alpha` and
    /// `Premultiplied` blend modes (default `true`).
    pub sort_back_to_front: bool,
}

impl Default for VfxConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl VfxConfig {
    /// Creates a balanced default VFX emitter configuration.
    pub fn new() -> Self {
        Self {
            max_particles: 256,
            spawn_rate: 32.0,
            burst_count: 0,
            seed: 1,
            emitter_radius: 0.05,
            spawn_extents: Vec3::ZERO,
            lifetime_range: [1.0, 1.8],
            initial_velocity: Vec3::new(0.0, 1.4, 0.0),
            velocity_spread: Vec3::new(0.35, 0.35, 0.35),
            gravity: Vec3::ZERO,
            drag: 0.4,
            turbulence_strength: 0.0,
            turbulence_frequency: 1.5,
            color_curve: VfxColorCurve::default(),
            size_curve: VfxSizeCurve::linear(0.18, 0.45),
            size_scale_range: [0.85, 1.15],
            aspect_ratio: 1.0,
            rotation_range: [0.0, std::f32::consts::TAU],
            angular_velocity_range: [-0.6, 0.6],
            blend_mode: VfxBlendMode::Alpha,
            alignment: VfxAlignment::CameraFacing,
            velocity_stretch: 0.14,
            max_velocity_stretch: 6.0,
            flipbook: FlipbookAtlas::single(),
            texture: None,
            soft_fade_distance: 0.35,
            lit_factor: 0.0,
            backlighting: 0.5,
            emissive_boost: 1.0,
            fog_weight: 1.0,
            world_space: true,
            sort_back_to_front: true,
        }
    }

    /// Preset billowing volumetric smoke / steam plume (`Alpha`, soft depth-fade, directional +
    /// hemisphere wrap lighting with Beer-Lambert backlighting, buoyancy, drag, and curl drift).
    pub fn lit_smoke() -> Self {
        Self::new()
            .with_max_particles(192)
            .with_spawn_rate(28.0)
            .with_emitter_radius(0.18)
            .with_lifetime_range(1.8, 3.2)
            .with_initial_velocity(Vec3::new(0.0, 1.1, 0.0))
            .with_velocity_spread(Vec3::new(0.32, 0.25, 0.32))
            .with_gravity(Vec3::new(0.0, 0.45, 0.0))
            .with_drag(0.85)
            .with_turbulence(1.1, 1.35)
            .with_color_curve(VfxColorCurve::smoke_puff())
            .with_size_curve(VfxSizeCurve::from_keys(&[
                (0.0, 0.25),
                (0.4, 0.65),
                (1.0, 1.15),
            ]))
            .with_soft_fade_distance(0.65)
            .with_lit_factor(1.0)
            .with_backlighting(0.65)
    }

    /// Preset hot velocity-stretched additive sparks (`Additive`, `VelocityStretched`, ballistic
    /// gravity, air drag, and HDR blackbody ember color curve).
    pub fn sparks() -> Self {
        Self::new()
            .with_max_particles(256)
            .with_spawn_rate(80.0)
            .with_emitter_radius(0.04)
            .with_lifetime_range(0.45, 1.05)
            .with_initial_velocity(Vec3::new(0.0, 4.2, 0.0))
            .with_velocity_spread(Vec3::new(2.6, 1.8, 2.6))
            .with_gravity(Vec3::new(0.0, -9.81, 0.0))
            .with_drag(1.1)
            .with_turbulence(0.8, 2.4)
            .with_blend_mode(VfxBlendMode::Additive)
            .with_alignment(VfxAlignment::VelocityStretched)
            .with_velocity_stretch(0.18)
            .with_max_velocity_stretch(7.0)
            .with_color_curve(VfxColorCurve::fire_ember())
            .with_size_curve(VfxSizeCurve::linear(0.075, 0.02))
            .with_soft_fade_distance(0.12)
            .with_lit_factor(0.0)
            .with_sort_back_to_front(false)
    }

    /// Sanitized particle capacity (`1..=MAX_VFX_PARTICLES`).
    #[inline]
    pub fn sanitized_max_particles(&self) -> usize {
        self.max_particles.clamp(1, MAX_VFX_PARTICLES)
    }

    /// Sets maximum concurrent particle capacity (`1..=MAX_VFX_PARTICLES`).
    #[inline]
    #[must_use]
    pub fn with_max_particles(mut self, max_particles: usize) -> Self {
        self.max_particles = max_particles.clamp(1, MAX_VFX_PARTICLES);
        self
    }

    /// Sets continuous particle emission rate (particles/sec).
    #[inline]
    #[must_use]
    pub fn with_spawn_rate(mut self, spawn_rate: f32) -> Self {
        self.spawn_rate = if spawn_rate.is_finite() {
            spawn_rate.max(0.0)
        } else {
            0.0
        };
        self
    }

    /// Sets an initial one-shot burst count emitted on the first simulation step.
    #[inline]
    #[must_use]
    pub const fn with_burst_count(mut self, burst_count: u32) -> Self {
        self.burst_count = burst_count;
        self
    }

    /// Sets the deterministic simulation seed.
    #[inline]
    #[must_use]
    pub const fn with_seed(mut self, seed: i32) -> Self {
        self.seed = seed;
        self
    }

    /// Sets the spherical spawn radius in metres (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_emitter_radius(mut self, radius: f32) -> Self {
        self.emitter_radius = if radius.is_finite() {
            radius.max(0.0)
        } else {
            0.0
        };
        self
    }

    /// Sets axis-aligned box spawn half-extents in metres (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_spawn_extents(mut self, half_extents: Vec3) -> Self {
        self.spawn_extents = half_extents.abs();
        self
    }

    /// Sets `[min, max]` particle lifetime in seconds (`>= 0.01`).
    #[inline]
    #[must_use]
    pub fn with_lifetime_range(mut self, min_s: f32, max_s: f32) -> Self {
        let a = if min_s.is_finite() {
            min_s.max(0.01)
        } else {
            1.0
        };
        let b = if max_s.is_finite() { max_s.max(a) } else { a };
        self.lifetime_range = [a, b];
        self
    }

    /// Sets mean initial particle velocity in m/s.
    #[inline]
    #[must_use]
    pub const fn with_initial_velocity(mut self, velocity: Vec3) -> Self {
        self.initial_velocity = velocity;
        self
    }

    /// Sets random velocity jitter half-extents in m/s.
    #[inline]
    #[must_use]
    pub fn with_velocity_spread(mut self, spread: Vec3) -> Self {
        self.velocity_spread = spread.abs();
        self
    }

    /// Sets constant acceleration (gravity or buoyancy) in m/s².
    #[inline]
    #[must_use]
    pub const fn with_gravity(mut self, gravity: Vec3) -> Self {
        self.gravity = gravity;
        self
    }

    /// Sets linear air-resistance damping rate in `1/s` (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_drag(mut self, drag: f32) -> Self {
        self.drag = if drag.is_finite() { drag.max(0.0) } else { 0.0 };
        self
    }

    /// Configures procedural 3D curl-like turbulence `strength` (m/s²) and `frequency`.
    #[inline]
    #[must_use]
    pub fn with_turbulence(mut self, strength: f32, frequency: f32) -> Self {
        self.turbulence_strength = if strength.is_finite() {
            strength.max(0.0)
        } else {
            0.0
        };
        self.turbulence_frequency = if frequency.is_finite() && frequency > 0.01 {
            frequency
        } else {
            1.5
        };
        self
    }

    /// Sets the over-lifetime [`VfxColorCurve`].
    #[inline]
    #[must_use]
    pub const fn with_color_curve(mut self, curve: VfxColorCurve) -> Self {
        self.color_curve = curve;
        self
    }

    /// Sets the over-lifetime [`VfxSizeCurve`].
    #[inline]
    #[must_use]
    pub const fn with_size_curve(mut self, curve: VfxSizeCurve) -> Self {
        self.size_curve = curve;
        self
    }

    /// Sets per-particle random size multiplier range `[min_scale, max_scale]`.
    #[inline]
    #[must_use]
    pub fn with_size_scale_range(mut self, min_scale: f32, max_scale: f32) -> Self {
        let a = if min_scale.is_finite() {
            min_scale.max(0.0)
        } else {
            1.0
        };
        let b = if max_scale.is_finite() {
            max_scale.max(a)
        } else {
            a
        };
        self.size_scale_range = [a, b];
        self
    }

    /// Sets billboard width-to-height aspect ratio (`> 0.0`).
    #[inline]
    #[must_use]
    pub fn with_aspect_ratio(mut self, aspect_ratio: f32) -> Self {
        self.aspect_ratio = if aspect_ratio.is_finite() && aspect_ratio > 0.01 {
            aspect_ratio
        } else {
            1.0
        };
        self
    }

    /// Sets initial 2D roll angle range `[min_rad, max_rad]`.
    #[inline]
    #[must_use]
    pub const fn with_rotation_range(mut self, min_rad: f32, max_rad: f32) -> Self {
        self.rotation_range = [min_rad, max_rad];
        self
    }

    /// Sets 2D angular velocity range `[min_rad_s, max_rad_s]`.
    #[inline]
    #[must_use]
    pub const fn with_angular_velocity_range(mut self, min_rad_s: f32, max_rad_s: f32) -> Self {
        self.angular_velocity_range = [min_rad_s, max_rad_s];
        self
    }

    /// Sets surface [`VfxBlendMode`] (`Alpha`, `Additive`, or `Premultiplied`).
    #[inline]
    #[must_use]
    pub const fn with_blend_mode(mut self, blend_mode: VfxBlendMode) -> Self {
        self.blend_mode = blend_mode;
        self
    }

    /// Sets billboard [`VfxAlignment`] (`CameraFacing` or `VelocityStretched`).
    #[inline]
    #[must_use]
    pub const fn with_alignment(mut self, alignment: VfxAlignment) -> Self {
        self.alignment = alignment;
        self
    }

    /// Sets velocity elongation factor per m/s (`>= 0.0`, used by
    /// [`VfxAlignment::VelocityStretched`]).
    #[inline]
    #[must_use]
    pub fn with_velocity_stretch(mut self, stretch: f32) -> Self {
        self.velocity_stretch = if stretch.is_finite() {
            stretch.max(0.0)
        } else {
            0.0
        };
        self
    }

    /// Sets maximum velocity stretch aspect ratio (`>= 1.0`, used by
    /// [`VfxAlignment::VelocityStretched`]).
    #[inline]
    #[must_use]
    pub fn with_max_velocity_stretch(mut self, max_stretch: f32) -> Self {
        self.max_velocity_stretch = if max_stretch.is_finite() {
            max_stretch.max(1.0)
        } else {
            1.0
        };
        self
    }

    /// Sets sprite-sheet [`FlipbookAtlas`] grid and playback parameters.
    #[inline]
    #[must_use]
    pub const fn with_flipbook(mut self, flipbook: FlipbookAtlas) -> Self {
        self.flipbook = flipbook;
        self
    }

    /// Attaches a sprite or flipbook [`TextureId`].
    #[inline]
    #[must_use]
    pub const fn with_texture(mut self, texture: TextureId) -> Self {
        self.texture = Some(texture);
        self
    }

    /// Sets depth-buffer soft-fade ramp distance in metres (`0.0` disables soft depth-fade).
    #[inline]
    #[must_use]
    pub fn with_soft_fade_distance(mut self, distance: f32) -> Self {
        self.soft_fade_distance = if distance.is_finite() {
            distance.max(0.0)
        } else {
            0.0
        };
        self
    }

    /// Sets directional + hemisphere volumetric lighting factor in `0.0..=1.0` (`0.0` = unlit).
    #[inline]
    #[must_use]
    pub fn with_lit_factor(mut self, lit_factor: f32) -> Self {
        self.lit_factor = if lit_factor.is_finite() {
            lit_factor.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self
    }

    /// Sets Beer-Lambert backlighting transmittance strength (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_backlighting(mut self, backlighting: f32) -> Self {
        self.backlighting = if backlighting.is_finite() {
            backlighting.max(0.0)
        } else {
            0.0
        };
        self
    }

    /// Sets linear HDR emissive multiplier (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_emissive_boost(mut self, boost: f32) -> Self {
        self.emissive_boost = if boost.is_finite() {
            boost.max(0.0)
        } else {
            1.0
        };
        self
    }

    /// Sets distance fog weight in `0.0..=1.0`.
    #[inline]
    #[must_use]
    pub fn with_fog_weight(mut self, fog_weight: f32) -> Self {
        self.fog_weight = if fog_weight.is_finite() {
            fog_weight.clamp(0.0, 1.0)
        } else {
            1.0
        };
        self
    }

    /// Controls whether [`crate::Scene::step_vfx`] simulates particles in world space (`true`) or
    /// node-local space (`false`).
    #[inline]
    #[must_use]
    pub const fn with_world_space(mut self, world_space: bool) -> Self {
        self.world_space = world_space;
        self
    }

    /// Controls back-to-front camera sorting for translucent blend modes.
    #[inline]
    #[must_use]
    pub const fn with_sort_back_to_front(mut self, sort: bool) -> Self {
        self.sort_back_to_front = sort;
        self
    }
}

/// Live state of a single particle managed by a [`VfxEmitter`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VfxParticle {
    /// Particle center position (in emitter-local space or world space; see
    /// [`VfxEmitter::is_simulated_in_world`]).
    pub position: Vec3,
    /// Linear velocity in m/s.
    pub velocity: Vec3,
    /// Elapsed particle age in seconds (`0.0..lifetime`).
    pub age: f32,
    /// Total particle lifetime in seconds (`> 0.0`).
    pub lifetime: f32,
    /// Evaluated **linear** RGBA color and opacity at [`Self::normalized_age`].
    pub color: [f32; 4],
    /// Evaluated world-space billboard size in metres at [`Self::normalized_age`].
    pub size: f32,
    /// Per-particle random size scale sampled at spawn.
    pub size_scale: f32,
    /// Current 2D screen-plane roll angle in radians.
    pub rotation: f32,
    /// 2D angular velocity in rad/s.
    pub angular_velocity: f32,
    /// Continuous sprite-sheet flipbook frame coordinate (`floor(frame)` and `ceil(frame)`
    /// cross-fade in the shader).
    pub frame: f32,
    /// Monotonic deterministic spawn identifier.
    pub spawn_id: u32,
}

impl VfxParticle {
    /// Creates an explicit custom particle at `position` with `velocity` and `lifetime`.
    pub fn new(position: Vec3, velocity: Vec3, lifetime: f32) -> Self {
        let lt = if lifetime.is_finite() && lifetime > 1e-4 {
            lifetime
        } else {
            1.0
        };
        Self {
            position,
            velocity,
            age: 0.0,
            lifetime: lt,
            color: [1.0; 4],
            size: 0.25,
            size_scale: 1.0,
            rotation: 0.0,
            angular_velocity: 0.0,
            frame: 0.0,
            spawn_id: 0,
        }
    }

    /// Sets explicit **linear** RGBA color and opacity.
    #[inline]
    #[must_use]
    pub const fn with_color(mut self, color: [f32; 4]) -> Self {
        self.color = color;
        self
    }

    /// Sets explicit world-space billboard size in metres.
    #[inline]
    #[must_use]
    pub fn with_size(mut self, size: f32) -> Self {
        let s = if size.is_finite() {
            size.max(0.0)
        } else {
            0.25
        };
        self.size = s;
        self.size_scale = 1.0;
        self
    }

    /// Sets explicit continuous flipbook frame coordinate.
    #[inline]
    #[must_use]
    pub const fn with_frame(mut self, frame: f32) -> Self {
        self.frame = frame;
        self
    }

    /// Sets explicit 2D roll angle in radians.
    #[inline]
    #[must_use]
    pub const fn with_rotation(mut self, radians: f32) -> Self {
        self.rotation = radians;
        self
    }

    /// Normalized particle age in `0.0..=1.0`.
    #[inline]
    pub fn normalized_age(&self) -> f32 {
        if self.lifetime > 1e-6 {
            (self.age / self.lifetime).clamp(0.0, 1.0)
        } else {
            1.0
        }
    }
}

/// Deterministic, zero-steady-state-allocation CPU particle emitter attachable to a
/// [`crate::Scene`] via [`crate::Scene::add_vfx_emitter`].
#[derive(Clone, Debug, PartialEq)]
pub struct VfxEmitter {
    /// Debug label for the scene-graph node.
    pub name: String,
    /// Initial local transform when attached to a [`crate::Scene`].
    pub transform: Transform,
    /// Initial visibility when attached to a [`crate::Scene`].
    pub visible: bool,
    /// Whether camera frustum culling skips this emitter when its particle AABB lies offscreen
    /// (default `true`).
    pub frustum_culled: bool,
    /// Whether emissions are actively spawning new particles (`true` by default; existing particles
    /// continue simulating when `false`).
    pub emitting: bool,
    config: VfxConfig,
    particles: Vec<VfxParticle>,
    elapsed: f32,
    spawn_accumulator: f32,
    total_spawned: u32,
    initial_burst_emitted: bool,
    simulated_in_world: bool,
    revision: u64,
}

impl VfxEmitter {
    /// Creates a new emitter with `config`, pre-allocating its particle arena up front so
    /// steady-state [`Self::step`] calls never allocate.
    pub fn new(config: VfxConfig) -> Self {
        let cap = config.sanitized_max_particles();
        Self {
            name: String::from("vfx-emitter"),
            transform: Transform::IDENTITY,
            visible: true,
            frustum_culled: true,
            emitting: true,
            config,
            particles: Vec::with_capacity(cap),
            elapsed: 0.0,
            spawn_accumulator: 0.0,
            total_spawned: 0,
            initial_burst_emitted: false,
            simulated_in_world: false,
            revision: 1,
        }
    }

    /// Sets the debug node name.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Replaces the local transform.
    #[must_use]
    pub const fn with_transform(mut self, transform: Transform) -> Self {
        self.transform = transform;
        self
    }

    /// Sets local position.
    #[must_use]
    pub const fn with_position(mut self, position: Vec3) -> Self {
        self.transform.position = position;
        self
    }

    /// Sets local `(x, y, z)` position.
    #[must_use]
    pub const fn with_xyz(mut self, x: f32, y: f32, z: f32) -> Self {
        self.transform.position = Vec3::new(x, y, z);
        self
    }

    /// Sets local rotation.
    #[must_use]
    pub const fn with_rotation(mut self, rotation: Quat) -> Self {
        self.transform.rotation = rotation;
        self
    }

    /// Sets initial node visibility.
    #[must_use]
    pub const fn with_visible(mut self, visible: bool) -> Self {
        self.visible = visible;
        self
    }

    /// Enables or disables camera frustum culling on this emitter's particle bounds.
    #[must_use]
    pub const fn with_frustum_culled(mut self, frustum_culled: bool) -> Self {
        self.frustum_culled = frustum_culled;
        self
    }

    /// Enables or disables continuous particle emission.
    #[must_use]
    pub const fn with_emitting(mut self, emitting: bool) -> Self {
        self.emitting = emitting;
        self
    }

    /// Active emitter [`VfxConfig`].
    #[inline]
    pub const fn config(&self) -> &VfxConfig {
        &self.config
    }

    /// Mutable access to [`VfxConfig`], growing pre-allocated capacity if `max_particles` later
    /// increases and bumping [`Self::revision`].
    pub fn config_mut(&mut self) -> &mut VfxConfig {
        self.bump_revision();
        &mut self.config
    }

    /// Replaces [`VfxConfig`], reserving any additional particle capacity up front.
    pub fn set_config(&mut self, config: VfxConfig) {
        let cap = config.sanitized_max_particles();
        if self.particles.capacity() < cap {
            self.particles.reserve(cap - self.particles.len());
        }
        if self.particles.len() > cap {
            self.particles.truncate(cap);
        }
        self.config = config;
        self.bump_revision();
    }

    /// Live simulated particles.
    #[inline]
    pub fn particles(&self) -> &[VfxParticle] {
        &self.particles
    }

    /// Number of currently live particles.
    #[inline]
    pub fn active_count(&self) -> usize {
        self.particles.len()
    }

    /// Whether zero particles are currently live.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.particles.is_empty()
    }

    /// Pre-allocated particle arena capacity.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.particles.capacity()
    }

    /// Total elapsed simulation time in seconds.
    #[inline]
    pub const fn elapsed(&self) -> f32 {
        self.elapsed
    }

    /// Total particles spawned since creation or [`Self::reset`].
    #[inline]
    pub const fn total_spawned(&self) -> u32 {
        self.total_spawned
    }

    /// Monotonic revision counter bumped whenever particle state or configuration changes.
    #[inline]
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Whether stored particle positions are already in world space (`true` when stepped via
    /// [`Self::step_in_world`] / [`crate::Scene::step_vfx`] with `config.world_space == true`).
    #[inline]
    pub const fn is_simulated_in_world(&self) -> bool {
        self.simulated_in_world
    }

    /// Clears all live particles and resets simulation accumulators while preserving allocated
    /// memory capacity.
    pub fn reset(&mut self) {
        self.particles.clear();
        self.elapsed = 0.0;
        self.spawn_accumulator = 0.0;
        self.total_spawned = 0;
        self.initial_burst_emitted = false;
        self.simulated_in_world = false;
        self.bump_revision();
    }

    /// Injects an explicit [`VfxParticle`] (up to [`VfxConfig::max_particles`]) without heap
    /// reallocation when within pre-allocated capacity. Returns `true` if added.
    pub fn spawn_particle(&mut self, mut particle: VfxParticle) -> bool {
        let cap = self.config.sanitized_max_particles();
        if self.particles.len() >= cap {
            return false;
        }
        particle.spawn_id = self.total_spawned;
        self.total_spawned = self.total_spawned.wrapping_add(1);
        self.particles.push(particle);
        self.bump_revision();
        true
    }

    /// Immediately emits up to `count` deterministic particles around the emitter origin.
    pub fn burst(&mut self, count: u32) -> u32 {
        self.burst_at(count, Mat4::IDENTITY, self.simulated_in_world)
    }

    fn burst_at(&mut self, count: u32, spawn_transform: Mat4, in_world: bool) -> u32 {
        if self.particles.is_empty() {
            self.simulated_in_world = in_world;
        }
        let cap = self.config.sanitized_max_particles();
        let avail = cap.saturating_sub(self.particles.len());
        let n = (count as usize).min(avail);
        for _ in 0..n {
            let p = self.make_spawned_particle(spawn_transform, 0.0);
            self.particles.push(p);
        }
        if n > 0 {
            self.bump_revision();
        }
        n as u32
    }

    /// Advances the emitter simulation deterministically by `dt` seconds in emitter-local space
    /// (zero global RNG, zero steady-state allocations).
    pub fn step(&mut self, dt: f32) {
        self.step_internal(dt, Mat4::IDENTITY, false);
    }

    /// Advances the emitter simulation deterministically by `dt` seconds, spawning new particles
    /// using `emitter_world` in world space when [`VfxConfig::world_space`] is `true`.
    pub fn step_in_world(&mut self, dt: f32, emitter_world: Mat4) {
        if self.config.world_space {
            self.step_internal(dt, emitter_world, true);
        } else {
            self.step_internal(dt, Mat4::IDENTITY, false);
        }
    }

    fn step_internal(&mut self, dt: f32, spawn_transform: Mat4, want_world: bool) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        if self.particles.is_empty() {
            self.simulated_in_world = want_world;
        }
        let effective_transform = if self.simulated_in_world {
            spawn_transform
        } else {
            Mat4::IDENTITY
        };

        let cap = self.config.sanitized_max_particles();
        if self.particles.capacity() < cap {
            self.particles.reserve(cap - self.particles.len());
        }

        self.elapsed += dt;
        let cfg = self.config;
        let drag_decay = if cfg.drag > 0.0 {
            (-cfg.drag * dt).exp()
        } else {
            1.0
        };
        let sim_time = self.elapsed;

        // 1. Emit initial t = 0 burst once if configured so it integrates across the first `dt`.
        if !self.initial_burst_emitted {
            self.initial_burst_emitted = true;
            if self.emitting && cfg.burst_count > 0 {
                let avail = cap.saturating_sub(self.particles.len());
                let n = (cfg.burst_count as usize).min(avail);
                for _ in 0..n {
                    let p = self.make_spawned_particle(effective_transform, 0.0);
                    self.particles.push(p);
                }
            }
        }

        // 2. Integrate existing live particles and compact expired ones in place (preserving order).
        self.particles.retain_mut(|p| {
            p.age += dt;
            if p.age >= p.lifetime {
                return false;
            }
            let mut accel = cfg.gravity;
            if cfg.turbulence_strength > 0.0 {
                accel += evaluate_turbulence(
                    p.position,
                    sim_time,
                    p.spawn_id,
                    cfg.seed,
                    cfg.turbulence_frequency,
                ) * cfg.turbulence_strength;
            }
            p.velocity = (p.velocity + accel * dt) * drag_decay;
            p.position += p.velocity * dt;
            p.rotation += p.angular_velocity * dt;
            let norm = (p.age / p.lifetime.max(1e-6)).clamp(0.0, 1.0);
            p.color = cfg.color_curve.sample(norm);
            p.size = (cfg.size_curve.sample(norm) * p.size_scale).max(0.0);
            p.frame = cfg.flipbook.evaluate_frame(p.age, p.lifetime);
            true
        });

        // 3. Emit continuous stream with sub-frame age distribution so high rates never clump.
        if self.emitting && cfg.spawn_rate > 0.0 {
            self.spawn_accumulator += cfg.spawn_rate * dt;
            let wanted = self.spawn_accumulator.floor() as usize;
            if wanted > 0 {
                self.spawn_accumulator -= wanted as f32;
                let avail = cap.saturating_sub(self.particles.len());
                let to_spawn = wanted.min(avail);
                let denom = wanted.max(1) as f32;
                for i in 0..to_spawn {
                    let frac = (wanted - 1 - i) as f32 / denom;
                    let sub_dt = dt * frac;
                    let p = self.make_spawned_particle(effective_transform, sub_dt);
                    self.particles.push(p);
                }
            }
        }

        self.bump_revision();
    }

    fn make_spawned_particle(&mut self, spawn_transform: Mat4, sub_dt: f32) -> VfxParticle {
        let spawn_id = self.total_spawned;
        self.total_spawned = self.total_spawned.wrapping_add(1);
        let cfg = &self.config;
        // Keep `math::hash` inputs small (`< 16,384`) so `f32` sin-hash mantissa retains full
        // per-particle entropy across arbitrary user seeds.
        let h_idx = (spawn_id & 0x3fff) as i32;
        let ch_base = cfg.seed.rem_euclid(997) * 17;

        // Deterministic uniform direction & radius inside sphere + box extents via math::hash.
        let z = hash(h_idx, ch_base) * 2.0 - 1.0;
        let phi = hash(h_idx, ch_base + 1) * std::f32::consts::TAU;
        let r_xy = (1.0 - z * z).max(0.0).sqrt();
        let sphere_dir = Vec3::new(r_xy * phi.cos(), z, r_xy * phi.sin());
        let sphere_r = cfg.emitter_radius * hash(h_idx, ch_base + 2).cbrt();
        let box_off = Vec3::new(
            (hash(h_idx, ch_base + 3) * 2.0 - 1.0) * cfg.spawn_extents.x,
            (hash(h_idx, ch_base + 4) * 2.0 - 1.0) * cfg.spawn_extents.y,
            (hash(h_idx, ch_base + 5) * 2.0 - 1.0) * cfg.spawn_extents.z,
        );
        let local_pos = sphere_dir * sphere_r + box_off;

        let local_vel = cfg.initial_velocity
            + Vec3::new(
                (hash(h_idx, ch_base + 6) * 2.0 - 1.0) * cfg.velocity_spread.x,
                (hash(h_idx, ch_base + 7) * 2.0 - 1.0) * cfg.velocity_spread.y,
                (hash(h_idx, ch_base + 8) * 2.0 - 1.0) * cfg.velocity_spread.z,
            );

        let mut position = if spawn_transform == Mat4::IDENTITY {
            local_pos
        } else {
            spawn_transform.transform_point3(local_pos)
        };
        let mut velocity = if spawn_transform == Mat4::IDENTITY {
            local_vel
        } else {
            spawn_transform.transform_vector3(local_vel)
        };

        let lt_min = cfg.lifetime_range[0].max(0.01);
        let lt_max = cfg.lifetime_range[1].max(lt_min);
        let lifetime = lt_min + (lt_max - lt_min) * hash(h_idx, ch_base + 9);

        let sc_min = cfg.size_scale_range[0].max(0.0);
        let sc_max = cfg.size_scale_range[1].max(sc_min);
        let size_scale = sc_min + (sc_max - sc_min) * hash(h_idx, ch_base + 13);

        let rot_0 = cfg.rotation_range[0];
        let rot_1 = cfg.rotation_range[1];
        let mut rotation = rot_0 + (rot_1 - rot_0) * hash(h_idx, ch_base + 14);

        let av_0 = cfg.angular_velocity_range[0];
        let av_1 = cfg.angular_velocity_range[1];
        let angular_velocity = av_0 + (av_1 - av_0) * hash(h_idx, ch_base + 15);

        let age = sub_dt.clamp(0.0, (lifetime - 1e-5).max(0.0));
        if age > 0.0 {
            let mut accel = cfg.gravity;
            if cfg.turbulence_strength > 0.0 {
                accel += evaluate_turbulence(
                    position,
                    self.elapsed,
                    spawn_id,
                    cfg.seed,
                    cfg.turbulence_frequency,
                ) * cfg.turbulence_strength;
            }
            let decay = if cfg.drag > 0.0 {
                (-cfg.drag * age).exp()
            } else {
                1.0
            };
            velocity = (velocity + accel * age) * decay;
            position += velocity * age;
            rotation += angular_velocity * age;
        }

        let norm = (age / lifetime.max(1e-6)).clamp(0.0, 1.0);
        let color = cfg.color_curve.sample(norm);
        let size = (cfg.size_curve.sample(norm) * size_scale).max(0.0);
        let frame = cfg.flipbook.evaluate_frame(age, lifetime);

        VfxParticle {
            position,
            velocity,
            age,
            lifetime,
            color,
            size,
            size_scale,
            rotation,
            angular_velocity,
            frame,
            spawn_id,
        }
    }

    /// World-space [`Aabb`] enclosing all live particles (expanded conservatively by billboard
    /// radius and velocity stretch), or `None` when [`Self::is_empty`].
    pub fn world_bounds(&self, node_world: Mat4) -> Option<Aabb> {
        if self.particles.is_empty() {
            return None;
        }
        let apply_node = !self.simulated_in_world && node_world != Mat4::IDENTITY;
        let node_scale = if apply_node {
            node_world
                .to_scale_rotation_translation()
                .0
                .abs()
                .max_element()
        } else {
            1.0
        };
        let aspect = self.config.aspect_ratio.max(1.0);
        let stretch_mul = match self.config.alignment {
            VfxAlignment::CameraFacing => 1.0,
            VfxAlignment::VelocityStretched => self.config.max_velocity_stretch.max(1.0),
        };
        let mut min_p = Vec3::splat(f32::INFINITY);
        let mut max_p = Vec3::splat(f32::NEG_INFINITY);
        for p in &self.particles {
            let center = if apply_node {
                node_world.transform_point3(p.position)
            } else {
                p.position
            };
            let half = 0.5 * p.size * node_scale * aspect * stretch_mul;
            let pad = Vec3::splat(half.max(0.01));
            min_p = min_p.min(center - pad);
            max_p = max_p.max(center + pad);
        }
        Some(Aabb::new(min_p, max_p))
    }

    #[inline]
    fn bump_revision(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }

    #[inline]
    pub(crate) const fn heap_bytes(&self) -> usize {
        self.particles.capacity() * std::mem::size_of::<VfxParticle>()
    }
}

/// Stored [`VfxEmitter`] attachment for a node in [`crate::Scene`].
#[derive(Clone, Debug, PartialEq)]
pub struct VfxEmitterEntry {
    /// Owning scene-graph node.
    pub node: NodeId,
    /// Attached particle emitter state and configuration.
    pub emitter: VfxEmitter,
}

#[inline]
fn evaluate_turbulence(pos: Vec3, time: f32, spawn_id: u32, seed: i32, freq: f32) -> Vec3 {
    let idx = (spawn_id & 0x3fff) as i32;
    let ch_base = seed.rem_euclid(997) * 17;
    let px = hash(idx, ch_base + 10) * std::f32::consts::TAU;
    let py = hash(idx, ch_base + 11) * std::f32::consts::TAU;
    let pz = hash(idx, ch_base + 12) * std::f32::consts::TAU;
    let f = freq.max(0.01);
    let q = pos * f;
    let t = time * (0.7 + 0.3 * f);
    Vec3::new(
        (q.y * 1.27 + t * 1.13 + px).sin() + 0.5 * (q.z * 2.11 - t * 1.71 + pz).cos(),
        (q.z * 1.31 + t * 0.97 + py).sin() + 0.5 * (q.x * 1.93 + t * 1.49 + px).cos(),
        (q.x * 1.19 - t * 1.07 + pz).sin() + 0.5 * (q.y * 2.03 + t * 1.63 + py).cos(),
    ) * (1.0 / 1.5)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_replay_and_zero_steady_state_allocations() {
        let cfg = VfxConfig::lit_smoke()
            .with_max_particles(128)
            .with_spawn_rate(90.0)
            .with_burst_count(16)
            .with_seed(42)
            .with_flipbook(FlipbookAtlas::new(4, 4));

        let mut a = VfxEmitter::new(cfg);
        let mut b = VfxEmitter::new(cfg);
        let initial_ptr = a.particles().as_ptr();
        let initial_cap = a.capacity();
        assert_eq!(initial_cap, 128);

        for step_idx in 0..240 {
            let dt = if step_idx % 3 == 0 {
                1.0 / 120.0
            } else {
                1.0 / 60.0
            };
            a.step(dt);
            b.step(dt);
            assert_eq!(
                a.particles().as_ptr(),
                initial_ptr,
                "step {step_idx} reallocated particle buffer"
            );
            assert_eq!(a.capacity(), initial_cap);
        }

        assert!(!a.is_empty());
        assert_eq!(a.particles(), b.particles());

        // Different seed produces distinct trajectory distribution.
        let mut c = VfxEmitter::new(cfg.with_seed(99));
        c.step(1.0 / 30.0);
        a.reset();
        assert_eq!(a.particles().as_ptr(), initial_ptr);
        a.step(1.0 / 30.0);
        assert_ne!(a.particles(), c.particles());
    }

    #[test]
    fn color_size_and_flipbook_curves_interpolate_monotonically() {
        let color = VfxColorCurve::from_keys(&[
            (1.0, [0.0, 0.0, 1.0, 0.0]),
            (0.0, [1.0, 0.0, 0.0, 1.0]),
            (0.5, [0.0, 1.0, 0.0, 0.5]),
        ]);
        let c_mid = color.sample(0.25);
        assert!((c_mid[0] - 0.5).abs() < 1e-5);
        assert!((c_mid[1] - 0.5).abs() < 1e-5);
        assert!((c_mid[3] - 0.75).abs() < 1e-5);

        let size = VfxSizeCurve::bell(0.1, 0.5, 0.9, 0.3);
        assert!((size.sample(0.0) - 0.1).abs() < 1e-5);
        assert!((size.sample(0.5) - 0.9).abs() < 1e-5);
        assert!((size.sample(1.0) - 0.3).abs() < 1e-5);

        let atlas = FlipbookAtlas::new(4, 2); // 8 frames: 0..=7
        let f_half = atlas.evaluate_frame(0.5, 1.0);
        assert!((f_half - 3.5).abs() < 1e-5);
        let (fa, fb, blend) = atlas.frame_pair(f_half);
        assert_eq!((fa, fb), (3, 4));
        assert!((blend - 0.5).abs() < 1e-5);
        assert_eq!(atlas.frame_uv_rect(3), [0.75, 0.0, 1.0, 0.5]);
        assert_eq!(atlas.frame_uv_rect(4), [0.0, 0.5, 0.25, 1.0]);
    }

    #[test]
    fn gravity_drag_and_turbulence_affect_particle_kinematics() {
        let base = VfxConfig::new()
            .with_spawn_rate(0.0)
            .with_burst_count(1)
            .with_emitter_radius(0.0)
            .with_velocity_spread(Vec3::ZERO)
            .with_initial_velocity(Vec3::new(4.0, 0.0, 0.0))
            .with_lifetime_range(5.0, 5.0)
            .with_gravity(Vec3::new(0.0, -10.0, 0.0))
            .with_drag(0.0);

        let mut free_fall = VfxEmitter::new(base);
        free_fall.step(0.5);
        let p_free = free_fall.particles()[0];
        assert!(p_free.velocity.y < -4.9);
        assert!((p_free.velocity.x - 4.0).abs() < 1e-5);

        let mut dragged = VfxEmitter::new(base.with_drag(2.0));
        dragged.step(0.5);
        let p_drag = dragged.particles()[0];
        assert!(p_drag.velocity.x < p_free.velocity.x * 0.5);

        let mut turbulent =
            VfxEmitter::new(base.with_gravity(Vec3::ZERO).with_turbulence(6.0, 2.0));
        turbulent.step(0.25);
        let p_turb = turbulent.particles()[0];
        assert!(p_turb.velocity.z.abs() > 1e-3 || p_turb.velocity.y.abs() > 1e-3);

        // Consecutive particles under large seeds must get distinct velocities (no f32 hash collapse).
        let mut shower =
            VfxEmitter::new(VfxConfig::sparks().with_seed(987_654).with_burst_count(8));
        shower.step(1.0 / 60.0);
        let ps = shower.particles();
        assert!(ps.len() >= 8);
        for pair in ps[..8].windows(2) {
            assert!(
                pair[0].velocity.distance(pair[1].velocity) > 0.05,
                "adjacent particles collapsed to identical velocity: {:?} vs {:?}",
                pair[0].velocity,
                pair[1].velocity
            );
        }
    }
}
