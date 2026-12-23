//! Real-time deterministic 1-bounce Virtual Point Light (VPL) global illumination solver for
//! dynamic flashlights and spotlights (`--features dynamic-bounce`).
//!
//! [`DynamicBounceSolver`] traces primary and optional multi-ray cone bundles from active
//! [`SpotLight`]s (and any explicitly registered [`BounceEmitter`]s) against opaque [`Scene`]
//! surfaces using Relic's cached top-level mesh BVH and SAH [`Bvh`](crate::Bvh),
//! samples the hit surface's linear RGB diffuse/metallic reflectance, geometric normal, and
//! incoming direct irradiance, and produces temporally damped, energy-conserving colored bounce
//! [`PointLight`]s offset slightly along the hit normal.
//!
//! Because bounce lights are regular finite-range [`PointLight`]s shaded inside Relic's clustered
//! forward lighting pass, they require **zero extra GPU render passes**, `wgpu::Features::empty()`,
//! and render identically across Desktop, WebGPU (`wasm32`), and single-pass `VK_KHR_multiview` VR.

mod trace;

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use glam::Vec3;

use crate::color::{hex_rgb, srgb_to_linear};
use crate::material::{PointLight, SpotLight};
use crate::scene::NodeId;
use crate::texture::TextureId;
use crate::world::Scene;

use trace::measure_emitter_bounce;

/// Maximum simultaneous dynamic 1-bounce virtual point lights managed by a [`DynamicBounceSolver`].
pub const MAX_DYNAMIC_BOUNCE_LIGHTS: usize = 16;

/// Maximum cone rays traced per spotlight / flashlight emitter (`1` center ray + up to `8` cone rays).
pub const MAX_BOUNCE_CONE_RAYS: u32 = 9;

/// Default world-space lift along the hit surface normal (`0.18` units) preventing self-hotspot
/// artifacts while illuminating adjacent and opposite surfaces cleanly.
pub const DEFAULT_BOUNCE_NORMAL_OFFSET: f32 = 0.18;

/// Default exponential temporal smoothing rate in `1/s` (`14.0`).
pub const DEFAULT_BOUNCE_DAMPING: f32 = 14.0;

/// Configuration for [`DynamicBounceSolver`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicBounceConfig {
    /// Master enable switch (`true` by default). When `false`, [`DynamicBounceSolver::step`]
    /// produces zero bounce lights immediately without tracing rays.
    pub enabled: bool,
    /// Maximum active bounce virtual point lights emitted per frame (`1..=16`, default `8`).
    pub max_lights: usize,
    /// Cone rays traced per emitter (`1..=9`, default `5`: `1` center ray + `4` outer cone rays).
    pub rays_per_light: u32,
    /// Indirect bounce strength multiplier (`>= 0.0`, default `1.0`).
    ///
    /// At `bounce_strength <= 1.0`, the emitted virtual [`PointLight`]'s total `4π` omnidirectional
    /// radiant flux is strictly bounded by the emitter cone's intercepted radiant flux weighted by
    /// the hit surface's linear RGB reflectance.
    pub bounce_strength: f32,
    /// Multiplier applied to the emitter's `range` to determine the bounce [`PointLight::range`]
    /// when [`Self::range_override`] is `None` (default `0.65`).
    pub range_scale: f32,
    /// Optional explicit cutoff radius in world units overriding `emitter.range * range_scale`.
    pub range_override: Option<f32>,
    /// World-space distance along `hit_normal` lifting the virtual point light off the hit surface
    /// (default [`DEFAULT_BOUNCE_NORMAL_OFFSET`]).
    pub normal_offset: f32,
    /// Minimum ray-start clearance in world units in front of the emitter origin so a flashlight
    /// prop or spotlight housing around the emitter origin never blocks its own beam (default `0.08`).
    pub min_hit_distance: f32,
    /// Exponential temporal damping rate in `1/s` (`0.0` = instant response, default [`DEFAULT_BOUNCE_DAMPING`]).
    pub temporal_damping: f32,
    /// Minimum VPL luminous intensity below which faded bounce lights cull cleanly (`default 1e-3`).
    pub min_intensity: f32,
    /// Whether active [`Scene::spot_lights`] are automatically traced as bounce emitters (`true` by default).
    pub auto_spot_lights: bool,
    /// Whether emitted bounce [`PointLight`]s request omnidirectional shadow casting (`false` by default).
    pub cast_shadow: bool,
}

impl Default for DynamicBounceConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl DynamicBounceConfig {
    /// Creates a [`DynamicBounceConfig`] with balanced, strictly energy-conserving defaults.
    #[inline]
    pub const fn new() -> Self {
        Self {
            enabled: true,
            max_lights: 8,
            rays_per_light: 5,
            bounce_strength: 1.0,
            range_scale: 0.65,
            range_override: None,
            normal_offset: DEFAULT_BOUNCE_NORMAL_OFFSET,
            min_hit_distance: 0.08,
            temporal_damping: DEFAULT_BOUNCE_DAMPING,
            min_intensity: 1e-3,
            auto_spot_lights: true,
            cast_shadow: false,
        }
    }

    /// Enables or disables dynamic bounce evaluation.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the maximum number of bounce virtual point lights (`1..=16`).
    #[inline]
    #[must_use]
    pub const fn with_max_lights(mut self, max_lights: usize) -> Self {
        self.max_lights = if max_lights < 1 {
            1
        } else if max_lights > MAX_DYNAMIC_BOUNCE_LIGHTS {
            MAX_DYNAMIC_BOUNCE_LIGHTS
        } else {
            max_lights
        };
        self
    }

    /// Sets the number of rays traced per emitter cone (`1..=9`).
    #[inline]
    #[must_use]
    pub const fn with_rays_per_light(mut self, rays: u32) -> Self {
        self.rays_per_light = if rays < 1 {
            1
        } else if rays > MAX_BOUNCE_CONE_RAYS {
            MAX_BOUNCE_CONE_RAYS
        } else {
            rays
        };
        self
    }

    /// Sets the indirect bounce intensity multiplier (`>= 0.0`; non-finite values clamp to `0.0`).
    #[inline]
    #[must_use]
    pub const fn with_bounce_strength(mut self, strength: f32) -> Self {
        self.bounce_strength = if strength >= 0.0 && strength.is_finite() {
            strength
        } else {
            0.0
        };
        self
    }

    /// Sets the proportional range multiplier (`> 0.0`) relative to the emitter's range and clears
    /// any fixed [`Self::range_override`].
    #[inline]
    #[must_use]
    pub const fn with_range_scale(mut self, scale: f32) -> Self {
        if scale > 1e-3 && scale.is_finite() {
            self.range_scale = scale;
        }
        self.range_override = None;
        self
    }

    /// Overrides the bounce [`PointLight::range`] with a fixed radius in world units (`>= 0.1`).
    #[inline]
    #[must_use]
    pub const fn with_bounce_range(mut self, range: f32) -> Self {
        if range.is_finite() {
            let clamped = if range > 0.1 { range } else { 0.1 };
            self.range_override = Some(clamped);
        }
        self
    }

    /// Sets the world-space normal offset lifting VPLs away from hit geometry (`>= 0.005`).
    #[inline]
    #[must_use]
    pub const fn with_normal_offset(mut self, offset: f32) -> Self {
        if offset.is_finite() {
            self.normal_offset = if offset > 0.005 { offset } else { 0.005 };
        }
        self
    }

    /// Sets the minimum ray-origin clearance in front of the emitter (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_min_hit_distance(mut self, min_dist: f32) -> Self {
        if min_dist.is_finite() {
            self.min_hit_distance = if min_dist > 0.0 { min_dist } else { 0.0 };
        }
        self
    }

    /// Sets the exponential temporal damping rate in `1/s` (`0.0` = instant/undamped).
    #[inline]
    #[must_use]
    pub const fn with_temporal_damping(mut self, rate: f32) -> Self {
        if rate.is_finite() {
            self.temporal_damping = if rate > 0.0 { rate } else { 0.0 };
        }
        self
    }

    /// Sets the minimum luminous intensity cutoff below which bounce VPLs are culled (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_min_intensity(mut self, cutoff: f32) -> Self {
        if cutoff.is_finite() {
            self.min_intensity = if cutoff > 0.0 { cutoff } else { 0.0 };
        }
        self
    }

    /// Controls whether active [`Scene::spot_lights`] are automatically included (`true` by default).
    #[inline]
    #[must_use]
    pub const fn with_auto_spot_lights(mut self, enabled: bool) -> Self {
        self.auto_spot_lights = enabled;
        self
    }

    /// Controls whether emitted bounce [`PointLight`]s cast omnidirectional shadows (`false` by default).
    #[inline]
    #[must_use]
    pub const fn with_cast_shadow(mut self, cast_shadow: bool) -> Self {
        self.cast_shadow = cast_shadow;
        self
    }
}

/// Directed cone emitter (spotlight or player-held flashlight) traced by [`DynamicBounceSolver`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BounceEmitter {
    /// World-space origin of the beam.
    pub position: Vec3,
    /// Unit beam direction pointing *from* [`Self::position`] *towards* the target.
    pub direction: Vec3,
    /// **Linear** RGB beam color.
    pub color: [f32; 3],
    /// Luminous intensity multiplier.
    pub intensity: f32,
    /// Maximum reach of the beam in world units (`> 0.0`).
    pub range: f32,
    /// Inner full-brightness cone half-angle in radians.
    pub inner_angle: f32,
    /// Outer penumbra cutoff cone half-angle in radians (`inner_angle..π/2`).
    pub outer_angle: f32,
    /// Optional projected gobo texture registered in the [`Scene`].
    pub gobo: Option<TextureId>,
}

impl BounceEmitter {
    /// Creates a directed cone emitter from an sRGB `0xRRGGBB` color, `intensity`, `range`, and
    /// `outer_angle` half-cone in radians.
    pub fn new(
        position: Vec3,
        direction: Vec3,
        hex_srgb: u32,
        intensity: f32,
        range: f32,
        outer_angle: f32,
    ) -> Self {
        let max_outer = FRAC_PI_2 - 0.01;
        let outer = outer_angle.clamp(0.01, max_outer);
        Self {
            position,
            direction: direction.normalize_or(Vec3::NEG_Z),
            color: srgb_to_linear(hex_rgb(hex_srgb)),
            intensity: intensity.max(0.0),
            range: range.max(1e-3),
            inner_angle: outer * 0.72,
            outer_angle: outer,
            gobo: None,
        }
    }

    /// Creates a directed cone emitter at `position` aimed at `target`.
    pub fn look_at(
        position: Vec3,
        target: Vec3,
        hex_srgb: u32,
        intensity: f32,
        range: f32,
        outer_angle: f32,
    ) -> Self {
        Self::new(
            position,
            (target - position).normalize_or(Vec3::NEG_Z),
            hex_srgb,
            intensity,
            range,
            outer_angle,
        )
    }

    /// Converts a scene [`SpotLight`] into a [`BounceEmitter`].
    #[inline]
    pub fn from_spot_light(spot: &SpotLight) -> Self {
        let max_outer = FRAC_PI_2 - 0.01;
        let outer = spot.outer_angle.clamp(0.01, max_outer);
        let inner = spot.inner_angle.clamp(0.0, outer);
        Self {
            position: spot.position,
            direction: spot.direction.normalize_or(Vec3::NEG_Y),
            color: spot.color,
            intensity: spot.intensity.max(0.0),
            range: spot.range.max(1e-3),
            inner_angle: inner,
            outer_angle: outer,
            gobo: spot.gobo,
        }
    }

    /// Replaces the inner and outer cone half-angles in radians.
    #[must_use]
    pub fn with_angles(mut self, inner_angle: f32, outer_angle: f32) -> Self {
        let max_outer = FRAC_PI_2 - 0.01;
        let outer = outer_angle.clamp(0.01, max_outer);
        self.inner_angle = inner_angle.clamp(0.0, outer);
        self.outer_angle = outer;
        self
    }

    /// Tints the emitter from an sRGB `0xRRGGBB` hex literal.
    #[must_use]
    pub fn with_color_hex(mut self, hex_srgb: u32) -> Self {
        self.color = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Attaches an optional projected gobo texture.
    #[inline]
    #[must_use]
    pub const fn with_gobo(mut self, texture: TextureId) -> Self {
        self.gobo = Some(texture);
        self
    }

    /// Total radiant flux (`Φ = I * C * Ω_cone`) emitted into this spotlight's smoothstep cone in
    /// linear RGB units (`Ω_cone = 2π * (1 - 0.5 * (cos θ_in + cos θ_out))`).
    #[inline]
    pub fn radiant_flux(&self) -> [f32; 3] {
        let cos_eff = 0.5 * (self.inner_angle.cos() + self.outer_angle.cos());
        let omega = TAU * (1.0 - cos_eff).clamp(0.0, 1.0);
        let scale = self.intensity.max(0.0) * omega;
        [
            self.color[0].max(0.0) * scale,
            self.color[1].max(0.0) * scale,
            self.color[2].max(0.0) * scale,
        ]
    }
}

/// One resolved, temporally damped 1-bounce Virtual Point Light sample produced by
/// [`DynamicBounceSolver::step`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BounceLightSample {
    /// Zero-based emitter slot index that generated this bounce VPL.
    pub emitter_index: usize,
    /// Primary hit [`NodeId`] (if an active surface was struck on the most recent hit).
    pub hit_node: Option<NodeId>,
    /// Damped world-space surface intersection centroid.
    pub hit_point: Vec3,
    /// Damped unit world-space surface normal facing the incoming beam.
    pub hit_normal: Vec3,
    /// Damped linear RGB hemispherical reflectance (`0.0..=1.0`) sampled from the hit surface.
    pub surface_albedo: [f32; 3],
    /// Damped linear RGB direct spotlight irradiance arriving at [`Self::hit_point`].
    pub incoming_irradiance: [f32; 3],
    /// World-space VPL position (`hit_point + hit_normal * normal_offset`).
    pub position: Vec3,
    /// Peak-normalized **linear** RGB color of the bounce [`PointLight`] (`0.0..=1.0`).
    pub color: [f32; 3],
    /// Luminous intensity of the bounce [`PointLight`] (`>= 0.0`).
    pub intensity: f32,
    /// Finite attenuation cutoff radius of the bounce [`PointLight`] in world units (`> 0.0`).
    pub range: f32,
    /// Whether this bounce [`PointLight`] casts omnidirectional shadows.
    pub cast_shadow: bool,
}

impl BounceLightSample {
    /// Converts this bounce sample into a Relic [`PointLight`].
    #[inline]
    pub fn to_point_light(&self) -> PointLight {
        PointLight::from_linear(self.position, self.color, self.intensity, self.range)
            .with_cast_shadow(self.cast_shadow)
    }

    /// Total `4π` omnidirectional radiant flux (`4π * I * color`) of this virtual point light.
    #[inline]
    pub fn radiant_flux_sphere(&self) -> [f32; 3] {
        let scale = 4.0 * PI * self.intensity.max(0.0);
        [
            self.color[0].max(0.0) * scale,
            self.color[1].max(0.0) * scale,
            self.color[2].max(0.0) * scale,
        ]
    }

    /// Front-hemisphere `2π` radiant flux (`2π * I * color`) radiated into the room away from the wall.
    #[inline]
    pub fn radiant_flux_hemisphere(&self) -> [f32; 3] {
        let scale = TAU * self.intensity.max(0.0);
        [
            self.color[0].max(0.0) * scale,
            self.color[1].max(0.0) * scale,
            self.color[2].max(0.0) * scale,
        ]
    }
}

/// Explicit per-emitter temporal tracking state machine.
#[derive(Clone, Copy, Debug)]
enum SlotState {
    /// No active bounce light in this slot.
    Inactive,
    /// Tracking a live or smoothly decaying bounce VPL.
    Active {
        hit_node: Option<NodeId>,
        hit_point: Vec3,
        hit_normal: Vec3,
        surface_albedo: Vec3,
        incoming_irradiance: Vec3,
        /// Unscaled (`bounce_strength = 1.0`) linear RGB VPL intensity vector.
        unit_vpl_rgb: Vec3,
        emitter_range: f32,
    },
}

/// Deterministic, zero-allocation 1-bounce Virtual Point Light (VPL) solver.
#[derive(Clone, Debug)]
pub struct DynamicBounceSolver {
    config: DynamicBounceConfig,
    custom_emitters: Vec<BounceEmitter>,
    gathered_emitters: Vec<BounceEmitter>,
    slots: [SlotState; MAX_DYNAMIC_BOUNCE_LIGHTS],
    samples: Vec<BounceLightSample>,
}

impl Default for DynamicBounceSolver {
    fn default() -> Self {
        Self::new()
    }
}

impl DynamicBounceSolver {
    /// Creates a new solver with [`DynamicBounceConfig::default`] and pre-allocated internal
    /// scratch buffers (`0` heap allocations during steady-state [`Self::step`] calls).
    pub fn new() -> Self {
        Self::with_config(DynamicBounceConfig::new())
    }

    /// Creates a new solver configured with `config` and pre-allocated internal buffers.
    pub fn with_config(config: DynamicBounceConfig) -> Self {
        Self {
            config,
            custom_emitters: Vec::with_capacity(MAX_DYNAMIC_BOUNCE_LIGHTS),
            gathered_emitters: Vec::with_capacity(MAX_DYNAMIC_BOUNCE_LIGHTS),
            slots: [SlotState::Inactive; MAX_DYNAMIC_BOUNCE_LIGHTS],
            samples: Vec::with_capacity(MAX_DYNAMIC_BOUNCE_LIGHTS),
        }
    }

    /// Current solver configuration.
    #[inline]
    pub const fn config(&self) -> &DynamicBounceConfig {
        &self.config
    }

    /// Mutable access to the solver configuration.
    #[inline]
    pub fn config_mut(&mut self) -> &mut DynamicBounceConfig {
        &mut self.config
    }

    /// Replaces the solver configuration while preserving temporal damping state.
    #[inline]
    pub fn set_config(&mut self, config: DynamicBounceConfig) {
        self.config = config;
    }

    /// Resets all temporal damping history and active bounce samples (preserving buffer capacity).
    pub fn reset(&mut self) {
        self.slots = [SlotState::Inactive; MAX_DYNAMIC_BOUNCE_LIGHTS];
        self.samples.clear();
    }

    /// Registers an explicit [`BounceEmitter`] (such as a player flashlight not stored in
    /// [`Scene::spot_lights`]) up to [`MAX_DYNAMIC_BOUNCE_LIGHTS`], returning its index if added.
    pub fn register_emitter(&mut self, emitter: BounceEmitter) -> Option<usize> {
        if self.custom_emitters.len() >= MAX_DYNAMIC_BOUNCE_LIGHTS {
            return None;
        }
        let idx = self.custom_emitters.len();
        self.custom_emitters.push(emitter);
        Some(idx)
    }

    /// Replaces the list of explicitly registered [`BounceEmitter`]s (truncated to
    /// [`MAX_DYNAMIC_BOUNCE_LIGHTS`]), reusing internal capacity.
    pub fn set_emitters(&mut self, emitters: &[BounceEmitter]) {
        self.custom_emitters.clear();
        for &emitter in emitters.iter().take(MAX_DYNAMIC_BOUNCE_LIGHTS) {
            self.custom_emitters.push(emitter);
        }
    }

    /// Clears all explicitly registered [`BounceEmitter`]s (preserving capacity).
    pub fn clear_emitters(&mut self) {
        self.custom_emitters.clear();
    }

    /// Explicitly registered [`BounceEmitter`]s.
    #[inline]
    pub fn emitters(&self) -> &[BounceEmitter] {
        &self.custom_emitters
    }

    /// Bounce VPL samples produced by the most recent [`Self::step`].
    #[inline]
    pub fn samples(&self) -> &[BounceLightSample] {
        &self.samples
    }

    /// Evaluates 1-bounce VPLs against `scene` and advances temporal damping by `dt` seconds
    /// deterministically with **zero heap allocations**.
    ///
    /// Non-finite or negative `dt` values hold existing temporal smoothing without corrupting state,
    /// while live configuration edits (`bounce_strength`, `range_override`, `normal_offset`,
    /// `enabled`) take effect immediately even when `dt == 0.0`.
    pub fn step<'a>(&'a mut self, scene: &Scene, dt: f32) -> &'a [BounceLightSample] {
        self.samples.clear();
        if !self.config.enabled {
            return &self.samples;
        }

        let max_slots = self.config.max_lights.clamp(1, MAX_DYNAMIC_BOUNCE_LIGHTS);
        if !dt.is_finite() || dt < 0.0 {
            self.emit_samples_from_slots(max_slots);
            return &self.samples;
        }

        self.gathered_emitters.clear();
        if self.config.auto_spot_lights {
            for spot in scene.spot_lights() {
                if self.gathered_emitters.len() >= max_slots {
                    break;
                }
                if spot.intensity > 0.0 && spot.range > 1e-3 {
                    self.gathered_emitters
                        .push(BounceEmitter::from_spot_light(spot));
                }
            }
        }
        for &custom in &self.custom_emitters {
            if self.gathered_emitters.len() >= max_slots {
                break;
            }
            if custom.intensity > 0.0 && custom.range > 1e-3 {
                self.gathered_emitters.push(custom);
            }
        }

        let alpha = damping_alpha(self.config.temporal_damping, dt);
        let active_emitters = self.gathered_emitters.len();

        for slot_idx in 0..max_slots {
            let measured = self
                .gathered_emitters
                .get(slot_idx)
                .and_then(|emitter| measure_emitter_bounce(scene, emitter, &self.config));

            self.slots[slot_idx] = match (self.slots[slot_idx], measured) {
                (_, None) if slot_idx >= active_emitters => SlotState::Inactive,
                (SlotState::Inactive, None) => SlotState::Inactive,
                (SlotState::Inactive, Some(m)) => SlotState::Active {
                    hit_node: Some(m.hit_node),
                    hit_point: m.hit_point,
                    hit_normal: m.hit_normal,
                    surface_albedo: m.surface_albedo,
                    incoming_irradiance: m.incoming_irradiance,
                    unit_vpl_rgb: m.unit_vpl_rgb,
                    emitter_range: m.emitter_range,
                },
                (
                    SlotState::Active {
                        hit_point,
                        hit_normal,
                        surface_albedo,
                        incoming_irradiance,
                        unit_vpl_rgb,
                        emitter_range,
                        ..
                    },
                    Some(m),
                ) => SlotState::Active {
                    hit_node: Some(m.hit_node),
                    hit_point: hit_point.lerp(m.hit_point, alpha),
                    hit_normal: hit_normal
                        .lerp(m.hit_normal, alpha)
                        .normalize_or(m.hit_normal),
                    surface_albedo: surface_albedo.lerp(m.surface_albedo, alpha),
                    incoming_irradiance: incoming_irradiance.lerp(m.incoming_irradiance, alpha),
                    unit_vpl_rgb: unit_vpl_rgb.lerp(m.unit_vpl_rgb, alpha),
                    emitter_range: emitter_range + (m.emitter_range - emitter_range) * alpha,
                },
                (
                    SlotState::Active {
                        hit_node,
                        hit_point,
                        hit_normal,
                        surface_albedo,
                        incoming_irradiance,
                        unit_vpl_rgb,
                        emitter_range,
                    },
                    None,
                ) => {
                    let decayed = unit_vpl_rgb * (1.0 - alpha);
                    if decayed.max_element() * self.config.bounce_strength.max(1.0)
                        < self.config.min_intensity.max(1e-5)
                    {
                        SlotState::Inactive
                    } else {
                        SlotState::Active {
                            hit_node,
                            hit_point,
                            hit_normal,
                            surface_albedo,
                            incoming_irradiance: incoming_irradiance * (1.0 - alpha),
                            unit_vpl_rgb: decayed,
                            emitter_range,
                        }
                    }
                }
            };
        }
        for slot in self.slots.iter_mut().skip(max_slots) {
            *slot = SlotState::Inactive;
        }
        self.emit_samples_from_slots(max_slots);

        &self.samples
    }

    fn emit_samples_from_slots(&mut self, max_slots: usize) {
        for (slot_idx, slot) in self.slots.iter().copied().enumerate().take(max_slots) {
            if let SlotState::Active {
                hit_node,
                hit_point,
                hit_normal,
                surface_albedo,
                incoming_irradiance,
                unit_vpl_rgb,
                emitter_range,
            } = slot
            {
                let scaled_rgb =
                    (unit_vpl_rgb * self.config.bounce_strength.max(0.0)).max(Vec3::ZERO);
                let peak = scaled_rgb.max_element();
                if peak >= self.config.min_intensity && peak > 0.0 {
                    let norm_color = (scaled_rgb / peak).clamp(Vec3::ZERO, Vec3::ONE);
                    let range = self
                        .config
                        .range_override
                        .unwrap_or(emitter_range * self.config.range_scale.max(1e-3))
                        .max(0.1);
                    let position = hit_point + hit_normal * self.config.normal_offset.max(0.005);
                    self.samples.push(BounceLightSample {
                        emitter_index: slot_idx,
                        hit_node,
                        hit_point,
                        hit_normal,
                        surface_albedo: surface_albedo.to_array(),
                        incoming_irradiance: incoming_irradiance.to_array(),
                        position,
                        color: norm_color.to_array(),
                        intensity: peak,
                        range,
                        cast_shadow: self.config.cast_shadow,
                    });
                }
            }
        }
    }

    /// Steps this solver against `scene` by `dt` seconds and injects the resulting bounce
    /// [`PointLight`]s into `scene`'s dedicated dynamic-bounce light buffer with zero per-frame
    /// allocations.
    pub fn step_and_sync<'a>(&'a mut self, scene: &mut Scene, dt: f32) -> &'a [BounceLightSample] {
        let _ = self.step(scene, dt);
        scene.set_dynamic_bounce_samples(&self.samples);
        &self.samples
    }
}

impl Scene {
    /// Replaces this scene's dedicated dynamic 1-bounce virtual [`PointLight`] list from `samples`
    /// in place, reusing vector capacity with zero per-frame heap allocations once warm and leaving
    /// user-authored [`Self::point_lights`] untouched.
    pub fn set_dynamic_bounce_samples(&mut self, samples: &[BounceLightSample]) {
        if self.dynamic_bounce_lights.capacity() < samples.len() {
            self.dynamic_bounce_lights.reserve(
                samples
                    .len()
                    .max(MAX_DYNAMIC_BOUNCE_LIGHTS)
                    .saturating_sub(self.dynamic_bounce_lights.len()),
            );
        }
        self.dynamic_bounce_lights.clear();
        for sample in samples {
            if sample.intensity > 0.0 {
                self.dynamic_bounce_lights.push(sample.to_point_light());
            }
        }
    }

    /// Clears all dynamic 1-bounce virtual [`PointLight`]s on this scene (preserving capacity).
    pub fn clear_dynamic_bounce_lights(&mut self) {
        self.dynamic_bounce_lights.clear();
    }

    /// Active dynamic 1-bounce virtual [`PointLight`]s injected via [`Self::set_dynamic_bounce_samples`]
    /// or [`Self::step_dynamic_bounce`].
    #[inline]
    pub fn dynamic_bounce_lights(&self) -> &[PointLight] {
        &self.dynamic_bounce_lights
    }

    /// Steps `solver` against this scene by `dt` seconds and updates [`Self::dynamic_bounce_lights`]
    /// in place with zero per-frame allocations.
    pub fn step_dynamic_bounce<'a>(
        &mut self,
        solver: &'a mut DynamicBounceSolver,
        dt: f32,
    ) -> &'a [BounceLightSample] {
        solver.step_and_sync(self, dt)
    }
}

#[inline]
fn damping_alpha(rate: f32, dt: f32) -> f32 {
    if !dt.is_finite() || dt < 0.0 {
        return 0.0;
    }
    if rate <= 0.0 || dt == 0.0 {
        return 1.0;
    }
    (1.0 - (-rate * dt).exp()).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{BoxGeometry, PlaneGeometry};
    use crate::material::StandardMaterial;
    use crate::scene::Transform;
    use crate::texture::Texture2D;
    use crate::world::Mesh;

    fn build_two_wall_corridor() -> (Scene, NodeId, NodeId) {
        let mut scene = Scene::new();
        // Left wall at x = -3.0 facing +X: saturated terracotta red.
        let red_wall = scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(0.4, 6.0, 12.0),
                StandardMaterial::dielectric([0.82, 0.08, 0.04], 0.75),
            )
            .with_xyz(-3.2, 2.0, 0.0),
        );
        // Right wall at x = +3.0 facing -X: deep teal ceramic.
        let teal_wall = scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(0.4, 6.0, 12.0),
                StandardMaterial::dielectric([0.04, 0.58, 0.62], 0.25),
            )
            .with_xyz(3.2, 2.0, 0.0),
        );
        (scene, red_wall, teal_wall)
    }

    #[test]
    fn bounce_color_matches_hit_wall_albedo_and_offsets_along_normal() {
        let (mut scene, red_wall, teal_wall) = build_two_wall_corridor();
        let spot_idx = scene.add_spot_light(SpotLight::look_at(
            Vec3::new(0.0, 2.0, 2.0),
            Vec3::new(-3.0, 2.0, 0.0),
            0xffffff,
            120.0,
            16.0,
            0.35,
        ));
        let cfg = DynamicBounceConfig::new()
            .with_normal_offset(0.25)
            .with_temporal_damping(0.0);
        let mut solver = DynamicBounceSolver::with_config(cfg);

        let samples = scene.step_dynamic_bounce(&mut solver, 1.0 / 60.0);
        assert_eq!(samples.len(), 1);
        let s_red = samples[0];
        assert_eq!(s_red.hit_node, Some(red_wall));
        assert!(
            s_red.hit_normal.x > 0.95,
            "left wall normal must point +X into corridor: {:?}",
            s_red.hit_normal
        );
        assert!(
            (s_red.position.x - (s_red.hit_point.x + 0.25 * s_red.hit_normal.x)).abs() < 1e-4,
            "VPL must be lifted along hit normal"
        );
        assert!(
            s_red.color[0] > 0.95 && s_red.color[0] > s_red.color[1] * 6.0,
            "hitting red wall must emit red-dominant bounce light: {:?}",
            s_red.color
        );
        assert!(s_red.incoming_irradiance[0] > 1.0);
        assert_eq!(scene.dynamic_bounce_lights().len(), 1);

        // Aim spotlight at the right teal wall: bounce color flips to teal-cyan and normal to -X.
        scene.spot_lights_mut()[spot_idx] = SpotLight::look_at(
            Vec3::new(0.0, 2.0, 2.0),
            Vec3::new(3.0, 2.0, 0.0),
            0xffffff,
            120.0,
            16.0,
            0.35,
        );
        let samples = scene.step_dynamic_bounce(&mut solver, 1.0 / 60.0);
        assert_eq!(samples.len(), 1);
        let s_teal = samples[0];
        assert_eq!(s_teal.hit_node, Some(teal_wall));
        assert!(s_teal.hit_normal.x < -0.95);
        assert!(
            s_teal.color[2] > 0.95 && s_teal.color[1] > 0.85 && s_teal.color[0] < 0.15,
            "hitting teal wall must emit teal-dominant bounce light: {:?}",
            s_teal.color
        );
    }

    #[test]
    fn bounce_flux_is_strictly_energy_conserving_across_angles_distances_and_albedos() {
        for &outer_angle in &[0.12_f32, 0.35, 0.65, 1.05, 1.35] {
            for &dist in &[0.5_f32, 2.0, 6.0, 14.0] {
                for &albedo in &[[1.0_f32, 1.0, 1.0], [0.85, 0.25, 0.10], [0.95, 0.80, 0.30]] {
                    for &metallic in &[0.0_f32, 0.5, 1.0] {
                        let mut scene = Scene::new();
                        scene.add_mesh(
                            Mesh::new(
                                BoxGeometry::new(40.0, 40.0, 0.5),
                                StandardMaterial::new(albedo, metallic, 0.35),
                            )
                            .with_xyz(0.0, 0.0, -dist - 0.25),
                        );
                        let spot = SpotLight::look_at(
                            Vec3::ZERO,
                            Vec3::new(0.0, 0.0, -dist),
                            0xffe8c8,
                            180.0,
                            20.0,
                            outer_angle,
                        );
                        let emitter = BounceEmitter::from_spot_light(&spot);
                        let emitted_flux = emitter.radiant_flux();
                        scene.add_spot_light(spot);

                        let mut solver = DynamicBounceSolver::with_config(
                            DynamicBounceConfig::new()
                                .with_bounce_strength(1.0)
                                .with_rays_per_light(9),
                        );
                        let samples = solver.step(&scene, 0.0);
                        assert_eq!(samples.len(), 1);
                        let sphere_flux = samples[0].radiant_flux_sphere();
                        for c in 0..3 {
                            let max_reflected = emitted_flux[c] * albedo[c] + 1e-3;
                            assert!(
                                sphere_flux[c] <= max_reflected,
                                "channel {c} violated 4π energy conservation (angle={outer_angle}, dist={dist}, metallic={metallic}): vpl={} > allowed={}",
                                sphere_flux[c],
                                max_reflected
                            );
                        }
                        assert!(samples[0].intensity <= spot.intensity);
                    }
                }
            }
        }
    }

    #[test]
    fn temporal_damping_is_deterministic_ignores_bad_dt_and_converges_monotonically() {
        let (mut scene_a, _, _) = build_two_wall_corridor();
        scene_a.add_spot_light(SpotLight::look_at(
            Vec3::new(0.0, 2.0, 1.0),
            Vec3::new(-3.0, 2.0, 0.0),
            0xffffff,
            100.0,
            15.0,
            0.4,
        ));
        let mut scene_b = scene_a.clone();

        let cfg = DynamicBounceConfig::new().with_temporal_damping(10.0);
        let mut solver_a = DynamicBounceSolver::with_config(cfg);
        let mut solver_b = DynamicBounceSolver::with_config(cfg);

        // Initial hit snaps immediately with zero cold-start dark lag.
        let s0_a = solver_a.step(&scene_a, 0.0)[0];
        let s0_b = solver_b.step(&scene_b, 0.0)[0];
        assert_eq!(s0_a, s0_b);
        assert!(s0_a.position.x < -2.5);

        // Switch both spotlights to the right teal wall (+X) and step through identical dt sequence.
        let right_spot = SpotLight::look_at(
            Vec3::new(0.0, 2.0, 1.0),
            Vec3::new(3.0, 2.0, 0.0),
            0xffffff,
            100.0,
            15.0,
            0.4,
        );
        scene_a.spot_lights_mut()[0] = right_spot;
        scene_b.spot_lights_mut()[0] = right_spot;

        // Invalid / negative dt values must not mutate temporal state.
        for bad_dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.25] {
            let held = solver_a.step(&scene_a, bad_dt)[0];
            assert_eq!(held, s0_a);
        }

        let mut prev_x = s0_a.position.x;
        for step_idx in 0..45 {
            let dt = 1.0 / 60.0 + (step_idx % 3) as f32 * 0.002;
            let sa = solver_a.step(&scene_a, dt)[0];
            let sb = solver_b.step(&scene_b, dt)[0];
            assert_eq!(sa, sb, "step {step_idx} must be bit-identical across runs");
            assert!(
                sa.position.x > prev_x,
                "damped VPL x must glide monotonically from -3 toward +3: {} <= {}",
                sa.position.x,
                prev_x
            );
            prev_x = sa.position.x;
        }
        assert!(
            prev_x > 2.6,
            "after ~0.8s at rate 10/s VPL converges near right wall: {prev_x}"
        );
    }

    #[test]
    fn textured_albedo_sampling_tlas_traversal_and_steady_state_zero_reallocations() {
        let mut scene = Scene::new();
        // Left half of texture (u < 0.5) pure green, right half (u >= 0.5) pure magenta (2x1 sRGB).
        let split_tex = scene.add_texture(Texture2D::from_rgba8(
            2,
            1,
            vec![0, 255, 0, 255, 255, 0, 255, 255],
        ));
        scene.add_mesh(
            Mesh::new(
                PlaneGeometry::new(8.0, 4.0),
                StandardMaterial::dielectric([1.0, 1.0, 1.0], 0.6).with_albedo_map(split_tex),
            )
            .with_transform(
                Transform::from_xyz(0.0, 2.0, -4.0)
                    .with_rotation(glam::Quat::from_rotation_x(FRAC_PI_2)),
            ),
        );
        // Add 36 extra background meshes so `meshes.len() >= 32` exercises `MeshPickTlas`!
        for i in 0..36 {
            scene.add_mesh(
                Mesh::new(
                    BoxGeometry::cube(0.5),
                    StandardMaterial::dielectric([0.3, 0.3, 0.3], 0.8),
                )
                .with_xyz(-18.0 + i as f32, 8.0, -10.0),
            );
        }
        // Translucent glass pane in front of the textured wall must NOT block the bounce ray.
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(8.0, 4.0, 0.05),
                StandardMaterial::glass(0xffffff, 0.25),
            )
            .with_xyz(0.0, 2.0, -2.0),
        );
        // User-owned static point light must never be overwritten by dynamic bounce injection.
        let user_pt = PointLight::new(Vec3::new(0.0, 5.0, 0.0), 0xffaa44, 3.0, 8.0);
        scene.add_point_light(user_pt);

        let mut solver = DynamicBounceSolver::with_config(
            DynamicBounceConfig::new()
                .with_rays_per_light(1)
                .with_temporal_damping(12.0),
        );
        solver.register_emitter(BounceEmitter::look_at(
            Vec3::new(-2.0, 2.0, 0.0),
            Vec3::new(-2.0, 2.0, -4.0),
            0xffffff,
            90.0,
            12.0,
            0.3,
        ));

        // Warm frame 0 so `scene.dynamic_bounce_lights` reserves its fixed capacity.
        let s_left = scene.step_dynamic_bounce(&mut solver, 0.0)[0];
        assert!(
            s_left.color[1] > 0.95 && s_left.color[0] < 0.05,
            "left UV half must sample green texel: {:?}",
            s_left.color
        );
        assert_eq!(scene.point_lights(), &[user_pt]);

        let samples_ptr = solver.samples().as_ptr();
        let samples_cap = solver.samples.capacity();
        let gathered_cap = solver.gathered_emitters.capacity();
        let scene_bounce_ptr = scene.dynamic_bounce_lights().as_ptr();
        let scene_bounce_cap = scene.dynamic_bounce_lights.capacity();

        // Sweep across 200 frames and verify buffer pointers & capacities never reallocate.
        for frame in 1..=200 {
            let x = -2.5 + (frame as f32 / 200.0) * 5.0;
            solver.set_emitters(&[BounceEmitter::look_at(
                Vec3::new(x, 2.0, 0.0),
                Vec3::new(x, 2.0, -4.0),
                0xffffff,
                90.0,
                12.0,
                0.3,
            )]);
            let out = scene.step_dynamic_bounce(&mut solver, 1.0 / 60.0);
            assert_eq!(out.len(), 1);
            assert_eq!(solver.samples().as_ptr(), samples_ptr);
            assert_eq!(solver.samples.capacity(), samples_cap);
            assert_eq!(solver.gathered_emitters.capacity(), gathered_cap);
            assert_eq!(scene.dynamic_bounce_lights().as_ptr(), scene_bounce_ptr);
            assert_eq!(scene.dynamic_bounce_lights.capacity(), scene_bounce_cap);
        }

        let s_right = solver.samples()[0];
        assert!(
            s_right.color[0] > 0.90 && s_right.color[2] > 0.90 && s_right.color[1] < 0.10,
            "right UV half must converge to magenta texel: {:?}",
            s_right.color
        );
        assert_eq!(scene.point_lights(), &[user_pt]);
    }
}
