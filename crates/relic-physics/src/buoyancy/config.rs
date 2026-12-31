//! Pontoon volume descriptors, fluid parameters, and hull bindings for Archimedes buoyancy.

use glam::Vec3;

use crate::body::{PhysicsShape, RigidBodyId};

/// Freshwater density at standard conditions (`1000.0` kg/m³).
pub const DEFAULT_FLUID_DENSITY: f32 = 1000.0;

/// Typical ocean seawater density (`1025.0` kg/m³).
pub const SEAWATER_FLUID_DENSITY: f32 = 1025.0;

/// Default hydrodynamic linear drag coefficient.
pub const DEFAULT_BUOYANCY_LINEAR_DRAG: f32 = 2.4;

/// Default hydrodynamic angular drag coefficient.
pub const DEFAULT_BUOYANCY_ANGULAR_DRAG: f32 = 1.8;

/// Default horizontal water-current coupling gain.
pub const DEFAULT_BUOYANCY_FLOW_DRAG: f32 = 3.2;

/// Gauss-Legendre 2-point quadrature coordinate `1 / sqrt(3)` matching exact rectangular
/// waterplane second moments of area $I_{wp} = \frac{1}{3} A h^2$.
const INV_SQRT_3: f32 = 0.577_350_26;

/// Submergence volume curve and offset frame of a [`BuoyancyPontoon`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PontoonProfile {
    /// Body-local sub-box volume element whose vertical half-span projects [`BuoyancyPontoon::half_extents`]
    /// onto world `up`, giving exact linear Archimedes draft across arbitrary 3D orientations.
    #[default]
    LinearBox,
    /// Rotation-invariant horizontal wave-quadrature sample around the body's center of mass using
    /// the exact analytic spherical-cap volume fraction $s(u) = u^2 (3 - 2u)$.
    SphericalCapWorldXz,
}

/// One discrete volume element sampled against a [`relic_core::ShallowWaterField`] during buoyancy integration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BuoyancyPontoon {
    /// Offset from the body's center of mass (in body-local space for [`PontoonProfile::LinearBox`],
    /// or world-horizontal `XZ` for [`PontoonProfile::SphericalCapWorldXz`]).
    pub local_offset: Vec3,
    /// Share of the body's total displaced volume carried by this pontoon (`> 0.0`; weights are
    /// normalized across a body's pontoon set).
    pub volume_weight: f32,
    /// Local half-extents `(hx, hy, hz)` of this sub-volume element (`> 0.0` per axis).
    pub half_extents: Vec3,
    /// Volume integration profile.
    pub profile: PontoonProfile,
}

impl BuoyancyPontoon {
    /// Creates a body-local [`PontoonProfile::LinearBox`] pontoon at `local_offset` with isotropic
    /// `half_height` and `volume_weight`.
    #[inline]
    pub fn new(local_offset: Vec3, half_height: f32, volume_weight: f32) -> Self {
        let h = if half_height.is_finite() {
            half_height.abs().max(1e-3)
        } else {
            0.1
        };
        Self {
            local_offset: if local_offset.is_finite() {
                local_offset
            } else {
                Vec3::ZERO
            },
            volume_weight: if volume_weight.is_finite() {
                volume_weight.max(1e-5)
            } else {
                1.0
            },
            half_extents: Vec3::splat(h),
            profile: PontoonProfile::LinearBox,
        }
    }

    /// Creates a body-local [`PontoonProfile::LinearBox`] pontoon with anisotropic `half_extents`.
    #[inline]
    pub fn box_element(local_offset: Vec3, half_extents: Vec3, volume_weight: f32) -> Self {
        let he = if half_extents.is_finite() {
            half_extents.abs().max(Vec3::splat(1e-3))
        } else {
            Vec3::splat(0.1)
        };
        Self {
            local_offset: if local_offset.is_finite() {
                local_offset
            } else {
                Vec3::ZERO
            },
            volume_weight: if volume_weight.is_finite() {
                volume_weight.max(1e-5)
            } else {
                1.0
            },
            half_extents: he,
            profile: PontoonProfile::LinearBox,
        }
    }

    /// Synthesizes multi-point buoyancy pontoons tailored to `shape`.
    ///
    /// * `Box`: 8 octant Gauss-Legendre pontoons preserving exact upright & side-floating Archimedes
    ///   draft and exact rectangular waterplane metacentric height $BM = I_{wp} / V_{\text{sub}}$.
    /// * `Sphere`: 4 rotation-invariant horizontal wave-quadrature samples using the exact spherical-cap
    ///   volume curve $3u^2 - 2u^3$.
    /// * `Capsule`: 8 axial-and-lateral pontoons supporting both horizontal barrel rolling and
    ///   ballasted upright spar-buoy floating.
    /// * `TriMesh`: 8 octant pontoons derived from the mesh's local AABB.
    pub fn for_shape(shape: &PhysicsShape) -> Vec<Self> {
        match shape {
            PhysicsShape::Sphere { radius } => {
                let r = radius.abs().max(1e-3);
                let arm = r * 0.48;
                let mut out = Vec::with_capacity(4);
                for sx in [-1.0_f32, 1.0] {
                    for sz in [-1.0_f32, 1.0] {
                        out.push(Self {
                            local_offset: Vec3::new(sx * arm, 0.0, sz * arm),
                            volume_weight: 0.25,
                            half_extents: Vec3::splat(r),
                            profile: PontoonProfile::SphericalCapWorldXz,
                        });
                    }
                }
                out
            }
            PhysicsShape::Box { half_extents } => Self::octants_for_half_extents(*half_extents),
            PhysicsShape::Capsule {
                radius,
                half_height,
            } => {
                let r = radius.abs().max(1e-3);
                let hh = half_height.abs();
                if hh < 1e-4 {
                    return Self::for_shape(&PhysicsShape::Sphere { radius: r });
                }
                let total_hy = hh + r;
                let arm_xz = r * 0.52;
                let sub_he = Vec3::new(r * 0.5, total_hy * 0.5, r * 0.5);
                let mut out = Vec::with_capacity(8);
                for sy in [-0.5_f32, 0.5] {
                    for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                        out.push(Self::box_element(
                            Vec3::new(sx * arm_xz, sy * total_hy, sz * arm_xz),
                            sub_he,
                            0.125,
                        ));
                    }
                }
                out
            }
            PhysicsShape::TriMesh { mesh, scale } => {
                let he = mesh
                    .local_aabb()
                    .map_or(Vec3::splat(0.5), |b| b.half_extents() * scale.abs())
                    .max(Vec3::splat(1e-2));
                Self::octants_for_half_extents(he)
            }
        }
    }

    /// Generates a 10-pontoon flared naval boat/skiff hull array for overall `half_extents`
    /// (`x` = half-beam, `y` = half-depth, `z` = half-length).
    pub fn boat_hull(half_extents: Vec3) -> Vec<Self> {
        let he = half_extents.abs().max(Vec3::splat(0.05));
        let sub_keel = Vec3::new(he.x * 0.45, he.y * 0.48, he.z * 0.35);
        let sub_gunwale = Vec3::new(he.x * 0.42, he.y * 0.52, he.z * 0.32);
        vec![
            Self::box_element(Vec3::new(0.0, -he.y * 0.42, -he.z * 0.48), sub_keel, 0.14),
            Self::box_element(Vec3::new(0.0, -he.y * 0.42, he.z * 0.48), sub_keel, 0.14),
            Self::box_element(
                Vec3::new(-he.x * 0.68, -he.y * 0.18, -he.z * 0.52),
                sub_gunwale,
                0.11,
            ),
            Self::box_element(
                Vec3::new(he.x * 0.68, -he.y * 0.18, -he.z * 0.52),
                sub_gunwale,
                0.11,
            ),
            Self::box_element(
                Vec3::new(-he.x * 0.68, -he.y * 0.18, he.z * 0.52),
                sub_gunwale,
                0.11,
            ),
            Self::box_element(
                Vec3::new(he.x * 0.68, -he.y * 0.18, he.z * 0.52),
                sub_gunwale,
                0.11,
            ),
            Self::box_element(
                Vec3::new(-he.x * 0.88, he.y * 0.36, -he.z * 0.36),
                sub_gunwale,
                0.07,
            ),
            Self::box_element(
                Vec3::new(he.x * 0.88, he.y * 0.36, -he.z * 0.36),
                sub_gunwale,
                0.07,
            ),
            Self::box_element(
                Vec3::new(-he.x * 0.88, he.y * 0.36, he.z * 0.36),
                sub_gunwale,
                0.07,
            ),
            Self::box_element(
                Vec3::new(he.x * 0.88, he.y * 0.36, he.z * 0.36),
                sub_gunwale,
                0.07,
            ),
        ]
    }

    fn octants_for_half_extents(half_extents: Vec3) -> Vec<Self> {
        let he = half_extents.abs().max(Vec3::splat(1e-3));
        let sub_he = he * 0.5;
        let gx = he.x * INV_SQRT_3;
        let gy = he.y * 0.5;
        let gz = he.z * INV_SQRT_3;
        let mut out = Vec::with_capacity(8);
        for sy in [-1.0_f32, 1.0] {
            for sx in [-1.0_f32, 1.0] {
                for sz in [-1.0_f32, 1.0] {
                    out.push(Self::box_element(
                        Vec3::new(sx * gx, sy * gy, sz * gz),
                        sub_he,
                        0.125,
                    ));
                }
            }
        }
        out
    }
}

/// Fluid properties, hydrodynamic drag coefficients, waterline level, and optional custom
/// [`BuoyancyPontoon`] samples for Archimedes buoyancy integration.
#[derive(Clone, Debug, PartialEq)]
pub struct BuoyancyConfig {
    /// Fluid mass density in kg/m³ (default [`DEFAULT_FLUID_DENSITY`] = `1000.0`).
    pub fluid_density: f32,
    /// Hydrodynamic linear drag coefficient opposing relative translation through water.
    pub linear_drag: f32,
    /// Hydrodynamic rotational drag coefficient damping submerged pitch, roll, and yaw.
    pub angular_drag: f32,
    /// Reference calm-water world-space `Y` elevation (wave displacements add on top of this).
    pub water_level: f32,
    /// Coupling multiplier feeding hull motion and splash impacts back into
    /// [`relic_core::ShallowWaterField::add_hull_wake`] (`0.0` disables wake emission; default `1.0`).
    pub wake_coupling: f32,
    /// Coupling strength carrying submerged bodies along [`relic_core::ShallowWaterField::config`]'s `flow_velocity`.
    pub flow_drag: f32,
    /// Optional explicit sample pontoons; when empty, pontoons are auto-generated from the body's
    /// [`PhysicsShape`] (or [`BuoyantBody::pontoons`]).
    pub sample_points: Vec<BuoyancyPontoon>,
}

impl Default for BuoyancyConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl BuoyancyConfig {
    /// Creates a freshwater (`1000.0` kg/m³) buoyancy configuration with `water_level = 0.0`.
    #[inline]
    pub const fn new() -> Self {
        Self {
            fluid_density: DEFAULT_FLUID_DENSITY,
            linear_drag: DEFAULT_BUOYANCY_LINEAR_DRAG,
            angular_drag: DEFAULT_BUOYANCY_ANGULAR_DRAG,
            water_level: 0.0,
            wake_coupling: 1.0,
            flow_drag: DEFAULT_BUOYANCY_FLOW_DRAG,
            sample_points: Vec::new(),
        }
    }

    /// Sets fluid density in kg/m³ (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_fluid_density(mut self, fluid_density: f32) -> Self {
        if fluid_density.is_finite() {
            self.fluid_density = fluid_density.max(0.0);
        }
        self
    }

    /// Sets the hydrodynamic linear drag coefficient (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_linear_drag(mut self, linear_drag: f32) -> Self {
        if linear_drag.is_finite() {
            self.linear_drag = linear_drag.max(0.0);
        }
        self
    }

    /// Sets the hydrodynamic angular drag coefficient (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_angular_drag(mut self, angular_drag: f32) -> Self {
        if angular_drag.is_finite() {
            self.angular_drag = angular_drag.max(0.0);
        }
        self
    }

    /// Sets the world-space calm water-plane `Y` coordinate.
    #[inline]
    #[must_use]
    pub fn with_water_level(mut self, water_level: f32) -> Self {
        if water_level.is_finite() {
            self.water_level = water_level;
        }
        self
    }

    /// Sets the hull-to-water wake & splash feedback scale (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_wake_coupling(mut self, wake_coupling: f32) -> Self {
        if wake_coupling.is_finite() {
            self.wake_coupling = wake_coupling.max(0.0);
        }
        self
    }

    /// Sets the horizontal current drift coupling gain (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_flow_drag(mut self, flow_drag: f32) -> Self {
        if flow_drag.is_finite() {
            self.flow_drag = flow_drag.max(0.0);
        }
        self
    }

    /// Sets explicit multi-point buoyancy sample pontoons.
    #[inline]
    #[must_use]
    pub fn with_sample_points(mut self, sample_points: Vec<BuoyancyPontoon>) -> Self {
        self.sample_points = sample_points;
        self
    }
}

/// Binding coupling a dynamic [`RigidBodyId`] in [`crate::PhysicsWorld`] to Archimedes buoyancy and
/// [`relic_core::ShallowWaterField`] wake feedback.
#[derive(Clone, Debug, PartialEq)]
pub struct BuoyantBody {
    /// Target rigid body in [`crate::PhysicsWorld`].
    pub body_id: RigidBodyId,
    /// Per-body fluid, drag, and waterline configuration.
    pub config: BuoyancyConfig,
    /// Optional explicit total hull displacement volume in m³ (`None` uses `body.shape.volume()`).
    pub displaced_volume: Option<f32>,
    /// Optional horizontal wake footprint radius in meters (`None` infers from `body.shape`).
    pub hull_radius: Option<f32>,
    /// Local-space keel ballast offset of the center of gravity below the geometric origin
    /// (e.g. `Vec3::new(0.0, -0.18, 0.0)`), adding pendulum self-righting pitch/roll stability
    /// without altering vertical Archimedes draft.
    pub ballast_offset: Vec3,
    /// Cached multi-point pontoons (`empty` auto-derives from `config.sample_points` or `body.shape`).
    pub pontoons: Vec<BuoyancyPontoon>,
}

impl BuoyantBody {
    /// Wraps `body_id` with default freshwater buoyancy parameters and shape-derived pontoons.
    #[inline]
    pub fn new(body_id: RigidBodyId) -> Self {
        Self {
            body_id,
            config: BuoyancyConfig::default(),
            displaced_volume: None,
            hull_radius: None,
            ballast_offset: Vec3::ZERO,
            pontoons: Vec::new(),
        }
    }

    /// Wraps `body_id` and pre-computes multi-point [`BuoyancyPontoon`]s from `shape` once at setup
    /// so [`super::apply_buoyancy_step`] allocates zero memory per frame.
    pub fn from_shape(body_id: RigidBodyId, shape: &PhysicsShape) -> Self {
        Self {
            pontoons: BuoyancyPontoon::for_shape(shape),
            hull_radius: Some(inferred_hull_radius(shape)),
            displaced_volume: {
                let v = shape.volume();
                (v > 0.0).then_some(v)
            },
            ..Self::new(body_id)
        }
    }

    /// Creates a self-righting naval boat/skiff hull descriptor with 10 flared sponsons and keel ballast.
    pub fn boat_hull(body_id: RigidBodyId, half_extents: Vec3, displaced_volume: f32) -> Self {
        let he = half_extents.abs().max(Vec3::splat(0.05));
        Self {
            body_id,
            config: BuoyancyConfig::default()
                .with_linear_drag(2.2)
                .with_angular_drag(3.4),
            displaced_volume: Some(displaced_volume.max(1e-4)),
            hull_radius: Some((he.x.max(he.z) * 0.72).max(0.15)),
            ballast_offset: Vec3::new(0.0, -he.y * 0.45, 0.0),
            pontoons: BuoyancyPontoon::boat_hull(he),
        }
    }

    /// Replaces the [`BuoyancyConfig`].
    #[inline]
    #[must_use]
    pub fn with_config(mut self, config: BuoyancyConfig) -> Self {
        self.config = config;
        self
    }

    /// Sets an explicit total displaced hull volume in m³ (`> 0.0`).
    #[inline]
    #[must_use]
    pub fn with_displaced_volume(mut self, volume: f32) -> Self {
        if volume.is_finite() && volume > 0.0 {
            self.displaced_volume = Some(volume);
        }
        self
    }

    /// Sets the horizontal wake footprint radius in meters (`> 0.0`).
    #[inline]
    #[must_use]
    pub fn with_hull_radius(mut self, radius: f32) -> Self {
        if radius.is_finite() && radius > 0.0 {
            self.hull_radius = Some(radius);
        }
        self
    }

    /// Sets the local-space keel ballast offset (e.g. `Vec3::new(0.0, -0.2, 0.0)`).
    #[inline]
    #[must_use]
    pub fn with_ballast_offset(mut self, ballast_offset: Vec3) -> Self {
        if ballast_offset.is_finite() {
            self.ballast_offset = ballast_offset;
        }
        self
    }

    /// Replaces the explicit [`BuoyancyPontoon`] list.
    #[inline]
    #[must_use]
    pub fn with_pontoons(mut self, pontoons: Vec<BuoyancyPontoon>) -> Self {
        self.pontoons = pontoons;
        self
    }

    /// Convenience builder setting `config.fluid_density`.
    #[inline]
    #[must_use]
    pub fn with_fluid_density(mut self, fluid_density: f32) -> Self {
        self.config = self.config.with_fluid_density(fluid_density);
        self
    }

    /// Convenience builder setting `(linear_drag, angular_drag)` on `config`.
    #[inline]
    #[must_use]
    pub fn with_drag(mut self, linear_drag: f32, angular_drag: f32) -> Self {
        self.config = self
            .config
            .with_linear_drag(linear_drag)
            .with_angular_drag(angular_drag);
        self
    }

    /// Convenience builder setting `config.water_level`.
    #[inline]
    #[must_use]
    pub fn with_water_level(mut self, water_level: f32) -> Self {
        self.config = self.config.with_water_level(water_level);
        self
    }
}

/// Telemetry returned by [`super::apply_buoyancy_step`] and [`super::apply_buoyancy_step_with_config`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BuoyancyStepStats {
    /// Number of valid dynamic [`BuoyantBody`] entries evaluated.
    pub floating_body_count: usize,
    /// Number of bodies with positive submerged volume (`submerged_fraction > 0.0`).
    pub submerged_body_count: usize,
    /// Mean submerged volume fraction (`0.0..=1.0`) across all evaluated bodies.
    pub mean_submerged_fraction: f32,
    /// Sum of upward Archimedes buoyant force magnitudes applied across all bodies (Newtons).
    pub total_buoyant_force: f32,
    /// Number of bodies that emitted wake or splash impulses into the [`relic_core::ShallowWaterField`].
    pub wakes_emitted: u32,
}

#[inline]
pub(super) fn inferred_hull_radius(shape: &PhysicsShape) -> f32 {
    match shape {
        PhysicsShape::Sphere { radius } => radius.abs().max(0.05),
        PhysicsShape::Box { half_extents } => {
            let he = half_extents.abs();
            ((he.x + he.z) * 0.55).max(0.05)
        }
        PhysicsShape::Capsule {
            radius,
            half_height,
        } => (radius.abs() + half_height.abs() * 0.45).max(0.05),
        PhysicsShape::TriMesh { mesh, scale } => mesh
            .local_aabb()
            .map_or(0.5, |b| {
                let he = b.half_extents() * scale.abs();
                (he.x + he.z) * 0.5
            })
            .max(0.05),
    }
}
