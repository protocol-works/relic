//! Deterministic voxel scatter & regrowth: knock cubes loose, fling them, and grow them back.
//!
//! A [`VoxelScatterSim`] owns a set of *home* positions (one per cube — wall tiles, letter
//! voxels, figure cells…). [`VoxelScatterSim::poke`] releases the struck cube and its nearest
//! intact neighbours; [`VoxelScatterSim::pose`] then gives each cube's position, rotation, and
//! scale at any time — a pure function of `(time, pokes)`, so rendering never mutates state.
//!
//! Two recovery modes are supported ([`Recovery`]):
//!
//! * **Regrow** — debris flies for `linger` seconds, then each cube swells back in place with
//!   a slight overshoot (tunnel walls, terrain).
//! * **Rebuild** — debris stays gone until [`VoxelScatterSim::rebuild`] is called, then cubes
//!   spiral back home left-to-right (logos, sculptures).

use glam::{Quat, Vec3};
use relic_core::math::{clamp01, ease_out_cubic, hash, smoothstep};

/// How knocked-out cubes come back.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Recovery {
    /// Cubes regrow automatically: hidden from `linger` until `start`, then swell back over
    /// `duration` seconds (all measured from release).
    Regrow {
        /// Seconds after release when regrowth begins (should be `>= linger`).
        start: f32,
        /// Seconds the regrowth takes.
        duration: f32,
    },
    /// Cubes stay gone until [`VoxelScatterSim::rebuild`]; each then travels home over
    /// `travel` seconds, staggered by up to `spread` seconds from left (`-X`) to right.
    Rebuild {
        /// Seconds one cube takes to return.
        travel: f32,
        /// Extra delay across the full `X` extent of the set.
        spread: f32,
    },
}

/// Scatter tuning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScatterConfig {
    /// Cubes released per poke (the struck one plus its nearest intact neighbours).
    pub bite: usize,
    /// Seconds between successive releases within one bite.
    pub stagger: f32,
    /// Outward throw distance in world units.
    pub throw: f32,
    /// Constant acceleration applied to flying debris.
    pub gravity: Vec3,
    /// Base tumble rate in radians per second.
    pub spin_rate: f32,
    /// Seconds debris stays visible.
    pub linger: f32,
    /// Recovery mode.
    pub recovery: Recovery,
}

impl Default for ScatterConfig {
    fn default() -> Self {
        Self {
            bite: 7,
            stagger: 0.025,
            throw: 0.25,
            gravity: Vec3::new(0.0, -0.6, 0.0),
            spin_rate: 3.0,
            linger: 2.4,
            recovery: Recovery::Regrow {
                start: 2.8,
                duration: 1.0,
            },
        }
    }
}

/// Lifecycle phase of one cube at a given time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CubeState {
    /// At home and pickable.
    Intact,
    /// Flying debris.
    Flying,
    /// Hidden, waiting to regrow or be rebuilt.
    Gone,
    /// Swelling back in place (regrow mode).
    Regrowing,
    /// Travelling home (rebuild mode).
    Returning,
}

/// Where and how to draw one cube.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CubePose {
    /// World position.
    pub position: Vec3,
    /// Tumble rotation (identity when intact).
    pub rotation: Quat,
    /// Scale factor relative to the cube's normal size (`0` hides it).
    pub scale: f32,
    /// Phase.
    pub state: CubeState,
}

/// Back-out easing: overshoots slightly past `1` before settling (`p` in `0..=1`).
pub fn ease_out_back(p: f32) -> f32 {
    let p = clamp01(p) - 1.0;
    let back = 1.701_58_f32;
    1.0 + (back + 1.0) * p * p * p + back * p * p
}

/// Indices of up to `take` points nearest to `points[from]` that satisfy `alive`,
/// nearest first, ties broken by index (so the struck point leads when alive).
pub fn nearest_indices(
    points: &[Vec3],
    from: usize,
    take: usize,
    alive: impl Fn(usize) -> bool,
) -> Vec<usize> {
    let Some(&origin) = points.get(from) else {
        return Vec::new();
    };
    let mut candidates: Vec<(f32, usize)> = points
        .iter()
        .enumerate()
        .filter(|&(i, _)| alive(i))
        .map(|(i, p)| (p.distance_squared(origin), i))
        .collect();
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    candidates.into_iter().take(take).map(|(_, i)| i).collect()
}

/// A deterministic scatter/regrowth simulation over a fixed set of cubes.
#[derive(Clone, Debug)]
pub struct VoxelScatterSim {
    homes: Vec<Vec3>,
    along: Vec<f32>,
    loose_at: Vec<f32>,
    struck: Vec<usize>,
    rebuild_at: Option<f32>,
    config: ScatterConfig,
}

impl VoxelScatterSim {
    /// Creates a simulation with every cube intact at its home.
    pub fn new(homes: Vec<Vec3>, config: ScatterConfig) -> Self {
        let (min_x, max_x) = homes
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), p| {
                (lo.min(p.x), hi.max(p.x))
            });
        let span = (max_x - min_x).max(1e-6);
        let along = homes
            .iter()
            .map(|p| clamp01((p.x - min_x) / span))
            .collect();
        let n = homes.len();
        Self {
            homes,
            along,
            loose_at: vec![f32::INFINITY; n],
            struck: (0..n).collect(),
            rebuild_at: None,
            config,
        }
    }

    /// Number of cubes.
    pub fn len(&self) -> usize {
        self.homes.len()
    }

    /// Whether the set is empty.
    pub fn is_empty(&self) -> bool {
        self.homes.is_empty()
    }

    /// Home positions.
    pub fn homes(&self) -> &[Vec3] {
        &self.homes
    }

    /// Moves a home (for sets that drift or animate). Out-of-range indices are ignored.
    pub fn set_home(&mut self, index: usize, home: Vec3) {
        if let Some(h) = self.homes.get_mut(index) {
            *h = home;
        }
    }

    /// Current configuration.
    pub fn config(&self) -> &ScatterConfig {
        &self.config
    }

    #[inline]
    fn is_intact(&self, i: usize) -> bool {
        self.loose_at[i].is_infinite() && self.rebuild_at.is_none()
    }

    /// Releases the cube at `index` and its nearest intact neighbours at `time`.
    /// Returns how many cubes were released (`0` if `index` is not intact).
    pub fn poke(&mut self, index: usize, time: f32) -> usize {
        if index >= self.len() || !self.is_intact(index) {
            return 0;
        }
        let bitten = nearest_indices(&self.homes, index, self.config.bite.max(1), |i| {
            self.is_intact(i)
        });
        for (k, &i) in bitten.iter().enumerate() {
            self.loose_at[i] = time + self.config.stagger * k as f32;
            self.struck[i] = index;
        }
        bitten.len()
    }

    /// Whether any cube is currently away from home (rebuild mode: until rebuilt).
    pub fn is_broken(&self) -> bool {
        self.loose_at.iter().any(|t| t.is_finite())
    }

    /// Starts sending every missing cube home (rebuild mode; a no-op for regrow mode or when
    /// nothing is missing).
    pub fn rebuild(&mut self, time: f32) {
        if matches!(self.config.recovery, Recovery::Rebuild { .. }) && self.is_broken() {
            self.rebuild_at = Some(time);
        }
    }

    /// Restores every cube instantly.
    pub fn reset(&mut self) {
        self.loose_at.fill(f32::INFINITY);
        self.rebuild_at = None;
    }

    /// Retires finished regrowths / rebuilds so their cubes become intact and pickable again.
    pub fn step(&mut self, time: f32) {
        match self.config.recovery {
            Recovery::Regrow { start, duration } => {
                for t in &mut self.loose_at {
                    if t.is_finite() && time - *t >= start + duration {
                        *t = f32::INFINITY;
                    }
                }
            }
            Recovery::Rebuild { travel, spread } => {
                if self.rebuild_at.is_some_and(|r| time - r >= travel + spread) {
                    self.reset();
                }
            }
        }
    }

    /// Cubes that are intact (at home and pickable) at `time`.
    pub fn intact_count(&self, time: f32) -> usize {
        (0..self.len())
            .filter(|&i| self.pose(i, time).state == CubeState::Intact)
            .count()
    }

    /// The pose of cube `index` at `time` (an invisible pose for out-of-range indices).
    pub fn pose(&self, index: usize, time: f32) -> CubePose {
        let Some(&home) = self.homes.get(index) else {
            return CubePose {
                position: Vec3::ZERO,
                rotation: Quat::IDENTITY,
                scale: 0.0,
                state: CubeState::Gone,
            };
        };
        let at_home = |scale: f32, state: CubeState| CubePose {
            position: home,
            rotation: Quat::IDENTITY,
            scale,
            state,
        };
        let freed = self.loose_at[index];
        if freed > time {
            return at_home(1.0, CubeState::Intact);
        }
        let since = time - freed;
        let cfg = &self.config;

        if let Recovery::Rebuild { travel, spread } = cfg.recovery
            && let Some(r) = self.rebuild_at.filter(|&r| r >= freed)
        {
            let progress = clamp01((time - r - spread * self.along[index]) / travel.max(1e-3));
            let left = 1.0 - ease_out_cubic(progress);
            let from = hash(index as i32, 40) * std::f32::consts::TAU;
            let start = home + Vec3::new(from.cos(), -4.0, from.sin()) * Vec3::new(0.4, 1.0, 0.4);
            let turn = Quat::from_rotation_y(left * 2.6);
            let position = home + turn * ((start - home) * left);
            let scale = smoothstep(0.0, 0.2, progress)
                * (1.0 + 0.3 * (std::f32::consts::PI * smoothstep(0.7, 1.0, progress)).sin());
            return CubePose {
                position,
                rotation: Quat::from_rotation_y(left * 6.0),
                scale,
                state: if progress >= 1.0 {
                    CubeState::Intact
                } else {
                    CubeState::Returning
                },
            };
        }

        if since < cfg.linger {
            let origin = self.homes[self.struck[index]];
            let away = (home - origin)
                .try_normalize()
                .unwrap_or(Vec3::Y)
                .lerp(Vec3::Y, 0.25)
                .normalize_or(Vec3::Y);
            let thrown = cfg.throw * (1.0 - (-8.0 * since).exp());
            let position = home + away * thrown + 0.5 * cfg.gravity * since * since;
            let axis = Vec3::new(
                hash(index as i32, 13) - 0.5,
                hash(index as i32, 14) - 0.5,
                hash(index as i32, 15) - 0.5,
            )
            .normalize_or(Vec3::Z);
            let spin = since * cfg.spin_rate * (0.5 + hash(index as i32, 12));
            let scale = 1.0 - smoothstep(cfg.linger * 0.7, cfg.linger, since);
            return CubePose {
                position,
                rotation: Quat::from_axis_angle(axis, spin),
                scale,
                state: CubeState::Flying,
            };
        }

        match cfg.recovery {
            Recovery::Regrow { start, duration } if since >= start => {
                let p = (since - start) / duration.max(1e-3);
                if p >= 1.0 {
                    at_home(1.0, CubeState::Intact)
                } else {
                    at_home(ease_out_back(p).max(0.0), CubeState::Regrowing)
                }
            }
            _ => at_home(0.0, CubeState::Gone),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(n: usize) -> Vec<Vec3> {
        (0..n).map(|i| Vec3::new(i as f32, 0.0, 0.0)).collect()
    }

    #[test]
    fn poke_releases_nearest_bite_and_debris_falls() {
        let mut sim = VoxelScatterSim::new(row(20), ScatterConfig::default());
        assert_eq!(sim.poke(10, 1.0), 7);
        assert_eq!(sim.intact_count(1.0 + 0.2), 13);
        // The struck cube leads, its neighbours follow.
        assert_eq!(sim.pose(10, 1.0 + 0.5).state, CubeState::Flying);
        assert_eq!(sim.pose(0, 1.5).state, CubeState::Intact);
        let p = sim.pose(12, 1.0 + 1.5);
        assert!(p.position.y < 0.0, "gravity pulls debris down: {p:?}");
        assert!(
            p.position.x > 12.0,
            "debris flies away from the struck cube: {p:?}"
        );
        // Poking a loose cube does nothing.
        assert_eq!(sim.poke(10, 1.6), 0);
    }

    #[test]
    fn regrow_mode_heals_automatically() {
        let cfg = ScatterConfig::default();
        let mut sim = VoxelScatterSim::new(row(12), cfg);
        sim.poke(5, 0.0);
        assert_eq!(sim.pose(5, 2.6).state, CubeState::Gone);
        assert_eq!(sim.pose(5, 3.3).state, CubeState::Regrowing);
        let peak = (0..100)
            .map(|i| sim.pose(5, 2.8 + i as f32 * 0.01).scale)
            .fold(0.0_f32, f32::max);
        assert!(peak > 1.0, "regrowth overshoots: {peak}");
        sim.step(4.0);
        assert!(!sim.is_broken());
        assert_eq!(sim.intact_count(4.0), 12);
    }

    #[test]
    fn rebuild_mode_waits_then_returns_home() {
        let cfg = ScatterConfig {
            bite: 4,
            recovery: Recovery::Rebuild {
                travel: 0.75,
                spread: 0.8,
            },
            ..ScatterConfig::default()
        };
        let mut sim = VoxelScatterSim::new(row(10), cfg);
        sim.poke(3, 0.0);
        sim.step(30.0);
        assert!(sim.is_broken(), "rebuild mode never heals on its own");
        assert_eq!(sim.pose(3, 30.0).state, CubeState::Gone);
        sim.rebuild(30.0);
        assert_eq!(sim.pose(3, 30.2).state, CubeState::Returning);
        sim.step(31.6);
        assert!(!sim.is_broken());
        assert_eq!(sim.intact_count(31.6), 10);
    }
}
