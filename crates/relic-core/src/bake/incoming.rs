//! Light arriving at a surface point while the baker gathers it, and where it comes from.

use glam::Vec3;

/// Rec. 709 luminance weights: how much each linear channel counts toward the brightness that
/// weighs a direction of incoming light.
const LUMINANCE: Vec3 = Vec3::new(0.2126, 0.7152, 0.0722);

/// Brightness of the linear color `light`.
fn luminance(light: Vec3) -> f32 {
    light.dot(LUMINANCE).max(0.0)
}

/// Light arriving at a surface point, and where it comes from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Incoming {
    /// The light, in lightmap units.
    pub(super) light: Vec3,
    /// Unit directions toward the light, each weighted by the luminance of the light it brings,
    /// summed: divided by the luminance of [`Self::light`] it is the mean direction.
    pub(super) toward: Vec3,
}

impl Incoming {
    pub(super) const NONE: Self = Self {
        light: Vec3::ZERO,
        toward: Vec3::ZERO,
    };

    /// `light` arriving from the unit direction `direction`.
    pub(super) fn from(direction: Vec3, light: Vec3) -> Self {
        Self {
            light,
            toward: direction * luminance(light),
        }
    }

    pub(super) fn add(&mut self, other: Self) {
        self.light += other.light;
        self.toward += other.toward;
    }

    pub(super) fn scaled(self, factor: f32) -> Self {
        Self {
            light: self.light * factor,
            toward: self.toward * factor,
        }
    }

    /// The luminance-weighted mean direction the light arrives from: a unit vector when it all
    /// comes from one direction, shorter the more it is spread, zero without light.
    pub(super) fn mean_direction(&self) -> Vec3 {
        let weight = luminance(self.light);
        let mean = self.toward / weight;
        if weight > 1e-12 && mean.is_finite() {
            mean.clamp_length_max(1.0)
        } else {
            Vec3::ZERO
        }
    }
}

/// What [`BakeWorld::receive`] gathered at a surface point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Received {
    /// The light averaged over the paths, and where it comes from.
    pub(super) incoming: Incoming,
    /// Paths that left from points buried inside a mesh.
    pub(super) buried: u32,
}

/// Light gathered by some of the paths of [`BakeWorld::receive`].
pub(super) struct Gathered {
    /// Summed over the paths, not yet averaged.
    pub(super) light: Incoming,
    pub(super) paths: u32,
    /// `(unblocked, total)` light that the paths' sampled points of each area light carry.
    pub(super) panels: Vec<(f32, f32)>,
}

impl Gathered {
    pub(super) fn new(panels: usize) -> Self {
        Self {
            light: Incoming::NONE,
            paths: 0,
            panels: vec![(0.0, 0.0); panels],
        }
    }

    pub(super) fn clear(&mut self) {
        self.light = Incoming::NONE;
        self.paths = 0;
        self.panels.fill((0.0, 0.0));
    }

    pub(super) fn add(&mut self, other: &Self) {
        self.light.add(other.light);
        self.paths += other.paths;
        for (sum, part) in self.panels.iter_mut().zip(&other.panels) {
            sum.0 += part.0;
            sum.1 += part.1;
        }
    }
}
