//! Finger poses ([`HandPose`], [`Finger`]) described by how far each finger is curled.

/// One finger of a hand, from the thumb outwards.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Finger {
    /// Thumb.
    Thumb,
    /// Index finger.
    Index,
    /// Middle finger.
    Middle,
    /// Ring finger.
    Ring,
    /// Little finger.
    Pinky,
}

impl Finger {
    /// All fingers, thumb first.
    pub const ALL: [Self; 5] = [
        Self::Thumb,
        Self::Index,
        Self::Middle,
        Self::Ring,
        Self::Pinky,
    ];

    /// Position of this finger in [`Self::ALL`].
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Curl of the five fingers and how far they spread, relative to the bind pose.
///
/// A curl of `0.0` is the bind pose and `1.0` a closed fist. All presets are the same for both
/// hands; the rig knows which way each hand closes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HandPose {
    pub(crate) curl: [f32; 5],
    pub(crate) spread_deg: f32,
}

impl HandPose {
    /// The hand as it is in the bind pose.
    #[inline]
    pub const fn new() -> Self {
        Self {
            curl: [0.0; 5],
            spread_deg: 0.0,
        }
    }

    /// A hanging hand: fingers half open, more so towards the little finger.
    pub const fn relaxed() -> Self {
        Self {
            curl: [0.18, 0.16, 0.22, 0.27, 0.31],
            spread_deg: -2.0,
        }
    }

    /// A flat hand with the fingers apart.
    pub const fn open() -> Self {
        Self {
            curl: [-0.10, -0.05, -0.05, -0.05, -0.05],
            spread_deg: 7.0,
        }
    }

    /// A closed fist with the thumb over the fingers.
    pub const fn fist() -> Self {
        Self {
            curl: [0.85, 1.0, 1.0, 1.0, 1.0],
            spread_deg: -5.0,
        }
    }

    /// Fingers around a handle or a rail.
    pub const fn grip() -> Self {
        Self {
            curl: [0.55, 0.60, 0.64, 0.68, 0.72],
            spread_deg: -3.0,
        }
    }

    /// Index finger out, the others closed.
    pub const fn point() -> Self {
        Self {
            curl: [0.70, 0.02, 0.92, 0.96, 1.0],
            spread_deg: 0.0,
        }
    }

    /// Sets the curl of one `finger`: `0.0` is the bind pose, `1.0` closed.
    #[inline]
    #[must_use]
    pub const fn with_curl(mut self, finger: Finger, curl: f32) -> Self {
        self.curl[finger.index()] = curl;
        self
    }

    /// Fans the fingers out by `deg` at the index and little finger; negative closes them.
    #[inline]
    #[must_use]
    pub const fn with_spread_deg(mut self, deg: f32) -> Self {
        self.spread_deg = deg;
        self
    }

    /// Curl of `finger`.
    #[inline]
    pub const fn curl(self, finger: Finger) -> f32 {
        self.curl[finger.index()]
    }

    /// Interpolates towards `other`.
    #[must_use]
    pub fn lerp(self, other: Self, t: f32) -> Self {
        let mix = |a: f32, b: f32| a + (b - a) * t;
        Self {
            curl: std::array::from_fn(|i| mix(self.curl[i], other.curl[i])),
            spread_deg: mix(self.spread_deg, other.spread_deg),
        }
    }

    /// Flexion in degrees of joint `joint` (`0` = knuckle) of `finger`.
    pub(crate) fn flexion_deg(self, finger: usize, joint: usize) -> f32 {
        const FINGER: [f32; 3] = [78.0, 98.0, 62.0];
        const THUMB: [f32; 3] = [28.0, 38.0, 58.0];
        let full = if finger == 0 { THUMB } else { FINGER };
        let curl = self.curl[finger];
        if curl.is_finite() {
            curl.clamp(-0.25, 1.05) * full[joint]
        } else {
            0.0
        }
    }

    /// Sideways angle in degrees of `finger` at the knuckle, positive towards the thumb.
    pub(crate) fn splay_deg(self, finger: usize) -> f32 {
        const SHARE: [f32; 5] = [0.8, 1.0, 0.15, -0.45, -1.0];
        if self.spread_deg.is_finite() {
            self.spread_deg.clamp(-12.0, 20.0) * SHARE[finger]
        } else {
            0.0
        }
    }
}
