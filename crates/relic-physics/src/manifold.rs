//! Zero-heap inline contact manifold storage ([`ContactPoint`], [`ManifoldPoints`],
//! [`ContactManifold`]).

use std::ops::{Deref, DerefMut};

use glam::Vec3;

use crate::body::RigidBodyId;

/// Maximum number of contact points stored in a single [`ContactManifold`].
pub const MAX_MANIFOLD_POINTS: usize = 4;

/// A single world- and local-space contact point on a [`ContactManifold`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ContactPoint {
    /// Contact point on `body_a`'s surface in world space.
    pub world_a: Vec3,
    /// Contact point on `body_b`'s surface in world space.
    pub world_b: Vec3,
    /// Contact point in `body_a`'s local space.
    pub local_a: Vec3,
    /// Contact point in `body_b`'s local space.
    pub local_b: Vec3,
    /// Penetration depth (`>= 0.0`) measured along `ContactManifold::normal` (`A -> B`).
    pub penetration: f32,
}

impl ContactPoint {
    /// Zero-initialized contact point used to pad inline [`ManifoldPoints`] storage.
    pub(crate) const ZERO: Self = Self {
        world_a: Vec3::ZERO,
        world_b: Vec3::ZERO,
        local_a: Vec3::ZERO,
        local_b: Vec3::ZERO,
        penetration: 0.0,
    };
}

/// Zero-heap inline collection of up to [`MAX_MANIFOLD_POINTS`] [`ContactPoint`] values.
///
/// Dereferences to `[ContactPoint]`, preserving indexing, slicing, `.len()`, `.is_empty()`, and
/// iteration ergonomics without per-manifold heap allocations.
#[derive(Clone, Copy, Debug)]
pub struct ManifoldPoints {
    buf: [ContactPoint; MAX_MANIFOLD_POINTS],
    len: u8,
}

impl Default for ManifoldPoints {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEq for ManifoldPoints {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl ManifoldPoints {
    /// Creates an empty inline contact point list.
    #[inline]
    pub const fn new() -> Self {
        Self {
            buf: [ContactPoint::ZERO; MAX_MANIFOLD_POINTS],
            len: 0,
        }
    }

    /// Creates a 1-point inline contact list containing `point`.
    #[inline]
    pub const fn from_single(point: ContactPoint) -> Self {
        let mut buf = [ContactPoint::ZERO; MAX_MANIFOLD_POINTS];
        buf[0] = point;
        Self { buf, len: 1 }
    }

    /// Creates an inline contact list from a full 4-point array.
    #[inline]
    pub const fn from_quad(points: [ContactPoint; MAX_MANIFOLD_POINTS]) -> Self {
        Self {
            buf: points,
            len: MAX_MANIFOLD_POINTS as u8,
        }
    }

    /// Number of stored contact points (`0..=MAX_MANIFOLD_POINTS`).
    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Returns `true` when zero contact points are stored.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Borrows the active contact points as a contiguous slice.
    #[inline]
    pub fn as_slice(&self) -> &[ContactPoint] {
        &self.buf[..self.len as usize]
    }

    /// Mutably borrows the active contact points as a contiguous slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [ContactPoint] {
        &mut self.buf[..self.len as usize]
    }

    /// Appends `point` if fewer than [`MAX_MANIFOLD_POINTS`] points are stored.
    #[inline]
    pub fn push(&mut self, point: ContactPoint) {
        let idx = self.len as usize;
        if idx < MAX_MANIFOLD_POINTS {
            self.buf[idx] = point;
            self.len += 1;
        }
    }

    /// Removes all stored contact points without reallocating.
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Copies up to [`MAX_MANIFOLD_POINTS`] points from `slice`.
    #[cfg(test)]
    #[inline]
    pub(crate) fn from_slice(slice: &[ContactPoint]) -> Self {
        let mut out = Self::new();
        for &pt in slice.iter().take(MAX_MANIFOLD_POINTS) {
            out.push(pt);
        }
        out
    }
}

impl Deref for ManifoldPoints {
    type Target = [ContactPoint];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl DerefMut for ManifoldPoints {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl AsRef<[ContactPoint]> for ManifoldPoints {
    #[inline]
    fn as_ref(&self) -> &[ContactPoint] {
        self.as_slice()
    }
}

impl AsMut<[ContactPoint]> for ManifoldPoints {
    #[inline]
    fn as_mut(&mut self) -> &mut [ContactPoint] {
        self.as_mut_slice()
    }
}

/// By-value iterator over the stored [`ContactPoint`]s of a [`ManifoldPoints`].
#[derive(Clone, Debug)]
pub struct ManifoldPointsIntoIter {
    buf: [ContactPoint; MAX_MANIFOLD_POINTS],
    idx: u8,
    len: u8,
}

impl Iterator for ManifoldPointsIntoIter {
    type Item = ContactPoint;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.idx < self.len {
            let pt = self.buf[self.idx as usize];
            self.idx += 1;
            Some(pt)
        } else {
            None
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = (self.len - self.idx) as usize;
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for ManifoldPointsIntoIter {}

impl IntoIterator for ManifoldPoints {
    type Item = ContactPoint;
    type IntoIter = ManifoldPointsIntoIter;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        ManifoldPointsIntoIter {
            buf: self.buf,
            idx: 0,
            len: self.len,
        }
    }
}

impl<'a> IntoIterator for &'a ManifoldPoints {
    type Item = &'a ContactPoint;
    type IntoIter = std::slice::Iter<'a, ContactPoint>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl<'a> IntoIterator for &'a mut ManifoldPoints {
    type Item = &'a mut ContactPoint;
    type IntoIter = std::slice::IterMut<'a, ContactPoint>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_mut_slice().iter_mut()
    }
}

/// Contact manifold between an ordered rigid-body pair `(body_a, body_b)`.
///
/// `normal` always points in world space from `body_a` toward `body_b` (`A -> B`), so applying a
/// positive normal separation impulse pushes `body_b` along `+normal` and `body_a` along `-normal`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactManifold {
    /// First body in the contacting pair.
    pub body_a: RigidBodyId,
    /// Second body in the contacting pair.
    pub body_b: RigidBodyId,
    /// Unit contact normal pointing from `body_a` toward `body_b` (`A -> B`).
    pub normal: Vec3,
    /// Up to [`MAX_MANIFOLD_POINTS`] reduced contact points sharing `normal`.
    pub points: ManifoldPoints,
}
