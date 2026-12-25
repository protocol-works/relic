//! Stamps that tell whether part of a scene may have changed without reading it.

use std::fmt;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU64, Ordering};

/// Names the contents of a value: equal stamps mean equal contents, in any scene of the process.
/// Different stamps only mean that the contents may differ.
///
/// [`Self::touch`] is a plain store. The name itself is drawn from a process-wide counter by the
/// first [`Self::get`] after it, so a frame that edits every node still draws one.
#[derive(Default)]
pub(crate) struct Stamp(AtomicU64);

impl Stamp {
    /// Notes that the contents may have changed.
    #[inline]
    pub(crate) fn touch(&mut self) {
        *self.0.get_mut() = 0;
    }

    /// The name of the current contents, never zero.
    pub(crate) fn get(&self) -> u64 {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let named = self.0.load(Ordering::Relaxed);
        if named != 0 {
            return named;
        }
        let fresh = NEXT.fetch_add(1, Ordering::Relaxed);
        match self
            .0
            .compare_exchange(0, fresh, Ordering::Relaxed, Ordering::Relaxed)
        {
            Ok(_) => fresh,
            Err(named) => named,
        }
    }
}

/// A copy has the same contents, so it keeps the name until either is touched.
impl Clone for Stamp {
    fn clone(&self) -> Self {
        Self(AtomicU64::new(self.0.load(Ordering::Relaxed)))
    }
}

impl fmt::Debug for Stamp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Stamp")
    }
}

/// A value that is stamped as changed whenever it is borrowed mutably, whatever for.
#[derive(Clone, Default)]
pub(crate) struct Stamped<T> {
    value: T,
    stamp: Stamp,
}

impl<T> Stamped<T> {
    /// The stamp of the current value.
    #[inline]
    pub(crate) fn stamp(&self) -> u64 {
        self.stamp.get()
    }
}

impl<T> Deref for Stamped<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        &self.value
    }
}

impl<T> DerefMut for Stamped<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        self.stamp.touch();
        &mut self.value
    }
}

impl<T: fmt::Debug> fmt::Debug for Stamped<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.value.fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_share_a_stamp_until_either_is_borrowed_mutably() {
        let mut a = Stamped::<Vec<u32>>::default();
        a.push(1);
        let first = a.stamp();
        assert_eq!(a.stamp(), first, "reading changes nothing");
        assert_eq!(a.len(), 1);
        assert_eq!(a.stamp(), first);

        let mut b = a.clone();
        assert_eq!(b.stamp(), first, "equal contents");
        b.push(2);
        a.push(3);
        assert_ne!(a.stamp(), first);
        assert_ne!(b.stamp(), first);
        assert_ne!(a.stamp(), b.stamp(), "edited apart");

        let edited = a.stamp();
        std::mem::swap(&mut a, &mut b);
        assert_eq!(b.stamp(), edited, "the stamp moves with the contents");
        assert_eq!(format!("{b:?}"), "[1, 3]");
    }
}
