//! Bounds-checked big-endian reads over an immutable font byte buffer.

use super::FontError;

/// Read-only view of font bytes; every accessor returns [`FontError::Truncated`] instead of
/// panicking when an offset runs past the end.
#[derive(Clone, Copy, Debug)]
pub(super) struct Reader<'a> {
    data: &'a [u8],
}

impl<'a> Reader<'a> {
    pub(super) fn new(data: &'a [u8]) -> Self {
        Self { data }
    }

    pub(super) fn len(&self) -> usize {
        self.data.len()
    }

    fn bytes<const N: usize>(&self, offset: usize) -> Result<[u8; N], FontError> {
        offset
            .checked_add(N)
            .and_then(|end| self.data.get(offset..end))
            .and_then(|slice| slice.try_into().ok())
            .ok_or(FontError::Truncated)
    }

    pub(super) fn u8(&self, offset: usize) -> Result<u8, FontError> {
        self.bytes::<1>(offset).map(|[b]| b)
    }

    pub(super) fn i8(&self, offset: usize) -> Result<i8, FontError> {
        self.bytes::<1>(offset).map(i8::from_be_bytes)
    }

    pub(super) fn u16(&self, offset: usize) -> Result<u16, FontError> {
        self.bytes(offset).map(u16::from_be_bytes)
    }

    pub(super) fn i16(&self, offset: usize) -> Result<i16, FontError> {
        self.bytes(offset).map(i16::from_be_bytes)
    }

    pub(super) fn u32(&self, offset: usize) -> Result<u32, FontError> {
        self.bytes(offset).map(u32::from_be_bytes)
    }

    pub(super) fn tag(&self, offset: usize) -> Result<[u8; 4], FontError> {
        self.bytes(offset)
    }

    /// A signed 2.14 fixed-point number.
    pub(super) fn f2dot14(&self, offset: usize) -> Result<f32, FontError> {
        self.i16(offset).map(|v| f32::from(v) / 16384.0)
    }
}

/// `base + delta`, failing with [`FontError::Truncated`] on overflow.
pub(super) fn offset(base: usize, delta: usize) -> Result<usize, FontError> {
    base.checked_add(delta).ok_or(FontError::Truncated)
}
