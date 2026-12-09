//! PLY body decoding: one element at a time, in ASCII or either binary byte order.

use super::{PlyElement, PlyError, PlyFormat, PlyPropertyType, PlyScalarType};

/// What to do with one property of an element while reading its rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Want {
    /// Consume and discard the value.
    Skip,
    /// Store the scalar in this slot of the row buffer.
    Slot(usize),
    /// Collect the list's items for the row callback.
    List,
}

/// Why a single row could not be decoded.
enum RowError {
    Eof,
    Bad(String),
}

/// Sequential reader over the bytes that follow `end_header`.
pub(crate) struct BodyReader<'a> {
    data: &'a [u8],
    pos: usize,
    format: PlyFormat,
}

impl<'a> BodyReader<'a> {
    pub(crate) const fn new(data: &'a [u8], format: PlyFormat) -> Self {
        Self {
            data,
            pos: 0,
            format,
        }
    }

    /// Bytes not consumed yet; an upper bound for any allocation driven by header counts.
    pub(crate) const fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    /// How many rows of `element` the remaining bytes could hold at most: the declared count,
    /// capped so that a hostile header cannot drive a large up-front allocation.
    pub(crate) fn row_capacity(&self, element: &PlyElement) -> usize {
        let min_row_bytes: usize = if self.format == PlyFormat::Ascii {
            // One digit and one separator per value.
            element.properties.len() * 2
        } else {
            let size = |property: &super::PlyProperty| match property.ty {
                PlyPropertyType::Scalar(ty) | PlyPropertyType::List { count: ty, .. } => ty.size(),
            };
            element.properties.iter().map(size).sum()
        };
        element
            .count
            .min((self.remaining() + 1) / min_row_bytes.max(1))
    }

    /// Consumes `element` without keeping any of it.
    pub(crate) fn skip_element(&mut self, element: &PlyElement) -> Result<(), PlyError> {
        let wants = vec![Want::Skip; element.properties.len()];
        self.read_element(element, &wants, &mut [], |_, _| Ok(()))
    }

    /// Reads every row of `element`, calling `on_row(slots, list)` once per row.
    ///
    /// `wants` has one entry per property. Scalars marked [`Want::Slot`] land in `slots`; the items
    /// of the property marked [`Want::List`] are passed as `list`.
    pub(crate) fn read_element(
        &mut self,
        element: &PlyElement,
        wants: &[Want],
        slots: &mut [f64],
        mut on_row: impl FnMut(&[f64], &[f64]) -> Result<(), String>,
    ) -> Result<(), PlyError> {
        if element.properties.is_empty() {
            return Ok(());
        }
        let fail = |row: usize, error: RowError| match error {
            RowError::Eof => PlyError::UnexpectedEof {
                element: element.name.clone(),
                row,
            },
            RowError::Bad(message) => {
                PlyError::MalformedData(format!("element `{}` row {row}: {message}", element.name))
            }
        };

        if let Some(layout) = FixedLayout::new(element, wants, self.format) {
            let bytes = element.count.checked_mul(layout.stride);
            let rest = self.data.get(self.pos..).unwrap_or_default();
            let Some(rows) = bytes.and_then(|len| rest.get(..len)) else {
                let available = self.remaining() / layout.stride;
                return Err(fail(available, RowError::Eof));
            };
            for (row, raw) in rows.chunks_exact(layout.stride).enumerate() {
                for &(offset, ty, slot) in &layout.fields {
                    let value = raw.get(offset..).and_then(|b| decode(b, ty, layout.big));
                    if let (Some(value), Some(out)) = (value, slots.get_mut(slot)) {
                        *out = value;
                    }
                }
                on_row(slots, &[]).map_err(|m| fail(row, RowError::Bad(m)))?;
            }
            self.pos += rows.len();
            return Ok(());
        }

        let mut list = Vec::new();
        for row in 0..element.count {
            list.clear();
            self.read_row(element, wants, slots, &mut list)
                .map_err(|e| fail(row, e))?;
            on_row(slots, &list).map_err(|m| fail(row, RowError::Bad(m)))?;
        }
        Ok(())
    }

    fn read_row(
        &mut self,
        element: &PlyElement,
        wants: &[Want],
        slots: &mut [f64],
        list: &mut Vec<f64>,
    ) -> Result<(), RowError> {
        for (index, property) in element.properties.iter().enumerate() {
            let want = wants.get(index).copied().unwrap_or(Want::Skip);
            match property.ty {
                PlyPropertyType::Scalar(ty) => {
                    let value = self.scalar(ty)?;
                    if let Want::Slot(slot) = want
                        && let Some(out) = slots.get_mut(slot)
                    {
                        *out = value;
                    }
                }
                PlyPropertyType::List { count, item } => {
                    let len = self.scalar(count)?;
                    // Each item takes at least one byte, which bounds hostile counts.
                    if !len.is_finite() || len < 0.0 || len.fract().abs() > 0.0 {
                        return Err(RowError::Bad(format!("invalid list length {len}")));
                    }
                    if len > self.remaining() as f64 {
                        return Err(RowError::Eof);
                    }
                    for _ in 0..len as usize {
                        let value = self.scalar(item)?;
                        if want == Want::List {
                            list.push(value);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn scalar(&mut self, ty: PlyScalarType) -> Result<f64, RowError> {
        if self.format == PlyFormat::Ascii {
            let token = self.token().ok_or(RowError::Eof)?;
            return std::str::from_utf8(token)
                .ok()
                .and_then(|text| text.parse::<f64>().ok())
                .ok_or_else(|| {
                    RowError::Bad(format!(
                        "`{}` is not a number",
                        String::from_utf8_lossy(token)
                    ))
                });
        }
        let big = self.format == PlyFormat::BinaryBigEndian;
        let value = self.data.get(self.pos..).and_then(|b| decode(b, ty, big));
        let value = value.ok_or(RowError::Eof)?;
        self.pos += ty.size();
        Ok(value)
    }

    /// Next whitespace-delimited ASCII token.
    fn token(&mut self) -> Option<&'a [u8]> {
        let rest = self.data.get(self.pos..)?;
        let start = rest.iter().position(|b| !b.is_ascii_whitespace())?;
        let rest = &rest[start..];
        let len = rest
            .iter()
            .position(u8::is_ascii_whitespace)
            .unwrap_or(rest.len());
        self.pos += start + len;
        Some(&rest[..len])
    }
}

/// Byte layout of an element whose binary rows all have the same size (no list properties).
struct FixedLayout {
    stride: usize,
    big: bool,
    /// `(byte offset, type, slot)` for each wanted scalar.
    fields: Vec<(usize, PlyScalarType, usize)>,
}

impl FixedLayout {
    fn new(element: &PlyElement, wants: &[Want], format: PlyFormat) -> Option<Self> {
        if format == PlyFormat::Ascii {
            return None;
        }
        let mut stride = 0usize;
        let mut fields = Vec::new();
        for (index, property) in element.properties.iter().enumerate() {
            let PlyPropertyType::Scalar(ty) = property.ty else {
                return None;
            };
            if let Some(&Want::Slot(slot)) = wants.get(index) {
                fields.push((stride, ty, slot));
            }
            stride += ty.size();
        }
        Some(Self {
            stride,
            big: format == PlyFormat::BinaryBigEndian,
            fields,
        })
    }
}

/// Decodes one binary scalar from the front of `bytes`.
fn decode(bytes: &[u8], ty: PlyScalarType, big: bool) -> Option<f64> {
    macro_rules! read {
        ($t:ty) => {{
            let raw = *bytes.first_chunk()?;
            f64::from(if big {
                <$t>::from_be_bytes(raw)
            } else {
                <$t>::from_le_bytes(raw)
            })
        }};
    }
    Some(match ty {
        PlyScalarType::I8 => read!(i8),
        PlyScalarType::U8 => read!(u8),
        PlyScalarType::I16 => read!(i16),
        PlyScalarType::U16 => read!(u16),
        PlyScalarType::I32 => read!(i32),
        PlyScalarType::U32 => read!(u32),
        PlyScalarType::F32 => read!(f32),
        PlyScalarType::F64 => read!(f64),
    })
}
