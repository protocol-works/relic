//! Batched per-frame dynamic GPU buffer uploads backed by [`wgpu::util::StagingBelt`].
//!
//! Dynamic per-frame uniform, instance, vertex, and indirect-argument writes inside
//! [`crate::Renderer`] route through [`BufferUploader`], which sub-allocates slices from a
//! ring-buffered [`wgpu::util::StagingBelt`] and records `copy_buffer_to_buffer` commands onto
//! the active [`wgpu::CommandEncoder`]. Call sites without an active encoder (such as standalone
//! [`crate::Renderer::prepare`]) fall back transparently to [`wgpu::Queue::write_buffer`].

use wgpu::util::StagingBelt;

/// Default [`wgpu::util::StagingBelt`] chunk size (512 KiB).
///
/// Large enough to absorb a full frame's dynamic scene uniforms, light arrays, shadow-slot
/// matrices, post-processing UBOs, and medium instance buffers in a single mapped staging chunk
/// without excessive idle memory overhead.
pub const DEFAULT_STAGING_BELT_CHUNK_SIZE: wgpu::BufferAddress = 512 * 1024;

/// Minimum allowed [`wgpu::util::StagingBelt`] chunk size (64 KiB, aligned to
/// [`wgpu::COPY_BUFFER_ALIGNMENT`]).
const MIN_STAGING_BELT_CHUNK_SIZE: wgpu::BufferAddress = 64 * 1024;

/// Clamps `chunk_size` to at least [`MIN_STAGING_BELT_CHUNK_SIZE`] and rounds up to a multiple of
/// [`wgpu::COPY_BUFFER_ALIGNMENT`].
pub(crate) fn sanitize_chunk_size(chunk_size: wgpu::BufferAddress) -> wgpu::BufferAddress {
    let clamped = chunk_size.max(MIN_STAGING_BELT_CHUNK_SIZE);
    let align = wgpu::COPY_BUFFER_ALIGNMENT;
    clamped.saturating_add(align - 1) / align * align
}

/// Routes dynamic per-frame GPU buffer writes either through a [`StagingBelt`] recording onto an
/// active [`wgpu::CommandEncoder`], or directly through [`wgpu::Queue::write_buffer`] when no
/// encoder is active.
pub(crate) enum BufferUploader<'a> {
    /// Direct queue write (used when no command encoder is active, e.g. standalone `prepare`).
    Queue(&'a wgpu::Queue),
    /// Batched ring-buffer staging write recorded onto `encoder`.
    Belt {
        belt: &'a mut StagingBelt,
        encoder: &'a mut wgpu::CommandEncoder,
        queue: &'a wgpu::Queue,
    },
}

impl<'a> BufferUploader<'a> {
    /// Creates an uploader that writes directly through `queue`.
    #[inline]
    pub(crate) fn from_queue(queue: &'a wgpu::Queue) -> Self {
        Self::Queue(queue)
    }

    /// Creates an uploader that routes aligned writes through `belt` onto `encoder`, falling back
    /// to `queue` only if an unaligned write is ever encountered.
    #[inline]
    pub(crate) fn from_belt(
        belt: &'a mut StagingBelt,
        encoder: &'a mut wgpu::CommandEncoder,
        queue: &'a wgpu::Queue,
    ) -> Self {
        Self::Belt {
            belt,
            encoder,
            queue,
        }
    }

    /// Creates a belt uploader when `encoder` is `Some`, or a direct queue uploader when `None`.
    #[inline]
    pub(crate) fn new(
        belt: &'a mut StagingBelt,
        encoder: Option<&'a mut wgpu::CommandEncoder>,
        queue: &'a wgpu::Queue,
    ) -> Self {
        match encoder {
            Some(encoder) => Self::from_belt(belt, encoder, queue),
            None => Self::from_queue(queue),
        }
    }

    /// Underlying [`wgpu::Queue`] (for non-buffer operations such as texture uploads).
    #[inline]
    pub(crate) fn queue(&self) -> &'a wgpu::Queue {
        match self {
            Self::Queue(queue) => queue,
            Self::Belt { queue, .. } => queue,
        }
    }

    /// Writes `data` into `buffer` at byte `offset`.
    ///
    /// Empty slices are a no-op. Writes whose `offset` or byte length is not a multiple of
    /// [`wgpu::COPY_BUFFER_ALIGNMENT`] fall back to [`wgpu::Queue::write_buffer`].
    #[inline]
    pub(crate) fn write_buffer(
        &mut self,
        buffer: &wgpu::Buffer,
        offset: wgpu::BufferAddress,
        data: &[u8],
    ) {
        if data.is_empty() {
            return;
        }
        match self {
            Self::Queue(queue) => queue.write_buffer(buffer, offset, data),
            Self::Belt {
                belt,
                encoder,
                queue,
            } => {
                let len = data.len() as u64;
                let align = wgpu::COPY_BUFFER_ALIGNMENT;
                if offset.is_multiple_of(align)
                    && len.is_multiple_of(align)
                    && let Some(size) = wgpu::BufferSize::new(len)
                {
                    let mut view = belt.write_buffer(encoder, buffer, offset, size);
                    view.copy_from_slice(data);
                } else {
                    queue.write_buffer(buffer, offset, data);
                }
            }
        }
    }
}

/// Writes `data` into `buffer` at byte `offset` through `belt` onto `encoder` when `belt` is
/// `Some`, falling back to `queue.write_buffer` when `belt` is `None`.
#[inline]
pub(crate) fn write_buffer_maybe_belt(
    queue: &wgpu::Queue,
    encoder: &mut wgpu::CommandEncoder,
    belt: Option<&mut StagingBelt>,
    buffer: &wgpu::Buffer,
    offset: wgpu::BufferAddress,
    data: &[u8],
) {
    match belt {
        Some(belt) => {
            BufferUploader::from_belt(belt, encoder, queue).write_buffer(buffer, offset, data)
        }
        None => queue.write_buffer(buffer, offset, data),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_chunk_size_clamps_and_aligns() {
        assert_eq!(sanitize_chunk_size(0), MIN_STAGING_BELT_CHUNK_SIZE);
        assert_eq!(sanitize_chunk_size(1024), MIN_STAGING_BELT_CHUNK_SIZE);
        assert_eq!(
            sanitize_chunk_size(MIN_STAGING_BELT_CHUNK_SIZE + 1),
            MIN_STAGING_BELT_CHUNK_SIZE + wgpu::COPY_BUFFER_ALIGNMENT
        );
        assert_eq!(
            sanitize_chunk_size(DEFAULT_STAGING_BELT_CHUNK_SIZE),
            DEFAULT_STAGING_BELT_CHUNK_SIZE
        );
        assert_eq!(sanitize_chunk_size(1024 * 1024), 1024 * 1024);
    }
}
