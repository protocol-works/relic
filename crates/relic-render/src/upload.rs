//! Batched per-frame dynamic GPU buffer uploads backed by [`StagingBelt`].
//!
//! Dynamic per-frame uniform, instance, vertex, and indirect-argument writes inside
//! [`crate::Renderer`] route through [`BufferUploader`], which sub-allocates slices from a
//! ring-buffered [`StagingBelt`] and records `copy_buffer_to_buffer` commands onto
//! the active [`wgpu::CommandEncoder`]. Call sites without an active encoder (such as standalone
//! [`crate::Renderer::prepare`]) fall back transparently to [`wgpu::Queue::write_buffer`].

use std::fmt;
use std::sync::{Arc, Mutex};

/// Default [`StagingBelt`] chunk size (512 KiB).
///
/// Large enough to absorb a full frame's dynamic scene uniforms, light arrays, shadow-slot
/// matrices, post-processing UBOs, and medium instance buffers in a single mapped staging chunk
/// without excessive idle memory overhead.
pub const DEFAULT_STAGING_BELT_CHUNK_SIZE: wgpu::BufferAddress = 512 * 1024;

/// Minimum allowed [`StagingBelt`] chunk size (64 KiB, aligned to
/// [`wgpu::COPY_BUFFER_ALIGNMENT`]).
const MIN_STAGING_BELT_CHUNK_SIZE: wgpu::BufferAddress = 64 * 1024;

struct Chunk {
    buffer: wgpu::Buffer,
    offset: wgpu::BufferAddress,
}

impl Chunk {
    fn align_up(offset: wgpu::BufferAddress, align: wgpu::BufferAddress) -> wgpu::BufferAddress {
        let mask = align.saturating_sub(1);
        (offset.saturating_add(mask)) & !mask
    }

    fn can_allocate(&self, size: wgpu::BufferSize, align: wgpu::BufferAddress) -> bool {
        let start = Self::align_up(self.offset, align);
        start
            .checked_add(size.get())
            .is_some_and(|end| end <= self.buffer.size())
    }

    fn allocate(
        &mut self,
        size: wgpu::BufferSize,
        align: wgpu::BufferAddress,
    ) -> wgpu::BufferAddress {
        let start = Self::align_up(self.offset, align);
        self.offset = start.saturating_add(size.get());
        start
    }
}

/// Safe (`#![forbid(unsafe_code)]`) ring-buffered `MAP_WRITE | COPY_SRC` staging belt compatible
/// with `rune-gpu`'s `Buffer` and `CommandEncoder::map_buffer_on_submit`.
pub struct StagingBelt {
    device: wgpu::Device,
    chunk_size: wgpu::BufferAddress,
    active_chunks: Vec<Chunk>,
    closed_chunks: Vec<Chunk>,
    free_chunks: Vec<Chunk>,
    /// Chunks awaiting async remap completion, owned directly by the belt (never captured in
    /// `map_async` callbacks) so dropping the belt never leaves an `Arc<Device>` reference cycle.
    pending_chunks: Vec<(u64, Chunk)>,
    ready_ids: Arc<Mutex<Vec<u64>>>,
    next_chunk_id: u64,
}

impl fmt::Debug for StagingBelt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StagingBelt")
            .field("device", &self.device)
            .field("chunk_size", &self.chunk_size)
            .field("active_chunks", &self.active_chunks.len())
            .field("closed_chunks", &self.closed_chunks.len())
            .field("free_chunks", &self.free_chunks.len())
            .finish_non_exhaustive()
    }
}

impl StagingBelt {
    /// Creates a new ring-buffered staging belt allocating chunks of at least `chunk_size` bytes.
    pub fn new(device: wgpu::Device, chunk_size: wgpu::BufferAddress) -> Self {
        Self {
            device,
            chunk_size: sanitize_chunk_size(chunk_size),
            active_chunks: Vec::new(),
            closed_chunks: Vec::new(),
            free_chunks: Vec::new(),
            pending_chunks: Vec::new(),
            ready_ids: Arc::new(Mutex::new(Vec::new())),
            next_chunk_id: 0,
        }
    }

    fn receive_chunks(&mut self) {
        let mut guard = self
            .ready_ids
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for ready_id in guard.drain(..) {
            if let Some(pos) = self
                .pending_chunks
                .iter()
                .position(|(id, _)| *id == ready_id)
            {
                let (_, mut chunk) = self.pending_chunks.swap_remove(pos);
                chunk.offset = 0;
                self.free_chunks.push(chunk);
            }
        }
    }

    pub(crate) fn try_write_buffer(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::Buffer,
        offset: wgpu::BufferAddress,
        size: wgpu::BufferSize,
    ) -> Option<wgpu::BufferViewMut> {
        let align = wgpu::MAP_ALIGNMENT.max(wgpu::COPY_BUFFER_ALIGNMENT);
        if !offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
            || !size.get().is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
        {
            return None;
        }
        let mut chunk = if let Some(idx) = self
            .active_chunks
            .iter()
            .position(|c| c.can_allocate(size, align))
        {
            self.active_chunks.swap_remove(idx)
        } else {
            self.receive_chunks();
            if let Some(idx) = self
                .free_chunks
                .iter()
                .position(|c| c.can_allocate(size, align))
            {
                self.free_chunks.swap_remove(idx)
            } else {
                Chunk {
                    buffer: self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("relic-staging-belt-chunk"),
                        size: self.chunk_size.max(size.get()),
                        usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                        mapped_at_creation: true,
                    }),
                    offset: 0,
                }
            }
        };
        let src_offset = chunk.allocate(size, align);
        let end = src_offset.saturating_add(size.get());
        self.active_chunks.push(chunk);
        let idx = self.active_chunks.len() - 1;
        let slice = self.active_chunks[idx].buffer.slice(src_offset..end);
        let view = slice.get_mapped_range_mut().ok()?;
        encoder.copy_buffer_to_buffer(
            &self.active_chunks[idx].buffer,
            src_offset,
            target,
            offset,
            size.get(),
        );
        Some(view)
    }

    /// Unmaps all active chunks so encoded copies can be submitted to the queue.
    pub fn finish(&mut self) {
        for chunk in self.active_chunks.drain(..) {
            chunk.buffer.unmap();
            self.closed_chunks.push(chunk);
        }
    }

    /// Asynchronously remaps closed chunks for reuse once prior GPU submissions complete.
    pub fn recall(&mut self) {
        self.receive_chunks();
        for chunk in self.closed_chunks.drain(..) {
            let id = self.next_chunk_id;
            self.next_chunk_id = self.next_chunk_id.wrapping_add(1);
            let ready_ids = Arc::clone(&self.ready_ids);
            chunk
                .buffer
                .slice(..)
                .map_async(wgpu::MapMode::Write, move |res| {
                    if res.is_ok() {
                        ready_ids
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .push(id);
                    }
                });
            self.pending_chunks.push((id, chunk));
        }
    }

    /// Unmaps active chunks and schedules automatic remap onto `encoder` when submitted.
    pub fn finish_and_recall_on_submit(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.finish();
        self.receive_chunks();
        for chunk in self.closed_chunks.drain(..) {
            let id = self.next_chunk_id;
            self.next_chunk_id = self.next_chunk_id.wrapping_add(1);
            let ready_ids = Arc::clone(&self.ready_ids);
            encoder.map_buffer_on_submit(&chunk.buffer, wgpu::MapMode::Write, .., move |res| {
                if res.is_ok() {
                    ready_ids
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push(id);
                }
            });
            self.pending_chunks.push((id, chunk));
        }
    }
}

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
                    && let Some(mut view) = belt.try_write_buffer(encoder, buffer, offset, size)
                {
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
