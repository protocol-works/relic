//! Opt-in per-pass GPU timings from timestamp queries ([`GpuTimings`]).
//!
//! A [`crate::Renderer`] with timings on ([`crate::Renderer::set_gpu_timings`]) asks every render
//! pass it records to write a timestamp where it begins and where it ends. The next frame
//! resolves the timestamps and copies them into one of a small ring of readback buffers, which
//! maps once the GPU has run that copy; a later frame reads it, so results trail the frame being
//! drawn by a few frames and nothing ever waits on the GPU. Everything is allocated once, when
//! timings are turned on, and nothing exists while they are off.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

/// The optional [`wgpu::Features`] behind GPU timings: `TIMESTAMP_QUERY`, which times whole
/// render passes. Relic never needs the `_INSIDE_ENCODERS` or `_INSIDE_PASSES` variants.
pub const GPU_TIMING_FEATURES: wgpu::Features = wgpu::Features::TIMESTAMP_QUERY;

/// The subset of [`GPU_TIMING_FEATURES`] that `adapter` supports, ready to be added to
/// [`wgpu::DeviceDescriptor::required_features`] by applications that create their own device
/// (or use [`crate::GpuContextOptions::with_gpu_timings`]). Empty where timestamps are
/// unavailable, as in many browsers.
#[inline]
pub fn supported_gpu_timing_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    adapter.features() & GPU_TIMING_FEATURES
}

/// Whether `device` was created with [`GPU_TIMING_FEATURES`], so
/// [`crate::Renderer::set_gpu_timings`] can turn timings on.
#[inline]
pub fn supports_gpu_timings(device: &wgpu::Device) -> bool {
    device.features().contains(GPU_TIMING_FEATURES)
}

/// GPU time spent in each pass of one frame, read back from timestamp queries
/// ([`crate::Renderer::gpu_timings`]).
///
/// Passes are named by what they do (`"shadow maps"`, `"scene"`, `"ssao"`, `"bloom"`,
/// `"taa resolve"`, `"tone map"`, ...) and listed in the order the frame first ran them; a stage
/// that records several passes, such as bloom's mip chain, is one entry holding their sum. Copies
/// between textures and work the host records in its own passes are not timed.
///
/// A pass is charged the time by which it ran past every pass recorded before it: from when it
/// started, or when the last of those finished if that was later, until it finished. Tiled GPUs
/// (Apple's, most mobile ones) start a pass's vertex work while earlier passes are still
/// shading, and passes that do not depend on each other overlap, so a pass's own begin and end
/// would count time spent on others too. Charged this way no time is counted twice and the
/// passes add up to at most [`Self::span_ms`]; the price is that a small pass running alongside a
/// long one shows little or none of its own cost, which stays with the long one.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GpuTimings {
    frame: u64,
    passes: Vec<(&'static str, f64)>,
    total_ms: f64,
    span_ms: f64,
    untimed_passes: u32,
}

impl GpuTimings {
    /// `(pass name, milliseconds)` for every timed pass, in the order the frame first ran them.
    #[inline]
    pub fn passes(&self) -> &[(&'static str, f64)] {
        &self.passes
    }

    /// Milliseconds spent in the pass named `name`, or `None` if the frame did not run it.
    pub fn pass_ms(&self, name: &str) -> Option<f64> {
        self.passes.iter().find(|(n, _)| *n == name).map(|p| p.1)
    }

    /// Sum of [`Self::passes`] in milliseconds.
    #[inline]
    pub fn total_ms(&self) -> f64 {
        self.total_ms
    }

    /// Milliseconds from the first timed pass starting to the last one finishing, gaps and
    /// untimed copies included.
    #[inline]
    pub fn span_ms(&self) -> f64 {
        self.span_ms
    }

    /// Which timed frame these timings were measured on, counting from `1` when timings were
    /// turned on.
    #[inline]
    pub fn frame(&self) -> u64 {
        self.frame
    }

    /// Passes the frame ran beyond the timer's capacity, left untimed (`0` unless a frame records
    /// an unusual number of passes, such as many offscreen views).
    #[inline]
    pub fn untimed_passes(&self) -> u32 {
        self.untimed_passes
    }

    /// Replaces these timings with the frame whose pass names are `names` and whose raw
    /// timestamps (a begin and an end per name, in the order the passes were recorded) are
    /// `ticks`, `period_ns` nanoseconds each. A pair that ends before it begins, or was never
    /// written (zero), counts as zero. Reuses the allocation of [`Self::passes`].
    fn fill(&mut self, frame: u64, names: &[&'static str], ticks: &[u64], period_ns: f32) {
        self.frame = frame;
        self.passes.clear();
        for name in names {
            if !self.passes.iter().any(|(n, _)| n == name) {
                self.passes.push((name, 0.0));
            }
        }
        // Passes that do not depend on each other overlap: charge each one only the time by
        // which it ran past every pass recorded before it.
        self.total_ms = 0.0;
        let mut first = u64::MAX;
        let mut last_end = 0;
        for (name, &[begin, end]) in names.iter().zip(ticks.as_chunks::<2>().0) {
            if begin == 0 || end < begin {
                continue;
            }
            first = first.min(begin);
            let ms = ticks_to_ms(end.saturating_sub(begin.max(last_end)), period_ns);
            last_end = last_end.max(end);
            self.total_ms += ms;
            if let Some(entry) = self.passes.iter_mut().find(|(n, _)| n == name) {
                entry.1 += ms;
            }
        }
        self.span_ms = ticks_to_ms(last_end.saturating_sub(first), period_ns);
    }
}

/// Converts a timestamp difference of `ticks`, `period_ns` nanoseconds each
/// ([`wgpu::Queue::get_timestamp_period`]), into milliseconds.
#[inline]
fn ticks_to_ms(ticks: u64, period_ns: f32) -> f64 {
    ticks as f64 * f64::from(period_ns) * 1e-6
}

/// Granularity of per-pass GPU timestamp queries ([`crate::Renderer::set_gpu_timing_detail`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuTimingDetail {
    /// Compact stage names (`"ssao"`, `"vbgi"`, `"ssr"`, `"bloom"`, `"scene"`, ...): sub-passes
    /// of a multi-pass stage are summed into one entry.
    #[default]
    Coarse,
    /// Fine-grained sub-pass names (`"ssao:depth-mip"`, `"ssao:trace"`, `"ssao:blur"`,
    /// `"vbgi:normals"`, `"vbgi:trace"`, `"vbgi:temporal"`, `"ssr:surface"`, `"ssr:hiz"`,
    /// `"ssr:trace"`, `"ssr:filter"`, `"ssr:composite"`, `"bloom:prefilter"`, `"bloom:down"`,
    /// `"bloom:up"`, ...) with a widened timestamp query pool.
    Detailed,
}

impl GpuTimingDetail {
    /// Maximum timed passes per frame for this detail level.
    #[inline]
    pub(crate) const fn max_passes(self) -> u32 {
        match self {
            Self::Coarse => MAX_PASSES_COARSE,
            Self::Detailed => MAX_PASSES_DETAILED,
        }
    }

    /// Timestamp queries allocated per ring slot (begin + end per pass).
    #[inline]
    pub(crate) const fn queries_per_slot(self) -> u32 {
        self.max_passes() * 2
    }

    /// Bytes of resolved timestamps per ring slot.
    #[inline]
    pub(crate) const fn slot_bytes(self) -> u64 {
        self.queries_per_slot() as u64 * wgpu::QUERY_SIZE as u64
    }

    /// Total queries across the full ring buffer.
    #[inline]
    pub(crate) const fn total_queries(self) -> u32 {
        self.queries_per_slot() * RING as u32
    }
}

/// Frames that can be in flight at once: one recording, one waiting to be resolved, the rest
/// waiting for the GPU.
const RING: usize = 4;
/// Most passes timed per frame in [`GpuTimingDetail::Coarse`] mode.
const MAX_PASSES_COARSE: u32 = 128;
/// Most passes timed per frame in [`GpuTimingDetail::Detailed`] mode.
const MAX_PASSES_DETAILED: u32 = 256;

const _: () = {
    assert!(
        GpuTimingDetail::Coarse
            .slot_bytes()
            .is_multiple_of(wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT)
    );
    assert!(
        GpuTimingDetail::Detailed
            .slot_bytes()
            .is_multiple_of(wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT)
    );
    assert!(GpuTimingDetail::Coarse.total_queries() <= wgpu::QUERY_SET_MAX_QUERIES);
    assert!(GpuTimingDetail::Detailed.total_queries() <= wgpu::QUERY_SET_MAX_QUERIES);
};

/// First query of ring slot `slot`.
#[inline]
fn slot_query_base(slot: usize, queries_per_slot: u32) -> u32 {
    slot as u32 * queries_per_slot
}

/// The ring slot after `slot`.
#[inline]
fn next_slot(slot: usize) -> usize {
    (slot + 1) % RING
}

/// The passes of the frame being recorded: their names, in order, and the passes left untimed.
#[derive(Debug)]
struct PassBook {
    /// First query of the slot being recorded, or `None` between frames.
    base: Option<u32>,
    max_passes: u32,
    names: Vec<&'static str>,
    untimed: u32,
}

impl PassBook {
    fn with_capacity(max_passes: u32) -> Self {
        Self {
            base: None,
            max_passes,
            names: Vec::with_capacity(max_passes as usize),
            untimed: 0,
        }
    }

    /// Starts recording a frame into the queries from `base`.
    fn open(&mut self, base: u32) {
        self.base = Some(base);
        self.names.clear();
        self.untimed = 0;
    }

    /// Records a pass named `name`, returning its begin and end query indices, or `None` when no
    /// frame is open or the frame has used every query.
    fn push(&mut self, name: &'static str) -> Option<(u32, u32)> {
        let base = self.base?;
        let index = self.names.len() as u32;
        if index >= self.max_passes {
            self.untimed = self.untimed.saturating_add(1);
            return None;
        }
        self.names.push(name);
        Some((base + 2 * index, base + 2 * index + 1))
    }
}

/// Hands out timestamp writes to the passes of the frame being recorded. Cheap to clone: the
/// [`crate::EffectComposer`] a renderer draws through holds a clone while the renderer owns the
/// [`GpuTimer`].
#[derive(Clone, Debug)]
pub(crate) struct PassTimer {
    query_set: wgpu::QuerySet,
    detail: GpuTimingDetail,
    book: Arc<Mutex<PassBook>>,
}

impl PassTimer {
    /// Selects `detailed` when [`GpuTimingDetail::Detailed`] is active, else `coarse`.
    #[inline]
    fn select_name(&self, coarse: &'static str, detailed: &'static str) -> &'static str {
        match self.detail {
            GpuTimingDetail::Coarse => coarse,
            GpuTimingDetail::Detailed => detailed,
        }
    }

    /// Timestamp writes for a render pass named `name`, or `None` outside a timed frame.
    pub(crate) fn pass(&self, name: &'static str) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        let (begin, end) = self.book.lock().ok()?.push(name)?;
        Some(wgpu::RenderPassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: Some(begin),
            end_of_pass_write_index: Some(end),
        })
    }

    /// Timestamp writes for a render sub-pass, recording `coarse` in [`GpuTimingDetail::Coarse`]
    /// mode and `detailed` in [`GpuTimingDetail::Detailed`] mode.
    #[inline]
    pub(crate) fn pass_sub(
        &self,
        coarse: &'static str,
        detailed: &'static str,
    ) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        self.pass(self.select_name(coarse, detailed))
    }

    /// Timestamp writes for a compute pass named `name`, or `None` outside a timed frame.
    #[cfg(feature = "compute")]
    pub(crate) fn compute_pass(
        &self,
        name: &'static str,
    ) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let (begin, end) = self.book.lock().ok()?.push(name)?;
        Some(wgpu::ComputePassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: Some(begin),
            end_of_pass_write_index: Some(end),
        })
    }

    /// Timestamp writes for a compute sub-pass, recording `coarse` in [`GpuTimingDetail::Coarse`]
    /// mode and `detailed` in [`GpuTimingDetail::Detailed`] mode.
    #[cfg(feature = "compute")]
    #[inline]
    pub(crate) fn compute_pass_sub(
        &self,
        coarse: &'static str,
        detailed: &'static str,
    ) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        self.compute_pass(self.select_name(coarse, detailed))
    }
}

/// [`PassTimer::pass`] through an optional timer: `None` while timings are off.
#[inline]
pub(crate) fn pass_writes<'a>(
    timer: Option<&'a PassTimer>,
    name: &'static str,
) -> Option<wgpu::RenderPassTimestampWrites<'a>> {
    timer?.pass(name)
}

/// [`PassTimer::pass_sub`] through an optional timer: `None` while timings are off.
#[inline]
pub(crate) fn sub_pass_writes<'a>(
    timer: Option<&'a PassTimer>,
    coarse: &'static str,
    detailed: &'static str,
) -> Option<wgpu::RenderPassTimestampWrites<'a>> {
    timer?.pass_sub(coarse, detailed)
}

/// [`PassTimer::compute_pass`] through an optional timer: `None` while timings are off.
#[cfg(feature = "compute")]
#[inline]
pub(crate) fn compute_pass_writes<'a>(
    timer: Option<&'a PassTimer>,
    name: &'static str,
) -> Option<wgpu::ComputePassTimestampWrites<'a>> {
    timer?.compute_pass(name)
}

/// [`PassTimer::compute_pass_sub`] through an optional timer: `None` while timings are off.
#[cfg(feature = "compute")]
#[inline]
pub(crate) fn sub_compute_pass_writes<'a>(
    timer: Option<&'a PassTimer>,
    coarse: &'static str,
    detailed: &'static str,
) -> Option<wgpu::ComputePassTimestampWrites<'a>> {
    timer?.compute_pass_sub(coarse, detailed)
}

const MAP_PENDING: u8 = 0;
const MAP_DONE: u8 = 1;
const MAP_FAILED: u8 = 2;
/// The command buffer carrying the copy was dropped without being submitted.
const MAP_ABANDONED: u8 = 3;

/// Sets a slot's map flag when the readback maps, or to [`MAP_ABANDONED`] if wgpu drops the
/// callback unrun because the encoder was never submitted.
struct MapSignal {
    flag: Arc<AtomicU8>,
    fired: bool,
}

impl MapSignal {
    fn finish(mut self, result: Result<(), wgpu::BufferAsyncError>) {
        self.fired = true;
        let state = if result.is_ok() { MAP_DONE } else { MAP_FAILED };
        self.flag.store(state, Ordering::Release);
    }
}

impl Drop for MapSignal {
    fn drop(&mut self) {
        if !self.fired {
            self.flag.store(MAP_ABANDONED, Ordering::Release);
        }
    }
}

/// Where a ring slot is in its round trip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotPhase {
    /// Free to record a frame into.
    Idle,
    /// Its frame's passes are recorded; the timestamps are resolved by the next frame.
    Recorded(SlotFrame),
    /// Its timestamps are being copied into the readback buffer and mapped.
    InFlight(SlotFrame),
}

/// The frame a ring slot holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SlotFrame {
    frame: u64,
    passes: usize,
    untimed: u32,
}

#[derive(Debug)]
struct Slot {
    readback: wgpu::Buffer,
    flag: Arc<AtomicU8>,
    names: Vec<&'static str>,
    phase: SlotPhase,
}

/// Owns the queries and buffers behind [`GpuTimings`]; see the module docs.
///
/// A frame's timestamps are resolved by the frame after it, from an encoder that is submitted
/// after the frame's own: some backends (Metal) write a pass's end timestamp asynchronously, so a
/// resolve in the same command buffer can read the last passes before their timestamps land.
#[derive(Debug)]
pub(crate) struct GpuTimer {
    passes: PassTimer,
    detail: GpuTimingDetail,
    queries_per_slot: u32,
    slot_bytes: u64,
    resolve: wgpu::Buffer,
    slots: [Slot; RING],
    /// Ring slot the open frame records into, or `None` between frames or when the next slot
    /// was still busy.
    recording: Option<usize>,
    next: usize,
    frame: u64,
    period_ns: f32,
    ticks: Vec<u64>,
    latest: Option<GpuTimings>,
}

impl GpuTimer {
    /// Allocates the queries and buffers for `detail`, or returns `None` if `device` lacks
    /// [`GPU_TIMING_FEATURES`].
    pub(crate) fn with_detail(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        detail: GpuTimingDetail,
    ) -> Option<Self> {
        if !supports_gpu_timings(device) {
            return None;
        }
        let max_passes = detail.max_passes();
        let queries_per_slot = detail.queries_per_slot();
        let slot_bytes = detail.slot_bytes();
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("relic-gpu-timings"),
            ty: wgpu::QueryType::Timestamp,
            count: detail.total_queries(),
        });
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-gpu-timings-resolve"),
            size: slot_bytes * RING as u64,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let slots = std::array::from_fn(|_| Slot {
            readback: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("relic-gpu-timings-readback"),
                size: slot_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            flag: Arc::new(AtomicU8::new(MAP_PENDING)),
            names: Vec::with_capacity(max_passes as usize),
            phase: SlotPhase::Idle,
        });
        Some(Self {
            passes: PassTimer {
                query_set,
                detail,
                book: Arc::new(Mutex::new(PassBook::with_capacity(max_passes))),
            },
            detail,
            queries_per_slot,
            slot_bytes,
            resolve,
            slots,
            recording: None,
            next: 0,
            frame: 0,
            period_ns: queue.get_timestamp_period(),
            ticks: Vec::with_capacity(queries_per_slot as usize),
            latest: None,
        })
    }

    /// Granularity this timer was allocated for.
    #[inline]
    pub(crate) fn detail(&self) -> GpuTimingDetail {
        self.detail
    }

    /// The handle passes take their timestamp writes from.
    #[inline]
    pub(crate) fn passes(&self) -> &PassTimer {
        &self.passes
    }

    /// The most recent frame read back.
    #[inline]
    pub(crate) fn latest(&self) -> Option<&GpuTimings> {
        self.latest.as_ref()
    }

    /// Reads back every frame that has mapped, records the resolve of the frame before onto
    /// `encoder`, then opens a frame in the next slot. If that slot is still busy (the GPU
    /// trails by more than the ring), this frame goes untimed rather than waiting.
    pub(crate) fn begin_frame(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        if self
            .slots
            .iter()
            .any(|s| matches!(s.phase, SlotPhase::InFlight(_)))
        {
            #[expect(
                clippy::let_underscore_must_use,
                reason = "non-blocking poll only pumps map callbacks of finished submissions"
            )]
            let _ = device.poll(wgpu::PollType::Poll);
        }
        for index in 0..RING {
            self.collect(index);
            self.resolve(index, encoder);
        }
        let slot = self.next;
        let Ok(mut book) = self.passes.book.lock() else {
            return;
        };
        if self.slots[slot].phase == SlotPhase::Idle {
            book.open(slot_query_base(slot, self.queries_per_slot));
            self.recording = Some(slot);
            self.next = next_slot(slot);
        } else {
            book.base = None;
            self.recording = None;
        }
    }

    /// Closes the open frame, keeping its pass names until the next frame resolves it.
    pub(crate) fn end_frame(&mut self) {
        let Some(index) = self.recording.take() else {
            return;
        };
        let Ok(mut book) = self.passes.book.lock() else {
            return;
        };
        book.base = None;
        let passes = book.names.len();
        let untimed = book.untimed;
        let slot = &mut self.slots[index];
        std::mem::swap(&mut slot.names, &mut book.names);
        if passes > 0 {
            self.frame += 1;
            slot.phase = SlotPhase::Recorded(SlotFrame {
                frame: self.frame,
                passes,
                untimed,
            });
        }
    }

    /// Resolves slot `index`'s timestamps into its readback buffer on `encoder` if its frame was
    /// recorded, mapping the buffer once `encoder` is submitted and has run.
    fn resolve(&mut self, index: usize, encoder: &mut wgpu::CommandEncoder) {
        let slot = &mut self.slots[index];
        let SlotPhase::Recorded(recorded) = slot.phase else {
            return;
        };
        let base = slot_query_base(index, self.queries_per_slot);
        let queries = recorded.passes as u32 * 2;
        let bytes = u64::from(queries) * u64::from(wgpu::QUERY_SIZE);
        let offset = self.slot_bytes * index as u64;
        encoder.resolve_query_set(
            &self.passes.query_set,
            base..base + queries,
            &self.resolve,
            offset,
        );
        encoder.copy_buffer_to_buffer(&self.resolve, offset, &slot.readback, 0, bytes);
        slot.flag.store(MAP_PENDING, Ordering::Release);
        let signal = MapSignal {
            flag: Arc::clone(&slot.flag),
            fired: false,
        };
        encoder.map_buffer_on_submit(&slot.readback, wgpu::MapMode::Read, 0..bytes, move |r| {
            signal.finish(r);
        });
        slot.phase = SlotPhase::InFlight(recorded);
    }

    /// Reads slot `index` back if its frame has mapped, and frees it once its round trip ends.
    fn collect(&mut self, index: usize) {
        let slot = &mut self.slots[index];
        let SlotPhase::InFlight(frame) = slot.phase else {
            return;
        };
        match slot.flag.load(Ordering::Acquire) {
            MAP_PENDING => return,
            MAP_DONE => {
                let bytes = frame.passes as u64 * 2 * u64::from(wgpu::QUERY_SIZE);
                self.ticks.clear();
                if let Ok(view) = slot.readback.slice(0..bytes).get_mapped_range() {
                    let (words, _) = view.as_chunks::<8>();
                    self.ticks
                        .extend(words.iter().map(|&b| u64::from_le_bytes(b)));
                }
                slot.readback.unmap();
                let newer = self.latest.as_ref().is_none_or(|t| t.frame < frame.frame);
                if newer && self.ticks.len() == frame.passes * 2 {
                    let latest = self.latest.get_or_insert_with(GpuTimings::default);
                    let names = &slot.names[..frame.passes];
                    latest.fill(frame.frame, names, &self.ticks, self.period_ns);
                    latest.untimed_passes = frame.untimed;
                }
            }
            _ => {}
        }
        slot.phase = SlotPhase::Idle;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ticks_convert_to_milliseconds_through_the_timestamp_period() {
        assert_eq!(ticks_to_ms(0, 1.0), 0.0);
        assert!((ticks_to_ms(1_000_000, 1.0) - 1.0).abs() < 1e-12);
        // A 24 MHz counter (41.67 ns a tick): 24,000 ticks are one millisecond.
        assert!((ticks_to_ms(24_000, 1e9 / 24e6) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn ring_slots_use_disjoint_aligned_query_ranges_and_wrap() {
        for detail in [GpuTimingDetail::Coarse, GpuTimingDetail::Detailed] {
            let qps = detail.queries_per_slot();
            assert!(detail.total_queries() <= wgpu::QUERY_SET_MAX_QUERIES);
            for slot in 0..RING {
                let base = slot_query_base(slot, qps);
                assert_eq!(base, slot as u32 * qps);
                let offset = u64::from(base) * u64::from(wgpu::QUERY_SIZE);
                assert!(offset.is_multiple_of(wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT));
            }
            assert_eq!(slot_query_base(RING - 1, qps) + qps, detail.total_queries());
        }
        assert!(GpuTimingDetail::Detailed.max_passes() > GpuTimingDetail::Coarse.max_passes());
        let order: Vec<usize> = std::iter::successors(Some(0), |&s| Some(next_slot(s)))
            .take(RING * 2)
            .collect();
        assert_eq!(order[..RING], (0..RING).collect::<Vec<_>>());
        assert_eq!(order[RING..], order[..RING]);
    }

    #[test]
    fn the_pass_book_hands_out_query_pairs_only_inside_a_frame_and_counts_overflow() {
        for detail in [GpuTimingDetail::Coarse, GpuTimingDetail::Detailed] {
            let max_passes = detail.max_passes();
            let qps = detail.queries_per_slot();
            let mut book = PassBook::with_capacity(max_passes);
            assert_eq!(book.push("scene"), None, "no frame is open");

            let base = slot_query_base(1, qps);
            book.open(base);
            assert_eq!(book.push("shadow maps"), Some((base, base + 1)));
            assert_eq!(book.push("scene"), Some((base + 2, base + 3)));
            for _ in 2..max_passes {
                assert!(book.push("bloom").is_some());
            }
            assert_eq!(book.push("bloom"), None);
            assert_eq!(book.push("tone map"), None);
            assert_eq!(book.untimed, 2);
            assert_eq!(book.names.len(), max_passes as usize);
            let capacity = book.names.capacity();

            // Reopening starts over without reallocating.
            book.open(slot_query_base(2, qps));
            assert_eq!(book.names.len(), 0);
            assert_eq!(book.untimed, 0);
            assert_eq!(book.names.capacity(), capacity);
            assert_eq!(
                book.push("scene"),
                Some((slot_query_base(2, qps), slot_query_base(2, qps) + 1))
            );
        }
    }

    #[test]
    fn timings_sum_passes_by_name_in_first_run_order_without_double_counting() {
        let mut timings = GpuTimings::default();
        // ns ticks: shadows 0.5 ms, scene 2 ms, bloom twice (0.25 + 0.5 ms), a gap before bloom.
        let names = ["shadow maps", "scene", "bloom", "bloom"];
        let ticks = [
            1_000_000, 1_500_000, // shadow maps
            1_500_000, 3_500_000, // scene
            4_000_000, 4_250_000, // bloom, first mip
            4_250_000, 4_750_000, // bloom, second mip
        ];
        timings.fill(7, &names, &ticks, 1.0);
        assert_eq!(timings.frame(), 7);
        let passes = timings.passes();
        assert_eq!(passes.len(), 3);
        assert_eq!(passes[0].0, "shadow maps");
        assert_eq!(passes[1].0, "scene");
        assert_eq!(passes[2].0, "bloom");
        assert!((passes[0].1 - 0.5).abs() < 1e-9);
        assert!((passes[1].1 - 2.0).abs() < 1e-9);
        assert!((timings.pass_ms("bloom").unwrap_or(0.0) - 0.75).abs() < 1e-9);
        assert_eq!(timings.pass_ms("ssao"), None);
        assert!((timings.total_ms() - 3.25).abs() < 1e-9);
        assert!(
            (timings.span_ms() - 3.75).abs() < 1e-9,
            "the span includes the gap"
        );

        // A tiled GPU starts every pass's vertex work early, and independent passes overlap:
        // each pass is charged only for running past the passes recorded before it.
        let ticks = [
            1_000_000, 2_000_000, // shadow maps: 1 ms
            1_010_000, 3_000_000, // scene: began early, 1 ms after the shadows
            1_020_000, 4_500_000, // reactive mask: 1.5 ms past the scene
            1_030_000, 4_000_000, // ssao: overlapped the reactive mask
        ];
        let names = ["shadow maps", "scene", "reactive mask", "ssao"];
        timings.fill(8, &names, &ticks, 1.0);
        let ms: Vec<f64> = timings.passes().iter().map(|p| p.1).collect();
        for (got, want) in ms.iter().zip([1.0, 1.0, 1.5, 0.0]) {
            assert!((got - want).abs() < 1e-9, "{ms:?}");
        }
        assert!((timings.total_ms() - 3.5).abs() < 1e-9);
        assert!((timings.span_ms() - 3.5).abs() < 1e-9);

        // Refilling reuses the list; a pass whose end precedes its begin counts as zero.
        timings.fill(9, &["scene"], &[10, 5], 1.0);
        assert_eq!(timings.passes(), &[("scene", 0.0)]);
        assert_eq!(timings.total_ms(), 0.0);
        assert_eq!(timings.span_ms(), 0.0);
    }
}
