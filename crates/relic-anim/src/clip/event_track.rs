//! Deterministic timeline animation events / notifies ([`AnimEvent`], [`EventTrack`]).

use relic_core::LoopMode;

/// Deterministic timeline marker fired when clip playback crosses [`Self::time`].
#[derive(Clone, Debug, PartialEq)]
pub struct AnimEvent {
    /// Timestamp in seconds within `[0.0, clip.duration]`.
    pub time: f32,
    /// Event identifier (such as `"footstep_l"`, `"footstep_r"`, `"weapon_swing"`, or `"vfx_cue"`).
    pub name: String,
    /// Optional application-defined integer tag.
    pub payload: u32,
}

impl AnimEvent {
    /// Creates a timeline event at `time` seconds (`>= 0.0`) with `payload = 0`.
    pub fn new(time: f32, name: impl Into<String>) -> Self {
        Self {
            time: if time.is_finite() { time.max(0.0) } else { 0.0 },
            name: name.into(),
            payload: 0,
        }
    }

    /// Attaches an integer payload to this event.
    #[must_use]
    pub const fn with_payload(mut self, payload: u32) -> Self {
        self.payload = payload;
        self
    }
}

/// Stably sorted timeline of [`AnimEvent`] markers evaluated deterministically across
/// `[prev_time, curr_time]` playback windows (including single- and multi-loop wrap-around).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EventTrack {
    events: Vec<AnimEvent>,
}

impl EventTrack {
    /// Creates an empty [`EventTrack`].
    pub const fn new() -> Self {
        Self { events: Vec::new() }
    }

    /// Builds a sorted [`EventTrack`] from an iterator of [`AnimEvent`]s.
    pub fn from_events(events: impl IntoIterator<Item = AnimEvent>) -> Self {
        let mut list: Vec<AnimEvent> = events.into_iter().collect();
        list.sort_by(|a, b| a.time.total_cmp(&b.time));
        Self { events: list }
    }

    /// Inserts an [`AnimEvent`], preserving chronological order (and insertion order on ties).
    pub fn add_event(&mut self, event: AnimEvent) {
        self.events.push(event);
        self.events.sort_by(|a, b| a.time.total_cmp(&b.time));
    }

    /// Builder helper appending an [`AnimEvent`].
    #[must_use]
    pub fn with_event(mut self, event: AnimEvent) -> Self {
        self.add_event(event);
        self
    }

    /// Inserts a named notify event at `time` seconds (`payload = 0`).
    pub fn add_notify(&mut self, time: f32, name: impl Into<String>) {
        self.add_event(AnimEvent::new(time, name));
    }

    /// Builder helper appending a named notify event at `time` seconds (`payload = 0`).
    #[must_use]
    pub fn with_notify(mut self, time: f32, name: impl Into<String>) -> Self {
        self.add_notify(time, name);
        self
    }

    /// Number of events in this track.
    #[inline]
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// Whether this track contains zero events.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Sorted slice of events in chronological order.
    #[inline]
    pub fn events(&self) -> &[AnimEvent] {
        &self.events
    }

    /// Removes all events from this track.
    pub fn clear(&mut self) {
        self.events.clear();
    }

    /// Collects references to all [`AnimEvent`]s crossed over `[prev_t, cur_t)` into `out`,
    /// handling clip loop wrap-around (`prev_t > cur_t` or `cur_t >= duration`) deterministically.
    ///
    /// Does not clear `out` before appending so callers can aggregate events across multiple clips
    /// or layers.
    pub fn collect_events<'a>(
        &'a self,
        prev_t: f32,
        cur_t: f32,
        duration: f32,
        loop_mode: LoopMode,
        out: &mut Vec<&'a AnimEvent>,
    ) {
        if self.events.is_empty() || !prev_t.is_finite() || !cur_t.is_finite() {
            return;
        }
        if (cur_t - prev_t).abs() <= 1e-8 || !duration.is_finite() || duration <= 1e-8 {
            return;
        }

        match loop_mode {
            LoopMode::Once => {
                if cur_t < prev_t {
                    return;
                }
                let lo = prev_t.max(0.0);
                let hi = cur_t.min(duration);
                if lo >= duration {
                    return;
                }
                let include_end = prev_t < duration && cur_t >= duration;
                self.push_events_in_span(lo, hi, include_end, out);
            }
            LoopMode::Loop => {
                // Case 1: caller already wrapped cursor into `[0, duration)` (`0 <= cur_t < prev_t <= duration`).
                if prev_t >= 0.0 && prev_t <= duration && cur_t >= 0.0 && cur_t < prev_t {
                    self.push_events_in_span(prev_t, duration, true, out);
                    self.push_events_in_span(0.0, cur_t, false, out);
                    return;
                }
                if cur_t < prev_t {
                    return;
                }
                // Case 2: monotonic advancing `cur_t > prev_t` (may cross 0, 1, or N loop boundaries).
                let span = cur_t - prev_t;
                let p = prev_t.rem_euclid(duration);
                if p + span < duration {
                    self.push_events_in_span(p, p + span, false, out);
                } else {
                    self.push_events_in_span(p, duration, true, out);
                    let remaining = (p + span) - duration;
                    let full_loops = (remaining / duration).floor() as usize;
                    for _ in 0..full_loops {
                        self.push_events_in_span(0.0, duration, true, out);
                    }
                    let tail = remaining - (full_loops as f32) * duration;
                    if tail > 1e-8 {
                        self.push_events_in_span(0.0, tail, false, out);
                    }
                }
            }
            LoopMode::PingPong => {
                if cur_t > prev_t {
                    let lo = map_ping_pong(prev_t, duration);
                    let hi = map_ping_pong(cur_t, duration);
                    let (a, b) = if lo <= hi { (lo, hi) } else { (hi, lo) };
                    self.push_events_in_span(a, b, false, out);
                }
            }
        }
    }

    /// Collects owned clones of all [`AnimEvent`]s crossed over `[prev_t, cur_t)` into `out`.
    pub fn collect_events_owned(
        &self,
        prev_t: f32,
        cur_t: f32,
        duration: f32,
        loop_mode: LoopMode,
        out: &mut Vec<AnimEvent>,
    ) {
        let mut refs = Vec::new();
        self.collect_events(prev_t, cur_t, duration, loop_mode, &mut refs);
        out.extend(refs.into_iter().cloned());
    }

    /// Returns all [`AnimEvent`]s crossed over `[prev_t, cur_t)` in chronological firing order.
    pub fn fire_between(
        &self,
        prev_t: f32,
        cur_t: f32,
        duration: f32,
        loop_mode: LoopMode,
    ) -> Vec<AnimEvent> {
        let mut out = Vec::new();
        self.collect_events_owned(prev_t, cur_t, duration, loop_mode, &mut out);
        out
    }

    fn push_events_in_span<'a>(
        &'a self,
        lo: f32,
        hi: f32,
        include_hi: bool,
        out: &mut Vec<&'a AnimEvent>,
    ) {
        let start = self.events.partition_point(|e| e.time < lo);
        for ev in &self.events[start..] {
            if include_hi {
                if ev.time <= hi {
                    out.push(ev);
                } else {
                    break;
                }
            } else if ev.time < hi {
                out.push(ev);
            } else {
                break;
            }
        }
    }
}

#[inline]
fn map_ping_pong(time: f32, duration: f32) -> f32 {
    let period = 2.0 * duration;
    let m = time.rem_euclid(period);
    if m <= duration { m } else { period - m }
}
