//! Sync markers and travel of clips that loop: what keeps the feet of several clips in step and on
//! the ground.

use glam::Vec3;

use super::PoseClip;

impl PoseClip {
    /// Names the events that mark matching moments of clips that loop, such as the plants of the
    /// left and the right foot, in the order in which they follow each other.
    ///
    /// Clips that are blended reach their first marker at the same time, then their second one and
    /// so on, however unevenly these are spread. Only the first event with each name counts. A
    /// clip that lacks one of them, or has them in a different order, has no markers; it is kept
    /// in step by its length alone.
    #[must_use]
    pub fn with_sync_markers(mut self, names: &[&str]) -> Self {
        let times: Option<Vec<f32>> = names
            .iter()
            .map(|name| self.events().iter().find(|e| e.name == *name))
            .map(|event| event.map(|e| self.wrapped(e.time)))
            .collect();
        self.sync = times.unwrap_or_default();
        let spans = (0..self.sync.len()).map(|k| self.span(k));
        let once_around = (spans.sum::<f32>() - self.duration).abs() < 1e-3 * self.duration;
        if !once_around || (0..self.sync.len()).any(|k| self.span(k) < 1e-3 * self.duration) {
            self.sync.clear();
        }
        self
    }

    /// Times of the sync markers in seconds, in the order of their names.
    pub fn sync_markers(&self) -> &[f32] {
        &self.sync
    }

    /// Sets the velocity in meters per second at which a character has to move while it plays this
    /// clip in place, relative to where it is heading (`+Z` is forward).
    #[must_use]
    pub fn with_travel(mut self, velocity: Vec3) -> Self {
        self.travel = if velocity.is_finite() {
            velocity
        } else {
            Vec3::ZERO
        };
        self
    }

    /// Velocity set by [`Self::with_travel`].
    pub const fn travel(&self) -> Vec3 {
        self.travel
    }

    /// Place in the cycle at `time`, `0.0..1.0`, the same in all clips whose markers match. It is
    /// `0.0` at the first marker, or at the start of a clip without any.
    pub fn cycle_at(&self, time: f32) -> f32 {
        if self.duration <= 1e-6 || !time.is_finite() {
            return 0.0;
        }
        let count = self.sync.len();
        let place = (0..count).find_map(|k| {
            let share = self.wrapped(time - self.sync[k]) / self.span(k);
            (share < 1.0).then(|| (k as f32 + share) / count as f32)
        });
        place
            .unwrap_or_else(|| self.wrapped(time) / self.duration)
            .rem_euclid(1.0)
    }

    /// Time in seconds of the place `cycle`, the inverse of [`Self::cycle_at`].
    pub fn time_at_cycle(&self, cycle: f32) -> f32 {
        let cycle = if cycle.is_finite() {
            cycle.rem_euclid(1.0)
        } else {
            0.0
        };
        let count = self.sync.len();
        if count == 0 {
            return self.wrapped(cycle * self.duration);
        }
        let place = cycle * count as f32;
        let k = (place as usize).min(count - 1);
        self.wrapped(self.sync[k] + (place - k as f32) * self.span(k))
    }

    /// Seconds from the marker `k` to the one after it.
    fn span(&self, k: usize) -> f32 {
        if self.sync.len() == 1 {
            return self.duration;
        }
        let next = self.sync[(k + 1) % self.sync.len()];
        self.wrapped(next - self.sync[k])
    }

    fn wrapped(&self, time: f32) -> f32 {
        time.rem_euclid(self.duration.max(1e-6))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clip::AnimEvent;

    fn clip(duration: f32, left: f32, right: f32) -> PoseClip {
        PoseClip::new("gait", duration)
            .with_event(AnimEvent::new(left, "l"))
            .with_event(AnimEvent::new(right, "r"))
            .with_sync_markers(&["l", "r"])
    }

    #[test]
    fn markers_are_reached_at_the_same_place_in_every_clip() {
        for clip in [
            clip(1.0, 0.1, 0.6),
            clip(0.7, 0.1, 0.3),
            clip(2.0, 1.7, 0.4),
        ] {
            let [left, right] = [clip.sync_markers()[0], clip.sync_markers()[1]];
            assert!(clip.cycle_at(left) < 1e-6);
            assert!((clip.cycle_at(right) - 0.5).abs() < 1e-6);
            for k in 0..50 {
                let time = clip.duration * k as f32 / 50.0;
                let back = clip.time_at_cycle(clip.cycle_at(time));
                let off = (back - time).abs();
                assert!(off.min(clip.duration - off) < 1e-5, "{time} -> {back}");
            }
        }
    }

    #[test]
    fn clips_without_all_markers_go_by_their_length() {
        let plain = PoseClip::new("idle", 4.0).with_sync_markers(&["l", "r"]);
        assert!(plain.sync_markers().is_empty());
        assert!((plain.cycle_at(1.0) - 0.25).abs() < 1e-6);
        assert!((plain.time_at_cycle(0.75) - 3.0).abs() < 1e-6);
    }
}
