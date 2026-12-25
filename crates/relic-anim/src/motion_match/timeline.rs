//! Finds the frame of a clip that is closest to a playback time.

use super::MotionFrameMeta;

/// Where the frames of one clip are in the database.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct ClipFrames {
    clip_index: usize,
    start: usize,
    end: usize,
    /// `start..end` holds only this clip, all of it, in ascending order of finite times.
    ordered: bool,
}

/// Lists where the frames of every clip are, ordered by clip index.
pub(super) fn index_clips(metas: &[MotionFrameMeta]) -> Vec<ClipFrames> {
    let mut runs: Vec<ClipFrames> = Vec::new();
    for (frame, meta) in metas.iter().enumerate() {
        match runs.last_mut() {
            Some(run) if run.clip_index == meta.clip_index => {
                run.ordered &= meta.time.is_finite() && metas[frame - 1].time <= meta.time;
                run.end = frame + 1;
            }
            _ => runs.push(ClipFrames {
                clip_index: meta.clip_index,
                start: frame,
                end: frame + 1,
                ordered: meta.time.is_finite(),
            }),
        }
    }
    runs.sort_by_key(|run| run.clip_index);
    runs.dedup_by(|later, kept| {
        let same_clip = later.clip_index == kept.clip_index;
        if same_clip {
            kept.end = later.end;
            kept.ordered = false;
        }
        same_clip
    });
    runs
}

/// The first of the frames of `clip_index` whose time is closest to `time`.
pub(super) fn closest_frame(
    metas: &[MotionFrameMeta],
    clips: &[ClipFrames],
    clip_index: usize,
    time: f32,
) -> Option<usize> {
    let found = clips
        .binary_search_by_key(&clip_index, |clip| clip.clip_index)
        .ok()?;
    let clip = clips.get(found)?;
    let frames = metas.get(clip.start..clip.end)?;
    let gap = |meta: &MotionFrameMeta| (meta.time - time).abs();
    if !clip.ordered || !time.is_finite() {
        return frames
            .iter()
            .enumerate()
            .filter(|(_, meta)| meta.clip_index == clip_index)
            .min_by(|a, b| gap(a.1).total_cmp(&gap(b.1)))
            .map(|(frame, _)| clip.start + frame);
    }
    // Gaps shrink up to `after` and grow from there.
    let after = frames.partition_point(|meta| meta.time < time);
    let (before, rest) = frames.split_at(after);
    let closest = match (before.last().map(gap), rest.first().map(gap)) {
        (Some(left), right) if right.is_none_or(|right| left <= right) => {
            before.partition_point(|meta| gap(meta) > left)
        }
        _ => after,
    };
    Some(clip.start + closest)
}

#[cfg(test)]
mod tests {
    use relic_core::math::hash;

    use super::*;

    fn scan(metas: &[MotionFrameMeta], clip_index: usize, time: f32) -> Option<usize> {
        let gap = |meta: &MotionFrameMeta| (meta.time - time).abs();
        metas
            .iter()
            .enumerate()
            .filter(|(_, meta)| meta.clip_index == clip_index)
            .min_by(|a, b| gap(a.1).total_cmp(&gap(b.1)))
            .map(|(frame, _)| frame)
    }

    #[test]
    fn the_closest_frame_is_the_one_a_scan_finds() {
        let clip = |clip_index: usize, times: &[f32]| -> Vec<MotionFrameMeta> {
            times
                .iter()
                .map(|&time| MotionFrameMeta { clip_index, time })
                .collect()
        };
        let sampled: Vec<f32> = (0..90).map(|f| f as f32 / 30.0).collect();
        let layouts = [
            // Clips in any order, repeated times and a single frame.
            [
                clip(4, &sampled),
                clip(1, &[0.0, 0.5, 0.5, 0.5, 1.0, 1.0]),
                clip(2, &[0.7]),
            ],
            // Times out of order, a clip in two parts, and a time that is not a number.
            [
                clip(1, &[0.4, 0.1, 0.9, 0.1]),
                clip(2, &[0.2, f32::NAN, 0.8]),
                clip(1, &[0.3, 0.6]),
            ],
        ];
        for metas in layouts.map(|parts| parts.concat()) {
            let clips = index_clips(&metas);
            for clip_index in 0..6 {
                let odd = [
                    f32::NAN,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    1e30,
                    -1e30,
                    0.75,
                ];
                let random = (0..2_000).map(|i| hash(i, clip_index as i32) * 4.0 - 0.5);
                let frames = metas.iter().map(|meta| meta.time);
                let midpoints = metas.windows(2).map(|m| (m[0].time + m[1].time) * 0.5);
                for time in odd.into_iter().chain(random).chain(frames).chain(midpoints) {
                    assert_eq!(
                        closest_frame(&metas, &clips, clip_index, time),
                        scan(&metas, clip_index, time),
                        "clip {clip_index} at {time}"
                    );
                }
            }
        }
        assert_eq!(closest_frame(&[], &index_clips(&[]), 0, 0.0), None);
    }
}
