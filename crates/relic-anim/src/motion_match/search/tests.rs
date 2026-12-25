//! The blocked search against a plain scan in frame order, bit for bit.

use glam::{Vec2, Vec3};
use relic_core::math::hash;

use super::*;
use crate::motion_match::MotionFrameMeta;

/// Reads every frame in order, as the search did before frames were grouped into blocks.
fn plain_scan(db: &MotionDatabase, query: &MotionQuery) -> Option<MotionMatchResult> {
    let q = db.normalize_feature(&query.feature);
    let metas = db.metas();
    let natural_next = query.current_frame.and_then(|cur| {
        let next = metas.get(cur + 1)?;
        (next.clip_index == metas.get(cur)?.clip_index).then_some(cur + 1)
    });
    let (mut best, mut best_biased, mut best_raw) = (0, f32::INFINITY, f32::INFINITY);
    if let Some(seed) = natural_next.or(query.current_frame)
        && let Some(feature) = db.features().feature(seed)
    {
        best = seed;
        best_raw = squared_distance_27(&q, &feature);
        best_biased = (best_raw - query.continuing_pose_bias).max(0.0);
    }
    for i in 0..db.frame_count() {
        let feature = db.features().feature(i)?;
        let continues = Some(i) == natural_next || Some(i) == query.current_frame;
        let cutoff = if continues {
            best_biased + query.continuing_pose_bias
        } else {
            best_biased
        };
        let mut cost = 0.0_f32;
        for d in 0..12 {
            let diff = q[d] - feature[d];
            cost += diff * diff;
        }
        if cost >= cutoff {
            continue;
        }
        for d in 12..MOTION_FEATURE_DIM {
            let diff = q[d] - feature[d];
            cost += diff * diff;
        }
        let biased = if continues {
            (cost - query.continuing_pose_bias).max(0.0)
        } else {
            cost
        };
        if biased < best_biased {
            (best, best_biased, best_raw) = (i, biased, cost);
        }
    }
    let meta = metas.get(best)?;
    Some(MotionMatchResult {
        frame_index: best,
        clip_index: meta.clip_index,
        time: meta.time,
        cost: best_raw,
        switched: query
            .current_frame
            .is_none_or(|cur| best != cur && Some(best) != natural_next && best.abs_diff(cur) > 1),
    })
}

/// The feature of a walk of clip `clip` at `time`, moved off it by `noise`.
fn walk(clip: i32, time: f32, noise: f32, salt: i32) -> MotionFeature {
    let speed = hash(clip, 1) * 5.0;
    let turn = hash(clip, 2) * 2.0 - 1.0;
    let phase = time * (4.0 + 6.0 * hash(clip, 3));
    let off = |k: i32| (hash(salt, 20 + k) - 0.5) * noise;
    let ahead = |k: i32| {
        let h = 0.2 * (k + 1) as f32;
        let yaw = turn * h;
        (
            Vec2::new(yaw.sin(), yaw.cos()) * speed * h + Vec2::new(off(k), off(k + 3)),
            Vec2::new(yaw.sin(), yaw.cos()),
        )
    };
    let foot = |side: f32, k: i32| {
        let swing = (phase + side).sin();
        (
            Vec3::new(
                side * 0.1,
                0.1 + 0.05 * swing.max(0.0),
                0.4 * swing + off(k),
            ),
            Vec3::new(
                off(k + 1),
                0.0,
                0.4 * (phase + side).cos() * speed + off(k + 2),
            ),
        )
    };
    let [(p0, f0), (p1, f1), (p2, f2)] = [ahead(0), ahead(1), ahead(2)];
    let ((lp, lv), (rp, rv)) = (foot(-1.0, 6), foot(1.0, 9));
    MotionFeature {
        trajectory_positions: [p0, p1, p2],
        trajectory_facings: [f0, f1, f2],
        left_foot_pos: lp,
        left_foot_vel: lv,
        right_foot_pos: rp,
        right_foot_vel: rv,
        hip_vel: Vec3::new(off(12), 0.1 * (2.0 * phase).sin(), speed),
    }
}

/// Clips of 90 frames, every tenth a copy of the one before it.
fn database(frames: usize) -> MotionDatabase {
    let mut builder = MotionDatabase::builder(0, 1, 2);
    for i in 0..frames {
        let clip = i / 90;
        let time = (i % 90) as f32 / 30.0;
        let source = if clip % 10 == 9 { clip - 1 } else { clip };
        let meta = MotionFrameMeta {
            clip_index: clip,
            time,
        };
        builder.add_raw_frame(meta, walk(source as i32, time, 0.0, 0));
    }
    builder.build()
}

#[test]
fn blocked_search_finds_exactly_what_a_plain_scan_finds() {
    let mut switched = 0;
    for frames in [1, 7, 8, 9, 65, 500, 1_803] {
        let db = database(frames);
        for i in 0..2_000_i32 {
            let near = (hash(i, 40) * frames as f32) as usize % frames;
            let clip = (near / 90) as i32;
            let time = (near % 90) as f32 / 30.0 + 0.02 * hash(i, 41);
            let noise = [0.0, 0.05, 1.0, 12.0][(i % 4) as usize];
            let mut query = MotionQuery::new(walk(clip, time, noise, i));
            query.continuing_pose_bias = [0.0, 0.15, 1.7, 1e-7][(i / 4 % 4) as usize];
            query.current_frame = match i % 5 {
                0 => None,
                1 => Some((hash(i, 42) * frames as f32) as usize),
                // Playing the very clip, also at its last frame and past the end.
                2 => Some(near.saturating_sub(1)),
                3 => Some(near),
                _ => Some(near + 1),
            };
            let expected = plain_scan(&db, &query).expect("frames");
            let found = search_best_frame(&db, &query).expect("frames");
            assert_eq!(found, expected, "{frames} frames, query {i}");
            assert_eq!(found.cost.to_bits(), expected.cost.to_bits());
            switched += usize::from(found.switched);
        }
    }
    assert!(switched > 1_000, "{switched}");
}

#[test]
fn features_that_are_not_numbers_are_handled_as_by_a_plain_scan() {
    let mut builder = MotionDatabase::builder(0, 1, 2);
    for i in 0..40 {
        let mut feature = walk(i / 20, i as f32 / 30.0, 0.0, 0);
        if i == 13 {
            feature.hip_vel.x = f32::NAN;
        }
        builder.add_raw_frame(
            MotionFrameMeta {
                clip_index: 0,
                time: i as f32,
            },
            feature,
        );
    }
    let db = builder.build();
    let mut lost = MotionQuery::new(walk(1, 0.2, 0.0, 0));
    lost.feature.left_foot_pos.y = f32::NAN;
    for query in [
        lost,
        lost.with_current_frame(5),
        MotionQuery::new(walk(1, 0.2, 0.0, 0)),
    ] {
        let (found, expected) = (search_best_frame(&db, &query), plain_scan(&db, &query));
        assert_eq!(format!("{found:?}"), format!("{expected:?}"));
    }
}

#[test]
fn bounding_boxes_spare_most_frames_of_a_large_database() {
    for frames in [900, 9_000, 36_000] {
        let db = database(frames);
        let mut read = 0;
        let mut frame = 0;
        for i in 0..300 {
            // A character that turns to another walk now and then.
            let wanted = walk(i / 40 * 7 % (frames / 90) as i32, i as f32 / 30.0, 0.1, i);
            let query = MotionQuery::new(wanted).with_current_frame(frame);
            let (found, blocks) = search_counted(&db, &query).expect("frames");
            frame = found.frame_index;
            read += blocks * LANES;
        }
        let share = read as f32 / (300 * frames) as f32;
        println!("{frames} frames: {:.1} % read per search", share * 100.0);
        assert!(share < 0.5, "{share}");
    }
}
