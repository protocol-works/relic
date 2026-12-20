//! Eye poses that are safe to draw with and to hand back to the runtime.

use openxr::{Posef, ViewStateFlags};

/// The poses to draw this frame's eyes from, given what the runtime says it knows of them.
///
/// While tracking is lost (a covered camera, a dark room, a headset just woken) the runtime leaves
/// the parts it does not know undefined, and refuses a frame that carries them. Those parts are
/// held at their values in `last`, the poses of the frame before, or at the origin of the
/// reference space when there were none.
pub(super) fn usable(
    known: ViewStateFlags,
    located: [Posef; 2],
    last: Option<[Posef; 2]>,
) -> [Posef; 2] {
    let held = last.unwrap_or([Posef::IDENTITY; 2]);
    let mut poses = located;
    for (pose, held) in poses.iter_mut().zip(held) {
        if !known.contains(ViewStateFlags::ORIENTATION_VALID) {
            pose.orientation = held.orientation;
        }
        if !known.contains(ViewStateFlags::POSITION_VALID) {
            pose.position = held.position;
        }
    }
    poses
}

#[cfg(test)]
mod tests {
    use super::*;
    use openxr::{Quaternionf, Vector3f};

    fn pose(x: f32, w: f32) -> Posef {
        Posef {
            orientation: Quaternionf {
                x: 0.0,
                y: 0.0,
                z: 0.0,
                w,
            },
            position: Vector3f { x, y: 0.0, z: 0.0 },
        }
    }

    #[test]
    fn tracked_poses_are_passed_on_and_lost_parts_are_held() {
        let last = [pose(1.0, 1.0), pose(2.0, 1.0)];
        // A runtime that has lost the head may leave zeros, which are no rotation at all.
        let located = [pose(8.0, 0.0), pose(9.0, 0.0)];
        let all = ViewStateFlags::ORIENTATION_VALID | ViewStateFlags::POSITION_VALID;

        assert_eq!(usable(all, located, Some(last)), located);
        assert_eq!(usable(ViewStateFlags::EMPTY, located, Some(last)), last);
        assert_eq!(
            usable(ViewStateFlags::POSITION_VALID, located, Some(last)),
            [pose(8.0, 1.0), pose(9.0, 1.0)]
        );
        assert_eq!(
            usable(ViewStateFlags::EMPTY, located, None),
            [Posef::IDENTITY; 2]
        );
    }
}
