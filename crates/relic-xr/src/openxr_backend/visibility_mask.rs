//! `XR_KHR_visibility_mask` hidden-area mesh caching and refresh handling.

use crate::config::VisibilityMaskMesh;

/// Cached per-eye `HIDDEN_MESH` visibility masks queried via `XR_KHR_visibility_mask`.
#[derive(Clone, Debug, Default)]
pub(super) struct VisibilityMasks {
    eyes: [Option<VisibilityMaskMesh>; 2],
}

impl VisibilityMasks {
    /// Queries both stereo eyes' `HIDDEN_MESH` masks from the OpenXR runtime.
    pub(super) fn query_all(session: &openxr::Session<openxr::Vulkan>) -> Self {
        let left = query_eye(session, 0);
        let right = query_eye(session, 1);
        let left_tris = left.as_ref().map_or(0, |m| m.indices.len() / 3);
        let right_tris = right.as_ref().map_or(0, |m| m.indices.len() / 3);
        eprintln!(
            "relic-xr: XR_KHR_visibility_mask hidden_mesh L={left_tris} tris, R={right_tris} tris"
        );
        Self {
            eyes: [left, right],
        }
    }

    /// Refreshes one eye's cached mask in response to `Event::VisibilityMaskChangedKHR`.
    pub(super) fn refresh_eye(&mut self, session: &openxr::Session<openxr::Vulkan>, eye: u32) {
        if let Some(slot) = self.eyes.get_mut(eye as usize) {
            *slot = query_eye(session, eye);
        }
    }

    /// Returns the cached hidden-area triangle mesh for `eye` (`0` = left, `1` = right), if any.
    #[inline]
    pub(super) fn get(&self, eye: usize) -> Option<&VisibilityMaskMesh> {
        self.eyes.get(eye)?.as_ref()
    }
}

fn query_eye(session: &openxr::Session<openxr::Vulkan>, eye: u32) -> Option<VisibilityMaskMesh> {
    let raw = session
        .get_visibility_mask_khr(
            openxr::ViewConfigurationType::PRIMARY_STEREO,
            eye,
            openxr::VisibilityMaskTypeKHR::HIDDEN_TRIANGLE_MESH,
        )
        .ok()?;
    let mesh = VisibilityMaskMesh {
        vertices: raw.vertices.into_iter().map(|v| [v.x, v.y]).collect(),
        indices: raw.indices,
    };
    mesh.is_non_empty().then_some(mesh)
}
