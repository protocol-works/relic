//! Texel-sized receiver bias and snapping grid of the cascades of a sun.

use glam::{Mat4, Vec4Swizzles};

use super::ShadowAtlas;

/// Steps across a cascade that its origin is snapped to. They are whole texels on every tile
/// whose side is a multiple of this.
pub(super) const DEFAULT_GRID: f32 = 1024.0;

/// Receiver bias in shadow texels at [`relic_core::DirectionalLight`]'s default `shadow_bias`.
/// The shader raises it by up to 2.5 times at grazing light, and its normal offset and the
/// casters' own slope bias add to it.
const BIAS_TEXELS: f32 = 1.5;

/// The `shadow_bias` that [`BIAS_TEXELS`] stands for; others scale the bias in proportion.
const DEFAULT_LIGHT_BIAS: f32 = 0.0015;

impl ShadowAtlas {
    /// Steps across a cascade to snap its origin to, so that it moves by whole texels when
    /// `active_count` slots share the atlas.
    pub(crate) fn cascade_grid(&self, active_count: usize) -> f32 {
        let texels = self.tile_texels(active_count);
        if texels % DEFAULT_GRID == 0.0 {
            DEFAULT_GRID
        } else {
            texels
        }
    }

    /// Receiver bias in clip depth for the orthographic cascade `view_proj` of a sun with
    /// `shadow_bias`: about the size of a shadow texel rather than a share of the depth range,
    /// which spans at least 80 units however small the cascade is. Never more than `shadow_bias`.
    ///
    /// `pcss_uv_radius` is the blocker search radius as a share of the tile. A wide search sees
    /// the receiver itself further up the slope, so the bias covers it too.
    pub(crate) fn cascade_bias(
        &self,
        active_count: usize,
        view_proj: Mat4,
        shadow_bias: f32,
        pcss_uv_radius: f32,
    ) -> f32 {
        // Rows of an orthographic projection: clip units per world unit across and along the ray.
        let across = view_proj.row(0).xyz().length();
        let along = view_proj.row(2).xyz().length();
        let tile_width = 2.0 / across;
        let footprint =
            tile_width * (BIAS_TEXELS / self.tile_texels(active_count) + pcss_uv_radius.max(0.0));
        let bias = footprint * along * (shadow_bias / DEFAULT_LIGHT_BIAS);
        // `min` also drops a NaN from a degenerate matrix.
        bias.min(shadow_bias)
    }

    /// Side of a tile in texels. Three tiles to a side leave a fraction, as in the viewport.
    fn tile_texels(&self, active_count: usize) -> f32 {
        self.tile(0, active_count).uv_scale * self.size() as f32
    }
}

#[cfg(test)]
mod tests {
    use glam::{Vec3, Vec4Swizzles};
    use relic_core::{Camera, PerspectiveCamera};

    use super::*;
    use crate::GpuContext;
    use crate::shadow::{csm_directional_matrices, csm_directional_matrices_on_grid};

    const SUN: Vec3 = Vec3::new(-0.4, 0.85, 0.35);

    fn camera(eye: Vec3) -> Camera {
        PerspectiveCamera::new(0.8, 16.0 / 9.0, 0.1, 200.0)
            .look_at(eye, eye + Vec3::new(0.0, -0.3, -1.0))
            .into_camera()
    }

    fn atlas(size: u32) -> Option<ShadowAtlas> {
        let gpu = GpuContext::headless().ok()?;
        Some(ShadowAtlas::with_size(&gpu.device, size))
    }

    /// Before: cascades moved in steps of 1/1024 of their width, which is 1.33 texels on a
    /// third of the atlas, so shadow edges crawled while the camera moved.
    #[test]
    fn panning_moves_cascades_by_whole_texels_at_every_tile_size() {
        for size in [4096, 2048] {
            let Some(atlas) = atlas(size) else { return };
            for active in [1, 3, 5, 9, 16] {
                let texels = atlas.tile_texels(active);
                let grid = atlas.cascade_grid(active);
                let place = |eye| -> Vec<Vec3> {
                    csm_directional_matrices_on_grid(SUN, &camera(eye), 3, 45.0, 0.65, grid)
                        .0
                        .iter()
                        .map(|vp| (*vp * Vec3::ZERO.extend(1.0)).xyz() * 0.5 * texels)
                        .collect()
                };
                let start = place(Vec3::new(0.0, 2.0, 0.0));
                for step in 1..12 {
                    let moved = place(Vec3::new(0.0113 * step as f32, 2.0, 0.0071 * step as f32));
                    for (a, b) in start.iter().zip(&moved) {
                        for d in [b.x - a.x, b.y - a.y] {
                            let off = (d - d.round()).abs();
                            assert!(off < 0.02, "{active} slots of {size}: moved {d} texels");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn tiles_that_fit_the_default_grid_keep_it() {
        let Some(atlas) = atlas(4096) else { return };
        for active in [1, 2, 4, 10, 16] {
            assert_eq!(atlas.cascade_grid(active), DEFAULT_GRID);
        }
        assert!((atlas.cascade_grid(5) - 4096.0 / 3.0).abs() < 0.01);
    }

    #[test]
    fn cascade_bias_is_texel_sized_and_never_above_the_light_bias() {
        let Some(atlas) = atlas(4096) else { return };
        let eye = camera(Vec3::new(0.0, 2.0, 0.0));
        let (cascades, _) = csm_directional_matrices(SUN, &eye, 3, 45.0, 0.65);
        for vp in cascades {
            let bias = atlas.cascade_bias(3, vp, DEFAULT_LIGHT_BIAS, 0.0);
            let units = bias / vp.row(2).xyz().length();
            let texel = 2.0 / vp.row(0).xyz().length() / 2048.0;
            assert!((units / texel - BIAS_TEXELS).abs() < 0.01, "{units} units");

            let double = atlas.cascade_bias(3, vp, 2.0 * DEFAULT_LIGHT_BIAS, 0.0);
            assert!(
                (double - 2.0 * bias).abs() < 1e-6,
                "the light's setting scales it"
            );
            assert_eq!(atlas.cascade_bias(3, vp, 0.0, 0.0), 0.0);
            let soft = atlas.cascade_bias(3, vp, DEFAULT_LIGHT_BIAS, 0.08);
            assert!(soft > bias && soft <= DEFAULT_LIGHT_BIAS, "{soft}");
        }
        let degenerate = atlas.cascade_bias(3, Mat4::ZERO, DEFAULT_LIGHT_BIAS, 0.0);
        assert_eq!(degenerate, DEFAULT_LIGHT_BIAS);
    }
}
