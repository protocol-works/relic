//! Conservative dual-eye (`VK_KHR_multiview`) stereo light-cluster sphere extraction and CPU
//! fallback rasterization for [`super::LightClusterGrid::bin_stereo`].

use relic_core::Camera;

use crate::mesh::{GpuLight, MAX_LIGHTS};

use super::{
    CPU_TEX_WIDTH, DepthSlices, Lens, LightClusterGrid, LightMask, MASK_WORDS, SLICES, TILE_PAD,
    TILES_X, TILES_Y, ViewSphere, mask_of_first, range_sphere, set_z_bin_bit, tile_span,
};

#[derive(Clone, Copy, Debug)]
pub(super) struct StereoSphereItem {
    pub sl: ViewSphere,
    pub sr: ViewSphere,
    pub base_shift: f32,
    pub cant_pad: f32,
    pub lo_l: f32,
    pub hi_l: f32,
}

pub(super) struct ExtractedStereoSpheres {
    pub everywhere: LightMask,
    pub slices: DepthSlices,
    pub spheres: Vec<StereoSphereItem>,
}

pub(super) fn collect_stereo_spheres(
    left_lens: &Lens,
    right_lens: &Lens,
    lights: &[GpuLight],
) -> ExtractedStereoSpheres {
    let cant_sin = (right_lens.forward - left_lens.forward).length();
    let mut everywhere = [0; MASK_WORDS];
    let (mut nearest, mut farthest) = (f32::INFINITY, f32::NEG_INFINITY);
    let mut spheres = Vec::with_capacity(lights.len());

    for (light, gpu_light) in lights.iter().enumerate() {
        let Some((pos, radius)) = range_sphere(gpu_light) else {
            everywhere[light / 32] |= 1 << (light % 32);
            continue;
        };
        let vl = left_lens.view.transform_point3(pos);
        let dl = (pos - left_lens.eye).dot(left_lens.forward);
        let vr = right_lens.view.transform_point3(pos);
        let dr = (pos - right_lens.eye).dot(right_lens.forward);
        if !(vl.is_finite() && dl.is_finite() && vr.is_finite() && dr.is_finite()) {
            everywhere[light / 32] |= 1 << (light % 32);
            continue;
        }
        let in_left = dl + radius >= left_lens.near && dl - radius <= left_lens.far;
        let in_right = dr + radius >= right_lens.near && dr - radius <= right_lens.far;
        if !in_left && !in_right {
            continue;
        }
        let base_shift = dr - dl;
        let cant_pad = radius * cant_sin;
        let lo_l = if in_left && in_right {
            (dl - radius).max(left_lens.near.min(right_lens.near - base_shift - cant_pad))
        } else if in_left {
            (dl - radius).max(left_lens.near)
        } else {
            (dl - radius).max(right_lens.near - base_shift - cant_pad)
        };
        let hi_l = if in_left && in_right {
            (dl + radius).min(left_lens.far.max(right_lens.far - base_shift + cant_pad))
        } else if in_left {
            (dl + radius).min(left_lens.far)
        } else {
            (dl + radius).min(right_lens.far - base_shift + cant_pad)
        };
        if lo_l > hi_l {
            continue;
        }
        nearest = nearest.min(lo_l);
        farthest = farthest.max(hi_l);
        spheres.push(StereoSphereItem {
            sl: ViewSphere {
                light,
                x: vl.x,
                y: vl.y,
                depth: dl,
                radius,
            },
            sr: ViewSphere {
                light,
                x: vr.x,
                y: vr.y,
                depth: dr,
                radius,
            },
            base_shift,
            cant_pad,
            lo_l,
            hi_l,
        });
    }

    let slices = if spheres.is_empty() {
        DepthSlices::default()
    } else {
        let min_fit_near = left_lens.near.min(1.0e-3);
        let fit_near = nearest.max(min_fit_near);
        DepthSlices::fit(fit_near, farthest.max(fit_near), left_lens.perspective)
    };
    ExtractedStereoSpheres {
        everywhere,
        slices,
        spheres,
    }
}

impl LightClusterGrid {
    /// Rebuilds every cluster and Z-bin mask conservatively across BOTH `left` and `right` stereo
    /// eye cameras for single-pass `VK_KHR_multiview` forward shading, where both eye layers share
    /// one cluster texture and address depth along `left`'s view axis
    /// (`dot(world_pos - left.eye, left.forward)`).
    pub(crate) fn bin_stereo(
        &mut self,
        left: &Camera,
        right: &Camera,
        lights: &[GpuLight],
    ) -> DepthSlices {
        let lights = &lights[..lights.len().min(MAX_LIGHTS)];
        let (Some(left_lens), Some(right_lens)) =
            (Lens::from_camera(left), Lens::from_camera(right))
        else {
            self.texels.fill(mask_of_first(lights.len()));
            return DepthSlices::default();
        };

        let extracted = collect_stereo_spheres(&left_lens, &right_lens, lights);
        self.texels.fill(extracted.everywhere);
        if extracted.spheres.is_empty() {
            return DepthSlices::default();
        }
        let inv_ty = 1.0 / TILES_Y as f32;
        let fill_tile_ky = |lens: &Lens, out: &mut [[f32; 2]; TILES_Y]| {
            let inv_sy = 1.0 / lens.scale_y;
            for (ty, slot) in out.iter_mut().enumerate() {
                let v0 = (ty as f32 - TILE_PAD) * inv_ty;
                let v1 = (ty as f32 + 1.0 + TILE_PAD) * inv_ty;
                *slot = [
                    (1.0 - 2.0 * v1 - lens.offset_y) * inv_sy,
                    (1.0 - 2.0 * v0 - lens.offset_y) * inv_sy,
                ];
            }
        };
        fill_tile_ky(&left_lens, &mut self.tile_ky);
        fill_tile_ky(&right_lens, &mut self.tile_ky_right);

        let slices = extracted.slices;
        let (slab_near, slab_far) = slices.slab_tables(f32::NEG_INFINITY, f32::INFINITY);
        let tile_ky_left = self.tile_ky;
        let tile_ky_right = self.tile_ky_right;
        for item in extracted.spheres {
            self.bin_stereo_sphere(
                (&left_lens, &tile_ky_left, item.sl),
                (&right_lens, &tile_ky_right, item.sr),
                slices,
                &slab_near,
                &slab_far,
                (item.base_shift, item.cant_pad, item.lo_l, item.hi_l),
            );
        }
        slices
    }

    fn bin_stereo_sphere(
        &mut self,
        (left_lens, tile_ky_left, sl): (&Lens, &[[f32; 2]; TILES_Y], ViewSphere),
        (right_lens, tile_ky_right, sr): (&Lens, &[[f32; 2]; TILES_Y], ViewSphere),
        slices: DepthSlices,
        slab_near_tbl: &[f32; SLICES],
        slab_far_tbl: &[f32; SLICES],
        (base_shift, cant_pad, lo_l, hi_l): (f32, f32, f32, f32),
    ) {
        let (word, bit) = (sl.light / 32, 1_u32 << (sl.light % 32));
        let (first_z, last_z, first_slice, last_slice) = slices.span_bins(lo_l, hi_l, true);
        for z_bin in first_z..=last_z {
            set_z_bin_bit(&mut self.texels, z_bin, word, bit);
        }

        let r2 = sl.radius * sl.radius;
        for slice in first_slice..=last_slice {
            let za_raw = slab_near_tbl[slice].max(lo_l);
            let zb_raw = slab_far_tbl[slice].min(hi_l);
            if za_raw.is_nan() || zb_raw.is_nan() || za_raw > zb_raw {
                continue;
            }
            let za_l = za_raw.max(left_lens.near);
            let zb_l = zb_raw.min(left_lens.far);
            if za_l <= zb_l {
                let off_l = (za_l - sl.depth).max(sl.depth - zb_l).max(0.0);
                let cross2_l = r2 - off_l * off_l;
                if cross2_l > 0.0 {
                    Self::raster_eye_slab(
                        &mut self.texels,
                        left_lens,
                        tile_ky_left,
                        sl,
                        (za_l, zb_l, cross2_l),
                        (slice, word, bit),
                    );
                }
            }
            let za_r = (za_raw + base_shift - cant_pad)
                .max(sr.depth - sr.radius)
                .max(right_lens.near);
            let zb_r = (zb_raw + base_shift + cant_pad)
                .min(sr.depth + sr.radius)
                .min(right_lens.far);
            if za_r <= zb_r {
                let off_r = (za_r - sr.depth).max(sr.depth - zb_r).max(0.0);
                let cross2_r = r2 - off_r * off_r;
                if cross2_r > 0.0 {
                    Self::raster_eye_slab(
                        &mut self.texels,
                        right_lens,
                        tile_ky_right,
                        sr,
                        (za_r, zb_r, cross2_r),
                        (slice, word, bit),
                    );
                }
            }
        }
    }

    fn raster_eye_slab(
        texels: &mut [LightMask],
        lens: &Lens,
        tile_ky: &[[f32; 2]; TILES_Y],
        s: ViewSphere,
        (za, zb, cross2): (f32, f32, f32),
        (slice, word, bit): (usize, usize, u32),
    ) {
        let cross = cross2.sqrt();
        let (x0, x1) = lens.ndc_span(s.x, cross, lens.scale_x, lens.offset_x, za, zb);
        let (y0, y1) = lens.ndc_span(s.y, cross, lens.scale_y, lens.offset_y, za, zb);
        let Some((tx0, tx1)) = tile_span(x0 * 0.5 + 0.5, x1 * 0.5 + 0.5, TILES_X) else {
            return;
        };
        let Some((ty0, ty1)) = tile_span(0.5 - y1 * 0.5, 0.5 - y0 * 0.5, TILES_Y) else {
            return;
        };
        let slice_col_base = (slice & 7) * TILES_X;
        let slice_row_base = (slice >> 3) * TILES_Y;
        for (ty, &[ky0, ky1]) in tile_ky.iter().enumerate().take(ty1 + 1).skip(ty0) {
            let (vy_min, vy_max) = if lens.perspective {
                ((ky0 * za).min(ky0 * zb), (ky1 * za).max(ky1 * zb))
            } else {
                (ky0, ky1)
            };
            let dy = (vy_min - s.y).max(s.y - vy_max).max(0.0);
            let dy2 = dy * dy;
            if dy2 > cross2 {
                continue;
            }
            let rem_x = (cross2 - dy2).sqrt();
            let (rx0, rx1) = lens.ndc_span(s.x, rem_x, lens.scale_x, lens.offset_x, za, zb);
            let Some((rtx0, rtx1)) = tile_span(rx0 * 0.5 + 0.5, rx1 * 0.5 + 0.5, TILES_X) else {
                continue;
            };
            let rtx0 = rtx0.max(tx0);
            let rtx1 = rtx1.min(tx1);
            if rtx0 > rtx1 {
                continue;
            }
            let row = (slice_row_base + ty) * CPU_TEX_WIDTH + slice_col_base;
            for cell in &mut texels[row + rtx0..=row + rtx1] {
                cell[word] |= bit;
            }
        }
    }
}
