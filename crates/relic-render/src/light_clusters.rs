//! Clustered forward light culling.
//!
//! [`LightClusterGrid`] bins the range sphere of every bounded point and spot light into a grid of
//! screen tiles and view-depth slices on the CPU, storing one bit mask of reaching lights per
//! cluster. [`LightClusters`] uploads the masks as an `Rgba32Uint` texture that the forward
//! fragment shaders read with `textureLoad`, so a fragment only visits the lights of its cluster.
//!
//! The masks are conservative: directional, hemisphere and unbounded lights are set in every
//! cluster, and the shader's exact range test still decides each light's contribution, so culled
//! and unculled frames shade identically.

use glam::{Mat4, Vec3};
use relic_core::{Camera, Projection};

use crate::mesh::{GpuLight, MAX_LIGHTS};

mod wgsl;

#[cfg(test)]
pub(crate) use wgsl::wgsl_enable_directives_for_target;
pub(crate) use wgsl::{
    LIGHT_CLUSTER_WGSL, MeshShaderCaps, coated_light_point_tail_loop_wgsl,
    lean_light_point_tail_loop_wgsl_with, light_cluster_uniform_init_wgsl,
    light_point_tail_loop_wgsl_with, light_prefix_loop_wgsl_with, wgsl_enable_directives,
};
#[cfg(feature = "skinned")]
pub(crate) use wgsl::{light_point_tail_loop_wgsl, light_prefix_loop_wgsl};

/// Screen tiles per row of the cluster grid (`16:9` aspect, within `2048` 2D texture limits).
pub(crate) const TILES_X: usize = 48;
/// Screen tiles per column of the cluster grid (`16:9` aspect, `27 * 64 + 11 = 1739 <= 2048`).
pub(crate) const TILES_Y: usize = 27;
/// View-depth slices of the 3D cluster grid (`64` logarithmic/linear 3D slabs).
pub(crate) const SLICES: usize = 64;
/// Fine 1D Z-bins per 3D depth slice (`256` total Z-bins intersected with the 3D tile-slice mask).
pub(crate) const Z_BINS_PER_SLICE: usize = 8;
/// Total 1D view-depth Z-bins stored after the 3D cluster rows in the `Rgba32Uint` mask texture.
pub(crate) const Z_BINS: usize = SLICES * Z_BINS_PER_SLICE;

const CLUSTER_COUNT: usize = TILES_X * TILES_Y * SLICES;
const Z_BIN_ROWS: usize = Z_BINS.div_ceil(TILES_X);
const TOTAL_TEXELS: usize = CLUSTER_COUNT + Z_BIN_ROWS * TILES_X;

const MASK_WORDS: usize = 4;
const _: () = assert!(MAX_LIGHTS == MASK_WORDS * 32);
const _: () = assert!(TILES_X <= 2048 && (TILES_Y * SLICES + Z_BIN_ROWS) <= 2048);

/// One bit per light slot of [`crate::SceneLighting::lights`].
pub(crate) type LightMask = [u32; MASK_WORDS];

/// Relative and absolute slack added to a light's range before binning.
const RANGE_PAD: f32 = 1.0e-3;
/// Slack, in tiles, added to both sides of a light's tile span.
const TILE_PAD: f32 = 1.0e-2;
/// Slack, in slices, added to both sides of a depth slice.
const SLICE_PAD: f32 = 1.0e-2;
/// Slack, in fine Z-bins, added to both sides of a light's 1D Z-bin span (`> 8 * SLICE_PAD`).
const Z_BIN_PAD: f32 = (Z_BINS_PER_SLICE as f32) * SLICE_PAD + 0.02;
/// Rounding steps by which the shader's depth key may differ from the one computed here.
const KEY_ERROR_STEPS: f32 = 8.0;
/// `@group(0)` binding of the cluster-mask texture in the lit forward shaders.
pub(crate) const LIGHT_CLUSTER_BINDING: u32 = 8;
/// Minimum number of bounded point/spot lights required before CPU cluster binning, `70 KB`
/// `Rgba32Uint` mask upload, and per-fragment `2× textureLoad + log2` lookup pay off over
/// evaluating the lights directly in ALU.
pub(crate) const MIN_CLUSTERED_LIGHTS: usize = 5;

/// Maps view depth to a slice: `floor(key(depth) * scale + bias)`, where `key` is `log2` for
/// perspective cameras and the identity for orthographic ones.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct DepthSlices {
    scale: f32,
    bias: f32,
    log: bool,
}

impl DepthSlices {
    fn fit(near: f32, far: f32, log: bool) -> Self {
        let key = |d: f32| if log { d.log2() } else { d };
        let span = key(far) - key(near);
        if !span.is_finite() || span <= 1.0e-6 {
            return Self {
                scale: 0.0,
                bias: 0.0,
                log,
            };
        }
        // Slices thinner than the key's rounding error would let the shader land in a slice the
        // binning did not pad for, so a thin, distant depth range uses fewer of them.
        let key_error =
            KEY_ERROR_STEPS * f32::EPSILON * (key(near).abs().max(key(far).abs()) + 2.0);
        let scale = (SLICES as f32 / span).min(SLICE_PAD / key_error);
        Self {
            scale,
            bias: -key(near) * scale,
            log,
        }
    }

    fn position(self, depth: f32) -> f32 {
        let key = if self.log {
            depth.max(1.0e-6).log2()
        } else {
            depth
        };
        key * self.scale + self.bias
    }

    fn depth_at(self, position: f32) -> f32 {
        let key = (position - self.bias) / self.scale;
        if self.log { key.exp2() } else { key }
    }

    /// Uniform encoding: `x` scale, `y` bias, `z` last slice index, `w` `1.0` for `log2` depth.
    pub(crate) fn uniform(self) -> [f32; 4] {
        [
            self.scale,
            self.bias,
            (SLICES - 1) as f32,
            if self.log { 1.0 } else { 0.0 },
        ]
    }
}

/// View-space projection terms shared by every light of one binning pass.
#[derive(Clone, Copy, Debug)]
struct Lens {
    view: Mat4,
    eye: Vec3,
    forward: Vec3,
    scale_x: f32,
    scale_y: f32,
    offset_x: f32,
    offset_y: f32,
    near: f32,
    far: f32,
    perspective: bool,
}

impl Lens {
    fn from_camera(camera: &Camera) -> Option<Self> {
        let (scale_x, scale_y, offset_x, offset_y, near, far, perspective) = match camera.projection
        {
            Projection::Perspective {
                fov_y_rad,
                aspect,
                near,
                far,
            } => {
                let scale_y = 1.0 / (fov_y_rad * 0.5).tan();
                (scale_y / aspect, scale_y, 0.0, 0.0, near, far, true)
            }
            Projection::AsymmetricPerspective { fov, near, far } => {
                let (tan_l, tan_r, tan_u, tan_d) = fov.tan_bounds();
                let tan_w = (tan_r - tan_l).max(1.0e-6);
                let tan_h = (tan_u - tan_d).max(1.0e-6);
                (
                    2.0 / tan_w,
                    2.0 / tan_h,
                    -(tan_r + tan_l) / tan_w,
                    -(tan_u + tan_d) / tan_h,
                    near,
                    far,
                    true,
                )
            }
            Projection::Orthographic {
                half_height,
                aspect,
                near,
                far,
            } => (
                1.0 / (half_height * aspect),
                1.0 / half_height,
                0.0,
                0.0,
                near,
                far,
                false,
            ),
        };
        let view = camera.view_matrix();
        let valid = view.is_finite()
            && scale_x.is_finite()
            && scale_y.is_finite()
            && offset_x.is_finite()
            && offset_y.is_finite()
            && scale_x > 0.0
            && scale_y > 0.0
            && near.is_finite()
            && far.is_finite()
            && far > near
            && (!perspective || near > 0.0);
        valid.then(|| Self {
            view,
            eye: camera.eye,
            forward: camera.forward(),
            scale_x,
            scale_y,
            offset_x,
            offset_y,
            near,
            far,
            perspective,
        })
    }

    /// NDC interval covered by view-space `center ± radius` between depths `za <= zb`.
    fn ndc_span(
        &self,
        center: f32,
        radius: f32,
        scale: f32,
        offset: f32,
        za: f32,
        zb: f32,
    ) -> (f32, f32) {
        let (lo, hi) = (center - radius, center + radius);
        if self.perspective {
            let lo = if lo < 0.0 { lo / za } else { lo / zb };
            let hi = if hi > 0.0 { hi / za } else { hi / zb };
            (lo * scale + offset, hi * scale + offset)
        } else {
            (lo * scale + offset, hi * scale + offset)
        }
    }
}

/// A bounded light's range sphere in view space.
#[derive(Clone, Copy, Debug)]
struct ViewSphere {
    light: usize,
    x: f32,
    y: f32,
    depth: f32,
    radius: f32,
}

/// Inclusive tile span covered by the unit-interval range `lo..=hi` on an axis of `tiles` tiles.
fn tile_span(lo: f32, hi: f32, tiles: usize) -> Option<(usize, usize)> {
    let lo = (lo * tiles as f32 - TILE_PAD).floor();
    let hi = (hi * tiles as f32 + TILE_PAD).floor();
    if lo.is_nan() || hi.is_nan() || lo > hi || hi < 0.0 || lo >= tiles as f32 {
        return None;
    }
    Some((lo.max(0.0) as usize, (hi as usize).min(tiles - 1)))
}

fn mask_of_first(count: usize) -> LightMask {
    let mut mask = [0; MASK_WORDS];
    for light in 0..count.min(MAX_LIGHTS) {
        mask[light / 32] |= 1 << (light % 32);
    }
    mask
}

/// World center and padded bounding-sphere radius of a light the grid can cull (fitting the exact
/// minimum bounding sphere of a spot light's cone when `outer_angle < 90°`), or `None` for lights
/// that reach every fragment (directional, hemisphere, rect area, unbounded or non-finite).
fn range_sphere(light: &GpuLight) -> Option<(Vec3, f32)> {
    let kind = light.pos_kind[3];
    let range = light.dir_range[3];
    let pos = Vec3::new(light.pos_kind[0], light.pos_kind[1], light.pos_kind[2]);
    if !(0.5..2.5).contains(&kind) || range <= 0.0 || !range.is_finite() || !pos.is_finite() {
        return None;
    }
    let padded_range = range * (1.0 + RANGE_PAD) + RANGE_PAD;
    if (1.5..2.5).contains(&kind) {
        let raw_dir = Vec3::new(light.dir_range[0], light.dir_range[1], light.dir_range[2]);
        let dir_len = raw_dir.length();
        let cos_outer = (light.spot_shadow[1] - RANGE_PAD).clamp(-1.0, 1.0);
        if dir_len > 1.0e-5 && dir_len.is_finite() && cos_outer > 1.0e-3 {
            let shine_dir = -raw_dir / dir_len;
            let (offset, radius) = if cos_outer > std::f32::consts::FRAC_1_SQRT_2 {
                let r = padded_range / (2.0 * cos_outer);
                (r, r)
            } else {
                let sin_outer = (1.0 - cos_outer * cos_outer).max(0.0).sqrt();
                (padded_range * cos_outer, padded_range * sin_outer)
            };
            return Some((pos + shine_dir * offset, radius + RANGE_PAD));
        }
    }
    Some((pos, padded_range))
}

/// Number of lights in `lights` that [`LightClusterGrid`] can cull.
pub(crate) fn cullable_count(lights: &[GpuLight]) -> usize {
    let lights = &lights[..lights.len().min(MAX_LIGHTS)];
    lights.iter().filter(|l| range_sphere(l).is_some()).count()
}

/// CPU cluster grid of 3D tile-slice light masks plus fine 1D Z-bin masks, reused across frames.
#[derive(Debug)]
pub(crate) struct LightClusterGrid {
    texels: Vec<LightMask>,
    spheres: Vec<ViewSphere>,
    tile_ky: [[f32; 2]; TILES_Y],
    tile_ky_right: [[f32; 2]; TILES_Y],
}

impl Default for LightClusterGrid {
    fn default() -> Self {
        Self {
            texels: vec![[0; MASK_WORDS]; TOTAL_TEXELS],
            spheres: Vec::with_capacity(MAX_LIGHTS),
            tile_ky: [[0.0; 2]; TILES_Y],
            tile_ky_right: [[0.0; 2]; TILES_Y],
        }
    }
}

impl LightClusterGrid {
    /// 3D tile-slice masks in texel order: `x` = tile column, `y` = `slice * TILES_Y + tile row`.
    #[cfg(test)]
    pub(crate) fn masks(&self) -> &[LightMask] {
        &self.texels[..CLUSTER_COUNT]
    }

    /// Fine 1D Z-bin masks (`0..Z_BINS`) intersected with [`Self::masks`] in the shader.
    #[cfg(test)]
    pub(crate) fn z_bins(&self) -> &[LightMask] {
        &self.texels[CLUSTER_COUNT..CLUSTER_COUNT + Z_BINS]
    }

    /// Full GPU texture payload (`CLUSTER_COUNT` 3D cluster texels followed by `Z_BIN_ROWS` rows
    /// holding the `Z_BINS` 1D depth masks).
    pub(crate) fn texels(&self) -> &[LightMask] {
        &self.texels
    }

    /// Rebuilds every cluster and Z-bin mask for `lights` (slots beyond [`MAX_LIGHTS`] are
    /// ignored) seen from `camera`, returning the depth slicing the shader must use to address
    /// the masks.
    pub(crate) fn bin(&mut self, camera: &Camera, lights: &[GpuLight]) -> DepthSlices {
        let lights = &lights[..lights.len().min(MAX_LIGHTS)];
        let Some(lens) = Lens::from_camera(camera) else {
            self.texels.fill(mask_of_first(lights.len()));
            return DepthSlices::default();
        };

        let mut everywhere = [0; MASK_WORDS];
        let (mut nearest, mut farthest) = (f32::INFINITY, f32::NEG_INFINITY);
        self.spheres.clear();
        for (light, gpu_light) in lights.iter().enumerate() {
            let view_sphere = range_sphere(gpu_light).and_then(|(pos, radius)| {
                let v = lens.view.transform_point3(pos);
                let depth = (pos - lens.eye).dot(lens.forward);
                (v.is_finite() && depth.is_finite()).then_some(ViewSphere {
                    light,
                    x: v.x,
                    y: v.y,
                    depth,
                    radius,
                })
            });
            match view_sphere {
                None => everywhere[light / 32] |= 1 << (light % 32),
                Some(s) if s.depth + s.radius < lens.near || s.depth - s.radius > lens.far => {}
                Some(s) => {
                    nearest = nearest.min(s.depth - s.radius);
                    farthest = farthest.max(s.depth + s.radius);
                    self.spheres.push(s);
                }
            }
        }

        self.texels.fill(everywhere);
        if self.spheres.is_empty() {
            return DepthSlices::default();
        }
        let inv_ty = 1.0 / TILES_Y as f32;
        let inv_sy = 1.0 / lens.scale_y;
        for (ty, slot) in self.tile_ky.iter_mut().enumerate() {
            let v0 = (ty as f32 - TILE_PAD) * inv_ty;
            let v1 = (ty as f32 + 1.0 + TILE_PAD) * inv_ty;
            *slot = [
                (1.0 - 2.0 * v1 - lens.offset_y) * inv_sy,
                (1.0 - 2.0 * v0 - lens.offset_y) * inv_sy,
            ];
        }
        let slices = DepthSlices::fit(
            nearest.max(lens.near),
            farthest.min(lens.far),
            lens.perspective,
        );
        let mut slab_near = [lens.near; SLICES];
        let mut slab_far = [lens.far; SLICES];
        if slices.scale > 0.0 {
            for slice in 0..SLICES {
                if slice > 0 {
                    slab_near[slice] = slices.depth_at(slice as f32 - SLICE_PAD);
                }
                if slice + 1 < SLICES {
                    slab_far[slice] = slices.depth_at((slice + 1) as f32 + SLICE_PAD);
                }
            }
        }
        for i in 0..self.spheres.len() {
            let sphere = self.spheres[i];
            self.bin_sphere(&lens, slices, &slab_near, &slab_far, sphere);
        }
        slices
    }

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

        let cant_sin = (right_lens.forward - left_lens.forward).length();
        let mut everywhere = [0; MASK_WORDS];
        let (mut nearest, mut farthest) = (f32::INFINITY, f32::NEG_INFINITY);
        let mut stereo_spheres: Vec<(ViewSphere, ViewSphere, f32, f32, f32, f32)> =
            Vec::with_capacity(lights.len());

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
            stereo_spheres.push((
                ViewSphere {
                    light,
                    x: vl.x,
                    y: vl.y,
                    depth: dl,
                    radius,
                },
                ViewSphere {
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
            ));
        }

        self.texels.fill(everywhere);
        if stereo_spheres.is_empty() {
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

        let min_fit_near = left_lens.near.min(1.0e-3);
        let slices = DepthSlices::fit(
            nearest.max(min_fit_near),
            farthest.max(nearest.max(min_fit_near)),
            left_lens.perspective,
        );
        let mut slab_near = [f32::NEG_INFINITY; SLICES];
        let mut slab_far = [f32::INFINITY; SLICES];
        if slices.scale > 0.0 {
            for slice in 0..SLICES {
                if slice > 0 {
                    slab_near[slice] = slices.depth_at(slice as f32 - SLICE_PAD);
                }
                if slice + 1 < SLICES {
                    slab_far[slice] = slices.depth_at((slice + 1) as f32 + SLICE_PAD);
                }
            }
        }
        let tile_ky_left = self.tile_ky;
        let tile_ky_right = self.tile_ky_right;
        for (sl, sr, base_shift, cant_pad, lo_l, hi_l) in stereo_spheres {
            self.bin_stereo_sphere(
                (&left_lens, &tile_ky_left, sl),
                (&right_lens, &tile_ky_right, sr),
                slices,
                &slab_near,
                &slab_far,
                (base_shift, cant_pad, lo_l, hi_l),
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
        let (first_z, last_z, first_slice, last_slice) = if slices.scale > 0.0 {
            let pos_lo = if lo_l <= 1.0e-6 && slices.log {
                0.0
            } else {
                slices.position(lo_l)
            };
            let pos_hi = if hi_l <= 1.0e-6 && slices.log {
                0.0
            } else {
                slices.position(hi_l)
            };
            let z_last = (Z_BINS - 1) as f32;
            let z_scale = Z_BINS_PER_SLICE as f32;
            let last = (SLICES - 1) as f32;
            (
                (pos_lo * z_scale - Z_BIN_PAD).floor().clamp(0.0, z_last) as usize,
                (pos_hi * z_scale + Z_BIN_PAD).floor().clamp(0.0, z_last) as usize,
                (pos_lo - SLICE_PAD).floor().clamp(0.0, last) as usize,
                (pos_hi + SLICE_PAD).floor().clamp(0.0, last) as usize,
            )
        } else {
            (0, 0, 0, 0)
        };
        for z_bin in first_z..=last_z {
            self.texels[CLUSTER_COUNT + z_bin][word] |= bit;
        }

        let r2 = sl.radius * sl.radius;
        for slice in first_slice..=last_slice {
            let za_raw = slab_near_tbl[slice].max(lo_l);
            let zb_raw = slab_far_tbl[slice].min(hi_l);
            if za_raw.is_nan() || zb_raw.is_nan() || za_raw > zb_raw {
                continue;
            }
            let slice_row_base = slice * TILES_Y;
            // Layer 0 (Left Eye): d_left in [left_lens.near, left_lens.far].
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
                        (slice_row_base, word, bit),
                    );
                }
            }
            // Layer 1 (Right Eye): exact mapped right-eye depth interval [za_r, zb_r].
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
                        (slice_row_base, word, bit),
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
        (slice_row_base, word, bit): (usize, usize, u32),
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
            let row = (slice_row_base + ty) * TILES_X;
            for cell in &mut texels[row + rtx0..=row + rtx1] {
                cell[word] |= bit;
            }
        }
    }

    fn bin_sphere(
        &mut self,
        lens: &Lens,
        slices: DepthSlices,
        slab_near_tbl: &[f32; SLICES],
        slab_far_tbl: &[f32; SLICES],
        s: ViewSphere,
    ) {
        let lo = (s.depth - s.radius).max(lens.near);
        let hi = (s.depth + s.radius).min(lens.far);
        let (word, bit) = (s.light / 32, 1_u32 << (s.light % 32));

        let (first_z, last_z, first_slice, last_slice) = if slices.scale > 0.0 {
            let pos_lo = slices.position(lo);
            let pos_hi = slices.position(hi);
            let z_last = (Z_BINS - 1) as f32;
            let z_scale = Z_BINS_PER_SLICE as f32;
            let last = (SLICES - 1) as f32;
            (
                (pos_lo * z_scale - Z_BIN_PAD).floor().clamp(0.0, z_last) as usize,
                (pos_hi * z_scale + Z_BIN_PAD).floor().clamp(0.0, z_last) as usize,
                (pos_lo - SLICE_PAD).floor().clamp(0.0, last) as usize,
                (pos_hi + SLICE_PAD).floor().clamp(0.0, last) as usize,
            )
        } else {
            (0, 0, 0, 0)
        };
        for z_bin in first_z..=last_z {
            self.texels[CLUSTER_COUNT + z_bin][word] |= bit;
        }

        let r2 = s.radius * s.radius;
        for slice in first_slice..=last_slice {
            // The first and last slices also receive every fragment in front of or beyond the
            // sliced depth range, so they stay open towards the clip planes.
            let (za, zb) = (slab_near_tbl[slice].max(lo), slab_far_tbl[slice].min(hi));
            if za.is_nan() || zb.is_nan() || za > zb {
                continue;
            }
            // Radius of the sphere's widest cross-section inside the slab.
            let off_axis = (za - s.depth).max(s.depth - zb).max(0.0);
            let cross2 = r2 - off_axis * off_axis;
            if cross2 <= 0.0 {
                continue;
            }
            let cross = cross2.sqrt();
            let (x0, x1) = lens.ndc_span(s.x, cross, lens.scale_x, lens.offset_x, za, zb);
            let (y0, y1) = lens.ndc_span(s.y, cross, lens.scale_y, lens.offset_y, za, zb);
            let Some((tx0, tx1)) = tile_span(x0 * 0.5 + 0.5, x1 * 0.5 + 0.5, TILES_X) else {
                continue;
            };
            let Some((ty0, ty1)) = tile_span(0.5 - y1 * 0.5, 0.5 - y0 * 0.5, TILES_Y) else {
                continue;
            };
            let slice_row_base = slice * TILES_Y;
            for ty in ty0..=ty1 {
                let [ky0, ky1] = self.tile_ky[ty];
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
                let Some((rtx0, rtx1)) = tile_span(rx0 * 0.5 + 0.5, rx1 * 0.5 + 0.5, TILES_X)
                else {
                    continue;
                };
                let rtx0 = rtx0.max(tx0);
                let rtx1 = rtx1.min(tx1);
                if rtx0 > rtx1 {
                    continue;
                }
                let row = (slice_row_base + ty) * TILES_X;
                for cell in &mut self.texels[row + rtx0..=row + rtx1] {
                    cell[word] |= bit;
                }
            }
        }
    }
}

/// Cluster-mask texture and addressing terms bound by the lit forward passes.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LightClusterBinding {
    /// `Rgba32Uint` mask texture view, bound at [`LIGHT_CLUSTER_BINDING`].
    pub(crate) view: wgpu::TextureView,
    /// `xy` tiles per target pixel, `zw` last tile column and row.
    pub(crate) grid: [f32; 4],
    /// [`DepthSlices::uniform`].
    pub(crate) slices: [f32; 4],
}

/// Bind-group layout entry of the cluster-mask texture.
pub(crate) fn cluster_texture_entry() -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: LIGHT_CLUSTER_BINDING,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Uint,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

/// Creates a `width × height` `Rgba32Uint` cluster-mask texture. Passes that are not culled bind
/// a `1 × 1` one; its contents are never read because their uniforms disable the lookup.
pub(crate) fn create_cluster_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("relic-light-clusters"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Uint,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

/// GPU cluster masks owned by a [`crate::Renderer`], rebuilt only when the camera or the lights
/// change.
#[derive(Debug, Default)]
pub(crate) struct LightClusters {
    grid: LightClusterGrid,
    gpu: Option<(wgpu::Texture, wgpu::TextureView)>,
    slices: DepthSlices,
    binned_camera: Option<Camera>,
    binned_right_camera: Option<Camera>,
    binned_lights: Vec<GpuLight>,
}

impl LightClusters {
    /// Bins `lights` for `camera` and uploads the masks, returning the binding for a target of
    /// `target_size` pixels, or `None` when no light can be culled.
    #[cfg(feature = "xr")]
    pub(crate) fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        lights: &[GpuLight],
        target_size: [u32; 2],
    ) -> Option<LightClusterBinding> {
        self.update_with_right(device, queue, camera, None, lights, target_size)
    }

    /// Bins `lights` for `camera` (or conservatively across `(camera, right_camera)` when
    /// `right_camera` is `Some` for single-pass stereo multiview) and uploads the masks.
    pub(crate) fn update_with_right(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        right_camera: Option<&Camera>,
        lights: &[GpuLight],
        target_size: [u32; 2],
    ) -> Option<LightClusterBinding> {
        let lights = &lights[..lights.len().min(MAX_LIGHTS)];
        if cullable_count(lights) < MIN_CLUSTERED_LIGHTS {
            return None;
        }
        let (width, height) = (TILES_X as u32, (TILES_Y * SLICES + Z_BIN_ROWS) as u32);
        let (texture, view) = self
            .gpu
            .get_or_insert_with(|| create_cluster_texture(device, width, height));
        let unjittered = camera.with_jitter(glam::Vec2::ZERO);
        let unjittered_right = right_camera.map(|rc| rc.with_jitter(glam::Vec2::ZERO));
        if self.binned_camera != Some(unjittered)
            || self.binned_right_camera != unjittered_right
            || self.binned_lights != lights
        {
            self.slices = match &unjittered_right {
                Some(right) => self.grid.bin_stereo(&unjittered, right, lights),
                None => self.grid.bin(&unjittered, lights),
            };
            queue.write_texture(
                texture.as_image_copy(),
                bytemuck::cast_slice(self.grid.texels()),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * std::mem::size_of::<LightMask>() as u32),
                    rows_per_image: None,
                },
                texture.size(),
            );
            self.binned_camera = Some(unjittered);
            self.binned_right_camera = unjittered_right;
            self.binned_lights.clear();
            self.binned_lights.extend_from_slice(lights);
        }
        Some(LightClusterBinding {
            view: view.clone(),
            grid: [
                TILES_X as f32 / target_size[0].max(1) as f32,
                TILES_Y as f32 / target_size[1].max(1) as f32,
                (TILES_X - 1) as f32,
                (TILES_Y - 1) as f32,
            ],
            slices: self.slices.uniform(),
        })
    }
}

#[cfg(test)]
mod tests;
