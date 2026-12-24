//! Anisotropic 3D Gaussian splat rendering ([`SplatPass`], [`SplatMesh`]).
//!
//! Each splat is drawn as one instanced quad stretched over the screen-space ellipse of its
//! projected 3D covariance and blended back to front. The work is split so that nothing heavy
//! happens per frame:
//!
//! * [`SplatPass::upload`] packs a [`GaussianSplatCloud`] into a float texture **once**. The
//!   vertex stage reads it with `textureLoad`, which needs no storage buffers, so the pass runs
//!   on `wgpu::Features::empty()` with downlevel limits.
//! * The only per-view data is the draw order: one `u32` per splat in an instance buffer.
//!   [`SplatPass::prepare`] rebuilds it only when it can have changed, so a still camera costs
//!   nothing: the CPU sort runs again when the view direction or the rotation or scale of the
//!   mesh transform changes, and the GPU sort also when the camera moves along its view axis
//!   or its depth range changes. The comparison is exact, so a camera aimed anew at the same
//!   direction sorts again if rounding lands it one bit away.
//! * By default the order comes from the CPU radix sort ([`SplatDepthSorter`]). With
//!   `--features compute` on a device that supports it, a compute pass sorts on the GPU and
//!   writes straight into the instance buffer, with no upload and no readback.
//!
//! Splats are depth-tested against what is already in the target and never write depth, so they
//! sit correctly behind opaque geometry drawn before them.
//!
//! ```no_run
//! use relic_core::{GaussianSplat, GaussianSplatCloud, PerspectiveCamera, glam::{Quat, Vec3}};
//! use relic_render::{GpuContext, OffscreenTarget, SplatPass, TargetFormats, wgpu};
//!
//! # fn main() -> Result<(), relic_render::RenderError> {
//! let gpu = GpuContext::headless()?;
//! let target = OffscreenTarget::new(&gpu.device, 640, 360, TargetFormats::default());
//! let pass = SplatPass::new(&gpu.device, target.formats());
//!
//! let cloud = GaussianSplatCloud::from_splats(vec![
//!     GaussianSplat::new(Vec3::ZERO, Vec3::new(0.6, 0.1, 0.1), Quat::from_rotation_z(0.5))
//!         .with_color([1.0, 0.4, 0.1]),
//! ]);
//! let mut mesh = pass.upload(&gpu.device, &gpu.queue, &cloud)?;
//!
//! let camera = PerspectiveCamera::new(0.8, target.aspect(), 0.1, 50.0)
//!     .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO);
//! let mut encoder = gpu.device.create_command_encoder(&Default::default());
//! pass.prepare(&gpu.queue, &mut encoder, &mut mesh, &camera, [640.0, 360.0]);
//! {
//!     let mut frame = target.begin(&mut encoder, wgpu::Color::BLACK);
//!     pass.draw(&mut frame, &mesh);
//! }
//! gpu.queue.submit([encoder.finish()]);
//! # Ok(())
//! # }
//! ```

#[cfg(feature = "compute")]
mod gpu_sort;
mod oit;
#[cfg(test)]
mod tests;
mod wgsl;

pub use oit::SplatOitTargets;
pub use relic_core::SplatTransparencyMode;

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec2, Vec3, Vec4};
use relic_core::{Aabb, Camera, GaussianSplatCloud, SplatDepthSorter};
use wgpu::util::DeviceExt;

use crate::color_hook::ColorHookBinding;
use crate::context::{RenderError, TargetFormats, color_target, uniform_entry};

/// Texels of the compact `Rgba32Uint` data texture one splat occupies (32 bytes/splat).
const TEXELS_PER_SPLAT: u32 = 2;
/// Widest data texture used; clouds that need more texels grow in height instead.
const MAX_DATA_WIDTH: u32 = 4096;
/// Blur added to every projected covariance, in square pixels, so a splat never shrinks below a
/// pixel and aliases. Matches `LOW_PASS` in the shader.
const LOW_PASS: f32 = 0.3;
/// Default minimum splat opacity below which fragments are always discarded (`~1/255`).
pub const DEFAULT_SPLAT_MIN_OPACITY: f32 = 0.00392;

/// How a [`SplatMesh`] orders its splats.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SplatSortMode {
    /// Sort on the GPU when the build has `--features compute` and the device supports it,
    /// otherwise on the CPU.
    #[default]
    Auto,
    /// Always use the CPU radix sort. It orders by exact depth and keeps ties in cloud order,
    /// which makes it reproducible; the GPU sort quantizes the visible depth range to 16 bits.
    Cpu,
}

/// What [`SplatPass::prepare`] did about the draw order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplatSort {
    /// The order built last time is still valid for this view and transform; it was kept.
    Unchanged,
    /// Sorted on the CPU and uploaded.
    Cpu,
    /// A GPU sort was recorded into the encoder.
    Gpu,
    /// Order-independent transparency ([`SplatTransparencyMode::WeightedOit`] or
    /// [`SplatTransparencyMode::Hybrid`]) is active, so sorting was skipped completely.
    Skipped,
}

/// Uniform block for [`SplatPass`] (160 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SplatUniforms {
    /// Model → view matrix (`view * model`).
    pub view_model: [[f32; 4]; 4],
    /// View → clip matrix.
    pub proj: [[f32; 4]; 4],
    /// `x`, `y` = viewport size in pixels.
    pub viewport: [f32; 4],
    /// `x` = data texture width in texels, `y` = splat count, `z` = transparency mode
    /// (`0` = sorted, `1` = weighted OIT, `2` = hybrid OIT).
    pub dims: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<SplatUniforms>() == 160);

impl SplatUniforms {
    /// Uniforms for drawing `count` splats stored in a data texture `data_width` texels wide.
    pub fn new(
        view_model: &Mat4,
        proj: &Mat4,
        viewport: [f32; 2],
        data_width: u32,
        count: u32,
    ) -> Self {
        Self::with_transparency_mode(
            view_model,
            proj,
            viewport,
            data_width,
            count,
            SplatTransparencyMode::Sorted,
        )
    }

    /// Uniforms with an explicit [`SplatTransparencyMode`].
    pub fn with_transparency_mode(
        view_model: &Mat4,
        proj: &Mat4,
        viewport: [f32; 2],
        data_width: u32,
        count: u32,
        mode: SplatTransparencyMode,
    ) -> Self {
        Self::with_mode_and_min_opacity(
            view_model,
            proj,
            viewport,
            data_width,
            count,
            mode,
            DEFAULT_SPLAT_MIN_OPACITY,
        )
    }

    pub(crate) fn with_mode_and_min_opacity(
        view_model: &Mat4,
        proj: &Mat4,
        viewport: [f32; 2],
        data_width: u32,
        count: u32,
        mode: SplatTransparencyMode,
        min_opacity: f32,
    ) -> Self {
        let mode_id = match mode {
            SplatTransparencyMode::Sorted => 0,
            SplatTransparencyMode::WeightedOit => 1,
            SplatTransparencyMode::Hybrid => 2,
        };
        let w = data_width.max(1);
        let w_shift = if w.is_power_of_two() {
            w.trailing_zeros()
        } else {
            0
        };
        Self {
            view_model: view_model.to_cols_array_2d(),
            proj: proj.to_cols_array_2d(),
            viewport: [
                viewport[0].max(1.0),
                viewport[1].max(1.0),
                min_opacity.max(0.0),
                0.0,
            ],
            dims: [w, count, mode_id, w_shift],
        }
    }
}

/// Where one splat lands on screen: the CPU mirror of the vertex shader's projection.
///
/// Useful for picking, screen-space bounds, and for checking rendered output. Pixels have their
/// origin at the top-left with `+y` down.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SplatFootprint {
    /// Projected center in pixels.
    pub center: Vec2,
    /// One-standard-deviation half-axis along the ellipse's long direction, in pixels.
    pub major: Vec2,
    /// One-standard-deviation half-axis along the short direction, perpendicular to `major`.
    pub minor: Vec2,
}

impl SplatFootprint {
    /// Projects a splat with model-space `center` and `covariance` through `view_model` and
    /// `proj` onto a `viewport` (in pixels).
    ///
    /// Returns `None` when the center is outside the near/far range. The footprint includes the
    /// same sub-pixel blur the renderer adds. The renderer draws each splat out to three sigma.
    pub fn project(
        view_model: &Mat4,
        proj: &Mat4,
        viewport: Vec2,
        center: Vec3,
        covariance: Mat3,
    ) -> Option<Self> {
        let clip = *proj * (*view_model * center.extend(1.0));
        if clip.w.is_nan() || clip.w <= 0.0 || clip.z < 0.0 || clip.z > clip.w {
            return None;
        }
        let ndc = clip.truncate().truncate() / clip.w;
        // Linearize far off-axis splats at the edge of a slightly enlarged frustum.
        let at = ndc.clamp(Vec2::splat(-1.3), Vec2::splat(1.3));
        let half_viewport = viewport * 0.5;
        let row_w = proj.row(3).truncate();
        let jx = (proj.row(0).truncate() - at.x * row_w) * (half_viewport.x / clip.w);
        let jy = (proj.row(1).truncate() - at.y * row_w) * (half_viewport.y / clip.w);

        let basis = Mat3::from_mat4(*view_model);
        let view_cov = basis * covariance * basis.transpose();
        let a = jx.dot(view_cov * jx) + LOW_PASS;
        let b = jx.dot(view_cov * jy);
        let c = jy.dot(view_cov * jy) + LOW_PASS;

        let mid = 0.5 * (a + c);
        let radius = Vec2::new(0.5 * (a - c), b).length();
        let lambda_major = mid + radius;
        let lambda_minor = (mid - radius).max(0.5 * LOW_PASS);
        let axis = Vec2::new(b, lambda_major - a)
            .try_normalize()
            .unwrap_or(if a >= c { Vec2::X } else { Vec2::Y });

        // The Jacobian is in pixels with +y up; flip to the +y down pixel frame.
        let flip = Vec2::new(1.0, -1.0);
        Some(Self {
            center: (ndc * flip * 0.5 + 0.5) * viewport,
            major: axis * flip * lambda_major.sqrt(),
            minor: axis.perp() * flip * lambda_minor.sqrt(),
        })
    }
}

/// Size of the data texture for `count` splats, or `None` when they do not fit.
fn data_extent(count: usize, max_dimension: u32) -> Option<(u32, u32)> {
    let limit = max_dimension.min(MAX_DATA_WIDTH) & !(TEXELS_PER_SPLAT - 1);
    if limit == 0 {
        return None;
    }
    let texels = count.max(1) as u64 * u64::from(TEXELS_PER_SPLAT);
    // Roughly square, and a multiple of four wide so no splat straddles two rows.
    let side = (texels as f64).sqrt().ceil() as u32;
    let width = side.next_power_of_two().max(TEXELS_PER_SPLAT).min(limit);
    let height = texels.div_ceil(u64::from(width));
    (height <= u64::from(max_dimension)).then_some((width, height as u32))
}

/// Most splats one mesh can hold when textures are limited to `max_dimension` texels a side.
fn capacity_for(max_dimension: u32) -> usize {
    let width = max_dimension.min(MAX_DATA_WIDTH) & !(TEXELS_PER_SPLAT - 1);
    (u64::from(width) * u64::from(max_dimension) / u64::from(TEXELS_PER_SPLAT)) as usize
}

/// Packs two `f32` values into one `u32` as IEEE-754 `f16` (low 16 bits = `a`, high 16 bits = `b`),
/// matching WGSL `unpack2x16float`.
#[inline]
fn pack_f16x2(a: f32, b: f32) -> u32 {
    let lo = u32::from(crate::encode_f16(a));
    let hi = u32::from(crate::encode_f16(b));
    lo | (hi << 16)
}

/// Packs a non-negative HDR RGB color into unsigned shared-exponent `RGB9E5` (9-bit mantissa per
/// channel, 5-bit shared exponent, range `[0, 65408]`).
#[inline]
fn pack_rgb9e5(rgb: [f32; 3]) -> u32 {
    const MAX_RGB9E5: f32 = 65_408.0;
    let r = rgb[0].clamp(0.0, MAX_RGB9E5);
    let g = rgb[1].clamp(0.0, MAX_RGB9E5);
    let b = rgb[2].clamp(0.0, MAX_RGB9E5);
    let max_c = r.max(g).max(b);
    if max_c < 1.525_878_9e-5 {
        return 0;
    }
    let mut exp_shared = ((max_c.log2().floor() as i32) + 16).clamp(0, 31);
    let mut denom = 2.0_f32.powi(exp_shared - 24);
    if (max_c / denom).round() >= 512.0 && exp_shared < 31 {
        exp_shared += 1;
        denom *= 2.0;
    }
    let inv_denom = 1.0 / denom;
    let rm = ((r * inv_denom).round() as u32).min(511);
    let gm = ((g * inv_denom).round() as u32).min(511);
    let bm = ((b * inv_denom).round() as u32).min(511);
    rm | (gm << 9) | (bm << 18) | ((exp_shared as u32) << 27)
}

/// Packs `cloud` into `width × height` `Rgba32Uint` texels, two per splat (32 bytes/splat):
/// - Texel 0: `(bitcast<u32>(x), bitcast<u32>(y), bitcast<u32>(z), f16x2(max_scale, opacity))`
/// - Texel 1: `(f16x2(n_xx, n_xy), f16x2(n_xz, n_yy), f16x2(n_yz, n_zz), rgb9e5(r, g, b))`
///
/// Covariance entries are normalized by `max_scale^2` (using the quantized `f16` `max_scale`) so
/// every entry lies in `[-1, 1]` with full `f16` mantissa precision across 10+ orders of magnitude.
/// Splats with non-finite values are stored as all-zero texels so they are never drawn.
fn pack_splats(cloud: &GaussianSplatCloud, width: u32, height: u32) -> Vec<u32> {
    let mut texels = vec![0u32; width as usize * height as usize * 4];
    for (splat, out) in cloud.splats.iter().zip(texels.as_chunks_mut::<8>().0) {
        let cov = splat.covariance();
        let raw_scale = splat.scale.abs().max_element();
        let opacity = splat.opacity.clamp(0.0, 1.0);
        let finite = splat.position.is_finite()
            && raw_scale.is_finite()
            && splat.opacity.is_finite()
            && cov.is_finite()
            && splat.color.iter().all(|v| v.is_finite());
        if !finite {
            continue;
        }
        let s_quant = crate::decode_f16(crate::encode_f16(raw_scale.min(65_504.0)));
        let inv_s2 = if s_quant > 0.0 {
            1.0 / (s_quant * s_quant)
        } else {
            0.0
        };
        *out = [
            splat.position.x.to_bits(),
            splat.position.y.to_bits(),
            splat.position.z.to_bits(),
            pack_f16x2(s_quant, opacity),
            pack_f16x2(cov.x_axis.x * inv_s2, cov.y_axis.x * inv_s2),
            pack_f16x2(cov.z_axis.x * inv_s2, cov.y_axis.y * inv_s2),
            pack_f16x2(cov.z_axis.y * inv_s2, cov.z_axis.z * inv_s2),
            pack_rgb9e5(splat.color),
        ];
    }
    texels
}

/// Extracts four normalized model-space side frustum planes (left, right, bottom, top) from
/// `clip_from_model`, padded outward by 2 pixels to cover the `LOW_PASS` sub-pixel blur kernel.
fn extract_side_planes(clip_from_model: &Mat4, viewport: [f32; 2]) -> [Vec4; 4] {
    let min_dim = viewport[0].min(viewport[1]).max(1.0);
    let pad = 1.0 + 4.0 / min_dim;
    let r0 = clip_from_model.row(0);
    let r1 = clip_from_model.row(1);
    let r3 = clip_from_model.row(3) * pad;
    let raw = [r3 + r0, r3 - r0, r3 + r1, r3 - r1];
    raw.map(|p| {
        let len = p.truncate().length();
        if len > 1e-8 && len.is_finite() {
            p / len
        } else {
            Vec4::new(0.0, 0.0, 0.0, 1.0)
        }
    })
}

/// Deterministic 64-bit FNV-1a hash of a slice of `u32` words for view-dependent sort cache keys.
fn hash_u32_slice(words: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &w in words {
        h ^= u64::from(w);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Classifies an AABB against the near/far planes of `clip_from_model` and the four side planes.
/// Returns `(any_visible, all_inside)`.
fn classify_aabb_frustum(
    bounds: Aabb,
    max_radius: f32,
    clip_from_model: &Mat4,
    side_planes: &[Vec4; 4],
) -> (bool, bool) {
    let pad = Vec3::splat(max_radius);
    let min = bounds.min - pad;
    let max = bounds.max + pad;
    let mut all_inside = true;
    for plane in side_planes {
        let px = if plane.x >= 0.0 { max.x } else { min.x };
        let py = if plane.y >= 0.0 { max.y } else { min.y };
        let pz = if plane.z >= 0.0 { max.z } else { min.z };
        if plane.x * px + plane.y * py + plane.z * pz + plane.w < 0.0 {
            return (false, false);
        }
        let nx = if plane.x >= 0.0 { min.x } else { max.x };
        let ny = if plane.y >= 0.0 { min.y } else { max.y };
        let nz = if plane.z >= 0.0 { min.z } else { max.z };
        if plane.x * nx + plane.y * ny + plane.z * nz + plane.w < 0.0 {
            all_inside = false;
        }
    }
    // Check near (clip.z >= 0, clip.w > 0) and far (clip.w - clip.z >= 0) against the 8 center corners.
    let r2 = clip_from_model.row(2);
    let r3 = clip_from_model.row(3);
    let mut any_depth_ok = false;
    for corner in 0..8u32 {
        let p = Vec4::new(
            if corner & 1 == 0 {
                bounds.min.x
            } else {
                bounds.max.x
            },
            if corner & 2 == 0 {
                bounds.min.y
            } else {
                bounds.max.y
            },
            if corner & 4 == 0 {
                bounds.min.z
            } else {
                bounds.max.z
            },
            1.0,
        );
        let cz = r2.dot(p);
        let cw = r3.dot(p);
        if cw > 0.0 && cz >= 0.0 && cz <= cw {
            any_depth_ok = true;
        } else {
            all_inside = false;
        }
    }
    (any_depth_ok || !all_inside, all_inside)
}

/// A [`GaussianSplatCloud`] uploaded to the GPU, drawn by [`SplatPass::draw`].
///
/// Create one with [`SplatPass::upload`]. The splat data is immutable; the transform and the
/// draw order are not.
#[derive(Debug)]
pub struct SplatMesh {
    /// Model-space centers (`xyz`) and conservative 3σ bounding radii (`w`), kept for CPU pre-cull
    /// and depth sorting.
    positions_radii: Vec<Vec4>,
    /// Per-splat clamped opacities in `[0, 1]`, kept for CPU min-opacity pre-culling.
    opacities: Vec<f32>,
    /// Minimum opacity across all splats in the cloud (used to fast-path when all pass).
    min_cloud_opacity: f32,
    /// Maximum 3σ radius across all splats in the cloud (used for coarse AABB frustum test).
    max_radius: f32,
    bounds: Option<Aabb>,
    transform: Mat4,
    sort_mode: SplatSortMode,
    transparency_mode: SplatTransparencyMode,
    frustum_cull: bool,
    min_opacity: f32,
    sorter: SplatDepthSorter,
    /// Cache key for the current draw order (view-direction / frustum hash + cull config).
    sorted_for: Option<[u32; 8]>,
    /// Whether `prepare` has written the uniforms at least once.
    prepared: bool,
    data_width: u32,
    count: u32,
    /// Number of visible splats produced by the last CPU sort (equals `count` before sorting or
    /// when OIT is active).
    visible_count: u32,
    /// Whether [`SplatPass::draw`] should issue an indirect draw populated by the GPU sort.
    #[cfg(feature = "compute")]
    use_indirect_draw: bool,
    uniform_buf: wgpu::Buffer,
    order_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    #[cfg(feature = "compute")]
    gpu_sort: Option<gpu_sort::MeshSort>,
}

impl SplatMesh {
    /// Number of splats.
    pub fn len(&self) -> usize {
        self.count as usize
    }

    /// Whether the mesh has no splats.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Model-space bounds of the splat centers, or `None` for an empty mesh.
    pub fn bounds(&self) -> Option<Aabb> {
        self.bounds
    }

    /// Model → world transform.
    pub fn transform(&self) -> Mat4 {
        self.transform
    }

    /// Sets the model → world transform. Rotation and scale apply to each splat's shape as well
    /// as its position.
    pub fn set_transform(&mut self, transform: Mat4) {
        self.transform = transform;
    }

    /// Builder form of [`Self::set_transform`].
    #[must_use]
    pub fn with_transform(mut self, transform: Mat4) -> Self {
        self.set_transform(transform);
        self
    }

    /// How the draw order is computed.
    pub fn sort_mode(&self) -> SplatSortMode {
        self.sort_mode
    }

    /// Chooses how the draw order is computed; the next [`SplatPass::prepare`] re-sorts.
    pub fn set_sort_mode(&mut self, mode: SplatSortMode) {
        if self.sort_mode != mode {
            self.sort_mode = mode;
            self.sorted_for = None;
        }
    }

    /// Builder form of [`Self::set_sort_mode`].
    #[must_use]
    pub fn with_sort_mode(mut self, mode: SplatSortMode) -> Self {
        self.set_sort_mode(mode);
        self
    }

    /// How overlapping splats are composited.
    pub fn transparency_mode(&self) -> SplatTransparencyMode {
        self.transparency_mode
    }

    /// Selects sorted alpha blending or order-independent transparency.
    ///
    /// Switching back to [`SplatTransparencyMode::Sorted`] invalidates the cached sort order so
    /// the next [`SplatPass::prepare`] sorts for the current camera.
    pub fn set_transparency_mode(&mut self, mode: SplatTransparencyMode) {
        if self.transparency_mode != mode {
            self.transparency_mode = mode;
            if mode == SplatTransparencyMode::Sorted {
                self.sorted_for = None;
            }
        }
    }

    /// Builder form of [`Self::set_transparency_mode`].
    #[must_use]
    pub fn with_transparency_mode(mut self, mode: SplatTransparencyMode) -> Self {
        self.set_transparency_mode(mode);
        self
    }

    /// Whether out-of-frustum splats are pre-culled ahead of depth sorting (default `true`).
    #[inline]
    pub fn frustum_cull(&self) -> bool {
        self.frustum_cull
    }

    /// Enables or disables frustum pre-culling ahead of depth sorting.
    ///
    /// Changing this invalidates the cached sort order so the next [`SplatPass::prepare`] rebuilds
    /// it.
    pub fn set_frustum_cull(&mut self, enabled: bool) {
        if self.frustum_cull != enabled {
            self.frustum_cull = enabled;
            self.sorted_for = None;
        }
    }

    /// Builder form of [`Self::set_frustum_cull`].
    #[must_use]
    pub fn with_frustum_cull(mut self, enabled: bool) -> Self {
        self.set_frustum_cull(enabled);
        self
    }

    /// Minimum opacity below which splats are pre-culled ahead of sorting (default
    /// [`DEFAULT_SPLAT_MIN_OPACITY`]).
    #[inline]
    pub fn min_opacity(&self) -> f32 {
        self.min_opacity
    }

    /// Sets the minimum opacity threshold for pre-culling (clamped to `0.0..=1.0`).
    pub fn set_min_opacity(&mut self, min_opacity: f32) {
        let clamped = if min_opacity.is_finite() {
            min_opacity.clamp(0.0, 1.0)
        } else {
            DEFAULT_SPLAT_MIN_OPACITY
        };
        if self.min_opacity.to_bits() != clamped.to_bits() {
            self.min_opacity = clamped;
            self.sorted_for = None;
        }
    }

    /// Builder form of [`Self::set_min_opacity`].
    #[must_use]
    pub fn with_min_opacity(mut self, min_opacity: f32) -> Self {
        self.set_min_opacity(min_opacity);
        self
    }

    /// Number of surviving splats from the most recent CPU pre-cull/sort (`None` when the last
    /// draw order was produced on the GPU without readback).
    #[inline]
    pub fn visible_count(&self) -> Option<usize> {
        #[cfg(feature = "compute")]
        if self.use_indirect_draw {
            return None;
        }
        Some(self.visible_count as usize)
    }
}

/// Bind group of the colour hook's block.
const HOOK_GROUP: u32 = 1;

/// The pipeline that draws sorted splats, with the shader and layout that the
/// order-independent ones share.
fn create_pipeline(
    device: &wgpu::Device,
    bind_group_layout: &wgpu::BindGroupLayout,
    formats: TargetFormats,
    hook: Option<&ColorHookBinding>,
) -> (
    wgpu::RenderPipeline,
    wgpu::ShaderModule,
    wgpu::PipelineLayout,
) {
    let source = wgsl::splat_wgsl(crate::context::supports_shader_f16(device));
    let shader = crate::shader_module::create(
        device,
        "relic-splat-shader",
        &source,
        hook.map(|hook| hook.shader(HOOK_GROUP)),
        None,
    );
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-splat-pl"),
        bind_group_layouts: &[Some(bind_group_layout), hook.map(ColorHookBinding::layout)]
            [..if hook.is_some() { 2 } else { 1 }],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("relic-splat-pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[
                Some(wgpu::VertexBufferLayout {
                    array_stride: 8,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x2],
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: 4,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![1 => Uint32],
                }),
            ],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &color_target(
                formats.color,
                Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            ),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: formats.depth_state(false, wgpu::CompareFunction::LessEqual),
        multisample: formats.multisample(),
        multiview_mask: None,
        cache: None,
    });
    (pipeline, shader, layout)
}

/// Instanced elliptical Gaussian splat pass.
///
/// One pass serves any number of [`SplatMesh`]es. Each mesh is sorted on its own, so two meshes
/// that interpenetrate blend in draw-call order where they overlap — or draw them together with
/// [`Self::encode_oit_to_target`] / [`Self::encode_oit_accum`] for order-independent compositing.
#[derive(Debug)]
pub struct SplatPass {
    hook: Option<ColorHookBinding>,
    formats: TargetFormats,
    pipeline: wgpu::RenderPipeline,
    oit: oit::OitPipelines,
    quad_buf: wgpu::Buffer,
    bind_group_layout: wgpu::BindGroupLayout,
    max_texture_dimension: u32,
    #[cfg(feature = "compute")]
    gpu_sort: Option<gpu_sort::SortPipelines>,
}

impl SplatPass {
    /// Builds the pass for targets with `formats`.
    pub fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-splat-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let (pipeline, shader, layout) = create_pipeline(device, &bind_group_layout, formats, None);
        // Tight regular hexagon circumscribing the unit ellipse (`dot(p, p) <= 1`), cutting
        // wasted corner fragment fillrate by 13.4% vs a bounding quad (area 2*sqrt(3) vs 4.0).
        const HEX_R: f32 = 1.154_700_5; // 2 / sqrt(3)
        const HEX_S: f32 = 0.577_350_27; // 1 / sqrt(3)
        const CORNERS: [[f32; 2]; 6] = [
            [-HEX_R, 0.0],
            [-HEX_S, -1.0],
            [-HEX_S, 1.0],
            [HEX_S, -1.0],
            [HEX_S, 1.0],
            [HEX_R, 0.0],
        ];
        let quad_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-splat-quad"),
            contents: bytemuck::cast_slice(&CORNERS),
            usage: wgpu::BufferUsages::VERTEX,
        });

        let oit = oit::OitPipelines::new(device, &shader, &layout, formats);

        Self {
            hook: None,
            formats,
            pipeline,
            oit,
            quad_buf,
            bind_group_layout,
            max_texture_dimension: device.limits().max_texture_dimension_2d,
            #[cfg(feature = "compute")]
            gpu_sort: gpu_sort::SortPipelines::new(device),
        }
    }

    /// Takes over the colour hook of the renderer in whose scene pass the splats are drawn, from
    /// [`crate::Renderer::color_hook_binding`]; `None` draws them as they are without one. Call it
    /// again whenever that renderer's hook changes. Each splat is recoloured at its centre, so
    /// [`Self::prepare`] needs the camera of that scene pass.
    ///
    /// Compiles shaders if the code of the hook is another one, so call it while loading. The
    /// binding of another renderer with the same hook costs nothing.
    pub fn set_color_hook(&mut self, device: &wgpu::Device, hook: Option<&ColorHookBinding>) {
        if !ColorHookBinding::same_source(self.hook.as_ref(), hook) {
            let (pipeline, shader, layout) =
                create_pipeline(device, &self.bind_group_layout, self.formats, hook);
            self.oit
                .set_splat_shader(device, &shader, &layout, self.formats);
            self.pipeline = pipeline;
        }
        self.hook = hook.cloned();
    }

    fn bind_hook(&self, pass: &mut wgpu::RenderPass<'_>) {
        if let Some(hook) = &self.hook {
            pass.set_bind_group(HOOK_GROUP, hook.bind_group(), &[]);
        }
    }

    /// Most splats a single [`SplatMesh`] can hold on this device. It grows with the texture
    /// size limit: 2,097,152 with downlevel limits (2048 texels), 16,777,216 at 8192 texels,
    /// 33,554,432 at 16384.
    pub fn capacity(&self) -> usize {
        capacity_for(self.max_texture_dimension)
    }

    /// Whether [`SplatSortMode::Auto`] sorts on the GPU: the build has `--features compute` and
    /// the device has the limits the sort needs.
    pub fn supports_gpu_sort(&self) -> bool {
        #[cfg(feature = "compute")]
        {
            self.gpu_sort.is_some()
        }
        #[cfg(not(feature = "compute"))]
        {
            false
        }
    }

    /// Uploads `cloud` and returns a mesh ready to [`prepare`](Self::prepare) and
    /// [`draw`](Self::draw).
    ///
    /// This allocates and fills GPU memory proportional to the cloud; do it at load time, not
    /// per frame.
    ///
    /// # Errors
    ///
    /// [`RenderError::SplatCapacity`] when the cloud has more splats than [`Self::capacity`].
    pub fn upload(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cloud: &GaussianSplatCloud,
    ) -> Result<SplatMesh, RenderError> {
        let capacity = self.capacity().min(u32::MAX as usize);
        let extent = data_extent(cloud.len(), self.max_texture_dimension);
        let Some((width, height)) = extent.filter(|_| cloud.len() <= capacity) else {
            return Err(RenderError::SplatCapacity {
                splats: cloud.len(),
                capacity,
            });
        };
        let count = cloud.len() as u32;

        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-splat-data"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&pack_splats(cloud, width, height)),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 16),
                rows_per_image: Some(height),
            },
            size,
        );
        let data_view = texture.create_view(&Default::default());

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-splat-uniforms"),
            contents: bytemuck::bytes_of(&SplatUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-splat-bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&data_view),
                },
            ],
        });

        // Cloud order until the first `prepare`.
        let identity: Vec<u32> = (0..count.max(1)).collect();
        let mut order_usage = wgpu::BufferUsages::VERTEX
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        if self.supports_gpu_sort() {
            order_usage |= wgpu::BufferUsages::STORAGE;
        }
        let order_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-splat-order"),
            contents: bytemuck::cast_slice(&identity),
            usage: order_usage,
        });

        let mut positions_radii = Vec::with_capacity(cloud.len());
        let mut opacities = Vec::with_capacity(cloud.len());
        let mut min_cloud_opacity = 1.0_f32;
        let mut max_radius = 0.0_f32;
        for splat in &cloud.splats {
            let r = 3.0 * splat.scale.abs().max_element();
            let r = if r.is_finite() { r } else { 0.0 };
            let op = if splat.opacity.is_finite() && splat.position.is_finite() {
                splat.opacity.clamp(0.0, 1.0)
            } else {
                0.0
            };
            positions_radii.push(splat.position.extend(r));
            opacities.push(op);
            min_cloud_opacity = min_cloud_opacity.min(op);
            max_radius = max_radius.max(r);
        }

        Ok(SplatMesh {
            positions_radii,
            opacities,
            min_cloud_opacity,
            max_radius,
            bounds: cloud.aabb(),
            transform: Mat4::IDENTITY,
            sort_mode: SplatSortMode::default(),
            transparency_mode: cloud.transparency_mode(),
            frustum_cull: true,
            min_opacity: DEFAULT_SPLAT_MIN_OPACITY,
            sorter: SplatDepthSorter::new(),
            sorted_for: None,
            prepared: false,
            data_width: width,
            count,
            visible_count: count,
            #[cfg(feature = "compute")]
            use_indirect_draw: false,
            #[cfg(feature = "compute")]
            gpu_sort: self
                .gpu_sort
                .as_ref()
                .and_then(|sort| sort.attach(device, &data_view, &order_buf, count)),
            uniform_buf,
            order_buf,
            bind_group,
        })
    }

    /// Updates `mesh` for drawing from `camera` into a `viewport` of `[width, height]` pixels,
    /// re-sorting its splats only if their order can have changed since the last call (see
    /// [`SplatSort`] and the module docs).
    ///
    /// A GPU sort is recorded into `encoder`, which must be the encoder the mesh is then drawn
    /// with (or one submitted before it). A mesh holds one view at a time: prepare and draw it
    /// once per submission. Alternating one mesh between two views re-sorts it on every call;
    /// upload the cloud once per view to keep an order for each.
    pub fn prepare(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        mesh: &mut SplatMesh,
        camera: &Camera,
        viewport: [f32; 2],
    ) -> SplatSort {
        let view_model = camera.view_matrix() * mesh.transform;
        let proj = camera.proj_matrix();
        let uniforms = SplatUniforms::with_mode_and_min_opacity(
            &view_model,
            &proj,
            viewport,
            mesh.data_width,
            mesh.count,
            mesh.transparency_mode,
            mesh.min_opacity,
        );
        queue.write_buffer(&mesh.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        mesh.prepared = true;
        if mesh.count == 0 {
            mesh.visible_count = 0;
            return SplatSort::Unchanged;
        }
        if mesh.transparency_mode != SplatTransparencyMode::Sorted {
            mesh.visible_count = mesh.count;
            #[cfg(feature = "compute")]
            {
                mesh.use_indirect_draw = false;
            }
            return SplatSort::Skipped;
        }

        let clip_from_model = proj * view_model;
        let side_planes = extract_side_planes(&clip_from_model, viewport);
        let depth_row = view_model.row(2);
        let [x, y, z, _w] = depth_row.to_array().map(f32::to_bits);
        let min_op_bits = mesh.min_opacity.to_bits();

        #[cfg(feature = "compute")]
        if mesh.sort_mode == SplatSortMode::Auto
            && let (Some(pipelines), Some(sort), Some(bounds)) =
                (&self.gpu_sort, &mesh.gpu_sort, mesh.bounds)
        {
            let key = if mesh.frustum_cull {
                let mut words = [0u32; 20];
                for (i, f) in clip_from_model.to_cols_array().into_iter().enumerate() {
                    words[i] = f.to_bits();
                }
                words[16] = viewport[0].min(viewport[1]).to_bits();
                words[17] = min_op_bits;
                words[18] = _w;
                words[19] = 1;
                let h = hash_u32_slice(&words);
                [x, y, z, _w, h as u32, (h >> 32) as u32, min_op_bits, 1]
            } else {
                let depth_terms = [proj.z_axis.z, proj.w_axis.z, proj.z_axis.w, proj.w_axis.w];
                let [a, b, c, d] = depth_terms.map(f32::to_bits);
                [x, y, z, _w, a, b, c, d ^ min_op_bits]
            };
            if mesh.sorted_for == Some(key) {
                return SplatSort::Unchanged;
            }
            mesh.sorted_for = Some(key);
            mesh.use_indirect_draw = true;
            let dims = [mesh.data_width, mesh.count];
            pipelines.encode(
                queue,
                encoder,
                sort,
                depth_row,
                &proj,
                &clip_from_model,
                side_planes,
                bounds,
                dims,
                mesh.frustum_cull,
                mesh.min_opacity,
            );
            return SplatSort::Gpu;
        }
        #[cfg(not(feature = "compute"))]
        let _ = encoder;

        #[cfg(feature = "compute")]
        {
            mesh.use_indirect_draw = false;
        }

        let (any_visible, all_inside) = if mesh.frustum_cull {
            mesh.bounds.map_or((true, false), |b| {
                classify_aabb_frustum(b, mesh.max_radius, &clip_from_model, &side_planes)
            })
        } else {
            (true, true)
        };
        let needs_opacity_filter = mesh.min_cloud_opacity < mesh.min_opacity;

        let key = if mesh.frustum_cull && !all_inside {
            let mut words = [0u32; 19];
            for (i, f) in clip_from_model.to_cols_array().into_iter().enumerate() {
                words[i] = f.to_bits();
            }
            words[16] = viewport[0].min(viewport[1]).to_bits();
            words[17] = min_op_bits;
            words[18] = u32::from(any_visible);
            let h = hash_u32_slice(&words);
            [x, y, z, 1, h as u32, (h >> 32) as u32, min_op_bits, 0]
        } else {
            [x, y, z, 0, min_op_bits, 0, 0, 0]
        };
        if mesh.sorted_for == Some(key) {
            return SplatSort::Unchanged;
        }
        mesh.sorted_for = Some(key);

        if !any_visible {
            mesh.visible_count = 0;
            return SplatSort::Cpu;
        }

        let order = if all_inside && !needs_opacity_filter {
            mesh.sorter.sort_indexed(
                mesh.positions_radii
                    .iter()
                    .enumerate()
                    .map(|(i, pr)| (i as u32, depth_row.dot(pr.truncate().extend(1.0)))),
            )
        } else {
            let min_op = mesh.min_opacity;
            let r0 = clip_from_model.row(0);
            let r1 = clip_from_model.row(1);
            let r2 = clip_from_model.row(2);
            let r3 = clip_from_model.row(3);
            let cull_frustum = mesh.frustum_cull && !all_inside;
            let [p0, p1, p2, p3] = side_planes;
            mesh.sorter.sort_indexed(
                mesh.positions_radii
                    .iter()
                    .zip(&mesh.opacities)
                    .enumerate()
                    .filter_map(|(i, (pr, &op))| {
                        if op < min_op {
                            return None;
                        }
                        let c = pr.truncate();
                        let c4 = c.extend(1.0);
                        if cull_frustum {
                            let cw = r3.dot(c4);
                            let cz = r2.dot(c4);
                            if cw <= 0.0 || cz < 0.0 || cz > cw {
                                return None;
                            }
                            let cx = r0.dot(c4);
                            let cy = r1.dot(c4);
                            if cx.abs() > cw || cy.abs() > cw {
                                let neg_r = -pr.w;
                                if p0.dot(c4) < neg_r
                                    || p1.dot(c4) < neg_r
                                    || p2.dot(c4) < neg_r
                                    || p3.dot(c4) < neg_r
                                {
                                    return None;
                                }
                            }
                        }
                        Some((i as u32, depth_row.dot(c4)))
                    }),
            )
        };
        mesh.visible_count = order.len() as u32;
        if !order.is_empty() {
            queue.write_buffer(&mesh.order_buf, 0, bytemuck::cast_slice(order));
        }
        SplatSort::Cpu
    }

    /// Draws `mesh` as it was last [`prepare`](Self::prepare)d. A mesh that has never been
    /// prepared has no view yet and draws nothing.
    ///
    /// Inside [`crate::Renderer::encode_into_with_custom_draws`] the draw is not counted in
    /// [`crate::RenderStats`]; report it with [`crate::Renderer::add_external_stats`] (one draw
    /// call and two triangles per splat).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, mesh: &SplatMesh) {
        if mesh.count == 0 || !mesh.prepared {
            return;
        }
        #[cfg(feature = "compute")]
        if mesh.use_indirect_draw
            && let Some(sort) = &mesh.gpu_sort
        {
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &mesh.bind_group, &[]);
            self.bind_hook(pass);
            pass.set_vertex_buffer(0, self.quad_buf.slice(..));
            pass.set_vertex_buffer(1, mesh.order_buf.slice(..));
            pass.draw_indirect(sort.indirect_buffer(), gpu_sort::INDIRECT_ARGS_OFFSET);
            return;
        }
        if mesh.visible_count == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &mesh.bind_group, &[]);
        self.bind_hook(pass);
        pass.set_vertex_buffer(0, self.quad_buf.slice(..));
        pass.set_vertex_buffer(1, mesh.order_buf.slice(..));
        pass.draw(0..6, 0..mesh.visible_count);
    }
}
