//! 3D Gaussian splat clouds: the `.ply` layout written by 3D Gaussian Splatting trainers, the
//! compact 32-byte `.splat` records used by web viewers, and the CPU-side pieces a splat renderer
//! needs (per-splat covariance and a back-to-front radix sort).
//!
//! Both readers convert stored values to render-ready ones: log-scales become scales, opacity
//! logits become `0.0..=1.0`, rotations are normalized, and the base color (spherical-harmonics
//! band 0) becomes **linear** RGB. Higher spherical-harmonics bands (`f_rest_*`, view-dependent
//! color) are skipped.
//!
//! Positions and rotations stay in the file's coordinate frame. Relic's world is `+Y` up, while trainers
//! usually write the COLMAP frame of their input (`+Y` down), so a real capture tends to load
//! upside down: rotate the node it is attached to (half a turn about `X`) to stand it up.
//!
//! Relic does not have an anisotropic splat pass yet. [`GaussianSplatCloud::to_points`] turns a
//! cloud into soft round [`Points`] sized by each splat's mean extent, which is enough to inspect
//! a capture.
//!
//! ```
//! use glam::{Mat4, Quat, Vec3};
//! use relic_core::{GaussianSplat, GaussianSplatCloud, SplatDepthSorter, parse_splat};
//!
//! let cloud = GaussianSplatCloud::from_splats(vec![
//!     GaussianSplat::new(Vec3::new(0.0, 0.0, -1.0), Vec3::splat(0.1), Quat::IDENTITY),
//!     GaussianSplat::new(Vec3::new(0.0, 0.0, -5.0), Vec3::splat(0.1), Quat::IDENTITY),
//! ]);
//! let restored = parse_splat(&cloud.to_splat_bytes())?;
//! assert_eq!(restored.len(), 2);
//!
//! // Farthest first, for alpha blending. The camera sits at the origin looking down -Z.
//! let mut sorter = SplatDepthSorter::new();
//! assert_eq!(sorter.sort(&cloud, &Mat4::IDENTITY), [1, 0]);
//! # Ok::<(), relic_core::PlyError>(())
//! ```

#[cfg(test)]
mod tests;

use std::path::Path;

use glam::{Mat3, Mat4, Quat, Vec3, Vec4};

use crate::color::{linear_channel_to_srgb, srgb_channel_to_linear};
use crate::ply::{
    BodyReader, PlyError, PlyFormat, RowWriter, bind_slots, bounds, has_magic, parse_header,
    read_file, saturate, unit_to_byte,
};
use crate::raycast::Aabb;
use crate::world::{Points, PointsMaterial};

/// Zeroth-order real spherical-harmonics basis constant, `1 / (2·√π)`. A stored `f_dc`
/// coefficient maps to a display color channel as `0.5 + SH_C0 · f_dc`.
pub const SH_C0: f32 = 0.282_094_8;

/// Size in bytes of one `.splat` record.
pub const SPLAT_RECORD_BYTES: usize = 32;

/// One anisotropic 3D Gaussian.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianSplat {
    /// Center.
    pub position: Vec3,
    /// Standard deviation along each local axis, in world units.
    pub scale: Vec3,
    /// Unit rotation from local axes to world.
    pub rotation: Quat,
    /// **Linear** RGB base color.
    pub color: [f32; 3],
    /// Peak opacity in `0.0..=1.0`.
    pub opacity: f32,
}

impl GaussianSplat {
    /// An opaque white splat.
    pub const fn new(position: Vec3, scale: Vec3, rotation: Quat) -> Self {
        Self {
            position,
            scale,
            rotation,
            color: [1.0; 3],
            opacity: 1.0,
        }
    }

    /// Sets the **linear** RGB base color.
    #[must_use]
    pub const fn with_color(mut self, linear_rgb: [f32; 3]) -> Self {
        self.color = linear_rgb;
        self
    }

    /// Sets the peak opacity (`0.0..=1.0`).
    #[must_use]
    pub const fn with_opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity.clamp(0.0, 1.0);
        self
    }

    /// World-space covariance `R · S² · Rᵀ` (symmetric, positive semi-definite).
    pub fn covariance(&self) -> Mat3 {
        let axes = Mat3::from_quat(self.rotation) * Mat3::from_diagonal(self.scale);
        axes * axes.transpose()
    }

    /// Radius of the sphere with the same volume as the one-sigma ellipsoid.
    pub fn mean_scale(&self) -> f32 {
        (self.scale.x * self.scale.y * self.scale.z).abs().cbrt()
    }

    /// Builds a splat from values as trainers store them: log-scale, `(w, x, y, z)` rotation,
    /// band-0 spherical-harmonics coefficients, and an opacity logit.
    fn from_stored(
        position: Vec3,
        log_scale: Vec3,
        wxyz: [f32; 4],
        f_dc: [f32; 3],
        logit: f32,
    ) -> Self {
        Self {
            position,
            scale: log_scale.exp(),
            rotation: unit_rotation(wxyz),
            color: f_dc.map(|c| srgb_channel_to_linear(saturate(0.5 + SH_C0 * c))),
            // `saturate` also turns a NaN logit into a fully transparent splat.
            opacity: saturate(1.0 / (1.0 + (-logit).exp())),
        }
    }

    fn is_finite(&self) -> bool {
        self.position.is_finite() && self.scale.is_finite()
    }
}

/// `(w, x, y, z)` to a unit quaternion; a zero or non-finite input becomes the identity.
///
/// The components are divided by the largest one first, so neither a tiny nor a huge quaternion
/// loses its direction to underflow or overflow of the squared length.
fn unit_rotation([w, x, y, z]: [f32; 4]) -> Quat {
    let q = Vec4::new(x, y, z, w);
    let largest = q.abs().max_element();
    if q.is_finite() && largest > 0.0 {
        Quat::from_vec4((q / largest).normalize())
    } else {
        Quat::IDENTITY
    }
}

/// How overlapping 3D Gaussian splats are composited.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SplatTransparencyMode {
    /// Exact back-to-front depth-sorted alpha blending (default).
    ///
    /// Requires sorting splats whenever the camera view direction changes.
    #[default]
    Sorted,
    /// Order-independent weighted-blended transparency (McGuire & Bavoil).
    ///
    /// Accumulates depth-weighted premultiplied color and multiplicative revealage in a
    /// two-target pass and resolves onto the scene target. Skips per-frame CPU/GPU depth
    /// sorting and eliminates sort-order popping under camera rotation.
    WeightedOit,
    /// Hybrid order-independent transparency inspired by Hahlbohm et al. (Eurographics 2025).
    ///
    /// Uses a steeper depth- and opacity-aware weighting function during MRT accumulation and
    /// revealage so near, opaque splats strongly dominate background splats without sorting,
    /// eliminating sort-order popping while preserving foreground occlusion.
    Hybrid,
}

/// A set of Gaussian splats.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GaussianSplatCloud {
    /// The splats, in file order.
    pub splats: Vec<GaussianSplat>,
    /// Transparency compositing mode requested when uploading to a renderer.
    transparency_mode: SplatTransparencyMode,
}

impl GaussianSplatCloud {
    /// An empty cloud.
    pub const fn new() -> Self {
        Self {
            splats: Vec::new(),
            transparency_mode: SplatTransparencyMode::Sorted,
        }
    }

    /// Wraps existing splats with the default [`SplatTransparencyMode::Sorted`] mode.
    pub const fn from_splats(splats: Vec<GaussianSplat>) -> Self {
        Self {
            splats,
            transparency_mode: SplatTransparencyMode::Sorted,
        }
    }

    /// Transparency compositing mode for this cloud.
    pub const fn transparency_mode(&self) -> SplatTransparencyMode {
        self.transparency_mode
    }

    /// Sets the transparency compositing mode for this cloud.
    pub const fn set_transparency_mode(&mut self, mode: SplatTransparencyMode) {
        self.transparency_mode = mode;
    }

    /// Builder form of [`Self::set_transparency_mode`].
    #[must_use]
    pub const fn with_transparency_mode(mut self, mode: SplatTransparencyMode) -> Self {
        self.transparency_mode = mode;
        self
    }

    /// Number of splats.
    pub const fn len(&self) -> usize {
        self.splats.len()
    }

    /// Whether the cloud has no splats.
    pub const fn is_empty(&self) -> bool {
        self.splats.is_empty()
    }

    /// Bounds of the splat centers, or `None` for an empty cloud.
    pub fn aabb(&self) -> Option<Aabb> {
        bounds(self.splats.iter().map(|s| s.position))
    }

    /// An isotropic preview: one soft disc per splat, colored `color × opacity`, with a world-space
    /// diameter of `material.size ×` four mean standard deviations. Use `material.size = 1.0` for
    /// true scale; orientation and anisotropy are not represented.
    pub fn to_points(&self, material: PointsMaterial) -> Points {
        let positions = self.splats.iter().map(|s| s.position).collect();
        let colors = self
            .splats
            .iter()
            .map(|s| [s.color[0], s.color[1], s.color[2], s.opacity])
            .collect();
        let sizes = self.splats.iter().map(|s| 4.0 * s.mean_scale()).collect();
        Points::new(positions, material)
            .with_name("gaussian_splats")
            .with_colors(colors)
            .with_sizes(sizes)
    }

    /// Encodes the cloud as `.splat` records: `f32` position and scale, then 8-bit sRGB color,
    /// opacity, and `(w, x, y, z)` rotation. Color, opacity, and rotation are quantized to 8 bits.
    pub fn to_splat_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.splats.len() * SPLAT_RECORD_BYTES);
        for splat in &self.splats {
            for value in splat
                .position
                .to_array()
                .into_iter()
                .chain(splat.scale.to_array())
            {
                out.extend_from_slice(&value.to_le_bytes());
            }
            out.extend(splat.color.map(|c| unit_to_byte(linear_channel_to_srgb(c))));
            out.push(unit_to_byte(splat.opacity));
            let q = splat.rotation;
            out.extend(
                [q.w, q.x, q.y, q.z].map(|c| (c * 128.0 + 128.0).round().clamp(0.0, 255.0) as u8),
            );
        }
        out
    }

    /// Encodes the cloud as a binary little-endian `.ply` in the layout trainers write (`x y z`,
    /// zero normals, `f_dc_*`, `opacity`, `scale_*`, `rot_*`), without higher-order color bands.
    pub fn to_ply_bytes(&self) -> Vec<u8> {
        let mut head = format!(
            "ply\nformat binary_little_endian 1.0\nelement vertex {}\n",
            self.splats.len()
        );
        for name in PLY_SPLAT_PROPERTIES {
            head.push_str("property float ");
            head.push_str(name);
            head.push('\n');
        }
        head.push_str("end_header\n");

        let mut rows = RowWriter::new(head.into_bytes(), PlyFormat::BinaryLittleEndian);
        for splat in &self.splats {
            let f_dc = splat
                .color
                .map(|c| (linear_channel_to_srgb(c) - 0.5) / SH_C0);
            // Keep the logit finite for fully opaque and fully transparent splats.
            let opacity = saturate(splat.opacity).clamp(1e-6, 1.0 - 1e-6);
            let log_scale = splat.scale.abs().max(Vec3::splat(f32::MIN_POSITIVE)).ln();
            let q = splat.rotation;
            let row = splat
                .position
                .to_array()
                .into_iter()
                .chain([0.0; 3])
                .chain(f_dc)
                .chain([(opacity / (1.0 - opacity)).ln()])
                .chain(log_scale.to_array())
                .chain([q.w, q.x, q.y, q.z]);
            rows.floats(row);
            rows.end_row();
        }
        rows.finish()
    }
}

/// Vertex properties of a trainer-style `.ply`, in file order.
const PLY_SPLAT_PROPERTIES: [&str; 17] = [
    "x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1",
    "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
];

/// Slots read from a splat `.ply`: position, color coefficients, opacity, scale, rotation.
const SPLAT_SLOTS: [&[&str]; 14] = [
    &["x"],
    &["y"],
    &["z"],
    &["f_dc_0"],
    &["f_dc_1"],
    &["f_dc_2"],
    &["opacity"],
    &["scale_0"],
    &["scale_1"],
    &["scale_2"],
    &["rot_0"],
    &["rot_1"],
    &["rot_2"],
    &["rot_3"],
];

/// Parses a 3D Gaussian Splatting `.ply` (any PLY encoding).
///
/// The `vertex` element must carry `x y z`, `scale_0..2`, and `rot_0..3`. Missing `f_dc_*` gives
/// mid-gray splats and missing `opacity` gives opaque ones. Splats with a non-finite position or
/// scale are dropped.
pub fn parse_ply_splats(bytes: &[u8]) -> Result<GaussianSplatCloud, PlyError> {
    let (header, body_at) = parse_header(bytes)?;
    let mut reader = BodyReader::new(bytes.get(body_at..).unwrap_or_default(), header.format);
    let mut cloud = GaussianSplatCloud::new();
    for element in &header.elements {
        if element.name != "vertex" {
            reader.skip_element(element)?;
            continue;
        }
        let (wants, bound) = bind_slots(element, &SPLAT_SLOTS);
        if !bound[..3].iter().chain(&bound[7..]).all(Option::is_some) {
            return Err(PlyError::MalformedHeader(
                "not a Gaussian splat file: the `vertex` element needs `x y z`, `scale_0..2`, \
                 and `rot_0..3`"
                    .to_owned(),
            ));
        }
        let has_opacity = bound[6].is_some();
        cloud.splats.reserve_exact(reader.row_capacity(element));
        let mut slots = [0.0f64; 14];
        reader.read_element(element, &wants, &mut slots, |s, _| {
            let v = |i: usize| s[i] as f32;
            let mut splat = GaussianSplat::from_stored(
                Vec3::new(v(0), v(1), v(2)),
                Vec3::new(v(7), v(8), v(9)),
                [v(10), v(11), v(12), v(13)],
                [v(3), v(4), v(5)],
                v(6),
            );
            if !has_opacity {
                splat.opacity = 1.0;
            }
            if splat.is_finite() {
                cloud.splats.push(splat);
            }
            Ok(())
        })?;
        return Ok(cloud);
    }
    Err(PlyError::MalformedHeader(
        "not a Gaussian splat file: no `vertex` element".to_owned(),
    ))
}

/// Parses a `.splat` file: consecutive 32-byte little-endian records.
///
/// Splats with a non-finite position or scale are dropped.
pub fn parse_splat(bytes: &[u8]) -> Result<GaussianSplatCloud, PlyError> {
    let (records, tail) = bytes.as_chunks::<SPLAT_RECORD_BYTES>();
    if !tail.is_empty() {
        return Err(PlyError::MalformedSplat(format!(
            "{} bytes is not a whole number of {SPLAT_RECORD_BYTES}-byte records",
            bytes.len()
        )));
    }
    let mut splats = Vec::with_capacity(records.len());
    for record in records {
        let (floats, packed) = record.split_at(24);
        let f = |i: usize| {
            floats
                .get(i * 4..)
                .and_then(<[u8]>::first_chunk)
                .map_or(f32::NAN, |raw| f32::from_le_bytes(*raw))
        };
        let b = |i: usize| f32::from(packed.get(i).copied().unwrap_or_default());
        let splat = GaussianSplat {
            position: Vec3::new(f(0), f(1), f(2)),
            scale: Vec3::new(f(3), f(4), f(5)),
            rotation: unit_rotation([4, 5, 6, 7].map(|i| (b(i) - 128.0) / 128.0)),
            color: [0, 1, 2].map(|i| srgb_channel_to_linear(b(i) / 255.0)),
            opacity: b(3) / 255.0,
        };
        if splat.is_finite() {
            splats.push(splat);
        }
    }
    Ok(GaussianSplatCloud::from_splats(splats))
}

/// Reads Gaussian splats from `path`, choosing the reader by content: files that start with
/// the line `ply` go to [`parse_ply_splats`], everything else to [`parse_splat`].
pub fn load_splats_from_path(path: impl AsRef<Path>) -> Result<GaussianSplatCloud, PlyError> {
    parse_splats_by_content(&read_file(path.as_ref())?)
}

/// A `.splat` record starts with a float, and three of its bytes can spell `ply`; the PLY magic
/// is the whole first line, judged the way the header parser judges it.
fn parse_splats_by_content(bytes: &[u8]) -> Result<GaussianSplatCloud, PlyError> {
    if has_magic(bytes) {
        parse_ply_splats(bytes)
    } else {
        parse_splat(bytes)
    }
}

/// Reusable back-to-front depth sort for alpha-blending splats.
///
/// A three-pass, 11-bit least-significant-digit radix sort over view-space depth: linear time,
/// stable, and allocation-free once its buffers have grown to the cloud's size, so it can run
/// every time the camera moves.
#[derive(Clone, Debug, Default)]
pub struct SplatDepthSorter {
    /// `depth key << 32 | splat index`.
    entries: Vec<u64>,
    scratch: Vec<u64>,
    order: Vec<u32>,
}

impl SplatDepthSorter {
    const DIGIT_BITS: u32 = 11;
    const BUCKETS: usize = 1 << Self::DIGIT_BITS;

    /// A sorter with empty buffers.
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
            scratch: Vec::new(),
            order: Vec::new(),
        }
    }

    /// Splat indices ordered farthest to nearest along the view direction of `view`, a
    /// world-to-view matrix in Relic's convention (the camera looks down `-Z`).
    ///
    /// Splats at equal depth keep their cloud order, and splats whose depth is NaN come first.
    /// Clouds larger than `u32::MAX` splats are truncated to that many.
    pub fn sort(&mut self, cloud: &GaussianSplatCloud, view: &Mat4) -> &[u32] {
        let depth_row = view.row(2);
        self.sort_by_depth(cloud.splats.iter().map(|splat| {
            // View-space z: more negative is farther away.
            depth_row.dot(splat.position.extend(1.0))
        }))
    }

    /// [`Self::sort`] for bare splat centers, for callers that keep positions without the rest of
    /// the cloud (a renderer whose other attributes already live on the GPU).
    pub fn sort_positions(&mut self, positions: &[Vec3], view: &Mat4) -> &[u32] {
        let depth_row = view.row(2);
        self.sort_by_depth(positions.iter().map(|p| depth_row.dot(p.extend(1.0))))
    }

    /// Sorts a pre-filtered subset of `(index, depth)` pairs in ascending `depth` order (farthest
    /// first, `NaN` first), preserving input order for ties.
    pub fn sort_indexed(&mut self, items: impl Iterator<Item = (u32, f32)>) -> &[u32] {
        self.entries.clear();
        self.entries.extend(
            items.map(|(index, depth)| (u64::from(sortable_bits(depth)) << 32) | u64::from(index)),
        );
        self.radix_sort_entries()
    }

    /// Indices of `depths` in ascending order, with `NaN` first.
    fn sort_by_depth(&mut self, depths: impl Iterator<Item = f32>) -> &[u32] {
        self.entries.clear();
        self.entries.extend(
            depths
                .take(u32::MAX as usize)
                .zip(0u64..)
                .map(|(depth, index)| (u64::from(sortable_bits(depth)) << 32) | index),
        );
        self.radix_sort_entries()
    }

    fn radix_sort_entries(&mut self) -> &[u32] {
        if self.entries.is_empty() {
            self.order.clear();
            return &self.order;
        }
        // Every entry is overwritten by the first pass that runs, so stale contents are fine and
        // an unchanged length needs no refill.
        if self.scratch.len() != self.entries.len() {
            self.scratch.resize(self.entries.len(), 0);
        }

        // One read of the keys fills the histograms of all three digits.
        let digit = |entry: u64, pass: usize| {
            (entry >> (32 + pass as u32 * Self::DIGIT_BITS)) as usize & (Self::BUCKETS - 1)
        };
        #[expect(
            clippy::large_stack_arrays,
            reason = "hot-path 3-pass radix sort histogram avoids per-frame heap allocation"
        )]
        let mut histograms = [[0u32; Self::BUCKETS]; 3];
        for &entry in &self.entries {
            for (pass, histogram) in histograms.iter_mut().enumerate() {
                histogram[digit(entry, pass)] += 1;
            }
        }

        for (pass, histogram) in histograms.iter_mut().enumerate() {
            if histogram.contains(&(self.entries.len() as u32)) {
                // Every key shares this digit; the pass would not move anything.
                continue;
            }
            let mut offset = 0;
            for count in histogram.iter_mut() {
                offset += std::mem::replace(count, offset);
            }
            for &entry in &self.entries {
                let slot = &mut histogram[digit(entry, pass)];
                if let Some(out) = self.scratch.get_mut(*slot as usize) {
                    *out = entry;
                }
                *slot += 1;
            }
            std::mem::swap(&mut self.entries, &mut self.scratch);
        }

        self.order.clear();
        self.order
            .extend(self.entries.iter().map(|&entry| entry as u32));
        &self.order
    }
}

/// Maps a float to an integer with the same ordering; `NaN` sorts before every number.
fn sortable_bits(value: f32) -> u32 {
    if value.is_nan() {
        return 0;
    }
    let bits = value.to_bits();
    if bits >> 31 == 1 {
        !bits
    } else {
        bits | (1 << 31)
    }
}
