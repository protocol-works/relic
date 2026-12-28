//! 2D-DCT + Closed-Loop Temporal DPCM **Geometry Videos** (Briceño et al. 2003) and Dual-Tile
//! 16-Bit Vertex Animation Texture (VAT) packers ([`GeometryVideo`], [`GeometryVideoConfig`],
//! [`vat_carrier_mesh`]).
//!
//! Compresses animated `(u, v)` cloth and surface control grids (`cols × rows`, `glam`-only,
//! zero GPU dependencies) by normalizing world-space positions into `[0, 1]^3`, transforming each
//! `(X, Y, Z)` plane with a separable 2D Type-II orthonormal Discrete Cosine Transform, quantizing
//! periodic I-frames and closed-loop temporal DPCM P-frames (mathematically bounding multi-hundred
//! frame drift to zero), and entropy-coding sparse `i16` coefficients in 2D zig-zag zero-run `.rgv`
//! (`b"RGV1"`) streams.
//!
//! At playback time, [`GeometryVideo::decode_vat_texture`] packs exact `16-bit` `(X, Y, Z)`
//! coordinates into a portable `(2 * cols) × rows` linear `Rgba8Unorm` [`Texture2D`] (high bytes
//! in `[0..cols]`, low bytes in `[cols..2*cols]`) ready for zero-compute Catmull-Rom bicubic
//! GPU playback on `wgpu::Features::empty()`.

mod rgv;

use std::f64::consts::PI;
use std::fmt;

use glam::Vec3;

use crate::geometry::{MeshData, Vertex};
use crate::raycast::Aabb;
use crate::texture::{Texture2D, TextureFilter, TextureWrap};

use rgv::{build_zigzag_order, decode_rle_plane, encode_rle_plane, read_header, write_header};

pub(crate) const MAX_GRID_DIM: u32 = 1024;
pub(crate) const MAX_FRAMES: u32 = 65_536;
const MIN_QUANT_STEP: f32 = 1.0 / 32_000.0;
const MAX_QUANT_STEP: f32 = 0.5;
const DEFAULT_QUANT_STEP: f32 = 1.0 / 2048.0;

/// Encoder and playback parameters for a [`GeometryVideo`] stream.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeometryVideoConfig {
    /// Playback frame rate in frames per second (`> 0.0`, default `60.0`).
    pub fps: f32,
    /// Periodic intra-coded keyframe interval in frames (`>= 1`, default `30`).
    pub keyframe_interval: u32,
    /// Normalized RMS quantization step for I-frame 2D-DCT coefficients (default `1.0 / 2048.0`).
    pub quant_step_iframe: f32,
    /// Normalized RMS quantization step for closed-loop DPCM P-frame deltas (default `1.0 / 2048.0`).
    pub quant_step_pframe: f32,
    /// Whether time queries wrap seamlessly modulo `frame_count / fps` (default `true`).
    pub looping: bool,
}

impl Default for GeometryVideoConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl GeometryVideoConfig {
    /// Default configuration: `60.0` FPS, `keyframe_interval = 30`, `1 / 2048` I/P quantization,
    /// and seamless `looping = true`.
    #[inline]
    pub const fn new() -> Self {
        Self {
            fps: 60.0,
            keyframe_interval: 30,
            quant_step_iframe: DEFAULT_QUANT_STEP,
            quant_step_pframe: DEFAULT_QUANT_STEP,
            looping: true,
        }
    }

    /// Sets the playback frame rate in frames per second (`> 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_fps(mut self, fps: f32) -> Self {
        self.fps = fps;
        self
    }

    /// Sets the periodic I-frame interval in frames (`>= 1`).
    #[inline]
    #[must_use]
    pub const fn with_keyframe_interval(mut self, interval: u32) -> Self {
        self.keyframe_interval = if interval >= 1 { interval } else { 1 };
        self
    }

    /// Sets the normalized quantization step for I-frame 2D-DCT coefficients.
    #[inline]
    #[must_use]
    pub const fn with_quant_step_iframe(mut self, step: f32) -> Self {
        self.quant_step_iframe = step;
        self
    }

    /// Sets the normalized quantization step for closed-loop P-frame DPCM deltas.
    #[inline]
    #[must_use]
    pub const fn with_quant_step_pframe(mut self, step: f32) -> Self {
        self.quant_step_pframe = step;
        self
    }

    /// Sets both I-frame and P-frame quantization steps together.
    #[inline]
    #[must_use]
    pub const fn with_quant_step(mut self, step: f32) -> Self {
        self.quant_step_iframe = step;
        self.quant_step_pframe = step;
        self
    }

    /// Enables or disables seamless playback looping.
    #[inline]
    #[must_use]
    pub const fn with_looping(mut self, looping: bool) -> Self {
        self.looping = looping;
        self
    }

    fn sanitized(self) -> Self {
        Self {
            fps: if self.fps.is_finite() && self.fps > 0.0 {
                self.fps
            } else {
                60.0
            },
            keyframe_interval: self.keyframe_interval.max(1),
            quant_step_iframe: sanitize_step(self.quant_step_iframe),
            quant_step_pframe: sanitize_step(self.quant_step_pframe),
            looping: self.looping,
        }
    }
}

#[inline]
fn sanitize_step(step: f32) -> f32 {
    if step.is_finite() && step > 0.0 {
        step.clamp(MIN_QUANT_STEP, MAX_QUANT_STEP)
    } else {
        DEFAULT_QUANT_STEP
    }
}

/// Structured error returned when encoding or deserializing a [`GeometryVideo`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GeometryVideoError {
    /// Grid dimensions were outside `2..=1024`.
    InvalidGrid {
        /// Requested column count.
        cols: u32,
        /// Requested row count.
        rows: u32,
    },
    /// Frame slice was empty.
    EmptyFrames,
    /// A frame did not contain `cols * rows` vertex positions.
    FrameLengthMismatch {
        /// Zero-based offending frame index.
        frame: usize,
        /// Expected `cols * rows` vertex count.
        expected: usize,
        /// Actual frame length.
        actual: usize,
    },
    /// A vertex coordinate contained `NaN` or `±Infinity`.
    NonFinitePosition {
        /// Zero-based offending frame index.
        frame: usize,
        /// Zero-based offending vertex index.
        index: usize,
    },
    /// Binary stream did not begin with `b"RGV1"`.
    InvalidMagic,
    /// Binary stream carried an unsupported `.rgv` format version.
    UnsupportedVersion(u8),
    /// Binary stream ended prematurely.
    UnexpectedEof,
    /// Binary stream contained unexpected trailing bytes after the last frame.
    TrailingBytes(usize),
    /// Binary stream violated an `.rgv` structural invariant.
    CorruptStream(&'static str),
}

impl fmt::Display for GeometryVideoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidGrid { cols, rows } => {
                write!(
                    f,
                    "invalid GeometryVideo grid {cols}×{rows} (expected 2..={MAX_GRID_DIM})"
                )
            }
            Self::EmptyFrames => f.write_str("GeometryVideo requires at least one frame"),
            Self::FrameLengthMismatch {
                frame,
                expected,
                actual,
            } => write!(
                f,
                "frame {frame} has {actual} vertices, expected {expected}"
            ),
            Self::NonFinitePosition { frame, index } => {
                write!(f, "non-finite position at frame {frame}, vertex {index}")
            }
            Self::InvalidMagic => f.write_str("invalid RGV magic header (expected b\"RGV1\")"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported RGV format version {v}"),
            Self::UnexpectedEof => f.write_str("unexpected end of RGV stream"),
            Self::TrailingBytes(n) => write!(f, "RGV stream has {n} trailing bytes"),
            Self::CorruptStream(msg) => write!(f, "corrupt RGV stream: {msg}"),
        }
    }
}

impl std::error::Error for GeometryVideoError {}

/// Precomputed separable 2D Type-II orthonormal DCT / IDCT cosine tables for a `cols × rows` grid.
#[derive(Clone, Debug)]
struct DctBasis2D {
    cols: usize,
    rows: usize,
    /// Row-major `cols × cols`: `cos_w[u * cols + c] = alpha_W(u) * cos(pi * (2c + 1) * u / (2W))`.
    cos_w: Box<[f32]>,
    /// Transposed `cols × cols`: `cos_w_t[c * cols + u] = cos_w[u * cols + c]`.
    cos_w_t: Box<[f32]>,
    /// Row-major `rows × rows`: `cos_h[v * rows + r] = alpha_H(v) * cos(pi * (2r + 1) * v / (2H))`.
    cos_h: Box<[f32]>,
}

impl DctBasis2D {
    fn new(cols: u32, rows: u32) -> Self {
        let w = cols as usize;
        let h = rows as usize;
        let cos_w = build_1d_dct_table(w);
        let mut cos_w_t = vec![0.0_f32; w * w];
        for u in 0..w {
            for c in 0..w {
                cos_w_t[c * w + u] = cos_w[u * w + c];
            }
        }
        let cos_h = build_1d_dct_table(h);
        Self {
            cols: w,
            rows: h,
            cos_w: cos_w.into_boxed_slice(),
            cos_w_t: cos_w_t.into_boxed_slice(),
            cos_h: cos_h.into_boxed_slice(),
        }
    }

    /// Evaluates the separable 2D Type-II orthonormal DCT (`row DCT-II` then `col DCT-II`).
    fn forward(&self, spatial: &[f32], temp_transposed: &mut [f32], out_dct: &mut [f32]) {
        let w = self.cols;
        let h = self.rows;
        for r in 0..h {
            let src_row = &spatial[r * w..(r + 1) * w];
            for u in 0..w {
                let basis_row = &self.cos_w[u * w..(u + 1) * w];
                let mut acc = 0.0_f32;
                for c in 0..w {
                    acc += basis_row[c] * src_row[c];
                }
                temp_transposed[u * h + r] = acc;
            }
        }
        for v in 0..h {
            let basis_col = &self.cos_h[v * h..(v + 1) * h];
            let dst_row = &mut out_dct[v * w..(v + 1) * w];
            for u in 0..w {
                let col_slice = &temp_transposed[u * h..(u + 1) * h];
                let mut acc = 0.0_f32;
                for r in 0..h {
                    acc += basis_col[r] * col_slice[r];
                }
                dst_row[u] = acc;
            }
        }
    }

    /// Evaluates the separable 2D Type-II orthonormal IDCT summing only the retained top-left
    /// `0..u_limit` by `0..v_limit` frequency block.
    fn inverse_windowed(
        &self,
        dct: &[f32],
        u_limit: usize,
        v_limit: usize,
        row_scratch: &mut [f32],
        out_spatial: &mut [f32],
    ) {
        let w = self.cols;
        let h = self.rows;
        let u_lim = u_limit.clamp(1, w);
        let v_lim = v_limit.clamp(1, h);

        for r in 0..h {
            let accum = &mut row_scratch[..u_lim];
            accum.fill(0.0);
            for v in 0..v_lim {
                let ch = self.cos_h[v * h + r];
                if ch == 0.0 {
                    continue;
                }
                let dct_row = &dct[v * w..v * w + u_lim];
                for u in 0..u_lim {
                    accum[u] += ch * dct_row[u];
                }
            }
            let dst_row = &mut out_spatial[r * w..(r + 1) * w];
            for (c, dst) in dst_row.iter_mut().enumerate() {
                let basis_t = &self.cos_w_t[c * w..c * w + u_lim];
                let mut sum = 0.0_f32;
                for u in 0..u_lim {
                    sum += basis_t[u] * accum[u];
                }
                *dst = sum;
            }
        }
    }
}

fn build_1d_dct_table(n: usize) -> Vec<f32> {
    let mut table = vec![0.0_f32; n * n];
    if n == 0 {
        return table;
    }
    let nf = n as f64;
    let s0 = (1.0 / nf).sqrt();
    let sk = (2.0 / nf).sqrt();
    let denom = 2.0 * nf;
    for k in 0..n {
        let alpha = if k == 0 { s0 } else { sk };
        let kf = k as f64;
        for i in 0..n {
            let angle = PI * (2.0 * (i as f64) + 1.0) * kf / denom;
            table[k * n + i] = (alpha * angle.cos()) as f32;
        }
    }
    table
}

/// Evaluates the separable 2D Type-II orthonormal DCT of a `cols × rows` row-major scalar field.
pub fn dct2_orthonormal(cols: u32, rows: u32, spatial: &[f32], out_dct: &mut Vec<f32>) {
    let n = (cols as usize).saturating_mul(rows as usize);
    out_dct.clear();
    if cols == 0 || rows == 0 || spatial.len() != n {
        return;
    }
    let basis = DctBasis2D::new(cols, rows);
    let mut temp = vec![0.0_f32; n];
    out_dct.resize(n, 0.0);
    basis.forward(spatial, &mut temp, out_dct);
}

/// Evaluates the separable 2D Type-II orthonormal IDCT of a `cols × rows` row-major DCT spectrum.
pub fn idct2_orthonormal(cols: u32, rows: u32, dct: &[f32], out_spatial: &mut Vec<f32>) {
    let n = (cols as usize).saturating_mul(rows as usize);
    out_spatial.clear();
    if cols == 0 || rows == 0 || dct.len() != n {
        return;
    }
    let basis = DctBasis2D::new(cols, rows);
    let mut scratch = vec![0.0_f32; cols as usize];
    out_spatial.resize(n, 0.0);
    basis.inverse_windowed(dct, cols as usize, rows as usize, &mut scratch, out_spatial);
}

type SparseChannel = Box<[(u32, f32)]>;

/// Compressed 2D-DCT + Closed-Loop Temporal DPCM Geometry Video stream over a `cols × rows`
/// `(u, v)` surface grid.
#[derive(Clone, Debug)]
pub struct GeometryVideo {
    cols: u32,
    rows: u32,
    config: GeometryVideoConfig,
    bounds: Aabb,
    basis: DctBasis2D,
    /// Reconstructed sparse non-zero 2D-DCT coefficients per frame `[X, Y, Z]`.
    frames_dct: Box<[[SparseChannel; 3]]>,
    /// Canonical `.rgv` (`b"RGV1"`) compressed byte representation.
    rgv_bytes: Box<[u8]>,
    zero_coeff_count: u64,
    total_coeff_count: u64,
}

impl PartialEq for GeometryVideo {
    fn eq(&self, other: &Self) -> bool {
        if std::ptr::eq(self, other) {
            return true;
        }
        self.cols == other.cols
            && self.rows == other.rows
            && self.config == other.config
            && self.bounds == other.bounds
            && self.rgv_bytes == other.rgv_bytes
    }
}

impl GeometryVideo {
    /// Encodes `frames` (`cols × rows` row-major `Vec3` grids, `cols >= 2`, `rows >= 2`) using
    /// periodic 2D-DCT I-frames and closed-loop temporal DPCM P-frames.
    pub fn encode(
        cols: u32,
        rows: u32,
        frames: &[Vec<Vec3>],
        config: GeometryVideoConfig,
    ) -> Result<Self, GeometryVideoError> {
        if cols < 2 || rows < 2 || cols > MAX_GRID_DIM || rows > MAX_GRID_DIM {
            return Err(GeometryVideoError::InvalidGrid { cols, rows });
        }
        if frames.is_empty() {
            return Err(GeometryVideoError::EmptyFrames);
        }
        if frames.len() > MAX_FRAMES as usize {
            return Err(GeometryVideoError::CorruptStream(
                "frame count exceeds maximum limit",
            ));
        }

        let n = (cols as usize) * (rows as usize);
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);

        for (fi, frame) in frames.iter().enumerate() {
            if frame.len() != n {
                return Err(GeometryVideoError::FrameLengthMismatch {
                    frame: fi,
                    expected: n,
                    actual: frame.len(),
                });
            }
            for (vi, &p) in frame.iter().enumerate() {
                if !p.is_finite() {
                    return Err(GeometryVideoError::NonFinitePosition {
                        frame: fi,
                        index: vi,
                    });
                }
                lo = lo.min(p);
                hi = hi.max(p);
            }
        }

        let raw_ext = hi - lo;
        let pad_eps = (raw_ext.max_element() * 1e-4).max(1e-4);
        for axis in 0..3 {
            if raw_ext[axis] < 1e-6 {
                lo[axis] -= 0.5 * pad_eps;
                hi[axis] += 0.5 * pad_eps;
            }
        }
        let bounds = Aabb { min: lo, max: hi };
        let inv_ext = Vec3::ONE / bounds.size();
        let config = config.sanitized();

        let basis = DctBasis2D::new(cols, rows);
        let zigzag = build_zigzag_order(cols, rows);
        let norm_scale = (n as f32).sqrt();
        let eff_step_i = config.quant_step_iframe * norm_scale;
        let eff_step_p = config.quant_step_pframe * norm_scale;

        let mut rgv_bytes = Vec::with_capacity(rgv::RGV_HEADER_BYTES + frames.len() * 96);
        write_header(
            &mut rgv_bytes,
            cols,
            rows,
            frames.len() as u32,
            &config,
            &bounds,
        );

        let mut prev_recon = [vec![0.0_f32; n], vec![0.0_f32; n], vec![0.0_f32; n]];
        let mut spatial_buf = vec![0.0_f32; n];
        let mut temp_buf = vec![0.0_f32; n];
        let mut dct_curr = vec![0.0_f32; n];
        let mut q_grid = vec![0_i16; n];
        let mut q_zigzag = vec![0_i16; n];
        let mut frames_dct = Vec::with_capacity(frames.len());
        let mut zero_coeff_count = 0_u64;

        for (fi, frame) in frames.iter().enumerate() {
            let is_iframe = fi == 0 || (fi as u32).is_multiple_of(config.keyframe_interval);
            rgv_bytes.push(if is_iframe { 0 } else { 1 });

            let mut frame_channels: [SparseChannel; 3] = [Box::new([]), Box::new([]), Box::new([])];

            for ch in 0..3 {
                let min_c = bounds.min[ch];
                let inv_c = inv_ext[ch];
                for (i, p) in frame.iter().enumerate() {
                    spatial_buf[i] = ((p[ch] - min_c) * inv_c).clamp(0.0, 1.0);
                }

                basis.forward(&spatial_buf, &mut temp_buf, &mut dct_curr);

                if is_iframe {
                    for k in 0..n {
                        let q = quantize_i16(dct_curr[k], eff_step_i);
                        q_grid[k] = q;
                        prev_recon[ch][k] = f32::from(q) * eff_step_i;
                    }
                } else {
                    for k in 0..n {
                        let delta = dct_curr[k] - prev_recon[ch][k];
                        let q = quantize_i16(delta, eff_step_p);
                        q_grid[k] = q;
                        prev_recon[ch][k] += f32::from(q) * eff_step_p;
                    }
                }

                for (zz_i, &grid_i) in zigzag.iter().enumerate() {
                    let q = q_grid[grid_i];
                    if q == 0 {
                        zero_coeff_count += 1;
                    }
                    q_zigzag[zz_i] = q;
                }
                encode_rle_plane(&q_zigzag, &mut rgv_bytes);
                frame_channels[ch] = collect_sparse(&prev_recon[ch]);
            }
            frames_dct.push(frame_channels);
        }

        let total_coeff_count = (frames.len() as u64) * (n as u64) * 3;
        Ok(Self {
            cols,
            rows,
            config,
            bounds,
            basis,
            frames_dct: frames_dct.into_boxed_slice(),
            rgv_bytes: rgv_bytes.into_boxed_slice(),
            zero_coeff_count,
            total_coeff_count,
        })
    }

    /// Serializes this [`GeometryVideo`] into a compact `.rgv` (`b"RGV1"`) binary byte vector.
    #[inline]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.rgv_bytes.to_vec()
    }

    /// Deserializes and validates a `.rgv` (`b"RGV1"`) byte slice with strict untrusted-input
    /// bounds checking.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, GeometryVideoError> {
        let (hdr, mut cursor) = read_header(bytes)?;
        let n = (hdr.cols as usize) * (hdr.rows as usize);
        let basis = DctBasis2D::new(hdr.cols, hdr.rows);
        let zigzag = build_zigzag_order(hdr.cols, hdr.rows);
        let norm_scale = (n as f32).sqrt();
        let eff_step_i = hdr.config.quant_step_iframe * norm_scale;
        let eff_step_p = hdr.config.quant_step_pframe * norm_scale;

        let mut prev_recon = [vec![0.0_f32; n], vec![0.0_f32; n], vec![0.0_f32; n]];
        let mut q_grid = vec![0_i16; n];
        let mut frames_dct = Vec::with_capacity(hdr.frame_count);
        let mut zero_coeff_count = 0_u64;

        for fi in 0..hdr.frame_count {
            let Some(&kind) = bytes.get(cursor) else {
                return Err(GeometryVideoError::UnexpectedEof);
            };
            cursor += 1;
            let is_iframe = match kind {
                0 => true,
                1 if fi > 0 => false,
                1 => {
                    return Err(GeometryVideoError::CorruptStream(
                        "frame 0 must be an I-frame",
                    ));
                }
                _ => {
                    return Err(GeometryVideoError::CorruptStream(
                        "invalid frame kind byte (expected 0 or 1)",
                    ));
                }
            };

            let mut frame_channels: [SparseChannel; 3] = [Box::new([]), Box::new([]), Box::new([])];
            for ch in 0..3 {
                cursor = decode_rle_plane(bytes, cursor, &zigzag, &mut q_grid)?;
                for (k, &q) in q_grid.iter().enumerate() {
                    if q == 0 {
                        zero_coeff_count += 1;
                    }
                    if is_iframe {
                        prev_recon[ch][k] = f32::from(q) * eff_step_i;
                    } else {
                        prev_recon[ch][k] += f32::from(q) * eff_step_p;
                    }
                }
                frame_channels[ch] = collect_sparse(&prev_recon[ch]);
            }
            frames_dct.push(frame_channels);
        }

        if cursor != bytes.len() {
            return Err(GeometryVideoError::TrailingBytes(bytes.len() - cursor));
        }

        let total_coeff_count = (hdr.frame_count as u64) * (n as u64) * 3;
        Ok(Self {
            cols: hdr.cols,
            rows: hdr.rows,
            config: hdr.config,
            bounds: hdr.bounds,
            basis,
            frames_dct: frames_dct.into_boxed_slice(),
            rgv_bytes: bytes.to_vec().into_boxed_slice(),
            zero_coeff_count,
            total_coeff_count,
        })
    }

    /// Control-grid column count (`>= 2`).
    #[inline]
    pub const fn cols(&self) -> u32 {
        self.cols
    }

    /// Control-grid row count (`>= 2`).
    #[inline]
    pub const fn rows(&self) -> u32 {
        self.rows
    }

    /// Total encoded frames (`>= 1`).
    #[inline]
    pub fn frame_count(&self) -> usize {
        self.frames_dct.len()
    }

    /// Playback frame rate in frames per second.
    #[inline]
    pub const fn fps(&self) -> f32 {
        self.config.fps
    }

    /// Encoder and playback configuration of this stream.
    #[inline]
    pub const fn config(&self) -> &GeometryVideoConfig {
        &self.config
    }

    /// Clip duration in seconds (`frame_count / fps` when looping, `(frame_count - 1) / fps` otherwise).
    #[inline]
    pub fn duration(&self) -> f32 {
        let count = self.frames_dct.len();
        if count <= 1 {
            0.0
        } else if self.config.looping {
            count as f32 / self.config.fps
        } else {
            (count - 1) as f32 / self.config.fps
        }
    }

    /// Tight local/world-space [`Aabb`] normalizing all encoded vertices into `[0, 1]^3`.
    #[inline]
    pub const fn bounds(&self) -> Aabb {
        self.bounds
    }

    /// Uncompressed raw FP32 vertex byte size (`frame_count * cols * rows * 12`).
    #[inline]
    pub fn raw_fp32_bytes(&self) -> usize {
        self.frames_dct.len() * (self.cols as usize) * (self.rows as usize) * 12
    }

    /// Compressed `.rgv` (`b"RGV1"`) stream byte size.
    #[inline]
    pub fn compressed_bytes(&self) -> usize {
        self.rgv_bytes.len()
    }

    /// Exact byte compression ratio (`raw_fp32_bytes / compressed_bytes`).
    #[inline]
    pub fn compression_ratio(&self) -> f32 {
        self.raw_fp32_bytes() as f32 / (self.compressed_bytes().max(1) as f32)
    }

    /// Fraction (`0.0..=1.0`) of quantized I-frame & P-frame 2D-DCT coefficients equal to `0`.
    #[inline]
    pub fn zero_coefficient_ratio(&self) -> f32 {
        if self.total_coeff_count == 0 {
            0.0
        } else {
            self.zero_coeff_count as f32 / self.total_coeff_count as f32
        }
    }

    /// Number of 2D-DCT spatial modes per channel (`cols * rows`).
    #[inline]
    pub const fn total_mode_count(&self) -> usize {
        (self.cols as usize) * (self.rows as usize)
    }

    /// Number of retained top-left 2D-DCT modes `(u / cols <= cutoff, v / rows <= cutoff)` at `frequency_cutoff`.
    #[inline]
    pub fn active_mode_count(&self, frequency_cutoff: f32) -> usize {
        let (u_lim, v_lim) = self.cutoff_limits(frequency_cutoff);
        u_lim * v_lim
    }

    /// Decodes smooth time-interpolated `cols × rows` 3D positions at `time` (seconds), retaining
    /// top-left 2D-DCT modes satisfying `(u_freq / cols) <= frequency_cutoff` and
    /// `(v_freq / rows) <= frequency_cutoff` (`frequency_cutoff` clamped to `0.0..=1.0`).
    pub fn decode_positions(&self, time: f32, frequency_cutoff: f32, out: &mut Vec<Vec3>) {
        let n = (self.cols as usize) * (self.rows as usize);
        let mut norm_planes = [vec![0.0_f32; n], vec![0.0_f32; n], vec![0.0_f32; n]];
        self.decode_normalized_planes(time, frequency_cutoff, &mut norm_planes);

        out.clear();
        out.reserve(n);
        let min = self.bounds.min;
        let ext = self.bounds.size();
        let [xs, ys, zs] = &norm_planes;
        for ((&x, &y), &z) in xs.iter().zip(ys.iter()).zip(zs.iter()) {
            let nx = x.clamp(0.0, 1.0);
            let ny = y.clamp(0.0, 1.0);
            let nz = z.clamp(0.0, 1.0);
            out.push(min + Vec3::new(nx, ny, nz) * ext);
        }
    }

    /// Decodes `time` and packs normalized `16-bit` `(X, Y, Z)` positions into a dual-tile
    /// **`(2 * cols) × rows`** linear RGBA8 byte buffer using reusable `scratch` buffers with zero
    /// steady-state heap allocations, returning `(width, height)` (`(2 * cols, rows)`):
    /// * Left tile `[0..cols, 0..rows]`: high bytes `(Xh, Yh, Zh, 255)`
    /// * Right tile `[cols..2*cols, 0..rows]`: low bytes `(Xl, Yl, Zl, 255)`
    pub fn decode_vat_rgba8_into(
        &self,
        time: f32,
        frequency_cutoff: f32,
        scratch: &mut GeometryVideoDecodeScratch,
        out_rgba: &mut Vec<u8>,
    ) -> (u32, u32) {
        self.decode_normalized_planes_with_scratch(time, frequency_cutoff, scratch);
        pack_normalized_planes_vat_rgba8_into(self.cols, self.rows, &scratch.norm_planes, out_rgba)
    }

    /// Decodes `time` and packs normalized `16-bit` `(X, Y, Z)` positions into a dual-tile
    /// **`(2 * cols) × rows`** linear (`srgb = false`, [`TextureFilter::Nearest`],
    /// [`TextureWrap::ClampToEdge`]) [`Texture2D`] for zero-compute `VatMeshPass` playback:
    /// * Left tile `[0..cols, 0..rows]`: high bytes `(Xh, Yh, Zh, 255)`
    /// * Right tile `[cols..2*cols, 0..rows]`: low bytes `(Xl, Yl, Zl, 255)`
    pub fn decode_vat_texture(&self, time: f32, frequency_cutoff: f32) -> Texture2D {
        let mut scratch = GeometryVideoDecodeScratch::new();
        let mut rgba = Vec::new();
        let (w, h) = self.decode_vat_rgba8_into(time, frequency_cutoff, &mut scratch, &mut rgba);
        Texture2D::from_linear_rgba8(w, h, rgba)
            .with_filter(TextureFilter::Nearest)
            .with_wrap(TextureWrap::ClampToEdge)
    }

    /// Decodes a `cols × rows` sRGB `(R, G, B) = normalized (X, Y, Z)` visual inspection texture
    /// of the Geometry Video stream at `time` and `frequency_cutoff`.
    pub fn decode_rgb_preview_texture(&self, time: f32, frequency_cutoff: f32) -> Texture2D {
        let n = (self.cols as usize) * (self.rows as usize);
        let mut norm_planes = [vec![0.0_f32; n], vec![0.0_f32; n], vec![0.0_f32; n]];
        self.decode_normalized_planes(time, frequency_cutoff, &mut norm_planes);

        let mut rgba = Vec::with_capacity(n * 4);
        let [xs, ys, zs] = &norm_planes;
        for ((&x, &y), &z) in xs.iter().zip(ys.iter()).zip(zs.iter()) {
            let r = (x.clamp(0.0, 1.0) * 255.0).round() as u8;
            let g = (y.clamp(0.0, 1.0) * 255.0).round() as u8;
            let b = (z.clamp(0.0, 1.0) * 255.0).round() as u8;
            rgba.extend_from_slice(&[r, g, b, 255]);
        }
        Texture2D::from_rgba8(self.cols, self.rows, rgba)
            .with_filter(TextureFilter::Nearest)
            .with_wrap(TextureWrap::ClampToEdge)
    }

    /// Decodes a `cols × rows` sRGB log-magnitude 2D-DCT energy heatmap for `frame_index`,
    /// highlighting the active `frequency_cutoff` low-pass window.
    pub fn decode_spectrum_texture(&self, frame_index: usize, frequency_cutoff: f32) -> Texture2D {
        let w = self.cols as usize;
        let h = self.rows as usize;
        let n = w * h;
        let fi = frame_index.min(self.frames_dct.len().saturating_sub(1));
        let (u_lim, v_lim) = self.cutoff_limits(frequency_cutoff);

        let mut energy_sq = vec![0.0_f32; n];
        let inv_n = 1.0 / (n.max(1) as f32);
        for ch in 0..3 {
            for &(idx, val) in &self.frames_dct[fi][ch] {
                let norm_val = val * val * inv_n;
                energy_sq[idx as usize] += norm_val;
            }
        }

        let mut rgba = Vec::with_capacity(n * 4);
        for v in 0..h {
            for u in 0..w {
                let rms = (energy_sq[v * w + u] * (1.0 / 3.0)).sqrt();
                let log_t = ((rms.max(1e-5).log10() + 5.0) * 0.20).clamp(0.0, 1.0);
                let inside = u < u_lim && v < v_lim;
                let on_border =
                    inside && ((u + 1 == u_lim && u_lim < w) || (v + 1 == v_lim && v_lim < h));
                let px = if on_border {
                    [255, 224, 112, 255]
                } else {
                    let base = heatmap_srgb(log_t);
                    if inside {
                        base
                    } else {
                        [
                            (u16::from(base[0]) * 26 / 100).max(12) as u8,
                            (u16::from(base[1]) * 28 / 100).max(15) as u8,
                            (u16::from(base[2]) * 34 / 100).max(24) as u8,
                            255,
                        ]
                    }
                };
                rgba.extend_from_slice(&px);
            }
        }
        Texture2D::from_rgba8(self.cols, self.rows, rgba)
            .with_filter(TextureFilter::Nearest)
            .with_wrap(TextureWrap::ClampToEdge)
    }

    /// Returns a quantized `(subframe_tick, cutoff_tick)` cache key (`1/256`-frame temporal
    /// resolution and `1e-4` cutoff resolution) for deduplicating GPU VAT texture uploads.
    pub fn quantized_playback_key(&self, time: f32, frequency_cutoff: f32) -> (i64, u16) {
        let (fa, fb, alpha) = self.resolve_frame_blend(time);
        let tick = if fa == fb || alpha <= 1e-4 {
            (fa as i64) * 256
        } else {
            (fa as i64) * 256 + ((alpha * 256.0).round() as i64).clamp(0, 255)
        };
        let cut = (sanitize_cutoff(frequency_cutoff) * 10_000.0).round() as u16;
        (tick, cut)
    }

    fn cutoff_limits(&self, frequency_cutoff: f32) -> (usize, usize) {
        let c = sanitize_cutoff(frequency_cutoff);
        let w = self.cols as usize;
        let h = self.rows as usize;
        let u_lim = (((c * self.cols as f32).floor() as usize) + 1).clamp(1, w);
        let v_lim = (((c * self.rows as f32).floor() as usize) + 1).clamp(1, h);
        (u_lim, v_lim)
    }

    fn resolve_frame_blend(&self, time: f32) -> (usize, usize, f32) {
        let count = self.frames_dct.len();
        if count <= 1 {
            return (0, 0, 0.0);
        }
        let safe_t = if time.is_finite() { time } else { 0.0 };
        let raw_f = safe_t * self.config.fps;
        if self.config.looping {
            let period = count as f32;
            let wrapped = raw_f.rem_euclid(period);
            let fa = (wrapped.floor() as usize).min(count - 1);
            let fb = (fa + 1) % count;
            let alpha = (wrapped - fa as f32).clamp(0.0, 1.0);
            (fa, fb, alpha)
        } else {
            let max_f = (count - 1) as f32;
            let clamped = raw_f.clamp(0.0, max_f);
            let fa = (clamped.floor() as usize).min(count - 1);
            let fb = (fa + 1).min(count - 1);
            let alpha = (clamped - fa as f32).clamp(0.0, 1.0);
            (fa, fb, alpha)
        }
    }

    fn decode_normalized_planes(
        &self,
        time: f32,
        frequency_cutoff: f32,
        out_planes: &mut [Vec<f32>; 3],
    ) {
        let w = self.cols as usize;
        let h = self.rows as usize;
        let n = w * h;
        let mut dct_dense = vec![0.0_f32; n];
        let mut row_scratch = vec![0.0_f32; w];
        self.decode_normalized_planes_inner(
            time,
            frequency_cutoff,
            &mut dct_dense,
            &mut row_scratch,
            out_planes,
        );
    }

    fn decode_normalized_planes_with_scratch(
        &self,
        time: f32,
        frequency_cutoff: f32,
        scratch: &mut GeometryVideoDecodeScratch,
    ) {
        let w = self.cols as usize;
        let h = self.rows as usize;
        let n = w * h;
        scratch.dct_dense.resize(n, 0.0);
        scratch.row_scratch.resize(w, 0.0);
        for plane in &mut scratch.norm_planes {
            plane.resize(n, 0.0);
        }
        self.decode_normalized_planes_inner(
            time,
            frequency_cutoff,
            &mut scratch.dct_dense,
            &mut scratch.row_scratch,
            &mut scratch.norm_planes,
        );
    }

    fn decode_normalized_planes_inner(
        &self,
        time: f32,
        frequency_cutoff: f32,
        dct_dense: &mut [f32],
        row_scratch: &mut [f32],
        out_planes: &mut [Vec<f32>; 3],
    ) {
        let n = (self.cols as usize) * (self.rows as usize);
        let (u_lim, v_lim) = self.cutoff_limits(frequency_cutoff);
        let (fa, fb, alpha) = self.resolve_frame_blend(time);
        let w_a = 1.0 - alpha;
        let w_b = alpha;

        for (ch, out_plane) in out_planes.iter_mut().enumerate() {
            dct_dense[..n].fill(0.0);
            if fa == fb || w_b <= 1e-6 {
                for &(idx, val) in &self.frames_dct[fa][ch] {
                    dct_dense[idx as usize] = val;
                }
            } else {
                for &(idx, val) in &self.frames_dct[fa][ch] {
                    dct_dense[idx as usize] = val * w_a;
                }
                for &(idx, val) in &self.frames_dct[fb][ch] {
                    dct_dense[idx as usize] += val * w_b;
                }
            }
            out_plane.resize(n, 0.0);
            self.basis
                .inverse_windowed(&dct_dense[..n], u_lim, v_lim, row_scratch, out_plane);
        }
    }
}

/// Reusable scratch buffers for zero-allocation steady-state [`GeometryVideo`] decoding via
/// [`GeometryVideo::decode_vat_rgba8_into`].
#[derive(Clone, Debug, Default)]
pub struct GeometryVideoDecodeScratch {
    norm_planes: [Vec<f32>; 3],
    dct_dense: Vec<f32>,
    row_scratch: Vec<f32>,
}

impl GeometryVideoDecodeScratch {
    /// Creates empty reusable decode scratch buffers (capacities grow lazily on first decode).
    pub fn new() -> Self {
        Self::default()
    }
}

/// Packs `cols × rows` world/local `positions` into a dual-tile `(2 * cols) × rows` 16-bit linear
/// (`srgb = false`, [`TextureFilter::Nearest`], [`TextureWrap::ClampToEdge`]) VAT [`Texture2D`].
pub fn pack_vat_position_texture(
    cols: u32,
    rows: u32,
    bounds: Aabb,
    positions: &[Vec3],
) -> Texture2D {
    let w = cols.max(2) as usize;
    let h = rows.max(2) as usize;
    let tex_w = w * 2;
    let mut rgba = vec![255_u8; tex_w * h * 4];
    let safe_ext = bounds.size().max(Vec3::splat(1e-6));
    let inv_ext = Vec3::ONE / safe_ext;

    for r in 0..h {
        for c in 0..w {
            let p = positions
                .get(r * w + c)
                .copied()
                .unwrap_or_else(|| bounds.center());
            let norm = ((p - bounds.min) * inv_ext).clamp(Vec3::ZERO, Vec3::ONE);
            let qx = (norm.x * 65535.0).round() as u16;
            let qy = (norm.y * 65535.0).round() as u16;
            let qz = (norm.z * 65535.0).round() as u16;

            let hi_off = (r * tex_w + c) * 4;
            rgba[hi_off] = (qx >> 8) as u8;
            rgba[hi_off + 1] = (qy >> 8) as u8;
            rgba[hi_off + 2] = (qz >> 8) as u8;

            let lo_off = (r * tex_w + (w + c)) * 4;
            rgba[lo_off] = (qx & 0xff) as u8;
            rgba[lo_off + 1] = (qy & 0xff) as u8;
            rgba[lo_off + 2] = (qz & 0xff) as u8;
        }
    }

    Texture2D::from_linear_rgba8((tex_w) as u32, h as u32, rgba)
        .with_filter(TextureFilter::Nearest)
        .with_wrap(TextureWrap::ClampToEdge)
}

/// Unpacks a dual-tile `(2 * cols) × rows` 16-bit linear VAT [`Texture2D`] back into `cols × rows`
/// 3D positions using the exact GPU `vs_main` reconstruction formula.
///
/// Returns `false` if `texture` does not have dimensions `(2 * cols) × rows`.
pub fn unpack_vat_position_texture(
    texture: &Texture2D,
    cols: u32,
    rows: u32,
    bounds: Aabb,
    out: &mut Vec<Vec3>,
) -> bool {
    out.clear();
    if cols < 2 || rows < 2 || texture.width() != cols * 2 || texture.height() != rows {
        return false;
    }
    if !texture.has_pixels() {
        return false;
    }
    let w = cols as usize;
    let h = rows as usize;
    let tex_w = w * 2;
    let bytes = texture.rgba();
    let ext = bounds.size();
    out.reserve(w * h);

    for r in 0..h {
        for c in 0..w {
            let hi_off = (r * tex_w + c) * 4;
            let lo_off = (r * tex_w + (w + c)) * 4;
            let hi = Vec3::new(
                f32::from(bytes[hi_off]) / 255.0,
                f32::from(bytes[hi_off + 1]) / 255.0,
                f32::from(bytes[hi_off + 2]) / 255.0,
            );
            let lo = Vec3::new(
                f32::from(bytes[lo_off]) / 255.0,
                f32::from(bytes[lo_off + 1]) / 255.0,
                f32::from(bytes[lo_off + 2]) / 255.0,
            );
            let norm = (hi * 65280.0 + lo * 255.0) * (1.0 / 65535.0);
            out.push(bounds.min + norm * ext);
        }
    }
    true
}

fn pack_normalized_planes_vat_rgba8_into(
    cols: u32,
    rows: u32,
    norm_planes: &[Vec<f32>; 3],
    rgba: &mut Vec<u8>,
) -> (u32, u32) {
    let w = cols as usize;
    let h = rows as usize;
    let tex_w = w * 2;
    let byte_len = tex_w * h * 4;
    if rgba.len() != byte_len {
        rgba.resize(byte_len, 255);
    }

    for r in 0..h {
        for c in 0..w {
            let idx = r * w + c;
            let qx = (norm_planes[0][idx].clamp(0.0, 1.0) * 65535.0).round() as u16;
            let qy = (norm_planes[1][idx].clamp(0.0, 1.0) * 65535.0).round() as u16;
            let qz = (norm_planes[2][idx].clamp(0.0, 1.0) * 65535.0).round() as u16;

            let hi_off = (r * tex_w + c) * 4;
            rgba[hi_off] = (qx >> 8) as u8;
            rgba[hi_off + 1] = (qy >> 8) as u8;
            rgba[hi_off + 2] = (qz >> 8) as u8;
            rgba[hi_off + 3] = 255;

            let lo_off = (r * tex_w + (w + c)) * 4;
            rgba[lo_off] = (qx & 0xff) as u8;
            rgba[lo_off + 1] = (qy & 0xff) as u8;
            rgba[lo_off + 2] = (qz & 0xff) as u8;
            rgba[lo_off + 3] = 255;
        }
    }

    (tex_w as u32, h as u32)
}

/// Builds a subdivided `(u, v)` carrier [`MeshData`] over a `cols × rows` control grid with
/// `subdivision` (`1..=4`) sub-cells per control cell and counter-clockwise outward winding
/// aligned with `normalize(cross(∂P/∂v, ∂P/∂u))`.
pub fn vat_carrier_mesh(cols: u32, rows: u32, subdivision: u32) -> MeshData {
    let c_ctrl = cols.max(2);
    let r_ctrl = rows.max(2);
    let mut subdiv = subdivision.clamp(1, 4);
    while subdiv > 1 {
        let sc = u64::from(c_ctrl - 1) * u64::from(subdiv) + 1;
        let sr = u64::from(r_ctrl - 1) * u64::from(subdiv) + 1;
        if sc * sr <= u64::from(u16::MAX) + 1 {
            break;
        }
        subdiv -= 1;
    }

    let sub_cols = ((c_ctrl - 1) * subdiv + 1) as usize;
    let sub_rows = ((r_ctrl - 1) * subdiv + 1) as usize;
    let inv_u = 1.0 / (sub_cols - 1) as f32;
    let inv_v = 1.0 / (sub_rows - 1) as f32;

    let mut vertices = Vec::with_capacity(sub_cols * sub_rows);
    for r in 0..sub_rows {
        let v = r as f32 * inv_v;
        for c in 0..sub_cols {
            let u = c as f32 * inv_u;
            vertices.push(Vertex::new(
                [u - 0.5, 0.5 - v, 0.0],
                [0.0, 0.0, 1.0],
                [u, v],
            ));
        }
    }

    let quad_count = (sub_cols - 1) * (sub_rows - 1);
    let mut indices = Vec::with_capacity(quad_count * 6);
    for r in 0..(sub_rows - 1) {
        for c in 0..(sub_cols - 1) {
            let i00 = (r * sub_cols + c) as u16;
            let i10 = i00 + 1;
            let i01 = ((r + 1) * sub_cols + c) as u16;
            let i11 = i01 + 1;
            indices.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
        }
    }
    MeshData::new(vertices, indices)
}

/// Materializes a deformed `cols × rows` [`MeshData`] from control-grid `positions` (`len == cols * rows`)
/// for exact CPU raycast picking and bounding queries.
pub(crate) fn control_grid_mesh_data(cols: u32, rows: u32, positions: &[Vec3]) -> Option<MeshData> {
    let w = cols as usize;
    let h = rows as usize;
    if w < 2 || h < 2 || positions.len() != w * h || w * h > usize::from(u16::MAX) + 1 {
        return None;
    }
    let inv_u = 1.0 / (w - 1) as f32;
    let inv_v = 1.0 / (h - 1) as f32;
    let mut vertices = Vec::with_capacity(w * h);
    for r in 0..h {
        let v = r as f32 * inv_v;
        let r_prev = r.saturating_sub(1);
        let r_next = (r + 1).min(h - 1);
        for c in 0..w {
            let u = c as f32 * inv_u;
            let c_prev = c.saturating_sub(1);
            let c_next = (c + 1).min(w - 1);
            let dp_du = positions[r * w + c_next] - positions[r * w + c_prev];
            let dp_dv = positions[r_next * w + c] - positions[r_prev * w + c];
            let n = dp_dv.cross(dp_du).normalize_or(Vec3::Z);
            vertices.push(Vertex::new(
                positions[r * w + c].to_array(),
                n.to_array(),
                [u, v],
            ));
        }
    }
    let mut indices = Vec::with_capacity((w - 1) * (h - 1) * 6);
    for r in 0..(h - 1) {
        for c in 0..(w - 1) {
            let i00 = (r * w + c) as u16;
            let i10 = i00 + 1;
            let i01 = ((r + 1) * w + c) as u16;
            let i11 = i01 + 1;
            indices.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
        }
    }
    Some(MeshData::new(vertices, indices))
}

#[inline]
fn quantize_i16(val: f32, step: f32) -> i16 {
    if !val.is_finite() || step <= 0.0 {
        return 0;
    }
    (val / step)
        .round()
        .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16
}

#[inline]
fn sanitize_cutoff(frequency_cutoff: f32) -> f32 {
    if frequency_cutoff.is_finite() {
        frequency_cutoff.clamp(0.0, 1.0)
    } else {
        1.0
    }
}

fn collect_sparse(dense: &[f32]) -> SparseChannel {
    let mut out = Vec::new();
    for (i, &v) in dense.iter().enumerate() {
        if v != 0.0 {
            out.push((i as u32, v));
        }
    }
    out.into_boxed_slice()
}

fn heatmap_srgb(t: f32) -> [u8; 4] {
    const STOPS: [(f32, [f32; 3]); 5] = [
        (0.00, [14.0, 17.0, 34.0]),
        (0.30, [91.0, 33.0, 182.0]),
        (0.60, [217.0, 70.0, 79.0]),
        (0.84, [245.0, 158.0, 11.0]),
        (1.00, [254.0, 243.0, 168.0]),
    ];
    let x = t.clamp(0.0, 1.0);
    for pair in STOPS.windows(2) {
        let (t0, c0) = pair[0];
        let (t1, c1) = pair[1];
        if x <= t1 {
            let a = ((x - t0) / (t1 - t0).max(1e-6)).clamp(0.0, 1.0);
            return [
                (c0[0] + (c1[0] - c0[0]) * a).round() as u8,
                (c0[1] + (c1[1] - c0[1]) * a).round() as u8,
                (c0[2] + (c1[2] - c0[2]) * a).round() as u8,
                255,
            ];
        }
    }
    [254, 243, 168, 255]
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;

    use super::*;
    use crate::math::hash;

    fn synthetic_traveling_cloth(cols: u32, rows: u32, frames: usize, fps: f32) -> Vec<Vec<Vec3>> {
        let mut out = Vec::with_capacity(frames);
        let w_m = 1.45_f32;
        let h_m = 0.96_f32;
        for f in 0..frames {
            let t = f as f32 / fps;
            let phase = TAU * (f as f32 / frames as f32);
            let mut grid = Vec::with_capacity((cols * rows) as usize);
            for r in 0..rows {
                let v = r as f32 / (rows - 1) as f32;
                for c in 0..cols {
                    let u = c as f32 / (cols - 1) as f32;
                    let pin_env = u.powf(1.15);
                    let z = pin_env
                        * (0.18 * (u * 5.2 - phase * 2.0).sin() * (v * 2.4 + 0.4).cos()
                            + 0.07 * (u * 9.5 - phase * 3.0 + v * 3.1).sin());
                    let sag = -0.06 * pin_env * (4.0 * u * (1.0 - 0.45 * u));
                    let flutter_y = 0.025 * pin_env * (phase * 2.0 - u * 4.0).cos() * (v - 0.5);
                    let x = u * w_m - 0.015 * z * z;
                    let y = (0.5 - v) * h_m + sag + flutter_y;
                    let _ = t;
                    grid.push(Vec3::new(x, y, z));
                }
            }
            out.push(grid);
        }
        out
    }

    #[test]
    fn orthonormal_2d_dct_and_idct_roundtrip_within_1e_5_across_arbitrary_grids() {
        for (cols, rows) in [(2_u32, 2_u32), (8, 8), (13, 7), (23, 17), (48, 32)] {
            let n = (cols * rows) as usize;
            let signal: Vec<f32> = (0..n)
                .map(|i| hash(i as i32, (cols * 97 + rows) as i32) * 2.0 - 1.0)
                .collect();
            let mut dct = Vec::new();
            let mut recon = Vec::new();
            dct2_orthonormal(cols, rows, &signal, &mut dct);
            idct2_orthonormal(cols, rows, &dct, &mut recon);

            // Verify Parseval energy conservation and pointwise reconstruction < 1e-5.
            let e_spatial: f32 = signal.iter().map(|x| x * x).sum();
            let e_dct: f32 = dct.iter().map(|x| x * x).sum();
            assert!(
                (e_spatial - e_dct).abs() <= 1e-3 * e_spatial.max(1.0),
                "Parseval mismatch on {cols}×{rows}: spatial={e_spatial}, dct={e_dct}"
            );
            let max_err = signal
                .iter()
                .zip(&recon)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err < 1e-5,
                "2D DCT/IDCT max error {max_err} >= 1e-5 on {cols}×{rows}"
            );
        }
    }

    #[test]
    fn closed_loop_dpcm_prevents_temporal_drift_and_achieves_high_compression() {
        let (cols, rows, frame_count, fps) = (48_u32, 32_u32, 150_usize, 60.0_f32);
        let frames = synthetic_traveling_cloth(cols, rows, frame_count, fps);
        // Set keyframe_interval = 1000 so frames 1..150 are 149 consecutive P-frames!
        let cfg = GeometryVideoConfig::new()
            .with_fps(fps)
            .with_keyframe_interval(1000)
            .with_quant_step(1.0 / 2048.0);
        let video = GeometryVideo::encode(cols, rows, &frames, cfg).expect("encode succeeds");

        let ratio = video.compression_ratio();
        let zero_ratio = video.zero_coefficient_ratio();
        assert!(
            ratio > 70.0,
            "expected > 70x compression ratio on smooth cloth waves, got {ratio:.2}x ({} B -> {} B)",
            video.raw_fp32_bytes(),
            video.compressed_bytes()
        );
        assert!(
            zero_ratio > 0.94,
            "expected > 94% zeroed DCT coefficients, got {:.2}%",
            zero_ratio * 100.0
        );

        let diag = video.bounds().size().length().max(1e-5);
        let mut decoded = Vec::new();
        let mut rmse_first_p = 0.0_f32;
        let mut rmse_last_p = 0.0_f32;

        for fi in [1_usize, 30, 90, 149] {
            video.decode_positions(fi as f32 / fps, 1.0, &mut decoded);
            let mse: f32 = frames[fi]
                .iter()
                .zip(&decoded)
                .map(|(a, b)| (*a - *b).length_squared())
                .sum::<f32>()
                / (frames[fi].len() as f32);
            let rel_rmse = mse.sqrt() / diag;
            assert!(
                rel_rmse < 0.01,
                "frame {fi} bounding-box RMSE {:.4}% >= 1%",
                rel_rmse * 100.0
            );
            if fi == 1 {
                rmse_first_p = rel_rmse;
            }
            if fi == 149 {
                rmse_last_p = rel_rmse;
            }
        }
        // Closed-loop DPCM guarantees frame 149 (after 149 consecutive P-frames with zero I-frame
        // resets!) has the same quantization-floor RMSE as frame 1 without cumulative drift.
        assert!(
            rmse_last_p <= rmse_first_p * 1.5 + 0.001,
            "temporal DPCM drifted from frame 1 ({rmse_first_p}) to frame 149 ({rmse_last_p})"
        );

        // Lower spatial frequency cutoff retains fewer modes and smooths high-frequency detail.
        let mut low_cut = Vec::new();
        video.decode_positions(0.35, 0.06, &mut low_cut);
        video.decode_positions(0.35, 1.0, &mut decoded);
        assert!(video.active_mode_count(0.06) < video.active_mode_count(1.0));
        let diff_max = low_cut
            .iter()
            .zip(&decoded)
            .map(|(a, b)| (*a - *b).length())
            .fold(0.0_f32, f32::max);
        assert!(
            diff_max > 1e-3,
            "low frequency cutoff must filter fine modes"
        );
    }

    #[test]
    fn rgv_binary_roundtrip_is_bit_exact_and_rejects_corrupted_or_truncated_streams() {
        let frames = synthetic_traveling_cloth(16, 12, 36, 30.0);
        let video =
            GeometryVideo::encode(16, 12, &frames, GeometryVideoConfig::new().with_fps(30.0))
                .expect("encode");
        let bytes = video.to_bytes();
        let restored = GeometryVideo::from_bytes(&bytes).expect("from_bytes round-trip");
        assert_eq!(video, restored);
        assert_eq!(restored.to_bytes(), bytes);

        let mut pos_a = Vec::new();
        let mut pos_b = Vec::new();
        video.decode_positions(0.42, 0.75, &mut pos_a);
        restored.decode_positions(0.42, 0.75, &mut pos_b);
        assert_eq!(pos_a, pos_b);

        // Every truncated prefix must fail cleanly with Err and zero panics.
        for cut in [
            0,
            3,
            12,
            rgv::RGV_HEADER_BYTES - 1,
            rgv::RGV_HEADER_BYTES,
            bytes.len() - 1,
        ] {
            let _err = GeometryVideo::from_bytes(&bytes[..cut]).unwrap_err();
        }

        // Trailing byte rejection.
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(matches!(
            GeometryVideo::from_bytes(&trailing),
            Err(GeometryVideoError::TrailingBytes(1))
        ));

        // Bad magic and bad version.
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert_eq!(
            GeometryVideo::from_bytes(&bad_magic),
            Err(GeometryVideoError::InvalidMagic)
        );
        let mut bad_ver = bytes.clone();
        bad_ver[4] = 99;
        assert_eq!(
            GeometryVideo::from_bytes(&bad_ver),
            Err(GeometryVideoError::UnsupportedVersion(99))
        );

        // Frame 0 P-frame rejection & crafted huge frame_count OOM guard.
        let mut p_first = bytes.clone();
        p_first[rgv::RGV_HEADER_BYTES] = 1;
        let _err = GeometryVideo::from_bytes(&p_first).unwrap_err();

        let mut huge_frames = bytes.clone();
        huge_frames[10..14].copy_from_slice(&50_000_u32.to_le_bytes());
        let _err = GeometryVideo::from_bytes(&huge_frames).unwrap_err();
    }

    #[test]
    fn dual_tile_16bit_vat_texture_pack_and_unpack_stays_within_1_over_65535() {
        let (cols, rows) = (24_u32, 16_u32);
        let bounds = Aabb::new(Vec3::new(-1.2, -0.8, -0.4), Vec3::new(1.5, 0.9, 0.6));
        let ext = bounds.size();
        let positions: Vec<Vec3> = (0..(cols * rows))
            .map(|i| {
                let nx = hash(i as i32, 1);
                let ny = hash(i as i32, 2);
                let nz = hash(i as i32, 3);
                bounds.min + Vec3::new(nx, ny, nz) * ext
            })
            .collect();

        let tex = pack_vat_position_texture(cols, rows, bounds, &positions);
        assert_eq!((tex.width(), tex.height()), (cols * 2, rows));
        assert!(!tex.srgb());
        assert_eq!(tex.filter(), TextureFilter::Nearest);
        assert_eq!(tex.wrap(), TextureWrap::ClampToEdge);

        let mut unpacked = Vec::new();
        assert!(unpack_vat_position_texture(
            &tex,
            cols,
            rows,
            bounds,
            &mut unpacked
        ));
        assert_eq!(unpacked.len(), positions.len());

        let tol = 1.0 / 65535.0 + 1e-6;
        for (orig, dec) in positions.iter().zip(&unpacked) {
            let norm_err = ((*orig - *dec) / ext).abs();
            assert!(
                norm_err.max_element() <= tol,
                "normalized axis error {norm_err:?} exceeded 1/65535 ({tol})"
            );
        }

        // Also verify degenerate flat Z=0 sheet pads bounds safely without NaNs + preview textures.
        let flat_frame: Vec<Vec3> = (0..16)
            .map(|i| Vec3::new((i % 4) as f32, (i / 4) as f32, 0.0))
            .collect();
        let flat_vid =
            GeometryVideo::encode(4, 4, &[flat_frame], GeometryVideoConfig::new()).expect("flat");
        let vat_tex = flat_vid.decode_vat_texture(0.0, 1.0);
        let rgb_tex = flat_vid.decode_rgb_preview_texture(0.0, 1.0);
        let spec_tex = flat_vid.decode_spectrum_texture(0, 0.5);
        assert_eq!((vat_tex.width(), vat_tex.height()), (8, 4));
        assert_eq!((rgb_tex.width(), rgb_tex.height()), (4, 4));
        assert_eq!((spec_tex.width(), spec_tex.height()), (4, 4));

        let carrier = vat_carrier_mesh(4, 4, 2);
        assert_eq!(carrier.vertices.len(), 7 * 7);
        assert_eq!(carrier.triangle_count(), 6 * 6 * 2);
    }

    #[test]
    fn decode_vat_rgba8_into_matches_decode_vat_texture_and_reuses_buffers() {
        let frames = synthetic_traveling_cloth(12, 8, 10, 30.0);
        let vid = GeometryVideo::encode(12, 8, &frames, GeometryVideoConfig::new().with_fps(30.0))
            .expect("encode");
        let mut scratch = GeometryVideoDecodeScratch::new();
        let mut rgba = Vec::new();

        let expected0 = vid.decode_vat_texture(0.05, 1.0);
        let (w0, h0) = vid.decode_vat_rgba8_into(0.05, 1.0, &mut scratch, &mut rgba);
        assert_eq!((w0, h0), (expected0.width(), expected0.height()));
        assert_eq!(rgba.as_slice(), expected0.rgba());

        let rgba_cap = rgba.capacity();
        let dct_cap = scratch.dct_dense.capacity();

        // Subsequent decodes reuse the exact same heap allocations without reallocating.
        let expected1 = vid.decode_vat_texture(0.18, 0.6);
        let (w1, h1) = vid.decode_vat_rgba8_into(0.18, 0.6, &mut scratch, &mut rgba);
        assert_eq!((w1, h1), (expected1.width(), expected1.height()));
        assert_eq!(rgba.as_slice(), expected1.rgba());
        assert_eq!(rgba.capacity(), rgba_cap);
        assert_eq!(scratch.dct_dense.capacity(), dct_cap);
    }
}
