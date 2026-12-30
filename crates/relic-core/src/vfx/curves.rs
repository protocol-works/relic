//! Keyframed over-lifetime curves, blend/alignment enums, and sprite-sheet flipbook descriptors
//! for [`crate::vfx::VfxEmitter`].

use crate::color::{hex_rgb, srgb_to_linear};

/// Maximum number of inline keyframes stored in a [`VfxColorCurve`] or [`VfxSizeCurve`]
/// (zero heap allocations).
pub const MAX_VFX_CURVE_KEYS: usize = 8;

/// Surface blending mode for particles rendered by a [`crate::vfx::VfxEmitter`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum VfxBlendMode {
    /// Standard translucent over-blending (`src * src_alpha + dst * (1 - src_alpha)`).
    #[default]
    Alpha,
    /// Energy-accumulating glow (`src * src_alpha + dst`), suited for sparks, plasma, and embers.
    Additive,
    /// Premultiplied alpha (`src + dst * (1 - src_alpha)`), enabling a single sprite sheet to
    /// transition seamlessly from additive fire (`alpha = 0, rgb > 0`) to occluding dark smoke.
    Premultiplied,
}

/// Billboard orientation mode for particles rendered by a [`crate::vfx::VfxEmitter`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum VfxAlignment {
    /// Full spherical camera-plane alignment with 2D screen-plane roll rotation.
    #[default]
    CameraFacing,
    /// Aligned and elongated along the particle's camera-plane projected velocity vector according
    /// to [`crate::vfx::VfxConfig::velocity_stretch`] and
    /// [`crate::vfx::VfxConfig::max_velocity_stretch`], falling back smoothly to camera-facing at
    /// rest.
    VelocityStretched,
}

/// Sprite-sheet grid layout and playback configuration for flipbook VFX animations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlipbookAtlas {
    /// Number of horizontal columns in the sprite sheet (`>= 1`).
    pub cols: u32,
    /// Number of vertical rows in the sprite sheet (`>= 1`).
    pub rows: u32,
    /// Total active frames in row-major order (`1..=cols * rows`).
    pub frame_count: u32,
    /// Playback rate in frames per second (`<= 0.0` maps `0..frame_count - 1` across normalized
    /// particle lifetime `0.0..=1.0`; `> 0.0` advances at fixed `fps`).
    pub fps: f32,
    /// Wraps playback modulo [`Self::frame_count`] instead of clamping at the final frame.
    pub looping: bool,
    /// Smoothly cross-fades between `floor(frame)` and `ceil(frame)` in the fragment shader
    /// (default `true`).
    pub cross_fade: bool,
}

impl Default for FlipbookAtlas {
    fn default() -> Self {
        Self::single()
    }
}

impl FlipbookAtlas {
    /// Creates a `cols × rows` flipbook sprite sheet advancing from frame `0` to
    /// `cols * rows - 1` over each particle's lifetime with smooth frame cross-fading enabled.
    #[inline]
    pub const fn new(cols: u32, rows: u32) -> Self {
        let c = if cols > 0 { cols } else { 1 };
        let r = if rows > 0 { rows } else { 1 };
        Self {
            cols: c,
            rows: r,
            frame_count: c.saturating_mul(r),
            fps: 0.0,
            looping: false,
            cross_fade: c.saturating_mul(r) > 1,
        }
    }

    /// Single-frame (`1 × 1`) non-animated texture layout.
    #[inline]
    pub const fn single() -> Self {
        Self {
            cols: 1,
            rows: 1,
            frame_count: 1,
            fps: 0.0,
            looping: false,
            cross_fade: false,
        }
    }

    /// Restricts active playback to the first `frame_count` cells (`1..=cols * rows`).
    #[inline]
    #[must_use]
    pub const fn with_frame_count(mut self, frame_count: u32) -> Self {
        let max_frames = self.sanitized_cols().saturating_mul(self.sanitized_rows());
        let clamped = if frame_count < 1 {
            1
        } else if frame_count > max_frames {
            max_frames
        } else {
            frame_count
        };
        self.frame_count = clamped;
        self
    }

    /// Sets fixed playback speed in frames per second (`0.0` restores over-lifetime progression).
    #[inline]
    #[must_use]
    pub const fn with_fps(mut self, fps: f32) -> Self {
        self.fps = if fps > 0.0 { fps } else { 0.0 };
        self
    }

    /// Enables or disables cyclic frame wrapping.
    #[inline]
    #[must_use]
    pub const fn with_looping(mut self, looping: bool) -> Self {
        self.looping = looping;
        self
    }

    /// Enables or disables smooth sub-frame cross-fading between `floor(f)` and `ceil(f)`.
    #[inline]
    #[must_use]
    pub const fn with_cross_fade(mut self, cross_fade: bool) -> Self {
        self.cross_fade = cross_fade;
        self
    }

    /// Sanitized column count (`>= 1`).
    #[inline]
    pub const fn sanitized_cols(&self) -> u32 {
        if self.cols > 0 { self.cols } else { 1 }
    }

    /// Sanitized row count (`>= 1`).
    #[inline]
    pub const fn sanitized_rows(&self) -> u32 {
        if self.rows > 0 { self.rows } else { 1 }
    }

    /// Sanitized total active frame count (`1..=cols * rows`).
    #[inline]
    pub const fn sanitized_frame_count(&self) -> u32 {
        let cap = self.sanitized_cols().saturating_mul(self.sanitized_rows());
        if self.frame_count < 1 {
            1
        } else if self.frame_count > cap {
            cap
        } else {
            self.frame_count
        }
    }

    /// Evaluates the continuous flipbook frame coordinate at elapsed `age` and total `lifetime`.
    #[inline]
    pub fn evaluate_frame(&self, age: f32, lifetime: f32) -> f32 {
        let total = self.sanitized_frame_count();
        if total <= 1 {
            return 0.0;
        }
        let total_f = total as f32;
        let safe_age = if age.is_finite() { age.max(0.0) } else { 0.0 };
        if self.fps.is_finite() && self.fps > 0.0 {
            let raw = safe_age * self.fps;
            if self.looping {
                raw.rem_euclid(total_f)
            } else {
                raw.clamp(0.0, total_f - 1.0)
            }
        } else {
            let norm = if lifetime.is_finite() && lifetime > 1e-6 {
                (safe_age / lifetime).clamp(0.0, 1.0)
            } else {
                1.0
            };
            if self.looping {
                (norm * total_f).rem_euclid(total_f)
            } else {
                (norm * (total_f - 1.0)).clamp(0.0, total_f - 1.0)
            }
        }
    }

    /// Decomposes a continuous `frame` coordinate into `(frame_a, frame_b, blend)` representing
    /// `floor(frame)`, `ceil(frame)` (wrapping when [`Self::looping`] is `true`), and the
    /// cross-fade factor in `0.0..=1.0`.
    #[inline]
    pub fn frame_pair(&self, frame: f32) -> (u32, u32, f32) {
        let total = self.sanitized_frame_count();
        if total <= 1 || !frame.is_finite() {
            return (0, 0, 0.0);
        }
        if self.looping {
            let wrapped = frame.rem_euclid(total as f32);
            let a = (wrapped.floor() as u32).min(total - 1);
            let b = (a + 1) % total;
            let blend = if self.cross_fade {
                (wrapped - a as f32).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (a, b, blend)
        } else {
            let clamped = frame.clamp(0.0, (total - 1) as f32);
            let a = (clamped.floor() as u32).min(total - 1);
            let b = (clamped.ceil() as u32).min(total - 1);
            let blend = if self.cross_fade && a != b {
                (clamped - a as f32).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (a, b, blend)
        }
    }

    /// Computes the row-major UV sub-rectangle `[u0, v0, u1, v1]` for `frame_index`.
    #[inline]
    pub fn frame_uv_rect(&self, frame_index: u32) -> [f32; 4] {
        let cols = self.sanitized_cols();
        let rows = self.sanitized_rows();
        let total = cols.saturating_mul(rows);
        let idx = frame_index.min(total.saturating_sub(1));
        let col = idx % cols;
        let row = idx / cols;
        let inv_c = 1.0 / cols as f32;
        let inv_r = 1.0 / rows as f32;
        let u0 = col as f32 * inv_c;
        let v0 = row as f32 * inv_r;
        [u0, v0, u0 + inv_c, v0 + inv_r]
    }
}

/// Allocation-free piecewise-linear **linear** RGBA color and opacity curve over normalized
/// particle age `0.0..=1.0` (up to [`MAX_VFX_CURVE_KEYS`] keyframes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VfxColorCurve {
    keys: [(f32, [f32; 4]); MAX_VFX_CURVE_KEYS],
    len: usize,
}

impl Default for VfxColorCurve {
    fn default() -> Self {
        Self::linear([1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 0.0])
    }
}

impl VfxColorCurve {
    /// Constant **linear** RGBA color and opacity across the particle's lifetime.
    #[inline]
    pub const fn constant(linear_rgba: [f32; 4]) -> Self {
        Self {
            keys: [(0.0, linear_rgba); MAX_VFX_CURVE_KEYS],
            len: 1,
        }
    }

    /// Constant color decoded from an sRGB `0xRRGGBB` hex literal and `opacity`.
    #[inline]
    pub fn constant_hex(hex_srgb: u32, opacity: f32) -> Self {
        let [r, g, b] = srgb_to_linear(hex_rgb(hex_srgb));
        Self::constant([r, g, b, opacity.clamp(0.0, 1.0)])
    }

    /// Two-point linear ramp from `start_rgba` (`t = 0.0`) to `end_rgba` (`t = 1.0`).
    #[inline]
    pub const fn linear(start_rgba: [f32; 4], end_rgba: [f32; 4]) -> Self {
        let mut keys = [(0.0, start_rgba); MAX_VFX_CURVE_KEYS];
        keys[1] = (1.0, end_rgba);
        Self { keys, len: 2 }
    }

    /// Two-point linear ramp decoded from sRGB `0xRRGGBB` hex literals and opacities.
    #[inline]
    pub fn from_hex_fade(
        start_hex: u32,
        start_opacity: f32,
        end_hex: u32,
        end_opacity: f32,
    ) -> Self {
        let [sr, sg, sb] = srgb_to_linear(hex_rgb(start_hex));
        let [er, eg, eb] = srgb_to_linear(hex_rgb(end_hex));
        Self::linear(
            [sr, sg, sb, start_opacity.clamp(0.0, 1.0)],
            [er, eg, eb, end_opacity.clamp(0.0, 1.0)],
        )
    }

    /// Builds a curve from `(t, linear_rgba)` keyframes, sorting by `t` in `0.0..=1.0` and
    /// retaining up to [`MAX_VFX_CURVE_KEYS`] stops.
    pub fn from_keys(input: &[(f32, [f32; 4])]) -> Self {
        if input.is_empty() {
            return Self::default();
        }
        let mut curve = Self {
            keys: [(0.0, [1.0; 4]); MAX_VFX_CURVE_KEYS],
            len: 0,
        };
        for &(t, rgba) in input.iter().take(MAX_VFX_CURVE_KEYS) {
            curve.insert_key(t, rgba);
        }
        curve
    }

    /// Preset soft volumetric smoke/steam opacity envelope (smooth fade-in, billowy mid-life,
    /// gentle dissipate to zero).
    pub fn smoke_puff() -> Self {
        let [r, g, b] = srgb_to_linear(hex_rgb(0xd8dde6));
        Self::from_keys(&[
            (0.0, [r, g, b, 0.0]),
            (0.14, [r, g, b, 0.58]),
            (0.55, [r * 0.88, g * 0.88, b * 0.90, 0.42]),
            (1.0, [r * 0.72, g * 0.72, b * 0.75, 0.0]),
        ])
    }

    /// Preset HDR blackbody spark / ember cooling ramp (white-hot core → amber → deep red → fade).
    pub fn fire_ember() -> Self {
        Self::from_keys(&[
            (0.0, [4.2, 2.9, 1.1, 1.0]),
            (0.25, [3.0, 1.15, 0.18, 0.95]),
            (0.65, [1.35, 0.24, 0.03, 0.65]),
            (1.0, [0.25, 0.02, 0.0, 0.0]),
        ])
    }

    /// Inserts or replaces a **linear** RGBA keyframe at normalized age `t` (`0.0..=1.0`).
    #[must_use]
    pub fn with_key(mut self, t: f32, linear_rgba: [f32; 4]) -> Self {
        self.insert_key(t, linear_rgba);
        self
    }

    /// Inserts or replaces an sRGB `0xRRGGBB` + `opacity` keyframe at normalized age `t`.
    #[must_use]
    pub fn with_key_hex(self, t: f32, hex_srgb: u32, opacity: f32) -> Self {
        let [r, g, b] = srgb_to_linear(hex_rgb(hex_srgb));
        self.with_key(t, [r, g, b, opacity.clamp(0.0, 1.0)])
    }

    fn insert_key(&mut self, t: f32, rgba: [f32; 4]) {
        let tc = if t.is_finite() {
            t.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let clean = [
            if rgba[0].is_finite() {
                rgba[0].max(0.0)
            } else {
                0.0
            },
            if rgba[1].is_finite() {
                rgba[1].max(0.0)
            } else {
                0.0
            },
            if rgba[2].is_finite() {
                rgba[2].max(0.0)
            } else {
                0.0
            },
            if rgba[3].is_finite() {
                rgba[3].clamp(0.0, 1.0)
            } else {
                0.0
            },
        ];
        for i in 0..self.len {
            if (self.keys[i].0 - tc).abs() <= 1e-5 {
                self.keys[i] = (tc, clean);
                return;
            }
        }
        if self.len >= MAX_VFX_CURVE_KEYS {
            self.keys[MAX_VFX_CURVE_KEYS - 1] = (tc, clean);
        } else {
            self.keys[self.len] = (tc, clean);
            self.len += 1;
        }
        self.keys[..self.len].sort_by(|a, b| a.0.total_cmp(&b.0));
    }

    /// Active sorted `(t, linear_rgba)` keyframes.
    #[inline]
    pub fn keys(&self) -> &[(f32, [f32; 4])] {
        &self.keys[..self.len]
    }

    /// Evaluates the **linear** RGBA color and opacity at normalized age `t` (`0.0..=1.0`).
    #[inline]
    pub fn sample(&self, t: f32) -> [f32; 4] {
        if self.len == 0 {
            return [1.0; 4];
        }
        let tc = if t.is_finite() {
            t.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if self.len == 1 || tc <= self.keys[0].0 {
            return self.keys[0].1;
        }
        let last = self.keys[self.len - 1];
        if tc >= last.0 {
            return last.1;
        }
        for i in 0..(self.len - 1) {
            let (t0, c0) = self.keys[i];
            let (t1, c1) = self.keys[i + 1];
            if tc <= t1 {
                let span = (t1 - t0).max(1e-6);
                let u = ((tc - t0) / span).clamp(0.0, 1.0);
                return [
                    c0[0] + (c1[0] - c0[0]) * u,
                    c0[1] + (c1[1] - c0[1]) * u,
                    c0[2] + (c1[2] - c0[2]) * u,
                    c0[3] + (c1[3] - c0[3]) * u,
                ];
            }
        }
        last.1
    }
}

/// Allocation-free piecewise-linear world-space size curve (in metres) over normalized particle
/// age `0.0..=1.0` (up to [`MAX_VFX_CURVE_KEYS`] keyframes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VfxSizeCurve {
    keys: [(f32, f32); MAX_VFX_CURVE_KEYS],
    len: usize,
}

impl Default for VfxSizeCurve {
    fn default() -> Self {
        Self::constant(0.25)
    }
}

impl VfxSizeCurve {
    /// Constant world-space billboard size in metres across the particle's lifetime.
    #[inline]
    pub const fn constant(size: f32) -> Self {
        let s = if size > 0.0 { size } else { 0.0 };
        Self {
            keys: [(0.0, s); MAX_VFX_CURVE_KEYS],
            len: 1,
        }
    }

    /// Two-point linear size ramp from `start_size` (`t = 0.0`) to `end_size` (`t = 1.0`).
    #[inline]
    pub const fn linear(start_size: f32, end_size: f32) -> Self {
        let s0 = if start_size > 0.0 { start_size } else { 0.0 };
        let s1 = if end_size > 0.0 { end_size } else { 0.0 };
        let mut keys = [(0.0, s0); MAX_VFX_CURVE_KEYS];
        keys[1] = (1.0, s1);
        Self { keys, len: 2 }
    }

    /// Three-point grow-peak-shrink envelope (`start` → `peak` at `peak_t` → `end`).
    pub fn bell(start: f32, peak_t: f32, peak: f32, end: f32) -> Self {
        Self::from_keys(&[(0.0, start), (peak_t.clamp(0.05, 0.95), peak), (1.0, end)])
    }

    /// Builds a size curve from `(t, size)` keyframes, sorting by `t` in `0.0..=1.0` and retaining
    /// up to [`MAX_VFX_CURVE_KEYS`] stops.
    pub fn from_keys(input: &[(f32, f32)]) -> Self {
        if input.is_empty() {
            return Self::default();
        }
        let mut curve = Self {
            keys: [(0.0, 0.25); MAX_VFX_CURVE_KEYS],
            len: 0,
        };
        for &(t, size) in input.iter().take(MAX_VFX_CURVE_KEYS) {
            curve.insert_key(t, size);
        }
        curve
    }

    /// Inserts or replaces a size keyframe (in metres) at normalized age `t` (`0.0..=1.0`).
    #[must_use]
    pub fn with_key(mut self, t: f32, size: f32) -> Self {
        self.insert_key(t, size);
        self
    }

    fn insert_key(&mut self, t: f32, size: f32) {
        let tc = if t.is_finite() {
            t.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let sc = if size.is_finite() { size.max(0.0) } else { 0.0 };
        for i in 0..self.len {
            if (self.keys[i].0 - tc).abs() <= 1e-5 {
                self.keys[i] = (tc, sc);
                return;
            }
        }
        if self.len >= MAX_VFX_CURVE_KEYS {
            self.keys[MAX_VFX_CURVE_KEYS - 1] = (tc, sc);
        } else {
            self.keys[self.len] = (tc, sc);
            self.len += 1;
        }
        self.keys[..self.len].sort_by(|a, b| a.0.total_cmp(&b.0));
    }

    /// Active sorted `(t, size)` keyframes.
    #[inline]
    pub fn keys(&self) -> &[(f32, f32)] {
        &self.keys[..self.len]
    }

    /// Evaluates world-space billboard size in metres at normalized age `t` (`0.0..=1.0`).
    #[inline]
    pub fn sample(&self, t: f32) -> f32 {
        if self.len == 0 {
            return 0.25;
        }
        let tc = if t.is_finite() {
            t.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if self.len == 1 || tc <= self.keys[0].0 {
            return self.keys[0].1;
        }
        let last = self.keys[self.len - 1];
        if tc >= last.0 {
            return last.1;
        }
        for i in 0..(self.len - 1) {
            let (t0, s0) = self.keys[i];
            let (t1, s1) = self.keys[i + 1];
            if tc <= t1 {
                let span = (t1 - t0).max(1e-6);
                let u = ((tc - t0) / span).clamp(0.0, 1.0);
                return s0 + (s1 - s0) * u;
            }
        }
        last.1
    }
}
