//! Temporal anti-aliasing settings ([`TaaConfig`]) and the CPU half of the technique: the Halton
//! sub-pixel jitter sequence, the matrix that reprojects a pixel into the previous frame, and the
//! [`TaaHistory`] state machine that decides how much history to keep and when accumulation has
//! converged.
//!
//! Every frame renders the scene with the projection shifted by a different sub-pixel offset and
//! blends the result into a history buffer reprojected from the previous frame, so edges, thin
//! geometry and specular highlights resolve to their supersampled average over the sequence.
//! While nothing moves the history converges after one pass through the sequence, and the stage
//! stops asking for frames.

use glam::{DMat4, Mat4, Vec2};
use relic_core::Camera;

/// Upper bound on [`TaaConfig::samples`].
pub const MAX_TAA_SAMPLES: u32 = 64;

/// The most frames TAA can take to settle from any state: a fresh pass of up to
/// [`MAX_TAA_SAMPLES`] frames, after the frame with an edit and the quiet frame that ends it.
/// A loop that draws until [`crate::EffectComposer::taa_settling`] turns `false` before a
/// capture needs no more.
pub const MAX_TAA_SETTLE_FRAMES: u32 = MAX_TAA_SAMPLES + 2;

/// Format of the TAA reactive mask that custom draws mark the pixels they cover in, so the
/// resolve takes the current frame there instead of blending in where they were: `R8Unorm`,
/// drawn `1×` with no depth attachment, coverage in red (blend with
/// `wgpu::BlendOperation::Max` to combine draws). See
/// [`crate::Renderer::encode_with_composer_and_reactive_draws`].
pub const TAA_REACTIVE_MASK_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

/// Temporal anti-aliasing settings for [`super::EffectComposer`]. Off by default.
///
/// While enabled, the scene is rendered with a sub-pixel jitter that changes every frame and the
/// frames are accumulated into a history buffer, replacing FXAA and SMAA. Accumulation needs
/// [`Self::samples`] frames to converge from a reset, and two more after an edit (see
/// [`MAX_TAA_SETTLE_FRAMES`]): [`super::EffectComposer::taa_settling`] reports when it still
/// wants frames, so a host that rests at idle stops drawing once the image has settled.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TaaConfig {
    /// Whether the scene is jittered and accumulated each frame.
    pub enabled: bool,
    /// Length of the Halton(2, 3) jitter sequence, clamped to `2..=`[`MAX_TAA_SAMPLES`]
    /// (default `16`): a view converges after that many still frames from a reset, and after an
    /// edit once the frame that ends it and that many more have been drawn. While
    /// [`Self::upscale`] renders below the output size the sequence is longer, up to
    /// [`MAX_TAA_SAMPLES`] ([`Self::sample_count_at`]).
    pub samples: u32,
    /// Share of the reprojected history kept per frame while the camera or objects move, in
    /// `0.0..=0.98` (default `0.9`). Higher is smoother but trails more behind fast motion.
    pub feedback: f32,
    /// Temporal upscaling (default `false`): when the scene renders below the output size (a
    /// render scale below `1`, see [`super::EffectComposer::set_render_scale`] and
    /// `ViewportPool::set_render_scale`), the resolve reconstructs the full output resolution
    /// from the jittered low-resolution frames instead of the image being filtered up
    /// afterwards. Needs TAA [`Self::enabled`]; without TAA, or at a render scale of `1`, it
    /// changes nothing. The jitter sequence is lengthened to cover the output pixels
    /// ([`Self::sample_count_at`]).
    pub upscale: bool,
}

impl Default for TaaConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

impl TaaConfig {
    /// Enabled TAA with a `16`-sample jitter sequence and `0.9` motion feedback.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: true,
            samples: 16,
            feedback: 0.9,
            upscale: false,
        }
    }

    /// Default settings with TAA disabled.
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self::new().with_enabled(false)
    }

    /// Enables or disables TAA.
    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the jitter sequence length (frames to converge).
    #[inline]
    #[must_use]
    pub const fn with_samples(mut self, samples: u32) -> Self {
        self.samples = samples;
        self
    }

    /// Sets the share of history kept per frame while things move.
    #[inline]
    #[must_use]
    pub const fn with_feedback(mut self, feedback: f32) -> Self {
        self.feedback = feedback;
        self
    }

    /// Turns temporal upscaling ([`Self::upscale`]) on or off.
    #[inline]
    #[must_use]
    pub const fn with_upscaling(mut self, upscale: bool) -> Self {
        self.upscale = upscale;
        self
    }

    /// Whether TAA is enabled with temporal upscaling ([`Self::upscale`]).
    #[inline]
    #[must_use]
    pub const fn upscales(&self) -> bool {
        self.enabled && self.upscale
    }

    /// The jitter sequence length actually used, clamped to `2..=`[`MAX_TAA_SAMPLES`].
    #[inline]
    #[must_use]
    pub fn sample_count(&self) -> u32 {
        self.samples.clamp(2, MAX_TAA_SAMPLES)
    }

    /// The jitter sequence length used when the scene renders at `area` times the output's
    /// pixel count (the render scale squared). Upscaling spreads one low-resolution pixel over
    /// `1 / area` output pixels, so the sequence is [`Self::samples`]` / area` long, giving every
    /// output pixel as many samples as at full resolution, up to [`MAX_TAA_SAMPLES`]. Without
    /// upscaling, or at full resolution, it is [`Self::sample_count`].
    #[must_use]
    pub fn sample_count_at(&self, area: f32) -> u32 {
        if !self.upscale || !(area > 0.0 && area < 1.0) {
            return self.sample_count();
        }
        let wanted = (self.sample_count() as f32 / area).ceil();
        (wanted.min(MAX_TAA_SAMPLES as f32) as u32).clamp(2, MAX_TAA_SAMPLES)
    }

    /// Blend weight of the current frame for a pixel in motion (`1 - feedback`). A feedback that
    /// is not a finite number falls back to the default.
    pub(super) fn motion_weight(&self) -> f32 {
        let feedback = if self.feedback.is_finite() {
            self.feedback
        } else {
            Self::new().feedback
        };
        1.0 - feedback.clamp(0.0, 0.98)
    }
}

/// Element `index` of the van der Corput / Halton low-discrepancy sequence in `base`, in
/// `0.0..1.0`.
#[must_use]
pub(crate) fn halton(mut index: u32, base: u32) -> f32 {
    let base = base.max(2);
    let inv_base = 1.0 / base as f32;
    let mut fraction = inv_base;
    let mut result = 0.0;
    while index > 0 {
        result += (index % base) as f32 * fraction;
        index /= base;
        fraction *= inv_base;
    }
    result
}

/// Sub-pixel jitter of frame `index` in a sequence of `samples`, in pixels within
/// `-0.5..0.5` on each axis (`+Y` down, like pixel rows): Halton(2, 3), starting at element `1`
/// so that no sample sits exactly on the pixel corner.
#[must_use]
pub(crate) fn taa_jitter_pixels(index: u32, samples: u32) -> Vec2 {
    let i = index % samples.max(1) + 1;
    Vec2::new(halton(i, 2) - 0.5, halton(i, 3) - 0.5)
}

/// [`taa_jitter_pixels`] converted to the normalized-device-coordinate offset that
/// [`Camera::with_jitter`] takes for a `width × height` target (`+Y` up).
#[must_use]
pub(crate) fn taa_jitter_ndc(index: u32, samples: u32, width: u32, height: u32) -> Vec2 {
    let px = taa_jitter_pixels(index, samples);
    Vec2::new(
        2.0 * px.x / width.max(1) as f32,
        -2.0 * px.y / height.max(1) as f32,
    )
}

/// Maps a pixel of the current frame, as `(ndc.x, ndc.y, depth, 1)` under the jittered
/// `jittered_view_proj`, to the clip-space position where the same surface point was in the
/// previous, unjittered `prev_view_proj`, shifted by this frame's `jitter` (NDC).
///
/// The shift accounts for the current pixel sampling the scene `jitter` away from its centre:
/// the history holds the unjittered image, so a still camera maps every pixel onto itself
/// whatever the jitter.
///
/// The product is formed in `f64`. Both matrices carry the eye's translation, which far from the
/// origin is large next to the near plane, and inverting the jittered one in `f32` rounds the
/// cancellation of that translation into an error that grows with the eye's distance from the
/// origin (most of a pixel at 200 m). In `f64` it cancels, and the result is close to the
/// identity for a still camera, so it rounds back to `f32` without that error.
#[must_use]
pub(crate) fn reprojection_matrix(
    jittered_view_proj: Mat4,
    prev_view_proj: Mat4,
    jitter: Vec2,
) -> Mat4 {
    let shift = DMat4::from_translation(jitter.as_dvec2().extend(0.0));
    (shift * prev_view_proj.as_dmat4() * jittered_view_proj.as_dmat4().inverse()).as_mat4()
}

/// Whether `current` is so far from `previous` that reprojection is meaningless and the history
/// must be dropped: a different projection kind or field of view, a turn of more than 30°, or a
/// jump of more than half the distance to the look-at target, all within one frame.
#[must_use]
pub(crate) fn is_camera_cut(previous: &Camera, current: &Camera) -> bool {
    use relic_core::Projection::{AsymmetricPerspective, Orthographic, Perspective};
    let lens_changed = match (previous.projection, current.projection) {
        (Perspective { fov_y_rad: a, .. }, Perspective { fov_y_rad: b, .. }) => {
            (a - b).abs() > 0.25 * a.abs().max(1e-4)
        }
        (AsymmetricPerspective { fov: a, .. }, AsymmetricPerspective { fov: b, .. }) => {
            let (av, bv) = (a.vertical_fov_rad(), b.vertical_fov_rad());
            let (ah, bh) = (a.horizontal_fov_rad(), b.horizontal_fov_rad());
            (av - bv).abs() > 0.25 * av.abs().max(1e-4)
                || (ah - bh).abs() > 0.25 * ah.abs().max(1e-4)
        }
        (Orthographic { half_height: a, .. }, Orthographic { half_height: b, .. }) => {
            (a - b).abs() > 0.25 * a.abs().max(1e-4)
        }
        _ => true,
    };
    let turned = previous.forward().dot(current.forward()) < 30_f32.to_radians().cos();
    let reach = (previous.target - previous.eye).length().max(1e-4);
    let jumped = previous.eye.distance(current.eye) > 0.5 * reach;
    lens_changed || turned || jumped || !current.eye.is_finite()
}

/// Accumulation phase of [`TaaHistory`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum TaaPhase {
    /// No usable history: the next frame replaces it outright.
    #[default]
    Empty,
    /// Jittered frames are being accumulated. `age` frames are in the history since it was last
    /// reset; `still` is the run of consecutive frames in which nothing moved.
    Accumulating {
        /// Frames blended into the history since it was last emptied.
        age: u32,
        /// Consecutive frames without camera or object motion.
        still: u32,
    },
    /// A full jitter sequence has been accumulated with nothing moving: no more frames needed.
    Converged {
        /// Frames blended into the history since it was last emptied.
        age: u32,
    },
    /// The scene's content changed in the last frame. The history is still reprojected and
    /// clipped while the change goes on, so the image stays anti-aliased, but it will not be
    /// kept: see [`Self::Restarting`].
    Changed {
        /// Frames blended into the history since it was last emptied.
        age: u32,
    },
    /// The first frame without a change after [`Self::Changed`] has been drawn, and the next
    /// frame starts the running average over at jitter sample `0`. The pass that follows is the
    /// same as a fresh one, so nothing of the content before the change survives it.
    Restarting {
        /// Frames blended into the history since it was last emptied.
        age: u32,
    },
    /// The fresh pass after [`Self::Restarting`], with nothing changed since it began. The
    /// history holds its running average of `age` frames; what is presented fades from the
    /// image shown when the pass began to that average ([`fade_share`]), so the restart does not
    /// pop to one raw aliased frame, and ends exactly on it.
    Fading {
        /// Frames in the fresh average, all of them still.
        age: u32,
    },
}

/// Share of the fresh running average in the presented image after `age` of `samples` frames
/// of a fading restart ([`TaaPhase::Fading`]); the rest is the image shown when the restart
/// began. Grows with the square of the samples taken, as the average's error falls about
/// inversely with them, so no frame of the fade shows more of the raw frames' aliasing than
/// the image it fades from; reaches exactly `1` on the last frame of the pass.
#[must_use]
pub(crate) fn fade_share(age: u32, samples: u32) -> f32 {
    let t = age as f32 / samples.max(1) as f32;
    (t * t).min(1.0)
}

/// What changed in one frame, as far as [`TaaHistory`] is concerned.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum TaaChange {
    /// Nothing moved or changed.
    #[default]
    None,
    /// The camera or an object with motion vectors moved: the history reprojects it.
    Motion,
    /// Content changed that motion vectors do not carry (a material, light, texture or
    /// environment edit, a mesh added or removed, unvectored motion): the history is stale.
    Content,
}

/// What one accumulated frame does with the history, from [`TaaHistory::advance`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TaaBlend {
    /// `true` on the first frame of a fading restart: the image presented so far is kept as the
    /// image the fade starts from, before this frame is resolved.
    pub(crate) capture: bool,
    /// `true` when a change ends a fade early: the image presented so far, rather than the
    /// fresh average, becomes the history this frame blends into, so the change does not pop.
    pub(crate) adopt: bool,
    /// Share of the history in the presented image; the rest is the captured image (`1.0`
    /// outside a fade).
    pub(crate) present: f32,
    /// `true` when the history is discarded and the frame is taken as is.
    pub(crate) reset: bool,
    /// `true` when the history has converged and nothing changed: the converged image stands
    /// as it is, and the frame is not blended in.
    pub(crate) hold: bool,
    /// Blend weight of the current frame where nothing moves (`1.0` on a reset).
    pub(crate) weight: f32,
}

/// The temporal accumulation state machine: which jitter sample the next frame uses, how much of
/// the history each frame keeps, and when accumulation has converged.
///
/// After a reset the weights form a running average, so one still pass through the sequence
/// yields its exact mean; after that the weight stays at `1 / samples`. A redraw after
/// convergence in which nothing changed holds the converged image as it is
/// ([`TaaBlend::hold`]) and stays converged, so a host that redraws for other reasons (its UI,
/// say) neither draws extra frames nor sees the image shift.
/// Motion reopens accumulation and keeps the history, which reprojection follows. A content
/// change ([`TaaChange::Content`]) keeps the history only while the change goes on; once it has
/// stopped for a frame, accumulation starts over from jitter sample `0`, so the pass that follows
/// converges to exactly the image a fresh one would; meanwhile the presented image fades into it
/// from the one shown before ([`TaaPhase::Fading`]). Resets (first frame, camera cut, resize,
/// [`Self::reset`]) have nothing worth fading from and start over outright.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TaaHistory {
    phase: TaaPhase,
    /// Jitter sequence index of the next frame (`0` after a reset).
    sequence: u32,
}

impl TaaHistory {
    /// The current phase.
    #[cfg(test)]
    pub(crate) fn phase(&self) -> TaaPhase {
        self.phase
    }

    /// Drops the history: the next frame starts a new accumulation at jitter sample `0`.
    pub(crate) fn reset(&mut self) {
        *self = Self::default();
    }

    /// Jitter sequence index for the frame about to be rendered.
    #[must_use]
    pub(crate) fn jitter_index(&self) -> u32 {
        self.sequence
    }

    /// Whether the history has converged and no further frames are needed.
    #[must_use]
    pub(crate) fn converged(&self) -> bool {
        matches!(self.phase, TaaPhase::Converged { .. })
    }

    /// Records one rendered frame of a `samples`-long sequence in which `change` happened and
    /// returns how to blend it.
    pub(crate) fn advance(&mut self, samples: u32, change: TaaChange) -> TaaBlend {
        use TaaPhase::{Accumulating, Changed, Converged, Empty, Fading, Restarting};
        let samples = samples.max(1);
        let quiet = change == TaaChange::None;
        let hold = self.converged() && quiet;
        let capture = quiet && matches!(self.phase, Restarting { .. });
        let fading = matches!(self.phase, Fading { .. });
        let adopt = fading && !quiet;
        let (age, still) = match self.phase {
            Restarting { .. } if quiet => (0, 0),
            Empty => (0, 0),
            Accumulating { age, still } => (age, still),
            Fading { age } if quiet => (age, age),
            // The adopted image counts as a full pass.
            Fading { .. } => (samples, 0),
            Converged { age } => (age, samples),
            Changed { age } | Restarting { age } => (age, 0),
        };
        let age = age.saturating_add(1);
        let still = if quiet { still.saturating_add(1) } else { 0 };
        let pending = matches!(self.phase, Changed { .. } | Restarting { .. });
        self.phase = match change {
            TaaChange::Content => Changed { age },
            TaaChange::Motion if pending => Changed { age },
            TaaChange::None if matches!(self.phase, Changed { .. }) => Restarting { age },
            _ if still >= samples => Converged { age },
            TaaChange::None if capture || fading => Fading { age },
            _ => Accumulating { age, still },
        };
        self.sequence = if matches!(self.phase, Restarting { .. }) {
            0
        } else {
            (self.sequence + 1) % samples
        };
        TaaBlend {
            capture,
            adopt,
            present: match self.phase {
                Fading { age } => fade_share(age, samples),
                _ => 1.0,
            },
            reset: age == 1,
            hold,
            weight: (1.0 / age as f32).max(1.0 / samples as f32),
        }
    }
}

#[cfg(test)]
mod tests {
    use glam::{Vec3, Vec4};

    use super::*;

    /// Reprojects the current-frame NDC position `ndc` at clip depth `depth` with
    /// [`reprojection_matrix`], returning the history NDC position, or `None` when the point was
    /// behind the previous camera.
    fn reproject_ndc(reproject: Mat4, ndc: Vec2, depth: f32) -> Option<Vec2> {
        let clip = reproject * ndc.extend(depth).extend(1.0);
        (clip.w > 1e-6).then(|| clip.truncate().truncate() / clip.w)
    }

    #[test]
    fn halton_matches_the_reference_sequence() {
        let base2: Vec<f32> = (1..=8).map(|i| halton(i, 2)).collect();
        assert_eq!(base2, [0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875, 0.0625]);
        let base3: Vec<f32> = (1..=4).map(|i| halton(i, 3)).collect();
        for (got, want) in base3
            .iter()
            .zip([1.0 / 3.0, 2.0 / 3.0, 1.0 / 9.0, 4.0 / 9.0])
        {
            assert!((got - want).abs() < 1e-6);
        }
    }

    #[test]
    fn jitter_stays_inside_the_pixel_is_centred_and_repeats_with_the_sequence() {
        for samples in [8, 16] {
            let mut sum = Vec2::ZERO;
            for i in 0..samples {
                let j = taa_jitter_pixels(i, samples);
                assert!(j.x.abs() < 0.5 && j.y.abs() < 0.5, "{j}");
                assert_eq!(j, taa_jitter_pixels(i + samples, samples));
                sum += j;
            }
            // A low-discrepancy sequence averages near the pixel centre.
            assert!((sum / samples as f32).length() < 0.07, "{sum}");
        }
        // Pixel offsets flip Y and scale by 2 / size into NDC.
        let px = taa_jitter_pixels(3, 16);
        let ndc = taa_jitter_ndc(3, 16, 200, 100);
        assert!((ndc - Vec2::new(px.x / 100.0, -px.y / 50.0)).length() < 1e-7);
    }

    fn camera() -> Camera {
        Camera::perspective(
            Vec3::new(1.0, 2.0, 7.0),
            Vec3::new(0.0, 0.5, 0.0),
            Vec3::Y,
            0.8,
            1.6,
            0.1,
            60.0,
        )
    }

    /// NDC position and depth of `p` under `camera`.
    fn project(camera: &Camera, p: Vec3) -> (Vec2, f32) {
        let v = camera.view_proj().project_point3(p);
        (v.truncate(), v.z)
    }

    #[test]
    fn a_still_camera_reprojects_every_pixel_onto_itself_whatever_the_jitter() {
        let cam = camera();
        for i in 0..16 {
            let jitter = taa_jitter_ndc(i, 16, 320, 200);
            let jittered = cam.with_jitter(jitter);
            let m = reprojection_matrix(jittered.view_proj(), cam.view_proj(), jitter);
            for p in [
                Vec3::ZERO,
                Vec3::new(-1.5, 0.3, -4.0),
                Vec3::new(2.0, 1.0, 1.0),
            ] {
                let (ndc, depth) = project(&jittered, p);
                let history = reproject_ndc(m, ndc, depth).unwrap_or(Vec2::INFINITY);
                // Within a hundredth of a pixel of the 320 × 200 target (f32 matrix inverse).
                let error_px = (history - ndc) * Vec2::new(160.0, 100.0);
                assert!(error_px.length() < 0.01, "{history} != {ndc}");
            }
        }
    }

    #[test]
    fn a_moving_camera_reprojects_onto_where_the_unjittered_point_was_last_frame() {
        let prev = camera();
        let cur = camera().look_at(Vec3::new(1.4, 2.1, 6.5), Vec3::new(0.1, 0.5, 0.0));
        let jitter = taa_jitter_ndc(5, 16, 320, 200);
        let jittered = cur.with_jitter(jitter);
        let m = reprojection_matrix(jittered.view_proj(), prev.view_proj(), jitter);
        let p = Vec3::new(-0.7, 0.9, -1.2);
        let (ndc, depth) = project(&jittered, p);
        let history = reproject_ndc(m, ndc, depth).unwrap_or(Vec2::INFINITY);
        // The pixel's unjittered centre shows the point `jitter` away from `p`; its history is
        // where `p` was, shifted back by the same jitter.
        let (prev_ndc, _) = project(&prev, p);
        let error_px = (history - (prev_ndc + jitter)) * Vec2::new(160.0, 100.0);
        assert!(error_px.length() < 0.01, "{error_px}");
        // Points behind the previous camera have no history.
        let behind = Mat4::from_cols(Vec4::X, Vec4::Y, Vec4::Z, Vec4::new(0.0, 0.0, 0.0, -1.0));
        assert_eq!(reproject_ndc(behind, Vec2::ZERO, 0.5), None);
    }

    /// A 1600 × 900 camera at `eye` with a near plane of 5 cm and a far plane of 900 m.
    fn far_camera(eye: Vec3) -> Camera {
        Camera::perspective(
            eye,
            eye + Vec3::new(-3.0, -1.0, -10.0),
            Vec3::Y,
            1.082,
            1600.0 / 900.0,
            0.05,
            900.0,
        )
    }

    /// Points spread over `camera`'s view from half a metre to 600 m away.
    fn points_in_view(camera: &Camera) -> Vec<Vec3> {
        let forward = camera.forward();
        let right = forward.cross(Vec3::Y).normalize();
        let up = right.cross(forward);
        let mut points = Vec::new();
        for distance in [0.5, 2.0, 9.0, 40.0, 150.0, 600.0] {
            for y in -3..=3 {
                for x in -4..=4 {
                    let (sx, sy) = (x as f32 * 0.22, y as f32 * 0.14);
                    points.push(camera.eye + distance * (forward + sx * right + sy * up));
                }
            }
        }
        points
    }

    /// Mean and largest distance, in pixels of a 1600 × 900 target, between where
    /// [`reprojection_matrix`] sends points seen by `current`, under each of 16 jitter samples,
    /// and where they were under `previous`, shifted by the jitter. Points are projected
    /// exactly (in `f64`) through the `f32` matrices the GPU draws with and stored as `f32`
    /// positions and depths, so what is measured is the reprojection's own error, not the
    /// rasterizer's.
    fn reprojection_error_px(previous: &Camera, current: &Camera) -> (f32, f32) {
        let exact = |view_proj: Mat4, p: Vec3| {
            let clip = view_proj.as_dmat4() * p.as_dvec3().extend(1.0);
            (clip.truncate() / clip.w).as_vec3()
        };
        let px = Vec2::new(800.0, 450.0);
        let (mut sum, mut worst, mut n) = (0.0_f32, 0.0_f32, 0);
        for i in 0..16 {
            let jitter = taa_jitter_ndc(i, 16, 1600, 900);
            let jittered = current.with_jitter(jitter);
            let m = reprojection_matrix(jittered.view_proj(), previous.view_proj(), jitter);
            for p in points_in_view(current) {
                let seen = exact(jittered.view_proj(), p);
                let history = reproject_ndc(m, seen.truncate(), seen.z).unwrap_or(Vec2::INFINITY);
                let expected = exact(previous.view_proj(), p).truncate() + jitter;
                let error = ((history - expected) * px).length();
                sum += error;
                worst = worst.max(error);
                n += 1;
            }
        }
        (sum / n as f32, worst)
    }

    #[test]
    fn a_still_camera_far_from_the_origin_reprojects_every_pixel_onto_itself() {
        // The jittered matrix carries the eye's 200 m translation: inverted in `f32` its
        // rounding left the history up to most of a pixel off, which softened a still view.
        let cam = far_camera(Vec3::new(25.7, 7.5, 192.0));
        let (mean, worst) = reprojection_error_px(&cam, &cam);
        eprintln!("still at 200 m: mean {mean:.5} px, worst {worst:.5} px");
        assert!(worst < 0.01, "mean {mean} px, worst {worst} px");
        // And near the origin, as before.
        let cam = far_camera(Vec3::new(3.2, 2.4, -8.1));
        let (mean, worst) = reprojection_error_px(&cam, &cam);
        assert!(
            worst < 0.01,
            "near the origin: mean {mean} px, worst {worst} px"
        );
    }

    #[test]
    fn a_moving_camera_far_from_the_origin_reprojects_onto_where_each_point_was() {
        let eye = Vec3::new(25.7, 7.5, 192.0);
        let previous = far_camera(eye);
        let current = far_camera(eye + Vec3::new(0.06, -0.02, -0.11)).look_at(
            eye + Vec3::new(0.06, -0.02, -0.11),
            previous.target + Vec3::X * 0.04,
        );
        let (mean, worst) = reprojection_error_px(&previous, &current);
        eprintln!("moving at 200 m: mean {mean:.5} px, worst {worst:.5} px");
        assert!(worst < 0.01, "mean {mean} px, worst {worst} px");
    }

    #[test]
    fn camera_cuts_are_large_jumps_turns_or_lens_changes_but_not_smooth_motion() {
        let cam = camera();
        let nudged = cam.look_at(cam.eye + Vec3::new(0.05, 0.0, 0.0), cam.target);
        assert!(!is_camera_cut(&cam, &cam));
        assert!(!is_camera_cut(&cam, &nudged));
        assert!(is_camera_cut(
            &cam,
            &cam.look_at(Vec3::new(-6.0, 2.0, -3.0), cam.target)
        ));
        assert!(is_camera_cut(
            &cam,
            &cam.look_at(cam.eye, cam.eye + Vec3::X)
        ));
        let mut zoomed = cam;
        if let relic_core::Projection::Perspective { fov_y_rad, .. } = &mut zoomed.projection {
            *fov_y_rad *= 0.5;
        }
        assert!(is_camera_cut(&cam, &zoomed));
    }

    #[test]
    fn still_frames_average_one_full_sequence_then_converge() {
        let mut history = TaaHistory::default();
        assert_eq!(history.jitter_index(), 0);
        let first = history.advance(8, TaaChange::None);
        assert!(first.reset);
        assert_eq!(first.weight, 1.0);
        for n in 2..=8 {
            assert!(!history.converged());
            let blend = history.advance(8, TaaChange::None);
            assert!(!blend.reset);
            assert!((blend.weight - 1.0 / n as f32).abs() < 1e-6, "running mean");
        }
        assert!(history.converged());
        // The sequence wrapped: the next pass starts at sample `0` again.
        assert_eq!(history.jitter_index(), 0);
    }

    #[test]
    fn motion_holds_accumulation_open_a_still_redraw_stays_converged_and_a_change_reopens_it() {
        let mut history = TaaHistory::default();
        for _ in 0..20 {
            history.advance(8, TaaChange::Motion);
        }
        assert!(!history.converged(), "moving content never converges");
        for _ in 0..7 {
            history.advance(8, TaaChange::None);
        }
        assert!(!history.converged());
        history.advance(8, TaaChange::None);
        assert!(history.converged());
        // A redraw at rest holds the converged image and stays converged.
        let blend = history.advance(8, TaaChange::None);
        assert!(blend.hold && !blend.reset);
        assert_eq!(history.phase(), TaaPhase::Converged { age: 29 });
        // Motion reopens accumulation, keeping the history, for one more still pass.
        let blend = history.advance(8, TaaChange::Motion);
        assert!(!blend.reset);
        assert_eq!(
            history.phase(),
            TaaPhase::Accumulating { age: 30, still: 0 }
        );
        for _ in 0..7 {
            history.advance(8, TaaChange::None);
        }
        assert!(!history.converged());
        history.advance(8, TaaChange::None);
        assert!(history.converged());
        history.reset();
        assert_eq!(history.phase(), TaaPhase::Empty);
        assert!(history.advance(8, TaaChange::None).reset);
    }

    #[test]
    fn a_feedback_that_is_not_a_number_falls_back_to_the_default() {
        let default = TaaConfig::new().motion_weight();
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(TaaConfig::new().with_feedback(bad).motion_weight(), default);
        }
        assert_eq!(
            TaaConfig::new().with_feedback(2.0).motion_weight(),
            1.0 - 0.98
        );
        assert_eq!(TaaConfig::new().with_feedback(-1.0).motion_weight(), 1.0);
    }

    #[test]
    fn a_content_change_keeps_the_history_while_it_lasts_then_restarts_the_average() {
        let mut history = TaaHistory::default();
        for _ in 0..8 {
            history.advance(8, TaaChange::None);
        }
        assert!(history.converged());
        // An edit, and the camera still moving after it: the history is reprojected and kept.
        for change in [TaaChange::Content, TaaChange::Motion, TaaChange::Content] {
            let blend = history.advance(8, change);
            assert!(!blend.reset);
            assert!(!history.converged());
            assert!(matches!(history.phase(), TaaPhase::Changed { .. }));
        }
        // The first quiet frame is still blended, and points the jitter back at sample 0 ...
        let blend = history.advance(8, TaaChange::None);
        assert!(!blend.reset);
        assert!(matches!(history.phase(), TaaPhase::Restarting { .. }));
        assert_eq!(history.jitter_index(), 0);
        // ... where the next quiet frame starts a fresh running average, as after a reset,
        // presented as a fade from the image shown so far that ends exactly on the average.
        let mut fresh = TaaHistory::default();
        for n in 1..=8 {
            assert!(!history.converged());
            let blend = history.advance(8, TaaChange::None);
            let reference = fresh.advance(8, TaaChange::None);
            assert_eq!(
                (blend.reset, blend.weight, blend.hold),
                (reference.reset, reference.weight, reference.hold),
                "frame {n} as a fresh pass"
            );
            assert_eq!(history.jitter_index(), fresh.jitter_index());
            assert_eq!(
                blend.capture,
                n == 1,
                "frame {n} keeps the image it fades from"
            );
            assert!(!blend.adopt && !reference.capture);
            assert_eq!(reference.present, 1.0);
            assert_eq!(blend.present, fade_share(n, 8), "frame {n}");
        }
        assert!(history.converged(), "one fresh pass");
        assert_eq!(
            fade_share(8, 8),
            1.0,
            "the last frame presents the average itself"
        );
    }

    #[test]
    fn a_fade_grows_the_fresh_share_and_a_change_during_it_adopts_what_is_shown() {
        let shares: Vec<f32> = (1..=8).map(|n| fade_share(n, 8)).collect();
        assert!(shares.windows(2).all(|w| w[0] < w[1]), "{shares:?}");
        assert!(
            shares[0] < 0.02,
            "the first raw frame barely shows: {shares:?}"
        );
        for change in [TaaChange::Motion, TaaChange::Content] {
            let mut history = TaaHistory::default();
            for step in [TaaChange::None, TaaChange::Content, TaaChange::None] {
                history.advance(8, step);
            }
            let start = history.advance(8, TaaChange::None);
            assert!(start.capture && start.reset);
            history.advance(8, TaaChange::None);
            assert_eq!(history.phase(), TaaPhase::Fading { age: 2 });
            // A change mid-fade continues from the presented image, as from a full pass.
            let blend = history.advance(8, change);
            assert!(blend.adopt && !blend.reset && !blend.capture, "{change:?}");
            assert_eq!(blend.present, 1.0);
            assert_eq!(blend.weight, 1.0 / 8.0, "{change:?}");
        }
        // Hard resets do not fade.
        let mut history = TaaHistory::default();
        let first = history.advance(8, TaaChange::None);
        assert!(!first.capture);
        assert_eq!(first.present, 1.0);
    }
}
