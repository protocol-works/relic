//! Keyframe tracks ([`KeyframeTrack`]), animation clips ([`AnimationClip`]), multi-clip playback
//! actions ([`AnimationAction`]), and weighted crossfade blending ([`AnimationMixer`]).
//!
//! All evaluation is purely `dt`-driven and deterministic (no system clocks).

use glam::{Quat, Vec3, Vec4};

use crate::scene::NodeId;
use crate::world::Scene;

/// Keyframe segment interpolation mode (matching glTF 2.0 animation samplers).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Interpolation {
    /// Holds the previous keyframe value constant until the next keyframe timestamp.
    Step,
    /// Linearly interpolates (`lerp` for scalars/vectors, shortest-arc `slerp` for quaternions).
    #[default]
    Linear,
    /// Cubic Hermite spline interpolation using `[in_tangent, value, out_tangent]` triplets per keyframe.
    CubicSpline,
}

/// Scene property targeted by a [`KeyframeTrack`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TrackTarget {
    /// Local node translation (`Transform::position`).
    Translation(NodeId),
    /// Local node orientation (`Transform::rotation`).
    Rotation(NodeId),
    /// Local node non-uniform scale (`Transform::scale`).
    Scale(NodeId),
    /// Morph-target blend weight vector on a [`crate::MeshEntry`] or [`crate::SkinnedMeshEntry`].
    MorphWeights(NodeId),
    /// Material surface opacity (`StandardMaterial::opacity`).
    MaterialOpacity(NodeId),
    /// Material self-illumination strength (`StandardMaterial::emissive`).
    MaterialEmissive(NodeId),
}

impl TrackTarget {
    /// Target scene-graph [`NodeId`].
    #[inline]
    pub const fn node(self) -> NodeId {
        match self {
            Self::Translation(id)
            | Self::Rotation(id)
            | Self::Scale(id)
            | Self::MorphWeights(id)
            | Self::MaterialOpacity(id)
            | Self::MaterialEmissive(id) => id,
        }
    }
}

/// Typed keyframe value storage inside a [`KeyframeTrack`].
///
/// For [`Interpolation::Step`] and [`Interpolation::Linear`], each keyframe stores one item
/// (`stride` floats for [`Self::MorphWeights`]). For [`Interpolation::CubicSpline`], each keyframe
/// stores a contiguous `[in_tangent, value, out_tangent]` triplet (`3 * stride` floats per keyframe
/// for [`Self::MorphWeights`]), matching the glTF 2.0 `CUBICSPLINE` layout.
#[derive(Clone, Debug, PartialEq)]
pub enum TrackValues {
    /// 3D vector values (`Translation` or `Scale`).
    Vec3(Vec<Vec3>),
    /// Quaternion values (`Rotation`; raw 4D components for cubic spline tangents).
    Quat(Vec<Quat>),
    /// Scalar float values (`MaterialOpacity` or `MaterialEmissive`).
    Scalar(Vec<f32>),
    /// Flattened morph-target weight arrays (`stride` weights per keyframe value).
    MorphWeights {
        /// Number of morph targets animated per keyframe.
        stride: usize,
        /// Contiguous weight samples.
        values: Vec<f32>,
    },
}

/// Conversion into flattened `[in_tangent, value, out_tangent]` cubic-spline keyframe data.
///
/// Accepts either per-keyframe triplets (`Vec<[T; 3]>`, `&[[T; 3]]`, `[[T; 3]; N]`) or an
/// already-flattened glTF-style buffer (`Vec<T>`, `&[T]` of length `3 * keyframe_count`).
pub trait CubicKeyframes<T> {
    /// Converts into a flat vector storing `[in_0, val_0, out_0, in_1, val_1, out_1, …]`.
    fn into_cubic_values(self) -> Vec<T>;
}

impl<T: Copy> CubicKeyframes<T> for Vec<[T; 3]> {
    fn into_cubic_values(self) -> Vec<T> {
        let mut flat = Vec::with_capacity(self.len() * 3);
        for [in_t, val, out_t] in self {
            flat.push(in_t);
            flat.push(val);
            flat.push(out_t);
        }
        flat
    }
}

impl<T: Copy> CubicKeyframes<T> for &[[T; 3]] {
    fn into_cubic_values(self) -> Vec<T> {
        let mut flat = Vec::with_capacity(self.len() * 3);
        for &[in_t, val, out_t] in self {
            flat.push(in_t);
            flat.push(val);
            flat.push(out_t);
        }
        flat
    }
}

impl<T: Copy, const N: usize> CubicKeyframes<T> for [[T; 3]; N] {
    fn into_cubic_values(self) -> Vec<T> {
        self.as_slice().into_cubic_values()
    }
}

impl<T> CubicKeyframes<T> for Vec<T> {
    #[inline]
    fn into_cubic_values(self) -> Vec<T> {
        self
    }
}

impl<T: Copy> CubicKeyframes<T> for &[T] {
    #[inline]
    fn into_cubic_values(self) -> Vec<T> {
        self.to_vec()
    }
}

impl CubicKeyframes<Quat> for Vec<[Vec4; 3]> {
    fn into_cubic_values(self) -> Vec<Quat> {
        let mut flat = Vec::with_capacity(self.len() * 3);
        for [in_t, val, out_t] in self {
            flat.push(Quat::from_vec4(in_t));
            flat.push(Quat::from_vec4(val));
            flat.push(Quat::from_vec4(out_t));
        }
        flat
    }
}

impl CubicKeyframes<Quat> for Vec<Vec4> {
    fn into_cubic_values(self) -> Vec<Quat> {
        self.into_iter().map(Quat::from_vec4).collect()
    }
}

/// Conversion into flattened `[in_tangent[stride], value[stride], out_tangent[stride]]` morph data.
pub trait CubicMorphValues {
    /// Converts into a flat `Vec<f32>` of length `3 * stride * keyframe_count`.
    fn into_cubic_morph_values(self) -> Vec<f32>;
}

impl CubicMorphValues for Vec<f32> {
    #[inline]
    fn into_cubic_morph_values(self) -> Vec<f32> {
        self
    }
}

impl CubicMorphValues for &[f32] {
    #[inline]
    fn into_cubic_morph_values(self) -> Vec<f32> {
        self.to_vec()
    }
}

impl CubicMorphValues for Vec<[Vec<f32>; 3]> {
    fn into_cubic_morph_values(self) -> Vec<f32> {
        let total: usize = self
            .iter()
            .map(|[a, b, c]| a.len() + b.len() + c.len())
            .sum();
        let mut flat = Vec::with_capacity(total);
        for [in_t, val, out_t] in self {
            flat.extend_from_slice(&in_t);
            flat.extend_from_slice(&val);
            flat.extend_from_slice(&out_t);
        }
        flat
    }
}

/// Time-sorted keyframe sequence animating a single [`TrackTarget`] channel.
#[derive(Clone, Debug, PartialEq)]
pub struct KeyframeTrack {
    /// Target node and property channel.
    pub target: TrackTarget,
    /// Segment interpolation mode (`Linear` by default).
    pub interpolation: Interpolation,
    /// Monotonically non-decreasing keyframe timestamps in seconds.
    pub times: Vec<f32>,
    /// Keyframe channel payload.
    pub values: TrackValues,
}

impl KeyframeTrack {
    /// Creates a track from explicit parts.
    pub fn new(
        target: TrackTarget,
        interpolation: Interpolation,
        times: Vec<f32>,
        values: TrackValues,
    ) -> Self {
        Self {
            target,
            interpolation,
            times,
            values,
        }
    }

    /// Creates a linear local-translation (`Transform::position`) track for `node`.
    pub fn translation(node: NodeId, times: Vec<f32>, values: Vec<Vec3>) -> Self {
        Self::new(
            TrackTarget::Translation(node),
            Interpolation::Linear,
            times,
            TrackValues::Vec3(values),
        )
    }

    /// Creates a linear shortest-arc `slerp` local-rotation (`Transform::rotation`) track for `node`.
    pub fn rotation(node: NodeId, times: Vec<f32>, values: Vec<Quat>) -> Self {
        Self::new(
            TrackTarget::Rotation(node),
            Interpolation::Linear,
            times,
            TrackValues::Quat(values),
        )
    }

    /// Creates a linear local-scale (`Transform::scale`) track for `node`.
    pub fn scale(node: NodeId, times: Vec<f32>, values: Vec<Vec3>) -> Self {
        Self::new(
            TrackTarget::Scale(node),
            Interpolation::Linear,
            times,
            TrackValues::Vec3(values),
        )
    }

    /// Creates a linear morph-target weights track (`stride` weights per keyframe) for `node`.
    pub fn morph_weights(node: NodeId, times: Vec<f32>, stride: usize, values: Vec<f32>) -> Self {
        Self::new(
            TrackTarget::MorphWeights(node),
            Interpolation::Linear,
            times,
            TrackValues::MorphWeights { stride, values },
        )
    }

    /// Creates a linear material-opacity (`StandardMaterial::opacity`) track for `node`.
    pub fn opacity(node: NodeId, times: Vec<f32>, values: Vec<f32>) -> Self {
        Self::new(
            TrackTarget::MaterialOpacity(node),
            Interpolation::Linear,
            times,
            TrackValues::Scalar(values),
        )
    }

    /// Creates a linear material-emissive (`StandardMaterial::emissive`) track for `node`.
    pub fn emissive(node: NodeId, times: Vec<f32>, values: Vec<f32>) -> Self {
        Self::new(
            TrackTarget::MaterialEmissive(node),
            Interpolation::Linear,
            times,
            TrackValues::Scalar(values),
        )
    }

    /// Creates a cubic Hermite spline translation track storing `[in_tangent, value, out_tangent]`
    /// per keyframe (matching glTF 2.0 `CUBICSPLINE`).
    pub fn translation_cubic(
        node: NodeId,
        times: Vec<f32>,
        values: impl CubicKeyframes<Vec3>,
    ) -> Self {
        Self::new(
            TrackTarget::Translation(node),
            Interpolation::CubicSpline,
            times,
            TrackValues::Vec3(values.into_cubic_values()),
        )
    }

    /// Creates a cubic Hermite spline rotation track storing `[in_tangent, value, out_tangent]`
    /// per keyframe (matching glTF 2.0 `CUBICSPLINE`, normalized on evaluation).
    pub fn rotation_cubic(
        node: NodeId,
        times: Vec<f32>,
        values: impl CubicKeyframes<Quat>,
    ) -> Self {
        Self::new(
            TrackTarget::Rotation(node),
            Interpolation::CubicSpline,
            times,
            TrackValues::Quat(values.into_cubic_values()),
        )
    }

    /// Creates a cubic Hermite spline scale track storing `[in_tangent, value, out_tangent]`
    /// per keyframe (matching glTF 2.0 `CUBICSPLINE`).
    pub fn scale_cubic(node: NodeId, times: Vec<f32>, values: impl CubicKeyframes<Vec3>) -> Self {
        Self::new(
            TrackTarget::Scale(node),
            Interpolation::CubicSpline,
            times,
            TrackValues::Vec3(values.into_cubic_values()),
        )
    }

    /// Creates a cubic Hermite spline morph-weights track storing
    /// `[in_tangent[stride], value[stride], out_tangent[stride]]` per keyframe.
    pub fn morph_weights_cubic(
        node: NodeId,
        times: Vec<f32>,
        stride: usize,
        values: impl CubicMorphValues,
    ) -> Self {
        Self::new(
            TrackTarget::MorphWeights(node),
            Interpolation::CubicSpline,
            times,
            TrackValues::MorphWeights {
                stride,
                values: values.into_cubic_morph_values(),
            },
        )
    }

    /// Creates a cubic Hermite spline material-opacity track storing `[in_tangent, value, out_tangent]`
    /// per keyframe.
    pub fn opacity_cubic(node: NodeId, times: Vec<f32>, values: impl CubicKeyframes<f32>) -> Self {
        Self::new(
            TrackTarget::MaterialOpacity(node),
            Interpolation::CubicSpline,
            times,
            TrackValues::Scalar(values.into_cubic_values()),
        )
    }

    /// Creates a cubic Hermite spline material-emissive track storing `[in_tangent, value, out_tangent]`
    /// per keyframe.
    pub fn emissive_cubic(node: NodeId, times: Vec<f32>, values: impl CubicKeyframes<f32>) -> Self {
        Self::new(
            TrackTarget::MaterialEmissive(node),
            Interpolation::CubicSpline,
            times,
            TrackValues::Scalar(values.into_cubic_values()),
        )
    }

    /// Replaces the segment [`Interpolation`] mode.
    #[inline]
    #[must_use]
    pub const fn with_interpolation(mut self, interpolation: Interpolation) -> Self {
        self.interpolation = interpolation;
        self
    }

    /// Number of complete keyframes backed by both [`Self::times`] and [`Self::values`].
    pub fn keyframe_count(&self) -> usize {
        let per_key = match self.interpolation {
            Interpolation::CubicSpline => 3,
            Interpolation::Step | Interpolation::Linear => 1,
        };
        let avail = match &self.values {
            TrackValues::Vec3(v) => v.len() / per_key,
            TrackValues::Quat(v) => v.len() / per_key,
            TrackValues::Scalar(v) => v.len() / per_key,
            TrackValues::MorphWeights { stride, values } => {
                if *stride == 0 {
                    0
                } else {
                    values.len() / (per_key * *stride)
                }
            }
        };
        self.times.len().min(avail)
    }

    /// Maximum finite keyframe timestamp in seconds (`0.0` when empty).
    pub fn duration(&self) -> f32 {
        let n = self.keyframe_count();
        self.times[..n].iter().copied().fold(
            0.0_f32,
            |acc, t| if t.is_finite() { acc.max(t) } else { acc },
        )
    }

    /// Evaluates a [`TrackValues::Vec3`] track at `time` in `O(log N)` using `partition_point`.
    pub fn sample_vec3(&self, time: f32) -> Option<Vec3> {
        let n = self.keyframe_count();
        if n == 0 {
            return None;
        }
        let TrackValues::Vec3(vals) = &self.values else {
            return None;
        };
        match (self.interpolation, locate_segment(&self.times[..n], time)?) {
            (Interpolation::CubicSpline, Segment::Clamped(k)) => Some(vals[3 * k + 1]),
            (_, Segment::Clamped(k)) => Some(vals[k]),
            (Interpolation::Step, Segment::Span { i0, .. }) => Some(vals[i0]),
            (Interpolation::Linear, Segment::Span { i0, i1, t, .. }) => {
                Some(vals[i0].lerp(vals[i1], t))
            }
            (Interpolation::CubicSpline, Segment::Span { i0, i1, dt, t }) => {
                let v0 = vals[3 * i0 + 1];
                let m0 = vals[3 * i0 + 2];
                let m1 = vals[3 * i1];
                let v1 = vals[3 * i1 + 1];
                let (h00, h10, h01, h11) = hermite_weights(dt, t);
                Some(v0 * h00 + m0 * h10 + v1 * h01 + m1 * h11)
            }
        }
    }

    /// Evaluates a [`TrackValues::Quat`] track at `time` in `O(log N)` with shortest-arc
    /// normalized `slerp` for [`Interpolation::Linear`] and normalized Hermite interpolation for
    /// [`Interpolation::CubicSpline`].
    pub fn sample_quat(&self, time: f32) -> Option<Quat> {
        let n = self.keyframe_count();
        if n == 0 {
            return None;
        }
        let TrackValues::Quat(vals) = &self.values else {
            return None;
        };
        match (self.interpolation, locate_segment(&self.times[..n], time)?) {
            (Interpolation::CubicSpline, Segment::Clamped(k)) => {
                Some(safe_normalize_quat(vals[3 * k + 1]))
            }
            (_, Segment::Clamped(k)) => Some(safe_normalize_quat(vals[k])),
            (Interpolation::Step, Segment::Span { i0, .. }) => Some(safe_normalize_quat(vals[i0])),
            (Interpolation::Linear, Segment::Span { i0, i1, t, .. }) => {
                Some(slerp_shortest(vals[i0], vals[i1], t))
            }
            (Interpolation::CubicSpline, Segment::Span { i0, i1, dt, t }) => {
                let v0 = Vec4::from(vals[3 * i0 + 1]);
                let m0 = Vec4::from(vals[3 * i0 + 2]);
                let mut m1 = Vec4::from(vals[3 * i1]);
                let mut v1 = Vec4::from(vals[3 * i1 + 1]);
                if v0.dot(v1) < 0.0 {
                    v1 = -v1;
                    m1 = -m1;
                }
                let (h00, h10, h01, h11) = hermite_weights(dt, t);
                let p = v0 * h00 + m0 * h10 + v1 * h01 + m1 * h11;
                Some(safe_normalize_quat(Quat::from_vec4(p)))
            }
        }
    }

    /// Evaluates a [`TrackValues::Scalar`] track at `time` in `O(log N)`.
    pub fn sample_scalar(&self, time: f32) -> Option<f32> {
        let n = self.keyframe_count();
        if n == 0 {
            return None;
        }
        let TrackValues::Scalar(vals) = &self.values else {
            return None;
        };
        match (self.interpolation, locate_segment(&self.times[..n], time)?) {
            (Interpolation::CubicSpline, Segment::Clamped(k)) => Some(vals[3 * k + 1]),
            (_, Segment::Clamped(k)) => Some(vals[k]),
            (Interpolation::Step, Segment::Span { i0, .. }) => Some(vals[i0]),
            (Interpolation::Linear, Segment::Span { i0, i1, t, .. }) => {
                Some(vals[i0] + (vals[i1] - vals[i0]) * t)
            }
            (Interpolation::CubicSpline, Segment::Span { i0, i1, dt, t }) => {
                let v0 = vals[3 * i0 + 1];
                let m0 = vals[3 * i0 + 2];
                let m1 = vals[3 * i1];
                let v1 = vals[3 * i1 + 1];
                let (h00, h10, h01, h11) = hermite_weights(dt, t);
                Some(v0 * h00 + m0 * h10 + v1 * h01 + m1 * h11)
            }
        }
    }

    /// Evaluates a [`TrackValues::MorphWeights`] track at `time` in `O(log N)`, writing `stride`
    /// interpolated weights into `out`.
    pub fn sample_morph_weights(&self, time: f32, out: &mut Vec<f32>) -> bool {
        let n = self.keyframe_count();
        if n == 0 {
            return false;
        }
        let TrackValues::MorphWeights { stride, values } = &self.values else {
            return false;
        };
        let s = *stride;
        if s == 0 {
            return false;
        }
        let Some(seg) = locate_segment(&self.times[..n], time) else {
            return false;
        };
        out.clear();
        out.resize(s, 0.0);
        match (self.interpolation, seg) {
            (Interpolation::CubicSpline, Segment::Clamped(k)) => {
                let base = (3 * k + 1) * s;
                out.copy_from_slice(&values[base..base + s]);
            }
            (_, Segment::Clamped(k)) => {
                let base = k * s;
                out.copy_from_slice(&values[base..base + s]);
            }
            (Interpolation::Step, Segment::Span { i0, .. }) => {
                let base = i0 * s;
                out.copy_from_slice(&values[base..base + s]);
            }
            (Interpolation::Linear, Segment::Span { i0, i1, t, .. }) => {
                let b0 = i0 * s;
                let b1 = i1 * s;
                for c in 0..s {
                    out[c] = values[b0 + c] + (values[b1 + c] - values[b0 + c]) * t;
                }
            }
            (Interpolation::CubicSpline, Segment::Span { i0, i1, dt, t }) => {
                let (h00, h10, h01, h11) = hermite_weights(dt, t);
                let v0 = (3 * i0 + 1) * s;
                let m0 = (3 * i0 + 2) * s;
                let m1 = (3 * i1) * s;
                let v1 = (3 * i1 + 1) * s;
                for c in 0..s {
                    out[c] = values[v0 + c] * h00
                        + values[m0 + c] * h10
                        + values[v1 + c] * h01
                        + values[m1 + c] * h11;
                }
            }
        }
        true
    }

    /// Evaluates a [`TrackValues::MorphWeights`] track at `time` into a newly allocated vector.
    pub fn sample_morph_weights_vec(&self, time: f32) -> Option<Vec<f32>> {
        let mut out = Vec::new();
        self.sample_morph_weights(time, &mut out).then_some(out)
    }
}

/// Named collection of synchronized [`KeyframeTrack`]s (`THREE.AnimationClip` analogue).
#[derive(Clone, Debug, PartialEq)]
pub struct AnimationClip {
    /// Clip name (such as `"Walk"`, `"Idle"`, or `"Jump"`).
    pub name: String,
    /// Total clip duration in seconds (`>= 0.0`).
    pub duration: f32,
    /// Property tracks evaluated as part of this clip.
    pub tracks: Vec<KeyframeTrack>,
}

impl AnimationClip {
    /// Creates a clip whose [`Self::duration`] is inferred from the maximum keyframe timestamp
    /// across `tracks`.
    pub fn new(name: impl Into<String>, tracks: Vec<KeyframeTrack>) -> Self {
        let duration = tracks
            .iter()
            .map(KeyframeTrack::duration)
            .fold(0.0_f32, f32::max);
        Self {
            name: name.into(),
            duration,
            tracks,
        }
    }

    /// Overrides the clip [`Self::duration`] in seconds (clamped `>= 0.0`).
    #[must_use]
    pub fn with_duration(mut self, duration: f32) -> Self {
        self.duration = if duration.is_finite() {
            duration.max(0.0)
        } else {
            0.0
        };
        self
    }
}

/// Playback wrap behavior of an [`AnimationAction`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LoopMode {
    /// Plays once to the clip boundary, clamps, applies the boundary pose, and stops (`playing = false`).
    Once,
    /// Wraps around `[0, duration)` indefinitely.
    #[default]
    Loop,
    /// Alternates forward and backward (`0 → duration → 0 → …`) indefinitely.
    PingPong,
}

/// Handle to a registered [`AnimationClip`] inside an [`AnimationMixer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ClipId(usize);

impl ClipId {
    /// Zero-based clip arena index.
    #[inline]
    pub const fn index(self) -> usize {
        self.0
    }
}

/// Handle to a scheduled [`AnimationAction`] inside an [`AnimationMixer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ActionId(usize);

impl ActionId {
    /// Zero-based action arena index.
    #[inline]
    pub const fn index(self) -> usize {
        self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct CrossfadeRamp {
    start_weight: f32,
    target_weight: f32,
    elapsed: f32,
    duration: f32,
    stop_on_finish: bool,
}

/// Runtime playback instance of an [`AnimationClip`] inside an [`AnimationMixer`].
#[derive(Clone, Debug, PartialEq)]
pub struct AnimationAction {
    /// Source clip handle.
    pub clip: ClipId,
    /// Current local playback cursor in seconds.
    pub time: f32,
    /// Time-scale multiplier (`1.0` = normal speed, `< 0.0` = reverse).
    pub speed: f32,
    /// Blend weight (`>= 0.0`; defaults to `1.0`).
    pub weight: f32,
    /// Wrap / termination mode.
    pub loop_mode: LoopMode,
    /// Whether [`AnimationMixer::update`] advances and evaluates this action.
    pub playing: bool,
    ping_pong_reverse: bool,
    fade: Option<CrossfadeRamp>,
}

impl AnimationAction {
    fn new(clip: ClipId, loop_mode: LoopMode) -> Self {
        Self {
            clip,
            time: 0.0,
            speed: 1.0,
            weight: 1.0,
            loop_mode,
            playing: true,
            ping_pong_reverse: false,
            fade: None,
        }
    }

    /// Sets playback speed multiplier and returns `&mut Self` for chaining.
    pub fn set_speed(&mut self, speed: f32) -> &mut Self {
        if speed.is_finite() {
            self.speed = speed;
        }
        self
    }

    /// Sets blend weight (`>= 0.0`), clearing any active crossfade ramp on this action.
    pub fn set_weight(&mut self, weight: f32) -> &mut Self {
        if weight.is_finite() {
            self.weight = weight.max(0.0);
            self.fade = None;
        }
        self
    }

    /// Replaces the [`LoopMode`] and returns `&mut Self` for chaining.
    pub fn set_loop_mode(&mut self, loop_mode: LoopMode) -> &mut Self {
        self.loop_mode = loop_mode;
        self
    }

    /// Rewinds `time` to `0.0`, clears ping-pong direction and fade ramps, and marks `playing = true`.
    pub fn reset(&mut self) -> &mut Self {
        self.time = 0.0;
        self.playing = true;
        self.ping_pong_reverse = false;
        self.fade = None;
        self
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct NodeBlendAccum {
    translation_sum: Vec3,
    translation_weight: f32,
    rotation_first: Option<Quat>,
    rotation_sum: Vec4,
    rotation_weight: f32,
    scale_sum: Vec3,
    scale_weight: f32,
    opacity_sum: f32,
    opacity_weight: f32,
    emissive_sum: f32,
    emissive_weight: f32,
    morph_start: usize,
    morph_len: usize,
    morph_weight: f32,
}

/// Multi-clip keyframe player and crossfade blender (`THREE.AnimationMixer` analogue).
#[derive(Clone, Debug, Default)]
pub struct AnimationMixer {
    clips: Vec<AnimationClip>,
    actions: Vec<AnimationAction>,
    /// Dense `NodeId::index() -> blend_entries index` table (`u32::MAX` when unvisited), avoiding
    /// per-track `HashMap` hashing on every animation step.
    blend_slots: Vec<u32>,
    blend_entries: Vec<(NodeId, NodeBlendAccum)>,
    morph_accum: Vec<f32>,
    morph_scratch: Vec<f32>,
}

impl AnimationMixer {
    /// Creates an empty animation mixer.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers an [`AnimationClip`] and returns its [`ClipId`].
    pub fn add_clip(&mut self, clip: AnimationClip) -> ClipId {
        let id = ClipId(self.clips.len());
        self.clips.push(clip);
        id
    }

    /// Looks up a registered [`AnimationClip`] by [`ClipId`].
    pub fn clip(&self, id: ClipId) -> Option<&AnimationClip> {
        self.clips.get(id.0)
    }

    /// Slice of all registered [`AnimationClip`]s.
    pub fn clips(&self) -> &[AnimationClip] {
        &self.clips
    }

    /// Spawns a playing [`LoopMode::Loop`] action for `clip` at `weight = 1.0, speed = 1.0`.
    pub fn play(&mut self, clip: ClipId) -> ActionId {
        let id = ActionId(self.actions.len());
        self.actions
            .push(AnimationAction::new(clip, LoopMode::Loop));
        id
    }

    /// Spawns a playing [`LoopMode::Once`] action for `clip` at `weight = 1.0, speed = 1.0`.
    pub fn play_once(&mut self, clip: ClipId) -> ActionId {
        let id = ActionId(self.actions.len());
        self.actions
            .push(AnimationAction::new(clip, LoopMode::Once));
        id
    }

    /// Spawns a playing [`LoopMode::PingPong`] action for `clip` at `weight = 1.0, speed = 1.0`.
    pub fn play_ping_pong(&mut self, clip: ClipId) -> ActionId {
        let id = ActionId(self.actions.len());
        self.actions
            .push(AnimationAction::new(clip, LoopMode::PingPong));
        id
    }

    /// Stops `id` (`playing = false`) and clears any in-progress crossfade ramp.
    pub fn stop(&mut self, id: ActionId) {
        if let Some(act) = self.actions.get_mut(id.0) {
            act.playing = false;
            act.fade = None;
        }
    }

    /// Looks up an [`AnimationAction`] by [`ActionId`].
    pub fn action(&self, id: ActionId) -> Option<&AnimationAction> {
        self.actions.get(id.0)
    }

    /// Mutable access to an [`AnimationAction`] by [`ActionId`].
    pub fn action_mut(&mut self, id: ActionId) -> Option<&mut AnimationAction> {
        self.actions.get_mut(id.0)
    }

    /// Smoothly crossfades blend weights from `from` (ramping down to `0.0` and stopping) to `to`
    /// (ramping up to `1.0`) over `duration` seconds.
    pub fn crossfade(&mut self, from: ActionId, to: ActionId, duration: f32) {
        if from == to || from.0 >= self.actions.len() || to.0 >= self.actions.len() {
            return;
        }
        let dur = if duration.is_finite() {
            duration.max(0.0)
        } else {
            0.0
        };
        if dur <= 1e-6 {
            if let Some(src) = self.actions.get_mut(from.0) {
                src.weight = 0.0;
                src.playing = false;
                src.fade = None;
            }
            if let Some(dst) = self.actions.get_mut(to.0) {
                dst.weight = 1.0;
                dst.playing = true;
                dst.fade = None;
            }
            return;
        }

        if let Some(src) = self.actions.get_mut(from.0) {
            let start = if src.playing {
                src.weight.max(0.0)
            } else {
                0.0
            };
            if start > 1e-6 {
                src.playing = true;
                src.weight = start;
                src.fade = Some(CrossfadeRamp {
                    start_weight: start,
                    target_weight: 0.0,
                    elapsed: 0.0,
                    duration: dur,
                    stop_on_finish: true,
                });
            } else {
                src.weight = 0.0;
                src.playing = false;
                src.fade = None;
            }
        }

        if let Some(dst) = self.actions.get_mut(to.0) {
            let start = if dst.playing && (dst.fade.is_some() || (dst.weight - 1.0).abs() > 1e-6) {
                dst.weight.clamp(0.0, 1.0)
            } else {
                0.0
            };
            dst.playing = true;
            dst.weight = start;
            dst.fade = Some(CrossfadeRamp {
                start_weight: start,
                target_weight: 1.0,
                elapsed: 0.0,
                duration: dur,
                stop_on_finish: false,
            });
        }
    }

    /// Advances all playing actions by `dt` seconds, steps active crossfades, blends multi-action
    /// contributions per `(NodeId, channel)`, and writes the blended pose into `scene`.
    pub fn update(&mut self, dt: f32, scene: &mut Scene) {
        let step_dt = if dt.is_finite() { dt } else { 0.0 };
        let fade_dt = step_dt.max(0.0);

        for &(node, _) in &self.blend_entries {
            if let Some(slot) = self.blend_slots.get_mut(node.index()) {
                *slot = u32::MAX;
            }
        }
        self.blend_entries.clear();
        self.morph_accum.clear();
        self.morph_scratch.clear();
        let min_slots = scene.graph().slot_capacity();
        if self.blend_slots.len() < min_slots {
            self.blend_slots.resize(min_slots, u32::MAX);
        }

        let blend_slots = &mut self.blend_slots;
        let blend_entries = &mut self.blend_entries;
        let morph_accum = &mut self.morph_accum;
        let morph_scratch = &mut self.morph_scratch;

        for action in &mut self.actions {
            if !action.playing {
                continue;
            }
            let Some(clip) = self.clips.get(action.clip.0) else {
                action.playing = false;
                continue;
            };

            let duration = clip.duration.max(0.0);
            let delta = step_dt * action.speed;
            let mut finished_once = false;

            match action.loop_mode {
                LoopMode::Once => {
                    if duration <= 1e-8 {
                        action.time = 0.0;
                        finished_once = true;
                    } else if action.speed >= 0.0 {
                        let next = action.time + delta;
                        if next >= duration {
                            action.time = duration;
                            finished_once = true;
                        } else {
                            action.time = next.max(0.0);
                        }
                    } else {
                        let next = action.time + delta;
                        if next <= 0.0 {
                            action.time = 0.0;
                            finished_once = true;
                        } else {
                            action.time = next.min(duration);
                        }
                    }
                }
                LoopMode::Loop => {
                    if duration > 1e-8 {
                        action.time = (action.time + delta).rem_euclid(duration);
                    } else {
                        action.time = 0.0;
                    }
                }
                LoopMode::PingPong => {
                    if duration > 1e-8 {
                        let period = 2.0 * duration;
                        let cur = action.time.clamp(0.0, duration);
                        let unfolded = if action.ping_pong_reverse {
                            period - cur
                        } else {
                            cur
                        };
                        let next_unfolded = (unfolded + delta).rem_euclid(period);
                        if next_unfolded <= duration {
                            action.time = next_unfolded;
                            action.ping_pong_reverse = false;
                        } else {
                            action.time = period - next_unfolded;
                            action.ping_pong_reverse = true;
                        }
                    } else {
                        action.time = 0.0;
                    }
                }
            }

            if let Some(mut ramp) = action.fade {
                ramp.elapsed = (ramp.elapsed + fade_dt).min(ramp.duration);
                if ramp.elapsed + 1e-6 >= ramp.duration {
                    action.weight = ramp.target_weight;
                    action.fade = None;
                    if ramp.stop_on_finish {
                        action.playing = false;
                    }
                } else {
                    let alpha = ramp.elapsed / ramp.duration;
                    action.weight =
                        ramp.start_weight + (ramp.target_weight - ramp.start_weight) * alpha;
                    action.fade = Some(ramp);
                }
            }

            let w = if action.weight.is_finite() {
                action.weight.max(0.0)
            } else {
                0.0
            };
            let sample_time = action.time;

            if w > 1e-6 {
                for track in &clip.tracks {
                    match track.target {
                        TrackTarget::Translation(node) => {
                            if let Some(v) = track.sample_vec3(sample_time) {
                                let entry = blend_entry_mut(blend_slots, blend_entries, node);
                                entry.translation_sum += v * w;
                                entry.translation_weight += w;
                            }
                        }
                        TrackTarget::Rotation(node) => {
                            if let Some(q) = track.sample_quat(sample_time) {
                                let entry = blend_entry_mut(blend_slots, blend_entries, node);
                                let aligned = match entry.rotation_first {
                                    None => {
                                        entry.rotation_first = Some(q);
                                        q
                                    }
                                    Some(first) => {
                                        if first.dot(q) < 0.0 {
                                            -q
                                        } else {
                                            q
                                        }
                                    }
                                };
                                entry.rotation_sum += Vec4::from(aligned) * w;
                                entry.rotation_weight += w;
                            }
                        }
                        TrackTarget::Scale(node) => {
                            if let Some(v) = track.sample_vec3(sample_time) {
                                let entry = blend_entry_mut(blend_slots, blend_entries, node);
                                entry.scale_sum += v * w;
                                entry.scale_weight += w;
                            }
                        }
                        TrackTarget::MorphWeights(node) => {
                            if track.sample_morph_weights(sample_time, morph_scratch) {
                                let entry = blend_entry_mut(blend_slots, blend_entries, node);
                                let needed = morph_scratch.len();
                                if entry.morph_len < needed {
                                    let new_start = morph_accum.len();
                                    morph_accum.resize(new_start + needed, 0.0);
                                    for k in 0..entry.morph_len {
                                        morph_accum[new_start + k] =
                                            morph_accum[entry.morph_start + k];
                                    }
                                    entry.morph_start = new_start;
                                    entry.morph_len = needed;
                                }
                                let dst_slice =
                                    &mut morph_accum[entry.morph_start..entry.morph_start + needed];
                                for (dst, &src) in dst_slice.iter_mut().zip(morph_scratch.iter()) {
                                    *dst += src * w;
                                }
                                entry.morph_weight += w;
                            }
                        }
                        TrackTarget::MaterialOpacity(node) => {
                            if let Some(s) = track.sample_scalar(sample_time) {
                                let entry = blend_entry_mut(blend_slots, blend_entries, node);
                                entry.opacity_sum += s * w;
                                entry.opacity_weight += w;
                            }
                        }
                        TrackTarget::MaterialEmissive(node) => {
                            if let Some(s) = track.sample_scalar(sample_time) {
                                let entry = blend_entry_mut(blend_slots, blend_entries, node);
                                entry.emissive_sum += s * w;
                                entry.emissive_weight += w;
                            }
                        }
                    }
                }
            }

            if finished_once {
                action.playing = false;
            }
        }

        for &(node, acc) in blend_entries.iter() {
            let pos = (acc.translation_weight > 1e-6)
                .then(|| acc.translation_sum / acc.translation_weight);
            let rot = (acc.rotation_weight > 1e-6)
                .then(|| safe_normalize_quat(Quat::from_vec4(acc.rotation_sum)));
            let scl = (acc.scale_weight > 1e-6).then(|| acc.scale_sum / acc.scale_weight);
            if pos.is_some() || rot.is_some() || scl.is_some() {
                let _ = scene.set_trs_if_changed(node, pos, rot, scl);
            }

            if acc.morph_weight > 1e-6 && acc.morph_len > 0 {
                let inv = 1.0 / acc.morph_weight;
                let slice = &mut morph_accum[acc.morph_start..acc.morph_start + acc.morph_len];
                for v in slice.iter_mut() {
                    *v *= inv;
                }
                scene.set_morph_weights(node, slice);
            }

            if (acc.opacity_weight > 1e-6 || acc.emissive_weight > 1e-6)
                && let Some(mat) = scene.material_mut_unchecked(node)
            {
                if acc.opacity_weight > 1e-6 {
                    mat.opacity = (acc.opacity_sum / acc.opacity_weight).clamp(0.0, 1.0);
                }
                if acc.emissive_weight > 1e-6 {
                    mat.emissive = (acc.emissive_sum / acc.emissive_weight).max(0.0);
                }
            }
        }
        for &(node, _) in blend_entries.iter() {
            if let Some(slot) = blend_slots.get_mut(node.index()) {
                *slot = u32::MAX;
            }
        }
    }
}

#[inline]
fn blend_entry_mut<'a>(
    blend_slots: &mut Vec<u32>,
    blend_entries: &'a mut Vec<(NodeId, NodeBlendAccum)>,
    node: NodeId,
) -> &'a mut NodeBlendAccum {
    let n_idx = node.index();
    if n_idx >= blend_slots.len() {
        blend_slots.resize(n_idx + 1, u32::MAX);
    }
    let slot = blend_slots[n_idx];
    if slot != u32::MAX {
        let entry_idx = slot as usize;
        if blend_entries[entry_idx].0 == node {
            return &mut blend_entries[entry_idx].1;
        }
        if let Some(found) = blend_entries.iter().position(|(id, _)| *id == node) {
            return &mut blend_entries[found].1;
        }
        let next = blend_entries.len();
        blend_entries.push((node, NodeBlendAccum::default()));
        return &mut blend_entries[next].1;
    }
    let next = blend_entries.len();
    blend_slots[n_idx] = next as u32;
    blend_entries.push((node, NodeBlendAccum::default()));
    &mut blend_entries[next].1
}

#[derive(Clone, Copy)]
enum Segment {
    Clamped(usize),
    Span {
        i0: usize,
        i1: usize,
        dt: f32,
        t: f32,
    },
}

fn locate_segment(times: &[f32], query_time: f32) -> Option<Segment> {
    if times.is_empty() {
        return None;
    }
    let time = if query_time.is_finite() {
        query_time
    } else {
        times[0]
    };
    if times.len() == 1 || time <= times[0] {
        return Some(Segment::Clamped(0));
    }
    let last = times.len() - 1;
    if time >= times[last] {
        return Some(Segment::Clamped(last));
    }
    let upper = times.partition_point(|&tk| tk <= time);
    let i1 = upper.clamp(1, last);
    let i0 = i1 - 1;
    let dt = times[i1] - times[i0];
    if !dt.is_finite() || dt <= 1e-12 {
        return Some(Segment::Clamped(i0));
    }
    let t = ((time - times[i0]) / dt).clamp(0.0, 1.0);
    Some(Segment::Span { i0, i1, dt, t })
}

#[inline]
fn hermite_weights(dt: f32, t: f32) -> (f32, f32, f32, f32) {
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = dt * (t3 - 2.0 * t2 + t);
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = dt * (t3 - t2);
    (h00, h10, h01, h11)
}

#[inline]
fn safe_normalize_quat(q: Quat) -> Quat {
    let v = Vec4::from(q);
    let len_sq = v.length_squared();
    if !len_sq.is_finite() || len_sq <= 1e-12 {
        Quat::IDENTITY
    } else if (len_sq - 1.0).abs() <= 2e-6 {
        q
    } else {
        Quat::from_vec4(v / len_sq.sqrt())
    }
}

#[inline]
fn slerp_shortest(a: Quat, b: Quat, t: f32) -> Quat {
    let qa = safe_normalize_quat(a);
    let mut qb = safe_normalize_quat(b);
    if qa.dot(qb) < 0.0 {
        qb = -qb;
    }
    let out = Vec4::from(qa.slerp(qb, t.clamp(0.0, 1.0)));
    let len_sq = out.length_squared();
    if len_sq.is_finite() && len_sq > 1e-12 {
        Quat::from_vec4(out / len_sq.sqrt())
    } else {
        Quat::IDENTITY
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};

    use super::*;
    use crate::camera::Ray;
    use crate::geometry::{BoxGeometry, MeshData, Vertex};
    use crate::material::StandardMaterial;
    use crate::scene::Transform;
    use crate::skin::{MorphTarget, Skeleton, SkinnedMesh};
    use crate::world::Mesh;

    fn dummy_node() -> NodeId {
        let mut s = Scene::new();
        s.add_group("n", Transform::IDENTITY)
    }

    #[test]
    fn keyframe_vec3_step_linear_and_cubic_spline_evaluate_and_clamp() {
        let node = dummy_node();
        let times = vec![0.5, 1.5, 3.5];
        let vals = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 4.0, -2.0),
            Vec3::new(6.0, 0.0, 2.0),
        ];

        // Linear: clamping + multi-segment non-uniform dt interpolation.
        let linear = KeyframeTrack::translation(node, times.clone(), vals.clone());
        assert_eq!(linear.target.node(), node);
        assert!((linear.duration() - 3.5).abs() < 1e-6);
        assert!((linear.sample_vec3(-1.0).expect("clamp lo") - vals[0]).length() < 1e-6);
        assert!((linear.sample_vec3(0.5).expect("exact k0") - vals[0]).length() < 1e-6);
        assert!(
            (linear.sample_vec3(1.0).expect("mid 0..1") - Vec3::new(1.0, 2.0, -1.0)).length()
                < 1e-6
        );
        assert!(
            (linear.sample_vec3(2.5).expect("mid 1..2") - Vec3::new(4.0, 2.0, 0.0)).length() < 1e-6
        );
        assert!((linear.sample_vec3(9.0).expect("clamp hi") - vals[2]).length() < 1e-6);

        // Step: holds previous keyframe until exact next timestamp.
        let step = linear.with_interpolation(Interpolation::Step);
        assert!((step.sample_vec3(0.49).expect("before") - vals[0]).length() < 1e-6);
        assert!((step.sample_vec3(1.499).expect("hold k0") - vals[0]).length() < 1e-6);
        assert!((step.sample_vec3(1.5).expect("at k1") - vals[1]).length() < 1e-6);
        assert!((step.sample_vec3(3.499).expect("hold k1") - vals[1]).length() < 1e-6);
        assert!((step.sample_vec3(3.5).expect("at k2") - vals[2]).length() < 1e-6);

        // CubicSpline over [0.0, 2.0] (dt = 2.0) with non-zero tangents:
        // v0 = (0, 0, 0), m0 = (0, 3, 0); v1 = (2, 0, 0), m1 = (0, -3, 0).
        // At time = 1.0 (t = 0.5, dt = 2.0):
        // h00 = 0.5, h10 = 2 * 0.125 = 0.25, h01 = 0.5, h11 = 2 * (-0.125) = -0.25
        // p(0.5) = 0.5*(0,0,0) + 0.25*(0,3,0) + 0.5*(2,0,0) - 0.25*(0,-3,0) = (1.0, 1.5, 0.0).
        let cubic = KeyframeTrack::translation_cubic(
            node,
            vec![0.0, 2.0],
            vec![
                [
                    Vec3::new(99.0, 99.0, 99.0),
                    Vec3::ZERO,
                    Vec3::new(0.0, 3.0, 0.0),
                ],
                [
                    Vec3::new(0.0, -3.0, 0.0),
                    Vec3::new(2.0, 0.0, 0.0),
                    Vec3::new(-99.0, -99.0, -99.0),
                ],
            ],
        );
        // Clamping before/after must return v0 / v1, ignoring unused outer tangents!
        assert!((cubic.sample_vec3(-0.5).expect("clamp0") - Vec3::ZERO).length() < 1e-6);
        assert!(
            (cubic.sample_vec3(2.5).expect("clamp1") - Vec3::new(2.0, 0.0, 0.0)).length() < 1e-6
        );
        let mid = cubic.sample_vec3(1.0).expect("cubic mid");
        assert!(
            (mid - Vec3::new(1.0, 1.5, 0.0)).length() < 1e-5,
            "got {mid}"
        );
    }

    #[test]
    fn keyframe_quat_takes_shortest_arc_across_antipodal_signs_and_cubic() {
        let node = dummy_node();
        let q0 = Quat::IDENTITY;
        // Negate the 90-degree rotation quaternion so raw dot(q0, q1_neg) < 0!
        let q1_pos = Quat::from_rotation_y(FRAC_PI_2);
        let q1_neg = -q1_pos;
        assert!(q0.dot(q1_neg) < 0.0);

        let track = KeyframeTrack::rotation(node, vec![0.0, 1.0], vec![q0, q1_neg]);
        let mid = track.sample_quat(0.5).expect("slerp mid");
        assert!((mid.length() - 1.0).abs() < 1e-5);
        let expected = Quat::from_rotation_y(FRAC_PI_4);
        assert!(
            (mid * Vec3::X - expected * Vec3::X).length() < 1e-5,
            "shortest arc failed: {:?}",
            mid * Vec3::X
        );

        // Exact antipode (-IDENTITY) represents identical orientation and must not produce NaN.
        let antipode_track = KeyframeTrack::rotation(node, vec![0.0, 1.0], vec![q0, -q0]);
        let anti_mid = antipode_track.sample_quat(0.5).expect("antipode");
        assert!(anti_mid.is_finite());
        assert!((anti_mid * Vec3::Z - Vec3::Z).length() < 1e-5);

        // CubicSpline rotation with antipodal second keyframe and zero tangents.
        let zero_q = Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);
        let rot_cubic = KeyframeTrack::rotation_cubic(
            node,
            vec![0.0, 1.0],
            vec![[zero_q, q0, zero_q], [zero_q, q1_neg, zero_q]],
        );
        let cubic_mid = rot_cubic.sample_quat(0.5).expect("cubic quat mid");
        assert!((cubic_mid.length() - 1.0).abs() < 1e-5);
        assert!((cubic_mid * Vec3::X - expected * Vec3::X).length() < 1e-4);
    }

    #[test]
    fn keyframe_multi_channel_morph_weights_step_linear_and_cubic() {
        let node = dummy_node();
        let linear = KeyframeTrack::morph_weights(
            node,
            vec![0.0, 1.0, 2.0],
            3,
            vec![
                0.0, 1.0, 0.2, // t = 0
                1.0, 0.0, 0.6, // t = 1
                0.5, 0.5, 1.0, // t = 2
            ],
        );
        let w_mid = linear.sample_morph_weights_vec(0.5).expect("morph mid");
        assert_eq!(w_mid.len(), 3);
        assert!((w_mid[0] - 0.5).abs() < 1e-6);
        assert!((w_mid[1] - 0.5).abs() < 1e-6);
        assert!((w_mid[2] - 0.4).abs() < 1e-6);

        let step = linear.with_interpolation(Interpolation::Step);
        let w_step = step.sample_morph_weights_vec(0.95).expect("morph step");
        assert!((w_step[0] - 0.0).abs() < 1e-6);
        assert!((w_step[1] - 1.0).abs() < 1e-6);

        // 2-channel cubic morph weights over [0, 1] with zero tangents -> at t=0.5, h00=0.5, h01=0.5.
        let cubic = KeyframeTrack::morph_weights_cubic(
            node,
            vec![0.0, 1.0],
            2,
            vec![
                0.0, 0.0, // in_0
                0.2, 0.8, // val_0
                0.0, 0.0, // out_0
                0.0, 0.0, // in_1
                0.6, 0.0, // val_1
                0.0, 0.0, // out_1
            ],
        );
        let wc = cubic.sample_morph_weights_vec(0.5).expect("cubic morph");
        assert!((wc[0] - 0.4).abs() < 1e-6);
        assert!((wc[1] - 0.4).abs() < 1e-6);
    }

    #[test]
    fn mixer_once_loop_ping_pong_and_crossfade_handoff() {
        let mut scene = Scene::new();
        let node = scene.add_mesh(Mesh::new(BoxGeometry::cube(1.0), StandardMaterial::gold()));

        let clip = AnimationClip::new(
            "slide",
            vec![
                KeyframeTrack::translation(
                    node,
                    vec![0.0, 1.0],
                    vec![Vec3::ZERO, Vec3::new(10.0, 0.0, 0.0)],
                ),
                KeyframeTrack::opacity(node, vec![0.0, 1.0], vec![1.0, 0.2]),
                KeyframeTrack::emissive(node, vec![0.0, 1.0], vec![0.0, 2.0]),
            ],
        );
        assert!((clip.duration - 1.0).abs() < 1e-6);

        // 1. LoopMode::Once clamps at end, applies end pose, and stops playing.
        let mut mixer = AnimationMixer::new();
        let clip_id = mixer.add_clip(clip);
        let once_act = mixer.play_once(clip_id);
        mixer.update(0.4, &mut scene);
        assert!((scene.world_position(node).x - 4.0).abs() < 1e-5);
        assert!(mixer.action(once_act).expect("act").playing);

        mixer.update(0.9, &mut scene);
        assert!((scene.world_position(node).x - 10.0).abs() < 1e-5);
        assert!((scene.meshes()[0].material.opacity - 0.2).abs() < 1e-5);
        assert!((scene.meshes()[0].material.emissive - 2.0).abs() < 1e-5);
        assert!(!mixer.action(once_act).expect("stopped").playing);

        // Once stopped, manual scene edits are no longer overwritten.
        scene.transform_mut(node).expect("tr").position.x = 42.0;
        mixer.update(0.5, &mut scene);
        assert!((scene.world_position(node).x - 42.0).abs() < 1e-5);

        // 2. LoopMode::Loop wraps cleanly past duration.
        let loop_act = mixer.play(clip_id);
        mixer.update(1.25, &mut scene);
        assert!((scene.world_position(node).x - 2.5).abs() < 1e-5);
        mixer.stop(loop_act);

        // 3. LoopMode::PingPong bounces 0 -> 1 -> 0 -> 1 across steps.
        let pp_act = mixer.play_ping_pong(clip_id);
        mixer.update(0.75, &mut scene); // forward at 0.75
        assert!((scene.world_position(node).x - 7.5).abs() < 1e-5);
        mixer.update(0.50, &mut scene); // elapsed 1.25 -> reflected to 0.75
        assert!((scene.world_position(node).x - 7.5).abs() < 1e-5);
        mixer.update(0.50, &mut scene); // elapsed 1.75 -> reflected to 0.25
        assert!((scene.world_position(node).x - 2.5).abs() < 1e-5);
        mixer.update(0.50, &mut scene); // elapsed 2.25 -> forward again at 0.25
        assert!((scene.world_position(node).x - 2.5).abs() < 1e-5);
        mixer.stop(pp_act);

        // 4. Two-clip crossfade weight handoff over 4 * 0.25s steps.
        let pose_x = mixer.add_clip(
            AnimationClip::new(
                "pose_x",
                vec![
                    KeyframeTrack::translation(
                        node,
                        vec![0.0, 2.0],
                        vec![Vec3::new(4.0, 0.0, 0.0), Vec3::new(4.0, 0.0, 0.0)],
                    ),
                    KeyframeTrack::rotation(
                        node,
                        vec![0.0, 2.0],
                        vec![Quat::IDENTITY, Quat::IDENTITY],
                    ),
                ],
            )
            .with_duration(2.0),
        );
        let pose_y = mixer.add_clip(
            AnimationClip::new(
                "pose_y",
                vec![
                    KeyframeTrack::translation(
                        node,
                        vec![0.0, 2.0],
                        vec![Vec3::new(0.0, 4.0, 0.0), Vec3::new(0.0, 4.0, 0.0)],
                    ),
                    KeyframeTrack::rotation(
                        node,
                        vec![0.0, 2.0],
                        vec![
                            -Quat::from_rotation_z(FRAC_PI_2),
                            -Quat::from_rotation_z(FRAC_PI_2),
                        ],
                    ),
                ],
            )
            .with_duration(2.0),
        );

        let a = mixer.play(pose_x);
        let b = mixer.play(pose_y);
        mixer.crossfade(a, b, 1.0);

        mixer.update(0.25, &mut scene);
        assert!((mixer.action(a).expect("a").weight - 0.75).abs() < 1e-5);
        assert!((mixer.action(b).expect("b").weight - 0.25).abs() < 1e-5);
        assert!((scene.world_position(node) - Vec3::new(3.0, 1.0, 0.0)).length() < 1e-5);

        mixer.update(0.25, &mut scene);
        assert!((mixer.action(a).expect("a").weight - 0.50).abs() < 1e-5);
        assert!((mixer.action(b).expect("b").weight - 0.50).abs() < 1e-5);
        assert!((scene.world_position(node) - Vec3::new(2.0, 2.0, 0.0)).length() < 1e-5);
        // Hemisphere-aligned quaternion blend at 50/50 gives +45 deg around Z!
        let rot_mid = scene.graph().node(node).expect("node").transform.rotation;
        assert!((rot_mid * Vec3::X - Quat::from_rotation_z(FRAC_PI_4) * Vec3::X).length() < 1e-4);

        mixer.update(0.25, &mut scene);
        assert!((scene.world_position(node) - Vec3::new(1.0, 3.0, 0.0)).length() < 1e-5);

        mixer.update(0.25, &mut scene);
        assert!(!mixer.action(a).expect("a done").playing);
        assert!(mixer.action(a).expect("a zero").weight.abs() < 1e-6);
        assert!(mixer.action(b).expect("b playing").playing);
        assert!((mixer.action(b).expect("b full").weight - 1.0).abs() < 1e-6);
        assert!((scene.world_position(node) - Vec3::new(0.0, 4.0, 0.0)).length() < 1e-5);
    }

    /// Builds a 3-ring vertical segmented square prism (`y in 0..=2`, half-width `0.2`) skinned to
    /// `bone0` (base `0..1`) and `bone1` (tip `1..2`) for exact raycast verification.
    fn build_two_bone_prism() -> (MeshData, Vec<[u16; 4]>, Vec<[f32; 4]>) {
        let ys = [0.0_f32, 1.0, 2.0];
        let corners = [[-0.2_f32, -0.2], [0.2, -0.2], [0.2, 0.2], [-0.2, 0.2]];
        let mut vertices = Vec::with_capacity(12);
        let mut joints = Vec::with_capacity(12);
        let mut weights = Vec::with_capacity(12);

        for (ri, &y) in ys.iter().enumerate() {
            let (j, w) = match ri {
                0 => ([0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]),
                1 => ([0, 1, 0, 0], [0.5, 0.5, 0.0, 0.0]),
                _ => ([1, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]),
            };
            for &[x, z] in &corners {
                let n = Vec3::new(x, 0.0, z).normalize().to_array();
                vertices.push(Vertex::new([x, y, z], n, [0.5, y * 0.5]));
                joints.push(j);
                weights.push(w);
            }
        }

        let mut indices = Vec::new();
        // Side quads between ring 0..1 and ring 1..2 (CCW outward when viewed from outside).
        // Ring corners around Y from +Y view: 0=(-x,-z), 1=(+x,-z), 2=(+x,+z), 3=(-x,+z).
        // Front face (+Z) is edge (3 -> 2): bottom (b+3, b+2), top (t+3, t+2) -> CCW outward +Z is (b+3, b+2, t+2), (b+3, t+2, t+3).
        let side_edges = [(3_u16, 2_u16), (2, 1), (1, 0), (0, 3)];
        for ring in 0..2_u16 {
            let b = ring * 4;
            let t = (ring + 1) * 4;
            for (c0, c1) in side_edges {
                indices.extend_from_slice(&[b + c0, b + c1, t + c1, b + c0, t + c1, t + c0]);
            }
        }
        // Top cap (+Y) on ring 2 (8..12) and bottom cap (-Y) on ring 0 (0..4).
        indices.extend_from_slice(&[8 + 3, 8 + 2, 8 + 1, 8 + 3, 8 + 1, 8]);
        indices.extend_from_slice(&[0, 1, 2, 0, 2, 3]);

        (MeshData::new(vertices, indices), joints, weights)
    }

    #[test]
    fn end_to_end_mixer_animates_two_bone_skinned_mesh_and_updates_raycast_picking() {
        let mut scene = Scene::new();
        let bone0 = scene.add_group("bone0", Transform::from_xyz(0.0, 0.0, 0.0));
        let bone1 = scene.add_group_to(bone0, "bone1", Transform::from_xyz(0.0, 1.0, 0.0));

        let bind_worlds = scene.graph().world_matrices();
        let skeleton = Skeleton::from_bind_world_matrices(vec![bone0, bone1], &bind_worlds);
        let (base_mesh, joints, weights) = build_two_bone_prism();

        // Include a subtle morph target on the tip ring too so morph + skinning compose end-to-end!
        let mut tip_stretch = vec![[0.0_f32; 3]; base_mesh.vertices.len()];
        for delta in &mut tip_stretch[8..12] {
            *delta = [0.0, 0.2, 0.0];
        }
        let skinned_id = scene.add_skinned_mesh(
            SkinnedMesh::new(
                base_mesh,
                joints,
                weights,
                skeleton,
                StandardMaterial::gold(),
            )
            .with_name("arm")
            .with_morph_targets(
                vec![MorphTarget::new("lengthen_tip", tip_stretch)],
                vec![0.0],
            ),
        );

        let unbent_tip_ray = Ray::new(Vec3::new(0.0, 1.85, 5.0), Vec3::NEG_Z);
        let bent_tip_ray = Ray::new(Vec3::new(0.95, 1.0, 5.0), Vec3::NEG_Z);
        let base_ray = Ray::new(Vec3::new(0.0, 0.4, 5.0), Vec3::NEG_Z);

        // In bind pose, the vertical tip at (0, 1.85) is hit and the +X region (0.95, 1.0) is empty.
        assert_eq!(scene.pick(&unbent_tip_ray).map(|h| h.tag), Some(skinned_id));
        assert!(scene.pick(&bent_tip_ray).is_none());

        // Animate bone1 rotating -90 deg around Z (bending tip from +Y over to +X) and morph weight 0 -> 1.
        let clip = AnimationClip::new(
            "bend_arm",
            vec![
                KeyframeTrack::rotation(
                    bone1,
                    vec![0.0, 1.0],
                    vec![Quat::IDENTITY, Quat::from_rotation_z(-FRAC_PI_2)],
                ),
                KeyframeTrack::morph_weights(skinned_id, vec![0.0, 1.0], 1, vec![0.0, 1.0]),
            ],
        );
        let mut mixer = AnimationMixer::new();
        let clip_id = mixer.add_clip(clip);
        mixer.play_once(clip_id);

        let generation = |scene: &Scene| {
            let skinned = scene.skinned_mesh(skinned_id).expect("skinned");
            skinned.morph_generation
        };
        let at_rest = generation(&scene);
        mixer.update(0.5, &mut scene);
        let halfway = generation(&scene);
        mixer.update(0.5, &mut scene);

        assert_eq!(scene.morph_weights(skinned_id), Some([1.0_f32].as_slice()));
        assert!(at_rest < halfway && halfway < generation(&scene));

        // After bending 90 deg to +X (with +0.2 lengthened tip -> x reaches 1.2 along y ≈ 1.0):
        // 1. Unbent tip (0, 1.85) is now completely empty -> raycast misses!
        assert!(
            scene.pick(&unbent_tip_ray).is_none(),
            "unbent tip should miss after 90-deg bend"
        );
        // 2. Newly bent tip at (0.95, 1.0) is hit cleanly by both Scene::pick and Scene::raycaster!
        let bent_hit = scene
            .pick(&bent_tip_ray)
            .expect("bent tip must hit after 90-deg bend");
        assert_eq!(bent_hit.tag, skinned_id);
        assert!((bent_hit.point.z - 0.2).abs() < 1e-4);
        assert!(bent_hit.normal.z > 0.99);

        let caster_hit = scene
            .raycaster()
            .cast(&bent_tip_ray)
            .expect("raycaster bent tip hit");
        assert_eq!(caster_hit.tag, skinned_id);
        assert!((caster_hit.distance - bent_hit.distance).abs() < 1e-5);

        // 3. Base rooted to bone0 at (0, 0.4) still hits!
        assert_eq!(scene.pick(&base_ray).map(|h| h.tag), Some(skinned_id));
    }
}
