//! A colour hook of a project, as its own code would hold it: a monochrome film with colour patches
//! ([`Film`], [`FilmPatch`]) whose shader is `film.wgsl`.

use relic_core::glam::Vec3;
use relic_core::{ColorHookValues, Scene};
use relic_render::ColorHook;

/// The hook to install on a renderer.
pub(crate) fn film_hook() -> Option<ColorHook> {
    Some(
        ColorHook::new(include_str!("film.wgsl"))
            .expect("the film follows the rules of a colour hook"),
    )
}

/// Switches the film of a scene, whose plain background it grades as the sky.
pub(crate) trait Filmed {
    fn set_film(&mut self, film: Option<Film>);
}

impl Filmed for Scene {
    fn set_film(&mut self, film: Option<Film>) {
        let background = self.background;
        self.set_color_hook_values(film.map(|film| film.values()));
        self.set_clear_color(film.map(|film| film.grade_sky(background)));
    }
}

/// Rec. 709 luminance weights of linear RGB.
const LUMA: Vec3 = Vec3::new(0.2126, 0.7152, 0.0722);
/// Linear grey that [`Film::contrast`] leaves where it is.
const PIVOT: f32 = 0.18;
/// Smallest share of a patch's radius that fades, so that its edge always has a slope.
const MIN_SOFTNESS: f32 = 1e-3;

fn unit(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// `value` within `-1.0..=1.0`, and `0.0` when it is not a number.
fn signed_unit(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// A soft world-space sphere in which a [`Film`] keeps the colour of the scene, or, with a
/// negative strength, one that stays grey inside the patches that keep it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FilmPatch {
    /// World-space centre.
    pub(crate) center: Vec3,
    /// Radius in world units, at which the last colour is gone. `0.0` turns the patch off.
    pub(crate) radius: f32,
    /// Share of the radius over which the colour fades out (`0.0..=1.0`): at `0.0` the edge is
    /// hard, at `1.0` the colour fades from the centre on.
    pub(crate) softness: f32,
    /// How much colour the patch keeps (`0.0..=1.0`). A negative strength (`-1.0..0.0`) takes
    /// that share of the colour away again that other patches keep there.
    pub(crate) strength: f32,
}

impl FilmPatch {
    /// A patch that keeps no colour.
    pub(crate) const NONE: Self = Self {
        center: Vec3::ZERO,
        radius: 0.0,
        softness: 0.0,
        strength: 0.0,
    };

    /// A patch of full strength whose outer half fades (`softness` `0.5`).
    pub(crate) const fn new(center: Vec3, radius: f32) -> Self {
        Self {
            center,
            radius,
            softness: 0.5,
            strength: 1.0,
        }
    }

    /// A patch that takes all colour away inside the patches that keep it, for an object that is
    /// to stay grey wherever it is. Where nothing keeps colour it changes nothing.
    pub(crate) const fn drain(center: Vec3, radius: f32) -> Self {
        Self::new(center, radius).with_strength(-1.0)
    }

    /// Sets the share of the radius that fades (`0.0..=1.0`).
    #[must_use]
    pub(crate) const fn with_softness(mut self, softness: f32) -> Self {
        self.softness = softness;
        self
    }

    /// Sets how much colour the patch keeps (`0.0..=1.0`) or takes away (`-1.0..0.0`).
    #[must_use]
    pub(crate) const fn with_strength(mut self, strength: f32) -> Self {
        self.strength = strength;
        self
    }

    /// Whether the patch changes anything: it has a finite centre, a radius and a strength.
    pub(crate) fn is_active(&self) -> bool {
        self.center.is_finite()
            && self.radius.is_finite()
            && self.radius > 0.0
            && signed_unit(self.strength) != 0.0
    }

    /// World distance over which the colour fades out at the edge.
    pub(crate) fn fade_distance(&self) -> f32 {
        self.radius * unit(self.softness).max(MIN_SOFTNESS)
    }

    /// How much colour the patch keeps at `p` (`0.0..=1.0`), or takes away (`-1.0..=0.0`).
    pub(crate) fn weight_at(&self, p: Vec3) -> f32 {
        if !self.is_active() {
            return 0.0;
        }
        let t = ((self.radius - p.distance(self.center)) / self.fade_distance()).clamp(0.0, 1.0);
        signed_unit(self.strength) * t * t * (3.0 - 2.0 * t)
    }
}

impl Default for FilmPatch {
    fn default() -> Self {
        Self::NONE
    }
}

/// Draws a scene in neutral grey, except inside a few [`FilmPatch`]es, where it keeps its colour.
///
/// Overlapping patches do not add up: the strongest one counts at each point, less what the strongest
/// [`FilmPatch::drain`] takes away there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Film {
    /// How far colour is taken away outside the patches (`0.0..=1.0`). `0.0` changes nothing.
    pub(crate) grey: f32,
    /// **Linear** RGB the grey is multiplied by (`[1.0; 3]` is neutral).
    pub(crate) tint: [f32; 3],
    /// Strength of a faint grain on grey surfaces (`0.0..=1.0`). It is fixed to the world and
    /// does not move; it fades out within a few world units of the camera, where its cells
    /// would become smaller than a pixel.
    pub(crate) grain: f32,
    /// Contrast of the grey around a linear `0.18` (`1.0` leaves it as it is).
    pub(crate) contrast: f32,
    /// The places that keep their colour; unused entries are [`FilmPatch::NONE`].
    pub(crate) patches: [FilmPatch; Self::MAX_PATCHES],
}

impl Film {
    /// Most patches a film holds.
    pub(crate) const MAX_PATCHES: usize = 8;

    /// Distance from the camera, in world units, at which the sky and the background count.
    pub(crate) const SKY_DISTANCE: f32 = 1.0e6;

    /// Neutral grey everywhere: no patches, no grain, unchanged contrast.
    pub(crate) const fn new() -> Self {
        Self {
            grey: 1.0,
            tint: [1.0; 3],
            grain: 0.0,
            contrast: 1.0,
            patches: [FilmPatch::NONE; Self::MAX_PATCHES],
        }
    }

    /// Sets how far colour is taken away outside the patches (`0.0..=1.0`).
    #[must_use]
    pub(crate) const fn with_grey(mut self, grey: f32) -> Self {
        self.grey = grey;
        self
    }

    /// Sets the **linear** RGB the grey is multiplied by.
    #[must_use]
    pub(crate) const fn with_tint(mut self, tint: [f32; 3]) -> Self {
        self.tint = tint;
        self
    }

    /// Sets the strength of the grain (`0.0..=1.0`).
    #[must_use]
    pub(crate) const fn with_grain(mut self, grain: f32) -> Self {
        self.grain = grain;
        self
    }

    /// Sets the contrast of the grey (`1.0` leaves it as it is).
    #[must_use]
    pub(crate) const fn with_contrast(mut self, contrast: f32) -> Self {
        self.contrast = contrast;
        self
    }

    /// Adds a patch in the first unused entry; without one the film stays as it is.
    #[must_use]
    pub(crate) fn with_patch(mut self, patch: FilmPatch) -> Self {
        if let Some(free) = self.patches.iter_mut().find(|slot| !slot.is_active()) {
            *free = patch;
        }
        self
    }

    /// Replaces all patches; entries beyond [`Self::MAX_PATCHES`] are dropped.
    #[must_use]
    pub(crate) fn with_patches(mut self, patches: &[FilmPatch]) -> Self {
        self.patches = [FilmPatch::NONE; Self::MAX_PATCHES];
        for (slot, patch) in self.patches.iter_mut().zip(patches) {
            *slot = *patch;
        }
        self
    }

    /// How much of its colour the scene keeps at `p`: `1.0` in the middle of a full-strength
    /// patch, `1.0 - grey` outside all of them. The shaders use the same weight.
    pub(crate) fn colour_at(&self, p: Vec3) -> f32 {
        let (kept, lost) = self
            .patches
            .iter()
            .fold((0.0_f32, 0.0_f32), |(kept, lost), patch| {
                let weight = patch.weight_at(p);
                (kept.max(weight), lost.max(-weight))
            });
        1.0 - unit(self.grey) * (1.0 - kept * (1.0 - lost))
    }

    /// The **linear** `rgb` as the film shows it at `p`, without the grain.
    pub(crate) fn grade(&self, rgb: [f32; 3], p: Vec3) -> [f32; 3] {
        let film = 1.0 - self.colour_at(p);
        if film <= 0.0 {
            return rgb;
        }
        let rgb = Vec3::from_array(rgb);
        let mut luma = rgb.dot(LUMA).max(0.0);
        let contrast = self.effective_contrast();
        if (contrast - 1.0).abs() > f32::EPSILON {
            luma = PIVOT * (luma / PIVOT).powf(contrast);
        }
        rgb.lerp(self.effective_tint() * luma, film).to_array()
    }

    /// The **linear** `rgb` of the sky or the background as the film shows it.
    pub(crate) fn grade_sky(&self, rgb: [f32; 3]) -> [f32; 3] {
        self.grade(rgb, Vec3::X * Self::SKY_DISTANCE)
    }

    /// [`Self::contrast`] as the shaders use it: positive, and `1.0` when it is not a number.
    pub(crate) fn effective_contrast(&self) -> f32 {
        if self.contrast.is_finite() {
            self.contrast.clamp(0.1, 8.0)
        } else {
            1.0
        }
    }

    /// [`Self::tint`] as the shaders use it: finite and not negative.
    pub(crate) fn effective_tint(&self) -> Vec3 {
        Vec3::from_array(
            self.tint
                .map(|c| if c.is_finite() { c.max(0.0) } else { 1.0 }),
        )
    }

    /// [`Self::grain`] as the shaders use it, within `0.0..=1.0`.
    pub(crate) fn effective_grain(&self) -> f32 {
        unit(self.grain)
    }

    /// [`Self::grey`] as the shaders use it, within `0.0..=1.0`.
    pub(crate) fn effective_grey(&self) -> f32 {
        unit(self.grey)
    }
}

impl Film {
    /// What `film.wgsl` reads. Patches that change nothing are left out.
    pub(crate) fn values(&self) -> ColorHookValues {
        let mut values = [[0.0; 4]; 2 + 2 * Self::MAX_PATCHES];
        let mut count = 0;
        for patch in self.patches.iter().filter(|patch| patch.is_active()) {
            let strength = signed_unit(patch.strength);
            values[2 + 2 * count] = patch.center.extend(patch.radius).to_array();
            values[3 + 2 * count] = [1.0 / patch.fade_distance(), strength, 0.0, 0.0];
            count += 1;
        }
        values[0] = [
            self.effective_grey(),
            count as f32,
            self.effective_grain(),
            self.effective_contrast(),
        ];
        values[1] = self.effective_tint().extend(0.0).to_array();
        ColorHookValues::new(values)
    }
}

impl Default for Film {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_patch_keeps_colour_inside_and_fades_smoothly_to_its_radius() {
        let patch = FilmPatch::new(Vec3::new(1.0, 2.0, 3.0), 2.0).with_softness(0.5);
        let at = |d: f32| patch.weight_at(patch.center + Vec3::X * d);
        assert_eq!(at(0.0), 1.0);
        assert_eq!(at(1.0), 1.0, "the inner half is untouched");
        assert!(
            (at(1.5) - 0.5).abs() < 1e-6,
            "smoothstep is half way at 0.5"
        );
        assert_eq!(at(2.0), 0.0);
        assert_eq!(at(9.0), 0.0);
        let mut last = 1.0;
        for i in 0..=40 {
            let weight = at(i as f32 * 0.05);
            assert!(weight <= last);
            last = weight;
        }
    }

    #[test]
    fn a_hard_edge_and_odd_numbers_stay_finite() {
        let hard = FilmPatch::new(Vec3::ZERO, 1.0).with_softness(0.0);
        assert_eq!(hard.weight_at(Vec3::X * 0.99), 1.0);
        assert_eq!(hard.weight_at(Vec3::X * 1.01), 0.0);
        for patch in [
            FilmPatch::NONE,
            FilmPatch::new(Vec3::ZERO, -1.0),
            FilmPatch::new(Vec3::ZERO, f32::NAN),
            FilmPatch::new(Vec3::NAN, 1.0),
            FilmPatch::new(Vec3::ZERO, 1.0).with_strength(f32::NAN),
        ] {
            assert!(!patch.is_active(), "{patch:?}");
            assert_eq!(patch.weight_at(Vec3::ZERO), 0.0, "{patch:?}");
        }
        let odd = Film::new()
            .with_grain(f32::NAN)
            .with_contrast(f32::INFINITY)
            .with_tint([f32::NAN, -1.0, 2.0]);
        assert_eq!(odd.effective_grain(), 0.0);
        assert_eq!(odd.effective_contrast(), 1.0);
        assert_eq!(odd.effective_tint(), Vec3::new(1.0, 0.0, 2.0));
        assert_eq!(odd.with_grey(f32::NAN).colour_at(Vec3::ZERO), 1.0);
    }

    #[test]
    fn the_strongest_patch_counts_and_grey_scales_what_is_lost() {
        let film = Film::new()
            .with_patch(FilmPatch::new(Vec3::ZERO, 1.0).with_strength(0.4))
            .with_patch(FilmPatch::new(Vec3::ZERO, 2.0).with_strength(0.7));
        assert!((film.colour_at(Vec3::ZERO) - 0.7).abs() < 1e-6);
        assert_eq!(film.colour_at(Vec3::X * 5.0), 0.0);
        let half = film.with_grey(0.5);
        assert!((half.colour_at(Vec3::X * 5.0) - 0.5).abs() < 1e-6);
        assert!((half.colour_at(Vec3::ZERO) - 0.85).abs() < 1e-6);
        assert_eq!(film.with_grey(0.0).colour_at(Vec3::X * 5.0), 1.0);
    }

    #[test]
    fn patches_fill_free_entries_and_never_overflow() {
        let patch = FilmPatch::new(Vec3::ONE, 1.0);
        let mut film = Film::new();
        assert!(film.patches.iter().all(|p| !p.is_active()));
        for _ in 0..Film::MAX_PATCHES + 3 {
            film = film.with_patch(patch);
        }
        assert_eq!(film.patches, [patch; Film::MAX_PATCHES]);
        let replaced = film.with_patches(&[patch.with_strength(0.5)]);
        assert_eq!(replaced.patches.iter().filter(|p| p.is_active()).count(), 1);
    }

    #[test]
    fn grading_gives_neutral_grey_outside_and_the_same_colour_inside() {
        let film = Film::new().with_patch(FilmPatch::new(Vec3::ZERO, 1.0));
        let red = [0.8, 0.05, 0.02];
        assert_eq!(film.grade(red, Vec3::ZERO), red);
        let [r, g, b] = film.grade(red, Vec3::X * 4.0);
        assert!((r - g).abs() < 1e-6 && (g - b).abs() < 1e-6);
        assert!((r - Vec3::from_array(red).dot(LUMA)).abs() < 1e-6);
        assert_eq!(film.grade_sky(red), film.grade(red, Vec3::X * 4.0));

        let pivot = [PIVOT; 3];
        let harsh = Film::new().with_contrast(1.6);
        assert!((harsh.grade(pivot, Vec3::ZERO)[0] - PIVOT).abs() < 1e-6);
        assert!(harsh.grade([0.05; 3], Vec3::ZERO)[0] < 0.05);
        assert!(harsh.grade([0.6; 3], Vec3::ZERO)[0] > 0.6);
        let sepia = Film::new().with_tint([1.0, 0.8, 0.6]);
        let [r, g, b] = sepia.grade([0.5; 3], Vec3::ZERO);
        assert!((r - 0.5).abs() < 1e-6 && (g - 0.4).abs() < 1e-6 && (b - 0.3).abs() < 1e-6);
    }

    #[test]
    fn a_drain_takes_colour_away_only_where_a_patch_keeps_it() {
        let drain = FilmPatch::drain(Vec3::X, 0.5).with_softness(0.2);
        assert!(drain.is_active());
        let film = Film::new()
            .with_patch(FilmPatch::new(Vec3::ZERO, 4.0))
            .with_patch(drain);
        assert_eq!(film.colour_at(Vec3::ZERO), 1.0);
        assert_eq!(film.colour_at(Vec3::X), 0.0);
        assert_eq!(film.colour_at(Vec3::X * 1.6), 1.0);
        let half = film.with_patches(&[FilmPatch::new(Vec3::ZERO, 4.0), drain.with_strength(-0.5)]);
        assert!((half.colour_at(Vec3::X) - 0.5).abs() < 1e-6);
        let alone = Film::new().with_grey(0.7).with_patch(drain);
        assert!(
            (alone.colour_at(Vec3::X) - 0.3).abs() < 1e-6,
            "grey is grey"
        );
        assert!((alone.colour_at(Vec3::ZERO) - 0.3).abs() < 1e-6);
    }
}
