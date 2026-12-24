//! Feature-driven non-human creature builder ([`CreatureBlueprint`], [`build_creature`]).
//!
//! Supports arbitrary multi-legged body plans (`1` biped, `2` quadruped, `3` hexapod, `4` arachnid)
//! with configurable spine pitch/arch, torso bulk, upper/lower limb lengths, knee/hock bend
//! polarity, lateral arthropod splay, optional fore-arms, multi-segment tails, sculpted heads,
//! snouts, jaws, curved [`crate::sdf::SdfPrimitive::HornArc`] horns/mandibles/ears, dorsal ridges,
//! and PBR surface presets.

mod synth;

use crate::character::{CreatureMaterialPreset, GeneratedCharacter};

pub use synth::build_creature;

/// Parametric morphology and material blueprint for [`build_creature`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CreatureBlueprint {
    /// Overall uniform creature scale multiplier (`0.40..=2.50`, default `1.0`).
    pub scale: f32,
    /// Axial spine length from pelvis to anterior thorax in meters (`0.35..=2.20`).
    pub spine_length: f32,
    /// Spine elevation angle in radians (`0.0` = horizontal quadruped/hexapod, `~1.30` = upright biped).
    pub spine_pitch: f32,
    /// Dorsal spine arch camber in meters (`-0.25..=0.35`).
    pub spine_arch: f32,
    /// Muscular bulk / ribcage & limb thickness (`0.0..=1.0`, default `0.55`).
    pub bulk: f32,
    /// Number of bilateral walking leg pairs (`1` biped, `2` quadruped, `3` hexapod, `4` arachnid).
    pub leg_pairs: u8,
    /// Proximal leg segment length (femur / humerus) in meters.
    pub upper_leg_length: f32,
    /// Distal leg segment length (tibia / radius) in meters.
    pub lower_leg_length: f32,
    /// Lateral stance splay & outward arthropod knee arch (`0.0..=1.20`).
    pub leg_splay: f32,
    /// Per-pair sagittal knee/hock bend polarity (`+1.0` = forward `+Z`, `-1.0` = backward `-Z`).
    pub bend_polarity: [f32; 4],
    /// Whether an upright biped also carries articulated fore-arms (`shoulder -> elbow -> hand`).
    pub has_arms: bool,
    /// Number of articulated tail segments (`0..=6`).
    pub tail_segments: u8,
    /// Total tail length in meters.
    pub tail_length: f32,
    /// Neck length in meters.
    pub neck_length: f32,
    /// Cranium base radius in meters.
    pub head_size: f32,
    /// Muzzle / snout projection length in meters (`0.0` = flat face).
    pub snout_length: f32,
    /// Lower mandible fullness (`0.0..=1.0`).
    pub jaw_size: f32,
    /// Curved horn / antler / mandible arc length in meters (`0.0` = none).
    pub horn_length: f32,
    /// Horn arc curvature in `1/m`.
    pub horn_curvature: f32,
    /// Outward horn splay angle in radians.
    pub horn_splay: f32,
    /// Pointed ear / crest length in meters (`0.0` = none).
    pub ear_length: f32,
    /// Dorsal spine ridge / fin prominence (`0.0..=1.0`).
    pub dorsal_ridge: f32,
    /// Surface PBR material preset.
    pub material_preset: CreatureMaterialPreset,
    /// Primary body albedo sRGB hex.
    pub body_hex: u32,
    /// Secondary sheen / iridescence / accent sRGB hex.
    pub accent_hex: u32,
    /// Glowing / expressive eye sRGB hex.
    pub eye_hex: u32,
    /// Optional explicit Surface Nets voxel spacing in meters (`None` = automatic).
    pub voxel_size: Option<f32>,
}

impl Default for CreatureBlueprint {
    fn default() -> Self {
        Self::quadruped_hound()
    }
}

impl CreatureBlueprint {
    /// Sleek, muscular lupine tracker hound (`2` leg pairs, digitigrade haunches, snout, ears, 4-bone tail).
    pub const fn quadruped_hound() -> Self {
        Self {
            scale: 1.0,
            spine_length: 0.92,
            spine_pitch: 0.04,
            spine_arch: 0.06,
            bulk: 0.55,
            leg_pairs: 2,
            upper_leg_length: 0.36,
            lower_leg_length: 0.37,
            leg_splay: 0.22,
            bend_polarity: [-1.0, -1.0, -1.0, -1.0],
            has_arms: false,
            tail_segments: 4,
            tail_length: 0.62,
            neck_length: 0.28,
            head_size: 0.125,
            snout_length: 0.18,
            jaw_size: 0.55,
            horn_length: 0.0,
            horn_curvature: 0.0,
            horn_splay: 0.0,
            ear_length: 0.15,
            dorsal_ridge: 0.28,
            material_preset: CreatureMaterialPreset::OrganicHide,
            body_hex: 0x784426,
            accent_hex: 0xc98a55,
            eye_hex: 0xffb838,
            voxel_size: None,
        }
    }

    /// Exotic 6-legged arthropod carapace stalker (`3` splayed leg pairs, arched chitin thorax,
    /// curved scythe mandibles, segmented tail, iridescent obsidian chitin & bioluminescent eyes).
    pub const fn hexapod_stalker() -> Self {
        Self {
            scale: 1.0,
            spine_length: 1.05,
            spine_pitch: 0.02,
            spine_arch: 0.11,
            bulk: 0.52,
            leg_pairs: 3,
            upper_leg_length: 0.42,
            lower_leg_length: 0.50,
            leg_splay: 0.78,
            bend_polarity: [0.35, 0.0, -0.35, -0.5],
            has_arms: false,
            tail_segments: 4,
            tail_length: 0.68,
            neck_length: 0.16,
            head_size: 0.12,
            snout_length: 0.11,
            jaw_size: 0.40,
            horn_length: 0.35,
            horn_curvature: 3.6,
            horn_splay: 0.68,
            ear_length: 0.0,
            dorsal_ridge: 0.65,
            material_preset: CreatureMaterialPreset::ObsidianChitin,
            body_hex: 0x162238,
            accent_hex: 0x38e2ff,
            eye_hex: 0xff6b2b,
            voxel_size: None,
        }
    }

    /// Imposing upright digitigrade horned sentinel biped (`1` leg pair + muscular clawed fore-arms,
    /// broad barrel chest, sweeping ram/bull horns, dorsal plates, counter-tail, weathered stone/bark).
    pub const fn horned_biped() -> Self {
        Self {
            scale: 1.0,
            spine_length: 0.74,
            spine_pitch: 1.32,
            spine_arch: -0.06,
            bulk: 0.68,
            leg_pairs: 1,
            upper_leg_length: 0.44,
            lower_leg_length: 0.45,
            leg_splay: 0.28,
            bend_polarity: [1.0, 1.0, 1.0, 1.0],
            has_arms: true,
            tail_segments: 4,
            tail_length: 0.72,
            neck_length: 0.20,
            head_size: 0.135,
            snout_length: 0.15,
            jaw_size: 0.68,
            horn_length: 0.46,
            horn_curvature: 3.1,
            horn_splay: 0.94,
            ear_length: 0.11,
            dorsal_ridge: 0.62,
            material_preset: CreatureMaterialPreset::WeatheredStoneBark,
            body_hex: 0x4e463d,
            accent_hex: 0xc8a962,
            eye_hex: 0xff9429,
            voxel_size: None,
        }
    }

    /// Builds this creature blueprint into a [`GeneratedCharacter`].
    #[inline]
    pub fn build(&self) -> GeneratedCharacter {
        build_creature(self)
    }

    /// Sets uniform scale multiplier (`0.40..=2.50`).
    #[inline]
    #[must_use]
    pub fn with_scale(mut self, scale: f32) -> Self {
        self.scale = scale.clamp(0.40, 2.50);
        self
    }

    /// Sets axial spine length (`0.35..=2.20 m`).
    #[inline]
    #[must_use]
    pub fn with_spine_length(mut self, length: f32) -> Self {
        self.spine_length = length.clamp(0.35, 2.20);
        self
    }

    /// Sets spine pitch elevation in radians (`-0.2..=1.55`).
    #[inline]
    #[must_use]
    pub fn with_spine_pitch(mut self, pitch: f32) -> Self {
        self.spine_pitch = pitch.clamp(-0.2, 1.55);
        self
    }

    /// Sets dorsal spine arch camber (`-0.25..=0.35 m`).
    #[inline]
    #[must_use]
    pub fn with_spine_arch(mut self, arch: f32) -> Self {
        self.spine_arch = arch.clamp(-0.25, 0.35);
        self
    }

    /// Sets muscular bulk / thickness (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn with_bulk(mut self, bulk: f32) -> Self {
        self.bulk = bulk.clamp(0.0, 1.0);
        self
    }

    /// Sets number of walking leg pairs (`1..=4`: biped, quadruped, hexapod, arachnid).
    #[inline]
    #[must_use]
    pub fn with_leg_pairs(mut self, leg_pairs: u8) -> Self {
        self.leg_pairs = leg_pairs.clamp(1, 4);
        self
    }

    /// Sets proximal and distal leg segment lengths in meters.
    #[inline]
    #[must_use]
    pub fn with_limb_lengths(mut self, upper: f32, lower: f32) -> Self {
        self.upper_leg_length = upper.clamp(0.12, 1.20);
        self.lower_leg_length = lower.clamp(0.12, 1.20);
        self
    }

    /// Sets lateral leg splay factor (`0.0..=1.20`).
    #[inline]
    #[must_use]
    pub fn with_leg_splay(mut self, splay: f32) -> Self {
        self.leg_splay = splay.clamp(0.0, 1.20);
        self
    }

    /// Sets per-pair sagittal knee/hock bend polarity (`+1.0` forward, `-1.0` backward).
    #[inline]
    #[must_use]
    pub const fn with_bend_polarity(mut self, polarity: [f32; 4]) -> Self {
        self.bend_polarity = polarity;
        self
    }

    /// Enables or disables fore-arms (primarily for upright bipeds).
    #[inline]
    #[must_use]
    pub const fn with_arms(mut self, has_arms: bool) -> Self {
        self.has_arms = has_arms;
        self
    }

    /// Configures tail segment count (`0..=6`) and length in meters.
    #[inline]
    #[must_use]
    pub fn with_tail(mut self, segments: u8, length: f32) -> Self {
        self.tail_segments = segments.min(6);
        self.tail_length = length.clamp(0.0, 2.0);
        self
    }

    /// Configures neck length, cranium size, and snout length in meters.
    #[inline]
    #[must_use]
    pub fn with_head(mut self, neck_length: f32, head_size: f32, snout_length: f32) -> Self {
        self.neck_length = neck_length.clamp(0.04, 0.90);
        self.head_size = head_size.clamp(0.05, 0.40);
        self.snout_length = snout_length.clamp(0.0, 0.50);
        self
    }

    /// Configures curved [`crate::sdf::SdfPrimitive::HornArc`] horns (`length = 0.0` disables horns).
    #[inline]
    #[must_use]
    pub fn with_horns(mut self, length: f32, curvature: f32, splay: f32) -> Self {
        self.horn_length = length.clamp(0.0, 1.10);
        self.horn_curvature = curvature.clamp(-8.0, 8.0);
        self.horn_splay = splay.clamp(0.0, 1.45);
        self
    }

    /// Sets dorsal spine ridge prominence (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn with_dorsal_ridge(mut self, ridge: f32) -> Self {
        self.dorsal_ridge = ridge.clamp(0.0, 1.0);
        self
    }

    /// Sets the surface material preset and `(body_hex, accent_hex, eye_hex)` palette.
    #[inline]
    #[must_use]
    pub const fn with_palette(
        mut self,
        preset: CreatureMaterialPreset,
        body_hex: u32,
        accent_hex: u32,
        eye_hex: u32,
    ) -> Self {
        self.material_preset = preset;
        self.body_hex = body_hex;
        self.accent_hex = accent_hex;
        self.eye_hex = eye_hex;
        self
    }

    /// Overrides Surface Nets voxel size in meters (`>= 0.008`).
    #[inline]
    #[must_use]
    pub fn with_voxel_size(mut self, voxel_size: f32) -> Self {
        self.voxel_size = Some(voxel_size.max(0.008));
        self
    }
}
