//! What a humanoid looks like: [`HumanoidBodyParams`], [`HairStyle`] and [`Outfit`].

use relic_core::math::hash;

/// Hair cut worn by a humanoid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HairStyle {
    /// No scalp hair.
    Bald,
    /// Millimeter-short hair that follows the skull.
    Buzz,
    /// Short sides with a swept, fuller top.
    #[default]
    Short,
    /// Chin-length hair that covers the ears.
    Bob,
    /// Hair pulled back tightly into a knot.
    Bun,
    /// Hair pulled back into a hanging tail.
    Ponytail,
}

impl HairStyle {
    /// Every style, from least to most hair.
    pub const ALL: [Self; 6] = [
        Self::Bald,
        Self::Buzz,
        Self::Short,
        Self::Bob,
        Self::Bun,
        Self::Ponytail,
    ];
}

/// Upper-body garment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TopStyle {
    /// Sleeveless athletic top.
    Tank,
    /// T-shirt with sleeves to the middle of the upper arm.
    #[default]
    Tee,
    /// Shirt with sleeves to the wrist.
    LongSleeve,
}

/// Lower-body garment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BottomStyle {
    /// Shorts that end above the knee.
    Shorts,
    /// Trousers that end at the ankle.
    #[default]
    Trousers,
}

/// What is worn on the feet.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Footwear {
    /// Bare feet with sculpted toes.
    Barefoot,
    /// Low sneakers with a contrasting sole.
    #[default]
    Sneakers,
}

/// Clothes cut from the body surface, so that they fit every body shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Outfit {
    /// Upper-body garment.
    pub top: TopStyle,
    /// Lower-body garment.
    pub bottom: BottomStyle,
    /// What is worn on the feet.
    pub footwear: Footwear,
    /// sRGB hex color of the top.
    pub top_hex: u32,
    /// sRGB hex color of the bottom.
    pub bottom_hex: u32,
    /// sRGB hex color of the footwear.
    pub footwear_hex: u32,
}

impl Default for Outfit {
    fn default() -> Self {
        Self {
            top: TopStyle::Tee,
            bottom: BottomStyle::Trousers,
            footwear: Footwear::Sneakers,
            top_hex: 0x4a6d8c,
            bottom_hex: 0x2b303a,
            footwear_hex: 0xc9c6bf,
        }
    }
}

impl Outfit {
    /// T-shirt, trousers and sneakers.
    pub fn casual() -> Self {
        Self::default()
    }

    /// Tank top, shorts and bare feet: the outfit that shows most of the anatomy.
    pub fn athletic() -> Self {
        Self {
            top: TopStyle::Tank,
            bottom: BottomStyle::Shorts,
            footwear: Footwear::Barefoot,
            top_hex: 0x3a4658,
            bottom_hex: 0x23344d,
            ..Self::default()
        }
    }

    /// Sets the garments.
    #[must_use]
    pub const fn with_garments(mut self, top: TopStyle, bottom: BottomStyle) -> Self {
        self.top = top;
        self.bottom = bottom;
        self
    }

    /// Sets the footwear.
    #[must_use]
    pub const fn with_footwear(mut self, footwear: Footwear) -> Self {
        self.footwear = footwear;
        self
    }

    /// Sets the sRGB hex colors of the top, the bottom and the footwear.
    #[must_use]
    pub const fn with_colors(mut self, top: u32, bottom: u32, footwear: u32) -> Self {
        self.top_hex = top;
        self.bottom_hex = bottom;
        self.footwear_hex = footwear;
        self
    }
}

/// Phenotype and appearance of a humanoid for [`super::build_humanoid`].
///
/// The body axes are interpretable and independent (stature, sex, age, muscle, weight and
/// proportions), in the manner of the Anny body model. All shapes are adults.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HumanoidBodyParams {
    /// Standing height from sole to crown in meters (`1.40..=2.10`).
    pub height: f32,
    /// Sexual dimorphism of the skeleton and soft tissue: `0.0` masculine, `1.0` feminine.
    pub femininity: f32,
    /// Age in years (`18.0..=90.0`): posture, facial tissue, and graying hair.
    pub age: f32,
    /// Muscle volume and definition (`0.0..=1.0`).
    pub musculature: f32,
    /// Soft-tissue mass (`0.0..=1.0`), carried where the sex of the body carries it.
    pub weight: f32,
    /// Shoulder breadth multiplier (`0.70..=1.35`).
    pub shoulder_ratio: f32,
    /// Leg length multiplier (`0.80..=1.20`); the torso takes up the difference.
    pub leg_ratio: f32,
    /// Head size multiplier (`0.75..=1.35`).
    pub head_scale: f32,
    /// Breadth of the lower jaw (`0.0..=1.0`).
    pub jaw_width: f32,
    /// Prominence and length of the nose (`0.0..=1.0`).
    pub nose_size: f32,
    /// Fullness of the lips (`0.0..=1.0`).
    pub lip_fullness: f32,
    /// Skin sRGB hex color.
    pub skin_hex: u32,
    /// Iris sRGB hex color.
    pub eye_hex: u32,
    /// Hair cut.
    pub hair: HairStyle,
    /// Hair sRGB hex color before graying.
    pub hair_hex: u32,
    /// Clothes.
    pub outfit: Outfit,
    /// Mesh spacing on the torso in meters; the face, hands and feet are proportionally finer
    /// (`None` picks a spacing for close-ups).
    pub voxel_size: Option<f32>,
}

impl Default for HumanoidBodyParams {
    fn default() -> Self {
        Self {
            height: 1.76,
            femininity: 0.0,
            age: 30.0,
            musculature: 0.50,
            weight: 0.35,
            shoulder_ratio: 1.0,
            leg_ratio: 1.0,
            head_scale: 1.0,
            jaw_width: 0.50,
            nose_size: 0.50,
            lip_fullness: 0.50,
            skin_hex: 0xc98f6c,
            eye_hex: 0x4f7a94,
            hair: HairStyle::Short,
            hair_hex: 0x33231a,
            outfit: Outfit::default(),
            voxel_size: None,
        }
    }
}

const SKIN_TONES: [u32; 8] = [
    0xe8bfa2, 0xdcab88, 0xc98f6c, 0xb87b57, 0xa06745, 0x835236, 0x68402b, 0x4e3022,
];
const HAIR_TONES: [u32; 6] = [0x17120f, 0x2a1b13, 0x45301f, 0x6b4a2c, 0x9a7344, 0x7a3d20];
const EYE_TONES: [u32; 5] = [0x4a2f1d, 0x6b4a2a, 0x6f7a4c, 0x4f7a94, 0x7c8b95];
const CLOTH_TONES: [u32; 8] = [
    0x4a6d8c, 0x8c4a45, 0x5d7356, 0xd8d3c7, 0x2b303a, 0xb08a4e, 0x6a5a7d, 0x7d848c,
];

impl HumanoidBodyParams {
    /// A lean adult of average stature.
    pub fn new() -> Self {
        Self::default()
    }

    /// A plausible random adult; equal seeds give equal people.
    ///
    /// Traits that go together stay together: stature follows the sex of the body, and hair
    /// color follows skin tone.
    pub fn random(seed: u32) -> Self {
        // Folded to stay inside the range where the sine hash is well behaved.
        let index = (seed.wrapping_mul(0x9e37_79b1) >> 18) as i32;
        let u = |channel: i32| hash(index, channel);
        // Bell-shaped in `-1.0..=1.0`.
        let bell = |channel: i32| (u(channel) + u(channel + 50) + u(channel + 90)) / 1.5 - 1.0;
        let pick = |tones: &[u32], x: f32| {
            let last = tones.len() - 1;
            tones[((x * tones.len() as f32) as usize).min(last)]
        };

        let femininity = if u(1) < 0.5 {
            0.04 + 0.16 * u(2)
        } else {
            0.80 + 0.20 * u(2)
        };
        let feminine = femininity > 0.5;
        let skin = u(3);
        // Dark skin and light hair rarely meet.
        let hair_tone = u(4) * (1.0 - 0.75 * skin);
        let hair = match (feminine, (u(5) * 4.0) as u32) {
            (true, 0) => HairStyle::Bob,
            (true, 1) => HairStyle::Bun,
            (true, 2) => HairStyle::Ponytail,
            (_, 3) if !feminine => HairStyle::Buzz,
            _ => HairStyle::Short,
        };
        let age = 19.0 + 56.0 * u(6) * u(7).max(0.35);
        let outfit = Outfit {
            top: match (u(8) * 3.0) as u32 {
                0 => TopStyle::LongSleeve,
                1 if feminine => TopStyle::Tank,
                _ => TopStyle::Tee,
            },
            bottom: if u(9) < 0.3 {
                BottomStyle::Shorts
            } else {
                BottomStyle::Trousers
            },
            footwear: Footwear::Sneakers,
            top_hex: pick(&CLOTH_TONES, u(10)),
            bottom_hex: [0x2b303a, 0x3a4a63, 0x59524a, 0x20242b][((u(11) * 4.0) as usize).min(3)],
            footwear_hex: pick(&[0xc9c6bf, 0x33363c, 0x9a9da3], u(12)),
        };
        Self::new()
            .with_femininity(femininity)
            .with_height(1.775 - 0.135 * femininity + 0.13 * bell(13))
            .with_age(age)
            .with_musculature(0.48 - 0.16 * femininity + 0.35 * bell(14))
            .with_weight(0.40 + 0.38 * bell(15))
            .with_shoulder_ratio(1.0 + 0.05 * bell(16))
            .with_leg_ratio(1.0 + 0.04 * bell(17))
            .with_head_scale(1.0 + 0.03 * bell(18))
            .with_jaw_width(0.5 + 0.45 * bell(19))
            .with_nose_size(0.5 + 0.45 * bell(20))
            .with_lip_fullness(0.45 + 0.20 * skin + 0.35 * bell(21))
            .with_skin_hex(pick(&SKIN_TONES, skin))
            .with_eye_hex(pick(&EYE_TONES, u(22) * (1.0 - 0.8 * skin)))
            .with_hair(hair, pick(&HAIR_TONES, hair_tone))
            .with_outfit(outfit)
    }

    /// Every axis brought into its documented range.
    pub(super) fn clamped(&self) -> Self {
        let p = self
            .with_height(self.height)
            .with_femininity(self.femininity)
            .with_age(self.age)
            .with_musculature(self.musculature)
            .with_weight(self.weight)
            .with_shoulder_ratio(self.shoulder_ratio)
            .with_leg_ratio(self.leg_ratio)
            .with_head_scale(self.head_scale)
            .with_jaw_width(self.jaw_width)
            .with_nose_size(self.nose_size)
            .with_lip_fullness(self.lip_fullness);
        match p.voxel_size {
            Some(voxel) => p.with_voxel_size(voxel),
            None => p,
        }
    }

    /// Sets the standing height in meters (clamped to `1.40..=2.10`).
    #[must_use]
    pub fn with_height(mut self, height: f32) -> Self {
        self.height = height.clamp(1.40, 2.10);
        self
    }

    /// Sets the sexual dimorphism, `0.0` masculine to `1.0` feminine.
    #[must_use]
    pub fn with_femininity(mut self, femininity: f32) -> Self {
        self.femininity = femininity.clamp(0.0, 1.0);
        self
    }

    /// Sets the age in years (clamped to `18.0..=90.0`).
    #[must_use]
    pub fn with_age(mut self, years: f32) -> Self {
        self.age = years.clamp(18.0, 90.0);
        self
    }

    /// Sets the muscle volume (`0.0..=1.0`).
    #[must_use]
    pub fn with_musculature(mut self, musculature: f32) -> Self {
        self.musculature = musculature.clamp(0.0, 1.0);
        self
    }

    /// Sets the soft-tissue mass (`0.0..=1.0`).
    #[must_use]
    pub fn with_weight(mut self, weight: f32) -> Self {
        self.weight = weight.clamp(0.0, 1.0);
        self
    }

    /// Sets the shoulder breadth multiplier (`0.70..=1.35`).
    #[must_use]
    pub fn with_shoulder_ratio(mut self, ratio: f32) -> Self {
        self.shoulder_ratio = ratio.clamp(0.70, 1.35);
        self
    }

    /// Sets the leg length multiplier (`0.80..=1.20`).
    #[must_use]
    pub fn with_leg_ratio(mut self, ratio: f32) -> Self {
        self.leg_ratio = ratio.clamp(0.80, 1.20);
        self
    }

    /// Sets the head size multiplier (`0.75..=1.35`).
    #[must_use]
    pub fn with_head_scale(mut self, scale: f32) -> Self {
        self.head_scale = scale.clamp(0.75, 1.35);
        self
    }

    /// Sets the breadth of the lower jaw (`0.0..=1.0`).
    #[must_use]
    pub fn with_jaw_width(mut self, jaw_width: f32) -> Self {
        self.jaw_width = jaw_width.clamp(0.0, 1.0);
        self
    }

    /// Sets the size of the nose (`0.0..=1.0`).
    #[must_use]
    pub fn with_nose_size(mut self, nose_size: f32) -> Self {
        self.nose_size = nose_size.clamp(0.0, 1.0);
        self
    }

    /// Sets the fullness of the lips (`0.0..=1.0`).
    #[must_use]
    pub fn with_lip_fullness(mut self, fullness: f32) -> Self {
        self.lip_fullness = fullness.clamp(0.0, 1.0);
        self
    }

    /// Sets the skin sRGB hex color.
    #[must_use]
    pub const fn with_skin_hex(mut self, skin_hex: u32) -> Self {
        self.skin_hex = skin_hex;
        self
    }

    /// Sets the iris sRGB hex color.
    #[must_use]
    pub const fn with_eye_hex(mut self, eye_hex: u32) -> Self {
        self.eye_hex = eye_hex;
        self
    }

    /// Sets the hair cut and its sRGB hex color.
    #[must_use]
    pub const fn with_hair(mut self, style: HairStyle, hex: u32) -> Self {
        self.hair = style;
        self.hair_hex = hex;
        self
    }

    /// Sets the clothes.
    #[must_use]
    pub const fn with_outfit(mut self, outfit: Outfit) -> Self {
        self.outfit = outfit;
        self
    }

    /// Sets the mesh spacing on the torso in meters (`0.008..=0.030`).
    #[must_use]
    pub fn with_voxel_size(mut self, voxel_size: f32) -> Self {
        self.voxel_size = Some(voxel_size.clamp(0.008, 0.030));
        self
    }
}
