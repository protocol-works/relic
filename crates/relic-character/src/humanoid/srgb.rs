//! Fast 8-bit sRGB encoding of baked texels.

use std::sync::OnceLock;

/// Encodes a linear channel as an 8-bit sRGB texel, by table: baking a map does it millions of
/// times, and a power each time would cost more than all else about a plain texel.
pub(super) fn encode_srgb(linear: f32) -> u8 {
    static ENCODER: OnceLock<Encoder> = OnceLock::new();
    ENCODER.get_or_init(Encoder::new).encode(linear)
}

/// The transfer function itself, rounded to the nearest byte.
fn exact(linear: f32) -> u8 {
    let v = linear.clamp(0.0, 1.0);
    let s = if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5) as u8
}

struct Encoder {
    /// Smallest value that encodes to each byte.
    from: [f32; 256],
    /// The byte at the start of each of the equal steps between zero and one.
    first: Vec<u8>,
}

impl Encoder {
    /// A power of two, so that scaling by it is exact. No step spans more than two bytes.
    const STEPS: usize = 4096;

    fn new() -> Self {
        let from = std::array::from_fn(|byte| {
            // The bits of positive floats sort like their values.
            let (mut below, mut at) = (0, 1.0_f32.to_bits());
            while below < at {
                let middle = below + (at - below) / 2;
                if usize::from(exact(f32::from_bits(middle))) < byte {
                    below = middle + 1;
                } else {
                    at = middle;
                }
            }
            f32::from_bits(at)
        });
        let first = (0..=Self::STEPS)
            .map(|i| exact(i as f32 / Self::STEPS as f32))
            .collect();
        Self { from, first }
    }

    fn encode(&self, linear: f32) -> u8 {
        let v = linear.clamp(0.0, 1.0);
        let mut byte = self.first[(v * Self::STEPS as f32) as usize];
        while byte < 255 && v >= self.from[usize::from(byte) + 1] {
            byte += 1;
        }
        byte
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_equals_the_transfer_function() {
        let one = 1.0_f32.to_bits();
        let spread = (0..=one).step_by(1009);
        // Every step of the output, one representable value at a time.
        let steps = Encoder::new().from.map(f32::to_bits);
        let around = steps
            .iter()
            .flat_map(|&at| at.saturating_sub(40)..=(at + 40).min(one));
        for bits in spread.chain(around) {
            let v = f32::from_bits(bits);
            assert_eq!(encode_srgb(v), exact(v), "at {v:e}");
        }
        for v in [-1.0, -0.0, 1.0, 7.0, f32::INFINITY, f32::NAN] {
            assert_eq!(encode_srgb(v), exact(v), "at {v}");
        }
    }
}
