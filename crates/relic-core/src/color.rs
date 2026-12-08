//! sRGB ↔ linear color helpers. Relic GPU passes take **linear** RGB; author colors in sRGB.

/// An RGB triple with channels in `0.0..=1.0`.
pub type Rgb = [f32; 3];

/// Decodes a `0xRRGGBB` hex literal into sRGB channels in `0.0..=1.0`.
#[inline]
pub fn hex_rgb(hex: u32) -> Rgb {
    [
        ((hex >> 16) & 0xff) as f32 / 255.0,
        ((hex >> 8) & 0xff) as f32 / 255.0,
        (hex & 0xff) as f32 / 255.0,
    ]
}

/// Converts one sRGB-encoded channel to linear light.
#[inline]
pub fn srgb_channel_to_linear(c: f32) -> f32 {
    if c <= 0.040_45 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Converts one linear-light channel to sRGB encoding.
#[inline]
pub fn linear_channel_to_srgb(c: f32) -> f32 {
    let c = c.max(0.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Converts an sRGB triple to linear light.
#[inline]
pub fn srgb_to_linear(c: Rgb) -> Rgb {
    [
        srgb_channel_to_linear(c[0]),
        srgb_channel_to_linear(c[1]),
        srgb_channel_to_linear(c[2]),
    ]
}

/// Converts a linear-light triple to sRGB encoding.
#[inline]
pub fn linear_to_srgb(c: Rgb) -> Rgb {
    [
        linear_channel_to_srgb(c[0]),
        linear_channel_to_srgb(c[1]),
        linear_channel_to_srgb(c[2]),
    ]
}

/// Linearly interpolates two RGB triples (`t = 0` → `a`, `t = 1` → `b`).
#[inline]
pub fn mix_rgb(a: Rgb, b: Rgb, t: f32) -> Rgb {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// Multiplies every channel by `f`, clamping to `0.0..=1.0`.
#[inline]
pub fn shade_rgb(c: Rgb, f: f32) -> Rgb {
    [
        (c[0] * f).clamp(0.0, 1.0),
        (c[1] * f).clamp(0.0, 1.0),
        (c[2] * f).clamp(0.0, 1.0),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_linear_roundtrip() {
        for i in 0..=20 {
            let v = i as f32 / 20.0;
            let back = linear_channel_to_srgb(srgb_channel_to_linear(v));
            assert!((back - v).abs() < 1e-4, "{v} -> {back}");
        }
    }

    #[test]
    fn hex_decodes_channels() {
        let [r, g, b] = hex_rgb(0xff8000);
        assert!((r - 1.0).abs() < 1e-6);
        assert!((g - 128.0 / 255.0).abs() < 1e-6);
        assert!(b.abs() < 1e-6);
    }
}
