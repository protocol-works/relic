//! Opt-in secondary height-contrasted PBR material layer ([`MaterialLayer`], [`LayerBlendMode`])
//! blended over a base [`StandardMaterial`].
//!
//! Enables crisp, physically-based two-layer surface composition — moss over stone, snow on
//! alpine rock, iron-oxide rust in metal pits, desert dust on ruins, or standing rainwater puddles
//! — with full albedo, roughness, metallic, normal-flattening, and moisture-fringe wetness
//! interpolation at zero extra cost when [`StandardMaterial::layer`] is `None`.

use glam::Vec3;

use crate::color::{hex_rgb, srgb_to_linear};

use super::StandardMaterial;

/// Spatial/surface signal driving where a secondary [`MaterialLayer`] blends over a base
/// [`StandardMaterial`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MaterialLayerBlend {
    /// Accumulates on upward-facing world surfaces (`world_normal.y >= slope_threshold`),
    /// modulated by base height/AO cavities and 3D procedural FBM noise (snow, moss, dust).
    #[default]
    WorldUpSlope,
    /// Blends across a world-space `Y` elevation band centered at `slope_threshold` (in metres)
    /// over signed [`MaterialLayer::height_span`] (`> 0.0` accumulates above threshold like an
    /// alpine snowline; `< 0.0` accumulates below threshold like rising damp or tide-line moss).
    Height,
    /// Concentrates inside base height/AO recesses and micro-cavities first (`1.0 - height`),
    /// gated by [`MaterialLayer::slope_threshold`] (rust in pits, mortar/grout, standing puddles).
    Cavity,
    /// Driven by per-fragment roughness-map alpha mask (when a roughness texture is bound) or
    /// vertex-interpolated `uv.y` mask weight (`0.0..=1.0`), sharpened by height contrast.
    VertexMask,
}

/// Alias for [`MaterialLayerBlend`].
pub type LayerBlendMode = MaterialLayerBlend;

impl MaterialLayerBlend {
    /// Integer mode tag (`0..=3`) consumed by the WGSL `eval_material_layer` shader helper.
    #[inline]
    #[must_use]
    pub const fn shader_id(self) -> u32 {
        match self {
            Self::WorldUpSlope => 0,
            Self::Height => 1,
            Self::Cavity => 2,
            Self::VertexMask => 3,
        }
    }
}

/// Opt-in secondary height-contrasted PBR material layer blended over a [`StandardMaterial`] in
/// Relic's `CoatedSurface` and `FullPhysical` fragment shaders (`surface_detail` variant).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialLayer {
    /// **Linear** RGB base color (diffuse albedo for dielectric layers, specular `F0` for metals).
    pub color: [f32; 3],
    /// Perceptual surface roughness of the secondary layer in `0.04..=1.0`.
    pub roughness: f32,
    /// Metallic factor of the secondary layer in `0.0..=1.0` (`0.0` = dielectric, `1.0` = metal).
    pub metallic: f32,
    /// Overall layer coverage weight in `0.0..=1.0` (`0.0` disables the layer).
    pub coverage: f32,
    /// Mask signal mode controlling where the secondary layer appears.
    pub blend_mode: LayerBlendMode,
    /// Height-blend contrast sharpness in `0.0..=1.0` (`0.0` = soft smoothstep cross-fade,
    /// `0.85..=0.98` = razor-crisp height-contrasted cut where crevices fill before stone peaks).
    pub blend_contrast: f32,
    /// Upward world-normal `N.y` threshold (`-1.0..=1.0`) for [`LayerBlendMode::WorldUpSlope`]
    /// and [`LayerBlendMode::Cavity`], world-space `Y` elevation threshold in metres for
    /// [`LayerBlendMode::Height`], or mask threshold bias (`-1.0..=1.0`) for
    /// [`LayerBlendMode::VertexMask`].
    pub slope_threshold: f32,
    /// Signed world-space `Y` transition span in metres used by [`LayerBlendMode::Height`]
    /// (`> 0.0` blends in *above* `slope_threshold`; `< 0.0` blends in *below* `slope_threshold`).
    pub height_span: f32,
    /// World-space 3D procedural FBM noise frequency in cycles per metre (`0.0` disables noise).
    pub noise_scale: f32,
    /// Amplitude of 3D procedural FBM noise breakup in `0.0..=1.0`.
    pub noise_strength: f32,
    /// Strength with which the secondary layer flattens underlying base micro-normals toward the
    /// macro geometric normal in `0.0..=1.0` (`0.95` for flat puddles, `0.65` for thick snow).
    pub normal_flatten: f32,
    /// Extra physical wetness / water-film saturation (`0.0..=1.0`) added across the layer and its
    /// immediate porous fringe (`0.0` = dry, `0.25` = damp moss, `0.95` = standing water puddle).
    pub wetness_boost: f32,
}

impl Default for MaterialLayer {
    #[inline]
    fn default() -> Self {
        Self::new([0.5, 0.5, 0.5], 0.8, 0.0).with_coverage(0.0)
    }
}

impl MaterialLayer {
    /// Creates an active (`coverage = 1.0`) secondary PBR layer with **linear** RGB `color`,
    /// `roughness`, and `metallic`.
    #[inline]
    #[must_use]
    pub const fn new(color: [f32; 3], roughness: f32, metallic: f32) -> Self {
        Self {
            color,
            roughness: roughness.clamp(0.04, 1.0),
            metallic: metallic.clamp(0.0, 1.0),
            coverage: 1.0,
            blend_mode: LayerBlendMode::WorldUpSlope,
            blend_contrast: 0.75,
            slope_threshold: 0.25,
            height_span: 1.0,
            noise_scale: 2.8,
            noise_strength: 0.42,
            normal_flatten: 0.55,
            wetness_boost: 0.0,
        }
    }

    /// Creates an active (`coverage = 1.0`) secondary PBR layer from an sRGB `0xRRGGBB` hex color,
    /// perceptual `roughness`, and `metallic`.
    #[inline]
    #[must_use]
    pub fn from_hex(hex_srgb: u32, roughness: f32, metallic: f32) -> Self {
        Self::new(srgb_to_linear(hex_rgb(hex_srgb)), roughness, metallic)
    }

    /// Preset: lush organic forest **Moss** accumulating on upward-facing slopes and crevices with
    /// subtle damp-fringe darkening (`wetness_boost = 0.22`).
    #[inline]
    #[must_use]
    pub const fn moss(coverage: f32) -> Self {
        Self {
            color: [0.075, 0.21, 0.045],
            roughness: 0.78,
            metallic: 0.0,
            coverage: coverage.clamp(0.0, 1.0),
            blend_mode: LayerBlendMode::WorldUpSlope,
            blend_contrast: 0.80,
            slope_threshold: 0.16,
            height_span: -1.5,
            noise_scale: 3.2,
            noise_strength: 0.48,
            normal_flatten: 0.58,
            wetness_boost: 0.22,
        }
    }

    /// Preset: crisp alpine **Snow** settling on upward ledges (`N.y >= 0.35`) with smooth
    /// micro-normal flattening and melt-edge sheen.
    #[inline]
    #[must_use]
    pub const fn snow(coverage: f32) -> Self {
        Self {
            color: [0.88, 0.91, 0.96],
            roughness: 0.72,
            metallic: 0.0,
            coverage: coverage.clamp(0.0, 1.0),
            blend_mode: LayerBlendMode::WorldUpSlope,
            blend_contrast: 0.84,
            slope_threshold: 0.35,
            height_span: 2.0,
            noise_scale: 2.3,
            noise_strength: 0.40,
            normal_flatten: 0.72,
            wetness_boost: 0.12,
        }
    }

    /// Preset: oxidized iron **Rust** concentrating in surface pits and cavities, transitioning a
    /// metallic base into matte orange-brown oxide (`metallic = 0.06`, `roughness = 0.88`).
    #[inline]
    #[must_use]
    pub const fn rust(coverage: f32) -> Self {
        Self {
            color: [0.24, 0.072, 0.022],
            roughness: 0.88,
            metallic: 0.06,
            coverage: coverage.clamp(0.0, 1.0),
            blend_mode: LayerBlendMode::Cavity,
            blend_contrast: 0.85,
            slope_threshold: -0.65,
            height_span: 1.0,
            noise_scale: 4.2,
            noise_strength: 0.62,
            normal_flatten: 0.30,
            wetness_boost: 0.0,
        }
    }

    /// Preset: warm stone / desert **Dust** settling on upward ledges and recesses.
    #[inline]
    #[must_use]
    pub const fn dust(coverage: f32) -> Self {
        Self {
            color: [0.53, 0.45, 0.34],
            roughness: 0.92,
            metallic: 0.0,
            coverage: coverage.clamp(0.0, 1.0),
            blend_mode: LayerBlendMode::WorldUpSlope,
            blend_contrast: 0.58,
            slope_threshold: 0.22,
            height_span: 1.0,
            noise_scale: 2.6,
            noise_strength: 0.44,
            normal_flatten: 0.45,
            wetness_boost: 0.0,
        }
    }

    /// Preset: mirror-smooth standing **Puddle** pooling on flat upward surfaces (`N.y >= 0.85`)
    /// and recesses with strong porous-stone wetness darkening (`wetness_boost = 0.95`).
    #[inline]
    #[must_use]
    pub const fn puddle(coverage: f32) -> Self {
        Self {
            color: [0.04, 0.05, 0.06],
            roughness: 0.045,
            metallic: 0.0,
            coverage: coverage.clamp(0.0, 1.0),
            blend_mode: LayerBlendMode::WorldUpSlope,
            blend_contrast: 0.92,
            slope_threshold: 0.85,
            height_span: -0.5,
            noise_scale: 1.8,
            noise_strength: 0.48,
            normal_flatten: 0.96,
            wetness_boost: 0.95,
        }
    }

    /// Replaces the layer's **linear** RGB base color.
    #[inline]
    #[must_use]
    pub const fn with_color(mut self, color: [f32; 3]) -> Self {
        self.color = color;
        self
    }

    /// Replaces the layer's base color from an sRGB `0xRRGGBB` hex literal.
    #[inline]
    #[must_use]
    pub fn with_color_hex(mut self, hex_srgb: u32) -> Self {
        self.color = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Sets perceptual roughness (`0.04..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_roughness(mut self, roughness: f32) -> Self {
        self.roughness = if roughness.is_finite() {
            roughness.clamp(0.04, 1.0)
        } else {
            0.5
        };
        self
    }

    /// Sets metallic factor (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_metallic(mut self, metallic: f32) -> Self {
        self.metallic = if metallic.is_finite() {
            metallic.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self
    }

    /// Sets overall layer coverage weight (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_coverage(mut self, coverage: f32) -> Self {
        self.coverage = if coverage.is_finite() {
            coverage.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self
    }

    /// Sets the [`LayerBlendMode`] mask driver.
    #[inline]
    #[must_use]
    pub const fn with_blend_mode(mut self, blend_mode: LayerBlendMode) -> Self {
        self.blend_mode = blend_mode;
        self
    }

    /// Sets height-blend contrast sharpness (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_blend_contrast(mut self, contrast: f32) -> Self {
        self.blend_contrast = if contrast.is_finite() {
            contrast.clamp(0.0, 1.0)
        } else {
            0.75
        };
        self
    }

    /// Sets the upward-normal slope threshold (`-1.0..=1.0`), elevation anchor in metres (for
    /// [`LayerBlendMode::Height`]), or vertex-mask bias.
    #[inline]
    #[must_use]
    pub const fn with_slope_threshold(mut self, threshold: f32) -> Self {
        self.slope_threshold = if threshold.is_finite() {
            threshold
        } else {
            0.25
        };
        self
    }

    /// Configures world-space `Y` elevation blending ([`LayerBlendMode::Height`]) centered at
    /// `elevation_m` over signed transition `span_m` (`> 0.0` blends above `elevation_m`,
    /// `< 0.0` blends below `elevation_m`).
    #[inline]
    #[must_use]
    pub const fn with_height_band(mut self, elevation_m: f32, span_m: f32) -> Self {
        self.blend_mode = LayerBlendMode::Height;
        self.slope_threshold = if elevation_m.is_finite() {
            elevation_m
        } else {
            0.0
        };
        self.height_span = if span_m.is_finite() && span_m != 0.0 {
            span_m
        } else {
            1.0
        };
        self
    }

    /// Sets the 3D world-space FBM noise frequency in cycles per metre (`0.0` disables noise).
    #[inline]
    #[must_use]
    pub const fn with_noise_scale(mut self, noise_scale: f32) -> Self {
        self.noise_scale = if noise_scale.is_finite() && noise_scale > 0.0 {
            noise_scale
        } else {
            0.0
        };
        self
    }

    /// Sets both 3D world-space FBM noise `scale` (cycles/metre) and breakup `strength` (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_noise(self, scale: f32, strength: f32) -> Self {
        self.with_noise_scale(scale).with_noise_strength(strength)
    }

    /// Sets 3D noise breakup amplitude (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_noise_strength(mut self, strength: f32) -> Self {
        self.noise_strength = if strength.is_finite() {
            strength.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self
    }

    /// Sets micro-normal flattening toward the geometric normal (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_normal_flatten(mut self, flatten: f32) -> Self {
        self.normal_flatten = if flatten.is_finite() {
            flatten.clamp(0.0, 1.0)
        } else {
            0.55
        };
        self
    }

    /// Sets physical moisture / puddle wetness boost (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_wetness_boost(mut self, wetness_boost: f32) -> Self {
        self.wetness_boost = if wetness_boost.is_finite() {
            wetness_boost.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self
    }

    /// Returns `true` when this secondary layer produces a visible contribution (`coverage > 1e-4`).
    #[inline]
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.coverage.is_finite() && self.coverage > 1e-4
    }

    /// CPU reference evaluation of the height-contrasted layer blend weight `(mask, wetness_add)`
    /// mirroring `eval_material_layer` in `surface_detail_wgsl.rs` (given pre-sampled `fbm_01` in
    /// `0.0..=1.0`, `base_height` in `0.0..=1.0`, and `vertex_mask` in `0.0..=1.0`).
    #[must_use]
    pub fn evaluate_blend_with_samples(
        &self,
        world_pos: Vec3,
        world_normal_y: f32,
        base_height: f32,
        vertex_mask: f32,
        fbm_01: f32,
    ) -> (f32, f32) {
        if !self.is_active() {
            return (0.0, 0.0);
        }
        let coverage = self.coverage.clamp(0.0, 1.0);
        let contrast = self.blend_contrast.clamp(0.0, 1.0);
        let h_base = base_height.clamp(0.0, 1.0);
        let noise_active = self.noise_scale > 1e-4 && self.noise_strength > 1e-4;
        let noise_str = if noise_active {
            self.noise_strength.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let fbm = if noise_active {
            fbm_01.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let noise_signed = (fbm - 0.5) * 2.0 * noise_str;
        let n_up = world_normal_y.clamp(-1.0, 1.0);

        let w_raw = match self.blend_mode {
            LayerBlendMode::WorldUpSlope => {
                let th = self.slope_threshold.clamp(-1.0, 1.0);
                let softness = 0.45 + (0.04 - 0.45) * contrast;
                let sig = n_up + noise_signed * 0.45 + (1.0 - h_base) * 0.30;
                smoothstep(th - softness, th + softness, sig) * coverage
            }
            LayerBlendMode::Height => {
                let th = self.slope_threshold;
                let span = if self.height_span.abs() > 1e-4 {
                    self.height_span
                } else {
                    1.0
                };
                let abs_span = span.abs().max(0.02);
                let hy = world_pos.y + noise_signed * abs_span * 0.40;
                let s = smoothstep(th - abs_span * 0.5, th + abs_span * 0.5, hy);
                (if span >= 0.0 { s } else { 1.0 - s }) * coverage
            }
            LayerBlendMode::Cavity => {
                let th = self.slope_threshold.clamp(-1.0, 1.0);
                let cavity = ((1.0 - h_base) * 0.85 + fbm * noise_str * 0.65).clamp(0.0, 1.0);
                let gate = smoothstep(th - 0.18, th + 0.18, n_up);
                (cavity * gate * coverage * 1.35).clamp(0.0, 1.0)
            }
            LayerBlendMode::VertexMask => {
                let bias = self.slope_threshold.clamp(-1.0, 1.0);
                let shifted = vertex_mask.clamp(0.0, 1.0) + noise_signed * 0.35 - bias * 0.5;
                shifted.clamp(0.0, 1.0) * coverage
            }
        };

        let h_adv = ((0.5 - h_base) * 0.5 + (fbm - 0.5) * noise_str * 0.5) * contrast;
        let biased = (w_raw + h_adv * (4.0 * w_raw * (1.0 - w_raw))).clamp(0.0, 1.0);
        let half_w = (0.5 * (1.0 - contrast * 0.94)).max(0.015);
        let mask = smoothstep(0.5 - half_w, 0.5 + half_w, biased);
        let fringe = mask.max(biased * 1.15).clamp(0.0, 1.0);
        let wetness_add = (fringe * self.wetness_boost.clamp(0.0, 1.0)).clamp(0.0, 1.0);
        (mask, wetness_add)
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let span = edge1 - edge0;
    if span.abs() <= 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl StandardMaterial {
    /// Attaches a secondary height-contrasted PBR [`MaterialLayer`] (moss, snow, rust, dust,
    /// puddles) blended over this base material.
    #[inline]
    #[must_use]
    pub const fn with_layer(mut self, layer: MaterialLayer) -> Self {
        self.layer = Some(layer);
        self
    }

    /// Removes any secondary [`MaterialLayer`].
    #[inline]
    #[must_use]
    pub const fn without_layer(mut self) -> Self {
        self.layer = None;
        self
    }

    /// Returns `true` when an active secondary [`MaterialLayer`] is configured on this material.
    #[inline]
    #[must_use]
    pub fn has_material_layer(&self) -> bool {
        self.layer.is_some_and(|l| l.is_active())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_material_has_no_layer_and_zero_surface_detail_cost() {
        let base = StandardMaterial::default();
        assert!(base.layer.is_none());
        assert!(!base.has_material_layer());
        assert!(!base.has_surface_detail());

        let zero_cov = base.with_layer(MaterialLayer::moss(0.0));
        assert!(!zero_cov.has_material_layer());
        assert!(!zero_cov.has_surface_detail());
    }

    #[test]
    fn presets_activate_surface_detail_and_evaluate_crisp_height_contrast() {
        for layer in [
            MaterialLayer::moss(0.9),
            MaterialLayer::snow(0.85),
            MaterialLayer::rust(0.8),
            MaterialLayer::dust(0.75),
            MaterialLayer::puddle(0.95),
        ] {
            assert!(layer.is_active());
            let mat = StandardMaterial::dielectric_hex(0x5a5650, 0.72).with_layer(layer);
            assert!(mat.has_material_layer());
            assert!(mat.has_surface_detail());
        }

        // Slope mode: top face (+Y) receives full snow; underside (-Y) receives zero snow.
        let snow = MaterialLayer::snow(1.0)
            .with_noise_scale(0.0)
            .with_slope_threshold(0.35)
            .with_blend_contrast(0.85);
        let (top_mask, _) = snow.evaluate_blend_with_samples(Vec3::ZERO, 1.0, 0.5, 0.0, 0.5);
        let (bot_mask, _) = snow.evaluate_blend_with_samples(Vec3::ZERO, -0.8, 0.5, 0.0, 0.5);
        assert!(top_mask > 0.99, "upward face snow mask={top_mask}");
        assert!(bot_mask < 0.01, "downward face snow mask={bot_mask}");

        // At transition slope (n_up == threshold), low height valleys fill before high stone peaks!
        let (valley_mask, _) = snow.evaluate_blend_with_samples(Vec3::ZERO, 0.35, 0.05, 0.0, 0.5);
        let (peak_mask, _) = snow.evaluate_blend_with_samples(Vec3::ZERO, 0.35, 0.98, 0.0, 0.5);
        assert!(
            valley_mask > peak_mask + 0.5,
            "height contrast must fill valleys ({valley_mask}) well ahead of peaks ({peak_mask})"
        );

        // Height mode: positive span accumulates above elevation, negative span below.
        let alpine = MaterialLayer::snow(1.0)
            .with_height_band(10.0, 2.0)
            .with_noise_scale(0.0);
        assert!(
            alpine
                .evaluate_blend_with_samples(Vec3::new(0.0, 14.0, 0.0), 0.0, 0.5, 0.0, 0.5)
                .0
                > 0.99
        );
        assert!(
            alpine
                .evaluate_blend_with_samples(Vec3::new(0.0, 6.0, 0.0), 0.0, 0.5, 0.0, 0.5)
                .0
                < 0.01
        );

        // Puddle preset boosts wetness along the puddle & fringe.
        let puddle = MaterialLayer::puddle(1.0).with_noise_scale(0.0);
        let (p_mask, p_wet) = puddle.evaluate_blend_with_samples(Vec3::ZERO, 1.0, 0.2, 0.0, 0.5);
        assert!(p_mask > 0.95 && p_wet > 0.9, "mask={p_mask}, wet={p_wet}");
    }
}
