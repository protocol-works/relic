//! [`InstanceData`] from a material, and its builders for volume absorption, anisotropy, and
//! thin-film iridescence.

use glam::{Quat, Vec3};
use relic_core::StandardMaterial;

use super::InstanceData;

/// Packs `ao_intensity` (`0.0..=1.0`), `glint_strength` (`0.0..=4.0`), and `glint_density`
/// (`1.0..=16384.0`) into a single `f32` for [`InstanceData::shadow_flags`]`[1]`.
///
/// When `glint_strength <= 0.0`, returns `ao_intensity` unchanged (`>= 0.0`) for full backwards
/// compatibility. When `glint_strength > 0.0`, encodes a 24-bit integer `(ao_q << 17) | (str_q <<
/// 8) | dens_q` as a negative exact `f32` (`<= -256.0`).
pub(crate) fn pack_ao_and_glints(
    ao_intensity: f32,
    glint_strength: f32,
    glint_density: f32,
) -> f32 {
    let ao = if ao_intensity.is_finite() {
        ao_intensity.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let strength = if glint_strength.is_finite() {
        glint_strength.clamp(0.0, 4.0)
    } else {
        0.0
    };
    if strength <= 0.0 {
        return ao;
    }
    let density = if glint_density.is_finite() {
        glint_density.clamp(1.0, 16_384.0)
    } else {
        64.0
    };
    let ao_q = (ao * 127.0).round() as u32;
    let str_q = ((strength / 4.0) * 511.0).round().clamp(1.0, 511.0) as u32;
    let dens_q = ((density.log2() / 14.0) * 255.0).round().clamp(0.0, 255.0) as u32;
    let bits = (ao_q << 17) | (str_q << 8) | dens_q;
    -(bits as f32)
}

/// Unpacks `(ao_intensity, glint_strength, glint_density)` encoded by [`pack_ao_and_glints`],
/// mirroring `unpack_ao_glint` in WGSL.
pub(crate) fn unpack_ao_and_glints(packed: f32) -> (f32, f32, f32) {
    if packed >= 0.0 {
        return (packed.clamp(0.0, 1.0), 0.0, 64.0);
    }
    let bits = (-packed + 0.5).floor() as u32;
    let ao = ((bits >> 17) & 127) as f32 * (1.0 / 127.0);
    let strength = ((bits >> 8) & 511) as f32 * (4.0 / 511.0);
    let density = ((bits & 255) as f32 * (14.0 / 255.0)).exp2();
    (ao, strength, density)
}

/// Packs an alpha-cutout `cutoff` (`0.0..=1.0`) and screen-space `mip_scale` (`0.0..=2.0`) into a
/// single `f32` for [`InstanceData::shadow_flags`]`[2]` and [`crate::SkinnedDrawUniforms`].
///
/// When `mip_scale == 0.0` (or `cutoff <= 0.0`), returns `cutoff` unchanged (`>= 0.0`) for full
/// backwards compatibility. When `mip_scale > 0.0` and `cutoff > 0.0`, quantizes `mip_scale` in
/// `1/512` steps (`1..=1024`) and encodes `-(q * 2.0 + cutoff)`.
pub(crate) fn pack_alpha_cutoff(cutoff: f32, mip_scale: f32) -> f32 {
    let c = if cutoff.is_finite() {
        cutoff.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if c <= 0.0 {
        return 0.0;
    }
    let s = if mip_scale.is_finite() {
        mip_scale.clamp(0.0, 2.0)
    } else {
        0.0
    };
    let q = (s * 512.0).round() as u32;
    if q == 0 {
        c
    } else {
        -((q as f32) * 2.0 + c.max(1e-4))
    }
}

/// Unpacks `(alpha_cutoff, alpha_mip_scale)` encoded by [`pack_alpha_cutoff`], mirroring
/// `unpack_alpha_cutoff` in WGSL.
#[cfg(test)]
pub(crate) fn unpack_alpha_cutoff(packed: f32) -> (f32, f32) {
    if packed >= 0.0 {
        return (packed, 0.0);
    }
    let raw = -packed;
    let q = ((raw - 1e-5) * 0.5).floor();
    let cutoff = (raw - q * 2.0).clamp(0.0, 1.0);
    let mip_scale = q * (1.0 / 512.0);
    (cutoff, mip_scale)
}

/// Packs `rim` (`0.0..=2.0`) and `wind_sway` (`0.0..=8.0`) into a single `f32` for
/// [`InstanceData::material_params`]`[1]`.
///
/// When `wind_sway <= 0.0`, returns `rim` unchanged (`>= 0.0`) for full backwards compatibility.
/// When `wind_sway > 0.0`, encodes a 22-bit exact integer `(sway_q << 10) | rim_q` as a negative
/// `f32`, matching `unpack_rim_wind` in WGSL.
#[cfg(feature = "foliage-wind")]
pub(crate) fn pack_rim_and_wind(rim: f32, wind_sway: f32) -> f32 {
    let r = if rim.is_finite() {
        rim.clamp(0.0, 2.0)
    } else {
        0.0
    };
    let sway = if wind_sway.is_finite() {
        wind_sway.clamp(0.0, 8.0)
    } else {
        0.0
    };
    if sway <= 0.0 {
        return r;
    }
    let rim_q = ((r / 2.0) * 1023.0).round().clamp(0.0, 1023.0) as u32;
    let sway_q = ((sway / 8.0) * 4095.0).round().clamp(1.0, 4095.0) as u32;
    let bits = (sway_q << 10) | rim_q;
    -(bits as f32)
}

/// Unpacks `(rim, wind_sway)` encoded by [`pack_rim_and_wind`], mirroring `unpack_rim_wind` in WGSL.
#[cfg(all(feature = "foliage-wind", test))]
pub(crate) fn unpack_rim_and_wind(packed: f32) -> (f32, f32) {
    if packed >= 0.0 {
        return (packed.clamp(0.0, 2.0), 0.0);
    }
    let bits = (-packed + 0.5).floor() as u32;
    let rim = (bits & 1023) as f32 * (2.0 / 1023.0);
    let sway = ((bits >> 10) & 4095) as f32 * (8.0 / 4095.0);
    (rim, sway)
}

/// Packs `transmission` (`0.0..=1.0`) and `dispersion` (`0.0..=10.0`, `KHR_materials_dispersion`)
/// into a single `f32` for [`InstanceData::physical_params`]`[2]`.
///
/// When `dispersion <= 0.0` or `transmission <= 0.0`, returns `transmission` unchanged (`>= 0.0`)
/// so non-dispersive materials pay zero overhead and stay bit-compatible. When both are positive,
/// encodes a 22-bit exact integer `(disp_q << 10) | trans_q` as a negative `f32`, matching
/// `unpack_transmission_dispersion` in WGSL.
#[cfg(feature = "pbr-dispersion")]
pub(crate) fn pack_transmission_and_dispersion(transmission: f32, dispersion: f32) -> f32 {
    let t = if transmission.is_finite() {
        transmission.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let d = if dispersion.is_finite() {
        dispersion.clamp(0.0, 10.0)
    } else {
        0.0
    };
    if t <= 0.0 || d <= 0.0 {
        return t;
    }
    let t_q = (t * 1023.0).round().clamp(1.0, 1023.0) as u32;
    let d_q = ((d / 10.0) * 4095.0).round().clamp(1.0, 4095.0) as u32;
    let bits = (d_q << 10) | t_q;
    -(bits as f32)
}

/// Unpacks `(transmission, dispersion)` encoded by [`pack_transmission_and_dispersion`], mirroring
/// `unpack_transmission_dispersion` in WGSL.
#[cfg(feature = "pbr-dispersion")]
pub(crate) fn unpack_transmission_and_dispersion(packed: f32) -> (f32, f32) {
    if packed >= 0.0 {
        return (packed.clamp(0.0, 1.0), 0.0);
    }
    let bits = (-packed + 0.5).floor() as u32;
    let transmission = (bits & 1023) as f32 * (1.0 / 1023.0);
    let dispersion = ((bits >> 10) & 4095) as f32 * (10.0 / 4095.0);
    (transmission, dispersion)
}

/// Packs `(primary_shift, primary_gloss, primary_strength)` of [`relic_core::StrandParams`] into
/// a 23-bit exact non-negative `f32` for [`InstanceData::aniso_film`]`[2]`, matching
/// `unpack_strand_primary` in WGSL.
#[cfg(feature = "pbr-strand")]
pub(crate) fn pack_strand_primary(shift: f32, gloss: f32, strength: f32) -> f32 {
    let s = if shift.is_finite() {
        shift.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let g = if gloss.is_finite() {
        gloss.clamp(0.0, 1.0)
    } else {
        0.72
    };
    let k = if strength.is_finite() {
        strength.clamp(0.0, 2.0)
    } else {
        0.9
    };
    let s_q = ((s + 1.0) * 0.5 * 255.0).round().clamp(0.0, 255.0) as u32;
    let g_q = (g * 255.0).round().clamp(0.0, 255.0) as u32;
    let k_q = ((k * 0.5) * 127.0).round().clamp(0.0, 127.0) as u32;
    ((s_q << 15) | (g_q << 7) | k_q) as f32
}

/// Unpacks `(primary_shift, primary_gloss, primary_strength)` encoded by [`pack_strand_primary`],
/// mirroring `unpack_strand_primary` in WGSL.
#[cfg(all(feature = "pbr-strand", test))]
pub(crate) fn unpack_strand_primary(packed: f32) -> (f32, f32, f32) {
    let bits = (packed.max(0.0) + 0.5).floor() as u32;
    let shift = ((bits >> 15) & 255) as f32 * (2.0 / 255.0) - 1.0;
    let gloss = ((bits >> 7) & 255) as f32 * (1.0 / 255.0);
    let strength = (bits & 127) as f32 * (2.0 / 127.0);
    (shift, gloss, strength)
}

/// Packs `(secondary_shift, secondary_gloss)` of [`relic_core::StrandParams`] into a 22-bit exact
/// non-negative `f32` for [`InstanceData::aniso_film`]`[3]`, matching `unpack_strand_secondary`
/// in WGSL.
#[cfg(feature = "pbr-strand")]
pub(crate) fn pack_strand_secondary(shift: f32, gloss: f32) -> f32 {
    let s = if shift.is_finite() {
        shift.clamp(-1.0, 1.0)
    } else {
        0.22
    };
    let g = if gloss.is_finite() {
        gloss.clamp(0.0, 1.0)
    } else {
        0.42
    };
    let s_q = ((s + 1.0) * 0.5 * 2047.0).round().clamp(0.0, 2047.0) as u32;
    let g_q = (g * 2047.0).round().clamp(0.0, 2047.0) as u32;
    ((s_q << 11) | g_q) as f32
}

/// Unpacks `(secondary_shift, secondary_gloss)` encoded by [`pack_strand_secondary`], mirroring
/// `unpack_strand_secondary` in WGSL.
#[cfg(all(feature = "pbr-strand", test))]
pub(crate) fn unpack_strand_secondary(packed: f32) -> (f32, f32) {
    let bits = (packed.max(0.0) + 0.5).floor() as u32;
    let shift = ((bits >> 11) & 2047) as f32 * (2.0 / 2047.0) - 1.0;
    let gloss = (bits & 2047) as f32 * (1.0 / 2047.0);
    (shift, gloss)
}
/// Per-channel Beer–Lambert coefficients as the shaders expect them: finite and non-negative.
pub(crate) fn pack_absorption(absorption: [f32; 3]) -> [f32; 3] {
    absorption.map(|sigma| {
        if sigma.is_finite() {
            sigma.max(0.0)
        } else {
            0.0
        }
    })
}

/// Anisotropy as `strength × (cos, sin)` of its rotation.
#[inline]
pub(crate) fn pack_anisotropy(anisotropy: f32, rotation: f32) -> [f32; 2] {
    let strength = anisotropy.clamp(0.0, 1.0);
    if strength == 0.0 {
        return [0.0, 0.0];
    }
    let (s, c) = rotation.sin_cos();
    [strength * c, strength * s]
}

/// Thin-film `(strength, index of refraction, thickness in nanometres)` clamped to shader range.
pub(crate) fn pack_iridescence(iridescence: f32, ior: f32, thickness_nm: f32) -> [f32; 3] {
    [
        iridescence.clamp(0.0, 1.0),
        ior.clamp(1.0, 2.5),
        thickness_nm.max(0.0),
    ]
}

/// Thin-surface translucency as the shaders expect it: the share of diffuse light that crosses
/// the surface per channel, in `0.0..=1.0`.
pub(crate) fn pack_translucency(through: [f32; 3]) -> [f32; 3] {
    through.map(|share| {
        if share.is_finite() {
            share.clamp(0.0, 1.0)
        } else {
            0.0
        }
    })
}

/// What the thickness slot of an instance holds when it is translucent instead of refractive:
/// the lit shaders read a negative thickness as "the volume slot is translucency".
pub(crate) const TRANSLUCENT_THICKNESS: f32 = -1.0;

/// Factor that carries a length authored in a node's local space into world space: the mean
/// magnitude of the node's world scale axes, or `1.0` when that is not finite.
pub(crate) fn volume_scale(node_scale: Vec3) -> f32 {
    let mean = node_scale.abs().element_sum() / 3.0;
    if mean.is_finite() { mean } else { 1.0 }
}

/// Offset added to `shadow_flags[0]` when an instance carries an IGN LOD cross-fade factor.
pub(crate) const LOD_FADE_OFFSET: f32 = 4.0;

/// Unpacks the shadow mode (`0.0`, `1.0`, or `2.0`) from `shadow_flags[0]`.
#[inline]
pub(crate) fn decode_shadow_mode(raw: f32) -> f32 {
    if raw.abs() >= 3.5 {
        (raw.abs() - LOD_FADE_OFFSET).floor().clamp(0.0, 2.0)
    } else {
        raw
    }
}

/// Unpacks the signed LOD dither fade factor (`0.0` = disabled, `+cov` = incoming, `-cov` =
/// outgoing) from `shadow_flags[0]`.
#[inline]
pub(crate) fn decode_lod_fade(raw: f32) -> f32 {
    if raw.abs() >= 3.5 {
        let mag = raw.abs() - LOD_FADE_OFFSET;
        let cov = (mag - mag.floor()).clamp(0.0, 1.0);
        if raw < 0.0 { -cov } else { cov }
    } else {
        0.0
    }
}

/// Packs `shadow_mode` (`0.0`, `1.0`, or `2.0`) and a signed LOD dither fade factor into
/// `shadow_flags[0]`. When `lod_fade == 0.0`, returns `shadow_mode` verbatim.
#[inline]
pub(crate) fn pack_shadow_mode_and_lod_fade(shadow_mode: f32, lod_fade: f32) -> f32 {
    if !lod_fade.is_finite() || lod_fade.abs() < 1e-4 {
        return shadow_mode;
    }
    let cov = lod_fade.abs().clamp(0.001, 0.999);
    let packed = shadow_mode.clamp(0.0, 2.0).round() + LOD_FADE_OFFSET + cov;
    if lod_fade < 0.0 { -packed } else { packed }
}

impl InstanceData {
    /// Transform-only instance record for non-cutout off-camera shadow casters (`SHADOW_WGSL` and
    /// `SHADOW_OCTA_WGSL` only bind `pos_emissive`, `scale_fog`, and `rotation`).
    #[inline]
    pub(crate) fn for_shadow_caster(pos: Vec3, scale: Vec3, rot: Quat) -> Self {
        Self {
            pos_emissive: [pos.x, pos.y, pos.z, 0.0],
            scale_fog: [scale.x, scale.y, scale.z, 1.0],
            rotation: rot.to_array(),
            ..bytemuck::Zeroable::zeroed()
        }
    }

    /// The instance the renderer draws for a mesh with material `m` at the given world
    /// transform: every material parameter the lit shader reads.
    ///
    /// `node_scale` is the world scale of the mesh's node and `geom_scale` the size its geometry
    /// adds on top. The material's `thickness` is a length in the node's space, so it grows with
    /// `node_scale` alone: refraction and volume absorption then follow a scaled model.
    pub(crate) fn for_material(
        m: &StandardMaterial,
        receive_shadow: bool,
        pos: Vec3,
        (node_scale, geom_scale): (Vec3, Vec3),
        rot: Quat,
    ) -> Self {
        let thickness = m.thickness * volume_scale(node_scale);
        let instance = Self::new(pos, node_scale * geom_scale, rot, m.color)
            .with_material(*m)
            .with_opacity(m.opacity)
            .with_normal_scale(if m.normal_map.is_some() {
                m.normal_scale
            } else {
                0.0
            })
            .with_uv_transform(m.uv_scale, m.uv_offset)
            .with_receive_shadow(receive_shadow)
            .with_clearcoat(m.clearcoat, m.clearcoat_roughness)
            .with_transmission(m.transmission, m.ior, thickness)
            .with_sheen(m.sheen, m.sheen_roughness, m.sheen_color)
            .with_ao_intensity(m.ao_intensity)
            .with_glints(m.glint_strength, m.glint_density)
            .with_alpha_cutoff_and_mip_scale(m.alpha_cutoff, m.effective_alpha_mip_scale())
            .with_volume_absorption(m.attenuation_coefficient())
            .with_anisotropy(m.anisotropy, m.anisotropy_rotation)
            .with_iridescence(m.iridescence, m.iridescence_ior, m.iridescence_thickness())
            .with_wetness(m.wetness);
        #[cfg(feature = "foliage-wind")]
        let instance = instance.with_wind_sway(m.wind_sway);
        #[cfg(feature = "pbr-dispersion")]
        let instance = instance.with_dispersion(m.dispersion);
        #[cfg(feature = "pbr-strand")]
        let instance = if let Some(strand) = m.strand {
            instance.with_strand(strand)
        } else {
            instance
        };
        let instance = if let Some(hair) = m.marschner_hair {
            instance.with_marschner_hair_oriented(hair, m.anisotropy_rotation)
        } else if let Some(eye) = m.eye {
            instance.with_eye(eye)
        } else {
            instance
        };
        let instance = if m.emissive < 0.0 {
            instance.emissive()
        } else {
            instance
        };
        let instance = if m.is_translucent() {
            instance.with_translucency(m.translucency_through())
        } else {
            instance
        };
        if m.shadow_catcher {
            instance.with_shadow_catcher()
        } else {
            instance
        }
    }

    /// Draws only the shadows this instance receives: its color with alpha
    /// `(1 - light) × opacity`, where `light` is the product of the shadow terms of the lights
    /// that reach it (see [`relic_core::ShadowMaterial`]). Use an alpha-blended pipeline.
    #[inline]
    #[must_use]
    pub fn with_shadow_catcher(mut self) -> Self {
        let fade = decode_lod_fade(self.shadow_flags[0]);
        self.shadow_flags[0] = pack_shadow_mode_and_lod_fade(2.0, fade);
        self
    }

    /// Applies an interleaved-gradient-noise (IGN) screen-space dither cross-fade to this
    /// instance without extra passes or vertex attributes.
    ///
    /// - `0.0` disables dithering (100% opaque, default).
    /// - Positive `cov` in `(0.0, 1.0)` marks an **incoming** LOD tier keeping pixels where
    ///   `ign >= 1.0 - cov`.
    /// - Negative `-cov` in `(-1.0, 0.0)` marks an **outgoing** LOD tier keeping pixels where
    ///   `ign < cov`.
    ///
    /// Pairing outgoing `-(1.0 - blend)` with incoming `+blend` partitions every screen pixel
    /// cleanly between the two tiers with zero holes or double-shaded pixels.
    #[inline]
    #[must_use]
    pub fn with_lod_fade(mut self, signed_fade: f32) -> Self {
        let mode = decode_shadow_mode(self.shadow_flags[0]);
        self.shadow_flags[0] = pack_shadow_mode_and_lod_fade(mode, signed_fade);
        self
    }

    /// Sets the alpha-mask cutout threshold (`0.0..=1.0`) paired with a screen-space mip-coverage
    /// boost factor (`0.0..=2.0`; see [`relic_core::StandardMaterial::with_alpha_mip_scale`]).
    #[inline]
    #[must_use]
    pub fn with_alpha_cutoff_and_mip_scale(mut self, cutoff: f32, mip_scale: f32) -> Self {
        self.shadow_flags[2] = pack_alpha_cutoff(cutoff, mip_scale);
        self
    }

    /// Packs the per-instance GPU vertex-shader foliage wind sway multiplier (`0.0..=8.0`)
    /// alongside the instance's existing grazing rim intensity.
    #[cfg(feature = "foliage-wind")]
    #[inline]
    #[must_use]
    pub fn with_wind_sway(mut self, wind_sway: f32) -> Self {
        let rim = if self.material_params[1] >= 0.0 {
            self.material_params[1]
        } else {
            let bits = (-self.material_params[1] + 0.5).floor() as u32;
            (bits & 1023) as f32 * (2.0 / 1023.0)
        };
        self.material_params[1] = pack_rim_and_wind(rim, wind_sway);
        self
    }

    /// Sets the spectral glass dispersion strength (`KHR_materials_dispersion`: `20 / V_d` in
    /// `0.0..=10.0`, default `0.0`) alongside the instance's existing `transmission` factor.
    #[cfg(feature = "pbr-dispersion")]
    #[inline]
    #[must_use]
    pub fn with_dispersion(mut self, dispersion: f32) -> Self {
        let (transmission, _) = unpack_transmission_and_dispersion(self.physical_params[2]);
        self.physical_params[2] = pack_transmission_and_dispersion(transmission, dispersion);
        self
    }

    /// Makes the transmissive volume absorb light with the Beer–Lambert coefficient
    /// `absorption` per world unit and colour channel (see
    /// [`relic_core::StandardMaterial::attenuation_coefficient`]); zero keeps it clear. Ends any
    /// [`Self::with_translucency`].
    #[inline]
    #[must_use]
    pub fn with_volume_absorption(mut self, absorption: [f32; 3]) -> Self {
        self.clear_translucency();
        self.volume_iridescence[..3].copy_from_slice(&pack_absorption(absorption));
        self
    }

    /// Makes the instance a thin translucent surface that lets `through` of the diffuse light
    /// cross it per **linear** RGB channel (see
    /// [`relic_core::StandardMaterial::with_translucency`]); all zero keeps it opaque.
    ///
    /// Translucency and the refractive volume share their parameters, so the later call wins:
    /// this one turns transmission off and replaces the thickness and absorption, and a later
    /// [`Self::with_transmission`], [`Self::with_thickness`] or
    /// [`Self::with_volume_absorption`] ends the translucency and starts from a clear volume.
    #[inline]
    #[must_use]
    pub fn with_translucency(mut self, through: [f32; 3]) -> Self {
        let through = pack_translucency(through);
        if through.iter().any(|share| *share > 0.0) {
            self.physical_params[2] = 0.0;
            self.volume_iridescence[..3].copy_from_slice(&through);
            self.shadow_flags[3] = TRANSLUCENT_THICKNESS;
        }
        self
    }

    /// Turns a translucent instance back into a clear, zero-thickness volume, so the volume
    /// builders never read translucency as absorption or a negative thickness.
    #[inline]
    pub(crate) fn clear_translucency(&mut self) {
        if self.shadow_flags[3] < 0.0 {
            self.shadow_flags[3] = 0.0;
            self.volume_iridescence[..3].fill(0.0);
        }
    }

    /// Sets the depth of the refractive volume in world units. A translucent instance has no
    /// such volume (see [`Self::with_translucency`]) and is left as it is.
    #[inline]
    pub(crate) fn set_volume_thickness(&mut self, thickness: f32) {
        if self.shadow_flags[3] >= 0.0 {
            self.shadow_flags[3] = thickness.max(0.0);
        }
    }

    /// Places the mesh's lightmap UVs inside the lightmap bound with its material:
    /// `uv * scale + offset` (see [`relic_core::Lightmap`]).
    #[inline]
    #[must_use]
    pub fn with_lightmap_transform(mut self, scale: [f32; 2], offset: [f32; 2]) -> Self {
        self.lightmap_transform = [scale[0], scale[1], offset[0], offset[1]];
        self
    }

    /// Stretches the specular highlight by `anisotropy` (`0.0..=1.0`) along the UV tangent
    /// turned `rotation` radians counter-clockwise.
    #[inline]
    #[must_use]
    pub fn with_anisotropy(mut self, anisotropy: f32, rotation: f32) -> Self {
        self.aniso_film[..2].copy_from_slice(&pack_anisotropy(anisotropy, rotation));
        self
    }

    /// Lays a thin film of strength `iridescence` (`0.0..=1.0`), index of refraction `ior`
    /// (`1.0..=2.5`), and `thickness_nm` nanometres over the surface.
    #[inline]
    #[must_use]
    pub fn with_iridescence(mut self, iridescence: f32, ior: f32, thickness_nm: f32) -> Self {
        let [strength, ior, thickness_nm] = pack_iridescence(iridescence, ior, thickness_nm);
        self.volume_iridescence[3] = strength;
        self.aniso_film[2] = ior;
        self.aniso_film[3] = thickness_nm;
        self
    }

    /// Enables constant-time stochastic microfacet glints with sparkle `strength` (`0.0..=4.0`,
    /// `0.0` = disabled) and UV-space cell `density` (`1.0..=16384.0`, default `64.0`), preserving
    /// the instance's ambient occlusion intensity.
    #[inline]
    #[must_use]
    pub fn with_glints(mut self, strength: f32, density: f32) -> Self {
        let (ao, _, _) = unpack_ao_and_glints(self.shadow_flags[1]);
        self.shadow_flags[1] = pack_ao_and_glints(ao, strength, density);
        self
    }

    /// Encodes dual-lobe anisotropic strand (Kajiya–Kay / Marschner) and grazing Charlie
    /// microfiber velvet parameters into the existing 192-byte [`InstanceData`] layout (zero extra
    /// bytes, 16-byte aligned).
    #[cfg(feature = "pbr-strand")]
    #[inline]
    #[must_use]
    pub fn with_strand(mut self, strand: relic_core::StrandParams) -> Self {
        let p = strand.clamped();
        let sec = [
            (p.secondary_tint[0] * p.secondary_strength).clamp(0.0, 2.0),
            (p.secondary_tint[1] * p.secondary_strength).clamp(0.0, 2.0),
            (p.secondary_tint[2] * p.secondary_strength).clamp(0.0, 2.0),
        ];
        self.volume_iridescence = [sec[0], sec[1], sec[2], -(1.0 + p.velvet_fuzz)];
        self.aniso_film = [
            p.tangent_rotation.cos(),
            p.tangent_rotation.sin(),
            pack_strand_primary(p.primary_shift, p.primary_gloss, p.primary_strength),
            pack_strand_secondary(p.secondary_shift, p.secondary_gloss),
        ];
        self
    }

    /// Encodes physically-based [`relic_core::MarschnerHairParams`] into the existing 192-byte
    /// [`InstanceData`] layout at full 32-bit float precision (preserving any UV tangent rotation
    /// previously configured via [`Self::with_anisotropy`], or defaulting to `+U`).
    #[inline]
    #[must_use]
    pub fn with_marschner_hair(mut self, hair: relic_core::MarschnerHairParams) -> Self {
        let [dx, dy] = [self.aniso_film[0], self.aniso_film[1]];
        let len2 = dx * dx + dy * dy;
        let dir = if len2 > 1e-8 && len2.is_finite() {
            let inv = len2.sqrt().recip();
            [dx * inv, dy * inv]
        } else {
            [1.0, 0.0]
        };
        self = self.with_marschner_hair_oriented(hair, 0.0);
        self.aniso_film[0] = dir[0];
        self.aniso_film[1] = dir[1];
        self
    }

    /// Encodes [`relic_core::MarschnerHairParams`] with explicit UV fiber tangent `rotation`
    /// (in radians counter-clockwise from `+U`).
    #[inline]
    #[must_use]
    pub(crate) fn with_marschner_hair_oriented(
        mut self,
        hair: relic_core::MarschnerHairParams,
        rotation: f32,
    ) -> Self {
        let p = hair.clamped();
        let rot = if rotation.is_finite() { rotation } else { 0.0 };
        let (sin_r, cos_r) = rot.sin_cos();
        self.color_metallic[3] = p.melanin;
        self.physical_params = [
            p.melanin_redness,
            p.azimuthal_roughness,
            p.multi_scatter,
            p.ior,
        ];
        self.sheen_params = [p.dye_color[0], p.dye_color[1], p.dye_color[2], p.roughness];
        // Store `cuticle_tilt` in `aniso_film[2]` rather than `shadow_flags[3]` because
        // `Renderer` updates `shadow_flags[3]` per-draw via `set_volume_thickness`.
        self.aniso_film = [cos_r, sin_r, p.cuticle_tilt, 0.0];
        self
    }

    /// Encodes physically-based [`relic_core::EyeParams`] into the existing 192-byte
    /// [`InstanceData`] layout at full 32-bit float precision (zero extra bytes).
    #[inline]
    #[must_use]
    pub fn with_eye(mut self, eye: relic_core::EyeParams) -> Self {
        let p = eye.clamped();
        self.color_metallic = [
            p.sclera_color[0],
            p.sclera_color[1],
            p.sclera_color[2],
            p.wetness,
        ];
        self.physical_params = [
            p.pupil_radius,
            p.iris_radius,
            p.limbus_darkness,
            p.cornea_ior,
        ];
        self.sheen_params = [
            p.iris_color[0],
            p.iris_color[1],
            p.iris_color[2],
            p.caustic_intensity,
        ];
        // Store `iris_depth` in `volume_iridescence[3]` so `set_volume_thickness` on
        // `shadow_flags[3]` never overwrites it.
        self.volume_iridescence = [
            p.iris_outer_color[0],
            p.iris_outer_color[1],
            p.iris_outer_color[2],
            p.iris_depth,
        ];
        self
    }
}

#[cfg(test)]
mod tests {
    use glam::{Quat, Vec3};

    use super::*;

    fn instance() -> InstanceData {
        InstanceData::new(Vec3::ZERO, Vec3::ONE, Quat::IDENTITY, [1.0; 3])
    }

    #[test]
    fn extended_lobes_start_inactive_so_the_shader_skips_them() {
        let plain = instance();
        assert_eq!(plain.volume_iridescence, [0.0; 4]);
        assert_eq!(&plain.aniso_film[..2], &[0.0, 0.0]);
    }

    #[test]
    fn thickness_follows_the_node_scale_but_not_the_geometry_size() {
        let glass = StandardMaterial::tinted_glass(0x2fd0a0, 0.5);
        let at = |node: Vec3, geom: Vec3| {
            InstanceData::for_material(&glass, true, Vec3::ZERO, (node, geom), Quat::IDENTITY)
        };
        let plain = at(Vec3::ONE, Vec3::ONE);
        assert_eq!(plain.shadow_flags[3], 0.5);
        // A model authored in centimetres under a 0.01 node keeps its absorption depth.
        let centimetres = at(Vec3::splat(0.01), Vec3::ONE);
        assert!((centimetres.shadow_flags[3] - 0.005).abs() < 1e-7);
        // A mirrored or stretched node uses the mean axis magnitude.
        let stretched = at(Vec3::new(-2.0, 1.0, 3.0), Vec3::ONE);
        assert!((stretched.shadow_flags[3] - 1.0).abs() < 1e-6);
        // The size of a box or sphere primitive is not a node scale.
        let big_box = at(Vec3::ONE, Vec3::new(4.0, 4.0, 4.0));
        assert_eq!(big_box.shadow_flags[3], 0.5);
        assert_eq!(big_box.volume_iridescence, plain.volume_iridescence);
        assert_eq!(volume_scale(Vec3::splat(f32::NAN)), 1.0);
    }

    #[test]
    fn a_shadow_catcher_material_marks_its_instance_and_still_receives_shadows() {
        let catcher: StandardMaterial = relic_core::ShadowMaterial::new().into();
        let at = |m: &StandardMaterial, receive: bool| {
            InstanceData::for_material(
                m,
                receive,
                Vec3::ZERO,
                (Vec3::ONE, Vec3::ONE),
                Quat::IDENTITY,
            )
        };
        assert_eq!(at(&catcher, true).shadow_flags[0], 2.0);
        assert_eq!(at(&StandardMaterial::default(), true).shadow_flags[0], 1.0);
        assert_eq!(at(&StandardMaterial::default(), false).shadow_flags[0], 0.0);
    }

    #[test]
    fn translucency_takes_the_volume_slot_only_on_a_translucent_material() {
        let at = |m: &StandardMaterial| {
            InstanceData::for_material(m, true, Vec3::ZERO, (Vec3::ONE, Vec3::ONE), Quat::IDENTITY)
        };
        // An opaque material keeps a thickness the shader reads as "not translucent".
        let opaque = at(&StandardMaterial::default());
        assert!(opaque.shadow_flags[3] >= 0.0);
        assert_eq!(&opaque.volume_iridescence[..3], &[0.0; 3]);

        let leaf = StandardMaterial::default().with_translucency_linear(0.5, [1.0, 0.8, 0.2]);
        let packed = at(&leaf);
        assert_eq!(packed.shadow_flags[3], TRANSLUCENT_THICKNESS);
        assert_eq!(&packed.volume_iridescence[..3], &[0.5, 0.4, 0.1]);
        // Iridescence shares the vector and is left alone.
        let film = at(&leaf.with_iridescence(0.75, 1.3));
        assert_eq!(film.volume_iridescence[3], 0.75);

        // Refraction wins: the slot keeps its thickness and absorption.
        let glass =
            at(&StandardMaterial::tinted_glass(0x2fd0a0, 0.5).with_translucency(0.5, 0xffffff));
        assert_eq!(glass.shadow_flags[3], 0.5);
        assert_eq!(
            glass.volume_iridescence,
            at(&StandardMaterial::tinted_glass(0x2fd0a0, 0.5)).volume_iridescence
        );
        // Asking for none changes nothing.
        assert_eq!(instance().with_translucency([0.0; 3]), instance());
        // A per-instance volume thickness, as instanced meshes write it, keeps the mark.
        let mut scaled = packed;
        scaled.set_volume_thickness(2.0);
        assert_eq!(scaled, packed);
        let mut refractive = instance();
        refractive.set_volume_thickness(2.0);
        assert_eq!(refractive.shadow_flags[3], 2.0);
    }

    #[test]
    fn the_later_of_translucency_and_a_volume_builder_wins() {
        let glass = instance().with_transmission(1.0, 1.5, 0.5);
        let leaf = glass.with_translucency([0.5, 0.4, 0.1]);
        // Translucency last: transmission off, the slot holds its shares.
        assert_eq!(leaf.physical_params[2], 0.0);
        assert_eq!(leaf.shadow_flags[3], TRANSLUCENT_THICKNESS);
        assert_eq!(&leaf.volume_iridescence[..3], &[0.5, 0.4, 0.1]);
        // A volume builder last: translucency ends and the volume starts clear.
        let thick = leaf.with_thickness(0.25);
        assert_eq!(thick.shadow_flags[3], 0.25);
        assert_eq!(&thick.volume_iridescence[..3], &[0.0; 3]);
        let clear = leaf.with_transmission(1.0, 1.5, 0.5);
        assert_eq!(clear.physical_params[2], 1.0);
        assert_eq!(clear.shadow_flags[3], 0.5);
        assert_eq!(&clear.volume_iridescence[..3], &[0.0; 3]);
        let tinted = leaf.with_volume_absorption([0.0, 2.0, 0.0]);
        assert_eq!(tinted.shadow_flags[3], 0.0);
        assert_eq!(&tinted.volume_iridescence[..3], &[0.0, 2.0, 0.0]);
        // A refractive volume is left alone by the volume builders.
        assert_eq!(glass.with_volume_absorption([0.0; 3]).shadow_flags[3], 0.5);
    }

    #[test]
    fn anisotropy_packs_strength_and_rotation_into_one_vector() {
        let quarter_turn = instance().with_anisotropy(2.0, std::f32::consts::FRAC_PI_2);
        assert!(quarter_turn.aniso_film[0].abs() < 1e-6);
        assert!((quarter_turn.aniso_film[1] - 1.0).abs() < 1e-6);
        let half_strength = instance().with_anisotropy(0.5, 0.0);
        assert_eq!(&half_strength.aniso_film[..2], &[0.5, 0.0]);
    }

    #[test]
    fn absorption_and_iridescence_share_a_slot_without_overwriting_each_other() {
        let both = instance()
            .with_iridescence(0.75, 1.5, 320.0)
            .with_volume_absorption([0.5, f32::NAN, -1.0]);
        assert_eq!(both.volume_iridescence, [0.5, 0.0, 0.0, 0.75]);
        assert_eq!(&both.aniso_film[2..], &[1.5, 320.0]);
    }

    #[test]
    fn lod_fade_packing_preserves_shadow_modes_and_roundtrips() {
        let base = instance();
        assert_eq!(base.with_lod_fade(0.0).shadow_flags[0], 1.0);
        assert_eq!(
            base.with_receive_shadow(false)
                .with_lod_fade(0.0)
                .shadow_flags[0],
            0.0
        );
        assert_eq!(
            base.with_shadow_catcher().with_lod_fade(0.0).shadow_flags[0],
            2.0
        );

        for (mode, build) in [
            (0.0_f32, base.with_receive_shadow(false)),
            (1.0_f32, base.with_receive_shadow(true)),
            (2.0_f32, base.with_shadow_catcher()),
        ] {
            for fade in [-0.75_f32, -0.25, 0.25, 0.75] {
                let packed = build.with_lod_fade(fade);
                assert!((decode_shadow_mode(packed.shadow_flags[0]) - mode).abs() < 1e-6);
                assert!((decode_lod_fade(packed.shadow_flags[0]) - fade).abs() < 1e-4);
            }
        }

        // Calling with_receive_shadow after with_lod_fade preserves the fade factor.
        let faded_then_shadow = base.with_lod_fade(-0.6).with_receive_shadow(false);
        assert!((decode_shadow_mode(faded_then_shadow.shadow_flags[0]) - 0.0).abs() < 1e-6);
        assert!((decode_lod_fade(faded_then_shadow.shadow_flags[0]) - (-0.6)).abs() < 1e-4);
    }

    #[test]
    fn alpha_cutoff_and_mip_scale_pack_losslessly_and_preserve_plain_cutoffs() {
        assert_eq!(pack_alpha_cutoff(0.45, 0.0), 0.45);
        assert_eq!(unpack_alpha_cutoff(0.45), (0.45, 0.0));
        assert_eq!(pack_alpha_cutoff(0.0, 0.5), 0.0);

        for cutoff in [1e-4_f32, 0.25, 0.5, 0.85, 1.0] {
            for mip_scale in [0.125_f32, 0.25, 0.5, 1.0, 2.0] {
                let packed = pack_alpha_cutoff(cutoff, mip_scale);
                assert!(packed < 0.0, "packed={packed}");
                let (got_c, got_s) = unpack_alpha_cutoff(packed);
                assert!(
                    (got_c - cutoff).abs() < 5e-4,
                    "cutoff {cutoff} unpacked as {got_c} (mip_scale={mip_scale})"
                );
                assert!(
                    (got_s - mip_scale).abs() < 1e-6,
                    "mip_scale {mip_scale} unpacked as {got_s}"
                );
            }
        }
    }

    #[cfg(feature = "foliage-wind")]
    #[test]
    fn rim_and_wind_sway_pack_losslessly_and_preserve_plain_rim() {
        assert_eq!(pack_rim_and_wind(0.25, 0.0), 0.25);
        assert_eq!(unpack_rim_and_wind(0.25), (0.25, 0.0));
        for rim in [0.0_f32, 0.25, 0.75, 1.5, 2.0] {
            for sway in [0.05_f32, 0.5, 1.0, 3.25, 8.0] {
                let packed = pack_rim_and_wind(rim, sway);
                assert!(packed < 0.0, "packed={packed}");
                let (got_r, got_s) = unpack_rim_and_wind(packed);
                assert!((got_r - rim).abs() < 3e-3, "rim {rim} -> {got_r}");
                assert!((got_s - sway).abs() < 3e-3, "sway {sway} -> {got_s}");
            }
        }
    }

    #[cfg(feature = "pbr-dispersion")]
    #[test]
    fn transmission_and_dispersion_pack_losslessly_and_preserve_plain_transmission() {
        assert_eq!(pack_transmission_and_dispersion(0.95, 0.0), 0.95);
        assert_eq!(unpack_transmission_and_dispersion(0.95), (0.95, 0.0));
        assert_eq!(pack_transmission_and_dispersion(0.0, 1.5), 0.0);

        for trans in [0.1_f32, 0.5, 0.96, 1.0] {
            for disp in [0.1_f32, 0.33, 0.55, 1.5, 4.0, 10.0] {
                let packed = pack_transmission_and_dispersion(trans, disp);
                assert!(packed < 0.0, "packed={packed}");
                let (got_t, got_d) = unpack_transmission_and_dispersion(packed);
                assert!((got_t - trans).abs() < 2e-3, "trans {trans} -> {got_t}");
                assert!((got_d - disp).abs() < 3e-3, "disp {disp} -> {got_d}");
            }
        }
    }

    #[cfg(feature = "pbr-strand")]
    #[test]
    fn strand_packing_round_trips_and_keeps_instance_data_192_bytes() {
        assert_eq!(std::mem::size_of::<InstanceData>(), 192);
        assert_eq!(std::mem::size_of::<InstanceData>() % 16, 0);

        for shift in [-0.85_f32, -0.15, 0.0, 0.25, 0.9] {
            for gloss in [0.05_f32, 0.42, 0.78, 1.0] {
                let p1 = pack_strand_primary(shift, gloss, 1.15);
                let (s1, g1, k1) = unpack_strand_primary(p1);
                assert!((s1 - shift).abs() < 1e-2, "shift {shift} -> {s1}");
                assert!((g1 - gloss).abs() < 5e-3, "gloss {gloss} -> {g1}");
                assert!((k1 - 1.15).abs() < 2e-2, "strength 1.15 -> {k1}");

                let p2 = pack_strand_secondary(shift, gloss);
                let (s2, g2) = unpack_strand_secondary(p2);
                assert!((s2 - shift).abs() < 2e-3, "shift2 {shift} -> {s2}");
                assert!((g2 - gloss).abs() < 1e-3, "gloss2 {gloss} -> {g2}");
            }
        }

        let mat = StandardMaterial::dielectric_hex(0x9b1824, 0.55)
            .with_strand(relic_core::StrandParams::velvet(1.2));
        let inst = InstanceData::for_material(
            &mat,
            true,
            Vec3::ZERO,
            (Vec3::ONE, Vec3::ONE),
            Quat::IDENTITY,
        );
        assert!(
            (inst.volume_iridescence[3] - (-2.2)).abs() < 1e-5,
            "sentinel + velvet_fuzz encoded in volume_iridescence[3]"
        );
    }

    #[test]
    fn marschner_hair_and_eye_pack_full_precision_fields_within_192_byte_instance() {
        assert_eq!(std::mem::size_of::<InstanceData>(), 192);
        let hair = relic_core::MarschnerHairParams::auburn();
        let hair_mat = StandardMaterial::dielectric_hex(0xffffff, 0.3)
            .with_anisotropy(1.0, std::f32::consts::FRAC_PI_2)
            .with_marschner_hair(hair);
        let hi = InstanceData::for_material(
            &hair_mat,
            true,
            Vec3::ZERO,
            (Vec3::ONE, Vec3::ONE),
            Quat::IDENTITY,
        );
        assert!((hi.color_metallic[3] - hair.melanin).abs() < 1e-6);
        assert!((hi.aniso_film[2] - hair.cuticle_tilt).abs() < 1e-6);
        assert!((hi.physical_params[0] - hair.melanin_redness).abs() < 1e-6);
        assert!((hi.physical_params[3] - hair.ior).abs() < 1e-6);
        assert!((hi.sheen_params[3] - hair.roughness).abs() < 1e-6);
        assert!(hi.aniso_film[0].abs() < 1e-5 && (hi.aniso_film[1] - 1.0).abs() < 1e-5);

        let eye = relic_core::EyeParams::emerald().with_pupil_radius(0.33);
        let eye_mat = StandardMaterial::default().with_eye(eye);
        let mut ei = InstanceData::for_material(
            &eye_mat,
            true,
            Vec3::ZERO,
            (Vec3::ONE, Vec3::ONE),
            Quat::IDENTITY,
        );
        // Simulate Renderer's per-draw `set_volume_thickness` and verify `iris_depth` survives.
        ei.set_volume_thickness(0.5);
        assert_eq!(&ei.color_metallic[..3], &eye.sclera_color);
        assert!((ei.color_metallic[3] - eye.wetness).abs() < 1e-6);
        assert!((ei.volume_iridescence[3] - eye.iris_depth).abs() < 1e-6);
        assert!((ei.physical_params[0] - 0.33).abs() < 1e-6);
        assert!((ei.physical_params[3] - 1.376).abs() < 1e-6);
        assert_eq!(&ei.sheen_params[..3], &eye.iris_color);
        assert_eq!(&ei.volume_iridescence[..3], &eye.iris_outer_color);
    }
}
