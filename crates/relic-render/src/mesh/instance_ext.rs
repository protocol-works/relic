//! [`InstanceData`] builders for volume absorption, anisotropy, and thin-film iridescence.

use super::InstanceData;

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
pub(crate) fn pack_anisotropy(anisotropy: f32, rotation: f32) -> [f32; 2] {
    let strength = anisotropy.clamp(0.0, 1.0);
    [strength * rotation.cos(), strength * rotation.sin()]
}

/// Thin-film `(strength, index of refraction, thickness in nanometres)` clamped to shader range.
pub(crate) fn pack_iridescence(iridescence: f32, ior: f32, thickness_nm: f32) -> [f32; 3] {
    [
        iridescence.clamp(0.0, 1.0),
        ior.clamp(1.0, 2.5),
        thickness_nm.max(0.0),
    ]
}

impl InstanceData {
    /// Makes the transmissive volume absorb light with the Beer–Lambert coefficient
    /// `absorption` per world unit and colour channel (see
    /// [`relic_core::StandardMaterial::attenuation_coefficient`]); zero keeps it clear.
    #[inline]
    #[must_use]
    pub fn with_volume_absorption(mut self, absorption: [f32; 3]) -> Self {
        self.volume_iridescence[..3].copy_from_slice(&pack_absorption(absorption));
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
}
