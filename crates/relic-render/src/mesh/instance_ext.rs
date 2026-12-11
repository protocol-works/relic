//! [`InstanceData`] builders for volume absorption, anisotropy, and thin-film iridescence.

use super::InstanceData;

impl InstanceData {
    /// Makes the transmissive volume absorb light with the Beer–Lambert coefficient
    /// `absorption` per world unit and colour channel (see
    /// [`relic_core::StandardMaterial::attenuation_coefficient`]); zero keeps it clear.
    #[inline]
    #[must_use]
    pub fn with_volume_absorption(mut self, absorption: [f32; 3]) -> Self {
        for (slot, sigma) in self.volume_iridescence.iter_mut().zip(absorption) {
            *slot = if sigma.is_finite() {
                sigma.max(0.0)
            } else {
                0.0
            };
        }
        self
    }

    /// Stretches the specular highlight by `anisotropy` (`0.0..=1.0`) along the UV tangent
    /// turned `rotation` radians counter-clockwise.
    #[inline]
    #[must_use]
    pub fn with_anisotropy(mut self, anisotropy: f32, rotation: f32) -> Self {
        let strength = anisotropy.clamp(0.0, 1.0);
        self.aniso_film[0] = strength * rotation.cos();
        self.aniso_film[1] = strength * rotation.sin();
        self
    }

    /// Lays a thin film of strength `iridescence` (`0.0..=1.0`), index of refraction `ior`
    /// (`1.0..=2.5`), and `thickness_nm` nanometres over the surface.
    #[inline]
    #[must_use]
    pub fn with_iridescence(mut self, iridescence: f32, ior: f32, thickness_nm: f32) -> Self {
        self.volume_iridescence[3] = iridescence.clamp(0.0, 1.0);
        self.aniso_film[2] = ior.clamp(1.0, 2.5);
        self.aniso_film[3] = thickness_nm.max(0.0);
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
