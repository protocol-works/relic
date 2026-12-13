//! Baked probe light for [`super::GpuParticleSystem`], which is drawn by the application rather
//! than by a [`crate::Renderer`] and so holds its own copy of the scene's irradiance volume.

use relic_core::IrradianceVolume;

use crate::irradiance_volume::{IrradianceVolumeCache, ProbeLightGroup, ProbeShader};

/// Where the probe variant of the particle shader reads the probes: once per particle, at its
/// centre.
pub(super) const PROBE_SHADER: ProbeShader = ProbeShader {
    group: 1,
    first_location: 2,
    sample_at: "v.pos_life.xyz",
    flat: true,
};

/// The probe atlas a particle system uploaded and the bind group its draw reads it through.
#[derive(Debug)]
pub(super) struct ParticleProbeLight {
    cache: IrradianceVolumeCache,
    group: ProbeLightGroup,
}

impl ParticleProbeLight {
    /// No volume: particles keep their own colour.
    pub(super) fn new(device: &wgpu::Device) -> Self {
        Self {
            cache: IrradianceVolumeCache::default(),
            group: ProbeLightGroup::new(device, wgpu::ShaderStages::VERTEX),
        }
    }

    /// Layout of the bind group the probe variant of the shader declares.
    pub(super) fn layout(&self) -> &wgpu::BindGroupLayout {
        self.group.layout()
    }

    /// Takes `volume` as the light of the particles, uploading its probes if they changed.
    pub(super) fn set(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        volume: Option<&IrradianceVolume>,
    ) {
        let binding = self.cache.update(device, queue, volume);
        self.group.set(device, queue, binding.as_ref(), false);
    }

    /// Whether there is a volume for the particles to take light from.
    pub(super) fn applies(&self) -> bool {
        self.group.applies(true)
    }

    /// Binds the probes for a draw with the probe variant of the shader.
    pub(super) fn bind_for_draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.group.bind_for_draw(pass, PROBE_SHADER.group, true);
    }
}
