//! Per-frame scene configuration, local fog volumes, shadow/gobo sources, and uniform layout
//! ([`VolumetricFogSources`], [`FroxelFogUniforms`]) for [`super::FroxelFogPass`].

use bytemuck::{Pod, Zeroable};
use relic_core::{
    ColorHookValues, FogVolume, FogVolumeShape, MAX_FOG_VOLUMES, Scene, VolumetricFogConfig,
};

use crate::irradiance_volume::SpotGoboBinding;
use crate::mesh::{GpuLight, GpuSpotGobo, MAX_SPOT_GOBOS};
use crate::post::froxel_sources::{FroxelFogLights, MAX_FROXEL_LIGHTS};
use crate::shadow::{GpuShadowSlot, MAX_SHADOW_MAPS};

/// GPU-packed 64-byte representation of one local [`FogVolume`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct GpuFogVolume {
    center_shape: [f32; 4],
    extents_falloff: [f32; 4],
    albedo_density: [f32; 4],
    emission_pad: [f32; 4],
}

impl GpuFogVolume {
    pub(super) fn from_volume(volume: &FogVolume) -> Option<Self> {
        if !volume.active() {
            return None;
        }
        let clean = volume.sanitized();
        let (shape_kind, ext) = match clean.shape {
            FogVolumeShape::Box { extents } => (0.0, [extents.x, extents.y, extents.z]),
            FogVolumeShape::Sphere { radius } => (1.0, [radius, radius, radius]),
        };
        Some(Self {
            center_shape: [clean.center.x, clean.center.y, clean.center.z, shape_kind],
            extents_falloff: [ext[0], ext[1], ext[2], clean.edge_falloff],
            albedo_density: [
                clean.albedo[0],
                clean.albedo[1],
                clean.albedo[2],
                clean.density,
            ],
            emission_pad: [clean.emission[0], clean.emission[1], clean.emission[2], 0.0],
        })
    }
}

const _: () = assert!(std::mem::size_of::<GpuFogVolume>() == 64);

/// 16-byte-aligned uniform block shared by all passes of [`super::FroxelFogPass`] (`6496` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct FroxelFogUniforms {
    pub(super) inv_view_proj: [[f32; 4]; 4],
    pub(super) prev_view_proj: [[f32; 4]; 4],
    pub(super) camera_pos: [f32; 4],
    pub(super) grid_dims: [f32; 4],
    pub(super) depth_range: [f32; 4],
    pub(super) depth_ratio: [f32; 4],
    pub(super) depth_lin: [f32; 4],
    pub(super) prev_depth_lin: [f32; 4],
    pub(super) temporal_params: [f32; 4],
    pub(super) global_fog: [f32; 4],
    pub(super) global_albedo_amb: [f32; 4],
    pub(super) scatter_scales: [f32; 4],
    pub(super) ambient_color: [f32; 4],
    pub(super) counts: [u32; 4],
    pub(super) bounds_min: [f32; 4],
    pub(super) bounds_max: [f32; 4],
    pub(super) light_gobo_slots: [[i32; 4]; MAX_FROXEL_LIGHTS / 4],
    pub(super) lights: [GpuLight; MAX_FROXEL_LIGHTS],
    pub(super) shadows: [GpuShadowSlot; MAX_SHADOW_MAPS],
    pub(super) gobos: [GpuSpotGobo; MAX_SPOT_GOBOS],
    pub(super) volumes: [GpuFogVolume; MAX_FOG_VOLUMES],
}

const _: () = assert!(std::mem::size_of::<FroxelFogUniforms>() == 6496);
const _: () = assert!(std::mem::size_of::<FroxelFogUniforms>().is_multiple_of(16));
const _: () = assert!(std::mem::size_of::<FroxelFogUniforms>() <= 16_384);

/// Per-frame scene configuration, local fog volumes, shadow atlas, spotlight gobos, and lights
/// consumed by [`super::FroxelFogPass`].
#[derive(Clone, Debug)]
pub struct VolumetricFogSources {
    /// Sanitized global [`VolumetricFogConfig`].
    pub config: VolumetricFogConfig,
    pub(super) volumes: [GpuFogVolume; MAX_FOG_VOLUMES],
    pub(super) volume_count: usize,
    pub(super) atlas: Option<wgpu::TextureView>,
    pub(super) sampler: Option<wgpu::Sampler>,
    pub(super) lights: FroxelFogLights,
    pub(super) gobo: Option<SpotGoboBinding>,
    pub(super) hook_fingerprint: u64,
}

impl VolumetricFogSources {
    /// Builds [`VolumetricFogSources`] from `scene` and `lights`, returning `None` when
    /// [`Scene::volumetric_fog_active`] is `false`.
    #[must_use]
    pub fn from_scene(
        scene: &Scene,
        atlas: Option<wgpu::TextureView>,
        sampler: Option<wgpu::Sampler>,
        lights: FroxelFogLights,
    ) -> Option<Self> {
        let raw_cfg = scene.volumetric_fog?;
        let mut volumes = [GpuFogVolume::zeroed(); MAX_FOG_VOLUMES];
        let mut volume_count = 0;
        for vol in scene.fog_volumes() {
            if volume_count >= MAX_FOG_VOLUMES {
                break;
            }
            if let Some(gpu_vol) = GpuFogVolume::from_volume(vol) {
                volumes[volume_count] = gpu_vol;
                volume_count += 1;
            }
        }
        if !raw_cfg.active_with_volumes(volume_count > 0) {
            return None;
        }
        Some(Self {
            config: raw_cfg.sanitized(),
            volumes,
            volume_count,
            atlas,
            sampler,
            lights,
            gobo: None,
            hook_fingerprint: hash_hook_values(scene.color_hook.as_ref()),
        })
    }

    /// Attaches a projected spotlight gobo texture or multi-gobo atlas (`nearest = true` selects
    /// nearest-neighbor `ClampToEdge` sampling instead of bilinear).
    #[inline]
    #[must_use]
    pub fn with_gobo(mut self, view: wgpu::TextureView, nearest: bool) -> Self {
        self.gobo = Some(SpotGoboBinding { view, nearest });
        self
    }

    #[inline]
    pub(crate) fn with_spot_gobo(mut self, gobo: Option<SpotGoboBinding>) -> Self {
        self.gobo = gobo;
        self
    }

    /// Number of active local [`FogVolume`]s packed for this frame (`0..=32`).
    #[inline]
    #[must_use]
    pub const fn volume_count(&self) -> usize {
        self.volume_count
    }

    /// Whether these sources will render volumetric fog this frame.
    #[inline]
    #[must_use]
    pub fn active(&self) -> bool {
        self.config.active_with_volumes(self.volume_count > 0)
    }
}

fn hash_hook_values(values: Option<&ColorHookValues>) -> u64 {
    let Some(values) = values else {
        return 0;
    };
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for row in values.as_slice() {
        for &v in row {
            h ^= u64::from(v.to_bits());
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h | 1
}
