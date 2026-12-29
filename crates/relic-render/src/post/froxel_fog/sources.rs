//! Per-frame scene configuration, local fog volumes, shadow/gobo sources, and uniform layout
//! ([`VolumetricFogSources`], [`FroxelFogUniforms`]) for [`super::FroxelFogPass`].

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use relic_core::{
    Camera, ColorHookValues, FogVolume, FogVolumeShape, MAX_FOG_VOLUMES, Scene, VolumetricFogConfig,
};

use super::VOLUMETRIC_FROXEL_Z;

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
        let (shape_kind, inv_ext) = match clean.shape {
            FogVolumeShape::Box { extents } => {
                let e = extents.max(glam::Vec3::splat(1e-4));
                (0.0, [1.0 / e.x, 1.0 / e.y, 1.0 / e.z])
            }
            FogVolumeShape::Sphere { radius } => {
                let r = radius.max(1e-4);
                (1.0, [1.0 / r, r * r, 0.0])
            }
        };
        let (falloff_inv_span, inner) = if clean.edge_falloff <= 1e-4 {
            (0.0, 1.0)
        } else {
            let inner = (1.0 - clean.edge_falloff).clamp(0.0, 0.9999);
            (1.0 / (1.0 - inner), inner)
        };
        Some(Self {
            center_shape: [clean.center.x, clean.center.y, clean.center.z, shape_kind],
            extents_falloff: [inv_ext[0], inv_ext[1], inv_ext[2], falloff_inv_span],
            albedo_density: [
                clean.albedo[0],
                clean.albedo[1],
                clean.albedo[2],
                clean.density,
            ],
            emission_pad: [
                clean.emission[0],
                clean.emission[1],
                clean.emission[2],
                inner,
            ],
        })
    }
}

const _: () = assert!(std::mem::size_of::<GpuFogVolume>() == 64);

/// 16-byte-aligned uniform block shared by all passes of [`super::FroxelFogPass`] (`7168` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct FroxelFogUniforms {
    pub(super) inv_view_proj: [[f32; 4]; 4],
    pub(super) cur_to_prev_clip: [[f32; 4]; 4],
    pub(super) camera_pos: [f32; 4],
    pub(super) grid_dims: [f32; 4],
    pub(super) inv_grid_and_texels: [f32; 4],
    pub(super) depth_range: [f32; 4],
    pub(super) depth_ratio: [f32; 4],
    pub(super) depth_lin: [f32; 4],
    pub(super) prev_depth_lin: [f32; 4],
    pub(super) temporal_params: [f32; 4],
    pub(super) global_fog: [f32; 4],
    pub(super) global_albedo_amb: [f32; 4],
    pub(super) scatter_scales: [f32; 4],
    pub(super) ambient_color: [f32; 4],
    pub(super) turbulence_params: [f32; 4],
    pub(super) counts: [u32; 4],
    pub(super) bounds_min: [f32; 4],
    pub(super) bounds_max: [f32; 4],
    pub(super) cloud_shadow_matrix: [[f32; 4]; 4],
    pub(super) cloud_shadow_params: [f32; 4],
    pub(super) slice_active_bits: [u32; 4],
    /// Per-Z-slice `(vol_mask_even, light_mask_even, vol_mask_odd, light_mask_odd)` for 80 slices.
    pub(super) slice_masks: [[u32; 4]; 40],
    pub(super) light_gobo_slots: [[i32; 4]; MAX_FROXEL_LIGHTS / 4],
    pub(super) lights: [GpuLight; MAX_FROXEL_LIGHTS],
    pub(super) shadows: [GpuShadowSlot; MAX_SHADOW_MAPS],
    pub(super) gobos: [GpuSpotGobo; MAX_SPOT_GOBOS],
    pub(super) volumes: [GpuFogVolume; MAX_FOG_VOLUMES],
}

const _: () = assert!(std::mem::size_of::<FroxelFogUniforms>() == 7264);
const _: () = assert!(std::mem::size_of::<FroxelFogUniforms>().is_multiple_of(16));
const _: () = assert!(std::mem::size_of::<FroxelFogUniforms>() <= 16_384);

/// Per-frame scene configuration, local fog volumes, shadow atlas, spotlight gobos, and lights
/// consumed by [`super::FroxelFogPass`].
#[derive(Clone, Debug)]
pub struct VolumetricFogSources {
    /// Sanitized global [`VolumetricFogConfig`].
    pub config: VolumetricFogConfig,
    pub(super) volumes: [GpuFogVolume; MAX_FOG_VOLUMES],
    pub(super) raw_volumes: [FogVolume; MAX_FOG_VOLUMES],
    pub(super) volume_count: usize,
    pub(super) atlas: Option<wgpu::TextureView>,
    pub(super) sampler: Option<wgpu::Sampler>,
    pub(super) lights: FroxelFogLights,
    pub(super) gobo: Option<SpotGoboBinding>,
    pub(super) time: f32,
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
        let mut raw_volumes = [FogVolume::default(); MAX_FOG_VOLUMES];
        let mut volume_count = 0;
        for vol in scene.fog_volumes() {
            if volume_count >= MAX_FOG_VOLUMES {
                break;
            }
            if let Some(gpu_vol) = GpuFogVolume::from_volume(vol) {
                volumes[volume_count] = gpu_vol;
                raw_volumes[volume_count] = vol.sanitized();
                volume_count += 1;
            }
        }
        if !raw_cfg.active_with_volumes(volume_count > 0) {
            return None;
        }
        Some(Self {
            config: raw_cfg.sanitized(),
            volumes,
            raw_volumes,
            volume_count,
            atlas,
            sampler,
            lights,
            gobo: None,
            time: if scene.time.is_finite() {
                scene.time
            } else {
                0.0
            },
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

/// Precomputes conservative per-Z-slice 32-bit `(volume_mask, light_mask)` bitmasks and an
/// active-slice bitset on the CPU so each 64-thread `(8, 8, 1)` Z-slice workgroup evaluates only
/// the `FogVolume`s and lights whose world bounds intersect that slice's planar view-depth
/// interval `[d0, d1]`.
pub(super) fn build_slice_cull_masks(
    camera: &Camera,
    fog_near: f32,
    fog_far: f32,
    fog_bias: f32,
    ratio: f32,
    cfg: &VolumetricFogConfig,
    sources: &VolumetricFogSources,
) -> ([u32; 4], [[u32; 4]; 40]) {
    let fwd = (camera.target - camera.eye).normalize_or(Vec3::NEG_Z);
    let abs_fwd = fwd.abs();
    let eye = camera.eye;

    let bounds_d = cfg.bounds.map(|(lo, hi)| {
        let c = 0.5 * (Vec3::from(lo) + Vec3::from(hi));
        let e = 0.5 * (Vec3::from(hi) - Vec3::from(lo)).abs();
        let dc = (c - eye).dot(fwd);
        let r = e.dot(abs_fwd) + 0.05;
        (dc - r, dc + r)
    });

    let vol_count = sources.volume_count.min(32);
    let mut vol_spans = [(0.0_f32, -1.0_f32); 32];
    for (v, vol) in sources.raw_volumes[..vol_count].iter().enumerate() {
        let dc = (vol.center - eye).dot(fwd);
        let r = match vol.shape {
            FogVolumeShape::Box { extents } => extents.abs().dot(abs_fwd),
            FogVolumeShape::Sphere { radius } => radius.abs(),
        } + 0.05;
        vol_spans[v] = (dc - r, dc + r);
    }

    let light_count = sources.lights.light_count.min(32);
    let mut light_spans = [(f32::NEG_INFINITY, f32::INFINITY); 32];
    for (i, light) in sources.lights.lights[..light_count].iter().enumerate() {
        let kind = light.pos_kind[3];
        let range = light.dir_range[3];
        if kind < 0.5 {
            if cfg.sun_scatter <= 0.0 {
                light_spans[i] = (1.0, -1.0);
            }
        } else if cfg.light_scatter <= 0.0 {
            light_spans[i] = (1.0, -1.0);
        } else if range > 0.0 {
            let pos = Vec3::new(light.pos_kind[0], light.pos_kind[1], light.pos_kind[2]);
            let dp = (pos - eye).dot(fwd);
            let r = range + 0.05;
            light_spans[i] = (dp - r, dp + r);
        }
    }

    let mut active_bits = [0_u32; 4];
    let mut first_active = VOLUMETRIC_FROXEL_Z;
    let mut last_active_excl = 0_u32;
    let mut masks = [[0_u32; 4]; 40];
    let mut cur_shifted = f64::from(fog_near + fog_bias);
    let step_f64 = f64::from(ratio).powf(1.0 / f64::from(VOLUMETRIC_FROXEL_Z));
    let bias_f64 = f64::from(fog_bias);
    let mut d0 = fog_near;

    for z in 0..(VOLUMETRIC_FROXEL_Z as usize) {
        cur_shifted *= step_f64;
        let d1 = if z + 1 == VOLUMETRIC_FROXEL_Z as usize {
            fog_far
        } else {
            (cur_shifted - bias_f64) as f32
        };

        let in_bounds = bounds_d.is_none_or(|(blo, bhi)| d1 >= blo && d0 <= bhi);
        let (mut vmask, mut lmask) = (0_u32, 0_u32);
        if in_bounds {
            for (v, &(vlo, vhi)) in vol_spans[..vol_count].iter().enumerate() {
                if d1 >= vlo && d0 <= vhi {
                    vmask |= 1_u32 << v;
                }
            }
            if cfg.density > 0.0 || vmask != 0 {
                let zu = z as u32;
                active_bits[z / 32] |= 1_u32 << (z % 32);
                first_active = first_active.min(zu);
                last_active_excl = zu + 1;
                for (i, &(llo, lhi)) in light_spans[..light_count].iter().enumerate() {
                    if d1 >= llo && d0 <= lhi {
                        lmask |= 1_u32 << i;
                    }
                }
            }
        }
        let slot = z / 2;
        let base = (z & 1) * 2;
        masks[slot][base] = vmask;
        masks[slot][base + 1] = lmask;
        d0 = d1;
    }
    active_bits[3] = (first_active & 0xffff) | ((last_active_excl & 0xffff) << 16);
    (active_bits, masks)
}
