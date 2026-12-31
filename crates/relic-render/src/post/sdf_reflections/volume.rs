//! 3D GPU volume textures (`R16Float` SDF + `Rgba8Unorm` albedo + `Rgba16Float` HDR radiance),
//! scene light extraction, and incremental 64-bit proxy hashing for [`super::SdfReflectionsStage`].

use glam::{DVec3, Vec3};
use relic_core::{
    Aabb, Scene, SurfaceCacheConfig, SurfaceCacheVolume, SurfaceProxy, SurfaceProxyShape,
};

pub(super) const MAX_SDF_LIGHTS: usize = 8;

#[derive(Clone, Copy, Debug)]
pub(super) struct ExtractedSdfLighting {
    pub(super) sun_dir: [f32; 3],
    pub(super) sun_intensity: f32,
    pub(super) sun_color: [f32; 3],
    pub(super) sky_up: [f32; 3],
    pub(super) sky_ground: [f32; 3],
    pub(super) lights_pos_range: [[f32; 4]; MAX_SDF_LIGHTS],
    pub(super) lights_color: [[f32; 4]; MAX_SDF_LIGHTS],
    pub(super) light_count: u32,
}

impl Default for ExtractedSdfLighting {
    fn default() -> Self {
        Self {
            sun_dir: [0.0, 1.0, 0.0],
            sun_intensity: 0.0,
            sun_color: [1.0, 1.0, 1.0],
            sky_up: [0.12, 0.14, 0.18],
            sky_ground: [0.04, 0.04, 0.05],
            lights_pos_range: [[0.0; 4]; MAX_SDF_LIGHTS],
            lights_color: [[0.0; 4]; MAX_SDF_LIGHTS],
            light_count: 0,
        }
    }
}

#[derive(Debug)]
pub(super) struct GpuSurfaceCacheTextures {
    pub(super) dims: [u32; 3],
    pub(super) mip_count: u32,
    pub(super) bounds: Aabb,
    pub(super) voxel_size: Vec3,
    sdf_tex: wgpu::Texture,
    pub(super) sdf_view: wgpu::TextureView,
    albedo_tex: wgpu::Texture,
    pub(super) albedo_view: wgpu::TextureView,
    radiance_tex: wgpu::Texture,
    pub(super) radiance_view: wgpu::TextureView,
}

impl GpuSurfaceCacheTextures {
    pub(super) fn allocate(
        device: &wgpu::Device,
        dims: [u32; 3],
        mip_count: u32,
        bounds: Aabb,
        voxel_size: Vec3,
    ) -> Self {
        let mk_tex = |label: &str, format: wgpu::TextureFormat, mips: u32| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: dims[0].max(1),
                    height: dims[1].max(1),
                    depth_or_array_layers: dims[2].max(1),
                },
                mip_level_count: mips.max(1),
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some(label),
                dimension: Some(wgpu::TextureViewDimension::D3),
                ..Default::default()
            });
            (tex, view)
        };
        let (sdf_tex, sdf_view) =
            mk_tex("relic-sdf-refl-dist-3d", wgpu::TextureFormat::R16Float, 1);
        let (albedo_tex, albedo_view) = mk_tex(
            "relic-sdf-refl-albedo-3d",
            wgpu::TextureFormat::Rgba8Unorm,
            mip_count,
        );
        let (radiance_tex, radiance_view) = mk_tex(
            "relic-sdf-refl-radiance-3d",
            wgpu::TextureFormat::Rgba16Float,
            mip_count,
        );
        Self {
            dims,
            mip_count,
            bounds,
            voxel_size,
            sdf_tex,
            sdf_view,
            albedo_tex,
            albedo_view,
            radiance_tex,
            radiance_view,
        }
    }

    pub(super) fn upload(&mut self, queue: &wgpu::Queue, volume: &SurfaceCacheVolume) {
        self.bounds = volume.bounds();
        self.voxel_size = volume.voxel_size();
        let [nx, ny, nz] = self.dims;
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.sdf_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            volume.sdf_bytes(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(nx * 2),
                rows_per_image: Some(ny),
            },
            wgpu::Extent3d {
                width: nx,
                height: ny,
                depth_or_array_layers: nz,
            },
        );
        for level in 0..self.mip_count {
            let Some([mx, my, mz]) = volume.mip_dims(level) else {
                break;
            };
            let extent = wgpu::Extent3d {
                width: mx,
                height: my,
                depth_or_array_layers: mz,
            };
            if let Some(alb_bytes) = volume.albedo_mip_bytes(level) {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.albedo_tex,
                        mip_level: level,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    alb_bytes,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(mx * 4),
                        rows_per_image: Some(my),
                    },
                    extent,
                );
            }
            if let Some(rad_bytes) = volume.radiance_mip_bytes(level) {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.radiance_tex,
                        mip_level: level,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    rad_bytes,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(mx * 8),
                        rows_per_image: Some(my),
                    },
                    extent,
                );
            }
        }
    }

    pub(super) fn bytes(&self) -> u64 {
        let base_voxels =
            u64::from(self.dims[0]) * u64::from(self.dims[1]) * u64::from(self.dims[2]);
        base_voxels * 16
    }
}

pub(super) fn extract_sdf_lighting(scene: &Scene, render_origin: DVec3) -> ExtractedSdfLighting {
    let dir = &scene.directional_light;
    let (sun_dir, sun_intensity, sun_color) = if dir.intensity > 0.0 && dir.direction.is_finite() {
        let d = dir.direction.normalize_or(Vec3::Y);
        (d.to_array(), dir.intensity, dir.color.map(|c| c.max(0.0)))
    } else {
        ([0.0, 1.0, 0.0], 0.0, [1.0, 1.0, 1.0])
    };

    let amb_i = scene.ambient_light.intensity.max(0.0);
    let amb = scene.ambient_light.color.map(|c| c.max(0.0) * amb_i);
    let mut sky_up = [
        amb[0] + scene.background[0].max(0.0) * 0.35,
        amb[1] + scene.background[1].max(0.0) * 0.35,
        amb[2] + scene.background[2].max(0.0) * 0.35,
    ];
    let mut sky_ground = [amb[0] * 0.45, amb[1] * 0.45, amb[2] * 0.45];

    if let Some(hemi) = scene.hemisphere_light
        && hemi.intensity > 0.0
    {
        for c in 0..3 {
            sky_up[c] += hemi.sky_color[c].max(0.0) * hemi.intensity;
            sky_ground[c] += hemi.ground_color[c].max(0.0) * hemi.intensity;
        }
    }
    if let Some(env) = &scene.environment {
        let ei = (env.intensity * scene.environment_intensity).max(0.0) * 0.25;
        for c in 0..3 {
            sky_up[c] += ei;
            sky_ground[c] += ei * 0.45;
        }
    } else if scene.atmosphere.is_some() {
        let ei = scene.environment_intensity.max(0.0) * 0.28;
        sky_up[0] += 0.38 * ei;
        sky_up[1] += 0.54 * ei;
        sky_up[2] += 0.88 * ei;
        sky_ground[0] += 0.14 * ei;
        sky_ground[1] += 0.12 * ei;
        sky_ground[2] += 0.10 * ei;
    }

    let mut lights_pos_range = [[0.0_f32; 4]; MAX_SDF_LIGHTS];
    let mut lights_color = [[0.0_f32; 4]; MAX_SDF_LIGHTS];
    let mut n = 0_usize;

    for pt in scene.point_lights() {
        if n >= MAX_SDF_LIGHTS {
            break;
        }
        let p = pt.relative_position(render_origin);
        if pt.intensity <= 0.0 || !p.is_finite() {
            continue;
        }
        lights_pos_range[n] = [p.x, p.y, p.z, pt.range.max(0.25)];
        lights_color[n] = [
            pt.color[0].max(0.0) * pt.intensity,
            pt.color[1].max(0.0) * pt.intensity,
            pt.color[2].max(0.0) * pt.intensity,
            1.0,
        ];
        n += 1;
    }
    for sp in scene.spot_lights() {
        if n >= MAX_SDF_LIGHTS {
            break;
        }
        let p = sp.relative_position(render_origin);
        if sp.intensity <= 0.0 || !p.is_finite() {
            continue;
        }
        lights_pos_range[n] = [p.x, p.y, p.z, sp.range.max(0.25)];
        lights_color[n] = [
            sp.color[0].max(0.0) * sp.intensity,
            sp.color[1].max(0.0) * sp.intensity,
            sp.color[2].max(0.0) * sp.intensity,
            2.0,
        ];
        n += 1;
    }

    ExtractedSdfLighting {
        sun_dir,
        sun_intensity,
        sun_color,
        sky_up,
        sky_ground,
        lights_pos_range,
        lights_color,
        light_count: n as u32,
    }
}

pub(super) fn hash_surface_cache_inputs(cfg: &SurfaceCacheConfig, proxies: &[SurfaceProxy]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, v: u32| {
        for b in v.to_le_bytes() {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    mix(&mut h, u32::from(cfg.enabled));
    mix(&mut h, u32::from(cfg.auto_bounds));
    for d in cfg.grid_dims {
        mix(&mut h, d);
    }
    for v in cfg.bounds.min.to_array() {
        mix(&mut h, v.to_bits());
    }
    for v in cfg.bounds.max.to_array() {
        mix(&mut h, v.to_bits());
    }
    mix(&mut h, cfg.bounds_padding.to_bits());
    mix(&mut h, cfg.bounce_intensity.to_bits());
    mix(&mut h, proxies.len() as u32);

    for p in proxies {
        match p.shape {
            SurfaceProxyShape::Box { half_extents } => {
                mix(&mut h, 1);
                for v in half_extents.to_array() {
                    mix(&mut h, v.to_bits());
                }
            }
            SurfaceProxyShape::Sphere { radius } => {
                mix(&mut h, 2);
                mix(&mut h, radius.to_bits());
            }
            SurfaceProxyShape::Capsule {
                radius,
                half_segment,
            } => {
                mix(&mut h, 3);
                mix(&mut h, radius.to_bits());
                mix(&mut h, half_segment.to_bits());
            }
            SurfaceProxyShape::Cylinder {
                radius,
                half_height,
            } => {
                mix(&mut h, 4);
                mix(&mut h, radius.to_bits());
                mix(&mut h, half_height.to_bits());
            }
        }
        for v in p.position.to_array() {
            mix(&mut h, v.to_bits());
        }
        for v in p.rotation.to_array() {
            mix(&mut h, v.to_bits());
        }
        for v in p.albedo {
            mix(&mut h, v.to_bits());
        }
        for v in p.emissive {
            mix(&mut h, v.to_bits());
        }
        mix(&mut h, p.roughness.to_bits());
        mix(&mut h, p.metallic.to_bits());
    }
    h
}
