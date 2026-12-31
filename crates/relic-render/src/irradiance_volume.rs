//! GPU side of [`relic_core::IrradianceVolume`]: the probe atlas, its upload cache, the WGSL
//! that reads it, and the per-frame bindings shared by the lit forward passes.
//!
//! The probes live in a 2D `Rgba16Float` atlas (see [`IrradianceVolume::atlas_rgba`]), so the
//! volume needs no 3D texture. Directional lookups read three faces in each of the two `Z` slices
//! around a fragment: the sampler blends along `X` and `Y`, the shader along `Z`. Whenever the
//! taller atlas fits within the device's 2D texture limit, the upload appends a seventh
//! precomputed mean face (`AmbientCube::mean`) per slice so omnidirectional lookups read one face
//! per slice instead of six. The upload stores half floats and clamps negative values to zero.
//!
//! The lit mesh passes bind the atlas in their scene bind group. The sprite and point passes,
//! which have no such group, bind it through a [`ProbeLightGroup`].

use relic_core::IrradianceVolume;

use crate::ibl::f32_to_f16_clamped;
use crate::light_clusters::LightClusterBinding;
use crate::mesh::SharedMeshResources;

mod probe_group;

pub(crate) use probe_group::{ProbeLightGroup, ProbeShader, probe_light_wgsl, probe_variant_wgsl};

/// Binding of the probe atlas in the scene bind group (`@group(0)`).
pub(crate) const IRRADIANCE_VOLUME_BINDING: u32 = 10;

const ATLAS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// The probe lookup, with `{U}` for the uniform that holds `irr_origin`, `irr_inv_size` and
/// `irr_counts`, and `{S}` for a filtering sampler. It reads `irradiance_volume_atlas`.
const IRRADIANCE_VOLUME_CORE_WGSL: &str = r#"
// `origin` is the texel where face 0 of a slice starts, `cell` the position inside the slice,
// and `inv_atlas_size` is the reciprocal of the uploaded atlas dimensions in texels.
fn irradiance_volume_face(
    origin: vec2<f32>,
    cell: vec2<f32>,
    face: f32,
    counts_y: f32,
    inv_atlas_size: vec2<f32>,
) -> vec3<f32> {
    let uv = (origin + vec2<f32>(cell.x, face * counts_y + cell.y)) * inv_atlas_size;
    return textureSampleLevel(irradiance_volume_atlas, {S}, uv, 0.0).rgb;
}

// The texel where `slice` starts. Slices fill the atlas row by row, `irr_counts.w` to a row.
fn irradiance_volume_slice_origin(slice: f32, faces: f32) -> vec2<f32> {
    let slice_row = floor((slice + 0.5) / {U}.irr_counts.w);
    let slice_column = slice - slice_row * {U}.irr_counts.w;
    return vec2<f32>(slice_column * {U}.irr_counts.x, slice_row * faces * {U}.irr_counts.y);
}

fn irradiance_volume_slice(
    cell: vec2<f32>,
    slice: f32,
    weight: vec3<f32>,
    face: vec3<f32>,
    faces: f32,
    counts_y: f32,
    inv_atlas_size: vec2<f32>,
) -> vec3<f32> {
    let origin = irradiance_volume_slice_origin(slice, faces);
    return weight.x * irradiance_volume_face(origin, cell, face.x, counts_y, inv_atlas_size)
        + weight.y * irradiance_volume_face(origin, cell, face.y, counts_y, inv_atlas_size)
        + weight.z * irradiance_volume_face(origin, cell, face.z, counts_y, inv_atlas_size);
}

// Position of `world_pos` in the probe grid, clamped to the box.
fn irradiance_volume_grid(world_pos: vec3<f32>) -> vec3<f32> {
    let t = clamp((world_pos - {U}.irr_origin.xyz) * {U}.irr_inv_size.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
    return t * ({U}.irr_counts.xyz - vec3<f32>(1.0));
}

// Baked light received at `world_pos` by a surface with unit normal `n`; zero with no volume.
fn irradiance_volume_light(world_pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let intensity = {U}.irr_origin.w;
    if (intensity <= 0.0) {
        return vec3<f32>(0.0);
    }
    let counts = {U}.irr_counts;
    let faces = select(6.0, 7.0, {U}.irr_inv_size.w > 0.0);
    let inv_atlas_size = 1.0 / vec2<f32>(
        counts.x * counts.w,
        counts.y * faces * abs({U}.irr_inv_size.w),
    );
    let grid = irradiance_volume_grid(world_pos);
    // Texel centres: half a texel inside the slice, so the filter never reads a neighbour slice.
    let cell = grid.xy + vec2<f32>(0.5);
    let z0 = floor(grid.z);
    let z1 = min(z0 + 1.0, counts.z - 1.0);
    let fz = grid.z - z0;
    let weight = n * n;
    let face = vec3<f32>(0.0, 2.0, 4.0) + select(vec3<f32>(0.0), vec3<f32>(1.0), n < vec3<f32>(0.0));
    let near = irradiance_volume_slice(cell, z0, weight, face, faces, counts.y, inv_atlas_size);
    let far = irradiance_volume_slice(cell, z1, weight, face, faces, counts.y, inv_atlas_size);
    return mix(near, far, fz) * intensity;
}

// Baked light received at `world_pos` from all directions at once; zero with no volume.
fn irradiance_volume_ambient(world_pos: vec3<f32>) -> vec3<f32> {
    let intensity = {U}.irr_origin.w;
    if (intensity <= 0.0) {
        return vec3<f32>(0.0);
    }
    let counts = {U}.irr_counts;
    let has_mean = {U}.irr_inv_size.w > 0.0;
    let faces = select(6.0, 7.0, has_mean);
    let inv_atlas_size = 1.0 / vec2<f32>(
        counts.x * counts.w,
        counts.y * faces * abs({U}.irr_inv_size.w),
    );
    let grid = irradiance_volume_grid(world_pos);
    let cell = grid.xy + vec2<f32>(0.5);
    let z0 = floor(grid.z);
    let z1 = min(z0 + 1.0, counts.z - 1.0);
    let fz = grid.z - z0;
    let origin0 = irradiance_volume_slice_origin(z0, faces);
    let origin1 = irradiance_volume_slice_origin(z1, faces);
    if (has_mean) {
        let near = irradiance_volume_face(origin0, cell, 6.0, counts.y, inv_atlas_size);
        let far = irradiance_volume_face(origin1, cell, 6.0, counts.y, inv_atlas_size);
        return mix(near, far, fz) * intensity;
    }
    var near = vec3<f32>(0.0);
    var far = vec3<f32>(0.0);
    for (var face = 0.0; face < 5.5; face += 1.0) {
        near += irradiance_volume_face(origin0, cell, face, counts.y, inv_atlas_size);
        far += irradiance_volume_face(origin1, cell, face, counts.y, inv_atlas_size);
    }
    return mix(near, far, fz) * (intensity / 6.0);
}
"#;

/// [`IRRADIANCE_VOLUME_CORE_WGSL`] reading the uniform `uniform` through the sampler `sampler`.
fn irradiance_volume_core_wgsl(uniform: &str, sampler: &str) -> String {
    IRRADIANCE_VOLUME_CORE_WGSL
        .replace("{U}", uniform)
        .replace("{S}", sampler)
}

/// Probe lookup shared by every lit forward fragment shader. It relies on the including module
/// for `u` and `ibl_sampler`.
pub(crate) fn lit_irradiance_volume_wgsl() -> String {
    format!(
        "@group(0) @binding(10) var irradiance_volume_atlas: texture_2d<f32>;\n{}\n{LIT_FOG_WGSL}",
        irradiance_volume_core_wgsl("u", "ibl_sampler")
    )
}

/// The fog colour of a lit forward fragment shader.
const LIT_FOG_WGSL: &str = r#"
// The scene's fog colour at `world_pos`: multiplied by the probe light there when the fog
// opted in to it (`irr_fog.x`).
fn fog_color_at(world_pos: vec3<f32>) -> vec3<f32> {
    if u.irr_fog.x > 0.5 {
        return u.fog_color.rgb * irradiance_volume_ambient(world_pos);
    }
    return u.fog_color.rgb;
}
"#;

/// Probe atlas and addressing terms bound by the lit forward passes.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct IrradianceVolumeBinding {
    /// `Rgba16Float` probe atlas view, bound at [`IRRADIANCE_VOLUME_BINDING`].
    pub(crate) view: wgpu::TextureView,
    /// `xyz` minimum corner of the box, `w` intensity (`> 0.0`).
    pub(crate) origin: [f32; 4],
    /// `xyz` reciprocal of the box size (`0.0` on an axis with no extent), `|w|` rows of `Z`
    /// slices in the atlas (`w > 0.0` when a 7th precomputed mean face is stored per slice,
    /// `w < 0.0` when only the 6 directional faces fit).
    pub(crate) inv_size: [f32; 4],
    /// `xyz` probes along each axis, `w` `Z` slices in one row of the atlas.
    pub(crate) counts: [f32; 4],
}

/// Projected spotlight gobo texture (or multi-gobo atlas) bound at `@group(0) @binding(9)`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SpotGoboBinding {
    /// Gobo texture or atlas view.
    pub(crate) view: wgpu::TextureView,
    /// When `true`, sample with nearest-neighbor `ClampToEdge` filtering instead of linear.
    pub(crate) nearest: bool,
}

/// What a lit forward pass binds for one frame besides lights, shadows and the environment.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct LitFrameBindings {
    /// Light cluster masks (`None` visits every light).
    pub(crate) clusters: Option<LightClusterBinding>,
    /// Baked probe light (`None` adds none).
    pub(crate) irradiance: Option<IrradianceVolumeBinding>,
    /// Projected spotlight gobo texture or multi-gobo atlas (`None` binds `1 × 1` white).
    pub(crate) gobo: Option<SpotGoboBinding>,
    /// Whether the scene's fog takes the probe light ([`relic_core::Fog::probe_light`]).
    pub(crate) fog_probe_light: bool,
    /// Mip bias material textures are sampled with (`0` unless TAA upscales).
    pub(crate) texture_lod_bias: f32,
    /// Override for `u.ibl_params.w` (maximum active `transmission_grab` mip level, e.g. `0.0`
    /// when all visible transmissive surfaces are clear `< 0.08` roughness so `mip 1..=4` were
    /// skipped; `None` defaults to `4.0` when a grab texture is bound).
    pub(crate) grab_max_mip: Option<f32>,
    /// Demand-paged Virtual Shadow Map uniform buffer bound at `@group(0) @binding(12)` when
    /// active (`None` binds the zeroed dummy buffer).
    #[cfg(feature = "virtual-shadows")]
    pub(crate) vsm_buffer: Option<wgpu::Buffer>,
}

impl LitFrameBindings {
    /// The cluster-mask view to bind, or a placeholder.
    pub(crate) fn clusters_view<'a>(
        &'a self,
        shared: &'a SharedMeshResources,
    ) -> &'a wgpu::TextureView {
        match &self.clusters {
            Some(clusters) => &clusters.view,
            None => shared.dummy_clusters_view(),
        }
    }

    /// The probe atlas view to bind, or a placeholder the shader never reads.
    pub(crate) fn irradiance_view<'a>(
        &'a self,
        shared: &'a SharedMeshResources,
    ) -> &'a wgpu::TextureView {
        match &self.irradiance {
            Some(volume) => &volume.view,
            None => shared.dummy_ibl().grab_view(),
        }
    }

    /// The spotlight gobo texture view to bind, or `1 × 1` linear white when none is active.
    pub(crate) fn gobo_view<'a>(
        &'a self,
        shared: &'a SharedMeshResources,
    ) -> &'a wgpu::TextureView {
        match &self.gobo {
            Some(gobo) => &gobo.view,
            None => shared.defaults.white_linear.view(),
        }
    }

    /// The `ClampToEdge` sampler for spotlight gobo projection.
    pub(crate) fn gobo_sampler<'a>(&self, shared: &'a SharedMeshResources) -> &'a wgpu::Sampler {
        shared.gobo_sampler(self.gobo.as_ref().is_some_and(|g| g.nearest))
    }

    /// Active [`crate::VsmUniforms`] buffer, or the zeroed dummy buffer (`enabled = 0`) when VSM is off.
    #[cfg(feature = "virtual-shadows")]
    pub(crate) fn vsm_buffer<'a>(&'a self, shared: &'a SharedMeshResources) -> &'a wgpu::Buffer {
        self.vsm_buffer
            .as_ref()
            .unwrap_or_else(|| shared.dummy_vsm_buffer())
    }

    /// Whether fog is multiplied by probe light this frame: it opted in and there is a volume.
    pub(crate) fn tints_fog(&self) -> bool {
        self.fog_probe_light && self.irradiance.is_some()
    }
}

/// Bind-group layout entry of the probe atlas.
pub(crate) fn irradiance_volume_entry() -> wgpu::BindGroupLayoutEntry {
    crate::texture::sampled_texture_entry(IRRADIANCE_VOLUME_BINDING)
}

#[derive(Debug)]
struct UploadedAtlas {
    content_id: u64,
    size: [u32; 2],
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

/// Uploads the scene's volume when its probes change and hands out its binding.
#[derive(Debug, Default)]
pub(crate) struct IrradianceVolumeCache {
    atlas: Option<UploadedAtlas>,
}

impl IrradianceVolumeCache {
    /// The binding for `volume`, uploading its probes if they changed since the last call.
    ///
    /// Returns `None`, so the passes add no probe light, when there is no volume, its intensity
    /// is zero, or its atlas is larger than the device's 2D texture limit. A scene without a
    /// volume also releases the atlas.
    ///
    /// The cache holds one atlas: a renderer that alternates between scenes with different
    /// volumes uploads on every switch.
    #[cfg(feature = "compute")]
    pub(crate) fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        volume: Option<&IrradianceVolume>,
    ) -> Option<IrradianceVolumeBinding> {
        self.update_shifted(device, queue, volume, glam::DVec3::ZERO)
    }

    pub(crate) fn update_shifted(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        volume: Option<&IrradianceVolume>,
        origin_shift: glam::DVec3,
    ) -> Option<IrradianceVolumeBinding> {
        let Some(volume) = volume else {
            self.atlas = None;
            return None;
        };
        let intensity = volume.effective_intensity();
        let base_size = volume.atlas_size();
        let limit = device.limits().max_texture_dimension_2d;
        if intensity <= 0.0 || base_size[0] > limit || base_size[1] > limit {
            return None;
        }
        let [nx, ny, nz] = volume.counts();
        let slice_rows = volume.atlas_slice_rows();
        let height_with_mean = ny.saturating_mul(7).saturating_mul(slice_rows);
        let has_mean_face = height_with_mean <= limit;
        let gpu_size = [
            base_size[0],
            if has_mean_face {
                height_with_mean
            } else {
                base_size[1]
            },
        ];
        let current = self
            .atlas
            .as_ref()
            .is_some_and(|atlas| atlas.content_id == volume.content_id() && atlas.size == gpu_size);
        if !current {
            self.upload(device, queue, volume, gpu_size, has_mean_face);
        }
        let view = self.atlas.as_ref()?.view.clone();
        let extent = volume.max() - volume.min();
        let inv = |axis: usize| {
            if extent[axis] > 0.0 {
                1.0 / extent[axis]
            } else {
                0.0
            }
        };
        let min = if origin_shift == glam::DVec3::ZERO {
            volume.min()
        } else {
            (volume.min().as_dvec3() + origin_shift).as_vec3()
        };
        let signed_slice_rows = if has_mean_face {
            slice_rows as f32
        } else {
            -(slice_rows as f32)
        };
        Some(IrradianceVolumeBinding {
            view,
            origin: [min.x, min.y, min.z, intensity],
            inv_size: [inv(0), inv(1), inv(2), signed_slice_rows],
            counts: [
                nx as f32,
                ny as f32,
                nz as f32,
                volume.atlas_slices_per_row() as f32,
            ],
        })
    }

    fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        volume: &IrradianceVolume,
        size: [u32; 2],
        has_mean_face: bool,
    ) {
        let extent = wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        };
        // A same-sized atlas is rewritten in place, so bind groups that hold its view stay valid.
        if self.atlas.as_ref().is_none_or(|atlas| atlas.size != size) {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("relic-irradiance-volume-atlas"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: ATLAS_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.atlas = Some(UploadedAtlas {
                content_id: 0,
                size,
                texture,
                view,
            });
        }
        let Some(atlas) = &mut self.atlas else {
            return;
        };
        let rgba = volume.atlas_rgba();
        let texels: Vec<u16> = if has_mean_face {
            let [_, ny, _] = volume.counts();
            let slice_rows = volume.atlas_slice_rows() as usize;
            let face_block = (ny * size[0]) as usize;
            let alpha_one = f32_to_f16_clamped(1.0);
            let mut out = Vec::with_capacity((size[0] * size[1] * 4) as usize);
            for slice_row in 0..slice_rows {
                let base = slice_row * 6 * face_block;
                for pixel in &rgba[base..base + 6 * face_block] {
                    for value in pixel {
                        out.push(f32_to_f16_clamped(value.max(0.0)));
                    }
                }
                for k in 0..face_block {
                    let mut sum = [0.0_f32; 3];
                    for face in 0..6 {
                        let px = rgba[base + face * face_block + k];
                        sum[0] += px[0].max(0.0);
                        sum[1] += px[1].max(0.0);
                        sum[2] += px[2].max(0.0);
                    }
                    out.push(f32_to_f16_clamped(sum[0] * (1.0 / 6.0)));
                    out.push(f32_to_f16_clamped(sum[1] * (1.0 / 6.0)));
                    out.push(f32_to_f16_clamped(sum[2] * (1.0 / 6.0)));
                    out.push(alpha_one);
                }
            }
            out
        } else {
            rgba.iter()
                .flatten()
                .map(|value| f32_to_f16_clamped(value.max(0.0)))
                .collect()
        };
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &atlas.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size[0] * 8),
                rows_per_image: Some(size[1]),
            },
            extent,
        );
        atlas.content_id = volume.content_id();
    }
}
