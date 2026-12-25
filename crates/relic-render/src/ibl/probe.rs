//! Reflection probes ([`CubeProbe`]): six rendered faces filtered into an [`IblEnvironment`]
//! entirely on the GPU.
//!
//! The faces are copied into a cubemap and filtered from its mips ([`CubeFilter`]), like a loaded
//! environment. Nothing is read back.

use super::{
    CUBE_FACES, CUBE_HALVES, CubeFilter, FilterQuality, HalfCube, IBL_SPECULAR_MIPS, IblCache,
    IblEnvironment, SourceCube, cube_halves,
};

/// The filter shared by every [`CubeProbe`] of a renderer.
#[derive(Debug)]
pub(crate) struct ProbeBaker {
    filter: CubeFilter,
}

impl ProbeBaker {
    /// Compiles the filter for faces captured in `face_format`.
    pub(crate) fn new(
        device: &wgpu::Device,
        cache: &IblCache,
        face_format: wgpu::TextureFormat,
    ) -> Self {
        let quality = FilterQuality {
            specular_samples: 32,
            irradiance_samples: 64,
            captured_faces: true,
        };
        Self {
            filter: CubeFilter::new(device, &cache.slot_bgl, face_format, quality),
        }
    }

    /// Whether the baker filters faces captured in `face_format`.
    pub(crate) fn matches(&self, face_format: wgpu::TextureFormat) -> bool {
        self.filter.source_format() == face_format
    }
}

/// GPU storage of one reflection probe: the six captured faces, cached convolution render-target
/// views, and the [`IblEnvironment`] filtered from them. Re-baking reuses every texture and view.
#[derive(Debug)]
pub(crate) struct CubeProbe {
    resolution: u32,
    format: wgpu::TextureFormat,
    faces: SourceCube,
    prefilter_views: Vec<HalfCube>,
    irradiance_views: [HalfCube; CUBE_HALVES as usize],
    env: IblEnvironment,
}

impl CubeProbe {
    /// Allocates a probe whose faces are `resolution` pixels square in the format of `baker`,
    /// that of the targets the faces are rendered into.
    pub(crate) fn new(
        device: &wgpu::Device,
        cache: &IblCache,
        baker: &ProbeBaker,
        resolution: u32,
    ) -> Self {
        let resolution = resolution.max(1);
        let faces = SourceCube::new(device, &baker.filter, resolution);
        let env = cache.new_environment(device);
        let prefilter_views = (0..IBL_SPECULAR_MIPS)
            .flat_map(|mip| cube_halves(&env._prefiltered_tex, "relic-probe-prefilter-face", mip))
            .collect();
        let irradiance_views = cube_halves(&env._irradiance_tex, "relic-probe-irradiance-face", 0);

        Self {
            resolution,
            format: baker.filter.source_format(),
            faces,
            prefilter_views,
            irradiance_views,
            env,
        }
    }

    /// Whether this probe was allocated for `resolution`-pixel faces in `format`.
    pub(crate) fn matches(&self, resolution: u32, format: wgpu::TextureFormat) -> bool {
        self.resolution == resolution.max(1) && self.format == format
    }

    /// The environment filtered by the last [`Self::encode_bake`].
    pub(crate) fn env(&self) -> &IblEnvironment {
        &self.env
    }

    /// Copies a rendered face (a single-sample `resolution`-square texture in the probe's
    /// format) into the cubemap. A captured face is a cubemap's mirrored in `z`, which swaps the
    /// two `z` faces.
    pub(crate) fn encode_face_copy(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        rendered: &wgpu::Texture,
        face: u32,
    ) {
        let layer = match face.min(CUBE_FACES - 1) {
            4 => 5,
            5 => 4,
            side => side,
        };
        encoder.copy_texture_to_texture(
            rendered.as_image_copy(),
            wgpu::TexelCopyTextureInfo {
                texture: self.faces.texture(),
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: self.resolution,
                height: self.resolution,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Filters the six captured faces directly into [`Self::env`].
    pub(crate) fn encode_bake(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        cache: &IblCache,
        baker: &ProbeBaker,
    ) {
        baker.filter.encode(
            encoder,
            &cache.slot_bgs,
            &self.faces,
            0,
            &self.prefilter_views,
            &self.irradiance_views,
        );
    }
}
