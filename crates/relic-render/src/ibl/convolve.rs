//! Turns an equirectangular radiance image into an [`IblEnvironment`]: GGX-prefiltered specular
//! mips and a cosine-weighted irradiance cube.

use super::{
    CUBE_HALVES, HALF_FACES, IBL_IRRADIANCE_SIZE, IBL_SPECULAR_MIPS, IBL_SPECULAR_SIZE, IblCache,
    IblEnvironment, create_cube_face_mip_view, create_cube_texture,
    create_fullscreen_targets_pipeline,
};

/// Three faces of one level of a cubemap as render targets.
pub(super) type HalfCube = [wgpu::TextureView; HALF_FACES as usize];

/// Both halves of level `mip` of the cubemap `texture`.
pub(super) fn cube_halves(
    texture: &wgpu::Texture,
    label: &str,
    mip: u32,
) -> [HalfCube; CUBE_HALVES as usize] {
    std::array::from_fn(|half| {
        std::array::from_fn(|i| {
            let face = half as u32 * HALF_FACES + i as u32;
            create_cube_face_mip_view(texture, label, face, mip)
        })
    })
}

/// A fullscreen pipeline that draws a [`HalfCube`] in `format`.
pub(super) fn create_half_cube_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    fs_entry: &str,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let targets: [_; HALF_FACES as usize] = std::array::from_fn(|_| Some(format.into()));
    create_fullscreen_targets_pipeline(device, label, layout, shader, fs_entry, &targets)
}

/// Draws the three faces of `dst` with `pipeline`.
pub(super) fn draw_half_cube(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    pipeline: &wgpu::RenderPipeline,
    slot: &wgpu::BindGroup,
    source: &wgpu::BindGroup,
    dst: &HalfCube,
) {
    let attachments = dst.each_ref().map(|view| {
        Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })
    });
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &attachments,
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, slot, &[]);
    pass.set_bind_group(1, source, &[]);
    pass.draw(0..3, 0..1);
}

impl IblCache {
    /// Binds an equirectangular linear-radiance `view` as the source of a convolution.
    pub(crate) fn equirect_bind_group(
        &self,
        device: &wgpu::Device,
        view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-ibl-equirect-bg"),
            layout: &self.equirect_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Sampler(&self.equirect_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(view),
                },
            ],
        })
    }

    /// Allocates the cubemaps of an [`IblEnvironment`] without filtering anything into them.
    pub(crate) fn new_environment(&self, device: &wgpu::Device) -> IblEnvironment {
        let (prefiltered_tex, prefiltered_view) = create_cube_texture(
            device,
            "relic-ibl-prefiltered-cube",
            IBL_SPECULAR_SIZE,
            IBL_SPECULAR_MIPS,
        );
        let (irradiance_tex, irradiance_view) =
            create_cube_texture(device, "relic-ibl-irradiance-cube", IBL_IRRADIANCE_SIZE, 1);
        IblEnvironment {
            _prefiltered_tex: prefiltered_tex,
            prefiltered_view,
            _irradiance_tex: irradiance_tex,
            irradiance_view,
            brdf_lut_view: self.brdf_lut_view.clone(),
            sampler: self.sampler.clone(),
        }
    }

    /// Records the convolutions of the image bound by `equirect_bg` into `env`: its sharp
    /// specular level, a projection onto the source cube, and [`super::filter::CubeFilter`] from
    /// there.
    pub(crate) fn encode_convolution(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        equirect_bg: &wgpu::BindGroup,
        env: &IblEnvironment,
    ) {
        let label = "relic-ibl-face-mip";
        // The sharp level reads the image as it is, the source averages what its texels cover.
        let rough_slot = (IBL_SPECULAR_MIPS * CUBE_HALVES) as usize;
        let sharp = cube_halves(&env._prefiltered_tex, label, 0);
        for (first_slot, halves) in [(0, &sharp), (rough_slot, self.source.base())] {
            for (half, dst) in halves.iter().enumerate() {
                draw_half_cube(
                    encoder,
                    "relic-ibl-project-pass",
                    &self.project_pipeline,
                    &self.slot_bgs[first_slot + half],
                    equirect_bg,
                    dst,
                );
            }
        }
        let prefiltered: Vec<_> = (1..IBL_SPECULAR_MIPS)
            .flat_map(|mip| cube_halves(&env._prefiltered_tex, label, mip))
            .collect();
        let irradiance = cube_halves(&env._irradiance_tex, label, 0);
        self.filter.encode(
            encoder,
            &self.slot_bgs,
            &self.source,
            1,
            &prefiltered,
            &irradiance,
        );
    }
}
