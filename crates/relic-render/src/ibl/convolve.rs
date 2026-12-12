//! The cubemap convolutions that turn an equirectangular radiance image into an
//! [`IblEnvironment`]: GGX-prefiltered specular mips and a cosine-weighted irradiance cube.
//! Loaded environment maps and reflection probes share them.

use super::{
    CUBE_FACES, IBL_IRRADIANCE_SIZE, IBL_SPECULAR_MIPS, IBL_SPECULAR_SIZE, IblCache,
    IblEnvironment, create_cube_face_mip_view, create_cube_texture,
};

/// Begins a pass that clears `view` to black and draws into it.
pub(super) fn begin_color_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    label: &str,
    view: &wgpu::TextureView,
) -> wgpu::RenderPass<'e> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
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

    /// Records the GGX prefilter of every face and roughness mip, then the cosine irradiance
    /// convolution, from the image bound by `equirect_bg` into `env`.
    pub(crate) fn encode_convolution(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        equirect_bg: &wgpu::BindGroup,
        env: &IblEnvironment,
    ) {
        for mip in 0..IBL_SPECULAR_MIPS {
            for face in 0..CUBE_FACES {
                let dst = create_cube_face_mip_view(
                    &env._prefiltered_tex,
                    "relic-ibl-prefilter-face-mip",
                    face,
                    mip,
                );
                let mut pass = begin_color_pass(encoder, "relic-ibl-prefilter-pass", &dst);
                pass.set_pipeline(&self.prefilter_pipeline);
                pass.set_bind_group(0, &self.slot_bgs[(mip * CUBE_FACES + face) as usize], &[]);
                pass.set_bind_group(1, equirect_bg, &[]);
                pass.draw(0..3, 0..1);
            }
        }
        let irradiance_slot = (IBL_SPECULAR_MIPS * CUBE_FACES) as usize;
        for face in 0..CUBE_FACES {
            let dst = create_cube_face_mip_view(
                &env._irradiance_tex,
                "relic-ibl-irradiance-face",
                face,
                0,
            );
            let mut pass = begin_color_pass(encoder, "relic-ibl-irradiance-pass", &dst);
            pass.set_pipeline(&self.irradiance_pipeline);
            pass.set_bind_group(0, &self.slot_bgs[irradiance_slot + face as usize], &[]);
            pass.set_bind_group(1, equirect_bg, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}
