//! What the lit mesh pipelines share and no colour hook changes: fallback textures, dummy IBL and
//! shadow resources, the area light lookup table and the depth pre-pass.

use std::sync::{Mutex, OnceLock};

#[cfg(feature = "virtual-shadows")]
use bytemuck::Zeroable;
#[cfg(feature = "virtual-shadows")]
use wgpu::util::DeviceExt;

use crate::area_light::LtcLut;
use crate::context::{supports_shader_f16, supports_subgroups, uniform_entry};
use crate::ibl::DummyIbl;
use crate::light_clusters::{MeshShaderCaps, create_cluster_texture};
use crate::shadow::{
    create_depth_texture, create_shadow_comparison_sampler, record_depth_clear_pass,
};
use crate::texture::{
    DefaultTextures, SurfaceDetailBinding, SurfaceDetailParams, SurfaceDetailUniform,
    create_surface_detail_bind_group, create_surface_detail_layout,
};

use super::super::depth_wgsl::DEPTH_PREPASS_WGSL;
use super::super::lightmap_uv;

/// The one-time uploads in here run once, so this is shared and never cloned or made twice.
#[derive(Debug)]
pub(crate) struct SharedMeshStatics {
    pub(super) device: wgpu::Device,
    pub(crate) defaults: DefaultTextures,
    pub(super) dummy_ibl: OnceLock<DummyIbl>,
    pub(super) ltc_lut: LtcLut,
    pub(super) gobo_nearest_sampler: wgpu::Sampler,
    _dummy_shadow_texture: wgpu::Texture,
    pub(super) dummy_shadow_view: wgpu::TextureView,
    pub(super) dummy_shadow_sampler: wgpu::Sampler,
    pub(super) dummy_shadow_init_cmd: Mutex<Option<wgpu::CommandBuffer>>,
    _dummy_clusters_texture: wgpu::Texture,
    pub(super) dummy_clusters_view: wgpu::TextureView,
    #[cfg(feature = "virtual-shadows")]
    pub(super) dummy_vsm_buffer: wgpu::Buffer,
    pub(super) no_lightmap_uvs: wgpu::Buffer,
    /// `@group(2)` layout of a material's surface detail, read only by the surface-detail
    /// shader variants.
    pub(crate) detail_bgl: wgpu::BindGroupLayout,
    /// Surface-detail bind group with both layers off, for a surface-detail draw given none.
    pub(super) no_detail_bg: wgpu::BindGroup,
    /// `@group(0)` layout of the vertex-only camera depth pre-pass (`view_proj` uniform).
    pub(super) depth_bgl: wgpu::BindGroupLayout,
    pub(crate) depth_layout: wgpu::PipelineLayout,
    pub(super) depth_shader: OnceLock<wgpu::ShaderModule>,
}

impl SharedMeshStatics {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let defaults = DefaultTextures::from_device(device);
        let detail_bgl = create_surface_detail_layout(device);
        let no_detail = SurfaceDetailParams::new(device, &SurfaceDetailUniform::default());
        let no_detail_bg = create_surface_detail_bind_group(
            device,
            &detail_bgl,
            SurfaceDetailBinding {
                detail: None,
                placeholder: &defaults.white_linear,
                params: &no_detail,
            },
        );
        let depth_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-mesh-depth-prepass-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX)],
        });
        let depth_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-mesh-depth-prepass-pl"),
            bind_group_layouts: &[Some(&depth_bgl)],
            immediate_size: 0,
        });
        let (dummy_shadow_texture, dummy_shadow_view) =
            create_depth_texture(device, "relic-mesh-dummy-shadow", 1);
        let dummy_shadow_sampler = create_shadow_comparison_sampler(device);
        let mut init_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-mesh-dummy-shadow-init"),
        });
        record_depth_clear_pass(
            &mut init_enc,
            &dummy_shadow_view,
            "relic-mesh-dummy-shadow-clear",
        );

        let (dummy_clusters_texture, dummy_clusters_view) = create_cluster_texture(device, 1, 1);
        #[cfg(feature = "virtual-shadows")]
        let dummy_vsm_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-mesh-dummy-vsm-uniforms"),
            contents: bytemuck::bytes_of(&crate::virtual_shadows::VsmUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let gobo_nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("relic-spot-gobo-nearest-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        Self {
            device: device.clone(),
            defaults,
            dummy_ibl: OnceLock::new(),
            ltc_lut: LtcLut::new(device),
            gobo_nearest_sampler,
            _dummy_shadow_texture: dummy_shadow_texture,
            dummy_shadow_view,
            dummy_shadow_sampler,
            dummy_shadow_init_cmd: Mutex::new(Some(init_enc.finish())),
            _dummy_clusters_texture: dummy_clusters_texture,
            dummy_clusters_view,
            #[cfg(feature = "virtual-shadows")]
            dummy_vsm_buffer,
            no_lightmap_uvs: lightmap_uv::create_empty_buffer(device),
            detail_bgl,
            no_detail_bg,
            depth_bgl,
            depth_layout,
            depth_shader: OnceLock::new(),
        }
    }

    /// Creates the `@group(0)` bind group for the vertex-only camera depth pre-pass reading
    /// `view_proj` from `camera_uniform_buf` ([`crate::CameraBinding::buffer`]).
    pub(crate) fn create_depth_bind_group(
        &self,
        camera_uniform_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-mesh-depth-prepass-bg"),
            layout: &self.depth_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_uniform_buf.as_entire_binding(),
            }],
        })
    }

    pub(super) fn depth_shader(&self) -> &wgpu::ShaderModule {
        self.depth_shader.get_or_init(|| {
            self.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("relic-mesh-depth-prepass-shader"),
                    source: wgpu::ShaderSource::Wgsl(DEPTH_PREPASS_WGSL.into()),
                })
        })
    }

    /// The surface-detail bind group with both layers off.
    pub(crate) fn no_detail_bind_group(&self) -> &wgpu::BindGroup {
        &self.no_detail_bg
    }

    pub(crate) fn dummy_ibl(&self) -> &DummyIbl {
        self.dummy_ibl.get_or_init(|| DummyIbl::new(&self.device))
    }

    /// Zeroed lightmap UV stream for batches whose mesh has none.
    #[inline]
    pub(crate) fn no_lightmap_uvs(&self) -> &wgpu::Buffer {
        &self.no_lightmap_uvs
    }

    /// Placeholder cluster-mask view for passes that visit every light.
    pub(crate) fn dummy_clusters_view(&self) -> &wgpu::TextureView {
        &self.dummy_clusters_view
    }

    /// Zeroed [`crate::VsmUniforms`] buffer (`enabled = 0`) bound when Virtual Shadow Maps are inactive.
    #[cfg(feature = "virtual-shadows")]
    #[inline]
    pub(crate) fn dummy_vsm_buffer(&self) -> &wgpu::Buffer {
        &self.dummy_vsm_buffer
    }

    /// `ClampToEdge` sampler for spotlight gobo projection (`Nearest` or trilinear `Linear`).
    pub(crate) fn gobo_sampler(&self, nearest: bool) -> &wgpu::Sampler {
        if nearest {
            &self.gobo_nearest_sampler
        } else {
            self.dummy_ibl().sampler()
        }
    }

    #[inline]
    pub(crate) fn shader_caps(&self) -> MeshShaderCaps {
        MeshShaderCaps {
            shader_f16: supports_shader_f16(&self.device),
            subgroups: supports_subgroups(&self.device),
        }
    }

    pub(crate) fn flush_fallback_init(&self, queue: &wgpu::Queue) {
        self.defaults.ensure_uploaded_shared(queue);
        self.ltc_lut.ensure_uploaded(queue);
        if let Some(dummy_ibl) = self.dummy_ibl.get() {
            dummy_ibl.ensure_initialized_shared(queue);
        }
        let cmd = match self.dummy_shadow_init_cmd.lock() {
            Ok(mut guard) => guard.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        };
        if let Some(cmd) = cmd {
            queue.submit([cmd]);
        }
    }

    /// Records all one-time fallback clears and LUT bakes (LTC + BRDF LUT, dummy shadow depth
    /// clear, and dummy IBL when initialized or requested) directly onto `encoder`, avoiding
    /// standalone mid-frame [`wgpu::Queue::submit`] calls.
    pub(crate) fn encode_fallback_init(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        init_dummy_ibl: bool,
    ) {
        self.defaults.ensure_uploaded_shared(queue);
        self.ltc_lut.encode_init(&self.device, queue, encoder);
        if init_dummy_ibl {
            self.dummy_ibl().encode_init(&self.device, encoder);
        } else if let Some(dummy_ibl) = self.dummy_ibl.get() {
            dummy_ibl.encode_init(&self.device, encoder);
        }
        let had_shadow = match self.dummy_shadow_init_cmd.lock() {
            Ok(mut guard) => guard.take().is_some(),
            Err(poisoned) => poisoned.into_inner().take().is_some(),
        };
        if had_shadow {
            record_depth_clear_pass(
                encoder,
                &self.dummy_shadow_view,
                "relic-mesh-dummy-shadow-clear",
            );
        }
    }
}
