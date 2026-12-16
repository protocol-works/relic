//! The probe atlas for passes that have no lit scene bind group: one small bind group of their
//! own, a [`ProbeLightGroup`], through which they read the scene's irradiance volume.
//!
//! What such a pass draws has no normal, so it takes the light of the probes around it from all
//! directions at once. The group holds two bind groups: one whose draws are lit by the probes
//! and one whose draws are not. A draw picks between them, so instances carry no extra data.
//! Both tint the fog when the scene's fog opted in.
//!
//! [`crate::SpritePass`], [`crate::PointsPass`], [`crate::LinePass`] and the compute particle
//! pass read it in the vertex stage, in a second variant of their shader
//! ([`probe_variant_wgsl`]), so draws that use no probe light run the plain variant. The mirror
//! and custom-shader passes read it per fragment ([`probe_light_wgsl`]).

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use super::{ATLAS_FORMAT, IrradianceVolumeBinding, irradiance_volume_core_wgsl};
use crate::context::uniform_entry;

/// Uniform block of a [`ProbeLightGroup`] (64 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct ProbeLightUniforms {
    /// [`IrradianceVolumeBinding::origin`]; `w == 0.0` means no volume.
    irr_origin: [f32; 4],
    /// [`IrradianceVolumeBinding::inv_size`].
    irr_inv_size: [f32; 4],
    /// [`IrradianceVolumeBinding::counts`].
    irr_counts: [f32; 4],
    /// `x` is `1.0` when the probes light the draw, `y` is `1.0` when they tint the fog.
    irr_flags: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<ProbeLightUniforms>() == 64);

/// How the shader template of a pass takes probe light in its vertex stage.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ProbeShader {
    /// Bind group index of the pass's [`ProbeLightGroup`].
    pub(crate) group: u32,
    /// First of the two `@location`s the probe variant adds to the vertex output.
    pub(crate) first_location: u32,
    /// WGSL expression, in the vertex stage, of the world position to read the probes at.
    pub(crate) sample_at: &'static str,
    /// Whether one read serves the whole primitive (a billboard, read at its centre) rather
    /// than being blended between vertices.
    pub(crate) flat: bool,
}

impl ProbeShader {
    /// A billboard pass whose vertex stage names the billboard's centre `world_center`.
    pub(crate) const fn billboard(first_location: u32) -> Self {
        Self {
            group: 2,
            first_location,
            sample_at: "world_center",
            flat: true,
        }
    }
}

/// One of the two shaders of a pass, from its `template`: the plain one when `probe` is
/// `false`, and otherwise the one that reads the group, for draws the probes light or whose fog
/// they tint. Draws that use no probe light keep the plain shader, so they pay nothing.
///
/// The template marks where probe light enters: `//PROBE_VARYINGS` in the vertex output,
/// `//PROBE_VERTEX` in the vertex stage, whose output is `out`, and `/*PROBE_SURFACE*/` and
/// `/*PROBE_FOG*/` after the colour and fog colour of the fragment stage, whose input is `in`.
pub(crate) fn probe_variant_wgsl(template: &str, probe: bool, shader: ProbeShader) -> String {
    if !probe {
        return [
            "//PROBE_VARYINGS",
            "//PROBE_VERTEX",
            "/*PROBE_SURFACE*/",
            "/*PROBE_FOG*/",
        ]
        .iter()
        .fold(template.to_owned(), |wgsl, marker| wgsl.replace(marker, ""));
    }
    let first = shader.first_location;
    let interpolate = if shader.flat {
        " @interpolate(flat)"
    } else {
        ""
    };
    let varyings = format!(
        "@location({first}){interpolate} surface_light: vec3<f32>,\n    \
         @location({}){interpolate} fog_light: vec3<f32>,",
        first + 1
    );
    let vertex = format!(
        "let tint = probe_tint({});\n    \
         out.surface_light = tint.surface;\n    \
         out.fog_light = tint.fog;",
        shader.sample_at
    );
    let wgsl = template
        .replace("//PROBE_VARYINGS", &varyings)
        .replace("//PROBE_VERTEX", &vertex)
        .replace("/*PROBE_SURFACE*/", " * in.surface_light")
        .replace("/*PROBE_FOG*/", " * in.fog_light");
    format!("{wgsl}\n{}", probe_light_wgsl(shader.group))
}

/// Declares a [`ProbeLightGroup`] at `@group(group)`, the probe lookups
/// (`irradiance_volume_light`, `irradiance_volume_ambient`) and `probe_tint`.
pub(crate) fn probe_light_wgsl(group: u32) -> String {
    format!(
        r#"
struct ProbeLight {{
    irr_origin: vec4<f32>,
    irr_inv_size: vec4<f32>,
    irr_counts: vec4<f32>,
    irr_flags: vec4<f32>,
}};

@group({group}) @binding(0) var<uniform> probe: ProbeLight;
@group({group}) @binding(1) var irradiance_volume_atlas: texture_2d<f32>;
@group({group}) @binding(2) var probe_sampler: sampler;
{}
// What probe light multiplies at one point: `surface` the colour drawn there, `fog` the fog
// colour. Both are 1.0 unless the draw or the fog opted in and the scene has a volume.
struct ProbeTint {{
    surface: vec3<f32>,
    fog: vec3<f32>,
}};

fn probe_tint(world_pos: vec3<f32>) -> ProbeTint {{
    var tint = ProbeTint(vec3<f32>(1.0), vec3<f32>(1.0));
    if probe.irr_flags.x > 0.5 || probe.irr_flags.y > 0.5 {{
        let light = irradiance_volume_ambient(world_pos);
        if probe.irr_flags.x > 0.5 {{
            tint.surface = light;
        }}
        if probe.irr_flags.y > 0.5 {{
            tint.fog = light;
        }}
    }}
    return tint;
}}
"#,
        irradiance_volume_core_wgsl("probe", "probe_sampler")
    )
}

/// The bind groups through which a pass without a lit scene bind group reads the scene's
/// probes.
#[derive(Debug)]
pub(crate) struct ProbeLightGroup {
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// Bound while the scene has no volume; the shader never reads it.
    placeholder: wgpu::TextureView,
    /// The atlas the bind groups hold (`None` holds the placeholder).
    bound: Option<wgpu::TextureView>,
    /// Indexed by `usize::from(lit)`.
    buffers: [wgpu::Buffer; 2],
    uploaded: [ProbeLightUniforms; 2],
    bind_groups: [wgpu::BindGroup; 2],
}

impl ProbeLightGroup {
    /// A group with no volume, so its draws are left as they are, read by the shader `stages`.
    pub(crate) fn new(device: &wgpu::Device, stages: wgpu::ShaderStages) -> Self {
        let vertex = stages;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-probe-light-bgl"),
            entries: &[
                uniform_entry(0, vertex),
                wgpu::BindGroupLayoutEntry {
                    visibility: vertex,
                    ..crate::texture::sampled_texture_entry(1)
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: vertex,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("relic-probe-light-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let placeholder = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("relic-probe-light-placeholder"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: ATLAS_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        let uploaded = [ProbeLightUniforms::zeroed(); 2];
        let buffers = uploaded.map(|uniforms| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-probe-light-uniforms"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });
        let bind_groups = Self::bind(device, &layout, &buffers, &placeholder, &sampler);
        Self {
            layout,
            sampler,
            placeholder,
            bound: None,
            buffers,
            uploaded,
            bind_groups,
        }
    }

    fn bind(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        buffers: &[wgpu::Buffer; 2],
        atlas: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
    ) -> [wgpu::BindGroup; 2] {
        [0, 1].map(|lit| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-probe-light-bg"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffers[lit].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(atlas),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                ],
            })
        })
    }

    /// Layout of the group, for the pass's pipeline layout.
    pub(crate) fn layout(&self) -> &wgpu::BindGroupLayout {
        &self.layout
    }

    /// Points the group at this frame's `volume` (`None` leaves every draw as it is) and says
    /// whether the fog takes its light. It writes a uniform or rebuilds the bind groups only
    /// when something changed since the last call.
    #[cfg(feature = "compute")]
    pub(crate) fn set(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        volume: Option<&IrradianceVolumeBinding>,
        tint_fog: bool,
    ) {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.set_with(device, &mut uploader, volume, tint_fog);
    }

    /// Like [`Self::set`], writing probe uniforms through `uploader`.
    pub(crate) fn set_with(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        volume: Option<&IrradianceVolumeBinding>,
        tint_fog: bool,
    ) {
        let atlas = volume.map(|volume| &volume.view);
        if self.bound.as_ref() != atlas {
            self.bound = atlas.cloned();
            self.bind_groups = Self::bind(
                device,
                &self.layout,
                &self.buffers,
                atlas.unwrap_or(&self.placeholder),
                &self.sampler,
            );
        }
        for lit in [false, true] {
            let uniforms =
                volume.map_or_else(ProbeLightUniforms::zeroed, |volume| ProbeLightUniforms {
                    irr_origin: volume.origin,
                    irr_inv_size: volume.inv_size,
                    irr_counts: volume.counts,
                    irr_flags: [flag(lit), flag(tint_fog), 0.0, 0.0],
                });
            let slot = usize::from(lit);
            if self.uploaded[slot] != uniforms {
                uploader.write_buffer(&self.buffers[slot], 0, bytemuck::bytes_of(&uniforms));
                self.uploaded[slot] = uniforms;
            }
        }
    }

    /// Whether a draw needs the probe shader: there is a volume, and it lights the draw (`lit`)
    /// or tints the fog.
    pub(crate) fn applies(&self, lit: bool) -> bool {
        let flags = self.uploaded[usize::from(lit)].irr_flags;
        flags[0] > 0.5 || flags[1] > 0.5
    }

    /// Binds the group at index `group` for the draws that follow; `lit` multiplies their
    /// colour by probe light.
    pub(crate) fn bind_for_draw(&self, pass: &mut wgpu::RenderPass<'_>, group: u32, lit: bool) {
        pass.set_bind_group(group, &self.bind_groups[usize::from(lit)], &[]);
    }
}

fn flag(on: bool) -> f32 {
    f32::from(u8::from(on))
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEMPLATE: &str = "struct Out {\n    //PROBE_VARYINGS\n};\nfn vs() {\n    //PROBE_VERTEX\n}\n\
                            fn fs() { let c = base/*PROBE_SURFACE*/ + fog/*PROBE_FOG*/; }";

    #[test]
    fn the_plain_billboard_shader_carries_nothing_of_the_probe_path() {
        let plain = probe_variant_wgsl(TEMPLATE, false, ProbeShader::billboard(3));
        assert!(!plain.to_lowercase().contains("probe"), "{plain}");
        assert!(plain.contains("let c = base + fog;"));

        let probe = probe_variant_wgsl(TEMPLATE, true, ProbeShader::billboard(3));
        assert!(!probe.contains("PROBE"), "every marker is replaced");
        assert!(probe.contains("@location(3) @interpolate(flat) surface_light"));
        assert!(probe.contains("@location(4) @interpolate(flat) fog_light"));
        assert!(probe.contains("base * in.surface_light + fog * in.fog_light"));
        assert!(probe.contains("fn probe_tint"));
    }
}
