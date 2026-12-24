//! Shader and pipelines that draw [`super::GpuParticleSystem`].

use std::sync::OnceLock;

use super::particle_probe_light::PROBE_SHADER;
use super::particles::{GpuSimParticle, PARTICLE_INSTANCE_ATTRS, UNIT_QUAD_ATTRS, UnitQuadVertex};
use super::taa_mask::reactive_mask_pipeline;
use crate::color_hook::ColorHookBinding;
use crate::context::{TargetFormats, color_target};
use crate::irradiance_volume::probe_variant_wgsl;

const ADDITIVE_BLENDING: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::SrcAlpha,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
};

const PARTICLE_RENDER_WGSL: &str = r#"
struct DrawUniforms {
    view_proj: mat4x4<f32>,
    camera_right_scale: vec4<f32>,
    camera_up: vec4<f32>,
    camera_pos: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: DrawUniforms;

struct VertIn {
    @location(0) quad: vec2<f32>,
    @location(1) pos_life: vec4<f32>,
    @location(2) vel_size: vec4<f32>,
    @location(3) color: vec4<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_xy: vec2<f32>,
    @location(1) color: vec4<f32>,
    //PROBE_VARYINGS
    //@hook:    @location(4) @interpolate(flat) center: vec3<f32>,
};

@vertex
fn vs_main(v: VertIn) -> VertOut {
    let radius = max(v.vel_size.w * u.camera_right_scale.w, 1e-4);
    let world_pos = v.pos_life.xyz
        + (u.camera_right_scale.xyz * v.quad.x + u.camera_up.xyz * v.quad.y) * radius;
    let life_fade = clamp(v.pos_life.w * 2.5, 0.0, 1.0);

    var out: VertOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.local_xy = v.quad;
    out.color = vec4<f32>(v.color.rgb, v.color.a * life_fade);
    //@hook:    out.center = v.pos_life.xyz;
    //PROBE_VERTEX
    return out;
}

@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.local_xy, in.local_xy);
    if r2 > 1.0 {
        discard;
    }
    let falloff = exp(-r2 * 3.0) * (1.0 - r2);
    let core = exp(-r2 * 9.5) * 0.45;
    let alpha = clamp(in.color.a * (falloff + core), 0.0, 1.0);
    if alpha < 0.003 {
        discard;
    }
    let rgb = in.color.rgb/*PROBE_SURFACE*/ * (1.0 + core);
    //@hook:    return vec4<f32>(_relic_hook(rgb, in.center), alpha);
    return vec4<f32>(rgb, alpha); //@nohook
}

/// TAA reactive mask: the whole disc a particle may cover.
@fragment
fn fs_mask(in: VertOut) -> @location(0) vec4<f32> {
    if dot(in.local_xy, in.local_xy) > 1.0 {
        discard;
    }
    return vec4<f32>(1.0);
}
"#;

/// Everything that depends on the colour hook. The hook's block follows the other bind groups of a
/// variant.
#[derive(Debug)]
pub(super) struct ParticlePipelines {
    hook: Option<ColorHookBinding>,
    formats: TargetFormats,
    draw_bgl: wgpu::BindGroupLayout,
    probe_bgl: wgpu::BindGroupLayout,
    /// Indexed by `[probe as usize][additive as usize]`, where `probe` is the shader variant
    /// that reads the probe volume.
    render: [[wgpu::RenderPipeline; 2]; 2],
    /// Shader and layout of the plain render variant, for the TAA reactive mask pipeline.
    mask_source: (wgpu::ShaderModule, wgpu::PipelineLayout),
    /// Built on the first [`Self::set_for_mask`].
    mask: OnceLock<wgpu::RenderPipeline>,
}

/// Bind group of the hook's block in the variant with or without `probe`.
fn hook_group(probe: bool) -> u32 {
    if probe { PROBE_SHADER.group + 1 } else { 1 }
}

impl ParticlePipelines {
    pub(super) fn new(
        device: &wgpu::Device,
        formats: TargetFormats,
        draw_bgl: wgpu::BindGroupLayout,
        probe_bgl: wgpu::BindGroupLayout,
        hook: Option<&ColorHookBinding>,
    ) -> Self {
        let render_shaders = [false, true].map(|probe| {
            let source = probe_variant_wgsl(PARTICLE_RENDER_WGSL, probe, PROBE_SHADER);
            crate::shader_module::create(
                device,
                "relic-compute-particle-render-shader",
                &source,
                hook.map(|hook| hook.shader(hook_group(probe))),
                None,
            )
        });
        let render_pls = [None, Some(&probe_bgl)].map(|probe_bgl| {
            let groups = [
                Some(&draw_bgl),
                probe_bgl,
                hook.map(ColorHookBinding::layout),
            ];
            let groups: Vec<_> = groups.into_iter().filter(Option::is_some).collect();
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("relic-compute-particle-render-pl"),
                bind_group_layouts: &groups,
                immediate_size: 0,
            })
        });
        let vertex_buffers = particle_vertex_buffers();
        let make_render_pipeline = |probe: bool, additive: bool| {
            let render_shader = &render_shaders[usize::from(probe)];
            let blend = if additive {
                ADDITIVE_BLENDING
            } else {
                wgpu::BlendState::ALPHA_BLENDING
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("relic-compute-particle-render-pipeline"),
                layout: Some(&render_pls[usize::from(probe)]),
                vertex: wgpu::VertexState {
                    module: render_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &vertex_buffers,
                },
                fragment: Some(wgpu::FragmentState {
                    module: render_shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &color_target(formats.color, Some(blend)),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: formats.depth_state(false, wgpu::CompareFunction::LessEqual),
                multisample: formats.multisample(),
                multiview_mask: None,
                cache: None,
            })
        };
        let render = [false, true]
            .map(|probe| [false, true].map(|additive| make_render_pipeline(probe, additive)));
        let [plain_shader, _] = render_shaders;
        let [plain_pl, _] = render_pls;

        Self {
            hook: hook.cloned(),
            formats,
            draw_bgl,
            probe_bgl,
            render,
            mask_source: (plain_shader, plain_pl),
            mask: OnceLock::new(),
        }
    }

    pub(super) fn set_color_hook(
        &mut self,
        device: &wgpu::Device,
        hook: Option<&ColorHookBinding>,
    ) {
        if ColorHookBinding::same_source(self.hook.as_ref(), hook) {
            self.hook = hook.cloned();
            return;
        }
        let (draw_bgl, probe_bgl) = (self.draw_bgl.clone(), self.probe_bgl.clone());
        *self = Self::new(device, self.formats, draw_bgl, probe_bgl, hook);
    }

    /// Sets the pipeline of a draw, and the bind group of the hook if there is one.
    pub(super) fn set_for_draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        probe: bool,
        additive: bool,
    ) {
        pass.set_pipeline(&self.render[usize::from(probe)][usize::from(additive)]);
        self.bind_hook(pass, probe);
    }

    /// Like [`Self::set_for_draw`], for the TAA reactive mask.
    pub(super) fn set_for_mask(&self, device: &wgpu::Device, pass: &mut wgpu::RenderPass<'_>) {
        let pipeline = self.mask.get_or_init(|| {
            let (shader, layout) = &self.mask_source;
            reactive_mask_pipeline(
                device,
                "relic-compute-particle-taa-mask-pipeline",
                shader,
                layout,
                &particle_vertex_buffers(),
                "fs_mask",
            )
        });
        pass.set_pipeline(pipeline);
        self.bind_hook(pass, false);
    }

    fn bind_hook(&self, pass: &mut wgpu::RenderPass<'_>, probe: bool) {
        if let Some(hook) = &self.hook {
            pass.set_bind_group(hook_group(probe), hook.bind_group(), &[]);
        }
    }
}

/// The unit quad per vertex and one [`GpuSimParticle`] per instance.
fn particle_vertex_buffers() -> [Option<wgpu::VertexBufferLayout<'static>>; 2] {
    [
        Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<UnitQuadVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &UNIT_QUAD_ATTRS,
        }),
        Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuSimParticle>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &PARTICLE_INSTANCE_ATTRS,
        }),
    ]
}
