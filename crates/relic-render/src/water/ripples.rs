//! Opt-in interactive 2D shallow-water ripple simulation (`water-ripples` feature).
//!
//! Runs a damped 5-tap Laplacian wave equation in a `256 × 256` ping-pong `Rgba16Float` render
//! target pair (`Features::empty()`, `Limits::downlevel_defaults()`, `< 0.1 ms` per step). Each
//! texel stores `(h_curr, h_prev, slope_x, slope_z)` so [`crate::water::WaterPass`] reads both
//! wave height and tangent-space normal slope in a single bilinear sample.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use relic_core::{WaterEntry, WaterRippleImpulse};
use wgpu::util::DeviceExt;

use crate::context::uniform_entry;
use crate::upload::StagingBelt;

/// Texels per side of each per-surface shallow-water heightfield.
pub(crate) const RIPPLE_SIM_SIZE: u32 = 256;

/// Renderable & filterable HDR format used for the ping-pong shallow-water heightfield.
pub(crate) const RIPPLE_SIM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Maximum number of [`WaterRippleImpulse`] splashes injected in a single simulation step.
pub(crate) const MAX_IMPULSES_PER_STEP: usize = 8;

/// Fixed simulation substep duration (`60 Hz`) for deterministic CFL-stable wave propagation.
const FIXED_STEP_DT: f32 = 1.0 / 60.0;

/// Maximum catch-up substeps on a cold start (e.g. headless `--snap --at 2.0`).
const MAX_COLD_START_SUBSTEPS: usize = 120;

/// Maximum substeps per frame during steady-state interactive rendering.
const MAX_STEADY_SUBSTEPS: usize = 8;

/// Squared wave speed (`c^2 <= 0.5` required for 2D 5-tap Laplacian CFL stability).
const WAVE_C2: f32 = 0.28;

/// Multiplier converting finite-difference heightfield gradients into water normal slopes.
const SLOPE_SCALE: f32 = 2.2;

/// Fullscreen 2D shallow-water wave propagation & Gaussian impulse injection shader.
const RIPPLE_SIM_WGSL: &str = r#"
struct RippleUniforms {
    // x = damping, y = wave_c2, z = slope_scale, w = aspect (world_width / world_depth).
    params: vec4<f32>,
    // x = impulse_count, y = reset (1.0 clears prior state), z = propagate (1.0 steps wave eq), w = 1 / size.
    control: vec4<f32>,
    // xy = surface UV in [0, 1], z = radius / world_depth, w = signed strength.
    impulses: array<vec4<f32>, 8>,
};

@group(0) @binding(0) var<uniform> u: RippleUniforms;
@group(0) @binding(1) var prev_state: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) frag_pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dim = vec2<i32>(textureDimensions(prev_state, 0));
    let max_coord = dim - vec2<i32>(1);
    let coord = clamp(vec2<i32>(frag_pos.xy), vec2<i32>(0), max_coord);
    let uv = (vec2<f32>(coord) + vec2<f32>(0.5)) / vec2<f32>(dim);

    var h_curr = 0.0;
    var h_prev = 0.0;
    var h_next = 0.0;
    var slope = vec2<f32>(0.0);

    if u.control.y < 0.5 {
        let c = textureLoad(prev_state, coord, 0);
        h_curr = c.r;
        h_prev = c.g;
        let h_l = textureLoad(prev_state, clamp(coord + vec2<i32>(-1, 0), vec2<i32>(0), max_coord), 0).r;
        let h_r = textureLoad(prev_state, clamp(coord + vec2<i32>(1, 0), vec2<i32>(0), max_coord), 0).r;
        let h_u = textureLoad(prev_state, clamp(coord + vec2<i32>(0, -1), vec2<i32>(0), max_coord), 0).r;
        let h_d = textureLoad(prev_state, clamp(coord + vec2<i32>(0, 1), vec2<i32>(0), max_coord), 0).r;

        if u.control.z > 0.5 {
            let lap = h_l + h_r + h_u + h_d - 4.0 * h_curr;
            let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
            let sponge = mix(0.86, 1.0, smoothstep(0.0, 0.035, edge));
            h_next = (2.0 * h_curr - h_prev + u.params.y * lap) * u.params.x * sponge;
        } else {
            h_next = h_curr;
        }

        let aspect = max(u.params.w, 0.05);
        slope = vec2<f32>(
            -(h_r - h_l) * (u.params.z / aspect),
            -(h_d - h_u) * u.params.z,
        );
    }

    let count = min(u32(u.control.x + 0.5), 8u);
    let aspect = max(u.params.w, 0.05);
    for (var i = 0u; i < count; i += 1u) {
        let imp = u.impulses[i];
        let d_uv = uv - imp.xy;
        let d_world = vec2<f32>(d_uv.x * aspect, d_uv.y);
        let sigma = max(imp.z, 0.004);
        let dist2 = dot(d_world, d_world);
        if dist2 < sigma * sigma * 16.0 {
            let g = imp.w * exp(-dist2 / (2.0 * sigma * sigma));
            h_next += g;
            let dg = -g / (sigma * sigma);
            slope += vec2<f32>(-dg * d_world.x, -dg * d_world.y) * (u.params.z * u.control.w * 2.0);
        }
    }

    h_next = clamp(h_next, -1.5, 1.5);
    slope = clamp(slope, vec2<f32>(-0.48), vec2<f32>(0.48));
    return vec4<f32>(h_next, h_curr, slope.x, slope.y);
}
"#;

/// Uniform payload for one shallow-water simulation substep (`160` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct RippleSimUniforms {
    /// `(damping, wave_c2, slope_scale, aspect)`.
    pub(crate) params: [f32; 4],
    /// `(impulse_count, reset, propagate, inv_size)`.
    pub(crate) control: [f32; 4],
    /// Packed Gaussian impulses `(u, v, radius_v, strength)`.
    pub(crate) impulses: [[f32; 4]; MAX_IMPULSES_PER_STEP],
}

/// Shared fullscreen render pipeline for stepping 2D shallow-water ripple simulations.
#[derive(Debug)]
pub(crate) struct WaterRippleSimPass {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}

impl WaterRippleSimPass {
    /// Compiles the `256 × 256` `Rgba16Float` shallow-water wave simulation pipeline.
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-water-ripple-sim-shader"),
            source: wgpu::ShaderSource::Wgsl(RIPPLE_SIM_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-water-ripple-sim-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-water-ripple-sim-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-water-ripple-sim-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: RIPPLE_SIM_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        Self { bgl, pipeline }
    }

    /// Allocates a ping-pong `256 × 256` `Rgba16Float` simulation state for one water surface of
    /// the scene with the id `scene` ([`relic_core::Scene::id`]).
    pub(crate) fn create_sim(
        &self,
        device: &wgpu::Device,
        scene: u64,
        frame: u64,
    ) -> WaterRippleSim {
        let make_tex = |label| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: RIPPLE_SIM_SIZE,
                    height: RIPPLE_SIM_SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: RIPPLE_SIM_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let tex_a = make_tex("relic-water-ripple-sim-a");
        let tex_b = make_tex("relic-water-ripple-sim-b");
        let view_a = tex_a.create_view(&Default::default());
        let view_b = tex_b.create_view(&Default::default());
        let uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-water-ripple-sim-uniforms"),
            contents: bytemuck::bytes_of(&RippleSimUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let make_bg = |label, view: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                ],
            })
        };
        let bg_a = make_bg("relic-water-ripple-sim-bg-a", &view_a);
        let bg_b = make_bg("relic-water-ripple-sim-bg-b", &view_b);
        WaterRippleSim {
            textures: [tex_a, tex_b],
            views: [view_a, view_b],
            uniforms,
            bind_groups: [bg_a, bg_b],
            current: 0,
            scene,
            last_impulse_seq: 0,
            last_scene_time: None,
            last_used: frame,
        }
    }
}

/// Per-surface ping-pong GPU state for the 2D shallow-water ripple simulation.
#[derive(Debug)]
pub(crate) struct WaterRippleSim {
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "textures are owned alive for their views and read back in tests"
        )
    )]
    textures: [wgpu::Texture; 2],
    views: [wgpu::TextureView; 2],
    uniforms: wgpu::Buffer,
    bind_groups: [wgpu::BindGroup; 2],
    current: usize,
    /// The scene whose waves these are. Surfaces are told apart by node, which scenes share.
    scene: u64,
    last_impulse_seq: u64,
    last_scene_time: Option<f32>,
    pub(crate) last_used: u64,
}

impl WaterRippleSim {
    /// Texture view holding the most recent `(h_curr, h_prev, slope_x, slope_z)` heightfield.
    pub(crate) fn current_view(&self) -> &wgpu::TextureView {
        &self.views[self.current]
    }

    /// Texture holding the most recent heightfield (for GPU readback tests).
    #[cfg(test)]
    pub(crate) fn current_texture(&self) -> &wgpu::Texture {
        &self.textures[self.current]
    }

    /// Advances this surface's shallow-water wave simulation to `scene_time`, injecting any new
    /// [`WaterRippleImpulse`]s from `pending_impulses`. Starts over from still water when `scene`
    /// is not the one stepped last.
    #[expect(
        clippy::too_many_arguments,
        reason = "GPU pass encoding requires device, staging belt, encoder, pass, entry, world, and scene queue"
    )]
    pub(crate) fn advance(
        &mut self,
        belt: &mut StagingBelt,
        encoder: &mut wgpu::CommandEncoder,
        pass: &WaterRippleSimPass,
        entry: &WaterEntry,
        world: Mat4,
        scene: u64,
        scene_time: f32,
        latest_seq: u64,
        pending_impulses: &[(u64, f32, WaterRippleImpulse)],
        frame: u64,
    ) {
        self.last_used = frame;
        let mut reset_prior = false;
        if self.scene != scene || self.last_impulse_seq > latest_seq {
            self.scene = scene;
            self.last_impulse_seq = 0;
            self.last_scene_time = None;
            reset_prior = true;
        }
        if self
            .last_scene_time
            .is_some_and(|prev| scene_time + 1e-4 < prev)
        {
            self.last_scene_time = None;
            reset_prior = true;
        }

        // Filter impulses strictly after `last_impulse_seq` and project onto this surface's UV.
        let scale_x = world.transform_vector3(Vec3::X).length().max(1e-4);
        let scale_z = world.transform_vector3(Vec3::Z).length().max(1e-4);
        let world_w = (entry.size.x * scale_x).max(1e-3);
        let world_d = (entry.size.y * scale_z).max(1e-3);
        let aspect = (world_w / world_d).clamp(0.05, 20.0);
        let inv_world = world.inverse();
        let plane_y = world.w_axis.y;

        let mut local_impulses: Vec<(f32, [f32; 4])> = Vec::new();
        for &(seq, t, imp) in pending_impulses {
            if seq <= self.last_impulse_seq {
                continue;
            }
            self.last_impulse_seq = self.last_impulse_seq.max(seq);
            let local =
                inv_world.transform_point3(Vec3::new(imp.world_xz[0], plane_y, imp.world_xz[1]));
            let u = local.x / entry.size.x.max(1e-3) + 0.5;
            let v = local.z / entry.size.y.max(1e-3) + 0.5;
            if (-0.25..=1.25).contains(&u) && (-0.25..=1.25).contains(&v) {
                let radius_v = (imp.radius / world_d).clamp(0.004, 0.5);
                local_impulses.push((t, [u, v, radius_v, imp.strength]));
            }
        }

        let damping = entry.surface.ripple_damping.clamp(0.80, 0.999);
        let (start_t, substeps, propagate_on_single) = match self.last_scene_time {
            None => {
                if local_impulses.is_empty() {
                    self.last_scene_time = Some(scene_time);
                    if reset_prior {
                        let u = RippleSimUniforms {
                            params: [damping, WAVE_C2, SLOPE_SCALE, aspect],
                            control: [0.0, 1.0, 0.0, 1.0 / RIPPLE_SIM_SIZE as f32],
                            impulses: [[0.0; 4]; MAX_IMPULSES_PER_STEP],
                        };
                        self.encode_step(belt, encoder, pass, &u);
                    }
                    return;
                }
                let earliest = local_impulses
                    .iter()
                    .map(|(t, _)| *t)
                    .fold(scene_time, f32::min);
                let span = (scene_time - earliest).max(0.0);
                let steps = ((span / FIXED_STEP_DT).round() as usize).min(MAX_COLD_START_SUBSTEPS);
                if steps == 0 {
                    (scene_time, 1, false)
                } else {
                    (earliest, steps, true)
                }
            }
            Some(prev_t) => {
                let dt = (scene_time - prev_t).max(0.0);
                if dt > 1e-5 {
                    let steps =
                        ((dt / FIXED_STEP_DT).round() as usize).clamp(1, MAX_STEADY_SUBSTEPS);
                    (prev_t, steps, true)
                } else if !local_impulses.is_empty() {
                    (scene_time, 1, false)
                } else {
                    return;
                }
            }
        };

        self.last_scene_time = Some(scene_time);
        let step_dt = if substeps > 0 {
            (scene_time - start_t).max(0.0) / substeps as f32
        } else {
            0.0
        };
        let mut cursor = 0_usize;
        for step_idx in 0..substeps {
            let is_last = step_idx + 1 == substeps;
            let step_t = if is_last {
                scene_time
            } else {
                start_t + step_dt * (step_idx + 1) as f32
            };
            let mut packed = [[0.0_f32; 4]; MAX_IMPULSES_PER_STEP];
            let mut count = 0_usize;
            while cursor < local_impulses.len()
                && (is_last || local_impulses[cursor].0 <= step_t + 1e-4)
            {
                if count < MAX_IMPULSES_PER_STEP {
                    packed[count] = local_impulses[cursor].1;
                    count += 1;
                }
                cursor += 1;
            }
            let propagate = if substeps == 1 && !propagate_on_single {
                0.0
            } else {
                1.0
            };
            let uniforms = RippleSimUniforms {
                params: [damping, WAVE_C2, SLOPE_SCALE, aspect],
                control: [
                    count as f32,
                    if reset_prior && step_idx == 0 {
                        1.0
                    } else {
                        0.0
                    },
                    propagate,
                    1.0 / RIPPLE_SIM_SIZE as f32,
                ],
                impulses: packed,
            };
            self.encode_step(belt, encoder, pass, &uniforms);
        }
    }

    fn encode_step(
        &mut self,
        belt: &mut StagingBelt,
        encoder: &mut wgpu::CommandEncoder,
        pass: &WaterRippleSimPass,
        uniforms: &RippleSimUniforms,
    ) {
        let bytes = bytemuck::bytes_of(uniforms);
        if let Some(size) = wgpu::BufferSize::new(bytes.len() as u64)
            && let Some(mut view) = belt.try_write_buffer(encoder, &self.uniforms, 0, size)
        {
            view.copy_from_slice(bytes);
        }
        let src = self.current;
        let dst = 1 - src;
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("relic-water-ripple-sim"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.views[dst],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&pass.pipeline);
            rpass.set_bind_group(0, &self.bind_groups[src], &[]);
            rpass.draw(0..3, 0..1);
        }
        self.current = dst;
    }
}

/// Injects the opt-in `water-ripples` binding, UV interpolant, and heightfield slope sampling into
/// `base_wgsl` (either [`super::wgsl::WATER_WGSL`] or [`super::wgsl_caustics::WATER_WGSL`]).
pub(crate) fn inject_ripples_wgsl(base_wgsl: &str) -> String {
    let binding_anchor = "@group(0) @binding(7) var environment: texture_cube<f32>;";
    let binding_replacement = "@group(0) @binding(7) var environment: texture_cube<f32>;\n\
        @group(0) @binding(8) var sim_ripples: texture_2d<f32>;";

    let vert_out_anchor = "@location(1) plane_pos: vec2<f32>,";
    let vert_out_replacement = "@location(1) plane_pos: vec2<f32>,\n    \
        @location(2) surface_uv: vec2<f32>,";

    let vs_assign_anchor = "out.plane_pos = corner * vec2<f32>(u.axis_x.w, u.axis_z.w);";
    let vs_assign_replacement = "out.plane_pos = corner * vec2<f32>(u.axis_x.w, u.axis_z.w);\n    \
        out.surface_uv = vertex.plane + vec2<f32>(0.5, 0.5);";

    let fs_slope_anchor = "let slope_full = ripple_slope(in.plane_pos);";
    let fs_slope_replacement = "var slope_full = ripple_slope(in.plane_pos);\n    \
        var sim_height = 0.0;\n    \
        if has_flag(8u) {\n        \
            let sim = textureSampleLevel(sim_ripples, clamp_sampler, in.surface_uv, 0.0);\n        \
            sim_height = sim.r;\n        \
            slope_full += sim.ba;\n    \
        }";

    let mut out = base_wgsl
        .replacen(binding_anchor, binding_replacement, 1)
        .replacen(vert_out_anchor, vert_out_replacement, 1)
        .replacen(vs_assign_anchor, vs_assign_replacement, 1)
        .replacen(fs_slope_anchor, fs_slope_replacement, 1);

    // When `water-caustics` is also active, let positive shallow-water wave crests focus sunlight
    // slightly brighter onto the pool floor.
    let caustics_anchor = "let caustic_rgb = vec3<f32>(c_r, c_g, c_b) * u.sun_flags.rgb * caustics_strength * depth_fade * 0.55;";
    let caustics_replacement = "let ripple_focus = 1.0 + clamp(sim_height * 1.4, -0.35, 0.9);\n                \
         let caustic_rgb = vec3<f32>(c_r, c_g, c_b) * u.sun_flags.rgb * caustics_strength * depth_fade * 0.55 * ripple_focus;";
    out = out.replacen(caustics_anchor, caustics_replacement, 1);

    out
}

#[cfg(test)]
mod tests {
    use relic_core::{Scene, Water, WaterSurface};

    use super::*;

    fn half_to_f32(bits: u16) -> f32 {
        let sign = u32::from((bits >> 15) & 1) << 31;
        let exp = u32::from((bits >> 10) & 0x1f);
        let mant = u32::from(bits & 0x3ff);
        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign);
            }
            let mut m = mant;
            let mut e = -14_i32;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            let f_exp = ((e + 127) as u32) << 23;
            let f_mant = (m & 0x3ff) << 13;
            return f32::from_bits(sign | f_exp | f_mant);
        }
        if exp == 31 {
            return f32::from_bits(sign | (0xff << 23) | (mant << 13));
        }
        let f_exp = (exp + 112) << 23;
        let f_mant = mant << 13;
        f32::from_bits(sign | f_exp | f_mant)
    }

    #[test]
    fn ripple_sim_uniforms_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<RippleSimUniforms>() % 16, 0);
        assert_eq!(
            std::mem::size_of::<RippleSimUniforms>(),
            (2 + MAX_IMPULSES_PER_STEP) * 16
        );
    }

    #[test]
    fn inject_ripples_wgsl_rewrites_all_anchors() {
        let patched = inject_ripples_wgsl(super::super::WATER_WGSL);
        assert!(patched.contains("@binding(8) var sim_ripples"));
        assert!(patched.contains("@location(2) surface_uv"));
        assert!(patched.contains("out.surface_uv = vertex.plane"));
        assert!(patched.contains("if has_flag(8u)"));
    }

    #[test]
    fn gpu_shallow_water_wave_propagates_outward_from_center_impulse() {
        let Ok(gpu) = crate::GpuContext::headless() else {
            return;
        };
        let device = &gpu.device;
        let queue = &gpu.queue;
        let pass = WaterRippleSimPass::new(device);
        let mut sim = pass.create_sim(device, 1, 0);
        let mut belt = StagingBelt::new(device.clone(), 64 * 1024);

        let mut scene = Scene::new();
        scene.add_water(
            Water::new(8.0, 8.0).with_surface(WaterSurface::lake().with_ripples_sim(true)),
        );
        let entry = scene.waters()[0].clone();
        let impulse = WaterRippleImpulse::new([0.0, 0.0], 0.35, 1.0);

        // Step 1: inject impulse at t = 0.0, then step 24 frames (0.4 s) so a ring propagates outward.
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ripple-sim-test"),
        });
        sim.advance(
            &mut belt,
            &mut encoder,
            &pass,
            &entry,
            Mat4::IDENTITY,
            1,
            0.0,
            1,
            &[(1, 0.0, impulse)],
            1,
        );
        for step in 1..=24 {
            sim.advance(
                &mut belt,
                &mut encoder,
                &pass,
                &entry,
                Mat4::IDENTITY,
                1,
                step as f32 / 60.0,
                1,
                &[],
                step + 1,
            );
        }

        // Read back the 256×256 Rgba16Float heightfield.
        let bytes_per_row = RIPPLE_SIM_SIZE * 8; // 256 * 8 = 2048 (multiple of 256)
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ripple-sim-readback"),
            size: u64::from(bytes_per_row * RIPPLE_SIM_SIZE),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: sim.current_texture(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(RIPPLE_SIM_SIZE),
                },
            },
            wgpu::Extent3d {
                width: RIPPLE_SIM_SIZE,
                height: RIPPLE_SIM_SIZE,
                depth_or_array_layers: 1,
            },
        );
        belt.finish();
        queue.submit([encoder.finish()]);
        belt.recall();

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            drop(tx.send(res));
        });
        let Ok(_) = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        }) else {
            return;
        };
        assert!(rx.recv().is_ok_and(|r| r.is_ok()));

        let Ok(data) = slice.get_mapped_range() else {
            return;
        };
        let sample = |x: u32, y: u32| -> [f32; 4] {
            let off = ((y * RIPPLE_SIM_SIZE + x) * 8) as usize;
            let read_h = |i: usize| {
                half_to_f32(u16::from_le_bytes([
                    data[off + i * 2],
                    data[off + i * 2 + 1],
                ]))
            };
            [read_h(0), read_h(1), read_h(2), read_h(3)]
        };

        // Ring at radius ~12..24 texels from center (128, 128) must carry non-zero height & slope,
        // while far corner (10, 10) remains calm.
        let mut ring_max_h = 0.0_f32;
        let mut ring_max_slope = 0.0_f32;
        for r in 8..=28 {
            let s = sample(128 + r, 128);
            ring_max_h = ring_max_h.max(s[0].abs());
            ring_max_slope = ring_max_slope.max((s[2] * s[2] + s[3] * s[3]).sqrt());
        }
        let corner = sample(10, 10);
        assert!(
            ring_max_h > 0.02,
            "expected outward-propagating wave ring height > 0.02, got {ring_max_h}"
        );
        assert!(
            ring_max_slope > 0.01,
            "expected outward-propagating wave ring slope > 0.01, got {ring_max_slope}"
        );
        assert!(
            corner[0].abs() < 1e-3,
            "far corner should remain calm before wavefront arrives, got {:?}",
            corner
        );
    }
}
