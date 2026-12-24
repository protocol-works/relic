//! GPU tests for a project's own passes in the HDR chain ([`RenderPassHook`]), in an
//! [`EffectComposer`] and in an [`EmbeddedViewport`].
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

mod film_support;
mod taa_support;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use film_support::{Film, FilmPatch, Filmed, film_hook};
use relic_core::glam::Vec3;
use relic_core::{Camera, Geometry, Mesh, OrthographicCamera, Scene, StandardMaterial};
use relic_render::{
    EffectComposer, EmbeddedViewport, GpuContext, GpuContextOptions, OffscreenTarget,
    PostProcessConfig, RenderPassFrame, RenderPassHook, RenderPassId, RenderPassSetup,
    RenderPassStage, SsaoConfig, TaaConfig, TargetFormats, WarmBudget, supports_hdr_compact, wgpu,
};
use taa_support::{Frame, H, Rig, W, bare, gpu};

/// What every sample pass has in common. A sample adds `fn apply`. Its uniforms look like those of
/// a colour hook, so that the same code runs in either.
const COMMON: &str = "
struct ColorHookData {
    eye: vec4<f32>,
    inv_viewport: vec4<f32>,
    inv_view_proj: array<mat4x4<f32>, 2>,
    values: array<vec4<f32>, 32>,
}
@group(0) @binding(0) var color: texture_2d<f32>;
@group(0) @binding(1) var depth: DEPTH;
@group(0) @binding(2) var linear_clamp: sampler;
@group(1) @binding(0) var<uniform> color_hook_data: ColorHookData;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i / 2u) * 4.0 - 1.0, f32(i % 2u) * 4.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = at.xy / vec2<f32>(textureDimensions(color));
    return vec4<f32>(apply(textureLoad(color, vec2<i32>(at.xy), 0).rgb, at.xy, uv), 1.0);
}
fn world(px: vec2<f32>, uv: vec2<f32>) -> vec3<f32> {
    let ndc = vec3<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, textureLoad(depth, vec2<i32>(px), 0));
    let h = color_hook_data.inv_view_proj[0] * vec4<f32>(ndc, 1.0);
    return h.xyz / h.w;
}
";

/// `rgb * values[0].x + values[0].y`.
const SCALE_AND_ADD: &str = "
fn apply(rgb: vec3<f32>, px: vec2<f32>, uv: vec2<f32>) -> vec3<f32> {
    return rgb * color_hook_data.values[0].x + color_hook_data.values[0].y;
}";
const SQUARE: &str = "
fn apply(rgb: vec3<f32>, px: vec2<f32>, uv: vec2<f32>) -> vec3<f32> { return rgb * rgb; }";
const FLIP: &str = "
fn apply(rgb: vec3<f32>, px: vec2<f32>, uv: vec2<f32>) -> vec3<f32> {
    return textureSampleLevel(color, linear_clamp, vec2<f32>(uv.x, 1.0 - uv.y), 0.0).rgb;
}";
/// The colour hook of `film_support`, which finds its data where the engine would put them.
const FILM: &str = concat!(
    "fn apply(rgb: vec3<f32>, px: vec2<f32>, uv: vec2<f32>) -> vec3<f32> {
        return color_hook(rgb, color_hook_at(world(px, uv)));
    }",
    include_str!("film_support/film.wgsl")
);

/// What a pass was handed in one frame.
#[derive(Clone, Debug, PartialEq)]
struct Seen {
    size: (u32, u32),
    depth_size: (u32, u32),
    input: wgpu::BindGroup,
    output: wgpu::TextureView,
}

struct Pipeline {
    pipeline: wgpu::RenderPipeline,
    uniforms: wgpu::Buffer,
    group: wgpu::BindGroup,
}

/// A pass with one pipeline, one uniform buffer and three vertices.
struct Sample {
    apply: &'static str,
    values: Vec<[f32; 4]>,
    active: Arc<AtomicBool>,
    reads_depth: bool,
    gpu: Option<Pipeline>,
    /// Formats and depth samples it was built for.
    builds: Vec<(wgpu::TextureFormat, u32)>,
    seen: Vec<Seen>,
}

impl Sample {
    fn new(apply: &'static str, first: [f32; 4]) -> Self {
        Self {
            apply,
            values: vec![first],
            active: Arc::new(AtomicBool::new(true)),
            reads_depth: true,
            gpu: None,
            builds: Vec::new(),
            seen: Vec::new(),
        }
    }

    fn gain(gain: f32) -> Self {
        Self::new(SCALE_AND_ADD, [gain, 0.0, 0.0, 0.0])
    }

    fn inactive(self) -> Self {
        self.active.store(false, Ordering::Relaxed);
        self
    }
}

impl RenderPassHook for Sample {
    fn label(&self) -> &'static str {
        "sample"
    }

    fn build(&mut self, device: &wgpu::Device, setup: &RenderPassSetup<'_>) {
        let depth = match setup.depth_samples {
            1 => "texture_depth_2d",
            _ => "texture_depth_multisampled_2d",
        };
        let source = COMMON.replace("DEPTH", depth) + self.apply;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sample"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let own = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sample"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sample"),
            bind_group_layouts: &[Some(setup.input_layout), Some(&own)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sample"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(setup.color_format.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sample"),
            size: 672,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sample"),
            layout: &own,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.as_entire_binding(),
            }],
        });
        self.gpu = Some(Pipeline {
            pipeline,
            uniforms,
            group,
        });
        self.builds.push((setup.color_format, setup.depth_samples));
    }

    fn encode(&mut self, frame: &mut RenderPassFrame<'_>) {
        self.seen.push(Seen {
            size: frame.size(),
            depth_size: frame.depth_size(),
            input: frame.input().clone(),
            output: frame.output().clone(),
        });
        let Some(gpu) = &self.gpu else {
            panic!("encode before build");
        };
        let camera = frame.camera();
        let mut data = camera.eye.extend(1.0).to_array().to_vec();
        data.extend([0.0; 4]);
        for _ in 0..2 {
            data.extend(camera.view_proj().inverse().to_cols_array());
        }
        data.extend(self.values.as_flattened());
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        frame.write_buffer(&gpu.uniforms, 0, &bytes);
        let mut pass = frame.begin();
        pass.set_pipeline(&gpu.pipeline);
        pass.set_bind_group(1, &gpu.group, &[]);
        pass.draw(0..3, 0..1);
    }

    fn active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    fn reads_depth(&self) -> bool {
        self.reads_depth
    }
}

/// A device that can draw into the compact HDR format, if the GPU can.
fn compact_gpu() -> Option<GpuContext> {
    let compact = GpuContext::headless_with(GpuContextOptions::new().with_hdr_compact(true)).ok();
    let gpu = compact.or_else(gpu)?;
    if !supports_hdr_compact(&gpu.device) {
        eprintln!("no compact format on this GPU");
    }
    Some(gpu)
}

const STAGES: [RenderPassStage; 2] = [RenderPassStage::BeforeTaa, RenderPassStage::BeforeBloom];

/// The background, which no light changes, in linear radiance.
const GREY: f32 = 0.2;

fn grey_scene() -> Scene {
    let mut scene = Scene::new();
    scene.background = [GREY; 3];
    scene
}

/// Looks straight down at the `x, z` rectangle from `(-1.5, -1)` to `(1.5, 1)`.
fn camera() -> Camera {
    OrthographicCamera::new(1.0, W as f32 / H as f32, 0.1, 25.0).look_at_with_up(
        Vec3::new(0.0, 6.0, 0.0),
        Vec3::ZERO,
        Vec3::NEG_Z,
    )
}

fn middle(frame: &Frame) -> f32 {
    let height = frame.rgb.len() as u32 / frame.width;
    frame.luma(frame.width / 2, height / 2)
}

fn assert_near(got: f32, want: f32, what: &str) {
    assert!((got - want).abs() < 0.012, "{what}: {got} for {want}");
}

fn sample(composer: &EffectComposer, id: RenderPassId) -> &Sample {
    composer.render_pass(id).expect("the pass")
}

#[test]
fn a_composer_without_passes_is_as_it_was() {
    let Some(gpu) = gpu() else { return };
    let (scene, camera) = (taa_support::wires(), taa_support::camera());
    let plain = PostProcessConfig::new();
    for config in [bare(), plain, plain.with_taa(TaaConfig::new())] {
        for samples in [1, 4] {
            let mut never = Rig::new(&gpu, W, H, samples);
            let want = never.render(&scene, &camera, config);
            let depth = never.composer.needs_scene_depth();
            let bytes = never.composer.estimated_post_attachment_bytes();

            let mut rig = Rig::new(&gpu, W, H, samples);
            let pass = Sample::gain(0.5).inactive();
            let stage = RenderPassStage::BeforeTaa;
            let id = rig.composer.add_render_pass(stage, pass);
            let running = sample(&rig.composer, id).active.clone();
            let check = |rig: &mut Rig<'_>, what: &str| {
                // The first frame of TAA is the one to compare with.
                rig.composer.reset_taa_history();
                let got = rig.render(&scene, &camera, config);
                assert!(got.rgb == want.rgb, "{what}: another image");
                assert_eq!(rig.composer.needs_scene_depth(), depth, "{what}");
                let got = rig.composer.estimated_post_attachment_bytes();
                assert_eq!(got, bytes, "{what}");
            };
            check(&mut rig, "never ran");

            running.store(true, Ordering::Relaxed);
            let changed = rig.render(&scene, &camera, config);
            assert!(changed.rgb != want.rgb, "the pass runs");
            assert!(rig.composer.needs_scene_depth());
            assert!(rig.composer.estimated_post_attachment_bytes() > bytes);
            running.store(false, Ordering::Relaxed);
            check(&mut rig, "switched off");

            running.store(true, Ordering::Relaxed);
            rig.render(&scene, &camera, config);
            assert!(rig.composer.remove_render_pass(id).is_some());
            assert!(rig.composer.remove_render_pass(id).is_none());
            assert!(rig.composer.render_pass::<Sample>(id).is_none());
            check(&mut rig, "removed");
        }
    }
}

#[test]
fn passes_run_in_order_and_can_be_toggled_removed_and_resized() {
    let Some(gpu) = gpu() else { return };
    let (scene, camera) = (grey_scene(), camera());
    for stage in STAGES {
        let mut rig = Rig::new(&gpu, W, H, 1);
        let grey = |rig: &mut Rig<'_>| middle(&rig.render(&scene, &camera, bare()));
        // Any other order gives another grey.
        let double = rig.composer.add_render_pass(stage, Sample::gain(2.0));
        let add = Sample::new(SCALE_AND_ADD, [1.0, 0.2, 0.0, 0.0]);
        let add = rig.composer.add_render_pass(stage, add);
        let square = rig
            .composer
            .add_render_pass(stage, Sample::new(SQUARE, [0.0; 4]));
        assert_near(grey(&mut rig), 0.36, "(2 x + 0.2)²");

        let toggle = sample(&rig.composer, add).active.clone();
        toggle.store(false, Ordering::Relaxed);
        assert_near(grey(&mut rig), 0.16, "(2 x)²");
        toggle.store(true, Ordering::Relaxed);
        assert_near(grey(&mut rig), 0.36, "all three again");

        for (width, height) in [(W / 2, H / 2), (W + 32, H)] {
            let formats = TargetFormats {
                samples: 1,
                ..TargetFormats::default()
            };
            rig.output = OffscreenTarget::new(&gpu.device, width, height, formats);
            let frame = rig.render(&scene, &camera, bare());
            assert_near(middle(&frame), 0.36, "after a resize");
            for id in [double, add, square] {
                let seen = sample(&rig.composer, id).seen.last().expect("it ran");
                assert_eq!(
                    (seen.size, seen.depth_size),
                    ((width, height), (width, height))
                );
            }
        }

        let removed = rig.composer.remove_render_pass(double).expect("the first");
        let removed: Box<dyn std::any::Any> = removed;
        assert!(removed.downcast::<Sample>().is_ok(), "the same pass");
        assert_near(grey(&mut rig), 0.16, "(x + 0.2)²");
        rig.composer.remove_render_pass(square);
        assert_near(grey(&mut rig), 0.4, "x + 0.2");
        rig.composer.remove_render_pass(add);
        assert_near(grey(&mut rig), 0.2, "x");
    }
}

/// A pass before TAA and one after it, with the inputs that each declares.
#[test]
fn a_pass_fits_the_samples_the_format_and_the_upscaling_of_the_scene() {
    let Some(gpu) = compact_gpu() else { return };
    let (scene, camera) = (taa_support::wires(), taa_support::camera());
    let (full, half) = ((W, H), (W / 2, H / 2));
    let upscaling = bare().with_taa(TaaConfig::new().with_upscaling(true));
    for samples in [1, 4] {
        for (config, scale, early, late) in [
            (bare(), 1.0, full, full),
            (bare().with_hdr_compact(true), 1.0, full, full),
            (bare().with_taa(TaaConfig::new()), 1.0, full, full),
            (upscaling, 0.5, half, full),
        ] {
            let what = format!("{samples}x at {scale}, compact {}", config.hdr_compact);
            let run = |passes: bool| {
                let mut rig = Rig::new(&gpu, W, H, samples);
                rig.composer = EffectComposer::with_config(&gpu.device, W, H, samples, config);
                rig.composer.set_render_scale(scale);
                // Upside down and back again. Between the two TAA would take the jitter for its
                // opposite, which shows when it upscales: there, darker and brighter again.
                let samples = if scale < 1.0 {
                    [Sample::gain(0.5), Sample::gain(2.0)]
                } else {
                    [0, 1].map(|_| Sample::new(FLIP, [0.0; 4]))
                };
                let add = |(stage, pass)| rig.composer.add_render_pass(stage, pass);
                let ids: Vec<_> = STAGES.into_iter().zip(samples).map(add).collect();
                if !passes {
                    for id in &ids {
                        rig.composer.remove_render_pass(*id);
                    }
                }
                let (frame, _) = rig.converge(&scene, &camera, config);
                (rig, ids, frame)
            };
            let (_, _, plain) = run(false);
            let (rig, ids, twice) = run(true);
            let [before, after] = [ids[0], ids[1]].map(|id| sample(&rig.composer, id));
            let format = rig.composer.hdr_format();
            let compact = config.hdr_compact && supports_hdr_compact(&gpu.device);
            let is_compact = format == wgpu::TextureFormat::Rg11b10Ufloat;
            assert_eq!(is_compact, compact, "{what}");
            for (pass, size) in [(before, early), (after, late)] {
                assert_eq!(pass.builds, [(format, samples)], "{what}");
                for seen in &pass.seen {
                    assert_eq!((seen.size, seen.depth_size), (size, early), "{what}");
                }
            }
            let error = twice.error(&plain);
            assert!(error < 0.004, "{what}: {error}");
        }
    }
}

/// With a pass, ambient occlusion moves from the composite into the HDR picture. Neither that
/// nor the pass allocates anything per frame.
#[test]
fn occlusion_and_a_pass_reallocate_nothing() {
    let Some(gpu) = gpu() else { return };
    let mut scene = Scene::new();
    for (size, at) in [
        (Vec3::new(4.0, 0.2, 3.0), Vec3::new(0.0, -0.1, 0.0)),
        (Vec3::new(0.5, 0.6, 0.5), Vec3::new(0.0, 0.3, 0.0)),
    ] {
        let pale = StandardMaterial::new([0.6; 3], 0.0, 0.9);
        scene.add_mesh(Mesh::new(Geometry::Box(size), pale).with_position(at));
    }
    let camera = camera();
    let config = bare().with_ssao(SsaoConfig::default().with_multi_bounce(false));
    for samples in [1, 4] {
        let mut rig = Rig::new(&gpu, W, H, samples);
        let bright = rig.render(&scene, &camera, bare());
        let want = rig.render(&scene, &camera, config);
        assert!(want.max_error(&bright) > 0.05, "something is occluded");

        // Light that a pass adds is not occluded.
        let ids = STAGES.map(|stage| {
            let pass = Sample::new(SCALE_AND_ADD, [1.0, 0.1, 0.0, 0.0]);
            rig.composer.add_render_pass(stage, pass)
        });
        let mut got = rig.render(&scene, &camera, config);
        for (got, want) in got.rgb.iter_mut().zip(&want.rgb) {
            // Where the sum is not cut off at white.
            *got = if want.iter().all(|c| *c < 0.75) {
                got.map(|c| c - 0.2)
            } else {
                *want
            };
        }
        let error = got.max_error(&want);
        assert!(error < 0.02, "occluded once, before the passes: {error}");
        let shown = want.rgb.iter().filter(|c| c[1] < 0.75).count();
        assert!(shown > want.rgb.len() / 2, "{shown} pixels to compare");
        let bytes = rig.composer.estimated_post_attachment_bytes();
        for _ in 0..4 {
            rig.render(&scene, &camera, config);
        }
        assert_eq!(rig.composer.estimated_post_attachment_bytes(), bytes);
        for id in ids {
            let pass = sample(&rig.composer, id);
            assert_eq!((pass.seen.len(), pass.builds.len()), (5, 1));
            assert!(pass.seen.iter().all(|seen| *seen == pass.seen[0]));
        }
    }
}

#[test]
fn a_pass_that_reads_no_depth_does_not_keep_it() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, W, H, 4);
    let mut pass = Sample::gain(0.5);
    pass.reads_depth = false;
    let id = rig
        .composer
        .add_render_pass(RenderPassStage::BeforeBloom, pass);
    let frame = rig.render(&grey_scene(), &camera(), bare());
    assert_near(middle(&frame), 0.1, "half as bright");
    assert!(!rig.composer.needs_scene_depth());
    let pass = rig.composer.render_pass_mut::<Sample>(id);
    pass.expect("the pass").reads_depth = true;
    assert!(rig.composer.needs_scene_depth());
}

/// Once TAA has settled, it shows a new value of a pass before it at once, and as well as if it
/// had always been so.
#[test]
fn a_change_before_taa_shows_after_it_has_settled() {
    let Some(gpu) = gpu() else { return };
    let (scene, camera) = (taa_support::wires(), taa_support::camera());
    let config = taa_support::taa();
    let settled = |gain: f32| {
        let mut rig = Rig::new(&gpu, W, H, 1);
        let pass = Sample::gain(gain);
        let id = rig
            .composer
            .add_render_pass(RenderPassStage::BeforeTaa, pass);
        let (frame, _) = rig.converge(&scene, &camera, config);
        // At rest.
        assert_eq!(rig.render(&scene, &camera, config).max_error(&frame), 0.0);
        assert!(!rig.composer.taa_settling());
        (rig, id, frame)
    };
    let (_, _, dark) = settled(0.4);
    let (_, _, black) = settled(0.0);

    let (mut rig, id, bright) = settled(1.0);
    assert!(bright.error(&dark) > 0.01);
    let pass = rig.composer.render_pass_mut::<Sample>(id);
    pass.expect("the pass").values[0][0] = 0.4;
    rig.render(&scene, &camera, config);
    assert!(rig.composer.taa_settling(), "it starts to settle again");
    let (after, _) = rig.converge(&scene, &camera, config);
    let error = after.max_error(&dark);
    assert!(error < 0.02, "after a change: {error}");

    // So it does for a pass that switches itself off.
    let running = sample(&rig.composer, id).active.clone();
    running.store(false, Ordering::Relaxed);
    let (after, _) = rig.converge(&scene, &camera, config);
    let error = after.max_error(&bright);
    assert!(error < 0.02, "after a pause: {error}");

    // And for one that is removed or added.
    running.store(true, Ordering::Relaxed);
    rig.converge(&scene, &camera, config);
    rig.composer.remove_render_pass(id);
    let (after, _) = rig.converge(&scene, &camera, config);
    let error = after.max_error(&bright);
    assert!(error < 0.02, "after it was removed: {error}");
    let pass = Sample::gain(0.0);
    rig.composer
        .add_render_pass(RenderPassStage::BeforeTaa, pass);
    let (after, _) = rig.converge(&scene, &camera, config);
    let error = after.max_error(&black);
    assert!(error < 0.02, "after one was added: {error}");
}

/// After TAA a change shows in the next frame, without a restart.
#[test]
fn a_change_after_taa_shows_at_once() {
    let Some(gpu) = gpu() else { return };
    let (scene, camera) = (grey_scene(), camera());
    let config = taa_support::taa();
    let mut rig = Rig::new(&gpu, W, H, 1);
    let pass = Sample::gain(1.0);
    let id = rig
        .composer
        .add_render_pass(RenderPassStage::BeforeBloom, pass);
    let (frame, _) = rig.converge(&scene, &camera, config);
    assert_near(middle(&frame), GREY, "unchanged");
    let pass = rig.composer.render_pass_mut::<Sample>(id);
    pass.expect("the pass").values[0][0] = 3.0;
    let frame = rig.render(&scene, &camera, config);
    assert_near(middle(&frame), 0.6, "three times as bright");
    assert!(!rig.composer.taa_settling());
}

/// Two pictures in one command buffer, as the eyes of a headset: each has the values that the
/// pass wrote for it, though the pass has one buffer.
#[test]
fn what_a_pass_writes_arrives_in_the_order_of_the_frame() {
    let Some(gpu) = gpu() else { return };
    let (device, queue) = (&gpu.device, &gpu.queue);
    let (scene, camera) = (grey_scene(), camera());
    let mut rig = Rig::new(&gpu, W, H, 1);
    let pass = Sample::gain(1.0);
    let id = rig
        .composer
        .add_render_pass(RenderPassStage::BeforeBloom, pass);
    let formats = rig.output.formats();
    let targets = [0, 1].map(|_| OffscreenTarget::new(device, W, H, formats));
    let check = |wants: [f32; 2], what: &str| {
        for (target, want) in targets.iter().zip(wants) {
            let rgba = target.read_rgba(device, queue).expect("readback");
            assert_near(middle(&Frame::from_rgba(W, &rgba)), want, what);
        }
    };
    let set = |rig: &mut Rig<'_>, gain| {
        let pass = rig.composer.render_pass_mut::<Sample>(id);
        pass.expect("the pass").values[0][0] = gain;
    };

    rig.composer.set_config(bare());
    let mut encoder = device.create_command_encoder(&Default::default());
    for (target, gain) in targets.iter().zip([0.5, 3.0]) {
        set(&mut rig, gain);
        rig.renderer.encode_with_composer(
            &mut rig.composer,
            device,
            queue,
            &mut encoder,
            &scene,
            &camera,
            target,
        );
    }
    queue.submit([encoder.finish()]);
    check([0.1, 0.6], "with the renderer's staging belt");

    // A project that calls the composer itself hands it no belt.
    let mut encoder = device.create_command_encoder(&Default::default());
    for (target, gain) in targets.iter().zip([3.0, 0.5]) {
        set(&mut rig, gain);
        rig.composer
            .encode_post(device, queue, &mut encoder, &camera, target);
    }
    queue.submit([encoder.finish()]);
    check([0.6, 0.1], "without a belt");
}

/// Grey tiles and red ones, told apart by where they stand.
#[test]
fn a_pass_finds_the_place_of_every_pixel() {
    let Some(gpu) = gpu() else { return };
    let camera = camera();
    let mut scene = Scene::new().with_background(0x000000);
    let red = StandardMaterial {
        emissive: -1.0,
        ..StandardMaterial::new([0.7, 0.03, 0.02], 0.0, 1.0)
    };
    let [outside, inside, above] = [
        Vec3::new(-0.8, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.0),
        // Beside the patch only because it is higher.
        Vec3::new(0.35, 1.5, 0.0),
    ];
    for at in [outside, inside, above] {
        let tile = Geometry::Box(Vec3::new(0.3, 0.02, 0.6));
        scene.add_mesh(Mesh::new(tile, red).with_position(at));
    }
    for samples in [1, 4] {
        let mut rig = Rig::new(&gpu, W, H, samples);
        let plain = rig.render(&scene, &camera, bare());
        let mut pass = Sample::new(FILM, [0.0; 4]);
        let film = Film::new().with_patch(FilmPatch::new(Vec3::ZERO, 0.6).with_softness(0.2));
        pass.values = film.values().as_slice().to_vec();
        rig.composer
            .add_render_pass(RenderPassStage::BeforeTaa, pass);
        let split = rig.render(&scene, &camera, bare());
        let at = |frame: &Frame, point| {
            let [x, y] = camera
                .project_to_screen(point, W as f32, H as f32)
                .expect("the point is in the picture");
            frame.rgb[(y as u32 * W + x as u32) as usize]
        };
        for place in [outside, inside, above] {
            let [r, g, _] = at(&plain, place);
            assert!(r > 0.6 && g < 0.1, "{samples}x: red without the pass");
        }
        assert_eq!(at(&split, inside), at(&plain, inside), "{samples}x");
        for place in [outside, above] {
            let [r, g, b] = at(&split, place);
            let grey = r > 0.1 && (r - g).abs() < 0.01 && (r - b).abs() < 0.01;
            assert!(grey, "{samples}x, {place}: {r} {g} {b}");
        }

        // The same code as the renderer's colour hook, which knows the place without the depth.
        let mut rig = Rig::new(&gpu, W, H, samples);
        rig.renderer.set_color_hook(film_hook());
        scene.set_film(Some(film));
        let hooked = rig.render(&scene, &camera, bare());
        scene.set_film(None);
        for place in [outside, inside, above] {
            for (a, b) in at(&hooked, place).into_iter().zip(at(&split, place)) {
                assert!((a - b).abs() < 0.005, "{samples}x, {place}: {a} and {b}");
            }
        }
    }
}

struct View<'g> {
    gpu: &'g GpuContext,
    viewport: EmbeddedViewport,
    scene: Scene,
}

impl<'g> View<'g> {
    fn new(gpu: &'g GpuContext, config: Option<PostProcessConfig>) -> Self {
        let mut viewport = EmbeddedViewport::new(&gpu.device);
        viewport.set_post_processing(config);
        Self {
            gpu,
            viewport,
            scene: grey_scene(),
        }
    }

    fn grey(&mut self) -> f32 {
        let (device, queue) = (&self.gpu.device, &self.gpu.queue);
        let mut encoder = device.create_command_encoder(&Default::default());
        self.viewport.encode_frame(
            device,
            queue,
            &mut encoder,
            &self.scene,
            &camera(),
            W,
            H,
            TargetFormats::default().color,
        );
        queue.submit([encoder.finish()]);
        let target = self.viewport.target().expect("a target");
        let rgba = target.read_rgba(device, queue).expect("readback");
        middle(&Frame::from_rgba(W, &rgba))
    }

    fn sample(&self, id: RenderPassId) -> &Sample {
        self.viewport.render_pass(id).expect("the pass")
    }
}

#[test]
fn a_viewport_keeps_its_passes_through_every_setting() {
    let Some(gpu) = compact_gpu() else { return };
    assert!(bare().is_noop(), "the settings of these tests do nothing");
    for stage in STAGES {
        // Added before there is a composer, and with one.
        let mut view = View::new(&gpu, Some(bare()));
        let display = view.viewport.active_scene_formats();
        let half = view.viewport.add_render_pass(stage, Sample::gain(0.5));
        assert_ne!(view.viewport.active_scene_formats(), display, "HDR");
        assert_near(view.grey(), 0.1, "settings that do nothing");
        let six = view.viewport.add_render_pass(stage, Sample::gain(6.0));
        assert_near(view.grey(), 0.6, "a second pass");

        view.viewport
            .set_post_processing(Some(bare().with_hdr_compact(true)));
        assert_near(view.grey(), 0.6, "compact");
        view.viewport.set_post_processing(Some(bare()));
        assert_near(view.grey(), 0.6, "not compact any more");
        let formats: Vec<_> = view.sample(half).builds.iter().map(|b| b.0).collect();
        if supports_hdr_compact(&gpu.device) {
            let (wide, compact) = (formats[0], wgpu::TextureFormat::Rg11b10Ufloat);
            assert_eq!(formats, [wide, compact, wide]);
        }

        view.viewport.set_post_processing(None);
        assert_near(view.grey(), GREY, "no post-processing");
        let pass = view.viewport.render_pass_mut::<Sample>(half);
        pass.expect("kept meanwhile").values[0][0] = 0.25;
        view.viewport.set_post_processing(Some(bare()));
        assert_near(view.grey(), 0.3, "on again");

        assert!(view.viewport.remove_render_pass(half).is_some());
        assert_near(view.grey(), 1.2_f32.min(1.0), "one left");
        assert!(view.viewport.remove_render_pass(six).is_some());
        assert!(view.viewport.remove_render_pass(six).is_none());
        assert_eq!(view.viewport.active_scene_formats(), display);
        assert_near(view.grey(), GREY, "none left");
    }
}

/// Warm-up builds the passes that are switched off too. No frame builds anything after it.
#[test]
fn nothing_is_built_once_the_warm_up_is_complete() {
    let Some(gpu) = gpu() else { return };
    for (config, max_pipelines) in [(bare(), 1), (PostProcessConfig::new(), 1), (bare(), 64)] {
        let mut view = View::new(&gpu, Some(config));
        let ids = STAGES.map(|stage| {
            let pass = Sample::gain(1.0).inactive();
            view.viewport.add_render_pass(stage, pass)
        });
        let budget = WarmBudget {
            max_pipelines,
            ..WarmBudget::unlimited()
        };
        let mut calls = 0;
        loop {
            let built = |view: &View<'_>| ids.map(|id| view.sample(id).builds.len());
            let before: usize = built(&view).iter().sum();
            let (device, queue) = (&gpu.device, &gpu.queue);
            let progress = view.viewport.warm_scene(device, queue, &view.scene, budget);
            let after: usize = built(&view).iter().sum();
            assert!(after - before <= max_pipelines, "within the budget");
            calls += 1;
            assert!(calls < 200, "it ends");
            if progress.remaining == 0 {
                break;
            }
        }
        assert!(max_pipelines > 1 || calls > 2, "{calls} calls");
        let (viewport, formats) = (&view.viewport, view.viewport.active_scene_formats());
        assert_eq!(viewport.renderer().formats(), formats, "for these formats");
        for id in ids {
            assert_eq!(view.sample(id).builds.len(), 1, "built by the warm-up");
        }
        view.grey();
        for id in ids {
            view.sample(id).active.store(true, Ordering::Relaxed);
        }
        view.grey();
        for id in ids {
            let pass = view.sample(id);
            assert_eq!((pass.builds.len(), pass.seen.len()), (1, 1));
        }
    }
}
