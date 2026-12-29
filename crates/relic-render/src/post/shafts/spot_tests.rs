//! The spot march of [`SHAFT_MARCH_WGSL`] on the GPU, against the same shader marching every sample
//! of the ray instead of only those inside `spot_interval`.

use glam::Vec3;
use relic_core::{OrthographicCamera, PerspectiveCamera};
use wgpu::util::DeviceExt;

use super::*;
use crate::GpuContext;

const INTERVAL: &str = "let span = spot_interval(h, m.ray, axis, cos_outer, range);";
const FULL_SPAN: &str = "let span = vec2<f32>(-1e9, 1e9);";

/// Half-resolution target. A row of `Rgba32Float` texels fills whole 256-byte rows.
const HALF: (u32, u32) = (48, 32);
const TARGET: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;

fn texture(
    device: &wgpu::Device,
    (width, height): (u32, u32),
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("shafts-test"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: usage | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

/// Uniforms of a haze lit by `light` alone, without a shadow map or gobo.
fn uniforms(camera: &Camera, light: GpuLight) -> ShaftUniforms {
    let proj = camera.proj_matrix();
    let (hw, hh) = (HALF.0 as f32, HALF.1 as f32);
    let (w, h) = (2.0 * hw, 2.0 * hh);
    let mut u = ShaftUniforms::zeroed();
    u.inv_view_proj = (proj * camera.view_matrix()).inverse().to_cols_array_2d();
    u.viewport = [w, h, 1.0 / w, 1.0 / h];
    u.half = [hw, hh, 1.0 / hw, 1.0 / hh];
    u.params = [0.05, 14.0, 40.0, 0.3];
    u.params2 = [1.0, 1.0, 0.0, 1.0];
    u.depth_lin = [proj.z_axis.z, proj.w_axis.z, proj.z_axis.w, proj.w_axis.w];
    u.light_gobo_slots = [-1; MAX_LIGHT_SHAFT_LIGHTS];
    u.lights[0] = light;
    u
}

/// Draws the march with `pipeline` over an empty scene and returns the beam's red channel.
fn march(
    gpu: &GpuContext,
    layout: &wgpu::BindGroupLayout,
    pipeline: &wgpu::RenderPipeline,
    uniforms: &ShaftUniforms,
) -> Vec<f32> {
    let device = &gpu.device;
    let ubo = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("shafts-test"),
        contents: bytemuck::bytes_of(uniforms),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let sampled = wgpu::TextureUsages::TEXTURE_BINDING;
    let depth_format = wgpu::TextureFormat::Depth32Float;
    let (_depth, depth) = texture(device, (2 * HALF.0, 2 * HALF.1), depth_format, sampled);
    let (_atlas, atlas) = texture(device, (1, 1), depth_format, sampled);
    let (target, target_view) = texture(device, HALF, TARGET, wgpu::TextureUsages::COPY_SRC);
    let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        compare: Some(wgpu::CompareFunction::LessEqual),
        ..Default::default()
    });
    let gobo = VolumetricGoboFallback::new(device, "shafts-test");
    let (gobo_view, gobo_sampler) = gobo.resolve(None);
    let mut stbn = StbnLut::new(device, "shafts-test-stbn");
    stbn.ensure_uploaded(&gpu.queue);
    let mut cloud = CloudShadowFallback::new(device, "shafts-test-cloud");
    cloud.ensure_uploaded(&gpu.queue);
    let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("shafts-test"),
        layout,
        entries: &[
            buffer_entry(0, &ubo),
            view_entry(1, &depth),
            view_entry(2, &atlas),
            sampler_bind(3, &shadow_sampler),
            view_entry(4, gobo_view),
            sampler_bind(5, gobo_sampler),
            view_entry(6, stbn.view()),
            view_entry(7, cloud.view()),
            sampler_bind(8, &linear_sampler),
        ],
    });
    let bytes_per_row = HALF.0 * 16;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("shafts-test"),
        size: u64::from(bytes_per_row * HALF.1),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&Default::default());
    // Nothing in front of the far plane.
    drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("shafts-test-depth"),
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &depth,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(1.0),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    }));
    fullscreen_pass(
        &mut encoder,
        "shafts-test-march",
        &target_view,
        pipeline,
        &group,
        None,
    );
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: None,
            },
        },
        target.size(),
    );
    gpu.queue.submit([encoder.finish()]);
    let (sent, mapped) = std::sync::mpsc::channel();
    readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        sent.send(r).expect("the test waits for the map");
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    mapped.recv().expect("callback").expect("map");
    let bytes = readback.slice(..).get_mapped_range().expect("range");
    let texels: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(&bytes);
    texels.iter().map(|texel| texel[0]).collect()
}

#[test]
fn bounding_a_spot_march_to_its_cone_does_not_change_the_beam() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    assert_eq!(SHAFT_MARCH_WGSL.matches(INTERVAL).count(), 1);
    let layout = ShaftStage::build_pipelines(&gpu.device, false, HDR_COLOR_FORMAT).march_bgl;
    let pipeline = |body: &str| {
        let source = format!("{SHAFT_COMMON_WGSL}\n{body}");
        let shader = fullscreen_shader(&gpu.device, "shafts-test", Some(false), &source);
        fullscreen_pipeline(
            &gpu.device,
            "shafts-test",
            &layout,
            &shader,
            "fs_march",
            TARGET,
        )
    };
    let bounded = pipeline(SHAFT_MARCH_WGSL);
    let full = pipeline(&SHAFT_MARCH_WGSL.replace(INTERVAL, FULL_SPAN));

    let light = Vec3::new(0.0, 3.0, 0.0);
    let shine = Vec3::new(0.2, -1.0, 0.1).normalize();
    let perspective = PerspectiveCamera::new(1.0, 1.5, 0.1, 100.0);
    let orthographic = OrthographicCamera::new(4.0, 1.5, 0.1, 100.0);
    let inside = light + shine * 3.0;
    let cameras = [
        (
            "across the beam",
            perspective
                .look_at(Vec3::new(1.0, 1.0, 8.0), Vec3::Y)
                .into_camera(),
        ),
        (
            "inside, looking out",
            perspective
                .look_at(inside, inside + Vec3::new(1.0, -0.3, 0.2))
                .into_camera(),
        ),
        (
            "inside, toward the light",
            perspective
                .look_at(inside, light + Vec3::X * 0.3)
                .into_camera(),
        ),
        (
            "behind the light",
            perspective
                .look_at(light - shine * 3.0 + Vec3::X, light + shine)
                .into_camera(),
        ),
        (
            "orthographic, across",
            orthographic
                .look_at(Vec3::new(1.0, 1.0, 8.0), Vec3::Y)
                .into_camera(),
        ),
        (
            "orthographic, along",
            orthographic
                .look_at(light - shine * 3.0, light + Vec3::X * 0.2)
                .into_camera(),
        ),
    ];
    for (view, camera) in &cameras {
        for half_angle in [0.15, 0.5, 1.2] {
            for range in [0.0, 5.0] {
                let spot = GpuLight::spot(
                    light,
                    shine,
                    [1.0; 3],
                    10.0,
                    range,
                    0.7 * half_angle,
                    half_angle,
                );
                let uniforms = uniforms(camera, spot);
                let want = march(&gpu, &layout, &full, &uniforms);
                let got = march(&gpu, &layout, &bounded, &uniforms);
                let case = format!("{view}, half-angle {half_angle}, range {range}");
                let lit = want.iter().filter(|&&beam| beam > 0.0).count();
                assert!(lit > 20, "{case}: only {lit} lit pixels");
                let peak = want.iter().copied().fold(0.0, f32::max);
                let worst = want
                    .iter()
                    .zip(&got)
                    .map(|(want, got)| (want - got).abs() / peak)
                    .fold(0.0, f32::max);
                assert!(worst < 1e-3, "{case}: off by {worst} of the peak");
            }
        }
    }
}
