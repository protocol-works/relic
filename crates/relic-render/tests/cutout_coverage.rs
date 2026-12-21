//! Alpha-to-coverage cutouts (`StandardMaterial::with_alpha_to_coverage`): the edge of a cutout
//! is anti-aliased on a multisampled target, a small-featured cutout stays covered when it is
//! drawn small, the edge falls back to the hard discard on a single-sample target, and it still
//! casts a cutout shadow.
//!
//! Skips (passes) when no GPU adapter is available.

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, Camera, DirectionalLight, Mesh, OrthographicCamera, PlaneGeometry, Scene,
    StandardMaterial, Texture2D,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

const SIZE: u32 = 128;
/// Radius of the opaque disc, in card widths.
const DISC_RADIUS: f32 = 0.3;

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

/// A white disc whose alpha falls from one to zero over a few texels at its rim.
fn disc_texture() -> Texture2D {
    let size = 64_u32;
    let mut rgba = Vec::with_capacity((size * size * 4) as usize);
    for i in 0..size * size {
        let u = ((i % size) as f32 + 0.5) / size as f32 - 0.5;
        let v = ((i / size) as f32 + 0.5) / size as f32 - 0.5;
        let inside = (DISC_RADIUS - (u * u + v * v).sqrt()) * size as f32;
        let alpha = (inside * 0.25 + 0.5).clamp(0.0, 1.0);
        rgba.extend_from_slice(&[255, 255, 255, (alpha * 255.0) as u8]);
    }
    Texture2D::from_rgba8(size, size, rgba)
}

fn top_down() -> Camera {
    OrthographicCamera::new(1.0, 1.0, 0.1, 25.0).look_at_with_up(
        Vec3::new(0.0, 10.0, 0.0),
        Vec3::ZERO,
        Vec3::NEG_Z,
    )
}

/// A flat card that fills the view and shows the disc, lit evenly from every side.
fn disc_scene(alpha_to_coverage: bool) -> Scene {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 1.0));
    let disc = scene.add_texture(disc_texture());
    scene.add(Mesh::new(
        PlaneGeometry::new(2.0, 2.0),
        StandardMaterial::dielectric([1.0, 1.0, 1.0], 1.0)
            .with_rim(0.0)
            .with_map(disc)
            .with_alpha_cutoff(0.5)
            .with_alpha_to_coverage(alpha_to_coverage),
    ));
    scene
}

fn render(gpu: &GpuContext, scene: &Scene, samples: u32) -> Vec<u8> {
    let formats = TargetFormats {
        samples,
        ..TargetFormats::default()
    };
    let target = OffscreenTarget::new(&gpu.device, SIZE, SIZE, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);
    renderer.render(&gpu.device, &gpu.queue, scene, &top_down(), &target);
    target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("read back the frame")
}

/// `(pixels partly covered by the disc, disc area in pixels)`, given the brightness of its
/// centre.
fn edge_and_area(rgba: &[u8]) -> (usize, f32) {
    let centre = (SIZE / 2 * SIZE + SIZE / 2) as usize * 4;
    let full = f32::from(rgba[centre]);
    assert!(full > 40.0, "the disc is drawn, got {full}");
    let mut edge = 0;
    let mut area = 0.0;
    for px in rgba.as_chunks::<4>().0 {
        let share = f32::from(px[0]) / full;
        area += share.min(1.0);
        if (0.15..0.85).contains(&share) {
            edge += 1;
        }
    }
    (edge, area)
}

#[test]
fn coverage_cutout_edges_are_anti_aliased_on_a_multisampled_target() {
    let Some(gpu) = gpu() else { return };
    let (hard_edge, hard_area) = edge_and_area(&render(&gpu, &disc_scene(false), 4));
    let (soft_edge, soft_area) = edge_and_area(&render(&gpu, &disc_scene(true), 4));

    // The card fills the view, so its only edge is the cutout: a discard leaves no pixel partly
    // covered, and coverage leaves a ring of them around the disc.
    let rim = std::f32::consts::TAU * DISC_RADIUS * SIZE as f32;
    assert!(
        hard_edge < 8,
        "a discard is all or nothing, got {hard_edge}"
    );
    assert!(
        soft_edge as f32 > 0.5 * rim,
        "coverage should smooth the {rim:.0} px rim, got {soft_edge} partly covered pixels"
    );
    // Smoothing the edge must not move it: the disc keeps its area.
    let disc = std::f32::consts::PI * (DISC_RADIUS * SIZE as f32).powi(2);
    for (name, area) in [("discard", hard_area), ("coverage", soft_area)] {
        assert!(
            (area - disc).abs() < 0.04 * disc,
            "{name} disc covers {area:.0} px, expected {disc:.0}"
        );
    }
}

/// Soft-edged dots on a 16-texel grid covering about two fifths of a 256² texture, the kind of
/// fine detail its mips average away.
fn dots_texture() -> Texture2D {
    let (size, period) = (256_u32, 16.0_f32);
    let mut rgba = Vec::with_capacity((size * size * 4) as usize);
    for i in 0..size * size {
        let u = (((i % size) as f32 + 0.5) % period) / period - 0.5;
        let v = (((i / size) as f32 + 0.5) % period) / period - 0.5;
        let inside = (0.36 - (u * u + v * v).sqrt()) * period;
        let alpha = (inside * 0.5 + 0.5).clamp(0.0, 1.0);
        rgba.extend_from_slice(&[255, 255, 255, (alpha * 255.0) as u8]);
    }
    Texture2D::from_rgba8(size, size, rgba)
}

/// Share of a dotted card of `width` (the view is 2 wide) that is drawn, on a 4× target.
fn dotted_share(gpu: &GpuContext, width: f32, alpha_to_coverage: bool) -> f32 {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 1.0));
    let dots = scene.add_texture(dots_texture());
    scene.add(Mesh::new(
        PlaneGeometry::new(width, width),
        StandardMaterial::dielectric([1.0, 1.0, 1.0], 1.0)
            .with_rim(0.0)
            .with_map(dots)
            .with_alpha_cutoff(0.5)
            .with_alpha_to_coverage(alpha_to_coverage),
    ));
    let rgba = render(gpu, &scene, 4);
    let drawn: f32 = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .map(|px| f32::from(px[0]) / 255.0)
        .sum();
    drawn / (width * 0.5 * SIZE as f32).powi(2)
}

#[test]
fn a_small_featured_cutout_drawn_small_keeps_its_coverage() {
    let Some(gpu) = gpu() else { return };
    // Close up, the dots cover a share of the card either way.
    let near = dotted_share(&gpu, 2.0, true);
    assert!(near > 0.3, "got {near}");
    // A quarter of that size, eight texels fall in a pixel: the mip averages the dots to an
    // alpha below the cutoff, so the discard loses the whole card. Coverage raises the alpha
    // with the mip level and keeps it.
    let far_discard = dotted_share(&gpu, 0.5, false);
    let far_coverage = dotted_share(&gpu, 0.5, true);
    assert!(far_discard < 0.05, "got {far_discard}");
    assert!(
        far_coverage > near,
        "the distant card keeps at least the share it covers close up: {far_coverage} vs {near}"
    );
}

#[test]
fn coverage_cutouts_fall_back_to_the_discard_without_multisampling() {
    let Some(gpu) = gpu() else { return };
    let hard = render(&gpu, &disc_scene(false), 1);
    let soft = render(&gpu, &disc_scene(true), 1);
    assert_eq!(
        hard, soft,
        "with one sample per pixel there is no coverage to write"
    );
    let (edge, _) = edge_and_area(&soft);
    assert!(edge < 8, "got {edge} partly covered pixels");
}

#[test]
fn coverage_cutouts_still_cast_a_cutout_shadow() {
    let Some(gpu) = gpu() else { return };
    // A card of half the view's width, one unit above a floor, lit from the side so that its
    // shadow falls half a unit to the left of it, where the camera sees the floor.
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_studio_fill_intensity(0.0)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.2))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(0.5, 1.0, 0.0), 1.0).with_cast_shadow(true),
        );
    let disc = scene.add_texture(disc_texture());
    scene.add(
        Mesh::new(
            PlaneGeometry::new(1.0, 1.0),
            StandardMaterial::dielectric([1.0, 1.0, 1.0], 1.0)
                .with_rim(0.0)
                .with_map(disc)
                .with_alpha_cutoff(0.5)
                .with_alpha_to_coverage(true)
                .with_double_sided(true),
        )
        .with_xyz(0.0, 1.0, 0.0),
    );
    scene.add(Mesh::new(
        PlaneGeometry::new(4.0, 4.0),
        StandardMaterial::dielectric([1.0, 1.0, 1.0], 1.0).with_rim(0.0),
    ));
    let rgba = render(&gpu, &scene, 4);
    let at = |x: u32, y: u32| f32::from(rgba[((y * SIZE + x) * 4) as usize]);

    let open_floor = at(4, 10);
    let under_the_disc = at(22, SIZE / 2);
    let under_a_cut_corner = at(4, 34);
    assert!(open_floor > 40.0, "the floor is lit, got {open_floor}");
    assert!(
        under_the_disc < 0.7 * open_floor,
        "the disc casts a shadow: {under_the_disc} vs {open_floor}"
    );
    assert!(
        (under_a_cut_corner - open_floor).abs() < 0.06 * open_floor,
        "the cut-away corner of the card casts none: {under_a_cut_corner} vs {open_floor}"
    );
}

#[test]
fn lean_translucent_and_skinned_cutouts_smooth_edges_under_msaa_and_fall_back_at_1x() {
    use relic_core::{Skeleton, SkinnedMesh};

    let Some(gpu) = gpu() else { return };

    // 1. `LeanTranslucent` (`translucency > 0` without extended physical lobes).
    let translucent_scene = |alpha_to_coverage: bool| {
        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_ambient_light(AmbientLight::new(0xffffff, 1.0));
        let disc = scene.add_texture(disc_texture());
        scene.add(Mesh::new(
            PlaneGeometry::new(2.0, 2.0),
            StandardMaterial::dielectric([1.0, 1.0, 1.0], 0.6)
                .with_rim(0.0)
                .with_map(disc)
                .with_translucency(0.45, 0xffffff)
                .with_double_sided(true)
                .with_alpha_cutoff(0.5)
                .with_alpha_to_coverage(alpha_to_coverage),
        ));
        scene
    };
    let (tr_hard, tr_hard_area) = edge_and_area(&render(&gpu, &translucent_scene(false), 4));
    let (tr_soft, tr_soft_area) = edge_and_area(&render(&gpu, &translucent_scene(true), 4));
    let rim = std::f32::consts::TAU * DISC_RADIUS * SIZE as f32;
    assert!(tr_hard < 8, "LeanTranslucent discard got {tr_hard}");
    assert!(
        tr_soft as f32 > 0.5 * rim,
        "LeanTranslucent coverage should smooth the {rim:.0} px rim, got {tr_soft}"
    );
    assert!(
        (tr_soft_area - tr_hard_area).abs() < 0.04 * tr_hard_area,
        "LeanTranslucent area {tr_soft_area:.0} vs {tr_hard_area:.0}"
    );
    assert_eq!(
        render(&gpu, &translucent_scene(false), 1),
        render(&gpu, &translucent_scene(true), 1),
        "LeanTranslucent 1x target must fall back cleanly to hard discard"
    );

    // 2. `SkinnedMeshPass` (`SkinnedFragmentProfile::Coverage` vs `Full`).
    let skinned_scene = |alpha_to_coverage: bool| {
        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_ambient_light(AmbientLight::new(0xffffff, 1.0));
        let disc = scene.add_texture(disc_texture());
        let mesh = PlaneGeometry::new(2.0, 2.0).to_mesh_data();
        let vcount = mesh.vertices.len();
        scene.add_skinned_mesh(SkinnedMesh::new(
            mesh,
            vec![[0; 4]; vcount],
            vec![[1.0, 0.0, 0.0, 0.0]; vcount],
            Skeleton::new(Vec::new(), Vec::new()),
            StandardMaterial::dielectric([1.0, 1.0, 1.0], 0.6)
                .with_rim(0.0)
                .with_map(disc)
                .with_double_sided(true)
                .with_alpha_cutoff(0.5)
                .with_alpha_to_coverage(alpha_to_coverage),
        ));
        scene
    };
    let (sk_hard, sk_hard_area) = edge_and_area(&render(&gpu, &skinned_scene(false), 4));
    let (sk_soft, sk_soft_area) = edge_and_area(&render(&gpu, &skinned_scene(true), 4));
    assert!(sk_hard < 8, "SkinnedMesh discard got {sk_hard}");
    assert!(
        sk_soft as f32 > 0.5 * rim,
        "SkinnedMesh coverage should smooth the {rim:.0} px rim, got {sk_soft}"
    );
    assert!(
        (sk_soft_area - sk_hard_area).abs() < 0.04 * sk_hard_area,
        "SkinnedMesh area {sk_soft_area:.0} vs {sk_hard_area:.0}"
    );
    assert_eq!(
        render(&gpu, &skinned_scene(false), 1),
        render(&gpu, &skinned_scene(true), 1),
        "SkinnedMesh 1x target must fall back cleanly to hard discard"
    );
}

#[cfg(feature = "xr")]
#[test]
fn multiview_2x_msaa_smooths_cutout_edges_across_both_stereo_eyes() {
    use relic_core::{Skeleton, SkinnedMesh, XrPose, XrStereoViews};
    use relic_render::{
        GpuContextOptions, StereoMultiviewAttachments, supports_multiview_samples, wgpu,
    };

    let Ok(gpu) = GpuContext::headless_with(GpuContextOptions::new().with_multiview(true)) else {
        return;
    };
    if !supports_multiview_samples(&gpu.device, 2) {
        return;
    }

    let render_mv = |alpha_to_coverage: bool| -> (Vec<u8>, Vec<u8>) {
        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_ambient_light(AmbientLight::new(0xffffff, 1.0));
        let disc = scene.add_texture(disc_texture());
        let mesh = PlaneGeometry::new(2.0, 2.0).to_mesh_data();
        let vcount = mesh.vertices.len();
        let bone = scene.add_group(
            "root",
            relic_core::Transform::IDENTITY.with_rotation(relic_core::glam::Quat::from_rotation_x(
                std::f32::consts::FRAC_PI_2,
            )),
        );
        scene.add_skinned_mesh(SkinnedMesh::new(
            mesh,
            vec![[0; 4]; vcount],
            vec![[1.0, 0.0, 0.0, 0.0]; vcount],
            Skeleton::new(vec![bone], vec![relic_core::glam::Mat4::IDENTITY]),
            StandardMaterial::dielectric([1.0, 1.0, 1.0], 0.6)
                .with_rim(0.0)
                .with_map(disc)
                .with_double_sided(true)
                .with_alpha_cutoff(0.5)
                .with_alpha_to_coverage(alpha_to_coverage),
        ));

        let formats = TargetFormats {
            samples: 2,
            ..TargetFormats::default()
        };
        let color_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test-mv-a2c-color"),
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: formats.color,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let array_view = color_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(2),
            ..Default::default()
        });
        let attachments = StereoMultiviewAttachments::new(&gpu.device, SIZE, SIZE, formats);
        let mut renderer = Renderer::new(&gpu.device, formats);
        let views = XrStereoViews::from_head_pose(
            XrPose::from_position(Vec3::new(0.0, 0.0, 1.6)),
            0.06,
            0.9,
            0.9,
        );
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        renderer.encode_stereo_multiview_into(
            &gpu.device,
            &gpu.queue,
            &mut enc,
            &scene,
            &views,
            attachments.target(&array_view),
        );

        let bpr = SIZE * 4;
        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test-mv-a2c-readback"),
            size: u64::from(bpr * SIZE * 2),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        for layer in 0..2_u32 {
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &color_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: u64::from(layer * bpr * SIZE),
                        bytes_per_row: Some(bpr),
                        rows_per_image: Some(SIZE),
                    },
                },
                wgpu::Extent3d {
                    width: SIZE,
                    height: SIZE,
                    depth_or_array_layers: 1,
                },
            );
        }
        gpu.queue.submit([enc.finish()]);
        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            tx.send(res).expect("map result");
        });
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        rx.recv().expect("channel").expect("map");
        let mapped = slice.get_mapped_range().expect("range");
        let n = (bpr * SIZE) as usize;
        (mapped[..n].to_vec(), mapped[n..n * 2].to_vec())
    };

    let (hard_l, hard_r) = render_mv(false);
    let (soft_l, soft_r) = render_mv(true);
    let (hard_edge_l, _) = edge_and_area(&hard_l);
    let (hard_edge_r, _) = edge_and_area(&hard_r);
    let (soft_edge_l, _) = edge_and_area(&soft_l);
    let (soft_edge_r, _) = edge_and_area(&soft_r);
    assert!(hard_edge_l < 8 && hard_edge_r < 8);
    assert!(
        soft_edge_l > 40 && soft_edge_r > 40,
        "2x multiview MSAA must smooth cutout edges in both eyes (left={soft_edge_l}, right={soft_edge_r})"
    );
}
