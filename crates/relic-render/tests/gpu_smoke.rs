//! End-to-end GPU smoke tests: high-level Three.js-style `Scene` + `Renderer`, low-level
//! `InstancedMeshPass` + `RibbonPass`, MSAA `OffscreenTarget`, `BlitPass`, and readback.
//!
//! The Tier-1 tests drive every `Scene` feature through the public `Renderer` and assert on
//! resolved pixels: multi-light PCF shadows, back-to-front transparency, additive blending,
//! custom WGSL `ShaderMaterial`s, `Texture2D` maps, `Sprite`s, `LineSegments`, wireframes,
//! `Points`, and the Cylinder/Cone/Torus/Capsule primitives at 1x and 4x MSAA.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use std::f32::consts::FRAC_PI_2;

use relic_core::glam::{Quat, Vec2, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, Camera, CapsuleGeometry, ConeGeometry, CylinderGeometry,
    DirectionalLight, Fog, HemisphereLight, LineSegments, Mesh, OrthographicCamera,
    PerspectiveCamera, PlaneGeometry, PointLight, Points, PointsMaterial, RibbonCurve, Scene,
    ShaderMaterial, SphereGeometry, SpotLight, Sprite, StandardMaterial, Texture2D, TextureId,
    TorusGeometry, Transform, box_mesh,
};
use relic_render::{
    BlitPass, EmbeddedViewport, GpuContext, OffscreenTarget, Renderer, TargetFormats, wgpu,
};

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

fn lit_pixels(rgba: &[u8], bg: [u8; 3]) -> usize {
    rgba.as_chunks::<4>()
        .0
        .iter()
        .filter(|p| (0..3).any(|c| p[c].abs_diff(bg[c]) > 6))
        .count()
}

#[test]
fn scene_renderer_and_blit_render_and_read_back() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (160, 96);
    for samples in [1, 4] {
        let formats = TargetFormats {
            samples,
            ..TargetFormats::default()
        };
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let mut renderer = Renderer::new(&gpu.device, formats);

        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_ambient_light(AmbientLight::new(0xffffff, 0.4))
            .with_directional_light(DirectionalLight::new(Vec3::new(-0.4, 0.8, 0.6), 1.2))
            .with_fog(Fog::new(0x000000, 18.0, 48.0));

        scene.add_mesh(Mesh::new(
            PlaneGeometry::new(10.0, 10.0),
            StandardMaterial::obsidian(),
        ));
        let group = scene.add_group("gallery", Transform::from_xyz(0.0, 0.5, 0.0));
        scene.add_mesh_to(
            group,
            Mesh::new(SphereGeometry::new(0.65, 32), StandardMaterial::gold())
                .with_xyz(-1.2, 0.4, 0.0),
        );
        scene.add_mesh_to(
            group,
            Mesh::new(BoxGeometry::new(0.9, 1.1, 0.9), StandardMaterial::copper())
                .with_xyz(0.2, 0.2, 0.0),
        );
        scene.add_mesh_to(
            group,
            Mesh::new(
                relic_core::Geometry::custom(box_mesh(Vec3::splat(0.7))),
                StandardMaterial::amber_core(),
            )
            .with_xyz(1.5, 0.2, 0.0),
        );
        scene.add_ribbon(RibbonCurve::bezier(
            Vec3::new(-1.5, 1.4, 0.0),
            Vec3::new(0.0, 2.2, -0.5),
            Vec3::new(1.5, 1.4, 0.0),
            0.09,
            [1.0, 0.8, 0.35],
            0.85,
            20,
        ));

        let camera = PerspectiveCamera::new(0.75, target.aspect(), 0.1, 60.0)
            .look_at(Vec3::new(0.0, 2.6, 5.8), Vec3::new(0.0, 0.8, 0.0));

        renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);

        let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        assert_eq!(rgba.len(), (w * h * 4) as usize);
        let lit = lit_pixels(&rgba, [0, 0, 0]);
        assert!(
            lit > (w * h / 8) as usize,
            "expected a visibly rendered scene at {samples}x MSAA, got {lit} lit pixels"
        );

        // Verify BlitPass composites the resolved view cleanly into a 1x destination target.
        let dst = OffscreenTarget::new(
            &gpu.device,
            w,
            h,
            TargetFormats {
                samples: 1,
                ..TargetFormats::default()
            },
        );
        let mut blit = BlitPass::new(&gpu.device);
        blit.prepare(&gpu.device, dst.formats().color);
        let src = blit.bind(&gpu.device, target.resolve_view());
        let mut blit_enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = blit_enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("blit-test-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: dst.resolve_view(),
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
            });
            assert!(blit.draw(
                &gpu.queue,
                &mut pass,
                &src,
                [0.0, 0.0, w as f32, h as f32],
                [w as f32, h as f32],
                dst.formats().color,
                false,
            ));
        }
        gpu.queue.submit([blit_enc.finish()]);
        let blitted = dst
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("blit readback");
        assert!(lit_pixels(&blitted, [0, 0, 0]) > (w * h / 8) as usize);
    }
}

#[test]
fn readback_rejects_unsupported_formats() {
    let Some(gpu) = gpu() else { return };
    let target = OffscreenTarget::new(
        &gpu.device,
        8,
        8,
        TargetFormats {
            color: wgpu::TextureFormat::Rgba16Float,
            samples: 1,
            ..TargetFormats::default()
        },
    );
    assert!(matches!(
        target.read_rgba(&gpu.device, &gpu.queue),
        Err(relic_render::RenderError::UnsupportedFormat(_))
    ));
}

#[test]
fn auto_grow_buffers_light_tints_and_embedded_viewport_resize_work() {
    let Some(gpu) = gpu() else { return };
    let formats = TargetFormats::default();

    // Start with tiny initial capacities (2 boxes, 1 sphere, 6 ribbon verts) and render 12 boxes,
    // 4 spheres, and a 20-segment ribbon (120 verts) to verify auto-grow never drops geometry,
    // while using a pure crimson DirectionalLight + AmbientLight on white ceramic to verify light tint.
    let mut renderer = Renderer::with_capacities(&gpu.device, formats, 2, 1, 6);
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xff1010, 0.35))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(0.0, 0.3, 1.0), 1.8).with_color_hex(0xff1010),
        );
    for i in 0..12 {
        scene.add(
            Mesh::new(BoxGeometry::cube(0.35), StandardMaterial::ceramic()).with_xyz(
                (i as f32 - 5.5) * 0.45,
                -0.6,
                0.0,
            ),
        );
    }
    for i in 0..4 {
        scene.add(
            Mesh::new(SphereGeometry::new(0.55, 24), StandardMaterial::ceramic()).with_xyz(
                (i as f32 - 1.5) * 0.9,
                0.3,
                0.0,
            ),
        );
    }
    scene.add_ribbon(RibbonCurve::bezier_hex(
        Vec3::new(-2.0, 1.0, 0.0),
        Vec3::new(0.0, 1.6, 0.0),
        Vec3::new(2.0, 1.0, 0.0),
        0.08,
        0xff4040,
        0.9,
        20,
    ));

    let mut target = OffscreenTarget::new(&gpu.device, 80, 48, formats);
    assert!(!target.ensure_size(&gpu.device, 80, 48));
    assert!(target.ensure_size(&gpu.device, 128, 72));

    let cam = PerspectiveCamera::new(0.7, target.aspect(), 0.1, 50.0)
        .look_at(Vec3::new(0.0, 0.2, 4.2), Vec3::ZERO);
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);

    let rgba = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("tinted readback");
    let (mut sum_r, mut sum_b) = (0_u64, 0_u64);
    for px in rgba.as_chunks::<4>().0 {
        sum_r += u64::from(px[0]);
        sum_b += u64::from(px[2]);
    }
    assert!(
        sum_r > sum_b * 2,
        "crimson light tint must produce dominant red channel (r={sum_r}, b={sum_b})"
    );

    // Exercise EmbeddedViewport across two sizes (auto-allocating then auto-resizing).
    let mut viewport = EmbeddedViewport::new(&gpu.device);
    for (w, h) in [(96_u32, 64_u32), (144_u32, 96_u32)] {
        let dst = OffscreenTarget::new(
            &gpu.device,
            w,
            h,
            TargetFormats {
                samples: 1,
                ..TargetFormats::default()
            },
        );
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let vp_cam = PerspectiveCamera::new(0.7, w as f32 / h as f32, 0.1, 50.0)
            .look_at(Vec3::new(0.0, 0.2, 4.2), Vec3::ZERO);
        viewport.encode_frame(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &scene,
            &vp_cam,
            w,
            h,
            dst.formats().color,
        );
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("embedded-vp-test"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: dst.resolve_view(),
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
            });
            assert!(viewport.blit(
                &gpu.queue,
                &mut pass,
                [0.0, 0.0, w as f32, h as f32],
                [w as f32, h as f32],
                dst.formats().color,
                false,
            ));
        }
        gpu.queue.submit([encoder.finish()]);
        let out = dst
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("embedded blit readback");
        assert!(lit_pixels(&out, [0, 0, 0]) > (w * h / 10) as usize);
    }
}

// ---------------------------------------------------------------------------------------------
// Tier-1 Scene + Renderer pixel tests
// ---------------------------------------------------------------------------------------------

/// One resolved, sRGB-encoded RGBA8 frame read back from an [`OffscreenTarget`].
struct Frame {
    w: u32,
    h: u32,
    rgba: Vec<u8>,
}

impl Frame {
    /// RGB (0..=255) at pixel `(x, y)`, clamped to the frame bounds.
    fn rgb(&self, x: i64, y: i64) -> [f32; 3] {
        let x = x.clamp(0, i64::from(self.w) - 1) as usize;
        let y = y.clamp(0, i64::from(self.h) - 1) as usize;
        let i = (y * self.w as usize + x) * 4;
        [
            f32::from(self.rgba[i]),
            f32::from(self.rgba[i + 1]),
            f32::from(self.rgba[i + 2]),
        ]
    }

    /// Screen-space pixel position of `world` (panics if it is off-screen / behind the camera).
    fn screen(&self, cam: &Camera, world: Vec3) -> [f32; 2] {
        cam.project_to_screen(world, self.w as f32, self.h as f32)
            .expect("sample point must project onto the screen")
    }

    /// Every pixel in the `(2r + 1)²` window centered on screen position `s`.
    fn window(&self, s: [f32; 2], r: i64) -> Vec<[f32; 3]> {
        let (cx, cy) = (s[0].floor() as i64, s[1].floor() as i64);
        (cy - r..=cy + r)
            .flat_map(|y| (cx - r..=cx + r).map(move |x| (x, y)))
            .map(|(x, y)| self.rgb(x, y))
            .collect()
    }

    /// Mean RGB of the `(2r + 1)²` window around the projection of `world`.
    fn at(&self, cam: &Camera, world: Vec3, r: i64) -> [f32; 3] {
        mean(&self.window(self.screen(cam, world), r))
    }

    /// Every pixel in the half-open rectangle `x0..x1 × y0..y1`.
    fn region(&self, x0: i64, y0: i64, x1: i64, y1: i64) -> Vec<[f32; 3]> {
        (y0..y1)
            .flat_map(|y| (x0..x1).map(move |x| (x, y)))
            .map(|(x, y)| self.rgb(x, y))
            .collect()
    }
}

fn mean(px: &[[f32; 3]]) -> [f32; 3] {
    let mut sum = [0.0_f32; 3];
    for p in px {
        for (s, v) in sum.iter_mut().zip(p) {
            *s += v;
        }
    }
    sum.map(|s| s / px.len().max(1) as f32)
}

fn luma(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn luma_std_dev(px: &[[f32; 3]]) -> f32 {
    let lumas: Vec<f32> = px.iter().copied().map(luma).collect();
    let n = lumas.len().max(1) as f32;
    let m = lumas.iter().sum::<f32>() / n;
    (lumas.iter().map(|l| (l - m) * (l - m)).sum::<f32>() / n).sqrt()
}

/// Whether channel `ch` exceeds both other channels by more than `margin`.
fn dominant(c: [f32; 3], ch: usize, margin: f32) -> bool {
    (0..3).filter(|&o| o != ch).all(|o| c[ch] > c[o] + margin)
}

fn fraction(px: &[[f32; 3]], pred: impl Fn([f32; 3]) -> bool) -> f32 {
    px.iter().filter(|&&p| pred(p)).count() as f32 / px.len().max(1) as f32
}

/// Renders `scene` through a fresh public [`Renderer`] and reads back the resolved frame.
fn render_frame(
    gpu: &GpuContext,
    scene: &Scene,
    camera: &Camera,
    (w, h): (u32, u32),
    samples: u32,
) -> Frame {
    render_frame_with(gpu, scene, camera, (w, h), samples, false)
}

/// [`render_frame`], with `linear` the frame's radiance clipped to `[0, 1]` instead of the direct
/// output path's tone-mapped colours.
fn render_frame_with(
    gpu: &GpuContext,
    scene: &Scene,
    camera: &Camera,
    (w, h): (u32, u32),
    samples: u32,
    linear: bool,
) -> Frame {
    let formats = TargetFormats {
        samples,
        ..TargetFormats::default()
    };
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);
    renderer.set_hdr_output(linear);
    renderer.render(&gpu.device, &gpu.queue, scene, camera, &target);
    let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    assert_eq!(rgba.len(), (w * h * 4) as usize);
    Frame { w, h, rgba }
}

// --- 1. Multi-light + PCF shadow atlas -------------------------------------------------------

const SHADOW_FRAME: (u32, u32) = (192, 128);
/// Floor point directly under the floating slab (inside its shadow for the near-vertical sun).
const SHADOWED_FLOOR: Vec3 = Vec3::new(-0.2, 0.0, -0.15);
/// Floor point in front of the slab, outside its shadow and out of the spot/point light ranges.
const OPEN_FLOOR: Vec3 = Vec3::new(0.0, 0.0, 1.6);
const SPOT_TARGET: Vec3 = Vec3::new(-3.2, 0.0, 0.0);
const POINT_FLOOR: Vec3 = Vec3::new(3.2, 0.0, 0.0);

fn multi_light_scene(cast_shadow: bool, spot: bool, point: bool) -> Scene {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.12))
        .with_hemisphere_light(HemisphereLight::new(0x8899aa, 0x221a12, 0.25))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(0.15, 1.0, 0.1), 1.0).with_cast_shadow(cast_shadow),
        );
    scene.add(
        Mesh::new(
            PlaneGeometry::new(12.0, 12.0),
            StandardMaterial::dielectric_hex(0x8a8a8a, 0.9),
        )
        .with_name("floor"),
    );
    scene.add(
        Mesh::new(BoxGeometry::new(1.2, 0.4, 1.2), StandardMaterial::ceramic())
            .with_xyz(0.0, 1.4, 0.0)
            .with_name("caster"),
    );
    if spot {
        scene.add_spot_light(SpotLight::look_at(
            SPOT_TARGET + Vec3::new(0.0, 3.0, 0.0),
            SPOT_TARGET,
            0xff2020,
            20.0,
            8.0,
            0.35,
        ));
    }
    if point {
        scene.add_point_light(PointLight::new(
            POINT_FLOOR + Vec3::new(0.0, 0.6, 0.0),
            0x20ff20,
            5.0,
            2.0,
        ));
    }
    scene
}

#[test]
fn multi_light_scene_casts_pcf_shadow_and_adds_spot_and_point_light() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = SHADOW_FRAME;
    let cam = PerspectiveCamera::new(0.9, w as f32 / h as f32, 0.1, 50.0)
        .look_at(Vec3::new(0.0, 5.0, 6.5), Vec3::ZERO)
        .into_camera();

    for samples in [1, 4] {
        let full = render_frame(
            &gpu,
            &multi_light_scene(true, true, true),
            &cam,
            SHADOW_FRAME,
            samples,
        );
        let no_shadow = render_frame(
            &gpu,
            &multi_light_scene(false, true, true),
            &cam,
            SHADOW_FRAME,
            samples,
        );
        let bare = render_frame(
            &gpu,
            &multi_light_scene(true, false, false),
            &cam,
            SHADOW_FRAME,
            samples,
        );

        // Shadow-casting sun: the floor under the slab is measurably darker than open floor.
        let shadowed = luma(full.at(&cam, SHADOWED_FLOOR, 2));
        let open = luma(full.at(&cam, OPEN_FLOOR, 2));
        assert!(
            shadowed < open * 0.7,
            "{samples}x: shadowed floor luma {shadowed:.1} must be < 70% of open floor {open:.1}"
        );

        // Control: with cast_shadow disabled the same floor point is lit like open floor.
        let ctrl_shadowed = luma(no_shadow.at(&cam, SHADOWED_FLOOR, 2));
        let ctrl_open = luma(no_shadow.at(&cam, OPEN_FLOOR, 2));
        assert!(
            ctrl_shadowed > ctrl_open * 0.85,
            "{samples}x: without shadows the floor under the slab ({ctrl_shadowed:.1}) must match \
             open floor ({ctrl_open:.1})"
        );
        assert!(
            ctrl_shadowed > shadowed * 1.25,
            "{samples}x: disabling cast_shadow must brighten the shadowed floor \
             ({shadowed:.1} -> {ctrl_shadowed:.1})"
        );

        // Red SpotLight adds red (not white) light inside its cone.
        let (spot_on, spot_off) = (full.at(&cam, SPOT_TARGET, 2), bare.at(&cam, SPOT_TARGET, 2));
        let (red_gain, green_gain) = (spot_on[0] - spot_off[0], spot_on[1] - spot_off[1]);
        assert!(
            red_gain > 15.0 && red_gain > green_gain + 10.0,
            "{samples}x: red spot must tint its target: {spot_off:?} -> {spot_on:?}"
        );

        // Green PointLight adds green light near its position.
        let (pt_on, pt_off) = (full.at(&cam, POINT_FLOOR, 2), bare.at(&cam, POINT_FLOOR, 2));
        let (green_gain, red_gain) = (pt_on[1] - pt_off[1], pt_on[0] - pt_off[0]);
        assert!(
            green_gain > 15.0 && green_gain > red_gain + 10.0,
            "{samples}x: green point light must tint nearby floor: {pt_off:?} -> {pt_on:?}"
        );

        // Finite light ranges: the spot/point lights must not leak onto the open floor.
        let leak = (luma(full.at(&cam, OPEN_FLOOR, 2)) - luma(bare.at(&cam, OPEN_FLOOR, 2))).abs();
        assert!(
            leak < 6.0,
            "{samples}x: spot/point lights leaked {leak:.1} luma onto out-of-range floor"
        );
    }
}

fn spot_shadow_scene(cast_shadow: bool) -> Scene {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.05))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0))
        .with_environment_intensity(0.0);
    scene.add(Mesh::new(
        PlaneGeometry::new(8.0, 8.0),
        StandardMaterial::dielectric_hex(0x8a8a8a, 0.9),
    ));
    scene.add(
        Mesh::new(BoxGeometry::cube(0.6), StandardMaterial::ceramic()).with_xyz(0.0, 1.5, 0.0),
    );
    scene.add_spot_light(
        SpotLight::look_at(
            Vec3::new(0.0, 4.0, 0.0),
            Vec3::ZERO,
            0xffffff,
            30.0,
            10.0,
            0.6,
        )
        .with_cast_shadow(cast_shadow),
    );
    scene
}

#[test]
fn spot_light_casts_perspective_pcf_shadow() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = SHADOW_FRAME;
    let cam = PerspectiveCamera::new(0.9, w as f32 / h as f32, 0.1, 50.0)
        .look_at(Vec3::new(0.0, 5.0, 6.5), Vec3::ZERO)
        .into_camera();
    // The cube (half-size 0.3 at height 1.5, light at height 4) shadows a disc of radius ~0.5
    // around the origin; (0, 0, 1.4) is still well inside the spot cone but unshadowed.
    let (under, beside) = (Vec3::ZERO, Vec3::new(0.0, 0.0, 1.4));
    for samples in [1, 4] {
        let shadowed = render_frame(&gpu, &spot_shadow_scene(true), &cam, SHADOW_FRAME, samples);
        let control = render_frame(&gpu, &spot_shadow_scene(false), &cam, SHADOW_FRAME, samples);
        let (s, b) = (
            luma(shadowed.at(&cam, under, 2)),
            luma(shadowed.at(&cam, beside, 2)),
        );
        let c = luma(control.at(&cam, under, 2));
        assert!(
            b > 40.0,
            "{samples}x: spot light must light the floor beside the cube, got luma {b:.1}"
        );
        assert!(
            s < b * 0.5 && s < c * 0.5,
            "{samples}x: spot shadow must darken the floor under the cube (shadowed {s:.1}, \
             beside {b:.1}, shadows-off {c:.1})"
        );
    }
}

// --- 2. Back-to-front transparency + additive blending ----------------------------------------

const BLEND_FRAME: (u32, u32) = (160, 96);

fn glass_scene() -> Scene {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.9))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.5));
    // Inserted red-then-blue so insertion order is wrong for exactly one of the two views.
    scene.add(
        Mesh::new(
            BoxGeometry::new(1.6, 1.6, 0.1),
            StandardMaterial::glass(0xff0000, 0.65),
        )
        .with_xyz(-0.4, 0.0, 0.6)
        .with_name("red-glass"),
    );
    scene.add(
        Mesh::new(
            BoxGeometry::new(1.6, 1.6, 0.1),
            StandardMaterial::glass(0x0000ff, 0.65),
        )
        .with_xyz(0.4, 0.0, -0.6)
        .with_name("blue-glass"),
    );
    scene
}

fn additive_scene(with_glow: bool) -> Scene {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.8));
    scene.add(
        Mesh::new(
            BoxGeometry::new(4.0, 3.0, 0.2),
            StandardMaterial::dielectric_hex(0x606060, 0.8),
        )
        .with_xyz(0.0, 0.0, -1.0)
        .with_name("backdrop"),
    );
    if with_glow {
        scene.add(
            Mesh::new(
                BoxGeometry::new(1.0, 1.0, 0.1),
                StandardMaterial::emissive_hex(0x00ff00, 1.0).additive(),
            )
            .with_name("additive-glow"),
        );
    }
    scene
}

#[test]
fn transparent_glass_sorts_back_to_front_and_additive_blending_brightens() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = BLEND_FRAME;
    let aspect = w as f32 / h as f32;
    let center = Vec3::ZERO;
    let scene = glass_scene();

    for samples in [1, 4] {
        // From +Z the red pane is nearer: it must be composited last, dominating the overlap.
        let front_cam = PerspectiveCamera::new(0.7, aspect, 0.1, 50.0)
            .look_at(Vec3::new(0.0, 0.0, 6.0), center)
            .into_camera();
        let front =
            render_frame(&gpu, &scene, &front_cam, BLEND_FRAME, samples).at(&front_cam, center, 2);
        assert!(
            front[0] > front[2] + 25.0,
            "{samples}x: viewed from +Z the nearer red glass must dominate the overlap, got {front:?}"
        );

        // From -Z the blue pane is nearer: the dominant tint must flip.
        let back_cam = PerspectiveCamera::new(0.7, aspect, 0.1, 50.0)
            .look_at(Vec3::new(0.0, 0.0, -6.0), center)
            .into_camera();
        let back =
            render_frame(&gpu, &scene, &back_cam, BLEND_FRAME, samples).at(&back_cam, center, 2);
        assert!(
            back[2] > back[0] + 25.0,
            "{samples}x: viewed from -Z the nearer blue glass must dominate the overlap, got {back:?}"
        );

        // Additive green glow adds onto the grey backdrop instead of replacing it.
        let without = render_frame(
            &gpu,
            &additive_scene(false),
            &front_cam,
            BLEND_FRAME,
            samples,
        )
        .at(&front_cam, center, 2);
        let with = render_frame(
            &gpu,
            &additive_scene(true),
            &front_cam,
            BLEND_FRAME,
            samples,
        )
        .at(&front_cam, center, 2);
        assert!(
            luma(without) > 20.0,
            "{samples}x: backdrop must be visible, got {without:?}"
        );
        assert!(
            with[1] > without[1] + 25.0
                && with[0] >= without[0] - 3.0
                && with[2] >= without[2] - 3.0,
            "{samples}x: additive glow must brighten (never darken) the backdrop: \
             {without:?} -> {with:?}"
        );
    }
}

// --- 3. Custom WGSL ShaderMaterial ------------------------------------------------------------

const UNIFORM_COLOR_WGSL: &str = r#"
@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    return vec4<f32>(model.custom[0].rgb * model.custom[1].x, 1.0);
}
"#;

#[test]
fn custom_wgsl_shader_material_renders_its_custom_uniforms_per_mesh() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (160_u32, 96_u32);
    let cam = OrthographicCamera::new(1.5, w as f32 / h as f32, 0.1, 20.0)
        .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO)
        .into_camera();

    let mut scene = Scene::new().with_background(0x000000);
    // Linear (1.0, 0.2158, 0.0) encodes to sRGB ≈ (255, 128, 0).
    scene.add(
        Mesh::from_shader(
            BoxGeometry::cube(1.2),
            ShaderMaterial::from_fragment(UNIFORM_COLOR_WGSL)
                .with_uniform(0, [1.0, 0.2158, 0.0, 1.0])
                .with_uniform(1, [1.0, 0.0, 0.0, 0.0]),
        )
        .with_xyz(-1.2, 0.0, 0.0),
    );
    // Same WGSL, different uniforms: linear blue 1.0 * 0.5 encodes to sRGB ≈ 188.
    scene.add(
        Mesh::from_shader(
            BoxGeometry::cube(1.2),
            ShaderMaterial::from_fragment(UNIFORM_COLOR_WGSL)
                .with_uniform(0, [0.0, 0.0, 1.0, 1.0])
                .with_uniform(1, [0.5, 0.0, 0.0, 0.0]),
        )
        .with_xyz(1.2, 0.0, 0.0),
    );

    let near =
        |got: [f32; 3], want: [f32; 3]| got.iter().zip(want).all(|(g, w)| (g - w).abs() <= 6.0);
    for samples in [1, 4] {
        let frame = render_frame(&gpu, &scene, &cam, (w, h), samples);
        let orange = frame.at(&cam, Vec3::new(-1.2, 0.0, 0.6), 1);
        assert!(
            near(orange, [255.0, 128.0, 0.0]),
            "{samples}x: custom[0] * custom[1].x must render sRGB (255, 128, 0), got {orange:?}"
        );
        let blue = frame.at(&cam, Vec3::new(1.2, 0.0, 0.6), 1);
        assert!(
            near(blue, [0.0, 0.0, 188.0]),
            "{samples}x: per-mesh uniforms must render sRGB (0, 0, 188), got {blue:?}"
        );
        let bg = mean(&frame.region(0, 0, 6, 6));
        assert!(
            luma(bg) < 3.0,
            "{samples}x: background must stay clear, got {bg:?}"
        );
    }
}

// --- 4a. Texture2D maps -----------------------------------------------------------------------

const PLANE_FRAME: (u32, u32) = (128, 128);

/// Renders a 2.4×2.4 plane facing `+Z` (covering pixels ≈ 13..115) with the given textures.
fn textured_plane(
    gpu: &GpuContext,
    samples: u32,
    textures: Vec<Texture2D>,
    material: impl FnOnce(&[TextureId]) -> StandardMaterial,
) -> Frame {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.35))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.6, 0.45, 1.0), 1.3));
    let ids: Vec<TextureId> = textures.into_iter().map(|t| scene.add_texture(t)).collect();
    scene.add(
        Mesh::new(PlaneGeometry::new(2.4, 2.4), material(&ids))
            .with_rotation(Quat::from_rotation_x(FRAC_PI_2)),
    );
    let cam = OrthographicCamera::new(1.5, 1.0, 0.1, 20.0)
        .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO)
        .into_camera();
    render_frame(gpu, &scene, &cam, PLANE_FRAME, samples)
}

#[test]
fn texture_maps_drive_albedo_normal_roughness_and_emissive_at_1x_and_4x_msaa() {
    let Some(gpu) = gpu() else { return };
    let inner = |f: &Frame| f.region(20, 20, 108, 108);
    // Two quadrants that land on different cells of any 2×2 checker.
    let quadrants = |f: &Frame| {
        (
            mean(&f.region(22, 22, 56, 56)),
            mean(&f.region(72, 22, 106, 56)),
        )
    };

    for samples in [1, 4] {
        // Albedo: red/blue checkerboard on a white dielectric shows both colors.
        let albedo = textured_plane(
            &gpu,
            samples,
            vec![Texture2D::checkerboard(64, 2, 0xff0000, 0x0000ff)],
            |ids| StandardMaterial::dielectric_hex(0xffffff, 0.8).with_albedo_map(ids[0]),
        );
        let px = inner(&albedo);
        let (red, blue) = (
            fraction(&px, |p| dominant(p, 0, 40.0)),
            fraction(&px, |p| dominant(p, 2, 40.0)),
        );
        assert!(
            red > 0.2 && blue > 0.2,
            "{samples}x: albedo checker must show red and blue cells (red {red:.2}, blue {blue:.2})"
        );

        // Normal map: a wave normal map adds strong shading variation to a flat plane.
        let base = || StandardMaterial::dielectric_hex(0xb0b0b0, 0.6);
        let flat = textured_plane(&gpu, samples, Vec::new(), |_| base());
        let bumpy = textured_plane(
            &gpu,
            samples,
            vec![Texture2D::normal_wave(64, 3.0, 1.2)],
            |ids| base().with_normal_map(ids[0]),
        );
        let (flat_sd, bumpy_sd) = (luma_std_dev(&inner(&flat)), luma_std_dev(&inner(&bumpy)));
        assert!(
            bumpy_sd > flat_sd * 2.0 + 3.0,
            "{samples}x: normal map must add shading variation (flat σ {flat_sd:.2}, mapped σ \
             {bumpy_sd:.2})"
        );

        // Roughness map: glossy vs rough checker cells shade far more differently than the
        // view-dependent gradient across a uniform-roughness plane.
        let metal = || StandardMaterial::metal_hex(0xd0d0d0, 1.0);
        let uniform = textured_plane(&gpu, samples, Vec::new(), |_| metal());
        let checker = textured_plane(
            &gpu,
            samples,
            vec![Texture2D::roughness_checker(64, 2, 0.05, 1.0)],
            |ids| metal().with_roughness_map(ids[0]),
        );
        let (ua, ub) = quadrants(&uniform);
        let (ca, cb) = quadrants(&checker);
        let (uniform_diff, checker_diff) =
            ((luma(ua) - luma(ub)).abs(), (luma(ca) - luma(cb)).abs());
        assert!(
            checker_diff > uniform_diff * 2.0 + 8.0,
            "{samples}x: roughness map must vary specular response per cell (uniform Δ \
             {uniform_diff:.2}, mapped Δ {checker_diff:.2})"
        );

        // Emissive map: emissive = color × emissive_map × strength, so a white material whose
        // diffuse is blacked out by its albedo map glows green only in the map's green cells.
        let emissive = textured_plane(
            &gpu,
            samples,
            vec![
                Texture2D::solid_rgba8([0, 0, 0, 255], true),
                Texture2D::checkerboard(64, 2, 0x00ff00, 0x000000),
            ],
            |ids| {
                StandardMaterial::dielectric_hex(0xffffff, 0.9)
                    .with_albedo_map(ids[0])
                    .with_emissive(1.5)
                    .with_emissive_map(ids[1])
            },
        );
        let px = inner(&emissive);
        let glowing = fraction(&px, |p| dominant(p, 1, 40.0));
        let dark = fraction(&px, |p| luma(p) < 60.0);
        assert!(
            glowing > 0.2 && dark > 0.2,
            "{samples}x: emissive map must glow green only in its cells (green {glowing:.2}, \
             dark {dark:.2})"
        );
    }
}

// --- 4b. Sprites ------------------------------------------------------------------------------

const GRAZING_FRAME: (u32, u32) = (256, 144);

/// Renders a large floor tiled with a fine black-and-white checker, seen from just above it so the
/// far half of the frame minifies the texture heavily.
fn grazing_checker_floor(gpu: &GpuContext, checker: Texture2D) -> Frame {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 1.0));
    let id = scene.add_texture(checker);
    scene.add(Mesh::new(
        PlaneGeometry::new(60.0, 60.0),
        StandardMaterial::new([1.0, 1.0, 1.0], 0.0, 1.0)
            .with_map(id)
            .with_uv_scale(24.0, 24.0),
    ));
    let (w, h) = GRAZING_FRAME;
    let cam = PerspectiveCamera::new(0.9, w as f32 / h as f32, 0.1, 200.0)
        .look_at(Vec3::new(0.0, 1.2, 6.0), Vec3::new(0.0, 0.0, -6.0))
        .into_camera();
    // Contrast is measured between black and white as the material has them, so the frame skips the
    // display transform, which draws a diffuse white darker than the target's.
    render_frame_with(gpu, &scene, &cam, GRAZING_FRAME, 1, true)
}

#[test]
fn mipmaps_remove_grazing_angle_moire_and_anisotropy_keeps_the_floor_sharp() {
    let Some(gpu) = gpu() else { return };
    let checker = || Texture2D::checkerboard(256, 16, 0xffffff, 0x000000);
    // Luma contrast of three floor bands: far (just below the horizon, where one pixel covers many
    // checker cells), middle, and near (where a cell is several pixels wide).
    let far = |f: &Frame| luma_std_dev(&f.region(0, 64, 256, 80));
    let mid = |f: &Frame| luma_std_dev(&f.region(0, 84, 256, 100));
    let near = |f: &Frame| luma_std_dev(&f.region(0, 128, 256, 144));

    let single = grazing_checker_floor(&gpu, checker().with_generate_mipmaps(false));
    let mipped = grazing_checker_floor(&gpu, checker());
    let cpu_mipped = grazing_checker_floor(&gpu, checker().with_cpu_mipmaps());
    let anisotropic = grazing_checker_floor(&gpu, checker().with_anisotropy(16));

    // One mip level: undersampled cells flicker between black and white all the way to the horizon.
    assert!(
        far(&single) > 60.0,
        "a single-level checker should alias in the distance (std dev {})",
        far(&single)
    );
    // Default upload: the distant floor settles to flat gray while the near floor stays crisp.
    assert!(
        far(&mipped) < 6.0,
        "generated mipmaps must remove distant Moiré (std dev {} vs {} with one level)",
        far(&mipped),
        far(&single)
    );
    assert!(
        near(&mipped) > 70.0,
        "mipmaps must not blur the near floor (std dev {})",
        near(&mipped)
    );
    // A CPU-built chain is uploaded as-is and renders the same as the GPU-generated one.
    assert!(
        (far(&cpu_mipped) - far(&mipped)).abs() < 2.0
            && (mid(&cpu_mipped) - mid(&mipped)).abs() < 4.0,
        "precomputed and generated chains should agree ({} vs {} mid-floor)",
        mid(&cpu_mipped),
        mid(&mipped)
    );

    // Anisotropic filtering keeps more checker detail than trilinear filtering at grazing angles
    // without bringing the aliasing back. Adapters without support fall back to trilinear.
    let supported = gpu
        .adapter
        .get_downlevel_capabilities()
        .flags
        .contains(wgpu::DownlevelFlags::ANISOTROPIC_FILTERING);
    assert!(
        far(&anisotropic) < far(&single) * 0.5,
        "anisotropic filtering must stay alias-free (std dev {} vs {})",
        far(&anisotropic),
        far(&single)
    );
    if supported {
        assert!(
            mid(&anisotropic) > mid(&mipped) * 1.3,
            "16x anisotropy should resolve more mid-floor detail ({} vs {} trilinear)",
            mid(&anisotropic),
            mid(&mipped)
        );
    } else {
        assert!((mid(&anisotropic) - mid(&mipped)).abs() < 2.0);
    }
}

#[test]
fn sprites_render_textured_glow_and_solid_billboards_at_1x_and_4x_msaa() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (192_u32, 128_u32);
    let cam = PerspectiveCamera::new(0.8, w as f32 / h as f32, 0.1, 50.0)
        .look_at(Vec3::new(1.5, 1.2, 5.0), Vec3::ZERO)
        .into_camera();
    let view_inv = cam.view_matrix().inverse();
    let (right, up) = (view_inv.x_axis.truncate(), view_inv.y_axis.truncate());

    let glow_pos = Vec3::new(-1.0, 0.0, 0.0);
    let solid_pos = Vec3::new(1.2, 0.0, 0.0);
    let mut scene = Scene::new().with_background(0x000000);
    let glow = scene.add_texture(Texture2D::radial_glow(64, 0xffaa00, 1.5));
    scene.add_sprite(
        Sprite::new(Vec2::splat(1.6), [1.0, 1.0, 1.0, 1.0])
            .with_texture(glow)
            .with_position(glow_pos),
    );
    scene.add_sprite(Sprite::from_hex(0.8, 0.8, 0x00ff00, 1.0).with_position(solid_pos));

    for samples in [1, 4] {
        let frame = render_frame(&gpu, &scene, &cam, (w, h), samples);

        let core = frame.at(&cam, glow_pos, 1);
        assert!(
            core[0] > 170.0 && core[1] > 80.0 && core[1] < core[0] && core[2] < 70.0,
            "{samples}x: radial glow sprite core must be orange 0xffaa00, got {core:?}"
        );
        // Camera-plane corner at 80% of the half-size lies outside the glow's unit disc (alpha 0).
        let corner = frame.at(&cam, glow_pos + (right + up) * 0.8 * 0.8, 1);
        assert!(
            luma(corner) < 12.0,
            "{samples}x: radial glow must fade to transparent at its corners, got {corner:?}"
        );

        // Untextured sprite: solid green, filling its camera-facing quad.
        for p in [solid_pos, solid_pos + right * 0.3, solid_pos - up * 0.3] {
            let c = frame.at(&cam, p, 1);
            assert!(
                c[1] > 200.0 && c[0] < 50.0 && c[2] < 50.0,
                "{samples}x: solid sprite must cover its billboard quad in green at {p}, got {c:?}"
            );
        }
        let gap = frame.at(&cam, Vec3::new(0.1, 0.0, 0.0), 1);
        assert!(
            luma(gap) < 12.0,
            "{samples}x: between sprites must be background, got {gap:?}"
        );
    }
}

// --- 4c. LineSegments + wireframe materials ---------------------------------------------------

#[test]
fn line_segments_and_wireframe_materials_draw_edges_only_at_1x_and_4x_msaa() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (192_u32, 96_u32);
    // Orthographic, axis-aligned: the box back face projects exactly onto the front face.
    let cam = OrthographicCamera::new(1.5, w as f32 / h as f32, 0.1, 20.0)
        .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO)
        .into_camera();

    let wire_center = Vec3::new(1.5, -0.4, 0.6);
    let solid_center = Vec3::new(-1.5, -0.4, 0.6);
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.6));
    scene.add_lines(LineSegments::from_hex(
        &[[Vec3::new(-2.8, 0.9, 0.0), Vec3::new(2.8, 0.9, 0.0)]],
        0xff0000,
        1.0,
    ));
    scene.add(
        Mesh::new(
            BoxGeometry::cube(1.2),
            StandardMaterial::from_hex(0x00a0ff).with_wireframe(true),
        )
        .with_xyz(1.5, -0.4, 0.0),
    );
    scene.add(
        Mesh::new(BoxGeometry::cube(1.2), StandardMaterial::from_hex(0x00a0ff))
            .with_xyz(-1.5, -0.4, 0.0),
    );

    let is_red = |p: [f32; 3]| p[0] > 80.0 && dominant(p, 0, 50.0);
    let is_wire = |p: [f32; 3]| p[2] > 80.0 && p[2] > p[0] + 40.0;
    for samples in [1, 4] {
        let frame = render_frame(&gpu, &scene, &cam, (w, h), samples);

        // The red segment covers (nearly) every column it spans, within ±2 rows.
        let xs: Vec<f32> = (0..=52).map(|i| -2.6 + i as f32 * 0.1).collect();
        let hits = xs
            .iter()
            .filter(|&&x| {
                let s = frame.screen(&cam, Vec3::new(x, 0.9, 0.0));
                frame.window(s, 2).into_iter().any(is_red)
            })
            .count();
        assert!(
            hits * 10 >= xs.len() * 9,
            "{samples}x: red LineSegments must be visible along its span ({hits}/{})",
            xs.len()
        );

        // Wireframe box: the face interior (away from edges and diagonals) stays background,
        // while the identical solid box is filled at the same offset.
        let offset = Vec3::new(0.35, 0.0, 0.0);
        let hollow = frame.at(&cam, wire_center + offset, 1);
        let filled = frame.at(&cam, solid_center + offset, 1);
        assert!(
            luma(hollow) < 15.0,
            "{samples}x: wireframe box face interior must be hollow, got {hollow:?}"
        );
        assert!(
            luma(filled) > 25.0,
            "{samples}x: solid control box must be filled, got {filled:?}"
        );
        // ...and its right edge is drawn in the material color.
        let edge = frame.screen(&cam, wire_center + Vec3::new(0.6, 0.0, 0.0));
        assert!(
            frame.window(edge, 2).into_iter().any(is_wire),
            "{samples}x: wireframe edge must be drawn in the material's azure color"
        );
    }
}

// --- 4d. Points -------------------------------------------------------------------------------

#[test]
fn points_render_world_and_screen_sized_particles_at_1x_and_4x_msaa() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (160_u32, 96_u32);
    let cam = PerspectiveCamera::new(0.8, w as f32 / h as f32, 0.1, 50.0)
        .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO)
        .into_camera();

    let magenta = [
        Vec3::new(-1.5, 0.0, 0.0),
        Vec3::ZERO,
        Vec3::new(1.5, 0.0, 0.0),
    ];
    let green = Vec3::new(0.0, 1.0, 0.0);
    let mut scene = Scene::new().with_background(0x000000);
    scene.add_points(Points::new(
        magenta.to_vec(),
        PointsMaterial::from_hex(0xff00ff, 0.5),
    ));
    scene.add_points(Points::new(
        vec![green],
        PointsMaterial::from_hex(0x00ff00, 14.0).with_size_attenuation(false),
    ));

    for samples in [1, 4] {
        let frame = render_frame(&gpu, &scene, &cam, (w, h), samples);
        for p in magenta {
            let c = frame.at(&cam, p, 1);
            assert!(
                c[0] > 150.0 && c[2] > 150.0 && c[1] < 70.0,
                "{samples}x: world-sized magenta point at {p} must be visible, got {c:?}"
            );
        }
        let g = frame.at(&cam, green, 1);
        assert!(
            g[1] > 150.0 && g[0] < 60.0 && g[2] < 60.0,
            "{samples}x: screen-sized green point must be visible, got {g:?}"
        );
        let gap = frame.at(&cam, Vec3::new(0.75, 0.0, 0.0), 1);
        assert!(
            luma(gap) < 12.0,
            "{samples}x: space between particles must be background, got {gap:?}"
        );
    }
}

// --- 4e. Cylinder / Cone / Torus / Capsule ----------------------------------------------------

#[test]
fn cylinder_cone_torus_capsule_render_with_open_torus_hole_at_1x_and_4x_msaa() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (256_u32, 96_u32);
    let cam = PerspectiveCamera::new(0.6, w as f32 / h as f32, 0.1, 50.0)
        .look_at(Vec3::new(0.0, 0.5, 7.0), Vec3::ZERO)
        .into_camera();

    let torus = Vec3::new(-2.4, 0.0, 0.0);
    let cylinder = Vec3::new(-0.8, 0.0, 0.0);
    let cone = Vec3::new(0.8, 0.0, 0.0);
    let capsule = Vec3::new(2.4, 0.0, 0.0);
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.5));
    // Torus lies in the XY plane with its hole along Z, facing the camera.
    scene.add(
        Mesh::new(
            TorusGeometry::new(0.8, 0.25, 32, 48),
            StandardMaterial::emissive_hex(0xff2020, 0.8),
        )
        .with_position(torus),
    );
    scene.add(
        Mesh::new(
            CylinderGeometry::uniform(0.45, 1.3, 32),
            StandardMaterial::emissive_hex(0x20ff20, 0.8),
        )
        .with_position(cylinder),
    );
    scene.add(
        Mesh::new(
            ConeGeometry::new(0.55, 1.3, 32),
            StandardMaterial::emissive_hex(0x3040ff, 0.8),
        )
        .with_position(cone),
    );
    scene.add(
        Mesh::new(
            CapsuleGeometry::new(0.4, 0.8, 8, 24),
            StandardMaterial::emissive_hex(0xffd020, 0.8),
        )
        .with_position(capsule),
    );

    for samples in [1, 4] {
        let frame = render_frame(&gpu, &scene, &cam, (w, h), samples);

        let hole = frame.at(&cam, torus, 1);
        assert!(
            luma(hole) < 15.0,
            "{samples}x: torus center hole must show the background, got {hole:?}"
        );
        for ring in [
            torus + Vec3::new(0.8, 0.0, 0.0),
            torus + Vec3::new(0.0, 0.8, 0.0),
        ] {
            let c = frame.at(&cam, ring, 1);
            assert!(
                dominant(c, 0, 30.0),
                "{samples}x: torus ring at {ring} must be red, got {c:?}"
            );
        }

        let cyl = frame.at(&cam, cylinder, 1);
        assert!(
            dominant(cyl, 1, 30.0),
            "{samples}x: cylinder must be green, got {cyl:?}"
        );

        let cone_body = frame.at(&cam, cone + Vec3::new(0.0, -0.2, 0.0), 1);
        assert!(
            dominant(cone_body, 2, 30.0),
            "{samples}x: cone must be blue, got {cone_body:?}"
        );
        let above_apex = frame.at(&cam, cone + Vec3::new(0.0, 0.95, 0.0), 1);
        assert!(
            luma(above_apex) < 15.0,
            "{samples}x: space above the cone apex must be background, got {above_apex:?}"
        );

        for p in [capsule, capsule + Vec3::new(0.0, 0.6, 0.0)] {
            let c = frame.at(&cam, p, 1);
            assert!(
                c[0] > c[2] + 50.0 && c[1] > c[2] + 50.0,
                "{samples}x: capsule shaft and cap at {p} must be yellow, got {c:?}"
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Tier-2 End-to-End GPU Pixel Tests: Animated GLB + Skinning + PostFX + Culling + LOD
// ---------------------------------------------------------------------------------------------

#[test]
fn tier2_imported_glb_animated_skinned_morphed_mesh_casts_live_shadows() {
    use relic_core::glam::Mat4;
    use relic_core::{
        AnimationMixer, GlbBuilder, ImportedAnimation, ImportedAnimationChannel,
        ImportedChannelProperty, ImportedInterpolation, ImportedMorphTarget, ImportedNode,
        ImportedSkin, parse_glb,
    };

    let Some(gpu) = gpu() else { return };
    let (w, h) = (224_u32, 144_u32);

    // Build a 2-bone articulated bar (height 2.0 along +Y, centered at (0, 1.0, 0)) with a
    // bind-space tip-extension morph target, serialized into an in-memory binary .glb container.
    let mut bar = box_mesh(Vec3::new(0.45, 2.0, 0.45));
    for v in &mut bar.vertices {
        v.pos[1] += 1.0;
    }
    let mut skin_joints = Vec::with_capacity(bar.vertices.len());
    let mut skin_weights = Vec::with_capacity(bar.vertices.len());
    let mut morph_deltas = Vec::with_capacity(bar.vertices.len());
    for v in &bar.vertices {
        if v.pos[1] >= 1.0 {
            skin_joints.push([1, 0, 0, 0]);
            skin_weights.push([1.0, 0.0, 0.0, 0.0]);
            morph_deltas.push([0.0, 0.55, 0.0]);
        } else {
            skin_joints.push([0, 0, 0, 0]);
            skin_weights.push([1.0, 0.0, 0.0, 0.0]);
            morph_deltas.push([0.0, 0.0, 0.0]);
        }
    }

    let mut builder = GlbBuilder::new();
    let mat_idx = builder.add_standard_material(
        "arm_gold",
        &StandardMaterial::emissive_hex(0xffb830, 0.35).with_roughness(0.25),
    );
    let mesh_idx = builder.add_skinned_mesh(
        "kinetic_arm",
        bar,
        Some(mat_idx),
        skin_joints,
        skin_weights,
        vec![ImportedMorphTarget::new("extend_tip", morph_deltas)],
        vec![0.0],
    );
    let elbow_idx = builder.add_node(ImportedNode::new(
        "elbow",
        Transform::from_xyz(0.0, 1.0, 0.0),
    ));
    let base_idx = builder
        .add_node(ImportedNode::new("base", Transform::IDENTITY).with_children(vec![elbow_idx]));
    let arm_node_idx = builder.add_node(
        ImportedNode::new("arm_mesh", Transform::IDENTITY)
            .with_mesh(mesh_idx)
            .with_skin(0),
    );
    builder.set_root_nodes(vec![base_idx, arm_node_idx]);
    builder.add_skin(ImportedSkin::new(
        "arm_skin",
        vec![base_idx, elbow_idx],
        vec![
            Mat4::IDENTITY,
            Mat4::from_translation(Vec3::new(0.0, -1.0, 0.0)),
        ],
    ));

    let q0 = Quat::IDENTITY;
    let q_bend = Quat::from_rotation_z(-FRAC_PI_2);
    builder.add_animation(ImportedAnimation::new(
        "bend_over_floor",
        vec![
            ImportedAnimationChannel::new(
                elbow_idx,
                ImportedChannelProperty::Rotation,
                ImportedInterpolation::Linear,
                vec![0.0, 0.5],
                vec![
                    q0.x, q0.y, q0.z, q0.w, q_bend.x, q_bend.y, q_bend.z, q_bend.w,
                ],
            ),
            ImportedAnimationChannel::new(
                arm_node_idx,
                ImportedChannelProperty::MorphWeights,
                ImportedInterpolation::Linear,
                vec![0.0, 0.5],
                vec![0.0, 1.0],
            ),
        ],
    ));

    let glb = builder.build();
    let asset = parse_glb(&glb).expect("parse rigged GLB");

    let mut scene = Scene::new()
        .with_background(0x05060a)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.14))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(0.0, 1.0, 0.08), 1.45)
                .with_cast_shadow(true)
                .with_shadow_extent(4.5),
        );
    scene.add_mesh(Mesh::new(
        PlaneGeometry::new(10.0, 10.0),
        StandardMaterial::dielectric_hex(0x9a9ea8, 0.85),
    ));

    let mut mixer = AnimationMixer::new();
    let inst = asset.instantiate_animated_into(&mut scene, &mut mixer);
    assert_eq!(inst.skinned_nodes.len(), 1);

    let cam = PerspectiveCamera::new(0.62, w as f32 / h as f32, 0.1, 40.0)
        .look_at(Vec3::new(0.55, 2.35, 4.8), Vec3::new(0.55, 0.65, 0.0))
        .into_camera();

    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);

    // Frame A: bind pose (arm stands straight up at x = 0).
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    let stats_bind = renderer.stats();
    assert_eq!(stats_bind.shadow_tiles, 1);
    assert_eq!(stats_bind.instances, 2);
    let frame_bind = Frame {
        w,
        h,
        rgba: target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("bind readback"),
    };

    // Advance AnimationMixer to t = 0.5s (`play_once` clamps cleanly at the end of the 0.5s clip
    // rather than wrapping `0.5 % 0.5 -> 0.0` in `LoopMode::Loop`): elbow bends -90 deg over +X
    // and morph target extends tip to x = 1.55!
    mixer.play_once(inst.clips[0]);
    mixer.update(0.5, &mut scene);

    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    let frame_posed = Frame {
        w,
        h,
        rgba: target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("posed readback"),
    };

    // 1. Deformed morphed tip at (1.32, 1.0, 0.22) is now occupied by the golden skinned arm!
    let tip_world = Vec3::new(1.32, 1.0, 0.22);
    let tip_before = frame_bind.at(&cam, tip_world, 1);
    let tip_after = frame_posed.at(&cam, tip_world, 1);
    assert!(
        tip_after[0] > tip_after[2] + 80.0 && (tip_before[0] - tip_before[2]).abs() < 25.0,
        "animated + morphed GLB arm tip must transition from neutral floor to warm gold at {tip_world}: before={tip_before:?}, after={tip_after:?}"
    );

    // 2. Floor point beneath the bent horizontal arm (1.05, 0.0, -0.08) now receives a live PCF shadow!
    let floor_under_arm = Vec3::new(1.05, 0.0, -0.08);
    let floor_before = luma(frame_bind.at(&cam, floor_under_arm, 2));
    let floor_after = luma(frame_posed.at(&cam, floor_under_arm, 2));
    assert!(
        floor_after + 18.0 < floor_before,
        "bent SkinnedMesh must cast a live PCF shadow onto floor: unshadowed={floor_before:.1}, shadowed={floor_after:.1}"
    );
}

#[test]
fn tier2_renderer_composer_and_embedded_viewport_postfx_bloom_ssao_tonemap_fxaa() {
    use relic_render::{BloomConfig, EffectComposer, PostProcessConfig, SsaoConfig, ToneMapping};

    let Some(gpu) = gpu() else { return };
    let (w, h) = (192_u32, 128_u32);
    let out_formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let output = OffscreenTarget::new(&gpu.device, w, h, out_formats);
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let mut composer = EffectComposer::default_hdr(&gpu.device, w, h);

    // 1. HDR Bloom halo + ACES vs AgX highlight desaturation.
    let mut glow_scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.05));
    glow_scene.add_mesh(Mesh::new(
        SphereGeometry::new(0.45, 32),
        StandardMaterial::emissive_hex(0xff2810, 6.5),
    ));
    let glow_cam = PerspectiveCamera::new(0.6, w as f32 / h as f32, 0.1, 30.0)
        .look_at(Vec3::new(0.0, 0.0, 3.6), Vec3::ZERO)
        .into_camera();

    composer.set_config(PostProcessConfig::new().without_bloom().without_ssao());
    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &glow_scene,
        &glow_cam,
        &output,
    );
    let no_bloom = Frame {
        w,
        h,
        rgba: output.read_rgba(&gpu.device, &gpu.queue).expect("no_bloom"),
    };

    composer.set_config(
        PostProcessConfig::new().without_ssao().with_bloom(
            BloomConfig::default()
                .with_threshold(0.7)
                .with_intensity(0.95),
        ),
    );
    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &glow_scene,
        &glow_cam,
        &output,
    );
    let with_bloom = Frame {
        w,
        h,
        rgba: output
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("with_bloom"),
    };

    // Sample outside the sphere silhouette (x = 0.62 > r = 0.45): Bloom halo illuminates background!
    let halo_pt = Vec3::new(0.62, 0.0, 0.0);
    let halo_off = luma(no_bloom.at(&glow_cam, halo_pt, 2));
    let halo_on = luma(with_bloom.at(&glow_cam, halo_pt, 2));
    assert!(
        halo_on > halo_off + 12.0,
        "HDR Bloom must produce a glowing halo outside emitter silhouette: off={halo_off:.1}, on={halo_on:.1}"
    );

    // ACES vs AgX on intense saturated red HDR core: AgX desaturates bright highlights more smoothly
    // (lifting green/blue channels relative to ACES).
    composer.set_config(
        PostProcessConfig::new()
            .without_bloom()
            .without_ssao()
            .with_tone_mapping(ToneMapping::Aces),
    );
    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &glow_scene,
        &glow_cam,
        &output,
    );
    let aces_px = Frame {
        w,
        h,
        rgba: output.read_rgba(&gpu.device, &gpu.queue).expect("aces"),
    }
    .at(&glow_cam, Vec3::ZERO, 2);

    composer.set_config(
        PostProcessConfig::new()
            .without_bloom()
            .without_ssao()
            .with_tone_mapping(ToneMapping::AgX),
    );
    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &glow_scene,
        &glow_cam,
        &output,
    );
    let agx_px = Frame {
        w,
        h,
        rgba: output.read_rgba(&gpu.device, &gpu.queue).expect("agx"),
    }
    .at(&glow_cam, Vec3::ZERO, 2);
    assert!(
        (aces_px[1] - agx_px[1]).abs() > 8.0 || (aces_px[2] - agx_px[2]).abs() > 8.0,
        "ACES and AgX tone mapping must produce distinct highlight chroma: aces={aces_px:?}, agx={agx_px:?}"
    );

    // 2. SSAO concave 90-degree architectural crease darkening.
    let mut crease_scene = Scene::new()
        .with_background(0x101218)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.95))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0))
        .with_environment_intensity(0.0)
        .with_box_bevel(0.0);
    let matte = StandardMaterial::dielectric_hex(0xd8dce4, 1.0).with_rim(0.0);
    // Horizontal floor slab + vertical back wall meeting along the concave crease (y = 0, z = 0).
    crease_scene
        .add_mesh(Mesh::new(BoxGeometry::new(6.0, 0.4, 6.0), matte).with_xyz(0.0, -0.2, 1.5));
    crease_scene
        .add_mesh(Mesh::new(BoxGeometry::new(6.0, 4.0, 0.4), matte).with_xyz(0.0, 1.8, -0.2));
    let crease_cam = PerspectiveCamera::new(0.65, w as f32 / h as f32, 0.1, 25.0)
        .look_at(Vec3::new(0.0, 1.7, 3.6), Vec3::new(0.0, 0.35, 0.0))
        .into_camera();

    composer.set_config(PostProcessConfig::new().without_bloom().without_ssao());
    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &crease_scene,
        &crease_cam,
        &output,
    );
    let no_ssao = Frame {
        w,
        h,
        rgba: output.read_rgba(&gpu.device, &gpu.queue).expect("no_ssao"),
    };

    composer.set_config(
        PostProcessConfig::new()
            .without_bloom()
            .with_ssao(SsaoConfig::default().with_radius(0.75).with_intensity(1.85)),
    );
    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &crease_scene,
        &crease_cam,
        &output,
    );
    let with_ssao = Frame {
        w,
        h,
        rgba: output
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("with_ssao"),
    };
    let crease_pt = Vec3::new(0.0, 0.06, 0.06);
    let crease_luma_off = luma(no_ssao.at(&crease_cam, crease_pt, 2));
    let crease_luma_on = luma(with_ssao.at(&crease_cam, crease_pt, 2));
    assert!(
        crease_luma_on + 10.0 < crease_luma_off,
        "SSAO must darken 90-degree concave step crease: off={crease_luma_off:.1}, on={crease_luma_on:.1}"
    );

    // 3. FXAA 3.11 edge smoothing on a 1x-sampled tilted high-contrast bar + EmbeddedViewport PostFX blit.
    let mut diag_scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 1.0));
    diag_scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(0.45, 3.4, 0.2),
            StandardMaterial::emissive_hex(0xffffff, 2.2),
        )
        .with_rotation(Quat::from_rotation_z(0.42)),
    );
    let mut composer_1x = EffectComposer::new(&gpu.device, w, h, 1);
    composer_1x.set_config(
        PostProcessConfig::new()
            .without_bloom()
            .without_ssao()
            .without_fxaa(),
    );
    renderer.render_with_composer(
        &mut composer_1x,
        &gpu.device,
        &gpu.queue,
        &diag_scene,
        &glow_cam,
        &output,
    );
    let raw_1x = output.read_rgba(&gpu.device, &gpu.queue).expect("raw_1x");

    composer_1x.set_config(
        PostProcessConfig::new()
            .without_bloom()
            .without_ssao()
            .with_fxaa(true),
    );
    renderer.render_with_composer(
        &mut composer_1x,
        &gpu.device,
        &gpu.queue,
        &diag_scene,
        &glow_cam,
        &output,
    );
    let fxaa_1x = output.read_rgba(&gpu.device, &gpu.queue).expect("fxaa_1x");

    let count_mid_grays = |rgba: &[u8]| {
        rgba.as_chunks::<4>()
            .0
            .iter()
            .filter(|px| (24..=230).contains(&px[0]))
            .count()
    };
    assert!(
        count_mid_grays(&fxaa_1x) > count_mid_grays(&raw_1x) + 25,
        "FXAA must smooth jagged 1x diagonal edges with intermediate anti-aliased pixels (raw={}, fxaa={})",
        count_mid_grays(&raw_1x),
        count_mid_grays(&fxaa_1x),
    );

    // 4. EmbeddedViewport zero-copy PostFX pipeline.
    let mut viewport = EmbeddedViewport::new(&gpu.device);
    viewport.set_post_processing(Some(
        PostProcessConfig::new().without_ssao().with_bloom(
            BloomConfig::default()
                .with_threshold(0.7)
                .with_intensity(0.95),
        ),
    ));
    assert!(viewport.post_processing().is_some());
    viewport.post_processing_mut().expect("postfx").exposure = 1.15;

    let mut enc = gpu.device.create_command_encoder(&Default::default());
    viewport.encode_frame(
        &gpu.device,
        &gpu.queue,
        &mut enc,
        &glow_scene,
        &glow_cam,
        w,
        h,
        output.formats().color,
    );
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("vp-postfx-blit"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: output.resolve_view(),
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
        });
        assert!(viewport.blit(
            &gpu.queue,
            &mut pass,
            [0.0, 0.0, w as f32, h as f32],
            [w as f32, h as f32],
            output.formats().color,
            false,
        ));
    }
    gpu.queue.submit([enc.finish()]);
    let vp_frame = Frame {
        w,
        h,
        rgba: output
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("vp_postfx"),
    };
    assert_eq!(viewport.stats().instances, 1);
    assert!(
        luma(vp_frame.at(&glow_cam, halo_pt, 2)) > halo_off + 12.0,
        "EmbeddedViewport with PostProcessConfig must blit HDR Bloom halo cleanly"
    );
}

#[test]
fn tier2_frustum_culling_preserves_offcamera_shadows_and_lod_switches_by_distance() {
    use relic_core::Lod;

    let Some(gpu) = gpu() else { return };
    let (w, h) = (192_u32, 128_u32);
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);

    // Part A: Camera looks forward at visible floor around z = -1.0 from eye = (0, 1.5, 4.0).
    // 4 meshes sit behind the camera (z = +14.0), AND an elevated shadow-casting awning sits high
    // above the camera's top frustum plane at (0.0, 4.8, -0.2) — completely outside the camera
    // frustum, yet casting a directional sun shadow straight down onto (0.0, 0.0, -1.16) on screen!
    let build_cull_scene = |offcamera_casts_shadow: bool| {
        let mut scene = Scene::new()
            .with_background(0x05060a)
            .with_environment_intensity(0.2)
            .with_studio_fill_intensity(0.2)
            .with_ambient_light(AmbientLight::new(0xffffff, 0.10))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(0.0, 1.0, 0.2), 1.6)
                    .with_cast_shadow(true)
                    .with_shadow_extent(7.0),
            );
        scene.add_mesh(Mesh::new(
            PlaneGeometry::new(12.0, 12.0),
            StandardMaterial::dielectric_hex(0x9ca0aa, 0.88),
        ));
        for i in 0..4 {
            scene.add_mesh(
                Mesh::new(BoxGeometry::cube(0.8), StandardMaterial::gold()).with_xyz(
                    (i as f32 - 1.5) * 2.0,
                    1.0,
                    14.0,
                ),
            );
        }
        // Overhead off-camera shadow caster (outside top camera frustum plane!).
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(1.8, 0.3, 1.8),
                StandardMaterial::obsidian(),
            )
            .with_xyz(0.0, 4.8, -0.2)
            .with_cast_shadow(offcamera_casts_shadow),
        );
        scene
    };

    let cull_cam = PerspectiveCamera::new(0.55, w as f32 / h as f32, 0.1, 50.0)
        .look_at(Vec3::new(0.0, 1.35, 4.2), Vec3::new(0.0, 0.0, -1.2))
        .into_camera();

    let scene_with_caster = build_cull_scene(true);
    renderer.render(
        &gpu.device,
        &gpu.queue,
        &scene_with_caster,
        &cull_cam,
        &target,
    );
    let stats_cull = renderer.stats();
    assert_eq!(
        stats_cull.culled_meshes, 5,
        "4 behind-camera boxes + 1 overhead off-camera shadow caster must all be camera-frustum culled"
    );
    assert_eq!(
        stats_cull.instances, 1,
        "only the visible floor plane should be drawn in the camera pass"
    );
    let shadowed_frame = Frame {
        w,
        h,
        rgba: target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("shadowed_cull"),
    };

    let scene_no_caster = build_cull_scene(false);
    renderer.render(
        &gpu.device,
        &gpu.queue,
        &scene_no_caster,
        &cull_cam,
        &target,
    );
    let lit_frame = Frame {
        w,
        h,
        rgba: target.read_rgba(&gpu.device, &gpu.queue).expect("lit_cull"),
    };

    let shadow_spot = Vec3::new(0.0, 0.0, -1.16);
    let luma_with_offcamera_caster = luma(shadowed_frame.at(&cull_cam, shadow_spot, 2));
    let luma_without_caster = luma(lit_frame.at(&cull_cam, shadow_spot, 2));
    assert!(
        luma_with_offcamera_caster + 20.0 < luma_without_caster,
        "off-camera shadow caster must still cast shadow into view: with_caster={luma_with_offcamera_caster:.1}, without={luma_without_caster:.1}"
    );

    // Part B: 3-tier discrete distance LOD switching reduces rendered triangle count with distance.
    let mut lod_scene = Scene::new()
        .with_background(0x05060a)
        .with_directional_light(
            DirectionalLight::new(Vec3::new(0.3, 0.9, 0.5), 1.2).with_cast_shadow(false),
        );
    lod_scene.add_lod(
        Lod::new(StandardMaterial::gold())
            .add_level(0.0, TorusGeometry::new(0.9, 0.28, 36, 64))
            .add_level(8.0, TorusGeometry::new(0.9, 0.28, 14, 24))
            .add_level(18.0, BoxGeometry::cube(1.4)),
    );

    let cam_at = |dist: f32| {
        PerspectiveCamera::new(0.6, w as f32 / h as f32, 0.1, 80.0)
            .look_at(Vec3::new(0.0, 0.4, dist), Vec3::ZERO)
            .into_camera()
    };

    renderer.render(&gpu.device, &gpu.queue, &lod_scene, &cam_at(4.0), &target);
    let stats_close = renderer.stats();
    renderer.render(&gpu.device, &gpu.queue, &lod_scene, &cam_at(12.0), &target);
    let stats_mid = renderer.stats();
    renderer.render(&gpu.device, &gpu.queue, &lod_scene, &cam_at(24.0), &target);
    let stats_far = renderer.stats();

    assert_eq!(stats_close.active_lods, 1);
    assert_eq!(stats_mid.active_lods, 1);
    assert_eq!(stats_far.active_lods, 1);
    assert!(
        stats_close.triangles > stats_mid.triangles && stats_mid.triangles > stats_far.triangles,
        "LOD triangle count must step down across [close={}, mid={}, far={}]",
        stats_close.triangles,
        stats_mid.triangles,
        stats_far.triangles,
    );
}

#[test]
fn tier3_ibl_skybox_refraction_clearcoat_and_alpha_cutout_shadows_render_at_1x_and_4x_msaa() {
    use relic_core::{
        EnvironmentConfig, EnvironmentMap, PhysicalMaterial, TextureFilter, TextureWrap,
    };

    let Some(gpu) = gpu() else { return };
    let (w, h) = (192_u32, 128_u32);

    // 1. IBL `EnvironmentMap::sunset_sky` + skybox (`blur = 0.0` vs `0.8`) + `PhysicalMaterial::clearcoat_paint`.
    let sun_dir = Vec3::new(0.0, 0.04, -1.0).normalize();
    let sunset = EnvironmentMap::sunset_sky(64, 32, sun_dir);
    let formats_4x = TargetFormats::default();
    let target_4x = OffscreenTarget::new(&gpu.device, w, h, formats_4x);
    let mut renderer = Renderer::new(&gpu.device, formats_4x);

    let sky_cam = PerspectiveCamera::new(0.85, target_4x.aspect(), 0.1, 80.0)
        .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::new(0.0, 0.0, 0.0))
        .into_camera();

    let mut sharp_sky_scene = Scene::new()
        .with_background(0x000000)
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0))
        .with_ambient_light(AmbientLight::new(0x000000, 0.0))
        .with_environment(EnvironmentConfig::new(sunset.clone()).with_background_blur(0.0));
    renderer.render(
        &gpu.device,
        &gpu.queue,
        &sharp_sky_scene,
        &sky_cam,
        &target_4x,
    );
    assert_eq!(
        renderer.ibl_cache().len(),
        1,
        "sunset_sky IBL cubemaps must be cached in O(1) by content_id"
    );
    let sharp_sky = Frame {
        w,
        h,
        rgba: target_4x
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("sharp_sky"),
    };

    sharp_sky_scene.set_environment(Some(
        EnvironmentConfig::new(sunset.clone()).with_background_blur(0.8),
    ));
    renderer.render(
        &gpu.device,
        &gpu.queue,
        &sharp_sky_scene,
        &sky_cam,
        &target_4x,
    );
    assert_eq!(
        renderer.ibl_cache().len(),
        1,
        "reusing same EnvironmentMap must hit O(1) IblCache without rebaking"
    );
    let blurred_sky = Frame {
        w,
        h,
        rgba: target_4x
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("blurred_sky"),
    };

    // Center-top looks toward the blazing HDR solar disc; bottom looks toward dark nadir bounce.
    let solar_sharp = luma(sharp_sky.at(&sky_cam, sun_dir * 10.0, 1));
    let nadir_sharp = luma(sharp_sky.rgb(i64::from(w / 2), i64::from(h - 8)));
    assert!(
        solar_sharp > 210.0 && solar_sharp > nadir_sharp + 70.0,
        "sharp sunset skybox must render bright solar disc above horizon (solar={solar_sharp:.1}, nadir={nadir_sharp:.1})"
    );
    let sharp_contrast =
        (solar_sharp - luma(sharp_sky.rgb(i64::from(w / 2), i64::from(h - 22)))).abs();
    let blurred_contrast = (luma(blurred_sky.at(&sky_cam, sun_dir * 10.0, 1))
        - luma(blurred_sky.rgb(i64::from(w / 2), i64::from(h - 22))))
    .abs();
    assert!(
        blurred_contrast < sharp_contrast,
        "skybox blur=0.8 must soften solar-to-ground gradient (sharp={sharp_contrast:.1}, blurred={blurred_contrast:.1})"
    );

    // Pure IBL reflection + `PhysicalMaterial::clearcoat_paint` (zero analytic lights!).
    let mut cc_scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0x000000, 0.0))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0))
        .with_environment(EnvironmentMap::studio_softbox(64, 32));
    cc_scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.85, 48),
            StandardMaterial::dielectric_hex(0x162447, 0.65),
        )
        .with_xyz(-1.15, 0.0, 0.0),
    );
    cc_scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.85, 48),
            PhysicalMaterial::clearcoat_paint(0x162447, 0.65, 0.04),
        )
        .with_xyz(1.15, 0.0, 0.0),
    );
    let cc_cam = PerspectiveCamera::new(0.65, target_4x.aspect(), 0.1, 60.0)
        .look_at(Vec3::new(0.0, 0.4, 4.4), Vec3::ZERO)
        .into_camera();
    renderer.render(&gpu.device, &gpu.queue, &cc_scene, &cc_cam, &target_4x);
    let cc_frame = Frame {
        w,
        h,
        rgba: target_4x
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("clearcoat_ibl"),
    };
    let matte_peak = cc_frame
        .window(cc_frame.screen(&cc_cam, Vec3::new(-1.15, 0.35, 0.75)), 8)
        .into_iter()
        .map(luma)
        .fold(0.0_f32, f32::max);
    let coat_peak = cc_frame
        .window(cc_frame.screen(&cc_cam, Vec3::new(1.15, 0.35, 0.75)), 8)
        .into_iter()
        .map(luma)
        .fold(0.0_f32, f32::max);
    assert!(
        coat_peak > matte_peak + 15.0,
        "clearcoat_paint must add a glossy IBL specular lobe over rough base paint (coat={coat_peak:.1}, matte={matte_peak:.1})"
    );

    // 2. 2-pass screen-space refractive transmission (`PhysicalMaterial::refractive_glass`) at 1× and 4× MSAA.
    for samples in [1_u32, 4_u32] {
        let formats = TargetFormats {
            samples,
            ..TargetFormats::default()
        };
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let mut refr_renderer = Renderer::new(&gpu.device, formats);
        let refr_cam = PerspectiveCamera::new(0.60, target.aspect(), 0.1, 60.0)
            .look_at(Vec3::new(0.0, 0.0, 3.4), Vec3::ZERO)
            .into_camera();

        let build_refr_scene = |ior: f32| {
            let mut s = Scene::new()
                .with_background(0x050608)
                .with_ambient_light(AmbientLight::new(0xffffff, 0.05))
                .with_directional_light(DirectionalLight::new(Vec3::new(0.2, 0.8, 0.6), 0.35));
            // Left backdrop (`x < 0`): vivid unlit crimson (`emissive = 2.0`); right (`x > 0`): vivid electric cyan.
            s.add_mesh(
                Mesh::new(
                    BoxGeometry::new(3.0, 3.0, 0.2),
                    StandardMaterial::emissive_hex(0xff1428, 1.8),
                )
                .with_xyz(-1.5, 0.0, -2.0),
            );
            s.add_mesh(
                Mesh::new(
                    BoxGeometry::new(3.0, 3.0, 0.2),
                    StandardMaterial::emissive_hex(0x00e5ff, 1.8),
                )
                .with_xyz(1.5, 0.0, -2.0),
            );
            s.add_mesh(Mesh::new(
                SphereGeometry::new(0.85, 48),
                PhysicalMaterial::refractive_glass(0xffffff, ior, 0.04)
                    .with_thickness(2.8)
                    .with_clearcoat(0.0, 0.08)
                    .with_rim(0.0),
            ));
            s
        };

        // At (+0.34, 0.0, 0.78) on the right side of the glass sphere:
        // - `ior = 1.0` passes straight through to the right-hand cyan wall (`B >> R`).
        // - `ior = 2.0` bends inward across `x = 0` to sample the left-hand crimson wall (`R >> B`).
        let no_bend = build_refr_scene(1.0);
        refr_renderer.render(&gpu.device, &gpu.queue, &no_bend, &refr_cam, &target);
        let frame_ior1 = Frame {
            w,
            h,
            rgba: target
                .read_rgba(&gpu.device, &gpu.queue)
                .expect("ior1 readback"),
        };

        let bent = build_refr_scene(2.0);
        refr_renderer.render(&gpu.device, &gpu.queue, &bent, &refr_cam, &target);
        let frame_ior2 = Frame {
            w,
            h,
            rgba: target
                .read_rgba(&gpu.device, &gpu.queue)
                .expect("ior2 readback"),
        };

        let probe = Vec3::new(0.34, 0.0, 0.78);
        let px_ior1 = frame_ior1.at(&refr_cam, probe, 1);
        let px_ior2 = frame_ior2.at(&refr_cam, probe, 1);
        assert!(
            px_ior1[2] > px_ior1[0] + 60.0,
            "{samples}x MSAA ior=1.0 must transmit right-hand cyan wall, got {px_ior1:?}"
        );
        assert!(
            px_ior2[0] > px_ior2[2] + 60.0,
            "{samples}x MSAA ior=2.0 convex glass sphere must refract across x=0 into crimson wall, got {px_ior2:?}"
        );
    }

    // 3. `alpha_cutoff` cutout surface & `draw_shadow_cutout` shadow casting!
    let mut cutout_scene = Scene::new()
        .with_background(0x05060a)
        .with_environment_intensity(0.0)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.08))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(0.0, 1.0, 0.12), 1.8)
                .with_cast_shadow(true)
                .with_shadow_extent(5.0),
        );
    // White receiver floor at `y = 0`.
    cutout_scene.add_mesh(Mesh::new(
        PlaneGeometry::new(8.0, 8.0),
        StandardMaterial::dielectric_hex(0xe5e7eb, 0.85),
    ));
    // 2×1 RGBA8 mask: left texel (`x < 0`) opaque gold (`alpha = 255`), right texel (`x > 0`) hole (`alpha = 0`).
    let mask_tex = cutout_scene.add_texture(
        Texture2D::from_rgba8(2, 1, vec![230, 180, 60, 255, 230, 180, 60, 0])
            .with_filter(TextureFilter::Nearest)
            .with_wrap(TextureWrap::ClampToEdge),
    );
    cutout_scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(3.2, 2.4),
            StandardMaterial::gold()
                .with_albedo_map(mask_tex)
                .with_alpha_cutoff(0.5)
                .with_double_sided(true),
        )
        .with_xyz(0.0, 1.8, 0.0),
    );
    let cutout_cam = PerspectiveCamera::new(0.65, target_4x.aspect(), 0.1, 50.0)
        .look_at(Vec3::new(0.0, 1.1, 4.6), Vec3::new(0.0, 0.2, 0.0))
        .into_camera();
    renderer.render(
        &gpu.device,
        &gpu.queue,
        &cutout_scene,
        &cutout_cam,
        &target_4x,
    );
    let cutout_frame = Frame {
        w,
        h,
        rgba: target_4x
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("cutout_shadow"),
    };
    let floor_under_solid = luma(cutout_frame.at(&cutout_cam, Vec3::new(-0.85, 0.0, -0.22), 2));
    let floor_under_hole = luma(cutout_frame.at(&cutout_cam, Vec3::new(0.85, 0.0, -0.22), 2));
    assert!(
        floor_under_hole > floor_under_solid + 35.0,
        "alpha_cutoff hole must transmit sunlight onto floor via draw_shadow_cutout (hole={floor_under_hole:.1}, solid={floor_under_solid:.1})"
    );
}

#[test]
fn tier3_csm_directional_point_omnidirectional_shadows_and_selection_outlines_render() {
    use relic_render::{EffectComposer, OutlineConfig, PostProcessConfig};

    let Some(gpu) = gpu() else { return };
    let (w, h) = (192_u32, 128_u32);
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);

    // 1. 3-cascade CSM directional light (3 tiles) + omnidirectional shadow-casting PointLight (6 tiles = 9 tiles total).
    let build_shadow_scene = |cast: bool| {
        let mut s = Scene::new()
            .with_background(0x05060a)
            .with_environment_intensity(0.05)
            .with_ambient_light(AmbientLight::new(0xffffff, 0.04))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(0.75, 0.95, 0.25), 0.95)
                    .with_csm(3, 36.0)
                    .with_cast_shadow(cast),
            );
        s.add_point_light(
            PointLight::new(Vec3::new(0.0, 1.35, 0.0), 0xffedd5, 6.5, 16.0).with_cast_shadow(cast),
        );
        s.add_mesh(Mesh::new(
            PlaneGeometry::new(24.0, 24.0),
            StandardMaterial::dielectric_hex(0xd1d5db, 0.90),
        ));
        // Two occluder blocks flanking the central point light along -X and +X (opposite cube faces!).
        s.add_mesh(
            Mesh::new(
                BoxGeometry::new(0.55, 1.5, 1.2),
                StandardMaterial::obsidian(),
            )
            .with_xyz(-1.25, 0.75, 0.0),
        );
        s.add_mesh(
            Mesh::new(
                BoxGeometry::new(0.55, 1.5, 1.2),
                StandardMaterial::obsidian(),
            )
            .with_xyz(1.25, 0.75, 0.0),
        );
        // Mid-distance pillar casting a CSM cascade shadow along -Z (`sun_dir` has `+Y, +Z`).
        s.add_mesh(
            Mesh::new(
                BoxGeometry::new(0.65, 2.2, 1.2),
                StandardMaterial::obsidian(),
            )
            .with_xyz(0.0, 1.1, -3.2),
        );
        s
    };

    let cam = PerspectiveCamera::new(0.65, target.aspect(), 0.1, 60.0)
        .look_at(Vec3::new(0.0, 4.6, 5.4), Vec3::new(0.0, 0.0, -1.2))
        .into_camera();

    let shadowed_scene = build_shadow_scene(true);
    renderer.render(&gpu.device, &gpu.queue, &shadowed_scene, &cam, &target);
    assert_eq!(
        renderer.stats().shadow_tiles,
        4,
        "3 CSM cascades + 1 single-tile octahedral point light must occupy 4 shadow atlas tiles"
    );
    let shadowed = Frame {
        w,
        h,
        rgba: target.read_rgba(&gpu.device, &gpu.queue).expect("shadowed"),
    };

    let unshadowed_scene = build_shadow_scene(false);
    renderer.render(&gpu.device, &gpu.queue, &unshadowed_scene, &cam, &target);
    assert_eq!(renderer.stats().shadow_tiles, 0);
    let unshadowed = Frame {
        w,
        h,
        rgba: target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("unshadowed"),
    };

    // Check umbras cast outward in BOTH -X and +X from the omnidirectional point light AND -Z from CSM!
    for umbra_pt in [
        Vec3::new(-2.15, 0.0, 0.0),
        Vec3::new(2.15, 0.0, 0.0),
        Vec3::new(-1.15, 0.0, -3.50),
    ] {
        let l_shad = luma(shadowed.at(&cam, umbra_pt, 1));
        let l_unshad = luma(unshadowed.at(&cam, umbra_pt, 1));
        assert!(
            l_shad + 15.0 < l_unshad,
            "umbra at {umbra_pt:?} must darken under CSM + 6-face point shadow (shadowed={l_shad:.1}, unshadowed={l_unshad:.1})"
        );
    }

    // 2. Selection outline (`scene.set_outlined_nodes` + `OutlineConfig::gold(3.0)` via `render_with_composer`).
    let out_target = OffscreenTarget::new(
        &gpu.device,
        w,
        h,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );
    let post_cfg = PostProcessConfig::new()
        .without_bloom()
        .without_ssao()
        .without_fxaa()
        .with_outline(OutlineConfig::gold(3.0));
    let mut composer = EffectComposer::with_config(&gpu.device, w, h, 4, post_cfg);

    let mut outline_scene = Scene::new()
        .with_background(0x030407)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.15))
        .with_directional_light(DirectionalLight::new(Vec3::new(-0.3, 0.8, 0.6), 0.7));
    let orb = outline_scene.add_mesh(Mesh::new(
        SphereGeometry::new(0.8, 36),
        StandardMaterial::obsidian(),
    ));
    let outline_cam = PerspectiveCamera::new(0.60, out_target.aspect(), 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO)
        .into_camera();

    // Unselected baseline.
    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &outline_scene,
        &outline_cam,
        &out_target,
    );
    let frame_none = Frame {
        w,
        h,
        rgba: out_target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("outline_none"),
    };

    // Select `orb` -> gold outline ring appears around silhouette.
    outline_scene.set_outlined_nodes([orb]);
    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &outline_scene,
        &outline_cam,
        &out_target,
    );
    let frame_selected = Frame {
        w,
        h,
        rgba: out_target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("outline_selected"),
    };

    // Deselect `orb` -> outline ring disappears cleanly (zero stale mask!).
    outline_scene.clear_outlined_nodes();
    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &outline_scene,
        &outline_cam,
        &out_target,
    );
    let frame_cleared = Frame {
        w,
        h,
        rgba: out_target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("outline_cleared"),
    };

    // Scan outward along +X from center (`y = h / 2`) across the sphere's right silhouette edge.
    let cy = i64::from(h / 2);
    let peak_gold_r = |f: &Frame| -> f32 {
        (i64::from(w / 2) + 18..i64::from(w) - 4)
            .map(|x| {
                let rgb = f.rgb(x, cy);
                // Gold excess (`R - B`) isolates the warm gold outline ring from neutral dark background.
                rgb[0] - rgb[2]
            })
            .fold(0.0_f32, f32::max)
    };
    assert!(
        peak_gold_r(&frame_none) < 15.0,
        "unselected mesh must have no gold silhouette ring"
    );
    assert!(
        peak_gold_r(&frame_selected) > 110.0,
        "selected mesh must render bright gold OutlineConfig::gold(3.0) silhouette ring, got {:.1}",
        peak_gold_r(&frame_selected)
    );
    assert!(
        peak_gold_r(&frame_cleared) < 15.0,
        "clearing outlined_nodes must remove gold silhouette ring immediately"
    );
}

#[test]
fn tier34_decal_projection_and_rigid_body_physics_sync_render() {
    use relic_core::glam::Mat4;
    use relic_core::{DecalGeometry, DecalProjector, sphere_mesh};
    use relic_physics::{PhysicsShape, PhysicsWorld, RigidBody};

    let Some(gpu) = gpu() else { return };
    let (w, h) = (192_u32, 128_u32);
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);

    let mut scene = Scene::new()
        .with_background(0x040508)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.18))
        .with_directional_light(DirectionalLight::new(Vec3::new(-0.2, 0.7, 0.8), 1.1));

    // 1. Dark obsidian target sphere at `(-1.1, 0.9, 0.0)` + BVH-projected gold `DecalGeometry` on its `+Z` face.
    let target_mesh = sphere_mesh(0.9, 28, 40);
    let sphere_pos = Vec3::new(-1.1, 0.9, 0.0);
    scene.add_mesh(
        Mesh::new(
            relic_core::Geometry::custom(target_mesh.clone()),
            StandardMaterial::obsidian(),
        )
        .with_position(sphere_pos),
    );
    let projector = DecalProjector::new(
        sphere_pos + Vec3::Z * 0.9,
        Vec3::Z,
        Vec3::Y,
        Vec3::new(0.85, 0.85, 0.75),
    );
    let decal_geom =
        DecalGeometry::project(&target_mesh, Mat4::from_translation(sphere_pos), &projector);
    scene.add_mesh(Mesh::new(
        decal_geom,
        StandardMaterial::emissive_hex(0xffcb52, 1.8),
    ));

    // 2. Dynamic rigid-body sphere synced via `PhysicsWorld::sync_to_scene`.
    let dyn_node = scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.45, 32),
            StandardMaterial::emissive_hex(0x22d3ee, 1.9),
        )
        .with_xyz(1.25, 2.2, 0.0),
    );
    let mut physics = PhysicsWorld::new();
    physics.add_body(
        RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(8.0, 0.5, 8.0)))
            .with_xyz(0.0, -0.5, 0.0),
    );
    let dyn_body = physics.add_body(
        RigidBody::dynamic(PhysicsShape::sphere(0.45), 1.2)
            .with_xyz(1.25, 2.2, 0.0)
            .with_restitution(0.15)
            .with_scene_node(dyn_node),
    );

    let cam = PerspectiveCamera::new(0.65, target.aspect(), 0.1, 50.0)
        .look_at(Vec3::new(0.0, 1.2, 5.2), Vec3::new(0.0, 1.0, 0.0))
        .into_camera();

    // Frame A: before stepping physics (`dyn_node` is high at `y = 2.2`).
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    let frame_before = Frame {
        w,
        h,
        rgba: target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("before_physics"),
    };

    // Verify projected gold decal lights up the front center of the dark obsidian sphere.
    let decal_center = frame_before.at(&cam, sphere_pos + Vec3::Z * 0.905, 1);
    let sphere_rim = frame_before.at(&cam, sphere_pos + Vec3::new(-0.72, 0.0, 0.54), 1);
    assert!(
        decal_center[0] > 180.0 && decal_center[0] > sphere_rim[0] + 100.0,
        "BVH-projected DecalGeometry must render bright gold on obsidian sphere (decal={decal_center:?}, rim={sphere_rim:?})"
    );
    assert!(
        frame_before.at(&cam, Vec3::new(1.25, 2.2, 0.45), 1)[2] > 180.0
            && frame_before.at(&cam, Vec3::new(1.25, 0.45, 0.45), 1)[2] < 35.0,
        "dynamic sphere must start at y=2.2 before stepping PhysicsWorld"
    );

    // Step deterministic rigid-body physics for 2.0 simulated seconds and sync transforms into `scene`.
    for _ in 0..120 {
        physics.step(1.0 / 60.0);
    }
    physics.sync_to_scene(&mut scene);
    let settled_y = physics.body(dyn_body).expect("dyn_body").position.y;
    assert!(
        (settled_y - 0.45).abs() < 0.06,
        "dynamic sphere should settle on y=0 floor at ~0.45, got {settled_y}"
    );

    // Frame B: after `physics.sync_to_scene(&mut scene)`.
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    let frame_after = Frame {
        w,
        h,
        rgba: target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("after_physics"),
    };
    assert!(
        frame_after.at(&cam, Vec3::new(1.25, 0.45, 0.45), 1)[2] > 180.0
            && frame_after.at(&cam, Vec3::new(1.25, 2.2, 0.45), 1)[2] < 35.0,
        "synced dynamic sphere must render resting on floor at y=0.45 after PhysicsWorld step"
    );
}

#[test]
fn viewport_pool_renders_and_blits_two_declarative_slots_side_by_side() {
    use relic_core::SceneHost;
    use relic_render::{PostProcessConfig, RenderStats, ViewportPool};

    let Some(gpu) = gpu() else { return };

    // Construct ViewportPool BEFORE touching any GPU device methods, testing both default HDR
    // post-processing (slot 1) and a per-slot override (slot 2).
    let mut pool = ViewportPool::new();
    pool.set_slot_post_processing(2, Some(PostProcessConfig::default().with_fxaa(false)));

    let (slot_w, slot_h) = (96_u32, 96_u32);
    let (surf_w, surf_h) = (slot_w * 2, slot_h);

    let mut left_host = SceneHost::<()>::new();
    left_host.set_viewport_size(slot_w as f32, slot_h as f32);
    let (left_scene, left_cam) = left_host.init_with(|cx| {
        cx.set_background(0x000000);
        cx.perspective_look_at(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, 0.75);
        cx.upsert_mesh(
            "crimson-orb",
            SphereGeometry::new(0.95, 32),
            StandardMaterial::emissive_hex(0xff2020, 2.0),
        );
    });

    let mut right_host = SceneHost::<()>::new();
    right_host.set_viewport_size(slot_w as f32, slot_h as f32);
    let (right_scene, right_cam) = right_host.init_with(|cx| {
        cx.set_background(0x000000);
        cx.perspective_look_at(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, 0.75);
        cx.upsert_mesh(
            "cobalt-cube",
            BoxGeometry::cube(1.5),
            StandardMaterial::emissive_hex(0x0828ff, 1.4),
        );
        cx.upsert_mesh(
            "cyan-pedestal",
            BoxGeometry::new(1.8, 0.25, 1.8),
            StandardMaterial::obsidian(),
        )
        .set_xyz(0.0, -1.0, 0.0);
    });

    let dst = OffscreenTarget::new(
        &gpu.device,
        surf_w,
        surf_h,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );
    let dst_format = dst.formats().color;

    pool.begin_frame();
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    pool.encode_slot(
        1,
        &gpu.device,
        &gpu.queue,
        &mut encoder,
        left_scene,
        &left_cam,
        (slot_w, slot_h),
        dst_format,
    );
    pool.encode_slot(
        2,
        &gpu.device,
        &gpu.queue,
        &mut encoder,
        right_scene,
        &right_cam,
        (slot_w, slot_h),
        dst_format,
    );
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("viewport-pool-side-by-side-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: dst.resolve_view(),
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
        });
        assert!(pool.blit_slot(
            1,
            &gpu.queue,
            &mut pass,
            [0.0, 0.0, slot_w as f32, slot_h as f32],
            [surf_w as f32, surf_h as f32],
            dst_format,
            false,
        ));
        assert!(pool.blit_slot(
            2,
            &gpu.queue,
            &mut pass,
            [slot_w as f32, 0.0, slot_w as f32, slot_h as f32],
            [surf_w as f32, surf_h as f32],
            dst_format,
            false,
        ));
        assert!(!pool.blit_slot(
            99,
            &gpu.queue,
            &mut pass,
            [0.0, 0.0, 10.0, 10.0],
            [surf_w as f32, surf_h as f32],
            dst_format,
            false,
        ));
    }
    gpu.queue.submit([encoder.finish()]);

    let rgba = dst
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("side-by-side readback");
    let px = |x: u32, y: u32| -> [u8; 4] {
        let idx = ((y * surf_w + x) * 4) as usize;
        [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
    };

    // Left viewport center (48, 48) is dominant crimson; right viewport center (144, 48) is dominant cyan/blue.
    let left_center = px(slot_w / 2, slot_h / 2);
    let right_center = px(slot_w + slot_w / 2, slot_h / 2);
    assert!(
        left_center[0] > 150 && left_center[0] > left_center[2].saturating_add(80),
        "left slot should render crimson orb, got {left_center:?}"
    );
    assert!(
        right_center[2] > 150 && right_center[2] > right_center[0].saturating_add(80),
        "right slot should render cyan cube, got {right_center:?}"
    );

    // Verify per-slot stats and aggregated total_stats.
    let s1 = pool.slot_stats(1).expect("slot 1 stats");
    let s2 = pool.slot_stats(2).expect("slot 2 stats");
    let total = pool.total_stats();
    assert_eq!(s1.instances, 1);
    assert_eq!(s2.instances, 2);
    assert_eq!(total.instances, s1.instances + s2.instances);
    assert_eq!(total.draw_calls, s1.draw_calls + s2.draw_calls);
    assert_eq!(total.triangles, s1.triangles + s2.triangles);

    // Advance one frame without encoding slot 2, then evict idle slots (max_idle_frames = 0).
    pool.begin_frame();
    let mut enc2 = gpu.device.create_command_encoder(&Default::default());
    pool.encode_slot(
        1,
        &gpu.device,
        &gpu.queue,
        &mut enc2,
        left_scene,
        &left_cam,
        (slot_w, slot_h),
        dst_format,
    );
    gpu.queue.submit([enc2.finish()]);
    assert_eq!(pool.total_stats().instances, 1);
    assert_eq!(pool.active_target_count(), 2);
    pool.evict_unused(0);
    // Idle eviction releases slot 2's screen-sized offscreen targets while keeping both slots'
    // compiled pipelines warm in the pool.
    assert_eq!(pool.slot_count(), 2);
    assert_eq!(pool.active_target_count(), 1);
    assert!(pool.has_slot(1) && pool.has_slot(2));
    assert!(pool.has_slot_targets(1) && !pool.has_slot_targets(2));
    assert!(
        pool.viewport(2)
            .is_some_and(|vp| vp.target().is_none() && !vp.has_targets())
    );

    // Re-encoding evicted slot 2 reallocates its targets cleanly using the warm pipelines.
    let mut enc3 = gpu.device.create_command_encoder(&Default::default());
    pool.encode_slot(
        2,
        &gpu.device,
        &gpu.queue,
        &mut enc3,
        right_scene,
        &right_cam,
        (slot_w, slot_h),
        dst_format,
    );
    gpu.queue.submit([enc3.finish()]);
    assert_eq!(pool.active_target_count(), 2);
    assert!(pool.has_slot_targets(2));

    // release_gpu drops all GPU viewports cleanly.
    pool.release_gpu();
    assert_eq!(pool.slot_count(), 0);
    assert_eq!(pool.active_target_count(), 0);
    assert_eq!(pool.slot_stats(1), None);
    assert_eq!(pool.total_stats(), RenderStats::default());
}

#[test]
fn vat_mesh_instancing_csm_shadows_texture_source_and_outlines() {
    use std::f32::consts::TAU;
    use std::sync::Arc;

    use relic_core::{GeometryVideo, GeometryVideoConfig, PhysicalMaterial, VatMesh, VatSource};
    use relic_render::{
        BloomConfig, EffectComposer, OutlineConfig, PostProcessConfig, SsaoConfig, ToneMapping,
        VatCarrierKey,
    };

    let Some(gpu) = gpu() else { return };
    assert_eq!(
        gpu.device.features(),
        wgpu::Features::empty(),
        "VatMeshPass must run on strict wgpu::Features::empty()"
    );

    // 1) Encode a smooth 16 × 12, 24-frame horizontal cloth canopy GeometryVideo on CPU.
    let (cols, rows, frame_count, fps) = (16_u32, 12_u32, 24_usize, 24.0_f32);
    let mut frames = Vec::with_capacity(frame_count);
    for f in 0..frame_count {
        let phase = (f as f32 / frame_count as f32) * TAU;
        let mut pts = Vec::with_capacity((cols * rows) as usize);
        for r in 0..rows {
            let v = r as f32 / (rows - 1) as f32;
            for c in 0..cols {
                let u = c as f32 / (cols - 1) as f32;
                let x = (u - 0.5) * 1.8;
                let z = (v - 0.5) * 1.4;
                let y = 0.22 * (u * TAU + phase).sin() * (v * std::f32::consts::PI).sin();
                pts.push(Vec3::new(x, y, z));
            }
        }
        frames.push(pts);
    }
    let video = Arc::new(
        GeometryVideo::encode(
            cols,
            rows,
            &frames,
            GeometryVideoConfig::new().with_fps(fps).with_looping(true),
        )
        .expect("encode VAT test video"),
    );

    let (w, h) = (160_u32, 120_u32);
    let formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);

    // 2) Render 10 instanced VatMeshes sharing `video` at t = 0.15 -> MUST batch into 1 draw call!
    let mut inst_scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.25))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.35, 0.9, 0.45), 1.35).with_cast_shadow(false),
        );
    let velvet = PhysicalMaterial::velvet(0xd946ef, 0xf5d0fe, 0.38);
    let mut banner_nodes = Vec::with_capacity(10);
    for i in 0..10 {
        let col = (i % 5) as f32 - 2.0;
        let row = (i / 5) as f32 - 0.5;
        let id = inst_scene.add_vat_mesh(
            VatMesh::new(Arc::clone(&video), velvet)
                .with_time(0.15)
                .with_subdivision(2)
                .with_rotation(Quat::from_rotation_x(1.05))
                .with_xyz(col * 1.9, row * 1.7, 0.0)
                .with_cast_shadow(false),
        );
        banner_nodes.push(id);
    }
    let inst_cam = PerspectiveCamera::new(0.75, w as f32 / h as f32, 0.1, 60.0)
        .look_at(Vec3::new(0.0, 0.0, 9.0), Vec3::ZERO);

    renderer.render(&gpu.device, &gpu.queue, &inst_scene, &inst_cam, &target);
    let stats_t0 = renderer.stats();
    assert_eq!(stats_t0.instances, 10);
    assert_eq!(
        stats_t0.draw_calls, 1,
        "10 compatible VatMesh instances must coalesce into 1 single draw_indexed call"
    );
    assert_eq!(
        stats_t0.triangles,
        10 * VatCarrierKey::new(cols, rows, 2).triangle_count()
    );
    assert_eq!(
        renderer.cached_video_vat_count(),
        1,
        "10 instances sharing (video, time, cutoff) must decode & cache only 1 GPU VAT texture"
    );
    let rgba_t0 = target.read_rgba(&gpu.device, &gpu.queue).expect("read t0");
    let lit_count = lit_pixels(&rgba_t0, [0, 0, 0]);
    assert!(
        lit_count > 1_200,
        "instanced VatMeshes should produce abundant lit pixels, got {lit_count}"
    );

    // Advance playback time on all 10 banners -> reuses existing GPU texture in place (still 1 slot)
    // while visibly animating vertices.
    for &id in &banner_nodes {
        inst_scene.vat_mesh_mut(id).expect("banner entry").source =
            VatSource::from_video(Arc::clone(&video)).with_time(0.62);
    }
    renderer.render(&gpu.device, &gpu.queue, &inst_scene, &inst_cam, &target);
    assert_eq!(renderer.stats().draw_calls, 1);
    assert_eq!(
        renderer.cached_video_vat_count(),
        1,
        "advancing playback time must update the cached GPU VAT texture in place without churn"
    );
    let rgba_t1 = target.read_rgba(&gpu.device, &gpu.queue).expect("read t1");
    let diff_pixels = rgba_t0
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rgba_t1.as_chunks::<4>().0.iter())
        .filter(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) > 10))
        .count();
    assert!(
        diff_pixels > 200,
        "advancing GeometryVideo playback time should deform rendered pixels, got {diff_pixels}"
    );

    // 3) Live 2-cascade CSM shadow casting from a VatMesh canopy onto a white receiver floor,
    //    plus explicit VatSource::Texture and post-processed OutlineConfig selection outlines.
    let mut shadow_scene = Scene::new()
        .with_background(0x050608)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.04))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(0.0, 1.0, 0.08), 1.45)
                .with_cast_shadow(true)
                .with_csm(2, 24.0),
        );
    shadow_scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(14.0, 14.0),
            StandardMaterial::from_hex(0xf4f5f7).with_roughness(0.92),
        )
        .with_cast_shadow(false)
        .with_receive_shadow(true),
    );
    let packed_vat = shadow_scene.add_texture(video.decode_vat_texture(0.25, 1.0));
    let canopy = shadow_scene.add_vat_mesh(
        VatMesh::new(
            VatSource::from_texture(packed_vat, cols, rows, video.bounds()),
            StandardMaterial::from_hex(0x38bdf8).with_roughness(0.45),
        )
        .with_xyz(0.0, 1.45, 0.0)
        .with_uniform_scale(1.6)
        .with_cast_shadow(false)
        .with_outlined(true),
    );
    // Low grazing camera views the floor directly underneath the floating canopy at (0, 0, -0.116).
    let shadow_cam = PerspectiveCamera::new(0.65, w as f32 / h as f32, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.85, 4.6), Vec3::new(0.0, 0.25, 0.0))
        .into_camera();

    renderer.render(&gpu.device, &gpu.queue, &shadow_scene, &shadow_cam, &target);
    let unshadowed = Frame {
        w,
        h,
        rgba: target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("read unshadowed"),
    };

    shadow_scene
        .vat_mesh_mut(canopy)
        .expect("canopy entry")
        .cast_shadow = true;
    renderer.render(&gpu.device, &gpu.queue, &shadow_scene, &shadow_cam, &target);
    assert_eq!(renderer.stats().shadow_tiles, 2);
    let shadowed = Frame {
        w,
        h,
        rgba: target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("read shadowed"),
    };

    let shadow_spot = Vec3::new(0.0, 0.0, -0.116);
    let luma_before = luma(unshadowed.at(&shadow_cam, shadow_spot, 2));
    let luma_after = luma(shadowed.at(&shadow_cam, shadow_spot, 2));
    assert!(
        luma_after + 40.0 < luma_before,
        "VatMesh CSM shadow caster must darken receiver floor pixels beneath canopy (before={luma_before:.1}, after={luma_after:.1})"
    );

    // Verify selection outline stamping through EffectComposer.
    let mut post_cfg = PostProcessConfig::new()
        .with_ssao(SsaoConfig::default())
        .with_bloom(BloomConfig::default())
        .with_tone_mapping(ToneMapping::Aces)
        .with_outline(OutlineConfig::gold(3.0));
    post_cfg.ssao.enabled = false;
    post_cfg.bloom.enabled = false;
    let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, post_cfg);
    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &shadow_scene,
        &shadow_cam,
        &target,
    );
    let outlined_rgba = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("read outlined");
    let gold_outline_px = outlined_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[0] > 200 && p[1] > 140 && p[2] < 90)
        .count();
    assert!(
        gold_outline_px > 20,
        "outlined VatMesh should stamp a visible gold silhouette border, got {gold_outline_px} px"
    );
}

#[cfg(feature = "compute")]
#[test]
fn live_pbd_cloth_to_geometry_video_rgv_to_vat_mesh_round_trip() {
    use std::sync::Arc;

    use relic_core::{GeometryVideo, GeometryVideoConfig, PhysicalMaterial, VatMesh, VatSource};
    use relic_render::{ClothParams, ClothPins, GpuSpringCloth, VatCarrierKey, supports_compute};

    let gpu = match GpuContext::headless_compute() {
        Ok(gpu) => gpu,
        Err(e) => {
            eprintln!("skipping GPU compute->VAT bridge test: {e}");
            return;
        }
    };
    if !supports_compute(&gpu.device) {
        eprintln!("skipping GPU compute->VAT bridge test: device lacks compute storage limits");
        return;
    }
    assert_eq!(
        gpu.device.features(),
        wgpu::Features::empty(),
        "live PBD -> GeometryVideo -> VatMesh pipeline must require only wgpu::Features::empty()"
    );

    let formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let (cols, rows, frame_count, fps) = (32_u32, 24_u32, 24_usize, 30.0_f32);
    let dt = 1.0 / fps;
    let params = ClothParams::new()
        .with_wind(Vec3::new(6.2, 0.45, 2.4), 1.65)
        .with_bend_smoothing(0.22)
        .with_render_subdivision(2);
    let mut cloth = GpuSpringCloth::try_new(
        &gpu.device,
        formats,
        cols,
        rows,
        Vec2::new(2.1, 1.45),
        ClothPins::LeftFlagpole,
        params,
    )
    .expect("allocate 32x24 GpuSpringCloth");

    // Warm up a few steps so wind & gravity establish full 3D billowing folds, then record 24
    // control-grid frames directly from the 32 B GPU PBD state via `read_control_positions`.
    let mut sim_time = 0.0_f32;
    for _ in 0..6 {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        cloth.step(&gpu.queue, &mut enc, dt, sim_time);
        gpu.queue.submit([enc.finish()]);
        sim_time += dt;
    }

    let mut recorded_frames = Vec::with_capacity(frame_count);
    for _ in 0..frame_count {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        cloth.step(&gpu.queue, &mut enc, dt, sim_time);
        gpu.queue.submit([enc.finish()]);
        sim_time += dt;

        let positions = cloth
            .read_control_positions(&gpu.queue)
            .expect("read PBD control-grid positions");
        assert_eq!(positions.len(), (cols * rows) as usize);
        assert!(
            positions.iter().all(|p| p.is_finite()),
            "all simulated PBD control positions must be finite"
        );
        recorded_frames.push(positions);
    }

    let max_motion = recorded_frames[0]
        .iter()
        .zip(recorded_frames[frame_count - 1].iter())
        .map(|(a, b)| (*a - *b).length())
        .fold(0.0_f32, f32::max);
    assert!(
        max_motion > 0.05,
        "live GpuSpringCloth simulation must visibly deform across 24 frames, got max delta {max_motion:.4}"
    );

    // Encode recorded PBD frames into a 2D-DCT + closed-loop DPCM GeometryVideo and round-trip
    // through `.rgv` (`to_bytes` / `from_bytes`).
    let encoded = GeometryVideo::encode(
        cloth.cols(),
        cloth.rows(),
        &recorded_frames,
        GeometryVideoConfig::new()
            .with_fps(fps)
            .with_keyframe_interval(12)
            .with_quant_step(1.0 / 1024.0)
            .with_looping(true),
    )
    .expect("encode live PBD frames into GeometryVideo");

    let rgv_bytes = encoded.to_bytes();
    let video = Arc::new(GeometryVideo::from_bytes(&rgv_bytes).expect("deserialize .rgv bytes"));
    assert_eq!(video.cols(), cols);
    assert_eq!(video.rows(), rows);
    assert_eq!(video.frame_count(), frame_count);

    let bounds = video.bounds();
    assert!(
        bounds.min.is_finite() && bounds.max.is_finite(),
        "decoded GeometryVideo bounds must be finite: {bounds:?}"
    );
    let extent = bounds.size();
    assert!(
        extent.x > 0.5 && extent.y > 0.5 && extent.z > 0.02,
        "3D billowing cloth must span non-degenerate world bounds, got extent {extent:?}"
    );
    assert!(
        video.compression_ratio() > 15.0 && video.zero_coefficient_ratio() > 0.85,
        "2D-DCT + DPCM .rgv should achieve high compression on PBD cloth (ratio={:.1}x, zero_coeffs={:.1}%)",
        video.compression_ratio(),
        video.zero_coefficient_ratio() * 100.0
    );

    let mut decoded_f0 = Vec::new();
    video.decode_positions(0.0, 1.0, &mut decoded_f0);
    let diag = extent.length().max(1e-3);
    let max_rel_err = decoded_f0
        .iter()
        .zip(recorded_frames[0].iter())
        .map(|(got, orig)| (*got - *orig).length() / diag)
        .fold(0.0_f32, f32::max);
    assert!(
        max_rel_err < 0.015,
        "decoded frame 0 must reconstruct live PBD control grid accurately, max_rel_err={max_rel_err:.5}"
    );

    // Render the deserialized `VatSource::Video` through zero-compute `Renderer` (`VatMeshPass`).
    let (w, h) = (160_u32, 120_u32);
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);

    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.28))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(0.35, 0.75, 0.85), 1.45).with_cast_shadow(false),
        );
    let vat_node = scene.add_vat_mesh(
        VatMesh::new(
            VatSource::from_video(Arc::clone(&video)).with_time(0.0),
            PhysicalMaterial::velvet(0xe11d48, 0xfda4af, 0.36),
        )
        .with_subdivision(2)
        .with_cast_shadow(false),
    );
    let center = bounds.center();
    let cam = PerspectiveCamera::new(0.70, w as f32 / h as f32, 0.1, 40.0)
        .look_at(center + Vec3::new(0.0, 0.15, 3.1), center);

    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    let stats = renderer.stats();
    assert_eq!(stats.instances, 1);
    assert_eq!(stats.draw_calls, 1);
    assert_eq!(
        stats.triangles,
        VatCarrierKey::new(cols, rows, 2).triangle_count()
    );
    assert_eq!(renderer.cached_video_vat_count(), 1);

    let rgba_t0 = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("read VAT frame at t=0");
    let lit_t0 = lit_pixels(&rgba_t0, [0, 0, 0]);
    assert!(
        lit_t0 > 800,
        "rendered VatMesh from live PBD GeometryVideo must produce abundant lit pixels, got {lit_t0}"
    );

    // Scrub VatSource::Video to the end of the recorded PBD clip and verify rendered deformation.
    scene.vat_mesh_mut(vat_node).expect("vat_node").source =
        VatSource::from_video(Arc::clone(&video)).with_time(23.0 / fps);
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    assert_eq!(
        renderer.cached_video_vat_count(),
        1,
        "playback scrub must reuse the cached GPU VAT texture slot in place"
    );
    let rgba_t1 = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("read VAT frame at t=end");
    let diff_px = rgba_t0
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rgba_t1.as_chunks::<4>().0.iter())
        .filter(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) > 10))
        .count();
    assert!(
        diff_px > 100,
        "scrubbing recorded PBD GeometryVideo must visibly animate VatMesh pixels, got {diff_px}"
    );
}
