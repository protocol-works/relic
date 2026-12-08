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
    let formats = TargetFormats {
        samples,
        ..TargetFormats::default()
    };
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);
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
