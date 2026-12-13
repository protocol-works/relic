//! GPU tests for [`EffectComposer`]'s lazy, opt-in stages: contact shadows, screen-space
//! reflections, light shafts, depth-of-field bokeh, and SMAA.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DirectionalLight, Mesh, OrthographicCamera,
    PerspectiveCamera, PlaneGeometry, Scene, SpotLight, StandardMaterial,
};
use relic_render::{
    BokehConfig, ContactShadowConfig, EffectComposer, GpuContext, InstanceData, InstancedMeshPass,
    LightShaftConfig, Lighting, OffscreenTarget, PostProcessConfig, Renderer, SmaaConfig,
    SsrConfig, TargetFormats,
};

const W: u32 = 256;
const H: u32 = 192;

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

/// Post-processing with every pre-existing optional stage off, so a test isolates one effect.
fn bare() -> PostProcessConfig {
    PostProcessConfig::new()
        .without_ssao()
        .without_bloom()
        .without_fxaa()
}

struct Frame {
    rgba: Vec<u8>,
}

impl Frame {
    fn px(&self, x: u32, y: u32) -> [f32; 3] {
        let i = ((y.min(H - 1) * W + x.min(W - 1)) * 4) as usize;
        [
            f32::from(self.rgba[i]),
            f32::from(self.rgba[i + 1]),
            f32::from(self.rgba[i + 2]),
        ]
    }

    /// Mean color of the `(2r + 1)²` block around the projection of `world`.
    fn at(&self, camera: &Camera, world: Vec3, r: i32) -> [f32; 3] {
        let [sx, sy] = camera
            .project_to_screen(world, W as f32, H as f32)
            .expect("point projects on screen");
        let mut sum = [0.0_f32; 3];
        let mut n = 0.0;
        for dy in -r..=r {
            for dx in -r..=r {
                let p = self.px(
                    (sx as i32 + dx).max(0) as u32,
                    (sy as i32 + dy).max(0) as u32,
                );
                for c in 0..3 {
                    sum[c] += p[c];
                }
                n += 1.0;
            }
        }
        sum.map(|s| s / n)
    }

    fn luma(&self, x: u32, y: u32) -> f32 {
        luma(self.px(x, y))
    }

    /// Largest per-channel difference to `other` over the whole frame, in 8-bit steps.
    fn max_diff(&self, other: &Frame) -> u8 {
        self.rgba
            .iter()
            .zip(&other.rgba)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0)
    }

    /// Sum of squared horizontal luma steps inside a pixel rectangle: high for crisp edges,
    /// low once the same edges are spread over several pixels.
    fn sharpness(&self, x: std::ops::Range<u32>, y: std::ops::Range<u32>) -> f32 {
        let mut sum = 0.0;
        for py in y {
            for px in x.clone() {
                let step = (self.luma(px + 1, py) - self.luma(px, py)) / 255.0;
                sum += step * step;
            }
        }
        sum
    }
}

fn luma(p: [f32; 3]) -> f32 {
    0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]
}

struct Rig<'a> {
    gpu: &'a GpuContext,
    renderer: Renderer,
    composer: EffectComposer,
    output: OffscreenTarget,
}

impl<'a> Rig<'a> {
    fn new(gpu: &'a GpuContext, samples: u32) -> Self {
        let output = OffscreenTarget::new(
            &gpu.device,
            W,
            H,
            TargetFormats {
                samples: 1,
                ..TargetFormats::default()
            },
        );
        let renderer = Renderer::new(&gpu.device, TargetFormats::default());
        let composer = EffectComposer::with_config(&gpu.device, W, H, samples, bare());
        Self {
            gpu,
            renderer,
            composer,
            output,
        }
    }

    fn render(&mut self, scene: &Scene, camera: &Camera, config: PostProcessConfig) -> Frame {
        self.composer.set_config(config);
        self.renderer.render_with_composer(
            &mut self.composer,
            &self.gpu.device,
            &self.gpu.queue,
            scene,
            camera,
            &self.output,
        );
        let rgba = self
            .output
            .read_rgba(&self.gpu.device, &self.gpu.queue)
            .expect("readback");
        Frame { rgba }
    }
}

fn camera() -> Camera {
    PerspectiveCamera::new(0.7, W as f32 / H as f32, 0.1, 60.0)
        .look_at(Vec3::new(0.0, 1.5, 4.0), Vec3::new(0.0, 0.3, 0.0))
        .into_camera()
}

/// A floor with a box standing on it, lit from the side without shadow maps.
fn floor_and_box(floor: StandardMaterial, box_material: StandardMaterial) -> Scene {
    let mut scene = Scene::new()
        .with_background(0x101418)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.25))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(1.0, 0.6, 0.3), 1.6).with_cast_shadow(false),
        );
    scene.add_mesh(Mesh::new(PlaneGeometry::new(12.0, 12.0), floor));
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(1.0, 1.0, 1.0), box_material).with_xyz(0.0, 0.5, -1.0),
    );
    scene
}

/// World-space half extent and center of the small block added by [`with_small_block`].
const BLOCK_HALF: f32 = 0.125;
const BLOCK_CENTER: Vec3 = Vec3::new(0.0, BLOCK_HALF, 1.0);

/// Adds a block small enough that a shadow-map texel would miss its contact shadow.
fn with_small_block(mut scene: Scene) -> Scene {
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(BLOCK_HALF * 2.0, BLOCK_HALF * 2.0, BLOCK_HALF * 2.0),
            StandardMaterial::ceramic(),
        )
        .with_xyz(BLOCK_CENTER.x, BLOCK_CENTER.y, BLOCK_CENTER.z),
    );
    scene
}

#[test]
fn lazy_stages_allocate_nothing_until_enabled_and_free_everything_when_disabled() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, 4);
    let scene = floor_and_box(
        StandardMaterial::metal_hex(0xffffff, 0.1),
        StandardMaterial::ceramic(),
    );
    let cam = camera();

    rig.render(&scene, &cam, PostProcessConfig::new());
    let baseline = rig.composer.estimated_post_attachment_bytes();
    assert!(!rig.composer.has_lazy_stage_pipelines());
    assert!(!rig.composer.has_contact_shadow_attachments());
    assert!(!rig.composer.has_ssr_attachments());
    assert!(!rig.composer.has_bokeh_attachments());
    assert!(!rig.composer.has_light_shaft_attachments());
    assert!(!rig.composer.has_smaa_attachments());
    assert!(!rig.composer.needs_scene_depth());

    let all = all_stages();
    rig.render(&scene, &cam, all);
    assert!(rig.composer.has_lazy_stage_pipelines());
    assert!(rig.composer.has_contact_shadow_attachments());
    assert!(rig.composer.has_ssr_attachments());
    assert!(rig.composer.has_bokeh_attachments());
    assert!(rig.composer.has_smaa_attachments());
    assert!(rig.composer.estimated_post_attachment_bytes() > baseline);

    // Each stage frees its own targets as soon as its config turns it off.
    let steps: [(PostProcessConfig, [bool; 4]); 4] = [
        (
            all.with_contact_shadows(ContactShadowConfig::disabled()),
            // SSAO still folds into the HDR chain while SSR / bokeh run.
            [true, true, true, true],
        ),
        (
            all.with_contact_shadows(ContactShadowConfig::disabled())
                .with_ssr(SsrConfig::disabled()),
            [true, false, true, true],
        ),
        (
            all.with_contact_shadows(ContactShadowConfig::disabled())
                .with_ssr(SsrConfig::disabled())
                .with_bokeh(BokehConfig::disabled()),
            [false, false, false, true],
        ),
        (PostProcessConfig::new(), [false, false, false, false]),
    ];
    for (config, [occlusion, ssr, bokeh, smaa]) in steps {
        rig.render(&scene, &cam, config);
        assert_eq!(rig.composer.has_contact_shadow_attachments(), occlusion);
        assert_eq!(rig.composer.has_ssr_attachments(), ssr);
        assert_eq!(rig.composer.has_bokeh_attachments(), bokeh);
        assert_eq!(rig.composer.has_smaa_attachments(), smaa);
    }
    assert_eq!(rig.composer.estimated_post_attachment_bytes(), baseline);
}

/// Every stage on at once.
fn all_stages() -> PostProcessConfig {
    PostProcessConfig::new()
        .with_contact_shadows(ContactShadowConfig::new())
        .with_ssr(SsrConfig::new())
        .with_bokeh(BokehConfig::new())
        .with_smaa(SmaaConfig::new())
}

#[test]
fn resizing_with_stages_enabled_reallocates_them_at_the_new_size() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, 4);
    let scene = floor_and_box(
        StandardMaterial::metal_hex(0xffffff, 0.1),
        StandardMaterial::ceramic(),
    );
    let cam = camera();
    let all = all_stages();

    rig.render(&scene, &cam, all);
    let big = rig.composer.estimated_post_attachment_bytes();
    rig.composer.ensure_size(&rig.gpu.device, W / 2, H / 2);
    assert!(!rig.composer.has_ssr_attachments());
    rig.composer.ensure_size(&rig.gpu.device, W, H);
    rig.render(&scene, &cam, all);
    assert_eq!(rig.composer.estimated_post_attachment_bytes(), big);
}

/// A host such as an embedded viewport re-applies its config every frame. That must not free
/// anything a running stage still reads, or the stage reallocates screen-sized targets per frame.
#[test]
fn reapplying_an_unchanged_config_frees_nothing() {
    let Some(gpu) = gpu() else { return };
    let scene = floor_and_box(
        StandardMaterial::metal_hex(0xffffff, 0.1),
        StandardMaterial::ceramic(),
    );
    let cam = camera();
    let configs = [
        ("smaa without fxaa", bare().with_smaa(SmaaConfig::new())),
        ("every stage", all_stages()),
    ];
    for (label, config) in configs {
        let mut rig = Rig::new(&gpu, 4);
        rig.render(&scene, &cam, config);
        let rendered = rig.composer.estimated_post_attachment_bytes();
        rig.composer.set_config(config);
        assert_eq!(
            rig.composer.estimated_post_attachment_bytes(),
            rendered,
            "{label}: re-applying the same config must keep every attachment"
        );
    }
}

/// Turning a stage off and on again with no frame in between frees and reallocates its output.
/// Everything downstream must follow the new output instead of showing the last frame forever.
#[test]
fn a_stage_toggled_off_and_on_between_frames_keeps_showing_new_frames() {
    let Some(gpu) = gpu() else { return };
    let cam = camera();
    // The glowing box gives bloom a halo that would linger if bloom kept reading the old output.
    let bright = floor_and_box(
        StandardMaterial::dielectric_hex(0xd0d0d0, 0.9),
        StandardMaterial::emissive_hex(0xffffff, 6.0),
    );
    let dark = floor_and_box(
        StandardMaterial::dielectric_hex(0x181818, 0.9),
        StandardMaterial::ceramic(),
    );
    let open_floor = Vec3::new(2.0, 0.0, 0.5);
    let stages = [
        (
            "contact shadows",
            bare().with_contact_shadows(ContactShadowConfig::new()),
        ),
        ("ssr", bare().with_ssr(SsrConfig::new())),
        ("bokeh", bare().with_bokeh(BokehConfig::new())),
        (
            "bokeh feeding bloom",
            PostProcessConfig::new()
                .without_ssao()
                .without_fxaa()
                .with_bokeh(BokehConfig::new()),
        ),
    ];
    for (label, on) in stages {
        let mut fresh = Rig::new(&gpu, 1);
        let expected = fresh.render(&dark, &cam, on);

        let mut rig = Rig::new(&gpu, 1);
        let before = luma(rig.render(&bright, &cam, on).at(&cam, open_floor, 2));
        // Only the stage goes off, so bloom keeps its targets across the toggle.
        rig.composer.set_config(
            on.with_contact_shadows(ContactShadowConfig::disabled())
                .with_ssr(SsrConfig::disabled())
                .with_bokeh(BokehConfig::disabled()),
        );
        let toggled = rig.render(&dark, &cam, on);
        let after = luma(toggled.at(&cam, open_floor, 2));
        assert!(
            after + 40.0 < before,
            "{label}: the darker floor must reach the screen: before={before:.1}, after={after:.1}"
        );
        let diff = toggled.max_diff(&expected);
        assert!(
            diff <= 1,
            "{label}: nothing of the earlier frame may remain, max diff {diff}"
        );
    }
}

/// With SSR or bokeh running, ambient occlusion moves from the tone-mapping composite into the
/// HDR chain. It must darken creases once, not once in each place.
#[test]
fn ambient_occlusion_is_applied_once_when_the_hdr_chain_takes_it_over() {
    let Some(gpu) = gpu() else { return };
    let cam = camera();
    let scene = floor_and_box(
        StandardMaterial::dielectric_hex(0xd0d0d0, 0.9),
        StandardMaterial::ceramic(),
    );
    let ssao = PostProcessConfig::new().without_bloom().without_fxaa();
    // An aperture this small keeps the whole scene in focus, so bokeh only moves the AO.
    let pinhole = BokehConfig::new()
        .with_focus_distance(4.0)
        .with_aperture_fstop(512.0);
    for samples in [1, 4] {
        let mut rig = Rig::new(&gpu, samples);
        let plain = rig.render(&scene, &cam, bare());
        let composite_ao = rig.render(&scene, &cam, ssao);
        let chain_ao = rig.render(&scene, &cam, ssao.with_bokeh(pinhole));
        assert!(
            composite_ao.max_diff(&plain) > 12,
            "{samples}x: SSAO must darken the crease under the box for this test to mean anything"
        );
        let diff = chain_ao.max_diff(&composite_ao);
        assert!(
            diff <= 3,
            "{samples}x: AO folded into the chain must match AO in the composite, max diff {diff}"
        );
    }
}

/// Changing the sample count swaps every stage between its 1x and multisampled depth path.
#[test]
fn switching_sample_count_with_stages_enabled_matches_a_fresh_composer() {
    let Some(gpu) = gpu() else { return };
    let cam = camera();
    let scene = with_small_block(floor_and_box(
        StandardMaterial::metal_hex(0xffffff, 0.1),
        StandardMaterial::emissive_hex(0xff2010, 1.6),
    ));
    let config = all_stages();

    let mut fresh = Rig::new(&gpu, 1);
    let expected = fresh.render(&scene, &cam, config);

    let mut rig = Rig::new(&gpu, 4);
    rig.render(&scene, &cam, config);
    assert!(rig.composer.set_samples(&rig.gpu.device, 1));
    let switched = rig.render(&scene, &cam, config);
    let diff = switched.max_diff(&expected);
    assert!(
        diff <= 1,
        "a composer switched from 4x to 1x must render like a 1x composer, max diff {diff}"
    );
}

/// A composer driven without [`Renderer`] gets neither a key light nor the SSR surface prepass.
/// Contact shadows and reflections then have nothing to work from and must stay out of the frame.
#[test]
fn stages_without_their_inputs_allocate_nothing_and_leave_the_frame_alone() {
    let Some(gpu) = gpu() else { return };
    let output = OffscreenTarget::new(
        &gpu.device,
        W,
        H,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );
    let cam = camera();
    let mut composer = EffectComposer::with_config(&gpu.device, W, H, 1, bare());
    let mut boxes = InstancedMeshPass::boxes(&gpu.device, composer.hdr_formats(), 1);
    let instance = [InstanceData::box_at(
        Vec3::new(0.0, 0.5, 0.0),
        Vec3::ONE,
        Quat::IDENTITY,
        [0.8, 0.4, 0.2],
    )];
    boxes.upload(&gpu.queue, &cam, &Lighting::default(), &instance);

    let render = |composer: &mut EffectComposer| {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = composer.begin_hdr(&mut encoder, wgpu::Color::BLACK);
            boxes.draw(&mut pass);
        }
        composer.encode_post(&gpu.device, &gpu.queue, &mut encoder, &cam, &output);
        gpu.queue.submit([encoder.finish()]);
        Frame {
            rgba: output.read_rgba(&gpu.device, &gpu.queue).expect("readback"),
        }
    };

    let plain = render(&mut composer);
    composer.set_config(
        bare()
            .with_contact_shadows(ContactShadowConfig::new())
            .with_ssr(SsrConfig::new()),
    );
    let with_stages = render(&mut composer);
    assert!(!composer.has_contact_shadow_attachments());
    assert!(!composer.has_ssr_attachments());
    assert_eq!(with_stages.max_diff(&plain), 0);
}

/// Contact shadows trace toward the scene's directional light. A light that adds no radiance
/// casts no shadow, so the stage must not darken anything or keep depth alive for it.
#[test]
fn contact_shadows_stay_idle_when_the_directional_light_is_off() {
    let Some(gpu) = gpu() else { return };
    let cam = camera();
    let mut scene = with_small_block(floor_and_box(
        StandardMaterial::dielectric_hex(0x9a9a9a, 0.9),
        StandardMaterial::ceramic(),
    ))
    .with_ambient_light(AmbientLight::new(0xffffff, 1.0));
    scene.directional_light.intensity = 0.0;

    let mut rig = Rig::new(&gpu, 1);
    let off = rig.render(&scene, &cam, bare());
    let on = rig.render(
        &scene,
        &cam,
        bare().with_contact_shadows(ContactShadowConfig::new()),
    );
    assert!(!rig.composer.has_contact_shadow_attachments());
    assert!(!rig.composer.needs_scene_depth());
    assert_eq!(on.max_diff(&off), 0);
}

#[test]
fn contact_shadows_darken_the_floor_beside_an_occluder_only() {
    let Some(gpu) = gpu() else { return };
    for samples in [1, 4] {
        let mut rig = Rig::new(&gpu, samples);
        let scene = with_small_block(floor_and_box(
            StandardMaterial::dielectric_hex(0x9a9a9a, 0.9),
            StandardMaterial::ceramic(),
        ));
        let cam = camera();
        let off = rig.render(&scene, &cam, bare());
        let on = rig.render(
            &scene,
            &cam,
            bare().with_contact_shadows(ContactShadowConfig::new()),
        );

        // The light comes from +X, so the block's contact shadow falls on the floor at -X.
        let shadowed = BLOCK_CENTER + Vec3::new(-BLOCK_HALF - 0.08, -BLOCK_HALF, 0.06);
        let open = Vec3::new(2.0, 0.0, 0.5);
        let (s_off, s_on) = (
            luma(off.at(&cam, shadowed, 1)),
            luma(on.at(&cam, shadowed, 1)),
        );
        let (o_off, o_on) = (luma(off.at(&cam, open, 2)), luma(on.at(&cam, open, 2)));
        assert!(
            s_on + 12.0 < s_off,
            "{samples}x: floor beside the box must darken: off={s_off:.1}, on={s_on:.1}"
        );
        assert!(
            (o_on - o_off).abs() < 2.0,
            "{samples}x: open floor must stay lit: off={o_off:.1}, on={o_on:.1}"
        );
    }
}

#[test]
fn ssr_reflects_the_box_in_a_glossy_floor_and_skips_a_rough_one() {
    let Some(gpu) = gpu() else { return };
    let red_box = StandardMaterial::emissive_hex(0xff2010, 1.6);
    let cam = camera();
    // The view ray to this floor point mirrors into the box's front face.
    let mirror_point = Vec3::new(0.0, 0.0, 1.0);
    let redness = |p: [f32; 3]| p[0] - 0.5 * (p[1] + p[2]);

    for samples in [1, 4] {
        let mut rig = Rig::new(&gpu, samples);
        let glossy = floor_and_box(StandardMaterial::metal_hex(0xffffff, 0.08), red_box);
        let off = rig.render(&glossy, &cam, bare());
        let on = rig.render(&glossy, &cam, bare().with_ssr(SsrConfig::new()));
        let (r_off, r_on) = (
            redness(off.at(&cam, mirror_point, 2)),
            redness(on.at(&cam, mirror_point, 2)),
        );
        assert!(
            r_on > r_off + 40.0,
            "{samples}x: glossy floor must reflect the red box: off={r_off:.1}, on={r_on:.1}"
        );
        // Pixels that are not receivers keep their color exactly.
        let box_face = Vec3::new(0.0, 0.5, -0.5);
        let (b_off, b_on) = (off.at(&cam, box_face, 2), on.at(&cam, box_face, 2));
        assert!(
            (luma(b_on) - luma(b_off)).abs() < 3.0,
            "{samples}x: the emissive box must be unchanged: off={b_off:?}, on={b_on:?}"
        );

        let rough = floor_and_box(StandardMaterial::metal_hex(0xffffff, 0.9), red_box);
        let rough_off = rig.render(&rough, &cam, bare());
        let rough_on = rig.render(&rough, &cam, bare().with_ssr(SsrConfig::new()));
        let (q_off, q_on) = (
            rough_off.at(&cam, mirror_point, 2),
            rough_on.at(&cam, mirror_point, 2),
        );
        assert!(
            (luma(q_on) - luma(q_off)).abs() < 2.0,
            "{samples}x: rough floor keeps its image-based reflection: off={q_off:?}, on={q_on:?}"
        );
    }
}

#[test]
fn bokeh_blurs_out_of_focus_detail_and_keeps_the_focus_plane_sharp() {
    let Some(gpu) = gpu() else { return };
    let cam = PerspectiveCamera::new(0.7, W as f32 / H as f32, 0.1, 80.0)
        .look_at(Vec3::new(0.0, 0.6, 4.0), Vec3::new(0.0, 0.6, 0.0))
        .into_camera();
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 1.0));
    // A near picket fence in the focus plane (lower half) and a far one behind it (upper half).
    for i in -12..=12 {
        let x = i as f32;
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(0.06, 0.5, 0.06),
                StandardMaterial::emissive_hex(0xffffff, 1.0),
            )
            .with_xyz(x * 0.14, 0.2, 0.0),
        );
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(0.9, 6.0, 0.9),
                StandardMaterial::emissive_hex(0xffffff, 1.0),
            )
            .with_xyz(x * 2.4, 5.0, -36.0),
        );
    }

    for samples in [1, 4] {
        let mut rig = Rig::new(&gpu, samples);
        let off = rig.render(&scene, &cam, bare());
        let on = rig.render(
            &scene,
            &cam,
            bare().with_bokeh(
                BokehConfig::new()
                    .with_focus_distance(4.0)
                    .with_aperture_fstop(1.4)
                    .with_focal_length(85.0)
                    .with_max_blur(0.04),
            ),
        );
        let far = |f: &Frame| f.sharpness(8..W - 8, 30..80);
        let near = |f: &Frame| f.sharpness(8..W - 8, 112..132);
        assert!(
            far(&off) > 100.0 && near(&off) > 100.0,
            "fences must be visible"
        );
        assert!(
            far(&on) < far(&off) * 0.4,
            "{samples}x: distant detail must blur: off={:.0}, on={:.0}",
            far(&off),
            far(&on)
        );
        assert!(
            near(&on) > near(&off) * 0.85,
            "{samples}x: the focus plane must stay sharp: off={:.0}, on={:.0}",
            near(&off),
            near(&on)
        );
    }
}

#[test]
fn smaa_smooths_stair_stepped_edges_and_leaves_flat_regions_untouched() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, 1);
    let cam = PerspectiveCamera::new(0.7, W as f32 / H as f32, 0.1, 30.0)
        .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO)
        .into_camera();
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 1.0));
    // A slightly rotated bright slab: long near-horizontal and near-vertical stair-stepped edges.
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(2.6, 1.4, 0.1),
            StandardMaterial::emissive_hex(0xffffff, 1.0),
        )
        .with_rotation(Quat::from_rotation_z(0.09)),
    );

    let aliased = rig.render(&scene, &cam, bare());
    let smoothed = rig.render(&scene, &cam, bare().with_smaa(SmaaConfig::new()));

    // Anti-aliasing shows up as pixels between the two flat tones.
    let partial = |f: &Frame| {
        (0..H)
            .flat_map(|y| (0..W).map(move |x| (x, y)))
            .filter(|&(x, y)| (24.0..232.0).contains(&f.luma(x, y)))
            .count()
    };
    let (before, after) = (partial(&aliased), partial(&smoothed));
    assert!(
        before < 8,
        "1x render without AA is hard-edged, got {before} partial pixels"
    );
    assert!(
        after > 150,
        "SMAA must blend the stair steps along all four edges, got {after} partial pixels"
    );

    // Coverage is conserved: blending moves energy across the edge without adding or losing it.
    let total = |f: &Frame| {
        (0..H)
            .flat_map(|y| (0..W).map(move |x| f.luma(x, y)))
            .sum::<f32>()
    };
    let (sum_before, sum_after) = (total(&aliased), total(&smoothed));
    assert!(
        (sum_after - sum_before).abs() < sum_before * 0.01,
        "SMAA must conserve coverage: before={sum_before:.0}, after={sum_after:.0}"
    );

    // Flat interior and background stay bit-identical.
    for (x, y) in [(W / 2, H / 2), (4, 4), (W - 5, H - 5)] {
        assert_eq!(
            aliased.px(x, y),
            smoothed.px(x, y),
            "flat pixel ({x}, {y}) changed"
        );
    }
}

/// Haze marched just past the roof, so the two units a slat shadows are a large share of a ray.
fn shafts() -> LightShaftConfig {
    LightShaftConfig::new()
        .with_intensity(1.0)
        .with_density(0.05)
        .with_max_distance(8.0)
}

/// World-space points at eye height under a slat and under a gap of [`slatted_roof`].
const UNDER_SLAT: Vec3 = Vec3::new(0.0, 1.5, 0.0);
const UNDER_GAP: Vec3 = Vec3::new(1.0, 1.5, 0.0);

/// A roof of three slats with two gaps above an empty, black room, seen along the slats.
fn slatted_roof() -> (Scene, Camera) {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.05))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0));
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(12.0, 12.0),
            StandardMaterial::dielectric_hex(0x808080, 0.9),
        )
        .with_xyz(0.0, -1.0, 0.0),
    );
    for x in [-2.0, 0.0, 2.0] {
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(1.0, 0.1, 2.0), StandardMaterial::ceramic())
                .with_xyz(x, 3.0, 0.0),
        );
    }
    let cam = PerspectiveCamera::new(0.7, W as f32 / H as f32, 0.1, 60.0)
        .look_at(Vec3::new(0.0, 1.5, 6.0), UNDER_SLAT)
        .into_camera();
    (scene, cam)
}

/// Luma at the two probe points of [`slatted_roof`]: `(under a slat, under a gap)`.
fn slat_and_gap(frame: &Frame, cam: &Camera) -> (f32, f32) {
    (
        luma(frame.at(cam, UNDER_SLAT, 2)),
        luma(frame.at(cam, UNDER_GAP, 2)),
    )
}

#[test]
fn light_shafts_show_sunlight_through_the_gaps_of_an_occluder() {
    let Some(gpu) = gpu() else { return };
    for (samples, cascades) in [(1, 1), (4, 1), (1, 3)] {
        let (mut scene, cam) = slatted_roof();
        scene.directional_light = DirectionalLight::new(Vec3::Y, 1.5)
            .with_cast_shadow(true)
            .with_csm(cascades, 30.0);
        let mut rig = Rig::new(&gpu, samples);
        let off = rig.render(&scene, &cam, bare());
        assert!(!rig.composer.has_light_shaft_attachments());
        let on = rig.render(&scene, &cam, bare().with_light_shafts(shafts()));
        assert!(rig.composer.has_light_shaft_attachments());

        let (slat_off, gap_off) = slat_and_gap(&off, &cam);
        let (slat_on, gap_on) = slat_and_gap(&on, &cam);
        let case = format!("{samples}x, {cascades} cascade(s)");
        assert!(
            slat_off < 2.0 && gap_off < 2.0,
            "{case}: the room is empty without haze: slat={slat_off:.1}, gap={gap_off:.1}"
        );
        assert!(
            gap_on > slat_on + 12.0,
            "{case}: light must fall through the gap only: slat={slat_on:.1}, gap={gap_on:.1}"
        );
        // Haze in front of the roof is lit everywhere, so the shadowed column brightens too.
        assert!(
            slat_on > slat_off + 4.0,
            "{case}: open haze before the roof must glow: off={slat_off:.1}, on={slat_on:.1}"
        );

        rig.render(&scene, &cam, bare());
        assert!(!rig.composer.has_light_shaft_attachments());
    }
}

/// Shafts are carved by shadow maps: a light that casts no shadow has none to march through.
#[test]
fn light_shafts_add_nothing_when_the_light_casts_no_shadow() {
    let Some(gpu) = gpu() else { return };
    let (mut scene, cam) = slatted_roof();
    scene.directional_light = DirectionalLight::new(Vec3::Y, 1.5).with_cast_shadow(false);
    let mut rig = Rig::new(&gpu, 1);
    let off = rig.render(&scene, &cam, bare());
    let on = rig.render(&scene, &cam, bare().with_light_shafts(shafts()));
    assert!(!rig.composer.has_light_shaft_attachments());
    assert!(!rig.composer.has_lazy_stage_pipelines());
    assert_eq!(on.max_diff(&off), 0);
}

/// The shadow maps handed to the composer belong to one frame. A composer post-processed again
/// without being fed must not march the previous frame's lights or keep the atlas alive.
#[test]
fn light_shaft_sources_are_used_for_one_frame_only() {
    let Some(gpu) = gpu() else { return };
    let (mut scene, cam) = slatted_roof();
    scene.directional_light = DirectionalLight::new(Vec3::Y, 1.5).with_cast_shadow(true);
    let mut rig = Rig::new(&gpu, 1);
    rig.render(&scene, &cam, bare().with_light_shafts(shafts()));
    assert!(rig.composer.has_light_shaft_attachments());

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    rig.composer
        .encode_post(&gpu.device, &gpu.queue, &mut encoder, &cam, &rig.output);
    gpu.queue.submit([encoder.finish()]);
    assert!(
        !rig.composer.has_light_shaft_attachments(),
        "a frame without sources must not run the stage"
    );
}

/// Shaft light is marched at half resolution and blurred, so it must be kept from spreading
/// across a depth edge. A black panel stands just in front of the camera under a canopy that
/// shades the haze before it, so the panel shows no shaft light of its own, while the haze
/// beside it glows. Run with both projections, which linearize depth differently.
#[test]
fn light_shafts_do_not_bleed_onto_a_near_surface_across_its_edge() {
    let Some(gpu) = gpu() else { return };
    let eye = Vec3::new(0.0, 1.5, 6.0);
    let aspect = W as f32 / H as f32;
    let cameras = [
        (
            "perspective",
            // The panel's edge at x = 0.1 lines up with the gap between the slats behind it.
            0.1,
            PerspectiveCamera::new(0.7, aspect, 0.1, 60.0)
                .look_at(eye, UNDER_SLAT)
                .into_camera(),
        ),
        (
            "orthographic",
            0.8,
            OrthographicCamera::new(2.2, aspect, 0.1, 60.0)
                .look_at(eye, UNDER_SLAT)
                .into_camera(),
        ),
    ];
    for (name, edge_x, cam) in cameras {
        let (mut scene, _) = slatted_roof();
        scene.directional_light = DirectionalLight::new(Vec3::Y, 1.5).with_cast_shadow(true);
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(3.0, 2.0, 0.1),
                StandardMaterial::dielectric_hex(0x000000, 1.0),
            )
            .with_xyz(edge_x - 1.5, 1.5, 5.2),
        );
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(12.0, 0.1, 3.4),
                StandardMaterial::ceramic(),
            )
            .with_xyz(0.0, 3.6, 5.5),
        );
        let mut rig = Rig::new(&gpu, 1);
        let off = rig.render(&scene, &cam, bare());
        let on = rig.render(&scene, &cam, bare().with_light_shafts(shafts()));

        let [edge, y] = cam
            .project_to_screen(Vec3::new(edge_x, 1.5, 5.25), W as f32, H as f32)
            .expect("the panel edge is on screen");
        let (edge, y) = (edge.round() as u32, y.round() as u32);
        // Shaft light added three pixels inside the panel and four pixels outside it.
        let inside = on.luma(edge - 3, y) - off.luma(edge - 3, y);
        let outside = on.luma(edge + 4, y) - off.luma(edge + 4, y);
        assert!(
            outside > 40.0,
            "{name}: haze beside the panel must glow: added {outside:.1}"
        );
        assert!(
            inside.abs() < 3.0,
            "{name}: the glow must stop at the panel edge: added {inside:.1} on the panel"
        );
    }
}

#[test]
fn light_shafts_follow_a_shadow_casting_spot_light_only_when_asked() {
    let Some(gpu) = gpu() else { return };
    let (mut scene, cam) = slatted_roof();
    scene.add_spot_light(
        SpotLight::new(
            Vec3::new(0.0, 9.0, 0.0),
            Vec3::NEG_Y,
            0xffffff,
            60.0,
            30.0,
            0.6,
        )
        .with_cast_shadow(true),
    );
    let mut rig = Rig::new(&gpu, 1);
    let off = rig.render(&scene, &cam, bare());
    let on = rig.render(&scene, &cam, bare().with_light_shafts(shafts()));
    let (slat_on, gap_on) = slat_and_gap(&on, &cam);
    assert!(
        gap_on > slat_on + 12.0,
        "the spot must shine through the gap only: slat={slat_on:.1}, gap={gap_on:.1}"
    );

    let directional_only = rig.render(
        &scene,
        &cam,
        bare().with_light_shafts(shafts().with_spot_lights(false)),
    );
    assert!(!rig.composer.has_light_shaft_attachments());
    assert_eq!(directional_only.max_diff(&off), 0);
}
