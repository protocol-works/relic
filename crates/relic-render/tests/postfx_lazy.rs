//! GPU tests for [`EffectComposer`]'s lazy, opt-in stages: contact shadows, screen-space
//! reflections, depth-of-field bokeh, and SMAA.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DirectionalLight, Mesh, PerspectiveCamera, PlaneGeometry,
    Scene, StandardMaterial,
};
use relic_render::{
    BokehConfig, ContactShadowConfig, EffectComposer, GpuContext, OffscreenTarget,
    PostProcessConfig, Renderer, SmaaConfig, SsrConfig, TargetFormats,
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
    assert!(!rig.composer.has_smaa_attachments());
    assert!(!rig.composer.needs_scene_depth());

    let all = PostProcessConfig::new()
        .with_contact_shadows(ContactShadowConfig::new())
        .with_ssr(SsrConfig::new())
        .with_bokeh(BokehConfig::new())
        .with_smaa(SmaaConfig::new());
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

    // Resizing while enabled reallocates at the new size and still renders.
    rig.render(&scene, &cam, all);
    let big = rig.composer.estimated_post_attachment_bytes();
    rig.composer.ensure_size(&rig.gpu.device, W / 2, H / 2);
    assert!(!rig.composer.has_ssr_attachments());
    rig.composer.ensure_size(&rig.gpu.device, W, H);
    rig.render(&scene, &cam, all);
    assert_eq!(rig.composer.estimated_post_attachment_bytes(), big);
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
