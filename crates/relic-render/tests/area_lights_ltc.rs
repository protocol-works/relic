//! Metal / WebGPU integration tests for [`DiscAreaLight`] and [`TubeAreaLight`] Linearly
//! Transformed Cosine (LTC) shading, energy conservation across roughness `0.05..=0.90`,
//! cross-profile (`Lean*`, `CoatedSurface`, `FullPhysical`, `SkinnedMesh`, `SHADER_F16`) `> 55 dB`
//! PSNR parity, [`ColorHook`], [`RenderPassHook`], TAA edit tracking, and [`EmbeddedViewport::warm_scene`].

#![forbid(unsafe_code)]

use relic_core::glam::{Mat4, Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, Camera, ColorHookValues, DirectionalLight, DiscAreaLight, Geometry,
    Mesh, PerspectiveCamera, PlaneGeometry, RectAreaLight, Scene, Skeleton, SkinnedMesh,
    SphereGeometry, StandardMaterial, Texture2D, Transform, TubeAreaLight,
};
use relic_render::{
    ColorHook, EffectComposer, EmbeddedViewport, GpuContext, GpuContextOptions,
    MAX_TAA_SETTLE_FRAMES, OffscreenTarget, PostProcessConfig, RenderPassFrame, RenderPassHook,
    RenderPassSetup, RenderPassStage, Renderer, TaaConfig, TargetFormats, WarmBudget, wgpu,
};

const W: u32 = 256;
const H: u32 = 192;

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(ctx) => Some(ctx),
        Err(err) => {
            eprintln!("skipping GPU test: {err}");
            None
        }
    }
}

fn gpu_with(options: GpuContextOptions) -> Option<GpuContext> {
    match GpuContext::headless_with(options) {
        Ok(ctx) => Some(ctx),
        Err(err) => {
            eprintln!("skipping GPU test: {err}");
            None
        }
    }
}

fn luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

fn rgb_psnr_db(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut sq_err = 0.0_f64;
    let mut count = 0_usize;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for ch in 0..3 {
            let d = f64::from(pa[ch]) - f64::from(pb[ch]);
            sq_err += d * d;
            count += 1;
        }
    }
    if sq_err == 0.0 {
        return 99.0;
    }
    let mse = sq_err / (count as f64);
    10.0 * ((255.0_f64 * 255.0_f64) / mse).log10()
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

    fn peak_luma(&self) -> f32 {
        let mut peak = 0.0_f32;
        for y in 0..H {
            for x in 0..W {
                peak = peak.max(luma(self.px(x, y)));
            }
        }
        peak
    }

    fn total_luma(&self) -> f64 {
        let mut total = 0.0_f64;
        for y in 0..H {
            for x in 0..W {
                total += f64::from(luma(self.px(x, y)));
            }
        }
        total
    }

    fn highlight_extent(&self, fraction: f32) -> (f32, f32, u32) {
        let peak = self.peak_luma();
        assert!(peak > 8.0, "expected visible highlight, got peak {peak}");
        let threshold = peak * fraction;
        let (mut x0, mut x1, mut y0, mut y1, mut count) = (W, 0, H, 0, 0_u32);
        for y in 0..H {
            for x in 0..W {
                if luma(self.px(x, y)) >= threshold {
                    x0 = x0.min(x);
                    x1 = x1.max(x);
                    y0 = y0.min(y);
                    y1 = y1.max(y);
                    count += 1;
                }
            }
        }
        ((x1 - x0 + 1) as f32, (y1 - y0 + 1) as f32, count)
    }

    fn max_diff(&self, other: &Self) -> u8 {
        self.rgba
            .iter()
            .zip(&other.rgba)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0)
    }
}

struct Rig<'a> {
    gpu: &'a GpuContext,
    renderer: Renderer,
    composer: EffectComposer,
    output: OffscreenTarget,
}

impl<'a> Rig<'a> {
    fn new(gpu: &'a GpuContext) -> Self {
        let output = OffscreenTarget::new(&gpu.device, W, H, TargetFormats::single_sample());
        let renderer = Renderer::new(&gpu.device, TargetFormats::default());
        let config = PostProcessConfig::new()
            .without_ssao()
            .without_bloom()
            .without_fxaa();
        let composer = EffectComposer::with_config(&gpu.device, W, H, 1, config);
        Self {
            gpu,
            renderer,
            composer,
            output,
        }
    }

    fn render(&mut self, scene: &Scene, camera: &Camera) -> Frame {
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

fn dark_scene() -> Scene {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.0))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0));
    scene.environment_intensity = 0.0;
    scene.studio_fill_intensity = 0.0;
    scene
}

fn floor_camera() -> Camera {
    PerspectiveCamera::new(0.7, W as f32 / H as f32, 0.1, 60.0)
        .look_at(Vec3::new(0.0, 2.5, 5.0), Vec3::ZERO)
        .into_camera()
}

#[test]
fn disc_area_light_produces_soft_circular_reflection_and_honors_two_sided() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = floor_camera();

    // Top-down camera over a glossy dark floor verifies true radial symmetry of the disc reflection.
    let top_cam = PerspectiveCamera::new(0.75, 1.0, 0.1, 40.0).look_at_with_up(
        Vec3::new(0.0, 5.5, 0.0),
        Vec3::ZERO,
        Vec3::NEG_Z,
    );
    let glossy = StandardMaterial::dielectric_hex(0x060606, 0.16).with_rim(0.0);
    let mut sym_scene = dark_scene();
    sym_scene.add_mesh(Mesh::new(PlaneGeometry::new(12.0, 12.0), glossy));
    sym_scene.add_disc_area_light(DiscAreaLight::look_at(
        Vec3::new(0.0, 2.4, 0.0),
        Vec3::ZERO,
        0xffffff,
        6.0,
        1.1,
    ));
    let sym_frame = rig.render(&sym_scene, &top_cam);
    // At equal radial distances `+X`, `-X`, `+Z`, `-Z` on the floor, luminance must match closely.
    let r_probe = 0.75;
    let east = luma(sym_frame.at(&top_cam, Vec3::new(r_probe, 0.0, 0.0), 1));
    let west = luma(sym_frame.at(&top_cam, Vec3::new(-r_probe, 0.0, 0.0), 1));
    let south = luma(sym_frame.at(&top_cam, Vec3::new(0.0, 0.0, r_probe), 1));
    let north = luma(sym_frame.at(&top_cam, Vec3::new(0.0, 0.0, -r_probe), 1));
    assert!(east > 35.0, "disc reflection is bright: {east}");
    for sample in [west, south, north] {
        assert!(
            (sample - east).abs() <= 4.0,
            "circular disc reflection is radially symmetric: east={east}, sample={sample}"
        );
    }

    // Area scaling & two-sided behavior on a matte floor.
    let matte = StandardMaterial::dielectric_hex(0xffffff, 0.88).with_rim(0.0);
    let mut scene = dark_scene();
    scene.add_mesh(Mesh::new(PlaneGeometry::new(12.0, 12.0), matte));
    scene.add_disc_area_light(DiscAreaLight::from_hex(
        Vec3::Y * 2.2,
        Vec3::NEG_Y,
        0xffffff,
        3.0,
        0.5,
    ));
    let small_luma = luma(rig.render(&scene, &cam).at(&cam, Vec3::ZERO, 2));

    scene.disc_area_lights_mut()[0] =
        DiscAreaLight::from_hex(Vec3::Y * 2.2, Vec3::NEG_Y, 0xffffff, 3.0, 1.1);
    let down_frame = rig.render(&scene, &cam);
    let large_luma = luma(down_frame.at(&cam, Vec3::ZERO, 2));
    assert!(
        large_luma > small_luma * 2.0,
        "larger disc emits proportionally more flux: {large_luma} vs {small_luma}"
    );

    // Flipping a one-sided disc upward leaves the floor dark.
    scene.disc_area_lights_mut()[0] =
        DiscAreaLight::from_hex(Vec3::Y * 2.2, Vec3::Y, 0xffffff, 3.0, 1.1);
    let back_luma = luma(rig.render(&scene, &cam).at(&cam, Vec3::ZERO, 2));
    assert!(
        back_luma < 1.5,
        "one-sided disc emits nothing from back: {back_luma}"
    );

    // Enabling `two_sided` restores full emission from the back face matching the front face!
    scene.disc_area_lights_mut()[0] =
        DiscAreaLight::from_hex(Vec3::Y * 2.2, Vec3::Y, 0xffffff, 3.0, 1.1).with_two_sided(true);
    let two_sided_frame = rig.render(&scene, &cam);
    assert!(
        two_sided_frame.max_diff(&down_frame) <= 1,
        "two-sided back face matches front face within 1 LSB (diff={})",
        two_sided_frame.max_diff(&down_frame)
    );
}

#[test]
fn tube_area_light_produces_razor_sharp_elongated_glossy_highlights_and_handles_horizon_and_sphere_limit()
 {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = floor_camera();

    let dark_marble = StandardMaterial::metal_hex(0xd8dde6, 0.07).with_rim(0.0);
    let mut scene = dark_scene();
    scene.add_mesh(Mesh::new(PlaneGeometry::new(14.0, 14.0), dark_marble));

    // Horizontal neon bar along +X produces a wide, razor-thin horizontal highlight.
    scene.add_tube_area_light(TubeAreaLight::from_endpoints(
        Vec3::new(-2.4, 1.8, -2.2),
        Vec3::new(2.4, 1.8, -2.2),
        0xffffff,
        8.0,
        0.07,
    ));
    let (horiz_w, horiz_h, _) = rig.render(&scene, &cam).highlight_extent(0.45);

    // Longitudinal neon bar along Z produces a tall vertical highlight on the glossy floor.
    scene.tube_area_lights_mut()[0] = TubeAreaLight::from_endpoints(
        Vec3::new(0.0, 1.8, -4.4),
        Vec3::new(0.0, 1.8, -0.4),
        0xffffff,
        8.0,
        0.07,
    );
    let (depth_w, depth_h, _) = rig.render(&scene, &cam).highlight_extent(0.45);

    assert!(
        horiz_w > horiz_h * 2.5,
        "horizontal neon bar produces elongated wide highlight: {horiz_w}x{horiz_h}"
    );
    assert!(
        depth_h > depth_w * 1.6 && horiz_w > depth_w * 2.2,
        "rotated neon bar flips highlight orientation: horiz={horiz_w}x{horiz_h}, depth={depth_w}x{depth_h}"
    );

    // Vertical tube piercing right through the `y = 0` horizon (`y = -2.0..+2.2`) clips cleanly
    // with zero NaNs or blackouts.
    scene.tube_area_lights_mut()[0] = TubeAreaLight::from_endpoints(
        Vec3::new(0.0, -2.0, -1.5),
        Vec3::new(0.0, 2.2, -1.5),
        0x38e8ff,
        9.0,
        0.08,
    );
    let horizon_frame = rig.render(&scene, &cam);
    assert!(
        horizon_frame.peak_luma() > 50.0,
        "horizon-straddling vertical neon tube lights glossy floor cleanly"
    );

    // Zero-length tube (`length = 0`) emits 360 degrees omnidirectionally like a sphere area light.
    let mut omni = dark_scene();
    let matte = StandardMaterial::dielectric_hex(0xffffff, 0.85).with_rim(0.0);
    omni.add_mesh(Mesh::new(PlaneGeometry::new(10.0, 10.0), matte));
    omni.add_mesh(
        Mesh::new(PlaneGeometry::new(10.0, 10.0), matte)
            .with_xyz(0.0, 4.0, 0.0)
            .with_rotation(Quat::from_rotation_x(std::f32::consts::PI)),
    );
    omni.add_tube_area_light(TubeAreaLight::new(
        Vec3::Y * 2.0,
        Vec3::X,
        0xffffff,
        5.0,
        0.0,
        0.45,
    ));
    let side_cam = PerspectiveCamera::new(0.8, W as f32 / H as f32, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 2.0, 7.5), Vec3::new(0.0, 2.0, 0.0))
        .into_camera();
    let omni_frame = rig.render(&omni, &side_cam);
    let floor_l = luma(omni_frame.at(&side_cam, Vec3::new(0.0, 0.0, 0.0), 2));
    let ceil_l = luma(omni_frame.at(&side_cam, Vec3::new(0.0, 4.0, 0.0), 2));
    assert!(
        floor_l > 40.0 && (floor_l - ceil_l).abs() <= 3.0,
        "{floor_l} vs {ceil_l}"
    );
}

#[test]
fn roughness_sweep_0_05_to_0_90_broadens_highlights_and_conserves_energy() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = floor_camera();

    let roughnesses = [0.05_f32, 0.15, 0.35, 0.65, 0.90];
    let mut tube_peaks = Vec::new();
    let mut tube_pixels = Vec::new();
    let mut disc_peaks = Vec::new();
    let mut disc_pixels = Vec::new();

    for &roughness in &roughnesses {
        // Pure specular conductor (`metallic = 1`, moderate intensity `1.2` so AgX stays far from
        // hard clipping) isolates the GGX LTC specular integral across `0.05..=0.90`.
        let metal = StandardMaterial::metal_hex(0xffffff, roughness).with_rim(0.0);

        let mut tube_scene = dark_scene();
        tube_scene.add_mesh(Mesh::new(PlaneGeometry::new(14.0, 14.0), metal));
        tube_scene.add_tube_area_light(TubeAreaLight::from_endpoints(
            Vec3::new(-1.8, 2.0, -2.4),
            Vec3::new(1.8, 2.0, -2.4),
            0xffffff,
            1.4,
            0.09,
        ));
        let tf = rig.render(&tube_scene, &cam);
        let (_, _, t_px) = tf.highlight_extent(0.35);
        tube_peaks.push(tf.peak_luma());
        tube_pixels.push(t_px);

        let mut disc_scene = dark_scene();
        disc_scene.add_mesh(Mesh::new(PlaneGeometry::new(14.0, 14.0), metal));
        disc_scene.add_disc_area_light(DiscAreaLight::look_at(
            Vec3::new(0.0, 2.2, -2.4),
            Vec3::new(0.0, 0.0, 0.4),
            0xffffff,
            1.4,
            0.55,
        ));
        let df = rig.render(&disc_scene, &cam);
        let (_, _, d_px) = df.highlight_extent(0.35);
        disc_peaks.push(df.peak_luma());
        disc_pixels.push(d_px);

        // White-furnace passive energy bound: under a giant hemisphere-filling disc of unit
        // radiance (`intensity = 1.0`), outgoing radiance on any passive metal/dielectric/coated
        // surface must never blow up past the unit-radiance ceiling.
        let coated = StandardMaterial::dielectric_hex(0xffffff, roughness)
            .with_clearcoat(1.0, roughness)
            .with_sheen(1.0, roughness, 0xffffff)
            .with_rim(0.0);
        let mut furnace = dark_scene();
        furnace.add_mesh(Mesh::new(PlaneGeometry::new(10.0, 10.0), metal));
        furnace.add_disc_area_light(DiscAreaLight::from_linear(
            Vec3::Y * 0.5,
            Vec3::NEG_Y,
            [1.0, 1.0, 1.0],
            1.0,
            60.0,
        ));
        let metal_furnace = luma(rig.render(&furnace, &cam).at(&cam, Vec3::ZERO, 2));
        let mut coated_furnace_scene = dark_scene();
        coated_furnace_scene.add_mesh(Mesh::new(PlaneGeometry::new(10.0, 10.0), coated));
        coated_furnace_scene.add_disc_area_light(DiscAreaLight::from_linear(
            Vec3::Y * 0.5,
            Vec3::NEG_Y,
            [1.0, 1.0, 1.0],
            1.0,
            60.0,
        ));
        let coated_furnace = luma(
            rig.render(&coated_furnace_scene, &cam)
                .at(&cam, Vec3::ZERO, 2),
        );
        // Unit linear radiance `[1, 1, 1]` through default exposure `1.0` + AgX tone mapping maps
        // to ~206 sRGB (never saturating at 255 unless energy conservation is violated).
        assert!(
            (150.0..=222.0).contains(&metal_furnace) && (150.0..=232.0).contains(&coated_furnace),
            "roughness {roughness}: passive furnace conserved energy (metal={metal_furnace}, coated={coated_furnace})"
        );
    }

    // Peak highlight drops monotonically while spatial footprint widens across `0.05..=0.90`.
    for w in tube_peaks.windows(2) {
        assert!(
            w[0] > w[1],
            "tube peak decreases with roughness: {tube_peaks:?}"
        );
    }
    for w in disc_peaks.windows(2) {
        assert!(
            w[0] > w[1],
            "disc peak decreases with roughness: {disc_peaks:?}"
        );
    }
    assert!(
        *tube_pixels.last().expect("last") > tube_pixels[0] * 3,
        "roughness broadens tube highlight footprint: {tube_pixels:?}"
    );
    assert!(
        *disc_pixels.last().expect("last") > disc_pixels[0] * 3,
        "roughness broadens disc highlight footprint: {disc_pixels:?}"
    );
}

fn add_combined_ltc_rig(scene: &mut Scene) {
    scene.add_rect_area_light(RectAreaLight::look_at(
        Vec3::new(-2.4, 3.0, 2.2),
        Vec3::ZERO,
        0xfff0d8,
        3.2,
        1.8,
        1.2,
    ));
    scene.add_disc_area_light(
        DiscAreaLight::look_at(Vec3::new(2.2, 2.8, 1.8), Vec3::ZERO, 0xa8d8ff, 3.8, 0.95)
            .with_two_sided(true),
    );
    scene.add_tube_area_light(TubeAreaLight::from_endpoints(
        Vec3::new(-2.2, 1.6, -2.0),
        Vec3::new(2.2, 1.6, -2.0),
        0xff5c98,
        5.5,
        0.08,
    ));
    scene.add_tube_area_light(TubeAreaLight::from_endpoints(
        Vec3::new(0.4, 2.4, -0.8),
        Vec3::new(2.6, 0.9, 1.4),
        0x48f0d0,
        4.5,
        0.06,
    ));
}

#[test]
fn lean_coated_physical_skinned_and_shader_f16_exceed_55_db_psnr_under_rect_disc_and_tube_lights() {
    let Some(gpu_f32) = gpu_with(GpuContextOptions::default()) else {
        return;
    };
    let Some(gpu_f16) = gpu_with(GpuContextOptions::default().with_shader_f16(true)) else {
        return;
    };
    let cam = PerspectiveCamera::new(0.68, W as f32 / H as f32, 0.1, 60.0)
        .look_at(Vec3::new(0.2, 2.1, 5.2), Vec3::new(0.0, 0.2, 0.0))
        .into_camera();

    let build_profile_scene = |ior: f32, force_full_irid: bool, coated: bool| {
        let mut scene = dark_scene();
        let checker = scene.add_texture(Texture2D::checkerboard(32, 4, 0xd8dde8, 0x424a58));
        add_combined_ltc_rig(&mut scene);

        let wrap = |m: StandardMaterial| {
            let mut out = m.with_ior(ior).with_rim(0.0);
            if coated {
                out = out
                    .with_clearcoat(0.65, 0.14)
                    .with_sheen(0.4, 0.45, 0xbfd8ff);
            }
            if force_full_irid {
                // `1e-5` iridescence routes to `FullPhysical` while altering F0 by `< 1e-5`.
                out = out.with_iridescence(1e-5, 1.3);
            }
            out
        };

        scene.add_mesh(
            Mesh::new(
                PlaneGeometry::new(12.0, 12.0),
                wrap(StandardMaterial::dielectric_hex(0xc8ced8, 0.22).with_albedo_map(checker)),
            )
            .with_xyz(0.0, -0.6, 0.0),
        );
        scene.add_mesh(
            Mesh::new(
                SphereGeometry::new(0.75, 36),
                wrap(StandardMaterial::gold()),
            )
            .with_xyz(-1.1, 0.25, 0.1),
        );
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(1.1, 1.1, 1.1),
                wrap(StandardMaterial::dielectric_hex(0xb84838, 0.34)),
            )
            .with_xyz(1.1, 0.2, -0.1)
            .with_rotation(Quat::from_rotation_y(0.45)),
        );
        scene
    };

    let mut rig32 = Rig::new(&gpu_f32);
    let mut rig16 = Rig::new(&gpu_f16);

    // 1. LeanUntextured + LeanTextured (`ior = 1.5`) vs FullPhysical (`ior = 1.5 + 1 ULP`):
    let lean_scene = build_profile_scene(1.5, false, false);
    let phys_scene = build_profile_scene(f32::from_bits(1.5_f32.to_bits() + 1), true, false);
    let lean_f32 = rig32.render(&lean_scene, &cam);
    let phys_f32 = rig32.render(&phys_scene, &cam);
    assert!(lean_f32.total_luma() > 500_000.0);
    let psnr_lean_phys = rgb_psnr_db(&lean_f32.rgba, &phys_f32.rgba);
    assert!(
        psnr_lean_phys > 55.0,
        "Lean vs FullPhysical PSNR {psnr_lean_phys:.2} dB <= 55 dB"
    );

    // 2. CoatedSurface vs FullPhysical (with clearcoat + sheen active!):
    let coated_scene = build_profile_scene(1.5, false, true);
    let coated_full_scene = build_profile_scene(1.5, true, true);
    let coated_f32 = rig32.render(&coated_scene, &cam);
    let coated_full_f32 = rig32.render(&coated_full_scene, &cam);
    let psnr_coated_phys = rgb_psnr_db(&coated_f32.rgba, &coated_full_f32.rgba);
    assert!(
        psnr_coated_phys > 55.0,
        "CoatedSurface vs FullPhysical PSNR {psnr_coated_phys:.2} dB <= 55 dB"
    );

    // 3. `f32` vs `SHADER_F16` parity across Lean, CoatedSurface, and FullPhysical:
    for (name, sc, ref_frame) in [
        ("Lean f16", &lean_scene, &lean_f32),
        ("Coated f16", &coated_scene, &coated_f32),
        ("FullPhysical f16", &coated_full_scene, &coated_full_f32),
    ] {
        let f16_frame = rig16.render(sc, &cam);
        let psnr = rgb_psnr_db(&ref_frame.rgba, &f16_frame.rgba);
        assert!(psnr > 55.0, "{name} vs f32 PSNR {psnr:.2} dB <= 55 dB");
    }

    // 4. Plain `Mesh` vs bind-pose `SkinnedMesh` (both Lean and FullPhysical):
    for mat in [
        StandardMaterial::metal_hex(0xd8dde6, 0.18).with_rim(0.0),
        StandardMaterial::metal_hex(0xd8dde6, 0.22)
            .with_clearcoat(0.8, 0.1)
            .with_iridescence(0.7, 1.5)
            .with_rim(0.0),
    ] {
        let sphere = SphereGeometry::new(1.0, 40).to_mesh_data();
        let mut plain_sc = dark_scene();
        add_combined_ltc_rig(&mut plain_sc);
        plain_sc.add_mesh(Mesh::new(Geometry::custom(sphere.clone()), mat));

        let mut skin_sc = dark_scene();
        add_combined_ltc_rig(&mut skin_sc);
        let joint = skin_sc.add_group("root", Transform::IDENTITY);
        let vcount = sphere.vertices.len();
        skin_sc.add_skinned_mesh(SkinnedMesh::new(
            sphere,
            vec![[0, 0, 0, 0]; vcount],
            vec![[1.0, 0.0, 0.0, 0.0]; vcount],
            Skeleton::new(vec![joint], vec![Mat4::IDENTITY]),
            mat,
        ));

        let plain_f = rig32.render(&plain_sc, &cam);
        let skin_f = rig32.render(&skin_sc, &cam);
        let psnr_skin = rgb_psnr_db(&plain_f.rgba, &skin_f.rgba);
        assert!(
            psnr_skin > 60.0,
            "Skinned vs Plain PSNR {psnr_skin:.2} dB <= 60 dB"
        );
    }
}

#[test]
fn color_hook_render_pass_hook_warm_scene_and_taa_edits_work_with_disc_and_tube_lights() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let Some(gpu) = gpu() else { return };
    let (device, queue) = (&gpu.device, &gpu.queue);

    let mut scene = dark_scene();
    scene.add_mesh(Mesh::new(
        PlaneGeometry::new(10.0, 10.0),
        StandardMaterial::dielectric_hex(0xd0d4dc, 0.25).with_rim(0.0),
    ));
    // Pure red disc + pure red tube so a R<->B channel-swap ColorHook clearly turns the output blue!
    scene.add_disc_area_light(DiscAreaLight::look_at(
        Vec3::new(-1.2, 2.4, 0.0),
        Vec3::ZERO,
        0xff1010,
        4.0,
        0.9,
    ));
    scene.add_tube_area_light(TubeAreaLight::from_endpoints(
        Vec3::new(0.4, 1.8, -1.5),
        Vec3::new(2.2, 1.8, 1.5),
        0xff1010,
        5.0,
        0.08,
    ));

    let post = PostProcessConfig::new()
        .without_ssao()
        .without_bloom()
        .with_taa(TaaConfig::new());
    let formats = TargetFormats::single_sample();
    let mut viewport = EmbeddedViewport::with_formats_and_post(device, formats, Some(post));
    let hook = ColorHook::new(
        "fn color_hook(rgb: vec3<f32>, _at: vec4<f32>) -> vec3<f32> { \
            return rgb.bgr * color_hook_data.values[0].rgb; \
         }",
    )
    .expect("valid color hook");
    viewport.renderer_mut().set_color_hook(Some(hook));

    let pass_runs = Arc::new(AtomicUsize::new(0));
    let pass_counter = Arc::clone(&pass_runs);
    struct HdrGainPass {
        runs: Arc<AtomicUsize>,
        pipeline: Option<wgpu::RenderPipeline>,
    }
    impl RenderPassHook for HdrGainPass {
        fn label(&self) -> &'static str {
            "ltc-hdr-gain"
        }
        fn build(&mut self, device: &wgpu::Device, setup: &RenderPassSetup<'_>) {
            let depth = if setup.depth_samples == 1 {
                "texture_depth_2d"
            } else {
                "texture_depth_multisampled_2d"
            };
            let wgsl = format!(
                "@group(0) @binding(0) var color: texture_2d<f32>;\n\
                 @group(0) @binding(1) var _depth: {depth};\n\
                 @group(0) @binding(2) var _samp: sampler;\n\
                 @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{\n\
                     return vec4<f32>(f32(i / 2u) * 4.0 - 1.0, f32(i % 2u) * 4.0 - 1.0, 0.0, 1.0);\n\
                 }}\n\
                 @fragment fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {{\n\
                     let c = textureLoad(color, vec2<i32>(at.xy), 0);\n\
                     return vec4<f32>(c.rgb * 1.25, c.a);\n\
                 }}"
            );
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("ltc-hdr-gain"),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("ltc-hdr-gain"),
                bind_group_layouts: &[Some(setup.input_layout)],
                immediate_size: 0,
            });
            self.pipeline = Some(
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("ltc-hdr-gain"),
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
                }),
            );
        }
        fn encode(&mut self, frame: &mut RenderPassFrame<'_>) {
            self.runs.fetch_add(1, Ordering::Relaxed);
            let pipeline = self.pipeline.as_ref().expect("built before encode");
            let mut pass = frame.begin();
            pass.set_pipeline(pipeline);
            pass.draw(0..3, 0..1);
        }
    }
    viewport.add_render_pass(
        RenderPassStage::BeforeBloom,
        HdrGainPass {
            runs: pass_counter,
            pipeline: None,
        },
    );

    // Warm the viewport completely before frame 0.
    let progress = viewport.warm_scene(device, queue, &scene, WarmBudget::unlimited());
    assert!(progress.complete);
    let pipelines_after_warm = viewport.renderer().compiled_pipeline_count();

    scene.set_color_hook_values(Some(ColorHookValues::new([[0.0, 0.0, 2.0, 1.0]])));
    let cam = floor_camera();
    let render_once = |vp: &mut EmbeddedViewport, sc: &Scene| {
        let mut enc = device.create_command_encoder(&Default::default());
        vp.encode_frame(device, queue, &mut enc, sc, &cam, 128, 96, formats.color);
        queue.submit([enc.finish()]);
    };

    render_once(&mut viewport, &scene);
    assert!(
        pass_runs.load(Ordering::Relaxed) >= 1,
        "active RenderPassHook encoded HDR pass over DiscAreaLight + TubeAreaLight output"
    );
    let pipelines_after_f0 = viewport.renderer().compiled_pipeline_count();
    // Updating `ColorHookValues` compiles zero extra pipelines!
    scene.set_color_hook_values(Some(ColorHookValues::new([[1.0, 1.0, 1.5, 1.0]])));
    render_once(&mut viewport, &scene);
    assert_eq!(
        viewport.renderer().compiled_pipeline_count(),
        pipelines_after_f0
    );
    let _ = pipelines_after_warm;

    let rgba = viewport
        .target()
        .expect("viewport target")
        .read_rgba(device, queue)
        .expect("readback");
    let mut blue_dominant = 0_usize;
    for px in rgba.as_chunks::<4>().0 {
        if px[2] > 40 && px[2] > px[0].saturating_mul(2) {
            blue_dominant += 1;
        }
    }
    assert!(
        blue_dominant > 200,
        "ColorHook swapped red disc/tube illumination into blue ({blue_dominant} blue pixels)"
    );

    // Converge TAA, then mutate `DiscAreaLight` and `TubeAreaLight` and confirm TAA detects both!
    for _ in 0..=MAX_TAA_SETTLE_FRAMES {
        render_once(&mut viewport, &scene);
    }
    assert!(
        !viewport.taa_settling(),
        "TAA settled on static disc + tube scene"
    );

    scene.disc_area_lights_mut()[0].radius = 1.4;
    render_once(&mut viewport, &scene);
    assert!(
        viewport.taa_settling(),
        "DiscAreaLight edit restarts TAA accumulation"
    );

    for _ in 0..=MAX_TAA_SETTLE_FRAMES {
        render_once(&mut viewport, &scene);
    }
    assert!(!viewport.taa_settling());

    scene.tube_area_lights_mut()[0].length = 4.2;
    render_once(&mut viewport, &scene);
    assert!(
        viewport.taa_settling(),
        "TubeAreaLight edit restarts TAA accumulation"
    );
}

#[test]
fn disabled_disc_and_tube_lights_preserve_bit_exact_rect_output_and_measure_gpu_timing() {
    use std::time::Instant;

    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = floor_camera();

    let mut rect_only = dark_scene();
    rect_only.add_mesh(Mesh::new(
        PlaneGeometry::new(14.0, 14.0),
        StandardMaterial::dielectric_hex(0x222630, 0.14).with_clearcoat(0.5, 0.08),
    ));
    rect_only.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.8, 48),
            StandardMaterial::brushed_metal(0xd0d4dc, 0.25, 0.8),
        )
        .with_xyz(-1.2, 0.8, 0.0),
    );
    rect_only.add_rect_area_light(RectAreaLight::look_at(
        Vec3::new(-1.8, 3.2, 2.0),
        Vec3::ZERO,
        0xfff0dc,
        4.0,
        2.2,
        1.3,
    ));
    rect_only.add_rect_area_light(RectAreaLight::look_at(
        Vec3::new(2.2, 2.4, 1.5),
        Vec3::ZERO,
        0x90c8ff,
        3.0,
        1.4,
        1.8,
    ));
    let baseline_frame = rig.render(&rect_only, &cam);

    let mut with_disabled = rect_only.clone();
    with_disabled.add_disc_area_light(DiscAreaLight::look_at(
        Vec3::Y * 3.0,
        Vec3::ZERO,
        0xffffff,
        0.0,
        1.2,
    ));
    with_disabled.add_tube_area_light(TubeAreaLight::from_endpoints(
        Vec3::new(-2.0, 1.5, -1.0),
        Vec3::new(2.0, 1.5, -1.0),
        0x38ecff,
        0.0,
        0.07,
    ));
    let disabled_frame = rig.render(&with_disabled, &cam);
    assert_eq!(
        baseline_frame.max_diff(&disabled_frame),
        0,
        "zero-intensity disc/tube lights add zero GPU lights and preserve bit-exact RectAreaLight pixels"
    );

    // Measure GPU frame latency at 1600x900 across 40 warmed frames (`device.poll` synced).
    let (bw, bh) = (1600_u32, 900_u32);
    let out = OffscreenTarget::new(&gpu.device, bw, bh, TargetFormats::single_sample());
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let mut composer = EffectComposer::with_config(
        &gpu.device,
        bw,
        bh,
        4,
        PostProcessConfig::new().without_ssao(),
    );
    let bench_cam = PerspectiveCamera::new(0.62, bw as f32 / bh as f32, 0.1, 60.0)
        .look_at(Vec3::new(0.0, 2.6, 6.2), Vec3::new(0.0, 0.6, 0.0))
        .into_camera();

    let mut full_ltc = rect_only.clone();
    full_ltc.add_disc_area_light(DiscAreaLight::look_at(
        Vec3::new(0.2, 3.6, -0.3),
        Vec3::ZERO,
        0xdceeff,
        4.5,
        0.95,
    ));
    full_ltc.add_disc_area_light(
        DiscAreaLight::look_at(Vec3::new(-2.6, 2.5, -2.2), Vec3::ZERO, 0xffcfa8, 3.5, 0.65)
            .with_two_sided(true),
    );
    full_ltc.add_tube_area_light(TubeAreaLight::from_endpoints(
        Vec3::new(0.6, 2.4, -0.4),
        Vec3::new(3.6, 2.0, 0.3),
        0x36ecff,
        6.0,
        0.065,
    ));
    full_ltc.add_tube_area_light(TubeAreaLight::from_endpoints(
        Vec3::new(4.2, 0.5, 0.8),
        Vec3::new(3.6, 2.1, -0.1),
        0xff3e96,
        6.5,
        0.055,
    ));
    full_ltc.add_tube_area_light(TubeAreaLight::from_endpoints(
        Vec3::new(-2.8, 0.6, -2.6),
        Vec3::new(2.8, 0.6, -2.6),
        0xffa438,
        4.5,
        0.05,
    ));

    let mut measure_median_ms = |sc: &Scene| -> f64 {
        for _ in 0..10 {
            renderer.render_with_composer(
                &mut composer,
                &gpu.device,
                &gpu.queue,
                sc,
                &bench_cam,
                &out,
            );
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("device poll");
        }
        let mut samples = Vec::with_capacity(32);
        for _ in 0..32 {
            let t0 = Instant::now();
            renderer.render_with_composer(
                &mut composer,
                &gpu.device,
                &gpu.queue,
                sc,
                &bench_cam,
                &out,
            );
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("device poll");
            samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        samples.sort_by(f64::total_cmp);
        samples[samples.len() / 2]
    };

    let no_area_scene = {
        let mut sc = rect_only.clone();
        sc.clear_extra_lights();
        sc
    };
    let ms_no_area = measure_median_ms(&no_area_scene);
    let ms_rect_only = measure_median_ms(&rect_only);
    let ms_full_ltc = measure_median_ms(&full_ltc);
    eprintln!(
        "1600x900 4xMSAA HDR+Bloom GPU median: 0 area={ms_no_area:.3} ms | 2 Rect={ms_rect_only:.3} ms | 7 LTC (2R+2D+3T)={ms_full_ltc:.3} ms"
    );
}
