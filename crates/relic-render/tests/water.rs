//! Water surfaces (`Water`): ripples break up what the water reflects and move with the
//! scene's time and the surface's flow; the bed shows through shallow water and deep water
//! hides it; the water fades out along its shore; the sun glitters on it; and without a planar
//! reflection it reflects the scene's backdrop. At most `MAX_WATER_REFLECTIONS` waters draw a
//! mirrored view, and those views are released once the water is gone.
//!
//! Skips (passes) when no GPU adapter is available.

use relic_core::glam::{Quat, Vec2, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DirectionalLight, EnvPreset, Mesh, OrthographicCamera,
    PerspectiveCamera, PhysicalMaterial, PlaneGeometry, RenderTarget, Scene, StandardMaterial,
    Water, WaterCourse, WaterSection, WaterSurface, WaveLayer,
};
use relic_render::{
    GpuContext, GpuContextOptions, MAX_WATER_REFLECTIONS, OffscreenTarget, Renderer, TargetFormats,
};

const SIZE: u32 = 96;

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

/// A scene with no sun, no ambient light and a black backdrop.
fn dark_scene() -> Scene {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.0))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0));
    scene.environment_intensity = 0.0;
    scene
}

/// Looks across the water from just above it, towards `-Z`.
fn low_camera() -> Camera {
    PerspectiveCamera::new(0.9, 1.0, 0.1, 100.0)
        .look_at(Vec3::new(0.0, 1.2, 6.0), Vec3::new(0.0, 0.4, 0.0))
        .into_camera()
}

/// Looks straight down at the `2 × 2` square around the origin.
fn top_down() -> Camera {
    OrthographicCamera::new(1.0, 1.0, 0.1, 25.0).look_at_with_up(
        Vec3::new(0.0, 10.0, 0.0),
        Vec3::ZERO,
        Vec3::NEG_Z,
    )
}

/// Water with no ripples at all: a flat sheet.
fn still() -> WaterSurface {
    let flat = WaveLayer::new(Vec2::X, 1.0, 0.0).with_strength(0.0);
    WaterSurface::lake().with_layer(0, flat).with_layer(1, flat)
}

struct Frame(Vec<u8>);

impl Frame {
    fn draw(
        gpu: &GpuContext,
        scene: &Scene,
        camera: &Camera,
        formats: TargetFormats,
        linear: bool,
    ) -> Self {
        let target = OffscreenTarget::new(&gpu.device, SIZE, SIZE, formats);
        let mut renderer = Renderer::new(&gpu.device, formats);
        renderer.set_hdr_output(linear);
        renderer.render(&gpu.device, &gpu.queue, scene, camera, &target);
        Self(
            target
                .read_rgba(&gpu.device, &gpu.queue)
                .expect("read back the frame"),
        )
    }

    /// The frame as displayed: tone mapped by the direct output path.
    fn render(gpu: &GpuContext, scene: &Scene, camera: &Camera) -> Self {
        Self::draw(gpu, scene, camera, TargetFormats::default(), false)
    }

    /// The frame's radiance, clipped to `[0, 1]`: the colours of water and bed as they are, before
    /// the display transform mixes the channels.
    fn radiance(gpu: &GpuContext, scene: &Scene, camera: &Camera) -> Self {
        Self::radiance_with(gpu, scene, camera, TargetFormats::default())
    }

    fn radiance_with(
        gpu: &GpuContext,
        scene: &Scene,
        camera: &Camera,
        formats: TargetFormats,
    ) -> Self {
        Self::draw(gpu, scene, camera, formats, true)
    }

    fn pixel(&self, px: u32, py: u32) -> [f32; 3] {
        let i = ((py.min(SIZE - 1) * SIZE + px.min(SIZE - 1)) * 4) as usize;
        [
            f32::from(self.0[i]),
            f32::from(self.0[i + 1]),
            f32::from(self.0[i + 2]),
        ]
    }

    /// Color at the ground point `(x, 0, z)` under [`top_down`].
    fn at(&self, x: f32, z: f32) -> [f32; 3] {
        self.pixel(
            ((x * 0.5 + 0.5) * SIZE as f32) as u32,
            ((z * 0.5 + 0.5) * SIZE as f32) as u32,
        )
    }

    /// Mean absolute difference per channel between the lower halves of two frames, where the
    /// water is under [`low_camera`].
    fn water_difference(&self, other: &Self) -> f32 {
        let start = (SIZE / 2 * SIZE * 4) as usize;
        let sum: u64 = self.0[start..]
            .iter()
            .zip(&other.0[start..])
            .map(|(a, b)| u64::from(a.abs_diff(*b)))
            .sum();
        sum as f32 / (self.0.len() - start) as f32
    }

    /// Number of pixels in the lower half that `is` accepts.
    fn count_in_water(&self, is: impl Fn([f32; 3]) -> bool) -> usize {
        (SIZE / 2..SIZE)
            .flat_map(|y| (0..SIZE).map(move |x| (x, y)))
            .filter(|&(x, y)| is(self.pixel(x, y)))
            .count()
    }
}

/// A glowing green post standing in black water under [`low_camera`], reflected by `surface`.
fn post_scene(surface: WaterSurface, time: f32) -> Scene {
    let mut scene = dark_scene();
    scene.time = time;
    scene.add(
        Mesh::new(
            BoxGeometry::new(0.6, 4.0, 0.6),
            StandardMaterial::dielectric_hex(0x00ff00, 1.0)
                .with_rim(0.0)
                .with_emissive(1.0),
        )
        .with_xyz(0.0, 2.0, -2.0),
    );
    scene.add_water(
        Water::new(40.0, 40.0).with_surface(
            surface
                .with_planar_reflection(true)
                .with_resolution_scale(1.0)
                .with_reflectivity(1.0)
                .with_colors_hex(0x000000, 0x000000),
        ),
    );
    scene
}

fn is_green(c: [f32; 3]) -> bool {
    c[1] > 120.0 && c[0] < 60.0 && c[2] < 60.0
}

#[test]
fn ripples_break_up_the_mirror_image_of_the_scene() {
    let Some(gpu) = gpu() else { return };
    let mirror = Frame::radiance(&gpu, &post_scene(still(), 0.0), &low_camera());
    let rippled = Frame::radiance(&gpu, &post_scene(WaterSurface::lake(), 0.0), &low_camera());

    // Still water mirrors the post as a clean column under it.
    let column = mirror.count_in_water(is_green);
    assert!(column > 40, "still water reflects the post: {column} px");
    let centre = mirror.pixel(SIZE / 2, SIZE * 3 / 4);
    assert!(
        is_green(centre),
        "the reflection lies under the post: {centre:?}"
    );

    // Ripples keep the reflection but move its light around.
    let broken = rippled.count_in_water(|c| c[1] > 40.0);
    assert!(
        broken > 40,
        "rippled water still reflects the post: {broken} px"
    );
    let difference = mirror.water_difference(&rippled);
    assert!(
        difference > 2.0,
        "ripples distort the reflection: {difference}"
    );
}

#[test]
fn ripples_move_with_scene_time_and_with_the_flow() {
    let Some(gpu) = gpu() else { return };
    let camera = low_camera();
    let lake = WaterSurface::lake();
    let start = Frame::render(&gpu, &post_scene(lake, 0.0), &camera);
    let again = Frame::render(&gpu, &post_scene(lake, 0.0), &camera);
    let later = Frame::render(&gpu, &post_scene(lake, 1.5), &camera);
    assert_eq!(start.0, again.0, "the same time shows the same water");
    let moved = start.water_difference(&later);
    assert!(moved > 1.0, "the ripples travel as time passes: {moved}");

    // A current changes nothing at time zero and carries the ripples afterwards.
    let flowing = lake.with_flow(Vec2::new(0.0, 1.0));
    let flow_start = Frame::render(&gpu, &post_scene(flowing, 0.0), &camera);
    let flow_later = Frame::render(&gpu, &post_scene(flowing, 1.5), &camera);
    assert_eq!(start.0, flow_start.0);
    let carried = later.water_difference(&flow_later);
    assert!(carried > 1.0, "the current carries the ripples: {carried}");
}

/// A white bed under [`top_down`] that slopes down towards `-X`, crossing the water at `x = 0`.
fn sloping_bed(surface: Option<WaterSurface>) -> Scene {
    let mut scene = Scene::new()
        .with_background(0xff0000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.6))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.6, 1.0, 0.0), 0.0));
    scene.environment_intensity = 0.0;
    scene.add(
        Mesh::new(
            PlaneGeometry::new(6.0, 6.0),
            StandardMaterial::new([1.0, 1.0, 1.0], 0.0, 1.0).with_rim(0.0),
        )
        .with_rotation(Quat::from_rotation_z(0.6)),
    );
    if let Some(surface) = surface {
        scene.add_water(Water::new(6.0, 6.0).with_surface(surface));
    }
    scene
}

#[test]
fn the_bed_shows_through_shallow_water_and_deep_water_hides_it() {
    let Some(gpu) = gpu() else { return };
    let surface = still()
        .with_reflectivity(0.0)
        .with_colors_hex(0xffffff, 0x0000ff)
        .with_clarity(0.25)
        .with_shore_softness(0.0);
    let dry = Frame::radiance(&gpu, &sloping_bed(None), &top_down());
    let wet = Frame::radiance(&gpu, &sloping_bed(Some(surface)), &top_down());

    // Above the waterline the bed is untouched.
    assert_eq!(dry.at(0.5, 0.0), wet.at(0.5, 0.0));
    let bed = dry.at(-0.1, 0.0);
    assert!(bed[0] > 100.0, "the bed is lit: {bed:?}");
    // Just below it the bed is still plain to see...
    let shallow = wet.at(-0.08, 0.0);
    assert!(
        shallow[0] > bed[0] * 0.6,
        "shallow water shows the bed: {shallow:?} over {bed:?}"
    );
    // ...and where the water is deep its own colour has taken over.
    let deep = wet.at(-0.9, 0.0);
    assert!(
        deep[2] > 60.0 && deep[0] < deep[2] * 0.35,
        "deep water hides the bed behind its blue: {deep:?}"
    );
    assert!(deep[0] < shallow[0] * 0.5, "{deep:?} against {shallow:?}");
}

#[test]
fn water_fades_out_along_its_shore() {
    let Some(gpu) = gpu() else { return };
    // Fully reflective water under a red sky: wherever the water is, it is red.
    let mirror = still().with_reflectivity(1.0).with_clarity(50.0);
    let dry = Frame::render(&gpu, &sloping_bed(None), &top_down());
    let hard = Frame::render(
        &gpu,
        &sloping_bed(Some(mirror.with_shore_softness(0.0))),
        &top_down(),
    );
    let soft = Frame::render(
        &gpu,
        &sloping_bed(Some(mirror.with_shore_softness(0.4))),
        &top_down(),
    );
    let redness = |c: [f32; 3]| c[0] - c[1];

    // A finger's depth below the waterline: all water with a hard edge, mostly bed with a
    // soft one. Far from the shore the two agree.
    let (x, z) = (-0.06, 0.0);
    assert!(redness(dry.at(x, z)) < 10.0);
    assert!(redness(hard.at(x, z)) > 150.0, "hard: {:?}", hard.at(x, z));
    assert!(
        redness(soft.at(x, z)) < redness(hard.at(x, z)) * 0.4,
        "the shore fades in: {:?} against {:?}",
        soft.at(x, z),
        hard.at(x, z)
    );
    assert_eq!(hard.at(-0.95, 0.0), soft.at(-0.95, 0.0));
}

#[test]
fn the_sun_glitters_on_the_ripples() {
    let Some(gpu) = gpu() else { return };
    let scene = |sun: f32| {
        let mut scene = dark_scene()
            .with_directional_light(DirectionalLight::new(Vec3::new(0.0, 0.35, -1.0), sun));
        scene.add_water(
            Water::new(60.0, 60.0)
                .with_surface(WaterSurface::lake().with_colors_hex(0x000000, 0x000000)),
        );
        scene
    };
    let lit = Frame::render(&gpu, &scene(3.0), &low_camera());
    let unlit = Frame::render(&gpu, &scene(0.0), &low_camera());
    let bright = |c: [f32; 3]| c[0] > 200.0;
    let sparkles = lit.count_in_water(bright);
    assert!(
        sparkles > 10,
        "the sun leaves a glitter path: {sparkles} px"
    );
    assert_eq!(unlit.count_in_water(|c| c[0] > 8.0), 0, "no sun, no light");
    // The glitter is broken light, not a filled disc: most of the water stays dark.
    assert!(sparkles < (SIZE * SIZE / 4) as usize, "{sparkles} px");
}

#[test]
fn without_a_planar_reflection_water_reflects_the_backdrop() {
    let Some(gpu) = gpu() else { return };
    let surface = still()
        .with_reflectivity(1.0)
        .with_colors_hex(0x000000, 0x000000);
    let pond = |scene: &mut Scene| {
        scene.add_water(Water::new(60.0, 60.0).with_surface(surface));
    };

    // No environment map: the background colour.
    let mut plain = dark_scene().with_background(0x0000ff);
    pond(&mut plain);
    let frame = Frame::render(&gpu, &plain, &low_camera());
    let c = frame.pixel(SIZE / 2, SIZE * 3 / 4);
    assert!(
        c[2] > 200.0 && c[0] < 30.0,
        "water reflects the background: {c:?}"
    );

    // An environment map: its sky, which is not black.
    let mut sky = dark_scene().with_environment(EnvPreset::Sunset);
    sky.environment_intensity = 1.0;
    pond(&mut sky);
    let frame = Frame::render(&gpu, &sky, &low_camera());
    let c = frame.pixel(SIZE / 2, SIZE * 3 / 4);
    assert!(c[0] + c[1] + c[2] > 60.0, "water reflects the sky: {c:?}");
}

#[test]
fn water_draws_on_a_target_without_multisampling() {
    let Some(gpu) = gpu() else { return };
    let formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let surface = still()
        .with_reflectivity(0.0)
        .with_colors_hex(0xffffff, 0x0000ff)
        .with_clarity(0.25);
    let wet = Frame::radiance_with(&gpu, &sloping_bed(Some(surface)), &top_down(), formats);
    let deep = wet.at(-0.9, 0.0);
    assert!(deep[0] < deep[2] * 0.35, "deep water is blue: {deep:?}");
}

#[test]
fn views_that_cannot_show_what_is_behind_water_draw_it_in_its_deep_colour() {
    let Some(gpu) = gpu() else { return };
    let clear = still()
        .with_reflectivity(0.0)
        .with_colors_hex(0xffffff, 0x0000ff)
        .with_clarity(50.0)
        .with_shore_softness(0.0);
    let is_blue = |c: [f32; 3]| c[2] > 60.0 && c[0] < c[2] * 0.35;

    // A frame drawn into a full target sees the bed through clear water.
    let scene = sloping_bed(Some(clear));
    let through = Frame::radiance(&gpu, &scene, &top_down()).at(-0.5, 0.0);
    assert!(through[0] > 100.0, "clear water shows the bed: {through:?}");

    // The same frame drawn into a pass the application began has no copy of the scene.
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, SIZE, SIZE, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);
    renderer.set_hdr_output(true);
    renderer.set_viewport_size(SIZE, SIZE);
    renderer.prepare(&gpu.device, &gpu.queue, &scene, &top_down());
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    renderer.encode_shadows(&mut encoder);
    {
        let mut pass = target.begin(&mut encoder, relic_render::wgpu::Color::BLACK);
        renderer.draw(&mut pass);
    }
    gpu.queue.submit([encoder.finish()]);
    let own_pass = Frame(
        target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("read back the frame"),
    );
    let opaque = own_pass.at(-0.5, 0.0);
    assert!(
        is_blue(opaque),
        "water without the scene behind it: {opaque:?}"
    );
    // Above the waterline both frames show the bed.
    assert!(own_pass.at(0.5, 0.0)[0] > 100.0);

    // So does a render target that films a pond, shown here on a screen.
    let mut filmed = dark_scene().with_ambient_light(AmbientLight::new(0xffffff, 0.6));
    filmed.add_water(
        Water::new(8.0, 8.0)
            .with_position(Vec3::new(0.0, 50.0, 0.0))
            .with_surface(clear),
    );
    let above = OrthographicCamera::new(1.0, 1.0, 0.1, 25.0).look_at_with_up(
        Vec3::new(0.0, 60.0, 0.0),
        Vec3::new(0.0, 50.0, 0.0),
        Vec3::NEG_Z,
    );
    let film = filmed.add_render_target(RenderTarget::new(64, 64, above));
    filmed.add(Mesh::new(
        PlaneGeometry::new(2.0, 2.0),
        StandardMaterial::emissive([1.0, 1.0, 1.0], 1.0)
            .with_rim(0.0)
            .with_emissive_map(film.texture()),
    ));
    let screen = Frame::radiance(&gpu, &filmed, &top_down()).at(0.0, 0.0);
    // The screen is lit by the ambient light as well; the pond adds its blue.
    assert!(screen[2] > screen[0] + 40.0, "the filmed pond: {screen:?}");
}

#[test]
fn mirrored_views_are_capped_per_frame_and_released_with_the_water() {
    let Some(gpu) = gpu() else { return };
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, SIZE, SIZE, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);
    let render = |renderer: &mut Renderer, scene: &Scene| {
        renderer.render(&gpu.device, &gpu.queue, scene, &low_camera(), &target);
    };

    // One more mirroring pond than a frame draws mirrored views for, all in view.
    let ponds = MAX_WATER_REFLECTIONS + 1;
    let mut scene = post_scene(still(), 0.0);
    for i in 0..ponds {
        let x = (i as f32 - 1.0) * 2.5;
        scene.add_water(
            Water::new(2.0, 2.0)
                .with_position(Vec3::new(x, 0.01 * (i + 1) as f32, 1.0))
                .with_surface(still().with_planar_reflection(true)),
        );
    }
    render(&mut renderer, &scene);
    assert_eq!(
        renderer.offscreen_view_count(),
        MAX_WATER_REFLECTIONS,
        "the post scene's own lake and {ponds} ponds share the cap"
    );

    // Without water the mirrored views go unused and are released.
    let dry = dark_scene();
    for _ in 0..260 {
        render(&mut renderer, &dry);
    }
    assert_eq!(renderer.offscreen_view_count(), 0);

    // Released at once, the views come back with the water and draw it as before.
    render(&mut renderer, &scene);
    let before = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("read back the frame");
    renderer.release_transient_targets();
    assert_eq!(renderer.offscreen_view_count(), 0);
    render(&mut renderer, &scene);
    assert_eq!(renderer.offscreen_view_count(), MAX_WATER_REFLECTIONS);
    let after = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("read back the frame");
    assert_eq!(
        before, after,
        "water draws the same after its views were released"
    );
}

#[test]
fn analytic_snell_refraction_blocks_foreground_pillar_bleed() {
    let Some(gpu) = gpu() else { return };
    let camera = PerspectiveCamera::new(0.85, 1.0, 0.1, 50.0)
        .look_at(Vec3::new(0.0, 2.2, 4.5), Vec3::new(0.0, -0.3, 0.0))
        .into_camera();

    let build = |with_water: bool, distortion: f32| {
        let mut scene = dark_scene().with_ambient_light(AmbientLight::new(0xffffff, 0.2));
        // Emissive blue submerged floor so refracted water reads clearly blue.
        scene.add(
            Mesh::new(
                BoxGeometry::new(16.0, 0.2, 16.0),
                StandardMaterial::dielectric_hex(0x0066ff, 1.0)
                    .with_rim(0.0)
                    .with_emissive(1.0),
            )
            .with_xyz(0.0, -1.6, 0.0),
        );
        // Bright red foreground pillar standing strictly above the water surface (y = 0.1..3.1)
        // in front of the pool center.
        scene.add(
            Mesh::new(
                BoxGeometry::new(0.65, 3.0, 0.65),
                StandardMaterial::dielectric_hex(0xff0000, 1.0)
                    .with_rim(0.0)
                    .with_emissive(1.0),
            )
            .with_xyz(0.0, 1.6, 1.4),
        );
        if with_water {
            scene.add_water(
                Water::new(16.0, 16.0).with_surface(
                    WaterSurface::lake()
                        .with_distortion(distortion)
                        .with_reflectivity(0.0)
                        .with_clarity(40.0)
                        .with_shore_softness(0.0)
                        .with_colors_hex(0xffffff, 0x001028),
                ),
            );
        }
        scene
    };

    let dry = Frame::radiance(&gpu, &build(false, 0.0), &camera);
    let unrefracted = Frame::radiance(&gpu, &build(true, 0.0), &camera);
    let refracted = Frame::radiance(&gpu, &build(true, 1.0), &camera);

    let is_red_pillar = |c: [f32; 3]| c[0] > 120.0 && c[2] < 60.0;
    let mut adjacent_water = 0_usize;
    let mut red_bleed = 0_usize;
    for y in (SIZE / 3)..(SIZE - 2) {
        for x in 2..(SIZE - 2) {
            let dry_c = dry.pixel(x, y);
            // Skip the pillar itself and its 1px MSAA edge in the opaque render.
            if dry_c[0] > 15.0 {
                continue;
            }
            // Check water pixels in a 4px band adjacent to the foreground red pillar.
            let near_pillar = (-4_i32..=4).any(|dx| {
                (-4_i32..=4).any(|dy| {
                    let nx = (x as i32 + dx).clamp(0, SIZE as i32 - 1) as u32;
                    let ny = (y as i32 + dy).clamp(0, SIZE as i32 - 1) as u32;
                    is_red_pillar(dry.pixel(nx, ny))
                })
            });
            if near_pillar {
                let c = refracted.pixel(x, y);
                let base = unrefracted.pixel(x, y);
                adjacent_water += 1;
                if c[0] > base[0] + 15.0 {
                    red_bleed += 1;
                }
            }
        }
    }
    assert!(
        adjacent_water > 20,
        "test must sample water adjacent to the foreground pillar: {adjacent_water} px"
    );
    assert_eq!(
        red_bleed, 0,
        "foreground red pillar must never bleed/halo into refracted water ({red_bleed}/{adjacent_water} px)"
    );
}

#[test]
fn underwater_view_renders_snells_window_and_total_internal_reflection() {
    let Some(gpu) = gpu() else { return };
    // Submerged camera at y = -1.0 looking upward at the y = 0.0 water sheet.
    // Top of frame is steep (< 35 deg from vertical, inside 48.6 deg Snell's window);
    // lower-middle water is grazing (> 58 deg from vertical, outside critical angle -> TIR).
    let camera = PerspectiveCamera::new(1.1, 1.0, 0.05, 80.0)
        .look_at(Vec3::new(0.0, -1.0, 0.0), Vec3::new(0.0, 0.0, -1.6))
        .into_camera();

    let mut scene = dark_scene()
        .with_background(0x38b4ff)
        .with_ambient_light(AmbientLight::new(0x90d0c8, 0.35))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.2, 0.95, 0.1), 2.0));
    scene.add(
        Mesh::new(
            BoxGeometry::new(30.0, 0.2, 30.0),
            StandardMaterial::dielectric_hex(0x0a2e28, 0.9),
        )
        .with_xyz(0.0, -2.2, 0.0),
    );
    scene.add_water(
        Water::new(30.0, 30.0).with_surface(
            still()
                .with_distortion(1.0)
                .with_reflectivity(0.02)
                .with_clarity(5.0)
                .with_colors_hex(0x4ac8b8, 0x062420),
        ),
    );

    let frame = Frame::render(&gpu, &scene, &camera);
    // Inside Snell's window (top center: steep look-up angle < 48.6 deg).
    let window_px = frame.pixel(SIZE / 2, SIZE / 6);
    // Outside critical angle (middle-lower center: grazing look-up angle > 48.6 deg -> TIR).
    let tir_px = frame.pixel(SIZE / 2, SIZE * 2 / 3);

    assert!(
        window_px[2] > 120.0,
        "Snell's window must transmit bright blue sky from underwater: {window_px:?}"
    );
    assert!(
        window_px[2] > tir_px[2] + 35.0,
        "TIR outside critical angle must be darker/greener than Snell's window: window={window_px:?} tir={tir_px:?}"
    );
}

#[cfg(feature = "water-ripples")]
#[test]
fn shallow_water_ripple_impulse_visibly_perturbs_rendered_water() {
    let Some(gpu) = gpu() else { return };
    let camera = PerspectiveCamera::new(0.85, 1.0, 0.1, 50.0)
        .look_at(Vec3::new(0.0, 3.2, 4.2), Vec3::ZERO)
        .into_camera();
    let make_scene = |ripples_sim: bool| {
        let mut scene = dark_scene()
            .with_background(0x5c8ab8)
            .with_ambient_light(AmbientLight::new(0xcce4ff, 0.35))
            .with_directional_light(DirectionalLight::new(Vec3::new(0.0, 0.72, -0.69), 3.0));
        let checker = scene.add_texture(relic_core::Texture2D::checkerboard(
            128, 8, 0xe8dfd0, 0x3b4d5c,
        ));
        scene.add(
            Mesh::new(
                BoxGeometry::new(8.0, 0.2, 8.0),
                StandardMaterial::dielectric_hex(0xffffff, 0.85)
                    .with_albedo_map(checker)
                    .with_uv_scale(4.0, 4.0),
            )
            .with_xyz(0.0, -0.8, 0.0),
        );
        scene.add_water(
            Water::new(8.0, 8.0).with_surface(
                still()
                    .with_distortion(0.9)
                    .with_roughness(0.08)
                    .with_clarity(3.0)
                    .with_ripples_sim(ripples_sim)
                    .with_ripple_damping(0.988),
            ),
        );
        scene
    };

    let calm = Frame::render(&gpu, &make_scene(false), &camera);

    let mut rippled_scene = make_scene(true);
    rippled_scene.time = 0.0;
    rippled_scene.push_water_ripple(relic_core::WaterRippleImpulse::new([0.0, 0.0], 0.45, -1.2));
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, SIZE, SIZE, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);
    for step in 0..=18 {
        rippled_scene.time = step as f32 / 60.0;
        renderer.render(&gpu.device, &gpu.queue, &rippled_scene, &camera, &target);
    }
    let rippled = Frame(
        target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("read back rippled water"),
    );

    let mut diff_pixels = 0_u32;
    let mut max_delta = 0.0_f32;
    for y in (SIZE / 4)..(SIZE * 3 / 4) {
        for x in (SIZE / 4)..(SIZE * 3 / 4) {
            let a = calm.pixel(x, y);
            let b = rippled.pixel(x, y);
            let d = (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs();
            max_delta = max_delta.max(d);
            if d > 10.0 {
                diff_pixels += 1;
            }
        }
    }
    assert!(
        diff_pixels > 40 && max_delta > 25.0,
        "expanding ripple ring must visibly perturb rendered water (diff_pixels={diff_pixels}, max_delta={max_delta:.1})"
    );
}

#[test]
fn water_with_a_clock_of_its_own_stands_still_and_runs_backwards() {
    let Some(gpu) = gpu() else { return };
    let camera = low_camera();
    let lake = WaterSurface::lake();
    let at = |surface, time| Frame::render(&gpu, &post_scene(surface, time), &camera);
    let early = at(lake, 0.5);
    let late = at(lake, 2.0);
    assert!(early.water_difference(&late) > 1.0);
    assert_eq!(early.0, at(lake.with_clock(0.5), 9.0).0, "it stands still");
    assert_eq!(late.0, at(lake.with_clock(2.0), 9.0).0);
    assert_eq!(lake.with_clock(f32::NAN).time(3.0), 0.0);
}

#[test]
fn glass_shows_the_water_behind_it_only_where_asked() {
    let Some(gpu) = gpu() else { return };
    let water = still()
        .with_reflectivity(0.0)
        .with_colors_hex(0x0000ff, 0x0000ff)
        .with_clarity(0.05)
        .with_shore_softness(0.0);
    let scene = |surface, roughness| {
        let mut scene = sloping_bed(Some(surface));
        scene.add(
            Mesh::new(
                BoxGeometry::new(0.6, 0.1, 0.6),
                PhysicalMaterial::refractive_glass(0xffffff, 1.0, roughness)
                    .with_thickness(0.1)
                    .with_clearcoat(0.0, 0.08)
                    .with_rim(0.0),
            )
            .with_xyz(-0.6, 2.0, 0.0),
        );
        scene
    };
    // Clear glass reads the sharp copy of the picture and frosted glass the blurred ones.
    for (samples, roughness) in [(1, 0.04), (4, 0.04), (1, 0.2), (4, 0.2)] {
        let formats = TargetFormats {
            samples,
            ..TargetFormats::default()
        };
        let render = |s: &Scene| Frame::draw(&gpu, s, &top_down(), formats, false);
        let dry = render(&scene(water, roughness)).at(-0.6, 0.0);
        let wet = render(&scene(water.with_behind_glass(true), roughness));
        let (through, beside) = (wet.at(-0.6, 0.0), wet.at(-0.6, 0.7));
        let blue = |c: [f32; 3]| c[2] > c[0] * 1.5;
        assert!(
            dry[0] > 60.0 && !blue(dry),
            "the bed without its water: {dry:?}"
        );
        assert!(blue(beside), "the water itself: {beside:?}");
        assert!(
            blue(through),
            "{samples}x, roughness {roughness}: blue water through the glass: {through:?}, was {dry:?}"
        );
    }
}

#[test]
fn glass_does_not_smear_the_last_row_of_the_picture() {
    let Some(gpu) = gpu() else { return };
    let options = GpuContextOptions::default().with_shader_f16(true);
    let half =
        GpuContext::headless_with(options).expect("a device with half floats if it has them");
    let camera = PerspectiveCamera::new(0.6, 1.0, 0.1, 60.0)
        .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO)
        .into_camera();
    // Plain glass has a shader of its own; a clear coat takes the full one.
    let every = [-0.6_f32, 0.6].map(|tilt| [0.0, 0.01].map(|coat| (tilt, coat)));
    for ((tilt, coat), gpu) in
        (every.as_flattened().iter()).flat_map(|&glass| [(glass, &gpu), (glass, &half)])
    {
        let mut scene = dark_scene();
        for i in -12..=12 {
            let hex = if i % 2 == 0 { 0xff0000 } else { 0x0000ff };
            scene.add(
                Mesh::new(
                    BoxGeometry::new(6.0, 0.2, 0.1),
                    StandardMaterial::emissive_hex(hex, 1.0),
                )
                .with_xyz(0.0, i as f32 * 0.2, -2.0),
            );
        }
        scene.add(
            Mesh::new(
                PlaneGeometry::new(6.0, 6.0),
                PhysicalMaterial::refractive_glass(0xffffff, 1.8, 0.04)
                    .with_thickness(1.5)
                    .with_clearcoat(coat, 0.08)
                    .with_rim(0.0),
            )
            .with_xyz(0.0, 0.0, 1.0)
            .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2 + tilt)),
        );
        let frame = Frame::render(gpu, &scene, &camera);
        let red: Vec<bool> = (0..SIZE)
            .map(|y| frame.pixel(SIZE / 2, y))
            .map(|c| c[0] > c[2])
            .collect();
        let stripes = red.chunk_by(|a, b| a == b).map(<[bool]>::len);
        let (count, longest) = stripes.fold((0, 0), |(n, l), run| (n + 1, l.max(run)));
        assert!(
            count > 8 && longest < 12,
            "tilt {tilt}, coat {coat}: {count} stripes, the longest {longest} px"
        );
    }
}

/// Sections of a river of half width `half` through `points`, which are its middle.
fn course(half: f32, points: &[Vec3]) -> WaterCourse {
    let mut along = 0.0;
    WaterCourse::new(points.iter().enumerate().map(|(i, &middle)| {
        let on = points[(i + 1).min(points.len() - 1)] - points[i.saturating_sub(1)];
        along += middle.distance(points[i.saturating_sub(1)]);
        WaterSection {
            middle,
            right: on.cross(Vec3::Y).normalize_or(Vec3::X) * half,
            along,
        }
    }))
}

#[test]
fn a_straight_course_looks_like_the_rectangle_it_covers() {
    let Some(gpu) = gpu() else { return };
    // A low sun ahead glitters on every ripple, so that a pattern in the wrong place shows.
    let build = |water: Water| {
        let mut scene = dark_scene().with_directional_light(DirectionalLight::new(
            Vec3::new(0.2, 0.5, -1.0).normalize(),
            3.0,
        ));
        scene.time = 0.7;
        scene.add_water(water.with_surface(WaterSurface::stream(Vec2::new(0.0, 1.5))));
        Frame::render(&gpu, &scene, &low_camera())
    };
    let size = Vec2::new(12.0, 16.0);
    // Downstream is +Z and the left bank +X, as in the rectangle.
    let river = WaterCourse::new((0..=8).map(|k| {
        let z = size.y * (k as f32 / 8.0 - 0.5);
        WaterSection {
            middle: Vec3::new(0.0, 0.0, z),
            right: Vec3::NEG_X * size.x * 0.5,
            along: z,
        }
    }));
    let flat = build(Water::new(size.x, size.y));
    let along = build(Water::along(river));
    let still = build(Water::new(size.x, size.y).with_position(Vec3::X * 0.4));
    assert!(flat.water_difference(&still) > 2.0, "nothing to compare");
    let off = flat.water_difference(&along);
    assert!(off < 0.2, "{off} of 255 apart");
}

#[test]
fn a_river_keeps_to_its_course_and_its_upper_side_is_up() {
    let Some(gpu) = gpu() else { return };
    // Down from the left, round a bend, and out at the bottom of the picture.
    let points: Vec<Vec3> = (0..=24)
        .map(|k| {
            let turn = std::f32::consts::FRAC_PI_2 * k as f32 / 24.0;
            Vec3::new(-1.0 + turn.sin(), 0.1 - 0.004 * k as f32, 1.0 - turn.cos())
        })
        .collect();
    let mut scene = dark_scene()
        .with_background(0xff0000)
        .with_ambient_light(AmbientLight::new(0xffffff, 1.0));
    let water = Water::along(course(0.2, &points)).with_surface(
        still()
            .with_colors_hex(0x00ff00, 0x00ff00)
            .with_reflectivity(0.0),
    );
    let node = scene.add_water(water);
    let picture = Frame::render(&gpu, &scene, &top_down());
    let at = |x: f32, z: f32| picture.at(x, z);
    let is_water = |c: [f32; 3]| c[1] > 60.0 && c[1] > 2.0 * c[0];
    let on_it = points[12];
    assert!(is_water(at(on_it.x, on_it.z)), "{:?}", at(on_it.x, on_it.z));
    assert!(is_water(at(-0.9, 0.0)) && is_water(at(0.0, 0.9)));
    // Inside the bend and outside it there is none, though both lie in its box.
    assert!(!is_water(at(-0.8, 0.8)) && !is_water(at(0.4, -0.4)));

    // Too short to be a river, and with nonsense in it: nothing is drawn and nothing breaks.
    if let Some(entry) = scene.water_mut(node) {
        let one = course(0.2, &points[..1]).sections().to_vec();
        let broken = WaterSection {
            along: f32::NAN,
            ..one[0]
        };
        entry.course = Some(WaterCourse::new([one[0], broken]).into());
    }
    let empty = Frame::render(&gpu, &scene, &top_down());
    assert!(
        empty
            .0
            .as_chunks::<4>()
            .0
            .iter()
            .all(|c| c[0] > 200 && c[1] < 60)
    );
}
