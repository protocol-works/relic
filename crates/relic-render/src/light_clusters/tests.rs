use glam::Vec3;
use relic_core::Camera;

use super::*;

fn perspective() -> Camera {
    Camera::perspective(
        Vec3::new(0.0, 8.8, 15.5),
        Vec3::new(0.0, 0.5, 0.0),
        Vec3::Y,
        0.82,
        16.0 / 9.0,
        0.2,
        120.0,
    )
}

fn orthographic() -> Camera {
    Camera::orthographic(
        Vec3::new(6.0, 9.0, 12.0),
        Vec3::ZERO,
        Vec3::Y,
        7.0,
        16.0 / 9.0,
        -5.0,
        60.0,
    )
}

fn point(pos: Vec3, range: f32) -> GpuLight {
    GpuLight::point(pos, [1.0; 3], 1.0, range)
}

/// Deterministic unit-interval sequence for sampling points inside light spheres.
struct Sequence(u32);

impl Sequence {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 / (1 << 24) as f32
    }

    fn in_unit_ball(&mut self) -> Vec3 {
        loop {
            let p = Vec3::new(self.next(), self.next(), self.next()) * 2.0 - 1.0;
            if p.length_squared() <= 1.0 {
                return p;
            }
        }
    }
}

/// The cluster a fragment at world position `p` reads, mirroring `light_cluster_mask` in WGSL.
fn cluster_of(camera: &Camera, slices: DepthSlices, p: Vec3) -> Option<usize> {
    cluster_of_with_key_error(camera, slices, p, 0)
}

/// [`cluster_of`] with the depth key moved by `steps` representable values, standing in for a
/// GPU whose `log2` or dot product rounds differently from the CPU's.
fn cluster_of_with_key_error(
    camera: &Camera,
    slices: DepthSlices,
    p: Vec3,
    steps: i32,
) -> Option<usize> {
    let clip = camera.view_proj() * p.extend(1.0);
    if clip.w <= 0.0 {
        return None;
    }
    let ndc = clip.truncate() / clip.w;
    if ndc.x.abs() > 1.0 || ndc.y.abs() > 1.0 || !(0.0..=1.0).contains(&ndc.z) {
        return None;
    }
    let tx = ((ndc.x * 0.5 + 0.5) * TILES_X as f32).clamp(0.0, (TILES_X - 1) as f32) as usize;
    let ty = ((0.5 - ndc.y * 0.5) * TILES_Y as f32).clamp(0.0, (TILES_Y - 1) as f32) as usize;
    let depth = (p - camera.eye).dot(camera.forward());
    let [scale, bias, last, log] = slices.uniform();
    let mut key = if log > 0.5 {
        depth.max(1.0e-6).log2()
    } else {
        depth
    };
    for _ in 0..steps.abs() {
        key = if steps > 0 {
            key.next_up()
        } else {
            key.next_down()
        };
    }
    let slice = (key * scale + bias).clamp(0.0, last) as usize;
    Some((slice * TILES_Y + ty) * TILES_X + tx)
}

fn has(mask: &LightMask, light: usize) -> bool {
    mask[light / 32] & (1 << (light % 32)) != 0
}

fn clusters_with(grid: &LightClusterGrid, light: usize) -> usize {
    grid.masks().iter().filter(|m| has(m, light)).count()
}

/// Bins `lights` and checks that every visible point inside a light's range reads a cluster
/// holding that light. Returns the grid, its slicing and the number of visible samples.
fn assert_conservative(
    camera: &Camera,
    lights: &[GpuLight],
) -> (LightClusterGrid, DepthSlices, usize) {
    let mut grid = LightClusterGrid::default();
    let slices = grid.bin(camera, lights);
    let mut seq = Sequence(0x9e37_79b9);
    let mut visible = 0;
    for (i, light) in lights.iter().enumerate() {
        let center = Vec3::new(light.pos_kind[0], light.pos_kind[1], light.pos_kind[2]);
        let range = light.dir_range[3];
        if light.pos_kind[3] < 0.5 || light.pos_kind[3] > 2.5 || range <= 0.0 {
            continue;
        }
        for _ in 0..4000 {
            let p = center + seq.in_unit_ball() * range;
            if let Some(cluster) = cluster_of(camera, slices, p) {
                visible += 1;
                assert!(
                    has(&grid.masks()[cluster], i),
                    "light {i} missing from cluster {cluster} for point {p}"
                );
            }
        }
    }
    (grid, slices, visible)
}

#[test]
fn scattered_point_and_spot_lights_are_binned_conservatively_and_sparsely() {
    let camera = perspective();
    let mut lights = vec![GpuLight::directional(Vec3::Y, [1.0; 3], 1.0)];
    lights.push(GpuLight::spot(
        Vec3::new(6.0, 7.5, 6.0),
        Vec3::new(-6.0, -7.5, -6.0),
        [1.0; 3],
        1.0,
        22.0,
        0.3,
        0.48,
    ));
    for k in 0..126 {
        let ring = (k % 5) as f32;
        let angle = k as f32 * 0.251 + ring * 0.7;
        let radius = 2.6 + ring * 2.55;
        lights.push(point(
            Vec3::new(angle.cos() * radius, 1.2, angle.sin() * radius),
            4.8 + (k % 3) as f32 * 0.7,
        ));
    }
    let (grid, _, visible) = assert_conservative(&camera, &lights);
    assert!(visible > 100_000, "only {visible} visible samples");

    let total = grid.masks().len();
    assert_eq!(clusters_with(&grid, 0), total, "directional reaches all");
    let mean_lights = grid
        .masks()
        .iter()
        .map(|m| m.iter().map(|w| w.count_ones()).sum::<u32>())
        .sum::<u32>() as f32
        / total as f32;
    assert!(
        mean_lights < 32.0,
        "clusters hold {mean_lights} of 128 lights on average"
    );
}

#[test]
fn light_behind_the_camera_reaches_no_cluster() {
    let camera = perspective();
    let behind = camera.eye - camera.forward() * 10.0;
    let lights = [point(behind, 4.0)];
    let (grid, _, visible) = assert_conservative(&camera, &lights);
    assert_eq!(visible, 0);
    assert_eq!(clusters_with(&grid, 0), 0);
}

#[test]
fn light_straddling_the_near_plane_covers_its_visible_part() {
    let camera = perspective();
    // Centred behind the eye, reaching 3 units in front of it; the distant light stretches the
    // sliced depth range past the first one's reach.
    let lights = [
        point(camera.eye - camera.forward() * 1.0, 4.0),
        point(camera.eye + camera.forward() * 40.0, 2.0),
    ];
    let (grid, slices, visible) = assert_conservative(&camera, &lights);
    assert!(visible > 100, "only {visible} visible samples");
    let reached = clusters_with(&grid, 0);
    assert!(reached > 0 && reached < grid.masks().len());

    // A fragment well beyond the light's reach along the view axis reads a cluster without it.
    let beyond = camera.eye + camera.forward() * 12.0;
    let cluster = cluster_of(&camera, slices, beyond).expect("on screen");
    assert!(!has(&grid.masks()[cluster], 0));
}

#[test]
fn light_covering_the_whole_screen_sets_every_cluster() {
    let camera = perspective();
    let lights = [point(camera.eye, 500.0)];
    let (grid, _, visible) = assert_conservative(&camera, &lights);
    assert!(visible > 0);
    assert_eq!(clusters_with(&grid, 0), grid.masks().len());
}

#[test]
fn lights_at_different_depths_on_one_pixel_land_in_different_slices() {
    let camera = perspective();
    let near = camera.eye + camera.forward() * 4.0;
    let far = camera.eye + camera.forward() * 40.0;
    let lights = [point(near, 1.5), point(far, 1.5)];
    let (grid, slices, _) = assert_conservative(&camera, &lights);
    let near_mask = grid.masks()[cluster_of(&camera, slices, near).expect("on screen")];
    let far_mask = grid.masks()[cluster_of(&camera, slices, far).expect("on screen")];
    assert!(has(&near_mask, 0) && !has(&near_mask, 1));
    assert!(has(&far_mask, 1) && !has(&far_mask, 0));
}

#[test]
fn orthographic_camera_bins_conservatively_with_linear_depth() {
    let camera = orthographic();
    let lights = [
        point(Vec3::new(0.0, 0.5, 0.0), 2.0),
        point(Vec3::new(-9.0, 1.0, 3.0), 5.0),
        // Behind the eye plane but inside the negative near plane.
        point(camera.eye - camera.forward() * 3.0, 1.5),
        point(Vec3::new(40.0, 0.0, 0.0), 3.0),
        GpuLight::hemisphere(Vec3::Y, [1.0; 3], [0.2; 3], 1.0),
    ];
    let (grid, slices, visible) = assert_conservative(&camera, &lights);
    assert!(visible > 4000, "only {visible} visible samples");
    assert_eq!(slices.uniform()[3], 0.0, "orthographic depth is linear");

    let total = grid.masks().len();
    let small = clusters_with(&grid, 0);
    assert!(small > 0 && small < total / 20, "{small} of {total}");
    assert!(
        clusters_with(&grid, 2) > 0,
        "negative-near light is visible"
    );
    assert_eq!(clusters_with(&grid, 3), 0, "off-screen light");
    assert_eq!(clusters_with(&grid, 4), total, "hemisphere reaches all");
}

#[test]
fn unbounded_and_non_finite_lights_reach_every_cluster() {
    let camera = perspective();
    let lights = [
        point(Vec3::new(0.0, 1.0, 0.0), 0.0),
        point(Vec3::new(f32::NAN, 1.0, 0.0), 3.0),
        point(Vec3::new(2.0, 1.0, 0.0), 1.0),
    ];
    assert_eq!(cullable_count(&lights), 1);
    assert_eq!(cullable_count(&lights[..2]), 0);
    let (grid, _, _) = assert_conservative(&camera, &lights);
    let total = grid.masks().len();
    assert_eq!(clusters_with(&grid, 0), total);
    assert_eq!(clusters_with(&grid, 1), total);
    assert!(clusters_with(&grid, 2) < total / 20);
}

/// A rectangular area light has no range to bin by, so the culled loop must still visit it
/// everywhere.
#[test]
fn rect_area_lights_reach_every_cluster() {
    let camera = perspective();
    let panel = GpuLight::rect_area(
        Vec3::new(0.0, 3.0, 0.0),
        Vec3::X,
        Vec3::Z * 0.5,
        [1.0; 3],
        2.0,
    );
    let lights = [panel, point(Vec3::new(2.0, 1.0, 0.0), 1.0)];
    assert_eq!(cullable_count(&lights), 1);
    let (grid, _, _) = assert_conservative(&camera, &lights);
    assert_eq!(clusters_with(&grid, 0), grid.masks().len());
}

#[test]
fn degenerate_camera_keeps_every_light_in_every_cluster() {
    // `up` parallel to the view direction has no valid view basis.
    let camera = Camera::perspective(Vec3::Y * 5.0, Vec3::ZERO, Vec3::Y, 0.8, 1.5, 0.1, 50.0);
    let lights = [point(Vec3::new(2.0, 1.0, 0.0), 1.0), point(Vec3::ZERO, 2.0)];
    let mut grid = LightClusterGrid::default();
    assert_eq!(grid.bin(&camera, &lights), DepthSlices::default());
    assert!(grid.masks().iter().all(|m| *m == [0b11, 0, 0, 0]));

    let inverted = Camera::perspective(Vec3::Z * 5.0, Vec3::ZERO, Vec3::Y, 0.8, 1.5, 10.0, 1.0);
    assert_eq!(grid.bin(&inverted, &lights), DepthSlices::default());
    assert!(grid.masks().iter().all(|m| *m == [0b11, 0, 0, 0]));
}

#[test]
fn thin_distant_depth_range_survives_shader_rounding_of_the_depth_key() {
    // One small light far away, magnified to span several tiles: its whole depth range is a tiny
    // fraction of its distance, so slices cut that finely would be thinner than the depth key's
    // rounding error, and a fragment landing one slice off would read a narrower tile span.
    let lenses = [
        Camera::perspective(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y, 0.0004, 1.5, 0.5, 10_000.0),
        Camera::orthographic(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y, 1.0, 1.5, 0.5, 10_000.0),
    ];
    for camera in lenses {
        let center = Vec3::new(0.0, 0.0, -5000.0);
        let lights = [point(center, 0.5)];
        let mut grid = LightClusterGrid::default();
        let slices = grid.bin(&camera, &lights);
        let mut seq = Sequence(0x51ed_270b);
        let mut visible = 0;
        for _ in 0..4000 {
            let p = center + seq.in_unit_ball() * 0.5;
            for steps in [-4, 4] {
                if let Some(cluster) = cluster_of_with_key_error(&camera, slices, p, steps) {
                    visible += 1;
                    assert!(
                        has(&grid.masks()[cluster], 0),
                        "light missing {steps} key steps away from {p}"
                    );
                }
            }
        }
        assert!(visible > 4000, "only {visible} visible samples");
    }
}
