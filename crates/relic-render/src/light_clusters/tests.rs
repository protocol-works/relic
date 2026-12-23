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
    let slice_pos = key * scale + bias;
    let slice = slice_pos.clamp(0.0, last) as usize;
    let tex_x = (slice & 7) * TILES_X + tx;
    let tex_y = (slice >> 3) * TILES_Y + ty;
    Some(tex_y * CPU_TEX_WIDTH + tex_x)
}

fn z_bin_of_with_key_error(camera: &Camera, slices: DepthSlices, p: Vec3, steps: i32) -> usize {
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
    let slice_count = (last as usize) + 1;
    let z_max = (slice_count * Z_BINS_PER_SLICE - 1) as f32;
    ((key * scale + bias) * (Z_BINS_PER_SLICE as f32)).clamp(0.0, z_max) as usize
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
        let is_spot = (1.5..2.5).contains(&light.pos_kind[3]);
        let towards_light = Vec3::new(light.dir_range[0], light.dir_range[1], light.dir_range[2])
            .normalize_or_zero();
        let cos_outer = light.spot_shadow[1];
        for _ in 0..4000 {
            let offset = seq.in_unit_ball() * range;
            if is_spot
                && offset.length_squared() > 1.0e-12
                && (-offset.normalize()).dot(towards_light) <= cos_outer
            {
                continue;
            }
            let p = center + offset;
            if let Some(cluster) = cluster_of(camera, slices, p) {
                visible += 1;
                let z_bin = z_bin_of_with_key_error(camera, slices, p, 0);
                assert!(
                    has(&grid.masks()[cluster], i) && has(&grid.z_bin(z_bin), i),
                    "light {i} missing from cluster {cluster} or z_bin {z_bin} for point {p}"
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
                    let z_bin = z_bin_of_with_key_error(&camera, slices, p, steps);
                    assert!(
                        has(&grid.masks()[cluster], 0) && has(&grid.z_bin(z_bin), 0),
                        "light missing {steps} key steps away from {p}"
                    );
                }
            }
        }
        assert!(visible > 4000, "only {visible} visible samples");
    }
}

#[test]
fn spot_cone_bounding_sphere_culls_clusters_behind_apex_while_covering_cone() {
    let camera = perspective();
    let apex = Vec3::new(0.0, 2.5, 0.0);
    let shine_dir = Vec3::new(0.0, -0.3, -1.0).normalize();
    let spot = GpuLight::spot(apex, shine_dir, [1.0; 3], 3.0, 14.0, 0.20, 0.35);
    let anchor = point(Vec3::new(0.0, 1.0, 10.0), 1.0);
    let lights = [spot, anchor];
    let (grid, slices, visible) = assert_conservative(&camera, &lights);
    assert!(
        visible > 300,
        "expected visible cone samples, got {visible}"
    );

    // A point 5 m behind the spotlight apex (towards the camera, well inside an omnidirectional
    // 14 m radius around `apex`, but outside the forward-shining cone) must NOT include light 0.
    let behind_apex = apex - shine_dir * 5.5;
    let cluster = cluster_of(&camera, slices, behind_apex).expect("on screen");
    let z_bin = z_bin_of_with_key_error(&camera, slices, behind_apex, 0);
    let active = (grid.masks()[cluster][0] & grid.z_bin(z_bin)[0]) & 1;
    assert_eq!(
        active, 0,
        "spot cone bounding sphere should cull fragments behind the spotlight apex"
    );
}

#[test]
fn fine_z_bins_reject_disjoint_lights_sharing_the_same_coarse_slice() {
    let camera = Camera::perspective(
        Vec3::new(0.0, 0.0, 20.0),
        Vec3::ZERO,
        Vec3::Y,
        0.75,
        16.0 / 9.0,
        0.5,
        200.0,
    );
    // Stretch the depth span (`2..160`) so one coarse 3D slice spans ~3.5 units around depth ~25,
    // then place two small non-overlapping point lights at positions 18.2 and 18.8 inside slice 18.
    let near_anchor = point(Vec3::new(8.0, 0.0, 18.0), 0.5);
    let far_anchor = point(Vec3::new(-8.0, 0.0, -135.0), 0.5);
    let mut probe_grid = LightClusterGrid::default();
    let probe_slices = probe_grid.bin(&camera, &[near_anchor, far_anchor]);
    let target_slice = (SLICES as f32 * 0.65).floor();
    let d_front = probe_slices.depth_at(target_slice + 0.2);
    let d_back = probe_slices.depth_at(target_slice + 0.8);
    let p_front = camera.eye + camera.forward() * d_front;
    let p_back = camera.eye + camera.forward() * d_back;
    let front_small = point(p_front, 0.15);
    let back_small = point(p_back, 0.15);
    let lights = [near_anchor, far_anchor, front_small, back_small];
    let (grid, slices, _) = assert_conservative(&camera, &lights);

    let c_front = cluster_of(&camera, slices, p_front).expect("front visible");
    let c_back = cluster_of(&camera, slices, p_back).expect("back visible");
    assert_eq!(c_front, c_back, "both points share one coarse 3D cluster");

    let zb_front = z_bin_of_with_key_error(&camera, slices, p_front, 0);
    let zb_back = z_bin_of_with_key_error(&camera, slices, p_back, 0);
    assert_ne!(
        zb_front, zb_back,
        "fine 1D Z-bins must separate the two depths"
    );
    assert!(has(&grid.z_bin(zb_front), 2) && !has(&grid.z_bin(zb_front), 3));
    assert!(has(&grid.z_bin(zb_back), 3) && !has(&grid.z_bin(zb_back), 2));
}

#[test]
fn stereo_multiview_clusters_cover_both_asymmetric_and_canted_eyes() {
    use relic_core::{XrPose, XrStereoViews};

    let stereo = XrStereoViews::from_head_pose(
        XrPose::from_position(Vec3::new(0.0, 2.0, 10.0)),
        0.064,
        1.05,
        1.0,
    );
    let asym_pair = (stereo.left_camera(), stereo.right_camera());
    let canted_pair = (
        Camera::perspective(
            Vec3::new(-0.04, 2.0, 10.0),
            Vec3::new(-0.6, 1.5, 0.0),
            Vec3::Y,
            0.95,
            1.0,
            0.1,
            80.0,
        ),
        Camera::perspective(
            Vec3::new(0.04, 2.0, 10.0),
            Vec3::new(0.6, 1.5, 0.0),
            Vec3::Y,
            0.95,
            1.0,
            0.1,
            80.0,
        ),
    );

    let eye_lookup = |proj_cam: &Camera, depth_cam: &Camera, slices: DepthSlices, p: Vec3| {
        let clip = proj_cam.view_proj() * p.extend(1.0);
        if clip.w <= 0.0 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        if ndc.x.abs() > 1.0 || ndc.y.abs() > 1.0 || !(0.0..=1.0).contains(&ndc.z) {
            return None;
        }
        let tx = ((ndc.x * 0.5 + 0.5) * TILES_X as f32).clamp(0.0, (TILES_X - 1) as f32) as usize;
        let ty = ((0.5 - ndc.y * 0.5) * TILES_Y as f32).clamp(0.0, (TILES_Y - 1) as f32) as usize;
        let depth = (p - depth_cam.eye).dot(depth_cam.forward());
        let [scale, bias, last, log] = slices.uniform();
        let key = if log > 0.5 {
            depth.max(1.0e-6).log2()
        } else {
            depth
        };
        let slice_pos = key * scale + bias;
        let slice = slice_pos.clamp(0.0, last) as usize;
        let z_max = ((SLICES * Z_BINS_PER_SLICE) - 1) as f32;
        let z_bin = (slice_pos * Z_BINS_PER_SLICE as f32).clamp(0.0, z_max) as usize;
        let tex_x = (slice & 7) * TILES_X + tx;
        let tex_y = (slice >> 3) * TILES_Y + ty;
        Some((tex_y * CPU_TEX_WIDTH + tex_x, z_bin))
    };

    for (left_cam, right_cam) in [asym_pair, canted_pair] {
        let mut seq = Sequence(0x9a37_4c1d);
        let mut lights = Vec::with_capacity(24);
        let mut centers = Vec::with_capacity(24);
        for _ in 0..24 {
            let pos = Vec3::new(
                (seq.next() - 0.5) * 16.0,
                seq.next() * 5.0 - 0.5,
                8.5 - seq.next() * 35.0,
            );
            let range = 0.6 + seq.next() * 4.5;
            lights.push(point(pos, range));
            centers.push((pos, range));
        }

        let mut grid = LightClusterGrid::default();
        let slices = grid.bin_stereo(&left_cam, &right_cam, &lights);
        let mut checked = 0_usize;
        for (idx, &(pos, range)) in centers.iter().enumerate() {
            for _ in 0..250 {
                let p = pos + seq.in_unit_ball() * range;
                for eye_cam in [&left_cam, &right_cam] {
                    if let Some((cluster, z_bin)) = eye_lookup(eye_cam, &left_cam, slices, p) {
                        checked += 1;
                        assert!(
                            has(&grid.masks()[cluster], idx) && has(&grid.z_bin(z_bin), idx),
                            "stereo multiview cluster missed light {idx} at {p}"
                        );
                    }
                }
            }
        }
        assert!(
            checked > 1000,
            "expected >1000 stereo samples, got {checked}"
        );

        // Verify sparse culling still rejects distant disjoint lights rather than setting all bits.
        let non_full = grid
            .masks()
            .iter()
            .filter(|m| m[0].count_ones() < 24)
            .count();
        assert!(
            non_full > CLUSTER_COUNT / 2,
            "stereo multiview cluster grid must remain sparse (non_full={non_full}/{CLUSTER_COUNT})"
        );
    }
}

#[test]
fn light_clusters_skip_upload_below_min_clustered_lights_threshold() {
    let Ok(gpu) = crate::GpuContext::headless() else {
        return;
    };
    let cam = Camera::perspective(
        Vec3::new(0.0, 1.6, 5.0),
        Vec3::ZERO,
        Vec3::Y,
        0.9,
        1.0,
        0.1,
        50.0,
    );
    let lights: Vec<GpuLight> = (0..5)
        .map(|i| point(Vec3::new(i as f32 - 2.0, 1.5, 0.0), 4.0))
        .collect();
    let mut clusters = LightClusters::default();
    assert!(
        clusters
            .update_with_right(
                &gpu.device,
                &gpu.queue,
                None,
                &cam,
                None,
                &lights[..4],
                [512, 512]
            )
            .is_none(),
        "fewer than MIN_CLUSTERED_LIGHTS (5) cullable lights must skip cluster upload"
    );
    assert!(
        clusters
            .update_with_right(
                &gpu.device,
                &gpu.queue,
                None,
                &cam,
                None,
                &lights,
                [512, 512]
            )
            .is_some(),
        "5 or more cullable lights must produce a LightClusterBinding"
    );
}

#[cfg(feature = "compute")]
fn read_gpu_cluster_texels(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
) -> Vec<LightMask> {
    let size = texture.size();
    let row_bytes = size.width * (std::mem::size_of::<LightMask>() as u32);
    let padded_row =
        row_bytes.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let total_bytes = u64::from(padded_row) * u64::from(size.height);
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test-gpu-cluster-readback"),
        size: total_bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: Some(size.height),
            },
        },
        size,
    );
    queue.submit([enc.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    staging.map_async(wgpu::MapMode::Read, .., move |res| {
        #[expect(
            clippy::let_underscore_must_use,
            reason = "receiver outlives poll; send error cannot be acted on inside callback"
        )]
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("GPU poll succeeded");
    rx.recv()
        .expect("map callback received")
        .expect("staging map succeeded");
    let mapped = staging.get_mapped_range(..).expect("mapped range");
    let mut out = Vec::with_capacity((size.width * size.height) as usize);
    for row in 0..size.height as usize {
        let start = row * (padded_row as usize);
        let end = start + (row_bytes as usize);
        out.extend_from_slice(bytemuck::cast_slice::<u8, LightMask>(&mapped[start..end]));
    }
    drop(mapped);
    staging.unmap();
    out
}

#[cfg(feature = "compute")]
#[test]
fn gpu_compute_finer_clusters_bin_conservatively_across_monocular_ortho_stereo_and_downlevel() {
    use super::gpu::{GPU_TEX_WIDTH, GPU_TILES_X, GPU_TILES_Y, GpuLightClusterBinner};
    use relic_core::{XrPose, XrStereoViews};

    let Ok(gpu) = crate::GpuContext::headless() else {
        return;
    };
    let mut binner = GpuLightClusterBinner::try_new(&gpu.device)
        .expect("GpuLightClusterBinner runs on baseline downlevel_defaults() without features");

    let gpu_lookup = |proj_cam: &Camera, depth_cam: &Camera, slices: DepthSlices, p: Vec3| {
        let clip = proj_cam.view_proj() * p.extend(1.0);
        if clip.w <= 0.0 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        if ndc.x.abs() > 1.0 || ndc.y.abs() > 1.0 || !(0.0..=1.0).contains(&ndc.z) {
            return None;
        }
        let tx = ((ndc.x * 0.5 + 0.5) * GPU_TILES_X as f32).clamp(0.0, (GPU_TILES_X - 1) as f32)
            as usize;
        let ty = ((0.5 - ndc.y * 0.5) * GPU_TILES_Y as f32).clamp(0.0, (GPU_TILES_Y - 1) as f32)
            as usize;
        let depth = (p - depth_cam.eye).dot(depth_cam.forward());
        let [scale, bias, last, log] = slices.uniform();
        let key = if log > 0.5 {
            depth.max(1.0e-6).log2()
        } else {
            depth
        };
        let slice_pos = key * scale + bias;
        let slice = slice_pos.clamp(0.0, last) as usize;
        let z_max = ((SLICES * Z_BINS_PER_SLICE) - 1) as f32;
        let z_bin = (slice_pos * Z_BINS_PER_SLICE as f32).clamp(0.0, z_max) as usize;
        let tex_x = (slice & 7) * GPU_TILES_X + tx;
        let tex_y = (slice >> 3) * GPU_TILES_Y + ty;
        let z_base_y = GPU_TILES_Y * SLICE_ROWS;
        let z_idx = (z_base_y + (z_bin >> 8)) * (GPU_TEX_WIDTH as usize) + (z_bin & 255);
        Some((tex_y * (GPU_TEX_WIDTH as usize) + tex_x, z_idx))
    };

    // 1. 128-light perspective + spot + directional scene: verify 100% conservative coverage AND
    //    tighter mean lights/cluster than the coarser CPU grid.
    let persp = perspective();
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
    let (cpu_grid, _, _) = assert_conservative(&persp, &lights);
    let cpu_mean = cpu_grid
        .masks()
        .iter()
        .map(|m| m.iter().map(|w| w.count_ones()).sum::<u32>())
        .sum::<u32>() as f32
        / (cpu_grid.masks().len() as f32);

    let gpu_slices = binner.bin_and_dispatch(&gpu.device, &gpu.queue, None, &persp, None, &lights);
    let gpu_texels = read_gpu_cluster_texels(&gpu.device, &gpu.queue, binner.texture());
    let gpu_cluster_count = GPU_TILES_X * GPU_TILES_Y * SLICES;
    let gpu_mean = gpu_texels[..gpu_cluster_count]
        .iter()
        .map(|m| m.iter().map(|w| w.count_ones()).sum::<u32>())
        .sum::<u32>() as f32
        / (gpu_cluster_count as f32);
    assert!(
        gpu_mean <= cpu_mean,
        "finer GPU cluster grid ({gpu_mean:.2} lights/cluster) must be at least as tight as CPU grid ({cpu_mean:.2})"
    );

    let mut seq = Sequence(0x9e37_79b9);
    let mut checked = 0_usize;
    for (i, light) in lights.iter().enumerate() {
        let center = Vec3::new(light.pos_kind[0], light.pos_kind[1], light.pos_kind[2]);
        let range = light.dir_range[3];
        if light.pos_kind[3] < 0.5 || light.pos_kind[3] > 2.5 || range <= 0.0 {
            continue;
        }
        let is_spot = (1.5..2.5).contains(&light.pos_kind[3]);
        let towards_light = Vec3::new(light.dir_range[0], light.dir_range[1], light.dir_range[2])
            .normalize_or_zero();
        let cos_outer = light.spot_shadow[1];
        for _ in 0..1500 {
            let offset = seq.in_unit_ball() * range;
            if is_spot
                && offset.length_squared() > 1.0e-12
                && (-offset.normalize()).dot(towards_light) <= cos_outer
            {
                continue;
            }
            let p = center + offset;
            if let Some((c_idx, z_idx)) = gpu_lookup(&persp, &persp, gpu_slices, p) {
                checked += 1;
                assert!(
                    has(&gpu_texels[c_idx], i) && has(&gpu_texels[z_idx], i),
                    "GPU cluster missed light {i} at {p}"
                );
            }
        }
    }
    assert!(checked > 40_000, "only {checked} GPU samples checked");

    // 2. Orthographic camera (including negative near plane) + hemisphere light.
    let ortho = orthographic();
    let ortho_lights = [
        point(Vec3::new(0.0, 0.5, 0.0), 2.0),
        point(Vec3::new(-9.0, 1.0, 3.0), 5.0),
        point(ortho.eye - ortho.forward() * 3.0, 1.5),
        point(Vec3::new(40.0, 0.0, 0.0), 3.0),
        point(Vec3::new(2.0, 1.5, -2.0), 2.5),
        GpuLight::hemisphere(Vec3::Y, [1.0; 3], [0.2; 3], 1.0),
    ];
    let ortho_slices =
        binner.bin_and_dispatch(&gpu.device, &gpu.queue, None, &ortho, None, &ortho_lights);
    let ortho_texels = read_gpu_cluster_texels(&gpu.device, &gpu.queue, binner.texture());
    for (i, l) in ortho_lights[..5].iter().enumerate() {
        let center = Vec3::new(l.pos_kind[0], l.pos_kind[1], l.pos_kind[2]);
        let r = l.dir_range[3];
        for _ in 0..800 {
            let p = center + seq.in_unit_ball() * r;
            if let Some((c_idx, z_idx)) = gpu_lookup(&ortho, &ortho, ortho_slices, p) {
                assert!(
                    has(&ortho_texels[c_idx], i) && has(&ortho_texels[z_idx], i),
                    "GPU ortho cluster missed light {i} at {p}"
                );
            }
        }
    }

    // 3. Stereo multiview asymmetric FoV pair.
    let stereo = XrStereoViews::from_head_pose(
        XrPose::from_position(Vec3::new(0.0, 2.0, 10.0)),
        0.064,
        1.05,
        1.0,
    );
    let (left_cam, right_cam) = (stereo.left_camera(), stereo.right_camera());
    let stereo_slices = binner.bin_and_dispatch(
        &gpu.device,
        &gpu.queue,
        None,
        &left_cam,
        Some(&right_cam),
        &lights[..26],
    );
    let stereo_texels = read_gpu_cluster_texels(&gpu.device, &gpu.queue, binner.texture());
    let mut stereo_checked = 0_usize;
    for (i, l) in lights[2..26].iter().enumerate() {
        let idx = i + 2;
        let center = Vec3::new(l.pos_kind[0], l.pos_kind[1], l.pos_kind[2]);
        let r = l.dir_range[3];
        for _ in 0..250 {
            let p = center + seq.in_unit_ball() * r;
            for eye_cam in [&left_cam, &right_cam] {
                if let Some((c_idx, z_idx)) = gpu_lookup(eye_cam, &left_cam, stereo_slices, p) {
                    stereo_checked += 1;
                    assert!(
                        has(&stereo_texels[c_idx], idx) && has(&stereo_texels[z_idx], idx),
                        "GPU stereo cluster missed light {idx} at {p}"
                    );
                }
            }
        }
    }
    assert!(stereo_checked > 1000);

    // 4. Downlevel WebGL2-class device (`0` storage buffers / storage textures) falls back cleanly
    //    to the CPU `48 × 27` grid without panicking.
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    if let Ok(adapter) =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        && let Ok((dl_device, dl_queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("test-clusters-webgl2-fallback"),
                required_features: wgpu::Features::empty(),
                required_limits:
                    wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits()),
                ..Default::default()
            }))
    {
        let mut fallback_clusters = LightClusters::default();
        let binding = fallback_clusters
            .update_with_right(
                &dl_device,
                &dl_queue,
                None,
                &persp,
                None,
                &lights[..10],
                [640, 360],
            )
            .expect("CPU fallback produces valid LightClusterBinding");
        assert_eq!(binding.grid[2], (TILES_X - 1) as f32);
        assert_eq!(binding.grid[3], (TILES_Y - 1) as f32);
    }
}
