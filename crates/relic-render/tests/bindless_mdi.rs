//! Headless GPU integration tests for Wave 34B: opt-in bindless texture arrays
//! (`binding_array<texture_2d<f32>, N>`) and single-call multi-draw indexed indirect
//! (`RenderPass::multi_draw_indexed_indirect(_count)`).

use glam::Vec3;
use relic_core::{OrthographicCamera, Transform, box_mesh, plane_mesh};
use relic_render::{
    BINDLESS_TEXTURE_FEATURES, BINDLESS_TEXTURE_SLOTS, BindlessDrawBatch, BindlessDrawInstance,
    BindlessLighting, BindlessMeshPass, BindlessTextureTable, GpuContext, GpuContextOptions,
    GpuFilterMode, GpuTexture2D, GpuTextureDesc, GpuWrapMode, MULTI_DRAW_INDIRECT_COUNT_FEATURES,
    OffscreenTarget, TargetFormats, supported_bindless_texture_features,
    supported_multi_draw_indirect_count_features, supports_bindless_textures,
    supports_multi_draw_indirect_count, wgpu,
};

fn px_at(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * width + x) * 4) as usize;
    [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
}

fn assert_rgb_near(actual: [u8; 4], expected: [u8; 3], tol: u8, label: &str) {
    let dr = actual[0].abs_diff(expected[0]);
    let dg = actual[1].abs_diff(expected[1]);
    let db = actual[2].abs_diff(expected[2]);
    assert!(
        dr <= tol && dg <= tol && db <= tol && actual[3] >= 250,
        "{label}: expected RGBA ~({},{},{},255) +/- {tol}, got {:?}",
        expected[0],
        expected[1],
        expected[2],
        actual,
    );
}

#[test]
fn default_headless_context_keeps_bindless_and_mdi_count_disabled() {
    let gpu = match GpuContext::headless() {
        Ok(gpu) => gpu,
        Err(e) => {
            eprintln!("skipping bindless_mdi baseline test (no GPU adapter): {e}");
            return;
        }
    };

    assert_eq!(gpu.device.features(), wgpu::Features::empty());
    assert!(!supports_bindless_textures(&gpu.device));
    assert!(!supports_multi_draw_indirect_count(&gpu.device));

    // Constructing bindless resources on a baseline Features::empty() device returns None cleanly
    // without emitting any GPU validation error.
    let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    assert!(BindlessTextureTable::try_new(&gpu.device, &gpu.queue).is_none());
    assert!(BindlessTextureTable::create_bind_group_layout(&gpu.device, 16).is_none());
    let validation_err = pollster::block_on(scope.pop());
    assert!(
        validation_err.is_none(),
        "baseline fallback must not emit GPU validation errors: {validation_err:?}"
    );
}

#[test]
fn bindless_texture_table_and_multi_draw_indexed_indirect_render_distinct_meshes() {
    let options = GpuContextOptions::new()
        .with_bindless_textures(true)
        .with_multi_draw_indirect_count(true);
    let gpu = match GpuContext::headless_with(options) {
        Ok(gpu) => gpu,
        Err(e) => {
            eprintln!("skipping bindless_mdi GPU test (no GPU adapter): {e}");
            return;
        }
    };

    let expected_bindless =
        supported_bindless_texture_features(&gpu.adapter).contains(BINDLESS_TEXTURE_FEATURES);
    assert_eq!(supports_bindless_textures(&gpu.device), expected_bindless);
    let expected_mdi_count = supported_multi_draw_indirect_count_features(&gpu.adapter)
        .contains(MULTI_DRAW_INDIRECT_COUNT_FEATURES);
    assert_eq!(
        supports_multi_draw_indirect_count(&gpu.device),
        expected_mdi_count
    );

    if !supports_bindless_textures(&gpu.device) {
        eprintln!(
            "skipping bindless_mdi render assertions: adapter {:?} does not support BINDLESS_TEXTURE_FEATURES",
            gpu.adapter.get_info().name
        );
        return;
    }

    let val_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let int_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Internal);

    let mut table = BindlessTextureTable::try_with_options(
        &gpu.device,
        &gpu.queue,
        BINDLESS_TEXTURE_SLOTS,
        GpuWrapMode::ClampToEdge,
        GpuFilterMode::Nearest,
    )
    .expect("BindlessTextureTable supported");
    assert_eq!(table.capacity(), BINDLESS_TEXTURE_SLOTS);
    assert_eq!(table.occupied_count(), 0);
    assert!(!table.is_dirty());
    assert_eq!(table.rebuild_count(), 0);
    // Out-of-range slot operations fail cleanly without marking dirty or panicking.
    assert!(!table.clear_slot(BINDLESS_TEXTURE_SLOTS));

    let make_tex = |label: &str, w: u32, h: u32, rgba: &[u8]| {
        GpuTexture2D::new(
            &gpu.device,
            &gpu.queue,
            GpuTextureDesc::srgb(w, h)
                .with_label(label)
                .with_wrap(GpuWrapMode::ClampToEdge)
                .with_filter(GpuFilterMode::Nearest),
            rgba,
        )
    };

    let tex_red = make_tex(
        "bindless-red",
        2,
        2,
        &[
            240, 20, 30, 255, 240, 20, 30, 255, 240, 20, 30, 255, 240, 20, 30, 255,
        ],
    );
    let tex_green = make_tex(
        "bindless-green",
        2,
        2,
        &[
            20, 230, 50, 255, 20, 230, 50, 255, 20, 230, 50, 255, 20, 230, 50, 255,
        ],
    );
    let tex_split_blue_yellow = make_tex(
        "bindless-split",
        2,
        1,
        &[25, 60, 245, 255, 250, 220, 15, 255],
    );
    let tex_magenta = make_tex("bindless-magenta", 1, 1, &[220, 30, 210, 255]);

    // Populate non-contiguous slots (3, 17, 42) and leave slot 59 untouched (white fallback!).
    assert!(table.set_texture(3, &tex_red));
    assert!(table.set_texture(17, &tex_green));
    assert!(table.set_texture(42, &tex_split_blue_yellow));
    assert_eq!(table.occupied_count(), 3);
    assert!(table.is_dirty());

    let _ = table.prepare(&gpu.device);
    assert!(!table.is_dirty());
    assert_eq!(table.rebuild_count(), 1);

    // Steady-state prepare performs zero bind-group rebuilds.
    let _ = table.prepare(&gpu.device);
    assert_eq!(table.rebuild_count(), 1);

    let formats = TargetFormats::single_sample();
    let (width, height) = (160_u32, 64_u32);
    let target = OffscreenTarget::new(&gpu.device, width, height, formats);

    let mut pass = BindlessMeshPass::try_new(&gpu.device, formats, &table)
        .expect("BindlessMeshPass supported");
    assert_eq!(pass.table_capacity(), BINDLESS_TEXTURE_SLOTS);
    assert_eq!(pass.supports_indirect_count(), expected_mdi_count);

    // Pack two distinct indexed geometries into one shared vertex/index atlas:
    // - `tile_mesh`: 1.6 × 1.6 XZ plane
    // - `crate_mesh`: 1.6 × 0.4 × 1.6 3D box (top face visible from +Y)
    let mut batch = BindlessDrawBatch::new();
    let tile_mesh = batch
        .add_mesh(&plane_mesh(1.6, 1.6))
        .expect("pack plane mesh");
    let crate_mesh = batch
        .add_mesh(&box_mesh(Vec3::new(1.6, 0.4, 1.6)))
        .expect("pack box mesh");
    assert_eq!(batch.mesh_count(), 2);

    // Top-down orthographic camera framing X in [-5.0, 5.0] across 160 px (16 px per world unit)
    // and Z in [-2.0, 2.0] across 64 px.
    let camera = OrthographicCamera::new(2.0, target.aspect(), 0.1, 20.0).look_at_with_up(
        Vec3::new(0.0, 5.0, 0.0),
        Vec3::ZERO,
        Vec3::NEG_Z,
    );

    // Four meshes across X = [-3.6, -1.2, +1.2, +3.6], mixing `plane_mesh` and `box_mesh`:
    // 1. X = -3.6 (`tile_mesh`): slot 3 -> Red
    // 2. X = -1.2 (`crate_mesh`): slot 17 -> Green
    // 3. X = +1.2 (`tile_mesh`): slot 42 -> 2x1 split pattern (left half Blue, right half Yellow)
    // 4. X = +3.6 (`crate_mesh`): slot 59 (unoccupied!) -> 1x1 White fallback
    assert!(batch.push_draw(
        tile_mesh,
        BindlessDrawInstance::new(Transform::from_xyz(-3.6, 0.0, 0.0), 3),
    ));
    assert!(batch.push_draw(
        crate_mesh,
        BindlessDrawInstance::new(Transform::from_xyz(-1.2, 0.0, 0.0), 17),
    ));
    assert!(batch.push_draw(
        tile_mesh,
        BindlessDrawInstance::new(Transform::from_xyz(1.2, 0.0, 0.0), 42),
    ));
    assert!(batch.push_draw(
        crate_mesh,
        BindlessDrawInstance::new(Transform::from_xyz(3.6, 0.0, 0.0), 59),
    ));
    assert_eq!(batch.draw_count(), 4);
    assert_eq!(batch.instance_count(), 4);

    pass.upload(
        &gpu.device,
        &gpu.queue,
        &camera,
        BindlessLighting::unlit(),
        &batch,
    );
    assert_eq!(pass.active_draw_count(), 4);

    let render_and_read = |pass: &BindlessMeshPass, table: &mut BindlessTextureTable| -> Vec<u8> {
        let table_bg = table.prepare(&gpu.device);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut rp = target.begin(&mut encoder, wgpu::Color::BLACK);
            pass.draw(&mut rp, table_bg);
        }
        gpu.queue.submit([encoder.finish()]);
        target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("readback rendered bindless MDI target")
    };

    let rgba = render_and_read(&pass, &mut table);

    // World X -> pixel X mapping: px_x = ((world_x + 5.0) / 10.0) * 160.0
    // -3.6 -> px 22, -1.2 -> px 61, +1.2 -> px 99 (left half px 92, right half px 106), +3.6 -> px 138
    assert_rgb_near(
        px_at(&rgba, width, 22, 32),
        [240, 20, 30],
        4,
        "mesh 0 (slot 3 red)",
    );
    assert_rgb_near(
        px_at(&rgba, width, 61, 32),
        [20, 230, 50],
        4,
        "mesh 1 (slot 17 green)",
    );
    assert_rgb_near(
        px_at(&rgba, width, 92, 32),
        [25, 60, 245],
        4,
        "mesh 2 left half (slot 42 blue)",
    );
    assert_rgb_near(
        px_at(&rgba, width, 106, 32),
        [250, 220, 15],
        4,
        "mesh 2 right half (slot 42 yellow)",
    );
    assert_rgb_near(
        px_at(&rgba, width, 138, 32),
        [255, 255, 255],
        2,
        "mesh 3 (unoccupied slot 59 white fallback)",
    );
    // Gap between meshes stays cleared black.
    assert_rgb_near(px_at(&rgba, width, 80, 32), [0, 0, 0], 1, "background gap");

    // Mutate slot 59 in-place to magenta without re-uploading geometry or draw buffers: dirty
    // bind-group rebuild updates only that mesh on the next single-call MDI render!
    assert!(table.set_texture(59, &tex_magenta));
    assert!(table.is_dirty());
    let rgba_updated = render_and_read(&pass, &mut table);
    assert_eq!(table.rebuild_count(), 2);
    assert_rgb_near(
        px_at(&rgba_updated, width, 138, 32),
        [220, 30, 210],
        4,
        "mesh 3 after slot 59 hot-swap to magenta",
    );
    // Other slots are unaffected.
    assert_rgb_near(
        px_at(&rgba_updated, width, 22, 32),
        [240, 20, 30],
        4,
        "mesh 0 unchanged after slot 59 hot-swap",
    );

    if let Some(err) = pollster::block_on(int_scope.pop()) {
        panic!("unexpected GPU internal error in bindless_mdi test: {err}");
    }
    if let Some(err) = pollster::block_on(val_scope.pop()) {
        panic!("unexpected GPU validation error in bindless_mdi test: {err}");
    }
}
