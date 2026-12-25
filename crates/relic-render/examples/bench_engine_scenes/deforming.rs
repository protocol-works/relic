//! Benchmark 10 of `bench_engine`: frames filled by skinned and vertex-animated meshes.

use std::error::Error;
use std::f32::consts::TAU;

use glam::Vec3;
use relic_core::{
    AmbientLight, Camera, DirectionalLight, PerspectiveCamera, Scene, Skeleton, SkinnedMesh,
    StandardMaterial, VatMesh, VatSource, pack_vat_position_texture, sphere_mesh,
};
use relic_render::{GpuContext, OffscreenTarget};

use super::{RETINA_HEIGHT, RETINA_WIDTH, bench_scene_frame};

/// Which deforming-mesh pass fills the frame of benchmark 10.
#[derive(Clone, Copy)]
pub(super) enum Deforming {
    Skinned,
    Vat,
}

/// A `6 × 4` wall of skinned spheres or VAT sheets that fills the view, under an ambient light
/// and one shadowed sun.
pub(super) fn deforming_scene(kind: Deforming) -> (Scene, Camera) {
    let mut scene = Scene::new()
        .with_background(0x0b1020)
        .with_ambient_light(AmbientLight::new(0xb8c8ff, 0.2))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.4, 0.6, 0.7), 2.0).with_cast_shadow(true),
        );
    let material = StandardMaterial::from_hex(0xd8c8a8).with_roughness(0.5);
    let (cols, rows) = (32_u32, 32_u32);
    let bounds = relic_core::Aabb::new(Vec3::new(-1.0, -1.0, -0.2), Vec3::new(1.0, 1.0, 0.2));
    let wave: Vec<Vec3> = (0..rows * cols)
        .map(|i| {
            let (u, v) = ((i % cols) as f32 / 31.0, (i / cols) as f32 / 31.0);
            // Rows run top to bottom so the sheet faces the camera.
            Vec3::new(
                u * 2.0 - 1.0,
                1.0 - v * 2.0,
                0.2 * (u * TAU).sin() * (v * TAU).cos(),
            )
        })
        .collect();
    let sheet = scene.add_texture(pack_vat_position_texture(cols, rows, bounds, &wave));
    for i in 0..24 {
        let at = Vec3::new((i % 6) as f32 * 2.0 - 5.0, (i / 6) as f32 * 2.0 - 3.0, 0.0);
        match kind {
            Deforming::Skinned => {
                // No joints: the palette is identity, so the mesh is placed by its vertices.
                let mut mesh = sphere_mesh(1.0, 48, 64);
                for vertex in &mut mesh.vertices {
                    vertex.pos = (Vec3::from(vertex.pos) + at).to_array();
                }
                let count = mesh.vertices.len();
                scene.add_skinned_mesh(
                    SkinnedMesh::new(
                        mesh,
                        vec![[0; 4]; count],
                        vec![[1.0, 0.0, 0.0, 0.0]; count],
                        Skeleton::new(Vec::new(), Vec::new()),
                        material,
                    )
                    .with_frustum_culled(false),
                );
            }
            Deforming::Vat => {
                let source = VatSource::from_texture(sheet, cols, rows, bounds);
                scene.add_vat_mesh(
                    VatMesh::new(source, material)
                        .with_subdivision(4)
                        .with_position(at),
                );
            }
        }
    }
    let aspect = RETINA_WIDTH as f32 / RETINA_HEIGHT as f32;
    let camera = PerspectiveCamera::new(0.82, aspect, 0.2, 60.0)
        .look_at(Vec3::new(0.0, 0.0, 9.0), Vec3::ZERO)
        .into_camera();
    (scene, camera)
}

/// Benchmark 10: the skinned frame and the VAT frame.
pub(super) fn bench_deforming_meshes(
    gpu: &GpuContext,
    target: &OffscreenTarget,
) -> Result<(), Box<dyn Error>> {
    for (label, kind) in [
        (
            "10. 24 skinned spheres, 1 shadowed sun + PostFX   ",
            Deforming::Skinned,
        ),
        (
            "10b. 24 bicubic VAT sheets, 1 shadowed sun + Post ",
            Deforming::Vat,
        ),
    ] {
        let (scene, camera) = deforming_scene(kind);
        let ms = bench_scene_frame(gpu, target, &scene, &camera, true)?;
        println!(
            "{label}: median {:8.3} ms/frame | mean {:8.3} ms/frame | p90 {:8.3} ms/frame",
            ms.median, ms.mean, ms.p90
        );
    }
    Ok(())
}
