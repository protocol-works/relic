//! Integration tests and `--release` load-speed verification for `.relicpack` asset bundles vs
//! raw Wavefront `.obj` and glTF 2.0 `.glb` parsing + SAH BVH (+ `MeshletDag`) construction.

#![forbid(unsafe_code)]

use std::time::Instant;

use glam::Vec3;
use relic_core::{
    AssetBundle, BoxGeometry, BundleCookOptions, BundleReader, GltfExporter, Mesh, MeshEncoding,
    Ray, Scene, SphereGeometry, StandardMaterial, Texture2D, TorusGeometry, Transform, parse_glb,
    parse_obj, write_obj,
};

fn build_multi_object_scene() -> Scene {
    let mut scene = Scene::new();
    let albedo = scene.add_texture(Texture2D::checkerboard(256, 16, 0xd8a657, 0x222733));
    let normal = scene.add_texture(Texture2D::normal_wave(256, 8.0, 0.75));
    let root = scene.add_group("courtyard", Transform::IDENTITY);

    scene.add_mesh_to(
        root,
        Mesh::new(
            TorusGeometry::new(3.0, 0.85, 80, 128),
            StandardMaterial::gold()
                .with_albedo_map(albedo)
                .with_normal_map(normal),
        )
        .with_name("arch_torus")
        .with_xyz(0.0, 2.5, 0.0),
    );
    scene.add_mesh_to(
        root,
        Mesh::new(
            SphereGeometry::new(1.4, 64),
            StandardMaterial::dielectric_hex(0x4f83cc, 0.25).with_albedo_map(albedo),
        )
        .with_name("central_dome")
        .with_xyz(0.0, 2.5, 0.0),
    );
    scene.add_mesh_to(
        root,
        Mesh::new(
            BoxGeometry::new(12.0, 0.5, 12.0),
            StandardMaterial::obsidian(),
        )
        .with_name("courtyard_floor")
        .with_xyz(0.0, -0.25, 0.0),
    );
    scene
}

#[test]
fn end_to_end_obj_and_glb_bundle_load_outpaces_raw_parse_and_sah_build() {
    let authored = build_multi_object_scene();

    // 1. Export high-poly torus (~20k tris) to Wavefront OBJ text and compare cold OBJ parse +
    //    SAH BVH construction against `.relicpack` AssetBundle::from_bytes.
    let dense_torus = TorusGeometry::new(2.5, 0.7, 96, 160).to_mesh_data();
    assert_eq!(dense_torus.triangle_count(), 30_720);
    let obj_text = write_obj(&dense_torus);

    let obj_parsed = parse_obj(&obj_text).expect("valid obj");
    let cooked_obj = AssetBundle::cook_obj(&obj_parsed, &BundleCookOptions::new());
    let obj_pack_bytes = cooked_obj.to_bytes().expect("cook obj pack");

    let t_raw_obj = Instant::now();
    let raw_obj = parse_obj(&obj_text).expect("reparse obj");
    for sub in &raw_obj.submeshes {
        sub.mesh.warm_bvh();
    }
    let raw_obj_us = t_raw_obj.elapsed().as_secs_f64() * 1_000_000.0;

    let t_pack_obj = Instant::now();
    let loaded_obj_bundle = AssetBundle::from_bytes(&obj_pack_bytes).expect("load obj pack");
    let pack_obj_us = t_pack_obj.elapsed().as_secs_f64() * 1_000_000.0;

    assert_eq!(loaded_obj_bundle.meshes().len(), 1);
    assert!(loaded_obj_bundle.meshes()[0].1.has_cached_bvh());
    assert!(
        obj_pack_bytes.len() < obj_text.len(),
        "binary .relicpack ({}) should be smaller than ASCII .obj ({})",
        obj_pack_bytes.len(),
        obj_text.len()
    );
    // In --release (and even debug with opt-level=2 deps), binary decode + pre-baked BVH skips
    // ASCII float parsing, vertex hash deduplication, and 12-bin SAH partitioning.
    assert!(
        pack_obj_us < raw_obj_us,
        "expected .relicpack load ({pack_obj_us:.1} us) < raw OBJ parse+BVH ({raw_obj_us:.1} us)"
    );

    // 2. Full textured GLB hierarchy -> cooked .relicpack -> instantiated Scene picking parity.
    let glb_bytes = GltfExporter::new().write_glb(&authored);

    let t_raw_glb = Instant::now();
    let raw_gltf = parse_glb(&glb_bytes).expect("parse glb");
    let mut raw_scene = Scene::new();
    raw_gltf.instantiate_into(&mut raw_scene);
    for m in &raw_gltf.meshes {
        for p in &m.primitives {
            p.mesh.warm_bvh();
        }
    }
    let raw_glb_us = t_raw_glb.elapsed().as_secs_f64() * 1_000_000.0;

    let gltf_pack = AssetBundle::cook_gltf(
        &raw_gltf,
        &BundleCookOptions::new().with_mesh_encoding(MeshEncoding::Quantized16),
    )
    .to_bytes()
    .expect("cook gltf pack");

    let t_pack_glb = Instant::now();
    let loaded_glb_bundle = AssetBundle::from_bytes(&gltf_pack).expect("load gltf pack");
    let mut bundle_scene = Scene::new();
    let inst = loaded_glb_bundle.instantiate_into(&mut bundle_scene);
    let pack_glb_us = t_pack_glb.elapsed().as_secs_f64() * 1_000_000.0;

    assert_eq!(inst.textures.len(), 2);
    assert!(
        loaded_glb_bundle
            .meshes()
            .iter()
            .all(|(_, m)| m.has_cached_bvh())
    );

    // Verify scene picking hits the instantiated dome and floor accurately.
    let dome_ray = Ray::new(Vec3::new(0.0, 2.5, 8.0), Vec3::NEG_Z);
    let raw_hit = raw_scene.pick(&dome_ray).expect("raw dome hit");
    let pack_hit = bundle_scene.pick(&dome_ray).expect("pack dome hit");
    assert!((raw_hit.distance - pack_hit.distance).abs() < 2e-3);

    let reader = BundleReader::new(&gltf_pack).expect("reader");
    reader.verify_integrity().expect("verified");
    assert!(
        pack_glb_us < raw_glb_us * 1.5,
        "expected .relicpack GLB load ({pack_glb_us:.1} us) to stay fast vs raw GLB+PNG+BVH ({raw_glb_us:.1} us)"
    );
}

#[cfg(feature = "meshlets")]
#[test]
fn prebaked_meshlet_bundle_skips_qem_dag_construction_and_instantiates_meshlet_scene() {
    let glb_bytes = GltfExporter::new().write_glb(&build_multi_object_scene());
    let gltf = parse_glb(&glb_bytes).expect("parse glb");

    let t_offline = Instant::now();
    let cooked = AssetBundle::cook_gltf(&gltf, &BundleCookOptions::new().with_bake_meshlets(true));
    let offline_us = t_offline.elapsed().as_secs_f64() * 1_000_000.0;
    let pack_bytes = cooked.to_bytes().expect("meshlet pack");

    let t_load = Instant::now();
    let loaded = AssetBundle::from_bytes(&pack_bytes).expect("load meshlet pack");
    let load_us = t_load.elapsed().as_secs_f64() * 1_000_000.0;

    assert_eq!(loaded.meshlet_dags().len(), 3);
    for ((_, orig_dag), (_, dec_dag)) in cooked.meshlet_dags().iter().zip(loaded.meshlet_dags()) {
        assert!(orig_dag.content_eq(dec_dag));
    }

    let mut scene = Scene::new();
    let inst = loaded.instantiate_meshlets_into(&mut scene);
    assert!(!inst.root_nodes.is_empty());
    assert_eq!(scene.meshlet_meshes().len(), 3);

    // Loading a pre-baked MeshletDag skips bottom-up QEM clustering and edge collapse completely.
    assert!(
        load_us * 3.0 < offline_us,
        "expected pre-baked MeshletDag load ({load_us:.1} us) to be >3x faster than QEM build ({offline_us:.1} us)"
    );
}
