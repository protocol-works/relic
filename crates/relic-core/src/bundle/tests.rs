//! Unit, round-trip, and fuzz-safety / corruption-rejection tests for `relic_core::bundle`.

use glam::{Quat, Vec3};

use super::*;
use crate::assets::{GlbBuilder, parse_glb, parse_obj_with_mtl};
use crate::camera::Ray;
use crate::geometry::{BoxGeometry, MeshData, SphereGeometry, TorusGeometry, Vertex};
use crate::material::{
    BlendMode, DetailMap, Parallax, PhysicalMaterial, StandardMaterial, SurfaceWeathering,
};
use crate::math::hash;
use crate::raycast::Aabb;
use crate::scene::Transform;
use crate::texture::{
    CompressedFormat, Texture2D, TextureFilter, TextureId, TextureWrap, full_mip_level_count,
    mip_extent,
};
use crate::world::{Mesh, Scene};

fn assert_mesh_bit_exact(a: &MeshData, b: &MeshData) {
    assert_eq!(a.vertices.len(), b.vertices.len());
    assert_eq!(a.indices, b.indices);
    assert_eq!(a.lightmap_uvs.len(), b.lightmap_uvs.len());
    for (va, vb) in a.vertices.iter().zip(&b.vertices) {
        assert_eq!(va.pos.map(f32::to_bits), vb.pos.map(f32::to_bits));
        assert_eq!(va.normal.map(f32::to_bits), vb.normal.map(f32::to_bits));
        assert_eq!(va.uv.map(f32::to_bits), vb.uv.map(f32::to_bits));
    }
    for (la, lb) in a.lightmap_uvs.iter().zip(&b.lightmap_uvs) {
        assert_eq!(la.map(f32::to_bits), lb.map(f32::to_bits));
    }
    assert_eq!(a.local_aabb(), b.local_aabb());
}

#[test]
fn exact_f32_mesh_with_lightmap_uvs_and_aabb_round_trips_bit_exact() {
    let mut torus = TorusGeometry::new(1.75, 0.45, 24, 36).to_mesh_data();
    let lm_uvs: Vec<[f32; 2]> = (0..torus.vertices.len())
        .map(|i| [(i as f32) * 0.001, 1.0 - (i as f32) * 0.0005])
        .collect();
    torus = torus.with_lightmap_uvs(lm_uvs);
    let empty = MeshData::default();

    let mut writer = BundleWriter::new();
    writer.add_mesh("torus", &torus);
    writer.add_mesh("empty", &empty);
    let bytes = writer.finish().expect("bundle finish");

    let reader = BundleReader::new(&bytes).expect("bundle reader");
    reader.verify_integrity().expect("integrity ok");
    assert_eq!(reader.version(), BUNDLE_VERSION);

    let info = reader.inspect_mesh(0).expect("inspect mesh");
    assert_eq!(info.encoding, MeshEncoding::ExactF32);
    assert_eq!(info.vertex_count as usize, torus.vertices.len());
    assert_eq!(info.triangle_count as usize, torus.triangle_count());
    assert!(info.has_lightmap_uvs);
    assert_eq!(info.local_aabb, torus.local_aabb());

    let decoded = reader.read_mesh_by_name("torus").expect("torus mesh");
    assert_mesh_bit_exact(&torus, &decoded);

    let decoded_empty = reader.read_mesh_by_name("empty").expect("empty mesh");
    assert!(decoded_empty.is_empty());
    assert_eq!(decoded_empty.local_aabb(), None);
}

#[test]
fn quantized16_mesh_halves_vertex_payload_and_preserves_geometry() {
    let mut sphere = SphereGeometry::new(2.5, 32).to_mesh_data();
    let lm: Vec<[f32; 2]> = sphere
        .vertices
        .iter()
        .map(|v| [v.uv[0] * 0.5 + 0.25, v.uv[1] * 0.5])
        .collect();
    sphere = sphere.with_lightmap_uvs(lm);

    let mut exact_w = BundleWriter::new();
    exact_w.add_mesh_encoded("s", &sphere, MeshEncoding::ExactF32);
    let exact_bytes = exact_w.finish().expect("exact finish");

    let mut quant_w = BundleWriter::new();
    quant_w.add_mesh_encoded("s", &sphere, MeshEncoding::Quantized16);
    let quant_bytes = quant_w.finish().expect("quant finish");

    // 32+8 = 40 bytes/vert vs 16+4 = 20 bytes/vert (+ 2 bytes/index).
    assert!(
        quant_bytes.len() < exact_bytes.len() * 7 / 10,
        "expected Quantized16 ({}) to be significantly smaller than ExactF32 ({})",
        quant_bytes.len(),
        exact_bytes.len()
    );

    let reader = BundleReader::new(&quant_bytes).expect("quant reader");
    let decoded = reader.read_mesh_by_name("s").expect("quant mesh");
    assert_eq!(decoded.vertices.len(), sphere.vertices.len());
    assert_eq!(decoded.indices, sphere.indices);
    assert!(decoded.has_lightmap_uvs());

    for (orig, dec) in sphere.vertices.iter().zip(&decoded.vertices) {
        let p0 = Vec3::from(orig.pos);
        let p1 = Vec3::from(dec.pos);
        assert!(
            p0.distance(p1) < 2e-4,
            "Quantized16 position error too high: {p0} vs {p1}"
        );
        let n0 = Vec3::from(orig.normal).normalize();
        let n1 = Vec3::from(dec.normal).normalize();
        assert!(
            n0.dot(n1) > 0.9998,
            "octahedral normal dot too low: {} ({n0} vs {n1})",
            n0.dot(n1)
        );
        assert!((orig.uv[0] - dec.uv[0]).abs() < 5e-5);
        assert!((orig.uv[1] - dec.uv[1]).abs() < 5e-5);
    }
}

#[test]
fn textures_preserve_rgba8_mip_chains_and_bc_astc_compressed_payloads_verbatim() {
    let cpu_mipped = Texture2D::checkerboard(32, 4, 0xffaa22, 0x112233)
        .with_wrap(TextureWrap::MirrorRepeat)
        .with_filter(TextureFilter::Linear)
        .with_anisotropy(8)
        .with_cpu_mipmaps();

    let manual_mip_1 = vec![42_u8; 4 * 4 * 4];
    let linear_manual = Texture2D::normal_wave(8, 2.0, 0.5)
        .with_wrap(TextureWrap::ClampToEdge)
        .with_filter(TextureFilter::Nearest)
        .with_generate_mipmaps(false)
        .try_with_mip_levels([manual_mip_1])
        .expect("manual mip");

    // BC7 multi-level compressed texture (16x16 -> 5 levels).
    let bc7_base = Texture2D::uv_grid(16, 4, 1, 0xffffff, 0x202020).with_cpu_mipmaps();
    let bc7_levels: Vec<Vec<u8>> = (0..full_mip_level_count(16, 16))
        .map(|lvl| {
            let (mw, mh) = mip_extent(16, 16, lvl);
            let len = CompressedFormat::Bc7.level_byte_len(mw, mh);
            (0..len)
                .map(|i| ((i + lvl as usize * 17) & 0xff) as u8)
                .collect()
        })
        .collect();
    let bc7_tex = bc7_base
        .try_with_compressed(CompressedFormat::Bc7, bc7_levels)
        .expect("bc7 attach");

    // ASTC 6x6 non-power-of-two compressed texture (19x13 -> 2 levels).
    let astc_fmt = CompressedFormat::astc(6, 6).expect("valid 6x6 astc");
    let astc_rgba = vec![180_u8; 19 * 13 * 4];
    let astc_levels: Vec<Vec<u8>> = (0..2_u32)
        .map(|lvl| {
            let (mw, mh) = mip_extent(19, 13, lvl);
            let len = astc_fmt.level_byte_len(mw, mh);
            (0..len).map(|i| ((i * 7 + 3) & 0xff) as u8).collect()
        })
        .collect();
    let astc_tex = Texture2D::from_linear_rgba8(19, 13, astc_rgba)
        .with_anisotropy(4)
        .try_with_compressed(astc_fmt, astc_levels)
        .expect("astc attach");

    // Also test BC1, BC3, BC4, BC5 formats.
    let mut extra_bc = Vec::new();
    for (label, fmt) in [
        ("bc1", CompressedFormat::Bc1),
        ("bc3", CompressedFormat::Bc3),
        ("bc4", CompressedFormat::Bc4),
        ("bc5", CompressedFormat::Bc5),
    ] {
        let len = fmt.level_byte_len(8, 8);
        let payload: Vec<u8> = (0..len).map(|i| (i as u8) ^ 0x5a).collect();
        let t = Texture2D::checkerboard(8, 2, 0x111111, 0xeeeeee)
            .try_with_compressed(fmt, [payload])
            .expect("bc attach");
        extra_bc.push((label, t));
    }

    let mut writer = BundleWriter::new();
    writer.add_texture("cpu_mipped", &cpu_mipped);
    writer.add_texture("linear_manual", &linear_manual);
    writer.add_texture("bc7_tex", &bc7_tex);
    writer.add_texture("astc_tex", &astc_tex);
    for (label, t) in &extra_bc {
        writer.add_texture(*label, t);
    }
    let bytes = writer.finish().expect("texture bundle");

    let reader = BundleReader::new(&bytes).expect("reader");
    assert_eq!(
        reader.read_texture_by_name("cpu_mipped").expect("t0"),
        cpu_mipped
    );
    assert_eq!(
        reader.read_texture_by_name("linear_manual").expect("t1"),
        linear_manual
    );
    let dec_bc7 = reader.read_texture_by_name("bc7_tex").expect("bc7");
    assert_eq!(dec_bc7, bc7_tex);
    assert!(dec_bc7.has_cpu_mipmaps());
    assert_eq!(
        dec_bc7.compressed().expect("comp").format(),
        CompressedFormat::Bc7
    );

    let info_astc = reader.inspect_texture(3).expect("inspect astc");
    assert_eq!((info_astc.width, info_astc.height), (19, 13));
    assert_eq!(info_astc.compressed, Some((astc_fmt, 2)));
    assert!(!info_astc.srgb);
    assert_eq!(
        reader.read_texture_by_name("astc_tex").expect("astc"),
        astc_tex
    );

    for (label, expected) in &extra_bc {
        assert_eq!(
            &reader.read_texture_by_name(label).expect("extra bc"),
            expected
        );
    }
}

#[test]
fn materials_round_trip_all_physical_and_detail_extensions_bit_exact() {
    let mut rich = PhysicalMaterial::refractive_glass(0x88ccff, 1.52, 0.08)
        .with_albedo_map(TextureId::from_raw(0))
        .with_normal_map(TextureId::from_raw(1))
        .with_roughness_map(TextureId::from_raw(2))
        .with_emissive_map(TextureId::from_raw(3))
        .with_ao_map(TextureId::from_raw(4))
        .with_ao_intensity(0.75)
        .with_clearcoat(0.85, 0.12)
        .with_sheen(0.45, 0.35, 0xe8b88a)
        .with_anisotropy(0.65, 0.78)
        .with_iridescence(0.8, 1.35)
        .with_translucency(0.3, 0xf2ccb3)
        .with_detail_map(
            DetailMap::new(TextureId::from_raw(5))
                .with_uv_scale(6.0, 6.0)
                .with_uv_offset(0.25, 0.5)
                .with_albedo_strength(0.7)
                .with_normal_strength(0.9)
                .with_mask(true),
        )
        .with_parallax(Parallax::new(0.05).with_steps(10, 40))
        .with_weathering(SurfaceWeathering::moss(0.6))
        .with_wetness(0.4)
        .with_glints(0.5, 96.0)
        .with_hex_tiling(true);
    rich.blend_mode = BlendMode::Alpha;
    rich.iridescence_thickness_range = [120.0, 420.0];
    rich.alpha_cutoff = 0.33;
    rich.alpha_to_coverage = true;
    rich.alpha_mip_scale = 0.45;
    rich.double_sided = true;
    rich.wireframe = true;

    let default_mat = StandardMaterial::default();

    let mut writer = BundleWriter::new();
    writer.add_material("rich", &rich);
    writer.add_material("default", &default_mat);
    let bytes = writer.finish().expect("mat bundle");

    let reader = BundleReader::new(&bytes).expect("mat reader");
    assert_eq!(reader.read_material_by_name("rich").expect("rich"), rich);
    assert_eq!(
        reader.read_material_by_name("default").expect("default"),
        default_mat
    );
}

#[test]
fn prebaked_bvh_hydrates_mesh_cache_and_matches_fresh_sah_raycasts() {
    let torus = TorusGeometry::new(1.6, 0.45, 36, 64).to_mesh_data();
    assert!(!torus.has_cached_bvh());
    let cooked = CookedBvh::from_mesh(&torus);
    assert!(!cooked.is_empty());

    let mut writer = BundleWriter::new();
    let m_idx = writer.add_mesh("torus", &torus);
    let b_idx = writer.add_bvh("torus", &cooked);
    let scene = BundleScene::try_new(
        "main",
        vec![0],
        vec![
            BundleNode::new("torus_node", Transform::IDENTITY)
                .with_primitives(vec![BundlePrimitive::new(m_idx).with_bvh(b_idx)]),
        ],
    )
    .expect("valid scene");
    writer.add_scene("main", &scene);
    let bytes = writer.finish().expect("bvh bundle");

    let bundle = AssetBundle::from_bytes(&bytes).expect("decode bundle");
    let loaded_mesh = bundle.mesh_by_name("torus").expect("loaded torus");
    // Pre-baked BVH was attached directly during AssetBundle::from_bytes with zero SAH rebuild!
    assert!(loaded_mesh.has_cached_bvh());
    assert_eq!(loaded_mesh.bvh().stats(), torus.bvh().stats());

    for i in 0..128_i32 {
        let origin = Vec3::new(
            (hash(i, 1) * 2.0 - 1.0) * 3.0,
            (hash(i, 2) * 2.0 - 1.0) * 3.0,
            3.5,
        );
        let target = Vec3::new(
            (hash(i, 3) * 2.0 - 1.0) * 2.0,
            (hash(i, 4) * 2.0 - 1.0) * 2.0,
            -3.5,
        );
        let ray = Ray::new(origin, target - origin);
        let hit_expected = torus.raycast_sided(&ray, true);
        let hit_loaded = loaded_mesh.raycast_sided(&ray, true);
        match (hit_expected, hit_loaded) {
            (None, None) => {}
            (Some(a), Some(b)) => {
                assert_eq!(a.face_index, b.face_index);
                assert!((a.distance - b.distance).abs() < 1e-5);
                assert!(a.point.distance(b.point) < 1e-5);
            }
            other => panic!("ray {i} mismatch: {other:?}"),
        }
    }
}

#[cfg(feature = "meshlets")]
#[test]
fn meshlet_dag_round_trips_bit_exact_and_preserves_lod_cuts() {
    use crate::camera::PerspectiveCamera;
    use crate::meshlet::{MeshletCullParams, build_meshlet_dag, select_dag_cut};
    use glam::Mat4;

    let mesh = TorusGeometry::new(2.0, 0.65, 48, 72).to_mesh_data();
    let dag = build_meshlet_dag(&mesh);
    assert!(dag.max_lod_level >= 2);

    let mut writer = BundleWriter::new();
    writer.add_meshlet_dag("torus_dag", &dag);
    let bytes = writer.finish().expect("meshlet bundle");

    let reader = BundleReader::new(&bytes).expect("reader");
    assert_ne!(reader.flags() & BUNDLE_FLAG_HAS_MESHLETS, 0);
    let summary = reader.inspect_meshlet_dag(0).expect("summary");
    assert_eq!(summary.cluster_count as usize, dag.clusters.len());
    assert_eq!(summary.group_count as usize, dag.groups.len());
    assert_eq!(summary.leaf_triangle_count, dag.leaf_triangle_count);
    assert_eq!(summary.max_lod_level, dag.max_lod_level);

    let decoded = reader.read_meshlet_dag_by_name("torus_dag").expect("dag");
    assert!(dag.content_eq(&decoded));
    assert_ne!(dag.id(), decoded.id());

    for dist in [2.2_f32, 6.0, 18.0] {
        let cam = PerspectiveCamera::new(0.8, 16.0 / 9.0, 0.05, 200.0)
            .look_at(Vec3::new(0.0, 0.0, dist), Vec3::ZERO)
            .into_camera();
        let params = MeshletCullParams::new(Mat4::IDENTITY, cam, 720.0, 1.5);
        let cut_orig = select_dag_cut(&dag, &params);
        let cut_dec = select_dag_cut(&decoded, &params);
        assert_eq!(cut_orig.visible_clusters, cut_dec.visible_clusters);
        assert_eq!(cut_orig.stats, cut_dec.stats);
    }
}

#[test]
fn obj_and_gltf_cooking_and_scene_instantiation_round_trip() {
    let obj_src = "\
mtllib demo.mtl
o pedestal
usemtl stone
v -1 0 -1
v  1 0 -1
v  1 0  1
v -1 0  1
vn 0 1 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
f 1/1/1 4/4/1 3/3/1
f 1/1/1 3/3/1 2/2/1
";
    let mtl_src = "\
newmtl stone
Kd 0.6 0.55 0.5
Pr 0.75
Pm 0.05
";
    let obj = parse_obj_with_mtl(obj_src, mtl_src).expect("parse obj");
    let opts = BundleCookOptions::new().with_optimize_vertex_cache(true);
    let obj_bundle = AssetBundle::cook_obj(&obj, &opts);
    let obj_bytes = obj_bundle.to_bytes().expect("obj bundle bytes");
    let obj_reloaded = AssetBundle::from_bytes(&obj_bytes).expect("reload obj bundle");
    assert_eq!(obj_reloaded.meshes().len(), 1);
    assert_eq!(obj_reloaded.materials().len(), 1);
    assert_eq!(obj_reloaded.bvhs().len(), 1);

    let mut scene_from_obj = Scene::new();
    let inst_obj = obj_reloaded.instantiate_into(&mut scene_from_obj);
    assert_eq!(inst_obj.root_nodes.len(), 1);
    let down_ray = Ray::new(Vec3::new(0.0, 3.0, 0.0), Vec3::NEG_Y);
    assert!(scene_from_obj.pick(&down_ray).is_some());

    // Author a hierarchical textured GLB via GltfExporter -> parse_glb -> cook_gltf -> .relicpack.
    let mut authored = Scene::new();
    let checker = authored.add_texture(Texture2D::checkerboard(16, 4, 0xffaa00, 0x223344));
    let root_grp = authored.add_group(
        "rig_root",
        Transform::from_xyz(1.5, 0.0, -2.0).with_rotation(Quat::from_rotation_y(0.3)),
    );
    let _box_node = authored.add_mesh_to(
        root_grp,
        Mesh::new(
            BoxGeometry::new(1.0, 2.0, 1.0),
            StandardMaterial::gold().with_albedo_map(checker),
        )
        .with_name("pillar")
        .with_xyz(0.0, 1.0, 0.0),
    );
    let glb_bytes = crate::GltfExporter::new().write_glb(&authored);
    let gltf = parse_glb(&glb_bytes).expect("parse glb");

    let cooked_gltf = AssetBundle::cook_gltf(&gltf, &BundleCookOptions::new());
    let pack_bytes = cooked_gltf.to_bytes().expect("gltf pack bytes");
    let loaded_gltf = AssetBundle::from_bytes(&pack_bytes).expect("load gltf pack");

    assert_eq!(loaded_gltf.textures().len(), 1);
    assert_eq!(loaded_gltf.meshes().len(), 1);
    assert!(loaded_gltf.meshes()[0].1.has_cached_bvh());

    let mut target_scene = Scene::new();
    let inst = loaded_gltf.instantiate_into(&mut target_scene);
    assert_eq!(inst.textures.len(), 1);
    assert_eq!(inst.root_nodes.len(), 1);
    let hit_ray = Ray::new(Vec3::new(1.5, 1.0, 3.0), Vec3::NEG_Z);
    assert!(target_scene.pick(&hit_ray).is_some());

    // Also test GlbBuilder minimal container round-trip.
    let empty_gltf = parse_glb(&GlbBuilder::new().build()).expect("empty glb");
    let empty_pack = AssetBundle::cook_gltf(&empty_gltf, &BundleCookOptions::new())
        .to_bytes()
        .expect("empty pack");
    let loaded_empty = AssetBundle::from_bytes(&empty_pack).expect("empty pack loads");
    assert!(loaded_empty.meshes().is_empty());
}

#[test]
fn corrupt_truncated_cyclic_and_oom_inputs_return_structured_errors_without_panics() {
    let mut writer = BundleWriter::new();
    let cube = BoxGeometry::new(1.0, 1.0, 1.0).to_mesh_data();
    let tex = Texture2D::checkerboard(8, 2, 0xffffff, 0x000000);
    let bvh = CookedBvh::from_mesh(&cube);
    writer.add_mesh("cube", &cube);
    writer.add_texture("tex", &tex);
    writer.add_bvh("cube", &bvh);
    let valid = writer.finish().expect("valid bundle");

    // 1. Empty & every truncated prefix must fail cleanly without panicking.
    assert_eq!(
        BundleReader::new(&[]).unwrap_err(),
        BundleError::UnexpectedEof
    );
    for cut in 0..valid.len() {
        let _ = AssetBundle::from_bytes(&valid[..cut]).expect_err("truncated prefix must fail");
    }

    // 2. Bad magic & unsupported version.
    let mut bad_magic = valid.clone();
    bad_magic[0] = b'X';
    assert_eq!(
        BundleReader::new(&bad_magic).unwrap_err(),
        BundleError::InvalidMagic
    );

    let mut bad_ver = valid.clone();
    bad_ver[8..12].copy_from_slice(&99_u32.to_le_bytes());
    assert_eq!(
        BundleReader::new(&bad_ver).unwrap_err(),
        BundleError::UnsupportedVersion(99)
    );

    // 3. Header bit flip -> HeaderChecksumMismatch.
    let mut bad_hdr = valid.clone();
    bad_hdr[16] ^= 0x01;
    assert!(matches!(
        BundleReader::new(&bad_hdr),
        Err(BundleError::HeaderChecksumMismatch { .. })
    ));

    // 4. TOC bit flip -> TocChecksumMismatch.
    let toc_offset = u64::from_le_bytes(valid[32..40].try_into().unwrap()) as usize;
    let mut bad_toc = valid.clone();
    bad_toc[toc_offset] ^= 0x01;
    assert!(matches!(
        BundleReader::new(&bad_toc),
        Err(BundleError::TocChecksumMismatch { .. })
    ));

    // 5. Payload bit flip -> EntryChecksumMismatch on lazy read AND PayloadChecksumMismatch on verify.
    let mut bad_payload = valid.clone();
    bad_payload[72] ^= 0x80;
    let reader = BundleReader::new(&bad_payload).expect("header/toc still valid");
    assert!(matches!(
        reader.read_mesh(0),
        Err(BundleError::EntryChecksumMismatch { .. })
    ));
    assert!(matches!(
        reader.verify_integrity(),
        Err(BundleError::PayloadChecksumMismatch { .. })
    ));

    // 6. Kind mismatch & missing entry lookup.
    let ok_reader = BundleReader::new(&valid).expect("ok reader");
    assert!(matches!(
        ok_reader.read_texture_by_name("cube"),
        Err(BundleError::KindMismatch { .. })
    ));
    assert!(matches!(
        ok_reader.read_mesh_by_name("nonexistent"),
        Err(BundleError::EntryNotFound(_))
    ));

    // 7. Duplicate (kind, name) rejected by writer.
    let mut dup_w = BundleWriter::new();
    dup_w.add_mesh("same", &cube);
    dup_w.add_mesh("same", &cube);
    assert!(matches!(
        dup_w.finish(),
        Err(BundleError::DuplicateEntry { .. })
    ));

    // 8. Released texture pixels rejected cleanly.
    let mut released = Texture2D::solid_rgba8([255, 0, 0, 255], true);
    released.release_pixels();
    let mut rel_w = BundleWriter::new();
    rel_w.add_texture("gone", &released);
    assert!(matches!(rel_w.finish(), Err(BundleError::InvalidInput(_))));

    // 9. Cyclic CookedBvh topology rejected without infinite recursion.
    let aabb = Aabb::new(Vec3::ZERO, Vec3::ONE);
    let cyclic_nodes = vec![
        CookedBvhNode {
            aabb,
            right_or_first: 0,
            tri_count: 0,
        },
        CookedBvhNode {
            aabb,
            right_or_first: 0,
            tri_count: 1,
        },
    ];
    assert!(matches!(
        CookedBvh::try_new(cyclic_nodes, vec![0]),
        Err(BundleError::CorruptPayload {
            kind: BundleEntryKind::Bvh,
            ..
        })
    ));

    // 10. Cyclic BundleScene node graph rejected without infinite recursion.
    let cyclic_scene = BundleScene::try_new(
        "bad",
        vec![],
        vec![
            BundleNode::new("a", Transform::IDENTITY).with_children(vec![1]),
            BundleNode::new("b", Transform::IDENTITY).with_children(vec![0]),
        ],
    );
    assert!(matches!(
        cyclic_scene,
        Err(BundleError::CorruptPayload {
            kind: BundleEntryKind::Scene,
            ..
        })
    ));

    // 11. OOM-bomb mesh payload (claiming u32::MAX vertices in a tiny valid-CRC entry) fails
    //     immediately before allocation.
    let mut fake_mesh_payload = Vec::new();
    fake_mesh_payload.push(MeshEncoding::ExactF32 as u8);
    fake_mesh_payload.push(0); // flags
    fake_mesh_payload.extend_from_slice(&0_u16.to_le_bytes());
    fake_mesh_payload.extend_from_slice(&u32::MAX.to_le_bytes()); // 4B vertices!
    fake_mesh_payload.extend_from_slice(&0_u32.to_le_bytes());
    assert_eq!(
        super::mesh::decode_mesh(&fake_mesh_payload).unwrap_err(),
        BundleError::UnexpectedEof
    );

    // 12. Out-of-bounds triangle index rejected cleanly.
    let bad_mesh = MeshData::new(
        vec![Vertex::new([0.0; 3], [0.0, 1.0, 0.0], [0.0; 2])],
        vec![0, 0, 5],
    );
    let mut bad_m_w = BundleWriter::new();
    bad_m_w.add_mesh("bad_idx", &bad_mesh);
    assert!(matches!(
        bad_m_w.finish(),
        Err(BundleError::InvalidInput(_))
    ));
}
