use std::f32::consts::FRAC_PI_2;
use std::fmt::Write as _;
use std::fs;

use glam::{Mat4, Quat, Vec3};

use super::image::encode_raw_rgba8_image;
use super::json::encode_base64;
use super::*;
use crate::animation::AnimationMixer;
use crate::camera::Ray;
use crate::color::srgb_to_linear;
use crate::geometry::{MeshData, Vertex, torus_mesh};
use crate::gltf_primitive::split_imported_primitive;
use crate::material::{BlendMode, StandardMaterial};
use crate::scene::Transform;
use crate::texture::{Texture2D, TextureFilter, TextureId, TextureWrap};
use crate::world::Scene;

#[test]
fn obj_and_mtl_parse_quads_pentagons_negative_indices_auto_normals_and_materials() {
    let mtl_src = "\
        # PBR + Phong material test\n\
        newmtl BrushedGold\n\
        Kd 0.95 0.78 0.35\n\
        Pm 0.92\n\
        Pr 0.14\n\
        Ke 0.25 0.10 0.0\n\
        \n\
        newmtl FrostedGlass\n\
        Kd 0.60 0.85 1.00\n\
        Ks 0.20 0.20 0.20\n\
        Ns 98.0\n\
        d 0.45\n\
    ";

    // Quad on Z = 0 facing +Z (positive 1-based v/vt) + Pentagon on Y = 2 facing +Y (negative indices, omitted vn).
    let obj_src = "\
        mtllib test_studio.mtl\n\
        o QuadPanel\n\
        usemtl BrushedGold\n\
        v -1.0 -1.0 0.0\n\
        v  1.0 -1.0 0.0\n\
        v  1.0  1.0 0.0\n\
        v -1.0  1.0 0.0\n\
        vt 0.0 0.0\n\
        vt 1.0 0.0\n\
        vt 1.0 1.0\n\
        vt 0.0 1.0\n\
        f 1/1 2/2 3/3 4/4\n\
        \n\
        g CanopyPentagon\n\
        usemtl FrostedGlass\n\
        v  0.0 2.0 -1.0\n\
        v -1.0 2.0 -0.2\n\
        v -0.6 2.0  1.0\n\
        v  0.6 2.0  1.0\n\
        v  1.0 2.0 -0.2\n\
        f -5 -4 -3 -2 -1\n\
    ";

    let asset = parse_obj_with_mtl(obj_src, mtl_src).expect("parse OBJ+MTL");
    assert_eq!(asset.material_libs, vec!["test_studio.mtl"]);
    assert_eq!(asset.submeshes.len(), 2);

    let quad = &asset.submeshes[0];
    assert_eq!(quad.name, "QuadPanel");
    assert_eq!(quad.material_name.as_deref(), Some("BrushedGold"));
    assert_eq!(quad.mesh.vertices.len(), 4);
    assert_eq!(quad.mesh.triangle_count(), 2);
    for v in &quad.mesh.vertices {
        assert!((Vec3::from_array(v.normal) - Vec3::Z).length() < 1e-5);
    }

    let pent = &asset.submeshes[1];
    assert_eq!(pent.name, "CanopyPentagon");
    assert_eq!(pent.material_name.as_deref(), Some("FrostedGlass"));
    assert_eq!(pent.mesh.vertices.len(), 5);
    assert_eq!(pent.mesh.triangle_count(), 3);
    for v in &pent.mesh.vertices {
        assert!((Vec3::from_array(v.normal) - Vec3::Y).length() < 1e-5);
    }

    let gold = asset.materials.get("BrushedGold").expect("gold");
    let expected_gold_rgb = srgb_to_linear([0.95, 0.78, 0.35]);
    assert!((gold.color[0] - expected_gold_rgb[0]).abs() < 1e-5);
    assert!((gold.metallic - 0.92).abs() < 1e-5);
    assert!((gold.roughness - 0.14).abs() < 1e-5);
    assert!((gold.emissive - 0.25).abs() < 1e-5);
    assert_eq!(gold.blend_mode, BlendMode::Opaque);
    assert!(gold.depth_write);

    let glass = asset.materials.get("FrostedGlass").expect("glass");
    assert!((glass.metallic - 0.20).abs() < 1e-4);
    // Ns = 98 => sqrt(2 / (98 + 2)) = sqrt(0.02)
    let expected_rough = (2.0_f32 / 100.0).sqrt();
    assert!((glass.roughness - expected_rough).abs() < 1e-5);
    assert!((glass.opacity - 0.45).abs() < 1e-5);
    assert_eq!(glass.blend_mode, BlendMode::Alpha);
    assert!(!glass.depth_write);

    // Instantiate into Scene and raycast both imported objects.
    let mut scene = Scene::new();
    let ids = asset.instantiate_into(&mut scene);
    assert_eq!(ids.len(), 2);
    let hit_quad = scene
        .pick(&Ray::new(Vec3::new(0.0, 0.0, 4.0), Vec3::NEG_Z))
        .expect("hit quad");
    assert_eq!(hit_quad.tag, ids[0]);
    let hit_pent = scene
        .pick(&Ray::new(Vec3::new(0.0, 5.0, 0.0), Vec3::NEG_Y))
        .expect("hit pentagon");
    assert_eq!(hit_pent.tag, ids[1]);
}

#[test]
fn write_obj_round_trips_mesh_geometry_losslessly() {
    let original = torus_mesh(1.25, 0.35, 16, 24);
    let exported = write_obj(&original);
    let reimported = parse_obj(&exported).expect("re-parse exported OBJ");
    assert_eq!(reimported.submeshes.len(), 1);
    let round = &reimported.submeshes[0].mesh;
    assert_eq!(round.triangle_count(), original.triangle_count());

    let orig_aabb = original.local_aabb().expect("orig aabb");
    let round_aabb = round.local_aabb().expect("round aabb");
    assert!((orig_aabb.min - round_aabb.min).length() < 1e-5);
    assert!((orig_aabb.max - round_aabb.max).length() < 1e-5);

    let ray = Ray::new(Vec3::new(1.25, 0.0, 3.0), Vec3::NEG_Z);
    let h1 = original.raycast(&ray).expect("orig hit");
    let h2 = round.raycast(&ray).expect("round hit");
    assert!((h1.distance - h2.distance).abs() < 1e-5);
    assert!((h1.normal - h2.normal).length() < 1e-4);
    assert!((h1.uv - h2.uv).length() < 1e-5);
}

#[test]
fn obj_splits_submeshes_exceeding_u16_max_vertices_without_overflow() {
    // 22,000 disjoint triangles => 66,000 unique vertices (> 65,535).
    let tri_count = 22_000usize;
    let vert_count = tri_count * 3;
    let mut obj = String::with_capacity(vert_count * 28 + tri_count * 24);
    obj.push_str("o HugeTerrain\n");
    for i in 0..vert_count {
        let x = (i % 300) as f32 * 0.1;
        let y = (i / 300) as f32 * 0.1;
        writeln!(obj, "v {x} {y} 0.0").expect("write to String");
    }
    for t in 0..tri_count {
        let a = t * 3 + 1;
        let b = a + 1;
        let c = a + 2;
        writeln!(obj, "f {a} {b} {c}").expect("write to String");
    }

    let asset = parse_obj(&obj).expect("parse >65535 vertex OBJ");
    assert_eq!(asset.submeshes.len(), 2);
    assert!(asset.submeshes[0].mesh.vertices.len() <= MAX_SUBMESH_VERTICES);
    assert!(asset.submeshes[1].mesh.vertices.len() <= MAX_SUBMESH_VERTICES);

    let total_verts: usize = asset.submeshes.iter().map(|s| s.mesh.vertices.len()).sum();
    let total_tris: usize = asset
        .submeshes
        .iter()
        .map(|s| s.mesh.triangle_count())
        .sum();
    assert_eq!(total_verts, vert_count);
    assert_eq!(total_tris, tri_count);

    for sub in &asset.submeshes {
        let vlen = sub.mesh.vertices.len();
        for &idx in &sub.mesh.indices {
            assert!((idx as usize) < vlen);
        }
    }
}

fn build_featured_glb_builder() -> GlbBuilder {
    let mut builder = GlbBuilder::new();

    // Textures: sRGB albedo checkerboard (MirrorRepeat + Nearest) and linear wave normal map (ClampToEdge + Linear).
    let albedo_tex = Texture2D::checkerboard(4, 2, 0xff3300, 0x22cc88)
        .with_wrap(TextureWrap::MirrorRepeat)
        .with_filter(TextureFilter::Nearest);
    let normal_tex = Texture2D::normal_wave(4, 1.0, 0.5).with_wrap(TextureWrap::ClampToEdge);

    let albedo_idx = builder.add_texture(&albedo_tex);
    let normal_idx = builder.add_texture(&normal_tex);

    let mat_idx = builder.add_material(
        ImportedMaterial::new("HeroRigMat")
            .with_base_color([0.9, 0.8, 0.7, 0.65])
            .with_metallic_roughness(0.35, 0.25)
            .with_base_color_texture(albedo_idx)
            .with_normal_texture(normal_idx, 0.8)
            .with_emissive([0.4, 0.2, 0.0], None)
            .with_alpha_mode(ImportedAlphaMode::Blend)
            .with_double_sided(true),
    );

    // Skinned + morphed unit box mesh (24 vertices).
    let box_data = MeshData::unit_box();
    let v_len = box_data.vertices.len();
    let joints: Vec<[u16; 4]> = (0..v_len)
        .map(|i| {
            if i % 2 == 0 {
                [0, 1, 0, 0]
            } else {
                [1, 0, 0, 0]
            }
        })
        .collect();
    // Deliberately unnormalized [3.0, 1.0, 0.0, 0.0] to verify automatic weight normalization to [0.75, 0.25, 0, 0].
    let weights: Vec<[f32; 4]> = vec![[3.0, 1.0, 0.0, 0.0]; v_len];
    let morph = ImportedMorphTarget::new("StretchY", vec![[0.0, 0.5, 0.0]; v_len])
        .with_normal_deltas(vec![[0.0, 0.1, 0.0]; v_len]);

    let mesh_idx = builder.add_skinned_mesh(
        "RiggedCube",
        box_data,
        Some(mat_idx),
        joints,
        weights,
        vec![morph],
        vec![0.35],
    );

    // Hierarchy:
    // node 0: Root matrix node translated to (4, 0, 0) & scaled uniformly by 2.0
    // node 1: Child TRS mesh node translated locally by (0, 1.5, 0) => world (4, 3, 0)
    // node 2: Joint 0 bone at identity
    // node 3: Joint 1 bone at (0, 1, 0)
    let joint1 = builder.add_node(ImportedNode::new(
        "BoneTip",
        Transform::from_xyz(0.0, 1.0, 0.0),
    ));
    let joint0 = builder
        .add_node(ImportedNode::new("BoneRoot", Transform::IDENTITY).with_children(vec![joint1]));

    let ibm0 = Mat4::IDENTITY;
    let ibm1 = Mat4::from_translation(Vec3::new(0.0, -1.0, 0.0));
    let skin_idx = builder.add_skin(
        ImportedSkin::new("Armature", vec![joint0, joint1], vec![ibm0, ibm1]).with_skeleton(joint0),
    );

    let child_mesh_node = builder.add_node(
        ImportedNode::new(
            "MeshChild",
            Transform::from_xyz(0.0, 1.5, 0.0).with_rotation(Quat::from_rotation_y(FRAC_PI_2)),
        )
        .with_mesh(mesh_idx)
        .with_skin(skin_idx)
        .with_weights(vec![0.5]),
    );

    let root_matrix = Mat4::from_scale_rotation_translation(
        Vec3::splat(2.0),
        Quat::IDENTITY,
        Vec3::new(4.0, 0.0, 0.0),
    );
    let root_node = builder.add_matrix_node(
        "MatrixRoot",
        root_matrix,
        None,
        vec![child_mesh_node, joint0],
    );
    builder.set_root_nodes(vec![root_node]);

    let q90 = Quat::from_rotation_z(FRAC_PI_2);
    builder.add_animation(ImportedAnimation::new(
        "IdleCycle",
        vec![
            ImportedAnimationChannel::new(
                child_mesh_node,
                ImportedChannelProperty::Translation,
                ImportedInterpolation::Linear,
                vec![0.0, 1.0],
                vec![0.0, 1.5, 0.0, 0.0, 2.5, 0.0],
            ),
            ImportedAnimationChannel::new(
                joint1,
                ImportedChannelProperty::Rotation,
                ImportedInterpolation::Step,
                vec![0.0, 0.5],
                vec![0.0, 0.0, 0.0, 1.0, q90.x, q90.y, q90.z, q90.w],
            ),
            ImportedAnimationChannel::new(
                child_mesh_node,
                ImportedChannelProperty::MorphWeights,
                ImportedInterpolation::Linear,
                vec![0.0, 1.0],
                vec![0.0, 1.0],
            ),
        ],
    ));

    builder
}

#[test]
fn glb_and_base64_gltf_round_trip_hierarchy_materials_textures_skin_morphs_and_animations() {
    let builder = build_featured_glb_builder();

    // Test BOTH binary `.glb` and standalone base64 `data:` URI `.gltf`!
    let glb_bytes = builder.build();
    let gltf_json = builder.build_gltf_embedded();

    let from_glb = parse_glb(&glb_bytes).expect("parse binary GLB");
    let from_gltf = parse_gltf(&gltf_json).expect("parse embedded base64 glTF");

    for asset in [&from_glb, &from_gltf] {
        assert_eq!(asset.images.len(), 2);
        assert_eq!(asset.textures.len(), 2);
        assert_eq!(asset.textures[0].wrap, TextureWrap::MirrorRepeat);
        assert_eq!(asset.textures[0].filter, TextureFilter::Nearest);
        assert!(
            asset.textures[0]
                .texture
                .as_ref()
                .expect("albedo tex")
                .srgb()
        );
        assert_eq!(asset.textures[1].wrap, TextureWrap::ClampToEdge);
        assert_eq!(asset.textures[1].filter, TextureFilter::Linear);
        assert!(
            !asset.textures[1]
                .texture
                .as_ref()
                .expect("normal tex")
                .srgb()
        );

        // PBR material factors & texture indices.
        assert_eq!(asset.materials.len(), 1);
        let mat = &asset.materials[0];
        assert_eq!(mat.name, "HeroRigMat");
        assert!((mat.base_color_factor[0] - 0.9).abs() < 1e-5);
        assert!((mat.base_color_factor[3] - 0.65).abs() < 1e-5);
        assert!((mat.metallic_factor - 0.35).abs() < 1e-5);
        assert!((mat.roughness_factor - 0.25).abs() < 1e-5);
        assert_eq!(mat.base_color_texture, Some(0));
        assert_eq!(mat.normal_texture, Some(1));
        assert!((mat.normal_scale - 0.8).abs() < 1e-5);
        assert_eq!(mat.alpha_mode, ImportedAlphaMode::Blend);
        assert!(mat.double_sided);

        // Mesh, skin weights normalization, and morph targets.
        assert_eq!(asset.meshes.len(), 1);
        let mesh = &asset.meshes[0];
        assert!((mesh.weights[0] - 0.35).abs() < 1e-5);
        let prim = &mesh.primitives[0];
        assert_eq!(prim.mesh.vertices.len(), 24);
        assert_eq!(prim.skin_joints.len(), 24);
        assert_eq!(prim.skin_joints[0], [0, 1, 0, 0]);
        assert_eq!(prim.skin_joints[1], [1, 0, 0, 0]);
        assert!((prim.skin_weights[0][0] - 0.75).abs() < 1e-5);
        assert!((prim.skin_weights[0][1] - 0.25).abs() < 1e-5);
        assert_eq!(prim.morph_targets.len(), 1);
        assert_eq!(prim.morph_targets[0].name, "StretchY");
        assert!((prim.morph_targets[0].position_deltas[0][1] - 0.5).abs() < 1e-5);
        assert!((prim.morph_targets[0].normal_deltas[0][1] - 0.1).abs() < 1e-5);

        // Skin & inverseBindMatrices.
        assert_eq!(asset.skins.len(), 1);
        let skin = &asset.skins[0];
        assert_eq!(skin.joints.len(), 2);
        assert!(
            skin.inverse_bind_matrices[1]
                .abs_diff_eq(Mat4::from_translation(Vec3::new(0.0, -1.0, 0.0)), 1e-5)
        );

        // Animation channels (`Translation`, `Rotation`, `MorphWeights`).
        assert_eq!(asset.animations.len(), 1);
        let anim = &asset.animations[0];
        assert_eq!(anim.name, "IdleCycle");
        assert_eq!(anim.channels.len(), 3);
        assert_eq!(
            anim.channels[0].property,
            ImportedChannelProperty::Translation
        );
        assert_eq!(anim.channels[1].property, ImportedChannelProperty::Rotation);
        assert_eq!(anim.channels[1].interpolation, ImportedInterpolation::Step);
        assert_eq!(
            anim.channels[2].property,
            ImportedChannelProperty::MorphWeights
        );

        // Instantiate into Scene and verify composed matrix+TRS world position & raycast picking!
        let mut scene = Scene::new();
        let inst = asset.instantiate_into(&mut scene);
        assert_eq!(inst.root_nodes.len(), 1);
        assert_eq!(inst.textures.len(), 2);
        assert!(inst.textures[0].is_some());
        assert!(inst.textures[1].is_some());

        // Child mesh node (index 2) sits at local (0, 1.5, 0) under MatrixRoot (pos=(4,0,0), scale=2)
        // => world center (4, 3, 0) with half-extent 1.0 (box 1 * scale 2 => [-1..1] around center).
        let mesh_node_id = inst.node_map[2].expect("mesh node id");
        let world_pos = scene.world_position(mesh_node_id);
        assert!((world_pos - Vec3::new(4.0, 3.0, 0.0)).length() < 1e-4);

        let scene_mat = scene.material_mut(mesh_node_id).expect("scene material");
        assert_eq!(scene_mat.albedo_map, inst.textures[0]);
        assert_eq!(scene_mat.normal_map, inst.textures[1]);
        assert_eq!(scene_mat.blend_mode, BlendMode::Alpha);
        assert!(!scene_mat.depth_write);
        assert!(scene_mat.double_sided);

        let hit = scene
            .pick(&Ray::new(Vec3::new(4.0, 3.0, 8.0), Vec3::NEG_Z))
            .expect("raycast imported glTF mesh");
        assert_eq!(hit.tag, mesh_node_id);
        // Front face of 2x2x2 cube at (4, 3, 0) lies at z = +1.0 => distance from z = 8.0 is 7.0.
        assert!((hit.distance - 7.0).abs() < 1e-4);

        // A ray aimed away from (4, 3, 0) misses cleanly.
        assert!(
            scene
                .pick(&Ray::new(Vec3::new(-5.0, 0.0, 8.0), Vec3::NEG_Z))
                .is_none()
        );
    }
}

#[test]
fn gltf_normalized_accessors_auto_normals_bmp_images_and_large_primitive_splitting_work() {
    // Test normalized u8 VEC2 UVs + u32 indices + missing NORMAL auto-computation + > 65535 vertex split!
    let v_count = 65_600usize;
    let tri_count = 21_866usize; // 21,866 * 3 = 65,598 <= 65,600
    let mut bin: Vec<u8> = Vec::new();

    // View 0: POSITION f32 VEC3
    let pos_off = 0usize;
    for i in 0..v_count {
        let x = (i % 256) as f32;
        let y = (i / 256) as f32;
        bin.extend_from_slice(&x.to_le_bytes());
        bin.extend_from_slice(&y.to_le_bytes());
        bin.extend_from_slice(&0.0_f32.to_le_bytes());
    }
    let pos_len = bin.len();

    // View 1: TEXCOORD_0 normalized u8 VEC2 (stride 4 padded)
    let uv_off = bin.len();
    for i in 0..v_count {
        bin.push((i % 256) as u8);
        bin.push(255u8);
        bin.push(0);
        bin.push(0);
    }
    let uv_len = bin.len() - uv_off;

    // View 2: indices u32 SCALAR referencing vertex 65,597 (> u16::MAX!)
    let idx_off = bin.len();
    for t in 0..tri_count {
        let base = (t * 3) as u32;
        bin.extend_from_slice(&base.to_le_bytes());
        bin.extend_from_slice(&(base + 1).to_le_bytes());
        bin.extend_from_slice(&(base + 2).to_le_bytes());
    }
    let idx_len = bin.len() - idx_off;

    // Tiny valid 1x1 24-bit uncompressed BMP image for built-in BMP decoder verification!
    let mut bmp = vec![0u8; 58];
    bmp[0..2].copy_from_slice(b"BM");
    bmp[2..6].copy_from_slice(&58u32.to_le_bytes());
    bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
    bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
    bmp[18..22].copy_from_slice(&1i32.to_le_bytes());
    bmp[22..26].copy_from_slice(&1i32.to_le_bytes());
    bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
    bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
    // BGR = (0x10, 0x80, 0xF0) + 1 pad byte
    bmp[54..58].copy_from_slice(&[0x10, 0x80, 0xF0, 0x00]);
    let bmp_b64 = encode_base64(&bmp);

    let json = format!(
        r#"{{
            "asset": {{"version": "2.0", "note": "unicode escape \u0041 \uD83D\uDE80"}},
            "buffers": [{{"byteLength": {total}, "uri": "external.bin"}}],
            "bufferViews": [
                {{"buffer": 0, "byteOffset": {pos_off}, "byteLength": {pos_len}}},
                {{"buffer": 0, "byteOffset": {uv_off}, "byteLength": {uv_len}, "byteStride": 4}},
                {{"buffer": 0, "byteOffset": {idx_off}, "byteLength": {idx_len}}}
            ],
            "accessors": [
                {{"bufferView": 0, "componentType": 5126, "count": {v_count}, "type": "VEC3"}},
                {{"bufferView": 1, "componentType": 5121, "normalized": true, "count": {v_count}, "type": "VEC2"}},
                {{"bufferView": 2, "componentType": 5125, "count": {idx_count}, "type": "SCALAR"}}
            ],
            "images": [{{"uri": "data:image/bmp;base64,{bmp_b64}"}}],
            "textures": [{{"source": 0}}],
            "meshes": [{{
                "name": "BigGltfMesh",
                "primitives": [{{
                    "attributes": {{"POSITION": 0, "TEXCOORD_0": 1}},
                    "indices": 2
                }}]
            }}]
        }}"#,
        total = bin.len(),
        idx_count = tri_count * 3,
    );

    let asset = parse_gltf_with_resolver(&json, move |uri| {
        assert_eq!(uri, "external.bin");
        Ok(bin.clone())
    })
    .expect("parse >65535 glTF with resolver");

    // Verify 1x1 BMP decoded to exact RGB [0xF0, 0x80, 0x10, 255].
    let decoded_bmp = asset.images[0].texture.as_ref().expect("decoded bmp");
    assert_eq!((decoded_bmp.width(), decoded_bmp.height()), (1, 1));
    assert_eq!(decoded_bmp.rgba(), &[0xF0, 0x80, 0x10, 255]);

    // Verify >65535-vertex primitive split into 2 valid u16 chunks!
    let prims = &asset.meshes[0].primitives;
    assert_eq!(prims.len(), 2);
    assert!(prims[0].mesh.vertices.len() <= MAX_SUBMESH_VERTICES);
    assert!(prims[1].mesh.vertices.len() <= MAX_SUBMESH_VERTICES);
    assert_eq!(
        prims[0].mesh.triangle_count() + prims[1].mesh.triangle_count(),
        tri_count
    );
    // Normalized u8 UV second channel was 255 => 1.0!
    assert!((prims[0].mesh.vertices[0].uv[1] - 1.0).abs() < 1e-5);

    // Also verify split_imported_primitive keeps skin_joints, skin_weights, and morph_targets 1:1 aligned!
    let synth_verts: Vec<Vertex> = (0..v_count)
        .map(|i| Vertex::new([i as f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0]))
        .collect();
    let synth_tris: Vec<u32> = (0..(tri_count * 3) as u32).collect();
    let synth_joints: Vec<[u16; 4]> = (0..v_count).map(|i| [(i % 64) as u16, 0, 0, 0]).collect();
    let synth_weights: Vec<[f32; 4]> = vec![[1.0, 0.0, 0.0, 0.0]; v_count];
    let synth_morph = vec![ImportedMorphTarget::new(
        "IdxDelta",
        (0..v_count).map(|i| [i as f32, 1.0, 0.0]).collect(),
    )];
    let split_skinned = split_imported_primitive(
        synth_verts,
        Vec::new(),
        synth_tris,
        Some(0),
        synth_joints,
        synth_weights,
        synth_morph,
    );
    assert_eq!(split_skinned.len(), 2);
    for chunk in &split_skinned {
        let n = chunk.mesh.vertices.len();
        assert_eq!(chunk.skin_joints.len(), n);
        assert_eq!(chunk.skin_weights.len(), n);
        assert_eq!(chunk.morph_targets[0].position_deltas.len(), n);
        for k in 0..n {
            let src_id = chunk.mesh.vertices[k].pos[0].round() as usize;
            assert_eq!(chunk.skin_joints[k][0], (src_id % 64) as u16);
            assert!((chunk.morph_targets[0].position_deltas[k][0] - src_id as f32).abs() < 1e-3);
        }
    }
}

#[test]
fn custom_image_decoder_and_filesystem_loaders_work() {
    fn mock_png_decoder(bytes: &[u8], mime: Option<&str>) -> Option<Texture2D> {
        if mime == Some("image/png") && bytes == b"FAKEPNG" {
            Some(Texture2D::solid_rgba8([12, 34, 56, 255], true))
        } else {
            None
        }
    }

    let mut builder = GlbBuilder::new();
    let tex_idx = builder.add_raw_texture(
        "CustomPng",
        "image/png",
        b"FAKEPNG".to_vec(),
        TextureWrap::ClampToEdge,
        TextureFilter::Nearest,
    );
    let mat_idx =
        builder.add_material(ImportedMaterial::new("PngMat").with_base_color_texture(tex_idx));
    let mesh_idx = builder.add_mesh("Quad", MeshData::unit_plane(), Some(mat_idx));
    builder.add_node(ImportedNode::new("QuadNode", Transform::IDENTITY).with_mesh(mesh_idx));

    let glb_bytes = builder.build();
    let opts = GltfLoadOptions::new().with_image_decoder(mock_png_decoder);
    let decoded = parse_glb_with_options(&glb_bytes, opts).expect("custom image decoder");
    let tex = decoded.textures[0].texture.as_ref().expect("decoded png");
    assert_eq!(tex.rgba(), &[12, 34, 56, 255]);
    assert_eq!(tex.wrap(), TextureWrap::ClampToEdge);
    assert_eq!(tex.filter(), TextureFilter::Nearest);

    // Filesystem round-trip for OBJ+MTL, GLB, and glTF.
    let dir = std::env::temp_dir().join(format!("relic_assets_test_{}", std::process::id()));
    fs::create_dir_all(&dir).expect("create temp test dir");
    let obj_path = dir.join("mesh.obj");
    let mtl_path = dir.join("mesh.mtl");
    let glb_path = dir.join("scene.glb");
    let gltf_path = dir.join("scene.gltf");

    fs::write(&mtl_path, "newmtl MatA\nKd 1.0 0.0 0.0\nPm 0.8\nPr 0.2\n").expect("write mtl");
    fs::write(
        &obj_path,
        "mtllib mesh.mtl\nusemtl MatA\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
    )
    .expect("write obj");
    fs::write(&glb_path, &glb_bytes).expect("write glb");
    fs::write(&gltf_path, builder.build_gltf_embedded()).expect("write gltf");

    let loaded_obj = load_obj_from_path(&obj_path).expect("load_obj_from_path");
    assert_eq!(loaded_obj.submeshes.len(), 1);
    assert!(loaded_obj.materials.contains_key("MatA"));

    let loaded_glb = load_glb_from_path_with_options(&glb_path, opts).expect("load_glb_from_path");
    assert_eq!(loaded_glb.meshes.len(), 1);

    let loaded_gltf =
        load_gltf_from_path_with_options(&gltf_path, opts).expect("load_gltf_from_path");
    assert_eq!(loaded_gltf.meshes.len(), 1);

    #[expect(
        clippy::let_underscore_must_use,
        reason = "best-effort cleanup of temp test directory"
    )]
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn malformed_inputs_return_structured_asset_errors_without_panicking() {
    assert_eq!(
        parse_glb(b"NOPE123456789012"),
        Err(AssetError::InvalidMagic)
    );

    let mut v1_glb = Vec::new();
    v1_glb.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    v1_glb.extend_from_slice(&1u32.to_le_bytes());
    v1_glb.extend_from_slice(&20u32.to_le_bytes());
    assert_eq!(parse_glb(&v1_glb), Err(AssetError::UnsupportedVersion(1)));

    assert!(matches!(
        parse_gltf("{ bad json }"),
        Err(AssetError::MalformedJson(_))
    ));
    assert!(matches!(
        parse_obj("f 99 100 101\n"),
        Err(AssetError::MalformedObj(_))
    ));
    assert!(matches!(
        parse_gltf(
            r#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":4,"uri":"data:application/octet-stream;base64,%%%"}]}"#
        ),
        Err(AssetError::Base64(_))
    ));
}

#[test]
fn instantiate_animated_into_roundtrips_rigged_morphed_animated_glb_and_deforms_pick() {
    use std::f32::consts::FRAC_PI_2;

    use crate::camera::Ray;
    use crate::geometry::box_mesh;

    // Build a vertical bar centered at (0, 1.0, 0) of size (0.4, 2.0, 0.4) -> y in [0.0, 2.0].
    let mut bar = box_mesh(Vec3::new(0.4, 2.0, 0.4));
    for v in &mut bar.vertices {
        v.pos[1] += 1.0;
    }
    let vert_count = bar.vertices.len();
    // Bottom vertices (y < 1.0) bound to joint 0 (base at origin); top vertices (y >= 1.0)
    // bound to joint 1 (elbow at (0, 1.0, 0)).
    let mut skin_joints = Vec::with_capacity(vert_count);
    let mut skin_weights = Vec::with_capacity(vert_count);
    let mut tip_expand_deltas = Vec::with_capacity(vert_count);
    for v in &bar.vertices {
        if v.pos[1] >= 1.0 {
            skin_joints.push([1, 0, 0, 0]);
            skin_weights.push([1.0, 0.0, 0.0, 0.0]);
            // Morph target stretches the upper tip further along +Y by +0.6 in bind space!
            tip_expand_deltas.push([0.0, 0.6, 0.0]);
        } else {
            skin_joints.push([0, 0, 0, 0]);
            skin_weights.push([1.0, 0.0, 0.0, 0.0]);
            tip_expand_deltas.push([0.0, 0.0, 0.0]);
        }
    }

    // Also build an unskinned morphed cube at (-3.0, 0.0, 0.0) to verify unskinned morph animation!
    let orb_base = box_mesh(Vec3::splat(0.6));
    let orb_deltas: Vec<[f32; 3]> = orb_base
        .vertices
        .iter()
        .map(|v| {
            if v.pos[1] > 0.0 {
                [0.0, 1.0, 0.0]
            } else {
                [0.0; 3]
            }
        })
        .collect();

    let mut builder = GlbBuilder::new();
    let mat_idx = builder.add_standard_material("arm_gold", &StandardMaterial::gold());
    let skinned_mesh_idx = builder.add_skinned_mesh(
        "rigged_arm_mesh",
        bar,
        Some(mat_idx),
        skin_joints,
        skin_weights,
        vec![ImportedMorphTarget::new("tip_extend", tip_expand_deltas)],
        vec![0.0],
    );
    let unskinned_morph_mesh_idx = builder.add_skinned_mesh(
        "breathing_cube",
        orb_base,
        Some(mat_idx),
        Vec::new(),
        Vec::new(),
        vec![ImportedMorphTarget::new("grow_y", orb_deltas)],
        vec![0.0],
    );

    // Intentionally add the skinned mesh node BEFORE the joint nodes to prove two-stage
    // order-independent joint resolution!
    let skinned_node_idx = builder.add_node(
        ImportedNode::new("arm_skin_node", Transform::IDENTITY)
            .with_mesh(skinned_mesh_idx)
            .with_skin(0),
    );
    let elbow_node_idx = builder.add_node(ImportedNode::new(
        "elbow",
        Transform::from_xyz(0.0, 1.0, 0.0),
    ));
    let base_joint_idx = builder.add_node(
        ImportedNode::new("base", Transform::IDENTITY).with_children(vec![elbow_node_idx]),
    );
    let unskinned_node_idx = builder.add_node(
        ImportedNode::new("orb_node", Transform::from_xyz(-3.0, 0.0, 0.0))
            .with_mesh(unskinned_morph_mesh_idx),
    );
    builder.set_root_nodes(vec![skinned_node_idx, base_joint_idx, unskinned_node_idx]);

    // Bind pose: base at (0,0,0) -> IBM = I; elbow at (0,1,0) -> IBM = translate(0, -1, 0).
    builder.add_skin(ImportedSkin::new(
        "arm_rig",
        vec![base_joint_idx, elbow_node_idx],
        vec![
            Mat4::IDENTITY,
            Mat4::from_translation(Vec3::new(0.0, -1.0, 0.0)),
        ],
    ));

    // At t = 0.5 (halfway through 0.0 -> 1.0):
    // - Linear rotation bends elbow by -90 deg around Z (full -180 deg at t=1.0, so -90 deg at t=0.5)!
    //   Wait: let's target -90 deg at t=0.5 directly by animating 0 deg at t=0.0 -> -90 deg at t=0.5 -> -90 deg at t=1.0!
    // - CubicSpline morph weight on skinned arm reaches 1.0 at t=0.5 (extending bind tip y from 2.0 to 2.6,
    //   which after -90 deg Z bend around elbow (0,1,0) puts tip X at 1.0..1.6 around y=1.0!).
    // - Step scale on unskinned node + Linear morph weight on unskinned node.
    let q0 = Quat::IDENTITY;
    let q_bend = Quat::from_rotation_z(-FRAC_PI_2);
    builder.add_animation(ImportedAnimation::new(
        "bend_and_extend",
        vec![
            ImportedAnimationChannel::new(
                elbow_node_idx,
                ImportedChannelProperty::Rotation,
                ImportedInterpolation::Linear,
                vec![0.0, 0.5, 1.0],
                vec![
                    q0.x, q0.y, q0.z, q0.w, q_bend.x, q_bend.y, q_bend.z, q_bend.w, q_bend.x,
                    q_bend.y, q_bend.z, q_bend.w,
                ],
            ),
            ImportedAnimationChannel::new(
                skinned_node_idx,
                ImportedChannelProperty::MorphWeights,
                ImportedInterpolation::CubicSpline,
                vec![0.0, 0.5],
                // [in_0, val_0, out_0, in_1, val_1, out_1]
                vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            ),
            ImportedAnimationChannel::new(
                unskinned_node_idx,
                ImportedChannelProperty::Scale,
                ImportedInterpolation::Step,
                vec![0.0, 0.4],
                vec![1.0, 1.0, 1.0, 1.0, 1.5, 1.0],
            ),
            ImportedAnimationChannel::new(
                unskinned_node_idx,
                ImportedChannelProperty::MorphWeights,
                ImportedInterpolation::Linear,
                vec![0.0, 0.5],
                vec![0.0, 1.0],
            ),
        ],
    ));

    let glb_bytes = builder.build();
    let parsed = parse_glb(&glb_bytes).expect("parse rigged + morphed + animated GLB");

    let mut scene = Scene::new();
    let mut mixer = AnimationMixer::new();
    let inst = parsed.instantiate_animated_into(&mut scene, &mut mixer);

    assert_eq!(inst.clips.len(), 1);
    assert_eq!(inst.skinned_nodes.len(), 1);
    let skinned_id = inst.skinned_nodes[0];
    let orb_id = inst.scene.node_map[unskinned_node_idx].expect("orb node");

    // Before playback (bind pose): arm stands straight up along Y (x in [-0.2, 0.2], y in [0, 2.0]).
    // A ray aimed at the bent+extended tip (1.45, 1.0, 5.0) along -Z misses completely!
    let bent_tip_ray = Ray::new(Vec3::new(1.45, 1.0, 5.0), Vec3::NEG_Z);
    assert!(scene.pick(&bent_tip_ray).is_none());
    let upright_tip_ray = Ray::new(Vec3::new(0.0, 1.8, 5.0), Vec3::NEG_Z);
    assert_eq!(
        scene.pick(&upright_tip_ray).map(|h| h.tag),
        Some(skinned_id)
    );

    // Play the imported clip and advance 0.5s:
    // - Elbow bends -90 deg around Z AND morph target extends tip +0.6 (so bent horizontal segment
    //   now spans x in [0.0, 1.6], y in [0.8, 1.2])! Without morph extension it would stop at x=1.0,
    //   so hitting x=1.45 proves BOTH skeletal skinning AND morph deformation round-tripped!
    mixer.play(inst.clips[0]);
    mixer.update(0.5, &mut scene);

    assert!(scene.pick(&upright_tip_ray).is_none());
    let bent_hit = scene
        .pick(&bent_tip_ray)
        .expect("deformed skinned + morphed arm hit at x=1.45");
    assert_eq!(bent_hit.tag, skinned_id);
    assert!((bent_hit.point.z - 0.2).abs() < 1e-3);

    // Unskinned morphed + Step-scaled orb at x=-3.0 grew top face from y=0.3 -> (0.3 + 1.0)*1.5 = 1.95!
    let stretched_orb_ray = Ray::new(Vec3::new(-3.0, 1.7, 5.0), Vec3::NEG_Z);
    assert_eq!(scene.pick(&stretched_orb_ray).map(|h| h.tag), Some(orb_id));
}

#[test]
fn gltf_mask_alpha_cutoff_occlusion_texture_and_physical_khr_extensions_parse_and_bind() {
    // Two 1x1 raw RGBA8 data-URI textures: index 0 = sRGB baseColor, index 1 = linear AO map.
    let tex_a = encode_raw_rgba8_image(&Texture2D::solid_rgba8([200, 220, 255, 255], true));
    let tex_ao = encode_raw_rgba8_image(&Texture2D::solid_rgba8([128, 128, 128, 255], false));
    let uri_a = format!("data:image/x-rgba8;base64,{}", encode_base64(&tex_a));
    let uri_ao = format!("data:image/x-rgba8;base64,{}", encode_base64(&tex_ao));

    let json = format!(
        r#"{{
            "asset": {{ "version": "2.0" }},
            "images": [
                {{ "uri": "{uri_a}", "mimeType": "image/x-rgba8" }},
                {{ "uri": "{uri_ao}", "mimeType": "image/x-rgba8" }}
            ],
            "textures": [
                {{ "source": 0 }},
                {{ "source": 1 }}
            ],
            "materials": [
                {{
                    "name": "FoliageCutoutClearcoat",
                    "pbrMetallicRoughness": {{
                        "baseColorFactor": [0.4, 0.85, 0.35, 1.0],
                        "baseColorTexture": {{ "index": 0 }},
                        "metallicFactor": 0.0,
                        "roughnessFactor": 0.32
                    }},
                    "occlusionTexture": {{ "index": 1, "strength": 0.65 }},
                    "alphaMode": "MASK",
                    "alphaCutoff": 0.4,
                    "doubleSided": true,
                    "extensions": {{
                        "KHR_materials_clearcoat": {{
                            "clearcoatFactor": 0.9,
                            "clearcoatRoughnessFactor": 0.07
                        }}
                    }}
                }},
                {{
                    "name": "CrystalSheenGlass",
                    "pbrMetallicRoughness": {{
                        "baseColorFactor": [0.9, 0.95, 1.0, 1.0],
                        "metallicFactor": 0.0,
                        "roughnessFactor": 0.06
                    }},
                    "alphaMode": "MASK",
                    "extensions": {{
                        "KHR_materials_transmission": {{ "transmissionFactor": 0.95 }},
                        "KHR_materials_ior": {{ "ior": 1.62 }},
                        "KHR_materials_volume": {{ "thicknessFactor": 0.85 }},
                        "KHR_materials_sheen": {{
                            "sheenColorFactor": [0.75, 0.35, 0.55],
                            "sheenRoughnessFactor": 0.38
                        }}
                    }}
                }}
            ]
        }}"#
    );

    let asset = parse_gltf(&json).expect("parse glTF physical + MASK materials");
    assert_eq!(asset.materials.len(), 2);

    // Texture 0 (`baseColorTexture`) stays sRGB; Texture 1 (`occlusionTexture`) is linear!
    assert!(asset.textures[0].texture.as_ref().expect("tex0").srgb());
    assert!(!asset.textures[1].texture.as_ref().expect("tex1").srgb());

    let tex_ids = [Some(TextureId::from_raw(10)), Some(TextureId::from_raw(11))];

    let m0 = asset.materials[0].to_standard_material(&tex_ids);
    assert_eq!(m0.blend_mode, BlendMode::Opaque);
    assert!(m0.depth_write);
    assert!(m0.double_sided);
    assert!(!m0.is_transparent());
    assert!(m0.is_alpha_masked());
    assert!((m0.alpha_cutoff - 0.4).abs() < 1e-6);
    assert_eq!(m0.albedo_map, Some(TextureId::from_raw(10)));
    assert_eq!(m0.ao_map, Some(TextureId::from_raw(11)));
    assert!((m0.ao_intensity - 0.65).abs() < 1e-6);
    assert!((m0.clearcoat - 0.9).abs() < 1e-6);
    assert!((m0.clearcoat_roughness - 0.07).abs() < 1e-6);

    let m1 = asset.materials[1].to_standard_material(&tex_ids);
    // Omitted `alphaCutoff` defaults to 0.5 per glTF 2.0 specification!
    assert!((m1.alpha_cutoff - 0.5).abs() < 1e-6);
    assert!(m1.is_transmissive());
    assert!((m1.transmission - 0.95).abs() < 1e-6);
    assert!((m1.ior - 1.62).abs() < 1e-6);
    assert!((m1.thickness - 0.85).abs() < 1e-6);
    assert!((m1.sheen - 1.0).abs() < 1e-6);
    assert!((m1.sheen_color[0] - 0.75).abs() < 1e-6);
    assert!((m1.sheen_color[1] - 0.35).abs() < 1e-6);
    assert!((m1.sheen_color[2] - 0.55).abs() < 1e-6);
    assert!((m1.sheen_roughness - 0.38).abs() < 1e-6);
}
