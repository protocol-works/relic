use std::collections::BTreeMap;
use std::f32::consts::FRAC_PI_2;

use glam::{Quat, Vec3};

use super::*;
use crate::animation::{AnimationMixer, ClipId};
use crate::assets::{GltfAsset, ImportedAlphaMode, parse_glb, parse_gltf};
use crate::geometry::{BoxGeometry, PlaneGeometry, SphereGeometry, Vertex, plane_mesh};
use crate::lod::Lod;
use crate::material::{BlendMode, ShaderMaterial};
use crate::scene::Transform;
use crate::skin::SkinnedMesh;
use crate::texture::{Texture2D, TextureFilter, TextureWrap};
use crate::world::{Mesh, MeshEntry};

mod strict;

fn round_trip(scene: &Scene) -> GltfAsset {
    parse_glb(&write_glb(scene)).expect("exported .glb parses")
}

fn reimport(scene: &Scene) -> Scene {
    let mut out = Scene::new();
    round_trip(scene).instantiate_into(&mut out);
    out
}

/// `name -> (parent name, local transform)` for every node of `scene`.
fn hierarchy(scene: &Scene) -> BTreeMap<String, (Option<String>, Transform)> {
    let graph = scene.graph();
    graph
        .iter()
        .map(|(_, node)| {
            let parent = node
                .parent
                .and_then(|p| graph.node(p))
                .map(|p| p.name.clone());
            (node.name.clone(), (parent, node.transform))
        })
        .collect()
}

fn mesh_named<'s>(scene: &'s Scene, name: &str) -> &'s MeshEntry {
    scene
        .meshes()
        .iter()
        .find(|m| scene.graph().node(m.node).is_some_and(|n| n.name == name))
        .unwrap_or_else(|| panic!("mesh '{name}' exists"))
}

/// Positions, UVs, and topology must match bit-for-bit; normals within the last bit, because the
/// loader re-normalizes them.
fn assert_same_mesh(before: &MeshData, after: &MeshData, label: &str) {
    assert_eq!(after.indices, before.indices, "{label}: indices");
    assert_eq!(after.vertices.len(), before.vertices.len(), "{label}");
    for (i, (a, b)) in before.vertices.iter().zip(&after.vertices).enumerate() {
        assert_eq!(a.pos, b.pos, "{label}: position {i}");
        assert_eq!(a.uv, b.uv, "{label}: uv {i}");
        assert!(
            Vec3::from(a.normal).abs_diff_eq(Vec3::from(b.normal), 1e-6),
            "{label}: normal {i}"
        );
    }
}

fn node_names(asset: &GltfAsset) -> Vec<&str> {
    asset.nodes.iter().map(|n| n.name.as_str()).collect()
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-5 * a.abs().max(b.abs()).max(1.0)
}

/// Asserts two materials shade identically, ignoring Relic-only knobs glTF cannot carry and
/// parameters that are inert in context (coat roughness without a coat, normal scale without a
/// normal map, ...).
fn assert_same_look(original: &StandardMaterial, restored: &StandardMaterial, label: &str) {
    assert_eq!(original.color, restored.color, "{label}: color");
    assert_eq!(original.metallic, restored.metallic, "{label}: metallic");
    assert_eq!(original.roughness, restored.roughness, "{label}: roughness");
    assert!(
        close(original.emissive, restored.emissive),
        "{label}: emissive {} vs {}",
        original.emissive,
        restored.emissive
    );
    assert_eq!(original.opacity, restored.opacity, "{label}: opacity");
    assert_eq!(
        original.blend_mode != BlendMode::Opaque,
        restored.blend_mode == BlendMode::Alpha,
        "{label}: blending"
    );
    assert_eq!(
        original.alpha_cutoff, restored.alpha_cutoff,
        "{label}: cutoff"
    );
    assert_eq!(
        original.double_sided, restored.double_sided,
        "{label}: sides"
    );
    if original.normal_map.is_some() {
        assert_eq!(
            original.normal_scale, restored.normal_scale,
            "{label}: normal scale"
        );
    }
    if original.ao_map.is_some() {
        assert_eq!(original.ao_intensity, restored.ao_intensity, "{label}: ao");
    }
    assert_eq!(original.ior, restored.ior, "{label}: ior");
    assert_eq!(original.clearcoat, restored.clearcoat, "{label}: clearcoat");
    if original.clearcoat > 0.0 {
        assert_eq!(original.clearcoat_roughness, restored.clearcoat_roughness);
    }
    assert_eq!(
        original.transmission, restored.transmission,
        "{label}: transmission"
    );
    if original.transmission > 0.0 {
        assert_eq!(original.thickness, restored.thickness, "{label}: thickness");
    }
    // glTF stores sheen as one pre-multiplied color, so only the product survives.
    for channel in 0..3 {
        assert!(
            close(
                original.sheen * original.sheen_color[channel],
                restored.sheen * restored.sheen_color[channel],
            ),
            "{label}: sheen channel {channel}"
        );
    }
    if original.sheen > 0.0 {
        assert_eq!(original.sheen_roughness, restored.sheen_roughness);
    }
    for (a, b) in [
        (original.albedo_map, restored.albedo_map),
        (original.normal_map, restored.normal_map),
        (original.roughness_map, restored.roughness_map),
        (original.emissive_map, restored.emissive_map),
        (original.ao_map, restored.ao_map),
    ] {
        assert_eq!(a.is_some(), b.is_some(), "{label}: texture slots");
    }
}

#[test]
fn round_trip_preserves_hierarchy_transforms_and_geometry() {
    let mut scene = Scene::new();
    let rig = scene.add_group(
        "rig",
        Transform::from_xyz(1.0, 2.0, -3.0)
            .with_rotation(Quat::from_rotation_y(0.7))
            .with_uniform_scale(1.5),
    );
    let arm = scene.add_group_to(
        rig,
        "arm",
        Transform::from_xyz(0.0, 1.25, 0.0).with_rotation(Quat::from_rotation_z(-0.4)),
    );
    scene.add_mesh_to(
        arm,
        Mesh::new(BoxGeometry::new(0.4, 1.2, 0.4), StandardMaterial::gold())
            .with_name("forearm")
            .with_xyz(0.0, 0.6, 0.0),
    );
    scene.add_mesh_to(
        rig,
        Mesh::new(SphereGeometry::new(0.5, 12), StandardMaterial::chrome())
            .with_name("joint")
            .with_scale(Vec3::new(1.0, 0.5, 2.0)),
    );
    scene.add_mesh(
        Mesh::new(PlaneGeometry::new(8.0, 8.0), StandardMaterial::obsidian()).with_name("floor"),
    );
    scene.add_group("empty", Transform::IDENTITY);

    let restored = reimport(&scene);
    let (before, after) = (hierarchy(&scene), hierarchy(&restored));
    assert_eq!(
        after.keys().collect::<Vec<_>>(),
        before.keys().collect::<Vec<_>>()
    );
    for (name, (parent, transform)) in &before {
        let (restored_parent, restored_transform) = &after[name];
        assert_eq!(restored_parent, parent, "{name}: parent");
        assert_eq!(restored_transform.position, transform.position, "{name}");
        assert_eq!(restored_transform.scale, transform.scale, "{name}");
        // The loader re-normalizes quaternions, which may move the last bit.
        assert!(
            restored_transform
                .rotation
                .abs_diff_eq(transform.rotation, 1e-6),
            "{name}: rotation"
        );
    }
    assert_eq!(restored.meshes().len(), 3);
    for name in ["forearm", "joint", "floor"] {
        let before = mesh_named(&scene, name).geometry.to_mesh_data();
        let after = mesh_named(&restored, name).geometry.to_mesh_data();
        assert_same_mesh(&before, &after, name);
    }
    // World placement survives too, since parents and local transforms are intact.
    let world = |s: &Scene, name: &str| s.world_matrix(mesh_named(s, name).node);
    assert!(world(&restored, "forearm").abs_diff_eq(world(&scene, "forearm"), 1e-5));
}

#[test]
fn round_trip_preserves_pbr_materials_and_khr_extensions() {
    let materials = [
        ("gold", StandardMaterial::gold()),
        (
            "paint",
            StandardMaterial::clearcoat_paint(0xcc2222, 0.45, 0.06),
        ),
        (
            "glass",
            StandardMaterial::refractive_glass(0xddeeff, 1.62, 0.07).with_thickness(0.8),
        ),
        ("velvet", StandardMaterial::velvet(0x401020, 0xff88aa, 0.8)),
        ("lamp", StandardMaterial::emissive([0.9, 0.45, 0.2], 6.0)),
        (
            "dim_glow",
            StandardMaterial::new([0.2, 0.5, 0.3], 0.0, 0.6).with_emissive(0.5),
        ),
        ("ghost", StandardMaterial::glass(0x88ccff, 0.35)),
        (
            "leaf",
            StandardMaterial::dielectric([0.1, 0.6, 0.2], 0.7)
                .with_alpha_cutoff(0.5)
                .with_double_sided(true),
        ),
        ("tuned", StandardMaterial::new([0.3, 0.3, 0.9], 0.25, 0.04)),
    ];
    let mut scene = Scene::new();
    for (name, material) in &materials {
        scene.add_mesh(Mesh::new(BoxGeometry::new(1.0, 1.0, 1.0), *material).with_name(*name));
    }

    let restored = reimport(&scene);
    for (name, material) in &materials {
        assert_same_look(material, &mesh_named(&restored, name).material, name);
    }

    // Every extension that carries data is declared in `extensionsUsed`.
    let json = GltfExporter::new().write_gltf(&scene);
    let declared = json
        .split("\"extensionsUsed\":[")
        .nth(1)
        .and_then(|rest| rest.split(']').next())
        .expect("extensionsUsed present");
    for extension in [
        "KHR_materials_clearcoat",
        "KHR_materials_transmission",
        "KHR_materials_volume",
        "KHR_materials_ior",
        "KHR_materials_sheen",
        "KHR_materials_emissive_strength",
    ] {
        assert!(declared.contains(extension), "{extension} declared");
    }

    // Emitters brighter than 1.0 keep a spec-conformant factor and carry the rest as strength.
    let lamp = round_trip(&scene)
        .materials
        .into_iter()
        .find(|m| close(m.emissive_factor[0], 5.4))
        .expect("lamp emission is restored to color × emissive");
    assert!(close(lamp.emissive_factor[1], 2.7) && close(lamp.emissive_factor[2], 1.2));
    assert!(json.contains("\"KHR_materials_emissive_strength\":{\"emissiveStrength\":5."));
    assert!(json.contains("\"emissiveFactor\":[1,0.5,"));
}

#[test]
fn additive_materials_export_as_blended_and_shader_meshes_use_their_fallback() {
    let mut scene = Scene::new();
    let glow = StandardMaterial::emissive([1.0, 0.5, 0.1], 2.0).additive();
    scene.add_mesh(Mesh::new(BoxGeometry::new(1.0, 1.0, 1.0), glow).with_name("glow"));
    scene.add_mesh(
        Mesh::from_shader(
            SphereGeometry::new(1.0, 8),
            ShaderMaterial::from_fragment("// custom"),
        )
        .with_name("custom")
        .with_xyz(3.0, 0.0, 0.0),
    );

    let asset = round_trip(&scene);
    assert_eq!(asset.materials[0].alpha_mode, ImportedAlphaMode::Blend);
    let restored = reimport(&scene);
    assert_eq!(
        mesh_named(&restored, "custom").material.color,
        mesh_named(&scene, "custom").material.color
    );
    assert!(mesh_named(&restored, "custom").shader.is_none());
}

#[test]
fn textures_are_embedded_as_png_and_survive_pixel_exact() {
    let mut scene = Scene::new();
    let sources = [
        Texture2D::checkerboard(32, 4, 0xffcc33, 0x202428)
            .with_wrap(TextureWrap::ClampToEdge)
            .with_filter(TextureFilter::Nearest),
        Texture2D::normal_wave(24, 3.0, 0.5).with_wrap(TextureWrap::MirrorRepeat),
        Texture2D::roughness_checker(16, 2, 0.2, 0.9),
        Texture2D::radial_glow(20, 0x66ccff, 2.0),
    ];
    let [albedo_id, normal_id, roughness_id, glow_id] =
        sources.clone().map(|t| scene.add_texture(t));
    scene.add_texture(Texture2D::solid_rgba8([1, 2, 3, 255], true)); // never referenced

    let textured = StandardMaterial::dielectric([1.0, 1.0, 1.0], 0.8)
        .with_albedo_map(albedo_id)
        .with_normal_map(normal_id)
        .with_normal_scale(0.6)
        .with_roughness_map(roughness_id)
        .with_ao_map(roughness_id)
        .with_ao_intensity(0.4)
        .with_emissive_map(glow_id)
        .with_emissive(1.0);
    scene.add_mesh(Mesh::new(PlaneGeometry::new(2.0, 2.0), textured).with_name("card"));
    // A second material reusing the albedo map must not embed the image twice.
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(1.0, 1.0, 1.0),
            StandardMaterial::gold().with_albedo_map(albedo_id),
        )
        .with_name("crate"),
    );

    let asset = round_trip(&scene);
    assert_eq!(asset.textures.len(), 4, "only referenced textures export");
    let card = &asset.materials[0];
    assert_eq!(card.occlusion_texture, card.metallic_roughness_texture);
    let slots = [
        card.base_color_texture,
        card.normal_texture,
        card.metallic_roughness_texture,
        card.emissive_texture,
    ];
    for (slot, source) in slots.into_iter().zip(&sources) {
        let texture = &asset.textures[slot.expect("slot bound")];
        let image = &asset.images[texture.image.expect("image")];
        assert_eq!(image.mime_type.as_deref(), Some("image/png"));
        assert_eq!(&image.bytes[1..4], b"PNG");
        // Pixels, sampler state, and the color-vs-data distinction all come back as they went in.
        let restored = texture.texture.as_ref().expect("PNG decoded by the loader");
        assert_eq!(restored.rgba(), source.rgba());
        assert_eq!(restored.wrap(), source.wrap());
        assert_eq!(restored.filter(), source.filter());
        assert_eq!(restored.srgb(), source.srgb());
    }

    let mut restored = Scene::new();
    asset.instantiate_into(&mut restored);
    let card = mesh_named(&restored, "card").material;
    assert_same_look(&textured, &card, "card");
    assert_eq!(card.roughness_map, card.ao_map, "shared map stays shared");
    assert_eq!(
        card.albedo_map,
        mesh_named(&restored, "crate").material.albedo_map
    );

    let raw = GltfExporter::new()
        .with_image_format(GltfImageFormat::RawRgba8)
        .write_glb(&scene);
    let raw = parse_glb(&raw).expect("raw-texture .glb parses");
    assert_eq!(raw.images[0].mime_type.as_deref(), Some("image/x-rgba8"));
    assert_eq!(
        raw.images[0].texture.as_ref().map(Texture2D::rgba),
        Some(sources[0].rgba())
    );
}

#[test]
fn identical_geometry_and_materials_are_written_once() {
    let mut scene = Scene::new();
    let shared = Geometry::custom(plane_mesh(1.0, 1.0));
    for i in 0..4 {
        scene.add_mesh(
            Mesh::new(shared.clone(), StandardMaterial::gold())
                .with_name(format!("tile_{i}"))
                .with_xyz(i as f32, 0.0, 0.0),
        );
    }
    for (name, material) in [
        ("orb_a", StandardMaterial::gold()),
        ("orb_b", StandardMaterial::gold()),
        ("orb_c", StandardMaterial::chrome()),
    ] {
        scene.add_mesh(Mesh::new(SphereGeometry::new(1.0, 8), material).with_name(name));
    }

    let asset = round_trip(&scene);
    assert_eq!(asset.nodes.len(), 7);
    assert_eq!(asset.materials.len(), 2);
    assert_eq!(asset.meshes.len(), 3, "plane, gold sphere, chrome sphere");
    let mesh_of = |name: &str| {
        asset
            .nodes
            .iter()
            .find(|n| n.name == name)
            .and_then(|n| n.mesh)
    };
    assert_eq!(mesh_of("tile_0"), mesh_of("tile_3"));
    assert_eq!(mesh_of("orb_a"), mesh_of("orb_b"));
    assert_ne!(mesh_of("orb_a"), mesh_of("orb_c"));
}

#[test]
fn lightmap_uvs_survive_export_and_reimport_into_a_scene() {
    let lightmap_uvs = vec![[0.5, 0.25], [0.75, 0.25], [0.75, 0.5], [0.5, 0.5]];
    let baked = plane_mesh(1.0, 1.0).with_lightmap_uvs(lightmap_uvs.clone());
    let mut scene = Scene::new();
    // A UV transform is baked into the first UV set; the lightmap unwrap must not move.
    let tiled = StandardMaterial::ceramic().with_uv_scale(4.0, 2.0);
    scene.add_mesh(Mesh::new(Geometry::custom(baked), tiled).with_name("baked"));
    scene.add_mesh(Mesh::new(PlaneGeometry::new(1.0, 1.0), tiled).with_name("plain"));

    let restored = reimport(&scene);
    let baked = mesh_named(&restored, "baked").geometry.to_mesh_data();
    assert_eq!(baked.lightmap_uvs, lightmap_uvs);
    let plain = mesh_named(&restored, "plain").geometry.to_mesh_data();
    assert!(!plain.has_lightmap_uvs());
}

/// The lightmap UVs of the mesh on the node called `name`.
fn lightmap_uvs_of<'a>(asset: &'a GltfAsset, name: &str) -> &'a [[f32; 2]] {
    let node = asset.nodes.iter().find(|n| n.name == name);
    let mesh = node.and_then(|n| n.mesh).expect("node with a mesh");
    &asset.meshes[mesh].primitives[0].mesh.lightmap_uvs
}

#[test]
fn meshes_that_differ_only_in_lightmap_uvs_are_not_written_as_one() {
    let unwrap = |u: f32| plane_mesh(1.0, 1.0).with_lightmap_uvs(vec![[u, 0.5]; 4]);
    let mut scene = Scene::new();
    for (name, mesh) in [
        ("left", unwrap(0.25)),
        ("left_again", unwrap(0.25)),
        ("right", unwrap(0.75)),
        ("unbaked", plane_mesh(1.0, 1.0)),
    ] {
        scene.add_mesh(Mesh::new(Geometry::custom(mesh), StandardMaterial::gold()).with_name(name));
    }

    // Sharing one mesh between "left" and "right" would put both in the same part of the atlas.
    let asset = round_trip(&scene);
    assert_eq!(asset.meshes.len(), 3, "left, right, unbaked");
    assert_eq!(lightmap_uvs_of(&asset, "left"), [[0.25, 0.5]; 4]);
    assert_eq!(lightmap_uvs_of(&asset, "left_again"), [[0.25, 0.5]; 4]);
    assert_eq!(lightmap_uvs_of(&asset, "right"), [[0.75, 0.5]; 4]);
    assert!(lightmap_uvs_of(&asset, "unbaked").is_empty());
}

#[test]
fn skinned_morphed_and_lod_meshes_keep_their_lightmap_uvs() {
    let unwrap = |u: f32| plane_mesh(1.0, 1.0).with_lightmap_uvs(vec![[u, 0.5]; 4]);
    let mut scene = Scene::new();

    let bone = scene.add_group("bone", Transform::IDENTITY);
    let world = scene.graph().world_matrices();
    let skeleton = Skeleton::from_bind_world_matrices(vec![bone], &world);
    scene.add_skinned_mesh(
        SkinnedMesh::new(
            unwrap(0.1),
            vec![[0u16; 4]; 4],
            vec![[1.0, 0.0, 0.0, 0.0]; 4],
            skeleton,
            StandardMaterial::copper(),
        )
        .with_name("skinned"),
    );
    scene.add_mesh(
        Mesh::new(Geometry::custom(unwrap(0.2)), StandardMaterial::gold())
            .with_name("morphed")
            .with_morph_targets(
                vec![MorphTarget::new("lift", vec![[0.0, 1.0, 0.0]; 4])],
                vec![0.5],
            ),
    );
    scene.add_lod(
        Lod::new(StandardMaterial::ceramic())
            .with_name("lod")
            .with_level(20.0, Geometry::custom(plane_mesh(1.0, 1.0)))
            .with_level(0.0, Geometry::custom(unwrap(0.3))),
    );

    let asset = round_trip(&scene);
    assert_eq!(lightmap_uvs_of(&asset, "skinned"), [[0.1, 0.5]; 4]);
    assert_eq!(lightmap_uvs_of(&asset, "morphed"), [[0.2, 0.5]; 4]);
    assert_eq!(lightmap_uvs_of(&asset, "lod"), [[0.3, 0.5]; 4]);
}

#[test]
fn uv_transforms_are_baked_into_texture_coordinates() {
    let mut scene = Scene::new();
    let map = scene.add_texture(Texture2D::checkerboard(8, 2, 0xffffff, 0x000000));
    let base = StandardMaterial::ceramic().with_albedo_map(map);
    let tiled = base.with_uv_scale(4.0, 2.0).with_uv_offset(0.25, -0.5);
    scene.add_mesh(Mesh::new(PlaneGeometry::new(1.0, 1.0), base).with_name("plain"));
    scene.add_mesh(Mesh::new(PlaneGeometry::new(1.0, 1.0), tiled).with_name("tiled"));

    let asset = round_trip(&scene);
    assert_eq!(asset.materials.len(), 1, "UV transform is not a material");
    assert_eq!(asset.meshes.len(), 2);
    let restored = reimport(&scene);
    let plain = mesh_named(&restored, "plain").geometry.to_mesh_data();
    let baked = mesh_named(&restored, "tiled").geometry.to_mesh_data();
    for (a, b) in plain.vertices.iter().zip(&baked.vertices) {
        assert_eq!(b.uv, [a.uv[0] * 4.0 + 0.25, a.uv[1] * 2.0 - 0.5]);
        assert_eq!(b.pos, a.pos);
    }
    let restored_tiled = mesh_named(&restored, "tiled").material;
    assert_eq!(restored_tiled.uv_scale, [1.0, 1.0]);
    assert_eq!(restored_tiled.uv_offset, [0.0, 0.0]);
}

fn branching_scene() -> (Scene, [NodeId; 4]) {
    let mut scene = Scene::new();
    let world = scene.add_group("world", Transform::from_xyz(10.0, 0.0, 0.0));
    let left = scene.add_group_to(world, "left", Transform::from_xyz(-2.0, 0.0, 0.0));
    let right = scene.add_group_to(world, "right", Transform::from_xyz(2.0, 0.0, 0.0));
    let leaf = scene.add_mesh_to(
        left,
        Mesh::new(BoxGeometry::new(1.0, 1.0, 1.0), StandardMaterial::gold()).with_name("leaf"),
    );
    scene.add_mesh_to(
        right,
        Mesh::new(SphereGeometry::new(1.0, 8), StandardMaterial::chrome()).with_name("orb"),
    );
    (scene, [world, left, right, leaf])
}

#[test]
fn subtree_export_keeps_only_the_selected_branches() {
    let (scene, [world, left, right, leaf]) = branching_scene();

    let asset = parse_glb(&GltfExporter::new().with_root(left).write_glb(&scene)).expect("glb");
    assert_eq!(node_names(&asset), ["left", "leaf"]);
    assert_eq!(asset.scenes[0].nodes, [0]);
    // The subtree root keeps its local transform; the dropped parent's offset is not baked in.
    assert_eq!(asset.nodes[0].transform.position, Vec3::new(-2.0, 0.0, 0.0));
    assert_eq!(asset.meshes.len(), 1);
    assert_eq!(asset.materials.len(), 1);

    // Several roots export side by side, in the order requested.
    let both = GltfExporter::new().with_roots([right, left]);
    let asset = parse_glb(&both.write_glb(&scene)).expect("glb");
    assert_eq!(node_names(&asset), ["right", "orb", "left", "leaf"]);
    assert_eq!(asset.scenes[0].nodes, [0, 2]);

    // Roots nested under another root, repeated roots, and stale handles collapse cleanly.
    let mut other = Scene::new();
    let stale = (0..9)
        .map(|_| other.add_group("x", Transform::IDENTITY))
        .last()
        .expect("node");
    let redundant = GltfExporter::new().with_roots([leaf, world, left, world, stale]);
    let asset = parse_glb(&redundant.write_glb(&scene)).expect("glb");
    assert_eq!(
        node_names(&asset),
        ["world", "left", "leaf", "right", "orb"]
    );
    assert_eq!(asset.scenes[0].nodes, [0]);
}

#[test]
fn hidden_nodes_are_skipped_unless_requested() {
    let (mut scene, [_, left, _, _]) = branching_scene();
    scene.set_visible(left, false);

    let asset = round_trip(&scene);
    assert_eq!(node_names(&asset), ["world", "right", "orb"]);
    assert_eq!(
        asset.meshes.len(),
        1,
        "geometry under a hidden node is omitted"
    );

    let everything = GltfExporter::new().with_only_visible(false);
    let asset = parse_glb(&everything.write_glb(&scene)).expect("glb");
    assert_eq!(asset.nodes.len(), 5);
    assert_eq!(asset.meshes.len(), 2);
}

/// A two-bone bending strip with one morph target, driven by a clip touching every track kind.
struct Rig {
    scene: Scene,
    mixer: AnimationMixer,
    clip: ClipId,
    skinned: NodeId,
    bones: [NodeId; 2],
    prop: NodeId,
}

fn build_rig() -> Rig {
    let mut scene = Scene::new();
    let armature = scene.add_group("armature", Transform::from_xyz(0.5, 0.0, 0.0));
    let lower = scene.add_group_to(armature, "lower", Transform::IDENTITY);
    let upper = scene.add_group_to(lower, "upper", Transform::from_xyz(0.0, 1.0, 0.0));

    let rows = 5;
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    let (mut joints, mut weights, mut bulge) = (Vec::new(), Vec::new(), Vec::new());
    for row in 0..rows {
        let t = row as f32 / (rows - 1) as f32;
        for x in [-0.25f32, 0.25] {
            vertices.push(Vertex {
                pos: [x, t * 2.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [x + 0.25, t],
            });
            joints.push([0u16, 1, 0, 0]);
            weights.push([1.0 - t, t, 0.0, 0.0]);
            bulge.push([x * 0.5, 0.0, 0.3 * (1.0 - (2.0 * t - 1.0).abs())]);
        }
        if row + 1 < rows {
            let i = (row * 2) as u16;
            indices.extend_from_slice(&[i, i + 1, i + 2, i + 1, i + 3, i + 2]);
        }
    }
    let world = scene.graph().world_matrices();
    let skeleton = Skeleton::from_bind_world_matrices(vec![lower, upper], &world);
    let mesh = MeshData::new(vertices, indices);
    let skinned = scene.add_skinned_mesh(
        SkinnedMesh::new(mesh, joints, weights, skeleton, StandardMaterial::copper())
            .with_name("strip")
            .with_morph_targets(vec![MorphTarget::new("bulge", bulge)], vec![0.25]),
    );
    let prop =
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.5, 0.5, 0.5), StandardMaterial::gold())
                .with_name("prop")
                .with_morph_targets(
                    vec![
                        MorphTarget::new("tall", vec![[0.0, 0.5, 0.0]; 24]),
                        MorphTarget::new("wide", vec![[0.5, 0.0, 0.0]; 24])
                            .with_normal_deltas(vec![[0.1, 0.0, 0.0]; 24]),
                    ],
                    vec![0.0, 1.0],
                ),
        );

    let clip = AnimationClip::new(
        "bend",
        vec![
            KeyframeTrack::rotation(
                upper,
                vec![0.0, 0.5, 1.0],
                vec![
                    Quat::IDENTITY,
                    Quat::from_rotation_z(FRAC_PI_2),
                    Quat::from_rotation_x(0.6),
                ],
            ),
            KeyframeTrack::translation_cubic(
                lower,
                vec![0.0, 1.0],
                vec![
                    [Vec3::ZERO, Vec3::ZERO, Vec3::new(0.0, 2.0, 0.0)],
                    [
                        Vec3::new(0.0, -2.0, 0.0),
                        Vec3::new(1.0, 0.5, 0.0),
                        Vec3::ZERO,
                    ],
                ],
            ),
            KeyframeTrack::scale(prop, vec![0.0, 0.4], vec![Vec3::ONE, Vec3::splat(2.0)])
                .with_interpolation(Interpolation::Step),
            KeyframeTrack::morph_weights(skinned, vec![0.0, 1.0], 1, vec![0.0, 1.0]),
            KeyframeTrack::morph_weights(prop, vec![0.0, 1.0], 2, vec![0.0, 1.0, 1.0, 0.0]),
            KeyframeTrack::opacity(prop, vec![0.0, 1.0], vec![1.0, 0.2]),
        ],
    );
    let mut mixer = AnimationMixer::new();
    let clip = mixer.add_clip(clip);
    Rig {
        scene,
        mixer,
        clip,
        skinned,
        bones: [lower, upper],
        prop,
    }
}

fn deformed(scene: &Scene, node: NodeId) -> Vec<Vertex> {
    let mut out = Vec::new();
    let world = scene.graph().world_matrices();
    scene
        .skinned_mesh(node)
        .expect("skinned mesh")
        .evaluate_deformed_world_vertices(&world, &mut out);
    out
}

#[test]
fn skinned_morphed_animated_scene_round_trips_and_poses_identically() {
    let mut rig = build_rig();
    let exporter = GltfExporter::new().with_clips(rig.mixer.clips());
    let asset = parse_glb(&exporter.write_glb(&rig.scene)).expect("glb");

    assert_eq!(asset.skins.len(), 1);
    assert_eq!(asset.skins[0].joints.len(), 2);
    assert_eq!(asset.animations.len(), 1);
    assert_eq!(asset.animations[0].name, "bend");
    // Five glTF-representable tracks survive; the material opacity track has no glTF channel.
    assert_eq!(asset.animations[0].channels.len(), 5);

    let mut restored = Scene::new();
    let mut restored_mixer = AnimationMixer::new();
    let instance = asset.instantiate_animated_into(&mut restored, &mut restored_mixer);
    let [restored_skinned] = instance.skinned_nodes[..] else {
        panic!("one skinned mesh expected");
    };
    let restored_prop = mesh_named(&restored, "prop").node;
    {
        let entry = restored.skinned_mesh(restored_skinned).expect("skinned");
        let source = rig.scene.skinned_mesh(rig.skinned).expect("skinned");
        assert_eq!(entry.base_mesh.vertices, source.base_mesh.vertices);
        assert_eq!(entry.base_mesh.indices, source.base_mesh.indices);
        assert_eq!(entry.joints, source.joints);
        assert_eq!(entry.weights, source.weights);
        assert_eq!(entry.morph_targets, source.morph_targets);
        assert_eq!(entry.morph_weights, source.morph_weights);
        assert_eq!(
            entry.skeleton.inverse_bind_matrices,
            source.skeleton.inverse_bind_matrices
        );
        let (prop_after, prop_before) = (
            mesh_named(&restored, "prop"),
            mesh_named(&rig.scene, "prop"),
        );
        assert_eq!(prop_after.morph_targets, prop_before.morph_targets);
        assert_eq!(prop_after.morph_weights, prop_before.morph_weights);
    }

    // The bind pose and several animated poses deform to the same world-space vertices.
    let rest = deformed(&rig.scene, rig.skinned);
    assert_eq!(deformed(&restored, restored_skinned), rest);
    rig.mixer.play(rig.clip);
    restored_mixer.play(instance.clips[0]);
    let restored_upper = instance.scene.node_map[asset.skins[0].joints[1]].expect("upper joint");
    for step in 0..4 {
        rig.mixer.update(0.23, &mut rig.scene);
        restored_mixer.update(0.23, &mut restored);
        let before = deformed(&rig.scene, rig.skinned);
        let after = deformed(&restored, restored_skinned);
        for (a, b) in before.iter().zip(&after) {
            assert!(
                Vec3::from(a.pos).abs_diff_eq(Vec3::from(b.pos), 1e-5),
                "step {step}: {:?} vs {:?}",
                a.pos,
                b.pos
            );
        }
        let rotation = |s: &Scene, id: NodeId| s.graph().node(id).map(|n| n.transform.rotation);
        let (a, b) = (
            rotation(&rig.scene, rig.bones[1]).expect("upper"),
            rotation(&restored, restored_upper).expect("upper"),
        );
        assert!(a.abs_diff_eq(b, 1e-6), "step {step}: joint rotation");
        assert_eq!(
            restored.morph_weights(restored_prop),
            rig.scene.morph_weights(rig.prop)
        );
        let scale = |s: &Scene, id: NodeId| s.graph().node(id).map(|n| n.transform.scale);
        assert_eq!(scale(&restored, restored_prop), scale(&rig.scene, rig.prop));
    }
    let moved = deformed(&rig.scene, rig.skinned);
    assert!(
        Vec3::from(moved[9].pos).distance(Vec3::from(rest[9].pos)) > 0.1,
        "the animation visibly moved the strip"
    );
}

#[test]
fn tracks_that_gltf_cannot_express_are_dropped_and_empty_clips_omitted() {
    let rig = build_rig();
    let [lower, _] = rig.bones;
    let opacity_only = AnimationClip::new(
        "fade",
        vec![KeyframeTrack::opacity(
            rig.prop,
            vec![0.0, 1.0],
            vec![1.0, 0.0],
        )],
    );
    let malformed = AnimationClip::new(
        "malformed",
        vec![
            // Three weights per key against a two-target mesh, and weights on a node without morphs.
            KeyframeTrack::morph_weights(rig.prop, vec![0.0], 3, vec![0.0, 0.0, 0.0]),
            KeyframeTrack::morph_weights(lower, vec![0.0], 1, vec![0.5]),
            // Two timestamps but a single value.
            KeyframeTrack::translation(lower, vec![0.0, 1.0], vec![Vec3::ONE]),
        ],
    );
    let partial = AnimationClip::new(
        "partial",
        vec![
            KeyframeTrack::translation(lower, vec![0.0, 1.0], vec![Vec3::ZERO, Vec3::Y]),
            KeyframeTrack::translation(rig.prop, vec![0.0, 1.0], vec![Vec3::ZERO, Vec3::X]),
        ],
    );
    let armature = rig
        .scene
        .graph()
        .node(lower)
        .and_then(|n| n.parent)
        .expect("armature");
    let exporter = GltfExporter::new()
        .with_root(armature)
        .with_clip(&opacity_only)
        .with_clip(&malformed)
        .with_clip(&partial);
    let asset = parse_glb(&exporter.write_glb(&rig.scene)).expect("glb");
    assert_eq!(asset.animations.len(), 1);
    assert_eq!(asset.animations[0].name, "partial");
    // `prop` lives outside the exported `armature` subtree, so its track has no target.
    let [channel] = &asset.animations[0].channels[..] else {
        panic!("one channel expected");
    };
    assert_eq!(asset.nodes[channel.target_node].name, "lower");
}

#[test]
fn joints_outside_the_selected_subtree_are_pulled_in_with_their_ancestors() {
    let rig = build_rig();
    let exporter = GltfExporter::new().with_root(rig.skinned);
    let asset = parse_glb(&exporter.write_glb(&rig.scene)).expect("glb");
    assert_eq!(node_names(&asset), ["strip", "armature", "lower", "upper"]);
    assert_eq!(asset.scenes[0].nodes, [0, 1]);
    assert_eq!(asset.nodes[1].children, [2]);
    assert_eq!(asset.skins[0].joints, [2, 3]);

    let mut restored = Scene::new();
    let instance = asset.instantiate_animated_into(&mut restored, &mut AnimationMixer::new());
    assert_eq!(
        deformed(&restored, instance.skinned_nodes[0]),
        deformed(&rig.scene, rig.skinned)
    );
}

#[test]
fn skinned_mesh_with_a_removed_joint_falls_back_to_its_bind_pose_mesh() {
    let mut rig = build_rig();
    rig.scene.remove_node(rig.bones[1]);
    let asset = round_trip(&rig.scene);
    assert!(asset.skins.is_empty());
    let strip = asset
        .nodes
        .iter()
        .find(|n| n.name == "strip")
        .expect("strip");
    assert_eq!(strip.skin, None);
    let primitive = &asset.meshes[strip.mesh.expect("mesh")].primitives[0];
    assert!(primitive.skin_joints.is_empty());
    assert_eq!(primitive.mesh.vertices.len(), 10);
    assert_eq!(primitive.morph_targets.len(), 1, "morphs still export");
}

#[test]
fn lod_exports_its_finest_level() {
    let mut scene = Scene::new();
    scene.add_lod(
        Lod::new(StandardMaterial::ceramic())
            .with_name("rock")
            .with_level(20.0, SphereGeometry::new(1.0, 6))
            .with_level(0.0, SphereGeometry::new(1.0, 24)),
    );
    let asset = round_trip(&scene);
    assert_eq!(asset.nodes[0].name, "rock");
    assert_eq!(
        asset.meshes[0].primitives[0].mesh.vertices.len(),
        SphereGeometry::new(1.0, 24).to_mesh_data().vertices.len()
    );
}

#[test]
fn several_renderables_on_one_node_become_leaf_children() {
    let mut scene = Scene::new();
    let node = scene.add_group("pair", Transform::from_xyz(0.0, 1.0, 0.0));
    scene.attach_mesh_on_node(
        node,
        Mesh::new(BoxGeometry::new(1.0, 1.0, 1.0), StandardMaterial::gold()),
    );
    scene.attach_mesh_on_node(
        node,
        Mesh::new(SphereGeometry::new(1.0, 8), StandardMaterial::chrome()),
    );
    let asset = round_trip(&scene);
    assert_eq!(node_names(&asset), ["pair", "pair_part_1"]);
    assert_eq!(asset.nodes[0].children, [1]);
    assert_eq!(
        (asset.nodes[0].mesh, asset.nodes[1].mesh),
        (Some(0), Some(1))
    );
    assert_eq!(asset.nodes[1].transform, Transform::IDENTITY);
    assert_eq!(asset.scenes[0].nodes, [0]);
}

#[test]
fn empty_and_degenerate_scenes_export_valid_containers() {
    let asset = round_trip(&Scene::new());
    assert!(asset.nodes.is_empty() && asset.meshes.is_empty());

    let mut scene = Scene::new();
    scene.add_mesh(
        Mesh::new(
            Geometry::custom(MeshData::default()),
            StandardMaterial::gold(),
        )
        .with_name("hollow"),
    );
    let asset = round_trip(&scene);
    assert_eq!(node_names(&asset), ["hollow"]);
    assert_eq!(
        asset.nodes[0].mesh, None,
        "empty geometry leaves a bare node"
    );
    assert!(asset.meshes.is_empty());
}

#[test]
fn glb_and_embedded_gltf_describe_the_same_asset() {
    let rig = build_rig();
    let exporter = GltfExporter::new().with_clips(rig.mixer.clips());
    let glb = exporter.write_glb(&rig.scene);
    let from_glb = parse_glb(&glb).expect("glb");
    let from_json = parse_gltf(&exporter.write_gltf(&rig.scene)).expect("gltf");
    assert_eq!(from_glb, from_json);

    // Container framing: magic, declared total length, and 4-byte alignment.
    assert_eq!(&glb[..4], b"glTF");
    let declared_len = u32::from_le_bytes([glb[8], glb[9], glb[10], glb[11]]) as usize;
    assert_eq!(declared_len, glb.len());
    assert!(glb.len().is_multiple_of(4));

    // The builder hook lets callers extend the document before serializing.
    let mut builder = exporter.to_builder(&rig.scene);
    builder.add_node(ImportedNode::new("extra", Transform::IDENTITY));
    let extended = parse_glb(&builder.build()).expect("glb");
    assert_eq!(extended.nodes.len(), from_glb.nodes.len() + 1);
}
