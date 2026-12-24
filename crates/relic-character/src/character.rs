//! Unified generated character representation ([`GeneratedCharacter`], [`LimbChain`],
//! [`CreatureMaterialPreset`], [`CharacterSceneInstance`]) shared across humanoids and creatures.

use std::sync::Arc;

use glam::{Mat4, Vec3};
use relic_anim::{HumanoidRig, Rig, Side};
use relic_core::color::{hex_rgb, mix_rgb, shade_rgb, srgb_to_linear};
use relic_core::{
    MeshData, NodeId, Scene, SceneGraph, Skeleton, SkinnedMesh, SkinningMode, StandardMaterial,
    Texture2D, TextureId, Transform,
};

/// PBR surface material archetype for generated creatures.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CreatureMaterialPreset {
    /// Warm dermal hide with subtle micro-sheen and warm subsurface translucency.
    #[default]
    OrganicHide,
    /// Human skin: soft highlights with red light bleeding through thin tissue.
    HumanSkin,
    /// Glossy clearcoated carapace with thin-film iridescent interference.
    ObsidianChitin,
    /// Matte mineral stone / ancient bark with lichen grazing sheen.
    WeatheredStoneBark,
}

impl CreatureMaterialPreset {
    /// Builds a [`StandardMaterial`] from this preset tinted by `base_hex` and `accent_hex`.
    pub fn build_material(self, base_hex: u32, accent_hex: u32) -> StandardMaterial {
        let base_lin = hex_to_linear(base_hex);
        let accent_lin = hex_to_linear(accent_hex);
        match self {
            Self::OrganicHide => {
                let mut mat = StandardMaterial::from_hex(base_hex)
                    .with_roughness(0.50)
                    .with_metallic(0.02)
                    .with_rim(0.24);
                mat.clearcoat = 0.10;
                mat.clearcoat_roughness = 0.38;
                mat.sheen = 0.14;
                mat.sheen_roughness = 0.58;
                mat.sheen_color = mix_rgb(base_lin, accent_lin, 0.40);
                mat.translucency = 0.12;
                mat.translucency_color = mix_rgb(base_lin, [0.82, 0.20, 0.10], 0.48);
                mat
            }
            Self::HumanSkin => {
                let mut mat = StandardMaterial::from_hex(base_hex)
                    .with_roughness(0.62)
                    .with_metallic(0.0)
                    .with_ior(1.40)
                    .with_rim(0.02);
                // Oil film over a rough dermis: two specular lobes.
                mat.clearcoat = 0.10;
                mat.clearcoat_roughness = 0.36;
                // Peach fuzz at grazing angles.
                mat.sheen = 0.06;
                mat.sheen_roughness = 0.55;
                mat.sheen_color = mix_rgb(base_lin, accent_lin, 0.50);
                mat.translucency = 0.16;
                mat.translucency_color = mix_rgb(base_lin, [0.85, 0.16, 0.08], 0.55);
                mat
            }
            Self::ObsidianChitin => {
                let mut mat = StandardMaterial::from_hex(base_hex)
                    .with_roughness(0.20)
                    .with_metallic(0.24)
                    .with_rim(0.46);
                mat.clearcoat = 0.94;
                mat.clearcoat_roughness = 0.08;
                mat.iridescence = 0.82;
                mat.iridescence_ior = 1.44;
                mat.iridescence_thickness_range = [190.0, 480.0];
                mat.sheen = 0.24;
                mat.sheen_color = accent_lin;
                mat
            }
            Self::WeatheredStoneBark => {
                let mut mat = StandardMaterial::from_hex(base_hex)
                    .with_roughness(0.76)
                    .with_metallic(0.08)
                    .with_rim(0.28);
                mat.clearcoat = 0.08;
                mat.clearcoat_roughness = 0.45;
                mat.sheen = 0.26;
                mat.sheen_roughness = 0.62;
                mat.sheen_color = mix_rgb(accent_lin, shade_rgb(base_lin, 1.25), 0.45);
                mat
            }
        }
    }
}

/// Converts an `0xRRGGBB` sRGB color into linear RGB `[f32; 3]`.
#[inline]
pub(crate) fn hex_to_linear(hex: u32) -> [f32; 3] {
    srgb_to_linear(hex_rgb(hex))
}

/// Merges a list of `(MeshData, bone_index, local_to_model)` parts into one single-draw-call
/// [`SkinnedMesh`] sharing `skeleton` and `material`.
pub(crate) fn merge_rigid_skinned_parts(
    name: impl Into<String>,
    parts: &[(MeshData, u16, Mat4)],
    skeleton: Skeleton,
    material: StandardMaterial,
) -> Option<SkinnedMesh> {
    let total_verts: usize = parts.iter().map(|(m, _, _)| m.vertices.len()).sum();
    let total_idx: usize = parts.iter().map(|(m, _, _)| m.indices.len()).sum();
    if total_verts == 0 || total_verts > usize::from(u16::MAX) {
        return None;
    }
    let mut vertices = Vec::with_capacity(total_verts);
    let mut indices = Vec::with_capacity(total_idx);
    let mut joints = Vec::with_capacity(total_verts);
    let mut weights = Vec::with_capacity(total_verts);

    for (mesh, bone, mat) in parts {
        let base = vertices.len() as u16;
        let nrm_mat = glam::Mat3::from_mat4(*mat);
        for v in &mesh.vertices {
            let mut tv = *v;
            tv.pos = mat.transform_point3(Vec3::from_array(v.pos)).to_array();
            tv.normal = (nrm_mat * Vec3::from_array(v.normal))
                .normalize_or(Vec3::Y)
                .to_array();
            vertices.push(tv);
            joints.push([*bone, *bone, *bone, *bone]);
            weights.push([1.0, 0.0, 0.0, 0.0]);
        }
        for &idx in &mesh.indices {
            indices.push(base + idx);
        }
    }

    Some(
        SkinnedMesh::new(
            MeshData::new(vertices, indices),
            joints,
            weights,
            skeleton,
            material,
        )
        .with_name(name)
        .with_skinning_mode(SkinningMode::DualQuaternion),
    )
}

/// Allocates a standalone [`Skeleton`] matching `rig` (backed by a private [`SceneGraph`]) for
/// headless inspection or direct [`SkinnedMesh::deform_vertices`] evaluation.
pub(crate) fn standalone_skeleton_for_rig(rig: &Rig) -> Skeleton {
    let mut graph = SceneGraph::new();
    let mut nodes = Vec::with_capacity(rig.bone_count());
    for i in 0..rig.bone_count() {
        let name = rig.bone_name(i).unwrap_or("bone");
        let tf = rig.bind_transform(i);
        let nid = match rig.parent(i) {
            Some(p) => graph.add_child(nodes[p], name, tf),
            None => graph.add_root(name, tf),
        };
        nodes.push(nid);
    }
    Skeleton::new(nodes, rig.inverse_bind_matrices().to_vec())
}

/// Semantic 3-joint IK leg descriptor emitted by [`crate::creature::build_creature`] and
/// [`crate::humanoid::build_humanoid`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LimbChain {
    /// Upper limb root bone index (hip / coxa / shoulder).
    pub hip_bone: usize,
    /// Middle hinge bone index (knee / stifle / femur-tibia / elbow).
    pub knee_bone: usize,
    /// Distal ankle / tarsus / foot end-effector bone index.
    pub foot_bone: usize,
    /// Optional toe / claw tip bone index.
    pub toe_bone: Option<usize>,
    /// Bilateral side (`Left` = `-X`, `Right` = `+X`).
    pub side: Side,
    /// Anterior-to-posterior leg pair index (`0` = frontmost pair).
    pub pair_index: u8,
    /// Sagittal hinge bend direction (`+1.0` = forward `+Z` knee, `-1.0` = backward `-Z` hock/elbow).
    pub bend_sign: f32,
    /// Outward lateral pole bias (`0.0` = sagittal mammal/biped, `> 0.0` = splayed arthropod arch).
    pub lateral_pole: f32,
    /// Character-local rest foot target offset `(x, 0, z)` relative to ground origin under the root.
    pub rest_foot_offset: Vec3,
    /// Vertical sole clearance from ground `y` up to `foot_bone` (`>= 0.0`).
    pub foot_height: f32,
}

/// Painted detail of one mesh, multiplied onto the values of its material.
#[derive(Clone, Debug, Default)]
pub struct SurfaceMaps {
    /// Tint of the color, with coverage in the alpha channel for hair.
    pub color: Option<Texture2D>,
    /// Tangent-space normals (linear).
    pub normal: Option<Texture2D>,
    /// Ambient occlusion in red and roughness in green (linear).
    pub occlusion_roughness: Option<Texture2D>,
}

impl SurfaceMaps {
    /// Maps with a color texture only.
    pub fn from_color(color: Texture2D) -> Self {
        Self {
            color: Some(color),
            ..Self::default()
        }
    }
}

/// Live scene-graph handles created when mounting a [`GeneratedCharacter`] into a [`Scene`].
#[derive(Clone, Debug)]
pub struct CharacterSceneInstance {
    /// Top-level container node owning all joint nodes and skinned submeshes (removable in one
    /// [`Scene::remove_node`] call).
    pub root_node: NodeId,
    /// Scene-bound [`Skeleton`] whose [`Skeleton::joints`] live inside `scene`.
    pub skeleton: Skeleton,
    /// Scene node of [`GeneratedCharacter::body_mesh`].
    pub body_node: NodeId,
    /// Scene nodes of [`GeneratedCharacter::accent_meshes`].
    pub accent_nodes: Vec<NodeId>,
    /// Scene textures registered for this instance.
    pub textures: Vec<TextureId>,
}

impl CharacterSceneInstance {
    /// Switches all skinned submeshes of this instance between Dual-Quaternion and Linear-Blend skinning.
    pub fn set_skinning_mode(&self, scene: &mut Scene, mode: SkinningMode) {
        if let Some(entry) = scene.skinned_mesh_mut(self.body_node) {
            entry.set_skinning_mode(mode);
        }
        for &node in &self.accent_nodes {
            if let Some(entry) = scene.skinned_mesh_mut(node) {
                entry.set_skinning_mode(mode);
            }
        }
    }

    /// Cleanly removes this character's entire joint hierarchy and skinned submeshes from `scene`.
    ///
    /// Texture ids of a scene stay valid forever, so the images are replaced by single texels.
    pub fn remove_from(self, scene: &mut Scene) -> bool {
        for id in self.textures {
            scene.replace_texture(id, Texture2D::solid_rgba8([255; 4], true));
        }
        scene.remove_node(self.root_node)
    }
}

/// Complete procedurally synthesized, rigged, geodesic-bound, and out-of-the-box animatable
/// humanoid or creature.
#[derive(Clone, Debug)]
pub struct GeneratedCharacter {
    /// Topological skeletal rig (`parent < child`).
    pub rig: Rig,
    /// Standalone bind-pose [`Skeleton`] aligned 1:1 with `rig`.
    pub skeleton: Skeleton,
    /// Watertight organic SDF + Geodesic Voxel Bound primary body [`SkinnedMesh`] (`DualQuaternion`).
    pub body_mesh: SkinnedMesh,
    /// Expressive secondary skinned meshes (eyes, pupils, horns, garments) sharing `skeleton`.
    pub accent_meshes: Vec<SkinnedMesh>,
    /// Painted detail of the body.
    pub body_maps: SurfaceMaps,
    /// Painted detail of each of [`Self::accent_meshes`], in the same order.
    pub accent_maps: Vec<SurfaceMaps>,
    /// Semantic leg chains for [`crate::locomotion::CreatureAnimator`] multi-leg terrain IK.
    pub limbs: Vec<LimbChain>,
    /// Ordered `[tail_0, ..., tail_tip]` chain for [`relic_anim::SpringBoneChain`] secondary physics.
    pub tail_bones: Vec<usize>,
    /// Ordered `[neck_0, ..., head]` chain for [`relic_anim::solve_look_at_chain`] tracking.
    pub head_bones: Vec<usize>,
    /// Semantic [`HumanoidRig`] calibration when generated by [`crate::humanoid::build_humanoid`].
    pub humanoid_rig: Option<HumanoidRig>,
    /// Voxel spacing (in meters) used during Surface Nets extraction.
    pub voxel_size: f32,
    /// Count of interior (`sdf <= 0`) voxels traversed during Geodesic Voxel Binding.
    pub interior_voxel_count: usize,
}

impl GeneratedCharacter {
    /// Total vertex count across `body_mesh` and all `accent_meshes`.
    pub fn total_vertex_count(&self) -> usize {
        self.body_mesh.base_mesh.vertices.len()
            + self
                .accent_meshes
                .iter()
                .map(|m| m.base_mesh.vertices.len())
                .sum::<usize>()
    }

    /// Total triangle count across `body_mesh` and all `accent_meshes`.
    pub fn total_triangle_count(&self) -> usize {
        self.body_mesh.base_mesh.triangle_count()
            + self
                .accent_meshes
                .iter()
                .map(|m| m.base_mesh.triangle_count())
                .sum::<usize>()
    }

    /// Instantiates this character's bone hierarchy and `Arc`-shared [`SkinnedMesh`]es into `scene`
    /// under a single removable root group.
    pub fn instantiate_into(&self, scene: &mut Scene) -> CharacterSceneInstance {
        self.mount(scene, Vec::new())
    }

    /// Puts this character in the place of `previous`, reusing its texture slots.
    ///
    /// Use this when a character is rebuilt over and over, as with a slider: texture ids of a
    /// scene are never given back, so removing and adding one each time would pile them up.
    pub fn replace_in(
        &self,
        scene: &mut Scene,
        previous: CharacterSceneInstance,
    ) -> CharacterSceneInstance {
        let spare = previous.textures.clone();
        previous.remove_from(scene);
        self.mount(scene, spare)
    }

    fn mount(&self, scene: &mut Scene, mut spare: Vec<TextureId>) -> CharacterSceneInstance {
        let root_node = scene.add_group("character_root", Transform::IDENTITY);
        let bone_count = self.rig.bone_count();
        let mut joint_nodes = Vec::with_capacity(bone_count);
        for i in 0..bone_count {
            let name = self.rig.bone_name(i).unwrap_or("bone");
            let tf = self.rig.bind_transform(i);
            let parent_node = match self.rig.parent(i) {
                Some(p) => joint_nodes[p],
                None => root_node,
            };
            joint_nodes.push(scene.add_group_to(parent_node, name, tf));
        }
        let scene_skeleton = Skeleton::new(joint_nodes, self.rig.inverse_bind_matrices().to_vec());

        let mut textures = Vec::new();
        let mut clone_for_scene =
            |scene: &mut Scene, src: &SkinnedMesh, maps: &SurfaceMaps| -> SkinnedMesh {
                let mut m = src.clone();
                m.base_mesh = Arc::clone(&src.base_mesh);
                m.joints = Arc::clone(&src.joints);
                m.weights = Arc::clone(&src.weights);
                m.skeleton = scene_skeleton.clone();
                let mut place = |texture: Option<&Texture2D>| {
                    let texture = texture?;
                    let id = match spare.pop() {
                        Some(id) => {
                            scene.replace_texture(id, texture.clone());
                            id
                        }
                        None => scene.add_texture(texture.clone()),
                    };
                    textures.push(id);
                    Some(id)
                };
                m.material.albedo_map = place(maps.color.as_ref());
                m.material.normal_map = place(maps.normal.as_ref());
                let shared = place(maps.occlusion_roughness.as_ref());
                m.material.ao_map = shared;
                m.material.roughness_map = shared;
                m
            };

        let body = clone_for_scene(scene, &self.body_mesh, &self.body_maps);
        let body_node = scene.add_skinned_mesh_to(root_node, body);
        let mut accent_nodes = Vec::with_capacity(self.accent_meshes.len());
        let plain = SurfaceMaps::default();
        for (i, acc) in self.accent_meshes.iter().enumerate() {
            let maps = self.accent_maps.get(i).unwrap_or(&plain);
            let accent = clone_for_scene(scene, acc, maps);
            accent_nodes.push(scene.add_skinned_mesh_to(root_node, accent));
        }

        // Slots this character does not need stay with it for the next one.
        textures.append(&mut spare);
        CharacterSceneInstance {
            root_node,
            skeleton: scene_skeleton,
            body_node,
            accent_nodes,
            textures,
        }
    }
}
