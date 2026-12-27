//! Scene instantiation for [`GltfAsset`] (static and animated hierarchies).

use glam::{Mat4, Quat, Vec3};

use super::types::{
    GltfAnimatedInstance, GltfAsset, GltfSceneInstance, ImportedAnimation,
    ImportedAnimationChannel, ImportedChannelProperty, ImportedInterpolation, ImportedMesh,
    ImportedMorphTarget, ImportedNode, ImportedPrimitive,
};
use crate::animation::{
    AnimationClip, AnimationMixer, ClipId, Interpolation, KeyframeTrack, TrackTarget, TrackValues,
};
use crate::geometry::Geometry;
use crate::material::StandardMaterial;
use crate::scene::NodeId;
use crate::skin::{MorphTarget, Skeleton, SkinnedMesh};
use crate::texture::TextureId;
use crate::world::{Mesh, Scene};

impl GltfAsset {
    /// Registers decoded [`crate::Texture2D`]s in `scene`, builds the full parent/child [`crate::Group`] and
    /// [`Mesh`] hierarchy with PBR [`StandardMaterial`]s for the default scene, and returns the
    /// resulting [`GltfSceneInstance`] handle table.
    pub fn instantiate_into(&self, scene: &mut Scene) -> GltfSceneInstance {
        let textures = self.register_textures(scene);
        let mut node_map: Vec<Option<NodeId>> = vec![None; self.nodes.len()];
        let mut visited: Vec<bool> = vec![false; self.nodes.len()];
        let root_indices = self.default_root_indices();

        let mut root_nodes = Vec::with_capacity(root_indices.len());
        for root_idx in root_indices {
            if let Some(id) = self.instantiate_node_recursive(
                root_idx,
                None,
                scene,
                &textures,
                &mut node_map,
                &mut visited,
            ) {
                root_nodes.push(id);
            }
        }

        GltfSceneInstance {
            root_nodes,
            node_map,
            textures,
        }
    }

    /// Instantiates the full glTF 2.0 node hierarchy, [`crate::Texture2D`] maps, [`SkinnedMesh`]es
    /// (with [`Skeleton`] joint [`NodeId`]s, inverse-bind matrices, and [`MorphTarget`]s),
    /// unskinned morphed [`Mesh`]es, and keyframe [`AnimationClip`]s (`Translation`, `Rotation`,
    /// `Scale`, and `MorphWeights` across `Step`, `Linear`, and `CubicSpline`) into `scene` and
    /// `mixer`.
    pub fn instantiate_animated_into(
        &self,
        scene: &mut Scene,
        mixer: &mut AnimationMixer,
    ) -> GltfAnimatedInstance {
        let textures = self.register_textures(scene);
        let mut node_map: Vec<Option<NodeId>> = vec![None; self.nodes.len()];
        let mut visited: Vec<bool> = vec![false; self.nodes.len()];
        let mut spawn_order: Vec<usize> = Vec::with_capacity(self.nodes.len());

        let root_indices = self.default_root_indices();
        let mut root_nodes = Vec::with_capacity(root_indices.len());
        for root_idx in root_indices {
            if let Some(id) = self.spawn_graph_node_recursive(
                root_idx,
                None,
                scene,
                &mut node_map,
                &mut visited,
                &mut spawn_order,
            ) {
                root_nodes.push(id);
            }
        }

        self.spawn_missing_skin_joints(
            scene,
            &mut node_map,
            &mut visited,
            &mut spawn_order,
            &mut root_nodes,
        );

        let mut skinned_nodes = Vec::new();
        let mut morph_nodes_for_gltf: Vec<Vec<NodeId>> = vec![Vec::new(); self.nodes.len()];
        self.attach_animated_meshes(
            &spawn_order,
            &node_map,
            &textures,
            scene,
            &mut skinned_nodes,
            &mut morph_nodes_for_gltf,
        );

        let clips = self.register_animation_clips(&node_map, &morph_nodes_for_gltf, mixer);

        GltfAnimatedInstance {
            scene: GltfSceneInstance {
                root_nodes,
                node_map,
                textures,
            },
            clips,
            skinned_nodes,
        }
    }

    fn register_textures(&self, scene: &mut Scene) -> Vec<Option<TextureId>> {
        self.textures
            .iter()
            .map(|t| t.texture.clone().map(|tex2d| scene.add_texture(tex2d)))
            .collect()
    }

    /// Ensures any joint referenced by an active skin is spawned even if its armature root was
    /// omitted from `scenes[default_scene].nodes`.
    fn spawn_missing_skin_joints(
        &self,
        scene: &mut Scene,
        node_map: &mut [Option<NodeId>],
        visited: &mut [bool],
        spawn_order: &mut Vec<usize>,
        root_nodes: &mut Vec<NodeId>,
    ) {
        let used_skins: Vec<usize> = spawn_order
            .iter()
            .filter_map(|&ni| self.nodes.get(ni).and_then(|n| n.skin))
            .collect();
        if used_skins.is_empty() {
            return;
        }
        let mut parent_of: Vec<Option<usize>> = vec![None; self.nodes.len()];
        for (pi, n) in self.nodes.iter().enumerate() {
            for &ci in &n.children {
                if let Some(slot) = parent_of.get_mut(ci) {
                    *slot = Some(pi);
                }
            }
        }
        for skin_idx in used_skins {
            let Some(skin) = self.skins.get(skin_idx) else {
                continue;
            };
            for &joint_idx in &skin.joints {
                if joint_idx >= self.nodes.len() || visited[joint_idx] {
                    continue;
                }
                let mut top = joint_idx;
                let mut guard = 0usize;
                while let Some(p) = parent_of[top] {
                    if visited[p] || guard >= self.nodes.len() {
                        break;
                    }
                    top = p;
                    guard += 1;
                }
                let attach_parent = parent_of[top].and_then(|p| node_map[p]);
                if let Some(id) = self.spawn_graph_node_recursive(
                    top,
                    attach_parent,
                    scene,
                    node_map,
                    visited,
                    spawn_order,
                ) && attach_parent.is_none()
                {
                    root_nodes.push(id);
                }
            }
        }
    }

    fn resolve_node_skeleton(
        &self,
        node: &ImportedNode,
        node_map: &[Option<NodeId>],
    ) -> Option<Skeleton> {
        let sk = node.skin.and_then(|si| self.skins.get(si))?;
        if sk.joints.is_empty() {
            return None;
        }
        let mut joint_ids = Vec::with_capacity(sk.joints.len());
        let mut ibms = Vec::with_capacity(sk.joints.len());
        for (k, &j_idx) in sk.joints.iter().enumerate() {
            if let Some(j_id) = node_map.get(j_idx).copied().flatten() {
                joint_ids.push(j_id);
                ibms.push(
                    sk.inverse_bind_matrices
                        .get(k)
                        .copied()
                        .unwrap_or(Mat4::IDENTITY),
                );
            }
        }
        (!joint_ids.is_empty()).then(|| Skeleton::new(joint_ids, ibms))
    }

    fn attach_animated_meshes(
        &self,
        spawn_order: &[usize],
        node_map: &[Option<NodeId>],
        textures: &[Option<TextureId>],
        scene: &mut Scene,
        skinned_nodes: &mut Vec<NodeId>,
        morph_nodes_for_gltf: &mut [Vec<NodeId>],
    ) {
        for &node_idx in spawn_order {
            let Some(node) = self.nodes.get(node_idx) else {
                continue;
            };
            let Some(node_id) = node_map[node_idx] else {
                continue;
            };
            let Some(imported_mesh) = node.mesh.and_then(|mi| self.meshes.get(mi)) else {
                continue;
            };
            if imported_mesh.primitives.is_empty() {
                continue;
            }
            self.attach_node_primitives(
                node_idx,
                node,
                node_id,
                imported_mesh,
                node_map,
                textures,
                scene,
                skinned_nodes,
                &mut morph_nodes_for_gltf[node_idx],
            );
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper passing per-node instantiation state"
    )]
    fn attach_node_primitives(
        &self,
        node_idx: usize,
        node: &ImportedNode,
        node_id: NodeId,
        imported_mesh: &ImportedMesh,
        node_map: &[Option<NodeId>],
        textures: &[Option<TextureId>],
        scene: &mut Scene,
        skinned_nodes: &mut Vec<NodeId>,
        morph_nodes: &mut Vec<NodeId>,
    ) {
        let initial_weights: &[f32] = if !node.weights.is_empty() {
            &node.weights
        } else {
            &imported_mesh.weights
        };
        let node_name = if node.name.is_empty() {
            format!("gltf_node_{node_idx}")
        } else {
            node.name.clone()
        };
        let resolved_skin = self.resolve_node_skeleton(node, node_map);
        let single_prim = imported_mesh.primitives.len() == 1;

        for (pi, prim) in imported_mesh.primitives.iter().enumerate() {
            let mat = self.resolve_primitive_material(prim, textures);
            let morph_targets = convert_imported_morph_targets(&prim.morph_targets);
            let has_morphs = !morph_targets.is_empty();
            let prim_name = if single_prim {
                node_name.clone()
            } else {
                format!("{node_name}_prim_{pi}")
            };

            let spawned_id = if let Some(skeleton) = &resolved_skin
                && !prim.skin_joints.is_empty()
            {
                let mut skinned = SkinnedMesh::new(
                    prim.mesh.clone(),
                    prim.skin_joints.clone(),
                    prim.skin_weights.clone(),
                    skeleton.clone(),
                    mat,
                )
                .with_name(prim_name);
                if has_morphs {
                    skinned = skinned.with_morph_targets(morph_targets, initial_weights.to_vec());
                }
                let id = if single_prim {
                    scene.attach_skinned_mesh_on_node(node_id, skinned);
                    node_id
                } else {
                    scene.add_skinned_mesh_to(node_id, skinned)
                };
                skinned_nodes.push(id);
                id
            } else {
                let mut mesh_obj =
                    Mesh::new(Geometry::custom(prim.mesh.clone()), mat).with_name(prim_name);
                if has_morphs {
                    mesh_obj = mesh_obj.with_morph_targets(morph_targets, initial_weights.to_vec());
                }
                if single_prim {
                    scene.attach_mesh_on_node(node_id, mesh_obj);
                    node_id
                } else {
                    scene.add_mesh_to(node_id, mesh_obj)
                }
            };

            if has_morphs {
                morph_nodes.push(spawned_id);
            }
        }
    }

    fn resolve_primitive_material(
        &self,
        prim: &ImportedPrimitive,
        textures: &[Option<TextureId>],
    ) -> StandardMaterial {
        prim.material
            .and_then(|idx| self.materials.get(idx))
            .map_or_else(StandardMaterial::default, |im| {
                im.to_standard_material(textures)
            })
    }

    fn register_animation_clips(
        &self,
        node_map: &[Option<NodeId>],
        morph_nodes_for_gltf: &[Vec<NodeId>],
        mixer: &mut AnimationMixer,
    ) -> Vec<ClipId> {
        let mut clips = Vec::with_capacity(self.animations.len());
        for (ai, anim) in self.animations.iter().enumerate() {
            let clip = self.build_animation_clip(ai, anim, node_map, morph_nodes_for_gltf);
            clips.push(mixer.add_clip(clip));
        }
        clips
    }

    fn build_animation_clip(
        &self,
        clip_index: usize,
        anim: &ImportedAnimation,
        node_map: &[Option<NodeId>],
        morph_nodes_for_gltf: &[Vec<NodeId>],
    ) -> AnimationClip {
        let clip_name = if anim.name.is_empty() {
            format!("gltf_clip_{clip_index}")
        } else {
            anim.name.clone()
        };
        let mut tracks = Vec::with_capacity(anim.channels.len());
        for ch in &anim.channels {
            self.push_channel_tracks(ch, node_map, morph_nodes_for_gltf, &mut tracks);
        }
        AnimationClip::new(clip_name, tracks)
    }

    fn push_channel_tracks(
        &self,
        ch: &ImportedAnimationChannel,
        node_map: &[Option<NodeId>],
        morph_nodes_for_gltf: &[Vec<NodeId>],
        tracks: &mut Vec<KeyframeTrack>,
    ) {
        let Some(target_node_id) = node_map.get(ch.target_node).copied().flatten() else {
            return;
        };
        if ch.times.is_empty() || ch.values.is_empty() {
            return;
        }
        let interp = match ch.interpolation {
            ImportedInterpolation::Step => Interpolation::Step,
            ImportedInterpolation::Linear => Interpolation::Linear,
            ImportedInterpolation::CubicSpline => Interpolation::CubicSpline,
        };
        match ch.property {
            ImportedChannelProperty::Translation | ImportedChannelProperty::Scale => {
                let vals: Vec<Vec3> = ch
                    .values
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|&[x, y, z]| Vec3::new(x, y, z))
                    .collect();
                if !vals.is_empty() {
                    let target = if ch.property == ImportedChannelProperty::Translation {
                        TrackTarget::Translation(target_node_id)
                    } else {
                        TrackTarget::Scale(target_node_id)
                    };
                    tracks.push(KeyframeTrack::new(
                        target,
                        interp,
                        ch.times.clone(),
                        TrackValues::Vec3(vals),
                    ));
                }
            }
            ImportedChannelProperty::Rotation => {
                let vals: Vec<Quat> = ch
                    .values
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&[x, y, z, w]| Quat::from_xyzw(x, y, z, w))
                    .collect();
                if !vals.is_empty() {
                    tracks.push(KeyframeTrack::new(
                        TrackTarget::Rotation(target_node_id),
                        interp,
                        ch.times.clone(),
                        TrackValues::Quat(vals),
                    ));
                }
            }
            ImportedChannelProperty::MorphWeights => {
                self.push_morph_channel_tracks(
                    ch,
                    target_node_id,
                    interp,
                    morph_nodes_for_gltf,
                    tracks,
                );
            }
        }
    }

    fn push_morph_channel_tracks(
        &self,
        ch: &ImportedAnimationChannel,
        target_node_id: NodeId,
        interp: Interpolation,
        morph_nodes_for_gltf: &[Vec<NodeId>],
        tracks: &mut Vec<KeyframeTrack>,
    ) {
        let per_key: usize = match interp {
            Interpolation::CubicSpline => 3,
            Interpolation::Step | Interpolation::Linear => 1,
        };
        let mesh_stride = self
            .nodes
            .get(ch.target_node)
            .and_then(|n| n.mesh)
            .and_then(|mi| self.meshes.get(mi))
            .and_then(|m| {
                m.primitives
                    .first()
                    .map(|p| p.morph_targets.len())
                    .filter(|&len| len > 0)
                    .or_else(|| (!m.weights.is_empty()).then_some(m.weights.len()))
            });
        let stride = mesh_stride.unwrap_or_else(|| {
            ch.values
                .len()
                .checked_div(per_key.saturating_mul(ch.times.len()))
                .unwrap_or(0)
        });
        if stride == 0 {
            return;
        }
        let targets = morph_nodes_for_gltf
            .get(ch.target_node)
            .filter(|v| !v.is_empty());
        if let Some(prim_nodes) = targets {
            for &prim_id in prim_nodes {
                tracks.push(KeyframeTrack::new(
                    TrackTarget::MorphWeights(prim_id),
                    interp,
                    ch.times.clone(),
                    TrackValues::MorphWeights {
                        stride,
                        values: ch.values.clone(),
                    },
                ));
            }
        } else {
            tracks.push(KeyframeTrack::new(
                TrackTarget::MorphWeights(target_node_id),
                interp,
                ch.times.clone(),
                TrackValues::MorphWeights {
                    stride,
                    values: ch.values.clone(),
                },
            ));
        }
    }

    fn default_root_indices(&self) -> Vec<usize> {
        if let Some(scene_idx) = self
            .default_scene
            .filter(|&i| i < self.scenes.len())
            .or_else(|| (!self.scenes.is_empty()).then_some(0))
        {
            self.scenes[scene_idx].nodes.clone()
        } else {
            let mut has_parent = vec![false; self.nodes.len()];
            for n in &self.nodes {
                for &c in &n.children {
                    if let Some(slot) = has_parent.get_mut(c) {
                        *slot = true;
                    }
                }
            }
            (0..self.nodes.len()).filter(|&i| !has_parent[i]).collect()
        }
    }

    fn spawn_graph_node_recursive(
        &self,
        node_idx: usize,
        parent: Option<NodeId>,
        scene: &mut Scene,
        node_map: &mut [Option<NodeId>],
        visited: &mut [bool],
        spawn_order: &mut Vec<usize>,
    ) -> Option<NodeId> {
        let node = self.nodes.get(node_idx)?;
        if *visited.get(node_idx)? {
            return None;
        }
        visited[node_idx] = true;

        let node_name = if node.name.is_empty() {
            format!("gltf_node_{node_idx}")
        } else {
            node.name.clone()
        };
        let id = match parent {
            Some(p) => scene.add_group_to(p, node_name, node.transform),
            None => scene.add_group(node_name, node.transform),
        };
        node_map[node_idx] = Some(id);
        spawn_order.push(node_idx);

        for &child_idx in &node.children {
            let _ = self.spawn_graph_node_recursive(
                child_idx,
                Some(id),
                scene,
                node_map,
                visited,
                spawn_order,
            );
        }
        Some(id)
    }

    fn instantiate_node_recursive(
        &self,
        node_idx: usize,
        parent: Option<NodeId>,
        scene: &mut Scene,
        textures: &[Option<TextureId>],
        node_map: &mut [Option<NodeId>],
        visited: &mut [bool],
    ) -> Option<NodeId> {
        let node = self.nodes.get(node_idx)?;
        if *visited.get(node_idx)? {
            return None;
        }
        visited[node_idx] = true;

        let node_name = if node.name.is_empty() {
            format!("gltf_node_{node_idx}")
        } else {
            node.name.clone()
        };

        let imported_mesh = node.mesh.and_then(|mi| self.meshes.get(mi));
        let id = match imported_mesh {
            Some(m) if m.primitives.len() == 1 => {
                let prim = &m.primitives[0];
                let mat = self.resolve_primitive_material(prim, textures);
                let mut mesh_obj = Mesh::new(Geometry::custom(prim.mesh.clone()), mat)
                    .with_name(node_name)
                    .with_transform(node.transform);
                if !prim.morph_targets.is_empty() {
                    let initial_w = if !node.weights.is_empty() {
                        node.weights.clone()
                    } else {
                        m.weights.clone()
                    };
                    mesh_obj = mesh_obj.with_morph_targets(
                        convert_imported_morph_targets(&prim.morph_targets),
                        initial_w,
                    );
                }
                match parent {
                    Some(p) => scene.add_mesh_to(p, mesh_obj),
                    None => scene.add_mesh(mesh_obj),
                }
            }
            Some(m) if m.primitives.len() > 1 => {
                let group_id = match parent {
                    Some(p) => scene.add_group_to(p, node_name.clone(), node.transform),
                    None => scene.add_group(node_name.clone(), node.transform),
                };
                for (pi, prim) in m.primitives.iter().enumerate() {
                    let mat = self.resolve_primitive_material(prim, textures);
                    let prim_mesh = Mesh::new(Geometry::custom(prim.mesh.clone()), mat)
                        .with_name(format!("{node_name}_prim_{pi}"));
                    scene.add_mesh_to(group_id, prim_mesh);
                }
                group_id
            }
            _ => match parent {
                Some(p) => scene.add_group_to(p, node_name, node.transform),
                None => scene.add_group(node_name, node.transform),
            },
        };

        node_map[node_idx] = Some(id);
        for &child_idx in &node.children {
            let _ = self.instantiate_node_recursive(
                child_idx,
                Some(id),
                scene,
                textures,
                node_map,
                visited,
            );
        }
        Some(id)
    }
}

fn convert_imported_morph_targets(imported: &[ImportedMorphTarget]) -> Vec<MorphTarget> {
    imported
        .iter()
        .map(|mt| {
            let mut target = MorphTarget::new(mt.name.clone(), mt.position_deltas.clone());
            if !mt.normal_deltas.is_empty() {
                target = target.with_normal_deltas(mt.normal_deltas.clone());
            }
            target
        })
        .collect()
}
