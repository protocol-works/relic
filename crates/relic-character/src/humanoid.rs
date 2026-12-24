//! Realistic parametric adult humanoids ([`HumanoidBodyParams`], [`build_humanoid`]).
//!
//! The body is lofted through anthropometric cross-sections and extracted as one closed mesh that
//! is finer at the face, hands and feet than on the torso. It comes with a skeleton down to the
//! finger joints and the eyeballs, volumetric skin weights, painted skin, hair and clothes.

mod cloth;
mod eyes;
mod fabric;
mod garment;
mod hair;
mod head;
mod landmarks;
mod params;
mod rig;
mod sculpt;
mod seam;
mod sheet;
mod skin;

use crate::parallel::join;
use glam::Vec3;
use relic_anim::{HumanoidBone, HumanoidRig, Side};
use relic_core::{SkinnedMesh, SkinningMode};

use crate::character::{
    CreatureMaterialPreset, GeneratedCharacter, LimbChain, SurfaceMaps, hex_to_linear,
    standalone_skeleton_for_rig,
};
use crate::skin_weights::{GeodesicBindConfig, compute_geodesic_skin_weights, smooth_skin_weights};
use crate::surface_nets::{
    SurfaceNetsConfig, extract_graded_surface_nets, extract_graded_surface_nets_within,
};

pub use params::{BottomStyle, Footwear, HairStyle, HumanoidBodyParams, Outfit, TopStyle};

use landmarks::Landmarks;
use rig::B_LEG;

/// Builds the body, face, hair and clothes described by `params`, rigged and ready to animate.
pub fn build_humanoid(params: &HumanoidBodyParams) -> GeneratedCharacter {
    let params = &params.clamped();
    let lm = Landmarks::new(params);
    let rig = rig::build_rig(&lm);
    let humanoid_rig = HumanoidRig::from_rig_by_name(&rig);
    let skeleton = standalone_skeleton_for_rig(&rig);

    let field = sculpt::sculpt_body(params, &lm);
    let voxel = params.voxel_size.unwrap_or(sculpt::DEFAULT_VOXEL * lm.s);
    let extracted = extract_graded_surface_nets(
        &field,
        &SurfaceNetsConfig::new()
            .with_voxel_size(voxel)
            .with_smoothing_iterations(2)
            .with_iso_projection(0.85)
            .with_max_vertices(21_000),
        &sculpt::detail_regions(params, &lm, voxel),
    );
    let (head_voxel, head_regions) = sculpt::head_detail(&lm, voxel);
    let head = extract_graded_surface_nets_within(
        &field,
        &SurfaceNetsConfig::new()
            .with_voxel_size(head_voxel)
            .with_smoothing_iterations(1)
            .with_iso_projection(0.95)
            .with_max_vertices(44_000),
        &head_regions,
        Some(sculpt::head_window(&lm)),
    )
    .mesh;
    let cut = sculpt::neck_cut(&lm);
    let mut body =
        seam::join_at(cut.y, cut, &field, &extracted.mesh, &head).unwrap_or(extracted.mesh);
    let mut binding = compute_geodesic_skin_weights(
        // Distances through the body need less detail than its surface.
        &extracted.grid.thinned(0.45 * voxel),
        &body.vertices,
        &[],
        &rig::bone_segments(&lm),
        &GeodesicBindConfig::new()
            .with_falloff_sigma(0.030 * lm.s)
            .with_min_weight(0.012),
    );
    smooth_skin_weights(&mut binding, &body.indices, 6);

    skin::unwrap_skin(&lm, &mut body);
    let (body_maps, (hair, garments)) = join(
        || skin::paint_skin(params, &lm, &field),
        || {
            join(
                || {
                    let hair = hair::build_hair(params, &lm, &skeleton);
                    let lashes = hair::build_lashes(params, &lm, &field, &skeleton);
                    hair.into_iter().chain(lashes).collect::<Vec<_>>()
                },
                || garment::dress(params, &lm, &mut body, &binding, &skeleton),
            )
        },
    );

    let mut accent_meshes = Vec::new();
    let mut accent_maps = Vec::new();
    if let Some(eyes) = eyes::build_eyes(&lm, &skeleton) {
        accent_meshes.push(eyes);
        accent_maps.push(SurfaceMaps::from_color(eyes::eye_texture(hex_to_linear(
            params.eye_hex,
        ))));
    }
    for (mesh, maps) in hair.into_iter().chain(garments) {
        accent_meshes.push(mesh);
        accent_maps.push(maps);
    }

    let body_mesh = SkinnedMesh::new(
        body,
        binding.joints,
        binding.weights,
        skeleton.clone(),
        CreatureMaterialPreset::HumanSkin.build_material(params.skin_hex, 0xe8b89a),
    )
    .with_name("humanoid_body")
    .with_skinning_mode(SkinningMode::DualQuaternion);

    let limbs = [Side::Left, Side::Right]
        .into_iter()
        .zip(B_LEG)
        .zip(lm.legs)
        .map(|((side, [thigh, calf, foot, toe]), leg)| LimbChain {
            hip_bone: thigh,
            knee_bone: calf,
            foot_bone: foot,
            toe_bone: Some(toe),
            side,
            pair_index: 0,
            bend_sign: 1.0,
            lateral_pole: 0.0,
            rest_foot_offset: Vec3::new(leg.ankle.x, 0.0, 0.0),
            foot_height: leg.ankle.y,
        })
        .collect();
    let head_bones = [
        HumanoidBone::Spine,
        HumanoidBone::Chest,
        HumanoidBone::Neck,
        HumanoidBone::Head,
    ]
    .into_iter()
    .filter_map(|hb| humanoid_rig.bone(hb))
    .collect();

    GeneratedCharacter {
        rig,
        skeleton,
        body_mesh,
        accent_meshes,
        body_maps,
        accent_maps,
        limbs,
        tail_bones: Vec::new(),
        head_bones,
        humanoid_rig: Some(humanoid_rig),
        voxel_size: extracted.grid.voxel_size,
        interior_voxel_count: binding.interior_voxel_count,
    }
}
