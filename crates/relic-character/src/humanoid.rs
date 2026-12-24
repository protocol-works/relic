//! Parametric realistic humanoid builder ([`HumanoidBodyParams`], [`build_humanoid`]), inspired by
//! articulated statistical body models (SMPL / SMPL-X / STAR).
//!
//! Synthesizes an anatomically sculpted, continuous watertight humanoid mesh (clavicles,
//! pectorals, ribcage, waist taper, glutes, quads, gastrocnemius calves, deltoids, biceps,
//! forearms, hands, cranium, brow, nose, jawline, ears) alongside a calibrated 24-bone [`Rig`],
//! [`HumanoidRig`], [`relic_core::Skeleton`], Geodesic Voxel Bound [`SkinnedMesh`]
//! (`DualQuaternion`), expressive multi-part eyes, and a fitted athletic garment layer.

mod sculpt;

use glam::Vec3;
use relic_anim::{HumanoidBone, HumanoidRig, Rig, Side};
use relic_core::{SkinnedMesh, SkinningMode, Transform};

use crate::character::{
    CreatureMaterialPreset, GeneratedCharacter, LimbChain, standalone_skeleton_for_rig,
};
use crate::skin_weights::{BoneSegment, GeodesicBindConfig, compute_geodesic_skin_weights};
use crate::surface_nets::{SurfaceNetsConfig, extract_surface_nets};

use sculpt::{build_eye_accents, build_fitted_garment, sculpt_humanoid_sdf};

// 24-bone topological humanoid indices (`parent < child`).
pub(super) const B_HIPS: usize = 0;
pub(super) const B_SPINE: usize = 1;
pub(super) const B_CHEST: usize = 2;
pub(super) const B_NECK: usize = 3;
pub(super) const B_HEAD: usize = 4;
pub(super) const B_JAW: usize = 5;
pub(super) const B_L_THIGH: usize = 6;
pub(super) const B_L_CALF: usize = 7;
pub(super) const B_L_FOOT: usize = 8;
pub(super) const B_L_TOE: usize = 9;
pub(super) const B_R_THIGH: usize = 10;
pub(super) const B_R_CALF: usize = 11;
pub(super) const B_R_FOOT: usize = 12;
pub(super) const B_R_TOE: usize = 13;
pub(super) const B_L_CLAVICLE: usize = 14;
pub(super) const B_L_UPPER_ARM: usize = 15;
pub(super) const B_L_FOREARM: usize = 16;
pub(super) const B_L_TWIST: usize = 17;
pub(super) const B_L_HAND: usize = 18;
pub(super) const B_R_CLAVICLE: usize = 19;
pub(super) const B_R_UPPER_ARM: usize = 20;
pub(super) const B_R_FOREARM: usize = 21;
pub(super) const B_R_TWIST: usize = 22;
pub(super) const B_R_HAND: usize = 23;

/// Parametric anatomical shape and appearance controls for [`build_humanoid`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HumanoidBodyParams {
    /// Standing stature from sole (`y = 0`) to crown in meters (`1.40..=2.10`, default `1.76`).
    pub height: f32,
    /// Skeletal muscle definition across pectorals, deltoids, arms, lats, quads, and calves (`0.0..=1.0`, default `0.55`).
    pub musculature: f32,
    /// Soft-tissue body mass / torso & hip fullness (`0.0..=1.0`, default `0.35`).
    pub weight: f32,
    /// Biacromial shoulder breadth multiplier (`0.70..=1.35`, default `1.04`).
    pub shoulder_ratio: f32,
    /// Lower-body leg length proportion multiplier (`0.80..=1.20`, default `1.0`).
    pub leg_ratio: f32,
    /// Relative head size multiplier (`0.75..=1.35`, default `1.0`).
    pub head_scale: f32,
    /// Mandible / jawline breadth (`0.0..=1.0`, default `0.50`).
    pub jaw_width: f32,
    /// Base dermal albedo sRGB hex color (default `0xc68866`).
    pub skin_hex: u32,
    /// Expressive iris sRGB hex color (default `0x3898d4`).
    pub eye_hex: u32,
    /// Fitted athletic garment sRGB hex color (default `0x23344d`).
    pub garment_hex: u32,
    /// Optional explicit Surface Nets voxel spacing in meters (`None` = automatic `~0.0185 m` scaled by height).
    pub voxel_size: Option<f32>,
}

impl Default for HumanoidBodyParams {
    fn default() -> Self {
        Self {
            height: 1.76,
            musculature: 0.55,
            weight: 0.35,
            shoulder_ratio: 1.04,
            leg_ratio: 1.0,
            head_scale: 1.0,
            jaw_width: 0.50,
            skin_hex: 0xb87654,
            eye_hex: 0x2b84c2,
            garment_hex: 0x1e2f48,
            voxel_size: None,
        }
    }
}

impl HumanoidBodyParams {
    /// Creates default `1.76 m` athletic humanoid parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets total standing stature in meters (clamped to `1.40..=2.10`).
    #[inline]
    #[must_use]
    pub fn with_height(mut self, height: f32) -> Self {
        self.height = height.clamp(1.40, 2.10);
        self
    }

    /// Sets muscular hypertrophy (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn with_musculature(mut self, musculature: f32) -> Self {
        self.musculature = musculature.clamp(0.0, 1.0);
        self
    }

    /// Sets body mass / soft-tissue fullness (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn with_weight(mut self, weight: f32) -> Self {
        self.weight = weight.clamp(0.0, 1.0);
        self
    }

    /// Sets shoulder width ratio (`0.70..=1.35`).
    #[inline]
    #[must_use]
    pub fn with_shoulder_ratio(mut self, ratio: f32) -> Self {
        self.shoulder_ratio = ratio.clamp(0.70, 1.35);
        self
    }

    /// Sets relative leg length ratio (`0.80..=1.20`).
    #[inline]
    #[must_use]
    pub fn with_leg_ratio(mut self, ratio: f32) -> Self {
        self.leg_ratio = ratio.clamp(0.80, 1.20);
        self
    }

    /// Sets head scale multiplier (`0.75..=1.35`).
    #[inline]
    #[must_use]
    pub fn with_head_scale(mut self, scale: f32) -> Self {
        self.head_scale = scale.clamp(0.75, 1.35);
        self
    }

    /// Sets mandible / jaw width (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn with_jaw_width(mut self, jaw_width: f32) -> Self {
        self.jaw_width = jaw_width.clamp(0.0, 1.0);
        self
    }

    /// Sets skin albedo sRGB hex color.
    #[inline]
    #[must_use]
    pub const fn with_skin_hex(mut self, skin_hex: u32) -> Self {
        self.skin_hex = skin_hex;
        self
    }

    /// Sets iris sRGB hex color.
    #[inline]
    #[must_use]
    pub const fn with_eye_hex(mut self, eye_hex: u32) -> Self {
        self.eye_hex = eye_hex;
        self
    }

    /// Sets fitted athletic garment sRGB hex color.
    #[inline]
    #[must_use]
    pub const fn with_garment_hex(mut self, garment_hex: u32) -> Self {
        self.garment_hex = garment_hex;
        self
    }

    /// Overrides the Surface Nets voxel size in meters (`>= 0.008`).
    #[inline]
    #[must_use]
    pub fn with_voxel_size(mut self, voxel_size: f32) -> Self {
        self.voxel_size = Some(voxel_size.max(0.008));
        self
    }
}

pub(super) struct AnatomyLandmarks {
    pub(super) s: f32,
    pub(super) hips: Vec3,
    pub(super) spine: Vec3,
    pub(super) chest: Vec3,
    pub(super) neck: Vec3,
    pub(super) head: Vec3,
    pub(super) jaw: Vec3,
    pub(super) crown_y: f32,
    pub(super) hip_x: f32,
    pub(super) knee_x: f32,
    pub(super) ankle_x: f32,
    pub(super) hip_y: f32,
    pub(super) knee_y: f32,
    pub(super) ankle_y: f32,
    pub(super) clav_x: f32,
    pub(super) shoulder_x: f32,
    pub(super) shoulder_y: f32,
    pub(super) l_elbow: Vec3,
    pub(super) l_twist: Vec3,
    pub(super) l_wrist: Vec3,
    pub(super) l_hand_tip: Vec3,
    pub(super) r_elbow: Vec3,
    pub(super) r_twist: Vec3,
    pub(super) r_wrist: Vec3,
    pub(super) r_hand_tip: Vec3,
    pub(super) eye_l: Vec3,
    pub(super) eye_r: Vec3,
    pub(super) eye_radius: f32,
}

impl AnatomyLandmarks {
    fn from_params(p: &HumanoidBodyParams) -> Self {
        let h = p.height.clamp(1.40, 2.10);
        let s = h / 1.76;
        let mus = p.musculature.clamp(0.0, 1.0);
        let wt = p.weight.clamp(0.0, 1.0);
        let leg_r = p.leg_ratio.clamp(0.80, 1.20);
        let sh_r = p.shoulder_ratio.clamp(0.70, 1.35);
        let hd_s = p.head_scale.clamp(0.75, 1.35);

        let ankle_y = 0.082 * s;
        let shin_len = 0.405 * s * leg_r;
        let thigh_len = 0.425 * s * leg_r;
        let knee_y = ankle_y + shin_len;
        let hip_y = knee_y + thigh_len;
        let hips_y = hip_y + 0.038 * s;

        let head_total = 0.245 * s * hd_s;
        let remaining_torso = (h - hips_y - head_total).max(0.36 * s);
        let spine_y = hips_y + remaining_torso * 0.30;
        let chest_y = hips_y + remaining_torso * 0.64;
        let neck_y = hips_y + remaining_torso * 0.92;
        let head_y = neck_y + 0.082 * s * hd_s;
        let crown_y = head_y + head_total - 0.062 * s * hd_s;

        let hip_x = (0.094 + 0.010 * wt + 0.005 * mus) * s;
        let knee_x = hip_x + 0.015 * s;
        let ankle_x = hip_x + 0.025 * s;

        let clav_x = 0.052 * s;
        let shoulder_x = (0.178 + 0.022 * mus + 0.008 * wt) * s * sh_r;
        let shoulder_y = neck_y - 0.068 * s;

        let upper_arm_len = 0.278 * s;
        let forearm_len = 0.254 * s;
        let hand_len = 0.112 * s;
        let arm_dir_l = Vec3::new(-0.46, -0.887, -0.025).normalize();
        let fore_dir_l = Vec3::new(-0.38, -0.923, 0.055).normalize();

        let l_sh = Vec3::new(-shoulder_x, shoulder_y, -0.008 * s);
        let l_elbow = l_sh + arm_dir_l * upper_arm_len;
        let l_twist = l_elbow + fore_dir_l * (forearm_len * 0.52);
        let l_wrist = l_elbow + fore_dir_l * forearm_len;
        let l_hand_tip = l_wrist + fore_dir_l * hand_len;

        let mirror_x = |v: Vec3| Vec3::new(-v.x, v.y, v.z);
        let head_center_y = head_y + 0.078 * s * hd_s;
        let eye_x = 0.033 * s * hd_s;
        let eye_y = head_center_y + 0.006 * s * hd_s;
        let eye_z = 0.0815 * s * hd_s;

        Self {
            s,
            hips: Vec3::new(0.0, hips_y, 0.0),
            spine: Vec3::new(0.0, spine_y, -0.006 * s),
            chest: Vec3::new(0.0, chest_y, -0.004 * s),
            neck: Vec3::new(0.0, neck_y, -0.002 * s),
            head: Vec3::new(0.0, head_y, 0.008 * s),
            jaw: Vec3::new(0.0, head_y + 0.016 * s * hd_s, 0.035 * s * hd_s),
            crown_y,
            hip_x,
            knee_x,
            ankle_x,
            hip_y,
            knee_y,
            ankle_y,
            clav_x,
            shoulder_x,
            shoulder_y,
            l_elbow,
            l_twist,
            l_wrist,
            l_hand_tip,
            r_elbow: mirror_x(l_elbow),
            r_twist: mirror_x(l_twist),
            r_wrist: mirror_x(l_wrist),
            r_hand_tip: mirror_x(l_hand_tip),
            eye_l: Vec3::new(-eye_x, eye_y, eye_z),
            eye_r: Vec3::new(eye_x, eye_y, eye_z),
            eye_radius: 0.0135 * s * hd_s,
        }
    }
}

/// Synthesizes a complete 24-bone realistic humanoid [`GeneratedCharacter`] from `params`.
pub fn build_humanoid(params: &HumanoidBodyParams) -> GeneratedCharacter {
    let lm = AnatomyLandmarks::from_params(params);
    let rig = build_humanoid_rig(&lm);
    let humanoid_rig = HumanoidRig::from_rig_by_name(&rig);
    let skeleton = standalone_skeleton_for_rig(&rig);

    let field = sculpt_humanoid_sdf(params, &lm);
    let target_voxel = params
        .voxel_size
        .unwrap_or_else(|| (0.019 * lm.s).clamp(0.014, 0.026));
    let extracted = extract_surface_nets(
        &field,
        &SurfaceNetsConfig::new()
            .with_voxel_size(target_voxel)
            .with_smoothing_iterations(3)
            .with_iso_projection(0.48),
    );

    let segments = humanoid_bone_segments(&lm);
    let binding = compute_geodesic_skin_weights(
        &extracted.grid,
        &extracted.mesh.vertices,
        &extracted.vertex_cells,
        &segments,
        &GeodesicBindConfig::new()
            .with_falloff_sigma(0.026 * lm.s)
            .with_min_weight(0.012),
    );

    let skin_mat = CreatureMaterialPreset::OrganicHide.build_material(params.skin_hex, 0xe8b89a);
    let mut accent_meshes = build_eye_accents(params, &lm, &skeleton);
    if let Some(garment) = build_fitted_garment(
        &extracted.mesh,
        &binding.joints,
        &binding.weights,
        &lm,
        params.garment_hex,
        skeleton.clone(),
    ) {
        accent_meshes.push(garment);
    }

    let body_mesh = SkinnedMesh::new(
        extracted.mesh,
        binding.joints,
        binding.weights,
        skeleton.clone(),
        skin_mat,
    )
    .with_name("humanoid_body")
    .with_skinning_mode(SkinningMode::DualQuaternion);

    let limbs = vec![
        LimbChain {
            hip_bone: B_L_THIGH,
            knee_bone: B_L_CALF,
            foot_bone: B_L_FOOT,
            toe_bone: Some(B_L_TOE),
            side: Side::Left,
            pair_index: 0,
            bend_sign: 1.0,
            lateral_pole: 0.0,
            rest_foot_offset: Vec3::new(-lm.ankle_x, 0.0, 0.0),
            foot_height: lm.ankle_y,
        },
        LimbChain {
            hip_bone: B_R_THIGH,
            knee_bone: B_R_CALF,
            foot_bone: B_R_FOOT,
            toe_bone: Some(B_R_TOE),
            side: Side::Right,
            pair_index: 0,
            bend_sign: 1.0,
            lateral_pole: 0.0,
            rest_foot_offset: Vec3::new(lm.ankle_x, 0.0, 0.0),
            foot_height: lm.ankle_y,
        },
    ];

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
        limbs,
        tail_bones: Vec::new(),
        head_bones,
        humanoid_rig: Some(humanoid_rig),
        voxel_size: extracted.grid.voxel_size,
        interior_voxel_count: binding.interior_voxel_count,
    }
}

fn build_humanoid_rig(lm: &AnatomyLandmarks) -> Rig {
    let mut b = Rig::builder();
    let s = lm.s;
    let hips = b.add_root("hips", Transform::from_translation(lm.hips));
    let spine = b.add_bone(
        "spine",
        hips,
        Transform::from_translation(lm.spine - lm.hips),
    );
    let chest = b.add_bone(
        "chest",
        spine,
        Transform::from_translation(lm.chest - lm.spine),
    );
    let neck = b.add_bone(
        "neck",
        chest,
        Transform::from_translation(lm.neck - lm.chest),
    );
    let head = b.add_bone("head", neck, Transform::from_translation(lm.head - lm.neck));
    let _jaw = b.add_bone("jaw", head, Transform::from_translation(lm.jaw - lm.head));

    for (tag, sign) in [("l", -1.0_f32), ("r", 1.0_f32)] {
        let hip_p = Vec3::new(sign * lm.hip_x, lm.hip_y, 0.0);
        let knee_p = Vec3::new(sign * lm.knee_x, lm.knee_y, 0.014 * s);
        let ankle_p = Vec3::new(sign * lm.ankle_x, lm.ankle_y, -0.010 * s);
        let toe_p = Vec3::new(sign * lm.ankle_x, 0.022 * s, 0.115 * s);
        let thigh = b.add_bone(
            format!("{tag}_thigh"),
            hips,
            Transform::from_translation(hip_p - lm.hips),
        );
        let calf = b.add_bone(
            format!("{tag}_calf"),
            thigh,
            Transform::from_translation(knee_p - hip_p),
        );
        let foot = b.add_bone(
            format!("{tag}_foot"),
            calf,
            Transform::from_translation(ankle_p - knee_p),
        );
        let _toe = b.add_bone(
            format!("{tag}_toe"),
            foot,
            Transform::from_translation(toe_p - ankle_p),
        );
    }

    for (tag, sign, elbow, twist, wrist) in [
        ("l", -1.0_f32, lm.l_elbow, lm.l_twist, lm.l_wrist),
        ("r", 1.0_f32, lm.r_elbow, lm.r_twist, lm.r_wrist),
    ] {
        let clav_p = Vec3::new(sign * lm.clav_x, lm.neck.y - 0.026 * s, 0.025 * s);
        let sh_p = Vec3::new(sign * lm.shoulder_x, lm.shoulder_y, -0.008 * s);
        let clav = b.add_bone(
            format!("{tag}_clavicle"),
            chest,
            Transform::from_translation(clav_p - lm.chest),
        );
        let arm = b.add_bone(
            format!("{tag}_upper_arm"),
            clav,
            Transform::from_translation(sh_p - clav_p),
        );
        let fore = b.add_bone(
            format!("{tag}_forearm"),
            arm,
            Transform::from_translation(elbow - sh_p),
        );
        let tw = b.add_bone(
            format!("{tag}_twist"),
            fore,
            Transform::from_translation(twist - elbow),
        );
        let _hand = b.add_bone(
            format!("{tag}_hand"),
            tw,
            Transform::from_translation(wrist - twist),
        );
    }

    b.build().unwrap_or_else(|_| HumanoidRig::standard_rig())
}

fn humanoid_bone_segments(lm: &AnatomyLandmarks) -> Vec<BoneSegment> {
    let s = lm.s;
    let l_hip = Vec3::new(-lm.hip_x, lm.hip_y, 0.0);
    let l_knee = Vec3::new(-lm.knee_x, lm.knee_y, 0.014 * s);
    let l_ankle = Vec3::new(-lm.ankle_x, lm.ankle_y, -0.010 * s);
    let l_toe = Vec3::new(-lm.ankle_x, 0.022 * s, 0.135 * s);

    let r_hip = Vec3::new(lm.hip_x, lm.hip_y, 0.0);
    let r_knee = Vec3::new(lm.knee_x, lm.knee_y, 0.014 * s);
    let r_ankle = Vec3::new(lm.ankle_x, lm.ankle_y, -0.010 * s);
    let r_toe = Vec3::new(lm.ankle_x, 0.022 * s, 0.135 * s);

    let l_clav = Vec3::new(-lm.clav_x, lm.neck.y - 0.026 * s, 0.025 * s);
    let r_clav = Vec3::new(lm.clav_x, lm.neck.y - 0.026 * s, 0.025 * s);
    let l_sh = Vec3::new(-lm.shoulder_x, lm.shoulder_y, -0.008 * s);
    let r_sh = Vec3::new(lm.shoulder_x, lm.shoulder_y, -0.008 * s);

    vec![
        BoneSegment::new(
            B_HIPS as u16,
            lm.hips - Vec3::Y * (0.04 * s),
            lm.hips.lerp(lm.spine, 0.65),
        ),
        BoneSegment::new(
            B_SPINE as u16,
            lm.hips.lerp(lm.spine, 0.72),
            lm.spine.lerp(lm.chest, 0.75),
        ),
        BoneSegment::new(
            B_CHEST as u16,
            lm.spine.lerp(lm.chest, 0.80),
            lm.chest.lerp(lm.neck, 0.82),
        ),
        BoneSegment::new(B_NECK as u16, lm.neck, lm.head),
        BoneSegment::new(
            B_HEAD as u16,
            lm.head + Vec3::Y * (0.02 * s),
            Vec3::new(0.0, lm.crown_y - 0.04 * s, 0.0),
        ),
        BoneSegment::new(
            B_JAW as u16,
            lm.jaw,
            lm.jaw + Vec3::new(0.0, -0.022 * s, 0.045 * s),
        ),
        BoneSegment::new(B_L_THIGH as u16, l_hip, l_hip.lerp(l_knee, 0.94)),
        BoneSegment::new(B_L_CALF as u16, l_knee, l_knee.lerp(l_ankle, 0.94)),
        BoneSegment::new(
            B_L_FOOT as u16,
            l_ankle + Vec3::new(0.0, -0.03 * s, -0.03 * s),
            l_ankle.lerp(l_toe, 0.65),
        ),
        BoneSegment::new(B_L_TOE as u16, l_ankle.lerp(l_toe, 0.72), l_toe),
        BoneSegment::new(B_R_THIGH as u16, r_hip, r_hip.lerp(r_knee, 0.94)),
        BoneSegment::new(B_R_CALF as u16, r_knee, r_knee.lerp(r_ankle, 0.94)),
        BoneSegment::new(
            B_R_FOOT as u16,
            r_ankle + Vec3::new(0.0, -0.03 * s, -0.03 * s),
            r_ankle.lerp(r_toe, 0.65),
        ),
        BoneSegment::new(B_R_TOE as u16, r_ankle.lerp(r_toe, 0.72), r_toe),
        BoneSegment::new(B_L_CLAVICLE as u16, l_clav, l_clav.lerp(l_sh, 0.80)),
        BoneSegment::new(B_L_UPPER_ARM as u16, l_sh, l_sh.lerp(lm.l_elbow, 0.94)),
        BoneSegment::new(B_L_FOREARM as u16, lm.l_elbow, lm.l_twist),
        BoneSegment::new(B_L_TWIST as u16, lm.l_twist, lm.l_wrist),
        BoneSegment::new(B_L_HAND as u16, lm.l_wrist, lm.l_hand_tip),
        BoneSegment::new(B_R_CLAVICLE as u16, r_clav, r_clav.lerp(r_sh, 0.80)),
        BoneSegment::new(B_R_UPPER_ARM as u16, r_sh, r_sh.lerp(lm.r_elbow, 0.94)),
        BoneSegment::new(B_R_FOREARM as u16, lm.r_elbow, lm.r_twist),
        BoneSegment::new(B_R_TWIST as u16, lm.r_twist, lm.r_wrist),
        BoneSegment::new(B_R_HAND as u16, lm.r_wrist, lm.r_hand_tip),
    ]
}
