//! Chamber geometry, 6-DoF hand controller rigs, and interactive raycast targets for `stereo-xr`.

use std::f32::consts::FRAC_PI_2;

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    BoxGeometry, CylinderGeometry, Fog, Mesh, NodeId, PointLight, Scene, SphereGeometry,
    StandardMaterial, Texture2D, TorusGeometry, Transform,
};

use super::super::stage;

pub(super) const BACKGROUND_HEX: u32 = 0x090c14;

/// Scene node handles for one simulated 6-DoF XR hand controller and its dynamic laser reticle.
#[derive(Clone, Copy, Debug)]
pub(super) struct HandNodes {
    pub(super) root: NodeId,
    pub(super) trigger: NodeId,
    pub(super) accent_ring: NodeId,
    pub(super) beam_root: NodeId,
    pub(super) beam_mesh: NodeId,
    pub(super) reticle_root: NodeId,
    pub(super) reticle_dot: NodeId,
    pub(super) reticle_ring: NodeId,
    pub(super) base_emissive: f32,
}

/// Interactive chamber target that can be hovered, highlighted, pulsed, or grabbed by hand rays.
#[derive(Clone, Copy, Debug)]
pub(super) struct TargetObject {
    pub(super) label: &'static str,
    pub(super) root: NodeId,
    pub(super) body: NodeId,
    pub(super) halo: Option<NodeId>,
    pub(super) home_pos: Vec3,
    pub(super) position: Vec3,
    pub(super) radius: f32,
    pub(super) grabbable: bool,
    pub(super) base_emissive: f32,
    pub(super) halo_base_emissive: f32,
    pub(super) spin_phase: f32,
}

/// All animated and interactive node handles owned by [`super::StereoXr`].
#[derive(Clone, Debug)]
pub(super) struct StageNodes {
    pub(super) outer_ring: NodeId,
    pub(super) mid_ring: NodeId,
    pub(super) inner_ring: NodeId,
    pub(super) orbit_satellites: NodeId,
    pub(super) left_hand: HandNodes,
    pub(super) right_hand: HandNodes,
    pub(super) targets: Vec<TargetObject>,
}

fn build_hand_controller(
    scene: &mut Scene,
    name: &str,
    base_pos: Vec3,
    accent_hex: u32,
) -> HandNodes {
    let root = scene.add_group(name, Transform::from_translation(base_pos));
    let body_mat = StandardMaterial::obsidian().with_roughness(0.30);
    let chrome = StandardMaterial::chrome().with_roughness(0.18);
    let base_emissive = 2.4;
    let accent = StandardMaterial::emissive_hex(accent_hex, base_emissive);
    let beam_mat = StandardMaterial::emissive_hex(accent_hex, 1.8);
    let trigger_mat = StandardMaterial::from_hex(0x4b5568)
        .with_metallic(0.65)
        .with_roughness(0.28);

    // Ergonomic grip handle.
    scene.add_mesh_to(
        root,
        Mesh::new(CylinderGeometry::new(0.022, 0.030, 0.16, 20), body_mat)
            .with_xyz(0.0, -0.042, 0.042)
            .with_rotation(Quat::from_rotation_x(0.85)),
    );
    // Tracking halo + emissive status ring.
    scene.add_mesh_to(
        root,
        Mesh::new(TorusGeometry::new(0.068, 0.010, 14, 36), chrome)
            .with_xyz(0.0, 0.028, -0.018)
            .with_rotation(Quat::from_rotation_x(0.45)),
    );
    let accent_ring = scene.add_mesh_to(
        root,
        Mesh::new(TorusGeometry::new(0.068, 0.0045, 10, 32), accent)
            .with_xyz(0.0, 0.032, -0.022)
            .with_rotation(Quat::from_rotation_x(0.45)),
    );
    // Articulated index trigger under the emitter nose.
    let trigger = scene.add_mesh_to(
        root,
        Mesh::new(BoxGeometry::new(0.016, 0.034, 0.022), trigger_mat)
            .with_xyz(0.0, -0.024, -0.014)
            .with_rotation(Quat::from_rotation_x(-0.35)),
    );

    // Unit-length laser beam scaled in Z to match exact raycast hit distance.
    let beam_root = scene.add_group_to(
        root,
        format!("{name} Beam"),
        Transform::from_xyz(0.0, 0.010, -0.045),
    );
    let beam_mesh = scene.add_mesh_to(
        beam_root,
        Mesh::new(CylinderGeometry::uniform(0.0038, 1.0, 12), beam_mat)
            .with_xyz(0.0, 0.0, -0.5)
            .with_rotation(Quat::from_rotation_x(FRAC_PI_2)),
    );

    // World-space hit reticle (glowing surface dot + halo ring).
    let reticle_root = scene.add_group(
        format!("{name} Reticle"),
        Transform::from_xyz(0.0, 1.4, 0.85),
    );
    let reticle_dot = scene.add_mesh_to(
        reticle_root,
        Mesh::new(
            SphereGeometry::new(0.022, 16),
            StandardMaterial::emissive_hex(accent_hex, 3.2),
        ),
    );
    let reticle_ring = scene.add_mesh_to(
        reticle_root,
        Mesh::new(
            TorusGeometry::new(0.065, 0.0075, 12, 32),
            StandardMaterial::emissive_hex(accent_hex, 2.2),
        ),
    );

    HandNodes {
        root,
        trigger,
        accent_ring,
        beam_root,
        beam_mesh,
        reticle_root,
        reticle_dot,
        reticle_ring,
        base_emissive,
    }
}

fn add_pedestal_orb(
    scene: &mut Scene,
    label: &'static str,
    side: f32,
    orb_mat: StandardMaterial,
    ring_hex: u32,
    slate: StandardMaterial,
) -> TargetObject {
    let x = side * 1.18;
    let home_pos = Vec3::new(x, 1.16, 1.85);
    scene
        .add(Mesh::new(CylinderGeometry::new(0.13, 0.17, 0.92, 24), slate).with_xyz(x, 0.46, 1.85));

    let root = scene.add_group(label, Transform::from_translation(home_pos));
    let body = scene.add_mesh_to(root, Mesh::new(SphereGeometry::new(0.19, 32), orb_mat));
    let halo = scene.add_mesh_to(
        root,
        Mesh::new(
            TorusGeometry::new(0.255, 0.013, 12, 36),
            StandardMaterial::emissive_hex(ring_hex, 1.9),
        )
        .with_rotation(Quat::from_rotation_y(side * 0.45)),
    );

    TargetObject {
        label,
        root,
        body,
        halo: Some(halo),
        home_pos,
        position: home_pos,
        radius: 0.23,
        grabbable: true,
        base_emissive: 0.08,
        halo_base_emissive: 1.9,
        spin_phase: side * 0.6,
    }
}

fn add_floating_crystal(
    scene: &mut Scene,
    label: &'static str,
    home_pos: Vec3,
    albedo_hex: u32,
    ring_hex: u32,
    spin_phase: f32,
) -> TargetObject {
    let root = scene.add_group(label, Transform::from_translation(home_pos));
    let crystal_mat = StandardMaterial::from_hex(albedo_hex)
        .with_metallic(0.35)
        .with_roughness(0.16)
        .with_emissive(0.55);
    let body =
        scene.add_mesh_to(
            root,
            Mesh::new(BoxGeometry::new(0.16, 0.22, 0.16), crystal_mat).with_rotation(
                Quat::from_euler(relic_core::glam::EulerRot::YXZ, 0.78, 0.62, 0.45),
            ),
        );
    let halo = scene.add_mesh_to(
        root,
        Mesh::new(
            TorusGeometry::new(0.185, 0.0085, 10, 32),
            StandardMaterial::emissive_hex(ring_hex, 1.8),
        )
        .with_rotation(Quat::from_rotation_x(1.15)),
    );

    TargetObject {
        label,
        root,
        body,
        halo: Some(halo),
        home_pos,
        position: home_pos,
        radius: 0.19,
        grabbable: true,
        base_emissive: 0.55,
        halo_base_emissive: 1.8,
        spin_phase,
    }
}

/// Builds the XR calibration chamber, astrolabe centerpiece, interactive targets, and 6-DoF hands.
pub(super) fn build_stage() -> (Scene, StageNodes) {
    let mut scene = stage::studio(BACKGROUND_HEX).with_fog(Fog::new(BACKGROUND_HEX, 16.0, 40.0));

    // Accent lights on left (cyan) and right (amber) plus a warm astrolabe core light.
    scene.add_point_light(PointLight::new(
        Vec3::new(-2.5, 2.2, 1.6),
        0x38bdf8,
        3.4,
        10.0,
    ));
    scene.add_point_light(PointLight::new(
        Vec3::new(2.5, 2.4, -1.1),
        0xffa940,
        3.8,
        10.5,
    ));
    scene.add_point_light(PointLight::new(
        Vec3::new(0.0, 1.62, 0.15),
        0xffcf6e,
        2.2,
        5.5,
    ));

    // High-contrast gridded calibration floor + receding depth-gauge rails.
    let checker = scene.add_texture(Texture2D::checkerboard(64, 2, 0x28303f, 0x161b24));
    scene.add(
        Mesh::new(
            BoxGeometry::new(30.0, 0.2, 30.0),
            StandardMaterial::from_hex(0xffffff)
                .with_roughness(0.76)
                .with_metallic(0.08)
                .with_map(checker)
                .with_uv_scale(10.0, 10.0),
        )
        .with_name("Calibration Floor")
        .with_xyz(0.0, -0.1, -1.0),
    );

    let rail_slate = StandardMaterial::from_hex(0x202736)
        .with_metallic(0.45)
        .with_roughness(0.35);
    for (side, accent_hex) in [(-1.0_f32, 0x38bdf8_u32), (1.0_f32, 0xfbbf24_u32)] {
        let x = side * 1.52;
        scene.add(
            Mesh::new(BoxGeometry::new(0.10, 0.025, 10.0), rail_slate).with_xyz(x, 0.012, -1.4),
        );
        let tick_mat = StandardMaterial::emissive_hex(accent_hex, 1.7);
        for step in 0..8 {
            let z = 2.6 - step as f32 * 1.15;
            scene
                .add(Mesh::new(BoxGeometry::new(0.24, 0.03, 0.05), tick_mat).with_xyz(x, 0.018, z));
        }
    }

    // Interactive near-field calibration orbs + floating target crystals.
    let slate = StandardMaterial::from_hex(0x343c4e)
        .with_metallic(0.25)
        .with_roughness(0.45);
    let left_orb = add_pedestal_orb(
        &mut scene,
        "Left Chrome Orb",
        -1.0,
        StandardMaterial::chrome().with_emissive(0.08),
        0x38bdf8,
        slate,
    );
    let right_orb = add_pedestal_orb(
        &mut scene,
        "Right Gold Orb",
        1.0,
        StandardMaterial::gold().with_emissive(0.08),
        0xfbbf24,
        slate,
    );
    let cyan_crystal = add_floating_crystal(
        &mut scene,
        "Cyan Crystal",
        Vec3::new(-0.60, 1.54, 1.18),
        0x38bdf8,
        0x7dd3fc,
        0.3,
    );
    let amber_crystal = add_floating_crystal(
        &mut scene,
        "Amber Crystal",
        Vec3::new(0.60, 1.54, 1.18),
        0xfbbf24,
        0xfde68a,
        1.7,
    );
    let violet_prism = add_floating_crystal(
        &mut scene,
        "Violet Prism",
        Vec3::new(0.0, 2.18, 1.16),
        0xc084fc,
        0xe879f9,
        2.9,
    );

    // Simulated 6-DoF XR hand controllers + aim reticles.
    let left_hand = build_hand_controller(
        &mut scene,
        "Left XR Controller",
        Vec3::new(-0.32, 1.38, 2.10),
        0x38d6ff,
    );
    let right_hand = build_hand_controller(
        &mut scene,
        "Right XR Controller",
        Vec3::new(0.32, 1.38, 2.10),
        0xffbf3c,
    );

    // Midground focal centerpiece (z = 0.0): stepped obsidian pedestal + 3-axis astrolabe.
    let obsidian = StandardMaterial::obsidian().with_roughness(0.24);
    let gold = StandardMaterial::gold();
    let copper = StandardMaterial::copper();
    let chrome = StandardMaterial::chrome();
    scene.add(
        Mesh::new(CylinderGeometry::new(1.02, 1.16, 0.18, 40), obsidian).with_xyz(0.0, 0.09, 0.0),
    );
    scene.add(
        Mesh::new(TorusGeometry::new(1.03, 0.026, 14, 48), gold)
            .with_xyz(0.0, 0.18, 0.0)
            .with_rotation(Quat::from_rotation_x(FRAC_PI_2)),
    );
    scene.add(
        Mesh::new(CylinderGeometry::new(0.42, 0.54, 0.44, 32), slate).with_xyz(0.0, 0.40, 0.0),
    );

    let center = Vec3::new(0.0, 1.62, 0.0);
    let outer_ring = scene.add(
        Mesh::new(TorusGeometry::new(0.98, 0.046, 18, 64), gold)
            .with_name("Astrolabe Outer Ring")
            .with_position(center),
    );
    let mid_ring = scene.add(
        Mesh::new(TorusGeometry::new(0.73, 0.038, 16, 56), copper)
            .with_name("Astrolabe Mid Ring")
            .with_position(center),
    );
    let inner_ring = scene.add(
        Mesh::new(TorusGeometry::new(0.49, 0.032, 16, 48), chrome)
            .with_name("Astrolabe Inner Ring")
            .with_position(center),
    );
    let core_root = scene.add_group("Astrolabe Core", Transform::from_translation(center));
    let core_mesh = scene.add_mesh_to(
        core_root,
        Mesh::new(
            SphereGeometry::new(0.23, 36),
            StandardMaterial::emissive_hex(0xffc857, 2.4),
        ),
    );
    let astrolabe_core = TargetObject {
        label: "Astrolabe Core",
        root: core_root,
        body: core_mesh,
        halo: None,
        home_pos: center,
        position: center,
        radius: 0.27,
        grabbable: false,
        base_emissive: 2.4,
        halo_base_emissive: 0.0,
        spin_phase: 0.0,
    };

    let orbit_satellites =
        scene.add_group("Astrolabe Satellites", Transform::from_translation(center));
    for (pos, mat) in [
        (Vec3::new(1.24, 0.12, 0.0), chrome),
        (Vec3::new(-1.24, -0.12, 0.0), gold),
        (Vec3::new(0.0, 0.18, 1.24), copper),
    ] {
        scene.add_mesh_to(
            orbit_satellites,
            Mesh::new(SphereGeometry::new(0.10, 24), mat).with_position(pos),
        );
    }

    // Background depth-reference arches & colonnade (z = -2.7 .. -6.1) for negative parallax.
    let arch_stone = StandardMaterial::from_hex(0x465066).with_roughness(0.62);
    for (idx, (z, half_w, height, accent_hex)) in [
        (-2.7_f32, 2.05_f32, 3.05_f32, 0x38bdf8_u32),
        (-4.4_f32, 2.55_f32, 3.45_f32, 0xffbf3c_u32),
        (-6.1_f32, 3.05_f32, 3.85_f32, 0x38bdf8_u32),
    ]
    .into_iter()
    .enumerate()
    {
        for side in [-1.0_f32, 1.0_f32] {
            scene.add(
                Mesh::new(BoxGeometry::new(0.36, height, 0.36), arch_stone).with_xyz(
                    side * half_w,
                    height * 0.5,
                    z,
                ),
            );
        }
        scene.add(
            Mesh::new(
                BoxGeometry::new(half_w * 2.0 + 0.56, 0.30, 0.42),
                arch_stone,
            )
            .with_xyz(0.0, height + 0.15, z),
        );
        scene.add(
            Mesh::new(
                BoxGeometry::new(half_w * 1.85, 0.055, 0.46),
                StandardMaterial::emissive_hex(accent_hex, 1.5 - idx as f32 * 0.25),
            )
            .with_xyz(0.0, height - 0.03, z),
        );
    }

    let nodes = StageNodes {
        outer_ring,
        mid_ring,
        inner_ring,
        orbit_satellites,
        left_hand,
        right_hand,
        targets: vec![
            left_orb,
            right_orb,
            cyan_crystal,
            amber_crystal,
            violet_prism,
            astrolabe_core,
        ],
    };
    (scene, nodes)
}

/// Applies hover / grab / pulse visual feedback to one interactive target node.
pub(super) fn apply_target_feedback(
    scene: &mut Scene,
    target: &TargetObject,
    hovered: bool,
    grabbed: bool,
    pulse: f32,
    t: f32,
) {
    let scale = if grabbed {
        1.14
    } else if hovered {
        1.09
    } else {
        1.0 + pulse * 0.10
    };
    if let Some(tf) = scene.transform_mut(target.root) {
        tf.position = target.position;
        tf.scale = Vec3::splat(scale);
        if target.grabbable {
            tf.rotation = Quat::from_rotation_y(target.spin_phase + t * 0.55);
        }
    }
    let body_boost = if grabbed {
        1.85
    } else if hovered {
        0.95
    } else {
        0.0
    };
    if let Some(mat) = scene.material_mut(target.body) {
        mat.emissive = target.base_emissive + body_boost + pulse * 2.8;
    }
    if let Some(halo) = target.halo {
        if let Some(mat) = scene.material_mut(halo) {
            mat.emissive = target.halo_base_emissive + body_boost * 1.4 + pulse * 1.6;
        }
    }
}

/// Per-frame pose and interaction feedback applied to one simulated 6-DoF hand controller.
#[derive(Clone, Copy, Debug)]
pub(super) struct HandVisualState {
    pub(super) pose_pos: Vec3,
    pub(super) pose_rot: Quat,
    pub(super) trigger: f32,
    pub(super) beam_len: f32,
    pub(super) reticle_pos: Vec3,
    pub(super) reticle_rot: Quat,
    pub(super) has_hit: bool,
}

/// Updates one hand controller's 6-DoF pose, articulated trigger, dynamic laser length, and reticle.
pub(super) fn sync_hand_visuals(scene: &mut Scene, hand: &HandNodes, state: HandVisualState) {
    let HandVisualState {
        pose_pos,
        pose_rot,
        trigger,
        beam_len,
        reticle_pos,
        reticle_rot,
        has_hit,
    } = state;
    if let Some(tf) = scene.transform_mut(hand.root) {
        tf.position = pose_pos;
        tf.rotation = pose_rot;
    }
    if let Some(tf) = scene.transform_mut(hand.trigger) {
        // Pull the trigger lever inward toward the handle as `trigger` goes 0 -> 1.
        tf.rotation = Quat::from_rotation_x(-0.35 + trigger * 0.58);
        tf.position = Vec3::new(0.0, -0.024 + trigger * 0.004, -0.014 + trigger * 0.010);
    }
    if let Some(tf) = scene.transform_mut(hand.beam_root) {
        let thickness = 1.0 + trigger * 0.95 + if has_hit { 0.25 } else { 0.0 };
        tf.scale = Vec3::new(thickness, thickness, beam_len.max(0.08));
    }
    if let Some(mat) = scene.material_mut(hand.beam_mesh) {
        mat.emissive = 1.6 + trigger * 2.6 + if has_hit { 0.8 } else { 0.0 };
    }
    if let Some(mat) = scene.material_mut(hand.accent_ring) {
        mat.emissive = hand.base_emissive + trigger * 2.4;
    }
    if let Some(tf) = scene.transform_mut(hand.reticle_root) {
        tf.position = reticle_pos;
        tf.rotation = reticle_rot;
        let s = if has_hit {
            1.15 + trigger * 0.32
        } else {
            0.78 + trigger * 0.22
        };
        tf.scale = Vec3::splat(s);
    }
    if let Some(mat) = scene.material_mut(hand.reticle_dot) {
        mat.emissive = if has_hit { 3.6 + trigger * 2.4 } else { 1.4 };
    }
    if let Some(mat) = scene.material_mut(hand.reticle_ring) {
        mat.emissive = if has_hit { 2.8 + trigger * 2.0 } else { 1.3 };
    }
}
