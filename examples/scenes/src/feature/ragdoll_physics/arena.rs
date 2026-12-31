//! Sunlit travertine arena geometry, 14-bone articulated mannequin visual rigging, and pooled
//! ballistic sphere initialization for [`super::RagdollPhysics`].

use std::f32::consts::TAU;

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    BoxGeometry, CapsuleGeometry, CylinderGeometry, Mesh, Scene, SphereGeometry, StandardMaterial,
    Texture2D,
};
use relic_physics::{
    HumanoidRagdollBone, PhysicsShape, PhysicsWorld, RagdollBuilder, RigidBody, RigidBodyId,
};

use super::{DAIS_TOP_Y, LEFT_STEP_HEIGHT, SPHERE_MASS, SPHERE_POOL_LEN, SPHERE_RADIUS};

fn add_static_block(
    scene: &mut Scene,
    world: &mut PhysicsWorld,
    name: &str,
    size: Vec3,
    pos: Vec3,
    rot: Quat,
    mat: StandardMaterial,
) {
    scene.add(
        Mesh::new(BoxGeometry::new(size.x, size.y, size.z), mat)
            .with_name(name)
            .with_position(pos)
            .with_rotation(rot),
    );
    world.add_body(
        RigidBody::fixed(PhysicsShape::box_shape(size * 0.5))
            .with_position(pos)
            .with_rotation(rot)
            .with_friction(0.88)
            .with_restitution(0.18),
    );
}

pub(super) fn build_architectural_arena(scene: &mut Scene, world: &mut PhysicsWorld) {
    let courtyard_tex = scene.add_texture(Texture2D::checkerboard(128, 8, 0x3a4250, 0x2a303c));
    let stone_tex = scene.add_texture(Texture2D::checkerboard(128, 4, 0xd8cebe, 0xc3b7a4));
    let wave_nrm = scene.add_texture(Texture2D::normal_wave(128, 6.0, 0.16));

    let courtyard_mat = StandardMaterial::from_hex(0xffffff)
        .with_roughness(0.78)
        .with_albedo_map(courtyard_tex)
        .with_normal_map(wave_nrm)
        .with_uv_scale(10.0, 10.0);
    let travertine = StandardMaterial::from_hex(0xffffff)
        .with_roughness(0.62)
        .with_albedo_map(stone_tex)
        .with_uv_scale(2.0, 2.0);
    let warm_sandstone = StandardMaterial::from_hex(0xcabca6).with_roughness(0.68);
    let bronze = StandardMaterial::copper().with_roughness(0.28);
    let gold = StandardMaterial::gold().with_roughness(0.18);

    // 1. Tiled basalt courtyard floor (`top y = 0.0`).
    add_static_block(
        scene,
        world,
        "CourtyardFloor",
        Vec3::new(24.0, 0.4, 24.0),
        Vec3::new(0.0, -0.2, 0.0),
        Quat::IDENTITY,
        courtyard_mat,
    );

    // 2. Two-tier central combat dais (`y = 0.12` lower terrace + `y = 0.24` upper dais).
    add_static_block(
        scene,
        world,
        "LowerTerrace",
        Vec3::new(3.9, 0.12, 3.4),
        Vec3::new(0.0, 0.06, 0.0),
        Quat::IDENTITY,
        warm_sandstone,
    );
    add_static_block(
        scene,
        world,
        "CentralDais",
        Vec3::new(2.7, 0.12, 2.3),
        Vec3::new(0.0, 0.18, 0.0),
        Quat::IDENTITY,
        travertine,
    );
    scene.add(
        Mesh::new(BoxGeometry::new(2.76, 0.03, 2.36), gold)
            .with_name("DaisGoldTrim")
            .with_xyz(0.0, 0.228, 0.0),
    );
    // Asymmetric sculpted Foot-IK step slab under the mannequin's left foot (`top = DAIS_TOP_Y + LEFT_STEP_HEIGHT`).
    add_static_block(
        scene,
        world,
        "LeftFootStepSlab",
        Vec3::new(0.54, LEFT_STEP_HEIGHT, 0.62),
        Vec3::new(-0.27, DAIS_TOP_Y + LEFT_STEP_HEIGHT * 0.5, 0.04),
        Quat::IDENTITY,
        warm_sandstone,
    );

    // 3. Ascending stepped plinths flanking left, back, and right + sloped Foot-IK ramp.
    for (name, size, pos) in [
        (
            "StepPlinthL1",
            Vec3::new(1.15, 0.42, 1.35),
            Vec3::new(-1.82, 0.21, -0.30),
        ),
        (
            "StepPlinthL2",
            Vec3::new(1.05, 0.68, 1.20),
            Vec3::new(-2.15, 0.34, -1.35),
        ),
        (
            "StepPlinthL3",
            Vec3::new(1.10, 0.96, 1.10),
            Vec3::new(-1.25, 0.48, -2.15),
        ),
        (
            "StepPlinthR1",
            Vec3::new(1.20, 0.38, 1.30),
            Vec3::new(1.75, 0.19, -0.75),
        ),
        (
            "StepPlinthR2",
            Vec3::new(1.10, 0.64, 1.15),
            Vec3::new(1.30, 0.32, -1.95),
        ),
        (
            "BackParapet",
            Vec3::new(4.8, 0.52, 0.42),
            Vec3::new(0.0, 0.26, -2.65),
        ),
    ] {
        add_static_block(scene, world, name, size, pos, Quat::IDENTITY, travertine);
    }

    add_static_block(
        scene,
        world,
        "SlopedRamp",
        Vec3::new(1.35, 0.18, 1.05),
        Vec3::new(-1.72, 0.16, 0.82),
        Quat::from_rotation_x(-16.0_f32.to_radians()),
        warm_sandstone,
    );

    // 4. Ballistic sphere launcher turret on the front-right plinth (positioned cleanly in view beside HUD).
    add_static_block(
        scene,
        world,
        "LauncherPedestal",
        Vec3::new(0.68, 1.14, 0.68),
        Vec3::new(1.78, 0.57, 0.88),
        Quat::from_rotation_y(0.46),
        StandardMaterial::obsidian().with_roughness(0.26),
    );
    scene.add(
        Mesh::new(
            CylinderGeometry::uniform(0.19, 0.58, 28),
            bronze.with_clearcoat(0.5, 0.15),
        )
        .with_name("LauncherBarrel")
        .with_xyz(1.62, 1.40, 0.84)
        .with_rotation(Quat::from_rotation_y(0.48) * Quat::from_rotation_z(1.42)),
    );

    // 5. Semicircular sunlit travertine colonnade framing the backdrop.
    for i in 0..6_usize {
        let frac = i as f32 / 5.0;
        let angle = -1.12 + frac * 2.24;
        let radius = 3.85;
        let x = angle.sin() * radius;
        let z = -angle.cos() * radius - 0.35;
        let col_pos = Vec3::new(x, 1.55, z);
        scene.add(
            Mesh::new(CylinderGeometry::uniform(0.22, 3.1, 28), travertine)
                .with_name("ColonnadePillar")
                .with_position(col_pos),
        );
        scene.add(
            Mesh::new(BoxGeometry::new(0.62, 0.18, 0.62), bronze)
                .with_name("PillarBase")
                .with_xyz(x, 0.09, z),
        );
        scene.add(
            Mesh::new(BoxGeometry::new(0.64, 0.20, 0.64), bronze)
                .with_name("PillarCapital")
                .with_xyz(x, 3.16, z),
        );
        world.add_body(
            RigidBody::fixed(PhysicsShape::capsule(0.22, 1.35))
                .with_position(col_pos)
                .with_restitution(0.35),
        );
    }
}

pub(super) fn attach_mannequin_meshes(
    scene: &mut Scene,
    builder: &mut RagdollBuilder,
    root_pos: Vec3,
) {
    let ivory_armor = StandardMaterial::ceramic()
        .with_color_hex(0xf3efe8)
        .with_roughness(0.26)
        .with_clearcoat(0.55, 0.12);
    let slate_suit = StandardMaterial::from_hex(0x2a313d)
        .with_metallic(0.35)
        .with_roughness(0.42);
    let gold_joint = StandardMaterial::gold().with_roughness(0.16);
    let visor_mat = StandardMaterial::obsidian()
        .with_roughness(0.08)
        .with_clearcoat(0.9, 0.05);

    let specs: [(HumanoidRagdollBone, f32, f32, bool); 14] = [
        (HumanoidRagdollBone::Pelvis, 0.095, 0.075, false),
        (HumanoidRagdollBone::Torso, 0.095, 0.060, true),
        (HumanoidRagdollBone::Chest, 0.115, 0.080, false),
        (HumanoidRagdollBone::Head, 0.095, 0.035, false),
        (HumanoidRagdollBone::UpperArmL, 0.048, 0.090, false),
        (HumanoidRagdollBone::LowerArmL, 0.042, 0.085, true),
        (HumanoidRagdollBone::UpperArmR, 0.048, 0.090, false),
        (HumanoidRagdollBone::LowerArmR, 0.042, 0.085, true),
        (HumanoidRagdollBone::UpperLegL, 0.068, 0.135, false),
        (HumanoidRagdollBone::LowerLegL, 0.054, 0.145, true),
        (HumanoidRagdollBone::FootL, 0.048, 0.075, false),
        (HumanoidRagdollBone::UpperLegR, 0.068, 0.135, false),
        (HumanoidRagdollBone::LowerLegR, 0.054, 0.145, true),
        (HumanoidRagdollBone::FootR, 0.048, 0.075, false),
    ];

    for (slot, radius, half_height, dark_segment) in specs {
        let idx = slot.index();
        let mat = if dark_segment {
            slate_suit
        } else {
            ivory_armor
        };
        let node = scene.add(
            Mesh::new(CapsuleGeometry::new(radius, 2.0 * half_height, 10, 24), mat)
                .with_name(slot.name())
                .with_position(root_pos),
        );
        builder.set_bone_scene_node(idx, node);

        match slot {
            HumanoidRagdollBone::Head => {
                scene.add_mesh_to(
                    node,
                    Mesh::new(BoxGeometry::new(0.155, 0.052, 0.08), visor_mat)
                        .with_xyz(0.0, 0.015, 0.068),
                );
                scene.add_mesh_to(
                    node,
                    Mesh::new(SphereGeometry::new(0.046, 18), gold_joint).with_xyz(0.0, -0.11, 0.0),
                );
            }
            HumanoidRagdollBone::Chest => {
                scene.add_mesh_to(
                    node,
                    Mesh::new(BoxGeometry::new(0.15, 0.09, 0.04), gold_joint)
                        .with_xyz(0.0, 0.03, 0.105),
                );
                for side in [-1.0_f32, 1.0_f32] {
                    scene.add_mesh_to(
                        node,
                        Mesh::new(SphereGeometry::new(0.056, 20), gold_joint).with_xyz(
                            side * 0.195,
                            0.08,
                            -0.003,
                        ),
                    );
                }
            }
            HumanoidRagdollBone::Pelvis => {
                scene.add_mesh_to(
                    node,
                    Mesh::new(SphereGeometry::new(0.054, 18), gold_joint).with_xyz(0.10, 0.0, 0.0),
                );
            }
            HumanoidRagdollBone::LowerArmL | HumanoidRagdollBone::LowerArmR => {
                scene.add_mesh_to(
                    node,
                    Mesh::new(SphereGeometry::new(0.048, 18), gold_joint).with_xyz(0.0, 0.125, 0.0),
                );
            }
            HumanoidRagdollBone::LowerLegL | HumanoidRagdollBone::LowerLegR => {
                scene.add_mesh_to(
                    node,
                    Mesh::new(SphereGeometry::new(0.060, 18), gold_joint).with_xyz(0.0, 0.195, 0.0),
                );
                scene.add_mesh_to(
                    node,
                    Mesh::new(SphereGeometry::new(0.050, 16), gold_joint)
                        .with_xyz(0.0, -0.195, 0.0),
                );
            }
            _ => {}
        }
    }
}

pub(super) fn initial_sphere_states() -> [(Vec3, Vec3); SPHERE_POOL_LEN] {
    [
        (
            Vec3::new(0.84, DAIS_TOP_Y + 1.38, 0.44),
            Vec3::new(-7.4, 0.45, -3.8),
        ),
        (Vec3::new(1.52, 1.44, 0.80), Vec3::new(-4.0, 0.68, -2.0)),
        (Vec3::new(-1.76, 0.66, -0.26), Vec3::new(0.8, 0.0, 0.3)),
        (Vec3::new(1.68, 0.58, -0.72), Vec3::new(-0.5, 0.0, 0.4)),
        (Vec3::new(-2.08, 0.92, -1.30), Vec3::new(0.6, 0.0, 0.5)),
        (Vec3::new(-1.22, 1.18, -2.10), Vec3::new(0.3, 0.0, 0.9)),
    ]
}

pub(super) fn spawn_sphere_pool(
    scene: &mut Scene,
    world: &mut PhysicsWorld,
) -> [RigidBodyId; SPHERE_POOL_LEN] {
    let amber = StandardMaterial::amber_core().with_clearcoat(0.65, 0.10);
    let cobalt = StandardMaterial::from_hex(0x38bdf8)
        .with_metallic(0.28)
        .with_roughness(0.16)
        .with_clearcoat(0.80, 0.08);
    let copper = StandardMaterial::copper().with_roughness(0.20);

    let initial = initial_sphere_states();
    let placeholder = {
        let mut tmp = PhysicsWorld::new();
        tmp.add_body(RigidBody::fixed(PhysicsShape::sphere(0.01)))
    };
    let mut ids = [placeholder; SPHERE_POOL_LEN];
    for (i, &(pos, vel)) in initial.iter().enumerate() {
        let mat = match i % 3 {
            0 => amber,
            1 => cobalt,
            _ => copper,
        };
        let node = scene.add(
            Mesh::new(SphereGeometry::new(SPHERE_RADIUS, 32), mat)
                .with_name("BallisticSphere")
                .with_position(pos),
        );
        ids[i] = world.add_body(
            RigidBody::dynamic(PhysicsShape::sphere(SPHERE_RADIUS), SPHERE_MASS)
                .with_position(pos)
                .with_velocity(vel)
                .with_angular_velocity(Vec3::new(1.2, (i as f32 * TAU / 6.0).cos() * 2.0, -1.6))
                .with_restitution(0.45)
                .with_friction(0.55)
                .with_ccd(true)
                .with_scene_node(node),
        );
    }
    ids
}
