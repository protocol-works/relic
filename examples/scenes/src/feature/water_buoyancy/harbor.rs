//! Architectural stone harbor basin, drop-weight timber crane, multi-part mahogany skiff,
//! iron-banded oak cargo crates, and brass-hooped barrels for [`super::WaterBuoyancyHarbor`].

use std::f32::consts::FRAC_PI_2;

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    BoxGeometry, CylinderGeometry, Mesh, NodeId, PointLight, Scene, SphereGeometry,
    StandardMaterial, Texture2D, TorusGeometry, Transform,
};
use relic_physics::{BuoyantBody, PhysicsShape, PhysicsWorld, RigidBody, RigidBodyId};

pub(super) const BASIN_W: f32 = 10.8;
pub(super) const BASIN_D: f32 = 8.4;
pub(super) const WATER_LEVEL: f32 = 0.0;
pub(super) const DROP_CRATE_POOL_LEN: usize = 3;
pub(super) const CRANE_HOOK_XZ: (f32, f32) = (1.25, -0.95);
pub(super) const CRANE_DROP_Y: f32 = 2.45;

/// Spawned rigid bodies and animated crane nodes inside the harbor basin.
#[derive(Clone, Debug)]
pub(super) struct HarborRig {
    pub(super) skiff_body: RigidBodyId,
    pub(super) resident_crates: [RigidBodyId; 3],
    pub(super) barrels: [RigidBodyId; 3],
    pub(super) drop_crates: [RigidBodyId; DROP_CRATE_POOL_LEN],
    pub(super) buoyant_bodies: Vec<BuoyantBody>,
    pub(super) crane_hook_node: NodeId,
    pub(super) crane_cable_node: NodeId,
}

/// Initial poses `(position, yaw_rad)` for the 3 resident cargo crates.
pub(super) const RESIDENT_CRATE_SPAWNS: [(Vec3, f32, f32, f32); 3] = [
    // (pos, half_extent, density_kg_m3, yaw)
    (Vec3::new(-2.95, 0.14, -1.65), 0.34, 340.0, 0.28),
    (Vec3::new(0.15, 0.02, 1.55), 0.38, 540.0, -0.42),
    (Vec3::new(2.75, -0.08, 1.10), 0.36, 740.0, 0.61),
];

/// Initial poses `(position, yaw_rad, density_kg_m3)` for the 3 brass-hooped barrels.
pub(super) const BARREL_SPAWNS: [(Vec3, f32, f32); 3] = [
    (Vec3::new(-0.35, 0.06, -2.05), 0.52, 430.0),
    (Vec3::new(-3.15, 0.04, 1.45), -0.35, 510.0),
    (Vec3::new(2.65, 0.05, -2.25), 0.95, 470.0),
];

/// Initial positions for the 3 pooled drop-crates (`#0` starts suspended beneath the crane hook!).
pub(super) fn initial_drop_crate_states() -> [(Vec3, Vec3); DROP_CRATE_POOL_LEN] {
    [
        (
            Vec3::new(CRANE_HOOK_XZ.0, 2.02, CRANE_HOOK_XZ.1),
            Vec3::new(0.0, -0.35, 0.0),
        ),
        // Parked dry cargo crates on the North-East quay pier ready to be hoisted next.
        (Vec3::new(3.95, 1.16, -4.85), Vec3::ZERO),
        (Vec3::new(4.78, 1.16, -4.85), Vec3::ZERO),
    ]
}

/// Populates the stone harbor architecture, static basin colliders, drop-weight crane,
/// mahogany skiff, oak cargo crates, and brass-hooped barrels.
pub(super) fn build_harbor_world(scene: &mut Scene, world: &mut PhysicsWorld) -> HarborRig {
    let tile_tex = scene.add_texture(Texture2D::checkerboard(256, 8, 0xd8ccb4, 0xb7a689));
    let stone_tex = scene.add_texture(Texture2D::checkerboard(256, 4, 0xc8bca6, 0xafa189));
    let plank_tex = scene.add_texture(Texture2D::checkerboard(128, 8, 0x9c6b3e, 0x7f532c));
    let bumps_tex = scene.add_texture(Texture2D::normal_wave(128, 5.0, 0.35));

    let basin_bed_mat = StandardMaterial::dielectric_hex(0xe4d9c3, 0.84)
        .with_albedo_map(tile_tex)
        .with_uv_scale(7.0, 5.5);
    let quay_stone_mat = StandardMaterial::dielectric_hex(0xd2c6b0, 0.78)
        .with_albedo_map(stone_tex)
        .with_normal_map(bumps_tex)
        .with_uv_scale(4.5, 2.0);
    let wet_stone_mat = StandardMaterial::dielectric_hex(0x837866, 0.52)
        .with_albedo_map(stone_tex)
        .with_wetness(0.58)
        .with_uv_scale(3.0, 1.5);
    let coping_mat = StandardMaterial::dielectric_hex(0xc4b69e, 0.72)
        .with_albedo_map(stone_tex)
        .with_normal_map(bumps_tex)
        .with_uv_scale(5.5, 1.6);
    let iron_mat = StandardMaterial::new([0.10, 0.11, 0.13], 0.86, 0.38);
    let brass_mat = StandardMaterial::gold().with_roughness(0.22);
    let timber_mat = StandardMaterial::dielectric_hex(0x6e4726, 0.76)
        .with_albedo_map(plank_tex)
        .with_uv_scale(2.0, 1.0);

    // 1. Tiled sandstone harbor bed (`y = -1.65`) & stepped shallow shoals for Beer-Lambert depth contrast.
    scene.add(
        Mesh::new(
            BoxGeometry::new(BASIN_W + 1.2, 0.36, BASIN_D + 1.2),
            basin_bed_mat,
        )
        .with_name("HarborBed")
        .with_xyz(0.0, -1.83, 0.0),
    );
    scene.add(
        Mesh::new(BoxGeometry::new(2.35, 0.82, BASIN_D - 0.6), basin_bed_mat)
            .with_name("WestShallowShoal")
            .with_xyz(-BASIN_W * 0.5 + 1.18, -1.24, 0.15),
    );
    scene.add(
        Mesh::new(BoxGeometry::new(3.4, 0.92, 2.3), basin_bed_mat)
            .with_name("CranePierFooting")
            .with_xyz(2.15, -1.19, -BASIN_D * 0.5 + 1.15),
    );

    // Static physics colliders containing all floating bodies inside the stone harbor basin.
    world.add_body(
        RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(8.0, 0.30, 7.0)))
            .with_xyz(0.0, -1.95, 0.0),
    );
    let wall_h_half = 2.4;
    let wall_t_half = 0.45;
    for (wx, wz, hx, hz) in [
        (
            0.0,
            -BASIN_D * 0.5 - wall_t_half + 0.08,
            BASIN_W * 0.5 + 0.6,
            wall_t_half,
        ),
        (
            0.0,
            BASIN_D * 0.5 + wall_t_half - 0.08,
            BASIN_W * 0.5 + 0.6,
            wall_t_half,
        ),
        (
            -BASIN_W * 0.5 - wall_t_half + 0.08,
            0.0,
            wall_t_half,
            BASIN_D * 0.5 + 0.6,
        ),
        (
            BASIN_W * 0.5 + wall_t_half - 0.08,
            0.0,
            wall_t_half,
            BASIN_D * 0.5 + 0.6,
        ),
    ] {
        world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(hx, wall_h_half, hz)))
                .with_xyz(wx, 0.2, wz),
        );
    }
    // Quay cargo staging platform collider for parked reserve crates.
    world.add_body(
        RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(2.2, 0.42, 1.4)))
            .with_xyz(4.35, 0.40, -4.85),
    );

    // 2. Surrounding Stone Quay Walls, Waterline Wet Skirt, Stone Steps & Mooring Bollards.
    // North Harbor Pier (`z < -4.2`).
    scene.add(
        Mesh::new(BoxGeometry::new(BASIN_W + 4.8, 2.52, 2.8), quay_stone_mat)
            .with_name("NorthQuayWall")
            .with_xyz(0.0, -0.44, -BASIN_D * 0.5 - 1.40),
    );
    scene.add(
        Mesh::new(BoxGeometry::new(BASIN_W + 4.9, 0.42, 0.16), wet_stone_mat)
            .with_name("NorthWaterlineBand")
            .with_xyz(0.0, 0.04, -BASIN_D * 0.5 - 0.01),
    );
    scene.add(
        Mesh::new(BoxGeometry::new(BASIN_W + 5.0, 0.14, 2.92), coping_mat)
            .with_name("NorthQuayCoping")
            .with_xyz(0.0, 0.85, -BASIN_D * 0.5 - 1.40),
    );

    // West Quay Wall & Descending Harbor Stairs (`x < -5.4`).
    scene.add(
        Mesh::new(BoxGeometry::new(2.4, 2.40, BASIN_D + 0.8), quay_stone_mat)
            .with_name("WestQuayWall")
            .with_xyz(-BASIN_W * 0.5 - 1.20, -0.50, 0.0),
    );
    scene.add(
        Mesh::new(BoxGeometry::new(2.52, 0.14, BASIN_D + 0.9), coping_mat)
            .with_name("WestQuayCoping")
            .with_xyz(-BASIN_W * 0.5 - 1.20, 0.74, 0.0),
    );
    for step_idx in 0..4 {
        let sy = 0.48 - (step_idx as f32) * 0.24;
        let sx = -BASIN_W * 0.5 + 0.24 + (step_idx as f32) * 0.32;
        scene.add(
            Mesh::new(BoxGeometry::new(0.36, 0.22, 1.85), wet_stone_mat)
                .with_name(format!("HarborStep{step_idx}"))
                .with_xyz(sx, sy, -1.75),
        );
    }

    // East Sluice Quay Wall (`x > +5.4`) with dark-iron wave-gate frame motivating `Send Wave`.
    scene.add(
        Mesh::new(BoxGeometry::new(2.4, 2.40, BASIN_D + 0.8), quay_stone_mat)
            .with_name("EastQuayWall")
            .with_xyz(BASIN_W * 0.5 + 1.20, -0.50, 0.0),
    );
    scene.add(
        Mesh::new(BoxGeometry::new(2.52, 0.14, BASIN_D + 0.9), coping_mat)
            .with_name("EastQuayCoping")
            .with_xyz(BASIN_W * 0.5 + 1.20, 0.74, 0.0),
    );
    scene.add(
        Mesh::new(BoxGeometry::new(0.24, 1.15, 2.55), iron_mat)
            .with_name("EastWaveSluiceGate")
            .with_xyz(BASIN_W * 0.5 - 0.02, 0.12, 0.10),
    );

    // Low foreground South Breakwater Curb (`y_top = +0.20`) framing the water without blocking camera.
    scene.add(
        Mesh::new(BoxGeometry::new(BASIN_W + 4.9, 1.95, 0.75), wet_stone_mat)
            .with_name("SouthBreakwaterCurb")
            .with_xyz(0.0, -0.78, BASIN_D * 0.5 + 0.38),
    );
    scene.add(
        Mesh::new(BoxGeometry::new(BASIN_W + 5.0, 0.09, 0.84), coping_mat)
            .with_name("SouthBreakwaterCap")
            .with_xyz(0.0, 0.21, BASIN_D * 0.5 + 0.38),
    );

    // Cast-iron & brass mooring bollards + coiled rope rings along the North & West quays.
    let rope_mat = StandardMaterial::dielectric_hex(0xc6a36e, 0.88);
    for (i, (bx, by, bz)) in [
        (-4.1, 0.92, -4.48),
        (-1.4, 0.92, -4.48),
        (0.8, 0.92, -4.48),
        (-5.68, 0.81, -0.35),
        (-5.68, 0.81, 2.35),
    ]
    .into_iter()
    .enumerate()
    {
        scene.add(
            Mesh::new(CylinderGeometry::new(0.11, 0.14, 0.38, 16), iron_mat)
                .with_name(format!("BollardPost{i}"))
                .with_xyz(bx, by + 0.14, bz),
        );
        scene.add(
            Mesh::new(SphereGeometry::new(0.125, 16), brass_mat)
                .with_name(format!("BollardCap{i}"))
                .with_xyz(bx, by + 0.34, bz),
        );
        scene.add(
            Mesh::new(TorusGeometry::new(0.19, 0.036, 12, 24), rope_mat)
                .with_name(format!("MooringRope{i}"))
                .with_xyz(bx, by + 0.04, bz)
                .with_rotation(Quat::from_rotation_x(FRAC_PI_2)),
        );
    }

    // Warm harbor beacon lantern on the North-West pier corner.
    let lantern_pos = Vec3::new(-4.85, 0.92, -4.65);
    scene.add(
        Mesh::new(CylinderGeometry::new(0.055, 0.08, 1.55, 12), iron_mat)
            .with_name("HarborLanternPost")
            .with_position(lantern_pos + Vec3::Y * 0.77),
    );
    scene.add(
        Mesh::new(
            SphereGeometry::new(0.16, 18),
            StandardMaterial::from_hex(0xffcf70)
                .with_roughness(0.18)
                .with_emissive(2.4),
        )
        .with_name("HarborLanternGlobe")
        .with_position(lantern_pos + Vec3::Y * 1.62)
        .with_cast_shadow(false),
    );
    scene.add_point_light(PointLight::new(
        lantern_pos + Vec3::Y * 1.65,
        0xffbe6b,
        3.4,
        10.5,
    ));

    // 3. Drop-Weight Timber & Wrought-Iron Harbor Crane overhanging `CRANE_HOOK_XZ`.
    let (crane_hook_node, crane_cable_node) =
        build_drop_weight_crane(scene, timber_mat, iron_mat, brass_mat);

    // 4. Multi-part Wooden Harbor Skiff (`skiff_body`) + BuoyantBody::boat_hull.
    let mut buoyant_bodies = Vec::with_capacity(1 + 3 + 3 + DROP_CRATE_POOL_LEN);
    let (skiff_body, skiff_buoy) = build_wooden_skiff(scene, world, plank_tex, brass_mat);
    buoyant_bodies.push(skiff_buoy);

    // 5. Three Resident Floating Oak Cargo Crates at distinct densities (showing Archimedes draft).
    let mut resident_ids = [RigidBodyId::from_raw_test_placeholder(); 3];
    for (i, &(pos, half_ext, density, yaw)) in RESIDENT_CRATE_SPAWNS.iter().enumerate() {
        let (cid, buoy) = spawn_oak_crate(
            scene,
            world,
            &format!("HarborCrate{i}"),
            pos,
            Quat::from_rotation_y(yaw),
            Vec3::ZERO,
            half_ext,
            density,
            plank_tex,
            iron_mat,
        );
        resident_ids[i] = cid;
        buoyant_bodies.push(buoy);
    }

    // 6. Three Brass-Hooped Harbor Barrels.
    let mut barrel_ids = [RigidBodyId::from_raw_test_placeholder(); 3];
    for (i, &(pos, yaw, density)) in BARREL_SPAWNS.iter().enumerate() {
        let (bid, buoy) =
            spawn_brass_barrel(scene, world, i, pos, yaw, density, plank_tex, brass_mat);
        barrel_ids[i] = bid;
        buoyant_bodies.push(buoy);
    }

    // 7. Three Pooled Drop-Crates (`#0` mid-drop beneath crane hook at `t = 0.0`!).
    let drop_states = initial_drop_crate_states();
    let mut drop_ids = [RigidBodyId::from_raw_test_placeholder(); DROP_CRATE_POOL_LEN];
    for (i, &(pos, vel)) in drop_states.iter().enumerate() {
        let (did, buoy) = spawn_oak_crate(
            scene,
            world,
            &format!("CraneDropCrate{i}"),
            pos,
            Quat::from_rotation_y(0.18 * (i as f32 + 1.0)),
            vel,
            0.35,
            560.0,
            plank_tex,
            iron_mat,
        );
        drop_ids[i] = did;
        buoyant_bodies.push(buoy);
    }

    HarborRig {
        skiff_body,
        resident_crates: resident_ids,
        barrels: barrel_ids,
        drop_crates: drop_ids,
        buoyant_bodies,
        crane_hook_node,
        crane_cable_node,
    }
}

trait PlaceholderId {
    fn from_raw_test_placeholder() -> Self;
}

impl PlaceholderId for RigidBodyId {
    fn from_raw_test_placeholder() -> Self {
        let mut tmp = PhysicsWorld::new();
        tmp.add_body(RigidBody::fixed(PhysicsShape::sphere(0.05)))
    }
}

fn build_drop_weight_crane(
    scene: &mut Scene,
    timber_mat: StandardMaterial,
    iron_mat: StandardMaterial,
    brass_mat: StandardMaterial,
) -> (NodeId, NodeId) {
    let base = Vec3::new(2.55, 0.92, -4.65);
    let jib_tip = Vec3::new(CRANE_HOOK_XZ.0, 3.38, CRANE_HOOK_XZ.1);

    // Turntable base & iron counterweight box.
    scene.add(
        Mesh::new(CylinderGeometry::new(0.55, 0.65, 0.34, 20), iron_mat)
            .with_name("CraneTurntable")
            .with_position(base + Vec3::Y * 0.17),
    );
    scene.add(
        Mesh::new(BoxGeometry::new(0.82, 0.58, 0.95), iron_mat)
            .with_name("CraneCounterweight")
            .with_position(base + Vec3::new(0.42, 0.62, -0.68)),
    );

    // Vertical king-post mast.
    let mast_top = base + Vec3::Y * 2.85;
    scene.add(
        Mesh::new(BoxGeometry::new(0.28, 2.85, 0.28), timber_mat)
            .with_name("CraneKingPost")
            .with_position(base + Vec3::Y * 1.42),
    );

    // Angled timber jib boom from `base + (0, 0.55, 0)` out to `jib_tip`.
    let boom_start = base + Vec3::Y * 0.55;
    let boom_vec = jib_tip - boom_start;
    let boom_len = boom_vec.length();
    let boom_rot = Quat::from_rotation_arc(Vec3::Y, boom_vec / boom_len);
    scene.add(
        Mesh::new(BoxGeometry::new(0.22, boom_len, 0.22), timber_mat)
            .with_name("CraneJibBoom")
            .with_transform(
                Transform::from_translation((boom_start + jib_tip) * 0.5).with_rotation(boom_rot),
            ),
    );

    // Tension iron tie-rod from mast top to jib tip.
    let tie_vec = jib_tip - mast_top;
    let tie_len = tie_vec.length();
    let tie_rot = Quat::from_rotation_arc(Vec3::Y, tie_vec / tie_len);
    scene.add(
        Mesh::new(CylinderGeometry::uniform(0.032, tie_len, 10), iron_mat)
            .with_name("CraneTieRod")
            .with_transform(
                Transform::from_translation((mast_top + jib_tip) * 0.5).with_rotation(tie_rot),
            ),
    );

    // Brass pulley sheave wheel at jib tip.
    scene.add(
        Mesh::new(CylinderGeometry::uniform(0.22, 0.09, 20), brass_mat)
            .with_name("CranePulleySheave")
            .with_position(jib_tip)
            .with_rotation(Quat::from_rotation_z(FRAC_PI_2)),
    );

    // Hoist cable & hook block suspended beneath `jib_tip`.
    let cable_node = scene.add(
        Mesh::new(CylinderGeometry::uniform(0.022, 1.0, 10), iron_mat)
            .with_name("CraneHoistCable")
            .with_xyz(jib_tip.x, jib_tip.y - 0.55, jib_tip.z),
    );
    let hook_group = scene.add_group(
        "CraneHookGroup",
        Transform::from_xyz(jib_tip.x, CRANE_DROP_Y + 0.42, jib_tip.z),
    );
    scene.add_mesh_to(
        hook_group,
        Mesh::new(BoxGeometry::new(0.24, 0.20, 0.18), brass_mat).with_name("CraneHookBlock"),
    );
    scene.add_mesh_to(
        hook_group,
        Mesh::new(TorusGeometry::new(0.11, 0.028, 10, 20), iron_mat)
            .with_name("CraneHookRing")
            .with_xyz(0.0, -0.16, 0.0),
    );

    (hook_group, cable_node)
}

fn build_wooden_skiff(
    scene: &mut Scene,
    world: &mut PhysicsWorld,
    plank_tex: relic_core::TextureId,
    brass_mat: StandardMaterial,
) -> (RigidBodyId, BuoyantBody) {
    let skiff_pos = Vec3::new(-1.55, 0.05, 0.18);
    let skiff_rot = Quat::from_rotation_y(0.42);
    let hull_he = Vec3::new(0.58, 0.24, 1.32);

    let hull_wood = StandardMaterial::dielectric_hex(0x8e4c28, 0.58)
        .with_albedo_map(plank_tex)
        .with_clearcoat(0.35, 0.18)
        .with_uv_scale(2.5, 1.2);
    let deck_cedar = StandardMaterial::dielectric_hex(0xc9965b, 0.66)
        .with_albedo_map(plank_tex)
        .with_uv_scale(3.0, 2.0);
    let trim_cream = StandardMaterial::dielectric_hex(0xf0eadc, 0.52);
    let keel_navy = StandardMaterial::dielectric_hex(0x1f3f5b, 0.55);

    let skiff_group = scene.add_group(
        "HarborSkiff",
        Transform::from_translation(skiff_pos).with_rotation(skiff_rot),
    );

    // Keel & bilge bottom hull + underwater antifouling navy strake.
    scene.add_mesh_to(
        skiff_group,
        Mesh::new(BoxGeometry::new(0.92, 0.14, 2.18), keel_navy)
            .with_name("SkiffBilgeBottom")
            .with_xyz(0.0, -0.16, 0.05),
    );
    scene.add_mesh_to(
        skiff_group,
        Mesh::new(BoxGeometry::new(1.06, 0.06, 2.04), deck_cedar)
            .with_name("SkiffFloorboards")
            .with_xyz(0.0, -0.07, 0.05),
    );

    // Flared port & starboard mahogany hull sides + white rub-rail gunwales.
    for (side_name, sx, tilt_z) in [
        ("Port", -1.0_f32, 0.22_f32),
        ("Starboard", 1.0_f32, -0.22_f32),
    ] {
        scene.add_mesh_to(
            skiff_group,
            Mesh::new(BoxGeometry::new(0.09, 0.36, 2.16), hull_wood)
                .with_name(format!("SkiffSide{side_name}"))
                .with_transform(
                    Transform::from_xyz(sx * 0.52, 0.04, 0.06)
                        .with_rotation(Quat::from_rotation_z(tilt_z)),
                ),
        );
        scene.add_mesh_to(
            skiff_group,
            Mesh::new(BoxGeometry::new(0.08, 0.065, 2.22), trim_cream)
                .with_name(format!("SkiffGunwale{side_name}"))
                .with_xyz(sx * 0.57, 0.22, 0.05),
        );
        // Brass oarlock pins & stowed wooden oars.
        scene.add_mesh_to(
            skiff_group,
            Mesh::new(CylinderGeometry::uniform(0.025, 0.09, 10), brass_mat)
                .with_name(format!("SkiffOarlock{side_name}"))
                .with_xyz(sx * 0.57, 0.27, 0.02),
        );
        scene.add_mesh_to(
            skiff_group,
            Mesh::new(CylinderGeometry::uniform(0.026, 1.85, 10), deck_cedar)
                .with_name(format!("SkiffOarShaft{side_name}"))
                .with_transform(
                    Transform::from_xyz(sx * 0.44, 0.19, 0.12)
                        .with_rotation(Quat::from_rotation_x(FRAC_PI_2)),
                ),
        );
    }

    // Pointed angled bow prow (`-Z` forward) & stern transom (`+Z` aft).
    for (bow_name, sx, yaw) in [
        ("BowPort", -0.26_f32, -0.46_f32),
        ("BowStbd", 0.26_f32, 0.46_f32),
    ] {
        scene.add_mesh_to(
            skiff_group,
            Mesh::new(BoxGeometry::new(0.09, 0.36, 0.72), hull_wood)
                .with_name(bow_name)
                .with_transform(
                    Transform::from_xyz(sx, 0.05, -1.16).with_rotation(Quat::from_rotation_y(yaw)),
                ),
        );
    }
    scene.add_mesh_to(
        skiff_group,
        Mesh::new(BoxGeometry::new(0.11, 0.46, 0.14), trim_cream)
            .with_name("SkiffBowStemPost")
            .with_xyz(0.0, 0.12, -1.44),
    );
    scene.add_mesh_to(
        skiff_group,
        Mesh::new(BoxGeometry::new(1.06, 0.36, 0.10), hull_wood)
            .with_name("SkiffSternTransom")
            .with_xyz(0.0, 0.05, 1.14),
    );

    // Three cedar rower thwarts (benches).
    for (t_name, tz, tw) in [
        ("BowThwart", -0.72, 0.76),
        ("MidThwart", 0.02, 1.04),
        ("SternThwart", 0.78, 1.02),
    ] {
        scene.add_mesh_to(
            skiff_group,
            Mesh::new(BoxGeometry::new(tw, 0.055, 0.26), deck_cedar)
                .with_name(t_name)
                .with_xyz(0.0, 0.12, tz),
        );
    }

    let shape = PhysicsShape::box_shape(hull_he);
    let displaced_vol = shape.volume();
    let mass = displaced_vol * 410.0; // ~41% draft in 1000 kg/m^3 water
    let body_id = world.add_body(
        RigidBody::dynamic(shape, mass)
            .with_position(skiff_pos)
            .with_rotation(skiff_rot)
            .with_damping(0.18, 0.24)
            .with_scene_node(skiff_group),
    );
    let buoy = BuoyantBody::boat_hull(body_id, hull_he, displaced_vol);
    (body_id, buoy)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper assembling paired multi-mesh crate group and rigid body"
)]
fn spawn_oak_crate(
    scene: &mut Scene,
    world: &mut PhysicsWorld,
    name: &str,
    pos: Vec3,
    rot: Quat,
    vel: Vec3,
    half_ext: f32,
    density: f32,
    plank_tex: relic_core::TextureId,
    iron_mat: StandardMaterial,
) -> (RigidBodyId, BuoyantBody) {
    let size = half_ext * 2.0;
    let wood_hex = if density < 420.0 {
        0xd4a46a
    } else if density < 620.0 {
        0xa97240
    } else {
        0x784c28
    };
    let crate_wood = StandardMaterial::dielectric_hex(wood_hex, 0.70)
        .with_albedo_map(plank_tex)
        .with_uv_scale(1.5, 1.5);

    let group = scene.add_group(name, Transform::from_translation(pos).with_rotation(rot));
    scene.add_mesh_to(
        group,
        Mesh::new(BoxGeometry::cube(size * 0.96), crate_wood).with_name(format!("{name}Core")),
    );
    // Wrought-iron perimeter bands so 3D pitch & roll angles read sharply in screenshots.
    for (b_idx, b_scale) in [
        Vec3::new(size * 1.01, size * 0.13, size * 1.01),
        Vec3::new(size * 0.13, size * 1.01, size * 1.01),
    ]
    .into_iter()
    .enumerate()
    {
        scene.add_mesh_to(
            group,
            Mesh::new(BoxGeometry::new(b_scale.x, b_scale.y, b_scale.z), iron_mat)
                .with_name(format!("{name}Band{b_idx}")),
        );
    }

    let shape = PhysicsShape::cube(half_ext);
    let body_id = world.add_body(
        RigidBody::dynamic_with_density(shape.clone(), density)
            .with_position(pos)
            .with_rotation(rot)
            .with_velocity(vel)
            .with_damping(0.16, 0.22)
            .with_scene_node(group),
    );
    let buoy = BuoyantBody::from_shape(body_id, &shape).with_ballast_offset(Vec3::new(
        0.0,
        -half_ext * 0.18,
        0.0,
    ));
    (body_id, buoy)
}

fn spawn_brass_barrel(
    scene: &mut Scene,
    world: &mut PhysicsWorld,
    idx: usize,
    pos: Vec3,
    yaw: f32,
    density: f32,
    plank_tex: relic_core::TextureId,
    brass_mat: StandardMaterial,
) -> (RigidBodyId, BuoyantBody) {
    let r = 0.25;
    let half_h = 0.14;
    let barrel_h = (half_h + r * 0.65) * 2.0;
    // Barrels float naturally on their side (`90 deg` Z roll) with gleaming brass hoops!
    let rot = Quat::from_rotation_y(yaw) * Quat::from_rotation_z(FRAC_PI_2);
    let stave_mat = StandardMaterial::dielectric_hex(0x88512a, 0.62)
        .with_albedo_map(plank_tex)
        .with_uv_scale(2.0, 1.0);

    let group = scene.add_group(
        format!("BrassBarrel{idx}"),
        Transform::from_translation(pos).with_rotation(rot),
    );
    scene.add_mesh_to(
        group,
        Mesh::new(CylinderGeometry::uniform(r, barrel_h, 20), stave_mat)
            .with_name(format!("BrassBarrelStaves{idx}")),
    );
    for (hi, hy) in [-barrel_h * 0.36, 0.0, barrel_h * 0.36]
        .into_iter()
        .enumerate()
    {
        scene.add_mesh_to(
            group,
            Mesh::new(CylinderGeometry::uniform(r * 1.035, 0.045, 20), brass_mat)
                .with_name(format!("BrassBarrelHoop{idx}_{hi}"))
                .with_xyz(0.0, hy, 0.0),
        );
    }

    let shape = PhysicsShape::capsule(r, half_h);
    let body_id = world.add_body(
        RigidBody::dynamic_with_density(shape.clone(), density)
            .with_position(pos)
            .with_rotation(rot)
            .with_damping(0.18, 0.26)
            .with_scene_node(group),
    );
    let buoy = BuoyantBody::from_shape(body_id, &shape);
    (body_id, buoy)
}
