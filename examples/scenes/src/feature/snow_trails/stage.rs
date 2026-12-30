//! Architectural stage, golden-hour alpine sky, corner lanterns, snow-dusted pines, distant
//! mountain peaks, and dynamic roller/sled hierarchy for [`super::SnowTrailsCourtyard`].

use std::f32::consts::PI;

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, AtmosphereConfig, BoxGeometry, ConeGeometry, CylinderGeometry, DirectionalLight,
    Fog, Group, HemisphereLight, Mesh, NodeId, PlaneGeometry, PointLight, Scene, SphereGeometry,
    StandardMaterial, TextureId, TorusGeometry, Transform,
};

use super::assets::shared_alpine_textures;
use super::{
    BACKGROUND_HEX, CLICK_ROLLER_RADIUS, ROLLER_A_RADIUS, ROLLER_B_RADIUS, SLED_RUNNER_HALF_GAUGE,
    SLED_RUNNER_HALF_LEN, SNOW_BASE_Y,
};

pub(super) struct BuiltStage {
    pub(super) scene: Scene,
    pub(super) roller_a_node: NodeId,
    pub(super) roller_b_node: NodeId,
    pub(super) click_roller_node: NodeId,
    pub(super) sled_group: Group,
    pub(super) sled_light_idx: usize,
    pub(super) snowflake_tex: TextureId,
}

pub(super) fn build_alpine_stage(roller_a_pos: Vec3, roller_b_pos: Vec3) -> BuiltStage {
    let tex = shared_alpine_textures();

    let sun_dir = Vec3::new(-0.78, 0.28, -0.56).normalize();
    let atmo = AtmosphereConfig::golden_hour()
        .with_turbidity(2.25)
        .with_rayleigh(1.42)
        .with_mie_coefficient(0.0038)
        .with_mie_directional_g(0.80)
        .with_exposure(0.68);

    let mut scene = Scene::new()
        .with_background(BACKGROUND_HEX)
        .with_ambient_light(AmbientLight::new(0x7ea9e0, 0.20))
        .with_hemisphere_light(HemisphereLight::new(0x7ab4f5, 0x263247, 0.54))
        .with_directional_light(
            DirectionalLight::new(sun_dir, 3.15)
                .with_color_hex(0xffcb85)
                .with_csm(3, 40.0)
                .with_cast_shadow(true),
        )
        .with_atmosphere(atmo)
        .with_fog(Fog::new(0x8aa7cc, 28.0, 96.0));
    scene.environment_intensity = 0.42;
    scene.studio_fill_intensity = 0.0;

    let granite_alb = scene.add_texture(tex.granite_albedo.clone());
    let granite_nrm = scene.add_texture(tex.granite_normal.clone());
    let bronze_alb = scene.add_texture(tex.bronze_albedo.clone());
    let bronze_nrm = scene.add_texture(tex.bronze_normal.clone());
    let timber_alb = scene.add_texture(tex.timber_albedo.clone());
    let timber_nrm = scene.add_texture(tex.timber_normal.clone());
    let snowflake_tex = scene.add_texture(tex.snowflake_sprite.clone());

    let granite_mat = StandardMaterial::default()
        .with_color_hex(0xb8c0cc)
        .with_albedo_map(granite_alb)
        .with_normal_map(granite_nrm)
        .with_normal_scale(0.95)
        .with_uv_scale(3.0, 1.4)
        .with_roughness(0.84)
        .with_metallic(0.03);

    let dark_curb_mat = StandardMaterial::default()
        .with_color_hex(0x7c8492)
        .with_albedo_map(granite_alb)
        .with_normal_map(granite_nrm)
        .with_normal_scale(0.85)
        .with_uv_scale(5.0, 2.0)
        .with_roughness(0.82)
        .with_metallic(0.04);

    let bronze_mat = StandardMaterial::default()
        .with_color_hex(0xe8c48e)
        .with_albedo_map(bronze_alb)
        .with_normal_map(bronze_nrm)
        .with_normal_scale(0.75)
        .with_roughness(0.28)
        .with_metallic(0.86);

    let copper_bronze_mat = StandardMaterial::default()
        .with_color_hex(0xd99b6c)
        .with_albedo_map(bronze_alb)
        .with_normal_map(bronze_nrm)
        .with_normal_scale(0.70)
        .with_roughness(0.25)
        .with_metallic(0.88);

    let timber_mat = StandardMaterial::default()
        .with_color_hex(0xb89674)
        .with_albedo_map(timber_alb)
        .with_normal_map(timber_nrm)
        .with_normal_scale(0.80)
        .with_uv_scale(2.0, 2.0)
        .with_roughness(0.82)
        .with_metallic(0.02);

    let forged_iron = StandardMaterial::default()
        .with_color_hex(0x282d35)
        .with_roughness(0.38)
        .with_metallic(0.88);

    let snow_cap_mat = StandardMaterial::default()
        .with_color_hex(0xf0f5fc)
        .with_roughness(0.50)
        .with_metallic(0.0);

    let pine_foliage_mat = StandardMaterial::default()
        .with_color_hex(0x1f382b)
        .with_roughness(0.88)
        .with_metallic(0.0);

    let lantern_glow_mat = StandardMaterial::default()
        .with_color_hex(0xffb45c)
        .with_emissive(3.8)
        .with_roughness(0.25);

    // Under-snow stone terrace foundation & outer snow apron.
    scene.add_mesh(
        Mesh::new(PlaneGeometry::new(26.0, 26.0), dark_curb_mat)
            .with_xyz(0.0, -0.02, 0.0)
            .with_pickable(false),
    );
    scene.add_mesh(
        Mesh::new(PlaneGeometry::new(160.0, 160.0), snow_cap_mat)
            .with_xyz(0.0, -0.35, 0.0)
            .with_pickable(false),
    );

    // Cut-granite courtyard perimeter curbs & low alpine parapet walls (`±8.15 m`).
    for &(x, z, w, h, d) in &[
        (-8.15, -0.10, 0.78, 0.88, 16.9),
        (8.15, -0.10, 0.78, 0.88, 16.9),
        (-5.30, -8.15, 6.45, 0.94, 0.82),
        (5.30, -8.15, 6.45, 0.94, 0.82),
        (0.0, 8.10, 17.1, 0.36, 0.68),
    ] {
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(w, h, d), granite_mat)
                .with_xyz(x, h * 0.5 - 0.02, z)
                .with_pickable(false),
        );
        if h > 0.6 {
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(w * 0.92, 0.13, d * 0.96), snow_cap_mat)
                    .with_xyz(x, h + 0.03, z)
                    .with_pickable(false),
            );
        }
    }

    // Rear Alpine Observatory Meridian Archway (`z = -8.15`) & brass celestial sighting rings.
    for &px in &[-2.05_f32, 2.05_f32] {
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(1.06, 2.35, 1.06), granite_mat)
                .with_xyz(px, 1.15, -8.15)
                .with_pickable(false),
        );
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(1.26, 0.22, 1.26), dark_curb_mat)
                .with_xyz(px, 2.43, -8.15)
                .with_pickable(false),
        );
    }
    let arch_r = 2.02_f32;
    for step in 0..13 {
        let theta = ((step as f32 + 0.5) / 13.0) * PI;
        let vx = -theta.cos() * arch_r;
        let vy = 2.46 + theta.sin() * arch_r;
        let is_keystone = step == 6;
        let (vw, vh, vd) = if is_keystone {
            (0.56, 0.68, 1.06)
        } else {
            (0.48, 0.54, 0.94)
        };
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(vw, vh, vd), dark_curb_mat)
                .with_xyz(vx, vy, -8.15)
                .with_rotation(Quat::from_rotation_z(PI * 0.5 - theta))
                .with_pickable(false),
        );
    }
    scene.add_mesh(
        Mesh::new(TorusGeometry::new(1.16, 0.055, 16, 48), bronze_mat)
            .with_xyz(0.0, 2.42, -8.15)
            .with_pickable(false),
    );
    scene.add_mesh(
        Mesh::new(TorusGeometry::new(0.82, 0.038, 14, 40), copper_bronze_mat)
            .with_xyz(0.0, 2.42, -8.15)
            .with_rotation(Quat::from_rotation_y(0.62) * Quat::from_rotation_x(0.35))
            .with_pickable(false),
    );

    // Four Carved Stone & Forged-Iron Corner Lanterns.
    for &(lx, lz) in &[
        (-7.25_f32, -6.85_f32),
        (7.25, -6.85),
        (-7.25, 4.45),
        (7.25, 4.45),
    ] {
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.74, 1.38, 0.74), granite_mat)
                .with_xyz(lx, 0.68, lz)
                .with_pickable(false),
        );
        scene.add_mesh(
            Mesh::new(CylinderGeometry::uniform(0.22, 0.44, 8), lantern_glow_mat)
                .with_xyz(lx, 1.60, lz)
                .with_pickable(false),
        );
        scene.add_mesh(
            Mesh::new(ConeGeometry::new(0.38, 0.30, 8), forged_iron)
                .with_xyz(lx, 1.96, lz)
                .with_pickable(false),
        );
        scene.add_point_light(PointLight::new(
            Vec3::new(lx * 0.88, 1.72, lz * 0.90),
            0xff9844,
            5.4,
            6.8,
        ));
    }

    // Snow-dusted alpine pines outside the terrace walls.
    for &(px, pz, scale) in &[
        (-9.6_f32, -6.4_f32, 1.12_f32),
        (-10.1, -1.8, 0.94),
        (-9.5, 3.2, 1.05),
        (9.6, -6.1, 1.08),
        (10.2, -1.2, 0.90),
        (9.7, 3.4, 1.02),
        (-5.4, -10.2, 1.24),
        (5.8, -10.5, 1.18),
    ] {
        scene.add_mesh(
            Mesh::new(
                CylinderGeometry::new(0.14 * scale, 0.22 * scale, 1.3 * scale, 10),
                timber_mat,
            )
            .with_xyz(px, 0.55 * scale, pz)
            .with_pickable(false),
        );
        for tier in 0..3 {
            let tf = tier as f32;
            let r = (1.32 - tf * 0.30) * scale;
            let h = (1.55 - tf * 0.22) * scale;
            let y = (1.55 + tf * 0.92) * scale;
            scene.add_mesh(
                Mesh::new(ConeGeometry::new(r, h, 12), pine_foliage_mat)
                    .with_xyz(px, y, pz)
                    .with_pickable(false),
            );
            scene.add_mesh(
                Mesh::new(ConeGeometry::new(r * 0.94, h * 0.42, 12), snow_cap_mat)
                    .with_xyz(px, y + h * 0.26, pz)
                    .with_pickable(false),
            );
        }
    }

    // Distant alpine ridge horizon silhouettes behind the observatory overlook.
    let mountain_mat = StandardMaterial::default()
        .with_color_hex(0xcfdcf0)
        .with_roughness(0.75);
    for &(mx, mz, mr, mh) in &[
        (-22.0_f32, -42.0_f32, 16.0_f32, 14.5_f32),
        (-5.5, -48.0, 19.5, 18.2),
        (14.0, -44.0, 17.5, 15.8),
        (31.0, -39.0, 15.0, 12.6),
    ] {
        scene.add_mesh(
            Mesh::new(ConeGeometry::new(mr, mh, 7), mountain_mat)
                .with_xyz(mx, mh * 0.45 - 2.2, mz)
                .with_rotation(Quat::from_rotation_y(mx * 0.13))
                .with_cast_shadow(false)
                .with_pickable(false),
        );
    }

    // Dynamic Carvers: Two Engraved Bronze Spheres + Click Drop-Roller + Articulated Sled.
    let roller_a_node = scene.add_mesh(
        Mesh::new(SphereGeometry::new(ROLLER_A_RADIUS, 36), bronze_mat)
            .with_name("BronzeRollerA")
            .with_xyz(
                roller_a_pos.x,
                SNOW_BASE_Y + ROLLER_A_RADIUS,
                roller_a_pos.z,
            ),
    );
    let roller_b_node = scene.add_mesh(
        Mesh::new(SphereGeometry::new(ROLLER_B_RADIUS, 32), copper_bronze_mat)
            .with_name("BronzeRollerB")
            .with_xyz(
                roller_b_pos.x,
                SNOW_BASE_Y + ROLLER_B_RADIUS,
                roller_b_pos.z,
            ),
    );
    let click_roller_node = scene.add_mesh(
        Mesh::new(SphereGeometry::new(CLICK_ROLLER_RADIUS, 32), bronze_mat)
            .with_name("InteractiveDropRoller"),
    );
    let _ = scene.set_visible(click_roller_node, false);

    // Articulated Twin-Runner Alpine Expedition Sled hierarchy.
    let sled_group = scene.add_group("AlpineExpeditionSled", Transform::IDENTITY);
    for &rx in &[-SLED_RUNNER_HALF_GAUGE, SLED_RUNNER_HALF_GAUGE] {
        scene.add_mesh_to(
            sled_group,
            Mesh::new(
                BoxGeometry::new(0.11, 0.06, SLED_RUNNER_HALF_LEN * 2.0),
                forged_iron,
            )
            .with_xyz(rx, 0.03, -0.05),
        );
        scene.add_mesh_to(
            sled_group,
            Mesh::new(BoxGeometry::new(0.11, 0.05, 0.36), forged_iron)
                .with_xyz(rx, 0.12, SLED_RUNNER_HALF_LEN + 0.08)
                .with_rotation(Quat::from_rotation_x(-0.50)),
        );
        // Tow-yoke side brace connecting the deck frame cleanly to the front cross-bar.
        scene.add_mesh_to(
            sled_group,
            Mesh::new(BoxGeometry::new(0.05, 0.05, 0.30), bronze_mat)
                .with_xyz(rx * 0.92, 0.22, SLED_RUNNER_HALF_LEN + 0.04)
                .with_rotation(Quat::from_rotation_x(0.18)),
        );
        for &sz in &[-0.42_f32, 0.34_f32] {
            scene.add_mesh_to(
                sled_group,
                Mesh::new(BoxGeometry::new(0.08, 0.22, 0.08), forged_iron).with_xyz(rx, 0.15, sz),
            );
        }
    }
    scene.add_mesh_to(
        sled_group,
        Mesh::new(BoxGeometry::new(0.96, 0.08, 1.32), timber_mat).with_xyz(0.0, 0.27, -0.04),
    );
    scene.add_mesh_to(
        sled_group,
        Mesh::new(BoxGeometry::new(0.56, 0.32, 0.58), copper_bronze_mat).with_xyz(0.0, 0.47, -0.10),
    );
    scene.add_mesh_to(
        sled_group,
        Mesh::new(CylinderGeometry::uniform(0.032, 0.88, 10), forged_iron)
            .with_xyz(0.0, 0.19, SLED_RUNNER_HALF_LEN + 0.18)
            .with_rotation(Quat::from_rotation_z(PI * 0.5)),
    );
    scene.add_mesh_to(
        sled_group,
        Mesh::new(CylinderGeometry::uniform(0.035, 0.54, 10), forged_iron)
            .with_xyz(0.0, 0.56, -0.44),
    );
    scene.add_mesh_to(
        sled_group,
        Mesh::new(SphereGeometry::new(0.11, 16), lantern_glow_mat).with_xyz(0.0, 0.86, -0.44),
    );
    let sled_light_idx = scene.add_point_light(PointLight::new(
        Vec3::new(0.0, 1.1, 0.0),
        0xffa348,
        3.8,
        5.2,
    ));

    BuiltStage {
        scene,
        roller_a_node,
        roller_b_node,
        click_roller_node,
        sled_group,
        sled_light_idx,
        snowflake_tex,
    }
}
