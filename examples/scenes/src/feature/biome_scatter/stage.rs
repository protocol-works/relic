//! Stage props, lighting, trail ribbon setup, and wind-field builders for `biome-scatter`.

use std::sync::Arc;

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, AtmosphereConfig, BoxGeometry, CylinderGeometry, DetailMap, DirectionalLight,
    Fog, HemisphereLight, InstancedMesh, MaterialLayer, Mesh, NodeId, OctahedralImpostor, Parallax,
    PointLight, ScatterInstance, ScatterWindField, Scene, SphereGeometry, StandardMaterial,
    TextureId, Transform, WindVortex,
};

use super::assets::foliage_assets;
use super::terrain::{WAYMARKER_XZ, sample_valley_height, valley_assets};
use super::{BACKGROUND_HEX, WIND_GUSTS_RANGE};

pub(super) struct StageHandles {
    pub(super) scene: Scene,
    pub(super) valley_node: NodeId,
    pub(super) valley_albedo: TextureId,
    pub(super) valley_normal: TextureId,
    pub(super) valley_rough: TextureId,
    pub(super) valley_detail: TextureId,
    pub(super) pine_mesh_node: NodeId,
    pub(super) birch_mesh_node: NodeId,
    pub(super) pine_impostor_node: NodeId,
    pub(super) birch_impostor_node: NodeId,
    pub(super) boulder_node: NodeId,
    pub(super) shrub_node: NodeId,
    pub(super) flower_node: NodeId,
}

pub(super) fn build_alpine_stage() -> StageHandles {
    let sun_dir = Vec3::new(0.70, 0.30, -0.65).normalize();
    let atmo = AtmosphereConfig::golden_hour()
        .with_turbidity(2.40)
        .with_rayleigh(1.30)
        .with_mie_coefficient(0.0044)
        .with_mie_directional_g(0.78)
        .with_exposure(0.76);

    let mut scene = Scene::new()
        .with_background(BACKGROUND_HEX)
        .with_atmosphere(atmo)
        .with_ambient_light(AmbientLight::new(0x9cb8dc, 0.17))
        .with_hemisphere_light(HemisphereLight::new(0x9ec4f2, 0x3b3122, 0.44))
        .with_directional_light(
            DirectionalLight::new(sun_dir, 2.85)
                .with_color_hex(0xffcc8c)
                .with_cast_shadow(true)
                .with_csm(3, 150.0),
        )
        .with_fog(Fog::new(0xc9baa4, 115.0, 420.0));
    scene.studio_fill_intensity = 0.0;

    let va = valley_assets();
    let fa = foliage_assets();

    let valley_albedo = scene.add_texture(va.albedo.clone());
    let valley_normal = scene.add_texture(va.normal.clone());
    let valley_rough = scene.add_texture(va.roughness.clone());
    let valley_detail = scene.add_texture(va.detail.clone());
    let paver_albedo = scene.add_texture(va.paver_albedo.clone());
    let paver_normal = scene.add_texture(va.paver_normal.clone());
    let paver_rough = scene.add_texture(va.paver_roughness.clone());

    let pine_albedo = scene.add_texture(fa.pine_albedo.clone());
    let pine_normal = scene.add_texture(fa.pine_normal.clone());
    let birch_albedo = scene.add_texture(fa.birch_albedo.clone());
    let birch_normal = scene.add_texture(fa.birch_normal.clone());
    let boulder_albedo = scene.add_texture(fa.boulder_albedo.clone());
    let boulder_normal = scene.add_texture(fa.boulder_normal.clone());

    let placeholder_mat = StandardMaterial::dielectric_hex(0x4f6838, 0.85);
    let valley_node = scene.add_mesh(
        Mesh::new(va.valley_mesh.clone(), placeholder_mat).with_name("AlpineValleyTerrain"),
    );

    // High-resolution terrain-conforming flagstone trail ribbon (`~75 px/m` close-up stone relief).
    let trail_mat = StandardMaterial::new([1.0; 3], 0.0, 0.78)
        .with_albedo_map(paver_albedo)
        .with_normal_map(paver_normal)
        .with_roughness_map(paver_rough)
        .with_detail_map(
            DetailMap::new(valley_detail)
                .with_uv_scale(3.5, 3.5)
                .with_albedo_strength(0.32)
                .with_normal_strength(0.62),
        )
        .with_parallax(Parallax::new(0.016).with_fade(10.0, 26.0))
        .with_rim(0.0);
    scene.add_mesh(
        Mesh::new(va.trail_mesh.clone(), trail_mat)
            .with_name("AlpineFlagstoneTrail")
            .with_cast_shadow(false),
    );

    let backdrop_mat = StandardMaterial::dielectric_hex(0x5b6068, 0.88).with_layer(
        MaterialLayer::snow(0.94)
            .with_height_band(22.5, 7.5)
            .with_blend_contrast(0.76)
            .with_noise(0.08, 0.55),
    );
    scene.add_mesh(
        Mesh::new(va.backdrop_mesh.clone(), backdrop_mat)
            .with_name("AlpineBackdropPeaks")
            .with_cast_shadow(false)
            .with_pickable(false),
    );

    build_trailhead_waymarker(&mut scene, boulder_albedo, boulder_normal);

    let pine_mat = with_optional_wind_sway(
        StandardMaterial::new([1.0; 3], 0.0, 0.80)
            .with_albedo_map(pine_albedo)
            .with_normal_map(pine_normal)
            .with_normal_scale(0.85)
            .with_rim(0.14),
        0.32,
    );
    let birch_mat = with_optional_wind_sway(
        StandardMaterial::new([1.0; 3], 0.0, 0.72)
            .with_albedo_map(birch_albedo)
            .with_normal_map(birch_normal)
            .with_normal_scale(0.78)
            .with_rim(0.22),
        0.42,
    );
    let boulder_mat = StandardMaterial::new([1.0; 3], 0.0, 0.86)
        .with_albedo_map(boulder_albedo)
        .with_normal_map(boulder_normal)
        .with_detail_map(
            DetailMap::new(valley_detail)
                .with_uv_scale(3.0, 3.0)
                .with_albedo_strength(0.32)
                .with_normal_strength(0.60),
        )
        .with_layer(
            MaterialLayer::moss(0.88)
                .with_slope_threshold(0.26)
                .with_blend_contrast(0.80)
                .with_noise(1.8, 0.52),
        );
    let shrub_mat = with_optional_wind_sway(
        StandardMaterial::dielectric_hex(0xffffff, 0.84)
            .with_albedo_map(pine_albedo)
            .with_normal_map(pine_normal),
        0.55,
    );
    let flower_mat = with_optional_wind_sway(
        StandardMaterial::dielectric_hex(0xffffff, 0.64).with_rim(0.22),
        0.75,
    );

    let pine_mesh_node = scene.add_instanced_mesh(
        InstancedMesh::new(fa.pine_geom.clone(), pine_mat, 0).with_name("NearAlpinePines"),
    );
    let birch_mesh_node = scene.add_instanced_mesh(
        InstancedMesh::new(fa.birch_geom.clone(), birch_mat, 0).with_name("NearGoldenBirches"),
    );
    let boulder_node = scene.add_instanced_mesh(
        InstancedMesh::new(fa.boulder_geom.clone(), boulder_mat, 0).with_name("MossyBoulders"),
    );
    let shrub_node = scene.add_instanced_mesh(
        InstancedMesh::new(fa.shrub_geom.clone(), shrub_mat, 0).with_name("UnderstoryShrubs"),
    );
    let flower_node = scene.add_instanced_mesh(
        InstancedMesh::new(fa.flower_geom.clone(), flower_mat, 0)
            .with_name("AlpineWildflowers")
            .with_cast_shadow(false),
    );

    let pine_impostor_node = scene.add_impostor(
        OctahedralImpostor::new(Arc::clone(&fa.pine_atlas), Vec::new())
            .with_name("FarPineImpostors")
            .with_alpha_cutoff(0.36)
            .with_parallax_strength(0.55)
            .with_roughness(0.80)
            .with_translucency(0.30),
    );
    let birch_impostor_node = scene.add_impostor(
        OctahedralImpostor::new(Arc::clone(&fa.birch_atlas), Vec::new())
            .with_name("FarBirchImpostors")
            .with_alpha_cutoff(0.35)
            .with_parallax_strength(0.55)
            .with_roughness(0.74)
            .with_translucency(0.40),
    );

    StageHandles {
        scene,
        valley_node,
        valley_albedo,
        valley_normal,
        valley_rough,
        valley_detail,
        pine_mesh_node,
        birch_mesh_node,
        pine_impostor_node,
        birch_impostor_node,
        boulder_node,
        shrub_node,
        flower_node,
    }
}

fn with_optional_wind_sway(mat: StandardMaterial, sway: f32) -> StandardMaterial {
    #[cfg(feature = "foliage-wind")]
    {
        mat.with_wind_sway(sway)
    }
    #[cfg(not(feature = "foliage-wind"))]
    {
        let _ = sway;
        mat
    }
}

pub(super) fn sync_static_layer(scene: &mut Scene, node: NodeId, instances: &[ScatterInstance]) {
    let Some(mesh) = scene.instanced_mesh_mut(node) else {
        return;
    };
    mesh.set_instance_count(instances.len());
    mesh.update_matrices(|i, mat| {
        *mat = instances[i].matrix();
    });
    for (i, inst) in instances.iter().enumerate() {
        let _ = mesh.set_color_at(i, inst.tint);
    }
}

pub(super) fn build_wind_field(gusts: f32, time: f32) -> ScatterWindField {
    let g = if gusts.is_finite() {
        gusts.clamp(WIND_GUSTS_RANGE.0, WIND_GUSTS_RANGE.1)
    } else {
        0.0
    };
    let mut wf = ScatterWindField::new()
        .with_direction(Vec3::new(0.84, 0.0, 0.54))
        .with_base_strength(0.14 * g)
        .with_gust_strength(0.52 * g)
        .with_gust_speed(2.8 + 1.4 * g)
        .with_gust_frequency(0.075)
        .with_turbulence((0.35 + 0.35 * g).clamp(0.0, 2.0))
        .with_vortex(
            WindVortex::new(Vec3::new(-6.0, 6.0, 12.0), 22.0, 0.34 * g)
                .with_angular_speed(1.9)
                .with_radial_bias(0.18),
        )
        .with_vortex(
            WindVortex::new(Vec3::new(14.0, 9.0, -18.0), 28.0, 0.40 * g)
                .with_angular_speed(-1.6)
                .with_radial_bias(0.22),
        );
    wf.time = time;
    wf
}

fn build_trailhead_waymarker(scene: &mut Scene, rock_albedo: TextureId, rock_normal: TextureId) {
    let gy = sample_valley_height(WAYMARKER_XZ.x, WAYMARKER_XZ.y);
    let root = scene.add_group(
        "TrailheadWaymarker",
        Transform::from_xyz(WAYMARKER_XZ.x, gy, WAYMARKER_XZ.y),
    );
    let stone = StandardMaterial::new([1.0; 3], 0.0, 0.86)
        .with_albedo_map(rock_albedo)
        .with_normal_map(rock_normal)
        .with_layer(MaterialLayer::moss(0.76).with_slope_threshold(0.28));
    let timber = StandardMaterial::dielectric_hex(0x5c3f28, 0.84);
    let iron = StandardMaterial::metal_hex(0x2a2e35, 0.40);

    // Stacked dry-stone alpine trail cairn seated clearly beside the signpost.
    for (r_top, r_bot, h, y) in [
        (0.82, 1.04, 0.56, 0.24),
        (0.58, 0.76, 0.48, 0.72),
        (0.36, 0.50, 0.40, 1.12),
    ] {
        scene.add_mesh_to(
            root,
            Mesh::new(CylinderGeometry::new(r_top, r_bot, h, 16), stone).with_xyz(0.85, y, -0.35),
        );
    }

    // Timber waymarker signpost + hanging warm glowing amber trail lantern.
    scene.add_mesh_to(
        root,
        Mesh::new(BoxGeometry::new(0.22, 3.15, 0.22), timber).with_xyz(-1.10, 1.52, -0.25),
    );
    scene.add_mesh_to(
        root,
        Mesh::new(BoxGeometry::new(1.25, 0.18, 0.15), timber).with_xyz(-1.60, 2.88, -0.25),
    );
    // Iron lantern hood + warm glowing amber glass globe hanging cleanly below the hood.
    scene.add_mesh_to(
        root,
        Mesh::new(CylinderGeometry::new(0.05, 0.22, 0.18, 12), iron).with_xyz(-2.10, 2.68, -0.25),
    );
    scene.add_mesh_to(
        root,
        Mesh::new(
            SphereGeometry::new(0.15, 18),
            StandardMaterial::emissive_hex(0xffb44d, 3.8),
        )
        .with_xyz(-2.10, 2.48, -0.25),
    );
    scene.add_point_light(PointLight::new(
        Vec3::new(WAYMARKER_XZ.x - 2.10, gy + 2.45, WAYMARKER_XZ.y - 0.25),
        0xffb454,
        3.2,
        12.5,
    ));
}
