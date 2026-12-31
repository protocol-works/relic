//! Feature scene `nanite-visbuf`: multi-material `16×16` tile-classified deferred visibility-buffer
//! shading showcase across a `685k`-micro-triangle classical sanctuary colonnade & astrolabe
//! monument courtyard (`--features meshlets`).

mod sculpt;

#[cfg(feature = "meshlets")]
use std::sync::Arc;

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, AtmosphereConfig, BoxGeometry, Camera, CylinderGeometry, DirectionalLight,
    HemisphereLight, Mesh, NodeId, PointLight, Scene, StandardMaterial,
};
#[cfg(feature = "meshlets")]
use relic_core::{
    MeshletCullParams, MeshletInstance, MeshletMesh, MeshletVisDebugMode, MeshletVisibilityMode,
    Transform, select_dag_cut,
};

use super::{
    Control, ControlInput, FeatureInfo, FeatureScene, FeatureToneMapping, Gesture, Readout,
};
use crate::perf::CameraPreset;
#[cfg(feature = "meshlets")]
use crate::perf::format_compact_u64;

use sculpt::build_courtyard_apron_textures;
#[cfg(feature = "meshlets")]
use sculpt::{build_material_palette, nanite_courtyard_assets};

const BACKGROUND_HEX: u32 = 0x1e2d42;
const LOD_ERROR_RANGE: (f32, f32) = (0.25, 12.0);
const DEFAULT_LOD_ERROR_PX: f32 = 1.0;

const DEFAULT_ORBIT_YAW: f32 = 0.22;
const DEFAULT_ORBIT_PITCH: f32 = 0.16;
const DEFAULT_ORBIT_DIST: f32 = 11.4;

const DEBUG_VIEW_OPTIONS: [&str; 4] = [
    "Shaded",
    "Meshlet Clusters",
    "Micro-Triangles",
    "16x16 Material Tiles",
];

const PIPELINE_OPTIONS: [&str; 2] = ["Deferred VisBuffer", "Forward Meshlets"];

#[cfg(feature = "meshlets")]
const REF_VIEWPORT_W: usize = 1600;
#[cfg(feature = "meshlets")]
const REF_VIEWPORT_H: usize = 900;
#[cfg(feature = "meshlets")]
const REF_TILES_X: usize = REF_VIEWPORT_W.div_ceil(16);
#[cfg(feature = "meshlets")]
const REF_TILES_Y: usize = REF_VIEWPORT_H.div_ceil(16);

/// Multi-material Nanite-style `16×16` tile-classified deferred visibility-buffer sanctuary
/// colonnade showcase.
#[derive(Clone, Debug)]
pub struct NaniteVisbufCourtyard {
    scene: Scene,
    hero_core_node: Option<NodeId>,
    debug_view_idx: usize,
    pipeline_idx: usize,
    lod_error_px: f32,
    turntable: bool,
    anim_time: f32,
    orbit_yaw: f32,
    orbit_pitch: f32,
    orbit_distance: f32,
    orbit_focus: Vec3,
    source_triangles: u64,
    active_triangles: u64,
    active_clusters: u64,
    classified_tiles: u32,
    skipped_sky_tiles: u32,
    material_tile_dispatches: u32,
}

impl Default for NaniteVisbufCourtyard {
    fn default() -> Self {
        Self::new()
    }
}

impl NaniteVisbufCourtyard {
    /// Registry metadata for `--scene nanite-visbuf`.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "nanite-visbuf",
        title: "Nanite Deferred VisBuffer",
        summary: "True Nanite-style 16x16 tile-classified multi-material deferred visibility-buffer \
                  pipeline across a 685K-micro-triangle colonnade & astrolabe sanctuary: packed \
                  R32Uint ID rasterization, zero 2x2 quad helper overdraw, analytical barycentric \
                  screen-space derivatives, empty-sky tile skipping, and 7 PBR/clearcoat/emissive \
                  materials.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 2.20, -4.4),
            yaw: DEFAULT_ORBIT_YAW,
            pitch: DEFAULT_ORBIT_PITCH,
            distance: DEFAULT_ORBIT_DIST,
            fov_y: 0.66,
        },
    };

    /// Builds the multi-material micro-triangle sanctuary colonnade in `VisibilityBuffer` mode.
    pub fn new() -> Self {
        let mut demo = Self {
            scene: Scene::new(),
            hero_core_node: None,
            debug_view_idx: 0,
            pipeline_idx: 0,
            lod_error_px: DEFAULT_LOD_ERROR_PX,
            turntable: true,
            anim_time: 0.0,
            orbit_yaw: DEFAULT_ORBIT_YAW,
            orbit_pitch: DEFAULT_ORBIT_PITCH,
            orbit_distance: DEFAULT_ORBIT_DIST,
            orbit_focus: Self::INFO.home.focus,
            source_triangles: 0,
            active_triangles: 0,
            active_clusters: 0,
            classified_tiles: 0,
            skipped_sky_tiles: 0,
            material_tile_dispatches: 0,
        };
        demo.build_scene();
        demo
    }

    fn compute_camera(&self, aspect: f32) -> Camera {
        let aspect = if aspect.is_finite() && aspect > 0.05 {
            aspect
        } else {
            16.0 / 9.0
        };
        let yaw = if self.turntable {
            self.orbit_yaw + (self.anim_time * 0.28).sin() * 0.30
        } else {
            self.orbit_yaw
        };
        let pitch = if self.turntable {
            self.orbit_pitch + (self.anim_time * 0.21).sin() * 0.035
        } else {
            self.orbit_pitch
        };
        let cp = pitch.cos();
        let eye = self.orbit_focus
            + Vec3::new(yaw.sin() * cp, pitch.sin(), yaw.cos() * cp) * self.orbit_distance;
        Camera::perspective(
            Vec3::new(eye.x, eye.y.max(1.1), eye.z),
            self.orbit_focus,
            Vec3::Y,
            Self::INFO.home.fov_y,
            aspect,
            0.35,
            220.0,
        )
    }

    fn latch_turntable_pose(&mut self) {
        if self.turntable {
            self.orbit_yaw += (self.anim_time * 0.28).sin() * 0.30;
            self.orbit_pitch += (self.anim_time * 0.21).sin() * 0.035;
            self.turntable = false;
        }
    }

    #[cfg(feature = "meshlets")]
    const fn active_debug_mode(&self) -> MeshletVisDebugMode {
        match self.debug_view_idx {
            1 => MeshletVisDebugMode::Clusters,
            2 => MeshletVisDebugMode::Triangles,
            3 => MeshletVisDebugMode::MaterialTiles,
            _ => MeshletVisDebugMode::Shaded,
        }
    }

    #[cfg(feature = "meshlets")]
    const fn active_visibility_mode(&self) -> MeshletVisibilityMode {
        if self.pipeline_idx == 0 {
            MeshletVisibilityMode::VisibilityBuffer
        } else {
            MeshletVisibilityMode::Forward
        }
    }

    fn sync_meshlets(&mut self) {
        #[cfg(feature = "meshlets")]
        {
            let dbg = self.active_debug_mode();
            let vis_mode = self.active_visibility_mode();
            let lod_px = self.lod_error_px;
            for entry in self.scene.meshlet_meshes_mut() {
                entry.debug_mode = dbg;
                entry.debug_cluster_colors = dbg == MeshletVisDebugMode::Clusters;
                entry.visibility_mode = vis_mode;
                entry.lod_error_threshold_px = lod_px;
            }
        }
        self.refresh_telemetry();
    }

    fn refresh_telemetry(&mut self) {
        #[cfg(feature = "meshlets")]
        {
            let cam = self.compute_camera(16.0 / 9.0);
            let vp = cam.view_proj();
            let fwd = (cam.target - cam.eye).normalize_or_zero();
            let cam_right = fwd.cross(cam.up).normalize_or_zero();
            let cam_up = cam_right.cross(fwd).normalize_or_zero();
            let total_tiles = (REF_TILES_X * REF_TILES_Y) as u32;
            let mut tile_masks = vec![0_u8; REF_TILES_X * REF_TILES_Y];
            let mut active_clusters = 0_u64;
            let mut active_tris = 0_u64;

            for entry in self.scene.meshlet_meshes() {
                let parent_world = self.scene.world_matrix(entry.node);
                let palette = &entry.materials;
                let fallback_cls =
                    relic_core::GpuMeshletMaterial::from_standard_material(&entry.material)
                        .material_class
                        .min(2) as u8;

                let mut eval_instance = |inst_world: relic_core::glam::Mat4, mat_idx: u32| {
                    let cls = palette
                        .get(mat_idx as usize)
                        .or_else(|| palette.last())
                        .map_or(fallback_cls, |m| m.material_class.min(2) as u8);
                    let cls_bit = 1_u8 << cls;
                    let cut = select_dag_cut(
                        &entry.dag,
                        &MeshletCullParams::new(
                            inst_world,
                            cam,
                            REF_VIEWPORT_H as f32,
                            self.lod_error_px,
                        )
                        .with_frustum_cull(entry.frustum_culled)
                        .with_backface_cone_cull(!entry.is_double_sided()),
                    );
                    active_clusters += u64::from(cut.stats.drawn_clusters);
                    active_tris += u64::from(cut.stats.drawn_triangles);

                    if self.pipeline_idx == 0 {
                        let (max_scale, _, _) = relic_core::decompose_world_cull_scale(inst_world);
                        for &cid in &cut.visible_clusters {
                            let Some(c) = entry.dag.clusters.get(cid as usize) else {
                                continue;
                            };
                            let wc = inst_world.transform_point3(Vec3::from_array(c.bound_center));
                            let wr = c.bound_radius * max_scale;
                            let clip_c = vp * wc.extend(1.0);
                            if clip_c.w <= 0.15 {
                                continue;
                            }
                            let clip_rx = vp * (wc + cam_right * wr).extend(1.0);
                            let clip_ry = vp * (wc + cam_up * wr).extend(1.0);
                            let ndc_c = clip_c.truncate() / clip_c.w;
                            let rx = if clip_rx.w > 1e-4 {
                                ((clip_rx.x / clip_rx.w) - ndc_c.x).abs()
                            } else {
                                0.05
                            };
                            let ry = if clip_ry.w > 1e-4 {
                                ((clip_ry.y / clip_ry.w) - ndc_c.y).abs()
                            } else {
                                0.05
                            };
                            let u0 = ((ndc_c.x - rx) * 0.5 + 0.5).clamp(0.0, 1.0);
                            let u1 = ((ndc_c.x + rx) * 0.5 + 0.5).clamp(0.0, 1.0);
                            let v0 = (0.5 - (ndc_c.y + ry) * 0.5).clamp(0.0, 1.0);
                            let v1 = (0.5 - (ndc_c.y - ry) * 0.5).clamp(0.0, 1.0);
                            if u1 <= u0 || v1 <= v0 {
                                continue;
                            }
                            let tx0 =
                                ((u0 * REF_VIEWPORT_W as f32) as usize / 16).min(REF_TILES_X - 1);
                            let tx1 =
                                ((u1 * REF_VIEWPORT_W as f32) as usize / 16).min(REF_TILES_X - 1);
                            let ty0 =
                                ((v0 * REF_VIEWPORT_H as f32) as usize / 16).min(REF_TILES_Y - 1);
                            let ty1 =
                                ((v1 * REF_VIEWPORT_H as f32) as usize / 16).min(REF_TILES_Y - 1);
                            for ty in ty0..=ty1 {
                                let row = ty * REF_TILES_X;
                                for cell in &mut tile_masks[row + tx0..=row + tx1] {
                                    *cell |= cls_bit;
                                }
                            }
                        }
                    }
                };

                if entry.instances.is_empty() {
                    eval_instance(parent_world, entry.material_index.unwrap_or(0));
                } else {
                    for inst in &entry.instances {
                        eval_instance(
                            parent_world * inst.transform.local_matrix(),
                            inst.material_index,
                        );
                    }
                }
            }

            self.active_clusters = active_clusters;
            self.active_triangles = active_tris;
            if self.pipeline_idx == 0 {
                let mut classified = 0_u32;
                let mut dispatches = 0_u32;
                for &m in &tile_masks {
                    if m != 0 {
                        classified += 1;
                        dispatches += m.count_ones();
                    }
                }
                self.classified_tiles = classified;
                self.skipped_sky_tiles = total_tiles.saturating_sub(classified);
                self.material_tile_dispatches = dispatches;
            } else {
                self.classified_tiles = 0;
                self.skipped_sky_tiles = 0;
                self.material_tile_dispatches = 0;
            }
        }
    }

    fn build_scene(&mut self) {
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0xd8e4f8, 0.14))
            .with_hemisphere_light(HemisphereLight::new(0x9bc4fa, 0x544232, 0.42))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(0.58, 0.56, 0.59).normalize(), 2.9)
                    .with_color_hex(0xffd8a6)
                    .with_csm(3, 110.0)
                    .with_cast_shadow(true),
            );
        scene.studio_fill_intensity = 0.0;
        scene.set_atmosphere(Some(
            AtmosphereConfig::golden_hour()
                .with_turbidity(2.25)
                .with_rayleigh(1.22)
                .with_mie_coefficient(0.0036)
                .with_mie_directional_g(0.76)
                .with_exposure(0.74),
        ));

        // Warm sanctuary point lights accentuating the clearcoat gold/porphyry & emissive rings.
        scene.add_point_light(PointLight::new(
            Vec3::new(-2.1, 2.8, -2.6),
            0xffa640,
            4.2,
            11.0,
        ));
        scene.add_point_light(PointLight::new(
            Vec3::new(2.1, 2.6, -4.4),
            0x45c4ff,
            3.6,
            11.0,
        ));
        scene.add_point_light(PointLight::new(
            Vec3::new(-3.8, 2.2, -10.5),
            0xffb258,
            3.2,
            10.0,
        ));
        scene.add_point_light(PointLight::new(
            Vec3::new(3.8, 2.2, -10.5),
            0x66ccff,
            3.0,
            10.0,
        ));

        // Outer flagstone courtyard apron framing the carved sanctuary dais.
        let (apron_albedo, apron_normal) = build_courtyard_apron_textures();
        let apron_albedo_id = scene.add_texture(apron_albedo);
        let apron_normal_id = scene.add_texture(apron_normal);
        let apron_mat = StandardMaterial::from_hex(0xe4dacb)
            .with_roughness(0.78)
            .with_uv_scale(14.0, 26.0)
            .with_albedo_map(apron_albedo_id)
            .with_normal_map(apron_normal_id)
            .with_normal_scale(0.8);
        scene.add(
            Mesh::new(BoxGeometry::new(38.0, 0.36, 72.0), apron_mat)
                .with_name("CourtyardApron")
                .with_xyz(0.0, -0.18, -20.0),
        );

        let plinth_mat = StandardMaterial::from_hex(0xc4b8a6).with_roughness(0.68);
        scene.add(
            Mesh::new(CylinderGeometry::uniform(1.35, 0.62, 32), plinth_mat)
                .with_xyz(0.0, 0.62, -3.5),
        );

        #[cfg(feature = "meshlets")]
        let mut src_tris = 0_u64;
        #[cfg(not(feature = "meshlets"))]
        let src_tris = 0_u64;

        #[cfg(feature = "meshlets")]
        {
            let assets = nanite_courtyard_assets();
            let palette = build_material_palette();
            let vis_mode = self.active_visibility_mode();

            // 1. Carved radial-rosette sanctuary dais (Siena Travertine, material 1).
            src_tris += u64::from(assets.coffered_dais_dag.leaf_triangle_count);
            scene.add_meshlet_mesh(
                MeshletMesh::new(
                    Arc::clone(&assets.coffered_dais_dag),
                    palette[1].to_standard_material(),
                )
                .with_name("SanctuaryCofferedDais")
                .with_xyz(0.0, 0.0, -4.2)
                .with_materials(palette.clone())
                .with_material_index(1)
                .with_lod_error_threshold_px(self.lod_error_px)
                .with_visibility_mode(vis_mode),
            );

            // 2. Hero Baroque Helical Sanctuary Core (Burnished Clearcoat Gilt-Gold, material 3).
            src_tris += u64::from(assets.armillary_core_dag.leaf_triangle_count);
            let hero = scene.add_meshlet_mesh(
                MeshletMesh::new(
                    Arc::clone(&assets.armillary_core_dag),
                    palette[3].to_standard_material(),
                )
                .with_name("HelicalSanctuaryCore")
                .with_xyz(0.0, 0.85, -3.5)
                .with_uniform_scale(1.12)
                .with_materials(palette.clone())
                .with_material_index(3)
                .with_lod_error_threshold_px(self.lod_error_px)
                .with_visibility_mode(vis_mode),
            );
            self.hero_core_node = Some(hero);

            // 3. Three interlocking celestial astrolabe rings around the hero monument
            // (Solar-Amber Filigree 5, Cerulean-Celestial Filigree 6, Lacquered Porphyry 4).
            let ring_instances = vec![
                MeshletInstance::new(
                    Transform::from_xyz(0.0, 2.75, -3.5)
                        .with_rotation(Quat::from_euler(
                            relic_core::glam::EulerRot::XYZ,
                            0.62,
                            0.25,
                            0.35,
                        ))
                        .with_scale(Vec3::splat(1.05)),
                )
                .with_material_index(5),
                MeshletInstance::new(
                    Transform::from_xyz(0.0, 2.75, -3.5)
                        .with_rotation(Quat::from_euler(
                            relic_core::glam::EulerRot::XYZ,
                            -0.55,
                            0.85,
                            -0.42,
                        ))
                        .with_scale(Vec3::splat(1.18)),
                )
                .with_material_index(6),
                MeshletInstance::new(
                    Transform::from_xyz(0.0, 2.75, -3.5)
                        .with_rotation(Quat::from_euler(
                            relic_core::glam::EulerRot::XYZ,
                            1.18,
                            -0.40,
                            0.18,
                        ))
                        .with_scale(Vec3::splat(1.30)),
                )
                .with_material_index(4),
            ];
            src_tris += u64::from(assets.celestial_ring_dag.leaf_triangle_count)
                * (ring_instances.len() as u64);
            scene.add_meshlet_mesh(
                MeshletMesh::new(
                    Arc::clone(&assets.celestial_ring_dag),
                    palette[5].to_standard_material(),
                )
                .with_name("CelestialAstrolabeRings")
                .with_materials(palette.clone())
                .with_instances(ring_instances)
                .with_lod_error_threshold_px(self.lod_error_px)
                .with_visibility_mode(vis_mode),
            );

            // 4. Ten 20-flute Corinthian colonnade columns flanking the courtyard
            // (Carrara Marble 0, Siena Travertine 1, Lacquered Imperial Porphyry 4).
            let col_mats = [0_u32, 4, 1, 0, 4];
            let mut col_instances = Vec::with_capacity(10);
            for row in 0..5 {
                let z = -3.8 - (row as f32) * 5.8;
                let mat_l = col_mats[row % col_mats.len()];
                let mat_r = col_mats[(row + 1) % col_mats.len()];
                for (side, midx) in [(-1.0_f32, mat_l), (1.0_f32, mat_r)] {
                    let x = side * (4.7 + (row % 2) as f32 * 0.25);
                    scene.add(
                        Mesh::new(BoxGeometry::new(1.65, 0.38, 1.65), plinth_mat)
                            .with_xyz(x, 0.19, z),
                    );
                    col_instances.push(
                        MeshletInstance::from_xyz(x, 0.38, z)
                            .with_rotation(Quat::from_rotation_y((row as f32) * 0.4))
                            .with_material_index(midx),
                    );
                }
            }
            src_tris += u64::from(assets.fluted_column_dag.leaf_triangle_count)
                * (col_instances.len() as u64);
            scene.add_meshlet_mesh(
                MeshletMesh::new(
                    Arc::clone(&assets.fluted_column_dag),
                    palette[0].to_standard_material(),
                )
                .with_name("CorinthianColonnade")
                .with_materials(palette.clone())
                .with_instances(col_instances)
                .with_lod_error_threshold_px(self.lod_error_px)
                .with_visibility_mode(vis_mode),
            );

            // 5. Eight carved gadrooned ceremonial amphorae & reliquary urns across the terrace
            // (Verdigris 2, Clearcoat Gold 3, Lacquered Porphyry 4, Solar Amber 5, Cerulean 6).
            let urn_specs: [(Vec3, f32, f32, u32); 8] = [
                (Vec3::new(-2.55, 0.42, -1.6), 0.92, 0.3, 3),
                (Vec3::new(2.55, 0.42, -1.6), 0.92, -0.4, 4),
                (Vec3::new(-3.25, 0.42, -6.6), 1.00, 0.9, 2),
                (Vec3::new(3.25, 0.42, -6.6), 1.00, -0.9, 5),
                (Vec3::new(-2.85, 0.42, -12.4), 1.04, 1.5, 6),
                (Vec3::new(2.85, 0.42, -12.4), 1.04, -1.5, 3),
                (Vec3::new(-2.20, 0.42, -18.5), 1.10, 2.1, 4),
                (Vec3::new(2.20, 0.42, -18.5), 1.10, -2.1, 2),
            ];
            let mut urn_instances = Vec::with_capacity(urn_specs.len());
            for &(pos, sc, yaw, midx) in &urn_specs {
                scene.add(
                    Mesh::new(CylinderGeometry::uniform(0.72, pos.y, 20), plinth_mat).with_xyz(
                        pos.x,
                        pos.y * 0.5,
                        pos.z,
                    ),
                );
                urn_instances.push(
                    MeshletInstance::from_xyz(pos.x, pos.y, pos.z)
                        .with_rotation(Quat::from_rotation_y(yaw))
                        .with_uniform_scale(sc)
                        .with_material_index(midx),
                );
            }
            src_tris +=
                u64::from(assets.carved_urn_dag.leaf_triangle_count) * (urn_instances.len() as u64);
            scene.add_meshlet_mesh(
                MeshletMesh::new(
                    Arc::clone(&assets.carved_urn_dag),
                    palette[2].to_standard_material(),
                )
                .with_name("CeremonialReliquaryUrns")
                .with_materials(palette)
                .with_instances(urn_instances)
                .with_lod_error_threshold_px(self.lod_error_px)
                .with_visibility_mode(vis_mode),
            );
        }

        self.source_triangles = src_tris;
        self.scene = scene;
        self.refresh_telemetry();
    }
}

impl FeatureScene for NaniteVisbufCourtyard {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 || !self.turntable {
            return;
        }
        self.anim_time += dt;
        self.scene.time += dt;
        if let Some(hero) = self.hero_core_node
            && let Some(tf) = self.scene.graph_mut().transform_mut(hero)
        {
            tf.rotation = Quat::from_rotation_y(self.anim_time * 0.36);
        }
        self.refresh_telemetry();
    }

    fn is_animating(&self) -> bool {
        self.turntable
    }

    fn camera(&self, aspect: f32) -> Option<Camera> {
        Some(self.compute_camera(aspect))
    }

    fn gesture(&mut self, gesture: Gesture) -> bool {
        let handled = match gesture {
            Gesture::Orbit { dx, dy } => {
                self.latch_turntable_pose();
                self.orbit_yaw -= dx * 0.006;
                self.orbit_pitch = (self.orbit_pitch + dy * 0.006).clamp(-0.02, 1.22);
                true
            }
            Gesture::Pan {
                dx,
                dy,
                viewport_height,
            } => {
                self.latch_turntable_pose();
                let right = Vec3::new(self.orbit_yaw.cos(), 0.0, -self.orbit_yaw.sin());
                let fwd = Vec3::new(-self.orbit_yaw.sin(), 0.0, -self.orbit_yaw.cos());
                let scale = self.orbit_distance / viewport_height.max(1.0);
                self.orbit_focus += right * (-dx * scale) + fwd * (dy * scale);
                self.orbit_focus.x = self.orbit_focus.x.clamp(-12.0, 12.0);
                self.orbit_focus.z = self.orbit_focus.z.clamp(-36.0, 3.0);
                true
            }
            Gesture::Zoom { factor } => {
                self.latch_turntable_pose();
                self.orbit_distance = (self.orbit_distance * factor).clamp(3.0, 42.0);
                true
            }
            Gesture::Home => {
                self.anim_time = 0.0;
                self.orbit_yaw = DEFAULT_ORBIT_YAW;
                self.orbit_pitch = DEFAULT_ORBIT_PITCH;
                self.orbit_distance = DEFAULT_ORBIT_DIST;
                self.orbit_focus = Self::INFO.home.focus;
                if let Some(hero) = self.hero_core_node
                    && let Some(tf) = self.scene.graph_mut().transform_mut(hero)
                {
                    tf.rotation = Quat::IDENTITY;
                }
                true
            }
        };
        if handled {
            self.refresh_telemetry();
        }
        handled
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::choice(
                "debug-view",
                "Debug View",
                &DEBUG_VIEW_OPTIONS,
                self.debug_view_idx,
            )
            .with_hint(
                "Inspect shaded PBR, DAG clusters, micro-triangles, or 16x16 material tiles",
            ),
            Control::choice("pipeline", "Pipeline", &PIPELINE_OPTIONS, self.pipeline_idx)
                .with_hint("Compare 16x16 tile-classified deferred VisBuffer vs forward meshlets"),
            Control::slider(
                "lod-error-px",
                "LOD Error (px)",
                self.lod_error_px,
                LOD_ERROR_RANGE.0,
                LOD_ERROR_RANGE.1,
            ),
            Control::toggle("turntable", "Turntable", self.turntable)
                .with_hint("Smoothly orbit the colonnade and rotate the sanctuary astrolabe"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("debug-view", ControlInput::Choice(idx)) if idx < DEBUG_VIEW_OPTIONS.len() => {
                self.debug_view_idx = idx;
                self.sync_meshlets();
            }
            ("pipeline", ControlInput::Choice(idx)) if idx < PIPELINE_OPTIONS.len() => {
                self.pipeline_idx = idx;
                self.sync_meshlets();
            }
            ("lod-error-px", ControlInput::Slider(v)) if v.is_finite() => {
                self.lod_error_px = v.clamp(LOD_ERROR_RANGE.0, LOD_ERROR_RANGE.1);
                self.sync_meshlets();
            }
            ("turntable", ControlInput::Toggle(on)) => {
                if !on {
                    self.latch_turntable_pose();
                } else {
                    self.turntable = true;
                }
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        #[cfg(feature = "meshlets")]
        {
            let tiles_val = if self.pipeline_idx == 0 {
                format!(
                    "{} ({} dispatches)",
                    self.classified_tiles, self.material_tile_dispatches
                )
            } else {
                String::from("Forward (no tile pass)")
            };
            let skipped_val = if self.pipeline_idx == 0 {
                let total = self.classified_tiles + self.skipped_sky_tiles;
                let pct = if total > 0 {
                    (self.skipped_sky_tiles as f32 / total as f32) * 100.0
                } else {
                    0.0
                };
                format!("{} ({pct:.0}%)", self.skipped_sky_tiles)
            } else {
                String::from("0")
            };
            vec![
                Readout::new(
                    "Triangles",
                    format!(
                        "{} / {}",
                        format_compact_u64(self.active_triangles),
                        format_compact_u64(self.source_triangles)
                    ),
                ),
                Readout::new(
                    "Active Clusters",
                    format!("{} meshlets", format_compact_u64(self.active_clusters)),
                ),
                Readout::new("Classified Tiles", tiles_val),
                Readout::new("Skipped Sky Tiles", skipped_val),
            ]
        }
        #[cfg(not(feature = "meshlets"))]
        {
            let _ = (
                self.source_triangles,
                self.active_triangles,
                self.active_clusters,
                self.classified_tiles,
                self.skipped_sky_tiles,
                self.material_tile_dispatches,
            );
            vec![
                Readout::new("Feature", "meshlets disabled"),
                Readout::new("LOD Error", format!("{:.2} px", self.lod_error_px)),
            ]
        }
    }
}

#[cfg(all(test, feature = "meshlets"))]
mod tests {
    use super::*;

    #[test]
    fn sanctuary_has_over_200k_active_micro_triangles_7_materials_and_controls_sync() {
        let mut demo = NaniteVisbufCourtyard::new();
        assert!(
            demo.source_triangles >= 600_000,
            "expected >= 600k source micro-triangles, got {}",
            demo.source_triangles
        );
        assert!(
            demo.active_triangles >= 200_000,
            "expected >= 200k active drawn micro-triangles in view, got {}",
            demo.active_triangles
        );
        assert!(demo.classified_tiles > 0 && demo.skipped_sky_tiles > 0);
        assert!(demo.material_tile_dispatches >= demo.classified_tiles);

        for entry in demo.scene().meshlet_meshes() {
            assert_eq!(entry.materials.len(), 7);
            assert_eq!(
                entry.visibility_mode,
                MeshletVisibilityMode::VisibilityBuffer
            );
            assert_eq!(entry.debug_mode, MeshletVisDebugMode::Shaded);
        }

        demo.apply("debug-view", ControlInput::Choice(3));
        for entry in demo.scene().meshlet_meshes() {
            assert_eq!(entry.debug_mode, MeshletVisDebugMode::MaterialTiles);
        }

        demo.apply("pipeline", ControlInput::Choice(1));
        for entry in demo.scene().meshlet_meshes() {
            assert_eq!(entry.visibility_mode, MeshletVisibilityMode::Forward);
        }

        demo.apply("turntable", ControlInput::Toggle(false));
        assert!(!demo.is_animating());
    }
}
