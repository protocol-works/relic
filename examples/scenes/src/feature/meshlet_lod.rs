//! Feature scene `meshlet-lod`: sunlit classical colonnade courtyard showcasing Nanite-lite
//! bottom-up QEM meshlet DAG continuous LOD, two-phase GPU Hi-Z occlusion culling, and normal-cone
//! backface cluster culling (`--features meshlets`).

mod sculpt;

#[cfg(feature = "meshlets")]
use std::sync::Arc;

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, AtmosphereConfig, BoxGeometry, Camera, CylinderGeometry, DirectionalLight,
    HemisphereLight, Mesh, NodeId, Scene, SphereGeometry, StandardMaterial, Transform,
};
#[cfg(feature = "meshlets")]
use relic_core::{MeshletCullParams, MeshletMesh, MeshletVisibilityMode, select_dag_cut};

use super::{Control, ControlInput, FeatureInfo, FeatureScene, Gesture, Readout};
use crate::perf::CameraPreset;
#[cfg(feature = "meshlets")]
use crate::perf::format_compact_u64;

use sculpt::build_flagstone_textures;
#[cfg(feature = "meshlets")]
use sculpt::courtyard_prototypes;

const BACKGROUND_HEX: u32 = 0x26354a;
const LOD_ERROR_RANGE: (f32, f32) = (0.25, 16.0);
const DEFAULT_LOD_ERROR_PX: f32 = 1.5;

const DEFAULT_ORBIT_YAW: f32 = 0.24;
const DEFAULT_ORBIT_PITCH: f32 = 0.19;
const DEFAULT_ORBIT_DIST: f32 = 13.5;

/// Sunlit sculpted colonnade courtyard demonstrating continuous per-cluster QEM meshlet DAG LOD,
/// two-phase GPU Hi-Z occlusion culling, and normal-cone backface cluster culling.
#[derive(Clone, Debug)]
pub struct MeshletLod {
    scene: Scene,
    hero_node: Option<NodeId>,
    frozen_beacon_node: Option<NodeId>,
    debug_clusters: bool,
    visibility_buffer: bool,
    lod_error_px: f32,
    freeze_cull: bool,
    frozen_cull_camera: Option<Camera>,
    animate: bool,
    anim_time: f32,
    orbit_yaw: f32,
    orbit_pitch: f32,
    orbit_distance: f32,
    orbit_focus: Vec3,
    source_triangles: u64,
    total_dag_clusters: u64,
    cached_active_clusters: u64,
    cached_active_tris: u64,
}

impl Default for MeshletLod {
    fn default() -> Self {
        Self::new()
    }
}

impl MeshletLod {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "meshlet-lod",
        title: "Meshlet DAG LOD",
        summary: "Nanite-lite bottom-up QEM meshlet DAG across a 1.07M-triangle sculpted bronze \
                  & marble colonnade courtyard: crack-free per-cluster screen-space error cuts, \
                  normal-cone backface rejection, 6-plane frustum culling, and two-phase GPU \
                  Hi-Z pillar occlusion.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 2.3, -4.2),
            yaw: DEFAULT_ORBIT_YAW,
            pitch: DEFAULT_ORBIT_PITCH,
            distance: DEFAULT_ORBIT_DIST,
            fov_y: 0.68,
        },
    };

    /// Builds the sunlit colonnade courtyard and 20 high-detail sculpted statues.
    pub fn new() -> Self {
        let mut demo = Self {
            scene: Scene::new(),
            hero_node: None,
            frozen_beacon_node: None,
            debug_clusters: false,
            visibility_buffer: false,
            lod_error_px: DEFAULT_LOD_ERROR_PX,
            freeze_cull: false,
            frozen_cull_camera: None,
            animate: true,
            anim_time: 0.0,
            orbit_yaw: DEFAULT_ORBIT_YAW,
            orbit_pitch: DEFAULT_ORBIT_PITCH,
            orbit_distance: DEFAULT_ORBIT_DIST,
            orbit_focus: Self::INFO.home.focus,
            source_triangles: 0,
            total_dag_clusters: 0,
            cached_active_clusters: 0,
            cached_active_tris: 0,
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
        let (yaw, pitch, dist, focus) = if self.animate {
            let phase = self.anim_time * 0.42;
            let yaw = DEFAULT_ORBIT_YAW + phase.sin() * 0.34;
            let pitch = DEFAULT_ORBIT_PITCH + (phase * 0.7).sin() * 0.05;
            let dist = DEFAULT_ORBIT_DIST - (phase * 0.55).cos() * 1.4;
            let focus = Vec3::new(
                (phase * 0.6).sin() * 1.1,
                2.35,
                -4.2 - (phase * 0.35).sin().abs() * 3.0,
            );
            (yaw, pitch, dist, focus)
        } else {
            (
                self.orbit_yaw,
                self.orbit_pitch,
                self.orbit_distance,
                self.orbit_focus,
            )
        };
        let cp = pitch.cos();
        let eye = focus + Vec3::new(yaw.sin() * cp, pitch.sin(), yaw.cos() * cp) * dist;
        Camera::perspective(
            Vec3::new(eye.x, eye.y.max(1.2), eye.z),
            focus,
            Vec3::Y,
            Self::INFO.home.fov_y,
            aspect,
            0.35,
            240.0,
        )
    }

    fn latch_animated_pose(&mut self) {
        if self.animate {
            let phase = self.anim_time * 0.42;
            self.orbit_yaw = DEFAULT_ORBIT_YAW + phase.sin() * 0.34;
            self.orbit_pitch = DEFAULT_ORBIT_PITCH + (phase * 0.7).sin() * 0.05;
            self.orbit_distance = DEFAULT_ORBIT_DIST - (phase * 0.55).cos() * 1.4;
            self.orbit_focus = Vec3::new(
                (phase * 0.6).sin() * 1.1,
                2.35,
                -4.2 - (phase * 0.35).sin().abs() * 3.0,
            );
            self.animate = false;
        }
    }

    fn sync_meshlet_settings(&mut self) {
        #[cfg(feature = "meshlets")]
        {
            let cull_cam = if self.freeze_cull {
                self.frozen_cull_camera
            } else {
                None
            };
            for entry in self.scene.meshlet_meshes_mut() {
                entry.debug_cluster_colors = self.debug_clusters;
                entry.lod_error_threshold_px = self.lod_error_px;
                entry.cull_camera = cull_cam;
                entry.visibility_mode = if self.visibility_buffer {
                    MeshletVisibilityMode::VisibilityBuffer
                } else {
                    MeshletVisibilityMode::Forward
                };
            }
        }
        if let Some(beacon) = self.frozen_beacon_node {
            let tf = match (self.freeze_cull, self.frozen_cull_camera) {
                (true, Some(cam)) => {
                    Transform::from_translation(cam.eye).with_scale(Vec3::splat(1.0))
                }
                _ => Transform::from_xyz(0.0, -50.0, 0.0).with_scale(Vec3::splat(0.001)),
            };
            if let Some(slot) = self.scene.graph_mut().transform_mut(beacon) {
                *slot = tf;
            }
        }
        self.refresh_cut_readout();
    }

    fn refresh_cut_readout(&mut self) {
        #[cfg(feature = "meshlets")]
        {
            let cull_cam = self
                .frozen_cull_camera
                .filter(|_| self.freeze_cull)
                .unwrap_or_else(|| self.compute_camera(16.0 / 9.0));
            let mut active_clusters = 0_u64;
            let mut active_tris = 0_u64;
            for entry in self.scene.meshlet_meshes() {
                let world = self.scene.world_matrix(entry.node);
                let cut = select_dag_cut(
                    &entry.dag,
                    &MeshletCullParams {
                        camera: cull_cam,
                        world,
                        viewport_height: 900.0,
                        lod_error_threshold_px: self.lod_error_px,
                        frustum_cull: entry.frustum_culled,
                        backface_cone_cull: !entry.material.double_sided,
                    },
                );
                active_clusters += u64::from(cut.stats.drawn_clusters);
                active_tris += u64::from(cut.stats.drawn_triangles);
            }
            self.cached_active_clusters = active_clusters;
            self.cached_active_tris = active_tris;
        }
    }

    fn build_scene(&mut self) {
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0xd9e4f5, 0.16))
            .with_hemisphere_light(HemisphereLight::new(0x9ec5f8, 0x5c4a38, 0.44))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(0.62, 0.56, 0.55).normalize(), 2.8)
                    .with_color_hex(0xffd6a0)
                    .with_csm(3, 120.0)
                    .with_cast_shadow(true),
            );
        scene.studio_fill_intensity = 0.0;
        scene.set_atmosphere(Some(
            AtmosphereConfig::golden_hour()
                .with_turbidity(2.3)
                .with_rayleigh(1.25)
                .with_mie_coefficient(0.0038)
                .with_mie_directional_g(0.76)
                .with_exposure(0.72),
        ));

        // Textured travertine flagstone courtyard slab + stepped avenue border curbs.
        let (floor_albedo, floor_normal) = build_flagstone_textures();
        let floor_albedo_id = scene.add_texture(floor_albedo);
        let floor_normal_id = scene.add_texture(floor_normal);
        let floor_mat = StandardMaterial::from_hex(0xe8dfd2)
            .with_roughness(0.78)
            .with_uv_scale(14.0, 40.0)
            .with_albedo_map(floor_albedo_id)
            .with_normal_map(floor_normal_id)
            .with_normal_scale(0.85);
        scene.add(
            Mesh::new(BoxGeometry::new(34.0, 0.4, 96.0), floor_mat)
                .with_name("CourtyardFloor")
                .with_xyz(0.0, -0.2, -30.0),
        );

        let stone_mat = StandardMaterial::from_hex(0xd8cfc0)
            .with_roughness(0.72)
            .with_uv_scale(2.0, 3.0)
            .with_albedo_map(floor_albedo_id)
            .with_normal_map(floor_normal_id)
            .with_normal_scale(0.45);
        let plinth_trim = StandardMaterial::from_hex(0xb9ae9d).with_roughness(0.68);

        let lintel_mat = stone_mat.with_uv_scale(0.8, 22.0);
        // Flanking classical colonnade pillars + architrave lintels (foreground Hi-Z occluders).
        for side in [-1.0_f32, 1.0_f32] {
            let col_x = side * 4.8;
            for i in 0..6 {
                let col_z = -5.5 - (i as f32) * 9.5;
                scene.add(
                    Mesh::new(BoxGeometry::new(1.55, 0.45, 1.55), plinth_trim)
                        .with_xyz(col_x, 0.225, col_z),
                );
                scene.add(
                    Mesh::new(CylinderGeometry::uniform(0.56, 6.2, 20), stone_mat)
                        .with_xyz(col_x, 3.55, col_z),
                );
                scene.add(
                    Mesh::new(BoxGeometry::new(1.48, 0.42, 1.48), plinth_trim)
                        .with_xyz(col_x, 6.86, col_z),
                );
            }
            scene.add(
                Mesh::new(BoxGeometry::new(1.32, 0.65, 51.0), lintel_mat)
                    .with_xyz(col_x, 7.38, -29.25),
            );
        }

        // Frozen cull-camera marker sphere (parked below ground until Freeze Camera Cull is on).
        let beacon_mat = StandardMaterial::metal_hex(0xffcc55, 0.22);
        let beacon = scene.add(
            Mesh::new(SphereGeometry::new(0.28, 16), beacon_mat)
                .with_name("FrozenCullCameraMarker")
                .with_transform(
                    Transform::from_xyz(0.0, -50.0, 0.0).with_scale(Vec3::splat(0.001)),
                ),
        );
        self.frozen_beacon_node = Some(beacon);

        // Statue materials: antique gilt bronze, patinated rose-copper, verdigris bronze,
        // Carrara marble, Siena ochre marble, and polished dark porphyry.
        let gilt_bronze = StandardMaterial::metal_hex(0xdca64e, 0.24);
        let rose_bronze = StandardMaterial::metal_hex(0xc97f53, 0.29);
        let verdigris_bronze = StandardMaterial::from_hex(0x4f7d6e)
            .with_metallic(0.62)
            .with_roughness(0.38);
        let carrara_marble = StandardMaterial::dielectric_hex(0xeee8de, 0.32);
        let siena_marble = StandardMaterial::dielectric_hex(0xd9b382, 0.36);
        let porphyry = StandardMaterial::dielectric_hex(0x54464c, 0.30);

        #[cfg(feature = "meshlets")]
        let protos = courtyard_prototypes();

        // 1. Central hero & receding avenue helical trefoil monuments (8 statues).
        let avenue_specs: [(Vec3, f32, f32, StandardMaterial); 8] = [
            (Vec3::new(0.0, 0.65, -2.4), 1.24, 0.0, gilt_bronze),
            (Vec3::new(-2.4, 0.50, -11.0), 0.96, 0.7, rose_bronze),
            (Vec3::new(2.4, 0.50, -11.0), 0.96, -0.7, rose_bronze),
            (Vec3::new(0.0, 0.55, -21.5), 1.12, 1.2, verdigris_bronze),
            (Vec3::new(-2.6, 0.50, -33.0), 0.98, 2.1, gilt_bronze),
            (Vec3::new(2.6, 0.50, -33.0), 0.98, -2.1, gilt_bronze),
            (Vec3::new(0.0, 0.60, -46.0), 1.18, 0.5, rose_bronze),
            (Vec3::new(0.0, 0.65, -60.0), 1.30, 1.8, gilt_bronze),
        ];

        #[cfg(feature = "meshlets")]
        let (mut src_tris, mut dag_clusters) = (0_u64, 0_u64);
        #[cfg(not(feature = "meshlets"))]
        let (src_tris, dag_clusters) = (0_u64, 0_u64);

        for (idx, &(pos, scale, yaw, mat)) in avenue_specs.iter().enumerate() {
            scene.add(
                Mesh::new(
                    CylinderGeometry::uniform(1.15 * scale, pos.y, 24),
                    plinth_trim,
                )
                .with_xyz(pos.x, pos.y * 0.5, pos.z),
            );
            let tf = Transform::from_translation(pos)
                .with_rotation(Quat::from_rotation_y(yaw))
                .with_scale(Vec3::splat(scale));
            #[cfg(feature = "meshlets")]
            {
                src_tris += u64::from(protos.hero_dag.leaf_triangle_count);
                dag_clusters += protos.hero_dag.clusters.len() as u64;
                let node = scene.add_meshlet_mesh(
                    MeshletMesh::new(Arc::clone(&protos.hero_dag), mat)
                        .with_name(format!("HelicalMonument_{idx}"))
                        .with_transform(tf)
                        .with_lod_error_threshold_px(self.lod_error_px),
                );
                if idx == 0 {
                    self.hero_node = Some(node);
                }
            }
            #[cfg(not(feature = "meshlets"))]
            {
                let _ = tf;
                let node = scene.add(
                    Mesh::new(SphereGeometry::new(1.1, 24), mat)
                        .with_name(format!("HelicalMonumentFallback_{idx}"))
                        .with_transform(
                            Transform::from_translation(pos + Vec3::Y * (1.3 * scale))
                                .with_scale(Vec3::splat(scale)),
                        ),
                );
                if idx == 0 {
                    self.hero_node = Some(node);
                }
            }
        }

        // 2. Twelve carved classical amphora statues positioned along and behind the colonnade
        // pillars (exercising continuous LOD + frustum + normal-cone + two-phase Hi-Z occlusion).
        let amphora_mats = [carrara_marble, siena_marble, porphyry];
        for row in 0..6 {
            let z = -7.8 - (row as f32) * 9.5;
            let mat = amphora_mats[row % amphora_mats.len()];
            for (side_idx, side) in [-1.0_f32, 1.0_f32].into_iter().enumerate() {
                let x = side * (6.7 + (row % 2) as f32 * 1.3);
                let scale = 0.92 + (row % 3) as f32 * 0.08;
                scene.add(
                    Mesh::new(BoxGeometry::new(1.45, 0.50, 1.45), stone_mat).with_xyz(x, 0.25, z),
                );
                let tf = Transform::from_xyz(x, 0.50, z)
                    .with_rotation(Quat::from_rotation_y((row as f32) * 0.65 + side * 0.4))
                    .with_scale(Vec3::splat(scale));
                #[cfg(feature = "meshlets")]
                {
                    src_tris += u64::from(protos.amphora_dag.leaf_triangle_count);
                    dag_clusters += protos.amphora_dag.clusters.len() as u64;
                    scene.add_meshlet_mesh(
                        MeshletMesh::new(Arc::clone(&protos.amphora_dag), mat)
                            .with_name(format!("ColonnadeAmphora_{row}_{side_idx}"))
                            .with_transform(tf)
                            .with_lod_error_threshold_px(self.lod_error_px),
                    );
                }
                #[cfg(not(feature = "meshlets"))]
                {
                    let _ = (tf, src_tris, dag_clusters);
                    scene.add(
                        Mesh::new(CylinderGeometry::uniform(0.55, 2.8, 20), mat)
                            .with_name(format!("ColonnadeAmphoraFallback_{row}_{side_idx}"))
                            .with_xyz(x, 1.9, z),
                    );
                }
            }
        }

        self.source_triangles = src_tris;
        self.total_dag_clusters = dag_clusters;
        self.scene = scene;
        self.refresh_cut_readout();
    }
}

impl FeatureScene for MeshletLod {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        if self.animate {
            self.anim_time += dt;
            self.scene.time += dt;
            if let Some(hero) = self.hero_node
                && let Some(tf) = self.scene.graph_mut().transform_mut(hero)
            {
                tf.rotation = Quat::from_rotation_y(self.anim_time * 0.35);
            }
            if !self.freeze_cull {
                self.refresh_cut_readout();
            }
        }
    }

    fn is_animating(&self) -> bool {
        self.animate
    }

    fn camera(&self, aspect: f32) -> Option<Camera> {
        Some(self.compute_camera(aspect))
    }

    fn gesture(&mut self, gesture: Gesture) -> bool {
        let handled = match gesture {
            Gesture::Orbit { dx, dy } => {
                self.latch_animated_pose();
                self.orbit_yaw -= dx * 0.006;
                self.orbit_pitch = (self.orbit_pitch + dy * 0.006).clamp(-0.04, 1.25);
                true
            }
            Gesture::Pan {
                dx,
                dy,
                viewport_height,
            } => {
                self.latch_animated_pose();
                let right = Vec3::new(self.orbit_yaw.cos(), 0.0, -self.orbit_yaw.sin());
                let forward = Vec3::new(-self.orbit_yaw.sin(), 0.0, -self.orbit_yaw.cos());
                let scale = self.orbit_distance / viewport_height.max(1.0);
                self.orbit_focus += right * (-dx * scale) + forward * (dy * scale);
                self.orbit_focus.x = self.orbit_focus.x.clamp(-14.0, 14.0);
                self.orbit_focus.z = self.orbit_focus.z.clamp(-65.0, 4.0);
                true
            }
            Gesture::Zoom { factor } => {
                self.latch_animated_pose();
                self.orbit_distance = (self.orbit_distance * factor).clamp(3.2, 55.0);
                true
            }
            Gesture::Home => {
                self.anim_time = 0.0;
                self.orbit_yaw = DEFAULT_ORBIT_YAW;
                self.orbit_pitch = DEFAULT_ORBIT_PITCH;
                self.orbit_distance = DEFAULT_ORBIT_DIST;
                self.orbit_focus = Self::INFO.home.focus;
                if let Some(hero) = self.hero_node
                    && let Some(tf) = self.scene.graph_mut().transform_mut(hero)
                {
                    tf.rotation = Quat::IDENTITY;
                }
                true
            }
        };
        if handled && !self.freeze_cull {
            self.refresh_cut_readout();
        }
        handled
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::toggle("debug-clusters", "Debug Clusters", self.debug_clusters)
                .with_hint("Colorize surviving DAG clusters by ID & LOD level"),
            Control::toggle(
                "visibility-buffer",
                "Visibility Buffer",
                self.visibility_buffer,
            )
            .with_hint("Packed R32Uint visibility ID pass + analytical-barycentric deferred PBR"),
            Control::slider(
                "lod-error-px",
                "LOD Error (px)",
                self.lod_error_px,
                LOD_ERROR_RANGE.0,
                LOD_ERROR_RANGE.1,
            ),
            Control::toggle("freeze-cull", "Freeze Camera Cull", self.freeze_cull)
                .with_hint("Lock frustum, backface-cone, Hi-Z & LOD cut while orbiting"),
            Control::toggle("animate", "Animate", self.animate),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("debug-clusters", ControlInput::Toggle(on)) => {
                self.debug_clusters = on;
                self.sync_meshlet_settings();
            }
            ("visibility-buffer", ControlInput::Toggle(on)) => {
                self.visibility_buffer = on;
                self.sync_meshlet_settings();
            }
            ("lod-error-px", ControlInput::Slider(v)) if v.is_finite() => {
                self.lod_error_px = v.clamp(LOD_ERROR_RANGE.0, LOD_ERROR_RANGE.1);
                self.sync_meshlet_settings();
            }
            ("freeze-cull", ControlInput::Toggle(on)) => {
                self.freeze_cull = on;
                self.frozen_cull_camera = on.then(|| self.compute_camera(16.0 / 9.0));
                self.sync_meshlet_settings();
            }
            ("animate", ControlInput::Toggle(on)) => {
                if !on {
                    self.latch_animated_pose();
                } else {
                    self.animate = true;
                }
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        #[cfg(feature = "meshlets")]
        {
            vec![
                Readout::new("Source tris", format_compact_u64(self.source_triangles)),
                Readout::new(
                    "Active cut",
                    format!(
                        "{} tris · {} meshlets",
                        format_compact_u64(self.cached_active_tris),
                        format_compact_u64(self.cached_active_clusters)
                    ),
                ),
                Readout::new("DAG pool", format_compact_u64(self.total_dag_clusters)),
                Readout::new(
                    "Cull view",
                    if self.freeze_cull { "Frozen" } else { "Live" },
                ),
            ]
        }
        #[cfg(not(feature = "meshlets"))]
        {
            let _ = (
                self.source_triangles,
                self.total_dag_clusters,
                self.cached_active_clusters,
                self.cached_active_tris,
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
    fn courtyard_exceeds_one_million_triangles_and_controls_drive_entries() {
        let mut demo = MeshletLod::new();
        assert_eq!(demo.scene().meshlet_meshes().len(), 20);
        assert!(
            demo.source_triangles >= 1_000_000,
            "expected >= 1M source triangles, got {}",
            demo.source_triangles
        );

        println!(
            "[meshlet_lod courtyard] src_tris={} dag_pool={} default_cut_tris={} default_cut_clusters={}",
            demo.source_triangles,
            demo.total_dag_clusters,
            demo.cached_active_tris,
            demo.cached_active_clusters
        );
        let default_tris = demo.cached_active_tris;

        demo.apply("debug-clusters", ControlInput::Toggle(true));
        demo.apply("freeze-cull", ControlInput::Toggle(true));
        demo.apply("lod-error-px", ControlInput::Slider(6.0));
        assert!(
            demo.cached_active_tris < default_tris,
            "coarser 6.0px cut must reduce active triangles ({} vs {})",
            demo.cached_active_tris,
            default_tris
        );

        for entry in demo.scene().meshlet_meshes() {
            assert!(entry.debug_cluster_colors);
            assert!(entry.cull_camera.is_some());
            assert!((entry.lod_error_threshold_px - 6.0).abs() < 1e-5);
        }

        let readouts = demo.readouts();
        assert_eq!(readouts.len(), 4);
        assert_eq!(readouts[3].value, "Frozen");
    }
}
