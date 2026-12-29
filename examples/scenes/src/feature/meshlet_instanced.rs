//! Feature scene `meshlet-instanced`: 128 GPU-driven instanced Nanite-lite sculptures sharing a
//! single hierarchical QEM [`relic_core::MeshletDag`] rendered in one single `draw_indirect` call
//! with per-instance continuous DAG LOD, frustum culling, and normal-cone backface culling
//! (`--features meshlets`).

#[cfg(feature = "meshlets")]
use std::sync::Arc;

#[cfg(feature = "meshlets")]
use relic_core::NodeId;
#[cfg(feature = "meshlets")]
use relic_core::glam::Quat;
use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, AtmosphereConfig, DirectionalLight, HemisphereLight, Mesh, PlaneGeometry, Scene,
    StandardMaterial, SurfaceWeathering,
};
#[cfg(feature = "meshlets")]
use relic_core::{
    MeshletInstance, MeshletMesh, MeshletVisibilityMode, build_meshlet_dag, torus_mesh,
};

use super::{Control, ControlInput, FeatureInfo, FeatureScene, FeatureToneMapping, Readout};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x203148;
const GRID_X: usize = 8;
const GRID_Z: usize = 16;
const INSTANCE_COUNT: usize = GRID_X * GRID_Z;

/// Monumental 128-statue colonnade garden showcasing GPU-driven instanced meshlet DAG culling.
#[derive(Clone, Debug)]
pub struct MeshletInstancedGarden {
    scene: Scene,
    #[cfg(feature = "meshlets")]
    meshlet_node: Option<NodeId>,
    lod_error_px: f32,
    debug_clusters: bool,
    visibility_buffer: bool,
    leaf_tris_per_inst: u64,
}

impl Default for MeshletInstancedGarden {
    fn default() -> Self {
        Self::new()
    }
}

impl MeshletInstancedGarden {
    /// Registry metadata for `meshlet-instanced`.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "meshlet-instanced",
        title: "Instanced Meshlets",
        summary: "128 high-poly sculpted meshlet-DAG monuments rendered in one GPU-driven \
                  indirect draw call: per-instance continuous QEM LOD, 6-plane frustum culling, \
                  and normal-cone backface rejection from a single shared DAG buffer.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 1.4, -10.0),
            yaw: 0.16,
            pitch: 0.22,
            distance: 14.5,
            fov_y: 0.66,
        },
    };

    /// Builds the 128-instance Nanite-lite sculpture garden.
    pub fn new() -> Self {
        let mut demo = Self {
            scene: Scene::new(),
            #[cfg(feature = "meshlets")]
            meshlet_node: None,
            lod_error_px: 1.5,
            debug_clusters: false,
            visibility_buffer: false,
            leaf_tris_per_inst: 0,
        };
        demo.build_scene();
        demo
    }

    fn build_scene(&mut self) {
        self.scene.atmosphere = Some(AtmosphereConfig::golden_hour());
        self.scene.ambient_light = AmbientLight::new(0x7c92b0, 0.08);
        self.scene.hemisphere_light = Some(HemisphereLight::new(0x88a4c8, 0x2e2820, 0.18));
        self.scene.add_directional_light(
            DirectionalLight::new(Vec3::new(-0.48, -0.78, -0.40), 1.45)
                .with_color_hex(0xffecd0)
                .with_cast_shadow(true),
        );

        let ground = StandardMaterial::dielectric_hex(0x343832, 0.90)
            .with_weathering(SurfaceWeathering::moss(0.45).with_noise(1.8, 0.55));
        self.scene
            .add_mesh(Mesh::new(PlaneGeometry::new(90.0, 120.0), ground).with_xyz(0.0, 0.0, -24.0));

        #[cfg(feature = "meshlets")]
        {
            let geom = torus_mesh(0.85, 0.34, 48, 96);
            let dag = Arc::new(build_meshlet_dag(&geom));
            self.leaf_tris_per_inst = u64::from(dag.leaf_triangle_count);

            let palette = [0xc49464, 0x8f6b4a, 0x6c8094, 0xb87654];
            let mut instances = Vec::with_capacity(INSTANCE_COUNT);
            for iz in 0..GRID_Z {
                for ix in 0..GRID_X {
                    let x = (ix as f32 - (GRID_X as f32 - 1.0) * 0.5) * 3.2;
                    let z = 2.0 - (iz as f32) * 3.6;
                    let yaw = (ix as f32 * 0.7 + iz as f32 * 0.45).sin() * 1.2;
                    let scale = 0.82 + 0.28 * (((ix * 7 + iz * 13) % 5) as f32 / 4.0);
                    let hex = palette[(ix + iz) % palette.len()];
                    instances.push(
                        MeshletInstance::from_xyz(x, 1.15 * scale, z)
                            .with_rotation(Quat::from_rotation_y(yaw))
                            .with_uniform_scale(scale)
                            .with_color_hex(hex),
                    );
                }
            }

            let mat = StandardMaterial::dielectric_hex(0xffffff, 0.38);
            let node = self.scene.add_meshlet_mesh(
                MeshletMesh::new(dag, mat)
                    .with_name("instanced_monuments")
                    .with_instances(instances)
                    .with_lod_error_threshold_px(self.lod_error_px)
                    .with_debug_cluster_colors(self.debug_clusters),
            );
            self.meshlet_node = Some(node);
        }
    }

    fn sync_meshlet(&mut self) {
        #[cfg(feature = "meshlets")]
        if let Some(node) = self.meshlet_node
            && let Some(entry) = self.scene.meshlet_mesh_mut(node)
        {
            entry.lod_error_threshold_px = self.lod_error_px;
            entry.debug_cluster_colors = self.debug_clusters;
            entry.visibility_mode = if self.visibility_buffer {
                MeshletVisibilityMode::VisibilityBuffer
            } else {
                MeshletVisibilityMode::Forward
            };
        }
    }
}

impl FeatureScene for MeshletInstancedGarden {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::slider("lod-error", "LOD Error (px)", self.lod_error_px, 0.25, 12.0),
            Control::toggle("debug-clusters", "Debug Clusters", self.debug_clusters)
                .with_hint("Color each meshlet cluster & LOD level uniquely"),
            Control::toggle(
                "visibility-buffer",
                "Visibility Buffer",
                self.visibility_buffer,
            )
            .with_hint("Packed R32Uint visibility ID pass + analytical-barycentric deferred PBR"),
        ]
    }

    fn readouts(&self) -> Vec<Readout> {
        let total_tris = self.leaf_tris_per_inst * (INSTANCE_COUNT as u64);
        vec![
            Readout::new("Instances", format!("{INSTANCE_COUNT} (1 indirect draw)")),
            Readout::new("Source Tris", format!("{:.2}M", total_tris as f64 / 1e6)),
        ]
    }

    fn apply(&mut self, id: &str, input: ControlInput<'_>) {
        match (id, input) {
            ("lod-error", ControlInput::Slider(v)) if v.is_finite() => {
                self.lod_error_px = v.clamp(0.25, 12.0);
                self.sync_meshlet();
            }
            ("debug-clusters", ControlInput::Toggle(on)) => {
                self.debug_clusters = on;
                self.sync_meshlet();
            }
            ("visibility-buffer", ControlInput::Toggle(on)) => {
                self.visibility_buffer = on;
                self.sync_meshlet();
            }
            _ => {}
        }
    }
}
