//! Feature scene `world-partition`: a **2.4 km × 2.4 km** (`12 × 12` grid of `200 m` cells)
//! golden-hour architectural archipelago anchored at `101.2 km` planetary `DVec3` coordinates,
//! streaming multi-part detailed buildings in and out with per-frame hitch budgets, hysteresis
//! deadbands, automatic distant HLOD proxy swaps, and live [`WorldOrigin`] floating-origin
//! rebasing.

use std::collections::BTreeMap;
use std::f32::consts::TAU;

use relic_core::glam::{DVec3, Quat, Vec3};
use relic_core::{
    AmbientLight, AtmosphereConfig, Camera, CellAssetRef, CellCoord, CellTransition, ConeGeometry,
    DirectionalLight, Fog, HemisphereLight, Mesh, NodeId, PerspectiveCamera, PlaneGeometry, Scene,
    Transform, WorldOrigin, WorldPartition, WorldPartitionConfig,
};

use super::{
    AntiAliasing, Control, ControlInput, FeatureInfo, FeatureScene, FeatureToneMapping, Gesture,
    Readout,
};
use crate::perf::CameraPreset;

#[path = "world_partition/assets.rs"]
mod assets;
#[path = "world_partition/builders.rs"]
mod builders;

use assets::ArchipelagoAssets;
use builders::{
    build_domain_grid_lines, build_unit_circle_lines, build_unit_cone_lines, spawn_detail_district,
    spawn_hlod_district,
};

const BACKGROUND_HEX: u32 = 0x162436;

/// `12 × 12` spatial partition grid of `200 m` cells = `2.4 km × 2.4 km`.
const GRID_DIM: i32 = 12;
const CELL_SIZE_M: f64 = 200.0;
/// Anchors cell `(0, 0)` of the archipelago at `500 * 200 m = 100.0 km` East & South so every
/// cell exercises real `100+ km` `DVec3` [`WorldOrigin`] precision.
const BASE_CELL_X: i32 = 500;
const BASE_CELL_Z: i32 = 500;
const ARCHIPELAGO_CENTER: DVec3 = DVec3::new(
    (BASE_CELL_X as f64 + GRID_DIM as f64 * 0.5) * CELL_SIZE_M,
    0.0,
    (BASE_CELL_Z as f64 + GRID_DIM as f64 * 0.5) * CELL_SIZE_M,
);
const WORLD_SEED: u64 = 0x40B0_A2C4_19E7_55D1;

const LOAD_RADIUS_RANGE: (f32, f32) = (450.0, 1200.0);
const HLOD_DIST_RANGE: (f32, f32) = (180.0, 800.0);
const FLY_SPEED_RANGE: (f32, f32) = (20.0, 260.0);

const DEFAULT_LOAD_RADIUS: f32 = 860.0;
const DEFAULT_HLOD_DISTANCE: f32 = 420.0;
const DEFAULT_FLY_SPEED: f32 = 135.0;
const HYSTERESIS_BAND_M: f64 = 85.0;
const FLIGHT_ORBIT_RADIUS_M: f64 = 440.0;
const INITIAL_FLIGHT_PHASE: f64 = 3.55;

/// Camera perspective mode for [`WorldPartitionShowcase`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PartitionCameraView {
    /// Low-altitude sweeping flight across the archipelago skyline.
    #[default]
    Flyover,
    /// High-altitude tactical map framing the entire `2.4 km × 2.4 km` (`12 × 12`) streaming grid.
    TacticalOverviewMap,
}

impl PartitionCameraView {
    const OPTIONS: [&'static str; 2] = ["Flyover", "Tactical Overview Map"];

    const fn index(self) -> usize {
        match self {
            Self::Flyover => 0,
            Self::TacticalOverviewMap => 1,
        }
    }

    const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::Flyover),
            1 => Some(Self::TacticalOverviewMap),
            _ => None,
        }
    }
}

/// Interactive `2.4 km × 2.4 km` spatial cell streaming & HLOD open-world showcase.
#[derive(Clone, Debug)]
pub struct WorldPartitionShowcase {
    scene: Scene,
    partition: WorldPartition,
    assets: ArchipelagoAssets,
    domain_grid_node: NodeId,
    observer_marker_root: NodeId,
    detail_ring_node: NodeId,
    load_ring_node: NodeId,
    cone_lines_node: NodeId,
    cell_border_nodes: BTreeMap<CellCoord, NodeId>,
    camera_view: PartitionCameraView,
    load_radius: f32,
    hlod_distance: f32,
    fly_speed: f32,
    pause_flyover: bool,
    show_cell_grid: bool,
    flight_phase: f64,
    yaw_offset: f32,
    pitch_offset: f32,
    zoom_scale: f32,
}

impl Default for WorldPartitionShowcase {
    fn default() -> Self {
        Self::new()
    }
}

impl WorldPartitionShowcase {
    /// Registry metadata for `--scene world-partition`.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "world-partition",
        title: "World Partition & HLOD",
        summary: "A 2.4 km x 2.4 km (12x12 grid of 200 m cells) golden-hour archipelago anchored \
                  at 101.2 km DVec3 WorldOrigin coordinates. Nearby islands stream multi-part \
                  detailed architecture under a per-frame hitch budget, mid-range islands swap to \
                  single-mesh amber HLOD proxy silhouettes, and distant cells unload cleanly.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 28.0, 0.0),
            yaw: 0.42,
            pitch: 0.28,
            distance: 240.0,
            fov_y: 0.68,
        },
    };

    /// Builds the `12 × 12` open-world archipelago and warms up the initial streaming ring around
    /// the `t = 0` observer pose.
    pub fn new() -> Self {
        let center_origin = WorldOrigin::from_dvec3(ARCHIPELAGO_CENTER);
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_world_origin(center_origin)
            .with_atmosphere(
                AtmosphereConfig::golden_hour()
                    .with_turbidity(2.45)
                    .with_rayleigh(1.22)
                    .with_mie_coefficient(0.0042)
                    .with_mie_directional_g(0.76)
                    .with_exposure(0.84),
            )
            .with_ambient_light(AmbientLight::new(0x7c9bc4, 0.22))
            .with_hemisphere_light(HemisphereLight::new(0x9bc4f2, 0x26201a, 0.38))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(0.58, 0.48, -0.66).normalize(), 2.55)
                    .with_color_hex(0xffe0b5)
                    .with_cast_shadow(true)
                    .with_csm(4, 980.0),
            )
            .with_fog(Fog::new(0x203247, 720.0, 2600.0));
        scene.studio_fill_intensity = 0.0;

        let assets = ArchipelagoAssets::build(&mut scene);

        // Deep-sea archipelago water plane anchored at the 2.4 km domain center.
        let _ = scene.add_mesh(
            Mesh::new(PlaneGeometry::new(3200.0, 3200.0), assets.mat_ocean)
                .with_name("Archipelago Sea")
                .with_world_origin(center_origin)
                .with_receive_shadow(true)
                .with_cast_shadow(false)
                .with_xyz(0.0, 0.0, 0.0),
        );

        let domain_grid_node = scene.add_lines(build_domain_grid_lines(
            GRID_DIM,
            CELL_SIZE_M as f32,
            center_origin,
        ));

        // Observer survey beacon + live HLOD / Load-Radius range rings on the sea surface.
        let observer_marker_root =
            scene.add_group_with_origin("ObserverSurveyBeacon", center_origin, Transform::IDENTITY);
        let _ = scene.add_mesh_to(
            observer_marker_root,
            Mesh::new(ConeGeometry::new(14.0, 34.0, 4), assets.mat_beacon_cyan)
                .with_cast_shadow(false)
                .with_receive_shadow(false)
                .with_transform(
                    Transform::from_xyz(0.0, 24.0, 0.0)
                        .with_rotation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)),
                ),
        );
        let detail_ring_node = scene.add_lines_to(
            observer_marker_root,
            build_unit_circle_lines(0x34d399, 0.95, 72).with_xyz(0.0, 3.2, 0.0),
        );
        let load_ring_node = scene.add_lines_to(
            observer_marker_root,
            build_unit_circle_lines(0xf59e0b, 0.92, 84).with_xyz(0.0, 2.8, 0.0),
        );
        let cone_lines_node = scene.add_lines_to(
            observer_marker_root,
            build_unit_cone_lines(0x38bdf8, 0.90).with_xyz(0.0, 3.6, 0.0),
        );

        let config = Self::make_partition_config(DEFAULT_LOAD_RADIUS, DEFAULT_HLOD_DISTANCE);
        let mut partition = WorldPartition::new(config);
        partition.register_grid(
            BASE_CELL_X..=(BASE_CELL_X + GRID_DIM - 1),
            BASE_CELL_Z..=(BASE_CELL_Z + GRID_DIM - 1),
            |coord| CellAssetRef::procedural_for_coord(coord, WORLD_SEED),
        );

        let mut showcase = Self {
            scene,
            partition,
            assets,
            domain_grid_node,
            observer_marker_root,
            detail_ring_node,
            load_ring_node,
            cone_lines_node,
            cell_border_nodes: BTreeMap::new(),
            camera_view: PartitionCameraView::Flyover,
            load_radius: DEFAULT_LOAD_RADIUS,
            hlod_distance: DEFAULT_HLOD_DISTANCE,
            fly_speed: DEFAULT_FLY_SPEED,
            pause_flyover: false,
            show_cell_grid: true,
            flight_phase: INITIAL_FLIGHT_PHASE,
            yaw_offset: 0.0,
            pitch_offset: 0.0,
            zoom_scale: 1.0,
        };

        // Drain initial `t = 0` streaming queue across bounded warmup steps so frame 0 renders a
        // settled inner Detail ring + middle HLOD ring while runtime flyover streams incrementally.
        for _ in 0..32 {
            showcase.advance_partition_step();
            if showcase.partition.is_settled() {
                break;
            }
        }
        showcase.sync_tactical_overlays();
        showcase
    }

    fn make_partition_config(load_radius: f32, hlod_distance: f32) -> WorldPartitionConfig {
        let load_r = f64::from(load_radius);
        WorldPartitionConfig::new()
            .with_cell_size(CELL_SIZE_M)
            .with_hlod_distance(f64::from(hlod_distance))
            .with_load_radius(load_r)
            .with_unload_radius(load_r + HYSTERESIS_BAND_M)
            .with_max_loads_per_step(6)
            .with_max_unloads_per_step(10)
            .with_camera_cone_bias(0.60)
    }

    fn observer_pose(&self) -> (DVec3, Vec3) {
        let u = self.flight_phase;
        let pos = DVec3::new(
            ARCHIPELAGO_CENTER.x + FLIGHT_ORBIT_RADIUS_M * u.cos(),
            108.0 + 14.0 * (u * 2.0).sin(),
            ARCHIPELAGO_CENTER.z + FLIGHT_ORBIT_RADIUS_M * u.sin(),
        );
        // Smooth tangent blended 30% inward toward the central canal so the flyover always frames
        // foreground detailed islands against mid-range HLOD silhouettes.
        let tangent = Vec3::new(-(u.sin() as f32), 0.0, u.cos() as f32);
        let inward = Vec3::new(-(u.cos() as f32), 0.0, -(u.sin() as f32));
        let base_horiz = (tangent * 0.72 + inward * 0.28)
            .try_normalize()
            .unwrap_or(Vec3::NEG_Z);
        let yaw_rot = Quat::from_rotation_y(self.yaw_offset);
        let horiz = yaw_rot * base_horiz;
        let pitch = (-0.23 + self.pitch_offset).clamp(-1.15, 0.35);
        let forward = Vec3::new(horiz.x * pitch.cos(), pitch.sin(), horiz.z * pitch.cos())
            .try_normalize()
            .unwrap_or(Vec3::NEG_Z);
        (pos, forward)
    }

    fn advance_partition_step(&mut self) {
        let (obs_pos, obs_fwd) = self.observer_pose();
        let show_grid = self.show_cell_grid;
        let assets = &self.assets;
        let mut detail_borders = Vec::new();
        let mut hlod_borders = Vec::new();

        let transitions = self.partition.step_scene(
            &mut self.scene,
            obs_pos,
            obs_fwd,
            |sc, coord, asset, origin| {
                let (roots, border) =
                    spawn_detail_district(sc, assets, coord, asset, origin, show_grid);
                detail_borders.push((coord, border));
                roots
            },
            |sc, coord, asset, origin| {
                let (root, border) =
                    spawn_hlod_district(sc, assets, coord, asset, origin, show_grid);
                hlod_borders.push((coord, border));
                Some(root)
            },
        );

        for t in transitions {
            if let CellTransition::Unload(coord) = t {
                self.cell_border_nodes.remove(&coord);
            }
        }
        for (coord, border) in detail_borders.into_iter().chain(hlod_borders) {
            self.cell_border_nodes.insert(coord, border);
        }

        // Rebase the scene's double-precision floating WorldOrigin to the observer's active cell!
        let next_origin = self.partition.recommended_world_origin();
        if self.scene.world_origin() != next_origin {
            self.scene.set_world_origin(next_origin);
        }
    }

    fn sync_tactical_overlays(&mut self) {
        let (obs_pos, obs_fwd) = self.observer_pose();
        let ground_anchor = WorldOrigin::new(obs_pos.x, 0.0, obs_pos.z);
        let _ = self
            .scene
            .set_node_world_origin(self.observer_marker_root, ground_anchor);

        let heading_yaw = (-obs_fwd.x).atan2(-obs_fwd.z);
        let show_marker =
            self.show_cell_grid || self.camera_view == PartitionCameraView::TacticalOverviewMap;
        if let Some(xf) = self
            .scene
            .graph_mut()
            .transform_mut(self.observer_marker_root)
        {
            xf.rotation = Quat::from_rotation_y(heading_yaw);
            xf.visible = show_marker;
        }

        let detail_r = self.hlod_distance.min(self.load_radius);
        if let Some(xf) = self.scene.graph_mut().transform_mut(self.detail_ring_node) {
            xf.scale = Vec3::new(detail_r, 1.0, detail_r);
            xf.visible = self.show_cell_grid;
        }
        if let Some(xf) = self.scene.graph_mut().transform_mut(self.load_ring_node) {
            xf.scale = Vec3::new(self.load_radius, 1.0, self.load_radius);
            xf.visible = self.show_cell_grid;
        }
        if let Some(xf) = self.scene.graph_mut().transform_mut(self.cone_lines_node) {
            xf.scale = Vec3::new(self.load_radius, 1.0, self.load_radius);
            xf.visible = self.show_cell_grid;
        }

        let _ = self
            .scene
            .graph_mut()
            .set_visible(self.domain_grid_node, self.show_cell_grid);
        let show_grid = self.show_cell_grid;
        for &border_node in self.cell_border_nodes.values() {
            let _ = self.scene.graph_mut().set_visible(border_node, show_grid);
        }
    }

    fn update_streaming_radii(&mut self) {
        let cfg = Self::make_partition_config(self.load_radius, self.hlod_distance);
        self.partition.set_config(cfg);
        // Step immediately so interactive slider drags give instant visual feedback in both views.
        for _ in 0..8 {
            self.advance_partition_step();
            if self.partition.is_settled() {
                break;
            }
        }
        self.sync_tactical_overlays();
    }
}

impl FeatureScene for WorldPartitionShowcase {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let clamped_dt = dt.min(0.25);
        if !self.pause_flyover {
            let angular_speed = f64::from(self.fly_speed) / FLIGHT_ORBIT_RADIUS_M;
            self.flight_phase =
                (self.flight_phase + f64::from(clamped_dt) * angular_speed) % f64::from(TAU);
            self.scene.time = (self.scene.time + clamped_dt) % 10_000.0;
        }
        if !self.pause_flyover || !self.partition.is_settled() {
            self.advance_partition_step();
            self.sync_tactical_overlays();
        }
    }

    fn is_animating(&self) -> bool {
        !self.pause_flyover || !self.partition.is_settled()
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::choice(
                "camera-view",
                "Camera View",
                &PartitionCameraView::OPTIONS,
                self.camera_view.index(),
            )
            .with_hint("Low-altitude skyline flyover or full 2.4 km tactical grid"),
            Control::slider(
                "load-radius",
                "Load Radius",
                self.load_radius,
                LOAD_RADIUS_RANGE.0,
                LOAD_RADIUS_RANGE.1,
            ),
            Control::slider(
                "hlod-distance",
                "HLOD Distance",
                self.hlod_distance,
                HLOD_DIST_RANGE.0,
                HLOD_DIST_RANGE.1,
            ),
            Control::slider(
                "fly-speed",
                "Fly Speed",
                self.fly_speed,
                FLY_SPEED_RANGE.0,
                FLY_SPEED_RANGE.1,
            ),
            Control::toggle("pause-flyover", "Pause Flyover", self.pause_flyover)
                .with_hint("Settles streaming queue and rests at 0% GPU"),
            Control::toggle("show-cell-grid", "Show Cell Grid", self.show_cell_grid)
                .with_hint("200 m cell frames, range rings, and unloaded grid"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("camera-view", ControlInput::Choice(idx)) => {
                if let Some(view) = PartitionCameraView::from_index(idx) {
                    self.camera_view = view;
                    // Lift atmospheric fog ceiling in Tactical Overview Map so the full 2.4 km grid
                    // stays crisp from 1.9 km altitude.
                    self.scene.fog = match view {
                        PartitionCameraView::Flyover => Some(Fog::new(0x203247, 720.0, 2600.0)),
                        PartitionCameraView::TacticalOverviewMap => {
                            Some(Fog::new(0x1a2a3d, 2600.0, 6200.0))
                        }
                    };
                    self.sync_tactical_overlays();
                }
            }
            ("load-radius", ControlInput::Slider(v)) if v.is_finite() => {
                self.load_radius = v.clamp(LOAD_RADIUS_RANGE.0, LOAD_RADIUS_RANGE.1);
                self.update_streaming_radii();
            }
            ("hlod-distance", ControlInput::Slider(v)) if v.is_finite() => {
                self.hlod_distance = v.clamp(HLOD_DIST_RANGE.0, HLOD_DIST_RANGE.1);
                self.update_streaming_radii();
            }
            ("fly-speed", ControlInput::Slider(v)) if v.is_finite() => {
                self.fly_speed = v.clamp(FLY_SPEED_RANGE.0, FLY_SPEED_RANGE.1);
            }
            ("pause-flyover", ControlInput::Toggle(on)) => {
                self.pause_flyover = on;
            }
            ("show-cell-grid", ControlInput::Toggle(on)) => {
                self.show_cell_grid = on;
                self.sync_tactical_overlays();
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        let stats = self.partition.stats();
        let origin = self.scene.world_origin().as_dvec3();
        vec![
            Readout::new("Detail Cells", stats.loaded_detail.to_string()),
            Readout::new("HLOD Cells", stats.hlod_proxies.to_string()),
            Readout::new("Unloaded Cells", stats.unloaded.to_string()),
            Readout::new("Active Nodes", self.scene.graph().len().to_string()),
            Readout::new(
                "World Origin (km)",
                format!("({:.2}, {:.2}) km", origin.x * 1.0e-3, origin.z * 1.0e-3),
            ),
        ]
    }

    fn camera(&self, aspect: f32) -> Option<Camera> {
        let safe_aspect = if aspect.is_finite() && aspect > 0.05 {
            aspect
        } else {
            16.0 / 9.0
        };
        match self.camera_view {
            PartitionCameraView::Flyover => {
                let (obs_pos, obs_fwd) = self.observer_pose();
                let eye = DVec3::new(obs_pos.x, obs_pos.y * f64::from(self.zoom_scale), obs_pos.z);
                let target = eye + obs_fwd.as_dvec3() * 320.0;
                Some(
                    PerspectiveCamera::new(0.70, safe_aspect, 1.5, 3400.0)
                        .look_at_f64(eye, target)
                        .into_camera(),
                )
            }
            PartitionCameraView::TacticalOverviewMap => {
                let alt = 1920.0 * f64::from(self.zoom_scale);
                let tilt_z = 620.0 * f64::from(self.zoom_scale);
                let yaw = f64::from(self.yaw_offset);
                let eye = DVec3::new(
                    ARCHIPELAGO_CENTER.x + tilt_z * yaw.sin(),
                    alt,
                    ARCHIPELAGO_CENTER.z + tilt_z * yaw.cos(),
                );
                let target = DVec3::new(ARCHIPELAGO_CENTER.x, 0.0, ARCHIPELAGO_CENTER.z + 20.0);
                Some(
                    PerspectiveCamera::new(0.72, safe_aspect, 8.0, 5600.0)
                        .look_at_f64(eye, target)
                        .into_camera(),
                )
            }
        }
    }

    fn gesture(&mut self, gesture: Gesture) -> bool {
        match gesture {
            Gesture::Orbit { dx, dy } if dx.is_finite() && dy.is_finite() => {
                self.yaw_offset -= dx * 0.005;
                self.pitch_offset = (self.pitch_offset - dy * 0.004).clamp(-0.65, 0.45);
                true
            }
            Gesture::Zoom { factor } if factor.is_finite() && factor > 0.0 => {
                self.zoom_scale = (self.zoom_scale * factor).clamp(0.45, 2.1);
                true
            }
            Gesture::Home => {
                self.yaw_offset = 0.0;
                self.pitch_offset = 0.0;
                self.zoom_scale = 1.0;
                true
            }
            _ => false,
        }
    }

    fn anti_aliasing(&self) -> Option<AntiAliasing> {
        Some(AntiAliasing::Taa)
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn showcase_populates_three_tiers_at_100_km_origin_and_rests_when_paused() {
        let mut demo = WorldPartitionShowcase::new();
        let stats = demo.partition.stats();
        assert_eq!(stats.total_cells, 144);
        assert!(stats.loaded_detail > 0, "expected detailed inner ring");
        assert!(stats.hlod_proxies > 0, "expected amber HLOD middle ring");
        assert!(stats.unloaded > 0, "expected unloaded outer grid");
        assert_eq!(
            stats.loaded_detail + stats.hlod_proxies + stats.unloaded,
            144
        );

        let origin = demo.scene().world_origin().as_dvec3();
        assert!(origin.x >= 100_000.0 && origin.z >= 100_000.0);

        // Step 3.0 seconds of flyover and confirm floating WorldOrigin rebases across cells.
        for _ in 0..180 {
            demo.step(1.0 / 60.0);
        }
        let moved_origin = demo.scene().world_origin().as_dvec3();
        assert_ne!(origin, moved_origin, "expected floating WorldOrigin rebase");

        // Pause flyover and drain any remaining budget steps -> must settle to 0% GPU idle!
        demo.apply("pause-flyover", ControlInput::Toggle(true));
        for _ in 0..32 {
            demo.step(1.0 / 60.0);
        }
        assert!(
            !demo.is_animating(),
            "paused showcase must stop animating once streaming settles"
        );
    }

    #[test]
    fn showcase_replay_and_tactical_overview_camera_are_deterministic() {
        let mut a = WorldPartitionShowcase::new();
        let mut b = WorldPartitionShowcase::new();
        for _ in 0..60 {
            a.step(1.0 / 60.0);
            b.step(1.0 / 60.0);
        }
        assert_eq!(a.readouts(), b.readouts());

        a.apply("camera-view", ControlInput::Choice(1));
        let cam = a.camera(16.0 / 9.0);
        assert!(cam.is_some_and(|c| c.eye_f64().y > 1500.0));
    }
}
