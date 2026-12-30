//! Feature scene `biome-scatter`: sunlit golden-hour alpine valley & terraced hillside showcasing
//! deterministic PCG multi-layer biome & foliage scattering ([`BiomeScatterer`], [`ScatterLayer`],
//! [`ScatterRule`], [`PoissonDisk2D`], [`ExclusionZone`]), automatic camera-distance
//! [`LodHandoffSplit`] from near 3D [`InstancedMesh`] trees to distant hemioctahedral
//! [`OctahedralImpostor`] trees with hysteresis, and unified gust + vortex [`ScatterWindField`].

use relic_core::color::{hex_rgb, srgb_to_linear};
use relic_core::glam::{Vec2, Vec3};
use relic_core::{
    BiomeLayerKind, BiomeScatterer, Camera, DetailMap, ExclusionZone, ImpostorInstance,
    LodHandoffSplit, MaterialLayer, NodeId, ScatterInstance, ScatterLayer, ScatterRule,
    ScatterWindField, Scene, StandardMaterial, TextureId,
};

use super::{
    AntiAliasing, Control, ControlInput, Detail, FeatureFroxelFog, FeatureInfo, FeatureScene,
    FeatureSsao, FeatureToneMapping, Gesture, LightShafts, Readout,
};
use crate::perf::CameraPreset;

#[path = "biome_scatter/assets.rs"]
mod assets;
#[path = "biome_scatter/stage.rs"]
mod stage;
#[path = "biome_scatter/terrain.rs"]
mod terrain;

use stage::{build_alpine_stage, build_wind_field, sync_static_layer};
use terrain::{
    SCATTER_EXTENT, WAYMARKER_XZ, sample_valley_height, sample_valley_normal,
    trail_flower_exclusion, trail_tree_exclusion, trail_understory_exclusion,
};

const BACKGROUND_HEX: u32 = 0x26354a;

const DENSITY_RANGE: (f32, f32) = (0.15, 1.00);
const TIMBERLINE_RANGE: (f32, f32) = (10.0, 42.0);
const MAX_SLOPE_DEG_RANGE: (f32, f32) = (14.0, 52.0);
const WIND_GUSTS_RANGE: (f32, f32) = (0.0, 2.0);
const HANDOFF_DIST_RANGE: (f32, f32) = (15.0, 165.0);

const DEFAULT_TREE_DENSITY: f32 = 0.88;
const DEFAULT_TIMBERLINE: f32 = 24.5;
const DEFAULT_MAX_SLOPE_DEG: f32 = 34.0;
const DEFAULT_WIND_GUSTS: f32 = 0.85;
const DEFAULT_HANDOFF_DIST: f32 = 58.0;
const HYSTERESIS_BAND: f32 = 7.0;
const INITIAL_BIOME_SEED: u64 = 372_026;

const NEAR_HIGHLIGHT_TINT: [f32; 3] = [0.22, 1.38, 0.92];
const FAR_HIGHLIGHT_TINT: [f32; 3] = [1.58, 0.50, 0.18];
const NEUTRAL_TINT: [f32; 3] = [1.0, 1.0, 1.0];

/// Sunlit golden-hour alpine valley demonstrating deterministic PCG biome scattering, winding
/// stone-trail exclusion zones, inter-layer trunk/boulder footprint clearance, hysteresis-free
/// 3D `InstancedMesh` ↔ `OctahedralImpostor` LOD handoff, and unified gust + vortex wind.
#[derive(Clone, Debug)]
pub struct BiomeScatterVista {
    scene: Scene,
    valley_node: NodeId,
    valley_albedo: TextureId,
    valley_normal: TextureId,
    valley_rough: TextureId,
    valley_detail: TextureId,
    pine_mesh_node: NodeId,
    birch_mesh_node: NodeId,
    pine_impostor_node: NodeId,
    birch_impostor_node: NodeId,
    boulder_node: NodeId,
    shrub_node: NodeId,
    flower_node: NodeId,

    pine_instances: Vec<ScatterInstance>,
    birch_instances: Vec<ScatterInstance>,
    boulder_instances: Vec<ScatterInstance>,
    shrub_instances: Vec<ScatterInstance>,
    flower_instances: Vec<ScatterInstance>,

    pine_lod: LodHandoffSplit,
    birch_lod: LodHandoffSplit,
    impostor_scratch: Vec<ImpostorInstance>,
    wind_field: ScatterWindField,

    seed: u64,
    tree_density: f32,
    timberline: f32,
    max_slope_deg: f32,
    wind_gusts: f32,
    handoff_distance: f32,
    highlight_lod: bool,
    detail_scale: f32,

    orbit_yaw: f32,
    orbit_pitch: f32,
    orbit_distance: f32,
    orbit_focus: Vec3,
}

impl Default for BiomeScatterVista {
    fn default() -> Self {
        Self::new()
    }
}

impl BiomeScatterVista {
    /// Registry metadata for `biome-scatter`.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "biome-scatter",
        title: "Biome Scatter",
        summary: "Deterministic PCG alpine biome scatterer & automatic impostor LOD handoff: \
                  O(N) Bridson Poisson-disk layers (pines, golden birches, mossy boulders, \
                  understory shrubs, wildflowers) respecting slope, timberline, inter-layer \
                  trunk clearance, and a winding stone-path ExclusionZone, seamlessly handing \
                  off near 3D InstancedMesh trees to memoized hemioctahedral impostors.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(-0.5, 11.2, 4.0),
            yaw: 0.12,
            pitch: 0.032,
            distance: 48.0,
            fov_y: 0.62,
        },
    };

    /// Builds the sunlit alpine valley, winding stone trail, waymarker cairn, multi-layer biome
    /// scatter, and near-mesh ↔ far-impostor LOD partition.
    pub fn new() -> Self {
        let handles = build_alpine_stage();
        let home = Self::INFO.home;
        let wind_field = build_wind_field(DEFAULT_WIND_GUSTS, 0.0);

        let mut demo = Self {
            scene: handles.scene,
            valley_node: handles.valley_node,
            valley_albedo: handles.valley_albedo,
            valley_normal: handles.valley_normal,
            valley_rough: handles.valley_rough,
            valley_detail: handles.valley_detail,
            pine_mesh_node: handles.pine_mesh_node,
            birch_mesh_node: handles.birch_mesh_node,
            pine_impostor_node: handles.pine_impostor_node,
            birch_impostor_node: handles.birch_impostor_node,
            boulder_node: handles.boulder_node,
            shrub_node: handles.shrub_node,
            flower_node: handles.flower_node,
            pine_instances: Vec::new(),
            birch_instances: Vec::new(),
            boulder_instances: Vec::new(),
            shrub_instances: Vec::new(),
            flower_instances: Vec::new(),
            pine_lod: LodHandoffSplit::new(),
            birch_lod: LodHandoffSplit::new(),
            impostor_scratch: Vec::new(),
            wind_field,
            seed: INITIAL_BIOME_SEED,
            tree_density: DEFAULT_TREE_DENSITY,
            timberline: DEFAULT_TIMBERLINE,
            max_slope_deg: DEFAULT_MAX_SLOPE_DEG,
            wind_gusts: DEFAULT_WIND_GUSTS,
            handoff_distance: DEFAULT_HANDOFF_DIST,
            highlight_lod: false,
            detail_scale: 1.0,
            orbit_yaw: home.yaw,
            orbit_pitch: home.pitch,
            orbit_distance: home.distance,
            orbit_focus: home.focus,
        };
        demo.sync_valley_snowline();
        demo.rebuild_scatter();
        demo.sync_wind();
        demo
    }

    fn camera_eye(&self) -> Vec3 {
        let cp = self.orbit_pitch.cos();
        let offset = Vec3::new(
            self.orbit_yaw.sin() * cp,
            self.orbit_pitch.sin(),
            self.orbit_yaw.cos() * cp,
        ) * self.orbit_distance;
        let mut eye = self.orbit_focus + offset;
        let ground = sample_valley_height(eye.x.clamp(-125.0, 125.0), eye.z.clamp(-125.0, 125.0));
        if eye.y < ground + 2.2 {
            eye.y = ground + 2.2;
        }
        eye
    }

    fn sync_valley_snowline(&mut self) {
        let snow_mat = StandardMaterial::new([1.0; 3], 0.0, 0.84)
            .with_albedo_map(self.valley_albedo)
            .with_normal_map(self.valley_normal)
            .with_roughness_map(self.valley_rough)
            .with_detail_map(
                DetailMap::new(self.valley_detail)
                    .with_uv_scale(46.0, 46.0)
                    .with_albedo_strength(0.36)
                    .with_normal_strength(0.68),
            )
            .with_rim(0.0)
            .with_layer(
                MaterialLayer::snow(0.95)
                    .with_height_band(self.timberline + 0.8, 6.0)
                    .with_blend_contrast(0.78)
                    .with_noise(0.14, 0.52),
            );
        if let Some(slot) = self.scene.material_mut(self.valley_node) {
            *slot = snow_mat;
        }
    }

    fn rebuild_scatter(&mut self) {
        let surface = |x: f32, z: f32| (sample_valley_height(x, z), sample_valley_normal(x, z));
        let max_slope_rad = self.max_slope_deg.to_radians();
        let boulder_slope_rad = (self.max_slope_deg + 3.0).min(38.0).to_radians();
        let shrub_slope_rad = (self.max_slope_deg + 2.0).min(42.0).to_radians();
        let flower_slope_rad = (self.max_slope_deg - 4.0).max(12.0).to_radians();

        let waymarker_clear = ExclusionZone::circle(WAYMARKER_XZ, 5.6);
        let overlook_clear = ExclusionZone::circle(Vec2::new(6.5, 46.5), 8.5);
        let density_eff = (self.tree_density * self.detail_scale).clamp(0.10, 1.0);
        let tree_spacing = 4.05 / self.detail_scale.sqrt().max(0.55);

        let trees_layer = ScatterLayer::canopy_trees(tree_spacing)
            .with_footprint_radius(0.92)
            .with_rule(
                ScatterRule::new()
                    .with_elevation_range(0.5, self.timberline)
                    .with_elevation_falloff(3.2)
                    .with_max_slope(max_slope_rad)
                    .with_slope_falloff(5.0_f32.to_radians())
                    .with_density(density_eff)
                    .with_moisture_noise(0.16, 0.022)
                    .with_scale_range(0.80, 1.34)
                    .with_normal_align(0.11)
                    .with_tint_variation(0.15)
                    .with_exclusion(trail_tree_exclusion())
                    .with_exclusion(overlook_clear),
            );

        // Boulders stay in the valley meadow & sub-alpine belt (never floating high on snowy cliffs).
        let boulders_layer = ScatterLayer::mossy_boulders(7.2 / self.detail_scale.sqrt().max(0.6))
            .with_footprint_radius(1.15)
            .with_prior_clearance(0.35)
            .with_rule(
                ScatterRule::new()
                    .with_elevation_range(0.5, self.timberline + 1.2)
                    .with_elevation_falloff(2.5)
                    .with_max_slope(boulder_slope_rad)
                    .with_density(0.68)
                    .with_moisture_noise(0.28, 0.032)
                    .with_scale_range(0.62, 1.38)
                    .with_normal_align(0.45)
                    .with_tint_variation(0.18)
                    .with_exclusion(trail_understory_exclusion()),
            );

        let shrubs_layer = ScatterLayer::understory_bushes(3.1 / self.detail_scale.sqrt().max(0.6))
            .with_footprint_radius(0.48)
            .with_prior_clearance(0.22)
            .with_rule(
                ScatterRule::new()
                    .with_elevation_range(0.5, self.timberline + 0.8)
                    .with_max_slope(shrub_slope_rad)
                    .with_density((0.55 + 0.45 * density_eff).clamp(0.2, 1.0))
                    .with_moisture_noise(0.32, 0.035)
                    .with_scale_range(0.72, 1.22)
                    .with_normal_align(0.32)
                    .with_base_tint_hex(0x78a452)
                    .with_tint_variation(0.20)
                    .with_exclusion(trail_understory_exclusion()),
            );

        let flowers_layer =
            ScatterLayer::alpine_wildflowers(1.55 / self.detail_scale.sqrt().max(0.6))
                .with_prior_clearance(0.16)
                .with_max_instances(2_800)
                .with_rule(
                    ScatterRule::new()
                        .with_elevation_range(0.5, (self.timberline - 2.0).max(6.0))
                        .with_max_slope(flower_slope_rad)
                        .with_density(0.86)
                        .with_moisture_noise(0.34, 0.046)
                        .with_scale_range(0.68, 1.15)
                        .with_normal_align(0.62)
                        .with_tint_variation(0.16)
                        .with_exclusion(trail_flower_exclusion()),
                );

        let output = BiomeScatterer::centered(Vec2::splat(SCATTER_EXTENT))
            .with_seed(self.seed)
            .with_exclusion(waymarker_clear)
            .with_layer(trees_layer)
            .with_layer(boulders_layer)
            .with_layer(shrubs_layer)
            .with_layer(flowers_layer)
            .scatter(&surface);

        self.pine_instances.clear();
        self.birch_instances.clear();
        for inst in output.instances_of(BiomeLayerKind::CanopyTrees) {
            let elev_ratio = (inst.position.y / self.timberline.max(1.0)).clamp(0.0, 1.0);
            let birch_chance =
                ((0.44 - 0.30 * elev_ratio) + 0.16 * inst.moisture).clamp(0.08, 0.52);
            let roll = (inst.variant_hash & 0xffff) as f32 / 65_535.0;
            if roll < birch_chance {
                self.birch_instances.push(*inst);
            } else {
                self.pine_instances.push(*inst);
            }
        }

        self.boulder_instances = output.instances_of(BiomeLayerKind::MossyBoulders).to_vec();
        self.shrub_instances = output
            .instances_of(BiomeLayerKind::UnderstoryBushes)
            .to_vec();
        self.flower_instances = output
            .instances_of(BiomeLayerKind::AlpineWildflowers)
            .to_vec();

        // Natural alpine meadow palette: golden arnica, blue gentian, cream edelweiss, soft lupine.
        let palette = [
            srgb_to_linear(hex_rgb(0xffc93c)),
            srgb_to_linear(hex_rgb(0x8874f2)),
            srgb_to_linear(hex_rgb(0xfff4d8)),
            srgb_to_linear(hex_rgb(0xe87a90)),
        ];
        for fl in &mut self.flower_instances {
            let swatch = palette[fl.variant_index(palette.len())];
            fl.tint = [
                fl.tint[0] * swatch[0],
                fl.tint[1] * swatch[1],
                fl.tint[2] * swatch[2],
            ];
        }

        sync_static_layer(&mut self.scene, self.boulder_node, &self.boulder_instances);
        sync_static_layer(&mut self.scene, self.shrub_node, &self.shrub_instances);
        sync_static_layer(&mut self.scene, self.flower_node, &self.flower_instances);

        self.pine_lod.reset_hysteresis();
        self.birch_lod.reset_hysteresis();
        self.sync_lod_handoff();
    }

    fn sync_lod_handoff(&mut self) {
        let eye = self.camera_eye();
        self.pine_lod.update(
            &self.pine_instances,
            eye,
            self.handoff_distance,
            HYSTERESIS_BAND,
        );
        self.birch_lod.update(
            &self.birch_instances,
            eye,
            self.handoff_distance,
            HYSTERESIS_BAND,
        );

        let near_mult = if self.highlight_lod {
            NEAR_HIGHLIGHT_TINT
        } else {
            NEUTRAL_TINT
        };
        let far_mult = if self.highlight_lod {
            FAR_HIGHLIGHT_TINT
        } else {
            NEUTRAL_TINT
        };

        if let Some(mesh) = self.scene.instanced_mesh_mut(self.pine_mesh_node) {
            self.pine_lod.sync_near_instanced_mesh(mesh, near_mult);
        }
        if let Some(mesh) = self.scene.instanced_mesh_mut(self.birch_mesh_node) {
            self.birch_lod.sync_near_instanced_mesh(mesh, near_mult);
        }

        self.pine_lod
            .write_far_impostors_tinted(&mut self.impostor_scratch, far_mult);
        if let Some(imp) = self.scene.impostor_mut(self.pine_impostor_node) {
            imp.instances.clear();
            imp.instances.extend_from_slice(&self.impostor_scratch);
        }

        self.birch_lod
            .write_far_impostors_tinted(&mut self.impostor_scratch, far_mult);
        if let Some(imp) = self.scene.impostor_mut(self.birch_impostor_node) {
            imp.instances.clear();
            imp.instances.extend_from_slice(&self.impostor_scratch);
        }

        if self.wind_gusts > 1e-4 {
            self.apply_wind_sway_matrices();
        }
    }

    fn sync_wind(&mut self) {
        let t = self.wind_field.time;
        self.wind_field = build_wind_field(self.wind_gusts, t);
        #[cfg(feature = "foliage-wind")]
        {
            self.scene.wind = self.wind_field.to_wind_config();
        }
        self.apply_wind_sway_matrices();
    }

    fn apply_wind_sway_matrices(&mut self) {
        let wf = &self.wind_field;
        let pine_near = &self.pine_lod.near_mesh_instances;
        if let Some(mesh) = self.scene.instanced_mesh_mut(self.pine_mesh_node) {
            mesh.refit_matrices(|i, mat| {
                if let Some(inst) = pine_near.get(i) {
                    *mat = wf.swayed_matrix(inst, 0.055);
                }
            });
        }
        let birch_near = &self.birch_lod.near_mesh_instances;
        if let Some(mesh) = self.scene.instanced_mesh_mut(self.birch_mesh_node) {
            mesh.refit_matrices(|i, mat| {
                if let Some(inst) = birch_near.get(i) {
                    *mat = wf.swayed_matrix(inst, 0.085);
                }
            });
        }
        let shrubs = &self.shrub_instances;
        if let Some(mesh) = self.scene.instanced_mesh_mut(self.shrub_node) {
            mesh.refit_matrices(|i, mat| {
                if let Some(inst) = shrubs.get(i) {
                    *mat = wf.swayed_matrix(inst, 0.14);
                }
            });
        }
        let flowers = &self.flower_instances;
        if let Some(mesh) = self.scene.instanced_mesh_mut(self.flower_node) {
            mesh.refit_matrices(|i, mat| {
                if let Some(inst) = flowers.get(i) {
                    *mat = wf.swayed_matrix(inst, 0.24);
                }
            });
        }
    }

    /// Total near full-3D tree instances across pine and birch layers.
    pub fn near_tree_count(&self) -> usize {
        self.pine_lod.near_count() + self.birch_lod.near_count()
    }

    /// Total distant hemioctahedral impostor tree instances across pine and birch layers.
    pub fn far_impostor_count(&self) -> usize {
        self.pine_lod.far_count() + self.birch_lod.far_count()
    }
}

impl FeatureScene for BiomeScatterVista {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn set_detail(&mut self, detail: Detail) {
        let scale = match detail {
            Detail::Low => 0.48,
            Detail::Balanced => 0.75,
            Detail::High => 1.0,
        };
        if (self.detail_scale - scale).abs() > 1e-3 {
            self.detail_scale = scale;
            self.rebuild_scatter();
        }
    }

    fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 || self.wind_gusts <= 1e-4 {
            return;
        }
        let clamped = dt.min(0.25);
        self.scene.time += clamped;
        self.wind_field.step(clamped);
        self.apply_wind_sway_matrices();
    }

    fn is_animating(&self) -> bool {
        self.wind_gusts > 1e-4
    }

    fn camera(&self, aspect: f32) -> Option<Camera> {
        let safe_aspect = if aspect.is_finite() && aspect > 0.05 {
            aspect
        } else {
            16.0 / 9.0
        };
        Some(Camera::perspective(
            self.camera_eye(),
            self.orbit_focus,
            Vec3::Y,
            Self::INFO.home.fov_y,
            safe_aspect,
            0.35,
            900.0,
        ))
    }

    fn gesture(&mut self, gesture: Gesture) -> bool {
        match gesture {
            Gesture::Orbit { dx, dy } => {
                if dx.is_finite() && dy.is_finite() {
                    self.orbit_yaw -= dx * 0.0062;
                    self.orbit_pitch = (self.orbit_pitch + dy * 0.0062).clamp(-0.04, 1.25);
                    self.sync_lod_handoff();
                }
                true
            }
            Gesture::Pan {
                dx,
                dy,
                viewport_height,
            } => {
                if dx.is_finite() && dy.is_finite() && viewport_height.is_finite() {
                    let right = Vec3::new(self.orbit_yaw.cos(), 0.0, -self.orbit_yaw.sin());
                    let forward = Vec3::new(-self.orbit_yaw.sin(), 0.0, -self.orbit_yaw.cos());
                    let scale = self.orbit_distance / viewport_height.max(1.0);
                    self.orbit_focus += right * (-dx * scale) + forward * (dy * scale);
                    self.orbit_focus.x = self.orbit_focus.x.clamp(-85.0, 85.0);
                    self.orbit_focus.z = self.orbit_focus.z.clamp(-85.0, 75.0);
                    let gy = sample_valley_height(self.orbit_focus.x, self.orbit_focus.z);
                    self.orbit_focus.y = (gy + 5.5).clamp(2.5, 42.0);
                    self.sync_lod_handoff();
                }
                true
            }
            Gesture::Zoom { factor } => {
                if factor.is_finite() && factor > 0.0 {
                    self.orbit_distance = (self.orbit_distance * factor).clamp(8.0, 185.0);
                    self.sync_lod_handoff();
                }
                true
            }
            Gesture::Home => {
                let home = Self::INFO.home;
                self.orbit_yaw = home.yaw;
                self.orbit_pitch = home.pitch;
                self.orbit_distance = home.distance;
                self.orbit_focus = home.focus;
                self.sync_lod_handoff();
                true
            }
        }
    }

    fn anti_aliasing(&self) -> Option<AntiAliasing> {
        Some(AntiAliasing::Taa)
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn ssao(&self) -> Option<FeatureSsao> {
        Some(FeatureSsao {
            enabled: true,
            radius: 0.90,
            intensity: 1.12,
            bent_normals: true,
            specular_occlusion: 0.68,
        })
    }

    fn froxel_fog(&self) -> Option<FeatureFroxelFog> {
        Some(FeatureFroxelFog {
            density: 0.0011,
            anisotropy: 0.66,
            max_distance: 240.0,
            color: [0.86, 0.73, 0.57],
        })
    }

    fn light_shafts(&self) -> Option<LightShafts> {
        Some(LightShafts {
            intensity: 0.22,
            density: 0.0036,
            max_distance: 160.0,
            anisotropy: 0.74,
            bounds: None,
        })
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::slider(
                "tree-density",
                "Tree Density",
                self.tree_density,
                DENSITY_RANGE.0,
                DENSITY_RANGE.1,
            ),
            Control::slider(
                "timberline",
                "Timberline Elevation",
                self.timberline,
                TIMBERLINE_RANGE.0,
                TIMBERLINE_RANGE.1,
            ),
            Control::slider(
                "max-slope",
                "Max Slope",
                self.max_slope_deg,
                MAX_SLOPE_DEG_RANGE.0,
                MAX_SLOPE_DEG_RANGE.1,
            ),
            Control::slider(
                "wind-gusts",
                "Wind Gusts",
                self.wind_gusts,
                WIND_GUSTS_RANGE.0,
                WIND_GUSTS_RANGE.1,
            ),
            Control::slider(
                "impostor-handoff",
                "Impostor Handoff",
                self.handoff_distance,
                HANDOFF_DIST_RANGE.0,
                HANDOFF_DIST_RANGE.1,
            ),
            Control::toggle("highlight-lod", "Highlight LOD Split", self.highlight_lod).with_hint(
                "Tints near 3D InstancedMesh trees emerald vs far octahedral impostors amber",
            ),
            Control::action("reseed", "Reseed Biome"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("tree-density", ControlInput::Slider(v)) if v.is_finite() => {
                self.tree_density = v.clamp(DENSITY_RANGE.0, DENSITY_RANGE.1);
                self.rebuild_scatter();
            }
            ("timberline", ControlInput::Slider(v)) if v.is_finite() => {
                self.timberline = v.clamp(TIMBERLINE_RANGE.0, TIMBERLINE_RANGE.1);
                self.sync_valley_snowline();
                self.rebuild_scatter();
            }
            ("max-slope", ControlInput::Slider(v)) if v.is_finite() => {
                self.max_slope_deg = v.clamp(MAX_SLOPE_DEG_RANGE.0, MAX_SLOPE_DEG_RANGE.1);
                self.rebuild_scatter();
            }
            ("wind-gusts", ControlInput::Slider(v)) if v.is_finite() => {
                self.wind_gusts = v.clamp(WIND_GUSTS_RANGE.0, WIND_GUSTS_RANGE.1);
                self.sync_wind();
            }
            ("impostor-handoff", ControlInput::Slider(v)) if v.is_finite() => {
                self.handoff_distance = v.clamp(HANDOFF_DIST_RANGE.0, HANDOFF_DIST_RANGE.1);
                self.sync_lod_handoff();
            }
            ("highlight-lod", ControlInput::Toggle(on)) => {
                self.highlight_lod = on;
                self.sync_lod_handoff();
            }
            ("reseed", ControlInput::Action) => {
                self.seed = self.seed.wrapping_add(104_729);
                self.rebuild_scatter();
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        let understory =
            self.boulder_instances.len() + self.shrub_instances.len() + self.flower_instances.len();
        vec![
            Readout::new("Near 3D trees", self.near_tree_count().to_string()),
            Readout::new("Far impostors", self.far_impostor_count().to_string()),
            Readout::new("Understory", understory.to_string()),
            Readout::new(
                "Handoff",
                format!(
                    "{:.0} m (±{:.1} m)",
                    self.handoff_distance,
                    HYSTERESIS_BAND * 0.5
                ),
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn biome_vista_respects_stone_path_handoff_controls_and_zero_wind_idle_rest() {
        let mut vista = BiomeScatterVista::new();
        let total_trees = vista.pine_instances.len() + vista.birch_instances.len();
        assert!(total_trees > 150, "expected dense pine & birch canopy");
        assert_eq!(
            vista.near_tree_count() + vista.far_impostor_count(),
            total_trees
        );
        assert!(vista.near_tree_count() > 15 && vista.far_impostor_count() > 50);

        let path_zone = trail_tree_exclusion();
        for inst in vista.pine_instances.iter().chain(&vista.birch_instances) {
            let xz = Vec2::new(inst.position.x, inst.position.z);
            assert!(!path_zone.contains(xz));
            assert!(inst.position.y <= vista.timberline + 1e-4);
        }

        let near_default = vista.near_tree_count();
        vista.apply("impostor-handoff", ControlInput::Slider(150.0));
        assert!(vista.near_tree_count() > near_default);
        assert_eq!(
            vista.near_tree_count() + vista.far_impostor_count(),
            total_trees
        );

        vista.apply("highlight-lod", ControlInput::Toggle(true));
        assert!(vista.highlight_lod);

        assert!(vista.is_animating());
        vista.apply("wind-gusts", ControlInput::Slider(0.0));
        assert!(!vista.is_animating());

        let prev_seed = vista.seed;
        vista.apply("reseed", ControlInput::Action);
        assert_ne!(vista.seed, prev_seed);
    }
}
