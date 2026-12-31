//! Feature scene `gpu-driven-world`: a monumental fortified golden-hour colonnade & temple city
//! containing **25,000** (switchable `5k / 15k / 25k`) heterogeneous multi-material, 3-LOD
//! architectural props (fluted columns, gilded obelisks, sculpted amphora urns, vaulted arches,
//! carved monolith steles, and sanctuary braziers across 16 distinct procedural textures) behind
//! towering stone occluder walls — demonstrating single-pass GPU frustum + `HiZPyramid` occlusion
//! + LOD compaction into **1** bindless `multi_draw_indexed_indirect(_count)` draw call.

mod assets;
mod cull_eval;

use relic_core::glam::{Mat4, Vec3};
use relic_core::{
    Aabb, AmbientLight, AtmosphereConfig, Camera, DirectionalLight, Frustum, HemisphereLight,
    InstancedMesh, LineSegments, Mesh, NodeId, Projection, Scene, SphereGeometry, StandardMaterial,
    Transform, transform_aabb,
};

use self::assets::{
    CITY_PROP_TEXTURE_COUNT, PROP_ARCHETYPE_COUNT, city_prop_textures,
    populate_fortress_architecture, prop_archetype_lods,
};
use self::cull_eval::{
    SoftwareWallDepthGrid, build_frustum_wireframe_vertices, deterministic_prop_placement,
    format_thousands,
};
use super::{
    Control, ControlInput, Detail, FeatureGpuDrivenBindless, FeatureInfo, FeatureScene,
    FeatureSsao, FeatureToneMapping, Gesture, Readout,
};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x1b2838;
const DENSITY_LABELS: [&str; 3] = ["5k", "15k", "25k"];
const LOD_DISTANCES: [f32; 3] = [26.0, 58.0, 108.0];
const MATERIAL_VARIANTS_PER_ARCHETYPE: usize = 8;
const PROP_BATCH_COUNT: usize = PROP_ARCHETYPE_COUNT * MATERIAL_VARIANTS_PER_ARCHETYPE;

const HOME_FOCUS: Vec3 = Vec3::new(0.0, 4.1, -9.0);
const HOME_YAW: f32 = 0.05;
const HOME_PITCH: f32 = 0.035;
const HOME_DISTANCE: f32 = 34.5;
const HOME_FOV_Y: f32 = 0.66;

const CUTAWAY_FOCUS: Vec3 = Vec3::new(-1.5, 2.8, -22.0);
const CUTAWAY_YAW: f32 = 0.84;
const CUTAWAY_PITCH: f32 = 0.52;
const CUTAWAY_DISTANCE: f32 = 76.0;

/// Selectable total prop density in [`GpuDrivenWorld`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PropDensity {
    /// `5,000` heterogeneous multi-material temple props.
    FiveK,
    /// `15,000` heterogeneous multi-material temple props.
    FifteenK,
    /// `25,000` heterogeneous multi-material temple props (default).
    #[default]
    TwentyFiveK,
}

impl PropDensity {
    const ALL: [Self; 3] = [Self::FiveK, Self::FifteenK, Self::TwentyFiveK];

    /// Total number of prop instances placed for this density preset.
    #[inline]
    pub const fn count(self) -> usize {
        match self {
            Self::FiveK => 5_000,
            Self::FifteenK => 15_000,
            Self::TwentyFiveK => 25_000,
        }
    }

    #[inline]
    const fn index(self) -> usize {
        match self {
            Self::FiveK => 0,
            Self::FifteenK => 1,
            Self::TwentyFiveK => 2,
        }
    }
}

#[derive(Clone, Debug)]
struct PropBatchPool {
    node: NodeId,
    all_matrices: Vec<Mat4>,
    all_bounds: Vec<Aabb>,
    counts_by_density: [usize; 3],
}

/// Interactive fortified colonnade & sunken temple city showcasing unified GPU-driven frustum +
/// `HiZPyramid` occlusion + LOD culling into one bindless `multi_draw_indexed_indirect` dispatch.
#[derive(Clone, Debug)]
pub struct GpuDrivenWorld {
    scene: Scene,
    batches: Vec<PropBatchPool>,
    occluder_walls: Vec<Aabb>,
    frustum_lines_node: Option<NodeId>,
    frozen_beacon_node: Option<NodeId>,
    density: PropDensity,
    user_picked_density: bool,
    hiz_occlusion: bool,
    frustum_cull: bool,
    freeze_cull_camera: bool,
    frozen_camera: Option<Camera>,
    auto_pivoted_on_freeze: bool,
    orbit_focus: Vec3,
    orbit_yaw: f32,
    orbit_pitch: f32,
    orbit_distance: f32,
    cached_total: u32,
    cached_visible: u32,
    cached_frustum_culled: u32,
    cached_hiz_culled: u32,
}

impl Default for GpuDrivenWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuDrivenWorld {
    /// Registry metadata for `--scene gpu-driven-world`.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "gpu-driven-world",
        title: "GPU-Driven World",
        summary: "25,000 heterogeneous 3-LOD columns, obelisks, amphora urns, triumphal arches, \
                  steles, and braziers across 16 procedural stone & bronze textures behind \
                  towering fortified citadel walls — GPU frustum- and Hi-Z occlusion-culled (>65% \
                  occluded) and compacted into 1 bindless multi-draw indirect call.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: HOME_FOCUS,
            yaw: HOME_YAW,
            pitch: HOME_PITCH,
            distance: HOME_DISTANCE,
            fov_y: HOME_FOV_Y,
        },
    };

    /// Builds the fortified golden-hour temple city at `25,000` props (`PropDensity::TwentyFiveK`).
    pub fn new() -> Self {
        let mut world = Self {
            scene: Scene::new(),
            batches: Vec::with_capacity(PROP_BATCH_COUNT),
            occluder_walls: Vec::new(),
            frustum_lines_node: None,
            frozen_beacon_node: None,
            density: PropDensity::TwentyFiveK,
            user_picked_density: false,
            hiz_occlusion: true,
            frustum_cull: true,
            freeze_cull_camera: false,
            frozen_camera: None,
            auto_pivoted_on_freeze: false,
            orbit_focus: HOME_FOCUS,
            orbit_yaw: HOME_YAW,
            orbit_pitch: HOME_PITCH,
            orbit_distance: HOME_DISTANCE,
            cached_total: 0,
            cached_visible: 0,
            cached_frustum_culled: 0,
            cached_hiz_culled: 0,
        };
        world.build_city();
        world.apply_density_slices();
        world.refresh_cull_readouts();
        world
    }

    /// Total active props in the temple city (`5,000`, `15,000`, or `25,000`).
    #[inline]
    pub const fn total_props(&self) -> u32 {
        self.cached_total
    }

    /// Props surviving frustum and (when enabled) Hi-Z wall-occlusion culling.
    #[inline]
    pub const fn visible_props(&self) -> u32 {
        self.cached_visible
    }

    /// Props rejected by 6-plane camera frustum culling.
    #[inline]
    pub const fn frustum_culled_props(&self) -> u32 {
        self.cached_frustum_culled
    }

    /// Frustum-visible props rejected by Hi-Z stone-wall occlusion culling.
    #[inline]
    pub const fn hiz_occluded_props(&self) -> u32 {
        self.cached_hiz_culled
    }

    /// Fraction (`0.0..=1.0`) of [`Self::total_props`] occluded by Hi-Z behind the fortress walls.
    #[inline]
    pub fn occluded_ratio(&self) -> f32 {
        if self.cached_total == 0 {
            0.0
        } else {
            (self.cached_hiz_culled as f32) / (self.cached_total as f32)
        }
    }

    fn compute_camera(&self, aspect: f32) -> Camera {
        let clean_aspect = if aspect.is_finite() && aspect > 0.05 {
            aspect
        } else {
            16.0 / 9.0
        };
        let cp = self.orbit_pitch.cos();
        let eye = self.orbit_focus
            + Vec3::new(
                self.orbit_yaw.sin() * cp,
                self.orbit_pitch.sin(),
                self.orbit_yaw.cos() * cp,
            ) * self.orbit_distance;
        Camera::perspective(
            Vec3::new(eye.x, eye.y.max(1.2), eye.z),
            self.orbit_focus,
            Vec3::Y,
            HOME_FOV_Y,
            clean_aspect,
            0.4,
            320.0,
        )
    }

    fn active_cull_camera(&self) -> Camera {
        if self.freeze_cull_camera
            && let Some(cam) = self.frozen_camera
        {
            return cam;
        }
        self.compute_camera(16.0 / 9.0)
    }

    fn is_near_home_pose(&self) -> bool {
        (self.orbit_yaw - HOME_YAW).abs() < 0.04
            && (self.orbit_pitch - HOME_PITCH).abs() < 0.04
            && (self.orbit_distance - HOME_DISTANCE).abs() < 1.0
            && self.orbit_focus.distance(HOME_FOCUS) < 0.5
    }

    fn build_city(&mut self) {
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0xd9e4f5, 0.17))
            .with_hemisphere_light(HemisphereLight::new(0x9fc4f8, 0x5c4734, 0.42))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(0.56, 0.58, 0.59).normalize(), 2.85)
                    .with_color_hex(0xffdaa8)
                    .with_csm(3, 150.0)
                    .with_cast_shadow(true),
            );
        scene.studio_fill_intensity = 0.0;
        scene.set_atmosphere(Some(
            AtmosphereConfig::golden_hour()
                .with_turbidity(2.35)
                .with_rayleigh(1.22)
                .with_mie_coefficient(0.0036)
                .with_mie_directional_g(0.76)
                .with_exposure(0.74),
        ));

        self.occluder_walls = populate_fortress_architecture(&mut scene);

        // Frozen cull-camera marker & golden frustum wireframe (hidden until Freeze Cull Camera).
        let beacon = scene.add(
            Mesh::new(
                SphereGeometry::new(0.55, 16),
                StandardMaterial::from_hex(0xffcc4d)
                    .with_metallic(0.6)
                    .with_roughness(0.22)
                    .with_emissive(1.4),
            )
            .with_name("FrozenCullCameraBeacon")
            .with_transform(Transform::from_xyz(0.0, -60.0, 0.0).with_scale(Vec3::splat(0.001)))
            .with_cast_shadow(false)
            .with_pickable(false),
        );
        let frustum_lines = scene.add_lines(
            LineSegments::new(&[], [1.0, 0.82, 0.25, 1.0]).with_name("FrozenCullCameraFrustum"),
        );
        self.frozen_beacon_node = Some(beacon);
        self.frustum_lines_node = Some(frustum_lines);

        // Author 25,000 deterministic heterogeneous multi-material props distributed into 48
        // 3-LOD `InstancedMesh` batches (`6` archetypes × `8` material/texture variants).
        let prop_tex_ids: Vec<_> = city_prop_textures()
            .iter()
            .map(|t| scene.add_texture(t.clone()))
            .collect();
        let archetype_lods = prop_archetype_lods();
        let local_aabbs: [Aabb; PROP_ARCHETYPE_COUNT] = std::array::from_fn(|a| {
            archetype_lods[a][0]
                .local_aabb()
                .unwrap_or_else(|| Aabb::new(Vec3::new(-0.5, 0.0, -0.5), Vec3::new(0.5, 2.5, 0.5)))
        });

        let mut mats_per_batch: Vec<Vec<Mat4>> = (0..PROP_BATCH_COUNT)
            .map(|_| Vec::with_capacity(560))
            .collect();
        let mut bounds_per_batch: Vec<Vec<Aabb>> = (0..PROP_BATCH_COUNT)
            .map(|_| Vec::with_capacity(560))
            .collect();
        let mut tier_checkpoints = [[0_usize; 3]; PROP_BATCH_COUNT];

        let max_total = PropDensity::TwentyFiveK.count();
        for i in 0..max_total {
            let (arch, mat_var, xf) = deterministic_prop_placement(i);
            let batch_idx = arch * MATERIAL_VARIANTS_PER_ARCHETYPE + mat_var;
            let world_box = transform_aabb(local_aabbs[arch], xf);
            mats_per_batch[batch_idx].push(xf);
            bounds_per_batch[batch_idx].push(world_box);

            let next_i = i + 1;
            for (d_idx, density) in PropDensity::ALL.into_iter().enumerate() {
                if next_i == density.count() {
                    for b in 0..PROP_BATCH_COUNT {
                        tier_checkpoints[b][d_idx] = mats_per_batch[b].len();
                    }
                }
            }
        }

        self.batches.clear();
        for (arch, [lod0, lod1, lod2]) in archetype_lods.iter().enumerate() {
            for var in 0..MATERIAL_VARIANTS_PER_ARCHETYPE {
                let batch_idx = arch * MATERIAL_VARIANTS_PER_ARCHETYPE + var;
                let tex_slot = (arch * 3 + var * 2) % CITY_PROP_TEXTURE_COUNT;
                let metallic = if tex_slot == 8 || tex_slot == 13 {
                    0.56
                } else if var % 4 == 3 {
                    0.22
                } else {
                    0.06
                };
                let roughness = 0.28 + (var % 5) as f32 * 0.10;
                let mat = StandardMaterial::from_hex(0xffffff)
                    .with_albedo_map(prop_tex_ids[tex_slot])
                    .with_metallic(metallic)
                    .with_roughness(roughness)
                    .with_rim(0.24);

                let inst_mesh = InstancedMesh::from_matrices(
                    lod0.clone(),
                    mat,
                    mats_per_batch[batch_idx].clone(),
                )
                .with_name(format!("TempleCityProps_{arch}_{var}"))
                .with_lod_level(LOD_DISTANCES[0], lod1.clone())
                .with_lod_level(LOD_DISTANCES[1], lod2.clone())
                .with_cast_shadow(false)
                .with_receive_shadow(true)
                .with_pickable(false);

                let node = scene.add_instanced_mesh(inst_mesh);
                self.batches.push(PropBatchPool {
                    node,
                    all_matrices: std::mem::take(&mut mats_per_batch[batch_idx]),
                    all_bounds: std::mem::take(&mut bounds_per_batch[batch_idx]),
                    counts_by_density: tier_checkpoints[batch_idx],
                });
            }
        }

        self.scene = scene;
    }

    fn apply_density_slices(&mut self) {
        let d_idx = self.density.index();
        for pool in &self.batches {
            let take_n = pool.counts_by_density[d_idx].min(pool.all_matrices.len());
            if let Some(inst) = self.scene.instanced_mesh_mut(pool.node)
                && inst.instance_count() != take_n
            {
                let old_n = inst.instance_count();
                inst.set_instance_count(take_n);
                if take_n > old_n {
                    let src = &pool.all_matrices[..take_n];
                    inst.update_matrices(|idx, m| {
                        if idx >= old_n {
                            *m = src[idx];
                        }
                    });
                }
            }
        }
    }

    fn sync_frozen_frustum_gizmo(&mut self) {
        let active_frozen = self.frozen_camera.filter(|_| self.freeze_cull_camera);
        if let Some(beacon) = self.frozen_beacon_node
            && let Some(tf) = self.scene.graph_mut().transform_mut(beacon)
        {
            *tf = match active_frozen {
                Some(cam) => Transform::from_translation(cam.eye).with_scale(Vec3::ONE),
                None => Transform::from_xyz(0.0, -60.0, 0.0).with_scale(Vec3::splat(0.001)),
            };
        }
        if let Some(lines_node) = self.frustum_lines_node
            && let Some(entry) = self.scene.lines_mut(lines_node)
        {
            entry.vertices.clear();
            if let Some(cam) = active_frozen {
                build_frustum_wireframe_vertices(&cam, 118.0, &mut entry.vertices);
            }
        }
    }

    fn refresh_cull_readouts(&mut self) {
        let d_idx = self.density.index();
        let cull_cam = self.active_cull_camera();
        let frustum = Frustum::from_camera(&cull_cam);
        let z_near = match cull_cam.projection {
            Projection::Perspective { near, .. }
            | Projection::AsymmetricPerspective { near, .. } => near.max(0.05),
            Projection::Orthographic { near, .. } => near,
        };
        let wall_grid = self
            .hiz_occlusion
            .then(|| SoftwareWallDepthGrid::build(&cull_cam, z_near, &self.occluder_walls));

        let mut total = 0_u32;
        let mut visible = 0_u32;
        let mut frustum_culled = 0_u32;
        let mut hiz_culled = 0_u32;

        for pool in &self.batches {
            let take_n = pool.counts_by_density[d_idx].min(pool.all_bounds.len());
            for aabb in &pool.all_bounds[..take_n] {
                total += 1;
                if self.frustum_cull && !frustum.intersects_aabb(aabb) {
                    frustum_culled += 1;
                    continue;
                }
                if let Some(ref grid) = wall_grid
                    && grid.is_aabb_occluded(aabb, !self.frustum_cull || self.freeze_cull_camera)
                {
                    hiz_culled += 1;
                    continue;
                }
                visible += 1;
            }
        }

        self.cached_total = total;
        self.cached_visible = visible;
        self.cached_frustum_culled = frustum_culled;
        self.cached_hiz_culled = hiz_culled;
    }
}

impl FeatureScene for GpuDrivenWorld {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn is_animating(&self) -> bool {
        false
    }

    fn set_detail(&mut self, detail: Detail) {
        if self.user_picked_density {
            return;
        }
        let next = match detail {
            Detail::Low => PropDensity::FiveK,
            Detail::Balanced => PropDensity::FifteenK,
            Detail::High => PropDensity::TwentyFiveK,
        };
        if next != self.density {
            self.density = next;
            self.apply_density_slices();
            self.refresh_cull_readouts();
        }
    }

    fn camera(&self, aspect: f32) -> Option<Camera> {
        Some(self.compute_camera(aspect))
    }

    fn gesture(&mut self, gesture: Gesture) -> bool {
        let handled = match gesture {
            Gesture::Orbit { dx, dy } => {
                self.auto_pivoted_on_freeze = false;
                self.orbit_yaw -= dx * 0.006;
                self.orbit_pitch = (self.orbit_pitch + dy * 0.006).clamp(0.02, 1.32);
                true
            }
            Gesture::Pan {
                dx,
                dy,
                viewport_height,
            } => {
                self.auto_pivoted_on_freeze = false;
                let right = Vec3::new(self.orbit_yaw.cos(), 0.0, -self.orbit_yaw.sin());
                let forward = Vec3::new(-self.orbit_yaw.sin(), 0.0, -self.orbit_yaw.cos());
                let scale = self.orbit_distance / viewport_height.max(1.0);
                self.orbit_focus += right * (-dx * scale) + forward * (dy * scale);
                self.orbit_focus.x = self.orbit_focus.x.clamp(-55.0, 55.0);
                self.orbit_focus.z = self.orbit_focus.z.clamp(-110.0, 24.0);
                true
            }
            Gesture::Zoom { factor } => {
                self.auto_pivoted_on_freeze = false;
                self.orbit_distance = (self.orbit_distance * factor).clamp(8.0, 145.0);
                true
            }
            Gesture::Home => {
                self.auto_pivoted_on_freeze = false;
                self.orbit_focus = HOME_FOCUS;
                self.orbit_yaw = HOME_YAW;
                self.orbit_pitch = HOME_PITCH;
                self.orbit_distance = HOME_DISTANCE;
                true
            }
        };
        if handled && !self.freeze_cull_camera {
            self.refresh_cull_readouts();
        }
        handled
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn ssao(&self) -> Option<FeatureSsao> {
        Some(FeatureSsao {
            enabled: true,
            radius: 0.65,
            intensity: 1.05,
            bent_normals: true,
            specular_occlusion: 0.70,
        })
    }

    fn gpu_driven_bindless(&self) -> Option<FeatureGpuDrivenBindless> {
        Some(FeatureGpuDrivenBindless {
            frustum_cull: self.frustum_cull,
            hiz_occlusion: self.hiz_occlusion,
            lod_distances: LOD_DISTANCES,
            freeze_cull_camera: self.freeze_cull_camera,
            frozen_camera: self.frozen_camera.filter(|_| self.freeze_cull_camera),
        })
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::toggle("hiz-occlusion", "GPU Hi-Z Occlusion", self.hiz_occlusion)
                .with_hint("Reject props hidden behind stone walls via HiZPyramid"),
            Control::toggle("frustum-culling", "Frustum Culling", self.frustum_cull)
                .with_hint("Reject props outside the 6 camera frustum planes"),
            Control::toggle(
                "freeze-cull-camera",
                "Freeze Cull Camera",
                self.freeze_cull_camera,
            )
            .with_hint("Lock cull frustum & Hi-Z depth to inspect culled wall shadow"),
            Control::choice(
                "instance-density",
                "Instance Density",
                &DENSITY_LABELS,
                self.density.index(),
            )
            .with_hint("Total multi-material 3-LOD temple props in 1 MDI draw"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("hiz-occlusion", ControlInput::Toggle(on)) => {
                if self.hiz_occlusion != on {
                    self.hiz_occlusion = on;
                    self.refresh_cull_readouts();
                }
            }
            ("frustum-culling", ControlInput::Toggle(on)) => {
                if self.frustum_cull != on {
                    self.frustum_cull = on;
                    self.refresh_cull_readouts();
                }
            }
            ("freeze-cull-camera", ControlInput::Toggle(on)) => {
                if self.freeze_cull_camera != on {
                    if on {
                        let latch = self.compute_camera(16.0 / 9.0);
                        let near_home = self.is_near_home_pose();
                        self.freeze_cull_camera = true;
                        self.frozen_camera = Some(latch);
                        if near_home {
                            // Pivot to an elevated oblique cutaway side-overview so both interactive
                            // clicks and headless `--set freeze-cull-camera=on` immediately reveal
                            // the frozen golden frustum and culled Hi-Z shadow behind the walls!
                            self.orbit_focus = CUTAWAY_FOCUS;
                            self.orbit_yaw = CUTAWAY_YAW;
                            self.orbit_pitch = CUTAWAY_PITCH;
                            self.orbit_distance = CUTAWAY_DISTANCE;
                            self.auto_pivoted_on_freeze = true;
                        }
                    } else {
                        self.freeze_cull_camera = false;
                        self.frozen_camera = None;
                        if self.auto_pivoted_on_freeze {
                            self.orbit_focus = HOME_FOCUS;
                            self.orbit_yaw = HOME_YAW;
                            self.orbit_pitch = HOME_PITCH;
                            self.orbit_distance = HOME_DISTANCE;
                            self.auto_pivoted_on_freeze = false;
                        }
                    }
                    self.sync_frozen_frustum_gizmo();
                    self.refresh_cull_readouts();
                }
            }
            ("instance-density", ControlInput::Choice(idx)) => {
                if let Some(&next) = PropDensity::ALL.get(idx) {
                    self.user_picked_density = true;
                    if next != self.density {
                        self.density = next;
                        self.apply_density_slices();
                        self.refresh_cull_readouts();
                    }
                }
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        let occluded_pct = self.occluded_ratio() * 100.0;
        let mdi_calls = if self.cached_visible > 0 { "1" } else { "0" };
        vec![
            Readout::new("Total Props", format_thousands(self.cached_total)),
            Readout::new("Visible (Hi-Z)", format_thousands(self.cached_visible)),
            Readout::new("Occluded %", format!("{occluded_pct:.1}%")),
            Readout::new("MDI Draw Calls", mdi_calls),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_city_places_25k_multi_material_props_with_over_60_percent_hiz_occlusion() {
        let city = GpuDrivenWorld::new();
        assert!(
            !city.is_animating(),
            "gpu-driven-world must rest at 0% GPU when idle"
        );
        assert_eq!(city.total_props(), 25_000);
        assert!(
            city.occluded_ratio() > 0.60,
            "expected > 60% Hi-Z occlusion behind stone walls, got {:.1}% ({} / {})",
            city.occluded_ratio() * 100.0,
            city.hiz_occluded_props(),
            city.total_props(),
        );
        assert_eq!(
            city.visible_props() + city.frustum_culled_props() + city.hiz_occluded_props(),
            city.total_props()
        );

        let readouts = city.readouts();
        assert_eq!(readouts[0].label, "Total Props");
        assert_eq!(readouts[0].value, "25,000");
        assert_eq!(readouts[1].label, "Visible (Hi-Z)");
        assert_eq!(readouts[2].label, "Occluded %");
        assert_eq!(readouts[3].label, "MDI Draw Calls");
        assert_eq!(readouts[3].value, "1");
    }

    #[test]
    fn controls_toggle_hiz_frustum_freeze_camera_and_density_cleanly() {
        let mut city = GpuDrivenWorld::new();
        let vis_default = city.visible_props();
        let hiz_default = city.hiz_occluded_props();
        assert!(hiz_default > 15_000);

        city.apply("hiz-occlusion", ControlInput::Toggle(false));
        assert_eq!(city.hiz_occluded_props(), 0);
        assert_eq!(city.visible_props(), vis_default + hiz_default);

        city.apply("frustum-culling", ControlInput::Toggle(false));
        assert_eq!(city.frustum_culled_props(), 0);
        assert_eq!(city.visible_props(), 25_000);

        city.apply("hiz-occlusion", ControlInput::Toggle(true));
        city.apply("frustum-culling", ControlInput::Toggle(true));
        assert_eq!(city.visible_props(), vis_default);

        city.apply("freeze-cull-camera", ControlInput::Toggle(true));
        let req = city.gpu_driven_bindless().expect("bindless cull config");
        assert!(req.freeze_cull_camera);
        assert!(req.frozen_camera.is_some());
        let frozen_vis = city.visible_props();

        // Orbiting while frozen moves the render camera without changing the frozen cull set.
        assert!(city.gesture(Gesture::Orbit {
            dx: 120.0,
            dy: 40.0
        }));
        assert_eq!(city.visible_props(), frozen_vis);

        city.apply("instance-density", ControlInput::Choice(0));
        assert_eq!(city.total_props(), 5_000);
        assert!(city.occluded_ratio() > 0.60);

        city.apply("instance-density", ControlInput::Choice(1));
        assert_eq!(city.total_props(), 15_000);
        assert!(city.occluded_ratio() > 0.60);
    }
}
