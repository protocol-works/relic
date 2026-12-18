//! Feature scene `living-water`: sunlit stone courtyard pool with dual-layer underwater
//! Voronoi caustics, Beer-Lambert depth absorption, shoreline contact foam, and GPU vertex-shader
//! wind-swaying instanced foliage (`foliage-wind` & `water-caustics`).

use std::f32::consts::TAU;

#[cfg(feature = "water-ripples")]
use relic_core::WaterRippleImpulse;
#[cfg(feature = "foliage-wind")]
use relic_core::WindConfig;
use relic_core::glam::{Quat, Vec2, Vec3};
use relic_core::{
    AmbientLight, AtmosphereConfig, BoxGeometry, Camera, CylinderGeometry, DirectionalLight,
    Geometry, HemisphereLight, InstancedMesh, Mesh, MeshData, NodeId, PerspectiveCamera, Ray,
    Scene, SphereGeometry, StandardMaterial, Texture2D, Transform, Vertex, Water, WaterSurface,
    WaveLayer, math::hash,
};

use super::{Control, ControlInput, FeatureInfo, FeatureScene, Readout};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x5c8ab8;
const POOL_WIDTH: f32 = 8.4;
const POOL_DEPTH: f32 = 6.8;

const WIND_RANGE: (f32, f32) = (0.0, 1.2);
const GUST_RANGE: (f32, f32) = (0.5, 6.0);
const CAUSTICS_RANGE: (f32, f32) = (0.0, 2.0);
const FOAM_RANGE: (f32, f32) = (0.0, 1.5);
const REFRACTION_RANGE: (f32, f32) = (0.0, 1.0);

const DEFAULT_WIND: f32 = 0.42;
const DEFAULT_GUST_SPEED: f32 = 2.6;
const DEFAULT_CAUSTICS: f32 = 1.15;
const DEFAULT_FOAM: f32 = 0.85;
const DEFAULT_REFRACTION: f32 = 0.85;
const RAINDROP_INTERVAL: f32 = 0.42;
const RIPPLE_SETTLE_SECONDS: f32 = 4.0;

const CAMERA_OPTIONS: &[&str] = &["Poolside", "Underwater"];

/// Camera vantage point for [`LivingWater`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum CameraView {
    /// Host orbit camera looking down into the sunlit pool.
    #[default]
    Poolside,
    /// Submerged camera looking upward through Snell's window and Total Internal Reflection.
    Underwater,
}

impl CameraView {
    const fn index(self) -> usize {
        match self {
            Self::Poolside => 0,
            Self::Underwater => 1,
        }
    }

    const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::Poolside),
            1 => Some(Self::Underwater),
            _ => None,
        }
    }

    const fn label(self) -> &'static str {
        CAMERA_OPTIONS[self.index()]
    }
}

/// Rooted multi-blade grass / reed tuft mesh with base anchored at `y = 0.0` and tips up to
/// `y = 1.0`, with `uv.y` rising from `0.0` (root) to `1.0` (tip) so GPU vertex-shader wind
/// bends stems smoothly while locking roots to the ground.
fn reed_tuft_geometry() -> Geometry {
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let blades = 7_usize;
    let segs = 4_usize;
    for b in 0..blades {
        let angle = (b as f32 / blades as f32) * TAU + hash(b as i32, 11) * 0.4;
        let lean = 0.12 + hash(b as i32, 12) * 0.16;
        let height = 0.72 + hash(b as i32, 13) * 0.48;
        let width = 0.055 + hash(b as i32, 14) * 0.025;
        let ox = angle.cos() * 0.08;
        let oz = angle.sin() * 0.08;
        let dir = Vec3::new(angle.cos(), 0.0, angle.sin());
        let side = Vec3::new(-angle.sin(), 0.0, angle.cos());
        let base_idx = verts.len() as u16;

        for s in 0..=segs {
            let t = s as f32 / segs as f32;
            let y = t * height;
            let arch = t * t * lean;
            let half_w = width * (1.0 - t * 0.88);
            let center = Vec3::new(ox, y, oz) + dir * arch;
            let normal = (dir * 0.35 + Vec3::Y * 0.93).normalize().to_array();
            let left = (center - side * half_w).to_array();
            let right = (center + side * half_w).to_array();
            verts.push(Vertex::new(left, normal, [0.0, t]));
            verts.push(Vertex::new(right, normal, [1.0, t]));
        }
        for s in 0..segs {
            let r0 = base_idx + (s as u16) * 2;
            let r1 = r0 + 2;
            indices.extend_from_slice(&[r0, r0 + 1, r1 + 1, r0, r1 + 1, r1]);
        }
    }
    Geometry::custom(MeshData::new(verts, indices))
}

/// Rooted layered foliage canopy mesh (`y = 0.0..1.9`) for swaying courtyard trees & shrubs.
fn canopy_geometry() -> Geometry {
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let tiers = [
        (0.00_f32, 0.82_f32, 0.92_f32, 0.0_f32),
        (0.45_f32, 0.66_f32, 0.90_f32, 0.45_f32),
        (0.90_f32, 0.48_f32, 0.88_f32, 0.90_f32),
    ];
    let sides = 8_usize;
    for (tier_y, radius, tier_h, twist) in tiers {
        let base_ring = verts.len() as u16;
        let v_bot = (tier_y / 1.9).clamp(0.0, 1.0);
        let v_top = ((tier_y + tier_h) / 1.9).clamp(0.0, 1.0);
        for i in 0..sides {
            let a = (i as f32 / sides as f32) * TAU + twist;
            let (sa, ca) = a.sin_cos();
            let pos = [ca * radius, tier_y, sa * radius];
            let n = Vec3::new(ca, 0.55, sa).normalize().to_array();
            verts.push(Vertex::new(pos, n, [i as f32 / sides as f32, v_bot]));
        }
        let apex_idx = verts.len() as u16;
        verts.push(Vertex::new(
            [0.0, tier_y + tier_h, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, v_top],
        ));
        for i in 0..sides {
            let next = (i + 1) % sides;
            let i0 = base_ring + i as u16;
            let i1 = base_ring + next as u16;
            indices.extend_from_slice(&[i0, i1, apex_idx]);
        }
    }
    Geometry::custom(MeshData::new(verts, indices))
}

/// Sunlit botanical pool demonstrating opt-in GPU vertex-shader foliage wind (`foliage-wind`)
/// and animated dual-layer Voronoi underwater caustics + shoreline foam (`water-caustics`).
#[derive(Clone, Debug)]
pub struct LivingWater {
    scene: Scene,
    water_node: NodeId,
    wind_strength: f32,
    gust_speed: f32,
    caustics: f32,
    shoreline_foam: f32,
    refraction: f32,
    interactive_ripples: bool,
    raindrops: bool,
    raindrop_timer: f32,
    raindrop_index: i32,
    ripple_count: u32,
    ripple_settle_time: f32,
    camera_view: CameraView,
    animate: bool,
}

impl Default for LivingWater {
    fn default() -> Self {
        Self::new()
    }
}

impl LivingWater {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "living-water",
        title: "Wind & Water",
        summary: "GPU vertex-shader foliage wind surrounding a sunlit stone pool with interactive \
                  2D shallow-water ripples (click the water or enable raindrops), analytic \
                  Snell's-law refraction, underwater Snell's-window Total Internal Reflection, \
                  dual-layer Voronoi caustics, Beer-Lambert absorption, and shoreline foam.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 0.35, 0.0),
            yaw: 0.42,
            pitch: 0.44,
            distance: 11.2,
            fov_y: 0.62,
        },
    };

    /// Builds the sunlit courtyard pool and instanced swaying foliage.
    pub fn new() -> Self {
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_atmosphere(AtmosphereConfig::daylight())
            .with_ambient_light(AmbientLight::new(0xcce4ff, 0.24))
            .with_hemisphere_light(HemisphereLight::new(0x9ed4ff, 0x5d5646, 0.36))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(0.55, 0.85, 0.42), 2.8)
                    .with_color_hex(0xfff5e0)
                    .with_csm(3, 42.0)
                    .with_cast_shadow(true),
            );
        scene.studio_fill_intensity = 0.0;

        #[cfg(feature = "foliage-wind")]
        {
            scene.wind = WindConfig::new()
                .with_direction(Vec3::new(1.0, 0.0, 0.35))
                .with_strength(DEFAULT_WIND)
                .with_gust_speed(DEFAULT_GUST_SPEED)
                .with_gust_frequency(0.42)
                .with_turbulence(0.55);
        }

        // Pool floor mosaic texture so underwater refraction & caustics read crisply.
        let pool_tile_tex = scene.add_texture(Texture2D::checkerboard(256, 8, 0xd8cdb8, 0xb9aa90));
        let stone_tex = scene.add_texture(Texture2D::checkerboard(128, 4, 0xc9beaa, 0xb8ab95));

        let pool_bed_mat = StandardMaterial::dielectric_hex(0xe8dfd0, 0.82)
            .with_albedo_map(pool_tile_tex)
            .with_uv_scale(6.0, 5.0);
        let stone_mat = StandardMaterial::dielectric_hex(0xd4cab8, 0.78)
            .with_albedo_map(stone_tex)
            .with_uv_scale(4.0, 4.0);
        let wet_rock_mat = StandardMaterial::dielectric_hex(0x7c7262, 0.72).with_wetness(0.32);
        let terrace_mat = StandardMaterial::dielectric_hex(0x9c927d, 0.88);
        let soil_mat = StandardMaterial::dielectric_hex(0x4b4234, 0.94);

        // Deep pool bed (`y = -1.35`).
        scene.add(
            Mesh::new(BoxGeometry::new(POOL_WIDTH, 0.25, POOL_DEPTH), pool_bed_mat)
                .with_name("PoolFloor")
                .with_xyz(0.0, -1.48, 0.0),
        );

        // Stepped underwater shelves so depth absorption, caustics, and foam vary across the pool.
        scene.add(
            Mesh::new(BoxGeometry::new(POOL_WIDTH - 0.1, 0.75, 1.55), pool_bed_mat)
                .with_name("ShallowShelfNorth")
                .with_xyz(0.0, -0.98, -POOL_DEPTH * 0.5 + 0.82),
        );
        scene.add(
            Mesh::new(BoxGeometry::new(2.2, 1.12, 2.3), pool_bed_mat)
                .with_name("ShallowStepWest")
                .with_xyz(-POOL_WIDTH * 0.5 + 1.15, -0.80, 1.65),
        );

        // Pool inner walls & warm travertine coping rim.
        let wall_h = 1.65;
        let wall_y = -0.58;
        let wall_t = 0.45;
        for (name, w, d, x, z) in [
            (
                "PoolWallNorth",
                POOL_WIDTH + wall_t * 2.0,
                wall_t,
                0.0,
                -POOL_DEPTH * 0.5 - wall_t * 0.5,
            ),
            (
                "PoolWallSouth",
                POOL_WIDTH + wall_t * 2.0,
                wall_t,
                0.0,
                POOL_DEPTH * 0.5 + wall_t * 0.5,
            ),
            (
                "PoolWallWest",
                wall_t,
                POOL_DEPTH,
                -POOL_WIDTH * 0.5 - wall_t * 0.5,
                0.0,
            ),
            (
                "PoolWallEast",
                wall_t,
                POOL_DEPTH,
                POOL_WIDTH * 0.5 + wall_t * 0.5,
                0.0,
            ),
        ] {
            scene.add(
                Mesh::new(BoxGeometry::new(w, wall_h, d), stone_mat)
                    .with_name(name)
                    .with_xyz(x, wall_y, z),
            );
        }

        // Surrounding courtyard terrace slabs framing the sunken pool.
        for (name, w, d, x, z) in [
            ("TerraceNorth", 26.0, 9.0, 0.0, -POOL_DEPTH * 0.5 - 4.95),
            ("TerraceSouth", 26.0, 9.0, 0.0, POOL_DEPTH * 0.5 + 4.95),
            (
                "TerraceWest",
                9.0,
                POOL_DEPTH + 0.9,
                -POOL_WIDTH * 0.5 - 4.95,
                0.0,
            ),
            (
                "TerraceEast",
                9.0,
                POOL_DEPTH + 0.9,
                POOL_WIDTH * 0.5 + 4.95,
                0.0,
            ),
        ] {
            scene.add(
                Mesh::new(BoxGeometry::new(w, 0.35, d), terrace_mat)
                    .with_name(name)
                    .with_xyz(x, -0.02, z),
            );
        }

        // River boulders & stepping stones piercing the waterline to showcase shoreline foam.
        let boulders = [
            (Vec3::new(-2.1, -0.22, -1.6), Vec3::new(0.95, 0.62, 0.82)),
            (Vec3::new(1.85, -0.18, -1.9), Vec3::new(0.72, 0.52, 0.68)),
            (Vec3::new(2.35, -0.35, 1.35), Vec3::new(1.10, 0.72, 0.90)),
            (Vec3::new(-1.35, -0.45, 1.45), Vec3::new(0.65, 0.42, 0.58)),
            (Vec3::new(0.15, -0.62, -0.35), Vec3::new(0.85, 0.48, 0.78)),
        ];
        for (i, (pos, scale)) in boulders.into_iter().enumerate() {
            scene.add(
                Mesh::new(SphereGeometry::new(1.0, 24), wet_rock_mat)
                    .with_name(format!("PoolBoulder{i}"))
                    .with_transform(
                        Transform::from_translation(pos)
                            .with_rotation(Quat::from_rotation_y(i as f32 * 0.9))
                            .with_scale(scale),
                    ),
            );
        }

        // Corner planter soil beds around the pool perimeter.
        for (i, (x, z)) in [
            (-5.4, -4.2),
            (5.4, -4.2),
            (-5.4, 4.2),
            (5.4, 4.2),
            (0.0, -4.9),
        ]
        .into_iter()
        .enumerate()
        {
            scene.add(
                Mesh::new(BoxGeometry::new(2.8, 0.14, 2.2), soil_mat)
                    .with_name(format!("PlanterBed{i}"))
                    .with_xyz(x, 0.16, z),
            );
        }

        // Instanced GPU wind-swaying reeds & tall meadow grass around the pool banks.
        let reed_mat = StandardMaterial::dielectric_hex(0x4f8c38, 0.62)
            .with_double_sided(true)
            .with_translucency(0.32, 0x7ac738);
        #[cfg(feature = "foliage-wind")]
        let reed_mat = reed_mat.with_wind_sway(1.25);

        let reed_total = 34 * 2 + 26 * 2;
        let mut reeds = InstancedMesh::new(reed_tuft_geometry(), reed_mat, reed_total);
        let mut idx = 0_usize;
        for side in 0..4 {
            let count = if side < 2 { 34 } else { 26 };
            for i in 0..count {
                let u = (i as f32 + 0.5) / count as f32 - 0.5;
                let seed = idx as i32;
                let jitter_a = (hash(seed, 1) - 0.5) * 0.42;
                let jitter_b = hash(seed, 2) * 1.15;
                let (x, z) = match side {
                    0 => (
                        u * (POOL_WIDTH + 2.8) + jitter_a,
                        -POOL_DEPTH * 0.5 - 0.65 - jitter_b,
                    ),
                    1 => (
                        u * (POOL_WIDTH + 2.8) + jitter_a,
                        POOL_DEPTH * 0.5 + 0.65 + jitter_b,
                    ),
                    2 => (
                        -POOL_WIDTH * 0.5 - 0.65 - jitter_b,
                        u * (POOL_DEPTH + 1.8) + jitter_a,
                    ),
                    _ => (
                        POOL_WIDTH * 0.5 + 0.65 + jitter_b,
                        u * (POOL_DEPTH + 1.8) + jitter_a,
                    ),
                };
                let scale_h = 0.85 + hash(seed, 3) * 0.75;
                let scale_w = 0.85 + hash(seed, 4) * 0.45;
                let yaw = hash(seed, 5) * TAU;
                let tint = if hash(seed, 6) > 0.5 {
                    [0.24, 0.48, 0.09]
                } else {
                    [0.34, 0.56, 0.11]
                };
                reeds.set_transform_at(
                    idx,
                    Transform::from_translation(Vec3::new(x, 0.15, z))
                        .with_rotation(Quat::from_rotation_y(yaw))
                        .with_scale(Vec3::new(scale_w, scale_h, scale_w)),
                );
                reeds.set_color_at(idx, tint);
                idx += 1;
            }
        }
        scene.add_instanced_mesh(reeds);

        // Instanced swaying courtyard trees (trunks + leafy canopies).
        let tree_positions = [
            Vec3::new(-5.8, 0.18, -4.3),
            Vec3::new(-4.3, 0.18, -4.8),
            Vec3::new(0.2, 0.18, -5.2),
            Vec3::new(4.6, 0.18, -4.7),
            Vec3::new(6.0, 0.18, -3.9),
            Vec3::new(-6.0, 0.18, 0.8),
            Vec3::new(6.1, 0.18, 1.2),
            Vec3::new(-5.5, 0.18, 4.4),
            Vec3::new(5.4, 0.18, 4.3),
        ];

        let trunk_mat = StandardMaterial::dielectric_hex(0x634832, 0.90);
        #[cfg(feature = "foliage-wind")]
        let trunk_mat = trunk_mat.with_wind_sway(0.18);
        let mut trunks = InstancedMesh::new(
            CylinderGeometry::new(0.10, 0.15, 1.5, 12),
            trunk_mat,
            tree_positions.len(),
        );

        let canopy_mat =
            StandardMaterial::dielectric_hex(0x3a7d34, 0.68).with_translucency(0.28, 0x62b832);
        #[cfg(feature = "foliage-wind")]
        let canopy_mat = canopy_mat.with_wind_sway(0.75);
        let mut canopies = InstancedMesh::new(canopy_geometry(), canopy_mat, tree_positions.len());

        for (i, pos) in tree_positions.into_iter().enumerate() {
            let s = 0.88 + hash(i as i32, 21) * 0.42;
            let yaw = hash(i as i32, 22) * TAU;
            trunks.set_transform_at(
                i,
                Transform::from_translation(pos + Vec3::Y * (0.72 * s))
                    .with_rotation(Quat::from_rotation_y(yaw))
                    .with_scale(Vec3::splat(s)),
            );
            let foliage_tint = if i % 2 == 0 {
                [0.16, 0.46, 0.13]
            } else {
                [0.22, 0.54, 0.16]
            };
            canopies.set_transform_at(
                i,
                Transform::from_translation(pos + Vec3::Y * (1.18 * s))
                    .with_rotation(Quat::from_rotation_y(yaw))
                    .with_scale(Vec3::new(s * 1.15, s * 1.25, s * 1.15)),
            );
            canopies.set_color_at(i, foliage_tint);
        }
        scene.add_instanced_mesh(trunks);
        scene.add_instanced_mesh(canopies);

        // Sunlit water surface with animated caustics, shoreline foam, and interactive ripples.
        let water_node = scene.add_water(
            Water::new(POOL_WIDTH, POOL_DEPTH)
                .with_name("CourtyardPool")
                .with_position(Vec3::new(0.0, 0.0, 0.0))
                .with_surface(Self::make_surface(
                    DEFAULT_CAUSTICS,
                    DEFAULT_FOAM,
                    DEFAULT_REFRACTION,
                    true,
                )),
        );

        Self {
            scene,
            water_node,
            wind_strength: DEFAULT_WIND,
            gust_speed: DEFAULT_GUST_SPEED,
            caustics: DEFAULT_CAUSTICS,
            shoreline_foam: DEFAULT_FOAM,
            refraction: DEFAULT_REFRACTION,
            interactive_ripples: true,
            raindrops: true,
            raindrop_timer: RAINDROP_INTERVAL * 0.85,
            raindrop_index: 0,
            ripple_count: 0,
            ripple_settle_time: 0.0,
            camera_view: CameraView::Poolside,
            animate: true,
        }
    }

    fn make_surface(
        caustics: f32,
        shoreline_foam: f32,
        refraction: f32,
        interactive_ripples: bool,
    ) -> WaterSurface {
        let surface = WaterSurface::lake()
            .with_layer(
                0,
                WaveLayer::new(Vec2::new(1.0, 0.35), 3.6, 0.38).with_strength(0.65),
            )
            .with_layer(
                1,
                WaveLayer::new(Vec2::new(-0.45, 1.0), 1.9, 0.26).with_strength(0.45),
            )
            .with_colors_hex(0x6fe8d8, 0x0a4d64)
            .with_clarity(2.8)
            .with_shore_softness(0.22)
            .with_distortion(refraction)
            .with_roughness(0.09);
        #[cfg(feature = "water-caustics")]
        let surface = surface
            .with_caustics(caustics)
            .with_shoreline_foam(shoreline_foam);
        #[cfg(not(feature = "water-caustics"))]
        let _ = (caustics, shoreline_foam);
        #[cfg(feature = "water-ripples")]
        let surface = surface
            .with_ripples_sim(interactive_ripples)
            .with_ripple_damping(0.986);
        #[cfg(not(feature = "water-ripples"))]
        let _ = interactive_ripples;
        surface
    }

    fn sync_params(&mut self) {
        #[cfg(feature = "foliage-wind")]
        {
            self.scene.wind.strength = self.wind_strength;
            self.scene.wind.gust_speed = self.gust_speed;
        }
        if let Some(entry) = self.scene.water_mut(self.water_node) {
            entry.surface = Self::make_surface(
                self.caustics,
                self.shoreline_foam,
                self.refraction,
                self.interactive_ripples,
            );
        }
    }

    fn drop_ripple(&mut self, world_x: f32, world_z: f32, radius: f32, strength: f32) {
        #[cfg(feature = "water-ripples")]
        self.scene.push_water_ripple(WaterRippleImpulse::new(
            [world_x, world_z],
            radius,
            strength,
        ));
        #[cfg(not(feature = "water-ripples"))]
        let _ = (world_x, world_z, radius, strength);
        self.ripple_count = self.ripple_count.saturating_add(1);
    }
}

impl FeatureScene for LivingWater {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn camera(&self, aspect: f32) -> Option<Camera> {
        match self.camera_view {
            CameraView::Poolside => None,
            CameraView::Underwater => Some(
                PerspectiveCamera::new(1.02, aspect, 0.08, 120.0)
                    .look_at(Vec3::new(0.0, -0.98, 2.55), Vec3::new(0.0, 0.92, -0.85))
                    .into_camera(),
            ),
        }
    }

    fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let dt = dt.min(0.25);
        if self.animate {
            self.scene.time += dt;
            if self.interactive_ripples && self.raindrops {
                self.raindrop_timer += dt;
                while self.raindrop_timer >= RAINDROP_INTERVAL {
                    self.raindrop_timer -= RAINDROP_INTERVAL;
                    let seed = self.raindrop_index;
                    self.raindrop_index = self.raindrop_index.wrapping_add(1);
                    let margin_x = POOL_WIDTH * 0.5 - 0.85;
                    let margin_z = POOL_DEPTH * 0.5 - 0.85;
                    let x = (hash(seed, 41) * 2.0 - 1.0) * margin_x;
                    let z = (hash(seed, 42) * 2.0 - 1.0) * margin_z;
                    let radius = 0.24 + hash(seed, 43) * 0.10;
                    let strength = -(0.38 + hash(seed, 44) * 0.22);
                    self.drop_ripple(x, z, radius, strength);
                }
            }
        } else if self.ripple_settle_time > 0.0 {
            self.scene.time += dt;
            self.ripple_settle_time = (self.ripple_settle_time - dt).max(0.0);
        }
    }

    fn is_animating(&self) -> bool {
        self.animate || self.ripple_settle_time > 0.0
    }

    fn click(&mut self, ray: &Ray) -> bool {
        if !self.interactive_ripples || ray.dir.y.abs() < 1e-5 {
            return false;
        }
        let t = -ray.origin.y / ray.dir.y;
        if t <= 0.0 {
            return false;
        }
        let hit = ray.origin + ray.dir * t;
        if hit.x.abs() <= POOL_WIDTH * 0.5 && hit.z.abs() <= POOL_DEPTH * 0.5 {
            self.drop_ripple(hit.x, hit.z, 0.28, -0.55);
            self.ripple_settle_time = RIPPLE_SETTLE_SECONDS;
            return true;
        }
        false
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::choice("camera", "Camera", CAMERA_OPTIONS, self.camera_view.index())
                .with_hint("Switch between poolside overview and underwater Snell's window"),
            Control::toggle(
                "interactive_ripples",
                "Interactive ripples",
                self.interactive_ripples,
            )
            .with_hint("2D shallow-water ripple sim (click pool to drop ripples)"),
            Control::toggle("raindrops", "Raindrops", self.raindrops)
                .with_hint("Periodic raindrop impulses while animating"),
            Control::slider(
                "refraction",
                "Refraction",
                self.refraction,
                REFRACTION_RANGE.0,
                REFRACTION_RANGE.1,
            ),
            Control::slider(
                "wind_strength",
                "Wind strength",
                self.wind_strength,
                WIND_RANGE.0,
                WIND_RANGE.1,
            ),
            Control::slider(
                "gust_speed",
                "Gust speed",
                self.gust_speed,
                GUST_RANGE.0,
                GUST_RANGE.1,
            ),
            Control::slider(
                "caustics",
                "Caustics",
                self.caustics,
                CAUSTICS_RANGE.0,
                CAUSTICS_RANGE.1,
            ),
            Control::slider(
                "shoreline_foam",
                "Shoreline foam",
                self.shoreline_foam,
                FOAM_RANGE.0,
                FOAM_RANGE.1,
            ),
            Control::toggle("animate", "Animate wind & water", self.animate),
        ]
    }

    fn apply(&mut self, id: &str, input: ControlInput<'_>) {
        match (id, input) {
            ("camera", ControlInput::Choice(idx)) => {
                if let Some(view) = CameraView::from_index(idx) {
                    self.camera_view = view;
                }
            }
            ("interactive_ripples", ControlInput::Toggle(on)) => {
                self.interactive_ripples = on;
                self.sync_params();
            }
            ("raindrops", ControlInput::Toggle(on)) => {
                self.raindrops = on;
            }
            ("refraction", ControlInput::Slider(v)) if v.is_finite() => {
                self.refraction = v.clamp(REFRACTION_RANGE.0, REFRACTION_RANGE.1);
                self.sync_params();
            }
            ("wind_strength", ControlInput::Slider(v)) if v.is_finite() => {
                self.wind_strength = v.clamp(WIND_RANGE.0, WIND_RANGE.1);
                self.sync_params();
            }
            ("gust_speed", ControlInput::Slider(v)) if v.is_finite() => {
                self.gust_speed = v.clamp(GUST_RANGE.0, GUST_RANGE.1);
                self.sync_params();
            }
            ("caustics", ControlInput::Slider(v)) if v.is_finite() => {
                self.caustics = v.clamp(CAUSTICS_RANGE.0, CAUSTICS_RANGE.1);
                self.sync_params();
            }
            ("shoreline_foam", ControlInput::Slider(v)) if v.is_finite() => {
                self.shoreline_foam = v.clamp(FOAM_RANGE.0, FOAM_RANGE.1);
                self.sync_params();
            }
            ("animate", ControlInput::Toggle(on)) => {
                self.animate = on;
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new("Camera", self.camera_view.label()),
            Readout::new(
                "Ripples",
                if self.interactive_ripples {
                    format!("{} drops", self.ripple_count)
                } else {
                    String::from("Off")
                },
            ),
            Readout::new("Refraction", format!("{:.2}", self.refraction)),
            Readout::new("Wind", format!("{:.2} m", self.wind_strength)),
            Readout::new("Caustics", format!("{:.2}", self.caustics)),
            Readout::new("Foam", format!("{:.2}", self.shoreline_foam)),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clicking_pool_drops_ripple_and_toggles_update_surface() {
        let mut scene = LivingWater::new();
        scene.apply("animate", ControlInput::Toggle(false));
        assert!(!scene.is_animating());

        // Clicking straight down onto the center of the pool at y = 0.
        let hit_ray = Ray::new(Vec3::new(0.5, 4.0, -0.5), Vec3::NEG_Y);
        assert!(scene.click(&hit_ray));
        assert!(scene.is_animating());
        #[cfg(feature = "water-ripples")]
        {
            assert_eq!(scene.scene().water_ripples().len(), 1);
            assert!(scene.scene().waters()[0].surface.ripples_sim);
        }

        // Clicking outside the pool does not consume the click.
        let miss_ray = Ray::new(Vec3::new(12.0, 4.0, 0.0), Vec3::NEG_Y);
        assert!(!scene.click(&miss_ray));

        // Disabling interactive ripples turns off the water surface flag.
        scene.apply("interactive_ripples", ControlInput::Toggle(false));
        assert!(!scene.click(&hit_ray));
        #[cfg(feature = "water-ripples")]
        assert!(!scene.scene().waters()[0].surface.ripples_sim);
    }
}
