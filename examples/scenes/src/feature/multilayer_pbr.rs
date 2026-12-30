//! Feature scene `multilayer-pbr`: sunlit cobblestone & ruined ashlar sanctuary courtyard
//! showcasing 4-layer height-contrasted PBR material blending ([`MaterialLayer`],
//! [`LayerBlendMode`]) anchored at planetary double-precision [`WorldOrigin`] coordinates
//! (`DVec3(100_000.0, 0.0, 100_000.0)` m vs `(0, 0, 0)` m) with zero `f32` vertex or shadow jitter.

use std::f32::consts::TAU;

use relic_core::glam::{DVec3, Quat, Vec3};
use relic_core::{
    AmbientLight, AtmosphereConfig, BoxGeometry, Camera, CylinderGeometry, DetailMap,
    DirectionalLight, HemisphereLight, LayerBlendMode, MaterialLayer, Mesh, NodeId, Parallax,
    PlaneGeometry, PointLight, Scene, SphereGeometry, SpotLight, StandardMaterial, TextureId,
    TorusGeometry, Transform, WorldOrigin,
};

use super::{
    AntiAliasing, Control, ControlInput, FeatureInfo, FeatureScene, FeatureSsr, FeatureToneMapping,
    Gesture, Readout,
};
use crate::perf::CameraPreset;

#[path = "multilayer_pbr/textures.rs"]
mod textures;

use textures::{
    ashlar_masonry_maps, cobblestone_courtyard_maps, engraved_metal_normal_height,
    granite_rock_maps, mineral_grain_detail,
};

const BACKGROUND_HEX: u32 = 0x1b2738;
const FLOOR_EXTENT: (f32, f32) = (22.0, 20.0);

/// Planetary survey offset (`100,000 m` East, `100,000 m` South): `~141.4 km` from `(0, 0, 0)`,
/// where naive `f32` world coordinates suffer `~8–16 mm` ULP quantization and shadow swimming.
const PLANETARY_ORIGIN: DVec3 = DVec3::new(100_000.0, 0.0, 100_000.0);

const SHARPNESS_RANGE: (f32, f32) = (0.05, 0.98);
const WETNESS_RANGE: (f32, f32) = (0.0, 1.0);
const SLOPE_RANGE: (f32, f32) = (-0.35, 0.75);

const DEFAULT_SHARPNESS: f32 = 0.86;
const DEFAULT_WETNESS: f32 = 0.68;
const DEFAULT_SLOPE: f32 = 0.22;
const ASTROLABE_SPIN_RATE: f32 = 0.42;

/// Sunlit cobblestone sanctuary courtyard demonstrating 4-layer height-blended PBR surfaces
/// (standing puddles on cobbles, cavity wet mud, upward-slope forest moss, elevation-weathered
/// limestone & cavity-oxidized bronze) anchored at planetary `DVec3` [`WorldOrigin`] coordinates.
#[derive(Clone, Debug)]
pub struct MultilayerPbrCourtyard {
    scene: Scene,
    courtyard_root: NodeId,
    puddle_cobble_nodes: Vec<NodeId>,
    mud_cobble_nodes: Vec<NodeId>,
    moss_ashlar_nodes: Vec<NodeId>,
    moss_granite_nodes: Vec<NodeId>,
    weathered_stone_nodes: Vec<NodeId>,
    patina_bronze_nodes: Vec<NodeId>,
    astrolabe_ring: NodeId,
    cobble_albedo: TextureId,
    cobble_normal: TextureId,
    cobble_rough: TextureId,
    granite_albedo: TextureId,
    granite_normal: TextureId,
    ashlar_albedo: TextureId,
    ashlar_normal: TextureId,
    metal_normal: TextureId,
    detail_grain: TextureId,
    sharpness: f32,
    wetness: f32,
    slope_blend: f32,
    planetary_origin: bool,
    animate: bool,
    phase: f32,
    orbit_yaw: f32,
    orbit_pitch: f32,
    orbit_distance: f32,
    orbit_focus: Vec3,
}

impl Default for MultilayerPbrCourtyard {
    fn default() -> Self {
        Self::new()
    }
}

impl MultilayerPbrCourtyard {
    /// Registry metadata for `multilayer-pbr`.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "multilayer-pbr",
        title: "Multi-Layer PBR",
        summary: "Four height-contrasted PBR material layers across a golden-hour cobblestone \
                  courtyard — standing rainwater puddles, cavity wet mud, upward-slope forest \
                  moss, and elevation-weathered ashlar & cavity-patina bronze — anchored at a \
                  100,000 m DVec3 WorldOrigin with zero f32 vertex or shadow jitter.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 1.02, -0.85),
            yaw: 0.18,
            pitch: 0.20,
            distance: 8.2,
            fov_y: 0.60,
        },
    };

    /// Builds the height-blended courtyard anchored at [`PLANETARY_ORIGIN`] (`100,000 m`).
    pub fn new() -> Self {
        let anchor = WorldOrigin::from_dvec3(PLANETARY_ORIGIN);
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_world_origin(anchor)
            .with_atmosphere(
                AtmosphereConfig::golden_hour()
                    .with_turbidity(2.35)
                    .with_rayleigh(1.28)
                    .with_mie_coefficient(0.0045)
                    .with_mie_directional_g(0.76)
                    .with_exposure(0.76),
            )
            .with_ambient_light(AmbientLight::new(0x88a4c8, 0.16))
            .with_hemisphere_light(HemisphereLight::new(0x8bb4e6, 0x2c231a, 0.34))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(0.56, 0.44, -0.70).normalize(), 2.45)
                    .with_color_hex(0xffdfba)
                    .with_cast_shadow(true)
                    .with_csm(2, 28.0),
            );
        scene.studio_fill_intensity = 0.0;

        let (cobble_a, cobble_n, cobble_r) = cobblestone_courtyard_maps();
        let (granite_a, granite_n) = granite_rock_maps();
        let (ashlar_a, ashlar_n) = ashlar_masonry_maps();
        let cobble_albedo = scene.add_texture(cobble_a);
        let cobble_normal = scene.add_texture(cobble_n);
        let cobble_rough = scene.add_texture(cobble_r);
        let granite_albedo = scene.add_texture(granite_a);
        let granite_normal = scene.add_texture(granite_n);
        let ashlar_albedo = scene.add_texture(ashlar_a);
        let ashlar_normal = scene.add_texture(ashlar_n);
        let metal_normal = scene.add_texture(engraved_metal_normal_height());
        let detail_grain = scene.add_texture(mineral_grain_detail());

        let courtyard_root =
            scene.add_group_with_origin("PlanetaryCourtyard", anchor, Transform::IDENTITY);
        let placeholder = StandardMaterial::dielectric_hex(0x55524d, 0.8);

        // 1. Central cobblestone court (cavity-pooled standing rainwater puddles + dry stone crowns).
        let floor = scene.add_mesh_to(
            courtyard_root,
            Mesh::new(
                PlaneGeometry::new(FLOOR_EXTENT.0, FLOOR_EXTENT.1),
                placeholder,
            )
            .with_name("Cobblestone puddle court")
            .with_xyz(0.0, 0.0, -1.6),
        );
        let puddle_cobble_nodes = vec![floor];

        // 2. Sunken drainage aprons & perimeter walkways (height-contrasted cavity wet peat mud).
        let mut mud_cobble_nodes = Vec::with_capacity(4);
        for (x, z, w, d) in [
            (-5.4, -1.4, 2.6, 13.6),
            (5.4, -1.4, 2.6, 13.6),
            (0.0, 4.4, 8.2, 2.0),
            (0.0, -7.2, 8.2, 2.2),
        ] {
            mud_cobble_nodes.push(scene.add_mesh_to(
                courtyard_root,
                Mesh::new(BoxGeometry::new(w, 0.12, d), placeholder).with_xyz(x, 0.06, z),
            ));
        }

        // 3. Stepped ashlar sanctuary dais, perimeter parapet curbing & mossy granite boulders.
        let mut moss_ashlar_nodes = Vec::new();
        for (w, h, y) in [(3.55, 0.24, 0.12), (2.45, 0.26, 0.37)] {
            moss_ashlar_nodes.push(scene.add_mesh_to(
                courtyard_root,
                Mesh::new(BoxGeometry::new(w, h, w), placeholder).with_xyz(0.0, y, -0.80),
            ));
        }
        // Low perimeter stone courtyard parapet walls grounding the horizon.
        for (x, z, w, h, d) in [
            (-6.9, -1.4, 0.55, 0.72, 14.2),
            (6.9, -1.4, 0.55, 0.72, 14.2),
            (-4.5, -6.2, 4.4, 0.86, 0.60),
        ] {
            moss_ashlar_nodes.push(scene.add_mesh_to(
                courtyard_root,
                Mesh::new(BoxGeometry::new(w, h, d), placeholder).with_xyz(x, h * 0.5, z),
            ));
        }
        // Left moss-draped sanctuary arch piers and lintel.
        for (px, pz) in [(-3.35, -3.75), (-1.45, -4.25)] {
            moss_ashlar_nodes.push(scene.add_mesh_to(
                courtyard_root,
                Mesh::new(BoxGeometry::new(0.92, 0.48, 0.92), placeholder).with_xyz(px, 0.24, pz),
            ));
            moss_ashlar_nodes.push(scene.add_mesh_to(
                courtyard_root,
                Mesh::new(BoxGeometry::new(0.64, 2.38, 0.64), placeholder).with_xyz(px, 1.67, pz),
            ));
        }
        moss_ashlar_nodes.push(
            scene.add_mesh_to(
                courtyard_root,
                Mesh::new(BoxGeometry::new(2.58, 0.44, 0.76), placeholder).with_transform(
                    Transform::from_xyz(-2.40, 3.04, -4.00)
                        .with_rotation(Quat::from_rotation_y((0.50_f32 / 1.90_f32).atan())),
                ),
            ),
        );

        let mut moss_granite_nodes = Vec::with_capacity(4);
        for (bx, bz, radius, sy, yaw) in [
            (-2.55, 0.55, 0.68, 0.78, 0.4),
            (2.60, 0.45, 0.62, 0.82, -0.7),
            (-3.10, -2.55, 0.52, 0.86, 1.1),
            (3.10, -2.55, 0.50, 0.84, -1.3),
        ] {
            moss_granite_nodes.push(
                scene.add_mesh_to(
                    courtyard_root,
                    Mesh::new(SphereGeometry::new(radius, 40), placeholder).with_transform(
                        Transform::from_xyz(bx, radius * sy * 0.78, bz)
                            .with_rotation(Quat::from_rotation_y(yaw))
                            .with_scale(Vec3::new(1.16, sy, 1.04)),
                    ),
                ),
            );
        }

        // 4. Sun-bleached weathered limestone monolith piers & entablature (`Height` elevation blend).
        let mut weathered_stone_nodes = Vec::new();
        weathered_stone_nodes.push(scene.add_mesh_to(
            courtyard_root,
            Mesh::new(BoxGeometry::new(4.4, 0.86, 0.60), placeholder).with_xyz(4.5, 0.43, -6.2),
        ));
        for (px, pz, h) in [(1.45, -4.25, 2.55), (3.35, -3.75, 2.28), (0.0, -4.55, 2.88)] {
            weathered_stone_nodes.push(scene.add_mesh_to(
                courtyard_root,
                Mesh::new(BoxGeometry::new(0.94, 0.52, 0.94), placeholder).with_xyz(px, 0.26, pz),
            ));
            weathered_stone_nodes.push(scene.add_mesh_to(
                courtyard_root,
                Mesh::new(BoxGeometry::new(0.66, h, 0.66), placeholder).with_xyz(
                    px,
                    0.52 + h * 0.5,
                    pz,
                ),
            ));
        }
        weathered_stone_nodes.push(
            scene.add_mesh_to(
                courtyard_root,
                Mesh::new(BoxGeometry::new(2.58, 0.44, 0.76), placeholder).with_transform(
                    Transform::from_xyz(2.40, 2.96, -4.00)
                        .with_rotation(Quat::from_rotation_y((-0.50_f32 / 1.90_f32).atan())),
                ),
            ),
        );
        weathered_stone_nodes.push(scene.add_mesh_to(
            courtyard_root,
            Mesh::new(BoxGeometry::new(3.48, 0.42, 0.80), placeholder).with_xyz(0.0, 3.58, -4.40),
        ));

        // Central Geodetic Survey Sundial & Precision 1.8 cm Vernier Sight-Grille (`Cavity` patina).
        // At 100,000 m, naive `f32` quantization (~8–16 mm) visibly distorts 1.8 cm bars and their
        // shadows; `WorldOrigin` keeps every bar and shadow edge sub-millimetre crisp.
        let mut patina_bronze_nodes = Vec::new();
        patina_bronze_nodes.push(
            scene.add_mesh_to(
                courtyard_root,
                Mesh::new(CylinderGeometry::new(0.40, 0.50, 0.62, 36), placeholder)
                    .with_xyz(0.0, 0.81, -0.80),
            ),
        );
        patina_bronze_nodes.push(
            scene.add_mesh_to(
                courtyard_root,
                Mesh::new(TorusGeometry::new(0.76, 0.095, 28, 64), placeholder)
                    .with_name("Outer meridian ring")
                    .with_transform(
                        Transform::from_xyz(0.0, 1.84, -0.80)
                            .with_rotation(Quat::from_rotation_y(0.24)),
                    ),
            ),
        );
        let astrolabe_ring = scene.add_mesh_to(
            courtyard_root,
            Mesh::new(TorusGeometry::new(0.54, 0.075, 24, 56), placeholder)
                .with_name("Inner astrolabe ring")
                .with_xyz(0.0, 1.84, -0.80),
        );
        patina_bronze_nodes.push(astrolabe_ring);

        let brass_vernier = StandardMaterial::metal_hex(0xe8c478, 0.20).with_clearcoat(0.45, 0.12);
        for i in -4..=4 {
            let x = i as f32 * 0.13;
            scene.add_mesh_to(
                courtyard_root,
                Mesh::new(BoxGeometry::new(0.018, 0.58, 0.018), brass_vernier)
                    .with_name("Precision 1.8 cm survey vernier bar")
                    .with_xyz(x, 0.79, 0.16),
            );
        }
        scene.add_mesh_to(
            courtyard_root,
            Mesh::new(BoxGeometry::new(1.18, 0.026, 0.036), brass_vernier)
                .with_xyz(0.0, 1.08, 0.16),
        );

        // Two warm amber brazier lanterns casting golden reflections across the courtyard puddles.
        let iron = StandardMaterial::metal_hex(0x252830, 0.46);
        for lx in [-2.85_f32, 2.85] {
            let lz = -1.70_f32;
            scene.add_mesh_to(
                courtyard_root,
                Mesh::new(CylinderGeometry::new(0.10, 0.15, 1.15, 20), iron)
                    .with_xyz(lx, 0.575, lz),
            );
            scene.add_mesh_to(
                courtyard_root,
                Mesh::new(
                    SphereGeometry::new(0.17, 24),
                    StandardMaterial::emissive_hex(0xffa642, 2.45),
                )
                .with_xyz(lx, 1.25, lz),
            );
            scene.add_point_light(
                PointLight::new(Vec3::new(lx, 1.35, lz + 0.15), 0xffad52, 2.0, 7.5)
                    .with_world_origin(anchor),
            );
        }
        scene.add_spot_light(
            SpotLight::look_at(
                Vec3::new(-2.4, 3.6, 2.1),
                Vec3::new(0.0, 0.95, -0.80),
                0xffe0b2,
                3.4,
                13.0,
                0.62,
            )
            .with_world_origin(anchor)
            .with_cast_shadow(true),
        );

        let home = Self::INFO.home;
        let mut demo = Self {
            scene,
            courtyard_root,
            puddle_cobble_nodes,
            mud_cobble_nodes,
            moss_ashlar_nodes,
            moss_granite_nodes,
            weathered_stone_nodes,
            patina_bronze_nodes,
            astrolabe_ring,
            cobble_albedo,
            cobble_normal,
            cobble_rough,
            granite_albedo,
            granite_normal,
            ashlar_albedo,
            ashlar_normal,
            metal_normal,
            detail_grain,
            sharpness: DEFAULT_SHARPNESS,
            wetness: DEFAULT_WETNESS,
            slope_blend: DEFAULT_SLOPE,
            planetary_origin: true,
            animate: true,
            phase: 0.45,
            orbit_yaw: home.yaw,
            orbit_pitch: home.pitch,
            orbit_distance: home.distance,
            orbit_focus: home.focus,
        };
        demo.sync_materials();
        demo.sync_astrolabe();
        demo
    }

    /// Active double-precision [`WorldOrigin`] (`100,000 m` planetary anchor vs `0 m` local origin).
    pub fn active_world_origin(&self) -> WorldOrigin {
        if self.planetary_origin {
            WorldOrigin::from_dvec3(PLANETARY_ORIGIN)
        } else {
            WorldOrigin::ZERO
        }
    }

    fn cobble_detail(&self) -> DetailMap {
        DetailMap::new(self.detail_grain)
            .with_uv_scale(2.73, 2.73)
            .with_albedo_strength(0.45)
            .with_normal_strength(0.75)
    }

    fn stone_detail(&self) -> DetailMap {
        DetailMap::new(self.detail_grain)
            .with_uv_scale(1.91, 1.91)
            .with_albedo_strength(0.38)
            .with_normal_strength(0.65)
    }

    fn sync_materials(&mut self) {
        let puddle_cov = (0.14 + self.wetness * 0.56).clamp(0.0, 0.92);
        let puddle_cobble = StandardMaterial::new([1.0; 3], 0.0, 0.72)
            .with_albedo_map(self.cobble_albedo)
            .with_normal_map(self.cobble_normal)
            .with_roughness_map(self.cobble_rough)
            .with_uv_scale(FLOOR_EXTENT.0 / 2.2, FLOOR_EXTENT.1 / 2.2)
            .with_detail_map(self.cobble_detail())
            .with_parallax(Parallax::new(0.018).with_fade(7.0, 16.0))
            .with_wetness(self.wetness * 0.40)
            .with_rim(0.0)
            .with_layer(
                MaterialLayer::puddle(puddle_cov)
                    .with_blend_mode(LayerBlendMode::Cavity)
                    .with_slope_threshold(0.75)
                    .with_blend_contrast(self.sharpness)
                    .with_noise(0.55, 0.86)
                    .with_wetness_boost((0.45 + self.wetness * 0.55).clamp(0.0, 1.0)),
            );

        let mud_rough = (0.62 - self.wetness * 0.40).clamp(0.14, 0.76);
        let mud_cobble = StandardMaterial::new([1.0; 3], 0.0, 0.80)
            .with_albedo_map(self.cobble_albedo)
            .with_normal_map(self.cobble_normal)
            .with_uv_scale(2.6, 4.2)
            .with_detail_map(self.cobble_detail())
            .with_wetness(self.wetness * 0.35)
            .with_rim(0.0)
            .with_layer(
                MaterialLayer::from_hex(0x2d2015, mud_rough, 0.0)
                    .with_coverage(0.84)
                    .with_blend_mode(LayerBlendMode::Cavity)
                    .with_slope_threshold((self.slope_blend - 0.35).clamp(-0.9, 0.6))
                    .with_blend_contrast(self.sharpness)
                    .with_noise(2.2, 0.55)
                    .with_normal_flatten(0.74)
                    .with_wetness_boost((0.30 + self.wetness * 0.65).clamp(0.0, 1.0)),
            );

        let moss_layer = MaterialLayer::moss(0.92)
            .with_slope_threshold(self.slope_blend)
            .with_blend_contrast(self.sharpness)
            .with_noise(2.9, 0.50)
            .with_wetness_boost((0.16 + self.wetness * 0.34).clamp(0.0, 1.0));
        let moss_ashlar = StandardMaterial::new([1.0; 3], 0.0, 0.84)
            .with_albedo_map(self.ashlar_albedo)
            .with_normal_map(self.ashlar_normal)
            .with_uv_scale(1.8, 1.8)
            .with_detail_map(self.stone_detail())
            .with_parallax(Parallax::new(0.018).with_fade(7.0, 15.0))
            .with_wetness(self.wetness * 0.25)
            .with_rim(0.0)
            .with_layer(moss_layer);
        let moss_granite = StandardMaterial::new([1.0; 3], 0.0, 0.82)
            .with_albedo_map(self.granite_albedo)
            .with_normal_map(self.granite_normal)
            .with_uv_scale(2.2, 2.2)
            .with_detail_map(self.stone_detail())
            .with_wetness(self.wetness * 0.28)
            .with_rim(0.0)
            .with_layer(moss_layer);

        let weathered_stone = StandardMaterial::dielectric_hex(0x6e685f, 0.85)
            .with_albedo_map(self.ashlar_albedo)
            .with_normal_map(self.ashlar_normal)
            .with_uv_scale(1.5, 2.5)
            .with_detail_map(self.stone_detail())
            .with_wetness(self.wetness * 0.18)
            .with_rim(0.0)
            .with_layer(
                MaterialLayer::dust(0.88)
                    .with_color_hex(0xc4b090)
                    .with_roughness(0.88)
                    .with_height_band(1.55 + self.slope_blend * 0.70, 1.45)
                    .with_blend_contrast(self.sharpness * 0.85)
                    .with_noise(2.2, 0.52),
            );

        let patina_bronze = StandardMaterial::metal_hex(0xc48844, 0.24)
            .with_normal_map(self.metal_normal)
            .with_normal_scale(0.55)
            .with_uv_scale(2.0, 2.0)
            .with_layer(
                MaterialLayer::from_hex(0x3ca082, 0.76, 0.10)
                    .with_coverage(0.68)
                    .with_blend_mode(LayerBlendMode::Cavity)
                    .with_slope_threshold(-0.75)
                    .with_blend_contrast(self.sharpness)
                    .with_noise(3.4, 0.55)
                    .with_normal_flatten(0.32),
            );

        for (&id, mat) in self
            .puddle_cobble_nodes
            .iter()
            .map(|id| (id, puddle_cobble))
            .chain(self.mud_cobble_nodes.iter().map(|id| (id, mud_cobble)))
            .chain(self.moss_ashlar_nodes.iter().map(|id| (id, moss_ashlar)))
            .chain(self.moss_granite_nodes.iter().map(|id| (id, moss_granite)))
            .chain(
                self.weathered_stone_nodes
                    .iter()
                    .map(|id| (id, weathered_stone)),
            )
            .chain(
                self.patina_bronze_nodes
                    .iter()
                    .map(|id| (id, patina_bronze)),
            )
        {
            if let Some(slot) = self.scene.material_mut(id) {
                *slot = mat;
            }
        }
    }

    fn sync_world_origin(&mut self) {
        let anchor = self.active_world_origin();
        self.scene.set_world_origin(anchor);
        let _ = self
            .scene
            .set_node_world_origin(self.courtyard_root, anchor);
        for light in self.scene.point_lights_mut() {
            light.world_origin = anchor;
        }
        for spot in self.scene.spot_lights_mut() {
            spot.world_origin = anchor;
        }
    }

    fn sync_astrolabe(&mut self) {
        let rot = Quat::from_rotation_y(-self.phase) * Quat::from_rotation_x(0.46);
        if let Some(tf) = self.scene.transform_mut(self.astrolabe_ring) {
            *tf = Transform::from_xyz(0.0, 1.84, -0.80).with_rotation(rot);
        }
    }
}

impl FeatureScene for MultilayerPbrCourtyard {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if self.animate && dt > 0.0 && dt.is_finite() {
            let clamped = dt.min(0.25);
            self.phase = (self.phase + clamped * ASTROLABE_SPIN_RATE).rem_euclid(TAU);
            self.scene.time += clamped;
            self.sync_astrolabe();
        }
    }

    fn is_animating(&self) -> bool {
        self.animate
    }

    fn camera(&self, aspect: f32) -> Option<Camera> {
        let safe_aspect = if aspect.is_finite() && aspect > 0.05 {
            aspect
        } else {
            16.0 / 9.0
        };
        let cp = self.orbit_pitch.cos();
        let offset = Vec3::new(
            self.orbit_yaw.sin() * cp,
            self.orbit_pitch.sin(),
            self.orbit_yaw.cos() * cp,
        ) * self.orbit_distance;
        let mut eye = self.orbit_focus + offset;
        if eye.y < 0.35 {
            eye.y = 0.35;
        }
        Some(
            Camera::perspective(
                eye,
                self.orbit_focus,
                Vec3::Y,
                Self::INFO.home.fov_y,
                safe_aspect,
                0.08,
                180.0,
            )
            .with_world_origin(self.active_world_origin()),
        )
    }

    fn gesture(&mut self, gesture: Gesture) -> bool {
        match gesture {
            Gesture::Orbit { dx, dy } => {
                if dx.is_finite() && dy.is_finite() {
                    self.orbit_yaw -= dx * 0.0068;
                    self.orbit_pitch = (self.orbit_pitch + dy * 0.0068).clamp(0.04, 1.32);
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
                    self.orbit_focus.x = self.orbit_focus.x.clamp(-5.5, 5.5);
                    self.orbit_focus.z = self.orbit_focus.z.clamp(-6.0, 4.5);
                }
                true
            }
            Gesture::Zoom { factor } => {
                if factor.is_finite() && factor > 0.0 {
                    self.orbit_distance = (self.orbit_distance * factor).clamp(2.6, 22.0);
                }
                true
            }
            Gesture::Home => {
                let home = Self::INFO.home;
                self.orbit_yaw = home.yaw;
                self.orbit_pitch = home.pitch;
                self.orbit_distance = home.distance;
                self.orbit_focus = home.focus;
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

    fn ssr(&self) -> Option<FeatureSsr> {
        Some(FeatureSsr {
            intensity: 1.15,
            max_distance: 20.0,
            max_roughness: 0.72,
            temporal: true,
        })
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::toggle(
                "planetary-origin",
                "100,000 m DVec3 Origin",
                self.planetary_origin,
            )
            .with_hint("Toggles WorldOrigin between (0, 0, 0) m and (100,000, 0, 100,000) m"),
            Control::slider(
                "blend-sharpness",
                "Blend sharpness",
                self.sharpness,
                SHARPNESS_RANGE.0,
                SHARPNESS_RANGE.1,
            ),
            Control::slider(
                "wetness",
                "Wetness & puddles",
                self.wetness,
                WETNESS_RANGE.0,
                WETNESS_RANGE.1,
            ),
            Control::slider(
                "slope-blend",
                "Slope & height bias",
                self.slope_blend,
                SLOPE_RANGE.0,
                SLOPE_RANGE.1,
            ),
            Control::toggle("animate", "Rotate survey astrolabe", self.animate)
                .with_hint("Off lets the viewport rest at 0% GPU"),
            Control::action("reset", "Reset"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("planetary-origin", ControlInput::Toggle(on)) => {
                self.planetary_origin = on;
                self.sync_world_origin();
            }
            ("blend-sharpness", ControlInput::Slider(v)) if v.is_finite() => {
                self.sharpness = v.clamp(SHARPNESS_RANGE.0, SHARPNESS_RANGE.1);
                self.sync_materials();
            }
            ("wetness", ControlInput::Slider(v)) if v.is_finite() => {
                self.wetness = v.clamp(WETNESS_RANGE.0, WETNESS_RANGE.1);
                self.sync_materials();
            }
            ("slope-blend", ControlInput::Slider(v)) if v.is_finite() => {
                self.slope_blend = v.clamp(SLOPE_RANGE.0, SLOPE_RANGE.1);
                self.sync_materials();
            }
            ("animate", ControlInput::Toggle(on)) => {
                self.animate = on;
            }
            ("reset", ControlInput::Action) => {
                *self = Self::new();
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        let origin_label = if self.planetary_origin {
            "(100,000, 0, 100,000) m"
        } else {
            "(0, 0, 0) m"
        };
        vec![
            Readout::new("WorldOrigin", origin_label),
            Readout::new("PBR strata", "Puddle · Mud · Moss · Stone"),
            Readout::new("Sharpness", format!("{:.0}%", self.sharpness * 100.0)),
            Readout::new("Wetness", format!("{:.0}%", self.wetness * 100.0)),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planetary_floating_origin_toggle_preserves_sub_micrometre_relative_transforms() {
        let mut demo = MultilayerPbrCourtyard::new();
        assert_eq!(
            demo.active_world_origin(),
            WorldOrigin::from_dvec3(PLANETARY_ORIGIN)
        );
        assert_eq!(
            demo.scene().world_origin(),
            WorldOrigin::from_dvec3(PLANETARY_ORIGIN)
        );

        let ring_abs_far = demo.scene().world_position_f64(demo.astrolabe_ring);
        assert!((ring_abs_far.x - 100_000.0).abs() < 1e-6);
        assert!((ring_abs_far.z - (100_000.0 - 0.80)).abs() < 1e-5);

        let rel_far: Vec<_> = demo
            .scene()
            .meshes()
            .iter()
            .map(|m| {
                demo.scene()
                    .world_matrix_relative_to(m.node, PLANETARY_ORIGIN)
            })
            .collect();
        let cam_far = demo
            .camera(16.0 / 9.0)
            .expect("scene camera")
            .relative_to(PLANETARY_ORIGIN);

        demo.apply("planetary-origin", ControlInput::Toggle(false));
        assert_eq!(demo.active_world_origin(), WorldOrigin::ZERO);
        let ring_abs_zero = demo.scene().world_position_f64(demo.astrolabe_ring);
        assert!(ring_abs_zero.x.abs() < 1e-6);

        let rel_zero: Vec<_> = demo
            .scene()
            .meshes()
            .iter()
            .map(|m| demo.scene().world_matrix_relative_to(m.node, DVec3::ZERO))
            .collect();
        let cam_zero = demo
            .camera(16.0 / 9.0)
            .expect("scene camera")
            .relative_to(DVec3::ZERO);

        assert_eq!(rel_far.len(), rel_zero.len());
        for (far_m, zero_m) in rel_far.iter().zip(&rel_zero) {
            assert_eq!(
                far_m.w_axis, zero_m.w_axis,
                "100,000 m DVec3 floating-origin relative translation must be bit-identical to 0 m"
            );
            assert!(
                far_m.abs_diff_eq(*zero_m, 1e-6),
                "relative matrix mismatch: far={far_m:?}, zero={zero_m:?}"
            );
        }
        assert_eq!(cam_far, cam_zero);
    }

    #[test]
    fn four_layer_controls_update_all_four_height_blended_strata_and_reset() {
        let mut demo = MultilayerPbrCourtyard::new();
        let mat_of = |s: &MultilayerPbrCourtyard, id: NodeId| {
            s.scene()
                .meshes()
                .iter()
                .find(|m| m.node == id)
                .map(|m| m.material)
                .expect("registered mesh")
        };

        for id in [
            demo.puddle_cobble_nodes[0],
            demo.mud_cobble_nodes[0],
            demo.moss_ashlar_nodes[0],
            demo.moss_granite_nodes[0],
            demo.weathered_stone_nodes[0],
            demo.patina_bronze_nodes[0],
        ] {
            assert!(mat_of(&demo, id).has_material_layer());
        }

        demo.apply("blend-sharpness", ControlInput::Slider(0.32));
        demo.apply("wetness", ControlInput::Slider(0.20));
        demo.apply("slope-blend", ControlInput::Slider(0.45));
        let moss_layer = mat_of(&demo, demo.moss_granite_nodes[0])
            .layer
            .expect("moss layer");
        assert!((moss_layer.blend_contrast - 0.32).abs() < 1e-5);
        assert!((moss_layer.slope_threshold - 0.45).abs() < 1e-5);

        demo.apply("animate", ControlInput::Toggle(false));
        assert!(!demo.is_animating());

        demo.apply("reset", ControlInput::Action);
        assert_eq!(demo.controls(), MultilayerPbrCourtyard::new().controls());
        assert!(demo.is_animating());
    }
}
