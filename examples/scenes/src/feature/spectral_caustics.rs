//! Feature scene `spectral-caustics`: *Spectral Caustics Bath & Prism Atelier* — a sunlit
//! Mediterranean travertine and veined Carrara marble cloister atrium showcasing real-time GPU
//! photon-differential spectral dispersion caustics (`R = 650 nm`, `G = 532 nm`, `B = 460 nm`
//! Cauchy refraction + Jacobian area-compression Gaussian splatting) through animated Gerstner
//! bath water, a flint-glass sphere, a biconvex optical lens, and a rotating 5-plane prism.

mod assets;

use std::f32::consts::TAU;

use relic_core::glam::{Quat, Vec2, Vec3};
use relic_core::{
    AmbientLight, AtmosphereConfig, BoxGeometry, CausticConfig, CausticEmitter, CylinderGeometry,
    DirectionalLight, HemisphereLight, Mesh, NodeId, Scene, SphereGeometry, StandardMaterial,
    Transform, Water, WaterSurface, WaveLayer,
};

use self::assets::{
    biconvex_lens_geometry, build_carrara_marble_textures, build_mosaic_tile_textures,
    build_travertine_textures, prism_wedge_geometry,
};
use super::{
    AntiAliasing, Control, ControlInput, FeatureInfo, FeatureScene, FeatureToneMapping, Readout,
};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x7aa4cf;

const INTENSITY_RANGE: (f32, f32) = (0.0, 3.5);
const DISPERSION_RANGE: (f32, f32) = (0.0, 4.5);
const WAVE_AMP_RANGE: (f32, f32) = (0.0, 2.2);
const PENUMBRA_RANGE: (f32, f32) = (0.0, 1.0);

const DEFAULT_INTENSITY: f32 = 2.15;
const DEFAULT_DISPERSION: f32 = 2.75;
const DEFAULT_WAVE_AMP: f32 = 1.42;
const DEFAULT_PENUMBRA: f32 = 0.88;

const SPHERE_POS: Vec3 = Vec3::new(-1.58, 0.86, 1.98);
const SPHERE_RADIUS: f32 = 0.40;

const LENS_POS: Vec3 = Vec3::new(0.02, 0.90, 2.02);
const LENS_APERTURE: f32 = 0.45;
const LENS_THICKNESS: f32 = 0.34;
const LENS_CURVATURE: f32 = 0.72;

const PRISM_POS: Vec3 = Vec3::new(1.58, 0.86, 1.96);
const PRISM_HALF: [f32; 3] = [0.40, 0.38, 0.54];

/// Sunlit Mediterranean travertine bath & optical prism atelier showcasing real-time GPU
/// photon-differential spectral dispersion caustics (`650 / 532 / 460 nm`).
#[derive(Clone, Debug)]
pub struct SpectralCausticsAtelier {
    scene: Scene,
    water_node: NodeId,
    sphere_mesh: NodeId,
    lens_mesh: NodeId,
    prism_mesh: NodeId,
    lens_emitter: usize,
    prism_emitter: usize,
    intensity: f32,
    dispersion: f32,
    wave_amplitude: f32,
    refractive_shadow: f32,
    animate: bool,
    phase: f32,
}

impl Default for SpectralCausticsAtelier {
    fn default() -> Self {
        Self::new()
    }
}

impl SpectralCausticsAtelier {
    /// Registry metadata and home camera framing.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "spectral-caustics",
        title: "Spectral Caustics",
        summary: "GPU photon-differential spectral dispersion caustics (65,536 light-space \
                  photons refracted at 650/532/460 nm via Cauchy's equation and Jacobian \
                  area-compression Gaussian splatting) across a sunken emerald Roman bath and \
                  Carrara marble optical prism bench.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(-0.08, 0.20, 0.42),
            yaw: -0.05,
            pitch: 0.46,
            distance: 6.1,
            fov_y: 0.58,
        },
    };

    /// Builds the enclosed sunlit travertine cloister bath, submerged marble plinths, and glass optics bench.
    #[must_use]
    pub fn new() -> Self {
        let sun_dir = Vec3::new(0.36, 0.82, 0.44).normalize();
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0xd2e0f2, 0.18))
            .with_hemisphere_light(HemisphereLight::new(0xa6cefa, 0x745e46, 0.30))
            .with_directional_light(
                DirectionalLight::new(sun_dir, 2.75)
                    .with_color_hex(0xfff2dc)
                    .with_csm(3, 28.0)
                    .with_cast_shadow(true),
            )
            .with_atmosphere(AtmosphereConfig::daylight().with_exposure(0.68));
        scene.studio_fill_intensity = 0.06;

        let (trav_alb, trav_nrm) = build_travertine_textures();
        let (trav_alb_id, trav_nrm_id) = (scene.add_texture(trav_alb), scene.add_texture(trav_nrm));
        let (marb_alb, marb_nrm) = build_carrara_marble_textures();
        let (marb_alb_id, marb_nrm_id) = (scene.add_texture(marb_alb), scene.add_texture(marb_nrm));
        let (tile_alb, tile_nrm) = build_mosaic_tile_textures();
        let (tile_alb_id, tile_nrm_id) = (scene.add_texture(tile_alb), scene.add_texture(tile_nrm));

        let travertine = StandardMaterial::dielectric_hex(0xffffff, 0.82)
            .with_albedo_map(trav_alb_id)
            .with_normal_map(trav_nrm_id)
            .with_normal_scale(1.0);
        let terracotta = StandardMaterial::dielectric_hex(0xd49a74, 0.86)
            .with_albedo_map(trav_alb_id)
            .with_normal_map(trav_nrm_id)
            .with_normal_scale(0.85);
        let marble = StandardMaterial::dielectric_hex(0xffffff, 0.38)
            .with_albedo_map(marb_alb_id)
            .with_normal_map(marb_nrm_id)
            .with_normal_scale(0.75);
        let mosaic = StandardMaterial::dielectric_hex(0xffffff, 0.30)
            .with_albedo_map(tile_alb_id)
            .with_normal_map(tile_nrm_id)
            .with_normal_scale(0.95);
        let bronze = StandardMaterial::from_hex(0x9a7038)
            .with_metallic(0.88)
            .with_roughness(0.28);
        let cypress = StandardMaterial::from_hex(0x2f5a38).with_roughness(0.82);

        // 1. Sunken Roman bath basin (`x in [-3.1, 3.1]`, `z in [-3.3, 1.3]`, bed `y = -1.25`).
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(6.6, 0.30, 5.0),
                mosaic.with_uv_scale(3.8, 3.0),
            )
            .with_name("MosaicPoolFloor")
            .with_xyz(0.0, -1.40, -1.0),
        );
        for (name, pos, size, uvs) in [
            (
                "PoolWallNorth",
                [0.0, -0.62, -3.38],
                [6.6, 1.30, 0.24],
                [3.5, 0.8],
            ),
            (
                "PoolWallSouth",
                [0.0, -0.62, 1.38],
                [6.6, 1.30, 0.24],
                [3.5, 0.8],
            ),
            (
                "PoolWallWest",
                [-3.22, -0.62, -1.0],
                [0.24, 1.30, 5.0],
                [2.6, 0.8],
            ),
            (
                "PoolWallEast",
                [3.22, -0.62, -1.0],
                [0.24, 1.30, 5.0],
                [2.6, 0.8],
            ),
        ] {
            scene.add_mesh(
                Mesh::new(
                    BoxGeometry::new(size[0], size[1], size[2]),
                    travertine.with_uv_scale(uvs[0], uvs[1]),
                )
                .with_name(name)
                .with_xyz(pos[0], pos[1], pos[2]),
            );
        }

        // Wide enclosed travertine courtyard decks & molded pool coping rim (zero visible horizon edge).
        for (name, pos, size, uvs) in [
            (
                "ForeDeck",
                [0.0, -0.15, 4.35],
                [16.0, 0.34, 6.1],
                [7.2, 2.8],
            ),
            (
                "RearDeck",
                [0.0, -0.15, -6.10],
                [16.0, 0.34, 5.6],
                [7.2, 2.5],
            ),
            (
                "LeftDeck",
                [-5.55, -0.15, -1.0],
                [4.9, 0.34, 4.8],
                [2.2, 2.4],
            ),
            (
                "RightDeck",
                [5.55, -0.15, -1.0],
                [4.9, 0.34, 4.8],
                [2.2, 2.4],
            ),
            (
                "CopingNorth",
                [0.0, 0.04, -3.38],
                [6.88, 0.08, 0.38],
                [3.6, 0.25],
            ),
            (
                "CopingWest",
                [-3.26, 0.04, -1.0],
                [0.38, 0.08, 5.14],
                [0.25, 2.6],
            ),
            (
                "CopingEast",
                [3.26, 0.04, -1.0],
                [0.38, 0.08, 5.14],
                [0.25, 2.6],
            ),
        ] {
            scene.add_mesh(
                Mesh::new(
                    BoxGeometry::new(size[0], size[1], size[2]),
                    travertine.with_uv_scale(uvs[0], uvs[1]),
                )
                .with_name(name)
                .with_xyz(pos[0], pos[1], pos[2]),
            );
        }

        // 2. Submerged Carrara marble benches & plinths catching multi-depth Gerstner caustic webs.
        for (name, pos, size, uvs) in [
            (
                "SubmergedPlinthLeft",
                [-1.78, -0.94, -1.55],
                [1.45, 0.62, 1.25],
                [1.3, 1.1],
            ),
            (
                "SubmergedStepCenter",
                [-0.08, -1.08, -1.10],
                [2.40, 0.34, 1.60],
                [1.9, 1.3],
            ),
        ] {
            scene.add_mesh(
                Mesh::new(
                    BoxGeometry::new(size[0], size[1], size[2]),
                    marble.with_uv_scale(uvs[0], uvs[1]),
                )
                .with_name(name)
                .with_xyz(pos[0], pos[1], pos[2]),
            );
        }
        scene.add_mesh(
            Mesh::new(
                CylinderGeometry::new(0.62, 0.68, 0.56, 32),
                marble.with_uv_scale(1.5, 0.8),
            )
            .with_name("SubmergedMarbleDrumRight")
            .with_xyz(1.72, -0.97, -1.25),
        );

        // 3. Foreground Carrara marble optical prism & lens bench + bronze frame trim.
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(6.1, 0.22, 1.88),
                marble.with_uv_scale(3.4, 1.1),
            )
            .with_name("OpticalMarbleReceiverBench")
            .with_xyz(-0.04, 0.13, 1.82),
        );
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(6.18, 0.06, 0.06), bronze)
                .with_name("BenchBronzeTrimFront")
                .with_xyz(-0.04, 0.22, 2.77),
        );

        for (i, pos) in [SPHERE_POS, LENS_POS, PRISM_POS].into_iter().enumerate() {
            scene.add_mesh(
                Mesh::new(CylinderGeometry::new(0.032, 0.046, 0.68, 16), bronze)
                    .with_name(format!("OpticBronzePost{i}"))
                    .with_xyz(pos.x + 0.36, 0.56, pos.z + 0.34),
            );
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.46, 0.028, 0.036), bronze)
                    .with_name(format!("OpticBronzeArm{i}"))
                    .with_transform(
                        Transform::from_xyz(pos.x + 0.18, pos.y - 0.02, pos.z + 0.17)
                            .with_rotation(Quat::from_rotation_y(-0.74)),
                    ),
            );
        }

        // 4. Enclosing Roman cloister colonnade, shaded rear portico wall & side garden arcades.
        for (i, x) in [-4.5_f32, -2.7, -0.9, 0.9, 2.7, 4.5]
            .into_iter()
            .enumerate()
        {
            scene.add_mesh(
                Mesh::new(
                    CylinderGeometry::new(0.26, 0.31, 3.3, 24),
                    travertine.with_uv_scale(1.2, 2.2),
                )
                .with_name(format!("CloisterColumn{i}"))
                .with_xyz(x, 1.65, -4.15),
            );
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.76, 0.20, 0.76), marble)
                    .with_name(format!("CloisterCapital{i}"))
                    .with_xyz(x, 3.38, -4.15),
            );
        }
        for (name, pos, size, mat, uvs) in [
            (
                "CloisterArchitrave",
                [0.0, 3.72, -4.15],
                [12.8, 0.48, 0.84],
                travertine,
                [6.2, 0.5],
            ),
            (
                "PorticoBackWall",
                [0.0, 2.20, -6.65],
                [16.0, 4.60, 0.45],
                terracotta,
                [7.2, 2.2],
            ),
            (
                "PorticoCeiling",
                [0.0, 4.15, -5.40],
                [16.0, 0.32, 2.90],
                travertine,
                [7.2, 1.4],
            ),
            (
                "LeftGardenWall",
                [-6.35, 1.85, -0.60],
                [0.45, 3.90, 12.6],
                terracotta,
                [5.8, 1.9],
            ),
            (
                "RightGardenWall",
                [6.35, 1.85, -0.60],
                [0.45, 3.90, 12.6],
                terracotta,
                [5.8, 1.9],
            ),
        ] {
            scene.add_mesh(
                Mesh::new(
                    BoxGeometry::new(size[0], size[1], size[2]),
                    mat.with_uv_scale(uvs[0], uvs[1]),
                )
                .with_name(name)
                .with_xyz(pos[0], pos[1], pos[2]),
            );
        }
        // Decorative bronze urns & Mediterranean cypress topiary flanking the pool corners.
        for (i, (ux, uz)) in [
            (-4.35_f32, -2.85_f32),
            (4.35, -2.85),
            (-4.35, 1.25),
            (4.35, 1.25),
        ]
        .into_iter()
        .enumerate()
        {
            scene.add_mesh(
                Mesh::new(CylinderGeometry::new(0.32, 0.22, 0.52, 20), bronze)
                    .with_name(format!("CourtyardUrn{i}"))
                    .with_xyz(ux, 0.28, uz),
            );
            scene.add_mesh(
                Mesh::new(SphereGeometry::new(0.42, 20), cypress)
                    .with_name(format!("CypressShrub{i}"))
                    .with_xyz(ux, 0.82, uz),
            );
        }

        // 5. Refractive glass optical meshes + matching `CausticEmitter`s + emerald `Water`.
        let flint_glass = Self::make_glass_material(1.74, DEFAULT_DISPERSION * 1.15);
        let crown_glass = Self::make_glass_material(1.62, DEFAULT_DISPERSION * 0.90);
        let dense_flint = Self::make_glass_material(1.82, DEFAULT_DISPERSION * 1.35);

        let sphere_mesh = scene.add_mesh(
            Mesh::new(SphereGeometry::new(SPHERE_RADIUS, 40), flint_glass)
                .with_name("FlintGlassSphere")
                .with_position(SPHERE_POS)
                .with_cast_shadow(false),
        );
        let lens_rot = Quat::from_rotation_x(0.34) * Quat::from_rotation_z(-0.22);
        let lens_mesh = scene.add_mesh(
            Mesh::new(
                biconvex_lens_geometry(LENS_APERTURE, LENS_THICKNESS, LENS_CURVATURE),
                crown_glass,
            )
            .with_name("BiconvexOpticalLens")
            .with_transform(Transform::from_translation(LENS_POS).with_rotation(lens_rot))
            .with_cast_shadow(false),
        );
        let prism_mesh = scene.add_mesh(
            Mesh::new(
                prism_wedge_geometry(PRISM_HALF[0], PRISM_HALF[1], PRISM_HALF[2]),
                dense_flint,
            )
            .with_name("DenseFlintPrism")
            .with_position(PRISM_POS)
            .with_cast_shadow(false),
        );

        let _sphere_emitter = scene.add_caustic_emitter(
            CausticEmitter::sphere(SPHERE_POS, SPHERE_RADIUS)
                .with_ior(1.66)
                .with_cauchy_b(0.019),
        );
        let lens_emitter = scene.add_caustic_emitter(
            CausticEmitter::biconvex_lens(LENS_POS, LENS_APERTURE, LENS_THICKNESS, LENS_CURVATURE)
                .with_rotation(lens_rot)
                .with_ior(1.58)
                .with_cauchy_b(0.016),
        );
        let prism_emitter = scene.add_caustic_emitter(
            CausticEmitter::prism(PRISM_POS, Vec3::from_array(PRISM_HALF))
                .with_ior(1.74)
                .with_cauchy_b(0.028),
        );

        let water_node = scene.add_water(
            Water::new(6.2, 4.6)
                .with_position(Vec3::new(0.0, -0.10, -1.0))
                .with_surface(Self::build_water_surface(DEFAULT_WAVE_AMP)),
        );

        let mut built = Self {
            scene,
            water_node,
            sphere_mesh,
            lens_mesh,
            prism_mesh,
            lens_emitter,
            prism_emitter,
            intensity: DEFAULT_INTENSITY,
            dispersion: DEFAULT_DISPERSION,
            wave_amplitude: DEFAULT_WAVE_AMP,
            refractive_shadow: DEFAULT_PENUMBRA,
            animate: true,
            phase: 2.15,
        };
        built.scene.time = 0.85;
        built.sync_optics();
        built.sync_caustics();
        built
    }

    fn make_glass_material(ior: f32, dispersion: f32) -> StandardMaterial {
        let mat = StandardMaterial::refractive_glass(0xffffff, ior, 0.03)
            .with_thickness(0.85)
            .with_clearcoat(0.55, 0.03);
        #[cfg(feature = "pbr-dispersion")]
        let mat = mat.with_dispersion(dispersion);
        #[cfg(not(feature = "pbr-dispersion"))]
        let _ = dispersion;
        mat
    }

    fn build_water_surface(wave_amp: f32) -> WaterSurface {
        let s0 = (0.46 * wave_amp).clamp(0.0, 1.4);
        let s1 = (0.42 * wave_amp).clamp(0.0, 1.3);
        let s2 = (0.28 * wave_amp).clamp(0.0, 1.0);
        let surf = WaterSurface::lake()
            .with_colors_hex(0xd4faf2, 0x093f4c)
            .with_clarity(4.5)
            .with_distortion(0.14)
            .with_roughness(0.04)
            .with_layer(
                0,
                WaveLayer::new(Vec2::new(0.92, 0.38), 0.74, 0.52).with_strength(s0),
            )
            .with_layer(
                1,
                WaveLayer::new(Vec2::new(-0.48, 0.88), 0.56, 0.60).with_strength(s1),
            )
            .with_layer(
                2,
                WaveLayer::new(Vec2::new(0.68, -0.73), 0.42, 0.68).with_strength(s2),
            );
        #[cfg(feature = "water-caustics")]
        let surf = surf.with_caustics(0.0).with_shoreline_foam(0.28);
        surf
    }

    fn sync_optics(&mut self) {
        let prism_rot = Quat::from_rotation_y(self.phase * 0.52 + 0.35)
            * Quat::from_rotation_z(0.26 + 0.12 * (self.phase * 0.8).sin())
            * Quat::from_rotation_x(0.16);
        let lens_rot = Quat::from_rotation_y((self.phase * 0.4).sin() * 0.22)
            * Quat::from_rotation_x(0.34)
            * Quat::from_rotation_z(-0.22);

        if let Some(t) = self.scene.transform_mut(self.prism_mesh) {
            *t = Transform::from_translation(PRISM_POS).with_rotation(prism_rot);
        }
        if let Some(t) = self.scene.transform_mut(self.lens_mesh) {
            *t = Transform::from_translation(LENS_POS).with_rotation(lens_rot);
        }
        let emitters = self.scene.caustic_emitters_mut();
        if let Some(em) = emitters.get_mut(self.lens_emitter) {
            em.transform.rotation = lens_rot;
        }
        if let Some(em) = emitters.get_mut(self.prism_emitter) {
            em.transform.rotation = prism_rot;
        }
    }

    fn sync_caustics(&mut self) {
        if let Some(m) = self.scene.material_mut(self.sphere_mesh) {
            *m = Self::make_glass_material(1.74, self.dispersion * 1.15);
        }
        if let Some(m) = self.scene.material_mut(self.lens_mesh) {
            *m = Self::make_glass_material(1.62, self.dispersion * 0.90);
        }
        if let Some(m) = self.scene.material_mut(self.prism_mesh) {
            *m = Self::make_glass_material(1.82, self.dispersion * 1.35);
        }
        if let Some(w) = self.scene.water_mut(self.water_node) {
            w.surface = Self::build_water_surface(self.wave_amplitude);
        }

        self.scene.set_caustics(Some(
            CausticConfig::new()
                .with_photon_grid(256)
                .with_map_resolution(512)
                .with_extent(8.4)
                .with_focus(Vec3::new(0.0, -0.45, -0.10))
                .with_intensity(self.intensity)
                .with_dispersion(self.dispersion)
                .with_max_gain(20.0)
                .with_water_cauchy_b(0.019)
                .with_water_wave_amplitude(self.wave_amplitude.max(0.05))
                .with_refractive_shadow(self.refractive_shadow),
        ));
    }
}

impl FeatureScene for SpectralCausticsAtelier {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !self.animate || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let clamped = dt.min(0.1);
        self.scene.time += clamped;
        self.phase = (self.phase + clamped) % (TAU * 32.0);
        self.sync_optics();
    }

    fn is_animating(&self) -> bool {
        self.animate
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn anti_aliasing(&self) -> Option<AntiAliasing> {
        Some(AntiAliasing::Taa)
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::slider(
                "intensity",
                "Caustic Intensity",
                self.intensity,
                INTENSITY_RANGE.0,
                INTENSITY_RANGE.1,
            ),
            Control::slider(
                "dispersion",
                "Cauchy Dispersion",
                self.dispersion,
                DISPERSION_RANGE.0,
                DISPERSION_RANGE.1,
            ),
            Control::slider(
                "waves",
                "Wave Amplitude",
                self.wave_amplitude,
                WAVE_AMP_RANGE.0,
                WAVE_AMP_RANGE.1,
            ),
            Control::slider(
                "penumbra",
                "Refractive Penumbra",
                self.refractive_shadow,
                PENUMBRA_RANGE.0,
                PENUMBRA_RANGE.1,
            ),
            Control::toggle("animate", "Animate Waves & Prism", self.animate)
                .with_hint("Steps Gerstner bath ripples and rotates the dense-flint glass prism"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("intensity", ControlInput::Slider(v)) if v.is_finite() => {
                self.intensity = v.clamp(INTENSITY_RANGE.0, INTENSITY_RANGE.1);
                self.sync_caustics();
            }
            ("dispersion", ControlInput::Slider(v)) if v.is_finite() => {
                self.dispersion = v.clamp(DISPERSION_RANGE.0, DISPERSION_RANGE.1);
                self.sync_caustics();
            }
            ("waves", ControlInput::Slider(v)) if v.is_finite() => {
                self.wave_amplitude = v.clamp(WAVE_AMP_RANGE.0, WAVE_AMP_RANGE.1);
                self.sync_caustics();
            }
            ("penumbra", ControlInput::Slider(v)) if v.is_finite() => {
                self.refractive_shadow = v.clamp(PENUMBRA_RANGE.0, PENUMBRA_RANGE.1);
                self.sync_caustics();
            }
            ("animate", ControlInput::Toggle(on)) => {
                self.animate = on;
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new("Photons", "256x256 (65,536)"),
            Readout::new("Caustic Map", "512x512 Rgba16F"),
            Readout::new("Spectrum", "650 / 532 / 460 nm"),
            Readout::new("Emitters", "3 glass + 1 water"),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spectral_caustics_atelier_builds_emitters_water_and_clamps_controls() {
        let mut demo = SpectralCausticsAtelier::new();
        assert!(demo.scene().caustics_active());
        assert_eq!(demo.scene().caustic_emitters().len(), 3);
        assert_eq!(demo.scene().waters().len(), 1);
        assert!(demo.is_animating());

        let rot0 = demo.scene().caustic_emitters()[demo.prism_emitter]
            .transform
            .rotation;
        demo.step(0.5);
        let rot1 = demo.scene().caustic_emitters()[demo.prism_emitter]
            .transform
            .rotation;
        assert!(rot0.dot(rot1).abs() < 0.9999);

        demo.apply("dispersion", ControlInput::Slider(99.0));
        let cfg = demo.scene().caustics.expect("caustics config");
        assert!((cfg.dispersion - DISPERSION_RANGE.1).abs() < 1e-6);

        demo.apply("animate", ControlInput::Toggle(false));
        assert!(!demo.is_animating());
    }
}
