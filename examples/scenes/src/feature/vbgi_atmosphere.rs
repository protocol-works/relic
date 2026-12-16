//! Feature scene `vbgi-atmosphere`: sunlit colored-wall pavilion and receding plaza showcasing
//! Visibility-Bitmask SSGI (`SsaoConfig::with_vbgi`), analytical Rayleigh+Mie procedural sky &
//! cached IBL (`AtmosphereConfig`), cross-fading `Lod`, and compute froxel volumetric fog.

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, AtmosphereConfig, BoxGeometry, CylinderGeometry, DirectionalLight, Geometry, Lod,
    Mesh, Scene, SphereGeometry, StandardMaterial, Transform,
};

use super::{Control, ControlInput, FeatureFroxelFog, FeatureInfo, FeatureScene, FeatureVbgi};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x1a1e28;
const SKY_OPTIONS: &[&str] = &["Golden Hour", "Daylight"];
const GI_RANGE: (f32, f32) = (0.0, 2.0);
const DEFAULT_GI: f32 = 1.35;
const SUN_HEIGHT_RANGE: (f32, f32) = (0.08, 1.10);
const DEFAULT_SUN_HEIGHT: f32 = 0.24;
const FOG_DENSITY_RANGE: (f32, f32) = (0.002, 0.05);
const DEFAULT_FOG_DENSITY: f32 = 0.012;

/// Open-air sunlit gallery pavilion with terracotta and cobalt walls for VBGI color bleed,
/// procedural Rayleigh+Mie sky + cached IBL, cross-fading LOD avenue, and froxel fog.
#[derive(Clone, Debug)]
pub struct VbgiAtmosphere {
    scene: Scene,
    vbgi: bool,
    gi_intensity: f32,
    sky_index: usize,
    sun_height: f32,
    froxel_fog: bool,
    fog_density: f32,
    lod_cross_fade: bool,
}

impl Default for VbgiAtmosphere {
    fn default() -> Self {
        Self::new()
    }
}

impl VbgiAtmosphere {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "vbgi-atmosphere",
        title: "VBGI, Sky & LOD",
        summary: "Sunlit colored walls bounce warm terracotta and cool cobalt light onto the \
                  neutral limestone floor via Visibility-Bitmask SSGI, backed by a procedural \
                  Rayleigh+Mie sky & cached IBL, cross-fading LOD monuments, and froxel fog.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 1.6, -2.0),
            yaw: 0.14,
            pitch: 0.12,
            distance: 10.5,
            fov_y: 0.78,
        },
    };

    /// Builds the sunlit pavilion and receding LOD plaza.
    pub fn new() -> Self {
        let mut demo = Self {
            scene: Scene::new(),
            vbgi: true,
            gi_intensity: DEFAULT_GI,
            sky_index: 0,
            sun_height: DEFAULT_SUN_HEIGHT,
            froxel_fog: true,
            fog_density: DEFAULT_FOG_DENSITY,
            lod_cross_fade: true,
        };
        demo.rebuild();
        demo
    }

    fn sun_direction(&self) -> Vec3 {
        let (sin_h, cos_h) = self.sun_height.sin_cos();
        Vec3::new(0.78 * cos_h, sin_h, -0.62 * cos_h).normalize()
    }

    fn atmosphere_config(&self) -> AtmosphereConfig {
        if self.sky_index == 0 {
            AtmosphereConfig::golden_hour()
        } else {
            AtmosphereConfig::daylight()
        }
    }

    fn sync_sky_and_sun(&mut self) {
        let sun_hex = if self.sky_index == 0 {
            0xffd4a0
        } else {
            0xfff6e8
        };
        self.scene.directional_light = DirectionalLight::new(self.sun_direction(), 2.6)
            .with_color_hex(sun_hex)
            .with_csm(3, 64.0)
            .with_cast_shadow(true);
        self.scene.set_atmosphere(Some(self.atmosphere_config()));
    }

    fn rebuild(&mut self) {
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_atmosphere(self.atmosphere_config())
            .with_ambient_light(AmbientLight::new(0xd4dff5, 0.16));

        let limestone = StandardMaterial::from_hex(0xd6d2c8).with_roughness(0.88);
        let terracotta = StandardMaterial::from_hex(0xd63b2b).with_roughness(0.82);
        let cobalt = StandardMaterial::from_hex(0x2c6ad6).with_roughness(0.82);
        let alabaster = StandardMaterial::from_hex(0xeae7df).with_roughness(0.55);

        // Plaza limestone floor.
        scene.add(
            Mesh::new(BoxGeometry::new(34.0, 0.3, 46.0), limestone)
                .with_name("PlazaFloor")
                .with_xyz(0.0, -0.15, -14.0),
        );

        // Terracotta left wall & cobalt right wall framing the VBGI bounce zone.
        scene.add(
            Mesh::new(BoxGeometry::new(0.45, 4.2, 8.5), terracotta)
                .with_name("TerracottaWall")
                .with_xyz(-4.2, 2.1, -1.5),
        );
        scene.add(
            Mesh::new(BoxGeometry::new(0.45, 4.2, 8.5), cobalt)
                .with_name("CobaltWall")
                .with_xyz(4.2, 2.1, -1.5),
        );

        // Central matte white plinth + orb to catch bilateral color bleed from both walls.
        scene.add(
            Mesh::new(BoxGeometry::new(1.5, 1.3, 1.5), alabaster)
                .with_name("CenterPlinth")
                .with_xyz(0.0, 0.65, -1.5),
        );
        scene.add(
            Mesh::new(SphereGeometry::new(0.75, 48), alabaster)
                .with_name("CenterOrb")
                .with_xyz(0.0, 2.05, -1.5),
        );

        // Side matte columns showing local occlusion + bounce tint near each colored wall.
        for (name, x) in [("LeftColumn", -2.55_f32), ("RightColumn", 2.55_f32)] {
            scene.add(
                Mesh::new(CylinderGeometry::uniform(0.38, 3.6, 32), alabaster)
                    .with_name(name)
                    .with_xyz(x, 1.8, -1.5),
            );
        }

        // Receding avenue of 3-tier LOD monuments with optional IGN cross-fade.
        let cross_fade = if self.lod_cross_fade { 0.28 } else { 0.0 };
        let bronze = StandardMaterial::from_hex(0xc49558)
            .with_metallic(0.85)
            .with_roughness(0.36);
        let hi_geo: Geometry = SphereGeometry::new(0.72, 40);
        let mid_geo: Geometry = SphereGeometry::new(0.72, 14);
        let lo_geo: Geometry = SphereGeometry::new(0.72, 6);

        for i in 0..6 {
            let z = -7.0 - i as f32 * 5.2;
            for side in [-1.0_f32, 1.0_f32] {
                let x = side * 3.8;
                scene.add(
                    Mesh::new(BoxGeometry::new(0.85, 1.6, 0.85), limestone)
                        .with_name(format!(
                            "LodPedestal_{i}_{}",
                            if side < 0.0 { "L" } else { "R" }
                        ))
                        .with_xyz(x, 0.8, z),
                );
                let lod = Lod::new(bronze)
                    .with_name(format!(
                        "LodMonument_{i}_{}",
                        if side < 0.0 { "L" } else { "R" }
                    ))
                    .with_level(0.0, hi_geo.clone())
                    .with_level(14.0, mid_geo.clone())
                    .with_level(26.0, lo_geo.clone())
                    .with_cross_fade(cross_fade)
                    .with_transform(Transform::from_xyz(x, 2.32, z));
                scene.add_lod(lod);
            }
        }

        self.scene = scene;
        self.sync_sky_and_sun();
    }
}

impl FeatureScene for VbgiAtmosphere {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn vbgi(&self) -> Option<FeatureVbgi> {
        Some(FeatureVbgi {
            enabled: self.vbgi,
            gi_intensity: self.gi_intensity,
            radius: 1.6,
        })
    }

    fn froxel_fog(&self) -> Option<FeatureFroxelFog> {
        let color = if self.sky_index == 0 {
            [1.0, 0.84, 0.66]
        } else {
            [0.82, 0.89, 0.98]
        };
        self.froxel_fog.then_some(FeatureFroxelFog {
            density: self.fog_density,
            anisotropy: 0.45,
            max_distance: 64.0,
            color,
        })
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::toggle("vbgi", "Visibility-bitmask GI", self.vbgi)
                .with_hint("Screen-space color bounce from the terracotta and cobalt walls"),
            Control::slider(
                "gi-intensity",
                "GI bounce",
                self.gi_intensity,
                GI_RANGE.0,
                GI_RANGE.1,
            ),
            Control::choice("sky", "Atmosphere sky", SKY_OPTIONS, self.sky_index)
                .with_hint("Procedural Rayleigh+Mie sky and cached PMREM IBL"),
            Control::slider(
                "sun-height",
                "Sun height",
                self.sun_height,
                SUN_HEIGHT_RANGE.0,
                SUN_HEIGHT_RANGE.1,
            ),
            Control::toggle("froxel-fog", "Froxel volumetric fog", self.froxel_fog)
                .with_hint("96x54x48 compute volumetric fog with temporal reprojection"),
            Control::slider(
                "fog-density",
                "Fog density",
                self.fog_density,
                FOG_DENSITY_RANGE.0,
                FOG_DENSITY_RANGE.1,
            ),
            Control::toggle("lod-fade", "LOD cross-fade", self.lod_cross_fade)
                .with_hint("IGN-dithered transitions across the receding plaza monuments"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("vbgi", ControlInput::Toggle(on)) => self.vbgi = on,
            ("gi-intensity", ControlInput::Slider(v)) if v.is_finite() => {
                self.gi_intensity = v.clamp(GI_RANGE.0, GI_RANGE.1);
            }
            ("sky", ControlInput::Choice(idx)) if idx < SKY_OPTIONS.len() => {
                self.sky_index = idx;
                self.sync_sky_and_sun();
            }
            ("sun-height", ControlInput::Slider(v)) if v.is_finite() => {
                self.sun_height = v.clamp(SUN_HEIGHT_RANGE.0, SUN_HEIGHT_RANGE.1);
                self.sync_sky_and_sun();
            }
            ("froxel-fog", ControlInput::Toggle(on)) => self.froxel_fog = on,
            ("fog-density", ControlInput::Slider(v)) if v.is_finite() => {
                self.fog_density = v.clamp(FOG_DENSITY_RANGE.0, FOG_DENSITY_RANGE.1);
            }
            ("lod-fade", ControlInput::Toggle(on)) if on != self.lod_cross_fade => {
                self.lod_cross_fade = on;
                self.rebuild();
            }
            _ => {}
        }
    }
}
