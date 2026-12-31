//! Feature scene `character-shading`: close-up character look-dev studio showcasing
//! physically-based **Marschner / Chiang 2016 dual-specular (`R / TT / TRT`) hair coiffures**
//! (Obsidian, Auburn, Silver-Blonde) under an orbiting golden rim backlight alongside a **macro
//! anatomical eyeball pair** demonstrating Snell corneal dome refraction parallax, pupil dilation,
//! radial iris stroma fibers, key-light concave iris bowl caustics, and wet limbal tear meniscus.

mod assets;

use std::f32::consts::{FRAC_PI_2, TAU};
use std::sync::Arc;

use relic_core::glam::{EulerRot, Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, CylinderGeometry, DirectionalLight, EyeParams, Geometry,
    HemisphereLight, MarschnerHairParams, Mesh, NodeId, PhysicalMaterial, PointLight, Scene,
    SphereGeometry, StandardMaterial, TextureId, TorusGeometry, Transform,
};

use self::assets::{
    cached_anatomical_eyeball_mesh, cached_character_textures, cached_coiffure_meshes,
};
use super::{
    AntiAliasing, Control, ControlInput, FeatureInfo, FeatureScene, FeatureToneMapping, Readout,
};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x07080c;

const MELANIN_RANGE: (f32, f32) = (0.0, 1.0);
const REDNESS_RANGE: (f32, f32) = (0.0, 1.0);
const TILT_RANGE: (f32, f32) = (-0.16, 0.16);
const PUPIL_RANGE: (f32, f32) = (0.08, 0.45);

const DEFAULT_MELANIN: f32 = 0.50;
const DEFAULT_REDNESS: f32 = 0.88;
const DEFAULT_CUTICLE_TILT: f32 = 0.055;
const DEFAULT_PUPIL_RADIUS: f32 = 0.21;

const IRIS_PRESET_LABELS: &[&str] = &["Amber", "Emerald", "Sapphire", "Hazel"];

/// Named anatomical iris pigment presets selectable in [`CharacterShading`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CharacterIrisPreset {
    /// Golden-honey collarette with burnt-copper outer stroma.
    Amber,
    /// Luminous jade-gold collarette with deep forest-teal outer stroma.
    #[default]
    Emerald,
    /// Icy cerulean collarette with deep cobalt-navy outer stroma.
    Sapphire,
    /// Warm amber peripupillary ring with olive-moss outer stroma.
    Hazel,
}

impl CharacterIrisPreset {
    const ALL: [Self; 4] = [Self::Amber, Self::Emerald, Self::Sapphire, Self::Hazel];

    const fn index(self) -> usize {
        match self {
            Self::Amber => 0,
            Self::Emerald => 1,
            Self::Sapphire => 2,
            Self::Hazel => 3,
        }
    }

    fn from_index(idx: usize) -> Self {
        Self::ALL.get(idx).copied().unwrap_or_default()
    }

    const fn label(self) -> &'static str {
        IRIS_PRESET_LABELS[self.index()]
    }

    const fn params(self) -> EyeParams {
        match self {
            Self::Amber => EyeParams::amber(),
            Self::Emerald => EyeParams::emerald(),
            Self::Sapphire => EyeParams::sapphire(),
            Self::Hazel => EyeParams::hazel(),
        }
    }
}

/// Interactive portrait/macro look-dev studio staging 3 sculpted Marschner hair coiffures
/// (Obsidian, Auburn, Silver-Blonde) and a close-up anatomical eyeball pair.
pub struct CharacterShading {
    scene: Scene,
    hair_nodes: [NodeId; 3],
    eye_nodes: [NodeId; 2],
    rim_light: usize,
    rim_beacon: NodeId,
    hair_albedo: TextureId,
    hair_normal: TextureId,
    hair_roughness: TextureId,
    sclera_albedo: TextureId,
    sclera_normal: TextureId,
    hair_melanin: f32,
    melanin_redness: f32,
    cuticle_tilt: f32,
    pupil_dilation: f32,
    iris_preset: CharacterIrisPreset,
    rim_light_orbit: bool,
    orbit_phase: f32,
}

impl Default for CharacterShading {
    fn default() -> Self {
        Self::new()
    }
}

impl CharacterShading {
    /// Menu, description, and portrait-telephoto framing for the feature registry.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "character-shading",
        title: "Character Hair & Eyes",
        summary: "Physically-based Marschner / Chiang 2016 dual-specular hair (shifted R / TT / \
                  TRT lobes, eumelanin/pheomelanin absorption, azimuthal caustics, dual-scatter) \
                  and Snell-refracted cornea/iris eye shading with anterior-chamber parallax, \
                  pupil dilation, radial stroma fibers, and concave iris bowl caustics.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 1.30, 0.30),
            yaw: 0.02,
            pitch: 0.075,
            distance: 4.45,
            fov_y: 0.48,
        },
    };

    /// Builds the portrait/macro character look-dev studio.
    pub fn new() -> Self {
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0x141620, 0.16))
            .with_hemisphere_light(HemisphereLight::new(0x88a8e8, 0x181210, 0.20))
            // Clean neutral-daylight upper-right portrait key light (`54°` elevation) creating
            // razor-sharp corneal catchlights, lower-left concave iris bowl caustics, and crisp
            // cool-white `R` bands clearly separated above pigment-saturated `TRT` hair bands.
            .with_directional_light(
                DirectionalLight::new(Vec3::new(0.32, 0.76, 0.56), 1.34)
                    .with_color_hex(0xf8fbff)
                    .with_cast_shadow(true)
                    .with_shadow_extent(5.5),
            );
        scene.studio_fill_intensity = 0.12;

        // Orbiting golden rim / backlight strictly behind the 3 hair coiffures to ignite
        // forward-scattered TT golden/auburn halos along the outer waves.
        let init_rim_pos = Self::rim_orbit_position(0.0);
        let rim_light = scene.add_point_light(PointLight::new(init_rim_pos, 0xffb240, 15.0, 12.0));
        // Soft cool sapphire studio fill from front-left for dual corneal catchlights & sculpting.
        scene.add_point_light(PointLight::new(
            Vec3::new(-3.1, 1.65, 2.55),
            0x72a6ff,
            3.4,
            12.0,
        ));
        // Gentle warm tabletop bounce fill lifting the macro eyeball pair underside without bloom.
        scene.add_point_light(PointLight::new(
            Vec3::new(0.0, 0.42, 2.35),
            0xffe4c4,
            1.2,
            6.5,
        ));

        let tex = cached_character_textures();
        let hair_albedo = scene.add_texture(tex.hair_albedo.clone());
        let hair_normal = scene.add_texture(tex.hair_normal.clone());
        let hair_roughness = scene.add_texture(tex.hair_roughness.clone());
        let sclera_albedo = scene.add_texture(tex.sclera_albedo.clone());
        let sclera_normal = scene.add_texture(tex.sclera_normal.clone());
        let slate_albedo = scene.add_texture(tex.slate_albedo.clone());
        let slate_normal = scene.add_texture(tex.slate_normal.clone());

        // Brushed charcoal-slate studio table & deep portrait cyclorama backdrop.
        let slate_mat = StandardMaterial::dielectric_hex(0xb8beca, 0.44)
            .with_albedo_map(slate_albedo)
            .with_normal_map(slate_normal)
            .with_normal_scale(0.45)
            .with_uv_scale(5.0, 3.5);
        scene.add(
            Mesh::new(BoxGeometry::new(11.0, 0.18, 8.0), slate_mat)
                .with_name("Studio stage")
                .with_xyz(0.0, -0.09, 0.0),
        );
        scene.add(
            Mesh::new(
                BoxGeometry::new(11.0, 5.2, 0.22),
                slate_mat
                    .with_color_hex(0x161922)
                    .with_roughness(0.86)
                    .with_normal_scale(0.20),
            )
            .with_name("Studio backdrop")
            .with_xyz(0.0, 2.5, -2.55),
        );

        // Glowing golden filament orb marking the orbiting rim light position.
        let rim_beacon = scene.add(
            Mesh::new(
                SphereGeometry::new(0.075, 20),
                StandardMaterial::emissive_hex(0xffcb6b, 2.8),
            )
            .with_name("Golden rim light beacon")
            .with_position(init_rim_pos)
            .with_cast_shadow(false),
        );

        let porcelain_bust = StandardMaterial::dielectric_hex(0x23252e, 0.36).with_rim(0.18);
        let dark_ebony = StandardMaterial::dielectric_hex(0x14161c, 0.32);
        let satin_brass = StandardMaterial::metal_hex(0xd6b064, 0.24).with_rim(0.28);

        // Midground Triptych: 3 look-dev mannequin busts + sculpted S-wave hair coiffures
        // (Left = Obsidian, Center = Auburn hero elevated above foreground eyes, Right = Silver-Blonde).
        let bust_specs = [
            ("Obsidian", Vec3::new(-1.34, 1.70, -0.18), 0.18_f32),
            ("Auburn", Vec3::new(0.0, 1.88, -0.32), -0.04_f32),
            ("Silver-Blonde", Vec3::new(1.34, 1.70, -0.18), -0.18_f32),
        ];
        let coiffures = cached_coiffure_meshes();
        let hair_nodes: [NodeId; 3] = std::array::from_fn(|idx| {
            let (label, head_pos, yaw) = bust_specs[idx];
            let col_h = (head_pos.y - 0.46).max(0.4);
            scene.add(
                Mesh::new(CylinderGeometry::new(0.20, 0.28, col_h, 32), dark_ebony)
                    .with_name(format!("{label} plinth"))
                    .with_xyz(head_pos.x, col_h * 0.5, head_pos.z),
            );
            scene.add(
                Mesh::new(TorusGeometry::new(0.215, 0.022, 16, 40), satin_brass)
                    .with_name(format!("{label} brass collar"))
                    .with_xyz(head_pos.x, col_h + 0.01, head_pos.z)
                    .with_rotation(Quat::from_rotation_x(FRAC_PI_2)),
            );
            // Featureless sculpted mannequin cranium & neck inside the coiffure (recessed inside
            // `cap_radius = 0.365` so hair waves remain completely unobstructed).
            scene.add(
                Mesh::new(SphereGeometry::new(0.335, 40), porcelain_bust)
                    .with_name(format!("{label} head form"))
                    .with_transform(
                        Transform::from_translation(head_pos + Vec3::new(0.0, -0.04, 0.02))
                            .with_rotation(Quat::from_rotation_y(yaw))
                            .with_scale(Vec3::new(0.86, 1.06, 0.92)),
                    ),
            );

            let hair_mat = Self::build_coiffure_material(
                idx,
                hair_albedo,
                hair_normal,
                hair_roughness,
                DEFAULT_MELANIN,
                DEFAULT_REDNESS,
                DEFAULT_CUTICLE_TILT,
            );
            scene.add(
                Mesh::new(Geometry::Custom(Arc::clone(&coiffures[idx])), hair_mat)
                    .with_name(format!("{label} Marschner coiffure"))
                    .with_transform(
                        Transform::from_translation(head_pos).with_rotation(Quat::from_euler(
                            EulerRot::XYZ,
                            0.06,
                            yaw,
                            0.0,
                        )),
                    ),
            )
        });

        // Foreground Macro Centerpiece: anatomical eyeball pair mounted on brass look-dev cradles.
        // Left eye faces nearly into the camera lens (`+9°`) to display radial stroma fibers,
        // pupil dilation, and opposite-side iris bowl caustics; right eye turns `-39°` three-quarter
        // oblique so Snell corneal dome refraction parallax recesses the pupil beneath the dome.
        let eye_mesh = cached_anatomical_eyeball_mesh();
        let eye_mat = Self::build_eye_material(
            sclera_albedo,
            sclera_normal,
            CharacterIrisPreset::default(),
            DEFAULT_PUPIL_RADIUS,
        );
        let eye_radius = 0.345_f32;
        let eye_specs = [
            (
                "Left macro eye (frontal iris & caustic)",
                Vec3::new(-0.46, 0.78, 1.04),
                Quat::from_euler(EulerRot::YXZ, 0.15, -0.06, 0.0),
            ),
            (
                "Right macro eye (oblique Snell parallax)",
                Vec3::new(0.46, 0.78, 1.04),
                Quat::from_euler(EulerRot::YXZ, -0.68, -0.07, 0.0),
            ),
        ];

        // Shared dark-ebony macro optical bridge & twin brass gimbal rings.
        scene.add(
            Mesh::new(BoxGeometry::new(1.56, 0.10, 0.44), dark_ebony)
                .with_name("Macro optical bench")
                .with_xyz(0.0, 0.05, 1.04),
        );
        let eye_nodes: [NodeId; 2] = std::array::from_fn(|idx| {
            let (name, pos, rot) = eye_specs[idx];
            let cup_y = pos.y - eye_radius * 0.76;
            let stem_h = (cup_y - 0.10).max(0.12);
            scene.add(
                Mesh::new(CylinderGeometry::new(0.042, 0.064, stem_h, 24), satin_brass)
                    .with_name(format!("Eye cradle stem {idx}"))
                    .with_xyz(pos.x, 0.10 + stem_h * 0.5, pos.z),
            );
            // Polished brass chalice cradle ring beneath the lower sclera so 100% of the cornea,
            // limbus, iris, and pupil remain unobstructed.
            scene.add(
                Mesh::new(
                    TorusGeometry::new(eye_radius * 0.66, 0.020, 16, 48),
                    satin_brass,
                )
                .with_name(format!("Eye brass chalice ring {idx}"))
                .with_xyz(pos.x, cup_y, pos.z)
                .with_rotation(Quat::from_rotation_x(FRAC_PI_2)),
            );
            scene.add(
                Mesh::new(Geometry::Custom(Arc::clone(&eye_mesh)), eye_mat)
                    .with_name(name)
                    .with_transform(
                        Transform::from_translation(pos)
                            .with_rotation(rot)
                            .with_scale(Vec3::splat(eye_radius)),
                    ),
            )
        });

        Self {
            scene,
            hair_nodes,
            eye_nodes,
            rim_light,
            rim_beacon,
            hair_albedo,
            hair_normal,
            hair_roughness,
            sclera_albedo,
            sclera_normal,
            hair_melanin: DEFAULT_MELANIN,
            melanin_redness: DEFAULT_REDNESS,
            cuticle_tilt: DEFAULT_CUTICLE_TILT,
            pupil_dilation: DEFAULT_PUPIL_RADIUS,
            iris_preset: CharacterIrisPreset::default(),
            rim_light_orbit: true,
            orbit_phase: 0.0,
        }
    }

    fn rim_orbit_position(phase: f32) -> Vec3 {
        // Sweeps an elevated golden rim arc strictly behind the 3 coiffures (`z ≈ -1.85..-2.25`)
        // so backlit TT halos sweep visibly across the silhouettes from `t = 0.0` to `t = 3.0`.
        let angle = -0.34 + phase * 0.44;
        Vec3::new(
            angle.sin() * 2.15,
            2.22 + (phase * 0.45).cos() * 0.14,
            -1.82 - angle.cos().abs() * 0.42,
        )
    }

    fn coiffure_hair_params(
        index: usize,
        melanin: f32,
        redness: f32,
        cuticle_tilt: f32,
    ) -> MarschnerHairParams {
        let delta_m = melanin - DEFAULT_MELANIN;
        let delta_r = redness - DEFAULT_REDNESS;
        match index {
            // Left: Obsidian preset shifted smoothly when the user drags melanin/redness/tilt.
            0 => MarschnerHairParams::obsidian()
                .with_melanin((0.95 + delta_m * 0.55).clamp(0.0, 1.0))
                .with_melanin_redness((0.06 + delta_r * 0.35).clamp(0.0, 1.0))
                .with_cuticle_tilt(cuticle_tilt),
            // Center hero: directly driven by `(melanin, melanin_redness, cuticle_tilt)` (Auburn at defaults).
            1 => MarschnerHairParams::auburn()
                .with_melanin(melanin)
                .with_melanin_redness(redness)
                .with_cuticle_tilt(cuticle_tilt),
            // Right: Silver-Blonde preset shifted proportionally by live controls.
            _ => MarschnerHairParams::silver_blonde()
                .with_melanin((0.09 + delta_m * 0.55).clamp(0.0, 1.0))
                .with_melanin_redness((0.22 + delta_r * 0.45).clamp(0.0, 1.0))
                .with_cuticle_tilt(cuticle_tilt * 0.92),
        }
    }

    fn build_coiffure_material(
        index: usize,
        albedo_map: TextureId,
        normal_map: TextureId,
        roughness_map: TextureId,
        melanin: f32,
        redness: f32,
        cuticle_tilt: f32,
    ) -> PhysicalMaterial {
        let hair = Self::coiffure_hair_params(index, melanin, redness, cuticle_tilt);
        PhysicalMaterial::dielectric_hex(0xffffff, hair.roughness)
            .with_albedo_map(albedo_map)
            .with_normal_map(normal_map)
            .with_roughness_map(roughness_map)
            .with_normal_scale(0.24)
            .with_rim(0.08)
            .with_marschner_hair(hair)
    }

    fn build_eye_material(
        sclera_albedo: TextureId,
        sclera_normal: TextureId,
        preset: CharacterIrisPreset,
        pupil_radius: f32,
    ) -> PhysicalMaterial {
        let eye = preset.params().with_pupil_radius(pupil_radius);
        PhysicalMaterial::dielectric_hex(0xffffff, 0.12)
            .with_albedo_map(sclera_albedo)
            .with_normal_map(sclera_normal)
            .with_normal_scale(0.32)
            .with_rim(0.22)
            .with_eye(eye)
    }

    fn sync_hair_materials(&mut self) {
        for (idx, &node) in self.hair_nodes.iter().enumerate() {
            let mat = Self::build_coiffure_material(
                idx,
                self.hair_albedo,
                self.hair_normal,
                self.hair_roughness,
                self.hair_melanin,
                self.melanin_redness,
                self.cuticle_tilt,
            );
            if let Some(slot) = self.scene.material_mut(node) {
                *slot = mat;
            }
        }
    }

    fn sync_eye_materials(&mut self) {
        let mat = Self::build_eye_material(
            self.sclera_albedo,
            self.sclera_normal,
            self.iris_preset,
            self.pupil_dilation,
        );
        for &node in &self.eye_nodes {
            if let Some(slot) = self.scene.material_mut(node) {
                *slot = mat;
            }
        }
    }
}

impl FeatureScene for CharacterShading {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !self.rim_light_orbit || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.orbit_phase = (self.orbit_phase + dt) % (TAU * 16.0);
        let pos = Self::rim_orbit_position(self.orbit_phase);
        if let Some(light) = self.scene.point_lights_mut().get_mut(self.rim_light) {
            light.position = pos;
        }
        if let Some(t) = self.scene.transform_mut(self.rim_beacon) {
            t.position = pos;
        }
    }

    fn is_animating(&self) -> bool {
        self.rim_light_orbit
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::slider(
                "hair-melanin",
                "Hair Melanin",
                self.hair_melanin,
                MELANIN_RANGE.0,
                MELANIN_RANGE.1,
            ),
            Control::slider(
                "melanin-redness",
                "Melanin Redness",
                self.melanin_redness,
                REDNESS_RANGE.0,
                REDNESS_RANGE.1,
            ),
            Control::slider(
                "cuticle-tilt",
                "Cuticle Tilt",
                self.cuticle_tilt,
                TILT_RANGE.0,
                TILT_RANGE.1,
            ),
            Control::slider(
                "pupil-dilation",
                "Pupil Dilation",
                self.pupil_dilation,
                PUPIL_RANGE.0,
                PUPIL_RANGE.1,
            ),
            Control::choice(
                "iris-preset",
                "Iris Preset",
                IRIS_PRESET_LABELS,
                self.iris_preset.index(),
            ),
            Control::toggle("rim-light-orbit", "Rim Light Orbit", self.rim_light_orbit),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("hair-melanin", ControlInput::Slider(v)) if v.is_finite() => {
                self.hair_melanin = v.clamp(MELANIN_RANGE.0, MELANIN_RANGE.1);
                self.sync_hair_materials();
            }
            ("melanin-redness", ControlInput::Slider(v)) if v.is_finite() => {
                self.melanin_redness = v.clamp(REDNESS_RANGE.0, REDNESS_RANGE.1);
                self.sync_hair_materials();
            }
            ("cuticle-tilt", ControlInput::Slider(v)) if v.is_finite() => {
                self.cuticle_tilt = v.clamp(TILT_RANGE.0, TILT_RANGE.1);
                self.sync_hair_materials();
            }
            ("pupil-dilation", ControlInput::Slider(v)) if v.is_finite() => {
                self.pupil_dilation = v.clamp(PUPIL_RANGE.0, PUPIL_RANGE.1);
                self.sync_eye_materials();
            }
            ("iris-preset", ControlInput::Choice(idx)) => {
                self.iris_preset = CharacterIrisPreset::from_index(idx);
                self.sync_eye_materials();
            }
            ("rim-light-orbit", ControlInput::Toggle(on)) => {
                self.rim_light_orbit = on;
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        let hero_hair = Self::coiffure_hair_params(
            1,
            self.hair_melanin,
            self.melanin_redness,
            self.cuticle_tilt,
        );
        let sigma = hero_hair.absorption_sigma_a();
        let r_deg = (-2.0 * self.cuticle_tilt).to_degrees();
        let trt_deg = (4.0 * self.cuticle_tilt).to_degrees();
        vec![
            Readout::new("R / TRT shift", format!("{r_deg:+.1}° / {trt_deg:+.1}°")),
            Readout::new(
                "Absorption σa",
                format!("[{:.2}, {:.2}, {:.2}]", sigma[0], sigma[1], sigma[2]),
            ),
            Readout::new(
                "Pupil / Cornea",
                format!("{:.2} / 1.376", self.pupil_dilation),
            ),
            Readout::new("Iris preset", self.iris_preset.label()),
        ]
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn anti_aliasing(&self) -> Option<AntiAliasing> {
        Some(AntiAliasing::Fxaa)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn character_shading_controls_update_hair_and_eye_params_and_step_deterministically() {
        let mut scene = CharacterShading::new();
        assert_eq!(CharacterShading::INFO.id, "character-shading");
        assert!(scene.is_animating());

        scene.apply("hair-melanin", ControlInput::Slider(0.82));
        scene.apply("melanin-redness", ControlInput::Slider(0.25));
        scene.apply("cuticle-tilt", ControlInput::Slider(0.09));
        scene.apply("pupil-dilation", ControlInput::Slider(0.38));
        scene.apply("iris-preset", ControlInput::Choice(2));
        scene.apply("hair-melanin", ControlInput::Slider(f32::NAN));

        let hero_mat = scene
            .scene
            .material_mut(scene.hair_nodes[1])
            .copied()
            .unwrap_or_default();
        let hair = hero_mat.marschner_hair.unwrap_or_default();
        assert!((hair.melanin - 0.82).abs() < 1e-6);
        assert!((hair.melanin_redness - 0.25).abs() < 1e-6);
        assert!((hair.cuticle_tilt - 0.09).abs() < 1e-6);

        let eye_mat = scene
            .scene
            .material_mut(scene.eye_nodes[0])
            .copied()
            .unwrap_or_default();
        let eye = eye_mat.eye.unwrap_or_default();
        assert!((eye.pupil_radius - 0.38).abs() < 1e-6);
        assert_eq!(eye.iris_color, EyeParams::sapphire().iris_color);

        let before = scene
            .scene
            .point_lights()
            .get(scene.rim_light)
            .map(|l| l.position)
            .unwrap_or(Vec3::ZERO);
        scene.step(0.75);
        let after = scene
            .scene
            .point_lights()
            .get(scene.rim_light)
            .map(|l| l.position)
            .unwrap_or(Vec3::ZERO);
        assert_ne!(before, after);

        scene.apply("rim-light-orbit", ControlInput::Toggle(false));
        assert!(!scene.is_animating());
    }
}
