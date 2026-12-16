//! Feature scene `pbr-papers`: modern PBR research primitives — Turquin multi-scattering GGX,
//! Khronos PBR Neutral tone mapping, SIGGRAPH 2025 stochastic microfacet glints, and Mikkelsen
//! hex-tiling on a procedural stone floor.

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, DirectionalLight, HemisphereLight, Mesh, Scene, SphereGeometry,
    StandardMaterial, Texture2D, TorusGeometry,
};

use super::{Control, ControlInput, FeatureInfo, FeatureScene, FeatureToneMapping};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x0e1118;
const TONE_MAP_OPTIONS: &[&str] = &["PBR Neutral", "AgX", "ACES"];
const GLINT_STRENGTH_RANGE: (f32, f32) = (0.0, 3.0);
const DEFAULT_GLINT_STRENGTH: f32 = 1.8;
const DEFAULT_GLINT_DENSITY: f32 = 96.0;

/// Procedural stone-tile albedo texture with distinct grain and mortar lines so periodic UV
/// repetition is obvious when hex-tiling is disabled and broken up when enabled.
fn procedural_stone_tile_texture() -> Texture2D {
    let size = 128u32;
    let mut pixels = vec![0u8; (size * size * 4) as usize];
    for y in 0..size {
        for x in 0..size {
            let idx = ((y * size + x) * 4) as usize;
            let u = x as f32 / size as f32;
            let v = y as f32 / size as f32;

            // Deterministic tile hash + subtle directional mineral vein.
            let h = ((x.wrapping_mul(374_761_393) ^ y.wrapping_mul(668_265_263))
                .wrapping_mul(1_274_126_177)
                >> 24) as f32
                / 255.0;
            let vein =
                ((u * std::f32::consts::TAU + (v * std::f32::consts::TAU).sin() * 1.4).sin() * 0.5
                    + 0.5)
                    .powf(2.0);
            let patch = if (u - 0.35).hypot(v - 0.62) < 0.22 {
                0.78
            } else {
                1.0
            };
            let border = x < 3 || y < 3 || (x > 61 && x < 65 && y < 64);

            let (r, g, b) = if border {
                (68.0, 65.0, 61.0)
            } else {
                let base = (128.0 + vein * 42.0 + (h - 0.5) * 26.0) * patch;
                (base * 1.03, base * 0.99, base * 0.93)
            };
            pixels[idx] = r.clamp(0.0, 255.0) as u8;
            pixels[idx + 1] = g.clamp(0.0, 255.0) as u8;
            pixels[idx + 2] = b.clamp(0.0, 255.0) as u8;
            pixels[idx + 3] = 255;
        }
    }
    Texture2D::from_rgba8(size, size, pixels)
}

/// Interactive showcase for Relic's modern PBR paper features:
/// multi-scattering GGX, Khronos PBR Neutral tone mapping, stochastic glints, and hex-tiling.
#[derive(Clone, Debug)]
pub struct PbrPapers {
    scene: Scene,
    floor_tex: Texture2D,
    multi_scatter: bool,
    tone_map_index: usize,
    glints: bool,
    glint_strength: f32,
    hex_tiling: bool,
}

impl Default for PbrPapers {
    fn default() -> Self {
        Self::new()
    }
}

impl PbrPapers {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "pbr-papers",
        title: "Modern PBR Papers",
        summary: "Turquin multi-scattering GGX keeps rough gold bright instead of darkening, \
                  Khronos PBR Neutral preserves midtone hues under bright highlights, SIGGRAPH \
                  2025 stochastic glints add microfacet sparkle, and Mikkelsen hex-tiling breaks \
                  floor texture repetition.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 0.9, 0.0),
            yaw: 0.28,
            pitch: 0.22,
            distance: 9.2,
            fov_y: 0.72,
        },
    };

    /// Builds the PBR research showcase with all four features active.
    pub fn new() -> Self {
        let floor_tex = procedural_stone_tile_texture();
        let mut demo = Self {
            scene: Scene::new(),
            floor_tex,
            multi_scatter: true,
            tone_map_index: 0,
            glints: true,
            glint_strength: DEFAULT_GLINT_STRENGTH,
            hex_tiling: true,
        };
        demo.rebuild();
        demo
    }

    fn rebuild(&mut self) {
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_multi_scattering_ggx(self.multi_scatter)
            .with_ambient_light(AmbientLight::new(0xcad6f0, 0.22))
            .with_hemisphere_light(HemisphereLight::new(0xdfe8ff, 0x2a241d, 0.42));

        scene.directional_light = DirectionalLight::new(Vec3::new(0.65, 1.0, 0.55), 3.4)
            .with_color_hex(0xfff1dc)
            .with_csm(3, 36.0)
            .with_cast_shadow(true);

        // Wide tiled stone floor demonstrating Mikkelsen hex-tiling.
        let floor_tex_id = scene.add_texture(self.floor_tex.clone());
        let floor_mat = StandardMaterial::from_hex(0xd6d2c8)
            .with_roughness(0.78)
            .with_albedo_map(floor_tex_id)
            .with_uv_scale(14.0, 14.0)
            .with_hex_tiling(self.hex_tiling);
        scene.add(
            Mesh::new(BoxGeometry::new(28.0, 0.2, 28.0), floor_mat)
                .with_name("HexTiledFloor")
                .with_xyz(0.0, -0.1, 0.0),
        );

        // Back row: 5 gold spheres across roughness 0.10..=0.95 to show Multi-Scattering GGX
        // energy conservation (toggling multi-scattering off visibly darkens the rough end).
        let roughness_steps = [0.10_f32, 0.35, 0.60, 0.80, 0.95];
        for (i, &roughness) in roughness_steps.iter().enumerate() {
            let x = (i as f32 - 2.0) * 1.75;
            let mat = StandardMaterial::from_hex(0xf0be5c)
                .with_metallic(1.0)
                .with_roughness(roughness);
            scene.add(
                Mesh::new(SphereGeometry::new(0.66, 48), mat)
                    .with_name(format!("GoldRough{i}"))
                    .with_xyz(x, 0.66, -1.6),
            );
        }

        // Front-left & front-right: saturated dielectrics to compare PBR Neutral vs AgX / ACES.
        let dielectrics = [
            ("CrimsonOrb", 0xd92e28_u32, -2.6_f32, 1.1_f32),
            ("CobaltOrb", 0x266ae0_u32, 0.0_f32, 1.75_f32),
            ("EmeraldOrb", 0x24a85a_u32, 2.6_f32, 1.1_f32),
        ];
        for (name, hex, x, z) in dielectrics {
            let mat = StandardMaterial::from_hex(hex)
                .with_metallic(0.0)
                .with_roughness(0.22);
            scene.add(
                Mesh::new(SphereGeometry::new(0.56, 48), mat)
                    .with_name(name)
                    .with_xyz(x, 0.56, z),
            );
        }

        // Center hero: metallic-flake torus with toggleable SIGGRAPH 2025 stochastic glints.
        let active_glints = if self.glints {
            self.glint_strength
        } else {
            0.0
        };
        let glint_torus_mat = StandardMaterial::from_hex(0x204a9c)
            .with_metallic(0.88)
            .with_roughness(0.28)
            .with_glints(active_glints, DEFAULT_GLINT_DENSITY);
        scene.add(
            Mesh::new(TorusGeometry::new(0.95, 0.30, 32, 72), glint_torus_mat)
                .with_name("GlintTorus")
                .with_xyz(0.0, 1.35, 0.15),
        );

        self.scene = scene;
    }
}

impl FeatureScene for PbrPapers {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(match self.tone_map_index {
            0 => FeatureToneMapping::PbrNeutral,
            1 => FeatureToneMapping::AgX,
            _ => FeatureToneMapping::Aces,
        })
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::toggle("multi-scatter", "Multi-scattering GGX", self.multi_scatter)
                .with_hint("Restores energy on the rough gold spheres in the back row"),
            Control::choice(
                "tone-map",
                "Tone mapping",
                TONE_MAP_OPTIONS,
                self.tone_map_index,
            )
            .with_hint("Compare Khronos PBR Neutral hue preservation against AgX and ACES"),
            Control::toggle("glints", "Stochastic glints", self.glints)
                .with_hint("O(1) microfacet sparkle on the metallic-flake center torus"),
            Control::slider(
                "glint-strength",
                "Glint strength",
                self.glint_strength,
                GLINT_STRENGTH_RANGE.0,
                GLINT_STRENGTH_RANGE.1,
            ),
            Control::toggle("hex-tiling", "Hex-tiling floor", self.hex_tiling)
                .with_hint("Mikkelsen hex-tiling breaks up the repeating stone floor pattern"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        let mut dirty = false;
        match (control, input) {
            ("multi-scatter", ControlInput::Toggle(on)) if on != self.multi_scatter => {
                self.multi_scatter = on;
                self.scene.set_multi_scattering_ggx(on);
            }
            ("tone-map", ControlInput::Choice(idx)) if idx < TONE_MAP_OPTIONS.len() => {
                self.tone_map_index = idx;
            }
            ("glints", ControlInput::Toggle(on)) if on != self.glints => {
                self.glints = on;
                dirty = true;
            }
            ("glint-strength", ControlInput::Slider(v)) if v.is_finite() => {
                self.glint_strength = v.clamp(GLINT_STRENGTH_RANGE.0, GLINT_STRENGTH_RANGE.1);
                dirty = true;
            }
            ("hex-tiling", ControlInput::Toggle(on)) if on != self.hex_tiling => {
                self.hex_tiling = on;
                dirty = true;
            }
            _ => {}
        }
        if dirty {
            self.rebuild();
        }
    }
}
