//! Feature scene `text`: TrueType outlines extruded into 3D lettering, and signed-distance-field
//! labels. Needs a font from the host ([`HostSetup::font`]); without one the stage stays empty.

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    Bevel, Font, Mesh, NodeId, Scene, SdfAtlasConfig, SdfFontAtlas, SdfTextGeometry,
    StandardMaterial, TextAlign, TextGeometry, TextOptions,
};

use super::{Control, ControlInput, FeatureInfo, FeatureScene, HostSetup, Readout, stage};
use crate::perf::{CameraPreset, format_compact_u64};

const BACKGROUND_HEX: u32 = 0x0b0d12;
/// Em height of the extruded title.
const TITLE_SIZE: f32 = 1.6;
const DEPTH_RANGE: (f32, f32) = (0.0, 0.8);
const SPACING_RANGE: (f32, f32) = (-0.05, 0.3);
/// Slider values are snapped to these steps before lettering is rebuilt.
const DEPTH_STEP: f32 = 0.02;
const SPACING_STEP: f32 = 0.01;
/// Per-letter wave: radians per second, phase lag per letter, and bob height.
const WAVE_RATE: f32 = 2.4;
const WAVE_LAG: f32 = 0.7;
const WAVE_HEIGHT: f32 = 0.16;

const WORDS: [&str; 3] = ["RELIC", "Hello", "Type 3D"];
/// SDF caption lines as `(text, em height, baseline height)`: one atlas at three sizes.
const CAPTIONS: [(&str, f32, f32); 3] = [
    ("Signed-distance-field labels", 0.46, 2.72),
    ("one small atlas, sharp at every size", 0.27, 2.3),
    ("ABCDEFGHIJKLM nopqrstuvwxyz 0123456789", 0.15, 2.02),
];

/// What the extruded lettering is built from.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Recipe {
    word: usize,
    /// Extrusion depth, snapped to [`DEPTH_STEP`].
    depth: f32,
    /// Extra advance per glyph in ems, snapped to [`SPACING_STEP`].
    spacing: f32,
    bevel: bool,
}

impl Recipe {
    fn options(self) -> TextOptions {
        let options = TextOptions::default()
            .with_size(TITLE_SIZE)
            .with_depth(self.depth)
            .with_letter_spacing(self.spacing)
            .with_curve_segments(8)
            .with_align(TextAlign::Center);
        if self.bevel {
            options.with_bevel(Bevel::new(0.05, 0.045).with_segments(3))
        } else {
            options
        }
    }
}

fn snap(value: f32, step: f32) -> f32 {
    (value / step).round() * step
}

/// Extruded lettering with one mesh per letter, plus SDF captions.
pub struct Typography {
    scene: Scene,
    font: Option<Font>,
    /// Letter nodes with their resting positions.
    letters: Vec<(NodeId, Vec3)>,
    captions: Vec<NodeId>,
    triangles: usize,
    recipe: Recipe,
    /// Exact slider positions behind the snapped [`Recipe`] values.
    depth: f32,
    spacing: f32,
    show_captions: bool,
    wave: bool,
    time: f32,
}

impl Default for Typography {
    fn default() -> Self {
        Self::new()
    }
}

impl Typography {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "text",
        title: "Text",
        summary: "TrueType outlines parsed from a .ttf and extruded into beveled 3D lettering, \
                  one mesh per letter, plus labels drawn from a signed-distance-field atlas. \
                  The repository ships no font: pass --font FONT.ttf, or a system font is used.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 1.45, 0.0),
            yaw: 0.0,
            pitch: 0.1,
            distance: 11.0,
            fov_y: 0.56,
        },
    };

    /// Builds the empty stage. Lettering appears once [`FeatureScene::configure`] supplies a font.
    pub fn new() -> Self {
        let mut scene = stage::studio(BACKGROUND_HEX);
        stage::add_floor(&mut scene, 11.0, 4.6, 0.0);
        let (depth, spacing) = (0.32, 0.0);
        Self {
            scene,
            font: None,
            letters: Vec::new(),
            captions: Vec::new(),
            triangles: 0,
            recipe: Recipe {
                word: 0,
                depth: snap(depth, DEPTH_STEP),
                spacing: snap(spacing, SPACING_STEP),
                bevel: true,
            },
            depth,
            spacing,
            show_captions: true,
            wave: false,
            time: 0.0,
        }
    }

    /// Whether a font was supplied, so there is lettering to show.
    pub const fn has_font(&self) -> bool {
        self.font.is_some()
    }

    /// Replaces the extruded letters with ones built from the current recipe.
    fn rebuild_letters(&mut self) {
        for (node, _) in self.letters.drain(..) {
            self.scene.remove_node(node);
        }
        self.triangles = 0;
        let Some(font) = &self.font else {
            return;
        };
        let gold = StandardMaterial::metal_hex(0xf4c75c, 0.32);
        let glyphs = TextGeometry::glyphs(WORDS[self.recipe.word], font, &self.recipe.options());
        for glyph in glyphs {
            self.triangles += glyph.geometry.to_mesh_data().triangle_count();
            // Baseline just above the floor; the extrusion is centered on the stage.
            let rest = Vec3::new(
                glyph.origin.x,
                0.02 + glyph.origin.y,
                -self.recipe.depth * 0.5,
            );
            let node = self
                .scene
                .add(Mesh::new(glyph.geometry, gold).with_position(rest));
            self.letters.push((node, rest));
        }
        self.pose_letters();
    }

    /// Builds the SDF captions once: every line shares one atlas texture.
    fn build_captions(&mut self) {
        let Some(font) = &self.font else {
            return;
        };
        let atlas = SdfFontAtlas::ascii(font, &SdfAtlasConfig::default());
        let texture = self.scene.add_texture(atlas.texture().clone());
        let ink = SdfFontAtlas::material(texture, 0xe9edf5).with_roughness(0.9);
        for (line, size, height) in CAPTIONS {
            let options = TextOptions::default()
                .with_size(size)
                .with_align(TextAlign::Center);
            let node = self.scene.add(
                Mesh::new(SdfTextGeometry::new(line, font, &atlas, &options), ink)
                    .with_xyz(0.0, height, -0.4),
            );
            self.scene.set_visible(node, self.show_captions);
            self.captions.push(node);
        }
    }

    /// Places every letter for the current wave phase (at rest when the wave is off).
    fn pose_letters(&mut self) {
        for (index, &(node, rest)) in self.letters.iter().enumerate() {
            let phase = self.time * WAVE_RATE - index as f32 * WAVE_LAG;
            let lift = if self.wave { phase.sin() } else { 0.0 };
            if let Some(transform) = self.scene.transform_mut(node) {
                transform.position = rest + Vec3::Y * (lift.max(0.0) * WAVE_HEIGHT);
                transform.rotation = Quat::from_rotation_x(lift * -0.12);
            }
        }
    }
}

impl FeatureScene for Typography {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn configure(&mut self, host: &HostSetup<'_>) {
        let Some(font) = host.font else {
            return;
        };
        for node in self.captions.drain(..) {
            self.scene.remove_node(node);
        }
        self.font = Some(font.clone());
        self.rebuild_letters();
        self.build_captions();
    }

    fn step(&mut self, dt: f32) {
        if self.is_animating() && dt > 0.0 {
            self.time += dt;
            self.pose_letters();
        }
    }

    fn is_animating(&self) -> bool {
        self.wave && !self.letters.is_empty()
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::choice("word", "Text", &WORDS, self.recipe.word),
            Control::slider(
                "depth",
                "Extrusion depth",
                self.depth,
                DEPTH_RANGE.0,
                DEPTH_RANGE.1,
            ),
            Control::slider(
                "spacing",
                "Letter spacing",
                self.spacing,
                SPACING_RANGE.0,
                SPACING_RANGE.1,
            ),
            Control::toggle("bevel", "Bevel", self.recipe.bevel)
                .with_hint("Rounded rim on every glyph outline"),
            Control::toggle("captions", "SDF captions", self.show_captions)
                .with_hint("Three sizes drawn from one distance-field atlas"),
            Control::toggle("wave", "Per-letter wave", self.wave)
                .with_hint("Each letter is its own mesh and moves alone"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput) {
        let before = self.recipe;
        match (control, input) {
            ("word", ControlInput::Choice(index)) if index < WORDS.len() => {
                self.recipe.word = index;
            }
            ("depth", ControlInput::Slider(value)) => {
                self.depth = value.clamp(DEPTH_RANGE.0, DEPTH_RANGE.1);
                self.recipe.depth = snap(self.depth, DEPTH_STEP);
            }
            ("spacing", ControlInput::Slider(value)) => {
                self.spacing = value.clamp(SPACING_RANGE.0, SPACING_RANGE.1);
                self.recipe.spacing = snap(self.spacing, SPACING_STEP);
            }
            ("bevel", ControlInput::Toggle(on)) => self.recipe.bevel = on,
            ("captions", ControlInput::Toggle(on)) => {
                self.show_captions = on;
                for &node in &self.captions {
                    self.scene.set_visible(node, on);
                }
            }
            ("wave", ControlInput::Toggle(on)) => {
                self.wave = on;
                self.time = 0.0;
                self.pose_letters();
            }
            _ => {}
        }
        if self.recipe != before {
            self.rebuild_letters();
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new("Font", if self.has_font() { "Loaded" } else { "None" }),
            Readout::new("Letters", self.letters.len().to_string()),
            Readout::new("Triangles", format_compact_u64(self.triangles as u64)),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feature::find_system_font;

    #[test]
    fn without_a_font_the_stage_is_empty_and_controls_still_hold_their_values() {
        let mut scene = Typography::new();
        scene.configure(&HostSetup::default());
        assert!(!scene.has_font());
        assert!(scene.letters.is_empty() && scene.captions.is_empty());
        scene.apply("word", ControlInput::Choice(2));
        scene.apply("wave", ControlInput::Toggle(true));
        assert_eq!(scene.recipe.word, 2);
        assert!(!scene.is_animating(), "nothing moves, so the host can rest");
    }

    #[test]
    fn a_font_yields_one_mesh_per_visible_letter_and_controls_rebuild_them() {
        let Some(font) = find_system_font() else {
            eprintln!("skipped: no system font found");
            return;
        };
        let mut scene = Typography::new();
        scene.configure(&HostSetup {
            font: Some(&font),
            ..HostSetup::default()
        });
        assert_eq!(scene.letters.len(), WORDS[0].len());
        assert_eq!(scene.captions.len(), CAPTIONS.len());
        let beveled = scene.triangles;
        assert!(beveled > 0);

        scene.apply("bevel", ControlInput::Toggle(false));
        assert!(
            scene.triangles < beveled,
            "square edges need fewer triangles"
        );

        // "Type 3D" has a space, which gets no mesh.
        scene.apply("word", ControlInput::Choice(2));
        assert_eq!(scene.letters.len(), WORDS[2].len() - 1);

        scene.apply("captions", ControlInput::Toggle(false));
        let graph = scene.scene.graph();
        assert!(
            scene
                .captions
                .iter()
                .all(|&node| !graph.world_visible(node))
        );
    }

    #[test]
    fn the_wave_moves_letters_one_after_another_and_stops_at_rest() {
        let Some(font) = find_system_font() else {
            eprintln!("skipped: no system font found");
            return;
        };
        let mut scene = Typography::new();
        scene.configure(&HostSetup {
            font: Some(&font),
            ..HostSetup::default()
        });
        let height = |scene: &Typography, index: usize| {
            let (node, _) = scene.letters[index];
            scene.scene.world_matrix(node).w_axis.y
        };
        let rest = height(&scene, 0);
        assert!(!scene.is_animating());

        scene.apply("wave", ControlInput::Toggle(true));
        scene.step(0.4);
        assert!(scene.is_animating());
        assert!(
            height(&scene, 0) > rest + 0.05,
            "the first letter lifts first"
        );
        assert!(
            (height(&scene, 4) - rest).abs() < 1e-4,
            "the last has not started"
        );

        scene.apply("wave", ControlInput::Toggle(false));
        assert!(!scene.is_animating());
        assert!((height(&scene, 0) - rest).abs() < 1e-5);
    }
}
