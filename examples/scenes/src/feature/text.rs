//! Feature scene `text`: TrueType outlines extruded into 3D lettering, and signed-distance-field
//! labels. Needs a font from the host ([`HostSetup::font`]); without one the stage stays empty.

use relic_core::glam::{Quat, Vec2, Vec3};
use relic_core::{
    Bevel, Font, Mesh, NodeId, Scene, SdfAtlasConfig, SdfFontAtlas, SdfTextGeometry,
    StandardMaterial, TextAlign, TextGeometry, TextGlyph, TextOptions,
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

const DEFAULT_TEXT: &str = "RELIC";
/// Most characters the text field takes.
const MAX_TEXT_LEN: usize = 24;
/// Gap between the floor and the lowest point of the lettering, descenders and bevel included.
const FLOAT_GAP: f32 = 0.38;
/// Widest the lettering may get before its em height is reduced to fit the stage.
const MAX_WIDTH: f32 = 7.6;
/// SDF caption lines as `(text, em height, baseline height)`: one atlas at three sizes.
const CAPTIONS: [(&str, f32, f32); 3] = [
    ("Signed-distance-field labels", 0.46, 3.1),
    ("one small atlas, sharp at every size", 0.27, 2.68),
    ("ABCDEFGHIJKLM nopqrstuvwxyz 0123456789", 0.15, 2.4),
];

/// What the extruded lettering is built from.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Recipe {
    /// Extrusion depth, snapped to [`DEPTH_STEP`].
    depth: f32,
    /// Extra advance per glyph in ems, snapped to [`SPACING_STEP`].
    spacing: f32,
    bevel: bool,
}

impl Recipe {
    /// Options for lettering with an em height of `size`; the bevel shrinks with it.
    fn options(self, size: f32) -> TextOptions {
        let options = TextOptions::default()
            .with_size(size)
            .with_depth(self.depth)
            .with_letter_spacing(self.spacing)
            .with_curve_segments(8)
            .with_align(TextAlign::Center);
        if self.bevel {
            let scale = size / TITLE_SIZE;
            options.with_bevel(Bevel::new(0.05 * scale, 0.045 * scale).with_segments(3))
        } else {
            options
        }
    }
}

/// `text` as the field keeps it: one line, at most [`MAX_TEXT_LEN`] characters.
fn one_line(text: &str) -> String {
    text.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .take(MAX_TEXT_LEN)
        .collect()
}

/// Horizontal and vertical extent of `glyphs` in lettering space, or `None` with no glyphs.
fn extent(glyphs: &[TextGlyph]) -> Option<(Vec2, Vec2)> {
    let mut bounds: Option<(Vec2, Vec2)> = None;
    for glyph in glyphs {
        let Some(aabb) = glyph.geometry.local_aabb() else {
            continue;
        };
        let (lo, hi) = (
            glyph.origin + aabb.min.truncate(),
            glyph.origin + aabb.max.truncate(),
        );
        bounds = Some(bounds.map_or((lo, hi), |(min, max)| (min.min(lo), max.max(hi))));
    }
    bounds
}

fn snap(value: f32, step: f32) -> f32 {
    (value / step).round() * step
}

/// Extruded lettering with one mesh per letter, plus SDF captions.
pub struct Typography {
    scene: Scene,
    font: Option<Font>,
    text: String,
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
            focus: Vec3::new(0.0, 1.7, 0.0),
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
            text: DEFAULT_TEXT.to_owned(),
            letters: Vec::new(),
            captions: Vec::new(),
            triangles: 0,
            recipe: Recipe {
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
        let build = |size: f32| TextGeometry::glyphs(&self.text, font, &self.recipe.options(size));
        let mut glyphs = build(TITLE_SIZE);
        let Some((mut min, mut max)) = extent(&glyphs) else {
            return;
        };
        // Long text gets a smaller em height so it stays on the stage.
        let width = max.x - min.x;
        if width > MAX_WIDTH {
            glyphs = build(TITLE_SIZE * MAX_WIDTH / width);
            if let Some(fitted) = extent(&glyphs) {
                (min, max) = fitted;
            }
        }
        // Float the lettering: its lowest point, descenders and bevel included, clears the
        // floor by `FLOAT_GAP`, and it is centered on the stage whatever the alignment left.
        let offset = Vec3::new(
            -(min.x + max.x) * 0.5,
            FLOAT_GAP - min.y,
            -self.recipe.depth * 0.5,
        );
        for glyph in glyphs {
            self.triangles += glyph.geometry.to_mesh_data().triangle_count();
            let rest = offset + glyph.origin.extend(0.0);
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
                Mesh::new(SdfTextGeometry::new(line, &atlas, &options), ink)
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
        if self.is_animating() && dt > 0.0 && dt.is_finite() {
            self.time += dt;
            self.pose_letters();
        }
    }

    fn is_animating(&self) -> bool {
        self.wave && !self.letters.is_empty()
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::text("text", "Text", self.text.as_str(), MAX_TEXT_LEN)
                .with_hint("Type your own"),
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

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        let before = self.recipe;
        let mut retyped = false;
        match (control, input) {
            ("text", ControlInput::Text(text)) => {
                let text = one_line(text);
                retyped = text != self.text;
                self.text = text;
            }
            ("depth", ControlInput::Slider(value)) if value.is_finite() => {
                self.depth = value.clamp(DEPTH_RANGE.0, DEPTH_RANGE.1);
                self.recipe.depth = snap(self.depth, DEPTH_STEP);
            }
            ("spacing", ControlInput::Slider(value)) if value.is_finite() => {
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
        if retyped || self.recipe != before {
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
        scene.apply("text", ControlInput::Text("Type 3D"));
        scene.apply("wave", ControlInput::Toggle(true));
        assert_eq!(scene.text, "Type 3D");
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
        assert_eq!(scene.letters.len(), DEFAULT_TEXT.len());
        assert_eq!(scene.captions.len(), CAPTIONS.len());
        let beveled = scene.triangles;
        assert!(beveled > 0);

        scene.apply("bevel", ControlInput::Toggle(false));
        assert!(
            scene.triangles < beveled,
            "square edges need fewer triangles"
        );

        // The space gets no mesh.
        scene.apply("text", ControlInput::Text("Type 3D"));
        assert_eq!(scene.letters.len(), 6);
        scene.apply("text", ControlInput::Text(""));
        assert!(scene.letters.is_empty() && scene.triangles == 0);
        scene.apply("text", ControlInput::Text(DEFAULT_TEXT));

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

    /// Lowest and highest world-space point of the lettering, and its width.
    fn lettering_bounds(scene: &Typography) -> (f32, f32, f32) {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for &(node, _) in &scene.letters {
            let world = scene.scene.world_matrix(node);
            let mesh = scene
                .scene
                .meshes()
                .iter()
                .find(|mesh| mesh.node == node)
                .expect("a mesh per letter")
                .geometry
                .to_mesh_data();
            for vertex in &mesh.vertices {
                let point = world.transform_point3(Vec3::from(vertex.pos));
                lo = lo.min(point);
                hi = hi.max(point);
            }
        }
        (lo.y, hi.y, hi.x - lo.x)
    }

    #[test]
    fn typed_text_floats_clear_of_the_floor_and_long_text_shrinks_to_fit() {
        let Some(font) = find_system_font() else {
            eprintln!("skipped: no system font found");
            return;
        };
        let mut scene = Typography::new();
        scene.configure(&HostSetup {
            font: Some(&font),
            ..HostSetup::default()
        });
        // Capitals, descenders, one letter, and a string far wider than the stage: the lowest
        // point always sits one gap above the floor at y = 0.
        for text in ["RELIC", "gypsy jq", "a", "WWWWWWWWWWWWWWWWWWWWWWWW"] {
            for bevel in [true, false] {
                scene.apply("bevel", ControlInput::Toggle(bevel));
                scene.apply("text", ControlInput::Text(text));
                let (bottom, top, width) = lettering_bounds(&scene);
                assert!(
                    (bottom - FLOAT_GAP).abs() < 1e-3,
                    "{text:?}: bottom {bottom}"
                );
                assert!(top < CAPTIONS[2].2, "{text:?} reaches the captions");
                assert!(width <= MAX_WIDTH + 1e-3, "{text:?} is {width} wide");
            }
        }
    }

    #[test]
    fn the_text_field_keeps_one_line_of_at_most_its_declared_length() {
        let mut scene = Typography::new();
        scene.apply("text", ControlInput::Text("two\nlines"));
        assert_eq!(scene.text, "two lines");
        scene.apply("text", ControlInput::Text(&"x".repeat(MAX_TEXT_LEN + 9)));
        assert_eq!(scene.text.chars().count(), MAX_TEXT_LEN);
        let declared = scene.controls().into_iter().find(|c| c.id == "text");
        assert_eq!(
            declared.map(|c| c.kind),
            Some(crate::feature::ControlKind::Text {
                value: "x".repeat(MAX_TEXT_LEN),
                max_len: MAX_TEXT_LEN
            })
        );
    }

    /// World-space size of the lettering.
    fn lettering_size(scene: &Typography) -> Vec3 {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for &(node, _) in &scene.letters {
            let world = scene.scene.world_matrix(node);
            let mesh = scene
                .scene
                .meshes()
                .iter()
                .find(|mesh| mesh.node == node)
                .expect("a mesh per letter")
                .geometry
                .to_mesh_data();
            for vertex in &mesh.vertices {
                let point = world.transform_point3(Vec3::from(vertex.pos));
                lo = lo.min(point);
                hi = hi.max(point);
            }
        }
        hi - lo
    }

    #[test]
    fn the_depth_and_spacing_sliders_reshape_the_lettering() {
        let Some(font) = find_system_font() else {
            eprintln!("skipped: no system font found");
            return;
        };
        let mut scene = Typography::new();
        scene.configure(&HostSetup {
            font: Some(&font),
            ..HostSetup::default()
        });
        scene.apply("depth", ControlInput::Slider(DEPTH_RANGE.0));
        scene.apply("spacing", ControlInput::Slider(SPACING_RANGE.0));
        let thin = lettering_size(&scene);

        scene.apply("depth", ControlInput::Slider(DEPTH_RANGE.1));
        let deep = lettering_size(&scene);
        assert!(deep.z > thin.z * 1.5, "depth {} -> {}", thin.z, deep.z);

        scene.apply("spacing", ControlInput::Slider(SPACING_RANGE.1));
        let wide = lettering_size(&scene);
        assert!(wide.x > deep.x * 1.02, "width {} -> {}", deep.x, wide.x);
    }
}
