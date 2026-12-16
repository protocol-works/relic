//! Feature scene `geometry`: curves, 2D shapes, and the extruded, lathed, and swept solids built
//! from them.

mod shapes;

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    Bevel, ExtrudeGeometry, ExtrudeOptions, Geometry, LatheGeometry, LatheOptions, Mesh, NodeId,
    Scene, Shape2D, StandardMaterial, SweepOptions, TubeGeometry, TubeOptions,
};

use super::{Control, ControlInput, FeatureInfo, FeatureScene, Readout, stage};
use crate::perf::{CameraPreset, format_compact_u64};

const BACKGROUND_HEX: u32 = 0x0b0d12;
/// Turntable speed in radians per second.
const SPIN_RATE: f32 = 0.5;
const DEPTH_RANGE: (f32, f32) = (0.04, 0.6);
/// Extrusion depths are rebuilt in steps of this size while the slider moves.
const DEPTH_STEP: f32 = 0.02;

const BEVEL_NAMES: [&str; 3] = ["None", "Chamfer", "Round"];
const DETAIL_NAMES: [&str; 3] = ["Low", "Medium", "High"];

/// Edge treatment of the extruded outlines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BevelStyle {
    None,
    Chamfer,
    Round,
}

impl BevelStyle {
    const ALL: [Self; 3] = [Self::None, Self::Chamfer, Self::Round];

    /// A bevel `size` deep and wide in this style.
    fn bevel(self, size: f32) -> Option<Bevel> {
        match self {
            Self::None => None,
            Self::Chamfer => Some(Bevel::chamfer(size, size)),
            Self::Round => Some(Bevel::new(size, size).with_segments(5)),
        }
    }
}

/// Tessellation density of every solid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Detail {
    Low,
    Medium,
    High,
}

impl Detail {
    const ALL: [Self; 3] = [Self::Low, Self::Medium, Self::High];

    /// `[low, medium, high][self]`.
    const fn pick(self, levels: [u32; 3]) -> u32 {
        levels[self as usize]
    }
}

/// The parameters every solid is generated from.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Recipe {
    bevel: BevelStyle,
    detail: Detail,
    /// Extrusion depth, already snapped to [`DEPTH_STEP`].
    depth: f32,
}

/// The six solids, left to right.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Solid {
    Star,
    Gear,
    Goblet,
    Trefoil,
    Heart,
    Rail,
}

impl Solid {
    const ALL: [Self; 6] = [
        Self::Star,
        Self::Gear,
        Self::Goblet,
        Self::Trefoil,
        Self::Heart,
        Self::Rail,
    ];

    const fn name(self) -> &'static str {
        match self {
            Self::Star => "Beveled Star",
            Self::Gear => "Gear Plate",
            Self::Goblet => "Lathed Goblet",
            Self::Trefoil => "Trefoil Tube",
            Self::Heart => "Bezier Heart",
            Self::Rail => "Swept Rail",
        }
    }

    /// Resting position and yaw.
    const fn pose(self) -> (Vec3, f32) {
        match self {
            Self::Star => (Vec3::new(-4.45, 0.95, 0.0), 0.35),
            Self::Gear => (Vec3::new(-2.65, 0.9, 0.0), -0.25),
            Self::Goblet => (Vec3::new(-0.9, 0.0, 0.0), 0.0),
            Self::Trefoil => (Vec3::new(0.95, 1.0, 0.0), 0.2),
            Self::Heart => (Vec3::new(2.8, 0.9, 0.0), -0.3),
            Self::Rail => (Vec3::new(4.5, 0.0, 0.0), 0.0),
        }
    }

    fn material(self) -> StandardMaterial {
        match self {
            Self::Star => StandardMaterial::gold(),
            Self::Gear => StandardMaterial::chrome(),
            Self::Goblet => StandardMaterial::copper(),
            Self::Trefoil => StandardMaterial::ceramic(),
            Self::Heart => StandardMaterial::from_hex(0xc62f3f)
                .with_metallic(0.15)
                .with_roughness(0.28),
            Self::Rail => StandardMaterial::obsidian(),
        }
    }

    /// Whether [`Recipe::depth`] and [`Recipe::bevel`] shape this solid.
    const fn is_extruded_outline(self) -> bool {
        matches!(self, Self::Star | Self::Gear | Self::Heart)
    }

    fn geometry(self, recipe: Recipe) -> Geometry {
        let detail = recipe.detail;
        let outline = |curve_segments: u32, bevel_size: f32| {
            let mut options = ExtrudeOptions::default()
                .with_depth(recipe.depth)
                .with_curve_segments(curve_segments);
            options.bevel = recipe.bevel.bevel(bevel_size);
            options
        };
        match self {
            // Hard 72° tips with a bevel around the rim.
            Self::Star => ExtrudeGeometry::new(&Shape2D::star(0.8, 0.36, 5), &outline(8, 0.05)),
            // Six holes bridged into one outline.
            Self::Gear => ExtrudeGeometry::new(
                &shapes::gear_shape(14),
                &outline(detail.pick([4, 10, 18]), 0.025),
            ),
            // A profile spun around the Y axis, hollow bowl included.
            Self::Goblet => LatheGeometry::new(
                &shapes::goblet_profile(detail.pick([5, 12, 20])),
                &LatheOptions::new(detail.pick([14, 40, 72])),
            ),
            // A closed tube on twist-free frames.
            Self::Trefoil => TubeGeometry::new(
                &shapes::TrefoilKnot { scale: 0.27 },
                &TubeOptions {
                    tubular_segments: detail.pick([60, 140, 240]),
                    radius: 0.085,
                    radial_segments: detail.pick([6, 10, 16]),
                    closed: true,
                    ..TubeOptions::default()
                },
            ),
            Self::Heart => ExtrudeGeometry::new(
                &shapes::heart_shape(),
                &outline(detail.pick([5, 12, 22]), 0.1),
            ),
            // A rounded profile swept along a spline.
            Self::Rail => ExtrudeGeometry::along(
                &Shape2D::rounded_rect(0.34, 0.12, 0.05),
                &shapes::rail_spine(),
                &SweepOptions {
                    steps: detail.pick([24, 64, 120]),
                    curve_segments: detail.pick([2, 4, 6]),
                    ..SweepOptions::default()
                },
            ),
        }
    }
}

/// Procedural solids regenerated on the CPU whenever a control changes their recipe.
#[derive(Clone, Debug)]
pub struct ProceduralGeometry {
    scene: Scene,
    nodes: [NodeId; 6],
    triangles: [usize; 6],
    recipe: Recipe,
    /// The slider's exact position; [`Recipe::depth`] is this snapped to [`DEPTH_STEP`].
    depth: f32,
    wireframe: bool,
    spin: bool,
    angle: f32,
}

impl Default for ProceduralGeometry {
    fn default() -> Self {
        Self::new()
    }
}

fn snap_depth(depth: f32) -> f32 {
    (depth / DEPTH_STEP).round() * DEPTH_STEP
}

impl ProceduralGeometry {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "geometry",
        title: "Geometry",
        summary: "Solids generated from curves and 2D outlines: extruded and beveled shapes with \
                  holes, a lathed profile, a tube along a knot, and a profile swept along a \
                  spline. Each is plain mesh data built on the CPU.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 0.85, 0.0),
            yaw: 0.0,
            pitch: 0.2,
            distance: 15.0,
            fov_y: 0.56,
        },
    };

    /// Builds the six solids with rounded bevels at medium detail.
    pub fn new() -> Self {
        let mut scene = stage::studio(BACKGROUND_HEX);
        stage::add_floor(&mut scene, 12.6, 4.6, 0.0);

        let depth = 0.2;
        let recipe = Recipe {
            bevel: BevelStyle::Round,
            detail: Detail::Medium,
            depth: snap_depth(depth),
        };
        let mut triangles = [0; 6];
        let nodes = Solid::ALL.map(|solid| {
            let geometry = solid.geometry(recipe);
            triangles[solid as usize] = geometry.to_mesh_data().triangle_count();
            let (position, yaw) = solid.pose();
            scene.add(
                Mesh::new(geometry, solid.material())
                    .with_name(solid.name())
                    .with_position(position)
                    .with_rotation(Quat::from_rotation_y(yaw)),
            )
        });
        Self {
            scene,
            nodes,
            triangles,
            recipe,
            depth,
            wireframe: false,
            spin: true,
            angle: 0.0,
        }
    }

    /// Regenerates the solids `recipe` changes and makes it current.
    fn rebuild(&mut self, recipe: Recipe) {
        let previous = std::mem::replace(&mut self.recipe, recipe);
        if previous == recipe {
            return;
        }
        for solid in Solid::ALL {
            let outline_changed = solid.is_extruded_outline()
                && (previous.depth.to_bits() != recipe.depth.to_bits()
                    || previous.bevel != recipe.bevel);
            if !(outline_changed || previous.detail != recipe.detail) {
                continue;
            }
            let geometry = solid.geometry(recipe);
            self.triangles[solid as usize] = geometry.to_mesh_data().triangle_count();
            if let Some(mesh) = self.scene.mesh_mut(self.nodes[solid as usize]) {
                mesh.geometry = geometry;
            }
        }
    }

    fn sync_rotation(&mut self) {
        for solid in Solid::ALL {
            let (_, yaw) = solid.pose();
            if let Some(transform) = self.scene.transform_mut(self.nodes[solid as usize]) {
                transform.rotation = Quat::from_rotation_y(yaw + self.angle);
            }
        }
    }
}

impl FeatureScene for ProceduralGeometry {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if self.spin && dt > 0.0 && dt.is_finite() {
            self.angle = (self.angle + dt * SPIN_RATE).rem_euclid(std::f32::consts::TAU);
            self.sync_rotation();
        }
    }

    fn is_animating(&self) -> bool {
        self.spin
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::choice("bevel", "Bevel", &BEVEL_NAMES, self.recipe.bevel as usize),
            Control::slider(
                "depth",
                "Extrusion depth",
                self.depth,
                DEPTH_RANGE.0,
                DEPTH_RANGE.1,
            ),
            Control::choice(
                "detail",
                "Detail",
                &DETAIL_NAMES,
                self.recipe.detail as usize,
            ),
            Control::toggle("wireframe", "Wireframe", self.wireframe)
                .with_hint("Show the generated triangles"),
            Control::toggle("spin", "Spin", self.spin)
                .with_hint("Off lets the viewport rest at 0% GPU"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        let mut recipe = self.recipe;
        match (control, input) {
            ("bevel", ControlInput::Choice(index)) if index < BevelStyle::ALL.len() => {
                recipe.bevel = BevelStyle::ALL[index];
            }
            ("depth", ControlInput::Slider(value)) if value.is_finite() => {
                self.depth = value.clamp(DEPTH_RANGE.0, DEPTH_RANGE.1);
                recipe.depth = snap_depth(self.depth);
            }
            ("detail", ControlInput::Choice(index)) if index < Detail::ALL.len() => {
                recipe.detail = Detail::ALL[index];
            }
            ("wireframe", ControlInput::Toggle(on)) => {
                self.wireframe = on;
                for node in self.nodes {
                    if let Some(material) = self.scene.material_mut(node) {
                        material.wireframe = on;
                    }
                }
            }
            ("spin", ControlInput::Toggle(on)) => self.spin = on,
            _ => {}
        }
        self.rebuild(recipe);
    }

    fn readouts(&self) -> Vec<Readout> {
        let triangles: usize = self.triangles.iter().sum();
        vec![
            Readout::new("Solids", self.nodes.len().to_string()),
            Readout::new("Triangles", format_compact_u64(triangles as u64)),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangles(scene: &ProceduralGeometry) -> usize {
        scene.triangles.iter().sum()
    }

    #[test]
    fn detail_and_bevel_change_how_many_triangles_are_generated() {
        let mut scene = ProceduralGeometry::new();
        let medium = triangles(&scene);
        scene.apply("detail", ControlInput::Choice(2));
        let high = triangles(&scene);
        scene.apply("detail", ControlInput::Choice(0));
        let low = triangles(&scene);
        assert!(low < medium && medium < high, "{low} < {medium} < {high}");

        let rounded = triangles(&scene);
        scene.apply("bevel", ControlInput::Choice(0));
        assert!(
            triangles(&scene) < rounded,
            "a square edge needs fewer triangles"
        );
    }

    #[test]
    fn depth_reshapes_only_the_extruded_outlines_and_only_once_per_step() {
        let mut scene = ProceduralGeometry::new();
        let bounds = |scene: &ProceduralGeometry, solid: Solid| {
            let mesh = scene
                .scene
                .meshes()
                .iter()
                .find(|mesh| mesh.node == scene.nodes[solid as usize])
                .expect("solid mesh");
            let data = mesh.geometry.to_mesh_data();
            let (mut min, mut max) = (Vec3::MAX, Vec3::MIN);
            for vertex in &data.vertices {
                min = min.min(Vec3::from(vertex.pos));
                max = max.max(Vec3::from(vertex.pos));
            }
            max - min
        };
        let (star, goblet) = (bounds(&scene, Solid::Star), bounds(&scene, Solid::Goblet));

        scene.apply("depth", ControlInput::Slider(0.5));
        assert!(bounds(&scene, Solid::Star).z > star.z + 0.2);
        assert!(bounds(&scene, Solid::Goblet).abs_diff_eq(goblet, 1e-6));

        // A slider move inside the same step keeps the recipe, so nothing is regenerated.
        let recipe = scene.recipe;
        scene.apply("depth", ControlInput::Slider(0.5 + DEPTH_STEP * 0.2));
        assert_eq!(scene.recipe, recipe);
    }

    #[test]
    fn wireframe_survives_a_rebuild() {
        let mut scene = ProceduralGeometry::new();
        scene.apply("wireframe", ControlInput::Toggle(true));
        scene.apply("detail", ControlInput::Choice(0));
        assert!(
            scene
                .scene
                .meshes()
                .iter()
                .filter(|m| m.material.wireframe)
                .count()
                == 6
        );
    }

    #[test]
    fn the_scene_animates_only_while_spin_is_on() {
        let mut scene = ProceduralGeometry::new();
        let pose = |scene: &ProceduralGeometry| scene.scene.world_matrix(scene.nodes[0]);
        assert!(scene.is_animating(), "spin is on by default");
        let start = pose(&scene);
        scene.step(0.5);
        let turned = pose(&scene);
        assert_ne!(turned, start);

        scene.apply("spin", ControlInput::Toggle(false));
        assert!(!scene.is_animating(), "at rest the host can stop redrawing");
        scene.step(0.5);
        assert_eq!(pose(&scene), turned, "nothing moves with spin off");

        scene.apply("spin", ControlInput::Toggle(true));
        assert!(scene.is_animating());
    }
}
