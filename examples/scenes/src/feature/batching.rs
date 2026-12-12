//! Feature scene `batching`: thousands of props of several shapes drawn by one [`BatchedMesh`]
//! node, picked per instance and switched between shapes in place.

use relic_core::color::{hex_rgb, srgb_to_linear};
use relic_core::glam::{Mat4, Vec2, Vec3};
use relic_core::math::hash;
use relic_core::{
    BatchedMesh, BoxGeometry, CapsuleGeometry, ConeGeometry, CylinderGeometry, Fog, Geometry, Mesh,
    NodeId, PlaneGeometry, Ray, Scene, StandardMaterial,
};

use super::stage::studio;
use super::{Control, ControlInput, FeatureInfo, FeatureScene, Readout};
use crate::perf::{CameraPreset, format_compact_u64};

const BACKGROUND_HEX: u32 = 0x0d0f16;
const COUNTS: [usize; 4] = [2_000, 10_000, 30_000, 60_000];
const COUNT_LABELS: [&str; 4] = ["2k", "10k", "30k", "60k"];
const DEFAULT_COUNT: usize = 1;
const ARRANGEMENT_LABELS: [&str; 3] = ["Spirals", "Rings", "Mixed"];
/// Ground area given to each prop, as the scale of the sunflower spiral they stand on.
const SPREAD: f32 = 0.6;
/// Angle between one prop of the spiral and the next: the golden angle.
const GOLDEN_ANGLE: f32 = 2.399_963_1;
/// Width of one band of the `Rings` arrangement, in world units.
const RING_WIDTH: f32 = 5.0;
/// Smallest prop scale and the range added on top of it.
const MIN_SCALE: f32 = 0.75;
const SCALE_RANGE: f32 = 0.5;
/// How much the prop under the pointer grows.
const HOVER_SCALE: f32 = 1.45;
/// Tint of the hovered prop (brighter than white, so it glows under bloom).
const HOVER_TINT: [f32; 3] = [3.4, 2.6, 0.8];

/// One shape of the batch: its label, height (to stand it on the floor) and color.
struct Shape {
    label: &'static str,
    height: f32,
    hex: u32,
}

const SHAPES: [Shape; 5] = [
    Shape {
        label: "Crate",
        height: 0.62,
        hex: 0xe2a14b,
    },
    Shape {
        label: "Capsule",
        height: 1.02,
        hex: 0x4fb7c9,
    },
    Shape {
        label: "Barrel",
        height: 0.8,
        hex: 0xd9584f,
    },
    Shape {
        label: "Cone",
        height: 1.0,
        hex: 0x8ecf6b,
    },
    Shape {
        label: "Post",
        height: 0.5,
        hex: 0xa78be0,
    },
];

/// The geometries of the batch, in the order of [`SHAPES`].
fn shape_geometries() -> [Geometry; 5] {
    [
        BoxGeometry::new(0.62, 0.62, 0.62),
        CapsuleGeometry::new(0.26, 0.5, 4, 12),
        CylinderGeometry::uniform(0.3, 0.8, 16),
        ConeGeometry::new(0.36, 1.0, 16),
        CylinderGeometry::uniform(0.34, 0.5, 6),
    ]
}

/// How shapes are dealt out to the props.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arrangement {
    /// Each shape along its own arm of the spiral.
    Spirals,
    /// Each shape in concentric bands.
    Rings,
    /// Shapes scattered at random.
    Mixed,
}

impl Arrangement {
    const ALL: [Self; 3] = [Self::Spirals, Self::Rings, Self::Mixed];

    /// The shape of prop `index`, standing at `cell`.
    fn shape(self, index: usize, cell: Vec2) -> usize {
        match self {
            Self::Spirals => index % SHAPES.len(),
            Self::Rings => (cell.length() / RING_WIDTH) as usize % SHAPES.len(),
            Self::Mixed => {
                ((hash(index as i32, 3) * SHAPES.len() as f32) as usize).min(SHAPES.len() - 1)
            }
        }
    }
}

/// A disc of mixed props held by a single [`BatchedMesh`] node. Hovering highlights the prop
/// under the pointer and clicking turns it into the next shape; it keeps its instance id.
#[derive(Clone, Debug)]
pub struct Batching {
    scene: Scene,
    node: NodeId,
    /// Ground position of every prop.
    cells: Vec<Vec2>,
    /// How many times each prop was clicked on to the next shape.
    turns: Vec<u8>,
    count: usize,
    arrangement: Arrangement,
    culling: bool,
    hovered: Option<u32>,
}

impl Default for Batching {
    fn default() -> Self {
        Self::new()
    }
}

impl Batching {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "batching",
        title: "Batching",
        summary: "Up to 60,000 props of five shapes in one BatchedMesh: a single scene node and \
                  material, with each shape's instances kept on the GPU and culled a chunk at a \
                  time. Hover finds one prop through the per-shape BVHs; a click turns it into \
                  the next shape while it keeps its instance id.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 0.0, 4.0),
            yaw: 0.5,
            pitch: 0.5,
            distance: 96.0,
            fov_y: 0.6,
        },
    };

    /// Builds the disc at its default size.
    pub fn new() -> Self {
        let mut scene = studio(BACKGROUND_HEX);
        scene.fog = Some(Fog::new(BACKGROUND_HEX, 80.0, 300.0));
        scene.add(
            Mesh::new(
                PlaneGeometry::new(900.0, 900.0),
                StandardMaterial::from_hex(0x1c1f29).with_roughness(0.8),
            )
            .with_name("Ground")
            .with_cast_shadow(false)
            .with_pickable(false),
        );
        let props = BatchedMesh::from_geometries(
            shape_geometries(),
            StandardMaterial::from_hex(0xffffff).with_roughness(0.55),
        )
        .with_name("Props");
        let node = scene.add_batched_mesh(props);
        let mut batching = Self {
            scene,
            node,
            cells: Vec::new(),
            turns: Vec::new(),
            count: DEFAULT_COUNT,
            arrangement: Arrangement::Spirals,
            culling: true,
            hovered: None,
        };
        batching.rebuild();
        batching
    }

    /// Lays the disc out again for the selected instance count.
    fn rebuild(&mut self) {
        let count = COUNTS[self.count];
        self.cells = (0..count)
            .map(|i| {
                let angle = i as f32 * GOLDEN_ANGLE;
                Vec2::new(angle.cos(), angle.sin()) * (SPREAD * (i as f32 + 0.5).sqrt())
            })
            .collect();
        self.turns = vec![0; count];
        self.hovered = None;
        if let Some(batch) = self.scene.batched_mesh_mut(self.node) {
            batch.set_instance_count(count);
        }
        for index in 0..count {
            self.restate(index);
        }
    }

    /// The shape prop `index` draws now: the arrangement's, moved on by its clicks.
    fn shape(&self, index: usize) -> usize {
        let dealt = self.arrangement.shape(index, self.cells[index]);
        (dealt + usize::from(self.turns[index])) % SHAPES.len()
    }

    /// Local matrix of prop `index`: turned, scaled, and standing on the floor.
    fn matrix(&self, index: usize, shape: usize) -> Mat4 {
        let cell = self.cells[index];
        let mut scale = MIN_SCALE + SCALE_RANGE * hash(index as i32, 1);
        if self.hovered == Some(index as u32) {
            scale *= HOVER_SCALE;
        }
        let yaw = hash(index as i32, 2) * std::f32::consts::TAU;
        Mat4::from_translation(Vec3::new(
            cell.x,
            SHAPES[shape].height * scale * 0.5,
            cell.y,
        )) * Mat4::from_rotation_y(yaw)
            * Mat4::from_scale(Vec3::splat(scale))
    }

    /// **Linear** RGB tint of prop `index`: its shape's color, a little lighter or darker.
    fn tint(&self, index: usize, shape: usize) -> [f32; 3] {
        if self.hovered == Some(index as u32) {
            return HOVER_TINT;
        }
        let shade = 0.7 + 0.5 * hash(index as i32, 4);
        srgb_to_linear(hex_rgb(SHAPES[shape].hex)).map(|c| c * shade)
    }

    /// Writes prop `index` again: its shape, matrix and tint. A prop that keeps its shape
    /// uploads one chunk of instances; one that changes shape uploads both shapes again.
    fn restate(&mut self, index: usize) {
        let shape = self.shape(index);
        let (matrix, tint) = (self.matrix(index, shape), self.tint(index, shape));
        if let Some(batch) = self.scene.batched_mesh_mut(self.node) {
            batch.set_instance_at(index, shape as u32, matrix);
            batch.set_color_at(index, tint);
        }
    }

    /// The prop `ray` reaches first, if it reaches the batch before anything else.
    fn prop_under(&self, ray: &Ray) -> Option<u32> {
        let hit = self.scene.pick(ray)?;
        (hit.tag == self.node).then_some(hit.instance_id).flatten()
    }

    fn set_hovered(&mut self, hovered: Option<u32>) {
        if hovered == self.hovered {
            return;
        }
        let previous = std::mem::replace(&mut self.hovered, hovered);
        for index in [previous, hovered].into_iter().flatten() {
            self.restate(index as usize);
        }
    }

    fn turned_count(&self) -> usize {
        self.turns.iter().filter(|turns| **turns != 0).count()
    }
}

impl FeatureScene for Batching {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, _dt: f32) {}

    fn controls(&self) -> Vec<Control> {
        let arrangement = Arrangement::ALL
            .iter()
            .position(|a| *a == self.arrangement)
            .unwrap_or(0);
        vec![
            Control::choice("count", "Instances", &COUNT_LABELS, self.count)
                .with_hint("Every size is one scene node"),
            Control::choice(
                "arrangement",
                "Arrangement",
                &ARRANGEMENT_LABELS,
                arrangement,
            )
            .with_hint("Deals the shapes out again; instances keep their ids"),
            Control::toggle("culling", "Chunk culling", self.culling)
                .with_hint("Skip chunks of instances outside the view"),
            Control::action("reset", "Reset shapes"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("count", ControlInput::Choice(i)) if i < COUNTS.len() && i != self.count => {
                self.count = i;
                self.rebuild();
            }
            ("arrangement", ControlInput::Choice(i)) => {
                if let Some(arrangement) = Arrangement::ALL.get(i).copied()
                    && arrangement != self.arrangement
                {
                    self.arrangement = arrangement;
                    for index in 0..self.cells.len() {
                        self.restate(index);
                    }
                }
            }
            ("culling", ControlInput::Toggle(on)) => {
                self.culling = on;
                if let Some(batch) = self.scene.batched_mesh_mut(self.node) {
                    batch.frustum_culled = on;
                }
            }
            ("reset", ControlInput::Action) => {
                for index in 0..self.turns.len() {
                    if std::mem::take(&mut self.turns[index]) != 0 {
                        self.restate(index);
                    }
                }
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        let hovered = self.hovered.map_or_else(
            || String::from("none"),
            |i| format!("#{i} {}", SHAPES[self.shape(i as usize)].label),
        );
        vec![
            Readout::new("Instances", format_compact_u64(self.cells.len() as u64)),
            Readout::new("Shapes", SHAPES.len().to_string()),
            Readout::new("Scene nodes", self.scene.graph().len().to_string()),
            Readout::new("Hovered", hovered),
            Readout::new("Changed", self.turned_count().to_string()),
        ]
    }

    fn hover(&mut self, ray: Option<&Ray>) -> bool {
        let hovered = ray.and_then(|ray| self.prop_under(ray));
        let changed = hovered != self.hovered;
        self.set_hovered(hovered);
        changed
    }

    fn click(&mut self, ray: &Ray) -> bool {
        let Some(index) = self.prop_under(ray) else {
            return false;
        };
        let index = index as usize;
        self.turns[index] = (self.turns[index] + 1) % SHAPES.len() as u8;
        self.restate(index);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn batch(batching: &Batching) -> &BatchedMesh {
        batching.scene.batched_mesh(batching.node).expect("props")
    }

    /// A ray straight down onto prop `index`.
    fn ray_onto(batching: &Batching, index: usize) -> Ray {
        let cell = batching.cells[index];
        Ray::new(Vec3::new(cell.x, 50.0, cell.y), Vec3::NEG_Y)
    }

    fn shape_counts(batching: &Batching) -> Vec<usize> {
        (0..SHAPES.len() as u32)
            .map(|shape| batch(batching).instance_ids(shape).len())
            .collect()
    }

    #[test]
    fn every_size_is_one_node_holding_every_shape() {
        let mut batching = Batching::new();
        assert_eq!(batch(&batching).geometry_count(), SHAPES.len());
        for (choice, count) in COUNTS.iter().enumerate() {
            batching.apply("count", ControlInput::Choice(choice));
            assert_eq!(batch(&batching).instance_count(), *count);
            assert_eq!(batching.scene.graph().len(), 2, "the ground and the props");
            assert_eq!(shape_counts(&batching).iter().sum::<usize>(), *count);
            assert!(shape_counts(&batching).iter().all(|n| *n > 0));
        }
        // An option past the last one is ignored.
        batching.apply("count", ControlInput::Choice(9));
        assert_eq!(batch(&batching).instance_count(), 60_000);
    }

    #[test]
    fn an_arrangement_deals_shapes_out_again_and_moves_no_prop() {
        let mut batching = Batching::new();
        let count = batch(&batching).instance_count();
        let placed: Vec<Mat4> = (0..count)
            .filter_map(|i| batch(&batching).matrix_at(i))
            .collect();
        let spirals: Vec<Option<u32>> = (0..count)
            .map(|i| batch(&batching).geometry_id_at(i))
            .collect();

        for choice in [1, 2] {
            batching.apply("arrangement", ControlInput::Choice(choice));
            let dealt: Vec<Option<u32>> = (0..count)
                .map(|i| batch(&batching).geometry_id_at(i))
                .collect();
            assert_ne!(dealt, spirals);
            assert!(shape_counts(&batching).iter().all(|n| *n > 0));
            // Each prop is where it was: same instance id, same place on the ground.
            for (i, before) in placed.iter().enumerate() {
                let now = batch(&batching).matrix_at(i).expect("matrix");
                assert_eq!(
                    (now.w_axis.x, now.w_axis.z),
                    (before.w_axis.x, before.w_axis.z)
                );
            }
        }
        // An option past the last one is ignored, and the first one restores the start.
        batching.apply("arrangement", ControlInput::Choice(9));
        batching.apply("arrangement", ControlInput::Choice(0));
        let back: Vec<Option<u32>> = (0..count)
            .map(|i| batch(&batching).geometry_id_at(i))
            .collect();
        assert_eq!(back, spirals);
    }

    #[test]
    fn a_click_turns_a_prop_into_the_next_shape_under_the_same_id() {
        let mut batching = Batching::new();
        let ray = ray_onto(&batching, 4321);
        let first = batch(&batching).geometry_id_at(4321).expect("shape");
        for turn in 1..=SHAPES.len() as u32 {
            assert!(batching.click(&ray));
            assert_eq!(
                batch(&batching).geometry_id_at(4321),
                Some((first + turn) % SHAPES.len() as u32)
            );
            // The prop is still found under the same ray, by the same id.
            assert_eq!(batching.prop_under(&ray), Some(4321));
        }
        assert_eq!(
            batching.turned_count(),
            0,
            "a full turn is back at the start"
        );

        assert!(batching.click(&ray));
        assert!(batching.click(&ray_onto(&batching, 9)));
        assert_eq!(batching.turned_count(), 2);
        batching.apply("reset", ControlInput::Action);
        assert_eq!(batching.turned_count(), 0);
        assert_eq!(batch(&batching).geometry_id_at(4321), Some(first));
        assert!(!batching.click(&Ray::new(Vec3::new(400.0, 50.0, 0.0), Vec3::NEG_Y)));
    }

    #[test]
    fn hover_marks_one_prop_and_puts_the_last_one_back() {
        let mut batching = Batching::new();
        assert!(!batching.is_animating());
        let resting = batch(&batching).matrix_at(1234).expect("matrix");
        let tint = batch(&batching).color_at(1234);

        assert!(batching.hover(Some(&ray_onto(&batching, 1234))));
        assert!(
            !batching.hover(Some(&ray_onto(&batching, 1234))),
            "no change"
        );
        assert_eq!(batch(&batching).color_at(1234), Some(HOVER_TINT));
        let grown = batch(&batching).matrix_at(1234).expect("matrix");
        assert!(grown.w_axis.y > resting.w_axis.y * (HOVER_SCALE * 0.99));

        assert!(batching.hover(Some(&ray_onto(&batching, 77))));
        assert_eq!(batch(&batching).matrix_at(1234), Some(resting));
        assert_eq!(batch(&batching).color_at(1234), tint);

        // A ray onto bare ground, or no pointer at all, leaves nothing hovered.
        assert!(batching.hover(Some(&Ray::new(Vec3::new(400.0, 50.0, 0.0), Vec3::NEG_Y))));
        assert!(!batching.hover(None));
        batching.apply("culling", ControlInput::Toggle(false));
        assert!(!batch(&batching).frustum_culled);
    }
}
