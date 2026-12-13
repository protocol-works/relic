//! Feature scene `instancing`: tens of thousands of columns drawn by one [`InstancedMesh`] node,
//! picked per instance and edited in place.

use relic_core::color::{hex_rgb, srgb_to_linear};
use relic_core::glam::{Mat4, Vec2, Vec3};
use relic_core::{
    CylinderGeometry, Fog, InstancedMesh, Mesh, NodeId, PlaneGeometry, Ray, Scene, StandardMaterial,
};

use super::stage::studio;
use super::{Control, ControlInput, Detail, FeatureInfo, FeatureScene, Readout};
use crate::perf::{CameraPreset, format_compact_u64};

const BACKGROUND_HEX: u32 = 0x0a1018;
const COUNTS: [usize; 4] = [5_000, 20_000, 50_000, 100_000];
const COUNT_LABELS: [&str; 4] = ["5k", "20k", "50k", "100k"];
const DEFAULT_COUNT: usize = 2;

/// The entry of [`COUNTS`] a host of `detail` starts with. Every column is drawn into the
/// shadow map whatever the camera sees, a cost that lowering the resolution does not touch, so
/// a weaker device gets a smaller island.
const fn count_for(detail: Detail) -> usize {
    match detail {
        Detail::Low => 0,
        Detail::Balanced => 1,
        Detail::High => DEFAULT_COUNT,
    }
}
/// Distance between neighbouring columns of the hexagonal grid.
const SPACING: f32 = 0.62;
/// Radius of a column: a little under half the spacing, so neighbours leave a seam.
const COLUMN_RADIUS: f32 = 0.34;
/// Height of the lowest column and how much the terrain adds on top.
const BASE_HEIGHT: f32 = 0.3;
const RELIEF: f32 = 5.5;
/// Height of the travelling ripple, its wavelength in world units, and its speed.
const RIPPLE_HEIGHT: f32 = 0.55;
const RIPPLE_WAVELENGTH: f32 = 9.0;
const RIPPLE_SPEED: f32 = 2.4;
/// How far the column under the pointer rises above its neighbours.
const HOVER_LIFT: f32 = 1.2;
/// Height bands of the terrain and their colors, low to high.
const BANDS: [(f32, u32); 5] = [
    (0.0, 0x1d5a7a),
    (0.22, 0x2f9c8f),
    (0.5, 0x8fbf5a),
    (0.78, 0xe0b354),
    (1.0, 0xf6f1e4),
];
/// Tints of the hovered and the painted columns (brighter than white, so they glow under bloom).
const HOVER_TINT: [f32; 3] = [3.2, 2.2, 0.5];
const PAINT_TINT: [f32; 3] = [2.6, 0.25, 0.9];

/// An island of hexagonal columns held by a single [`InstancedMesh`] node. Hovering lifts the
/// column under the pointer and clicking paints it, each rewriting one instance in place.
#[derive(Clone, Debug)]
pub struct Instancing {
    scene: Scene,
    node: NodeId,
    /// Ground position of every column.
    cells: Vec<Vec2>,
    /// Terrain height of every column in `0.0..=1.0`, before the ripple.
    relief: Vec<f32>,
    painted: Vec<bool>,
    count: usize,
    /// Whether the user picked `count`, which then no longer follows the host's detail.
    count_chosen: bool,
    wave: bool,
    culling: bool,
    time: f32,
    hovered: Option<u32>,
}

impl Default for Instancing {
    fn default() -> Self {
        Self::new()
    }
}

/// The `count` cells of a hexagonal grid nearest the origin: a round island.
fn island_cells(count: usize) -> Vec<Vec2> {
    let row_step = SPACING * 0.866_025_4;
    // Rings needed for a disc of `count` cells, with a margin for its ragged edge.
    let radius =
        ((count as f32 * SPACING * row_step / std::f32::consts::PI).sqrt() + 2.0) / row_step;
    let rings = radius.ceil() as i32;
    let mut cells: Vec<Vec2> = (-rings..=rings)
        .flat_map(|row| {
            (-rings..=rings).map(move |col| {
                let shift = if row.rem_euclid(2) == 1 { 0.5 } else { 0.0 };
                Vec2::new((col as f32 + shift) * SPACING, row as f32 * row_step)
            })
        })
        .collect();
    cells.sort_by(|a, b| {
        a.length_squared()
            .total_cmp(&b.length_squared())
            .then(a.x.total_cmp(&b.x))
            .then(a.y.total_cmp(&b.y))
    });
    cells.truncate(count);
    cells
}

/// Terrain height in `0.0..=1.0` at `cell`: rolling hills that sink toward the shore `extent`
/// away from the middle.
fn relief_at(cell: Vec2, extent: f32) -> f32 {
    let (x, z) = (cell.x, cell.y);
    let hills = 0.5 + 0.5 * (x * 0.19 + 1.4 * (z * 0.11).sin()).sin();
    let ridges = 0.5 + 0.5 * (z * 0.23 - 1.1 * (x * 0.09).cos()).cos();
    let shore = 1.0 - (cell.length() / extent.max(1e-3)).clamp(0.0, 1.0).powi(3);
    (hills * (0.45 + 0.55 * ridges) * shore).clamp(0.0, 1.0)
}

/// **Linear** RGB color of the terrain at height `relief`.
fn band_color(relief: f32) -> [f32; 3] {
    let upper = BANDS
        .iter()
        .position(|band| relief <= band.0)
        .unwrap_or(BANDS.len() - 1)
        .max(1);
    let (lo, hi) = (BANDS[upper - 1], BANDS[upper]);
    let t = ((relief - lo.0) / (hi.0 - lo.0)).clamp(0.0, 1.0);
    let (a, b) = (srgb_to_linear(hex_rgb(lo.1)), srgb_to_linear(hex_rgb(hi.1)));
    [0, 1, 2].map(|c| a[c] + (b[c] - a[c]) * t)
}

impl Instancing {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "instancing",
        title: "Instancing",
        summary: "An island of up to 100,000 columns in one InstancedMesh: a single scene node \
                  whose instances stay on the GPU and are culled a chunk at a time. Hover lifts \
                  the column under the pointer and a click paints it, found through the \
                  per-instance BVH and uploaded as one small slice.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 1.5, 6.0),
            yaw: 0.55,
            pitch: 0.42,
            distance: 58.0,
            fov_y: 0.6,
        },
    };

    /// Builds the island at its default size, at rest.
    pub fn new() -> Self {
        let mut scene = studio(BACKGROUND_HEX);
        scene.fog = Some(Fog::new(BACKGROUND_HEX, 70.0, 260.0));
        scene.add(
            Mesh::new(
                PlaneGeometry::new(900.0, 900.0),
                StandardMaterial::from_hex(0x0d2233).with_roughness(0.35),
            )
            .with_name("Sea")
            .with_cast_shadow(false)
            .with_pickable(false),
        );
        let columns = InstancedMesh::new(
            CylinderGeometry::uniform(COLUMN_RADIUS, 1.0, 6),
            StandardMaterial::from_hex(0xffffff).with_roughness(0.62),
            0,
        )
        .with_name("Columns");
        let node = scene.add_instanced_mesh(columns);
        let mut island = Self {
            scene,
            node,
            cells: Vec::new(),
            relief: Vec::new(),
            painted: Vec::new(),
            count: DEFAULT_COUNT,
            count_chosen: false,
            wave: false,
            culling: true,
            time: 0.0,
            hovered: None,
        };
        island.rebuild();
        island
    }

    /// Lays the island out again for the selected instance count.
    fn rebuild(&mut self) {
        self.cells = island_cells(COUNTS[self.count]);
        let extent = self.cells.last().map_or(1.0, |c| c.length());
        self.relief = self.cells.iter().map(|c| relief_at(*c, extent)).collect();
        self.painted = vec![false; self.cells.len()];
        self.hovered = None;
        let count = self.cells.len();
        if let Some(mesh) = self.scene.instanced_mesh_mut(self.node) {
            mesh.set_instance_count(count);
        }
        self.place_all();
        for i in 0..count {
            self.tint(i);
        }
    }

    /// Height of column `index` now: terrain, ripple, and the lift of a hovered column.
    fn height(&self, index: usize) -> f32 {
        let mut height = BASE_HEIGHT + RELIEF * self.relief[index];
        if self.wave {
            let phase = self.cells[index].length() * std::f32::consts::TAU / RIPPLE_WAVELENGTH
                - self.time * RIPPLE_SPEED;
            height += RIPPLE_HEIGHT * (1.0 + phase.sin());
        }
        if self.hovered == Some(index as u32) {
            height += HOVER_LIFT;
        }
        height
    }

    /// Local matrix of column `index`: a unit-height column stretched up from the ground.
    fn matrix(&self, index: usize) -> Mat4 {
        let height = self.height(index);
        let cell = self.cells[index];
        Mat4::from_translation(Vec3::new(cell.x, height * 0.5, cell.y))
            * Mat4::from_scale(Vec3::new(1.0, height, 1.0))
    }

    /// Rewrites every column: the whole-mesh path, used when the wave moves them all.
    fn place_all(&mut self) {
        let matrices: Vec<Mat4> = (0..self.cells.len()).map(|i| self.matrix(i)).collect();
        if let Some(mesh) = self.scene.instanced_mesh_mut(self.node) {
            mesh.update_matrices(|i, m| *m = matrices[i]);
        }
    }

    /// Rewrites column `index` alone: one instance, so one chunk of the buffer.
    fn place(&mut self, index: usize) {
        let matrix = self.matrix(index);
        if let Some(mesh) = self.scene.instanced_mesh_mut(self.node) {
            mesh.set_matrix_at(index, matrix);
        }
    }

    fn tint(&mut self, index: usize) {
        let color = if self.hovered == Some(index as u32) {
            HOVER_TINT
        } else if self.painted[index] {
            PAINT_TINT
        } else {
            band_color(self.relief[index])
        };
        if let Some(mesh) = self.scene.instanced_mesh_mut(self.node) {
            mesh.set_color_at(index, color);
        }
    }

    /// The column `ray` reaches first, if it reaches the island before anything else.
    fn column_under(&self, ray: &Ray) -> Option<u32> {
        let hit = self.scene.pick(ray)?;
        (hit.tag == self.node).then_some(hit.instance_id).flatten()
    }

    fn set_hovered(&mut self, hovered: Option<u32>) {
        if hovered == self.hovered {
            return;
        }
        let previous = std::mem::replace(&mut self.hovered, hovered);
        for index in [previous, hovered].into_iter().flatten() {
            self.place(index as usize);
            self.tint(index as usize);
        }
    }

    fn painted_count(&self) -> usize {
        self.painted.iter().filter(|p| **p).count()
    }
}

impl FeatureScene for Instancing {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if self.wave && dt > 0.0 && dt.is_finite() {
            self.time += dt;
            self.place_all();
        }
    }

    fn is_animating(&self) -> bool {
        self.wave
    }

    fn set_detail(&mut self, detail: Detail) {
        let count = count_for(detail);
        if !self.count_chosen && count != self.count {
            self.count = count;
            self.rebuild();
        }
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::choice("count", "Instances", &COUNT_LABELS, self.count)
                .with_hint("Every size is one scene node"),
            Control::toggle("wave", "Ripple", self.wave)
                .with_hint("Moves every instance, every frame"),
            Control::toggle("culling", "Chunk culling", self.culling)
                .with_hint("Skip chunks of instances outside the view"),
            Control::action("clear", "Clear paint"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("count", ControlInput::Choice(i)) if i < COUNTS.len() => {
                self.count_chosen = true;
                if i != self.count {
                    self.count = i;
                    self.rebuild();
                }
            }
            ("wave", ControlInput::Toggle(on)) => {
                self.wave = on;
                self.place_all();
            }
            ("culling", ControlInput::Toggle(on)) => {
                self.culling = on;
                if let Some(mesh) = self.scene.instanced_mesh_mut(self.node) {
                    mesh.frustum_culled = on;
                }
            }
            ("clear", ControlInput::Action) => {
                for index in 0..self.painted.len() {
                    if std::mem::take(&mut self.painted[index]) {
                        self.tint(index);
                    }
                }
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new("Instances", format_compact_u64(self.cells.len() as u64)),
            Readout::new("Scene nodes", self.scene.graph().len().to_string()),
            Readout::new(
                "Hovered",
                self.hovered
                    .map_or_else(|| String::from("none"), |i| format!("#{i}")),
            ),
            Readout::new("Painted", self.painted_count().to_string()),
        ]
    }

    fn hover(&mut self, ray: Option<&Ray>) -> bool {
        let hovered = ray.and_then(|ray| self.column_under(ray));
        let changed = hovered != self.hovered;
        self.set_hovered(hovered);
        changed
    }

    fn click(&mut self, ray: &Ray) -> bool {
        let Some(index) = self.column_under(ray) else {
            return false;
        };
        let index = index as usize;
        self.painted[index] = !self.painted[index];
        self.tint(index);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mesh(island: &Instancing) -> &InstancedMesh {
        island
            .scene
            .instanced_mesh(island.node)
            .expect("the columns")
    }

    /// A ray straight down onto column `index`.
    fn ray_onto(island: &Instancing, index: usize) -> Ray {
        let cell = island.cells[index];
        Ray::new(Vec3::new(cell.x, 50.0, cell.y), Vec3::NEG_Y)
    }

    #[test]
    fn every_size_is_one_node_of_distinct_columns_on_a_round_island() {
        let mut island = Instancing::new();
        assert_eq!(mesh(&island).instance_count(), 50_000);
        assert_eq!(island.scene.graph().len(), 2, "the sea and the columns");
        for (choice, count) in COUNTS.iter().enumerate() {
            island.apply("count", ControlInput::Choice(choice));
            assert_eq!(mesh(&island).instance_count(), *count);
            assert_eq!(island.scene.graph().len(), 2);
        }
        // An option past the last one is ignored.
        island.apply("count", ControlInput::Choice(9));
        assert_eq!(mesh(&island).instance_count(), 100_000);

        island.apply("count", ControlInput::Choice(0));
        let extent = island.cells.last().expect("cells").length();
        let disc = std::f32::consts::PI * extent * extent;
        let cell_area = SPACING * SPACING * 0.866_025_4;
        assert!((disc / cell_area / 5_000.0 - 1.0).abs() < 0.05);
        let mut keys: Vec<(i32, i32)> = island
            .cells
            .iter()
            .map(|c| ((c.x * 100.0).round() as i32, (c.y * 100.0).round() as i32))
            .collect();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), 5_000);
    }

    #[test]
    fn the_island_shrinks_for_a_weaker_host_until_the_user_picks_a_size() {
        let mut island = Instancing::new();
        assert_eq!(mesh(&island).instance_count(), 50_000);

        // A phone cannot afford the default: every column goes into the shadow map each frame.
        island.set_detail(Detail::Low);
        assert_eq!(mesh(&island).instance_count(), 5_000);
        assert_eq!(island.scene.graph().len(), 2, "still one node of columns");
        island.set_detail(Detail::Balanced);
        assert_eq!(mesh(&island).instance_count(), 20_000);
        island.set_detail(Detail::High);
        assert_eq!(mesh(&island).instance_count(), 50_000);

        // A size picked by hand is the user's: the host's preset no longer changes it.
        island.apply("count", ControlInput::Choice(3));
        island.set_detail(Detail::Low);
        assert_eq!(mesh(&island).instance_count(), 100_000);
        // Picking the size already shown counts as a choice too.
        let mut island = Instancing::new();
        island.apply("count", ControlInput::Choice(DEFAULT_COUNT));
        island.set_detail(Detail::Low);
        assert_eq!(mesh(&island).instance_count(), 50_000);
    }

    #[test]
    fn hover_lifts_one_column_and_puts_the_last_one_back() {
        let mut island = Instancing::new();
        let resting = mesh(&island).matrices().to_vec();
        let index_id = mesh(&island).spatial_index().id();

        assert!(island.hover(Some(&ray_onto(&island, 1234))));
        assert_eq!(island.hovered, Some(1234));
        assert!(!island.hover(Some(&ray_onto(&island, 1234))), "no change");
        let lifted = mesh(&island).matrix_at(1234).expect("matrix");
        assert!(lifted.y_axis.y > resting[1234].y_axis.y + HOVER_LIFT * 0.99);
        assert_eq!(mesh(&island).color_at(1234), Some(HOVER_TINT));

        assert!(island.hover(Some(&ray_onto(&island, 77))));
        assert_eq!(mesh(&island).matrix_at(1234), Some(resting[1234]));
        assert_eq!(
            mesh(&island).color_at(1234),
            Some(band_color(island.relief[1234]))
        );
        // Two columns moved out of fifty thousand: the index is the one built at the start.
        assert_eq!(mesh(&island).spatial_index().id(), index_id);

        // A ray into the sea, or no pointer at all, leaves nothing hovered.
        assert!(island.hover(Some(&Ray::new(Vec3::new(400.0, 50.0, 0.0), Vec3::NEG_Y))));
        assert!(!island.hover(None));
        assert_eq!(mesh(&island).matrices(), resting.as_slice());
    }

    #[test]
    fn a_click_paints_a_column_until_it_is_clicked_again_or_cleared() {
        let mut island = Instancing::new();
        let ray = ray_onto(&island, 4321);
        assert!(island.click(&ray));
        assert_eq!(mesh(&island).color_at(4321), Some(PAINT_TINT));
        assert_eq!(island.painted_count(), 1);
        assert!(island.click(&ray));
        assert_eq!(island.painted_count(), 0);

        assert!(island.click(&ray));
        assert!(island.click(&ray_onto(&island, 9)));
        island.apply("clear", ControlInput::Action);
        assert_eq!(island.painted_count(), 0);
        assert_eq!(
            mesh(&island).color_at(4321),
            Some(band_color(island.relief[4321]))
        );
        assert!(!island.click(&Ray::new(Vec3::new(400.0, 50.0, 0.0), Vec3::NEG_Y)));
    }

    #[test]
    fn the_ripple_moves_columns_only_while_it_is_on() {
        let mut island = Instancing::new();
        assert!(!island.is_animating());
        let resting = mesh(&island).matrices().to_vec();
        let version = mesh(&island).version();
        for dt in [0.5, f32::NAN, f32::INFINITY, -1.0] {
            island.step(dt);
        }
        assert_eq!(
            mesh(&island).version(),
            version,
            "at rest nothing is rewritten"
        );

        island.apply("wave", ControlInput::Toggle(true));
        assert!(island.is_animating());
        island.step(0.25);
        let moved = mesh(&island).matrices().to_vec();
        island.step(0.25);
        assert_ne!(mesh(&island).matrices(), moved.as_slice());
        assert!(mesh(&island).matrices().iter().all(Mat4::is_finite));
        for dt in [f32::NAN, 0.0] {
            let before = mesh(&island).version();
            island.step(dt);
            assert_eq!(mesh(&island).version(), before);
        }

        island.apply("wave", ControlInput::Toggle(false));
        assert_eq!(mesh(&island).matrices(), resting.as_slice());
        island.apply("culling", ControlInput::Toggle(false));
        assert!(!mesh(&island).frustum_culled);
    }
}
