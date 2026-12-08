//! The canonical `16 × 16 × 16` voxel grid, its compact hex codec, slicing, and editing tools.
//!
//! # Coordinates
//!
//! Grid cells are addressed as `[x, y, z]` with each axis in `0..16`:
//!
//! * `x` — left → right
//! * `y` — front → back (`y = 0` faces the viewer)
//! * `z` — floor → up (`z = 0` is the floor)
//!
//! When rendered, cells map into a right-handed **Y-up** space (see
//! [`GridOrigin::voxel_position`]): grid `x → +X`, grid `z → +Y`, grid `y → −Z`.
//!
//! # Hex codec
//!
//! A grid encodes as lowercase hex, 4 digits per occupied cell, in strictly ascending
//! position order: `word = (pos << 4) | tone`, where `pos = x + 16·y + 256·z` and `tone`
//! is `0..=15`. The empty grid encodes as the empty string.

use std::fmt;

use glam::{Mat4, Vec3};

use crate::camera::Ray;
use crate::raycast::{VoxelHit, raycast_grid_floor, raycast_voxel_grid};

/// Cells along each grid axis.
pub const GRID_EDGE: u8 = 16;
/// Total cells in a grid (`16³`).
pub const GRID_CELLS: usize = (GRID_EDGE as usize).pow(3);
/// Largest tone index a cell can hold.
pub const MAX_TONE: u8 = 15;

/// One occupied cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Voxel {
    /// Left → right.
    pub x: u8,
    /// Front → back.
    pub y: u8,
    /// Floor → up.
    pub z: u8,
    /// Palette index (`0..=15`).
    pub tone: u8,
}

impl Voxel {
    /// `[x, y, z]`.
    #[inline]
    pub fn coord(self) -> [u8; 3] {
        [self.x, self.y, self.z]
    }

    /// Packed position `x + 16·y + 256·z`.
    #[inline]
    pub fn packed_pos(self) -> u16 {
        pack(self.x, self.y, self.z) as u16
    }
}

#[inline]
fn pack(x: u8, y: u8, z: u8) -> usize {
    x as usize + GRID_EDGE as usize * (y as usize + GRID_EDGE as usize * z as usize)
}

#[inline]
fn on_grid(x: u8, y: u8, z: u8) -> bool {
    x < GRID_EDGE && y < GRID_EDGE && z < GRID_EDGE
}

/// Errors from [`VoxelGrid::decode_hex`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HexError {
    /// The string length is not a multiple of 4.
    Length(usize),
    /// A 4-digit word is not valid hexadecimal.
    Digit {
        /// Byte offset of the offending word.
        offset: usize,
    },
    /// Positions are not strictly ascending (duplicate or out-of-order cell).
    Order {
        /// Byte offset of the offending word.
        offset: usize,
    },
}

impl fmt::Display for HexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Length(n) => write!(f, "voxel hex length {n} is not a multiple of 4"),
            Self::Digit { offset } => write!(f, "invalid hex digit in word at byte {offset}"),
            Self::Order { offset } => {
                write!(
                    f,
                    "voxel positions must strictly ascend (word at byte {offset})"
                )
            }
        }
    }
}

impl std::error::Error for HexError {}

/// Where a grid sits in render space: grid-unit coordinates of the render origin.
///
/// `x` and `y` name the grid point placed at render `X = 0` / `Z = 0`; `floor` names the
/// grid layer whose bottom face sits on render `Y = 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridOrigin {
    /// Grid `x` placed at render `X = 0`.
    pub x: f32,
    /// Grid `y` placed at render `Z = 0`.
    pub y: f32,
    /// Grid layer whose bottom rests on render `Y = 0`.
    pub floor: f32,
}

impl GridOrigin {
    /// The full grid centered on the origin and standing on `Y = 0` (an editor floor).
    pub const CENTERED: Self = Self {
        x: 7.5,
        y: 7.5,
        floor: 0.0,
    };

    /// Render-space center of cell `[x, y, z]` with cells of edge `unit`.
    #[inline]
    pub fn voxel_position(&self, [x, y, z]: [u8; 3], unit: f32) -> Vec3 {
        Vec3::new(
            (x as f32 - self.x) * unit,
            (z as f32 - self.floor + 0.5) * unit,
            (self.y - y as f32) * unit,
        )
    }
}

impl Default for GridOrigin {
    fn default() -> Self {
        Self::CENTERED
    }
}

/// How an occupied grid stands: footprint middle, lowest layer, radial reach, height.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridFrame {
    /// Middle of the occupied `x` span.
    pub centre_x: f32,
    /// Middle of the occupied `y` span.
    pub centre_y: f32,
    /// Lowest occupied layer.
    pub floor: u8,
    /// Largest horizontal distance (in cells) from the footprint middle to a cell corner.
    pub reach: f32,
    /// Occupied height in cells.
    pub height: u8,
}

impl GridFrame {
    /// A [`GridOrigin`] that grounds the occupied cells at the render origin.
    pub fn origin(&self) -> GridOrigin {
        GridOrigin {
            x: self.centre_x,
            y: self.centre_y,
            floor: self.floor as f32,
        }
    }

    /// Cell edge that fits the figure inside `max_radius` × `max_height` world units.
    pub fn unit_to_fit(&self, max_radius: f32, max_height: f32) -> f32 {
        (max_radius / self.reach.max(0.5)).min(max_height / self.height.max(1) as f32)
    }
}

/// A slicing direction for 2D editing views.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SliceAxis {
    /// Slices front → back; a slice is seen as the viewer sees the figure.
    #[default]
    Front,
    /// Slices floor → up; a slice is seen from above with the front at the bottom.
    Top,
    /// Slices left → right; a slice is seen from the right with the front at the left.
    Side,
}

impl SliceAxis {
    /// All axes.
    pub const ALL: [Self; 3] = [Self::Front, Self::Top, Self::Side];

    /// Maps slice coordinates (`u` column from the left, `v` row from the top) to a cell.
    pub fn to_xyz(self, slice: u8, u: u8, v: u8) -> Option<[u8; 3]> {
        if slice >= GRID_EDGE || u >= GRID_EDGE || v >= GRID_EDGE {
            return None;
        }
        let up = GRID_EDGE - 1 - v;
        Some(match self {
            Self::Front => [u, slice, up],
            Self::Top => [u, up, slice],
            Self::Side => [slice, u, up],
        })
    }

    /// The slice index containing `[x, y, z]`.
    #[inline]
    pub fn slice_of(self, [x, y, z]: [u8; 3]) -> u8 {
        match self {
            Self::Front => y,
            Self::Top => z,
            Self::Side => x,
        }
    }
}

/// What an edit does at a cell.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum VoxelTool {
    /// Put a voxel (on the empty cell in front of the struck face).
    #[default]
    Add,
    /// Recolor existing voxels only.
    Paint,
    /// Remove voxels.
    Erase,
}

/// The result of an edit, with enough information to undo it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EditOutcome {
    /// Whether any cell changed.
    pub changed: bool,
    /// The targeted cell.
    pub coord: [u8; 3],
    /// The mirrored cell, when mirroring applied.
    pub mirrored: Option<[u8; 3]>,
    /// Previous tone at `coord`.
    pub prev: Option<u8>,
    /// Previous tone at `mirrored`.
    pub prev_mirrored: Option<u8>,
    /// New tone at the edited cells.
    pub next: Option<u8>,
    /// The slice index of `coord` on the requested axis (for syncing a 2D view).
    pub slice: u8,
}

/// A dense `16³` voxel grid with up to 16 tones per cell.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct VoxelGrid {
    /// `0` = empty, otherwise `tone + 1`, indexed by packed position.
    cells: Vec<u8>,
    count: usize,
}

impl Default for VoxelGrid {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for VoxelGrid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VoxelGrid")
            .field("len", &self.count)
            .field("hex", &self.encode_hex())
            .finish()
    }
}

impl VoxelGrid {
    /// An empty grid.
    pub fn new() -> Self {
        Self {
            cells: vec![0; GRID_CELLS],
            count: 0,
        }
    }

    /// Builds a grid from voxels (later entries win; out-of-range cells are ignored).
    pub fn from_voxels(voxels: impl IntoIterator<Item = Voxel>) -> Self {
        let mut grid = Self::new();
        for v in voxels {
            grid.set([v.x, v.y, v.z], Some(v.tone));
        }
        grid
    }

    /// Number of occupied cells.
    #[inline]
    pub fn len(&self) -> usize {
        self.count
    }

    /// Whether no cell is occupied.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Empties every cell.
    pub fn clear(&mut self) {
        self.cells.fill(0);
        self.count = 0;
    }

    /// Tone at `[x, y, z]`, or `None` if empty or off-grid.
    #[inline]
    pub fn get(&self, [x, y, z]: [u8; 3]) -> Option<u8> {
        if !on_grid(x, y, z) {
            return None;
        }
        self.cells[pack(x, y, z)].checked_sub(1)
    }

    /// Sets (or clears with `None`) `[x, y, z]`. Returns the previous tone.
    /// Off-grid cells and tones above [`MAX_TONE`] are ignored.
    pub fn set(&mut self, [x, y, z]: [u8; 3], tone: Option<u8>) -> Option<u8> {
        if !on_grid(x, y, z) || tone.is_some_and(|t| t > MAX_TONE) {
            return None;
        }
        let slot = &mut self.cells[pack(x, y, z)];
        let prev = slot.checked_sub(1);
        let next = tone.map_or(0, |t| t + 1);
        match (prev.is_some(), tone.is_some()) {
            (false, true) => self.count += 1,
            (true, false) => self.count -= 1,
            _ => {}
        }
        *slot = next;
        prev
    }

    /// Occupied cells in ascending packed-position order.
    pub fn iter(&self) -> impl Iterator<Item = Voxel> + '_ {
        self.cells.iter().enumerate().filter_map(|(pos, &c)| {
            let tone = c.checked_sub(1)?;
            let e = GRID_EDGE as usize;
            Some(Voxel {
                x: (pos % e) as u8,
                y: ((pos / e) % e) as u8,
                z: (pos / (e * e)) as u8,
                tone,
            })
        })
    }

    /// Encodes the grid as canonical lowercase hex (see the module docs).
    pub fn encode_hex(&self) -> String {
        const DIGITS: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(self.count * 4);
        for v in self.iter() {
            let word = (v.packed_pos() << 4) | v.tone as u16;
            for shift in [12, 8, 4, 0] {
                out.push(DIGITS[((word >> shift) & 0xf) as usize] as char);
            }
        }
        out
    }

    /// Decodes canonical hex (upper- or lowercase; surrounding whitespace is ignored).
    pub fn decode_hex(hex: &str) -> Result<Self, HexError> {
        let s = hex.trim();
        if !s.len().is_multiple_of(4) {
            return Err(HexError::Length(s.len()));
        }
        let mut grid = Self::new();
        let mut prev: Option<usize> = None;
        for (i, chunk) in s.as_bytes().as_chunks::<4>().0.iter().enumerate() {
            let offset = i * 4;
            let mut word = 0usize;
            for &b in chunk {
                let d = (b as char).to_digit(16).ok_or(HexError::Digit { offset })?;
                word = (word << 4) | d as usize;
            }
            let pos = word >> 4;
            if prev.is_some_and(|p| pos <= p) {
                return Err(HexError::Order { offset });
            }
            prev = Some(pos);
            grid.cells[pos] = (word & 0xf) as u8 + 1;
            grid.count += 1;
        }
        Ok(grid)
    }

    /// Standing frame of the occupied cells (a centered default when empty).
    pub fn frame(&self) -> GridFrame {
        let mut lo = [GRID_EDGE; 3];
        let mut hi = [0u8; 3];
        for v in self.iter() {
            for (axis, c) in v.coord().into_iter().enumerate() {
                lo[axis] = lo[axis].min(c);
                hi[axis] = hi[axis].max(c);
            }
        }
        if self.is_empty() {
            return GridFrame {
                centre_x: 7.5,
                centre_y: 7.5,
                floor: 0,
                reach: 1.0,
                height: 1,
            };
        }
        let centre_x = (lo[0] as f32 + hi[0] as f32) * 0.5;
        let centre_y = (lo[1] as f32 + hi[1] as f32) * 0.5;
        let reach = self
            .iter()
            .map(|v| {
                ((v.x as f32 - centre_x).abs() + 0.5).hypot((v.y as f32 - centre_y).abs() + 0.5)
            })
            .fold(0.0_f32, f32::max);
        GridFrame {
            centre_x,
            centre_y,
            floor: lo[2],
            reach,
            height: hi[2] - lo[2] + 1,
        }
    }

    /// The left ↔ right mirror line as the sum of the two columns it pairs
    /// (`min_x + max_x`, or `15` for an empty grid). Cell `x` mirrors to `line − x`.
    pub fn mirror_line(&self) -> i32 {
        let mut lo = GRID_EDGE as i32;
        let mut hi = -1_i32;
        for v in self.iter() {
            lo = lo.min(v.x as i32);
            hi = hi.max(v.x as i32);
        }
        if hi < 0 {
            GRID_EDGE as i32 - 1
        } else {
            lo + hi
        }
    }

    /// The mirror partner column of `x`, if it is on the grid and different from `x`.
    pub fn mirrored_x(&self, x: u8) -> Option<u8> {
        let mx = self.mirror_line() - x as i32;
        ((0..GRID_EDGE as i32).contains(&mx) && mx != x as i32).then_some(mx as u8)
    }

    /// Applies `tool` at `coord` (and its mirror partner when `mirror` is set).
    ///
    /// `Paint` only recolors occupied cells. The mirror line is measured before the edit.
    pub fn apply_edit(
        &mut self,
        coord: [u8; 3],
        tool: VoxelTool,
        tone: u8,
        mirror: bool,
        axis: SliceAxis,
    ) -> EditOutcome {
        let [x, y, z] = coord;
        let mirrored = mirror
            .then(|| self.mirrored_x(x).map(|mx| [mx, y, z]))
            .flatten();
        let next = match tool {
            VoxelTool::Add | VoxelTool::Paint => Some(tone.min(MAX_TONE)),
            VoxelTool::Erase => None,
        };
        let prev = self.get(coord);
        let prev_mirrored = mirrored.and_then(|m| self.get(m));
        let mut changed = false;
        for (cell, before) in [(Some(coord), prev), (mirrored, prev_mirrored)] {
            let Some(cell) = cell else { continue };
            if tool == VoxelTool::Paint && before.is_none() {
                continue;
            }
            if before != next && on_grid(cell[0], cell[1], cell[2]) {
                self.set(cell, next);
                changed = true;
            }
        }
        EditOutcome {
            changed,
            coord,
            mirrored,
            prev,
            prev_mirrored,
            next,
            slice: axis.slice_of(coord),
        }
    }

    /// Raycasts the grid (falling back to its floor) and returns the hit.
    pub fn hit(&self, ray: &Ray, world: Mat4, origin: GridOrigin, unit: f32) -> Option<VoxelHit> {
        raycast_voxel_grid(ray, self, world, origin, unit)
            .or_else(|| raycast_grid_floor(ray, world, unit))
    }

    /// Raycasts and applies `tool` at the struck cell: `Add` targets the empty cell in front
    /// of the struck face (or the floor cell); `Paint` / `Erase` target the struck voxel.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_ray_edit(
        &mut self,
        ray: &Ray,
        world: Mat4,
        origin: GridOrigin,
        unit: f32,
        tool: VoxelTool,
        tone: u8,
        mirror: bool,
        axis: SliceAxis,
    ) -> Option<EditOutcome> {
        let hit = self.hit(ray, world, origin, unit)?;
        let target = match tool {
            VoxelTool::Add => hit.beside?,
            VoxelTool::Paint | VoxelTool::Erase => hit.voxel?,
        };
        Some(self.apply_edit(target, tool, tone, mirror, axis))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_roundtrip_is_canonical() {
        let mut g = VoxelGrid::new();
        g.set([15, 15, 15], Some(3));
        g.set([0, 0, 0], Some(15));
        g.set([7, 2, 9], Some(0));
        assert_eq!(g.len(), 3);
        let hex = g.encode_hex();
        assert_eq!(hex.len(), 12);
        assert!(hex.starts_with("000f"));
        let back = VoxelGrid::decode_hex(&hex).expect("decodes");
        assert_eq!(back, g);
        assert_eq!(back.encode_hex(), hex);
        assert_eq!(VoxelGrid::decode_hex(&hex.to_uppercase()), Ok(g));
    }

    #[test]
    fn hex_rejects_bad_input() {
        assert_eq!(VoxelGrid::decode_hex("abc"), Err(HexError::Length(3)));
        assert_eq!(
            VoxelGrid::decode_hex("zz00"),
            Err(HexError::Digit { offset: 0 })
        );
        assert_eq!(
            VoxelGrid::decode_hex("00100010"),
            Err(HexError::Order { offset: 4 })
        );
    }

    #[test]
    fn slice_axes_roundtrip() {
        for axis in SliceAxis::ALL {
            for (s, u, v) in [(0, 0, 0), (3, 9, 14), (15, 15, 15)] {
                let c = axis.to_xyz(s, u, v).expect("on grid");
                assert_eq!(axis.slice_of(c), s);
            }
        }
        assert_eq!(SliceAxis::Front.to_xyz(2, 4, 15), Some([4, 2, 0]));
    }

    #[test]
    fn ray_edit_adds_paints_erases_frontmost_voxel() {
        let mut g = VoxelGrid::new();
        g.set([8, 2, 5], Some(1));
        g.set([8, 6, 5], Some(2));
        // Center of [8, 2, 5] in centered render space is (0.5, 5.5, 5.5).
        let ray = Ray::new(Vec3::new(0.5, 5.5, 40.0), Vec3::NEG_Z);
        let origin = GridOrigin::CENTERED;

        let hit = g.hit(&ray, Mat4::IDENTITY, origin, 1.0).expect("hit");
        assert_eq!(hit.voxel, Some([8, 2, 5]));
        assert_eq!(hit.beside, Some([8, 1, 5]));

        let add = g
            .apply_ray_edit(
                &ray,
                Mat4::IDENTITY,
                origin,
                1.0,
                VoxelTool::Add,
                4,
                false,
                SliceAxis::Front,
            )
            .expect("add");
        assert!(add.changed);
        assert_eq!((add.coord, add.slice), ([8, 1, 5], 1));
        assert_eq!(g.get([8, 1, 5]), Some(4));

        let n = g.len();
        let paint = g
            .apply_ray_edit(
                &ray,
                Mat4::IDENTITY,
                origin,
                1.0,
                VoxelTool::Paint,
                7,
                false,
                SliceAxis::Top,
            )
            .expect("paint");
        assert_eq!((paint.coord, paint.slice, g.len()), ([8, 1, 5], 5, n));
        assert_eq!(g.get([8, 1, 5]), Some(7));

        let erase = g
            .apply_ray_edit(
                &ray,
                Mat4::IDENTITY,
                origin,
                1.0,
                VoxelTool::Erase,
                0,
                false,
                SliceAxis::Side,
            )
            .expect("erase");
        assert_eq!((erase.prev, erase.next, erase.slice), (Some(7), None, 8));
        assert_eq!(g.get([8, 1, 5]), None);
    }

    #[test]
    fn floor_hit_places_on_empty_grid_and_mirror_pairs_columns() {
        let mut g = VoxelGrid::new();
        let ray = Ray::new(Vec3::new(-3.2, 30.0, 2.4), Vec3::NEG_Y);
        let add = g
            .apply_ray_edit(
                &ray,
                Mat4::IDENTITY,
                GridOrigin::CENTERED,
                1.0,
                VoxelTool::Add,
                2,
                true,
                SliceAxis::Front,
            )
            .expect("floor add");
        // x = floor(-3.2 + 8) = 4, y = floor(8 - 2.4) = 5; empty grid mirrors about 15.
        assert_eq!(add.coord, [4, 5, 0]);
        assert_eq!(add.mirrored, Some([11, 5, 0]));
        assert_eq!(g.len(), 2);
        assert_eq!(g.mirror_line(), 15);
    }

    #[test]
    fn frame_grounds_and_fits() {
        let mut g = VoxelGrid::new();
        for z in 3..7 {
            g.set([5, 5, z], Some(0));
        }
        let f = g.frame();
        assert_eq!((f.floor, f.height), (3, 4));
        let p = f.origin().voxel_position([5, 5, 3], 1.0);
        assert!(p.abs_diff_eq(Vec3::new(0.0, 0.5, 0.0), 1e-6));
        assert!(f.unit_to_fit(2.0, 2.0) <= 0.5 + 1e-6);
    }
}
