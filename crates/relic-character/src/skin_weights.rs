//! Automatic Geodesic Voxel Binding skinning weights.
//!
//! Inspired by Baran & Popović (*Pinocchio*, SIGGRAPH 2007) and Dionne & de Lasa (*Geodesic Voxel
//! Binding for Production Character Meshes*, SCA 2013): reuses the interior [`SdfGrid`] (`sdf <= 0`)
//! to propagate exact Top-4 Distinct-Source geodesic distances strictly through interior body
//! voxels so narrow inner-thigh, armpit, or multi-leg gaps never bleed weights across air.

use glam::Vec3;
use relic_anim::Rig;
use relic_core::{Vertex, normalize_skin_weights};

use crate::sdf::SdfGrid;

/// Fixed-point distance quantization (`1 / 65536 m` ≈ `15.3 µm`) for integer-exact Dijkstra ordering.
const DIST_QUANT: f32 = 65_536.0;
const INV_DIST_QUANT: f32 = 1.0 / DIST_QUANT;
const NO_INTERIOR: u32 = u32::MAX;
const NO_BONE: u16 = u16::MAX;

/// Geometric bone segment `[start, end]` used to seed interior geodesic propagation for `bone`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoneSegment {
    /// Target joint palette / rig bone index.
    pub bone: u16,
    /// Bind-pose model-space start point of the bone segment.
    pub start: Vec3,
    /// Bind-pose model-space end point of the bone segment.
    pub end: Vec3,
    /// Radius of rigid tissue around the segment in meters (default `0.0`).
    ///
    /// Distances count from the surface of this capsule. A ribcage given its real radius keeps
    /// the flank under the armpit, which a bare bone line loses to the nearer upper arm.
    pub radius: f32,
}

impl BoneSegment {
    /// Creates a bone segment `[start, end]` for `bone`.
    #[inline]
    pub const fn new(bone: u16, start: Vec3, end: Vec3) -> Self {
        Self {
            bone,
            start,
            end,
            radius: 0.0,
        }
    }

    /// Sets the radius of rigid tissue around the bone (see [`Self::radius`]).
    #[inline]
    #[must_use]
    pub const fn with_radius(mut self, radius: f32) -> Self {
        self.radius = radius.max(0.0);
        self
    }

    /// Distance from `p` to the rigid capsule, `0.0` inside it.
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        (point_segment_dist(p, self.start, self.end) - self.radius).max(0.0)
    }

    /// Automatically infers bind-pose bone segments for every bone in `rig`.
    ///
    /// Bones with a single child span from their bind position to that child; multi-child hub
    /// bones (`hips`, `chest`) span from their bind position slightly toward the centroid of their
    /// children; leaf bones (`head`, `hand`, `foot`, `tail_tip`) project a short segment along
    /// their incoming parent direction.
    pub fn from_rig(rig: &Rig) -> Vec<Self> {
        let n = rig.bone_count();
        let mut children_sum = vec![Vec3::ZERO; n];
        let mut children_count = vec![0_u32; n];
        let mut pos = Vec::with_capacity(n);

        for b in 0..n {
            let p = rig.bind_model_matrix(b).w_axis.truncate();
            pos.push(p);
            if let Some(parent) = rig.parent(b)
                && parent < n
            {
                children_sum[parent] += p;
                children_count[parent] += 1;
            }
        }

        let mut segments = Vec::with_capacity(n);
        for b in 0..n {
            let start = pos[b];
            let cnt = children_count[b];
            let end = if cnt == 1 {
                // Single-child limb/spine bone: pull back 8% from child joint so child joint owns its own socket cleanly.
                start.lerp(children_sum[b], 0.92)
            } else if cnt > 1 {
                let centroid = children_sum[b] / (cnt as f32);
                start.lerp(centroid, 0.35)
            } else if let Some(parent) = rig.parent(b) {
                let incoming = start - pos[parent];
                let len = incoming.length();
                if len > 1e-4 {
                    start + (incoming / len) * (len * 0.45).min(0.08)
                } else {
                    start
                }
            } else {
                start
            };
            if let Ok(bone_u16) = u16::try_from(b) {
                segments.push(Self::new(bone_u16, start, end));
            }
        }
        segments
    }
}

/// Parameters controlling Geodesic Voxel Binding joint smoothness and weight pruning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeodesicBindConfig {
    /// Logistic softmax joint transition scale `σ` in meters (`w_k ∝ exp(-(d_k - d_min) / σ)`, default `0.028`).
    pub falloff_sigma: f32,
    /// Minimum normalized weight threshold below which minor influences are pruned (default `0.01`).
    pub min_weight: f32,
}

impl Default for GeodesicBindConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl GeodesicBindConfig {
    /// Creates default geodesic binding parameters.
    pub const fn new() -> Self {
        Self {
            falloff_sigma: 0.028,
            min_weight: 0.01,
        }
    }

    /// Sets the `C^∞` joint transition width `σ` in meters (`>= 0.004`).
    #[inline]
    #[must_use]
    pub const fn with_falloff_sigma(mut self, sigma: f32) -> Self {
        self.falloff_sigma = if sigma > 0.004 { sigma } else { 0.004 };
        self
    }

    /// Sets the minimum retained bone influence weight (`0.0..=0.2`).
    #[inline]
    #[must_use]
    pub const fn with_min_weight(mut self, min_weight: f32) -> Self {
        self.min_weight = min_weight;
        self
    }
}

/// Smooths skin weights over the surface by `passes` of diffusion between mesh neighbours.
///
/// Each pass averages a vertex halfway with its neighbours and keeps the four strongest bones.
/// Creases left where one bone's territory ends widen into a bend that several bones share.
pub fn smooth_skin_weights(binding: &mut SkinBinding, indices: &[u16], passes: u32) {
    let n = binding.joints.len();
    if n == 0 || passes == 0 {
        return;
    }
    // Neighbour lists in one flat buffer; an interior edge appears once per direction.
    let edges = || {
        indices
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|&[a, b, c]| [(a, b), (b, c), (c, a)])
    };
    let mut first = vec![0_u32; n + 1];
    for (a, _) in edges() {
        first[usize::from(a) + 1] += 1;
    }
    for i in 0..n {
        first[i + 1] += first[i];
    }
    let mut cursor = first.clone();
    let mut neighbours = vec![0_u16; first[n] as usize];
    for (a, b) in edges() {
        let slot = &mut cursor[usize::from(a)];
        neighbours[*slot as usize] = b;
        *slot += 1;
    }

    let mut mix: Vec<(u16, f32)> = Vec::with_capacity(64);
    for _ in 0..passes {
        let (joints, weights) = (binding.joints.clone(), binding.weights.clone());
        for v in 0..n {
            let around = &neighbours[first[v] as usize..first[v + 1] as usize];
            if around.is_empty() {
                continue;
            }
            mix.clear();
            let mut add = |from: usize, share: f32| {
                for (&bone, &w) in joints[from].iter().zip(&weights[from]) {
                    if w <= 0.0 {
                        continue;
                    }
                    match mix.iter_mut().find(|(b, _)| *b == bone) {
                        Some((_, sum)) => *sum += w * share,
                        None => mix.push((bone, w * share)),
                    }
                }
            };
            add(v, 0.5);
            for &u in around {
                add(usize::from(u), 0.5 / around.len() as f32);
            }
            (binding.joints[v], binding.weights[v]) = strongest_four(&mut mix);
        }
    }
}

/// The four largest entries of `mix`, normalized; unused slots repeat the first bone.
pub(crate) fn strongest_four(mix: &mut [(u16, f32)]) -> ([u16; 4], [f32; 4]) {
    mix.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let lead = mix.first().map_or(0, |m| m.0);
    let mut joints = [lead; 4];
    let mut weights = [0.0; 4];
    for (k, &(bone, w)) in mix.iter().take(4).enumerate() {
        joints[k] = bone;
        weights[k] = w;
    }
    (joints, normalize_skin_weights(weights))
}

/// Computed 4-bone palette indices and normalized skin weights aligned 1:1 with mesh vertices.
#[derive(Clone, Debug, PartialEq)]
pub struct SkinBinding {
    /// Top-4 joint indices per vertex.
    pub joints: Vec<[u16; 4]>,
    /// Top-4 normalized weights per vertex (`sum == 1.0`).
    pub weights: Vec<[f32; 4]>,
    /// Number of strictly interior voxels traversed during geodesic solve.
    pub interior_voxel_count: usize,
}

/// Voxels to visit, roughly from near to far.
///
/// Distances only span a few meters, so buckets of fixed width beat a heap by far. Visiting a voxel
/// slightly out of order is harmless: a shorter way found later is simply followed again.
struct Frontier {
    buckets: Vec<Vec<(u32, u32, u16)>>,
    current: usize,
}

impl Frontier {
    /// Width of a bucket as a power of two in quantized distance, about one millimeter.
    const SHIFT: u32 = 6;

    const fn new() -> Self {
        Self {
            buckets: Vec::new(),
            current: 0,
        }
    }

    fn push(&mut self, dist: u32, voxel: u32, bone: u16) {
        let at = (dist >> Self::SHIFT) as usize;
        if at >= self.buckets.len() {
            self.buckets.resize_with(at + 1, Vec::new);
        }
        self.buckets[at].push((dist, voxel, bone));
        self.current = self.current.min(at);
    }

    fn pop(&mut self) -> Option<(u32, u32, u16)> {
        while let Some(bucket) = self.buckets.get_mut(self.current) {
            if let Some(next) = bucket.pop() {
                return Some(next);
            }
            self.current += 1;
        }
        None
    }
}

#[derive(Clone, Copy)]
struct Top4Slot {
    bones: [u16; 4],
    dists: [u32; 4],
}

impl Top4Slot {
    const EMPTY: Self = Self {
        bones: [NO_BONE; 4],
        dists: [u32::MAX; 4],
    };

    /// Attempts to insert or tighten `(bone, dist)` in sorted ascending order.
    /// Returns `true` if `dist` strictly improved this node's top-4 table.
    #[inline]
    fn try_insert(&mut self, bone: u16, dist: u32) -> bool {
        // 1. Check if `bone` is already present.
        for i in 0..4 {
            if self.bones[i] == bone {
                if dist >= self.dists[i] {
                    return false;
                }
                self.dists[i] = dist;
                let mut cur = i;
                while cur > 0 && self.dists[cur] < self.dists[cur - 1] {
                    self.dists.swap(cur, cur - 1);
                    self.bones.swap(cur, cur - 1);
                    cur -= 1;
                }
                return true;
            }
        }
        // 2. Reject if all 4 slots are tighter or equal.
        if dist >= self.dists[3] {
            return false;
        }
        self.bones[3] = bone;
        self.dists[3] = dist;
        let mut cur = 3;
        while cur > 0 && self.dists[cur] < self.dists[cur - 1] {
            self.dists.swap(cur, cur - 1);
            self.bones.swap(cur, cur - 1);
            cur -= 1;
        }
        true
    }

    /// Like [`Self::try_insert`], but turns away bones that are more than `reach` farther than the
    /// closest one. Everything behind this voxel would turn them away as well.
    #[inline]
    fn try_reach(&mut self, bone: u16, dist: u32, reach: u32) -> bool {
        dist <= self.dists[0].saturating_add(reach) && self.try_insert(bone, dist)
    }

    #[inline]
    fn current_dist(&self, bone: u16) -> Option<u32> {
        for i in 0..4 {
            if self.bones[i] == bone {
                return Some(self.dists[i]);
            }
        }
        None
    }
}

/// Computes automatic 4-bone geodesic skinning weights for `vertices` by propagating multi-source
/// shortest paths from `segments` strictly through interior (`sdf <= 0`) voxels of `grid`.
///
/// `vertex_cells` (from [`crate::surface_nets::ExtractedSurface::vertex_cells`]) supplies the
/// originating dual cell `[cx, cy, cz]` of each vertex; pass `&[]` if binding an external mesh
/// onto `grid`.
pub fn compute_geodesic_skin_weights(
    grid: &SdfGrid,
    vertices: &[Vertex],
    vertex_cells: &[[u16; 3]],
    segments: &[BoneSegment],
    config: &GeodesicBindConfig,
) -> SkinBinding {
    let vert_count = vertices.len();
    if vert_count == 0 || segments.is_empty() {
        return SkinBinding {
            joints: vec![[0; 4]; vert_count],
            weights: vec![[1.0, 0.0, 0.0, 0.0]; vert_count],
            interior_voxel_count: 0,
        };
    }

    let [nx, ny, nz] = grid.dims;
    let total_voxels = nx * ny * nz;
    let mut voxel_to_in = vec![NO_INTERIOR; total_voxels];
    let mut in_coords: Vec<[u16; 3]> = Vec::new();

    for iz in 0..nz {
        for iy in 0..ny {
            let row = (iz * ny + iy) * nx;
            for ix in 0..nx {
                if grid.values[row + ix] <= 0.0 {
                    let id = in_coords.len() as u32;
                    voxel_to_in[row + ix] = id;
                    in_coords.push([ix as u16, iy as u16, iz as u16]);
                }
            }
        }
    }

    let n_in = in_coords.len();
    if n_in == 0 {
        return euclidean_fallback_weights(vertices, segments, config);
    }

    let mut top4 = vec![Top4Slot::EMPTY; n_in];
    let mut frontier = Frontier::new();
    let h = grid.voxel_size;
    let sigma = config.falloff_sigma.max(0.004);
    let min_w = config.min_weight.clamp(0.0, 0.25);
    // A bone this much farther than the closest one ends up below the least weight. That holds at
    // every voxel around a vertex, so it holds for the vertex.
    let reach = if min_w > 0.0 {
        quantize_dist(sigma * -min_w.ln() + 0.1 * h)
    } else {
        u32::MAX
    };

    // Seed every interior voxel within a bone's rigid capsule, or in the cells the bone crosses.
    for seg in segments {
        let mut seeded_any = false;
        let pad = Vec3::splat(seg.radius);
        let lo = grid.cell_of(seg.start.min(seg.end) - pad);
        let hi = grid.cell_of(seg.start.max(seg.end) + pad);
        for iz in lo[2]..=hi[2] + 1 {
            for iy in lo[1]..=hi[1] + 1 {
                for ix in lo[0]..=hi[0] + 1 {
                    let in_id = voxel_to_in[grid.linear_index(ix, iy, iz)];
                    if in_id == NO_INTERIOR {
                        continue;
                    }
                    let d = seg.distance(grid.voxel_pos(ix, iy, iz));
                    let cell = grid.cell_size(ix.min(nx - 2), iy.min(ny - 2), iz.min(nz - 2));
                    if d > cell.max_element() {
                        continue;
                    }
                    let dq = quantize_dist(d);
                    if top4[in_id as usize].try_reach(seg.bone, dq, reach) {
                        frontier.push(dq, in_id, seg.bone);
                    }
                    seeded_any = true;
                }
            }
        }

        // Thin-tip fallback: if a bone lies just inside a sub-voxel tip where its immediate cell
        // shifted slightly, snap to the single closest interior voxel within `2.25 * h`.
        if !seeded_any {
            let mid = 0.5 * (seg.start + seg.end);
            let [cx, cy, cz] = grid.cell_of(mid).map(|c| c as isize);
            let mut best: Option<(f32, u32)> = None;
            for dz in -2..=2 {
                for dy in -2..=2 {
                    for dx in -2..=2 {
                        let ix = cx + dx;
                        let iy = cy + dy;
                        let iz = cz + dz;
                        if ix < 0
                            || iy < 0
                            || iz < 0
                            || ix >= nx as isize
                            || iy >= ny as isize
                            || iz >= nz as isize
                        {
                            continue;
                        }
                        let (uix, uiy, uiz) = (ix as usize, iy as usize, iz as usize);
                        let in_id = voxel_to_in[grid.linear_index(uix, uiy, uiz)];
                        if in_id != NO_INTERIOR {
                            let d = seg.distance(grid.voxel_pos(uix, uiy, uiz));
                            if d <= 2.5 * h && best.is_none_or(|(bd, _)| d < bd) {
                                best = Some((d, in_id));
                            }
                        }
                    }
                }
            }
            if let Some((d, in_id)) = best {
                let dq = quantize_dist(d);
                if top4[in_id as usize].try_insert(seg.bone, dq) {
                    frontier.push(dq, in_id, seg.bone);
                }
            }
        }
    }

    // 18-connected interior step costs (6 axial + 12 face-diagonal gated on axial interiority so
    // diagonal moves can NEVER jump across a 1-voxel air gap).
    const AXIAL: [(isize, isize, isize); 6] = [
        (-1, 0, 0),
        (1, 0, 0),
        (0, -1, 0),
        (0, 1, 0),
        (0, 0, -1),
        (0, 0, 1),
    ];
    const FACE_DIAG: [(isize, isize, isize); 12] = [
        (-1, -1, 0),
        (-1, 1, 0),
        (1, -1, 0),
        (1, 1, 0),
        (-1, 0, -1),
        (-1, 0, 1),
        (1, 0, -1),
        (1, 0, 1),
        (0, -1, -1),
        (0, -1, 1),
        (0, 1, -1),
        (0, 1, 1),
    ];

    while let Some((d_cur, u_id, bone)) = frontier.pop() {
        if top4[u_id as usize]
            .current_dist(bone)
            .is_none_or(|best_d| d_cur > best_d)
            || d_cur > top4[u_id as usize].dists[0].saturating_add(reach)
        {
            continue;
        }
        let [ux, uy, uz] = in_coords[u_id as usize];
        let (ix, iy, iz) = (ux as isize, uy as isize, uz as isize);
        let here = grid.voxel_pos(ux.into(), uy.into(), uz.into());
        let step_to = |x: isize, y: isize, z: isize| {
            let there = grid.voxel_pos(x as usize, y as usize, z as usize);
            quantize_dist(here.distance(there)).max(1)
        };

        for &(dx, dy, dz) in &AXIAL {
            let (nx_i, ny_i, nz_i) = (ix + dx, iy + dy, iz + dz);
            if nx_i < 0
                || ny_i < 0
                || nz_i < 0
                || nx_i >= nx as isize
                || ny_i >= ny as isize
                || nz_i >= nz as isize
            {
                continue;
            }
            let v_id = voxel_to_in[grid.linear_index(nx_i as usize, ny_i as usize, nz_i as usize)];
            if v_id != NO_INTERIOR {
                let nd = d_cur.saturating_add(step_to(nx_i, ny_i, nz_i));
                if top4[v_id as usize].try_reach(bone, nd, reach) {
                    frontier.push(nd, v_id, bone);
                }
            }
        }

        for &(dx, dy, dz) in &FACE_DIAG {
            let (nx_i, ny_i, nz_i) = (ix + dx, iy + dy, iz + dz);
            if nx_i < 0
                || ny_i < 0
                || nz_i < 0
                || nx_i >= nx as isize
                || ny_i >= ny as isize
                || nz_i >= nz as isize
            {
                continue;
            }
            let v_id = voxel_to_in[grid.linear_index(nx_i as usize, ny_i as usize, nz_i as usize)];
            if v_id == NO_INTERIOR {
                continue;
            }
            // Require BOTH axial intermediate neighbors to be interior so diagonals never bridge gaps!
            let (ax1, ax2) = if dz == 0 {
                (
                    grid.linear_index(nx_i as usize, iy as usize, iz as usize),
                    grid.linear_index(ix as usize, ny_i as usize, iz as usize),
                )
            } else if dy == 0 {
                (
                    grid.linear_index(nx_i as usize, iy as usize, iz as usize),
                    grid.linear_index(ix as usize, iy as usize, nz_i as usize),
                )
            } else {
                (
                    grid.linear_index(ix as usize, ny_i as usize, iz as usize),
                    grid.linear_index(ix as usize, iy as usize, nz_i as usize),
                )
            };
            if voxel_to_in[ax1] == NO_INTERIOR || voxel_to_in[ax2] == NO_INTERIOR {
                continue;
            }
            let nd = d_cur.saturating_add(step_to(nx_i, ny_i, nz_i));
            if top4[v_id as usize].try_reach(bone, nd, reach) {
                frontier.push(nd, v_id, bone);
            }
        }
    }

    // Reconstruct sub-voxel geodesic distances & C^inf softmax weights per surface vertex.
    let mut joints = Vec::with_capacity(vert_count);
    let mut weights = Vec::with_capacity(vert_count);
    let mut cand_bones = [NO_BONE; 16];
    let mut cand_dists = [f32::INFINITY; 16];

    for (vi, vert) in vertices.iter().enumerate() {
        let p = Vec3::from_array(vert.pos);
        let mut cand_len = 0_usize;

        let mut cells_to_probe = [[0_usize; 3]; 2];
        let mut probe_count = 0_usize;

        if let Some(&[ox, oy, oz]) = vertex_cells.get(vi)
            && (ox as usize) + 1 < nx
            && (oy as usize) + 1 < ny
            && (oz as usize) + 1 < nz
        {
            cells_to_probe[probe_count] = [ox as usize, oy as usize, oz as usize];
            probe_count += 1;
        }
        let cur_cell = grid.cell_of(p);
        if probe_count == 0 || cells_to_probe[0] != cur_cell {
            cells_to_probe[probe_count] = cur_cell;
            probe_count += 1;
        }

        for &[cx, cy, cz] in &cells_to_probe[..probe_count] {
            for dz in 0..=1 {
                for dy in 0..=1 {
                    for dx in 0..=1 {
                        let (ix, iy, iz) = (cx + dx, cy + dy, cz + dz);
                        let in_id = voxel_to_in[grid.linear_index(ix, iy, iz)];
                        if in_id == NO_INTERIOR {
                            continue;
                        }
                        let slot = &top4[in_id as usize];
                        let hop = p.distance(grid.voxel_pos(ix, iy, iz));
                        for k in 0..4 {
                            let b = slot.bones[k];
                            if b == NO_BONE {
                                break;
                            }
                            let total_d = (slot.dists[k] as f32) * INV_DIST_QUANT + hop;
                            upsert_candidate(
                                &mut cand_bones,
                                &mut cand_dists,
                                &mut cand_len,
                                b,
                                total_d,
                            );
                        }
                    }
                }
            }
        }

        if cand_len == 0 {
            // Disconnected micro-island fallback: nearest bone segment.
            let mut best_b = segments[0].bone;
            let mut best_d = f32::INFINITY;
            for seg in segments {
                let d = seg.distance(p);
                if d < best_d {
                    best_d = d;
                    best_b = seg.bone;
                }
            }
            joints.push([best_b, 0, 0, 0]);
            weights.push([1.0, 0.0, 0.0, 0.0]);
            continue;
        }

        // Sort candidates ascending by geodesic distance and pick top 4.
        for a in 0..cand_len.min(4) {
            for b in (a + 1)..cand_len {
                if cand_dists[b] < cand_dists[a] {
                    cand_dists.swap(a, b);
                    cand_bones.swap(a, b);
                }
            }
        }

        let top_n = cand_len.min(4);
        let d_min = cand_dists[0];
        let mut vj = [0_u16; 4];
        let mut vw = [0.0_f32; 4];
        for k in 0..top_n {
            vj[k] = cand_bones[k];
            let delta = (cand_dists[k] - d_min).max(0.0);
            let w = (-delta / sigma).exp();
            vw[k] = if k == 0 || w >= min_w { w } else { 0.0 };
        }
        let norm_w = normalize_skin_weights(vw);
        for k in 0..4 {
            if norm_w[k] <= 1e-6 {
                vj[k] = vj[0];
            }
        }
        joints.push(vj);
        weights.push(norm_w);
    }

    SkinBinding {
        joints,
        weights,
        interior_voxel_count: n_in,
    }
}

#[inline]
fn upsert_candidate(
    bones: &mut [u16; 16],
    dists: &mut [f32; 16],
    len: &mut usize,
    bone: u16,
    dist: f32,
) {
    for i in 0..*len {
        if bones[i] == bone {
            if dist < dists[i] {
                dists[i] = dist;
            }
            return;
        }
    }
    if *len < 16 {
        bones[*len] = bone;
        dists[*len] = dist;
        *len += 1;
    } else {
        let mut worst = 0;
        for i in 1..16 {
            if dists[i] > dists[worst] {
                worst = i;
            }
        }
        if dist < dists[worst] {
            bones[worst] = bone;
            dists[worst] = dist;
        }
    }
}

#[inline]
fn quantize_dist(d: f32) -> u32 {
    if !d.is_finite() || d <= 0.0 {
        0
    } else {
        (d * DIST_QUANT).round().min((u32::MAX / 2) as f32) as u32
    }
}

#[inline]
pub(crate) fn point_segment_dist(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let ab = b - a;
    let l2 = ab.length_squared();
    if l2 <= 1e-10 {
        p.distance(a)
    } else {
        let t = ((p - a).dot(ab) / l2).clamp(0.0, 1.0);
        p.distance(a + ab * t)
    }
}

fn euclidean_fallback_weights(
    vertices: &[Vertex],
    segments: &[BoneSegment],
    config: &GeodesicBindConfig,
) -> SkinBinding {
    let sigma = config.falloff_sigma.max(0.004);
    let mut joints = Vec::with_capacity(vertices.len());
    let mut weights = Vec::with_capacity(vertices.len());
    for v in vertices {
        let p = Vec3::from_array(v.pos);
        let mut best_b = [0_u16; 4];
        let mut best_d = [f32::INFINITY; 4];
        for seg in segments {
            let d = seg.distance(p);
            if d < best_d[3] {
                best_d[3] = d;
                best_b[3] = seg.bone;
                let mut cur = 3;
                while cur > 0 && best_d[cur] < best_d[cur - 1] {
                    best_d.swap(cur, cur - 1);
                    best_b.swap(cur, cur - 1);
                    cur -= 1;
                }
            }
        }
        let d0 = best_d[0];
        let mut vw = [0.0_f32; 4];
        for k in 0..4 {
            if best_d[k].is_finite() {
                let w = (-(best_d[k] - d0) / sigma).exp();
                vw[k] = if k == 0 || w >= config.min_weight {
                    w
                } else {
                    0.0
                };
            }
        }
        joints.push(best_b);
        weights.push(normalize_skin_weights(vw));
    }
    SkinBinding {
        joints,
        weights,
        interior_voxel_count: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sdf::{SdfField, SdfPrimitive};

    /// Turning away far bones early must give the same weights as following all of them.
    #[test]
    fn far_bones_are_only_skipped_where_they_have_no_weight() {
        let mut field = SdfField::new();
        let mut segments = Vec::new();
        for i in 0..8_u16 {
            let at = |k: f32| Vec3::new(0.03 * (k * 1.7).sin(), 0.16 * k, 0.02 * (k * 2.3).cos());
            let (a, b) = (at(f32::from(i)), at(f32::from(i) + 1.0));
            field.add_union(SdfPrimitive::capsule(a, b, 0.07), 0.02);
            segments.push(BoneSegment::new(i, a, b));
        }
        let surface = crate::surface_nets::extract_surface_nets(
            &field,
            &crate::surface_nets::SurfaceNetsConfig::new().with_voxel_size(0.016),
        );
        let bind = |min_weight: f32| {
            compute_geodesic_skin_weights(
                &surface.grid,
                &surface.mesh.vertices,
                &surface.vertex_cells,
                &segments,
                &GeodesicBindConfig::new().with_min_weight(min_weight),
            )
        };
        // Without a least weight nothing is skipped; dropping small weights must then agree.
        let (skipping, all) = (bind(0.012), bind(0.0));
        for v in 0..surface.mesh.vertices.len() {
            let lead = all.weights[v].iter().copied().fold(0.0, f32::max);
            let kept = all.weights[v].map(|w| if w >= 0.012 * lead { w } else { 0.0 });
            let kept = normalize_skin_weights(kept);
            for (k, w) in kept.iter().enumerate() {
                let bone = all.joints[v][k];
                let same = (0..4)
                    .filter(|&j| skipping.joints[v][j] == bone)
                    .map(|j| skipping.weights[v][j])
                    .fold(0.0, f32::max);
                assert!(
                    (same - w).abs() < 2e-3 || *w == 0.0,
                    "vertex {v}: {same} or {w}"
                );
            }
        }
    }
}
