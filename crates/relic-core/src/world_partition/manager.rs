//! [`WorldPartition`] spatial cell streaming manager, bounded budget scheduler, and [`Scene`]
//! node lifecycle binding.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use glam::{DVec3, Vec3};

use super::config::{CellAssetRef, CellCoord, WorldPartitionConfig};
use super::state::{
    CellState, CellStepBudget, CellTransition, WorldPartitionStats, compute_priority_from_bands,
    normalize_forward_xz, step_cell_state_with_bands,
};
use crate::origin::WorldOrigin;
use crate::scene::NodeId;
use crate::world::Scene;

/// Read-only view of one cell registered inside a [`WorldPartition`].
#[derive(Clone, Debug, PartialEq)]
pub struct RegisteredCell<'a> {
    /// Grid coordinate of the cell.
    pub coord: CellCoord,
    /// Asset or procedural generator reference for the cell.
    pub asset: &'a CellAssetRef,
    /// Current lifecycle state of the cell.
    pub state: &'a CellState,
}

#[derive(Clone, Debug)]
struct CellRecord {
    asset: CellAssetRef,
    state: CellState,
    pending_teardown_nodes: Vec<NodeId>,
    cached_dist: f64,
    cached_priority: f32,
}

#[derive(Clone, Copy, Debug)]
struct LoadCandidate {
    coord: CellCoord,
    priority: f32,
}

#[derive(Clone, Copy, Debug)]
struct UnloadCandidate {
    coord: CellCoord,
    is_unloading: bool,
    dist: f64,
}

#[inline]
fn dvec3_bits_eq(a: DVec3, b: DVec3) -> bool {
    a.x.to_bits() == b.x.to_bits()
        && a.y.to_bits() == b.y.to_bits()
        && a.z.to_bits() == b.z.to_bits()
}

#[inline]
fn vec3_bits_eq(a: Vec3, b: Vec3) -> bool {
    a.x.to_bits() == b.x.to_bits()
        && a.y.to_bits() == b.y.to_bits()
        && a.z.to_bits() == b.z.to_bits()
}

/// Deterministic open-world spatial cell streaming and HLOD partition manager.
///
/// Tracks an observer's double-precision `DVec3` world position and horizontal view direction,
/// advancing registered cells through [`CellState`] under bounded per-frame load/unload budgets
/// (`max_loads_per_step`, `max_unloads_per_step`) with zero heap churn when the observer is
/// stationary.
#[derive(Clone, Debug)]
pub struct WorldPartition {
    config: WorldPartitionConfig,
    cells: BTreeMap<CellCoord, CellRecord>,
    observer_pos: DVec3,
    observer_forward: Vec3,
    has_stepped: bool,
    settled: bool,
    config_dirty: bool,
    step_index: u64,
    stats: WorldPartitionStats,
    load_scratch: Vec<LoadCandidate>,
    unload_scratch: Vec<UnloadCandidate>,
    retired_nodes: Vec<NodeId>,
}

impl Default for WorldPartition {
    #[inline]
    fn default() -> Self {
        Self::new(WorldPartitionConfig::default())
    }
}

impl WorldPartition {
    /// Creates an empty [`WorldPartition`] governed by `config` (sanitized on construction).
    #[inline]
    #[must_use]
    pub fn new(config: WorldPartitionConfig) -> Self {
        Self {
            config: config.sanitized(),
            cells: BTreeMap::new(),
            observer_pos: DVec3::ZERO,
            observer_forward: Vec3::NEG_Z,
            has_stepped: false,
            settled: false,
            config_dirty: true,
            step_index: 0,
            stats: WorldPartitionStats::default(),
            load_scratch: Vec::new(),
            unload_scratch: Vec::new(),
            retired_nodes: Vec::new(),
        }
    }

    /// Active sanitized [`WorldPartitionConfig`].
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &WorldPartitionConfig {
        &self.config
    }

    /// Replaces the active [`WorldPartitionConfig`] (sanitized in place) and marks the partition
    /// for re-evaluation on the next [`Self::step`].
    pub fn set_config(&mut self, config: WorldPartitionConfig) {
        let next = config.sanitized();
        if self.config != next {
            self.config = next;
            self.config_dirty = true;
            self.settled = false;
        }
    }

    /// Most recent double-precision observer world position passed to [`Self::step`].
    #[inline]
    #[must_use]
    pub const fn observer_position(&self) -> DVec3 {
        self.observer_pos
    }

    /// Most recent observer forward direction passed to [`Self::step`].
    #[inline]
    #[must_use]
    pub const fn observer_forward(&self) -> Vec3 {
        self.observer_forward
    }

    /// [`CellCoord`] containing [`Self::observer_position`] on primary layer `0`.
    #[inline]
    #[must_use]
    pub fn observer_cell(&self) -> CellCoord {
        CellCoord::from_world_pos(self.observer_pos, self.config.cell_size)
    }

    /// Recommended double-precision [`WorldOrigin`] anchor centered on [`Self::observer_cell`],
    /// suitable for discrete cell-snapped floating-origin rebasing via
    /// [`Scene::set_world_origin`].
    #[inline]
    #[must_use]
    pub fn recommended_world_origin(&self) -> WorldOrigin {
        self.observer_cell().world_origin(self.config.cell_size)
    }

    /// Monotonic step counter incremented each time [`Self::step`] performs an evaluation pass.
    #[inline]
    #[must_use]
    pub const fn step_index(&self) -> u64 {
        self.step_index
    }

    /// Latest [`WorldPartitionStats`] snapshot.
    #[inline]
    #[must_use]
    pub const fn stats(&self) -> WorldPartitionStats {
        self.stats
    }

    /// Returns `true` when all queued loads, promotions, demotions, and unloads for the latest
    /// observer pose have completed (zero pending work remains).
    #[inline]
    #[must_use]
    pub const fn is_settled(&self) -> bool {
        self.has_stepped && self.settled && !self.config_dirty
    }

    /// Registers a spatial cell at `coord` with `asset` in [`CellState::Unloaded`].
    ///
    /// If `coord` is already registered, updates its [`CellAssetRef`] while preserving its current
    /// [`CellState`].
    pub fn register_cell(&mut self, coord: CellCoord, asset: CellAssetRef) {
        if let Some(existing) = self.cells.get_mut(&coord) {
            existing.asset = asset;
            return;
        }
        self.cells.insert(
            coord,
            CellRecord {
                asset,
                state: CellState::Unloaded,
                pending_teardown_nodes: Vec::new(),
                cached_dist: f64::INFINITY,
                cached_priority: 0.0,
            },
        );
        self.stats.total_cells = self.cells.len();
        self.stats.unloaded += 1;
        self.settled = false;
    }

    /// Registers an inclusive rectangular grid of cells `x_range` × `z_range` on layer `0` using
    /// `asset_fn(coord)` for each cell.
    pub fn register_grid(
        &mut self,
        x_range: std::ops::RangeInclusive<i32>,
        z_range: std::ops::RangeInclusive<i32>,
        mut asset_fn: impl FnMut(CellCoord) -> CellAssetRef,
    ) {
        for z in z_range {
            for x in x_range.clone() {
                let coord = CellCoord::new(x, z);
                let asset = asset_fn(coord);
                self.register_cell(coord, asset);
            }
        }
    }

    /// Looks up the current [`CellState`] of `coord`.
    #[inline]
    #[must_use]
    pub fn cell_state(&self, coord: CellCoord) -> Option<&CellState> {
        self.cells.get(&coord).map(|r| &r.state)
    }

    /// Looks up the [`CellAssetRef`] registered for `coord`.
    #[inline]
    #[must_use]
    pub fn cell_asset(&self, coord: CellCoord) -> Option<&CellAssetRef> {
        self.cells.get(&coord).map(|r| &r.asset)
    }

    /// Iterates over all registered cells in deterministic [`CellCoord`] order.
    pub fn cells(&self) -> impl Iterator<Item = RegisteredCell<'_>> {
        self.cells.iter().map(|(&coord, r)| RegisteredCell {
            coord,
            asset: &r.asset,
            state: &r.state,
        })
    }

    /// Attaches spawned full-detail [`NodeId`] handles to a cell currently in
    /// [`CellState::Loaded`]; returns `false` if `coord` is not currently [`CellState::Loaded`].
    pub fn bind_detail_nodes(
        &mut self,
        coord: CellCoord,
        nodes: impl IntoIterator<Item = NodeId>,
    ) -> bool {
        let Some(rec) = self.cells.get_mut(&coord) else {
            return false;
        };
        if let CellState::Loaded { detail_nodes, .. } = &mut rec.state {
            for old in detail_nodes.drain(..) {
                self.retired_nodes.push(old);
            }
            detail_nodes.extend(nodes);
            true
        } else {
            false
        }
    }

    /// Attaches a spawned HLOD proxy [`NodeId`] handle to a cell currently in
    /// [`CellState::HlodProxy`]; returns `false` if `coord` is not currently
    /// [`CellState::HlodProxy`].
    pub fn bind_hlod_proxy(&mut self, coord: CellCoord, node: Option<NodeId>) -> bool {
        let Some(rec) = self.cells.get_mut(&coord) else {
            return false;
        };
        if let CellState::HlodProxy { proxy_node } = &mut rec.state {
            if let Some(old) = std::mem::replace(proxy_node, node) {
                self.retired_nodes.push(old);
            }
            true
        } else {
            false
        }
    }

    /// Removes any retired [`NodeId`]s displaced by recent transitions from `scene`, returning the
    /// number of removed root handles.
    pub fn reap_retired_nodes(&mut self, scene: &mut Scene) -> usize {
        let mut removed = 0;
        for id in self.retired_nodes.drain(..) {
            if scene.remove_node(id) {
                removed += 1;
            }
        }
        removed
    }

    /// Advances the spatial partition for `observer_pos` (`DVec3`) and `observer_forward`
    /// (`Vec3`), returning a bounded list of [`CellTransition`]s respecting
    /// `max_loads_per_step` and `max_unloads_per_step`.
    ///
    /// Performs `O(1)` work and zero heap allocations when the observer is stationary and no
    /// pending transitions remain in flight.
    pub fn step(&mut self, observer_pos: DVec3, observer_forward: Vec3) -> Vec<CellTransition> {
        let safe_pos = WorldOrigin::from_dvec3(observer_pos).sanitized().0;
        let safe_fwd = if observer_forward.is_finite() {
            observer_forward
        } else {
            Vec3::NEG_Z
        };

        if self.has_stepped
            && self.settled
            && !self.config_dirty
            && dvec3_bits_eq(self.observer_pos, safe_pos)
            && vec3_bits_eq(self.observer_forward, safe_fwd)
        {
            self.stats.transitions_this_step = 0;
            return Vec::new();
        }

        self.observer_pos = safe_pos;
        self.observer_forward = safe_fwd;
        self.has_stepped = true;
        self.config_dirty = false;
        self.step_index = self.step_index.wrapping_add(1);
        let step_idx = self.step_index;

        let bands = self.config.resolved_bands();
        let fwd_xz = normalize_forward_xz(safe_fwd);

        self.load_scratch.clear();
        self.unload_scratch.clear();

        // Phase 1: Pure queueing & distance/priority refresh (`CellStepBudget::None`).
        for (&coord, rec) in &mut self.cells {
            let center = coord.world_center(bands.cell_size);
            let (dist, priority) = compute_priority_from_bands(center, safe_pos, fwd_xz, &bands);
            rec.cached_dist = dist;
            rec.cached_priority = priority;

            // Stash resident scene nodes before transitioning into `Unloading` so they are torn
            // down on the exact step `Unload(coord)` fires.
            if dist > bands.unload_radius {
                match &mut rec.state {
                    CellState::Loaded { detail_nodes, .. } => {
                        rec.pending_teardown_nodes.append(detail_nodes);
                    }
                    CellState::HlodProxy { proxy_node } => {
                        if let Some(node) = proxy_node.take() {
                            rec.pending_teardown_nodes.push(node);
                        }
                    }
                    _ => {}
                }
            }

            let prev = std::mem::take(&mut rec.state);
            let (next, _) = step_cell_state_with_bands(
                prev,
                coord,
                dist,
                priority,
                step_idx,
                &bands,
                CellStepBudget::None,
            );
            rec.state = next;

            let wants_detail = !bands.hlod_enabled || dist <= bands.detail_load_radius;
            match &rec.state {
                CellState::QueuedLoad { priority: p } => {
                    self.load_scratch.push(LoadCandidate {
                        coord,
                        priority: *p,
                    });
                }
                CellState::HlodProxy { .. } if wants_detail => {
                    self.load_scratch.push(LoadCandidate { coord, priority });
                }
                CellState::Unloading => {
                    self.unload_scratch.push(UnloadCandidate {
                        coord,
                        is_unloading: true,
                        dist,
                    });
                }
                CellState::Loaded { .. }
                    if bands.hlod_enabled && dist > bands.detail_demote_radius =>
                {
                    self.unload_scratch.push(UnloadCandidate {
                        coord,
                        is_unloading: false,
                        dist,
                    });
                }
                _ => {}
            }
        }

        // Deterministic priority ordering: highest priority first, tie-broken by `CellCoord`.
        self.load_scratch.sort_by(|a, b| {
            b.priority
                .total_cmp(&a.priority)
                .then_with(|| a.coord.cmp(&b.coord))
        });

        // Deterministic unload/demote ordering: full unloads before HLOD demotions, farthest first,
        // tie-broken by `CellCoord`.
        self.unload_scratch.sort_by(|a, b| {
            match (a.is_unloading, b.is_unloading) {
                (true, false) => Ordering::Less,
                (false, true) => Ordering::Greater,
                _ => Ordering::Equal,
            }
            .then_with(|| b.dist.total_cmp(&a.dist))
            .then_with(|| a.coord.cmp(&b.coord))
        });

        let load_count = self.load_scratch.len().min(self.config.max_loads_per_step);
        let unload_count = self
            .unload_scratch
            .len()
            .min(self.config.max_unloads_per_step);
        let total_emitting = load_count + unload_count;
        let mut transitions = if total_emitting > 0 {
            Vec::with_capacity(total_emitting)
        } else {
            Vec::new()
        };

        // Phase 2A: Execute budgeted outgoing unloads & detail->HLOD demotions first so memory
        // footprint drops before new cells stream in.
        for i in 0..unload_count {
            let cand = self.unload_scratch[i];
            if let Some(rec) = self.cells.get_mut(&cand.coord) {
                match &mut rec.state {
                    CellState::Loaded { detail_nodes, .. } => {
                        self.retired_nodes.append(detail_nodes);
                    }
                    CellState::Unloading => {
                        self.retired_nodes.append(&mut rec.pending_teardown_nodes);
                    }
                    _ => {}
                }
                let prev = std::mem::take(&mut rec.state);
                let (next, emitted) = step_cell_state_with_bands(
                    prev,
                    cand.coord,
                    rec.cached_dist,
                    rec.cached_priority,
                    step_idx,
                    &bands,
                    CellStepBudget::AllowUnload,
                );
                rec.state = next;
                if let Some(t) = emitted {
                    transitions.push(t);
                }
            }
        }

        // Phase 2B: Execute budgeted incoming loads & HLOD->detail promotions.
        for i in 0..load_count {
            let cand = self.load_scratch[i];
            if let Some(rec) = self.cells.get_mut(&cand.coord) {
                if let CellState::HlodProxy { proxy_node } = &mut rec.state
                    && let Some(old_proxy) = proxy_node.take()
                {
                    self.retired_nodes.push(old_proxy);
                }
                let prev = std::mem::take(&mut rec.state);
                let (next, emitted) = step_cell_state_with_bands(
                    prev,
                    cand.coord,
                    rec.cached_dist,
                    rec.cached_priority,
                    step_idx,
                    &bands,
                    CellStepBudget::AllowLoad,
                );
                rec.state = next;
                if let Some(t) = emitted {
                    transitions.push(t);
                }
            }
        }

        // Phase 3: Recompute deterministic O(N) partition stats & settled flag.
        let mut loaded_detail = 0_usize;
        let mut hlod_proxies = 0_usize;
        let mut unloaded = 0_usize;
        let mut pending_loads = 0_usize;
        let mut pending_unloads = 0_usize;
        for rec in self.cells.values() {
            match rec.state {
                CellState::Unloaded => unloaded += 1,
                CellState::QueuedLoad { .. } => pending_loads += 1,
                CellState::Loaded { .. } => loaded_detail += 1,
                CellState::HlodProxy { .. } => hlod_proxies += 1,
                CellState::Unloading => pending_unloads += 1,
            }
        }

        let remaining_loads = self.load_scratch.len() > load_count;
        let remaining_unloads = self.unload_scratch.len() > unload_count;
        self.settled =
            pending_loads == 0 && pending_unloads == 0 && !remaining_loads && !remaining_unloads;

        self.stats = WorldPartitionStats {
            total_cells: self.cells.len(),
            loaded_detail,
            hlod_proxies,
            unloaded,
            pending_loads,
            transitions_this_step: transitions.len(),
        };

        transitions
    }

    /// Steps the partition for `(observer_pos, observer_forward)` and automatically synchronizes
    /// `scene`: removing displaced detail/HLOD nodes via [`Scene::remove_node`] and invoking
    /// `spawn_detail` / `spawn_hlod` to populate newly transitioned cells.
    pub fn step_scene<FDetail, FHlod>(
        &mut self,
        scene: &mut Scene,
        observer_pos: DVec3,
        observer_forward: Vec3,
        mut spawn_detail: FDetail,
        mut spawn_hlod: FHlod,
    ) -> Vec<CellTransition>
    where
        FDetail: FnMut(&mut Scene, CellCoord, &CellAssetRef, WorldOrigin) -> Vec<NodeId>,
        FHlod: FnMut(&mut Scene, CellCoord, &CellAssetRef, WorldOrigin) -> Option<NodeId>,
    {
        let transitions = self.step(observer_pos, observer_forward);
        let _ = self.reap_retired_nodes(scene);
        let cell_size = self.config.cell_size;

        for &transition in &transitions {
            match transition {
                CellTransition::LoadDetail(coord) => {
                    let Some(asset) = self.cells.get(&coord).map(|r| r.asset.clone()) else {
                        continue;
                    };
                    let origin = coord.world_origin(cell_size);
                    let nodes = spawn_detail(scene, coord, &asset, origin);
                    let _ = self.bind_detail_nodes(coord, nodes);
                }
                CellTransition::SwapToHlod(coord) => {
                    let Some(asset) = self.cells.get(&coord).map(|r| r.asset.clone()) else {
                        continue;
                    };
                    let origin = coord.world_origin(cell_size);
                    let proxy = spawn_hlod(scene, coord, &asset, origin);
                    let _ = self.bind_hlod_proxy(coord, proxy);
                }
                CellTransition::Unload(_) => {}
            }
        }
        transitions
    }
}
