//! Explicit [`CellState`] state machine, [`CellTransition`] events, [`WorldPartitionStats`],
//! and pure deterministic transition functions ([`compute_cell_priority`], [`step_cell_state`]).

use glam::{DVec2, DVec3, Vec3};

use super::config::{CellCoord, ResolvedBands, WorldPartitionConfig};
use crate::scene::NodeId;

/// Lifecycle state of a single spatial cell inside a [`super::WorldPartition`].
///
/// Modeled as an explicit state machine whose variants carry only phase-valid data and are
/// stepped solely through [`step_cell_state`].
#[derive(Clone, Debug, Default, PartialEq)]
pub enum CellState {
    /// Cell lies outside the active streaming horizon and owns no scene nodes.
    #[default]
    Unloaded,
    /// Cell has entered `load_radius` and is waiting for a per-frame `max_loads_per_step` budget
    /// slot, ordered by `priority` (higher values load first).
    QueuedLoad {
        /// Deterministic load urgency score (`> 1.0` for detail-band cells, `(0.0, 1.0]` for
        /// HLOD-band cells, modulated by proximity and `camera_cone_bias`).
        priority: f32,
    },
    /// Full-detail cell geometry is resident in the scene.
    Loaded {
        /// Scene graph node handles spawned for this cell's full-detail representation.
        detail_nodes: Vec<NodeId>,
        /// Monotonic partition step counter at which this cell was last inside the detail radius.
        last_touched: u64,
    },
    /// Mid-range simplified Hierarchical Level-of-Detail (HLOD) proxy is resident in place of full
    /// detail geometry.
    HlodProxy {
        /// Optional scene graph handle for the cell's simplified HLOD proxy silhouette.
        proxy_node: Option<NodeId>,
    },
    /// Cell has moved beyond `unload_radius` and is queued to finish tearing down within
    /// `max_unloads_per_step`.
    Unloading,
}

impl CellState {
    /// Returns `true` when this cell is [`Self::Unloaded`].
    #[inline]
    #[must_use]
    pub const fn is_unloaded(&self) -> bool {
        matches!(self, Self::Unloaded)
    }

    /// Returns `true` when this cell is [`Self::QueuedLoad`].
    #[inline]
    #[must_use]
    pub const fn is_queued_load(&self) -> bool {
        matches!(self, Self::QueuedLoad { .. })
    }

    /// Returns `true` when this cell is [`Self::Loaded`].
    #[inline]
    #[must_use]
    pub const fn is_loaded_detail(&self) -> bool {
        matches!(self, Self::Loaded { .. })
    }

    /// Returns `true` when this cell is [`Self::HlodProxy`].
    #[inline]
    #[must_use]
    pub const fn is_hlod_proxy(&self) -> bool {
        matches!(self, Self::HlodProxy { .. })
    }

    /// Returns `true` when this cell is [`Self::Unloading`].
    #[inline]
    #[must_use]
    pub const fn is_unloading(&self) -> bool {
        matches!(self, Self::Unloading)
    }

    /// Queued load priority if currently in [`Self::QueuedLoad`].
    #[inline]
    #[must_use]
    pub const fn queued_priority(&self) -> Option<f32> {
        match *self {
            Self::QueuedLoad { priority } => Some(priority),
            _ => None,
        }
    }
}

/// Actionable cell streaming transition emitted by [`super::WorldPartition::step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CellTransition {
    /// Spawn or promote `coord` to its full-detail representation ([`CellState::Loaded`]).
    LoadDetail(CellCoord),
    /// Spawn or demote `coord` to its simplified HLOD proxy ([`CellState::HlodProxy`]).
    SwapToHlod(CellCoord),
    /// Tear down all resident scene nodes for `coord` ([`CellState::Unloaded`]).
    Unload(CellCoord),
}

impl CellTransition {
    /// Target [`CellCoord`] affected by this transition.
    #[inline]
    #[must_use]
    pub const fn coord(self) -> CellCoord {
        match self {
            Self::LoadDetail(c) | Self::SwapToHlod(c) | Self::Unload(c) => c,
        }
    }
}

/// Per-cell budget authorization passed to [`step_cell_state`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CellStepBudget {
    /// Queueing / steady-state pass only; consumes neither load nor unload budget.
    #[default]
    None,
    /// Grants one incoming load or HLOD-to-detail promotion slot from `max_loads_per_step`.
    AllowLoad,
    /// Grants one outgoing unload or detail-to-HLOD demotion slot from `max_unloads_per_step`.
    AllowUnload,
}

/// Telemetry counters describing the current state of a [`super::WorldPartition`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorldPartitionStats {
    /// Total registered cells managed by the partition.
    pub total_cells: usize,
    /// Cells currently resident at full detail ([`CellState::Loaded`]).
    pub loaded_detail: usize,
    /// Cells currently represented by simplified HLOD proxies ([`CellState::HlodProxy`]).
    pub hlod_proxies: usize,
    /// Cells currently completely unloaded ([`CellState::Unloaded`]).
    pub unloaded: usize,
    /// Cells currently queued waiting for load budget ([`CellState::QueuedLoad`]).
    pub pending_loads: usize,
    /// Number of [`CellTransition`]s emitted during the most recent `step`.
    pub transitions_this_step: usize,
}

#[inline]
pub(super) fn normalize_forward_xz(observer_forward: Vec3) -> DVec2 {
    if !observer_forward.x.is_finite() || !observer_forward.z.is_finite() {
        return DVec2::ZERO;
    }
    let v = DVec2::new(f64::from(observer_forward.x), f64::from(observer_forward.z));
    let len_sq = v.length_squared();
    if len_sq > 1.0e-12 {
        v / len_sq.sqrt()
    } else {
        DVec2::ZERO
    }
}

#[inline]
pub(super) fn compute_priority_from_bands(
    cell_center: DVec3,
    observer_pos: DVec3,
    forward_xz: DVec2,
    bands: &ResolvedBands,
) -> (f64, f32) {
    if !observer_pos.x.is_finite() || !observer_pos.z.is_finite() {
        return (f64::INFINITY, 0.0);
    }
    let dx = cell_center.x - observer_pos.x;
    let dz = cell_center.z - observer_pos.z;
    let dist = dx.hypot(dz);

    let cos_theta = if dist > 1.0e-6 && forward_xz != DVec2::ZERO {
        ((dx * forward_xz.x + dz * forward_xz.y) / dist).clamp(-1.0, 1.0)
    } else if dist <= 1.0e-6 {
        1.0
    } else {
        0.0
    };

    // Modulate effective distance by up to ±45% per unit of `camera_cone_bias` so cells inside the
    // forward view frustum rank ahead of equidistant or slightly nearer cells behind the camera.
    let cone_factor = (1.0 - f64::from(bands.camera_cone_bias) * 0.45 * cos_theta).max(0.08);
    let effective_dist = dist * cone_factor;
    let base_score = (1.0 / (1.0 + effective_dist / bands.cell_size)) as f32;
    let wants_detail = !bands.hlod_enabled || dist <= bands.detail_load_radius;
    let priority = if wants_detail {
        1.0 + base_score
    } else {
        base_score
    };
    (dist, priority)
}

/// Computes the deterministic load priority score for `coord` observed from `observer_pos` looking
/// along `observer_forward`.
///
/// Higher values denote higher load urgency: cells within the full-detail band score in
/// `(1.0, 2.0]`, cells in the HLOD proxy band score in `(0.0, 1.0]`, and cells aligned with
/// `observer_forward` receive a smooth proximity boost controlled by
/// [`WorldPartitionConfig::camera_cone_bias`].
#[must_use]
pub fn compute_cell_priority(
    coord: CellCoord,
    observer_pos: DVec3,
    observer_forward: Vec3,
    config: &WorldPartitionConfig,
) -> f32 {
    let bands = config.resolved_bands();
    let center = coord.world_center(bands.cell_size);
    let fwd_xz = normalize_forward_xz(observer_forward);
    compute_priority_from_bands(center, observer_pos, fwd_xz, &bands).1
}

pub(super) fn step_cell_state_with_bands(
    state: CellState,
    coord: CellCoord,
    distance_xz: f64,
    priority: f32,
    step_index: u64,
    bands: &ResolvedBands,
    budget: CellStepBudget,
) -> (CellState, Option<CellTransition>) {
    let dist = if distance_xz.is_finite() {
        distance_xz.max(0.0)
    } else {
        f64::INFINITY
    };
    let safe_priority = if priority.is_finite() {
        priority.max(0.0)
    } else {
        0.0
    };
    let wants_detail = !bands.hlod_enabled || dist <= bands.detail_load_radius;

    match state {
        CellState::Unloaded => {
            if dist <= bands.load_radius {
                if budget == CellStepBudget::AllowLoad {
                    if wants_detail {
                        (
                            CellState::Loaded {
                                detail_nodes: Vec::new(),
                                last_touched: step_index,
                            },
                            Some(CellTransition::LoadDetail(coord)),
                        )
                    } else {
                        (
                            CellState::HlodProxy { proxy_node: None },
                            Some(CellTransition::SwapToHlod(coord)),
                        )
                    }
                } else {
                    (
                        CellState::QueuedLoad {
                            priority: safe_priority,
                        },
                        None,
                    )
                }
            } else {
                (CellState::Unloaded, None)
            }
        }
        CellState::QueuedLoad { .. } => {
            if dist > bands.unload_radius {
                (CellState::Unloaded, None)
            } else if budget == CellStepBudget::AllowLoad {
                if wants_detail {
                    (
                        CellState::Loaded {
                            detail_nodes: Vec::new(),
                            last_touched: step_index,
                        },
                        Some(CellTransition::LoadDetail(coord)),
                    )
                } else {
                    (
                        CellState::HlodProxy { proxy_node: None },
                        Some(CellTransition::SwapToHlod(coord)),
                    )
                }
            } else {
                (
                    CellState::QueuedLoad {
                        priority: safe_priority,
                    },
                    None,
                )
            }
        }
        CellState::Loaded {
            detail_nodes,
            last_touched,
        } => {
            if dist > bands.unload_radius {
                if budget == CellStepBudget::AllowUnload {
                    (CellState::Unloaded, Some(CellTransition::Unload(coord)))
                } else {
                    (CellState::Unloading, None)
                }
            } else if bands.hlod_enabled && dist > bands.detail_demote_radius {
                if budget == CellStepBudget::AllowUnload {
                    (
                        CellState::HlodProxy { proxy_node: None },
                        Some(CellTransition::SwapToHlod(coord)),
                    )
                } else {
                    (
                        CellState::Loaded {
                            detail_nodes,
                            last_touched,
                        },
                        None,
                    )
                }
            } else {
                let touched = if wants_detail {
                    step_index
                } else {
                    last_touched
                };
                (
                    CellState::Loaded {
                        detail_nodes,
                        last_touched: touched,
                    },
                    None,
                )
            }
        }
        CellState::HlodProxy { proxy_node } => {
            if dist > bands.unload_radius {
                if budget == CellStepBudget::AllowUnload {
                    (CellState::Unloaded, Some(CellTransition::Unload(coord)))
                } else {
                    (CellState::Unloading, None)
                }
            } else if wants_detail {
                if budget == CellStepBudget::AllowLoad {
                    (
                        CellState::Loaded {
                            detail_nodes: Vec::new(),
                            last_touched: step_index,
                        },
                        Some(CellTransition::LoadDetail(coord)),
                    )
                } else {
                    (CellState::HlodProxy { proxy_node }, None)
                }
            } else {
                (CellState::HlodProxy { proxy_node }, None)
            }
        }
        CellState::Unloading => {
            if budget == CellStepBudget::AllowUnload {
                (CellState::Unloaded, Some(CellTransition::Unload(coord)))
            } else {
                (CellState::Unloading, None)
            }
        }
    }
}

/// Pure deterministic transition function stepping a single cell's [`CellState`] from its
/// horizontal `distance_xz` to the observer, computed load `priority`, monotonic `step_index`,
/// `config`, and per-frame `budget` slot authorization.
#[must_use]
pub fn step_cell_state(
    state: CellState,
    coord: CellCoord,
    distance_xz: f64,
    priority: f32,
    step_index: u64,
    config: &WorldPartitionConfig,
    budget: CellStepBudget,
) -> (CellState, Option<CellTransition>) {
    let bands = config.resolved_bands();
    step_cell_state_with_bands(
        state,
        coord,
        distance_xz,
        priority,
        step_index,
        &bands,
        budget,
    )
}
