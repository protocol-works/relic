//! # relic-example-scenes
//!
//! Shared GPU- and UI-free 3D showcase scenes, exact raycast inspector state, deterministic
//! `dt` simulation stepping, and `0..=128` light / `0..=250_000` GPU particle stress-test
//! controllers reused across `examples/hero`, `examples/demo`, and `examples/rune-embed`.
//!
//! * [`sculpture`] — Poster-accurate 492-ingot 3D beveled liquid-gold **`RELIC`** sculpture with
//!   hover glint, 24-cube click-to-shatter blast, elastic neighbor shockwaves, `4.6s` auto-rebuild,
//!   and static `--pulse` hero blast.
//! * [`materials`] — 6-sphere Cook-Torrance GGX PBR Materials Studio with click-to-focus camera
//!   presets and live `metallic` / `roughness` / `rim` / `emissive` / albedo-tint authoring.
//! * [`tier1_lab`] — Unified 1:1 Tier 1 Lab composition with exact triangle raycast inspector
//!   ([`LabPickInfo`]) and live `#lights` (`0..=128`) & `#particles` (`0..=250_000`) stress engine.
//! * [`tier2_lab`] — Unified 1:1 Tier 2 Lab composition with animated glTF/GLB skeletal rig,
//!   Wavefront OBJ+MTL crystal, morph-target sculpture, HDR neon emitters, 3-tier LOD colonnade,
//!   outer culling ring, and 6,144-triangle SAH BVH torus.
//! * [`perf`] — [`SceneKind`], [`CameraPreset`], 60-frame rolling [`FrameStats`],
//!   [`RenderStatsSnapshot`], and [`PerfSnapshot`].

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod materials;
pub mod perf;
pub mod sculpture;
pub mod tier1_lab;
pub mod tier2_lab;

pub use materials::{
    ALBEDO_TINTS, MATERIALS_BG_HEX, MaterialSwatch, MaterialsStudio, PbrParam, SwatchSpec,
    signature_swatch_specs,
};
pub use perf::{
    CameraPreset, FRAME_HISTORY_LEN, FrameStats, PerfSnapshot, RenderStatsSnapshot, SceneKind,
    format_compact_u64, format_particle_count, geometry_triangle_count,
};
pub use sculpture::{
    AUTO_REBUILD_AFTER, DEPTH_LAYERS, GoldTile, LETTER_GAP_COLS, POSTER_GLYPHS,
    REBUILD_FLIGHT_SECS, REBUILD_SWEEP_SECS, RELIC_BG_HEX, RELIC_CELL, RelicSculpture,
    SHATTER_BITE, TILE_FILL, liquid_gold_cube_geometry,
};
pub use tier1_lab::{
    DEFAULT_LAB_LIGHTS, DEFAULT_LAB_PARTICLES, LAB_TORUS_RADIUS, LAB_TORUS_TUBE, LabPickInfo,
    LabToggle, MAX_LAB_LIGHTS, MAX_LAB_PARTICLES, PARTICLE_STEP_LADDER, TIER1_BG_HEX, Tier1Lab,
    particles_from_slider_frac, slider_frac_from_particles, step_light_count, step_particle_count,
};
pub use tier2_lab::{
    DEFAULT_TIER2_EXPOSURE, MAX_TIER2_EXPOSURE, MIN_TIER2_EXPOSURE, TIER2_BG_HEX, TIER2_CLIP_NAMES,
    Tier2Lab,
};
