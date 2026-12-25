//! # relic-character
//!
//! Paper-backed, deterministic, GPU- and UI-free procedural character & creature synthesis,
//! Dual Surface Nets iso-surface extraction, Geodesic Voxel Binding skinning weights, and
//! morphology-agnostic procedural locomotion for [Relic](https://github.com/protocol-works/relic):
//!
//! * [`sdf`] — Skeleton-driven implicit Signed Distance Field sculpting primitives
//!   ([`SdfPrimitive`], [`Loft`]) with Bloomenthal & Shoemake polynomial smooth-min and Gourmel et
//!   al. (SIGGRAPH 2013) gradient-controlled blend attenuation.
//! * [`surface_nets`] — Watertight Dual Surface Nets mesh extractor with volume-preserving Taubin
//!   `(λ, μ)` smoothing, iso-surface projection, and analytical SDF gradient normals (`<= 65,535`
//!   vertices).
//! * [`skin_weights`] — Automatic Geodesic Voxel Binding (Baran & Popović *Pinocchio* 2007;
//!   Dionne & de Lasa 2013) propagating exact Top-4 Distinct-Source geodesic distances strictly
//!   through interior (`sdf <= 0`) voxels so narrow inner-thigh, armpit, or multi-leg gaps never
//!   bleed weights across air.
//! * [`humanoid`] — Parametric adults ([`HumanoidBodyParams`], [`build_humanoid`]) with a sculpted
//!   face, hands and feet, eyes that turn, hair ([`HairStyle`]) and clothes ([`Outfit`]) on a
//!   [`relic_anim::HumanoidRig`] with clavicles, fingers and toes.
//! * [`creature`] — Feature-driven non-human creature builder ([`CreatureBlueprint`],
//!   [`build_creature`]) with presets for [`CreatureBlueprint::quadruped_hound`],
//!   [`CreatureBlueprint::hexapod_stalker`], and [`CreatureBlueprint::horned_biped`] (`1..=4` leg
//!   pairs).
//! * [`locomotion`] — Morphology-agnostic [`CreatureAnimator`] driving humanoids, bipeds,
//!   quadrupeds, hexapods, and arachnids over uneven `ground_height(x, z)` terrain with phase
//!   oscillators, Center-of-Mass (CoM) body leveling, Two-Bone IK, Look-At IK, and tail
//!   [`relic_anim::SpringBoneChain`] dynamics.
//!
//! ```
//! use glam::Vec3;
//! use relic_character::{CreatureAnimator, CreatureBlueprint, build_creature};
//!
//! let hound = build_creature(&CreatureBlueprint::quadruped_hound().with_voxel_size(0.035));
//! assert!(!hound.body_mesh.base_mesh.is_empty());
//! assert_eq!(hound.limbs.len(), 4);
//!
//! let mut animator = CreatureAnimator::new(&hound);
//! animator.set_transform(Vec3::new(0.0, 0.0, 0.0), 0.0);
//! animator.step(1.0 / 60.0, 1.8, |x, z| 0.08 * (x * 0.5).sin() * (z * 0.5).cos());
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(clippy::expect_used, clippy::panic)]

pub mod character;
pub mod creature;
pub mod humanoid;
pub mod locomotion;
mod parallel;
pub mod sdf;
pub mod skin_weights;
pub mod surface_nets;

pub use character::{
    CharacterSceneInstance, CreatureMaterialPreset, GeneratedCharacter, LimbChain, SurfaceMaps,
};
pub use creature::{CreatureBlueprint, build_creature};
pub use humanoid::{
    BottomStyle, Footwear, HairStyle, HumanoidBodyParams, HumanoidBuildTimings, Outfit, TopStyle,
    build_humanoid, build_humanoid_timed,
};
pub use locomotion::CreatureAnimator;
pub use sdf::{
    DetailRegion, Loft, LoftSection, Relief, SdfBlendOp, SdfEntry, SdfField, SdfGrid, SdfPrimitive,
    Stroke, StrokePoint, smax_poly, smin_gradient_controlled, smin_poly,
};
pub use skin_weights::{
    BoneSegment, GeodesicBindConfig, SkinBinding, compute_geodesic_skin_weights,
    smooth_skin_weights,
};
pub use surface_nets::{
    ExtractedSurface, SurfaceNetsConfig, extract_graded_surface_nets,
    extract_graded_surface_nets_within, extract_surface_nets,
};
