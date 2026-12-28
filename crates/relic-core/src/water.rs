//! Water surfaces ([`Water`]): a rectangle of rippling water that reflects the scene or the
//! sky, shows the ground under it through its body colour, and fades out along its shoreline.
//!
//! A [`Water`] is placed like a [`crate::Reflector`]: a rectangle on its local `XZ` plane facing
//! `+Y`. Its look is a [`WaterSurface`], whose ripples are two scrolling [`WaveLayer`]s of a
//! normal map. A river follows a [`WaterCourse`] instead of the rectangle. Nothing here reads a
//! clock: the ripples are a function of [`crate::Scene::time`].

use std::f32::consts::TAU;
use std::sync::Arc;

use glam::{Vec2, Vec3};

use crate::color::{hex_rgb, srgb_to_linear};
use crate::math::hash;
use crate::raycast::Aabb;
use crate::scene::{NodeId, Transform};
use crate::texture::{Texture2D, TextureId};

/// One layer of ripples: a normal map repeated every [`Self::wavelength`] world units that
/// travels along [`Self::direction`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaveLayer {
    /// Direction of travel on the water's local `XZ` plane (`x` along local `X`, `y` along
    /// local `Z`). It need not be normalized; zero leaves the layer standing.
    pub direction: Vec2,
    /// World units after which the ripple pattern repeats (`> 0.0`). Larger is a calmer swell.
    pub wavelength: f32,
    /// World units per second the pattern travels along [`Self::direction`].
    pub speed: f32,
    /// How steep the layer's ripples are (`0.0` = flat, `1.0` = as authored in the normal map).
    pub strength: f32,
}

impl WaveLayer {
    /// A layer travelling along `direction` at `speed` world units per second, repeating every
    /// `wavelength` world units, at full strength.
    pub fn new(direction: Vec2, wavelength: f32, speed: f32) -> Self {
        Self {
            direction,
            wavelength: wavelength.max(MIN_WAVELENGTH),
            speed,
            strength: 1.0,
        }
    }

    /// Sets how steep the layer's ripples are (`>= 0.0`).
    #[must_use]
    pub fn with_strength(mut self, strength: f32) -> Self {
        self.strength = strength.max(0.0);
        self
    }

    /// Offset of the layer's pattern at `time` seconds, in repeats of the pattern and wrapped
    /// into `0.0..1.0` per axis, for a surface that also drifts with `flow` (world units per
    /// second on the local `XZ` plane).
    ///
    /// It is a function of `time` alone, so two frames at the same time show the same water,
    /// and it is computed in `f64` so that the ripples stay smooth after hours of running.
    pub fn offset_at(&self, time: f32, flow: Vec2) -> Vec2 {
        let velocity = self.direction.normalize_or_zero() * self.speed + flow;
        let wavelength = f64::from(self.wavelength.max(MIN_WAVELENGTH));
        let wrap = |v: f32| {
            let turns = f64::from(v) * f64::from(time) / wavelength;
            if turns.is_finite() {
                turns.rem_euclid(1.0) as f32
            } else {
                0.0
            }
        };
        Vec2::new(wrap(velocity.x), wrap(velocity.y))
    }
}

/// Shortest accepted ripple wavelength in world units.
const MIN_WAVELENGTH: f32 = 1e-3;

/// Share of its history that temporal anti-aliasing drops on water unless told otherwise (see
/// [`WaterSurface::taa_reactivity`]).
pub const DEFAULT_TAA_REACTIVITY: f32 = 0.88;

/// Default per-step energy retention factor for the 2D shallow-water ripple simulation.
#[cfg(feature = "water-ripples")]
pub const DEFAULT_RIPPLE_DAMPING: f32 = 0.985;

/// A localized splash or droplet impulse injected into a [`WaterSurface`]'s 2D shallow-water
/// ripple simulation (opt-in `water-ripples` feature).
#[cfg(feature = "water-ripples")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterRippleImpulse {
    /// World-space `(x, z)` center of the ripple impulse on the water plane.
    pub world_xz: [f32; 2],
    /// Gaussian impulse footprint radius in world units (`> 0.0`).
    pub radius: f32,
    /// Signed impulse amplitude (positive lifts a crest, negative depresses a droplet).
    pub strength: f32,
}

#[cfg(feature = "water-ripples")]
impl WaterRippleImpulse {
    /// Creates a ripple impulse at `world_xz` with `radius` (clamped `>= 1e-3`) and `strength`.
    pub fn new(world_xz: [f32; 2], radius: f32, strength: f32) -> Self {
        Self {
            world_xz: [
                if world_xz[0].is_finite() {
                    world_xz[0]
                } else {
                    0.0
                },
                if world_xz[1].is_finite() {
                    world_xz[1]
                } else {
                    0.0
                },
            ],
            radius: if radius.is_finite() {
                radius.max(1e-3)
            } else {
                0.25
            },
            strength: if strength.is_finite() { strength } else { 0.0 },
        }
    }
}

/// How a [`Water`] looks: its ripples, what it reflects, and the colour of its body.
///
/// Seen from a low angle the surface reflects; looking down into it shows the ground below,
/// tinted and then replaced by the water's own colour as the water gets deeper.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterSurface {
    /// The two ripple layers. Their normals are added, so layers of different wavelength and
    /// direction never line up into a visible repeat.
    pub layers: [WaveLayer; 2],
    /// Drift of both layers in world units per second on the local `XZ` plane: the current of
    /// a river or a stream (default zero, still water).
    pub flow: Vec2,
    /// Seconds at which the water stands, instead of [`crate::Scene::time`] (`None`, the default).
    /// Water that is given the same time in every frame stands still, and runs backwards when that
    /// time does.
    pub clock: Option<f32>,
    /// Whether refractive meshes show this water behind them (default `false`). They refract the
    /// opaque scene alone otherwise, and a drop over a pool shows its dry bed. It costs a second
    /// copy of the picture in frames that have both in view; mirrored and stereo views do without.
    pub behind_glass: bool,
    /// How much of its history temporal anti-aliasing drops on this water while something moves
    /// (`0.0..=1.0`, default [`DEFAULT_TAA_REACTIVITY`]). `1.0` shows every frame alone: ripples
    /// never smear, and thin edges and glitter flicker. `0.0` averages the water like solid ground,
    /// which keeps a calm sea, its horizon and what is mirrored in it steady, and blurs lively
    /// ripples.
    pub taa_reactivity: f32,
    /// How far the ripples bend what the water reflects and what is seen through it: the
    /// distance in world units at which reflected things are taken to stand, and the deepest
    /// water whose bed the ripples still shift (`0.0` = a flat mirror with a rippled highlight).
    pub distortion: f32,
    /// Normal map of the ripples (tangent space, `srgb = false`, repeating). `None` uses the
    /// built-in [`ripple_normal_map`].
    pub normal_map: Option<TextureId>,
    /// **Linear** RGB tint of shallow water: what is seen through the water is multiplied
    /// towards it with depth.
    pub shallow_color: [f32; 3],
    /// **Linear** RGB colour of deep water, lit by the scene's sun and ambient light.
    pub deep_color: [f32; 3],
    /// World units of water one can see through: light travelling that far through the water
    /// has faded to about a third (`> 0.0`).
    pub clarity: f32,
    /// Depth in world units over which the water fades in from its shoreline (`0.0` = a hard
    /// waterline).
    pub shore_softness: f32,
    /// Reflectance looking straight down (`0.0..=1.0`); it rises to `1.0` at grazing angles.
    /// Water is about `0.02`.
    pub reflectivity: f32,
    /// Roughness of the surface (`0.0..=1.0`): the size of the sun's glitter and the blur of a
    /// reflected environment map.
    pub roughness: f32,
    /// Whether the water reflects the scene itself, drawn once more from the mirrored camera
    /// like a [`crate::Reflector`]. Without it the water reflects the scene's environment map,
    /// or its background colour, which costs no extra view. The renderer draws a few such views
    /// per frame (`relic_render::MAX_WATER_REFLECTIONS`); further waters reflect the environment.
    pub planar_reflection: bool,
    /// Resolution of the planar reflection relative to the main view (`0.05..=1.0`).
    pub resolution_scale: f32,
    /// Distance the clip plane of the planar reflection is pushed below the surface, hiding
    /// seams where geometry meets the water.
    pub clip_bias: f32,
    /// Optional maximum distance from the mirrored camera beyond which meshes are culled from the
    /// planar reflection pass (`None` = unlimited, default `None`).
    pub max_draw_distance: Option<f32>,
    /// Optional `(position_eps, angle_rad_eps)` motion threshold for reusing the last rendered
    /// planar reflection texture when the mirrored camera moved less than the threshold and the
    /// reflected scene is unchanged (`None` = always redraw, default `None`).
    pub cache_motion_threshold: Option<(f32, f32)>,
    /// Minimum number of frames between planar reflection redraws while moving (`1` = every frame,
    /// default `1`; `2` = redraw every 2nd frame unless a camera cut or plane/target change
    /// forces an immediate redraw).
    pub redraw_interval: u32,
    /// Intensity of animated dual-layer underwater Voronoi/wave caustics (`0.0` = disabled,
    /// default `0.0`; see [`Self::with_caustics`]).
    #[cfg(feature = "water-caustics")]
    pub caustics: f32,
    /// Intensity of animated shoreline contact foam where shallow water meets submerged geometry
    /// (`0.0` = disabled, default `0.0`; see [`Self::with_shoreline_foam`]).
    #[cfg(feature = "water-caustics")]
    pub shoreline_foam: f32,
    /// Whether this surface runs the interactive 2D shallow-water ripple simulation (`false` by
    /// default; see [`Self::with_ripples_sim`]).
    #[cfg(feature = "water-ripples")]
    pub ripples_sim: bool,
    /// Per-step energy retention factor of the 2D shallow-water ripple simulation in `0.80..=0.999`
    /// (default [`DEFAULT_RIPPLE_DAMPING`]; higher values let rings travel farther).
    #[cfg(feature = "water-ripples")]
    pub ripple_damping: f32,
}

impl Default for WaterSurface {
    fn default() -> Self {
        Self::lake()
    }
}

impl WaterSurface {
    /// Still water under a light breeze: two slow layers crossing each other, a clear blue-green
    /// body, a soft shoreline and no planar reflection.
    pub fn lake() -> Self {
        Self {
            layers: [
                WaveLayer::new(Vec2::new(1.0, 0.35), 6.0, 0.35),
                WaveLayer::new(Vec2::new(-0.45, 1.0), 2.6, 0.22).with_strength(0.7),
            ],
            flow: Vec2::ZERO,
            clock: None,
            behind_glass: false,
            taa_reactivity: DEFAULT_TAA_REACTIVITY,
            distortion: 1.0,
            normal_map: None,
            shallow_color: srgb_to_linear(hex_rgb(0x7fd6c8)),
            deep_color: srgb_to_linear(hex_rgb(0x0b3a4a)),
            clarity: 3.0,
            shore_softness: 0.15,
            reflectivity: 0.02,
            roughness: 0.12,
            planar_reflection: false,
            resolution_scale: 0.5,
            clip_bias: 0.003,
            max_draw_distance: None,
            cache_motion_threshold: None,
            redraw_interval: 1,
            #[cfg(feature = "water-caustics")]
            caustics: 0.0,
            #[cfg(feature = "water-caustics")]
            shoreline_foam: 0.0,
            #[cfg(feature = "water-ripples")]
            ripples_sim: false,
            #[cfg(feature = "water-ripples")]
            ripple_damping: DEFAULT_RIPPLE_DAMPING,
        }
    }

    /// Running water: [`Self::lake`] with shorter, livelier ripples carried along `flow` (world
    /// units per second on the local `XZ` plane).
    pub fn stream(flow: Vec2) -> Self {
        let along = flow.normalize_or(Vec2::X);
        let across = along.perp();
        Self {
            layers: [
                WaveLayer::new(along + across * 0.3, 2.2, 0.3),
                WaveLayer::new(along - across * 0.5, 0.9, 0.2).with_strength(0.8),
            ],
            distortion: 0.6,
            clarity: 1.8,
            roughness: 0.18,
            ..Self::lake().with_flow(flow)
        }
    }

    /// Sets the seconds at which the water stands, instead of [`crate::Scene::time`] (see [`Self::clock`]).
    #[must_use]
    pub fn with_clock(mut self, seconds: f32) -> Self {
        self.clock = Some(seconds);
        self
    }

    /// Sets whether refractive meshes show this water behind them (see [`Self::behind_glass`]).
    #[must_use]
    pub fn with_behind_glass(mut self, behind_glass: bool) -> Self {
        self.behind_glass = behind_glass;
        self
    }

    /// Sets how much of its history temporal anti-aliasing drops on this water (`0.0..=1.0`, see
    /// [`Self::taa_reactivity`]).
    #[must_use]
    pub fn with_taa_reactivity(mut self, reactivity: f32) -> Self {
        self.taa_reactivity = reactivity.clamp(0.0, 1.0);
        self
    }

    /// The seconds this water is drawn at in a scene whose clock says `scene_time`; `0.0` if that is no number.
    pub fn time(&self, scene_time: f32) -> f32 {
        let time = self.clock.unwrap_or(scene_time);
        if time.is_finite() { time } else { 0.0 }
    }

    /// Replaces ripple layer `index` (`0` or `1`; other indices are ignored).
    #[must_use]
    pub fn with_layer(mut self, index: usize, layer: WaveLayer) -> Self {
        if let Some(slot) = self.layers.get_mut(index) {
            *slot = layer;
        }
        self
    }

    /// Sets the current that carries both ripple layers, in world units per second on the
    /// local `XZ` plane.
    #[must_use]
    pub fn with_flow(mut self, flow: Vec2) -> Self {
        self.flow = flow;
        self
    }

    /// Sets how far the ripples bend reflections and refractions (`>= 0.0`, see
    /// [`Self::distortion`]).
    #[must_use]
    pub fn with_distortion(mut self, distortion: f32) -> Self {
        self.distortion = distortion.max(0.0);
        self
    }

    /// Uses `id` as the ripple normal map in place of the built-in one.
    #[must_use]
    pub fn with_normal_map(mut self, id: TextureId) -> Self {
        self.normal_map = Some(id);
        self
    }

    /// Sets the shallow tint and the deep colour from sRGB `0xRRGGBB` literals.
    #[must_use]
    pub fn with_colors_hex(mut self, shallow_hex_srgb: u32, deep_hex_srgb: u32) -> Self {
        self.shallow_color = srgb_to_linear(hex_rgb(shallow_hex_srgb));
        self.deep_color = srgb_to_linear(hex_rgb(deep_hex_srgb));
        self
    }

    /// Sets how many world units of water one can see through (`> 0.0`).
    #[must_use]
    pub fn with_clarity(mut self, clarity: f32) -> Self {
        self.clarity = clarity.max(1e-3);
        self
    }

    /// Sets the depth over which the water fades in from its shoreline (`>= 0.0`).
    #[must_use]
    pub fn with_shore_softness(mut self, depth: f32) -> Self {
        self.shore_softness = depth.max(0.0);
        self
    }

    /// Sets the reflectance looking straight down (`0.0..=1.0`).
    #[must_use]
    pub fn with_reflectivity(mut self, reflectivity: f32) -> Self {
        self.reflectivity = reflectivity.clamp(0.0, 1.0);
        self
    }

    /// Sets the surface roughness (`0.0..=1.0`).
    #[must_use]
    pub fn with_roughness(mut self, roughness: f32) -> Self {
        self.roughness = roughness.clamp(0.0, 1.0);
        self
    }

    /// Reflects the scene itself (`true`) or only its environment (`false`).
    #[must_use]
    pub fn with_planar_reflection(mut self, planar_reflection: bool) -> Self {
        self.planar_reflection = planar_reflection;
        self
    }

    /// Sets the resolution of the planar reflection relative to the main view (`0.05..=1.0`).
    #[must_use]
    pub fn with_resolution_scale(mut self, scale: f32) -> Self {
        self.resolution_scale = scale.clamp(0.05, 1.0);
        self
    }

    /// Sets how far the clip plane of the planar reflection sits below the surface.
    #[must_use]
    pub fn with_clip_bias(mut self, clip_bias: f32) -> Self {
        self.clip_bias = clip_bias;
        self
    }

    /// Limits the planar reflection pass to geometry whose bounding box lies within `distance`
    /// world units of the mirrored camera, culling distant detail to cut reflection draw and
    /// triangle counts. Non-positive or non-finite values disable distance culling (`None`).
    #[must_use]
    pub fn with_max_draw_distance(mut self, distance: f32) -> Self {
        self.max_draw_distance = (distance.is_finite() && distance > 0.0).then_some(distance);
        self
    }

    /// Enables motion-bounded planar reflection caching: reuses the cached reflection texture when
    /// the mirrored camera moves by at most `position_eps` world units and rotates by at most
    /// `angle_rad_eps` radians while the reflected scene is unchanged. Negative or non-finite
    /// values disable motion-bounded caching (`None`, the default).
    #[must_use]
    pub fn with_cache_motion_threshold(mut self, position_eps: f32, angle_rad_eps: f32) -> Self {
        self.cache_motion_threshold = (position_eps.is_finite()
            && position_eps >= 0.0
            && angle_rad_eps.is_finite()
            && angle_rad_eps >= 0.0)
            .then_some((position_eps, angle_rad_eps));
        self
    }

    /// Amortizes planar reflection redraws while moving by redrawing at most once every `frames`
    /// frames (`0` and `1` both mean every frame, the default; `2` redraws every 2nd frame).
    /// Camera cuts, target resizes, and water plane/config changes still force an immediate
    /// redraw.
    #[must_use]
    pub fn with_redraw_interval(mut self, frames: u32) -> Self {
        self.redraw_interval = frames.max(1);
        self
    }

    /// Sets the intensity of animated underwater Voronoi/wave caustics (`>= 0.0`, default `0.0`).
    #[cfg(feature = "water-caustics")]
    #[must_use]
    pub fn with_caustics(mut self, intensity: f32) -> Self {
        self.caustics = if intensity.is_finite() {
            intensity.max(0.0)
        } else {
            0.0
        };
        self
    }

    /// Sets the intensity of animated depth-based shoreline contact foam (`>= 0.0`, default `0.0`).
    #[cfg(feature = "water-caustics")]
    #[must_use]
    pub fn with_shoreline_foam(mut self, intensity: f32) -> Self {
        self.shoreline_foam = if intensity.is_finite() {
            intensity.max(0.0)
        } else {
            0.0
        };
        self
    }

    /// Enables or disables the interactive 2D shallow-water ripple simulation (`false` by default).
    #[cfg(feature = "water-ripples")]
    #[must_use]
    pub fn with_ripples_sim(mut self, enabled: bool) -> Self {
        self.ripples_sim = enabled;
        self
    }

    /// Sets the per-step energy retention factor of the 2D shallow-water ripple simulation
    /// (`0.80..=0.999`, default [`DEFAULT_RIPPLE_DAMPING`]).
    #[cfg(feature = "water-ripples")]
    #[must_use]
    pub fn with_ripple_damping(mut self, damping: f32) -> Self {
        self.ripple_damping = if damping.is_finite() {
            damping.clamp(0.80, 0.999)
        } else {
            DEFAULT_RIPPLE_DAMPING
        };
        self
    }
}

/// One cross-section of a [`WaterCourse`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterSection {
    /// Middle of the water here, in the local space of its node.
    pub middle: Vec3,
    /// From the middle to the right-hand edge, looking downstream: its length is half the width of the water.
    pub right: Vec3,
    /// World units downstream from the start of the course. The ripples are laid out along it, so they neither
    /// break nor stretch where the water bends or falls.
    pub along: f32,
}

/// Water that follows a course instead of lying in a rectangle: a river that bends, falls and climbs in one surface
/// without joints. See [`Water::along`].
#[derive(Clone, Debug)]
pub struct WaterCourse {
    sections: Vec<WaterSection>,
    bounds: Aabb,
}

impl PartialEq for WaterCourse {
    /// A course shared by two waters, or by two frames, is not compared section by section.
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other) || self.sections == other.sections
    }
}

impl WaterCourse {
    /// A course through `sections`, upstream first. Sections that hold a value that is not a number, or have no
    /// width, are left out.
    pub fn new(sections: impl IntoIterator<Item = WaterSection>) -> Self {
        let sections: Vec<_> = sections
            .into_iter()
            .filter(|s| {
                s.middle.is_finite()
                    && s.right.is_finite()
                    && s.right.length_squared() > 1e-12
                    && s.along.is_finite()
            })
            .collect();
        let (mut low, mut high) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for section in &sections {
            for edge in [
                section.middle - section.right,
                section.middle + section.right,
            ] {
                low = low.min(edge);
                high = high.max(edge);
            }
        }
        let bounds = if sections.is_empty() {
            Aabb::new(Vec3::ZERO, Vec3::ZERO)
        } else {
            Aabb::new(low, high)
        };
        Self { sections, bounds }
    }

    /// Its cross-sections, upstream first.
    pub fn sections(&self) -> &[WaterSection] {
        &self.sections
    }

    /// The box round all of it, in the local space of its node.
    pub fn bounds(&self) -> Aabb {
        self.bounds
    }
}

/// A rectangle of water on its local `XZ` plane, seen from its `+Y` side, or water [`along`](Self::along) a course.
///
/// Add it with [`crate::Scene::add_water`]. The renderer draws it after the opaque scene. In a
/// frame drawn into a full target (`Renderer::render`, `encode_into`, the viewports) it shows
/// that scene through its body and fades out along its shore. Render targets, reflection
/// probes, mirrors and frames drawn into a pass the application began have no copy of the
/// scene, and draw it as an opaque surface in its deep colour. It is lit only by the scene's
/// first directional light and its ambient light, and receives no shadows.
#[derive(Clone, Debug, PartialEq)]
pub struct Water {
    /// Optional debug label.
    pub name: String,
    /// Width (`X`) and depth (`Z`) of the rectangle in local units.
    pub size: Vec2,
    /// What the water follows instead of lying in the rectangle of [`Self::size`] (`None`, the default).
    pub course: Option<Arc<WaterCourse>>,
    /// Transform relative to the parent group (or world root).
    pub transform: Transform,
    /// Ripples, reflection and body colour.
    pub surface: WaterSurface,
}

impl Water {
    /// A [`WaterSurface::lake`] of `width × depth` local units at [`Transform::IDENTITY`].
    pub fn new(width: f32, depth: f32) -> Self {
        Self {
            name: String::from("water"),
            size: Vec2::new(width, depth),
            course: None,
            transform: Transform::IDENTITY,
            surface: WaterSurface::lake(),
        }
    }

    /// A river through `course`, in one surface without joints. Its ripple layers and [`WaterSurface::flow`] count
    /// `Y` downstream along the course and `X` towards the **left** bank, so `WaterSurface::stream(Vec2::Y * 2.0)`
    /// runs downstream at two world units per second everywhere, round every bend.
    ///
    /// It reflects the scene's environment: [`WaterSurface::planar_reflection`] and the ripple simulation need a
    /// flat surface and are ignored. Fewer than two sections draw nothing.
    pub fn along(course: impl Into<Arc<WaterCourse>>) -> Self {
        let course = course.into();
        let bounds = course.bounds();
        Self {
            course: Some(course),
            surface: WaterSurface::stream(Vec2::Y),
            ..Self::new(bounds.max.x - bounds.min.x, bounds.max.z - bounds.min.z)
        }
    }

    /// Sets the debug name.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Replaces the local transform.
    #[must_use]
    pub fn with_transform(mut self, transform: Transform) -> Self {
        self.transform = transform;
        self
    }

    /// Sets the local position.
    #[must_use]
    pub fn with_position(mut self, position: Vec3) -> Self {
        self.transform.position = position;
        self
    }

    /// Replaces the look of the water.
    #[must_use]
    pub fn with_surface(mut self, surface: WaterSurface) -> Self {
        self.surface = surface;
        self
    }
}

/// A [`Water`] registered in a [`crate::Scene`], attached to `node`.
#[derive(Clone, Debug, PartialEq)]
pub struct WaterEntry {
    /// Node whose world transform places the water.
    pub node: NodeId,
    /// Width (`X`) and depth (`Z`) of the rectangle in local units.
    pub size: Vec2,
    /// What the water follows instead of lying in the rectangle of [`Self::size`].
    pub course: Option<Arc<WaterCourse>>,
    /// Ripples, reflection and body colour; change it at any time.
    pub surface: WaterSurface,
}

/// Number of sine waves summed into [`ripple_normal_map`].
const RIPPLE_WAVES: i32 = 40;

/// The built-in ripple normal map: `size × size` texels of wind ripples that tile seamlessly
/// (tangent space, `srgb = false`, mipmapped, repeating).
///
/// It is a sum of sine waves with whole numbers of periods across the texture, so every edge
/// meets its opposite, and it is the same for a given `size` on every run.
pub fn ripple_normal_map(size: u32) -> Texture2D {
    let size = size.clamp(4, 1024);
    // (periods along u, periods along v, amplitude, phase) of each wave.
    let waves: Vec<(f32, f32, f32, f32)> = (0..RIPPLE_WAVES)
        .map(|i| {
            let angle = hash(i, 0) * TAU;
            let periods = 2.0 + (hash(i, 1) * 13.0).floor();
            let (ku, kv) = (
                (angle.cos() * periods).round(),
                (angle.sin() * periods).round(),
            );
            // Shorter waves are lower, as on wind-blown water; a wave with no periods is flat.
            let length = (ku * ku + kv * kv).sqrt();
            let amplitude = if length > 0.5 {
                0.06 / length.powf(1.2)
            } else {
                0.0
            };
            (ku, kv, amplitude, hash(i, 2) * TAU)
        })
        .collect();
    let inv = 1.0 / size as f32;
    let mut bytes = Vec::with_capacity((size as usize) * (size as usize) * 4);
    for y in 0..size {
        let v = (y as f32 + 0.5) * inv;
        for x in 0..size {
            let u = (x as f32 + 0.5) * inv;
            // Slope of the height field: the sum of each wave's gradient.
            let (mut du, mut dv) = (0.0_f32, 0.0_f32);
            for &(ku, kv, amplitude, phase) in &waves {
                let slope = amplitude * (TAU * (ku * u + kv * v) + phase).cos();
                du += slope * ku;
                dv += slope * kv;
            }
            let normal = Vec3::new(-du, -dv, 1.0).normalize();
            let encode = |c: f32| ((c * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            bytes.extend_from_slice(&[encode(normal.x), encode(normal.y), encode(normal.z), 255]);
        }
    }
    Texture2D::from_linear_rgba8(size, size, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn taa_reactivity_is_a_share_and_stays_as_it_was_by_default() {
        for surface in [WaterSurface::lake(), WaterSurface::stream(Vec2::X)] {
            assert_eq!(surface.taa_reactivity, 0.88);
            assert_eq!(surface.with_taa_reactivity(-1.0).taa_reactivity, 0.0);
            assert_eq!(surface.with_taa_reactivity(3.0).taa_reactivity, 1.0);
        }
    }

    #[test]
    fn wave_offsets_are_a_wrapped_function_of_time() {
        let layer = WaveLayer::new(Vec2::new(2.0, 0.0), 4.0, 1.0);
        assert_eq!(layer.offset_at(0.0, Vec2::ZERO), Vec2::ZERO);
        // One unit per second over a four-unit pattern: a quarter of a repeat per second.
        let after_one = layer.offset_at(1.0, Vec2::ZERO);
        assert!((after_one - Vec2::new(0.25, 0.0)).length() < 1e-6);
        // A whole repeat later the water looks the same, and asking twice gives the same answer.
        let wrapped = layer.offset_at(5.0, Vec2::ZERO);
        assert!((wrapped - after_one).length() < 1e-5);
        assert_eq!(layer.offset_at(1.0, Vec2::ZERO), after_one);
        // After a day of running the offset is still a clean fraction.
        let late = layer.offset_at(86_400.25, Vec2::ZERO);
        assert!((late.x - 0.0625).abs() < 1e-3, "got {late:?}");
    }

    #[test]
    fn flow_carries_a_layer_on_top_of_its_own_travel() {
        let standing = WaveLayer::new(Vec2::ZERO, 2.0, 3.0);
        assert_eq!(standing.offset_at(1.0, Vec2::ZERO), Vec2::ZERO);
        let carried = standing.offset_at(1.0, Vec2::new(0.0, 0.5));
        assert!((carried - Vec2::new(0.0, 0.25)).length() < 1e-6);
        let stream = WaterSurface::stream(Vec2::new(0.0, 2.0));
        assert_eq!(stream.flow, Vec2::new(0.0, 2.0));
        assert!(stream.layers.iter().all(|layer| layer.direction.y > 0.0));
    }

    #[test]
    fn builders_keep_parameters_in_range() {
        let surface = WaterSurface::lake()
            .with_reflectivity(4.0)
            .with_roughness(-1.0)
            .with_clarity(0.0)
            .with_resolution_scale(9.0)
            .with_layer(7, WaveLayer::new(Vec2::X, 1.0, 1.0));
        assert_eq!(surface.reflectivity, 1.0);
        assert_eq!(surface.roughness, 0.0);
        assert!(surface.clarity > 0.0);
        assert_eq!(surface.resolution_scale, 1.0);
        assert_eq!(surface.layers, WaterSurface::lake().layers);
        assert!(WaveLayer::new(Vec2::X, 0.0, 1.0).wavelength > 0.0);

        let default_lake = WaterSurface::lake();
        assert_eq!(default_lake.cache_motion_threshold, None);
        assert_eq!(default_lake.redraw_interval, 1);
        let cached = default_lake
            .with_cache_motion_threshold(0.05, 0.01)
            .with_redraw_interval(3);
        assert_eq!(cached.cache_motion_threshold, Some((0.05, 0.01)));
        assert_eq!(cached.redraw_interval, 3);
        assert_eq!(
            default_lake
                .with_cache_motion_threshold(-1.0, 0.01)
                .cache_motion_threshold,
            None
        );
        assert_eq!(default_lake.with_redraw_interval(0).redraw_interval, 1);
    }

    #[test]
    fn the_ripple_normal_map_tiles_and_points_up_on_average() {
        let size = 32;
        let map = ripple_normal_map(size);
        assert!(!map.srgb());
        assert_eq!(map, ripple_normal_map(size), "no randomness between runs");
        let texel = |x: u32, y: u32| {
            let i = ((y * size + x) * 4) as usize;
            Vec3::new(
                f32::from(map.rgba()[i]),
                f32::from(map.rgba()[i + 1]),
                f32::from(map.rgba()[i + 2]),
            ) / 127.5
                - Vec3::ONE
        };
        let mut sum = Vec3::ZERO;
        let mut steepest = 0.0_f32;
        for y in 0..size {
            for x in 0..size {
                let n = texel(x, y);
                sum += n;
                steepest = steepest.max(n.truncate().length());
                // Wrapping around an edge is no bigger a step than any other.
                let across_edge = (texel((x + 1) % size, y) - n).length();
                assert!(across_edge < 0.6, "seam at ({x}, {y}): {across_edge}");
            }
        }
        let mean = sum / (size * size) as f32;
        assert!(mean.truncate().length() < 0.05, "ripples lean: {mean:?}");
        assert!(steepest > 0.05, "the map has ripples, steepest {steepest}");
    }

    #[cfg(feature = "water-ripples")]
    #[test]
    fn water_ripples_builders_sanitize_and_clamp() {
        let default_surface = WaterSurface::lake();
        assert!(!default_surface.ripples_sim);
        assert_eq!(default_surface.ripple_damping, DEFAULT_RIPPLE_DAMPING);

        let sim = default_surface
            .with_ripples_sim(true)
            .with_ripple_damping(1.5);
        assert!(sim.ripples_sim);
        assert_eq!(sim.ripple_damping, 0.999);
        assert_eq!(
            default_surface.with_ripple_damping(0.2).ripple_damping,
            0.80
        );
        assert_eq!(
            default_surface.with_ripple_damping(f32::NAN).ripple_damping,
            DEFAULT_RIPPLE_DAMPING
        );

        let imp = WaterRippleImpulse::new([1.5, -2.0], 0.0, 0.75);
        assert_eq!(imp.world_xz, [1.5, -2.0]);
        assert!(imp.radius >= 1e-3);
        assert_eq!(imp.strength, 0.75);
        let nan_imp = WaterRippleImpulse::new([f32::NAN, f32::INFINITY], f32::NAN, f32::NAN);
        assert_eq!(nan_imp.world_xz, [0.0, 0.0]);
        assert!(nan_imp.radius > 0.0 && nan_imp.radius.is_finite());
        assert_eq!(nan_imp.strength, 0.0);
    }
}
