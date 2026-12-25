//! The path tracer behind the baker: a snapshot of a scene's occluders and lights, and the
//! light gathered at a surface point.

use std::collections::{HashMap, HashSet};
use std::f32::consts::FRAC_1_PI;
use std::sync::Arc;

use glam::{Mat3, Mat4, Vec2, Vec3};

use crate::area_light::RectAreaLight;
use crate::atmosphere::AtmosphereConfig;
use crate::bvh::raycast_aabb_distance;
use crate::camera::Ray;
use crate::color::srgb_channel_to_linear;
use crate::cull::transform_aabb;
use crate::environment::EnvironmentMap;
use crate::geometry::MeshData;
use crate::material::{BlendMode, DirectionalLight, PointLight, SpotLight, StandardMaterial};
use crate::math::{fract, hash, smoothstep};
use crate::parallel::parallel_map_on;
use crate::raycast::Aabb;
use crate::scene::NodeId;
use crate::texture::{Texture2D, TextureWrap};
use crate::world::{MeshEntry, Scene};

use super::bvh::OccluderBvh;
use super::incoming::{Gathered, Incoming, Received};
use super::{
    RUNTIME_DIRECT_LIGHT_SCALE, RUNTIME_DIRECTIONAL_TINT, RUNTIME_EMISSIVE_SCALE,
    RUNTIME_MIN_LIGHT_DISTANCE_SQUARED, entry_mesh,
};

/// Bases of the low-discrepancy dimensions; later dimensions are hashed.
const HALTON_BASES: [u32; 4] = [2, 3, 5, 7];

/// Steps of the R2 sequence (the inverse powers of the plastic number), which spreads any number
/// of points evenly over a square.
const R2_STEPS: Vec2 = Vec2::new(0.754_877_7, 0.569_840_3);

/// Hash channel of the shift that places a texel's footprint points, clear of the dimensions
/// [`Sampler::next`] uses.
const FOOTPRINT_CHANNEL: i32 = 0x200;

/// Paths that start from each point of a texel's footprint. Together they also decide whether
/// the point is buried inside a mesh.
const PATHS_PER_POINT: u32 = 4;

/// A point of a surface that paths leave from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct SurfacePoint {
    pub(super) position: Vec3,
    /// Interpolated shading normal.
    pub(super) normal: Vec3,
    /// Face normal on the side of the shading normal: the side rays leave from.
    pub(super) geometric_normal: Vec3,
}

/// Deterministic random numbers for one sample of one texel or probe face.
#[derive(Clone, Copy)]
pub(super) struct Sampler {
    /// Hashed identity of the texel, shared by all of its samples.
    scramble: i32,
    seed: i32,
    sample: u32,
}

impl Sampler {
    /// The sampler of sample `sample` at integer coordinates `(x, y)` under `seed`.
    pub(super) fn new(x: u32, y: u32, seed: u32, sample: u32) -> Self {
        // Texels fall into at most 4096 scrambles, and fewer where `hash` rounds its inputs
        // together, so far-apart texels can share a noise pattern. The
        // low ten bits of the seed pick the hash channel below; the rest rehash the scramble,
        // with every value small enough for `hash` to tell neighbours apart.
        let mut scramble = (hash((x & 0xfff) as i32, (y & 0xfff) as i32) * 4096.0) as i32;
        let high = seed >> 10;
        if high != 0 {
            let rehashed = hash(scramble + (high >> 11) as i32, (high & 0x7ff) as i32);
            scramble = (rehashed * 4096.0) as i32;
        }
        Self {
            scramble,
            seed: (seed & 0x3ff) as i32 * 97,
            sample,
        }
    }

    /// Where point `index` of a texel's `count` footprint points sits, `0.0..1.0` across the
    /// texel on each axis: the centre for a single point, else an R2 sequence shifted by a
    /// random amount per texel, so neighbouring texels do not repeat one pattern.
    pub(super) fn footprint_offset(&self, index: u32, count: u32) -> Vec2 {
        if count <= 1 {
            return Vec2::splat(0.5);
        }
        let channel = self.seed + FOOTPRINT_CHANNEL;
        let shift = Vec2::new(
            hash(self.scramble, channel),
            hash(self.scramble, channel + 1),
        );
        let point = shift + R2_STEPS * index as f32;
        Vec2::new(fract(point.x), fract(point.y))
    }

    /// A number in `0.0..1.0` for dimension `dim` of this sample.
    ///
    /// The first dimensions follow a Halton sequence over the sample index, shifted per texel,
    /// so a texel's samples spread evenly over the hemisphere; the rest are hashed.
    pub(super) fn next(&self, dim: u32) -> f32 {
        let channel = self.seed + dim as i32;
        match HALTON_BASES.get(dim as usize) {
            Some(&base) => fract(hash(self.scramble, channel) + radical_inverse(base, self.sample)),
            None => {
                let index = (self.scramble + self.sample as i32 * 131) & 0xffff;
                hash(index, channel)
            }
        }
    }
}

fn radical_inverse(base: u32, mut index: u32) -> f32 {
    let inv = 1.0 / base as f32;
    let (mut scale, mut value) = (inv, 0.0);
    while index > 0 {
        value += (index % base) as f32 * scale;
        index /= base;
        scale *= inv;
    }
    value
}

/// A direction around `normal`, distributed in proportion to its cosine with it.
fn cosine_direction(normal: Vec3, u1: f32, u2: f32) -> Vec3 {
    let (tangent, bitangent) = normal.any_orthonormal_pair();
    let radius = u1.sqrt();
    let (sin, cos) = (u2 * std::f32::consts::TAU).sin_cos();
    let up = (1.0 - u1).max(0.0).sqrt();
    (tangent * (radius * cos) + bitangent * (radius * sin) + normal * up).normalize_or(normal)
}

/// Share of a surface's hemisphere, weighted by the cosine with `normal`, that the polygon
/// `corners` (relative to the surface point) fills: `1.0` for a polygon covering all of it.
/// Also returns the centre of the part above the surface. `None` when nothing of it is above
/// the surface.
fn polygon_form_factor(corners: &[Vec3; 4], normal: Vec3) -> Option<(f32, Vec3)> {
    // Clip to the half-space the surface faces.
    let mut clipped = [Vec3::ZERO; 8];
    let mut count = 0;
    for (index, &current) in corners.iter().enumerate() {
        let next = corners[(index + 1) % corners.len()];
        let (height, next_height) = (current.dot(normal), next.dot(normal));
        if height > 0.0 {
            clipped[count] = current;
            count += 1;
        }
        if (height > 0.0) != (next_height > 0.0) {
            clipped[count] = current + (next - current) * (height / (height - next_height));
            count += 1;
        }
    }
    if count < 3 {
        return None;
    }
    // Lambert's formula: each edge adds the angle it subtends times the tilt of its plane.
    let (mut sum, mut centre) = (0.0, Vec3::ZERO);
    for index in 0..count {
        let (from, to) = (clipped[index], clipped[(index + 1) % count]);
        centre += from;
        let (a, b) = (from.normalize_or_zero(), to.normalize_or_zero());
        let angle = a.dot(b).clamp(-1.0, 1.0).acos();
        sum += angle * a.cross(b).normalize_or_zero().dot(normal);
    }
    let factor = sum.abs() * 0.5 * FRAC_1_PI;
    (factor.is_finite() && factor > 0.0).then(|| (factor.min(1.0), centre / count as f32))
}

/// [`polygon_form_factor`] of `panel` seen from a surface at `origin` facing `normal`, with the
/// centre of its visible part relative to `origin`. `None` when the surface is behind the
/// panel, which shines one way only.
fn panel_form_factor(panel: &RectAreaLight, origin: Vec3, normal: Vec3) -> Option<(f32, Vec3)> {
    if panel.direction().dot(origin - panel.position) <= 0.0 {
        return None;
    }
    polygon_form_factor(&panel.corners().map(|corner| corner - origin), normal)
}

/// One mesh that blocks and bounces light.
struct Occluder {
    mesh: Arc<MeshData>,
    inverse: Mat4,
    /// Turns local normals into world space (`(world⁻¹)ᵀ`).
    normal_matrix: Mat3,
    /// Whether the transform mirrors the mesh, reversing its winding.
    mirrored: bool,
    world_aabb: Aabb,
    double_sided: bool,
    /// Diffuse albedo without its texture.
    albedo: Vec3,
    albedo_map: Option<Texture2D>,
    uv_scale: Vec2,
    uv_offset: Vec2,
    /// Radiance the surface emits, as the renderer shows it.
    emission: Vec3,
}

/// Where a ray met the scene.
pub(super) struct SurfaceHit {
    pub(super) distance: f32,
    /// Unit geometric normal on the side the ray arrived from.
    pub(super) normal: Vec3,
    /// Whether the ray met the back of a single-sided surface.
    pub(super) backface: bool,
    pub(super) albedo: Vec3,
    pub(super) emission: Vec3,
}

/// A scene's lights and occluders, frozen for a bake.
pub(super) struct BakeWorld {
    occluders: Vec<Occluder>,
    occluder_bvh: OccluderBvh,
    directional: Vec<DirectionalLight>,
    points: Vec<PointLight>,
    spots: Vec<(SpotLight, Option<Texture2D>)>,
    rects: Vec<RectAreaLight>,
    /// Uniform radiance from every direction a ray escapes in.
    ambient: Vec3,
    /// `(sky, ground, up)` of the hemisphere light, already scaled by its intensity.
    hemisphere: Option<(Vec3, Vec3, Vec3)>,
    /// `(map, intensity, cos yaw, sin yaw)` of the environment.
    environment: Option<(Arc<EnvironmentMap>, f32, f32, f32)>,
    /// `(config, sun_dir, intensity)` of the procedural atmosphere when no HDRI environment is set.
    atmosphere: Option<(AtmosphereConfig, Vec3, f32)>,
    /// Distance rays start away from a surface, scaled to the scene.
    pub(super) ray_offset: f32,
}

/// Triangles in distinct occluder meshes above which their BVHs are built on several threads:
/// about half a millisecond of work.
const PARALLEL_WARM_TRIANGLES: usize = 4096;

/// Whether `material` lets most light through, so it neither blocks nor bounces it.
fn is_see_through(material: &StandardMaterial) -> bool {
    material.blend_mode != BlendMode::Opaque
        || material.transmission > 0.5
        || material.opacity < 0.5
        || material.shadow_catcher
}

impl BakeWorld {
    /// Snapshots the visible, shadow-casting, opaque meshes of `scene` and all of its lights.
    ///
    /// `shared` holds meshes the caller already materialized, so they and their BVHs are not
    /// built a second time. BVHs are built on at most `threads` threads.
    pub(super) fn new(
        scene: &Scene,
        shared: &HashMap<NodeId, Arc<MeshData>>,
        threads: usize,
    ) -> Self {
        let _ = scene.graph().world_visibility_slice();
        let mut blocking: Vec<(&MeshEntry, Arc<MeshData>, Mat4, Aabb)> = Vec::new();
        for entry in scene.meshes() {
            if !entry.cast_shadow
                || !scene.graph().world_visible(entry.node)
                || is_see_through(&entry.material)
            {
                continue;
            }
            let mesh = shared
                .get(&entry.node)
                .map_or_else(|| entry_mesh(entry), Arc::clone);
            let world = scene.world_matrix(entry.node);
            let determinant = world.determinant();
            let Some(local_aabb) = mesh.local_aabb() else {
                continue;
            };
            if !determinant.is_finite() || determinant.abs() <= 1e-12 {
                continue;
            }
            blocking.push((entry, mesh, world, local_aabb));
        }

        // Build each distinct mesh's hierarchy once, in parallel.
        let mut seen = HashSet::new();
        let traversed: Vec<&MeshData> = blocking
            .iter()
            .filter(|(_, mesh, ..)| mesh.triangle_count() >= 24 && seen.insert(Arc::as_ptr(mesh)))
            .map(|(_, mesh, ..)| &**mesh)
            .collect();
        let triangles: usize = traversed.iter().map(|mesh| mesh.triangle_count()).sum();
        let warmers = if triangles >= PARALLEL_WARM_TRIANGLES {
            threads
        } else {
            1
        };
        parallel_map_on(warmers, traversed.len(), 1, |index| {
            traversed[index].warm_bvh();
        });

        let mut occluders = Vec::with_capacity(blocking.len());
        let mut occluder_aabbs = Vec::with_capacity(blocking.len());
        let mut bounds: Option<Aabb> = None;
        for (entry, mesh, world, local_aabb) in blocking {
            let determinant = world.determinant();
            let inverse = world.inverse();
            let world_aabb = transform_aabb(local_aabb, world);
            bounds = Some(bounds.map_or(world_aabb, |b| {
                Aabb::new(b.min.min(world_aabb.min), b.max.max(world_aabb.max))
            }));
            occluder_aabbs.push(world_aabb);
            let material = &entry.material;
            let color = Vec3::from(material.color);
            let is_shaded = entry.shader.is_none();
            occluders.push(Occluder {
                mesh,
                inverse,
                normal_matrix: Mat3::from_mat4(inverse).transpose(),
                mirrored: determinant < 0.0,
                world_aabb,
                double_sided: entry.is_double_sided(),
                albedo: color * (1.0 - material.metallic.clamp(0.0, 1.0)),
                albedo_map: material
                    .albedo_map
                    .and_then(|id| scene.texture(id))
                    .filter(|_| is_shaded)
                    .cloned(),
                uv_scale: Vec2::from(material.uv_scale),
                uv_offset: Vec2::from(material.uv_offset),
                emission: if is_shaded {
                    color * (material.emissive.max(0.0) * RUNTIME_EMISSIVE_SCALE)
                } else {
                    Vec3::ZERO
                },
            });
        }

        let mut directional = vec![scene.directional_light];
        directional.extend_from_slice(scene.extra_directional_lights());
        directional.retain(|light| light.intensity > 0.0);
        let ambient = Vec3::from(scene.ambient_light.color) * scene.ambient_light.intensity;
        let hemisphere = scene
            .hemisphere_light
            .filter(|light| light.intensity > 0.0)
            .map(|light| {
                (
                    Vec3::from(light.sky_color) * light.intensity,
                    Vec3::from(light.ground_color) * light.intensity,
                    light.up.normalize_or(Vec3::Y),
                )
            });
        let environment = scene.environment().and_then(|config| {
            let intensity = (config.intensity * scene.environment_intensity).max(0.0);
            let (sin, cos) = config.rotation_yaw.sin_cos();
            (intensity > 0.0).then(|| (Arc::clone(&config.map), intensity, cos, sin))
        });
        let atmosphere = scene
            .atmosphere()
            .filter(|_| scene.environment().is_none() && scene.environment_intensity > 0.0)
            .map(|cfg| {
                (
                    *cfg,
                    scene.directional_light.direction,
                    scene.environment_intensity,
                )
            });
        let extent = bounds.map_or(1.0, |b| b.size().max_element());
        let occluder_bvh = OccluderBvh::build(&occluder_aabbs);
        Self {
            occluders,
            occluder_bvh,
            directional,
            points: scene
                .point_lights()
                .iter()
                .filter(|light| light.intensity > 0.0)
                .copied()
                .collect(),
            spots: scene
                .spot_lights()
                .iter()
                .filter(|light| light.intensity > 0.0)
                .map(|&light| {
                    let gobo = light.gobo.and_then(|id| scene.texture(id)).cloned();
                    (light, gobo)
                })
                .collect(),
            rects: scene
                .rect_area_lights()
                .iter()
                .filter(|light| light.intensity > 0.0 && light.area() > 0.0)
                .copied()
                .collect(),
            ambient,
            hemisphere,
            environment,
            atmosphere,
            ray_offset: (extent * 1e-4).max(1e-5),
        }
    }

    /// The nearest surface along `ray` closer than `max_distance`.
    pub(super) fn closest(&self, ray: &Ray, max_distance: f32) -> Option<SurfaceHit> {
        if self.occluders.len() < 16 {
            let mut best: Option<SurfaceHit> = None;
            let mut limit = max_distance;
            for occluder in &self.occluders {
                if raycast_aabb_distance(ray, &occluder.world_aabb, limit).is_none() {
                    continue;
                }
                let Some(hit) = occluder.raycast(ray, limit, false) else {
                    continue;
                };
                limit = hit.distance;
                best = Some(hit);
            }
            return best;
        }
        self.occluder_bvh
            .closest_hit(ray, max_distance, |occ_idx, best_dist, best_idx| {
                let occluder = &self.occluders[occ_idx];
                let allow_equal = best_idx != usize::MAX && occ_idx < best_idx;
                let aabb_cutoff = if allow_equal && best_dist.is_finite() {
                    best_dist.next_up()
                } else {
                    best_dist
                };
                raycast_aabb_distance(ray, &occluder.world_aabb, aabb_cutoff)?;
                let hit = occluder.raycast(ray, best_dist, allow_equal)?;
                if hit.distance >= max_distance {
                    return None;
                }
                Some((hit.distance, hit))
            })
    }

    /// Whether anything blocks the segment of `ray` up to `max_distance`.
    fn occluded(&self, ray: &Ray, max_distance: f32) -> bool {
        if self.occluders.len() < 16 {
            return self.occluders.iter().any(|occluder| {
                raycast_aabb_distance(ray, &occluder.world_aabb, max_distance).is_some()
                    && occluder.raycast(ray, max_distance, false).is_some()
            });
        }
        self.occluder_bvh.any_hit(ray, max_distance, |occ_idx| {
            let occluder = &self.occluders[occ_idx];
            raycast_aabb_distance(ray, &occluder.world_aabb, max_distance).is_some()
                && occluder.raycast(ray, max_distance, false).is_some()
        })
    }

    /// Radiance arriving from outside the scene along `direction`.
    fn sky(&self, direction: Vec3) -> Vec3 {
        let mut sky = self.ambient;
        if let Some((sky_color, ground_color, up)) = self.hemisphere {
            sky += ground_color.lerp(sky_color, direction.dot(up) * 0.5 + 0.5);
        }
        if let Some((map, intensity, cos, sin)) = &self.environment {
            let rotated = Vec3::new(
                direction.x * cos + direction.z * sin,
                direction.y,
                -direction.x * sin + direction.z * cos,
            );
            sky += Vec3::from(map.sample_direction(rotated)) * *intensity;
        } else if let Some((atmo, sun_dir, intensity)) = &self.atmosphere {
            sky += Vec3::from(atmo.sample_sky_without_sun_disc(direction, *sun_dir)) * *intensity;
        }
        sky
    }

    /// Light the scene's directional, point and spot lights shine straight onto a surface at
    /// `origin` (already lifted off the surface) facing `normal`, with shadows. It needs no
    /// random numbers, so it is the same for every path through the point.
    fn lamps(&self, origin: Vec3, normal: Vec3) -> Incoming {
        let mut light = Incoming::NONE;
        // The renderer's Lambert term divides by pi and a lightmap texel is applied without it,
        // so a texel holds a lamp's shaded radiance over pi.
        let scale = RUNTIME_DIRECT_LIGHT_SCALE * FRAC_1_PI;
        let shadowed = |direction: Vec3, distance: f32| {
            self.occluded(
                &Ray {
                    origin,
                    dir: direction,
                },
                distance,
            )
        };
        for sun in &self.directional {
            let direction = sun.direction.normalize_or(Vec3::Y);
            let cosine = normal.dot(direction);
            if cosine > 0.0 && !shadowed(direction, f32::INFINITY) {
                let tinted = RUNTIME_DIRECTIONAL_TINT * Vec3::from(sun.color);
                light.add(Incoming::from(
                    direction,
                    tinted * (sun.intensity * scale * cosine),
                ));
            }
        }
        let punctual = |position: Vec3, range: f32| -> Option<(Vec3, f32, f32)> {
            let to_light = position - origin;
            let dist2 = to_light.length_squared();
            if (range > 0.0 && dist2 >= range * range) || dist2 <= 1e-12 {
                return None;
            }
            let distance = dist2.sqrt();
            let direction = to_light / distance;
            let cosine = normal.dot(direction);
            let mut falloff = 1.0 / dist2.max(RUNTIME_MIN_LIGHT_DISTANCE_SQUARED);
            if range > 0.0 {
                let r2 = dist2 / (range * range);
                let window = (1.0 - r2 * r2).clamp(0.0, 1.0);
                falloff *= window * window;
            }
            (cosine > 0.0 && falloff > 0.0).then_some((direction, distance, cosine * falloff))
        };
        for lamp in &self.points {
            let Some((direction, distance, weight)) = punctual(lamp.position, lamp.range) else {
                continue;
            };
            if !shadowed(direction, distance - self.ray_offset) {
                let shine = Vec3::from(lamp.color) * (lamp.intensity * scale * weight);
                light.add(Incoming::from(direction, shine));
            }
        }
        for (spot, gobo) in &self.spots {
            let Some((direction, distance, weight)) = punctual(spot.position, spot.range) else {
                continue;
            };
            let cos_outer = spot.outer_angle.cos();
            let cos_theta = -direction.dot(spot.direction.normalize_or(Vec3::NEG_Y));
            if cos_theta <= cos_outer {
                continue;
            }
            let cos_inner = spot.inner_angle.cos().max(cos_outer + 1e-4);
            let cone = smoothstep(cos_outer, cos_inner, cos_theta);
            if cone > 0.0 && !shadowed(direction, distance - self.ray_offset) {
                let mut filter = Vec3::ONE;
                if let Some(tex) = gobo {
                    filter = match spot.project_uv(origin) {
                        Some([u, v]) => sample_gobo(tex, Vec2::new(u, v)),
                        None => Vec3::ZERO,
                    };
                }
                let shine =
                    Vec3::from(spot.color) * filter * (spot.intensity * scale * weight * cone);
                if shine.max_element() > 0.0 {
                    light.add(Incoming::from(direction, shine));
                }
            }
        }
        light
    }

    /// Whether the centre of a panel's visible part, `centre` relative to `origin`, is hidden.
    fn centre_hidden(&self, origin: Vec3, centre: Vec3) -> bool {
        let distance = centre.length();
        let ray = Ray {
            origin,
            dir: centre / distance.max(1e-6),
        };
        distance > 1e-6 && self.occluded(&ray, distance - self.ray_offset)
    }

    /// Light the scene's area lights shine onto a surface that a path bounced off, from one
    /// shadow ray per panel. `dim` is the first of two sampler dimensions.
    ///
    /// A panel gives all of its exact unshadowed light when its sampled point is in view and
    /// none otherwise. That is never negative, and exact where the panel is fully lit or fully
    /// hidden; in a penumbra it is off in either direction at any sample count, as the sampled
    /// point is picked by area and not by the light it carries. [`Self::receive`] weighs the points for the baked point itself.
    fn bounce_panels(&self, origin: Vec3, normal: Vec3, sampler: &Sampler, dim: u32) -> Vec3 {
        let mut light = Vec3::ZERO;
        for panel in &self.rects {
            let Some((form_factor, centre)) = panel_form_factor(panel, origin, normal) else {
                continue;
            };
            let (share, blocked) = self.panel_sample(panel, origin, normal, sampler, dim);
            // A point below the horizon says nothing; the centre of the visible part stands in.
            let hidden = if share > 0.0 {
                blocked
            } else {
                self.centre_hidden(origin, centre)
            };
            if !hidden {
                light += Vec3::from(panel.color) * (panel.intensity * form_factor);
            }
        }
        light
    }

    /// The share of a panel's light that one random point of it carries to a surface at
    /// `origin` facing `normal` (its cosines over its squared distance), and whether that point
    /// is hidden from the surface.
    fn panel_sample(
        &self,
        panel: &RectAreaLight,
        origin: Vec3,
        normal: Vec3,
        sampler: &Sampler,
        dim: u32,
    ) -> (f32, bool) {
        let (half_x, half_y) = panel.half_axes();
        let target = panel.position - origin
            + half_x * (sampler.next(dim) * 2.0 - 1.0)
            + half_y * (sampler.next(dim + 1) * 2.0 - 1.0);
        let dist2 = target.length_squared();
        if dist2 <= 1e-12 {
            return (0.0, false);
        }
        let distance = dist2.sqrt();
        let direction = target / distance;
        let share =
            direction.dot(normal).max(0.0) * (-direction.dot(panel.direction())).max(0.0) / dist2;
        let ray = Ray {
            origin,
            dir: direction,
        };
        (
            share,
            share > 0.0 && self.occluded(&ray, distance - self.ray_offset),
        )
    }

    /// Light received by a surface at `centre`, in lightmap units, averaged over `paths` paths
    /// of up to `bounces` diffuse bounces each; `sampler` gives the random numbers of each path.
    ///
    /// Without a `footprint`, every path leaves from `centre`. With one, the paths are spread
    /// over [`PATHS_PER_POINT`]-path points that `footprint` places on the surface for offsets
    /// `0.0..1.0` across a texel, so the texel holds the average light over its area: a shadow
    /// edge that crosses it leaves it partly lit.
    ///
    /// A point most of whose paths begin by meeting the back of a surface is buried inside a
    /// mesh, and is left out of the average. Returns the light, where it comes from, and how
    /// many paths left from buried points; when every point is buried, the light is their
    /// average all the same. Each path counts its light as arriving along its first ray, each
    /// lamp and area light along the line to it.
    pub(super) fn receive(
        &self,
        centre: SurfacePoint,
        footprint: Option<&dyn Fn(Vec2) -> SurfacePoint>,
        bounces: u32,
        paths: u32,
        sampler: impl Fn(u32) -> Sampler,
    ) -> Received {
        let paths = paths.max(1);
        let points = footprint.map_or(1, |_| paths.div_ceil(PATHS_PER_POINT));
        let per_point = paths.div_ceil(points);
        let centre_origin = centre.position + centre.geometric_normal * self.ray_offset;
        // Area lights on the point itself: the exact unshadowed light at the centre, times the
        // share of it that the paths' panel points found unblocked. Over all paths that ratio is
        // steadier than a per-path estimate, and it is zero where every point in view is
        // blocked. With only a few paths it is off in a penumbra, in either direction.
        let panels: Vec<Option<(f32, Vec3)>> = self
            .rects
            .iter()
            .map(|panel| panel_form_factor(panel, centre_origin, centre.normal))
            .collect();
        let shift = sampler(0);
        let mut kept = Gathered::new(panels.len());
        let mut buried = Gathered::new(panels.len());
        let mut point_light = Gathered::new(panels.len());
        for point_index in 0..points {
            let first = point_index * per_point;
            let paths_here = first..(first + per_point).min(paths);
            let point = footprint.map_or(centre, |place| {
                place(shift.footprint_offset(point_index, points))
            });
            let origin = point.position + point.geometric_normal * self.ray_offset;
            point_light.clear();
            let mut behind = 0;
            for path in paths_here.clone() {
                let sampler = sampler(path);
                let (light, back) = self.gather(origin, point.normal, bounces, &sampler);
                point_light.light.add(light);
                behind += u32::from(back);
                for (panel, (factor, seen)) in self
                    .rects
                    .iter()
                    .zip(panels.iter().zip(&mut point_light.panels))
                {
                    if factor.is_some() {
                        let (share, blocked) =
                            self.panel_sample(panel, origin, point.normal, &sampler, 2);
                        seen.1 += share;
                        if !blocked {
                            seen.0 += share;
                        }
                    }
                }
            }
            point_light.paths = paths_here.len() as u32;
            let lamps = self.lamps(origin, point.normal);
            point_light
                .light
                .add(lamps.scaled(point_light.paths as f32));
            if behind * 2 > point_light.paths {
                buried.add(&point_light);
            } else {
                kept.add(&point_light);
            }
        }
        let buried_paths = buried.paths;
        if kept.paths == 0 {
            kept = buried;
        }
        let mut light = kept.light.scaled(1.0 / kept.paths.max(1) as f32);
        for ((panel, factor), (seen, total)) in self.rects.iter().zip(&panels).zip(&kept.panels) {
            let Some((form_factor, visible_centre)) = factor else {
                continue;
            };
            // No point landed above the horizon: the centre of the visible part decides.
            let visible = if *total > 0.0 {
                seen / total
            } else if self.centre_hidden(centre_origin, *visible_centre) {
                0.0
            } else {
                1.0
            };
            let shine = Vec3::from(panel.color) * (panel.intensity * form_factor * visible);
            light.add(Incoming::from(visible_centre.normalize_or_zero(), shine));
        }
        Received {
            incoming: light,
            buried: buried_paths,
        }
    }

    /// One path of [`Self::receive`] from `origin` (already lifted off the surface) on a surface
    /// facing `normal`, without the lights that shine straight on the point, all of it arriving
    /// along the path's first ray. Also returns whether that ray met the back of a surface.
    fn gather(
        &self,
        origin: Vec3,
        normal: Vec3,
        bounces: u32,
        sampler: &Sampler,
    ) -> (Incoming, bool) {
        let mut origin = origin;
        let mut facing = normal;
        let mut throughput = Vec3::ONE;
        // Sampler dimensions come in fours per path vertex: two for the direction leaving it,
        // then two for the area lights shining on it. The first vertex is the baked point.
        let mut total = Vec3::ZERO;
        let mut first = normal;
        for depth in 0..=bounces {
            let dim = depth * 4;
            let direction = cosine_direction(facing, sampler.next(dim), sampler.next(dim + 1));
            if depth == 0 {
                first = direction;
            }
            let ray = Ray {
                origin,
                dir: direction,
            };
            let Some(hit) = self.closest(&ray, f32::INFINITY) else {
                total += throughput * self.sky(direction);
                break;
            };
            if hit.backface {
                return (Incoming::from(first, total), depth == 0);
            }
            total += throughput * hit.emission;
            if depth == bounces {
                break;
            }
            throughput *= hit.albedo;
            if throughput.max_element() <= 1e-4 {
                break;
            }
            origin = ray.at(hit.distance) + hit.normal * self.ray_offset;
            facing = hit.normal;
            total += throughput
                * (self.lamps(origin, facing).light
                    + self.bounce_panels(origin, facing, sampler, dim + 6));
        }
        (Incoming::from(first, total), false)
    }
}

impl Occluder {
    fn raycast(&self, ray: &Ray, max_distance: f32, allow_equal: bool) -> Option<SurfaceHit> {
        let local_origin = self.inverse.transform_point3(ray.origin);
        let local_dir = self.inverse.transform_vector3(ray.dir);
        let stretch = local_dir.length();
        if stretch <= 1e-12 {
            return None;
        }
        let local_ray = Ray {
            origin: local_origin,
            dir: local_dir / stretch,
        };
        let local_hit = self.mesh.raycast_sided(&local_ray, true)?;
        let distance = local_hit.distance / stretch;
        if if allow_equal {
            distance > max_distance
        } else {
            distance >= max_distance
        } {
            return None;
        }
        // The winding of the triangle, seen in world space, says which side was hit.
        let base = local_hit.face_index * 3;
        let corner = |offset: usize| -> Option<Vec3> {
            let index = *self.mesh.indices.get(base + offset)? as usize;
            Some(Vec3::from(self.mesh.vertices.get(index)?.pos))
        };
        let (a, b, c) = (corner(0)?, corner(1)?, corner(2)?);
        let mut normal = (self.normal_matrix * (b - a).cross(c - a)).normalize_or(Vec3::Y);
        if self.mirrored {
            normal = -normal;
        }
        let from_behind = normal.dot(ray.dir) > 0.0;
        if from_behind {
            normal = -normal;
        }
        let mut albedo = self.albedo;
        if let Some(map) = &self.albedo_map {
            albedo *= sample_albedo(map, local_hit.uv * self.uv_scale + self.uv_offset);
        }
        Some(SurfaceHit {
            distance,
            normal,
            backface: from_behind && !self.double_sided,
            albedo: albedo.clamp(Vec3::ZERO, Vec3::ONE),
            emission: self.emission,
        })
    }
}

/// The texel of `map` nearest to `uv`, as linear RGB.
fn sample_albedo(map: &Texture2D, uv: Vec2) -> Vec3 {
    let wrap = |t: f32| match map.wrap() {
        TextureWrap::Repeat => fract(t),
        TextureWrap::ClampToEdge => t.clamp(0.0, 1.0),
        TextureWrap::MirrorRepeat => {
            let folded = fract(t * 0.5) * 2.0;
            if folded > 1.0 { 2.0 - folded } else { folded }
        }
    };
    let (width, height) = (map.width().max(1), map.height().max(1));
    let x = ((wrap(uv.x) * width as f32) as u32).min(width - 1);
    let y = ((wrap(uv.y) * height as f32) as u32).min(height - 1);
    let offset = ((y * width + x) * 4) as usize;
    let Some(texel) = map.rgba().get(offset..offset + 3) else {
        return Vec3::ONE;
    };
    let channel = |byte: u8| {
        let value = f32::from(byte) / 255.0;
        if map.srgb() {
            srgb_channel_to_linear(value)
        } else {
            value
        }
    };
    Vec3::new(channel(texel[0]), channel(texel[1]), channel(texel[2]))
}

/// Clamped `rgb * a` sample of a projected spotlight gobo texture at `uv` in `[0, 1]²`.
fn sample_gobo(map: &Texture2D, uv: Vec2) -> Vec3 {
    let (width, height) = (map.width().max(1), map.height().max(1));
    let x = ((uv.x.clamp(0.0, 1.0) * width as f32) as u32).min(width - 1);
    let y = ((uv.y.clamp(0.0, 1.0) * height as f32) as u32).min(height - 1);
    let offset = ((y * width + x) * 4) as usize;
    let Some(texel) = map.rgba().get(offset..offset + 4) else {
        return Vec3::ONE;
    };
    let channel = |byte: u8| {
        let value = f32::from(byte) / 255.0;
        if map.srgb() {
            srgb_channel_to_linear(value)
        } else {
            value
        }
    };
    let alpha = f32::from(texel[3]) / 255.0;
    Vec3::new(channel(texel[0]), channel(texel[1]), channel(texel[2])) * alpha
}
