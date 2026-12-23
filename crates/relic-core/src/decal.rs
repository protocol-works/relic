//! BVH-accelerated surface-projected decals ([`DecalProjector`], [`DecalGeometry`], [`decal_mesh`])
//! using 6-plane Sutherland–Hodgman box clipping (`THREE.DecalGeometry` analogue).

use glam::{Mat3, Mat4, Quat, Vec3};

use crate::color::{hex_rgb, srgb_to_linear};
use crate::cull::transform_aabb;
use crate::geometry::{Geometry, MeshData, Vertex};
use crate::raycast::Aabb;
use crate::scene::{NodeId, Transform};
use crate::texture::TextureId;

/// Default outward normal offset (`0.003` world units) preventing decal z-fighting.
pub const DEFAULT_DECAL_NORMAL_OFFSET: f32 = 0.003;

/// Maximum number of vertices emitted into a single `u16`-indexed [`MeshData`].
const MAX_DECAL_VERTICES: usize = u16::MAX as usize;

/// Minimum target triangle count at which [`decal_mesh`] uses [`crate::Bvh::query_aabb`]
/// broadphase pruning instead of a flat triangle scan.
const DECAL_BVH_THRESHOLD: usize = 24;

/// Minimum dot product between a target triangle's outward world normal and the projector's `+Z`
/// axis (`<= 0.05` culls back-facing and grazing triangles).
const BACKFACE_DOT_CUTOFF: f32 = 0.05;

/// Oriented 3D projection box (`position`, `orientation`, `size`, `normal_offset`) for stamping
/// surface-conforming decals onto target triangle meshes via [`decal_mesh`] and [`DecalGeometry`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecalProjector {
    /// World-space center of the decal projection box.
    pub position: Vec3,
    /// World-space orientation of the projection box (`+Z` points outward along the surface normal).
    pub orientation: Quat,
    /// Full world-space `(width, height, depth)` dimensions of the projection box.
    pub size: Vec3,
    /// Outward displacement along interpolated world normals preventing z-fighting (default `0.003`).
    pub normal_offset: f32,
}

impl Default for DecalProjector {
    fn default() -> Self {
        Self::new(Vec3::ZERO, Vec3::Z, Vec3::Y, Vec3::ONE)
    }
}

impl DecalProjector {
    /// Creates a decal projector centered at `position` of `size`, orienting its local `+Z` axis
    /// along the outward surface `normal` and `+Y` toward `up` (`normal_offset = 0.003`).
    pub fn new(position: Vec3, normal: Vec3, up: Vec3, size: Vec3) -> Self {
        let z_axis = normal.normalize_or(Vec3::Z);
        let up_clean = if up.is_finite() && up.cross(z_axis).length_squared() > 1e-6 {
            up.normalize_or(Vec3::Y)
        } else if z_axis.y.abs() < 0.99 {
            Vec3::Y
        } else {
            Vec3::NEG_Z
        };
        let x_axis = up_clean.cross(z_axis).normalize_or(Vec3::X);
        let y_axis = z_axis.cross(x_axis).normalize_or(Vec3::Y);
        let orientation = Quat::from_mat3(&Mat3::from_cols(x_axis, y_axis, z_axis)).normalize();
        Self {
            position,
            orientation,
            size: size.abs(),
            normal_offset: DEFAULT_DECAL_NORMAL_OFFSET,
        }
    }

    /// Rolls the decal counter-clockwise around its local `+Z` surface-normal axis by `radians`.
    #[inline]
    #[must_use]
    pub fn with_roll(mut self, radians: f32) -> Self {
        if radians.is_finite() {
            self.orientation = (self.orientation * Quat::from_rotation_z(radians)).normalize();
        }
        self
    }

    /// Sets the outward normal displacement distance (`0.003` by default).
    #[inline]
    #[must_use]
    pub fn with_normal_offset(mut self, normal_offset: f32) -> Self {
        if normal_offset.is_finite() {
            self.normal_offset = normal_offset;
        }
        self
    }

    /// Replaces the world-space `(width, height, depth)` projection box dimensions.
    #[inline]
    #[must_use]
    pub fn with_size(mut self, size: Vec3) -> Self {
        self.size = size.abs();
        self
    }

    /// Replaces the world-space projector center position.
    #[inline]
    #[must_use]
    pub const fn with_position(mut self, position: Vec3) -> Self {
        self.position = position;
        self
    }

    /// Replaces the world-space projector orientation quaternion.
    #[inline]
    #[must_use]
    pub fn with_orientation(mut self, orientation: Quat) -> Self {
        self.orientation = orientation.normalize();
        self
    }

    /// Unit outward `+Z` surface-normal direction of this projector in world space.
    #[inline]
    pub fn outward_normal(&self) -> Vec3 {
        (self.orientation * Vec3::Z).normalize_or(Vec3::Z)
    }
}

/// Three.js-style surface-projected decal geometry builder (`THREE.DecalGeometry` analogue).
#[derive(Clone, Copy, Debug)]
pub struct DecalGeometry;

/// Compositing mode of a screen-space projected [`Decal`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DecalMode {
    /// Standard alpha-blended albedo decal that paints its own lit color over the surface.
    #[default]
    Albedo,
    /// Porosity & wetness weathering decal using premultiplied-alpha compositing: darkens the
    /// underlying surface albedo without overwriting its texture, lowers effective roughness for
    /// wet specular and grazing Fresnel sheen, and optionally perturbs surface normals and
    /// deposits a subtle stain tint (water stains, damp plaster, oil slicks, moss streaks).
    Weathering,
}

/// Screen-space projected decal volume (`[-0.5, 0.5]^3` in local space) rendered over opaque
/// scene geometry by `relic-render`'s `DecalPass`.
///
/// The node's world transform defines the oriented projection box: `scale` sets `(width, height,
/// depth)`, `rotation` orients local `+Z` outward along the target surface normal, and
/// `position` centers the box. Projected UVs map local `x ∈ [-0.5, 0.5]` to `u ∈ [0, 1]` and
/// local `y ∈ [-0.5, 0.5]` to `v ∈ [1, 0]` (top-down image orientation).
#[derive(Clone, Debug, PartialEq)]
pub struct Decal {
    /// Human-readable scene-graph node name.
    pub name: String,
    /// Local transform defining the `[-0.5, 0.5]^3` projection box.
    pub transform: Transform,
    /// Albedo + alpha texture projected across the decal volume (in [`DecalMode::Weathering`],
    /// the alpha channel masks the weathering area and RGB tints any optional stain deposit).
    pub albedo_map: TextureId,
    /// **Linear** RGB color multiplier applied to `albedo_map` (default `[1.0, 1.0, 1.0]`).
    pub color: [f32; 3],
    /// Overall decal opacity in `0.0..=1.0` (default `1.0`).
    pub opacity: f32,
    /// Optional surface roughness hint in `0.0..=1.0` (default `None`).
    pub roughness: Option<f32>,
    /// Wetness darkening / sheen factor in `0.0..=1.0` (default `0.0`).
    pub wetness: f32,
    /// Grazing-angle normal fade strength in `0.0..=1.0` (default `0.35`; `0.0` disables angle
    /// fade, higher values fade out more aggressively as the surface normal diverges from the
    /// decal's local `±Z` axis).
    pub normal_fade: f32,
    /// Compositing mode ([`DecalMode::Albedo`] or [`DecalMode::Weathering`]).
    pub mode: DecalMode,
    /// Porosity albedo-darkening factor in `0.0..=1.0` used in [`DecalMode::Weathering`]
    /// (`0.0` = no darkening, `1.0` = deep porous moisture absorption).
    pub porosity: f32,
    /// Optional tinted stain / moss / grime deposit strength in `0.0..=1.0` used in
    /// [`DecalMode::Weathering`] (`0.0` = pure wetness/porosity darkening without overwriting
    /// base albedo).
    pub stain_opacity: f32,
    /// Optional tangent-space normal map (`srgb = false`) perturbing the surface normal during
    /// decal specular and weathering shading.
    pub normal_map: Option<TextureId>,
    /// Strength of tangent-space normal perturbation when [`Self::normal_map`] is bound
    /// (default `1.0`).
    pub normal_scale: f32,
    /// Initial scene-graph visibility of the decal node (default `true`).
    pub visible: bool,
}

impl Default for Decal {
    fn default() -> Self {
        Self {
            name: String::from("decal"),
            transform: Transform::IDENTITY,
            albedo_map: TextureId::from_raw(0),
            color: [1.0, 1.0, 1.0],
            opacity: 1.0,
            roughness: None,
            wetness: 0.0,
            normal_fade: 0.35,
            mode: DecalMode::Albedo,
            porosity: 0.0,
            stain_opacity: 0.0,
            normal_map: None,
            normal_scale: 1.0,
            visible: true,
        }
    }
}

impl Decal {
    /// Creates a new projected decal using `albedo_map` with unit box transform and full opacity.
    pub fn new(albedo_map: TextureId) -> Self {
        Self {
            albedo_map,
            ..Self::default()
        }
    }

    /// Creates a porosity & wetness weathering decal (`DecalMode::Weathering`) masked by
    /// `mask_map`'s alpha channel (`wetness = 0.8`, `porosity = 0.75`, `roughness = Some(0.08)`,
    /// `stain_opacity = 0.0`) so it darkens porous underlying surfaces and adds wet specular sheen
    /// without overwriting their base albedo.
    pub fn weathering(mask_map: TextureId) -> Self {
        Self {
            albedo_map: mask_map,
            mode: DecalMode::Weathering,
            wetness: 0.8,
            porosity: 0.75,
            roughness: Some(0.08),
            stain_opacity: 0.0,
            ..Self::default()
        }
    }

    /// Sets the scene-graph node name.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Sets the projection box transform.
    #[inline]
    #[must_use]
    pub const fn with_transform(mut self, transform: Transform) -> Self {
        self.transform = transform;
        self
    }

    /// Sets the projection box center position.
    #[inline]
    #[must_use]
    pub const fn with_position(mut self, position: Vec3) -> Self {
        self.transform.position = position;
        self
    }

    /// Sets the projection box center position from `(x, y, z)`.
    #[inline]
    #[must_use]
    pub const fn with_xyz(mut self, x: f32, y: f32, z: f32) -> Self {
        self.transform.position = Vec3::new(x, y, z);
        self
    }

    /// Sets the projection box orientation quaternion.
    #[inline]
    #[must_use]
    pub fn with_rotation(mut self, rotation: Quat) -> Self {
        self.transform.rotation = rotation.normalize();
        self
    }

    /// Sets the projection box scale (full `(width, height, depth)` of the `[-0.5, 0.5]^3` box).
    #[inline]
    #[must_use]
    pub const fn with_scale(mut self, scale: Vec3) -> Self {
        self.transform.scale = scale;
        self
    }

    /// Sets the projection box full `(width, height, depth)` dimensions.
    #[inline]
    #[must_use]
    pub fn with_size(mut self, width: f32, height: f32, depth: f32) -> Self {
        self.transform.scale = Vec3::new(width.abs(), height.abs(), depth.abs());
        self
    }

    /// Sets the projected albedo + alpha texture.
    #[inline]
    #[must_use]
    pub const fn with_albedo_map(mut self, albedo_map: TextureId) -> Self {
        self.albedo_map = albedo_map;
        self
    }

    /// Sets the **linear** RGB tint multiplier.
    #[inline]
    #[must_use]
    pub const fn with_color(mut self, color: [f32; 3]) -> Self {
        self.color = color;
        self
    }

    /// Sets the tint multiplier from an sRGB `0xRRGGBB` hex literal (decoded to linear RGB).
    #[inline]
    #[must_use]
    pub fn with_color_hex(mut self, hex_srgb: u32) -> Self {
        self.color = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Sets overall opacity in `0.0..=1.0`.
    #[inline]
    #[must_use]
    pub fn with_opacity(mut self, opacity: f32) -> Self {
        if opacity.is_finite() {
            self.opacity = opacity.clamp(0.0, 1.0);
        }
        self
    }

    /// Sets an optional surface roughness hint in `0.0..=1.0`.
    #[inline]
    #[must_use]
    pub fn with_roughness(mut self, roughness: f32) -> Self {
        if roughness.is_finite() {
            self.roughness = Some(roughness.clamp(0.0, 1.0));
        }
        self
    }

    /// Sets wetness darkening / sheen factor in `0.0..=1.0`.
    #[inline]
    #[must_use]
    pub fn with_wetness(mut self, wetness: f32) -> Self {
        if wetness.is_finite() {
            self.wetness = wetness.clamp(0.0, 1.0);
        }
        self
    }

    /// Sets grazing-angle normal fade strength in `0.0..=1.0`.
    #[inline]
    #[must_use]
    pub fn with_normal_fade(mut self, normal_fade: f32) -> Self {
        if normal_fade.is_finite() {
            self.normal_fade = normal_fade.clamp(0.0, 1.0);
        }
        self
    }

    /// Sets the decal compositing mode ([`DecalMode::Albedo`] or [`DecalMode::Weathering`]).
    #[inline]
    #[must_use]
    pub const fn with_mode(mut self, mode: DecalMode) -> Self {
        self.mode = mode;
        self
    }

    /// Sets porosity albedo-darkening strength in `0.0..=1.0` for [`DecalMode::Weathering`].
    #[inline]
    #[must_use]
    pub fn with_porosity(mut self, porosity: f32) -> Self {
        if porosity.is_finite() {
            self.porosity = porosity.clamp(0.0, 1.0);
        }
        self
    }

    /// Sets optional tinted stain / moss / grime deposit opacity in `0.0..=1.0` for
    /// [`DecalMode::Weathering`].
    #[inline]
    #[must_use]
    pub fn with_stain_opacity(mut self, stain_opacity: f32) -> Self {
        if stain_opacity.is_finite() {
            self.stain_opacity = stain_opacity.clamp(0.0, 1.0);
        }
        self
    }

    /// Attaches an optional tangent-space normal map (`srgb = false`) for surface normal
    /// perturbation.
    #[inline]
    #[must_use]
    pub const fn with_normal_map(mut self, normal_map: TextureId) -> Self {
        self.normal_map = Some(normal_map);
        self
    }

    /// Sets tangent-space normal perturbation strength (`0.0..=4.0`, default `1.0`).
    #[inline]
    #[must_use]
    pub fn with_normal_scale(mut self, normal_scale: f32) -> Self {
        if normal_scale.is_finite() {
            self.normal_scale = normal_scale.clamp(0.0, 4.0);
        }
        self
    }

    /// Sets initial scene-graph visibility of the decal node.
    #[inline]
    #[must_use]
    pub const fn with_visible(mut self, visible: bool) -> Self {
        self.visible = visible;
        self
    }
}

/// Stored scene entry for a projected [`Decal`] attached to a [`SceneGraph`](crate::SceneGraph)
/// node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecalEntry {
    /// Scene-graph node owning this decal's world transform and visibility.
    pub node: NodeId,
    /// Projected albedo + alpha texture.
    pub albedo_map: TextureId,
    /// **Linear** RGB tint multiplier.
    pub color: [f32; 3],
    /// Overall decal opacity in `0.0..=1.0`.
    pub opacity: f32,
    /// Optional surface roughness hint in `0.0..=1.0`.
    pub roughness: Option<f32>,
    /// Wetness darkening / sheen factor in `0.0..=1.0`.
    pub wetness: f32,
    /// Grazing-angle normal fade strength in `0.0..=1.0`.
    pub normal_fade: f32,
    /// Compositing mode ([`DecalMode::Albedo`] or [`DecalMode::Weathering`]).
    pub mode: DecalMode,
    /// Porosity albedo-darkening factor in `0.0..=1.0`.
    pub porosity: f32,
    /// Optional tinted stain deposit strength in `0.0..=1.0`.
    pub stain_opacity: f32,
    /// Optional tangent-space normal map for normal perturbation.
    pub normal_map: Option<TextureId>,
    /// Strength of tangent-space normal perturbation.
    pub normal_scale: f32,
}

impl DecalGeometry {
    /// Projects `projector` onto `target` transformed by `target_world`, returning a world-space
    /// [`Geometry::Custom`] decal mesh with `[0..=1]` planar UVs and outward normal offset.
    pub fn project(target: &MeshData, target_world: Mat4, projector: &DecalProjector) -> Geometry {
        Geometry::custom(decal_mesh(target, target_world, projector))
    }
}

#[derive(Clone, Copy)]
struct ClipVertex {
    proj_pos: Vec3,
    world_nrm: Vec3,
}

impl ClipVertex {
    #[inline]
    fn lerp(self, other: Self, t: f32) -> Self {
        Self {
            proj_pos: self.proj_pos.lerp(other.proj_pos, t),
            world_nrm: self.world_nrm.lerp(other.world_nrm, t),
        }
    }
}

#[derive(Clone, Copy)]
enum UnitCubePlane {
    PosX,
    NegX,
    PosY,
    NegY,
    PosZ,
    NegZ,
}

impl UnitCubePlane {
    const ALL: [Self; 6] = [
        Self::PosX,
        Self::NegX,
        Self::PosY,
        Self::NegY,
        Self::PosZ,
        Self::NegZ,
    ];

    /// Signed inward distance (`>= 0.0` inside `[-0.5, 0.5]^3`).
    #[inline]
    fn signed_distance(self, p: Vec3) -> f32 {
        match self {
            Self::PosX => 0.5 - p.x,
            Self::NegX => p.x + 0.5,
            Self::PosY => 0.5 - p.y,
            Self::NegY => p.y + 0.5,
            Self::PosZ => 0.5 - p.z,
            Self::NegZ => p.z + 0.5,
        }
    }
}

fn clip_polygon_against_plane(
    input: &[ClipVertex],
    plane: UnitCubePlane,
    out: &mut Vec<ClipVertex>,
) {
    out.clear();
    let Some(&last) = input.last() else {
        return;
    };
    if input.len() < 3 {
        return;
    }
    let mut prev = last;
    let mut d_prev = plane.signed_distance(prev.proj_pos);

    for &curr in input {
        let d_curr = plane.signed_distance(curr.proj_pos);
        let prev_in = d_prev >= 0.0;
        let curr_in = d_curr >= 0.0;
        if prev_in != curr_in {
            let denom = d_prev - d_curr;
            let t = if denom.abs() > 1e-12 {
                (d_prev / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            out.push(prev.lerp(curr, t));
        }
        if curr_in {
            out.push(curr);
        }
        prev = curr;
        d_prev = d_curr;
    }
}

/// Projects `projector` onto `target` (positioned in world space by `target_world`), clipping
/// front-facing overlapping triangles against the projector's `[-0.5, 0.5]^3` box via
/// Sutherland–Hodgman polygon clipping and returning a world-space [`MeshData`] (`<= 65,535` vertices).
///
/// For meshes with at least 24 triangles, `target.bvh()` accelerates candidate triangle gathering
/// in `O(log N)`.
pub fn decal_mesh(target: &MeshData, target_world: Mat4, projector: &DecalProjector) -> MeshData {
    let size = projector.size.abs();
    if target.is_empty()
        || !size.is_finite()
        || size.min_element() <= 1e-6
        || !projector.position.is_finite()
        || !projector.orientation.is_finite()
    {
        return MeshData::default();
    }

    let target_det = target_world.determinant();
    if !target_det.is_finite() || target_det.abs() <= 1e-12 {
        return MeshData::default();
    }

    let proj_rot = projector.orientation.normalize();
    let proj_to_world = Mat4::from_scale_rotation_translation(size, proj_rot, projector.position);
    if proj_to_world.determinant().abs() <= 1e-12 {
        return MeshData::default();
    }
    let world_to_proj = proj_to_world.inverse();
    let proj_outward = (proj_rot * Vec3::Z).normalize_or(Vec3::Z);

    let target_upper = Mat3::from_mat4(target_world);
    let upper_det = target_upper.determinant();
    if upper_det.abs() <= 1e-12 {
        return MeshData::default();
    }
    let flip_winding = upper_det < 0.0;
    let normal_to_world = target_upper.inverse().transpose();
    let normal_offset = if projector.normal_offset.is_finite() {
        projector.normal_offset
    } else {
        DEFAULT_DECAL_NORMAL_OFFSET
    };

    // Gather candidate triangles via O(log N) BVH AABB query on dense meshes.
    let tri_count = target.triangle_count();
    let mut candidate_faces = Vec::new();
    if tri_count >= DECAL_BVH_THRESHOLD {
        let proj_to_target = target_world.inverse() * proj_to_world;
        let unit_cube = Aabb::from_center_half(Vec3::ZERO, Vec3::splat(0.5));
        let mut local_query = transform_aabb(unit_cube, proj_to_target);
        local_query.min -= Vec3::splat(1e-4);
        local_query.max += Vec3::splat(1e-4);
        target.bvh().query_aabb(&local_query, &mut candidate_faces);
    } else {
        candidate_faces.extend(0..tri_count as u32);
    }

    let mut vertices: Vec<Vertex> = Vec::new();
    let mut indices: Vec<u16> = Vec::new();
    let mut poly_a = Vec::with_capacity(12);
    let mut poly_b = Vec::with_capacity(12);

    for &raw_face in &candidate_faces {
        let face_idx = raw_face as usize;
        let base_idx = face_idx.saturating_mul(3);
        let Some(tri) = target.indices.get(base_idx..base_idx + 3) else {
            continue;
        };
        let (i0, i1, i2) = if flip_winding {
            (tri[0] as usize, tri[2] as usize, tri[1] as usize)
        } else {
            (tri[0] as usize, tri[1] as usize, tri[2] as usize)
        };
        let (Some(&v0), Some(&v1), Some(&v2)) = (
            target.vertices.get(i0),
            target.vertices.get(i1),
            target.vertices.get(i2),
        ) else {
            continue;
        };

        let wp0 = target_world.transform_point3(Vec3::from(v0.pos));
        let wp1 = target_world.transform_point3(Vec3::from(v1.pos));
        let wp2 = target_world.transform_point3(Vec3::from(v2.pos));

        let face_nrm = (wp1 - wp0).cross(wp2 - wp0).normalize_or_zero();
        if face_nrm.dot(proj_outward) <= BACKFACE_DOT_CUTOFF {
            continue;
        }

        let q0 = world_to_proj.transform_point3(wp0);
        let q1 = world_to_proj.transform_point3(wp1);
        let q2 = world_to_proj.transform_point3(wp2);

        let tri_min = q0.min(q1).min(q2);
        let tri_max = q0.max(q1).max(q2);
        if tri_max.x < -0.5
            || tri_min.x > 0.5
            || tri_max.y < -0.5
            || tri_min.y > 0.5
            || tri_max.z < -0.5
            || tri_min.z > 0.5
        {
            continue;
        }

        let map_nrm = |raw: [f32; 3]| -> Vec3 {
            let n = (normal_to_world * Vec3::from(raw)).normalize_or(face_nrm);
            if n.dot(face_nrm) >= 0.0 { n } else { face_nrm }
        };

        poly_a.clear();
        poly_a.push(ClipVertex {
            proj_pos: q0,
            world_nrm: map_nrm(v0.normal),
        });
        poly_a.push(ClipVertex {
            proj_pos: q1,
            world_nrm: map_nrm(v1.normal),
        });
        poly_a.push(ClipVertex {
            proj_pos: q2,
            world_nrm: map_nrm(v2.normal),
        });

        for (p_idx, plane) in UnitCubePlane::ALL.into_iter().enumerate() {
            if p_idx % 2 == 0 {
                clip_polygon_against_plane(&poly_a, plane, &mut poly_b);
                if poly_b.len() < 3 {
                    poly_a.clear();
                    break;
                }
            } else {
                clip_polygon_against_plane(&poly_b, plane, &mut poly_a);
                if poly_a.len() < 3 {
                    break;
                }
            }
        }

        if poly_a.len() < 3 {
            continue;
        }
        if vertices.len().saturating_add(poly_a.len()) > MAX_DECAL_VERTICES {
            break;
        }

        let v_base = vertices.len() as u16;
        for cv in &poly_a {
            let cx = cv.proj_pos.x.clamp(-0.5, 0.5);
            let cy = cv.proj_pos.y.clamp(-0.5, 0.5);
            let u = (cx + 0.5).clamp(0.0, 1.0);
            let v = (0.5 - cy).clamp(0.0, 1.0);
            let nrm = cv.world_nrm.normalize_or(face_nrm);
            let world_pos = proj_to_world.transform_point3(cv.proj_pos) + nrm * normal_offset;
            vertices.push(Vertex::new(world_pos.to_array(), nrm.to_array(), [u, v]));
        }

        let p_root = Vec3::from(vertices[v_base as usize].pos);
        for k in 1..(poly_a.len() - 1) {
            let p_b = Vec3::from(vertices[v_base as usize + k].pos);
            let p_c = Vec3::from(vertices[v_base as usize + k + 1].pos);
            if (p_b - p_root).cross(p_c - p_root).length_squared() > 1e-14 {
                indices.push(v_base);
                indices.push(v_base + k as u16);
                indices.push(v_base + (k + 1) as u16);
            }
        }
    }

    MeshData::new(vertices, indices)
}

#[cfg(test)]
mod tests {
    use std::f32::consts::FRAC_PI_4;

    use super::*;
    use crate::geometry::{BoxGeometry, SphereGeometry};

    #[test]
    fn decal_projects_onto_curved_sphere_and_box_with_ccw_winding_valid_uvs_and_offset() {
        // 1. Curved UV sphere (r = 1.5, 32 segments -> > 1,200 triangles, exercises BVH broadphase!).
        let sphere = SphereGeometry::new(1.5, 32).to_mesh_data();
        assert!(sphere.triangle_count() >= DECAL_BVH_THRESHOLD);

        let sphere_center = Vec3::new(1.0, -0.5, 2.0);
        let sphere_world = Mat4::from_translation(sphere_center);
        let offset = 0.005_f32;
        let projector = DecalProjector::new(
            sphere_center + Vec3::new(0.0, 0.0, 1.5),
            Vec3::Z,
            Vec3::Y,
            Vec3::splat(0.6),
        )
        .with_roll(FRAC_PI_4)
        .with_normal_offset(offset);

        let sphere_decal = decal_mesh(&sphere, sphere_world, &projector);
        assert!(
            sphere_decal.triangle_count() >= 8,
            "expected curved multi-triangle decal patch, got {} tris",
            sphere_decal.triangle_count()
        );
        assert!(sphere.has_cached_bvh());
        assert!(sphere_decal.vertices.len() <= MAX_DECAL_VERTICES);

        let outward_z = projector.outward_normal();
        for v in &sphere_decal.vertices {
            assert!(
                (0.0..=1.0).contains(&v.uv[0]) && (0.0..=1.0).contains(&v.uv[1]),
                "UV out of [0..=1]: {:?}",
                v.uv
            );
            let wp = Vec3::from(v.pos);
            let radial = wp - sphere_center;
            // Every decal vertex sits outside the triangulated sphere chord (~1.488..1.500) + offset (0.005),
            // and strictly inside the 0.6 x 0.6 x 0.6 projector box + offset.
            assert!(
                radial.length() > 1.490 && radial.length() <= 1.5 + offset + 1e-3,
                "unexpected decal radius {}",
                radial.length()
            );
            assert!(
                Vec3::from(v.normal).dot(outward_z) > 0.05,
                "back-facing vertex normal leaked into decal"
            );
        }

        // Raycast across the projected curved decal patch to verify it sits `offset` in front of the sphere triangles.
        let sample_ray =
            crate::camera::Ray::new(sphere_center + Vec3::new(0.08, -0.06, 4.0), Vec3::NEG_Z);
        let decal_hit = sphere_decal
            .raycast(&sample_ray)
            .expect("ray hits curved decal");
        let sphere_hit = sphere
            .raycast_world(&sample_ray, sphere_world, false)
            .expect("ray hits underlying sphere");
        assert!(
            decal_hit.distance < sphere_hit.distance,
            "decal must sit in front of target surface ({} vs {})",
            decal_hit.distance,
            sphere_hit.distance
        );
        assert!(
            ((sphere_hit.distance - decal_hit.distance) - offset).abs() < 1.5e-3,
            "expected ~{offset} normal offset separation, got {}",
            sphere_hit.distance - decal_hit.distance
        );

        // Verify outward counter-clockwise triangle winding on every emitted triangle!
        for tri in sphere_decal.indices.as_chunks::<3>().0 {
            let a = Vec3::from(sphere_decal.vertices[tri[0] as usize].pos);
            let b = Vec3::from(sphere_decal.vertices[tri[1] as usize].pos);
            let c = Vec3::from(sphere_decal.vertices[tri[2] as usize].pos);
            let tri_n = (b - a).cross(c - a).normalize_or_zero();
            assert!(
                tri_n.dot(outward_z) > 0.05,
                "triangle winding is not outward CCW: dot={}",
                tri_n.dot(outward_z)
            );
        }

        // 2. Flat BoxGeometry (12 triangles -> direct path): 0.6 x 0.6 x 0.6 decal centered on +Z face of 2x2x2 cube.
        let cube = BoxGeometry::cube(2.0).to_mesh_data();
        let box_proj =
            DecalProjector::new(Vec3::new(0.0, 0.0, 1.0), Vec3::Z, Vec3::Y, Vec3::splat(0.6));
        let box_geom = DecalGeometry::project(&cube, Mat4::IDENTITY, &box_proj);
        let box_decal = box_geom.to_mesh_data();
        assert!(box_decal.triangle_count() >= 2);
        let aabb = box_decal.local_aabb().expect("box decal aabb");
        assert!((aabb.min.x - -0.3).abs() < 1e-4);
        assert!((aabb.max.x - 0.3).abs() < 1e-4);
        assert!((aabb.min.y - -0.3).abs() < 1e-4);
        assert!((aabb.max.y - 0.3).abs() < 1e-4);
        assert!((aabb.min.z - (1.0 + DEFAULT_DECAL_NORMAL_OFFSET)).abs() < 1e-5);
        assert!((aabb.max.z - (1.0 + DEFAULT_DECAL_NORMAL_OFFSET)).abs() < 1e-5);

        // Miss test: projector placed far away yields an empty MeshData cleanly.
        let miss_proj = box_proj.with_position(Vec3::new(0.0, 0.0, 5.0));
        assert!(decal_mesh(&cube, Mat4::IDENTITY, &miss_proj).is_empty());

        // Mirrored negative-scale target_world preserves outward CCW winding on projected decals.
        let mirrored_world = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
        let mirrored_decal = decal_mesh(&cube, mirrored_world, &box_proj);
        assert!(mirrored_decal.triangle_count() >= 2);
        for tri in mirrored_decal.indices.as_chunks::<3>().0 {
            let a = Vec3::from(mirrored_decal.vertices[tri[0] as usize].pos);
            let b = Vec3::from(mirrored_decal.vertices[tri[1] as usize].pos);
            let c = Vec3::from(mirrored_decal.vertices[tri[2] as usize].pos);
            assert!((b - a).cross(c - a).z > 0.0);
        }
    }
}
