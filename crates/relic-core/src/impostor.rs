//! Octahedral and hemioctahedral multi-view foliage/prop impostors ([`OctahedralImpostor`],
//! [`ImpostorAtlas`], [`OctahedralMode`], [`oct_encode`], [`oct_decode`]).
//!
//! Parameterizes viewing directions over either the upper `+Y` hemisphere
//! ([`OctahedralMode::Hemioctahedral`], doubling angular density for ground-planted trees and
//! props) or the full unit sphere ([`OctahedralMode::FullOctahedral`]), bakes multi-view
//! `albedo + alpha` and `object_normal + depth` atlases on the CPU with `2×` supersampling and
//! border dilation, and computes 3-cell simplex barycentric blend weights for pop-free view
//! interpolation with parallax and per-pixel depth/normal perturbation on the GPU.

mod bake;

use std::sync::Arc;

use glam::{Quat, Vec2, Vec3};

use crate::color::{hex_rgb, srgb_to_linear};
use crate::geometry::MeshData;
use crate::scene::{NodeId, Transform};
use crate::texture::{Texture2D, TextureFilter, TextureWrap};
use crate::world::{Group, Scene};

/// Default octahedral view grid resolution per axis (`8 × 8` = `64` views).
pub const DEFAULT_IMPOSTOR_GRID_SIZE: u32 = 8;
/// Minimum octahedral view grid resolution per axis (`2 × 2` = `4` views).
pub const MIN_IMPOSTOR_GRID_SIZE: u32 = 2;
/// Maximum octahedral view grid resolution per axis (`16 × 16` = `256` views).
pub const MAX_IMPOSTOR_GRID_SIZE: u32 = 16;

/// Default texel resolution per octahedral view tile (`64 × 64` texels per view).
pub const DEFAULT_IMPOSTOR_TILE_SIZE: u32 = 64;
/// Minimum texel resolution per octahedral view tile (`8 × 8` texels).
pub const MIN_IMPOSTOR_TILE_SIZE: u32 = 8;
/// Maximum texel resolution per octahedral view tile (`256 × 256` texels).
pub const MAX_IMPOSTOR_TILE_SIZE: u32 = 256;

/// Encodes a 3D unit direction (`+Y` pole) onto full-octahedral coordinates in `[-1.0, 1.0]²`.
///
/// Non-unit inputs are normalized first; zero or non-finite inputs fall back to `+Y` (`(0, 0)`).
#[inline]
#[must_use]
pub fn oct_encode(dir: Vec3) -> Vec2 {
    let d = sanitize_unit_dir(dir);
    let inv_l1 = 1.0 / (d.x.abs() + d.y.abs() + d.z.abs()).max(1e-12);
    let mut ox = d.x * inv_l1;
    let mut oz = d.z * inv_l1;
    if d.y < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sz = if oz >= 0.0 { 1.0 } else { -1.0 };
        let nx = (1.0 - oz.abs()) * sx;
        let nz = (1.0 - ox.abs()) * sz;
        ox = nx;
        oz = nz;
    }
    Vec2::new(ox.clamp(-1.0, 1.0), oz.clamp(-1.0, 1.0))
}

/// Decodes full-octahedral coordinates in `[-1.0, 1.0]²` (`+Y` pole) back to a unit 3D vector.
#[inline]
#[must_use]
pub fn oct_decode(oct: Vec2) -> Vec3 {
    let ex = clamp_finite(oct.x, -1.0, 1.0, 0.0);
    let ez = clamp_finite(oct.y, -1.0, 1.0, 0.0);
    let mut nx = ex;
    let mut nz = ez;
    let ny = 1.0 - ex.abs() - ez.abs();
    let t = (-ny).max(0.0);
    nx += if nx >= 0.0 { -t } else { t };
    nz += if nz >= 0.0 { -t } else { t };
    Vec3::new(nx, ny, nz).try_normalize().unwrap_or(Vec3::Y)
}

/// Encodes an upper-hemisphere (`dir.y >= 0.0`) 3D direction onto hemioctahedral coordinates in
/// `[-1.0, 1.0]²` with 100% square coverage.
///
/// Directions below the horizon (`dir.y < 0.0`) clamp smoothly onto the horizon equator (`y = 0`).
#[inline]
#[must_use]
pub fn hemi_oct_encode(dir: Vec3) -> Vec2 {
    let raw = if dir.is_finite() { dir } else { Vec3::Y };
    let clamped = Vec3::new(raw.x, raw.y.max(0.0), raw.z);
    let d = clamped.try_normalize().unwrap_or(Vec3::Y);
    let inv_l1 = 1.0 / (d.x.abs() + d.y + d.z.abs()).max(1e-12);
    let ox = d.x * inv_l1;
    let oz = d.z * inv_l1;
    Vec2::new((ox + oz).clamp(-1.0, 1.0), (ox - oz).clamp(-1.0, 1.0))
}

/// Decodes hemioctahedral coordinates in `[-1.0, 1.0]²` back to an upper-hemisphere (`y >= 0`)
/// unit 3D vector.
#[inline]
#[must_use]
pub fn hemi_oct_decode(oct: Vec2) -> Vec3 {
    let u = clamp_finite(oct.x, -1.0, 1.0, 0.0);
    let v = clamp_finite(oct.y, -1.0, 1.0, 0.0);
    let dx = 0.5 * (u + v);
    let dz = 0.5 * (u - v);
    let dy = (1.0 - dx.abs() - dz.abs()).max(0.0);
    Vec3::new(dx, dy, dz).try_normalize().unwrap_or(Vec3::Y)
}

/// Builds the right-handed orthonormal capture basis `(right, up, forward)` for an octahedral
/// view direction `dir` (pointing from object center toward the capture camera).
#[inline]
#[must_use]
pub fn impostor_cell_basis(dir: Vec3) -> (Vec3, Vec3, Vec3) {
    let forward = sanitize_unit_dir(dir);
    let raw_right = Vec3::Y.cross(forward);
    let right = if raw_right.length_squared() > 1e-8 {
        raw_right.normalize()
    } else {
        Vec3::X
    };
    let up = forward.cross(right).try_normalize().unwrap_or(Vec3::NEG_Z);
    (right, up, forward)
}

/// Spherical parameterization of an [`ImpostorAtlas`] view grid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OctahedralMode {
    /// Upper hemisphere (`dir.y >= 0`, `+Y` zenith pole): doubles angular texel density for trees,
    /// foliage, rocks, and ground props viewed from above or horizontally.
    #[default]
    Hemioctahedral,
    /// Full unit sphere (`4π` steradians): supports arbitrary view directions including from below.
    FullOctahedral,
}

/// 3-cell simplex grid lookup and barycentric weights for blending adjacent octahedral views.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OctahedralBlend {
    /// Grid cell coordinates `[cell_x, cell_y]` (`0..grid_size`) of the 3 active simplex vertices.
    pub cells: [[u32; 2]; 3],
    /// Non-negative barycentric blend weights summing to `1.0`.
    pub weights: [f32; 3],
}

impl OctahedralMode {
    /// Encodes a 3D view direction into normalized `[0.0, 1.0]²` octahedral grid parameters.
    #[inline]
    #[must_use]
    pub fn encode_uv(self, dir: Vec3) -> Vec2 {
        let signed = match self {
            Self::Hemioctahedral => hemi_oct_encode(dir),
            Self::FullOctahedral => oct_encode(dir),
        };
        0.5 * signed + Vec2::splat(0.5)
    }

    /// Decodes normalized `[0.0, 1.0]²` octahedral grid parameters into a unit 3D view direction.
    #[inline]
    #[must_use]
    pub fn decode_uv(self, uv: Vec2) -> Vec3 {
        let signed = uv.clamp(Vec2::ZERO, Vec2::ONE) * 2.0 - Vec2::ONE;
        match self {
            Self::Hemioctahedral => hemi_oct_decode(signed),
            Self::FullOctahedral => oct_decode(signed),
        }
    }

    /// Unit 3D capture view direction (from object center toward virtual camera) of grid tile
    /// `(cell_x, cell_y)` in an `N × N` (`grid_size`) node-spanning octahedral grid.
    #[inline]
    #[must_use]
    pub fn cell_direction(self, grid_size: u32, cell_x: u32, cell_y: u32) -> Vec3 {
        let n = grid_size.clamp(MIN_IMPOSTOR_GRID_SIZE, MAX_IMPOSTOR_GRID_SIZE);
        let denom = (n - 1) as f32;
        let uv = Vec2::new(
            (cell_x.min(n - 1) as f32) / denom,
            (cell_y.min(n - 1) as f32) / denom,
        );
        self.decode_uv(uv)
    }

    /// Orthonormal capture basis `(right, up, dir)` of grid tile `(cell_x, cell_y)`.
    #[inline]
    #[must_use]
    pub fn cell_frame(self, grid_size: u32, cell_x: u32, cell_y: u32) -> (Vec3, Vec3, Vec3) {
        impostor_cell_basis(self.cell_direction(grid_size, cell_x, cell_y))
    }

    /// Computes the 3 simplex grid cells and continuous barycentric weights for local view
    /// direction `dir` across an `N × N` (`grid_size`) octahedral atlas.
    #[inline]
    #[must_use]
    pub fn sample_blend(self, dir: Vec3, grid_size: u32) -> OctahedralBlend {
        let n = grid_size.clamp(MIN_IMPOSTOR_GRID_SIZE, MAX_IMPOSTOR_GRID_SIZE);
        let max_base = n - 2;
        let uv = self.encode_uv(dir);
        let scaled = uv * (n - 1) as f32;
        let bx = (scaled.x.floor().max(0.0) as u32).min(max_base);
        let by = (scaled.y.floor().max(0.0) as u32).min(max_base);
        let fx = (scaled.x - bx as f32).clamp(0.0, 1.0);
        let fy = (scaled.y - by as f32).clamp(0.0, 1.0);

        if fx >= fy {
            OctahedralBlend {
                cells: [[bx, by], [bx + 1, by], [bx + 1, by + 1]],
                weights: [1.0 - fx, fx - fy, fy],
            }
        } else {
            OctahedralBlend {
                cells: [[bx, by], [bx, by + 1], [bx + 1, by + 1]],
                weights: [1.0 - fy, fy - fx, fx],
            }
        }
    }
}

/// Configuration for CPU multi-view [`ImpostorAtlas`] baking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImpostorBakeConfig {
    /// Hemioctahedral (`+Y` hemisphere) or full-octahedral view parameterization.
    pub mode: OctahedralMode,
    /// Number of tiles per axis (`2..=16`, default [`DEFAULT_IMPOSTOR_GRID_SIZE`] = `8`).
    pub grid_size: u32,
    /// Texel width and height of each tile (`8..=256`, default [`DEFAULT_IMPOSTOR_TILE_SIZE`] = `64`).
    pub tile_size: u32,
    /// Supersampling factor per axis during orthographic rasterization (`1..=4`, default `2`).
    pub supersample: u32,
    /// Number of 8-connected RGB + normal/depth edge-dilation passes into `alpha == 0` texels
    /// (`0..=8`, default `2`) preventing dark bilinear fringes and depth border artifacts.
    pub dilate_texels: u32,
}

impl Default for ImpostorBakeConfig {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl ImpostorBakeConfig {
    /// Creates a default `8 × 8` hemioctahedral bake config with `64 × 64` tiles (`512 × 512` atlas),
    /// `2×` supersampling, and `2`-texel border dilation.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            mode: OctahedralMode::Hemioctahedral,
            grid_size: DEFAULT_IMPOSTOR_GRID_SIZE,
            tile_size: DEFAULT_IMPOSTOR_TILE_SIZE,
            supersample: 2,
            dilate_texels: 2,
        }
    }

    /// Sets the spherical parameterization mode.
    #[inline]
    #[must_use]
    pub const fn with_mode(mut self, mode: OctahedralMode) -> Self {
        self.mode = mode;
        self
    }

    /// Sets the view grid resolution per axis (`2..=16`).
    #[inline]
    #[must_use]
    pub const fn with_grid_size(mut self, grid_size: u32) -> Self {
        self.grid_size = grid_size;
        self
    }

    /// Sets the square texel resolution per view tile (`8..=256`).
    #[inline]
    #[must_use]
    pub const fn with_tile_size(mut self, tile_size: u32) -> Self {
        self.tile_size = tile_size;
        self
    }

    /// Sets the per-axis rasterization supersampling factor (`1..=4`).
    #[inline]
    #[must_use]
    pub const fn with_supersample(mut self, supersample: u32) -> Self {
        self.supersample = supersample;
        self
    }

    /// Sets the number of edge dilation passes (`0..=8`).
    #[inline]
    #[must_use]
    pub const fn with_dilate_texels(mut self, dilate_texels: u32) -> Self {
        self.dilate_texels = dilate_texels;
        self
    }

    /// Returns a clamped, valid configuration.
    #[inline]
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            mode: self.mode,
            grid_size: self
                .grid_size
                .clamp(MIN_IMPOSTOR_GRID_SIZE, MAX_IMPOSTOR_GRID_SIZE),
            tile_size: self
                .tile_size
                .clamp(MIN_IMPOSTOR_TILE_SIZE, MAX_IMPOSTOR_TILE_SIZE),
            supersample: self.supersample.clamp(1, 4),
            dilate_texels: self.dilate_texels.min(8),
        }
    }
}

/// One source mesh part (such as a tree trunk, branch cluster, or foliage canopy) fed into
/// [`ImpostorAtlas::bake_parts`].
#[derive(Clone, Debug)]
pub struct ImpostorBakePart {
    /// Triangle geometry of this part.
    pub mesh: MeshData,
    /// Local transform of this part within the prop/tree.
    pub transform: Transform,
    /// **Linear** RGB base albedo tint.
    pub color: [f32; 3],
    /// Optional albedo + alpha texture sampled at vertex UVs during baking.
    pub albedo_map: Option<Arc<Texture2D>>,
    /// Alpha-cutout threshold (`0.0..=1.0`, default `0.0` untextured or `0.5` with `albedo_map`).
    pub alpha_cutoff: f32,
    /// Whether back-facing triangles are rasterized with flipped normals (default `false`).
    pub double_sided: bool,
}

impl ImpostorBakePart {
    /// Creates a bake part with **linear** RGB `color` at [`Transform::IDENTITY`].
    #[inline]
    #[must_use]
    pub fn new(mesh: MeshData, color: [f32; 3]) -> Self {
        Self {
            mesh,
            transform: Transform::IDENTITY,
            color,
            albedo_map: None,
            alpha_cutoff: 0.0,
            double_sided: false,
        }
    }

    /// Creates a bake part from an sRGB `0xRRGGBB` hex literal.
    #[inline]
    #[must_use]
    pub fn from_hex(mesh: MeshData, hex_srgb: u32) -> Self {
        Self::new(mesh, srgb_to_linear(hex_rgb(hex_srgb)))
    }

    /// Replaces the local [`Transform`] of this part.
    #[inline]
    #[must_use]
    pub const fn with_transform(mut self, transform: Transform) -> Self {
        self.transform = transform;
        self
    }

    /// Sets the local `(x, y, z)` translation of this part.
    #[inline]
    #[must_use]
    pub const fn with_xyz(mut self, x: f32, y: f32, z: f32) -> Self {
        self.transform.position = Vec3::new(x, y, z);
        self
    }

    /// Binds an albedo + alpha cutout [`Texture2D`] and `alpha_cutoff` (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn with_texture(mut self, texture: Arc<Texture2D>, alpha_cutoff: f32) -> Self {
        self.albedo_map = Some(texture);
        self.alpha_cutoff = clamp_finite(alpha_cutoff, 0.0, 1.0, 0.5);
        self
    }

    /// Enables or disables two-sided triangle rasterization (useful for leaf cards).
    #[inline]
    #[must_use]
    pub const fn with_double_sided(mut self, double_sided: bool) -> Self {
        self.double_sided = double_sided;
        self
    }
}

/// Multi-view octahedral impostor texture pair (`albedo + alpha` and `object_normal + depth`) plus
/// local bounding-sphere metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct ImpostorAtlas {
    /// sRGB `RGBA8` atlas (`grid_size * tile_size` square): base color RGB + coverage alpha.
    pub albedo_alpha: Texture2D,
    /// Linear `RGBA8` atlas (`grid_size * tile_size` square): `0.5 * object_normal + 0.5` in RGB
    /// and normalized view-ray depth (`0.5` = bounding-sphere center plane) in A.
    pub normal_depth: Texture2D,
    /// Hemioctahedral or full-octahedral grid parameterization.
    pub mode: OctahedralMode,
    /// Number of tiles per axis (`2..=16`).
    pub grid_size: u32,
    /// Texel width/height of a single tile (`atlas_width / grid_size`).
    pub tile_size: u32,
    /// Local-space bounding-sphere center of the baked asset.
    pub center: Vec3,
    /// Local-space bounding-sphere radius (`> 0.0`) of the baked asset.
    pub radius: f32,
}

impl ImpostorAtlas {
    /// Bakes a single [`MeshData`] with **linear** RGB `color` into an octahedral [`ImpostorAtlas`].
    #[must_use]
    pub fn bake_mesh(mesh: &MeshData, color: [f32; 3], config: ImpostorBakeConfig) -> Self {
        let part = ImpostorBakePart::new(mesh.clone(), color);
        Self::bake_parts(&[part], config)
    }

    /// Bakes a multi-part asset (e.g. trunk + branches + leaf canopy) into an [`ImpostorAtlas`].
    #[must_use]
    pub fn bake_parts(parts: &[ImpostorBakePart], config: ImpostorBakeConfig) -> Self {
        bake::bake_impostor_atlas(parts, config.sanitized())
    }

    /// Wraps pre-baked `albedo_alpha` (sRGB) and `normal_depth` (linear) atlas textures.
    #[must_use]
    pub fn from_textures(
        mut albedo_alpha: Texture2D,
        mut normal_depth: Texture2D,
        mode: OctahedralMode,
        grid_size: u32,
        center: Vec3,
        radius: f32,
    ) -> Self {
        let g = grid_size.clamp(MIN_IMPOSTOR_GRID_SIZE, MAX_IMPOSTOR_GRID_SIZE);
        let tile_size = (albedo_alpha.width() / g).max(1);
        albedo_alpha = albedo_alpha
            .with_wrap(TextureWrap::ClampToEdge)
            .with_filter(TextureFilter::Linear)
            .with_generate_mipmaps(false);
        normal_depth = normal_depth
            .with_wrap(TextureWrap::ClampToEdge)
            .with_filter(TextureFilter::Linear)
            .with_generate_mipmaps(false);
        Self {
            albedo_alpha,
            normal_depth,
            mode,
            grid_size: g,
            tile_size,
            center: if center.is_finite() {
                center
            } else {
                Vec3::ZERO
            },
            radius: clamp_finite(radius, 1e-3, 1e5, 1.0),
        }
    }

    /// Total pixel width (and height) of the square atlas (`grid_size * tile_size`).
    #[inline]
    #[must_use]
    pub fn atlas_resolution(&self) -> u32 {
        self.albedo_alpha.width()
    }
}

/// One placed world-space instance of an [`OctahedralImpostor`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImpostorInstance {
    /// Translation relative to the owning [`OctahedralImpostor`]'s node (usually world space).
    pub position: Vec3,
    /// Uniform scale multiplier applied to [`ImpostorAtlas::radius`] (`> 0.0`, default `1.0`).
    pub scale: f32,
    /// Local/world orientation of the instance (default [`Quat::IDENTITY`]).
    pub rotation: Quat,
    /// **Linear** RGB per-instance albedo tint (default `[1.0, 1.0, 1.0]`).
    pub tint: [f32; 3],
}

impl Default for ImpostorInstance {
    #[inline]
    fn default() -> Self {
        Self::new(Vec3::ZERO)
    }
}

impl ImpostorInstance {
    /// Creates an upright unit-scale instance at `position`.
    #[inline]
    #[must_use]
    pub const fn new(position: Vec3) -> Self {
        Self {
            position,
            scale: 1.0,
            rotation: Quat::IDENTITY,
            tint: [1.0, 1.0, 1.0],
        }
    }

    /// Creates an upright unit-scale instance at `(x, y, z)`.
    #[inline]
    #[must_use]
    pub const fn from_xyz(x: f32, y: f32, z: f32) -> Self {
        Self::new(Vec3::new(x, y, z))
    }

    /// Sets the uniform scale multiplier (`> 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_scale(mut self, scale: f32) -> Self {
        self.scale = scale;
        self
    }

    /// Sets a Y-axis yaw rotation in `radians`.
    #[inline]
    #[must_use]
    pub fn with_yaw(mut self, radians: f32) -> Self {
        self.rotation = Quat::from_rotation_y(if radians.is_finite() { radians } else { 0.0 });
        self
    }

    /// Replaces the instance's 3D [`Quat`] orientation.
    #[inline]
    #[must_use]
    pub const fn with_rotation(mut self, rotation: Quat) -> Self {
        self.rotation = rotation;
        self
    }

    /// Sets the **linear** RGB per-instance albedo tint.
    #[inline]
    #[must_use]
    pub const fn with_tint(mut self, tint: [f32; 3]) -> Self {
        self.tint = tint;
        self
    }

    /// Sets the per-instance albedo tint from an sRGB `0xRRGGBB` hex literal.
    #[inline]
    #[must_use]
    pub fn with_tint_hex(mut self, hex_srgb: u32) -> Self {
        self.tint = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }
}

/// Hardware-instanced octahedral impostor batch attachable to a [`Scene`].
#[derive(Clone, Debug, PartialEq)]
pub struct OctahedralImpostor {
    /// Debug node name.
    pub name: String,
    /// Shared multi-view octahedral atlas.
    pub atlas: Arc<ImpostorAtlas>,
    /// Placed instances drawn as single camera-facing parallax quads.
    pub instances: Vec<ImpostorInstance>,
    /// Local transform of the batch node.
    pub transform: Transform,
    /// Coverage alpha threshold (`0.01..=0.99`, default `0.38`) applied to the 3-cell blended alpha.
    pub alpha_cutoff: f32,
    /// Ray-plane parallax UV offset strength (`0.0..=1.5`, default `0.55`).
    pub parallax_strength: f32,
    /// `@builtin(frag_depth)` 3D depth perturbation scale (`0.0..=2.0`, default `1.0`).
    pub depth_scale: f32,
    /// Surface roughness (`0.04..=1.0`, default `0.78`).
    pub roughness: f32,
    /// Backlit foliage subsurface translucency (`0.0..=1.0`, default `0.28`).
    pub translucency: f32,
    /// Whether instances sample directional CSM shadows (default `true`).
    pub receive_shadow: bool,
    /// Whether off-camera instances are sphere-culled against the camera frustum (default `true`).
    pub frustum_culled: bool,
    /// Whether adjacent octahedral views are smoothly 3-cell barycentric interpolated (`true`,
    /// default) rather than snapped to the single nearest view cell (`false`).
    pub blend_views: bool,
}

impl OctahedralImpostor {
    /// Creates an instanced octahedral impostor batch from `atlas` and `instances`.
    #[must_use]
    pub fn new(atlas: Arc<ImpostorAtlas>, instances: Vec<ImpostorInstance>) -> Self {
        Self {
            name: String::from("octahedral_impostor"),
            atlas,
            instances,
            transform: Transform::IDENTITY,
            alpha_cutoff: 0.38,
            parallax_strength: 0.55,
            depth_scale: 1.0,
            roughness: 0.78,
            translucency: 0.28,
            receive_shadow: true,
            frustum_culled: true,
            blend_views: true,
        }
    }

    /// Convenience constructor for a single impostor placed at `position`.
    #[must_use]
    pub fn single(atlas: Arc<ImpostorAtlas>, position: Vec3) -> Self {
        Self::new(atlas, vec![ImpostorInstance::new(position)])
    }

    /// Sets the debug node name.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Replaces the batch node's local [`Transform`].
    #[inline]
    #[must_use]
    pub const fn with_transform(mut self, transform: Transform) -> Self {
        self.transform = transform;
        self
    }

    /// Sets the blended silhouette alpha cutoff (`0.01..=0.99`).
    #[inline]
    #[must_use]
    pub const fn with_alpha_cutoff(mut self, alpha_cutoff: f32) -> Self {
        self.alpha_cutoff = alpha_cutoff;
        self
    }

    /// Sets the ray-plane parallax UV shift strength (`0.0..=1.5`).
    #[inline]
    #[must_use]
    pub const fn with_parallax_strength(mut self, strength: f32) -> Self {
        self.parallax_strength = strength;
        self
    }

    /// Sets the per-pixel `@builtin(frag_depth)` 3D depth perturbation scale (`0.0..=2.0`).
    #[inline]
    #[must_use]
    pub const fn with_depth_scale(mut self, scale: f32) -> Self {
        self.depth_scale = scale;
        self
    }

    /// Sets surface roughness (`0.04..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_roughness(mut self, roughness: f32) -> Self {
        self.roughness = roughness;
        self
    }

    /// Sets backlit foliage subsurface translucency (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_translucency(mut self, translucency: f32) -> Self {
        self.translucency = translucency;
        self
    }

    /// Enables or disables directional CSM shadow reception.
    #[inline]
    #[must_use]
    pub const fn with_receive_shadow(mut self, receive_shadow: bool) -> Self {
        self.receive_shadow = receive_shadow;
        self
    }

    /// Enables or disables per-instance camera frustum sphere culling.
    #[inline]
    #[must_use]
    pub const fn with_frustum_culled(mut self, frustum_culled: bool) -> Self {
        self.frustum_culled = frustum_culled;
        self
    }

    /// Enables 3-cell simplex barycentric view interpolation (`true`, default) or snaps to the
    /// single nearest octahedral view tile (`false`).
    #[inline]
    #[must_use]
    pub const fn with_blend_views(mut self, blend_views: bool) -> Self {
        self.blend_views = blend_views;
        self
    }
}

/// Stored [`OctahedralImpostor`] attachment on a [`Scene`] node.
#[derive(Clone, Debug, PartialEq)]
pub struct OctahedralImpostorEntry {
    /// Owning scene-graph node.
    pub node: NodeId,
    /// Shared multi-view octahedral atlas.
    pub atlas: Arc<ImpostorAtlas>,
    /// Placed instances under `node`.
    pub instances: Vec<ImpostorInstance>,
    /// Blended silhouette alpha cutoff (`0.01..=0.99`).
    pub alpha_cutoff: f32,
    /// Ray-plane parallax UV shift strength (`0.0..=1.5`).
    pub parallax_strength: f32,
    /// `@builtin(frag_depth)` 3D depth perturbation scale (`0.0..=2.0`).
    pub depth_scale: f32,
    /// Surface roughness (`0.04..=1.0`).
    pub roughness: f32,
    /// Backlit foliage translucency (`0.0..=1.0`).
    pub translucency: f32,
    /// Whether instances sample directional CSM shadows.
    pub receive_shadow: bool,
    /// Whether off-camera instances are sphere-culled against the camera frustum.
    pub frustum_culled: bool,
    /// Whether adjacent octahedral views are 3-cell barycentric interpolated (`true`) or snapped
    /// to the nearest cell (`false`).
    pub blend_views: bool,
}

impl Scene {
    /// Adds a root [`OctahedralImpostor`] batch and returns its [`NodeId`].
    pub fn add_impostor(&mut self, impostor: OctahedralImpostor) -> NodeId {
        self.push_impostor_entry(None, impostor)
    }

    /// Adds an [`OctahedralImpostor`] batch as a child of `parent` and returns its [`NodeId`].
    pub fn add_impostor_to(&mut self, parent: Group, impostor: OctahedralImpostor) -> NodeId {
        self.push_impostor_entry(Some(parent), impostor)
    }

    fn push_impostor_entry(&mut self, parent: Option<Group>, imp: OctahedralImpostor) -> NodeId {
        let node = match parent {
            Some(p) => self.graph_mut().add_child(p, imp.name, imp.transform),
            None => self.graph_mut().add_root(imp.name, imp.transform),
        };
        self.impostors.push(OctahedralImpostorEntry {
            node,
            atlas: imp.atlas,
            instances: imp.instances,
            alpha_cutoff: clamp_finite(imp.alpha_cutoff, 0.01, 0.99, 0.38),
            parallax_strength: clamp_finite(imp.parallax_strength, 0.0, 1.5, 0.55),
            depth_scale: clamp_finite(imp.depth_scale, 0.0, 2.0, 1.0),
            roughness: clamp_finite(imp.roughness, 0.04, 1.0, 0.78),
            translucency: clamp_finite(imp.translucency, 0.0, 1.0, 0.28),
            receive_shadow: imp.receive_shadow,
            frustum_culled: imp.frustum_culled,
            blend_views: imp.blend_views,
        });
        node
    }

    /// Registered [`OctahedralImpostorEntry`] batches.
    #[inline]
    pub fn impostors(&self) -> &[OctahedralImpostorEntry] {
        &self.impostors
    }

    /// Looks up the [`OctahedralImpostorEntry`] attached to `id`.
    #[inline]
    pub fn impostor(&self, id: NodeId) -> Option<&OctahedralImpostorEntry> {
        self.impostors.iter().find(|e| e.node == id)
    }

    /// Mutable access to the [`OctahedralImpostorEntry`] attached to `id`.
    #[inline]
    pub fn impostor_mut(&mut self, id: NodeId) -> Option<&mut OctahedralImpostorEntry> {
        self.impostors.iter_mut().find(|e| e.node == id)
    }

    /// Removes all [`OctahedralImpostorEntry`] batches (preserving vector capacity).
    pub fn clear_impostors(&mut self) {
        self.impostors.clear();
    }
}

#[inline]
fn sanitize_unit_dir(dir: Vec3) -> Vec3 {
    if !dir.is_finite() {
        return Vec3::Y;
    }
    dir.try_normalize().unwrap_or(Vec3::Y)
}

#[inline]
pub(super) fn clamp_finite(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{cone_mesh, cylinder_mesh};

    #[test]
    fn oct_and_hemi_oct_roundtrip_and_3_cell_barycentric_weights_are_continuous() {
        let count = 2048_usize;
        let golden = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
        for i in 0..count {
            let y = 1.0 - (2.0 * i as f32 + 1.0) / count as f32;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden * i as f32;
            let dir = Vec3::new(theta.cos() * r, y, theta.sin() * r);

            let full = oct_decode(oct_encode(dir));
            assert!(
                full.distance(dir) < 1e-5,
                "oct roundtrip failed for {dir:?}: got {full:?}"
            );

            if y >= 0.0 {
                let hemi = hemi_oct_decode(hemi_oct_encode(dir));
                assert!(
                    hemi.distance(dir) < 1e-5,
                    "hemi_oct roundtrip failed for {dir:?}: got {hemi:?}"
                );
            }

            for mode in [
                OctahedralMode::Hemioctahedral,
                OctahedralMode::FullOctahedral,
            ] {
                let blend = mode.sample_blend(dir, 8);
                let sum = blend.weights[0] + blend.weights[1] + blend.weights[2];
                assert!((sum - 1.0).abs() < 1e-5);
                assert!(
                    blend
                        .weights
                        .iter()
                        .all(|&w| (-1e-6..=1.0 + 1e-6).contains(&w))
                );
                assert!(blend.cells.iter().all(|c| c[0] < 8 && c[1] < 8));
            }
        }
    }

    #[test]
    fn cpu_bake_produces_populated_albedo_normal_depth_atlases_and_scene_attaches() {
        let parts = [
            ImpostorBakePart::from_hex(cylinder_mesh(0.18, 0.24, 1.2, 12, false), 0x5c3d24)
                .with_xyz(0.0, 0.6, 0.0),
            ImpostorBakePart::from_hex(cone_mesh(0.95, 1.8, 16, false), 0x2d6a32)
                .with_xyz(0.0, 1.8, 0.0),
        ];
        let atlas = Arc::new(ImpostorAtlas::bake_parts(
            &parts,
            ImpostorBakeConfig::new()
                .with_grid_size(4)
                .with_tile_size(32),
        ));
        assert_eq!(atlas.atlas_resolution(), 128);
        assert!(atlas.radius > 1.2);
        let non_transparent = atlas
            .albedo_alpha
            .rgba()
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[3] > 32)
            .count();
        assert!(non_transparent > 1_000);

        let mut scene = Scene::new();
        let node = scene.add_impostor(OctahedralImpostor::single(atlas, Vec3::new(3.0, 0.0, -5.0)));
        assert_eq!(scene.impostors().len(), 1);
        assert!(scene.impostor(node).is_some());
        assert!(scene.remove_node(node));
        assert!(scene.impostors().is_empty());
    }
}
