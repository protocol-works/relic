//! Lightweight 3D scene primitive descriptors ([`Sprite`], [`LineSegments`], [`Points`],
//! [`RibbonCurve`]) and their stored [`crate::Scene`] attachment records.

use glam::{Quat, Vec2, Vec3};

use crate::color::{hex_rgb, srgb_to_linear};
use crate::geometry::Geometry;
use crate::material::BlendMode;
use crate::scene::{NodeId, Transform};
use crate::texture::TextureId;

/// A camera-facing 3D billboard (`THREE.Sprite` analogue) for flares, markers, decals, and icons.
#[derive(Clone, Debug, PartialEq)]
pub struct Sprite {
    /// Optional debug label.
    pub name: String,
    /// Local transform relative to parent group (or world root).
    pub transform: Transform,
    /// Optional double-precision (`f64`) floating-origin world coordinate anchor (default
    /// [`crate::WorldOrigin::ZERO`], zero cost when zero).
    pub world_origin: crate::WorldOrigin,
    /// World-space `(width, height)` before parent/node scale.
    pub size: Vec2,
    /// **Linear** RGBA tint and opacity multiplier.
    pub color: [f32; 4],
    /// Optional 2D texture (`None` renders a solid/tinted quad).
    pub texture: Option<TextureId>,
    /// Sub-rectangle `[u0, v0, u1, v1]` in UV space (defaults to `[0.0, 0.0, 1.0, 1.0]`).
    pub uv_rect: [f32; 4],
    /// Screen-plane counter-clockwise roll angle in radians.
    pub rotation_2d: f32,
    /// Surface blending mode (`BlendMode::Alpha` by default).
    pub blend_mode: BlendMode,
    /// Whether draws write to the depth buffer (`false` by default).
    pub depth_write: bool,
    /// Locks vertical `+Y` axis in world space (cylindrical billboard) instead of full camera-plane alignment.
    pub cylindrical: bool,
    /// Whether [`crate::Scene::pick`] includes this sprite as a bounding sphere (`true` by default; pass
    /// `.with_pickable(false)` for decorative glow halos).
    pub pickable: bool,
    /// Whether camera frustum culling may skip this sprite when offscreen (default `true`).
    pub frustum_culled: bool,
    /// Whether the scene's [`crate::IrradianceVolume`] lights this sprite (`false` by default).
    /// See [`Self::with_probe_light`].
    pub probe_light: bool,
}

impl Sprite {
    /// Creates an alpha-blended camera-facing sprite of `size` and **linear** `linear_rgba` color.
    pub fn new(size: Vec2, linear_rgba: [f32; 4]) -> Self {
        Self {
            name: String::from("sprite"),
            transform: Transform::IDENTITY,
            world_origin: crate::WorldOrigin::ZERO,
            size: size.abs(),
            color: linear_rgba,
            texture: None,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            rotation_2d: 0.0,
            blend_mode: BlendMode::Alpha,
            depth_write: false,
            cylindrical: false,
            pickable: true,
            frustum_culled: true,
            probe_light: false,
        }
    }

    /// Creates an alpha-blended sprite of `(width, height)` from an sRGB `0xRRGGBB` hex color and `opacity`.
    pub fn from_hex(width: f32, height: f32, hex_srgb: u32, opacity: f32) -> Self {
        let [r, g, b] = srgb_to_linear(hex_rgb(hex_srgb));
        Self::new(Vec2::new(width, height), [r, g, b, opacity.clamp(0.0, 1.0)])
    }

    /// Sets the debug name.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Attaches a [`TextureId`].
    #[must_use]
    pub fn with_texture(mut self, texture: TextureId) -> Self {
        self.texture = Some(texture);
        self
    }

    /// Sets the atlas UV sub-rectangle `[u0, v0, u1, v1]`.
    #[must_use]
    pub fn with_uv_rect(mut self, uv_rect: [f32; 4]) -> Self {
        self.uv_rect = uv_rect;
        self
    }

    /// Sets 2D screen-plane rotation in radians.
    #[must_use]
    pub fn with_rotation_2d(mut self, radians: f32) -> Self {
        self.rotation_2d = radians;
        self
    }

    /// Configures additive glow blending (`BlendMode::Additive`, `depth_write = false`).
    #[must_use]
    pub fn additive(mut self) -> Self {
        self.blend_mode = BlendMode::Additive;
        self.depth_write = false;
        self
    }

    /// Replaces the [`BlendMode`].
    #[must_use]
    pub fn with_blend_mode(mut self, blend_mode: BlendMode) -> Self {
        self.blend_mode = blend_mode;
        self
    }

    /// Controls whether this sprite writes to the depth buffer.
    #[must_use]
    pub fn with_depth_write(mut self, depth_write: bool) -> Self {
        self.depth_write = depth_write;
        self
    }

    /// Enables or disables cylindrical (`+Y`-axis locked) billboarding.
    #[must_use]
    pub fn with_cylindrical(mut self, cylindrical: bool) -> Self {
        self.cylindrical = cylindrical;
        self
    }

    /// Lights the sprite with the scene's [`crate::IrradianceVolume`].
    ///
    /// When enabled, the sprite's colour is multiplied by the light of the probes around its
    /// centre, averaged over all directions ([`crate::IrradianceVolume::sample_ambient`]), so
    /// smoke or dust darkens in shadow and takes the colour of nearby surfaces. Leave it off for
    /// sprites that emit light, such as flares. Without a volume on the scene the sprite is
    /// unchanged.
    #[must_use]
    pub fn with_probe_light(mut self, probe_light: bool) -> Self {
        self.probe_light = probe_light;
        self
    }

    /// Replaces the local transform.
    #[must_use]
    pub fn with_transform(mut self, transform: Transform) -> Self {
        self.transform = transform;
        self
    }

    /// Sets local position.
    #[must_use]
    pub fn with_position(mut self, position: Vec3) -> Self {
        self.transform.position = position;
        self
    }

    /// Sets local `(x, y, z)` position.
    #[must_use]
    pub fn with_xyz(mut self, x: f32, y: f32, z: f32) -> Self {
        self.transform.position = Vec3::new(x, y, z);
        self
    }

    /// Sets local scale.
    #[must_use]
    pub fn with_scale(mut self, scale: Vec3) -> Self {
        self.transform.scale = scale;
        self
    }

    /// Sets local uniform scale.
    #[must_use]
    pub fn with_uniform_scale(mut self, s: f32) -> Self {
        self.transform.scale = Vec3::splat(s);
        self
    }

    /// Controls whether [`crate::Scene::pick`] tests this sprite.
    #[must_use]
    pub fn with_pickable(mut self, pickable: bool) -> Self {
        self.pickable = pickable;
        self
    }

    /// Controls whether camera frustum culling may skip this sprite when offscreen.
    #[must_use]
    pub fn with_frustum_culled(mut self, frustum_culled: bool) -> Self {
        self.frustum_culled = frustum_culled;
        self
    }
}

/// Stored sprite attachment for a node in [`crate::Scene`].
#[derive(Clone, Debug, PartialEq)]
pub struct SpriteEntry {
    /// Owning scene-graph node.
    pub node: NodeId,
    /// World-space `(width, height)` before node scale.
    pub size: Vec2,
    /// **Linear** RGBA tint and opacity.
    pub color: [f32; 4],
    /// Optional 2D texture.
    pub texture: Option<TextureId>,
    /// Atlas UV sub-rectangle `[u0, v0, u1, v1]`.
    pub uv_rect: [f32; 4],
    /// Screen-plane roll angle in radians.
    pub rotation_2d: f32,
    /// Surface blending mode.
    pub blend_mode: BlendMode,
    /// Whether draws write to the depth buffer.
    pub depth_write: bool,
    /// Cylindrical (`+Y`-locked) vs spherical camera-facing orientation.
    pub cylindrical: bool,
    /// Whether [`crate::Scene::pick`] tests this sprite.
    pub pickable: bool,
    /// Whether camera frustum culling applies to this sprite.
    pub frustum_culled: bool,
    /// Whether the scene's [`crate::IrradianceVolume`] lights this sprite.
    pub probe_light: bool,
}

/// One colored endpoint vertex of a [`LineSegments`] object.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineVertexData {
    /// Local-space endpoint position.
    pub pos: Vec3,
    /// **Linear** RGBA vertex color.
    pub color: [f32; 4],
}

impl LineVertexData {
    /// Creates a line endpoint vertex from position and **linear** RGBA color.
    #[inline]
    pub const fn new(pos: Vec3, color: [f32; 4]) -> Self {
        Self { pos, color }
    }

    /// Creates a line endpoint vertex from position, sRGB `0xRRGGBB` hex color, and `opacity`.
    #[inline]
    pub fn from_hex(pos: Vec3, hex_srgb: u32, opacity: f32) -> Self {
        let [r, g, b] = srgb_to_linear(hex_rgb(hex_srgb));
        Self {
            pos,
            color: [r, g, b, opacity.clamp(0.0, 1.0)],
        }
    }
}

/// Makes a wide line shine like a gas-filled glass tube: a hot core as thick as the line, and a halo
/// round it ([`LineSegments::with_glow`]).
///
/// The light is integrated along every segment, so pieces laid end to end join without a seam or a
/// bright bead.
#[cfg(feature = "wide-lines")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineGlow {
    /// How far the halo reaches from the middle of the line, in line widths (`>= 1.0`).
    pub reach: f32,
    /// How bright the halo is next to the core (`>= 0.0`).
    pub strength: f32,
    /// How far the core turns from the line's color to white, `0.0..=1.0`.
    pub heat: f32,
}

#[cfg(feature = "wide-lines")]
impl Default for LineGlow {
    fn default() -> Self {
        Self {
            reach: 8.0,
            strength: 0.2,
            heat: 0.5,
        }
    }
}

/// Disjoint 3D line-segment pairs (`THREE.LineSegments` analogue) for wireframes, floor grids,
/// gizmo axes, bounding boxes, and debug rays.
#[derive(Clone, Debug, PartialEq)]
pub struct LineSegments {
    /// Optional debug label.
    pub name: String,
    /// Local transform relative to parent group (or world root).
    pub transform: Transform,
    /// Optional double-precision (`f64`) floating-origin world coordinate anchor (default
    /// [`crate::WorldOrigin::ZERO`], zero cost when zero).
    pub world_origin: crate::WorldOrigin,
    /// Even-length list of segment endpoint pairs `(v[0]..v[1])`, `(v[2]..v[3])`, …
    pub vertices: Vec<LineVertexData>,
    /// Surface blending mode.
    pub blend_mode: BlendMode,
    /// Whether draws write to the depth buffer.
    pub depth_write: bool,
    /// Line width (`0.0` = hardware 1px `LineList`; `> 0.0` = screen-space anti-aliased wide line
    /// rendered by `WideLinePass`, interpreted as pixels when [`Self::width_world`] is `false` or
    /// world units when `true`).
    #[cfg(feature = "wide-lines")]
    pub width: f32,
    /// When `true`, [`Self::width`] is interpreted in world units instead of screen pixels.
    #[cfg(feature = "wide-lines")]
    pub width_world: bool,
    /// HDR emissive intensity multiplier (`>= 0.0`, default `1.0`; values `> 1.0` trigger bloom).
    #[cfg(feature = "wide-lines")]
    pub emissive: f32,
    /// Draws a wide line as a glowing tube.
    #[cfg(feature = "wide-lines")]
    pub glow: Option<LineGlow>,
}

impl LineSegments {
    /// Creates uniform-colored 3D line segments from `[start, end]` pairs and **linear** RGBA color.
    pub fn new(segments: &[[Vec3; 2]], linear_rgba: [f32; 4]) -> Self {
        let mut vertices = Vec::with_capacity(segments.len() * 2);
        for &[a, b] in segments {
            vertices.push(LineVertexData::new(a, linear_rgba));
            vertices.push(LineVertexData::new(b, linear_rgba));
        }
        let translucent = linear_rgba[3] < 1.0;
        Self {
            name: String::from("lines"),
            transform: Transform::IDENTITY,
            world_origin: crate::WorldOrigin::ZERO,
            vertices,
            blend_mode: if translucent {
                BlendMode::Alpha
            } else {
                BlendMode::Opaque
            },
            depth_write: !translucent,
            #[cfg(feature = "wide-lines")]
            width: 0.0,
            #[cfg(feature = "wide-lines")]
            width_world: false,
            #[cfg(feature = "wide-lines")]
            emissive: 1.0,
            #[cfg(feature = "wide-lines")]
            glow: None,
        }
    }

    /// Creates uniform-colored 3D line segments from an sRGB `0xRRGGBB` hex color and `opacity`.
    pub fn from_hex(segments: &[[Vec3; 2]], hex_srgb: u32, opacity: f32) -> Self {
        let [r, g, b] = srgb_to_linear(hex_rgb(hex_srgb));
        Self::new(segments, [r, g, b, opacity.clamp(0.0, 1.0)])
    }

    /// Creates per-vertex colored line segments (truncating any trailing unpaired odd vertex).
    pub fn from_colored_vertices(mut vertices: Vec<LineVertexData>) -> Self {
        let even_len = vertices.len() & !1;
        vertices.truncate(even_len);
        let translucent = vertices.iter().any(|v| v.color[3] < 1.0);
        Self {
            name: String::from("lines"),
            transform: Transform::IDENTITY,
            world_origin: crate::WorldOrigin::ZERO,
            vertices,
            blend_mode: if translucent {
                BlendMode::Alpha
            } else {
                BlendMode::Opaque
            },
            depth_write: !translucent,
            #[cfg(feature = "wide-lines")]
            width: 0.0,
            #[cfg(feature = "wide-lines")]
            width_world: false,
            #[cfg(feature = "wide-lines")]
            emissive: 1.0,
            #[cfg(feature = "wide-lines")]
            glow: None,
        }
    }

    /// Extracts deduplicated wireframe edges from `geometry` via [`crate::MeshData::unique_edges`].
    pub fn wireframe(geometry: &Geometry, hex_srgb: u32, opacity: f32) -> Self {
        let edges = geometry.to_mesh_data().unique_edges();
        Self::from_hex(&edges, hex_srgb, opacity).with_name("wireframe")
    }

    /// Builds a horizontal `XZ` floor grid of `size × size` on `Y = 0` centered at the origin with
    /// `divisions` cells along each axis.
    pub fn grid(size: f32, divisions: u32, hex_srgb: u32, opacity: f32) -> Self {
        let half = size.abs() * 0.5;
        let divs = divisions.max(1);
        let mut segments = Vec::with_capacity(((divs + 1) * 2) as usize);
        for i in 0..=divs {
            let t = i as f32 / divs as f32;
            let c = -half + t * (2.0 * half);
            segments.push([Vec3::new(c, 0.0, -half), Vec3::new(c, 0.0, half)]);
            segments.push([Vec3::new(-half, 0.0, c), Vec3::new(half, 0.0, c)]);
        }
        Self::from_hex(&segments, hex_srgb, opacity).with_name("grid")
    }

    /// Builds RGB coordinate axes (`+X` red, `+Y` green, `+Z` blue) of `length` from the local origin.
    pub fn axes(length: f32) -> Self {
        let len = length.abs().max(1e-4);
        let red = [1.0, 0.0, 0.0, 1.0];
        let green = [0.0, 1.0, 0.0, 1.0];
        let blue = [0.0, 0.0, 1.0, 1.0];
        Self::from_colored_vertices(vec![
            LineVertexData::new(Vec3::ZERO, red),
            LineVertexData::new(Vec3::new(len, 0.0, 0.0), red),
            LineVertexData::new(Vec3::ZERO, green),
            LineVertexData::new(Vec3::new(0.0, len, 0.0), green),
            LineVertexData::new(Vec3::ZERO, blue),
            LineVertexData::new(Vec3::new(0.0, 0.0, len), blue),
        ])
        .with_name("axes")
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

    /// Sets local position.
    #[must_use]
    pub fn with_position(mut self, position: Vec3) -> Self {
        self.transform.position = position;
        self
    }

    /// Sets local `(x, y, z)` position.
    #[must_use]
    pub fn with_xyz(mut self, x: f32, y: f32, z: f32) -> Self {
        self.transform.position = Vec3::new(x, y, z);
        self
    }

    /// Sets local rotation.
    #[must_use]
    pub fn with_rotation(mut self, rotation: Quat) -> Self {
        self.transform.rotation = rotation;
        self
    }

    /// Sets local non-uniform scale.
    #[must_use]
    pub fn with_scale(mut self, scale: Vec3) -> Self {
        self.transform.scale = scale;
        self
    }

    /// Sets local uniform scale.
    #[must_use]
    pub fn with_uniform_scale(mut self, s: f32) -> Self {
        self.transform.scale = Vec3::splat(s);
        self
    }

    /// Replaces the surface [`BlendMode`].
    #[must_use]
    pub fn with_blend_mode(mut self, blend_mode: BlendMode) -> Self {
        self.blend_mode = blend_mode;
        self
    }

    /// Configures additive glow blending (`BlendMode::Additive`, `depth_write = false`).
    #[must_use]
    pub fn additive(mut self) -> Self {
        self.blend_mode = BlendMode::Additive;
        self.depth_write = false;
        self
    }

    /// Creates a connected 3D polyline from sequential `points`, sRGB `0xRRGGBB` hex color, and
    /// `opacity` (each adjacent pair `points[i]..points[i+1]` becomes a segment).
    #[cfg(feature = "wide-lines")]
    pub fn polyline(points: &[Vec3], hex_srgb: u32, opacity: f32) -> Self {
        let [r, g, b] = srgb_to_linear(hex_rgb(hex_srgb));
        let rgba = [r, g, b, opacity.clamp(0.0, 1.0)];
        let mut vertices = Vec::with_capacity(points.len().saturating_sub(1) * 2);
        for pair in points.windows(2) {
            vertices.push(LineVertexData::new(pair[0], rgba));
            vertices.push(LineVertexData::new(pair[1], rgba));
        }
        Self::from_colored_vertices(vertices).with_name("polyline")
    }

    /// Draws a wide line as a glowing tube: additively and without writing depth, whatever
    /// [`Self::blend_mode`] and [`Self::depth_write`] say.
    #[cfg(feature = "wide-lines")]
    #[must_use]
    pub fn with_glow(mut self, glow: LineGlow) -> Self {
        self.glow = Some(glow);
        self
    }

    /// Controls whether draws write to the depth buffer.
    #[must_use]
    pub fn with_depth_write(mut self, depth_write: bool) -> Self {
        self.depth_write = depth_write;
        self
    }

    /// Sets constant screen-space width in physical pixels (`> 0.0` routes through GPU
    /// anti-aliased `WideLinePass` with round caps; `<= 0.0` uses 1px hardware `LineList`).
    #[cfg(feature = "wide-lines")]
    #[must_use]
    pub fn with_width_px(mut self, width_px: f32) -> Self {
        self.width = width_px.max(0.0);
        self.width_world = false;
        self
    }

    /// Sets perspective-attenuated width in world units (`> 0.0` routes through GPU anti-aliased
    /// `WideLinePass` with round caps; `<= 0.0` uses 1px hardware `LineList`).
    #[cfg(feature = "wide-lines")]
    #[must_use]
    pub fn with_width_world(mut self, width_world: f32) -> Self {
        self.width = width_world.max(0.0);
        self.width_world = true;
        self
    }

    /// Sets the HDR emissive intensity multiplier (`>= 0.0`, default `1.0`; values `> 1.0` emit
    /// HDR radiance that triggers bloom).
    #[cfg(feature = "wide-lines")]
    #[must_use]
    pub fn with_emissive(mut self, emissive: f32) -> Self {
        self.emissive = emissive.max(0.0);
        self
    }
}

/// Stored line-segments attachment for a node in [`crate::Scene`].
#[derive(Clone, Debug, PartialEq)]
pub struct LineEntry {
    /// Owning scene-graph node.
    pub node: NodeId,
    /// Even-length endpoint vertex pairs.
    pub vertices: Vec<LineVertexData>,
    /// Surface blending mode.
    pub blend_mode: BlendMode,
    /// Whether draws write to the depth buffer.
    pub depth_write: bool,
    /// Line width (`0.0` = 1px hardware `LineList`; `> 0.0` = wide anti-aliased line).
    #[cfg(feature = "wide-lines")]
    pub width: f32,
    /// When `true`, [`Self::width`] is in world units; when `false`, screen pixels.
    #[cfg(feature = "wide-lines")]
    pub width_world: bool,
    /// HDR emissive intensity multiplier (`>= 0.0`).
    #[cfg(feature = "wide-lines")]
    pub emissive: f32,
    /// Draws a wide line as a glowing tube.
    #[cfg(feature = "wide-lines")]
    pub glow: Option<LineGlow>,
}

/// Appearance settings for a [`Points`] cloud (`THREE.PointsMaterial` analogue).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointsMaterial {
    /// **Linear** RGB base tint.
    pub color: [f32; 3],
    /// Opacity multiplier in `0.0..=1.0`.
    pub opacity: f32,
    /// Particle diameter (in world units when [`Self::size_attenuation`] is `true`, or logical
    /// screen pixels when `false`).
    pub size: f32,
    /// When `true` (default), point size scales with perspective distance; when `false`, points
    /// maintain a constant screen-space pixel diameter.
    pub size_attenuation: bool,
    /// Surface blending mode (`BlendMode::Alpha` by default).
    pub blend_mode: BlendMode,
    /// Whether particles write to the depth buffer (`false` by default).
    pub depth_write: bool,
    /// Optional sprite texture (`None` renders procedural anti-aliased soft circular discs).
    pub texture: Option<TextureId>,
    /// Whether the scene's [`crate::IrradianceVolume`] lights the particles (`false` by
    /// default). See [`Self::with_probe_light`].
    pub probe_light: bool,
}

impl Default for PointsMaterial {
    fn default() -> Self {
        Self::new([1.0, 1.0, 1.0], 0.1)
    }
}

impl PointsMaterial {
    /// Creates a point-cloud material from **linear** RGB color and particle `size`.
    #[inline]
    pub const fn new(linear_rgb: [f32; 3], size: f32) -> Self {
        Self {
            color: linear_rgb,
            opacity: 1.0,
            size: if size > 1e-4 { size } else { 1e-4 },
            size_attenuation: true,
            blend_mode: BlendMode::Alpha,
            depth_write: false,
            texture: None,
            probe_light: false,
        }
    }

    /// Creates a point-cloud material from an sRGB `0xRRGGBB` hex color and particle `size`.
    #[inline]
    pub fn from_hex(hex_srgb: u32, size: f32) -> Self {
        Self::new(srgb_to_linear(hex_rgb(hex_srgb)), size)
    }

    /// Sets particle opacity (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity.clamp(0.0, 1.0);
        self
    }

    /// Configures additive glow blending (`BlendMode::Additive`, `depth_write = false`).
    #[inline]
    #[must_use]
    pub const fn additive(mut self) -> Self {
        self.blend_mode = BlendMode::Additive;
        self.depth_write = false;
        self
    }

    /// Replaces the surface [`BlendMode`].
    #[inline]
    #[must_use]
    pub const fn with_blend_mode(mut self, blend_mode: BlendMode) -> Self {
        self.blend_mode = blend_mode;
        self
    }

    /// Controls whether particles write to the depth buffer.
    #[inline]
    #[must_use]
    pub const fn with_depth_write(mut self, depth_write: bool) -> Self {
        self.depth_write = depth_write;
        self
    }

    /// Attaches a particle sprite texture.
    #[inline]
    #[must_use]
    pub const fn with_texture(mut self, texture: TextureId) -> Self {
        self.texture = Some(texture);
        self
    }

    /// Lights the particles with the scene's [`crate::IrradianceVolume`].
    ///
    /// When enabled, each particle's colour is multiplied by the light of the probes around
    /// it, averaged over all directions ([`crate::IrradianceVolume::sample_ambient`]). Leave it
    /// off for particles that emit light, such as sparks. Without a volume on the scene the
    /// particles are unchanged.
    #[inline]
    #[must_use]
    pub const fn with_probe_light(mut self, probe_light: bool) -> Self {
        self.probe_light = probe_light;
        self
    }

    /// Toggles world-space perspective attenuation (`true`) vs constant pixel diameter (`false`).
    #[inline]
    #[must_use]
    pub const fn with_size_attenuation(mut self, size_attenuation: bool) -> Self {
        self.size_attenuation = size_attenuation;
        self
    }
}

/// Instanced 3D point cloud / particle system (`THREE.Points` analogue).
#[derive(Clone, Debug, PartialEq)]
pub struct Points {
    /// Optional debug label.
    pub name: String,
    /// Local transform relative to parent group (or world root).
    pub transform: Transform,
    /// Optional double-precision (`f64`) floating-origin world coordinate anchor (default
    /// [`crate::WorldOrigin::ZERO`], zero cost when zero).
    pub world_origin: crate::WorldOrigin,
    /// Local-space particle positions.
    pub positions: Vec<Vec3>,
    /// Optional per-point **linear** RGBA multipliers (empty = `[1.0, 1.0, 1.0, 1.0]` for all points).
    pub colors: Vec<[f32; 4]>,
    /// Optional per-point size multipliers (empty = `1.0` for all points).
    pub sizes: Vec<f32>,
    /// Shared particle material.
    pub material: PointsMaterial,
}

impl Points {
    /// Creates a point cloud from `positions` and `material`.
    pub fn new(positions: Vec<Vec3>, material: PointsMaterial) -> Self {
        Self {
            name: String::from("points"),
            transform: Transform::IDENTITY,
            world_origin: crate::WorldOrigin::ZERO,
            positions,
            colors: Vec::new(),
            sizes: Vec::new(),
            material,
        }
    }

    /// Sets optional per-point **linear** RGBA color multipliers.
    #[must_use]
    pub fn with_colors(mut self, colors: Vec<[f32; 4]>) -> Self {
        self.colors = colors;
        self
    }

    /// Sets optional per-point size multipliers.
    #[must_use]
    pub fn with_sizes(mut self, sizes: Vec<f32>) -> Self {
        self.sizes = sizes;
        self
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

    /// Sets local position.
    #[must_use]
    pub fn with_position(mut self, position: Vec3) -> Self {
        self.transform.position = position;
        self
    }

    /// Sets local `(x, y, z)` position.
    #[must_use]
    pub fn with_xyz(mut self, x: f32, y: f32, z: f32) -> Self {
        self.transform.position = Vec3::new(x, y, z);
        self
    }

    /// Sets local rotation.
    #[must_use]
    pub fn with_rotation(mut self, rotation: Quat) -> Self {
        self.transform.rotation = rotation;
        self
    }

    /// Sets local non-uniform scale.
    #[must_use]
    pub fn with_scale(mut self, scale: Vec3) -> Self {
        self.transform.scale = scale;
        self
    }

    /// Sets local uniform scale.
    #[must_use]
    pub fn with_uniform_scale(mut self, s: f32) -> Self {
        self.transform.scale = Vec3::splat(s);
        self
    }
}

/// Stored point-cloud attachment for a node in [`crate::Scene`].
#[derive(Clone, Debug, PartialEq)]
pub struct PointsEntry {
    /// Owning scene-graph node.
    pub node: NodeId,
    /// Local-space particle positions.
    pub positions: Vec<Vec3>,
    /// Optional per-point **linear** RGBA color multipliers.
    pub colors: Vec<[f32; 4]>,
    /// Optional per-point size multipliers.
    pub sizes: Vec<f32>,
    /// Shared particle material.
    pub material: PointsMaterial,
}

/// A glowing 3D curve rendered by `relic-render`'s `RibbonPass`.
#[derive(Clone, Debug, PartialEq)]
pub enum RibbonCurve {
    /// Quadratic Bézier curve `p0 → ctrl → p1`.
    Bezier {
        /// Start point.
        p0: Vec3,
        /// Control point.
        ctrl: Vec3,
        /// End point.
        p1: Vec3,
        /// World-space ribbon width.
        width: f32,
        /// **Linear** RGBA color.
        color: [f32; 4],
        /// Subdivision segments.
        segments: u32,
    },
    /// Open or closed 3D polyline.
    Polyline {
        /// Polyline vertices.
        points: Vec<Vec3>,
        /// Connect the final vertex back to the first.
        closed: bool,
        /// World-space ribbon width.
        width: f32,
        /// **Linear** RGBA color.
        color: [f32; 4],
    },
}

impl RibbonCurve {
    /// A quadratic Bézier curve with **linear** RGB color and `alpha`.
    pub fn bezier(
        p0: Vec3,
        ctrl: Vec3,
        p1: Vec3,
        width: f32,
        linear_rgb: [f32; 3],
        alpha: f32,
        segments: u32,
    ) -> Self {
        Self::Bezier {
            p0,
            ctrl,
            p1,
            width,
            color: [linear_rgb[0], linear_rgb[1], linear_rgb[2], alpha],
            segments,
        }
    }

    /// A quadratic Bézier curve from an sRGB `0xRRGGBB` hex color and `alpha`.
    pub fn bezier_hex(
        p0: Vec3,
        ctrl: Vec3,
        p1: Vec3,
        width: f32,
        hex_srgb: u32,
        alpha: f32,
        segments: u32,
    ) -> Self {
        Self::bezier(
            p0,
            ctrl,
            p1,
            width,
            srgb_to_linear(hex_rgb(hex_srgb)),
            alpha,
            segments,
        )
    }

    /// A 3D polyline or closed loop with **linear** RGB color and `alpha`.
    pub fn polyline(
        points: Vec<Vec3>,
        closed: bool,
        width: f32,
        linear_rgb: [f32; 3],
        alpha: f32,
    ) -> Self {
        Self::Polyline {
            points,
            closed,
            width,
            color: [linear_rgb[0], linear_rgb[1], linear_rgb[2], alpha],
        }
    }

    /// A 3D polyline or closed loop from an sRGB `0xRRGGBB` hex color and `alpha`.
    pub fn polyline_hex(
        points: Vec<Vec3>,
        closed: bool,
        width: f32,
        hex_srgb: u32,
        alpha: f32,
    ) -> Self {
        Self::polyline(
            points,
            closed,
            width,
            srgb_to_linear(hex_rgb(hex_srgb)),
            alpha,
        )
    }
}
