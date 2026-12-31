//! Serializable prefab node, primitive, material, light, and camera descriptors.

use glam::{Vec2, Vec3};

use crate::camera::Camera;
use crate::color::{hex_rgb, srgb_to_linear};
use crate::geometry::Geometry;
use crate::material::{BlendMode, DirectionalLight, PointLight, SpotLight, StandardMaterial};
use crate::scene::Transform;

/// Parametric 3D mesh primitive stored in a [`PrefabMesh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PrefabPrimitive {
    /// Axis-aligned box of `(width, height, depth)` centered at the local origin.
    Box {
        /// `[width, height, depth]` dimensions in local units (`> 0.0`).
        size: Vec3,
    },
    /// UV sphere of `radius` and longitudinal `segments`.
    Sphere {
        /// Sphere radius (`> 0.0`).
        radius: f32,
        /// Longitudinal slice count (`6..=180`).
        segments: u32,
    },
    /// Vertical cylinder or tapered frustum along `Y` (`-height/2..=+height/2`).
    Cylinder {
        /// Top cap radius (`>= 0.0`).
        radius_top: f32,
        /// Bottom cap radius (`>= 0.0`).
        radius_bottom: f32,
        /// Total height along `Y` (`> 0.0`).
        height: f32,
        /// Radial slice subdivisions (`3..=4096`).
        radial_segments: u32,
        /// When `true`, omits top and bottom disc caps.
        open_ended: bool,
    },
    /// Vertical capsule along `Y` with straight shaft `length` and hemispherical end caps.
    Capsule {
        /// Hemisphere and shaft radius (`> 0.0`).
        radius: f32,
        /// Cylindrical shaft length (`>= 0.0`).
        length: f32,
        /// Latitude rings per hemispherical cap (`2..=120`).
        cap_segments: u32,
        /// Radial slice subdivisions (`3..=240`).
        radial_segments: u32,
    },
    /// Vertical cone along `Y` with apex at `+height / 2` and base at `-height / 2`.
    Cone {
        /// Circular base radius (`> 0.0`).
        radius: f32,
        /// Total height along `Y` (`> 0.0`).
        height: f32,
        /// Radial slice subdivisions (`3..=4096`).
        radial_segments: u32,
        /// When `true`, omits the bottom disc cap.
        open_ended: bool,
    },
    /// Horizontal `XZ` plane on `Y = 0` facing `+Y`.
    Plane {
        /// `[width, depth]` extent (`> 0.0`).
        size: Vec2,
    },
    /// Torus ring in the `XY` plane centered at the origin.
    Torus {
        /// Major ring radius (`> 0.0`).
        radius: f32,
        /// Minor cross-sectional tube radius (`> 0.0`).
        tube: f32,
        /// Subdivisions around the minor tube (`3..=250`).
        radial_segments: u32,
        /// Subdivisions around the major ring (`3..=250`).
        tubular_segments: u32,
    },
}

impl PrefabPrimitive {
    /// Extracts a serializable [`PrefabPrimitive`] from a parametric [`Geometry`] (`None` for
    /// [`Geometry::Custom`]).
    pub fn from_geometry(geometry: &Geometry) -> Option<Self> {
        match *geometry {
            Geometry::Box(size) => Some(Self::Box { size }),
            Geometry::Sphere { radius, segments } => Some(Self::Sphere { radius, segments }),
            Geometry::Plane(size) => Some(Self::Plane { size }),
            Geometry::Cylinder {
                radius_top,
                radius_bottom,
                height,
                radial_segments,
                open_ended,
            } => Some(Self::Cylinder {
                radius_top,
                radius_bottom,
                height,
                radial_segments,
                open_ended,
            }),
            Geometry::Cone {
                radius,
                height,
                radial_segments,
                open_ended,
            } => Some(Self::Cone {
                radius,
                height,
                radial_segments,
                open_ended,
            }),
            Geometry::Torus {
                radius,
                tube,
                radial_segments,
                tubular_segments,
            } => Some(Self::Torus {
                radius,
                tube,
                radial_segments,
                tubular_segments,
            }),
            Geometry::Capsule {
                radius,
                length,
                cap_segments,
                radial_segments,
            } => Some(Self::Capsule {
                radius,
                length,
                cap_segments,
                radial_segments,
            }),
            Geometry::Custom(_) => None,
        }
    }

    /// Reconstructs the runtime [`Geometry`] descriptor for this primitive.
    pub fn to_geometry(self) -> Geometry {
        match self {
            Self::Box { size } => Geometry::Box(size.abs()),
            Self::Sphere { radius, segments } => Geometry::Sphere {
                radius: radius.abs().max(1e-5),
                segments: segments.clamp(6, 180),
            },
            Self::Cylinder {
                radius_top,
                radius_bottom,
                height,
                radial_segments,
                open_ended,
            } => Geometry::Cylinder {
                radius_top: radius_top.abs(),
                radius_bottom: radius_bottom.abs(),
                height: height.abs().max(1e-5),
                radial_segments: radial_segments.clamp(3, 4096),
                open_ended,
            },
            Self::Capsule {
                radius,
                length,
                cap_segments,
                radial_segments,
            } => Geometry::Capsule {
                radius: radius.abs().max(1e-5),
                length: length.abs(),
                cap_segments: cap_segments.clamp(2, 120),
                radial_segments: radial_segments.clamp(3, 240),
            },
            Self::Cone {
                radius,
                height,
                radial_segments,
                open_ended,
            } => Geometry::Cone {
                radius: radius.abs().max(1e-5),
                height: height.abs().max(1e-5),
                radial_segments: radial_segments.clamp(3, 4096),
                open_ended,
            },
            Self::Plane { size } => Geometry::Plane(size.abs()),
            Self::Torus {
                radius,
                tube,
                radial_segments,
                tubular_segments,
            } => Geometry::Torus {
                radius: radius.abs().max(1e-5),
                tube: tube.abs().max(1e-5),
                radial_segments: radial_segments.clamp(3, 250),
                tubular_segments: tubular_segments.clamp(3, 250),
            },
        }
    }
}

/// Serializable physically-based [`StandardMaterial`] descriptor stored on a [`PrefabMesh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrefabMaterial {
    /// Linear RGB base color (`[r, g, b]`).
    pub albedo: [f32; 3],
    /// Metallic factor in `0.0..=1.0`.
    pub metallic: f32,
    /// Perceptual surface roughness in `0.04..=1.0`.
    pub roughness: f32,
    /// Self-illumination multiplier (`>= 0.0`).
    pub emissive: f32,
    /// Overall surface opacity in `0.0..=1.0`.
    pub opacity: f32,
    /// Secondary dielectric clearcoat factor in `0.0..=1.0`.
    pub clearcoat: f32,
    /// Perceptual roughness of the clearcoat layer in `0.04..=1.0`.
    pub clearcoat_roughness: f32,
    /// Grazing-angle rim boost in `0.0..=1.0`.
    pub rim: f32,
    /// Surface compositing mode (`Opaque`, `Alpha`, or `Additive`).
    pub blend_mode: BlendMode,
    /// Disables backface culling during rendering and raycast picking.
    pub double_sided: bool,
}

impl Default for PrefabMaterial {
    fn default() -> Self {
        Self::from_standard(StandardMaterial::default())
    }
}

impl PrefabMaterial {
    /// Captures the serializable PBR fields of a [`StandardMaterial`].
    pub const fn from_standard(mat: StandardMaterial) -> Self {
        Self {
            albedo: mat.color,
            metallic: mat.metallic,
            roughness: mat.roughness,
            emissive: mat.emissive,
            opacity: mat.opacity,
            clearcoat: mat.clearcoat,
            clearcoat_roughness: mat.clearcoat_roughness,
            rim: mat.rim,
            blend_mode: mat.blend_mode,
            double_sided: mat.double_sided,
        }
    }

    /// Reconstructs a runtime [`StandardMaterial`] from this prefab descriptor.
    pub const fn to_standard(self) -> StandardMaterial {
        let depth_write = matches!(self.blend_mode, BlendMode::Opaque);
        StandardMaterial::new(self.albedo, self.metallic, self.roughness)
            .with_emissive(self.emissive)
            .with_opacity(self.opacity)
            .with_blend_mode(self.blend_mode)
            .with_depth_write(depth_write)
            .with_clearcoat(self.clearcoat, self.clearcoat_roughness)
            .with_rim(self.rim)
            .with_double_sided(self.double_sided)
    }

    /// Builder setting linear RGB `albedo`.
    #[must_use]
    pub const fn with_albedo(mut self, albedo: [f32; 3]) -> Self {
        self.albedo = albedo;
        self
    }

    /// Builder setting base color from an sRGB `0xRRGGBB` hex literal.
    #[must_use]
    pub fn with_albedo_hex(mut self, hex_srgb: u32) -> Self {
        self.albedo = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Builder setting `metallic` (`0.0..=1.0`).
    #[must_use]
    pub const fn with_metallic(mut self, metallic: f32) -> Self {
        self.metallic = metallic.clamp(0.0, 1.0);
        self
    }

    /// Builder setting perceptual `roughness` (`0.04..=1.0`).
    #[must_use]
    pub const fn with_roughness(mut self, roughness: f32) -> Self {
        self.roughness = roughness.clamp(0.04, 1.0);
        self
    }

    /// Builder setting `emissive` intensity (`>= 0.0`).
    #[must_use]
    pub const fn with_emissive(mut self, emissive: f32) -> Self {
        self.emissive = if emissive > 0.0 { emissive } else { 0.0 };
        self
    }

    /// Builder setting `opacity` (`0.0..=1.0`), automatically switching to [`BlendMode::Alpha`]
    /// when `< 1.0`.
    #[must_use]
    pub const fn with_opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity.clamp(0.0, 1.0);
        if self.opacity < 1.0 && matches!(self.blend_mode, BlendMode::Opaque) {
            self.blend_mode = BlendMode::Alpha;
        }
        self
    }

    /// Builder configuring dielectric `clearcoat` (`0.0..=1.0`) and `clearcoat_roughness`
    /// (`0.04..=1.0`).
    #[must_use]
    pub const fn with_clearcoat(mut self, clearcoat: f32, clearcoat_roughness: f32) -> Self {
        self.clearcoat = clearcoat.clamp(0.0, 1.0);
        self.clearcoat_roughness = clearcoat_roughness.clamp(0.04, 1.0);
        self
    }
}

impl From<StandardMaterial> for PrefabMaterial {
    fn from(value: StandardMaterial) -> Self {
        Self::from_standard(value)
    }
}

impl From<PrefabMaterial> for StandardMaterial {
    fn from(value: PrefabMaterial) -> Self {
        value.to_standard()
    }
}

/// Parametric mesh attachment stored on a [`PrefabNode`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrefabMesh {
    /// Parametric geometry shape.
    pub primitive: PrefabPrimitive,
    /// Physically-based surface material.
    pub material: PrefabMaterial,
    /// Whether this mesh casts shadows into the shadow atlas.
    pub cast_shadow: bool,
    /// Whether this mesh receives shadows from shadow-casting lights.
    pub receive_shadow: bool,
    /// Whether [`crate::Scene::pick`] raycasts include this mesh.
    pub pickable: bool,
}

impl PrefabMesh {
    /// Creates a pickable, shadow-casting and shadow-receiving [`PrefabMesh`].
    pub fn new(primitive: PrefabPrimitive, material: impl Into<PrefabMaterial>) -> Self {
        Self {
            primitive,
            material: material.into(),
            cast_shadow: true,
            receive_shadow: true,
            pickable: true,
        }
    }

    /// Builder setting [`Self::cast_shadow`].
    #[must_use]
    pub const fn with_cast_shadow(mut self, cast_shadow: bool) -> Self {
        self.cast_shadow = cast_shadow;
        self
    }

    /// Builder setting [`Self::receive_shadow`].
    #[must_use]
    pub const fn with_receive_shadow(mut self, receive_shadow: bool) -> Self {
        self.receive_shadow = receive_shadow;
        self
    }

    /// Builder setting [`Self::pickable`].
    #[must_use]
    pub const fn with_pickable(mut self, pickable: bool) -> Self {
        self.pickable = pickable;
        self
    }
}

/// One node (transform group or parametric mesh) inside a [`super::PrefabDocument`].
#[derive(Clone, Debug, PartialEq)]
pub struct PrefabNode {
    /// Debug / inspector node name.
    pub name: String,
    /// Optional index of this node's parent inside [`super::PrefabDocument::nodes`] (`None` for roots).
    pub parent: Option<usize>,
    /// Local translation, rotation, scale, and visibility relative to `parent`.
    pub transform: Transform,
    /// Optional mesh primitive and material attached to this node (`None` for transform groups).
    pub mesh: Option<PrefabMesh>,
}

impl PrefabNode {
    /// Creates a pure transform group node at `transform`.
    pub fn group(name: impl Into<String>, transform: Transform) -> Self {
        Self {
            name: name.into(),
            parent: None,
            transform,
            mesh: None,
        }
    }

    /// Creates a mesh node with `primitive` and `material` at `transform`.
    pub fn mesh(
        name: impl Into<String>,
        transform: Transform,
        primitive: PrefabPrimitive,
        material: impl Into<PrefabMaterial>,
    ) -> Self {
        Self {
            name: name.into(),
            parent: None,
            transform,
            mesh: Some(PrefabMesh::new(primitive, material)),
        }
    }

    /// Builder setting the parent node index inside [`super::PrefabDocument::nodes`].
    #[must_use]
    pub const fn with_parent(mut self, parent: usize) -> Self {
        self.parent = Some(parent);
        self
    }

    /// Builder replacing [`Self::transform`].
    #[must_use]
    pub const fn with_transform(mut self, transform: Transform) -> Self {
        self.transform = transform;
        self
    }

    /// Builder replacing [`Self::mesh`].
    #[must_use]
    pub const fn with_mesh(mut self, mesh: Option<PrefabMesh>) -> Self {
        self.mesh = mesh;
        self
    }
}

/// Serializable light source stored in a [`super::PrefabDocument`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PrefabLight {
    /// Distant directional sun / key light.
    Directional {
        /// Unit vector pointing towards the distant light source.
        direction: Vec3,
        /// Linear RGB tint.
        color: [f32; 3],
        /// Luminous intensity multiplier (`>= 0.0`).
        intensity: f32,
        /// Shadow-casting flag.
        cast_shadow: bool,
    },
    /// Omnidirectional point light with finite cutoff `range`.
    Point {
        /// World-space light position.
        position: Vec3,
        /// Linear RGB tint.
        color: [f32; 3],
        /// Luminous intensity multiplier (`>= 0.0`).
        intensity: f32,
        /// Cutoff attenuation radius in world units (`> 0.0`).
        range: f32,
        /// Omnidirectional shadow-casting flag.
        cast_shadow: bool,
    },
    /// Cone-shaped spotlight with inner and outer penumbra half-angles in radians.
    Spot {
        /// World-space spotlight apex position.
        position: Vec3,
        /// Unit vector pointing from `position` towards the illuminated target.
        direction: Vec3,
        /// Linear RGB tint.
        color: [f32; 3],
        /// Luminous intensity multiplier (`>= 0.0`).
        intensity: f32,
        /// Cutoff attenuation distance in world units (`> 0.0`).
        range: f32,
        /// Full-brightness inner cone half-angle in radians.
        inner_angle: f32,
        /// Outer cutoff cone half-angle in radians.
        outer_angle: f32,
        /// Perspective shadow-casting flag.
        cast_shadow: bool,
    },
}

impl PrefabLight {
    /// Captures a [`DirectionalLight`].
    pub const fn from_directional(light: &DirectionalLight) -> Self {
        Self::Directional {
            direction: light.direction,
            color: light.color,
            intensity: light.intensity,
            cast_shadow: light.cast_shadow,
        }
    }

    /// Captures a [`PointLight`].
    pub const fn from_point(light: &PointLight) -> Self {
        Self::Point {
            position: light.position,
            color: light.color,
            intensity: light.intensity,
            range: light.range,
            cast_shadow: light.cast_shadow,
        }
    }

    /// Captures a [`SpotLight`].
    pub const fn from_spot(light: &SpotLight) -> Self {
        Self::Spot {
            position: light.position,
            direction: light.direction,
            color: light.color,
            intensity: light.intensity,
            range: light.range,
            inner_angle: light.inner_angle,
            outer_angle: light.outer_angle,
            cast_shadow: light.cast_shadow,
        }
    }

    /// Reconstructs a [`DirectionalLight`] when `self` is [`Self::Directional`].
    pub fn to_directional(self) -> Option<DirectionalLight> {
        match self {
            Self::Directional {
                direction,
                color,
                intensity,
                cast_shadow,
            } => {
                let mut l =
                    DirectionalLight::new(direction, intensity).with_cast_shadow(cast_shadow);
                l.color = color;
                Some(l)
            }
            Self::Point { .. } | Self::Spot { .. } => None,
        }
    }

    /// Reconstructs a [`PointLight`] when `self` is [`Self::Point`].
    pub fn to_point(self) -> Option<PointLight> {
        match self {
            Self::Point {
                position,
                color,
                intensity,
                range,
                cast_shadow,
            } => Some(
                PointLight::from_linear(position, color, intensity, range)
                    .with_cast_shadow(cast_shadow),
            ),
            Self::Directional { .. } | Self::Spot { .. } => None,
        }
    }

    /// Reconstructs a [`SpotLight`] when `self` is [`Self::Spot`].
    pub fn to_spot(self) -> Option<SpotLight> {
        match self {
            Self::Spot {
                position,
                direction,
                color,
                intensity,
                range,
                inner_angle,
                outer_angle,
                cast_shadow,
            } => {
                let mut s =
                    SpotLight::new(position, direction, 0xffffff, intensity, range, outer_angle)
                        .with_angles(inner_angle, outer_angle)
                        .with_cast_shadow(cast_shadow);
                s.color = color;
                Some(s)
            }
            Self::Directional { .. } | Self::Point { .. } => None,
        }
    }
}

/// Serializable perspective camera descriptor stored in a [`super::PrefabDocument`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrefabCamera {
    /// World-space camera eye position.
    pub eye: Vec3,
    /// World-space look-at target point.
    pub target: Vec3,
    /// World-space up hint vector.
    pub up: Vec3,
    /// Vertical field of view in radians.
    pub fov_y_rad: f32,
    /// Viewport width-to-height aspect ratio.
    pub aspect: f32,
    /// Near clip distance (`> 0.0`).
    pub near: f32,
    /// Far clip distance (`> near`).
    pub far: f32,
}

impl Default for PrefabCamera {
    fn default() -> Self {
        Self::new(Vec3::new(0.0, 2.0, 6.0), Vec3::ZERO, 0.6)
    }
}

impl PrefabCamera {
    /// Creates a perspective [`PrefabCamera`] looking from `eye` toward `target`.
    pub const fn new(eye: Vec3, target: Vec3, fov_y_rad: f32) -> Self {
        Self {
            eye,
            target,
            up: Vec3::Y,
            fov_y_rad,
            aspect: 16.0 / 9.0,
            near: 0.1,
            far: 100.0,
        }
    }

    /// Captures perspective parameters from a [`Camera`] (`None` for orthographic cameras).
    pub fn from_camera(camera: &Camera) -> Option<Self> {
        let fov_y_rad = camera.projection.vertical_fov_rad()?;
        Some(Self {
            eye: camera.eye,
            target: camera.target,
            up: camera.up,
            fov_y_rad,
            aspect: camera.projection.aspect().max(1e-4),
            near: camera.projection.near().max(1e-4),
            far: camera.projection.far().max(camera.projection.near() + 1e-3),
        })
    }

    /// Reconstructs a runtime perspective [`Camera`].
    pub fn to_camera(self) -> Camera {
        Camera::perspective(
            self.eye,
            self.target,
            self.up.normalize_or(Vec3::Y),
            self.fov_y_rad.clamp(0.05, 3.0),
            self.aspect.max(1e-4),
            self.near.max(1e-4),
            self.far.max(self.near.max(1e-4) + 1e-3),
        )
    }

    /// Reconstructs a runtime perspective [`Camera`] overriding its viewport `aspect` ratio.
    pub fn to_camera_with_aspect(self, aspect: f32) -> Camera {
        self.to_camera().with_aspect(aspect)
    }

    /// Builder setting [`Self::up`].
    #[must_use]
    pub const fn with_up(mut self, up: Vec3) -> Self {
        self.up = up;
        self
    }

    /// Builder setting [`Self::aspect`].
    #[must_use]
    pub const fn with_aspect(mut self, aspect: f32) -> Self {
        self.aspect = aspect;
        self
    }

    /// Builder setting `[near, far]` clip planes.
    #[must_use]
    pub const fn with_clip(mut self, near: f32, far: f32) -> Self {
        self.near = near;
        self.far = far;
        self
    }
}
