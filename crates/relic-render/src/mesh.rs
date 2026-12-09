//! Instanced, depth-tested 3D mesh pass with multi-light Cook-Torrance GGX metallic/roughness
//! PBR shading, 9-tap PCF 2D shadow-atlas filtering, 4-slot material textures (albedo, tangent
//! normal, roughness, emissive), studio environment reflection, alpha/additive blending, and
//! linear distance fog ([`InstancedMeshPass`]).
//!
//! Bind any [`MeshData`] ([`relic_core::box_mesh`], [`relic_core::sphere_mesh`],
//! [`relic_core::plane_mesh`], or custom geometry) and draw thousands of [`InstanceData`]
//! transforms — each with its own [`Material`] (`metallic`, `roughness`, `emissive`, `rim`),
//! opacity, normal-map scale, UV transform, and shadow-receiving toggle — in a single instanced
//! draw call.

use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3};
use relic_core::{Camera, MeshData, Transform};
pub use relic_core::{Material, StandardMaterial};
use wgpu::util::DeviceExt;

use crate::context::{TargetFormats, color_target, uniform_entry};
use crate::shadow::{
    GpuShadowSlot, MAX_SHADOW_MAPS, SHADOW_ATLAS_SIZE, create_depth_texture,
    create_shadow_comparison_sampler, record_depth_clear_pass,
};
use crate::texture::DefaultTextures;

/// Maximum number of simultaneous dynamic lights evaluated per fragment in [`InstancedMeshPass`]
/// and [`crate::SkinnedMeshPass`].
pub const MAX_LIGHTS: usize = 128;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct GpuVertex {
    pub(crate) pos: [f32; 3],
    pub(crate) normal: [f32; 3],
    pub(crate) uv: [f32; 2],
}

/// Color attachment blending mode for [`InstancedMeshPass`] and [`crate::ShaderPass`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GpuBlendMode {
    /// Fully opaque surface (`blend: None`).
    #[default]
    Opaque,
    /// Straight-alpha blending ([`wgpu::BlendState::ALPHA_BLENDING`]).
    Alpha,
    /// Additive glow blending (`src.rgb * src.a + dst.rgb`).
    Additive,
}

impl GpuBlendMode {
    pub(crate) const fn to_blend_state(self) -> Option<wgpu::BlendState> {
        match self {
            Self::Opaque => None,
            Self::Alpha => Some(wgpu::BlendState::ALPHA_BLENDING),
            Self::Additive => Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::SrcAlpha,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
            }),
        }
    }

    const fn index(self) -> usize {
        match self {
            Self::Opaque => 0,
            Self::Alpha => 1,
            Self::Additive => 2,
        }
    }

    const fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::Opaque,
            1 => Self::Alpha,
            _ => Self::Additive,
        }
    }
}

/// Pipeline permutation key combining [`GpuBlendMode`], depth writing, and backface culling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MeshPipelineKey {
    /// Color attachment blend mode.
    pub blend: GpuBlendMode,
    /// Whether fragments write their depth to the depth attachment.
    pub depth_write: bool,
    /// When `true`, disables backface culling (`cull_mode: None`) and flips back-facing normals.
    pub double_sided: bool,
}

impl Default for MeshPipelineKey {
    fn default() -> Self {
        Self::OPAQUE
    }
}

impl MeshPipelineKey {
    /// Standard opaque, depth-writing, backface-culled mesh pipeline key.
    pub const OPAQUE: Self = Self {
        blend: GpuBlendMode::Opaque,
        depth_write: true,
        double_sided: false,
    };

    /// Standard translucent alpha-blended (`depth_write: false`, backface-culled) pipeline key.
    pub const ALPHA: Self = Self {
        blend: GpuBlendMode::Alpha,
        depth_write: false,
        double_sided: false,
    };

    /// Standard additive glow (`depth_write: false`, backface-culled) pipeline key.
    pub const ADDITIVE: Self = Self {
        blend: GpuBlendMode::Additive,
        depth_write: false,
        double_sided: false,
    };

    /// Constructs a pipeline key from explicit `(blend, depth_write, double_sided)` flags.
    #[inline]
    pub const fn new(blend: GpuBlendMode, depth_write: bool, double_sided: bool) -> Self {
        Self {
            blend,
            depth_write,
            double_sided,
        }
    }

    pub(crate) const fn index(self) -> usize {
        let blend_i = self.blend.index();
        let dw_i = if self.depth_write { 0 } else { 1 };
        let ds_i = if self.double_sided { 1 } else { 0 };
        blend_i * 4 + dw_i * 2 + ds_i
    }

    pub(crate) const fn from_index(idx: usize) -> Self {
        let blend = GpuBlendMode::from_index(idx / 4);
        let dw_i = (idx / 2) % 2;
        let ds_i = idx % 2;
        Self {
            blend,
            depth_write: dw_i == 0,
            double_sided: ds_i == 1,
        }
    }
}

/// Packed GPU light record (64 bytes, 16-byte aligned).
///
/// Supports four analytic light types selected by `pos_kind[3]`:
/// * `0.0`: Directional (`dir_range.xyz` points *towards* the light).
/// * `1.0`: Point (`pos_kind.xyz` = world position, `dir_range.w` = cutoff range or `0.0` for infinite).
/// * `2.0`: Spot (`pos_kind.xyz` = world position, `dir_range.xyz` points *towards* the light, i.e.
///   `-shine_direction`; `spot_shadow.xy` = `(cos_inner, cos_outer)`).
/// * `3.0`: Hemisphere (`dir_range.xyz` = sky `up`, `color_intensity.xyz` = linear sky color,
///   `spot_shadow.xyz` = linear ground color).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuLight {
    /// `xyz` = world position (Point / Spot); `w` = light kind (`0.0`, `1.0`, `2.0`, or `3.0`).
    pub pos_kind: [f32; 4],
    /// `xyz` = unit direction (*towards* light for Directional/Spot; `up` axis for Hemisphere);
    /// `w` = distance cutoff range (`<= 0.0` disables range cutoff).
    pub dir_range: [f32; 4],
    /// `xyz` = **linear** RGB color (or sky RGB for Hemisphere); `w` = radiance intensity.
    pub color_intensity: [f32; 4],
    /// For Directional / Point / Spot: `x` = `cos_inner`, `y` = `cos_outer`,
    /// `z` = shadow atlas slot (`-1.0` = unshadowed, `0.0..=3.0` = active slot),
    /// `w` = world-space shadow normal offset (default `0.015`).
    /// For Hemisphere: `xyz` = **linear** RGB ground color, `w` = `0.0`.
    pub spot_shadow: [f32; 4],
}

impl GpuLight {
    /// Creates a directional light where `direction_towards_light` points *towards* the light source.
    #[inline]
    pub fn directional(
        direction_towards_light: Vec3,
        linear_color: [f32; 3],
        intensity: f32,
    ) -> Self {
        let d = direction_towards_light.normalize_or(Vec3::Y);
        Self {
            pos_kind: [0.0, 0.0, 0.0, 0.0],
            dir_range: [d.x, d.y, d.z, 0.0],
            color_intensity: [
                linear_color[0],
                linear_color[1],
                linear_color[2],
                intensity.max(0.0),
            ],
            spot_shadow: [1.0, 1.0, -1.0, 0.015],
        }
    }

    /// Creates an omnidirectional point light at `position` with optional cutoff `range`
    /// (`range <= 0.0` uses unbounded inverse-square falloff).
    #[inline]
    pub fn point(position: Vec3, linear_color: [f32; 3], intensity: f32, range: f32) -> Self {
        Self {
            pos_kind: [position.x, position.y, position.z, 1.0],
            dir_range: [0.0, 1.0, 0.0, range.max(0.0)],
            color_intensity: [
                linear_color[0],
                linear_color[1],
                linear_color[2],
                intensity.max(0.0),
            ],
            spot_shadow: [1.0, 1.0, -1.0, 0.015],
        }
    }

    /// Creates a cone spot light at `position` shining along `shine_direction` (from the light
    /// towards its target), storing `-shine_direction.normalize()` in `dir_range.xyz`.
    ///
    /// `inner_half_angle` and `outer_half_angle` are cone half-angles in radians.
    #[inline]
    pub fn spot(
        position: Vec3,
        shine_direction: Vec3,
        linear_color: [f32; 3],
        intensity: f32,
        range: f32,
        inner_half_angle: f32,
        outer_half_angle: f32,
    ) -> Self {
        let towards_light = (-shine_direction).normalize_or(Vec3::Y);
        let outer = outer_half_angle.clamp(0.001, std::f32::consts::PI * 0.499);
        let inner = inner_half_angle.clamp(0.0, outer);
        Self {
            pos_kind: [position.x, position.y, position.z, 2.0],
            dir_range: [
                towards_light.x,
                towards_light.y,
                towards_light.z,
                range.max(0.0),
            ],
            color_intensity: [
                linear_color[0],
                linear_color[1],
                linear_color[2],
                intensity.max(0.0),
            ],
            spot_shadow: [inner.cos(), outer.cos(), -1.0, 0.015],
        }
    }

    /// Creates a sky-to-ground hemisphere diffuse irradiance light aligned with `up`.
    #[inline]
    pub fn hemisphere(
        up: Vec3,
        sky_linear: [f32; 3],
        ground_linear: [f32; 3],
        intensity: f32,
    ) -> Self {
        let u = up.normalize_or(Vec3::Y);
        Self {
            pos_kind: [0.0, 0.0, 0.0, 3.0],
            dir_range: [u.x, u.y, u.z, 0.0],
            color_intensity: [
                sky_linear[0],
                sky_linear[1],
                sky_linear[2],
                intensity.max(0.0),
            ],
            spot_shadow: [ground_linear[0], ground_linear[1], ground_linear[2], 0.0],
        }
    }

    /// Associates this light with shadow-atlas `slot` (`0..MAX_SHADOW_MAPS`).
    ///
    /// Ignored for [`Self::hemisphere`] lights (whose `spot_shadow` holds ground RGB).
    #[inline]
    #[must_use]
    pub fn with_shadow_slot(mut self, slot: usize) -> Self {
        if self.pos_kind[3] < 2.5 && slot < MAX_SHADOW_MAPS {
            self.spot_shadow[2] = slot as f32;
        }
        self
    }

    /// Sets the world-space normal offset applied before projecting shadow receiver points
    /// (default `0.015`).
    #[inline]
    #[must_use]
    pub fn with_shadow_normal_offset(mut self, normal_offset: f32) -> Self {
        if self.pos_kind[3] < 2.5 {
            self.spot_shadow[3] = normal_offset.max(0.0);
        }
        self
    }
}

/// Multi-light, shadow-aware scene lighting configuration uploaded via
/// [`InstancedMeshPass::upload_lit`].
#[derive(Clone, Debug, PartialEq)]
pub struct SceneLighting {
    /// **Linear** RGB tint of the base ambient studio fill.
    pub ambient_color: [f32; 3],
    /// Base ambient studio fill multiplier.
    pub ambient_intensity: f32,
    /// Analytic studio IBL reflection intensity (`1.0` = standard studio reflection).
    pub environment_intensity: f32,
    /// Counter-fill & grazing Fresnel rim intensity.
    pub rim_intensity: f32,
    /// Optional box-face UV edge bevel highlight (`0.0` for smooth meshes).
    pub bevel: f32,
    /// **Linear** RGB distance fog color.
    pub fog_color: [f32; 3],
    /// Distance from camera where fog starts.
    pub fog_near: f32,
    /// Distance from camera where fog reaches 100% (`fog_far <= fog_near` disables fog).
    pub fog_far: f32,
    /// Active dynamic lights (up to [`MAX_LIGHTS`]; excess lights are truncated on upload).
    pub lights: Vec<GpuLight>,
    /// Shadow-atlas tile transforms and receiver biases for up to [`MAX_SHADOW_MAPS`] casters.
    pub shadows: [GpuShadowSlot; MAX_SHADOW_MAPS],
    /// Number of active shadow slots in [`Self::shadows`] (`0..=MAX_SHADOW_MAPS as u32`).
    pub shadow_count: u32,
    /// Pixel side length of the bound [`crate::ShadowAtlas`] (used for 3×3 PCF texel pitch).
    pub shadow_atlas_size: f32,
    /// When `true`, outputs raw linear HDR radiance without the built-in LDR highlight rolloff
    /// (intended for rendering into [`crate::EffectComposer`]'s `Rgba16Float` HDR target).
    pub hdr_output: bool,
}

impl Default for SceneLighting {
    fn default() -> Self {
        Self::from_legacy(&Lighting::default())
    }
}

impl SceneLighting {
    /// Converts a single-sun legacy [`Lighting`] descriptor into an equivalent [`SceneLighting`]
    /// with zero active shadow maps.
    pub fn from_legacy(lighting: &Lighting) -> Self {
        Self {
            ambient_color: lighting.ambient_color,
            ambient_intensity: lighting.ambient,
            environment_intensity: lighting.specular,
            rim_intensity: lighting.rim_light,
            bevel: lighting.bevel,
            fog_color: lighting.fog_color,
            fog_near: lighting.fog_near,
            fog_far: lighting.fog_far,
            lights: vec![GpuLight::directional(
                lighting.sun_dir,
                lighting.sun_color,
                lighting.diffuse,
            )],
            shadows: [GpuShadowSlot::zeroed(); MAX_SHADOW_MAPS],
            shadow_count: 0,
            shadow_atlas_size: SHADOW_ATLAS_SIZE as f32,
            hdr_output: false,
        }
    }

    /// Enables or disables raw linear HDR radiance output (default `false`).
    #[inline]
    #[must_use]
    pub const fn with_hdr_output(mut self, hdr_output: bool) -> Self {
        self.hdr_output = hdr_output;
        self
    }
}

/// One instanced 3D mesh draw record (112 bytes, 16-byte aligned for the GPU).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct InstanceData {
    /// `xyz` world position; `w < 0` draws flat unlit color, `w >= 0` is emissive self-illumination.
    pub pos_emissive: [f32; 4],
    /// `xyz` per-axis scale applied to the mesh's local vertices; `w` fog weight (`1` = fogged, `0` = unfogged).
    pub scale_fog: [f32; 4],
    /// Unit rotation quaternion `[x, y, z, w]`.
    pub rotation: [f32; 4],
    /// **Linear** RGB base color in `xyz`; `w` = `metallic` (`0.0..=1.0`).
    pub color_metallic: [f32; 4],
    /// `x` = `roughness` (`0.04..=1.0`), `y` = `rim` (`0.0..=2.0`),
    /// `z` = `opacity` (`0.0..=1.0`, default `1.0`),
    /// `w` = `normal_scale` (default `0.0` when untextured).
    pub material_params: [f32; 4],
    /// UV transform `[uv_scale_x, uv_scale_y, uv_offset_x, uv_offset_y]` (default `[1.0, 1.0, 0.0, 0.0]`).
    pub uv_transform: [f32; 4],
    /// `x` = `receive_shadow` (`1.0` default, `0.0` disabled); `yzw` reserved (`0.0`).
    pub shadow_flags: [f32; 4],
}

impl InstanceData {
    /// An instance at `position` with non-uniform `scale`, `rotation`, and **linear** RGB color
    /// (defaulting to a balanced satin finish: `metallic = 0.1`, `roughness = 0.38`,
    /// `opacity = 1.0`, `normal_scale = 0.0`, `receive_shadow = true`).
    #[inline]
    pub fn new(position: Vec3, scale: Vec3, rotation: Quat, linear_rgb: [f32; 3]) -> Self {
        Self {
            pos_emissive: [position.x, position.y, position.z, 0.0],
            scale_fog: [scale.x, scale.y, scale.z, 1.0],
            rotation: rotation.to_array(),
            color_metallic: [linear_rgb[0], linear_rgb[1], linear_rgb[2], 0.1],
            material_params: [0.38, 0.25, 1.0, 0.0],
            uv_transform: [1.0, 1.0, 0.0, 0.0],
            shadow_flags: [1.0, 0.0, 0.0, 0.0],
        }
    }

    /// Builds an instance directly from a [`Transform`].
    #[inline]
    pub fn from_transform(transform: Transform, linear_rgb: [f32; 3]) -> Self {
        Self::new(
            transform.position,
            transform.scale,
            transform.rotation,
            linear_rgb,
        )
    }

    /// Decomposes a world `Mat4` (such as [`relic_core::SceneGraph::world_matrix`]) into an instance.
    #[inline]
    pub fn from_matrix(world: Mat4, linear_rgb: [f32; 3]) -> Self {
        let (scale, rotation, position) = world.to_scale_rotation_translation();
        Self::new(position, scale, rotation, linear_rgb)
    }

    /// Convenience for a unit-box [`InstancedMeshPass::boxes`] pass: a box of `size` at `center`.
    #[inline]
    pub fn box_at(center: Vec3, size: Vec3, rotation: Quat, linear_rgb: [f32; 3]) -> Self {
        Self::new(center, size, rotation, linear_rgb)
    }

    /// Convenience for a unit-box [`InstancedMeshPass::boxes`] pass: a cube of edge `size`.
    #[inline]
    pub fn cube(center: Vec3, size: f32, rotation: Quat, linear_rgb: [f32; 3]) -> Self {
        Self::new(center, Vec3::splat(size), rotation, linear_rgb)
    }

    /// Convenience for a unit-radius [`InstancedMeshPass::spheres`] pass: a sphere of `radius`.
    #[inline]
    pub fn sphere(center: Vec3, radius: f32, linear_rgb: [f32; 3]) -> Self {
        Self::new(center, Vec3::splat(radius), Quat::IDENTITY, linear_rgb)
    }

    /// Applies a complete [`Material`] (`color`, `metallic`, `roughness`, `emissive`, `rim`).
    #[inline]
    #[must_use]
    pub fn with_material(mut self, material: Material) -> Self {
        self.color_metallic = [
            material.color[0],
            material.color[1],
            material.color[2],
            material.metallic.clamp(0.0, 1.0),
        ];
        self.material_params[0] = material.roughness.clamp(0.04, 1.0);
        self.material_params[1] = material.rim.clamp(0.0, 2.0);
        self.pos_emissive[3] = material.emissive.max(0.0);
        self
    }

    /// Sets the metallic factor (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn with_metallic(mut self, metallic: f32) -> Self {
        self.color_metallic[3] = metallic.clamp(0.0, 1.0);
        self
    }

    /// Sets perceptual roughness (`0.04..=1.0`).
    #[inline]
    #[must_use]
    pub fn with_roughness(mut self, roughness: f32) -> Self {
        self.material_params[0] = roughness.clamp(0.04, 1.0);
        self
    }

    /// Sets grazing-angle rim intensity (`0.0..=2.0`).
    #[inline]
    #[must_use]
    pub fn with_rim(mut self, rim: f32) -> Self {
        self.material_params[1] = rim.clamp(0.0, 2.0);
        self
    }

    /// Sets surface opacity (`0.0..=1.0`, multiplied with the albedo texture's alpha channel).
    #[inline]
    #[must_use]
    pub fn with_opacity(mut self, opacity: f32) -> Self {
        self.material_params[2] = opacity.clamp(0.0, 1.0);
        self
    }

    /// Sets tangent-space normal-map perturbation strength (`0.0` disables normal mapping).
    #[inline]
    #[must_use]
    pub fn with_normal_scale(mut self, normal_scale: f32) -> Self {
        self.material_params[3] = normal_scale;
        self
    }

    /// Sets UV tiling `scale` and translation `offset` (`uv = vertex_uv * scale + offset`).
    #[inline]
    #[must_use]
    pub fn with_uv_transform(mut self, scale: [f32; 2], offset: [f32; 2]) -> Self {
        self.uv_transform = [scale[0], scale[1], offset[0], offset[1]];
        self
    }

    /// Controls whether this instance receives PCF shadows from shadow-casting lights.
    #[inline]
    #[must_use]
    pub fn with_receive_shadow(mut self, receive_shadow: bool) -> Self {
        self.shadow_flags[0] = if receive_shadow { 1.0 } else { 0.0 };
        self
    }

    /// Draws flat unlit at full base color.
    #[inline]
    #[must_use]
    pub fn emissive(mut self) -> Self {
        self.pos_emissive[3] = -1.0;
        self
    }

    /// Adds self-illumination / glow boost (`0` = none). Ignored if flat [`Self::emissive`].
    #[inline]
    #[must_use]
    pub fn with_glow(mut self, glow: f32) -> Self {
        if self.pos_emissive[3] >= 0.0 {
            self.pos_emissive[3] = glow.max(0.0);
        }
        self
    }

    /// Excludes this instance from distance fog.
    #[inline]
    #[must_use]
    pub fn unfogged(mut self) -> Self {
        self.scale_fog[3] = 0.0;
        self
    }

    /// World position of the instance origin.
    #[inline]
    pub fn position(&self) -> Vec3 {
        Vec3::new(
            self.pos_emissive[0],
            self.pos_emissive[1],
            self.pos_emissive[2],
        )
    }
}

/// Scene-wide key light, studio reflection intensity, optional face-edge bevel, and linear fog
/// for an [`InstancedMeshPass`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lighting {
    /// Direction *towards* the primary key light (normalized in the shader).
    pub sun_dir: Vec3,
    /// **Linear** RGB tint of the primary key light (`[1.0, 1.0, 1.0]` = neutral white).
    pub sun_color: [f32; 3],
    /// Ambient / studio fill intensity.
    pub ambient: f32,
    /// **Linear** RGB tint of the ambient hemisphere fill (`[1.0, 1.0, 1.0]` = neutral white).
    pub ambient_color: [f32; 3],
    /// Key light radiance multiplier.
    pub diffuse: f32,
    /// Studio reflection & GGX specular intensity multiplier (`1.0` = standard PBR studio).
    pub specular: f32,
    /// Cool rim / counter-fill light intensity (`0.0` disables counter-fill).
    pub rim_light: f32,
    /// Face-UV edge bevel highlight (`0.0` for smooth spheres/planes; `0.06..0.2` for beveled boxes).
    pub bevel: f32,
    /// **Linear** fog color (usually matches the target clear color).
    pub fog_color: [f32; 3],
    /// Distance from the camera where fog begins.
    pub fog_near: f32,
    /// Distance where fog reaches 100%; `fog_far <= fog_near` disables fog.
    pub fog_far: f32,
}

impl Default for Lighting {
    fn default() -> Self {
        Self {
            sun_dir: Vec3::new(-0.45, 0.78, 0.72),
            sun_color: [1.0, 1.0, 1.0],
            ambient: 0.36,
            ambient_color: [1.0, 1.0, 1.0],
            diffuse: 1.15,
            specular: 1.0,
            rim_light: 0.42,
            bevel: 0.0,
            fog_color: [0.0, 0.0, 0.0],
            fog_near: 0.0,
            fog_far: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct MeshUniforms {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    /// `xyz` linear fog RGB, `w` `hdr_output` (`1.0` = raw linear HDR, `0.0` = LDR rolloff).
    fog_color: [f32; 4],
    /// `x` environment_intensity, `y` rim_intensity, `z` bevel, `w` fog_near.
    env_params: [f32; 4],
    /// `xyz` linear ambient RGB tint, `w` ambient_intensity.
    ambient: [f32; 4],
    /// `x` light_count, `y` shadow_count, `z` shadow_atlas_size, `w` fog_range.
    counts: [f32; 4],
    lights: [GpuLight; MAX_LIGHTS],
    shadows: [GpuShadowSlot; MAX_SHADOW_MAPS],
}

impl MeshUniforms {
    pub(crate) fn from_scene_lighting(camera: &Camera, scene: &SceneLighting) -> Self {
        let fog_range = (scene.fog_far - scene.fog_near).max(0.0);
        let light_count = scene.lights.len().min(MAX_LIGHTS);
        let mut lights = [GpuLight::zeroed(); MAX_LIGHTS];
        lights[..light_count].copy_from_slice(&scene.lights[..light_count]);
        let shadow_count = scene.shadow_count.min(MAX_SHADOW_MAPS as u32);
        let hdr_flag = if scene.hdr_output { 1.0 } else { 0.0 };
        Self {
            view_proj: camera.view_proj().to_cols_array_2d(),
            camera_pos: [camera.eye.x, camera.eye.y, camera.eye.z, 1.0],
            fog_color: [
                scene.fog_color[0],
                scene.fog_color[1],
                scene.fog_color[2],
                hdr_flag,
            ],
            env_params: [
                scene.environment_intensity,
                scene.rim_intensity,
                scene.bevel,
                scene.fog_near,
            ],
            ambient: [
                scene.ambient_color[0],
                scene.ambient_color[1],
                scene.ambient_color[2],
                scene.ambient_intensity,
            ],
            counts: [
                light_count as f32,
                shadow_count as f32,
                scene.shadow_atlas_size.max(1.0),
                fog_range,
            ],
            lights,
            shadows: scene.shadows,
        }
    }
}

pub(crate) const VERTEX_ATTRS: [wgpu::VertexAttribute; 3] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2];
const INSTANCE_ATTRS: [wgpu::VertexAttribute; 7] = wgpu::vertex_attr_array![
    3 => Float32x4,
    4 => Float32x4,
    5 => Float32x4,
    6 => Float32x4,
    7 => Float32x4,
    8 => Float32x4,
    9 => Float32x4
];

const MESH_WGSL: &str = r#"
const PI: f32 = 3.14159265359;

struct GpuLight {
    pos_kind: vec4<f32>,
    dir_range: vec4<f32>,
    color_intensity: vec4<f32>,
    spot_shadow: vec4<f32>,
};

struct ShadowSlot {
    light_view_proj: mat4x4<f32>,
    atlas_rect_bias: vec4<f32>,
};

struct Uniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    fog_color: vec4<f32>,
    env_params: vec4<f32>,
    ambient: vec4<f32>,
    counts: vec4<f32>,
    lights: array<GpuLight, 128>,
    shadows: array<ShadowSlot, 4>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var shadow_atlas: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;

@group(1) @binding(0) var mat_sampler: sampler;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;
@group(1) @binding(2) var normal_tex: texture_2d<f32>;
@group(1) @binding(3) var roughness_tex: texture_2d<f32>;
@group(1) @binding(4) var emissive_tex: texture_2d<f32>;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) inst_pos_emissive: vec4<f32>,
    @location(4) inst_scale_fog: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
    @location(6) inst_color_metallic: vec4<f32>,
    @location(7) inst_material: vec4<f32>,
    @location(8) inst_uv_transform: vec4<f32>,
    @location(9) inst_shadow_flags: vec4<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) color_metallic: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) emissive_fog_shadow: vec3<f32>,
    @location(5) mat_params: vec4<f32>,
};

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

@vertex
fn vs_main(v: VertIn) -> VertOut {
    let scaled = v.pos * v.inst_scale_fog.xyz;
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);
    let safe_scale = max(abs(v.inst_scale_fog.xyz), vec3<f32>(1e-5));
    let world_normal = normalize(quat_rotate(v.inst_rot, v.normal / safe_scale));

    var out: VertOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = world_normal;
    out.color_metallic = v.inst_color_metallic;
    out.uv = v.uv * v.inst_uv_transform.xy + v.inst_uv_transform.zw;
    out.emissive_fog_shadow = vec3<f32>(
        v.inst_pos_emissive.w,
        v.inst_scale_fog.w,
        v.inst_shadow_flags.x,
    );
    out.mat_params = v.inst_material;
    return out;
}

fn d_ggx(ndoth: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-5);
}

fn g_schlick_ggx(ndotv: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) * 0.125;
    return ndotv / max(ndotv * (1.0 - k) + k, 1e-5);
}

fn g_smith(ndotv: f32, ndotl: f32, roughness: f32) -> f32 {
    return g_schlick_ggx(ndotv, roughness) * g_schlick_ggx(ndotl, roughness);
}

fn f_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn f_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    let max_f = max(vec3<f32>(1.0 - roughness), f0);
    return f0 + (max_f - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn studio_env(refl: vec3<f32>, key_dir: vec3<f32>, key_tint: vec3<f32>, roughness: f32) -> vec3<f32> {
    let sky_t = smoothstep(-0.2, 0.9, refl.y);
    let ground = vec3<f32>(0.025, 0.022, 0.02);
    let zenith = vec3<f32>(0.24, 0.27, 0.34);
    let horizon = vec3<f32>(0.42, 0.40, 0.38) * exp(-abs(refl.y) * 5.0);

    // Overhead studio softbox + secondary cool rim panel, blurred as roughness rises.
    let soft_sharp = mix(28.0, 2.5, roughness);
    let softbox = pow(max(dot(refl, normalize(key_dir + vec3<f32>(0.0, 0.45, 0.0))), 0.0), soft_sharp)
        * (1.6 - 1.05 * roughness) * vec3<f32>(1.0, 0.96, 0.88) * key_tint;
    let cool_panel = pow(max(dot(refl, normalize(vec3<f32>(0.7, 0.35, -0.6))), 0.0), mix(18.0, 2.0, roughness))
        * (0.75 - 0.45 * roughness) * vec3<f32>(0.68, 0.82, 1.0);

    return mix(ground, zenith, sky_t) + horizon * (1.0 - 0.5 * roughness) + softbox + cool_panel;
}

fn brdf_light(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    radiance: vec3<f32>,
    albedo: vec3<f32>,
    f0: vec3<f32>,
    metallic: f32,
    roughness: f32,
) -> vec3<f32> {
    let ndotl = max(dot(n, l), 0.0);
    if ndotl <= 0.0 {
        return vec3<f32>(0.0);
    }
    let ndotv = max(dot(n, v), 1e-4);
    let h = normalize(v + l);
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v, h), 0.0);

    let alpha = max(roughness * roughness, 0.002);
    let d = d_ggx(ndoth, alpha);
    let g = g_smith(ndotv, ndotl, roughness);
    let f = f_schlick(vdoth, f0);

    let spec = (d * g * f) / max(4.0 * ndotv * ndotl, 1e-4);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    return (kd * albedo / PI + spec) * radiance * ndotl;
}

fn distance_attenuation(dist: f32, cutoff_range: f32) -> f32 {
    let inv_sq = 1.0 / max(dist * dist, 0.04);
    if cutoff_range <= 0.0 {
        return inv_sq;
    }
    let ratio = dist / cutoff_range;
    let r2 = ratio * ratio;
    let window = clamp(1.0 - r2 * r2, 0.0, 1.0);
    return inv_sq * window * window;
}

fn get_shadow_slot(idx: u32) -> ShadowSlot {
    switch idx {
        case 0u: { return u.shadows[0]; }
        case 1u: { return u.shadows[1]; }
        case 2u: { return u.shadows[2]; }
        default: { return u.shadows[3]; }
    }
}

fn sample_shadow_pcf(
    slot_idx: u32,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    light_dir: vec3<f32>,
    normal_offset: f32,
) -> f32 {
    let shadow_count = u32(u.counts.y);
    if slot_idx >= shadow_count {
        return 1.0;
    }
    let slot = get_shadow_slot(slot_idx);
    let tile_size = slot.atlas_rect_bias.z;
    if tile_size <= 0.0 {
        return 1.0;
    }
    let ndotl = clamp(dot(geom_n, light_dir), 0.0, 1.0);
    let offset_pos = world_pos + geom_n * (normal_offset * (1.0 - 0.5 * ndotl));
    let clip = slot.light_view_proj * vec4<f32>(offset_pos, 1.0);
    if clip.w <= 1e-6 {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    let local_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if local_uv.x < 0.0 || local_uv.x > 1.0 || local_uv.y < 0.0 || local_uv.y > 1.0
        || ndc.z < 0.0 || ndc.z > 1.0 {
        return 1.0;
    }
    let tile_min = slot.atlas_rect_bias.xy;
    let base_uv = tile_min + local_uv * tile_size;
    let inv_atlas = 1.0 / max(u.counts.z, 1.0);
    let half_texel = 0.5 * inv_atlas;
    let uv_min = tile_min + vec2<f32>(half_texel);
    let uv_max = tile_min + vec2<f32>(tile_size - half_texel);
    let slope_bias = slot.atlas_rect_bias.w * (1.0 + 1.5 * (1.0 - ndotl));
    let ref_depth = clamp(ndc.z - slope_bias, 0.0, 1.0);

    var sum = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let tap_offset = vec2<f32>(f32(dx), f32(dy)) * inv_atlas;
            let sample_uv = clamp(base_uv + tap_offset, uv_min, uv_max);
            sum += textureSampleCompareLevel(shadow_atlas, shadow_sampler, sample_uv, ref_depth);
        }
    }
    return sum * (1.0 / 9.0);
}

fn perturb_normal(
    geom_n: vec3<f32>,
    dp1: vec3<f32>,
    dp2: vec3<f32>,
    duv1: vec2<f32>,
    duv2: vec2<f32>,
    map_rgb: vec3<f32>,
    normal_scale: f32,
) -> vec3<f32> {
    if abs(normal_scale) <= 1e-4 {
        return geom_n;
    }
    let det = duv1.x * duv2.y - duv1.y * duv2.x;
    if abs(det) <= 1e-10 {
        return geom_n;
    }
    let sign_det = select(-1.0, 1.0, det >= 0.0);
    let pu = (dp1 * duv2.y - dp2 * duv1.y) * sign_det;
    let pv = (dp2 * duv1.x - dp1 * duv2.x) * sign_det;
    let t_ortho = pu - geom_n * dot(geom_n, pu);
    let b_ortho = pv - geom_n * dot(geom_n, pv);
    let t_len2 = dot(t_ortho, t_ortho);
    let b_len2 = dot(b_ortho, b_ortho);
    if t_len2 <= 1e-10 || b_len2 <= 1e-10 {
        return geom_n;
    }
    let t = t_ortho * inverseSqrt(t_len2);
    let b = b_ortho * inverseSqrt(b_len2);
    let ts_n = vec3<f32>(
        (map_rgb.x * 2.0 - 1.0) * normal_scale,
        (map_rgb.y * 2.0 - 1.0) * normal_scale,
        max(map_rgb.z * 2.0 - 1.0, 1e-3),
    );
    return normalize(t * ts_n.x + b * ts_n.y + geom_n * ts_n.z);
}

@fragment
fn fs_main(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    // CRITICAL PORTABILITY: sample all material textures and compute screen-space derivatives
    // unconditionally in uniform control flow BEFORE any per-instance branch.
    let albedo_sample = textureSample(albedo_tex, mat_sampler, in.uv);
    let normal_sample = textureSample(normal_tex, mat_sampler, in.uv);
    let roughness_sample = textureSample(roughness_tex, mat_sampler, in.uv);
    let emissive_sample = textureSample(emissive_tex, mat_sampler, in.uv);
    let dp1 = dpdx(in.world_pos);
    let dp2 = dpdy(in.world_pos);
    let duv1 = dpdx(in.uv);
    let duv2 = dpdy(in.uv);

    let albedo = in.color_metallic.rgb * albedo_sample.rgb;
    let alpha = clamp(in.mat_params.z * albedo_sample.a, 0.0, 1.0);
    let glow = in.emissive_fog_shadow.x;
    var shaded = albedo;

    if glow >= 0.0 {
        let metallic = clamp(in.color_metallic.w, 0.0, 1.0);
        let roughness = clamp(in.mat_params.x * roughness_sample.g, 0.04, 1.0);
        let rim_strength = max(in.mat_params.y, 0.0);
        let normal_scale = in.mat_params.w;
        let receive_shadow = in.emissive_fog_shadow.z >= 0.5;

        let face_sign = select(-1.0, 1.0, front_facing);
        let geom_n = normalize(in.world_normal) * face_sign;
        let n = perturb_normal(geom_n, dp1, dp2, duv1, duv2, normal_sample.rgb, normal_scale);
        let v = normalize(u.camera_pos.xyz - in.world_pos);
        let ndotv = max(dot(n, v), 1e-4);

        let f0 = mix(vec3<f32>(0.045), albedo, metallic);
        let env_scale = max(u.env_params.x, 0.0);
        let rim_global = max(u.env_params.y, 0.0);
        let bevel_strength = u.env_params.z;

        var lo = vec3<f32>(0.0);
        var hemi_extra = vec3<f32>(0.0);
        var primary_key_dir = normalize(vec3<f32>(-0.45, 0.78, 0.72));
        var primary_key_tint = vec3<f32>(1.0);
        var found_dir = false;

        let light_count = min(u32(u.counts.x), 128u);
        for (var i: u32 = 0u; i < light_count; i = i + 1u) {
            let light = u.lights[i];
            let kind = light.pos_kind.w;
            let l_color = light.color_intensity.rgb;
            let l_intensity = light.color_intensity.w;

            if kind < 0.5 {
                // Directional light.
                let l = normalize(light.dir_range.xyz);
                if !found_dir {
                    primary_key_dir = l;
                    primary_key_tint = l_color;
                    found_dir = true;
                }
                var shadow = 1.0;
                if receive_shadow && light.spot_shadow.z >= -0.25 {
                    shadow = sample_shadow_pcf(
                        u32(light.spot_shadow.z + 0.5),
                        in.world_pos,
                        geom_n,
                        l,
                        light.spot_shadow.w,
                    );
                }
                let rad = vec3<f32>(1.0, 0.97, 0.92) * l_color * (l_intensity * 2.35 * shadow);
                lo += brdf_light(n, v, l, rad, albedo, f0, metallic, roughness);
            } else if kind < 1.5 {
                // Point light.
                let to_light = light.pos_kind.xyz - in.world_pos;
                let dist = length(to_light);
                let l = to_light / max(dist, 1e-4);
                let atten = distance_attenuation(dist, light.dir_range.w);
                let rad = l_color * (l_intensity * 2.35 * atten);
                lo += brdf_light(n, v, l, rad, albedo, f0, metallic, roughness);
            } else if kind < 2.5 {
                // Spot light.
                let to_light = light.pos_kind.xyz - in.world_pos;
                let dist = length(to_light);
                let l = to_light / max(dist, 1e-4);
                let spot_axis = normalize(light.dir_range.xyz);
                let cos_theta = dot(l, spot_axis);
                let cos_inner = light.spot_shadow.x;
                let cos_outer = light.spot_shadow.y;
                let cone = smoothstep(cos_outer, max(cos_inner, cos_outer + 1e-4), cos_theta);
                if cone > 0.0 {
                    let atten = distance_attenuation(dist, light.dir_range.w);
                    var shadow = 1.0;
                    if receive_shadow && light.spot_shadow.z >= -0.25 {
                        shadow = sample_shadow_pcf(
                            u32(light.spot_shadow.z + 0.5),
                            in.world_pos,
                            geom_n,
                            l,
                            light.spot_shadow.w,
                        );
                    }
                    let rad = l_color * (l_intensity * 2.35 * atten * cone * shadow);
                    lo += brdf_light(n, v, l, rad, albedo, f0, metallic, roughness);
                }
            } else {
                // Hemisphere light.
                let up = normalize(light.dir_range.xyz);
                let hemi_t = dot(n, up) * 0.5 + 0.5;
                hemi_extra += mix(light.spot_shadow.rgb, l_color, hemi_t) * l_intensity;
            }
        }

        // Cool counter-fill light opposite the primary directional key.
        if rim_global > 0.0 {
            let fill_dir = normalize(vec3<f32>(-primary_key_dir.x * 0.8, 0.35, -primary_key_dir.z * 0.9));
            let fill_rad = vec3<f32>(0.72, 0.82, 1.0) * (rim_global * 1.45);
            lo += brdf_light(n, v, fill_dir, fill_rad, albedo, f0, metallic, roughness) * env_scale;
        }

        // Analytic studio IBL (hemisphere diffuse + softbox environment reflection).
        let f_env = f_schlick_roughness(ndotv, f0, roughness);
        let kd_env = (vec3<f32>(1.0) - f_env) * (1.0 - metallic);
        let hemi = mix(vec3<f32>(0.32, 0.30, 0.28), vec3<f32>(0.88, 0.92, 1.0), n.y * 0.5 + 0.5);
        let ambient_diff = kd_env * albedo * (hemi * u.ambient.rgb * u.ambient.w + hemi_extra);

        let refl = reflect(-v, n);
        let env_spec = studio_env(refl, primary_key_dir, primary_key_tint, roughness) * f_env * env_scale;

        // Subtle grazing rim + optional box-face UV bevel highlight.
        let fresnel_rim = pow(1.0 - ndotv, 3.5) * rim_strength * rim_global
            * mix(vec3<f32>(0.55, 0.65, 0.8), albedo, metallic * 0.75);

        var bevel = vec3<f32>(0.0);
        if bevel_strength > 0.0001 {
            let edge = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
            let ndl = max(dot(n, primary_key_dir), 0.0);
            let b = (1.0 - smoothstep(0.0, 0.07, edge)) * bevel_strength * (0.35 + 0.65 * ndl);
            bevel = mix(albedo, vec3<f32>(1.0, 0.97, 0.9), 0.45) * b;
        }

        let emissive_term = in.color_metallic.rgb * emissive_sample.rgb * (glow * 1.15);
        let hdr = ambient_diff + env_spec + lo + fresnel_rim + bevel + emissive_term;
        if u.fog_color.w >= 0.5 {
            shaded = hdr;
        } else {
            // Gentle filmic highlight rolloff keeps blazing GGX metallic glints rich without clipping.
            shaded = hdr / (vec3<f32>(1.0) + hdr * 0.22);
        }
    }

    var rgb = shaded;
    let fog_near = u.env_params.w;
    let fog_range = u.counts.w;
    if fog_range > 0.0001 && in.emissive_fog_shadow.y > 0.5 {
        let dist = length(in.world_pos - u.camera_pos.xyz);
        let fog = clamp((dist - fog_near) / fog_range, 0.0, 1.0);
        rgb = mix(shaded, u.fog_color.rgb, fog);
    }
    return vec4<f32>(rgb, alpha);
}
"#;

/// Draws up to `capacity` [`InstanceData`] transforms of a [`MeshData`] with multi-light PBR
/// shading, PCF shadow sampling, 4-slot material textures, and 12 pre-built blend/depth/cull
/// pipeline permutations.
#[derive(Debug)]
pub struct InstancedMeshPass {
    pipelines: [wgpu::RenderPipeline; 12],
    scene_bgl: wgpu::BindGroupLayout,
    defaults: DefaultTextures,
    _dummy_shadow_texture: wgpu::Texture,
    dummy_shadow_view: wgpu::TextureView,
    dummy_shadow_sampler: wgpu::Sampler,
    dummy_shadow_init_cmd: Option<wgpu::CommandBuffer>,
    vertex_buf: wgpu::Buffer,
    vertex_capacity: usize,
    index_buf: wgpu::Buffer,
    index_count: u32,
    instance_buf: wgpu::Buffer,
    uniform_buf: wgpu::Buffer,
    default_scene_bg: wgpu::BindGroup,
    active_scene_bg: Option<wgpu::BindGroup>,
    capacity: usize,
    count: u32,
}

impl InstancedMeshPass {
    /// Builds an instanced pass over `mesh` for `formats` with room for `capacity` instances.
    pub fn new(
        device: &wgpu::Device,
        formats: TargetFormats,
        mesh: &MeshData,
        capacity: usize,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-mesh-shader"),
            source: wgpu::ShaderSource::Wgsl(MESH_WGSL.into()),
        });
        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-mesh-scene-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let defaults = DefaultTextures::from_device(device);
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-mesh-pl"),
            bind_group_layouts: &[Some(&scene_bgl), Some(&defaults.layout)],
            immediate_size: 0,
        });
        let buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &VERTEX_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<InstanceData>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &INSTANCE_ATTRS,
            }),
        ];
        let pipelines = std::array::from_fn(|i| {
            let key = MeshPipelineKey::from_index(i);
            let compare = if key.depth_write {
                wgpu::CompareFunction::Less
            } else {
                wgpu::CompareFunction::LessEqual
            };
            let cull_mode = if key.double_sided {
                None
            } else {
                Some(wgpu::Face::Back)
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("relic-mesh-pipeline"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &buffers,
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &color_target(formats.color, key.blend.to_blend_state()),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode,
                    ..Default::default()
                },
                depth_stencil: formats.depth_state(key.depth_write, compare),
                multisample: formats.multisample(),
                multiview_mask: None,
                cache: None,
            })
        });

        let gpu_verts: Vec<GpuVertex> = if mesh.vertices.is_empty() {
            vec![GpuVertex::zeroed()]
        } else {
            mesh.vertices
                .iter()
                .map(|v| GpuVertex {
                    pos: v.pos,
                    normal: v.normal,
                    uv: v.uv,
                })
                .collect()
        };
        let indices: &[u16] = if mesh.indices.is_empty() {
            &[0, 0, 0]
        } else {
            &mesh.indices
        };

        let vertex_capacity = gpu_verts.len();
        let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-mesh-vb"),
            contents: bytemuck::cast_slice(&gpu_verts),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });
        let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-mesh-ib"),
            contents: bytemuck::cast_slice(indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let capacity = capacity.max(1);
        let instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-mesh-instances"),
            size: (capacity * std::mem::size_of::<InstanceData>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-mesh-uniforms"),
            contents: bytemuck::bytes_of(&MeshUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let (dummy_shadow_texture, dummy_shadow_view) =
            create_depth_texture(device, "relic-mesh-dummy-shadow", 1);
        let dummy_shadow_sampler = create_shadow_comparison_sampler(device);
        let mut init_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-mesh-dummy-shadow-init"),
        });
        record_depth_clear_pass(
            &mut init_enc,
            &dummy_shadow_view,
            "relic-mesh-dummy-shadow-clear",
        );
        let dummy_shadow_init_cmd = Some(init_enc.finish());

        let default_scene_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-mesh-default-scene-bg"),
            layout: &scene_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&dummy_shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&dummy_shadow_sampler),
                },
            ],
        });

        Self {
            pipelines,
            scene_bgl,
            defaults,
            _dummy_shadow_texture: dummy_shadow_texture,
            dummy_shadow_view,
            dummy_shadow_sampler,
            dummy_shadow_init_cmd,
            vertex_buf,
            vertex_capacity,
            index_buf,
            index_count: mesh.indices.len() as u32,
            instance_buf,
            uniform_buf,
            default_scene_bg,
            active_scene_bg: None,
            capacity,
            count: 0,
        }
    }

    /// Convenience constructor for instanced unit boxes ([`MeshData::unit_box`]).
    pub fn boxes(device: &wgpu::Device, formats: TargetFormats, capacity: usize) -> Self {
        Self::new(device, formats, &MeshData::unit_box(), capacity)
    }

    /// Convenience constructor for instanced unit-radius spheres ([`MeshData::unit_sphere`]).
    pub fn spheres(
        device: &wgpu::Device,
        formats: TargetFormats,
        stacks: u32,
        slices: u32,
        capacity: usize,
    ) -> Self {
        Self::new(
            device,
            formats,
            &MeshData::unit_sphere(stacks, slices),
            capacity,
        )
    }

    /// Convenience constructor for instanced unit horizontal planes ([`MeshData::unit_plane`]).
    pub fn planes(device: &wgpu::Device, formats: TargetFormats, capacity: usize) -> Self {
        Self::new(device, formats, &MeshData::unit_plane(), capacity)
    }

    /// Updates the vertex buffer in place from `mesh` (growing vertex and index buffers if the
    /// vertex or index count changed, e.g. for morph-target deformation).
    pub fn update_vertices(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, mesh: &MeshData) {
        let gpu_verts: Vec<GpuVertex> = if mesh.vertices.is_empty() {
            vec![GpuVertex::zeroed()]
        } else {
            mesh.vertices
                .iter()
                .map(|v| GpuVertex {
                    pos: v.pos,
                    normal: v.normal,
                    uv: v.uv,
                })
                .collect()
        };
        if gpu_verts.len() <= self.vertex_capacity && mesh.indices.len() as u32 == self.index_count
        {
            queue.write_buffer(&self.vertex_buf, 0, bytemuck::cast_slice(&gpu_verts));
        } else {
            self.vertex_capacity = gpu_verts.len();
            self.vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-mesh-vb"),
                contents: bytemuck::cast_slice(&gpu_verts),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            });
            let indices: &[u16] = if mesh.indices.is_empty() {
                &[0, 0, 0]
            } else {
                &mesh.indices
            };
            self.index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-mesh-ib"),
                contents: bytemuck::cast_slice(indices),
                usage: wgpu::BufferUsages::INDEX,
            });
            self.index_count = mesh.indices.len() as u32;
        }
    }

    /// Maximum instances per frame before [`Self::ensure_capacity`] reallocates.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Grows the GPU instance buffer (rounding up to the next power of two) when `needed`
    /// exceeds [`Self::capacity`], so dynamic scenes never silently drop instances.
    pub fn ensure_capacity(&mut self, device: &wgpu::Device, needed: usize) {
        if needed <= self.capacity {
            return;
        }
        let new_cap = needed.next_power_of_two().max(1);
        self.instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-mesh-instances"),
            size: (new_cap * std::mem::size_of::<InstanceData>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.capacity = new_cap;
    }

    /// Instances uploaded by the last [`Self::upload`] or [`Self::upload_lit`].
    pub fn count(&self) -> u32 {
        self.count
    }

    /// GPU vertex buffer containing this pass's static mesh vertices.
    #[inline]
    pub fn vertex_buffer(&self) -> &wgpu::Buffer {
        &self.vertex_buf
    }

    /// GPU `u16` index buffer containing this pass's triangle list.
    #[inline]
    pub fn index_buffer(&self) -> &wgpu::Buffer {
        &self.index_buf
    }

    /// Number of `u16` indices in [`Self::index_buffer`].
    #[inline]
    pub fn index_count(&self) -> u32 {
        self.index_count
    }

    /// GPU instance buffer populated by [`Self::upload`] or [`Self::upload_lit`].
    #[inline]
    pub fn instance_buffer(&self) -> &wgpu::Buffer {
        &self.instance_buf
    }

    /// Shared `@group(1)` [`DefaultTextures`] owned by this pass.
    #[inline]
    pub fn default_textures(&self) -> &DefaultTextures {
        &self.defaults
    }

    fn flush_fallback_init(&mut self, queue: &wgpu::Queue) {
        self.defaults.ensure_uploaded(queue);
        if let Some(cmd) = self.dummy_shadow_init_cmd.take() {
            queue.submit([cmd]);
        }
    }

    /// Uploads camera, single-sun legacy [`Lighting`], and instances (extra instances beyond
    /// [`Self::capacity`] are dropped). Returns the number of instances that will be drawn.
    pub fn upload(
        &mut self,
        queue: &wgpu::Queue,
        camera: &Camera,
        lighting: &Lighting,
        instances: &[InstanceData],
    ) -> u32 {
        self.flush_fallback_init(queue);
        let scene_lighting = SceneLighting::from_legacy(lighting);
        let uniforms = MeshUniforms::from_scene_lighting(camera, &scene_lighting);
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        self.active_scene_bg = None;
        let _ = (&self.dummy_shadow_view, &self.dummy_shadow_sampler);

        let n = instances.len().min(self.capacity);
        if n > 0 {
            queue.write_buffer(&self.instance_buf, 0, bytemuck::cast_slice(&instances[..n]));
        }
        self.count = n as u32;
        self.count
    }

    /// Uploads camera, multi-light [`SceneLighting`], bound shadow-atlas view & comparison
    /// sampler, and `instances` (auto-growing the instance buffer if needed).
    ///
    /// Returns the number of uploaded instances.
    pub fn upload_lit(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        scene_lighting: &SceneLighting,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        instances: &[InstanceData],
    ) -> u32 {
        self.flush_fallback_init(queue);
        self.ensure_capacity(device, instances.len());

        let uniforms = MeshUniforms::from_scene_lighting(camera, scene_lighting);
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        self.active_scene_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-mesh-lit-scene-bg"),
            layout: &self.scene_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(shadow_sampler),
                },
            ],
        }));

        let n = instances.len().min(self.capacity);
        if n > 0 {
            queue.write_buffer(&self.instance_buf, 0, bytemuck::cast_slice(&instances[..n]));
        }
        self.count = n as u32;
        self.count
    }

    /// Records an opaque, untextured instanced draw of all uploaded instances (`0..self.count()`).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_styled(pass, MeshPipelineKey::OPAQUE, None, 0..self.count);
    }

    /// Records an instanced draw for `instance_range` using pipeline permutation `key` and
    /// optional `@group(1)` `material_bg` (`None` binds the `1 × 1` fallback textures).
    pub fn draw_styled(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        key: MeshPipelineKey,
        material_bg: Option<&wgpu::BindGroup>,
        instance_range: Range<u32>,
    ) {
        let start = instance_range.start.min(self.count);
        let end = instance_range.end.min(self.count);
        if start >= end || self.index_count == 0 {
            return;
        }
        let scene_bg = self
            .active_scene_bg
            .as_ref()
            .unwrap_or(&self.default_scene_bg);
        let mat_bg = material_bg.unwrap_or_else(|| self.defaults.bind_group());

        pass.set_pipeline(&self.pipelines[key.index()]);
        pass.set_bind_group(0, scene_bg, &[]);
        pass.set_bind_group(1, mat_bg, &[]);
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.set_vertex_buffer(1, self.instance_buf.slice(..));
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..self.index_count, 0, start..end);
    }

    /// Records `instance_range` of this mesh batch into an active [`crate::ShadowPass`] render
    /// pass (call [`crate::ShadowPass::bind_pipeline`] and
    /// [`crate::ShadowAtlas::set_tile_viewport`] first) using zero extra vertex buffers.
    pub fn draw_shadow(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        slot_bind_group: &wgpu::BindGroup,
        instance_range: Range<u32>,
    ) {
        let start = instance_range.start.min(self.count);
        let end = instance_range.end.min(self.count);
        if start >= end || self.index_count == 0 {
            return;
        }
        pass.set_bind_group(0, slot_bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.set_vertex_buffer(1, self.instance_buf.slice(..));
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..self.index_count, 0, start..end);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instance_light_and_uniform_layouts_are_16_byte_aligned_and_materials_compose() {
        assert_eq!(std::mem::size_of::<InstanceData>(), 112);
        assert_eq!(std::mem::size_of::<InstanceData>() % 16, 0);
        assert_eq!(std::mem::size_of::<GpuLight>(), 64);
        assert_eq!(std::mem::size_of::<GpuLight>() % 16, 0);
        assert_eq!(MAX_LIGHTS, 128);
        assert_eq!(std::mem::size_of::<MeshUniforms>(), 8656);
        assert_eq!(std::mem::size_of::<MeshUniforms>() % 16, 0);
        assert!(std::mem::size_of::<MeshUniforms>() <= 16_384);

        for i in 0..12 {
            assert_eq!(MeshPipelineKey::from_index(i).index(), i);
        }

        let gold = Material::metal([0.9, 0.7, 0.2], 0.08).with_rim(0.4);
        let inst = InstanceData::sphere(Vec3::ONE, 0.75, [0.0; 3])
            .with_material(gold)
            .with_glow(0.3)
            .with_opacity(0.65)
            .with_normal_scale(1.25)
            .with_uv_transform([2.0, 3.0], [0.25, 0.5])
            .with_receive_shadow(false)
            .unfogged();
        assert!((inst.color_metallic[3] - 1.0).abs() < 1e-6);
        assert!((inst.material_params[0] - 0.08).abs() < 1e-6);
        assert!((inst.material_params[2] - 0.65).abs() < 1e-6);
        assert!((inst.material_params[3] - 1.25).abs() < 1e-6);
        assert_eq!(inst.uv_transform, [2.0, 3.0, 0.25, 0.5]);
        assert!(inst.shadow_flags[0].abs() < 1e-6);
        assert!((inst.pos_emissive[3] - 0.3).abs() < 1e-6);
        assert!(inst.scale_fog[3].abs() < 1e-6);

        let e = inst.emissive().with_glow(2.0);
        assert!(
            e.pos_emissive[3] < 0.0,
            "glow must not cancel flat emissive"
        );
        assert_eq!(e.position(), Vec3::ONE);
    }

    #[test]
    fn gpu_light_constructors_encode_kinds_and_spot_cones_correctly() {
        let dir = GpuLight::directional(Vec3::new(0.0, 2.0, 0.0), [1.0, 0.9, 0.8], 1.5)
            .with_shadow_slot(2)
            .with_shadow_normal_offset(0.02);
        assert!(dir.pos_kind[3].abs() < 1e-6);
        assert!((dir.dir_range[1] - 1.0).abs() < 1e-6);
        assert!((dir.spot_shadow[2] - 2.0).abs() < 1e-6);
        assert!((dir.spot_shadow[3] - 0.02).abs() < 1e-6);

        let pt = GpuLight::point(Vec3::new(1.0, 2.0, 3.0), [0.2, 0.8, 1.0], 4.0, 12.0);
        assert!((pt.pos_kind[3] - 1.0).abs() < 1e-6);
        assert!((pt.dir_range[3] - 12.0).abs() < 1e-6);

        let spot = GpuLight::spot(
            Vec3::new(0.0, 5.0, 0.0),
            Vec3::NEG_Y,
            [1.0, 1.0, 1.0],
            3.0,
            20.0,
            0.3,
            0.6,
        )
        .with_shadow_slot(0);
        assert!((spot.pos_kind[3] - 2.0).abs() < 1e-6);
        // `dir_range.xyz` points *towards* the light (`-shine_direction == +Y`).
        assert!((spot.dir_range[1] - 1.0).abs() < 1e-6);
        assert!(spot.spot_shadow[0] > spot.spot_shadow[1]);
        assert!(spot.spot_shadow[2].abs() < 1e-6);

        let hemi = GpuLight::hemisphere(Vec3::Y, [0.6, 0.7, 1.0], [0.2, 0.15, 0.1], 0.5)
            .with_shadow_slot(1);
        assert!((hemi.pos_kind[3] - 3.0).abs() < 1e-6);
        // Hemisphere ground RGB in `spot_shadow.xyz` must not be clobbered by `with_shadow_slot`.
        assert!((hemi.spot_shadow[2] - 0.1).abs() < 1e-6);
    }

    #[test]
    fn directional_and_spot_pcf_shadows_darken_occluded_ground_pixels() {
        use relic_core::OrthographicCamera;

        use crate::{
            DEFAULT_SHADOW_BIAS, GpuContext, OffscreenTarget, ShadowAtlas, ShadowPass,
            directional_shadow_matrix, spot_shadow_matrix,
        };

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let (w, h) = (96_u32, 96_u32);
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let atlas = ShadowAtlas::with_size(&gpu.device, 1024);
        let shadow_pass = ShadowPass::new(&gpu.device);

        // Top-down orthographic camera spanning [-3..+3] on X and Z.
        // World (0, 0, -1.5) maps to y = 24 (upper half), world (0, 0, +1.5) maps to y = 72 (lower half).
        let cam = OrthographicCamera::new(3.0, 1.0, 0.1, 25.0).look_at_with_up(
            Vec3::new(0.0, 8.0, 0.0),
            Vec3::ZERO,
            Vec3::NEG_Z,
        );

        let mut ground = InstancedMeshPass::planes(&gpu.device, formats, 2);
        let mut occluders = InstancedMeshPass::boxes(&gpu.device, formats, 4);

        // 1) Single directional shadow caster (45° from +X/+Y): occluder box at (1.5, 1.5, -1.5)
        //    casts a shadow directly onto world (0.0, 0.0, -1.5) while leaving (0.0, 0.0, +1.5) unshadowed!
        let dir_light_vec = Vec3::new(1.0, 1.0, 0.0);
        let dir_vp = directional_shadow_matrix(dir_light_vec, Vec3::ZERO, 5.0);
        shadow_pass.upload_slot(&gpu.queue, 0, dir_vp);

        let mut shadows = [GpuShadowSlot::zeroed(); MAX_SHADOW_MAPS];
        shadows[0] = atlas.slot_descriptor(0, 1, dir_vp, DEFAULT_SHADOW_BIAS);

        let lighting = SceneLighting {
            ambient_intensity: 0.08,
            environment_intensity: 0.0,
            rim_intensity: 0.0,
            lights: vec![
                GpuLight::directional(dir_light_vec, [1.0, 1.0, 1.0], 1.5).with_shadow_slot(0),
            ],
            shadows,
            shadow_count: 1,
            shadow_atlas_size: atlas.size() as f32,
            ..SceneLighting::default()
        };

        let ground_inst = [InstanceData::new(
            Vec3::ZERO,
            Vec3::new(10.0, 1.0, 10.0),
            Quat::IDENTITY,
            [0.9, 0.9, 0.9],
        )
        .with_metallic(0.0)
        .with_roughness(0.6)
        .unfogged()];
        let occluder_inst = [InstanceData::box_at(
            Vec3::new(1.5, 1.5, -1.5),
            Vec3::splat(1.2),
            Quat::IDENTITY,
            [0.4, 0.4, 0.4],
        )
        .unfogged()];

        ground.upload_lit(
            &gpu.device,
            &gpu.queue,
            &cam,
            &lighting,
            atlas.view(),
            atlas.sampler(),
            &ground_inst,
        );
        occluders.upload_lit(
            &gpu.device,
            &gpu.queue,
            &cam,
            &lighting,
            atlas.view(),
            atlas.sampler(),
            &occluder_inst,
        );

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut spass = atlas.begin_pass(&mut enc);
            shadow_pass.bind_pipeline(&mut spass);
            atlas.set_tile_viewport(&mut spass, 0, 1);
            ground.draw_shadow(&mut spass, shadow_pass.slot_bind_group(0), 0..1);
            occluders.draw_shadow(&mut spass, shadow_pass.slot_bind_group(0), 0..1);
        }
        {
            let mut cpass = target.begin(&mut enc, wgpu::Color::BLACK);
            ground.draw(&mut cpass);
            occluders.draw(&mut cpass);
        }
        gpu.queue.submit([enc.finish()]);
        let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");

        let px = |buf: &[u8], x: u32, y: u32| -> u8 { buf[((y * w + x) * 4) as usize] };
        let shadowed_dir = px(&rgba, 48, 24);
        let unshadowed_dir = px(&rgba, 48, 72);
        assert!(
            unshadowed_dir > shadowed_dir + 80,
            "directional PCF shadow must darken occluded ground (shadowed={shadowed_dir}, lit={unshadowed_dir})"
        );

        // 2) Two-caster 2×2 tiled atlas with a shadow-casting SpotLight in slot 1!
        let spot_pos = Vec3::new(1.5, 3.0, 1.5);
        let spot_target = Vec3::new(0.0, 0.0, 1.5);
        let spot_shine = spot_target - spot_pos;
        let spot_vp = spot_shadow_matrix(spot_pos, spot_shine, 0.55, 0.5, 15.0);
        shadow_pass.upload_slot(&gpu.queue, 0, dir_vp);
        shadow_pass.upload_slot(&gpu.queue, 1, spot_vp);

        let mut two_shadows = [GpuShadowSlot::zeroed(); MAX_SHADOW_MAPS];
        two_shadows[0] = atlas.slot_descriptor(0, 2, dir_vp, DEFAULT_SHADOW_BIAS);
        two_shadows[1] = atlas.slot_descriptor(1, 2, spot_vp, DEFAULT_SHADOW_BIAS);

        let spot_only_lighting = SceneLighting {
            ambient_intensity: 0.05,
            environment_intensity: 0.0,
            rim_intensity: 0.0,
            lights: vec![
                GpuLight::directional(dir_light_vec, [1.0, 1.0, 1.0], 0.0).with_shadow_slot(0),
                GpuLight::spot(
                    spot_pos,
                    spot_shine,
                    [1.0, 1.0, 1.0],
                    18.0,
                    20.0,
                    0.35,
                    0.55,
                )
                .with_shadow_slot(1),
            ],
            shadows: two_shadows,
            shadow_count: 2,
            shadow_atlas_size: atlas.size() as f32,
            ..SceneLighting::default()
        };

        // Place occluder directly halfway between spot_pos (1.5, 3.0, 1.5) and spot_target (0, 0, 1.5)
        // at (0.75, 1.5, 1.5) in frame A, vs no occluder in frame B!
        let spot_occluder =
            [InstanceData::sphere(Vec3::new(0.75, 1.5, 1.5), 0.45, [0.3, 0.3, 0.3]).unfogged()];
        let mut sphere_occluder = InstancedMeshPass::spheres(&gpu.device, formats, 16, 24, 2);

        let render_spot = |with_blocker: bool,
                           ground_pass: &mut InstancedMeshPass,
                           blocker_pass: &mut InstancedMeshPass|
         -> u8 {
            ground_pass.upload_lit(
                &gpu.device,
                &gpu.queue,
                &cam,
                &spot_only_lighting,
                atlas.view(),
                atlas.sampler(),
                &ground_inst,
            );
            let slice: &[InstanceData] = if with_blocker { &spot_occluder } else { &[] };
            blocker_pass.upload_lit(
                &gpu.device,
                &gpu.queue,
                &cam,
                &spot_only_lighting,
                atlas.view(),
                atlas.sampler(),
                slice,
            );
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut spass = atlas.begin_pass(&mut enc);
                shadow_pass.bind_pipeline(&mut spass);
                for slot in 0..2 {
                    atlas.set_tile_viewport(&mut spass, slot, 2);
                    ground_pass.draw_shadow(&mut spass, shadow_pass.slot_bind_group(slot), 0..1);
                    if with_blocker {
                        blocker_pass.draw_shadow(
                            &mut spass,
                            shadow_pass.slot_bind_group(slot),
                            0..1,
                        );
                    }
                }
            }
            {
                let mut cpass = target.begin(&mut enc, wgpu::Color::BLACK);
                ground_pass.draw(&mut cpass);
            }
            gpu.queue.submit([enc.finish()]);
            let out = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
            px(&out, 48, 72)
        };

        let spot_unblocked = render_spot(false, &mut ground, &mut sphere_occluder);
        let spot_blocked = render_spot(true, &mut ground, &mut sphere_occluder);
        assert!(
            spot_unblocked > spot_blocked + 70,
            "2x2 tiled spot shadow must darken occluded ground (blocked={spot_blocked}, unblocked={spot_unblocked})"
        );
    }

    #[test]
    fn alpha_and_additive_blending_and_double_sided_culling_work() {
        use std::f32::consts::FRAC_PI_2;

        use relic_core::OrthographicCamera;

        use crate::{GpuContext, OffscreenTarget};

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let (w, h) = (48_u32, 48_u32);
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let cam = OrthographicCamera::new(1.0, 1.0, 0.1, 20.0)
            .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);

        // Unit plane lies on XZ with +Y normal; rotating +90° around X makes normal +Z (facing camera at +Z).
        let face_cam = Quat::from_rotation_x(FRAC_PI_2);
        let face_away = Quat::from_rotation_x(-FRAC_PI_2);

        let mut planes = InstancedMeshPass::planes(&gpu.device, formats, 4);
        let lighting = Lighting::default();

        let bg_red = InstanceData::new(
            Vec3::new(0.0, 0.0, -1.0),
            Vec3::splat(3.0),
            face_cam,
            [0.6, 0.0, 0.0],
        )
        .emissive()
        .unfogged();
        let fg_green = InstanceData::new(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::splat(3.0),
            face_cam,
            [0.0, 0.8, 0.0],
        )
        .emissive()
        .with_opacity(0.5)
        .unfogged();
        let back_blue = InstanceData::new(
            Vec3::new(0.0, 0.0, 0.5),
            Vec3::splat(3.0),
            face_away,
            [0.0, 0.0, 1.0],
        )
        .emissive()
        .unfogged();

        planes.upload(&gpu.queue, &cam, &lighting, &[bg_red, fg_green, back_blue]);

        let center_px = |rgba: &[u8]| -> [u8; 4] {
            let idx = (((h / 2) * w + (w / 2)) * 4) as usize;
            [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
        };

        // 1) Opaque red background alone.
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc, wgpu::Color::BLACK);
            planes.draw_styled(&mut pass, MeshPipelineKey::OPAQUE, None, 0..1);
        }
        gpu.queue.submit([enc.finish()]);
        let red_only = center_px(&target.read_rgba(&gpu.device, &gpu.queue).expect("readback"));
        assert!(red_only[0] > 180 && red_only[1] < 10);

        // 2) Alpha-blended 50% green over opaque red attenuates red and adds green.
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc, wgpu::Color::BLACK);
            planes.draw_styled(&mut pass, MeshPipelineKey::OPAQUE, None, 0..1);
            planes.draw_styled(&mut pass, MeshPipelineKey::ALPHA, None, 1..2);
        }
        gpu.queue.submit([enc.finish()]);
        let alpha_mix = center_px(&target.read_rgba(&gpu.device, &gpu.queue).expect("readback"));
        assert!(
            alpha_mix[0] < red_only[0] - 25 && alpha_mix[0] > 100 && alpha_mix[1] > 140,
            "alpha blend must attenuate background red while mixing green (red_only={red_only:?}, alpha_mix={alpha_mix:?})"
        );

        // 3) Additive 50% green over opaque red preserves full red while adding green.
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc, wgpu::Color::BLACK);
            planes.draw_styled(&mut pass, MeshPipelineKey::OPAQUE, None, 0..1);
            planes.draw_styled(&mut pass, MeshPipelineKey::ADDITIVE, None, 1..2);
        }
        gpu.queue.submit([enc.finish()]);
        let additive_mix = center_px(&target.read_rgba(&gpu.device, &gpu.queue).expect("readback"));
        assert!(
            additive_mix[0] >= red_only[0].saturating_sub(2) && additive_mix[1] > 140,
            "additive blend must preserve red while adding green (red_only={red_only:?}, additive={additive_mix:?})"
        );

        // 4) Back-facing plane is culled when double_sided=false and rendered when double_sided=true.
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc, wgpu::Color::BLACK);
            planes.draw_styled(&mut pass, MeshPipelineKey::OPAQUE, None, 2..3);
        }
        gpu.queue.submit([enc.finish()]);
        let culled = center_px(&target.read_rgba(&gpu.device, &gpu.queue).expect("readback"));
        assert_eq!(culled[2], 0, "backface must be culled by default");

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc, wgpu::Color::BLACK);
            planes.draw_styled(
                &mut pass,
                MeshPipelineKey::new(GpuBlendMode::Opaque, true, true),
                None,
                2..3,
            );
        }
        gpu.queue.submit([enc.finish()]);
        let two_sided = center_px(&target.read_rgba(&gpu.device, &gpu.queue).expect("readback"));
        assert!(
            two_sided[2] > 220,
            "double_sided=true must render back-facing geometry, got {two_sided:?}"
        );
    }

    #[test]
    fn point_and_hemisphere_lights_and_uv_transform_and_receive_shadow_toggle_work() {
        use relic_core::OrthographicCamera;

        use crate::{
            DEFAULT_SHADOW_BIAS, GpuContext, GpuFilterMode, GpuTexture2D, GpuTextureDesc,
            GpuWrapMode, MaterialBindGroup, OffscreenTarget, ShadowAtlas, ShadowPass,
            directional_shadow_matrix,
        };

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let (w, h) = (64_u32, 64_u32);
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let atlas = ShadowAtlas::with_size(&gpu.device, 512);
        let shadow_pass = ShadowPass::new(&gpu.device);
        let cam = OrthographicCamera::new(3.0, 1.0, 0.1, 25.0).look_at_with_up(
            Vec3::new(0.0, 8.0, 0.0),
            Vec3::ZERO,
            Vec3::NEG_Z,
        );

        // 1) Point light with finite range = 1.6 at (-1.5, 0.9, 0.0) illuminates left side of ground
        //    while right side (+1.8, 0.0, 0.0, dist > 3.3 > range) receives only hemisphere sky fill.
        let lighting = SceneLighting {
            ambient_intensity: 0.0,
            environment_intensity: 0.0,
            rim_intensity: 0.0,
            lights: vec![
                GpuLight::point(Vec3::new(-1.5, 0.9, 0.0), [1.0, 0.15, 0.05], 3.5, 1.8),
                GpuLight::hemisphere(Vec3::Y, [0.05, 0.25, 0.9], [0.4, 0.1, 0.0], 0.35),
            ],
            ..SceneLighting::default()
        };
        let mut planes = InstancedMeshPass::planes(&gpu.device, formats, 2);
        let floor = [InstanceData::new(
            Vec3::ZERO,
            Vec3::new(8.0, 1.0, 8.0),
            Quat::IDENTITY,
            [0.9, 0.9, 0.9],
        )
        .with_metallic(0.0)
        .with_roughness(0.7)
        .unfogged()];
        planes.upload_lit(
            &gpu.device,
            &gpu.queue,
            &cam,
            &lighting,
            atlas.dummy_view(),
            atlas.sampler(),
            &floor,
        );
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc, wgpu::Color::BLACK);
            planes.draw(&mut pass);
        }
        gpu.queue.submit([enc.finish()]);
        let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        let px = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
            let idx = ((y * w + x) * 4) as usize;
            [buf[idx], buf[idx + 1], buf[idx + 2], buf[idx + 3]]
        };
        let under_point = px(&rgba, 16, 32);
        let outside_range = px(&rgba, 56, 32);
        assert!(
            under_point[0] > outside_range[0] + 100,
            "point light must illuminate inside range and cut off outside ({under_point:?} vs {outside_range:?})"
        );
        assert!(
            outside_range[2] > outside_range[0] + 50,
            "hemisphere sky (+Y) must tint upward-facing floor blue outside point range, got {outside_range:?}"
        );

        // 2) `with_receive_shadow(false)` ignores cast shadow while `with_uv_transform` shifts UVs.
        let dir_vp = directional_shadow_matrix(Vec3::Y, Vec3::ZERO, 4.0);
        shadow_pass.upload_slot(&gpu.queue, 0, dir_vp);
        let mut shadows = [GpuShadowSlot::zeroed(); MAX_SHADOW_MAPS];
        shadows[0] = atlas.slot_descriptor(0, 1, dir_vp, DEFAULT_SHADOW_BIAS);
        let shadow_lighting = SceneLighting {
            ambient_intensity: 0.05,
            environment_intensity: 0.0,
            rim_intensity: 0.0,
            lights: vec![GpuLight::directional(Vec3::Y, [1.0, 1.0, 1.0], 1.5).with_shadow_slot(0)],
            shadows,
            shadow_count: 1,
            shadow_atlas_size: atlas.size() as f32,
            ..SceneLighting::default()
        };
        // Occluder directly above origin (0, 2, 0), outside camera view? Wait: top-down camera sees (0,2,0),
        // so use angled light (1, 1, 0) with occluder at (2, 2, 0) casting onto (0, 0, 0)!
        let angled = Vec3::new(1.0, 1.0, 0.0);
        let angled_vp = directional_shadow_matrix(angled, Vec3::ZERO, 5.0);
        shadow_pass.upload_slot(&gpu.queue, 0, angled_vp);
        let mut angled_shadows = [GpuShadowSlot::zeroed(); MAX_SHADOW_MAPS];
        angled_shadows[0] = atlas.slot_descriptor(0, 1, angled_vp, DEFAULT_SHADOW_BIAS);
        let angled_lighting = SceneLighting {
            lights: vec![GpuLight::directional(angled, [1.0, 1.0, 1.0], 1.5).with_shadow_slot(0)],
            shadows: angled_shadows,
            ..shadow_lighting
        };
        let mut boxes = InstancedMeshPass::boxes(&gpu.device, formats, 2);
        let blocker = [InstanceData::box_at(
            Vec3::new(2.0, 2.0, 0.0),
            Vec3::splat(1.4),
            Quat::IDENTITY,
            [0.5, 0.5, 0.5],
        )
        .unfogged()];

        // 2×1 red/green texture shifted by uv_offset = [0.5, 0.0] with uv_scale = [0.0, 0.0] samples u=0.75 (green)!
        let checker = GpuTexture2D::new(
            &gpu.device,
            &gpu.queue,
            GpuTextureDesc::srgb(2, 1)
                .with_filter(GpuFilterMode::Nearest)
                .with_wrap(GpuWrapMode::Repeat),
            &[255, 0, 0, 255, 0, 255, 0, 255],
        );
        let mat_bg = MaterialBindGroup::from_textures(
            planes.default_textures(),
            &gpu.device,
            Some(&checker),
            None,
            None,
            None,
        );

        let render_center = |recv_shadow: bool,
                             planes_pass: &mut InstancedMeshPass,
                             boxes_pass: &mut InstancedMeshPass|
         -> [u8; 4] {
            let inst = [floor[0]
                .with_receive_shadow(recv_shadow)
                .with_uv_transform([0.0, 0.0], [0.75, 0.5])];
            planes_pass.upload_lit(
                &gpu.device,
                &gpu.queue,
                &cam,
                &angled_lighting,
                atlas.view(),
                atlas.sampler(),
                &inst,
            );
            boxes_pass.upload_lit(
                &gpu.device,
                &gpu.queue,
                &cam,
                &angled_lighting,
                atlas.view(),
                atlas.sampler(),
                &blocker,
            );
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut spass = atlas.begin_pass(&mut enc);
                shadow_pass.bind_pipeline(&mut spass);
                atlas.set_tile_viewport(&mut spass, 0, 1);
                planes_pass.draw_shadow(&mut spass, shadow_pass.slot_bind_group(0), 0..1);
                boxes_pass.draw_shadow(&mut spass, shadow_pass.slot_bind_group(0), 0..1);
            }
            {
                let mut cpass = target.begin(&mut enc, wgpu::Color::BLACK);
                planes_pass.draw_styled(&mut cpass, MeshPipelineKey::OPAQUE, Some(&mat_bg), 0..1);
            }
            gpu.queue.submit([enc.finish()]);
            let out = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
            px(&out, 32, 32)
        };

        let shadowed_center = render_center(true, &mut planes, &mut boxes);
        let unshadowed_center = render_center(false, &mut planes, &mut boxes);
        assert!(
            unshadowed_center[1] > 180
                && unshadowed_center[1] > unshadowed_center[0].saturating_mul(3)
                && unshadowed_center[1] > shadowed_center[1] + 80,
            "receive_shadow(false) + uv_transform must stay brightly lit in green texel ({unshadowed_center:?} vs shadowed {shadowed_center:?})"
        );
    }

    #[test]
    fn many_simultaneous_point_lights_exceeding_32_illuminate_grid_and_hdr_output_preserves_radiance()
     {
        use relic_core::OrthographicCamera;

        use crate::{GpuContext, OffscreenTarget, ShadowAtlas};

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let (w, h) = (96_u32, 96_u32);
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let mut atlas = ShadowAtlas::with_size(&gpu.device, 64);
        atlas.ensure_initialized(&gpu.queue);

        let cam = OrthographicCamera::new(4.0, 1.0, 0.1, 25.0).look_at_with_up(
            Vec3::new(0.0, 8.0, 0.0),
            Vec3::ZERO,
            Vec3::NEG_Z,
        );

        // Place 64 distinct short-range point lights across an 8×8 grid (`[-3.5..=3.5]^2`).
        // The last lights (indices 32..64, bottom half of the grid `z > 0`) MUST execute in the
        // 128-light uniform array — if truncated at 16 or 32, the bottom half would stay black!
        let mut lights = Vec::with_capacity(64);
        for row in 0..8 {
            for col in 0..8 {
                let x = -3.5 + col as f32;
                let z = -3.5 + row as f32;
                let color = if row >= 4 {
                    [0.1, 0.85, 1.0]
                } else {
                    [1.0, 0.45, 0.1]
                };
                lights.push(GpuLight::point(Vec3::new(x, 0.55, z), color, 1.4, 1.25));
            }
        }
        assert_eq!(lights.len(), 64);

        let lighting = SceneLighting {
            ambient_intensity: 0.0,
            environment_intensity: 0.0,
            rim_intensity: 0.0,
            lights,
            ..SceneLighting::default()
        };

        let mut planes = InstancedMeshPass::planes(&gpu.device, formats, 2);
        let floor = [InstanceData::new(
            Vec3::ZERO,
            Vec3::new(8.0, 1.0, 8.0),
            Quat::IDENTITY,
            [0.9, 0.9, 0.9],
        )
        .with_metallic(0.0)
        .with_roughness(0.75)
        .unfogged()];

        planes.upload_lit(
            &gpu.device,
            &gpu.queue,
            &cam,
            &lighting,
            atlas.dummy_view(),
            atlas.sampler(),
            &floor,
        );

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc, wgpu::Color::BLACK);
            planes.draw(&mut pass);
        }
        gpu.queue.submit([enc.finish()]);
        let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        let px = |x: u32, y: u32| -> [u8; 4] {
            let i = ((y * w + x) * 4) as usize;
            [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
        };

        // Light #0 at (-3.5, -3.5) -> warm orange in top-left quadrant;
        // Light #63 at (+3.5, +3.5) -> cool cyan in bottom-right quadrant (requires index 63 > 32!).
        let top_left = px(6, 6);
        let bottom_right = px(90, 90);
        assert!(
            top_left[0] > 120 && top_left[0] > top_left[2] + 60,
            "light #0 must illuminate top-left warm orange, got {top_left:?}"
        );
        assert!(
            bottom_right[2] > 120 && bottom_right[2] > bottom_right[0] + 60,
            "light #63 (> 32 lights) must illuminate bottom-right cyan, got {bottom_right:?}"
        );
    }
}
