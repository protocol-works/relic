//! GPU instance, uniform, and draw-parameter structs for [`super::ImpostorPass`].

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3};
use relic_core::{
    Camera, Fog, HemisphereLight, ImpostorAtlas, ImpostorInstance, OctahedralMode, Projection,
};

use super::GpuImpostorAtlas;
use crate::shadow::GpuShadowSlot;

/// GPU instance record for [`super::ImpostorPass`] (`48` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuImpostorInstance {
    /// `xyz` = world-space bounding-sphere center, `w` = world-space bounding-sphere radius (`> 0`).
    pub pos_radius: [f32; 4],
    /// Unit quaternion `[x, y, z, w]` rotating local impostor space into world space.
    pub rotation: [f32; 4],
    /// `rgb` = **linear** RGB albedo tint, `w` = `1.0` when receiving shadows else `0.0`.
    pub tint_shadow: [f32; 4],
}

impl GpuImpostorInstance {
    /// Builds a GPU instance record from an [`ImpostorAtlas`], owning node `world` matrix, CPU
    /// [`ImpostorInstance`], and `receive_shadow` flag.
    #[inline]
    #[must_use]
    pub fn from_instance(
        atlas: &ImpostorAtlas,
        world: Mat4,
        inst: &ImpostorInstance,
        receive_shadow: bool,
    ) -> Self {
        let (node_scale, node_rot, _) = world.to_scale_rotation_translation();
        let inst_scale = if inst.scale.is_finite() && inst.scale > 1e-4 {
            inst.scale
        } else {
            1.0
        };
        let inst_rot = if inst.rotation.is_finite() && inst.rotation.length_squared() > 1e-8 {
            inst.rotation.normalize()
        } else {
            Quat::IDENTITY
        };
        let local_center = inst.position + inst_rot * (atlas.center * inst_scale);
        let world_center = world.transform_point3(local_center);
        let world_rot = (node_rot * inst_rot).normalize();
        let max_node_scale = node_scale.abs().max_element().max(1e-4);
        let world_radius = (atlas.radius * inst_scale * max_node_scale).max(1e-3);
        let tint = [
            if inst.tint[0].is_finite() {
                inst.tint[0].max(0.0)
            } else {
                1.0
            },
            if inst.tint[1].is_finite() {
                inst.tint[1].max(0.0)
            } else {
                1.0
            },
            if inst.tint[2].is_finite() {
                inst.tint[2].max(0.0)
            } else {
                1.0
            },
        ];
        Self {
            pos_radius: [world_center.x, world_center.y, world_center.z, world_radius],
            rotation: world_rot.to_array(),
            tint_shadow: [
                tint[0],
                tint[1],
                tint[2],
                if receive_shadow { 1.0 } else { 0.0 },
            ],
        }
    }
}

/// GPU uniform block for [`super::ImpostorPass`] (`576` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ImpostorUniforms {
    /// World → clip matrix.
    pub view_proj: [[f32; 4]; 4],
    /// `xyz` = camera eye in world space, `w` = `1.0` when orthographic else `0.0`.
    pub camera_pos: [f32; 4],
    /// `xyz` = normalized camera forward vector, `w` = direct exposure multiplier.
    pub camera_forward: [f32; 4],
    /// `[grid_size, tile_size, is_full_octahedral, alpha_cutoff]`.
    pub atlas_params: [f32; 4],
    /// `[parallax_strength, depth_scale, roughness, translucency]`.
    pub shading_params: [f32; 4],
    /// `xyz` = normalized sun direction, `w` = sun intensity.
    pub sun_dir_intensity: [f32; 4],
    /// `rgb` = **linear** sun color, `w` = `1.0` for HDR output else `0.0`.
    pub sun_color_hdr: [f32; 4],
    /// `rgb` = **linear** ambient color, `w` = ambient intensity.
    pub ambient_color_int: [f32; 4],
    /// `rgb` = **linear** hemisphere sky color, `w` = hemisphere intensity.
    pub hemi_sky_int: [f32; 4],
    /// `rgb` = **linear** hemisphere ground color, `w` = environment intensity.
    pub hemi_ground_env: [f32; 4],
    /// `rgb` = **linear** fog color, `w` = fog near distance.
    pub fog_color_near: [f32; 4],
    /// `[fog_range, csm_slot_count, shadow_atlas_size, nearest_cell_flag]`.
    pub fog_range_shadow: [f32; 4],
    /// Cascaded shadow-map view-space split distances.
    pub csm_splits: [f32; 4],
    /// Up to 4 directional CSM shadow-atlas slots.
    pub shadow_slots: [GpuShadowSlot; 4],
}

/// Lighting and material configuration passed to [`super::ImpostorPass::upload`].
#[derive(Clone, Copy, Debug)]
pub struct ImpostorDrawParams {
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
    /// Normalized direction toward the primary directional light.
    pub sun_direction: Vec3,
    /// **Linear** RGB directional light color.
    pub sun_color: [f32; 3],
    /// Directional light intensity.
    pub sun_intensity: f32,
    /// **Linear** RGB ambient color and intensity `(rgb, intensity)`.
    pub ambient: ([f32; 3], f32),
    /// Optional sky/ground hemisphere fill light.
    pub hemisphere: Option<HemisphereLight>,
    /// Optional linear distance fog.
    pub fog: Option<Fog>,
    /// Whether fragment output is raw linear HDR (`true`) or built-in AgX tone-mapped (`false`).
    pub hdr_output: bool,
    /// Direct-mode linear exposure multiplier (default `1.0`).
    pub direct_exposure: f32,
    /// Whether 3-cell simplex barycentric view blending is active (`true`, default) rather than
    /// nearest single-cell view selection (`false`).
    pub blend_views: bool,
}

impl Default for ImpostorDrawParams {
    fn default() -> Self {
        Self {
            alpha_cutoff: 0.38,
            parallax_strength: 0.55,
            depth_scale: 1.0,
            roughness: 0.78,
            translucency: 0.28,
            sun_direction: Vec3::new(-0.45, 0.82, 0.35).normalize(),
            sun_color: [1.0, 1.0, 1.0],
            sun_intensity: 1.25,
            ambient: ([1.0, 1.0, 1.0], 0.22),
            hemisphere: None,
            fog: None,
            hdr_output: false,
            direct_exposure: 1.0,
            blend_views: true,
        }
    }
}

pub(crate) fn build_uniforms(
    camera: &Camera,
    atlas: &GpuImpostorAtlas,
    params: &ImpostorDrawParams,
    shadow_slots: [GpuShadowSlot; 4],
    shadow_slot_count: u32,
    csm_splits: [f32; 4],
    shadow_atlas_size: f32,
) -> ImpostorUniforms {
    let is_ortho = matches!(camera.projection, Projection::Orthographic { .. });
    let fwd = camera.forward();
    let sun_dir = params.sun_direction.try_normalize().unwrap_or(Vec3::Y);
    let (hemi_sky, hemi_ground, hemi_int) = match params.hemisphere {
        Some(h) => (h.sky_color, h.ground_color, h.intensity),
        None => ([0.0; 3], [0.0; 3], 0.0),
    };
    let (fog_rgb, fog_near, fog_range) = match params.fog {
        Some(f) => (f.color, f.near, (f.far - f.near).max(0.0)),
        None => ([0.0; 3], 0.0, 0.0),
    };
    let is_full_oct = matches!(atlas.mode, OctahedralMode::FullOctahedral);
    ImpostorUniforms {
        view_proj: camera.view_proj().to_cols_array_2d(),
        camera_pos: [
            camera.eye.x,
            camera.eye.y,
            camera.eye.z,
            if is_ortho { 1.0 } else { 0.0 },
        ],
        camera_forward: [fwd.x, fwd.y, fwd.z, params.direct_exposure.max(1e-4)],
        atlas_params: [
            atlas.grid_size as f32,
            atlas.tile_size as f32,
            if is_full_oct { 1.0 } else { 0.0 },
            params.alpha_cutoff.clamp(0.01, 0.99),
        ],
        shading_params: [
            params.parallax_strength.clamp(0.0, 1.5),
            params.depth_scale.clamp(0.0, 2.0),
            params.roughness.clamp(0.04, 1.0),
            params.translucency.clamp(0.0, 1.0),
        ],
        sun_dir_intensity: [
            sun_dir.x,
            sun_dir.y,
            sun_dir.z,
            params.sun_intensity.max(0.0),
        ],
        sun_color_hdr: [
            params.sun_color[0],
            params.sun_color[1],
            params.sun_color[2],
            if params.hdr_output { 1.0 } else { 0.0 },
        ],
        ambient_color_int: [
            params.ambient.0[0],
            params.ambient.0[1],
            params.ambient.0[2],
            params.ambient.1.max(0.0),
        ],
        hemi_sky_int: [hemi_sky[0], hemi_sky[1], hemi_sky[2], hemi_int.max(0.0)],
        hemi_ground_env: [hemi_ground[0], hemi_ground[1], hemi_ground[2], 1.0],
        fog_color_near: [fog_rgb[0], fog_rgb[1], fog_rgb[2], fog_near],
        fog_range_shadow: [
            fog_range,
            shadow_slot_count as f32,
            shadow_atlas_size.max(1.0),
            if params.blend_views { 0.0 } else { 1.0 },
        ],
        csm_splits,
        shadow_slots,
    }
}
