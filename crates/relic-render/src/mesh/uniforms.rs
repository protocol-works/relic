//! GPU per-frame scene lighting uniform block ([`MeshUniforms`]) shared by
//! [`super::InstancedMeshPass`], [`crate::SkinnedMeshPass`], and [`crate::VatMeshPass`].

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use relic_core::Camera;

use crate::film::FilmUniforms;
use crate::irradiance_volume::LitFrameBindings;
use crate::shadow::{GpuShadowSlot, MAX_SHADOW_MAPS};

use super::light;
use super::{GpuLight, GpuSpotGobo, MAX_LIGHTS, MAX_SPOT_GOBOS, SceneLighting};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct MeshUniforms {
    view_proj: [[f32; 4]; 4],
    /// `xyz` camera eye position, `w` start index of trailing unshadowed point lights.
    camera_pos: [f32; 4],
    /// `xyz` linear fog RGB, `w` `hdr_output` (`1.0` = raw linear HDR, `0.0` = LDR rolloff).
    fog_color: [f32; 4],
    /// `x` environment_intensity, `y` rim_intensity, `z` bevel, `w` fog_near.
    env_params: [f32; 4],
    /// `xyz` linear ambient RGB tint, `w` ambient_intensity.
    ambient: [f32; 4],
    /// `x` light_count, `y` shadow_count, `z` shadow_atlas_size, `w` fog_range.
    counts: [f32; 4],
    /// `x` active IBL intensity (`0.0` = analytic `studio_env`), `y` `cos(yaw)`, `z` `sin(yaw)`,
    /// `w` transmission grab max mip (`4.0` when grab bound, `0.0` otherwise).
    ibl_params: [f32; 4],
    /// `[split_0, split_1, split_2, split_3]` CSM split distances.
    csm_splits: [f32; 4],
    /// `xyz` camera forward unit vector, `w` `1.0` when a transmission grab texture is bound.
    camera_forward: [f32; 4],
    /// [`crate::light_clusters::LightClusterBinding::grid`], or zero when the pass is not culled.
    light_grid: [f32; 4],
    /// [`crate::light_clusters::LightClusterBinding::slices`]; `z == 0.0` makes the shader visit every light.
    light_slices: [f32; 4],
    /// [`crate::irradiance_volume::IrradianceVolumeBinding::origin`]; `w == 0.0` adds no light.
    irr_origin: [f32; 4],
    /// [`crate::irradiance_volume::IrradianceVolumeBinding::inv_size`].
    irr_inv_size: [f32; 4],
    /// [`crate::irradiance_volume::IrradianceVolumeBinding::counts`].
    irr_counts: [f32; 4],
    /// `x` is `1.0` when the fog colour is multiplied by the probe light, `y` the mip bias of
    /// material textures ([`LitFrameBindings::texture_lod_bias`]), `z` `studio_fill_intensity`,
    /// `w` `1.0` when multi-scattering GGX energy compensation is enabled.
    irr_fog: [f32; 4],
    /// Per-light index into `gobos` (`-1` when the light has no projected gobo), packed 4 per
    /// `vec4<i32>`.
    light_gobo_slots: [[i32; 4]; MAX_LIGHTS / 4],
    lights: [GpuLight; MAX_LIGHTS],
    shadows: [GpuShadowSlot; MAX_SHADOW_MAPS],
    gobos: [GpuSpotGobo; MAX_SPOT_GOBOS],
    /// Secondary (right-eye) view-projection matrix for single-pass stereoscopic (`VK_KHR_multiview`).
    view_proj_right: [[f32; 4]; 4],
    /// Secondary (right-eye) camera eye position for single-pass stereoscopic (`VK_KHR_multiview`).
    camera_pos_right: [f32; 4],
    /// The scene's monochrome film ([`LitFrameBindings::film`]), zeroed without one.
    film: FilmUniforms,
    /// Per-slot PCSS UV radius (`0.0` = disabled), packed 4 per `vec4<f32>`.
    shadow_pcss_radii: [[f32; 4]; MAX_SHADOW_MAPS / 4],
    /// `xyz` normalized wind direction, `w` wind strength (`0.0` = calm).
    #[cfg(feature = "foliage-wind")]
    wind_dir_strength: [f32; 4],
    /// `x` animation time (wrapped), `y` gust_speed, `z` gust_frequency, `w` turbulence.
    #[cfg(feature = "foliage-wind")]
    wind_params: [f32; 4],
}

impl MeshUniforms {
    pub(crate) fn from_scene_lighting(camera: &Camera, scene: &SceneLighting) -> Self {
        Self::from_scene_lighting_with_ibl(camera, scene, false, false)
    }

    pub(crate) fn from_scene_lighting_with_ibl(
        camera: &Camera,
        scene: &SceneLighting,
        has_ibl: bool,
        has_grab: bool,
    ) -> Self {
        let fog_range = (scene.fog_far - scene.fog_near).max(0.0);
        let light_count = scene.lights.len().min(MAX_LIGHTS);
        let mut lights = [GpuLight::zeroed(); MAX_LIGHTS];
        lights[..light_count].copy_from_slice(&scene.lights[..light_count]);
        for l in &mut lights[..light_count] {
            let kind = l.pos_kind[3];
            let intensity = l.color_intensity[3];
            if (kind - 1.0).abs() < 0.25 {
                let r = l.dir_range[3];
                if !intensity.is_finite() || intensity <= 0.0 {
                    l.dir_range[0] = 0.0;
                    l.dir_range[1] = 0.0;
                    l.dir_range[2] = 0.0;
                } else if r.is_finite() && r > 0.0 {
                    let r2 = r * r;
                    l.dir_range[0] = r2;
                    l.dir_range[1] = 1.0 / r2;
                    l.dir_range[2] = intensity * 2.35;
                } else {
                    l.dir_range[0] = 1.0e30;
                    l.dir_range[1] = 0.0;
                    l.dir_range[2] = intensity * 2.35;
                }
            } else if kind < 0.5 || (1.5..3.5).contains(&kind) {
                let d = glam::Vec3::new(l.dir_range[0], l.dir_range[1], l.dir_range[2])
                    .normalize_or(glam::Vec3::Y);
                l.dir_range[0] = d.x;
                l.dir_range[1] = d.y;
                l.dir_range[2] = d.z;
            }
        }
        let mut unshadowed_point_start = light_count;
        while unshadowed_point_start > 0 {
            let l = &lights[unshadowed_point_start - 1];
            if (l.pos_kind[3] - 1.0).abs() < 0.25 && l.spot_shadow[2] < -0.25 {
                unshadowed_point_start -= 1;
            } else {
                break;
            }
        }
        let shadow_count = scene.shadow_count.min(MAX_SHADOW_MAPS as u32);
        let hdr_flag = if scene.hdr_output {
            1.0
        } else if scene.direct_exposure.is_finite() && scene.direct_exposure > 0.0 {
            -scene.direct_exposure
        } else {
            -1.0
        };
        let active_ibl = if has_ibl {
            if scene.ibl_intensity > 0.0 {
                scene.ibl_intensity
            } else {
                scene.environment_intensity.max(0.0)
            }
        } else {
            0.0
        };
        let mut light_gobo_slots = [[-1_i32; 4]; MAX_LIGHTS / 4];
        for (idx, &slot) in scene.light_gobo_slots.iter().enumerate() {
            light_gobo_slots[idx / 4][idx % 4] = slot;
        }
        let shadow_pcss_radii = light::pack_shadow_pcss_radii(&scene.shadow_light_radii);
        let studio_fill = if scene.studio_fill_intensity.is_finite() {
            scene.studio_fill_intensity.max(0.0)
        } else {
            1.0
        };
        let fwd = camera.forward();
        let vp = camera.view_proj().to_cols_array_2d();
        let cam_pos = [
            camera.eye.x,
            camera.eye.y,
            camera.eye.z,
            unshadowed_point_start as f32,
        ];
        Self {
            view_proj: vp,
            camera_pos: cam_pos,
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
            ibl_params: [
                active_ibl,
                scene.ibl_rotation_yaw.cos(),
                scene.ibl_rotation_yaw.sin(),
                if has_grab { 4.0 } else { 0.0 },
            ],
            csm_splits: scene.csm_splits,
            camera_forward: [fwd.x, fwd.y, fwd.z, if has_grab { 1.0 } else { 0.0 }],
            light_grid: [0.0; 4],
            light_slices: [0.0; 4],
            irr_origin: [0.0; 4],
            irr_inv_size: [0.0; 4],
            irr_counts: [0.0; 4],
            irr_fog: [
                0.0,
                0.0,
                studio_fill,
                if scene.multi_scattering_ggx { 1.0 } else { 0.0 },
            ],
            light_gobo_slots,
            lights,
            shadows: scene.shadows,
            gobos: scene.gobos,
            view_proj_right: vp,
            camera_pos_right: cam_pos,
            film: FilmUniforms::default(),
            shadow_pcss_radii,
            #[cfg(feature = "foliage-wind")]
            wind_dir_strength: {
                let d = scene.wind.normalized_direction();
                let s = if scene.wind.strength.is_finite() {
                    scene.wind.strength.max(0.0)
                } else {
                    0.0
                };
                [d.x, d.y, d.z, s]
            },
            #[cfg(feature = "foliage-wind")]
            wind_params: [
                if scene.wind_time.is_finite() {
                    scene.wind_time.rem_euclid(1000.0)
                } else {
                    0.0
                },
                if scene.wind.gust_speed.is_finite() {
                    scene.wind.gust_speed.max(0.0)
                } else {
                    0.0
                },
                if scene.wind.gust_frequency.is_finite() {
                    scene.wind.gust_frequency.max(0.0)
                } else {
                    0.0
                },
                if scene.wind.turbulence.is_finite() {
                    scene.wind.turbulence.clamp(0.0, 2.0)
                } else {
                    0.0
                },
            ],
        }
    }

    /// Copies the cluster grid, probe volume addressing and film of `frame` into the uniforms.
    pub(crate) fn with_frame_bindings(mut self, frame: &LitFrameBindings) -> Self {
        if let Some(clusters) = &frame.clusters {
            self.light_grid = clusters.grid;
            self.light_slices = clusters.slices;
        }
        if let Some(volume) = &frame.irradiance {
            self.irr_origin = volume.origin;
            self.irr_inv_size = volume.inv_size;
            self.irr_counts = volume.counts;
            self.irr_fog[0] = f32::from(u8::from(frame.fog_probe_light));
        }
        self.irr_fog[1] = frame.texture_lod_bias;
        let eye = Vec3::from_slice(&self.camera_pos[..3]);
        self.film = FilmUniforms::new(frame.film.as_ref(), eye);
        if self.ibl_params[3] > 0.0
            && let Some(max_mip) = frame.grab_max_mip
        {
            self.ibl_params[3] = max_mip;
        }
        self
    }

    /// Sets the secondary (right-eye) camera matrices for single-pass stereoscopic
    /// (`VK_KHR_multiview`) shading.
    #[cfg(feature = "xr")]
    pub(crate) fn with_right_eye(mut self, right_camera: &Camera) -> Self {
        self.view_proj_right = right_camera.view_proj().to_cols_array_2d();
        self.camera_pos_right = [
            right_camera.eye.x,
            right_camera.eye.y,
            right_camera.eye.z,
            self.camera_pos[3],
        ];
        self
    }
}
