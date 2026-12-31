//! Scene lighting extraction and shadow-atlas slot assignment for [`Renderer`].

use glam::{Mat4, Vec3};
use relic_core::{Camera, DirectionalLight, Frustum, Scene};

use crate::irradiance_volume::{IrradianceVolumeCache, LitFrameBindings, SpotGoboBinding};
use crate::light_clusters::{LightClusters, cullable_count};
use crate::mesh::{GpuLight, MAX_LIGHTS, MAX_SPOT_GOBOS, SceneLighting};
use crate::post::{FroxelFogLights, LightShaftLights};
use crate::shadow::{
    MAX_SHADOW_MAPS, ShadowPass, csm_directional_matrices_on_grid, directional_shadow_matrix,
    octahedral_point_slot_matrix, point_light_shadow_bounds_matrix, spot_shadow_matrix,
};

#[path = "gobo.rs"]
mod gobo;
use gobo::{GoboAtlasCache, PendingSpotGobo};

use super::Renderer;

/// Minimum bounding radius of an auto-fitted directional shadow frustum.
const MIN_SHADOW_RADIUS: f32 = 2.5;
/// Near plane of spot-light shadow frusta.
const SPOT_SHADOW_NEAR: f32 = 0.15;

/// GPU state behind [`LitFrameBindings`], owned by a [`Renderer`] across frames.
#[derive(Debug, Default)]
pub(super) struct LitFrameState {
    pub(super) clusters: LightClusters,
    #[cfg(feature = "compute")]
    pub(super) offscreen_clusters: LightClusters,
    #[cfg(feature = "xr")]
    stereo_right_clusters: LightClusters,
    irradiance: IrradianceVolumeCache,
    gobo: GoboAtlasCache,
    /// Mip bias of material textures in the main view: negative while TAA upscales a frame
    /// rendered below the output size (`EffectComposer::texture_lod_bias`), `0` otherwise.
    pub(super) texture_lod_bias: f32,
    /// Caller-configured base mip bias (see [`Renderer::set_texture_lod_bias`]), added to
    /// [`Self::texture_lod_bias`] on the main view (default `0.0`).
    pub(super) base_texture_lod_bias: f32,
    /// Size of the output while TAA upscales the main view, which constant-size points measure
    /// their pixels in rather than the smaller target the scene renders into.
    pub(super) upscaled_output: Option<[f32; 2]>,
    /// Scene lights and shadow slots extracted for opt-in froxel volumetric fog.
    pub(super) froxel_lights: FroxelFogLights,
    /// Active projected spotlight gobo texture or multi-gobo atlas for volumetric beams.
    pub(super) gobo_binding: Option<SpotGoboBinding>,
    /// Whether the prepared frame's active `SceneLighting::lights` contains any LTC area light.
    pub(super) has_area_lights: bool,
    /// Optional renderer-managed dynamic 1-bounce VPL point lights (`--features dynamic-bounce`).
    #[cfg(feature = "dynamic-bounce")]
    pub(super) dynamic_bounce_lights: Vec<relic_core::PointLight>,
}

impl LitFrameState {
    #[inline]
    pub(super) fn invalidate_gobo_keys(&mut self, changed_keys: &[u64]) {
        self.gobo.invalidate_keys(changed_keys);
    }
}

/// A shadow slot assignment collected while building lights.
#[derive(Clone, Copy, Debug)]
struct ShadowAssignment {
    view_proj: Mat4,
    bias: f32,
    pcss_uv_radius: f32,
    is_directional: bool,
    /// One of several cascades of a sun, whose `bias` is an upper limit.
    is_cascade: bool,
    octa_point: Option<(Vec3, f32)>,
}

impl Renderer {
    /// Enables or disables clustered light culling (default `true`).
    ///
    /// When enabled, [`Self::encode_into`] and everything built on it bin point and spot lights
    /// with a cutoff range into screen tiles and depth slices, so each fragment only shades the
    /// lights that can reach it. Culling never changes the image; [`Self::prepare`] +
    /// [`Self::draw`] into a caller-owned render pass always shade unculled.
    pub fn set_light_culling(&mut self, enabled: bool) {
        self.light_culling = enabled;
    }

    /// Whether clustered light culling is enabled (see [`Self::set_light_culling`]).
    pub fn light_culling(&self) -> bool {
        self.light_culling
    }

    /// Replaces the renderer-managed dynamic 1-bounce virtual point lights from `samples` in
    /// place, reusing internal buffer capacity with zero per-frame allocations once warm.
    #[cfg(feature = "dynamic-bounce")]
    pub fn set_dynamic_bounce_samples(&mut self, samples: &[relic_core::BounceLightSample]) {
        let dst = &mut self.lit_frame.dynamic_bounce_lights;
        if dst.capacity() < samples.len() {
            dst.reserve(
                samples
                    .len()
                    .max(relic_core::MAX_DYNAMIC_BOUNCE_LIGHTS)
                    .saturating_sub(dst.len()),
            );
        }
        dst.clear();
        for sample in samples {
            if sample.intensity > 0.0 {
                dst.push(sample.to_point_light());
            }
        }
    }

    /// Clears all renderer-managed dynamic 1-bounce virtual point lights (preserving capacity).
    #[cfg(feature = "dynamic-bounce")]
    pub fn clear_dynamic_bounce_lights(&mut self) {
        self.lit_frame.dynamic_bounce_lights.clear();
    }

    /// Current renderer-managed dynamic 1-bounce virtual point lights.
    #[cfg(feature = "dynamic-bounce")]
    pub fn dynamic_bounce_lights(&self) -> &[relic_core::PointLight] {
        &self.lit_frame.dynamic_bounce_lights
    }

    /// Steps `solver` against an immutable `scene` by `dt` seconds and updates this renderer's
    /// internal dynamic 1-bounce virtual point light slice with zero per-frame allocations.
    #[cfg(feature = "dynamic-bounce")]
    pub fn step_dynamic_bounce<'a>(
        &mut self,
        solver: &'a mut relic_core::DynamicBounceSolver,
        scene: &Scene,
        dt: f32,
    ) -> &'a [relic_core::BounceLightSample] {
        let samples = solver.step(scene, dt);
        self.set_dynamic_bounce_samples(samples);
        samples
    }

    /// Builds [`SceneLighting`] for `scene`, assigning shadow-atlas slots (and uploading their
    /// light matrices to [`ShadowPass`], [`crate::SkinnedMeshPass`], and [`crate::VatMeshPass`])
    /// for up to [`MAX_SHADOW_MAPS`] shadow-casting directional (single or `1..=4` CSM cascades),
    /// spot, and 6-face omnidirectional point lights. Rectangular area lights are forwarded
    /// unshadowed.
    #[expect(
        clippy::too_many_arguments,
        reason = "lighting extraction takes GPU context, optional encoder, scene, view camera, shadow-fitting camera, bounds, target size, and scratch Vec"
    )]
    pub(super) fn build_lighting_with_shadow_camera(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut encoder: Option<&mut wgpu::CommandEncoder>,
        scene: &Scene,
        camera: &Camera,
        right_camera: Option<&Camera>,
        shadow_camera: &Camera,
        fit: Option<(Vec3, f32)>,
        target_size: Option<[u32; 2]>,
        lights_buf: Vec<GpuLight>,
    ) -> (SceneLighting, [Frustum; MAX_SHADOW_MAPS], LitFrameBindings) {
        let mut lighting = self.init_scene_lighting(scene, lights_buf);
        let mut assignments = [ShadowAssignment {
            view_proj: Mat4::IDENTITY,
            bias: 0.0,
            pcss_uv_radius: 0.0,
            is_directional: false,
            is_cascade: false,
            octa_point: None,
        }; MAX_SHADOW_MAPS];
        let mut assignment_count = 0usize;
        let expected_slots = expected_shadow_slots(
            scene,
            #[cfg(feature = "virtual-shadows")]
            self.uses_virtual_shadows_for_primary_sun(scene),
        );

        // Shadow-capable lights first so truncation at `MAX_LIGHTS` never drops a caster;
        // zero-intensity lights are skipped so active_lights reflects live contributors.
        self.collect_directional_lights(
            scene,
            shadow_camera,
            fit,
            expected_slots,
            &mut lighting,
            &mut assignments,
            &mut assignment_count,
        );
        let restir_owns_unshadowed =
            self.restir_di_handles_unshadowed_lights(scene, right_camera, target_size);
        let mut pending_gobos = Vec::new();
        self.collect_spot_lights(
            device,
            queue,
            scene,
            fit,
            restir_owns_unshadowed,
            &mut lighting,
            &mut assignments,
            &mut assignment_count,
            &mut pending_gobos,
        );
        self.collect_area_hemi_and_point_lights(
            scene,
            shadow_camera,
            fit,
            restir_owns_unshadowed,
            &mut lighting,
            &mut assignments,
            &mut assignment_count,
        );

        let shadow_frustums = self.upload_shadow_assignments(
            device,
            queue,
            encoder.as_deref_mut(),
            scene,
            &mut lighting,
            &assignments[..assignment_count],
        );
        let frame = self.finalize_lit_frame_bindings(
            device,
            queue,
            encoder,
            scene,
            camera,
            right_camera,
            target_size,
            &pending_gobos,
            &mut lighting,
        );
        (lighting, shadow_frustums, frame)
    }

    fn init_scene_lighting(&self, scene: &Scene, mut lights_buf: Vec<GpuLight>) -> SceneLighting {
        lights_buf.clear();
        let (fog_color, fog_near, fog_far) = match scene.fog {
            Some(f) => (f.color, f.near, f.far),
            None => (scene.background, 0.0, 0.0),
        };
        let studio_fill = if scene.studio_fill_intensity.is_finite() {
            scene.studio_fill_intensity.max(0.0)
        } else {
            1.0
        };
        let mut lighting = SceneLighting {
            ambient_color: scene.ambient_light.color,
            ambient_intensity: scene.ambient_light.intensity,
            environment_intensity: scene.environment_intensity,
            rim_intensity: 0.45 * scene.environment_intensity,
            studio_fill_intensity: studio_fill,
            multi_scattering_ggx: scene.multi_scattering_ggx,
            bevel: 0.0,
            fog_color,
            fog_near,
            fog_far,
            lights: lights_buf,
            shadow_atlas_size: self.shadow_atlas.size() as f32,
            hdr_output: self.hdr_output,
            direct_exposure: self.direct_exposure,
            #[cfg(feature = "foliage-wind")]
            wind: scene.wind,
            #[cfg(feature = "foliage-wind")]
            wind_time: scene.time,
            ..SceneLighting::default()
        };
        if let Some(cfg) = scene.environment() {
            lighting = lighting.with_ibl(
                (cfg.intensity * scene.environment_intensity).max(0.0),
                cfg.rotation_yaw,
            );
        } else if scene.atmosphere.is_some() {
            lighting = lighting.with_ibl(scene.environment_intensity.max(0.0), 0.0);
        }
        lighting
    }

    fn collect_directional_lights(
        &mut self,
        scene: &Scene,
        shadow_camera: &Camera,
        fit: Option<(Vec3, f32)>,
        expected_slots: usize,
        lighting: &mut SceneLighting,
        assignments: &mut [ShadowAssignment; MAX_SHADOW_MAPS],
        assignment_count: &mut usize,
    ) {
        #[cfg(feature = "virtual-shadows")]
        let vsm_primary = self.uses_virtual_shadows_for_primary_sun(scene);
        let sdf_primary = self.uses_sdf_shadows_for_primary_sun(scene);
        let directionals =
            std::iter::once(&scene.directional_light).chain(scene.extra_directional_lights());
        for (dir_idx, light) in directionals.enumerate() {
            if light.intensity <= 0.0 {
                continue;
            }
            if lighting.lights.len() >= MAX_LIGHTS {
                break;
            }
            let mut gpu_light =
                GpuLight::directional(light.direction, light.color, light.intensity);
            #[cfg(feature = "virtual-shadows")]
            if dir_idx == 0 && vsm_primary {
                gpu_light = gpu_light.with_virtual_shadow();
                lighting.lights.push(gpu_light);
                continue;
            }
            if dir_idx == 0 && sdf_primary {
                lighting.lights.push(gpu_light);
                continue;
            }
            if let Some((center, radius)) = fit
                && Self::casts(light)
                && *assignment_count < MAX_SHADOW_MAPS
            {
                gpu_light = self.assign_directional_shadow(
                    light,
                    gpu_light,
                    shadow_camera,
                    (center, radius),
                    expected_slots,
                    lighting,
                    assignments,
                    assignment_count,
                );
            }
            lighting.lights.push(gpu_light);
        }
    }

    fn assign_directional_shadow(
        &mut self,
        light: &DirectionalLight,
        gpu_light: GpuLight,
        shadow_camera: &Camera,
        (center, radius): (Vec3, f32),
        expected_slots: usize,
        lighting: &mut SceneLighting,
        assignments: &mut [ShadowAssignment; MAX_SHADOW_MAPS],
        assignment_count: &mut usize,
    ) -> GpuLight {
        let avail = MAX_SHADOW_MAPS - *assignment_count;
        let requested_csm = (light.csm_cascades as usize).clamp(1, 4);
        let k = requested_csm.min(avail);
        let first_slot = *assignment_count;
        let use_csm_frustum = (light.csm_cascades > 1 && k > 1)
            || (k == 1
                && light.shadow_extent <= 0.0
                && light.csm_max_distance > 0.0
                && radius > light.csm_max_distance);
        if !use_csm_frustum {
            let extent = if light.shadow_extent > 0.0 {
                light.shadow_extent
            } else {
                radius.max(MIN_SHADOW_RADIUS)
            };
            let vp = directional_shadow_matrix(light.direction, center, extent);
            let pcss_uv_radius = if light.shadow_light_radius > 0.0 {
                (light.shadow_light_radius / (2.0 * extent.max(0.5))).clamp(0.0, 0.08)
            } else {
                0.0
            };
            assignments[first_slot] = ShadowAssignment {
                view_proj: vp,
                bias: light.shadow_bias,
                pcss_uv_radius,
                is_directional: true,
                is_cascade: false,
                octa_point: None,
            };
            *assignment_count += 1;
            return gpu_light.with_shadow_slot(first_slot);
        }

        let (matrices, splits) = csm_directional_matrices_on_grid(
            light.direction,
            shadow_camera,
            k,
            light.csm_max_distance,
            0.65,
            self.shadow_atlas.cascade_grid(expected_slots),
        );
        lighting.csm_splits = splits;
        let atlas_gen = self.shadow_atlas.atlas_generation();
        let main_view = self.offscreen.pass.is_none();
        let cadence = self
            .shadow_cache
            .effective_csm_far_cadence(light.csm_far_cadence);
        for (cascade_idx, fresh_vp) in matrices.into_iter().enumerate() {
            let slot = *assignment_count;
            let vp = if main_view {
                self.shadow_cache.resolve_csm_cascade(
                    slot,
                    cascade_idx,
                    self.frame,
                    atlas_gen,
                    light.direction,
                    shadow_camera.eye,
                    light.csm_max_distance,
                    cadence,
                    fresh_vp,
                )
            } else {
                fresh_vp
            };
            let pcss_uv_radius = if light.shadow_light_radius > 0.0 {
                (light.shadow_light_radius * 0.5 * vp.col(0).truncate().length()).clamp(0.0, 0.08)
            } else {
                0.0
            };
            assignments[slot] = ShadowAssignment {
                view_proj: vp,
                bias: light.shadow_bias,
                pcss_uv_radius,
                is_directional: true,
                is_cascade: k > 1,
                octa_point: None,
            };
            *assignment_count += 1;
        }
        if k > 1 {
            gpu_light.with_csm_shadow_slots(first_slot, k)
        } else {
            gpu_light.with_shadow_slot(first_slot)
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "collects scene spot lights, shadow-atlas slots, and projected gobo cookies"
    )]
    fn collect_spot_lights(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        fit: Option<(Vec3, f32)>,
        restir_owns_unshadowed: bool,
        lighting: &mut SceneLighting,
        assignments: &mut [ShadowAssignment; MAX_SHADOW_MAPS],
        assignment_count: &mut usize,
        pending_gobos: &mut Vec<PendingSpotGobo>,
    ) {
        let render_origin = self.floating_origin.active_origin.0;
        for light in scene.spot_lights() {
            if light.intensity <= 0.0 {
                continue;
            }
            if restir_owns_unshadowed && !light.cast_shadow && light.gobo.is_none() {
                continue;
            }
            if lighting.lights.len() >= MAX_LIGHTS {
                break;
            }
            let light_pos = light.relative_position(render_origin);
            let light_index = lighting.lights.len();
            let mut gpu_light = GpuLight::spot(
                light_pos,
                light.direction,
                light.color,
                light.intensity,
                light.range,
                light.inner_angle,
                light.outer_angle,
            );
            let mut spot_vp = None;
            if fit.is_some() && light.cast_shadow && *assignment_count < MAX_SHADOW_MAPS {
                let slot = *assignment_count;
                let far = light.range.max(1.0);
                let vp = spot_shadow_matrix(
                    light_pos,
                    light.direction,
                    light.outer_angle,
                    SPOT_SHADOW_NEAR,
                    far,
                );
                spot_vp = Some(vp);
                let pcss_uv_radius = if light.shadow_light_radius > 0.0 {
                    let span = (far * light.outer_angle.tan().max(0.1)).max(0.5);
                    (light.shadow_light_radius / span).clamp(0.0, 0.08)
                } else {
                    0.0
                };
                assignments[slot] = ShadowAssignment {
                    view_proj: vp,
                    bias: light.shadow_bias,
                    pcss_uv_radius,
                    is_directional: false,
                    is_cascade: false,
                    octa_point: None,
                };
                *assignment_count += 1;
                gpu_light = gpu_light.with_shadow_slot(slot);
            }
            if pending_gobos.len() < MAX_SPOT_GOBOS
                && let Some(gobo_id) = light.gobo
                && let Some(tex_key) =
                    self.textures
                        .resolve(device, queue, scene, Some(gobo_id), self.frame)
            {
                let view_proj = spot_vp.unwrap_or_else(|| {
                    spot_shadow_matrix(
                        light_pos,
                        light.direction,
                        light.outer_angle,
                        SPOT_SHADOW_NEAR,
                        light.range.max(1.0),
                    )
                });
                pending_gobos.push(PendingSpotGobo {
                    light_index,
                    texture_key: tex_key,
                    is_dynamic_target: self.textures.is_bound_target(gobo_id),
                    view_proj,
                });
            }
            lighting.lights.push(gpu_light);
        }
    }

    fn collect_area_hemi_and_point_lights(
        &self,
        scene: &Scene,
        shadow_camera: &Camera,
        fit: Option<(Vec3, f32)>,
        restir_owns_unshadowed: bool,
        lighting: &mut SceneLighting,
        assignments: &mut [ShadowAssignment; MAX_SHADOW_MAPS],
        assignment_count: &mut usize,
    ) {
        // Shadow-casting point lights first, then area and hemisphere lights (never casters, few
        // and global), then the unshadowed point lights as a contiguous trailing slice.
        self.collect_point_lights(
            scene,
            shadow_camera.eye,
            fit,
            true,
            lighting,
            assignments,
            assignment_count,
        );
        let area_shift = scene.world_origin.0 - self.floating_origin.active_origin.0;
        crate::area_light::collect_scene_area_lights_shifted(
            scene,
            area_shift,
            &mut lighting.lights,
            MAX_LIGHTS,
        );
        if let Some(hemi) = scene.hemisphere_light
            && hemi.intensity > 0.0
            && lighting.lights.len() < MAX_LIGHTS
        {
            lighting.lights.push(GpuLight::hemisphere(
                hemi.up,
                hemi.sky_color,
                hemi.ground_color,
                hemi.intensity,
            ));
        }

        if restir_owns_unshadowed {
            return;
        }
        let unshadowed_start = lighting.lights.len();
        self.collect_point_lights(
            scene,
            shadow_camera.eye,
            fit,
            false,
            lighting,
            assignments,
            assignment_count,
        );
        if lighting.lights.len() > unshadowed_start + 1 {
            // Depth-sort unshadowed point lights along the view axis (stable on ties) so
            // Z-binned 32-bit/8-bit cluster masks pack active lights into contiguous slots at
            // each depth while keeping identical accumulation order whether culling is on/off.
            let fwd = shadow_camera.forward();
            lighting.lights[unshadowed_start..].sort_by(|a, b| {
                let da = a.pos_kind[0] * fwd.x + a.pos_kind[1] * fwd.y + a.pos_kind[2] * fwd.z;
                let db = b.pos_kind[0] * fwd.x + b.pos_kind[1] * fwd.y + b.pos_kind[2] * fwd.z;
                da.total_cmp(&db)
            });
        }
    }

    fn collect_point_lights(
        &self,
        scene: &Scene,
        camera_eye: Vec3,
        fit: Option<(Vec3, f32)>,
        want_shadow: bool,
        lighting: &mut SceneLighting,
        assignments: &mut [ShadowAssignment; MAX_SHADOW_MAPS],
        assignment_count: &mut usize,
    ) {
        #[cfg(feature = "dynamic-bounce")]
        let point_lights = scene
            .point_lights()
            .iter()
            .chain(scene.dynamic_bounce_lights())
            .chain(self.lit_frame.dynamic_bounce_lights.iter());
        #[cfg(not(feature = "dynamic-bounce"))]
        let point_lights = scene.point_lights().iter();

        let cap = MAX_LIGHTS.saturating_sub(lighting.lights.len());
        if cap == 0 {
            return;
        }
        let render_origin = self.floating_origin.active_origin.0;
        // On non-compute / offscreen fallback views with > 128 unshadowed point lights, select the
        // `cap` highest-impact lights (`intensity / (dist^2 + 1)`) deterministically.
        if !want_shadow && scene.point_lights().len() > cap {
            let mut ranked: Vec<(f32, GpuLight)> = point_lights
                .filter(|l| !l.cast_shadow && l.intensity > 0.0)
                .map(|l| {
                    let pos = l.relative_position(render_origin);
                    let d2 = camera_eye.distance_squared(pos);
                    let score = l.intensity / (d2 + 1.0);
                    (score, GpuLight::point(pos, l.color, l.intensity, l.range))
                })
                .collect();
            if ranked.len() > cap {
                ranked.select_nth_unstable_by(cap, |a, b| b.0.total_cmp(&a.0));
                ranked.truncate(cap);
            }
            lighting.lights.extend(ranked.into_iter().map(|(_, gl)| gl));
            return;
        }

        for light in point_lights {
            if light.cast_shadow != want_shadow || light.intensity <= 0.0 {
                continue;
            }
            if lighting.lights.len() >= MAX_LIGHTS {
                break;
            }
            let light_pos = light.relative_position(render_origin);
            let mut gpu_light =
                GpuLight::point(light_pos, light.color, light.intensity, light.range);
            if want_shadow && fit.is_some() && *assignment_count < MAX_SHADOW_MAPS {
                let slot = *assignment_count;
                let far = if light.range > 0.0 {
                    light.range.max(1.0)
                } else {
                    32.0
                };
                let pcss_uv_radius = if light.shadow_light_radius > 0.0 {
                    (light.shadow_light_radius / far).clamp(0.0, 0.08)
                } else {
                    0.0
                };
                assignments[slot] = ShadowAssignment {
                    view_proj: Mat4::IDENTITY,
                    bias: light.shadow_bias,
                    pcss_uv_radius,
                    is_directional: false,
                    is_cascade: false,
                    octa_point: Some((light_pos, far)),
                };
                *assignment_count += 1;
                gpu_light = gpu_light.with_point_shadow_slots(slot);
            }
            lighting.lights.push(gpu_light);
        }
    }

    fn upload_shadow_assignments(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: Option<&mut wgpu::CommandEncoder>,
        #[cfg_attr(
            not(feature = "virtual-shadows"),
            expect(
                unused_variables,
                reason = "scene is checked when virtual-shadows co-hosts spot/point shadow maps"
            )
        )]
        scene: &Scene,
        lighting: &mut SceneLighting,
        assignments: &[ShadowAssignment],
    ) -> [Frustum; MAX_SHADOW_MAPS] {
        let mut shadow_frustums = [Frustum::from_view_proj(Mat4::IDENTITY); MAX_SHADOW_MAPS];
        self.shadow_is_octa = [false; MAX_SHADOW_MAPS];
        let count = assignments.len();
        #[cfg(feature = "virtual-shadows")]
        let vsm_cohost = count > 0 && self.uses_virtual_shadows_for_primary_sun(scene);
        #[cfg(feature = "virtual-shadows")]
        if vsm_cohost {
            lighting.shadow_atlas_size = 2048.0;
        }
        if count > 0 {
            let mut uploader =
                crate::upload::BufferUploader::new(&mut self.staging_belt, encoder, queue);
            let shadow_pass = self.shadow_pass.get_or_insert_with(|| {
                ShadowPass::with_cache(device, self.pipeline_cache.as_wgpu())
            });
            for (slot, a) in assignments.iter().enumerate() {
                lighting.shadow_light_radii[slot] =
                    self.shadow_quality.encode_pcss_radius(a.pcss_uv_radius);
                if let Some((pos, far)) = a.octa_point {
                    self.shadow_is_octa[slot] = true;
                    #[cfg(feature = "virtual-shadows")]
                    let desc = if vsm_cohost {
                        crate::VirtualShadowPass::cohosted_octa_point_descriptor(
                            slot, count, pos, far, a.bias,
                        )
                    } else {
                        self.shadow_atlas
                            .octahedral_point_slot_descriptor(slot, count, pos, far, a.bias)
                    };
                    #[cfg(not(feature = "virtual-shadows"))]
                    let desc = self
                        .shadow_atlas
                        .octahedral_point_slot_descriptor(slot, count, pos, far, a.bias);
                    lighting.shadows[slot] = desc;
                    self.shadow_cache
                        .set_slot_view_proj(slot, octahedral_point_slot_matrix(pos, far));
                    shadow_pass.upload_octa_slot_with(&mut uploader, slot, pos, far);
                    #[cfg(feature = "skinned")]
                    if let Some(skinned_pass) = &self.skinned_pass {
                        skinned_pass.upload_octa_shadow_slot_with(&mut uploader, slot, pos, far);
                    }
                    #[cfg(feature = "vat")]
                    if let Some(vat_pass) = &self.vat_pass {
                        vat_pass.upload_octa_shadow_slot_with(&mut uploader, slot, pos, far);
                    }
                    shadow_frustums[slot] =
                        Frustum::from_view_proj(point_light_shadow_bounds_matrix(pos, far));
                } else {
                    let bias = if a.is_cascade {
                        self.shadow_atlas
                            .cascade_bias(count, a.view_proj, a.bias, a.pcss_uv_radius)
                    } else {
                        a.bias
                    };
                    #[cfg(feature = "virtual-shadows")]
                    let desc = if vsm_cohost {
                        crate::VirtualShadowPass::cohosted_spot_descriptor(
                            slot,
                            count,
                            a.view_proj,
                            bias,
                        )
                    } else {
                        self.shadow_atlas
                            .slot_descriptor(slot, count, a.view_proj, bias)
                    };
                    #[cfg(not(feature = "virtual-shadows"))]
                    let desc = self
                        .shadow_atlas
                        .slot_descriptor(slot, count, a.view_proj, bias);
                    lighting.shadows[slot] = desc;
                    self.shadow_cache.set_slot_view_proj(slot, a.view_proj);
                    shadow_pass.upload_slot_with(&mut uploader, slot, a.view_proj);
                    #[cfg(feature = "skinned")]
                    if let Some(skinned_pass) = &self.skinned_pass {
                        skinned_pass.upload_shadow_slot_with(&mut uploader, slot, a.view_proj);
                    }
                    #[cfg(feature = "vat")]
                    if let Some(vat_pass) = &self.vat_pass {
                        vat_pass.upload_shadow_slot_with(&mut uploader, slot, a.view_proj);
                    }
                    let frustum = Frustum::from_view_proj(a.view_proj);
                    shadow_frustums[slot] = if a.is_directional {
                        frustum.without_near_plane()
                    } else {
                        frustum
                    };
                }
            }
        }
        lighting.shadow_count = count as u32;
        self.shadow_count = count;
        shadow_frustums
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "finalizes clustered lighting, irradiance volume, spotlight gobos, and volumetric light lists"
    )]
    fn finalize_lit_frame_bindings(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut encoder: Option<&mut wgpu::CommandEncoder>,
        scene: &Scene,
        camera: &Camera,
        right_camera: Option<&Camera>,
        target_size: Option<[u32; 2]>,
        pending_gobos: &[PendingSpotGobo],
        lighting: &mut SceneLighting,
    ) -> LitFrameBindings {
        // Only a frame encoded into a known target has fragment coordinates the grid can address.
        let clusters = match target_size {
            Some(size) if self.light_culling => {
                let belt = &mut self.staging_belt;
                let frame_enc = encoder.as_deref_mut().map(|enc| (belt, enc));
                self.lit_frame.clusters.update_with_right(
                    device,
                    queue,
                    frame_enc,
                    camera,
                    right_camera,
                    &lighting.lights,
                    size,
                )
            }
            _ => None,
        };
        if clusters.is_some() {
            self.stats.clustered_lights = cullable_count(&lighting.lights) as u32;
        }
        let irr_shift = scene.world_origin.0 - self.floating_origin.active_origin.0;
        let irradiance = self.lit_frame.irradiance.update_shifted(
            device,
            queue,
            scene.irradiance_volume.as_ref(),
            irr_shift,
        );
        if !pending_gobos.is_empty()
            && let Some(enc) = encoder.as_deref_mut()
        {
            self.textures.flush_pending_mips(device, enc);
        }
        let gobo = self.lit_frame.gobo.resolve(
            device,
            queue,
            encoder,
            &self.textures,
            pending_gobos,
            &mut lighting.gobos,
            &mut lighting.light_gobo_slots,
        );
        self.lit_frame.gobo_binding = gobo.clone();
        self.lit_frame.has_area_lights = lighting.lights.iter().any(|l| l.pos_kind[3] >= 3.5);
        self.shaft_lights = LightShaftLights::from_lighting(lighting);
        self.lit_frame.froxel_lights = FroxelFogLights::from_lighting(lighting);
        // Offscreen views render at their own resolution, unbiased.
        let main_view = self.offscreen.pass.is_none();
        LitFrameBindings {
            clusters,
            irradiance,
            gobo,
            fog_probe_light: scene.fog.is_some_and(|fog| fog.probe_light),
            texture_lod_bias: if main_view {
                self.lit_frame.base_texture_lod_bias + self.lit_frame.texture_lod_bias
            } else {
                0.0
            },
            grab_max_mip: (!self.scene_capture.needs_mips()).then_some(0.0),
            #[cfg(feature = "virtual-shadows")]
            vsm_buffer: None,
        }
    }

    /// Rebinds `shared_lighting` and `shared_lit` (already prepared during the left eye of a
    /// stereoscopic frame) for the right eye `camera`, binning light clusters into an independent
    /// cluster-mask texture (`stereo_right_clusters`) so both eyes record safely onto one
    /// [`wgpu::CommandEncoder`] without rebuilding lights or shadows.
    #[cfg(feature = "xr")]
    pub(super) fn rebind_shared_lighting_for_right_eye(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: Option<&mut wgpu::CommandEncoder>,
        camera: &Camera,
        target_size: Option<[u32; 2]>,
        shared_lighting: &SceneLighting,
        shared_lit: &LitFrameBindings,
    ) -> LitFrameBindings {
        let clusters = match target_size {
            Some(size) if self.light_culling => {
                let belt = &mut self.staging_belt;
                let frame_enc = encoder.map(|enc| (belt, enc));
                self.lit_frame.stereo_right_clusters.update(
                    device,
                    queue,
                    frame_enc,
                    camera,
                    &shared_lighting.lights,
                    size,
                )
            }
            _ => None,
        };
        if clusters.is_some() {
            self.stats.clustered_lights = cullable_count(&shared_lighting.lights) as u32;
        }
        LitFrameBindings {
            clusters,
            irradiance: shared_lit.irradiance.clone(),
            gobo: shared_lit.gobo.clone(),
            fog_probe_light: shared_lit.fog_probe_light,
            texture_lod_bias: self.lit_frame.base_texture_lod_bias
                + self.lit_frame.texture_lod_bias,
            grab_max_mip: (!self.scene_capture.needs_mips()).then_some(0.0),
            #[cfg(feature = "virtual-shadows")]
            vsm_buffer: shared_lit.vsm_buffer.clone(),
        }
    }

    pub(super) fn casts(light: &DirectionalLight) -> bool {
        light.cast_shadow && light.intensity > 0.0
    }
}

/// Number of atlas slots the lights of `scene` ask for, which fixes the tile size before the
/// slots are handed out.
fn expected_shadow_slots(
    scene: &Scene,
    #[cfg(feature = "virtual-shadows")] vsm_primary: bool,
) -> usize {
    let suns = std::iter::once(&scene.directional_light)
        .chain(scene.extra_directional_lights())
        .enumerate()
        .filter(|(idx, light)| {
            #[cfg(feature = "virtual-shadows")]
            if *idx == 0 && vsm_primary {
                return false;
            }
            #[cfg(not(feature = "virtual-shadows"))]
            let _ = idx;
            Renderer::casts(light)
        })
        .map(|(_, light)| (light.csm_cascades as usize).clamp(1, 4))
        .sum::<usize>();
    let spots = scene
        .spot_lights()
        .iter()
        .filter(|light| light.cast_shadow && light.intensity > 0.0)
        .count();
    let points = scene
        .point_lights()
        .iter()
        .filter(|light| light.cast_shadow && light.intensity > 0.0)
        .count();
    (suns + spots + points).min(MAX_SHADOW_MAPS)
}

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use relic_core::{
        BoxGeometry, DirectionalLight, Mesh, PerspectiveCamera, PlaneGeometry, Scene,
        StandardMaterial,
    };

    use crate::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

    #[test]
    fn single_cascade_csm_max_distance_clamps_wide_scene_shadow_frustum_around_camera() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats::single_sample();
        let target = OffscreenTarget::new(&gpu.device, 64, 64, formats);
        let mut renderer = Renderer::new(&gpu.device, formats);
        let cam = PerspectiveCamera::new(0.8, 1.0, 0.1, 500.0)
            .look_at(Vec3::new(0.0, 2.5, 5.0), Vec3::new(0.0, 0.5, 0.0));

        let sun = DirectionalLight::new(Vec3::new(0.2, 1.0, 0.3), 1.8)
            .with_cast_shadow(true)
            .with_csm(1, 26.0);
        let mut scene = Scene::new().with_directional_light(sun);
        scene.add_mesh(
            Mesh::new(PlaneGeometry::new(20.0, 20.0), StandardMaterial::obsidian())
                .with_cast_shadow(false),
        );
        // Near caster right in front of the camera (must cast shadow).
        scene.add_mesh(
            Mesh::new(BoxGeometry::cube(1.2), StandardMaterial::gold()).with_xyz(0.0, 1.0, 0.0),
        );
        // Distant valley caster 300 m away (`caster_bounds` radius > 150 m >> 26 m):
        // must be excluded from the 26 m camera-fitted single shadow map.
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(2.0, 3.0, 2.0), StandardMaterial::ceramic())
                .with_xyz(180.0, 1.5, -260.0),
        );

        renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
        assert_eq!(renderer.stats().shadow_tiles, 1);
        assert_eq!(
            renderer.shadow_draws[0].len(),
            1,
            "26 m single-cascade frustum fit must cull the 300 m valley caster from the shadow pass"
        );
    }

    /// The shaders of [`crate::ShadowQuality::Low`] leave out filters that the tier never reaches,
    /// so the ones with every filter must draw the same picture, with area lights and without.
    #[test]
    fn single_tap_shaders_draw_what_the_low_tier_draws_with_every_filter() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats::single_sample();
        let target = OffscreenTarget::new(&gpu.device, 160, 120, formats);
        let cam = PerspectiveCamera::new(0.8, 4.0 / 3.0, 0.1, 100.0)
            .look_at(Vec3::new(0.0, 3.5, 6.0), Vec3::ZERO);
        let sun = DirectionalLight::new(Vec3::new(0.6, 1.0, 0.3), 2.0).with_cast_shadow(true);
        let mut scene = Scene::new().with_directional_light(sun);
        let ceramic = StandardMaterial::ceramic();
        scene.add_mesh(Mesh::new(PlaneGeometry::new(12.0, 12.0), ceramic));
        for (size, x) in [(1.4, -1.2), (0.9, 1.4)] {
            scene.add_mesh(Mesh::new(BoxGeometry::cube(size), ceramic).with_xyz(x, 0.7, 0.0));
        }
        let picture = |scene: &Scene, quality, single_tap| {
            let mut renderer = Renderer::new(&gpu.device, formats);
            renderer.set_shadow_quality(quality);
            renderer.single_tap_shadows = single_tap;
            renderer.render(&gpu.device, &gpu.queue, scene, &cam, &target);
            target.read_rgba(&gpu.device, &gpu.queue)
        };
        use crate::ShadowQuality::{High, Low};
        for area_lights in [false, true] {
            if area_lights {
                scene.add_rect_area_light(relic_core::RectAreaLight::default());
            }
            let every_filter = picture(&scene, Low, false);
            assert!(
                every_filter == picture(&scene, Low, true),
                "area {area_lights}"
            );
            assert!(
                every_filter != picture(&scene, High, false),
                "no shadow edge in view"
            );
        }
    }
}
