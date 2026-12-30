//! Motion-bounded caching and amortized redraw scheduling for planar [`relic_core::Reflector`]
//! mirrors and planar [`relic_core::Water`] reflections.
//!
//! By default (`cache_motion_threshold == None` and `redraw_interval <= 1`), every visible
//! reflector and planar water surface redraws every frame. Opting into either policy allows
//! skipping the entire offscreen reflection pass when the mirrored camera is within the motion
//! threshold (and the reflected scene is unchanged) or during amortized skip frames (unless a
//! camera cut, target resize, or reflector plane/config change forces an immediate redraw).

use std::hash::Hasher;
use std::sync::Arc;

use glam::Vec3;
use relic_core::{Camera, ColorHookValues, Geometry, NodeId, Scene, StandardMaterial, TextureId};

use super::shadow_cache::DeterministicHasher;
use crate::context::TargetFormats;

/// Fallback camera-cut position jump (world units) when `redraw_interval > 1` is enabled without a
/// positive `position_eps`.
const DEFAULT_CUT_POSITION_EPS: f32 = 1.5;

/// Upper bound on camera-cut angular jump (radians, ~20°) so large turns always force a redraw.
const DEFAULT_CUT_ANGLE_RAD_EPS: f32 = 0.35;

/// Opt-in caching and amortization policy copied from a [`relic_core::ReflectorEntry`] or
/// [`relic_core::WaterSurface`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct ReflectionCachePolicy {
    pub(super) motion_threshold: Option<(f32, f32)>,
    pub(super) redraw_interval: u32,
}

impl ReflectionCachePolicy {
    #[inline]
    pub(super) const fn is_active(self) -> bool {
        self.motion_threshold.is_some() || self.redraw_interval > 1
    }

    #[inline]
    pub(super) const fn needs_scene_signature(self) -> bool {
        self.motion_threshold.is_some()
    }
}

/// Snapshot of the current frame's reflection request for one mirror or water slot.
#[derive(Clone, Copy, Debug)]
pub(super) struct ReflectionKey {
    /// [`Scene::id`] of the scene reflected.
    pub(super) scene: u64,
    pub(super) mirrored: Camera,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) formats: TargetFormats,
    pub(super) plane_point: Vec3,
    pub(super) plane_normal: Vec3,
    pub(super) clip_bias: f32,
    pub(super) max_draw_distance: Option<f32>,
    pub(super) has_pyramid: bool,
    pub(super) scene_sig: Option<u64>,
}

/// Last rendered state of a planar reflection slot.
#[derive(Clone, Copy, Debug)]
pub(super) struct ReflectionCacheState {
    scene: u64,
    mirrored: Camera,
    width: u32,
    height: u32,
    formats: TargetFormats,
    plane_point: Vec3,
    plane_normal: Vec3,
    clip_bias: f32,
    max_draw_distance: Option<f32>,
    has_pyramid: bool,
    scene_sig: Option<u64>,
    frames_since_render: u32,
}

impl ReflectionCacheState {
    /// Records a newly rendered reflection pass.
    pub(super) fn from_key(key: &ReflectionKey) -> Self {
        Self {
            scene: key.scene,
            mirrored: key.mirrored,
            width: key.width,
            height: key.height,
            formats: key.formats,
            plane_point: key.plane_point,
            plane_normal: key.plane_normal,
            clip_bias: key.clip_bias,
            max_draw_distance: key.max_draw_distance,
            has_pyramid: key.has_pyramid,
            scene_sig: key.scene_sig,
            frames_since_render: 0,
        }
    }

    /// Mirrored camera that produced the cached reflection texture. Reprojecting the reflector
    /// surface through this camera keeps the cached reflection anchored in world space during
    /// sub-threshold motion or amortized skip frames.
    #[inline]
    pub(super) const fn mirrored(&self) -> &Camera {
        &self.mirrored
    }

    /// Returns `true` when the cached reflection texture can be reused for `key` under `policy`,
    /// advancing `frames_since_render` on a cache hit.
    pub(super) fn should_reuse(
        &mut self,
        key: &ReflectionKey,
        policy: ReflectionCachePolicy,
    ) -> bool {
        if !policy.is_active() {
            return false;
        }
        // If motion-bounded caching was just enabled on a previously un-hashed slot, redraw once
        // to establish a valid scene signature baseline.
        if policy.needs_scene_signature() && self.scene_sig.is_none() {
            return false;
        }
        // Hard invalidation: another scene (slots are kept per node, and scenes share node ids),
        // or a changed target size/format, mip-pyramid presence, projection, plane, or
        // reflection pass config.
        if self.scene != key.scene
            || self.width != key.width
            || self.height != key.height
            || self.formats != key.formats
            || self.has_pyramid != key.has_pyramid
            || self.mirrored.projection != key.mirrored.projection
            || (self.plane_point - key.plane_point).length_squared() > 1e-10
            || self.plane_normal.dot(key.plane_normal) < 1.0 - 1e-6
            || self.clip_bias.to_bits() != key.clip_bias.to_bits()
            || self.max_draw_distance.map(f32::to_bits) != key.max_draw_distance.map(f32::to_bits)
        {
            return false;
        }

        let pos_delta = self.mirrored.eye.distance(key.mirrored.eye);
        let prev_fwd = self
            .mirrored
            .forward()
            .try_normalize()
            .unwrap_or(Vec3::NEG_Z);
        let curr_fwd = key
            .mirrored
            .forward()
            .try_normalize()
            .unwrap_or(Vec3::NEG_Z);
        let fwd_angle = prev_fwd.dot(curr_fwd).clamp(-1.0, 1.0).acos();
        let prev_up = self.mirrored.up.try_normalize().unwrap_or(Vec3::Y);
        let curr_up = key.mirrored.up.try_normalize().unwrap_or(Vec3::Y);
        let up_angle = prev_up.dot(curr_up).clamp(-1.0, 1.0).acos();
        let angle_delta = fwd_angle.max(up_angle);

        let (cut_pos, cut_angle) = match policy.motion_threshold {
            Some((pos_eps, angle_eps)) => (
                if pos_eps > 0.0 {
                    pos_eps * 5.0
                } else {
                    DEFAULT_CUT_POSITION_EPS
                },
                if angle_eps > 0.0 {
                    (angle_eps * 5.0).min(DEFAULT_CUT_ANGLE_RAD_EPS)
                } else {
                    DEFAULT_CUT_ANGLE_RAD_EPS
                },
            ),
            None => (DEFAULT_CUT_POSITION_EPS, DEFAULT_CUT_ANGLE_RAD_EPS),
        };
        let is_camera_cut = !pos_delta.is_finite()
            || !angle_delta.is_finite()
            || pos_delta > cut_pos
            || angle_delta > cut_angle;

        let next_frames = self.frames_since_render.saturating_add(1);

        if let Some((pos_eps, angle_eps)) = policy.motion_threshold {
            let scene_unchanged = self.scene_sig.is_some() && self.scene_sig == key.scene_sig;
            if pos_delta <= pos_eps && angle_delta <= angle_eps && scene_unchanged {
                self.frames_since_render = next_frames;
                return true;
            }
        }

        let interval = policy.redraw_interval.max(1);
        if interval > 1 && next_frames < interval && !is_camera_cut {
            self.frames_since_render = next_frames;
            return true;
        }

        false
    }
}

/// Computes a fast, deterministic 64-bit signature of the scene state visible to planar reflection
/// passes (transforms, visibility, geometry/material edits, morphs, animations, lights, fog, sky)
/// and of the `hook_values` that the renderer's colour hook reads.
///
/// Deliberately omits `scene.time` unless time-driven scene content (such as VAT meshes) is
/// present, so advancing `scene.time` for surface ripples does not defeat stationary-camera
/// reflection caching.
pub(super) fn scene_reflection_signature(
    scene: &Scene,
    worlds: &[glam::Mat4],
    render_origin: glam::DVec3,
    hook_values: Option<&ColorHookValues>,
) -> u64 {
    let mut h = DeterministicHasher::default();
    h.mix_u64(scene.offscreen_views_id());
    h.write_f32_slice(&scene.background);
    h.write_bool(scene.clear_color.is_some());
    h.write_f32_slice(&scene.clear_color.unwrap_or_default());
    h.write_bool(hook_values.is_some());
    let values = hook_values.map_or(&[][..], ColorHookValues::as_slice);
    h.mix_u64(values.len() as u64);
    for bits in values.iter().flatten().map(|v| v.to_bits()) {
        h.mix_u64(u64::from(bits));
    }
    h.write_f32_norm(scene.environment_intensity);
    h.write_f32_norm(scene.studio_fill_intensity);

    // Lighting & atmosphere.
    h.write_f32_slice(&scene.ambient_light.color);
    h.write_f32_norm(scene.ambient_light.intensity);
    hash_directional_light(&mut h, &scene.directional_light);
    if let Some(hemi) = &scene.hemisphere_light {
        h.mix_u64(1);
        h.write_f32_slice(&hemi.sky_color);
        h.write_f32_slice(&hemi.ground_color);
        h.write_f32_norm(hemi.intensity);
        h.write_f32_slice(&hemi.up.to_array());
    } else {
        h.mix_u64(0);
    }
    if let Some(fog) = &scene.fog {
        h.mix_u64(1);
        h.write_f32_slice(&fog.color);
        h.write_f32_norm(fog.near);
        h.write_f32_norm(fog.far);
    } else {
        h.mix_u64(0);
    }
    if let Some(env) = scene.environment() {
        h.mix_u64(1);
        h.mix_u64(env.map.content_id());
        h.write_f32_norm(env.intensity);
        h.write_f32_norm(env.rotation_yaw);
        h.write_bool(env.render_skybox);
    } else {
        h.mix_u64(0);
    }
    if let Some(atmo) = scene.atmosphere() {
        h.mix_u64(1);
        h.write_f32_norm(atmo.turbidity);
        h.write_f32_norm(atmo.rayleigh);
        h.write_f32_norm(atmo.mie_coefficient);
        h.write_f32_norm(atmo.mie_directional_g);
        h.write_f32_slice(&atmo.ground_albedo);
        h.write_f32_norm(atmo.sun_intensity);
    } else {
        h.mix_u64(0);
    }

    h.mix_u64(scene.extra_directional_lights().len() as u64);
    for l in scene.extra_directional_lights() {
        hash_directional_light(&mut h, l);
    }
    h.mix_u64(scene.point_lights().len() as u64);
    for l in scene.point_lights() {
        h.write_f32_slice(&l.relative_position(render_origin).to_array());
        h.write_f32_slice(&l.color);
        h.write_f32_norm(l.intensity);
        h.write_f32_norm(l.range);
    }
    #[cfg(feature = "dynamic-bounce")]
    {
        h.mix_u64(scene.dynamic_bounce_lights().len() as u64);
        for l in scene.dynamic_bounce_lights() {
            h.write_f32_slice(&l.relative_position(render_origin).to_array());
            h.write_f32_slice(&l.color);
            h.write_f32_norm(l.intensity);
            h.write_f32_norm(l.range);
        }
    }
    h.mix_u64(scene.spot_lights().len() as u64);
    for l in scene.spot_lights() {
        h.write_f32_slice(&l.relative_position(render_origin).to_array());
        h.write_f32_slice(&l.direction.to_array());
        h.write_f32_slice(&l.color);
        h.write_f32_norm(l.intensity);
        h.write_f32_norm(l.range);
        h.write_f32_norm(l.inner_angle);
        h.write_f32_norm(l.outer_angle);
    }
    h.mix_u64(scene.rect_area_lights().len() as u64);
    for l in scene.rect_area_lights() {
        h.write_f32_slice(&l.position.to_array());
        h.write_f32_slice(&l.direction().to_array());
        h.write_f32_slice(&l.color);
        h.write_f32_norm(l.intensity);
        h.write_f32_norm(l.width);
        h.write_f32_norm(l.height);
    }
    h.mix_u64(scene.disc_area_lights().len() as u64);
    for l in scene.disc_area_lights() {
        h.write_f32_slice(&l.position.to_array());
        h.write_f32_slice(&l.direction().to_array());
        h.write_f32_slice(&l.color);
        h.write_f32_norm(l.intensity);
        h.write_f32_norm(l.radius);
        h.write_bool(l.two_sided);
    }
    h.mix_u64(scene.tube_area_lights().len() as u64);
    for l in scene.tube_area_lights() {
        h.write_f32_slice(&l.position.to_array());
        h.write_f32_slice(&l.unit_axis().to_array());
        h.write_f32_slice(&l.color);
        h.write_f32_norm(l.intensity);
        h.write_f32_norm(l.length);
        h.write_f32_norm(l.radius);
    }

    let vis_slice = scene.graph().world_visibility_slice();
    let vis_of = |node: NodeId| vis_slice.get(node.index()).copied().unwrap_or(false);
    let world_of = |node: NodeId| {
        worlds
            .get(node.index())
            .copied()
            .unwrap_or(glam::Mat4::IDENTITY)
    };

    // Meshes reflected in mirrors.
    h.mix_u64(0x4d45_5348);
    for m in scene.meshes() {
        if !m.reflect_in_mirrors {
            continue;
        }
        let visible = vis_of(m.node);
        hash_node(&mut h, m.node, visible);
        if !visible {
            continue;
        }
        h.write_mat4(world_of(m.node));
        h.mix_u64(m.morph_generation);
        hash_geometry(&mut h, &m.geometry);
        hash_material(&mut h, scene, &m.material);
        if m.shader.is_some() {
            // Custom shaders may read `scene.time` every frame.
            h.write_f32_norm(scene.time);
        }
    }

    // Skinned meshes.
    h.mix_u64(0x534b_494e);
    for m in scene.skinned_meshes() {
        if !m.reflect_in_mirrors {
            continue;
        }
        let visible = vis_of(m.node);
        hash_node(&mut h, m.node, visible);
        if !visible {
            continue;
        }
        h.write_mat4(world_of(m.node));
        h.mix_u64(m.morph_generation);
        for &joint in &m.skeleton.joints {
            h.write_mat4(world_of(joint));
        }
        hash_material(&mut h, scene, &m.material);
    }

    // VAT meshes.
    h.mix_u64(0x5641_544d);
    for m in scene.vat_meshes() {
        if !m.reflect_in_mirrors {
            continue;
        }
        let visible = vis_of(m.node);
        hash_node(&mut h, m.node, visible);
        if !visible {
            continue;
        }
        h.write_mat4(world_of(m.node));
        match &m.source {
            relic_core::VatSource::Texture { texture, .. } => {
                h.mix_u64(1);
                hash_tex(&mut h, scene, Some(*texture));
            }
            relic_core::VatSource::Video {
                video,
                time,
                frequency_cutoff,
            } => {
                h.mix_u64(2);
                h.mix_u64(Arc::as_ptr(video) as usize as u64);
                h.write_f32_norm(*time);
                h.write_f32_norm(*frequency_cutoff);
            }
        }
        hash_material(&mut h, scene, &m.material);
    }

    // LODs.
    h.mix_u64(0x4c4f_4453);
    for lod in scene.lods() {
        let visible = vis_of(lod.node);
        hash_node(&mut h, lod.node, visible);
        if !visible {
            continue;
        }
        h.write_mat4(world_of(lod.node));
        h.mix_u64(lod.levels.len() as u64);
    }

    // Instanced & batched meshes.
    h.mix_u64(0x494e_5354);
    for inst in scene.instanced_meshes() {
        if !inst.mesh.reflect_in_mirrors {
            continue;
        }
        let visible = vis_of(inst.node);
        hash_node(&mut h, inst.node, visible);
        if !visible {
            continue;
        }
        h.write_mat4(world_of(inst.node));
        h.mix_u64(inst.mesh.version());
        h.mix_u64(inst.mesh.render_order as u64);
        hash_material(&mut h, scene, &inst.mesh.material);
    }
    h.mix_u64(0x4241_5443);
    for batch in scene.batched_meshes() {
        if !batch.mesh.reflect_in_mirrors {
            continue;
        }
        let visible = vis_of(batch.node);
        hash_node(&mut h, batch.node, visible);
        if !visible {
            continue;
        }
        h.write_mat4(world_of(batch.node));
        for draw in batch.mesh.draw_settings() {
            h.mix_u64(draw.version);
        }
    }

    // Sprites, lines, points, ribbons, decals.
    h.mix_u64(0x5350_5254);
    for s in scene.sprites() {
        let visible = vis_of(s.node);
        hash_node(&mut h, s.node, visible);
        if !visible {
            continue;
        }
        h.write_mat4(world_of(s.node));
        h.write_f32_slice(&s.color);
        h.write_f32_slice(&s.size.to_array());
        hash_tex(&mut h, scene, s.texture);
    }

    h.mix_u64(scene.primitives_revision());
    for l in scene.lines() {
        let visible = vis_of(l.node);
        hash_node(&mut h, l.node, visible);
        if visible {
            h.write_mat4(world_of(l.node));
        }
    }
    for p in scene.points() {
        let visible = vis_of(p.node);
        hash_node(&mut h, p.node, visible);
        if visible {
            h.write_mat4(world_of(p.node));
        }
    }
    h.mix_u64(scene.ribbons().len() as u64);
    for r in scene.ribbons() {
        match r {
            relic_core::RibbonCurve::Bezier {
                p0,
                ctrl,
                p1,
                width,
                color,
                segments,
            } => {
                h.mix_u64(1);
                h.write_f32_slice(&p0.to_array());
                h.write_f32_slice(&ctrl.to_array());
                h.write_f32_slice(&p1.to_array());
                h.write_f32_norm(*width);
                h.write_f32_slice(color);
                h.mix_u64(u64::from(*segments));
            }
            relic_core::RibbonCurve::Polyline {
                points,
                closed,
                width,
                color,
            } => {
                h.mix_u64(2);
                h.mix_u64(points.len() as u64);
                h.write_bool(*closed);
                h.write_f32_norm(*width);
                h.write_f32_slice(color);
                if let Some(first) = points.first() {
                    h.write_f32_slice(&first.to_array());
                }
                if let Some(last) = points.last() {
                    h.write_f32_slice(&last.to_array());
                }
            }
        }
    }
    for d in scene.decals() {
        let visible = vis_of(d.node);
        hash_node(&mut h, d.node, visible);
        if visible {
            h.write_mat4(world_of(d.node));
        }
    }

    h.finish()
}

#[inline]
fn hash_node(h: &mut DeterministicHasher, node: NodeId, visible: bool) {
    h.mix_u64(node.index() as u64);
    h.mix_u64(u64::from(node.generation()));
    h.write_bool(visible);
}

#[inline]
fn hash_directional_light(h: &mut DeterministicHasher, l: &relic_core::DirectionalLight) {
    h.write_f32_slice(&l.direction.to_array());
    h.write_f32_slice(&l.color);
    h.write_f32_norm(l.intensity);
}

#[inline]
fn hash_tex(h: &mut DeterministicHasher, scene: &Scene, id: Option<TextureId>) {
    match id {
        Some(tid) => {
            h.mix_u64(tid.index() as u64 + 1);
            if let Some(tex) = scene.texture(tid) {
                h.mix_u64(tex.content_id());
                h.mix_u64(u64::from(tex.has_pixels()));
            }
        }
        None => h.mix_u64(0),
    }
}

#[inline]
fn hash_geometry(h: &mut DeterministicHasher, geometry: &Geometry) {
    use std::hash::Hash;
    super::geo_key::GeoKey::of(geometry).hash(h);
    match geometry {
        Geometry::Box(b) => h.write_f32_slice(&b.to_array()),
        Geometry::Sphere { radius, .. } => h.write_f32_norm(*radius),
        Geometry::Plane(p) => h.write_f32_slice(&p.to_array()),
        _ => {}
    }
}

#[inline]
fn hash_material(h: &mut DeterministicHasher, scene: &Scene, m: &StandardMaterial) {
    h.write_f32_slice(&m.color);
    h.write_f32_norm(m.emissive);
    h.write_f32_norm(m.metallic);
    h.write_f32_norm(m.roughness);
    h.write_f32_norm(m.opacity);
    h.write_bool(m.double_sided);
    hash_tex(h, scene, m.albedo_map);
    hash_tex(h, scene, m.emissive_map);
    hash_tex(h, scene, m.normal_map);
}

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use relic_core::{BoxGeometry, Mesh, PerspectiveCamera, StandardMaterial, Transform};

    use super::*;

    fn test_camera(eye: Vec3, target: Vec3) -> Camera {
        PerspectiveCamera::new(0.8, 1.5, 0.1, 100.0)
            .look_at(eye, target)
            .into_camera()
    }

    fn key_for(camera: Camera, scene_sig: Option<u64>) -> ReflectionKey {
        ReflectionKey {
            scene: 1,
            mirrored: camera,
            width: 320,
            height: 240,
            formats: TargetFormats::default(),
            plane_point: Vec3::ZERO,
            plane_normal: Vec3::Y,
            clip_bias: 0.003,
            max_draw_distance: None,
            has_pyramid: false,
            scene_sig,
        }
    }

    #[test]
    fn default_policy_never_reuses() {
        let cam = test_camera(Vec3::new(0.0, -2.0, 5.0), Vec3::ZERO);
        let key = key_for(cam, Some(42));
        let mut state = ReflectionCacheState::from_key(&key);
        let default_policy = ReflectionCachePolicy {
            motion_threshold: None,
            redraw_interval: 1,
        };
        assert!(!state.should_reuse(&key, default_policy));
    }

    #[test]
    fn motion_threshold_hits_on_micro_jitter_and_misses_past_eps_or_scene_change() {
        let base_cam = test_camera(Vec3::new(0.0, -2.0, 5.0), Vec3::ZERO);
        let base_key = key_for(base_cam, Some(100));
        let mut state = ReflectionCacheState::from_key(&base_key);
        let policy = ReflectionCachePolicy {
            motion_threshold: Some((0.05, 0.01)),
            redraw_interval: 1,
        };

        // Micro-jitter within threshold + same scene -> cache hit.
        let jitter_cam = test_camera(Vec3::new(0.02, -2.0, 5.0), Vec3::new(0.01, 0.0, 0.0));
        assert!(state.should_reuse(&key_for(jitter_cam, Some(100)), policy));

        // Scene changed -> immediate miss even with identical camera.
        assert!(!state.should_reuse(&key_for(base_cam, Some(101)), policy));

        // Camera moved past position_eps -> miss.
        let moved_cam = test_camera(Vec3::new(0.2, -2.0, 5.0), Vec3::ZERO);
        assert!(!state.should_reuse(&key_for(moved_cam, Some(100)), policy));

        // Target resize -> miss.
        let mut resized = base_key;
        resized.width = 640;
        assert!(!state.should_reuse(&resized, policy));

        // Reflector plane moved -> miss.
        let mut moved_plane = base_key;
        moved_plane.plane_point = Vec3::new(0.0, 0.1, 0.0);
        assert!(!state.should_reuse(&moved_plane, policy));
    }

    #[test]
    fn redraw_interval_alternates_and_cuts_force_immediate_redraw() {
        let cam0 = test_camera(Vec3::new(0.0, -2.0, 5.0), Vec3::ZERO);
        let mut state = ReflectionCacheState::from_key(&key_for(cam0, None));
        let policy = ReflectionCachePolicy {
            motion_threshold: None,
            redraw_interval: 2,
        };

        // Small step: frame 1 reuses, frame 2 redraws.
        let cam1 = test_camera(Vec3::new(0.2, -2.0, 5.0), Vec3::ZERO);
        assert!(state.should_reuse(&key_for(cam1, None), policy));
        let cam2 = test_camera(Vec3::new(0.4, -2.0, 5.0), Vec3::ZERO);
        assert!(!state.should_reuse(&key_for(cam2, None), policy));

        // Reset after redraw, then teleport (> 1.5m) -> immediate cut redraw on frame 1!
        let mut state = ReflectionCacheState::from_key(&key_for(cam2, None));
        let teleport = test_camera(Vec3::new(5.0, -2.0, 5.0), Vec3::ZERO);
        assert!(!state.should_reuse(&key_for(teleport, None), policy));
    }

    #[test]
    fn a_reflection_of_another_scene_is_never_reused() {
        let cam = test_camera(Vec3::new(0.0, -2.0, 5.0), Vec3::ZERO);
        let key = key_for(cam, Some(42));
        let other = ReflectionKey { scene: 2, ..key };
        let still = Some((0.05, 0.01));
        for (motion_threshold, redraw_interval) in [(None, 4), (still, 1), (still, 4)] {
            let policy = ReflectionCachePolicy {
                motion_threshold,
                redraw_interval,
            };
            let mut state = ReflectionCacheState::from_key(&key);
            assert!(!state.should_reuse(&other, policy), "{policy:?}");
            assert!(state.should_reuse(&key, policy), "{policy:?}");
        }
    }

    fn sig_default(scene: &Scene, hook_values: Option<&ColorHookValues>) -> u64 {
        scene_reflection_signature(
            scene,
            scene.graph().world_matrices_slice(),
            glam::DVec3::ZERO,
            hook_values,
        )
    }

    #[test]
    fn scene_signature_ignores_time_but_detects_mesh_motion() {
        let mut scene = Scene::new();
        let box_node = scene.add(
            Mesh::new(BoxGeometry::new(1.0, 1.0, 1.0), StandardMaterial::default())
                .with_transform(Transform::from_xyz(0.0, 1.0, 0.0)),
        );
        let sig0 = sig_default(&scene, None);
        scene.time = 12.5;
        assert_eq!(sig_default(&scene, None), sig0);

        if let Some(t) = scene.transform_mut(box_node) {
            t.position = Vec3::new(1.0, 1.0, 0.0);
        }
        assert_ne!(sig_default(&scene, None), sig0);
    }
    #[test]
    fn scene_signature_sees_the_values_a_hook_reads_and_the_clear_colour() {
        let mut scene = Scene::new();
        let signature =
            |values: Option<ColorHookValues>| sig_default(&Scene::new(), values.as_ref());
        let values = [
            None,
            Some(ColorHookValues::EMPTY),
            Some(ColorHookValues::new([[0.0; 4]])),
            Some(ColorHookValues::new([[0.0; 4]; 2])),
            Some(ColorHookValues::new([[0.0, 0.0, 0.0, 1.0]])),
        ];
        for (i, a) in values.iter().enumerate() {
            for (j, b) in values.iter().enumerate() {
                assert_eq!(signature(*a) == signature(*b), i == j, "{a:?} and {b:?}");
            }
        }
        let plain = sig_default(&scene, None);
        scene.set_color_hook_values(Some(ColorHookValues::EMPTY));
        assert_eq!(sig_default(&scene, None), plain, "no hook");
        scene.set_clear_color(Some([0.0; 3]));
        assert_ne!(sig_default(&scene, None), plain);
    }
}
