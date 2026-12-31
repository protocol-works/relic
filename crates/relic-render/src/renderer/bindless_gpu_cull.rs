//! [`Renderer`] integration for [`crate::GpuDrivenBindlessCuller`]: retains multi-material,
//! multi-LOD [`relic_core::InstancedMesh`] and [`relic_core::BatchedMesh`] props on the GPU and
//! coordinates GPU-driven indirect draw preparation into [`crate::BindlessMeshPass`].

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use glam::{Mat4, Quat, Vec3};
use relic_core::{Aabb, Camera, Geometry, MeshData, Scene, StandardMaterial, transform_aabb};

use super::bindless_opaque::BindlessOpaqueState;
use super::draw::is_node_outlined;
use super::geo_key::GeoKey;
use super::instanced::{InstancedCaster, Part};
use super::scratch::Bounds;
use super::shadow_cache::DeterministicHasher;
use super::{
    EVICT_AFTER_FRAMES, FastHashMap, Renderer, is_solid_opaque, mesh_pipeline_key,
    mesh_shading_profile,
};
use crate::bindless::{
    BindlessDrawInstance, BindlessLitPipelines, BindlessMeshId, GpuCullBounds,
    GpuDrivenBindlessConfig, GpuDrivenBindlessCuller, GpuDrivenBindlessStats,
    MAX_BINDLESS_LOD_LEVELS,
};
#[cfg(feature = "compute")]
use crate::compute::HiZPyramid;
#[cfg(feature = "compute")]
use crate::context::CameraBinding;
use crate::context::RenderError;
use crate::mesh::{InstanceData, MeshShadingProfile};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct AuthoredGeoMeshKey {
    discriminant: u8,
    bits: [u32; 5],
}

impl AuthoredGeoMeshKey {
    fn of(geometry: &Geometry) -> Self {
        match geometry {
            Geometry::Box(s) => Self {
                discriminant: 0,
                bits: [s.x.to_bits(), s.y.to_bits(), s.z.to_bits(), 0, 0],
            },
            Geometry::Sphere { radius, segments } => Self {
                discriminant: 1,
                bits: [radius.to_bits(), *segments, 0, 0, 0],
            },
            Geometry::Plane(e) => Self {
                discriminant: 2,
                bits: [e.x.to_bits(), e.y.to_bits(), 0, 0, 0],
            },
            Geometry::Cylinder {
                radius_top,
                radius_bottom,
                height,
                radial_segments,
                open_ended,
            } => Self {
                discriminant: 3,
                bits: [
                    radius_top.to_bits(),
                    radius_bottom.to_bits(),
                    height.to_bits(),
                    *radial_segments,
                    u32::from(*open_ended),
                ],
            },
            Geometry::Cone {
                radius,
                height,
                radial_segments,
                open_ended,
            } => Self {
                discriminant: 4,
                bits: [
                    radius.to_bits(),
                    height.to_bits(),
                    *radial_segments,
                    u32::from(*open_ended),
                    0,
                ],
            },
            Geometry::Torus {
                radius,
                tube,
                radial_segments,
                tubular_segments,
            } => Self {
                discriminant: 5,
                bits: [
                    radius.to_bits(),
                    tube.to_bits(),
                    *radial_segments,
                    *tubular_segments,
                    0,
                ],
            },
            Geometry::Capsule {
                radius,
                length,
                cap_segments,
                radial_segments,
            } => Self {
                discriminant: 6,
                bits: [
                    radius.to_bits(),
                    length.to_bits(),
                    *cap_segments,
                    *radial_segments,
                    0,
                ],
            },
            Geometry::Custom(mesh) => {
                let ptr = Arc::as_ptr(mesh) as usize as u64;
                Self {
                    discriminant: 7,
                    bits: [ptr as u32, (ptr >> 32) as u32, 0, 0, 0],
                }
            }
        }
    }
}

#[derive(Debug)]
struct RetainedBindlessPart {
    version: u64,
    world: Mat4,
    material: StandardMaterial,
    receive_shadow: bool,
    frustum_culled: bool,
    bevel_bits: u32,
    lod_geo_keys: Vec<AuthoredGeoMeshKey>,
    texture_slot: u32,
    emissive_uses_albedo: bool,
    instances: Vec<BindlessDrawInstance>,
    bounds: Vec<GpuCullBounds>,
    tri_count_lod0: u64,
    content_gen: u64,
    last_used: u64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ActiveBindlessPartRef {
    pub(super) key: GeoKey,
    pub(super) texture_slot: u32,
}

#[derive(Debug, Default)]
pub(super) struct BindlessGpuDrivenState {
    config: GpuDrivenBindlessConfig,
    frozen_camera_override: Option<Camera>,
    pub(super) culler: Option<GpuDrivenBindlessCuller>,
    authored_meshes: FastHashMap<AuthoredGeoMeshKey, (BindlessMeshId, u64)>,
    parts: FastHashMap<GeoKey, RetainedBindlessPart>,
    active_parts: Vec<ActiveBindlessPartRef>,
    assembled_instances: Vec<BindlessDrawInstance>,
    assembled_bounds: Vec<GpuCullBounds>,
    uploaded_sig: u64,
    next_gen: u64,
    pub(super) gpu_driven_this_view: bool,
    pub(super) needs_compute_encode: bool,
    #[cfg(feature = "compute")]
    pub(super) hiz: Option<HiZPyramid>,
    #[cfg(feature = "compute")]
    pub(super) frozen_hiz_key: Option<(Camera, u32, u32)>,
    #[cfg(feature = "compute")]
    pub(super) frozen_depth_camera: Option<(CameraBinding, wgpu::BindGroup)>,
}

impl BindlessGpuDrivenState {
    #[inline]
    pub(super) const fn config(&self) -> GpuDrivenBindlessConfig {
        self.config
    }

    pub(super) fn set_config(&mut self, config: GpuDrivenBindlessConfig) {
        let sanitized = config.with_lod_distances(config.lod_distances);
        if !sanitized.freeze_cull_camera {
            self.frozen_camera_override = None;
            #[cfg(feature = "compute")]
            {
                self.frozen_hiz_key = None;
            }
        }
        self.config = sanitized;
        if let Some(culler) = &mut self.culler {
            culler.set_config(sanitized);
        }
    }

    pub(super) fn set_frozen_camera(&mut self, camera: Option<Camera>) {
        if self.frozen_camera_override != camera {
            self.frozen_camera_override = camera;
            #[cfg(feature = "compute")]
            if let Some(cam) = camera
                && self.frozen_hiz_key.is_some_and(|(prev, _, _)| prev != cam)
            {
                self.frozen_hiz_key = None;
            }
        }
        if let Some(culler) = &mut self.culler {
            culler.set_frozen_cull_camera(camera);
        }
    }

    #[inline]
    pub(super) fn frozen_camera(&self) -> Option<&Camera> {
        self.culler
            .as_ref()
            .and_then(GpuDrivenBindlessCuller::frozen_cull_camera)
            .or_else(|| {
                self.config
                    .freeze_cull_camera
                    .then_some(self.frozen_camera_override.as_ref())
                    .flatten()
            })
    }

    #[cfg(feature = "compute")]
    #[inline]
    pub(super) fn resolve_cull_camera_or(&mut self, render_camera: &Camera) -> Camera {
        self.culler
            .as_mut()
            .map_or(*render_camera, |c| c.resolve_cull_camera(render_camera))
    }

    #[inline]
    pub(super) fn last_stats(&self) -> GpuDrivenBindlessStats {
        self.culler.as_ref().map_or_else(
            GpuDrivenBindlessStats::default,
            GpuDrivenBindlessCuller::last_stats,
        )
    }

    pub(super) fn read_stats(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<GpuDrivenBindlessStats, RenderError> {
        let Some(culler) = &mut self.culler else {
            return Ok(GpuDrivenBindlessStats::default());
        };
        culler.read_stats(device, queue)
    }

    pub(super) fn begin_view(&mut self) {
        self.active_parts.clear();
        self.gpu_driven_this_view = false;
        self.needs_compute_encode = false;
    }

    pub(super) fn clear_atlas_caches(&mut self) {
        self.authored_meshes.clear();
        self.parts.clear();
        self.uploaded_sig = 0;
    }

    pub(super) fn evict_stale(&mut self, frame: u64, _scene_live: u64) {
        let fresh = |last_used: u64| last_used.saturating_add(EVICT_AFTER_FRAMES) >= frame;
        let before = self.parts.len();
        self.parts.retain(|_, p| fresh(p.last_used));
        if self.parts.len() != before {
            self.uploaded_sig = 0;
        }
    }

    #[inline]
    pub(super) fn has_active_parts(&self) -> bool {
        !self.active_parts.is_empty()
    }

    pub(super) fn ensure_culler(&mut self, device: &wgpu::Device) -> &mut GpuDrivenBindlessCuller {
        let cfg = self.config;
        let frozen = self.frozen_camera_override;
        let culler = self
            .culler
            .get_or_insert_with(|| GpuDrivenBindlessCuller::with_config(device, cfg));
        culler.set_config(cfg);
        if frozen.is_some() {
            culler.set_frozen_cull_camera(frozen);
        }
        culler
    }
}

fn ensure_authored_mesh_id(
    authored_meshes: &mut FastHashMap<AuthoredGeoMeshKey, (BindlessMeshId, u64)>,
    batch: &mut crate::bindless::BindlessDrawBatch,
    geometry: &Geometry,
) -> Option<(BindlessMeshId, u64)> {
    let key = AuthoredGeoMeshKey::of(geometry);
    if let Some(&cached) = authored_meshes.get(&key) {
        return Some(cached);
    }
    let mesh_data: Arc<MeshData> = match geometry {
        Geometry::Custom(m) => Arc::clone(m),
        other => Arc::new(other.to_mesh_data()),
    };
    let tri_count = (mesh_data.indices.len() / 3) as u64;
    let id = batch.add_mesh(&mesh_data)?;
    authored_meshes.insert(key, (id, tri_count));
    Some((id, tri_count))
}

impl Renderer {
    /// Configures GPU-driven frustum, `HiZPyramid` max-depth occlusion, LOD distance
    /// thresholds, and cull-camera freezing for the opt-in `bindless_opaque` multi-draw indirect
    /// pipeline.
    #[inline]
    #[must_use]
    pub fn with_gpu_driven_bindless_config(mut self, config: GpuDrivenBindlessConfig) -> Self {
        self.set_gpu_driven_bindless_config(config);
        self
    }

    /// Updates the [`GpuDrivenBindlessConfig`] driving [`Self::with_bindless_opaque`].
    pub fn set_gpu_driven_bindless_config(&mut self, config: GpuDrivenBindlessConfig) {
        self.bindless_opaque.gpu_driven.set_config(config);
    }

    /// Active [`GpuDrivenBindlessConfig`] on this renderer.
    #[inline]
    pub fn gpu_driven_bindless_config(&self) -> GpuDrivenBindlessConfig {
        self.bindless_opaque.gpu_driven.config()
    }

    /// Explicitly sets (or clears) the frozen cull camera used when
    /// [`GpuDrivenBindlessConfig::freeze_cull_camera`] is `true`.
    pub fn set_bindless_frozen_cull_camera(&mut self, camera: Option<Camera>) {
        self.bindless_opaque.gpu_driven.set_frozen_camera(camera);
    }

    /// Active frozen cull camera when [`GpuDrivenBindlessConfig::freeze_cull_camera`] is `true`.
    #[inline]
    pub fn bindless_frozen_cull_camera(&self) -> Option<&Camera> {
        self.bindless_opaque.gpu_driven.frozen_camera()
    }

    /// Most recent cached [`GpuDrivenBindlessStats`] without performing a GPU buffer readback.
    #[inline]
    pub fn last_bindless_cull_stats(&self) -> GpuDrivenBindlessStats {
        self.bindless_opaque.gpu_driven.last_stats()
    }

    /// Reads back the exact GPU-computed [`GpuDrivenBindlessStats`] from the most recent
    /// GPU-driven bindless compute pass (intended for GPU tests, benchmarks, and diagnostics).
    pub fn read_bindless_cull_stats(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<GpuDrivenBindlessStats, RenderError> {
        self.bindless_opaque.gpu_driven.read_stats(device, queue)
    }

    pub(super) fn try_collect_bindless_instanced_part(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        scene: &Scene,
        part: &Part<'_>,
        world: Mat4,
        has_outlines: bool,
        casters: &mut Vec<InstancedCaster>,
        (caster_bounds, plane_bounds): (&mut Bounds, &mut Bounds),
    ) -> bool {
        if !self.bindless_opaque_active()
            || self.offscreen.pass.is_some()
            || self.multiview_mask.is_some()
            || self.motion.is_enabled()
        {
            return false;
        }
        let material = part.material;
        if material.is_transparent() || material.is_transmissive() || material.double_sided {
            return false;
        }
        let frame = self.frame;
        let tex = self.resolve_material_textures(device, queue, scene, material, frame);
        let pipeline = mesh_pipeline_key(material);
        let profile = mesh_shading_profile(material, pipeline, tex);
        if !is_solid_opaque(material, pipeline, 0.0)
            || pipeline.surface_detail
            || !matches!(
                profile,
                MeshShadingProfile::LeanTextured | MeshShadingProfile::Unlit
            )
        {
            return false;
        }
        if (has_outlines && is_node_outlined(scene, part.node))
            || self.offscreen.probe_env(&part.key).is_some()
        {
            return false;
        }
        let Some((albedo_key, emissive_uses_albedo)) = self.material_bgs.bindless_albedo_only(tex)
        else {
            return false;
        };
        let Some(gpu_tex) = self.textures.get(Some(albedo_key)) else {
            return false;
        };
        let sampler_cfg = (gpu_tex.wrap(), gpu_tex.filter(), gpu_tex.anisotropy());
        let gpu_tex_view = gpu_tex.view().clone();

        if part.cast_shadow {
            let (shadow_bid, world_aabb) = self.sync_instanced(device, queue, part, world, frame);
            match world_aabb {
                Some(aabb) if matches!(part.instances.geometry, Geometry::Plane(_)) => {
                    plane_bounds.add_aabb(aabb);
                }
                Some(aabb) => caster_bounds.add_aabb(aabb),
                None => {}
            }
            casters.push(InstancedCaster::new(part.node, shadow_bid, part.key, None));
        }

        let formats = self.formats;
        if self
            .bindless_opaque
            .ensure_gpu(device, queue, formats)
            .is_none()
        {
            return false;
        }

        let BindlessOpaqueState {
            gpu: Some(gpu),
            tex_slots,
            slot_keys,
            gpu_driven,
            ..
        } = &mut self.bindless_opaque
        else {
            return false;
        };

        if gpu.table.occupied_count() == 0 {
            gpu.table
                .set_sampler_config(device, sampler_cfg.0, sampler_cfg.1, sampler_cfg.2);
        } else if gpu.table.sampler_config() != sampler_cfg {
            return false;
        }

        let Some(texture_slot) = BindlessOpaqueState::alloc_or_update_texture_slot(
            &mut gpu.table,
            tex_slots,
            slot_keys,
            albedo_key,
            &gpu_tex_view,
            frame,
        ) else {
            return false;
        };

        let lod_count = part
            .instanced_lod
            .map_or(1, |m| m.lod_tier_count().clamp(1, MAX_BINDLESS_LOD_LEVELS));
        let mut lod_geo_keys = Vec::with_capacity(lod_count);
        for tier in 0..lod_count {
            let geo = match part.instanced_lod {
                Some(m) => m.lod_geometry(tier),
                None => part.instances.geometry,
            };
            lod_geo_keys.push(AuthoredGeoMeshKey::of(geo));
        }

        let is_box = matches!(part.instances.geometry, Geometry::Box(_));
        let bevel = if is_box {
            scene.box_bevel.max(0.0)
        } else {
            0.0
        };
        let bevel_bits = bevel.to_bits();

        let needs_rebuild = match gpu_driven.parts.get(&part.key) {
            Some(cached) => {
                cached.version != part.instances.version
                    || cached.world != world
                    || cached.material != *material
                    || cached.receive_shadow != part.receive_shadow
                    || cached.frustum_culled != part.frustum_culled
                    || cached.bevel_bits != bevel_bits
                    || cached.emissive_uses_albedo != emissive_uses_albedo
                    || cached.lod_geo_keys != lod_geo_keys
            }
            None => true,
        };

        if needs_rebuild {
            let mut lod_meshes = Vec::with_capacity(lod_count);
            let mut tri_count_lod0 = 0_u64;
            for tier in 0..lod_count {
                let geo = match part.instanced_lod {
                    Some(m) => m.lod_geometry(tier),
                    None => part.instances.geometry,
                };
                let Some((mid, tris)) =
                    ensure_authored_mesh_id(&mut gpu_driven.authored_meshes, &mut gpu.batch, geo)
                else {
                    return false;
                };
                if tier == 0 {
                    tri_count_lod0 = tris;
                }
                lod_meshes.push(mid);
            }

            let local_aabb = part
                .instances
                .geometry
                .local_aabb()
                .unwrap_or_else(|| Aabb::new(Vec3::splat(-0.5), Vec3::splat(0.5)));
            let template = InstanceData::for_material(
                material,
                part.receive_shadow,
                Vec3::ZERO,
                (Vec3::ONE, Vec3::ONE),
                Quat::IDENTITY,
            );
            let count = part.instances.count();
            let mut instances = Vec::with_capacity(count);
            let mut bounds = Vec::with_capacity(count);
            for (idx, &local_m) in part.instances.matrices.iter().enumerate() {
                let m = world * local_m;
                let (scale, rot, pos) = m.to_scale_rotation_translation();
                let valid = scale.is_finite() && pos.is_finite() && scale.length_squared() > 0.0;
                let clean_rot = if rot.is_finite() { rot } else { Quat::IDENTITY };
                let tint = part
                    .instances
                    .colors
                    .and_then(|c| c.get(idx))
                    .copied()
                    .unwrap_or([1.0; 3]);
                let mut pbr_inst = template;
                pbr_inst.pos_emissive[..3].copy_from_slice(&pos.to_array());
                pbr_inst.scale_fog[..3].copy_from_slice(&scale.to_array());
                pbr_inst.rotation = clean_rot.to_array();
                for (ch, out) in pbr_inst.color_metallic[..3].iter_mut().enumerate() {
                    *out = material.color[ch] * tint[ch];
                }
                instances.push(BindlessDrawInstance::from_pbr_instance(
                    &pbr_inst,
                    texture_slot,
                    emissive_uses_albedo,
                    bevel,
                ));
                let b = if valid {
                    let world_box = transform_aabb(local_aabb, m);
                    GpuCullBounds::from_aabb(world_box, &lod_meshes, texture_slot, idx as u32)
                        .with_frustum_culled(part.frustum_culled)
                } else {
                    GpuCullBounds::default()
                };
                bounds.push(b);
            }

            gpu_driven.next_gen = gpu_driven.next_gen.wrapping_add(1).max(1);
            let content_gen = gpu_driven.next_gen;
            gpu_driven.parts.insert(
                part.key,
                RetainedBindlessPart {
                    version: part.instances.version,
                    world,
                    material: *material,
                    receive_shadow: part.receive_shadow,
                    frustum_culled: part.frustum_culled,
                    bevel_bits,
                    lod_geo_keys,
                    texture_slot,
                    emissive_uses_albedo,
                    instances,
                    bounds,
                    tri_count_lod0,
                    content_gen,
                    last_used: frame,
                },
            );
        } else if let Some(cached) = gpu_driven.parts.get_mut(&part.key) {
            cached.last_used = frame;
            cached.texture_slot = texture_slot;
        }

        self.stats.instances = self
            .stats
            .instances
            .saturating_add(part.instances.count() as u32);
        gpu_driven.active_parts.push(ActiveBindlessPartRef {
            key: part.key,
            texture_slot,
        });
        true
    }
}

impl BindlessOpaqueState {
    #[cfg(feature = "compute")]
    #[inline]
    pub(super) const fn is_gpu_driven_this_view(&self) -> bool {
        self.gpu_driven.gpu_driven_this_view
    }

    #[cfg(feature = "compute")]
    #[inline]
    pub(super) const fn needs_gpu_cull_encode(&self) -> bool {
        self.gpu_driven.needs_compute_encode
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "prepares retained GPU-driven bindless instances alongside any collapsed direct opaque draws"
    )]
    pub(super) fn finish_gpu_driven_prepare(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        camera: &Camera,
        formats: crate::context::TargetFormats,
        depth_prepass: bool,
        has_encoder: bool,
        extra_instances: &[BindlessDrawInstance],
        extra_bounds: &[GpuCullBounds],
        extra_draws: u32,
        extra_tris: u64,
        resources: &crate::mesh::SharedMeshResources,
    ) {
        let Some(gpu) = &mut self.gpu else {
            return;
        };
        let queue = uploader.queue();

        let mut h = DeterministicHasher::default();
        h.mix_u64(self.gpu_driven.active_parts.len() as u64);
        let mut part_draws = 0_u32;
        let mut part_tris = 0_u64;
        let mut total_inst = extra_instances.len();
        for active in &self.gpu_driven.active_parts {
            active.key.hash(&mut h);
            h.mix_u64(u64::from(active.texture_slot));
            if let Some(p) = self.gpu_driven.parts.get(&active.key) {
                h.mix_u64(p.content_gen);
                part_draws = part_draws.saturating_add(1);
                part_tris = part_tris.saturating_add(p.tri_count_lod0 * (p.instances.len() as u64));
                total_inst = total_inst.saturating_add(p.instances.len());
            }
        }
        h.mix_u64(extra_instances.len() as u64);
        for b in extra_bounds {
            h.write(bytemuck::bytes_of(b));
        }
        for inst in extra_instances {
            h.write(bytemuck::bytes_of(inst));
        }
        let sig = h.finish().max(1);
        if total_inst == 0 {
            return;
        }

        let _ = gpu.table.prepare(device);
        if gpu
            .lit_pipelines
            .as_ref()
            .is_none_or(|p| !p.matches(resources, formats, &gpu.table))
        {
            gpu.lit_pipelines = Some(BindlessLitPipelines::new(
                device, resources, formats, &gpu.table,
            ));
        }
        if let Some(pipes) = &gpu.lit_pipelines {
            if depth_prepass {
                let _ = pipes.depth_pipeline(device, resources, false);
            }
            let _ = pipes.color_pipeline(device, depth_prepass, false);
            if depth_prepass {
                let _ = pipes.color_pipeline(device, false, false);
            }
        }

        if self.gpu_driven.uploaded_sig != sig {
            self.gpu_driven.assembled_instances.clear();
            self.gpu_driven.assembled_bounds.clear();
            self.gpu_driven.assembled_instances.reserve(total_inst);
            self.gpu_driven.assembled_bounds.reserve(total_inst);

            for active in &self.gpu_driven.active_parts {
                let Some(p) = self.gpu_driven.parts.get(&active.key) else {
                    continue;
                };
                let base_idx = self.gpu_driven.assembled_instances.len() as u32;
                self.gpu_driven
                    .assembled_instances
                    .extend_from_slice(&p.instances);
                self.gpu_driven
                    .assembled_bounds
                    .extend(p.bounds.iter().copied().map(|mut b| {
                        b.slot_meta[0] = active.texture_slot;
                        b.slot_meta[2] = base_idx.saturating_add(b.slot_meta[2]);
                        b
                    }));
            }
            if !extra_instances.is_empty() {
                let base_idx = self.gpu_driven.assembled_instances.len() as u32;
                self.gpu_driven
                    .assembled_instances
                    .extend_from_slice(extra_instances);
                self.gpu_driven
                    .assembled_bounds
                    .extend(extra_bounds.iter().copied().map(|mut b| {
                        b.slot_meta[2] = base_idx.saturating_add(b.slot_meta[2]);
                        b
                    }));
            }

            let inst_bytes = (self.gpu_driven.assembled_instances.len()
                * std::mem::size_of::<BindlessDrawInstance>()) as u64;
            let bound_bytes = (self.gpu_driven.assembled_bounds.len()
                * std::mem::size_of::<GpuCullBounds>()) as u64;
            self.written_bytes = self
                .written_bytes
                .saturating_add(inst_bytes)
                .saturating_add(bound_bytes);

            let _ = self.gpu_driven.ensure_culler(device);
            if let Some(culler) = &mut self.gpu_driven.culler {
                culler.set_instances(
                    device,
                    queue,
                    &self.gpu_driven.assembled_instances,
                    &self.gpu_driven.assembled_bounds,
                );
            }
            self.gpu_driven.uploaded_sig = sig;
        } else {
            let _ = self.gpu_driven.ensure_culler(device);
        }

        let can_gpu_cull = has_encoder
            && depth_prepass
            && self
                .gpu_driven
                .culler
                .as_ref()
                .is_some_and(GpuDrivenBindlessCuller::is_gpu_compute);

        self.collapsed_draws = part_draws.saturating_add(extra_draws);
        self.collapsed_triangles = part_tris.saturating_add(extra_tris);
        self.active_double_sided = false;
        self.gpu_driven.gpu_driven_this_view = true;

        if can_gpu_cull {
            #[cfg(feature = "compute")]
            {
                let geo_bytes = gpu.pass.ensure_gpu_driven_targets(
                    device,
                    queue,
                    &gpu.batch,
                    total_inst,
                    gpu.batch.mesh_count() as u32,
                );
                self.written_bytes = self.written_bytes.saturating_add(geo_bytes);
                self.active_this_view = gpu.pass.active_draw_count() > 0;
                self.gpu_driven.needs_compute_encode = self.active_this_view;
            }
        } else if let Some(culler) = &mut self.gpu_driven.culler {
            let _ = culler.cull_cpu_into_batch(camera, &mut gpu.batch);
            let bytes = gpu.pass.upload_batch_only(device, uploader, &gpu.batch);
            self.written_bytes = self.written_bytes.saturating_add(bytes);
            self.active_this_view = gpu.pass.active_draw_count() > 0;
            self.gpu_driven.needs_compute_encode = false;
        }
    }
}
