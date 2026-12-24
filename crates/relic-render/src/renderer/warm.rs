//! Non-blocking staged GPU scene pre-warming ([`WarmBudget`], [`WarmProgress`],
//! [`Renderer::warm_scene`]).
//!
//! Spreads texture uploads, geometry buffer creation, and render-pipeline compilation for an
//! upcoming [`Scene`] across multiple frames so cuts or seam crossings avoid single-frame GPU
//! hitches on WebGPU and native backends.

use std::collections::HashSet;
use std::sync::Arc;

use relic_core::{Geometry, Lightmap, NodeId, Scene, StandardMaterial, TextureId};

#[cfg(feature = "atmosphere")]
use super::atmosphere::{AtmosphereIblBaker, AtmosphereSkyPass, AtmosphereState};
use super::geo_key::{GeoKey, base_mesh};
use super::pipeline_key::{
    is_coated_surface_material, is_lean_standard_material, is_lean_translucent_material,
    is_lean_transmissive_material, is_solid_opaque, is_unlit_material, mesh_pipeline_key,
    shader_pipeline_key,
};
use super::{Cached, GeoBatch, Renderer};
use crate::mesh::{
    InstancedMeshPass, MeshColorMode, MeshPipelineKey, MeshShadingProfile, OpaqueColorMode,
    SharedMeshPipelines,
};
use crate::parallel_compile::run_parallel;
use crate::shadow::ShadowPass;

/// Per-frame work budget for staged GPU pre-warming via [`Renderer::warm_scene`].
///
/// Each limit caps how many new resources of that category are uploaded or compiled in a single
/// call. Already-resident resources are stamped as fresh for free without consuming budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WarmBudget {
    /// Maximum number of 2D textures uploaded to the GPU in one call (`0` skips texture uploads).
    pub max_textures: usize,
    /// Maximum number of geometry batches / meshes uploaded in one call (`0` skips mesh uploads).
    pub max_meshes: usize,
    /// Maximum number of render pipelines pre-compiled in one call (`0` skips pipeline compiles).
    pub max_pipelines: usize,
}

impl Default for WarmBudget {
    #[inline]
    fn default() -> Self {
        Self {
            max_textures: 4,
            max_meshes: 8,
            max_pipelines: 2,
        }
    }
}

impl WarmBudget {
    /// Creates a frame-friendly default budget (`4` textures, `8` meshes, `2` pipelines).
    #[inline]
    pub const fn new() -> Self {
        Self {
            max_textures: 4,
            max_meshes: 8,
            max_pipelines: 2,
        }
    }

    /// Creates an unbounded budget that warms the entire scene in a single call.
    #[inline]
    pub const fn unlimited() -> Self {
        Self {
            max_textures: usize::MAX,
            max_meshes: usize::MAX,
            max_pipelines: usize::MAX,
        }
    }

    /// Sets the per-call texture upload cap.
    #[inline]
    #[must_use]
    pub const fn with_max_textures(mut self, max_textures: usize) -> Self {
        self.max_textures = max_textures;
        self
    }

    /// Sets the per-call mesh/geometry batch upload cap.
    #[inline]
    #[must_use]
    pub const fn with_max_meshes(mut self, max_meshes: usize) -> Self {
        self.max_meshes = max_meshes;
        self
    }

    /// Sets the per-call pipeline pre-compilation cap.
    #[inline]
    #[must_use]
    pub const fn with_max_pipelines(mut self, max_pipelines: usize) -> Self {
        self.max_pipelines = max_pipelines;
        self
    }
}

/// Progress reported by one staged [`Renderer::warm_scene`] call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct WarmProgress {
    /// Number of 2D textures uploaded during this call.
    pub uploaded_textures: usize,
    /// Number of geometry batches / meshes uploaded during this call.
    pub uploaded_meshes: usize,
    /// Number of render pipelines compiled during this call.
    pub compiled_pipelines: usize,
    /// Total remaining un-warmed textures, meshes, and pipelines for this scene. A mesh whose
    /// place is taken by one in use is not counted: see [`Renderer::warm_scene`].
    pub remaining: usize,
    /// `true` once every texture, mesh, and pipeline that can be made ready ahead of the scene is
    /// resident on the GPU (`remaining == 0`).
    pub complete: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum TexWarmKind {
    Standard,
    Normal,
    LinearData,
}

enum WarmPipelineTask {
    Depth(bool),
    Mesh(MeshPipelineKey, MeshColorMode),
    Points(crate::points::PointsPipelineKey),
    Sprites,
    Lines {
        has_fog: bool,
        has_probe: bool,
        variants: Vec<(crate::line::LineBlend, bool)>,
    },
    Skybox,
    #[cfg(feature = "water")]
    Water,
    #[cfg(feature = "water-ripples")]
    WaterRippleSim,
    ShadowPass,
    #[cfg(feature = "atmosphere")]
    AtmosphereSky,
    #[cfg(feature = "atmosphere")]
    AtmosphereIblBaker,
    #[cfg(feature = "xr")]
    HiddenAreaMask,
    #[cfg(feature = "xr")]
    SpaceWarpMultiviewStatic,
    #[cfg(feature = "xr")]
    SpaceWarpMultiviewDynamic,
    #[cfg(feature = "xr")]
    SpaceWarpMultiviewSky,
}

enum WarmPipelineResult {
    None,
    Sprites(Box<crate::sprite::SpritePass>),
    Lines(Box<crate::line::LinePass>),
    Skybox(Box<crate::ibl::SkyboxPass>),
    #[cfg(feature = "water")]
    Water(Box<crate::water::WaterPass>),
    #[cfg(feature = "water-ripples")]
    WaterRippleSim(crate::water::ripples::WaterRippleSimPass),
    ShadowPass(Box<ShadowPass>),
    #[cfg(feature = "atmosphere")]
    AtmosphereSky(AtmosphereSkyPass),
    #[cfg(feature = "atmosphere")]
    AtmosphereIblBaker(AtmosphereIblBaker),
    #[cfg(feature = "xr")]
    HiddenAreaMask(Box<crate::xr::HiddenMaskPipeline>),
    #[cfg(feature = "xr")]
    SpaceWarpMultiviewStatic([wgpu::RenderPipeline; 2]),
    #[cfg(feature = "xr")]
    SpaceWarpMultiviewDynamic([wgpu::RenderPipeline; 2]),
    #[cfg(feature = "xr")]
    SpaceWarpMultiviewSky(wgpu::RenderPipeline),
}

struct WarmTracker {
    budget: WarmBudget,
    uploaded_textures: usize,
    uploaded_meshes: usize,
    compiled_pipelines: usize,
    pending_textures: HashSet<(u64, bool)>,
    pending_meshes: HashSet<GeoKey>,
    pending_skinned: HashSet<NodeId>,
    queued_slots: HashSet<usize>,
    queued_pipelines: Vec<WarmPipelineTask>,
    pending_pipelines: HashSet<usize>,
    pending_extra_pipelines: usize,
    multiview_gpu_cull: bool,
}

impl WarmTracker {
    fn new(budget: WarmBudget) -> Self {
        Self {
            budget,
            uploaded_textures: 0,
            uploaded_meshes: 0,
            compiled_pipelines: 0,
            pending_textures: HashSet::new(),
            pending_meshes: HashSet::new(),
            pending_skinned: HashSet::new(),
            queued_slots: HashSet::new(),
            queued_pipelines: Vec::new(),
            pending_pipelines: HashSet::new(),
            pending_extra_pipelines: 0,
            multiview_gpu_cull: false,
        }
    }

    fn finish(self) -> WarmProgress {
        let remaining = self.pending_textures.len()
            + self.pending_meshes.len()
            + self.pending_skinned.len()
            + self.pending_pipelines.len()
            + self.pending_extra_pipelines;
        WarmProgress {
            uploaded_textures: self.uploaded_textures,
            uploaded_meshes: self.uploaded_meshes,
            compiled_pipelines: self.compiled_pipelines,
            remaining,
            complete: remaining == 0,
        }
    }
}

pub(super) fn scene_has_shadow_casters(scene: &Scene) -> bool {
    std::iter::once(&scene.directional_light)
        .chain(scene.extra_directional_lights())
        .any(|l| l.intensity > 0.0 && l.cast_shadow)
        || scene
            .spot_lights()
            .iter()
            .any(|l| l.intensity > 0.0 && l.cast_shadow)
        || scene
            .point_lights()
            .iter()
            .any(|l| l.intensity > 0.0 && l.cast_shadow)
}

impl Renderer {
    /// Incrementally uploads textures, creates geometry batches, and pre-compiles render pipelines
    /// needed by `scene`, stopping each category once `budget` is reached.
    ///
    /// Already-resident resources are stamped with the current frame so idle eviction will not
    /// drop them while warming spans multiple frames, and do not consume `budget`. Call this once
    /// per frame until [`WarmProgress::complete`] is `true` to stream an upcoming scene onto the
    /// GPU without a single-frame hitch.
    ///
    /// Instanced, batched, morphed, probed, and skinned GPU mesh caches are scoped by
    /// `(scene.id(), NodeId)`, so multiple pre-warmed resident scenes coexist simultaneously
    /// without colliding or ping-pong evicting each other's geometry buffers across recycled node
    /// indices.
    ///
    /// On native backends (`Metal`, `Vulkan`, `DX12`), multiple missing render pipelines within
    /// `budget` are compiled concurrently via [`std::thread::scope`]; on `wasm32`, compilation
    /// runs sequentially on the calling thread.
    ///
    /// With a colour hook ([`Self::set_color_hook`]) this also compiles the vertex-animated
    /// meshes, ribbons, wide lines, decals, mirrors, terrain, grass and dust that `scene` has, on
    /// the calling thread. The hook decides that and not [`Scene::color_hook`], so values may come
    /// and go later at no cost. Passes that you own compile in their own `set_color_hook`.
    pub fn warm_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        budget: WarmBudget,
    ) -> WarmProgress {
        self.warm_scene_inner(device, queue, scene, budget, true)
    }

    pub(crate) fn warm_scene_inner(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        budget: WarmBudget,
        parallel: bool,
    ) -> WarmProgress {
        let frame = self.frame;
        let scene_id = scene.id();
        let mut tracker = WarmTracker::new(budget);
        #[cfg(all(feature = "compute", feature = "xr"))]
        if self.multiview_mask.is_some() && self.depth_prepass && self.gpu_cull.is_enabled() {
            let cfg = self.gpu_cull.config;
            let has_gpu_work = !scene.instanced_meshes().is_empty()
                || !scene.batched_meshes().is_empty()
                || (cfg.cull_opaque_batches
                    && (scene.meshes().len() as u32 >= cfg.min_opaque_draws
                        || scene.meshes().len() as u32 >= cfg.min_auto_batch_instances));
            if has_gpu_work {
                tracker.multiview_gpu_cull = true;
                self.warm_multiview_gpu_cull(device);
            }
        }

        // 1. Regular meshes (textures, geometry batches, pipelines).
        let direct_shader = !self.hdr_output && self.direct_exposure_configured;
        let mut any_lit_standard = false;
        let mut any_surface_detail = false;
        let mut any_alpha_to_coverage = false;
        let mut observe_material = |mat: &StandardMaterial| {
            if !is_unlit_material(mat) {
                any_lit_standard = true;
            }
            if mat.has_surface_detail() {
                any_surface_detail = true;
            }
            if mat.uses_alpha_to_coverage() {
                any_alpha_to_coverage = true;
            }
        };
        let mut pending_custom_shaders: HashSet<(u64, bool, MeshPipelineKey)> = HashSet::new();
        for entry in scene.meshes() {
            if let Some(shader) = &entry.shader {
                for id in shader.textures.into_iter().flatten() {
                    self.warm_texture(
                        device,
                        queue,
                        scene,
                        id,
                        TexWarmKind::Standard,
                        frame,
                        &mut tracker,
                    );
                }
                let key = shader_pipeline_key(shader);
                let formats = self.formats;
                let multiview_mask = self.multiview_mask;
                if !entry.geometry.is_empty() {
                    let geo_key = GeoKey::of(&entry.geometry);
                    let next_id = &mut self.next_shader_mesh_id;
                    let shader_meshes = &mut self.shader_meshes;
                    let shader_pass = &mut self.shader_pass;
                    let pass = shader_pass.get_or_insert_with(|| {
                        crate::ShaderPass::with_hook(
                            device,
                            formats,
                            multiview_mask,
                            self.color_hook.as_ref(),
                        )
                    });
                    if let Some(cached) = shader_meshes.get_mut(&geo_key) {
                        cached.last_used = frame;
                        let (mesh_id, _, ref mesh_arc) = cached.value;
                        if !pass.has_mesh(mesh_id) {
                            if tracker.uploaded_meshes < tracker.budget.max_meshes {
                                pass.upload_mesh(device, mesh_id, mesh_arc);
                                tracker.uploaded_meshes += 1;
                                tracker.pending_meshes.remove(&geo_key);
                            } else {
                                tracker.pending_meshes.insert(geo_key);
                            }
                        }
                    } else if tracker.uploaded_meshes < tracker.budget.max_meshes {
                        let mesh_id = *next_id;
                        *next_id += 1;
                        let mesh_arc = base_mesh(&entry.geometry);
                        pass.upload_mesh(device, mesh_id, &mesh_arc);
                        shader_meshes.insert(geo_key, Cached::new((mesh_id, 0, mesh_arc), frame));
                        tracker.uploaded_meshes += 1;
                        tracker.pending_meshes.remove(&geo_key);
                    } else {
                        tracker.pending_meshes.insert(geo_key);
                    }
                }
                let pass = self.shader_pass.get_or_insert_with(|| {
                    crate::ShaderPass::with_hook(
                        device,
                        formats,
                        multiview_mask,
                        self.color_hook.as_ref(),
                    )
                });
                pass.ensure_formats_with_multiview(formats, multiview_mask);
                if !pass.touch_warm_pipeline(
                    &shader.wgsl,
                    shader.is_fragment_only,
                    key,
                    direct_shader,
                    frame,
                ) {
                    if tracker.compiled_pipelines < tracker.budget.max_pipelines {
                        pass.warm_pipeline(
                            device,
                            &shader.wgsl,
                            shader.is_fragment_only,
                            key,
                            direct_shader,
                            frame,
                        );
                        tracker.compiled_pipelines += 1;
                    } else {
                        let mut hasher = std::collections::hash_map::DefaultHasher::new();
                        std::hash::Hash::hash(&shader.wgsl, &mut hasher);
                        let h = std::hash::Hasher::finish(&hasher);
                        if pending_custom_shaders.insert((h, shader.is_fragment_only, key)) {
                            tracker.pending_extra_pipelines += 1;
                        }
                    }
                }
                continue;
            }
            if entry.material.wireframe {
                continue;
            }
            observe_material(&entry.material);
            self.warm_material_textures(
                device,
                queue,
                scene,
                &entry.material,
                entry.lightmap,
                frame,
                &mut tracker,
            );
            let key = GeoKey::of(&entry.geometry);
            self.warm_geometry_batch(device, key, &entry.geometry, None, frame, &mut tracker);
            self.warm_material_pipeline(&entry.material, entry.lightmap.is_some(), &mut tracker);
        }

        // 2. LODs (all level geometries + shared material).
        for lod in scene.lods() {
            if lod.material.wireframe {
                continue;
            }
            observe_material(&lod.material);
            self.warm_material_textures(
                device,
                queue,
                scene,
                &lod.material,
                None,
                frame,
                &mut tracker,
            );
            for level in &lod.levels {
                let key = GeoKey::of(&level.geometry);
                self.warm_geometry_batch(device, key, &level.geometry, None, frame, &mut tracker);
            }
            let profile = self.warm_material_pipeline(&lod.material, false, &mut tracker);
            if lod.cross_fade > 0.0 {
                self.warm_mesh_pipeline_mode(
                    mesh_pipeline_key(&lod.material),
                    MeshColorMode::new(OpaqueColorMode::Standard, profile),
                    &mut tracker,
                );
            }
        }

        // 3. Instanced meshes.
        for entry in scene.instanced_meshes() {
            let count = entry.mesh.matrices().len();
            if count == 0 || entry.mesh.material.wireframe {
                continue;
            }
            observe_material(&entry.mesh.material);
            self.warm_material_textures(
                device,
                queue,
                scene,
                &entry.mesh.material,
                None,
                frame,
                &mut tracker,
            );
            if entry.mesh.lod_levels().is_empty() {
                let key = GeoKey::Instanced(scene_id, entry.node);
                self.warm_geometry_batch(
                    device,
                    key,
                    entry.mesh.geometry(),
                    Some(count),
                    frame,
                    &mut tracker,
                );
            } else {
                for tier in 0..entry.mesh.lod_tier_count() {
                    let lod_key = GeoKey::InstancedLod(scene_id, entry.node, tier as u32);
                    self.warm_geometry_batch(
                        device,
                        lod_key,
                        entry.mesh.lod_geometry(tier),
                        Some(count.min(64)),
                        frame,
                        &mut tracker,
                    );
                }
            }
            self.warm_material_pipeline(&entry.mesh.material, false, &mut tracker);
        }

        // 4. Batched meshes.
        for entry in scene.batched_meshes() {
            let batch = &entry.mesh;
            if batch.material.wireframe {
                continue;
            }
            observe_material(&batch.material);
            self.warm_material_textures(
                device,
                queue,
                scene,
                &batch.material,
                None,
                frame,
                &mut tracker,
            );
            for g in 0..batch.geometry_count() as u32 {
                if let Some(part) = batch.part(g)
                    && !part.matrices().is_empty()
                {
                    let key = GeoKey::Batched(scene_id, entry.node, g);
                    self.warm_geometry_batch(
                        device,
                        key,
                        part.geometry(),
                        Some(part.matrices().len()),
                        frame,
                        &mut tracker,
                    );
                }
            }
            self.warm_material_pipeline(&batch.material, false, &mut tracker);
        }

        // 5. Skinned meshes.
        #[cfg(feature = "skinned")]
        let mut pending_skinned_pipes: HashSet<(
            relic_core::SkinningMode,
            MeshPipelineKey,
            crate::skinned::SkinnedFragmentProfile,
        )> = HashSet::new();
        #[cfg(feature = "skinned")]
        for entry in scene.skinned_meshes() {
            if entry.base_mesh.is_empty() || entry.material.wireframe {
                continue;
            }
            self.warm_material_textures(
                device,
                queue,
                scene,
                &entry.material,
                entry.lightmap,
                frame,
                &mut tracker,
            );
            if !self.skinned_meshes.touch_current(scene_id, entry, frame)
                && !self.skinned_meshes.used_in(scene_id, entry.node, frame)
            {
                if tracker.uploaded_meshes < tracker.budget.max_meshes {
                    let _ = self.ensure_skinned_mesh(device, queue, scene_id, entry, frame);
                    tracker.uploaded_meshes += 1;
                } else {
                    tracker.pending_skinned.insert(entry.node);
                }
            }
            let skin_key = mesh_pipeline_key(&entry.material);
            let skin_profile = crate::skinned::SkinnedFragmentProfile::from_standard_material(
                &entry.material,
                skin_key,
                self.formats.samples,
            );
            let formats = self.formats;
            let multiview_mask = self.multiview_mask;
            let shared = Arc::clone(self.mesh_shared.resources());
            let pass = self.skinned_pass.get_or_insert_with(|| {
                crate::SkinnedMeshPass::with_shared_resources_multiview(
                    device,
                    formats,
                    multiview_mask,
                    shared,
                )
            });
            pass.ensure_formats_with_multiview(formats, multiview_mask);
            if !pass.has_pipeline_for_mode(entry.skinning_mode, skin_key, skin_profile) {
                if tracker.compiled_pipelines < tracker.budget.max_pipelines {
                    pass.warm_pipeline_for_mode(entry.skinning_mode, skin_key, skin_profile);
                    tracker.compiled_pipelines += 1;
                } else if pending_skinned_pipes.insert((
                    entry.skinning_mode,
                    skin_key,
                    skin_profile,
                )) {
                    tracker.pending_extra_pipelines += 1;
                }
            }
        }

        // 6. Sprites, lines, point clouds, and water surfaces.
        for entry in scene.sprites() {
            if let Some(id) = entry.texture {
                self.warm_texture(
                    device,
                    queue,
                    scene,
                    id,
                    TexWarmKind::Standard,
                    frame,
                    &mut tracker,
                );
            }
        }
        if self.multiview_mask.is_none() && !scene.sprites().is_empty() && self.sprites.is_none() {
            if tracker.compiled_pipelines < tracker.budget.max_pipelines {
                tracker.queued_pipelines.push(WarmPipelineTask::Sprites);
                tracker.compiled_pipelines += 1;
            } else {
                tracker.pending_extra_pipelines += 1;
            }
        }
        if self.multiview_mask.is_none() && !scene.lines().is_empty() && self.lines.is_none() {
            if tracker.compiled_pipelines < tracker.budget.max_pipelines {
                let has_fog = scene.fog.is_some();
                let has_probe = scene.irradiance_volume.is_some();
                let mut variants = Vec::new();
                for entry in scene.lines() {
                    let blend = match entry.blend_mode {
                        relic_core::BlendMode::Alpha => crate::line::LineBlend::Alpha,
                        relic_core::BlendMode::Additive => crate::line::LineBlend::Additive,
                        relic_core::BlendMode::Opaque => crate::line::LineBlend::Opaque,
                    };
                    let pair = (blend, entry.depth_write);
                    if !variants.contains(&pair) {
                        variants.push(pair);
                    }
                }
                if variants.is_empty() {
                    variants.push((crate::line::LineBlend::Alpha, false));
                }
                tracker.queued_pipelines.push(WarmPipelineTask::Lines {
                    has_fog,
                    has_probe,
                    variants,
                });
                tracker.compiled_pipelines += 1;
            } else {
                tracker.pending_extra_pipelines += 1;
            }
        }
        if !scene.points().is_empty() {
            if !self
                .points
                .as_ref()
                .is_some_and(|p| p.matches_target(self.formats, self.multiview_mask))
            {
                self.points = Some(crate::PointsPass::new_with_multiview(
                    device,
                    self.formats,
                    1024,
                    self.multiview_mask,
                    self.color_hook.as_ref(),
                ));
                self.points_bgs.clear();
            }
            let has_volume = scene.irradiance_volume.is_some();
            let mut queued_points: HashSet<crate::points::PointsPipelineKey> = HashSet::new();
            let mut pending_points: HashSet<crate::points::PointsPipelineKey> = HashSet::new();
            for entry in scene.points() {
                if let Some(id) = entry.material.texture {
                    self.warm_texture(
                        device,
                        queue,
                        scene,
                        id,
                        TexWarmKind::Standard,
                        frame,
                        &mut tracker,
                    );
                    if let Some(tex) = scene.texture(id)
                        && self.textures.get(Some(tex.content_id())).is_some()
                    {
                        self.ensure_prim_bind_group(device, tex.content_id(), false, frame);
                    }
                }
                let mat = entry.material;
                let textured = mat.texture.and_then(|id| scene.texture(id)).is_some();
                let additive = mat.blend_mode == relic_core::BlendMode::Additive;
                let depth_write = mat.depth_write;
                let primary_probe = mat.probe_light && has_volume;
                let mut candidates = [(primary_probe, true), (!primary_probe, false)];
                if mat.probe_light && budget == WarmBudget::unlimited() {
                    candidates[1].1 = true;
                }
                if let Some(points_pass) = self.points.as_ref() {
                    for (probe, enabled) in candidates {
                        if !enabled {
                            continue;
                        }
                        let key = crate::points::PointsPipelineKey {
                            probe,
                            textured,
                            additive,
                            depth_write,
                        };
                        if !points_pass.has_pipeline(key) && !queued_points.contains(&key) {
                            if tracker.compiled_pipelines < tracker.budget.max_pipelines {
                                queued_points.insert(key);
                                tracker.queued_pipelines.push(WarmPipelineTask::Points(key));
                                tracker.compiled_pipelines += 1;
                            } else if pending_points.insert(key) {
                                tracker.pending_extra_pipelines += 1;
                            }
                        }
                    }
                }
            }
        }
        #[cfg(feature = "water")]
        if !scene.waters().is_empty() {
            self.offscreen.water.touch(frame);
            for entry in scene.waters() {
                if let Some(id) = entry.surface.normal_map {
                    self.warm_texture(
                        device,
                        queue,
                        scene,
                        id,
                        TexWarmKind::Standard,
                        frame,
                        &mut tracker,
                    );
                }
            }
            if !self.offscreen.water.has_ripples() {
                if tracker.uploaded_textures < tracker.budget.max_textures {
                    self.offscreen
                        .water
                        .ensure_ripples(device, queue, &self.textures);
                    tracker.uploaded_textures += 1;
                } else {
                    tracker.pending_textures.insert((u64::MAX, true));
                }
            }
            if !self
                .offscreen
                .water
                .is_pass_warm(self.formats, self.multiview_mask)
            {
                if tracker.compiled_pipelines < tracker.budget.max_pipelines {
                    tracker.queued_pipelines.push(WarmPipelineTask::Water);
                    tracker.compiled_pipelines += 1;
                } else {
                    tracker.pending_extra_pipelines += 1;
                }
            }
            #[cfg(feature = "water-ripples")]
            if scene.waters().iter().any(|w| w.surface.ripples_sim)
                && !self.offscreen.water.is_ripple_sim_warm()
            {
                if tracker.compiled_pipelines < tracker.budget.max_pipelines {
                    tracker
                        .queued_pipelines
                        .push(WarmPipelineTask::WaterRippleSim);
                    tracker.compiled_pipelines += 1;
                } else {
                    tracker.pending_extra_pipelines += 1;
                }
            }
        }

        // 7. HDRI IBL cache bake/keepalive, SkyboxPass, & procedural atmosphere pipelines.
        if let Some(cfg) = scene.environment() {
            let content_id = cfg.map.content_id();
            let already_baked = self
                .ibl_cache
                .get()
                .is_some_and(|cache| cache.get(content_id).is_some());
            if already_baked {
                if let Some(cache) = self.ibl_cache.get_mut() {
                    cache.touch(content_id, frame);
                }
            } else if tracker.uploaded_textures < tracker.budget.max_textures {
                let cache = self.ibl_cache_mut();
                let _ = cache.get_or_bake_stamped(
                    device,
                    queue,
                    content_id,
                    cfg.map.width(),
                    cfg.map.height(),
                    cfg.map.pixels(),
                    frame,
                );
                tracker.uploaded_textures += 1;
                tracker.pending_textures.remove(&(content_id, false));
            } else {
                tracker.pending_textures.insert((content_id, false));
            }
            if cfg.render_skybox
                && !self
                    .skybox
                    .as_ref()
                    .is_some_and(|s| s.matches_target(self.formats, self.multiview_mask))
            {
                if tracker.compiled_pipelines < tracker.budget.max_pipelines {
                    tracker.queued_pipelines.push(WarmPipelineTask::Skybox);
                    tracker.compiled_pipelines += 1;
                } else {
                    tracker.pending_extra_pipelines += 1;
                }
            }
        }
        #[cfg(feature = "atmosphere")]
        if let Some(ref atmo) = scene.atmosphere {
            self.atmosphere
                .touch_ibl(atmo, scene.directional_light.direction, frame);
            if !self
                .atmosphere
                .is_sky_warm(self.formats, self.multiview_mask)
            {
                if tracker.compiled_pipelines < tracker.budget.max_pipelines {
                    tracker
                        .queued_pipelines
                        .push(WarmPipelineTask::AtmosphereSky);
                    tracker.compiled_pipelines += 1;
                } else {
                    tracker.pending_extra_pipelines += 1;
                }
            }
            if !self.atmosphere.is_ibl_baker_warm() {
                if tracker.compiled_pipelines < tracker.budget.max_pipelines {
                    tracker
                        .queued_pipelines
                        .push(WarmPipelineTask::AtmosphereIblBaker);
                    tracker.compiled_pipelines += 1;
                } else {
                    tracker.pending_extra_pipelines += 1;
                }
            }
        }

        // 8. Shadow atlas pass pipelines when the scene has active shadow-casting lights.
        if self.shadow_pass.is_none() && scene_has_shadow_casters(scene) {
            if tracker.compiled_pipelines < tracker.budget.max_pipelines {
                tracker.queued_pipelines.push(WarmPipelineTask::ShadowPass);
                tracker.compiled_pipelines += 1;
            } else {
                tracker.pending_extra_pipelines += 1;
            }
        }

        // 8b. XR hidden-area visibility mask, multiview SpaceWarp (static + dynamic + sky), and
        // dynamic CoatedSurface material-transition pipelines (`node.set_wetness` / clearcoat).
        #[cfg(feature = "xr")]
        if self.hidden_area_mask.is_active() {
            self.hidden_area_mask.ensure_buffers_uploaded(device);
            if !self
                .hidden_area_mask
                .is_warm(self.formats, self.multiview_mask)
            {
                if tracker.compiled_pipelines < tracker.budget.max_pipelines {
                    tracker
                        .queued_pipelines
                        .push(WarmPipelineTask::HiddenAreaMask);
                    tracker.compiled_pipelines += 1;
                } else {
                    tracker.pending_extra_pipelines += 1;
                }
            }
        }
        #[cfg(feature = "xr")]
        let space_warp_layout =
            if budget == WarmBudget::unlimited() && self.multiview_mask.is_some() {
                let layout = self.space_warp.ensure_layout(device).clone();
                if !self.space_warp.has_multiview_static() {
                    tracker
                        .queued_pipelines
                        .push(WarmPipelineTask::SpaceWarpMultiviewStatic);
                    tracker.compiled_pipelines += 1;
                }
                if !self.space_warp.has_multiview_dynamic() {
                    tracker
                        .queued_pipelines
                        .push(WarmPipelineTask::SpaceWarpMultiviewDynamic);
                    tracker.compiled_pipelines += 1;
                }
                if !self.space_warp.has_multiview_sky() {
                    tracker
                        .queued_pipelines
                        .push(WarmPipelineTask::SpaceWarpMultiviewSky);
                    tracker.compiled_pipelines += 1;
                }
                Some(layout)
            } else {
                None
            };
        if budget == WarmBudget::unlimited() && any_lit_standard {
            let solid_mode = if self.depth_prepass && self.multiview_mask.is_none() {
                OpaqueColorMode::SolidAfterPrepass
            } else {
                OpaqueColorMode::Solid
            };
            for double_sided in [false, true] {
                if solid_mode == OpaqueColorMode::SolidAfterPrepass {
                    self.warm_depth_pipeline(double_sided, &mut tracker);
                }
                let base_key =
                    MeshPipelineKey::new(crate::mesh::GpuBlendMode::Opaque, true, double_sided);
                self.warm_mesh_pipeline_mode(
                    base_key,
                    MeshColorMode::new(solid_mode, MeshShadingProfile::CoatedSurface),
                    &mut tracker,
                );
                self.warm_mesh_pipeline_mode(
                    base_key,
                    MeshColorMode::new(
                        OpaqueColorMode::Standard,
                        MeshShadingProfile::CoatedSurface,
                    ),
                    &mut tracker,
                );
                if any_alpha_to_coverage {
                    self.warm_mesh_pipeline_mode(
                        base_key.with_alpha_to_coverage(true),
                        MeshColorMode::new(
                            OpaqueColorMode::Standard,
                            MeshShadingProfile::CoatedSurface,
                        ),
                        &mut tracker,
                    );
                }
                if any_surface_detail {
                    let detail_key = base_key.with_surface_detail(true);
                    self.warm_mesh_pipeline_mode(
                        detail_key,
                        MeshColorMode::new(solid_mode, MeshShadingProfile::CoatedSurface),
                        &mut tracker,
                    );
                    self.warm_mesh_pipeline_mode(
                        detail_key,
                        MeshColorMode::new(
                            OpaqueColorMode::Standard,
                            MeshShadingProfile::CoatedSurface,
                        ),
                        &mut tracker,
                    );
                    if any_alpha_to_coverage {
                        self.warm_mesh_pipeline_mode(
                            detail_key.with_alpha_to_coverage(true),
                            MeshColorMode::new(
                                OpaqueColorMode::Standard,
                                MeshShadingProfile::CoatedSurface,
                            ),
                            &mut tracker,
                        );
                    }
                }
            }
        }

        // 9. Compile all queued missing pipelines (in parallel on native, sequentially on wasm32).
        let tasks = std::mem::take(&mut tracker.queued_pipelines);
        if !tasks.is_empty() {
            let mesh_shared = &self.mesh_shared;
            let points_pass = self.points.as_ref();
            let color_hook = self.color_hook.as_ref();
            let formats = self.formats;
            let multiview_mask = self.multiview_mask;
            #[cfg(feature = "atmosphere")]
            let ibl_cache = &self.ibl_cache;
            #[cfg(feature = "xr")]
            let sw_layout = space_warp_layout.as_ref();
            let compile_task = |task: WarmPipelineTask| -> WarmPipelineResult {
                match task {
                    WarmPipelineTask::Depth(double_sided) => {
                        let _ = mesh_shared.depth_pipeline(double_sided);
                        WarmPipelineResult::None
                    }
                    WarmPipelineTask::Mesh(key, mode) => {
                        let _ = mesh_shared.pipeline_for_mode(key, mode);
                        WarmPipelineResult::None
                    }
                    WarmPipelineTask::Points(key) => {
                        if let Some(p) = points_pass {
                            p.warm_pipeline(key);
                        }
                        WarmPipelineResult::None
                    }
                    WarmPipelineTask::Sprites => WarmPipelineResult::Sprites(Box::new(
                        crate::sprite::SpritePass::with_hook(device, formats, 256, color_hook),
                    )),
                    WarmPipelineTask::Lines {
                        has_fog,
                        has_probe,
                        variants,
                    } => {
                        let pass =
                            crate::line::LinePass::with_hook(device, formats, 4096, color_hook);
                        for (blend, depth_write) in variants {
                            pass.warm_pipeline(has_fog, false, blend, depth_write);
                            if has_probe {
                                pass.warm_pipeline(has_fog, true, blend, depth_write);
                            }
                        }
                        WarmPipelineResult::Lines(Box::new(pass))
                    }
                    WarmPipelineTask::Skybox => WarmPipelineResult::Skybox(Box::new(
                        crate::ibl::SkyboxPass::new_with_multiview(
                            device,
                            formats,
                            multiview_mask,
                            color_hook,
                        ),
                    )),
                    #[cfg(feature = "water")]
                    WarmPipelineTask::Water => {
                        WarmPipelineResult::Water(Box::new(super::water::WaterState::build_pass(
                            device,
                            formats,
                            multiview_mask,
                            color_hook,
                        )))
                    }
                    #[cfg(feature = "water-ripples")]
                    WarmPipelineTask::WaterRippleSim => WarmPipelineResult::WaterRippleSim(
                        super::water::WaterState::build_ripple_sim(device),
                    ),
                    WarmPipelineTask::ShadowPass => {
                        WarmPipelineResult::ShadowPass(Box::new(ShadowPass::new(device)))
                    }
                    #[cfg(feature = "atmosphere")]
                    WarmPipelineTask::AtmosphereSky => WarmPipelineResult::AtmosphereSky(
                        AtmosphereState::build_sky(device, formats, multiview_mask, color_hook),
                    ),
                    #[cfg(feature = "atmosphere")]
                    WarmPipelineTask::AtmosphereIblBaker => {
                        let cache = ibl_cache.get_or_init(|| crate::ibl::IblCache::new(device));
                        WarmPipelineResult::AtmosphereIblBaker(AtmosphereState::build_ibl_baker(
                            device, cache,
                        ))
                    }
                    #[cfg(feature = "xr")]
                    WarmPipelineTask::HiddenAreaMask => WarmPipelineResult::HiddenAreaMask(
                        Box::new(crate::xr::HiddenAreaMaskState::build_pipeline(
                            device,
                            formats,
                            multiview_mask,
                        )),
                    ),
                    #[cfg(feature = "xr")]
                    WarmPipelineTask::SpaceWarpMultiviewStatic => match sw_layout {
                        Some(layout) => WarmPipelineResult::SpaceWarpMultiviewStatic(
                            crate::xr::SpaceWarpMotionState::build_multiview_static(device, layout),
                        ),
                        None => WarmPipelineResult::None,
                    },
                    #[cfg(feature = "xr")]
                    WarmPipelineTask::SpaceWarpMultiviewDynamic => match sw_layout {
                        Some(layout) => WarmPipelineResult::SpaceWarpMultiviewDynamic(
                            crate::xr::SpaceWarpMotionState::build_multiview_dynamic(
                                device, layout,
                            ),
                        ),
                        None => WarmPipelineResult::None,
                    },
                    #[cfg(feature = "xr")]
                    WarmPipelineTask::SpaceWarpMultiviewSky => match sw_layout {
                        Some(layout) => WarmPipelineResult::SpaceWarpMultiviewSky(
                            crate::xr::SpaceWarpMotionState::build_multiview_sky(device, layout),
                        ),
                        None => WarmPipelineResult::None,
                    },
                }
            };

            let results = if parallel {
                run_parallel(tasks, compile_task)
            } else {
                tasks.into_iter().map(compile_task).collect()
            };

            for result in results {
                match result {
                    WarmPipelineResult::None => {}
                    WarmPipelineResult::Sprites(pass) => {
                        self.sprites = Some(*pass);
                    }
                    WarmPipelineResult::Lines(pass) => {
                        self.lines = Some(*pass);
                    }
                    WarmPipelineResult::Skybox(pass) => {
                        self.skybox = Some(*pass);
                    }
                    #[cfg(feature = "water")]
                    WarmPipelineResult::Water(pass) => {
                        self.offscreen.water.install_pass(*pass);
                    }
                    #[cfg(feature = "water-ripples")]
                    WarmPipelineResult::WaterRippleSim(pass) => {
                        self.offscreen.water.install_ripple_sim(pass);
                    }
                    WarmPipelineResult::ShadowPass(pass) => {
                        self.shadow_pass = Some(*pass);
                    }
                    #[cfg(feature = "atmosphere")]
                    WarmPipelineResult::AtmosphereSky(pass) => {
                        self.atmosphere.install_sky(pass);
                    }
                    #[cfg(feature = "atmosphere")]
                    WarmPipelineResult::AtmosphereIblBaker(baker) => {
                        self.atmosphere.install_ibl_baker(baker);
                    }
                    #[cfg(feature = "xr")]
                    WarmPipelineResult::HiddenAreaMask(pipe) => {
                        self.hidden_area_mask.install_pipeline(*pipe);
                    }
                    #[cfg(feature = "xr")]
                    WarmPipelineResult::SpaceWarpMultiviewStatic(pipes) => {
                        self.space_warp.install_multiview_static(pipes);
                    }
                    #[cfg(feature = "xr")]
                    WarmPipelineResult::SpaceWarpMultiviewDynamic(pipes) => {
                        self.space_warp.install_multiview_dynamic(pipes);
                    }
                    #[cfg(feature = "xr")]
                    WarmPipelineResult::SpaceWarpMultiviewSky(pipe) => {
                        self.space_warp.install_multiview_sky(pipe);
                    }
                }
            }
        }

        let budget = budget
            .max_pipelines
            .saturating_sub(tracker.compiled_pipelines);
        let (compiled, remaining) = self.warm_hooked_passes(device, scene, budget);
        tracker.compiled_pipelines += compiled;
        tracker.pending_extra_pipelines += remaining;

        self.textures.submit_pending_mips(device, queue);
        tracker.finish()
    }

    fn warm_material_textures(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        material: &StandardMaterial,
        lightmap: Option<Lightmap>,
        frame: u64,
        tracker: &mut WarmTracker,
    ) {
        let slots = [
            (material.albedo_map, TexWarmKind::Standard),
            (material.normal_map, TexWarmKind::Normal),
            (material.roughness_map, TexWarmKind::Standard),
            (material.emissive_map, TexWarmKind::Standard),
            (material.ao_map, TexWarmKind::Standard),
        ];
        for (id, kind) in slots {
            if let Some(id) = id {
                self.warm_texture(device, queue, scene, id, kind, frame, tracker);
            }
        }
        if let Some(detail) = material.detail_map.filter(|d| d.is_active()) {
            self.warm_texture(
                device,
                queue,
                scene,
                detail.texture,
                TexWarmKind::LinearData,
                frame,
                tracker,
            );
        }
        if let Some(lm) = lightmap.filter(|l| l.intensity > 0.0) {
            self.warm_texture(
                device,
                queue,
                scene,
                lm.texture,
                TexWarmKind::Standard,
                frame,
                tracker,
            );
            if let Some(dir) = lm.direction {
                self.warm_texture(
                    device,
                    queue,
                    scene,
                    dir,
                    TexWarmKind::Standard,
                    frame,
                    tracker,
                );
            }
        }
    }

    fn warm_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        id: TextureId,
        kind: TexWarmKind,
        frame: u64,
        tracker: &mut WarmTracker,
    ) {
        let Some(tex) = scene.texture(id) else {
            return;
        };
        let content_id = tex.content_id();
        let is_linear_copy = kind == TexWarmKind::LinearData && tex.srgb();
        let resident = if kind == TexWarmKind::LinearData {
            self.textures.touch_linear(tex, frame)
        } else {
            self.textures.touch(content_id, frame)
        };
        if resident {
            return;
        }
        if tracker.uploaded_textures < tracker.budget.max_textures {
            match kind {
                TexWarmKind::Standard => {
                    let _ = self.textures.resolve(device, queue, scene, Some(id), frame);
                }
                TexWarmKind::Normal => {
                    let _ = self
                        .textures
                        .resolve_normal(device, queue, scene, Some(id), frame);
                }
                TexWarmKind::LinearData => {
                    let _ = self
                        .textures
                        .resolve_linear(device, queue, scene, Some(id), frame);
                }
            }
            tracker.uploaded_textures += 1;
            tracker
                .pending_textures
                .remove(&(content_id, is_linear_copy));
        } else {
            tracker
                .pending_textures
                .insert((content_id, is_linear_copy));
        }
    }

    fn warm_geometry_batch(
        &mut self,
        device: &wgpu::Device,
        key: GeoKey,
        geometry: &Geometry,
        capacity: Option<usize>,
        frame: u64,
        tracker: &mut WarmTracker,
    ) {
        let geo_key = GeoKey::of(geometry);
        if let Some(batch) = self.batches.get_mut(&key) {
            if batch.geo_key == geo_key {
                batch.last_used = frame;
                return;
            }
            // Drawn in the last frame, so most likely in the next one too. Taking its place would
            // have both scenes upload theirs again every frame, without end.
            if batch.last_used == frame {
                return;
            }
            self.batches.remove(&key);
        }
        if tracker.uploaded_meshes < tracker.budget.max_meshes {
            let initial_cap = capacity.unwrap_or(match key {
                GeoKey::Box => self.box_capacity,
                GeoKey::Sphere => self.sphere_capacity,
                GeoKey::Plane => 128,
                _ => 64,
            });
            let mesh = base_mesh(geometry);
            let bevel = key == GeoKey::Box
                || (matches!(
                    key,
                    GeoKey::Instanced(_, _)
                        | GeoKey::InstancedLod(_, _, _)
                        | GeoKey::Batched(_, _, _)
                ) && geo_key == GeoKey::Box);
            let pass = InstancedMeshPass::with_shared(
                device,
                Arc::clone(&self.mesh_shared),
                &mesh,
                initial_cap.max(1),
            );
            self.batches
                .insert(key, GeoBatch::new(pass, geo_key, mesh, bevel, frame));
            tracker.uploaded_meshes += 1;
            tracker.pending_meshes.remove(&key);
        } else {
            tracker.pending_meshes.insert(key);
        }
    }

    fn warm_material_pipeline(
        &self,
        material: &StandardMaterial,
        has_lightmap: bool,
        tracker: &mut WarmTracker,
    ) -> MeshShadingProfile {
        let key = mesh_pipeline_key(material);
        let any_map = has_lightmap
            || material.albedo_map.is_some()
            || material.normal_map.is_some()
            || material.roughness_map.is_some()
            || material.emissive_map.is_some()
            || material.ao_map.is_some();
        let profile = if is_unlit_material(material) {
            MeshShadingProfile::Unlit
        } else if is_lean_standard_material(material) {
            if !any_map && !key.alpha_to_coverage && !material.is_alpha_masked() {
                MeshShadingProfile::LeanUntextured
            } else {
                MeshShadingProfile::LeanTextured
            }
        } else if is_lean_translucent_material(material) {
            MeshShadingProfile::LeanTranslucent
        } else if is_lean_transmissive_material(material) {
            MeshShadingProfile::LeanTransmissive
        } else if is_coated_surface_material(material) {
            MeshShadingProfile::CoatedSurface
        } else {
            MeshShadingProfile::FullPhysical
        };
        if is_solid_opaque(material, key, 0.0) {
            if self.depth_prepass && self.multiview_mask.is_none() {
                self.warm_depth_pipeline(key.double_sided, tracker);
                self.warm_mesh_pipeline_mode(
                    key,
                    MeshColorMode::new(OpaqueColorMode::SolidAfterPrepass, profile),
                    tracker,
                );
            } else {
                self.warm_mesh_pipeline_mode(
                    key,
                    MeshColorMode::new(OpaqueColorMode::Solid, profile),
                    tracker,
                );
                if tracker.multiview_gpu_cull {
                    self.warm_mesh_pipeline_mode(
                        key,
                        MeshColorMode::new(OpaqueColorMode::SolidAfterPrepass, profile),
                        tracker,
                    );
                }
            }
        } else {
            self.warm_mesh_pipeline_mode(
                key,
                MeshColorMode::new(OpaqueColorMode::Standard, profile),
                tracker,
            );
        }
        profile
    }

    fn warm_depth_pipeline(&self, double_sided: bool, tracker: &mut WarmTracker) {
        if self.mesh_shared.has_depth_pipeline(double_sided) {
            return;
        }
        let slot = SharedMeshPipelines::depth_pipeline_slot(double_sided);
        if tracker.queued_slots.contains(&slot) {
            return;
        }
        if tracker.compiled_pipelines < tracker.budget.max_pipelines {
            tracker.queued_slots.insert(slot);
            tracker
                .queued_pipelines
                .push(WarmPipelineTask::Depth(double_sided));
            tracker.compiled_pipelines += 1;
            tracker.pending_pipelines.remove(&slot);
        } else {
            tracker.pending_pipelines.insert(slot);
        }
    }

    fn warm_mesh_pipeline_mode(
        &self,
        key: MeshPipelineKey,
        mode: MeshColorMode,
        tracker: &mut WarmTracker,
    ) {
        if self.mesh_shared.has_pipeline_for_mode(key, mode) {
            return;
        }
        let slot = self.mesh_shared.pipeline_slot_for_mode(key, mode);
        if tracker.queued_slots.contains(&slot) {
            return;
        }
        if tracker.compiled_pipelines < tracker.budget.max_pipelines {
            tracker.queued_slots.insert(slot);
            tracker
                .queued_pipelines
                .push(WarmPipelineTask::Mesh(key, mode));
            tracker.compiled_pipelines += 1;
            tracker.pending_pipelines.remove(&slot);
        } else {
            tracker.pending_pipelines.insert(slot);
        }
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use relic_core::{
        BoxGeometry, CylinderGeometry, DetailMap, InstancedMesh, Mesh, PerspectiveCamera, Scene,
        SphereGeometry, StandardMaterial, Texture2D, TorusGeometry,
    };

    use super::*;
    use crate::renderer::pipeline_key::quantized_front_to_back_depth;
    use crate::{GpuContext, TargetFormats, ViewportPool};

    #[test]
    fn warm_budget_builders_and_defaults_behave_as_expected() {
        let def = WarmBudget::default();
        assert_eq!(def, WarmBudget::new());
        assert!(def.max_textures > 0 && def.max_meshes > 0 && def.max_pipelines > 0);
        let custom = WarmBudget::new()
            .with_max_textures(2)
            .with_max_meshes(3)
            .with_max_pipelines(1);
        assert_eq!(
            (custom.max_textures, custom.max_meshes, custom.max_pipelines),
            (2, 3, 1)
        );
        let unl = WarmBudget::unlimited();
        assert_eq!(unl.max_textures, usize::MAX);
    }

    #[test]
    fn warm_scene_converges_incrementally_under_budget_and_is_idempotent() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let mut scene = Scene::new();
        let t0 = scene.add_texture(Texture2D::checkerboard(16, 4, 0xff0000, 0x00ff00));
        let t1 = scene.add_texture(Texture2D::normal_wave(16, 2.0, 0.5));
        let t2 = scene.add_texture(Texture2D::roughness_checker(16, 4, 0.2, 0.8));
        let t3 = scene.add_texture(Texture2D::solid_rgba8([128, 128, 128, 255], true));

        scene.add_mesh(Mesh::new(
            BoxGeometry::cube(1.0),
            StandardMaterial::default().with_albedo_map(t0),
        ));
        scene.add_mesh(Mesh::new(
            SphereGeometry::new(0.5, 16),
            StandardMaterial::default()
                .with_normal_map(t1)
                .with_double_sided(true),
        ));
        scene.add_mesh(Mesh::new(
            TorusGeometry::new(0.6, 0.2, 12, 24),
            StandardMaterial::default()
                .with_roughness_map(t2)
                .with_detail_map(DetailMap::new(t3)),
        ));
        scene.add_mesh(Mesh::new(
            CylinderGeometry::uniform(0.3, 1.0, 16),
            StandardMaterial::glass(0x88ccff, 0.4),
        ));
        scene.add_instanced_mesh(InstancedMesh::new(
            BoxGeometry::cube(0.5),
            StandardMaterial::gold(),
            4,
        ));

        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());

        // Zero budget reports remaining work without uploading or compiling anything.
        let probe = renderer.warm_scene(
            &gpu.device,
            &gpu.queue,
            &scene,
            WarmBudget::new()
                .with_max_textures(0)
                .with_max_meshes(0)
                .with_max_pipelines(0),
        );
        assert_eq!(probe.uploaded_textures, 0);
        assert_eq!(probe.uploaded_meshes, 0);
        assert_eq!(probe.compiled_pipelines, 0);
        assert!(probe.remaining >= 4 + 5 + 4);
        assert!(!probe.complete);

        // Stepping with budget (1, 1, 1) strictly reduces remaining work until complete.
        let step_budget = WarmBudget::new()
            .with_max_textures(1)
            .with_max_meshes(1)
            .with_max_pipelines(1);
        let mut prev_remaining = probe.remaining;
        let mut steps = 0;
        loop {
            let p = renderer.warm_scene(&gpu.device, &gpu.queue, &scene, step_budget);
            assert!(p.uploaded_textures <= 1);
            assert!(p.uploaded_meshes <= 1);
            assert!(p.compiled_pipelines <= 1);
            assert!(p.remaining < prev_remaining || p.complete);
            prev_remaining = p.remaining;
            steps += 1;
            if p.complete {
                assert_eq!(p.remaining, 0);
                break;
            }
            assert!(steps < 32, "warm_scene did not converge");
        }
        assert!(steps >= 4, "staged warm should span multiple frames");

        // Once complete, subsequent calls do zero GPU work.
        let idle = renderer.warm_scene(&gpu.device, &gpu.queue, &scene, step_budget);
        assert!(idle.complete);
        assert_eq!(
            (
                idle.uploaded_textures,
                idle.uploaded_meshes,
                idle.compiled_pipelines,
                idle.remaining,
            ),
            (0, 0, 0, 0)
        );

        // ViewportPool::warm_slot converges as well.
        let mut pool = ViewportPool::new();
        let pool_prog = pool.warm_slot(1, &gpu.device, &gpu.queue, &scene, WarmBudget::unlimited());
        assert!(pool_prog.complete);
    }

    #[test]
    fn opaque_draws_are_sorted_by_pipeline_material_and_front_to_back_depth() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let mut scene = Scene::new();
        let tex_a = scene.add_texture(Texture2D::solid_rgba8([200, 50, 50, 255], true));
        let tex_b = scene.add_texture(Texture2D::solid_rgba8([50, 50, 200, 255], true));

        // Submit meshes intentionally out of order: far, double-sided, near, different textures.
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::cube(1.0),
                StandardMaterial::default().with_albedo_map(tex_b),
            )
            .with_xyz(0.0, 0.0, -20.0),
        );
        scene.add_mesh(
            Mesh::new(
                SphereGeometry::new(0.5, 16),
                StandardMaterial::default()
                    .with_albedo_map(tex_a)
                    .with_double_sided(true),
            )
            .with_xyz(0.0, 0.0, -3.0),
        );
        scene.add_mesh(
            Mesh::new(
                TorusGeometry::new(0.4, 0.15, 10, 20),
                StandardMaterial::default().with_albedo_map(tex_b),
            )
            .with_xyz(0.0, 0.0, -2.5),
        );
        scene.add_mesh(
            Mesh::new(
                CylinderGeometry::uniform(0.4, 1.0, 16),
                StandardMaterial::default().with_albedo_map(tex_a),
            )
            .with_xyz(0.0, 0.0, -12.0),
        );
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::cube(1.0),
                StandardMaterial::default().with_albedo_map(tex_a),
            )
            .with_xyz(0.0, 0.0, -2.0),
        );

        let camera = PerspectiveCamera::new(0.7, 16.0 / 9.0, 0.1, 100.0)
            .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::new(0.0, 0.0, -10.0))
            .into_camera();
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        renderer.prepare(&gpu.device, &gpu.queue, &scene, &camera);

        let samples = renderer.formats().samples;
        assert!(renderer.opaque_draws.len() >= 4);
        let keys: Vec<_> = renderer
            .opaque_draws
            .iter()
            .map(crate::renderer::opaque::opaque_draw_sort_key)
            .collect();
        for pair in keys.windows(2) {
            assert!(
                pair[0] <= pair[1],
                "opaque draws must be sorted by (tbdr_tier, coarse_depth_bucket, pipeline_bucket, mat_tex_key, depth_bucket): {:?} > {:?}",
                pair[0],
                pair[1]
            );
        }
        // Sanity check quantized depth helper monotonicity.
        assert_eq!(quantized_front_to_back_depth(-5.0), 0);
        assert_eq!(quantized_front_to_back_depth(f32::NAN), 0);
        assert!(quantized_front_to_back_depth(2.0) < quantized_front_to_back_depth(10.0));
        assert!(quantized_front_to_back_depth(10.0) < quantized_front_to_back_depth(50.0));

        // TBDR tier + coarse front-to-back depth sort holds both with and without a separate depth
        // pre-pass so Apple Silicon HSR and Adreno LRZ reject occluded tiles ahead of PBR shading
        // while keeping `@group(1)` bind-group switches batched within each coarse depth band.
        renderer.set_depth_prepass(false);
        renderer.prepare(&gpu.device, &gpu.queue, &scene, &camera);
        let no_prepass_keys: Vec<_> = renderer
            .opaque_draws
            .iter()
            .map(crate::renderer::opaque::opaque_draw_sort_key)
            .collect();
        for pair in no_prepass_keys.windows(2) {
            assert!(
                pair[0] <= pair[1],
                "no-prepass opaque draws must sort by (tbdr_tier, coarse_depth_bucket, pipeline_bucket, tex, depth_bucket): {:?} > {:?}",
                pair[0],
                pair[1]
            );
        }
        let _ = samples;
    }

    #[test]
    fn warm_scene_and_instanced_sync_evict_stale_geometry_across_scenes_sharing_node_id() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        let camera = PerspectiveCamera::new(0.7, 16.0 / 9.0, 0.1, 100.0)
            .look_at(Vec3::new(0.0, 2.0, 6.0), Vec3::ZERO)
            .into_camera();

        // 1. LOD instanced mesh warmed in Scene A must only populate InstancedLod keys,
        //    never an unused GeoKey::Instanced(node) entry.
        let mut scene_lod = Scene::new();
        let lod_mesh =
            InstancedMesh::new(SphereGeometry::new(0.5, 16), StandardMaterial::default(), 1)
                .with_lod_level(15.0, BoxGeometry::cube(0.5));
        let lod_node = scene_lod.add_instanced_mesh(lod_mesh);

        let prog =
            renderer.warm_scene(&gpu.device, &gpu.queue, &scene_lod, WarmBudget::unlimited());
        assert!(prog.complete);
        assert!(
            !renderer
                .batches
                .contains_key(&GeoKey::Instanced(scene_lod.id(), lod_node)),
            "LOD instanced mesh must not warm an unused GeoKey::Instanced batch"
        );
        assert_eq!(
            renderer
                .batches
                .get(&GeoKey::InstancedLod(scene_lod.id(), lod_node, 0))
                .map(|b| b.geo_key),
            Some(GeoKey::Sphere)
        );
        assert_eq!(
            renderer
                .batches
                .get(&GeoKey::InstancedLod(scene_lod.id(), lod_node, 1))
                .map(|b| b.geo_key),
            Some(GeoKey::Box)
        );

        // 2. Distinct scenes sharing NodeId(0) must coexist simultaneously in `renderer.batches`
        //    without ping-pong evicting each other during multi-zone streaming keepalives.
        let mut scene_a = Scene::new();
        let node_a = scene_a
            .upsert_instanced_mesh(
                "inst",
                SphereGeometry::new(0.5, 16),
                StandardMaterial::default(),
                1,
            )
            .id();
        let prog_a =
            renderer.warm_scene(&gpu.device, &gpu.queue, &scene_a, WarmBudget::unlimited());
        assert!(prog_a.complete);
        assert_eq!(
            renderer
                .batches
                .get(&GeoKey::Instanced(scene_a.id(), node_a))
                .map(|b| b.geo_key),
            Some(GeoKey::Sphere)
        );

        let mut scene_b = Scene::new();
        let node_b = scene_b
            .upsert_instanced_mesh(
                "inst",
                BoxGeometry::cube(1.0),
                StandardMaterial::default(),
                1,
            )
            .id();
        assert_eq!(node_a, node_b, "fresh scenes start with the same NodeId");

        renderer.prepare(&gpu.device, &gpu.queue, &scene_b, &camera);
        assert_eq!(
            renderer
                .batches
                .get(&GeoKey::Instanced(scene_b.id(), node_b))
                .map(|b| b.geo_key),
            Some(GeoKey::Box),
            "Scene B must get its own (scene_id, node) geometry batch"
        );
        assert_eq!(
            renderer
                .batches
                .get(&GeoKey::Instanced(scene_a.id(), node_a))
                .map(|b| b.geo_key),
            Some(GeoKey::Sphere),
            "Scene A's pre-warmed batch must stay resident without ping-pong eviction"
        );

        // 3. Mutating Scene A's geometry in place under the same `(scene_a.id(), node_a)` replaces
        //    the stale Sphere batch with Box.
        let rebuilt_node = scene_a
            .upsert_instanced_mesh(
                "inst",
                BoxGeometry::cube(1.0),
                StandardMaterial::default(),
                1,
            )
            .id();
        assert_eq!(rebuilt_node, node_a);
        renderer.prepare(&gpu.device, &gpu.queue, &Scene::new(), &camera);
        let prog_rebuilt =
            renderer.warm_scene(&gpu.device, &gpu.queue, &scene_a, WarmBudget::unlimited());
        assert!(prog_rebuilt.complete);
        assert_eq!(
            renderer
                .batches
                .get(&GeoKey::Instanced(scene_a.id(), rebuilt_node))
                .map(|b| b.geo_key),
            Some(GeoKey::Box),
            "in-place geometry update must replace stale geometry under the same (scene_id, node)"
        );
    }

    #[test]
    fn warm_cold_start_serial_vs_parallel_parity_and_timing() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let mut scene = Scene::new();
        scene.directional_light.cast_shadow = true;
        #[cfg(feature = "atmosphere")]
        {
            scene.atmosphere = Some(relic_core::AtmosphereConfig::default());
        }
        let t_albedo = scene.add_texture(Texture2D::checkerboard(16, 4, 0xff4422, 0x2244ff));
        let t_detail = scene.add_texture(Texture2D::solid_rgba8([128, 128, 128, 255], true));

        // Cover LeanUntextured, LeanTextured, cutout/coverage, Physical + detail, and translucent.
        scene.add_mesh(Mesh::new(BoxGeometry::cube(1.0), StandardMaterial::gold()));
        scene.add_mesh(Mesh::new(
            BoxGeometry::cube(1.0),
            StandardMaterial::gold().with_double_sided(true),
        ));
        scene.add_mesh(Mesh::new(
            SphereGeometry::new(0.5, 16),
            StandardMaterial::default().with_albedo_map(t_albedo),
        ));
        scene.add_mesh(Mesh::new(
            SphereGeometry::new(0.5, 16),
            StandardMaterial::default()
                .with_albedo_map(t_albedo)
                .with_alpha_cutoff(0.5),
        ));
        scene.add_mesh(Mesh::new(
            TorusGeometry::new(0.5, 0.2, 12, 24),
            StandardMaterial::default()
                .with_albedo_map(t_albedo)
                .with_detail_map(DetailMap::new(t_detail))
                .with_clearcoat(0.8, 0.2),
        ));
        scene.add_mesh(Mesh::new(
            CylinderGeometry::uniform(0.3, 1.0, 16),
            StandardMaterial::glass(0x88ccff, 0.4),
        ));

        let mut post_cfg = crate::post::PostProcessConfig::new()
            .with_ssao(crate::post::SsaoConfig::default().with_vbgi(true))
            .with_contact_shadows(crate::post::ContactShadowConfig::new())
            .with_taa(crate::post::TaaConfig::new())
            .with_outline(crate::post::OutlineConfig::gold(2.0));
        #[cfg(feature = "postfx-extended")]
        {
            post_cfg = post_cfg
                .with_ssr(crate::post::SsrConfig::new())
                .with_light_shafts(crate::post::LightShaftConfig::new())
                .with_bokeh(crate::post::BokehConfig::new())
                .with_smaa(crate::post::SmaaConfig::new());
        }
        #[cfg(feature = "compute")]
        {
            post_cfg = post_cfg
                .with_froxel_fog(crate::post::FroxelFogConfig::new())
                .with_radiance_cascades(crate::post::RadianceCascadesConfig::new());
        }

        let measure = |parallel: bool| -> (WarmProgress, usize, f64, f64) {
            let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
            let mut composer =
                crate::post::EffectComposer::with_config(&gpu.device, 32, 32, 4, post_cfg);

            let t0 = std::time::Instant::now();
            let scene_prog = renderer.warm_scene_inner(
                &gpu.device,
                &gpu.queue,
                &scene,
                WarmBudget::unlimited(),
                parallel,
            );
            let scene_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let t1 = std::time::Instant::now();
            let (post_compiled, post_rem) = composer.warm_pipelines_inner(
                &gpu.device,
                wgpu::TextureFormat::Bgra8UnormSrgb,
                crate::context::DEPTH_FORMAT,
                4,
                &post_cfg,
                usize::MAX,
                parallel,
            );
            let post_ms = t1.elapsed().as_secs_f64() * 1000.0;

            assert!(scene_prog.complete);
            assert_eq!(post_rem, 0);
            assert!(renderer.shadow_pass.is_some());
            // Re-warming must be a zero-work no-op.
            let scene_noop = renderer.warm_scene_inner(
                &gpu.device,
                &gpu.queue,
                &scene,
                WarmBudget::unlimited(),
                parallel,
            );
            assert_eq!(scene_noop.compiled_pipelines, 0);
            let (post_noop, _) = composer.warm_pipelines_inner(
                &gpu.device,
                wgpu::TextureFormat::Bgra8UnormSrgb,
                crate::context::DEPTH_FORMAT,
                4,
                &post_cfg,
                usize::MAX,
                parallel,
            );
            assert_eq!(post_noop, 0);

            (scene_prog, post_compiled, scene_ms, post_ms)
        };

        let (ser_scene, ser_post, ser_scene_ms, ser_post_ms) = measure(false);
        let (par_scene, par_post, par_scene_ms, par_post_ms) = measure(true);

        assert_eq!(ser_scene.compiled_pipelines, par_scene.compiled_pipelines);
        assert_eq!(ser_post, par_post);
        eprintln!(
            "[warm_cold_start] scene_pipelines={} post_groups={} | serial: scene={:.2}ms post={:.2}ms total={:.2}ms | parallel: scene={:.2}ms post={:.2}ms total={:.2}ms",
            ser_scene.compiled_pipelines,
            ser_post,
            ser_scene_ms,
            ser_post_ms,
            ser_scene_ms + ser_post_ms,
            par_scene_ms,
            par_post_ms,
            par_scene_ms + par_post_ms,
        );
    }

    #[test]
    fn warm_scene_stamps_custom_shader_pipelines_and_meshes_across_keepalive_frames() {
        use relic_core::{BlendMode, ShaderMaterial};

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::single_sample());
        renderer.set_hdr_output(false);
        renderer.set_direct_exposure(1.1);

        let camera = PerspectiveCamera::new(0.7, 16.0 / 9.0, 0.1, 100.0)
            .look_at(Vec3::new(0.0, 2.0, 6.0), Vec3::ZERO)
            .into_camera();
        let active_scene = Scene::new();

        let mut streamed_scene = Scene::new();
        let shader = ShaderMaterial::from_fragment(
            "@fragment fn fs_main(in: VertOut) -> @location(0) vec4<f32> { return vec4<f32>(in.uv, 0.5, 0.4); }",
        )
        .with_blend_mode(BlendMode::Additive)
        .with_depth_write(false)
        .with_double_sided(true);
        streamed_scene.add_mesh(Mesh::from_shader(
            Geometry::custom(relic_core::box_mesh(Vec3::ONE)),
            shader,
        ));

        let initial = renderer.warm_scene(
            &gpu.device,
            &gpu.queue,
            &streamed_scene,
            WarmBudget::unlimited(),
        );
        assert!(initial.complete);
        assert_eq!(initial.compiled_pipelines, 1);
        assert_eq!(initial.uploaded_meshes, 1);

        // Render 400 frames of `active_scene` (well past `EVICT_AFTER_FRAMES == 240`) with a
        // periodic keepalive `warm_scene` every 90 frames: zero recompiles or re-uploads may occur.
        for f in 1..=400_u32 {
            renderer.prepare(&gpu.device, &gpu.queue, &active_scene, &camera);
            if f.is_multiple_of(90) {
                let keepalive = renderer.warm_scene(
                    &gpu.device,
                    &gpu.queue,
                    &streamed_scene,
                    WarmBudget::new()
                        .with_max_textures(2)
                        .with_max_meshes(4)
                        .with_max_pipelines(1),
                );
                assert!(keepalive.complete);
                assert_eq!(
                    keepalive.compiled_pipelines, 0,
                    "keepalive at frame {f} must stamp warm ShaderPass pipeline instead of recompiling"
                );
                assert_eq!(
                    keepalive.uploaded_meshes, 0,
                    "keepalive at frame {f} must stamp warm shader mesh buffers instead of re-uploading"
                );
            }
        }

        // Entering `streamed_scene` must bind the exact pre-warmed additive/double-sided pipeline
        // without compiling a second pipeline.
        renderer.prepare(&gpu.device, &gpu.queue, &streamed_scene, &camera);
        assert_eq!(
            renderer
                .shader_pass
                .as_ref()
                .map(crate::ShaderPass::cached_pipeline_count),
            Some(1),
            "entering pre-warmed custom-shader scene must reuse the exact warmed pipeline key"
        );
    }

    #[cfg(feature = "xr")]
    #[test]
    fn warm_scene_unlimited_eliminates_first_frame_wetness_and_space_warp_compiles() {
        use crate::{
            GpuContextOptions, SpaceWarpMotionTarget, StereoMultiviewAttachments,
            supports_multiview_samples,
        };
        use relic_core::{
            BlendMode, EnvironmentConfig, EnvironmentMap, Points, PointsMaterial, Water, XrPose,
            XrStereoViews,
        };

        let Ok(gpu) = GpuContext::headless_with(GpuContextOptions::new().with_multiview(true))
        else {
            return;
        };
        if !supports_multiview_samples(&gpu.device, 2) {
            return;
        }

        let formats = TargetFormats {
            samples: 2,
            ..TargetFormats::default()
        };
        let mut renderer = Renderer::new(&gpu.device, formats);
        renderer.set_hdr_output(false);
        renderer.set_direct_exposure(1.0);
        renderer.set_water_scene_capture(false);
        let mask_verts = [[-1.0_f32, -1.0], [-0.8, -1.0], [-1.0, -0.8]];
        let mask_indices = [0_u32, 1, 2];
        renderer.set_hidden_area_masks(
            Some((&mask_verts, &mask_indices)),
            Some((&mask_verts, &mask_indices)),
        );
        renderer.configure_stereo_multiview(&gpu.device, formats);

        let mut scene = Scene::new();
        scene.directional_light.cast_shadow = true;
        let env_map = EnvironmentMap::from_rgb_f32(16, 8, vec![[0.6, 0.5, 0.4]; 16 * 8]);
        let env_id = env_map.content_id();
        scene.set_environment(Some(EnvironmentConfig::new(env_map)));

        let albedo = scene.add_texture(Texture2D::checkerboard(16, 4, 0xaa8866, 0x445566));
        let tube_node = scene.add_mesh(
            Mesh::new(
                CylinderGeometry::uniform(0.5, 1.5, 16),
                StandardMaterial::default()
                    .with_albedo_map(albedo)
                    .with_double_sided(true),
            )
            .with_xyz(-0.6, 0.0, -2.5),
        );
        let mover_node = scene.add_mesh(
            Mesh::new(
                BoxGeometry::cube(0.6),
                StandardMaterial::default().with_albedo_map(albedo),
            )
            .with_xyz(0.6, 0.0, -2.5),
        );
        scene.add_points(Points::new(
            vec![Vec3::new(0.0, 0.3, -2.0), Vec3::new(0.2, 0.4, -2.2)],
            PointsMaterial::new([1.0, 1.0, 1.0], 0.05).with_blend_mode(BlendMode::Additive),
        ));
        #[cfg(feature = "water")]
        {
            let mut water = Water::new(4.0, 4.0).with_position(Vec3::new(0.0, -0.8, -2.5));
            water.surface.planar_reflection = false;
            scene.add_water(water);
        }

        let prog = renderer.warm_scene(&gpu.device, &gpu.queue, &scene, WarmBudget::unlimited());
        assert!(prog.complete);
        assert!(
            renderer.ibl_cache().get(env_id).is_some(),
            "warm_scene must pre-convolve scene.environment() into IblCache before Frame 1"
        );
        let warmed_pipelines = renderer.compiled_pipeline_count();
        assert!(warmed_pipelines > 0);

        let size = 64_u32;
        let color_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test-warm-mv-color"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: formats.color,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let array_view = color_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(2),
            ..Default::default()
        });
        let attachments = StereoMultiviewAttachments::new(&gpu.device, size, size, formats);
        let sw_size = size / 4;
        let motion_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test-warm-sw-motion"),
            size: wgpu::Extent3d {
                width: sw_size,
                height: sw_size,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let motion_array = motion_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(2),
            ..Default::default()
        });
        let sw_depth_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test-warm-sw-depth"),
            size: wgpu::Extent3d {
                width: sw_size,
                height: sw_size,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: crate::context::DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_array = sw_depth_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(2),
            ..Default::default()
        });
        let views = XrStereoViews::from_head_pose(
            XrPose::from_position(Vec3::new(0.0, 0.2, 1.5)),
            0.064,
            0.9,
            0.9,
        );

        // Frame 1: initial multiview render + static SpaceWarp pass -> 0 new pipeline compiles.
        let mut enc1 = gpu.device.create_command_encoder(&Default::default());
        renderer.encode_stereo_multiview_into(
            &gpu.device,
            &gpu.queue,
            &mut enc1,
            &scene,
            &views,
            attachments.target(&array_view),
        );
        renderer.encode_space_warp_motion_into(
            &gpu.device,
            &gpu.queue,
            &mut enc1,
            &views,
            SpaceWarpMotionTarget::Multiview {
                motion_array: &motion_array,
                depth_array: &depth_array,
            },
        );
        gpu.queue.submit([enc1.finish()]);
        assert_eq!(
            renderer.stats().cpu.compiled_pipelines - warmed_pipelines,
            0,
            "Frame 1 render + static SpaceWarp must compile 0 lazy pipelines"
        );

        // Frame 2: dynamic wetness transition (`LeanTextured` -> `CoatedSurface`) + moving prop
        // (`has_moved() == true` -> `dyn_multiview` SpaceWarp) -> 0 new pipeline compiles.
        if let Some(mat) = scene.material_mut(tube_node) {
            *mat = mat.with_wetness(0.5);
        }
        if let Some(t) = scene.graph_mut().transform_mut(mover_node) {
            t.position = Vec3::new(0.85, 0.15, -2.5);
        }
        let mut enc2 = gpu.device.create_command_encoder(&Default::default());
        renderer.encode_stereo_multiview_into(
            &gpu.device,
            &gpu.queue,
            &mut enc2,
            &scene,
            &views,
            attachments.target(&array_view),
        );
        renderer.encode_space_warp_motion_into(
            &gpu.device,
            &gpu.queue,
            &mut enc2,
            &views,
            SpaceWarpMotionTarget::Multiview {
                motion_array: &motion_array,
                depth_array: &depth_array,
            },
        );
        gpu.queue.submit([enc2.finish()]);
        assert_eq!(
            renderer.stats().cpu.compiled_pipelines - warmed_pipelines,
            0,
            "set_wetness(0.5) + moving-instance SpaceWarp must compile 0 lazy pipelines"
        );

        let noop = renderer.warm_scene(&gpu.device, &gpu.queue, &scene, WarmBudget::unlimited());
        assert_eq!(
            (
                noop.uploaded_textures,
                noop.uploaded_meshes,
                noop.compiled_pipelines,
                noop.remaining,
            ),
            (0, 0, 0, 0)
        );
    }
}
