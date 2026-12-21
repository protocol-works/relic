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
    is_solid_opaque, is_unlit_material, mesh_pipeline_key, shader_pipeline_key,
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
    ShadowPass,
    #[cfg(feature = "atmosphere")]
    AtmosphereSky,
    #[cfg(feature = "atmosphere")]
    AtmosphereIblBaker,
}

enum WarmPipelineResult {
    None,
    ShadowPass(Box<ShadowPass>),
    #[cfg(feature = "atmosphere")]
    AtmosphereSky(AtmosphereSkyPass),
    #[cfg(feature = "atmosphere")]
    AtmosphereIblBaker(AtmosphereIblBaker),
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

        // 1. Regular meshes (textures, geometry batches, pipelines).
        let direct_shader = !self.hdr_output && self.direct_exposure_configured;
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
                        crate::ShaderPass::new_with_multiview(device, formats, multiview_mask)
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
                    crate::ShaderPass::new_with_multiview(device, formats, multiview_mask)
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
            if !pass.has_pipeline_for(skin_key, skin_profile) {
                if tracker.compiled_pipelines < tracker.budget.max_pipelines {
                    pass.warm_pipeline_for(skin_key, skin_profile);
                    tracker.compiled_pipelines += 1;
                } else if pending_skinned_pipes.insert((skin_key, skin_profile)) {
                    tracker.pending_extra_pipelines += 1;
                }
            }
        }

        // 6. Sprites and point clouds.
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
            }
        }

        // 7. HDRI IBL cache keepalive & procedural atmosphere sky dome / IBL baker pipelines.
        if let Some(cfg) = scene.environment()
            && let Some(cache) = self.ibl_cache.get_mut()
        {
            cache.touch(cfg.map.content_id(), frame);
        }
        #[cfg(feature = "atmosphere")]
        if let Some(ref atmo) = scene.atmosphere {
            self.atmosphere
                .touch_ibl(atmo, scene.directional_light.direction, frame);
            if !self.atmosphere.is_sky_warm(self.formats, self.multiview_mask) {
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

        // 9. Compile all queued missing pipelines (in parallel on native, sequentially on wasm32).
        let tasks = std::mem::take(&mut tracker.queued_pipelines);
        if !tasks.is_empty() {
            let mesh_shared = &self.mesh_shared;
            #[cfg(feature = "atmosphere")]
            let formats = self.formats;
            #[cfg(feature = "atmosphere")]
            let multiview_mask = self.multiview_mask;
            #[cfg(feature = "atmosphere")]
            let ibl_cache = &self.ibl_cache;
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
                    WarmPipelineTask::ShadowPass => {
                        WarmPipelineResult::ShadowPass(Box::new(ShadowPass::new(device)))
                    }
                    #[cfg(feature = "atmosphere")]
                    WarmPipelineTask::AtmosphereSky => WarmPipelineResult::AtmosphereSky(
                        AtmosphereState::build_sky(device, formats, multiview_mask),
                    ),
                    #[cfg(feature = "atmosphere")]
                    WarmPipelineTask::AtmosphereIblBaker => {
                        let cache = ibl_cache.get_or_init(|| crate::ibl::IblCache::new(device));
                        WarmPipelineResult::AtmosphereIblBaker(AtmosphereState::build_ibl_baker(
                            device, cache,
                        ))
                    }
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
                }
            }
        }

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
            self.batches.insert(
                key,
                GeoBatch {
                    pass,
                    geo_key,
                    mesh,
                    instances: Vec::new(),
                    bevel,
                    order: usize::MAX,
                    uses_shared_scene_bg: false,
                    last_used: frame,
                },
            );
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
    use crate::renderer::pipeline_key::{pipeline_bucket, quantized_front_to_back_depth};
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
            .map(|d| {
                (
                    pipeline_bucket(d.pipeline, d.profile, samples),
                    d.tex,
                    d.depth_bucket,
                )
            })
            .collect();
        for pair in keys.windows(2) {
            assert!(
                pair[0] <= pair[1],
                "opaque draws must be sorted by (pipeline_bucket, mat_tex_key, depth_bucket): {:?} > {:?}",
                pair[0],
                pair[1]
            );
        }
        // Sanity check quantized depth helper monotonicity.
        assert_eq!(quantized_front_to_back_depth(-5.0), 0);
        assert_eq!(quantized_front_to_back_depth(f32::NAN), 0);
        assert!(quantized_front_to_back_depth(2.0) < quantized_front_to_back_depth(10.0));
        assert!(quantized_front_to_back_depth(10.0) < quantized_front_to_back_depth(50.0));

        // Material-first sort holds both with and without a separate depth pre-pass so ASTC
        // `@group(1)` bind-group switches are minimized while TBDR visibility binning builds LRZ.
        renderer.set_depth_prepass(false);
        renderer.prepare(&gpu.device, &gpu.queue, &scene, &camera);
        let no_prepass_keys: Vec<_> = renderer
            .opaque_draws
            .iter()
            .map(|d| {
                (
                    pipeline_bucket(d.pipeline, d.profile, samples),
                    d.tex,
                    d.depth_bucket,
                )
            })
            .collect();
        for pair in no_prepass_keys.windows(2) {
            assert!(
                pair[0] <= pair[1],
                "no-prepass opaque draws must sort by (pipeline_bucket, tex, depth_bucket): {:?} > {:?}",
                pair[0],
                pair[1]
            );
        }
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
}
