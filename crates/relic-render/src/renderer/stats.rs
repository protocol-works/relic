//! Per-frame [`RenderStats`] tallying for [`Renderer`].

use crate::context::SceneUniforms;
use crate::line::LineVertex;
use crate::mesh::{InstanceData, MAX_LIGHTS, SceneLighting};
use crate::points::PointInstance;
use crate::ribbon::RibbonVertex;
#[cfg(feature = "skinned")]
use crate::skinned::SkinnedMeshPass;
use crate::sprite::SpriteInstance;
#[cfg(feature = "vat")]
use crate::vat::VatMeshPass;

#[cfg(feature = "skinned")]
use super::SkinnedItem;
use super::batch_arena::{BatchArena, BatchId};
use super::{Renderer, SortedDraw, TransmissiveDraw};

/// Zero-allocation CPU frame-phase timings (in microseconds) and frame-level cache telemetry
/// recorded on [`RenderStats::cpu`].
///
/// On `wasm32`, wall-clock timing fields (`prepare_us`, `graph_us`, `collect_us`, `sort_us`,
/// `shadow_cull_us`, `cull_us`, `upload_us`, `encode_us`) remain `0` because `std::time::Instant`
/// is unavailable without a browser clock dependency.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuFrameTimings {
    /// Total CPU time spent in `Renderer::prepare` / `prepare_for` (µs).
    pub prepare_us: u64,
    /// CPU time spent computing or reading `SceneGraph` world matrices (µs).
    pub graph_us: u64,
    /// CPU time spent collecting and frustum-culling scene primitives (µs).
    pub collect_us: u64,
    /// CPU time spent assigning auto-instanced batch ranges and sorting draw lists (µs).
    pub sort_us: u64,
    /// CPU time spent extracting lighting, shadow frustums, and culling shadow casters (µs).
    pub shadow_cull_us: u64,
    /// CPU time spent traversing, frustum-culling, sorting, and light/shadow-culling the scene (µs).
    pub cull_us: u64,
    /// CPU time spent uploading instance/material/IBL/ribbon buffers and preparing bundles (µs).
    pub upload_us: u64,
    /// CPU time spent recording GPU command passes (shadows, depth prepass, scene, and post-FX) (µs).
    pub encode_us: u64,
    /// Whether the cached static opaque [`wgpu::RenderBundle`] was replayed this frame.
    pub opaque_bundle_hit: bool,
    /// Total compiled GPU pipelines currently held by the [`Renderer`].
    pub compiled_pipelines: u32,
}

/// Internal per-frame CPU phase measurements passed into `Renderer::finalize_stats`.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct CpuPhaseSamples {
    pub(super) prepare_us: u64,
    pub(super) graph_us: u64,
    pub(super) collect_us: u64,
    pub(super) sort_us: u64,
    pub(super) shadow_cull_us: u64,
    pub(super) cull_us: u64,
    pub(super) upload_us: u64,
}

/// Zero-allocation monotonic stopwatch for CPU frame phases; compiles to a no-op on `wasm32`.
#[derive(Clone, Copy)]
pub(super) struct FrameClock {
    #[cfg(not(target_arch = "wasm32"))]
    start: std::time::Instant,
}

impl FrameClock {
    #[inline]
    pub(super) fn start() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            start: std::time::Instant::now(),
        }
    }

    #[inline]
    pub(super) fn elapsed_us(self) -> u64 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.start.elapsed().as_micros().min(u128::from(u64::MAX)) as u64
        }
        #[cfg(target_arch = "wasm32")]
        {
            0
        }
    }

    /// Advances this clock to now in a single timestamp read and returns the microseconds elapsed
    /// since its previous mark (`0` on `wasm32`).
    #[inline]
    pub(super) fn lap(&mut self) -> u64 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let now = std::time::Instant::now();
            let us = now
                .saturating_duration_since(self.start)
                .as_micros()
                .min(u128::from(u64::MAX)) as u64;
            self.start = now;
            us
        }
        #[cfg(target_arch = "wasm32")]
        {
            0
        }
    }

    /// Returns microseconds between `self` and an already-sampled `end` clock without issuing an
    /// extra clock read (`0` on `wasm32`).
    #[inline]
    pub(super) fn elapsed_to(self, end: Self) -> u64 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            end.start
                .saturating_duration_since(self.start)
                .as_micros()
                .min(u128::from(u64::MAX)) as u64
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = end;
            0
        }
    }
}

/// Exact per-frame GPU draw, culling, LOD, triangle, lighting, and cache telemetry recorded by
/// [`Renderer`] and exposed via [`Renderer::stats`] and [`crate::EmbeddedViewport::stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderStats {
    /// Actual GPU `draw` / `draw_indexed` invocations across shadow and main camera passes. A
    /// shadow tile served from the static shadow cache adds none.
    pub draw_calls: u32,
    /// Visible rendered mesh, skinned-mesh, custom-shader, and LOD instances in the camera pass,
    /// with every drawn instance of an [`relic_core::InstancedMesh`].
    pub instances: u32,
    /// Camera-frustum-culled mesh, skinned-mesh, LOD, and sprite objects skipped this frame,
    /// with every culled instance of an [`relic_core::InstancedMesh`].
    pub culled_meshes: u32,
    /// Visible [`relic_core::LodEntry`] objects evaluated and rendered in the camera pass.
    pub active_lods: u32,
    /// Total rendered triangles across meshes, skinned meshes, custom shaders, sprites (`×2`),
    /// points (`×2`), and ribbons (including shadow-pass triangles).
    pub triangles: u64,
    /// Active dynamic lights uploaded to the shader (`0..=128`).
    pub active_lights: u32,
    /// Point and spot lights binned into light clusters, so fragments out of their reach skip
    /// them (`0` when the frame was shaded without clustered culling).
    pub clustered_lights: u32,
    /// Active PCF shadow-atlas tiles rendered (`0..=16`).
    pub shadow_tiles: u32,
    /// Active shadow-atlas tiles served from the static shadow cache and skipped during
    /// [`Renderer::encode_shadows`] (`0..=shadow_tiles`).
    pub cached_shadow_tiles: u32,
    /// Number of cached [`wgpu::RenderBundle`]s replayed for static opaque mesh batches this frame.
    pub render_bundle_replays: u32,
    /// Visible GPU point-cloud particle instances submitted.
    pub particles: u32,
    /// Visible camera-facing 3D billboard sprites submitted.
    pub sprites: u32,
    /// 3D line segments submitted (`vertex_count / 2`).
    pub lines: u32,
    /// Cached hardware-instanced geometry batches (`batches.len()`).
    pub cached_batches: u32,
    /// Cached GPU 2D textures (`textures.len()`).
    pub cached_textures: u32,
    /// Cached GPU 2D textures holding block-compressed (BC or ASTC) levels instead of RGBA8
    /// texels. Stays `0` unless the device enables texture-compression features
    /// ([`crate::TEXTURE_COMPRESSION_FEATURES`]) and a scene texture carries compressed levels.
    pub compressed_textures: u32,
    /// Texel data of the cached scene 2D textures, in bytes, over every mip level
    /// ([`crate::GpuTexture2D::byte_size`]). It leaves out default textures, IBL maps, the
    /// shadow atlas and render targets, and is the logical size, not what the driver allocates.
    pub texture_bytes: u64,
    /// Textures drawn as a magenta checkerboard, now or within the last few seconds, because they
    /// have released their pixels ([`relic_core::Texture2D::release_pixels`]) and this renderer
    /// does not hold them: they were kept by another renderer, or lost with the device. Anything
    /// but `0` means the host has to load them again.
    pub missing_textures: u32,
    /// Instances of [`relic_core::InstancedMesh`] and [`relic_core::BatchedMesh`] nodes written
    /// to their retained GPU buffers this frame: `0` while nothing changed, the rewritten chunks
    /// after a few instances moved.
    pub uploaded_instances: u32,
    /// Offscreen views drawn ahead of the main view this frame: render targets, mirror
    /// reflections and reflection-probe faces. Their draw calls and triangles are included in
    /// [`Self::draw_calls`] and [`Self::triangles`].
    pub offscreen_views: u32,
    /// Planar mirror and water reflections served from the motion-bounded / amortized reflection
    /// cache this frame (`0` offscreen draw calls for each hit).
    pub cached_reflections: u32,
    /// Distinct GPU render-pipeline bindings across shadow and main camera passes this frame.
    pub pipeline_switches: u32,
    /// Distinct GPU bind-group bindings across shadow and main camera passes this frame.
    pub bind_group_switches: u32,
    /// Distinct GPU vertex-buffer bindings across shadow and main camera passes this frame.
    pub vertex_buffer_switches: u32,
    /// Opaque mesh instances of the main view whose prepared draws were carried over from the last
    /// frame, because neither the meshes nor the camera changed. Included in [`Self::instances`].
    pub reused_instances: u32,
    /// Per-frame dynamic GPU buffer upload volume in bytes (scene uniforms, lighting/shadow
    /// buffers, dynamic instance/primitive buffers, and dirty retained chunks).
    ///
    /// Mesh instance buffers count what was written to them: one span per geometry batch, from the
    /// first instance data that changed to the last. A still frame counts nothing for them, and
    /// two nodes moved far apart in one batch count everything drawn between them.
    pub bytes_uploaded: u64,
    /// Zero-allocation CPU frame-phase timings and render-bundle / pipeline telemetry.
    pub cpu: CpuFrameTimings,
}

impl Renderer {
    /// Exact GPU draw, culling, LOD, triangle, light, particle, and cache statistics from the most
    /// recently prepared frame.
    #[inline]
    pub fn stats(&self) -> RenderStats {
        self.stats
    }

    /// Accumulates telemetry from zero-copy external GPU draws (such as opt-in WebGPU compute
    /// `GpuParticleSystem` and `GpuSpringCloth`) into the current frame's [`RenderStats`].
    #[inline]
    pub fn add_external_stats(&mut self, draw_calls: u32, triangles: u64, particles: u32) {
        self.stats.draw_calls = self.stats.draw_calls.saturating_add(draw_calls);
        self.stats.triangles = self.stats.triangles.saturating_add(triangles);
        self.stats.particles = self.stats.particles.saturating_add(particles);
    }

    /// Immediately frees transient GPU render targets (`ShadowAtlas`, `TransmissionGrabChain`,
    /// and every offscreen view).
    ///
    /// They are reallocated lazily on the next frame that actually renders shadows or
    /// transmissive materials.
    pub fn release_transient_targets(&mut self) {
        self.shadow_atlas.release_atlas();
        self.transmission_grab = None;
        self.offscreen.release(&mut self.textures);
        self.release_gpu_cull_transient_targets();
    }

    /// Number of shadow-atlas slots rendered for the most recently prepared frame.
    pub fn shadow_count(&self) -> usize {
        self.shadow_count
    }

    /// Number of distinct hardware-instanced geometry batches currently cached.
    pub fn cached_batch_count(&self) -> usize {
        self.batches.len()
    }

    /// Number of scene textures currently uploaded to the GPU.
    pub fn cached_texture_count(&self) -> usize {
        self.textures.map.len()
    }

    /// Whether the `4096 × 4096` `Depth32Float` shadow atlas (`~64 MiB`) is currently allocated.
    #[inline]
    pub fn has_shadow_atlas(&self) -> bool {
        self.shadow_atlas.has_atlas()
    }

    /// Whether the mipmapped HDR [`crate::TransmissionGrabChain`] is currently allocated.
    #[inline]
    pub fn has_transmission_grab(&self) -> bool {
        self.transmission_grab.is_some()
    }

    /// Number of lazily-compiled pipelines in the internal `SkinnedMeshPass` (`0` when the
    /// `skinned` feature is disabled).
    #[inline]
    pub fn compiled_skinned_pipeline_count(&self) -> usize {
        #[cfg(feature = "skinned")]
        {
            self.skinned_pass
                .as_ref()
                .map_or(0, SkinnedMeshPass::compiled_pipeline_count)
        }
        #[cfg(not(feature = "skinned"))]
        {
            0
        }
    }

    /// Number of lazily-compiled pipelines in the internal `VatMeshPass` (`0` when the `vat`
    /// feature is disabled).
    #[inline]
    pub fn compiled_vat_pipeline_count(&self) -> usize {
        #[cfg(feature = "vat")]
        {
            self.vat_pass
                .as_ref()
                .map_or(0, VatMeshPass::compiled_pipeline_count)
        }
        #[cfg(not(feature = "vat"))]
        {
            0
        }
    }

    /// Total compiled GPU pipelines currently held across this renderer's passes.
    pub fn compiled_pipeline_count(&self) -> u32 {
        #[cfg(feature = "xr")]
        let xr_pipelines = self.hidden_area_mask.compiled_pipeline_count()
            + self.space_warp.compiled_pipeline_count();
        #[cfg(not(feature = "xr"))]
        let xr_pipelines = 0_usize;

        let total = self.mesh_shared.compiled_pipeline_count()
            + self.compiled_skinned_pipeline_count()
            + self.compiled_vat_pipeline_count()
            + self
                .shader_pass
                .as_ref()
                .map_or(0, crate::shader_pass::ShaderPass::cached_pipeline_count)
            + usize::from(self.shadow_pass.is_some())
            + usize::from(self.skybox.is_some())
            + self.atmosphere.compiled_pipeline_count()
            + self.offscreen.water.compiled_pipeline_count()
            + usize::from(self.sprites.is_some())
            + usize::from(self.lines.is_some())
            + self
                .points
                .as_ref()
                .map_or(0, crate::points::PointsPass::compiled_pipeline_count)
            + usize::from(self.ribbons.is_some())
            + xr_pipelines;
        total.min(u32::MAX as usize) as u32
    }

    /// Number of currently cached decoded [`relic_core::GeometryVideo`] VAT frames (`0` when the
    /// `vat` feature is disabled).
    #[cfg(not(feature = "vat"))]
    #[inline]
    pub fn cached_video_vat_count(&self) -> usize {
        0
    }

    pub(super) fn finalize_stats(
        &mut self,
        lighting: &SceneLighting,
        #[cfg(feature = "skinned")] skinned_items: &[SkinnedItem],
        shader_tri_counts: &[u64],
        cpu_phases: CpuPhaseSamples,
    ) {
        let mut draw_calls = 0_u32;
        let mut triangles = 0_u64;
        let mut pipeline_switches = 0_u32;
        let mut bind_group_switches = 0_u32;
        let mut vertex_buffer_switches = 0_u32;

        let batch_tris = |id: BatchId, batches: &BatchArena| -> u64 {
            batches.get_id(id).map_or(0, |b| b.tri_count)
        };

        // Shadow pass draw calls, triangles, and encoder state switches for dirty tiles.
        for slot in 0..self.shadow_count {
            if !self.shadow_cache.is_dirty(slot) {
                continue;
            }
            let mut shadow_pipe_bound = false;
            let mut prev_shadow_batch: Option<BatchId> = None;
            for d in &self.shadow_draws[slot] {
                let count = d.range.len() as u64;
                let tris = batch_tris(d.batch_id, &self.batches);
                if count > 0 && tris > 0 {
                    draw_calls = draw_calls.saturating_add(1);
                    triangles = triangles.saturating_add(tris * count);
                    if !shadow_pipe_bound {
                        pipeline_switches = pipeline_switches.saturating_add(1);
                        bind_group_switches = bind_group_switches.saturating_add(1);
                        shadow_pipe_bound = true;
                    }
                    if prev_shadow_batch != Some(d.batch_id) {
                        vertex_buffer_switches = vertex_buffer_switches.saturating_add(1);
                        prev_shadow_batch = Some(d.batch_id);
                    }
                }
            }
            #[cfg(feature = "skinned")]
            {
                let mut skinned_pipe_bound = false;
                for range in &self.skinned_shadow_draws[slot] {
                    for item in skinned_items.get(range.clone()).unwrap_or(&[]) {
                        if item.tri_count > 0 {
                            draw_calls = draw_calls.saturating_add(1);
                            triangles = triangles.saturating_add(item.tri_count);
                            if !skinned_pipe_bound {
                                pipeline_switches = pipeline_switches.saturating_add(1);
                                skinned_pipe_bound = true;
                            }
                            bind_group_switches = bind_group_switches.saturating_add(1);
                            vertex_buffer_switches = vertex_buffer_switches.saturating_add(1);
                        }
                    }
                }
            }
            #[cfg(feature = "vat")]
            {
                let mut vat_pipe_bound = false;
                for d in &self.vat_state.shadow_draws[slot] {
                    let count = d.range.len() as u64;
                    let tris = d.carrier.triangle_count();
                    if count > 0 && tris > 0 {
                        draw_calls = draw_calls.saturating_add(1);
                        triangles = triangles.saturating_add(tris * count);
                        if !vat_pipe_bound {
                            pipeline_switches = pipeline_switches.saturating_add(1);
                            vat_pipe_bound = true;
                        }
                        bind_group_switches = bind_group_switches.saturating_add(1);
                        vertex_buffer_switches = vertex_buffer_switches.saturating_add(1);
                    }
                }
            }
        }

        // Opaque camera-pass draws.
        {
            let mut prev_pipe = None;
            let mut prev_tex = None;
            let mut prev_batch = None;
            let mut mesh_bound = false;
            for d in &self.opaque_draws {
                let count = d.range.len() as u64;
                let tris = batch_tris(d.batch_id, &self.batches);
                if count > 0 && tris > 0 {
                    draw_calls = draw_calls.saturating_add(1);
                    triangles = triangles.saturating_add(tris * count);
                    if !mesh_bound {
                        bind_group_switches = bind_group_switches.saturating_add(2);
                        mesh_bound = true;
                    }
                    let pipe_key = (d.pipeline, d.profile);
                    if prev_pipe != Some(pipe_key) {
                        pipeline_switches = pipeline_switches.saturating_add(1);
                        prev_pipe = Some(pipe_key);
                    }
                    if prev_tex != Some(d.tex) {
                        bind_group_switches = bind_group_switches.saturating_add(1);
                        prev_tex = Some(d.tex);
                    }
                    if prev_batch != Some(d.batch_id) {
                        vertex_buffer_switches = vertex_buffer_switches.saturating_add(1);
                        prev_batch = Some(d.batch_id);
                    }
                }
            }
        }
        #[cfg(feature = "vat")]
        {
            let mut prev_pipe = None;
            let mut prev_tex = None;
            let mut prev_carrier = None;
            for d in &self.vat_state.opaque_draws {
                let count = d.range.len() as u64;
                let tris = d.carrier.triangle_count();
                if count > 0 && tris > 0 {
                    draw_calls = draw_calls.saturating_add(1);
                    triangles = triangles.saturating_add(tris * count);
                    let pipe_key = (d.pipeline, d.eval_mode);
                    if prev_pipe != Some(pipe_key) {
                        pipeline_switches = pipeline_switches.saturating_add(1);
                        prev_pipe = Some(pipe_key);
                    }
                    if prev_tex != Some((d.source_slot, d.tex)) {
                        bind_group_switches = bind_group_switches.saturating_add(1);
                        prev_tex = Some((d.source_slot, d.tex));
                    }
                    if prev_carrier != Some(d.carrier) {
                        vertex_buffer_switches = vertex_buffer_switches.saturating_add(1);
                        prev_carrier = Some(d.carrier);
                    }
                }
            }
        }
        #[cfg(feature = "skinned")]
        {
            let mut prev_pipe = None;
            for item in skinned_items.iter().take(self.opaque_skinned_count) {
                if item.tri_count > 0 {
                    draw_calls = draw_calls.saturating_add(1);
                    triangles = triangles.saturating_add(item.tri_count);
                    if prev_pipe != Some(item.pipeline) {
                        pipeline_switches = pipeline_switches.saturating_add(1);
                        prev_pipe = Some(item.pipeline);
                    }
                    bind_group_switches = bind_group_switches.saturating_add(1);
                    vertex_buffer_switches = vertex_buffer_switches.saturating_add(1);
                }
            }
        }
        for &tris in shader_tri_counts.iter().take(self.opaque_shader_count) {
            if tris > 0 {
                draw_calls = draw_calls.saturating_add(1);
                triangles = triangles.saturating_add(tris);
                pipeline_switches = pipeline_switches.saturating_add(1);
                bind_group_switches = bind_group_switches.saturating_add(1);
                vertex_buffer_switches = vertex_buffer_switches.saturating_add(1);
            }
        }
        let opaque_lines = self.opaque_line_draws.len() as u32;
        if opaque_lines > 0 {
            draw_calls = draw_calls.saturating_add(opaque_lines);
            pipeline_switches = pipeline_switches.saturating_add(1);
            bind_group_switches = bind_group_switches.saturating_add(1);
            vertex_buffer_switches = vertex_buffer_switches.saturating_add(1);
        }
        #[cfg(feature = "wide-lines")]
        {
            let wide_opaque = self.wide_lines.opaque_draw_count();
            if wide_opaque > 0 {
                draw_calls = draw_calls.saturating_add(wide_opaque);
                pipeline_switches = pipeline_switches.saturating_add(1);
                bind_group_switches = bind_group_switches.saturating_add(1);
                vertex_buffer_switches = vertex_buffer_switches.saturating_add(1);
            }
        }
        #[cfg(feature = "terrain-clipmaps")]
        if let Some(terrain) = &self.terrain {
            let terrain_draws = terrain.draw_count();
            if terrain_draws > 0 {
                draw_calls = draw_calls.saturating_add(terrain_draws);
                triangles = triangles.saturating_add(u64::from(terrain.triangle_count()));
                pipeline_switches = pipeline_switches.saturating_add(1);
                bind_group_switches = bind_group_switches.saturating_add(1);
                vertex_buffer_switches = vertex_buffer_switches.saturating_add(1);
            }
        }
        #[cfg(feature = "grass-blades")]
        if let Some(grass) = &self.grass {
            let grass_draws = grass.draw_count();
            if grass_draws > 0 {
                draw_calls = draw_calls.saturating_add(grass_draws);
                triangles = triangles.saturating_add(grass.triangle_count());
                pipeline_switches = pipeline_switches.saturating_add(1);
                bind_group_switches = bind_group_switches.saturating_add(1);
                vertex_buffer_switches = vertex_buffer_switches.saturating_add(1);
            }
        }
        #[cfg(feature = "dust-motes")]
        if let Some(dust_motes) = &self.dust_motes {
            let mote_draws = dust_motes.draw_count();
            if mote_draws > 0 {
                draw_calls = draw_calls.saturating_add(mote_draws);
                triangles = triangles.saturating_add(dust_motes.triangle_count());
                pipeline_switches = pipeline_switches.saturating_add(1);
                bind_group_switches = bind_group_switches.saturating_add(1);
                vertex_buffer_switches = vertex_buffer_switches.saturating_add(1);
            }
        }
        if self.backdrop.is_active() {
            draw_calls = draw_calls.saturating_add(1);
            triangles = triangles.saturating_add(1);
            pipeline_switches = pipeline_switches.saturating_add(1);
            bind_group_switches = bind_group_switches.saturating_add(1);
        }

        // Back-to-front sorted refractive transmission draws.
        {
            let mut prev_pipe = None;
            let mut prev_tex = None;
            let mut prev_batch = None;
            let mut mesh_bound = false;
            for draw in &self.transmissive_draws {
                match draw {
                    TransmissiveDraw::Mesh(d) => {
                        let count = d.range.len() as u64;
                        let tris = batch_tris(d.batch_id, &self.batches);
                        if count > 0 && tris > 0 {
                            draw_calls = draw_calls.saturating_add(1);
                            triangles = triangles.saturating_add(tris * count);
                            if !mesh_bound {
                                bind_group_switches = bind_group_switches.saturating_add(2);
                                mesh_bound = true;
                            }
                            let pipe_key = (d.pipeline, d.profile);
                            if prev_pipe != Some(pipe_key) {
                                pipeline_switches = pipeline_switches.saturating_add(1);
                                prev_pipe = Some(pipe_key);
                            }
                            if prev_tex != Some(d.tex) {
                                bind_group_switches = bind_group_switches.saturating_add(1);
                                prev_tex = Some(d.tex);
                            }
                            if prev_batch != Some(d.batch_id) {
                                vertex_buffer_switches = vertex_buffer_switches.saturating_add(1);
                                prev_batch = Some(d.batch_id);
                            }
                        }
                    }
                    #[cfg(feature = "vat")]
                    TransmissiveDraw::Vat(d) => {
                        let count = d.range.len() as u64;
                        let tris = d.carrier.triangle_count();
                        if count > 0 && tris > 0 {
                            draw_calls = draw_calls.saturating_add(1);
                            triangles = triangles.saturating_add(tris * count);
                            prev_pipe = None;
                            prev_tex = None;
                            prev_batch = None;
                            mesh_bound = false;
                            pipeline_switches = pipeline_switches.saturating_add(1);
                            bind_group_switches = bind_group_switches.saturating_add(2);
                            vertex_buffer_switches = vertex_buffer_switches.saturating_add(1);
                        }
                    }
                    #[cfg(feature = "skinned")]
                    TransmissiveDraw::Skinned(range) => {
                        prev_pipe = None;
                        prev_tex = None;
                        prev_batch = None;
                        mesh_bound = false;
                        for item in skinned_items.get(range.clone()).unwrap_or(&[]) {
                            if item.tri_count > 0 {
                                draw_calls = draw_calls.saturating_add(1);
                                triangles = triangles.saturating_add(item.tri_count);
                                pipeline_switches = pipeline_switches.saturating_add(1);
                                bind_group_switches = bind_group_switches.saturating_add(1);
                                vertex_buffer_switches = vertex_buffer_switches.saturating_add(1);
                            }
                        }
                    }
                }
            }
        }

        // Back-to-front sorted transparent draws.
        {
            let mut prev_pipe = None;
            let mut prev_tex = None;
            let mut prev_batch = None;
            let mut mesh_bound = false;
            for draw in &self.sorted_draws {
                match draw {
                    SortedDraw::Mesh(d) => {
                        let count = d.range.len() as u64;
                        let tris = batch_tris(d.batch_id, &self.batches);
                        if count > 0 && tris > 0 {
                            draw_calls = draw_calls.saturating_add(1);
                            triangles = triangles.saturating_add(tris * count);
                            if !mesh_bound {
                                bind_group_switches = bind_group_switches.saturating_add(2);
                                mesh_bound = true;
                            }
                            let pipe_key = (d.pipeline, d.profile);
                            if prev_pipe != Some(pipe_key) {
                                pipeline_switches = pipeline_switches.saturating_add(1);
                                prev_pipe = Some(pipe_key);
                            }
                            if prev_tex != Some(d.tex) {
                                bind_group_switches = bind_group_switches.saturating_add(1);
                                prev_tex = Some(d.tex);
                            }
                            if prev_batch != Some(d.batch_id) {
                                vertex_buffer_switches = vertex_buffer_switches.saturating_add(1);
                                prev_batch = Some(d.batch_id);
                            }
                        }
                    }
                    #[cfg(feature = "vat")]
                    SortedDraw::Vat(d) => {
                        let count = d.range.len() as u64;
                        let tris = d.carrier.triangle_count();
                        if count > 0 && tris > 0 {
                            draw_calls = draw_calls.saturating_add(1);
                            triangles = triangles.saturating_add(tris * count);
                            prev_pipe = None;
                            prev_tex = None;
                            prev_batch = None;
                            mesh_bound = false;
                            pipeline_switches = pipeline_switches.saturating_add(1);
                            bind_group_switches = bind_group_switches.saturating_add(2);
                            vertex_buffer_switches = vertex_buffer_switches.saturating_add(1);
                        }
                    }
                    #[cfg(feature = "skinned")]
                    SortedDraw::Skinned(range) => {
                        prev_pipe = None;
                        prev_tex = None;
                        prev_batch = None;
                        mesh_bound = false;
                        for item in skinned_items.get(range.clone()).unwrap_or(&[]) {
                            if item.tri_count > 0 {
                                draw_calls = draw_calls.saturating_add(1);
                                triangles = triangles.saturating_add(item.tri_count);
                                pipeline_switches = pipeline_switches.saturating_add(1);
                                bind_group_switches = bind_group_switches.saturating_add(1);
                                vertex_buffer_switches = vertex_buffer_switches.saturating_add(1);
                            }
                        }
                    }
                    SortedDraw::Shader(range) => {
                        prev_pipe = None;
                        prev_tex = None;
                        prev_batch = None;
                        mesh_bound = false;
                        for &tris in shader_tri_counts.get(range.clone()).unwrap_or(&[]) {
                            if tris > 0 {
                                draw_calls = draw_calls.saturating_add(1);
                                triangles = triangles.saturating_add(tris);
                                pipeline_switches = pipeline_switches.saturating_add(1);
                                bind_group_switches = bind_group_switches.saturating_add(1);
                                vertex_buffer_switches = vertex_buffer_switches.saturating_add(1);
                            }
                        }
                    }
                    SortedDraw::Sprite(prim) => {
                        let count = prim.range.len() as u64;
                        if count > 0 {
                            draw_calls = draw_calls.saturating_add(1);
                            triangles = triangles.saturating_add(count * 2);
                            prev_pipe = None;
                            prev_tex = None;
                            prev_batch = None;
                            mesh_bound = false;
                            pipeline_switches = pipeline_switches.saturating_add(1);
                            bind_group_switches = bind_group_switches.saturating_add(1);
                            vertex_buffer_switches = vertex_buffer_switches.saturating_add(1);
                        }
                    }
                }
            }
        }

        let trans_lines = self.transparent_line_draws.len() as u32;
        if trans_lines > 0 {
            draw_calls = draw_calls.saturating_add(trans_lines);
            pipeline_switches = pipeline_switches.saturating_add(1);
            bind_group_switches = bind_group_switches.saturating_add(1);
            vertex_buffer_switches = vertex_buffer_switches.saturating_add(1);
        }
        #[cfg(feature = "wide-lines")]
        {
            let wide_trans = self.wide_lines.transparent_draw_count();
            if wide_trans > 0 {
                draw_calls = draw_calls.saturating_add(wide_trans);
                pipeline_switches = pipeline_switches.saturating_add(1);
                bind_group_switches = bind_group_switches.saturating_add(1);
                vertex_buffer_switches = vertex_buffer_switches.saturating_add(1);
            }
        }
        if !self.points_draws.is_empty() {
            let mut any_points = false;
            for d in &self.points_draws {
                let count = d.range.len() as u64;
                if count > 0 {
                    draw_calls = draw_calls.saturating_add(1);
                    triangles = triangles.saturating_add(count * 2);
                    any_points = true;
                    bind_group_switches = bind_group_switches.saturating_add(1);
                }
            }
            if any_points {
                pipeline_switches = pipeline_switches.saturating_add(1);
                vertex_buffer_switches = vertex_buffer_switches.saturating_add(1);
            }
        }
        if !self.ribbon_verts.is_empty() {
            draw_calls = draw_calls.saturating_add(1);
            triangles = triangles.saturating_add((self.ribbon_verts.len() / 3) as u64);
            pipeline_switches = pipeline_switches.saturating_add(1);
            bind_group_switches = bind_group_switches.saturating_add(1);
            vertex_buffer_switches = vertex_buffer_switches.saturating_add(1);
        }

        // Dynamic per-frame GPU buffer upload volume (uniforms, lights, shadows, instances, prims).
        let active_lights = lighting.lights.len().min(MAX_LIGHTS) as u64;
        let mut bytes_uploaded = (std::mem::size_of::<SceneUniforms>() as u64)
            .saturating_add(active_lights.saturating_mul(80))
            .saturating_add(
                (self.shadow_count as u64).saturating_mul(std::mem::size_of::<glam::Mat4>() as u64),
            );
        for &batch_id in &self.batch_order {
            // Taken, so that a second eye sharing the upload does not count it again.
            if let Some(batch) = self.batches.get_id_mut(batch_id) {
                bytes_uploaded =
                    bytes_uploaded.saturating_add(std::mem::take(&mut batch.written_bytes));
            }
        }
        bytes_uploaded = bytes_uploaded
            .saturating_add(
                u64::from(self.stats.uploaded_instances)
                    .saturating_mul(std::mem::size_of::<InstanceData>() as u64),
            )
            .saturating_add(
                (self.sprite_instances.len() as u64)
                    .saturating_mul(std::mem::size_of::<SpriteInstance>() as u64),
            )
            .saturating_add(
                (self.line_verts.len() as u64)
                    .saturating_mul(std::mem::size_of::<LineVertex>() as u64),
            )
            .saturating_add(
                (self.point_instances.len() as u64)
                    .saturating_mul(std::mem::size_of::<PointInstance>() as u64),
            )
            .saturating_add(
                (self.ribbon_verts.len() as u64)
                    .saturating_mul(std::mem::size_of::<RibbonVertex>() as u64),
            );

        self.stats.draw_calls = draw_calls;
        self.stats.triangles = triangles;
        self.stats.pipeline_switches = pipeline_switches;
        self.stats.bind_group_switches = bind_group_switches;
        self.stats.vertex_buffer_switches = vertex_buffer_switches;
        self.stats.bytes_uploaded = bytes_uploaded;
        self.stats.active_lights = active_lights as u32;
        self.stats.shadow_tiles = self.shadow_count as u32;
        self.stats.cached_shadow_tiles = self.shadow_cache.cached_count() as u32;
        self.stats.render_bundle_replays = u32::from(self.opaque_bundle.is_active());
        self.stats.particles = self
            .retained_prims
            .active_point_count(self.point_instances.len());
        self.stats.sprites = self.sprite_instances.len() as u32;
        self.stats.lines = self
            .retained_prims
            .active_line_segments(self.line_verts.len());
        #[cfg(feature = "wide-lines")]
        {
            self.stats.lines = self
                .stats
                .lines
                .saturating_add(self.wide_lines.segment_count());
        }
        self.stats.cached_batches = self.batches.len() as u32;
        self.stats.cached_textures = self.textures.map.len() as u32;
        let (mut compressed, mut bytes) = (0_u32, 0_u64);
        for texture in self.textures.map.values() {
            compressed += u32::from(texture.value.compressed_format().is_some());
            bytes = bytes.saturating_add(texture.value.byte_size());
        }
        self.stats.compressed_textures = compressed;
        self.stats.texture_bytes = bytes;
        self.stats.missing_textures = self.textures.missing();
        self.stats.cpu = CpuFrameTimings {
            prepare_us: cpu_phases.prepare_us,
            graph_us: cpu_phases.graph_us,
            collect_us: cpu_phases.collect_us,
            sort_us: cpu_phases.sort_us,
            shadow_cull_us: cpu_phases.shadow_cull_us,
            cull_us: cpu_phases.cull_us,
            upload_us: cpu_phases.upload_us,
            encode_us: 0,
            opaque_bundle_hit: self.opaque_bundle.is_active(),
            compiled_pipelines: self.compiled_pipeline_count(),
        };
        self.offscreen.fold_stats(&mut self.stats);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_frame_timings_defaults_and_clock_are_zero_alloc_and_monotonic() {
        let stats = RenderStats::default();
        assert_eq!(stats.cpu, CpuFrameTimings::default());
        assert_eq!(stats.cpu.prepare_us, 0);
        assert_eq!(stats.cpu.graph_us, 0);
        assert_eq!(stats.cpu.collect_us, 0);
        assert_eq!(stats.cpu.sort_us, 0);
        assert_eq!(stats.cpu.shadow_cull_us, 0);
        assert_eq!(stats.cpu.cull_us, 0);
        assert_eq!(stats.cpu.upload_us, 0);
        assert_eq!(stats.cpu.encode_us, 0);
        assert!(!stats.cpu.opaque_bundle_hit);
        assert_eq!(stats.cpu.compiled_pipelines, 0);
        assert_eq!(stats.pipeline_switches, 0);
        assert_eq!(stats.bind_group_switches, 0);
        assert_eq!(stats.vertex_buffer_switches, 0);
        assert_eq!(stats.bytes_uploaded, 0);

        let start = FrameClock::start();
        let mut phase = start;
        let lap1 = phase.lap();
        let lap2 = phase.lap();
        let total = start.elapsed_to(phase);
        assert!(total >= lap1.saturating_add(lap2).saturating_sub(1));
        let t1 = start.elapsed_us();
        let t2 = start.elapsed_us();
        assert!(t2 >= t1);
    }
}
