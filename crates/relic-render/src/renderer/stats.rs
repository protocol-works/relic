//! Per-frame [`RenderStats`] tallying for [`Renderer`].

use crate::mesh::{MAX_LIGHTS, SceneLighting};
#[cfg(feature = "skinned")]
use crate::skinned::SkinnedMeshPass;
#[cfg(feature = "vat")]
use crate::vat::VatMeshPass;

#[cfg(feature = "skinned")]
use super::SkinnedItem;
use super::{FastHashMap, GeoBatch, GeoKey, Renderer, SortedDraw, TransmissiveDraw};

/// Zero-allocation CPU frame-phase timings (in microseconds) and frame-level cache telemetry
/// recorded on [`RenderStats::cpu`].
///
/// On `wasm32`, wall-clock timing fields (`prepare_us`, `cull_us`, `upload_us`, `encode_us`)
/// remain `0` because `std::time::Instant` is unavailable without a browser clock dependency.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuFrameTimings {
    /// Total CPU time spent in `Renderer::prepare` / `prepare_for` (µs).
    pub prepare_us: u64,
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
        cpu_phases: (u64, u64, u64),
    ) {
        let mut draw_calls = 0_u32;
        let mut triangles = 0_u64;

        let batch_tris = |key: &GeoKey, batches: &FastHashMap<GeoKey, GeoBatch>| -> u64 {
            batches
                .get(key)
                .map_or(0, |b| (b.mesh.indices.len() / 3) as u64)
        };

        // Shadow pass draw calls & triangles, of the tiles that are drawn again.
        for slot in 0..self.shadow_count {
            if !self.shadow_cache.is_dirty(slot) {
                continue;
            }
            for d in &self.shadow_draws[slot] {
                let count = d.range.len() as u64;
                let tris = batch_tris(&d.key, &self.batches);
                if count > 0 && tris > 0 {
                    draw_calls = draw_calls.saturating_add(1);
                    triangles = triangles.saturating_add(tris * count);
                }
            }
            #[cfg(feature = "skinned")]
            for range in &self.skinned_shadow_draws[slot] {
                for item in skinned_items.get(range.clone()).unwrap_or(&[]) {
                    if item.tri_count > 0 {
                        draw_calls = draw_calls.saturating_add(1);
                        triangles = triangles.saturating_add(item.tri_count);
                    }
                }
            }
            #[cfg(feature = "vat")]
            for d in &self.vat_state.shadow_draws[slot] {
                let count = d.range.len() as u64;
                let tris = d.carrier.triangle_count();
                if count > 0 && tris > 0 {
                    draw_calls = draw_calls.saturating_add(1);
                    triangles = triangles.saturating_add(tris * count);
                }
            }
        }

        // Opaque camera-pass draws.
        for d in &self.opaque_draws {
            let count = d.range.len() as u64;
            let tris = batch_tris(&d.key, &self.batches);
            if count > 0 && tris > 0 {
                draw_calls = draw_calls.saturating_add(1);
                triangles = triangles.saturating_add(tris * count);
            }
        }
        #[cfg(feature = "vat")]
        for d in &self.vat_state.opaque_draws {
            let count = d.range.len() as u64;
            let tris = d.carrier.triangle_count();
            if count > 0 && tris > 0 {
                draw_calls = draw_calls.saturating_add(1);
                triangles = triangles.saturating_add(tris * count);
            }
        }
        #[cfg(feature = "skinned")]
        for item in skinned_items.iter().take(self.opaque_skinned_count) {
            if item.tri_count > 0 {
                draw_calls = draw_calls.saturating_add(1);
                triangles = triangles.saturating_add(item.tri_count);
            }
        }
        for &tris in shader_tri_counts.iter().take(self.opaque_shader_count) {
            if tris > 0 {
                draw_calls = draw_calls.saturating_add(1);
                triangles = triangles.saturating_add(tris);
            }
        }
        draw_calls = draw_calls.saturating_add(self.opaque_line_draws.len() as u32);
        #[cfg(feature = "wide-lines")]
        {
            draw_calls = draw_calls.saturating_add(self.wide_lines.opaque_draw_count());
        }
        #[cfg(feature = "terrain-clipmaps")]
        if let Some(terrain) = &self.terrain {
            draw_calls = draw_calls.saturating_add(terrain.draw_count());
            triangles = triangles.saturating_add(u64::from(terrain.triangle_count()));
        }
        #[cfg(feature = "grass-blades")]
        if let Some(grass) = &self.grass {
            draw_calls = draw_calls.saturating_add(grass.draw_count());
            triangles = triangles.saturating_add(grass.triangle_count());
        }
        #[cfg(feature = "dust-motes")]
        if let Some(dust_motes) = &self.dust_motes {
            draw_calls = draw_calls.saturating_add(dust_motes.draw_count());
            triangles = triangles.saturating_add(dust_motes.triangle_count());
        }
        if self.backdrop.is_active() {
            draw_calls = draw_calls.saturating_add(1);
            triangles = triangles.saturating_add(1);
        }

        // Back-to-front sorted refractive transmission draws.
        for draw in &self.transmissive_draws {
            match draw {
                TransmissiveDraw::Mesh(d) => {
                    let count = d.range.len() as u64;
                    let tris = batch_tris(&d.key, &self.batches);
                    if count > 0 && tris > 0 {
                        draw_calls = draw_calls.saturating_add(1);
                        triangles = triangles.saturating_add(tris * count);
                    }
                }
                #[cfg(feature = "vat")]
                TransmissiveDraw::Vat(d) => {
                    let count = d.range.len() as u64;
                    let tris = d.carrier.triangle_count();
                    if count > 0 && tris > 0 {
                        draw_calls = draw_calls.saturating_add(1);
                        triangles = triangles.saturating_add(tris * count);
                    }
                }
                #[cfg(feature = "skinned")]
                TransmissiveDraw::Skinned(range) => {
                    for item in skinned_items.get(range.clone()).unwrap_or(&[]) {
                        if item.tri_count > 0 {
                            draw_calls = draw_calls.saturating_add(1);
                            triangles = triangles.saturating_add(item.tri_count);
                        }
                    }
                }
            }
        }

        // Back-to-front sorted transparent draws.
        for draw in &self.sorted_draws {
            match draw {
                SortedDraw::Mesh(d) => {
                    let count = d.range.len() as u64;
                    let tris = batch_tris(&d.key, &self.batches);
                    if count > 0 && tris > 0 {
                        draw_calls = draw_calls.saturating_add(1);
                        triangles = triangles.saturating_add(tris * count);
                    }
                }
                #[cfg(feature = "vat")]
                SortedDraw::Vat(d) => {
                    let count = d.range.len() as u64;
                    let tris = d.carrier.triangle_count();
                    if count > 0 && tris > 0 {
                        draw_calls = draw_calls.saturating_add(1);
                        triangles = triangles.saturating_add(tris * count);
                    }
                }
                #[cfg(feature = "skinned")]
                SortedDraw::Skinned(range) => {
                    for item in skinned_items.get(range.clone()).unwrap_or(&[]) {
                        if item.tri_count > 0 {
                            draw_calls = draw_calls.saturating_add(1);
                            triangles = triangles.saturating_add(item.tri_count);
                        }
                    }
                }
                SortedDraw::Shader(range) => {
                    for &tris in shader_tri_counts.get(range.clone()).unwrap_or(&[]) {
                        if tris > 0 {
                            draw_calls = draw_calls.saturating_add(1);
                            triangles = triangles.saturating_add(tris);
                        }
                    }
                }
                SortedDraw::Sprite(prim) => {
                    let count = prim.range.len() as u64;
                    if count > 0 {
                        draw_calls = draw_calls.saturating_add(1);
                        triangles = triangles.saturating_add(count * 2);
                    }
                }
            }
        }

        draw_calls = draw_calls.saturating_add(self.transparent_line_draws.len() as u32);
        #[cfg(feature = "wide-lines")]
        {
            draw_calls = draw_calls.saturating_add(self.wide_lines.transparent_draw_count());
        }
        for d in &self.points_draws {
            let count = d.range.len() as u64;
            if count > 0 {
                draw_calls = draw_calls.saturating_add(1);
                triangles = triangles.saturating_add(count * 2);
            }
        }
        if !self.ribbon_verts.is_empty() {
            draw_calls = draw_calls.saturating_add(1);
            triangles = triangles.saturating_add((self.ribbon_verts.len() / 3) as u64);
        }

        self.stats.draw_calls = draw_calls;
        self.stats.triangles = triangles;
        self.stats.active_lights = lighting.lights.len().min(MAX_LIGHTS) as u32;
        self.stats.shadow_tiles = self.shadow_count as u32;
        self.stats.cached_shadow_tiles = self.shadow_cache.cached_count() as u32;
        self.stats.render_bundle_replays = u32::from(self.opaque_bundle.is_active());
        self.stats.particles = self.point_instances.len() as u32;
        self.stats.sprites = self.sprite_instances.len() as u32;
        self.stats.lines = (self.line_verts.len() / 2) as u32;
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
            prepare_us: cpu_phases.0,
            cull_us: cpu_phases.1,
            upload_us: cpu_phases.2,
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
        assert_eq!(stats.cpu.cull_us, 0);
        assert_eq!(stats.cpu.upload_us, 0);
        assert_eq!(stats.cpu.encode_us, 0);
        assert!(!stats.cpu.opaque_bundle_hit);
        assert_eq!(stats.cpu.compiled_pipelines, 0);

        let clock = FrameClock::start();
        let t1 = clock.elapsed_us();
        let t2 = clock.elapsed_us();
        assert!(t2 >= t1);
    }
}
