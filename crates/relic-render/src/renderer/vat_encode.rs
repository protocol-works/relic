//! Zero-compute [`VatMeshPass`] collection, [`GeometryVideo`] GPU texture LRU/in-place cache,
//! instanced batch coalescing, shadow-slot frustum assignment, and draw helpers for [`Renderer`].

mod lightmap;

use std::ops::Range;
use std::sync::Arc;

use glam::Mat4;
use relic_core::{
    Aabb, Frustum, GeometryVideo, GeometryVideoDecodeScratch, NodeId, Scene, VatSource,
    transform_aabb,
};

use super::{
    Bounds, EVICT_AFTER_FRAMES, FastHashMap, MatTexId, Renderer, SortedItem, SortedKind,
    TransmissiveItem, TransmissiveKind, mesh_pipeline_key,
};
use crate::mesh::instance_ext::{decode_lod_fade, decode_shadow_mode, unpack_ao_and_glints};
use crate::mesh::{InstanceData, MeshPipelineKey};
use crate::shadow::MAX_SHADOW_MAPS;
use crate::texture::{GpuFilterMode, GpuTexture2D, GpuTextureDesc, GpuWrapMode};
use crate::vat::{VatCarrierKey, VatEvalMode, VatFragmentProfile, VatMeshPass, VatUniforms};

/// Default projected control-cell angular size (in radians, ~`0.7°`) below which a distant VAT
/// mesh automatically drops from 16-tap Catmull-Rom bicubic to 4-tap bilinear vertex evaluation.
pub(super) const DEFAULT_VAT_BILINEAR_ANGULAR_THRESHOLD: f32 = 0.012;

pub(super) use lightmap::VatLightmapUvs;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct VideoVatCacheKey {
    video_ptr: usize,
    tick: i64,
    cut: u16,
}

#[derive(Debug)]
struct CachedVideoVatTexture {
    key: VideoVatCacheKey,
    /// Number of the decode `gpu_tex` holds, renewed whenever it is written.
    decode: u64,
    _keep_alive: Arc<GeometryVideo>,
    gpu_tex: GpuTexture2D,
    last_used_frame: u64,
}

/// Frame-epoch GPU cache of decoded dual-tile 16-bit `(2 * cols) × rows` [`GeometryVideo`] VAT
/// textures.
///
/// Multiple [`relic_core::VatMesh`] instances sharing an `Arc<GeometryVideo>` at `(time, cutoff)`
/// within a frame decode and upload only once. On subsequent frames, stale slots of matching
/// `(2 * cols, rows)` dimensions are updated in place via [`GpuTexture2D::update_rgba8`] so steady
/// 60–120 FPS playback performs zero `wgpu::Texture` or `wgpu::BindGroup` allocations.
#[derive(Debug, Default)]
pub(super) struct DecodedVideoVatCache {
    entries: Vec<CachedVideoVatTexture>,
    /// Number of the last decode.
    decodes: u64,
    decode_scratch: GeometryVideoDecodeScratch,
    rgba_scratch: Vec<u8>,
}

impl DecodedVideoVatCache {
    /// The source holding `video` at `(time, frequency_cutoff)`, decoded and uploaded if needed.
    pub(super) fn resolve(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        video: &Arc<GeometryVideo>,
        time: f32,
        frequency_cutoff: f32,
        frame: u64,
    ) -> ResolvedVatSourceKey {
        let (tick, cut) = video.quantized_playback_key(time, frequency_cutoff);
        let key = VideoVatCacheKey {
            video_ptr: Arc::as_ptr(video) as usize,
            tick,
            cut,
        };

        if let Some(hit_idx) = self.entries.iter().position(|e| e.key == key) {
            let hit = &mut self.entries[hit_idx];
            hit.last_used_frame = frame;
            return ResolvedVatSourceKey::VideoCache {
                index: hit_idx,
                decode: hit.decode,
            };
        }

        let (w, h) = video.decode_vat_rgba8_into(
            time,
            frequency_cutoff,
            &mut self.decode_scratch,
            &mut self.rgba_scratch,
        );
        self.decodes += 1;
        let decode = self.decodes;

        let reuse_idx = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                e.last_used_frame < frame && e.gpu_tex.width() == w && e.gpu_tex.height() == h
            })
            .min_by_key(|(_, e)| e.last_used_frame)
            .map(|(idx, _)| idx);

        if let Some(idx) = reuse_idx {
            let slot = &mut self.entries[idx];
            slot.gpu_tex.update_rgba8(queue, &self.rgba_scratch);
            slot.key = key;
            slot.decode = decode;
            slot._keep_alive = Arc::clone(video);
            slot.last_used_frame = frame;
            return ResolvedVatSourceKey::VideoCache { index: idx, decode };
        }

        let desc = GpuTextureDesc::linear(w, h)
            .with_label("relic-video-vat-texture")
            .with_wrap(GpuWrapMode::ClampToEdge)
            .with_filter(GpuFilterMode::Nearest);
        let gpu_tex = GpuTexture2D::new(device, queue, desc, &self.rgba_scratch);
        let index = self.entries.len();
        self.entries.push(CachedVideoVatTexture {
            key,
            decode,
            _keep_alive: Arc::clone(video),
            gpu_tex,
            last_used_frame: frame,
        });
        ResolvedVatSourceKey::VideoCache { index, decode }
    }

    #[inline]
    pub(super) fn view(&self, index: usize) -> Option<&wgpu::TextureView> {
        self.entries.get(index).map(|e| e.gpu_tex.view())
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(super) fn evict_stale(&mut self, frame: u64) {
        self.entries
            .retain(|e| e.last_used_frame + EVICT_AFTER_FRAMES >= frame);
    }
}

/// The positions a VAT source slot holds: equal keys mean equal positions, in any view or scene.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum ResolvedVatSourceKey {
    SceneTexture {
        content_id: u64,
        cols: u32,
        rows: u32,
        min_bits: [u32; 3],
        max_bits: [u32; 3],
    },
    /// An entry of the [`DecodedVideoVatCache`], which is written again in place, and the number
    /// of the decode it holds.
    VideoCache { index: usize, decode: u64 },
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct VatDraw {
    pub(super) source_slot: usize,
    pub(super) carrier: VatCarrierKey,
    pub(super) range: Range<u32>,
    pub(super) pipeline: MeshPipelineKey,
    pub(super) tex: MatTexId,
    pub(super) eval_mode: VatEvalMode,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct VatShadowDraw {
    pub(super) source_slot: usize,
    pub(super) carrier: VatCarrierKey,
    pub(super) double_sided: bool,
    pub(super) range: Range<u32>,
    pub(super) eval_mode: VatEvalMode,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct VatOutlineDraw {
    pub(super) source_slot: usize,
    pub(super) carrier: VatCarrierKey,
    pub(super) range: Range<u32>,
    pub(super) eval_mode: VatEvalMode,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct VatItem {
    pub(super) source_slot: usize,
    pub(super) carrier: VatCarrierKey,
    pub(super) instance: InstanceData,
    pub(super) pipeline: MeshPipelineKey,
    pub(super) tex: MatTexId,
    pub(super) double_sided: bool,
    pub(super) cast_shadow: bool,
    pub(super) frustum_culled: bool,
    pub(super) world_aabb: Option<Aabb>,
    pub(super) outlined: bool,
    pub(super) eval_mode: VatEvalMode,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct AssignedVatCaster {
    pub(super) source_slot: usize,
    pub(super) carrier: VatCarrierKey,
    pub(super) double_sided: bool,
    pub(super) inst_idx: u32,
    pub(super) frustum_culled: bool,
    pub(super) world_aabb: Option<Aabb>,
    pub(super) eval_mode: VatEvalMode,
}

#[derive(Debug)]
pub(super) struct VatFrameState {
    pub(super) sources: Vec<(ResolvedVatSourceKey, VatUniforms)>,
    pub(super) source_slots: FastHashMap<ResolvedVatSourceKey, usize>,
    pub(super) instances: Vec<InstanceData>,
    pub(super) opaque_draws: Vec<VatDraw>,
    pub(super) shadow_draws: [Vec<VatShadowDraw>; MAX_SHADOW_MAPS],
    pub(super) outline_draws: Vec<VatOutlineDraw>,
}

impl Default for VatFrameState {
    fn default() -> Self {
        Self {
            sources: Vec::new(),
            source_slots: FastHashMap::default(),
            instances: Vec::new(),
            opaque_draws: Vec::new(),
            shadow_draws: std::array::from_fn(|_| Vec::new()),
            outline_draws: Vec::new(),
        }
    }
}

impl VatFrameState {
    pub(super) fn reset(&mut self) {
        self.sources.clear();
        self.source_slots.clear();
        self.instances.clear();
        self.opaque_draws.clear();
        for s in &mut self.shadow_draws {
            s.clear();
        }
        self.outline_draws.clear();
    }

    fn intern_source(&mut self, key: ResolvedVatSourceKey, uniforms: VatUniforms) -> usize {
        if let Some(&slot) = self.source_slots.get(&key) {
            return slot;
        }
        let slot = self.sources.len();
        self.sources.push((key, uniforms));
        self.source_slots.insert(key, slot);
        slot
    }
}

/// Classifies the [`VatFragmentProfile`] that `entry` will use at draw time for pre-warming.
pub(super) fn vat_fragment_profile_for_entry(
    entry: &relic_core::VatMeshEntry,
    pipeline: MeshPipelineKey,
) -> VatFragmentProfile {
    let inst = InstanceData::for_material(
        &entry.material,
        entry.receive_shadow,
        glam::Vec3::ZERO,
        (glam::Vec3::ONE, glam::Vec3::ONE),
        glam::Quat::IDENTITY,
    );
    let has_tex = entry.material.albedo_map.is_some()
        || entry.material.normal_map.is_some()
        || entry.material.roughness_map.is_some()
        || entry.material.emissive_map.is_some()
        || entry.material.ao_map.is_some()
        || entry.lightmap.is_some()
        || entry.material.has_surface_detail();
    vat_fragment_profile(&inst, pipeline, has_tex)
}

/// Classifies the leanest exact [`VatFragmentProfile`] for a VAT instance.
#[inline]
fn vat_fragment_profile_for_instance(
    inst: &InstanceData,
    pipeline: MeshPipelineKey,
    tex: MatTexId,
) -> VatFragmentProfile {
    vat_fragment_profile(inst, pipeline, tex != super::material_cache::NO_TEXTURES)
}

#[inline]
fn vat_fragment_profile(
    inst: &InstanceData,
    pipeline: MeshPipelineKey,
    has_textures: bool,
) -> VatFragmentProfile {
    let lod_fade = decode_lod_fade(inst.shadow_flags[0]);
    let solid =
        !pipeline.alpha_to_coverage && inst.shadow_flags[2] == 0.0 && lod_fade.abs() <= 1e-4;

    let wet = inst.scale_fog[3] < 0.0 || inst.scale_fog[3] > 1.0;
    let shadow_catcher = decode_shadow_mode(inst.shadow_flags[0]) >= 1.5;
    let (_, glint_strength, _) = unpack_ao_and_glints(inst.shadow_flags[1]);
    let clearcoat = inst.physical_params[0] > 0.0;
    let transmission_or_disp = inst.physical_params[2] != 0.0;
    let custom_ior = (inst.physical_params[3] - 1.5).abs() > 1e-4;
    let sheen =
        inst.sheen_params[0] > 0.0 || inst.sheen_params[1] > 0.0 || inst.sheen_params[2] > 0.0;
    let translucent = inst.shadow_flags[3] < 0.0;
    let volume_or_irid_or_strand = inst.volume_iridescence[0] != 0.0
        || inst.volume_iridescence[1] != 0.0
        || inst.volume_iridescence[2] != 0.0
        || inst.volume_iridescence[3] != 0.0;
    let aniso = inst.aniso_film[0] != 0.0 || inst.aniso_film[1] != 0.0;

    let lean = !wet
        && !shadow_catcher
        && glint_strength <= 0.0
        && !clearcoat
        && !transmission_or_disp
        && !custom_ior
        && !sheen
        && !translucent
        && !volume_or_irid_or_strand
        && !aniso;

    if lean {
        if solid && !has_textures && inst.material_params[3] == 0.0 {
            VatFragmentProfile::LeanUntextured
        } else if solid {
            VatFragmentProfile::LeanTexturedSolid
        } else {
            VatFragmentProfile::LeanTextured
        }
    } else if solid {
        VatFragmentProfile::FullPhysicalSolid
    } else {
        VatFragmentProfile::FullPhysical
    }
}

#[inline]
fn vat_fragment_profile_for_range(
    instances: &[InstanceData],
    range: Range<u32>,
    pipeline: MeshPipelineKey,
    tex: MatTexId,
) -> VatFragmentProfile {
    let start = (range.start as usize).min(instances.len());
    let end = (range.end as usize).min(instances.len());
    let mut profile = VatFragmentProfile::LeanUntextured;
    for inst in &instances[start..end] {
        profile = profile.merge(vat_fragment_profile_for_instance(inst, pipeline, tex));
        if profile == VatFragmentProfile::FullPhysical {
            break;
        }
    }
    profile
}

pub(super) fn push_vat_draw(list: &mut Vec<VatDraw>, draw: VatDraw) {
    match list.last_mut() {
        Some(last)
            if last.source_slot == draw.source_slot
                && last.carrier == draw.carrier
                && last.pipeline == draw.pipeline
                && last.tex == draw.tex
                && last.eval_mode == draw.eval_mode
                && last.range.end == draw.range.start =>
        {
            last.range.end = draw.range.end;
        }
        _ => list.push(draw),
    }
}

pub(super) fn push_outline_vat_draw(
    list: &mut Vec<VatOutlineDraw>,
    source_slot: usize,
    carrier: VatCarrierKey,
    eval_mode: VatEvalMode,
    inst_idx: u32,
) {
    // An outline reads no lightmap, so sheets that differ only in their UV stream share a draw.
    let carrier = carrier.grid();
    match list.last_mut() {
        Some(last)
            if last.source_slot == source_slot
                && last.carrier == carrier
                && last.eval_mode == eval_mode
                && last.range.end == inst_idx =>
        {
            last.range.end = inst_idx + 1;
        }
        _ => list.push(VatOutlineDraw {
            source_slot,
            carrier,
            range: inst_idx..inst_idx + 1,
            eval_mode,
        }),
    }
}

/// Chooses [`VatEvalMode::Bilinear`] when the VAT mesh's control-grid cell projects to a smaller
/// angular size than `threshold_rad`, otherwise [`VatEvalMode::Bicubic`].
#[inline]
fn select_vat_eval_mode(
    world_aabb: Option<Aabb>,
    world_pos: glam::Vec3,
    eye: glam::Vec3,
    cols: u32,
    rows: u32,
    threshold_rad: f32,
) -> VatEvalMode {
    if threshold_rad <= 0.0 {
        return VatEvalMode::Bicubic;
    }
    if !threshold_rad.is_finite() {
        return VatEvalMode::Bilinear;
    }
    let Some(wb) = world_aabb else {
        return VatEvalMode::Bicubic;
    };
    let center = (wb.min + wb.max) * 0.5;
    let dist = (center - eye).length().max(0.05);
    let ext = wb.size();
    let max_span = ext.x.max(ext.y).max(ext.z);
    let cells = cols.max(rows).saturating_sub(1).max(1) as f32;
    let cell_world = max_span / cells;
    let _ = world_pos;
    if cell_world / dist < threshold_rad {
        VatEvalMode::Bilinear
    } else {
        VatEvalMode::Bicubic
    }
}

impl Renderer {
    /// Number of decoded [`GeometryVideo`] VAT textures currently resident in the GPU cache.
    #[inline]
    pub fn cached_video_vat_count(&self) -> usize {
        self.video_vat_cache.len()
    }

    /// Sets the projected control-cell angular threshold (in radians, default `0.012`) below
    /// which distant VAT meshes automatically drop from 16-tap Catmull-Rom bicubic to 4-tap
    /// bilinear vertex evaluation.
    ///
    /// Pass `0.0` to force 16-tap bicubic evaluation at all distances, or `f32::INFINITY` to
    /// force 4-tap bilinear evaluation everywhere.
    pub fn set_vat_bilinear_angular_threshold(&mut self, radians: f32) {
        self.vat_bilinear_angular_threshold = if radians.is_nan() {
            DEFAULT_VAT_BILINEAR_ANGULAR_THRESHOLD
        } else {
            radians.max(0.0)
        };
    }

    /// Active projected control-cell angular threshold (in radians) for distance-adaptive VAT
    /// bilinear LOD.
    #[inline]
    pub fn vat_bilinear_angular_threshold(&self) -> f32 {
        self.vat_bilinear_angular_threshold
    }

    fn resolve_vat_source_slot(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        source: &VatSource,
        frame: u64,
    ) -> Option<(usize, u32, u32)> {
        match source {
            VatSource::Texture {
                texture,
                cols,
                rows,
                bounds,
            } => {
                let c = (*cols).max(2);
                let r = (*rows).max(2);
                let content_id =
                    self.textures
                        .resolve(device, queue, scene, Some(*texture), frame)?;
                let key = ResolvedVatSourceKey::SceneTexture {
                    content_id,
                    cols: c,
                    rows: r,
                    min_bits: bounds.min.to_array().map(f32::to_bits),
                    max_bits: bounds.max.to_array().map(f32::to_bits),
                };
                let uniforms = VatUniforms::new(c, r, *bounds);
                let slot = self.vat_state.intern_source(key, uniforms);
                Some((slot, c, r))
            }
            VatSource::Video {
                video,
                time,
                frequency_cutoff,
            } => {
                let key = self.video_vat_cache.resolve(
                    device,
                    queue,
                    video,
                    *time,
                    *frequency_cutoff,
                    frame,
                );
                let c = video.cols();
                let r = video.rows();
                let uniforms = VatUniforms::new(c, r, video.bounds());
                let slot = self.vat_state.intern_source(key, uniforms);
                Some((slot, c, r))
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "VAT collection threads frame scene/camera state and output phase queues cleanly"
    )]
    pub(super) fn collect_vat_meshes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        worlds: &[Mat4],
        camera: &relic_core::Camera,
        camera_frustum: &Frustum,
        collect_shadow_casters: bool,
        is_node_outlined: impl Fn(NodeId) -> bool,
        frame: u64,
        opaque_vat: &mut Vec<VatItem>,
        offscreen_vat_casters: &mut Vec<VatItem>,
        transmissive: &mut Vec<TransmissiveItem>,
        sorted: &mut Vec<SortedItem>,
        caster_bounds: &mut Bounds,
    ) {
        let eye = camera.eye;
        let forward = camera.forward();
        let view_depth = |p: glam::Vec3| (p - eye).dot(forward);
        let mirror_pass = self.offscreen.is_mirror_pass();
        let max_draw_distance = self.offscreen.max_draw_distance();
        let visible_nodes = scene.graph().world_visibility_slice();

        for entry in scene.vat_meshes() {
            if (mirror_pass && !entry.reflect_in_mirrors)
                || !visible_nodes
                    .get(entry.node.index())
                    .copied()
                    .unwrap_or(false)
            {
                continue;
            }
            let world = worlds
                .get(entry.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let local_bounds = entry.local_bounds();
            let world_aabb = Some(transform_aabb(local_bounds, world));
            if !super::offscreen::within_draw_distance(
                eye,
                world_aabb,
                world.w_axis.truncate(),
                max_draw_distance,
            ) {
                self.stats.culled_meshes += 1;
                continue;
            }
            let in_camera = !entry.frustum_culled
                || world_aabb.is_none_or(|b| camera_frustum.intersects_aabb(&b));

            if !in_camera {
                self.stats.culled_meshes += 1;
                if collect_shadow_casters
                    && !entry.material.wireframe
                    && !entry.material.is_transparent()
                    && !entry.material.is_transmissive()
                    && entry.cast_shadow
                {
                    let Some((source_slot, cols, rows)) =
                        self.resolve_vat_source_slot(device, queue, scene, &entry.source, frame)
                    else {
                        continue;
                    };
                    let (world_scale, world_rot, world_pos) = world.to_scale_rotation_translation();
                    let eval_mode = select_vat_eval_mode(
                        world_aabb,
                        world_pos,
                        eye,
                        cols,
                        rows,
                        self.vat_bilinear_angular_threshold,
                    );
                    let effective_subdiv = if eval_mode.is_bilinear() {
                        1
                    } else {
                        entry.subdivision
                    };
                    let carrier = VatCarrierKey::new(cols, rows, effective_subdiv);
                    let formats = self.formats;
                    let shared = Arc::clone(self.mesh_shared.resources());
                    self.vat_pass
                        .get_or_insert_with(|| {
                            VatMeshPass::with_shared_resources(device, formats, shared)
                        })
                        .ensure_carrier_stamped(device, carrier, frame);
                    if let Some(wb) = world_aabb {
                        caster_bounds.add_aabb(wb);
                    }
                    let instance = InstanceData::for_material(
                        &entry.material,
                        entry.receive_shadow,
                        world_pos,
                        (world_scale, glam::Vec3::ONE),
                        world_rot,
                    );
                    let double_sided = entry.is_double_sided();
                    let mut pipeline = mesh_pipeline_key(&entry.material);
                    pipeline.double_sided = double_sided;
                    offscreen_vat_casters.push(VatItem {
                        source_slot,
                        carrier,
                        instance,
                        pipeline,
                        tex: super::material_cache::NO_TEXTURES,
                        double_sided,
                        cast_shadow: true,
                        frustum_culled: entry.frustum_culled,
                        world_aabb,
                        outlined: false,
                        eval_mode,
                    });
                }
                continue;
            }

            if entry.material.wireframe {
                if let Some(mesh) = entry.to_control_mesh_data(scene) {
                    self.push_mesh_data_wireframe(&mesh, &entry.material, world, glam::Vec3::ONE);
                }
                continue;
            }

            let Some((source_slot, cols, rows)) =
                self.resolve_vat_source_slot(device, queue, scene, &entry.source, frame)
            else {
                continue;
            };
            let (material, lightmap) = (&entry.material, entry.lightmap);
            let tex = self.resolve_mesh_textures(device, queue, scene, material, lightmap, frame);
            if self.textures.streaming().enabled && tex != super::material_cache::NO_TEXTURES {
                let fp = match world_aabb.filter(|_| entry.frustum_culled) {
                    Some(wb) => {
                        let (c, r) = relic_core::bounding_sphere_of_aabb(wb);
                        relic_core::projected_texture_footprint_px(
                            camera,
                            c,
                            r,
                            self.effective_viewport_height_px(),
                        )
                    }
                    None => f32::INFINITY,
                };
                self.record_mat_tex_demand(tex, fp, frame);
            }
            let lightmap = lightmap.filter(|_| self.material_bgs.is_lightmapped(tex));
            let (world_scale, world_rot, world_pos) = world.to_scale_rotation_translation();
            let eval_mode = select_vat_eval_mode(
                world_aabb,
                world_pos,
                eye,
                cols,
                rows,
                self.vat_bilinear_angular_threshold,
            );
            let effective_subdiv = if eval_mode.is_bilinear() && lightmap.is_none() {
                1
            } else {
                entry.subdivision
            };
            let mut carrier = VatCarrierKey::new(cols, rows, effective_subdiv);
            if lightmap.is_some() {
                carrier = self.vat_lightmap_uvs.carrier(entry, carrier, frame);
            }
            let formats = self.formats;
            let shared = Arc::clone(self.mesh_shared.resources());
            let pass = self
                .vat_pass
                .get_or_insert_with(|| VatMeshPass::with_shared_resources(device, formats, shared));
            pass.ensure_lightmap_uvs(device, carrier, frame, || {
                entry.subdivided_lightmap_uvs().unwrap_or_default()
            });
            pass.ensure_carrier_stamped(device, carrier, frame);

            self.stats.instances += 1;
            let mut instance = InstanceData::for_material(
                &entry.material,
                entry.receive_shadow,
                world_pos,
                (world_scale, glam::Vec3::ONE),
                world_rot,
            );
            if let Some(lightmap) = lightmap {
                instance = instance.with_lightmap_transform(lightmap.uv_scale, lightmap.uv_offset);
            }
            let double_sided = entry.is_double_sided();
            let mut pipeline = mesh_pipeline_key(&entry.material);
            pipeline.double_sided = double_sided;
            let outlined = entry.outlined || is_node_outlined(entry.node);
            let center = world_aabb.map_or(world_pos, |b| (b.min + b.max) * 0.5);
            let item = VatItem {
                source_slot,
                carrier,
                instance,
                pipeline,
                tex,
                double_sided,
                cast_shadow: entry.cast_shadow,
                frustum_culled: entry.frustum_culled,
                world_aabb,
                outlined,
                eval_mode,
            };

            if entry.material.is_transmissive() {
                transmissive.push(TransmissiveItem {
                    depth: view_depth(center),
                    order: transmissive.len(),
                    needs_mips: super::water::material_needs_transmission_mips(&entry.material),
                    kind: TransmissiveKind::Vat(Box::new(item)),
                });
            } else if entry.material.is_transparent() {
                sorted.push(SortedItem {
                    rank: 0,
                    depth: view_depth(center),
                    order: sorted.len(),
                    kind: SortedKind::Vat(item),
                });
            } else {
                if entry.cast_shadow
                    && let Some(wb) = world_aabb
                {
                    caster_bounds.add_aabb(wb);
                }
                opaque_vat.push(item);
            }
        }
    }

    pub(super) fn assign_opaque_vat_draws(
        &mut self,
        opaque_vat: &mut [VatItem],
        assigned_casters: &mut Vec<AssignedVatCaster>,
    ) {
        opaque_vat.sort_by_key(|item| {
            (
                item.source_slot,
                item.carrier.sub_cols,
                item.carrier.sub_rows,
                item.carrier.lightmap_uvs,
                item.eval_mode,
                vat_fragment_profile_for_instance(&item.instance, item.pipeline, item.tex),
                !item.cast_shadow,
                item.pipeline.index(),
                item.tex,
            )
        });
        let mut prev_profile: Option<VatFragmentProfile> = None;
        for item in &*opaque_vat {
            let start = self.vat_state.instances.len() as u32;
            let profile =
                vat_fragment_profile_for_instance(&item.instance, item.pipeline, item.tex);
            self.vat_state.instances.push(item.instance);
            if item.outlined {
                push_outline_vat_draw(
                    &mut self.vat_state.outline_draws,
                    item.source_slot,
                    item.carrier.grid(),
                    item.eval_mode,
                    start,
                );
            }
            if item.cast_shadow {
                assigned_casters.push(AssignedVatCaster {
                    source_slot: item.source_slot,
                    carrier: item.carrier.grid(),
                    double_sided: item.double_sided,
                    inst_idx: start,
                    frustum_culled: item.frustum_culled,
                    world_aabb: item.world_aabb,
                    eval_mode: item.eval_mode,
                });
            }
            let draw = VatDraw {
                source_slot: item.source_slot,
                carrier: item.carrier,
                range: start..start + 1,
                pipeline: item.pipeline,
                tex: item.tex,
                eval_mode: item.eval_mode,
            };
            if prev_profile == Some(profile) {
                push_vat_draw(&mut self.vat_state.opaque_draws, draw);
            } else {
                self.vat_state.opaque_draws.push(draw);
            }
            prev_profile = Some(profile);
        }
    }

    pub(super) fn assign_vat_shadow_draws(
        &mut self,
        offscreen_vat_casters: &mut [VatItem],
        assigned_casters: &mut Vec<AssignedVatCaster>,
        shadow_frustums: &[Frustum; MAX_SHADOW_MAPS],
    ) {
        if self.shadow_count == 0 {
            return;
        }
        offscreen_vat_casters.sort_by_key(|c| {
            (
                c.source_slot,
                c.carrier.sub_cols,
                c.carrier.sub_rows,
                c.eval_mode,
                c.double_sided,
            )
        });
        for off in &*offscreen_vat_casters {
            let any_slot = (0..self.shadow_count).any(|slot| {
                !off.frustum_culled
                    || off
                        .world_aabb
                        .is_none_or(|b| shadow_frustums[slot].intersects_aabb(&b))
            });
            if !any_slot {
                continue;
            }
            let inst_idx = self.vat_state.instances.len() as u32;
            self.vat_state.instances.push(off.instance);
            assigned_casters.push(AssignedVatCaster {
                source_slot: off.source_slot,
                carrier: off.carrier,
                double_sided: off.double_sided,
                inst_idx,
                frustum_culled: off.frustum_culled,
                world_aabb: off.world_aabb,
                eval_mode: off.eval_mode,
            });
        }

        assigned_casters.sort_by_key(|c| {
            (
                c.source_slot,
                c.carrier.sub_cols,
                c.carrier.sub_rows,
                c.eval_mode,
                c.double_sided,
                c.inst_idx,
            )
        });
        for (slot, slot_frustum) in shadow_frustums.iter().enumerate().take(self.shadow_count) {
            let slot_list = &mut self.vat_state.shadow_draws[slot];
            for caster in &*assigned_casters {
                let visible_in_slot = !caster.frustum_culled
                    || caster
                        .world_aabb
                        .is_none_or(|b| slot_frustum.intersects_aabb(&b));
                if !visible_in_slot {
                    continue;
                }
                match slot_list.last_mut() {
                    Some(last)
                        if last.source_slot == caster.source_slot
                            && last.carrier == caster.carrier
                            && last.double_sided == caster.double_sided
                            && last.eval_mode == caster.eval_mode
                            && last.range.end == caster.inst_idx =>
                    {
                        last.range.end = caster.inst_idx + 1;
                    }
                    _ => slot_list.push(VatShadowDraw {
                        source_slot: caster.source_slot,
                        carrier: caster.carrier,
                        double_sided: caster.double_sided,
                        range: caster.inst_idx..caster.inst_idx + 1,
                        eval_mode: caster.eval_mode,
                    }),
                }
            }
        }
    }

    /// Drops decoded video textures and lightmap UV stream ids unused for the eviction horizon.
    pub(super) fn evict_vat_caches(&mut self, frame: u64) {
        self.video_vat_cache.evict_stale(frame);
        self.vat_lightmap_uvs
            .retain_fresh(|last_used| last_used + EVICT_AFTER_FRAMES >= frame);
    }

    pub(super) fn bind_active_vat_source_slots(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: Option<&mut wgpu::CommandEncoder>,
    ) {
        if self.vat_state.sources.is_empty() {
            return;
        }
        let formats = self.formats;
        let mut uploader =
            crate::upload::BufferUploader::new(&mut self.staging_belt, encoder, queue);
        for (slot, &(key, uniforms)) in self.vat_state.sources.iter().enumerate() {
            let view_opt = match key {
                ResolvedVatSourceKey::SceneTexture { content_id, .. } => {
                    self.textures.get(Some(content_id)).map(GpuTexture2D::view)
                }
                ResolvedVatSourceKey::VideoCache { index, .. } => self.video_vat_cache.view(index),
            };
            if let Some(view) = view_opt {
                let shared = Arc::clone(self.mesh_shared.resources());
                self.vat_pass
                    .get_or_insert_with(|| {
                        VatMeshPass::with_shared_resources(device, formats, shared)
                    })
                    .prepare_source_slot_with(device, &mut uploader, slot, uniforms, view);
            }
        }
    }

    pub(super) fn draw_vat(&self, pass: &mut wgpu::RenderPass<'_>, draw: &VatDraw) {
        let Some(vat_pass) = &self.vat_pass else {
            return;
        };
        let material_bg = self.material_bgs.get(draw.tex);
        let profile = vat_fragment_profile_for_range(
            &self.vat_state.instances,
            draw.range.clone(),
            draw.pipeline,
            draw.tex,
        );
        vat_pass.draw_styled_profile(
            pass,
            draw.carrier,
            draw.source_slot,
            draw.pipeline,
            material_bg,
            draw.range.clone(),
            draw.eval_mode,
            profile,
        );
    }
}
