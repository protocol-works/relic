//! Opt-in GPU Geometry Clipmaps / CDLOD terrain pass ([`TerrainPass`]) with camera-centered
//! toroidal Clipmap Virtual Texturing ([`TerrainVtClipmap`]), world-space decal baking, and
//! slope-adaptive triplanar stratified cliff projection.
//!
//! Renders km-scale heightfield terrain with static nested morphing grid rings snapped to camera
//! XZ grid steps (zero per-frame CPU vertex rebuilds), 16-bit heights packed into `Rg8Unorm` and
//! bilinearly sampled in the vertex and fragment shaders (100% compatible with
//! `wgpu::Features::empty()` and `wgpu::Limits::downlevel_defaults()`), crack-free L-trim strips
//! and smooth CDLOD ring-boundary morphing, normals from a filtered `Rg16Float` slope map, optional
//! `4`-ring toroidal virtual texture clipmaps (`0` bytes uploaded when stationary), world-space
//! XY/ZY triplanar cliff strata (zero vertical UV stretching), directional sun CSM shadow sampling,
//! and distance fog / aerial perspective.
//!
//! When [`relic_core::Scene::terrain`] is `None` or disabled, [`crate::Renderer`] never creates a
//! [`TerrainPass`] — compiling zero pipelines, allocating zero VRAM, and incurring `0.000 ms` GPU
//! time.

mod heightmap;
mod vt_bake;
mod vt_clipmap;
pub(crate) mod vt_wgsl;
mod wgsl;

use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};
use relic_core::{Camera, MAX_TERRAIN_RING_COUNT, Scene, TerrainConfig};

use self::heightmap::{
    TerrainHeightGpu, TerrainMesh, TerrainRingInstance, base_bgl_entries, build_clipmap_mesh,
    create_pipeline, upload_heightmap,
};
pub use self::vt_clipmap::{TerrainVtClipmap, TerrainVtStats, TerrainVtUniforms};
use crate::color_hook::ColorHookBinding;
use crate::context::TargetFormats;
use crate::shadow::{GpuShadowSlot, ShadowAtlas};

/// Returns all terrain WGSL shader sources for zero-GPU cross-backend (MSL, SPIR-V, HLSL) testing.
#[cfg(test)]
pub(crate) fn cross_backend_wgsl_sources() -> [(&'static str, &'static str); 2] {
    [
        ("terrain/cdlod", wgsl::TERRAIN_WGSL),
        ("terrain/clipmap_vt_triplanar", vt_wgsl::TERRAIN_VT_WGSL),
    ]
}

/// GPU uniform buffer for [`TerrainPass`] (624 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct TerrainUniforms {
    /// Camera view-projection matrix.
    pub view_proj: [[f32; 4]; 4],
    /// `xyz` = camera world position, `w` = scene animation time.
    pub camera_pos_time: [f32; 4],
    /// `xy` = terrain world XZ origin, `z` = `1.0 / world_size`, `w` = `max_height`.
    pub terrain_params: [f32; 4],
    /// `xy` = heightmap texel dimensions, `z` = `world_size`, `w` = 1-texel world step.
    pub heightmap_dims: [f32; 4],
    /// `xyz` = normalized direction toward sun, `w` = sun intensity.
    pub sun_dir_intensity: [f32; 4],
    /// `rgb` = linear sun color, `w` = `1.0` for HDR output else `0.0`.
    pub sun_color_hdr: [f32; 4],
    /// `rgb` = linear ambient color, `w` = ambient intensity.
    pub ambient_color_int: [f32; 4],
    /// `rgb` = linear hemisphere sky color, `w` = hemisphere intensity.
    pub hemi_sky_int: [f32; 4],
    /// `rgb` = linear hemisphere ground color, `w` = environment intensity.
    pub hemi_ground_env: [f32; 4],
    /// `rgb` = linear fog color, `w` = fog near distance.
    pub fog_color_near: [f32; 4],
    /// `x` = fog far distance, `y` = atmosphere active (`0.0`/`1.0`), `z` = CSM slot count, `w` = shadow atlas size.
    pub fog_far_atmo: [f32; 4],
    /// `rgb` = linear sand albedo, `w` = normalized sandline.
    pub palette_sand: [f32; 4],
    /// `rgb` = linear grass albedo, `w` = normalized snowline.
    pub palette_grass: [f32; 4],
    /// `rgb` = linear rock albedo, `w` = rock slope threshold.
    pub palette_rock: [f32; 4],
    /// `rgb` = linear snow albedo, `w` = reserved (`0.0`).
    pub palette_snow: [f32; 4],
    /// Cascaded shadow map view-space split distances.
    pub csm_splits: [f32; 4],
    /// Up to 4 directional CSM shadow-atlas slots.
    pub shadow_slots: [GpuShadowSlot; 4],
}

/// Directional sun shadow metadata forwarded from [`crate::Renderer`] to [`TerrainPass`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TerrainShadowInfo {
    pub slots: [GpuShadowSlot; 4],
    pub slot_count: u32,
    pub csm_splits: [f32; 4],
    pub atlas_size: f32,
}

impl TerrainShadowInfo {
    /// Extracts directional sun CSM shadow slots from [`crate::SceneLighting`].
    pub(crate) fn from_lighting(lighting: &crate::mesh::SceneLighting) -> Self {
        let mut info = Self {
            slots: [GpuShadowSlot::default(); 4],
            slot_count: 0,
            csm_splits: lighting.csm_splits,
            atlas_size: lighting.shadow_atlas_size.max(1.0),
        };
        if lighting.shadow_count == 0 {
            return info;
        }
        // Directional lights have `pos_kind[3] == 0.0` and `spot_shadow[2] >= 0.0` when shadowed.
        for light in &lighting.lights {
            if light.pos_kind[3].abs() < 0.5 && light.spot_shadow[2] >= 0.0 {
                let first = light.spot_shadow[2].round() as usize;
                let count = (light.spot_shadow[0].round() as usize).clamp(1, 4);
                let avail = (lighting.shadow_count as usize).saturating_sub(first);
                let n = count.min(avail).min(4);
                for i in 0..n {
                    info.slots[i] = lighting.shadows[first + i];
                }
                info.slot_count = n as u32;
                break;
            }
        }
        info
    }
}

/// GPU Geometry Clipmaps / CDLOD terrain render pass with optional toroidal Clipmap Virtual
/// Texturing and Slope-Adaptive Triplanar Cliffs.
#[derive(Debug)]
pub struct TerrainPass {
    hook: Option<ColorHookBinding>,
    formats: TargetFormats,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    vt_bind_group_layout: wgpu::BindGroupLayout,
    vt_pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    vt_uniform_buf: wgpu::Buffer,
    instance_buf: wgpu::Buffer,
    height_sampler: wgpu::Sampler,
    vt_sampler: wgpu::Sampler,
    mesh: TerrainMesh,
    height_gpu: Option<TerrainHeightGpu>,
    bind_group: Option<wgpu::BindGroup>,
    bind_group_height_id: u64,
    bind_group_shadow_gen: u64,
    vt_clipmap: Option<TerrainVtClipmap>,
    vt_bind_group: Option<wgpu::BindGroup>,
    vt_bind_group_height_id: u64,
    vt_bind_group_shadow_gen: u64,
    vt_bind_group_tex_gen: u64,
    vt_active: bool,
    draws: Vec<(Range<u32>, u32)>,
    triangle_count: u32,
}

impl TerrainPass {
    /// Creates a new GPU clipmap terrain pass targeting `formats`.
    pub fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        Self::with_hook(device, formats, None)
    }

    pub(crate) fn with_hook(
        device: &wgpu::Device,
        formats: TargetFormats,
        hook: Option<&ColorHookBinding>,
    ) -> Self {
        let base_entries = base_bgl_entries();
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-terrain-clipmap-bgl"),
            entries: &ColorHookBinding::with_layout_entry(hook, &base_entries),
        });

        let mut vt_entries = Vec::with_capacity(10);
        vt_entries.extend_from_slice(&base_entries);
        vt_entries.extend_from_slice(&[
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(
                        std::mem::size_of::<TerrainVtUniforms>() as u64,
                    ),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 9,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ]);
        let vt_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("relic-terrain-vt-clipmap-bgl"),
                entries: &ColorHookBinding::with_layout_entry(hook, &vt_entries),
            });

        let pipeline = create_pipeline(
            device,
            &bind_group_layout,
            formats,
            hook,
            wgsl::TERRAIN_WGSL,
        );
        let vt_pipeline = create_pipeline(
            device,
            &vt_bind_group_layout,
            formats,
            hook,
            vt_wgsl::TERRAIN_VT_WGSL,
        );
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-terrain-uniforms"),
            size: std::mem::size_of::<TerrainUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vt_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-terrain-vt-uniforms"),
            size: std::mem::size_of::<TerrainVtUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-terrain-ring-instances"),
            size: (MAX_TERRAIN_RING_COUNT as usize * std::mem::size_of::<TerrainRingInstance>())
                as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let height_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("relic-terrain-height-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let vt_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("relic-terrain-vt-toroidal-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let mesh = build_clipmap_mesh(device, 64);

        Self {
            hook: hook.cloned(),
            formats,
            bind_group_layout,
            pipeline,
            vt_bind_group_layout,
            vt_pipeline,
            uniform_buf,
            vt_uniform_buf,
            instance_buf,
            height_sampler,
            vt_sampler,
            mesh,
            height_gpu: None,
            bind_group: None,
            bind_group_height_id: 0,
            bind_group_shadow_gen: u64::MAX,
            vt_clipmap: None,
            vt_bind_group: None,
            vt_bind_group_height_id: 0,
            vt_bind_group_shadow_gen: u64::MAX,
            vt_bind_group_tex_gen: 0,
            vt_active: false,
            draws: Vec::with_capacity(MAX_TERRAIN_RING_COUNT as usize * 2),
            triangle_count: 0,
        }
    }

    /// Ensures the render pipelines match `formats`.
    pub fn ensure_formats(&mut self, device: &wgpu::Device, formats: TargetFormats) {
        if self.formats != formats {
            self.formats = formats;
            self.pipeline = create_pipeline(
                device,
                &self.bind_group_layout,
                formats,
                self.hook.as_ref(),
                wgsl::TERRAIN_WGSL,
            );
            self.vt_pipeline = create_pipeline(
                device,
                &self.vt_bind_group_layout,
                formats,
                self.hook.as_ref(),
                vt_wgsl::TERRAIN_VT_WGSL,
            );
        }
    }

    /// Live toroidal Clipmap Virtual Texture diagnostics, if [`relic_core::TerrainConfig::virtual_terrain`]
    /// is enabled.
    #[inline]
    pub fn vt_stats(&self) -> Option<TerrainVtStats> {
        if self.vt_active {
            self.vt_clipmap.as_ref().map(TerrainVtClipmap::stats)
        } else {
            None
        }
    }

    /// Active toroidal Clipmap Virtual Texture stack, if allocated and enabled.
    #[inline]
    pub fn vt_clipmap(&self) -> Option<&TerrainVtClipmap> {
        if self.vt_active {
            self.vt_clipmap.as_ref()
        } else {
            None
        }
    }

    /// Prepares ring snap origins, morphing parameters, heightmap texture, toroidal virtual texture
    /// clipmaps, and uniforms for this frame.
    #[expect(
        clippy::too_many_arguments,
        reason = "terrain prepare takes GPU device/queue, scene, camera, target formats, shadow atlas, shadow info, and HDR flag"
    )]
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        terrain: &TerrainConfig,
        camera: &Camera,
        formats: TargetFormats,
        shadow_atlas: &ShadowAtlas,
        shadow_info: TerrainShadowInfo,
        hdr_output: bool,
    ) {
        self.ensure_formats(device, formats);
        let cfg = terrain.sanitized();

        if self.mesh.grid_resolution != cfg.grid_resolution {
            self.mesh = build_clipmap_mesh(device, cfg.grid_resolution);
        }

        let hf_id = cfg.heightmap.content_id();
        let needs_upload = self
            .height_gpu
            .as_ref()
            .is_none_or(|g| g.content_id != hf_id);
        if needs_upload {
            self.height_gpu = Some(upload_heightmap(device, queue, &cfg.heightmap));
        }

        let cam_xz = Vec2::new(camera.eye.x, camera.eye.z);
        let shadow_gen = shadow_atlas.atlas_generation();

        if let Some(vt_cfg) = cfg.virtual_terrain.filter(|vt| vt.enabled) {
            let clipmap = self
                .vt_clipmap
                .get_or_insert_with(|| TerrainVtClipmap::new(device, vt_cfg));
            let vt_uniforms = clipmap.update(device, queue, &cfg, vt_cfg, cam_xz);
            queue.write_buffer(&self.vt_uniform_buf, 0, bytemuck::bytes_of(&vt_uniforms));

            let tex_gen = clipmap.texture_generation();
            if (self.vt_bind_group.is_none()
                || self.vt_bind_group_height_id != hf_id
                || self.vt_bind_group_shadow_gen != shadow_gen
                || self.vt_bind_group_tex_gen != tex_gen)
                && let Some(hg) = &self.height_gpu
            {
                self.vt_bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-terrain-vt-clipmap-bg"),
                    layout: &self.vt_bind_group_layout,
                    entries: &ColorHookBinding::with_entry(
                        self.hook.as_ref(),
                        &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: self.uniform_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(&hg.height_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(shadow_atlas.view()),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Sampler(shadow_atlas.sampler()),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: wgpu::BindingResource::Sampler(&self.height_sampler),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: wgpu::BindingResource::TextureView(&hg.slope_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: self.vt_uniform_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 7,
                                resource: wgpu::BindingResource::TextureView(clipmap.albedo_view()),
                            },
                            wgpu::BindGroupEntry {
                                binding: 8,
                                resource: wgpu::BindingResource::TextureView(clipmap.normal_view()),
                            },
                            wgpu::BindGroupEntry {
                                binding: 9,
                                resource: wgpu::BindingResource::Sampler(&self.vt_sampler),
                            },
                        ],
                    ),
                }));
                self.vt_bind_group_height_id = hf_id;
                self.vt_bind_group_shadow_gen = shadow_gen;
                self.vt_bind_group_tex_gen = tex_gen;
            }
            self.vt_active = true;
        } else {
            self.vt_active = false;
            if (self.bind_group.is_none()
                || self.bind_group_height_id != hf_id
                || self.bind_group_shadow_gen != shadow_gen)
                && let Some(hg) = &self.height_gpu
            {
                self.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-terrain-clipmap-bg"),
                    layout: &self.bind_group_layout,
                    entries: &ColorHookBinding::with_entry(
                        self.hook.as_ref(),
                        &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: self.uniform_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(&hg.height_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(shadow_atlas.view()),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Sampler(shadow_atlas.sampler()),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: wgpu::BindingResource::Sampler(&self.height_sampler),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: wgpu::BindingResource::TextureView(&hg.slope_view),
                            },
                        ],
                    ),
                }));
                self.bind_group_height_id = hf_id;
                self.bind_group_shadow_gen = shadow_gen;
            }
        }

        // Compute nested clipmap ring snap origins & smooth CDLOD morph bounds.
        let n = cfg.grid_resolution as f32;
        let half = n * 0.5;
        let quarter = n * 0.25;
        let ring_count = cfg.ring_count as usize;
        let scale_top = (1_u32 << (cfg.ring_count - 1)) as f32;
        let base_cell = cfg.world_size / (n * scale_top);

        let mut instances = [TerrainRingInstance::default(); MAX_TERRAIN_RING_COUNT as usize];
        let mut snaps = [Vec2::ZERO; MAX_TERRAIN_RING_COUNT as usize];
        for level in 0..ring_count {
            let cell = base_cell * (1_u32 << level) as f32;
            let snap_step = 2.0 * cell;
            let snap = Vec2::new(
                (cam_xz.x / snap_step).floor() * snap_step,
                (cam_xz.y / snap_step).floor() * snap_step,
            );
            snaps[level] = snap;

            let morph_end = ((half - 2.0).max(1.0)) * cell;
            let min_start = (quarter + 1.0) * cell;
            let morph_start = (morph_end * (1.0 - cfg.morph_range))
                .max(min_start)
                .min(morph_end - 0.5 * cell);
            let inv_span = 1.0 / (morph_end - morph_start).max(1e-4);
            let is_outermost = if level + 1 == ring_count { 1.0 } else { 0.0 };

            instances[level] = TerrainRingInstance {
                origin_scale: [snap.x, snap.y, cell, morph_end],
                morph_params: [morph_start, inv_span, is_outermost, 0.0],
            };
        }
        queue.write_buffer(
            &self.instance_buf,
            0,
            bytemuck::cast_slice(&instances[..ring_count]),
        );

        // Build draw list: Ring 0 center solid grid, then Rings 1.. (hollow ring + exact L-trim).
        self.draws.clear();
        self.draws.push((self.mesh.center_indices.clone(), 0));
        let mut total_indices = self.mesh.center_indices.len() as u32;
        for level in 1..ring_count {
            let cell = base_cell * (1_u32 << level) as f32;
            let delta = (snaps[level - 1] - snaps[level]) / cell;
            let ox = (delta.x.round() as i32).clamp(0, 1) as usize;
            let oz = (delta.y.round() as i32).clamp(0, 1) as usize;
            let trim_range = self.mesh.trim_indices[ox + oz * 2].clone();
            total_indices += self.mesh.hollow_indices.len() as u32 + trim_range.len() as u32;
            self.draws
                .push((self.mesh.hollow_indices.clone(), level as u32));
            self.draws.push((trim_range, level as u32));
        }
        self.triangle_count = total_indices / 3;

        // Upload terrain frame uniforms.
        let sun = &scene.directional_light;
        let sun_dir = sun.direction.normalize_or(Vec3::Y);
        let (hemi_sky, hemi_ground, hemi_int) = match scene.hemisphere_light {
            Some(h) => (h.sky_color, h.ground_color, h.intensity.max(0.0)),
            None => ([0.0; 3], [0.0; 3], 0.0),
        };
        let (fog_color, fog_near, fog_far) = match scene.fog {
            Some(f) => (f.color, f.near, f.far),
            None => (scene.background, 0.0, 0.0),
        };
        let (hw, hh) = self
            .height_gpu
            .as_ref()
            .map_or((2.0, 2.0), |g| (g.width as f32, g.height as f32));
        let texel_step = (cfg.world_size / hw.max(hh).max(2.0)).max(0.05);
        let pal = cfg.palette;

        let uniforms = TerrainUniforms {
            view_proj: camera.view_proj().to_cols_array_2d(),
            camera_pos_time: [camera.eye.x, camera.eye.y, camera.eye.z, scene.time],
            terrain_params: [
                cfg.origin[0],
                cfg.origin[1],
                1.0 / cfg.world_size,
                cfg.max_height,
            ],
            heightmap_dims: [hw, hh, cfg.world_size, texel_step],
            sun_dir_intensity: [sun_dir.x, sun_dir.y, sun_dir.z, sun.intensity.max(0.0)],
            sun_color_hdr: [
                sun.color[0],
                sun.color[1],
                sun.color[2],
                if hdr_output { 1.0 } else { 0.0 },
            ],
            ambient_color_int: [
                scene.ambient_light.color[0],
                scene.ambient_light.color[1],
                scene.ambient_light.color[2],
                scene.ambient_light.intensity.max(0.0),
            ],
            hemi_sky_int: [hemi_sky[0], hemi_sky[1], hemi_sky[2], hemi_int],
            hemi_ground_env: [
                hemi_ground[0],
                hemi_ground[1],
                hemi_ground[2],
                scene.environment_intensity.max(0.0),
            ],
            fog_color_near: [fog_color[0], fog_color[1], fog_color[2], fog_near],
            fog_far_atmo: [
                fog_far,
                if scene.atmosphere.is_some() { 1.0 } else { 0.0 },
                shadow_info.slot_count as f32,
                shadow_info.atlas_size.max(1.0),
            ],
            palette_sand: [
                pal.sand_color[0],
                pal.sand_color[1],
                pal.sand_color[2],
                pal.sandline,
            ],
            palette_grass: [
                pal.grass_color[0],
                pal.grass_color[1],
                pal.grass_color[2],
                pal.snowline,
            ],
            palette_rock: [
                pal.rock_color[0],
                pal.rock_color[1],
                pal.rock_color[2],
                pal.rock_slope,
            ],
            palette_snow: [pal.snow_color[0], pal.snow_color[1], pal.snow_color[2], 0.0],
            csm_splits: shadow_info.csm_splits,
            shadow_slots: shadow_info.slots,
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Clears the queued frame draws (used when terrain is disabled or absent).
    pub fn clear_frame(&mut self) {
        self.draws.clear();
        self.triangle_count = 0;
        self.vt_active = false;
    }

    /// Whether any terrain rings are queued for the current frame.
    #[inline]
    pub fn has_draws(&self) -> bool {
        let has_bg = if self.vt_active {
            self.vt_bind_group.is_some()
        } else {
            self.bind_group.is_some()
        };
        !self.draws.is_empty() && has_bg
    }

    /// Number of indexed draw calls queued for the current frame.
    #[inline]
    pub fn draw_count(&self) -> u32 {
        if self.has_draws() {
            self.draws.len() as u32
        } else {
            0
        }
    }

    /// Total triangles queued across all clipmap rings and L-trim strips.
    #[inline]
    pub fn triangle_count(&self) -> u32 {
        if self.has_draws() {
            self.triangle_count
        } else {
            0
        }
    }

    /// Records all clipmap ring and L-trim draws into an active scene render pass.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.draws.is_empty() {
            return;
        }
        let (pipeline, bg) = if self.vt_active {
            let Some(bg) = &self.vt_bind_group else {
                return;
            };
            (&self.vt_pipeline, bg)
        } else {
            let Some(bg) = &self.bind_group else {
                return;
            };
            (&self.pipeline, bg)
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.set_vertex_buffer(0, self.mesh.vertex_buffer.slice(..));
        pass.set_vertex_buffer(1, self.instance_buf.slice(..));
        pass.set_index_buffer(self.mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        for (range, ring_idx) in &self.draws {
            pass.draw_indexed(range.clone(), 0, *ring_idx..(*ring_idx + 1));
        }
    }
}

#[cfg(test)]
use self::heightmap::TerrainVertex;
#[cfg(test)]
use relic_core::HeightField;

#[cfg(test)]
mod slope_tests;
#[cfg(test)]
mod vt_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_and_vertex_layouts_are_aligned() {
        assert_eq!(std::mem::size_of::<TerrainVertex>(), 8);
        assert_eq!(std::mem::size_of::<TerrainRingInstance>(), 32);
        assert_eq!(std::mem::size_of::<TerrainUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<TerrainUniforms>(), 624);
        assert_eq!(std::mem::size_of::<TerrainVtUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<TerrainVtUniforms>(), 128);
    }

    #[test]
    fn terrain_pass_renders_on_headless_gpu_and_stays_lazy_when_absent() {
        let Ok(gpu) = crate::GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats::default();
        let mut renderer = crate::Renderer::new(&gpu.device, formats);
        let target = crate::OffscreenTarget::new(&gpu.device, 256, 256, formats);
        let camera = Camera::perspective(
            Vec3::new(0.0, 90.0, 260.0),
            Vec3::new(0.0, 45.0, 0.0),
            Vec3::Y,
            0.8,
            1.0,
            0.5,
            4000.0,
        );

        // Without terrain, no TerrainPass is allocated and stats report 0 draws.
        let empty = Scene::new();
        renderer.render(&gpu.device, &gpu.queue, &empty, &camera, &target);
        assert!(!renderer.has_terrain_pass());
        assert_eq!(renderer.stats().draw_calls, 0);

        // With terrain enabled, TerrainPass allocates lazily and produces non-flat lit pixels.
        let hf = std::sync::Arc::new(HeightField::procedural(128, 42));
        let scene = Scene::new().with_background(0x1b2b44).with_terrain(
            TerrainConfig::new(hf)
                .with_world_size(1024.0)
                .with_max_height(180.0),
        );
        renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
        assert!(renderer.has_terrain_pass());
        assert!(renderer.terrain_vt_stats().is_none());
        assert!(renderer.stats().draw_calls > 0);
        assert!(renderer.stats().triangles > 1000);

        let pixels = target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("readback succeeds");
        let mut non_bg = 0usize;
        for px in pixels.as_chunks::<4>().0 {
            if px[0] > 40 || px[1] > 50 || px[2] > 80 {
                non_bg += 1;
            }
        }
        assert!(non_bg > 1000, "expected lit terrain pixels, got {non_bg}");
    }

    #[test]
    fn terrain_gpu_timings_2560x1440() {
        let Ok(gpu) = crate::GpuContext::headless_with(
            crate::GpuContextOptions::new().with_gpu_timings(true),
        ) else {
            return;
        };
        if !crate::timing::supports_gpu_timings(&gpu.device) {
            return;
        }
        let hf = std::sync::Arc::new(HeightField::procedural(512, 104_729));
        let camera = Camera::perspective(
            Vec3::new(40.0, 120.0, 290.0),
            Vec3::new(0.0, 62.0, -40.0),
            Vec3::Y,
            0.72,
            2560.0 / 1440.0,
            2.5,
            3400.0,
        );
        for &(grid_res, samples) in &[(64_u32, 1_u32), (64_u32, 4_u32), (128_u32, 1_u32)] {
            let formats = TargetFormats {
                samples,
                ..TargetFormats::default()
            };
            let mut renderer = crate::Renderer::new(&gpu.device, formats);
            assert!(renderer.set_gpu_timings(&gpu.queue, true));
            let target = crate::OffscreenTarget::new(&gpu.device, 2560, 1440, formats);
            let scene = Scene::new().with_background(0x2a3b52).with_terrain(
                TerrainConfig::new(std::sync::Arc::clone(&hf))
                    .with_world_size(2048.0)
                    .with_max_height(310.0)
                    .with_grid_resolution(grid_res)
                    .with_ring_count(6),
            );
            let mut times = Vec::new();
            for frame_idx in 0..32 {
                renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
                gpu.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .expect("device poll succeeds");
                if frame_idx >= 8
                    && let Some(t) = renderer.gpu_timings()
                    && let Some(ms) = t.pass_ms("scene")
                    && ms > 0.0
                {
                    times.push(ms);
                }
            }
            if !times.is_empty() {
                times.sort_by(|a, b| a.total_cmp(b));
                let med = times[times.len() / 2];
                let p90 = times[(times.len() * 9 / 10).min(times.len() - 1)];
                eprintln!(
                    "terrain 2560x1440 (grid={grid_res}, msaa={samples}x, tris={}): median={med:.3} ms, p90={p90:.3} ms (n={})",
                    renderer.stats().triangles,
                    times.len(),
                );
            }
        }
    }
}
