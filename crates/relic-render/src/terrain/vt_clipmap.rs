//! Camera-centered toroidal Clipmap Virtual Texture stack ([`TerrainVtClipmap`]).
//!
//! Maintains `clipmap_levels` (default `4`) concentric `Rgba8UnormSrgb` (albedo + roughness) and
//! `Rgba8Unorm` (XZ normal perturbation + decal mask + cavity AO) 2D array layers centered on the
//! camera's XZ projection. Tracks per-level integer texel origins `(ox, oz)` and uploads **only**
//! the newly exposed disjoint toroidal border rows/columns when the camera moves — uploading
//! **`0` bytes** when the camera is stationary.

use bytemuck::{Pod, Zeroable};
use glam::Vec2;
use relic_core::{
    MAX_TERRAIN_VT_CLIPMAP_LEVELS, TerrainConfig, VirtualTerrainConfig, hash_terrain_decals,
};

use super::vt_bake::{PreparedDecalList, VtBakeScratch, bake_virtual_rect};

/// GPU uniform buffer for Clipmap Virtual Terrain & Slope-Adaptive Triplanar Cliffs
/// (`128` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct TerrainVtUniforms {
    /// Per-level ring bounds:
    /// `xy` = ring world XZ center, `z` = `1.0 / (tile_resolution * level_texel_size_m)`,
    /// `w` = safe coverage half-extent `(0.5 * tile_resolution - 2.0) * level_texel_size_m`.
    pub ring_center_extent: [[f32; 4]; MAX_TERRAIN_VT_CLIPMAP_LEVELS as usize],
    /// `x` = active `clipmap_levels`, `y` = `tile_resolution`, `z` = `finest_texel_size_m`,
    /// `w` = `debug_mode` (`0 = Shaded`, `1 = ClipmapRings`, `2 = TriplanarBlend`).
    pub vt_params: [f32; 4],
    /// `x` = `1.0` when `triplanar_cliffs` is enabled else `0.0`,
    /// `y` = `triplanar_slope_start`, `z` = `triplanar_slope_end`,
    /// `w` = `1.0 / (triplanar_slope_end - triplanar_slope_start)`.
    pub triplanar_params: [f32; 4],
}

/// Live per-frame diagnostics reported by [`TerrainVtClipmap`] and [`super::TerrainPass::vt_stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TerrainVtStats {
    /// Number of active nested clipmap virtual texture rings.
    pub clipmap_levels: u32,
    /// Square texel resolution of each clipmap ring.
    pub tile_resolution: u32,
    /// Virtual texels baked and uploaded during the most recent `prepare` (`0` when stationary).
    pub texels_updated_last_frame: u64,
    /// Total texture bytes uploaded across both `Rgba8` clipmap arrays during the most recent
    /// `prepare` (`8 * texels_updated_last_frame`; `0` when stationary).
    pub bytes_uploaded_last_frame: u64,
    /// Number of `Queue::write_texture` sub-rectangle uploads issued on the most recent frame.
    pub upload_calls_last_frame: u32,
    /// Cumulative virtual texels baked across the lifetime of this clipmap stack.
    pub total_texels_baked: u64,
    /// Number of active world-space decals baked into the virtual texture rings.
    pub active_decals: u32,
    /// Current per-level integer virtual-texel origins `(ox, oz)`.
    pub level_origins: [[i32; 2]; MAX_TERRAIN_VT_CLIPMAP_LEVELS as usize],
}

/// Camera-centered toroidal Clipmap Virtual Texture stack backing [`super::TerrainPass`].
pub struct TerrainVtClipmap {
    clipmap_levels: u32,
    tile_resolution: u32,
    texture_generation: u64,
    content_signature: u64,
    albedo_texture: wgpu::Texture,
    normal_texture: wgpu::Texture,
    albedo_view: wgpu::TextureView,
    normal_view: wgpu::TextureView,
    level_origins: [[i32; 2]; MAX_TERRAIN_VT_CLIPMAP_LEVELS as usize],
    level_initialized: [bool; MAX_TERRAIN_VT_CLIPMAP_LEVELS as usize],
    prepared_decals: PreparedDecalList,
    albedo_scratch: Vec<u8>,
    normal_scratch: Vec<u8>,
    rect_albedo_scratch: Vec<u8>,
    rect_normal_scratch: Vec<u8>,
    bake_scratch: VtBakeScratch,
    stats: TerrainVtStats,
}

impl std::fmt::Debug for TerrainVtClipmap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TerrainVtClipmap")
            .field("clipmap_levels", &self.clipmap_levels)
            .field("tile_resolution", &self.tile_resolution)
            .field("texture_generation", &self.texture_generation)
            .field("stats", &self.stats)
            .finish()
    }
}

fn create_clipmap_array(
    device: &wgpu::Device,
    label: &str,
    format: wgpu::TextureFormat,
    resolution: u32,
    layers: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: resolution,
            height: resolution,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some(label),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        array_layer_count: Some(layers),
        ..Default::default()
    });
    (texture, view)
}

/// Deterministic content signature for everything baked into the planar XZ virtual textures.
///
/// Deliberately excludes `triplanar_cliffs`, `triplanar_slope_*`, and `debug_mode` so toggling
/// shader-only controls incurs `0` virtual-texel rebakes!
fn compute_bake_signature(terrain: &TerrainConfig, vt_cfg: VirtualTerrainConfig) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ terrain.heightmap.content_id();
    let mut mix = |bits: u32| {
        for b in bits.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    mix(terrain.world_size.to_bits());
    mix(terrain.max_height.to_bits());
    mix(terrain.origin[0].to_bits());
    mix(terrain.origin[1].to_bits());
    mix(vt_cfg.finest_texel_size_m.to_bits());
    mix(vt_cfg.clipmap_levels);
    mix(vt_cfg.tile_resolution);
    let pal = &terrain.palette;
    for c in pal
        .sand_color
        .into_iter()
        .chain(pal.grass_color)
        .chain(pal.rock_color)
        .chain(pal.snow_color)
    {
        mix(c.to_bits());
    }
    mix(pal.sandline.to_bits());
    mix(pal.snowline.to_bits());
    mix(pal.rock_slope.to_bits());
    h ^= hash_terrain_decals(&terrain.decals);
    h.wrapping_mul(0x0100_0000_01b3)
}

/// Splits a 1D virtual interval `[start .. start + len)` (`len <= res`) into 1 or 2 contiguous
/// physical toroidal intervals `(phys_start, sub_len, virt_start)` within `[0 .. res)`.
#[inline]
fn split_toroidal_span(start: i32, len: u32, res: u32) -> ([(u32, u32, i32); 2], usize) {
    if len == 0 {
        return ([(0, 0, 0); 2], 0);
    }
    let p0 = start.rem_euclid(res as i32) as u32;
    if p0 + len <= res {
        ([(p0, len, start), (0, 0, 0)], 1)
    } else {
        let first = res - p0;
        let second = len - first;
        ([(p0, first, start), (0, second, start + first as i32)], 2)
    }
}

impl TerrainVtClipmap {
    /// Allocates a new toroidal clipmap virtual texture stack for `vt_cfg`.
    pub fn new(device: &wgpu::Device, vt_cfg: VirtualTerrainConfig) -> Self {
        let clean = vt_cfg.sanitized();
        let layers = clean.clipmap_levels;
        let res = clean.tile_resolution;
        let (albedo_texture, albedo_view) = create_clipmap_array(
            device,
            "relic-terrain-vt-albedo",
            wgpu::TextureFormat::Rgba8UnormSrgb,
            res,
            layers,
        );
        let (normal_texture, normal_view) = create_clipmap_array(
            device,
            "relic-terrain-vt-normal",
            wgpu::TextureFormat::Rgba8Unorm,
            res,
            layers,
        );
        let tile_bytes = (res as usize) * (res as usize) * 4;
        Self {
            clipmap_levels: layers,
            tile_resolution: res,
            texture_generation: 1,
            content_signature: 0,
            albedo_texture,
            normal_texture,
            albedo_view,
            normal_view,
            level_origins: [[0, 0]; MAX_TERRAIN_VT_CLIPMAP_LEVELS as usize],
            level_initialized: [false; MAX_TERRAIN_VT_CLIPMAP_LEVELS as usize],
            prepared_decals: PreparedDecalList::default(),
            albedo_scratch: vec![0_u8; tile_bytes],
            normal_scratch: vec![0_u8; tile_bytes],
            rect_albedo_scratch: vec![0_u8; tile_bytes],
            rect_normal_scratch: vec![0_u8; tile_bytes],
            bake_scratch: VtBakeScratch::default(),
            stats: TerrainVtStats {
                clipmap_levels: layers,
                tile_resolution: res,
                ..TerrainVtStats::default()
            },
        }
    }

    /// Monotonic generation incremented only when the underlying GPU `D2Array` textures are
    /// recreated (so bind groups can remain cached across frames).
    #[inline]
    pub const fn texture_generation(&self) -> u64 {
        self.texture_generation
    }

    /// `D2Array` view of the `Rgba8UnormSrgb` albedo + roughness clipmap stack.
    #[inline]
    pub const fn albedo_view(&self) -> &wgpu::TextureView {
        &self.albedo_view
    }

    /// `D2Array` view of the `Rgba8Unorm` normal + decal-mask + AO clipmap stack.
    #[inline]
    pub const fn normal_view(&self) -> &wgpu::TextureView {
        &self.normal_view
    }

    /// Underlying `Rgba8UnormSrgb` `D2Array` texture (used by GPU toroidal continuity tests).
    #[inline]
    pub const fn albedo_texture(&self) -> &wgpu::Texture {
        &self.albedo_texture
    }

    /// Underlying `Rgba8Unorm` `D2Array` texture (used by GPU toroidal continuity tests).
    #[inline]
    pub const fn normal_texture(&self) -> &wgpu::Texture {
        &self.normal_texture
    }

    /// Diagnostics from the most recent [`Self::update`] call.
    #[inline]
    pub const fn stats(&self) -> TerrainVtStats {
        self.stats
    }

    fn ensure_dimensions(&mut self, device: &wgpu::Device, layers: u32, res: u32) {
        if self.clipmap_levels == layers && self.tile_resolution == res {
            return;
        }
        let (albedo_texture, albedo_view) = create_clipmap_array(
            device,
            "relic-terrain-vt-albedo",
            wgpu::TextureFormat::Rgba8UnormSrgb,
            res,
            layers,
        );
        let (normal_texture, normal_view) = create_clipmap_array(
            device,
            "relic-terrain-vt-normal",
            wgpu::TextureFormat::Rgba8Unorm,
            res,
            layers,
        );
        let tile_bytes = (res as usize) * (res as usize) * 4;
        self.clipmap_levels = layers;
        self.tile_resolution = res;
        self.texture_generation = self.texture_generation.wrapping_add(1);
        self.albedo_texture = albedo_texture;
        self.normal_texture = normal_texture;
        self.albedo_view = albedo_view;
        self.normal_view = normal_view;
        self.level_initialized = [false; MAX_TERRAIN_VT_CLIPMAP_LEVELS as usize];
        self.albedo_scratch.resize(tile_bytes, 0);
        self.normal_scratch.resize(tile_bytes, 0);
        self.rect_albedo_scratch.resize(tile_bytes, 0);
        self.rect_normal_scratch.resize(tile_bytes, 0);
    }

    /// Uploads a virtual texel rectangle `[ix0..ix0+w) × [iz0..iz0+h)` into physical toroidal
    /// coordinates of layer `level`, splitting cleanly across the toroidal wrap axes if needed.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal toroidal sub-rectangle uploader takes queue, terrain config, level, virtual rect bounds, texel scale, and counters"
    )]
    fn bake_and_upload_virtual_rect(
        &mut self,
        queue: &wgpu::Queue,
        terrain: &TerrainConfig,
        level: u32,
        ix0: i32,
        iz0: i32,
        w: u32,
        h: u32,
        texel_size_m: f32,
        texels_updated: &mut u64,
        upload_calls: &mut u32,
    ) {
        if w == 0 || h == 0 {
            return;
        }
        let res = self.tile_resolution;
        let (x_spans, nx) = split_toroidal_span(ix0, w, res);
        let (z_spans, nz) = split_toroidal_span(iz0, h, res);

        for &(pz, sub_h, viz) in &z_spans[..nz] {
            for &(px, sub_w, vix) in &x_spans[..nx] {
                let byte_len = (sub_w as usize) * (sub_h as usize) * 4;
                bake_virtual_rect(
                    terrain,
                    &self.prepared_decals,
                    &mut self.bake_scratch,
                    vix,
                    viz,
                    sub_w,
                    sub_h,
                    texel_size_m,
                    &mut self.rect_albedo_scratch[..byte_len],
                    &mut self.rect_normal_scratch[..byte_len],
                );
                let extent = wgpu::Extent3d {
                    width: sub_w,
                    height: sub_h,
                    depth_or_array_layers: 1,
                };
                let layout = wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(sub_w * 4),
                    rows_per_image: Some(sub_h),
                };
                let origin = wgpu::Origin3d {
                    x: px,
                    y: pz,
                    z: level,
                };
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.albedo_texture,
                        mip_level: 0,
                        origin,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &self.rect_albedo_scratch[..byte_len],
                    layout,
                    extent,
                );
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.normal_texture,
                        mip_level: 0,
                        origin,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &self.rect_normal_scratch[..byte_len],
                    layout,
                    extent,
                );
                *texels_updated += u64::from(sub_w) * u64::from(sub_h);
                *upload_calls += 2;
            }
        }
    }

    /// Updates toroidal ring origins for `camera_xz`, bakes & uploads **only** newly exposed
    /// perimeter strips (`0` bytes when stationary), and returns the frame's [`TerrainVtUniforms`].
    pub fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        terrain: &TerrainConfig,
        vt_cfg: VirtualTerrainConfig,
        camera_xz: Vec2,
    ) -> TerrainVtUniforms {
        let clean_vt = vt_cfg.sanitized();
        self.ensure_dimensions(device, clean_vt.clipmap_levels, clean_vt.tile_resolution);

        let sig = compute_bake_signature(terrain, clean_vt);
        if sig != self.content_signature {
            self.content_signature = sig;
            self.prepared_decals = PreparedDecalList::from_decals(&terrain.decals);
            self.level_initialized = [false; MAX_TERRAIN_VT_CLIPMAP_LEVELS as usize];
        }

        let res = clean_vt.tile_resolution;
        let res_i = res as i32;
        let mut texels_updated = 0_u64;
        let mut upload_calls = 0_u32;

        for level in 0..clean_vt.clipmap_levels {
            let li = level as usize;
            let s_l = clean_vt.level_texel_size_m(level);
            let new_origin = clean_vt.toroidal_origin_for_camera([camera_xz.x, camera_xz.y], level);

            if !self.level_initialized[li] {
                self.bake_and_upload_virtual_rect(
                    queue,
                    terrain,
                    level,
                    new_origin[0],
                    new_origin[1],
                    res,
                    res,
                    s_l,
                    &mut texels_updated,
                    &mut upload_calls,
                );
                self.level_origins[li] = new_origin;
                self.level_initialized[li] = true;
                continue;
            }

            let old_origin = self.level_origins[li];
            if new_origin == old_origin {
                // Stationary camera on this ring: 0 texels baked, 0 bytes uploaded!
                continue;
            }

            let dx = i64::from(new_origin[0]) - i64::from(old_origin[0]);
            let dz = i64::from(new_origin[1]) - i64::from(old_origin[1]);
            if dx.unsigned_abs() >= u64::from(res) || dz.unsigned_abs() >= u64::from(res) {
                self.bake_and_upload_virtual_rect(
                    queue,
                    terrain,
                    level,
                    new_origin[0],
                    new_origin[1],
                    res,
                    res,
                    s_l,
                    &mut texels_updated,
                    &mut upload_calls,
                );
                self.level_origins[li] = new_origin;
                continue;
            }

            // 1. Newly exposed X columns covering full new Z range [new_oz .. new_oz + res).
            let dx_i = dx as i32;
            if dx_i > 0 {
                self.bake_and_upload_virtual_rect(
                    queue,
                    terrain,
                    level,
                    old_origin[0] + res_i,
                    new_origin[1],
                    dx_i as u32,
                    res,
                    s_l,
                    &mut texels_updated,
                    &mut upload_calls,
                );
            } else if dx_i < 0 {
                self.bake_and_upload_virtual_rect(
                    queue,
                    terrain,
                    level,
                    new_origin[0],
                    new_origin[1],
                    (-dx_i) as u32,
                    res,
                    s_l,
                    &mut texels_updated,
                    &mut upload_calls,
                );
            }

            // 2. Newly exposed Z rows covering ONLY the retained X intersection so corner texels
            // are never baked or uploaded twice.
            let x_keep_start = new_origin[0].max(old_origin[0]);
            let x_keep_end = (new_origin[0] + res_i).min(old_origin[0] + res_i);
            let x_keep_w = (x_keep_end - x_keep_start).max(0) as u32;
            let dz_i = dz as i32;
            if dz_i > 0 && x_keep_w > 0 {
                self.bake_and_upload_virtual_rect(
                    queue,
                    terrain,
                    level,
                    x_keep_start,
                    old_origin[1] + res_i,
                    x_keep_w,
                    dz_i as u32,
                    s_l,
                    &mut texels_updated,
                    &mut upload_calls,
                );
            } else if dz_i < 0 && x_keep_w > 0 {
                self.bake_and_upload_virtual_rect(
                    queue,
                    terrain,
                    level,
                    x_keep_start,
                    new_origin[1],
                    x_keep_w,
                    (-dz_i) as u32,
                    s_l,
                    &mut texels_updated,
                    &mut upload_calls,
                );
            }

            self.level_origins[li] = new_origin;
        }

        self.stats = TerrainVtStats {
            clipmap_levels: clean_vt.clipmap_levels,
            tile_resolution: res,
            texels_updated_last_frame: texels_updated,
            bytes_uploaded_last_frame: texels_updated * 8,
            upload_calls_last_frame: upload_calls,
            total_texels_baked: self.stats.total_texels_baked.saturating_add(texels_updated),
            active_decals: self.prepared_decals.len(),
            level_origins: self.level_origins,
        };

        let mut ring_center_extent = [[0.0_f32; 4]; MAX_TERRAIN_VT_CLIPMAP_LEVELS as usize];
        let half_r = 0.5 * res as f32;
        for (level, slot) in ring_center_extent
            .iter_mut()
            .enumerate()
            .take(clean_vt.clipmap_levels as usize)
        {
            let s_l = clean_vt.level_texel_size_m(level as u32);
            let span = (res as f32 * s_l).max(1e-3);
            let origin = self.level_origins[level];
            let cx = (origin[0] as f32 + half_r) * s_l;
            let cz = (origin[1] as f32 + half_r) * s_l;
            // 2-texel guard margin inside the outer wraparound frontier guarantees Repeat bilinear
            // filtering never touches the outer tear line.
            let safe_half = (half_r - 2.0).max(1.0) * s_l;
            *slot = [cx, cz, 1.0 / span, safe_half];
        }

        let inv_slope_span =
            1.0 / (clean_vt.triplanar_slope_end - clean_vt.triplanar_slope_start).max(1e-3);
        TerrainVtUniforms {
            ring_center_extent,
            vt_params: [
                clean_vt.clipmap_levels as f32,
                res as f32,
                clean_vt.finest_texel_size_m,
                clean_vt.debug_mode.as_u32() as f32,
            ],
            triplanar_params: [
                if clean_vt.triplanar_cliffs { 1.0 } else { 0.0 },
                clean_vt.triplanar_slope_start,
                clean_vt.triplanar_slope_end,
                inv_slope_span,
            ],
        }
    }
}
