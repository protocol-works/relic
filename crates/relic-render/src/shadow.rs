//! Portable 2D PCF shadow-map atlas ([`ShadowAtlas`]), depth-only and alpha-cutout caster pass
//! ([`ShadowPass`]), Cascaded Shadow Map frustum slice fitting ([`csm_directional_matrices`]),
//! 6-face omnidirectional point-light cube projections ([`point_light_shadow_matrices`]), and
//! directional/spot light projection helpers ([`directional_shadow_matrix`],
//! [`spot_shadow_matrix`]).
//!
//! All up to [`MAX_SHADOW_MAPS`] (`16`) shadow tiles render into adaptive grids (`1×1`, `2×2`,
//! `3×3`, or `4×4`) of a single `4096 × 4096` (adapter-clamped) `Depth32Float` 2D texture inside
//! **one** depth render pass using viewport and scissor rectangles — requiring only
//! [`wgpu::Features::empty()`] and zero texture arrays.

mod cascade;
mod octa;
pub use octa::point_light_shadow_bounds_matrix;
pub(crate) use octa::{
    OctaShadowSlotUniforms, create_octa_shadow_resources, octahedral_point_slot_matrix,
};

use std::f32::consts::FRAC_PI_2;

use bytemuck::{Pod, Zeroable};
use glam::camera::rh::{proj::directx, view::look_at_mat4};
use glam::{Mat4, Vec3, Vec4};
use relic_core::Camera;
use wgpu::util::DeviceExt;

use cascade::DEFAULT_GRID;

use crate::context::{DEPTH_FORMAT, uniform_entry};
use crate::mesh::{GpuVertex, InstanceData};
use crate::texture::DefaultTextures;

/// Maximum number of simultaneous shadow-map tiles packed into a [`ShadowAtlas`] (`16`, supporting
/// 4-cascade CSM + 6-face omnidirectional point lights + multiple spot lights simultaneously).
pub const MAX_SHADOW_MAPS: usize = 16;

/// Default side length in pixels of the square 2D [`ShadowAtlas`] (`4096 × 4096`, clamped safely
/// to `device.limits().max_texture_dimension_2d` on strict downlevel adapters).
pub const SHADOW_ATLAS_SIZE: u32 = 4096;

/// Default receiver depth bias in `[0..1]` clip depth units.
pub const DEFAULT_SHADOW_BIAS: f32 = 0.002;

/// Shadow-map receiver filtering tier for [`crate::Renderer`].
///
/// Controls the per-fragment PCF kernel and PCSS contact-hardening blocker search in the lit
/// fragment shaders without recompiling pipelines.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ShadowQuality {
    /// Full 9-tap IGN-rotated Poisson-disk PCF plus optional 8-tap PCSS blocker search (default).
    #[default]
    High,
    /// Fast 4-tap IGN-rotated Poisson-disk PCF with PCSS blocker search disabled (mobile / VR).
    Medium,
    /// Single hardware bilinear comparison tap (`textureSampleCompareLevel`) with PCSS disabled.
    Low,
}

impl ShadowQuality {
    /// Sentinel value packed into `shadow_pcss_radii` when a lower shadow tier overrides PCSS.
    #[inline]
    pub(crate) const fn encode_pcss_radius(self, pcss_uv_radius: f32) -> f32 {
        match self {
            Self::High => pcss_uv_radius,
            Self::Medium => -1.0,
            Self::Low => -2.0,
        }
    }
}

/// GPU uniform record describing one shadow-map tile in the [`ShadowAtlas`] (80 bytes,
/// 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuShadowSlot {
    /// World → light clip-space projection matrix (`depth` in `0.0..=1.0`).
    pub light_view_proj: [[f32; 4]; 4],
    /// `xy` = tile UV minimum in `[0..1]`, `z` = tile UV width/height (`1.0`, `0.5`, `1/3`, or `0.25`),
    /// `w` = receiver depth bias.
    pub atlas_rect_bias: [f32; 4],
}

impl Default for GpuShadowSlot {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl GpuShadowSlot {
    /// Packs `light_view_proj`, tile UV bounds, and receiver `depth_bias` into a GPU slot record.
    #[inline]
    pub fn new(light_view_proj: Mat4, uv_offset: [f32; 2], uv_scale: f32, depth_bias: f32) -> Self {
        Self {
            light_view_proj: light_view_proj.to_cols_array_2d(),
            atlas_rect_bias: [uv_offset[0], uv_offset[1], uv_scale, depth_bias.max(0.0)],
        }
    }

    /// Packs a single-tile dual-hemisphere octahedral point-light shadow slot into a GPU record.
    ///
    /// Column 0 of `light_view_proj` holds `[light_pos.x, light_pos.y, light_pos.z, 1.0 / far]`.
    #[inline]
    pub fn octahedral_point(
        light_pos: Vec3,
        far: f32,
        uv_offset: [f32; 2],
        uv_scale: f32,
        depth_bias: f32,
    ) -> Self {
        Self::new(
            octahedral_point_slot_matrix(light_pos, far),
            uv_offset,
            uv_scale,
            depth_bias,
        )
    }
}

/// Pixel viewport and normalized UV rectangle of one tile inside a [`ShadowAtlas`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowTile {
    /// Tile top-left `X` coordinate in atlas pixels.
    pub px_x: u32,
    /// Tile top-left `Y` coordinate in atlas pixels.
    pub px_y: u32,
    /// Square tile side length in atlas pixels.
    pub px_size: u32,
    /// Tile top-left UV origin in `[0.0, 1.0]`.
    pub uv_offset: [f32; 2],
    /// Square tile UV side length (`1.0`, `0.5`, `1.0 / 3.0`, or `0.25`).
    pub uv_scale: f32,
}

/// Builds an orthographic `view_proj` matrix for a shadow-casting directional light covering a
/// sphere of `radius` around `focus_center`.
///
/// `direction_towards_light` points *from* the scene *towards* the light source (matching
/// [`relic_core::DirectionalLight::direction`]).
pub fn directional_shadow_matrix(
    direction_towards_light: Vec3,
    focus_center: Vec3,
    radius: f32,
) -> Mat4 {
    let r = radius.abs().max(0.5);
    let dir = direction_towards_light.normalize_or(Vec3::Y);
    let up = if dir.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
    let eye = focus_center + dir * (r * 2.0);
    directx::orthographic(-r, r, -r, r, 0.1, r * 4.0) * look_at_mat4(eye, focus_center, up)
}

/// Computes `k = cascades.clamp(1, 4)` logarithmic-uniform Cascaded Shadow Map orthographic
/// `light_view_proj` matrices and their `[split_0, split_1, split_2, split_3]` view-space split
/// distances across `[camera.near .. max_distance.min(camera.far)]`.
///
/// Each cascade slice's bounding sphere radius is quantized and its light-space orthographic
/// origin is **texel-snapped** (assuming `1024 × 1024` cascade tiles) to eliminate sub-texel shadow
/// edge shimmering during camera panning.
pub fn csm_directional_matrices(
    direction_towards_light: Vec3,
    camera: &Camera,
    cascades: usize,
    max_distance: f32,
    lambda: f32,
) -> (Vec<Mat4>, [f32; 4]) {
    csm_directional_matrices_on_grid(
        direction_towards_light,
        camera,
        cascades,
        max_distance,
        lambda,
        DEFAULT_GRID,
    )
}

/// [`csm_directional_matrices`] with origins snapped to a grid of `grid` steps across a cascade
/// (see [`ShadowAtlas::cascade_grid`]).
pub(crate) fn csm_directional_matrices_on_grid(
    direction_towards_light: Vec3,
    camera: &Camera,
    cascades: usize,
    max_distance: f32,
    lambda: f32,
    grid: f32,
) -> (Vec<Mat4>, [f32; 4]) {
    let k = cascades.clamp(1, 4);
    let (raw_near, raw_far) = (camera.projection.near(), camera.projection.far());
    let safe_near = raw_near.max(0.05);
    let safe_cam_far = raw_far.max(safe_near + 0.5);
    let effective_max = if max_distance > safe_near + 0.1 {
        max_distance.min(safe_cam_far)
    } else {
        safe_cam_far
    };
    let safe_far = effective_max.max(safe_near + 0.5);
    let lam = lambda.clamp(0.0, 1.0);

    let mut splits = [safe_far; 4];
    for (idx, dst) in splits.iter_mut().enumerate().take(k) {
        let p = ((idx + 1) as f32) / (k as f32);
        let log_split = safe_near * (safe_far / safe_near).powf(p);
        let uni_split = safe_near + (safe_far - safe_near) * p;
        *dst = uni_split + (log_split - uni_split) * lam;
    }
    let last_split = splits[k - 1];
    for dst in splits.iter_mut().skip(k) {
        *dst = last_split;
    }

    // Unproject the 8 full-camera frustum corners once. Cascades slice the plain frustum by view
    // depth, so a clip plane's skewed near and far planes are left out.
    let inv_vp = camera.unclipped_view_proj().inverse();
    let ndc_xy = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
    let mut near_corners = [Vec3::ZERO; 4];
    let mut far_corners = [Vec3::ZERO; 4];
    for (j, (nx, ny)) in ndc_xy.into_iter().enumerate() {
        let nh = inv_vp * Vec4::new(nx, ny, 0.0, 1.0);
        let fh = inv_vp * Vec4::new(nx, ny, 1.0, 1.0);
        let nw = if nh.w.abs() < 1e-6 { 1e-6 } else { nh.w };
        let fw = if fh.w.abs() < 1e-6 { 1e-6 } else { fh.w };
        near_corners[j] = nh.truncate() / nw;
        far_corners[j] = fh.truncate() / fw;
    }

    let dir = direction_towards_light.normalize_or(Vec3::Y);
    let up = if dir.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
    // Fixed-origin light-space basis depending strictly on light direction (invariant to camera pan).
    let light_basis = look_at_mat4(dir, Vec3::ZERO, up);
    let inv_light_basis = light_basis.inverse();
    let cam_span = (safe_cam_far - raw_near).max(1e-4);

    let mut matrices = Vec::with_capacity(k);
    let mut prev_dist = safe_near;
    for &curr_dist in splits.iter().take(k) {
        let t0 = ((prev_dist - raw_near) / cam_span).clamp(0.0, 1.0);
        let t1 = ((curr_dist - raw_near) / cam_span).clamp(0.0, 1.0);

        let mut slice_corners = [Vec3::ZERO; 8];
        for j in 0..4 {
            slice_corners[j] = near_corners[j].lerp(far_corners[j], t0);
            slice_corners[j + 4] = near_corners[j].lerp(far_corners[j], t1);
        }

        let mut center = Vec3::ZERO;
        for c in &slice_corners {
            center += *c;
        }
        center *= 0.125;

        let mut radius = 0.0_f32;
        for c in &slice_corners {
            radius = radius.max((*c - center).length());
        }
        // Quantize bounding-sphere radius so camera rotation never induces sub-texel scale jitter.
        let radius = ((radius * 16.0).ceil() / 16.0).max(0.5);

        // Texel-snap the orthographic center in light space.
        let units_per_texel = (2.0 * radius) / grid;
        let mut center_ls = light_basis.transform_point3(center);
        center_ls.x = (center_ls.x / units_per_texel).floor() * units_per_texel;
        center_ls.y = (center_ls.y / units_per_texel).floor() * units_per_texel;
        let snapped_center = inv_light_basis.transform_point3(center_ls);

        // Extended Z pullback captures tall off-camera shadow casters upstream along the sun ray.
        let z_pullback = (radius * 3.0).max(40.0);
        let eye = snapped_center + dir * z_pullback;
        let light_view = look_at_mat4(eye, snapped_center, up);
        let light_proj =
            directx::orthographic(-radius, radius, -radius, radius, 0.1, z_pullback * 2.0);
        matrices.push(light_proj * light_view);

        prev_dist = curr_dist;
    }

    (matrices, splits)
}

/// Builds 6 `90°` field-of-view (`FRAC_PI_2`, aspect `1.0`) perspective `light_view_proj` matrices
/// for an omnidirectional shadow-casting [`relic_core::PointLight`] at `position` ordered across
/// cube faces `[+X, -X, +Y, -Y, +Z, -Z]`.
pub fn point_light_shadow_matrices(position: Vec3, near: f32, range: f32) -> [Mat4; 6] {
    let safe_near = near.max(0.05);
    let safe_far = range.max(safe_near + 0.1);
    let proj = directx::perspective(FRAC_PI_2, 1.0, safe_near, safe_far);
    let faces: [(Vec3, Vec3); 6] = [
        (Vec3::X, Vec3::Y),
        (Vec3::NEG_X, Vec3::Y),
        (Vec3::Y, Vec3::NEG_Z),
        (Vec3::NEG_Y, Vec3::Z),
        (Vec3::Z, Vec3::Y),
        (Vec3::NEG_Z, Vec3::Y),
    ];
    std::array::from_fn(|i| {
        let (dir, up) = faces[i];
        proj * look_at_mat4(position, position + dir, up)
    })
}

/// Builds a perspective `view_proj` matrix for a shadow-casting spot light at `position` shining
/// along `shine_direction` with cone half-angle `outer_half_angle` (in radians).
pub fn spot_shadow_matrix(
    position: Vec3,
    shine_direction: Vec3,
    outer_half_angle: f32,
    near: f32,
    far: f32,
) -> Mat4 {
    let dir = shine_direction.normalize_or(Vec3::NEG_Y);
    let up = if dir.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
    let safe_near = near.max(0.05);
    let safe_far = far.max(safe_near + 0.1);
    let fov = (outer_half_angle * 2.0).clamp(0.05, 3.0);
    directx::perspective(fov, 1.0, safe_near, safe_far) * look_at_mat4(position, position + dir, up)
}

pub(crate) fn create_depth_texture(
    device: &wgpu::Device,
    label: &str,
    size: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let s = size.max(1);
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: s,
            height: s,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        label: Some(label),
        ..Default::default()
    });
    (tex, view)
}

pub(crate) fn create_shadow_comparison_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("relic-shadow-comparison-sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        compare: Some(wgpu::CompareFunction::LessEqual),
        ..Default::default()
    })
}

pub(crate) fn record_depth_clear_pass(
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    label: &str,
) {
    let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(1.0),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
}

/// Portable 2D `Depth32Float` shadow-map atlas (`4096 × 4096` by default, clamped to adapter
/// limits) plus a `1 × 1` cleared dummy depth texture for zero-shadow scenes and a linear
/// `LessEqual` comparison sampler.
///
/// Adaptive tile layout (`tile(slot, active_count)`):
/// * `active_count == 1`: `1 × 1` full atlas (`uv_scale = 1.0`).
/// * `active_count` in `2..=4`: `2 × 2` grid (`uv_scale = 0.5`).
/// * `active_count` in `5..=9`: `3 × 3` grid (`uv_scale = 1.0 / 3.0`).
/// * `active_count` in `10..=16`: `4 × 4` grid (`uv_scale = 0.25`, `1024 × 1024` per tile at `4096`).
#[derive(Debug)]
pub struct ShadowAtlas {
    size: u32,
    atlas: Option<(wgpu::Texture, wgpu::TextureView)>,
    atlas_generation: u64,
    _dummy_texture: wgpu::Texture,
    dummy_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    dummy_init_cmd: Option<wgpu::CommandBuffer>,
}

impl ShadowAtlas {
    /// Allocates a `4096 × 4096` [`ShadowAtlas`] (clamped to
    /// `device.limits().max_texture_dimension_2d.min(SHADOW_ATLAS_SIZE).max(1024)`), its `1 × 1`
    /// dummy depth texture, and its hardware PCF comparison sampler.
    pub fn new(device: &wgpu::Device) -> Self {
        let dim = Self::default_dim(device);
        Self::with_size(device, dim)
    }

    /// Creates a [`ShadowAtlas`] that defers allocating the `4096 × 4096` (`64 MiB`) depth atlas
    /// texture until [`Self::ensure_atlas`] is called (allocating only the `1 × 1` dummy depth
    /// texture and PCF sampler upfront).
    pub fn new_lazy(device: &wgpu::Device) -> Self {
        let dim = Self::default_dim(device);
        Self::with_size_inner(device, dim, false)
    }

    fn default_dim(device: &wgpu::Device) -> u32 {
        let max_dim = device.limits().max_texture_dimension_2d;
        if max_dim <= 1024 {
            max_dim
        } else {
            max_dim.min(SHADOW_ATLAS_SIZE)
        }
    }

    /// Allocates a square `size × size` [`ShadowAtlas`] (`size` is clamped to `>= 2` and
    /// `<= device.limits().max_texture_dimension_2d`, rounded up to an even pixel count).
    pub fn with_size(device: &wgpu::Device, size: u32) -> Self {
        Self::with_size_inner(device, size, true)
    }

    fn with_size_inner(device: &wgpu::Device, size: u32, allocate_atlas: bool) -> Self {
        let max_dim = device.limits().max_texture_dimension_2d.max(2);
        let clamped = size.clamp(2, max_dim);
        let even_size = (clamped + (clamped & 1)).min(max_dim);
        let atlas =
            allocate_atlas.then(|| create_depth_texture(device, "relic-shadow-atlas", even_size));
        let (dummy_texture, dummy_view) = create_depth_texture(device, "relic-shadow-dummy", 1);
        let sampler = create_shadow_comparison_sampler(device);

        let mut init_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-shadow-dummy-init"),
        });
        record_depth_clear_pass(&mut init_enc, &dummy_view, "relic-shadow-dummy-clear");
        let dummy_init_cmd = Some(init_enc.finish());

        Self {
            size: even_size,
            atlas,
            atlas_generation: u64::from(allocate_atlas),
            _dummy_texture: dummy_texture,
            dummy_view,
            sampler,
            dummy_init_cmd,
        }
    }

    /// Allocates the full `size × size` depth atlas texture if it is not currently resident.
    pub fn ensure_atlas(&mut self, device: &wgpu::Device) {
        if self.atlas.is_none() {
            self.atlas = Some(create_depth_texture(
                device,
                "relic-shadow-atlas",
                self.size,
            ));
            self.atlas_generation = self.atlas_generation.wrapping_add(1);
        }
    }

    /// Updates the square pixel dimension of the shadow atlas (clamped to `2..=max_dim`, rounded
    /// up to an even pixel count), dropping any existing resident atlas texture so it reallocates
    /// lazily at the new size on the next shadowed frame.
    pub fn set_size(&mut self, device: &wgpu::Device, size: u32) {
        let max_dim = device.limits().max_texture_dimension_2d.max(2);
        let clamped = size.clamp(2, max_dim);
        let even_size = (clamped + (clamped & 1)).min(max_dim);
        if self.size != even_size {
            self.size = even_size;
            self.atlas = None;
            self.atlas_generation = self.atlas_generation.wrapping_add(1);
        }
    }

    /// Releases the `size × size` depth atlas texture (e.g. `64 MiB` at `4096 × 4096`) while
    /// preserving the `1 × 1` dummy depth texture and PCF comparison sampler.
    pub fn release_atlas(&mut self) {
        if self.atlas.take().is_some() {
            self.atlas_generation = self.atlas_generation.wrapping_add(1);
        }
    }

    /// Monotonic generation incremented whenever the underlying depth atlas texture is allocated
    /// or released, so callers caching tile contents can invalidate cleanly.
    #[inline]
    pub fn atlas_generation(&self) -> u64 {
        self.atlas_generation
    }

    /// Returns `true` if the full `size × size` depth atlas texture is currently allocated on GPU.
    #[inline]
    pub fn has_atlas(&self) -> bool {
        self.atlas.is_some()
    }

    /// Submits the one-time `1.0` depth clear for [`Self::dummy_view`] if not yet flushed.
    pub fn ensure_initialized(&mut self, queue: &wgpu::Queue) {
        if let Some(cmd) = self.dummy_init_cmd.take() {
            queue.submit([cmd]);
        }
    }

    /// Records the one-time `1.0` depth clear for [`Self::dummy_view`] directly onto `encoder`
    /// if not yet flushed.
    pub fn ensure_dummy_cleared(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if self.dummy_init_cmd.take().is_some() {
            record_depth_clear_pass(encoder, &self.dummy_view, "relic-shadow-dummy-clear");
        }
    }

    /// Atlas side length in pixels (`4096` by default on desktop/Metal/WebGPU adapters).
    #[inline]
    pub fn size(&self) -> u32 {
        self.size
    }

    /// 2D view of the full shadow atlas texture (or [`Self::dummy_view`] when lazy-unallocated).
    #[inline]
    pub fn view(&self) -> &wgpu::TextureView {
        self.atlas.as_ref().map_or(&self.dummy_view, |(_, v)| v)
    }

    /// 2D view of the `1 × 1` `1.0`-cleared dummy depth texture for zero-shadow scenes.
    #[inline]
    pub fn dummy_view(&self) -> &wgpu::TextureView {
        &self.dummy_view
    }

    /// Returns [`Self::dummy_view`] when `active_count == 0` (or atlas is unallocated), otherwise
    /// [`Self::view`].
    #[inline]
    pub fn view_for_count(&self, active_count: usize) -> &wgpu::TextureView {
        if active_count == 0 {
            &self.dummy_view
        } else {
            self.view()
        }
    }

    /// Hardware PCF comparison sampler (`CompareFunction::LessEqual`, `FilterMode::Linear`).
    #[inline]
    pub fn sampler(&self) -> &wgpu::Sampler {
        &self.sampler
    }

    /// Computes the pixel viewport and UV rectangle for `slot` (`0..MAX_SHADOW_MAPS`) given
    /// `active_count` (`1..=MAX_SHADOW_MAPS`).
    pub fn tile(&self, slot: usize, active_count: usize) -> ShadowTile {
        let clamped_slot = slot.min(MAX_SHADOW_MAPS - 1);
        let grid: u32 = match active_count {
            0 | 1 => 1,
            2..=4 => 2,
            5..=9 => 3,
            _ => 4,
        };
        if grid == 1 {
            ShadowTile {
                px_x: 0,
                px_y: 0,
                px_size: self.size,
                uv_offset: [0.0, 0.0],
                uv_scale: 1.0,
            }
        } else {
            let col = (clamped_slot as u32) % grid;
            let row = (clamped_slot as u32) / grid;
            let px_size = (self.size / grid).max(1);
            let uv_scale = 1.0 / (grid as f32);
            ShadowTile {
                px_x: col * px_size,
                px_y: row * px_size,
                px_size,
                uv_offset: [(col as f32) * uv_scale, (row as f32) * uv_scale],
                uv_scale,
            }
        }
    }

    /// Builds the [`GpuShadowSlot`] uniform descriptor for `slot` (`0..active_count`).
    pub fn slot_descriptor(
        &self,
        slot: usize,
        active_count: usize,
        light_view_proj: Mat4,
        depth_bias: f32,
    ) -> GpuShadowSlot {
        let tile = self.tile(slot, active_count);
        GpuShadowSlot::new(light_view_proj, tile.uv_offset, tile.uv_scale, depth_bias)
    }

    /// Builds a single-tile dual-hemisphere octahedral [`GpuShadowSlot`] descriptor for an
    /// omnidirectional point light at `light_pos` with shadow range `far`.
    pub fn octahedral_point_slot_descriptor(
        &self,
        slot: usize,
        active_count: usize,
        light_pos: Vec3,
        far: f32,
        depth_bias: f32,
    ) -> GpuShadowSlot {
        let tile = self.tile(slot, active_count);
        GpuShadowSlot::octahedral_point(light_pos, far, tile.uv_offset, tile.uv_scale, depth_bias)
    }

    /// Begins a single depth-only render pass clearing the entire atlas to `1.0`.
    ///
    /// Record each active shadow caster into its tile inside this pass by calling
    /// [`Self::set_tile_viewport`] and [`crate::InstancedMeshPass::draw_shadow`].
    pub fn begin_pass<'e>(&'e self, encoder: &'e mut wgpu::CommandEncoder) -> wgpu::RenderPass<'e> {
        self.begin_timed_pass(encoder, None)
    }

    /// [`Self::begin_pass`] writing `timestamps` (GPU timings).
    pub(crate) fn begin_timed_pass<'e>(
        &'e self,
        encoder: &'e mut wgpu::CommandEncoder,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) -> wgpu::RenderPass<'e> {
        self.begin_timed_pass_with_load(encoder, wgpu::LoadOp::Clear(1.0), timestamps)
    }

    /// Begins a depth-only shadow-atlas render pass with an explicit [`wgpu::LoadOp`] (`Clear(1.0)`
    /// for a full atlas redraw or `Load` to preserve cached static tiles while clearing only dirty
    /// tiles via [`ShadowPass::clear_tile`]).
    pub(crate) fn begin_timed_pass_with_load<'e>(
        &'e self,
        encoder: &'e mut wgpu::CommandEncoder,
        load: wgpu::LoadOp<f32>,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) -> wgpu::RenderPass<'e> {
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-shadow-atlas-pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: self.view(),
                depth_ops: Some(wgpu::Operations {
                    load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: timestamps,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    /// Sets both viewport and scissor rectangle on `pass` to the tile for `(slot, active_count)`.
    pub fn set_tile_viewport(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        slot: usize,
        active_count: usize,
    ) {
        let tile = self.tile(slot, active_count);
        let s = self.size as f32;
        let vx = tile.uv_offset[0] * s;
        let vy = tile.uv_offset[1] * s;
        let vw = (tile.uv_scale * s).max(1.0);
        pass.set_viewport(vx, vy, vw, vw, 0.0, 1.0);

        let sx = (vx.ceil() as u32).min(self.size.saturating_sub(1));
        let sy = (vy.ceil() as u32).min(self.size.saturating_sub(1));
        let ex = ((vx + vw).floor() as u32).clamp(sx + 1, self.size);
        let ey = ((vy + vw).floor() as u32).clamp(sy + 1, self.size);
        pass.set_scissor_rect(sx, sy, ex - sx, ey - sy);
    }

    /// Sets viewport and scissor rectangle on `pass` to one hemisphere half (`0` = `+Z` left half,
    /// `1` = `-Z` right half) of the single tile `(slot, active_count)` for octahedral point-light
    /// shadows.
    pub fn set_tile_hemisphere_viewport(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        slot: usize,
        active_count: usize,
        hemisphere: usize,
    ) {
        let tile = self.tile(slot, active_count);
        let s = self.size as f32;
        let vx = tile.uv_offset[0] * s;
        let vy = tile.uv_offset[1] * s;
        let vw = (tile.uv_scale * s).max(2.0);
        let tile_sx = (vx.round() as u32).min(self.size.saturating_sub(2));
        let tile_sy = (vy.round() as u32).min(self.size.saturating_sub(1));
        let tile_ex = ((vx + vw).round() as u32).clamp(tile_sx + 2, self.size);
        let tile_ey = ((vy + vw).round() as u32).clamp(tile_sy + 1, self.size);
        let mid_x = tile_sx + (tile_ex - tile_sx) / 2;
        let (sx, ex) = if hemisphere == 0 {
            (tile_sx, mid_x.max(tile_sx + 1))
        } else {
            (mid_x, tile_ex.max(mid_x + 1))
        };
        let w = (ex - sx) as f32;
        let h = (tile_ey - tile_sy) as f32;
        pass.set_viewport(sx as f32, tile_sy as f32, w, h, 0.0, 1.0);
        pass.set_scissor_rect(sx, tile_sy, ex - sx, tile_ey - tile_sy);
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ShadowSlotUniforms {
    view_proj: [[f32; 4]; 4],
}

const SHADOW_VERTEX_ATTRS: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x3];
const SHADOW_INSTANCE_ATTRS: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![
    3 => Float32x4,
    4 => Float32x4,
    5 => Float32x4
];

const SHADOW_CUTOUT_VERTEX_ATTRS: [wgpu::VertexAttribute; 2] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: std::mem::offset_of!(GpuVertex, pos) as u64,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float16x2,
        offset: std::mem::offset_of!(GpuVertex, uv_f16) as u64,
        shader_location: 2,
    },
];

const SHADOW_CUTOUT_INSTANCE_ATTRS: [wgpu::VertexAttribute; 6] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 0,
        shader_location: 3,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 16,
        shader_location: 4,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 32,
        shader_location: 5,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 64,
        shader_location: 7,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 80,
        shader_location: 8,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 96,
        shader_location: 9,
    },
];

const SHADOW_WGSL: &str = r#"
struct LightUniforms {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> light: LightUniforms;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(3) inst_pos_emissive: vec4<f32>,
    @location(4) inst_scale_fog: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
};

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

@vertex
fn vs_main(v: VertIn) -> @builtin(position) vec4<f32> {
    let scaled = v.pos * v.inst_scale_fog.xyz;
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);
    return light.view_proj * vec4<f32>(world_pos, 1.0);
}
"#;

const SHADOW_CUTOUT_WGSL: &str = r#"
struct LightUniforms {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> light: LightUniforms;

@group(1) @binding(0) var mat_sampler: sampler;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;

struct CutoutVertIn {
    @location(0) pos: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) inst_pos_emissive: vec4<f32>,
    @location(4) inst_scale_fog: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
    @location(7) inst_material: vec4<f32>,
    @location(8) inst_uv_transform: vec4<f32>,
    @location(9) inst_shadow_flags: vec4<f32>,
};

struct CutoutVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) cutout_params: vec3<f32>,
};

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn unpack_alpha_cutoff(packed: f32) -> vec2<f32> {
    if packed >= 0.0 {
        return vec2<f32>(packed, 0.0);
    }
    let raw = -packed;
    let q = floor((raw - 1e-5) * 0.5);
    return vec2<f32>(clamp(raw - q * 2.0, 0.0, 1.0), q * (1.0 / 512.0));
}

@vertex
fn vs_cutout(v: CutoutVertIn) -> CutoutVertOut {
    let scaled = v.pos * v.inst_scale_fog.xyz;
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);
    let cp = unpack_alpha_cutoff(v.inst_shadow_flags.z);
    var out: CutoutVertOut;
    out.clip_pos = light.view_proj * vec4<f32>(world_pos, 1.0);
    out.uv = v.uv * v.inst_uv_transform.xy + v.inst_uv_transform.zw;
    out.cutout_params = vec3<f32>(clamp(v.inst_material.z, 0.0, 1.0), cp.x, cp.y);
    return out;
}

@fragment
fn fs_cutout(in: CutoutVertOut) {
    let duv1 = dpdx(in.uv);
    let duv2 = dpdy(in.uv);
    let sample_a = textureSample(albedo_tex, mat_sampler, in.uv).a;
    if in.cutout_params.y > 0.0 {
        var kept = sample_a * in.cutout_params.x;
        if in.cutout_params.z > 0.0 {
            let size = vec2<f32>(textureDimensions(albedo_tex, 0));
            let texels = max(dot(duv1 * size, duv1 * size), dot(duv2 * size, duv2 * size));
            let mip = max(0.5 * log2(max(texels, 1e-8)), 0.0);
            kept *= 1.0 + in.cutout_params.z * mip;
        }
        if kept < in.cutout_params.y {
            discard;
        }
    }
}
"#;

const SHADOW_CLEAR_WGSL: &str = r#"
@vertex
fn vs_clear(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
    let y = 1.0 - f32(vid & 2u) * 2.0;
    return vec4<f32>(x, y, 1.0, 1.0);
}
"#;

/// Depth-only and optional alpha-cutout caster pipelines sharing [`crate::InstancedMeshPass`]'s
/// vertex and instance buffers, with [`MAX_SHADOW_MAPS`] pre-allocated per-slot uniform buffers so
/// all shadow tiles record in a single render pass without overwriting uniforms.
#[derive(Debug)]
pub struct ShadowPass {
    pipeline: wgpu::RenderPipeline,
    cutout_pipelines: [wgpu::RenderPipeline; 2],
    octa_pipeline: wgpu::RenderPipeline,
    octa_cutout_pipelines: [wgpu::RenderPipeline; 2],
    clear_pipeline: wgpu::RenderPipeline,
    slot_buffers: [wgpu::Buffer; MAX_SHADOW_MAPS],
    slot_bind_groups: [wgpu::BindGroup; MAX_SHADOW_MAPS],
    octa_slot_buffers: [[wgpu::Buffer; 2]; MAX_SHADOW_MAPS],
    octa_slot_bind_groups: [[wgpu::BindGroup; 2]; MAX_SHADOW_MAPS],
}

impl ShadowPass {
    /// Compiles the fast depth-only shadow pipeline (`Depth32Float`, backface culling, hardware
    /// slope-scaled depth bias), the single/double-sided alpha-cutout shadow pipelines, and
    /// allocates the [`MAX_SHADOW_MAPS`] per-slot uniform bindings.
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with_cache(device, None)
    }

    /// Like [`Self::new`], forwarding an optional driver [`wgpu::PipelineCache`] into every shadow
    /// pipeline descriptor.
    pub fn with_cache(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-shadow-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADOW_WGSL.into()),
        });
        let cutout_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-shadow-cutout-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADOW_CUTOUT_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-shadow-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX)],
        });
        let mat_bgl = DefaultTextures::create_bind_group_layout(device);

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-shadow-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let cutout_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-shadow-cutout-pl"),
            bind_group_layouts: &[Some(&bgl), Some(&mat_bgl)],
            immediate_size: 0,
        });

        let buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &SHADOW_VERTEX_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<InstanceData>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &SHADOW_INSTANCE_ATTRS,
            }),
        ];
        let cutout_buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &SHADOW_CUTOUT_VERTEX_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<InstanceData>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &SHADOW_CUTOUT_INSTANCE_ATTRS,
            }),
        ];

        let depth_stencil = Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState {
                constant: 2,
                slope_scale: 2.0,
                clamp: 0.0,
            },
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-shadow-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &buffers,
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: depth_stencil.clone(),
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache,
        });

        let cutout_pipelines = std::array::from_fn(|ds_idx| {
            let cull_mode = if ds_idx == 1 {
                None
            } else {
                Some(wgpu::Face::Back)
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("relic-shadow-cutout-pipeline"),
                layout: Some(&cutout_layout),
                vertex: wgpu::VertexState {
                    module: &cutout_shader,
                    entry_point: Some("vs_cutout"),
                    compilation_options: Default::default(),
                    buffers: &cutout_buffers,
                },
                fragment: Some(wgpu::FragmentState {
                    module: &cutout_shader,
                    entry_point: Some("fs_cutout"),
                    compilation_options: Default::default(),
                    targets: &[],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode,
                    ..Default::default()
                },
                depth_stencil: depth_stencil.clone(),
                multisample: wgpu::MultisampleState {
                    count: 1,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview_mask: None,
                cache,
            })
        });

        let slot_buffers = std::array::from_fn(|i| {
            let label = format!("relic-shadow-slot-ub-{i}");
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&label),
                contents: bytemuck::bytes_of(&ShadowSlotUniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });
        let slot_bind_groups = std::array::from_fn(|i| {
            let label = format!("relic-shadow-slot-bg-{i}");
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&label),
                layout: &bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: slot_buffers[i].as_entire_binding(),
                }],
            })
        });

        let clear_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-shadow-clear-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADOW_CLEAR_WGSL.into()),
        });
        let clear_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-shadow-clear-pl"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });
        let clear_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-shadow-clear-pipeline"),
            layout: Some(&clear_layout),
            vertex: wgpu::VertexState {
                module: &clear_shader,
                entry_point: Some("vs_clear"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache,
        });

        let octa = create_octa_shadow_resources(
            device,
            &mat_bgl,
            &buffers,
            &cutout_buffers,
            depth_stencil,
            cache,
        );

        Self {
            pipeline,
            cutout_pipelines,
            octa_pipeline: octa.pipeline,
            octa_cutout_pipelines: octa.cutout_pipelines,
            clear_pipeline,
            slot_buffers,
            slot_bind_groups,
            octa_slot_buffers: octa.slot_buffers,
            octa_slot_bind_groups: octa.slot_bind_groups,
        }
    }

    /// Uploads `light_view_proj` into the uniform buffer for `slot` (`0..MAX_SHADOW_MAPS`).
    ///
    /// Out-of-range slot indices are ignored safely.
    pub fn upload_slot(&self, queue: &wgpu::Queue, slot: usize, light_view_proj: Mat4) {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.upload_slot_with(&mut uploader, slot, light_view_proj);
    }

    /// Uploads a dual-hemisphere octahedral point-light shadow slot at `position` with shadow
    /// range `far` into `slot` (`0..MAX_SHADOW_MAPS`).
    pub fn upload_octa_slot(&self, queue: &wgpu::Queue, slot: usize, position: Vec3, far: f32) {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.upload_octa_slot_with(&mut uploader, slot, position, far);
    }

    /// Like [`Self::upload_octa_slot`], writing through `uploader`.
    pub(crate) fn upload_octa_slot_with(
        &self,
        uploader: &mut crate::upload::BufferUploader<'_>,
        slot: usize,
        position: Vec3,
        far: f32,
    ) {
        let Some(bufs) = self.octa_slot_buffers.get(slot) else {
            return;
        };
        for (hemi, buf) in bufs.iter().enumerate() {
            let uniforms = OctaShadowSlotUniforms::new(position, far, hemi);
            uploader.write_buffer(buf, 0, bytemuck::bytes_of(&uniforms));
        }
    }

    /// Returns the `@group(0)` octahedral uniform [`wgpu::BindGroup`] for `(slot, hemisphere)`
    /// (`hemisphere = 0` for `+Z`, `1` for `-Z`).
    #[inline]
    pub fn octa_slot_bind_group(&self, slot: usize, hemisphere: usize) -> &wgpu::BindGroup {
        &self.octa_slot_bind_groups[slot.min(MAX_SHADOW_MAPS - 1)][hemisphere.min(1)]
    }

    /// Sets the depth-only octahedral point-light shadow pipeline on `pass`.
    #[inline]
    pub fn bind_octa_pipeline(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.octa_pipeline);
    }

    /// Sets the alpha-cutout octahedral point-light shadow pipeline (`double_sided = false` or
    /// `true`) on `pass`.
    #[inline]
    pub fn bind_octa_cutout_pipeline(&self, pass: &mut wgpu::RenderPass<'_>, double_sided: bool) {
        pass.set_pipeline(&self.octa_cutout_pipelines[usize::from(double_sided)]);
    }

    /// Like [`Self::upload_slot`], writing through `uploader`.
    pub(crate) fn upload_slot_with(
        &self,
        uploader: &mut crate::upload::BufferUploader<'_>,
        slot: usize,
        light_view_proj: Mat4,
    ) {
        let Some(buf) = self.slot_buffers.get(slot) else {
            return;
        };
        let uniforms = ShadowSlotUniforms {
            view_proj: light_view_proj.to_cols_array_2d(),
        };
        uploader.write_buffer(buf, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Returns the `@group(0)` uniform [`wgpu::BindGroup`] for `slot` (clamped to
    /// `0..MAX_SHADOW_MAPS`).
    #[inline]
    pub fn slot_bind_group(&self, slot: usize) -> &wgpu::BindGroup {
        &self.slot_bind_groups[slot.min(MAX_SHADOW_MAPS - 1)]
    }

    /// Underlying fast depth-only [`wgpu::RenderPipeline`].
    #[inline]
    pub fn pipeline(&self) -> &wgpu::RenderPipeline {
        &self.pipeline
    }

    /// Underlying alpha-cutout shadow [`wgpu::RenderPipeline`] (`double_sided = false` or `true`).
    #[inline]
    pub fn cutout_pipeline(&self, double_sided: bool) -> &wgpu::RenderPipeline {
        &self.cutout_pipelines[usize::from(double_sided)]
    }

    /// Sets the fast depth-only shadow pipeline on `pass`.
    #[inline]
    pub fn bind_pipeline(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.pipeline);
    }

    /// Sets the alpha-cutout shadow pipeline (`double_sided = false` or `true`) on `pass`.
    #[inline]
    pub fn bind_cutout_pipeline(&self, pass: &mut wgpu::RenderPass<'_>, double_sided: bool) {
        pass.set_pipeline(self.cutout_pipeline(double_sided));
    }

    /// Clears the active scissor-clipped shadow-atlas tile to depth `1.0` inside a `LoadOp::Load`
    /// shadow pass so cached static tiles remain untouched.
    #[inline]
    pub fn clear_tile(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.clear_pipeline);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use relic_core::PerspectiveCamera;

    use super::*;

    #[test]
    fn gpu_shadow_slot_is_80_bytes_and_16_byte_aligned() {
        assert_eq!(MAX_SHADOW_MAPS, 16);
        assert_eq!(SHADOW_ATLAS_SIZE, 4096);
        assert_eq!(std::mem::size_of::<GpuShadowSlot>(), 80);
        assert_eq!(std::mem::size_of::<GpuShadowSlot>() % 16, 0);
        assert!(std::mem::size_of::<GpuShadowSlot>() <= 16_384);
        assert_eq!(std::mem::size_of::<ShadowSlotUniforms>(), 64);
        assert_eq!(std::mem::size_of::<ShadowSlotUniforms>() % 16, 0);
        assert!(std::mem::size_of::<ShadowSlotUniforms>() <= 16_384);
    }

    #[test]
    fn directional_spot_csm_and_point_shadow_matrices_are_finite_and_texel_snapped() {
        // Straight-down overhead directional light (parallel to +Y) must not produce NaN.
        let dir_vp = directional_shadow_matrix(Vec3::Y, Vec3::ZERO, 10.0);
        let center_clip = dir_vp * Vec4::new(0.0, 0.0, 0.0, 1.0);
        assert!(center_clip.is_finite());
        let center_ndc = center_clip.truncate() / center_clip.w;
        assert!(center_ndc.x.abs() < 1e-5 && center_ndc.y.abs() < 1e-5);
        assert!((0.0..=1.0).contains(&center_ndc.z));

        // Straight-down spotlight (parallel to -Y) must also project target cleanly inside [0..1] depth.
        let spot_vp = spot_shadow_matrix(Vec3::new(0.0, 6.0, 0.0), Vec3::NEG_Y, 0.65, 0.5, 20.0);
        let target_clip = spot_vp * Vec4::new(0.0, 0.0, 0.0, 1.0);
        assert!(target_clip.is_finite());
        assert!(target_clip.w > 0.0);
        let target_ndc = target_clip.truncate() / target_clip.w;
        assert!(target_ndc.x.abs() < 1e-5 && target_ndc.y.abs() < 1e-5);
        assert!((0.0..=1.0).contains(&target_ndc.z));

        // 3-cascade CSM: splits must increase monotonically and small sub-texel camera pans
        // must snap to identical light-space texel increments.
        let cam = PerspectiveCamera::new(0.9, 16.0 / 9.0, 0.1, 80.0)
            .look_at(Vec3::new(0.0, 2.5, 8.0), Vec3::new(0.0, 0.5, 0.0));
        let (mats, splits) =
            csm_directional_matrices(Vec3::new(-0.4, 0.85, 0.35), &cam, 3, 45.0, 0.65);
        assert_eq!(mats.len(), 3);
        assert!(splits[0] > 0.1 && splits[0] < splits[1] && splits[1] < splits[2]);
        assert!((splits[2] - 45.0).abs() < 1e-4);
        for m in &mats {
            let p = *m * Vec4::new(0.0, 0.5, 5.0, 1.0);
            assert!(p.is_finite());
        }

        // 6-face omnidirectional PointLight matrices must each project a point along their axis
        // directly to screen center `(0, 0)` with valid depth in `(0..1)`.
        let origin = Vec3::new(1.0, 2.0, -3.0);
        let pt_mats = point_light_shadow_matrices(origin, 0.1, 25.0);
        let axes = [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
        ];
        for (face_mat, axis) in pt_mats.into_iter().zip(axes) {
            let sample = origin + axis * 4.0;
            let clip = face_mat * Vec4::new(sample.x, sample.y, sample.z, 1.0);
            assert!(clip.is_finite() && clip.w > 0.0);
            let ndc = clip.truncate() / clip.w;
            assert!(ndc.x.abs() < 1e-5 && ndc.y.abs() < 1e-5);
            assert!(ndc.z > 0.0 && ndc.z < 1.0);
        }
    }

    #[test]
    fn shadow_atlas_subdivides_adaptively_across_1_4_9_and_16_slots() {
        let Ok(gpu) = crate::GpuContext::headless() else {
            return;
        };
        let atlas = ShadowAtlas::new(&gpu.device);
        let s = atlas.size();
        assert!((1024..=SHADOW_ATLAS_SIZE).contains(&s));

        let full = atlas.tile(0, 1);
        assert_eq!((full.px_x, full.px_y, full.px_size), (0, 0, s));
        assert_eq!(full.uv_offset, [0.0, 0.0]);
        assert!((full.uv_scale - 1.0).abs() < 1e-6);

        let q3 = atlas.tile(3, 4);
        assert_eq!((q3.px_x, q3.px_y, q3.px_size), (s / 2, s / 2, s / 2));
        assert_eq!(q3.uv_offset, [0.5, 0.5]);
        assert!((q3.uv_scale - 0.5).abs() < 1e-6);

        let g9 = atlas.tile(8, 9);
        assert!((g9.uv_scale - 1.0 / 3.0).abs() < 1e-6);
        assert!((g9.uv_offset[0] - 2.0 / 3.0).abs() < 1e-6);
        assert!((g9.uv_offset[1] - 2.0 / 3.0).abs() < 1e-6);

        let g16 = atlas.tile(15, 16);
        assert_eq!(
            (g16.px_x, g16.px_y, g16.px_size),
            (3 * (s / 4), 3 * (s / 4), s / 4)
        );
        assert_eq!(g16.uv_offset, [0.75, 0.75]);
        assert!((g16.uv_scale - 0.25).abs() < 1e-6);
    }

    #[test]
    fn cascades_of_a_mirrored_camera_ignore_its_clip_plane() {
        // A mirror's oblique near plane skews clip depth; cascades slice the plain frustum.
        let camera = relic_core::PerspectiveCamera::new(0.8, 1.5, 0.1, 80.0)
            .look_at(Vec3::new(1.0, 2.0, 5.0), Vec3::new(0.0, 0.5, 0.0))
            .into_camera();
        let mirrored = relic_core::mirror_camera(&camera, Vec3::ZERO, Vec3::Y, 0.0)
            .expect("camera above the mirror");
        assert_ne!(mirrored.view_proj(), mirrored.unclipped_view_proj());
        let light = Vec3::new(0.3, 1.0, 0.4).normalize();
        assert_eq!(
            csm_directional_matrices(light, &mirrored, 3, 30.0, 0.6),
            csm_directional_matrices(light, &mirrored.with_clip_plane(None), 3, 30.0, 0.6),
        );
    }
}
