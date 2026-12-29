//! Anisotropic 3D Gaussian splat rendering ([`SplatPass`], [`SplatMesh`]).
//!
//! Each splat is drawn as one instanced quad stretched over the screen-space ellipse of its
//! projected 3D covariance and blended back to front. The work is split so that nothing heavy
//! happens per frame:
//!
//! * [`SplatPass::upload`] packs a [`GaussianSplatCloud`] into a float texture **once**. The
//!   vertex stage reads it with `textureLoad`, which needs no storage buffers, so the pass runs
//!   on `wgpu::Features::empty()` with downlevel limits.
//! * The only per-view data is the draw order: one `u32` per splat in an instance buffer.
//!   [`SplatPass::prepare`] rebuilds it only when it can have changed, so a still camera costs
//!   nothing: the CPU sort runs again when the view direction or the rotation or scale of the
//!   mesh transform changes, and the GPU sort also when the camera moves along its view axis
//!   or its depth range changes. The comparison is exact, so a camera aimed anew at the same
//!   direction sorts again if rounding lands it one bit away.
//! * By default the order comes from the CPU radix sort (`SplatDepthSorter`). With
//!   `--features compute` on a device that supports it, a compute pass sorts on the GPU and
//!   writes straight into the instance buffer, with no upload and no readback.
//!
//! Splats are depth-tested against what is already in the target and never write depth, so they
//! sit correctly behind opaque geometry drawn before them.
//!
//! ```no_run
//! use relic_core::{GaussianSplat, GaussianSplatCloud, PerspectiveCamera, glam::{Quat, Vec3}};
//! use relic_render::{GpuContext, OffscreenTarget, SplatPass, TargetFormats, wgpu};
//!
//! # fn main() -> Result<(), relic_render::RenderError> {
//! let gpu = GpuContext::headless()?;
//! let target = OffscreenTarget::new(&gpu.device, 640, 360, TargetFormats::default());
//! let pass = SplatPass::new(&gpu.device, target.formats());
//!
//! let cloud = GaussianSplatCloud::from_splats(vec![
//!     GaussianSplat::new(Vec3::ZERO, Vec3::new(0.6, 0.1, 0.1), Quat::from_rotation_z(0.5))
//!         .with_color([1.0, 0.4, 0.1]),
//! ]);
//! let mut mesh = pass.upload(&gpu.device, &gpu.queue, &cloud)?;
//!
//! let camera = PerspectiveCamera::new(0.8, target.aspect(), 0.1, 50.0)
//!     .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO);
//! let mut encoder = gpu.device.create_command_encoder(&Default::default());
//! pass.prepare(&gpu.queue, &mut encoder, &mut mesh, &camera, [640.0, 360.0]);
//! {
//!     let mut frame = target.begin(&mut encoder, wgpu::Color::BLACK);
//!     pass.draw(&mut frame, &mesh);
//! }
//! gpu.queue.submit([encoder.finish()]);
//! # Ok(())
//! # }
//! ```

mod cpu_sort;
mod cull;
mod footprint;
#[cfg(feature = "compute")]
mod gpu_project;
#[cfg(feature = "compute")]
mod gpu_project_wgsl;
#[cfg(feature = "compute")]
mod gpu_sort;
mod oit;
mod pack;
mod pipeline;
#[cfg(test)]
mod tests;
mod wgsl;

#[cfg(test)]
pub(crate) fn cross_backend_wgsl_sources() -> Vec<(&'static str, String)> {
    #[cfg_attr(
        not(feature = "compute"),
        expect(unused_mut, reason = "compute appends sort/project")
    )]
    let mut out = vec![
        (
            "splat/render_f32_discard",
            wgsl::splat_wgsl(false, wgsl::SplatCutoff::Discard),
        ),
        (
            "splat/render_f16_blend",
            wgsl::splat_wgsl(true, wgsl::SplatCutoff::BlendZero),
        ),
        ("splat/oit_resolve", wgsl::SPLAT_OIT_RESOLVE_WGSL.to_owned()),
    ];
    #[cfg(feature = "compute")]
    {
        out.push(("splat/sort", wgsl::SPLAT_SORT_WGSL.to_owned()));
        out.push(("splat/scatter", wgsl::SPLAT_SCATTER_WGSL.to_owned()));
        out.push((
            "splat/hi_t_accum",
            gpu_project_wgsl::HI_T_ACCUM_WGSL.to_owned(),
        ));
        out.push((
            "splat/hi_t_down2",
            gpu_project_wgsl::HI_T_DOWN2_WGSL.to_owned(),
        ));
        out.push((
            "splat/hi_t_cull",
            gpu_project_wgsl::HI_T_CULL_WGSL.to_owned(),
        ));
        out.push((
            "splat/compact_count",
            gpu_project_wgsl::COMPACT_COUNT_WGSL.to_owned(),
        ));
        out.push((
            "splat/compact_prefix",
            gpu_project_wgsl::COMPACT_PREFIX_WGSL.to_owned(),
        ));
        out.push((
            "splat/compact_scatter",
            gpu_project_wgsl::COMPACT_SCATTER_WGSL.to_owned(),
        ));
    }
    out
}

pub use footprint::SplatFootprint;
pub use oit::SplatOitTargets;
pub use pipeline::SplatUniforms;
pub use relic_core::SplatTransparencyMode;

use std::sync::OnceLock;

use bytemuck::Zeroable;
use glam::Mat4;
use relic_core::{Aabb, Camera, GaussianSplatCloud};
use wgpu::util::DeviceExt;

use crate::color_hook::ColorHookBinding;
use crate::context::{RenderError, TargetFormats, uniform_entry};
use cpu_sort::CpuSplatSorter;
use cull::{CpuSplatData, classify_aabb_frustum, extract_side_planes, hash_u32_slice};
use pack::{capacity_for, data_extent, pack_splats};
use pipeline::{HOOK_GROUP, create_pipeline};
use wgsl::SplatCutoff;

/// Blur added to every projected covariance, in square pixels, so a splat never shrinks below a
/// pixel and aliases. Matches `LOW_PASS` in the shader.
const LOW_PASS: f32 = 0.3;
/// Default minimum splat opacity below which fragments are always discarded (`~1/255`).
pub const DEFAULT_SPLAT_MIN_OPACITY: f32 = 0.00392;

/// How a [`SplatMesh`] orders its splats.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SplatSortMode {
    /// Sort on the GPU when the build has `--features compute` and the device supports it,
    /// otherwise on the CPU.
    #[default]
    Auto,
    /// Always use the CPU radix sort. It orders by exact depth and keeps ties in cloud order,
    /// which makes it reproducible; the GPU sort quantizes the visible depth range to 16 bits.
    Cpu,
}

/// What [`SplatPass::prepare`] did about the draw order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplatSort {
    /// The order built last time is still valid for this view and transform; it was kept.
    Unchanged,
    /// Sorted on the CPU and uploaded.
    Cpu,
    /// A GPU sort was recorded into the encoder.
    Gpu,
    /// Order-independent transparency ([`SplatTransparencyMode::WeightedOit`] or
    /// [`SplatTransparencyMode::Hybrid`]) is active, so sorting was skipped completely.
    Skipped,
}

/// A [`GaussianSplatCloud`] uploaded to the GPU, drawn by [`SplatPass::draw`].
///
/// Create one with [`SplatPass::upload`]. The splat data is immutable; the transform and the
/// draw order are not.
#[derive(Debug)]
pub struct SplatMesh {
    /// SoA model-space centers, conservative 3σ bounding radii, and opacities for CPU pre-cull
    /// and depth sorting.
    cpu_data: CpuSplatData,
    bounds: Option<Aabb>,
    transform: Mat4,
    sort_mode: SplatSortMode,
    transparency_mode: SplatTransparencyMode,
    frustum_cull: bool,
    min_opacity: f32,
    sorter: CpuSplatSorter,
    /// Cache key for the current draw order (view-direction / frustum hash + cull config).
    sorted_for: Option<[u32; 8]>,
    /// Whether `prepare` has written the uniforms at least once.
    prepared: bool,
    data_width: u32,
    count: u32,
    /// Number of visible splats produced by the last CPU sort (equals `count` before sorting or
    /// when OIT is active).
    visible_count: u32,
    /// Whether [`SplatPass::draw`] should issue an indirect draw populated by the GPU sort.
    #[cfg(feature = "compute")]
    use_indirect_draw: bool,
    uniform_buf: wgpu::Buffer,
    order_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    #[cfg(feature = "compute")]
    gpu_sort: Option<gpu_sort::MeshSort>,
    #[cfg(feature = "compute")]
    gpu_cull: Option<gpu_project::MeshCull>,
}

impl SplatMesh {
    /// Number of splats.
    pub fn len(&self) -> usize {
        self.count as usize
    }

    /// Whether the mesh has no splats.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Model-space bounds of the splat centers, or `None` for an empty mesh.
    pub fn bounds(&self) -> Option<Aabb> {
        self.bounds
    }

    /// Model → world transform.
    pub fn transform(&self) -> Mat4 {
        self.transform
    }

    /// Sets the model → world transform. Rotation and scale apply to each splat's shape as well
    /// as its position.
    pub fn set_transform(&mut self, transform: Mat4) {
        self.transform = transform;
    }

    /// Builder form of [`Self::set_transform`].
    #[must_use]
    pub fn with_transform(mut self, transform: Mat4) -> Self {
        self.set_transform(transform);
        self
    }

    /// How the draw order is computed.
    pub fn sort_mode(&self) -> SplatSortMode {
        self.sort_mode
    }

    /// Chooses how the draw order is computed; the next [`SplatPass::prepare`] re-sorts.
    pub fn set_sort_mode(&mut self, mode: SplatSortMode) {
        if self.sort_mode != mode {
            self.sort_mode = mode;
            self.sorted_for = None;
        }
    }

    /// Builder form of [`Self::set_sort_mode`].
    #[must_use]
    pub fn with_sort_mode(mut self, mode: SplatSortMode) -> Self {
        self.set_sort_mode(mode);
        self
    }

    /// How overlapping splats are composited.
    pub fn transparency_mode(&self) -> SplatTransparencyMode {
        self.transparency_mode
    }

    /// Selects sorted alpha blending or order-independent transparency.
    ///
    /// Switching back to [`SplatTransparencyMode::Sorted`] invalidates the cached sort order so
    /// the next [`SplatPass::prepare`] sorts for the current camera.
    pub fn set_transparency_mode(&mut self, mode: SplatTransparencyMode) {
        if self.transparency_mode != mode {
            self.transparency_mode = mode;
            if mode == SplatTransparencyMode::Sorted {
                self.sorted_for = None;
            }
        }
    }

    /// Builder form of [`Self::set_transparency_mode`].
    #[must_use]
    pub fn with_transparency_mode(mut self, mode: SplatTransparencyMode) -> Self {
        self.set_transparency_mode(mode);
        self
    }

    /// Whether out-of-frustum splats are pre-culled ahead of depth sorting (default `true`).
    #[inline]
    pub fn frustum_cull(&self) -> bool {
        self.frustum_cull
    }

    /// Enables or disables frustum pre-culling ahead of depth sorting.
    ///
    /// Changing this invalidates the cached sort order so the next [`SplatPass::prepare`] rebuilds
    /// it.
    pub fn set_frustum_cull(&mut self, enabled: bool) {
        if self.frustum_cull != enabled {
            self.frustum_cull = enabled;
            self.sorted_for = None;
        }
    }

    /// Builder form of [`Self::set_frustum_cull`].
    #[must_use]
    pub fn with_frustum_cull(mut self, enabled: bool) -> Self {
        self.set_frustum_cull(enabled);
        self
    }

    /// Minimum opacity below which splats are pre-culled ahead of sorting (default
    /// [`DEFAULT_SPLAT_MIN_OPACITY`]).
    #[inline]
    pub fn min_opacity(&self) -> f32 {
        self.min_opacity
    }

    /// Sets the minimum opacity threshold for pre-culling (clamped to `0.0..=1.0`).
    pub fn set_min_opacity(&mut self, min_opacity: f32) {
        let clamped = if min_opacity.is_finite() {
            min_opacity.clamp(0.0, 1.0)
        } else {
            DEFAULT_SPLAT_MIN_OPACITY
        };
        if self.min_opacity.to_bits() != clamped.to_bits() {
            self.min_opacity = clamped;
            self.sorted_for = None;
        }
    }

    /// Builder form of [`Self::set_min_opacity`].
    #[must_use]
    pub fn with_min_opacity(mut self, min_opacity: f32) -> Self {
        self.set_min_opacity(min_opacity);
        self
    }

    /// Number of surviving splats from the most recent CPU pre-cull/sort (`None` when the last
    /// draw order was produced on the GPU without readback).
    #[inline]
    pub fn visible_count(&self) -> Option<usize> {
        #[cfg(feature = "compute")]
        if self.use_indirect_draw {
            return None;
        }
        Some(self.visible_count as usize)
    }
}

/// Instanced elliptical Gaussian splat pass.
///
/// One pass serves any number of [`SplatMesh`]es. Each mesh is sorted on its own, so two meshes
/// that interpenetrate blend in draw-call order where they overlap — or draw them together with
/// [`Self::encode_oit_to_target`] / [`Self::encode_oit_accum`] for order-independent compositing.
#[derive(Debug)]
pub struct SplatPass {
    device: wgpu::Device,
    hook: Option<ColorHookBinding>,
    formats: TargetFormats,
    cutoff: SplatCutoff,
    pipeline: wgpu::RenderPipeline,
    mask_source: (wgpu::ShaderModule, wgpu::PipelineLayout),
    mask_pipeline: OnceLock<wgpu::RenderPipeline>,
    oit: oit::OitPipelines,
    quad_buf: wgpu::Buffer,
    bind_group_layout: wgpu::BindGroupLayout,
    max_texture_dimension: u32,
    #[cfg(feature = "compute")]
    gpu_sort: Option<gpu_sort::SortPipelines>,
    #[cfg(feature = "compute")]
    gpu_cull: Option<gpu_project::CullPipeline>,
    #[cfg(feature = "compute")]
    projected_pipeline: wgpu::RenderPipeline,
}

impl SplatPass {
    /// Builds the pass for targets with `formats`.
    pub fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        Self::with_cutoff(device, formats, SplatCutoff::for_samples(formats.samples))
    }

    fn with_cutoff(device: &wgpu::Device, formats: TargetFormats, cutoff: SplatCutoff) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-splat-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let (pipeline, shader, layout) =
            create_pipeline(device, &bind_group_layout, formats, None, cutoff);
        // Tight regular hexagon circumscribing the unit ellipse (`dot(p, p) <= 1`), cutting
        // wasted corner fragment fillrate by 13.4% vs a bounding quad (area 2*sqrt(3) vs 4.0).
        const HEX_R: f32 = 1.154_700_5; // 2 / sqrt(3)
        const HEX_S: f32 = 0.577_350_27; // 1 / sqrt(3)
        const CORNERS: [[f32; 2]; 6] = [
            [-HEX_R, 0.0],
            [-HEX_S, -1.0],
            [-HEX_S, 1.0],
            [HEX_S, -1.0],
            [HEX_S, 1.0],
            [HEX_R, 0.0],
        ];
        let quad_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-splat-quad"),
            contents: bytemuck::cast_slice(&CORNERS),
            usage: wgpu::BufferUsages::VERTEX,
        });

        let oit = oit::OitPipelines::new(device, &shader, &layout, formats);
        #[cfg(feature = "compute")]
        let projected_pipeline = pipeline::create_projected_pipeline(device, &shader, formats);

        Self {
            device: device.clone(),
            hook: None,
            formats,
            cutoff,
            pipeline,
            mask_source: (shader, layout),
            mask_pipeline: OnceLock::new(),
            oit,
            quad_buf,
            bind_group_layout,
            max_texture_dimension: device.limits().max_texture_dimension_2d,
            #[cfg(feature = "compute")]
            gpu_sort: gpu_sort::SortPipelines::new(device),
            #[cfg(feature = "compute")]
            gpu_cull: gpu_project::CullPipeline::new(device),
            #[cfg(feature = "compute")]
            projected_pipeline,
        }
    }

    /// Takes over the colour hook of the renderer in whose scene pass the splats are drawn, from
    /// [`crate::Renderer::color_hook_binding`]; `None` draws them as they are without one. Call it
    /// again whenever that renderer's hook changes. Each splat is recoloured at its centre, so
    /// [`Self::prepare`] needs the camera of that scene pass.
    ///
    /// Compiles shaders if the code of the hook is another one, so call it while loading. The
    /// binding of another renderer with the same hook costs nothing.
    pub fn set_color_hook(&mut self, device: &wgpu::Device, hook: Option<&ColorHookBinding>) {
        if !ColorHookBinding::same_source(self.hook.as_ref(), hook) {
            let (pipeline, shader, layout) = create_pipeline(
                device,
                &self.bind_group_layout,
                self.formats,
                hook,
                self.cutoff,
            );
            self.oit
                .set_splat_shader(device, &shader, &layout, self.formats);
            self.pipeline = pipeline;
        }
        self.hook = hook.cloned();
    }

    fn bind_hook(&self, pass: &mut wgpu::RenderPass<'_>) {
        if let Some(hook) = &self.hook {
            pass.set_bind_group(HOOK_GROUP, hook.bind_group(), &[]);
        }
    }

    /// Most splats a single [`SplatMesh`] can hold on this device. It grows with the texture
    /// size limit: 2,097,152 with downlevel limits (2048 texels), 16,777,216 at 8192 texels,
    /// 33,554,432 at 16384.
    pub fn capacity(&self) -> usize {
        capacity_for(self.max_texture_dimension)
    }

    /// Whether [`SplatSortMode::Auto`] sorts on the GPU: the build has `--features compute` and
    /// the device has the limits the sort needs.
    pub fn supports_gpu_sort(&self) -> bool {
        #[cfg(feature = "compute")]
        {
            self.gpu_sort.is_some()
        }
        #[cfg(not(feature = "compute"))]
        {
            false
        }
    }

    /// Uploads `cloud` and returns a mesh ready to [`prepare`](Self::prepare) and
    /// [`draw`](Self::draw).
    ///
    /// This allocates and fills GPU memory proportional to the cloud; do it at load time, not
    /// per frame.
    ///
    /// # Errors
    ///
    /// [`RenderError::SplatCapacity`] when the cloud has more splats than [`Self::capacity`].
    pub fn upload(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cloud: &GaussianSplatCloud,
    ) -> Result<SplatMesh, RenderError> {
        let capacity = self.capacity().min(u32::MAX as usize);
        let extent = data_extent(cloud.len(), self.max_texture_dimension);
        let Some((width, height)) = extent.filter(|_| cloud.len() <= capacity) else {
            return Err(RenderError::SplatCapacity {
                splats: cloud.len(),
                capacity,
            });
        };
        let count = cloud.len() as u32;

        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-splat-data"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&pack_splats(cloud, width, height)),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 16),
                rows_per_image: Some(height),
            },
            size,
        );
        let data_view = texture.create_view(&Default::default());

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-splat-uniforms"),
            contents: bytemuck::bytes_of(&SplatUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-splat-bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&data_view),
                },
            ],
        });

        // Cloud order until the first `prepare`.
        let identity: Vec<u32> = (0..count.max(1)).collect();
        let mut order_usage = wgpu::BufferUsages::VERTEX
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        if self.supports_gpu_sort() {
            order_usage |= wgpu::BufferUsages::STORAGE;
        }
        let order_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-splat-order"),
            contents: bytemuck::cast_slice(&identity),
            usage: order_usage,
        });

        let cpu_data = CpuSplatData::from_cloud(cloud);
        #[cfg(feature = "compute")]
        let gpu_sort = self
            .gpu_sort
            .as_ref()
            .and_then(|sort| sort.attach(device, &uniform_buf, &data_view, &order_buf, count));
        #[cfg(feature = "compute")]
        let gpu_cull = self
            .gpu_cull
            .as_ref()
            .zip(gpu_sort.as_ref())
            .and_then(|(cull, sort)| {
                cull.attach(
                    device,
                    sort.indirect_buffer(),
                    sort.projected_buffer(),
                    count,
                )
            });

        Ok(SplatMesh {
            cpu_data,
            bounds: cloud.aabb(),
            transform: Mat4::IDENTITY,
            sort_mode: SplatSortMode::default(),
            transparency_mode: cloud.transparency_mode(),
            frustum_cull: true,
            min_opacity: DEFAULT_SPLAT_MIN_OPACITY,
            sorter: CpuSplatSorter::new(),
            sorted_for: None,
            prepared: false,
            data_width: width,
            count,
            visible_count: count,
            #[cfg(feature = "compute")]
            use_indirect_draw: false,
            #[cfg(feature = "compute")]
            gpu_sort,
            #[cfg(feature = "compute")]
            gpu_cull,
            uniform_buf,
            order_buf,
            bind_group,
        })
    }

    /// Updates `mesh` for drawing from `camera` into a `viewport` of `[width, height]` pixels,
    /// re-sorting its splats only if their order can have changed since the last call (see
    /// [`SplatSort`] and the module docs).
    ///
    /// A GPU sort is recorded into `encoder`, which must be the encoder the mesh is then drawn
    /// with (or one submitted before it). A mesh holds one view at a time: prepare and draw it
    /// once per submission. Alternating one mesh between two views re-sorts it on every call;
    /// upload the cloud once per view to keep an order for each.
    pub fn prepare(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        mesh: &mut SplatMesh,
        camera: &Camera,
        viewport: [f32; 2],
    ) -> SplatSort {
        let view_model = camera.view_matrix() * mesh.transform;
        let proj = camera.proj_matrix();
        let uniforms = SplatUniforms::with_mode_and_min_opacity(
            &view_model,
            &proj,
            viewport,
            mesh.data_width,
            mesh.count,
            mesh.transparency_mode,
            mesh.min_opacity,
        );
        queue.write_buffer(&mesh.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        mesh.prepared = true;
        if mesh.count == 0 {
            mesh.visible_count = 0;
            return SplatSort::Unchanged;
        }
        if mesh.transparency_mode != SplatTransparencyMode::Sorted {
            mesh.visible_count = mesh.count;
            #[cfg(feature = "compute")]
            {
                mesh.use_indirect_draw = false;
            }
            return SplatSort::Skipped;
        }

        let clip_from_model = proj * view_model;
        let side_planes = extract_side_planes(&clip_from_model, viewport);
        let depth_row = view_model.row(2);
        let [x, y, z, _w] = depth_row.to_array().map(f32::to_bits);
        let min_op_bits = mesh.min_opacity.to_bits();

        #[cfg(feature = "compute")]
        if mesh.sort_mode == SplatSortMode::Auto
            && let (Some(pipelines), Some(sort), Some(bounds)) =
                (&self.gpu_sort, &mesh.gpu_sort, mesh.bounds)
        {
            let key = {
                let mut words = [0u32; 36];
                for (i, f) in view_model.to_cols_array().into_iter().enumerate() {
                    words[i] = f.to_bits();
                }
                for (i, f) in proj.to_cols_array().into_iter().enumerate() {
                    words[16 + i] = f.to_bits();
                }
                words[32] = viewport[0].to_bits();
                words[33] = viewport[1].to_bits();
                words[34] = min_op_bits;
                words[35] = u32::from(mesh.frustum_cull);
                let h = hash_u32_slice(&words);
                [
                    x,
                    y,
                    z,
                    _w,
                    h as u32,
                    (h >> 32) as u32,
                    min_op_bits,
                    u32::from(mesh.frustum_cull),
                ]
            };
            if mesh.sorted_for == Some(key) {
                return SplatSort::Unchanged;
            }
            mesh.sorted_for = Some(key);
            mesh.use_indirect_draw = true;
            let dims = [mesh.data_width, mesh.count];
            pipelines.encode(
                queue,
                encoder,
                sort,
                depth_row,
                &proj,
                &clip_from_model,
                side_planes,
                bounds,
                dims,
                mesh.frustum_cull,
                mesh.min_opacity,
            );
            if let (Some(cull_pipe), Some(cull_mesh)) = (&self.gpu_cull, &mesh.gpu_cull) {
                cull_pipe.encode(encoder, &self.quad_buf, cull_mesh, mesh.count);
            }
            return SplatSort::Gpu;
        }
        #[cfg(not(feature = "compute"))]
        let _ = encoder;

        #[cfg(feature = "compute")]
        {
            mesh.use_indirect_draw = false;
        }

        let (any_visible, clip_mask) = if mesh.frustum_cull {
            mesh.bounds.map_or((true, 0x1F), |b| {
                classify_aabb_frustum(b, mesh.cpu_data.max_radius, &clip_from_model, &side_planes)
            })
        } else {
            (true, 0)
        };
        let all_inside = clip_mask == 0;
        let needs_opacity_filter = mesh.cpu_data.min_cloud_opacity < mesh.min_opacity;

        let key = if mesh.frustum_cull && !all_inside {
            let mut words = [0u32; 19];
            for (i, f) in clip_from_model.to_cols_array().into_iter().enumerate() {
                words[i] = f.to_bits();
            }
            words[16] = viewport[0].min(viewport[1]).to_bits();
            words[17] = min_op_bits;
            words[18] = u32::from(any_visible);
            let h = hash_u32_slice(&words);
            [x, y, z, 1, h as u32, (h >> 32) as u32, min_op_bits, 0]
        } else {
            [x, y, z, 0, min_op_bits, 0, 0, 0]
        };
        if mesh.sorted_for == Some(key) {
            return SplatSort::Unchanged;
        }
        mesh.sorted_for = Some(key);

        if !any_visible {
            mesh.visible_count = 0;
            return SplatSort::Cpu;
        }

        let order = mesh.sorter.sort(
            &mesh.cpu_data,
            depth_row,
            &proj,
            &clip_from_model,
            &side_planes,
            clip_mask,
            needs_opacity_filter,
            mesh.min_opacity,
        );
        mesh.visible_count = order.len() as u32;
        if !order.is_empty() {
            queue.write_buffer(&mesh.order_buf, 0, bytemuck::cast_slice(order));
        }
        SplatSort::Cpu
    }

    /// Draws `mesh` as it was last [`prepare`](Self::prepare)d. A mesh that has never been
    /// prepared has no view yet and draws nothing.
    ///
    /// Inside [`crate::Renderer::encode_into_with_custom_draws`] the draw is not counted in
    /// [`crate::RenderStats`]; report it with [`crate::Renderer::add_external_stats`] (one draw
    /// call and two triangles per splat).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, mesh: &SplatMesh) {
        if mesh.count == 0 || !mesh.prepared {
            return;
        }
        #[cfg(feature = "compute")]
        if mesh.use_indirect_draw
            && let Some(sort) = &mesh.gpu_sort
        {
            if self.hook.is_none() {
                pass.set_pipeline(&self.projected_pipeline);
                pass.set_vertex_buffer(0, self.quad_buf.slice(..));
                if let Some(cull) = &mesh.gpu_cull {
                    pass.set_vertex_buffer(1, cull.compacted_buffer().slice(..));
                    pass.draw_indirect(sort.indirect_buffer(), gpu_sort::INDIRECT_COMPACT_OFFSET);
                } else {
                    pass.set_vertex_buffer(1, sort.projected_buffer().slice(..));
                    pass.draw_indirect(sort.indirect_buffer(), gpu_sort::INDIRECT_ARGS_OFFSET);
                }
                return;
            }
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &mesh.bind_group, &[]);
            self.bind_hook(pass);
            pass.set_vertex_buffer(0, self.quad_buf.slice(..));
            pass.set_vertex_buffer(1, mesh.order_buf.slice(..));
            pass.draw_indirect(sort.indirect_buffer(), gpu_sort::INDIRECT_ARGS_OFFSET);
            return;
        }
        if mesh.visible_count == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &mesh.bind_group, &[]);
        self.bind_hook(pass);
        pass.set_vertex_buffer(0, self.quad_buf.slice(..));
        pass.set_vertex_buffer(1, mesh.order_buf.slice(..));
        pass.draw(0..6, 0..mesh.visible_count);
    }

    /// Marks the pixels `mesh` covers in TAA's `1× R8Unorm` reactive mask pass
    /// ([`crate::Renderer::encode_with_composer_and_reactive_draws`]), returning `true` when at
    /// least one splat was stamped. Compiled lazily on first call.
    pub fn draw_taa_mask(&self, pass: &mut wgpu::RenderPass<'_>, mesh: &SplatMesh) -> bool {
        if mesh.count == 0 || !mesh.prepared {
            return false;
        }
        let mask_pipe = self.mask_pipeline.get_or_init(|| {
            let (shader, layout) = &self.mask_source;
            let max_blend = wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Max,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Max,
                },
            };
            self.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("relic-splat-taa-mask-pipeline"),
                    layout: Some(layout),
                    vertex: wgpu::VertexState {
                        module: shader,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &[
                            Some(wgpu::VertexBufferLayout {
                                array_stride: 8,
                                step_mode: wgpu::VertexStepMode::Vertex,
                                attributes: &wgpu::vertex_attr_array![0 => Float32x2],
                            }),
                            Some(wgpu::VertexBufferLayout {
                                array_stride: 4,
                                step_mode: wgpu::VertexStepMode::Instance,
                                attributes: &wgpu::vertex_attr_array![1 => Uint32],
                            }),
                        ],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: shader,
                        entry_point: Some("fs_taa_mask"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: crate::post::TAA_REACTIVE_MASK_FORMAT,
                            blend: Some(max_blend),
                            write_mask: wgpu::ColorWrites::RED,
                        })],
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleStrip,
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                })
        });
        #[cfg(feature = "compute")]
        if mesh.use_indirect_draw
            && let Some(sort) = &mesh.gpu_sort
        {
            pass.set_pipeline(mask_pipe);
            pass.set_bind_group(0, &mesh.bind_group, &[]);
            self.bind_hook(pass);
            pass.set_vertex_buffer(0, self.quad_buf.slice(..));
            pass.set_vertex_buffer(1, mesh.order_buf.slice(..));
            pass.draw_indirect(sort.indirect_buffer(), gpu_sort::INDIRECT_ARGS_OFFSET);
            return true;
        }
        if mesh.visible_count == 0 {
            return false;
        }
        pass.set_pipeline(mask_pipe);
        pass.set_bind_group(0, &mesh.bind_group, &[]);
        self.bind_hook(pass);
        pass.set_vertex_buffer(0, self.quad_buf.slice(..));
        pass.set_vertex_buffer(1, mesh.order_buf.slice(..));
        pass.draw(0..6, 0..mesh.visible_count);
        true
    }
}
