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
//! * By default the order comes from the CPU radix sort ([`SplatDepthSorter`]). With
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

#[cfg(feature = "compute")]
mod gpu_sort;
mod oit;
#[cfg(test)]
mod tests;
mod wgsl;

pub use oit::SplatOitTargets;
pub use relic_core::SplatTransparencyMode;

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec2, Vec3};
use relic_core::{Aabb, Camera, GaussianSplatCloud, SplatDepthSorter};
use wgpu::util::DeviceExt;

use crate::context::{RenderError, TargetFormats, color_target, uniform_entry};

/// Texels of the data texture one splat occupies.
const TEXELS_PER_SPLAT: u32 = 4;
/// Widest data texture used; clouds that need more texels grow in height instead.
const MAX_DATA_WIDTH: u32 = 4096;
/// Blur added to every projected covariance, in square pixels, so a splat never shrinks below a
/// pixel and aliases. Matches `LOW_PASS` in the shader.
const LOW_PASS: f32 = 0.3;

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

/// Uniform block for [`SplatPass`] (160 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SplatUniforms {
    /// Model → view matrix (`view * model`).
    pub view_model: [[f32; 4]; 4],
    /// View → clip matrix.
    pub proj: [[f32; 4]; 4],
    /// `x`, `y` = viewport size in pixels.
    pub viewport: [f32; 4],
    /// `x` = data texture width in texels, `y` = splat count, `z` = transparency mode
    /// (`0` = sorted, `1` = weighted OIT, `2` = hybrid OIT).
    pub dims: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<SplatUniforms>() == 160);

impl SplatUniforms {
    /// Uniforms for drawing `count` splats stored in a data texture `data_width` texels wide.
    pub fn new(
        view_model: &Mat4,
        proj: &Mat4,
        viewport: [f32; 2],
        data_width: u32,
        count: u32,
    ) -> Self {
        Self::with_transparency_mode(
            view_model,
            proj,
            viewport,
            data_width,
            count,
            SplatTransparencyMode::Sorted,
        )
    }

    /// Uniforms with an explicit [`SplatTransparencyMode`].
    pub fn with_transparency_mode(
        view_model: &Mat4,
        proj: &Mat4,
        viewport: [f32; 2],
        data_width: u32,
        count: u32,
        mode: SplatTransparencyMode,
    ) -> Self {
        let mode_id = match mode {
            SplatTransparencyMode::Sorted => 0,
            SplatTransparencyMode::WeightedOit => 1,
            SplatTransparencyMode::Hybrid => 2,
        };
        Self {
            view_model: view_model.to_cols_array_2d(),
            proj: proj.to_cols_array_2d(),
            viewport: [viewport[0].max(1.0), viewport[1].max(1.0), 0.0, 0.0],
            dims: [data_width.max(1), count, mode_id, 0],
        }
    }
}

/// Where one splat lands on screen: the CPU mirror of the vertex shader's projection.
///
/// Useful for picking, screen-space bounds, and for checking rendered output. Pixels have their
/// origin at the top-left with `+y` down.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SplatFootprint {
    /// Projected center in pixels.
    pub center: Vec2,
    /// One-standard-deviation half-axis along the ellipse's long direction, in pixels.
    pub major: Vec2,
    /// One-standard-deviation half-axis along the short direction, perpendicular to `major`.
    pub minor: Vec2,
}

impl SplatFootprint {
    /// Projects a splat with model-space `center` and `covariance` through `view_model` and
    /// `proj` onto a `viewport` (in pixels).
    ///
    /// Returns `None` when the center is outside the near/far range. The footprint includes the
    /// same sub-pixel blur the renderer adds. The renderer draws each splat out to three sigma.
    pub fn project(
        view_model: &Mat4,
        proj: &Mat4,
        viewport: Vec2,
        center: Vec3,
        covariance: Mat3,
    ) -> Option<Self> {
        let clip = *proj * (*view_model * center.extend(1.0));
        if clip.w.is_nan() || clip.w <= 0.0 || clip.z < 0.0 || clip.z > clip.w {
            return None;
        }
        let ndc = clip.truncate().truncate() / clip.w;
        // Linearize far off-axis splats at the edge of a slightly enlarged frustum.
        let at = ndc.clamp(Vec2::splat(-1.3), Vec2::splat(1.3));
        let half_viewport = viewport * 0.5;
        let row_w = proj.row(3).truncate();
        let jx = (proj.row(0).truncate() - at.x * row_w) * (half_viewport.x / clip.w);
        let jy = (proj.row(1).truncate() - at.y * row_w) * (half_viewport.y / clip.w);

        let basis = Mat3::from_mat4(*view_model);
        let view_cov = basis * covariance * basis.transpose();
        let a = jx.dot(view_cov * jx) + LOW_PASS;
        let b = jx.dot(view_cov * jy);
        let c = jy.dot(view_cov * jy) + LOW_PASS;

        let mid = 0.5 * (a + c);
        let radius = Vec2::new(0.5 * (a - c), b).length();
        let lambda_major = mid + radius;
        let lambda_minor = (mid - radius).max(0.5 * LOW_PASS);
        let axis = Vec2::new(b, lambda_major - a)
            .try_normalize()
            .unwrap_or(if a >= c { Vec2::X } else { Vec2::Y });

        // The Jacobian is in pixels with +y up; flip to the +y down pixel frame.
        let flip = Vec2::new(1.0, -1.0);
        Some(Self {
            center: (ndc * flip * 0.5 + 0.5) * viewport,
            major: axis * flip * lambda_major.sqrt(),
            minor: axis.perp() * flip * lambda_minor.sqrt(),
        })
    }
}

/// Size of the data texture for `count` splats, or `None` when they do not fit.
fn data_extent(count: usize, max_dimension: u32) -> Option<(u32, u32)> {
    let limit = max_dimension.min(MAX_DATA_WIDTH) & !(TEXELS_PER_SPLAT - 1);
    if limit == 0 {
        return None;
    }
    let texels = count.max(1) as u64 * u64::from(TEXELS_PER_SPLAT);
    // Roughly square, and a multiple of four wide so no splat straddles two rows.
    let side = (texels as f64).sqrt().ceil() as u32;
    let width = side.next_power_of_two().max(TEXELS_PER_SPLAT).min(limit);
    let height = texels.div_ceil(u64::from(width));
    (height <= u64::from(max_dimension)).then_some((width, height as u32))
}

/// Most splats one mesh can hold when textures are limited to `max_dimension` texels a side.
fn capacity_for(max_dimension: u32) -> usize {
    let width = max_dimension.min(MAX_DATA_WIDTH) & !(TEXELS_PER_SPLAT - 1);
    (u64::from(width) * u64::from(max_dimension) / u64::from(TEXELS_PER_SPLAT)) as usize
}

/// Packs `cloud` into `width × height` RGBA32F texels, four per splat:
/// `(center, opacity)`, `(Σxx, Σxy, Σxz, Σyy)`, `(Σyz, Σzz, 0, 0)`, `(r, g, b, 0)`.
///
/// Splats with non-finite values are stored fully transparent so they are never drawn.
fn pack_splats(cloud: &GaussianSplatCloud, width: u32, height: u32) -> Vec<f32> {
    let mut texels = vec![0.0f32; width as usize * height as usize * 4];
    for (splat, out) in cloud.splats.iter().zip(texels.as_chunks_mut::<16>().0) {
        let cov = splat.covariance();
        let packed = [
            splat.position.x,
            splat.position.y,
            splat.position.z,
            splat.opacity.clamp(0.0, 1.0),
            cov.x_axis.x,
            cov.y_axis.x,
            cov.z_axis.x,
            cov.y_axis.y,
            cov.z_axis.y,
            cov.z_axis.z,
            0.0,
            0.0,
            splat.color[0],
            splat.color[1],
            splat.color[2],
            0.0,
        ];
        if packed.iter().all(|v| v.is_finite()) {
            *out = packed;
        }
    }
    texels
}

/// A [`GaussianSplatCloud`] uploaded to the GPU, drawn by [`SplatPass::draw`].
///
/// Create one with [`SplatPass::upload`]. The splat data is immutable; the transform and the
/// draw order are not.
#[derive(Debug)]
pub struct SplatMesh {
    /// Model-space centers, kept for the CPU sort.
    positions: Vec<Vec3>,
    bounds: Option<Aabb>,
    transform: Mat4,
    sort_mode: SplatSortMode,
    transparency_mode: SplatTransparencyMode,
    sorter: SplatDepthSorter,
    /// Bits of what the current order was built for: the depth row, and for a GPU sort the
    /// projection's depth terms.
    sorted_for: Option<[u32; 8]>,
    /// Whether `prepare` has written the uniforms at least once.
    prepared: bool,
    data_width: u32,
    count: u32,
    uniform_buf: wgpu::Buffer,
    order_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    #[cfg(feature = "compute")]
    gpu_sort: Option<gpu_sort::MeshSort>,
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
}

/// Instanced elliptical Gaussian splat pass.
///
/// One pass serves any number of [`SplatMesh`]es. Each mesh is sorted on its own, so two meshes
/// that interpenetrate blend in draw-call order where they overlap — or draw them together with
/// [`Self::encode_oit_to_target`] / [`Self::encode_oit_accum`] for order-independent compositing.
#[derive(Debug)]
pub struct SplatPass {
    pipeline: wgpu::RenderPipeline,
    oit: oit::OitPipelines,
    quad_buf: wgpu::Buffer,
    bind_group_layout: wgpu::BindGroupLayout,
    max_texture_dimension: u32,
    #[cfg(feature = "compute")]
    gpu_sort: Option<gpu_sort::SortPipelines>,
}

impl SplatPass {
    /// Builds the pass for targets with `formats`.
    pub fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-splat-shader"),
            source: wgpu::ShaderSource::Wgsl(wgsl::SPLAT_WGSL.into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-splat-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-splat-pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-splat-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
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
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &color_target(
                    formats.color,
                    Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                ),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: formats.depth_state(false, wgpu::CompareFunction::LessEqual),
            multisample: formats.multisample(),
            multiview_mask: None,
            cache: None,
        });
        const CORNERS: [[f32; 2]; 4] = [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]];
        let quad_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-splat-quad"),
            contents: bytemuck::cast_slice(&CORNERS),
            usage: wgpu::BufferUsages::VERTEX,
        });

        let oit = oit::OitPipelines::new(device, &shader, &layout, formats);

        Self {
            pipeline,
            oit,
            quad_buf,
            bind_group_layout,
            max_texture_dimension: device.limits().max_texture_dimension_2d,
            #[cfg(feature = "compute")]
            gpu_sort: gpu_sort::SortPipelines::new(device),
        }
    }

    /// Most splats a single [`SplatMesh`] can hold on this device. It grows with the texture
    /// size limit: 1,048,576 with downlevel limits (2048 texels), 8,388,608 at 8192 texels,
    /// 16,777,216 at 16384.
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
            format: wgpu::TextureFormat::Rgba32Float,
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

        Ok(SplatMesh {
            positions: cloud.splats.iter().map(|s| s.position).collect(),
            bounds: cloud.aabb(),
            transform: Mat4::IDENTITY,
            sort_mode: SplatSortMode::default(),
            transparency_mode: cloud.transparency_mode(),
            sorter: SplatDepthSorter::new(),
            sorted_for: None,
            prepared: false,
            data_width: width,
            count,
            #[cfg(feature = "compute")]
            gpu_sort: self
                .gpu_sort
                .as_ref()
                .and_then(|sort| sort.attach(device, &data_view, &order_buf, count)),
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
        let uniforms = SplatUniforms::with_transparency_mode(
            &view_model,
            &camera.proj_matrix(),
            viewport,
            mesh.data_width,
            mesh.count,
            mesh.transparency_mode,
        );
        queue.write_buffer(&mesh.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        mesh.prepared = true;
        if mesh.count == 0 {
            return SplatSort::Unchanged;
        }
        if mesh.transparency_mode != SplatTransparencyMode::Sorted {
            return SplatSort::Skipped;
        }

        // View depth is the dot product of row 2 of `view * model` with (center, 1). Its first
        // three terms alone decide the exact order; the fourth shifts every depth equally.
        let depth_row = view_model.row(2);
        let [x, y, z, _w] = depth_row.to_array().map(f32::to_bits);

        #[cfg(feature = "compute")]
        if mesh.sort_mode == SplatSortMode::Auto
            && let (Some(pipelines), Some(sort), Some(bounds)) =
                (&self.gpu_sort, &mesh.gpu_sort, mesh.bounds)
        {
            // The GPU keys are quantized over the visible depth range, so a move along the
            // view axis or a new near/far plane changes which splats share a bucket.
            let proj = camera.proj_matrix();
            let depth_terms = [proj.z_axis.z, proj.w_axis.z, proj.z_axis.w, proj.w_axis.w];
            let [a, b, c, d] = depth_terms.map(f32::to_bits);
            let key = [x, y, z, _w, a, b, c, d];
            if mesh.sorted_for == Some(key) {
                return SplatSort::Unchanged;
            }
            mesh.sorted_for = Some(key);
            let dims = [mesh.data_width, mesh.count];
            pipelines.encode(queue, encoder, sort, depth_row, &proj, bounds, dims);
            return SplatSort::Gpu;
        }
        #[cfg(not(feature = "compute"))]
        let _ = encoder;

        let key = [x, y, z, 0, 0, 0, 0, 0];
        if mesh.sorted_for == Some(key) {
            return SplatSort::Unchanged;
        }
        mesh.sorted_for = Some(key);

        let order = mesh.sorter.sort_positions(&mesh.positions, &view_model);
        queue.write_buffer(&mesh.order_buf, 0, bytemuck::cast_slice(order));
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
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &mesh.bind_group, &[]);
        pass.set_vertex_buffer(0, self.quad_buf.slice(..));
        pass.set_vertex_buffer(1, mesh.order_buf.slice(..));
        pass.draw(0..4, 0..mesh.count);
    }
}
