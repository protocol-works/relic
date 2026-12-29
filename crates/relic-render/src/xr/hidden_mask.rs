//! Hidden-area visibility mask (`XR_KHR_visibility_mask`) depth pre-fill pass for stereoscopic
//! rendering.
//!
//! Draws each eye's tangent-space hidden-area triangle mesh at the near plane (`z = 0.0`,
//! `ColorWrites::EMPTY`, `CompareFunction::LessEqual`, `depth_write_enabled: true`) at the very
//! beginning of the stereo render pass so TBDR GPUs (such as Adreno 740 on Quest 3) keep
//! monotonic `LessEqual` Low-Resolution Z (LRZ) direction from Draw #0 while rejecting all
//! subsequent fragment shading in the occluded lens corners via early-Z / LRZ.

use std::num::NonZeroU32;
use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use relic_core::XrEye;
use wgpu::util::DeviceExt;

use crate::context::{TargetFormats, uniform_entry};

/// Per-frame projection matrices for left and right eyes (`128` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct HiddenMaskUniforms {
    proj_left: [[f32; 4]; 4],
    proj_right: [[f32; 4]; 4],
}

#[derive(Debug)]
pub(crate) struct HiddenMaskPipeline {
    formats: TargetFormats,
    multiview_mask: Option<NonZeroU32>,
    pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl HiddenMaskPipeline {
    fn new(
        device: &wgpu::Device,
        formats: TargetFormats,
        multiview_mask: Option<NonZeroU32>,
    ) -> Self {
        let (source, vs_entry) = if multiview_mask.is_some() {
            (HIDDEN_MASK_MULTIVIEW_WGSL, "vs_multiview")
        } else {
            (HIDDEN_MASK_SINGLE_WGSL, "vs_single")
        };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-xr-hidden-mask-shader"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-xr-hidden-mask-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX)],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-xr-hidden-mask-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let vertex_attrs = [wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x2,
            offset: 0,
            shader_location: 0,
        }];
        let pipeline = formats.create_pipeline(
            device,
            &wgpu::RenderPipelineDescriptor {
                label: Some("relic-xr-hidden-mask-pipeline"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vs_entry),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<[f32; 2]>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &vertex_attrs,
                    })],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_empty"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: formats.color,
                        blend: None,
                        write_mask: wgpu::ColorWrites::empty(),
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: formats.depth_state(true, wgpu::CompareFunction::LessEqual),
                multisample: formats.multisample(),
                multiview_mask,
                cache: None,
            },
        );
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-xr-hidden-mask-ub"),
            contents: bytemuck::bytes_of(&HiddenMaskUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-xr-hidden-mask-bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });
        Self {
            formats,
            multiview_mask,
            pipeline,
            uniform_buf,
            bind_group,
        }
    }

    fn ensure(
        &mut self,
        device: &wgpu::Device,
        formats: TargetFormats,
        multiview_mask: Option<NonZeroU32>,
    ) {
        if self.formats != formats || self.multiview_mask != multiview_mask {
            *self = Self::new(device, formats, multiview_mask);
        }
    }
}

#[derive(Debug)]
struct UploadedMasks {
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    left_indices: Range<u32>,
    right_indices: Range<u32>,
}

/// Persistent renderer state for per-eye `XR_KHR_visibility_mask` hidden-area depth pre-fill.
///
/// Allocates zero GPU resources until [`Self::set_masks`] receives a non-empty mesh.
#[derive(Debug, Default)]
pub(crate) struct HiddenAreaMaskState {
    cpu_vertices: Vec<[f32; 2]>,
    cpu_indices: Vec<u32>,
    left_indices: Range<u32>,
    right_indices: Range<u32>,
    dirty: bool,
    uploaded: Option<UploadedMasks>,
    pipeline: Option<HiddenMaskPipeline>,
}

impl HiddenAreaMaskState {
    /// Stores (or clears) per-eye tangent-space hidden-area triangle meshes.
    ///
    /// Vertices are `[tan_x, tan_y]` on the `z = -1` view plane; indices are triangle-list
    /// indices into each eye's vertex slice.
    pub(crate) fn set_masks(
        &mut self,
        left: Option<(&[[f32; 2]], &[u32])>,
        right: Option<(&[[f32; 2]], &[u32])>,
    ) {
        self.cpu_vertices.clear();
        self.cpu_indices.clear();
        self.left_indices = 0..0;
        self.right_indices = 0..0;

        if let Some((verts, indices)) = left
            && !verts.is_empty()
            && indices.len() >= 3
        {
            let usable = indices.len() - (indices.len() % 3);
            self.cpu_vertices.extend_from_slice(verts);
            self.cpu_indices.extend_from_slice(&indices[..usable]);
            self.left_indices = 0..(usable as u32);
        }
        if let Some((verts, indices)) = right
            && !verts.is_empty()
            && indices.len() >= 3
        {
            let base_vertex = self.cpu_vertices.len() as u32;
            let start_idx = self.cpu_indices.len() as u32;
            let usable = indices.len() - (indices.len() % 3);
            self.cpu_vertices.extend_from_slice(verts);
            self.cpu_indices.extend(
                indices[..usable]
                    .iter()
                    .map(|&i| i.saturating_add(base_vertex)),
            );
            self.right_indices = start_idx..(start_idx + usable as u32);
        }

        if self.cpu_indices.is_empty() {
            self.uploaded = None;
            self.dirty = false;
        } else {
            self.dirty = true;
        }
    }

    /// Returns `true` when at least one eye has a non-empty hidden-area mask mesh.
    #[inline]
    pub(crate) fn is_active(&self) -> bool {
        !self.left_indices.is_empty() || !self.right_indices.is_empty()
    }

    #[inline]
    pub(crate) fn is_warm(
        &self,
        formats: TargetFormats,
        multiview_mask: Option<NonZeroU32>,
    ) -> bool {
        self.pipeline
            .as_ref()
            .is_some_and(|p| p.formats == formats && p.multiview_mask == multiview_mask)
    }

    #[inline]
    pub(crate) fn compiled_pipeline_count(&self) -> usize {
        usize::from(self.pipeline.is_some())
    }

    pub(crate) fn ensure_buffers_uploaded(&mut self, device: &wgpu::Device) {
        if !self.is_active() {
            return;
        }
        if self.dirty || self.uploaded.is_none() {
            let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-xr-hidden-mask-vb"),
                contents: bytemuck::cast_slice(&self.cpu_vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-xr-hidden-mask-ib"),
                contents: bytemuck::cast_slice(&self.cpu_indices),
                usage: wgpu::BufferUsages::INDEX,
            });
            self.uploaded = Some(UploadedMasks {
                vertex_buf,
                index_buf,
                left_indices: self.left_indices.clone(),
                right_indices: self.right_indices.clone(),
            });
            self.dirty = false;
        }
    }

    pub(crate) fn build_pipeline(
        device: &wgpu::Device,
        formats: TargetFormats,
        multiview_mask: Option<NonZeroU32>,
    ) -> HiddenMaskPipeline {
        HiddenMaskPipeline::new(device, formats, multiview_mask)
    }

    pub(crate) fn install_pipeline(&mut self, pipeline: HiddenMaskPipeline) {
        self.pipeline = Some(pipeline);
    }

    /// Uploads mesh buffers (only when dirty), ensures the pipeline matches `(formats,
    /// multiview_mask)`, and writes the current left/right eye projection matrices.
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        formats: TargetFormats,
        multiview_mask: Option<NonZeroU32>,
        proj_left: Mat4,
        proj_right: Mat4,
    ) {
        if !self.is_active() {
            return;
        }
        self.ensure_buffers_uploaded(device);
        let pipe = self
            .pipeline
            .get_or_insert_with(|| HiddenMaskPipeline::new(device, formats, multiview_mask));
        pipe.ensure(device, formats, multiview_mask);
        let uniforms = HiddenMaskUniforms {
            proj_left: proj_left.to_cols_array_2d(),
            proj_right: proj_right.to_cols_array_2d(),
        };
        uploader.write_buffer(&pipe.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Draws the hidden-area mask for a single eye in a 2-pass stereo render pass.
    pub(crate) fn draw_eye(&self, pass: &mut wgpu::RenderPass<'_>, eye: XrEye) {
        let (Some(pipe), Some(mesh)) = (&self.pipeline, &self.uploaded) else {
            return;
        };
        let (range, instance) = match eye {
            XrEye::Left => (mesh.left_indices.clone(), 0..1),
            XrEye::Right => (mesh.right_indices.clone(), 1..2),
        };
        if range.is_empty() {
            return;
        }
        pass.set_pipeline(&pipe.pipeline);
        pass.set_bind_group(0, &pipe.bind_group, &[]);
        pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
        pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(range, 0, instance);
    }

    /// Draws both eyes' hidden-area masks inside a single-pass (`multiview_mask = 0b11`) render
    /// pass. Each draw's `instance_index` (`0` = left, `1` = right) routes its triangles to the
    /// matching layer while clipping the other layer's triangles outside the frustum.
    pub(crate) fn draw_multiview(&self, pass: &mut wgpu::RenderPass<'_>) {
        let (Some(pipe), Some(mesh)) = (&self.pipeline, &self.uploaded) else {
            return;
        };
        if mesh.left_indices.is_empty() && mesh.right_indices.is_empty() {
            return;
        }
        pass.set_pipeline(&pipe.pipeline);
        pass.set_bind_group(0, &pipe.bind_group, &[]);
        pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
        pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
        if !mesh.left_indices.is_empty() {
            pass.draw_indexed(mesh.left_indices.clone(), 0, 0..1);
        }
        if !mesh.right_indices.is_empty() {
            pass.draw_indexed(mesh.right_indices.clone(), 0, 1..2);
        }
    }
}

const HIDDEN_MASK_SINGLE_WGSL: &str = r#"
struct HiddenMaskUniforms {
    proj_left: mat4x4<f32>,
    proj_right: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> u: HiddenMaskUniforms;

@vertex
fn vs_single(
    @location(0) tan_xy: vec2<f32>,
    @builtin(instance_index) target_eye: u32,
) -> @builtin(position) vec4<f32> {
    var proj = u.proj_left;
    if (target_eye != 0u) {
        proj = u.proj_right;
    }
    let clip = proj * vec4<f32>(tan_xy, -1.0, 1.0);
    return vec4<f32>(clip.x, clip.y, 0.0, clip.w);
}

@fragment
fn fs_empty() {}
"#;

const HIDDEN_MASK_MULTIVIEW_WGSL: &str = r#"
struct HiddenMaskUniforms {
    proj_left: mat4x4<f32>,
    proj_right: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> u: HiddenMaskUniforms;

@vertex
fn vs_multiview(
    @location(0) tan_xy: vec2<f32>,
    @builtin(instance_index) target_eye: u32,
    @builtin(view_index) view_index: u32,
) -> @builtin(position) vec4<f32> {
    if (target_eye != view_index) {
        return vec4<f32>(0.0, 0.0, 2.0, 1.0);
    }
    var proj = u.proj_left;
    if (view_index != 0u) {
        proj = u.proj_right;
    }
    let clip = proj * vec4<f32>(tan_xy, -1.0, 1.0);
    return vec4<f32>(clip.x, clip.y, 0.0, clip.w);
}

@fragment
fn fs_empty() {}
"#;

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use relic_core::{
        BoxGeometry, DirectionalLight, Mesh, Scene, StandardMaterial, XrPose, XrStereoViews,
    };

    use super::*;
    use crate::{GpuContext, OffscreenTarget, Renderer, StereoTarget};

    #[test]
    fn hidden_mask_uniforms_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<HiddenMaskUniforms>(), 128);
        assert_eq!(std::mem::size_of::<HiddenMaskUniforms>() % 16, 0);
    }

    #[test]
    fn hidden_area_mask_blocks_fragments_in_masked_half_via_early_z() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_directional_light(DirectionalLight::new(Vec3::new(0.2, 0.8, 0.5), 3.0));
        scene.add_mesh(Mesh::new(
            BoxGeometry::cube(4.0),
            StandardMaterial::from_hex(0xff5500).with_roughness(0.5),
        ));

        let formats = TargetFormats::single_sample();
        let left_target = OffscreenTarget::new(&gpu.device, 64, 64, formats);
        let right_target = OffscreenTarget::new(&gpu.device, 64, 64, formats);
        let mut renderer = Renderer::new(&gpu.device, formats);

        // Mask covering the entire left half of the tangent-space plane (`tan_x <= 0.0`).
        let left_half_verts = [[-4.0_f32, -4.0], [0.0, -4.0], [0.0, 4.0], [-4.0, 4.0]];
        // Include an overlapping triangle (`0, 1, 3`) to verify `LessEqual` (`0.0 <= 0.0`) passes
        // cleanly across overlapping hidden-area mask polygons while preserving monotonic LRZ.
        let quad_indices = [0_u32, 1, 2, 0, 2, 3, 0, 1, 3];
        renderer.set_hidden_area_masks(Some((&left_half_verts, &quad_indices)), None);

        let stereo = XrStereoViews::from_head_pose(
            XrPose::from_position(Vec3::new(0.0, 0.0, 4.0)),
            0.064,
            1.0,
            1.0,
        );
        renderer.render_stereo(
            &gpu.device,
            &gpu.queue,
            &scene,
            &stereo,
            StereoTarget::from_offscreen(&left_target, &right_target),
        );

        let left_rgba = left_target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("left readback");
        let right_rgba = right_target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("right readback");

        // Left eye: left quarter (x=8, y=32) must be masked out (stays clear black), while right
        // quarter (x=54, y=32) renders the bright orange cube.
        let px = |buf: &[u8], x: usize, y: usize| buf[(y * 64 + x) * 4];
        assert_eq!(
            px(&left_rgba, 8, 32),
            0,
            "masked pixel must be rejected by early-Z"
        );
        assert!(
            px(&left_rgba, 54, 32) > 80,
            "unmasked pixel must render the cube"
        );
        // Right eye had no mask, so both sides render the cube.
        assert!(
            px(&right_rgba, 8, 32) > 80,
            "unmasked right eye left side must render"
        );
        assert!(
            px(&right_rgba, 54, 32) > 80,
            "unmasked right eye right side must render"
        );
    }
}
