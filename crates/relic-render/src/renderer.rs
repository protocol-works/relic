//! High-level Three.js-style [`Renderer`] driving automatic instanced mesh batching and 3D
//! ribbons from a [`relic_core::Scene`].

use std::collections::HashMap;
use std::sync::Arc;

use glam::{Mat4, Vec3};
use relic_core::{Camera, Geometry, MeshData, RibbonCurve, Scene};

use crate::blit::{BlitPass, BlitSource};
use crate::context::{CameraBinding, SceneUniforms, TargetFormats};
use crate::mesh::{InstanceData, InstancedMeshPass, Lighting};
use crate::ribbon::{RibbonPass, RibbonVertex, push_polyline_ribbon, push_ribbon};
use crate::target::OffscreenTarget;

/// Alias for [`Renderer`].
pub type SceneRenderer = Renderer;

/// High-level Three.js-style scene renderer.
///
/// Evaluates a [`Scene`]'s transform hierarchy, lights, fog, [`relic_core::Mesh`] instances, and
/// [`RibbonCurve`]s, automatically batching all boxes, spheres, planes, and custom meshes into
/// hardware-instanced [`InstancedMeshPass`] draws.
#[derive(Debug)]
pub struct Renderer {
    formats: TargetFormats,
    camera_binding: CameraBinding,
    boxes: InstancedMeshPass,
    spheres: InstancedMeshPass,
    planes: InstancedMeshPass,
    custom_passes: HashMap<usize, InstancedMeshPass>,
    custom_order: Vec<usize>,
    ribbons: RibbonPass,
    box_instances: Vec<InstanceData>,
    sphere_instances: Vec<InstanceData>,
    plane_instances: Vec<InstanceData>,
    custom_instances: HashMap<usize, (Arc<MeshData>, Vec<InstanceData>)>,
    ribbon_verts: Vec<RibbonVertex>,
}

impl Renderer {
    /// Creates a scene renderer for `formats` with generous default capacities
    /// (`4096` boxes, `256` spheres, `128` planes, `8192` ribbon vertices).
    pub fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        Self::with_capacities(device, formats, 4096, 256, 8192)
    }

    /// Creates a scene renderer with explicit instance/vertex capacities.
    pub fn with_capacities(
        device: &wgpu::Device,
        formats: TargetFormats,
        box_capacity: usize,
        sphere_capacity: usize,
        ribbon_vertex_capacity: usize,
    ) -> Self {
        let camera_binding = CameraBinding::new(device);
        let boxes = InstancedMeshPass::boxes(device, formats, box_capacity);
        let spheres = InstancedMeshPass::spheres(device, formats, 44, 68, sphere_capacity);
        let planes = InstancedMeshPass::planes(device, formats, 128);
        let ribbons = RibbonPass::new(device, &camera_binding, formats, ribbon_vertex_capacity);
        Self {
            formats,
            camera_binding,
            boxes,
            spheres,
            planes,
            custom_passes: HashMap::new(),
            custom_order: Vec::new(),
            ribbons,
            box_instances: Vec::with_capacity(512),
            sphere_instances: Vec::with_capacity(64),
            plane_instances: Vec::with_capacity(16),
            custom_instances: HashMap::new(),
            ribbon_verts: Vec::with_capacity(1024),
        }
    }

    /// Target formats this renderer was built for.
    pub fn formats(&self) -> TargetFormats {
        self.formats
    }

    /// Evaluates `scene` from `camera` and uploads all uniform/instance/ribbon buffers to the GPU.
    ///
    /// Call [`Self::draw`] inside your own render pass afterwards, or use [`Self::render`] /
    /// [`Self::encode`] for one-call rendering into an [`OffscreenTarget`].
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        camera: &Camera,
    ) {
        let bg = scene.background;
        self.camera_binding
            .write(queue, &SceneUniforms::new(camera, bg, scene.time));

        self.box_instances.clear();
        self.sphere_instances.clear();
        self.plane_instances.clear();
        self.custom_order.clear();
        for (_, list) in self.custom_instances.values_mut() {
            list.clear();
        }
        self.ribbon_verts.clear();

        let worlds = scene.graph().world_matrices();
        for entry in scene.meshes() {
            if !scene.graph().world_visible(entry.node) {
                continue;
            }
            let world = worlds
                .get(entry.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let (world_scale, world_rot, world_pos) = world.to_scale_rotation_translation();
            match &entry.geometry {
                Geometry::Box(size) => {
                    self.box_instances.push(
                        InstanceData::new(
                            world_pos,
                            world_scale * *size,
                            world_rot,
                            entry.material.color,
                        )
                        .with_material(entry.material),
                    );
                }
                Geometry::Sphere { radius, .. } => {
                    self.sphere_instances.push(
                        InstanceData::new(
                            world_pos,
                            world_scale * *radius,
                            world_rot,
                            entry.material.color,
                        )
                        .with_material(entry.material),
                    );
                }
                Geometry::Plane(ext) => {
                    self.plane_instances.push(
                        InstanceData::new(
                            world_pos,
                            world_scale * Vec3::new(ext.x, 1.0, ext.y),
                            world_rot,
                            entry.material.color,
                        )
                        .with_material(entry.material),
                    );
                }
                Geometry::Custom(mesh_arc) => {
                    let key = Arc::as_ptr(mesh_arc) as usize;
                    let bucket = self
                        .custom_instances
                        .entry(key)
                        .or_insert_with(|| (Arc::clone(mesh_arc), Vec::new()));
                    if bucket.1.is_empty() {
                        self.custom_order.push(key);
                    }
                    bucket.1.push(
                        InstanceData::new(world_pos, world_scale, world_rot, entry.material.color)
                            .with_material(entry.material),
                    );
                }
            }
        }

        for curve in scene.ribbons() {
            match curve {
                RibbonCurve::Bezier {
                    p0,
                    ctrl,
                    p1,
                    width,
                    color,
                    segments,
                } => {
                    push_ribbon(
                        &mut self.ribbon_verts,
                        *p0,
                        *ctrl,
                        *p1,
                        *width,
                        *color,
                        *segments,
                        camera.eye,
                    );
                }
                RibbonCurve::Polyline {
                    points,
                    closed,
                    width,
                    color,
                } => {
                    push_polyline_ribbon(
                        &mut self.ribbon_verts,
                        points,
                        *closed,
                        *width,
                        *color,
                        camera.eye,
                    );
                }
            }
        }

        let (fog_color, fog_near, fog_far) = match scene.fog {
            Some(f) => (f.color, f.near, f.far),
            None => (bg, 0.0, 0.0),
        };
        let smooth_lighting = Lighting {
            sun_dir: scene.directional_light.direction,
            sun_color: scene.directional_light.color,
            ambient: scene.ambient_light.intensity,
            ambient_color: scene.ambient_light.color,
            diffuse: scene.directional_light.intensity,
            specular: scene.environment_intensity,
            rim_light: 0.45 * scene.environment_intensity,
            bevel: 0.0,
            fog_color,
            fog_near,
            fog_far,
        };
        let box_lighting = Lighting {
            bevel: scene.box_bevel,
            ..smooth_lighting
        };

        self.planes
            .ensure_capacity(device, self.plane_instances.len());
        self.planes
            .upload(queue, camera, &smooth_lighting, &self.plane_instances);

        self.boxes.ensure_capacity(device, self.box_instances.len());
        self.boxes
            .upload(queue, camera, &box_lighting, &self.box_instances);

        self.spheres
            .ensure_capacity(device, self.sphere_instances.len());
        self.spheres
            .upload(queue, camera, &smooth_lighting, &self.sphere_instances);

        for &key in &self.custom_order {
            if let Some((mesh_arc, list)) = self.custom_instances.get(&key) {
                let init_cap = list.len().next_power_of_two().max(64);
                let pass = self.custom_passes.entry(key).or_insert_with(|| {
                    InstancedMeshPass::new(device, self.formats, mesh_arc, init_cap)
                });
                pass.ensure_capacity(device, list.len());
                pass.upload(queue, camera, &smooth_lighting, list);
            }
        }
        self.ribbons
            .ensure_capacity(device, self.ribbon_verts.len());
        self.ribbons.upload(queue, &self.ribbon_verts);
    }

    /// Records all prepared mesh and ribbon draws into `pass` (call [`Self::prepare`] first).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.planes.draw(pass);
        self.boxes.draw(pass);
        self.spheres.draw(pass);
        for &key in &self.custom_order {
            if let Some(custom) = self.custom_passes.get(&key) {
                custom.draw(pass);
            }
        }
        self.ribbons.draw(pass, &self.camera_binding);
    }

    /// Prepares `scene` and records its offscreen MSAA render pass directly onto an existing
    /// `encoder` (clearing to `scene.background`) — ideal for zero-copy UI compositors like Rune
    /// that share a single frame encoder.
    pub fn encode_into(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &Camera,
        target: &OffscreenTarget,
    ) {
        self.prepare(device, queue, scene, camera);
        let clear = wgpu::Color {
            r: f64::from(scene.background[0]),
            g: f64::from(scene.background[1]),
            b: f64::from(scene.background[2]),
            a: 1.0,
        };
        let mut pass = target.begin(encoder, clear);
        self.draw(&mut pass);
    }

    /// Prepares `scene` and records a complete render pass into `target` (clearing to
    /// `scene.background`), returning the finished command buffer.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        camera: &Camera,
        target: &OffscreenTarget,
    ) -> wgpu::CommandBuffer {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-scene-renderer"),
        });
        self.encode_into(device, queue, &mut encoder, scene, camera, target);
        encoder.finish()
    }

    /// One-call Three.js-style render: prepares `scene`, draws into `target` (with MSAA resolve),
    /// and submits to `queue`.
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        camera: &Camera,
        target: &OffscreenTarget,
    ) {
        let cmd = self.encode(device, queue, scene, camera, target);
        queue.submit([cmd]);
    }
}

/// Turnkey zero-copy 3D viewport for embedding Relic inside external [`wgpu`] UI compositors
/// (such as Rune) or windowed swapchains without any UI-framework dependency.
///
/// Owns a [`Renderer`], a [`BlitPass`], and a lazily-allocated, auto-resizing
/// `(`[`OffscreenTarget`]`, `[`BlitSource`]`)` pair — collapsing ~55 lines of resize checks,
/// 4× MSAA resolve setup, bind-group rebinding, and format preparation down to two calls per frame:
/// [`Self::encode_frame`] before the host render pass and [`Self::blit`] inside it.
#[derive(Debug)]
pub struct EmbeddedViewport {
    formats: TargetFormats,
    renderer: Renderer,
    blit: BlitPass,
    surface: Option<(OffscreenTarget, BlitSource)>,
}

impl EmbeddedViewport {
    /// Creates an embedded 3D viewport using [`TargetFormats::default`] (4× MSAA + `Depth32Float`).
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with_formats(device, TargetFormats::default())
    }

    /// Creates an embedded 3D viewport with explicit offscreen [`TargetFormats`].
    pub fn with_formats(device: &wgpu::Device, formats: TargetFormats) -> Self {
        Self {
            formats,
            renderer: Renderer::new(device, formats),
            blit: BlitPass::new(device),
            surface: None,
        }
    }

    /// Offscreen [`TargetFormats`] used by this viewport.
    pub fn formats(&self) -> TargetFormats {
        self.formats
    }

    /// Mutable access to the underlying [`Renderer`].
    pub fn renderer_mut(&mut self) -> &mut Renderer {
        &mut self.renderer
    }

    /// Currently allocated [`OffscreenTarget`], if at least one frame has been encoded.
    pub fn target(&self) -> Option<&OffscreenTarget> {
        self.surface.as_ref().map(|(t, _)| t)
    }

    /// Ensures the offscreen target is `(width, height)` (clamped to `>= 1`), reallocating and
    /// rebinding its [`BlitSource`] only when dimensions change.
    pub fn ensure_target(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> &OffscreenTarget {
        let (w, h) = (width.max(1), height.max(1));
        match &mut self.surface {
            Some((target, source)) => {
                if target.ensure_size(device, w, h) {
                    *source = self.blit.bind(device, target.resolve_view());
                }
            }
            None => {
                let target = OffscreenTarget::new(device, w, h, self.formats);
                let source = self.blit.bind(device, target.resolve_view());
                self.surface = Some((target, source));
            }
        }
        // Guaranteed `Some` immediately above.
        match &self.surface {
            Some((target, _)) => target,
            None => unreachable!(),
        }
    }

    /// Resizes the offscreen target if needed, prepares the [`BlitPass`] for `destination_format`,
    /// and records the 3D scene pass directly onto `encoder`.
    pub fn encode_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &Camera,
        width: u32,
        height: u32,
        destination_format: wgpu::TextureFormat,
    ) {
        self.ensure_target(device, width, height);
        self.blit.prepare(device, destination_format);
        if let Some((target, _)) = &self.surface {
            self.renderer
                .encode_into(device, queue, encoder, scene, camera, target);
        }
    }

    /// Composites the most recently encoded 3D frame into `rect = [x, y, w, h]` (physical pixels,
    /// top-left origin) of `pass` (`surface_size = [width, height]` physical pixels).
    ///
    /// Pass `encode_srgb = false` when `destination_format` is an `*Srgb` surface (hardware sRGB
    /// write) and `true` when writing linear floats into a non-sRGB surface that expects manual
    /// sRGB encoding (for example `site.srgb_blend` in Rune).
    pub fn blit(
        &self,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        rect: [f32; 4],
        surface_size: [f32; 2],
        destination_format: wgpu::TextureFormat,
        encode_srgb: bool,
    ) -> bool {
        let Some((_, source)) = &self.surface else {
            return false;
        };
        self.blit.draw(
            queue,
            pass,
            source,
            rect,
            surface_size,
            destination_format,
            encode_srgb,
        )
    }
}
