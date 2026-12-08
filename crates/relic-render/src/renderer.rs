//! High-level Three.js-style [`Renderer`] driving automatic instanced mesh batching and 3D
//! ribbons from a [`relic_core::Scene`].

use std::collections::HashMap;
use std::sync::Arc;

use glam::{Mat4, Vec3};
use relic_core::{Camera, Geometry, MeshData, RibbonCurve, Scene};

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
            ambient: scene.ambient_light.intensity,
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
            .upload(queue, camera, &smooth_lighting, &self.plane_instances);
        self.boxes
            .upload(queue, camera, &box_lighting, &self.box_instances);
        self.spheres
            .upload(queue, camera, &smooth_lighting, &self.sphere_instances);

        for &key in &self.custom_order {
            if let Some((mesh_arc, list)) = self.custom_instances.get(&key) {
                let pass = self
                    .custom_passes
                    .entry(key)
                    .or_insert_with(|| InstancedMeshPass::new(device, self.formats, mesh_arc, 512));
                pass.upload(queue, camera, &smooth_lighting, list);
            }
        }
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
        self.prepare(device, queue, scene, camera);
        let clear = wgpu::Color {
            r: f64::from(scene.background[0]),
            g: f64::from(scene.background[1]),
            b: f64::from(scene.background[2]),
            a: 1.0,
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-scene-renderer"),
        });
        {
            let mut pass = target.begin(&mut encoder, clear);
            self.draw(&mut pass);
        }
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
