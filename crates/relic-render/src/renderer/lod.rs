//! Collection of [`relic_core::LodEntry`] nodes with distance/screen-height tier evaluation
//! and optional IGN-dithered cross-fading between adjacent tiers.

use glam::Mat4;
use relic_core::{Camera, Frustum, Geometry, LodEntry, LodSelection, Scene, transform_aabb};

use super::draw::is_node_outlined;
use super::{
    Bounds, GeoKey, MeshItem, OffscreenCaster, PrepareScratch, Renderer, SortedItem, SortedKind,
    TransmissiveItem, TransmissiveKind, base_scale, is_solid_opaque, mesh_pipeline_key,
    mesh_shading_profile, quantized_front_to_back_depth,
};
use crate::mesh::InstanceData;

impl Renderer {
    /// Evaluates every visible [`LodEntry`] in `scene` against `camera` (distance or projected
    /// screen-space height) and queues its active tier(s) — emitting two complementary
    /// IGN-dithered instances when the object lies inside a cross-fade transition band.
    pub(super) fn collect_lods(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        (scene, camera, camera_frustum): (&Scene, &Camera, &Frustum),
        (caster_bounds, plane_bounds): (&mut Bounds, &mut Bounds),
        scratch: &mut PrepareScratch,
    ) {
        let frame = self.frame;
        let mirror_pass = self.offscreen.is_mirror_pass();
        let max_draw_distance = self.offscreen.max_draw_distance();
        let eye = camera.eye;
        let forward = camera.forward();
        let worlds = scene.graph().world_matrices_slice();

        for lod in scene.lods() {
            if (mirror_pass && !lod.reflect_in_mirrors) || !scene.graph().world_visible(lod.node) {
                continue;
            }
            let world = worlds
                .get(lod.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let world_pos = world.w_axis.truncate();
            let Some(selection) = lod.evaluate(camera, world) else {
                continue;
            };
            let (_, primary_geo) = selection.primary();
            let local_aabb = lod.local_aabb().or_else(|| primary_geo.local_aabb());
            let world_aabb = local_aabb.map(|b| transform_aabb(b, world));
            if !super::offscreen::within_draw_distance(
                eye,
                world_aabb,
                world_pos,
                max_draw_distance,
            ) {
                self.stats.culled_meshes += 1;
                continue;
            }
            let in_camera = !lod.frustum_culled
                || world_aabb.is_none_or(|b| camera_frustum.intersects_aabb(&b));

            if !in_camera {
                self.stats.culled_meshes += 1;
                if !lod.material.wireframe
                    && !lod.material.is_transparent()
                    && !lod.material.is_transmissive()
                    && lod.cast_shadow
                {
                    if let Some(wb) = world_aabb {
                        if matches!(primary_geo, Geometry::Plane(_)) {
                            plane_bounds.add_aabb(wb);
                        } else {
                            caster_bounds.add_aabb(wb);
                        }
                    }
                    let key = GeoKey::of(primary_geo);
                    let geom_scale = base_scale(primary_geo);
                    let (world_scale, world_rot, w_pos) = world.to_scale_rotation_translation();
                    let instance = InstanceData::for_material(
                        &lod.material,
                        lod.receive_shadow,
                        w_pos,
                        (world_scale, geom_scale),
                        world_rot,
                    );
                    let cutout = lod.material.is_alpha_masked().then(|| {
                        let tex = self.resolve_material_textures(
                            device,
                            queue,
                            scene,
                            &lod.material,
                            frame,
                        );
                        (tex, lod.material.double_sided)
                    });
                    let batch_order = self.ensure_batch(device, key, primary_geo, frame);
                    scratch.offscreen_casters.push(OffscreenCaster {
                        key,
                        batch_order,
                        instance,
                        cutout,
                        frustum_culled: lod.frustum_culled,
                        world_aabb,
                    });
                }
                continue;
            }

            self.stats.active_lods += 1;
            let material = &lod.material;
            if material.wireframe {
                let key = GeoKey::of(primary_geo);
                self.push_wireframe(primary_geo, material, key, world, frame);
                continue;
            }

            let tex = self.resolve_material_textures(device, queue, scene, material, frame);
            let cutout = material
                .is_alpha_masked()
                .then_some((tex, material.double_sided));
            let center = world_aabb.map_or(world_pos, |b| (b.min + b.max) * 0.5);
            let depth = (center - eye).dot(forward);
            let outlined = is_node_outlined(scene, lod.node);

            match selection {
                LodSelection::Single { geometry, .. } => {
                    self.push_lod_tier(
                        device,
                        lod,
                        geometry,
                        world,
                        world_aabb,
                        (tex, cutout, depth, outlined),
                        0.0,
                        lod.cast_shadow,
                        (caster_bounds, plane_bounds),
                        scratch,
                    );
                }
                LodSelection::CrossFade {
                    from_geometry,
                    to_geometry,
                    blend,
                    ..
                } => {
                    // Complementary IGN dither factors: outgoing keeps ign < (1 - blend),
                    // incoming keeps ign >= (1 - blend). Only the higher-weight tier casts
                    // shadows so the shadow map stays solid with zero extra draw calls.
                    let out_fade = -(1.0 - blend);
                    let in_fade = blend;
                    self.push_lod_tier(
                        device,
                        lod,
                        from_geometry,
                        world,
                        world_aabb,
                        (tex, cutout, depth, outlined),
                        out_fade,
                        lod.cast_shadow && blend < 0.5,
                        (caster_bounds, plane_bounds),
                        scratch,
                    );
                    self.push_lod_tier(
                        device,
                        lod,
                        to_geometry,
                        world,
                        world_aabb,
                        (tex, cutout, depth, outlined),
                        in_fade,
                        lod.cast_shadow && blend >= 0.5,
                        (caster_bounds, plane_bounds),
                        scratch,
                    );
                }
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "LOD tier draw submission takes explicit device, transform, and draw-list targets"
    )]
    fn push_lod_tier(
        &mut self,
        device: &wgpu::Device,
        lod: &LodEntry,
        geometry: &Geometry,
        world: Mat4,
        world_aabb: Option<relic_core::Aabb>,
        (tex, cutout, depth, outlined): (
            super::MatTexKey,
            Option<(super::MatTexKey, bool)>,
            f32,
            bool,
        ),
        lod_fade: f32,
        cast_shadow: bool,
        (caster_bounds, plane_bounds): (&mut Bounds, &mut Bounds),
        scratch: &mut PrepareScratch,
    ) {
        let frame = self.frame;
        let material = &lod.material;
        let key = GeoKey::of(geometry);
        let geom_scale = base_scale(geometry);
        let (world_scale, world_rot, w_pos) = world.to_scale_rotation_translation();
        let instance = InstanceData::for_material(
            material,
            lod.receive_shadow,
            w_pos,
            (world_scale, geom_scale),
            world_rot,
        )
        .with_lod_fade(lod_fade);
        let batch_order = self.ensure_batch(device, key, geometry, frame);
        self.stats.instances += 1;
        let pipeline = mesh_pipeline_key(material);
        let profile = mesh_shading_profile(material, pipeline, tex);
        let item = MeshItem {
            node: lod.node,
            key,
            batch_order,
            instance,
            pipeline,
            profile,
            tex,
            depth_bucket: quantized_front_to_back_depth(depth),
            solid: is_solid_opaque(material, pipeline, lod_fade),
            cutout,
            cast_shadow,
            frustum_culled: lod.frustum_culled,
            world_aabb,
            outlined,
        };
        if material.is_transmissive() {
            scratch.transmissive.push(TransmissiveItem {
                depth,
                order: scratch.transmissive.len(),
                kind: TransmissiveKind::Mesh(Box::new(item)),
            });
        } else if material.is_transparent() {
            scratch.sorted.push(SortedItem {
                depth,
                order: scratch.sorted.len(),
                kind: SortedKind::Mesh(item),
            });
        } else {
            if cast_shadow && let Some(wb) = world_aabb {
                if matches!(geometry, Geometry::Plane(_)) {
                    plane_bounds.add_aabb(wb);
                } else {
                    caster_bounds.add_aabb(wb);
                }
            }
            scratch.opaque.push(item);
        }
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use relic_core::{
        BoxGeometry, DirectionalLight, Lod, PerspectiveCamera, Scene, SphereGeometry,
        StandardMaterial,
    };

    use crate::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

    #[test]
    fn screen_height_lod_and_ign_dithered_cross_fade_render_cleanly_on_gpu() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let high = SphereGeometry::new(1.0, 28);
        let low = BoxGeometry::cube(1.8);
        let fov = 60.0_f32.to_radians();
        let tan_half = (fov * 0.5).tan();

        // Screen-height LOD: tier 0 above 0.25, tier 1 at/below 0.25, cross_fade = 0.25.
        let lod = Lod::new(StandardMaterial::gold())
            .add_screen_height_level(1.0, high)
            .add_screen_height_level(0.25, low)
            .with_cross_fade(0.25)
            .with_xyz(0.0, 0.0, 0.0);

        let mut scene = Scene::new()
            .with_directional_light(DirectionalLight::new(Vec3::new(-0.4, -1.0, -0.5), 2.0));
        scene.add_lod(lod);

        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        let target = OffscreenTarget::new(&gpu.device, 64, 64, TargetFormats::default());

        // 1) Close: screen_height ~ 0.6 -> Single tier 0 (1 instance).
        // `SphereGeometry::new(1.0, 28)` + `BoxGeometry::cube(1.8)` union AABB is `[-1, 1]^3`,
        // whose bounding-sphere radius is `sqrt(3)`.
        let bound_radius = 3.0_f32.sqrt();
        let d_close = bound_radius / (0.60 * tan_half);
        let cam_close = PerspectiveCamera::new(fov, 1.0, 0.1, 200.0)
            .look_at(Vec3::new(0.0, 0.0, d_close), Vec3::ZERO)
            .into_camera();
        renderer.prepare(&gpu.device, &gpu.queue, &scene, &cam_close);
        assert_eq!(renderer.stats().active_lods, 1);
        assert_eq!(renderer.stats().instances, 1);

        // 2) Inside cross-fade band: screen_height == 0.25 -> CrossFade (2 complementary instances).
        let d_fade = bound_radius / (0.25 * tan_half);
        let cam_fade = PerspectiveCamera::new(fov, 1.0, 0.1, 200.0)
            .look_at(Vec3::new(0.0, 0.0, d_fade), Vec3::ZERO)
            .into_camera();
        renderer.prepare(&gpu.device, &gpu.queue, &scene, &cam_fade);
        assert_eq!(renderer.stats().active_lods, 1);
        assert_eq!(renderer.stats().instances, 2);

        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        renderer.encode_into(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &scene,
            &cam_fade,
            &target,
        );
        gpu.queue.submit([encoder.finish()]);
        let pixels = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        let lit_pixels = pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > 30 || px[1] > 30 || px[2] > 30)
            .count();
        assert!(
            lit_pixels > 50,
            "cross-fading LOD must render lit pixels without holes (got {lit_pixels})"
        );

        // 3) Far: screen_height ~ 0.1 -> Single tier 1 (1 instance).
        let d_far = 1.0 / (0.10 * tan_half);
        let cam_far = PerspectiveCamera::new(fov, 1.0, 0.1, 200.0)
            .look_at(Vec3::new(0.0, 0.0, d_far), Vec3::ZERO)
            .into_camera();
        renderer.prepare(&gpu.device, &gpu.queue, &scene, &cam_far);
        assert_eq!(renderer.stats().active_lods, 1);
        assert_eq!(renderer.stats().instances, 1);
    }
}
