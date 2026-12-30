//! Per-instance distance and screen-space coverage LOD bucketing for [`relic_core::InstancedMesh`].
//!
//! When an [`InstancedMesh`] declares extra [`relic_core::LodLevel`] tiers, visible instances from
//! its [`relic_core::InstanceBvh`] are bucketed per tier into persistent scratch buffers (zero
//! per-frame heap allocations after warmup) and uploaded into per-tier [`GeoKey::InstancedLod`]
//! batches. Shadow casting still reuses the retained [`GeoKey::Instanced`] batch so off-camera
//! shadow casters are preserved with zero extra shadow uploads on static frames.

use std::ops::Range;
use std::sync::Arc;

use glam::{Mat4, Quat, Vec3, Vec4};
use relic_core::{
    Aabb, Camera, Frustum, Geometry, InstancedMesh, Scene, bounding_sphere_of_aabb,
    projected_screen_height, transform_aabb,
};

use super::batch_arena::BatchId;
use super::draw::is_node_outlined;
use super::instanced::{InstancedCaster, Part};
use super::opaque::{GpuIndirectKind, classify_opaque_tbdr_tier, coarse_opaque_depth_bucket};
use super::{
    Bounds, GeoBatch, GeoKey, MeshDraw, Renderer, SortedItem, SortedKind, TransmissiveItem,
    TransmissiveKind, base_mesh, base_scale, is_solid_blended, is_solid_opaque, mesh_pipeline_key,
    mesh_shading_profile, pipeline_key::quantized_front_to_back_depth,
};
use crate::mesh::instance_ext::volume_scale;
use crate::mesh::{InstanceData, InstancedMeshPass};

impl Renderer {
    /// Buckets visible instances of a multi-LOD [`InstancedMesh`] into per-tier GPU batches by
    /// camera distance or projected screen-space height, reusing persistent scratch buffers.
    #[expect(
        clippy::too_many_arguments,
        reason = "instanced LOD collection takes explicit frame, camera, and batch pass state"
    )]
    pub(super) fn collect_instanced_lod(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        (scene, camera, frustum): (&Scene, &Camera, &Frustum),
        part: &Part<'_>,
        lod_mesh: &InstancedMesh,
        world: Mat4,
        main_view: bool,
        ranges: &mut Vec<Range<u32>>,
        casters: &mut Vec<InstancedCaster>,
        (caster_bounds, plane_bounds): (&mut Bounds, &mut Bounds),
        (sorted, transmissive): (&mut Vec<SortedItem>, &mut Vec<TransmissiveItem>),
    ) {
        let frame = self.frame;
        let material = part.material;
        let index = lod_mesh.spatial_index();
        let count = lod_mesh.instance_count();
        let opaque = !material.is_transparent() && !material.is_transmissive();

        let (shadow_batch_id, world_aabb) = if opaque && part.cast_shadow {
            let (bid, aabb) = self.sync_instanced(device, queue, part, world, frame);
            (Some(bid), aabb)
        } else {
            (
                None,
                (0..index.chunk_count())
                    .filter_map(|chunk| index.chunk_aabb(chunk))
                    .map(|aabb| transform_aabb(aabb, world))
                    .reduce(|a, b| Aabb::new(a.min.min(b.min), a.max.max(b.max))),
            )
        };

        let tex = self.resolve_material_textures(device, queue, scene, material, frame);
        let pipeline = mesh_pipeline_key(material);
        let profile = mesh_shading_profile(material, pipeline, tex);
        let pipe_bucket = super::pipeline_bucket(pipeline, profile, self.formats.samples);

        if let Some(shadow_bid) = shadow_batch_id {
            match world_aabb {
                Some(aabb) if matches!(lod_mesh.geometry(), Geometry::Plane(_)) => {
                    plane_bounds.add_aabb(aabb);
                }
                Some(aabb) => caster_bounds.add_aabb(aabb),
                None => {}
            }
            casters.push(InstancedCaster::new(
                part.node,
                shadow_bid,
                part.key,
                material
                    .is_alpha_masked()
                    .then_some((tex, material.double_sided)),
            ));
        }

        ranges.clear();
        if part.frustum_culled {
            let batch_in_frustum = !main_view
                || world_aabb.is_none_or(|aabb| {
                    let (center, radius) = bounding_sphere_of_aabb(aabb);
                    frustum.intersects_sphere(center, radius)
                });
            if batch_in_frustum {
                index.visible_slots(frustum, world, ranges);
            }
        } else {
            ranges.push(0..count as u32);
        }
        if !ranges.is_empty()
            && self.textures.streaming().enabled
            && tex != super::material_cache::MatTexId::NONE
        {
            let fp = match (
                world_aabb.filter(|_| part.frustum_culled),
                lod_mesh.geometry().local_aabb(),
            ) {
                (Some(cluster_aabb), Some(local_aabb)) => {
                    let (_, local_r) = bounding_sphere_of_aabb(local_aabb);
                    let world_scale = world
                        .x_axis
                        .truncate()
                        .length_squared()
                        .max(world.y_axis.truncate().length_squared())
                        .max(world.z_axis.truncate().length_squared())
                        .sqrt()
                        .max(1.0);
                    relic_core::projected_aabb_instance_footprint_px(
                        camera,
                        cluster_aabb,
                        local_r * world_scale,
                        self.effective_viewport_height_px(),
                    )
                }
                _ => f32::INFINITY,
            };
            self.record_mat_tex_demand(tex, fp, frame);
        }

        let tier_count = lod_mesh.lod_tier_count();
        let mut lod_buckets = std::mem::take(&mut self.instanced.lod_buckets);
        if lod_buckets.len() < tier_count {
            lod_buckets.resize_with(tier_count, Vec::new);
        }
        for bucket in lod_buckets.iter_mut().take(tier_count) {
            bucket.clear();
        }
        let mut tier_scales = std::mem::take(&mut self.instanced.lod_tier_scales);
        tier_scales.clear();
        for tier in 0..tier_count {
            tier_scales.push(base_scale(lod_mesh.lod_geometry(tier)));
        }

        let template = InstanceData::for_material(
            material,
            part.receive_shadow,
            Vec3::ZERO,
            (Vec3::ONE, Vec3::ONE),
            Quat::IDENTITY,
        );
        let local_sphere = lod_mesh
            .geometry()
            .local_aabb()
            .map(bounding_sphere_of_aabb);
        let uses_screen_height = lod_mesh.uses_screen_height_lod();
        let order = index.order();
        let order_len = order.len() as u32;
        let matrices = lod_mesh.matrices();
        let colors = lod_mesh.colors();
        let is_identity = world == Mat4::IDENTITY;
        let do_cull = main_view && part.frustum_culled;
        let eye_x = Vec4::splat(camera.eye.x);
        let eye_y = Vec4::splat(camera.eye.y);
        let eye_z = Vec4::splat(camera.eye.z);

        let track_motion = main_view && opaque && self.motion.is_enabled();
        let scene_id = scene.id();
        let part_key = part.key;
        let part_node = part.node;
        let motion = &mut self.motion;
        // One sees through these, so it matters which of them is drawn first.
        let translucent = material.is_transparent();
        let mut lod_depths = std::mem::take(&mut self.instanced.lod_depths);
        if translucent {
            lod_depths.resize_with(tier_count.max(lod_depths.len()), Vec::new);
            lod_depths.iter_mut().for_each(Vec::clear);
        }

        let mut push_visible =
            |i: usize, m: Mat4, world_center: Vec3, world_radius: f32, dist: f32| {
                let (scale, rotation, position) = m.to_scale_rotation_translation();
                if !scale.is_finite() || scale.length_squared() <= 0.0 {
                    return false;
                }
                let rotation = if rotation.is_finite() {
                    rotation
                } else {
                    Quat::IDENTITY
                };
                let tier = if uses_screen_height {
                    let sh = projected_screen_height(camera, world_center, world_radius);
                    lod_mesh.select_lod_tier_at_screen_height(sh)
                } else {
                    lod_mesh.select_lod_tier_at_distance(dist)
                };
                let tier = tier.min(tier_count - 1);
                let geom_scale = tier_scales[tier];
                let tint = colors.and_then(|c| c.get(i)).copied().unwrap_or([1.0; 3]);
                let mut instance = template;
                instance.pos_emissive[..3].copy_from_slice(&position.to_array());
                instance.scale_fog[..3].copy_from_slice(&(scale * geom_scale).to_array());
                instance.rotation = rotation.to_array();
                for (channel, out) in instance.color_metallic[..3].iter_mut().enumerate() {
                    *out = material.color[channel] * tint[channel];
                }
                instance.set_volume_thickness(material.thickness * volume_scale(scale));
                let tier_slot = lod_buckets[tier].len() as u32;
                if translucent {
                    let far = (world_center - camera.eye).length_squared();
                    lod_depths[tier].push((far, tier_slot));
                }
                lod_buckets[tier].push(instance);
                if track_motion {
                    motion.record_instanced_lod_slot(
                        scene_id,
                        part_key,
                        GeoKey::InstancedLod(scene_id, part_node, tier as u32),
                        i,
                        tier_slot,
                        geom_scale,
                        &instance,
                    );
                }
                true
            };

        let mut visible_total: u32 = 0;
        for range in ranges.iter() {
            let end = range.end.min(order_len);
            let mut slot = range.start;

            while slot + 4 <= end {
                let mut indices = [0_usize; 4];
                let mut mats = [Mat4::IDENTITY; 4];
                let mut cx = [0.0_f32; 4];
                let mut cy = [0.0_f32; 4];
                let mut cz = [0.0_f32; 4];
                let mut sx = [0.0_f32; 4];
                let mut sy = [0.0_f32; 4];
                let mut sz = [0.0_f32; 4];

                for lane in 0..4 {
                    let i = order[(slot as usize) + lane] as usize;
                    indices[lane] = i;
                    let local = matrices.get(i).copied().unwrap_or(Mat4::IDENTITY);
                    let m = if is_identity { local } else { world * local };
                    mats[lane] = m;
                    let c = match local_sphere {
                        Some((lc, _)) => m.transform_point3(lc),
                        None => m.w_axis.truncate(),
                    };
                    cx[lane] = c.x;
                    cy[lane] = c.y;
                    cz[lane] = c.z;
                    sx[lane] = m.x_axis.truncate().length_squared();
                    sy[lane] = m.y_axis.truncate().length_squared();
                    sz[lane] = m.z_axis.truncate().length_squared();
                }

                let max_scale = Vec4::from_array(sx)
                    .max(Vec4::from_array(sy))
                    .max(Vec4::from_array(sz))
                    .sqrt();
                let valid_mask =
                    (max_scale.cmpgt(Vec4::ZERO) & max_scale.cmplt(Vec4::INFINITY)).bitmask() as u8;
                let cx_v = Vec4::from_array(cx);
                let cy_v = Vec4::from_array(cy);
                let cz_v = Vec4::from_array(cz);
                let r_v = match local_sphere {
                    Some((_, lr)) => max_scale * Vec4::splat(lr),
                    None => max_scale,
                };

                let mut mask = if do_cull {
                    frustum.intersects_spheres_x4_mask(cx_v, cy_v, cz_v, r_v) & valid_mask
                } else {
                    valid_mask
                };

                if mask != 0 {
                    let dx = cx_v - eye_x;
                    let dy = cy_v - eye_y;
                    let dz = cz_v - eye_z;
                    let dist_sq = dx * dx + dy * dy + dz * dz;
                    let dists = if !uses_screen_height {
                        dist_sq.sqrt().to_array()
                    } else {
                        [0.0; 4]
                    };
                    let radii = r_v.to_array();
                    while mask != 0 {
                        let lane = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let world_center = Vec3::new(cx[lane], cy[lane], cz[lane]);
                        if push_visible(
                            indices[lane],
                            mats[lane],
                            world_center,
                            radii[lane],
                            dists[lane],
                        ) {
                            visible_total += 1;
                        }
                    }
                }
                slot += 4;
            }

            while slot < end {
                let i = order[slot as usize] as usize;
                let local = matrices.get(i).copied().unwrap_or(Mat4::IDENTITY);
                let m = if is_identity { local } else { world * local };
                let sx = m.x_axis.truncate().length_squared();
                let sy = m.y_axis.truncate().length_squared();
                let sz = m.z_axis.truncate().length_squared();
                let max_scale = sx.max(sy).max(sz).sqrt();
                if max_scale.is_finite() && max_scale > 0.0 {
                    let (world_center, world_radius) = match local_sphere {
                        Some((lc, lr)) => (m.transform_point3(lc), lr * max_scale),
                        None => (m.w_axis.truncate(), max_scale),
                    };
                    if !do_cull || frustum.intersects_sphere(world_center, world_radius) {
                        let dist = if !uses_screen_height {
                            camera.eye.distance(world_center)
                        } else {
                            0.0
                        };
                        if push_visible(i, m, world_center, world_radius, dist) {
                            visible_total += 1;
                        }
                    }
                }
                slot += 1;
            }
        }

        if track_motion {
            self.motion.commit_instanced_lod_part(
                scene_id,
                part_key,
                index.id(),
                matrices,
                lod_mesh.version(),
                world,
                base_scale(lod_mesh.geometry()),
            );
        }
        self.stats.instances += visible_total;
        self.stats.culled_meshes += count as u32 - visible_total;

        let outlined = is_node_outlined(scene, part.node);
        let center = world_aabb.map_or_else(|| world.w_axis.truncate(), |b| b.center());
        let depth = (center - camera.eye).dot(camera.forward());
        let depth_bucket = quantized_front_to_back_depth(depth);
        let coarse_depth_bucket = coarse_opaque_depth_bucket(depth_bucket);

        if translucent {
            let nearest_first = material.depth_write;
            let mut sorted = std::mem::take(&mut self.instanced.lod_sorted);
            for (bucket, depths) in lod_buckets.iter_mut().zip(&mut lod_depths) {
                depths.sort_unstable_by(|a, b| {
                    let nearer = a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
                    if nearest_first {
                        nearer
                    } else {
                        nearer.reverse()
                    }
                });
                sorted.clear();
                sorted.extend(depths.iter().map(|&(_, i)| bucket[i as usize]));
                std::mem::swap(bucket, &mut sorted);
            }
            self.instanced.lod_sorted = sorted;
        }
        self.instanced.lod_depths = lod_depths;

        let solid =
            is_solid_opaque(material, pipeline, 0.0) || is_solid_blended(material, pipeline);
        let tbdr_tier = classify_opaque_tbdr_tier(solid, pipeline, self.formats.samples);
        let draw_bounds = if part.frustum_culled {
            world_aabb
        } else {
            None
        };
        for step in 0..tier_count {
            // The levels are for what is near first and for what is far away last.
            let tier = if translucent && !material.depth_write {
                tier_count - 1 - step
            } else {
                step
            };
            let bucket = &lod_buckets[tier];
            if bucket.is_empty() {
                continue;
            }
            let tier_geo = lod_mesh.lod_geometry(tier);
            let batch_key = GeoKey::InstancedLod(scene.id(), part.node, tier as u32);
            let batch_id =
                self.upload_instanced_lod_tier(device, queue, batch_key, tier_geo, bucket, frame);
            let range = 0..bucket.len() as u32;
            if outlined {
                self.outline_mesh_draws.push((batch_id, range.clone()));
            }
            let draw = MeshDraw {
                batch_id,
                key: batch_key,
                range,
                pipeline,
                profile,
                pipeline_bucket: pipe_bucket,
                tex,
                tbdr_tier,
                coarse_depth_bucket,
                depth_bucket,
                solid,
                world_aabb: draw_bounds,
                gpu_indirect: GpuIndirectKind::Direct,
                bindless_collapsed: false,
            };
            if material.is_transmissive() {
                transmissive.push(TransmissiveItem {
                    depth,
                    order: transmissive.len(),
                    needs_mips: super::water::material_needs_transmission_mips(material),
                    kind: TransmissiveKind::Batch(draw),
                });
            } else if material.is_transparent() {
                sorted.push(SortedItem {
                    rank: part.render_order,
                    depth,
                    order: sorted.len(),
                    kind: SortedKind::Batch(draw),
                });
            } else {
                Self::push_mesh_draw(&mut self.opaque_draws, draw);
            }
        }

        self.instanced.lod_buckets = lod_buckets;
        self.instanced.lod_tier_scales = tier_scales;
    }

    fn upload_instanced_lod_tier(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        batch_key: GeoKey,
        geometry: &Geometry,
        instances: &[InstanceData],
        frame: u64,
    ) -> BatchId {
        let geo_key = GeoKey::of(geometry);
        if self
            .instanced
            .lod_geo_keys
            .get(&batch_key)
            .is_some_and(|&prev| prev != geo_key)
            || self
                .batches
                .get(&batch_key)
                .is_some_and(|b| b.geo_key != geo_key)
        {
            self.batches.remove(&batch_key);
        }
        self.instanced.lod_geo_keys.insert(batch_key, geo_key);

        let mesh_shared = &self.mesh_shared;
        let batch = self.batches.get_or_insert_with(batch_key, || {
            let base = base_mesh(geometry);
            GeoBatch::new(
                InstancedMeshPass::with_shared(
                    device,
                    Arc::clone(mesh_shared),
                    &base,
                    instances.len().max(1),
                ),
                geo_key,
                base,
                geo_key == GeoKey::Box,
                frame,
            )
        });
        let batch_id = batch.id;
        batch.last_used = frame;
        if batch.order == usize::MAX {
            batch.order = self.batch_order.len();
            self.batch_order.push(batch_id);
        }
        batch.pass.retain_instances(device, instances.len());
        batch.pass.write_instances(queue, 0, instances);
        self.stats.uploaded_instances += instances.len() as u32;
        batch_id
    }
}

#[cfg(test)]
mod tests {
    use glam::{Mat4, Vec3};
    use relic_core::{
        BlendMode, BoxGeometry, DirectionalLight, InstancedMesh, PerspectiveCamera, Scene,
        SphereGeometry, StandardMaterial,
    };

    use super::super::SortedDraw;
    use super::GeoKey;
    use crate::{GpuContext, OffscreenTarget, Renderer, TargetFormats, WarmBudget};

    /// Translucent instances are drawn nearest first if they write depth and farthest first if not, and
    /// meshes by their render order before their depth.
    #[test]
    fn translucent_instances_are_sorted_and_meshes_by_their_render_order() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let camera = PerspectiveCamera::new(0.9, 1.0, 0.1, 150.0)
            .look_at(Vec3::ZERO, Vec3::NEG_Z)
            .into_camera();
        for depth_write in [true, false] {
            let mut scene = Scene::new();
            let mut nodes = Vec::new();
            for (order, away) in [(0, 0.0), (-2, 0.0), (0, 30.0), (-7, 0.0)] {
                let mut stuff = StandardMaterial::gold();
                stuff.opacity = 0.5;
                stuff.blend_mode = BlendMode::Alpha;
                stuff.depth_write = depth_write;
                let at = [7.0_f32, 3.0, 40.0, 5.0, 60.0, 25.0, 4.0]
                    .map(|z| Mat4::from_translation(Vec3::NEG_Z * (z + away)));
                let mesh = InstancedMesh::from_matrices(SphereGeometry::new(0.4, 24), stuff, at)
                    .with_lod_level(12.0, SphereGeometry::new(0.4, 10))
                    .with_render_order(order);
                nodes.push(scene.add_instanced_mesh(mesh));
            }
            let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
            renderer.prepare(&gpu.device, &gpu.queue, &scene, &camera);

            let mut drawn = Vec::new();
            let mut tiers = Vec::new();
            for draw in &renderer.sorted_draws {
                if let SortedDraw::Mesh(draw) = draw
                    && let GeoKey::InstancedLod(_, node, tier) = draw.key
                {
                    if drawn.last() != Some(&node) {
                        drawn.push(node);
                    }
                    tiers.push((node, tier));
                }
            }
            // The one that is farther away comes first among those with the same order.
            assert_eq!(drawn, [nodes[3], nodes[1], nodes[2], nodes[0]]);
            let first = tiers.iter().filter(|(node, _)| *node == nodes[0]);
            let first: Vec<u32> = first.map(|(_, tier)| *tier).collect();
            assert_eq!(first, if depth_write { [0, 1] } else { [1, 0] });

            // The buckets still hold the instances of the last mesh.
            for bucket in renderer.instanced.lod_buckets.iter().take(2) {
                let far: Vec<f32> = bucket.iter().map(|i| -i.pos_emissive[2]).collect();
                assert!(far.len() >= 3);
                assert!(far.is_sorted_by(|a, b| if depth_write { a <= b } else { a >= b }));
            }
        }
    }

    /// Instances that blend and write depth hide one another: however many stand behind the first, one sees the first
    /// alone, drawn once over what is behind all of them.
    #[test]
    fn what_blends_and_writes_depth_hides_the_rest_of_its_mesh() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let camera = PerspectiveCamera::new(0.6, 1.0, 0.1, 150.0)
            .look_at(Vec3::ZERO, Vec3::NEG_Z)
            .into_camera();
        let middle = |away: &[f32], depth_write: bool| -> [u8; 4] {
            let mut stuff = StandardMaterial::gold();
            stuff.opacity = 0.5;
            stuff.blend_mode = BlendMode::Alpha;
            stuff.depth_write = depth_write;
            let at = away
                .iter()
                .map(|z| Mat4::from_translation(Vec3::NEG_Z * *z));
            let mut scene = Scene::new();
            scene.add_instanced_mesh(
                InstancedMesh::from_matrices(BoxGeometry::cube(8.0), stuff, at)
                    .with_lod_level(30.0, BoxGeometry::cube(8.0)),
            );
            let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
            renderer.warm_scene(&gpu.device, &gpu.queue, &scene, WarmBudget::unlimited());
            let warm = renderer.mesh_shared.compiled_pipeline_count();
            let target = OffscreenTarget::new(&gpu.device, 32, 32, TargetFormats::default());
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            renderer.encode_into(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                &scene,
                &camera,
                &target,
            );
            gpu.queue.submit([encoder.finish()]);
            assert_eq!(renderer.mesh_shared.compiled_pipeline_count(), warm);
            let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
            let i = (16 * 32 + 16) * 4;
            [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
        };
        let one = middle(&[10.0], true);
        assert_eq!(middle(&[40.0, 10.0, 25.0], true), one);
        assert_eq!(middle(&[10.0], false), one);
        assert_ne!(middle(&[40.0, 10.0, 25.0], false), one);
    }

    #[test]
    fn instanced_mesh_multi_tier_lod_buckets_visible_instances_and_preserves_shadows() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let mut scene = Scene::new().with_directional_light(
            DirectionalLight::new(Vec3::new(-0.3, -1.0, -0.2), 1.8).with_cast_shadow(true),
        );

        // 60 instances: 15 near (z=-5), 20 mid (z=-18), 15 far (z=-45), 10 behind camera (z=+25).
        let mut inst =
            InstancedMesh::new(SphereGeometry::new(0.4, 24), StandardMaterial::gold(), 60)
                .with_lod_level(12.0, SphereGeometry::new(0.4, 10))
                .with_lod_level(35.0, BoxGeometry::cube(0.7))
                .with_cast_shadow(true);
        for i in 0..60 {
            let x = ((i % 5) as f32 - 2.0) * 0.6;
            let z = if i < 15 {
                -5.0
            } else if i < 35 {
                -18.0
            } else if i < 50 {
                -45.0
            } else {
                25.0
            };
            inst.set_matrix_at(i, Mat4::from_translation(Vec3::new(x, 0.0, z)));
        }
        let node = scene.add_instanced_mesh(inst);

        let camera = PerspectiveCamera::new(0.7, 16.0 / 9.0, 0.1, 150.0)
            .look_at(Vec3::new(0.0, 0.5, 2.0), Vec3::new(0.0, 0.5, -20.0))
            .into_camera();
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        renderer.prepare(&gpu.device, &gpu.queue, &scene, &camera);

        // 50 visible instances bucketed into 3 LOD tiers, 10 behind-camera instances culled.
        assert_eq!(renderer.stats().instances, 50);
        assert_eq!(renderer.stats().culled_meshes, 10);

        let mut tier_counts = [0_u32; 3];
        for draw in &renderer.opaque_draws {
            if let GeoKey::InstancedLod(_, n, tier) = draw.key
                && n == node
            {
                tier_counts[tier as usize] += draw.range.len() as u32;
            }
        }
        assert_eq!(tier_counts, [15, 20, 15]);

        // Shadow casters must be preserved via the retained GeoKey::Instanced batch.
        assert!(renderer.shadow_count > 0);
        assert!(
            !renderer.shadow_draws[0].is_empty(),
            "multi-LOD InstancedMesh shadow draws must be preserved"
        );

        // Second frame reuses persistent scratch buffers and renders cleanly to an offscreen target.
        let cap_before: Vec<usize> = renderer
            .instanced
            .lod_buckets
            .iter()
            .map(Vec::capacity)
            .collect();
        renderer.prepare(&gpu.device, &gpu.queue, &scene, &camera);
        let cap_after: Vec<usize> = renderer
            .instanced
            .lod_buckets
            .iter()
            .map(Vec::capacity)
            .collect();
        assert_eq!(cap_before, cap_after);

        let target = OffscreenTarget::new(&gpu.device, 64, 64, TargetFormats::default());
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        renderer.encode_into(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &scene,
            &camera,
            &target,
        );
        gpu.queue.submit([encoder.finish()]);
    }
}
