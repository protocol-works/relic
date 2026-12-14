//! Material texture resolution: the [`MatTexKey`] of a mesh's maps and lightmap, and the
//! `@group(1)` bind group cached under it.

use std::collections::HashMap;

use glam::Mat4;
use relic_core::{
    Lightmap, LightmapFilter, Scene, SkinnedMeshEntry, StandardMaterial, TextureFilter,
};

use super::{Cached, GeoKey, Renderer};
use crate::mesh::InstanceData;
use crate::skinned::SkinnedDrawUniforms;
use crate::texture::{
    GpuTexture2D, LightmapBinding, LightmapParams, SurfaceDetailBinding, SurfaceDetailParams,
    SurfaceDetailUniform,
};

/// Resolved GPU textures of one `@group(1)` material bind group.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) struct MatTexKey {
    /// `content_id`s of the albedo, normal, roughness, emissive, and AO slots.
    maps: [Option<u64>; 5],
    /// `content_id` of the lightmap and the [`LightmapCache`] slot of its uniform.
    lightmap: Option<(u64, u32)>,
    /// `content_id` of the lightmap's direction texture, when it has one and is bound.
    lightmap_direction: Option<u64>,
    /// The mesh has a lightmap that contributes nothing: its intensity is zero or its texture
    /// is gone. The bind group samples no lightmap texture, but tells the shader that the mesh
    /// is lightmapped, so it does not read the irradiance volume instead.
    lightmap_off: bool,
    /// The material's surface detail, when it has any (see
    /// [`StandardMaterial::has_surface_detail`]).
    detail: Option<DetailKey>,
}

/// The surface detail of a `@group(1)` bind group: its packed detail texture and the
/// [`SurfaceDetailCache`] id of its [`SurfaceDetailUniform`], which the bind group's own uniform
/// holds for its lifetime.
///
/// Detail parameters are expected to stay put: a material whose parameters change gets a new
/// bind group for each value, and the old ones are evicted with the other unused bind groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct DetailKey {
    /// `content_id` of the detail texture, when one is bound.
    texture: Option<u64>,
    /// Id of the uniform's contents in [`SurfaceDetailCache`].
    params: u32,
}

/// Surface-detail uniforms: each distinct [`SurfaceDetailUniform`] gets a small id, so the
/// [`MatTexKey`] that every draw carries stays small, and each bind group with surface detail
/// owns a buffer holding its uniform.
#[derive(Debug, Default)]
pub(super) struct SurfaceDetailCache {
    /// Id of each uniform met, by its bits.
    ids: HashMap<[u32; 16], u32>,
    /// The next id to hand out.
    next: u32,
    /// The uniform buffer of each bind group with surface detail.
    buffers: HashMap<MatTexKey, SurfaceDetailParams>,
}

impl SurfaceDetailCache {
    /// The id of `uniform`, handed out on first sight.
    fn id(&mut self, uniform: &SurfaceDetailUniform) -> u32 {
        let next = &mut self.next;
        *self.ids.entry(uniform.bits()).or_insert_with(|| {
            *next = next.wrapping_add(1);
            *next
        })
    }

    /// The uniform with id `id`.
    fn uniform(&self, id: u32) -> SurfaceDetailUniform {
        let bits = self
            .ids
            .iter()
            .find_map(|(bits, held)| (*held == id).then_some(*bits));
        bits.map(bytemuck::cast).unwrap_or_default()
    }

    /// Drops the buffers of bind groups that are no longer in `live`, and the ids no live bind
    /// group uses.
    pub(super) fn evict<T>(&mut self, live: &HashMap<MatTexKey, T>) {
        self.buffers.retain(|key, _| live.contains_key(key));
        let used: std::collections::HashSet<u32> = live
            .keys()
            .filter_map(|key| key.detail.map(|d| d.params))
            .collect();
        self.ids.retain(|_, id| used.contains(id));
    }
}

/// What a lightmap uniform holds: the bits of its intensity and its filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LightmapUniform {
    intensity: u32,
    filter: LightmapFilter,
}

/// Uniforms of the lightmapped bind groups.
///
/// A bind group is keyed by its textures and a slot, not by its intensity or filter, so a
/// lightmap whose intensity or filter changes keeps its bind group and has its uniform
/// rewritten in place. Meshes that share every texture but differ in either take successive
/// slots, in the order a view meets them.
#[derive(Debug, Default)]
pub(super) struct LightmapCache {
    /// Uniforms met in the view being prepared, per material maps and lightmap texture.
    seen: HashMap<([Option<u64>; 5], u64), Vec<LightmapUniform>>,
    /// The uniform of each lightmapped bind group and what it holds.
    params: HashMap<MatTexKey, (LightmapParams, LightmapUniform)>,
    /// The uniform shared by every bind group whose lightmap is switched off by its intensity.
    off: Option<LightmapParams>,
}

impl LightmapCache {
    /// Starts a view: slots are handed out afresh, and textures the last view did not use are
    /// forgotten.
    pub(super) fn begin_view(&mut self) {
        self.seen.retain(|_, bits| {
            let used = !bits.is_empty();
            bits.clear();
            used
        });
    }

    /// Drops the uniforms of bind groups that are no longer in `live`.
    pub(super) fn evict<T>(&mut self, live: &HashMap<MatTexKey, T>) {
        self.params.retain(|key, _| live.contains_key(key));
    }

    /// The slot of `uniform` among the meshes of this view that share `maps` and `texture`.
    fn slot(&mut self, maps: [Option<u64>; 5], texture: u64, uniform: LightmapUniform) -> u32 {
        let seen = self.seen.entry((maps, texture)).or_default();
        let slot = seen.iter().position(|held| *held == uniform);
        slot.unwrap_or_else(|| {
            seen.push(uniform);
            seen.len() - 1
        }) as u32
    }
}

impl MatTexKey {
    /// Whether the bind group samples a lightmap texture, and so needs lightmap UVs.
    pub(super) fn is_lightmapped(&self) -> bool {
        self.lightmap.is_some()
    }
}

pub(super) const NO_TEXTURES: MatTexKey = MatTexKey {
    maps: [None; 5],
    lightmap: None,
    lightmap_direction: None,
    lightmap_off: false,
    detail: None,
};

impl Renderer {
    /// Uploads the maps of `material` on first use and returns the key of their bind group.
    pub(super) fn resolve_material_textures(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        material: &StandardMaterial,
        frame: u64,
    ) -> MatTexKey {
        self.resolve_mesh_textures(device, queue, scene, material, None, frame)
    }

    /// [`Self::resolve_material_textures`] for a mesh that may also be lit by `lightmap`.
    pub(super) fn resolve_mesh_textures(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        material: &StandardMaterial,
        lightmap: Option<Lightmap>,
        frame: u64,
    ) -> MatTexKey {
        let ids = [
            material.albedo_map,
            material.normal_map,
            material.roughness_map,
            material.emissive_map,
            material.ao_map,
        ];
        let mut tex = NO_TEXTURES;
        for (slot, id) in tex.maps.iter_mut().zip(ids) {
            *slot = self.textures.resolve(device, queue, scene, id, frame);
        }
        if let Some(lightmap) = lightmap.filter(|l| l.intensity > 0.0)
            && let id = Some(lightmap.texture)
            && let Some(map) = self.textures.resolve(device, queue, scene, id, frame)
        {
            // The bicubic read blends bilinear reads, which a nearest-filtered texture lacks.
            let nearest = scene
                .texture(lightmap.texture)
                .is_some_and(|texture| texture.filter() == TextureFilter::Nearest);
            let uniform = LightmapUniform {
                intensity: lightmap.intensity.to_bits(),
                filter: if nearest {
                    LightmapFilter::Texture
                } else {
                    lightmap.filter
                },
            };
            tex.lightmap = Some((map, self.lightmaps.slot(tex.maps, map, uniform)));
            tex.lightmap_direction = lightmap
                .direction
                .and_then(|id| self.textures.resolve(device, queue, scene, Some(id), frame));
            // Whether a direction is bound is part of the key, so it never changes for a uniform.
            let directional = tex.lightmap_direction.is_some();
            let (params, held) = self.lightmaps.params.entry(tex).or_insert_with(|| {
                let params = LightmapParams::new(device, lightmap.intensity);
                params.set_filter(queue, uniform.filter);
                params.set_directional(queue, directional);
                (params, uniform)
            });
            if held.intensity != uniform.intensity {
                params.set_intensity(queue, lightmap.intensity);
            }
            if held.filter != uniform.filter {
                params.set_filter(queue, uniform.filter);
            }
            *held = uniform;
        }
        if material.has_surface_detail() {
            let detail = material.detail_map.filter(|d| d.is_active());
            let texture = detail.and_then(|d| {
                self.textures
                    .resolve(device, queue, scene, Some(d.texture), frame)
            });
            // Parallax reads the height from the normal map's alpha.
            let parallax = material.parallax.filter(|_| tex.maps[1].is_some());
            let uniform = SurfaceDetailUniform::new(detail, texture.is_some(), parallax);
            tex.detail = Some(DetailKey {
                texture,
                params: self.surface_details.id(&uniform),
            });
        }
        if lightmap.is_some() && tex.lightmap.is_none() {
            tex.lightmap_off = true;
            let off = &mut self.lightmaps.off;
            off.get_or_insert_with(|| LightmapParams::new(device, 0.0));
        }
        if tex == NO_TEXTURES {
            return tex;
        }
        let textures = &self.textures;
        let lightmap_params = &self.lightmaps.params;
        let lightmap_off = self.lightmaps.off.as_ref().filter(|_| tex.lightmap_off);
        let defaults = &self.mesh_shared.resources().defaults;
        let detail_params = &mut self.surface_details;
        let entry = self.material_bgs.entry(tex).or_insert_with(|| {
            let sampler = tex
                .maps
                .iter()
                .find_map(|k| textures.get(*k))
                .map(GpuTexture2D::sampler);
            let maps = tex.maps.map(|k| textures.get(k).map(GpuTexture2D::view));
            let lightmap = tex.lightmap.and_then(|(key, _)| {
                let (params, _) = lightmap_params.get(&tex)?;
                let binding = LightmapBinding::new(textures.get(Some(key))?, params);
                let direction = textures.get(tex.lightmap_direction);
                Some(direction.map_or(binding, |d| binding.with_direction(d)))
            });
            let off = lightmap_off.map(|p| LightmapBinding::new(&defaults.white_linear, p));
            let lightmap = lightmap.or(off);
            let detail = tex.detail.map(|key| {
                let uniform = detail_params.uniform(key.params);
                let params = detail_params
                    .buffers
                    .entry(tex)
                    .or_insert_with(|| SurfaceDetailParams::new(device, &uniform));
                let binding = SurfaceDetailBinding::new(params);
                match textures.get(key.texture) {
                    Some(texture) => binding.with_detail(texture),
                    None => binding,
                }
            });
            Cached::new(
                defaults
                    .create_surface_material_bind_group(device, sampler, maps, lightmap, detail),
                frame,
            )
        });
        entry.last_used = frame;
        tex
    }

    /// Places `instance` in its `lightmap` and gives the batch `key` the lightmap UV stream
    /// that instance reads.
    pub(super) fn lightmapped_instance(
        &mut self,
        device: &wgpu::Device,
        key: GeoKey,
        instance: InstanceData,
        lightmap: Option<Lightmap>,
    ) -> InstanceData {
        let Some(lightmap) = lightmap else {
            return instance;
        };
        if let Some(batch) = self.batches.get_mut(&key) {
            batch.pass.ensure_lightmap_uvs(device, &batch.mesh);
        }
        instance.with_lightmap_transform(lightmap.uv_scale, lightmap.uv_offset)
    }

    /// The draw uniforms and material bind group key of the skinned mesh `entry`, uploaded as
    /// `mesh_id`. A lightmapped entry also gets its lightmap UV stream.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn skinned_surface(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        entry: &SkinnedMeshEntry,
        joint_matrices: &[Mat4],
        mesh_id: u64,
        frame: u64,
    ) -> (SkinnedDrawUniforms, MatTexKey) {
        let material = &entry.material;
        let uniforms = SkinnedDrawUniforms::from_standard_material(joint_matrices, material)
            .with_receive_shadow(entry.receive_shadow);
        let tex = self.resolve_mesh_textures(device, queue, scene, material, entry.lightmap, frame);
        let Some(lightmap) = entry.lightmap.filter(|_| tex.is_lightmapped()) else {
            return (uniforms, tex);
        };
        if let Some(pass) = &mut self.skinned_pass {
            pass.ensure_lightmap_uvs(device, mesh_id, &entry.base_mesh);
        }
        let uniforms = uniforms.with_lightmap_transform(lightmap.uv_scale, lightmap.uv_offset);
        (uniforms, tex)
    }
}

/// Headless drawing shared by the GPU tests of this module and its siblings.
#[cfg(test)]
pub(super) mod test_support {
    use relic_core::glam::Vec3;
    use relic_core::{OrthographicCamera, Scene};

    use super::Renderer;
    use crate::{GpuContext, OffscreenTarget, TargetFormats};

    /// A headless GPU, or `None` (with a note) where there is no adapter.
    pub(in crate::renderer) fn gpu() -> Option<GpuContext> {
        GpuContext::headless()
            .inspect_err(|e| eprintln!("skipping GPU test: {e}"))
            .ok()
    }

    /// Renders `scene` once, looking straight down at the origin.
    pub(in crate::renderer) fn draw(gpu: &GpuContext, renderer: &mut Renderer, scene: &Scene) {
        let target = OffscreenTarget::new(&gpu.device, 64, 64, TargetFormats::default());
        let camera = OrthographicCamera::new(1.0, 1.0, 0.1, 25.0).look_at_with_up(
            Vec3::new(0.0, 6.0, 0.0),
            Vec3::ZERO,
            Vec3::NEG_Z,
        );
        renderer.render(&gpu.device, &gpu.queue, scene, &camera, &target);
    }
}

#[cfg(test)]
mod tests {
    use relic_core::{Lightmap, Scene, Skeleton, SkinnedMesh, Texture2D, plane_mesh};

    use super::test_support::{draw, gpu};
    use super::*;

    #[test]
    fn a_skinned_mesh_gets_a_lightmap_uv_stream_only_once_it_is_lightmapped() {
        let Some(gpu) = gpu() else { return };
        let mut renderer = Renderer::new(&gpu.device, crate::TargetFormats::default());
        let mut scene = Scene::new();
        let map = Lightmap::new(scene.add_texture(Texture2D::from_rgba8(1, 1, vec![255; 4])));
        // A second UV set alone must not cost a stream.
        let mesh = plane_mesh(2.0, 2.0).with_lightmap_uvs(vec![[0.5, 0.5]; 4]);
        let node = scene.add_skinned_mesh(
            SkinnedMesh::new(
                mesh,
                vec![[0; 4]; 4],
                vec![[1.0, 0.0, 0.0, 0.0]; 4],
                Skeleton::new(Vec::new(), Vec::new()),
                StandardMaterial::default(),
            )
            .with_frustum_culled(false),
        );
        let streams = |renderer: &Renderer| {
            let pass = renderer.skinned_pass.as_ref();
            pass.map_or(0, crate::SkinnedMeshPass::lightmap_uv_stream_count)
        };

        draw(&gpu, &mut renderer, &scene);
        assert_eq!(streams(&renderer), 0, "no stream without a lightmap");

        // A lightmap switched off by its intensity is no lightmap either.
        for (intensity, expected) in [(0.0, 0), (1.0, 1)] {
            if let Some(mut node) = scene.node_mut_by_id(node) {
                node.set_lightmap(Some(map.with_intensity(intensity)));
            }
            draw(&gpu, &mut renderer, &scene);
            assert_eq!(streams(&renderer), expected, "intensity {intensity}");
        }
    }

    const MAPS: [Option<u64>; 5] = [Some(7), None, None, None, None];

    /// The uniform of a lightmap at `intensity` read through its texture's filter.
    fn uniform(intensity: f32) -> LightmapUniform {
        LightmapUniform {
            intensity: intensity.to_bits(),
            filter: LightmapFilter::Texture,
        }
    }

    #[test]
    fn a_changed_intensity_takes_the_same_slot_in_the_next_view() {
        let mut cache = LightmapCache::default();
        cache.begin_view();
        assert_eq!(cache.slot(MAPS, 1, uniform(1.0)), 0);
        // Asked again within the view, an intensity keeps its slot.
        assert_eq!(cache.slot(MAPS, 1, uniform(1.0)), 0);

        // A fading lightmap brings a new value every frame; it must reuse slot 0, and with it
        // the bind group and uniform of the frame before.
        for frame in 1..100_u32 {
            cache.begin_view();
            let faded = uniform(1.0 + frame as f32 * 0.01);
            assert_eq!(cache.slot(MAPS, 1, faded), 0, "frame {frame}");
        }
    }

    #[test]
    fn meshes_that_differ_only_in_intensity_take_successive_slots() {
        let mut cache = LightmapCache::default();
        cache.begin_view();
        assert_eq!(cache.slot(MAPS, 1, uniform(1.0)), 0);
        assert_eq!(cache.slot(MAPS, 1, uniform(4.0)), 1);
        assert_eq!(cache.slot(MAPS, 1, uniform(1.0)), 0);
        // Another lightmap texture, or other material maps, count their own slots.
        assert_eq!(cache.slot(MAPS, 2, uniform(4.0)), 0);
        assert_eq!(cache.slot([None; 5], 1, uniform(4.0)), 0);
        // So does a lightmap read with another filter, as the filter lives in the uniform too.
        let bicubic = LightmapUniform {
            filter: LightmapFilter::Bicubic,
            ..uniform(1.0)
        };
        assert_eq!(cache.slot(MAPS, 1, bicubic), 2);
    }

    #[test]
    fn surface_detail_ids_follow_the_uniform_and_the_live_bind_groups() {
        let mut cache = SurfaceDetailCache::default();
        let shallow = SurfaceDetailUniform {
            parallax: [0.02, 8.0, 32.0, 0.0],
            ..SurfaceDetailUniform::default()
        };
        let mut deep = shallow;
        deep.parallax[0] = 0.05;
        let (a, b) = (cache.id(&shallow), cache.id(&deep));
        assert_ne!(a, b, "different parameters, different bind groups");
        assert_eq!(cache.id(&shallow), a, "the same parameters share one");
        assert_eq!(cache.uniform(b), deep);

        // Only the id a live bind group still uses is kept.
        let live_key = MatTexKey {
            detail: Some(DetailKey {
                texture: None,
                params: a,
            }),
            ..NO_TEXTURES
        };
        let live = HashMap::from([(live_key, ())]);
        cache.evict(&live);
        assert_eq!(cache.ids.len(), 1);
        assert_eq!(cache.uniform(a), shallow);
    }

    #[test]
    fn textures_a_view_did_not_use_are_forgotten() {
        let mut cache = LightmapCache::default();
        cache.begin_view();
        cache.slot(MAPS, 1, uniform(1.0));
        cache.slot(MAPS, 2, uniform(1.0));
        assert_eq!(cache.seen.len(), 2);

        // The next view uses only the first texture; the view after that starts without the
        // second, so the table follows the scene instead of growing with its history.
        cache.begin_view();
        cache.slot(MAPS, 1, uniform(1.0));
        cache.begin_view();
        assert_eq!(cache.seen.len(), 1);
        assert!(cache.seen.contains_key(&(MAPS, 1)));
    }
}
