//! What temporal anti-aliasing needs to know beyond the scene's entries: whether the scene-wide
//! state changed since the last frame (scene time, morph weights, lights, fog, background,
//! environment, irradiance volume, box bevel, values of a colour hook), whether the scene holds geometry that animates
//! without motion vectors (skinned and VAT meshes), and the settings of the post stages that run
//! before the resolve. The entries themselves (meshes, materials, textures, instances, sprites,
//! lines, points, ribbons, mirrors, water, offscreen views, placements) are compared by the
//! renderer's content watch.

use relic_core::{
    AmbientLight, AtmosphereConfig, ColorHookValues, DirectionalLight, DiscAreaLight,
    EnvironmentConfig, Fog, HemisphereLight, PointLight, RectAreaLight, Scene, SpotLight,
    TubeAreaLight,
};
#[cfg(feature = "volumetric-fog")]
use relic_core::{FogVolume, VolumetricFogConfig};

#[cfg(feature = "pbr-sss")]
use super::SubsurfaceConfig;
use super::{
    BokehConfig, ContactShadowConfig, FroxelFogConfig, LightShaftConfig, PostProcessConfig,
    RadianceCascadesConfig, SdfReflectionsConfig, SsaoConfig, SsrConfig, TaaConfig, TsrPreset,
};

#[derive(Clone, Copy, Debug, PartialEq)]
struct TsrAccumUpstream {
    enabled: bool,
    preset: TsrPreset,
    jitter_phase_count: u32,
    history_clamp_gamma: f32,
    disocclusion_boost: f32,
}

/// The settings of the post stages whose output the resolve accumulates: ambient occlusion,
/// contact shadows, Radiance Cascades, screen-space reflections, light shafts and depth of field
/// run before it, and TAA's own. Bloom, tone mapping, exposure, the outline, FXAA, SMAA, film
/// grain and the vignette run after it on the resolved image and are left out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct UpstreamConfig {
    ssao: SsaoConfig,
    contact_shadows: ContactShadowConfig,
    #[cfg(feature = "pbr-sss")]
    subsurface: SubsurfaceConfig,
    radiance_cascades: Option<RadianceCascadesConfig>,
    ssr: SsrConfig,
    sdf_reflections: SdfReflectionsConfig,
    light_shafts: LightShaftConfig,
    froxel_fog: Option<FroxelFogConfig>,
    bokeh: BokehConfig,
    taa: TaaConfig,
    tsr: TsrAccumUpstream,
}

impl UpstreamConfig {
    pub(super) fn of(config: &PostProcessConfig) -> Self {
        // Exhaustive, so a new stage has to be placed on one side of the resolve.
        let PostProcessConfig {
            ssao,
            bloom: _,
            tone_mapping: _,
            exposure: _,
            fxaa: _,
            outline: _,
            contact_shadows,
            ssr,
            sdf_reflections,
            light_shafts,
            bokeh,
            smaa: _,
            taa,
            tsr,
            upscale: _,
            film_grain: _,
            vignette: _,
            froxel_fog,
            radiance_cascades,
            hdr_compact: _,
            #[cfg(feature = "postfx-cinematic")]
                cinematic: _,
            #[cfg(feature = "lens-flare")]
                lens_flare: _,
            #[cfg(feature = "pbr-sss")]
            subsurface,
            #[cfg(feature = "weather-rain")]
                rain: _,
        } = *config;
        Self {
            ssao,
            contact_shadows,
            #[cfg(feature = "pbr-sss")]
            subsurface,
            radiance_cascades,
            ssr,
            sdf_reflections,
            light_shafts,
            froxel_fog,
            bokeh,
            taa,
            tsr: TsrAccumUpstream {
                enabled: tsr.enabled,
                preset: tsr.preset,
                jitter_phase_count: tsr.jitter_phase_count,
                history_clamp_gamma: tsr.history_clamp_gamma,
                disocclusion_boost: tsr.disocclusion_boost,
            },
        }
    }
}

/// History clipping while anything moves or changes, or while the scene holds geometry that
/// animates without motion vectors: a tight variance box inside the neighbourhood's bounds, with
/// luminance weighting against fireflies.
pub(super) const MOVING_CLIP: [f32; 4] = [1.25, 1.0, 1.0, 0.0];
/// History clipping while everything holds still: a wider box, so detail thinner than a pixel
/// (which lands in a different pixel every jittered frame) keeps more of its accumulated
/// coverage, and a plain mean, so HDR highlights keep their energy.
pub(super) const STILL_CLIP: [f32; 4] = [4.0, 0.0, 0.0, 0.0];

/// The resolve's `clip` uniform: `[box size in standard deviations, clip to the neighbourhood's
/// bounds, firefly suppression, fade share]`; the stage sets the fade share. `changing` is
/// camera or object motion or a content change this frame; `unvectored` is geometry in the
/// scene that may animate without motion vectors.
#[must_use]
pub(super) fn clip_params(changing: bool, unvectored: bool) -> [f32; 4] {
    if changing || unvectored {
        MOVING_CLIP
    } else {
        STILL_CLIP
    }
}

/// What [`SceneWatch::observe`] found in one frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SceneChange {
    /// The scene-wide state changed since the last frame.
    pub(super) changed: bool,
    /// The scene has skinned or VAT meshes, which animate without motion vectors.
    pub(super) unvectored: bool,
}

/// The last frame's values of what [`SceneChange::changed`] compares. The light lists are kept
/// in buffers that are only rewritten when they change, so a still scene allocates nothing.
#[derive(Debug, Default)]
pub(super) struct SceneWatch {
    seen: bool,
    time: u32,
    morphs: u64,
    background: [u32; 3],
    clear_color: Option<[u32; 3]>,
    /// The values that the renderer's colour hook reads: none without a hook.
    color_hook: Option<ColorHookValues>,
    environment_intensity: u32,
    studio_fill_intensity: u32,
    multi_scattering_ggx: bool,
    box_bevel: u32,
    /// [`Scene::environment`], compared by `EnvironmentConfig::draws_like`.
    environment: Option<EnvironmentConfig>,
    atmosphere: Option<AtmosphereConfig>,
    /// Content id and intensity of [`Scene::irradiance_volume`].
    irradiance: Option<(u64, u32)>,
    ambient: Option<AmbientLight>,
    hemisphere: Option<HemisphereLight>,
    directional: Option<DirectionalLight>,
    #[cfg(feature = "virtual-shadows")]
    virtual_shadows: Option<relic_core::VirtualShadowConfig>,
    restir_di: Option<relic_core::RestirDiConfig>,
    global_sdf: Option<(u64, relic_core::GlobalSdfConfig)>,
    surface_cache: Option<relic_core::SurfaceCacheConfig>,
    surface_proxies: Vec<relic_core::SurfaceProxy>,
    fog: Option<Fog>,
    extra_directional: Vec<DirectionalLight>,
    points: Vec<PointLight>,
    spots: Vec<SpotLight>,
    areas: Vec<RectAreaLight>,
    disc_areas: Vec<DiscAreaLight>,
    tube_areas: Vec<TubeAreaLight>,
    #[cfg(feature = "volumetric-fog")]
    volumetric_fog: Option<VolumetricFogConfig>,
    #[cfg(feature = "volumetric-fog")]
    fog_volumes: Vec<FogVolume>,
    caustics: Option<relic_core::CausticConfig>,
    caustic_emitters: Vec<relic_core::CausticEmitter>,
    oit_mode: relic_core::OitMode,
}

/// Stores `current` into `kept` and returns whether it differed.
fn update_list<T: Copy + PartialEq>(kept: &mut Vec<T>, current: &[T]) -> bool {
    if kept.as_slice() == current {
        return false;
    }
    kept.clear();
    kept.extend_from_slice(current);
    true
}

/// Stores `current` into `kept` and returns whether it differed.
fn update<T: PartialEq>(kept: &mut T, current: T) -> bool {
    let changed = *kept != current;
    *kept = current;
    changed
}

impl SceneWatch {
    /// Forgets the last frame, so the next one reports no change.
    pub(super) fn reset(&mut self) {
        self.seen = false;
    }

    /// Compares `scene`, drawn with or without a colour hook (`hooked`), with the last observed
    /// frame.
    pub(super) fn observe(&mut self, scene: &Scene, hooked: bool) -> SceneChange {
        let fold = |hash: u64, generation: u64| {
            hash.wrapping_mul(0x0100_0000_01b3).wrapping_add(generation)
        };
        let morphs = scene
            .meshes()
            .iter()
            .filter(|entry| entry.has_active_morphs())
            .map(|entry| entry.morph_generation)
            .chain(scene.skinned_meshes().iter().map(|e| e.morph_generation))
            .fold(0_u64, fold);
        let irradiance = scene
            .irradiance_volume
            .as_ref()
            .map(|volume| (volume.content_id(), volume.intensity.to_bits()));
        let mut changed = false;
        changed |= update(&mut self.time, scene.time.to_bits());
        changed |= update(&mut self.morphs, morphs);
        changed |= update(&mut self.background, scene.background.map(f32::to_bits));
        let clear_color = scene.clear_color.map(|c| c.map(f32::to_bits));
        changed |= update(&mut self.clear_color, clear_color);
        changed |= update(&mut self.color_hook, scene.color_hook.filter(|_| hooked));
        changed |= update(
            &mut self.environment_intensity,
            scene.environment_intensity.to_bits(),
        );
        changed |= update(
            &mut self.studio_fill_intensity,
            scene.studio_fill_intensity.to_bits(),
        );
        changed |= update(&mut self.multi_scattering_ggx, scene.multi_scattering_ggx);
        changed |= update(&mut self.box_bevel, scene.box_bevel.to_bits());
        changed |= match (&mut self.environment, &scene.environment) {
            (Some(kept), Some(env)) if kept.draws_like(env) => false,
            (None, None) => false,
            (kept, env) => {
                kept.clone_from(env);
                true
            }
        };
        changed |= update(&mut self.atmosphere, scene.atmosphere);
        changed |= update(&mut self.irradiance, irradiance);
        changed |= update(&mut self.ambient, Some(scene.ambient_light));
        changed |= update(&mut self.hemisphere, scene.hemisphere_light);
        changed |= update(&mut self.directional, Some(scene.directional_light));
        #[cfg(feature = "virtual-shadows")]
        {
            changed |= update(&mut self.virtual_shadows, scene.virtual_shadows().copied());
        }
        changed |= update(&mut self.restir_di, scene.restir_di);
        let global_sdf = scene
            .global_sdf
            .as_ref()
            .map(|v| (v.content_id(), v.config));
        changed |= update(&mut self.global_sdf, global_sdf);
        changed |= update(&mut self.surface_cache, scene.surface_cache);
        changed |= update_list(&mut self.surface_proxies, scene.surface_proxies());
        changed |= update(&mut self.fog, scene.fog);
        changed |= update_list(
            &mut self.extra_directional,
            scene.extra_directional_lights(),
        );
        changed |= update_list(&mut self.points, scene.point_lights());
        changed |= update_list(&mut self.spots, scene.spot_lights());
        changed |= update_list(&mut self.areas, scene.rect_area_lights());
        changed |= update_list(&mut self.disc_areas, scene.disc_area_lights());
        changed |= update_list(&mut self.tube_areas, scene.tube_area_lights());
        #[cfg(feature = "volumetric-fog")]
        {
            changed |= update(&mut self.volumetric_fog, scene.volumetric_fog);
            changed |= update_list(&mut self.fog_volumes, scene.fog_volumes());
        }
        changed |= update(&mut self.caustics, scene.caustics);
        changed |= update_list(&mut self.caustic_emitters, scene.caustic_emitters());
        changed |= update(&mut self.oit_mode, scene.oit_mode);
        let first = !std::mem::replace(&mut self.seen, true);
        SceneChange {
            changed: changed && !first,
            unvectored: !scene.skinned_meshes().is_empty() || !scene.vat_meshes().is_empty(),
        }
    }
}

#[cfg(test)]
mod tests {
    use relic_core::glam::Vec3;
    use relic_core::{BoxGeometry, Mesh, Skeleton, SkinnedMesh, StandardMaterial, sphere_mesh};

    use super::*;

    #[test]
    fn only_settings_of_stages_before_the_resolve_count() {
        let base = PostProcessConfig::new().with_taa(TaaConfig::new());
        let of = |config: PostProcessConfig| UpstreamConfig::of(&config);
        let mut after = base;
        after.exposure *= 2.0;
        after.bloom.intensity *= 2.0;
        after.fxaa = !after.fxaa;
        assert_eq!(
            of(base),
            of(after),
            "tone mapping and bloom run on the resolved image"
        );
        let mut ssao = base;
        ssao.ssao.intensity *= 2.0;
        assert_ne!(of(base), of(ssao));
        let mut focus = base;
        focus.bokeh.focus_distance *= 0.5;
        assert_ne!(of(base), of(focus));
    }

    #[test]
    fn the_clip_is_tight_whenever_anything_moves_changes_or_animates_without_vectors() {
        assert_eq!(clip_params(false, false), STILL_CLIP);
        assert_eq!(clip_params(true, false), MOVING_CLIP);
        assert_eq!(clip_params(false, true), MOVING_CLIP);
        assert_eq!(clip_params(true, true), MOVING_CLIP);
    }

    #[test]
    fn time_light_and_fog_edits_are_changes_and_an_unchanged_frame_is_not() {
        let mut scene = Scene::new();
        scene.add_mesh(Mesh::new(
            BoxGeometry::new(1.0, 1.0, 1.0),
            StandardMaterial::default(),
        ));
        let mut watch = SceneWatch::default();
        assert_eq!(
            watch.observe(&scene, true),
            SceneChange::default(),
            "first frame"
        );
        assert!(!watch.observe(&scene, true).changed, "nothing changed");

        scene.time += 1.0 / 60.0;
        assert!(watch.observe(&scene, true).changed, "time-driven animation");
        assert!(!watch.observe(&scene, true).changed);

        scene.add_point_light(PointLight::new(Vec3::Y, 0xffffff, 2.0, 10.0));
        assert!(watch.observe(&scene, true).changed, "a new light");
        assert!(!watch.observe(&scene, true).changed);

        scene.directional_light.intensity *= 2.0;
        assert!(watch.observe(&scene, true).changed, "a brighter sun");

        scene.fog = Some(Fog::new(0x000000, 1.0, 10.0));
        assert!(watch.observe(&scene, true).changed, "fog");
        assert!(!watch.observe(&scene, true).changed);

        scene.set_atmosphere(Some(AtmosphereConfig::golden_hour()));
        assert!(watch.observe(&scene, true).changed, "procedural atmosphere");
        assert!(!watch.observe(&scene, true).changed);

        scene.set_clear_color(Some([0.5; 3]));
        assert!(watch.observe(&scene, true).changed, "clear colour");
        assert!(!watch.observe(&scene, true).changed);

        watch.reset();
        scene.time += 1.0;
        assert!(
            !watch.observe(&scene, true).changed,
            "a reset forgets the last frame"
        );
    }

    #[test]
    fn values_count_only_with_a_hook_and_settle_even_if_they_are_not_numbers() {
        let mut scene = Scene::new();
        let mut watch = SceneWatch::default();
        watch.observe(&scene, true);
        for value in [1.0, 2.0, f32::NAN] {
            scene.set_color_hook_values(Some(ColorHookValues::new([[value; 4]])));
            assert!(watch.observe(&scene, true).changed, "values of {value}");
            assert!(!watch.observe(&scene, true).changed, "still {value}");
        }
        assert!(watch.observe(&scene, false).changed, "the hook is gone");
        scene.set_color_hook_values(Some(ColorHookValues::EMPTY));
        assert!(!watch.observe(&scene, false).changed, "nothing reads them");
        assert!(watch.observe(&scene, true).changed, "a hook without values");
        scene.set_color_hook_values(None);
        assert!(watch.observe(&scene, true).changed, "values taken away");
    }

    #[test]
    fn skinned_meshes_count_as_animating_without_motion_vectors_but_not_as_a_change() {
        let mut scene = Scene::new();
        let mut watch = SceneWatch::default();
        watch.observe(&scene, true);
        assert!(!watch.observe(&scene, true).unvectored);
        let mesh = sphere_mesh(1.0, 8, 8);
        let count = mesh.vertices.len();
        scene.add_skinned_mesh(SkinnedMesh::new(
            mesh,
            vec![[0; 4]; count],
            vec![[1.0, 0.0, 0.0, 0.0]; count],
            Skeleton::new(Vec::new(), Vec::new()),
            StandardMaterial::default(),
        ));
        let seen = watch.observe(&scene, true);
        assert!(
            seen.unvectored,
            "tight clip while skinned meshes are in the scene"
        );
        assert!(
            !seen.changed,
            "but their presence alone lets accumulation converge"
        );
    }
}
