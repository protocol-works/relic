//! What [`Renderer::warm_scene`] adds for a renderer with a colour hook: every pass whose shaders
//! contain the hook and that would otherwise compile when it is first drawn.
//!
//! It depends on the renderer's hook alone and not on [`Scene::color_hook`], so that giving a
//! warmed scene values compiles nothing.

use relic_core::Scene;

use super::Renderer;

/// Hands out what is left of a pipeline budget.
struct Units {
    budget: usize,
    compiled: usize,
    remaining: usize,
}

impl Units {
    /// Takes one unit for something that is not compiled yet (`cold`). Returns whether to compile
    /// it now.
    fn take(&mut self, cold: bool) -> bool {
        let now = cold && self.compiled < self.budget;
        self.compiled += usize::from(now);
        self.remaining += usize::from(cold && !now);
        now
    }
}

impl Renderer {
    /// Compiles at most `budget` of the passes that `scene` uses, on this thread, and returns how
    /// many it compiled and how many are left. Does nothing without a hook, nor for both eyes in
    /// one pass, which draws none of these.
    pub(super) fn warm_hooked_passes(
        &mut self,
        device: &wgpu::Device,
        scene: &Scene,
        budget: usize,
    ) -> (usize, usize) {
        if self.color_hook.is_none() || self.multiview_mask.is_some() {
            return (0, 0);
        }
        let formats = self.formats;
        let hook = self.color_hook.as_ref();
        let mut units = Units {
            budget,
            compiled: 0,
            remaining: 0,
        };
        if units.take(!scene.ribbons().is_empty() && self.ribbons.is_none()) {
            let capacity = self.ribbon_vertex_capacity;
            let camera = &self.camera_binding;
            self.ribbons = Some(crate::RibbonPass::with_hook(
                device, camera, formats, capacity, hook,
            ));
        }
        #[cfg(feature = "wide-lines")]
        if units.take(!self.wide_lines.is_warm() && scene.lines().iter().any(|l| l.width > 0.0)) {
            self.wide_lines.warm(device, formats, hook);
        }
        #[cfg(feature = "decals")]
        if units.take(!scene.decals().is_empty() && !self.decals.is_warm(formats)) {
            self.decals.ensure_pass(device, formats, hook);
        }
        if units.take(!scene.vfx_emitters().is_empty() && !self.vfx.is_warm(formats)) {
            self.vfx.warm(device, formats, hook);
        }
        #[cfg(feature = "reflector")]
        if units.take(!scene.reflectors().is_empty() && !self.offscreen.is_mirror_pass_warm()) {
            self.offscreen.warm_mirror_pass(device, formats, hook);
        }
        #[cfg(feature = "terrain-clipmaps")]
        if units.take(self.terrain.is_none() && scene.terrain.as_ref().is_some_and(|t| t.active()))
        {
            self.terrain = Some(crate::terrain::TerrainPass::with_hook(
                device, formats, hook,
            ));
        }
        if units.take(
            self.deformable.is_none()
                && scene
                    .deformable_surface()
                    .is_some_and(|d| d.config().enabled),
        ) {
            self.deformable = Some(crate::deformable::DeformableSurfacePass::with_hook(
                device, formats, hook,
            ));
        }
        #[cfg(feature = "grass-blades")]
        if units.take(self.grass.is_none() && scene.grass.as_ref().is_some_and(|g| g.active())) {
            self.grass = Some(crate::grass::GrassPass::with_hook(device, formats, hook));
        }
        #[cfg(feature = "dust-motes")]
        if units.take(
            self.dust_motes.is_none() && scene.dust_motes.as_ref().is_some_and(|m| m.active()),
        ) {
            self.dust_motes = Some(crate::dust_motes::DustMotesPass::with_hook(
                device, formats, hook,
            ));
        }
        #[cfg(feature = "dynamic-gi")]
        if units.take(
            self.dynamic_gi.is_none() && scene.dynamic_gi.as_ref().is_some_and(|g| g.active()),
        ) {
            self.dynamic_gi = Some(crate::dynamic_gi::DynamicGiPass::with_hook(
                device, formats, hook,
            ));
        }
        if units
            .take(self.restir_di.is_none() && scene.restir_di.as_ref().is_some_and(|r| r.active()))
        {
            self.restir_di = Some(crate::restir_di::RestirDiPass::with_hook(
                device, formats, hook,
            ));
        }
        if units.take(
            self.sdf_shadows.is_none()
                && scene
                    .global_sdf
                    .as_ref()
                    .is_some_and(|v| v.config.sanitized().active()),
        ) {
            self.sdf_shadows = Some(crate::SdfShadowsPass::with_hook(device, formats, hook));
        }
        #[cfg(feature = "water")]
        if units.take(self.spectral_caustics.is_none() && scene.caustics_active()) {
            self.spectral_caustics = Some(crate::caustics::SpectralCausticsPass::with_hook(
                device, formats, hook,
            ));
        }
        #[cfg(feature = "vat")]
        self.warm_hooked_vat(device, scene, &mut units);
        #[cfg(feature = "meshlets")]
        self.warm_hooked_meshlets(device, scene, &mut units);
        (units.compiled, units.remaining)
    }

    /// One unit for each lit pipeline that the vertex-animated meshes of `scene` are drawn with,
    /// near and far.
    #[cfg(feature = "vat")]
    fn warm_hooked_vat(&mut self, device: &wgpu::Device, scene: &Scene, units: &mut Units) {
        let mut seen = std::collections::HashSet::new();
        for entry in scene.vat_meshes() {
            if entry.material.wireframe {
                continue;
            }
            let mut key = super::pipeline_key::mesh_pipeline_key(&entry.material);
            key.double_sided = entry.is_double_sided();
            let profile = super::vat_encode::vat_fragment_profile_for_entry(entry, key);
            for mode in [crate::VatEvalMode::Bicubic, crate::VatEvalMode::Bilinear] {
                if !seen.insert((key, mode, profile)) {
                    continue;
                }
                let pass = self.vat_pass.as_ref();
                if !units.take(pass.is_none_or(|pass| !pass.has_pipeline(key, mode, profile))) {
                    continue;
                }
                let (formats, shared) = (self.formats, self.mesh_shared.resources());
                self.vat_pass
                    .get_or_insert_with(|| {
                        crate::VatMeshPass::with_shared_resources(device, formats, shared.clone())
                    })
                    .warm_pipeline(key, mode, profile);
            }
        }
    }

    /// One unit for each lit pipeline that the meshlet DAG meshes of `scene` are drawn with.
    #[cfg(feature = "meshlets")]
    fn warm_hooked_meshlets(&mut self, device: &wgpu::Device, scene: &Scene, units: &mut Units) {
        let mut seen = std::collections::HashSet::new();
        for entry in scene.meshlet_meshes() {
            let mut key = super::pipeline_key::mesh_pipeline_key(&entry.material);
            key.double_sided = entry.is_double_sided();
            let solid = super::pipeline_key::is_solid_opaque(&entry.material, key, 0.0);
            if !seen.insert((key, solid)) {
                continue;
            }
            let pass = self.meshlet_pass.as_ref();
            if !units.take(pass.is_none_or(|pass| !pass.has_pipeline(key, solid))) {
                continue;
            }
            let (formats, shared) = (self.formats, self.mesh_shared.resources());
            self.meshlet_pass
                .get_or_insert_with(|| {
                    crate::MeshletPass::with_shared_resources(device, formats, shared.clone())
                })
                .warm_pipeline(key, solid);
        }
    }
}

#[cfg(test)]
mod tests {
    use relic_core::glam::Vec3;
    use relic_core::{
        ColorHookValues, Decal, DirectionalLight, Geometry, LineSegments, Mesh, PerspectiveCamera,
        PlaneGeometry, Reflector, RibbonCurve, StandardMaterial, Texture2D,
    };

    use super::*;
    use crate::shader_module::hooked_modules_made_here;
    use crate::{
        ColorHook, ContactShadowConfig, EmbeddedViewport, GpuContext, PostProcessConfig,
        SsaoConfig, TargetFormats, WarmBudget,
    };

    const PLAIN: &str = "fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> { return rgb; }";

    /// Something for every pass that only a renderer with a hook warms.
    fn everything() -> Scene {
        let mut scene = Scene::new();
        let grey = StandardMaterial::new([0.5; 3], 0.0, 0.5);
        let map = scene.add_texture(Texture2D::checkerboard(16, 4, 0xff4020, 0x20ff40));
        scene.directional_light = DirectionalLight::new(Vec3::new(0.3, 1.0, 0.4), 1.0);
        scene.add_mesh(Mesh::new(PlaneGeometry::new(6.0, 6.0), grey));
        scene.add_mesh(Mesh::new(Geometry::Box(Vec3::ONE), grey));
        let [a, b, c] = [-1.0, 0.0, 1.0].map(|x| Vec3::new(x, 1.0, 0.0));
        scene.add_ribbon(RibbonCurve::bezier(a, b, c, 0.2, [1.0; 3], 1.0, 8));
        #[cfg(feature = "wide-lines")]
        scene.add_lines(LineSegments::new(&[[a, c]], [1.0; 4]).with_width_px(4.0));
        #[cfg(not(feature = "wide-lines"))]
        scene.add_lines(LineSegments::new(&[[a, c]], [1.0; 4]));
        scene.add_decal(Decal::new(map).with_size(1.0, 1.0, 1.0));
        scene.add_vfx_emitter(relic_core::VfxEmitter::new(
            relic_core::VfxConfig::sparks().with_burst_count(4),
        ));
        scene.add_reflector(Reflector::new(1.0, 1.0).with_position(Vec3::new(0.0, 0.1, 2.0)));
        #[cfg(feature = "vat")]
        {
            let bounds = relic_core::Aabb::new(Vec3::splat(-1.0), Vec3::splat(1.0));
            let corners = [Vec3::ZERO, Vec3::X, Vec3::Z, Vec3::X + Vec3::Z];
            let grid = relic_core::pack_vat_position_texture(2, 2, bounds, &corners);
            let grid = scene.add_texture(grid);
            let source = relic_core::VatSource::from_texture(grid, 2, 2, bounds);
            // Its shadow pipeline knows nothing of a hook and is never warmed.
            let sheet = relic_core::VatMesh::new(source, grey).with_frustum_culled(false);
            scene.add_vat_mesh(sheet.with_cast_shadow(false));
        }
        #[cfg(feature = "terrain-clipmaps")]
        {
            let ground = std::sync::Arc::new(relic_core::HeightField::procedural(32, 7));
            scene.terrain = Some(relic_core::TerrainConfig::new(ground).with_world_size(100.0));
        }
        #[cfg(feature = "grass-blades")]
        {
            scene.grass = Some(relic_core::GrassFieldConfig::new().with_blade_count(200));
        }
        #[cfg(feature = "dust-motes")]
        {
            scene.dust_motes = Some(relic_core::DustMotesConfig::new());
        }
        #[cfg(feature = "meshlets")]
        {
            let dag = std::sync::Arc::new(relic_core::build_meshlet_dag(&relic_core::box_mesh(
                Vec3::ONE,
            )));
            scene.add_meshlet_mesh(
                relic_core::MeshletMesh::new(dag, grey)
                    .with_cast_shadow(false)
                    .with_frustum_culled(false),
            );
        }
        #[cfg(feature = "dynamic-gi")]
        {
            scene.dynamic_gi = Some(relic_core::DynamicGiConfig::new());
        }
        scene.restir_di = Some(relic_core::RestirDiConfig::new());
        scene.set_deformable_surface(Some(relic_core::DeformableSurfaceField::new(
            relic_core::DeformableSurfaceConfig::fresh_snow().with_resolution(32),
        )));
        #[cfg(feature = "water")]
        {
            scene.set_caustics(Some(relic_core::CausticConfig::new()));
            scene.add_caustic_emitter(relic_core::CausticEmitter::sphere(Vec3::Y, 0.4));
        }
        #[cfg(feature = "atmosphere")]
        scene.set_atmosphere(Some(relic_core::AtmosphereConfig::golden_hour()));
        #[cfg(feature = "volumetric-clouds")]
        {
            scene.volumetric_clouds = Some(relic_core::VolumetricCloudConfig::new());
        }
        #[cfg(feature = "volumetric-fog")]
        {
            scene.set_volumetric_fog(Some(relic_core::VolumetricFogConfig::new()));
        }
        scene
    }

    /// Warms a viewport one pipeline at a time and draws `scene` without values, with them and
    /// without again. Returns the warmed pipelines and what each frame added.
    fn compiled_by_frames(gpu: &GpuContext, hook: Option<ColorHook>) -> (usize, Vec<u32>) {
        let (device, queue) = (&gpu.device, &gpu.queue);
        let config = PostProcessConfig::new()
            .with_ssao(SsaoConfig::default().with_bent_normals(true))
            .with_contact_shadows(ContactShadowConfig::new());
        let formats = TargetFormats::default();
        let mut viewport = EmbeddedViewport::with_formats_and_post(device, formats, Some(config));
        viewport.renderer_mut().set_color_hook(hook);
        let mut scene = everything();

        let budget = WarmBudget::unlimited().with_max_pipelines(1);
        let (mut warmed, mut last) = (0, usize::MAX);
        loop {
            let progress = viewport.warm_scene(device, queue, &scene, budget);
            assert!(progress.compiled_pipelines <= 1);
            assert!(progress.remaining < last || progress.complete, "stuck");
            (warmed, last) = (warmed + progress.compiled_pipelines, progress.remaining);
            if progress.complete {
                break;
            }
        }
        let again = viewport.warm_scene(device, queue, &scene, budget);
        assert_eq!((again.compiled_pipelines, again.complete), (0, true));

        let camera = PerspectiveCamera::new(0.9, 1.0, 0.1, 100.0)
            .look_at(Vec3::new(0.0, 2.5, 6.0), Vec3::ZERO)
            .into_camera();
        let made = hooked_modules_made_here();
        let mut pipelines = viewport.renderer().compiled_pipeline_count();
        let frames = [None, Some(ColorHookValues::EMPTY), None].map(|values| {
            scene.set_color_hook_values(values);
            let mut encoder = device.create_command_encoder(&Default::default());
            let color = formats.color;
            viewport.encode_frame(device, queue, &mut encoder, &scene, &camera, 64, 64, color);
            queue.submit([encoder.finish()]);
            assert_eq!(hooked_modules_made_here(), made, "drawn with {values:?}");
            let now = viewport.renderer().compiled_pipeline_count();
            now - std::mem::replace(&mut pipelines, now)
        });
        (warmed, frames.to_vec())
    }

    #[test]
    fn a_warmed_viewport_compiles_nothing_more_with_a_hook_or_when_a_scene_gets_values() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let (plain, frames) = compiled_by_frames(&gpu, None);
        let hook = ColorHook::new(PLAIN).expect("a valid hook");
        let before = hooked_modules_made_here();
        let (hooked, hooked_frames) = compiled_by_frames(&gpu, Some(hook));
        assert!(hooked_modules_made_here() > before);
        assert!(hooked > plain, "{hooked} and {plain}");
        // The first frame makes a depth pipeline that no warm-up covers, and without a hook also
        // what only a hook warms.
        assert!(
            hooked_frames[0] < frames[0],
            "{hooked_frames:?}, {frames:?}"
        );
        assert_eq!(hooked_frames[1..], [0, 0]);
    }

    #[test]
    fn nothing_is_added_without_a_hook() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        let scene = everything().with_color_hook_values(ColorHookValues::EMPTY);
        assert_eq!(
            renderer.warm_hooked_passes(&gpu.device, &scene, usize::MAX),
            (0, 0)
        );
        assert!(renderer.ribbons.is_none());
    }

    /// Two renderers with the same code share the pipelines of what a caller draws itself.
    #[cfg(feature = "compute")]
    #[test]
    fn particles_and_cloth_of_two_renderers_compile_a_hook_once() {
        use relic_core::glam::Vec2;

        use crate::{ClothParams, ClothPins, GpuParticleParams, GpuParticleSystem, GpuSpringCloth};

        let Ok(gpu) = GpuContext::headless_compute() else {
            return;
        };
        let (device, formats) = (&gpu.device, TargetFormats::default());
        let hooked = || {
            let mut renderer = Renderer::new(device, formats);
            renderer.set_color_hook(Some(ColorHook::new(PLAIN).expect("a valid hook")));
            renderer
        };
        let (first, second) = (hooked(), hooked());
        let params = GpuParticleParams::new();
        let particles = GpuParticleSystem::try_new(device, formats, 4, params);
        let size = Vec2::ONE;
        let (pins, params) = (ClothPins::default(), ClothParams::new());
        let cloth = GpuSpringCloth::try_new(device, formats, 4, 4, size, pins, params);
        let (Some(mut particles), Some(mut cloth)) = (particles, cloth) else {
            return;
        };
        let mut made = |renderer: &Renderer| {
            let before = hooked_modules_made_here();
            particles.set_color_hook(device, renderer.color_hook_binding());
            cloth.set_color_hook(device, renderer.color_hook_binding());
            hooked_modules_made_here() - before
        };
        assert!(made(&first) > 0, "the first one compiles");
        assert_eq!(made(&second), 0, "the second one shares");
        assert_eq!(made(&first), 0, "and back");
    }
}
