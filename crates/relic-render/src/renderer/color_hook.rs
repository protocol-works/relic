//! The renderer's half of the colour hook: installing it, writing its block for each view, and
//! rebuilding the passes whose shaders contain it.

use std::sync::Arc;

use relic_core::{ColorHookValues, Scene};

use super::Renderer;
use crate::color_hook::{ColorHook, ColorHookBinding};
use crate::mesh::SharedMeshPipelines;
use crate::post::{EffectComposer, HookedScene};

/// What a view of `scene` is cleared to. A colour hook does not change it.
pub(super) fn clear_color(scene: &Scene) -> wgpu::Color {
    let [r, g, b] = scene.clear_color.unwrap_or(scene.background);
    wgpu::Color {
        r: f64::from(r),
        g: f64::from(g),
        b: f64::from(b),
        a: 1.0,
    }
}

impl Renderer {
    /// Installs, replaces or removes (`None`) the project's colour hook.
    ///
    /// Does nothing to a scene without [`Scene::color_hook`]. Rebuilds the shaders of every pass,
    /// so call it while loading, before [`Self::warm_scene`]. The same source again does nothing.
    /// An [`EffectComposer`] has to be warmed with [`EffectComposer::set_color_hook`], and should
    /// not be shared between renderers with a hook.
    pub fn set_color_hook(&mut self, hook: Option<ColorHook>) {
        if self.color_hook() == hook.as_ref() {
            return;
        }
        let device = self.device.clone();
        self.color_hook = hook.map(|hook| ColorHookBinding::new(&device, hook));
        self.rebuild_passes(&device, true);
    }

    /// The hook set with [`Self::set_color_hook`].
    pub fn color_hook(&self) -> Option<&ColorHook> {
        self.color_hook.as_ref().map(ColorHookBinding::hook)
    }

    /// The hook with the uniform block that this renderer writes for each view, for passes that
    /// you own and draw in its scene pass. It changes when [`Self::set_color_hook`] does.
    pub fn color_hook_binding(&self) -> Option<&ColorHookBinding> {
        self.color_hook.as_ref()
    }

    /// The values that take effect while `scene` is drawn: none without a hook to read them. This
    /// alone says whether a view is recoloured.
    pub(crate) fn active_hook_values<'a>(&self, scene: &'a Scene) -> Option<&'a ColorHookValues> {
        self.color_hook.as_ref().and(scene.color_hook.as_ref())
    }

    /// Hands the hook (and any active driver [`wgpu::PipelineCache`]) to the composer that draws
    /// `scene` next.
    pub(super) fn feed_color_hook(&self, composer: &mut EffectComposer, scene: &Scene) {
        if composer.pipeline_cache().is_none() && self.has_pipeline_cache() {
            composer.set_pipeline_cache(self.pipeline_cache.as_wgpu());
        }
        let hooked = HookedScene {
            active: self.active_hook_values(scene).is_some(),
            #[cfg(feature = "aerial-perspective")]
            aerial: scene.environment().is_none() && scene.atmosphere().is_some(),
            #[cfg(feature = "volumetric-clouds")]
            clouds: scene
                .volumetric_clouds
                .is_some_and(|clouds| clouds.sanitized().active()),
            #[cfg(feature = "volumetric-fog")]
            volumetric_fog: scene.volumetric_fog_active(),
        };
        composer.feed_color_hook(self.color_hook.as_ref(), hooked);
    }

    /// Makes every pass anew for the current formats and multiview mask, or with `hook_changed`
    /// for the current colour hook. Uploaded meshes and textures stay, and so does everything that
    /// neither concerns.
    pub(super) fn rebuild_passes(&mut self, device: &wgpu::Device, hook_changed: bool) {
        let (formats, multiview_mask) = (self.formats, self.multiview_mask);
        self.formats_generation = self.formats_generation.wrapping_add(1);
        self.opaque_bundle.invalidate();
        self.bindless_opaque.invalidate_pipelines();
        self.offscreen.release(&mut self.textures);
        let resources = self.mesh_shared.resources();
        let resources = if hook_changed {
            Arc::new(resources.rehooked(self.color_hook.clone()))
        } else {
            Arc::clone(resources)
        };
        self.mesh_shared = Arc::new(SharedMeshPipelines::with_resources_multiview_and_cache(
            resources,
            formats,
            multiview_mask,
            self.pipeline_cache.as_wgpu(),
        ));
        for batch in self.batches.values_mut() {
            batch.pass.set_shared(Arc::clone(&self.mesh_shared));
        }
        if hook_changed {
            self.drop_hooked_passes(device);
        }
        if let Some(skybox) = &mut self.skybox {
            skybox.ensure_formats_with_multiview(device, formats, multiview_mask);
        }
        self.atmosphere
            .ensure_formats(device, formats, multiview_mask, self.color_hook.as_ref());
        #[cfg(feature = "skinned")]
        if let Some(skinned_pass) = &mut self.skinned_pass {
            skinned_pass.ensure_formats_with_multiview(formats, multiview_mask);
        }
        #[cfg(feature = "vat")]
        {
            self.vat_pass = None;
        }
        #[cfg(feature = "meshlets")]
        if hook_changed {
            self.meshlet_pass = None;
        } else if let Some(mp) = &mut self.meshlet_pass {
            mp.ensure_formats(formats);
        }
        if let Some(shader_pass) = &mut self.shader_pass {
            shader_pass.ensure_formats_with_multiview(formats, multiview_mask);
        }
        if self.sprites.take().is_some() {
            self.sprite_bgs.clear();
        }
        self.lines = None;
        #[cfg(feature = "wide-lines")]
        self.wide_lines.reset_pass();
        #[cfg(feature = "terrain-clipmaps")]
        if let Some(terrain) = &mut self.terrain {
            terrain.ensure_formats(device, formats);
        }
        if let Some(deformable) = &mut self.deformable {
            deformable.ensure_formats(device, formats);
        }
        #[cfg(feature = "grass-blades")]
        if let Some(grass) = &mut self.grass {
            grass.ensure_formats(device, formats);
        }
        #[cfg(feature = "dust-motes")]
        if let Some(dust_motes) = &mut self.dust_motes {
            dust_motes.ensure_formats(device, formats);
        }
        #[cfg(feature = "dynamic-gi")]
        if let Some(dynamic_gi) = &mut self.dynamic_gi {
            dynamic_gi.ensure_formats(device, formats);
        }
        if let Some(restir_di) = &mut self.restir_di {
            restir_di.ensure_formats(device, formats);
        }
        if let Some(sdf_shadows) = &mut self.sdf_shadows {
            sdf_shadows.ensure_formats(device, formats);
        }
        #[cfg(feature = "water")]
        if let Some(caustics) = &mut self.spectral_caustics {
            caustics.ensure_formats(device, formats);
        }
        if let Some(impostors) = &mut self.impostors {
            impostors.ensure_formats(device, formats);
        }
        self.wboit = None;
        if self.points.take().is_some() {
            self.points_bgs.clear();
        }
        self.retained_prims.invalidate();
        self.ribbons = None;
        self.decals
            .ensure_formats(device, formats, self.color_hook.as_ref());
        self.vfx
            .ensure_formats(device, formats, self.color_hook.as_ref());
    }

    /// Lets go of what only another colour hook needs: a pass that holds nothing but pipelines is
    /// made again when it is next drawn, one that holds uploads changes in place.
    fn drop_hooked_passes(&mut self, device: &wgpu::Device) {
        self.shared_lit_scene.drop_bind_group();
        self.skybox = None;
        self.atmosphere.drop_sky();
        self.offscreen.water.drop_pass();
        self.decals.drop_hooked();
        self.vfx.drop_hooked();
        #[cfg(feature = "skinned")]
        if let Some(skinned_pass) = &mut self.skinned_pass {
            skinned_pass.set_shared(Arc::clone(self.mesh_shared.resources()));
        }
        if let Some(shader_pass) = &mut self.shader_pass {
            shader_pass.set_color_hook(device, self.color_hook.as_ref());
        }
        #[cfg(feature = "terrain-clipmaps")]
        {
            self.terrain = None;
        }
        self.deformable = None;
        #[cfg(feature = "grass-blades")]
        {
            self.grass = None;
        }
        #[cfg(feature = "dust-motes")]
        {
            self.dust_motes = None;
        }
        #[cfg(feature = "meshlets")]
        {
            self.meshlet_pass = None;
        }
        #[cfg(feature = "dynamic-gi")]
        {
            self.dynamic_gi = None;
        }
        self.restir_di = None;
        self.sdf_shadows = None;
        #[cfg(feature = "water")]
        {
            self.spectral_caustics = None;
        }
        self.impostors = None;
        self.impostor_atlases.clear();
        self.wboit = None;
    }
}

#[cfg(all(test, feature = "xr", feature = "postfx-extended"))]
mod tests {
    use relic_core::glam::{Quat, Vec3};
    use relic_core::{ColorHookValues, Scene, XrPose, XrStereoViews};

    use crate::{
        ColorHook, EffectComposer, GpuContext, PostProcessConfig, Renderer, StereoComposer,
        StereoOffscreenTargets, TargetFormats,
    };

    const PLAIN: &str = "fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> { return rgb; }";

    /// Every stereo entry point that takes a composer has to hand the hook over.
    #[test]
    fn stereo_composers_get_the_hook() {
        let gpu = match GpuContext::headless() {
            Ok(gpu) => gpu,
            Err(e) => {
                eprintln!("skipping GPU test: {e}");
                return;
            }
        };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let formats = TargetFormats::single_sample();
        let scene = Scene::new().with_color_hook_values(ColorHookValues::EMPTY);
        let head = XrPose::new(Vec3::ZERO, Quat::IDENTITY);
        let views = XrStereoViews::from_head_pose_asymmetric(head, 0.06, 0.9, 1.0, 0.0);
        let targets = StereoOffscreenTargets::new(device, 32, 32, formats);
        let mut renderer = Renderer::new(device, formats);
        let mut one = EffectComposer::new(device, 32, 32, 1);
        let mut two = StereoComposer::with_config(device, 32, 32, 1, PostProcessConfig::new());
        for hook in [Some(ColorHook::new(PLAIN).expect("a valid hook")), None] {
            renderer.set_color_hook(hook.clone());
            renderer.render_stereo_with_composer(&mut one, device, queue, &scene, &views, &targets);
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.encode_stereo_with_stereo_composer(
                &mut two,
                device,
                queue,
                &mut encoder,
                &scene,
                &views,
                &targets,
            );
            queue.submit([encoder.finish()]);
            for composer in [&one, &two.left, &two.right] {
                assert_eq!(composer.color_hook(), hook.as_ref());
            }
        }
    }
}
