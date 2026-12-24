//! Compiles every variant of the shaders that go through [`crate::shader_module`], so that the
//! device checks each of them and `RELIC_SHADER_DUMP` gets them all. Custom shaders and the
//! aerial-perspective and cloud stages are compiled by the tests next to them.

use std::num::NonZeroU32;
use std::sync::Arc;

use crate::mesh::{SharedMeshPipelines, SharedMeshResources};
use crate::{
    CameraBinding, GpuContext, GpuContextOptions, LinePass, PointsPass, RibbonPass, SkyboxPass,
    SpritePass, SsrSurfacePipeline, TargetFormats, supports_multiview_samples,
};

const FORMATS: TargetFormats = TargetFormats {
    color: crate::DEFAULT_COLOR_FORMAT,
    depth: crate::DEPTH_FORMAT,
    samples: 4,
};

/// Runs `compile` on devices without and with half floats, for one view and for both eyes in one
/// pass where the adapter can.
fn on_every_device(compile: impl Fn(&wgpu::Device, TargetFormats, Option<NonZeroU32>)) {
    for shader_f16 in [false, true] {
        let options = GpuContextOptions::new()
            .with_shader_f16(shader_f16)
            .with_multiview(true);
        let gpu = match GpuContext::headless_with(options) {
            Ok(gpu) => gpu,
            Err(e) => {
                eprintln!("skipping GPU test: {e}");
                return;
            }
        };
        compile(&gpu.device, FORMATS, None);
        if supports_multiview_samples(&gpu.device, 2) {
            let formats = TargetFormats {
                samples: 2,
                ..FORMATS
            };
            compile(&gpu.device, formats, NonZeroU32::new(0b11));
        }
    }
}

#[test]
fn meshes() {
    on_every_device(|device, formats, mask| {
        let shared = Arc::new(SharedMeshResources::new(device));
        SharedMeshPipelines::with_resources_multiview(shared, formats, mask).compile_every_shader();
    });
}

#[cfg(feature = "vat")]
#[test]
fn vat_meshes() {
    on_every_device(|device, formats, mask| {
        if mask.is_none() {
            crate::VatMeshPass::new(device, formats).compile_every_shader();
        }
    });
}

#[cfg(feature = "skinned")]
#[test]
fn skinned_meshes() {
    use crate::mesh::MeshPipelineKey;
    use crate::skinned::{SkinnedFragmentProfile as Profile, SkinnedMeshPass};
    on_every_device(|device, formats, mask| {
        let shared = Arc::new(SharedMeshResources::new(device));
        let pass = SkinnedMeshPass::with_shared_resources_multiview(device, formats, mask, shared);
        for profile in [
            Profile::Full,
            Profile::PhysicalSolid,
            Profile::LeanSolid,
            Profile::UnlitSolid,
            Profile::Coverage,
        ] {
            pass.warm_pipeline_for(MeshPipelineKey::OPAQUE, profile);
        }
    });
}

#[test]
fn points_lines_sprites_and_ribbons() {
    on_every_device(|device, formats, mask| {
        PointsPass::new_with_multiview(device, formats, 1, mask).compile_every_shader();
        if mask.is_some() {
            return;
        }
        LinePass::new(device, formats, 2);
        SpritePass::new(device, formats, 1);
        RibbonPass::new(device, &CameraBinding::new(device), formats, 1);
        #[cfg(feature = "wide-lines")]
        crate::WideLinePass::new(device, formats, 1);
    });
}

#[test]
fn decals_and_mirrors() {
    on_every_device(|device, formats, mask| {
        if mask.is_some() {
            return;
        }
        #[cfg(feature = "decals")]
        crate::DecalPass::new(device, formats);
        #[cfg(feature = "reflector")]
        crate::ReflectorPass::new(device, formats);
        // Without the features there is nothing to compile.
        let _ = (device, formats);
    });
}

#[test]
fn outdoor_surfaces() {
    on_every_device(|device, formats, mask| {
        #[cfg(feature = "water")]
        crate::water::WaterPass::new_with_multiview(device, formats, mask);
        if mask.is_some() {
            return;
        }
        #[cfg(feature = "terrain-clipmaps")]
        crate::TerrainPass::new(device, formats);
        #[cfg(feature = "grass-blades")]
        crate::GrassPass::new(device, formats);
        #[cfg(feature = "dust-motes")]
        crate::DustMotesPass::new(device, formats);
        let _ = (device, formats);
    });
}

#[test]
fn skies() {
    on_every_device(|device, formats, mask| {
        SkyboxPass::new_with_multiview(device, formats, mask);
        #[cfg(feature = "atmosphere")]
        crate::renderer::compile_sky_shader(device, formats, mask);
    });
}

#[test]
fn passes_the_caller_draws() {
    on_every_device(|device, formats, mask| {
        if mask.is_some() {
            return;
        }
        #[cfg(feature = "splats")]
        crate::SplatPass::new(device, formats);
        #[cfg(feature = "compute")]
        {
            use crate::{ClothParams, ClothPins, GpuParticleParams};
            let size = glam::Vec2::ONE;
            let (pins, params) = (ClothPins::default(), ClothParams::new());
            crate::GpuSpringCloth::try_new(device, formats, 4, 4, size, pins, params);
            crate::GpuParticleSystem::try_new(device, formats, 16, GpuParticleParams::new());
        }
        let _ = (device, formats);
    });
}

#[test]
fn screen_space_stages() {
    on_every_device(|device, _, mask| {
        if mask.is_some() {
            return;
        }
        SsrSurfacePipeline::new(device).compile_every_shader();
        for msaa in [false, true] {
            crate::post::compile_every_occlusion_shader(device, msaa);
        }
    });
}
