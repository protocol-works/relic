//! Compiles every variant of the shaders that go through [`crate::shader_module`], so that the
//! device checks each of them and `RELIC_SHADER_DUMP` gets them all. The
//! aerial-perspective and cloud stages are compiled by the tests next to them, and so are custom
//! shaders without a hook.
//!
//! Every test runs without and with a colour hook. A pass that gives its hook to
//! [`crate::shader_module::create`] but not to its layouts fails here once its shader calls it.

use std::num::NonZeroU32;
use std::sync::Arc;

use crate::color_hook::{ColorHook, ColorHookBinding};
use crate::mesh::{SharedMeshPipelines, SharedMeshResources};
use crate::{
    CameraBinding, GpuContext, GpuContextOptions, LinePass, PointsPass, RibbonPass, SkyboxPass,
    SpritePass, SsrSurfacePipeline, TargetFormats, supports_multiview_samples,
};

const FORMATS: TargetFormats = TargetFormats {
    color: crate::DEFAULT_COLOR_FORMAT,
    depth: crate::DEPTH_FORMAT,
    samples: 4,
    foveated: false,
};

/// Uses everything that a hook may: both functions, its values, the eye and the matrices.
const SAMPLE_HOOK: &str = "
fn color_hook_at(p: vec3<f32>) -> vec4<f32> {
    let near = color_hook_data.values[0].x - distance(p, color_hook_data.eye.xyz);
    return vec4<f32>(clamp(near, 0.0, 1.0), color_hook_data.inv_view_proj[1][3].xyz);
}
fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> {
    return rgb * mix(vec3<f32>(1.0), color_hook_data.values[1].rgb, at.x);
}";

/// Runs `compile` on devices without and with half floats, without and with a colour hook, for
/// one view and for both eyes in one pass where the adapter can.
fn on_every_device(
    compile: impl Fn(&wgpu::Device, TargetFormats, Option<NonZeroU32>, Option<&ColorHookBinding>),
) {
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
        let hook = ColorHook::new(SAMPLE_HOOK).expect("a valid hook");
        let hook = ColorHookBinding::new(&gpu.device, hook);
        for hook in [None, Some(&hook)] {
            compile(&gpu.device, FORMATS, None, hook);
            if supports_multiview_samples(&gpu.device, 2) {
                let formats = TargetFormats {
                    samples: 2,
                    ..FORMATS
                };
                compile(&gpu.device, formats, NonZeroU32::new(0b11), hook);
            }
        }
    }
}

#[test]
fn meshes() {
    on_every_device(|device, formats, mask, hook| {
        let shared = Arc::new(SharedMeshResources::new(device).rehooked(hook.cloned()));
        SharedMeshPipelines::with_resources_multiview(shared, formats, mask).compile_every_shader();
    });
}

#[cfg(feature = "vat")]
#[test]
fn vat_meshes() {
    on_every_device(|device, formats, mask, hook| {
        if mask.is_none() {
            let shared = Arc::new(SharedMeshResources::new(device).rehooked(hook.cloned()));
            crate::VatMeshPass::with_shared_resources(device, formats, shared)
                .compile_every_shader();
        }
    });
}

#[cfg(feature = "meshlets")]
#[test]
fn meshlet_meshes() {
    on_every_device(|device, formats, mask, hook| {
        if mask.is_none() {
            let shared = Arc::new(SharedMeshResources::new(device).rehooked(hook.cloned()));
            crate::MeshletPass::with_shared_resources(device, formats, shared)
                .compile_every_shader();
        }
    });
}

#[cfg(feature = "skinned")]
#[test]
fn skinned_meshes() {
    use crate::SkinningMode;
    use crate::mesh::MeshPipelineKey;
    use crate::skinned::{SkinnedFragmentProfile as Profile, SkinnedMeshPass};
    on_every_device(|device, formats, mask, hook| {
        let shared = Arc::new(SharedMeshResources::new(device).rehooked(hook.cloned()));
        let pass = SkinnedMeshPass::with_shared_resources_multiview(device, formats, mask, shared);
        for profile in [
            Profile::Full,
            Profile::PhysicalSolid,
            Profile::LeanSolid,
            Profile::UnlitSolid,
            Profile::Coverage,
        ] {
            for mode in [SkinningMode::LinearBlend, SkinningMode::DualQuaternion] {
                pass.warm_pipeline_for_mode(mode, MeshPipelineKey::OPAQUE, profile, None);
            }
        }
    });
}

#[test]
fn points_lines_sprites_and_ribbons() {
    on_every_device(|device, formats, mask, hook| {
        PointsPass::new_with_multiview(device, formats, 1, mask, hook).compile_every_shader();
        if mask.is_some() {
            return;
        }
        LinePass::with_hook(device, formats, 2, hook);
        SpritePass::with_hook(device, formats, 1, hook);
        crate::VfxPass::with_hook(device, formats, 1, hook);
        RibbonPass::with_hook(device, &CameraBinding::new(device), formats, 1, hook);
        #[cfg(feature = "wide-lines")]
        crate::WideLinePass::with_hook(device, formats, 1, hook);
    });
}

#[test]
fn decals_and_mirrors() {
    on_every_device(|device, formats, mask, hook| {
        if mask.is_some() {
            return;
        }
        #[cfg(feature = "decals")]
        crate::DecalPass::with_hook(device, formats, hook);
        #[cfg(feature = "reflector")]
        crate::ReflectorPass::with_hook(device, formats, hook);
        // Without the features there is nothing to compile.
        let _ = (device, formats, hook);
    });
}

#[test]
fn outdoor_surfaces() {
    on_every_device(|device, formats, mask, hook| {
        #[cfg(feature = "water")]
        crate::water::WaterPass::new_with_multiview(device, formats, mask, hook);
        if mask.is_some() {
            return;
        }
        #[cfg(feature = "terrain-clipmaps")]
        crate::TerrainPass::with_hook(device, formats, hook);
        crate::DeformableSurfacePass::with_hook(device, formats, hook);
        #[cfg(feature = "grass-blades")]
        crate::GrassPass::with_hook(device, formats, hook);
        #[cfg(feature = "dust-motes")]
        crate::DustMotesPass::with_hook(device, formats, hook);
        #[cfg(feature = "dynamic-gi")]
        crate::DynamicGiPass::with_hook(device, formats, hook);
        crate::RestirDiPass::with_hook(device, formats, hook);
        crate::SdfShadowsPass::with_hook(device, formats, hook);
        #[cfg(feature = "water")]
        crate::SpectralCausticsPass::with_hook(device, formats, hook);
        crate::ImpostorPass::with_hook(device, formats, 4, hook);
        let shared = Arc::new(SharedMeshResources::new(device).rehooked(hook.cloned()));
        crate::wboit::WboitState::new(device, shared, formats).compile_every_shader();
        let _ = (device, formats, hook);
    });
}

#[test]
fn skies() {
    on_every_device(|device, formats, mask, hook| {
        SkyboxPass::new_with_multiview(device, formats, mask, hook);
        #[cfg(feature = "atmosphere")]
        crate::renderer::compile_sky_shader(device, formats, mask, hook);
    });
}

#[test]
fn passes_the_caller_draws() {
    on_every_device(|device, formats, mask, hook| {
        if mask.is_some() {
            return;
        }
        #[cfg(feature = "splats")]
        crate::SplatPass::new(device, formats).set_color_hook(device, hook);
        #[cfg(feature = "compute")]
        {
            use crate::{ClothParams, ClothPins, GpuParticleParams};
            let size = glam::Vec2::ONE;
            let (pins, params) = (ClothPins::default(), ClothParams::new());
            if let Some(mut cloth) =
                crate::GpuSpringCloth::try_new(device, formats, 4, 4, size, pins, params)
            {
                cloth.set_color_hook(device, hook);
            }
            let params = GpuParticleParams::new();
            if let Some(mut particles) =
                crate::GpuParticleSystem::try_new(device, formats, 16, params)
            {
                particles.set_color_hook(device, hook);
            }
        }
        let _ = (device, formats, hook);
    });
}

/// The wrapper that a hook puts around a project's `fs_main`, for every way to find the world
/// position.
#[test]
fn custom_shaders() {
    use crate::mesh::GpuBlendMode;
    use crate::{MeshPipelineKey, SHADER_PRELUDE_WGSL, ShaderPass};
    let full = |fs_main: &str| (format!("{SHADER_PRELUDE_WGSL}\n{fs_main}"), false);
    let prelude = "@fragment fn fs_main(in: VertOut) -> @location(0) vec4f {
        return vec4f(scene.camera_pos.xyz, 1.0);
    }";
    let colours = [
        (prelude.to_owned(), true),
        full("@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }"),
        full(
            "struct Mine { @location(2) uv: vec2<f32>, @builtin(position) at: vec4<f32> };
            @fragment @diagnostic(off, derivative_uniformity)
            fn fs_main(in: Mine, @builtin(front_facing) front: bool,) -> @location(0) vec4<f32> {
                return vec4<f32>(in.uv, dpdx(in.at.x), select(0.0, 1.0, front));
            }",
        ),
        full(
            "@fragment
            fn fs_main(@builtin(position) raw: vec4<f32>) -> @location(0) vec4<f32> {
                return raw;
            }",
        ),
    ];
    let depth_writer = full(
        "struct Painted { @builtin(frag_depth) depth: f32, @location(0) paint: vec4<f32> };
        @fragment
        fn fs_main(@location(1) normal: vec3<f32>) -> Painted {
            return Painted(0.5, vec4<f32>(normal, 1.0));
        }",
    );
    on_every_device(|device, formats, mask, hook| {
        if hook.is_none() {
            return;
        }
        let mut pass = ShaderPass::with_hook(device, formats, mask, hook);
        let opaque = MeshPipelineKey::OPAQUE;
        let additive = MeshPipelineKey {
            blend: GpuBlendMode::Additive,
            ..opaque
        };
        for (wgsl, fragment_only) in &colours {
            for (key, direct) in [(opaque, false), (opaque, true), (additive, true)] {
                pass.warm_pipeline(device, wgsl, *fragment_only, key, direct, 1, None);
            }
        }
        let (wgsl, fragment_only) = &depth_writer;
        for direct in [false, true] {
            pass.warm_pipeline(device, wgsl, *fragment_only, opaque, direct, 1, None);
        }
    });
}

#[test]
fn screen_space_stages() {
    on_every_device(|device, _, mask, hook| {
        if mask.is_some() {
            return;
        }
        SsrSurfacePipeline::with_hook(device, hook).compile_every_shader();
        for msaa in [false, true] {
            crate::post::compile_every_occlusion_shader(device, msaa, hook);
            crate::post::sdf_reflections::compile_every_sdf_reflections_shader(device, msaa, hook);
        }
    });
}
