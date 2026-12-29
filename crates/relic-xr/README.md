# relic-xr

Stereoscopic XR and OpenXR 1.x runtime bridge for [Relic](../../README.md).

`relic-xr` lives outside the root Cargo workspace (alongside `relic-rune`) so Relic's core crates stay `#![forbid(unsafe_code)]`, `wgpu::Features::empty()`, and zero-FFI.

## Two-layer architecture

1. **Core stereo primitives (`relic-core` + `relic-render --features xr`)**:
   - `relic_core`: `XrFov`, `XrPose`, `XrEye`, `XrView`, `XrStereoViews`, `XrHand`, `XrButtons`, `XrControllerState`, `Projection::AsymmetricPerspective`, and `Camera::from_xr_view`.
   - `relic_render`: `StereoTarget`, `StereoOffscreenTargets`, `StereoSwapchainAttachments`, `StereoComposer`, `StereoCompositePass`, and `Renderer::encode_stereo_into` / `encode_stereo_with_composer` / `encode_stereo_with_stereo_composer` — preparing scene lighting and the `ShadowAtlas` **once** per frame and encoding both eyes into a single `wgpu::CommandEncoder`.
2. **Runtime bridge (`relic-xr`)**:
   - **Default features (`#![forbid(unsafe_code)]`)**: `XrConfig`, `XrSession`, `XrFrame`, `XrBackend`, `XrReferenceSpace::{Local, Stage}`, `XrActions`, and `MockXrSession` / `HeadlessXrBackend` for CI tests and headset-free stereo simulation on Metal, Vulkan, or DX12.
   - **`--features openxr`**: `OpenXrBackend` connecting dynamically to the host's OpenXR 1.x loader (`openxr::Entry::load`) via `XR_KHR_vulkan_enable2` and zero-copy Vulkan swapchain wrapping, with `XR_FB_foveation_vulkan` fixed foveated rendering and `XR_FB_space_warp`. Linux and Android only: `rune-gpu` has no Vulkan backend elsewhere, and there the feature adds nothing.

## OpenXR headset usage (Meta Quest, and Linux with Monado / WiVRn / SteamVR)

```rust,no_run
use relic_core::{DirectionalLight, Mesh, PlaneGeometry, Scene, SphereGeometry, StandardMaterial, glam::Vec3};
use relic_xr::{PostProcessConfig, XrConfig, XrReferenceSpace, XrSession};

fn main() -> Result<(), relic_xr::XrError> {
    let config = XrConfig::new()
        .with_app_name("Relic OpenXR Demo")
        .with_reference_space(XrReferenceSpace::Stage)
        .with_samples(4);

    #[cfg(all(feature = "openxr", any(target_os = "linux", target_os = "android")))]
    let mut xr = XrSession::new_openxr(config)?;
    #[cfg(not(all(feature = "openxr", any(target_os = "linux", target_os = "android"))))]
    let mut xr = XrSession::new_mock(config)?;

    xr.set_post_processing(Some(PostProcessConfig::default()));

    let mut scene = Scene::new()
        .with_background(0x07090f)
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.4, 0.85, 0.35), 2.2).with_cast_shadow(true),
        );
    scene.add_mesh(Mesh::new(PlaneGeometry::new(16.0, 16.0), StandardMaterial::obsidian()));
    scene.add_mesh(
        Mesh::new(SphereGeometry::new(0.45, 32), StandardMaterial::gold())
            .with_xyz(0.0, 1.5, -2.0),
    );

    while !xr.backend().state().is_exiting() {
        if let Some(frame) = xr.step_and_render(&scene)? {
            if let Some(ray) = frame.actions.aim_ray(relic_xr::XrHand::Right) {
                let _hit = scene.pick(&ray);
            }
        }
    }
    Ok(())
}
```

### Runtime notes

- **Linux**: start Monado (`monado-service`), WiVRn, or SteamVR so `XR_RUNTIME_JSON` points to an active runtime exposing `XR_KHR_vulkan_enable2`.
- **Standalone Quest (Android)**: package as an Android OpenXR APK with `libopenxr_loader.so` and enable `--features openxr`.
- **macOS, Windows, headless CI**: `--features openxr` compiles but adds no backend. `MockXrSession` executes full stereo GPU rendering on Metal, DX12, or Vulkan.
- **Single-pass stereo**: `OpenXrBackend::render_multiview_frame_with` hands out a `MultiviewColor`. Pass it to `StereoMultiviewAttachments::target`, with attachments made for `target_formats()`, and foveation applies by itself.

## Testing

```bash
cargo test --manifest-path crates/relic-xr/Cargo.toml
cargo clippy --manifest-path crates/relic-xr/Cargo.toml --all-targets -- -D warnings
# The OpenXR backend itself, from any computer with `rustup target add aarch64-linux-android`:
cargo clippy --manifest-path crates/relic-xr/Cargo.toml --features openxr --all-targets --target aarch64-linux-android -- -D warnings
```
