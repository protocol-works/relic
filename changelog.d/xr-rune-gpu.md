## OpenXR on `rune-gpu`: headset apps build again

- **`relic-xr`**: the OpenXR backend runs on `rune-gpu`'s Vulkan backend instead of `wgpu` + `wgpu-hal` + `ash`, and no longer needs a patched `wgpu-hal` for fixed foveated rendering, which is now part of `openxr` (`openxr-foveation` stays as an alias). It exists on Linux and Android only; `rune-gpu` has no Vulkan backend on Windows.
- `OpenXrBackend` polls the device once per frame: on Vulkan `rune-gpu` frees finished work only then, and a headset app has no window that would do it.
- **Breaking**: `render_multiview_frame_with` and `render_multiview_frame_with_space_warp` pass a `MultiviewColor` (the 2-layer view and its density map) instead of a `&TextureView`, `StereoMultiviewAttachments::target` takes either, and `TargetFormats` and `MultiviewTarget` have the new fields `foveated` and `foveation`. Attachments an app creates itself for a foveated pass come from `TargetFormats::create_stereo_attachment`.
- **`relic-render`**: `2×`/`4×` MSAA for single-pass stereo is back (`MULTISAMPLE_ARRAY`, `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES`), its colour attachment is transient, and `f16` shaders also run on GPUs with only `SHADER_F16_ARITHMETIC`, such as the Quest 3's Adreno 740.
- **Rune** is pinned to `anomalyco/rune` @ `7bc69618`.
