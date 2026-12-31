### Performance: `ShadowQuality::Low` has lit shaders of its own (`relic-render`)

- At `ShadowQuality::Low` meshes are drawn with lit shader variants whose only shadow filter is the
  tier's one tap. The other filters, the PCSS blocker search and the per-pixel rotation were skipped
  at run time before, but a tiled mobile GPU still paid for them.
- Multiview pipelines leave out the area-light code when the scene has no area light, as the
  single-view ones already did.
- Pictures do not change; the variants are compiled when first needed and are warmed with the scene.
- Quest 3, `f16` shaders, multiview at 0.64 scale with 2x MSAA, `--release`, two runs each: a hall with three lamps
  25.6 and 25.7 fps to 38.5 and 38.3; three other rooms 20.7 to 15.8 ms, 23.7 to 17.7 ms and 19.3 to 16.6 ms of GPU time.
