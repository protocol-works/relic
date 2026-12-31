## Occlusion for sound that is mixed on another thread

- **`relic-audio`**: `AudioWorld::set_source_occlusion` takes the occlusion of a source from outside, with the smoothing of `update_occlusion_from_scene`, and `AudioWorld::trace_occlusion` finds it in a scene without a world. An app can keep its `AudioWorld` on the audio thread and its `Scene` on the game thread. The sound is the same, sample for sample.
