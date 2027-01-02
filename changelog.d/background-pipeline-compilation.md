### Background pipeline compilation (`relic-render`)

- `Renderer::set_background_compilation(true)`: `warm_scene` with a limited budget hands the pipelines of meshes, skinned meshes and custom shaders to compile threads, so one large shader no longer holds up a frame. `WarmProgress::remaining` counts them until they are done. Off by default; without an effect on `wasm32`.
