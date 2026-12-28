### Features — Glowing Lines, Translucent Instances in Order & Water Along a Course (`relic-core`, `relic-render`, `relic`)

- **Water:**
  - Added `Water::along`, `WaterCourse` and `WaterSection`: a river that bends, falls and climbs in one surface without joints. Its ripples and its flow follow the course. `Water` and `WaterEntry` have a new field `course`.
  - Added `WaterSurface::clock`: water that stands at a given time instead of `Scene::time`, so that it can be stopped or run backwards while the rest of the scene goes on.
  - Added `WaterSurface::taa_reactivity`: how much of its history TAA drops on this water while something moves. The default is the `0.88` that was fixed before; `0.0` keeps a calm sea, its horizon and what is mirrored in it steady.
  - Added `WaterSurface::behind_glass`: refractive meshes show this water behind them, at the cost of a second copy of the picture in frames with both in view. Mirrored and stereo views do without it.
- **Translucent instances:**
  - Added `InstancedMesh::render_order`: which translucent instanced meshes are drawn first, however far away they are.
  - The translucent instances of an `InstancedMesh` with levels of detail are sorted among themselves: farthest first, or nearest first if the material writes depth. They were drawn in the order of the culling index before.
  - Alpha-blended `InstancedMesh`es and `BatchedMesh`es that write depth and have no alpha cutoff are shaded without `discard`, so that the GPU no longer shades what they hide.
  - Paired `bench_engine --scenes-only --scene=fading` (`20,000` half-faded instances with two levels of detail in one mesh, `2560×1440`, 4× MSAA, HDR post, Apple M5; medians of four runs, `median` / `p90` `ms/frame`; 2 draws in all of them):

    | Instances | Before | Sorted | Sorted, without `discard` |
    | :--- | ---: | ---: | ---: |
    | that write depth | `19.94` / `21.23` | `12.66` / `14.13` | **`8.12` / `8.92`** |
    | that do not | `19.35` / `21.32` | `19.75` / `21.39` | `19.99` / `21.71` |

    The scene pass alone took `14.21`, `6.98` and `2.42 ms` on the GPU with depth writes. Sorting costs about `0.2 ms` of CPU time a frame for `20,000` instances. The rows `50k instanced` did not change beyond noise.
- **Wide lines (opt-in `wide-lines`):**
  - Added `LineGlow`, `LineSegments::with_glow` and `WideLineSegment::with_glow`: a line shines like a neon tube, with a hot core and a halo, and without beads at the joints of a polyline. `WideLineSegment` grew from 64 to 80 bytes.
  - Fixed lines that run past the eye or behind it: they keep their thickness instead of swelling into bands over the whole picture. They are cut at the camera's near plane.
- **TAA:** water and other translucent surfaces far behind something no longer make TAA drop the history of what stands before them, which flickered from about 30 m on.
- **Refraction:** refractive meshes mirror the picture where they bend the view past its edge, instead of drawing its last row out into streaks.
- **Breaking:** struct literals need the new public fields `WaterSurface::{clock, behind_glass, taa_reactivity}`, `course` of `Water` and `WaterEntry`, and `glow` of `LineSegments`, `LineEntry` and `WideLineSegment` (`None`, or zeros for the last); builders are unaffected.
