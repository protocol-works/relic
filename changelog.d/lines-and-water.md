### Features — Glowing Lines, Translucent Instances in Order & Water Along a Course (`relic-core`, `relic-render`, `relic`)

- **Water:**
  - Added `Water::along`, `WaterCourse` and `WaterSection`: a river that bends, falls and climbs in one surface without joints. Its ripples and its flow follow the course. `Water` and `WaterEntry` have a new field `course`.
  - Added `WaterSurface::clock`: water that stands at a given time instead of `Scene::time`, so that it can be stopped or run backwards while the rest of the scene goes on.
  - Added `WaterSurface::behind_glass`: refractive meshes show this water behind them, at the cost of a second copy of the picture in frames with both in view. Mirrored and stereo views do without it.
- **Translucent instances:**
  - Added `InstancedMesh::render_order`: which translucent instanced meshes are drawn first, however far away they are.
  - The translucent instances of an `InstancedMesh` with levels of detail are sorted among themselves: farthest first, or nearest first if the material writes depth. They were drawn in the order of the culling index before.
  - Alpha-blended `InstancedMesh`es and `BatchedMesh`es that write depth and have no alpha cutoff are shaded without `discard`, so that the GPU no longer shades what they hide.
- **Wide lines (opt-in `wide-lines`):**
  - Added `LineGlow`, `LineSegments::with_glow` and `WideLineSegment::with_glow`: a line shines like a neon tube, with a hot core and a halo, and without beads at the joints of a polyline. `WideLineSegment` grew from 64 to 80 bytes.
  - Fixed lines that run past the eye or behind it: they keep their thickness instead of swelling into bands over the whole picture.
- **Refraction:** refractive meshes mirror the picture where they bend the view past its edge, instead of drawing its last row out into streaks.
