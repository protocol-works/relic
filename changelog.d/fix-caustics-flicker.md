## Water caustics no longer flicker

- **`relic-render`**: With a still camera, patches of caustic light under water came and went from one frame to the next. Whether a mesh that floats on the water (a film of algae, lily pads) caught the refracted light was decided by the height of the passing wave; it now follows the still surface.
- **`relic-render`**: The edges of steps and boxes under water no longer light up as if the water focused light there. Photons are compared for focus and for dispersion only where they landed on the same surface.
- Scenes whose water is too calm or too shallow to focus light may look darker: the light they showed came from these two faults.
