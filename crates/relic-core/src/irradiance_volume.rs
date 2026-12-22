//! Baked light for things that move: an [`IrradianceVolume`] grid of [`AmbientCube`] probes.

use std::sync::atomic::{AtomicU64, Ordering};

use glam::Vec3;

static NEXT_VOLUME_CONTENT_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_content_id() -> u64 {
    NEXT_VOLUME_CONTENT_ID.fetch_add(1, Ordering::Relaxed)
}

/// Largest width or height of [`IrradianceVolume::atlas_rgba`], in texels. Probe counts are
/// reduced to fit, so the atlas can be uploaded on every device the renderer supports.
pub const MAX_IRRADIANCE_ATLAS_EXTENT: u32 = 2048;

/// Light arriving at one point from six directions.
///
/// Each face holds the **linear** RGB light that a surface facing that way receives, in the same
/// units as a [`crate::Lightmap`] texel: `1.0` shows the surface in its own base color. A surface
/// facing between the axes blends the three faces it leans toward, weighted by its squared
/// normal.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AmbientCube {
    /// Light received by surfaces facing `+X`, `-X`, `+Y`, `-Y`, `+Z` and `-Z`, in that order.
    pub faces: [[f32; 3]; 6],
}

impl AmbientCube {
    /// A probe that receives no light.
    pub const BLACK: Self = Self::uniform([0.0; 3]);

    /// A probe from its six faces, ordered `+X`, `-X`, `+Y`, `-Y`, `+Z`, `-Z`.
    #[inline]
    pub const fn new(faces: [[f32; 3]; 6]) -> Self {
        Self { faces }
    }

    /// A probe that receives `color` from every direction.
    #[inline]
    pub const fn uniform(color: [f32; 3]) -> Self {
        Self { faces: [color; 6] }
    }

    /// Light received by a surface whose normal is `normal` (it need not be unit length; a zero
    /// normal receives nothing).
    pub fn evaluate(&self, normal: Vec3) -> [f32; 3] {
        let n = normal.normalize_or_zero();
        let weights = (n * n).to_array();
        let signs = n.to_array();
        let mut out = [0.0; 3];
        for axis in 0..3 {
            let face = &self.faces[axis * 2 + usize::from(signs[axis] < 0.0)];
            for (sum, value) in out.iter_mut().zip(face) {
                *sum += weights[axis] * value;
            }
        }
        out
    }

    /// Light received from all directions at once: the mean of the six faces. It is what a
    /// camera-facing billboard or a volume of fog receives, having no single normal.
    pub fn mean(&self) -> [f32; 3] {
        let mut out = [0.0; 3];
        for face in &self.faces {
            for (sum, value) in out.iter_mut().zip(face) {
                *sum += value / 6.0;
            }
        }
        out
    }
}

/// A regular grid of [`AmbientCube`] probes over a world-space box, lighting what a
/// [`crate::Lightmap`] cannot: meshes that move.
///
/// Set it with [`crate::Scene::with_irradiance_volume`] or on
/// [`crate::Scene::irradiance_volume`]. Every lit mesh without a lightmap then receives
/// the light of the probes around it as diffuse light, blended between the eight nearest probes
/// and attenuated by ambient occlusion. Positions outside the box use the nearest point on it.
/// Like a lightmap, the volume adds to the scene's lights rather than replacing them: turn off
/// the ambient terms that were baked into it.
///
/// Probes sit on the corners of the grid: the first is at the box minimum and the last at its
/// maximum on each axis. An axis with one probe is constant along that axis.
///
/// Things with no normal can opt in to the same light, averaged over all directions
/// ([`Self::sample_ambient`]): distance fog with [`crate::Fog::with_probe_light`], sprites with
/// [`crate::Sprite::with_probe_light`] and point clouds with
/// [`crate::PointsMaterial::with_probe_light`].
///
/// The renderer stores the probes in a 2D texture ([`Self::atlas_rgba`]), so the volume needs no
/// 3D texture support. [`Self::sample`] and [`Self::sample_ambient`] read the same light on the
/// CPU.
#[derive(Clone, Debug)]
pub struct IrradianceVolume {
    min: Vec3,
    max: Vec3,
    counts: [u32; 3],
    probes: Vec<AmbientCube>,
    content_id: u64,
    /// Multiplier on the probes' light (`>= 0.0`, default `1.0`). Changing it uploads nothing.
    pub intensity: f32,
}

impl IrradianceVolume {
    /// Bytes the probes occupy.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.probes.capacity() * size_of::<AmbientCube>()
    }

    /// A volume of black probes over the box from `min` to `max`, with `counts` probes along
    /// `X`, `Y` and `Z`.
    ///
    /// Each count is at least `1`. A count is reduced only where the atlas would otherwise
    /// exceed [`MAX_IRRADIANCE_ATLAS_EXTENT`] on a side: `X` to that extent, `Y` to a sixth of
    /// it, and then `Z` to the number of slices that still fit, which is over a
    /// thousand for a grid of `64` by `8` probes. Read [`Self::counts`] for the result.
    pub fn new(min: Vec3, max: Vec3, counts: [u32; 3]) -> Self {
        let nx = counts[0].clamp(1, MAX_IRRADIANCE_ATLAS_EXTENT);
        let ny = counts[1].clamp(1, MAX_IRRADIANCE_ATLAS_EXTENT / 6);
        let slices_per_row = MAX_IRRADIANCE_ATLAS_EXTENT / nx;
        let slice_rows = MAX_IRRADIANCE_ATLAS_EXTENT / (ny * 6);
        let nz = counts[2].clamp(1, slices_per_row * slice_rows);
        let counts = [nx, ny, nz];
        Self {
            min: min.min(max),
            max: min.max(max),
            counts,
            probes: vec![AmbientCube::BLACK; (nx * ny * nz) as usize],
            content_id: next_content_id(),
            intensity: 1.0,
        }
    }

    /// A volume whose probes are computed by `bake` from their world-space positions.
    pub fn from_fn(
        min: Vec3,
        max: Vec3,
        counts: [u32; 3],
        mut bake: impl FnMut(Vec3) -> AmbientCube,
    ) -> Self {
        let mut volume = Self::new(min, max, counts);
        let [nx, ny, nz] = volume.counts;
        let mut index = 0;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    volume.probes[index] = bake(volume.probe_position([x, y, z]));
                    index += 1;
                }
            }
        }
        volume
    }

    /// Sets the multiplier on the probes' light; negative and non-finite values become `0.0`.
    #[must_use]
    pub fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self.intensity = self.effective_intensity();
        self
    }

    /// [`Self::intensity`] as the renderer applies it: `0.0` when negative or non-finite.
    #[inline]
    pub fn effective_intensity(&self) -> f32 {
        if self.intensity.is_finite() {
            self.intensity.max(0.0)
        } else {
            0.0
        }
    }

    /// Minimum corner of the box, where the first probe sits.
    #[inline]
    pub fn min(&self) -> Vec3 {
        self.min
    }

    /// Maximum corner of the box, where the last probe sits.
    #[inline]
    pub fn max(&self) -> Vec3 {
        self.max
    }

    /// Number of probes along `X`, `Y` and `Z`.
    #[inline]
    pub fn counts(&self) -> [u32; 3] {
        self.counts
    }

    /// Revision identifier for GPU upload caching; it changes whenever a probe does.
    #[inline]
    pub fn content_id(&self) -> u64 {
        self.content_id
    }

    /// World-space position of the probe at grid coordinates `index` (clamped to the grid).
    pub fn probe_position(&self, index: [u32; 3]) -> Vec3 {
        let mut t = [0.0; 3];
        for axis in 0..3 {
            let last = self.counts[axis] - 1;
            if last > 0 {
                t[axis] = index[axis].min(last) as f32 / last as f32;
            }
        }
        self.min + (self.max - self.min) * Vec3::from_array(t)
    }

    /// The probe at grid coordinates `index`, or `None` outside the grid.
    pub fn probe(&self, index: [u32; 3]) -> Option<&AmbientCube> {
        self.probe_slot(index).map(|slot| &self.probes[slot])
    }

    /// Replaces the probe at grid coordinates `index`. Returns `false` outside the grid.
    pub fn set_probe(&mut self, index: [u32; 3], probe: AmbientCube) -> bool {
        let Some(slot) = self.probe_slot(index) else {
            return false;
        };
        self.probes[slot] = probe;
        self.content_id = next_content_id();
        true
    }

    fn probe_slot(&self, index: [u32; 3]) -> Option<usize> {
        let [nx, ny, nz] = self.counts;
        (index[0] < nx && index[1] < ny && index[2] < nz)
            .then(|| ((index[2] * ny + index[1]) * nx + index[0]) as usize)
    }

    /// Light received at `position` by a surface facing `normal`: blended between the eight
    /// probes around the position and scaled by [`Self::intensity`], the way the renderer
    /// shades it. The renderer additionally stores the probes as half floats and treats
    /// negative light as none.
    pub fn sample(&self, position: Vec3, normal: Vec3) -> [f32; 3] {
        self.blend(position, |probe| probe.evaluate(normal))
    }

    /// Light received at `position` from all directions at once ([`AmbientCube::mean`]),
    /// blended and scaled like [`Self::sample`]. Fog, sprites and point clouds that opt in to
    /// probe light are multiplied by it.
    pub fn sample_ambient(&self, position: Vec3) -> [f32; 3] {
        self.blend(position, AmbientCube::mean)
    }

    /// `light` of the eight probes around `position`, blended and scaled by the intensity.
    fn blend(&self, position: Vec3, light: impl Fn(&AmbientCube) -> [f32; 3]) -> [f32; 3] {
        let size = self.max - self.min;
        let mut low = [0u32; 3];
        let mut high = [0u32; 3];
        let mut frac = [0.0f32; 3];
        for axis in 0..3 {
            let last = (self.counts[axis] - 1) as f32;
            let t = if size[axis] > 0.0 {
                ((position[axis] - self.min[axis]) / size[axis]).clamp(0.0, 1.0)
            } else {
                0.0
            };
            // A NaN position falls back to the first probe.
            let grid = if t.is_finite() { t * last } else { 0.0 };
            low[axis] = grid.floor() as u32;
            high[axis] = (low[axis] + 1).min(self.counts[axis] - 1);
            frac[axis] = grid - grid.floor();
        }
        let intensity = self.effective_intensity();
        let mut out = [0.0; 3];
        for corner in 0..8u32 {
            let mut index = [0u32; 3];
            let mut weight = intensity;
            for axis in 0..3 {
                let upper = corner >> axis & 1 == 1;
                index[axis] = if upper { high[axis] } else { low[axis] };
                weight *= if upper { frac[axis] } else { 1.0 - frac[axis] };
            }
            if weight <= 0.0 {
                continue;
            }
            if let Some(probe) = self.probe(index) {
                let light = light(probe);
                for (sum, value) in out.iter_mut().zip(light) {
                    *sum += weight * value;
                }
            }
        }
        out
    }

    /// Number of `Z` slices in one row of [`Self::atlas_rgba`]: as many as fit across it.
    #[inline]
    pub fn atlas_slices_per_row(&self) -> u32 {
        (MAX_IRRADIANCE_ATLAS_EXTENT / self.counts[0]).min(self.counts[2])
    }

    /// Number of rows of `Z` slices in [`Self::atlas_rgba`].
    #[inline]
    pub fn atlas_slice_rows(&self) -> u32 {
        self.counts[2].div_ceil(self.atlas_slices_per_row())
    }

    /// Width and height in texels of [`Self::atlas_rgba`].
    #[inline]
    pub fn atlas_size(&self) -> [u32; 2] {
        let [nx, ny, _] = self.counts;
        [
            nx * self.atlas_slices_per_row(),
            ny * 6 * self.atlas_slice_rows(),
        ]
    }

    /// The probes as rows of linear RGBA texels (alpha `1.0`), [`Self::atlas_size`] in extent.
    ///
    /// Each `Z` slice is a block `counts.x` wide and `6 * counts.y` high, its six faces
    /// stacked. The blocks fill the atlas row by row, [`Self::atlas_slices_per_row`] to a row,
    /// so face `f` of the probe at `(x, y, z)` is the texel at column
    /// `(z % per_row) * counts.x + x` and row `((z / per_row) * 6 + f) * counts.y + y`. Within
    /// one slice and face, neighbouring texels are neighbouring probes, so a bilinear read blends
    /// along `X` and `Y`. Texels past the last slice are black.
    pub fn atlas_rgba(&self) -> Vec<[f32; 4]> {
        let [nx, ny, nz] = self.counts;
        let per_row = self.atlas_slices_per_row();
        let [width, height] = self.atlas_size();
        let mut texels = Vec::with_capacity((width * height) as usize);
        for slice_row in 0..self.atlas_slice_rows() {
            for face in 0..6 {
                for y in 0..ny {
                    for z in slice_row * per_row..(slice_row + 1) * per_row {
                        for x in 0..nx {
                            let [r, g, b] = if z < nz {
                                self.probes[((z * ny + y) * nx + x) as usize].faces[face]
                            } else {
                                [0.0; 3]
                            };
                            texels.push([r, g, b, 1.0]);
                        }
                    }
                }
            }
        }
        texels
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: [f32; 3], b: [f32; 3]) -> bool {
        a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5)
    }

    /// Red toward `+X`, green toward `+Y`, blue toward `+Z`, black on the negative faces.
    fn rgb_cube() -> AmbientCube {
        AmbientCube::new([
            [1.0, 0.0, 0.0],
            [0.0; 3],
            [0.0, 1.0, 0.0],
            [0.0; 3],
            [0.0, 0.0, 1.0],
            [0.0; 3],
        ])
    }

    #[test]
    fn ambient_cube_picks_the_faces_a_normal_leans_toward() {
        let cube = rgb_cube();
        assert!(close(cube.evaluate(Vec3::X * 3.0), [1.0, 0.0, 0.0]));
        assert!(close(cube.evaluate(Vec3::NEG_X), [0.0; 3]));
        assert!(close(
            cube.evaluate(Vec3::new(1.0, 1.0, 0.0)),
            [0.5, 0.5, 0.0]
        ));
        assert!(close(cube.evaluate(Vec3::ZERO), [0.0; 3]));
        // The weights of a unit normal sum to one, so uniform light stays uniform.
        let grey = AmbientCube::uniform([0.25; 3]);
        assert!(close(grey.evaluate(Vec3::new(0.3, -0.8, 0.5)), [0.25; 3]));
        assert!(close(grey.mean(), [0.25; 3]));
        assert!(close(cube.mean(), [1.0 / 6.0; 3]));
    }

    #[test]
    fn sample_ambient_is_the_mean_of_the_faces_between_probes() {
        // Black at x = 0; at x = 4 only the +X face is lit, so its mean is a sixth of it.
        let volume = IrradianceVolume::from_fn(
            Vec3::ZERO,
            Vec3::new(4.0, 0.0, 0.0),
            [2, 1, 1],
            |position| {
                let mut cube = AmbientCube::BLACK;
                cube.faces[0] = [position.x * 1.5, 0.0, position.x * 3.0];
                cube
            },
        )
        .with_intensity(2.0);
        assert!(close(
            volume.sample_ambient(Vec3::new(2.0, 1.0, 1.0)),
            [1.0, 0.0, 2.0]
        ));
        assert!(close(volume.sample_ambient(Vec3::NEG_X), [0.0; 3]));
    }

    #[test]
    fn sample_blends_between_probes_and_clamps_outside_the_box() {
        // Two probes along X: black at x = 0, white at x = 4.
        let volume = IrradianceVolume::from_fn(
            Vec3::ZERO,
            Vec3::new(4.0, 0.0, 0.0),
            [2, 1, 1],
            |position| AmbientCube::uniform([position.x / 4.0; 3]),
        );
        assert_eq!(volume.probe_position([1, 0, 0]), Vec3::new(4.0, 0.0, 0.0));
        assert!(close(
            volume.sample(Vec3::new(1.0, 9.0, -9.0), Vec3::Y),
            [0.25; 3]
        ));
        assert!(close(
            volume.sample(Vec3::new(-5.0, 0.0, 0.0), Vec3::Y),
            [0.0; 3]
        ));
        assert!(close(
            volume.sample(Vec3::new(50.0, 0.0, 0.0), Vec3::Y),
            [1.0; 3]
        ));
        assert!(close(
            volume.sample(Vec3::splat(f32::NAN), Vec3::Y),
            [0.0; 3]
        ));

        let doubled = volume.clone().with_intensity(2.0);
        assert!(close(
            doubled.sample(Vec3::new(2.0, 0.0, 0.0), Vec3::Y),
            [1.0; 3]
        ));
        assert_eq!(volume.clone().with_intensity(f32::NAN).intensity, 0.0);
        assert_eq!(volume.with_intensity(-1.0).intensity, 0.0);
    }

    #[test]
    fn counts_are_kept_within_the_atlas_and_corners_are_ordered() {
        let volume = IrradianceVolume::new(Vec3::ONE, Vec3::NEG_ONE, [0, 5000, 5000]);
        assert_eq!(volume.counts(), [1, MAX_IRRADIANCE_ATLAS_EXTENT / 6, 2048]);
        assert_eq!((volume.min(), volume.max()), (Vec3::NEG_ONE, Vec3::ONE));
        let [width, height] = volume.atlas_size();
        assert!(width <= MAX_IRRADIANCE_ATLAS_EXTENT && height <= MAX_IRRADIANCE_ATLAS_EXTENT);

        // An ordinary grid keeps every probe: its slices wrap onto further rows of the atlas.
        let wide = IrradianceVolume::new(Vec3::ZERO, Vec3::ONE, [100, 2, 100]);
        assert_eq!(wide.counts(), [100, 2, 100]);
        assert_eq!(
            (wide.atlas_slices_per_row(), wide.atlas_slice_rows()),
            (20, 5)
        );
        assert_eq!(wide.atlas_size(), [2000, 60]);
    }

    #[test]
    fn slices_that_do_not_fit_one_row_wrap_onto_the_next() {
        // 1024 probes wide: two slices to a row, so the third starts a second row.
        let mut volume = IrradianceVolume::new(Vec3::ZERO, Vec3::ONE, [1024, 1, 3]);
        assert!(volume.set_probe([5, 0, 1], AmbientCube::uniform([0.5; 3])));
        assert!(volume.set_probe([5, 0, 2], rgb_cube()));
        let [width, height] = volume.atlas_size();
        assert_eq!([width, height], [2048, 12]);
        let atlas = volume.atlas_rgba();
        assert_eq!(atlas.len(), (width * height) as usize);
        let texel = |column: u32, row: u32| atlas[(row * width + column) as usize];
        // Slice 1 sits beside slice 0 in the first row.
        assert_eq!(texel(1024 + 5, 3), [0.5, 0.5, 0.5, 1.0]);
        // Slice 2 opens the second row: faces +X and +Z are rows 6 and 10.
        assert_eq!(texel(5, 6), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(texel(5, 10), [0.0, 0.0, 1.0, 1.0]);
        // The unused block beside it is black.
        assert_eq!(texel(1024 + 5, 6), [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn set_probe_changes_the_revision_and_the_atlas_texel() {
        let mut volume = IrradianceVolume::new(Vec3::ZERO, Vec3::ONE, [2, 3, 2]);
        let before = volume.content_id();
        assert!(!volume.set_probe([2, 0, 0], rgb_cube()));
        assert_eq!(volume.content_id(), before);
        assert!(volume.set_probe([1, 2, 1], rgb_cube()));
        assert_ne!(volume.content_id(), before);
        assert_eq!(volume.probe([1, 2, 1]), Some(&rgb_cube()));
        assert_eq!(volume.probe([0, 3, 0]), None);

        let [width, height] = volume.atlas_size();
        assert_eq!([width, height], [4, 18]);
        let atlas = volume.atlas_rgba();
        assert_eq!(atlas.len(), (width * height) as usize);
        // Face +Y (index 2) of probe (1, 2, 1): column 1 * 2 + 1, row 2 * 3 + 2.
        let texel = |column: u32, row: u32| atlas[(row * width + column) as usize];
        assert_eq!(texel(3, 8), [0.0, 1.0, 0.0, 1.0]);
        // Face +X (index 0) of the same probe, and an untouched probe beside it.
        assert_eq!(texel(3, 2), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(texel(2, 2), [0.0, 0.0, 0.0, 1.0]);
    }
}
