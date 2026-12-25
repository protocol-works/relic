//! Lightmap UV generation: box-projected charts packed into a square with texel padding.

use glam::{Mat4, Vec2, Vec3};

use crate::geometry::{MeshData, Vertex};

/// How [`unwrap_lightmap_uvs`] sizes and spaces the charts it packs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnwrapOptions {
    /// Lightmap texels per unit of surface length, measured after [`Self::transform`]
    /// (`> 0.0`, default `8.0`).
    pub texels_per_unit: f32,
    /// Empty texels kept between neighbouring charts and around the square (default `2`, at
    /// most a quarter of [`Self::max_resolution`]), so a bilinear read near a chart's edge never
    /// reaches another chart.
    pub padding: u32,
    /// Largest side of the packed square in texels (default `1024`). A mesh that needs more is
    /// packed at a lower density.
    pub max_resolution: u32,
    /// Transform applied to positions before measuring them: pass a mesh's world matrix so a
    /// scaled mesh receives texels in proportion to its size in the world.
    pub transform: Mat4,
}

impl Default for UnwrapOptions {
    fn default() -> Self {
        Self {
            texels_per_unit: 8.0,
            padding: 2,
            max_resolution: 1024,
            transform: Mat4::IDENTITY,
        }
    }
}

impl UnwrapOptions {
    /// Sets the texel density; non-finite and non-positive values keep the current one.
    #[must_use]
    pub fn with_texels_per_unit(mut self, texels_per_unit: f32) -> Self {
        if texels_per_unit.is_finite() && texels_per_unit > 0.0 {
            self.texels_per_unit = texels_per_unit;
        }
        self
    }

    /// Sets the number of empty texels between charts.
    #[must_use]
    pub const fn with_padding(mut self, padding: u32) -> Self {
        self.padding = padding;
        self
    }

    /// Sets the largest side of the packed square in texels (at least `8`).
    #[must_use]
    pub fn with_max_resolution(mut self, max_resolution: u32) -> Self {
        self.max_resolution = max_resolution.max(8);
        self
    }

    /// Sets the transform positions are measured under.
    #[must_use]
    pub const fn with_transform(mut self, transform: Mat4) -> Self {
        self.transform = transform;
        self
    }
}

/// A mesh with generated lightmap UVs, from [`unwrap_lightmap_uvs`].
#[derive(Clone, Debug, PartialEq)]
pub struct LightmapUnwrap {
    /// The mesh with [`MeshData::lightmap_uvs`] filled in. Vertices shared between charts are
    /// duplicated, so it can hold more vertices than the source; triangles keep their order.
    pub mesh: MeshData,
    /// Side in texels of the square the UVs were packed for: chart corners sit on texel centres
    /// of a lightmap this size, and [`UnwrapOptions::padding`] is measured in its texels.
    pub resolution: u32,
    /// Number of charts the surface was cut into.
    pub chart_count: usize,
}

/// Index `0..6` of the axis direction `normal` leans toward most: `+X`, `-X`, `+Y`, `-Y`, `+Z`,
/// `-Z`.
fn dominant_axis(normal: Vec3) -> usize {
    let abs = normal.abs();
    let axis = if abs.x >= abs.y && abs.x >= abs.z {
        0
    } else if abs.y >= abs.z {
        1
    } else {
        2
    };
    axis * 2 + usize::from(normal[axis] < 0.0)
}

/// Drops the coordinate along the chart's axis.
fn project(position: Vec3, axis: usize) -> Vec2 {
    match axis / 2 {
        0 => Vec2::new(position.z, position.y),
        1 => Vec2::new(position.x, position.z),
        _ => Vec2::new(position.x, position.y),
    }
}

fn find(parents: &mut [u32], mut node: u32) -> u32 {
    while parents[node as usize] != node {
        let parent = parents[node as usize];
        parents[node as usize] = parents[parent as usize];
        node = parent;
    }
    node
}

/// Places `sizes` rectangles (each grown by `padding`) on shelves inside a square of `side`
/// texels, tallest first. Returns each rectangle's origin, or `None` when they do not fit.
pub(super) fn pack_rects(sizes: &[[u32; 2]], padding: u32, side: u32) -> Option<Vec<[u32; 2]>> {
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    order.sort_by(|&a, &b| sizes[b][1].cmp(&sizes[a][1]).then(a.cmp(&b)));
    let mut origins = vec![[0u32; 2]; sizes.len()];
    // Sizes come from caller-chosen densities, so the sums are done in 64 bits.
    let (padding, side) = (u64::from(padding), u64::from(side));
    let (mut x, mut y, mut shelf) = (padding, padding, 0u64);
    for index in order {
        let [w, h] = sizes[index].map(u64::from);
        if w + padding * 2 > side {
            return None;
        }
        if x + w + padding > side {
            x = padding;
            y += shelf + padding;
            shelf = 0;
        }
        if y + h + padding > side {
            return None;
        }
        origins[index] = [x as u32, y as u32];
        x += w + padding;
        shelf = shelf.max(h);
    }
    Some(origins)
}

/// Smallest square side that [`pack_rects`] fits `sizes` into, up to `max_side`.
pub(super) fn pack_square(
    sizes: &[[u32; 2]],
    padding: u32,
    max_side: u32,
) -> Option<(u32, Vec<[u32; 2]>)> {
    let pad = u64::from(padding);
    let area = sizes.iter().fold(0u64, |area, &[w, h]| {
        area.saturating_add((u64::from(w) + pad).saturating_mul(u64::from(h) + pad))
    });
    let widest = sizes.iter().map(|s| u64::from(s[0])).max().unwrap_or(1) + pad * 2;
    let wanted = ((area as f64).sqrt().ceil() as u64).max(widest).max(1);
    if wanted > u64::from(max_side) {
        return None;
    }
    let mut side = wanted as u32;
    loop {
        if let Some(origins) = pack_rects(sizes, padding, side) {
            return Some((side, origins));
        }
        if side == max_side {
            return None;
        }
        side = (side + side / 8 + 1).min(max_side);
    }
}

/// Generates a second UV set for `mesh` in which no two triangles overlap, for meshes that were
/// not authored with one.
///
/// Triangles are grouped by the axis their face normal leans toward; each connected group
/// becomes a chart, flattened by dropping that axis. The charts are packed into a square with
/// [`UnwrapOptions::padding`] empty texels between them. A surface is stretched by at most
/// `sqrt(3)` in a chart, and a chart whose surface folds over itself along its axis (an
/// overhang joined to the surface below through a single vertex) overlaps itself.
///
/// Returns `None` for an empty mesh, a mesh with a non-finite position or an index past its
/// last vertex, or when duplicating the vertices shared between charts would exceed the `u16`
/// index range.
pub fn unwrap_lightmap_uvs(mesh: &MeshData, options: &UnwrapOptions) -> Option<LightmapUnwrap> {
    let charts = ChartedMesh::new(mesh, options.transform)?;
    let layout = charts.layout(
        options.texels_per_unit,
        options.padding,
        options.max_resolution,
    )?;
    Some(charts.unwrap(mesh, layout))
}

/// One vertex of an unwrapped mesh: a source vertex as seen by one chart.
struct ChartVertex {
    source: u32,
    chart: u32,
    /// The source position projected along the chart's axis, in world units.
    projected: Vec2,
}

/// A mesh cut into charts: the part of [`unwrap_lightmap_uvs`] that does not depend on the
/// texel density.
pub(super) struct ChartedMesh {
    /// Projected bounds of each chart, in world units.
    bounds: Vec<(Vec2, Vec2)>,
    vertices: Vec<ChartVertex>,
    indices: Vec<u16>,
    /// World-space area of all triangles.
    world_area: f64,
}

/// The UVs of a [`ChartedMesh`] packed at one density.
pub(super) struct ChartLayout {
    resolution: u32,
    uvs: Vec<[f32; 2]>,
}

impl ChartedMesh {
    /// Cuts `mesh`, measured under `transform`, into charts. `None` for the meshes
    /// [`unwrap_lightmap_uvs`] refuses.
    pub(super) fn new(mesh: &MeshData, transform: Mat4) -> Option<Self> {
        let triangle_count = mesh.triangle_count();
        if triangle_count == 0 || mesh.vertices.is_empty() {
            return None;
        }
        let positions: Vec<Vec3> = mesh
            .vertices
            .iter()
            .map(|v| transform.transform_point3(Vec3::from(v.pos)))
            .collect();
        if !positions.iter().all(|position| position.is_finite()) {
            return None;
        }
        let corners = |triangle: usize| -> Option<[usize; 3]> {
            let tri = mesh.indices.get(triangle * 3..triangle * 3 + 3)?;
            let ids = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            ids.iter().all(|&i| i < positions.len()).then_some(ids)
        };

        // Triangles that share a vertex and face the same axis belong to one chart.
        let mut world_area = 0.0_f64;
        let mut axes = vec![2usize; triangle_count];
        let mut parents: Vec<u32> = (0..triangle_count as u32).collect();
        let mut first_user = vec![u32::MAX; positions.len() * 6];
        for (triangle, triangle_axis) in axes.iter_mut().enumerate() {
            let ids = corners(triangle)?;
            let [a, b, c] = ids.map(|i| positions[i]);
            let normal = (b - a).cross(c - a);
            world_area += f64::from(normal.length()) * 0.5;
            let axis = dominant_axis(normal);
            *triangle_axis = axis;
            for id in ids {
                let slot = &mut first_user[id * 6 + axis];
                if *slot == u32::MAX {
                    *slot = triangle as u32;
                } else {
                    let (root_a, root_b) = (
                        find(&mut parents, *slot),
                        find(&mut parents, triangle as u32),
                    );
                    parents[root_b.max(root_a) as usize] = root_b.min(root_a);
                }
            }
        }

        // Number the charts in triangle order, measure each in projected units, and give every
        // (vertex, chart) pair its own vertex.
        let mut chart_of_root = vec![u32::MAX; triangle_count];
        let mut bounds: Vec<(Vec2, Vec2)> = Vec::new();
        let mut vertices: Vec<ChartVertex> = Vec::with_capacity(positions.len());
        let mut indices: Vec<u16> = Vec::with_capacity(triangle_count * 3);
        let mut copies: Vec<Vec<(u32, u16)>> = vec![Vec::new(); positions.len()];
        for (triangle, &axis) in axes.iter().enumerate() {
            let root = find(&mut parents, triangle as u32) as usize;
            if chart_of_root[root] == u32::MAX {
                chart_of_root[root] = bounds.len() as u32;
                bounds.push((Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY)));
            }
            let chart = chart_of_root[root];
            let (min, max) = &mut bounds[chart as usize];
            for id in corners(triangle)? {
                if let Some(&(_, index)) = copies[id].iter().find(|(c, _)| *c == chart) {
                    indices.push(index);
                    continue;
                }
                let index = u16::try_from(vertices.len()).ok()?;
                let projected = project(positions[id], axis);
                *min = min.min(projected);
                *max = max.max(projected);
                vertices.push(ChartVertex {
                    source: id as u32,
                    chart,
                    projected,
                });
                copies[id].push((chart, index));
                indices.push(index);
            }
        }
        bounds
            .iter()
            .all(|(min, max)| min.is_finite() && max.is_finite())
            .then_some(Self {
                bounds,
                vertices,
                indices,
                world_area,
            })
    }

    /// Packs the charts at `texels_per_unit`, halving it until the square fits.
    pub(super) fn layout(
        &self,
        texels_per_unit: f32,
        padding: u32,
        max_resolution: u32,
    ) -> Option<ChartLayout> {
        // Halving would never bring an infinite density down.
        let mut density = if texels_per_unit == f32::INFINITY {
            f32::MAX
        } else {
            texels_per_unit.max(1e-6)
        };
        let max_side = max_resolution.max(8);
        let padding = padding.min(max_side / 4);
        let (resolution, origins) = loop {
            let sizes: Vec<[u32; 2]> = self
                .bounds
                .iter()
                .map(|(min, max)| {
                    let extent = (*max - *min) * density;
                    // One texel more than the extent, so both edges land on texel centres.
                    [extent.x, extent.y].map(|length| (length.ceil() as u32).saturating_add(1))
                })
                .collect();
            if let Some(packed) = pack_square(&sizes, padding, max_side) {
                break packed;
            }
            density *= 0.5;
            if density < 1e-6 {
                return None;
            }
        };
        let uvs = self
            .vertices
            .iter()
            .map(|vertex| {
                let chart = vertex.chart as usize;
                let origin = origins[chart];
                let texel = vertex.projected * density - self.bounds[chart].0 * density
                    + Vec2::new(origin[0] as f32, origin[1] as f32)
                    + Vec2::splat(0.5);
                (texel / resolution as f32).to_array()
            })
            .collect();
        Some(ChartLayout { resolution, uvs })
    }

    /// [`super::receiver_scale`] of the mesh unwrapped with `layout`.
    pub(super) fn receiver_scale(&self, layout: &ChartLayout) -> Option<f64> {
        let mut uv_area = 0.0_f64;
        for triangle in self.indices.as_chunks::<3>().0 {
            let [a, b, c] = triangle.map(|i| Vec2::from(layout.uvs[usize::from(i)]));
            uv_area += f64::from((b - a).perp_dot(c - a).abs()) * 0.5;
        }
        super::scale_of_areas(self.world_area, uv_area)
    }

    /// `mesh`, which this was cut from, with the UVs of `layout`.
    pub(super) fn unwrap(&self, mesh: &MeshData, layout: ChartLayout) -> LightmapUnwrap {
        let vertices: Vec<Vertex> = self
            .vertices
            .iter()
            .map(|vertex| mesh.vertices[vertex.source as usize])
            .collect();
        LightmapUnwrap {
            mesh: MeshData::new(vertices, self.indices.clone()).with_lightmap_uvs(layout.uvs),
            resolution: layout.resolution,
            chart_count: self.bounds.len(),
        }
    }
}
