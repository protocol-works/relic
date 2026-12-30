//! Convex polyhedron representation and procedural builders for 3D Voronoi fracturing.

use std::collections::BTreeMap;
use std::f64::consts::TAU;

use glam::{DVec3, Vec2, Vec3};

use crate::geometry::{MeshData, Vertex};
use crate::raycast::Aabb;

/// One planar convex polygonal boundary face of a [`ConvexPolyhedron`].
#[derive(Clone, Debug, PartialEq)]
pub struct ConvexFace {
    /// Counter-clockwise vertex indices into [`ConvexPolyhedron::vertices`].
    pub indices: Vec<usize>,
    /// Per-corner `[0..1]` exterior surface UVs aligned with [`Self::indices`].
    pub uvs: Vec<Vec2>,
    /// Outward unit face normal.
    pub normal: Vec3,
}

/// Closed, outward-wound 3D convex polyhedron suitable for exact half-space Voronoi fracturing.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvexPolyhedron {
    /// Unique 3D vertex positions in local space.
    pub vertices: Vec<Vec3>,
    /// Outward-wound planar polygonal boundary faces closing the polyhedron.
    pub faces: Vec<ConvexFace>,
}

impl ConvexPolyhedron {
    /// Constructs a convex polyhedron from raw `vertices` and outward-wound polygonal `faces`.
    #[inline]
    pub fn new(vertices: Vec<Vec3>, faces: Vec<ConvexFace>) -> Self {
        Self { vertices, faces }
    }

    /// Builds an axis-aligned box spanning `-half_extents..=+half_extents` around the origin
    /// with six outward-wound quad faces and standard `[0, 1]` face UVs.
    pub fn from_box(half_extents: Vec3) -> Self {
        let he = Vec3::new(
            if half_extents.x.is_finite() {
                half_extents.x.abs().max(1e-4)
            } else {
                0.5
            },
            if half_extents.y.is_finite() {
                half_extents.y.abs().max(1e-4)
            } else {
                0.5
            },
            if half_extents.z.is_finite() {
                half_extents.z.abs().max(1e-4)
            } else {
                0.5
            },
        );
        let (hx, hy, hz) = (he.x, he.y, he.z);
        let vertices = vec![
            Vec3::new(-hx, -hy, -hz), // 0
            Vec3::new(hx, -hy, -hz),  // 1
            Vec3::new(hx, hy, -hz),   // 2
            Vec3::new(-hx, hy, -hz),  // 3
            Vec3::new(-hx, -hy, hz),  // 4
            Vec3::new(hx, -hy, hz),   // 5
            Vec3::new(hx, hy, hz),    // 6
            Vec3::new(-hx, hy, hz),   // 7
        ];
        let quad_uvs = vec![
            Vec2::new(0.0, 1.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(0.0, 0.0),
        ];
        let faces = vec![
            // +Z front
            ConvexFace {
                indices: vec![4, 5, 6, 7],
                uvs: quad_uvs.clone(),
                normal: Vec3::Z,
            },
            // -Z back
            ConvexFace {
                indices: vec![1, 0, 3, 2],
                uvs: quad_uvs.clone(),
                normal: Vec3::NEG_Z,
            },
            // +X right
            ConvexFace {
                indices: vec![5, 1, 2, 6],
                uvs: quad_uvs.clone(),
                normal: Vec3::X,
            },
            // -X left
            ConvexFace {
                indices: vec![0, 4, 7, 3],
                uvs: quad_uvs.clone(),
                normal: Vec3::NEG_X,
            },
            // +Y top
            ConvexFace {
                indices: vec![7, 6, 2, 3],
                uvs: quad_uvs.clone(),
                normal: Vec3::Y,
            },
            // -Y bottom
            ConvexFace {
                indices: vec![0, 1, 5, 4],
                uvs: quad_uvs,
                normal: Vec3::NEG_Y,
            },
        ];
        Self { vertices, faces }
    }

    /// Builds a vertical `+Y` frustum / column drum / prism of `height` centered at `y = 0` with
    /// `radial_segments >= 3` side quads and two `N`-gon endcaps.
    pub fn from_frustum(
        radius_bottom: f32,
        radius_top: f32,
        height: f32,
        radial_segments: u32,
    ) -> Self {
        let rb = if radius_bottom.is_finite() {
            radius_bottom.abs().max(1e-4)
        } else {
            0.5
        };
        let rt = if radius_top.is_finite() {
            radius_top.abs().max(1e-4)
        } else {
            0.5
        };
        let h = if height.is_finite() {
            height.abs().max(1e-4)
        } else {
            1.0
        };
        let segs = radial_segments.clamp(3, 128) as usize;
        let hy = 0.5 * h;

        let mut vertices = Vec::with_capacity(segs * 2);
        for i in 0..segs {
            let angle = TAU * (i as f64) / (segs as f64);
            let (s, c) = angle.sin_cos();
            // Ordered so increasing `i` winds CCW around `+Y` when viewed from `+Y`:
            // `(x = sin, z = cos)` has `(p1 - p0) x_xz` -> let's check:
            // At i=0: (0, 1) (+Z). At i=1: (+sin, +cos) (+X, +Z).
            // From +Z toward +X around +Y: +Z x +X = +Y! So `0 -> 1 -> 2 ...` winds CCW around +Y!
            vertices.push(Vec3::new(rb * (s as f32), -hy, rb * (c as f32)));
        }
        for i in 0..segs {
            let angle = TAU * (i as f64) / (segs as f64);
            let (s, c) = angle.sin_cos();
            vertices.push(Vec3::new(rt * (s as f32), hy, rt * (c as f32)));
        }

        let mut faces = Vec::with_capacity(segs + 2);
        for i in 0..segs {
            let next = (i + 1) % segs;
            let b0 = i;
            let b1 = next;
            let t1 = segs + next;
            let t0 = segs + i;
            let p0 = vertices[b0];
            let p1 = vertices[b1];
            let pt = vertices[t0];
            let normal = (p1 - p0).cross(pt - p0).normalize_or(Vec3::Z);
            let u0 = (i as f32) / (segs as f32);
            let u1 = ((i + 1) as f32) / (segs as f32);
            faces.push(ConvexFace {
                indices: vec![b0, b1, t1, t0],
                uvs: vec![
                    Vec2::new(u0, 1.0),
                    Vec2::new(u1, 1.0),
                    Vec2::new(u1, 0.0),
                    Vec2::new(u0, 0.0),
                ],
                normal,
            });
        }

        // Top cap (+Y): `segs + 0, segs + 1, ...` winds CCW around +Y.
        let mut top_indices = Vec::with_capacity(segs);
        let mut top_uvs = Vec::with_capacity(segs);
        for i in 0..segs {
            let angle = TAU * (i as f64) / (segs as f64);
            let (s, c) = angle.sin_cos();
            top_indices.push(segs + i);
            top_uvs.push(Vec2::new(0.5 + 0.5 * (s as f32), 0.5 + 0.5 * (c as f32)));
        }
        faces.push(ConvexFace {
            indices: top_indices,
            uvs: top_uvs,
            normal: Vec3::Y,
        });

        // Bottom cap (-Y): reverse order so it winds CCW around -Y.
        let mut bot_indices = Vec::with_capacity(segs);
        let mut bot_uvs = Vec::with_capacity(segs);
        for rev in (0..segs).rev() {
            let angle = TAU * (rev as f64) / (segs as f64);
            let (s, c) = angle.sin_cos();
            bot_indices.push(rev);
            bot_uvs.push(Vec2::new(0.5 + 0.5 * (s as f32), 0.5 - 0.5 * (c as f32)));
        }
        faces.push(ConvexFace {
            indices: bot_indices,
            uvs: bot_uvs,
            normal: Vec3::NEG_Y,
        });

        Self { vertices, faces }
    }

    /// Builds a classical 9-face convex obelisk (square base, 4 tapered shaft faces, and 4
    /// pyramidion tip faces) centered vertically so its total height `shaft_height + tip_height`
    /// spans `-total_h/2 .. +total_h/2`.
    ///
    /// To preserve strict convexity where the shaft meets the pyramidion, `top_half_width` is
    /// clamped so the pyramidion slope is at least as steep inward as the shaft taper.
    pub fn from_obelisk(
        base_half_width: f32,
        top_half_width: f32,
        shaft_height: f32,
        tip_height: f32,
    ) -> Self {
        let bw = if base_half_width.is_finite() {
            base_half_width.abs().max(1e-3)
        } else {
            0.4
        };
        let sh = if shaft_height.is_finite() {
            shaft_height.abs().max(1e-3)
        } else {
            2.4
        };
        let th = if tip_height.is_finite() {
            tip_height.abs().max(1e-3)
        } else {
            0.5
        };
        // Convexity at the shoulder requires `(tw - 0) / th >= (bw - tw) / sh`
        // => `tw * (1/th + 1/sh) >= bw / sh` => `tw >= bw * th / (sh + th) + eps`.
        let min_convex_tw = (bw * th / (sh + th)) * 1.02;
        let tw = if top_half_width.is_finite() {
            top_half_width.abs().clamp(min_convex_tw, bw)
        } else {
            (bw * 0.68).max(min_convex_tw)
        };

        let total_h = sh + th;
        let y0 = -0.5 * total_h;
        let y1 = y0 + sh;
        let y2 = 0.5 * total_h;

        let vertices = vec![
            // Base ring (CCW around +Y: +Z,+X -> ... wait: (-x, +z), (+x, +z), (+x, -z), (-x, -z))
            Vec3::new(-bw, y0, bw),  // 0
            Vec3::new(bw, y0, bw),   // 1
            Vec3::new(bw, y0, -bw),  // 2
            Vec3::new(-bw, y0, -bw), // 3
            // Shoulder ring
            Vec3::new(-tw, y1, tw),  // 4
            Vec3::new(tw, y1, tw),   // 5
            Vec3::new(tw, y1, -tw),  // 6
            Vec3::new(-tw, y1, -tw), // 7
            // Apex
            Vec3::new(0.0, y2, 0.0), // 8
        ];

        let mut faces = Vec::with_capacity(9);
        // Bottom face (-Y)
        faces.push(ConvexFace {
            indices: vec![3, 2, 1, 0],
            uvs: vec![
                Vec2::new(0.0, 0.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(1.0, 1.0),
                Vec2::new(0.0, 1.0),
            ],
            normal: Vec3::NEG_Y,
        });

        let shaft_v_top = th / total_h;
        for side in 0..4 {
            let next = (side + 1) % 4;
            let (b0, b1, s1, s0) = (side, next, 4 + next, 4 + side);
            let n_shaft = (vertices[b1] - vertices[b0])
                .cross(vertices[s0] - vertices[b0])
                .normalize_or(Vec3::Z);
            faces.push(ConvexFace {
                indices: vec![b0, b1, s1, s0],
                uvs: vec![
                    Vec2::new(0.0, 1.0),
                    Vec2::new(1.0, 1.0),
                    Vec2::new(1.0, shaft_v_top),
                    Vec2::new(0.0, shaft_v_top),
                ],
                normal: n_shaft,
            });

            let n_tip = (vertices[s1] - vertices[s0])
                .cross(vertices[8] - vertices[s0])
                .normalize_or(Vec3::Y);
            faces.push(ConvexFace {
                indices: vec![s0, s1, 8],
                uvs: vec![
                    Vec2::new(0.0, shaft_v_top),
                    Vec2::new(1.0, shaft_v_top),
                    Vec2::new(0.5, 0.0),
                ],
                normal: n_tip,
            });
        }

        Self { vertices, faces }
    }

    /// Converts a closed, outward-wound convex [`MeshData`] into a [`ConvexPolyhedron`] by welding
    /// coincident vertex positions so adjacent triangles share topological vertex indices.
    pub fn from_convex_mesh(mesh: &MeshData) -> Option<Self> {
        let aabb = mesh.local_aabb()?;
        if mesh.indices.len() < 12 {
            return None;
        }
        let extent = aabb.size().max_element().max(1e-4);
        let inv = 1e5 / f64::from(extent);
        let quantize = |p: Vec3| -> [i64; 3] {
            [
                (f64::from(p.x) * inv).round() as i64,
                (f64::from(p.y) * inv).round() as i64,
                (f64::from(p.z) * inv).round() as i64,
            ]
        };

        let mut vert_map: BTreeMap<[i64; 3], usize> = BTreeMap::new();
        let mut vertices: Vec<Vec3> = Vec::new();
        let mut faces: Vec<ConvexFace> = Vec::with_capacity(mesh.triangle_count());

        for tri in mesh.indices.as_chunks::<3>().0 {
            let (Some(va), Some(vb), Some(vc)) = (
                mesh.vertices.get(usize::from(tri[0])),
                mesh.vertices.get(usize::from(tri[1])),
                mesh.vertices.get(usize::from(tri[2])),
            ) else {
                continue;
            };
            let [pa, pb, pc] = [va, vb, vc].map(|v| Vec3::from(v.pos));
            let cross = (pb - pa).cross(pc - pa);
            if cross.length_squared() <= 1e-14 {
                continue;
            }
            let mut ids = [0_usize; 3];
            for (slot, p) in ids.iter_mut().zip([pa, pb, pc]) {
                let key = quantize(p);
                *slot = *vert_map.entry(key).or_insert_with(|| {
                    let idx = vertices.len();
                    vertices.push(p);
                    idx
                });
            }
            if ids[0] == ids[1] || ids[1] == ids[2] || ids[2] == ids[0] {
                continue;
            }
            faces.push(ConvexFace {
                indices: ids.to_vec(),
                uvs: vec![Vec2::from(va.uv), Vec2::from(vb.uv), Vec2::from(vc.uv)],
                normal: cross.normalize(),
            });
        }

        if vertices.len() < 4 || faces.len() < 4 {
            return None;
        }
        Some(Self { vertices, faces })
    }

    /// Tight local-space [`Aabb`] of this polyhedron (`None` when empty).
    pub fn local_aabb(&self) -> Option<Aabb> {
        let first = *self.vertices.first()?;
        let mut lo = first;
        let mut hi = first;
        for &v in &self.vertices[1..] {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        Some(Aabb::new(lo, hi))
    }

    /// Computes `(volume, volume_centroid)` in `f64` using the divergence theorem.
    pub fn volume_and_centroid(&self) -> (f32, Vec3) {
        if self.vertices.is_empty() || self.faces.is_empty() {
            return (0.0, Vec3::ZERO);
        }
        let inv_n = 1.0 / (self.vertices.len() as f64);
        let p_ref = self
            .vertices
            .iter()
            .fold(DVec3::ZERO, |acc, &v| acc + v.as_dvec3())
            * inv_n;

        let mut total_vol = 0.0_f64;
        let mut weighted_com = DVec3::ZERO;
        for face in &self.faces {
            if face.indices.len() < 3 {
                continue;
            }
            let Some(&v0) = self.vertices.get(face.indices[0]) else {
                continue;
            };
            let a = v0.as_dvec3() - p_ref;
            for pair in face.indices[1..].windows(2) {
                let (Some(&v1), Some(&v2)) =
                    (self.vertices.get(pair[0]), self.vertices.get(pair[1]))
                else {
                    continue;
                };
                let b = v1.as_dvec3() - p_ref;
                let c = v2.as_dvec3() - p_ref;
                let tet_vol = a.dot(b.cross(c)) / 6.0;
                total_vol += tet_vol;
                weighted_com += tet_vol * ((a + b + c) * 0.25);
            }
        }
        if total_vol.abs() <= 1e-15 {
            return (0.0, p_ref.as_vec3());
        }
        let com = p_ref + weighted_com / total_vol;
        (total_vol.max(0.0) as f32, com.as_vec3())
    }

    /// Total exterior surface area of all faces.
    pub fn surface_area(&self) -> f32 {
        let mut area = 0.0_f64;
        for face in &self.faces {
            if face.indices.len() < 3 {
                continue;
            }
            let Some(&v0) = self.vertices.get(face.indices[0]) else {
                continue;
            };
            let a = v0.as_dvec3();
            for pair in face.indices[1..].windows(2) {
                let (Some(&v1), Some(&v2)) =
                    (self.vertices.get(pair[0]), self.vertices.get(pair[1]))
                else {
                    continue;
                };
                let b = v1.as_dvec3();
                let c = v2.as_dvec3();
                area += (b - a).cross(c - a).length() * 0.5;
            }
        }
        area as f32
    }

    /// Materializes this unfractured convex polyhedron into an outward-wound [`MeshData`].
    pub fn to_mesh_data(&self) -> MeshData {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for face in &self.faces {
            let m = face.indices.len();
            if m < 3 || face.uvs.len() < m || vertices.len() + m >= usize::from(u16::MAX) {
                continue;
            }
            let base = vertices.len() as u16;
            let normal = face.normal.normalize_or(Vec3::Y).to_array();
            for (&vi, &uv) in face.indices.iter().zip(&face.uvs).take(m) {
                let pos = self.vertices.get(vi).copied().unwrap_or(Vec3::ZERO);
                vertices.push(Vertex::new(pos.to_array(), normal, uv.to_array()));
            }
            for k in 1..(m as u16 - 1) {
                indices.extend_from_slice(&[base, base + k, base + k + 1]);
            }
        }
        MeshData::new(vertices, indices)
    }
}
