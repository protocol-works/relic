//! Configuration, vertex/simulation GPU data layouts, and initial mesh builders for
//! [`super::GpuSpringCloth`].

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use wgpu::util::DeviceExt;

/// Packed CPU-readback vertex & simulation record for one [`super::GpuSpringCloth`] control-grid
/// node (64 bytes, 16-byte aligned).
///
/// Reconstructed on demand by [`super::GpuSpringCloth::read_vertices`] from the compact `32 B` GPU
/// simulation state with smooth area-weighted unit normals, implicit `(u, v)` coordinates, and
/// border-trimmed linear RGB vertex colors.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuClothVertex {
    /// `xyz` = world-space vertex position; `w` = inverse mass (`0.0` = pinned, `1.0` = free).
    pub pos_inv_mass: [f32; 4],
    /// `xyz` = world-space vertex velocity; `w` = reserved (`0.0`).
    pub prev_or_vel: [f32; 4],
    /// `xyz` = smooth area-weighted unit world normal; `w` = `u` texture coordinate (`0.0..=1.0`).
    pub normal_u: [f32; 4],
    /// `xyz` = **linear** RGB vertex color tint; `w` = `v` texture coordinate (`0.0..=1.0`).
    pub color_v: [f32; 4],
}

impl GpuClothVertex {
    /// World-space vertex position.
    #[inline]
    pub fn position(&self) -> Vec3 {
        Vec3::new(
            self.pos_inv_mass[0],
            self.pos_inv_mass[1],
            self.pos_inv_mass[2],
        )
    }

    /// Inverse mass (`0.0` when pinned).
    #[inline]
    pub fn inv_mass(&self) -> f32 {
        self.pos_inv_mass[3]
    }

    /// Smooth unit world normal.
    #[inline]
    pub fn normal(&self) -> Vec3 {
        Vec3::new(self.normal_u[0], self.normal_u[1], self.normal_u[2])
    }
}

/// Compact `32 B` hot GPU PBD ping-pong state (`50%` smaller than [`GpuClothVertex`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(in crate::compute) struct GpuClothSimNode {
    /// `xyz` = world-space control-node position; `w` = inverse mass (`0.0` = pinned, `1.0` = free).
    pub(in crate::compute) pos_inv_mass: [f32; 4],
    /// Substep scratch (`xyz` = strain-damped reference position, `w` = encoded contact/friction)
    /// finalized to (`xyz` = world velocity, `w` = active collider support flag `0.0` or `1.0`).
    pub(in crate::compute) prev_or_vel: [f32; 4],
}

/// Boundary pinning constraint mode for [`super::GpuSpringCloth`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ClothPins {
    /// Pins every vertex along the top edge (`row == 0`), forming a hanging curtain.
    #[default]
    TopEdge,
    /// Pins only the top-left `(0, 0)` and top-right `(cols - 1, 0)` corners, forming a draped
    /// canopy or cape.
    TopCorners,
    /// Pins every vertex along the vertical left edge (`col == 0`), forming a banner waving
    /// horizontally from a flagpole.
    LeftFlagpole,
}

/// Physical simulation, world placement, collision skin, anti-kink bending, bicubic upsampling,
/// and Cook-Torrance PBR material settings for [`super::GpuSpringCloth`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClothParams {
    /// World-space translation offset applied when seeding initial cloth vertices
    /// (default [`Vec3::ZERO`]).
    pub origin: Vec3,
    /// Constant world-space gravitational acceleration (default `Vec3::new(0.0, -9.81, 0.0)`).
    pub gravity: Vec3,
    /// Mean world-space wind velocity driving aerodynamic pressure and drag
    /// (default `Vec3::new(4.5, 0.0, 0.6)`).
    pub wind: Vec3,
    /// Amplitude of traveling sinusoidal wind-gust turbulence (default `1.25`).
    pub wind_turbulence: f32,
    /// Structural Hooke spring stiffness coefficient (shear uses `0.45×`, bend uses `0.18×`;
    /// default `380.0`).
    pub stiffness: f32,
    /// Exponential velocity damping coefficient in `1/s` (default `2.8`).
    pub damping: f32,
    /// Surface collision skin offset in world units maintained above `TriMesh` triangles and
    /// rigid-body primitives so cloth facets never poke through colliders (default `0.035`).
    pub collision_margin: f32,
    /// Optional 3D sphere obstacle `(center, radius)` around which the cloth drapes smoothly
    /// (default `None`).
    pub sphere_collider: Option<(Vec3, f32)>,
    /// Out-of-plane 2D Laplacian anti-kink bending filter strength in `[0.0, 1.0]`
    /// (default `0.22`). Suppresses 1-vertex Nyquist `(-1)^c` sawtooth kinks while leaving
    /// macroscopic billowing wind waves undamped.
    pub bend_smoothing: f32,
    /// Vertex-shader Catmull-Rom bicubic render subdivision factor per control cell (`1..=4`,
    /// default `2` — rendering a `48×32` control grid as a silky `95×63` = `11,656`-triangle mesh
    /// at zero extra PBD compute cost).
    pub render_subdivision: u32,
    /// **Linear** RGB surface albedo for double-sided Cook-Torrance GGX shading
    /// (default `[0.82, 0.16, 0.22]`).
    pub albedo: [f32; 3],
    /// Metallic factor in `[0.0, 1.0]` (default `0.08`).
    pub metallic: f32,
    /// Perceptual roughness in `[0.04, 1.0]` (default `0.42`).
    pub roughness: f32,
}

impl Default for ClothParams {
    fn default() -> Self {
        Self::new()
    }
}

impl ClothParams {
    /// Default crimson fabric preset under Earth gravity, gentle breeze, `render_subdivision = 2`,
    /// and `bend_smoothing = 0.22`.
    #[inline]
    pub const fn new() -> Self {
        Self {
            origin: Vec3::ZERO,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            wind: Vec3::new(4.5, 0.0, 0.6),
            wind_turbulence: 1.25,
            stiffness: 380.0,
            damping: 2.8,
            collision_margin: 0.035,
            sphere_collider: None,
            bend_smoothing: 0.22,
            render_subdivision: 2,
            albedo: [0.82, 0.16, 0.22],
            metallic: 0.08,
            roughness: 0.42,
        }
    }

    /// Sets [`Self::origin`] world-space initial translation offset.
    #[inline]
    #[must_use]
    pub const fn with_origin(mut self, origin: Vec3) -> Self {
        self.origin = origin;
        self
    }

    /// Sets [`Self::gravity`].
    #[inline]
    #[must_use]
    pub const fn with_gravity(mut self, gravity: Vec3) -> Self {
        self.gravity = gravity;
        self
    }

    /// Sets [`Self::wind`] and [`Self::wind_turbulence`].
    #[inline]
    #[must_use]
    pub const fn with_wind(mut self, wind: Vec3, turbulence: f32) -> Self {
        self.wind = wind;
        self.wind_turbulence = turbulence;
        self
    }

    /// Sets [`Self::stiffness`] and [`Self::damping`].
    #[inline]
    #[must_use]
    pub const fn with_springs(mut self, stiffness: f32, damping: f32) -> Self {
        self.stiffness = stiffness;
        self.damping = damping;
        self
    }

    /// Sets [`Self::collision_margin`] surface skin offset above `TriMesh` and rigid-body
    /// colliders.
    #[inline]
    #[must_use]
    pub const fn with_collision_margin(mut self, collision_margin: f32) -> Self {
        self.collision_margin = collision_margin;
        self
    }

    /// Sets [`Self::sphere_collider`] (`Some((center, radius))` enables smooth 3D sphere repulsion).
    #[inline]
    #[must_use]
    pub const fn with_sphere_collider(mut self, collider: Option<(Vec3, f32)>) -> Self {
        self.sphere_collider = collider;
        self
    }

    /// Sets [`Self::bend_smoothing`] (`0.0..=1.0`) out-of-plane 2D Laplacian anti-kink factor.
    #[inline]
    #[must_use]
    pub const fn with_bend_smoothing(mut self, factor: f32) -> Self {
        self.bend_smoothing = factor.clamp(0.0, 1.0);
        self
    }

    /// Sets [`Self::render_subdivision`] (`1..=4`) Geometry-Image Catmull-Rom bicubic render
    /// upsampling factor.
    #[inline]
    #[must_use]
    pub const fn with_render_subdivision(mut self, subdiv: u32) -> Self {
        self.render_subdivision = if subdiv < 1 {
            1
        } else if subdiv > 4 {
            4
        } else {
            subdiv
        };
        self
    }

    /// Sets PBR [`Self::albedo`], [`Self::metallic`], and [`Self::roughness`].
    #[inline]
    #[must_use]
    pub const fn with_material(mut self, albedo: [f32; 3], metallic: f32, roughness: f32) -> Self {
        self.albedo = albedo;
        self.metallic = metallic;
        self.roughness = roughness;
        self
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(in crate::compute) struct ClothSimUniforms {
    pub(in crate::compute) grid_counts: [u32; 4],
    pub(in crate::compute) rest_stiff_damp: [f32; 4],
    pub(in crate::compute) gravity_dt: [f32; 4],
    pub(in crate::compute) wind_turb: [f32; 4],
    pub(in crate::compute) sphere: [f32; 4],
    pub(in crate::compute) time_sweep: [f32; 4],
    pub(in crate::compute) origin_frame_dt: [f32; 4],
    /// `[width, height, pins_code, bend_smoothing]`.
    pub(in crate::compute) extent_pins: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(in crate::compute) struct ClothPackUniforms {
    /// `[cols, rows, vertex_count, row_stride_texels]`.
    pub(in crate::compute) grid_stride: [u32; 4],
}

pub(super) const fn cloth_pins_code(pins: ClothPins) -> f32 {
    match pins {
        ClothPins::TopEdge => 0.0,
        ClothPins::TopCorners => 1.0,
        ClothPins::LeftFlagpole => 2.0,
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(in crate::compute) struct ClothDrawUniforms {
    pub(in crate::compute) view_proj: [[f32; 4]; 4],
    pub(in crate::compute) camera_pos: [f32; 4],
    pub(in crate::compute) sun_dir_diffuse: [f32; 4],
    pub(in crate::compute) sun_color_spec: [f32; 4],
    pub(in crate::compute) ambient_rim: [f32; 4],
    pub(in crate::compute) albedo_metallic: [f32; 4],
    pub(in crate::compute) mat_fog: [f32; 4],
    pub(in crate::compute) fog_color: [f32; 4],
    /// `[cols, rows, subdiv, render_cols]`.
    pub(in crate::compute) grid_subdiv: [u32; 4],
}

pub(super) fn build_initial_cloth_sim_nodes(
    cols: u32,
    rows: u32,
    width: f32,
    height: f32,
    origin: Vec3,
    pins: ClothPins,
) -> Vec<GpuClothSimNode> {
    let mut nodes = Vec::with_capacity((cols * rows) as usize);
    let flag_cos = 0.5_f32;
    let flag_sin = 0.866_025_4_f32;

    for r in 0..rows {
        let v = (r as f32) / ((rows - 1) as f32);
        for c in 0..cols {
            let u = (c as f32) / ((cols - 1) as f32);
            let pinned = match pins {
                ClothPins::TopEdge => r == 0,
                ClothPins::TopCorners => r == 0 && (c == 0 || c + 1 == cols),
                ClothPins::LeftFlagpole => c == 0,
            };
            let inv_mass = if pinned { 0.0 } else { 1.0 };
            let local_pos = match pins {
                ClothPins::LeftFlagpole => Vec3::new(
                    -0.5 * width + u * width * flag_cos,
                    (0.5 - v) * height,
                    u * width * flag_sin,
                ),
                ClothPins::TopEdge | ClothPins::TopCorners => {
                    Vec3::new((u - 0.5) * width, (0.5 - v) * height, 0.0)
                }
            };
            let pos = local_pos + origin;
            nodes.push(GpuClothSimNode {
                pos_inv_mass: [pos.x, pos.y, pos.z, inv_mass],
                prev_or_vel: [0.0; 4],
            });
        }
    }
    nodes
}

pub(super) fn reconstruct_cloth_vertices(
    nodes: &[GpuClothSimNode],
    cols: u32,
    rows: u32,
) -> Vec<GpuClothVertex> {
    let cols_usize = cols as usize;
    let rows_usize = rows as usize;
    let pos_at = |c: usize, r: usize| -> Vec3 {
        let p = nodes[r * cols_usize + c].pos_inv_mass;
        Vec3::new(p[0], p[1], p[2])
    };

    let mut out = Vec::with_capacity(nodes.len());
    for r in 0..rows_usize {
        let v = (r as f32) / ((rows - 1).max(1) as f32);
        for c in 0..cols_usize {
            let u = (c as f32) / ((cols - 1).max(1) as f32);
            let node = &nodes[r * cols_usize + c];
            let pl = pos_at(c.saturating_sub(1), r);
            let pr = pos_at((c + 1).min(cols_usize - 1), r);
            let pu = pos_at(c, r.saturating_sub(1));
            let pd = pos_at(c, (r + 1).min(rows_usize - 1));
            let n_sum = (pr - pl).cross(pu - pd);
            let unit_n = if n_sum.length_squared() > 1e-12 {
                n_sum.normalize()
            } else {
                Vec3::Z
            };
            let border = (u.min(1.0 - u).min(v.min(1.0 - v)) * 14.0).clamp(0.0, 1.0);
            let tint = 0.88 + 0.12 * border;

            out.push(GpuClothVertex {
                pos_inv_mass: node.pos_inv_mass,
                prev_or_vel: [
                    node.prev_or_vel[0],
                    node.prev_or_vel[1],
                    node.prev_or_vel[2],
                    0.0,
                ],
                normal_u: [unit_n.x, unit_n.y, unit_n.z, u],
                color_v: [tint, tint, tint, v],
            });
        }
    }
    out
}

pub(super) fn create_subdivided_index_buffer(
    device: &wgpu::Device,
    cols: u32,
    rows: u32,
    subdiv: u32,
) -> wgpu::Buffer {
    let s = subdiv.clamp(1, 4);
    let r_cols = (cols - 1) * s + 1;
    let r_rows = (rows - 1) * s + 1;
    let indices = build_cloth_grid_indices(r_cols, r_rows);
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("relic-compute-cloth-ib"),
        contents: bytemuck::cast_slice(&indices),
        usage: wgpu::BufferUsages::INDEX,
    })
}

fn build_cloth_grid_indices(cols: u32, rows: u32) -> Vec<u32> {
    let quads = ((cols - 1) * (rows - 1)) as usize;
    let mut indices = Vec::with_capacity(quads * 6);
    for r in 0..(rows - 1) {
        for c in 0..(cols - 1) {
            let i00 = r * cols + c;
            let i10 = i00 + 1;
            let i01 = i00 + cols;
            let i11 = i01 + 1;
            indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
        }
    }
    indices
}
