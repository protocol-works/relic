//! Procedural watertight sculpted monument generators (`57,600`-triangle helical trefoil &
//! `50,624`-triangle classical amphora) and travertine flagstone PBR textures for [`super::MeshletLod`].

#[cfg(feature = "meshlets")]
use std::f32::consts::TAU;
#[cfg(feature = "meshlets")]
use std::sync::{Arc, OnceLock};

use relic_core::Texture2D;
use relic_core::glam::Vec3;
use relic_core::math::hash;
#[cfg(feature = "meshlets")]
use relic_core::{MeshletDag, Vertex, build_meshlet_dag_indexed};

#[cfg(feature = "meshlets")]
pub(super) struct CourtyardPrototypes {
    pub hero_dag: Arc<MeshletDag>,
    pub amphora_dag: Arc<MeshletDag>,
}

#[cfg(feature = "meshlets")]
pub(super) fn courtyard_prototypes() -> &'static CourtyardPrototypes {
    static PROTOS: OnceLock<CourtyardPrototypes> = OnceLock::new();
    PROTOS.get_or_init(|| {
        let (hero_verts, hero_idx) = sculpt_helical_trefoil_monument(320, 90);
        let (amp_verts, amp_idx) = sculpt_carved_amphora_statue(224, 112);
        CourtyardPrototypes {
            hero_dag: Arc::new(build_meshlet_dag_indexed(&hero_verts, &hero_idx)),
            amphora_dag: Arc::new(build_meshlet_dag_indexed(&amp_verts, &amp_idx)),
        }
    })
}

/// Generates a closed, watertight `2 * u_segs * v_segs`-triangle sculpted helical `(2, 3)`
/// Baroque trefoil monument with 8 spiral flutes and secondary relief beads.
#[cfg(feature = "meshlets")]
fn sculpt_helical_trefoil_monument(u_segs: usize, v_segs: usize) -> (Vec<Vertex>, Vec<u32>) {
    let knot_center = |u: f32| -> Vec3 {
        let r = 1.05 + 0.36 * (3.0 * u).cos();
        Vec3::new(
            r * (2.0 * u).cos(),
            1.68 + r * (2.0 * u).sin() * 0.88,
            0.46 * (3.0 * u).sin(),
        )
    };

    let surface_point = |u: f32, v: f32| -> Vec3 {
        let eps = 1e-3;
        let p = knot_center(u);
        let tangent = (knot_center(u + eps) - knot_center(u - eps)).normalize_or_zero();
        let ref_up = if tangent.z.abs() < 0.9 {
            Vec3::Z
        } else {
            Vec3::X
        };
        let n_frame = tangent.cross(ref_up).normalize_or_zero();
        let b_frame = tangent.cross(n_frame).normalize_or_zero();

        let flutes = 0.14 * (8.0 * v + 6.0 * u).cos() + 0.045 * (16.0 * v - 9.0 * u).cos();
        let swell = 1.0 + 0.10 * (3.0 * u).sin();
        let radius = 0.31 * swell * (1.0 + flutes);
        let (sv, cv) = v.sin_cos();
        p + (n_frame * cv + b_frame * sv) * radius
    };

    let mut vertices = Vec::with_capacity(u_segs * v_segs);
    let du = TAU / (u_segs as f32);
    let dv = TAU / (v_segs as f32);
    let eps_u = du * 0.25;
    let eps_v = dv * 0.25;

    for iu in 0..u_segs {
        let u = (iu as f32) * du;
        for iv in 0..v_segs {
            let v = (iv as f32) * dv;
            let pos = surface_point(u, v);
            let dp_du = surface_point(u + eps_u, v) - surface_point(u - eps_u, v);
            let dp_dv = surface_point(u, v + eps_v) - surface_point(u, v - eps_v);
            let normal = dp_dv.cross(dp_du).normalize_or_zero();
            vertices.push(Vertex {
                pos: pos.to_array(),
                normal: if normal.length_squared() > 0.25 {
                    normal.to_array()
                } else {
                    [0.0, 1.0, 0.0]
                },
                uv: [
                    (iu as f32) / (u_segs as f32) * 6.0,
                    (iv as f32) / (v_segs as f32),
                ],
            });
        }
    }

    let mut indices = Vec::with_capacity(u_segs * v_segs * 6);
    for iu in 0..u_segs {
        let nu = (iu + 1) % u_segs;
        for iv in 0..v_segs {
            let nv = (iv + 1) % v_segs;
            let i00 = (iu * v_segs + iv) as u32;
            let i10 = (nu * v_segs + iv) as u32;
            let i11 = (nu * v_segs + nv) as u32;
            let i01 = (iu * v_segs + nv) as u32;
            indices.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
        }
    }
    (vertices, indices)
}

/// Generates a closed, watertight carved classical amphora / urn monument with gadrooned ribs,
/// shoulder molding, fluted neck, and sealed polar caps.
#[cfg(feature = "meshlets")]
fn sculpt_carved_amphora_statue(rings: usize, slices: usize) -> (Vec<Vertex>, Vec<u32>) {
    let profile_radius = |t: f32, theta: f32| -> (f32, f32) {
        let y = t * 3.25;
        let base = if t < 0.12 {
            let s = t / 0.12;
            0.62 - 0.24 * s * s
        } else if t < 0.24 {
            let s = (t - 0.12) / 0.12;
            0.38 + 0.06 * (s * std::f32::consts::PI).sin()
        } else if t < 0.64 {
            let s = (t - 0.24) / 0.40;
            0.40 + 0.56 * (s * std::f32::consts::PI * 0.88).sin()
        } else if t < 0.84 {
            let s = (t - 0.64) / 0.20;
            0.64 - 0.24 * (s * std::f32::consts::PI * 0.5).sin()
        } else {
            let s = (t - 0.84) / 0.16;
            0.40 + 0.18 * (s * std::f32::consts::PI * 0.85).sin() - 0.28 * s * s
        };

        let gadroon_mask = ((t - 0.22) / 0.42).clamp(0.0, 1.0).sin();
        let gadroons = 0.052 * gadroon_mask * (18.0 * theta + 2.0 * t).cos();
        let guilloche_mask = (1.0 - ((t - 0.62).abs() / 0.14).clamp(0.0, 1.0)).powi(2);
        let guilloche = 0.018 * guilloche_mask * (18.0 * theta).cos();
        let neck_mask =
            ((t - 0.66) / 0.20).clamp(0.0, 1.0) * (1.0 - ((t - 0.86) / 0.10).clamp(0.0, 1.0));
        let neck_flutes = 0.026 * neck_mask * (14.0 * theta).cos();

        ((base + gadroons + guilloche + neck_flutes).max(0.05), y)
    };

    let sample_pos = |t: f32, theta: f32| -> Vec3 {
        let (r, y) = profile_radius(t, theta);
        let (st, ct) = theta.sin_cos();
        Vec3::new(r * ct, y, r * st)
    };

    let mut vertices = Vec::with_capacity(rings * slices + 2);
    let bottom_idx = 0_u32;
    vertices.push(Vertex {
        pos: [0.0, 0.0, 0.0],
        normal: [0.0, -1.0, 0.0],
        uv: [0.5, 0.0],
    });

    for ir in 0..rings {
        let t = ((ir + 1) as f32) / ((rings + 1) as f32);
        for is in 0..slices {
            let theta = (is as f32) / (slices as f32) * TAU;
            let p = sample_pos(t, theta);
            let dp_dt = sample_pos((t + 0.003).min(0.999), theta)
                - sample_pos((t - 0.003).max(0.001), theta);
            let dp_da = sample_pos(t, theta + 0.01) - sample_pos(t, theta - 0.01);
            let n = dp_dt.cross(dp_da).normalize_or_zero();
            vertices.push(Vertex {
                pos: p.to_array(),
                normal: if n.length_squared() > 0.25 {
                    n.to_array()
                } else {
                    [1.0, 0.0, 0.0]
                },
                uv: [(is as f32) / (slices as f32) * 3.0, t * 2.0],
            });
        }
    }

    let top_idx = vertices.len() as u32;
    vertices.push(Vertex {
        pos: [0.0, 3.28, 0.0],
        normal: [0.0, 1.0, 0.0],
        uv: [0.5, 2.0],
    });

    let ring_vert = |r: usize, s: usize| -> u32 { 1 + (r * slices + (s % slices)) as u32 };
    let mut indices = Vec::with_capacity(rings * slices * 6);

    for is in 0..slices {
        let a = ring_vert(0, is);
        let b = ring_vert(0, is + 1);
        indices.extend_from_slice(&[bottom_idx, a, b]);
    }
    for ir in 0..(rings - 1) {
        for is in 0..slices {
            let i00 = ring_vert(ir, is);
            let i01 = ring_vert(ir, is + 1);
            let i10 = ring_vert(ir + 1, is);
            let i11 = ring_vert(ir + 1, is + 1);
            indices.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
        }
    }
    let last = rings - 1;
    for is in 0..slices {
        let a = ring_vert(last, is);
        let b = ring_vert(last, is + 1);
        indices.extend_from_slice(&[a, top_idx, b]);
    }

    (vertices, indices)
}

/// Procedural travertine flagstone albedo + tangent-space normal map so the courtyard floor and
/// colonnade masonry have real-world stone blocks and mortar joints.
pub(super) fn build_flagstone_textures() -> (Texture2D, Texture2D) {
    let size = 128_u32;
    let mut albedo = Vec::with_capacity((size * size * 4) as usize);
    let mut heights = vec![0.0_f32; (size * size) as usize];

    for y in 0..size {
        for x in 0..size {
            let row = y / 32;
            let stagger = (row & 1) * 32;
            let bx = (x + stagger) / 64;
            let lx = (x + stagger) % 64;
            let ly = y % 32;
            let mortar = !(2..62).contains(&lx) || !(2..30).contains(&ly);
            let tile_tint = (hash((row * 31 + bx * 97) as i32, 1) - 0.5) * 22.0;
            let grain = (hash((y * 257 + x) as i32, 3) - 0.5) * 10.0;

            if mortar {
                albedo.extend_from_slice(&[92, 84, 74, 255]);
                heights[(y * size + x) as usize] = 0.0;
            } else {
                let r = (182.0 + tile_tint + grain).clamp(110.0, 225.0) as u8;
                let g = (168.0 + tile_tint * 0.9 + grain).clamp(100.0, 212.0) as u8;
                let b = (146.0 + tile_tint * 0.8 + grain).clamp(88.0, 195.0) as u8;
                albedo.extend_from_slice(&[r, g, b, 255]);
                heights[(y * size + x) as usize] = 1.0 + grain * 0.015;
            }
        }
    }

    let mut normal_rgba = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            let xm = (x + size - 1) % size;
            let xp = (x + 1) % size;
            let ym = (y + size - 1) % size;
            let yp = (y + 1) % size;
            let dx = heights[(y * size + xp) as usize] - heights[(y * size + xm) as usize];
            let dy = heights[(yp * size + x) as usize] - heights[(ym * size + x) as usize];
            let n = Vec3::new(-dx * 1.6, -dy * 1.6, 1.0).normalize();
            let encode = |c: f32| ((c * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
            normal_rgba.extend_from_slice(&[encode(n.x), encode(n.y), encode(n.z), 255]);
        }
    }

    (
        Texture2D::from_rgba8(size, size, albedo),
        Texture2D::from_linear_rgba8(size, size, normal_rgba),
    )
}
