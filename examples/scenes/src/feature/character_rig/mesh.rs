//! Procedural PBR textures and skinning loft/shell primitives for `character-rig`.

mod garments;
mod regalia;

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use relic_core::glam::{Quat, Vec3};
use relic_core::math::hash;
use relic_core::{MeshData, Scene, StandardMaterial, Texture2D, Vertex};

use super::BONE_COUNT;

pub(super) type SkinWeight = ([u16; 4], [f32; 4]);

pub(super) struct SkinnedSubmesh {
    pub(super) name: &'static str,
    pub(super) data: MeshData,
    pub(super) joints: Vec<[u16; 4]>,
    pub(super) weights: Vec<[f32; 4]>,
    pub(super) material: StandardMaterial,
}

#[derive(Default)]
pub(super) struct SkinBuilder {
    pub(super) verts: Vec<Vertex>,
    pub(super) joints: Vec<[u16; 4]>,
    pub(super) weights: Vec<[f32; 4]>,
    pub(super) indices: Vec<u16>,
}

impl SkinBuilder {
    pub(super) fn finish(self, name: &'static str, material: StandardMaterial) -> SkinnedSubmesh {
        let mut data = MeshData::new(self.verts, self.indices);
        data.optimize_vertex_cache();
        SkinnedSubmesh {
            name,
            data,
            joints: self.joints,
            weights: self.weights,
            material,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct ProfileRing {
    pub(super) center: Vec3,
    pub(super) rot: Quat,
    pub(super) rx: f32,
    pub(super) rz: f32,
    pub(super) joints: [u16; 4],
    pub(super) weights: [f32; 4],
    pub(super) v_uv: f32,
}

#[inline]
pub(super) fn single_bone(b: usize) -> SkinWeight {
    ([b as u16, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
}

#[inline]
pub(super) fn dual_bone(a: usize, b: usize, t: f32) -> SkinWeight {
    let w = t.clamp(0.0, 1.0);
    let s = w * w * (3.0 - 2.0 * w);
    if a == b || s <= 1e-5 {
        single_bone(a)
    } else if s >= 1.0 - 1e-5 {
        single_bone(b)
    } else {
        ([a as u16, b as u16, 0, 0], [1.0 - s, s, 0.0, 0.0])
    }
}

/// Converts a scalar heightfield (`0..1`) of side `side` into a linear tangent-space normal map.
pub(super) fn normal_map_from_height(height: &[f32], side: u32, strength: f32) -> Texture2D {
    let s = i64::from(side);
    let at = |x: i64, y: i64| height[(y.rem_euclid(s) * s + x.rem_euclid(s)) as usize];
    let mut rgba = Vec::with_capacity(height.len() * 4);
    for y in 0..s {
        for x in 0..s {
            let du = (at(x + 1, y) - at(x - 1, y)) * strength;
            let dv = (at(x, y + 1) - at(x, y - 1)) * strength;
            let n = Vec3::new(-du, -dv, 1.0).normalize();
            for axis in [n.x, n.y, n.z] {
                rgba.push(((axis * 0.5 + 0.5) * 255.0).round() as u8);
            }
            rgba.push(255);
        }
    }
    Texture2D::from_linear_rgba8(side, side, rgba).with_anisotropy(8)
}

fn value_noise(x: f32, y: f32, period: i32, seed: i32) -> f32 {
    let (ix, iy) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - x.floor(), y - y.floor());
    let corner = |dx: i32, dy: i32| {
        let cx = (ix + dx).rem_euclid(period);
        let cy = (iy + dy).rem_euclid(period);
        hash(cx + cy * period, seed)
    };
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let top = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * sx;
    let bottom = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * sx;
    top + (bottom - top) * sy
}

/// Deep indigo-slate herringbone woven wool texture + cloth normal map for the tunic & cowl.
fn indigo_cloth_textures() -> (Texture2D, Texture2D) {
    const SIDE: u32 = 128;
    let mut rgba = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut height = Vec::with_capacity((SIDE * SIDE) as usize);
    for y in 0..SIDE {
        let v = y as f32 / SIDE as f32;
        for x in 0..SIDE {
            let u = x as f32 / SIDE as f32;
            let zig = if (x / 8) % 2 == 0 {
                (u * 32.0 + v * 32.0) * TAU
            } else {
                (u * 32.0 - v * 32.0) * TAU
            };
            let twill = zig.sin() * 0.5 + 0.5;
            let broad = value_noise(u * 6.0, v * 6.0, 6, 311);
            let yarn = value_noise(u * 32.0, v * 32.0, 32, 347);
            height.push(0.5 + (twill - 0.5) * 0.22 + (yarn - 0.5) * 0.16);
            let shade = 0.84 + (twill - 0.5) * 0.16 + (broad - 0.5) * 0.18 + (yarn - 0.5) * 0.09;
            rgba.extend_from_slice(&[
                (23.0 * shade).clamp(0.0, 255.0) as u8,
                (36.0 * shade).clamp(0.0, 255.0) as u8,
                (68.0 * shade).clamp(0.0, 255.0) as u8,
                255,
            ]);
        }
    }
    (
        Texture2D::from_rgba8(SIDE, SIDE, rgba).with_anisotropy(8),
        normal_map_from_height(&height, SIDE, 1.35),
    )
}

/// Subtle pebble leather / brushed metal micro-normal map.
fn leather_grain_normal() -> Texture2D {
    const SIDE: u32 = 128;
    let mut height = Vec::with_capacity((SIDE * SIDE) as usize);
    for y in 0..SIDE {
        let v = y as f32 / SIDE as f32;
        for x in 0..SIDE {
            let u = x as f32 / SIDE as f32;
            let pebble = value_noise(u * 28.0, v * 28.0, 28, 419);
            let fine = value_noise(u * 56.0, v * 56.0, 56, 443);
            height.push(0.5 + (pebble - 0.5) * 0.28 + (fine - 0.5) * 0.14);
        }
    }
    normal_map_from_height(&height, SIDE, 1.3)
}

/// Royal crimson crushed-velvet cloak albedo (with gold embroidered bottom hem border) + nap normal.
fn crimson_cloak_textures() -> (Texture2D, Texture2D) {
    const SIDE: u32 = 256;
    let mut rgba = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut height = Vec::with_capacity((SIDE * SIDE) as usize);
    for y in 0..SIDE {
        let v = y as f32 / SIDE as f32;
        for x in 0..SIDE {
            let u = x as f32 / SIDE as f32;
            let nap = value_noise(u * 36.0, v * 36.0, 36, 509);
            let crush = value_noise(u * 8.0, v * 8.0, 8, 541);
            let diamond =
                ((u * 28.0 * PI).sin().abs() + ((v - 0.925) * 44.0 * PI).sin().abs()) > 1.15;
            let gold_band = (0.905..=0.958).contains(&v);
            let gold_pin = (0.882..=0.892).contains(&v) || (0.968..=0.978).contains(&v);
            let is_gold = gold_pin || (gold_band && diamond);

            let h = if is_gold {
                0.72 + (nap - 0.5) * 0.10
            } else {
                0.48 + (nap - 0.5) * 0.24 + (crush - 0.5) * 0.20
            };
            height.push(h);

            let (r, g, b) = if is_gold {
                let s = 0.88 + (nap - 0.5) * 0.18;
                (218.0 * s, 168.0 * s, 74.0 * s)
            } else {
                let s = 0.78 + (crush - 0.5) * 0.24 + (nap - 0.5) * 0.12;
                (126.0 * s, 19.0 * s, 35.0 * s)
            };
            rgba.extend_from_slice(&[
                r.clamp(0.0, 255.0) as u8,
                g.clamp(0.0, 255.0) as u8,
                b.clamp(0.0, 255.0) as u8,
                255,
            ]);
        }
    }
    (
        Texture2D::from_rgba8(SIDE, SIDE, rgba).with_anisotropy(8),
        normal_map_from_height(&height, SIDE, 1.5),
    )
}

/// Lofts a sequence of elliptical `ProfileRing`s into `out`, automatically orienting normals and
/// triangle winding outward (`(p1 - p0) x (p2 - p0)` aligned with radial outward normal).
pub(super) fn append_lofted_rings(
    out: &mut SkinBuilder,
    rings: &[ProfileRing],
    sides: u16,
    cap_ends: bool,
) {
    if rings.len() < 2 || sides < 4 {
        return;
    }
    let r_count = rings.len();
    let s_count = usize::from(sides);
    let mut grid = vec![Vec3::ZERO; r_count * (s_count + 1)];

    for (r, ring) in rings.iter().enumerate() {
        for s in 0..=s_count {
            let ang = if s == s_count {
                0.0
            } else {
                (s as f32 / s_count as f32) * TAU
            };
            let (sa, ca) = ang.sin_cos();
            let local = Vec3::new(ring.rx * ca, 0.0, ring.rz * sa);
            grid[r * (s_count + 1) + s] = ring.center + ring.rot * local;
        }
    }

    let mid_r = r_count / 2;
    let p_cur = grid[mid_r * (s_count + 1)];
    let p_u1 = grid[mid_r * (s_count + 1) + 1];
    let p_um = grid[mid_r * (s_count + 1) + (s_count - 1)];
    let r_prev = mid_r.saturating_sub(1);
    let r_next = (mid_r + 1).min(r_count - 1);
    let dp_du0 = p_u1 - p_um;
    let dp_dv0 = grid[r_next * (s_count + 1)] - grid[r_prev * (s_count + 1)];
    let radial0 = p_cur - rings[mid_r].center;
    let flip = dp_du0.cross(dp_dv0).dot(radial0) < 0.0;

    let base = out.verts.len() as u16;
    for (r, ring) in rings.iter().enumerate() {
        let rp = r.saturating_sub(1);
        let rn = (r + 1).min(r_count - 1);
        for s in 0..=s_count {
            let su_prev = if s == 0 { s_count - 1 } else { s - 1 };
            let su_next = if s >= s_count - 1 {
                (s + 1) % s_count
            } else {
                s + 1
            };
            let p = grid[r * (s_count + 1) + s];
            let dp_du = grid[r * (s_count + 1) + su_next] - grid[r * (s_count + 1) + su_prev];
            let dp_dv = grid[rn * (s_count + 1) + s] - grid[rp * (s_count + 1) + s];
            let mut n = if flip {
                dp_dv.cross(dp_du)
            } else {
                dp_du.cross(dp_dv)
            };
            if n.length_squared() < 1e-10 {
                n = p - ring.center;
            }
            let n = n.try_normalize().unwrap_or(Vec3::Y);
            out.verts.push(Vertex {
                pos: p.to_array(),
                normal: n.to_array(),
                uv: [s as f32 / s_count as f32, ring.v_uv],
            });
            out.joints.push(ring.joints);
            out.weights.push(ring.weights);
        }
    }

    let stride = sides + 1;
    for r in 0..(r_count as u16 - 1) {
        for s in 0..sides {
            let i0 = base + r * stride + s;
            let i1 = i0 + 1;
            let i2 = i0 + stride;
            let i3 = i2 + 1;
            if flip {
                out.indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            } else {
                out.indices.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
            }
        }
    }

    if cap_ends {
        let axis_dir = (rings[r_count - 1].center - rings[0].center)
            .try_normalize()
            .unwrap_or(Vec3::Y);
        for (end_r, n_dir) in [(0usize, -axis_dir), (r_count - 1, axis_dir)] {
            let ring = &rings[end_r];
            if ring.rx.max(ring.rz) < 1e-4 {
                continue;
            }
            let cap_center_idx = out.verts.len() as u16;
            out.verts.push(Vertex {
                pos: (ring.center + n_dir * (ring.rx.min(ring.rz) * 0.22)).to_array(),
                normal: n_dir.to_array(),
                uv: [0.5, ring.v_uv],
            });
            out.joints.push(ring.joints);
            out.weights.push(ring.weights);

            let ring_start = out.verts.len() as u16;
            for s in 0..=s_count {
                let p = grid[end_r * (s_count + 1) + s];
                let edge_n = ((p - ring.center).normalize_or_zero() * 0.35 + n_dir * 0.85)
                    .try_normalize()
                    .unwrap_or(n_dir);
                out.verts.push(Vertex {
                    pos: p.to_array(),
                    normal: edge_n.to_array(),
                    uv: [s as f32 / s_count as f32, ring.v_uv],
                });
                out.joints.push(ring.joints);
                out.weights.push(ring.weights);
            }
            let p_c = Vec3::from_array(out.verts[usize::from(cap_center_idx)].pos);
            let p_0 = Vec3::from_array(out.verts[usize::from(ring_start)].pos);
            let p_1 = Vec3::from_array(out.verts[usize::from(ring_start + 1)].pos);
            let cap_flip = (p_0 - p_c).cross(p_1 - p_c).dot(n_dir) < 0.0;
            for s in 0..sides {
                let a = ring_start + s;
                let b = a + 1;
                if cap_flip {
                    out.indices.extend_from_slice(&[cap_center_idx, b, a]);
                } else {
                    out.indices.extend_from_slice(&[cap_center_idx, a, b]);
                }
            }
        }
    }
}

/// Appends an oriented ellipsoid rigidly weighted to `skin`.
pub(super) fn append_ellipsoid(
    out: &mut SkinBuilder,
    center: Vec3,
    rot: Quat,
    radii: Vec3,
    skin: SkinWeight,
    stacks: u16,
    slices: u16,
) {
    let base = out.verts.len() as u16;
    for r in 0..=stacks {
        let v = f32::from(r) / f32::from(stacks);
        let phi = v * PI;
        let (sp, cp) = phi.sin_cos();
        for s in 0..=slices {
            let u = f32::from(s) / f32::from(slices);
            let theta = if s == slices { 0.0 } else { u * TAU };
            let (st, ct) = theta.sin_cos();
            let unit = Vec3::new(sp * st, cp, sp * ct);
            let p = center + rot * (unit * radii);
            let local_n = (unit / radii.max(Vec3::splat(1e-4))).normalize();
            let n = (rot * local_n).normalize();
            out.verts.push(Vertex {
                pos: p.to_array(),
                normal: n.to_array(),
                uv: [u, v],
            });
            out.joints.push(skin.0);
            out.weights.push(skin.1);
        }
    }
    let stride = slices + 1;
    for r in 0..stacks {
        for s in 0..slices {
            let i0 = base + r * stride + s;
            let i1 = i0 + 1;
            let i2 = i0 + stride;
            let i3 = i2 + 1;
            out.indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }
}

/// Appends a double-walled arched shell (shoulder pauldrons, hood cowl, gorget, and brow crest).
#[expect(
    clippy::too_many_arguments,
    reason = "parametric curved armor/hood shell takes center, basis, angular span, thickness, and skin"
)]
pub(super) fn append_arched_shell(
    out: &mut SkinBuilder,
    center: Vec3,
    rot: Quat,
    radii: Vec3,
    u_range: (f32, f32),
    v_range: (f32, f32),
    thickness: f32,
    skin: SkinWeight,
    rows: u16,
    cols: u16,
) {
    for &(scale_off, inward) in &[(1.0_f32, false), (1.0 - thickness, true)] {
        let base = out.verts.len() as u16;
        let rad = radii * scale_off;
        for r in 0..=rows {
            let tv = f32::from(r) / f32::from(rows);
            let phi = v_range.0 + (v_range.1 - v_range.0) * tv;
            let (sp, cp) = phi.sin_cos();
            for c in 0..=cols {
                let tu = f32::from(c) / f32::from(cols);
                let theta = u_range.0 + (u_range.1 - u_range.0) * tu;
                let (st, ct) = theta.sin_cos();
                let unit = Vec3::new(sp * st, cp, sp * ct);
                let p = center + rot * (unit * rad);
                let mut n = (rot * (unit / rad.max(Vec3::splat(1e-4))).normalize()).normalize();
                if inward {
                    n = -n;
                }
                out.verts.push(Vertex {
                    pos: p.to_array(),
                    normal: n.to_array(),
                    uv: [tu, tv],
                });
                out.joints.push(skin.0);
                out.weights.push(skin.1);
            }
        }
        let stride = cols + 1;
        let check_p0 = Vec3::from_array(out.verts[usize::from(base)].pos);
        let check_p1 = Vec3::from_array(out.verts[usize::from(base + 1)].pos);
        let check_p2 = Vec3::from_array(out.verts[usize::from(base + stride)].pos);
        let check_n = Vec3::from_array(out.verts[usize::from(base)].normal);
        let flip = (check_p1 - check_p0)
            .cross(check_p2 - check_p0)
            .dot(check_n)
            < 0.0;
        for r in 0..rows {
            for c in 0..cols {
                let i0 = base + r * stride + c;
                let i1 = i0 + 1;
                let i2 = i0 + stride;
                let i3 = i2 + 1;
                if flip {
                    out.indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
                } else {
                    out.indices.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
                }
            }
        }
    }
}

/// Builds all five multi-material skinned sub-meshes and registers their procedural PBR textures.
pub(super) fn build_character_submeshes(
    scene: &mut Scene,
    bind_pos: &[Vec3; BONE_COUNT],
) -> Vec<SkinnedSubmesh> {
    let (indigo_alb, indigo_nrm) = indigo_cloth_textures();
    let indigo_alb_id = scene.add_texture(indigo_alb);
    let indigo_nrm_id = scene.add_texture(indigo_nrm);

    let grain_nrm_id = scene.add_texture(leather_grain_normal());

    let (cloak_alb, cloak_nrm) = crimson_cloak_textures();
    let cloak_alb_id = scene.add_texture(cloak_alb);
    let cloak_nrm_id = scene.add_texture(cloak_nrm);

    let tunic_mat = StandardMaterial::dielectric_hex(0xffffff, 0.78)
        .with_albedo_map(indigo_alb_id)
        .with_normal_map(indigo_nrm_id)
        .with_normal_scale(0.60)
        .with_uv_scale(3.0, 3.0)
        .with_sheen(0.22, 0.64, 0x4e6aa8);

    let leather_mat = StandardMaterial::from_hex(0x3a2218)
        .with_normal_map(grain_nrm_id)
        .with_normal_scale(0.45)
        .with_uv_scale(4.0, 4.0)
        .with_roughness(0.46)
        .with_metallic(0.05);

    let armor_mat = StandardMaterial::metal_hex(0xdca950, 0.26)
        .with_normal_map(grain_nrm_id)
        .with_normal_scale(0.18)
        .with_uv_scale(3.0, 3.0)
        .with_rim(0.32);

    let eyes_mat = StandardMaterial::from_hex(0xffc64c)
        .with_emissive(4.8)
        .with_roughness(0.14);

    let cloak_mat = StandardMaterial::dielectric_hex(0xffffff, 0.85)
        .with_albedo_map(cloak_alb_id)
        .with_normal_map(cloak_nrm_id)
        .with_normal_scale(0.60)
        .with_double_sided(true)
        .with_sheen(0.82, 0.48, 0xd83a56)
        .with_rim(0.20);
    #[cfg(feature = "pbr-strand")]
    let cloak_mat = cloak_mat.with_strand(
        relic_core::StrandParams::velvet(1.20)
            .with_primary_shift(-0.08)
            .with_secondary_shift(0.14)
            .with_secondary_tint(0xe04864)
            .with_tangent_rotation(FRAC_PI_2),
    );
    #[cfg(not(feature = "pbr-strand"))]
    let _ = FRAC_PI_2;

    vec![
        garments::build_tunic_submesh(bind_pos, tunic_mat),
        garments::build_leather_submesh(bind_pos, leather_mat),
        regalia::build_armor_submesh(bind_pos, armor_mat),
        regalia::build_eyes_submesh(bind_pos, eyes_mat),
        regalia::build_cloak_submesh(bind_pos, cloak_mat),
    ]
}
