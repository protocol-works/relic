//! Procedural high-density micro-triangle monument & colonnade generators (`~685k` source
//! triangles memoized via [`OnceLock`]) and 7-material [`GpuMeshletMaterial`] palette for
//! [`super::NaniteVisbufCourtyard`].

#[cfg(feature = "meshlets")]
use std::f32::consts::{PI, TAU};
#[cfg(feature = "meshlets")]
use std::sync::{Arc, OnceLock};

use relic_core::Texture2D;
use relic_core::glam::Vec3;
use relic_core::math::hash;
#[cfg(feature = "meshlets")]
use relic_core::{
    GpuMeshletMaterial, MeshletDag, MeshletMaterialClass, MeshletMicroDetail, Vertex,
    build_meshlet_dag_indexed,
};

#[cfg(feature = "meshlets")]
pub(super) struct NaniteCourtyardAssets {
    pub armillary_core_dag: Arc<MeshletDag>,
    pub celestial_ring_dag: Arc<MeshletDag>,
    pub fluted_column_dag: Arc<MeshletDag>,
    pub carved_urn_dag: Arc<MeshletDag>,
    pub coffered_dais_dag: Arc<MeshletDag>,
}

#[cfg(feature = "meshlets")]
pub(super) fn nanite_courtyard_assets() -> &'static NaniteCourtyardAssets {
    static ASSETS: OnceLock<NaniteCourtyardAssets> = OnceLock::new();
    ASSETS.get_or_init(|| {
        let (core_v, core_i) = build_helical_sanctuary_core(256, 128);
        let (ring_v, ring_i) = build_celestial_astrolabe_ring(192, 96);
        let (col_v, col_i) = build_fluted_corinthian_column(192, 64);
        let (urn_v, urn_i) = build_gadrooned_reliquary_urn(180, 80);
        let (dais_v, dais_i) = build_coffered_rosette_dais(128, 128);
        NaniteCourtyardAssets {
            armillary_core_dag: Arc::new(build_meshlet_dag_indexed(&core_v, &core_i)),
            celestial_ring_dag: Arc::new(build_meshlet_dag_indexed(&ring_v, &ring_i)),
            fluted_column_dag: Arc::new(build_meshlet_dag_indexed(&col_v, &col_i)),
            carved_urn_dag: Arc::new(build_meshlet_dag_indexed(&urn_v, &urn_i)),
            coffered_dais_dag: Arc::new(build_meshlet_dag_indexed(&dais_v, &dais_i)),
        }
    })
}

/// Seven distinct physically-based, clearcoat-metallic, and emissive-filigree materials spanning
/// all three [`MeshletMaterialClass`] buckets (`OpaquePbr`, `ClearcoatMetal`, `EmissiveDetail`).
#[cfg(feature = "meshlets")]
pub(super) fn build_material_palette() -> Vec<GpuMeshletMaterial> {
    vec![
        // 0: Veined Carrara Marble (OpaquePbr)
        GpuMeshletMaterial::opaque_pbr_hex(0xf0ebe1, 0.34, 0.0).with_micro_detail(
            MeshletMicroDetail::StoneVeins,
            2.2,
            0.42,
            0.32,
        ),
        // 1: Siena Ochre Travertine (OpaquePbr)
        GpuMeshletMaterial::opaque_pbr_hex(0xdab684, 0.52, 0.0).with_micro_detail(
            MeshletMicroDetail::StoneVeins,
            1.8,
            0.48,
            0.35,
        ),
        // 2: Patinated Verdigris Sanctuary Stone-Bronze (OpaquePbr)
        GpuMeshletMaterial::opaque_pbr_hex(0x4a8270, 0.40, 0.54)
            .with_micro_detail(MeshletMicroDetail::FlutedMetal, 3.0, 0.36, 0.26)
            .with_material_class(MeshletMaterialClass::OpaquePbr),
        // 3: Burnished Clearcoat Gilt-Gold (ClearcoatMetal)
        GpuMeshletMaterial::clearcoat_metal_hex(0xe8af4b, 0.19, 0.96, 0.92, 0.06)
            .with_micro_detail(MeshletMicroDetail::FlutedMetal, 4.2, 0.40, 0.30),
        // 4: Lacquered Imperial Porphyry & Copper (ClearcoatMetal)
        GpuMeshletMaterial::clearcoat_metal_hex(0x823342, 0.26, 0.32, 1.0, 0.05).with_micro_detail(
            MeshletMicroDetail::StoneVeins,
            2.8,
            0.44,
            0.28,
        ),
        // 5: Solar-Amber Filigree Core (EmissiveDetail)
        GpuMeshletMaterial::emissive_detail_hex(0x3b2312, 0xffa033, 3.4, 0.28)
            .with_clearcoat(0.55, 0.10)
            .with_material_class(MeshletMaterialClass::EmissiveDetail)
            .with_micro_detail(MeshletMicroDetail::EmissiveFiligree, 3.5, 0.85, 0.20),
        // 6: Cerulean-Celestial Astrolabe Inscription (EmissiveDetail)
        GpuMeshletMaterial::emissive_detail_hex(0x142638, 0x38bdf8, 3.1, 0.26)
            .with_clearcoat(0.50, 0.10)
            .with_material_class(MeshletMaterialClass::EmissiveDetail)
            .with_micro_detail(MeshletMicroDetail::EmissiveFiligree, 4.0, 0.85, 0.20),
    ]
}

#[cfg(feature = "meshlets")]
fn build_toroidal_grid(
    u_segs: usize,
    v_segs: usize,
    uv_scale: [f32; 2],
    eval_pos: impl Fn(f32, f32) -> Vec3,
) -> (Vec<Vertex>, Vec<u32>) {
    let mut vertices = Vec::with_capacity(u_segs * v_segs);
    let du = TAU / (u_segs as f32);
    let dv = TAU / (v_segs as f32);
    let eu = du * 0.25;
    let ev = dv * 0.25;

    for iu in 0..u_segs {
        let u = (iu as f32) * du;
        for iv in 0..v_segs {
            let v = (iv as f32) * dv;
            let pos = eval_pos(u, v);
            let dp_du = eval_pos(u + eu, v) - eval_pos(u - eu, v);
            let dp_dv = eval_pos(u, v + ev) - eval_pos(u, v - ev);
            let n = dp_dv.cross(dp_du).normalize_or_zero();
            vertices.push(Vertex {
                pos: pos.to_array(),
                normal: if n.length_squared() > 0.25 {
                    n.to_array()
                } else {
                    [0.0, 1.0, 0.0]
                },
                uv: [
                    (iu as f32) / (u_segs as f32) * uv_scale[0],
                    (iv as f32) / (v_segs as f32) * uv_scale[1],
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

/// Closed `65,536`-triangle `(2, 3)` Baroque helical sanctuary knot with 10 spiral flutes.
#[cfg(feature = "meshlets")]
fn build_helical_sanctuary_core(u_segs: usize, v_segs: usize) -> (Vec<Vertex>, Vec<u32>) {
    let knot = |u: f32| -> Vec3 {
        let r = 0.96 + 0.34 * (3.0 * u).cos();
        Vec3::new(
            r * (2.0 * u).cos(),
            1.72 + r * (2.0 * u).sin() * 0.86,
            0.44 * (3.0 * u).sin(),
        )
    };
    build_toroidal_grid(u_segs, v_segs, [8.0, 2.0], move |u, v| {
        let eps = 1e-3;
        let p = knot(u);
        let tang = (knot(u + eps) - knot(u - eps)).normalize_or_zero();
        let up = if tang.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        let nf = tang.cross(up).normalize_or_zero();
        let bf = tang.cross(nf).normalize_or_zero();
        let flutes = 0.13 * (10.0 * v + 6.0 * u).cos() + 0.04 * (20.0 * v - 9.0 * u).cos();
        let rad = 0.28 * (1.0 + 0.10 * (3.0 * u).sin()) * (1.0 + flutes);
        let (sv, cv) = v.sin_cos();
        p + (nf * cv + bf * sv) * rad
    })
}

/// Closed `36,864`-triangle carved celestial astrolabe ring with astrolabe degree notches.
#[cfg(feature = "meshlets")]
fn build_celestial_astrolabe_ring(u_segs: usize, v_segs: usize) -> (Vec<Vertex>, Vec<u32>) {
    build_toroidal_grid(u_segs, v_segs, [12.0, 2.0], |u, v| {
        let major_r = 1.88 + 0.03 * (24.0 * u).cos();
        let notch = 0.024 * (36.0 * u).cos() * v.cos().abs();
        let bevel_r = 0.115 * (1.0 + 0.18 * (4.0 * v).cos()) + notch;
        let (su, cu) = u.sin_cos();
        let (sv, cv) = v.sin_cos();
        let radial = major_r + bevel_r * cv;
        Vec3::new(radial * cu, bevel_r * sv * 1.35, radial * su)
    })
}

#[cfg(feature = "meshlets")]
fn build_closed_lathe(
    rings: usize,
    slices: usize,
    top_y: f32,
    uv_scale: [f32; 2],
    profile: impl Fn(f32, f32) -> (f32, f32),
) -> (Vec<Vertex>, Vec<u32>) {
    let sample = |t: f32, theta: f32| -> Vec3 {
        let (r, y) = profile(t, theta);
        let (st, ct) = theta.sin_cos();
        Vec3::new(r * ct, y, r * st)
    };
    let mut vertices = Vec::with_capacity(rings * slices + 2);
    vertices.push(Vertex {
        pos: [0.0, 0.0, 0.0],
        normal: [0.0, -1.0, 0.0],
        uv: [0.5, 0.0],
    });
    for ir in 0..rings {
        let t = ((ir + 1) as f32) / ((rings + 1) as f32);
        for is in 0..slices {
            let theta = (is as f32) / (slices as f32) * TAU;
            let p = sample(t, theta);
            let dp_dt =
                sample((t + 0.003).min(0.999), theta) - sample((t - 0.003).max(0.001), theta);
            let dp_da = sample(t, theta + 0.008) - sample(t, theta - 0.008);
            let n = dp_dt.cross(dp_da).normalize_or_zero();
            vertices.push(Vertex {
                pos: p.to_array(),
                normal: if n.length_squared() > 0.25 {
                    n.to_array()
                } else {
                    [1.0, 0.0, 0.0]
                },
                uv: [(is as f32) / (slices as f32) * uv_scale[0], t * uv_scale[1]],
            });
        }
    }
    let top_idx = vertices.len() as u32;
    vertices.push(Vertex {
        pos: [0.0, top_y, 0.0],
        normal: [0.0, 1.0, 0.0],
        uv: [0.5, uv_scale[1]],
    });

    let ring_v = |r: usize, s: usize| -> u32 { 1 + (r * slices + (s % slices)) as u32 };
    let mut indices = Vec::with_capacity(rings * slices * 6);
    for is in 0..slices {
        indices.extend_from_slice(&[0, ring_v(0, is), ring_v(0, is + 1)]);
    }
    for ir in 0..(rings - 1) {
        for is in 0..slices {
            let i00 = ring_v(ir, is);
            let i01 = ring_v(ir, is + 1);
            let i10 = ring_v(ir + 1, is);
            let i11 = ring_v(ir + 1, is + 1);
            indices.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
        }
    }
    let last = rings - 1;
    for is in 0..slices {
        indices.extend_from_slice(&[ring_v(last, is), top_idx, ring_v(last, is + 1)]);
    }
    (vertices, indices)
}

/// Closed `24,576`-triangle 20-flute Corinthian column with Attic torus base and carved capital.
#[cfg(feature = "meshlets")]
fn build_fluted_corinthian_column(rings: usize, slices: usize) -> (Vec<Vertex>, Vec<u32>) {
    build_closed_lathe(rings, slices, 5.80, [4.0, 6.0], |t, theta| {
        let y = t * 5.80;
        let base_r = if t < 0.09 {
            let s = t / 0.09;
            0.78 - 0.16 * s + 0.06 * (s * TAU).sin()
        } else if t < 0.85 {
            let s = (t - 0.09) / 0.76;
            // Classical entasis taper + 20 carved vertical flutes.
            let entasis = 0.58 - 0.07 * s * s + 0.018 * (s * PI).sin();
            let flute_fade = (s * 8.0).clamp(0.0, 1.0) * ((1.0 - s) * 8.0).clamp(0.0, 1.0);
            let flute = -0.032 * flute_fade * (20.0 * theta).cos().max(-0.2);
            entasis + flute
        } else {
            let s = (t - 0.85) / 0.15;
            let flare = 0.52 + 0.30 * s * s;
            let acanthus = 0.035 * (s * PI).sin() * (12.0 * theta).cos();
            flare + acanthus
        };
        (base_r.max(0.08), y)
    })
}

/// Closed `28,800`-triangle carved gadrooned ceremonial amphora & reliquary urn.
#[cfg(feature = "meshlets")]
fn build_gadrooned_reliquary_urn(rings: usize, slices: usize) -> (Vec<Vertex>, Vec<u32>) {
    build_closed_lathe(rings, slices, 2.75, [3.0, 3.0], |t, theta| {
        let y = t * 2.75;
        let base = if t < 0.13 {
            let s = t / 0.13;
            0.54 - 0.22 * s * s
        } else if t < 0.26 {
            let s = (t - 0.13) / 0.13;
            0.32 + 0.05 * (s * PI).sin()
        } else if t < 0.66 {
            let s = (t - 0.26) / 0.40;
            0.34 + 0.50 * (s * PI * 0.88).sin()
        } else if t < 0.84 {
            let s = (t - 0.66) / 0.18;
            0.56 - 0.22 * (s * PI * 0.5).sin()
        } else {
            let s = (t - 0.84) / 0.16;
            0.34 + 0.16 * (s * PI * 0.85).sin() - 0.24 * s * s
        };
        let gad =
            0.048 * ((t - 0.22) / 0.44).clamp(0.0, 1.0).sin() * (20.0 * theta + 2.5 * t).cos();
        let neck = 0.022 * ((t - 0.66) / 0.18).clamp(0.0, 1.0) * (16.0 * theta).cos();
        ((base + gad + neck).max(0.05), y)
    })
}

/// Closed `32,768`-triangle carved radial-rosette coffered sanctuary dais slab.
#[cfg(feature = "meshlets")]
fn build_coffered_rosette_dais(rings: usize, slices: usize) -> (Vec<Vertex>, Vec<u32>) {
    build_closed_lathe(rings, slices, 0.36, [6.0, 6.0], |t, theta| {
        if t < 0.18 {
            let s = t / 0.18;
            (6.8 * s, 0.0)
        } else if t < 0.34 {
            let s = (t - 0.18) / 0.16;
            let step = if s < 0.5 { 6.8 } else { 6.35 };
            (step, s * 0.30)
        } else {
            let s = 1.0 - (t - 0.34) / 0.66;
            let r = (s * 6.35).max(0.03);
            let coffer = 0.024 * (r * 3.6).cos() * (24.0 * theta).cos();
            let ring_rib = 0.016 * (r * 7.2).sin();
            (r, (0.32 + coffer + ring_rib).max(0.24))
        }
    })
}

/// Procedural travertine flagstone albedo + tangent-space normal map for the outer courtyard apron.
pub(super) fn build_courtyard_apron_textures() -> (Texture2D, Texture2D) {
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
            let tint = (hash((row * 31 + bx * 97) as i32, 1) - 0.5) * 20.0;
            let grain = (hash((y * 257 + x) as i32, 3) - 0.5) * 9.0;
            if mortar {
                albedo.extend_from_slice(&[88, 80, 70, 255]);
                heights[(y * size + x) as usize] = 0.0;
            } else {
                let r = (180.0 + tint + grain).clamp(110.0, 224.0) as u8;
                let g = (165.0 + tint * 0.9 + grain).clamp(100.0, 210.0) as u8;
                let b = (142.0 + tint * 0.8 + grain).clamp(86.0, 192.0) as u8;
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
            let enc = |c: f32| ((c * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
            normal_rgba.extend_from_slice(&[enc(n.x), enc(n.y), enc(n.z), 255]);
        }
    }
    (
        Texture2D::from_rgba8(size, size, albedo),
        Texture2D::from_linear_rgba8(size, size, normal_rgba),
    )
}
