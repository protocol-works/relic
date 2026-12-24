//! Courtyard stage architecture, 3-step stone staircase with brass nosings, sloped return ramp,
//! inlaid glowing path markers, overlook compass medallion, and background archway.

use std::f32::consts::{FRAC_PI_2, TAU};

use relic_core::glam::{Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    BoxGeometry, CylinderGeometry, Mesh, MeshData, Scene, SphereGeometry, StandardMaterial,
    Texture2D, TorusGeometry, Vertex,
};

use super::mesh::normal_map_from_height;
use super::path::{
    OVERLOOK_Y, PatrolPath, RAMP_BOT_X, RAMP_TOP_X, STAIR_RAMP_SPLIT_Z, STEP_RISER, stage_height,
    stage_normal,
};

/// Procedural ashlar twilight-limestone & slate floor albedo + normal map.
fn stage_stone_textures() -> (Texture2D, Texture2D) {
    const SIDE: u32 = 256;
    let mut rgba = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut height = Vec::with_capacity((SIDE * SIDE) as usize);
    for y in 0..SIDE {
        let row = y / 64;
        let stagger = (row % 2) * 32;
        for x in 0..SIDE {
            let sx = (x + stagger) % SIDE;
            let mortar = (sx % 64) < 3 || (y % 64) < 3;
            let bevel = (sx % 64) < 6 || (y % 64) < 6 || (sx % 64) > 61 || (y % 64) > 61;
            let block_id = ((sx / 64) * 17 + row * 31) as i32;
            let block_tint = (hash(block_id, 41) - 0.5) * 14.0;
            let grain = (hash((x * 19 + y * 37) as i32, 93) - 0.5) * 9.0;
            let fine = (hash(((x / 2) * 11 + (y / 2) * 23) as i32, 127) - 0.5) * 7.0;

            let h = if mortar {
                0.15
            } else if bevel {
                0.36
            } else {
                0.55 + (grain + fine) * 0.012
            };
            height.push(h);

            let base = if mortar {
                34.0
            } else {
                74.0 + block_tint + grain + fine
            };
            rgba.extend_from_slice(&[
                (base * 0.96).clamp(0.0, 255.0) as u8,
                (base * 1.00).clamp(0.0, 255.0) as u8,
                (base * 1.10).clamp(0.0, 255.0) as u8,
                255,
            ]);
        }
    }
    let normal = normal_map_from_height(&height, SIDE, 2.1);
    (
        Texture2D::from_rgba8(SIDE, SIDE, rgba).with_anisotropy(8),
        normal,
    )
}

struct AshlarFace {
    normal: [f32; 3],
    corners: [[f32; 3]; 4],
    uvs: [(f32, f32); 4],
}

/// Builds an axis-aligned masonry block with world-meter UVs so horizontal flagstones and vertical
/// step risers / terrace walls share uniform real-world ashlar stone proportions (`0` squishing).
fn build_ashlar_box(w: f32, h: f32, d: f32, uv_per_meter: f32) -> MeshData {
    let (hx, hy, hz) = (w * 0.5, h * 0.5, d * 0.5);
    let mut verts = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);

    let faces = [
        AshlarFace {
            normal: [0.0, 1.0, 0.0],
            corners: [[-hx, hy, -hz], [-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz]],
            uvs: [(0.0, 0.0), (0.0, d), (w, d), (w, 0.0)],
        },
        AshlarFace {
            normal: [0.0, -1.0, 0.0],
            corners: [
                [-hx, -hy, hz],
                [-hx, -hy, -hz],
                [hx, -hy, -hz],
                [hx, -hy, hz],
            ],
            uvs: [(0.0, 0.0), (0.0, d), (w, d), (w, 0.0)],
        },
        AshlarFace {
            normal: [1.0, 0.0, 0.0],
            corners: [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]],
            uvs: [(0.0, 0.0), (d, 0.0), (d, h), (0.0, h)],
        },
        AshlarFace {
            normal: [-1.0, 0.0, 0.0],
            corners: [
                [-hx, -hy, -hz],
                [-hx, -hy, hz],
                [-hx, hy, hz],
                [-hx, hy, -hz],
            ],
            uvs: [(0.0, 0.0), (d, 0.0), (d, h), (0.0, h)],
        },
        AshlarFace {
            normal: [0.0, 0.0, 1.0],
            corners: [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]],
            uvs: [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)],
        },
        AshlarFace {
            normal: [0.0, 0.0, -1.0],
            corners: [
                [hx, -hy, -hz],
                [-hx, -hy, -hz],
                [-hx, hy, -hz],
                [hx, hy, -hz],
            ],
            uvs: [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)],
        },
    ];

    for face in faces {
        let base = verts.len() as u16;
        for (pos, (u, v)) in face.corners.into_iter().zip(face.uvs) {
            verts.push(Vertex {
                pos,
                normal: face.normal,
                uv: [u * uv_per_meter, v * uv_per_meter],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    MeshData::new(verts, indices)
}

/// Builds the smooth `C^1` mid-ground return ramp mesh (`z in [-2.05, -0.32]`, `x in [-0.42, 1.18]`).
fn build_return_ramp_mesh() -> MeshData {
    const NX: u16 = 32;
    const NZ: u16 = 18;
    const Z0: f32 = -2.05;
    const Z1: f32 = STAIR_RAMP_SPLIT_Z;
    let mut verts = Vec::with_capacity(usize::from(NX + 1) * usize::from(NZ + 1) + 140);
    let mut indices = Vec::with_capacity(usize::from(NX) * usize::from(NZ) * 6 + 384);

    for iz in 0..=NZ {
        let v = f32::from(iz) / f32::from(NZ);
        let z = Z0 + v * (Z1 - Z0);
        for ix in 0..=NX {
            let u = f32::from(ix) / f32::from(NX);
            let x = RAMP_TOP_X + u * (RAMP_BOT_X - RAMP_TOP_X);
            let y = stage_height(x, z);
            let n = stage_normal(x, z);
            verts.push(Vertex {
                pos: [x, y, z],
                normal: n.to_array(),
                uv: [(x + 2.35) * 0.95, (z + 2.05) * 0.95],
            });
        }
    }
    let stride = NX + 1;
    for iz in 0..NZ {
        for ix in 0..NX {
            let i0 = iz * stride + ix;
            let i1 = i0 + 1;
            let i2 = i0 + stride;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }

    for &(z_edge, nz, flip) in &[(Z1, 1.0_f32, false), (Z0, -1.0_f32, true)] {
        let base = verts.len() as u16;
        for ix in 0..=NX {
            let u = f32::from(ix) / f32::from(NX);
            let x = RAMP_TOP_X + u * (RAMP_BOT_X - RAMP_TOP_X);
            let y_top = stage_height(x, z_edge - 0.01);
            verts.push(Vertex {
                pos: [x, 0.0, z_edge],
                normal: [0.0, 0.0, nz],
                uv: [u * 1.5, 0.0],
            });
            verts.push(Vertex {
                pos: [x, y_top, z_edge],
                normal: [0.0, 0.0, nz],
                uv: [u * 1.5, y_top * 0.95],
            });
        }
        for ix in 0..NX {
            let b0 = base + ix * 2;
            let t0 = b0 + 1;
            let b1 = b0 + 2;
            let t1 = b0 + 3;
            if flip {
                indices.extend_from_slice(&[b0, t0, b1, b1, t0, t1]);
            } else {
                indices.extend_from_slice(&[b0, b1, t0, t0, b1, t1]);
            }
        }
    }

    MeshData::new(verts, indices)
}

/// Builds the sculpted stone stringer curb separating the foreground steps from the return ramp.
fn build_stringer_curb_mesh(height_add: f32, half_thick: f32, y_bias: f32) -> MeshData {
    const NX: u16 = 24;
    const X0: f32 = -0.44;
    const X1: f32 = 1.18;
    let z_front = STAIR_RAMP_SPLIT_Z + half_thick;
    let z_back = STAIR_RAMP_SPLIT_Z - half_thick;

    let mut verts = Vec::new();
    let mut indices = Vec::new();

    let curb_y = |x: f32| -> f32 {
        let h_stair = stage_height(x, STAIR_RAMP_SPLIT_Z + 0.05);
        let h_ramp = stage_height(x, STAIR_RAMP_SPLIT_Z - 0.05);
        h_stair.max(h_ramp) + height_add + y_bias
    };

    let top_base = verts.len() as u16;
    for ix in 0..=NX {
        let u = f32::from(ix) / f32::from(NX);
        let x = X0 + u * (X1 - X0);
        let y = curb_y(x);
        verts.push(Vertex {
            pos: [x, y, z_back],
            normal: [0.0, 1.0, 0.0],
            uv: [u * 2.0, 0.0],
        });
        verts.push(Vertex {
            pos: [x, y, z_front],
            normal: [0.0, 1.0, 0.0],
            uv: [u * 2.0, 1.0],
        });
    }
    for ix in 0..NX {
        let i0 = top_base + ix * 2;
        indices.extend_from_slice(&[i0, i0 + 1, i0 + 2, i0 + 2, i0 + 1, i0 + 3]);
    }

    for &(z_face, nz, flip) in &[(z_front, 1.0_f32, false), (z_back, -1.0_f32, true)] {
        let base = verts.len() as u16;
        for ix in 0..=NX {
            let u = f32::from(ix) / f32::from(NX);
            let x = X0 + u * (X1 - X0);
            let y = curb_y(x);
            verts.push(Vertex {
                pos: [x, 0.0, z_face],
                normal: [0.0, 0.0, nz],
                uv: [u * 2.0, 0.0],
            });
            verts.push(Vertex {
                pos: [x, y, z_face],
                normal: [0.0, 0.0, nz],
                uv: [u * 2.0, y],
            });
        }
        for ix in 0..NX {
            let b0 = base + ix * 2;
            let t0 = b0 + 1;
            let b1 = b0 + 2;
            let t1 = b0 + 3;
            if flip {
                indices.extend_from_slice(&[b0, t0, b1, b1, t0, t1]);
            } else {
                indices.extend_from_slice(&[b0, b1, t0, t0, b1, t1]);
            }
        }
    }

    MeshData::new(verts, indices)
}

/// Populates the twilight courtyard terrace, 3-step stone staircase with brass nosings, sloped
/// return ramp, inlaid glowing path markers, overlook compass medallion, and background archway.
pub(super) fn build_courtyard_stage(scene: &mut Scene) {
    let (stone_albedo, stone_normal) = stage_stone_textures();
    let stone_tex = scene.add_texture(stone_albedo);
    let stone_nrm = scene.add_texture(stone_normal);

    let make_stone = |hex: u32| {
        StandardMaterial::from_hex(hex)
            .with_albedo_map(stone_tex)
            .with_normal_map(stone_nrm)
            .with_normal_scale(0.65)
            .with_roughness(0.56)
            .with_metallic(0.05)
    };
    let dark_plinth = StandardMaterial::from_hex(0x283142)
        .with_normal_map(stone_nrm)
        .with_normal_scale(0.42)
        .with_uv_scale(6.0, 6.0)
        .with_roughness(0.72)
        .with_metallic(0.08);
    let pillar_stone = make_stone(0x5a657a)
        .with_uv_scale(2.0, 4.0)
        .with_roughness(0.68);
    let brass = StandardMaterial::metal_hex(0xd8a852, 0.27).with_rim(0.30);
    let azure_inlay = StandardMaterial::from_hex(0x52c8ff)
        .with_emissive(2.15)
        .with_roughness(0.22);
    let sconce_glow = StandardMaterial::from_hex(0xffb85c)
        .with_emissive(3.2)
        .with_roughness(0.2);

    scene.add(
        Mesh::new(BoxGeometry::new(36.0, 0.24, 36.0), dark_plinth)
            .with_name("courtyard-plaza")
            .with_xyz(0.0, -0.31, -3.2),
    );

    scene.add(
        Mesh::new(BoxGeometry::new(4.76, 0.20, 3.76), dark_plinth)
            .with_name("dais-foundation")
            .with_xyz(0.0, -0.18, -0.20),
    );
    scene.add(
        Mesh::new(BoxGeometry::new(4.84, 0.034, 3.84), brass)
            .with_name("dais-brass-molding")
            .with_xyz(0.0, -0.095, -0.20),
    );

    // Lower Flagstone Terrace slab (`y = 0.00 m` top surface) + 3-step stone staircase + Overlook,
    // all using world-meter ashlar UVs (`0.95` tiles/m) so horizontal & vertical masonry match.
    scene.add(
        Mesh::new(
            build_ashlar_box(4.70, 0.16, 3.70, 0.95).into(),
            make_stone(0xd4ddec),
        )
        .with_name("lower-terrace-slab")
        .with_xyz(0.0, -0.08, -0.20),
    );

    let stair_z_center = 0.665_f32;
    let stair_z_len = 1.97_f32;
    scene.add(
        Mesh::new(
            build_ashlar_box(0.42, STEP_RISER, stair_z_len, 0.95).into(),
            make_stone(0xd9e1f0),
        )
        .with_name("stair-step-1")
        .with_xyz(0.21, STEP_RISER * 0.5, stair_z_center),
    );
    scene.add(
        Mesh::new(
            build_ashlar_box(0.42, STEP_RISER * 2.0, stair_z_len, 0.95).into(),
            make_stone(0xdce4f2),
        )
        .with_name("stair-step-2")
        .with_xyz(-0.21, STEP_RISER, stair_z_center),
    );
    scene.add(
        Mesh::new(
            build_ashlar_box(1.93, OVERLOOK_Y, 3.70, 0.95).into(),
            make_stone(0xdfe7f5),
        )
        .with_name("upper-overlook-slab")
        .with_xyz(-1.385, OVERLOOK_Y * 0.5, -0.20),
    );

    // Three burnished-brass step nosing strips hugging the `+X` riser crests of Steps 1, 2, 3.
    for (step_idx, (nx, ny)) in [
        (0.412_f32, STEP_RISER),
        (-0.008_f32, STEP_RISER * 2.0),
        (-0.428_f32, OVERLOOK_Y),
    ]
    .into_iter()
    .enumerate()
    {
        scene.add(
            Mesh::new(BoxGeometry::new(0.028, 0.016, stair_z_len + 0.008), brass)
                .with_name(format!("stair-brass-nosing-{step_idx}"))
                .with_xyz(nx, ny - 0.005, stair_z_center),
        );
    }

    // Mid-ground smooth `C^1` sloped return ramp + top/bottom brass threshold bars.
    scene.add(
        Mesh::new(build_return_ramp_mesh().into(), make_stone(0xd7e0ee)).with_name("return-ramp"),
    );
    for (idx, (tx, ty)) in [
        (RAMP_TOP_X + 0.014, OVERLOOK_Y),
        (RAMP_BOT_X - 0.014, 0.003),
    ]
    .into_iter()
    .enumerate()
    {
        scene.add(
            Mesh::new(BoxGeometry::new(0.028, 0.008, 1.72), brass)
                .with_name(format!("ramp-threshold-brass-{idx}"))
                .with_xyz(tx, ty, -1.185),
        );
    }

    // Sculpted stone stringer cheek wall + brass coping dividing staircase from return ramp.
    scene.add(
        Mesh::new(
            build_stringer_curb_mesh(0.062, 0.048, 0.0).into(),
            dark_plinth,
        )
        .with_name("stair-ramp-stringer"),
    );
    scene.add(
        Mesh::new(build_stringer_curb_mesh(0.014, 0.054, 0.056).into(), brass)
            .with_name("stair-ramp-stringer-brass"),
    );

    // Upper Overlook inlaid astrolabe compass medallion (`W7: (-1.30, 0.42, 0.30)`).
    let compass_pos = Vec3::new(-1.30, OVERLOOK_Y + 0.004, 0.30);
    scene.add(
        Mesh::new(TorusGeometry::new(0.34, 0.011, 10, 36), brass)
            .with_name("overlook-compass-outer")
            .with_xyz(compass_pos.x, compass_pos.y, compass_pos.z)
            .with_rotation(Quat::from_rotation_x(FRAC_PI_2)),
    );
    scene.add(
        Mesh::new(TorusGeometry::new(0.21, 0.008, 10, 32), azure_inlay)
            .with_name("overlook-compass-azure")
            .with_xyz(compass_pos.x, compass_pos.y, compass_pos.z)
            .with_rotation(Quat::from_rotation_x(FRAC_PI_2)),
    );
    scene.add(
        Mesh::new(CylinderGeometry::new(0.055, 0.055, 0.006, 20), brass)
            .with_name("overlook-compass-hub")
            .with_xyz(compass_pos.x, compass_pos.y, compass_pos.z),
    );
    scene.add(
        Mesh::new(BoxGeometry::new(1.78, 0.16, 0.12), dark_plinth)
            .with_name("overlook-north-curb")
            .with_xyz(-1.42, OVERLOOK_Y + 0.08, -1.98),
    );
    scene.add(
        Mesh::new(BoxGeometry::new(1.80, 0.024, 0.14), brass)
            .with_name("overlook-north-curb-brass")
            .with_xyz(-1.42, OVERLOOK_Y + 0.17, -1.98),
    );

    // Subtle glowing brass & azure inlaid directional path markers tracing the closed patrol loop.
    let path = PatrolPath::new();
    let marker_count = 30usize;
    for i in 0..marker_count {
        let s = (i as f32 / marker_count as f32) * path.total_len();
        let (xz, tan) = path.position_and_tangent(s);
        if xz.y >= STAIR_RAMP_SPLIT_Z
            && ((xz.x - 0.42).abs() < 0.045 || xz.x.abs() < 0.045 || (xz.x + 0.42).abs() < 0.045)
        {
            continue;
        }
        let y = stage_height(xz.x, xz.y);
        let nrm = stage_normal(xz.x, xz.y);
        let slope_q = Quat::from_rotation_arc(Vec3::Y, nrm);
        let yaw = tan.x.atan2(tan.y);
        let rot = slope_q * Quat::from_rotation_y(yaw);

        scene.add(
            Mesh::new(BoxGeometry::new(0.068, 0.005, 0.105), brass)
                .with_name(format!("path-marker-bezel-{i}"))
                .with_xyz(xz.x, y + 0.0025, xz.y)
                .with_rotation(rot),
        );
        scene.add(
            Mesh::new(BoxGeometry::new(0.032, 0.006, 0.064), azure_inlay)
                .with_name(format!("path-marker-gem-{i}"))
                .with_xyz(xz.x, y + 0.004, xz.y)
                .with_rotation(rot),
        );
        if i % 3 == 0 {
            let tip = xz + tan * 0.078;
            let tip_y = stage_height(tip.x, tip.y);
            scene.add(
                Mesh::new(CylinderGeometry::new(0.015, 0.015, 0.005, 4), azure_inlay)
                    .with_name(format!("path-marker-pip-{i}"))
                    .with_xyz(tip.x, tip_y + 0.004, tip.y)
                    .with_rotation(rot * Quat::from_rotation_y(TAU / 8.0)),
            );
        }
    }

    // Background courtyard archway & flanking pillars framing the courtyard cleanly inside view.
    let arch_z = -3.85_f32;
    for (idx, &px) in [-1.76_f32, 1.76_f32].iter().enumerate() {
        scene.add(
            Mesh::new(CylinderGeometry::new(0.24, 0.28, 0.30, 24), dark_plinth)
                .with_name(format!("arch-plinth-{idx}"))
                .with_xyz(px, -0.04, arch_z),
        );
        scene.add(
            Mesh::new(CylinderGeometry::new(0.16, 0.19, 2.25, 24), pillar_stone)
                .with_name(format!("arch-pillar-{idx}"))
                .with_xyz(px, 1.22, arch_z),
        );
        for (ring_i, ry) in [(0, 0.12_f32), (1, 2.34_f32)] {
            scene.add(
                Mesh::new(TorusGeometry::new(0.19, 0.022, 12, 28), brass)
                    .with_name(format!("arch-ring-{idx}-{ring_i}"))
                    .with_xyz(px, ry, arch_z)
                    .with_rotation(Quat::from_rotation_x(FRAC_PI_2)),
            );
        }
        scene.add(
            Mesh::new(SphereGeometry::new(0.058, 16), sconce_glow)
                .with_name(format!("arch-sconce-{idx}"))
                .with_xyz(px, 1.76, arch_z + 0.24),
        );
        scene.add(
            Mesh::new(TorusGeometry::new(0.086, 0.011, 10, 22), brass)
                .with_name(format!("arch-sconce-cage-{idx}"))
                .with_xyz(px, 1.76, arch_z + 0.24),
        );
    }

    let arch_segs = 9usize;
    for i in 0..arch_segs {
        let t = (i as f32 + 0.5) / arch_segs as f32;
        let ang = (t - 0.5) * 2.12;
        let r = 2.12_f32;
        let ax = ang.sin() * r;
        let ay = 1.48 + ang.cos() * r * 0.76;
        scene.add(
            Mesh::new(BoxGeometry::new(0.50, 0.22, 0.32), pillar_stone)
                .with_name(format!("arch-voussoir-{i}"))
                .with_xyz(ax, ay, arch_z)
                .with_rotation(Quat::from_rotation_z(-ang * 0.78)),
        );
    }
    scene.add(
        Mesh::new(BoxGeometry::new(0.24, 0.28, 0.36), brass)
            .with_name("arch-keystone-trim")
            .with_xyz(0.0, 3.10, arch_z),
    );

    scene.add(
        Mesh::new(BoxGeometry::new(9.6, 0.38, 0.28), dark_plinth)
            .with_name("courtyard-parapet")
            .with_xyz(0.0, 0.02, -4.75),
    );
    for (idx, &ox) in [-3.75_f32, 3.75_f32].iter().enumerate() {
        scene.add(
            Mesh::new(CylinderGeometry::new(0.15, 0.18, 2.05, 20), pillar_stone)
                .with_name(format!("outer-pillar-{idx}"))
                .with_xyz(ox, 0.92, -4.75),
        );
    }
}
