//! Procedural travertine/basalt PBR textures, courtyard architectural geometry, and walkable
//! [`NavMesh`] baking for [`super::NavMeshCrowd`].

use relic_core::glam::Vec3;
use relic_core::math::hash;
use relic_core::{
    AmbientLight, AtmosphereConfig, BoxGeometry, ConeGeometry, CylinderGeometry, DirectionalLight,
    Geometry, HemisphereLight, LineVertexData, Mesh, NodeId, PointLight, Scene, SphereGeometry,
    StandardMaterial, Texture2D, TextureFilter, TextureWrap,
};
use relic_physics::nav::{NavMesh, NavMeshBuilder, NavMeshConfig};

use super::{BACKGROUND_HEX, CrowdScenario, NAVMESH_CLEARANCE};

pub(super) const GRID_X_MIN: i32 = -12;
pub(super) const GRID_X_MAX: i32 = 12;
pub(super) const GRID_Z_MIN: i32 = -10;
pub(super) const GRID_Z_MAX: i32 = 10;

const NAV_INTERIOR_HEX: u32 = 0x34d399;
const NAV_BOUNDARY_HEX: u32 = 0xff7828;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct GridRect {
    pub(super) gx0: i32,
    pub(super) gx1: i32,
    pub(super) gz0: i32,
    pub(super) gz1: i32,
}

impl GridRect {
    const fn new(gx0: i32, gx1: i32, gz0: i32, gz1: i32) -> Self {
        Self { gx0, gx1, gz0, gz1 }
    }

    const fn contains(self, gx: i32, gz: i32) -> bool {
        gx >= self.gx0 && gx < self.gx1 && gz >= self.gz0 && gz < self.gz1
    }

    fn center_size(self) -> (f32, f32, f32, f32) {
        (
            (self.gx0 + self.gx1) as f32 * 0.5,
            (self.gz0 + self.gz1) as f32 * 0.5,
            (self.gx1 - self.gx0) as f32,
            (self.gz1 - self.gz0) as f32,
        )
    }
}

/// Dividing walls along `x ∈ [-1, 1]`, leaving doorways at `z ∈ [-8,-6]`, `[-2,2]`, and `[6,8]`.
pub(super) const DIVIDING_WALLS: [GridRect; 4] = [
    GridRect::new(-1, 1, -10, -8),
    GridRect::new(-1, 1, -6, -2),
    GridRect::new(-1, 1, 2, 6),
    GridRect::new(-1, 1, 8, 10),
];

/// Two central `2 m × 2 m` sanctuary obelisk plinths splitting traffic outside the central arch.
pub(super) const OBELISK_PLINTHS: [GridRect; 2] =
    [GridRect::new(-6, -4, -1, 1), GridRect::new(4, 6, -1, 1)];

/// Eight `1 m × 1 m` colonnade pillars arranged symmetrically across West and East courts.
pub(super) const COLONNADE_PILLARS: [GridRect; 8] = [
    GridRect::new(-4, -3, -5, -4),
    GridRect::new(-4, -3, 4, 5),
    GridRect::new(3, 4, -5, -4),
    GridRect::new(3, 4, 4, 5),
    GridRect::new(-8, -7, -4, -3),
    GridRect::new(-8, -7, 3, 4),
    GridRect::new(7, 8, -4, -3),
    GridRect::new(7, 8, 3, 4),
];

/// Barrier blocks active in [`CrowdScenario::Bottleneck`]: seals side doors and narrows center.
pub(super) const BOTTLENECK_GATES: [GridRect; 4] = [
    GridRect::new(-1, 1, -8, -6),
    GridRect::new(-1, 1, 6, 8),
    GridRect::new(-1, 1, -2, -1),
    GridRect::new(-1, 1, 1, 2),
];

fn is_cell_blocked(gx: i32, gz: i32, scenario: CrowdScenario) -> bool {
    DIVIDING_WALLS
        .iter()
        .chain(&OBELISK_PLINTHS)
        .chain(&COLONNADE_PILLARS)
        .any(|r| r.contains(gx, gz))
        || (scenario == CrowdScenario::Bottleneck
            && BOTTLENECK_GATES.iter().any(|r| r.contains(gx, gz)))
}

fn build_stone_textures(seed: i32, dark_flagstone: bool) -> (Texture2D, Texture2D) {
    const N: usize = 128;
    let mut albedo = vec![0_u8; N * N * 4];
    let mut normal = vec![0_u8; N * N * 4];
    let mut height = vec![0.5_f32; N * N];
    let (rows, cols) = (if dark_flagstone { 4_i32 } else { 8_i32 }, 4_i32);

    for py in 0..N {
        let rf = (py as f32 / N as f32) * rows as f32;
        let (ri, rl) = (rf.floor() as i32, rf.fract());
        let stagger = if (ri & 1) == 0 {
            0.0
        } else if dark_flagstone {
            0.25
        } else {
            0.5
        };
        for px in 0..N {
            let cf = (px as f32 / N as f32) * cols as f32 + stagger;
            let (ci, cl) = (cf.floor() as i32, cf.fract());
            let mortar =
                (rl.min(1.0 - rl) * rows as f32) < 0.06 || (cl.min(1.0 - cl) * cols as f32) < 0.06;
            let tone = hash(ci * 31 + ri * 97, seed);
            let coarse = hash((px as i32 / 3) * 17 + (py as i32 / 3) * 53, seed + 19);
            let fine = hash(px as i32 * 7 + py as i32 * 23, seed + 47);

            height[py * N + px] = if mortar {
                0.15 + 0.08 * fine
            } else {
                (0.56 + 0.20 * tone + 0.12 * coarse + 0.08 * fine).clamp(0.0, 1.0)
            };
            let base = if dark_flagstone {
                [0.15_f32, 0.17, 0.21]
            } else {
                [0.78, 0.71, 0.60]
            };
            let shade = if mortar {
                0.48 + 0.10 * fine
            } else {
                0.82 + 0.22 * tone + 0.10 * coarse + 0.05 * fine
            };
            let idx = (py * N + px) * 4;
            for c in 0..3 {
                albedo[idx + c] = ((base[c] * shade).clamp(0.0, 1.0) * 255.0) as u8;
            }
            albedo[idx + 3] = 255;
        }
    }

    for py in 0..N {
        let (ym, yp) = ((py + N - 1) % N, (py + 1) % N);
        for px in 0..N {
            let (xm, xp) = ((px + N - 1) % N, (px + 1) % N);
            let dx = (height[py * N + xp] - height[py * N + xm]) * 2.0;
            let dy = (height[yp * N + px] - height[ym * N + px]) * 2.0;
            let n = Vec3::new(-dx, -dy, 1.0).normalize();
            let idx = (py * N + px) * 4;
            normal[idx] = ((n.x * 0.5 + 0.5) * 255.0) as u8;
            normal[idx + 1] = ((n.y * 0.5 + 0.5) * 255.0) as u8;
            normal[idx + 2] = ((n.z * 0.5 + 0.5) * 255.0) as u8;
            normal[idx + 3] = 255;
        }
    }

    let wrap = |t: Texture2D| {
        t.with_wrap(TextureWrap::Repeat)
            .with_filter(TextureFilter::Linear)
            .with_anisotropy(8)
    };
    (
        wrap(Texture2D::from_rgba8(N as u32, N as u32, albedo)),
        wrap(Texture2D::from_linear_rgba8(N as u32, N as u32, normal)),
    )
}

pub(super) fn bake_courtyard_navmesh(scenario: CrowdScenario) -> NavMesh {
    let mut tris =
        Vec::with_capacity(((GRID_X_MAX - GRID_X_MIN) * (GRID_Z_MAX - GRID_Z_MIN) * 2) as usize);
    for gx in GRID_X_MIN..GRID_X_MAX {
        for gz in GRID_Z_MIN..GRID_Z_MAX {
            if is_cell_blocked(gx, gz, scenario) {
                continue;
            }
            let (x0, x1, z0, z1) = (gx as f32, (gx + 1) as f32, gz as f32, (gz + 1) as f32);
            let (p00, p10) = (Vec3::new(x0, 0.0, z1), Vec3::new(x1, 0.0, z1));
            let (p11, p01) = (Vec3::new(x1, 0.0, z0), Vec3::new(x0, 0.0, z0));
            tris.push([p00, p10, p11]);
            tris.push([p00, p11, p01]);
        }
    }
    NavMeshBuilder::with_config(NavMeshConfig::default().with_agent_radius(NAVMESH_CLEARANCE))
        .with_triangles(&tris)
        .build()
}

pub(super) fn build_navmesh_wireframe_vertices(navmesh: &NavMesh) -> Vec<LineVertexData> {
    let (verts, polys) = (navmesh.vertices(), navmesh.polygons());
    let mut out = Vec::with_capacity(polys.len() * 4);
    let (y_int, y_bnd) = (Vec3::Y * 0.025, Vec3::Y * 0.038);
    for poly in polys {
        for edge in 0..3 {
            let (ia, ib) = (
                poly.vertices[edge] as usize,
                poly.vertices[(edge + 1) % 3] as usize,
            );
            let (Some(&a), Some(&b)) = (verts.get(ia), verts.get(ib)) else {
                continue;
            };
            if poly.neighbors[edge].is_some() {
                if ia < ib {
                    out.push(LineVertexData::from_hex(a + y_int, NAV_INTERIOR_HEX, 0.58));
                    out.push(LineVertexData::from_hex(b + y_int, NAV_INTERIOR_HEX, 0.58));
                }
            } else {
                out.push(LineVertexData::from_hex(a + y_bnd, NAV_BOUNDARY_HEX, 1.0));
                out.push(LineVertexData::from_hex(b + y_bnd, NAV_BOUNDARY_HEX, 1.0));
            }
        }
    }
    out
}

fn add_part(scene: &mut Scene, geo: Geometry, mat: StandardMaterial, pos: Vec3) -> NodeId {
    scene.add(Mesh::new(geo, mat).with_position(pos))
}

/// Builds the sunlit courtyard scene and returns `(scene, gate_nodes)`.
pub(super) fn build_courtyard_stage() -> (Scene, Vec<NodeId>) {
    let mut scene = Scene::new()
        .with_background(BACKGROUND_HEX)
        .with_atmosphere(AtmosphereConfig::golden_hour())
        .with_ambient_light(AmbientLight::new(0xdbe6ff, 0.24))
        .with_hemisphere_light(HemisphereLight::new(0x9ec5ff, 0x2c2218, 0.42))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.56, 0.72, 0.41).normalize(), 2.45)
                .with_color_hex(0xffe7c2)
                .with_csm(3, 52.0)
                .with_cast_shadow(true),
        );

    let (slate_alb, slate_nrm) = build_stone_textures(401, true);
    let (ashlar_alb, ashlar_nrm) = build_stone_textures(977, false);
    let (slate_tex, slate_ntex) = (scene.add_texture(slate_alb), scene.add_texture(slate_nrm));
    let (ashlar_tex, ashlar_ntex) = (scene.add_texture(ashlar_alb), scene.add_texture(ashlar_nrm));

    let floor_mat = StandardMaterial::from_hex(0xa8b3c4)
        .with_map(slate_tex)
        .with_normal_map(slate_ntex)
        .with_normal_scale(0.90)
        .with_uv_scale(12.0, 10.0)
        .with_roughness(0.82)
        .with_metallic(0.04);
    let wall_mat = StandardMaterial::from_hex(0xe8dcc8)
        .with_map(ashlar_tex)
        .with_normal_map(ashlar_ntex)
        .with_normal_scale(0.85)
        .with_uv_scale(2.0, 1.5)
        .with_roughness(0.80)
        .with_metallic(0.02);
    let trim_mat = StandardMaterial::from_hex(0xcbb99d)
        .with_map(ashlar_tex)
        .with_normal_map(ashlar_ntex)
        .with_normal_scale(0.65)
        .with_roughness(0.68)
        .with_metallic(0.05);
    let gate_mat = StandardMaterial::from_hex(0x8c5a32)
        .with_roughness(0.40)
        .with_metallic(0.78);
    let bronze_mat = StandardMaterial::from_hex(0xb98c48)
        .with_roughness(0.28)
        .with_metallic(0.88);

    add_part(
        &mut scene,
        BoxGeometry::new(26.4, 0.30, 22.4),
        floor_mat,
        Vec3::new(0.0, -0.15, 0.0),
    );
    for (w, h, d, x, z) in [
        (25.6, 2.50, 0.80, 0.0, -10.4),
        (25.6, 0.68, 0.80, 0.0, 10.4),
        (0.80, 2.30, 21.6, -12.4, 0.0),
        (0.80, 2.30, 21.6, 12.4, 0.0),
    ] {
        add_part(
            &mut scene,
            BoxGeometry::new(w, h, d),
            wall_mat,
            Vec3::new(x, h * 0.5, z),
        );
    }

    for rect in DIVIDING_WALLS {
        let ((cx, cz, w, d), h) = (rect.center_size(), 2.35);
        add_part(
            &mut scene,
            BoxGeometry::new(w - 0.04, h, d - 0.04),
            wall_mat,
            Vec3::new(cx, h * 0.5, cz),
        );
        add_part(
            &mut scene,
            BoxGeometry::new(w + 0.06, 0.18, d + 0.06),
            trim_mat,
            Vec3::new(cx, h + 0.09, cz),
        );
    }
    for z_pier in [-2.25_f32, 2.25, -8.25, -5.75, 5.75, 8.25] {
        add_part(
            &mut scene,
            SphereGeometry::new(0.22, 16),
            bronze_mat,
            Vec3::new(0.0, 2.72, z_pier),
        );
    }
    for z_light in [-7.0_f32, 0.0, 7.0] {
        scene.add_point_light(
            PointLight::new(Vec3::new(0.0, 2.6, z_light), 0xffb86b, 4.5, 9.5)
                .with_cast_shadow(false),
        );
    }

    for rect in OBELISK_PLINTHS {
        let (cx, cz, w, d) = rect.center_size();
        add_part(
            &mut scene,
            BoxGeometry::new(w - 0.08, 0.72, d - 0.08),
            trim_mat,
            Vec3::new(cx, 0.36, cz),
        );
        add_part(
            &mut scene,
            CylinderGeometry::new(0.32, 0.56, 2.10, 8),
            wall_mat,
            Vec3::new(cx, 1.77, cz),
        );
        add_part(
            &mut scene,
            ConeGeometry::new(0.35, 0.52, 8),
            bronze_mat,
            Vec3::new(cx, 3.08, cz),
        );
    }
    for rect in COLONNADE_PILLARS {
        let (cx, cz, _, _) = rect.center_size();
        add_part(
            &mut scene,
            BoxGeometry::new(0.92, 0.36, 0.92),
            trim_mat,
            Vec3::new(cx, 0.18, cz),
        );
        add_part(
            &mut scene,
            CylinderGeometry::new(0.34, 0.38, 2.10, 16),
            wall_mat,
            Vec3::new(cx, 1.41, cz),
        );
        add_part(
            &mut scene,
            BoxGeometry::new(0.88, 0.24, 0.88),
            bronze_mat,
            Vec3::new(cx, 2.58, cz),
        );
    }

    let mut gate_nodes = Vec::with_capacity(BOTTLENECK_GATES.len());
    for rect in BOTTLENECK_GATES {
        let ((cx, cz, w, d), h) = (rect.center_size(), 1.65);
        let node = add_part(
            &mut scene,
            BoxGeometry::new(w - 0.06, h, d - 0.06),
            gate_mat,
            Vec3::new(cx, h * 0.5, cz),
        );
        scene.set_visible(node, false);
        gate_nodes.push(node);
    }

    (scene, gate_nodes)
}
