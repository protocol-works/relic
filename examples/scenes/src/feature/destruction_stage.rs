//! Procedural stone/marble PBR textures, sunlit courtyard plinth architecture, bronze cannon
//! carriage, and static physics colliders for [`super::VoronoiDestruction`].

use relic_core::glam::{Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, AtmosphereConfig, BoxGeometry, CylinderGeometry, DirectionalLight,
    FractureConfig, Geometry, HemisphereLight, Mesh, NodeId, PointLight, Scene, SphereGeometry,
    StandardMaterial, Texture2D, TextureFilter, TextureId, TextureWrap, Transform,
    VoronoiFracturer,
};
use relic_physics::{DestructibleBody, PhysicsShape, PhysicsWorld, RigidBody};

use super::{BACKGROUND_HEX, DestructionMaterial, MonumentShape};

pub(super) const CANNON_PIVOT: Vec3 = Vec3::new(0.15, 0.88, 6.15);

#[derive(Clone, Copy, Debug)]
pub(super) struct MonumentPlacement {
    pub(super) shape: MonumentShape,
    pub(super) default_material: DestructionMaterial,
    pub(super) is_hero_specimen: bool,
    pub(super) xz: (f32, f32),
    pub(super) yaw: f32,
    pub(super) pedestal_half_width: f32,
    pub(super) pedestal_height: f32,
    pub(super) gold_ring: bool,
    pub(super) seed: u32,
}

pub(super) const COURTYARD_MONUMENTS: [MonumentPlacement; 5] = [
    MonumentPlacement {
        shape: MonumentShape::TravertineColumn,
        default_material: DestructionMaterial::Limestone,
        is_hero_specimen: false,
        xz: (-3.75, -0.85),
        yaw: 0.0,
        pedestal_half_width: 0.62,
        pedestal_height: 0.28,
        gold_ring: false,
        seed: 101,
    },
    MonumentPlacement {
        shape: MonumentShape::MarbleObelisk,
        default_material: DestructionMaterial::Marble,
        is_hero_specimen: false,
        xz: (-1.45, -1.50),
        yaw: 0.08,
        pedestal_half_width: 0.64,
        pedestal_height: 0.34,
        gold_ring: true,
        seed: 202,
    },
    MonumentPlacement {
        shape: MonumentShape::HeroSpecimen,
        default_material: DestructionMaterial::Limestone,
        is_hero_specimen: true,
        xz: (0.15, 0.05),
        yaw: -0.12,
        pedestal_half_width: 0.62,
        pedestal_height: 0.28,
        gold_ring: true,
        seed: 303,
    },
    MonumentPlacement {
        shape: MonumentShape::RubyMonolith,
        default_material: DestructionMaterial::Glass,
        is_hero_specimen: false,
        xz: (1.85, -1.25),
        yaw: -0.22,
        pedestal_half_width: 0.66,
        pedestal_height: 0.32,
        gold_ring: true,
        seed: 404,
    },
    MonumentPlacement {
        shape: MonumentShape::TravertineColumn,
        default_material: DestructionMaterial::Limestone,
        is_hero_specimen: false,
        xz: (3.80, -0.75),
        yaw: 0.25,
        pedestal_half_width: 0.62,
        pedestal_height: 0.28,
        gold_ring: false,
        seed: 505,
    },
];

#[derive(Clone, Copy, Debug)]
pub(super) struct StageMaterials {
    pub(super) limestone: StandardMaterial,
    pub(super) marble: StandardMaterial,
    pub(super) ruby_glass: StandardMaterial,
    pub(super) pedestal: StandardMaterial,
    pub(super) bronze: StandardMaterial,
    pub(super) iron: StandardMaterial,
}

impl StageMaterials {
    pub(super) const fn for_preset(self, preset: DestructionMaterial) -> StandardMaterial {
        match preset {
            DestructionMaterial::Limestone => self.limestone,
            DestructionMaterial::Marble => self.marble,
            DestructionMaterial::Glass => self.ruby_glass,
        }
    }
}

pub(super) struct StageSetup {
    pub(super) scene: Scene,
    pub(super) materials: StageMaterials,
    pub(super) cannon_turret: NodeId,
}

fn wrap_repeat(tex: Texture2D) -> Texture2D {
    tex.with_wrap(TextureWrap::Repeat)
        .with_filter(TextureFilter::Linear)
        .with_anisotropy(8)
}

fn height_to_normal_map(height: &[f32], n: usize, strength: f32) -> Texture2D {
    let mut normal = vec![0_u8; n * n * 4];
    for py in 0..n {
        let (ym, yp) = ((py + n - 1) % n, (py + 1) % n);
        for px in 0..n {
            let (xm, xp) = ((px + n - 1) % n, (px + 1) % n);
            let dx = (height[py * n + xp] - height[py * n + xm]) * strength;
            let dy = (height[yp * n + px] - height[ym * n + px]) * strength;
            let nv = Vec3::new(-dx, -dy, 1.0).normalize();
            let idx = (py * n + px) * 4;
            normal[idx] = ((nv.x * 0.5 + 0.5) * 255.0) as u8;
            normal[idx + 1] = ((nv.y * 0.5 + 0.5) * 255.0) as u8;
            normal[idx + 2] = ((nv.z * 0.5 + 0.5) * 255.0) as u8;
            normal[idx + 3] = 255;
        }
    }
    wrap_repeat(Texture2D::from_linear_rgba8(n as u32, n as u32, normal))
}

fn build_flagstone_textures(seed: i32) -> (Texture2D, Texture2D) {
    const N: usize = 128;
    let mut albedo = vec![0_u8; N * N * 4];
    let mut height = vec![0.5_f32; N * N];
    let (rows, cols) = (6_i32, 4_i32);

    for py in 0..N {
        let rf = (py as f32 / N as f32) * rows as f32;
        let (ri, rl) = (rf.floor() as i32, rf.fract());
        let stagger = if (ri & 1) == 0 { 0.0 } else { 0.5 };
        for px in 0..N {
            let cf = (px as f32 / N as f32) * cols as f32 + stagger;
            let (ci, cl) = (cf.floor() as i32, cf.fract());
            let mortar = (rl.min(1.0 - rl) * rows as f32) < 0.055
                || (cl.min(1.0 - cl) * cols as f32) < 0.055;
            let tile_tone = hash(ci * 37 + ri * 101, seed);
            let grain = hash((px as i32 / 2) * 19 + (py as i32 / 2) * 59, seed + 13);
            let fine = hash(px as i32 * 11 + py as i32 * 29, seed + 41);

            height[py * N + px] = if mortar {
                0.14 + 0.06 * fine
            } else {
                (0.58 + 0.18 * tile_tone + 0.12 * grain + 0.08 * fine).clamp(0.0, 1.0)
            };
            let base = [0.34_f32, 0.35, 0.38];
            let shade = if mortar {
                0.42 + 0.08 * fine
            } else {
                0.84 + 0.22 * tile_tone + 0.09 * grain + 0.05 * fine
            };
            let idx = (py * N + px) * 4;
            for c in 0..3 {
                albedo[idx + c] = ((base[c] * shade).clamp(0.0, 1.0) * 255.0) as u8;
            }
            albedo[idx + 3] = 255;
        }
    }
    (
        wrap_repeat(Texture2D::from_rgba8(N as u32, N as u32, albedo)),
        height_to_normal_map(&height, N, 2.2),
    )
}

fn build_travertine_textures(seed: i32) -> (Texture2D, Texture2D) {
    const N: usize = 128;
    let mut albedo = vec![0_u8; N * N * 4];
    let mut height = vec![0.5_f32; N * N];

    for py in 0..N {
        let v = py as f32 / N as f32;
        let band = (v * std::f32::consts::TAU * 5.0).sin() * 0.5 + 0.5;
        let band2 = (v * std::f32::consts::TAU * 13.0 + 1.1).sin() * 0.5 + 0.5;
        for px in 0..N {
            let coarse = hash((px as i32 / 4) * 13 + (py as i32 / 2) * 67, seed);
            let fine = hash(px as i32 * 17 + py as i32 * 31, seed + 29);
            let pit = if fine < 0.075 && band < 0.55 {
                0.24
            } else {
                0.0
            };
            let h = (0.62 + 0.16 * band + 0.08 * band2 + 0.10 * coarse - pit).clamp(0.0, 1.0);
            height[py * N + px] = h;

            let warm = [0.89_f32, 0.81, 0.68];
            let shade =
                (0.82 + 0.14 * band + 0.07 * band2 + 0.07 * coarse - pit * 0.75).clamp(0.35, 1.05);
            let idx = (py * N + px) * 4;
            for c in 0..3 {
                albedo[idx + c] = ((warm[c] * shade).clamp(0.0, 1.0) * 255.0) as u8;
            }
            albedo[idx + 3] = 255;
        }
    }
    (
        wrap_repeat(Texture2D::from_rgba8(N as u32, N as u32, albedo)),
        height_to_normal_map(&height, N, 1.8),
    )
}

fn build_carrara_marble_textures(seed: i32) -> (Texture2D, Texture2D) {
    const N: usize = 128;
    let mut albedo = vec![0_u8; N * N * 4];
    let mut height = vec![0.5_f32; N * N];

    for py in 0..N {
        let v = py as f32 / N as f32;
        for px in 0..N {
            let u = px as f32 / N as f32;
            // Smooth multi-octave turbulence approximated via bilinearly blended hash cells.
            let turb = smooth_noise(u * 6.0, v * 6.0, seed) * 0.6
                + smooth_noise(u * 12.0, v * 12.0, seed + 53) * 0.3
                + smooth_noise(u * 24.0, v * 24.0, seed + 97) * 0.1;
            let phase = (u * 2.0 + v * 3.0 + turb * 1.65) * std::f32::consts::PI;
            let vein = (1.0 - phase.sin().abs()).powi(5);
            let gold_vein = (1.0 - (phase * 1.5 + 0.7).cos().abs()).powi(8);

            height[py * N + px] = (0.72 - 0.14 * vein + 0.04 * turb).clamp(0.0, 1.0);
            let ivory = [0.95_f32, 0.94, 0.92];
            let slate = [0.32_f32, 0.35, 0.40];
            let ochre = [0.76_f32, 0.62, 0.38];

            let idx = (py * N + px) * 4;
            for c in 0..3 {
                let col = ivory[c] * (1.0 - 0.65 * vein) + slate[c] * (0.65 * vein);
                let col = col * (1.0 - 0.35 * gold_vein) + ochre[c] * (0.35 * gold_vein);
                albedo[idx + c] = (col.clamp(0.0, 1.0) * 255.0) as u8;
            }
            albedo[idx + 3] = 255;
        }
    }
    (
        wrap_repeat(Texture2D::from_rgba8(N as u32, N as u32, albedo)),
        height_to_normal_map(&height, N, 1.1),
    )
}

fn smooth_noise(x: f32, y: f32, seed: i32) -> f32 {
    let (xi, yi) = (x.floor() as i32, y.floor() as i32);
    let (xf, yf) = (x - x.floor(), y - y.floor());
    let u = xf * xf * (3.0 - 2.0 * xf);
    let v = yf * yf * (3.0 - 2.0 * yf);
    let wrap_cell = |c: i32| c.rem_euclid(24);
    let sample = |cx: i32, cy: i32| hash(wrap_cell(cx) * 73 + wrap_cell(cy) * 179, seed);
    let n00 = sample(xi, yi);
    let n10 = sample(xi + 1, yi);
    let n01 = sample(xi, yi + 1);
    let n11 = sample(xi + 1, yi + 1);
    let nx0 = n00 + (n10 - n00) * u;
    let nx1 = n01 + (n11 - n01) * u;
    nx0 + (nx1 - nx0) * v
}

fn register_pair(scene: &mut Scene, pair: (Texture2D, Texture2D)) -> (TextureId, TextureId) {
    (scene.add_texture(pair.0), scene.add_texture(pair.1))
}

pub(super) fn build_destruction_stage() -> StageSetup {
    let mut scene = Scene::new()
        .with_background(BACKGROUND_HEX)
        .with_atmosphere(AtmosphereConfig::golden_hour())
        .with_ambient_light(AmbientLight::new(0xdce7ff, 0.22))
        .with_hemisphere_light(HemisphereLight::new(0x9ec5ff, 0x2d2218, 0.38))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.54, 0.68, 0.50).normalize(), 1.85)
                .with_color_hex(0xffe7c2)
                .with_csm(3, 46.0)
                .with_cast_shadow(true),
        );

    let (flag_alb, flag_nrm) = register_pair(&mut scene, build_flagstone_textures(511));
    let (trav_alb, trav_nrm) = register_pair(&mut scene, build_travertine_textures(733));
    let (marb_alb, marb_nrm) = register_pair(&mut scene, build_carrara_marble_textures(919));

    let floor_mat = StandardMaterial::from_hex(0xb8c0cc)
        .with_map(flag_alb)
        .with_normal_map(flag_nrm)
        .with_normal_scale(0.90)
        .with_uv_scale(8.0, 6.5)
        .with_roughness(0.78)
        .with_metallic(0.04);

    let plinth_trim_mat = StandardMaterial::from_hex(0xd6c7ae)
        .with_map(trav_alb)
        .with_normal_map(trav_nrm)
        .with_normal_scale(0.75)
        .with_uv_scale(3.0, 1.0)
        .with_roughness(0.70)
        .with_metallic(0.03);

    let pedestal_mat = StandardMaterial::from_hex(0x3f4552)
        .with_map(flag_alb)
        .with_normal_map(flag_nrm)
        .with_normal_scale(0.60)
        .with_uv_scale(1.5, 1.5)
        .with_roughness(0.54)
        .with_metallic(0.10);

    let limestone = StandardMaterial::from_hex(0xe4d6be)
        .with_map(trav_alb)
        .with_normal_map(trav_nrm)
        .with_normal_scale(0.88)
        .with_roughness(0.72)
        .with_metallic(0.02);

    let marble = StandardMaterial::from_hex(0xe6e3dc)
        .with_map(marb_alb)
        .with_normal_map(marb_nrm)
        .with_normal_scale(0.65)
        .with_roughness(0.24)
        .with_metallic(0.02)
        .with_clearcoat(0.42, 0.16);

    let ruby_glass = StandardMaterial::tinted_glass(0xd91642, 0.44)
        .with_ior(1.66)
        .with_roughness(0.05)
        .with_clearcoat(0.88, 0.06)
        .with_glints(0.28, 92.0);

    let bronze = StandardMaterial::from_hex(0xc4934a)
        .with_roughness(0.26)
        .with_metallic(0.90)
        .with_clearcoat(0.35, 0.18);

    let iron = StandardMaterial::from_hex(0x282d36)
        .with_roughness(0.34)
        .with_metallic(0.86);

    // Lower courtyard terrace & main stepped sanctuary plinth (`y = 0.0` top surface).
    scene.add(
        Mesh::new(BoxGeometry::new(36.0, 0.40, 32.0), floor_mat)
            .with_name("OuterTerrace")
            .with_xyz(0.0, -0.52, 0.0),
    );
    scene.add(
        Mesh::new(BoxGeometry::new(17.6, 0.32, 14.4), plinth_trim_mat)
            .with_name("PlinthStepLower")
            .with_xyz(0.0, -0.26, -0.2),
    );
    scene.add(
        Mesh::new(BoxGeometry::new(16.4, 0.24, 13.2), floor_mat)
            .with_name("CourtyardPlinth")
            .with_xyz(0.0, -0.12, -0.2),
    );

    // Low perimeter stone balustrade curbs keeping tumbling Voronoi shards framed on the plinth.
    for (w, h, d, x, z) in [
        (16.4, 0.56, 0.46, 0.0, -6.57),
        (16.4, 0.36, 0.42, 0.0, 6.19),
        (0.46, 0.52, 12.4, -7.97, -0.2),
        (0.46, 0.52, 12.4, 7.97, -0.2),
    ] {
        scene.add(Mesh::new(BoxGeometry::new(w, h, d), plinth_trim_mat).with_xyz(x, h * 0.5, z));
    }

    // Rear sanctuary backdrop piers & bronze sun-braziers framing the golden-hour skyline.
    for x_pier in [-6.4_f32, -2.6, 2.6, 6.4] {
        scene.add(
            Mesh::new(BoxGeometry::new(0.86, 1.85, 0.86), plinth_trim_mat)
                .with_xyz(x_pier, 0.925, -6.55),
        );
        scene.add(
            Mesh::new(BoxGeometry::new(0.98, 0.18, 0.98), pedestal_mat)
                .with_xyz(x_pier, 1.94, -6.55),
        );
        scene.add(Mesh::new(SphereGeometry::new(0.24, 18), bronze).with_xyz(x_pier, 2.22, -6.55));
    }

    // Warm golden fill and cool sky bounce lights to illuminate cleaved interior facets.
    scene.add_point_light(
        PointLight::new(Vec3::new(-2.8, 3.2, 2.4), 0xffc078, 3.6, 11.5).with_cast_shadow(false),
    );
    scene.add_point_light(
        PointLight::new(Vec3::new(3.0, 2.8, 1.8), 0x93c5fd, 2.6, 10.5).with_cast_shadow(false),
    );

    // Foreground siege cannon carriage + Aimable bronze barrel group at `CANNON_PIVOT`.
    scene.add(
        Mesh::new(BoxGeometry::new(1.25, 0.34, 1.55), pedestal_mat)
            .with_name("CannonBase")
            .with_xyz(CANNON_PIVOT.x, 0.17, CANNON_PIVOT.z + 0.12),
    );
    for side in [-0.52_f32, 0.52] {
        scene.add(
            Mesh::new(CylinderGeometry::new(0.30, 0.30, 0.14, 20), iron)
                .with_rotation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2))
                .with_xyz(CANNON_PIVOT.x + side, 0.36, CANNON_PIVOT.z + 0.05),
        );
        scene.add(
            Mesh::new(BoxGeometry::new(0.16, 0.44, 0.85), bronze).with_xyz(
                CANNON_PIVOT.x + side * 0.68,
                0.62,
                CANNON_PIVOT.z + 0.08,
            ),
        );
    }

    let cannon_turret = scene.add_group("CannonTurret", Transform::from_translation(CANNON_PIVOT));
    // Barrel points along local `-Z` when unrotated (`CylinderGeometry` is `+Y`, rotated `-90°` around `X`).
    let barrel_rot = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
    scene.add_mesh_to(
        cannon_turret,
        Mesh::new(CylinderGeometry::new(0.145, 0.21, 1.48, 22), bronze)
            .with_name("CannonBarrel")
            .with_rotation(barrel_rot)
            .with_xyz(0.0, 0.0, -0.46),
    );
    scene.add_mesh_to(
        cannon_turret,
        Mesh::new(CylinderGeometry::new(0.175, 0.175, 0.14, 22), iron)
            .with_name("CannonMuzzleRing")
            .with_rotation(barrel_rot)
            .with_xyz(0.0, 0.0, -1.18),
    );
    scene.add_mesh_to(
        cannon_turret,
        Mesh::new(SphereGeometry::new(0.22, 18), bronze)
            .with_name("CannonBreech")
            .with_xyz(0.0, 0.0, 0.30),
    );

    StageSetup {
        scene,
        materials: StageMaterials {
            limestone,
            marble,
            ruby_glass,
            pedestal: pedestal_mat,
            bronze,
            iron,
        },
        cannon_turret,
    }
}

/// Populates static courtyard floor and perimeter balustrade colliders into `world`.
pub(super) fn add_stage_colliders(world: &mut PhysicsWorld) {
    // Main plinth floor (`y = 0.0` top surface) + wide outer safety floor (`y = -0.32`).
    world.add_body(
        RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(8.2, 0.5, 6.6)))
            .with_xyz(0.0, -0.5, -0.2)
            .with_friction(0.75)
            .with_restitution(0.08),
    );
    world.add_body(
        RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(28.0, 0.5, 28.0)))
            .with_xyz(0.0, -0.82, 0.0)
            .with_friction(0.78)
            .with_restitution(0.06),
    );
    // Perimeter balustrade curb colliders.
    for (hx, hy, hz, x, y, z) in [
        (8.2, 0.28, 0.23, 0.0, 0.28, -6.57),
        (8.2, 0.18, 0.21, 0.0, 0.18, 6.19),
        (0.23, 0.26, 6.2, -7.97, 0.26, -0.2),
        (0.23, 0.26, 6.2, 7.97, 0.26, -0.2),
    ] {
        world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(hx, hy, hz))).with_xyz(x, y, z),
        );
    }
}

/// Adds the carved stone pedestal for one monument both to `scene` and as a static box collider in
/// `world`, returning the pedestal top `y` elevation.
pub(super) fn add_pedestal(
    scene: &mut Scene,
    world: &mut PhysicsWorld,
    materials: &StageMaterials,
    xz: (f32, f32),
    half_width: f32,
    height: f32,
    gold_ring: bool,
) -> (Vec<NodeId>, f32) {
    let mut nodes = Vec::with_capacity(2);
    nodes.push(
        scene.add(
            Mesh::new(
                BoxGeometry::new(half_width * 2.0, height, half_width * 2.0),
                materials.pedestal,
            )
            .with_xyz(xz.0, height * 0.5, xz.1),
        ),
    );
    if gold_ring {
        nodes.push(
            scene.add(
                Mesh::new(
                    BoxGeometry::new(half_width * 2.12, 0.06, half_width * 2.12),
                    materials.bronze,
                )
                .with_xyz(xz.0, height - 0.03, xz.1),
            ),
        );
    }
    world.add_body(
        RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(
            half_width,
            height * 0.5,
            half_width,
        )))
        .with_xyz(xz.0, height * 0.5, xz.1)
        .with_friction(0.76)
        .with_restitution(0.08),
    );
    (nodes, height)
}

#[derive(Clone, Copy, Debug)]
pub(super) struct SpawnMonumentDesc {
    pub(super) idx: usize,
    pub(super) shape: MonumentShape,
    pub(super) mat_kind: DestructionMaterial,
    pub(super) origin: Vec3,
    pub(super) rotation: Quat,
    pub(super) shard_count: usize,
    pub(super) seed: u32,
}

/// Fractures `desc.shape` into `desc.shard_count` Voronoi shards, mounts its intact and per-shard
/// meshes in `scene`, and registers a [`DestructibleBody`] in `world`.
pub(super) fn spawn_fractured_monument(
    scene: &mut Scene,
    world: &mut PhysicsWorld,
    materials: &StageMaterials,
    desc: SpawnMonumentDesc,
) -> (DestructibleBody, NodeId, Vec<NodeId>) {
    let SpawnMonumentDesc {
        idx,
        shape,
        mat_kind,
        origin,
        rotation,
        shard_count,
        seed,
    } = desc;
    let poly = shape.polyhedron();
    let impact_bias_local = match shape {
        MonumentShape::TravertineColumn => Vec3::new(0.0, -0.85, 0.42),
        MonumentShape::MarbleObelisk => Vec3::new(0.10, 0.15, 0.38),
        MonumentShape::HeroSpecimen => Vec3::new(0.0, 0.10, 0.40),
        MonumentShape::RubyMonolith => Vec3::new(0.05, 0.0, 0.22),
    };
    let frac_cfg = FractureConfig::new(shard_count)
        .with_seed(seed)
        .with_impact(impact_bias_local, mat_kind.impact_concentration())
        .with_interior_uv_scale(1.8);
    let pattern = VoronoiFracturer::fracture_convex_polyhedron(&poly, &frac_cfg);
    let render_mat = materials.for_preset(mat_kind);

    let intact_node = scene.add(
        Mesh::new(Geometry::custom(poly.to_mesh_data()), render_mat)
            .with_name(format!("MonumentIntact{idx}"))
            .with_position(origin)
            .with_rotation(rotation),
    );
    let mut shard_nodes = Vec::with_capacity(pattern.shard_count());
    for (s_idx, shard) in pattern.shards.iter().enumerate() {
        let s_pos = origin + rotation * shard.centroid;
        let s_node = scene.add(
            Mesh::new(Geometry::custom(shard.mesh.clone()), render_mat)
                .with_name(format!("Monument{idx}_Shard{s_idx}"))
                .with_position(s_pos)
                .with_rotation(rotation),
        );
        scene.set_visible(s_node, false);
        shard_nodes.push(s_node);
    }

    let mut body = DestructibleBody::new(
        world,
        pattern,
        origin,
        rotation,
        mat_kind.destructible_config(),
    );
    body.bind_shard_nodes(world, scene, &shard_nodes);
    (body, intact_node, shard_nodes)
}
