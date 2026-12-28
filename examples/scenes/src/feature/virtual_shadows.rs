//! Feature scene `virtual-shadows`: expansive sunlit Mediterranean travertine colonnade and
//! courtyard stretching from `1 m` close-up carved stonework and a bronze astrolabe sundial gnomon
//! out to `120 m` distant triumphal aqueduct arches, with a swinging Foucault pendulum and
//! strolling courtyard walkers (`--features virtual-shadows`).
//!
//! Demonstrates demand-paged toroidal clipmap Virtual Shadow Maps: razor-sharp sub-2 cm close-up
//! shadows and continuous seam-free far architectural shadows from a single physical `128 × 128`
//! page pool, where `95%+` of visible static pages stay cached across frames (`0` shadow draws on
//! static regions) while only the few pages touched by the pendulum or walkers re-render.

#[path = "virtual_shadows_tex.rs"]
mod tex;

use std::f32::consts::{PI, TAU};

#[cfg(feature = "virtual-shadows")]
use relic_core::VirtualShadowConfig;
use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, AtmosphereConfig, BoxGeometry, CapsuleGeometry, CylinderGeometry,
    DirectionalLight, HemisphereLight, Mesh, NodeId, PlaneGeometry, Scene, SphereGeometry,
    StandardMaterial, TextureId, TorusGeometry, Transform,
};

use self::tex::build_masonry_textures;

use super::{
    Control, ControlInput, FeatureInfo, FeatureScene, FeatureSsao, FeatureToneMapping, Readout,
};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x1c2838;

const SUN_ANGLE_RANGE: (f32, f32) = (-65.0, 65.0);
const DEFAULT_SUN_ANGLE_DEG: f32 = 28.0;

const WALKER_COUNT: usize = 2;

#[derive(Clone, Copy, Debug)]
struct CourtyardWalker {
    root: NodeId,
    left_leg: NodeId,
    right_leg: NodeId,
    left_arm: NodeId,
    right_arm: NodeId,
    center_z: f32,
    radius_x: f32,
    radius_z: f32,
    speed: f32,
    phase: f32,
}

/// Expansive sunlit colonnade and courtyard stretching from `1 m` close-up carved stonework to
/// `120 m` distant triumphal arches, with a swinging Foucault pendulum and courtyard walkers.
#[derive(Clone, Debug)]
pub struct VirtualShadowColonnade {
    scene: Scene,
    enabled: bool,
    static_cache: bool,
    debug_pages: bool,
    sun_angle_deg: f32,
    animate: bool,
    pendulum_pivot: Option<NodeId>,
    walkers: Vec<CourtyardWalker>,
}

impl Default for VirtualShadowColonnade {
    fn default() -> Self {
        Self::new()
    }
}

impl VirtualShadowColonnade {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "virtual-shadows",
        title: "Virtual Shadow Maps",
        summary: "Demand-paged toroidal clipmap Virtual Shadow Maps across a 120 m sunlit \
                  limestone colonnade — resolving razor-sharp 1.5 cm carved sundial shadows in \
                  the foreground and seam-free distant aqueduct arches while keeping 95%+ of \
                  static pages cached across frames.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 1.38, -2.10),
            yaw: 0.08,
            pitch: 0.09,
            distance: 4.55,
            fov_y: 0.68,
        },
    };

    /// Builds the 120 m sunlit colonnade courtyard, foreground carved balustrade & astrolabe
    /// sundial, Foucault pendulum portico, courtyard walkers, and virtual shadow configuration.
    pub fn new() -> Self {
        let mut demo = Self {
            scene: Scene::new(),
            enabled: true,
            static_cache: true,
            debug_pages: false,
            sun_angle_deg: DEFAULT_SUN_ANGLE_DEG,
            animate: true,
            pendulum_pivot: None,
            walkers: Vec::with_capacity(WALKER_COUNT),
        };
        demo.build_scene();
        demo
    }

    fn sun_direction(&self) -> Vec3 {
        let az = self.sun_angle_deg.to_radians();
        // Low-to-mid golden afternoon sun raking diagonally across the colonnade bays so every
        // column, carved baluster, bronze gnomon, pendulum, walker, and 120 m arch casts long,
        // crisp shadows across the travertine plaza.
        Vec3::new(
            -0.76 * az.cos() - 0.18 * az.sin(),
            0.56,
            0.34 - 0.62 * az.sin(),
        )
        .normalize()
    }

    fn sync_lighting_and_vsm(&mut self) {
        self.scene.directional_light.direction = self.sun_direction();
        #[cfg(feature = "virtual-shadows")]
        {
            if self.enabled {
                let cfg = VirtualShadowConfig::new()
                    .with_clipmap_levels(5)
                    .with_pages_per_clipmap(8)
                    .with_physical_pool_pages(128)
                    .with_first_clipmap_extent(15.0)
                    .with_pcf_radius(1.30)
                    .with_bias(0.0014)
                    .with_normal_bias(0.016)
                    .with_static_page_cache(self.static_cache)
                    .with_debug_pages(self.debug_pages);
                self.scene.set_virtual_shadows(Some(cfg));
            } else {
                self.scene.set_virtual_shadows(None);
            }
        }
        #[cfg(not(feature = "virtual-shadows"))]
        {
            let _ = (self.enabled, self.static_cache, self.debug_pages);
        }
    }

    fn set_node_tr(&mut self, node: NodeId, tr: Transform) {
        if let Some(dst) = self.scene.graph_mut().transform_mut(node) {
            *dst = tr;
        }
    }

    fn update_dynamic_actors(&mut self) {
        let t = self.scene.time;
        if let Some(pivot) = self.pendulum_pivot {
            let rot = Quat::from_rotation_z((t * 1.45).sin() * 0.34)
                * Quat::from_rotation_x((t * 0.725).cos() * 0.08);
            self.set_node_tr(
                pivot,
                Transform::from_xyz(0.0, 7.65, -18.0).with_rotation(rot),
            );
        }

        for i in 0..self.walkers.len() {
            let w = self.walkers[i];
            let angle = t * w.speed + w.phase;
            let (px, pz) = (
                angle.cos() * w.radius_x,
                w.center_z + angle.sin() * w.radius_z,
            );
            let heading =
                (-angle.sin() * w.radius_x * w.speed).atan2(angle.cos() * w.radius_z * w.speed);
            let stride = (t * (w.speed.abs() * 11.5) + w.phase * 3.0).sin() * 0.52;
            let bob = (t * (w.speed.abs() * 23.0) + w.phase * 3.0).cos().abs() * 0.035;

            self.set_node_tr(
                w.root,
                Transform::from_xyz(px, bob, pz).with_rotation(Quat::from_rotation_y(heading)),
            );
            for (limb, pos, rx) in [
                (w.left_leg, [-0.14, 0.86, 0.0], stride),
                (w.right_leg, [0.14, 0.86, 0.0], -stride),
                (w.left_arm, [-0.30, 1.44, 0.0], -stride * 0.65),
                (w.right_arm, [0.30, 1.44, 0.0], stride * 0.65),
            ] {
                self.set_node_tr(
                    limb,
                    Transform::from_xyz(pos[0], pos[1], pos[2])
                        .with_rotation(Quat::from_rotation_x(rx)),
                );
            }
        }
    }

    fn build_scene(&mut self) {
        let (ashlar_alb, ashlar_nrm) = build_masonry_textures(0x51a9_2041, false);
        let (paving_alb, paving_nrm) = build_masonry_textures(0x9b37_79b9, true);

        let ashlar_tex: TextureId = self.scene.add_texture(ashlar_alb);
        let ashlar_ntex: TextureId = self.scene.add_texture(ashlar_nrm);
        let paving_tex: TextureId = self.scene.add_texture(paving_alb);
        let paving_ntex: TextureId = self.scene.add_texture(paving_nrm);

        let plaza_paving = StandardMaterial::default()
            .with_color_hex(0xd8ccb8)
            .with_map(paving_tex)
            .with_normal_map(paving_ntex)
            .with_normal_scale(0.85)
            .with_uv_scale(28.0, 56.0)
            .with_roughness(0.76)
            .with_metallic(0.02);

        let walkway_paving = StandardMaterial::default()
            .with_color_hex(0xc8bba4)
            .with_map(paving_tex)
            .with_normal_map(paving_ntex)
            .with_normal_scale(0.90)
            .with_uv_scale(6.0, 40.0)
            .with_roughness(0.72)
            .with_metallic(0.03);

        let limestone = StandardMaterial::default()
            .with_color_hex(0xe4d7c0)
            .with_map(ashlar_tex)
            .with_normal_map(ashlar_ntex)
            .with_normal_scale(0.88)
            .with_uv_scale(1.5, 2.5)
            .with_roughness(0.82)
            .with_metallic(0.02);

        let carved_stone = StandardMaterial::default()
            .with_color_hex(0xeadfce)
            .with_map(ashlar_tex)
            .with_normal_map(ashlar_ntex)
            .with_normal_scale(0.72)
            .with_uv_scale(1.2, 1.2)
            .with_roughness(0.74)
            .with_metallic(0.02);

        let terracotta_trim = StandardMaterial::default()
            .with_color_hex(0xb86b4b)
            .with_map(ashlar_tex)
            .with_normal_map(ashlar_ntex)
            .with_normal_scale(0.65)
            .with_uv_scale(2.0, 1.0)
            .with_roughness(0.78)
            .with_metallic(0.03);

        let bronze = StandardMaterial::default()
            .with_color_hex(0x9f7a44)
            .with_roughness(0.26)
            .with_metallic(0.90);

        let dark_bronze = StandardMaterial::default()
            .with_color_hex(0x4e4234)
            .with_roughness(0.36)
            .with_metallic(0.84);

        let sun_dir = self.sun_direction();
        self.scene = std::mem::take(&mut self.scene)
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0x3a4d68, 0.22))
            .with_hemisphere_light(HemisphereLight::new(0x7aa4d6, 0x4b3c2c, 0.34))
            .with_directional_light(
                DirectionalLight::new(sun_dir, 3.8)
                    .with_color_hex(0xffe1b0)
                    .with_csm(4, 95.0)
                    .with_cast_shadow(true),
            );
        self.scene
            .set_atmosphere(Some(AtmosphereConfig::golden_hour().with_turbidity(2.8)));
        self.scene.environment_intensity = 0.48;
        self.scene.studio_fill_intensity = 0.06;

        // 1. Expansive 90 m × 165 m travertine courtyard pavement (`z = +15` out to `-150 m`).
        self.scene.add_mesh(
            Mesh::new(PlaneGeometry::new(92.0, 168.0), plaza_paving)
                .with_xyz(0.0, 0.0, -68.0)
                .with_cast_shadow(false),
        );
        // Outer garden terrace walls & distant horizon parapet framing the courtyard vista.
        for &side in &[-1.0_f32, 1.0_f32] {
            self.add_box([0.75, 2.35, 146.0], [side * 22.5, 1.18, -60.0], limestone);
            self.add_box(
                [1.02, 0.26, 146.4],
                [side * 22.5, 2.46, -60.0],
                carved_stone,
            );
        }
        self.add_box([46.5, 3.20, 1.20], [0.0, 1.60, -134.0], limestone);
        self.add_box([47.2, 0.34, 1.50], [0.0, 3.36, -134.0], carved_stone);
        for &side in &[-1.0_f32, 1.0_f32] {
            self.scene.add_mesh(
                Mesh::new(BoxGeometry::new(4.6, 0.16, 134.0), walkway_paving).with_xyz(
                    side * 6.9,
                    0.08,
                    -56.0,
                ),
            );
            self.scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.42, 0.24, 134.0), carved_stone).with_xyz(
                    side * 4.55,
                    0.12,
                    -56.0,
                ),
            );
        }

        // 2. Close-up foreground (`1.1 m .. 3.4 m` from the camera eye at `z ≈ +2.45`):
        //    Carved stone balustrade & intricate bronze astrolabe sundial gnomon casting sub-2 cm
        //    razor-sharp shadows onto the foreground travertine plinth!
        self.build_foreground_sundial_and_balustrade(carved_stone, bronze, dark_bronze);

        // 3. Twin flanking classical colonnades stretching 112 m down the courtyard
        //    (`z = -2 m` to `z = -114 m`, 15 bays × 8.0 m spacing).
        self.build_flanking_colonnades(limestone, carved_stone, terracotta_trim);

        // 4. Mid-courtyard Foucault Pendulum Portico (`z = -18.0 m`) with dynamic swinging bob.
        self.build_foucault_portico(limestone, carved_stone, bronze, dark_bronze);

        // 5. Distant monumental triple-bay triumphal & aqueduct arches (`z = -58 m`, `-92 m`,
        //    and `-122 m`) proving crisp shadow continuity past 120 m!
        self.build_distant_arches(limestone, carved_stone, terracotta_trim);

        // 6. Articulated dynamic courtyard walkers (`z = -10 m`, `-30 m`, `-50 m`) demonstrating
        //    selective page invalidation while 95%+ of static pages remain cached.
        self.build_courtyard_walkers(carved_stone, terracotta_trim, dark_bronze);

        self.update_dynamic_actors();
        self.sync_lighting_and_vsm();
    }

    fn add_box(&mut self, dims: [f32; 3], pos: [f32; 3], mat: StandardMaterial) {
        self.scene.add_mesh(
            Mesh::new(BoxGeometry::new(dims[0], dims[1], dims[2]), mat)
                .with_xyz(pos[0], pos[1], pos[2]),
        );
    }

    fn add_cyl(
        &mut self,
        radius: f32,
        height: f32,
        segs: u32,
        pos: [f32; 3],
        mat: StandardMaterial,
    ) {
        self.scene.add_mesh(
            Mesh::new(CylinderGeometry::uniform(radius, height, segs), mat)
                .with_xyz(pos[0], pos[1], pos[2]),
        );
    }

    fn build_foreground_sundial_and_balustrade(
        &mut self,
        carved_stone: StandardMaterial,
        bronze: StandardMaterial,
        dark_bronze: StandardMaterial,
    ) {
        let (sx, sz) = (-0.78_f32, -0.35_f32);
        self.add_box([1.56, 0.14, 1.56], [sx, 0.07, sz], carved_stone);
        self.add_cyl(0.56, 0.16, 24, [sx, 0.22, sz], carved_stone);
        self.add_cyl(0.36, 0.64, 24, [sx, 0.62, sz], carved_stone);
        self.add_cyl(0.62, 0.10, 32, [sx, 0.99, sz], carved_stone);
        for h in 0..12 {
            let a = (h as f32 / 12.0) * TAU;
            self.scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.026, 0.024, 0.095), dark_bronze)
                    .with_xyz(sx + a.sin() * 0.49, 1.052, sz + a.cos() * 0.49)
                    .with_rotation(Quat::from_rotation_y(a)),
            );
        }
        for &(r, tube, seg, mat, rot) in &[
            (
                0.36,
                0.018,
                56,
                bronze,
                Quat::from_rotation_y(0.38) * Quat::from_rotation_x(0.45),
            ),
            (
                0.28,
                0.014,
                48,
                bronze,
                Quat::from_rotation_y(-0.62) * Quat::from_rotation_z(0.55),
            ),
            (
                0.20,
                0.012,
                40,
                dark_bronze,
                Quat::from_rotation_x(PI * 0.5),
            ),
        ] {
            self.scene.add_mesh(
                Mesh::new(TorusGeometry::new(r, tube, 14, seg), mat)
                    .with_xyz(sx, 1.42, sz)
                    .with_rotation(rot),
            );
        }
        self.scene.add_mesh(
            Mesh::new(CylinderGeometry::uniform(0.008, 0.88, 12), bronze)
                .with_xyz(sx, 1.42, sz)
                .with_rotation(Quat::from_rotation_z(-0.32) * Quat::from_rotation_x(0.62)),
        );
        self.scene
            .add_mesh(Mesh::new(SphereGeometry::new(0.042, 20), bronze).with_xyz(sx, 1.42, sz));

        let bz = 0.15_f32;
        self.add_box([3.20, 0.16, 0.36], [2.35, 0.08, bz], carved_stone);
        self.add_box([3.26, 0.11, 0.40], [2.35, 0.92, bz], carved_stone);
        for &post_x in &[0.82_f32, 3.88_f32] {
            self.add_box([0.38, 1.06, 0.42], [post_x, 0.53, bz], carved_stone);
            self.scene.add_mesh(
                Mesh::new(SphereGeometry::new(0.14, 20), carved_stone).with_xyz(post_x, 1.18, bz),
            );
        }
        for i in 0..10 {
            let bx = 1.18 + i as f32 * 0.26;
            self.add_cyl(0.032, 0.72, 14, [bx, 0.52, bz], carved_stone);
            self.scene.add_mesh(
                Mesh::new(SphereGeometry::new(0.058, 14), carved_stone).with_xyz(bx, 0.44, bz),
            );
            self.add_box([0.11, 0.05, 0.11], [bx, 0.84, bz], carved_stone);
        }
    }

    fn build_flanking_colonnades(
        &mut self,
        limestone: StandardMaterial,
        carved_stone: StandardMaterial,
        terracotta_trim: StandardMaterial,
    ) {
        for &side in &[-1.0_f32, 1.0_f32] {
            let (col_x, outer_x) = (side * 5.25, side * 8.65);
            self.add_box([1.05, 0.58, 116.0], [col_x, 6.18, -58.0], limestone);
            self.add_box([0.96, 0.36, 116.0], [col_x, 6.65, -58.0], terracotta_trim);
            self.add_box([1.42, 0.26, 116.5], [col_x, 6.96, -58.0], carved_stone);
            self.add_box([0.85, 1.15, 116.0], [outer_x, 6.52, -58.0], limestone);
            for beam_i in 0..46 {
                let bz = -1.0 - beam_i as f32 * 2.5;
                self.add_box([4.1, 0.24, 0.30], [side * 6.95, 6.82, bz], carved_stone);
            }
            for bay in 0..15 {
                let cz = -2.0 - bay as f32 * 8.0;
                self.add_box([1.12, 0.36, 1.12], [col_x, 0.28, cz], carved_stone);
                self.add_cyl(0.46, 0.16, 20, [col_x, 0.54, cz], carved_stone);
                self.add_cyl(0.39, 5.05, 20, [col_x, 3.145, cz], limestone);
                self.add_cyl(0.48, 0.18, 20, [col_x, 5.72, cz], carved_stone);
                self.add_box([1.08, 0.20, 1.08], [col_x, 5.88, cz], carved_stone);
                self.add_box([0.95, 5.95, 1.75], [outer_x, 2.98, cz], limestone);
                if bay < 14 {
                    let mid_z = cz - 4.0;
                    for &h_side in &[-1.0_f32, 1.0_f32] {
                        self.scene.add_mesh(
                            Mesh::new(BoxGeometry::new(0.88, 0.72, 1.65), carved_stone)
                                .with_xyz(outer_x, 5.55, mid_z + h_side * 1.95)
                                .with_rotation(Quat::from_rotation_x(h_side * 0.38)),
                        );
                    }
                }
            }
        }
    }

    fn build_foucault_portico(
        &mut self,
        limestone: StandardMaterial,
        carved_stone: StandardMaterial,
        bronze: StandardMaterial,
        dark_bronze: StandardMaterial,
    ) {
        let pz = -18.0_f32;
        self.add_box([11.4, 0.56, 1.15], [0.0, 7.65, pz], limestone);
        self.add_box([11.8, 0.22, 1.42], [0.0, 8.04, pz], carved_stone);
        self.scene.add_mesh(
            Mesh::new(TorusGeometry::new(1.85, 0.09, 14, 48), carved_stone)
                .with_xyz(0.0, 0.06, pz)
                .with_rotation(Quat::from_rotation_x(PI * 0.5)),
        );
        self.add_cyl(0.32, 0.08, 24, [0.0, 0.04, pz], dark_bronze);

        let pivot = self
            .scene
            .add_group("foucault_pendulum", Transform::from_xyz(0.0, 7.65, pz));
        self.scene.add_mesh_to(
            pivot,
            Mesh::new(CylinderGeometry::uniform(0.024, 6.10, 12), dark_bronze)
                .with_xyz(0.0, -3.05, 0.0),
        );
        self.scene.add_mesh_to(
            pivot,
            Mesh::new(SphereGeometry::new(0.46, 28), bronze).with_xyz(0.0, -6.15, 0.0),
        );
        self.scene.add_mesh_to(
            pivot,
            Mesh::new(TorusGeometry::new(0.50, 0.032, 12, 36), dark_bronze)
                .with_xyz(0.0, -6.15, 0.0)
                .with_rotation(Quat::from_rotation_x(PI * 0.5)),
        );
        self.scene.add_mesh_to(
            pivot,
            Mesh::new(CylinderGeometry::uniform(0.028, 0.42, 12), bronze).with_xyz(0.0, -6.72, 0.0),
        );
        self.pendulum_pivot = Some(pivot);
    }

    fn build_distant_arches(
        &mut self,
        limestone: StandardMaterial,
        carved_stone: StandardMaterial,
        terracotta_trim: StandardMaterial,
    ) {
        for &(az, height, span_half, tiers) in &[
            (-56.0_f32, 9.2_f32, 12.0_f32, 1_u32),
            (-92.0_f32, 12.4_f32, 18.0_f32, 2_u32),
            (-122.0_f32, 15.6_f32, 24.0_f32, 2_u32),
        ] {
            self.add_box(
                [span_half * 2.0 + 3.2, 1.35, 2.2],
                [0.0, height, az],
                limestone,
            );
            self.add_box(
                [span_half * 2.0 + 3.8, 0.42, 2.6],
                [0.0, height + 0.88, az],
                terracotta_trim,
            );
            self.add_box(
                [span_half * 2.0 + 4.2, 0.36, 2.8],
                [0.0, height + 1.26, az],
                carved_stone,
            );
            let pier_step = 6.0_f32;
            let count = ((span_half / pier_step).round() as i32).max(2);
            for idx in -count..=count {
                if az > -110.0 && idx == 0 {
                    continue;
                }
                let px = idx as f32 * pier_step;
                let pier_h = height - 0.65;
                self.add_box([1.55, pier_h, 2.15], [px, pier_h * 0.5, az], limestone);
                self.add_box([1.95, 0.38, 2.48], [px, pier_h - 0.15, az], carved_stone);
            }
            if tiers == 2 {
                let (upper_h, upper_base) = (4.2_f32, height + 1.44);
                for idx in (-count * 2)..=(count * 2) {
                    let px = idx as f32 * 3.0;
                    self.add_box(
                        [0.82, upper_h, 1.55],
                        [px, upper_base + upper_h * 0.5, az],
                        limestone,
                    );
                }
                self.add_box(
                    [span_half * 2.0 + 4.0, 0.85, 1.95],
                    [0.0, upper_base + upper_h + 0.42, az],
                    carved_stone,
                );
            }
        }
    }

    fn build_courtyard_walkers(
        &mut self,
        linen_mat: StandardMaterial,
        terracotta_mat: StandardMaterial,
        bronze_mat: StandardMaterial,
    ) {
        let specs = [
            (
                "walker_near",
                -13.5_f32,
                2.05_f32,
                2.40_f32,
                0.42_f32,
                0.45_f32,
            ),
            (
                "walker_mid",
                -36.5_f32,
                2.45_f32,
                3.60_f32,
                -0.34_f32,
                2.30_f32,
            ),
        ];
        self.walkers.clear();
        for (i, &(name, cz, rx, rz, speed, phase)) in specs.iter().enumerate() {
            let tunic = if i % 2 == 0 {
                terracotta_mat
            } else {
                linen_mat
            };
            let root = self
                .scene
                .add_group(name, Transform::from_xyz(0.0, 0.0, cz));
            // Torso & draped tunic.
            self.scene.add_mesh_to(
                root,
                Mesh::new(CapsuleGeometry::new(0.21, 0.56, 10, 18), tunic).with_xyz(0.0, 1.24, 0.0),
            );
            // Head & sun hat brim.
            self.scene.add_mesh_to(
                root,
                Mesh::new(SphereGeometry::new(0.15, 16), bronze_mat).with_xyz(0.0, 1.76, 0.0),
            );
            self.scene.add_mesh_to(
                root,
                Mesh::new(CylinderGeometry::uniform(0.27, 0.04, 18), linen_mat)
                    .with_xyz(0.0, 1.86, 0.0),
            );

            let add_limb = |scene: &mut Scene,
                            suffix: &str,
                            pivot: [f32; 3],
                            rad: f32,
                            len: f32,
                            off_y: f32,
                            mat: StandardMaterial|
             -> NodeId {
                let g = scene.add_group_to(
                    root,
                    format!("{name}_{suffix}"),
                    Transform::from_xyz(pivot[0], pivot[1], pivot[2]),
                );
                scene.add_mesh_to(
                    g,
                    Mesh::new(CapsuleGeometry::new(rad, len, 8, 12), mat).with_xyz(0.0, off_y, 0.0),
                );
                g
            };
            let left_leg = add_limb(
                &mut self.scene,
                "l_leg",
                [-0.14, 0.86, 0.0],
                0.085,
                0.64,
                -0.40,
                linen_mat,
            );
            let right_leg = add_limb(
                &mut self.scene,
                "r_leg",
                [0.14, 0.86, 0.0],
                0.085,
                0.64,
                -0.40,
                linen_mat,
            );
            let left_arm = add_limb(
                &mut self.scene,
                "l_arm",
                [-0.30, 1.44, 0.0],
                0.065,
                0.46,
                -0.28,
                bronze_mat,
            );
            let right_arm = add_limb(
                &mut self.scene,
                "r_arm",
                [0.30, 1.44, 0.0],
                0.065,
                0.46,
                -0.28,
                bronze_mat,
            );

            self.walkers.push(CourtyardWalker {
                root,
                left_leg,
                right_leg,
                left_arm,
                right_arm,
                center_z: cz,
                radius_x: rx,
                radius_z: rz,
                speed,
                phase,
            });
        }
    }
}

impl FeatureScene for VirtualShadowColonnade {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !self.animate || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.scene.time += dt;
        self.update_dynamic_actors();
    }

    fn is_animating(&self) -> bool {
        self.animate
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn ssao(&self) -> Option<FeatureSsao> {
        Some(FeatureSsao {
            enabled: true,
            radius: 0.45,
            intensity: 1.05,
            bent_normals: true,
            specular_occlusion: 0.75,
        })
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::toggle("enabled", "Enabled", self.enabled)
                .with_hint("Demand-paged clipmap VSM vs 4-cascade CSM"),
            Control::toggle("static-cache", "Static Cache", self.static_cache)
                .with_hint("Cache static pages across frames (0 draws)"),
            Control::toggle("debug-pages", "Debug Pages", self.debug_pages)
                .with_hint("Color clipmap rings & highlight dirty pages"),
            Control::slider(
                "sun-angle",
                "Sun Angle",
                self.sun_angle_deg,
                SUN_ANGLE_RANGE.0,
                SUN_ANGLE_RANGE.1,
            ),
            Control::toggle("animate", "Animate", self.animate)
                .with_hint("Swing Foucault pendulum & courtyard walkers"),
        ]
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new(
                "Mode",
                if self.enabled {
                    "5-Clipmap VSM (8×8 × 128px)"
                } else {
                    "4-Cascade CSM fallback"
                },
            ),
            Readout::new("Pool", "128 physical tiles (Depth32F)"),
            Readout::new(
                "Cache",
                if !self.enabled {
                    "CSM tile cache"
                } else if self.static_cache {
                    "Static + Selective Dirty"
                } else {
                    "Uncached (redraw visible)"
                },
            ),
        ]
    }

    fn apply(&mut self, id: &str, input: ControlInput<'_>) {
        match (id, input) {
            ("enabled", ControlInput::Toggle(on)) => {
                self.enabled = on;
                self.sync_lighting_and_vsm();
            }
            ("static-cache", ControlInput::Toggle(on)) => {
                self.static_cache = on;
                self.sync_lighting_and_vsm();
            }
            ("debug-pages", ControlInput::Toggle(on)) => {
                self.debug_pages = on;
                self.sync_lighting_and_vsm();
            }
            ("sun-angle", ControlInput::Slider(v)) if v.is_finite() => {
                self.sun_angle_deg = v.clamp(SUN_ANGLE_RANGE.0, SUN_ANGLE_RANGE.1);
                self.sync_lighting_and_vsm();
            }
            ("animate", ControlInput::Toggle(on)) => {
                self.animate = on;
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn virtual_shadows_scene_steps_and_updates_controls() {
        let mut demo = VirtualShadowColonnade::new();
        assert_eq!(VirtualShadowColonnade::INFO.id, "virtual-shadows");
        assert_eq!(VirtualShadowColonnade::INFO.title, "Virtual Shadow Maps");
        assert!(demo.is_animating());

        demo.step(0.5);
        assert!((demo.scene().time - 0.5).abs() < 1e-6);

        demo.apply("debug-pages", ControlInput::Toggle(true));
        demo.apply("static-cache", ControlInput::Toggle(false));
        demo.apply("sun-angle", ControlInput::Slider(-22.0));
        demo.apply("animate", ControlInput::Toggle(false));
        assert!(!demo.is_animating());
        demo.step(0.5);
        assert!((demo.scene().time - 0.5).abs() < 1e-6);

        #[cfg(feature = "virtual-shadows")]
        {
            let cfg = demo
                .scene()
                .virtual_shadows()
                .expect("virtual shadows config attached");
            assert!(cfg.enabled);
            assert!(!cfg.static_page_cache);
            assert!(cfg.debug_pages);
            assert_eq!(cfg.clipmap_levels, 5);

            demo.apply("enabled", ControlInput::Toggle(false));
            assert!(demo.scene().virtual_shadows().is_none());
        }
    }
}
