//! Feature scene `froxel-fog`: flooded Victorian stone conservatory and vaulted hall filled with
//! `160 × 90 × 64` 3D froxel volumetric fog (`--features volumetric-fog`) — showcasing golden
//! sunbeams carved by CSM shadows through high clerestory windows, warm amber and cool cyan local
//! point/spot lamps, and drifting low-lying [`relic_core::FogVolume`] mist banks.

use std::f32::consts::TAU;

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, AtmosphereConfig, BoxGeometry, CylinderGeometry, DirectionalLight,
    HemisphereLight, Mesh, NodeId, PhysicalMaterial, PointLight, Scene, SphereGeometry, SpotLight,
    StandardMaterial, Texture2D, TextureFilter, TextureId, TextureWrap, TorusGeometry, Water,
    WaterSurface,
};
#[cfg(feature = "volumetric-fog")]
use relic_core::{FogVolume, VolumetricFogConfig};

use super::{
    AntiAliasing, Control, ControlInput, FeatureInfo, FeatureScene, FeatureToneMapping, Readout,
};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x070a10;

const DENSITY_RANGE: (f32, f32) = (0.0, 0.12);
const ANISOTROPY_RANGE: (f32, f32) = (-0.50, 0.90);
const TEMPORAL_RANGE: (f32, f32) = (0.0, 0.95);
const LIGHT_SCATTER_RANGE: (f32, f32) = (0.0, 3.0);

const DEFAULT_DENSITY: f32 = 0.032;
const DEFAULT_ANISOTROPY: f32 = 0.62;
const DEFAULT_TEMPORAL_BLEND: f32 = 0.88;
const DEFAULT_LIGHT_SCATTER: f32 = 1.35;

/// Interior room AABB clipping froxel density flush inside the clerestory windows and vaulted
/// ceiling so sunbeams originate cleanly at the window bays without exterior haze bleed.
#[cfg(feature = "volumetric-fog")]
const HALL_BOUNDS_MIN: [f32; 3] = [-5.35, 0.02, -8.20];
#[cfg(feature = "volumetric-fog")]
const HALL_BOUNDS_MAX: [f32; 3] = [5.55, 6.20, 5.40];

/// Builds a deterministic `256 × 256` weathered ashlar limestone or wet dark-basalt flagstone
/// `(albedo, tangent_normal)` texture pair.
fn build_masonry_textures(seed: u32, wet_basalt: bool) -> (Texture2D, Texture2D) {
    const N: usize = 256;
    let mut albedo = vec![0_u8; N * N * 4];
    let mut normal = vec![0_u8; N * N * 4];
    let mut height = vec![0.5_f32; N * N];

    let hash2 = |x: i32, y: i32, s: u32| -> f32 {
        let mut h = (x.wrapping_mul(374_761_393) as u32)
            ^ (y.wrapping_mul(668_265_263) as u32)
            ^ s.wrapping_mul(2_246_822_519);
        h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
        ((h ^ (h >> 16)) & 0x00ff_ffff) as f32 * (1.0 / 16_777_216.0)
    };

    let rows = if wet_basalt { 6.0_f32 } else { 8.0_f32 };
    let cols = 4.0_f32;

    for py in 0..N {
        let v = py as f32 / N as f32;
        let row_f = v * rows;
        let row_i = row_f.floor() as i32;
        let row_local = row_f.fract();

        for px in 0..N {
            let u = px as f32 / N as f32;
            let stagger = if (row_i & 1) != 0 { 0.5 } else { 0.0 };
            let col_f = u * cols + stagger;
            let col_i = col_f.floor() as i32;
            let col_local = col_f.fract();

            let mortar_y = (row_local.min(1.0 - row_local) * rows) < 0.058;
            let mortar_x = (col_local.min(1.0 - col_local) * cols) < 0.052;
            let is_mortar = mortar_x || mortar_y;

            let block_tone = hash2(col_i, row_i, seed);
            let coarse = hash2(px as i32 / 4, py as i32 / 4, seed.wrapping_add(23));
            let fine = hash2(px as i32, py as i32, seed.wrapping_add(97));
            let moss = ((u * TAU * 2.0).sin() * (v * TAU * 1.5).cos()).max(0.0) * 0.08;

            let h = if is_mortar {
                0.14 + 0.10 * fine
            } else {
                (0.54 + 0.22 * block_tone + 0.14 * coarse + 0.08 * fine).clamp(0.0, 1.0)
            };
            height[py * N + px] = h;

            let (br, bg, bb) = if wet_basalt {
                (0.20, 0.22 + moss * 0.45, 0.23)
            } else {
                (0.42, 0.38 + moss * 0.20, 0.32)
            };
            let shade = if is_mortar {
                0.40 + 0.14 * fine
            } else {
                0.76 + 0.26 * block_tone + 0.12 * coarse + 0.06 * fine
            };
            let idx = (py * N + px) * 4;
            albedo[idx] = ((br * shade).clamp(0.0, 1.0) * 255.0) as u8;
            albedo[idx + 1] = ((bg * shade).clamp(0.0, 1.0) * 255.0) as u8;
            albedo[idx + 2] = ((bb * shade).clamp(0.0, 1.0) * 255.0) as u8;
            albedo[idx + 3] = 255;
        }
    }

    for py in 0..N {
        let ym = (py + N - 1) % N;
        let yp = (py + 1) % N;
        for px in 0..N {
            let xm = (px + N - 1) % N;
            let xp = (px + 1) % N;
            let dx = (height[py * N + xp] - height[py * N + xm]) * 2.4;
            let dy = (height[yp * N + px] - height[ym * N + px]) * 2.4;
            let n = Vec3::new(-dx, -dy, 1.0).normalize();
            let idx = (py * N + px) * 4;
            normal[idx] = ((n.x * 0.5 + 0.5) * 255.0) as u8;
            normal[idx + 1] = ((n.y * 0.5 + 0.5) * 255.0) as u8;
            normal[idx + 2] = ((n.z * 0.5 + 0.5) * 255.0) as u8;
            normal[idx + 3] = 255;
        }
    }

    let make = |pixels| {
        Texture2D::from_rgba8(N as u32, N as u32, pixels)
            .with_wrap(TextureWrap::Repeat)
            .with_filter(TextureFilter::Linear)
    };
    (make(albedo), make(normal))
}

/// Vaulted stone hall & flooded conservatory showcase for `160 × 90 × 64` 3D froxel volumetric
/// fog, local point/spot scattering, and drifting world-space [`FogVolume`] mist banks.
#[derive(Clone, Debug)]
pub struct FroxelFogHall {
    scene: Scene,
    density: f32,
    anisotropy: f32,
    temporal_blend: f32,
    light_scatter: f32,
    local_volumes: bool,
    animate: bool,
    armillary_rings: [Option<NodeId>; 2],
}

impl Default for FroxelFogHall {
    fn default() -> Self {
        Self::new()
    }
}

impl FroxelFogHall {
    /// Registry description of this scene (`category: Atmosphere / Lighting`).
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "froxel-fog",
        title: "Volumetric Fog",
        summary: "Frustum-aligned 160x90x64 3D froxel volumetric fog inside a flooded stone \
                  conservatory: golden sunbeams carved by CSM shadows through high clerestory \
                  windows, warm amber and cool cyan local lamps, and drifting low-lying FogVolume \
                  mist banks.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 2.05, -1.9),
            yaw: 0.22,
            pitch: 0.08,
            distance: 10.4,
            fov_y: 0.72,
        },
    };

    /// Builds the vaulted stone conservatory, lighting, and volumetric fog configuration.
    #[must_use]
    pub fn new() -> Self {
        let mut demo = Self {
            scene: Scene::new(),
            density: DEFAULT_DENSITY,
            anisotropy: DEFAULT_ANISOTROPY,
            temporal_blend: DEFAULT_TEMPORAL_BLEND,
            light_scatter: DEFAULT_LIGHT_SCATTER,
            local_volumes: true,
            animate: true,
            armillary_rings: [None; 2],
        };
        demo.build_scene();
        demo
    }

    fn sync_volumetric_fog(&mut self) {
        #[cfg(feature = "volumetric-fog")]
        {
            let cfg = VolumetricFogConfig::new()
                .with_enabled(true)
                .with_density(self.density)
                .with_albedo_hex(0xe8eef8)
                .with_anisotropy(self.anisotropy)
                .with_height_falloff(0.24)
                .with_base_height(0.35)
                .with_max_distance(36.0)
                .with_temporal_blend(self.temporal_blend)
                .with_ambient_scatter(0.28)
                .with_light_scatter(self.light_scatter)
                .with_sun_scatter(1.15)
                .with_bounds(HALL_BOUNDS_MIN, HALL_BOUNDS_MAX);
            self.scene.set_volumetric_fog(Some(cfg));

            self.scene.clear_fog_volumes();
            if self.local_volumes {
                let t = self.scene.time;
                // Low-lying cool mist banks drifting gently across the sunken conservatory pool.
                let drift_a = (t * 0.62).sin() * 1.45;
                let drift_b = (t * 0.50 + 1.9).cos() * 1.35;
                let drift_c = (t * 0.72 + 3.6).sin() * 1.15;

                self.scene.add_fog_volume(
                    FogVolume::box_volume(
                        Vec3::new(-0.35 + drift_a * 0.45, 0.46, -3.3 + drift_a * 0.75),
                        Vec3::new(2.65, 0.52, 2.15),
                    )
                    .with_density(0.18)
                    .with_albedo_hex(0xc8ecff)
                    .with_edge_falloff(0.75),
                );
                self.scene.add_fog_volume(
                    FogVolume::box_volume(
                        Vec3::new(0.45 + drift_b * 0.45, 0.42, 0.55 + drift_b * 0.65),
                        Vec3::new(2.50, 0.48, 2.05),
                    )
                    .with_density(0.16)
                    .with_albedo_hex(0xdceeff)
                    .with_edge_falloff(0.76),
                );

                // Glowing cyan pool-vent mist spheres catching the sunken lamps without clipping.
                self.scene.add_fog_volume(
                    FogVolume::sphere(
                        Vec3::new(-1.95 + drift_c * 0.45, 0.78, -3.25 + drift_a * 0.35),
                        1.45,
                    )
                    .with_density(0.20)
                    .with_albedo_hex(0x66ecff)
                    .with_edge_falloff(0.82)
                    .with_emission_hex(0x14b8f0, 0.08),
                );
                self.scene.add_fog_volume(
                    FogVolume::sphere(
                        Vec3::new(1.95 - drift_a * 0.42, 0.76, -1.25 - drift_b * 0.35),
                        1.40,
                    )
                    .with_density(0.19)
                    .with_albedo_hex(0x6ef0ff)
                    .with_edge_falloff(0.82)
                    .with_emission_hex(0x16c0f5, 0.07),
                );

                // Warm amber lantern haze pockets along the shadowed right arcade.
                self.scene.add_fog_volume(
                    FogVolume::sphere(Vec3::new(3.75, 2.15 + 0.18 * (t * 0.6).sin(), -4.50), 1.95)
                        .with_density(0.22)
                        .with_albedo_hex(0xffcfa0)
                        .with_edge_falloff(0.78),
                );
                self.scene.add_fog_volume(
                    FogVolume::sphere(Vec3::new(3.75, 2.10 + 0.18 * (t * 0.6).cos(), 0.70), 1.90)
                        .with_density(0.22)
                        .with_albedo_hex(0xffcfa0)
                        .with_edge_falloff(0.78),
                );
            }
        }
    }

    fn sync_animated_lamps(&mut self) {
        let t = self.scene.time;
        let pulse_a = 1.0 + 0.08 * (t * 1.9).sin();
        let pulse_b = 1.0 + 0.08 * (t * 2.3 + 1.4).sin();
        if let Some(spot0) = self.scene.spot_lights_mut().get_mut(0) {
            spot0.intensity = 32.0 * pulse_a;
        }
        if let Some(spot1) = self.scene.spot_lights_mut().get_mut(1) {
            spot1.intensity = 30.0 * pulse_b;
        }
        if let Some(pt0) = self.scene.point_lights_mut().get_mut(0) {
            pt0.intensity = 2.6 * pulse_b;
        }
        if let Some(pt1) = self.scene.point_lights_mut().get_mut(1) {
            pt1.intensity = 2.4 * pulse_a;
        }
        if let Some(ring0) = self.armillary_rings[0]
            && let Some(mut node) = self.scene.node_mut_by_id(ring0)
        {
            node.set_rotation(
                Quat::from_rotation_y(t * 0.35)
                    * Quat::from_rotation_x(0.62)
                    * Quat::from_rotation_z(0.34),
            );
        }
        if let Some(ring1) = self.armillary_rings[1]
            && let Some(mut node) = self.scene.node_mut_by_id(ring1)
        {
            node.set_rotation(
                Quat::from_rotation_y(0.92 - t * 0.48) * Quat::from_rotation_x(-0.46),
            );
        }
    }

    fn build_scene(&mut self) {
        let (stone_alb, stone_nrm) = build_masonry_textures(0x7412_a903, false);
        let (basalt_alb, basalt_nrm) = build_masonry_textures(0x19c4_5521, true);

        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_atmosphere(AtmosphereConfig::golden_hour())
            .with_ambient_light(AmbientLight::new(0x1a2434, 0.15))
            .with_hemisphere_light(HemisphereLight::new(0x4b6a94, 0x241c15, 0.24));
        scene.environment_intensity = 0.22;
        scene.studio_fill_intensity = 0.06;

        let wall_tex: TextureId = scene.add_texture(stone_alb);
        let wall_nrm: TextureId = scene.add_texture(stone_nrm);
        let floor_tex: TextureId = scene.add_texture(basalt_alb);
        let floor_nrm: TextureId = scene.add_texture(basalt_nrm);

        let limestone_wall = StandardMaterial::default()
            .with_color_hex(0xd6cab6)
            .with_map(wall_tex)
            .with_normal_map(wall_nrm)
            .with_normal_scale(0.88)
            .with_uv_scale(2.2, 2.2)
            .with_roughness(0.87)
            .with_metallic(0.02);

        let limestone_pier = StandardMaterial::default()
            .with_color_hex(0xcabca6)
            .with_map(wall_tex)
            .with_normal_map(wall_nrm)
            .with_normal_scale(0.92)
            .with_uv_scale(1.1, 3.0)
            .with_roughness(0.85)
            .with_metallic(0.02);

        let wet_basalt = StandardMaterial::default()
            .with_color_hex(0x8b959c)
            .with_map(floor_tex)
            .with_normal_map(floor_nrm)
            .with_normal_scale(0.95)
            .with_uv_scale(3.5, 4.5)
            .with_roughness(0.32)
            .with_metallic(0.06);

        let wrought_iron = StandardMaterial::from_hex(0x23272d)
            .with_metallic(0.82)
            .with_roughness(0.38);

        let patinated_bronze = StandardMaterial::from_hex(0xb0864e)
            .with_metallic(0.88)
            .with_roughness(0.28);

        let amber_glass = StandardMaterial::from_hex(0xffa446).with_emissive(3.8);
        let cyan_glass = StandardMaterial::from_hex(0x38e2ff).with_emissive(3.4);
        let dome_glass = PhysicalMaterial::refractive_glass(0xd8f4ff, 1.50, 0.06);

        // Low golden-hour directional sun shining from the left (-X) through the three high
        // clerestory window bays, casting sharp CSM-occluded sunbeams diagonally across the hall.
        let sun_dir = Vec3::new(-0.78, 0.49, -0.39).normalize();
        scene.directional_light = DirectionalLight::new(sun_dir, 5.4)
            .with_color_hex(0xffcb80)
            .with_csm(3, 38.0)
            .with_cast_shadow(true);

        // Warm amber spotlights & point fill lanterns mounted on the shadowed right arcade piers.
        for &(lz, target_x, intensity) in &[(-4.50_f32, 2.8_f32, 28.0_f32), (0.70, 2.9, 26.0)] {
            scene.add_spot_light(
                SpotLight::look_at(
                    Vec3::new(4.25, 3.62, lz),
                    Vec3::new(target_x, 0.25, lz - 0.15),
                    0xff9636,
                    intensity,
                    11.5,
                    0.66,
                )
                .with_angles(0.26, 0.66)
                .with_cast_shadow(true),
            );
        }

        // Cool cyan conservatory lamps beside the sunken botanical water basin + gentle amber
        // lantern omni glow.
        scene.add_point_light(PointLight::new(
            Vec3::new(-2.15, 0.92, -3.35),
            0x26dcff,
            2.6,
            6.2,
        ));
        scene.add_point_light(PointLight::new(
            Vec3::new(2.10, 0.92, -1.20),
            0x2ae0ff,
            2.4,
            6.2,
        ));
        scene.add_point_light(PointLight::new(
            Vec3::new(4.25, 3.50, -4.50),
            0xff9a3c,
            5.0,
            5.6,
        ));
        scene.add_point_light(PointLight::new(
            Vec3::new(4.25, 3.50, 0.70),
            0xff9a3c,
            4.8,
            5.6,
        ));

        // Sunken conservatory basin bed + calm reflective water surface + raised wet-basalt decks.
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(14.0, 0.24, 16.4), wet_basalt).with_xyz(0.0, -0.12, -1.5),
        );
        scene.add_water(
            Water::new(5.4, 11.8)
                .with_surface(
                    WaterSurface::lake()
                        .with_colors_hex(0x133642, 0x091922)
                        .with_roughness(0.08),
                )
                .with_position(Vec3::new(0.0, 0.16, -2.1)),
        );
        // Left, right, back, and front raised stone walkways framing the flooded basin.
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(3.2, 0.36, 15.6), wet_basalt).with_xyz(-4.3, 0.18, -1.5),
        );
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(3.2, 0.36, 15.6), wet_basalt).with_xyz(4.3, 0.18, -1.5),
        );
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(5.6, 0.36, 2.8), wet_basalt).with_xyz(0.0, 0.18, -7.8),
        );
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(5.6, 0.36, 3.0), wet_basalt).with_xyz(0.0, 0.18, 4.9),
        );

        // Left clerestory wall (x = -5.65) with three tall mullioned arched windows.
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.90, 1.55, 15.6), limestone_wall)
                .with_xyz(-5.65, 0.775, -1.5),
        );
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(1.05, 1.50, 15.8), limestone_wall)
                .with_xyz(-5.65, 5.75, -1.5),
        );
        for &pz in &[-7.2_f32, -3.4, 0.4, 4.2] {
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(1.05, 3.55, 1.45), limestone_pier)
                    .with_xyz(-5.65, 3.30, pz),
            );
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(1.26, 0.24, 1.68), limestone_pier)
                    .with_xyz(-5.65, 4.92, pz),
            );
        }
        // Slender iron window mullions & arched stone haunches carving finer sub-shafts inside
        // each clerestory window bay.
        for &wz in &[-5.3_f32, -1.5, 2.3] {
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.22, 3.40, 0.16), wrought_iron)
                    .with_xyz(-5.58, 3.25, wz),
            );
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.20, 0.14, 2.35), wrought_iron)
                    .with_xyz(-5.58, 3.35, wz),
            );
            for &side in &[-1.0_f32, 1.0_f32] {
                scene.add_mesh(
                    Mesh::new(BoxGeometry::new(1.05, 0.68, 0.62), limestone_pier)
                        .with_xyz(-5.65, 4.86, wz + side * 0.90)
                        .with_rotation(Quat::from_rotation_x(side * 0.40)),
                );
            }
        }

        // Back apse wall (z = -8.55), right shadowed enclosure wall (x = 5.85), and vaulted roof.
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(13.2, 6.8, 0.95), limestone_wall).with_xyz(0.1, 3.4, -8.55),
        );
        for &px in &[-2.8_f32, 2.8] {
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.92, 6.3, 0.72), limestone_pier)
                    .with_xyz(px, 3.15, -7.95),
            );
        }
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.95, 6.8, 15.8), limestone_wall).with_xyz(5.85, 3.4, -1.5),
        );
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(13.2, 0.65, 16.2), limestone_wall).with_xyz(0.1, 6.55, -1.5),
        );
        for &rz in &[-6.2_f32, -3.4, -0.6, 2.2, 4.8] {
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(11.6, 0.46, 0.52), limestone_pier)
                    .with_xyz(0.1, 6.05, rz),
            );
        }

        // Right arcade freestanding fluted columns + wrought-iron amber wall lanterns.
        for &cz in &[-6.1_f32, -2.7, 0.7, 4.1] {
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.90, 0.30, 0.90), limestone_pier)
                    .with_xyz(3.85, 0.51, cz),
            );
            scene.add_mesh(
                Mesh::new(CylinderGeometry::uniform(0.32, 5.10, 20), limestone_pier)
                    .with_xyz(3.85, 3.21, cz),
            );
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.88, 0.26, 0.88), limestone_pier)
                    .with_xyz(3.85, 5.86, cz),
            );
        }
        for &lz in &[-4.50_f32, 0.70] {
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(1.15, 0.10, 0.10), wrought_iron)
                    .with_xyz(4.82, 3.82, lz),
            );
            scene.add_mesh(
                Mesh::new(CylinderGeometry::uniform(0.22, 0.12, 16), wrought_iron)
                    .with_xyz(4.25, 3.74, lz),
            );
            scene.add_mesh(
                Mesh::new(SphereGeometry::new(0.16, 20), amber_glass).with_xyz(4.25, 3.56, lz),
            );
        }

        // Sunken pool cyan bollard lanterns at the basin corners.
        for &(bx, bz) in &[(-2.15_f32, -3.35_f32), (2.10, -1.20)] {
            scene.add_mesh(
                Mesh::new(CylinderGeometry::uniform(0.16, 0.62, 16), wrought_iron)
                    .with_xyz(bx, 0.48, bz),
            );
            scene.add_mesh(
                Mesh::new(SphereGeometry::new(0.15, 20), cyan_glass).with_xyz(bx, 0.90, bz),
            );
        }

        // Central conservatory island plinth + bronze armillary & refractive glass cloche standing
        // directly in the middle golden sunbeam.
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(1.85, 0.34, 1.85), wet_basalt).with_xyz(0.0, 0.22, -2.0),
        );
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(1.22, 0.96, 1.22), limestone_pier).with_xyz(0.0, 0.87, -2.0),
        );
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(1.42, 0.16, 1.42), wet_basalt).with_xyz(0.0, 1.43, -2.0),
        );
        scene.add_mesh(
            Mesh::new(SphereGeometry::new(0.32, 28), patinated_bronze).with_xyz(0.0, 2.02, -2.0),
        );
        let ring0 = scene.add_mesh(
            Mesh::new(TorusGeometry::new(0.56, 0.035, 16, 48), patinated_bronze)
                .with_xyz(0.0, 2.02, -2.0)
                .with_rotation(Quat::from_rotation_x(0.62) * Quat::from_rotation_z(0.34)),
        );
        let ring1 = scene.add_mesh(
            Mesh::new(TorusGeometry::new(0.45, 0.028, 16, 48), patinated_bronze)
                .with_xyz(0.0, 2.02, -2.0)
                .with_rotation(Quat::from_rotation_y(0.92) * Quat::from_rotation_x(-0.46)),
        );
        self.armillary_rings = [Some(ring0), Some(ring1)];
        scene.add_mesh(
            Mesh::new(SphereGeometry::new(0.74, 32), dome_glass)
                .with_xyz(0.0, 2.02, -2.0)
                .with_cast_shadow(false),
        );

        self.scene = scene;
        self.sync_animated_lamps();
        self.sync_volumetric_fog();
    }
}

impl FeatureScene for FroxelFogHall {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !self.animate || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.scene.time += dt;
        self.sync_animated_lamps();
        self.sync_volumetric_fog();
    }

    fn is_animating(&self) -> bool {
        self.animate
    }

    fn anti_aliasing(&self) -> Option<AntiAliasing> {
        Some(AntiAliasing::Taa)
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::slider(
                "density",
                "Density",
                self.density,
                DENSITY_RANGE.0,
                DENSITY_RANGE.1,
            ),
            Control::slider(
                "anisotropy",
                "Anisotropy",
                self.anisotropy,
                ANISOTROPY_RANGE.0,
                ANISOTROPY_RANGE.1,
            ),
            Control::slider(
                "temporal-blend",
                "Temporal Blend",
                self.temporal_blend,
                TEMPORAL_RANGE.0,
                TEMPORAL_RANGE.1,
            ),
            Control::slider(
                "light-scatter",
                "Light Scatter",
                self.light_scatter,
                LIGHT_SCATTER_RANGE.0,
                LIGHT_SCATTER_RANGE.1,
            ),
            Control::toggle("local-volumes", "Local Volumes", self.local_volumes)
                .with_hint("Drifting world-space FogVolume mist banks over the flooded basin"),
            Control::toggle("animate", "Animate", self.animate)
                .with_hint("Gentle convection drift of mist banks and lantern flicker"),
        ]
    }

    fn readouts(&self) -> Vec<Readout> {
        let vol_count = if self.local_volumes { 6 } else { 0 };
        vec![
            Readout::new("Froxel grid", "160 × 90 × 64"),
            Readout::new("Fog volumes", format!("{vol_count} active")),
        ]
    }

    fn apply(&mut self, id: &str, input: ControlInput<'_>) {
        match (id, input) {
            ("density", ControlInput::Slider(v)) if v.is_finite() => {
                self.density = v.clamp(DENSITY_RANGE.0, DENSITY_RANGE.1);
                self.sync_volumetric_fog();
            }
            ("anisotropy", ControlInput::Slider(v)) if v.is_finite() => {
                self.anisotropy = v.clamp(ANISOTROPY_RANGE.0, ANISOTROPY_RANGE.1);
                self.sync_volumetric_fog();
            }
            ("temporal-blend", ControlInput::Slider(v)) if v.is_finite() => {
                self.temporal_blend = v.clamp(TEMPORAL_RANGE.0, TEMPORAL_RANGE.1);
                self.sync_volumetric_fog();
            }
            ("light-scatter", ControlInput::Slider(v)) if v.is_finite() => {
                self.light_scatter = v.clamp(LIGHT_SCATTER_RANGE.0, LIGHT_SCATTER_RANGE.1);
                self.sync_volumetric_fog();
            }
            ("local-volumes", ControlInput::Toggle(on)) => {
                self.local_volumes = on;
                self.sync_volumetric_fog();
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
    fn froxel_fog_hall_steps_and_updates_live_controls() {
        let mut demo = FroxelFogHall::new();
        assert_eq!(FroxelFogHall::INFO.id, "froxel-fog");
        assert_eq!(FroxelFogHall::INFO.title, "Volumetric Fog");
        assert!(demo.is_animating());
        demo.step(0.5);
        assert!((demo.scene().time - 0.5).abs() < 1e-6);

        demo.apply("density", ControlInput::Slider(0.06));
        demo.apply("anisotropy", ControlInput::Slider(0.75));
        demo.apply("temporal-blend", ControlInput::Slider(0.92));
        demo.apply("light-scatter", ControlInput::Slider(2.10));
        demo.apply("local-volumes", ControlInput::Toggle(false));
        demo.apply("animate", ControlInput::Toggle(false));
        assert!(!demo.is_animating());

        #[cfg(feature = "volumetric-fog")]
        {
            let cfg = demo
                .scene()
                .volumetric_fog()
                .expect("volumetric fog configured");
            assert!((cfg.density - 0.06).abs() < 1e-5);
            assert!((cfg.anisotropy - 0.75).abs() < 1e-5);
            assert!((cfg.temporal_blend - 0.92).abs() < 1e-5);
            assert!((cfg.light_scatter - 2.10).abs() < 1e-5);
            assert!(demo.scene().fog_volumes().is_empty());

            demo.apply("local-volumes", ControlInput::Toggle(true));
            assert_eq!(demo.scene().fog_volumes().len(), 6);
        }
    }
}
