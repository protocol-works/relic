//! Feature scene `cloud-godrays`: *Cloud-Shadowed God-Ray Sanctuary* — a golden-hour ruined
//! sandstone colonnade and terraced canyon overlook where a `512 × 512` `R16Float` procedural
//! volumetric cloud shadow map couples into `200 × 112 × 80` 3D froxel volumetric fog sampled with
//! Spatiotemporal Blue-Noise (STBN), carving sweeping crepuscular god-ray shafts through
//! drifting canyon mist (`--features "volumetric-clouds volumetric-fog"`).

use std::f32::consts::TAU;

#[cfg(feature = "volumetric-clouds")]
use relic_core::VolumetricCloudConfig;
use relic_core::glam::{Quat, Vec2, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, AtmosphereConfig, BoxGeometry, CylinderGeometry, DirectionalLight,
    HemisphereLight, Mesh, PointLight, Scene, SphereGeometry, StandardMaterial, Texture2D,
    TextureFilter, TextureWrap, Transform, Water, WaterSurface, WaveLayer,
};
#[cfg(feature = "volumetric-fog")]
use relic_core::{FogVolume, VolumetricFogConfig};

use super::{
    AntiAliasing, Control, ControlInput, FeatureInfo, FeatureScene, FeatureToneMapping, Readout,
};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x161210;
const TEX_SIDE: usize = 256;

const COVERAGE_RANGE: (f32, f32) = (0.20, 0.85);
const SHADOW_RANGE: (f32, f32) = (0.0, 1.0);
const FOG_DENSITY_RANGE: (f32, f32) = (0.004, 0.055);
const WIND_SPEED_RANGE: (f32, f32) = (0.0, 48.0);
const ANISOTROPY_RANGE: (f32, f32) = (0.10, 0.85);

const DEFAULT_COVERAGE: f32 = 0.64;
const DEFAULT_SHADOW_STRENGTH: f32 = 0.96;
const DEFAULT_FOG_DENSITY: f32 = 0.026;
const DEFAULT_WIND_SPEED: f32 = 20.0;
const DEFAULT_ANISOTROPY: f32 = 0.62;

fn value_noise(x: f32, y: f32, period: i32, seed: i32) -> f32 {
    let (ix, iy) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - x.floor(), y - y.floor());
    let corner = |dx: i32, dy: i32| {
        hash(
            (ix + dx).rem_euclid(period) + (iy + dy).rem_euclid(period) * period,
            seed,
        )
    };
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let top = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * sx;
    let bot = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * sx;
    top + (bot - top) * sy
}

fn fbm2(px: usize, py: usize, base_cells: i32, octaves: u32, seed: i32) -> f32 {
    let (mut sum, mut weight, mut norm) = (0.0_f32, 1.0_f32, 0.0_f32);
    for oct in 0..octaves {
        let cells = base_cells << oct;
        let scale = cells as f32 / TEX_SIDE as f32;
        sum += value_noise(
            px as f32 * scale,
            py as f32 * scale,
            cells,
            seed + oct as i32,
        ) * weight;
        norm += weight;
        weight *= 0.5;
    }
    sum / norm.max(1e-6)
}

fn finish_texture_pair(
    albedo: Vec<u8>,
    height: &[f32],
    normal_strength: f32,
) -> (Texture2D, Texture2D) {
    let n = TEX_SIDE;
    let mut normal = vec![0_u8; n * n * 4];
    for y in 0..n {
        let (ym, yp) = ((y + n - 1) % n, (y + 1) % n);
        for x in 0..n {
            let (xm, xp) = ((x + n - 1) % n, (x + 1) % n);
            let dx = (height[y * n + xp] - height[y * n + xm]) * normal_strength;
            let dy = (height[yp * n + x] - height[ym * n + x]) * normal_strength;
            let v = Vec3::new(-dx, -dy, 1.0).normalize();
            let i = (y * n + x) * 4;
            normal[i] = ((v.x * 0.5 + 0.5) * 255.0).round() as u8;
            normal[i + 1] = ((v.y * 0.5 + 0.5) * 255.0).round() as u8;
            normal[i + 2] = ((v.z * 0.5 + 0.5) * 255.0).round() as u8;
            normal[i + 3] = 255;
        }
    }
    let wrap = |tex: Texture2D| {
        tex.with_wrap(TextureWrap::Repeat)
            .with_filter(TextureFilter::Linear)
            .with_anisotropy(8)
    };
    (
        wrap(Texture2D::from_rgba8(n as u32, n as u32, albedo)),
        wrap(Texture2D::from_linear_rgba8(n as u32, n as u32, normal)),
    )
}

/// Stratified golden-ochre desert sandstone masonry `(albedo, normal)` for ruined columns,
/// entablatures, and dark canyon cliffs.
fn build_sandstone_textures() -> (Texture2D, Texture2D) {
    let mut albedo = vec![0_u8; TEX_SIDE * TEX_SIDE * 4];
    let mut height = vec![0.5_f32; TEX_SIDE * TEX_SIDE];
    let (rows, cols) = (8_usize, 4_usize);
    let (row_h, col_w) = (TEX_SIDE / rows, TEX_SIDE / cols);

    for y in 0..TEX_SIDE {
        let (row, ly) = (y / row_h, y % row_h);
        let stagger = if (row & 1) == 1 { col_w / 2 } else { 0 };
        let band = ((y as f32 / TEX_SIDE as f32) * TAU * 3.0).sin() * 0.5 + 0.5;
        for x in 0..TEX_SIDE {
            let sx = (x + stagger) % TEX_SIDE;
            let (col, lx) = (sx / col_w, sx % col_w);
            let mortar = ly < 2 || lx < 2;
            let erosion = fbm2(x, y, 8, 3, 29);
            let grit = fbm2(x, y, 32, 2, 61);
            let block_tone = hash((row * cols + col) as i32, 97);

            height[y * TEX_SIDE + x] = if mortar {
                0.15 + grit * 0.08
            } else {
                (0.54 + erosion * 0.24 + grit * 0.14 + block_tone * 0.10).clamp(0.0, 1.0)
            };
            let shade = if mortar {
                0.42 + grit * 0.08
            } else {
                0.72 + block_tone * 0.20 + (erosion - 0.5) * 0.18 + (grit - 0.5) * 0.10
            };
            let idx = (y * TEX_SIDE + x) * 4;
            albedo[idx] = ((168.0 + band * 24.0) * shade).clamp(0.0, 255.0) as u8;
            albedo[idx + 1] = ((128.0 + band * 14.0) * shade).clamp(0.0, 255.0) as u8;
            albedo[idx + 2] = ((92.0 + band * 8.0) * shade).clamp(0.0, 255.0) as u8;
            albedo[idx + 3] = 255;
        }
    }
    finish_texture_pair(albedo, &height, 3.8)
}

/// Weathered dark basalt & slate sanctuary flagstones `(albedo, normal)`.
fn build_flagstone_textures() -> (Texture2D, Texture2D) {
    let mut albedo = vec![0_u8; TEX_SIDE * TEX_SIDE * 4];
    let mut height = vec![0.5_f32; TEX_SIDE * TEX_SIDE];
    let (rows, cols) = (4_usize, 4_usize);
    let (row_h, col_w) = (TEX_SIDE / rows, TEX_SIDE / cols);

    for y in 0..TEX_SIDE {
        let (row, ly) = (y / row_h, y % row_h);
        let stagger = if (row & 1) == 1 { col_w / 3 } else { 0 };
        for x in 0..TEX_SIDE {
            let sx = (x + stagger) % TEX_SIDE;
            let (col, lx) = (sx / col_w, sx % col_w);
            let seam = ly < 3 || lx < 3;
            let broad = fbm2(x, y, 6, 3, 149);
            let grain = fbm2(x, y, 24, 2, 181);
            let slab_var = hash((row * cols + col) as i32, 223);

            height[y * TEX_SIDE + x] = if seam {
                0.14
            } else {
                0.55 + broad * 0.22 + grain * 0.14
            };
            let shade = if seam {
                0.32
            } else {
                0.62 + slab_var * 0.24 + (broad - 0.5) * 0.20
            };
            let dust = (broad - 0.55).max(0.0) * 32.0;
            let idx = (y * TEX_SIDE + x) * 4;
            albedo[idx] = (78.0 * shade + dust).clamp(0.0, 255.0) as u8;
            albedo[idx + 1] = (75.0 * shade + dust * 0.85).clamp(0.0, 255.0) as u8;
            albedo[idx + 2] = (74.0 * shade + dust * 0.65).clamp(0.0, 255.0) as u8;
            albedo[idx + 3] = 255;
        }
    }
    finish_texture_pair(albedo, &height, 3.4)
}

/// Golden-hour ruined sandstone colonnade & canyon overlook showcasing `512 × 512` `R16Float`
/// cloud-shadowed volumetric god-rays and `64 × 64` Spatiotemporal Blue-Noise (STBN) sampling.
#[derive(Clone, Debug)]
pub struct CloudGodRaysSanctuary {
    scene: Scene,
    brazier_lights: [usize; 2],
    cloud_coverage: f32,
    shadow_strength: f32,
    fog_density: f32,
    wind_speed: f32,
    anisotropy: f32,
    animate: bool,
}

impl Default for CloudGodRaysSanctuary {
    fn default() -> Self {
        Self::new()
    }
}

impl CloudGodRaysSanctuary {
    /// Registry metadata and home camera framing.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "cloud-godrays",
        title: "Cloud God-Rays",
        summary: "Drifting procedural volumetric clouds render a 512x512 R16Float sun-space \
                  optical transmittance map coupled into 200x112x80 3D froxel volumetric fog \
                  with 64x64 Spatiotemporal Blue-Noise (STBN) sampling, carving sweeping \
                  crepuscular god-rays through a golden-hour ruined sandstone colonnade.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(-0.2, 3.35, -8.2),
            yaw: -0.14,
            pitch: -0.13,
            distance: 15.2,
            fov_y: 0.72,
        },
    };

    /// Builds the ruined sandstone colonnade, reflective sanctuary basin, canyon cliffs,
    /// volumetric clouds + shadow map, and STBN-jittered 3D froxel fog.
    #[must_use]
    pub fn new() -> Self {
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0x3e4c66, 0.18))
            .with_hemisphere_light(HemisphereLight::new(0x88aadd, 0x3d2a1c, 0.28))
            .with_atmosphere(
                AtmosphereConfig::golden_hour()
                    .with_turbidity(3.0)
                    .with_rayleigh(1.45)
                    .with_mie_coefficient(0.0042)
                    .with_mie_directional_g(0.76)
                    .with_exposure(0.50),
            );
        scene.studio_fill_intensity = 0.0;

        let (sand_alb, sand_nrm) = build_sandstone_textures();
        let (sand_alb_id, sand_nrm_id) = (scene.add_texture(sand_alb), scene.add_texture(sand_nrm));
        let (flag_alb, flag_nrm) = build_flagstone_textures();
        let (flag_alb_id, flag_nrm_id) = (scene.add_texture(flag_alb), scene.add_texture(flag_nrm));

        let sandstone = StandardMaterial::dielectric_hex(0xffffff, 0.84)
            .with_albedo_map(sand_alb_id)
            .with_normal_map(sand_nrm_id)
            .with_normal_scale(1.05);
        let canyon_rock = StandardMaterial::dielectric_hex(0x7c5842, 0.92)
            .with_albedo_map(sand_alb_id)
            .with_normal_map(sand_nrm_id)
            .with_normal_scale(1.15);
        let flagstone = StandardMaterial::dielectric_hex(0xffffff, 0.42)
            .with_albedo_map(flag_alb_id)
            .with_normal_map(flag_nrm_id)
            .with_normal_scale(0.95);
        let bronze = StandardMaterial::from_hex(0xa8763e)
            .with_metallic(0.86)
            .with_roughness(0.34);
        let ember = StandardMaterial::emissive_hex(0xff8428, 5.0);

        // 1. Wide flagstone terrace & outer desert plateau surrounding a sunken reflective basin.
        for (name, pos, size, mat, uvs) in [
            (
                "TerraceLeft",
                [-6.2, -0.25, -4.5],
                [8.2, 0.50, 30.0],
                flagstone,
                [3.8, 12.5],
            ),
            (
                "TerraceRight",
                [6.2, -0.25, -4.5],
                [8.2, 0.50, 30.0],
                flagstone,
                [3.8, 12.5],
            ),
            (
                "TerraceFore",
                [0.0, -0.25, 5.2],
                [4.4, 0.50, 10.0],
                flagstone,
                [2.0, 4.4],
            ),
            (
                "TerraceAltar",
                [0.0, -0.25, -13.6],
                [4.4, 0.50, 10.4],
                flagstone,
                [2.0, 4.6],
            ),
            (
                "BasinBed",
                [0.0, -0.68, -4.1],
                [4.8, 0.30, 9.0],
                flagstone,
                [2.2, 4.0],
            ),
            (
                "PlateauWest",
                [-22.0, -0.55, -12.0],
                [24.0, 0.80, 46.0],
                canyon_rock,
                [6.0, 11.0],
            ),
            (
                "PlateauEast",
                [22.0, -0.55, -12.0],
                [24.0, 0.80, 46.0],
                canyon_rock,
                [6.0, 11.0],
            ),
        ] {
            scene.add_mesh(
                Mesh::new(
                    BoxGeometry::new(size[0], size[1], size[2]),
                    mat.with_uv_scale(uvs[0], uvs[1]),
                )
                .with_name(name)
                .with_xyz(pos[0], pos[1], pos[2]),
            );
        }

        scene.add_water(
            Water::new(4.2, 8.6)
                .with_position(Vec3::new(0.0, -0.03, -4.1))
                .with_surface(
                    WaterSurface::lake()
                        .with_colors_hex(0x9cb8c8, 0x101c26)
                        .with_clarity(1.6)
                        .with_roughness(0.03)
                        .with_distortion(0.06)
                        .with_layer(
                            0,
                            WaveLayer::new(Vec2::new(1.0, 0.25), 2.4, 0.25).with_strength(0.10),
                        ),
                ),
        );

        // 2. Twin ruined sandstone colonnades (`x = ±4.15`) + overhead pergola cross-beams whose
        //    gaps slice diagonal cloud-shadowed sunbeams into dramatic crepuscular shafts!
        let col_zs = [3.0_f32, -0.7, -4.4, -8.1, -11.8, -15.5];
        for (side_idx, sign) in [-1.0_f32, 1.0_f32].into_iter().enumerate() {
            let x = sign * 4.15;
            for (i, &z) in col_zs.iter().enumerate() {
                let broken = (side_idx == 0 && i == 2) || (side_idx == 1 && i == 4);
                let col_h = if broken { 3.1 } else { 5.6 };
                scene.add_mesh(
                    Mesh::new(
                        BoxGeometry::new(1.18, 0.42, 1.18),
                        sandstone.with_uv_scale(1.0, 0.4),
                    )
                    .with_name(format!("ColPlinth_{side_idx}_{i}"))
                    .with_xyz(x, 0.21, z),
                );
                scene.add_mesh(
                    Mesh::new(
                        CylinderGeometry::new(0.42, 0.48, col_h, 24),
                        sandstone.with_uv_scale(1.3, col_h * 0.45),
                    )
                    .with_name(format!("ColShaft_{side_idx}_{i}"))
                    .with_xyz(x, 0.42 + col_h * 0.5, z),
                );
                if !broken {
                    scene.add_mesh(
                        Mesh::new(
                            BoxGeometry::new(1.26, 0.36, 1.26),
                            sandstone.with_uv_scale(1.0, 0.35),
                        )
                        .with_name(format!("ColCapital_{side_idx}_{i}"))
                        .with_xyz(x, 0.42 + col_h + 0.18, z),
                    );
                }
            }
        }
        for (name, pos, size) in [
            ("ArchitraveLeftA", [-4.15, 6.62, 1.15], [1.10, 0.56, 4.9]),
            ("ArchitraveLeftB", [-4.15, 6.62, -11.8], [1.10, 0.56, 8.6]),
            ("ArchitraveRightA", [4.15, 6.62, -2.55], [1.10, 0.56, 12.2]),
            ("PergolaCrossBeamFore", [0.0, 6.95, 1.2], [9.6, 0.46, 0.80]),
            ("PergolaCrossBeamFar", [0.0, 6.95, -11.8], [9.6, 0.46, 0.80]),
        ] {
            scene.add_mesh(
                Mesh::new(
                    BoxGeometry::new(size[0], size[1], size[2]),
                    sandstone.with_uv_scale(size[0].max(size[2]) * 0.45, 0.45),
                )
                .with_name(name)
                .with_xyz(pos[0], pos[1], pos[2]),
            );
        }
        scene.add_mesh(
            Mesh::new(
                CylinderGeometry::new(0.43, 0.45, 1.65, 22),
                sandstone.with_uv_scale(1.2, 0.9),
            )
            .with_name("FallenColumnDrum")
            .with_transform(
                Transform::from_xyz(-2.65, 0.38, -4.6)
                    .with_rotation(Quat::from_rotation_z(1.48) * Quat::from_rotation_y(0.42)),
            ),
        );

        // 3. Stepped sanctuary altar, flickering bronze braziers & ruined portal piers.
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(3.4, 0.38, 2.2),
                sandstone.with_uv_scale(1.8, 1.2),
            )
            .with_name("AltarStep")
            .with_xyz(0.0, 0.19, -11.4),
        );
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(2.1, 0.92, 1.15),
                sandstone.with_uv_scale(1.4, 0.7),
            )
            .with_name("SanctuaryAltar")
            .with_xyz(0.0, 0.84, -11.4),
        );

        let mut brazier_lights = [0_usize; 2];
        for (i, bx) in [-2.55_f32, 2.55].into_iter().enumerate() {
            let bz = -10.6;
            scene.add_mesh(
                Mesh::new(CylinderGeometry::new(0.20, 0.32, 1.05, 18), bronze)
                    .with_name(format!("BrazierStand{i}"))
                    .with_xyz(bx, 0.52, bz),
            );
            scene.add_mesh(
                Mesh::new(CylinderGeometry::new(0.42, 0.22, 0.26, 20), bronze)
                    .with_name(format!("BrazierBowl{i}"))
                    .with_xyz(bx, 1.14, bz),
            );
            scene.add_mesh(
                Mesh::new(SphereGeometry::new(0.18, 16), ember)
                    .with_name(format!("BrazierEmber{i}"))
                    .with_xyz(bx, 1.28, bz)
                    .with_cast_shadow(false),
            );
            brazier_lights[i] =
                scene.add_point_light(PointLight::new(Vec3::new(bx, 1.55, bz), 0xff8228, 6.0, 9.0));
        }

        for (name, px, h) in [
            ("PortalPierLeft", -3.45_f32, 7.2_f32),
            ("PortalPierRight", 3.45_f32, 6.2_f32),
        ] {
            scene.add_mesh(
                Mesh::new(
                    BoxGeometry::new(1.75, h, 1.65),
                    sandstone.with_uv_scale(1.1, h * 0.42),
                )
                .with_name(name)
                .with_xyz(px, h * 0.5, -17.6),
            );
        }

        // 4. Stepped distant canyon mesas, terraced cliffs & ruined obelisks framing the open
        //    golden-hour cloudscape while giving dark backdrop contrast behind the god-rays!
        for (name, pos, size) in [
            ("WestRuinedWall", [-10.8, 2.3, -8.5], [3.2, 5.2, 24.0]),
            ("WestWallButtress0", [-9.1, 3.1, -3.5], [1.4, 6.8, 2.2]),
            ("WestWallButtress1", [-9.1, 2.8, -12.5], [1.4, 6.2, 2.2]),
            ("CanyonMesaWestBase", [-18.5, 2.6, -34.0], [16.0, 7.5, 18.0]),
            (
                "CanyonMesaWestCrown",
                [-19.5, 6.4, -36.0],
                [10.5, 5.5, 12.0],
            ),
            ("CanyonMesaEastBase", [19.5, 2.2, -36.0], [17.0, 6.5, 18.0]),
            ("CanyonMesaEastCrown", [21.0, 5.4, -38.0], [10.0, 4.8, 11.0]),
            ("DistantSpireLeft", [-9.5, 3.2, -54.0], [8.5, 9.2, 9.0]),
            ("DistantSpireRight", [11.5, 2.6, -58.0], [10.5, 7.8, 10.0]),
            ("HorizonRidge", [0.0, -0.8, -66.0], [96.0, 5.2, 14.0]),
            ("CanyonValleyFloor", [0.0, -3.6, -38.0], [110.0, 2.0, 68.0]),
        ] {
            scene.add_mesh(
                Mesh::new(
                    BoxGeometry::new(size[0], size[1], size[2]),
                    canyon_rock.with_uv_scale(size[0] * 0.16, size[1] * 0.16),
                )
                .with_name(name)
                .with_xyz(pos[0], pos[1], pos[2]),
            );
        }

        #[cfg(feature = "volumetric-fog")]
        for (center, radius, dens) in [
            (Vec3::new(-0.5, 1.8, -5.5), 6.2, 0.022),
            (Vec3::new(-2.2, 2.4, -14.0), 8.0, 0.026),
            (Vec3::new(2.0, 2.0, -24.0), 11.0, 0.022),
        ] {
            scene.add_fog_volume(FogVolume::sphere(center, radius).with_density(dens));
        }

        let mut built = Self {
            scene,
            brazier_lights,
            cloud_coverage: DEFAULT_COVERAGE,
            shadow_strength: DEFAULT_SHADOW_STRENGTH,
            fog_density: DEFAULT_FOG_DENSITY,
            wind_speed: DEFAULT_WIND_SPEED,
            anisotropy: DEFAULT_ANISOTROPY,
            animate: true,
        };
        built.scene.time = 1.2;
        built.sync_atmosphere_and_volumetrics();
        built
    }

    fn sync_atmosphere_and_volumetrics(&mut self) {
        let sun_dir = Vec3::new(0.56, 0.32, -0.76).normalize();
        self.scene.directional_light = DirectionalLight::new(sun_dir, 2.85)
            .with_color_hex(0xffc270)
            .with_csm(4, 92.0)
            .with_cast_shadow(true);

        #[cfg(feature = "volumetric-clouds")]
        self.scene.set_volumetric_clouds(Some(
            VolumetricCloudConfig::new()
                .with_coverage(self.cloud_coverage)
                .with_density(1.68)
                .with_altitude_bottom(1150.0)
                .with_altitude_top(2450.0)
                .with_wind_direction(Vec2::new(0.92, 0.39))
                .with_wind_speed(self.wind_speed)
                .with_silver_lining(1.30)
                .with_ambient_scale(0.95)
                .with_shadow_strength(self.shadow_strength)
                .with_shadow_extent(135.0)
                .with_shadow_scale(64.0)
                .with_surface_shadow(self.shadow_strength * 0.72),
        ));

        // Start the canyon mist bank just past the foreground column pair (`z <= 1.2`) and cap it
        // below the upper sky (`y <= 7.4`) so foreground masonry keeps crisp dark shadow contrast
        // (zero near-lens veiling glare as sunlit cloud gaps drift overhead!) while golden
        // cloud-shadowed god-ray shafts sweep cleanly through the sanctuary & canyon beyond!
        #[cfg(feature = "volumetric-fog")]
        self.scene.set_volumetric_fog(Some(
            VolumetricFogConfig::new()
                .with_density(self.fog_density)
                .with_albedo([1.0, 0.88, 0.70])
                .with_height_falloff(0.085)
                .with_base_height(-1.0)
                .with_anisotropy(self.anisotropy)
                .with_max_distance(68.0)
                .with_temporal_blend(0.88)
                .with_sun_scatter(1.55)
                .with_light_scatter(1.35)
                .with_ambient_scatter(0.09)
                .with_bounds([-28.0, -2.5, -48.0], [28.0, 7.4, 1.2]),
        ));
    }
}

impl FeatureScene for CloudGodRaysSanctuary {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !self.animate || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let clamped = dt.min(0.1);
        self.scene.time += clamped;
        let t = self.scene.time;
        for (i, &idx) in self.brazier_lights.iter().enumerate() {
            if let Some(light) = self.scene.point_lights_mut().get_mut(idx) {
                let flicker =
                    1.0 + 0.12 * (t * 6.3 + i as f32 * 2.1).sin() + 0.06 * (t * 13.7).cos();
                light.intensity = 6.0 * flicker;
            }
        }
    }

    fn is_animating(&self) -> bool {
        self.animate
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn anti_aliasing(&self) -> Option<AntiAliasing> {
        Some(AntiAliasing::Taa)
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::slider(
                "coverage",
                "Cloud Coverage",
                self.cloud_coverage,
                COVERAGE_RANGE.0,
                COVERAGE_RANGE.1,
            ),
            Control::slider(
                "shadow",
                "Cloud Shadow Strength",
                self.shadow_strength,
                SHADOW_RANGE.0,
                SHADOW_RANGE.1,
            ),
            Control::slider(
                "fog",
                "Froxel Fog Density",
                self.fog_density,
                FOG_DENSITY_RANGE.0,
                FOG_DENSITY_RANGE.1,
            ),
            Control::slider(
                "wind",
                "Cloud Wind Speed",
                self.wind_speed,
                WIND_SPEED_RANGE.0,
                WIND_SPEED_RANGE.1,
            ),
            Control::slider(
                "anisotropy",
                "Mie Anisotropy",
                self.anisotropy,
                ANISOTROPY_RANGE.0,
                ANISOTROPY_RANGE.1,
            ),
            Control::toggle("animate", "Animate Cloud Drift", self.animate)
                .with_hint("Sweeps overhead cumulus cloud shadows and brazier embers in time"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("coverage", ControlInput::Slider(v)) if v.is_finite() => {
                self.cloud_coverage = v.clamp(COVERAGE_RANGE.0, COVERAGE_RANGE.1);
                self.sync_atmosphere_and_volumetrics();
            }
            ("shadow", ControlInput::Slider(v)) if v.is_finite() => {
                self.shadow_strength = v.clamp(SHADOW_RANGE.0, SHADOW_RANGE.1);
                self.sync_atmosphere_and_volumetrics();
            }
            ("fog", ControlInput::Slider(v)) if v.is_finite() => {
                self.fog_density = v.clamp(FOG_DENSITY_RANGE.0, FOG_DENSITY_RANGE.1);
                self.sync_atmosphere_and_volumetrics();
            }
            ("wind", ControlInput::Slider(v)) if v.is_finite() => {
                self.wind_speed = v.clamp(WIND_SPEED_RANGE.0, WIND_SPEED_RANGE.1);
                self.sync_atmosphere_and_volumetrics();
            }
            ("anisotropy", ControlInput::Slider(v)) if v.is_finite() => {
                self.anisotropy = v.clamp(ANISOTROPY_RANGE.0, ANISOTROPY_RANGE.1);
                self.sync_atmosphere_and_volumetrics();
            }
            ("animate", ControlInput::Toggle(on)) => {
                self.animate = on;
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new("Cloud Shadow", "512x512 R16Float"),
            Readout::new("Froxel Grid", "200x112x80 (3D)"),
            Readout::new("Noise Jitter", "64x64 STBN + φ"),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cloud_godrays_sanctuary_builds_and_clamps_controls() {
        let mut demo = CloudGodRaysSanctuary::new();
        assert!(demo.is_animating());
        assert!(!demo.scene().meshes().is_empty());
        assert_eq!(demo.scene().waters().len(), 1);
        #[cfg(feature = "volumetric-clouds")]
        assert!(
            demo.scene()
                .volumetric_clouds
                .expect("clouds configured")
                .shadow_active()
        );
        #[cfg(feature = "volumetric-fog")]
        assert!(demo.scene().volumetric_fog_active());

        let t0 = demo.scene().time;
        demo.step(0.25);
        assert!(demo.scene().time > t0);

        demo.apply("shadow", ControlInput::Slider(5.0));
        assert!((demo.shadow_strength - SHADOW_RANGE.1).abs() < 1e-6);

        demo.apply("animate", ControlInput::Toggle(false));
        assert!(!demo.is_animating());
    }
}
