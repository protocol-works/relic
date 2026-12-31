//! Feature scene `virtual-terrain`: dramatic alpine canyon & stratified mesa landscape rendered
//! via [`TerrainPass`] with a camera-centered 4-ring toroidal Clipmap Virtual Texture stack,
//! world-space road / plaza / crater decal baking (`0` extra draw calls), and slope-adaptive
//! world-space XY/ZY triplanar cliff projection (`0` vertical UV stretching).

#[cfg(feature = "terrain-clipmaps")]
use std::sync::{Arc, OnceLock};

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, AtmosphereConfig, BoxGeometry, Camera, ConeGeometry, CylinderGeometry,
    DirectionalLight, HemisphereLight, Mesh, NodeId, Scene, StandardMaterial, Transform,
};
#[cfg(feature = "terrain-clipmaps")]
use relic_core::{
    HeightField, TerrainConfig, TerrainDecal, TerrainPalette, TerrainVtDebugMode,
    VirtualTerrainConfig, toroidal_delta_texels,
};

use super::{
    Control, ControlInput, FeatureInfo, FeatureScene, FeatureToneMapping, Gesture, Readout,
};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x243448;
#[cfg(feature = "terrain-clipmaps")]
const WORLD_SIZE: f32 = 2048.0;
#[cfg(feature = "terrain-clipmaps")]
const MAX_HEIGHT: f32 = 340.0;
#[cfg(feature = "terrain-clipmaps")]
const HEIGHTMAP_RES: u32 = 512;

const CLIPMAP_LEVELS: u32 = 4;
const TILE_RES: u32 = 512;
#[cfg(feature = "terrain-clipmaps")]
const FINEST_TEXEL_M: f32 = 0.40;
const DECAL_COUNT: usize = 8;

const SUN_ELEV_RANGE: (f32, f32) = (0.10, 0.95);
const DEFAULT_SUN_ELEV: f32 = 0.34;

const DEFAULT_ORBIT_YAW: f32 = 0.08;
const DEFAULT_ORBIT_PITCH: f32 = 0.075;
const DEFAULT_ORBIT_DIST: f32 = 205.0;

const DEBUG_VIEW_LABELS: [&str; 3] = ["Shaded", "Clipmap Rings", "Triplanar Blend"];

const WAYSTATION_XZ: (f32, f32) = (16.0, 72.0);
const GATE_ARCH_XZ: (f32, f32) = (14.0, -26.0);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum VtDebugChoice {
    #[default]
    Shaded,
    ClipmapRings,
    TriplanarBlend,
}

impl VtDebugChoice {
    const ALL: [Self; 3] = [Self::Shaded, Self::ClipmapRings, Self::TriplanarBlend];

    #[inline]
    const fn index(self) -> usize {
        match self {
            Self::Shaded => 0,
            Self::ClipmapRings => 1,
            Self::TriplanarBlend => 2,
        }
    }

    #[cfg(feature = "terrain-clipmaps")]
    #[inline]
    const fn to_core(self) -> TerrainVtDebugMode {
        match self {
            Self::Shaded => TerrainVtDebugMode::Shaded,
            Self::ClipmapRings => TerrainVtDebugMode::ClipmapRings,
            Self::TriplanarBlend => TerrainVtDebugMode::TriplanarBlend,
        }
    }
}

#[cfg(feature = "terrain-clipmaps")]
#[inline]
fn hash_2d(ix: i32, iz: i32, seed: u64) -> f32 {
    let mut h = (ix as u32 as u64)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add((iz as u32 as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
        ^ seed.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 31;
    ((h >> 40) as f32) * (1.0 / 16_777_215.0)
}

#[cfg(feature = "terrain-clipmaps")]
fn noise_2d(x: f32, z: f32, seed: u64) -> f32 {
    let ix = x.floor() as i32;
    let iz = z.floor() as i32;
    let fx = x - ix as f32;
    let fz = z - iz as f32;
    let ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
    let uz = fz * fz * fx.mul_add(0.0, fz * (fz * 6.0 - 15.0) + 10.0);
    let a = hash_2d(ix, iz, seed);
    let b = hash_2d(ix + 1, iz, seed);
    let c = hash_2d(ix, iz + 1, seed);
    let d = hash_2d(ix + 1, iz + 1, seed);
    let ab = a + (b - a) * ux;
    let cd = c + (d - c) * ux;
    ab + (cd - ab) * uz
}

#[cfg(feature = "terrain-clipmaps")]
fn fbm_2d(mut x: f32, mut z: f32, octaves: u32, seed: u64) -> f32 {
    let mut sum = 0.0_f32;
    let mut amp = 0.5_f32;
    let mut norm = 0.0_f32;
    for i in 0..octaves {
        sum += amp * noise_2d(x, z, seed.wrapping_add(u64::from(i) * 1019));
        norm += amp;
        let nx = (0.8 * x - 0.6 * z) * 2.04 + 13.7;
        let nz = (0.6 * x + 0.8 * z) * 2.04 - 9.3;
        x = nx;
        z = nz;
        amp *= 0.5;
    }
    if norm > 0.0 { sum / norm } else { 0.0 }
}

#[cfg(feature = "terrain-clipmaps")]
fn ridged_2d(mut x: f32, mut z: f32, octaves: u32, seed: u64) -> f32 {
    let mut sum = 0.0_f32;
    let mut amp = 0.5_f32;
    let mut weight = 1.0_f32;
    let mut norm = 0.0_f32;
    for i in 0..octaves {
        let n = noise_2d(x, z, seed.wrapping_add(u64::from(i) * 2053));
        let r = 1.0 - (2.0 * n - 1.0).abs();
        let sig = r * r * weight;
        weight = (sig * 1.85).clamp(0.15, 1.0);
        sum += sig * amp;
        norm += amp;
        let nx = (0.8 * x + 0.6 * z) * 2.07 - 7.9;
        let nz = (-0.6 * x + 0.8 * z) * 2.07 + 11.4;
        x = nx;
        z = nz;
        amp *= 0.48;
    }
    if norm > 0.0 {
        (sum / norm).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[cfg(feature = "terrain-clipmaps")]
#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-5)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Sculpted canyon, sheer flat-topped stratified mesas, and distant alpine snow peaks.
///
/// Vertical canyon walls rise `110+ m` over `12–16 m` horizontally (`1 - n.y > 0.86`), exposing
/// towering cliff faces in both `+X` and `+Z` orientations so toggling `Triplanar Cliffs` visibly
/// contrasts razor-sharp horizontal geological strata against stretched top-down planar UVs.
#[cfg(feature = "terrain-clipmaps")]
fn build_canyon_mesa_heightfield() -> HeightField {
    let n = HEIGHTMAP_RES;
    let inv = 1.0 / (n - 1) as f32;
    let mut samples = Vec::with_capacity((n * n) as usize);

    for iz in 0..n {
        let v = iz as f32 * inv;
        let wz = (v - 0.5) * WORLD_SIZE;
        // Winding valley floor spine along Z.
        let spine_x = 18.0 * (wz * 0.009 + 0.3).sin() - 10.0 * (wz * 0.019).cos();

        for ix in 0..n {
            let u = ix as f32 * inv;
            let wx = (u - 0.5) * WORLD_SIZE;

            let warp = (fbm_2d(u * 4.5, v * 4.5, 3, 0x40c1) - 0.5) * 18.0;
            let fbm_low = fbm_2d(u * 5.2, v * 5.2, 4, 0x7713);
            let fbm_med = fbm_2d(u * 14.0, v * 14.0, 3, 0x9921);
            let ridges = ridged_2d(u * 5.6, v * 5.6, 5, 0xb547);

            // 1. Gently undulating lush alpine canyon floor (normalized ~0.05..0.10 -> 17..34 m).
            let valley_dist = (wx - spine_x).abs();
            let mut h = 0.048 + 0.036 * fbm_low + 0.014 * fbm_med;
            // Subtle river gravel channel near centerline.
            let channel = 1.0 - smoothstep(10.0, 34.0, valley_dist);
            h -= 0.018 * channel;

            // 2. Sheer West Citadel Mesa & Canyon Escarpment (`wx < spine_x - 66 m`).
            // Rises 118 m over 14 m (`slope > 0.88`) onto a terraced flat mesa plateau!
            let west_edge = (spine_x - 62.0 + warp * 0.7) - wx;
            let west_cliff = smoothstep(0.0, 14.0, west_edge);
            // Second upper mesa terrace setback 55 m further west.
            let west_upper = smoothstep(52.0, 66.0, west_edge);
            h += 0.34 * west_cliff + 0.11 * west_upper;

            // 3. Forefront Sentinel Butte (`center = (-84, 18)`, radius ~40 m) presenting curved
            // +X and +Z sheer cliff faces right in the sunlit midground!
            let bx = wx - (-84.0);
            let bz = wz - 18.0;
            let butte_r = (bx * bx * 0.84 + bz * bz * 0.70).sqrt() + warp * 0.40;
            let butte_wall = 1.0 - smoothstep(32.0, 45.0, butte_r);
            h = h.max(0.075 + 0.365 * butte_wall + 0.018 * fbm_med);

            // 4. Sheer East Mesa Escarpment (`wx > spine_x + 62 m`) with stepped bench ledges.
            let east_edge = wx - (spine_x + 62.0 + warp * 0.75);
            let east_cliff = smoothstep(0.0, 14.0, east_edge);
            let east_upper = smoothstep(54.0, 70.0, east_edge);
            h += 0.32 * east_cliff + 0.13 * east_upper;

            // 5. Towering Snow-Capped Alpine Headwall framing the end of the canyon pass!
            let north_t = smoothstep(105.0, 420.0, -wz);
            let outer_t = smoothstep(230.0, 680.0, valley_dist);
            let alpine_mask = (north_t * 0.96 + outer_t * 0.68).clamp(0.0, 1.0);
            let alpine_peak = 0.36 + 0.58 * ridges + 0.16 * fbm_low + 0.05 * fbm_med;
            h += (alpine_peak - h * 0.30).max(0.0) * alpine_mask;

            samples.push(h.clamp(0.0, 1.0));
        }
    }
    HeightField::new(n, n, samples)
}

#[cfg(feature = "terrain-clipmaps")]
fn shared_canyon_heightfield() -> Arc<HeightField> {
    static CACHED: OnceLock<Arc<HeightField>> = OnceLock::new();
    Arc::clone(CACHED.get_or_init(|| Arc::new(build_canyon_mesa_heightfield())))
}

/// Builds the 8 world-space roads, ashlar plazas, and volcanic scorch craters baked directly into
/// the 4-ring toroidal clipmap virtual texture stack (`0` extra per-pixel draw calls).
#[cfg(feature = "terrain-clipmaps")]
fn build_canyon_decals() -> Vec<TerrainDecal> {
    vec![
        // 1. Main Canyon Switchback Paved Stone Road winding down the valley spine.
        TerrainDecal::road_ribbon(
            [
                [10.0, 255.0],
                [24.0, 175.0],
                [18.0, 118.0],
                [16.0, 72.0],
                [-6.0, 24.0],
                [14.0, -26.0],
                [-12.0, -88.0],
                [16.0, -155.0],
                [-8.0, -235.0],
                [12.0, -320.0],
            ],
            6.2,
        )
        .with_shoulder_width(2.6)
        .with_albedo_hex(0xc4b59d)
        .with_edge_albedo_hex(0x7d6a55)
        .with_roughness(0.70)
        .with_detail_scale(0.88)
        .with_normal_strength(0.65),
        // 2. East Basin Spur Trail branching from the canyon road toward the fumarole crater.
        TerrainDecal::road_ribbon([[-6.0, 24.0], [22.0, 20.0], [45.0, 16.0]], 3.6)
            .with_shoulder_width(1.6)
            .with_albedo_hex(0xb5a68e)
            .with_edge_albedo_hex(0x73624f)
            .with_detail_scale(0.95),
        // 3. Foreground Waystation Ashlar Stone Plaza.
        TerrainDecal::plaza([WAYSTATION_XZ.0, WAYSTATION_XZ.1], [15.5, 11.5], 0.20)
            .with_feather(1.8)
            .with_albedo_hex(0xd2c4ad)
            .with_edge_albedo_hex(0x887966)
            .with_roughness(0.64)
            .with_detail_scale(0.65)
            .with_normal_strength(0.58),
        // 4. Midground Canyon Gate Stone Plaza.
        TerrainDecal::plaza([GATE_ARCH_XZ.0, GATE_ARCH_XZ.1], [12.5, 9.5], -0.15)
            .with_feather(1.6)
            .with_albedo_hex(0xcbc0ab)
            .with_edge_albedo_hex(0x827462)
            .with_roughness(0.66)
            .with_detail_scale(0.68),
        // 5. Foreground-left Volcanic Fumarole Scorch Crater.
        TerrainDecal::crater([-28.0, 106.0], 8.0, 18.5)
            .with_albedo_hex(0x1f1c1a)
            .with_edge_albedo_hex(0x8f4726),
        // 6. Midground-east Scorch Impact Crater at end of spur trail.
        TerrainDecal::crater([48.0, 15.0], 10.0, 23.0)
            .with_albedo_hex(0x1c1918)
            .with_edge_albedo_hex(0x9a4d28),
        // 7. Sentinel Mesa Plateau Impact Crater (visible atop the flat west mesa!).
        TerrainDecal::crater([-142.0, -35.0], 11.0, 25.0)
            .with_albedo_hex(0x211d1b)
            .with_edge_albedo_hex(0x8c4424),
        // 8. Upper Canyon Floor Scorch Basin.
        TerrainDecal::crater([-18.0, -138.0], 9.5, 22.0)
            .with_albedo_hex(0x1e1b19)
            .with_edge_albedo_hex(0x924827),
    ]
}

/// Interactive showcase for toroidal Clipmap Virtual Texturing, World-Space Decal Baking, and
/// Slope-Adaptive Triplanar Stratified Cliffs on `TerrainPass`.
#[derive(Clone, Debug)]
pub struct VirtualTerrain {
    scene: Scene,
    #[cfg(feature = "terrain-clipmaps")]
    heightmap: Arc<HeightField>,
    debug_view: VtDebugChoice,
    triplanar_cliffs: bool,
    baked_decals: bool,
    flyover: bool,
    flyover_time: f32,
    sun_elevation: f32,
    orbit_yaw: f32,
    orbit_pitch: f32,
    orbit_distance: f32,
    orbit_focus: Vec3,
    waystation_root: Option<NodeId>,
    gate_root: Option<NodeId>,
    #[cfg(feature = "terrain-clipmaps")]
    ring_origins: [[i32; 2]; CLIPMAP_LEVELS as usize],
    last_frame_texels_updated: u64,
}

impl Default for VirtualTerrain {
    fn default() -> Self {
        Self::new()
    }
}

impl VirtualTerrain {
    /// Registry description of this scene (`--scene virtual-terrain`).
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "virtual-terrain",
        title: "Clipmap Virtual Terrain",
        summary: "Camera-centered 4-ring toroidal Clipmap Virtual Texturing (O(perimeter) border \
                  updates, 0 texel uploads when stationary), world-space stone roads, plazas & \
                  volcanic craters baked with 0 extra draw calls, and slope-adaptive XY/ZY \
                  triplanar stratified canyon cliffs eliminating vertical UV stretching.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(-4.0, 66.0, -32.0),
            yaw: DEFAULT_ORBIT_YAW,
            pitch: DEFAULT_ORBIT_PITCH,
            distance: DEFAULT_ORBIT_DIST,
            fov_y: 0.72,
        },
    };

    /// Builds the stratified canyon & mesa heightfield, baked world-space roads/plazas/craters,
    /// architectural waystation landmarks, and Rayleigh/Mie golden-hour atmosphere.
    pub fn new() -> Self {
        #[cfg(feature = "terrain-clipmaps")]
        let heightmap = shared_canyon_heightfield();
        let mut demo = Self {
            scene: Scene::new(),
            #[cfg(feature = "terrain-clipmaps")]
            heightmap,
            debug_view: VtDebugChoice::Shaded,
            triplanar_cliffs: true,
            baked_decals: true,
            flyover: false,
            flyover_time: 0.0,
            sun_elevation: DEFAULT_SUN_ELEV,
            orbit_yaw: DEFAULT_ORBIT_YAW,
            orbit_pitch: DEFAULT_ORBIT_PITCH,
            orbit_distance: DEFAULT_ORBIT_DIST,
            orbit_focus: Self::INFO.home.focus,
            waystation_root: None,
            gate_root: None,
            #[cfg(feature = "terrain-clipmaps")]
            ring_origins: [[0, 0]; CLIPMAP_LEVELS as usize],
            last_frame_texels_updated: 0,
        };
        demo.build_scene();
        demo.reset_toroidal_tracker();
        demo
    }

    fn sun_direction(&self) -> Vec3 {
        let (sin_e, cos_e) = self.sun_elevation.sin_cos();
        // Raking golden sun illuminates both +X and +Z sheer mesa faces and casts crisp shadows.
        Vec3::new(0.74 * cos_e, sin_e, 0.67 * cos_e).normalize()
    }

    fn ground_height(&self, x: f32, z: f32) -> f32 {
        #[cfg(feature = "terrain-clipmaps")]
        {
            self.scene.terrain().map_or(0.0, |t| t.sample_height(x, z))
        }
        #[cfg(not(feature = "terrain-clipmaps"))]
        {
            let _ = (x, z);
            0.0
        }
    }

    fn camera_pose(&self) -> (Vec3, Vec3) {
        if self.flyover {
            // Smooth low-altitude canyon flight following the winding stone road between the
            // sheer stratified mesa walls toward the snow-capped alpine peaks.
            let t = self.flyover_time;
            let travel = (t * 25.0) % 340.0;
            let ez = 185.0 - travel;
            let ex = 18.0 * (t * 0.45 + 0.3).sin();
            let ground_e = self.ground_height(ex, ez);
            let ey = ground_e + 38.0 + 8.0 * (t * 0.35).cos();

            let tz = ez - 155.0;
            let tx = -12.0 + 22.0 * (t * 0.38 + 0.9).sin();
            let ground_t = self.ground_height(tx, tz);
            let ty = (ground_t + 48.0).max(ey + 6.0);
            (Vec3::new(ex, ey, ez), Vec3::new(tx, ty, tz))
        } else {
            let cp = self.orbit_pitch.cos();
            let offset = Vec3::new(
                self.orbit_yaw.sin() * cp,
                self.orbit_pitch.sin(),
                self.orbit_yaw.cos() * cp,
            ) * self.orbit_distance;
            let mut eye = self.orbit_focus + offset;
            let min_y = self.ground_height(eye.x, eye.z) + 12.0;
            if eye.y < min_y {
                eye.y = min_y;
            }
            (eye, self.orbit_focus)
        }
    }

    fn reset_toroidal_tracker(&mut self) {
        #[cfg(feature = "terrain-clipmaps")]
        {
            let (eye, _) = self.camera_pose();
            let vt = self.vt_config();
            for level in 0..CLIPMAP_LEVELS {
                self.ring_origins[level as usize] =
                    vt.toroidal_origin_for_camera([eye.x, eye.z], level);
            }
        }
        self.last_frame_texels_updated = 0;
    }

    fn update_toroidal_tracker(&mut self) {
        #[cfg(feature = "terrain-clipmaps")]
        {
            let (eye, _) = self.camera_pose();
            let vt = self.vt_config();
            let mut updated = 0_u64;
            for level in 0..CLIPMAP_LEVELS {
                let li = level as usize;
                let next = vt.toroidal_origin_for_camera([eye.x, eye.z], level);
                updated += toroidal_delta_texels(self.ring_origins[li], next, TILE_RES);
                self.ring_origins[li] = next;
            }
            self.last_frame_texels_updated = updated;
        }
    }

    #[cfg(feature = "terrain-clipmaps")]
    fn vt_config(&self) -> VirtualTerrainConfig {
        VirtualTerrainConfig::new()
            .with_clipmap_levels(CLIPMAP_LEVELS)
            .with_tile_resolution(TILE_RES)
            .with_finest_texel_size_m(FINEST_TEXEL_M)
            .with_triplanar_cliffs(self.triplanar_cliffs)
            .with_triplanar_slope_range(0.28, 0.60)
            .with_debug_mode(self.debug_view.to_core())
    }

    fn active_decal_count(&self) -> usize {
        if self.baked_decals { DECAL_COUNT } else { 0 }
    }

    fn sync_terrain_and_sky(&mut self) {
        let elev_t = ((self.sun_elevation - SUN_ELEV_RANGE.0)
            / (SUN_ELEV_RANGE.1 - SUN_ELEV_RANGE.0))
            .clamp(0.0, 1.0);
        let atmo = if elev_t < 0.45 {
            AtmosphereConfig::golden_hour()
                .with_turbidity(2.35)
                .with_rayleigh(1.30)
                .with_mie_coefficient(0.004)
                .with_mie_directional_g(0.76)
                .with_exposure(0.72)
        } else {
            AtmosphereConfig::daylight().with_exposure(0.75)
        };
        let sun_hex = if elev_t < 0.45 { 0xffcb8c } else { 0xfff7ea };
        self.scene.directional_light = DirectionalLight::new(self.sun_direction(), 2.75)
            .with_color_hex(sun_hex)
            .with_csm(3, 360.0)
            .with_cast_shadow(true);
        self.scene.set_atmosphere(Some(atmo));

        #[cfg(feature = "terrain-clipmaps")]
        {
            let palette = TerrainPalette::new()
                .with_sand_hex(0xbca480)
                .with_grass_hex(0x426632)
                .with_rock_hex(0x886b54)
                .with_snow_hex(0xf2f6fc)
                .with_sandline(0.055)
                .with_snowline(0.57)
                .with_rock_slope(0.28);
            let decals = if self.baked_decals {
                build_canyon_decals()
            } else {
                Vec::new()
            };
            let cfg = TerrainConfig::new(Arc::clone(&self.heightmap))
                .with_world_size(WORLD_SIZE)
                .with_max_height(MAX_HEIGHT)
                .with_grid_resolution(128)
                .with_ring_count(6)
                .with_morph_range(0.25)
                .with_palette(palette)
                .with_virtual_terrain(self.vt_config())
                .with_decals(decals);
            self.scene.set_terrain(Some(cfg));
        }

        if let Some(root) = self.waystation_root {
            let gy = self.ground_height(WAYSTATION_XZ.0, WAYSTATION_XZ.1);
            if let Some(tf) = self.scene.graph_mut().transform_mut(root) {
                *tf = Transform::from_xyz(WAYSTATION_XZ.0, gy, WAYSTATION_XZ.1)
                    .with_rotation(Quat::from_rotation_y(0.20));
            }
        }
        if let Some(root) = self.gate_root {
            let gy = self.ground_height(GATE_ARCH_XZ.0, GATE_ARCH_XZ.1);
            if let Some(tf) = self.scene.graph_mut().transform_mut(root) {
                *tf = Transform::from_xyz(GATE_ARCH_XZ.0, gy, GATE_ARCH_XZ.1)
                    .with_rotation(Quat::from_rotation_y(-0.15));
            }
        }
    }

    fn build_scene(&mut self) {
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0xcad9ef, 0.15))
            .with_hemisphere_light(HemisphereLight::new(0x9ec6f4, 0x544538, 0.44));
        scene.studio_fill_intensity = 0.0;

        let sandstone = StandardMaterial::from_hex(0xb89f82).with_roughness(0.86);
        let carved_trim = StandardMaterial::from_hex(0x8e775f).with_roughness(0.88);
        let timber = StandardMaterial::from_hex(0x69482e).with_roughness(0.84);
        let bronze = StandardMaterial::from_hex(0xc49a45)
            .with_metallic(0.82)
            .with_roughness(0.32);

        // Foreground Waystation stone watchtower & milestone obelisks seated on the baked plaza.
        let waystation = scene.add_group("WaystationPlazaProps", Transform::IDENTITY);
        scene.add_mesh_to(
            waystation,
            Mesh::new(BoxGeometry::new(4.2, 7.6, 4.2), sandstone)
                .with_name("WatchtowerBase")
                .with_xyz(-9.5, 3.8, -3.5),
        );
        scene.add_mesh_to(
            waystation,
            Mesh::new(ConeGeometry::new(3.4, 3.2, 4), timber)
                .with_name("WatchtowerRoof")
                .with_xyz(-9.5, 9.2, -3.5)
                .with_rotation(Quat::from_rotation_y(0.785)),
        );
        for (idx, (ox, oz)) in [(-7.2, 6.5), (7.2, 6.5), (8.4, -5.0)]
            .into_iter()
            .enumerate()
        {
            scene.add_mesh_to(
                waystation,
                Mesh::new(CylinderGeometry::uniform(0.95, 3.6, 8), carved_trim)
                    .with_name(format!("MilestonePillar{idx}"))
                    .with_xyz(ox, 1.8, oz),
            );
            scene.add_mesh_to(
                waystation,
                Mesh::new(ConeGeometry::new(0.85, 1.1, 8), bronze)
                    .with_name(format!("MilestoneCap{idx}"))
                    .with_xyz(ox, 4.15, oz),
            );
        }

        // Midground Canyon Gate stone portal straddling the baked road.
        let gate = scene.add_group("CanyonGateArch", Transform::IDENTITY);
        for (side, gx) in [("West", -7.8), ("East", 7.8)] {
            scene.add_mesh_to(
                gate,
                Mesh::new(BoxGeometry::new(2.8, 10.5, 2.8), sandstone)
                    .with_name(format!("GatePier{side}"))
                    .with_xyz(gx, 5.25, 0.0),
            );
        }
        scene.add_mesh_to(
            gate,
            Mesh::new(BoxGeometry::new(19.6, 2.2, 3.2), carved_trim)
                .with_name("GateLintel")
                .with_xyz(0.0, 11.4, 0.0),
        );

        self.waystation_root = Some(waystation);
        self.gate_root = Some(gate);
        self.scene = scene;
        self.sync_terrain_and_sky();
    }
}

impl FeatureScene for VirtualTerrain {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !self.flyover || !dt.is_finite() || dt <= 0.0 {
            self.last_frame_texels_updated = 0;
            return;
        }
        self.flyover_time += dt;
        self.scene.time += dt;
        self.update_toroidal_tracker();
    }

    fn is_animating(&self) -> bool {
        self.flyover
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn camera(&self, aspect: f32) -> Option<Camera> {
        let aspect = if aspect.is_finite() && aspect > 0.05 {
            aspect
        } else {
            16.0 / 9.0
        };
        let (eye, target) = self.camera_pose();
        Some(Camera::perspective(
            eye,
            target,
            Vec3::Y,
            Self::INFO.home.fov_y,
            aspect,
            2.0,
            3600.0,
        ))
    }

    fn gesture(&mut self, gesture: Gesture) -> bool {
        match gesture {
            Gesture::Orbit { dx, dy } => {
                self.flyover = false;
                self.orbit_yaw -= dx * 0.006;
                self.orbit_pitch = (self.orbit_pitch + dy * 0.006).clamp(-0.06, 1.35);
                self.update_toroidal_tracker();
                true
            }
            Gesture::Pan {
                dx,
                dy,
                viewport_height,
            } => {
                self.flyover = false;
                let right = Vec3::new(self.orbit_yaw.cos(), 0.0, -self.orbit_yaw.sin());
                let forward = Vec3::new(-self.orbit_yaw.sin(), 0.0, -self.orbit_yaw.cos());
                let scale = self.orbit_distance / viewport_height.max(1.0);
                self.orbit_focus += right * (-dx * scale) + forward * (dy * scale);
                self.orbit_focus.x = self.orbit_focus.x.clamp(-750.0, 750.0);
                self.orbit_focus.z = self.orbit_focus.z.clamp(-750.0, 750.0);
                self.update_toroidal_tracker();
                true
            }
            Gesture::Zoom { factor } => {
                self.flyover = false;
                self.orbit_distance = (self.orbit_distance * factor).clamp(35.0, 920.0);
                self.update_toroidal_tracker();
                true
            }
            Gesture::Home => {
                self.flyover = false;
                self.flyover_time = 0.0;
                self.orbit_yaw = DEFAULT_ORBIT_YAW;
                self.orbit_pitch = DEFAULT_ORBIT_PITCH;
                self.orbit_distance = DEFAULT_ORBIT_DIST;
                self.orbit_focus = Self::INFO.home.focus;
                self.reset_toroidal_tracker();
                true
            }
        }
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::choice(
                "debug-view",
                "Debug View",
                &DEBUG_VIEW_LABELS,
                self.debug_view.index(),
            )
            .with_hint("Shaded PBR, toroidal clipmap rings, or slope blend"),
            Control::toggle(
                "triplanar-cliffs",
                "Triplanar Cliffs",
                self.triplanar_cliffs,
            )
            .with_hint("World XY/ZY cliff strata vs stretched planar UVs"),
            Control::toggle("baked-decals", "Baked World Decals", self.baked_decals)
                .with_hint("Bake stone roads, plazas & craters into VT rings"),
            Control::toggle("flyover", "Flyover", self.flyover)
                .with_hint("Canyon flight scrolling toroidal rings (0% GPU off)"),
            Control::slider(
                "sun-elevation",
                "Sun Elevation",
                self.sun_elevation,
                SUN_ELEV_RANGE.0,
                SUN_ELEV_RANGE.1,
            ),
        ]
    }

    fn apply(&mut self, id: &str, input: ControlInput<'_>) {
        match (id, input) {
            ("debug-view", ControlInput::Choice(idx)) => {
                if let Some(&mode) = VtDebugChoice::ALL.get(idx)
                    && mode != self.debug_view
                {
                    self.debug_view = mode;
                    self.sync_terrain_and_sky();
                }
            }
            ("triplanar-cliffs", ControlInput::Toggle(on)) => {
                if self.triplanar_cliffs != on {
                    self.triplanar_cliffs = on;
                    self.sync_terrain_and_sky();
                }
            }
            ("baked-decals", ControlInput::Toggle(on)) => {
                if self.baked_decals != on {
                    self.baked_decals = on;
                    self.sync_terrain_and_sky();
                }
            }
            ("flyover", ControlInput::Toggle(on)) => {
                if self.flyover != on {
                    self.flyover = on;
                    if !on {
                        self.last_frame_texels_updated = 0;
                    } else {
                        self.update_toroidal_tracker();
                    }
                }
            }
            ("sun-elevation", ControlInput::Slider(v)) if v.is_finite() => {
                self.sun_elevation = v.clamp(SUN_ELEV_RANGE.0, SUN_ELEV_RANGE.1);
                self.sync_terrain_and_sky();
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new(
                "Clipmap Rings",
                format!("{CLIPMAP_LEVELS} × {TILE_RES}² (0.4–3.2m)"),
            ),
            Readout::new(
                "Texels Updated/Frame",
                self.last_frame_texels_updated.to_string(),
            ),
            Readout::new("Active Decals", self.active_decal_count().to_string()),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn virtual_terrain_scene_starts_at_rest_and_updates_toroidal_readouts_on_flyover() {
        let mut demo = VirtualTerrain::new();
        assert_eq!(VirtualTerrain::INFO.id, "virtual-terrain");
        assert!(
            !demo.is_animating(),
            "must rest at 0% GPU when flyover is off"
        );

        let readouts0 = demo.readouts();
        assert_eq!(readouts0[0].label, "Clipmap Rings");
        assert_eq!(readouts0[1].label, "Texels Updated/Frame");
        assert_eq!(readouts0[1].value, "0");
        assert_eq!(readouts0[2].label, "Active Decals");
        assert_eq!(readouts0[2].value, "8");

        demo.apply("flyover", ControlInput::Toggle(true));
        assert!(demo.is_animating());
        demo.step(0.25);
        #[cfg(feature = "terrain-clipmaps")]
        {
            let updated: u64 = demo.readouts()[1].value.parse().expect("u64 texels");
            assert!(
                updated > 0,
                "flyover camera motion must scroll toroidal border texels"
            );
        }

        demo.apply("baked-decals", ControlInput::Toggle(false));
        assert_eq!(demo.readouts()[2].value, "0");

        demo.apply("debug-view", ControlInput::Choice(2));
        demo.apply("triplanar-cliffs", ControlInput::Toggle(false));
        demo.apply("flyover", ControlInput::Toggle(false));
        assert!(!demo.is_animating());
        demo.step(0.25);
        assert_eq!(demo.readouts()[1].value, "0");
    }
}
