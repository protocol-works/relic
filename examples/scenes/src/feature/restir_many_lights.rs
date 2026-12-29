//! Feature scene `restir-many-lights` (*ReSTIR Lantern Bazaar*): a twilight-midnight Venetian-Moorish
//! stone colonnade courtyard and reflecting canal illuminated by **576+ drifting colored lanterns
//! and floating lotus orbs** evaluated in `O(1)` per pixel via Spatiotemporal Reservoir Resampling
//! (`RestirDiConfig` / `RestirDiPass`).

use std::f32::consts::TAU;

use relic_core::glam::{Mat4, Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, BoxGeometry, CylinderGeometry, DirectionalLight, EnvironmentConfig,
    EnvironmentMap, HemisphereLight, InstancedMesh, Mesh, PointLight, RestirDiConfig, Scene,
    SphereGeometry, SpotLight, StandardMaterial, Texture2D, TextureFilter, TextureWrap,
    TorusGeometry, Water, WaterSurface,
};

use super::{
    Control, ControlInput, Detail, FeatureInfo, FeatureScene, FeatureSsr, FeatureToneMapping,
    Readout,
};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x050811;
const LANTERN_COUNT_RANGE: (f32, f32) = (128.0, 1024.0);
const CANDIDATES_RANGE: (f32, f32) = (1.0, 64.0);
const INTENSITY_RANGE: (f32, f32) = (0.25, 2.5);
const SPATIAL_CHOICES: &[&str] = &["Off (0 passes)", "1 Pass (5 taps)", "2 Passes (25x)"];

const DEFAULT_LANTERN_COUNT: usize = 576;
const MAX_SCENE_LANTERNS: usize = 1024;

/// Festival lantern palette: saffron gold, cinnabar coral, imperial amber, silk rose-magenta,
/// jade turquoise, cerulean cobalt, warm apricot, and amethyst.
const LANTERN_PALETTE: [u32; 8] = [
    0xff9d3b, 0xff5238, 0xffcf48, 0xf43f7a, 0x2dd4bf, 0x38bdf8, 0xff7b29, 0xa855f7,
];

#[derive(Clone, Copy, Debug)]
struct LanternAnchor {
    base_pos: Vec3,
    phase: f32,
    freq: f32,
    sway_amp: Vec3,
    color_idx: usize,
    intensity: f32,
    range: f32,
    scale: f32,
    is_lotus: bool,
}

#[derive(Clone, Copy)]
enum CourtyardPattern {
    WetAshlarFlagstone,
    FlutedLimestone,
    HammeredBrass,
}

/// Builds a deterministic seamless `256 × 256` architectural `(albedo, normal)` texture pair.
fn build_bazaar_textures(seed: u32, pattern: CourtyardPattern) -> (Texture2D, Texture2D) {
    const N: usize = 256;
    let mut albedo = vec![0_u8; N * N * 4];
    let mut normal = vec![0_u8; N * N * 4];
    let mut height = vec![0.5_f32; N * N];

    let h2 = |x: i32, y: i32, s: u32| -> f32 {
        let mut v = (x.wrapping_mul(374_761_393) as u32)
            ^ (y.wrapping_mul(668_265_263) as u32)
            ^ s.wrapping_mul(2_246_822_519);
        v = (v ^ (v >> 13)).wrapping_mul(1_274_126_177);
        ((v ^ (v >> 16)) & 0x00ff_ffff) as f32 * (1.0 / 16_777_216.0)
    };

    let vnoise = |u: f32, v: f32, freq: i32, s: u32| -> f32 {
        let (fx, fy) = (u * freq as f32, v * freq as f32);
        let (x0, y0) = (fx.floor() as i32, fy.floor() as i32);
        let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
        let (sx, sy) = (tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty));
        let w = |c: i32| c.rem_euclid(freq);
        let a = h2(w(x0), w(y0), s) + (h2(w(x0 + 1), w(y0), s) - h2(w(x0), w(y0), s)) * sx;
        let b =
            h2(w(x0), w(y0 + 1), s) + (h2(w(x0 + 1), w(y0 + 1), s) - h2(w(x0), w(y0 + 1), s)) * sx;
        a + (b - a) * sy
    };

    for py in 0..N {
        let v = py as f32 / N as f32;
        for px in 0..N {
            let u = px as f32 / N as f32;
            let n_lo = vnoise(u, v, 6, seed);
            let n_mi = vnoise(u, v, 18, seed.wrapping_add(47));
            let n_hi = vnoise(u, v, 48, seed.wrapping_add(139));

            let (rgb, h) = match pattern {
                CourtyardPattern::WetAshlarFlagstone => {
                    let row = (v * 5.0).floor() as i32;
                    let stagger = if row & 1 == 1 { 0.5 } else { 0.0 };
                    let gu = (u * 3.0 + stagger).fract();
                    let gv = (v * 5.0).fract();
                    let tid = h2((u * 3.0 + stagger).floor() as i32, row, seed ^ 0x93);
                    let edge = gu.min(1.0 - gu).min(gv.min(1.0 - gv));
                    if edge < 0.024 {
                        // Recessed damp mortar joint.
                        let m = 56.0 + 18.0 * n_hi;
                        ([m * 0.94, m * 0.96, m * 1.04], 0.14 + 0.06 * n_hi)
                    } else {
                        let bevel = ((edge - 0.024) * 28.0).clamp(0.0, 1.0);
                        let vein = ((u * 4.0 + v * 6.0 + n_lo * 1.2 + tid * 2.0) * TAU).sin();
                        let warm = 0.88 + 0.22 * tid;
                        let base = 112.0 + 26.0 * tid + 14.0 * vein + 14.0 * n_mi - 8.0 * n_hi;
                        (
                            [base * warm, base * 0.96, base * (1.06 - 0.12 * tid)],
                            0.36 + 0.34 * bevel + 0.12 * n_mi + 0.08 * vein,
                        )
                    }
                }
                CourtyardPattern::FlutedLimestone => {
                    let flute = (u * 20.0 * TAU).cos() * 0.5 + 0.5;
                    let band = ((v * 6.0).fract() - 0.5).abs();
                    let groove = if band > 0.47 { 0.65 } else { 1.0 };
                    let base = (162.0 + 24.0 * flute + 16.0 * n_mi + 8.0 * n_hi) * groove;
                    (
                        [base * 1.04, base * 0.98, base * 0.89],
                        0.20 + 0.56 * flute * groove + 0.10 * n_mi,
                    )
                }
                CourtyardPattern::HammeredBrass => {
                    let dimple = ((u * 28.0 * TAU + n_lo * 2.0).sin()
                        * (v * 28.0 * TAU + n_mi * 2.0).sin())
                        * 0.5
                        + 0.5;
                    let sheen = 205.0 + 28.0 * dimple + 14.0 * n_hi;
                    (
                        [sheen, sheen * 0.82, sheen * 0.46],
                        0.34 + 0.42 * dimple + 0.14 * n_hi,
                    )
                }
            };

            height[py * N + px] = h.clamp(0.0, 1.0);
            let idx = (py * N + px) * 4;
            albedo[idx] = rgb[0].clamp(0.0, 255.0) as u8;
            albedo[idx + 1] = rgb[1].clamp(0.0, 255.0) as u8;
            albedo[idx + 2] = rgb[2].clamp(0.0, 255.0) as u8;
            albedo[idx + 3] = 255;
        }
    }

    let bump = match pattern {
        CourtyardPattern::WetAshlarFlagstone => 1.85,
        CourtyardPattern::FlutedLimestone => 1.75,
        CourtyardPattern::HammeredBrass => 0.95,
    };
    for py in 0..N {
        let (ym, yp) = ((py + N - 1) % N, (py + 1) % N);
        for px in 0..N {
            let (xm, xp) = ((px + N - 1) % N, (px + 1) % N);
            let dx = (height[py * N + xp] - height[py * N + xm]) * bump;
            let dy = (height[yp * N + px] - height[ym * N + px]) * bump;
            let n = Vec3::new(-dx, -dy, 1.0).normalize();
            let idx = (py * N + px) * 4;
            normal[idx] = ((n.x * 0.5 + 0.5) * 255.0) as u8;
            normal[idx + 1] = ((n.y * 0.5 + 0.5) * 255.0) as u8;
            normal[idx + 2] = ((n.z * 0.5 + 0.5) * 255.0) as u8;
            normal[idx + 3] = 255;
        }
    }

    let wrap = |bytes, srgb: bool| {
        let tex = if srgb {
            Texture2D::from_rgba8(N as u32, N as u32, bytes)
        } else {
            Texture2D::from_linear_rgba8(N as u32, N as u32, bytes)
        };
        tex.with_wrap(TextureWrap::Repeat)
            .with_filter(TextureFilter::Linear)
            .with_anisotropy(8)
    };
    (wrap(albedo, true), wrap(normal, false))
}

/// Builds a subtle nocturnal indigo-twilight horizon `EnvironmentMap` so metallic brass & canal
/// water reflect a deep twilight sky while 95% of illumination comes from the 576+ ReSTIR lanterns.
fn build_nocturnal_twilight_env() -> EnvironmentMap {
    let (w, h) = (64_u32, 32_u32);
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        let elev = (0.5 - v) * std::f32::consts::PI;
        let sin_e = elev.sin();
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let az = u * TAU;
            let horizon_glow = (-((sin_e - 0.04) * 5.5).powi(2)).exp();
            let warm_west = (az.cos() * 0.5 + 0.5).powf(3.0) * horizon_glow;
            let sky_t = sin_e.clamp(0.0, 1.0);
            let r = 0.018 + 0.035 * (1.0 - sky_t) + 0.14 * warm_west;
            let g = 0.026 + 0.055 * (1.0 - sky_t) + 0.07 * warm_west;
            let b = 0.058 + 0.115 * (1.0 - sky_t * 0.65) + 0.04 * horizon_glow;
            if sin_e < 0.0 {
                rgb.push([r * 0.35, g * 0.35, b * 0.35]);
            } else {
                rgb.push([r, g, b]);
            }
        }
    }
    EnvironmentMap::try_from_rgb_f32(w, h, rgb)
        .unwrap_or_else(|| EnvironmentMap::solid([0.03, 0.04, 0.08]))
}

fn generate_lantern_anchors() -> Vec<LanternAnchor> {
    let mut out = Vec::with_capacity(MAX_SCENE_LANTERNS);
    // Spatially coherent festival color zones along the canal (`z` from +2.0 foreground down to
    // -16.8 archway) so stone columns, hammered brass, and canal water reflect rich, distinct
    // pools of warm gold/amber, cinnabar/rose, and jade/cerulean light!
    let zone_color = |z: f32, side: f32, salt: usize| -> usize {
        if z > -3.5 {
            // Foreground bazaar bays: warm saffron gold (0), imperial amber (2), apricot (6).
            [0_usize, 2, 6, 0][salt & 3]
        } else if z > -9.2 {
            // Mid-canal arcades: left quay cinnabar/rose (1, 3), right quay jade/cerulean (4, 5).
            if side < 0.0 {
                [1_usize, 3, 0, 1][salt & 3]
            } else {
                [4_usize, 5, 2, 5][salt & 3]
            }
        } else {
            // Venetian bridge & twilight archway: royal amethyst (7), cerulean (5), saffron (0).
            [7_usize, 5, 0, 3][salt & 3]
        }
    };

    for i in 0..MAX_SCENE_LANTERNS {
        let idx = i as i32;
        let h_a = hash(idx, 11);
        let h_b = hash(idx, 23);
        let h_c = hash(idx, 37);
        let h_d = hash(idx, 53);

        if i < 192 {
            // Delicate floating canal lotus lanterns drifting along the central reflecting water
            // (`z in -16.0..+2.0`, never blocking the camera lens at `z ~ +5.8`!).
            let t = i as f32 / 192.0;
            let z = -16.0 + t * 18.0 + (h_a - 0.5) * 0.45;
            let lane = (h_b - 0.5) * 4.6;
            out.push(LanternAnchor {
                base_pos: Vec3::new(lane, 0.20 + 0.03 * h_c, z),
                phase: h_d * TAU,
                freq: 0.72 + 0.45 * h_a,
                sway_amp: Vec3::new(0.16, 0.018, 0.22),
                color_idx: zone_color(z, lane, i),
                intensity: 0.42 + 0.34 * h_c,
                range: 4.8 + 1.8 * h_b,
                scale: 0.052 + 0.022 * h_c,
                is_lotus: true,
            });
        } else if i < 448 {
            // Overhead catenary silk-lantern garlands draped high across the colonnade (`y = 3.5..5.1`,
            // keeping the central eye-level corridor completely open!).
            let k = i - 192;
            let strand = k / 16;
            let along = (k % 16) as f32 / 15.0;
            let z_base = -15.6 + (strand as f32) * 1.12 + (along - 0.5) * 0.28;
            let x = -5.8 + along * 11.6;
            let sag = 0.95 * (1.0 - (2.0 * along - 1.0).powi(2));
            let tier_y = 4.65 + (strand % 2) as f32 * 0.48 - sag + (h_b - 0.5) * 0.10;
            out.push(LanternAnchor {
                base_pos: Vec3::new(x, tier_y, z_base),
                phase: h_d * TAU + along * 2.1,
                freq: 0.85 + 0.40 * h_a,
                sway_amp: Vec3::new(0.10, 0.06, 0.12),
                color_idx: zone_color(z_base, x, strand + k),
                intensity: 0.62 + 0.48 * h_c,
                range: 7.2 + 2.6 * h_b,
                scale: 0.064 + 0.024 * h_a,
                is_lotus: false,
            });
        } else {
            // Vaulted colonnade bay lanterns, quay market sconces & distant bridge-arch sky lanterns!
            let k = i - 448;
            let side = if k & 1 == 0 { -1.0 } else { 1.0 };
            if k % 4 != 3 {
                // Nestled inside the left/right vaulted colonnade arcades (`|x| = 4.1..8.1`, `z <= +1.8`).
                let z = -16.2 + ((k as f32 * 0.618_034).fract()) * 18.0;
                let x = side * (4.2 + 3.8 * h_a);
                let y = 1.25 + 2.85 * h_b;
                out.push(LanternAnchor {
                    base_pos: Vec3::new(x, y, z),
                    phase: h_d * TAU,
                    freq: 0.68 + 0.42 * h_c,
                    sway_amp: Vec3::new(0.09, 0.07, 0.10),
                    color_idx: zone_color(z, side, k),
                    intensity: 0.58 + 0.52 * h_c,
                    range: 6.5 + 2.8 * h_b,
                    scale: 0.062 + 0.024 * h_d,
                    is_lotus: false,
                });
            } else {
                // High ascending sky lanterns beyond the Venetian bridge (`z in -17.2..-6.5`).
                let z = -17.2 + h_a * 10.7;
                let x = (h_b - 0.5) * 12.5;
                let y = 4.6 + h_c * 3.4;
                out.push(LanternAnchor {
                    base_pos: Vec3::new(x, y, z),
                    phase: h_d * TAU,
                    freq: 0.52 + 0.35 * h_a,
                    sway_amp: Vec3::new(0.20, 0.18, 0.18),
                    color_idx: [0_usize, 2, 6, 7][k & 3],
                    intensity: 0.78 + 0.55 * h_d,
                    range: 9.0 + 3.2 * h_b,
                    scale: 0.075 + 0.028 * h_c,
                    is_lotus: false,
                });
            }
        }
    }
    out
}

/// Interactive nocturnal bazaar courtyard lit by 576+ dynamic colored lanterns via ReSTIR DI.
#[derive(Clone, Debug)]
pub struct RestirManyLights {
    scene: Scene,
    anchors: Vec<LanternAnchor>,
    flagstone_tex: (Texture2D, Texture2D),
    limestone_tex: (Texture2D, Texture2D),
    brass_tex: (Texture2D, Texture2D),
    env_map: EnvironmentMap,
    bulb_batches: [Option<relic_core::NodeId>; 8],
    point_base_idx: usize,
    lanterns_slider: f32,
    restir_enabled: bool,
    candidates_slider: f32,
    spatial_choice: usize,
    temporal_reuse: bool,
    visibility_reuse: bool,
    intensity: f32,
    animate: bool,
    time: f32,
}

impl Default for RestirManyLights {
    fn default() -> Self {
        Self::new()
    }
}

impl RestirManyLights {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "restir-many-lights",
        title: "ReSTIR Lantern Bazaar",
        summary: "Nocturnal colonnade courtyard and reflecting canal illuminated by 576+ drifting \
                  colored lanterns and floating lotus orbs in O(1) per pixel via Spatiotemporal \
                  Reservoir Resampling (ReSTIR DI).",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 1.85, -5.0),
            yaw: 0.05,
            pitch: 0.12,
            distance: 10.8,
            fov_y: 0.62,
        },
    };

    /// Creates the ReSTIR Lantern Bazaar with 576 active dynamic colored lights.
    pub fn new() -> Self {
        let mut s = Self {
            scene: Scene::new(),
            anchors: generate_lantern_anchors(),
            flagstone_tex: build_bazaar_textures(0x29A1, CourtyardPattern::WetAshlarFlagstone),
            limestone_tex: build_bazaar_textures(0x77C3, CourtyardPattern::FlutedLimestone),
            brass_tex: build_bazaar_textures(0xB455, CourtyardPattern::HammeredBrass),
            env_map: build_nocturnal_twilight_env(),
            bulb_batches: [None; 8],
            point_base_idx: 0,
            lanterns_slider: DEFAULT_LANTERN_COUNT as f32,
            restir_enabled: true,
            candidates_slider: 32.0,
            spatial_choice: 2,
            temporal_reuse: true,
            visibility_reuse: true,
            intensity: 0.95,
            animate: true,
            time: 0.0,
        };
        s.rebuild();
        s
    }

    #[inline]
    fn active_lantern_count(&self) -> usize {
        (self.lanterns_slider.round() as usize).clamp(128, MAX_SCENE_LANTERNS)
    }

    #[inline]
    fn active_candidates(&self) -> u32 {
        (self.candidates_slider.round() as u32).clamp(1, 64)
    }

    fn current_restir_config(&self) -> RestirDiConfig {
        let spatial_passes = self.spatial_choice.min(2) as u32;
        RestirDiConfig::new()
            .with_enabled(self.restir_enabled)
            .with_initial_candidates(self.active_candidates())
            .with_temporal_reuse(self.temporal_reuse)
            .with_temporal_m_cap(14)
            .with_spatial_passes(spatial_passes)
            .with_spatial_taps(5)
            .with_spatial_radius_px(18.0)
            .with_visibility_reuse(self.visibility_reuse)
            .with_include_emissive_meshes(false)
            .with_firefly_clamp(6.5)
            .with_intensity(self.intensity)
    }

    fn sync_restir_config(&mut self) {
        let cfg = self.current_restir_config();
        self.scene.set_restir_di(Some(cfg));
    }

    fn lantern_pos(&self, a: &LanternAnchor) -> Vec3 {
        let ph = self.time * a.freq + a.phase;
        a.base_pos
            + Vec3::new(
                ph.sin() * a.sway_amp.x,
                (ph * 1.37).cos() * a.sway_amp.y,
                (ph * 0.83).cos() * a.sway_amp.z,
            )
    }

    fn update_lantern_transforms(&mut self) {
        let mut per_color: [Vec<Mat4>; 8] = std::array::from_fn(|_| Vec::new());
        let active = self.active_lantern_count().min(self.anchors.len());

        for (i, a) in self.anchors.iter().enumerate() {
            let pos = self.lantern_pos(a);
            if let Some(pl) = self
                .scene
                .point_lights_mut()
                .get_mut(self.point_base_idx + i)
            {
                pl.position = pos;
                pl.intensity = if i < active { a.intensity } else { 0.0 };
            }
            if i < active {
                let sy = if a.is_lotus {
                    a.scale * 0.68
                } else {
                    a.scale * 1.32
                };
                per_color[a.color_idx].push(Mat4::from_scale_rotation_translation(
                    Vec3::new(a.scale, sy, a.scale),
                    Quat::IDENTITY,
                    pos,
                ));
            }
        }

        for (c_idx, maybe_id) in self.bulb_batches.iter().copied().enumerate() {
            if let Some(batch_id) = maybe_id
                && let Some(inst) = self.scene.instanced_mesh_mut(batch_id)
            {
                let list = &per_color[c_idx];
                inst.set_instance_count(list.len());
                inst.update_matrices(|idx, m| {
                    if let Some(src) = list.get(idx) {
                        *m = *src;
                    }
                });
            }
        }
        self.scene.time = self.time;
    }

    fn rebuild(&mut self) {
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_ambient_light(AmbientLight::new(0x162038, 0.06))
            .with_hemisphere_light(HemisphereLight::new(0x283c66, 0x16100c, 0.10))
            .with_directional_light(
                // Subtle cool silver-blue crescent moonlight casting long soft courtyard shadows.
                DirectionalLight::new(Vec3::new(-0.38, 0.72, -0.58), 0.24)
                    .with_color_hex(0x9ab8ff)
                    .with_cast_shadow(true)
                    .with_csm(2, 34.0),
            )
            .with_environment(
                EnvironmentConfig::new(self.env_map.clone())
                    .with_intensity(0.55)
                    .with_background_intensity(0.95),
            )
            .with_studio_fill_intensity(0.15)
            .with_restir_di(self.current_restir_config());

        let flag_albedo = scene.add_texture(self.flagstone_tex.0.clone());
        let flag_normal = scene.add_texture(self.flagstone_tex.1.clone());
        let lime_albedo = scene.add_texture(self.limestone_tex.0.clone());
        let lime_normal = scene.add_texture(self.limestone_tex.1.clone());
        let brass_albedo = scene.add_texture(self.brass_tex.0.clone());
        let brass_normal = scene.add_texture(self.brass_tex.1.clone());

        let wet_stone = StandardMaterial::dielectric_hex(0x6e6a64, 0.28)
            .with_albedo_map(flag_albedo)
            .with_normal_map(flag_normal)
            .with_normal_scale(1.15)
            .with_uv_scale(4.0, 12.0)
            .with_wetness(0.68);
        let dry_stone = StandardMaterial::dielectric_hex(0x9e9282, 0.52)
            .with_albedo_map(lime_albedo)
            .with_normal_map(lime_normal)
            .with_normal_scale(1.0)
            .with_uv_scale(2.0, 3.0);
        let canal_bed = StandardMaterial::dielectric_hex(0x222c34, 0.48)
            .with_albedo_map(flag_albedo)
            .with_normal_map(flag_normal)
            .with_normal_scale(0.9)
            .with_uv_scale(3.0, 10.0)
            .with_wetness(0.95);
        let hammered_brass = StandardMaterial::metal_hex(0xf2c66d, 0.20)
            .with_albedo_map(brass_albedo)
            .with_normal_map(brass_normal)
            .with_normal_scale(0.55)
            .with_uv_scale(2.0, 2.0);
        let burnished_copper = StandardMaterial::metal_hex(0xe48b58, 0.26)
            .with_albedo_map(brass_albedo)
            .with_normal_map(brass_normal)
            .with_normal_scale(0.48);

        // 1. Sunken canal basin & calm midnight reflecting water.
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(6.2, 0.25, 34.0), canal_bed).with_xyz(0.0, -0.32, -2.0),
        );
        scene.add_water(
            Water::new(5.8, 33.0)
                .with_surface(
                    WaterSurface::lake()
                        .with_colors_hex(0x102836, 0x061019)
                        .with_roughness(0.06),
                )
                .with_position(Vec3::new(0.0, 0.14, -2.0)),
        );

        // 2. Left & right wet flagstone canal quays, stepped curbs, and outer market walls.
        for side in [-1.0_f32, 1.0] {
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(6.6, 0.46, 34.0), wet_stone).with_xyz(
                    side * 6.1,
                    0.08,
                    -2.0,
                ),
            );
            // Carved stone canal coping curb.
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.42, 0.56, 34.0), dry_stone).with_xyz(
                    side * 3.0,
                    0.14,
                    -2.0,
                ),
            );
            // Back colonnade gallery wall with warm plaster tone to bounce colored lantern light.
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.55, 6.2, 34.0), dry_stone).with_xyz(
                    side * 9.1,
                    3.1,
                    -2.0,
                ),
            );
            // Upper colonnade entablature beam.
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(3.8, 0.55, 34.0), dry_stone).with_xyz(
                    side * 7.3,
                    4.75,
                    -2.0,
                ),
            );
        }

        // 3. Eight pairs of fluted colonnade pillars, architraves, hammered brass urns, and
        //    anodized/copper market vessels along both canal quays.
        for bay in 0..8 {
            let z = -14.0 + (bay as f32) * 3.6;
            for side in [-1.0_f32, 1.0] {
                let col_x = side * 3.65;
                // Column plinth, fluted shaft, and capital.
                scene.add_mesh(
                    Mesh::new(BoxGeometry::new(0.84, 0.42, 0.84), dry_stone)
                        .with_xyz(col_x, 0.52, z),
                );
                scene.add_mesh(
                    Mesh::new(CylinderGeometry::new(0.30, 0.30, 3.6, 24), dry_stone)
                        .with_xyz(col_x, 2.52, z),
                );
                scene.add_mesh(
                    Mesh::new(BoxGeometry::new(0.88, 0.36, 0.88), dry_stone)
                        .with_xyz(col_x, 4.42, z),
                );
                // Transverse stone vault rib connecting column to outer gallery wall.
                scene.add_mesh(
                    Mesh::new(BoxGeometry::new(5.4, 0.44, 0.48), dry_stone).with_xyz(
                        side * 6.35,
                        4.58,
                        z,
                    ),
                );

                // Hammered brass urns & copper amphora spheres between column bays catching
                // multi-colored specular highlights from hundreds of lanterns!
                if bay < 7 {
                    let mid_z = z + 1.8;
                    let vessel_mat = if (bay + usize::from(side > 0.0)) & 1 == 0 {
                        hammered_brass
                    } else {
                        burnished_copper
                    };
                    scene.add_mesh(
                        Mesh::new(CylinderGeometry::new(0.24, 0.30, 0.34, 20), dry_stone).with_xyz(
                            side * 3.45,
                            0.48,
                            mid_z,
                        ),
                    );
                    scene.add_mesh(
                        Mesh::new(SphereGeometry::new(0.36, 28), vessel_mat).with_xyz(
                            side * 3.45,
                            0.96,
                            mid_z,
                        ),
                    );
                    scene.add_mesh(
                        Mesh::new(TorusGeometry::new(0.22, 0.045, 14, 28), hammered_brass)
                            .with_xyz(side * 3.45, 1.30, mid_z),
                    );
                }
            }
        }

        // 4. Mid-background Venetian arched canal bridge (`z = -10.4`) resting on carved stone
        //    abutment piers + centerpiece armillary brass astrolabe sculpture crowning the parapet!
        let bridge_stone = dry_stone.with_uv_scale(3.0, 0.8);
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(7.4, 0.46, 2.6), bridge_stone).with_xyz(0.0, 2.52, -10.4),
        );
        for side in [-1.0_f32, 1.0] {
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.82, 2.45, 2.5), dry_stone).with_xyz(
                    side * 2.75,
                    1.18,
                    -10.4,
                ),
            );
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(1.85, 0.42, 2.4), bridge_stone).with_xyz(
                    side * 2.05,
                    2.18,
                    -10.4,
                ),
            );
        }
        for z_off in [-1.18_f32, 1.18] {
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(7.4, 0.62, 0.22), bridge_stone).with_xyz(
                    0.0,
                    2.98,
                    -10.4 + z_off,
                ),
            );
        }
        // Sculptural brass armillary rings on the bridge deck catching 360-degree lantern glints.
        scene.add_mesh(
            Mesh::new(TorusGeometry::new(0.88, 0.055, 18, 48), hammered_brass)
                .with_xyz(0.0, 3.95, -10.4),
        );
        scene.add_mesh(
            Mesh::new(TorusGeometry::new(0.68, 0.045, 18, 48), burnished_copper)
                .with_xyz(0.0, 3.95, -10.4)
                .with_rotation(Quat::from_rotation_y(0.85) * Quat::from_rotation_x(0.45)),
        );
        scene.add_mesh(
            Mesh::new(
                SphereGeometry::new(0.28, 28),
                StandardMaterial::anodized_titanium(390.0, 0.16),
            )
            .with_xyz(0.0, 3.95, -10.4),
        );

        // Distant twilight archway closing the canal vista at `z = -18.2`.
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(19.0, 7.6, 0.8), dry_stone).with_xyz(0.0, 3.8, -18.4),
        );

        // Warm accent spotlights washing the bridge astrolabe and foreground brass vessels.
        scene.add_spot_light(SpotLight::look_at(
            Vec3::new(-2.8, 5.8, -7.2),
            Vec3::new(0.0, 3.8, -10.4),
            0xffb347,
            2.4,
            14.0,
            0.55,
        ));
        scene.add_spot_light(SpotLight::look_at(
            Vec3::new(2.8, 5.8, -7.2),
            Vec3::new(0.0, 3.8, -10.4),
            0x38bdf8,
            1.8,
            14.0,
            0.55,
        ));

        // 5. 8 hardware-instanced glowing lantern-bulb batches (one per festival color) + up to
        //    1,024 co-located dynamic `PointLight`s evaluated by ReSTIR DI!
        let sphere_geom = SphereGeometry::new(1.0, 14);
        for (c_idx, &hex) in LANTERN_PALETTE.iter().enumerate() {
            let mat = StandardMaterial::from_hex(hex)
                .with_roughness(0.35)
                .with_emissive(5.2);
            let inst = InstancedMesh::new(sphere_geom.clone(), mat, 0).with_cast_shadow(false);
            self.bulb_batches[c_idx] = Some(scene.add_instanced_mesh(inst));
        }

        self.point_base_idx = scene.point_lights().len();
        for a in &self.anchors {
            scene.add_point_light(PointLight::new(
                a.base_pos,
                LANTERN_PALETTE[a.color_idx],
                a.intensity,
                a.range,
            ));
        }

        self.scene = scene;
        self.update_lantern_transforms();
    }
}

impl FeatureScene for RestirManyLights {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if self.animate && dt.is_finite() && dt > 0.0 {
            self.time += dt.min(0.1);
            self.update_lantern_transforms();
        }
    }

    fn is_animating(&self) -> bool {
        self.animate
    }

    fn set_detail(&mut self, detail: Detail) {
        self.lanterns_slider = match detail {
            Detail::Low => 256.0,
            Detail::Balanced => 448.0,
            Detail::High => DEFAULT_LANTERN_COUNT as f32,
        };
        self.update_lantern_transforms();
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn ssr(&self) -> Option<FeatureSsr> {
        Some(FeatureSsr {
            intensity: 1.15,
            max_distance: 26.0,
            max_roughness: 0.68,
            temporal: true,
        })
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::toggle("restir", "ReSTIR DI (O(1)/px)", self.restir_enabled)
                .with_hint("Spatiotemporal reservoir resampling vs 128-light forward fallback"),
            Control::slider(
                "lanterns",
                "Active lanterns",
                self.lanterns_slider,
                LANTERN_COUNT_RANGE.0,
                LANTERN_COUNT_RANGE.1,
            )
            .with_hint("Dynamic colored PointLights + SpotLights illuminating the courtyard"),
            Control::slider(
                "candidates",
                "Initial RIS M",
                self.candidates_slider,
                CANDIDATES_RANGE.0,
                CANDIDATES_RANGE.1,
            )
            .with_hint("Power-weighted alias-table candidates streamed per pixel in Pass 1"),
            Control::choice(
                "spatial",
                "Spatial reuse",
                SPATIAL_CHOICES,
                self.spatial_choice,
            ),
            Control::toggle("temporal", "Temporal reuse (20x M)", self.temporal_reuse),
            Control::toggle(
                "visibility",
                "Visibility shadow rays",
                self.visibility_reuse,
            ),
            Control::slider(
                "intensity",
                "Lantern radiance",
                self.intensity,
                INTENSITY_RANGE.0,
                INTENSITY_RANGE.1,
            ),
            Control::toggle("animate", "Drift lanterns", self.animate),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("restir", ControlInput::Toggle(on)) => {
                self.restir_enabled = on;
                self.sync_restir_config();
            }
            ("lanterns", ControlInput::Slider(v)) if v.is_finite() => {
                let prev = self.active_lantern_count();
                self.lanterns_slider = v.clamp(LANTERN_COUNT_RANGE.0, LANTERN_COUNT_RANGE.1);
                if self.active_lantern_count() != prev {
                    self.update_lantern_transforms();
                }
            }
            ("candidates", ControlInput::Slider(v)) if v.is_finite() => {
                self.candidates_slider = v.clamp(CANDIDATES_RANGE.0, CANDIDATES_RANGE.1);
                self.sync_restir_config();
            }
            ("spatial", ControlInput::Choice(idx)) if idx < SPATIAL_CHOICES.len() => {
                self.spatial_choice = idx;
                self.sync_restir_config();
            }
            ("temporal", ControlInput::Toggle(on)) => {
                self.temporal_reuse = on;
                self.sync_restir_config();
            }
            ("visibility", ControlInput::Toggle(on)) => {
                self.visibility_reuse = on;
                self.sync_restir_config();
            }
            ("intensity", ControlInput::Slider(v)) if v.is_finite() => {
                self.intensity = v.clamp(INTENSITY_RANGE.0, INTENSITY_RANGE.1);
                self.sync_restir_config();
            }
            ("animate", ControlInput::Toggle(on)) => {
                self.animate = on;
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new(
                "Dynamic lights",
                format!("{}", self.active_lantern_count() + 2),
            ),
            Readout::new("Reservoir size", "16 B / pixel"),
            Readout::new(
                "Effective samples",
                format!(
                    "{} spp",
                    self.active_candidates()
                        * if self.temporal_reuse { 20 } else { 1 }
                        * 5_u32.pow(self.spatial_choice as u32)
                ),
            ),
        ]
    }
}
