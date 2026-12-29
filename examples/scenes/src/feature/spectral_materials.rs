//! Feature scene `spectral-materials` (*Spectral Airy & Multi-Scatter Gallery*): museum exhibition
//! hall showcasing **Belcour & Barla (SIGGRAPH 2017) Spectral Airy Thin-Film Iridescence** across
//! `100..=1200 nm` (hopper bismuth crystals, anodized titanium sculpture, floating soap bubbles,
//! and hydrocarbon oil-slick spheres) alongside **Turquin (2019) Zero-Extra-Read Multiple-Scattering
//! GGX Energy Conservation** on rough brushed 24k gold and hammered copper.

use std::f32::consts::TAU;

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, CylinderGeometry, DirectionalLight, EnvironmentConfig,
    EnvironmentMap, HemisphereLight, Mesh, NodeId, RectAreaLight, Scene, SphereGeometry,
    StandardMaterial, Texture2D, TextureFilter, TextureWrap, TorusGeometry,
};

use super::{
    Control, ControlInput, FeatureInfo, FeatureScene, FeatureSsr, FeatureToneMapping, Readout,
};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x07090e;
const FILM_NM_RANGE: (f32, f32) = (100.0, 1200.0);
const FILM_IOR_RANGE: (f32, f32) = (1.20, 2.40);
const TONE_CHOICES: &[&str] = &["AgX", "PBR Neutral", "ACES"];

const DEFAULT_FILM_NM: f32 = 445.0;
const DEFAULT_FILM_IOR: f32 = 2.15;

#[derive(Clone, Copy)]
enum GalleryTexKind {
    HonedSlateFloor,
    TravertinePlinth,
    BrushedMetalGrain,
}

/// Builds a deterministic `256 × 256` seamless museum `(albedo, normal)` texture pair.
fn build_spectral_gallery_textures(seed: u32, kind: GalleryTexKind) -> (Texture2D, Texture2D) {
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
            let n_mi = vnoise(u, v, 20, seed.wrapping_add(61));
            let n_hi = vnoise(u, v, 56, seed.wrapping_add(149));

            let (rgb, h) = match kind {
                GalleryTexKind::HonedSlateFloor => {
                    let gu = (u * 3.0).fract();
                    let gv = (v * 3.0).fract();
                    let tid = h2(
                        (u * 3.0).floor() as i32,
                        (v * 3.0).floor() as i32,
                        seed ^ 0x55,
                    );
                    let border = gu.min(1.0 - gu).min(gv.min(1.0 - gv));
                    if border < 0.012 {
                        // Subtle champagne-brass inlay seam between honed Nero basalt slabs!
                        ([138.0, 112.0, 64.0], 0.34)
                    } else {
                        let bevel = ((border - 0.012) * 48.0).clamp(0.0, 1.0);
                        let vein = ((u * 3.0 - v * 2.0 + n_lo * 1.3 + tid) * TAU).sin();
                        let s = 34.0 + 10.0 * tid + 6.0 * vein + 7.0 * n_mi;
                        (
                            [s * 0.93, s * 0.96, s * 1.06],
                            0.42 + 0.22 * bevel + 0.10 * n_mi,
                        )
                    }
                }
                GalleryTexKind::TravertinePlinth => {
                    // Smooth honed dark warm limestone / smoked museum pedestal (no coarse waffle!).
                    let strata = ((v * 5.0 + n_lo * 0.85) * TAU).sin();
                    let grain = vnoise(u * 2.0, v * 0.6, 28, seed ^ 0x71);
                    let s = 68.0 + 10.0 * strata + 12.0 * grain + 6.0 * n_hi;
                    (
                        [s * 1.04, s * 0.99, s * 0.93],
                        0.45 + 0.16 * strata + 0.14 * grain,
                    )
                }
                GalleryTexKind::BrushedMetalGrain => {
                    let grain = vnoise(u * 0.15, v * 3.0, 64, seed ^ 0xCC);
                    let fine = ((v * 96.0 * TAU + n_mi * 2.5).sin()) * 0.5 + 0.5;
                    let s = 232.0 + 16.0 * grain + 7.0 * fine;
                    ([s, s, s], 0.36 + 0.38 * grain + 0.20 * fine)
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

    let strength = match kind {
        GalleryTexKind::HonedSlateFloor => 1.35,
        GalleryTexKind::TravertinePlinth => 1.45,
        GalleryTexKind::BrushedMetalGrain => 0.48,
    };
    for py in 0..N {
        let (ym, yp) = ((py + N - 1) % N, (py + 1) % N);
        for px in 0..N {
            let (xm, xp) = ((px + N - 1) % N, (px + 1) % N);
            let dx = (height[py * N + xp] - height[py * N + xm]) * strength;
            let dy = (height[yp * N + px] - height[ym * N + px]) * strength;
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

/// Builds a high-contrast museum softbox HDRI (`with_skybox(false)` so transmissive soap bubbles
/// refract the dark architectural hall while reflecting broad softbox panels that sweep continuous
/// spectral Airy rainbows across every curved surface!).
fn build_museum_softbox_env() -> EnvironmentMap {
    let (w, h) = (96_u32, 48_u32);
    let mut rgb = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let theta = ((y as f32 + 0.5) / h as f32) * std::f32::consts::PI;
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        for x in 0..w {
            let phi = ((x as f32 + 0.5) / w as f32) * TAU;
            let dir = Vec3::new(sin_t * phi.cos(), cos_t, sin_t * phi.sin());

            // Deep obsidian-dark studio enclosure + three crisp D65 photographic softboxes so
            // rough gold/copper, bismuth, anodized titanium, oil slicks, and soap bubbles gleam
            // with rich museum chiaroscuro contrast!
            let mut rad = Vec3::new(0.008, 0.010, 0.016);
            let overhead = dir.dot(Vec3::new(-0.18, 0.88, 0.44).normalize()).max(0.0);
            let key_box = dir.dot(Vec3::new(-0.62, 0.46, 0.63).normalize()).max(0.0);
            let rim_box = dir.dot(Vec3::new(0.68, 0.38, 0.62).normalize()).max(0.0);
            let back_strip = dir.dot(Vec3::new(0.0, 0.42, -0.91).normalize()).max(0.0);

            rad += Vec3::new(2.85, 2.80, 2.74) * overhead.powf(7.0);
            rad += Vec3::new(3.10, 3.00, 2.88) * key_box.powf(9.0);
            rad += Vec3::new(2.50, 2.65, 2.92) * rim_box.powf(10.0);
            rad += Vec3::new(1.85, 1.80, 1.74) * back_strip.powf(14.0);
            if dir.y < 0.0 {
                rad *= 0.22;
            }
            rgb.push([rad.x, rad.y, rad.z]);
        }
    }
    EnvironmentMap::try_from_rgb_f32(w, h, rgb).unwrap_or_else(|| EnvironmentMap::solid([0.65; 3]))
}

/// Interactive gallery for Belcour-Barla Spectral Airy Iridescence & Turquin Multi-Scattering GGX.
#[derive(Clone, Debug)]
pub struct SpectralMaterials {
    scene: Scene,
    slate_tex: (Texture2D, Texture2D),
    plinth_tex: (Texture2D, Texture2D),
    metal_tex: (Texture2D, Texture2D),
    env_map: EnvironmentMap,
    titanium_nodes: Vec<NodeId>,
    bubble_nodes: Vec<(NodeId, Vec3, f32)>,
    sculpture_group: Option<NodeId>,
    multi_scatter: bool,
    film_nm: f32,
    film_ior: f32,
    tone_index: usize,
    animate: bool,
    time: f32,
}

impl Default for SpectralMaterials {
    fn default() -> Self {
        Self::new()
    }
}

impl SpectralMaterials {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "spectral-materials",
        title: "Spectral Airy & Multi-Scatter",
        summary: "Belcour-Barla analytic CIE XYZ Airy thin-film interference (100-1200 nm) on \
                  hopper bismuth crystals, anodized titanium, soap bubbles, and oil slicks, paired \
                  with zero-extra-read Turquin multiple-scattering GGX rough metals.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 1.25, -0.55),
            yaw: 0.10,
            pitch: 0.16,
            distance: 7.0,
            fov_y: 0.60,
        },
    };

    /// Creates the Spectral Airy & Multi-Scatter Museum Gallery.
    pub fn new() -> Self {
        let mut s = Self {
            scene: Scene::new(),
            slate_tex: build_spectral_gallery_textures(0x4107, GalleryTexKind::HonedSlateFloor),
            plinth_tex: build_spectral_gallery_textures(0x8831, GalleryTexKind::TravertinePlinth),
            metal_tex: build_spectral_gallery_textures(0xC91D, GalleryTexKind::BrushedMetalGrain),
            env_map: build_museum_softbox_env(),
            titanium_nodes: Vec::new(),
            bubble_nodes: Vec::new(),
            sculpture_group: None,
            multi_scatter: true,
            film_nm: DEFAULT_FILM_NM,
            film_ior: DEFAULT_FILM_IOR,
            tone_index: 0,
            animate: true,
            time: 0.0,
        };
        s.rebuild();
        s
    }

    fn current_titanium_material(
        &self,
        normal_id: Option<relic_core::TextureId>,
    ) -> StandardMaterial {
        let mut mat = StandardMaterial::anodized_titanium(self.film_nm, 0.14)
            .with_iridescence(1.0, self.film_ior)
            .with_iridescence_thickness(100.0, self.film_nm)
            .with_anisotropy(0.45, 0.35);
        if let Some(nid) = normal_id {
            mat = mat.with_normal_map(nid).with_normal_scale(0.35);
        }
        mat
    }

    fn rebuild(&mut self) {
        self.titanium_nodes.clear();
        self.bubble_nodes.clear();

        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_multi_scattering_ggx(self.multi_scatter)
            .with_ambient_light(AmbientLight::new(0x101522, 0.015))
            .with_hemisphere_light(HemisphereLight::new(0x9fb4e8, 0x0c0a09, 0.03))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(-0.45, 0.78, 0.62), 1.45)
                    .with_color_hex(0xfff7ec)
                    .with_cast_shadow(true)
                    .with_csm(2, 24.0),
            )
            .with_environment(
                EnvironmentConfig::new(self.env_map.clone())
                    .with_intensity(1.15)
                    .with_skybox(false),
            )
            .with_studio_fill_intensity(0.04);

        // Overhead museum softbox LTC area lights for sweeping broad spectral Airy reflections.
        scene.add_rect_area_light(RectAreaLight::look_at(
            Vec3::new(-2.8, 4.6, 2.8),
            Vec3::new(0.0, 1.2, -0.4),
            0xfff6ea,
            4.2,
            3.2,
            1.8,
        ));
        scene.add_rect_area_light(RectAreaLight::look_at(
            Vec3::new(3.0, 4.4, 2.4),
            Vec3::new(0.0, 1.2, -0.4),
            0xe4eeff,
            3.6,
            2.8,
            1.6,
        ));

        let slate_a = scene.add_texture(self.slate_tex.0.clone());
        let slate_n = scene.add_texture(self.slate_tex.1.clone());
        let plinth_a = scene.add_texture(self.plinth_tex.0.clone());
        let plinth_n = scene.add_texture(self.plinth_tex.1.clone());
        let metal_a = scene.add_texture(self.metal_tex.0.clone());
        let metal_n = scene.add_texture(self.metal_tex.1.clone());

        let floor_mat = StandardMaterial::dielectric_hex(0x525a68, 0.15)
            .with_albedo_map(slate_a)
            .with_normal_map(slate_n)
            .with_normal_scale(0.55)
            .with_clearcoat(0.52, 0.10)
            .with_uv_scale(5.0, 5.0);
        let dark_backdrop_mat = StandardMaterial::dielectric_hex(0x222630, 0.64)
            .with_albedo_map(plinth_a)
            .with_normal_map(plinth_n)
            .with_normal_scale(0.45)
            .with_uv_scale(6.0, 3.0);
        let plinth_mat = StandardMaterial::dielectric_hex(0x8c857c, 0.34)
            .with_albedo_map(plinth_a)
            .with_normal_map(plinth_n)
            .with_normal_scale(0.55)
            .with_uv_scale(1.8, 1.2);
        let brass_trim = StandardMaterial::metal_hex(0xefc870, 0.20)
            .with_albedo_map(metal_a)
            .with_normal_map(metal_n)
            .with_normal_scale(0.28);

        // 1. Honed dark Nero-basalt & brass-inlay gallery floor + full-wrap museum backdrop and
        //    side wing walls (zero visible horizon cutoff from any orbit angle!).
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(34.0, 0.24, 28.0), floor_mat).with_xyz(0.0, -0.12, -1.5),
        );
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(34.0, 8.4, 0.65), dark_backdrop_mat)
                .with_xyz(0.0, 4.1, -5.4),
        );
        for side in [-1.0_f32, 1.0] {
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.65, 8.4, 22.0), dark_backdrop_mat).with_xyz(
                    side * 12.5,
                    4.1,
                    2.0,
                ),
            );
        }
        for i in 0..13 {
            let x = -12.0 + (i as f32) * 2.0;
            scene.add_mesh(
                Mesh::new(
                    CylinderGeometry::new(0.24, 0.24, 8.4, 24),
                    dark_backdrop_mat,
                )
                .with_xyz(x, 4.1, -5.02),
            );
        }

        // 2. Back tiered gallery plinth (`z = -2.15`): Turquin Multi-Scattering GGX Roughness Ramp!
        //    5 spheres of 24k Brushed Gold (upper shelf) and 5 spheres of Hammered Copper (lower
        //    shelf) across roughness `[0.06, 0.28, 0.54, 0.78, 0.98]`.
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(6.8, 1.15, 1.35), plinth_mat).with_xyz(0.0, 0.575, -2.25),
        );
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(6.88, 0.06, 1.42), brass_trim).with_xyz(0.0, 1.16, -2.25),
        );
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(6.4, 0.55, 0.72), plinth_mat).with_xyz(0.0, 1.42, -2.52),
        );

        let roughness_ramp = [0.06_f32, 0.28, 0.54, 0.78, 0.98];
        for (i, &r) in roughness_ramp.iter().enumerate() {
            let x = (i as f32 - 2.0) * 1.28;
            // Upper shelf: 24k Gold spheres (`F0 = [0.98, 0.79, 0.36]`).
            let gold = StandardMaterial::metal_hex(0xfad06b, r)
                .with_albedo_map(metal_a)
                .with_normal_map(metal_n)
                .with_normal_scale(0.22);
            scene.add_mesh(Mesh::new(SphereGeometry::new(0.42, 44), gold).with_xyz(x, 2.12, -2.52));
            // Lower front shelf: Warm Copper spheres (`F0 = [0.96, 0.64, 0.52]`).
            let copper = StandardMaterial::metal_hex(0xf09573, r)
                .with_albedo_map(metal_a)
                .with_normal_map(metal_n)
                .with_normal_scale(0.22);
            scene.add_mesh(
                Mesh::new(SphereGeometry::new(0.36, 40), copper).with_xyz(x, 1.54, -1.88),
            );
        }

        // 3. Center foreground hero plinth (`x = 0.0, z = 0.15`): Anodized Titanium Interlocking
        //    Ribbon Sculpture (interactive `100..=1200 nm` Airy thin film) + Hopper Bismuth Tower!
        scene.add_mesh(
            Mesh::new(CylinderGeometry::new(1.18, 1.18, 0.68, 40), plinth_mat)
                .with_xyz(0.0, 0.34, 0.20),
        );
        scene.add_mesh(
            Mesh::new(CylinderGeometry::new(1.22, 1.22, 0.05, 40), brass_trim)
                .with_xyz(0.0, 0.69, 0.20),
        );

        let ti_mat = self.current_titanium_material(Some(metal_n));
        let sculp_grp = scene.add_group(
            "titanium-sculpture",
            relic_core::Transform::from_xyz(-0.42, 1.38, 0.22)
                .with_rotation(Quat::from_rotation_y(0.58)),
        );
        self.sculpture_group = Some(sculp_grp);

        let ring_outer = scene.add_mesh_to(
            sculp_grp,
            Mesh::new(TorusGeometry::new(0.50, 0.135, 32, 72), ti_mat)
                .with_rotation(Quat::from_rotation_y(0.42) * Quat::from_rotation_x(0.44)),
        );
        let ring_inner = scene.add_mesh_to(
            sculp_grp,
            Mesh::new(TorusGeometry::new(0.32, 0.095, 28, 60), ti_mat)
                .with_rotation(Quat::from_rotation_z(0.95) * Quat::from_rotation_x(-0.58)),
        );
        let core_orb =
            scene.add_mesh_to(sculp_grp, Mesh::new(SphereGeometry::new(0.21, 36), ti_mat));
        self.titanium_nodes
            .extend([ring_outer, ring_inner, core_orb]);

        // Tilted Hopper Bismuth Crystal Cluster on the right side of the central plinth
        // (`215..630 nm`), angled toward the overhead & key softboxes so every terrace blazes
        // with gold -> magenta -> violet -> turquoise Belcour-Barla Airy interference!
        let bismuth_grp = scene.add_group(
            "bismuth-hopper",
            relic_core::Transform::from_xyz(0.54, 0.74, 0.20)
                .with_rotation(Quat::from_rotation_x(0.38) * Quat::from_rotation_z(-0.22)),
        );
        let bismuth_steps = [
            (0.68_f32, 0.15_f32, 215.0_f32, 0.12_f32),
            (0.55, 0.15, 295.0, 0.32),
            (0.43, 0.15, 385.0, -0.18),
            (0.32, 0.15, 475.0, 0.44),
            (0.22, 0.17, 585.0, -0.26),
        ];
        for (tier, &(w, h, nm, yaw)) in bismuth_steps.iter().enumerate() {
            let y = (tier as f32) * 0.14 + h * 0.5;
            let b_mat = StandardMaterial::bismuth_crystal(nm, 0.11)
                .with_normal_map(metal_n)
                .with_normal_scale(0.18);
            scene.add_mesh_to(
                bismuth_grp,
                Mesh::new(BoxGeometry::new(w, h, w), b_mat)
                    .with_xyz(0.0, y, 0.0)
                    .with_rotation(Quat::from_rotation_y(yaw)),
            );
        }
        // Companion rounded bismuth cabochon catching full 0..90 deg Fresnel phase shift!
        scene.add_mesh(
            Mesh::new(
                SphereGeometry::new(0.19, 36),
                StandardMaterial::bismuth_crystal(355.0, 0.09),
            )
            .with_xyz(0.24, 0.90, 0.68),
        );

        // 4. Front-left plinth (`x = -2.25, z = 0.45`): Hydrocarbon Oil-Slick Obsidian Orbs!
        scene.add_mesh(
            Mesh::new(CylinderGeometry::new(0.86, 0.86, 0.62, 32), plinth_mat)
                .with_xyz(-2.25, 0.31, 0.45),
        );
        scene.add_mesh(
            Mesh::new(CylinderGeometry::new(0.90, 0.90, 0.045, 32), brass_trim)
                .with_xyz(-2.25, 0.63, 0.45),
        );
        scene.add_mesh(
            Mesh::new(
                SphereGeometry::new(0.48, 48),
                StandardMaterial::oil_slick(435.0, 0.05),
            )
            .with_xyz(-2.32, 1.13, 0.38),
        );
        scene.add_mesh(
            Mesh::new(
                SphereGeometry::new(0.27, 40),
                StandardMaterial::oil_slick(315.0, 0.06),
            )
            .with_xyz(-1.74, 0.92, 0.76),
        );

        // 5. Front-right plinth (`x = +2.25, z = 0.45`) + Floating Airy Soap Bubbles!
        scene.add_mesh(
            Mesh::new(CylinderGeometry::new(0.86, 0.86, 0.62, 32), plinth_mat)
                .with_xyz(2.25, 0.31, 0.45),
        );
        scene.add_mesh(
            Mesh::new(CylinderGeometry::new(0.90, 0.90, 0.045, 32), brass_trim)
                .with_xyz(2.25, 0.63, 0.45),
        );

        let bubble_specs = [
            (Vec3::new(2.22, 1.24, 0.42), 0.48_f32, 460.0_f32, 0.0_f32),
            (Vec3::new(1.66, 1.78, 0.68), 0.28, 340.0, 1.7),
            (Vec3::new(2.68, 1.94, 0.12), 0.23, 580.0, 3.3),
            (Vec3::new(-1.38, 1.95, 0.55), 0.24, 395.0, 4.8),
        ];
        for &(pos, radius, max_nm, phase) in &bubble_specs {
            let bubble_mat =
                StandardMaterial::soap_bubble().with_iridescence_thickness(180.0, max_nm);
            let nid = scene.add_mesh(
                Mesh::new(SphereGeometry::new(radius, 48), bubble_mat).with_position(pos),
            );
            self.bubble_nodes.push((nid, pos, phase));
        }

        self.scene = scene;
    }

    fn update_titanium_film(&mut self) {
        let mat = self.current_titanium_material(None);
        for &nid in &self.titanium_nodes {
            if let Some(m) = self.scene.material_mut(nid) {
                m.iridescence_ior = mat.iridescence_ior;
                m.iridescence_thickness_range = mat.iridescence_thickness_range;
            }
        }
    }
}

impl FeatureScene for SpectralMaterials {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !self.animate || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.time += dt.min(0.1);
        if let Some(grp) = self.sculpture_group
            && let Some(t) = self.scene.transform_mut(grp)
        {
            t.rotation = Quat::from_rotation_y(0.58 + self.time * 0.42);
        }
        for &(nid, base, phase) in &self.bubble_nodes {
            if let Some(t_mut) = self.scene.transform_mut(nid) {
                let t = self.time * 1.15 + phase;
                t_mut.position = base
                    + Vec3::new(
                        (t * 0.7).sin() * 0.05,
                        t.sin() * 0.09,
                        (t * 0.5).cos() * 0.05,
                    );
            }
        }
        self.scene.time = self.time;
    }

    fn is_animating(&self) -> bool {
        self.animate
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(match self.tone_index {
            1 => FeatureToneMapping::PbrNeutral,
            2 => FeatureToneMapping::Aces,
            _ => FeatureToneMapping::AgX,
        })
    }

    fn ssr(&self) -> Option<FeatureSsr> {
        Some(FeatureSsr {
            intensity: 0.75,
            max_distance: 16.0,
            max_roughness: 0.45,
            temporal: true,
        })
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::toggle("ms_ggx", "Turquin Multi-Scatter GGX", self.multi_scatter)
                .with_hint("Zero-extra-read split-sum energy compensation on rough gold & copper"),
            Control::slider(
                "film_nm",
                "Oxide film (nm)",
                self.film_nm,
                FILM_NM_RANGE.0,
                FILM_NM_RANGE.1,
            )
            .with_hint("Sweeps Belcour-Barla CIE XYZ Airy interference from 100 to 1200 nm"),
            Control::slider(
                "film_ior",
                "Film IOR",
                self.film_ior,
                FILM_IOR_RANGE.0,
                FILM_IOR_RANGE.1,
            )
            .with_hint("Refractive index of the thin dielectric oxide coating"),
            Control::choice("tonemap", "Tone mapping", TONE_CHOICES, self.tone_index),
            Control::toggle("animate", "Animate sculpture & bubbles", self.animate),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("ms_ggx", ControlInput::Toggle(on)) => {
                self.multi_scatter = on;
                self.scene.multi_scattering_ggx = on;
            }
            ("film_nm", ControlInput::Slider(v)) if v.is_finite() => {
                self.film_nm = v.clamp(FILM_NM_RANGE.0, FILM_NM_RANGE.1);
                self.update_titanium_film();
            }
            ("film_ior", ControlInput::Slider(v)) if v.is_finite() => {
                self.film_ior = v.clamp(FILM_IOR_RANGE.0, FILM_IOR_RANGE.1);
                self.update_titanium_film();
            }
            ("tonemap", ControlInput::Choice(idx)) if idx < TONE_CHOICES.len() => {
                self.tone_index = idx;
            }
            ("animate", ControlInput::Toggle(on)) => {
                self.animate = on;
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        let opd = 2.0 * self.film_ior * self.film_nm;
        vec![
            Readout::new("Film thickness", format!("{:.0} nm", self.film_nm)),
            Readout::new("Normal OPD", format!("{opd:.0} nm")),
            Readout::new(
                "Airy order",
                format!("m = 1..3 (~{:.1} waves)", opd / 550.0),
            ),
        ]
    }
}
