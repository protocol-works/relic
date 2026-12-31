//! Feature scene `wboit-impostors`: *Stained-Glass Pavilion & Octahedral Grove* — an open
//! travertine and dark-bronze botanical garden rotunda housing overlapping, physically
//! intersecting ruby, amber, and sapphire leaded stained-glass panels rendered with McGuire &
//! Bavoil (2013) Weighted Blended Order-Independent Transparency ([`OitMode::WeightedBlended`] vs
//! [`OitMode::Sorted`]), framed by a sunlit surrounding grove of hardware-instanced
//! hemioctahedral foliage impostors ([`OctahedralImpostor`] / [`relic_core::ImpostorAtlas`]).

mod assets;

use std::f32::consts::{FRAC_PI_3, PI, TAU};

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, AtmosphereConfig, BoxGeometry, ConeGeometry, CylinderGeometry, DirectionalLight,
    Fog, Group, HemisphereLight, Mesh, NodeId, OctahedralImpostor, OitMode, PlaneGeometry,
    PointLight, Scene, SphereGeometry, Sprite, StandardMaterial, Texture2D, TextureId,
    TorusGeometry, Transform,
};

use self::assets::{build_grove_instances, cached_procedural_textures, cached_stylized_tree_atlas};
use super::{
    AntiAliasing, Control, ControlInput, Detail, FeatureInfo, FeatureScene, FeatureToneMapping,
    Readout,
};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x16202c;
const PAVILION_Z: f32 = -1.6;
const RUBY_HEX: u32 = 0xee2448;
const AMBER_HEX: u32 = 0xf59e0b;
const SAPPHIRE_HEX: u32 = 0x2478f6;

const OPACITY_RANGE: (f32, f32) = (0.24, 0.88);
const PARALLAX_RANGE: (f32, f32) = (0.0, 1.25);
const TRANSLUCENCY_RANGE: (f32, f32) = (0.0, 0.95);
const DEFAULT_OPACITY: f32 = 0.62;
const DEFAULT_PARALLAX: f32 = 0.58;
const DEFAULT_TRANSLUCENCY: f32 = 0.38;

const GROVE_HIGH: usize = 180;
const GROVE_BALANCED: usize = 124;
const GROVE_LOW: usize = 72;

const OIT_OPTIONS: &[&str] = &["WBOIT (Order-Independent)", "Sorted Alpha"];
const BLEND_OPTIONS: &[&str] = &["Interpolated (3-Cell)", "Nearest Cell"];

fn stained_glass_material(
    hex: u32,
    opacity: f32,
    albedo_map: TextureId,
    normal_map: TextureId,
    uv_scale: [f32; 2],
) -> StandardMaterial {
    StandardMaterial::glass(hex, opacity)
        .with_roughness(0.11)
        .with_double_sided(true)
        .with_emissive(0.24)
        .with_albedo_map(albedo_map)
        .with_normal_map(normal_map)
        .with_normal_scale(0.65)
        .with_uv_scale(uv_scale[0], uv_scale[1])
}

#[derive(Clone, Copy, Debug)]
struct GlassPaneHandle {
    node: NodeId,
    hex: u32,
    opacity_scale: f32,
    uv_scale: [f32; 2],
}

/// Architectural garden pavilion with overlapping, intersecting ruby, amber, and sapphire
/// stained-glass screens ([`OitMode::WeightedBlended`] vs [`OitMode::Sorted`]) surrounded by a
/// hardware-instanced grove of baked [`OctahedralImpostor`] trees.
#[derive(Clone, Debug)]
pub struct WboitImpostorPavilion {
    scene: Scene,
    glass_core: Group,
    glass_panes: Vec<GlassPaneHandle>,
    glass_albedo_map: TextureId,
    glass_normal_map: TextureId,
    impostor_node: NodeId,
    tree_source_tris: usize,
    grove_count: usize,
    oit_choice: usize,
    blend_choice: usize,
    glass_opacity: f32,
    parallax_strength: f32,
    translucency: f32,
    spin_angle: f32,
    animate: bool,
}

impl Default for WboitImpostorPavilion {
    fn default() -> Self {
        Self::new()
    }
}

impl WboitImpostorPavilion {
    /// Registry metadata and home camera framing.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "wboit-impostors",
        title: "WBOIT & Impostors",
        summary: "An open travertine garden pavilion of intersecting ruby, amber, and sapphire \
                  stained-glass panels rendered with McGuire & Bavoil Weighted Blended OIT \
                  (zero orbit sort-popping), surrounded by 180 hardware-instanced hemioctahedral \
                  foliage impostors with 3-cell simplex barycentric blending and depth parallax.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 2.55, PAVILION_Z - 0.3),
            yaw: 0.26,
            pitch: 0.14,
            distance: 11.8,
            fov_y: 0.64,
        },
    };

    /// Builds the travertine pavilion, intersecting stained-glass sanctuary, and baked
    /// hemioctahedral impostor tree grove.
    #[must_use]
    pub fn new() -> Self {
        let sun_dir = Vec3::new(-0.50, 0.54, 0.68).normalize();
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_oit_mode(OitMode::WeightedBlended)
            .with_atmosphere(
                AtmosphereConfig::golden_hour()
                    .with_turbidity(2.6)
                    .with_rayleigh(1.35)
                    .with_mie_coefficient(0.0038)
                    .with_mie_directional_g(0.76)
                    .with_exposure(0.54),
            )
            .with_ambient_light(AmbientLight::new(0xcadcf4, 0.22))
            .with_hemisphere_light(HemisphereLight::new(0x90b8ec, 0x3b3524, 0.36))
            .with_directional_light(
                DirectionalLight::new(sun_dir, 2.25)
                    .with_color_hex(0xffe0b2)
                    .with_cast_shadow(true)
                    .with_csm(3, 72.0),
            )
            .with_fog(Fog::new(0xc7baa0, 34.0, 118.0));
        scene.studio_fill_intensity = 0.0;

        let [(trav_a, trav_n), (mead_a, mead_n), (glass_a, glass_n)] = cached_procedural_textures();
        let (trav_alb_id, trav_nrm_id) = (
            scene.add_texture(trav_a.clone()),
            scene.add_texture(trav_n.clone()),
        );
        let (mead_alb_id, mead_nrm_id) = (
            scene.add_texture(mead_a.clone()),
            scene.add_texture(mead_n.clone()),
        );
        let (glass_albedo_map, glass_normal_map) = (
            scene.add_texture(glass_a.clone()),
            scene.add_texture(glass_n.clone()),
        );

        let travertine = StandardMaterial::dielectric_hex(0xffffff, 0.72)
            .with_albedo_map(trav_alb_id)
            .with_normal_map(trav_nrm_id)
            .with_normal_scale(0.95);
        let meadow = StandardMaterial::dielectric_hex(0xffffff, 0.90)
            .with_albedo_map(mead_alb_id)
            .with_normal_map(mead_nrm_id)
            .with_normal_scale(0.90)
            .with_uv_scale(28.0, 28.0);
        let bronze = StandardMaterial::from_hex(0x5c4632)
            .with_metallic(0.86)
            .with_roughness(0.30);
        let gilded_brass = StandardMaterial::from_hex(0xd6a64c)
            .with_metallic(0.92)
            .with_roughness(0.22);

        scene.add_mesh(
            Mesh::new(PlaneGeometry::new(170.0, 170.0), meadow)
                .with_name("GardenMeadow")
                .with_xyz(0.0, -0.02, -16.0),
        );
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(3.4, 0.08, 9.8),
                travertine.with_uv_scale(1.8, 5.2),
            )
            .with_name("PromenadeWalkway")
            .with_xyz(0.0, 0.01, 4.9),
        );
        for (side_idx, sx) in [-1.76_f32, 1.76_f32].into_iter().enumerate() {
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.12, 0.11, 9.8), bronze)
                    .with_name(format!("PromenadeCurb_{side_idx}"))
                    .with_xyz(sx, 0.03, 4.9),
            );
        }
        for (name, r_top, r_bot, h, y, uv) in [
            ("PlinthStepLower", 4.65, 4.80, 0.24, 0.12, [5.5, 0.4]),
            ("PlinthStepUpper", 4.05, 4.18, 0.26, 0.37, [4.8, 0.4]),
            ("RotundaDais", 2.65, 2.75, 0.16, 0.58, [3.2, 0.3]),
        ] {
            scene.add_mesh(
                Mesh::new(
                    CylinderGeometry::new(r_top, r_bot, h, 36),
                    travertine.with_uv_scale(uv[0], uv[1]),
                )
                .with_name(name)
                .with_xyz(0.0, y, PAVILION_Z),
            );
        }

        let col_radius = 3.52_f32;
        for i in 0..6_usize {
            let theta = (i as f32 + 0.5) * FRAC_PI_3;
            let (cx, cz) = (
                col_radius * theta.sin(),
                PAVILION_Z + col_radius * theta.cos(),
            );
            for (part, geom, y) in [
                (
                    "Base",
                    Mesh::new(
                        BoxGeometry::new(0.68, 0.28, 0.68),
                        travertine.with_uv_scale(0.6, 0.3),
                    ),
                    0.64,
                ),
                (
                    "Shaft",
                    Mesh::new(
                        CylinderGeometry::new(0.22, 0.26, 3.36, 20),
                        travertine.with_uv_scale(1.1, 1.8),
                    ),
                    2.46,
                ),
                (
                    "Cap",
                    Mesh::new(
                        BoxGeometry::new(0.72, 0.24, 0.72),
                        travertine.with_uv_scale(0.6, 0.3),
                    ),
                    4.26,
                ),
            ] {
                scene.add_mesh(
                    geom.with_name(format!("PavilionCol{part}_{i}"))
                        .with_xyz(cx, y, cz),
                );
            }
            let rib_start = Vec3::new(cx, 4.52, cz);
            let rib_end = Vec3::new(0.78 * theta.sin(), 5.68, PAVILION_Z + 0.78 * theta.cos());
            let rib_vec = rib_end - rib_start;
            let rib_len = rib_vec.length();
            let rib_rot = Quat::from_rotation_arc(Vec3::Z, rib_vec / rib_len);
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(0.11, 0.13, rib_len), bronze)
                    .with_name(format!("DomeBronzeRib_{i}"))
                    .with_position((rib_start + rib_end) * 0.5)
                    .with_rotation(rib_rot),
            );
        }

        let flat_ring = Quat::from_rotation_x(PI * 0.5);
        scene.add_mesh(
            Mesh::new(
                TorusGeometry::new(col_radius, 0.24, 16, 48),
                travertine.with_uv_scale(8.0, 0.8),
            )
            .with_name("PavilionEntablatureRing")
            .with_xyz(0.0, 4.48, PAVILION_Z)
            .with_rotation(flat_ring),
        );
        scene.add_mesh(
            Mesh::new(TorusGeometry::new(0.78, 0.08, 12, 32), bronze)
                .with_name("PavilionOculusRing")
                .with_xyz(0.0, 5.72, PAVILION_Z)
                .with_rotation(flat_ring),
        );
        scene.add_mesh(
            Mesh::new(ConeGeometry::new(0.26, 0.85, 16), gilded_brass)
                .with_name("PavilionFinial")
                .with_xyz(0.0, 6.22, PAVILION_Z),
        );

        let lantern_glow = StandardMaterial::emissive_hex(0xffc468, 4.2);
        for (i, side) in [-1.0_f32, 1.0_f32].into_iter().enumerate() {
            let (lx, lz) = (side * 2.55, 3.55);
            scene.add_mesh(
                Mesh::new(
                    BoxGeometry::new(0.54, 0.86, 0.54),
                    travertine.with_uv_scale(0.5, 0.8),
                )
                .with_name(format!("GardenLanternPedestal_{i}"))
                .with_xyz(lx, 0.43, lz),
            );
            scene.add_mesh(
                Mesh::new(CylinderGeometry::new(0.24, 0.26, 0.08, 16), bronze)
                    .with_name(format!("GardenLanternBase_{i}"))
                    .with_xyz(lx, 0.90, lz),
            );
            scene.add_mesh(
                Mesh::new(SphereGeometry::new(0.17, 16), lantern_glow)
                    .with_name(format!("GardenLanternBulb_{i}"))
                    .with_xyz(lx, 1.09, lz)
                    .with_cast_shadow(false),
            );
            scene.add_mesh(
                Mesh::new(ConeGeometry::new(0.26, 0.22, 16), bronze)
                    .with_name(format!("GardenLanternCap_{i}"))
                    .with_xyz(lx, 1.33, lz),
            );
        }
        let _ = scene.add_point_light(PointLight::new(
            Vec3::new(0.0, 2.55, PAVILION_Z),
            0xffca7a,
            4.2,
            9.5,
        ));

        let glass_core = scene.add_group(
            "StainedGlassCore",
            Transform::from_xyz(0.0, 0.66, PAVILION_Z),
        );
        let mut glass_panes = Vec::with_capacity(12);

        for (name, yaw, hex, opacity_scale) in [
            ("RubyStarScreen", 0.18_f32, RUBY_HEX, 1.0_f32),
            ("AmberStarScreen", 0.18 + FRAC_PI_3, AMBER_HEX, 0.96_f32),
            (
                "SapphireStarScreen",
                0.18 + 2.0 * FRAC_PI_3,
                SAPPHIRE_HEX,
                1.0_f32,
            ),
        ] {
            let rot = Quat::from_rotation_y(yaw);
            let uv_scale = [1.35, 1.45];
            let mat = stained_glass_material(
                hex,
                DEFAULT_OPACITY * opacity_scale,
                glass_albedo_map,
                glass_normal_map,
                uv_scale,
            );
            let node = scene.add_mesh_to(
                glass_core,
                Mesh::new(BoxGeometry::new(2.86, 2.94, 0.044), mat)
                    .with_name(name)
                    .with_xyz(0.0, 1.54, 0.0)
                    .with_rotation(rot)
                    .with_cast_shadow(false),
            );
            glass_panes.push(GlassPaneHandle {
                node,
                hex,
                opacity_scale,
                uv_scale,
            });
            for (bar, offset, size) in [
                ("Top", Vec3::new(0.0, 3.04, 0.0), [2.98, 0.075, 0.085]),
                ("Bot", Vec3::new(0.0, 0.04, 0.0), [2.98, 0.075, 0.085]),
                ("Left", Vec3::new(-1.46, 1.54, 0.0), [0.075, 3.06, 0.085]),
                ("Right", Vec3::new(1.46, 1.54, 0.0), [0.075, 3.06, 0.085]),
            ] {
                scene.add_mesh_to(
                    glass_core,
                    Mesh::new(BoxGeometry::new(size[0], size[1], size[2]), bronze)
                        .with_name(format!("{name}_{bar}"))
                        .with_position(rot * offset)
                        .with_rotation(rot),
                );
            }
        }

        let wing_colors = [
            SAPPHIRE_HEX,
            RUBY_HEX,
            AMBER_HEX,
            SAPPHIRE_HEX,
            RUBY_HEX,
            AMBER_HEX,
        ];
        for (i, &hex) in wing_colors.iter().enumerate() {
            let theta = (i as f32) * FRAC_PI_3 + 0.52;
            let pos = Vec3::new(2.02 * theta.sin(), 1.44, 2.02 * theta.cos());
            let rot = Quat::from_rotation_y(theta + 0.38);
            let (uv_scale, opacity_scale) = ([0.95, 1.25], 0.88);
            let mat = stained_glass_material(
                hex,
                DEFAULT_OPACITY * opacity_scale,
                glass_albedo_map,
                glass_normal_map,
                uv_scale,
            );
            let node = scene.add_mesh_to(
                glass_core,
                Mesh::new(BoxGeometry::new(1.52, 2.42, 0.038), mat)
                    .with_name(format!("OuterGlassWing_{i}"))
                    .with_position(pos)
                    .with_rotation(rot)
                    .with_cast_shadow(false),
            );
            glass_panes.push(GlassPaneHandle {
                node,
                hex,
                opacity_scale,
                uv_scale,
            });
            scene.add_mesh_to(
                glass_core,
                Mesh::new(BoxGeometry::new(1.60, 0.07, 0.08), bronze)
                    .with_name(format!("OuterGlassCap_{i}"))
                    .with_position(pos + Vec3::new(0.0, 1.24, 0.0))
                    .with_rotation(rot),
            );
        }

        for (i, hex) in [AMBER_HEX, SAPPHIRE_HEX, RUBY_HEX].into_iter().enumerate() {
            let rot = Quat::from_rotation_y((i as f32) * (TAU / 3.0) + 0.42)
                * Quat::from_rotation_x(0.56);
            let (uv_scale, opacity_scale) = ([1.0, 1.0], 0.82);
            let mat = stained_glass_material(
                hex,
                DEFAULT_OPACITY * opacity_scale,
                glass_albedo_map,
                glass_normal_map,
                uv_scale,
            );
            let node = scene.add_mesh_to(
                glass_core,
                Mesh::new(BoxGeometry::new(1.85, 1.45, 0.036), mat)
                    .with_name(format!("ClerestoryGlassPetal_{i}"))
                    .with_xyz(0.0, 3.28, 0.0)
                    .with_rotation(rot)
                    .with_cast_shadow(false),
            );
            glass_panes.push(GlassPaneHandle {
                node,
                hex,
                opacity_scale,
                uv_scale,
            });
        }

        let mist_tex = scene.add_texture(Texture2D::radial_glow(64, 0xffe4b2, 2.3));
        scene.add_sprite(
            Sprite::from_hex(2.4, 2.4, 0xffdfa8, 0.24)
                .with_texture(mist_tex)
                .with_xyz(0.0, 2.25, PAVILION_Z),
        );

        let (tree_atlas, tree_source_tris) = cached_stylized_tree_atlas();
        let grove_instances = build_grove_instances(GROVE_HIGH);
        let grove_count = grove_instances.len();
        let impostor_node = scene.add_impostor(
            OctahedralImpostor::new(tree_atlas, grove_instances)
                .with_name("GardenOctahedralGrove")
                .with_alpha_cutoff(0.36)
                .with_parallax_strength(DEFAULT_PARALLAX)
                .with_depth_scale(1.0)
                .with_roughness(0.76)
                .with_translucency(DEFAULT_TRANSLUCENCY)
                .with_blend_views(true),
        );

        Self {
            scene,
            glass_core,
            glass_panes,
            glass_albedo_map,
            glass_normal_map,
            impostor_node,
            tree_source_tris,
            grove_count,
            oit_choice: 0,
            blend_choice: 0,
            glass_opacity: DEFAULT_OPACITY,
            parallax_strength: DEFAULT_PARALLAX,
            translucency: DEFAULT_TRANSLUCENCY,
            spin_angle: 0.0,
            animate: false,
        }
    }

    fn sync_oit_mode(&mut self) {
        self.scene.set_oit_mode(if self.oit_choice == 0 {
            OitMode::WeightedBlended
        } else {
            OitMode::Sorted
        });
    }

    fn sync_glass_materials(&mut self) {
        let (alb, nrm, base_opacity) = (
            self.glass_albedo_map,
            self.glass_normal_map,
            self.glass_opacity,
        );
        for pane in &self.glass_panes {
            let alpha = (base_opacity * pane.opacity_scale).clamp(0.08, 0.96);
            if let Some(entry) = self.scene.mesh_mut(pane.node) {
                entry.material = stained_glass_material(pane.hex, alpha, alb, nrm, pane.uv_scale);
            }
        }
    }

    fn sync_impostor_params(&mut self) {
        let (blend_views, parallax, translucency) = (
            self.blend_choice == 0,
            self.parallax_strength,
            self.translucency,
        );
        if let Some(entry) = self.scene.impostor_mut(self.impostor_node) {
            entry.blend_views = blend_views;
            entry.parallax_strength = parallax;
            entry.translucency = translucency;
        }
    }
}

impl FeatureScene for WboitImpostorPavilion {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !self.animate || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let clamped = dt.min(0.1);
        self.scene.time += clamped;
        self.spin_angle = (self.spin_angle + clamped * 0.36) % TAU;
        if let Some(tf) = self.scene.graph_mut().transform_mut(self.glass_core) {
            tf.rotation = Quat::from_rotation_y(self.spin_angle);
        }
    }

    fn is_animating(&self) -> bool {
        self.animate
    }

    fn set_detail(&mut self, detail: Detail) {
        let target = match detail {
            Detail::Low => GROVE_LOW,
            Detail::Balanced => GROVE_BALANCED,
            Detail::High => GROVE_HIGH,
        };
        let instances = build_grove_instances(target);
        self.grove_count = instances.len();
        if let Some(entry) = self.scene.impostor_mut(self.impostor_node) {
            entry.instances = instances;
        }
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn anti_aliasing(&self) -> Option<AntiAliasing> {
        Some(AntiAliasing::Fxaa)
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::choice(
                "oit-mode",
                "Transparency Mode",
                OIT_OPTIONS,
                self.oit_choice,
            )
            .with_hint("McGuire-Bavoil WBOIT MRT vs centroid-sorted alpha blending"),
            Control::choice(
                "oct-blend",
                "Octahedral Blend",
                BLEND_OPTIONS,
                self.blend_choice,
            )
            .with_hint("3-cell simplex barycentric view blend vs nearest single-tile view"),
            Control::slider(
                "glass-opacity",
                "Stained-Glass Opacity",
                self.glass_opacity,
                OPACITY_RANGE.0,
                OPACITY_RANGE.1,
            ),
            Control::slider(
                "parallax",
                "Impostor Parallax",
                self.parallax_strength,
                PARALLAX_RANGE.0,
                PARALLAX_RANGE.1,
            ),
            Control::slider(
                "translucency",
                "Foliage Translucency",
                self.translucency,
                TRANSLUCENCY_RANGE.0,
                TRANSLUCENCY_RANGE.1,
            ),
            Control::toggle("animate", "Rotate Glass Core", self.animate)
                .with_hint("Slowly turns the intersecting stained-glass star across depth planes"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("oit-mode", ControlInput::Choice(idx)) if idx < OIT_OPTIONS.len() => {
                self.oit_choice = idx;
                self.sync_oit_mode();
            }
            ("oct-blend", ControlInput::Choice(idx)) if idx < BLEND_OPTIONS.len() => {
                self.blend_choice = idx;
                self.sync_impostor_params();
            }
            ("glass-opacity", ControlInput::Slider(v)) if v.is_finite() => {
                self.glass_opacity = v.clamp(OPACITY_RANGE.0, OPACITY_RANGE.1);
                self.sync_glass_materials();
            }
            ("parallax", ControlInput::Slider(v)) if v.is_finite() => {
                self.parallax_strength = v.clamp(PARALLAX_RANGE.0, PARALLAX_RANGE.1);
                self.sync_impostor_params();
            }
            ("translucency", ControlInput::Slider(v)) if v.is_finite() => {
                self.translucency = v.clamp(TRANSLUCENCY_RANGE.0, TRANSLUCENCY_RANGE.1);
                self.sync_impostor_params();
            }
            ("animate", ControlInput::Toggle(on)) => {
                self.animate = on;
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        let impostor_tris = self.grove_count * 2;
        let saved_tris = self.grove_count * self.tree_source_tris;
        vec![
            Readout::new(
                "OIT Targets",
                if self.scene.oit_mode().is_weighted_blended() {
                    "Rgba16F + R8Unorm"
                } else {
                    "Off (0 MB VRAM)"
                },
            ),
            Readout::new(
                "Grove Draws",
                format!("1 ({} trees, {} tris)", self.grove_count, impostor_tris),
            ),
            Readout::new(
                "Mesh Equiv.",
                format!("{:.1}K source tris", saved_tris as f64 / 1_000.0),
            ),
            Readout::new("Oct Atlas", "8x8 Hemi (512x512)"),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pavilion_toggles_oit_mode_octahedral_blend_and_detail_cleanly() {
        let mut demo = WboitImpostorPavilion::new();
        assert_eq!(demo.scene().oit_mode(), OitMode::WeightedBlended);
        assert!(!demo.is_animating());
        assert_eq!(demo.glass_panes.len(), 12);
        assert_eq!(demo.scene().impostors().len(), 1);
        assert!(demo.scene().impostors()[0].blend_views);
        assert!(demo.grove_count >= 150);

        demo.apply("oit-mode", ControlInput::Choice(1));
        assert_eq!(demo.scene().oit_mode(), OitMode::Sorted);
        demo.apply("oit-mode", ControlInput::Choice(0));
        assert_eq!(demo.scene().oit_mode(), OitMode::WeightedBlended);

        demo.apply("oct-blend", ControlInput::Choice(1));
        assert!(!demo.scene().impostors()[0].blend_views);
        demo.apply("oct-blend", ControlInput::Choice(0));
        assert!(demo.scene().impostors()[0].blend_views);

        let high_count = demo.grove_count;
        demo.set_detail(Detail::Low);
        assert!(demo.grove_count < high_count);
        assert_eq!(
            demo.scene().impostors()[0].instances.len(),
            demo.grove_count
        );

        demo.apply("animate", ControlInput::Toggle(true));
        assert!(demo.is_animating());
        demo.step(0.5);
        assert!(demo.spin_angle > 0.0);
    }
}
