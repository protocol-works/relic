//! Unified Scene 5 (`Tier 3 Studio`) composition shared 1:1 across `examples/demo` and
//! `examples/rune-embed`.
//!
//! Showcases every Tier 3 capability in a single interactive studio:
//! * **HDR Image-Based Lighting & Skybox**: live switcher across [`Tier3EnvPreset::SunsetSky`],
//!   [`Tier3EnvPreset::StudioSoftbox`] (round-tripped through Radiance `.hdr` `32-bit_rle_rgbe`
//!   [`write_hdr`] → [`parse_hdr`]!), and [`Tier3EnvPreset::NebulaStudio`], plus live
//!   `0.0..=1.0` skybox mip blur.
//! * **Extended `PhysicalMaterial` Lineup**: automotive flake **Clearcoat Lacquer** torus-knot
//!   sculpture, **Refractive Crown-Glass Sphere (`IOR = 1.52`)** and **Faceted Brilliant Diamond
//!   Prism (`IOR = 2.42`)** positioned in front of a high-contrast optical calibration mural,
//!   retro-reflective **Royal Velvet Sheen** capsule, **AO-mapped** architectural pedestal stage,
//!   and an **Alpha-Cutout Filigree Lattice** casting perforated shadows.
//! * **3-Cascade CSM Directional Sun + 6-Face Omnidirectional `PointLight` Lantern** (`9` shadow
//!   tiles inside the `16`-tile `4096×4096` shadow atlas).
//! * **BVH-Accelerated `DecalGeometry` Projection**: radial Relic-gold compass emblem projected
//!   conformally onto a curved obsidian-bronze sphere inside a movable hero [`Group`].
//! * **Interactive 3D `TransformControls` Gizmo + Gold Selection Outlines + 2D HUD Anchors**:
//!   click any hero object (or its 2D anchor badge) to attach the RGB 3D gizmo (`Translate` /
//!   `Rotate` / `Scale` in `World` / `Local` space), stamp a crisp gold silhouette outline,
//!   toggle [`BoxHelper`] / [`LightHelper`] / [`BvhHelper`] wireframes, and project 3D-to-2D
//!   screen anchors with automatic line-of-sight occlusion dimming.

use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::sync::Arc;

use relic_core::glam::{Mat4, Quat, Vec2, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, BoxHelper, BvhHelper, Camera, CapsuleGeometry, CylinderGeometry,
    DecalGeometry, DecalProjector, DirectionalLight, EnvironmentConfig, EnvironmentMap, GizmoAxis,
    GizmoMode, GizmoSpace, Group, HemisphereLight, LightHelper, LineSegments, LineVertexData, Mesh,
    MeshData, NodeId, PhysicalMaterial, PointLight, Ray, Scene, SphereGeometry, StandardMaterial,
    Texture2D, TextureId, TorusGeometry, Transform, TransformControls, Vertex, parse_hdr,
    write_hdr,
};

/// Deep twilight studio fallback clear color (`0x06080f`) when skybox rendering is disabled.
pub const TIER3_BG_HEX: u32 = 0x06080f;

/// Default skybox mip blur factor (`0.08`) keeping sunset horizon & studio reflections crisp.
pub const DEFAULT_SKYBOX_BLUR: f32 = 0.08;

/// HDR equirectangular environment preset selectable in [`Tier3Studio`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Tier3EnvPreset {
    /// Analytical Rayleigh + Mie sunset sky with blazing HDR solar disc (`~18.5` linear radiance).
    #[default]
    SunsetSky,
    /// Photographic 3-point softbox cyclorama round-tripped through Radiance `.hdr` (`RGBE`).
    StudioSoftbox,
    /// Deep-space obsidian studio with gold, cyan, and magenta HDR light ribbons & starfield.
    NebulaStudio,
}

impl Tier3EnvPreset {
    /// All three environment presets in UI pill order.
    pub const ALL: [Self; 3] = [Self::SunsetSky, Self::StudioSoftbox, Self::NebulaStudio];

    /// Compact display title for HUD pills and console logs.
    pub const fn label(self) -> &'static str {
        match self {
            Self::SunsetSky => "Sunset",
            Self::StudioSoftbox => "Softbox",
            Self::NebulaStudio => "Nebula",
        }
    }

    /// Full descriptive title for status readouts.
    pub const fn full_name(self) -> &'static str {
        match self {
            Self::SunsetSky => "Sunset Sky HDR",
            Self::StudioSoftbox => "Studio Softbox (.hdr)",
            Self::NebulaStudio => "Nebula Studio HDR",
        }
    }

    /// Advances cyclically to the next environment preset.
    pub const fn next(self) -> Self {
        match self {
            Self::SunsetSky => Self::StudioSoftbox,
            Self::StudioSoftbox => Self::NebulaStudio,
            Self::NebulaStudio => Self::SunsetSky,
        }
    }

    const fn index(self) -> usize {
        match self {
            Self::SunsetSky => 0,
            Self::StudioSoftbox => 1,
            Self::NebulaStudio => 2,
        }
    }
}

/// Metadata for a selectable hero object in [`Tier3Studio`].
#[derive(Clone, Copy, Debug)]
pub struct Tier3HeroItem {
    /// Scene node or [`Group`] controlled by [`TransformControls`] and outlined when selected.
    pub node: NodeId,
    /// Display title shown in the inspector card and 2D viewport anchor pill.
    pub name: &'static str,
    /// Compact material badge (`"Clearcoat"`, `"IOR 1.52"`, `"IOR 2.42"`, `"Sheen"`, `"Decal"`, `"Cutout"`).
    pub badge: &'static str,
    /// One-line physical shader breakdown shown in the right-hand HUD card.
    pub summary: &'static str,
    /// Local-space anchor offset above the hero object projected by [`Scene::project_node_anchor`].
    pub anchor_offset: Vec3,
    /// Initial local transform for deterministic reset.
    pub home_transform: Transform,
}

/// Projected 2D HUD anchor badge returned by [`Tier3Studio::project_anchors`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tier3AnchorPin {
    /// Index into [`Tier3Studio::heroes`] (`None` for the backstage occlusion reference marker).
    pub hero_index: Option<usize>,
    /// Scene node owning this anchor.
    pub node: NodeId,
    /// Short title displayed inside the floating 2D Rune pill.
    pub label: &'static str,
    /// Secondary material / status tag.
    pub badge: &'static str,
    /// Logical `[x, y]` viewport coordinates in pixels (`(0, 0)` = top-left).
    pub screen: [f32; 2],
    /// Camera-to-anchor world-space distance.
    pub distance: f32,
    /// `true` when an opaque scene surface blocks line-of-sight from `camera.eye` to the anchor.
    pub occluded: bool,
    /// `true` when this anchor corresponds to the currently selected hero object.
    pub selected: bool,
}

/// Unified Scene 5 (`Tier 3 Studio`) state controller.
pub struct Tier3Studio {
    /// Live 3D [`Scene`] rendered by `demo` and `rune-embed`.
    pub scene: Scene,
    /// Interactive 3D RGB [`TransformControls`] gizmo controller.
    pub gizmo: TransformControls,
    env_maps: [Arc<EnvironmentMap>; 3],
    env_preset: Tier3EnvPreset,
    skybox_blur: f32,
    env_intensity: f32,
    hdr_roundtrip_ok: bool,
    heroes: Vec<Tier3HeroItem>,
    selected_hero: Option<usize>,
    hovered_hero: Option<usize>,
    outline_enabled: bool,
    show_helpers: bool,
    show_anchors: bool,
    lantern_orb_node: NodeId,
    occluded_ref_node: NodeId,
    bvh_target_mesh: Arc<MeshData>,
    bvh_target_node: NodeId,
    helpers_group: Group,
    helper_line_nodes: [NodeId; 4],
}

impl Default for Tier3Studio {
    fn default() -> Self {
        Self::new()
    }
}

impl Tier3Studio {
    /// Constructs the deterministic Tier 3 Studio scene, verifies Radiance `.hdr` (`RGBE`)
    /// encoding/decoding round-trip fidelity, selects the Clearcoat Torus-Knot hero, and attaches
    /// [`TransformControls`].
    pub fn new() -> Self {
        let sun_dir = Vec3::new(-0.52, 0.34, -0.78).normalize();
        let sunset_map = Arc::new(EnvironmentMap::sunset_sky(128, 64, sun_dir));

        // Encode Studio Softbox into Radiance `.hdr` (`FORMAT=32-bit_rle_rgbe`) and decode via
        // `parse_hdr` so Scene 5 exercises end-to-end `.hdr` asset ingestion in production.
        let raw_softbox = EnvironmentMap::studio_softbox(128, 64);
        let hdr_bytes = write_hdr(&raw_softbox);
        let (softbox_map, hdr_roundtrip_ok) = match parse_hdr(&hdr_bytes) {
            Ok(decoded) => {
                let sample_a = raw_softbox.sample_uv(0.35, 0.22);
                let sample_b = decoded.sample_uv(0.35, 0.22);
                let close = decoded.width() == 128
                    && decoded.height() == 64
                    && (sample_a[0] - sample_b[0]).abs() < 0.12;
                (Arc::new(decoded), close)
            }
            Err(_) => (Arc::new(raw_softbox), false),
        };
        let nebula_map = Arc::new(EnvironmentMap::nebula_studio(128, 64));
        let env_maps = [sunset_map, softbox_map, nebula_map];

        let env_cfg = EnvironmentConfig::from_arc(Arc::clone(&env_maps[0]))
            .with_intensity(1.15)
            .with_skybox(true)
            .with_background_blur(DEFAULT_SKYBOX_BLUR)
            .with_background_intensity(1.05);

        let mut scene = Scene::new()
            .with_background(TIER3_BG_HEX)
            .with_ambient_light(AmbientLight::new(0x1e2638, 0.08))
            .with_hemisphere_light(HemisphereLight::new(0x9dc4ff, 0x2a1f18, 0.16))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(-0.52, 0.78, 0.36), 2.35)
                    .with_color_hex(0xfff1d6)
                    .with_csm(3, 42.0),
            )
            .with_environment(env_cfg);

        // Shadow-casting 6-face omnidirectional warm lantern + cool cyan rim fill light.
        let lantern_pos = Vec3::new(0.20, 2.58, 1.45);
        scene.add_point_light(
            PointLight::new(lantern_pos, 0xffb347, 5.4, 13.5).with_cast_shadow(true),
        );
        scene.add_point_light(PointLight::new(
            Vec3::new(-3.8, 2.2, -1.6),
            0x38bdf8,
            2.6,
            11.0,
        ));

        let stage_albedo = scene.add_texture(build_stage_stone_albedo(128));
        let stage_ao = scene.add_texture(build_stage_cavity_ao_map(128));
        let mural_tex = scene.add_texture(build_refraction_mural_texture(256, 128));
        let lattice_tex = scene.add_texture(build_cutout_lattice_texture(192));
        let decal_tex = scene.add_texture(build_gold_emblem_decal_texture(192));

        // 1. AO-mapped stepped architectural stage floor & hero pedestals.
        build_pedestal_stage(&mut scene, stage_albedo, stage_ao);

        // 2. High-contrast optical refraction backdrop mural directly behind Glass & Diamond heroes,
        //    plus a backstage calibration totem behind the opaque mural to demonstrate 2D anchor
        //    line-of-sight occlusion dimming (`occluded == true`).
        let occluded_ref_node = build_refraction_backdrop(&mut scene, mural_tex);

        // 3. Glowing physical lantern fixture at `lantern_pos`.
        let lantern_orb_node = scene.add_mesh(
            Mesh::new(
                SphereGeometry::new(0.14, 20),
                StandardMaterial::emissive_hex(0xffbe5c, 3.2),
            )
            .with_name("Omnidirectional Lantern")
            .with_position(lantern_pos)
            .with_cast_shadow(false)
            .with_pickable(false),
        );

        // 4. Six selectable Tier-3 PhysicalMaterial & Decal hero objects.
        let mut heroes = Vec::with_capacity(6);

        // Hero 0: Clearcoat Metallic-Flake Torus-Knot Sculpture (selected by default!).
        let knot_mesh = Arc::new(build_torus_knot_mesh(0.52, 0.16, 136, 22));
        let hero0_tf = Transform::from_xyz(-3.05, 1.38, 0.25)
            .with_rotation(Quat::from_rotation_y(0.32) * Quat::from_rotation_x(0.18));
        let hero0_node = scene.add_mesh(
            Mesh::new(
                relic_core::Geometry::Custom(Arc::clone(&knot_mesh)),
                PhysicalMaterial::clearcoat_paint(0xdc2626, 0.36, 0.04),
            )
            .with_name("Clearcoat Knot")
            .with_transform(hero0_tf),
        );
        heroes.push(Tier3HeroItem {
            node: hero0_node,
            name: "Clearcoat Knot",
            badge: "Clearcoat 1.0",
            summary: "Metallic crimson flake (rough 0.36) + IOR 1.5 gloss coat (rough 0.04)",
            anchor_offset: Vec3::new(0.0, 0.90, 0.0),
            home_transform: hero0_tf,
        });

        // Hero 1: Refractive Crown-Glass Sphere (`IOR = 1.52`) in front of striped mural.
        let hero1_tf = Transform::from_xyz(-0.55, 1.32, 0.45);
        let hero1_node = scene.add_mesh(
            Mesh::new(
                SphereGeometry::new(0.72, 44),
                PhysicalMaterial::refractive_glass(0xf0f9ff, 1.52, 0.04).with_thickness(1.35),
            )
            .with_name("Refractive Glass")
            .with_transform(hero1_tf),
        );
        heroes.push(Tier3HeroItem {
            node: hero1_node,
            name: "Refractive Glass",
            badge: "IOR 1.52",
            summary: "Screen-space Snell refraction (transmission 0.96, thickness 1.35)",
            anchor_offset: Vec3::new(0.0, 0.94, 0.0),
            home_transform: hero1_tf,
        });

        // Hero 2: Faceted Brilliant Diamond Prism (`IOR = 2.42`) in front of striped mural.
        let diamond_mesh = build_faceted_diamond_mesh(0.68, 1.08, 10);
        let hero2_tf = Transform::from_xyz(0.92, 1.32, 0.45)
            .with_rotation(Quat::from_rotation_z(-0.14) * Quat::from_rotation_y(0.40));
        let hero2_node = scene.add_mesh(
            Mesh::new(
                relic_core::Geometry::custom(diamond_mesh),
                PhysicalMaterial::diamond().with_thickness(1.75),
            )
            .with_name("Diamond Prism")
            .with_transform(hero2_tf),
        );
        heroes.push(Tier3HeroItem {
            node: hero2_node,
            name: "Diamond Prism",
            badge: "IOR 2.42",
            summary: "High-dispersion diamond prism (transmission 0.98, clearcoat 1.0)",
            anchor_offset: Vec3::new(0.0, 0.88, 0.0),
            home_transform: hero2_tf,
        });

        // Hero 3: Retro-Reflective Royal Velvet Sheen Capsule.
        let hero3_tf = Transform::from_xyz(2.12, 0.96, 1.12)
            .with_rotation(Quat::from_rotation_z(0.16) * Quat::from_rotation_x(-0.12));
        let hero3_node = scene.add_mesh(
            Mesh::new(
                CapsuleGeometry::new(0.42, 0.64, 16, 32),
                PhysicalMaterial::velvet(0x4c1d95, 0xf5d0fe, 0.44),
            )
            .with_name("Velvet Capsule")
            .with_transform(hero3_tf),
        );
        heroes.push(Tier3HeroItem {
            node: hero3_node,
            name: "Velvet Capsule",
            badge: "Sheen 1.0",
            summary: "Charlie cloth sheen lobe (base 0x4c1d95, orchid grazing sheen)",
            anchor_offset: Vec3::new(0.0, 0.94, 0.0),
            home_transform: hero3_tf,
        });

        // Hero 4: Obsidian-Bronze Sphere + BVH-Projected Gold Compass Emblem Decal inside one Group.
        let sphere_mesh_data = Arc::new(SphereGeometry::new(0.60, 36).to_mesh_data());
        let projector = DecalProjector::new(
            Vec3::new(0.10, 0.14, 0.60),
            Vec3::new(0.16, 0.22, 1.0).normalize(),
            Vec3::Y,
            Vec3::new(0.82, 0.82, 0.52),
        )
        .with_roll(0.24)
        .with_normal_offset(0.004);
        let decal_geom = DecalGeometry::project(&sphere_mesh_data, Mat4::IDENTITY, &projector);

        let hero4_tf = Transform::from_xyz(-1.88, 0.72, 1.46);
        let hero4_group = scene.add_group("Projected Decal Sphere", hero4_tf);
        let bvh_target_node = scene.add_mesh_to(
            hero4_group,
            Mesh::new(
                relic_core::Geometry::Custom(Arc::clone(&sphere_mesh_data)),
                StandardMaterial::new([0.045, 0.048, 0.062], 0.35, 0.28).with_clearcoat(0.65, 0.08),
            )
            .with_name("Decal Host Sphere"),
        );
        scene.add_mesh_to(
            hero4_group,
            Mesh::new(
                decal_geom,
                StandardMaterial::gold()
                    .with_albedo_map(decal_tex)
                    .with_alpha_cutoff(0.35),
            )
            .with_name("Gold Compass Decal")
            .with_cast_shadow(false),
        );
        heroes.push(Tier3HeroItem {
            node: hero4_group,
            name: "Projected Decal",
            badge: "BVH Decal",
            summary: "Sutherland-Hodgman 6-plane BVH DecalGeometry + alpha cutout 0.35",
            anchor_offset: Vec3::new(0.0, 0.76, 0.0),
            home_transform: hero4_tf,
        });

        // Hero 5: Alpha-Cutout Gold Filigree Lattice Screen casting cutout shadows!
        let hero5_tf =
            Transform::from_xyz(2.82, 1.44, -0.64).with_rotation(Quat::from_rotation_y(-0.42));
        let hero5_group = scene.add_group("Cutout Lattice", hero5_tf);
        scene.add_mesh_to(
            hero5_group,
            Mesh::new(
                BoxGeometry::new(1.38, 1.86, 0.045),
                StandardMaterial::gold()
                    .with_roughness(0.18)
                    .with_albedo_map(lattice_tex)
                    .with_alpha_cutoff(0.50)
                    .with_double_sided(true),
            )
            .with_name("Cutout Filigree Panel"),
        );
        // Slim obsidian outer arch pillars framing the cutout lattice.
        for side in [-0.72_f32, 0.72] {
            scene.add_mesh_to(
                hero5_group,
                Mesh::new(
                    BoxGeometry::new(0.07, 1.94, 0.09),
                    StandardMaterial::obsidian(),
                )
                .with_xyz(side, 0.0, 0.0),
            );
        }
        heroes.push(Tier3HeroItem {
            node: hero5_group,
            name: "Cutout Lattice",
            badge: "Cutoff 0.50",
            summary: "Opaque alpha_cutoff=0.50 filigree screen + cutout PCF shadow pass",
            anchor_offset: Vec3::new(0.0, 1.12, 0.0),
            home_transform: hero5_tf,
        });

        // 5. Debug Helpers container (`BoxHelper`, `LightHelper` directional + point, `BvhHelper`).
        let helpers_group = scene.add_group("tier3_debug_helpers", Transform::IDENTITY);
        scene.set_visible(helpers_group, false);
        let placeholder_seg = || {
            LineSegments::from_colored_vertices(vec![
                LineVertexData::new(Vec3::ZERO, [1.0, 0.85, 0.4, 1.0]),
                LineVertexData::new(Vec3::Y * 0.01, [1.0, 0.85, 0.4, 1.0]),
            ])
        };
        let helper_line_nodes = [
            scene.add_lines_to(helpers_group, placeholder_seg().with_name("selected_box")),
            scene.add_lines_to(helpers_group, placeholder_seg().with_name("sun_helper")),
            scene.add_lines_to(helpers_group, placeholder_seg().with_name("point_helper")),
            scene.add_lines_to(helpers_group, placeholder_seg().with_name("bvh_helper")),
        ];

        // 6. Attach `TransformControls` and gold selection outline to Hero 0 by default.
        let gizmo = TransformControls::new()
            .with_target(hero0_node)
            .with_screen_size(0.155);
        scene.set_outlined_nodes([hero0_node]);

        Self {
            scene,
            gizmo,
            env_maps,
            env_preset: Tier3EnvPreset::SunsetSky,
            skybox_blur: DEFAULT_SKYBOX_BLUR,
            env_intensity: 1.15,
            hdr_roundtrip_ok,
            heroes,
            selected_hero: Some(0),
            hovered_hero: None,
            outline_enabled: true,
            show_helpers: false,
            show_anchors: true,
            lantern_orb_node,
            occluded_ref_node,
            bvh_target_mesh: sphere_mesh_data,
            bvh_target_node,
            helpers_group,
            helper_line_nodes,
        }
    }

    /// Returns `true` when the Radiance `.hdr` (`RGBE`) encode → decode round-trip succeeded.
    #[inline]
    pub const fn hdr_roundtrip_verified(&self) -> bool {
        self.hdr_roundtrip_ok
    }

    /// Active HDR [`Tier3EnvPreset`].
    #[inline]
    pub const fn env_preset(&self) -> Tier3EnvPreset {
        self.env_preset
    }

    /// Switches the active HDR [`Tier3EnvPreset`], preserving [`Self::skybox_blur`].
    pub fn set_env_preset(&mut self, preset: Tier3EnvPreset) {
        self.env_preset = preset;
        self.apply_environment_config();
    }

    /// Cycles to the next HDR [`Tier3EnvPreset`] and returns it.
    pub fn cycle_env_preset(&mut self) -> Tier3EnvPreset {
        let next = self.env_preset.next();
        self.set_env_preset(next);
        next
    }

    /// Current skybox mip blur factor (`0.0..=1.0`).
    #[inline]
    pub const fn skybox_blur(&self) -> f32 {
        self.skybox_blur
    }

    /// Updates the skybox mip blur factor (`0.0..=1.0`) live on [`Scene::environment`].
    pub fn set_skybox_blur(&mut self, blur: f32) {
        if blur.is_finite() {
            self.skybox_blur = blur.clamp(0.0, 1.0);
            self.apply_environment_config();
        }
    }

    fn apply_environment_config(&mut self) {
        let map = Arc::clone(&self.env_maps[self.env_preset.index()]);
        let cfg = EnvironmentConfig::from_arc(map)
            .with_intensity(self.env_intensity)
            .with_skybox(true)
            .with_background_blur(self.skybox_blur)
            .with_background_intensity(1.05);
        self.scene.set_environment(Some(cfg));
    }

    /// Slice of all 6 selectable hero items in the studio.
    #[inline]
    pub fn heroes(&self) -> &[Tier3HeroItem] {
        &self.heroes
    }

    /// Currently selected hero index (`0..6`), if any.
    #[inline]
    pub const fn selected_hero(&self) -> Option<usize> {
        self.selected_hero
    }

    /// Currently hovered hero index (`0..6`), if any.
    #[inline]
    pub const fn hovered_hero(&self) -> Option<usize> {
        self.hovered_hero
    }

    /// Selects hero `index` (`Some(0..heroes.len())`) or clears selection (`None`), updating
    /// [`TransformControls`] attachment and [`Scene::set_outlined_nodes`].
    pub fn select_hero(&mut self, index: Option<usize>) {
        let valid = index.filter(|&i| i < self.heroes.len());
        self.selected_hero = valid;
        match valid {
            Some(i) => {
                let node = self.heroes[i].node;
                self.gizmo.attach(node);
                if self.outline_enabled {
                    self.scene.set_outlined_nodes([node]);
                } else {
                    self.scene.clear_outlined_nodes();
                }
            }
            None => {
                self.gizmo.detach();
                self.scene.clear_outlined_nodes();
            }
        }
    }

    /// Resets all hero transforms back to their authored studio poses.
    pub fn reset_hero_transforms(&mut self) {
        self.gizmo.end_drag();
        for item in &self.heroes {
            if let Some(tf) = self.scene.transform_mut(item.node) {
                *tf = item.home_transform;
            }
        }
    }

    /// Active [`GizmoMode`] (`Translate`, `Rotate`, or `Scale`).
    #[inline]
    pub const fn gizmo_mode(&self) -> GizmoMode {
        self.gizmo.mode
    }

    /// Sets [`TransformControls::mode`].
    pub fn set_gizmo_mode(&mut self, mode: GizmoMode) {
        self.gizmo.set_mode(mode);
    }

    /// Active [`GizmoSpace`] (`World` or `Local`).
    #[inline]
    pub const fn gizmo_space(&self) -> GizmoSpace {
        self.gizmo.space
    }

    /// Toggles between [`GizmoSpace::World`] and [`GizmoSpace::Local`].
    pub fn toggle_gizmo_space(&mut self) -> GizmoSpace {
        let next = match self.gizmo.space {
            GizmoSpace::World => GizmoSpace::Local,
            GizmoSpace::Local => GizmoSpace::World,
        };
        self.gizmo.set_space(next);
        next
    }

    /// Whether post-processing selection outlines are enabled on the selected hero.
    #[inline]
    pub const fn outline_enabled(&self) -> bool {
        self.outline_enabled
    }

    /// Enables or disables gold selection outlines on the active hero object.
    pub fn set_outline_enabled(&mut self, enabled: bool) {
        self.outline_enabled = enabled;
        if enabled && let Some(i) = self.selected_hero {
            self.scene.set_outlined_nodes([self.heroes[i].node]);
        } else {
            self.scene.clear_outlined_nodes();
        }
    }

    /// Whether 3D debug wireframe helpers (`BoxHelper`, `LightHelper`, `BvhHelper`) are visible.
    #[inline]
    pub const fn show_helpers(&self) -> bool {
        self.show_helpers
    }

    /// Enables or disables 3D debug wireframe helpers.
    pub fn set_show_helpers(&mut self, show: bool) {
        self.show_helpers = show;
        self.scene.set_visible(self.helpers_group, show);
    }

    /// Whether floating 2D HUD anchor badges are enabled in `rune-embed`.
    #[inline]
    pub const fn show_anchors(&self) -> bool {
        self.show_anchors
    }

    /// Enables or disables floating 2D HUD anchor badges.
    pub fn set_show_anchors(&mut self, show: bool) {
        self.show_anchors = show;
    }

    /// Returns `true` while an interactive pointer drag on a [`TransformControls`] handle is active.
    #[inline]
    pub fn is_dragging_gizmo(&self) -> bool {
        self.gizmo.is_dragging()
    }

    /// Clears hover state on both the 3D gizmo and hero objects.
    pub fn clear_hover(&mut self) {
        self.gizmo.hovered_axis = None;
        self.hovered_hero = None;
    }

    /// Updates pointer hover over gizmo handles first, then hero meshes.
    pub fn update_hover(&mut self, ray: &Ray, camera: &Camera) -> Option<NodeId> {
        if self.gizmo.hover(ray, &self.scene, camera).is_some() {
            self.hovered_hero = None;
            return self.gizmo.target();
        }
        let picked = self.pick_hero_index(ray);
        self.hovered_hero = picked;
        picked.map(|i| self.heroes[i].node)
    }

    /// Attempts to start a 3D [`TransformControls`] handle drag from `ray`.
    ///
    /// When this returns `true`, the host application must suppress camera orbit dragging until
    /// [`Self::end_gizmo_drag`] is called on pointer release.
    pub fn begin_gizmo_drag(&mut self, ray: &Ray, camera: &Camera) -> bool {
        let started = self.gizmo.begin_drag(ray, &self.scene, camera);
        if started {
            self.sync_overlays(camera);
        }
        started
    }

    /// Updates an in-progress [`TransformControls`] drag from the latest pointer `ray`.
    pub fn update_gizmo_drag(&mut self, ray: &Ray, camera: &Camera) -> bool {
        let updated = self.gizmo.update_drag(ray, &mut self.scene);
        if updated {
            self.sync_overlays(camera);
        }
        updated
    }

    /// Ends any active [`TransformControls`] handle drag.
    pub fn end_gizmo_drag(&mut self) -> bool {
        self.gizmo.end_drag()
    }

    /// Raycasts hero objects along `ray` and updates [`Self::selected_hero`] (keeping current
    /// selection if the click hits a gizmo handle, or clearing selection if background/stage is
    /// clicked).
    pub fn select_at_ray(&mut self, ray: &Ray, camera: &Camera) -> Option<usize> {
        if self.gizmo.pick_axis(ray, &self.scene, camera).is_some() {
            return self.selected_hero;
        }
        let hit_hero = self.pick_hero_index(ray);
        self.select_hero(hit_hero);
        self.sync_overlays(camera);
        hit_hero
    }

    /// Resolves which hero object (`0..6`), if any, owns the frontmost surface hit by `ray`.
    pub fn pick_hero_index(&self, ray: &Ray) -> Option<usize> {
        let hit = self.scene.pick(ray)?;
        self.hero_index_for_node(hit.tag)
    }

    fn hero_index_for_node(&self, mut node: NodeId) -> Option<usize> {
        loop {
            if let Some(idx) = self.heroes.iter().position(|h| h.node == node) {
                return Some(idx);
            }
            node = self.scene.graph().node(node)?.parent?;
        }
    }

    /// Advances gentle ambient lantern motion and synchronizes 3D gizmo + debug helper wireframes
    /// for `camera`.
    pub fn step(&mut self, _dt: f32, time: f32, camera: &Camera) {
        // Subtle vertical lantern breath so omnidirectional point shadows & specular highlights shimmer.
        let bob_y = 2.58 + 0.08 * (time * 1.35).sin();
        let lantern_pos = Vec3::new(0.20, bob_y, 1.45);
        if let Some(pt) = self.scene.point_lights_mut().first_mut() {
            pt.position = lantern_pos;
        }
        if let Some(tf) = self.scene.transform_mut(self.lantern_orb_node) {
            tf.position = lantern_pos;
        }
        self.sync_overlays(camera);
    }

    /// Synchronizes the 3D [`TransformControls`] mesh hierarchy and optional debug helpers
    /// (`BoxHelper`, `LightHelper`, `BvhHelper`) to the current `camera` and target pose.
    pub fn sync_overlays(&mut self, camera: &Camera) {
        let _ = self.gizmo.sync_to_scene(&mut self.scene, camera);

        self.scene
            .set_visible(self.helpers_group, self.show_helpers);
        if !self.show_helpers {
            return;
        }

        // 1. BoxHelper around the selected hero object (or Hero 0 when none selected).
        let focus_node = self
            .selected_hero
            .and_then(|i| self.heroes.get(i))
            .map_or(self.heroes[0].node, |h| h.node);
        if let Some(box_lines) = BoxHelper::for_node(&self.scene, focus_node, 0xffd86b)
            && let Some(entry) = self.scene.lines_mut(self.helper_line_nodes[0])
        {
            entry.vertices = box_lines.vertices;
        }

        // 2. LightHelper::directional for the 3-cascade CSM sun.
        let sun_helper = LightHelper::directional(
            Vec3::new(-2.8, 3.1, -1.2),
            &self.scene.directional_light,
            0.75,
        );
        if let Some(entry) = self.scene.lines_mut(self.helper_line_nodes[1]) {
            entry.vertices = sun_helper.vertices;
        }

        // 3. LightHelper::point for the shadow-casting omnidirectional lantern.
        if let Some(lantern) = self.scene.point_lights().first().copied() {
            // Clamp visual range ring radius so the helper stays framed neatly over the stage.
            let compact_lantern = PointLight {
                range: 1.15,
                ..lantern
            };
            let pt_helper = LightHelper::point(&compact_lantern);
            if let Some(entry) = self.scene.lines_mut(self.helper_line_nodes[2]) {
                entry.vertices = pt_helper.vertices;
            }
        }

        // 4. BvhHelper::from_mesh on the Decal host sphere (depth 3).
        let bvh_world = self.scene.world_matrix(self.bvh_target_node);
        let bvh_lines = BvhHelper::from_mesh(&self.bvh_target_mesh, bvh_world, 3, 0x38d996, 0.72);
        if let Some(entry) = self.scene.lines_mut(self.helper_line_nodes[3]) {
            entry.vertices = bvh_lines.vertices;
        }
    }

    /// Projects all hero 3D anchors (plus the backstage occlusion reference marker) into a
    /// `(width, height)` logical viewport through `camera`.
    pub fn project_anchors(&self, camera: &Camera, width: f32, height: f32) -> Vec<Tier3AnchorPin> {
        if !self.show_anchors || width <= 1.0 || height <= 1.0 {
            return Vec::new();
        }
        let mut pins = Vec::with_capacity(self.heroes.len() + 1);
        for (idx, hero) in self.heroes.iter().enumerate() {
            if let Some(proj) =
                self.scene
                    .project_node_anchor(camera, hero.node, hero.anchor_offset, width, height)
            {
                pins.push(Tier3AnchorPin {
                    hero_index: Some(idx),
                    node: hero.node,
                    label: hero.name,
                    badge: hero.badge,
                    screen: proj.screen,
                    distance: proj.distance,
                    occluded: proj.occluded,
                    selected: self.selected_hero == Some(idx),
                });
            }
        }

        // Backstage calibration spire behind the opaque refraction mural (`occluded == true` from
        // the home camera, becoming `occluded == false` if the user orbits around behind the wall).
        if let Some(proj) = self.scene.project_node_anchor(
            camera,
            self.occluded_ref_node,
            Vec3::new(0.0, 0.55, 0.0),
            width,
            height,
        ) {
            pins.push(Tier3AnchorPin {
                hero_index: None,
                node: self.occluded_ref_node,
                label: "Backstage Beacon",
                badge: if proj.occluded { "Occluded" } else { "Visible" },
                screen: proj.screen,
                distance: proj.distance,
                occluded: proj.occluded,
                selected: false,
            });
        }

        pins
    }

    /// Currently active [`GizmoAxis`] (dragged or hovered), if any.
    #[inline]
    pub fn highlighted_gizmo_axis(&self) -> Option<GizmoAxis> {
        self.gizmo.active_axis.or(self.gizmo.hovered_axis)
    }
}

fn build_pedestal_stage(scene: &mut Scene, stage_albedo: TextureId, stage_ao: TextureId) {
    let stage_mat = StandardMaterial::new([0.78, 0.76, 0.72], 0.06, 0.34)
        .with_albedo_map(stage_albedo)
        .with_ao_map(stage_ao)
        .with_ao_intensity(0.95);

    // Main circular studio plinth (`y = -0.18..0.0`).
    scene.add_mesh(
        Mesh::new(CylinderGeometry::new(5.4, 5.6, 0.36, 56), stage_mat)
            .with_name("Studio Stage Plinth")
            .with_xyz(0.15, -0.18, -0.15)
            .with_pickable(false),
    );
    // Golden bevel rim ring around the stage.
    scene.add_mesh(
        Mesh::new(
            TorusGeometry::new(5.42, 0.045, 14, 72),
            StandardMaterial::gold(),
        )
        .with_name("Stage Gold Rim")
        .with_xyz(0.15, 0.0, -0.15)
        .with_rotation(Quat::from_rotation_x(FRAC_PI_2))
        .with_pickable(false),
    );

    // Individual obsidian & brushed-gold hero pedestals with AO cavities.
    let pedestal_positions = [
        Vec3::new(-3.05, 0.28, 0.25),
        Vec3::new(-0.55, 0.24, 0.45),
        Vec3::new(0.92, 0.24, 0.45),
        Vec3::new(2.12, 0.11, 1.12),
        Vec3::new(-1.88, 0.06, 1.46),
    ];
    for (i, pos) in pedestal_positions.into_iter().enumerate() {
        let h = pos.y * 2.0;
        scene.add_mesh(
            Mesh::new(
                CylinderGeometry::new(0.46, 0.52, h, 28),
                StandardMaterial::new([0.11, 0.12, 0.16], 0.22, 0.32)
                    .with_ao_map(stage_ao)
                    .with_ao_intensity(0.90),
            )
            .with_name(format!("Hero Pedestal {i}"))
            .with_position(pos)
            .with_pickable(false),
        );
        scene.add_mesh(
            Mesh::new(
                CylinderGeometry::new(0.48, 0.48, 0.035, 28),
                StandardMaterial::gold(),
            )
            .with_xyz(pos.x, h + 0.015, pos.z)
            .with_pickable(false),
        );
    }
}

fn build_refraction_backdrop(scene: &mut Scene, mural_tex: TextureId) -> NodeId {
    // High-contrast striped optical calibration wall directly behind Glass Sphere & Diamond Prism
    // so Snell refraction bending & magnification are unmistakably legible.
    let wall_pos = Vec3::new(0.18, 1.34, -1.75);
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(3.85, 2.18, 0.12),
            StandardMaterial::dielectric([0.95, 0.95, 0.97], 0.24).with_albedo_map(mural_tex),
        )
        .with_name("Optical Refraction Mural")
        .with_position(wall_pos)
        .with_pickable(true),
    );
    // Top and bottom brushed-gold trim rails + HDR neon accent bars behind the glass/diamond!
    for y in [0.22_f32, 2.44] {
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(3.96, 0.08, 0.18), StandardMaterial::gold())
                .with_xyz(wall_pos.x, y, wall_pos.z)
                .with_pickable(false),
        );
    }
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(3.65, 0.07, 0.05),
            StandardMaterial::emissive_hex(0xffb84d, 2.8),
        )
        .with_xyz(wall_pos.x, 1.58, wall_pos.z + 0.08)
        .with_cast_shadow(false)
        .with_pickable(false),
    );
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(3.65, 0.07, 0.05),
            StandardMaterial::emissive_hex(0x38bdf8, 2.6),
        )
        .with_xyz(wall_pos.x, 1.04, wall_pos.z + 0.08)
        .with_cast_shadow(false)
        .with_pickable(false),
    );

    // Backstage reference totem positioned behind the opaque mural (`z = -2.65`) so its projected
    // 2D anchor (`y = 2.34`) lies cleanly behind the upper `y = 0.25..2.43` wall without overlapping hero pins!
    scene.add_mesh(
        Mesh::new(
            CylinderGeometry::new(0.16, 0.22, 1.45, 18),
            StandardMaterial::copper(),
        )
        .with_name("Backstage Calibration Totem")
        .with_xyz(0.88, 1.79, -2.65),
    )
}

/// Builds a smooth `(p = 2, q = 3)` trefoil torus-knot [`MeshData`] for the Clearcoat hero.
fn build_torus_knot_mesh(
    major_r: f32,
    tube_r: f32,
    tubular_segs: u32,
    radial_segs: u32,
) -> MeshData {
    let t_segs = tubular_segs.clamp(24, 512);
    let r_segs = radial_segs.clamp(6, 64);

    let sample_curve = |u: f32| -> Vec3 {
        let p = 2.0_f32;
        let q = 3.0_f32;
        let qu = q * u;
        let pu = p * u;
        let r = major_r * (1.0 + 0.38 * qu.cos());
        Vec3::new(r * pu.cos(), 0.42 * major_r * qu.sin(), r * pu.sin())
    };

    let vert_count = ((t_segs + 1) * (r_segs + 1)) as usize;
    let mut vertices = Vec::with_capacity(vert_count);
    let mut indices = Vec::with_capacity((t_segs * r_segs * 6) as usize);

    for i in 0..=t_segs {
        let u_frac = i as f32 / t_segs as f32;
        let u = u_frac * TAU;
        let c0 = sample_curve(u);
        let c_next = sample_curve(u + 0.005);
        let c_prev = sample_curve(u - 0.005);
        let tangent = (c_next - c_prev).normalize_or(Vec3::X);
        let up_hint = if tangent.y.abs() < 0.92 {
            Vec3::Y
        } else {
            Vec3::Z
        };
        let normal_u = tangent.cross(up_hint).normalize_or(Vec3::Z);
        let binormal = tangent.cross(normal_u).normalize_or(Vec3::Y);

        for j in 0..=r_segs {
            let v_frac = j as f32 / r_segs as f32;
            let phi = v_frac * TAU;
            let (sin_p, cos_p) = phi.sin_cos();
            let nrm = (normal_u * cos_p + binormal * sin_p).normalize_or(Vec3::Y);
            let pos = c0 + nrm * tube_r;
            vertices.push(Vertex::new(
                pos.to_array(),
                nrm.to_array(),
                [u_frac * 4.0, v_frac],
            ));
        }
    }

    let stride = r_segs + 1;
    for i in 0..t_segs {
        for j in 0..r_segs {
            let a = (i * stride + j) as u16;
            let b = ((i + 1) * stride + j) as u16;
            let c = ((i + 1) * stride + j + 1) as u16;
            let d = (i * stride + j + 1) as u16;
            indices.extend_from_slice(&[a, b, d, b, c, d]);
        }
    }

    MeshData::new(vertices, indices)
}

/// Builds a crisp flat-faceted brilliant-cut diamond [`MeshData`] (`IOR = 2.42` showcase).
fn build_faceted_diamond_mesh(radius: f32, height: f32, sides: u32) -> MeshData {
    let n = sides.clamp(6, 24) as usize;
    let table_r = radius * 0.56;
    let girdle_r = radius;
    let crown_y = height * 0.42;
    let girdle_y = height * 0.12;
    let culet_y = -height * 0.58;

    let mut vertices = Vec::with_capacity(n * 12);
    let mut indices = Vec::with_capacity(n * 15);

    let mut push_tri = |a: Vec3, b: Vec3, c: Vec3, uv_a: Vec2, uv_b: Vec2, uv_c: Vec2| {
        let nrm = (b - a).cross(c - a).normalize_or(Vec3::Y);
        let base = vertices.len() as u16;
        vertices.push(Vertex::new(a.to_array(), nrm.to_array(), uv_a.to_array()));
        vertices.push(Vertex::new(b.to_array(), nrm.to_array(), uv_b.to_array()));
        vertices.push(Vertex::new(c.to_array(), nrm.to_array(), uv_c.to_array()));
        indices.extend_from_slice(&[base, base + 1, base + 2]);
    };

    let table_center = Vec3::new(0.0, crown_y, 0.0);
    let culet = Vec3::new(0.0, culet_y, 0.0);

    for i in 0..n {
        let a0 = (i as f32 / n as f32) * TAU;
        let a1 = ((i + 1) as f32 / n as f32) * TAU;
        let (s0, c0) = a0.sin_cos();
        let (s1, c1) = a1.sin_cos();

        let t0 = Vec3::new(table_r * c0, crown_y, table_r * s0);
        let t1 = Vec3::new(table_r * c1, crown_y, table_r * s1);
        let g0 = Vec3::new(girdle_r * c0, girdle_y, girdle_r * s0);
        let g1 = Vec3::new(girdle_r * c1, girdle_y, girdle_r * s1);

        // Top table facet (outward +Y: center -> t1 -> t0).
        push_tri(
            table_center,
            t1,
            t0,
            Vec2::splat(0.5),
            Vec2::new(1.0, 0.0),
            Vec2::ZERO,
        );
        // Crown trapezoid split into 2 flat facets.
        push_tri(
            t0,
            t1,
            g1,
            Vec2::ZERO,
            Vec2::new(1.0, 0.0),
            Vec2::new(1.0, 1.0),
        );
        push_tri(t0, g1, g0, Vec2::ZERO, Vec2::ONE, Vec2::new(0.0, 1.0));
        // Lower pavilion facet tapering to culet.
        push_tri(
            g0,
            g1,
            culet,
            Vec2::ZERO,
            Vec2::new(1.0, 0.0),
            Vec2::new(0.5, 1.0),
        );
    }

    MeshData::new(vertices, indices)
}

fn build_stage_stone_albedo(size: u32) -> Texture2D {
    let mut rgba = Vec::with_capacity((size * size * 4) as usize);
    let inv = 1.0 / size.max(1) as f32;
    for y in 0..size {
        for x in 0..size {
            let u = (x as f32 + 0.5) * inv - 0.5;
            let v = (y as f32 + 0.5) * inv - 0.5;
            let r = (u * u + v * v).sqrt() * 2.0;
            let ring = ((r * 12.0 * PI).cos() * 0.5 + 0.5).powf(6.0);
            let base = 212.0 - 38.0 * r.clamp(0.0, 1.0) + 18.0 * ring;
            let b_u8 = base.clamp(90.0, 242.0) as u8;
            rgba.extend_from_slice(&[b_u8, b_u8.saturating_sub(4), b_u8.saturating_sub(10), 255]);
        }
    }
    Texture2D::from_rgba8(size, size, rgba)
}

fn build_stage_cavity_ao_map(size: u32) -> Texture2D {
    let mut rgba = Vec::with_capacity((size * size * 4) as usize);
    let inv = 1.0 / size.max(1) as f32;
    for y in 0..size {
        for x in 0..size {
            let u = (x as f32 + 0.5) * inv - 0.5;
            let v = (y as f32 + 0.5) * inv - 0.5;
            let r = (u * u + v * v).sqrt() * 2.0;
            // Concentric architectural groove occlusion + outer bevel darkening in linear red channel.
            let groove = 1.0 - 0.42 * ((r * 8.0 * PI).sin().abs() < 0.14) as u8 as f32;
            let center_well = 0.55 + 0.45 * (r / 0.45).clamp(0.0, 1.0);
            let ao = (groove * center_well * (1.05 - 0.25 * r)).clamp(0.22, 1.0);
            let v_u8 = (ao * 255.0).round() as u8;
            rgba.extend_from_slice(&[v_u8, v_u8, v_u8, 255]);
        }
    }
    Texture2D::from_linear_rgba8(size, size, rgba)
}

fn build_refraction_mural_texture(width: u32, height: u32) -> Texture2D {
    let mut rgba = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        let vf = y as f32 / height.max(1) as f32;
        for x in 0..width {
            let uf = x as f32 / width.max(1) as f32;
            // Bold diagonal optical stripes + crisp gold/cyan chevron bands so refraction distortion
            // through IOR 1.52 glass and IOR 2.42 diamond is immediately obvious!
            let diag = (uf * 14.0 + vf * 5.5).rem_euclid(1.0);
            let grid_line =
                (uf * 16.0).rem_euclid(1.0) < 0.05 || (vf * 8.0).rem_euclid(1.0) < 0.055;
            let color = if grid_line {
                [245_u8, 198, 92, 255]
            } else if diag < 0.46 {
                [238_u8, 242, 248, 255]
            } else if diag < 0.54 {
                [56_u8, 189, 248, 255]
            } else {
                [20_u8, 25, 36, 255]
            };
            rgba.extend_from_slice(&color);
        }
    }
    Texture2D::from_rgba8(width, height, rgba)
}

fn build_cutout_lattice_texture(size: u32) -> Texture2D {
    let mut rgba = Vec::with_capacity((size * size * 4) as usize);
    let cells = 6.0_f32;
    let inv = 1.0 / size.max(1) as f32;
    for y in 0..size {
        let vf = (y as f32 + 0.5) * inv;
        for x in 0..size {
            let uf = (x as f32 + 0.5) * inv;
            let border = !(0.06..=0.94).contains(&uf) || !(0.05..=0.95).contains(&vf);
            let cx = (uf * cells).rem_euclid(1.0) - 0.5;
            let cy = (vf * cells * 1.35).rem_euclid(1.0) - 0.5;
            let diamond_rib = (cx.abs() + cy.abs() - 0.42).abs() < 0.085;
            let ring_rib = ((cx * cx + cy * cy).sqrt() - 0.24).abs() < 0.055;
            let cross_rib = cx.abs() < 0.045 && cy.abs() > 0.22;
            let solid = border || diamond_rib || ring_rib || cross_rib;
            if solid {
                rgba.extend_from_slice(&[246, 204, 104, 255]);
            } else {
                rgba.extend_from_slice(&[246, 204, 104, 0]);
            }
        }
    }
    Texture2D::from_rgba8(size, size, rgba)
}

fn build_gold_emblem_decal_texture(size: u32) -> Texture2D {
    let mut rgba = Vec::with_capacity((size * size * 4) as usize);
    let inv = 1.0 / size.max(1) as f32;
    for y in 0..size {
        let dy = (y as f32 + 0.5) * inv - 0.5;
        for x in 0..size {
            let dx = (x as f32 + 0.5) * inv - 0.5;
            let r = (dx * dx + dy * dy).sqrt() * 2.0;
            let theta = dy.atan2(dx);
            let outer_ring = (r - 0.84).abs() < 0.075;
            let inner_ring = (r - 0.46).abs() < 0.055;
            let star_rays =
                r < 0.82 && r > 0.16 && ((theta * 8.0).cos() > 0.72 * (r / 0.82).sqrt());
            let core_disc = r < 0.20;
            if outer_ring || inner_ring || star_rays || core_disc {
                let bright = (255.0 - 28.0 * r).clamp(195.0, 255.0) as u8;
                rgba.extend_from_slice(&[bright, bright.saturating_sub(36), 92, 255]);
            } else {
                rgba.extend_from_slice(&[0, 0, 0, 0]);
            }
        }
    }
    Texture2D::from_rgba8(size, size, rgba)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SceneKind;

    #[test]
    fn tier3_studio_verifies_hdr_roundtrip_gizmo_drag_selection_outline_helpers_and_anchors() {
        let mut studio = Tier3Studio::new();
        assert!(studio.hdr_roundtrip_verified());
        assert_eq!(studio.env_preset(), Tier3EnvPreset::SunsetSky);
        assert_eq!(studio.heroes().len(), 6);
        assert_eq!(studio.selected_hero(), Some(0));
        assert_eq!(
            studio.scene.outlined_nodes(),
            &[studio.heroes()[0].node],
            "Hero 0 is outlined in gold by default"
        );

        let home = SceneKind::Tier3Studio.home_camera();
        let cam = relic_physics::SpringCamera::new(home.focus, home.yaw, home.pitch, home.distance)
            .with_fov_y(home.fov_y)
            .camera(1408.0 / 768.0);
        studio.step(1.0 / 60.0, 1.2, &cam);

        // 1. Cycle HDR presets and adjust skybox blur.
        assert_eq!(studio.cycle_env_preset(), Tier3EnvPreset::StudioSoftbox);
        studio.set_skybox_blur(0.65);
        let env_cfg = studio.scene.environment().expect("environment active");
        assert!((env_cfg.background_blur - 0.65).abs() < 1e-5);
        assert_eq!(studio.cycle_env_preset(), Tier3EnvPreset::NebulaStudio);
        assert_eq!(studio.cycle_env_preset(), Tier3EnvPreset::SunsetSky);

        // 2. Toggle debug helpers (BoxHelper, LightHelper, BvhHelper) and verify vertices populate.
        studio.set_show_helpers(true);
        studio.sync_overlays(&cam);
        assert!(studio.scene.graph().world_visible(studio.helpers_group));
        for &ln in &studio.helper_line_nodes {
            let line_entry = studio
                .scene
                .lines()
                .iter()
                .find(|l| l.node == ln)
                .expect("helper line entry");
            assert!(line_entry.vertices.len() >= 24);
        }

        // 3. Select Hero 4 (BVH-Projected Decal Group) by raycasting its world center, then drag
        //    its +X Translate gizmo handle and verify the group translates while outlined!
        let decal_group = studio.heroes()[4].node;
        let start_pos = studio.scene.world_position(decal_group);
        let pick_ray = Ray::new(cam.eye, (start_pos - cam.eye).normalize());
        assert_eq!(studio.select_at_ray(&pick_ray, &cam), Some(4));
        assert_eq!(studio.scene.outlined_nodes(), &[decal_group]);

        let handle_len = studio.gizmo.gizmo_scale(start_pos, &cam);
        let x_grab_pt = start_pos + Vec3::X * (0.65 * handle_len);
        let grab_ray = Ray::new(cam.eye, (x_grab_pt - cam.eye).normalize());
        assert!(
            studio.begin_gizmo_drag(&grab_ray, &cam),
            "expected +X translate handle hit"
        );
        assert!(studio.is_dragging_gizmo());

        let drag_target_pt = x_grab_pt + Vec3::X * 0.55;
        let move_ray = Ray::new(cam.eye, (drag_target_pt - cam.eye).normalize());
        assert!(studio.update_gizmo_drag(&move_ray, &cam));
        assert!(studio.end_gizmo_drag());
        assert!(!studio.is_dragging_gizmo());

        let moved_pos = studio.scene.world_position(decal_group);
        assert!(
            moved_pos.x > start_pos.x + 0.35,
            "expected +X translation from {}, got {}",
            start_pos.x,
            moved_pos.x
        );

        // 4. Project 2D HUD anchors: all 6 hero anchors project into the viewport unoccluded, while
        //    the backstage beacon behind the opaque refraction mural reports `occluded == true`!
        studio.reset_hero_transforms();
        studio.sync_overlays(&cam);
        let pins = studio.project_anchors(&cam, 1408.0, 768.0);
        assert_eq!(pins.len(), 7);
        let hero_pins = &pins[..6];
        assert!(hero_pins.iter().all(|p| !p.occluded));
        assert!(
            pins[6].occluded,
            "backstage beacon behind opaque refraction mural must report occluded == true"
        );
    }
}
