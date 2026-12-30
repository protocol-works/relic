//! Feature scene `bindless-mdi`: an architectural museum rotunda of 64 uniquely textured mosaic
//! plinths and sculpted artifacts (+ 8 inlaid floor & border medallions = `72` distinct
//! `albedo_map` textures across `136` opaque meshes) demonstrating `BindlessTextureTable` +
//! single-call `multi_draw_indexed_indirect` opaque batching.

mod textures;

use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::sync::{Arc, OnceLock};

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, CapsuleGeometry, ConeGeometry, CylinderGeometry, DirectionalLight,
    EnvironmentConfig, EnvironmentMap, Geometry, HemisphereLight, Mesh, NodeId, PointLight, Ray,
    Scene, SphereGeometry, StandardMaterial, TextureId, TorusGeometry, Transform,
};

use self::textures::{GALLERY_TEXTURE_COUNT, gallery_textures};
use super::{Control, ControlInput, FeatureInfo, FeatureScene, Readout};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x0b0e16;
const EXHIBIT_COUNT: usize = 64;
const MEDALLION_COUNT: usize = 8;
const VARIETY_COUNTS: [usize; 3] = [16, 32, 64];
const VARIETY_LABELS: [&str; 3] = ["16 Textures", "32 Textures", "64 Textures"];
const LAYOUT_LABELS: [&str; 3] = ["Amphitheater", "Courtyard Grid", "Golden Spiral"];
const GOLDEN_ANGLE: f32 = 2.399_963_1;

/// Spatial arrangement of the 64 exhibit pedestals and artifacts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GalleryLayout {
    /// Four stepped semicircular museum tiers framing all 64 exhibits toward the camera.
    #[default]
    Amphitheater,
    /// `8 × 8` stepped architectural parterre courtyard grid.
    CourtyardGrid,
    /// Sunflower phyllotaxis sanctuary spiral around the central medallion.
    GoldenSpiral,
}

impl GalleryLayout {
    const ALL: [Self; 3] = [Self::Amphitheater, Self::CourtyardGrid, Self::GoldenSpiral];

    #[inline]
    const fn index(self) -> usize {
        match self {
            Self::Amphitheater => 0,
            Self::CourtyardGrid => 1,
            Self::GoldenSpiral => 2,
        }
    }

    /// Computes `(x, tier_y, z, facing_yaw)` for exhibit `i` (`0..64`).
    fn placement(self, i: usize) -> (Vec3, f32) {
        match self {
            Self::Amphitheater => {
                // 4 tiered crescent arcs of [12, 15, 17, 20] = 64 exhibits opening toward +Z.
                let (tier, slot, count, radius, tier_y) = if i < 12 {
                    (0_usize, i, 12_usize, 4.1_f32, 0.0_f32)
                } else if i < 27 {
                    (1, i - 12, 15, 5.95, 0.42)
                } else if i < 44 {
                    (2, i - 27, 17, 7.80, 0.88)
                } else {
                    (3, i - 44, 20, 9.65, 1.38)
                };
                let _ = tier;
                let frac = (slot as f32 + 0.5) / (count as f32);
                let arc_span = PI * 1.04;
                let angle = -arc_span * 0.5 + frac * arc_span;
                // Center at z = +2.4 so the crescent wraps cleanly in front of the viewer.
                let x = angle.sin() * radius;
                let z = 2.4 - angle.cos() * radius;
                (Vec3::new(x, tier_y, z), -angle)
            }
            Self::CourtyardGrid => {
                let col = (i % 8) as f32 - 3.5;
                let row = (i / 8) as f32 - 3.5;
                let x = col * 1.78;
                let z = row * 1.68 - 0.8;
                let ring = col.abs().max(row.abs());
                let tier_y = (ring - 0.5).max(0.0) * 0.16;
                (Vec3::new(x, tier_y, z), 0.0)
            }
            Self::GoldenSpiral => {
                let r = 1.28 * ((i as f32) + 1.4).sqrt();
                let theta = (i as f32) * GOLDEN_ANGLE;
                let x = theta.cos() * r;
                let z = theta.sin() * r - 0.8;
                let tier_y = ((i as f32) / (EXHIBIT_COUNT as f32)) * 1.05;
                (Vec3::new(x, tier_y, z), -theta + FRAC_PI_2)
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ExhibitNodes {
    plinth: NodeId,
    artifact: NodeId,
    artifact_local_y: f32,
    shape_kind: usize,
}

/// Interactive museum gallery showcasing 64+ uniquely textured architectural mosaic plinths,
/// pedestals, and artifacts collapsing into a single bindless `multi_draw_indexed_indirect`
/// opaque dispatch.
#[derive(Clone, Debug)]
pub struct BindlessMdiGallery {
    scene: Scene,
    textures: Vec<TextureId>,
    exhibits: Vec<ExhibitNodes>,
    medallions: Vec<NodeId>,
    layout: GalleryLayout,
    variety_idx: usize,
    rotate: bool,
    speed: f32,
    angle: f32,
    selected: Option<usize>,
}

impl Default for BindlessMdiGallery {
    fn default() -> Self {
        Self::new()
    }
}

fn shared_sky() -> Arc<EnvironmentMap> {
    static SKY: OnceLock<Arc<EnvironmentMap>> = OnceLock::new();
    Arc::clone(SKY.get_or_init(|| {
        Arc::new(EnvironmentMap::sunset_sky(
            64,
            32,
            Vec3::new(-0.48, 0.42, 0.77).normalize(),
        ))
    }))
}

impl BindlessMdiGallery {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "bindless-mdi",
        title: "Bindless & MDI",
        summary: "72 distinct procedural mosaic, veined marble, cloisonné ceramic, and damascened \
                  bronze albedo textures across 136 architectural plinths, medallions, and \
                  artifacts of six geometries — collapsing per-texture bind-group switches into \
                  one BindlessTextureTable and one multi-draw indexed indirect dispatch.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.85, 1.25, -1.6),
            yaw: 0.0,
            pitch: 0.48,
            distance: 17.8,
            fov_y: 0.62,
        },
    };

    /// Builds the gallery in its default 64-exhibit (`72`-texture) amphitheater configuration.
    pub fn new() -> Self {
        let mut scene = Scene::new()
            .with_background(BACKGROUND_HEX)
            .with_environment(
                EnvironmentConfig::from_arc(shared_sky())
                    .with_intensity(0.85)
                    .with_background_blur(0.42),
            )
            .with_ambient_light(AmbientLight::new(0xe2e8f0, 0.22))
            .with_hemisphere_light(HemisphereLight::new(0xcbd5e1, 0x261e18, 0.34))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(-0.46, 0.82, 0.44), 2.15)
                    .with_color_hex(0xfff1d6)
                    .with_cast_shadow(true)
                    .with_csm(2, 34.0),
            );
        scene.add_point_light(PointLight::new(
            Vec3::new(-5.5, 4.8, 3.2),
            0xffc978,
            7.5,
            22.0,
        ));
        scene.add_point_light(PointLight::new(
            Vec3::new(6.0, 4.4, 2.5),
            0x7dd3fc,
            6.5,
            22.0,
        ));

        let tex_assets = gallery_textures();
        let textures: Vec<TextureId> = tex_assets
            .iter()
            .map(|t| scene.add_texture(t.clone()))
            .collect();

        // Stepped dark honed-basalt rotunda floor and sanctuary curbing.
        let basalt = StandardMaterial::dielectric_hex(0x1b202b, 0.62).with_metallic(0.08);
        let bronze_trim = StandardMaterial::from_hex(0xb08948)
            .with_metallic(0.72)
            .with_roughness(0.32);
        scene.add(
            Mesh::new(CylinderGeometry::uniform(13.8, 0.28, 64), basalt)
                .with_name("RotundaFloor")
                .with_xyz(0.0, -0.14, -1.2)
                .with_pickable(false),
        );
        scene.add(
            Mesh::new(TorusGeometry::new(12.2, 0.11, 12, 64), bronze_trim)
                .with_name("RotundaTrimRing")
                .with_rotation(Quat::from_rotation_x(FRAC_PI_2))
                .with_xyz(0.0, 0.02, -1.2)
                .with_cast_shadow(false)
                .with_pickable(false),
        );

        // 8 inlaid floor & perimeter architectural medallions using textures 64..72.
        let mut medallions = Vec::with_capacity(MEDALLION_COUNT);
        for m in 0..MEDALLION_COUNT {
            let tex_id = textures[EXHIBIT_COUNT + m];
            let mat = StandardMaterial::from_hex(0xffffff)
                .with_albedo_map(tex_id)
                .with_roughness(0.34)
                .with_metallic(0.14)
                .with_uv_scale(1.5, 1.5);
            let (geo, pos): (Geometry, Vec3) = if m == 0 {
                (
                    CylinderGeometry::uniform(2.35, 0.08, 48),
                    Vec3::new(0.0, 0.04, 0.8),
                )
            } else {
                let ang = ((m - 1) as f32 / ((MEDALLION_COUNT - 1) as f32)) * TAU;
                (
                    CylinderGeometry::uniform(0.95, 0.10, 32),
                    Vec3::new(ang.cos() * 11.1, 0.05, -1.2 + ang.sin() * 11.1),
                )
            };
            let node = scene.add(
                Mesh::new(geo, mat)
                    .with_name(format!("Medallion-{m}"))
                    .with_xyz(pos.x, pos.y, pos.z)
                    .with_pickable(false),
            );
            medallions.push(node);
        }

        // 6 distinct architectural geometries shared across the 64 uniquely textured exhibits.
        let plinth_box = BoxGeometry::new(0.96, 0.68, 0.96);
        let plinth_drum = CylinderGeometry::uniform(0.50, 0.68, 24);
        let artifact_shapes: [(Geometry, f32); 6] = [
            (SphereGeometry::new(0.42, 28), 0.68 + 0.44),
            (BoxGeometry::new(0.62, 0.78, 0.62), 0.68 + 0.42),
            (TorusGeometry::new(0.34, 0.13, 18, 36), 0.68 + 0.49),
            (ConeGeometry::new(0.42, 0.86, 24), 0.68 + 0.45),
            (CapsuleGeometry::new(0.25, 0.40, 8, 20), 0.68 + 0.47),
            (CylinderGeometry::new(0.26, 0.40, 0.76, 20), 0.68 + 0.40),
        ];

        let mut exhibits = Vec::with_capacity(EXHIBIT_COUNT);
        for i in 0..EXHIBIT_COUNT {
            let shape_kind = i % artifact_shapes.len();
            let plinth_geo = if i % 2 == 0 {
                plinth_box.clone()
            } else {
                plinth_drum.clone()
            };
            let (ref art_geo, art_y) = artifact_shapes[shape_kind];

            let plinth = scene.add(
                Mesh::new(plinth_geo, StandardMaterial::default())
                    .with_name(format!("ExhibitPlinth-{i}")),
            );
            let artifact = scene.add(
                Mesh::new(art_geo.clone(), StandardMaterial::default())
                    .with_name(format!("ExhibitArtifact-{i}")),
            );
            exhibits.push(ExhibitNodes {
                plinth,
                artifact,
                artifact_local_y: art_y,
                shape_kind,
            });
        }

        let mut gallery = Self {
            scene,
            textures,
            exhibits,
            medallions,
            layout: GalleryLayout::Amphitheater,
            variety_idx: 2, // 64 exhibit textures (+ 8 medallions = 72 unique textures)
            rotate: false,
            speed: 1.0,
            angle: 0.35,
            selected: None,
        };
        gallery.sync_materials();
        gallery.sync_transforms();
        gallery
    }

    /// Active number of distinct exhibit textures (`16`, `32`, or `64`), plus `8` medallion
    /// textures (`24`, `40`, or `72` total distinct `albedo_map` slots).
    pub fn active_texture_variety(&self) -> usize {
        VARIETY_COUNTS[self.variety_idx.min(VARIETY_COUNTS.len() - 1)] + MEDALLION_COUNT
    }

    /// Total textured solid opaque meshes routed into the bindless MDI batch (`136`).
    pub const fn textured_mesh_count(&self) -> usize {
        EXHIBIT_COUNT * 2 + MEDALLION_COUNT
    }

    fn sync_materials(&mut self) {
        let pool_len = VARIETY_COUNTS[self.variety_idx.min(VARIETY_COUNTS.len() - 1)];
        for (i, ex) in self.exhibits.iter().enumerate() {
            let art_tex = self.textures[i % pool_len];
            let plinth_tex = self.textures[(i + 19) % pool_len];

            let metallic = match ex.shape_kind {
                1 | 2 => 0.42,
                5 => 0.25,
                _ => 0.08,
            };
            let roughness = 0.22 + (i % 5) as f32 * 0.10;
            let art_mat = StandardMaterial::from_hex(0xffffff)
                .with_albedo_map(art_tex)
                .with_metallic(metallic)
                .with_roughness(roughness)
                .with_rim(0.32);

            let plinth_mat = StandardMaterial::from_hex(0xf4efe6)
                .with_albedo_map(plinth_tex)
                .with_metallic(0.06)
                .with_roughness(0.52)
                .with_uv_scale(1.25, 1.25);

            if let Some(slot) = self.scene.material_mut(ex.artifact) {
                *slot = art_mat;
            }
            if let Some(slot) = self.scene.material_mut(ex.plinth) {
                *slot = plinth_mat;
            }
        }
        let med_cap = self.active_texture_variety().min(GALLERY_TEXTURE_COUNT);
        for (m, &node) in self.medallions.iter().enumerate() {
            let slot_idx = (EXHIBIT_COUNT + m).min(med_cap - 1);
            let tex_id = self.textures[slot_idx];
            if let Some(slot) = self.scene.material_mut(node) {
                *slot = StandardMaterial::from_hex(0xffffff)
                    .with_albedo_map(tex_id)
                    .with_roughness(0.34)
                    .with_metallic(0.14)
                    .with_uv_scale(1.5, 1.5);
            }
        }
    }

    fn sync_transforms(&mut self) {
        for (i, ex) in self.exhibits.iter().enumerate() {
            let (base, facing_yaw) = self.layout.placement(i);
            let plinth_pos = Vec3::new(base.x, base.y + 0.34, base.z);
            let plinth_rot = Quat::from_rotation_y(facing_yaw);
            if let Some(t) = self.scene.transform_mut(ex.plinth) {
                *t = Transform::from_xyz(plinth_pos.x, plinth_pos.y, plinth_pos.z)
                    .with_rotation(plinth_rot);
            }

            let spin = facing_yaw + self.angle + (i as f32) * 0.24;
            let art_rot = if ex.shape_kind == 2 {
                // Stand torus upright so its patterned ring faces the viewer cleanly.
                Quat::from_rotation_y(spin) * Quat::from_rotation_x(0.35)
            } else {
                Quat::from_rotation_y(spin) * Quat::from_rotation_z(0.10 * (spin * 0.5).sin())
            };
            let bob = if self.rotate {
                0.04 * (self.angle * 1.6 + i as f32 * 0.4).sin()
            } else {
                0.0
            };
            let art_pos = Vec3::new(base.x, base.y + ex.artifact_local_y + bob, base.z);
            if let Some(t) = self.scene.transform_mut(ex.artifact) {
                *t = Transform::from_xyz(art_pos.x, art_pos.y, art_pos.z).with_rotation(art_rot);
            }
        }
    }

    fn select_exhibit(&mut self, next: Option<usize>) {
        if self.selected == next {
            return;
        }
        self.selected = next;
        match next.and_then(|idx| self.exhibits.get(idx)) {
            Some(ex) => self.scene.set_outlined_nodes([ex.artifact, ex.plinth]),
            None => self.scene.clear_outlined_nodes(),
        }
    }
}

impl FeatureScene for BindlessMdiGallery {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if !self.is_animating() || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.angle = (self.angle + dt * self.speed * 0.85) % TAU;
        self.sync_transforms();
    }

    fn is_animating(&self) -> bool {
        self.rotate && self.speed > 0.0
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::choice(
                "layout",
                "Gallery layout",
                &LAYOUT_LABELS,
                self.layout.index(),
            )
            .with_hint("Rearrange all 64 textured plinths & artifacts"),
            Control::choice(
                "variety",
                "Texture variety",
                &VARIETY_LABELS,
                self.variety_idx,
            )
            .with_hint("Distinct albedo_map slots bound in BindlessTextureTable"),
            Control::toggle("rotate", "Rotate artifacts", self.rotate)
                .with_hint("Animate exhibit transforms every frame (0% GPU at rest)"),
            Control::slider("speed", "Rotation speed", self.speed, 0.2, 2.5),
            Control::action("reset", "Reset gallery"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("layout", ControlInput::Choice(i)) => {
                if let Some(&next) = GalleryLayout::ALL.get(i)
                    && next != self.layout
                {
                    self.layout = next;
                    self.sync_transforms();
                }
            }
            ("variety", ControlInput::Choice(i)) if i < VARIETY_COUNTS.len() => {
                if i != self.variety_idx {
                    self.variety_idx = i;
                    self.sync_materials();
                }
            }
            ("rotate", ControlInput::Toggle(on)) => {
                if self.rotate != on {
                    self.rotate = on;
                    self.sync_transforms();
                }
            }
            ("speed", ControlInput::Slider(v)) if v.is_finite() => {
                self.speed = v.clamp(0.2, 2.5);
            }
            ("reset", ControlInput::Action) => {
                self.layout = GalleryLayout::Amphitheater;
                self.variety_idx = 2;
                self.rotate = false;
                self.speed = 1.0;
                self.angle = 0.35;
                self.select_exhibit(None);
                self.sync_materials();
                self.sync_transforms();
            }
            _ => {}
        }
    }

    fn click(&mut self, ray: &Ray) -> bool {
        let Some(hit) = self.scene.pick(ray) else {
            if self.selected.is_some() {
                self.select_exhibit(None);
                return true;
            }
            return false;
        };
        if let Some(idx) = self
            .exhibits
            .iter()
            .position(|ex| ex.artifact == hit.tag || ex.plinth == hit.tag)
        {
            let next = if self.selected == Some(idx) {
                None
            } else {
                Some(idx)
            };
            self.select_exhibit(next);
            return true;
        }
        false
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new("Textured meshes", self.textured_mesh_count().to_string()),
            Readout::new(
                "Bindless slots",
                format!("{} / 256", self.active_texture_variety()),
            ),
            Readout::new("Opaque MDI", "1 draw (collapsed)"),
            Readout::new("Geometries", "6 packed"),
        ]
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn gallery_starts_at_rest_with_72_unique_textures_across_136_textured_meshes() {
        let gallery = BindlessMdiGallery::new();
        assert!(
            !gallery.is_animating(),
            "gallery must rest at 0% GPU by default until rotation is toggled on"
        );
        assert_eq!(gallery.textured_mesh_count(), 136);
        assert_eq!(gallery.active_texture_variety(), 72);

        let mut distinct_albedos = HashSet::new();
        for entry in gallery.scene().meshes() {
            if let Some(tex_id) = entry.material.albedo_map
                && let Some(tex) = gallery.scene().texture(tex_id)
            {
                distinct_albedos.insert(tex.content_id());
            }
        }
        assert!(
            distinct_albedos.len() >= 64,
            "expected >= 64 distinct albedo_map content_ids in scene, got {}",
            distinct_albedos.len()
        );
    }

    #[test]
    fn controls_switch_layouts_texture_variety_and_deterministic_rotation_cleanly() {
        let mut a = BindlessMdiGallery::new();
        let mut b = BindlessMdiGallery::new();

        a.apply("layout", ControlInput::Choice(1));
        b.apply("layout", ControlInput::Choice(1));
        assert_eq!(a.layout, GalleryLayout::CourtyardGrid);

        a.apply("variety", ControlInput::Choice(0));
        assert_eq!(a.active_texture_variety(), 24);
        a.apply("variety", ControlInput::Choice(2));
        assert_eq!(a.active_texture_variety(), 72);

        a.apply("rotate", ControlInput::Toggle(true));
        b.apply("rotate", ControlInput::Toggle(true));
        assert!(a.is_animating());

        for _ in 0..30 {
            a.step(1.0 / 60.0);
            b.step(1.0 / 60.0);
        }
        assert_eq!(
            a.scene().graph().world_matrices_slice(),
            b.scene().graph().world_matrices_slice(),
            "rotation stepping must replay deterministically"
        );

        a.apply("reset", ControlInput::Action);
        assert!(!a.is_animating());
        assert_eq!(a.layout, GalleryLayout::Amphitheater);
    }
}
