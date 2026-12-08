//! Interactive 6-sphere Cook-Torrance GGX PBR Materials Studio shared across `demo` and `rune-embed`.

use std::f32::consts::TAU;

use relic_core::color::{hex_rgb, srgb_to_linear};
use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DirectionalLight, Fog, Mesh, NodeId, RibbonCurve, Scene,
    SphereGeometry, StandardMaterial, Transform,
};
use relic_physics::SpringValue;

use crate::perf::CameraPreset;

/// Studio background clear color (`#050608`) for [`MaterialsStudio`].
pub const MATERIALS_BG_HEX: u32 = 0x050608;

/// 8 curated albedo tint swatches for live PBR material authoring.
pub const ALBEDO_TINTS: [(&str, u32); 8] = [
    ("Gold", 0xf4c75c),
    ("Chrome", 0xd8e0ea),
    ("Copper", 0xd6754b),
    ("Obsidian", 0x242a34),
    ("Ceramic", 0xefeae0),
    ("Amber", 0xff9a28),
    ("Emerald", 0x2ec486),
    ("Cobalt", 0x3b82f6),
];

/// Live PBR scalar parameter edited by interactive sliders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PbrParam {
    /// Metallic blend (`0.0..=1.0`).
    Metallic,
    /// Microfacet GGX roughness (`0.04..=1.0`).
    Roughness,
    /// Grazing-angle Fresnel rim highlight (`0.0..=1.0`).
    Rim,
    /// Self-emission multiplier (`0.0..=2.0`).
    Emissive,
}

/// Factory preset descriptor for one of the 6 signature PBR spheres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwatchSpec {
    /// Full display name (`"Liquid Gold"`, `"Brushed Titanium"`, ...).
    pub name: &'static str,
    /// Compact pill label (`"Gold"`, `"Titanium"`, ...).
    pub short_name: &'static str,
    /// Representative sRGB `0xRRGGBB` swatch color.
    pub chip_hex: u32,
    /// Factory [`StandardMaterial`] preset.
    pub material: StandardMaterial,
    /// Pedestal trim linear RGB accent color.
    pub accent_rgb: [f32; 3],
}

/// Returns the 6 signature [`SwatchSpec`] presets displayed in [`MaterialsStudio`].
pub fn signature_swatch_specs() -> [SwatchSpec; 6] {
    let gold = StandardMaterial::gold();
    let chrome = StandardMaterial::chrome();
    let copper = StandardMaterial::copper();
    let obsidian = StandardMaterial::obsidian();
    let ceramic = StandardMaterial::ceramic();
    let amber = StandardMaterial::amber_core();

    [
        SwatchSpec {
            name: "Liquid Gold",
            short_name: "Gold",
            chip_hex: 0xf4c75c,
            material: gold,
            accent_rgb: gold.color,
        },
        SwatchSpec {
            name: "Brushed Titanium",
            short_name: "Titanium",
            chip_hex: 0xd8e0ea,
            material: chrome,
            accent_rgb: chrome.color,
        },
        SwatchSpec {
            name: "Burnished Copper",
            short_name: "Copper",
            chip_hex: 0xd6754b,
            material: copper,
            accent_rgb: copper.color,
        },
        SwatchSpec {
            name: "Matte Obsidian",
            short_name: "Obsidian",
            chip_hex: 0x242a34,
            material: obsidian,
            accent_rgb: srgb_to_linear(hex_rgb(0x4f9e9b)),
        },
        SwatchSpec {
            name: "Satin Ceramic",
            short_name: "Ceramic",
            chip_hex: 0xefeae0,
            material: ceramic,
            accent_rgb: gold.color,
        },
        SwatchSpec {
            name: "Emissive Amber",
            short_name: "Amber",
            chip_hex: 0xff9a28,
            material: amber,
            accent_rgb: amber.color,
        },
    ]
}

/// Live runtime state of one sphere + pedestal swatch inside [`MaterialsStudio`].
#[derive(Clone, Debug)]
pub struct MaterialSwatch {
    /// Full display name.
    pub name: &'static str,
    /// Compact button label.
    pub short_name: &'static str,
    /// Factory sRGB `0xRRGGBB` chip color.
    pub default_chip_hex: u32,
    /// Current active sRGB `0xRRGGBB` chip color.
    pub active_chip_hex: u32,
    /// Scene-graph node of the PBR sphere.
    pub sphere_node: NodeId,
    /// Scene-graph node of the rotating metallic pedestal trim.
    pub trim_node: NodeId,
    /// Factory [`StandardMaterial`] preset.
    pub default_material: StandardMaterial,
    /// Live authored [`StandardMaterial`].
    pub live_material: StandardMaterial,
    /// Rest world-space center of the sphere.
    pub sphere_home: Vec3,
    bob: SpringValue,
}

impl MaterialSwatch {
    /// Returns `true` when [`Self::live_material`] differs from [`Self::default_material`].
    pub fn is_modified(&self) -> bool {
        let a = self.live_material;
        let b = self.default_material;
        (a.metallic - b.metallic).abs() > 1e-3
            || (a.roughness - b.roughness).abs() > 1e-3
            || (a.rim - b.rim).abs() > 1e-3
            || (a.emissive - b.emissive).abs() > 1e-3
            || (a.color[0] - b.color[0]).abs() > 1e-3
            || (a.color[1] - b.color[1]).abs() > 1e-3
            || (a.color[2] - b.color[2]).abs() > 1e-3
    }

    /// Animated world-space center of this sphere at `time`.
    pub fn sphere_pos(&self, index: usize, time: f32) -> Vec3 {
        let idle = (time * 1.4 + index as f32 * 0.9).sin() * 0.035;
        self.sphere_home + Vec3::Y * (idle + self.bob.value * 0.22)
    }

    /// Applies a vertical spring impulse to this sphere's bob animation.
    pub fn impulse(&mut self, velocity: f32) {
        self.bob.impulse(velocity);
    }
}

/// Interactive 6-sphere Cook-Torrance GGX PBR Materials Studio.
pub struct MaterialsStudio {
    /// Underlying Relic [`Scene`].
    pub scene: Scene,
    /// The 6 material spheres and pedestals.
    pub swatches: Vec<MaterialSwatch>,
    /// Always-valid active sphere edited by live PBR controls (`0..6`).
    pub selected: usize,
    /// Focused sphere index when the camera is zoomed in (`None` = panoramic gallery view).
    pub focused: Option<usize>,
}

impl Default for MaterialsStudio {
    fn default() -> Self {
        Self::new()
    }
}

impl MaterialsStudio {
    /// Constructs the 6-sphere PBR gallery with beveled pedestals and golden orbital ribbons.
    pub fn new() -> Self {
        let mut scene = Scene::new()
            .with_background(MATERIALS_BG_HEX)
            .with_ambient_light(AmbientLight::new(0xffffff, 0.38))
            .with_directional_light(DirectionalLight::new(Vec3::new(-0.42, 0.82, 0.68), 1.15))
            .with_fog(Fog::new(MATERIALS_BG_HEX, 14.0, 38.0))
            .with_box_bevel(0.14);

        let slate = StandardMaterial::new(srgb_to_linear(hex_rgb(0x1b1e25)), 0.18, 0.58);
        let slate_dark = StandardMaterial::new(srgb_to_linear(hex_rgb(0x12141a)), 0.12, 0.72);
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(13.8, 0.16, 3.6), slate_dark)
                .with_xyz(0.0, 0.08, -0.05)
                .with_pickable(false),
        );

        let specs = signature_swatch_specs();
        let count = specs.len();
        let mut swatches = Vec::with_capacity(count);
        for (i, spec) in specs.into_iter().enumerate() {
            let t = i as f32 / (count - 1) as f32 - 0.5;
            let x = t * 10.6;
            let z = (t.abs() * 1.8).powi(2) * 0.45 - 0.35;
            let ped = scene.add_group(spec.name, Transform::from_xyz(x, 0.0, z));
            scene.add_mesh_to(
                ped,
                Mesh::new(BoxGeometry::new(1.32, 0.42, 1.32), slate)
                    .with_xyz(0.0, 0.36, 0.0)
                    .with_pickable(false),
            );
            let trim_node = scene.add_mesh_to(
                ped,
                Mesh::new(
                    BoxGeometry::new(1.06, 0.08, 1.06),
                    StandardMaterial::metal(spec.accent_rgb, 0.20),
                )
                .with_xyz(0.0, 0.61, 0.0)
                .with_pickable(false),
            );
            let sphere_node = scene.add_mesh_to(
                ped,
                Mesh::new(SphereGeometry::new(0.76, 64), spec.material).with_xyz(0.0, 1.48, 0.0),
            );
            let sphere_home = scene.world_position(sphere_node);
            swatches.push(MaterialSwatch {
                name: spec.name,
                short_name: spec.short_name,
                default_chip_hex: spec.chip_hex,
                active_chip_hex: spec.chip_hex,
                sphere_node,
                trim_node,
                default_material: spec.material,
                live_material: spec.material,
                sphere_home,
                bob: SpringValue::underdamped(0.0, 110.0, 0.36),
            });
        }

        Self {
            scene,
            swatches,
            selected: 0,
            focused: None,
        }
    }

    /// Maps a [`NodeId`] back to its swatch index (`0..6`) if it belongs to one of the 6 spheres.
    pub fn swatch_for_node(&self, node: NodeId) -> Option<usize> {
        self.swatches.iter().position(|s| s.sphere_node == node)
    }

    /// Raycasts `(x, y)` in screen space and returns `(hit_node, optional_swatch_index)`.
    pub fn pick_screen(
        &self,
        camera: &Camera,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
    ) -> (Option<NodeId>, Option<usize>) {
        let hit = self.scene.pick_screen(camera, x, y, width, height);
        let node = hit.map(|h| h.tag);
        let swatch = node.and_then(|n| self.swatch_for_node(n));
        (node, swatch)
    }

    /// Selects and focuses swatch `index`, impulsing its bob spring and returning the close-up
    /// [`CameraPreset`] target (`hud_offset_x` shifts focus `+X` when a right-hand HUD card is visible).
    pub fn select_and_focus(
        &mut self,
        index: usize,
        hud_offset_x: f32,
        distance: f32,
    ) -> Option<CameraPreset> {
        let swatch = self.swatches.get_mut(index)?;
        swatch.bob.impulse(4.2);
        let focus = swatch.sphere_home + Vec3::new(hud_offset_x, 0.0, 0.0);
        let yaw = (swatch.sphere_home.x * 0.045).clamp(-0.35, 0.35);
        self.selected = index;
        self.focused = Some(index);
        Some(CameraPreset {
            focus,
            yaw,
            pitch: 0.18,
            distance,
            fov_y: 0.60,
        })
    }

    fn sync_selected_to_scene(&mut self) {
        let idx = self.selected;
        let Some(sw) = self.swatches.get(idx) else {
            return;
        };
        let live = sw.live_material;
        let sphere_node = sw.sphere_node;
        let trim_node = sw.trim_node;
        let chip_rgb = srgb_to_linear(hex_rgb(sw.active_chip_hex));
        if let Some(mat) = self.scene.material_mut(sphere_node) {
            *mat = live;
        }
        if let Some(trim_mat) = self.scene.material_mut(trim_node) {
            trim_mat.color = chip_rgb;
        }
    }

    /// Sets a normalized `[0, 1]` slider value for `param` on the currently selected sphere.
    pub fn set_param(&mut self, param: PbrParam, unit_t: f32) {
        let t = unit_t.clamp(0.0, 1.0);
        match param {
            PbrParam::Metallic => self.set_metallic(t),
            PbrParam::Roughness => self.set_roughness(0.04 + (1.0 - 0.04) * t),
            PbrParam::Rim => self.set_rim(t),
            PbrParam::Emissive => self.set_emissive(2.0 * t),
        }
    }

    /// Sets `metallic` (`0.0..=1.0`) on the currently selected sphere.
    pub fn set_metallic(&mut self, metallic: f32) {
        if let Some(sw) = self.swatches.get_mut(self.selected) {
            sw.live_material.metallic = metallic.clamp(0.0, 1.0);
        }
        self.sync_selected_to_scene();
    }

    /// Sets `roughness` (`0.04..=1.0`) on the currently selected sphere.
    pub fn set_roughness(&mut self, roughness: f32) {
        if let Some(sw) = self.swatches.get_mut(self.selected) {
            sw.live_material.roughness = roughness.clamp(0.04, 1.0);
        }
        self.sync_selected_to_scene();
    }

    /// Sets Fresnel `rim` (`0.0..=1.0`) on the currently selected sphere.
    pub fn set_rim(&mut self, rim: f32) {
        if let Some(sw) = self.swatches.get_mut(self.selected) {
            sw.live_material.rim = rim.clamp(0.0, 1.0);
        }
        self.sync_selected_to_scene();
    }

    /// Sets `emissive` (`0.0..=2.0`) on the currently selected sphere.
    pub fn set_emissive(&mut self, emissive: f32) {
        if let Some(sw) = self.swatches.get_mut(self.selected) {
            sw.live_material.emissive = emissive.clamp(0.0, 2.0);
        }
        self.sync_selected_to_scene();
    }

    /// Applies an sRGB `0xRRGGBB` albedo tint to the currently selected sphere and its trim.
    pub fn set_albedo_tint(&mut self, hex_srgb: u32) {
        if let Some(sw) = self.swatches.get_mut(self.selected) {
            sw.active_chip_hex = hex_srgb;
            sw.live_material.color = srgb_to_linear(hex_rgb(hex_srgb));
        }
        self.sync_selected_to_scene();
    }

    /// Restores the currently selected sphere back to its factory [`StandardMaterial`] preset.
    pub fn reset_selected_preset(&mut self) {
        if let Some(sw) = self.swatches.get_mut(self.selected) {
            sw.live_material = sw.default_material;
            sw.active_chip_hex = sw.default_chip_hex;
            sw.bob.impulse(3.2);
        }
        self.sync_selected_to_scene();
    }

    /// Sends a left-to-right vertical spring wave across all 6 spheres (`[R]`).
    pub fn wave(&mut self) {
        for (i, s) in self.swatches.iter_mut().enumerate() {
            s.bob.impulse(4.8 - i as f32 * 0.35);
        }
    }

    /// Steps sphere bob springs, pedestal trim spin, and golden orbital [`RibbonCurve`]s.
    ///
    /// When `highlight_selected` is `true` (`rune-embed` Studio HUD), [`Self::selected`] always
    /// receives the active pedestal trim glow; when `false` (`demo`), only [`Self::focused`] or
    /// `hovered_swatch` is highlighted.
    pub fn step(
        &mut self,
        dt: f32,
        hovered_swatch: Option<usize>,
        highlight_selected: bool,
        time: f32,
    ) {
        self.scene.time = time;
        for (i, s) in self.swatches.iter_mut().enumerate() {
            s.bob.step(dt);
            let is_primary = if highlight_selected {
                self.selected == i
            } else {
                self.focused == Some(i)
            };
            let active = is_primary || hovered_swatch == Some(i);
            let idle = (time * 1.4 + i as f32 * 0.9).sin() * 0.035;
            if let Some(tf) = self.scene.transform_mut(s.sphere_node) {
                tf.position.y = 1.48 + idle + s.bob.value * 0.22;
                tf.scale = Vec3::splat(if is_primary || (!highlight_selected && active) {
                    0.80 / 0.76
                } else {
                    1.0
                });
            }
            if let Some(tf) = self.scene.transform_mut(s.trim_node) {
                tf.rotation = Quat::from_rotation_y(i as f32 * 0.12 + time * 0.15);
            }
            if let Some(mat) = self.scene.material_mut(s.trim_node) {
                mat.emissive = if active { 0.48 } else { 0.0 };
            }
            if let Some(mat) = self.scene.material_mut(s.sphere_node) {
                let mut m = s.live_material;
                if !highlight_selected && active && m.emissive < 0.5 {
                    m.rim = (m.rim + 0.25).min(1.0);
                }
                *mat = m;
            }
        }

        let gold = self.swatches[0].default_material.color;
        self.scene.clear_ribbons();
        let ring_pts: Vec<Vec3> = (0..72)
            .map(|k| {
                let a = TAU * k as f32 / 72.0 + time * 0.25;
                Vec3::new(
                    a.cos() * 6.6,
                    0.2 + (a * 2.0).sin() * 0.08,
                    a.sin() * 1.9 - 0.05,
                )
            })
            .collect();
        self.scene
            .add_ribbon(RibbonCurve::polyline(ring_pts, true, 0.055, gold, 0.65));
        self.scene.add_ribbon(RibbonCurve::bezier(
            Vec3::new(-5.8, 2.5, -1.2),
            Vec3::new(0.0, 3.35 + (time * 0.8).sin() * 0.18, -2.0),
            Vec3::new(5.8, 2.5, -1.2),
            0.06,
            gold,
            0.55,
            40,
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn materials_studio_setters_and_reset_keep_scene_materials_in_sync() {
        let mut studio = MaterialsStudio::new();
        assert_eq!(studio.swatches.len(), 6);
        studio.selected = 2;
        let factory = studio.swatches[2].default_material;

        studio.set_metallic(0.91);
        studio.set_roughness(0.18);
        studio.set_rim(0.72);
        studio.set_emissive(0.44);
        studio.set_albedo_tint(ALBEDO_TINTS[6].1);
        assert!(studio.swatches[2].is_modified());

        let node = studio.swatches[2].sphere_node;
        let scene_mat = studio
            .scene
            .meshes()
            .iter()
            .find(|m| m.node == node)
            .expect("sphere mesh")
            .material;
        assert!((scene_mat.metallic - 0.91).abs() < 1e-4);
        assert!((scene_mat.roughness - 0.18).abs() < 1e-4);
        assert!((scene_mat.rim - 0.72).abs() < 1e-4);
        assert!((scene_mat.emissive - 0.44).abs() < 1e-4);

        studio.reset_selected_preset();
        assert!(!studio.swatches[2].is_modified());
        assert_eq!(studio.swatches[2].live_material, factory);
    }
}
