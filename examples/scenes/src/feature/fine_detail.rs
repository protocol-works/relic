//! Feature scene `fine-detail`: geometry thinner than a pixel, alpha-cutout mesh and pin-point
//! highlights, to compare the anti-aliasing modes a host offers.

use relic_core::glam::{Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    BoxGeometry, ConeGeometry, CylinderGeometry, Mesh, NodeId, PlaneGeometry, Scene,
    SphereGeometry, StandardMaterial, Texture2D, Transform,
};

use super::{AntiAliasing, Control, ControlInput, FeatureInfo, FeatureScene, stage};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x0b0e14;
/// Anti-aliasing modes in the order the control lists them.
const MODES: [AntiAliasing; 4] = [
    AntiAliasing::Off,
    AntiAliasing::Fxaa,
    AntiAliasing::Smaa,
    AntiAliasing::Taa,
];
const MODE_LABELS: &[&str] = &["Off", "FXAA", "SMAA", "TAA"];
const DEFAULT_MODE: usize = 3;
/// Turntable speed in radians per second.
const SPIN_RATE: f32 = 0.25;

/// Fence panel size and how many mesh diamonds repeat across it.
const FENCE: (f32, f32) = (5.0, 1.8);
const FENCE_REPEAT: (f32, f32) = (20.0, 7.2);
/// Texels per diamond and wire thickness in texels.
const MESH_TEXELS: u32 = 64;
const WIRE_TEXELS: f32 = 5.0;

/// A chain-link fence, a span of thin cables, tufts of grass blades and a row of polished
/// beads on a turntable. Each is a classic aliasing case: sub-pixel cylinders break up into
/// dashes, an alpha-tested mesh crawls, blades stair-step and tiny highlights flicker.
#[derive(Clone, Debug)]
pub struct FineDetail {
    scene: Scene,
    table: NodeId,
    mode: usize,
    spin: bool,
    angle: f32,
}

impl Default for FineDetail {
    fn default() -> Self {
        Self::new()
    }
}

/// One diamond of chain-link wire as RGBA: grey wire, transparent holes, for alpha testing.
fn chain_link_texture() -> Texture2D {
    let n = MESH_TEXELS;
    let mut rgba = Vec::with_capacity((n * n * 4) as usize);
    for y in 0..n {
        for x in 0..n {
            // Distance to the two diagonals that wrap around the tile.
            let (u, v) = (x as f32 + 0.5, y as f32 + 0.5);
            let size = n as f32;
            let d1 = (u - v).rem_euclid(size);
            let d2 = (u + v).rem_euclid(size);
            let near = |d: f32| d.min(size - d) / std::f32::consts::SQRT_2;
            let coverage = (WIRE_TEXELS * 0.5 + 0.5 - near(d1).min(near(d2))).clamp(0.0, 1.0);
            rgba.extend_from_slice(&[200, 204, 210, (coverage * 255.0) as u8]);
        }
    }
    Texture2D::from_rgba8(n, n, rgba)
}

impl FineDetail {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "fine-detail",
        title: "Fine Detail",
        summary: "Cables thinner than a pixel, an alpha-cut chain-link fence, grass blades and \
                  polished beads: what aliasing looks like. Switch between no anti-aliasing, \
                  FXAA, SMAA and temporal anti-aliasing, which accumulates jittered frames and \
                  then rests.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 1.15, 0.2),
            yaw: 0.38,
            pitch: 0.08,
            distance: 4.6,
            fov_y: 0.8,
        },
    };

    /// Builds the scene with temporal anti-aliasing selected and the turntable still.
    pub fn new() -> Self {
        let mut scene = stage::studio(BACKGROUND_HEX);
        stage::add_floor(&mut scene, 14.0, 10.0, 0.0);
        let table = scene.add_group("Turntable", Transform::default());

        // Chain-link fence: an alpha-tested plane between two posts.
        let link = scene.add_texture(chain_link_texture());
        let wire = StandardMaterial::from_hex(0xc8ccd2)
            .with_metallic(0.9)
            .with_roughness(0.35)
            .with_albedo_map(link)
            .with_uv_scale(FENCE_REPEAT.0, FENCE_REPEAT.1)
            .with_alpha_cutoff(0.5)
            .with_double_sided(true);
        scene.add_mesh_to(
            table,
            Mesh::new(PlaneGeometry::new(FENCE.0, FENCE.1), wire)
                .with_name("Chain link")
                .with_xyz(0.0, 0.1 + FENCE.1 * 0.5, -0.6)
                .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
        );
        let steel = StandardMaterial::chrome().with_roughness(0.2);
        for x in [-FENCE.0 * 0.5, FENCE.0 * 0.5] {
            scene.add_mesh_to(
                table,
                Mesh::new(CylinderGeometry::uniform(0.04, 2.6, 16), steel)
                    .with_name("Post")
                    .with_xyz(x, 1.3, -0.6),
            );
        }

        // Cables strung between the post tops, each slightly thinner and lower than the last.
        for i in 0..6 {
            let radius = 0.012 - i as f32 * 0.0015;
            let y = 2.5 - i as f32 * 0.07;
            let tilt = 0.012 * i as f32;
            scene.add_mesh_to(
                table,
                Mesh::new(CylinderGeometry::uniform(radius, FENCE.0, 8), steel)
                    .with_name("Cable")
                    .with_xyz(0.0, y, -0.6 + i as f32 * 0.05)
                    .with_rotation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2 + tilt)),
            );
        }

        // Grass: tufts of thin cones leaning at hashed angles.
        let grass = StandardMaterial::from_hex(0x7fb24a).with_roughness(0.6);
        for i in 0..90 {
            let x = (hash(i, 0) - 0.5) * 4.6;
            let z = 0.1 + hash(i, 1) * 1.4;
            let height = 0.25 + hash(i, 2) * 0.35;
            let lean = Quat::from_rotation_z((hash(i, 3) - 0.5) * 0.6)
                * Quat::from_rotation_x((hash(i, 4) - 0.5) * 0.6);
            scene.add_mesh_to(
                table,
                Mesh::new(ConeGeometry::new(0.012, height, 5), grass)
                    .with_name("Blade")
                    .with_xyz(x, height * 0.5, z)
                    .with_rotation(lean),
            );
        }

        // Polished beads on a rail: each catches the key light in a highlight a pixel or two wide.
        scene.add_mesh_to(
            table,
            Mesh::new(BoxGeometry::new(4.4, 0.04, 0.04), steel)
                .with_name("Rail")
                .with_xyz(0.0, 0.5, 1.2),
        );
        for i in 0..12 {
            let material = if i % 2 == 0 {
                StandardMaterial::chrome().with_roughness(0.05)
            } else {
                StandardMaterial::gold().with_roughness(0.08)
            };
            scene.add_mesh_to(
                table,
                Mesh::new(SphereGeometry::new(0.07, 32), material)
                    .with_name("Bead")
                    .with_xyz(-2.0 + i as f32 * 0.364, 0.61, 1.2),
            );
        }

        Self {
            scene,
            table,
            mode: DEFAULT_MODE,
            spin: false,
            angle: 0.0,
        }
    }

    fn sync_table(&mut self) {
        if let Some(transform) = self.scene.transform_mut(self.table) {
            transform.rotation = Quat::from_rotation_y(self.angle);
        }
    }
}

impl FeatureScene for FineDetail {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn step(&mut self, dt: f32) {
        if self.spin && dt > 0.0 && dt.is_finite() {
            self.angle = (self.angle + dt * SPIN_RATE).rem_euclid(std::f32::consts::TAU);
            self.sync_table();
        }
    }

    fn is_animating(&self) -> bool {
        self.spin
    }

    fn anti_aliasing(&self) -> Option<AntiAliasing> {
        MODES.get(self.mode).copied()
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::choice("anti-aliasing", "Anti-aliasing", MODE_LABELS, self.mode)
                .with_hint("TAA settles over a few frames, then rests"),
            Control::toggle("spin", "Turntable", self.spin)
                .with_hint("Motion: TAA follows moving objects without trails"),
            Control::action("reset", "Reset"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("anti-aliasing", ControlInput::Choice(index)) if index < MODES.len() => {
                self.mode = index;
            }
            ("spin", ControlInput::Toggle(on)) => self.spin = on,
            ("reset", ControlInput::Action) => *self = Self::new(),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_chain_link_tile_has_wire_and_holes_and_wraps_seamlessly() {
        let texture = chain_link_texture();
        let alpha = |x: u32, y: u32| texture.rgba()[((y * MESH_TEXELS + x) * 4 + 3) as usize];
        let n = MESH_TEXELS;
        assert_eq!(alpha(0, 0), 255, "wires cross at the corner");
        assert_eq!(alpha(n / 2, n / 2), 255, "and mid-tile");
        assert_eq!(alpha(n / 2, 0), 0, "a hole between the crossings");
        // Mirror-symmetric, so opposite edges match and the tile repeats without seams.
        for i in 0..n {
            for j in 0..n {
                assert_eq!(alpha(i, j), alpha(n - 1 - i, j));
            }
        }
    }

    #[test]
    fn the_mode_choice_reaches_the_host_and_a_still_turntable_lets_it_rest() {
        let mut detail = FineDetail::new();
        assert_eq!(detail.anti_aliasing(), Some(AntiAliasing::Taa));
        detail.apply("anti-aliasing", ControlInput::Choice(2));
        assert_eq!(detail.anti_aliasing(), Some(AntiAliasing::Smaa));
        detail.apply("anti-aliasing", ControlInput::Choice(9));
        assert_eq!(detail.anti_aliasing(), Some(AntiAliasing::Smaa));

        assert!(!detail.is_animating());
        detail.step(1.0);
        assert_eq!(detail.angle, 0.0);
        detail.apply("spin", ControlInput::Toggle(true));
        assert!(detail.is_animating());
        detail.step(1.0);
        assert!((detail.angle - SPIN_RATE).abs() < 1e-6);

        detail.apply("reset", ControlInput::Action);
        assert_eq!(detail.controls(), FineDetail::new().controls());
    }
}
