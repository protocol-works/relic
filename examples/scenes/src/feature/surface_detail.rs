//! Feature scene `surface-detail`: a stone-tiled floor beside a brick wall, with a grain detail
//! map and parallax occlusion to switch on and off.

use relic_core::Scene;
use relic_core::glam::Vec3;

use super::{AntiAliasing, Control, ControlInput, FeatureInfo, FeatureScene};
use crate::perf::CameraPreset;

#[path = "surface_detail/surfaces.rs"]
mod surfaces;

use surfaces::{Layers, SKY_HEX, SurfaceDetailScene};

/// Highest parallax depth the slider offers, as a multiple of the authored one.
const MAX_DEPTH: f32 = 2.0;

/// Tiled stone and brick whose repeat and flatness give them away, and the two layers that fix
/// that: a grain detail map tiled at its own scale, and parallax occlusion that sinks the
/// joints behind the tile and brick edges.
#[derive(Clone, Debug)]
pub struct SurfaceDetail {
    surfaces: SurfaceDetailScene,
    detail: bool,
    detail_strength: f32,
    parallax: bool,
    depth: f32,
}

impl Default for SurfaceDetail {
    fn default() -> Self {
        Self::new()
    }
}

impl SurfaceDetail {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "surface-detail",
        title: "Surface Detail",
        summary: "A stone floor and a brick wall from tiling textures. A detail map adds grain \
                  at its own scale, which hides the repeat at a distance; parallax occlusion \
                  sinks the grout and mortar behind the tile and brick edges. Look along the \
                  wall at a grazing angle to see the depth.",
        background_hex: SKY_HEX,
        home: CameraPreset {
            focus: Vec3::new(-3.2, 0.5, -0.6),
            yaw: 0.6,
            pitch: 0.16,
            distance: 3.4,
            fov_y: 0.75,
        },
    };

    /// Builds the scene with both layers on at their authored strength.
    pub fn new() -> Self {
        Self {
            surfaces: SurfaceDetailScene::new(Layers::FULL),
            detail: true,
            detail_strength: 1.0,
            parallax: true,
            depth: 1.0,
        }
    }

    /// The layers the controls ask for.
    fn layers(&self) -> Layers {
        Layers {
            detail: if self.detail {
                self.detail_strength
            } else {
                0.0
            },
            parallax: if self.parallax { self.depth } else { 0.0 },
        }
    }
}

impl FeatureScene for SurfaceDetail {
    fn scene(&self) -> &Scene {
        &self.surfaces.scene
    }

    fn anti_aliasing(&self) -> Option<AntiAliasing> {
        // Fine grain and steep parallax steps both shimmer without it.
        Some(AntiAliasing::Taa)
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::toggle("detail", "Detail map", self.detail)
                .with_hint("Grain at its own scale breaks up the repeat"),
            Control::slider(
                "detail-strength",
                "Detail strength",
                self.detail_strength,
                0.0,
                1.0,
            ),
            Control::toggle("parallax", "Parallax occlusion", self.parallax)
                .with_hint("Grout and mortar sink behind the edges"),
            Control::slider("depth", "Parallax depth", self.depth, 0.0, MAX_DEPTH),
            Control::action("reset", "Reset"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("detail", ControlInput::Toggle(on)) => self.detail = on,
            ("parallax", ControlInput::Toggle(on)) => self.parallax = on,
            ("detail-strength", ControlInput::Slider(v)) if v.is_finite() => {
                self.detail_strength = v.clamp(0.0, 1.0);
            }
            ("depth", ControlInput::Slider(v)) if v.is_finite() => {
                self.depth = v.clamp(0.0, MAX_DEPTH);
            }
            ("reset", ControlInput::Action) => {
                *self = Self::new();
                return;
            }
            _ => return,
        }
        let layers = self.layers();
        self.surfaces.set_layers(layers);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The floor's and the wall's materials, in that order.
    fn materials(scene: &SurfaceDetail) -> Vec<relic_core::StandardMaterial> {
        scene.scene().meshes().iter().map(|m| m.material).collect()
    }

    #[test]
    fn the_toggles_and_sliders_reach_both_materials() {
        let mut scene = SurfaceDetail::new();
        assert!(
            materials(&scene)
                .iter()
                .all(|m| m.detail_map.is_some() && m.parallax.is_some())
        );

        scene.apply("detail", ControlInput::Toggle(false));
        scene.apply("parallax", ControlInput::Toggle(false));
        assert!(materials(&scene).iter().all(|m| !m.has_surface_detail()));

        scene.apply("detail", ControlInput::Toggle(true));
        scene.apply("detail-strength", ControlInput::Slider(0.5));
        let floor = materials(&scene)[0];
        let detail = floor.detail_map.expect("detail back on");
        assert!((detail.albedo_strength - 0.5).abs() < 1e-6);
        assert!(floor.parallax.is_none(), "parallax stays off");

        scene.apply("parallax", ControlInput::Toggle(true));
        scene.apply("depth", ControlInput::Slider(9.0));
        scene.apply("depth", ControlInput::Slider(f32::NAN));
        let depth = materials(&scene)[0]
            .parallax
            .expect("parallax back on")
            .scale;
        assert!(
            (depth - 0.02 * MAX_DEPTH).abs() < 1e-6,
            "clamped, NaN ignored"
        );

        scene.apply("reset", ControlInput::Action);
        assert_eq!(scene.controls(), SurfaceDetail::new().controls());
        assert_eq!(materials(&scene), materials(&SurfaceDetail::new()));
    }
}
