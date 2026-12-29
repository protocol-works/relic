//! Feature scene `surface-weathering`: sunlit stone courtyard showcasing procedural world-space
//! [`SurfaceWeathering`] deposits (alpine snow, forest moss, desert dust, and oxidized bronze
//! patina) driven by world normal, elevation band, AO crevices, and 3D procedural FBM noise.

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, AtmosphereConfig, BoxGeometry, CylinderGeometry, DirectionalLight,
    HemisphereLight, Mesh, NodeId, PlaneGeometry, Scene, SphereGeometry, StandardMaterial,
    SurfaceWeathering, TorusGeometry,
};

use super::{Control, ControlInput, FeatureInfo, FeatureScene, FeatureToneMapping, Readout};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x223044;

/// Sunlit courtyard comparing procedural alpine snow, forest moss, desert dust, and oxidized
/// bronze patina across stone plinths, columns, and sculpted tori.
#[derive(Clone, Debug)]
pub struct SurfaceWeatheringShowcase {
    scene: Scene,
    amount: f32,
    noise_strength: f32,
    snow_nodes: Vec<NodeId>,
    moss_nodes: Vec<NodeId>,
    dust_nodes: Vec<NodeId>,
    patina_nodes: Vec<NodeId>,
}

impl Default for SurfaceWeatheringShowcase {
    fn default() -> Self {
        Self::new()
    }
}

impl SurfaceWeatheringShowcase {
    /// Registry metadata for `surface-weathering`.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "surface-weathering",
        title: "Surface Weathering",
        summary: "Zero-texture procedural world-space surface weathering: alpine snow, forest \
                  moss, warm desert dust, and verdigris bronze patina driven by world-space \
                  slope, elevation bands, AO crevices, and 3D FBM noise.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 1.35, 0.0),
            yaw: 0.22,
            pitch: 0.26,
            distance: 9.8,
            fov_y: 0.62,
        },
    };

    /// Builds the four-bay weathering gallery.
    pub fn new() -> Self {
        let mut demo = Self {
            scene: Scene::new(),
            amount: 0.90,
            noise_strength: 0.48,
            snow_nodes: Vec::new(),
            moss_nodes: Vec::new(),
            dust_nodes: Vec::new(),
            patina_nodes: Vec::new(),
        };
        demo.build_scene();
        demo
    }

    fn snow_mat(&self) -> StandardMaterial {
        StandardMaterial::dielectric_hex(0x32363e, 0.84).with_weathering(
            SurfaceWeathering::snow(self.amount)
                .with_noise(2.2, self.noise_strength)
                .with_height_band(0.45, 0.55),
        )
    }

    fn moss_mat(&self) -> StandardMaterial {
        StandardMaterial::dielectric_hex(0x423e36, 0.86).with_weathering(
            SurfaceWeathering::moss(self.amount)
                .with_noise(3.0, self.noise_strength)
                .with_height_band(2.2, -1.6),
        )
    }

    fn dust_mat(&self) -> StandardMaterial {
        StandardMaterial::dielectric_hex(0x3b312a, 0.78).with_weathering(
            SurfaceWeathering::dust(self.amount).with_noise(2.6, self.noise_strength),
        )
    }

    fn patina_mat(&self) -> StandardMaterial {
        StandardMaterial::metal_hex(0x9e5e2a, 0.24).with_weathering(
            SurfaceWeathering::patina(self.amount).with_noise(3.4, self.noise_strength),
        )
    }

    fn build_scene(&mut self) {
        self.scene.atmosphere = Some(AtmosphereConfig::golden_hour());
        self.scene.ambient_light = AmbientLight::new(0x7c90ac, 0.08);
        self.scene.hemisphere_light = Some(HemisphereLight::new(0x88a4c8, 0x2a251f, 0.20));
        self.scene.add_directional_light(
            DirectionalLight::new(Vec3::new(-0.55, -0.78, -0.30), 1.55)
                .with_color_hex(0xffebd0)
                .with_cast_shadow(true),
        );

        let floor_mat = StandardMaterial::dielectric_hex(0x36383b, 0.88)
            .with_weathering(SurfaceWeathering::dust(0.28).with_noise(1.4, 0.5));
        self.scene
            .add_mesh(Mesh::new(PlaneGeometry::new(26.0, 26.0), floor_mat));

        let bays: [(f32, usize); 4] = [(-3.9, 0), (-1.3, 1), (1.3, 2), (3.9, 3)];
        let mats = [
            self.snow_mat(),
            self.moss_mat(),
            self.dust_mat(),
            self.patina_mat(),
        ];

        for (x, kind) in bays {
            let mat = mats[kind];
            let plinth = self.scene.add_mesh(
                Mesh::new(BoxGeometry::new(1.85, 0.85, 1.85), mat).with_xyz(x, 0.425, 0.0),
            );
            let column = self.scene.add_mesh(
                Mesh::new(CylinderGeometry::uniform(0.38, 1.35, 48), mat).with_xyz(x, 1.525, 0.0),
            );
            let torus = self.scene.add_mesh(
                Mesh::new(TorusGeometry::new(0.62, 0.24, 32, 64), mat).with_xyz(x, 2.38, 0.0),
            );
            let orb = self
                .scene
                .add_mesh(Mesh::new(SphereGeometry::new(0.42, 48), mat).with_xyz(x, 1.25, 1.15));
            let target = match kind {
                0 => &mut self.snow_nodes,
                1 => &mut self.moss_nodes,
                2 => &mut self.dust_nodes,
                _ => &mut self.patina_nodes,
            };
            target.extend([plinth, column, torus, orb]);
        }
    }

    fn sync_materials(&mut self) {
        let snow = self.snow_mat();
        let moss = self.moss_mat();
        let dust = self.dust_mat();
        let patina = self.patina_mat();
        for &id in &self.snow_nodes {
            if let Some(m) = self.scene.mesh_mut(id) {
                m.material = snow;
            }
        }
        for &id in &self.moss_nodes {
            if let Some(m) = self.scene.mesh_mut(id) {
                m.material = moss;
            }
        }
        for &id in &self.dust_nodes {
            if let Some(m) = self.scene.mesh_mut(id) {
                m.material = dust;
            }
        }
        for &id in &self.patina_nodes {
            if let Some(m) = self.scene.mesh_mut(id) {
                m.material = patina;
            }
        }
    }
}

impl FeatureScene for SurfaceWeatheringShowcase {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::slider("amount", "Weathering", self.amount, 0.0, 1.0),
            Control::slider("noise", "Noise Breakup", self.noise_strength, 0.0, 1.0),
        ]
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new("Bays", "Snow · Moss · Dust · Patina"),
            Readout::new("Amount", format!("{:.0}%", self.amount * 100.0)),
        ]
    }

    fn apply(&mut self, id: &str, input: ControlInput<'_>) {
        match (id, input) {
            ("amount", ControlInput::Slider(v)) if v.is_finite() => {
                self.amount = v.clamp(0.0, 1.0);
                self.sync_materials();
            }
            ("noise", ControlInput::Slider(v)) if v.is_finite() => {
                self.noise_strength = v.clamp(0.0, 1.0);
                self.sync_materials();
            }
            _ => {}
        }
    }
}
