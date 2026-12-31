//! Architectural atelier stage, lighting rig, and material presets for [`super::PrefabEditor`].

use std::f32::consts::FRAC_PI_2;

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, Camera, CapsuleGeometry, ConeGeometry, CylinderGeometry,
    DirectionalLight, EnvironmentConfig, EnvironmentMap, HemisphereLight, Mesh, NodeId,
    PhysicalMaterial, PlaneGeometry, PointLight, Scene, SphereGeometry, SpotLight,
    StandardMaterial, TorusGeometry, Transform,
};

use super::Gesture;
use crate::perf::CameraPreset;

const ORBIT_RAD_PER_PX: f32 = 0.0072;
const MIN_PITCH: f32 = -0.15;
const MAX_PITCH: f32 = 1.28;
const MIN_DIST: f32 = 3.2;
const MAX_DIST: f32 = 24.0;

/// Deterministic zero-lag orbit camera state so [`super::PrefabEditor`] always knows the exact
/// camera pose for gizmo syncing and `.relicscene` camera round-trips while resting at `0%` GPU.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct EditorOrbit {
    home: CameraPreset,
    focus: Vec3,
    yaw: f32,
    pitch: f32,
    distance: f32,
    fov_y: f32,
}

impl EditorOrbit {
    pub(super) const fn from_preset(home: CameraPreset) -> Self {
        Self {
            home,
            focus: home.focus,
            yaw: home.yaw,
            pitch: home.pitch,
            distance: home.distance,
            fov_y: home.fov_y,
        }
    }

    pub(super) fn reset(&mut self) {
        *self = Self::from_preset(self.home);
    }

    pub(super) fn adopt_camera(&mut self, cam: &Camera) {
        let offset = cam.eye - cam.target;
        let dist = offset.length().clamp(MIN_DIST, MAX_DIST);
        let dir = offset / dist.max(1e-4);
        self.focus = cam.target;
        self.distance = dist;
        self.pitch = dir.y.clamp(-0.99, 0.99).asin().clamp(MIN_PITCH, MAX_PITCH);
        self.yaw = dir.x.atan2(dir.z);
        if let Some(fov) = cam.projection.vertical_fov_rad() {
            self.fov_y = fov.clamp(0.25, 1.45);
        }
    }

    pub(super) fn camera(&self, aspect: f32) -> Camera {
        let (sp, cp) = self.pitch.sin_cos();
        let (sy, cy) = self.yaw.sin_cos();
        let eye = self.focus + Vec3::new(cp * sy, sp, cp * cy) * self.distance;
        Camera::perspective(
            eye,
            self.focus,
            Vec3::Y,
            self.fov_y,
            aspect.max(1e-4),
            0.1,
            100.0,
        )
    }

    pub(super) fn apply_gesture(&mut self, gesture: Gesture) -> bool {
        match gesture {
            Gesture::Orbit { dx, dy } => {
                self.yaw -= dx * ORBIT_RAD_PER_PX;
                self.pitch = (self.pitch + dy * ORBIT_RAD_PER_PX).clamp(MIN_PITCH, MAX_PITCH);
                true
            }
            Gesture::Pan {
                dx,
                dy,
                viewport_height,
            } => {
                let scale =
                    2.0 * (self.fov_y * 0.5).tan() * self.distance / viewport_height.max(1.0);
                let cam = self.camera(16.0 / 9.0);
                let fwd = cam.forward();
                let right = fwd.cross(Vec3::Y).normalize_or(Vec3::X);
                let up = right.cross(fwd).normalize_or(Vec3::Y);
                self.focus += (-right * dx + up * dy) * scale;
                true
            }
            Gesture::Zoom { factor } => {
                if factor.is_finite() && factor > 0.0 {
                    self.distance = (self.distance * factor).clamp(MIN_DIST, MAX_DIST);
                }
                true
            }
            Gesture::Home => {
                self.reset();
                false
            }
        }
    }
}

/// Deep architectural slate clear color (`0x0c1018`).
pub(super) const BACKGROUND_HEX: u32 = 0x0c1018;

/// Labels for the 4 built-in selectable hero sculptures.
pub(super) const HERO_NAMES: [&str; 4] = [
    "Solar Torus",
    "Crown Sphere",
    "Cobalt Spire",
    "Emerald Core",
];

/// Labels for [`PrefabMaterialPreset`].
pub(super) const PRESET_NAMES: [&str; 5] = ["Gold", "Obsidian", "Cobalt", "Emerald", "Marble"];

/// Authoring material presets selectable in the live inspector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PrefabMaterialPreset {
    /// Mirror-polished liquid gold conductor.
    #[default]
    Gold,
    /// Gloss-coated dark volcanic obsidian.
    Obsidian,
    /// Royal cobalt metallic-flake clearcoat lacquer.
    Cobalt,
    /// Deep jewel emerald clearcoat lacquer.
    Emerald,
    /// Warm Carrara satin marble dielectric.
    Marble,
}

impl PrefabMaterialPreset {
    /// All five presets in UI pill order.
    pub const ALL: [Self; 5] = [
        Self::Gold,
        Self::Obsidian,
        Self::Cobalt,
        Self::Emerald,
        Self::Marble,
    ];

    /// Choice index in [`PRESET_NAMES`].
    pub const fn index(self) -> usize {
        match self {
            Self::Gold => 0,
            Self::Obsidian => 1,
            Self::Cobalt => 2,
            Self::Emerald => 3,
            Self::Marble => 4,
        }
    }

    /// Looks up a preset from its choice index.
    pub fn from_index(index: usize) -> Option<Self> {
        Self::ALL.get(index).copied()
    }

    /// Builds the physically-based [`StandardMaterial`] for this preset.
    pub fn material(self) -> StandardMaterial {
        match self {
            Self::Gold => StandardMaterial::gold().with_roughness(0.10),
            Self::Obsidian => StandardMaterial::obsidian()
                .with_roughness(0.28)
                .with_clearcoat(0.75, 0.08),
            Self::Cobalt => PhysicalMaterial::clearcoat_paint(0x2563eb, 0.22, 0.05),
            Self::Emerald => PhysicalMaterial::clearcoat_paint(0x059669, 0.20, 0.05),
            Self::Marble => StandardMaterial::ceramic()
                .with_color_hex(0xf2ede2)
                .with_roughness(0.16)
                .with_clearcoat(0.45, 0.08),
        }
    }

    /// Nearest matching preset for an arbitrary [`StandardMaterial`] based on linear albedo.
    pub fn nearest_for(mat: &StandardMaterial) -> Self {
        let mut best = Self::Gold;
        let mut best_dist = f32::INFINITY;
        for cand in Self::ALL {
            let ref_mat = cand.material();
            let dr = mat.color[0] - ref_mat.color[0];
            let dg = mat.color[1] - ref_mat.color[1];
            let db = mat.color[2] - ref_mat.color[2];
            let dm = (mat.metallic - ref_mat.metallic) * 0.35;
            let dist = dr * dr + dg * dg + db * db + dm * dm;
            if dist < best_dist {
                best_dist = dist;
                best = cand;
            }
        }
        best
    }
}

/// Applies the softbox HDR IBL environment and ambient/hemisphere base fill to `scene`.
pub(super) fn configure_studio_environment(scene: &mut Scene, background_hex: u32) {
    let softbox = EnvironmentMap::studio_softbox(96, 48);
    let env_cfg = EnvironmentConfig::new(softbox)
        .with_intensity(1.05)
        .with_skybox(true)
        .with_background_blur(0.45)
        .with_background_intensity(0.50);
    *scene = std::mem::take(scene)
        .with_background(background_hex)
        .with_ambient_light(AmbientLight::new(0xdbeafe, 0.16))
        .with_hemisphere_light(HemisphereLight::new(0xbad4ff, 0x1e1812, 0.28))
        .with_environment(env_cfg);
}

/// Constructs the complete architectural gallery stage using 100% parametric primitives and
/// hierarchical groups, returning `(scene, hero_nodes)`.
pub(super) fn build_atelier_studio() -> (Scene, [NodeId; 4]) {
    let mut scene = Scene::new();
    configure_studio_environment(&mut scene, BACKGROUND_HEX);

    scene.directional_light = DirectionalLight::new(Vec3::new(-0.48, 0.78, 0.42), 2.15)
        .with_color_hex(0xfff2de)
        .with_csm(3, 36.0);

    scene.add_spot_light(
        SpotLight::look_at(
            Vec3::new(2.4, 5.4, 2.8),
            Vec3::new(0.0, 1.1, 0.0),
            0xffd79a,
            6.2,
            18.0,
            0.58,
        )
        .with_angles(0.32, 0.58)
        .with_cast_shadow(true),
    );
    scene.add_point_light(PointLight::new(
        Vec3::new(-4.2, 2.9, 2.2),
        0x60a5fa,
        3.4,
        14.0,
    ));

    // Architectural stage group (non-pickable structural backdrop & floor).
    let stage = scene.add_group("Atelier Stage", Transform::IDENTITY);
    let slate_floor = StandardMaterial::from_hex(0x1b202b).with_roughness(0.76);
    let stone_dais = StandardMaterial::from_hex(0x2b3240).with_roughness(0.58);
    let stone_column = StandardMaterial::from_hex(0xd6d1c7).with_roughness(0.42);
    let brass_trim = StandardMaterial::metal_hex(0xd4a84f, 0.22);

    scene.add_mesh_to(
        stage,
        Mesh::new(PlaneGeometry::new(22.0, 16.0), slate_floor)
            .with_name("Gallery Floor")
            .with_pickable(false),
    );
    scene.add_mesh_to(
        stage,
        Mesh::new(CylinderGeometry::uniform(4.25, 0.16, 56), stone_dais)
            .with_name("Stepped Dais")
            .with_xyz(0.0, 0.08, -0.15)
            .with_pickable(false),
    );
    scene.add_mesh_to(
        stage,
        Mesh::new(TorusGeometry::new(4.24, 0.032, 14, 72), brass_trim)
            .with_name("Dais Brass Inlay")
            .with_xyz(0.0, 0.16, -0.15)
            .with_rotation(Quat::from_rotation_x(FRAC_PI_2))
            .with_pickable(false),
    );

    // Rear 5-column architectural colonnade + lintel beam framing the sculptures.
    let colonnade = scene.add_group_to(
        stage,
        "Rear Colonnade",
        Transform::from_xyz(0.0, 0.0, -2.55),
    );
    for i in -2..=2 {
        let x = i as f32 * 1.75;
        scene.add_mesh_to(
            colonnade,
            Mesh::new(CylinderGeometry::new(0.18, 0.22, 3.2, 28), stone_column)
                .with_name(format!("Column {}", i + 3))
                .with_xyz(x, 1.76, 0.0)
                .with_pickable(false),
        );
        scene.add_mesh_to(
            colonnade,
            Mesh::new(BoxGeometry::new(0.56, 0.16, 0.56), stone_dais)
                .with_name(format!("Capital {}", i + 3))
                .with_xyz(x, 3.44, 0.0)
                .with_pickable(false),
        );
    }
    scene.add_mesh_to(
        colonnade,
        Mesh::new(BoxGeometry::new(7.8, 0.26, 0.66), stone_column)
            .with_name("Architrave Beam")
            .with_xyz(0.0, 3.65, 0.0)
            .with_pickable(false),
    );

    // Four 2-tier pedestals hosting the four selectable parametric hero sculptures.
    let add_pedestal = |scene: &mut Scene, label: &str, x: f32, z: f32| -> NodeId {
        let grp = scene.add_group(label, Transform::from_xyz(x, 0.0, z));
        scene.add_mesh_to(
            grp,
            Mesh::new(BoxGeometry::new(0.96, 0.78, 0.96), stone_dais)
                .with_name(format!("{label} Plinth"))
                .with_xyz(0.0, 0.55, 0.0)
                .with_pickable(false),
        );
        scene.add_mesh_to(
            grp,
            Mesh::new(CylinderGeometry::uniform(0.44, 0.07, 32), brass_trim)
                .with_name(format!("{label} Collar"))
                .with_xyz(0.0, 0.975, 0.0)
                .with_pickable(false),
        );
        grp
    };

    let p0 = add_pedestal(&mut scene, "Solar Pedestal", -2.30, 0.30);
    let hero0 = scene.add_mesh_to(
        p0,
        Mesh::new(
            TorusGeometry::new(0.50, 0.165, 28, 72),
            PrefabMaterialPreset::Gold.material(),
        )
        .with_name(HERO_NAMES[0])
        .with_transform(
            Transform::from_xyz(0.0, 1.62, 0.0)
                .with_rotation(Quat::from_rotation_y(0.28) * Quat::from_rotation_x(0.20)),
        ),
    );

    let p1 = add_pedestal(&mut scene, "Crown Pedestal", -0.76, -0.25);
    let hero1 = scene.add_mesh_to(
        p1,
        Mesh::new(
            SphereGeometry::new(0.52, 44),
            PrefabMaterialPreset::Marble.material(),
        )
        .with_name(HERO_NAMES[1])
        .with_xyz(0.0, 1.54, 0.0),
    );

    let p2 = add_pedestal(&mut scene, "Cobalt Pedestal", 0.76, -0.25);
    let hero2 = scene.add_mesh_to(
        p2,
        Mesh::new(
            ConeGeometry::new(0.46, 1.14, 40),
            PrefabMaterialPreset::Cobalt.material(),
        )
        .with_name(HERO_NAMES[2])
        .with_xyz(0.0, 1.58, 0.0),
    );

    let p3 = add_pedestal(&mut scene, "Emerald Pedestal", 2.30, 0.30);
    let hero3 = scene.add_mesh_to(
        p3,
        Mesh::new(
            CapsuleGeometry::new(0.33, 0.54, 16, 36),
            PrefabMaterialPreset::Emerald.material(),
        )
        .with_name(HERO_NAMES[3])
        .with_transform(
            Transform::from_xyz(0.0, 1.60, 0.0).with_rotation(Quat::from_rotation_z(-0.16)),
        ),
    );

    (scene, [hero0, hero1, hero2, hero3])
}
