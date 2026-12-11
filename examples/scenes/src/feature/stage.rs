//! Lighting and floor shared by the feature scenes, so each one reads as part of the same set.

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, DirectionalLight, HemisphereLight, Mesh, NodeId, Scene,
    StandardMaterial,
};

/// Direction toward the key light.
pub(super) const KEY_LIGHT: Vec3 = Vec3::new(-0.5, 0.75, 0.45);

/// An empty scene with the shared three-light studio rig and `background_hex` clear color.
pub(super) fn studio(background_hex: u32) -> Scene {
    Scene::new()
        .with_background(background_hex)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.28))
        .with_hemisphere_light(HemisphereLight::new(0xa9c4ff, 0x1a1410, 0.4))
        .with_directional_light(
            DirectionalLight::new(KEY_LIGHT, 2.2)
                .with_color_hex(0xfff4e6)
                .with_cast_shadow(true),
        )
}

/// Adds a matte slab `width × depth` whose top face is at `y = 0`, centered on `center_z`.
pub(super) fn add_floor(scene: &mut Scene, width: f32, depth: f32, center_z: f32) -> NodeId {
    let floor = StandardMaterial::from_hex(0x2a2e37).with_roughness(0.85);
    scene.add(
        Mesh::new(BoxGeometry::new(width, 0.2, depth), floor)
            .with_name("Floor")
            .with_xyz(0.0, -0.1, center_z),
    )
}
