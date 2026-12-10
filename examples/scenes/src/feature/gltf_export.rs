//! Feature scene `gltf-export`: a small scene written to glTF and read back, shown side by side.

use relic_core::glam::{Quat, Vec2, Vec3};
use relic_core::{
    BoxGeometry, ConeGeometry, ExtrudeGeometry, ExtrudeOptions, GltfAsset, GltfExporter, Mesh,
    NodeId, Scene, SdfAtlasConfig, SdfFontAtlas, SdfTextGeometry, Shape2D, SphereGeometry,
    StandardMaterial, TextAlign, TextOptions, Texture2D, TorusGeometry, parse_glb, parse_gltf,
};

use super::{Control, ControlInput, FeatureInfo, FeatureScene, HostSetup, Readout, stage};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x0b0d12;
/// X of the source scene's pad; the decoded copy stands on a pad mirrored across the origin.
const SOURCE_X: f32 = -2.75;
const COPY_OFFSET: Vec3 = Vec3::new(-2.0 * SOURCE_X, 0.0, 0.0);

const FORMAT_NAMES: [&str; 2] = [".glb", ".gltf"];
const SUBSET_NAMES: [&str; 2] = ["Whole scene", "One subtree"];

/// What an export / import round trip produced.
#[derive(Clone, Debug, PartialEq, Eq)]
struct RoundTrip {
    /// Roots of the decoded copy in the scene.
    roots: Vec<NodeId>,
    bytes: usize,
    nodes: usize,
    meshes: usize,
    materials: usize,
    textures: usize,
}

/// A source scene and the copy decoded from its own glTF export.
///
/// Each combination of format and subset is exported once, the first time it is selected, and
/// its copy is kept and shown or hidden after that.
#[derive(Clone, Debug)]
pub struct GltfRoundTrip {
    scene: Scene,
    /// Export roots: the globe, the pedestal subtree, and the cone.
    roots: [NodeId; 3],
    /// Round trips by `[format][subset]`; `None` until first selected, `Some(None)` if the
    /// export did not parse back.
    copies: [[Option<Option<RoundTrip>>; 2]; 2],
    format: usize,
    subset: usize,
}

impl Default for GltfRoundTrip {
    fn default() -> Self {
        Self::new()
    }
}

/// A flat arrow pointing along `+X`, for the floor between the two pads.
fn arrow_shape() -> Shape2D {
    Shape2D::from_points(&[
        Vec2::new(-0.55, 0.11),
        Vec2::new(0.15, 0.11),
        Vec2::new(0.15, 0.3),
        Vec2::new(0.6, 0.0),
        Vec2::new(0.15, -0.3),
        Vec2::new(0.15, -0.11),
        Vec2::new(-0.55, -0.11),
    ])
}

impl GltfRoundTrip {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "gltf-export",
        title: "glTF Export",
        summary: "The scene on the left is written to glTF with GltfExporter, parsed back, and \
                  instantiated on the right: node hierarchy, meshes, PBR materials, and an \
                  embedded PNG texture. Nothing touches the disk.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 0.85, 0.0),
            yaw: 0.0,
            pitch: 0.24,
            distance: 14.0,
            fov_y: 0.56,
        },
    };

    /// Builds the source scene and its `.glb` copy.
    pub fn new() -> Self {
        let mut scene = stage::studio(BACKGROUND_HEX);
        let pad = StandardMaterial::from_hex(0x2a2e37).with_roughness(0.85);
        for x in [SOURCE_X, -SOURCE_X] {
            scene.add(
                Mesh::new(BoxGeometry::new(4.3, 0.2, 3.6), pad)
                    .with_name("Pad")
                    .with_xyz(x, -0.1, 0.0),
            );
        }
        scene.add(
            Mesh::new(
                ExtrudeGeometry::new(&arrow_shape(), &ExtrudeOptions::default().with_depth(0.05)),
                StandardMaterial::from_hex(0xf4c75c).with_emissive(0.55),
            )
            .with_name("Arrow")
            .with_xyz(0.0, 0.75, 0.0),
        );

        // A textured mesh: the checkerboard is embedded in the export as a PNG.
        let checker = scene.add_texture(Texture2D::checkerboard(64, 8, 0xf2f2f2, 0x2f6fde));
        let globe = scene.add(
            Mesh::new(
                SphereGeometry::new(0.62, 40),
                StandardMaterial::from_hex(0xffffff)
                    .with_roughness(0.45)
                    .with_map(checker),
            )
            .with_name("Globe")
            .with_xyz(SOURCE_X - 1.25, 0.62, 0.35),
        );

        // A three-level hierarchy: the ring and lamp ride on the pedestal's transform.
        let pedestal = scene.add(
            Mesh::new(
                BoxGeometry::new(1.0, 0.36, 1.0),
                StandardMaterial::obsidian(),
            )
            .with_name("Pedestal")
            .with_xyz(SOURCE_X + 0.15, 0.18, -0.25)
            .with_rotation(Quat::from_rotation_y(0.5)),
        );
        let ring = scene.add_mesh_to(
            pedestal,
            Mesh::new(
                TorusGeometry::new(0.5, 0.15, 20, 56),
                StandardMaterial::gold(),
            )
            .with_name("Ring")
            .with_xyz(0.0, 0.92, 0.0)
            .with_rotation(Quat::from_rotation_x(0.45)),
        );
        scene.add_mesh_to(
            ring,
            Mesh::new(
                SphereGeometry::new(0.17, 24),
                StandardMaterial::from_hex(0xff7a3c).with_emissive(2.6),
            )
            .with_name("Lamp")
            .with_xyz(0.0, 0.78, 0.0),
        );

        let cone = scene.add(
            Mesh::new(ConeGeometry::new(0.5, 1.15, 40), StandardMaterial::copper())
                .with_name("Cone")
                .with_xyz(SOURCE_X + 1.45, 0.575, 0.45),
        );

        let mut round_trip = Self {
            scene,
            roots: [globe, pedestal, cone],
            copies: Default::default(),
            format: 0,
            subset: 0,
        };
        round_trip.show_selected();
        round_trip
    }

    /// Exports the selected roots in the selected format and instantiates what parses back.
    fn export(&mut self) -> Option<RoundTrip> {
        let roots: &[NodeId] = if self.subset == 0 {
            &self.roots
        } else {
            &self.roots[1..2]
        };
        let exporter = GltfExporter::new().with_roots(roots.iter().copied());
        let (bytes, asset): (usize, GltfAsset) = if self.format == 0 {
            let glb = exporter.write_glb(&self.scene);
            (glb.len(), parse_glb(&glb).ok()?)
        } else {
            let json = exporter.write_gltf(&self.scene);
            (json.len(), parse_gltf(&json).ok()?)
        };
        let instance = asset.instantiate_into(&mut self.scene);
        for &root in &instance.root_nodes {
            if let Some(transform) = self.scene.transform_mut(root) {
                transform.position += COPY_OFFSET;
            }
        }
        Some(RoundTrip {
            roots: instance.root_nodes,
            bytes,
            nodes: asset.nodes.len(),
            meshes: asset.meshes.len(),
            materials: asset.materials.len(),
            textures: asset.textures.len(),
        })
    }

    /// Shows the copy for the selected format and subset, exporting it first if this is the
    /// first time that combination is selected, and hides the others.
    fn show_selected(&mut self) {
        if self.copies[self.format][self.subset].is_none() {
            let round_trip = self.export();
            self.copies[self.format][self.subset] = Some(round_trip);
        }
        for format in 0..2 {
            for subset in 0..2 {
                let selected = format == self.format && subset == self.subset;
                let roots = match &self.copies[format][subset] {
                    Some(Some(round_trip)) => round_trip.roots.clone(),
                    _ => continue,
                };
                for root in roots {
                    self.scene.set_visible(root, selected);
                }
            }
        }
    }

    fn selected(&self) -> Option<&RoundTrip> {
        self.copies[self.format][self.subset].as_ref()?.as_ref()
    }
}

impl FeatureScene for GltfRoundTrip {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn configure(&mut self, host: &HostSetup<'_>) {
        let Some(font) = host.font else {
            return;
        };
        let atlas = SdfFontAtlas::ascii(font, &SdfAtlasConfig::default());
        let texture = self.scene.add_texture(atlas.texture().clone());
        let ink = SdfFontAtlas::material(texture, 0xe9edf5).with_roughness(0.9);
        let options = TextOptions::default()
            .with_size(0.34)
            .with_align(TextAlign::Center);
        for (label, x) in [("Source scene", SOURCE_X), ("Decoded copy", -SOURCE_X)] {
            self.scene.add(
                Mesh::new(SdfTextGeometry::new(label, font, &atlas, &options), ink)
                    .with_xyz(x, 2.75, 0.0),
            );
        }
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::choice("format", "Format", &FORMAT_NAMES, self.format)
                .with_hint("Binary .glb, or .gltf JSON with base64 buffers"),
            Control::choice("subset", "Export", &SUBSET_NAMES, self.subset)
                .with_hint("with_roots exports just the pedestal and its children"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput) {
        match (control, input) {
            ("format", ControlInput::Choice(index)) if index < FORMAT_NAMES.len() => {
                self.format = index;
            }
            ("subset", ControlInput::Choice(index)) if index < SUBSET_NAMES.len() => {
                self.subset = index;
            }
            _ => return,
        }
        self.show_selected();
    }

    fn readouts(&self) -> Vec<Readout> {
        let Some(round_trip) = self.selected() else {
            return vec![Readout::new("Export", "Failed")];
        };
        vec![
            Readout::new(
                "Size",
                format!("{:.1} KB", round_trip.bytes as f32 / 1024.0),
            ),
            Readout::new("Nodes", round_trip.nodes.to_string()),
            Readout::new("Meshes", round_trip.meshes.to_string()),
            Readout::new("Textures", round_trip.textures.to_string()),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn visible_copy_meshes(scene: &GltfRoundTrip) -> usize {
        let graph = scene.scene.graph();
        scene
            .scene
            .meshes()
            .iter()
            .filter(|mesh| {
                // Right of the arrow and above the pads.
                let at = scene.scene.world_matrix(mesh.node).w_axis;
                graph.world_visible(mesh.node) && at.x > 0.7 && at.y > 0.0 && at.y < 2.5
            })
            .count()
    }

    #[test]
    fn the_copy_has_every_source_mesh_with_its_hierarchy_and_texture() {
        let scene = GltfRoundTrip::new();
        let round_trip = scene.selected().expect("the .glb parses back");
        // Globe, pedestal, ring, lamp, cone.
        assert_eq!(round_trip.meshes, 5);
        assert_eq!(round_trip.nodes, 5);
        assert_eq!(round_trip.textures, 1);
        assert_eq!(round_trip.roots.len(), 3, "ring and lamp stay parented");
        assert_eq!(visible_copy_meshes(&scene), 5);

        // The lamp's world position comes through two parent transforms.
        let lamp_at = |x_sign: f32| {
            scene
                .scene
                .meshes()
                .iter()
                .map(|mesh| scene.scene.world_matrix(mesh.node).w_axis.truncate())
                .filter(|p| p.x * x_sign > 0.0 && p.y > 1.0)
                .max_by(|a, b| a.y.total_cmp(&b.y))
                .expect("a lamp")
        };
        assert!((lamp_at(1.0) - COPY_OFFSET).abs_diff_eq(lamp_at(-1.0), 1e-4));
    }

    #[test]
    fn subset_and_format_swap_the_copy_without_exporting_twice() {
        let mut scene = GltfRoundTrip::new();
        let glb_bytes = scene.selected().expect("glb").bytes;

        scene.apply("subset", ControlInput::Choice(1));
        assert_eq!(scene.selected().expect("subtree").meshes, 3);
        assert_eq!(visible_copy_meshes(&scene), 3, "only the pedestal subtree");

        scene.apply("subset", ControlInput::Choice(0));
        scene.apply("format", ControlInput::Choice(1));
        let gltf = scene.selected().expect("gltf").clone();
        assert_eq!(gltf.meshes, 5);
        assert!(gltf.bytes > glb_bytes, "base64 JSON is larger than binary");
        assert_eq!(visible_copy_meshes(&scene), 5);

        // Returning to a combination reuses its copy: no new nodes or textures.
        let meshes = scene.scene.meshes().len();
        scene.apply("format", ControlInput::Choice(0));
        scene.apply("format", ControlInput::Choice(1));
        assert_eq!(scene.scene.meshes().len(), meshes);
        assert_eq!(scene.selected(), Some(&gltf));
    }
}
