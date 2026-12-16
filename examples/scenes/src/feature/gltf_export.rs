//! Feature scene `gltf-export`: a source scene written to glTF and read back, shown side by
//! side. The export can be saved to a file, and any `.glb` / `.gltf` file can be imported to
//! take the source's place.

use std::path::Path;

use relic_core::glam::{Quat, Vec2, Vec3};
use relic_core::{
    BoxGeometry, ConeGeometry, ExtrudeGeometry, ExtrudeOptions, Geometry, GltfAsset, GltfExporter,
    Mesh, NodeId, Scene, SdfAtlasConfig, SdfFontAtlas, SdfTextGeometry, Shape2D, SphereGeometry,
    StandardMaterial, TextAlign, TextOptions, Texture2D, TorusGeometry, load_gltf_from_path,
    parse_glb, parse_gltf,
};

use super::{
    Control, ControlInput, FeatureInfo, FeatureScene, FileExport, HostSetup, Readout, stage,
};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x0b0d12;
/// The source stands on a pad at `-PAD_X`, its decoded copy on one at `+PAD_X`.
const PAD_X: f32 = 2.75;
/// Largest box, as width × height × depth, a source may fill above its pad.
const FIT_BOX: Vec3 = Vec3::new(3.9, 2.3, 3.2);

/// Most characters of a loader error shown in the status line.
const MAX_REASON_LEN: usize = 96;
/// Deepest node nesting an imported file may have. Instantiating a scene walks its hierarchy
/// recursively, so a file that nests thousands of nodes would exhaust the stack; a few hundred
/// levels already do on a 2 MiB thread in a debug build. Rigs and CAD assemblies stay well
/// under this.
const MAX_IMPORT_DEPTH: usize = 64;

/// Whether `asset` nests nodes more than `limit` deep, or in a loop. Walks level by level from
/// the nodes that are nobody's child, so it is safe on the files it rejects. A node that walk
/// never reaches sits on or behind a loop, wherever the file's scenes start from.
fn nests_deeper_than(asset: &GltfAsset, limit: usize) -> bool {
    let nodes = &asset.nodes;
    let mut is_child = vec![false; nodes.len()];
    for node in nodes {
        for &child in &node.children {
            if let Some(flag) = is_child.get_mut(child) {
                *flag = true;
            }
        }
    }
    let mut level: Vec<usize> = (0..nodes.len()).filter(|&i| !is_child[i]).collect();
    let mut reached: Vec<bool> = is_child.iter().map(|child| !child).collect();
    let mut seen = vec![usize::MAX; nodes.len()];
    for depth in 0..=limit {
        let mut next = Vec::new();
        for &index in &level {
            for &child in &nodes[index].children {
                // Each node joins a level once, so a level never outgrows the file.
                if let Some(mark) = seen.get_mut(child)
                    && *mark != depth
                {
                    *mark = depth;
                    reached[child] = true;
                    next.push(child);
                }
            }
        }
        if next.is_empty() {
            return reached.contains(&false);
        }
        level = next;
    }
    true
}

const FORMAT_NAMES: [&str; 2] = [".glb", ".gltf"];
const FORMAT_EXTENSIONS: [&str; 2] = ["glb", "gltf"];
const SUBSET_NAMES: [&str; 2] = ["Whole scene", "One subtree"];

/// What an export / import round trip produced.
#[derive(Clone, Debug, PartialEq, Eq)]
struct RoundTrip {
    /// Roots of the decoded copy in the displayed scene.
    roots: Vec<NodeId>,
    bytes: usize,
    nodes: usize,
    meshes: usize,
    materials: usize,
    textures: usize,
}

/// Where the source scene comes from.
enum Origin {
    /// The small scene this module builds.
    BuiltIn,
    /// A glTF file the user imported.
    File { name: String, asset: Box<GltfAsset> },
}

impl Origin {
    /// Adds the source to `scene` in its own coordinates and returns its root nodes.
    fn populate(&self, scene: &mut Scene) -> Vec<NodeId> {
        match self {
            Self::BuiltIn => add_built_in(scene),
            Self::File { asset, .. } => asset.instantiate_into(scene).root_nodes,
        }
    }

    /// Index of the root that "One subtree" exports.
    const fn subtree_root(&self) -> usize {
        match self {
            // The pedestal, with the ring and lamp below it.
            Self::BuiltIn => 1,
            Self::File { .. } => 0,
        }
    }
}

/// Uniform scale and anchor that move a source from its own coordinates onto a pad. The decoded
/// copy is placed with its source's values, so the two stay comparable.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Placement {
    scale: f32,
    /// Center of the source's footprint, at its lowest point.
    anchor: Vec3,
}

impl Placement {
    /// Fits the world bounds of every mesh in `scene` into [`FIT_BOX`]. `None` when the scene
    /// has no mesh with a volume to show.
    fn fitting(scene: &Scene) -> Option<Self> {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for mesh in scene.meshes() {
            let Some(aabb) = mesh.geometry.local_aabb() else {
                continue;
            };
            let world = scene.world_matrix(mesh.node);
            for corner in 0..8 {
                let pick = |bit: u32, lo: f32, hi: f32| if corner & bit == 0 { lo } else { hi };
                let point = world.transform_point3(Vec3::new(
                    pick(1, aabb.min.x, aabb.max.x),
                    pick(2, aabb.min.y, aabb.max.y),
                    pick(4, aabb.min.z, aabb.max.z),
                ));
                lo = lo.min(point);
                hi = hi.max(point);
            }
        }
        let size = hi - lo;
        if !(lo.is_finite() && hi.is_finite()) || size.max_element() <= 0.0 {
            return None;
        }
        let scale = (FIT_BOX / size.max(Vec3::splat(1e-6))).min_element();
        Some(Self {
            scale,
            anchor: Vec3::new((lo.x + hi.x) * 0.5, lo.y, (lo.z + hi.z) * 0.5),
        })
    }

    /// Moves `roots`, root nodes still in source coordinates, onto the pad centered at `pad_x`.
    fn place(self, scene: &mut Scene, roots: &[NodeId], pad_x: f32) {
        for &root in roots {
            if let Some(transform) = scene.transform_mut(root) {
                transform.position =
                    (transform.position - self.anchor) * self.scale + Vec3::new(pad_x, 0.0, 0.0);
                transform.scale *= self.scale;
            }
        }
    }
}

/// The two floating labels, built once from the host's font.
struct Captions {
    atlas: Texture2D,
    source: Geometry,
    copy: Geometry,
}

/// A source scene and the copy decoded from its own glTF export.
///
/// The source is kept twice: untouched in `source`, which is what gets exported, and
/// placed on the left pad of the displayed scene. Each combination of format and subset is
/// exported once, the first time it is selected, and its copy is shown or hidden after that.
pub struct GltfRoundTrip {
    /// What the host renders: pads, labels, the placed source, and the decoded copies.
    scene: Scene,
    /// The source in its own coordinates, with nothing else in it.
    source: Scene,
    source_roots: Vec<NodeId>,
    origin: Origin,
    placement: Placement,
    /// Round trips by `[format][subset]`; `None` until first selected, `Some(None)` if the
    /// export did not parse back.
    copies: [[Option<Option<RoundTrip>>; 2]; 2],
    format: usize,
    subset: usize,
    captions: Option<Captions>,
    /// Outcome of the last import.
    status: Option<String>,
    /// Whether the last import was refused; see [`FeatureScene::file_failed`].
    import_failed: bool,
}

impl Default for GltfRoundTrip {
    fn default() -> Self {
        Self::new()
    }
}

/// A flat arrow pointing along `+X`, floating between the two pads.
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

/// The built-in source: a textured mesh, a three-level hierarchy, and four PBR materials.
fn add_built_in(scene: &mut Scene) -> Vec<NodeId> {
    // The checkerboard is embedded in the export as a PNG.
    let checker = scene.add_texture(Texture2D::checkerboard(64, 8, 0xf2f2f2, 0x2f6fde));
    let globe = scene.add(
        Mesh::new(
            SphereGeometry::new(0.62, 40),
            StandardMaterial::from_hex(0xffffff)
                .with_roughness(0.45)
                .with_map(checker),
        )
        .with_name("Globe")
        .with_xyz(-1.25, 0.62, 0.35),
    );

    // The ring and lamp ride on the pedestal's transform.
    let pedestal = scene.add(
        Mesh::new(
            BoxGeometry::new(1.0, 0.36, 1.0),
            StandardMaterial::obsidian(),
        )
        .with_name("Pedestal")
        .with_xyz(0.15, 0.18, -0.25)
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
            .with_xyz(1.45, 0.575, 0.45),
    );
    vec![globe, pedestal, cone]
}

/// The empty stage: two pads, the arrow between them, and the labels if there is a font.
fn stage_scene(captions: Option<&Captions>) -> Scene {
    let mut scene = stage::studio(BACKGROUND_HEX);
    let pad = StandardMaterial::from_hex(0x2a2e37).with_roughness(0.85);
    for x in [-PAD_X, PAD_X] {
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
    if let Some(captions) = captions {
        let texture = scene.add_texture(captions.atlas.clone());
        let ink = SdfFontAtlas::material(texture, 0xe9edf5).with_roughness(0.9);
        for (geometry, x) in [(&captions.source, -PAD_X), (&captions.copy, PAD_X)] {
            scene.add(Mesh::new(geometry.clone(), ink).with_xyz(x, 2.75, 0.0));
        }
    }
    scene
}

impl GltfRoundTrip {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "gltf-export",
        title: "glTF Export",
        summary: "The scene on the left is written to glTF with GltfExporter, parsed back, and \
                  instantiated on the right: node hierarchy, meshes, PBR materials, and an \
                  embedded PNG texture. Export saves that file; Import loads any .glb or .gltf \
                  as the source.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 0.85, 0.0),
            yaw: 0.0,
            pitch: 0.24,
            distance: 14.0,
            fov_y: 0.56,
        },
    };

    /// Builds the built-in source scene and its `.glb` copy.
    pub fn new() -> Self {
        let mut round_trip = Self {
            scene: Scene::new(),
            source: Scene::new(),
            source_roots: Vec::new(),
            origin: Origin::BuiltIn,
            placement: Placement {
                scale: 1.0,
                anchor: Vec3::ZERO,
            },
            copies: Default::default(),
            format: 0,
            subset: 0,
            captions: None,
            status: None,
            import_failed: false,
        };
        round_trip.adopt(Origin::BuiltIn);
        round_trip
    }

    /// Whether the source is an imported file rather than the built-in scene.
    pub const fn is_imported(&self) -> bool {
        matches!(self.origin, Origin::File { .. })
    }

    /// Makes `origin` the source and rebuilds everything shown from it. Returns `false`, leaving
    /// the scene as it was, if `origin` has no meshes to show.
    fn adopt(&mut self, origin: Origin) -> bool {
        let mut source = Scene::new();
        let source_roots = origin.populate(&mut source);
        let Some(placement) = Placement::fitting(&source) else {
            return false;
        };
        let mut scene = stage_scene(self.captions.as_ref());
        let shown = origin.populate(&mut scene);
        placement.place(&mut scene, &shown, -PAD_X);

        self.scene = scene;
        self.source = source;
        self.source_roots = source_roots;
        self.origin = origin;
        self.placement = placement;
        self.copies = Default::default();
        self.show_selected();
        true
    }

    /// Reads `path` as glTF and makes it the source, or records why it could not.
    fn import(&mut self, path: &Path) {
        let name = path.file_name().map_or_else(
            || "the file".to_owned(),
            |name| name.to_string_lossy().into_owned(),
        );
        if path.as_os_str().is_empty() {
            self.import_failed = true;
            self.status = Some("No file was chosen".to_owned());
            return;
        }
        self.status = Some(match load_gltf_from_path(path) {
            Ok(asset) if nests_deeper_than(&asset, MAX_IMPORT_DEPTH) => {
                self.import_failed = true;
                format!("{name} nests its nodes too deeply, or in a loop, to show")
            }
            Ok(asset) => {
                let origin = Origin::File {
                    name: name.clone(),
                    asset: Box::new(asset),
                };
                self.import_failed = !self.adopt(origin);
                if !self.import_failed {
                    format!("Showing {name}")
                } else {
                    format!("{name} has no meshes to show")
                }
            }
            Err(error) => {
                self.import_failed = true;
                // The loader names files by their full path; the panel has room for the names,
                // and where the user keeps their files is not the panel's to show.
                let mut reason = error.to_string();
                if let Some(folder) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
                    let prefix = format!("{}{}", folder.display(), std::path::MAIN_SEPARATOR);
                    reason = reason.replace(&prefix, "");
                }
                let reason: String = reason.chars().take(MAX_REASON_LEN).collect();
                format!("Could not read {name}: {reason}")
            }
        });
    }

    /// The source, or one of its subtrees, encoded in the selected format.
    fn encode(&self) -> Vec<u8> {
        let roots = if self.subset == 0 {
            &self.source_roots[..]
        } else {
            let root = self.origin.subtree_root();
            self.source_roots
                .get(root..=root)
                .unwrap_or(&self.source_roots)
        };
        let exporter = GltfExporter::new().with_roots(roots.iter().copied());
        if self.format == 0 {
            exporter.write_glb(&self.source)
        } else {
            exporter.write_gltf(&self.source).into_bytes()
        }
    }

    /// Exports the selection and instantiates what parses back on the right pad.
    fn round_trip(&mut self) -> Option<RoundTrip> {
        let bytes = self.encode();
        let asset = if self.format == 0 {
            parse_glb(&bytes).ok()?
        } else {
            parse_gltf(std::str::from_utf8(&bytes).ok()?).ok()?
        };
        let instance = asset.instantiate_into(&mut self.scene);
        self.placement
            .place(&mut self.scene, &instance.root_nodes, PAD_X);
        Some(RoundTrip {
            roots: instance.root_nodes,
            bytes: bytes.len(),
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
            let round_trip = self.round_trip();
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

    /// Name suggested for the exported file.
    fn export_name(&self) -> String {
        let stem = match &self.origin {
            Origin::BuiltIn => "relic-scene".to_owned(),
            Origin::File { name, .. } => {
                let stem = Path::new(name)
                    .file_stem()
                    .map_or_else(|| "scene".into(), |stem| stem.to_string_lossy());
                format!("{stem}-export")
            }
        };
        format!("{stem}.{}", FORMAT_EXTENSIONS[self.format])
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
        let options = TextOptions::default()
            .with_size(0.34)
            .with_align(TextAlign::Center);
        let label = |text: &str| SdfTextGeometry::new(text, &atlas, &options);
        self.captions = Some(Captions {
            source: label("Source scene"),
            copy: label("Decoded copy"),
            atlas: atlas.texture().clone(),
        });
        let origin = std::mem::replace(&mut self.origin, Origin::BuiltIn);
        self.adopt(origin);
    }

    fn controls(&self) -> Vec<Control> {
        let mut controls = vec![
            Control::choice("format", "Format", &FORMAT_NAMES, self.format)
                .with_hint("Binary .glb, or .gltf JSON with base64 buffers"),
            Control::choice("subset", "Export", &SUBSET_NAMES, self.subset)
                .with_hint("with_roots exports one root node and its children"),
            Control::save_file("export", "Export file…"),
            Control::open_file("import", "Import .glb / .gltf…", &FORMAT_EXTENSIONS),
        ];
        if self.is_imported() {
            controls.push(Control::action("reset", "Back to the built-in scene"));
        }
        controls
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("format", ControlInput::Choice(index)) if index < FORMAT_NAMES.len() => {
                self.format = index;
                self.show_selected();
            }
            ("subset", ControlInput::Choice(index)) if index < SUBSET_NAMES.len() => {
                self.subset = index;
                self.show_selected();
            }
            ("import", ControlInput::File(path)) => self.import(path),
            ("reset", ControlInput::Action) if self.is_imported() => {
                self.status = None;
                self.import_failed = false;
                self.adopt(Origin::BuiltIn);
            }
            _ => {}
        }
    }

    fn export(&self, control: &str) -> Option<FileExport> {
        (control == "export").then(|| FileExport {
            file_name: self.export_name(),
            bytes: self.encode(),
        })
    }

    fn status(&self) -> Option<String> {
        self.status.clone()
    }

    fn file_failed(&self) -> bool {
        self.import_failed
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
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    /// World-space bounds of the visible meshes on one side of the arrow, pads and labels
    /// excluded, and how many there are.
    fn shown(scene: &GltfRoundTrip, x_sign: f32) -> (usize, Vec3, Vec3) {
        let graph = scene.scene.graph();
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        let mut count = 0;
        for mesh in scene.scene.meshes() {
            let world = scene.scene.world_matrix(mesh.node);
            let at = world.w_axis.truncate();
            let on_pad = at.x * x_sign > 0.7 && at.y >= 0.0 && at.y < 2.5;
            if !(on_pad && graph.world_visible(mesh.node)) {
                continue;
            }
            count += 1;
            for vertex in &mesh.geometry.to_mesh_data().vertices {
                let point = world.transform_point3(Vec3::from(vertex.pos));
                lo = lo.min(point);
                hi = hi.max(point);
            }
        }
        (count, lo, hi)
    }

    /// A file named `name` in a scratch directory of its own, removed on drop.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str, bytes: &[u8]) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "relic-gltf-scene-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&dir).expect("create a scratch directory");
            let path = dir.join(name);
            std::fs::write(&path, bytes).expect("write a scratch file");
            Self(path)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            if let Some(dir) = self.0.parent() {
                #[expect(
                    clippy::let_underscore_must_use,
                    reason = "best-effort cleanup of temp scratch directory on Drop"
                )]
                let _ = std::fs::remove_dir_all(dir);
            }
        }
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

        // Same meshes in the same places, one pad over: the lamp's position comes through
        // two parent transforms.
        let (source_count, source_lo, source_hi) = shown(&scene, -1.0);
        let (copy_count, copy_lo, copy_hi) = shown(&scene, 1.0);
        assert_eq!((source_count, copy_count), (5, 5));
        let shift = Vec3::new(2.0 * PAD_X, 0.0, 0.0);
        assert!((copy_lo - shift).abs_diff_eq(source_lo, 1e-3));
        assert!((copy_hi - shift).abs_diff_eq(source_hi, 1e-3));
    }

    #[test]
    fn subset_and_format_swap_the_copy_without_exporting_twice() {
        let mut scene = GltfRoundTrip::new();
        let glb_bytes = scene.selected().expect("glb").bytes;

        scene.apply("subset", ControlInput::Choice(1));
        assert_eq!(scene.selected().expect("subtree").meshes, 3);
        assert_eq!(shown(&scene, 1.0).0, 3, "only the pedestal subtree");

        scene.apply("subset", ControlInput::Choice(0));
        scene.apply("format", ControlInput::Choice(1));
        let gltf = scene.selected().expect("gltf").clone();
        assert_eq!(gltf.meshes, 5);
        assert!(gltf.bytes > glb_bytes, "base64 JSON is larger than binary");
        assert_eq!(shown(&scene, 1.0).0, 5);

        // Returning to a combination reuses its copy: no new nodes or textures.
        let meshes = scene.scene.meshes().len();
        scene.apply("format", ControlInput::Choice(0));
        scene.apply("format", ControlInput::Choice(1));
        assert_eq!(scene.scene.meshes().len(), meshes);
        assert_eq!(scene.selected(), Some(&gltf));
    }

    #[test]
    fn an_exported_file_imports_back_as_the_source_in_either_format() {
        for (format, extension) in FORMAT_EXTENSIONS.into_iter().enumerate() {
            let mut scene = GltfRoundTrip::new();
            scene.apply("format", ControlInput::Choice(format));
            let export = scene.export("export").expect("a file to save");
            assert_eq!(export.file_name, format!("relic-scene.{extension}"));
            assert_eq!(export.bytes.len(), scene.selected().expect("copy").bytes);
            assert!(scene.export("format").is_none(), "only the export control");
            let built_in = shown(&scene, -1.0);

            let file = Scratch::new(&export.file_name, &export.bytes);
            scene.apply("import", ControlInput::File(&file.0));
            assert!(scene.is_imported());
            let status = scene.status().expect("an import outcome");
            assert!(status.starts_with("Showing "), "{status}");
            assert!(scene.controls().iter().any(|c| c.id == "reset"));

            // The imported file shows what was exported, where it was, and round-trips again.
            let imported = shown(&scene, -1.0);
            assert_eq!(imported.0, 5);
            assert!(imported.1.abs_diff_eq(built_in.1, 1e-3));
            assert!(imported.2.abs_diff_eq(built_in.2, 1e-3));
            assert_eq!(scene.selected().expect("re-export").meshes, 5);
            assert_eq!(shown(&scene, 1.0).0, 5);
            assert_eq!(
                scene.export("export").expect("a file").file_name,
                format!("relic-scene-export.{extension}")
            );

            scene.apply("reset", ControlInput::Action);
            assert!(!scene.is_imported() && scene.status().is_none());
            assert!(scene.controls().iter().all(|c| c.id != "reset"));
            assert_eq!(shown(&scene, -1.0).0, 5);
        }
    }

    #[test]
    fn an_imported_scene_of_any_size_is_fitted_onto_its_pad() {
        // A 40-unit box far from the origin, and a 2 cm one.
        for (size, at) in [(40.0, Vec3::new(300.0, -80.0, 12.0)), (0.02, Vec3::ZERO)] {
            let mut source = Scene::new();
            source.add(
                Mesh::new(
                    BoxGeometry::new(size, size * 0.5, size),
                    StandardMaterial::gold(),
                )
                .with_position(at),
            );
            let file = Scratch::new("box.glb", &GltfExporter::new().write_glb(&source));
            let mut scene = GltfRoundTrip::new();
            scene.apply("import", ControlInput::File(&file.0));
            assert!(scene.is_imported(), "{:?}", scene.status());

            for x_sign in [-1.0, 1.0] {
                let (count, lo, hi) = shown(&scene, x_sign);
                assert_eq!(count, 1);
                assert!(lo.y.abs() < 1e-3, "stands on the pad, not at {}", lo.y);
                let extent = hi - lo;
                assert!(extent.cmple(FIT_BOX + 1e-3).all(), "{extent} overflows");
                assert!(extent.max_element() > 1.0, "{extent} is too small to see");
                let center = (lo + hi) * 0.5;
                assert!((center.x - x_sign * PAD_X).abs() < 1e-3 && center.z.abs() < 1e-3);
            }
        }
    }

    #[test]
    fn a_file_that_cannot_be_shown_leaves_the_scene_as_it_was() {
        let mut scene = GltfRoundTrip::new();
        let controls = scene.controls();
        let readouts = scene.readouts();
        let meshes = scene.scene.meshes().len();

        let garbage = Scratch::new("notes.glb", b"not a glTF file");
        scene.apply("import", ControlInput::File(&garbage.0));
        let status = scene.status().expect("a reason");
        assert!(status.starts_with("Could not read notes.glb"), "{status}");
        let directory = garbage.0.parent().expect("a scratch directory");
        assert!(
            !status.contains(&directory.display().to_string()),
            "the status names the file, not where it is: {status}"
        );

        // A file whose buffer is missing: the status names the missing file, not its folder.
        let dangling = Scratch::new(
            "dangling.gltf",
            br#"{"asset":{"version":"2.0"},"buffers":[{"uri":"missing.bin","byteLength":12}],
                "bufferViews":[{"buffer":0,"byteLength":12}],
                "accessors":[{"bufferView":0,"componentType":5126,"count":1,"type":"VEC3"}],
                "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
                "nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}]}"#,
        );
        scene.apply("import", ControlInput::File(&dangling.0));
        let status = scene.status().expect("a reason");
        let folder = dangling.0.parent().expect("a scratch directory");
        assert!(status.contains("missing.bin"), "{status}");
        assert!(
            !status.contains(&folder.display().to_string()),
            "the status names the file, not where it is: {status}"
        );

        // No path at all, as from `--set import=`.
        scene.apply("import", ControlInput::File(Path::new("")));
        assert_eq!(scene.status().as_deref(), Some("No file was chosen"));

        // Valid glTF with nothing to show.
        let empty = Scratch::new("empty.glb", &GltfExporter::new().write_glb(&Scene::new()));
        scene.apply("import", ControlInput::File(&empty.0));
        let status = scene.status().expect("a reason");
        assert!(status.contains("no meshes"), "{status}");

        assert!(!scene.is_imported());
        assert_eq!(scene.controls(), controls);
        assert_eq!(scene.readouts(), readouts);
        assert_eq!(scene.scene.meshes().len(), meshes);
    }

    /// A chain of `depth` nodes, each the only child of the one before, with a box at the end.
    fn nested_gltf(depth: usize) -> Vec<u8> {
        let mut source = Scene::new();
        source.add(Mesh::new(
            BoxGeometry::new(1.0, 1.0, 1.0),
            StandardMaterial::gold(),
        ));
        let text = GltfExporter::new().write_gltf(&source);
        // The exported file has one node, `{"mesh":0,...}`; hang it below a chain of empties.
        let chain: String = (1..depth)
            .map(|i| format!(r#"{{"children":[{i}]}},"#))
            .collect();
        let text = text.replacen(r#""nodes":["#, &format!(r#""nodes":[{chain}"#), 1);
        assert!(text.contains(&chain), "the exported JSON changed shape");
        text.into_bytes()
    }

    #[test]
    fn a_file_nested_too_deeply_is_refused_and_a_shallow_one_is_shown() {
        let mut scene = GltfRoundTrip::new();
        // Deep enough to exhaust the stack if it were instantiated.
        let deep = Scratch::new("deep.gltf", &nested_gltf(20_000));
        scene.apply("import", ControlInput::File(&deep.0));
        let status = scene.status().expect("a reason");
        assert!(status.contains("too deeply"), "{status}");
        assert!(!scene.is_imported());

        // The deepest chain that is shown, and the first that is not.
        let limit = Scratch::new("limit.gltf", &nested_gltf(MAX_IMPORT_DEPTH + 1));
        scene.apply("import", ControlInput::File(&limit.0));
        assert!(scene.is_imported(), "{:?}", scene.status());
        let over = Scratch::new("over.gltf", &nested_gltf(MAX_IMPORT_DEPTH + 2));
        scene.apply("import", ControlInput::File(&over.0));
        assert!(scene.status().is_some_and(|s| s.contains("too deeply")));
        assert!(scene.file_failed());
    }

    #[test]
    fn a_file_whose_scene_starts_inside_a_loop_of_nodes_is_refused() {
        // Nodes 0..n form a ring the file's scene starts in; the mesh node after them is the
        // only one that is nobody's child. Walked from the scene root, the ring is n deep.
        let ring = 20_000;
        let mut source = Scene::new();
        source.add(Mesh::new(
            BoxGeometry::new(1.0, 1.0, 1.0),
            StandardMaterial::gold(),
        ));
        let text = GltfExporter::new().write_gltf(&source);
        let nodes: String = (0..ring)
            .map(|i| format!(r#"{{"children":[{}]}},"#, (i + 1) % ring))
            .collect();
        let text = text.replacen(r#""nodes":["#, &format!(r#""nodes":[{nodes}"#), 1);
        assert!(text.contains(&nodes), "the exported JSON changed shape");
        let file = Scratch::new("ring.gltf", text.as_bytes());

        let mut scene = GltfRoundTrip::new();
        scene.apply("import", ControlInput::File(&file.0));
        assert!(!scene.is_imported());
        assert!(scene.file_failed());
        assert!(scene.status().is_some_and(|s| s.contains("in a loop")));

        // A good file afterwards clears the failure, and so does going back.
        let good = Scratch::new("good.gltf", &nested_gltf(3));
        scene.apply("import", ControlInput::File(&good.0));
        assert!(scene.is_imported() && !scene.file_failed());
        scene.apply("import", ControlInput::File(Path::new("")));
        assert!(scene.file_failed());
        scene.apply("reset", ControlInput::Action);
        assert!(!scene.file_failed());
    }

    #[test]
    fn one_subtree_of_an_imported_file_is_its_first_root() {
        let mut source = Scene::new();
        let first = source.add(Mesh::new(
            BoxGeometry::new(1.0, 1.0, 1.0),
            StandardMaterial::gold(),
        ));
        source.add_mesh_to(
            first,
            Mesh::new(SphereGeometry::new(0.3, 12), StandardMaterial::copper()),
        );
        source.add(
            Mesh::new(ConeGeometry::new(0.5, 1.0, 12), StandardMaterial::chrome())
                .with_xyz(3.0, 0.0, 0.0),
        );
        let file = Scratch::new("two-roots.glb", &GltfExporter::new().write_glb(&source));
        let mut scene = GltfRoundTrip::new();
        scene.apply("import", ControlInput::File(&file.0));
        assert_eq!(scene.selected().expect("whole scene").meshes, 3);

        scene.apply("subset", ControlInput::Choice(1));
        assert_eq!(
            scene.selected().expect("subtree").meshes,
            2,
            "the first root and its child, without the second root"
        );
    }

    #[test]
    fn a_file_whose_meshes_have_no_size_has_nothing_to_show() {
        let mut source = Scene::new();
        source.add(
            Mesh::new(BoxGeometry::new(1.0, 1.0, 1.0), StandardMaterial::gold())
                .with_uniform_scale(0.0),
        );
        let file = Scratch::new("flat.glb", &GltfExporter::new().write_glb(&source));
        let mut scene = GltfRoundTrip::new();
        scene.apply("import", ControlInput::File(&file.0));
        assert!(!scene.is_imported());
        assert!(scene.status().is_some_and(|s| s.contains("no meshes")));
    }
}
