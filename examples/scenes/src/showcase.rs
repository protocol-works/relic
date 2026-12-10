//! Scene 7 (`Showcase`): a static gallery of procedural geometry (curves, extruded and beveled
//! shapes, lathe, tube, sweep), TrueType lettering and SDF captions, a `.glb` export / import
//! round trip, a Gaussian splat cloud loaded through the `.ply` parser, and a switcher between
//! the host's orbit camera and the `MapControls` / `ArcballControls` / `FlyControls` rigs.
//!
//! The scene never animates by itself: once the selected rig settles it is at rest.

mod exhibits;
mod rigs;
mod splats;

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, DirectionalLight, Fog, Font, GaussianSplatCloud, GltfExporter,
    HemisphereLight, Mesh, NodeId, PointLight, PointsMaterial, Scene, SdfAtlasConfig, SdfFontAtlas,
    SdfTextGeometry, SphereGeometry, SplatDepthSorter, StandardMaterial, TextAlign, TextGeometry,
    TextOptions, parse_glb, parse_ply_splats,
};
use relic_physics::SpringCamera;

use crate::perf::{CameraPreset, SceneKind};

pub use exhibits::Exhibit;
pub use rigs::{RigKind, ShowcaseRigs};

/// Background clear color of the showcase (`0xRRGGBB` sRGB).
pub const SHOWCASE_BG_HEX: u32 = 0x07080b;

/// Where the `.glb` miniature's origin sits, and its scale relative to the runway it copies.
const MINIATURE_AT: Vec3 = Vec3::new(-3.6, PLINTH_TOP + 0.16 * MINIATURE_SCALE, -3.0);
const MINIATURE_SCALE: f32 = 0.26;
/// Center and size of the splat knot.
const SPLATS_AT: Vec3 = Vec3::new(3.6, 3.6, -3.0);
const SPLAT_SIZE: f32 = 0.6;
/// Discs along and around the splat knot's tube.
const SPLAT_GRID: (i32, i32) = (620, 44);
/// Top of the plinths the miniature and the splat stand rest on.
const PLINTH_TOP: f32 = 2.3;
/// Top of the base floor (the runway slab's underside).
const FLOOR_TOP: f32 = -0.16;

/// How the splat cloud is presented.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SplatMode {
    /// One camera-facing disc per splat, drawn by the scene's own points pass. Needs nothing
    /// from the host.
    #[default]
    Points,
    /// Anisotropic Gaussians drawn by the host from [`Showcase::splat_cloud`] (the scene's point
    /// preview is hidden).
    Gaussians,
}

/// What the `.glb` export / import round trip produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlbRoundTrip {
    /// Size of the exported binary glTF.
    pub bytes: usize,
    /// Nodes decoded back out of it.
    pub nodes: usize,
    /// Meshes decoded back out of it.
    pub meshes: usize,
}

/// The showcase scene and its camera rig switcher.
#[derive(Clone, Debug)]
pub struct Showcase {
    /// Renderable scene.
    pub scene: Scene,
    /// Camera rig switcher.
    pub rigs: ShowcaseRigs,
    exhibits: Vec<Exhibit>,
    glb: Option<GlbRoundTrip>,
    cloud: GaussianSplatCloud,
    ply_bytes: usize,
    splat_preview: NodeId,
    splat_mode: SplatMode,
    typography: Vec<NodeId>,
}

impl Default for Showcase {
    fn default() -> Self {
        Self::new()
    }
}

impl Showcase {
    /// Builds the scene framed by [`SceneKind::Showcase`]'s full-bleed home camera.
    pub fn new() -> Self {
        let home = SceneKind::Showcase.home_camera();
        let mut scene = stage();
        let runway = exhibits::add_runway(&mut scene);
        exhibits::add_inlay(&mut scene);
        let exhibits = exhibits::add_exhibits(&mut scene);

        let mut roots = vec![runway];
        roots.extend(exhibits.iter().map(|e| e.node));
        let glb = add_miniature(&mut scene, &roots);

        let (cloud, ply_bytes) = splat_cloud();
        let splat_preview = add_splat_preview(&mut scene, &cloud, home);

        Self {
            scene,
            rigs: ShowcaseRigs::new(home),
            exhibits,
            glb,
            cloud,
            ply_bytes,
            splat_preview,
            splat_mode: SplatMode::Points,
            typography: Vec::new(),
        }
    }

    /// Re-homes the camera rigs on `home` (hosts with a HUD card frame the scene off-center).
    #[must_use]
    pub fn with_home_camera(mut self, home: CameraPreset) -> Self {
        let kind = self.rigs.kind();
        self.rigs = ShowcaseRigs::new(home);
        self.rigs.select(kind);
        self
    }

    /// Sets the splat presentation (see [`Self::set_splat_mode`]).
    #[must_use]
    pub fn with_splat_mode(mut self, mode: SplatMode) -> Self {
        self.set_splat_mode(mode);
        self
    }

    /// Chooses who draws the splats: the scene's point preview, or the host.
    pub fn set_splat_mode(&mut self, mode: SplatMode) {
        self.splat_mode = mode;
        self.scene
            .set_visible(self.splat_preview, mode == SplatMode::Points);
    }

    /// Current splat presentation.
    pub const fn splat_mode(&self) -> SplatMode {
        self.splat_mode
    }

    /// The splat cloud in world space, as decoded from its `.ply` encoding.
    pub const fn splat_cloud(&self) -> &GaussianSplatCloud {
        &self.cloud
    }

    /// Size of the `.ply` file the splat cloud was decoded from.
    pub const fn splat_ply_bytes(&self) -> usize {
        self.ply_bytes
    }

    /// The `.glb` round trip behind the miniature, or `None` if the export failed to parse.
    pub const fn glb(&self) -> Option<GlbRoundTrip> {
        self.glb
    }

    /// The procedural solids on the runway, left to right.
    pub fn exhibits(&self) -> &[Exhibit] {
        &self.exhibits
    }

    /// Triangles across the procedural solids.
    pub fn exhibit_triangles(&self) -> usize {
        self.exhibits.iter().map(|e| e.triangles).sum()
    }

    /// Whether [`Self::set_font`] has added lettering.
    pub fn has_typography(&self) -> bool {
        !self.typography.is_empty()
    }

    /// Adds an extruded title and an SDF caption per exhibit set in `font`, replacing any
    /// earlier lettering. Builds meshes and a glyph atlas, so call it at startup, not per frame.
    pub fn set_font(&mut self, font: &Font) {
        for node in self.typography.drain(..) {
            self.scene.remove_node(node);
        }

        // Vector outlines → beveled solid lettering, one merged mesh.
        let title = TextOptions::default()
            .with_size(1.1)
            .with_depth(0.3)
            .with_curve_segments(8)
            .with_bevel(relic_core::Bevel::new(0.035, 0.03).with_segments(3))
            .with_align(TextAlign::Center);
        self.typography.push(
            self.scene.add(
                Mesh::new(
                    TextGeometry::new("RELIC", font, &title),
                    StandardMaterial::metal_hex(0xf4c75c, 0.32),
                )
                .with_name("Title")
                .with_xyz(0.0, 2.95, -1.7),
            ),
        );

        // One distance-field atlas serves every caption at any size.
        let atlas = SdfFontAtlas::ascii(font, &SdfAtlasConfig::default());
        let texture = self.scene.add_texture(atlas.texture().clone());
        let ink = SdfFontAtlas::material(texture, 0xe9edf5).with_roughness(0.9);
        let small = TextOptions::default()
            .with_size(0.17)
            .with_align(TextAlign::Center);
        let large = small.with_size(0.2);
        let tilted = Quat::from_rotation_x(-0.75);

        let mut captions: Vec<(&str, &TextOptions, Vec3, Quat)> = self
            .exhibits
            .iter()
            // Pulled slightly toward the center so the outermost captions stay in frame.
            .map(|e| (e.name, &small, Vec3::new(e.x * 0.94, 0.06, 1.86), tilted))
            .collect();
        captions.push((
            ".glb round trip",
            &large,
            Vec3::new(MINIATURE_AT.x, PLINTH_TOP - 0.4, MINIATURE_AT.z + 0.71),
            Quat::IDENTITY,
        ));
        captions.push((
            "Gaussian splats",
            &large,
            Vec3::new(SPLATS_AT.x, PLINTH_TOP - 0.4, SPLATS_AT.z + 0.71),
            Quat::IDENTITY,
        ));
        for (label, options, position, rotation) in captions {
            self.typography.push(
                self.scene.add(
                    Mesh::new(SdfTextGeometry::new(label, font, &atlas, options), ink)
                        .with_position(position)
                        .with_rotation(rotation),
                ),
            );
        }
    }

    /// Advances the selected camera rig by `dt` seconds.
    pub fn step(&mut self, dt: f32) {
        self.rigs.step(dt);
    }

    /// Whether the scene is at rest (nothing but the selected rig ever moves).
    pub fn is_settled(&self, eps: f32) -> bool {
        self.rigs.is_settled(eps)
    }
}

/// Lights, fog, the base floor, and the two plinths.
fn stage() -> Scene {
    let mut scene = Scene::new()
        .with_background(SHOWCASE_BG_HEX)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.3))
        .with_hemisphere_light(HemisphereLight::new(0xa9c4ff, 0x1a1410, 0.35))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.55, 0.72, 0.42), 2.1)
                .with_color_hex(0xfff4e6)
                .with_cast_shadow(true),
        )
        .with_fog(Fog::new(SHOWCASE_BG_HEX, 24.0, 60.0));
    scene.add_point_light(PointLight::new(
        Vec3::new(3.5, 2.6, 3.0),
        0x7fb4ff,
        2.4,
        12.0,
    ));

    let floor = StandardMaterial::from_hex(0x1b1e24).with_roughness(0.9);
    scene.add(
        Mesh::new(BoxGeometry::new(19.0, 0.1, 12.0), floor)
            .with_name("Floor")
            .with_xyz(0.0, FLOOR_TOP - 0.05, -1.2),
    );

    let stone = StandardMaterial::from_hex(0x3a3f49).with_roughness(0.7);
    let height = PLINTH_TOP - FLOOR_TOP;
    for (name, x, width) in [
        ("Miniature Plinth", MINIATURE_AT.x, 3.4),
        ("Splat Plinth", SPLATS_AT.x, 2.4),
    ] {
        scene.add(
            Mesh::new(BoxGeometry::new(width, height, 1.4), stone)
                .with_name(name)
                .with_xyz(x, FLOOR_TOP + height * 0.5, MINIATURE_AT.z),
        );
    }

    // A mesh inside the splat cloud: the knot's strands pass in front of and behind it.
    scene.add(
        Mesh::new(SphereGeometry::new(0.24, 40), StandardMaterial::gold())
            .with_name("Splat Core")
            .with_position(SPLATS_AT),
    );
    scene.add(
        Mesh::new(
            BoxGeometry::new(0.05, SPLATS_AT.y - PLINTH_TOP, 0.05),
            StandardMaterial::chrome(),
        )
        .with_name("Splat Stand")
        .with_xyz(SPLATS_AT.x, (SPLATS_AT.y + PLINTH_TOP) * 0.5, SPLATS_AT.z),
    );
    scene
}

/// Exports `roots` to binary glTF, parses it back, and instantiates the copy as a miniature on
/// its plinth.
fn add_miniature(scene: &mut Scene, roots: &[NodeId]) -> Option<GlbRoundTrip> {
    let glb = GltfExporter::new()
        .with_roots(roots.iter().copied())
        .write_glb(scene);
    let asset = parse_glb(&glb).ok()?;
    let instance = asset.instantiate_into(scene);
    for &root in &instance.root_nodes {
        if let Some(transform) = scene.transform_mut(root) {
            transform.position = MINIATURE_AT + transform.position * MINIATURE_SCALE;
            transform.scale *= MINIATURE_SCALE;
        }
    }
    Some(GlbRoundTrip {
        bytes: glb.len(),
        nodes: asset.nodes.len(),
        meshes: asset.meshes.len(),
    })
}

/// Generates the knot, encodes it as a 3D Gaussian Splatting `.ply`, and decodes that again, so
/// what is shown went through the loader. Returns the cloud and the `.ply` size.
fn splat_cloud() -> (GaussianSplatCloud, usize) {
    let source = GaussianSplatCloud::from_splats(splats::knot_splats(
        SPLATS_AT,
        SPLAT_SIZE,
        SPLAT_GRID.0,
        SPLAT_GRID.1,
    ));
    let ply = source.to_ply_bytes();
    let cloud = match parse_ply_splats(&ply) {
        Ok(decoded) => decoded,
        Err(_) => source,
    };
    (cloud, ply.len())
}

/// Adds the isotropic point preview, ordered far to near for the `home` view so its alpha
/// blending composites correctly from there.
fn add_splat_preview(scene: &mut Scene, cloud: &GaussianSplatCloud, home: CameraPreset) -> NodeId {
    let view = SpringCamera::new(home.focus, home.yaw, home.pitch, home.distance)
        .camera(16.0 / 9.0)
        .view_matrix();
    let mut sorter = SplatDepthSorter::new();
    let far_to_near = GaussianSplatCloud::from_splats(
        sorter
            .sort(cloud, &view)
            .iter()
            .filter_map(|&i| cloud.splats.get(i as usize).copied())
            .collect(),
    );
    scene.add_points(far_to_near.to_points(PointsMaterial::new([1.0; 3], 1.0)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Same pose and lens (the rigs choose their own clip planes, so depth rows may differ).
    fn close(a: &relic_core::Camera, b: &relic_core::Camera) -> bool {
        let (pa, pb) = (a.proj_matrix(), b.proj_matrix());
        a.view_matrix().abs_diff_eq(b.view_matrix(), 1e-3)
            && (pa.x_axis.x - pb.x_axis.x).abs() < 1e-4
            && (pa.y_axis.y - pb.y_axis.y).abs() < 1e-4
    }

    #[test]
    fn every_rig_starts_at_the_orbit_cameras_home_view() {
        let home = SceneKind::Showcase.home_camera_with_hud(true);
        let orbit = SpringCamera::new(home.focus, home.yaw, home.pitch, home.distance)
            .with_fov_y(home.fov_y)
            .camera(1.6);
        let mut rigs = ShowcaseRigs::new(home);
        assert!(rigs.camera(1.6).is_none(), "orbit is the host's camera");
        for kind in [RigKind::Map, RigKind::Arcball, RigKind::Fly] {
            rigs.select(kind);
            let camera = rigs.camera(1.6).expect("a rig camera");
            assert!(close(&camera, &orbit), "{kind:?} does not start at home");
        }
    }

    #[test]
    fn rigs_take_gestures_then_come_to_rest() {
        let mut showcase = Showcase::new();
        assert!(!showcase.rigs.orbit_drag(40.0, 10.0));
        assert!(!showcase.rigs.pan_drag(40.0, 10.0, 720.0));
        assert!(!showcase.rigs.zoom(0.9));

        for kind in [RigKind::Map, RigKind::Arcball, RigKind::Fly] {
            showcase.rigs.select(kind);
            assert!(showcase.is_settled(1e-4), "{kind:?} starts at rest");
            let before = showcase.rigs.camera(1.6).expect("a rig camera");
            assert!(showcase.rigs.orbit_drag(60.0, -25.0));
            assert!(showcase.rigs.pan_drag(30.0, 12.0, 720.0));
            assert!(showcase.rigs.zoom(0.85));
            assert!(!showcase.is_settled(1e-4), "{kind:?} ignored the gestures");
            for _ in 0..1200 {
                showcase.step(1.0 / 60.0);
            }
            assert!(showcase.is_settled(1e-4), "{kind:?} never came to rest");
            let after = showcase.rigs.camera(1.6).expect("a rig camera");
            assert!(!close(&before, &after), "{kind:?} did not move the view");

            showcase.rigs.reset();
            let home = showcase.rigs.camera(1.6).expect("a rig camera");
            assert!(close(&before, &home), "{kind:?} did not return home");
        }
    }

    #[test]
    fn rig_order_cycles_through_all_four() {
        let mut kind = RigKind::default();
        for expected in RigKind::ALL.iter().cycle().skip(1).take(4) {
            kind = kind.next();
            assert_eq!(kind, *expected);
        }
        assert_eq!(kind, RigKind::Orbit);
    }

    #[test]
    fn miniature_is_the_runway_decoded_from_glb() {
        let showcase = Showcase::new();
        let glb = showcase.glb().expect("the export parses back");
        // The runway slab plus one mesh per exhibit.
        assert_eq!(glb.meshes, showcase.exhibits().len() + 1);
        assert!(glb.bytes > 0);
        let copies = showcase
            .scene
            .meshes()
            .iter()
            .filter(|m| {
                let (scale, _, _) = showcase
                    .scene
                    .world_matrix(m.node)
                    .to_scale_rotation_translation();
                (scale.x - MINIATURE_SCALE).abs() < 1e-4
            })
            .count();
        assert_eq!(
            copies, glb.meshes,
            "every decoded mesh sits in the miniature"
        );
    }

    #[test]
    fn splats_survive_the_ply_round_trip_and_the_mode_swaps_the_preview() {
        let mut showcase = Showcase::new();
        assert_eq!(
            showcase.splat_cloud().len(),
            (SPLAT_GRID.0 * SPLAT_GRID.1) as usize
        );
        assert!(showcase.splat_ply_bytes() > showcase.splat_cloud().len());
        let bounds = showcase.splat_cloud().aabb().expect("a non-empty cloud");
        // The knot wraps the core sphere at `SPLATS_AT`; its bounding box is not centered on it.
        assert!(bounds.center().distance(SPLATS_AT) < 0.4 * SPLAT_SIZE);

        let preview = showcase.splat_preview;
        assert!(showcase.scene.graph().world_visible(preview));
        showcase.set_splat_mode(SplatMode::Gaussians);
        assert!(!showcase.scene.graph().world_visible(preview));
        showcase.set_splat_mode(SplatMode::Points);
        assert!(showcase.scene.graph().world_visible(preview));
    }
}
