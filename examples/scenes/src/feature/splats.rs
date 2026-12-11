//! Feature scene `splats`: a procedural Gaussian splat cloud that goes through the `.ply` or
//! `.splat` codec, drawn by the host's splat pass or previewed as points.

mod knot;

use relic_core::glam::{Mat4, Quat, Vec3};
use relic_core::{
    GaussianSplatCloud, Mesh, NodeId, PointsMaterial, Scene, SphereGeometry, SplatDepthSorter,
    StandardMaterial, parse_ply_splats, parse_splat,
};
use relic_physics::SpringCamera;

use super::{
    Control, ControlInput, FeatureInfo, FeatureScene, HostSetup, Readout, SplatLayer, stage,
};
use crate::perf::{CameraPreset, format_compact_u64};

const BACKGROUND_HEX: u32 = 0x07080b;
/// Center of the knot.
const CENTER: Vec3 = Vec3::new(0.0, 2.0, 0.0);
/// Scale of the knot relative to the unit knot, which spans about `±2` with its tube.
const KNOT_SIZE: f32 = 0.8;
/// Turntable speed in radians per second.
const SPIN_RATE: f32 = 0.35;

const MODE_NAMES: [&str; 2] = ["Gaussians", "Points"];
const DENSITY_NAMES: [&str; 3] = ["Sparse", "Medium", "Dense"];
/// Discs along and around the knot's tube for each density.
const DENSITY_GRIDS: [(i32, i32); 3] = [(260, 20), (440, 32), (620, 44)];
const FORMAT_NAMES: [&str; 2] = [".ply", ".splat"];

/// A torus knot of oriented Gaussian splats wrapped around a mesh sphere.
#[derive(Clone, Debug)]
pub struct GaussianSplats {
    scene: Scene,
    /// The cloud as decoded from its file encoding, in knot-local space.
    cloud: GaussianSplatCloud,
    file_bytes: usize,
    revision: u64,
    /// Point preview of [`Self::cloud`], shown in points mode.
    preview: NodeId,
    home: CameraPreset,
    host_draws_splats: bool,
    points: bool,
    density: usize,
    format: usize,
    spin: bool,
    angle: f32,
}

impl Default for GaussianSplats {
    fn default() -> Self {
        Self::new()
    }
}

/// Generates the knot at `density`, encodes it in `format`, and decodes that again, so what is
/// shown went through the loader. Returns the cloud and the encoded size.
fn encode_and_decode(density: usize, format: usize) -> (GaussianSplatCloud, usize) {
    let (along, around) = DENSITY_GRIDS[density];
    let source = GaussianSplatCloud::from_splats(knot::knot_splats(KNOT_SIZE, along, around));
    let (bytes, decoded) = if format == 0 {
        let ply = source.to_ply_bytes();
        (ply.len(), parse_ply_splats(&ply).ok())
    } else {
        let splat = source.to_splat_bytes();
        (splat.len(), parse_splat(&splat).ok())
    };
    (decoded.unwrap_or(source), bytes)
}

impl GaussianSplats {
    /// Registry description of this scene.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "splats",
        title: "Splats",
        summary: "A Gaussian splat cloud: thousands of oriented, semi-transparent ellipsoids \
                  sorted back to front every time the view changes. The knot is generated, \
                  encoded as a splat file, and decoded again before it is drawn around a mesh.",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: CENTER,
            yaw: 0.35,
            pitch: 0.16,
            distance: 11.0,
            fov_y: 0.56,
        },
    };

    /// Builds the medium-density knot. Until [`FeatureScene::configure`] reports a host that
    /// draws splats, it is shown as its point preview.
    pub fn new() -> Self {
        let mut scene = stage::studio(BACKGROUND_HEX);
        stage::add_floor(&mut scene, 6.0, 6.0, 0.0);
        // A mesh inside the cloud: the knot's strands pass in front of and behind it.
        scene.add(
            Mesh::new(SphereGeometry::new(0.32, 48), StandardMaterial::gold())
                .with_name("Core")
                .with_position(CENTER),
        );
        scene.add(
            Mesh::new(
                relic_core::CylinderGeometry::uniform(0.04, CENTER.y, 16),
                StandardMaterial::chrome(),
            )
            .with_name("Stand")
            .with_xyz(CENTER.x, CENTER.y * 0.5, CENTER.z),
        );

        let (density, format) = (1, 0);
        let (cloud, file_bytes) = encode_and_decode(density, format);
        let home = Self::INFO.home;
        let preview = add_preview(&mut scene, &cloud, home);
        Self {
            scene,
            cloud,
            file_bytes,
            revision: 0,
            preview,
            home,
            host_draws_splats: false,
            points: false,
            density,
            format,
            spin: false,
            angle: 0.0,
        }
    }

    /// Whether the scene's own point preview is what shows the cloud right now.
    fn shows_points(&self) -> bool {
        self.points || !self.host_draws_splats
    }

    fn transform(&self) -> Mat4 {
        Mat4::from_rotation_translation(Quat::from_rotation_y(self.angle), CENTER)
    }

    /// Regenerates the cloud and its preview for the current density and format.
    fn regenerate(&mut self) {
        let (cloud, file_bytes) = encode_and_decode(self.density, self.format);
        self.cloud = cloud;
        self.file_bytes = file_bytes;
        self.revision += 1;
        self.scene.remove_node(self.preview);
        self.preview = add_preview(&mut self.scene, &self.cloud, self.home);
        self.sync_preview();
    }

    fn sync_preview(&mut self) {
        let visible = self.shows_points();
        self.scene.set_visible(self.preview, visible);
        if let Some(transform) = self.scene.transform_mut(self.preview) {
            transform.rotation = Quat::from_rotation_y(self.angle);
        }
    }
}

/// Adds the isotropic point preview at [`CENTER`], ordered far to near for the `home` view so
/// its alpha blending composites correctly from there.
fn add_preview(scene: &mut Scene, cloud: &GaussianSplatCloud, home: CameraPreset) -> NodeId {
    let view = SpringCamera::new(home.focus, home.yaw, home.pitch, home.distance)
        .camera(16.0 / 9.0)
        .view_matrix()
        * Mat4::from_translation(CENTER);
    let mut sorter = SplatDepthSorter::new();
    let far_to_near = GaussianSplatCloud::from_splats(
        sorter
            .sort(cloud, &view)
            .iter()
            .filter_map(|&i| cloud.splats.get(i as usize).copied())
            .collect(),
    );
    let node = scene.add_points(far_to_near.to_points(PointsMaterial::new([1.0; 3], 1.0)));
    if let Some(transform) = scene.transform_mut(node) {
        transform.position = CENTER;
    }
    node
}

impl FeatureScene for GaussianSplats {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn configure(&mut self, host: &HostSetup<'_>) {
        self.host_draws_splats = host.draws_splats;
        let home = if host.hud {
            Self::INFO.home.beside_hud()
        } else {
            Self::INFO.home
        };
        if home != self.home {
            self.home = home;
            self.scene.remove_node(self.preview);
            self.preview = add_preview(&mut self.scene, &self.cloud, home);
        }
        self.sync_preview();
    }

    fn step(&mut self, dt: f32) {
        if self.spin && dt > 0.0 && dt.is_finite() {
            self.angle = (self.angle + dt * SPIN_RATE).rem_euclid(std::f32::consts::TAU);
            self.sync_preview();
        }
    }

    fn is_animating(&self) -> bool {
        self.spin
    }

    fn splats(&self) -> Option<SplatLayer<'_>> {
        (!self.shows_points()).then(|| SplatLayer {
            cloud: &self.cloud,
            transform: self.transform(),
            revision: self.revision,
        })
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::choice("mode", "Draw as", &MODE_NAMES, usize::from(self.points))
                .with_hint("Oriented ellipsoids, or one round point per splat"),
            Control::choice("density", "Density", &DENSITY_NAMES, self.density),
            Control::choice("format", "File format", &FORMAT_NAMES, self.format)
                .with_hint("The cloud is encoded and decoded through this codec"),
            Control::toggle("spin", "Spin", self.spin)
                .with_hint("Turning the cloud re-sorts it every frame"),
        ]
    }

    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        match (control, input) {
            ("mode", ControlInput::Choice(index)) if index < MODE_NAMES.len() => {
                self.points = index == 1;
                self.sync_preview();
            }
            ("density", ControlInput::Choice(index)) if index < DENSITY_NAMES.len() => {
                if self.density != index {
                    self.density = index;
                    self.regenerate();
                }
            }
            ("format", ControlInput::Choice(index)) if index < FORMAT_NAMES.len() => {
                if self.format != index {
                    self.format = index;
                    self.regenerate();
                }
            }
            ("spin", ControlInput::Toggle(on)) => self.spin = on,
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        vec![
            Readout::new("Splats", format_compact_u64(self.cloud.len() as u64)),
            Readout::new("File", format!("{:.0} KB", self.file_bytes as f32 / 1024.0)),
            Readout::new(
                "Drawn by",
                if self.shows_points() {
                    "Points"
                } else {
                    "Splat pass"
                },
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hosted() -> GaussianSplats {
        let mut scene = GaussianSplats::new();
        scene.configure(&HostSetup {
            draws_splats: true,
            ..HostSetup::default()
        });
        scene
    }

    #[test]
    fn a_host_without_a_splat_pass_gets_the_point_preview() {
        let plain = GaussianSplats::new();
        assert!(plain.splats().is_none());
        assert!(plain.scene.graph().world_visible(plain.preview));

        let mut scene = hosted();
        assert!(scene.splats().is_some());
        assert!(!scene.scene.graph().world_visible(scene.preview));
        scene.apply("mode", ControlInput::Choice(1));
        assert!(scene.splats().is_none());
        assert!(scene.scene.graph().world_visible(scene.preview));
    }

    #[test]
    fn density_and_format_regenerate_the_cloud_through_the_codec() {
        let mut scene = hosted();
        let (along, around) = DENSITY_GRIDS[1];
        assert_eq!(scene.cloud.len(), (along * around) as usize);
        let bounds = scene.cloud.aabb().expect("a non-empty cloud");
        assert!(
            bounds.center().length() < 0.4,
            "the knot is centered locally"
        );
        let (revision, ply_bytes) = (scene.revision, scene.file_bytes);

        scene.apply("density", ControlInput::Choice(2));
        let (along, around) = DENSITY_GRIDS[2];
        assert_eq!(scene.cloud.len(), (along * around) as usize);
        assert!(scene.revision > revision, "hosts must upload the new cloud");

        scene.apply("density", ControlInput::Choice(1));
        scene.apply("format", ControlInput::Choice(1));
        assert_eq!(
            scene.cloud.len(),
            (DENSITY_GRIDS[1].0 * DENSITY_GRIDS[1].1) as usize
        );
        assert!(
            scene.file_bytes < ply_bytes,
            ".splat packs each splat into 32 bytes"
        );

        // Re-selecting the current option keeps the cloud, so nothing is uploaded again.
        let revision = scene.revision;
        scene.apply("format", ControlInput::Choice(1));
        assert_eq!(scene.revision, revision);
    }

    #[test]
    fn spin_turns_the_layer_about_the_knot_center() {
        let mut scene = hosted();
        let still = scene.splats().expect("layer").transform;
        assert!(!scene.is_animating());
        scene.apply("spin", ControlInput::Toggle(true));
        scene.step(1.0);
        let turned = scene.splats().expect("layer").transform;
        assert!(!turned.abs_diff_eq(still, 1e-3));
        assert!(turned.w_axis.truncate().abs_diff_eq(CENTER, 1e-6));
    }

    #[test]
    fn the_scene_animates_only_while_spin_is_on() {
        let mut scene = hosted();
        let still = scene.splats().expect("layer").transform;
        scene.step(1.0);
        assert_eq!(
            scene.splats().expect("layer").transform,
            still,
            "spin is off"
        );
        assert!(!scene.is_animating(), "at rest the host can stop redrawing");

        scene.apply("spin", ControlInput::Toggle(true));
        assert!(scene.is_animating(), "the host must keep redrawing");
        scene.step(1.0);
        let turned = scene.splats().expect("layer").transform;
        assert_ne!(turned, still);

        scene.apply("spin", ControlInput::Toggle(false));
        assert!(!scene.is_animating());
        scene.step(1.0);
        assert_eq!(scene.splats().expect("layer").transform, turned);
    }

    #[test]
    fn the_cloud_shown_is_the_one_decoded_from_the_file() {
        let (along, around) = DENSITY_GRIDS[1];
        let source = GaussianSplatCloud::from_splats(knot::knot_splats(KNOT_SIZE, along, around));
        // `.splat` stores color and rotation in bytes, so the decoded cloud is close to the
        // generated one but not identical; a cloud that skipped the codec would be identical.
        let (decoded, bytes) = encode_and_decode(1, 1);
        assert_eq!(bytes, source.to_splat_bytes().len());
        assert_eq!(decoded.len(), source.len());
        assert_ne!(
            decoded, source,
            "the cloud never went through the .splat codec"
        );
        assert_eq!(
            decoded,
            parse_splat(&source.to_splat_bytes()).expect("the encoder's own output parses")
        );

        let (decoded, bytes) = encode_and_decode(1, 0);
        assert_eq!(bytes, source.to_ply_bytes().len());
        assert_eq!(
            decoded,
            parse_ply_splats(&source.to_ply_bytes()).expect("the encoder's own output parses")
        );
    }
}
