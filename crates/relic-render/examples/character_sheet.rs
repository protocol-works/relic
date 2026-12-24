//! Headless contact sheets of the procedural humanoid (`relic-character` + `relic-anim`).
//!
//! | `--sheet` | Panels |
//! |---|---|
//! | `body` | A-pose from the front, three-quarter, side and back |
//! | `anatomy` | The same views in athletic clothes |
//! | `face` | Close-ups of the face from three sides |
//! | `features` | The bare head, and close-ups of an eye, the nose, the mouth and an ear |
//! | `detail` | Close-ups of a hand and a foot |
//! | `walk` / `run` | Eight evenly spaced phases of the gait from the side |
//! | `jump` / `sit` | Eight evenly spaced phases of the action from the side |
//! | `poses` | Deep joint bends that stress the skin weights |
//! | `people` | Random adults; `--seed` picks others |
//!
//! ```bash
//! cargo run -p relic-render --example character_sheet -- --sheet body --out target/body.png
//! ```

#![forbid(unsafe_code)]

use std::error::Error;
use std::path::{Path, PathBuf};

use glam::Vec3;
use relic_anim::{
    ArmPose, GaitGenerator, GaitParams, HumanoidRig, JumpParams, LegPose, LocalPose, ModelPose,
    Side, SitParams,
};
use relic_character::{
    CharacterSceneInstance, GeneratedCharacter, HairStyle, HumanoidBodyParams, Outfit,
    build_humanoid,
};
use relic_core::{
    AmbientLight, DirectionalLight, HemisphereLight, LoopMode, Mesh, PerspectiveCamera,
    PlaneGeometry, Scene, StandardMaterial,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

const BACKGROUND_HEX: u32 = 0x5a616b;

/// One panel: where the camera stands, what it looks at, and its vertical field of view.
#[derive(Clone, Copy)]
struct View {
    eye: Vec3,
    target: Vec3,
    fov_deg: f32,
}

impl View {
    /// A view of `target` from `yaw_deg` around it (`0` = from the front) at `distance`.
    fn orbit(target: Vec3, yaw_deg: f32, rise: f32, distance: f32, fov_deg: f32) -> Self {
        let yaw = yaw_deg.to_radians();
        let eye = target + Vec3::new(yaw.sin() * distance, rise, yaw.cos() * distance);
        Self {
            eye,
            target,
            fov_deg,
        }
    }
}

struct Args {
    sheet: String,
    out: PathBuf,
    panel: (u32, u32),
    seed: u32,
}

fn parse_args() -> Result<Args, Box<dyn Error>> {
    let mut args = Args {
        sheet: "body".into(),
        out: PathBuf::from("target/character_sheet.png"),
        panel: (420, 760),
        seed: 0,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--sheet" => args.sheet = value()?,
            "--out" => args.out = PathBuf::from(value()?),
            "--panel" => {
                let v = value()?;
                let (w, h) = v.split_once('x').ok_or("--panel expects WxH")?;
                args.panel = (w.parse::<u32>()?.max(16), h.parse::<u32>()?.max(16));
            }
            "--seed" => args.seed = value()?.parse()?,
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    Ok(args)
}

fn studio() -> Scene {
    let mut scene = Scene::new()
        .with_background(BACKGROUND_HEX)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.30))
        .with_hemisphere_light(HemisphereLight::new(0xdfe8f5, 0x7a6a5c, 0.70))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.50, 0.62, 0.80).normalize(), 2.1)
                .with_color_hex(0xfff1e0)
                .with_cast_shadow(true)
                .with_shadow_bias(0.0005)
                .with_shadow_extent(1.1)
                .with_shadow_light_radius(0.04),
        );
    scene.add(Mesh::new(
        PlaneGeometry::new(12.0, 12.0),
        StandardMaterial::from_hex(0x6d737c).with_roughness(0.9),
    ));
    scene
}

struct Posed {
    scene: Scene,
    character: GeneratedCharacter,
    instance: CharacterSceneInstance,
}

impl Posed {
    fn new(params: &HumanoidBodyParams, offset: Vec3) -> Self {
        let mut scene = studio();
        let character = build_humanoid(params);
        let instance = character.instantiate_into(&mut scene);
        if let Some(tf) = scene.graph_mut().transform_mut(instance.root_node) {
            tf.position = offset;
        }
        Self {
            scene,
            character,
            instance,
        }
    }

    fn apply(&mut self, pose: &LocalPose) {
        let mut model = ModelPose::from_rig(&self.character.rig);
        model.compute_from(&self.character.rig, pose);
        model.apply_to_scene(
            &self.character.rig,
            &self.instance.skeleton,
            &mut self.scene,
        );
    }

    fn joint(&self, name: &str) -> Vec3 {
        self.character.rig.bone_index(name).map_or(Vec3::ZERO, |b| {
            self.character.rig.bind_model_matrix(b).w_axis.truncate()
        })
    }
}

/// Sagittal and overhead bends that show candy-wrapping, volume loss and seams at the joints.
fn stress_poses(humanoid: &HumanoidRig) -> Vec<LocalPose> {
    let squat = LegPose::new()
        .with_hip_swing_deg(88.0)
        .with_hip_abduct_deg(12.0)
        .with_knee_bend_deg(105.0)
        .with_ankle_pitch_deg(18.0);
    vec![
        humanoid
            .pose()
            .hips_offset(Vec3::new(0.0, -0.38, -0.10))
            .lean_forward_deg(24.0)
            .leg(Side::Left, squat)
            .leg(Side::Right, squat)
            .arm(
                Side::Left,
                ArmPose::new()
                    .with_shoulder_swing_deg(80.0)
                    .with_elbow_bend_deg(20.0),
            )
            .arm(
                Side::Right,
                ArmPose::new()
                    .with_shoulder_swing_deg(80.0)
                    .with_elbow_bend_deg(20.0),
            )
            .build(),
        humanoid
            .pose()
            .arm(Side::Left, ArmPose::new().with_shoulder_raise_deg(90.0))
            .arm(Side::Right, ArmPose::new().with_shoulder_raise_deg(90.0))
            .build(),
        humanoid
            .pose()
            .chest_twist_deg(28.0)
            .arm(
                Side::Left,
                ArmPose::new()
                    .with_shoulder_raise_deg(150.0)
                    .with_elbow_bend_deg(20.0),
            )
            .arm(
                Side::Right,
                ArmPose::new()
                    .with_shoulder_swing_deg(40.0)
                    .with_elbow_bend_deg(130.0)
                    .with_forearm_twist_deg(60.0),
            )
            .build(),
        humanoid
            .pose()
            .leg(
                Side::Left,
                LegPose::new()
                    .with_hip_swing_deg(95.0)
                    .with_knee_bend_deg(120.0),
            )
            .arm(Side::Left, ArmPose::new().with_elbow_bend_deg(90.0))
            .arm(Side::Right, ArmPose::new().with_elbow_bend_deg(90.0))
            .build(),
    ]
}

struct Sheet {
    renderer: Renderer,
    gpu: GpuContext,
    target: OffscreenTarget,
    panels: Vec<Vec<u8>>,
}

impl Sheet {
    fn new(panel: (u32, u32)) -> Result<Self, Box<dyn Error>> {
        let gpu = GpuContext::headless()?;
        let target = OffscreenTarget::new(&gpu.device, panel.0, panel.1, TargetFormats::default());
        let renderer = Renderer::new(&gpu.device, target.formats());
        Ok(Self {
            renderer,
            gpu,
            target,
            panels: Vec::new(),
        })
    }

    fn shoot(&mut self, scene: &Scene, view: View) -> Result<(), Box<dyn Error>> {
        let camera =
            PerspectiveCamera::new(view.fov_deg.to_radians(), self.target.aspect(), 0.02, 40.0)
                .look_at(view.eye, view.target)
                .into_camera();
        self.renderer.render(
            &self.gpu.device,
            &self.gpu.queue,
            scene,
            &camera,
            &self.target,
        );
        self.panels
            .push(self.target.read_rgba(&self.gpu.device, &self.gpu.queue)?);
        Ok(())
    }

    fn write(&self, path: &Path) -> Result<(), Box<dyn Error>> {
        let (w, h) = (self.target.width() as usize, self.target.height() as usize);
        let n = self.panels.len();
        let mut rgba = vec![0_u8; w * h * n * 4];
        for (i, panel) in self.panels.iter().enumerate() {
            for y in 0..h {
                let src = &panel[y * w * 4..(y + 1) * w * 4];
                let at = (y * w * n + i * w) * 4;
                rgba[at..at + w * 4].copy_from_slice(src);
            }
        }
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        let file = std::io::BufWriter::new(std::fs::File::create(path)?);
        let mut encoder = png::Encoder::new(file, u32::try_from(w * n)?, u32::try_from(h)?);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.write_header()?.write_image_data(&rgba)?;
        println!("wrote {} ({n} panels)", path.display());
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = parse_args()?;
    let mut sheet = Sheet::new(args.panel)?;
    let body = Vec3::new(0.0, 0.90, 0.0);
    let default = HumanoidBodyParams::default();
    match args.sheet.as_str() {
        look @ ("body" | "anatomy") => {
            let outfit = if look == "body" {
                Outfit::casual()
            } else {
                Outfit::athletic()
            };
            let posed = Posed::new(&default.with_outfit(outfit), Vec3::ZERO);
            for yaw in [0.0, 40.0, 90.0, 180.0] {
                sheet.shoot(&posed.scene, View::orbit(body, yaw, 0.1, 4.2, 28.0))?;
            }
        }
        "face" => {
            let woman = default
                .with_femininity(1.0)
                .with_hair(HairStyle::Bob, 0x4a2f1d)
                .with_eye_hex(0x6b4a2a);
            for params in [default, woman] {
                let posed = Posed::new(&params, Vec3::ZERO);
                let face = posed.joint("l_eye") * Vec3::new(0.0, 1.0, 0.0) - Vec3::Y * 0.010;
                for yaw in [0.0, 38.0, 90.0] {
                    sheet.shoot(&posed.scene, View::orbit(face, yaw, 0.02, 0.95, 24.0))?;
                }
            }
        }
        "features" => {
            let params = HumanoidBodyParams::random(args.seed)
                .with_hair(HairStyle::Bald, 0x33231a)
                .with_outfit(default.outfit);
            let params = if args.seed == 0 {
                default.with_hair(HairStyle::Bald, 0x33231a)
            } else {
                params
            };
            let posed = Posed::new(&params, Vec3::ZERO);
            let eye = posed.joint("r_eye");
            let middle = eye * Vec3::new(0.0, 1.0, 1.0);
            for yaw in [0.0, 40.0, 90.0] {
                sheet.shoot(
                    &posed.scene,
                    View::orbit(middle - Vec3::new(0.0, 0.020, 0.05), yaw, 0.0, 0.95, 18.0),
                )?;
            }
            for (at, yaw, rise, fov) in [
                (eye, 0.0, 0.0, 5.0),
                (middle - Vec3::Y * 0.036, 12.0, -0.12, 6.0),
                (middle - Vec3::Y * 0.070, 8.0, 0.0, 6.0),
                (middle + Vec3::new(0.080, -0.020, -0.075), 80.0, 0.0, 6.5),
            ] {
                sheet.shoot(&posed.scene, View::orbit(at, yaw, rise, 0.75, fov))?;
            }
        }
        "detail" => {
            let posed = Posed::new(&default.with_outfit(Outfit::athletic()), Vec3::ZERO);
            let hand = posed.joint("l_middle_1");
            let foot = posed.joint("l_foot") + Vec3::new(0.0, -0.03, 0.05);
            for yaw in [0.0, 70.0, -90.0] {
                sheet.shoot(&posed.scene, View::orbit(hand, yaw, 0.05, 0.75, 20.0))?;
            }
            sheet.shoot(&posed.scene, View::orbit(foot, -40.0, 0.35, 0.75, 26.0))?;
        }
        action @ ("walk" | "run" | "jump" | "sit") => {
            let mut posed = Posed::new(&default, Vec3::ZERO);
            let humanoid = HumanoidRig::from_rig_by_name(&posed.character.rig);
            let clip = match action {
                "walk" => GaitGenerator::walk(&humanoid, &GaitParams::default()),
                "run" => GaitGenerator::run(&humanoid, &GaitParams::default()),
                "jump" => GaitGenerator::jump(&humanoid, &JumpParams::default()),
                _ => GaitGenerator::sit_down(&humanoid, &SitParams::default()),
            };
            let mut pose = LocalPose::from_rig(&posed.character.rig);
            for k in 0..8 {
                // A loop ends where it starts, an action does not.
                let (panels, mode) = match action {
                    "walk" | "run" => (8.0, LoopMode::Loop),
                    _ => (7.0, LoopMode::Once),
                };
                let t = clip.duration * (k as f32) / panels;
                clip.sample_into(&posed.character.rig, t, mode, &mut pose);
                posed.apply(&pose);
                // Room for the flight.
                let (at, fov) = match action {
                    "jump" => (body + Vec3::Y * 0.22, 36.0),
                    _ => (body, 28.0),
                };
                sheet.shoot(&posed.scene, View::orbit(at, 78.0, 0.1, 4.2, fov))?;
            }
        }
        "poses" => {
            let mut posed = Posed::new(&default, Vec3::ZERO);
            let humanoid = HumanoidRig::from_rig_by_name(&posed.character.rig);
            for pose in stress_poses(&humanoid) {
                posed.apply(&pose);
                sheet.shoot(&posed.scene, View::orbit(body, 35.0, 0.2, 4.8, 30.0))?;
            }
        }
        "people" => {
            for k in 0..6 {
                let params = HumanoidBodyParams::random(args.seed * 6 + k);
                let posed = Posed::new(&params, Vec3::ZERO);
                sheet.shoot(&posed.scene, View::orbit(body, 22.0, 0.1, 4.6, 28.0))?;
            }
        }
        other => return Err(format!("unknown sheet {other}").into()),
    }
    sheet.write(&args.out)
}
