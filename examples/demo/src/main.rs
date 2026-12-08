//! `demo` — interactive 60–120fps 3D viewer for Relic on `winit` + `wgpu`.
//!
//! Exercises every crate in the Relic workspace live in a resizable native window (and
//! headlessly via `--snap PATH` for CI and coding agents):
//!
//! * **Scene 1 (`1`)** — gleaming 3D metallic gold beveled-tile **`RELIC`** sculpture on an
//!   architectural slate plinth with orbiting metallic spheres and glowing [`RibbonPass`] trails.
//!   Click any tile or satellite (`Raycaster`) to send an elastic [`SpringValue`] ripple across
//!   the sculpture.
//! * **Scene 2 (`2`)** — **Signature Materials Showcase**: 6 high-subdivision spheres on beveled
//!   pedestals (**Liquid Gold**, **Brushed Titanium**, **Burnished Copper**, **Matte Obsidian**,
//!   **Satin Ceramic**, **Emissive Amber Core**). Click any sphere to smoothly fly [`SpringCamera`]
//!   into a close-up inspection view.
//! * **Controls** — left-drag to orbit, right/Shift-drag to pan, scroll to zoom, click 3D objects
//!   to pulse/focus, `R` for a wave pulse, `Space` for turntable, `1`/`2` to switch scenes,
//!   `0` to reset the camera, `Esc` to quit.

use std::error::Error;
use std::f32::consts::TAU;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use relic::core::math::hash;
use relic::prelude::*;
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};

const WINDOW_TITLE: &str = "Relic — Interactive 3D Demo";
const CONTROL_LEGEND: &str = "Relic Demo — Drag: orbit · Right/Shift-drag: pan · Scroll: zoom · Click: pulse/focus · [R] wave · [Space] turntable · [1] RELIC · [2] Materials · [0] reset · [Esc] quit";

const BG_HEX: u32 = 0x07080b;
const RELIC_CELL: f32 = 0.34;
const LETTER_GAP: f32 = 1.6;
const ORBIT_SENSITIVITY: f32 = 0.0072;
const CLICK_DRAG_THRESHOLD_PX: f32 = 5.0;
const MIN_DISTANCE: f32 = 2.6;
const MAX_DISTANCE: f32 = 42.0;

const GLYPHS: [(char, [&str; 7]); 5] = [
    (
        'R',
        [
            "####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#",
        ],
    ),
    (
        'E',
        [
            "#####", "#....", "#....", "####.", "#....", "#....", "#####",
        ],
    ),
    (
        'L',
        [
            "#....", "#....", "#....", "#....", "#....", "#....", "#####",
        ],
    ),
    (
        'I',
        [
            "#####", "..#..", "..#..", "..#..", "..#..", "..#..", "#####",
        ],
    ),
    (
        'C',
        [
            ".####", "#....", "#....", "#....", "#....", "#....", ".####",
        ],
    ),
];

/// Active interactive 3D scene.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SceneKind {
    /// Scene 1: 3D metallic gold beveled-tile `RELIC` sculpture + orbital spheres & ribbons.
    Relic,
    /// Scene 2: 6-sphere PBR-style Materials Showcase with click-to-focus camera fly-to.
    Materials,
}

impl SceneKind {
    fn home_camera(self) -> (Vec3, f32, f32, f32) {
        match self {
            Self::Relic => (Vec3::new(0.0, 1.55, 0.0), 0.11, 0.18, 14.1),
            Self::Materials => (Vec3::new(0.0, 1.32, 0.0), 0.08, 0.22, 12.8),
        }
    }
}

struct Args {
    snap: Option<PathBuf>,
    width: u32,
    height: u32,
    scene: SceneKind,
    pulse: bool,
    focus: Option<usize>,
}

fn parse_args() -> Result<Args, Box<dyn Error>> {
    let mut args = Args {
        snap: None,
        width: 1280,
        height: 760,
        scene: SceneKind::Relic,
        pulse: false,
        focus: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut next_val = || it.next().ok_or_else(|| format!("{flag} requires a value"));
        match flag.as_str() {
            "--snap" | "--out" => args.snap = Some(PathBuf::from(next_val()?)),
            "--size" => {
                let raw = next_val()?;
                let (w, h) = raw.split_once('x').ok_or("--size expects WxH")?;
                args.width = w.parse::<u32>()?.max(1);
                args.height = h.parse::<u32>()?.max(1);
            }
            "--scene" => {
                let s = next_val()?;
                args.scene = match s.as_str() {
                    "1" | "relic" => SceneKind::Relic,
                    "2" | "materials" => SceneKind::Materials,
                    other => {
                        return Err(
                            format!("unknown --scene {other} (expected relic|materials)").into(),
                        );
                    }
                };
            }
            "--pulse" => args.pulse = true,
            "--focus" => args.focus = Some(next_val()?.parse::<usize>()?),
            "-h" | "--help" => {
                println!(
                    "demo [--snap PATH] [--size WxH] [--scene relic|materials] [--pulse] [--focus 0..5]\n{CONTROL_LEGEND}"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    Ok(args)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PickTag {
    Tile(usize),
    Letter(usize),
    Satellite(usize),
    Swatch(usize),
}

struct RelicTile {
    letter: usize,
    home: Vec3,
    shade: f32,
    spring: SpringValue,
}

struct RelicSculpture {
    tiles: Vec<RelicTile>,
    letter_bounds: Vec<Aabb>,
}

impl RelicSculpture {
    fn new() -> Self {
        let mut scene = SceneGraph::new();
        let plinth = scene.add_root("plinth", Transform::from_xyz(0.0, 0.42, 0.0));
        let word_width = GLYPHS.len() as f32 * 5.0 * RELIC_CELL
            + (GLYPHS.len() - 1) as f32 * LETTER_GAP * RELIC_CELL;

        let mut tiles = Vec::new();
        let mut letter_bounds = Vec::with_capacity(GLYPHS.len());

        for (li, (ch, rows)) in GLYPHS.iter().enumerate() {
            let x0 = -word_width * 0.5 + li as f32 * (5.0 + LETTER_GAP) * RELIC_CELL;
            let node = scene.add_child(
                plinth,
                ch.to_string(),
                Transform::from_xyz(x0, 0.0, 0.0).with_rotation(Quat::from_rotation_x(-0.08)),
            );
            let world = scene.world_matrix(node);
            let mut lo = Vec3::splat(f32::INFINITY);
            let mut hi = Vec3::splat(f32::NEG_INFINITY);

            for (row, line) in rows.iter().enumerate() {
                for (col, byte) in line.bytes().enumerate() {
                    if byte != b'#' {
                        continue;
                    }
                    let local = Vec3::new(
                        (col as f32 + 0.5) * RELIC_CELL,
                        (6.5 - row as f32) * RELIC_CELL,
                        0.0,
                    );
                    let home = world.transform_point3(local);
                    lo = lo.min(home);
                    hi = hi.max(home);
                    let shade = hash((li * 64 + row * 8 + col) as i32, 3);
                    tiles.push(RelicTile {
                        letter: li,
                        home,
                        shade,
                        spring: SpringValue::underdamped(0.0, 150.0, 0.34),
                    });
                }
            }
            let pad = Vec3::splat(RELIC_CELL * 0.65);
            letter_bounds.push(Aabb::new(lo - pad, hi + pad));
        }

        Self {
            tiles,
            letter_bounds,
        }
    }

    fn ripple_from(&mut self, origin: Vec3, strength: f32) -> usize {
        let mut affected = 0;
        for tile in &mut self.tiles {
            let dist = tile.home.distance(origin);
            if dist < 2.2 {
                let falloff = (1.0 - dist / 2.2).powi(2);
                tile.spring.impulse(strength * (0.35 + 0.65 * falloff));
                affected += 1;
            }
        }
        affected
    }

    fn wave(&mut self) {
        for tile in &mut self.tiles {
            let phase = (tile.home.x + 6.0) * 0.45;
            tile.spring.impulse(6.5 + phase.sin() * 2.2);
        }
    }

    fn step(&mut self, dt: f32) {
        for tile in &mut self.tiles {
            tile.spring.step(dt);
        }
    }
}

struct MaterialSwatch {
    name: &'static str,
    material: Material,
    accent: [f32; 3],
    pedestal_pos: Vec3,
    sphere_home: Vec3,
    bob: SpringValue,
}

struct MaterialsGallery {
    swatches: Vec<MaterialSwatch>,
    focused: Option<usize>,
}

impl MaterialsGallery {
    fn new() -> Self {
        let gold = srgb_to_linear(hex_rgb(0xf4c75c));
        let titanium = srgb_to_linear(hex_rgb(0xd4dce6));
        let copper = srgb_to_linear(hex_rgb(0xd6754b));
        let obsidian = srgb_to_linear(hex_rgb(0x161920));
        let ceramic = srgb_to_linear(hex_rgb(0xf0ece3));
        let amber = srgb_to_linear(hex_rgb(0xff9a28));

        let specs: [(&str, Material, [f32; 3]); 6] = [
            (
                "Liquid Gold",
                Material::metal(gold, 0.07).with_rim(0.35),
                gold,
            ),
            (
                "Brushed Titanium",
                Material::metal(titanium, 0.24).with_rim(0.3),
                titanium,
            ),
            (
                "Burnished Copper",
                Material::metal(copper, 0.16).with_rim(0.35),
                copper,
            ),
            (
                "Matte Obsidian",
                Material::new(obsidian, 0.06, 0.86).with_rim(0.45),
                srgb_to_linear(hex_rgb(0x4f9e9b)),
            ),
            (
                "Satin Ceramic",
                Material::dielectric(ceramic, 0.18).with_rim(0.32),
                gold,
            ),
            (
                "Emissive Amber Core",
                Material::emissive(amber, 1.65),
                amber,
            ),
        ];

        let mut scene = SceneGraph::new();
        let stage = scene.add_root("stage", Transform::IDENTITY);
        let mut swatches = Vec::with_capacity(specs.len());
        for (i, (name, material, accent)) in specs.into_iter().enumerate() {
            let t = i as f32 / (specs.len() - 1) as f32 - 0.5;
            let x = t * 10.6;
            let z = (t.abs() * 1.8).powi(2) * 0.45 - 0.35;
            let ped = scene.add_child(stage, name, Transform::from_xyz(x, 0.0, z));
            let orb = scene.add_child(ped, "sphere", Transform::from_xyz(0.0, 1.48, 0.0));
            swatches.push(MaterialSwatch {
                name,
                material,
                accent,
                pedestal_pos: scene.world_matrix(ped).transform_point3(Vec3::ZERO),
                sphere_home: scene.world_matrix(orb).transform_point3(Vec3::ZERO),
                bob: SpringValue::underdamped(0.0, 110.0, 0.36),
            });
        }

        Self {
            swatches,
            focused: None,
        }
    }

    fn sphere_pos(&self, index: usize, time: f32) -> Vec3 {
        let s = &self.swatches[index];
        let idle = (time * 1.4 + index as f32 * 0.9).sin() * 0.035;
        s.sphere_home + Vec3::Y * (idle + s.bob.value * 0.22)
    }

    fn wave(&mut self) {
        for (i, s) in self.swatches.iter_mut().enumerate() {
            s.bob.impulse(4.8 - i as f32 * 0.35);
        }
    }

    fn step(&mut self, dt: f32) {
        for s in &mut self.swatches {
            s.bob.step(dt);
        }
    }
}

fn relic_satellites(time: f32) -> [(Vec3, f32, Material, [f32; 3]); 3] {
    let titanium = srgb_to_linear(hex_rgb(0xd4dce6));
    let copper = srgb_to_linear(hex_rgb(0xd6754b));
    let gold_hi = srgb_to_linear(hex_rgb(0xf6d57a));
    let t = time * 0.55;
    [
        (
            Vec3::new(
                -5.3 + (t * 0.9).sin() * 0.35,
                3.35 + (t * 1.3).cos() * 0.18,
                -1.5 + (t * 0.7).cos() * 0.3,
            ),
            0.52,
            Material::metal(titanium, 0.12).with_rim(0.4),
            titanium,
        ),
        (
            Vec3::new(
                5.15 + (t * 0.8 + 1.4).cos() * 0.35,
                3.0 + (t * 1.1 + 0.8).sin() * 0.18,
                -1.2 + (t * 0.9).sin() * 0.3,
            ),
            0.58,
            Material::metal(copper, 0.14).with_rim(0.4),
            copper,
        ),
        (
            Vec3::new(
                0.35 + (t * 0.6).sin() * 0.45,
                4.25 + (t * 1.4 + 2.1).sin() * 0.16,
                -3.2 + (t * 0.6).cos() * 0.25,
            ),
            0.44,
            Material::metal(gold_hi, 0.07).with_emissive(0.25),
            gold_hi,
        ),
    ]
}

/// Pure CPU simulation + interaction state (unit-tested without a window or GPU).
struct DemoWorld {
    scene: SceneKind,
    rig: SpringCamera,
    auto_orbit: bool,
    time: f32,
    hovered: Option<PickTag>,
    relic: RelicSculpture,
    gallery: MaterialsGallery,
}

impl DemoWorld {
    fn new(scene: SceneKind, auto_orbit: bool) -> Self {
        let (focus, yaw, pitch, distance) = scene.home_camera();
        let mut rig = SpringCamera::new(focus, yaw, pitch, distance);
        rig.fov_y = 0.60;
        Self {
            scene,
            rig,
            auto_orbit,
            time: 1.2,
            hovered: None,
            relic: RelicSculpture::new(),
            gallery: MaterialsGallery::new(),
        }
    }

    fn set_scene(&mut self, scene: SceneKind) {
        if self.scene == scene {
            return;
        }
        self.scene = scene;
        self.hovered = None;
        self.gallery.focused = None;
        self.reset_camera();
    }

    fn reset_camera(&mut self) {
        self.gallery.focused = None;
        let (focus, home_yaw, pitch, distance) = self.scene.home_camera();
        let nearest_yaw = home_yaw + ((self.rig.yaw.value - home_yaw) / TAU).round() * TAU;
        self.rig.yaw.set_target(nearest_yaw);
        self.rig.pitch.set_target(pitch);
        self.rig.distance.set_target(distance);
        self.rig.focus.set_target(focus);
    }

    fn focus_swatch(&mut self, index: usize, snap: bool) {
        let Some(swatch) = self.gallery.swatches.get_mut(index) else {
            return;
        };
        swatch.bob.impulse(4.2);
        let focus = swatch.sphere_home;
        let target_yaw = (focus.x * 0.045).clamp(-0.35, 0.35);
        self.gallery.focused = Some(index);
        if snap {
            self.rig.focus.snap(focus);
            self.rig.yaw.snap(target_yaw);
            self.rig.pitch.snap(0.18);
            self.rig.distance.snap(3.8);
        } else {
            let nearest_yaw = target_yaw + ((self.rig.yaw.value - target_yaw) / TAU).round() * TAU;
            self.rig.focus.set_target(focus);
            self.rig.yaw.set_target(nearest_yaw);
            self.rig.pitch.set_target(0.18);
            self.rig.distance.set_target(3.8);
        }
    }

    fn toggle_turntable(&mut self) {
        self.auto_orbit = !self.auto_orbit;
    }

    fn trigger_wave(&mut self) {
        match self.scene {
            SceneKind::Relic => self.relic.wave(),
            SceneKind::Materials => self.gallery.wave(),
        }
    }

    fn orbit_drag(&mut self, dx: f32, dy: f32) {
        self.rig
            .orbit_by(-dx * ORBIT_SENSITIVITY, dy * ORBIT_SENSITIVITY);
    }

    fn pan_drag(&mut self, dx: f32, dy: f32, viewport_w: f32, viewport_h: f32) {
        let aspect = viewport_w.max(1.0) / viewport_h.max(1.0);
        let cam = self.rig.camera(aspect);
        let forward = cam.forward();
        let right = forward.cross(Vec3::Y).normalize_or(Vec3::X);
        let up = right.cross(forward).normalize_or(Vec3::Y);
        let world_per_px =
            self.rig.distance.value * 2.0 * (self.rig.fov_y * 0.5).tan() / viewport_h.max(1.0);
        self.rig.pan_by((-right * dx + up * dy) * world_per_px);
    }

    fn zoom_wheel(&mut self, factor: f32) {
        self.rig.zoom_by(factor);
        self.rig.distance.target = self.rig.distance.target.clamp(MIN_DISTANCE, MAX_DISTANCE);
    }

    fn build_raycaster(&self) -> Raycaster<PickTag> {
        let mut caster = Raycaster::new();
        match self.scene {
            SceneKind::Relic => {
                for (li, &bounds) in self.relic.letter_bounds.iter().enumerate() {
                    caster.push(Collider::aabb(PickTag::Letter(li), bounds));
                }
                let half = Vec3::new(0.48, 0.48, 0.36) * RELIC_CELL;
                for (i, tile) in self.relic.tiles.iter().enumerate() {
                    let pos = tile.home + Vec3::Z * (tile.spring.value * 0.45);
                    caster.push(
                        Collider::aabb(PickTag::Tile(i), Aabb::from_center_half(pos, half))
                            .with_priority(1),
                    );
                }
                for (si, &(pos, radius, _, _)) in relic_satellites(self.time).iter().enumerate() {
                    caster.push(
                        Collider::sphere(PickTag::Satellite(si), pos, radius * 1.15)
                            .with_priority(1),
                    );
                }
            }
            SceneKind::Materials => {
                for i in 0..self.gallery.swatches.len() {
                    let pos = self.gallery.sphere_pos(i, self.time);
                    caster.push(Collider::sphere(PickTag::Swatch(i), pos, 0.82));
                }
            }
        }
        caster
    }

    fn update_hover(&mut self, x: f32, y: f32, width: f32, height: f32) {
        if width <= 0.0 || height <= 0.0 {
            self.hovered = None;
            return;
        }
        let ray = self
            .rig
            .camera(width / height)
            .screen_ray(x, y, width, height);
        self.hovered = self.build_raycaster().cast(&ray).map(|h| h.tag);
    }

    /// Casts a picking ray through `(x, y)` and triggers either a tile ripple (Scene 1) or
    /// camera fly-to material inspection (Scene 2). Returns affected object count.
    fn click_at(&mut self, x: f32, y: f32, width: f32, height: f32) -> usize {
        if width <= 0.0 || height <= 0.0 {
            return 0;
        }
        let ray = self
            .rig
            .camera(width / height)
            .screen_ray(x, y, width, height);
        let hit = self.build_raycaster().cast(&ray);
        self.hovered = hit.map(|h| h.tag);

        match (self.scene, hit.map(|h| h.tag)) {
            (SceneKind::Relic, Some(PickTag::Tile(idx))) => {
                let origin = self.relic.tiles[idx].home;
                self.relic.ripple_from(origin, 8.2)
            }
            (SceneKind::Relic, Some(PickTag::Letter(li))) => {
                let origin = hit.map_or_else(|| self.relic.letter_bounds[li].center(), |h| h.point);
                self.relic.ripple_from(origin, 7.6)
            }
            (SceneKind::Relic, Some(PickTag::Satellite(si))) => {
                let letter_idx = [0usize, 4, 2][si.min(2)];
                let center = self.relic.letter_bounds[letter_idx].center();
                self.relic.ripple_from(center, 9.0)
            }
            (SceneKind::Materials, Some(PickTag::Swatch(idx))) => {
                self.focus_swatch(idx, false);
                let s = &self.gallery.swatches[idx];
                println!(
                    "focused '{}' (metallic={:.2}, roughness={:.2}, emissive={:.2})",
                    s.name, s.material.metallic, s.material.roughness, s.material.emissive
                );
                1
            }
            (SceneKind::Materials, None) if self.gallery.focused.is_some() => {
                self.reset_camera();
                0
            }
            _ => 0,
        }
    }

    fn step(&mut self, dt: f32, pointer_dragging: bool) {
        let dt = dt.clamp(0.0, 0.05);
        self.time += dt;
        if self.auto_orbit && !pointer_dragging {
            self.rig.yaw.target += dt * 0.20;
        }
        self.rig.step(dt);
        self.relic.step(dt);
        self.gallery.step(dt);
    }
}

/// GPU render passes targeting a 4× MSAA [`OffscreenTarget`].
struct ScenePasses {
    camera_binding: CameraBinding,
    boxes: InstancedMeshPass,
    spheres: InstancedMeshPass,
    ribbons: RibbonPass,
    box_instances: Vec<InstanceData>,
    sphere_instances: Vec<InstanceData>,
    ribbon_verts: Vec<RibbonVertex>,
}

impl ScenePasses {
    fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        let camera_binding = CameraBinding::new(device);
        let boxes = InstancedMeshPass::boxes(device, formats, 4096);
        let spheres = InstancedMeshPass::spheres(device, formats, 40, 64, 64);
        let ribbons = RibbonPass::new(device, &camera_binding, formats, 4096);
        Self {
            camera_binding,
            boxes,
            spheres,
            ribbons,
            box_instances: Vec::with_capacity(512),
            sphere_instances: Vec::with_capacity(32),
            ribbon_verts: Vec::with_capacity(1024),
        }
    }

    fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target: &OffscreenTarget,
        world: &DemoWorld,
    ) -> wgpu::CommandBuffer {
        let bg = srgb_to_linear(hex_rgb(BG_HEX));
        let camera = world.rig.camera(target.aspect());
        self.camera_binding
            .write(queue, &SceneUniforms::new(&camera, bg, world.time));

        self.box_instances.clear();
        self.sphere_instances.clear();
        self.ribbon_verts.clear();

        match world.scene {
            SceneKind::Relic => self.prepare_relic(queue, &camera, bg, world),
            SceneKind::Materials => self.prepare_materials(queue, &camera, bg, world),
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-demo-scene-encoder"),
        });
        {
            let clear = wgpu::Color {
                r: f64::from(bg[0]),
                g: f64::from(bg[1]),
                b: f64::from(bg[2]),
                a: 1.0,
            };
            let mut pass = target.begin(&mut encoder, clear);
            self.boxes.draw(&mut pass);
            self.spheres.draw(&mut pass);
            self.ribbons.draw(&mut pass, &self.camera_binding);
        }
        encoder.finish()
    }

    fn prepare_relic(
        &mut self,
        queue: &wgpu::Queue,
        camera: &Camera,
        bg: [f32; 3],
        world: &DemoWorld,
    ) {
        let gold_hi = srgb_to_linear(hex_rgb(0xf6d57a));
        let gold = srgb_to_linear(hex_rgb(0xdba93e));
        let gold_lo = srgb_to_linear(hex_rgb(0x9a6f20));
        let slate = srgb_to_linear(hex_rgb(0x1b1d23));
        let slate_hi = srgb_to_linear(hex_rgb(0x272a32));
        let tilt = Quat::from_rotation_x(-0.08);

        let hovered_letter = match world.hovered {
            Some(PickTag::Tile(idx)) => Some(world.relic.tiles[idx].letter),
            Some(PickTag::Letter(li)) => Some(li),
            _ => None,
        };

        for (i, tile) in world.relic.tiles.iter().enumerate() {
            let lift = tile.spring.value;
            let is_hovered =
                world.hovered == Some(PickTag::Tile(i)) || hovered_letter == Some(tile.letter);
            let (base_rgb, rough) = if tile.shade > 0.66 {
                (mix_rgb(gold, gold_hi, 0.65), 0.10)
            } else if tile.shade < 0.2 {
                (mix_rgb(gold, gold_lo, 0.45), 0.24)
            } else {
                (gold, 0.16)
            };
            let face_rgb = if is_hovered {
                mix_rgb(base_rgb, gold_hi, 0.35)
            } else {
                base_rgb
            };
            let glow = (lift.abs() * 0.42 + if is_hovered { 0.14 } else { 0.0 }).min(0.95);
            let face_mat = Material::metal(face_rgb, rough)
                .with_emissive(glow)
                .with_rim(0.35);
            let back_mat = Material::metal(gold_lo, 0.34);

            let rot = Quat::from_rotation_y(lift * 0.32) * tilt;
            let pos = tile.home + Vec3::new(0.0, lift * 0.14, lift * 0.45);
            self.box_instances.push(
                InstanceData::box_at(pos, Vec3::new(0.9, 0.9, 0.42) * RELIC_CELL, rot, face_rgb)
                    .with_material(face_mat),
            );
            self.box_instances.push(
                InstanceData::box_at(
                    pos + rot * Vec3::new(0.0, 0.0, -0.3 * RELIC_CELL),
                    Vec3::new(0.98, 0.98, 0.5) * RELIC_CELL,
                    rot,
                    gold_lo,
                )
                .with_material(back_mat),
            );
        }

        for (step, &(w, h, y)) in [(14.0_f32, 0.22_f32, 0.11_f32), (13.2, 0.2, 0.32)]
            .iter()
            .enumerate()
        {
            let segments = 24;
            for k in 0..segments {
                let x = -w * 0.5 + (k as f32 + 0.5) * w / segments as f32;
                let c = if (k + step) % 2 == 0 { slate } else { slate_hi };
                let mat = Material::new(c, 0.2, 0.62);
                self.box_instances.push(
                    InstanceData::box_at(
                        Vec3::new(x, y, 0.0),
                        Vec3::new(w / segments as f32 * 0.97, h, 1.5 - step as f32 * 0.25),
                        Quat::IDENTITY,
                        c,
                    )
                    .with_material(mat),
                );
            }
        }

        let sats = relic_satellites(world.time);
        for (si, &(pos, radius, mut mat, color)) in sats.iter().enumerate() {
            if world.hovered == Some(PickTag::Satellite(si)) {
                mat.emissive += 0.35;
            }
            self.sphere_instances
                .push(InstanceData::sphere(pos, radius, mat.color).with_material(mat));

            let anchor = Vec3::new(pos.x * 0.35, 2.0, 0.0);
            let ctrl = (pos + anchor) * 0.5 + Vec3::Y * 1.2;
            push_ribbon(
                &mut self.ribbon_verts,
                anchor,
                ctrl,
                pos,
                0.065,
                [color[0], color[1], color[2], 0.72],
                32,
                camera.eye,
            );
        }

        let ring_pts: Vec<Vec3> = (0..80)
            .map(|k| {
                let a = TAU * k as f32 / 80.0;
                Vec3::new(a.cos() * 7.2, 0.06, a.sin() * 1.35)
            })
            .collect();
        push_polyline_ribbon(
            &mut self.ribbon_verts,
            &ring_pts,
            true,
            0.055,
            [gold_hi[0], gold_hi[1], gold_hi[2], 0.78],
            camera.eye,
        );

        let box_lighting = Lighting {
            sun_dir: Vec3::new(-0.45, 0.82, 0.68),
            ambient: 0.36,
            diffuse: 1.18,
            specular: 1.05,
            rim_light: 0.45,
            bevel: 0.16,
            fog_color: bg,
            fog_near: 14.0,
            fog_far: 36.0,
        };
        let sphere_lighting = Lighting {
            bevel: 0.0,
            ..box_lighting
        };
        self.boxes
            .upload(queue, camera, &box_lighting, &self.box_instances);
        self.spheres
            .upload(queue, camera, &sphere_lighting, &self.sphere_instances);
        self.ribbons.upload(queue, &self.ribbon_verts);
    }

    fn prepare_materials(
        &mut self,
        queue: &wgpu::Queue,
        camera: &Camera,
        bg: [f32; 3],
        world: &DemoWorld,
    ) {
        let slate = Material::new(srgb_to_linear(hex_rgb(0x1b1e25)), 0.18, 0.58);
        let slate_dark = Material::new(srgb_to_linear(hex_rgb(0x12141a)), 0.12, 0.72);

        self.box_instances.push(
            InstanceData::box_at(
                Vec3::new(0.0, 0.08, -0.05),
                Vec3::new(13.8, 0.16, 3.6),
                Quat::IDENTITY,
                slate_dark.color,
            )
            .with_material(slate_dark),
        );

        for (i, swatch) in world.gallery.swatches.iter().enumerate() {
            let selected =
                world.gallery.focused == Some(i) || world.hovered == Some(PickTag::Swatch(i));
            let ped = swatch.pedestal_pos;
            self.box_instances.push(
                InstanceData::box_at(
                    ped + Vec3::Y * 0.36,
                    Vec3::new(1.32, 0.42, 1.32),
                    Quat::IDENTITY,
                    slate.color,
                )
                .with_material(slate),
            );
            let trim_mat = Material::metal(swatch.accent, 0.20).with_emissive(if selected {
                0.45
            } else {
                0.0
            });
            self.box_instances.push(
                InstanceData::box_at(
                    ped + Vec3::Y * 0.61,
                    Vec3::new(1.06, 0.08, 1.06),
                    Quat::from_rotation_y(i as f32 * 0.12 + world.time * 0.15),
                    swatch.accent,
                )
                .with_material(trim_mat),
            );

            let mut mat = swatch.material;
            if selected && mat.emissive < 0.5 {
                mat.rim = (mat.rim + 0.25).min(1.0);
            }
            let orb_pos = world.gallery.sphere_pos(i, world.time);
            let radius = if selected { 0.80 } else { 0.76 };
            self.sphere_instances
                .push(InstanceData::sphere(orb_pos, radius, mat.color).with_material(mat));
        }

        let gold = world.gallery.swatches[0].accent;
        let ring_pts: Vec<Vec3> = (0..72)
            .map(|k| {
                let a = TAU * k as f32 / 72.0 + world.time * 0.25;
                Vec3::new(
                    a.cos() * 6.6,
                    0.2 + (a * 2.0).sin() * 0.08,
                    a.sin() * 1.9 - 0.05,
                )
            })
            .collect();
        push_polyline_ribbon(
            &mut self.ribbon_verts,
            &ring_pts,
            true,
            0.055,
            [gold[0], gold[1], gold[2], 0.65],
            camera.eye,
        );
        push_ribbon(
            &mut self.ribbon_verts,
            Vec3::new(-5.8, 2.5, -1.2),
            Vec3::new(0.0, 3.35 + (world.time * 0.8).sin() * 0.18, -2.0),
            Vec3::new(5.8, 2.5, -1.2),
            0.06,
            [gold[0], gold[1], gold[2], 0.55],
            40,
            camera.eye,
        );

        let box_lighting = Lighting {
            sun_dir: Vec3::new(-0.42, 0.82, 0.68),
            ambient: 0.38,
            diffuse: 1.15,
            specular: 1.0,
            rim_light: 0.45,
            bevel: 0.14,
            fog_color: bg,
            fog_near: 14.0,
            fog_far: 38.0,
        };
        let sphere_lighting = Lighting {
            bevel: 0.0,
            ..box_lighting
        };
        self.boxes
            .upload(queue, camera, &box_lighting, &self.box_instances);
        self.spheres
            .upload(queue, camera, &sphere_lighting, &self.sphere_instances);
        self.ribbons.upload(queue, &self.ribbon_verts);
    }
}

fn write_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), Box<dyn Error>> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut encoder = png::Encoder::new(file, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header()?.write_image_data(rgba)?;
    Ok(())
}

fn run_headless_snap(args: &Args, out: &Path) -> Result<(), Box<dyn Error>> {
    let gpu = GpuContext::headless()?;
    let target = OffscreenTarget::new(
        &gpu.device,
        args.width,
        args.height,
        TargetFormats::default(),
    );
    let mut passes = ScenePasses::new(&gpu.device, target.formats());
    let mut world = DemoWorld::new(args.scene, false);

    if let Some(idx) = args.focus {
        world.set_scene(SceneKind::Materials);
        world.focus_swatch(idx, true);
    }
    if args.pulse {
        world.trigger_wave();
        for _ in 0..14 {
            world.step(1.0 / 60.0, false);
        }
    }

    let cmd = passes.render(&gpu.device, &gpu.queue, &target, &world);
    gpu.queue.submit([cmd]);
    let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
    write_png(out, target.width(), target.height(), &rgba)?;
    println!(
        "wrote {} ({}x{}, scene={:?})",
        out.display(),
        target.width(),
        target.height(),
        world.scene
    );
    Ok(())
}

/// Windowed swapchain + 4× MSAA offscreen target + blit pipeline.
///
/// Field order ensures `surface` drops before `window`.
struct WindowGpu {
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    device: wgpu::Device,
    queue: wgpu::Queue,
    target: OffscreenTarget,
    passes: ScenePasses,
    blit: BlitPass,
    blit_source: BlitSource,
    window: Arc<Window>,
}

impl WindowGpu {
    fn new(window: Arc<Window>) -> Result<Self, Box<dyn Error>> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance.create_surface(window.clone())?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            ..Default::default()
        }))
        .map_err(|e| RenderError::NoAdapter(e.to_string()))?;

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("relic-demo-device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            ..Default::default()
        }))
        .map_err(|e| RenderError::RequestDevice(e.to_string()))?;

        let caps = surface.get_capabilities(&adapter);
        let surface_format = caps
            .formats
            .iter()
            .copied()
            .find(wgpu::TextureFormat::is_srgb)
            .or_else(|| caps.formats.first().copied())
            .ok_or("surface reported no supported formats")?;
        let alpha_mode = caps
            .alpha_modes
            .first()
            .copied()
            .unwrap_or(wgpu::CompositeAlphaMode::Auto);

        let max_dim = device.limits().max_texture_dimension_2d.max(1);
        let size = window.inner_size();
        let width = size.width.clamp(1, max_dim);
        let height = size.height.clamp(1, max_dim);

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width,
            height,
            present_mode: wgpu::PresentMode::AutoVsync,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: Vec::new(),
            color_space: wgpu::SurfaceColorSpace::Auto,
        };
        surface.configure(&device, &surface_config);

        let target = OffscreenTarget::new(&device, width, height, TargetFormats::default());
        let passes = ScenePasses::new(&device, target.formats());
        let mut blit = BlitPass::new(&device);
        blit.prepare(&device, surface_format);
        let blit_source = blit.bind(&device, target.resolve_view());

        Ok(Self {
            surface,
            surface_config,
            device,
            queue,
            target,
            passes,
            blit,
            blit_source,
            window,
        })
    }

    fn resize(&mut self, new_size: PhysicalSize<u32>) {
        if new_size.width == 0 || new_size.height == 0 {
            return;
        }
        let max_dim = self.device.limits().max_texture_dimension_2d.max(1);
        let width = new_size.width.clamp(1, max_dim);
        let height = new_size.height.clamp(1, max_dim);
        if self.surface_config.width == width && self.surface_config.height == height {
            return;
        }
        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface.configure(&self.device, &self.surface_config);
        self.target = OffscreenTarget::new(&self.device, width, height, TargetFormats::default());
        self.blit_source = self.blit.bind(&self.device, self.target.resolve_view());
    }

    fn reconfigure(&mut self) {
        self.surface.configure(&self.device, &self.surface_config);
    }

    fn draw_frame(&mut self, world: &DemoWorld) {
        let (frame, suboptimal) = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => (frame, false),
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => (frame, true),
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.reconfigure();
                return;
            }
            wgpu::CurrentSurfaceTexture::Occluded
            | wgpu::CurrentSurfaceTexture::Timeout
            | wgpu::CurrentSurfaceTexture::Validation => return,
        };

        let scene_cmd = self
            .passes
            .render(&self.device, &self.queue, &self.target, world);

        let frame_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut blit_encoder =
            self.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("relic-demo-blit-encoder"),
                });
        {
            let mut pass = blit_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("relic-demo-present-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &frame_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let w = self.surface_config.width as f32;
            let h = self.surface_config.height as f32;
            let encode_srgb = !self.surface_config.format.is_srgb();
            self.blit.draw(
                &self.queue,
                &mut pass,
                &self.blit_source,
                [0.0, 0.0, w, h],
                [w, h],
                self.surface_config.format,
                encode_srgb,
            );
        }

        self.queue.submit([scene_cmd, blit_encoder.finish()]);
        self.window.pre_present_notify();
        self.queue.present(frame);

        if suboptimal {
            self.reconfigure();
        }
    }
}

struct DemoApp {
    initial_size: (u32, u32),
    world: DemoWorld,
    gpu: Option<WindowGpu>,
    init_error: Option<Box<dyn Error>>,
    last_frame: Instant,
    cursor_pos: Option<Vec2>,
    left_down: bool,
    right_down: bool,
    left_press_pos: Option<Vec2>,
    left_dragged: bool,
    modifiers: ModifiersState,
    occluded: bool,
}

impl DemoApp {
    fn new(width: u32, height: u32, scene: SceneKind) -> Self {
        Self {
            initial_size: (width, height),
            world: DemoWorld::new(scene, true),
            gpu: None,
            init_error: None,
            last_frame: Instant::now(),
            cursor_pos: None,
            left_down: false,
            right_down: false,
            left_press_pos: None,
            left_dragged: false,
            modifiers: ModifiersState::empty(),
            occluded: false,
        }
    }

    fn is_dragging(&self) -> bool {
        (self.left_down && self.left_dragged) || self.right_down
    }
}

impl ApplicationHandler for DemoApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        let attrs = WindowAttributes::default()
            .with_title(WINDOW_TITLE)
            .with_inner_size(LogicalSize::new(
                f64::from(self.initial_size.0),
                f64::from(self.initial_size.1),
            ));
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                self.init_error = Some(Box::new(e));
                event_loop.exit();
                return;
            }
        };
        match WindowGpu::new(window) {
            Ok(gpu) => {
                println!("{CONTROL_LEGEND}");
                self.last_frame = Instant::now();
                gpu.window.request_redraw();
                self.gpu = Some(gpu);
            }
            Err(e) => {
                self.init_error = Some(e);
                event_loop.exit();
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Occluded(occluded) => {
                self.occluded = occluded;
                if !occluded && let Some(gpu) = &self.gpu {
                    self.last_frame = Instant::now();
                    gpu.window.request_redraw();
                }
            }
            WindowEvent::Resized(size) => {
                if let Some(gpu) = &mut self.gpu {
                    gpu.resize(size);
                    gpu.window.request_redraw();
                }
            }
            WindowEvent::ModifiersChanged(mods) => {
                self.modifiers = mods.state();
            }
            WindowEvent::CursorMoved {
                position: PhysicalPosition { x, y },
                ..
            } => {
                let next = Vec2::new(x as f32, y as f32);
                if let Some(prev) = self.cursor_pos {
                    let delta = next - prev;
                    let (vw, vh) = self.gpu.as_ref().map_or((1280.0, 760.0), |g| {
                        (
                            g.surface_config.width as f32,
                            g.surface_config.height as f32,
                        )
                    });
                    if self.right_down || (self.left_down && self.modifiers.shift_key()) {
                        self.left_dragged = true;
                        self.world.pan_drag(delta.x, delta.y, vw, vh);
                    } else if self.left_down {
                        if let Some(press) = self.left_press_pos
                            && next.distance(press) >= CLICK_DRAG_THRESHOLD_PX
                        {
                            self.left_dragged = true;
                        }
                        if self.left_dragged {
                            self.world.orbit_drag(delta.x, delta.y);
                        }
                    } else {
                        self.world.update_hover(next.x, next.y, vw, vh);
                    }
                }
                self.cursor_pos = Some(next);
            }
            WindowEvent::MouseInput { state, button, .. } => match (button, state) {
                (MouseButton::Left, ElementState::Pressed) => {
                    self.left_down = true;
                    self.left_press_pos = self.cursor_pos;
                    self.left_dragged = false;
                }
                (MouseButton::Left, ElementState::Released) => {
                    if self.left_down
                        && !self.left_dragged
                        && !self.modifiers.shift_key()
                        && let (Some(pos), Some(gpu)) = (self.cursor_pos, &self.gpu)
                    {
                        let vw = gpu.surface_config.width as f32;
                        let vh = gpu.surface_config.height as f32;
                        let _ = self.world.click_at(pos.x, pos.y, vw, vh);
                    }
                    self.left_down = false;
                    self.left_press_pos = None;
                    self.left_dragged = false;
                }
                (MouseButton::Right, ElementState::Pressed) => {
                    self.right_down = true;
                }
                (MouseButton::Right, ElementState::Released) => {
                    self.right_down = false;
                }
                _ => {}
            },
            WindowEvent::MouseWheel { delta, .. } => {
                let factor = match delta {
                    MouseScrollDelta::LineDelta(_, y) => (-y * 0.12).exp(),
                    MouseScrollDelta::PixelDelta(pos) => (-pos.y as f32 * 0.0025).exp(),
                };
                self.world.zoom_wheel(factor);
            }
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed && !event.repeat =>
            {
                match event.physical_key {
                    PhysicalKey::Code(KeyCode::Escape) => event_loop.exit(),
                    PhysicalKey::Code(KeyCode::KeyR) => self.world.trigger_wave(),
                    PhysicalKey::Code(KeyCode::Space) => self.world.toggle_turntable(),
                    PhysicalKey::Code(KeyCode::Digit1) => self.world.set_scene(SceneKind::Relic),
                    PhysicalKey::Code(KeyCode::Digit2) => {
                        self.world.set_scene(SceneKind::Materials);
                    }
                    PhysicalKey::Code(KeyCode::Digit0) => self.world.reset_camera(),
                    _ => {}
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = now.duration_since(self.last_frame).as_secs_f32();
                self.last_frame = now;
                let dragging = self.is_dragging();
                self.world.step(dt, dragging);
                if let Some(gpu) = &mut self.gpu {
                    gpu.draw_frame(&self.world);
                    if !self.occluded {
                        gpu.window.request_redraw();
                    }
                }
            }
            _ => {}
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = parse_args()?;
    if let Some(out) = &args.snap {
        return run_headless_snap(&args, out);
    }

    let event_loop = EventLoop::new()?;
    let mut app = DemoApp::new(args.width, args.height, args.scene);
    event_loop.run_app(&mut app)?;
    if let Some(err) = app.init_error {
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn center_click_ripples_relic_sculpture_and_settles() {
        let mut world = DemoWorld::new(SceneKind::Relic, false);
        assert_eq!(world.relic.tiles.len(), 75);

        let affected = world.click_at(640.0, 380.0, 1280.0, 760.0);
        assert!(affected > 0, "expected center click on 'L' to ripple tiles");
        world.step(1.0 / 60.0, false);
        assert!(
            world
                .relic
                .tiles
                .iter()
                .any(|t| t.spring.value.abs() > 1e-3),
            "struck tiles must spring forward"
        );

        for _ in 0..240 {
            world.step(1.0 / 60.0, false);
        }
        assert!(
            world.relic.tiles.iter().all(|t| t.spring.is_settled(1e-2)),
            "tile springs settle cleanly back to rest"
        );
    }

    #[test]
    fn materials_scene_click_flies_camera_to_focused_sphere() {
        let mut world = DemoWorld::new(SceneKind::Materials, false);
        let cam = world.rig.camera(1280.0 / 760.0);
        let target_sphere = world.gallery.sphere_pos(0, world.time);
        let [sx, sy] = cam
            .project_to_screen(target_sphere, 1280.0, 760.0)
            .expect("Liquid Gold sphere projects");

        let hit_count = world.click_at(sx, sy, 1280.0, 760.0);
        assert_eq!(hit_count, 1);
        assert_eq!(world.gallery.focused, Some(0));

        for _ in 0..180 {
            world.step(1.0 / 60.0, false);
        }
        assert!(
            world
                .rig
                .focus
                .value
                .distance(world.gallery.swatches[0].sphere_home)
                < 1e-2
        );
        assert!((world.rig.distance.value - 3.8).abs() < 1e-2);

        world.reset_camera();
        assert_eq!(world.gallery.focused, None);
    }
}
