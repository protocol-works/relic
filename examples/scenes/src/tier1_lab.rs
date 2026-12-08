//! Unified `Tier1Lab` composition, exact triangle raycast inspector state, and `0..=128` light /
//! `0..=250_000` GPU particle stress-test engine shared 1:1 between `demo` and `rune-embed`.

use std::f32::consts::TAU;

use relic_core::color::{hex_rgb, mix_rgb, srgb_to_linear};
use relic_core::glam::{Quat, Vec2, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, CapsuleGeometry, ConeGeometry, CylinderGeometry, DirectionalLight, Fog, Geometry,
    Group, HemisphereLight, LineSegments, Mesh, NodeId, PlaneGeometry, PointLight, Points,
    PointsMaterial, Ray, Scene, ShaderMaterial, SphereGeometry, SpotLight, Sprite,
    StandardMaterial, Texture2D, TorusGeometry, Transform,
};
use relic_physics::SpringValue;

/// Deep obsidian studio clear color (`#04050a`) for [`Tier1Lab`].
pub const TIER1_BG_HEX: u32 = 0x04050a;
/// Maximum simultaneous dynamic lights configurable on [`Tier1Lab`] (`0..=128`).
pub const MAX_LAB_LIGHTS: usize = 128;
/// Maximum simultaneous GPU particles configurable on [`Tier1Lab`] (`0..=250_000`).
pub const MAX_LAB_PARTICLES: usize = 250_000;
/// Default balanced dynamic light count (`1` directional + `1` spot + `1` hemisphere + `3` point lights).
pub const DEFAULT_LAB_LIGHTS: usize = 6;
/// Default balanced particle count across the counter-rotating orbital rings.
pub const DEFAULT_LAB_PARTICLES: usize = 1_200;

/// Major ring radius of the Tier 1 Lab hero torus (open hole radius = `LAB_TORUS_RADIUS - LAB_TORUS_TUBE`).
pub const LAB_TORUS_RADIUS: f32 = 0.88;
/// Tube cross-section radius of the Tier 1 Lab hero torus.
pub const LAB_TORUS_TUBE: f32 = 0.28;

const STAGE_RADIUS: f32 = 4.45;
const STAGE_HEIGHT: f32 = 0.26;
const FLOOR_Y: f32 = -STAGE_HEIGHT;
const MAX_LIGHT_BEACONS: usize = 48;
const PARTICLE_RING_COUNT: usize = 4;

/// Smart discrete particle presets used by keyboard `-` / `=` steppers.
pub const PARTICLE_STEP_LADDER: [usize; 12] = [
    0, 250, 500, 1_200, 2_500, 5_000, 10_000, 25_000, 50_000, 100_000, 175_000, 250_000,
];

/// Fragment-only custom WGSL shader for the Tier 1 Lab plasma core (`SHADER_PRELUDE_WGSL`
/// provides `scene`, `model`, and `VertOut`).
const PLASMA_FRAGMENT_WGSL: &str = r"
@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let params = model.custom[0];
    let t = scene.time.x * params.x;
    let n = normalize(in.world_normal);
    let v = normalize(scene.camera_pos.xyz - in.world_pos);
    let fresnel = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), params.y);
    let p = in.world_pos * params.z;
    let w = sin(p.x * 3.1 + t)
        + sin(p.y * 4.3 - t * 1.3)
        + sin((p.x + p.z) * 2.7 + t * 0.7)
        + sin(length(p.xz) * 5.0 - t * 2.0);
    let k = 0.5 + 0.5 * sin(w * 1.6);
    let scan = smoothstep(0.84, 1.0, 0.5 + 0.5 * sin(in.world_pos.y * 24.0 - t * 3.4));
    let energy = params.w;
    var color = mix(model.custom[1].rgb, model.custom[2].rgb, k) * (0.38 + 0.92 * k * energy);
    color += model.custom[2].rgb * scan * 0.52 * energy;
    color += model.custom[3].rgb * fresnel * (1.45 + energy);
    let dist = distance(scene.camera_pos.xyz, in.world_pos);
    let fog_t = select(
        0.0,
        clamp((dist - scene.fog_params.x) / max(scene.fog_params.y, 1e-4), 0.0, 1.0),
        scene.fog_params.y > 0.0,
    );
    return vec4<f32>(mix(color, scene.fog_color.rgb, fog_t), 1.0);
}
";

/// Render-feature toggles exposed in the Tier 1 Lab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LabToggle {
    /// PCF directional + spot shadow atlas casting.
    Shadows,
    /// `LineSegments::wireframe` overlays + `StandardMaterial::wireframe` on the 4 parametric sculptures.
    Wireframe,
    /// Translucent `StandardMaterial::glass` shells + custom-WGSL plasma orb.
    GlassShader,
    /// Additive GPU `Points` orbital galaxy rings + radial-glow `Sprite` beacons.
    Particles,
}

/// Exact `Scene::pick` hit metadata reported by [`Tier1Lab`]'s Raycast Inspector.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LabPickInfo {
    /// Human-readable object name (`"Torus"`, `"Cylinder"`, `"Cone"`, `"Capsule"`, `"Plasma Core"`, ...).
    pub name: &'static str,
    /// Struck scene-graph [`NodeId`].
    pub node: NodeId,
    /// Exact triangle index (`Some(face)` for triangle meshes, `None` for analytic spheres/planes).
    pub face_index: Option<usize>,
    /// Interpolated surface UV coordinates at the hit point.
    pub uv: Vec2,
    /// Unit world-space surface normal at the hit point.
    pub normal: Vec3,
    /// Exact world-space intersection point.
    pub point: Vec3,
    /// Ray distance from camera eye to [`Self::point`].
    pub distance: f32,
}

struct LabSculpture {
    mesh: NodeId,
    wire: NodeId,
    base: StandardMaterial,
    wire_color: [f32; 3],
    home: Vec3,
    spin_axis: Vec3,
    spin_speed: f32,
}

struct ParticleRing {
    node: NodeId,
    tilt: Quat,
    angular_speed: f32,
}

/// Steps `#lights` up or down across `0..=128` (`1` for `0..16`, `8` for `16..64`, `16` for `64..=128`,
/// or `±1` fine step when `fine` is `true`).
pub fn step_light_count(current: usize, up: bool, fine: bool) -> usize {
    let c = current.min(MAX_LAB_LIGHTS);
    if fine {
        return if up {
            (c + 1).min(MAX_LAB_LIGHTS)
        } else {
            c.saturating_sub(1)
        };
    }
    if up {
        if c < 16 {
            c + 1
        } else if c < 64 {
            ((c / 8 + 1) * 8).min(64)
        } else {
            ((c / 16 + 1) * 16).min(MAX_LAB_LIGHTS)
        }
    } else if c <= 16 {
        c.saturating_sub(1)
    } else if c <= 64 {
        let snapped = if c.is_multiple_of(8) {
            c - 8
        } else {
            (c / 8) * 8
        };
        snapped.max(16)
    } else {
        let snapped = if c.is_multiple_of(16) {
            c - 16
        } else {
            (c / 16) * 16
        };
        snapped.max(64)
    }
}

/// Steps `#particles` up or down across `0..=250_000` along [`PARTICLE_STEP_LADDER`] (or fine
/// `±250` / `±2%` increments when `fine` is `true`).
pub fn step_particle_count(current: usize, up: bool, fine: bool) -> usize {
    let c = current.min(MAX_LAB_PARTICLES);
    if fine {
        let delta = (c / 50).max(250);
        return if up {
            (c + delta).min(MAX_LAB_PARTICLES)
        } else {
            c.saturating_sub(delta)
        };
    }
    if up {
        PARTICLE_STEP_LADDER
            .iter()
            .copied()
            .find(|&step| step > c)
            .unwrap_or(MAX_LAB_PARTICLES)
    } else {
        PARTICLE_STEP_LADDER
            .iter()
            .rev()
            .copied()
            .find(|&step| step < c)
            .unwrap_or(0)
    }
}

/// Maps a `[0.0, 1.0]` UI slider fraction onto `0..=250_000` particles using a smooth `frac^2.5`
/// power curve so the left half gives fine low-count control while `1.0` hits `250_000`.
pub fn particles_from_slider_frac(frac: f32) -> usize {
    let f = frac.clamp(0.0, 1.0);
    if f <= 1e-4 {
        return 0;
    }
    if f >= 0.999_5 {
        return MAX_LAB_PARTICLES;
    }
    let raw = f.powf(2.5) * MAX_LAB_PARTICLES as f32;
    let quantum = if raw < 1_000.0 {
        10.0
    } else if raw < 10_000.0 {
        50.0
    } else if raw < 100_000.0 {
        250.0
    } else {
        500.0
    };
    let rounded = ((raw / quantum).round() * quantum) as usize;
    rounded.clamp(1, MAX_LAB_PARTICLES)
}

/// Inverse of [`particles_from_slider_frac`], mapping `0..=250_000` back onto slider thumb `[0.0, 1.0]`.
pub fn slider_frac_from_particles(count: usize) -> f32 {
    let clamped = count.min(MAX_LAB_PARTICLES);
    if clamped == 0 {
        0.0
    } else if clamped >= MAX_LAB_PARTICLES {
        1.0
    } else {
        (clamped as f32 / MAX_LAB_PARTICLES as f32).powf(1.0 / 2.5)
    }
}

/// Deterministic vibrant HSV (`sat` / `val` in `[0, 1]`) -> sRGB `[0, 1]^3` for orbiting point lights.
fn hsv_to_srgb(hue_turns: f32, sat: f32, val: f32) -> [f32; 3] {
    let h = hue_turns.rem_euclid(1.0) * 6.0;
    let c = val * sat;
    let x = c * (1.0 - (h.rem_euclid(2.0) - 1.0).abs());
    let m = val - c;
    let (r, g, b) = if h < 1.0 {
        (c, x, 0.0)
    } else if h < 2.0 {
        (x, c, 0.0)
    } else if h < 3.0 {
        (0.0, c, x)
    } else if h < 4.0 {
        (0.0, x, c)
    } else if h < 5.0 {
        (x, 0.0, c)
    } else {
        (c, 0.0, x)
    };
    [r + m, g + m, b + m]
}

fn srgb_to_hex([r, g, b]: [f32; 3]) -> u32 {
    let rb = (r.clamp(0.0, 1.0) * 255.0).round() as u32;
    let gb = (g.clamp(0.0, 1.0) * 255.0).round() as u32;
    let bb = (b.clamp(0.0, 1.0) * 255.0).round() as u32;
    (rb << 16) | (gb << 8) | bb
}

/// Deterministic color `(hex_srgb, linear_rgb)` for orbiting point light `k` (`0..125`).
fn orbiting_point_light_color(k: usize) -> (u32, [f32; 3]) {
    // First three lights use signature cyan, warm amber, and emerald jewel tones; higher counts
    // sweep golden-ratio hues so any slice `0..n` up to 125 has maximally distinct vibrant glints.
    let srgb = match k {
        0 => hex_rgb(0x38bdf8),
        1 => hex_rgb(0xffb347),
        2 => hex_rgb(0x5ef2a8),
        _ => {
            let hue = (k as f32 * 0.618_034 + hash(k as i32, 17) * 0.06).rem_euclid(1.0);
            hsv_to_srgb(hue, 0.80, 1.0)
        }
    };
    (srgb_to_hex(srgb), srgb_to_linear(srgb))
}

/// Deterministic 3D position for orbiting point light `k` of `total_point_lights` at `time`.
fn orbiting_point_light_pos(k: usize, total_point_lights: usize, time: f32) -> Vec3 {
    let seed = k as i32;
    let ring = k % 4;
    let slot = k / 4;
    let ring_slots = total_point_lights.div_ceil(4).max(1) as f32;

    let (base_r, base_y, speed) = match ring {
        0 => (3.85, 1.35, 0.54),
        1 => (5.05, 2.15, -0.41),
        2 => (3.05, 2.85, 0.68),
        _ => (6.15, 1.65, -0.31),
    };
    let radius = base_r + (hash(seed, 3) - 0.5) * 0.55;
    let phase = (slot as f32 / ring_slots) * TAU + ring as f32 * 0.78 + hash(seed, 7) * 0.25;
    let angle = phase + time * speed;
    let bob = (time * (1.15 + 0.35 * hash(seed, 11)) + phase * 1.7).sin() * 0.32;
    Vec3::new(
        angle.cos() * radius,
        base_y + bob,
        angle.sin() * (radius * 0.86) - 0.15,
    )
}

/// Deterministic procedural particle `(position, linear_rgba, size_mul)` for `(ring_idx, idx)`.
fn procedural_ring_particle(ring_idx: usize, idx: usize) -> (Vec3, [f32; 4], f32) {
    let cyan = srgb_to_linear(hex_rgb(0x56e4ff));
    let gold = srgb_to_linear(hex_rgb(0xffcb52));
    let magenta = srgb_to_linear(hex_rgb(0xff5fc8));
    let violet = srgb_to_linear(hex_rgb(0x8b7bff));

    let seed = (ring_idx.wrapping_mul(300_007).wrapping_add(idx)) as i32;
    let u1 = hash(seed, 101);
    let u2 = hash(seed, 103);
    let u3 = hash(seed, 107);
    let u4 = hash(seed, 109);
    let u5 = hash(seed, 113);

    let (min_r, span_r, y_base, y_span, arms) = match ring_idx {
        0 => (4.65, 5.2, 0.35, 1.6, 3.0),
        1 => (3.35, 3.6, 0.85, 2.2, 2.0),
        2 => (4.20, 4.8, 0.65, 2.6, 4.0),
        _ => (5.60, 5.8, 0.40, 3.4, 3.0),
    };

    let radial_t = u1.powf(0.78);
    let r = min_r + span_r * radial_t;
    let arm_index = (idx % (arms as usize).max(1)) as f32;
    let spiral_twist = r * if ring_idx.is_multiple_of(2) {
        0.52
    } else {
        -0.48
    };
    let scatter = (u2 - 0.5) * (0.65 + 0.55 * radial_t);
    let angle = (arm_index / arms) * TAU + spiral_twist + scatter;
    let y = y_base + (u3 - 0.32) * y_span * (0.45 + 0.55 * (1.0 - radial_t));

    let palette_pair = match (ring_idx + idx) % 4 {
        0 => mix_rgb(cyan, gold, u4),
        1 => mix_rgb(gold, magenta, u4),
        2 => mix_rgb(cyan, violet, u4),
        _ => mix_rgb(magenta, cyan, u4),
    };
    let alpha = 0.48 + 0.52 * u5;
    let size_mul = 0.55 + 0.95 * hash(seed, 127);

    (
        Vec3::new(angle.cos() * r, y, angle.sin() * r),
        [palette_pair[0], palette_pair[1], palette_pair[2], alpha],
        size_mul,
    )
}

/// Unified Tier 1 Lab showcase and `0..=128` light / `0..=250_000` particle stress-test scene.
pub struct Tier1Lab {
    /// Underlying Relic [`Scene`].
    pub scene: Scene,
    /// `[Torus, Cylinder, Cone, Capsule]`.
    sculptures: Vec<LabSculpture>,
    plasma: NodeId,
    plasma_home: Vec3,
    glass_shells: Vec<NodeId>,
    rim_beacons: Vec<NodeId>,
    light_beacons: Vec<NodeId>,
    particles_root: Group,
    particle_rings: [ParticleRing; PARTICLE_RING_COUNT],
    named: Vec<(NodeId, &'static str)>,
    pulse: SpringValue,
    time: f32,
    light_count: usize,
    particle_count: usize,
    shadows: bool,
    wireframe: bool,
    glass_shader: bool,
    particles_visible: bool,
    hovered_sculpture: Option<usize>,
    hovered: Option<LabPickInfo>,
    hovered_probed: bool,
    last_clicked: Option<LabPickInfo>,
    last_click_probed: bool,
}

impl Default for Tier1Lab {
    fn default() -> Self {
        Self::new()
    }
}

impl Tier1Lab {
    /// Index of the open-hole hero `"Torus"` sculpture.
    pub const TORUS: usize = 0;

    /// Constructs the unified dark-obsidian Tier 1 Lab with [`DEFAULT_LAB_LIGHTS`] lights and
    /// [`DEFAULT_LAB_PARTICLES`] particles.
    pub fn new() -> Self {
        let mut scene = Scene::new()
            .with_background(TIER1_BG_HEX)
            .with_ambient_light(AmbientLight::new(0xb4c0ff, 0.04))
            .with_hemisphere_light(HemisphereLight::new(0x7f9cff, 0x20140a, 0.24))
            .with_directional_light(Self::key_directional_light(true))
            .with_environment_intensity(0.36)
            .with_fog(Fog::new(TIER1_BG_HEX, 16.0, 40.0))
            .with_box_bevel(0.0);

        // Procedural textures: sRGB grids/checkers, tangent-space normal waves, roughness maps, radial glows.
        let copper_grid = scene.add_texture(Texture2D::uv_grid(512, 10, 3, 0xffd296, 0x231a16));
        let checker = scene.add_texture(Texture2D::checkerboard(256, 8, 0xf0ece2, 0x262b36));
        let teal_grid = scene.add_texture(Texture2D::uv_grid(256, 8, 3, 0x45e6d2, 0x0b1619));
        let floor_checker = scene.add_texture(Texture2D::checkerboard(128, 4, 0x131722, 0x090b10));
        let stage_grid = scene.add_texture(Texture2D::uv_grid(512, 16, 2, 0x2dd4bf, 0x242936));
        let wave_normal = scene.add_texture(Texture2D::normal_wave(256, 6.0, 0.62));
        let fine_normal = scene.add_texture(Texture2D::normal_wave(256, 14.0, 0.40));
        let rough_checker = scene.add_texture(Texture2D::roughness_checker(256, 8, 0.12, 0.74));
        let brushed_rough = scene.add_texture(Texture2D::roughness_checker(256, 16, 0.14, 0.48));
        let glow_tex = scene.add_texture(Texture2D::radial_glow(128, 0xffffff, 2.3));
        let spark_tex = scene.add_texture(Texture2D::radial_glow(32, 0xffffff, 1.7));

        // Studio floor + subtle cyan/slate coordinate line grid.
        let floor = scene.add_mesh(
            Mesh::new(
                PlaneGeometry::new(36.0, 36.0),
                StandardMaterial::dielectric_hex(0xffffff, 0.92)
                    .with_albedo_map(floor_checker)
                    .with_roughness_map(rough_checker)
                    .with_uv_scale(14.0, 14.0),
            )
            .with_name("Studio Floor")
            .with_xyz(0.0, FLOOR_Y, 0.0)
            .with_cast_shadow(false),
        );
        scene.add_lines(
            LineSegments::grid(26.0, 52, 0x2a3c5e, 0.34)
                .with_name("lab-floor-grid")
                .with_xyz(0.0, FLOOR_Y + 0.004, 0.0),
        );

        // Circular obsidian UV-grid stage disc (top surface at `y = 0.0`) + golden emissive rim.
        let stage = scene.add_mesh(
            Mesh::new(
                CylinderGeometry::uniform(STAGE_RADIUS, STAGE_HEIGHT, 96),
                StandardMaterial::dielectric_hex(0xe4e9f2, 0.62)
                    .with_albedo_map(stage_grid)
                    .with_roughness_map(brushed_rough)
                    .with_uv_scale(2.0, 2.0),
            )
            .with_name("Textured Stage")
            .with_xyz(0.0, -STAGE_HEIGHT * 0.5, 0.0)
            .with_cast_shadow(false),
        );
        scene.add_mesh(
            Mesh::new(
                TorusGeometry::new(STAGE_RADIUS, 0.038, 12, 180),
                StandardMaterial::emissive_hex(0xffcb52, 1.15),
            )
            .with_name("Stage Golden Rim")
            .with_xyz(0.0, 0.0, 0.0)
            .with_rotation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2))
            .with_cast_shadow(false)
            .with_pickable(false),
        );

        // Four textured + normal/roughness-mapped parametric sculptures arranged in an unobstructed
        // gallery arc around the centerpiece plasma core (`x` within `[-2.85, +2.55]`).
        let specs: [(
            &'static str,
            Geometry,
            StandardMaterial,
            u32,
            Vec3,
            Vec3,
            f32,
        ); 4] = [
            (
                "Torus",
                TorusGeometry::new(LAB_TORUS_RADIUS, LAB_TORUS_TUBE, 36, 96),
                StandardMaterial::metal_hex(0xe8925c, 0.30)
                    .with_albedo_map(copper_grid)
                    .with_normal_map(fine_normal)
                    .with_normal_scale(0.72)
                    .with_roughness_map(brushed_rough)
                    .with_uv_scale(3.0, 1.0)
                    .with_rim(0.40),
                0xffa86b,
                Vec3::new(-2.85, 1.24, 0.35),
                // Spins in its own XY plane so the open center hole always faces the camera.
                Vec3::Z,
                0.35,
            ),
            (
                "Cylinder",
                CylinderGeometry::uniform(0.50, 2.22, 64),
                StandardMaterial::metal_hex(0xdce4f0, 0.34)
                    .with_albedo_map(checker)
                    .with_normal_map(wave_normal)
                    .with_normal_scale(0.80)
                    .with_roughness_map(brushed_rough)
                    .with_uv_scale(4.0, 2.0)
                    .with_rim(0.35),
                0x8fe9ff,
                Vec3::new(-1.38, 1.11, -1.42),
                Vec3::Y,
                0.42,
            ),
            (
                "Cone",
                ConeGeometry::new(0.68, 1.96, 64),
                StandardMaterial::metal_hex(0xf4c75c, 0.24)
                    .with_normal_map(wave_normal)
                    .with_normal_scale(0.48)
                    .with_roughness_map(rough_checker)
                    .with_uv_scale(2.0, 1.0)
                    .with_rim(0.38),
                0xffe29c,
                Vec3::new(1.42, 0.98, -1.35),
                Vec3::Y,
                -0.46,
            ),
            (
                "Capsule",
                CapsuleGeometry::new(0.38, 0.96, 16, 48),
                StandardMaterial::dielectric_hex(0xffffff, 0.26)
                    .with_albedo_map(teal_grid)
                    .with_normal_map(fine_normal)
                    .with_normal_scale(0.58)
                    .with_roughness_map(brushed_rough)
                    .with_uv_scale(2.0, 2.0)
                    .with_rim(0.42),
                0x5cf2dc,
                Vec3::new(2.55, 1.02, 0.42),
                Vec3::Y,
                0.32,
            ),
        ];

        let mut named = vec![(stage, "Textured Stage"), (floor, "Studio Floor")];
        let mut sculptures = Vec::with_capacity(specs.len());
        for (name, geometry, base, wire_hex, home, spin_axis, spin_speed) in specs {
            let wire = scene.add_lines(
                LineSegments::wireframe(&geometry, wire_hex, 0.82)
                    .with_name(format!("{name} wireframe"))
                    .with_position(home),
            );
            let mesh = scene.add_mesh(
                Mesh::new(geometry, base)
                    .with_name(name)
                    .with_position(home),
            );
            named.push((mesh, name));
            sculptures.push(LabSculpture {
                mesh,
                wire,
                base,
                wire_color: srgb_to_linear(hex_rgb(wire_hex)),
                home,
                spin_axis,
                spin_speed,
            });
        }

        // Centerpiece custom-WGSL plasma orb floating above an obsidian plinth inside a glass dome.
        let plinth = scene.add_mesh(
            Mesh::new(
                CylinderGeometry::new(0.56, 0.74, 0.42, 64),
                StandardMaterial::obsidian(),
            )
            .with_name("Obsidian Plinth")
            .with_xyz(0.0, 0.21, -0.32),
        );
        let plasma_home = Vec3::new(0.0, 1.38, -0.32);
        let plasma = scene.add_mesh(
            Mesh::from_shader(
                SphereGeometry::new(0.80, 72),
                ShaderMaterial::from_fragment(PLASMA_FRAGMENT_WGSL)
                    .with_uniform(0, [1.15, 2.5, 1.38, 1.0])
                    .with_uniform_color_hex(1, 0x260b6e, 1.0)
                    .with_uniform_color_hex(2, 0x29e6ff, 1.0)
                    .with_uniform_color_hex(3, 0xff62d4, 1.0),
            )
            .with_name("Plasma Core")
            .with_position(plasma_home),
        );
        named.push((plinth, "Obsidian Plinth"));
        named.push((plasma, "Plasma Core"));

        // Non-pickable translucent glass shells so raycasting inspects the sculptures inside.
        let glass_shells = vec![
            scene.add_mesh(
                Mesh::new(
                    SphereGeometry::new(1.10, 72),
                    StandardMaterial::glass(0x9fe2ff, 0.16),
                )
                .with_name("Plasma Glass Dome")
                .with_position(plasma_home)
                .with_pickable(false)
                .with_cast_shadow(false),
            ),
            scene.add_mesh(
                Mesh::new(
                    CapsuleGeometry::new(0.58, 1.04, 16, 48),
                    StandardMaterial::glass(0xbff8ee, 0.16),
                )
                .with_name("Capsule Glass Dome")
                .with_xyz(2.55, 1.04, 0.42)
                .with_pickable(false)
                .with_cast_shadow(false),
            ),
        ];

        // 8 golden/cyan radial-glow sprite beacons ringing the circular stage rim.
        let rim_beacons: Vec<NodeId> = (0..8_usize)
            .map(|k| {
                let a = TAU * (k as f32 + 0.5) / 8.0;
                let hex = if k.is_multiple_of(2) {
                    0xffcb52
                } else {
                    0x56e4ff
                };
                let [r, g, b] = srgb_to_linear(hex_rgb(hex));
                scene.add_sprite(
                    Sprite::new(Vec2::splat(0.62), [r, g, b, 0.85])
                        .with_name("rim beacon")
                        .with_texture(glow_tex)
                        .additive()
                        .with_pickable(false)
                        .with_xyz(a.cos() * STAGE_RADIUS, 0.16, a.sin() * STAGE_RADIUS),
                )
            })
            .collect();

        // Pre-allocated pool of orbiting light-beacon sprites so dragging `#lights` 0..=128 at
        // 120fps never allocates new `SceneGraph` nodes.
        let mut light_beacons = Vec::with_capacity(MAX_LIGHT_BEACONS);
        for i in 0..MAX_LIGHT_BEACONS {
            let (_, [r, g, b]) = orbiting_point_light_color(i);
            let node = scene.add_sprite(
                Sprite::new(Vec2::splat(0.75), [r, g, b, 0.92])
                    .with_name("light beacon")
                    .with_texture(glow_tex)
                    .additive()
                    .with_pickable(false),
            );
            scene.set_visible(node, false);
            light_beacons.push(node);
        }

        // 4 counter-rotating tilted `Points` orbital rings under one `particles_root` group so
        // `step(dt)` rotates even 250,000 particles in O(1) on the CPU via 4 group quaternions!
        let particles_root = scene.add_group("particle-galaxy", Transform::IDENTITY);
        let ring_specs: [(Quat, f32); PARTICLE_RING_COUNT] = [
            (
                Quat::from_rotation_x(0.06) * Quat::from_rotation_z(-0.04),
                0.09,
            ),
            (
                Quat::from_rotation_x(-0.24) * Quat::from_rotation_z(0.16),
                -0.15,
            ),
            (
                Quat::from_rotation_x(0.36) * Quat::from_rotation_z(-0.26),
                0.12,
            ),
            (
                Quat::from_rotation_x(-0.14) * Quat::from_rotation_z(-0.20),
                -0.06,
            ),
        ];
        let particle_rings = std::array::from_fn(|r| {
            let (tilt, angular_speed) = ring_specs[r];
            let node = scene.add_points_to(
                particles_root,
                Points::new(
                    Vec::new(),
                    PointsMaterial::from_hex(0xffffff, 0.075)
                        .additive()
                        .with_texture(spark_tex),
                )
                .with_name(format!("particle-ring-{r}"))
                .with_rotation(tilt),
            );
            ParticleRing {
                node,
                tilt,
                angular_speed,
            }
        });

        let mut lab = Self {
            scene,
            sculptures,
            plasma,
            plasma_home,
            glass_shells,
            rim_beacons,
            light_beacons,
            particles_root,
            particle_rings,
            named,
            pulse: SpringValue::underdamped(0.0, 95.0, 0.34),
            time: 0.0,
            light_count: 0,
            particle_count: usize::MAX,
            shadows: true,
            wireframe: false,
            glass_shader: true,
            particles_visible: true,
            hovered_sculpture: None,
            hovered: None,
            hovered_probed: false,
            last_clicked: None,
            last_click_probed: false,
        };
        lab.set_light_count(DEFAULT_LAB_LIGHTS);
        lab.set_particle_count(DEFAULT_LAB_PARTICLES);
        lab.apply_toggles();
        lab.step(0.0, 0.0);
        lab
    }

    fn key_directional_light(cast_shadow: bool) -> DirectionalLight {
        DirectionalLight::new(Vec3::new(-0.68, 0.68, 0.34), 2.35)
            .with_color_hex(0xfff0dc)
            .with_cast_shadow(cast_shadow)
            .with_shadow_extent(7.2)
    }

    fn key_spot_light(cast_shadow: bool) -> SpotLight {
        SpotLight::look_at(
            Vec3::new(3.2, 5.8, 3.4),
            Vec3::new(0.0, 0.4, -0.2),
            0xff4fd8,
            62.0,
            16.0,
            0.44,
        )
        .with_cast_shadow(cast_shadow)
    }

    /// Scene-graph [`NodeId`] of the hero `"Torus"` mesh.
    pub fn torus_node(&self) -> NodeId {
        self.sculptures[Self::TORUS].mesh
    }

    /// Scene-graph [`NodeId`] of the `"Torus"` wireframe line overlay.
    pub fn torus_wire_node(&self) -> NodeId {
        self.sculptures[Self::TORUS].wire
    }

    /// World-space center of the open torus hole.
    pub fn torus_hole_center(&self) -> Vec3 {
        self.scene.world_position(self.torus_node())
    }

    /// World-space point on the torus tube centerline (`+X` in the torus's local frame).
    pub fn torus_ring_point(&self) -> Vec3 {
        self.scene
            .world_matrix(self.torus_node())
            .transform_point3(Vec3::new(LAB_TORUS_RADIUS, 0.0, 0.0))
    }

    /// Scene-graph [`NodeId`] of the custom-WGSL `"Plasma Core"` orb.
    pub const fn plasma_node(&self) -> NodeId {
        self.plasma
    }

    /// Scene-graph [`NodeId`]s of the translucent `StandardMaterial::glass` domes.
    pub fn glass_shell_nodes(&self) -> &[NodeId] {
        &self.glass_shells
    }

    /// Scene-graph [`NodeId`]s of the 8 radial-glow stage rim beacons.
    pub fn rim_beacon_nodes(&self) -> &[NodeId] {
        &self.rim_beacons
    }

    /// Root group [`NodeId`] owning the 4 counter-rotating `Points` orbital galaxy rings.
    pub const fn particles_root_node(&self) -> Group {
        self.particles_root
    }

    /// Looks up the human-readable object name of `node`.
    pub fn name_of(&self, node: NodeId) -> &'static str {
        self.named
            .iter()
            .find(|(n, _)| *n == node)
            .map_or("Mesh", |(_, name)| name)
    }

    fn sculpture_index(&self, node: NodeId) -> Option<usize> {
        self.sculptures.iter().position(|s| s.mesh == node)
    }

    /// Casts `ray` against all visible, pickable meshes in [`Self::scene`] and returns exact
    /// triangle / analytic intersection metadata.
    pub fn pick(&self, ray: &Ray) -> Option<LabPickInfo> {
        let hit = self.scene.pick(ray)?;
        Some(LabPickInfo {
            name: self.name_of(hit.tag),
            node: hit.tag,
            face_index: hit.face_index,
            uv: hit.uv,
            normal: hit.normal,
            point: hit.point,
            distance: hit.distance,
        })
    }

    /// Updates live hover raycast state for `ray`, highlighting hovered sculptures.
    pub fn update_hover(&mut self, ray: &Ray) -> Option<LabPickInfo> {
        let info = self.pick(ray);
        self.hovered_sculpture = info.and_then(|h| self.sculpture_index(h.node));
        self.hovered = info;
        self.hovered_probed = true;
        info
    }

    /// Clears hover highlight when the pointer leaves the 3D viewport or enters a 2D HUD card.
    pub fn clear_hover(&mut self) {
        self.hovered_sculpture = None;
        self.hovered = None;
        self.hovered_probed = false;
    }

    /// Records a click raycast for `ray` into both [`Self::last_clicked`] and [`Self::hovered`].
    ///
    /// Clicking `"Plasma Core"` also surges its WGSL energy uniform.
    pub fn record_click(&mut self, ray: &Ray) -> Option<LabPickInfo> {
        let info = self.pick(ray);
        self.hovered_sculpture = info.and_then(|h| self.sculpture_index(h.node));
        self.hovered = info;
        self.hovered_probed = true;
        self.last_clicked = info;
        self.last_click_probed = true;
        if info.is_some_and(|h| h.node == self.plasma) {
            self.surge_plasma();
        }
        info
    }

    /// Pins a pre-computed raycast readout (used by deterministic UI snapshot presets).
    pub fn pin_hit(&mut self, info: Option<LabPickInfo>) {
        self.hovered = info;
        self.hovered_probed = true;
        self.last_clicked = info;
        self.last_click_probed = true;
    }

    /// Latest live hover hit (`None` if idle or pointing at background sky).
    pub const fn hovered(&self) -> Option<LabPickInfo> {
        self.hovered
    }

    /// Returns `true` after pointer motion has probed the viewport (distinguishing miss from idle).
    pub const fn hovered_probed(&self) -> bool {
        self.hovered_probed
    }

    /// Latest clicked hit (`None` if not clicked yet or last click missed into background sky).
    pub const fn last_clicked(&self) -> Option<LabPickInfo> {
        self.last_clicked
    }

    /// Returns `true` after at least one click raycast has been recorded.
    pub const fn last_click_probed(&self) -> bool {
        self.last_click_probed
    }

    /// Whether PCF shadow casting is enabled.
    pub const fn shadows(&self) -> bool {
        self.shadows
    }

    /// Enables or disables PCF shadow casting on the key directional light and spotlight.
    pub fn set_shadows(&mut self, on: bool) {
        self.shadows = on;
        self.scene.directional_light.cast_shadow = on && self.light_count >= 1;
        for spot in self.scene.spot_lights_mut() {
            spot.cast_shadow = on;
        }
    }

    /// Whether sculpture wireframe mode is enabled.
    pub const fn wireframe(&self) -> bool {
        self.wireframe
    }

    /// Enables or disables wireframe rendering on the 4 parametric sculptures.
    pub fn set_wireframe(&mut self, on: bool) {
        self.wireframe = on;
        for s in &self.sculptures {
            self.scene.set_visible(s.wire, on);
            if let Some(mat) = self.scene.material_mut(s.mesh) {
                mat.wireframe = on;
                mat.color = if on { s.wire_color } else { s.base.color };
            }
        }
    }

    /// Whether glass shells and the custom-WGSL plasma core are visible.
    pub const fn glass_and_shader(&self) -> bool {
        self.glass_shader
    }

    /// Shows or hides the translucent `StandardMaterial::glass` domes and custom-WGSL plasma core.
    pub fn set_glass_and_shader(&mut self, on: bool) {
        self.glass_shader = on;
        self.scene.set_visible(self.plasma, on);
        for &shell in &self.glass_shells {
            self.scene.set_visible(shell, on);
        }
    }

    /// Whether the additive GPU particle rings and radial-glow sprite beacons are visible.
    pub const fn particles_visible(&self) -> bool {
        self.particles_visible
    }

    /// Shows or hides the GPU `Points` galaxy rings and radial-glow `Sprite` beacons.
    pub fn set_particles_visible(&mut self, on: bool) {
        self.particles_visible = on;
        self.scene.set_visible(self.particles_root, on);
        for &beacon in &self.rim_beacons {
            self.scene.set_visible(beacon, on);
        }
        self.sync_light_beacon_visibility();
    }

    /// Flips `toggle` and immediately synchronizes [`Self::scene`].
    pub fn toggle(&mut self, toggle: LabToggle) {
        match toggle {
            LabToggle::Shadows => self.set_shadows(!self.shadows),
            LabToggle::Wireframe => self.set_wireframe(!self.wireframe),
            LabToggle::GlassShader => self.set_glass_and_shader(!self.glass_shader),
            LabToggle::Particles => self.set_particles_visible(!self.particles_visible),
        }
    }

    /// Current boolean state of `toggle`.
    pub const fn toggle_state(&self, toggle: LabToggle) -> bool {
        match toggle {
            LabToggle::Shadows => self.shadows,
            LabToggle::Wireframe => self.wireframe,
            LabToggle::GlassShader => self.glass_shader,
            LabToggle::Particles => self.particles_visible,
        }
    }

    fn apply_toggles(&mut self) {
        self.set_shadows(self.shadows);
        self.set_wireframe(self.wireframe);
        self.set_glass_and_shader(self.glass_shader);
        self.set_particles_visible(self.particles_visible);
    }

    /// Surges the custom-WGSL plasma orb's energy uniform with an underdamped spring impulse (`[R]`).
    pub fn surge_plasma(&mut self) {
        self.pulse.impulse(5.5);
    }

    /// Active dynamic light count (`0..=128`).
    pub const fn light_count(&self) -> usize {
        self.light_count
    }

    /// Reconfigures active dynamic lights across `0..=128` (`MAX_LAB_LIGHTS`):
    ///
    /// * `0` — disables directional, spot, hemisphere, and point lights (`intensity = 0.0`, `clear_extra_lights()`).
    /// * `1` — key shadow-casting `DirectionalLight`.
    /// * `2` — + colored shadow-casting `SpotLight`.
    /// * `3` — + sky/ground `HemisphereLight`.
    /// * `4..=128` — + `count - 3` multi-ring orbiting colored `PointLight`s with `1 / sqrt(n)` intensity scaling.
    pub fn set_light_count(&mut self, count: usize) {
        let clamped = count.min(MAX_LAB_LIGHTS);
        self.light_count = clamped;
        self.scene.clear_extra_lights();

        if clamped == 0 {
            self.scene.directional_light.intensity = 0.0;
            self.scene.directional_light.cast_shadow = false;
            self.scene.hemisphere_light = None;
            self.sync_light_beacon_visibility();
            return;
        }

        self.scene.directional_light = Self::key_directional_light(self.shadows);

        if clamped >= 2 {
            self.scene
                .add_spot_light(Self::key_spot_light(self.shadows));
        }

        self.scene.hemisphere_light =
            (clamped >= 3).then(|| HemisphereLight::new(0x7f9cff, 0x20140a, 0.24));

        if clamped >= 4 {
            let point_count = clamped - 3;
            let attenuation = 1.0 / ((point_count as f32).sqrt().max(1.0));
            let intensity = 8.2 * attenuation;
            for k in 0..point_count {
                let (hex, _) = orbiting_point_light_color(k);
                let pos = orbiting_point_light_pos(k, point_count, self.time);
                let range = 6.6 + (k % 3) as f32 * 0.7;
                self.scene
                    .add_point_light(PointLight::new(pos, hex, intensity, range));
            }
        }

        self.sync_light_beacon_visibility();
        self.update_orbiting_lights_and_beacons(self.time);
    }

    fn active_beacon_count(&self) -> usize {
        self.light_count.saturating_sub(3).min(MAX_LIGHT_BEACONS)
    }

    fn sync_light_beacon_visibility(&mut self) {
        let active = if self.particles_visible {
            self.active_beacon_count()
        } else {
            0
        };
        let point_count = self.light_count.saturating_sub(3);
        let scale = (0.86 / (point_count.max(1) as f32).powf(0.24)).clamp(0.28, 0.86);
        for (i, &node) in self.light_beacons.iter().enumerate() {
            let vis = i < active;
            self.scene.set_visible(node, vis);
            if vis && let Some(tf) = self.scene.transform_mut(node) {
                tf.scale = Vec3::splat(scale);
            }
        }
    }

    fn update_orbiting_lights_and_beacons(&mut self, time: f32) {
        let point_count = self.scene.point_lights().len();
        if point_count == 0 {
            return;
        }
        let active_beacons = self.active_beacon_count();
        let mut beacon_positions = [Vec3::ZERO; MAX_LIGHT_BEACONS];

        for (k, light) in self.scene.point_lights_mut().iter_mut().enumerate() {
            let pos = orbiting_point_light_pos(k, point_count, time);
            light.position = pos;
            if let Some(slot) = beacon_positions.get_mut(k) {
                *slot = pos;
            }
        }
        for (&beacon, &pos) in self
            .light_beacons
            .iter()
            .take(active_beacons)
            .zip(&beacon_positions)
        {
            if let Some(tf) = self.scene.transform_mut(beacon) {
                tf.position = pos;
            }
        }
    }

    /// Active particle count (`0..=250_000`) distributed across the 4 orbital `Points` rings.
    pub const fn particle_count(&self) -> usize {
        self.particle_count
    }

    /// Sums `positions.len()` across every `PointsEntry` in [`Self::scene`].
    pub fn total_scene_particles(&self) -> usize {
        self.scene.points().iter().map(|p| p.positions.len()).sum()
    }

    /// Reconfigures GPU particle density across `0..=250_000` (`MAX_LAB_PARTICLES`).
    ///
    /// Uses deterministic prefix-consistent generation + `O(1)` truncation across 4 tilted
    /// `Points` rings so interactive slider drags from `0` to `250,000` and back are instantaneous,
    /// while `step(dt)` stays `O(1)` via 4 `SceneGraph` ring rotations.
    pub fn set_particle_count(&mut self, count: usize) {
        let target = count.min(MAX_LAB_PARTICLES);
        if self.particle_count == target {
            return;
        }
        self.particle_count = target;

        let density_ratio =
            (DEFAULT_LAB_PARTICLES as f32 / target.max(DEFAULT_LAB_PARTICLES) as f32).sqrt();
        let point_size = (0.076 * density_ratio.powf(0.55)).clamp(0.017, 0.076);
        let point_opacity = (0.86 * density_ratio.powf(0.62)).clamp(0.15, 0.86);

        let base_per_ring = target / PARTICLE_RING_COUNT;
        let remainder = target % PARTICLE_RING_COUNT;

        for (ring_idx, ring) in self.particle_rings.iter().enumerate() {
            let ring_target = base_per_ring + usize::from(ring_idx < remainder);
            let Some(entry) = self.scene.points_mut(ring.node) else {
                continue;
            };
            entry.material.size = point_size;
            entry.material.opacity = point_opacity;

            let cur_len = entry.positions.len();
            if ring_target > cur_len {
                let add = ring_target - cur_len;
                entry.positions.reserve(add);
                entry.colors.reserve(add);
                entry.sizes.reserve(add);
                for idx in cur_len..ring_target {
                    let (pos, col, size_mul) = procedural_ring_particle(ring_idx, idx);
                    entry.positions.push(pos);
                    entry.colors.push(col);
                    entry.sizes.push(size_mul);
                }
            } else if ring_target < cur_len {
                entry.positions.truncate(ring_target);
                entry.colors.truncate(ring_target);
                entry.sizes.truncate(ring_target);
            }
        }
    }

    /// Advances sculptures, plasma energy spring, orbiting point lights, and `O(1)` particle-ring
    /// rotations deterministically by `dt` seconds at `time`.
    pub fn step(&mut self, dt: f32, time: f32) {
        self.time = time;
        self.scene.time = time;
        self.pulse.step(dt);
        let pulse = self.pulse.value.abs();
        let energy = (1.0 + self.pulse.value * 0.85).max(0.25);

        for (i, s) in self.sculptures.iter().enumerate() {
            let rotation = Quat::from_axis_angle(s.spin_axis, time * s.spin_speed);
            for node in [s.mesh, s.wire] {
                if let Some(tf) = self.scene.transform_mut(node) {
                    tf.position = s.home;
                    tf.rotation = rotation;
                }
            }
            if let Some(mat) = self.scene.material_mut(s.mesh) {
                let mut live = s.base;
                live.wireframe = self.wireframe;
                if self.wireframe {
                    live.color = s.wire_color;
                }
                live.emissive += pulse * 0.10;
                if self.hovered_sculpture == Some(i) {
                    live.emissive += 0.22;
                }
                *mat = live;
            }
        }

        if let Some(tf) = self.scene.transform_mut(self.plasma) {
            tf.position = self.plasma_home + Vec3::Y * ((time * 1.25).sin() * 0.055);
            tf.rotation = Quat::from_rotation_y(time * 0.35);
        }
        if let Some(shader) = self.scene.shader_mut(self.plasma) {
            shader.uniforms[0][3] = energy;
        }

        self.update_orbiting_lights_and_beacons(time);

        for (k, &beacon) in self.rim_beacons.iter().enumerate() {
            if let Some(tf) = self.scene.transform_mut(beacon) {
                tf.scale = Vec3::splat(1.0 + 0.14 * (time * 2.0 + k as f32).sin() + pulse * 0.18);
            }
        }

        // O(1) CPU particle animation: rotate only the 4 `SceneGraph` ring transforms!
        for ring in &self.particle_rings {
            if let Some(tf) = self.scene.transform_mut(ring.node) {
                tf.rotation = ring.tilt * Quat::from_rotation_y(time * ring.angular_speed);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn light_count_scales_from_0_to_128_with_attenuated_point_lights() {
        let mut lab = Tier1Lab::new();
        assert_eq!(lab.light_count(), DEFAULT_LAB_LIGHTS);
        assert!(lab.scene.directional_light.cast_shadow);
        assert_eq!(lab.scene.spot_lights().len(), 1);
        assert!(lab.scene.hemisphere_light.is_some());
        assert_eq!(lab.scene.point_lights().len(), DEFAULT_LAB_LIGHTS - 3);

        lab.set_light_count(0);
        assert_eq!(lab.light_count(), 0);
        assert!(lab.scene.directional_light.intensity.abs() < 1e-6);
        assert!(!lab.scene.directional_light.cast_shadow);
        assert!(lab.scene.hemisphere_light.is_none());
        assert!(lab.scene.spot_lights().is_empty());
        assert!(lab.scene.point_lights().is_empty());

        lab.set_light_count(1);
        assert!(lab.scene.directional_light.intensity > 1.0);
        assert!(lab.scene.spot_lights().is_empty());
        assert!(lab.scene.hemisphere_light.is_none());

        lab.set_light_count(2);
        assert_eq!(lab.scene.spot_lights().len(), 1);
        assert!(lab.scene.hemisphere_light.is_none());

        lab.set_light_count(3);
        assert!(lab.scene.hemisphere_light.is_some());
        assert!(lab.scene.point_lights().is_empty());

        lab.set_light_count(4);
        let single_intensity = lab.scene.point_lights()[0].intensity;

        lab.set_light_count(999);
        assert_eq!(lab.light_count(), MAX_LAB_LIGHTS);
        assert_eq!(lab.scene.point_lights().len(), MAX_LAB_LIGHTS - 3);
        let max_intensity = lab.scene.point_lights()[0].intensity;
        assert!(
            max_intensity < single_intensity * 0.15,
            "125 point lights attenuate by 1/sqrt(125): {max_intensity} vs {single_intensity}"
        );
    }

    #[test]
    fn particle_count_scales_deterministically_up_to_250k_with_o1_step() {
        let mut a = Tier1Lab::new();
        let mut b = Tier1Lab::new();
        assert_eq!(a.total_scene_particles(), DEFAULT_LAB_PARTICLES);

        a.set_particle_count(0);
        assert_eq!(a.total_scene_particles(), 0);

        a.set_particle_count(300_000);
        assert_eq!(a.particle_count(), MAX_LAB_PARTICLES);
        assert_eq!(a.total_scene_particles(), MAX_LAB_PARTICLES);
        a.step(1.0 / 60.0, 2.5);

        // Prefix-consistent grow + truncate matches direct generation bit-for-bit.
        a.set_particle_count(25_000);
        b.set_particle_count(25_000);
        assert_eq!(a.total_scene_particles(), 25_000);
        assert_eq!(a.scene.points()[0].positions, b.scene.points()[0].positions);
    }

    #[test]
    fn slider_curve_and_steppers_round_trip_cleanly() {
        assert_eq!(particles_from_slider_frac(0.0), 0);
        assert_eq!(particles_from_slider_frac(1.0), MAX_LAB_PARTICLES);
        assert!((slider_frac_from_particles(0)).abs() < 1e-6);
        assert!((slider_frac_from_particles(MAX_LAB_PARTICLES) - 1.0).abs() < 1e-6);

        let mid = particles_from_slider_frac(0.32);
        assert!((10_000..=18_000).contains(&mid));
        let inv = slider_frac_from_particles(mid);
        assert!((inv - 0.32).abs() < 0.01);

        assert_eq!(step_light_count(0, true, false), 1);
        assert_eq!(step_light_count(16, true, false), 24);
        assert_eq!(step_light_count(64, true, false), 80);
        assert_eq!(step_light_count(128, true, false), 128);
        assert_eq!(step_light_count(80, false, false), 64);
        assert_eq!(step_light_count(80, false, true), 79);

        assert_eq!(step_particle_count(1_200, true, false), 2_500);
        assert_eq!(step_particle_count(175_000, true, false), 250_000);
        assert_eq!(step_particle_count(1_200, false, false), 500);
    }
}
