//! Scene emitter, water-surface, light-space matrix, and receiver AABB extraction for
//! [`super::SpectralCausticsPass`].

use bytemuck::{Pod, Zeroable};
use glam::camera::rh::{proj::directx, view::look_at_mat4};
use glam::{Mat4, Vec3};
use relic_core::{
    CausticConfig, CausticEmitterShape, MAX_CAUSTIC_EMITTERS, Scene, cauchy_ior_rgb, transform_aabb,
};

use crate::shadow::GpuShadowSlot;

/// Maximum number of opaque scene receiver AABBs packed into [`CausticUniforms`] so refracted
/// photons land at exact 3D pedestal, plinth, step, and pool-bed elevations.
pub const MAX_CAUSTIC_RECEIVERS: usize = 24;

/// Receivers whose tops differ by no more than this many metres count as one surface.
const LEVEL_TOPS: f32 = 0.01;

/// GPU-packed 112-byte representation of one refractive [`relic_core::CausticEmitter`] or
/// [`relic_core::Water`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuCausticEmitter {
    /// `xyz` = world center; `w` = shape (`0 = Sphere`, `1 = BiconvexLens`, `2 = Prism`, `3 = Water`).
    pub pos_kind: [f32; 4],
    /// `xyz` = unit world `+X` axis; `w` = shape param 0 (`radius` or `half_extents.x`).
    pub axis_x: [f32; 4],
    /// `xyz` = unit world `+Y` axis; `w` = shape param 1 (`thickness`, `half_extents.y`, or `wave_amp`).
    pub axis_y: [f32; 4],
    /// `xyz` = unit world `+Z` axis; `w` = shape param 2 (`curvature_radius`, `half_extents.z`, or `wavelength`).
    pub axis_z: [f32; 4],
    /// `[ior_650nm, ior_532nm, ior_460nm, emitter_intensity]`.
    pub ior_rgb_int: [f32; 4],
    /// `rgb` = linear optical transmission tint; `w` = underwater attenuation scale (`0` for glass).
    pub tint_atten: [f32; 4],
    /// Extra wave / bounding sphere metadata:
    /// - Glass (`kind < 2.5`): `[bound_radius, refractive_shadow_weight, 0.0, 0.0]`
    /// - Water (`kind > 2.5`): `[k0, k1, anim_time, amp1_ratio]`
    pub extra: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuCausticEmitter>() == 112);

/// GPU-packed 32-byte world-space axis-aligned bounding box of an opaque receiver mesh.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuCausticReceiver {
    /// `xyz` = world AABB min; `w` = `1.0` when active.
    pub min_active: [f32; 4],
    /// `xyz` = world AABB max; `w` = number of the surface its top lies in: receivers whose tops
    /// are level share one, so a floor made of several meshes counts as one surface.
    pub max_pad: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuCausticReceiver>() == 32);

/// Per-photon 48-byte GPU record written by `cs_trace_caustic_photons` and consumed as a
/// `VertexStepMode::Instance` buffer by `vs_caustic_splat` (`0` vertex-stage storage buffers).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuCausticPhoton {
    /// `(u_r, v_r, u_g, v_g)` landed light-space caustic-map UVs for `650 nm` and `532 nm`.
    pub uv_rg: [f32; 4],
    /// `(u_b, v_b, splat_radius_uv, aperture_weight)` for `460 nm` and adaptive Gaussian kernel.
    pub uv_b_rad: [f32; 4],
    /// `(gain_r, gain_g, gain_b, emitter_kind)` energy-conserving Jacobian photon flux weights.
    pub gain_rgb: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuCausticPhoton>() == 48);

/// 16-byte-aligned uniform block shared by the compute photon tracer, additive Gaussian splat
/// pass, and fullscreen receiver projection composite (`3264` bytes, `< 16 KiB` downlevel limit).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct CausticUniforms {
    /// Camera world → clip matrix.
    pub view_proj: [[f32; 4]; 4],
    /// Camera clip → world matrix.
    pub inv_view_proj: [[f32; 4]; 4],
    /// Orthographic sun world → light-space clip matrix (`[-1, 1] × [-1, 1] × [0, 1]`).
    pub light_view_proj: [[f32; 4]; 4],
    /// `xyz` = photon emission plane center; `w` = world-space square `extent`.
    pub light_origin: [f32; 4],
    /// `xyz` = unit light-space `+X` (`right`) axis; `w` = `1.0 / extent`.
    pub light_right: [f32; 4],
    /// `xyz` = unit light-space `+Y` (`up`) axis; `w` = light-space depth span (`64.0`).
    pub light_up: [f32; 4],
    /// `xyz` = unit direction pointing *toward* the sun (`D_in = -xyz`); `w` = `config.intensity`.
    pub sun_dir_intensity: [f32; 4],
    /// `rgb` = linear directional sun radiance; `w` = `config.dispersion`.
    pub sun_radiance_disp: [f32; 4],
    /// `rgb` = upper-hemisphere ambient sky irradiance; `w` = `config.refractive_shadow`.
    pub sky_up_shadow: [f32; 4],
    /// `rgb` = lower-hemisphere ambient ground irradiance; `w` = `hdr_or_neg_exposure`.
    pub sky_ground_exp: [f32; 4],
    /// `xyz` = camera eye world position; `w` = `scene.time`.
    pub camera_pos_time: [f32; 4],
    /// `[width, height, 1 / width, 1 / height]`.
    pub viewport: [f32; 4],
    /// `[max_gain, base_splat_radius_uv, absorption_depth_scale, receiver_plane_y]`.
    pub solver_params: [f32; 4],
    /// `[photon_grid, 1 / photon_grid, map_resolution, 1 / map_resolution]`.
    pub grid_params: [f32; 4],
    /// `[reproj_du, reproj_dv, prev_ema_weight, new_ema_weight]`.
    pub temporal_params: [f32; 4],
    /// `[emitter_count, receiver_count, shadow_cascade_count, photon_grid_u32]`.
    pub counts: [u32; 4],
    /// Up to 4 directional CSM shadow-atlas slots for opaque wall/column shadow masking.
    pub shadows: [GpuShadowSlot; 4],
    /// Active refractive glass & Gerstner water emitters.
    pub emitters: [GpuCausticEmitter; MAX_CAUSTIC_EMITTERS],
    /// Active opaque receiver AABBs.
    pub receivers: [GpuCausticReceiver; MAX_CAUSTIC_RECEIVERS],
}

const _: () = assert!(std::mem::size_of::<CausticUniforms>() == 3280);
const _: () = assert!(std::mem::size_of::<CausticUniforms>().is_multiple_of(16));
const _: () = assert!(std::mem::size_of::<CausticUniforms>() <= 16_384);

pub(super) struct ExtractedCaustics {
    pub(super) emitters: [GpuCausticEmitter; MAX_CAUSTIC_EMITTERS],
    pub(super) emitter_count: u32,
    pub(super) receivers: [GpuCausticReceiver; MAX_CAUSTIC_RECEIVERS],
    pub(super) receiver_count: u32,
    pub(super) lowest_floor_y: f32,
    pub(super) sky_up: [f32; 3],
    pub(super) sky_ground: [f32; 3],
}

/// Builds an orthonormal sun-space basis `(right, up, sun_dir)` and world → clip orthographic
/// matrix covering `extent × extent` metres centered on `focus` with depth `[-half_d, +half_d]`.
pub(super) fn build_light_space(
    focus: Vec3,
    sun_dir: Vec3,
    extent: f32,
) -> (Vec3, Vec3, Vec3, Mat4) {
    let l = sun_dir.normalize_or(Vec3::Y);
    let up_hint = if l.y.abs() > 0.94 { Vec3::Z } else { Vec3::Y };
    let right = up_hint.cross(l).normalize_or(Vec3::X);
    let up = l.cross(right).normalize_or(Vec3::Z);

    let half_e = (extent * 0.5).max(0.25);
    let half_d = 48.0_f32;
    let eye = focus + l * half_d;
    let view = look_at_mat4(eye, focus, up);
    let proj = directx::orthographic(-half_e, half_e, -half_e, half_e, 0.0, half_d * 2.0);
    let origin = focus + l * 32.0;
    (origin, right, up, proj * view)
}

pub(super) fn extract_scene_caustics(scene: &Scene, cfg: &CausticConfig) -> ExtractedCaustics {
    let mut emitters = [GpuCausticEmitter::zeroed(); MAX_CAUSTIC_EMITTERS];
    let mut emitter_count = 0_usize;

    // 1. Explicit `CausticEmitter`s first (spheres, lenses, prisms, explicit water patches).
    for raw in scene.caustic_emitters() {
        if emitter_count >= MAX_CAUSTIC_EMITTERS || !raw.active() {
            continue;
        }
        let e = raw.sanitized();
        let rot = e.transform.rotation;
        let ax = (rot * Vec3::X).normalize_or(Vec3::X);
        let ay = (rot * Vec3::Y).normalize_or(Vec3::Y);
        let az = (rot * Vec3::Z).normalize_or(Vec3::Z);
        let sc = e.transform.scale;
        let pos = e.transform.position;
        let ior_rgb = cauchy_ior_rgb(e.ior, e.cauchy_b, cfg.dispersion);

        let (kind, p0, p1, p2, atten, extra) = match e.shape {
            CausticEmitterShape::Sphere { radius } => {
                let r = radius * sc.max_element();
                (0.0, r, r, r, 0.0, [r, cfg.refractive_shadow, 0.0, 0.0])
            }
            CausticEmitterShape::BiconvexLens {
                radius,
                thickness,
                curvature_radius,
            } => {
                let r = radius * sc.x.max(sc.z);
                let t = thickness * sc.y;
                let cr = curvature_radius.max(r * 1.05) * sc.x.max(sc.z);
                (
                    1.0,
                    r,
                    t,
                    cr,
                    0.0,
                    [r.hypot(t * 0.5), cfg.refractive_shadow, 0.0, 0.0],
                )
            }
            CausticEmitterShape::Prism { half_extents } => {
                let he = half_extents * sc;
                (
                    2.0,
                    he.x,
                    he.y,
                    he.z,
                    0.0,
                    [he.length(), cfg.refractive_shadow, 0.0, 0.0],
                )
            }
            CausticEmitterShape::GerstnerWater {
                half_extents,
                wave_amplitude,
                wavelength,
            } => {
                let hx = half_extents.x * sc.x;
                let hz = half_extents.y * sc.z;
                let k0 = std::f32::consts::TAU / wavelength.max(0.1);
                let time = if scene.time.is_finite() {
                    scene.time
                } else {
                    0.0
                };
                (
                    3.0,
                    hx,
                    wave_amplitude * cfg.water_wave_amplitude,
                    hz,
                    cfg.absorption_depth_scale,
                    [k0, k0 * 1.73, time, 0.65],
                )
            }
        };

        emitters[emitter_count] = GpuCausticEmitter {
            pos_kind: [pos.x, pos.y, pos.z, kind],
            axis_x: [ax.x, ax.y, ax.z, p0],
            axis_y: [ay.x, ay.y, ay.z, p1],
            axis_z: [az.x, az.y, az.z, p2],
            ior_rgb_int: [ior_rgb[0], ior_rgb[1], ior_rgb[2], e.intensity],
            tint_atten: [e.tint[0], e.tint[1], e.tint[2], atten],
            extra,
        };
        emitter_count += 1;
    }

    // 2. Auto-extract visible rectangular `Scene::waters()` surfaces as Gerstner water emitters.
    if cfg.include_scene_water {
        let graph = scene.graph();
        let worlds = graph.world_matrices_slice();
        let visible = graph.world_visibility_slice();
        let water_ior_rgb = cfg.water_ior_rgb();
        for w in scene.waters() {
            if emitter_count >= MAX_CAUSTIC_EMITTERS || w.course.is_some() {
                continue;
            }
            if !visible.get(w.node.index()).copied().unwrap_or(false) {
                continue;
            }
            let world = worlds
                .get(w.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let pos = world.transform_point3(Vec3::ZERO);
            let vx = world.transform_vector3(Vec3::X);
            let vy = world.transform_vector3(Vec3::Y);
            let vz = world.transform_vector3(Vec3::Z);
            let sx = vx.length().max(1e-4);
            let sz = vz.length().max(1e-4);
            let hx = w.size.x * 0.5 * sx;
            let hz = w.size.y * 0.5 * sz;
            if hx <= 1e-3 || hz <= 1e-3 {
                continue;
            }
            let ax = vx / sx;
            let ay = vy.normalize_or(Vec3::Y);
            let az = vz / sz;
            let l0 = w.surface.layers[0];
            let l1 = w.surface.layers[1];
            let k0 = std::f32::consts::TAU / l0.wavelength.max(0.2);
            let k1 = std::f32::consts::TAU / l1.wavelength.max(0.15);
            // Normalize screen-space `distortion` relative to `WaterSurface::lake()`'s `0.22`
            // baseline so default lake/pool surfaces produce physically crisp ~1.5-2.5 cm wave
            // slopes capable of focusing sharp underwater caustic webs across 0.8-2.5 m depths.
            let amp = (0.5 * (l0.strength + l1.strength)).clamp(0.18, 2.5)
                * (w.surface.distortion * 3.2).clamp(0.45, 2.0)
                * cfg.water_wave_amplitude;
            let amp1_ratio = if l0.strength > 1e-3 {
                (l1.strength / l0.strength).clamp(0.2, 1.5)
            } else {
                0.7
            };
            let t = w.surface.time(scene.time);
            let tint = [
                w.surface.shallow_color[0].sqrt().clamp(0.35, 1.0),
                w.surface.shallow_color[1].sqrt().clamp(0.35, 1.0),
                w.surface.shallow_color[2].sqrt().clamp(0.35, 1.0),
            ];
            let atten = cfg.absorption_depth_scale / w.surface.clarity.max(0.25);

            emitters[emitter_count] = GpuCausticEmitter {
                pos_kind: [pos.x, pos.y, pos.z, 3.0],
                axis_x: [ax.x, ax.y, ax.z, hx],
                axis_y: [ay.x, ay.y, ay.z, amp],
                axis_z: [az.x, az.y, az.z, hz],
                ior_rgb_int: [water_ior_rgb[0], water_ior_rgb[1], water_ior_rgb[2], 1.0],
                tint_atten: [tint[0], tint[1], tint[2], atten],
                extra: [k0, k1, t, amp1_ratio],
            };
            emitter_count += 1;
        }
    }

    // 3. Extract opaque receiver AABBs near the caustic domain so refracted photons intersect true
    //    3D pedestal tops, stepped shelves, submerged plinths, and pool floors.
    let mut receivers = [GpuCausticReceiver::zeroed(); MAX_CAUSTIC_RECEIVERS];
    let mut receiver_count = 0_usize;
    let mut lowest_floor_y = cfg.receiver_plane_y;
    let graph = scene.graph();
    let worlds = graph.world_matrices_slice();
    let visible = graph.world_visibility_slice();
    let domain_r = cfg.extent * 1.35;

    let mut candidates: Vec<(f32, relic_core::Aabb)> = Vec::new();
    for entry in scene.meshes() {
        if !visible.get(entry.node.index()).copied().unwrap_or(false) {
            continue;
        }
        if entry.material.transmission > 0.05
            || entry.material.opacity < 0.9
            || entry.material.wireframe
        {
            continue;
        }
        let Some(local_aabb) = entry.geometry.local_aabb() else {
            continue;
        };
        let world = worlds
            .get(entry.node.index())
            .copied()
            .unwrap_or(Mat4::IDENTITY);
        let aabb = transform_aabb(local_aabb, world);
        let center = (aabb.min + aabb.max) * 0.5;
        let half = (aabb.max - aabb.min) * 0.5;
        let dx = (center.x - cfg.focus.x).abs() - half.x;
        let dz = (center.z - cfg.focus.z).abs() - half.z;
        if dx > domain_r || dz > domain_r {
            continue;
        }
        let horiz_area = (aabb.max.x - aabb.min.x).max(0.01) * (aabb.max.z - aabb.min.z).max(0.01);
        // Prioritize receivers near `focus` with significant horizontal top/shelf footprint.
        let dist2 = (center.x - cfg.focus.x).powi(2) + (center.z - cfg.focus.z).powi(2);
        let score = horiz_area / (1.0 + 0.15 * dist2);
        candidates.push((score, aabb));
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, aabb) in candidates.into_iter().take(MAX_CAUSTIC_RECEIVERS) {
        if aabb.min.y < lowest_floor_y && aabb.max.y > cfg.focus.y - 12.0 {
            lowest_floor_y = aabb.min.y;
        }
        // Pad degenerate zero-thickness planes (`PlaneGeometry` has `min.y == max.y`) by 2 cm below
        // so ray-AABB slab tests always register clean top hits.
        let min_y = aabb.min.y.min(aabb.max.y - 0.02);
        let surface = receivers[..receiver_count]
            .iter()
            .find(|r| (r.max_pad[1] - aabb.max.y).abs() <= LEVEL_TOPS)
            .map_or(receiver_count as f32, |r| r.max_pad[3]);
        receivers[receiver_count] = GpuCausticReceiver {
            min_active: [aabb.min.x, min_y, aabb.min.z, 1.0],
            max_pad: [aabb.max.x, aabb.max.y, aabb.max.z, surface],
        };
        receiver_count += 1;
    }

    // Ambient sky/ground estimate for receiver albedo deconvolution.
    let amb = Vec3::from(scene.ambient_light.color) * scene.ambient_light.intensity.max(0.0);
    let (sky_up, sky_ground) = if let Some(h) = scene.hemisphere_light {
        let hi = h.intensity.max(0.0);
        (
            (amb + Vec3::from(h.sky_color) * hi).to_array(),
            (amb + Vec3::from(h.ground_color) * hi).to_array(),
        )
    } else {
        (amb.to_array(), amb.to_array())
    };

    ExtractedCaustics {
        emitters,
        emitter_count: emitter_count as u32,
        receivers,
        receiver_count: receiver_count as u32,
        lowest_floor_y,
        sky_up,
        sky_ground,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use relic_core::{BoxGeometry, Mesh, PlaneGeometry, StandardMaterial};

    #[test]
    fn receivers_with_level_tops_share_one_surface() {
        let mut scene = Scene::new();
        let stone = StandardMaterial::new([0.7; 3], 0.0, 0.8);
        // A floor of two meshes, laid a hair apart, with a step on it.
        scene.add_mesh(Mesh::new(PlaneGeometry::new(8.0, 8.0), stone));
        scene.add_mesh(Mesh::new(PlaneGeometry::new(6.0, 6.0), stone).with_xyz(7.0, 0.002, 0.0));
        scene.add_mesh(Mesh::new(BoxGeometry::new(1.0, 0.5, 1.0), stone).with_xyz(0.0, 0.25, 0.0));

        let found = extract_scene_caustics(&scene, &CausticConfig::new());
        assert_eq!(found.receiver_count, 3);
        let surface_at = |top: f32| {
            found.receivers[..3]
                .iter()
                .filter(|r| (r.max_pad[1] - top).abs() < 0.01)
                .map(|r| r.max_pad[3])
                .collect::<Vec<_>>()
        };
        let floor = surface_at(0.0);
        assert_eq!(floor.len(), 2);
        assert!((floor[0] - floor[1]).abs() < 0.5);
        assert!((floor[0] - surface_at(0.5)[0]).abs() > 0.5);
    }
}
