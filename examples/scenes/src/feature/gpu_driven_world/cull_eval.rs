//! Deterministic 25,000-prop temple-city placement, golden frozen-camera frustum wireframe
//! builder, and conservative coarse-tile max-Z software wall occlusion evaluator for GPU-free
//! HUD readouts in [`super::GpuDrivenWorld`].

use std::f32::consts::PI;

use relic_core::glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use relic_core::math::hash;
use relic_core::{Aabb, Camera, LineVertexData, Projection};

use super::assets::PROP_ARCHETYPE_COUNT;
use super::{HOME_DISTANCE, HOME_FOCUS, MATERIAL_VARIANTS_PER_ARCHETYPE};

/// Places prop `i` (`0..25,000`) deterministically across:
/// - **Forecourt Portico** (`z in +2.2 .. +23.0`): rich sunlit avenues in front of the walls,
/// - **Central Sanctuary Axis** (`z in -4.8 .. -31.0, |x| <= 3.5`): visible through the gateway,
/// - **Sunken Fortified Temple City** (`z in -6.2 .. -116.0`): sprawling districts hidden directly
///   behind the `14.6 m`-tall stone curtain walls and `14.4 m` inner sanctum wall (`> 68%` Hi-Z
///   occluded from the home entrance camera).
pub(super) fn deterministic_prop_placement(i: usize) -> (usize, usize, Mat4) {
    // Interleave zones per index (`i % 50`) so `5k`, `15k`, and `25k` prefixes preserve the exact
    // same architectural balance and >65% Hi-Z occlusion ratio.
    let slot = i % 50;
    let group = i / 50;
    let seed = i as i32;
    let h1 = hash(seed, 17);
    let h2 = hash(seed, 53);
    let h3 = hash(seed, 97);

    let (pos, yaw, scale, arch) = if slot < 6 {
        // 12% Forecourt processional avenues & plazas (`z = +2.4 .. +22.8`, unoccluded).
        let fore_idx = group * 6 + slot;
        let lane = fore_idx % 8;
        let row = fore_idx / 8;
        let base_x = match lane {
            0 => -4.8,
            1 => 4.8,
            2 => -8.4,
            3 => 8.4,
            4 => -12.0,
            5 => 12.0,
            6 => -15.6,
            _ => 15.6,
        };
        let z = 2.6 + ((row % 22) as f32) * 0.92 + (h1 - 0.5) * 0.25;
        let x = base_x + (h2 - 0.5) * 0.45 + ((row / 22) as f32) * 0.32 * base_x.signum();
        let arch = match lane % 4 {
            0 => 0, // Fluted column
            1 => 2, // Amphora urn
            2 => 1, // Obelisk
            _ => fore_idx % PROP_ARCHETYPE_COUNT,
        };
        let s = 0.82 + h3 * 0.26;
        (Vec3::new(x, 0.0, z), (h1 - 0.5) * 0.4, s, arch)
    } else if slot < 9 {
        // 6% Central Sacred Avenue (`z = -5.2 .. -30.5`, `x in [-3.4, +3.4]`, visible through gate).
        let ave_idx = group * 3 + (slot - 6);
        let side = if ave_idx.is_multiple_of(2) {
            -1.0_f32
        } else {
            1.0_f32
        };
        let tier = (ave_idx / 2) % 3;
        let row = ave_idx / 6;
        let x = side * (1.75 + tier as f32 * 0.78) + (h1 - 0.5) * 0.16;
        let z = -5.2 - ((row % 28) as f32) * 0.90 - (h2 * 0.22);
        let arch = match tier {
            0 => 0, // Fluted columns framing avenue
            1 => 5, // Sanctuary braziers
            _ => 3, // Triumphal arches / urns
        };
        let s = 0.85 + h3 * 0.22;
        (Vec3::new(x, 0.0, z), side * PI * 0.5, s, arch)
    } else {
        // 82% Sunken Fortified Temple City behind the 14.6 m curtain walls & 14.4 m sanctum wall.
        let city_idx = group * 41 + (slot - 9);
        let z_frac = (((city_idx * 73) % 997) as f32 + h1) / 998.0;
        let z = -6.4 - z_frac * 108.0;
        let dist_from_home = (HOME_FOCUS.z + HOME_DISTANCE - z).max(28.0);
        let in_frustum_half_w = (dist_from_home * 0.49).min(43.5);

        let x = if city_idx.is_multiple_of(7) {
            let side = if (city_idx / 7).is_multiple_of(2) {
                -1.0
            } else {
                1.0
            };
            let span = (dist_from_home * 0.68).max(in_frustum_half_w + 6.0);
            side * (in_frustum_half_w + 5.5 + h2 * (span - in_frustum_half_w).max(8.0))
        } else if z < -37.2 && city_idx.is_multiple_of(5) {
            (h2 - 0.5) * 24.0
        } else {
            let side = if city_idx.is_multiple_of(2) {
                -1.0
            } else {
                1.0
            };
            let min_x = 5.4_f32;
            let max_x = in_frustum_half_w.max(min_x + 2.0);
            side * (min_x + h2 * (max_x - min_x))
        };

        let arch = (city_idx + (seed as usize / 7)) % PROP_ARCHETYPE_COUNT;
        let s = 0.76 + h3 * 0.34;
        let yaw = ((city_idx % 4) as f32) * (PI * 0.5) + (h1 - 0.5) * 0.28;
        (Vec3::new(x, 0.0, z), yaw, s, arch)
    };

    let mat_var = (i * 7 + arch * 3) % MATERIAL_VARIANTS_PER_ARCHETYPE;
    let xf =
        Mat4::from_scale_rotation_translation(Vec3::splat(scale), Quat::from_rotation_y(yaw), pos);
    (arch, mat_var, xf)
}

pub(super) fn build_frustum_wireframe_vertices(
    cam: &Camera,
    max_far: f32,
    out: &mut Vec<LineVertexData>,
) {
    let (fov_y, aspect, near, far) = match cam.projection {
        Projection::Perspective {
            fov_y_rad,
            aspect,
            near,
            far,
        } => (fov_y_rad, aspect, near.max(0.4), far.min(max_far)),
        _ => return,
    };
    let forward = (cam.target - cam.eye)
        .try_normalize()
        .unwrap_or(Vec3::NEG_Z);
    let right = forward.cross(cam.up).try_normalize().unwrap_or(Vec3::X);
    let up = right.cross(forward).normalize();

    let tan_y = (fov_y * 0.5).tan();
    let tan_x = tan_y * aspect;
    let corners_at = |d: f32| -> [Vec3; 4] {
        let c = cam.eye + forward * d;
        let hx = right * (d * tan_x);
        let hy = up * (d * tan_y);
        [c - hx - hy, c + hx - hy, c + hx + hy, c - hx + hy]
    };

    let n = corners_at(near);
    let f = corners_at(far.max(near + 2.0));
    let push_seg = |dst: &mut Vec<LineVertexData>, a: Vec3, b: Vec3, hex: u32| {
        dst.push(LineVertexData::from_hex(a, hex, 1.0));
        dst.push(LineVertexData::from_hex(b, hex, 1.0));
    };

    for k in 0..4 {
        let next = (k + 1) % 4;
        push_seg(out, n[k], n[next], 0xffe066);
        push_seg(out, f[k], f[next], 0xffb733);
        push_seg(out, n[k], f[k], 0xffcc4d);
    }
}

/// Conservative CPU coarse screen-tile max-Z buffer for the scene's solid stone occluder walls,
/// mirroring GPU `HiZPyramid` occlusion counts for live GPU-free HUD readouts.
pub(super) struct SoftwareWallDepthGrid {
    view: Mat4,
    view_proj: Mat4,
    z_near: f32,
    tiles: Vec<f32>,
}

impl SoftwareWallDepthGrid {
    const W: usize = 160;
    const H: usize = 90;

    pub(super) fn build(cam: &Camera, z_near: f32, walls: &[Aabb]) -> Self {
        let view = cam.view_matrix();
        let view_proj = cam.view_proj();
        let mut tiles = vec![1.0_f32; Self::W * Self::H];

        for wall in walls {
            let faces: [[Vec3; 4]; 4] = [
                [
                    Vec3::new(wall.min.x, wall.min.y, wall.max.z),
                    Vec3::new(wall.max.x, wall.min.y, wall.max.z),
                    Vec3::new(wall.max.x, wall.max.y, wall.max.z),
                    Vec3::new(wall.min.x, wall.max.y, wall.max.z),
                ],
                [
                    Vec3::new(wall.min.x, wall.min.y, wall.min.z),
                    Vec3::new(wall.max.x, wall.min.y, wall.min.z),
                    Vec3::new(wall.max.x, wall.max.y, wall.min.z),
                    Vec3::new(wall.min.x, wall.max.y, wall.min.z),
                ],
                [
                    Vec3::new(wall.min.x, wall.min.y, wall.min.z),
                    Vec3::new(wall.min.x, wall.min.y, wall.max.z),
                    Vec3::new(wall.min.x, wall.max.y, wall.max.z),
                    Vec3::new(wall.min.x, wall.max.y, wall.min.z),
                ],
                [
                    Vec3::new(wall.max.x, wall.min.y, wall.min.z),
                    Vec3::new(wall.max.x, wall.min.y, wall.max.z),
                    Vec3::new(wall.max.x, wall.max.y, wall.max.z),
                    Vec3::new(wall.max.x, wall.max.y, wall.min.z),
                ],
            ];

            for quad in &faces {
                Self::stamp_convex_quad(&mut tiles, view, view_proj, z_near, quad);
            }
        }

        Self {
            view,
            view_proj,
            z_near,
            tiles,
        }
    }

    fn stamp_convex_quad(
        tiles: &mut [f32],
        view: Mat4,
        view_proj: Mat4,
        z_near: f32,
        quad: &[Vec3; 4],
    ) {
        let mut screen_pts = [Vec2::ZERO; 4];
        let mut z_max = 0.0_f32;
        for (k, &p) in quad.iter().enumerate() {
            let cv = view.transform_point3(p);
            if -cv.z <= z_near {
                return;
            }
            let clip = view_proj * Vec4::new(p.x, p.y, p.z, 1.0);
            if clip.w <= 1e-5 {
                return;
            }
            let ndc = clip.truncate() / clip.w;
            screen_pts[k] = Vec2::new(
                (0.5 * ndc.x + 0.5) * (Self::W as f32),
                (0.5 - 0.5 * ndc.y) * (Self::H as f32),
            );
            z_max = z_max.max(ndc.z.clamp(0.0, 1.0));
        }

        let area2 = (screen_pts[1] - screen_pts[0]).perp_dot(screen_pts[2] - screen_pts[0]);
        if area2.abs() < 1.0 {
            return;
        }
        let sign = area2.signum();

        let min_x = screen_pts
            .iter()
            .map(|p| p.x)
            .fold(f32::INFINITY, f32::min)
            .floor()
            .max(0.0) as usize;
        let max_x = (screen_pts
            .iter()
            .map(|p| p.x)
            .fold(f32::NEG_INFINITY, f32::max)
            .ceil() as isize)
            .clamp(0, Self::W as isize - 1) as usize;
        let min_y = screen_pts
            .iter()
            .map(|p| p.y)
            .fold(f32::INFINITY, f32::min)
            .floor()
            .max(0.0) as usize;
        let max_y = (screen_pts
            .iter()
            .map(|p| p.y)
            .fold(f32::NEG_INFINITY, f32::max)
            .ceil() as isize)
            .clamp(0, Self::H as isize - 1) as usize;

        for ty in min_y..=max_y {
            for tx in min_x..=max_x {
                let tile_corners = [
                    Vec2::new(tx as f32, ty as f32),
                    Vec2::new(tx as f32 + 1.0, ty as f32),
                    Vec2::new(tx as f32 + 1.0, ty as f32 + 1.0),
                    Vec2::new(tx as f32, ty as f32 + 1.0),
                ];
                let all_inside = tile_corners.iter().all(|&tc| {
                    (0..4).all(|e| {
                        let a = screen_pts[e];
                        let b = screen_pts[(e + 1) % 4];
                        (b - a).perp_dot(tc - a) * sign >= -1e-3
                    })
                });
                if all_inside {
                    let slot = &mut tiles[ty * Self::W + tx];
                    if z_max < *slot {
                        *slot = z_max;
                    }
                }
            }
        }
    }

    pub(super) fn is_aabb_occluded(&self, aabb: &Aabb, require_inside_screen: bool) -> bool {
        let mut u_min = f32::INFINITY;
        let mut u_max = f32::NEG_INFINITY;
        let mut v_min = f32::INFINITY;
        let mut v_max = f32::NEG_INFINITY;
        let mut z_min = 1.0_f32;

        for c in 0..8 {
            let corner = Vec3::new(
                if (c & 1) != 0 { aabb.max.x } else { aabb.min.x },
                if (c & 2) != 0 { aabb.max.y } else { aabb.min.y },
                if (c & 4) != 0 { aabb.max.z } else { aabb.min.z },
            );
            let cv = self.view.transform_point3(corner);
            if -cv.z <= self.z_near {
                return false;
            }
            let clip = self.view_proj * Vec4::new(corner.x, corner.y, corner.z, 1.0);
            if clip.w <= 1e-5 {
                return false;
            }
            let ndc = clip.truncate() / clip.w;
            let u = 0.5 * ndc.x + 0.5;
            let v = 0.5 - 0.5 * ndc.y;
            u_min = u_min.min(u);
            u_max = u_max.max(u);
            v_min = v_min.min(v);
            v_max = v_max.max(v);
            z_min = z_min.min(ndc.z);
        }

        if z_min <= 0.0 {
            return false;
        }
        if require_inside_screen {
            if u_min < 0.0 || u_max > 1.0 || v_min < 0.0 || v_max > 1.0 {
                return false;
            }
        } else if u_max < 0.0 || u_min > 1.0 || v_max < 0.0 || v_min > 1.0 {
            return true;
        }

        let x0 = (u_min.clamp(0.0, 1.0) * (Self::W as f32)).floor() as usize;
        let x1 = ((u_max.clamp(0.0, 1.0) * (Self::W as f32)).ceil() as usize)
            .min(Self::W - 1)
            .max(x0);
        let y0 = (v_min.clamp(0.0, 1.0) * (Self::H as f32)).floor() as usize;
        let y1 = ((v_max.clamp(0.0, 1.0) * (Self::H as f32)).ceil() as usize)
            .min(Self::H - 1)
            .max(y0);

        let mut max_depth = 0.0_f32;
        for ty in y0..=y1 {
            let row = ty * Self::W;
            for tx in x0..=x1 {
                max_depth = max_depth.max(self.tiles[row + tx]);
            }
        }
        (z_min - 2e-5) > max_depth
    }
}

pub(super) fn format_thousands(n: u32) -> String {
    if n >= 1_000 {
        format!("{},{:03}", n / 1_000, n % 1_000)
    } else {
        n.to_string()
    }
}
