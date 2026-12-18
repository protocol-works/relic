//! Camera view-frustum culling ([`Frustum`], [`FrustumPlane`]) for wgpu / WebGPU `0..=1`
//! clip-space depth and allocation-free [`Aabb`] transform helpers ([`transform_aabb`],
//! [`bounding_sphere_of_aabb`]).

use glam::{BVec4A, Mat4, Vec3, Vec4};
use pulp::{Arch, Simd, WithSimd};

use crate::camera::Camera;
use crate::raycast::Aabb;

/// One inward-facing half-space plane `normal · p + d >= 0` of a [`Frustum`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrustumPlane {
    /// Inward-pointing unit plane normal.
    pub normal: Vec3,
    /// Signed plane offset (`normal · p + d == 0` on the plane).
    pub d: f32,
}

impl FrustumPlane {
    /// Creates a frustum plane directly from `(normal, d)`.
    #[inline]
    pub const fn new(normal: Vec3, d: f32) -> Self {
        Self { normal, d }
    }

    /// Normalizes raw homogeneous plane coefficients `(a, b, c, d)` so `normal` has unit length.
    #[inline]
    pub fn from_vec4_normalized(coeffs: Vec4) -> Self {
        let normal = coeffs.truncate();
        let len = normal.length();
        if len > 1e-12 {
            let inv = 1.0 / len;
            Self {
                normal: normal * inv,
                d: coeffs.w * inv,
            }
        } else {
            Self {
                normal: Vec3::ZERO,
                d: coeffs.w,
            }
        }
    }

    /// Signed Euclidean distance from `p` to this plane (`>= 0.0` inside the frustum half-space).
    #[inline]
    pub fn signed_distance(&self, p: Vec3) -> f32 {
        self.normal.dot(p) + self.d
    }
}

/// Six-plane camera view frustum (`[Left, Right, Bottom, Top, Near, Far]`) with inward-pointing
/// unit normals extracted for wgpu / WebGPU `0..=1` clip-space depth (`0 <= z_clip <= w_clip`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frustum {
    /// Frustum half-space planes in `[Left, Right, Bottom, Top, Near, Far]` order.
    pub planes: [FrustumPlane; 6],
}

impl Frustum {
    /// Index of the left frustum plane (`x_clip >= -w_clip`).
    pub const LEFT: usize = 0;
    /// Index of the right frustum plane (`x_clip <= w_clip`).
    pub const RIGHT: usize = 1;
    /// Index of the bottom frustum plane (`y_clip >= -w_clip`).
    pub const BOTTOM: usize = 2;
    /// Index of the top frustum plane (`y_clip <= w_clip`).
    pub const TOP: usize = 3;
    /// Index of the near frustum plane (`z_clip >= 0` in wgpu `0..=1` depth).
    pub const NEAR: usize = 4;
    /// Index of the far frustum plane (`z_clip <= w_clip`).
    pub const FAR: usize = 5;

    /// Extracts the 6 normalized inward-pointing frustum planes from a `world → clip` matrix using
    /// Gribb–Hartmann extraction for wgpu / WebGPU `0..=1` clip-space depth.
    #[inline]
    pub fn from_view_proj(view_proj: Mat4) -> Self {
        let row0 = view_proj.row(0);
        let row1 = view_proj.row(1);
        let row2 = view_proj.row(2);
        let row3 = view_proj.row(3);
        Self {
            planes: [
                FrustumPlane::from_vec4_normalized(row3 + row0),
                FrustumPlane::from_vec4_normalized(row3 - row0),
                FrustumPlane::from_vec4_normalized(row3 + row1),
                FrustumPlane::from_vec4_normalized(row3 - row1),
                FrustumPlane::from_vec4_normalized(row2),
                FrustumPlane::from_vec4_normalized(row3 - row2),
            ],
        }
    }

    /// Extracts the world-space view frustum of `camera`. A [`Camera::clip_plane`] is ignored,
    /// so the frustum stays the full, conservative one.
    #[inline]
    pub fn from_camera(camera: &Camera) -> Self {
        Self::from_view_proj(camera.unclipped_view_proj())
    }

    /// Returns a copy of this frustum with the near plane disabled, testing only the 4 side planes
    /// (`LEFT`, `RIGHT`, `BOTTOM`, `TOP`) and the `FAR` plane.
    ///
    /// Used for directional and CSM shadow-map frusta so casters upstream of the cascade near plane
    /// still cast shadows into the view.
    #[inline]
    #[must_use]
    pub const fn without_near_plane(mut self) -> Self {
        self.planes[Self::NEAR] = FrustumPlane::new(Vec3::ZERO, 1.0);
        self
    }

    /// Returns `true` when `p` lies inside or on the boundary of all 6 frustum planes.
    #[inline]
    pub fn contains_point(&self, p: Vec3) -> bool {
        self.planes
            .iter()
            .all(|plane| plane.signed_distance(p) >= 0.0)
    }

    /// Conservative sphere–frustum test; returns `false` only when the sphere of `radius` around
    /// `center` lies completely outside at least one frustum plane.
    #[inline]
    pub fn intersects_sphere(&self, center: Vec3, radius: f32) -> bool {
        let r = radius.max(0.0);
        self.planes
            .iter()
            .all(|plane| plane.signed_distance(center) >= -r)
    }

    /// Conservative 4-wide SoA sphere–frustum test returning a 4-bit visibility mask (bit `i` is
    /// set when sphere `i` intersects the frustum).
    ///
    /// Evaluates all 6 frustum planes against 4 spheres simultaneously using 4-wide `Vec4`
    /// arithmetic and matches [`Self::intersects_sphere`] across finite, tangent, straddling,
    /// negative-radius, and `NaN` inputs.
    #[inline]
    pub fn intersects_spheres_x4_mask(&self, cx: Vec4, cy: Vec4, cz: Vec4, r: Vec4) -> u8 {
        let neg_r = -Vec4::select(r.cmpgt(Vec4::ZERO), r, Vec4::ZERO);
        let mut inside = BVec4A::TRUE;
        for plane in &self.planes {
            let dist = Vec4::splat(plane.normal.x) * cx
                + Vec4::splat(plane.normal.y) * cy
                + Vec4::splat(plane.normal.z) * cz
                + Vec4::splat(plane.d);
            inside &= dist.cmpge(neg_r);
        }
        inside.bitmask() as u8
    }

    /// Conservative 4-wide SoA sphere–frustum test evaluating 4 spheres simultaneously.
    ///
    /// Matches [`Self::intersects_sphere`] for every lane `0..4`.
    #[inline]
    pub fn intersects_spheres_x4(&self, cx: Vec4, cy: Vec4, cz: Vec4, r: Vec4) -> [bool; 4] {
        let mask = self.intersects_spheres_x4_mask(cx, cy, cz, r);
        [
            (mask & 1) != 0,
            (mask & 2) != 0,
            (mask & 4) != 0,
            (mask & 8) != 0,
        ]
    }

    /// Conservative variable-width SIMD sphere–frustum batch test using runtime-dispatched
    /// [`pulp::Arch`] (8-wide AVX2 / 16-wide AVX-512 on `x86_64`, 4-wide NEON on `aarch64`,
    /// 4-wide SIMD on `wasm32`, scalar fallback otherwise).
    ///
    /// Tests `n = cx.len().min(cy.len()).min(cz.len()).min(r.len()).min(out_visible.len())`
    /// spheres against all 6 frustum planes and writes visibility flags into `out_visible[..n]`.
    pub fn intersects_spheres_batch(
        &self,
        cx: &[f32],
        cy: &[f32],
        cz: &[f32],
        r: &[f32],
        out_visible: &mut [bool],
    ) {
        struct SpheresBatch<'a> {
            frustum: &'a Frustum,
            cx: &'a [f32],
            cy: &'a [f32],
            cz: &'a [f32],
            r: &'a [f32],
            out_visible: &'a mut [bool],
        }

        impl WithSimd for SpheresBatch<'_> {
            type Output = ();

            #[inline(always)]
            fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
                let n = self
                    .cx
                    .len()
                    .min(self.cy.len())
                    .min(self.cz.len())
                    .min(self.r.len())
                    .min(self.out_visible.len());
                if n == 0 {
                    return;
                }

                let (cx_v, cx_rem) = S::as_simd_f32s(&self.cx[..n]);
                let (cy_v, cy_rem) = S::as_simd_f32s(&self.cy[..n]);
                let (cz_v, cz_rem) = S::as_simd_f32s(&self.cz[..n]);
                let (r_v, r_rem) = S::as_simd_f32s(&self.r[..n]);
                let lane_width = core::mem::size_of::<S::f32s>() / core::mem::size_of::<f32>();

                let planes = self.frustum.planes.map(|p| {
                    (
                        simd.splat_f32s(p.normal.x),
                        simd.splat_f32s(p.normal.y),
                        simd.splat_f32s(p.normal.z),
                        simd.splat_f32s(p.d),
                    )
                });
                let zero = simd.splat_f32s(0.0);
                let one_u32 = simd.splat_u32s(1);
                let zero_u32 = simd.splat_u32s(0);
                let mut vis_buf = [0_u32; 16];

                for i in 0..cx_v.len() {
                    let x = cx_v[i];
                    let y = cy_v[i];
                    let z = cz_v[i];
                    let rad = r_v[i];
                    let r_clamped = simd.select_f32s(simd.greater_than_f32s(rad, zero), rad, zero);
                    let neg_r = simd.neg_f32s(r_clamped);

                    let (nx0, ny0, nz0, d0) = planes[0];
                    let dist0 = simd.mul_add_f32s(
                        nz0,
                        z,
                        simd.mul_add_f32s(ny0, y, simd.mul_add_f32s(nx0, x, d0)),
                    );
                    let mut inside = simd.greater_than_or_equal_f32s(dist0, neg_r);

                    for &(nx, ny, nz, d) in &planes[1..] {
                        let dist = simd.mul_add_f32s(
                            nz,
                            z,
                            simd.mul_add_f32s(ny, y, simd.mul_add_f32s(nx, x, d)),
                        );
                        inside =
                            simd.and_m32s(inside, simd.greater_than_or_equal_f32s(dist, neg_r));
                    }

                    let vis_u32 = simd.select_u32s(inside, one_u32, zero_u32);
                    let (buf_v, _) = S::as_mut_simd_u32s(&mut vis_buf[..lane_width]);
                    buf_v[0] = vis_u32;

                    let base = i * lane_width;
                    let dst = &mut self.out_visible[base..base + lane_width];
                    for lane in 0..lane_width {
                        dst[lane] = vis_buf[lane] != 0;
                    }
                }

                let tail_base = cx_v.len() * lane_width;
                for k in 0..cx_rem.len() {
                    self.out_visible[tail_base + k] = self
                        .frustum
                        .intersects_sphere(Vec3::new(cx_rem[k], cy_rem[k], cz_rem[k]), r_rem[k]);
                }
            }
        }

        Arch::new().dispatch(SpheresBatch {
            frustum: self,
            cx,
            cy,
            cz,
            r,
            out_visible,
        });
    }

    /// Conservative 4-wide SoA world-space [`Aabb`]–frustum test returning a 4-bit visibility mask
    /// (bit `i` is set when AABB `i` intersects the frustum).
    #[inline]
    pub fn intersects_aabbs_x4_mask(
        &self,
        min_x: Vec4,
        min_y: Vec4,
        min_z: Vec4,
        max_x: Vec4,
        max_y: Vec4,
        max_z: Vec4,
    ) -> u8 {
        let half = Vec4::splat(0.5);
        let cx = (min_x + max_x) * half;
        let cy = (min_y + max_y) * half;
        let cz = (min_z + max_z) * half;
        let hx = (max_x - min_x).abs() * half;
        let hy = (max_y - min_y).abs() * half;
        let hz = (max_z - min_z).abs() * half;
        let mut inside = BVec4A::TRUE;
        for plane in &self.planes {
            let nx = Vec4::splat(plane.normal.x);
            let ny = Vec4::splat(plane.normal.y);
            let nz = Vec4::splat(plane.normal.z);
            let r = hx * nx.abs() + hy * ny.abs() + hz * nz.abs();
            let dist = nx * cx + ny * cy + nz * cz + Vec4::splat(plane.d);
            inside &= dist.cmpge(-r);
        }
        inside.bitmask() as u8
    }

    /// Conservative 4-wide SoA world-space [`Aabb`]–frustum test evaluating 4 AABBs
    /// simultaneously.
    #[inline]
    pub fn intersects_aabbs_x4(
        &self,
        min_x: Vec4,
        min_y: Vec4,
        min_z: Vec4,
        max_x: Vec4,
        max_y: Vec4,
        max_z: Vec4,
    ) -> [bool; 4] {
        let mask = self.intersects_aabbs_x4_mask(min_x, min_y, min_z, max_x, max_y, max_z);
        [
            (mask & 1) != 0,
            (mask & 2) != 0,
            (mask & 4) != 0,
            (mask & 8) != 0,
        ]
    }

    /// Conservative variable-width SIMD world-space [`Aabb`]–frustum batch test using
    /// runtime-dispatched [`pulp::Arch`] (8-wide AVX2 / 16-wide AVX-512 on `x86_64`, 4-wide NEON
    /// on `aarch64`, 4-wide SIMD on `wasm32`, scalar fallback otherwise).
    ///
    /// Takes Structure-of-Arrays box `centers` `(cx, cy, cz)` and non-negative `half_extents`
    /// `(hx, hy, hz)`, tests `n` boxes against all 6 frustum planes, and writes visibility flags
    /// into `out_visible[..n]`.
    pub fn intersects_aabbs_batch(
        &self,
        centers: (&[f32], &[f32], &[f32]),
        half_extents: (&[f32], &[f32], &[f32]),
        out_visible: &mut [bool],
    ) {
        struct AabbsBatch<'a> {
            frustum: &'a Frustum,
            cx: &'a [f32],
            cy: &'a [f32],
            cz: &'a [f32],
            hx: &'a [f32],
            hy: &'a [f32],
            hz: &'a [f32],
            out_visible: &'a mut [bool],
        }

        impl WithSimd for AabbsBatch<'_> {
            type Output = ();

            #[inline(always)]
            fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
                let n = self
                    .cx
                    .len()
                    .min(self.cy.len())
                    .min(self.cz.len())
                    .min(self.hx.len())
                    .min(self.hy.len())
                    .min(self.hz.len())
                    .min(self.out_visible.len());
                if n == 0 {
                    return;
                }

                let (cx_v, cx_rem) = S::as_simd_f32s(&self.cx[..n]);
                let (cy_v, cy_rem) = S::as_simd_f32s(&self.cy[..n]);
                let (cz_v, cz_rem) = S::as_simd_f32s(&self.cz[..n]);
                let (hx_v, hx_rem) = S::as_simd_f32s(&self.hx[..n]);
                let (hy_v, hy_rem) = S::as_simd_f32s(&self.hy[..n]);
                let (hz_v, hz_rem) = S::as_simd_f32s(&self.hz[..n]);
                let lane_width = core::mem::size_of::<S::f32s>() / core::mem::size_of::<f32>();

                let planes = self.frustum.planes.map(|p| {
                    (
                        simd.splat_f32s(p.normal.x),
                        simd.splat_f32s(p.normal.y),
                        simd.splat_f32s(p.normal.z),
                        simd.splat_f32s(p.normal.x.abs()),
                        simd.splat_f32s(p.normal.y.abs()),
                        simd.splat_f32s(p.normal.z.abs()),
                        simd.splat_f32s(p.d),
                    )
                });
                let one_u32 = simd.splat_u32s(1);
                let zero_u32 = simd.splat_u32s(0);
                let mut vis_buf = [0_u32; 16];

                for i in 0..cx_v.len() {
                    let x = cx_v[i];
                    let y = cy_v[i];
                    let z = cz_v[i];
                    let ex = simd.abs_f32s(hx_v[i]);
                    let ey = simd.abs_f32s(hy_v[i]);
                    let ez = simd.abs_f32s(hz_v[i]);

                    let (nx0, ny0, nz0, anx0, any0, anz0, d0) = planes[0];
                    let r0 = simd.mul_add_f32s(
                        ez,
                        anz0,
                        simd.mul_add_f32s(ey, any0, simd.mul_f32s(ex, anx0)),
                    );
                    let dist0 = simd.mul_add_f32s(
                        nz0,
                        z,
                        simd.mul_add_f32s(ny0, y, simd.mul_add_f32s(nx0, x, d0)),
                    );
                    let mut inside = simd.greater_than_or_equal_f32s(dist0, simd.neg_f32s(r0));

                    for &(nx, ny, nz, anx, any, anz, d) in &planes[1..] {
                        let r = simd.mul_add_f32s(
                            ez,
                            anz,
                            simd.mul_add_f32s(ey, any, simd.mul_f32s(ex, anx)),
                        );
                        let dist = simd.mul_add_f32s(
                            nz,
                            z,
                            simd.mul_add_f32s(ny, y, simd.mul_add_f32s(nx, x, d)),
                        );
                        inside = simd.and_m32s(
                            inside,
                            simd.greater_than_or_equal_f32s(dist, simd.neg_f32s(r)),
                        );
                    }

                    let vis_u32 = simd.select_u32s(inside, one_u32, zero_u32);
                    let (buf_v, _) = S::as_mut_simd_u32s(&mut vis_buf[..lane_width]);
                    buf_v[0] = vis_u32;

                    let base = i * lane_width;
                    let dst = &mut self.out_visible[base..base + lane_width];
                    for lane in 0..lane_width {
                        dst[lane] = vis_buf[lane] != 0;
                    }
                }

                let tail_base = cx_v.len() * lane_width;
                for k in 0..cx_rem.len() {
                    let c = Vec3::new(cx_rem[k], cy_rem[k], cz_rem[k]);
                    let h = Vec3::new(hx_rem[k].abs(), hy_rem[k].abs(), hz_rem[k].abs());
                    let aabb = Aabb::new(c - h, c + h);
                    self.out_visible[tail_base + k] = self.frustum.intersects_aabb(&aabb);
                }
            }
        }

        Arch::new().dispatch(AabbsBatch {
            frustum: self,
            cx: centers.0,
            cy: centers.1,
            cz: centers.2,
            hx: half_extents.0,
            hy: half_extents.1,
            hz: half_extents.2,
            out_visible,
        });
    }

    /// Conservative `O(1)` world-space [`Aabb`]–frustum test using the branchless center/half-extent
    /// projection against each of the 6 inward frustum planes.
    #[inline]
    pub fn intersects_aabb(&self, aabb: &Aabb) -> bool {
        let center = (aabb.min + aabb.max) * 0.5;
        let half = (aabb.max - aabb.min).abs() * 0.5;
        for plane in &self.planes {
            let n = plane.normal;
            let r = half.dot(n.abs());
            if n.dot(center) + plane.d < -r {
                return false;
            }
        }
        true
    }

    /// Conservative `O(1)` frustum test for a local-space [`Aabb`] transformed into world space by `world`.
    #[inline]
    pub fn intersects_local_aabb(&self, local: Aabb, world: Mat4) -> bool {
        self.intersects_aabb(&transform_aabb(local, world))
    }
}

/// Zero-allocation exact affine transformation of a local-space [`Aabb`] into a tight world-space
/// [`Aabb`] under `world` (`world_center ± Σ |M_ij| · half_j`).
#[inline]
pub fn transform_aabb(local: Aabb, world: Mat4) -> Aabb {
    let center = local.center();
    let half = (local.max - local.min).abs() * 0.5;
    let world_center = world.transform_point3(center);
    let col0 = world.x_axis.truncate().abs();
    let col1 = world.y_axis.truncate().abs();
    let col2 = world.z_axis.truncate().abs();
    let world_half = col0 * half.x + col1 * half.y + col2 * half.z;
    Aabb {
        min: world_center - world_half,
        max: world_center + world_half,
    }
}

/// Returns `(center, radius)` of the tightest bounding sphere enclosing `aabb`.
#[inline]
pub fn bounding_sphere_of_aabb(aabb: Aabb) -> (Vec3, f32) {
    let center = aabb.center();
    let radius = (aabb.max - aabb.min).abs().length() * 0.5;
    (center, radius)
}

#[cfg(test)]
mod tests {
    use glam::Quat;

    use super::*;
    use crate::camera::{OrthographicCamera, PerspectiveCamera};

    #[test]
    fn perspective_frustum_respects_zero_to_one_near_far_and_side_planes() {
        let near = 0.5_f32;
        let far = 50.0_f32;
        let fov_y = std::f32::consts::FRAC_PI_2; // 90 deg -> half-angle 45 deg, tan = 1.0
        let aspect = 1.5_f32;
        let cam = PerspectiveCamera::new(fov_y, aspect, near, far)
            .look_at(Vec3::ZERO, Vec3::NEG_Z)
            .into_camera();
        let frustum = Frustum::from_camera(&cam);

        for plane in &frustum.planes {
            assert!((plane.normal.length() - 1.0).abs() < 1e-5);
        }

        // Just inside [near + eps, far - eps] along -Z: visible.
        assert!(frustum.contains_point(Vec3::new(0.0, 0.0, -(near + 1e-3))));
        assert!(frustum.contains_point(Vec3::new(0.0, 0.0, -(far - 1e-2))));
        assert!(frustum.intersects_aabb(&Aabb::from_center_half(
            Vec3::new(0.0, 0.0, -(near + 0.02)),
            Vec3::splat(0.05),
        )));

        // CRITICAL 0..=1 depth check: at near - eps (in front of eye, z = -0.4 < 0, but closer than near = 0.5),
        // point & small box/sphere MUST be culled! (An erroneous OpenGL row3 + row2 near plane would keep z_ndc in -1..0!)
        let before_near = Vec3::new(0.0, 0.0, -(near - 0.08));
        assert!(!frustum.contains_point(before_near));
        assert!(!frustum.intersects_sphere(before_near, 0.05));
        assert!(!frustum.intersects_aabb(&Aabb::from_center_half(before_near, Vec3::splat(0.05))));

        // Behind camera eye (+Z) and beyond far (-far - eps): culled.
        assert!(!frustum.contains_point(Vec3::new(0.0, 0.0, 0.2)));
        assert!(!frustum.intersects_sphere(Vec3::new(0.0, 0.0, 2.0), 0.5));
        let beyond_far = Vec3::new(0.0, 0.0, -(far + 0.5));
        assert!(!frustum.contains_point(beyond_far));
        assert!(!frustum.intersects_aabb(&Aabb::from_center_half(beyond_far, Vec3::splat(0.2))));

        // At z = -10 with fov_y = 90 deg and aspect = 1.5: visible half-height = 10.0, half-width = 15.0.
        // Grazing boxes intersecting left/right/top/bottom boundaries MUST NOT be falsely culled.
        assert!(frustum.intersects_aabb(&Aabb::from_center_half(
            Vec3::new(-15.1, 0.0, -10.0),
            Vec3::splat(0.25),
        )));
        assert!(frustum.intersects_aabb(&Aabb::from_center_half(
            Vec3::new(15.1, 0.0, -10.0),
            Vec3::splat(0.25),
        )));
        assert!(frustum.intersects_aabb(&Aabb::from_center_half(
            Vec3::new(0.0, -10.1, -10.0),
            Vec3::splat(0.25),
        )));
        assert!(frustum.intersects_aabb(&Aabb::from_center_half(
            Vec3::new(0.0, 10.1, -10.0),
            Vec3::splat(0.25),
        )));

        // Completely outside left, right, bottom, and top planes: culled.
        assert!(!frustum.intersects_aabb(&Aabb::from_center_half(
            Vec3::new(-16.5, 0.0, -10.0),
            Vec3::splat(0.4),
        )));
        assert!(!frustum.intersects_aabb(&Aabb::from_center_half(
            Vec3::new(16.5, 0.0, -10.0),
            Vec3::splat(0.4),
        )));
        assert!(!frustum.intersects_aabb(&Aabb::from_center_half(
            Vec3::new(0.0, -11.5, -10.0),
            Vec3::splat(0.4),
        )));
        assert!(!frustum.intersects_aabb(&Aabb::from_center_half(
            Vec3::new(0.0, 11.5, -10.0),
            Vec3::splat(0.4),
        )));
    }

    #[test]
    fn orthographic_and_rotated_camera_frustum_culls_accurately() {
        let near = 1.0_f32;
        let far = 25.0_f32;
        let half_h = 4.0_f32;
        let aspect = 2.0_f32; // half_w = 8.0
        // Position camera at (10, 3, 0) looking down +X!
        let eye = Vec3::new(10.0, 3.0, 0.0);
        let cam = OrthographicCamera::new(half_h, aspect, near, far)
            .look_at(eye, eye + Vec3::X)
            .into_camera();
        let frustum = Frustum::from_camera(&cam);

        // Forward is +X, up is +Y, right is +Z.
        // Just inside near (x = 11.01) and far (x = 34.99): visible.
        assert!(frustum.contains_point(Vec3::new(10.0 + near + 1e-3, 3.0, 0.0)));
        assert!(frustum.contains_point(Vec3::new(10.0 + far - 1e-3, 3.0, 0.0)));

        // Grazing top (y = 7.0) and right (z = 8.0) planes: NOT culled.
        assert!(frustum.intersects_sphere(Vec3::new(18.0, 7.2, 0.0), 0.25));
        assert!(frustum.intersects_aabb(&Aabb::from_center_half(
            Vec3::new(18.0, 3.0, 8.2),
            Vec3::splat(0.25),
        )));

        // At near - eps (x = 10.7, in front of eye at 10.0 but < 10.0 + near): culled!
        assert!(!frustum.contains_point(Vec3::new(10.7, 3.0, 0.0)));
        assert!(!frustum.intersects_aabb(&Aabb::from_center_half(
            Vec3::new(10.7, 3.0, 0.0),
            Vec3::splat(0.2),
        )));

        // Behind camera (x = 9.0), beyond far (x = 35.6), and outside side planes: culled!
        assert!(!frustum.contains_point(Vec3::new(9.0, 3.0, 0.0)));
        assert!(!frustum.intersects_sphere(Vec3::new(35.6, 3.0, 0.0), 0.4));
        assert!(!frustum.intersects_sphere(Vec3::new(18.0, 7.6, 0.0), 0.4));
        assert!(!frustum.intersects_sphere(Vec3::new(18.0, 3.0, -8.6), 0.4));
    }

    #[test]
    fn transform_aabb_and_bounding_sphere_match_transformed_corners() {
        let local = Aabb::new(Vec3::new(-1.5, -0.25, 0.5), Vec3::new(2.0, 3.0, 2.5));
        let world = Mat4::from_scale_rotation_translation(
            Vec3::new(2.0, -0.75, 1.5),
            Quat::from_euler(glam::EulerRot::YXZ, 0.7, -0.4, 1.1),
            Vec3::new(-4.0, 6.0, 3.5),
        );
        let fast = transform_aabb(local, world);

        let xs = [local.min.x, local.max.x];
        let ys = [local.min.y, local.max.y];
        let zs = [local.min.z, local.max.z];
        let mut exact_min = Vec3::splat(f32::INFINITY);
        let mut exact_max = Vec3::splat(f32::NEG_INFINITY);
        for x in xs {
            for y in ys {
                for z in zs {
                    let wp = world.transform_point3(Vec3::new(x, y, z));
                    exact_min = exact_min.min(wp);
                    exact_max = exact_max.max(wp);
                }
            }
        }
        assert!(fast.min.distance(exact_min) < 1e-5);
        assert!(fast.max.distance(exact_max) < 1e-5);

        let (center, radius) = bounding_sphere_of_aabb(fast);
        assert!(center.distance(fast.center()) < 1e-6);
        for x in [fast.min.x, fast.max.x] {
            for y in [fast.min.y, fast.max.y] {
                for z in [fast.min.z, fast.max.z] {
                    assert!((Vec3::new(x, y, z).distance(center) - radius).abs() < 1e-4);
                }
            }
        }

        // Verify intersects_local_aabb agrees with transformed world AABB culling.
        let cam = PerspectiveCamera::new(0.9, 1.3, 0.1, 100.0)
            .look_at(Vec3::new(-4.0, 6.0, 15.0), Vec3::new(-4.0, 6.0, 3.5))
            .into_camera();
        let frustum = Frustum::from_camera(&cam);
        assert!(frustum.intersects_local_aabb(local, world));
        let offscreen_world = Mat4::from_translation(Vec3::new(200.0, 0.0, 0.0)) * world;
        assert!(!frustum.intersects_local_aabb(local, offscreen_world));
    }

    #[test]
    fn a_clip_plane_does_not_change_what_a_camera_culls() {
        let camera = crate::camera::PerspectiveCamera::new(0.8, 1.5, 0.1, 80.0)
            .look_at(
                glam::Vec3::new(1.0, 2.0, 5.0),
                glam::Vec3::new(0.0, 0.5, 0.0),
            )
            .into_camera();
        let mirrored =
            crate::offscreen::mirror_camera(&camera, glam::Vec3::ZERO, glam::Vec3::Y, 0.0)
                .expect("camera above the mirror");
        assert!(mirrored.clip_plane.is_some());
        assert_ne!(mirrored.proj_matrix(), mirrored.unclipped_proj_matrix());
        assert_eq!(
            Frustum::from_camera(&mirrored),
            Frustum::from_camera(&mirrored.with_clip_plane(None)),
        );
    }

    #[test]
    fn without_near_plane_keeps_behind_near_and_culls_sides_and_far() {
        let ortho_cam = crate::camera::Camera::orthographic(
            Vec3::new(0.0, 0.0, 5.0),
            Vec3::ZERO,
            Vec3::Y,
            10.0,
            1.0,
            2.0,
            20.0,
        );
        let full = Frustum::from_camera(&ortho_cam);
        let open_near = full.without_near_plane();

        // Upstream behind the orthographic near plane (eye at z=5 looking toward -Z, near=2 => z=3).
        let behind_near = Aabb::from_center_half(Vec3::new(0.0, 0.0, 50.0), Vec3::splat(0.5));
        assert!(!full.intersects_aabb(&behind_near));
        assert!(open_near.intersects_aabb(&behind_near));

        // Still culls outside the 4 side planes and beyond the far plane (z < -15).
        let outside_side = Aabb::from_center_half(Vec3::new(100.0, 0.0, 0.0), Vec3::splat(0.5));
        let beyond_far = Aabb::from_center_half(Vec3::new(0.0, 0.0, -30.0), Vec3::splat(0.5));
        assert!(!open_near.intersects_aabb(&outside_side));
        assert!(!open_near.intersects_aabb(&beyond_far));
    }

    #[test]
    fn intersects_spheres_x4_matches_scalar_across_edge_cases() {
        let persp = PerspectiveCamera::new(std::f32::consts::FRAC_PI_2, 1.5, 0.5, 50.0)
            .look_at(Vec3::new(1.0, 2.0, 3.0), Vec3::new(-2.0, 0.5, -10.0))
            .into_camera();
        let ortho = OrthographicCamera::new(4.0, 2.0, 1.0, 25.0)
            .look_at(Vec3::new(10.0, 3.0, 0.0), Vec3::new(11.0, 3.0, 0.0))
            .into_camera();
        let frustums = [
            Frustum::from_camera(&persp),
            Frustum::from_camera(&persp).without_near_plane(),
            Frustum::from_camera(&ortho),
        ];

        // Construct edge-case spheres: deep inside, outside each plane, exact tangent, straddling,
        // zero radius, negative radius, NaN center, NaN radius, and pseudo-random sweep.
        for frustum in &frustums {
            let mut cases: Vec<(Vec3, f32)> = vec![
                // Inside / outside
                (Vec3::new(0.0, 0.0, -5.0), 0.5),
                (Vec3::new(15.0, 3.0, 0.0), 0.5),
                (Vec3::new(1000.0, 0.0, 0.0), 1.0),
                (Vec3::new(0.0, 0.0, 100.0), 0.25),
                // Zero and negative radii
                (Vec3::new(-1.0, 1.0, -5.0), 0.0),
                (Vec3::new(15.0, 3.0, 0.0), -2.0),
                // NaN safety
                (Vec3::new(f32::NAN, 0.0, -5.0), 1.0),
                (Vec3::new(0.0, f32::NAN, -5.0), 1.0),
                (Vec3::new(0.0, 0.0, f32::NAN), 1.0),
                (Vec3::new(0.0, 0.0, -5.0), f32::NAN),
                (Vec3::new(15.0, 3.0, 0.0), f32::NAN),
                (Vec3::NAN, f32::NAN),
            ];
            // Exact tangent and straddling against every plane of this frustum.
            for plane in &frustum.planes {
                let on_plane = -plane.normal * plane.d;
                cases.push((on_plane, 0.0));
                cases.push((on_plane - plane.normal * 0.5, 0.5));
                cases.push((on_plane - plane.normal * 0.501, 0.5));
                cases.push((on_plane - plane.normal * 0.499, 0.5));
            }
            // Deterministic pseudo-random cloud covering all octants and radii.
            for i in 0..128_u32 {
                let f = i as f32;
                let c = Vec3::new(
                    ((f * 13.37).sin()) * 35.0,
                    ((f * 7.19).cos()) * 25.0,
                    ((f * 3.73).sin()) * 60.0 - 10.0,
                );
                let r = ((i % 9) as f32 - 1.0) * 0.6;
                cases.push((c, r));
            }

            for chunk in cases.chunks(4) {
                let mut cx = [0.0_f32; 4];
                let mut cy = [0.0_f32; 4];
                let mut cz = [0.0_f32; 4];
                let mut r = [0.0_f32; 4];
                let mut expected = [false; 4];
                for lane in 0..4 {
                    let (c, rad) = chunk[lane.min(chunk.len() - 1)];
                    cx[lane] = c.x;
                    cy[lane] = c.y;
                    cz[lane] = c.z;
                    r[lane] = rad;
                    expected[lane] = frustum.intersects_sphere(c, rad);
                }
                let got = frustum.intersects_spheres_x4(
                    Vec4::from_array(cx),
                    Vec4::from_array(cy),
                    Vec4::from_array(cz),
                    Vec4::from_array(r),
                );
                assert_eq!(got, expected);
                let mask = frustum.intersects_spheres_x4_mask(
                    Vec4::from_array(cx),
                    Vec4::from_array(cy),
                    Vec4::from_array(cz),
                    Vec4::from_array(r),
                );
                for (lane, &exp) in expected.iter().enumerate() {
                    assert_eq!(((mask >> lane) & 1) != 0, exp);
                }
            }
        }
    }

    #[test]
    fn intersects_aabbs_x4_matches_scalar_across_cases() {
        let cam = PerspectiveCamera::new(0.9, 16.0 / 9.0, 0.5, 60.0)
            .look_at(Vec3::new(2.0, 4.0, 8.0), Vec3::new(0.0, 0.0, -10.0))
            .into_camera();
        let frustum = Frustum::from_camera(&cam);
        let boxes: Vec<Aabb> = (0..64_u32)
            .map(|i| {
                let f = i as f32;
                let center = Vec3::new(
                    (f * 5.3).sin() * 30.0,
                    (f * 3.1).cos() * 20.0,
                    (f * 1.9).sin() * 50.0 - 15.0,
                );
                let half = Vec3::new(
                    0.2 + (i % 5) as f32 * 0.4,
                    0.3 + (i % 3) as f32 * 0.5,
                    0.25 + (i % 4) as f32 * 0.35,
                );
                Aabb::from_center_half(center, half)
            })
            .collect();

        for chunk in boxes.as_chunks::<4>().0 {
            let expected = [
                frustum.intersects_aabb(&chunk[0]),
                frustum.intersects_aabb(&chunk[1]),
                frustum.intersects_aabb(&chunk[2]),
                frustum.intersects_aabb(&chunk[3]),
            ];
            let got = frustum.intersects_aabbs_x4(
                Vec4::new(
                    chunk[0].min.x,
                    chunk[1].min.x,
                    chunk[2].min.x,
                    chunk[3].min.x,
                ),
                Vec4::new(
                    chunk[0].min.y,
                    chunk[1].min.y,
                    chunk[2].min.y,
                    chunk[3].min.y,
                ),
                Vec4::new(
                    chunk[0].min.z,
                    chunk[1].min.z,
                    chunk[2].min.z,
                    chunk[3].min.z,
                ),
                Vec4::new(
                    chunk[0].max.x,
                    chunk[1].max.x,
                    chunk[2].max.x,
                    chunk[3].max.x,
                ),
                Vec4::new(
                    chunk[0].max.y,
                    chunk[1].max.y,
                    chunk[2].max.y,
                    chunk[3].max.y,
                ),
                Vec4::new(
                    chunk[0].max.z,
                    chunk[1].max.z,
                    chunk[2].max.z,
                    chunk[3].max.z,
                ),
            );
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn intersects_spheres_batch_matches_scalar_across_lengths_and_edge_cases() {
        let cam = PerspectiveCamera::new(std::f32::consts::FRAC_PI_2, 1.5, 0.5, 50.0)
            .look_at(Vec3::new(1.0, 2.0, 3.0), Vec3::new(-2.0, 0.5, -10.0))
            .into_camera();
        let frustum = Frustum::from_camera(&cam);

        for len in [0_usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 67] {
            let mut cx = Vec::with_capacity(len);
            let mut cy = Vec::with_capacity(len);
            let mut cz = Vec::with_capacity(len);
            let mut r = Vec::with_capacity(len);
            let mut expected = Vec::with_capacity(len);

            for i in 0..len {
                let (c, rad) = match i {
                    0 => (Vec3::new(-1.0, 1.0, -5.0), 0.5),
                    1 => (Vec3::new(1000.0, 0.0, 0.0), 1.0),
                    2 => (Vec3::new(f32::NAN, 0.0, -5.0), 1.0),
                    3 => (Vec3::new(-1.0, 1.0, -5.0), -2.0),
                    4 => (Vec3::new(-1.0, 1.0, -5.0), f32::NAN),
                    _ => {
                        let f = i as f32;
                        (
                            Vec3::new(
                                (f * 13.37).sin() * 35.0,
                                (f * 7.19).cos() * 25.0,
                                (f * 3.73).sin() * 60.0 - 10.0,
                            ),
                            ((i % 9) as f32 - 1.0) * 0.6,
                        )
                    }
                };
                cx.push(c.x);
                cy.push(c.y);
                cz.push(c.z);
                r.push(rad);
                expected.push(frustum.intersects_sphere(c, rad));
            }

            let mut got = vec![false; len];
            frustum.intersects_spheres_batch(&cx, &cy, &cz, &r, &mut got);
            assert_eq!(got, expected, "mismatch for batch len={len}");
        }
    }

    #[test]
    fn intersects_aabbs_batch_matches_scalar_across_lengths_and_edge_cases() {
        let cam = PerspectiveCamera::new(std::f32::consts::FRAC_PI_2, 1.5, 0.5, 50.0)
            .look_at(Vec3::new(1.0, 2.0, 3.0), Vec3::new(-2.0, 0.5, -10.0))
            .into_camera();
        let frustum = Frustum::from_camera(&cam);

        for len in [0_usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 67] {
            let mut cx = Vec::with_capacity(len);
            let mut cy = Vec::with_capacity(len);
            let mut cz = Vec::with_capacity(len);
            let mut hx = Vec::with_capacity(len);
            let mut hy = Vec::with_capacity(len);
            let mut hz = Vec::with_capacity(len);
            let mut expected = Vec::with_capacity(len);

            for i in 0..len {
                let (c, h) = match i {
                    0 => (Vec3::new(-1.0, 1.0, -5.0), Vec3::splat(0.5)),
                    1 => (Vec3::new(1000.0, 0.0, 0.0), Vec3::splat(1.0)),
                    2 => (Vec3::new(-1.0, 1.0, -5.0), Vec3::ZERO),
                    3 => (Vec3::new(-1.0, 1.0, -5.0), Vec3::new(2.0, 0.25, 1.5)),
                    _ => {
                        let f = i as f32;
                        (
                            Vec3::new(
                                (f * 13.37).sin() * 35.0,
                                (f * 7.19).cos() * 25.0,
                                (f * 3.73).sin() * 60.0 - 10.0,
                            ),
                            Vec3::new(
                                ((i % 7) as f32) * 0.4,
                                ((i % 5) as f32) * 0.5,
                                ((i % 6) as f32) * 0.35,
                            ),
                        )
                    }
                };
                cx.push(c.x);
                cy.push(c.y);
                cz.push(c.z);
                hx.push(h.x);
                hy.push(h.y);
                hz.push(h.z);
                expected.push(frustum.intersects_aabb(&Aabb::new(c - h, c + h)));
            }

            let mut got = vec![false; len];
            frustum.intersects_aabbs_batch((&cx, &cy, &cz), (&hx, &hy, &hz), &mut got);
            assert_eq!(got, expected, "mismatch for AABB batch len={len}");
        }
    }
}
