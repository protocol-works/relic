//! Deterministic sweep-and-prune broadphase: which pairs of bodies are close enough to hand to the
//! narrowphase in [`crate::collide`].

use pulp::{Arch, Simd, WithSimd};
use relic_core::Aabb;

use crate::body::{BodyType, RigidBodyId};

/// Speculative broadphase AABB padding so resting contacts remain tracked cleanly across substeps.
pub(crate) const BROADPHASE_AABB_MARGIN: f32 = 1e-3;

/// Lightweight broadphase proxy for deterministic `+X` sweep-and-prune.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BroadphaseProxy {
    pub(crate) id: RigidBodyId,
    pub(crate) body_type: BodyType,
    pub(crate) sleeping: bool,
    pub(crate) aabb: Aabb,
}

/// Reusable Structure-of-Arrays AABB scratch buffers for variable-width SIMD sweep-and-prune.
#[derive(Default)]
pub(crate) struct BroadphaseSoa {
    min_x: Vec<f32>,
    min_y: Vec<f32>,
    max_y: Vec<f32>,
    min_z: Vec<f32>,
    max_z: Vec<f32>,
}

/// Deterministic `+X` sweep-and-prune broadphase returning canonical `(min_id, max_id)` candidate
/// pairs sorted in lexicographical [`RigidBodyId`] order.
///
/// Uses runtime-dispatched [`pulp::Arch`] SoA SIMD overlap checks (8-wide AVX2 / 16-wide AVX-512
/// on `x86_64`, 4-wide NEON on `aarch64`, 4-wide SIMD on `wasm32`) over sorted proxy bounds with
/// zero steady-state allocations. Skips non-dynamic pairs (`Static–Static`, `Static–Kinematic`,
/// `Kinematic–Kinematic`) as well as `Sleeping–Sleeping` and `Sleeping–Static` pairs.
pub(crate) fn sweep_and_prune(
    proxies: &mut [BroadphaseProxy],
    soa: &mut BroadphaseSoa,
    out_pairs: &mut Vec<(RigidBodyId, RigidBodyId)>,
) {
    out_pairs.clear();
    let n = proxies.len();
    if n < 2 {
        return;
    }

    proxies.sort_unstable_by(|a, b| {
        a.aabb
            .min
            .x
            .total_cmp(&b.aabb.min.x)
            .then_with(|| a.id.cmp(&b.id))
    });

    soa.min_x.clear();
    soa.min_y.clear();
    soa.max_y.clear();
    soa.min_z.clear();
    soa.max_z.clear();
    soa.min_x.reserve(n);
    soa.min_y.reserve(n);
    soa.max_y.reserve(n);
    soa.min_z.reserve(n);
    soa.max_z.reserve(n);
    for p in proxies.iter() {
        soa.min_x.push(p.aabb.min.x);
        soa.min_y.push(p.aabb.min.y);
        soa.max_y.push(p.aabb.max.y);
        soa.min_z.push(p.aabb.min.z);
        soa.max_z.push(p.aabb.max.z);
    }

    struct SweepDispatch<'a> {
        proxies: &'a [BroadphaseProxy],
        min_x: &'a [f32],
        min_y: &'a [f32],
        max_y: &'a [f32],
        min_z: &'a [f32],
        max_z: &'a [f32],
        out_pairs: &'a mut Vec<(RigidBodyId, RigidBodyId)>,
    }

    impl WithSimd for SweepDispatch<'_> {
        type Output = ();

        #[inline(always)]
        fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
            let n = self.proxies.len();
            let lane_width = core::mem::size_of::<S::f32s>() / core::mem::size_of::<f32>();
            let one_u32 = simd.splat_u32s(1);
            let zero_u32 = simd.splat_u32s(0);
            let mut hit_buf = [0_u32; 16];

            for i in 0..n {
                let a = self.proxies[i];
                let max_x = a.aabb.max.x;
                let a_max_x = simd.splat_f32s(max_x);
                let a_min_y = simd.splat_f32s(a.aabb.min.y);
                let a_max_y = simd.splat_f32s(a.aabb.max.y);
                let a_min_z = simd.splat_f32s(a.aabb.min.z);
                let a_max_z = simd.splat_f32s(a.aabb.max.z);

                let tail_start = i + 1;
                let (min_x_v, _) = S::as_simd_f32s(&self.min_x[tail_start..n]);
                let (min_y_v, _) = S::as_simd_f32s(&self.min_y[tail_start..n]);
                let (max_y_v, _) = S::as_simd_f32s(&self.max_y[tail_start..n]);
                let (min_z_v, _) = S::as_simd_f32s(&self.min_z[tail_start..n]);
                let (max_z_v, _) = S::as_simd_f32s(&self.max_z[tail_start..n]);

                let mut hit_x_end = false;
                for c in 0..min_x_v.len() {
                    let j = tail_start + c * lane_width;
                    if self.min_x[j] > max_x {
                        hit_x_end = true;
                        break;
                    }
                    let x_ok = simd.less_than_or_equal_f32s(min_x_v[c], a_max_x);
                    let y_ok = simd.and_m32s(
                        simd.less_than_or_equal_f32s(a_min_y, max_y_v[c]),
                        simd.greater_than_or_equal_f32s(a_max_y, min_y_v[c]),
                    );
                    let z_ok = simd.and_m32s(
                        simd.less_than_or_equal_f32s(a_min_z, max_z_v[c]),
                        simd.greater_than_or_equal_f32s(a_max_z, min_z_v[c]),
                    );
                    let hit = simd.and_m32s(x_ok, simd.and_m32s(y_ok, z_ok));

                    if simd.first_true_m32s(hit) < lane_width {
                        let hit_u32 = simd.select_u32s(hit, one_u32, zero_u32);
                        let (buf_v, _) = S::as_mut_simd_u32s(&mut hit_buf[..lane_width]);
                        buf_v[0] = hit_u32;

                        for (lane, &is_hit) in hit_buf.iter().enumerate().take(lane_width) {
                            if is_hit != 0 {
                                let b = self.proxies[j + lane];
                                if should_collide_pair(
                                    a.body_type,
                                    a.sleeping,
                                    b.body_type,
                                    b.sleeping,
                                ) {
                                    let pair = if a.id < b.id {
                                        (a.id, b.id)
                                    } else {
                                        (b.id, a.id)
                                    };
                                    self.out_pairs.push(pair);
                                }
                            }
                        }
                    }

                    if self.min_x[j + lane_width - 1] > max_x {
                        hit_x_end = true;
                        break;
                    }
                }

                if !hit_x_end {
                    let rem_start = tail_start + min_x_v.len() * lane_width;
                    for b in &self.proxies[rem_start..n] {
                        if b.aabb.min.x > max_x {
                            break;
                        }
                        let overlaps_yz = (a.aabb.min.y <= b.aabb.max.y)
                            & (a.aabb.max.y >= b.aabb.min.y)
                            & (a.aabb.min.z <= b.aabb.max.z)
                            & (a.aabb.max.z >= b.aabb.min.z);
                        if !overlaps_yz {
                            continue;
                        }
                        if !should_collide_pair(a.body_type, a.sleeping, b.body_type, b.sleeping) {
                            continue;
                        }
                        let pair = if a.id < b.id {
                            (a.id, b.id)
                        } else {
                            (b.id, a.id)
                        };
                        self.out_pairs.push(pair);
                    }
                }
            }
        }
    }

    Arch::new().dispatch(SweepDispatch {
        proxies,
        min_x: soa.min_x.as_slice(),
        min_y: soa.min_y.as_slice(),
        max_y: soa.max_y.as_slice(),
        min_z: soa.min_z.as_slice(),
        max_z: soa.max_z.as_slice(),
        out_pairs,
    });

    // Live bodies have unique slot indices, so ordering by the packed index pair is the same as
    // ordering by the full ids, with one integer comparison instead of four.
    out_pairs.sort_unstable_by_key(|(a, b)| (u64::from(a.raw()) << 32) | u64::from(b.raw()));
}

#[inline]
fn should_collide_pair(type_a: BodyType, sleep_a: bool, type_b: BodyType, sleep_b: bool) -> bool {
    // At least one body must be Dynamic for contact forces to have an effect.
    if type_a != BodyType::Dynamic && type_b != BodyType::Dynamic {
        return false;
    }
    if sleep_a && sleep_b {
        return false;
    }
    if (sleep_a && type_b == BodyType::Static) || (sleep_b && type_a == BodyType::Static) {
        return false;
    }
    true
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use super::*;

    fn reference_pairs(proxies: &[BroadphaseProxy]) -> Vec<(RigidBodyId, RigidBodyId)> {
        let mut expected = Vec::new();
        for i in 0..proxies.len() {
            for j in (i + 1)..proxies.len() {
                let a = proxies[i];
                let b = proxies[j];
                let overlap = a.aabb.min.x <= b.aabb.max.x
                    && a.aabb.max.x >= b.aabb.min.x
                    && a.aabb.min.y <= b.aabb.max.y
                    && a.aabb.max.y >= b.aabb.min.y
                    && a.aabb.min.z <= b.aabb.max.z
                    && a.aabb.max.z >= b.aabb.min.z;
                if overlap && should_collide_pair(a.body_type, a.sleeping, b.body_type, b.sleeping)
                {
                    let pair = if a.id < b.id {
                        (a.id, b.id)
                    } else {
                        (b.id, a.id)
                    };
                    expected.push(pair);
                }
            }
        }
        expected.sort_unstable_by_key(|(a, b)| (u64::from(a.raw()) << 32) | u64::from(b.raw()));
        expected
    }

    #[test]
    fn simd_sweep_and_prune_matches_reference_across_counts_and_states() {
        let mut soa = BroadphaseSoa::default();
        let mut got = Vec::new();

        for count in [0_usize, 1, 2, 3, 4, 5, 7, 13, 37, 64] {
            let mut proxies: Vec<BroadphaseProxy> = (0..count)
                .map(|i| {
                    let f = i as f32;
                    let center = Vec3::new(
                        (f * 3.17).sin() * 4.0,
                        (f * 2.31).cos() * 3.0,
                        (f * 1.73).sin() * 4.0,
                    );
                    let half = Vec3::new(
                        0.4 + (i % 4) as f32 * 0.35,
                        0.4 + (i % 3) as f32 * 0.35,
                        0.4 + (i % 5) as f32 * 0.25,
                    );
                    let body_type = match i % 5 {
                        0 => BodyType::Static,
                        1 => BodyType::Kinematic,
                        _ => BodyType::Dynamic,
                    };
                    let sleeping = body_type == BodyType::Dynamic && (i % 4 == 3);
                    BroadphaseProxy {
                        id: RigidBodyId::from_parts(i as u32, 0),
                        body_type,
                        sleeping,
                        aabb: Aabb::from_center_half(center, half),
                    }
                })
                .collect();

            let expected = reference_pairs(&proxies);
            sweep_and_prune(&mut proxies, &mut soa, &mut got);
            assert_eq!(got, expected, "mismatch for count={count}");
        }
    }
}
