//! Uniform layout, pre-folded unprojection terms, depth-pyramid sizing, and Jiménez multi-bounce
//! AO helpers for [`super::ssao`].

use bytemuck::{Pod, Zeroable};
use glam::Mat4;

/// Maximum mip count of the half-resolution linear view-Z pyramid read by wide SSAO taps.
const SSAO_MAX_DEPTH_MIPS: u32 = 4;

/// Mip-0 dimensions and total mip count (`1..=4`) of the half-resolution linear view-Z pyramid
/// paired with an `(ao_w, ao_h)` SSAO attachment set.
#[inline]
pub(crate) fn ssao_depth_pyramid_mips(ao_w: u32, ao_h: u32) -> (u32, u32, u32) {
    let w0 = ao_w.div_ceil(2).max(1);
    let h0 = ao_h.div_ceil(2).max(1);
    let mips = (1 + w0.max(h0).ilog2()).min(SSAO_MAX_DEPTH_MIPS);
    (w0, h0, mips)
}

/// Exact GPU byte footprint of the `R32Float` linear view-Z mip pyramid paired with `(ao_w, ao_h)`.
#[inline]
pub(crate) fn ssao_depth_pyramid_bytes(ao_w: u32, ao_h: u32) -> u64 {
    let (w0, h0, mips) = ssao_depth_pyramid_mips(ao_w, ao_h);
    let mut bytes = 0_u64;
    for level in 0..mips {
        let mw = (w0 >> level).max(1);
        let mh = (h0 >> level).max(1);
        bytes += u64::from(mw) * u64::from(mh) * 4;
    }
    bytes
}

/// Estimates diffuse surface albedo `[0.0..=0.85]` from linear HDR scene radiance for
/// [`multi_bounce_ao`], mirroring `estimate_hdr_albedo` in WGSL.
#[cfg(test)]
#[inline]
pub(crate) fn estimate_hdr_albedo(hdr: [f32; 3]) -> [f32; 3] {
    let r = hdr[0].max(0.0);
    let g = hdr[1].max(0.0);
    let b = hdr[2].max(0.0);
    let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let scale = 0.5 / (lum + 0.35).max(1e-4);
    [
        (r * scale).clamp(0.0, 0.85),
        (g * scale).clamp(0.0, 0.85),
        (b * scale).clamp(0.0, 0.85),
    ]
}

/// Jiménez et al. 2016 cubic multi-bounce ambient occlusion polynomial, returning per-channel
/// colored visibility `[0.0..=1.0]` from scalar `visibility` and estimated linear `albedo`.
#[cfg(test)]
#[inline]
pub(crate) fn multi_bounce_ao(visibility: f32, albedo: [f32; 3]) -> [f32; 3] {
    let v = if visibility.is_finite() {
        visibility.clamp(0.0, 1.0)
    } else {
        1.0
    };
    albedo.map(|alb| {
        let alb = if alb.is_finite() {
            alb.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let a = 2.0404 * alb - 0.3324;
        let b = -4.7951 * alb + 0.6417;
        let c = 2.7552 * alb + 0.6903;
        let bounced = ((v * a + b) * v + c) * v;
        bounced.max(v).clamp(0.0, 1.0)
    })
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct SsaoUniforms {
    pub(super) proj: [[f32; 4]; 4],
    pub(super) inv_proj: [[f32; 4]; 4],
    pub(super) prev_proj: [[f32; 4]; 4],
    pub(super) cur_to_prev_view: [[f32; 4]; 4],
    /// `[width, height, 1.0 / width, 1.0 / height]`.
    pub(super) viewport: [f32; 4],
    /// `[radius, bias, intensity, res_divisor]`.
    pub(super) params: [f32; 4],
    /// `[ao_w, ao_h, 1.0 / ao_w, 1.0 / ao_h]`.
    pub(super) ao_dims: [f32; 4],
    /// `[frame_index_f, reset_flag, blend_alpha, max_pyr_mip]`.
    pub(super) temporal: [f32; 4],
    /// `[prev_inv_proj[2].z, prev_inv_proj[3].z, prev_inv_proj[2].w, prev_inv_proj[3].w]`.
    pub(super) prev_depth_proj: [f32; 4],
    /// `[inv_proj[2].z, inv_proj[3].z, inv_proj[2].w, inv_proj[3].w]`.
    pub(super) depth_proj: [f32; 4],
    /// Pre-folded `(px_scale * p23, px_bias * p23 - p2_xy)` for 2-FMA perspective unprojection.
    pub(super) unproj_z: [f32; 4],
    /// Pre-folded `(px_scale * p33, px_bias * p33 - p3_xy)` for orthographic/general unprojection.
    pub(super) unproj_c: [f32; 4],
    /// `[ao_s.x, ao_s.y, ao_2.x, ao_2.y]` projecting view-space `(x, y, z)` to AO texels * `w`.
    pub(super) proj_ao: [f32; 4],
    /// `[ao_3.x, ao_3.y, proj[2].w, proj[3].w]`.
    pub(super) proj_ao_3: [f32; 4],
    /// `[pyr0_w, pyr0_h, proj_mode, px_mode]`
    /// (`proj_mode`: `0` = standard perspective, `1` = orthographic, `2` = oblique;
    /// `px_mode`: `1` = 1:1, `2` = exact 2x, `0` = odd/fractional).
    pub(super) pyr_info: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<SsaoUniforms>() == 432);
const _: () = assert!(std::mem::size_of::<SsaoUniforms>().is_multiple_of(16));

impl SsaoUniforms {
    #[expect(
        clippy::too_many_arguments,
        reason = "packs current/previous projection matrices, viewport/AO dimensions, and SSAO parameters into one uniform block"
    )]
    pub(super) fn build(
        proj: Mat4,
        inv_proj: Mat4,
        prev_proj: Mat4,
        prev_inv_proj: Mat4,
        cur_to_prev_view: Mat4,
        hdr_w: f32,
        hdr_h: f32,
        ao_w_u: u32,
        ao_h_u: u32,
        res_divisor: u32,
        pyr_mips: u32,
        radius: f32,
        bias: f32,
        intensity: f32,
        frame_f: f32,
        reset: bool,
    ) -> Self {
        let vp_w_u = hdr_w.max(1.0) as u32;
        let vp_h_u = hdr_h.max(1.0) as u32;
        let ao_w = ao_w_u as f32;
        let ao_h = ao_h_u as f32;
        let inv_w = 1.0 / hdr_w;
        let inv_h = 1.0 / hdr_h;
        let inv_p00 = if proj.x_axis.x.abs() > 1e-12 {
            1.0 / proj.x_axis.x
        } else {
            0.0
        };
        let inv_p11 = if proj.y_axis.y.abs() > 1e-12 {
            1.0 / proj.y_axis.y
        } else {
            0.0
        };
        let px_scale_x = 2.0 * inv_w * inv_p00;
        let px_scale_y = -2.0 * inv_h * inv_p11;
        let px_bias_x = (inv_w - 1.0) * inv_p00;
        let px_bias_y = (1.0 - inv_h) * inv_p11;
        let p2_x = proj.z_axis.x * inv_p00;
        let p2_y = proj.z_axis.y * inv_p11;
        let p3_x = proj.w_axis.x * inv_p00;
        let p3_y = proj.w_axis.y * inv_p11;
        let p23 = proj.z_axis.w;
        let p33 = proj.w_axis.w;
        let oblique = (inv_proj.x_axis.z.abs()
            + inv_proj.y_axis.z.abs()
            + inv_proj.x_axis.w.abs()
            + inv_proj.y_axis.w.abs())
            > 1e-7;
        let unproj_c = [
            px_scale_x * p33,
            px_scale_y * p33,
            px_bias_x * p33 - p3_x,
            px_bias_y * p33 - p3_y,
        ];
        let has_unproj_c = unproj_c.iter().any(|v| v.abs() > 1e-12);
        let proj_mode = if oblique {
            2.0
        } else if has_unproj_c {
            1.0
        } else {
            0.0
        };
        let px_mode = if ao_w_u == vp_w_u && ao_h_u == vp_h_u {
            1.0
        } else if vp_w_u == ao_w_u * 2 && vp_h_u == ao_h_u * 2 {
            2.0
        } else {
            0.0
        };
        let (pyr0_w, pyr0_h, _) = ssao_depth_pyramid_mips(ao_w_u, ao_h_u);
        Self {
            proj: proj.to_cols_array_2d(),
            inv_proj: inv_proj.to_cols_array_2d(),
            prev_proj: prev_proj.to_cols_array_2d(),
            cur_to_prev_view: cur_to_prev_view.to_cols_array_2d(),
            viewport: [hdr_w, hdr_h, inv_w, inv_h],
            params: [
                radius.max(0.01),
                bias.max(0.0),
                intensity.max(0.0),
                res_divisor as f32,
            ],
            ao_dims: [ao_w, ao_h, 1.0 / ao_w, 1.0 / ao_h],
            temporal: [
                frame_f,
                if reset { 1.0 } else { 0.0 },
                0.15,
                pyr_mips.saturating_sub(1) as f32,
            ],
            prev_depth_proj: [
                prev_inv_proj.z_axis.z,
                prev_inv_proj.w_axis.z,
                prev_inv_proj.z_axis.w,
                prev_inv_proj.w_axis.w,
            ],
            depth_proj: [
                inv_proj.z_axis.z,
                inv_proj.w_axis.z,
                inv_proj.z_axis.w,
                inv_proj.w_axis.w,
            ],
            unproj_z: [
                px_scale_x * p23,
                px_scale_y * p23,
                px_bias_x * p23 - p2_x,
                px_bias_y * p23 - p2_y,
            ],
            unproj_c,
            proj_ao: [
                0.5 * proj.x_axis.x * ao_w,
                -0.5 * proj.y_axis.y * ao_h,
                0.5 * (proj.z_axis.x + p23) * ao_w,
                0.5 * (-proj.z_axis.y + p23) * ao_h,
            ],
            proj_ao_3: [
                0.5 * (proj.w_axis.x + p33) * ao_w,
                0.5 * (-proj.w_axis.y + p33) * ao_h,
                p23,
                p33,
            ],
            pyr_info: [pyr0_w as f32, pyr0_h as f32, proj_mode, px_mode],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{estimate_hdr_albedo, multi_bounce_ao};

    #[test]
    fn multi_bounce_ao_preserves_endpoints_and_boosts_warm_chroma_over_greyscale() {
        let terracotta = estimate_hdr_albedo([0.75, 0.16, 0.05]);
        assert!(terracotta[0] > terracotta[1] && terracotta[1] > terracotta[2]);
        assert_eq!(multi_bounce_ao(0.0, terracotta), [0.0, 0.0, 0.0]);
        assert_eq!(multi_bounce_ao(1.0, terracotta), [1.0, 1.0, 1.0]);
        assert_eq!(multi_bounce_ao(0.4, [0.0, 0.0, 0.0]), [0.4, 0.4, 0.4]);

        let bounced = multi_bounce_ao(0.4, terracotta);
        assert!(
            bounced[0] > 0.52 && bounced[0] > bounced[1] && bounced[1] >= bounced[2],
            "warm surface must bounce more red than green/blue in crevices: {bounced:?}"
        );
    }
}
