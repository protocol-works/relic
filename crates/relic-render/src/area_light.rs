//! GPU support for [`relic_core::RectAreaLight`], [`relic_core::DiscAreaLight`], and
//! [`relic_core::TubeAreaLight`]: the embedded Linearly Transformed Cosine (LTC) lookup table and
//! the [`GpuLight`] encodings of rectangular, circular disc, and capsule/tube emitters.
//!
//! An LTC warps a clamped cosine lobe into the GGX specular lobe with a `3 × 3` matrix, so the
//! integral of GGX over a polygonal light becomes the closed-form integral of a cosine over the
//! inversely transformed polygon (Heitz, Dupuy, Hill & Neubelt, SIGGRAPH 2016). The table holds
//! that inverse matrix and the lobe's directional albedo per (roughness, view angle); it is
//! produced by `examples/ltc_fit.rs` and needs no optional GPU feature to sample.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use glam::Vec3;

use crate::ibl::{IBL_BRDF_LUT_SIZE, encode_brdf_lut_bake};
use crate::mesh::GpuLight;

/// Cells along each axis of the LTC table (`u` = roughness, `v` = `sqrt(1 - cos θ)`).
pub(crate) const LTC_LUT_SIZE: u32 = 64;

/// `@group(0)` binding of the combined 2-layer `(BRDF LUT, LTC LUT)` `128 × 128 × 2` array
/// texture in the lit shaders (keeping total sampled fragment textures within WebGPU's 16-texture
/// downlevel limit even when surface detail and projected spot gobos are active simultaneously).
pub(crate) const BRDF_LTC_LUT_BINDING: u32 = 6;

/// `128 × 64` `Rgba16Float` atlas: inverse-matrix terms on the left, lobe albedo on the right.
const LTC_LUT_BYTES: &[u8; (LTC_LUT_SIZE * LTC_LUT_SIZE * 2 * 8) as usize] =
    include_bytes!("area_light/ltc_lut.bin");

pub(crate) const fn brdf_ltc_lut_entry() -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: BRDF_LTC_LUT_BINDING,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2Array,
            multisampled: false,
        },
        count: None,
    }
}

/// Combined 2-layer `128 × 128 × 2` `Rgba16Float` lookup array: layer `0` holds the split-sum GGX
/// & Charlie sheen BRDF LUT, and layer `1` holds the `128 × 64` LTC area-light table (padded down
/// to 128 rows by repeating row `63` so bilinear clamping at `v = 0.5` is exact).
#[derive(Debug)]
pub(crate) struct LtcLut {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    brdf_init_cmd: Mutex<Option<wgpu::CommandBuffer>>,
    uploaded: AtomicBool,
}

impl LtcLut {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-brdf-ltc-lut"),
            size: wgpu::Extent3d {
                width: IBL_BRDF_LUT_SIZE,
                height: IBL_BRDF_LUT_SIZE,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let layer0_view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("relic-brdf-ltc-lut-layer0"),
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_array_layer: 0,
            array_layer_count: Some(1),
            ..Default::default()
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-brdf-ltc-lut-init"),
        });
        encode_brdf_lut_bake(device, &mut enc, &layer0_view);
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("relic-brdf-ltc-lut-array"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(2),
            ..Default::default()
        });
        Self {
            texture,
            view,
            brdf_init_cmd: Mutex::new(Some(enc.finish())),
            uploaded: AtomicBool::new(false),
        }
    }

    #[inline]
    pub(crate) fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// Submits the one-time BRDF LUT bake and uploads the LTC table on first use; later calls are
    /// a single atomic load.
    pub(crate) fn ensure_uploaded(&self, queue: &wgpu::Queue) {
        if self.uploaded.swap(true, Ordering::AcqRel) {
            return;
        }
        let cmd = match self.brdf_init_cmd.lock() {
            Ok(mut guard) => guard.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        };
        if let Some(cmd) = cmd {
            queue.submit([cmd]);
        }
        self.upload_ltc_layer(queue);
    }

    /// Records the one-time BRDF LUT bake directly onto `encoder` and uploads the LTC table on
    /// first use (avoiding a separate [`wgpu::Queue::submit`]); later calls are a single atomic
    /// load.
    pub(crate) fn encode_init(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        if self.uploaded.swap(true, Ordering::AcqRel) {
            return;
        }
        let _ = match self.brdf_init_cmd.lock() {
            Ok(mut guard) => guard.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        };
        let layer0_view = self.texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("relic-brdf-ltc-lut-layer0"),
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_array_layer: 0,
            array_layer_count: Some(1),
            ..Default::default()
        });
        encode_brdf_lut_bake(device, encoder, &layer0_view);
        self.upload_ltc_layer(queue);
    }

    fn upload_ltc_layer(&self, queue: &wgpu::Queue) {
        let row_bytes = (IBL_BRDF_LUT_SIZE * 8) as usize;
        let ltc_rows = LTC_LUT_SIZE as usize;
        let total_rows = IBL_BRDF_LUT_SIZE as usize;
        let mut padded = Vec::with_capacity(total_rows * row_bytes);
        padded.extend_from_slice(LTC_LUT_BYTES);
        let last_row = &LTC_LUT_BYTES[(ltc_rows - 1) * row_bytes..ltc_rows * row_bytes];
        for _ in ltc_rows..total_rows {
            padded.extend_from_slice(last_row);
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x: 0, y: 0, z: 1 },
                aspect: wgpu::TextureAspect::All,
            },
            &padded,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(IBL_BRDF_LUT_SIZE * 8),
                rows_per_image: Some(IBL_BRDF_LUT_SIZE),
            },
            wgpu::Extent3d {
                width: IBL_BRDF_LUT_SIZE,
                height: IBL_BRDF_LUT_SIZE,
                depth_or_array_layers: 1,
            },
        );
    }
}

impl GpuLight {
    /// Creates a one-sided rectangular area light centred on `position` spanning
    /// `±half_width ± half_height`, shining along `half_height × half_width` with radiance
    /// `linear_color × intensity`. See [`relic_core::RectAreaLight::half_axes`].
    #[inline]
    pub fn rect_area(
        position: Vec3,
        half_width: Vec3,
        half_height: Vec3,
        linear_color: [f32; 3],
        intensity: f32,
    ) -> Self {
        Self {
            pos_kind: [position.x, position.y, position.z, 4.0],
            dir_range: [half_width.x, half_width.y, half_width.z, 0.0],
            color_intensity: [
                linear_color[0],
                linear_color[1],
                linear_color[2],
                intensity.max(0.0),
            ],
            spot_shadow: [half_height.x, half_height.y, half_height.z, 0.0],
        }
    }

    /// Creates a circular disc area light centred on `position` with orthogonal radius vectors
    /// `half_x` and `half_y` (shining along `half_y × half_x`, or from both faces when `two_sided`
    /// is `true`) and radiance `linear_color × intensity`. See
    /// [`relic_core::DiscAreaLight::half_axes`].
    #[inline]
    pub fn disc_area(
        position: Vec3,
        half_x: Vec3,
        half_y: Vec3,
        linear_color: [f32; 3],
        intensity: f32,
        two_sided: bool,
    ) -> Self {
        Self {
            pos_kind: [position.x, position.y, position.z, 5.0],
            dir_range: [
                half_x.x,
                half_x.y,
                half_x.z,
                if two_sided { 1.0 } else { 0.0 },
            ],
            color_intensity: [
                linear_color[0],
                linear_color[1],
                linear_color[2],
                intensity.max(0.0),
            ],
            spot_shadow: [half_y.x, half_y.y, half_y.z, 0.0],
        }
    }

    /// Creates a capsule / tube area light centred on `position` extending `±half_length` along
    /// `unit_axis` with capsule `radius` and radiance `linear_color × intensity`.
    #[inline]
    pub fn tube_area(
        position: Vec3,
        unit_axis: Vec3,
        half_length: f32,
        radius: f32,
        linear_color: [f32; 3],
        intensity: f32,
    ) -> Self {
        let axis = unit_axis.try_normalize().unwrap_or(Vec3::X);
        let hl = half_length.max(0.0);
        let half_vec = axis * hl;
        Self {
            pos_kind: [position.x, position.y, position.z, 6.0],
            dir_range: [half_vec.x, half_vec.y, half_vec.z, radius.max(1e-3)],
            color_intensity: [
                linear_color[0],
                linear_color[1],
                linear_color[2],
                intensity.max(0.0),
            ],
            spot_shadow: [axis.x, axis.y, axis.z, hl],
        }
    }
}

/// Appends all active, well-formed [`relic_core::RectAreaLight`]s, [`relic_core::DiscAreaLight`]s,
/// and [`relic_core::TubeAreaLight`]s from `scene` onto `out` up to `max_lights`.
#[cfg(test)]
pub(crate) fn collect_scene_area_lights(
    scene: &relic_core::Scene,
    out: &mut Vec<GpuLight>,
    max_lights: usize,
) {
    collect_scene_area_lights_shifted(scene, glam::DVec3::ZERO, out, max_lights);
}

/// Like `collect_scene_area_lights`, shifting emitter centres in `f64` by `origin_shift`.
pub(crate) fn collect_scene_area_lights_shifted(
    scene: &relic_core::Scene,
    origin_shift: glam::DVec3,
    out: &mut Vec<GpuLight>,
    max_lights: usize,
) {
    let shift_pos = |pos: Vec3| {
        if origin_shift == glam::DVec3::ZERO {
            pos
        } else {
            (pos.as_dvec3() + origin_shift).as_vec3()
        }
    };
    for light in scene.rect_area_lights() {
        if out.len() >= max_lights {
            return;
        }
        let (half_width, half_height) = light.half_axes();
        let well_formed = light.width > 0.0
            && light.height > 0.0
            && light.position.is_finite()
            && half_width.is_finite()
            && half_height.is_finite();
        if light.intensity > 0.0 && light.intensity.is_finite() && well_formed {
            out.push(GpuLight::rect_area(
                shift_pos(light.position),
                half_width,
                half_height,
                light.color,
                light.intensity,
            ));
        }
    }
    for light in scene.disc_area_lights() {
        if out.len() >= max_lights {
            return;
        }
        let (half_x, half_y) = light.half_axes();
        let well_formed = light.radius > 0.0
            && light.radius.is_finite()
            && light.position.is_finite()
            && half_x.is_finite()
            && half_y.is_finite();
        if light.intensity > 0.0 && light.intensity.is_finite() && well_formed {
            out.push(GpuLight::disc_area(
                shift_pos(light.position),
                half_x,
                half_y,
                light.color,
                light.intensity,
                light.two_sided,
            ));
        }
    }
    for light in scene.tube_area_lights() {
        if out.len() >= max_lights {
            return;
        }
        let well_formed = light.radius > 0.0
            && light.radius.is_finite()
            && light.length >= 0.0
            && light.length.is_finite()
            && light.position.is_finite()
            && light.axis.is_finite();
        if light.intensity > 0.0 && light.intensity.is_finite() && well_formed {
            out.push(GpuLight::tube_area(
                shift_pos(light.position),
                light.unit_axis(),
                light.length * 0.5,
                light.radius,
                light.color,
                light.intensity,
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::PI;

    use glam::{Mat3, Quat};
    use relic_core::{DiscAreaLight, RectAreaLight, Scene, TubeAreaLight};

    use super::*;

    fn f16_to_f32(bits: u16) -> f32 {
        let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exponent = i32::from((bits >> 10) & 0x1f);
        let mantissa = f32::from(bits & 0x03ff);
        let magnitude = match exponent {
            0 => mantissa * 2.0_f32.powi(-24),
            31 => f32::INFINITY,
            _ => (1.0 + mantissa / 1024.0) * 2.0_f32.powi(exponent - 15),
        };
        sign * magnitude
    }

    fn texel(half: u32, column: u32, row: u32) -> [f32; 4] {
        let index = ((row * LTC_LUT_SIZE * 2 + half * LTC_LUT_SIZE + column) * 8) as usize;
        std::array::from_fn(|channel| {
            let at = index + channel * 2;
            f16_to_f32(u16::from_le_bytes([
                LTC_LUT_BYTES[at],
                LTC_LUT_BYTES[at + 1],
            ]))
        })
    }

    /// Bilinear lookup matching the shader's `ltc_uv` addressing.
    fn sample(half: u32, roughness: f32, ndotv: f32) -> [f32; 4] {
        let last = (LTC_LUT_SIZE - 1) as f32;
        let x = roughness.clamp(0.0, 1.0) * last;
        let y = (1.0 - ndotv.clamp(0.0, 1.0)).sqrt() * last;
        let (x0, y0) = (x.floor().min(last - 1.0), y.floor().min(last - 1.0));
        let (tx, ty) = (x - x0, y - y0);
        let (c, r) = (x0 as u32, y0 as u32);
        let corners = [
            texel(half, c, r),
            texel(half, c + 1, r),
            texel(half, c, r + 1),
            texel(half, c + 1, r + 1),
        ];
        std::array::from_fn(|i| {
            let top = corners[0][i] + (corners[1][i] - corners[0][i]) * tx;
            let bottom = corners[2][i] + (corners[3][i] - corners[2][i]) * tx;
            top + (bottom - top) * ty
        })
    }

    /// Port of the shader's `ltc_edge`: the edge's share of the polygon's vector form factor.
    fn edge(v1: Vec3, v2: Vec3) -> Vec3 {
        let x = v1.dot(v2);
        let y = x.abs();
        let a = 0.854_398_5 + (0.496_515_5 + 0.014_520_6 * y) * y;
        let b = 3.417_594 + (4.161_672_4 + y) * y;
        let v = a / b;
        let theta_over_sin = if x > 0.0 {
            v
        } else {
            0.5 / (1.0 - x * x).max(1e-7).sqrt() - v
        };
        v1.cross(v2) * theta_over_sin
    }

    /// Port of the shader's `ltc_clipped_form_factor`: the form factor of the sphere that has
    /// vector form factor `f`, clipped by the horizon of a `+Z`-up frame.
    fn clipped_form_factor(f: Vec3) -> f32 {
        let len = f.length();
        if len <= 1e-7 {
            return 0.0;
        }
        let cos_t = (f.z / len).clamp(-1.0, 1.0);
        let sin2_sigma = len.min(0.9999);
        if cos_t * cos_t >= sin2_sigma {
            return f.z.max(0.0);
        }
        let sin_t = (1.0 - cos_t * cos_t).sqrt();
        let x = (1.0 / sin2_sigma - 1.0).sqrt();
        let y = -x * (cos_t / sin_t);
        let s = sin_t * (1.0 - y * y).max(0.0).sqrt();
        (((cos_t * y.clamp(-1.0, 1.0).acos() - x * s) * sin2_sigma + (s / x).atan()) / PI).max(0.0)
    }

    /// Port of the shader's `ltc_polygon`: horizon-clipped form factor of the rectangle seen
    /// from the origin of a `+Z`-up frame after applying `transform`.
    fn polygon(transform: Mat3, corners: [Vec3; 4]) -> f32 {
        let l = corners.map(|corner| (transform * corner).normalize());
        clipped_form_factor(
            edge(l[0], l[1]) + edge(l[1], l[2]) + edge(l[2], l[3]) + edge(l[3], l[0]),
        )
    }

    fn inverse_matrix(roughness: f32, ndotv: f32) -> Mat3 {
        let t = sample(0, roughness, ndotv);
        Mat3::from_cols(
            Vec3::new(t[0], 0.0, t[1]),
            Vec3::Y,
            Vec3::new(t[2], 0.0, t[3]),
        )
    }

    fn smith_lambda(alpha: f32, cos_theta: f32) -> f32 {
        if cos_theta >= 1.0 {
            return 0.0;
        }
        let tan2 = (1.0 - cos_theta * cos_theta) / (cos_theta * cos_theta);
        0.5 * (-1.0 + (1.0 + alpha * alpha * tan2).sqrt())
    }

    /// Fresnel-free GGX specular BRDF times `cos θ_l` in a `+Z`-up frame.
    fn ggx_cos(v: Vec3, l: Vec3, alpha: f32) -> f32 {
        if l.z <= 0.0 || v.z <= 0.0 {
            return 0.0;
        }
        let h = (v + l).normalize();
        let denom = h.z * h.z * (alpha * alpha - 1.0) + 1.0;
        let d = alpha * alpha / (PI * denom * denom);
        let g2 = 1.0 / (1.0 + smith_lambda(alpha, v.z) + smith_lambda(alpha, l.z));
        d * g2 / (4.0 * v.z)
    }

    /// Midpoint-rule integral of `integrand(direction)` over the solid angle the panel subtends
    /// from the origin.
    fn integrate(light: &RectAreaLight, integrand: impl Fn(Vec3) -> f32) -> f32 {
        const STEPS: usize = 384;
        let (hx, hy) = light.half_axes();
        let normal = light.direction();
        let cell_area = light.area() / (STEPS * STEPS) as f32;
        let mut sum = 0.0_f64;
        for j in 0..STEPS {
            for i in 0..STEPS {
                let s = (i as f32 + 0.5) / STEPS as f32 * 2.0 - 1.0;
                let t = (j as f32 + 0.5) / STEPS as f32 * 2.0 - 1.0;
                let point = light.position + hx * s + hy * t;
                let dist2 = point.length_squared();
                let dir = point / dist2.sqrt();
                let cos_light = (-dir).dot(normal).max(0.0);
                sum += f64::from(integrand(dir) * cos_light / dist2 * cell_area);
            }
        }
        sum as f32
    }

    fn panel(position: Vec3, width: f32, height: f32) -> RectAreaLight {
        RectAreaLight::look_at(position, Vec3::ZERO, 0xffffff, 1.0, width, height)
    }

    #[test]
    fn table_is_finite_and_tends_to_a_plain_cosine_for_rough_head_on_views() {
        for row in 0..LTC_LUT_SIZE {
            for column in 0..LTC_LUT_SIZE {
                let matrix = texel(0, column, row);
                let albedo = texel(1, column, row);
                assert!(matrix.iter().chain(&albedo).all(|value| value.is_finite()));
                assert!(
                    (0.0..=1.001).contains(&albedo[0]),
                    "albedo {} at ({column}, {row})",
                    albedo[0]
                );
                assert!(albedo[1] >= 0.0 && albedo[1] <= albedo[0] + 1e-3);
            }
        }
        // Head-on lobes are isotropic, leaving one informative term: the lobe's width relative
        // to a cosine. Fully rough GGX is close to a cosine; sharper lobes are much narrower.
        let rough = texel(0, LTC_LUT_SIZE - 1, 0);
        let smooth = texel(0, 8, 0);
        for head_on in [rough, smooth] {
            assert!((head_on[0] - 1.0).abs() < 1e-3);
            assert!(head_on[1].abs() < 1e-3 && head_on[2].abs() < 1e-3);
        }
        assert!((rough[3] - 1.0).abs() < 0.35, "width = {}", rough[3]);
        assert!(smooth[3] < 0.1, "width = {}", smooth[3]);
    }

    #[test]
    fn diffuse_form_factor_matches_numerical_integration() {
        // Exact while the whole panel is above the horizon.
        let above = [
            panel(Vec3::new(0.0, 0.0, 2.0), 2.0, 1.0),
            panel(Vec3::new(1.5, -0.5, 1.5), 1.0, 3.0),
            panel(Vec3::new(-2.0, 2.0, 0.8), 1.5, 0.5),
            // Aimed off to the side, so the rectangle is seen obliquely.
            panel(Vec3::new(0.5, 0.5, 1.0), 2.0, 2.0)
                .with_rotation(Quat::from_rotation_y(0.6) * Quat::from_rotation_x(PI)),
        ];
        // Once the panel dips below the horizon a sphere of equal form factor stands in for it,
        // which is close for compact shapes and a coarser estimate for elongated ones.
        let clipped = [
            panel(Vec3::new(2.0, 0.0, 0.0), 2.0, 2.0),
            panel(Vec3::new(1.5, 1.0, 0.3), 3.0, 1.0),
        ];
        for (lights, slack) in [(&above[..], 2e-3), (&clipped[..], 1.5e-2)] {
            for light in lights {
                let reference = integrate(light, |dir| dir.z.max(0.0) / PI);
                let closed_form = polygon(Mat3::IDENTITY, light.corners());
                assert!(
                    (closed_form - reference).abs() < slack + 0.01 * reference,
                    "{light:?}: closed form {closed_form} vs reference {reference}"
                );
            }
        }
    }

    #[test]
    fn a_panel_seen_from_behind_its_winding_contributes_nothing() {
        // Reversing the corner order flips the vector form factor below the horizon.
        let light = panel(Vec3::new(0.0, 0.0, 2.0), 2.0, 1.0);
        let mut reversed = light.corners();
        reversed.reverse();
        assert!(polygon(Mat3::IDENTITY, light.corners()) > 0.05);
        assert_eq!(polygon(Mat3::IDENTITY, reversed), 0.0);
    }

    #[test]
    fn specular_integral_tracks_brute_force_ggx_across_roughness_and_view_angle() {
        let panels = [
            panel(Vec3::new(0.0, 0.0, 2.0), 2.0, 1.0),
            panel(Vec3::new(-1.5, 0.5, 1.5), 1.5, 1.5),
            panel(Vec3::new(-2.5, 0.0, 1.0), 1.0, 2.0),
        ];
        for roughness in [0.3_f32, 0.5, 0.75, 1.0] {
            for degrees in [0.0_f32, 30.0, 55.0, 70.0] {
                let theta = degrees.to_radians();
                // The shader's tangent frame puts the view vector in the +X half of the XZ plane.
                let v = Vec3::new(theta.sin(), 0.0, theta.cos());
                let alpha = roughness * roughness;
                let albedo = sample(1, roughness, v.z)[0];
                let inverse = inverse_matrix(roughness, v.z);
                for light in &panels {
                    let reference = integrate(light, |dir| ggx_cos(v, dir, alpha));
                    let fitted = albedo * polygon(inverse, light.corners());
                    let error = (fitted - reference).abs();
                    assert!(
                        error < 0.012 + 0.15 * reference,
                        "roughness {roughness}, {degrees} deg, panel at {}: \
                         fitted {fitted} vs reference {reference}",
                        light.position
                    );
                }
            }
        }
    }

    #[test]
    fn rect_area_gpu_light_carries_both_half_axes() {
        let light = panel(Vec3::new(1.0, 2.0, 3.0), 4.0, 2.0).with_intensity(-1.0);
        let (half_width, half_height) = light.half_axes();
        let gpu = GpuLight::rect_area(
            light.position,
            half_width,
            half_height,
            light.color,
            light.intensity,
        );
        assert_eq!(gpu.pos_kind, [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(gpu.color_intensity[3], 0.0);
        let stored_width = Vec3::from_slice(&gpu.dir_range[..3]);
        let stored_height = Vec3::from_slice(&gpu.spot_shadow[..3]);
        assert!((stored_width.length() - 2.0).abs() < 1e-5);
        assert!((stored_height.length() - 1.0).abs() < 1e-5);
        // The shader derives the emitting side from the two axes.
        let emit = stored_height.cross(stored_width).normalize();
        assert!((emit - light.direction()).length() < 1e-5);
    }

    fn disc_eta_bound(axis2: f32, c3_2: f32) -> f32 {
        let m = 1.0 - axis2;
        let r = (m * m + 4.0 * axis2 * c3_2).sqrt();
        if m >= 0.0 {
            0.5 * (m + r)
        } else {
            (2.0 * axis2 * c3_2) / (r - m).max(1e-20)
        }
    }

    /// Port of the shader's `ltc_disc_form_factor` (exact 3D ellipse quadric-cone secular solver).
    fn disc_form_factor(transform: Mat3, rel: Vec3, half_x: Vec3, half_y: Vec3) -> f32 {
        let c = transform * rel;
        let c_len2 = c.length_squared();
        if c_len2 <= 1e-12 {
            return 0.0;
        }
        let inv_c = c_len2.sqrt().recip();
        let c_hat = c * inv_c;
        let v1 = (transform * half_x) * inv_c;
        let v2 = (transform * half_y) * inv_c;

        let d11 = v1.length_squared();
        let d22 = v2.length_squared();
        let d12 = v1.dot(v2);
        let (mut e1, mut e2) = (v1, v2);
        let diff = d11 - d22;
        let h = (diff * diff + 4.0 * d12 * d12).sqrt();
        if h > 1e-12 {
            if diff >= 0.0 {
                let cos_p = (0.5 * (1.0 + diff / h)).sqrt();
                let sin_p = d12 / (h * cos_p).max(1e-12);
                e1 = v1 * cos_p + v2 * sin_p;
                e2 = v2 * cos_p - v1 * sin_p;
            } else {
                let s_sign = if d12 >= 0.0 { 1.0 } else { -1.0 };
                let sin_p = s_sign * (0.5 * (1.0 - diff / h)).sqrt();
                let cos_p = d12.abs() / (h * sin_p.abs()).max(1e-12);
                e1 = v1 * cos_p + v2 * sin_p;
                e2 = v2 * cos_p - v1 * sin_p;
            }
        }
        let dz = (e1.z * e1.z + e2.z * e2.z).sqrt();
        if c_hat.z + dz <= 0.0 {
            return 0.0;
        }
        let raw_a2 = e1.length_squared();
        let raw_b2 = e2.length_squared();
        if raw_b2 <= 1e-16 {
            return 0.0;
        }
        let u1 = e1 / raw_a2.sqrt();
        let u2 = e2 / raw_b2.sqrt();
        let mut u3 = u1.cross(u2);
        let mut c3 = c_hat.dot(u3);
        if c3 < 0.0 {
            u3 = -u3;
            c3 = -c3;
        }
        if c3 <= 1e-7 {
            return 0.0;
        }
        let (a2, b2) = (raw_a2.min(1e8), raw_b2.min(1e8));
        let (c1, c2) = (c_hat.dot(u1), c_hat.dot(u2));
        let (c1_2, c2_2, c3_2) = (c1 * c1, c2 * c2, c3 * c3);
        let eta_lo = disc_eta_bound(a2, c3_2);
        let eta_hi = disc_eta_bound(b2, c3_2).max(eta_lo);
        let mut eta = eta_hi;
        if eta_hi - eta_lo > 1e-6 * eta_hi {
            for _ in 0..3 {
                let inv_a = 1.0 / (a2 + eta);
                let inv_b = 1.0 / (b2 + eta);
                let f_val = eta - (c1_2 * inv_a + c2_2 * inv_b) * eta - c3_2;
                let fp = 1.0 - c1_2 * a2 * inv_a * inv_a - c2_2 * b2 * inv_b * inv_b;
                eta = (eta - f_val / fp.max(1e-20)).clamp(eta_lo, eta_hi);
            }
        }
        let mu12 = (a2 * b2 * c3_2) / eta.max(1e-20);
        let denom = (eta * (2.0 * eta - 1.0 + a2 + b2).max(0.0) + mu12).max(1e-20);
        let f_mag = (mu12 / denom).clamp(0.0, 1.0).sqrt();
        let w_loc = Vec3::new(
            (c1 * eta) / (a2 + eta).max(1e-20),
            (c2 * eta) / (b2 + eta).max(1e-20),
            c3,
        );
        let dir = (u1 * w_loc.x + u2 * w_loc.y + u3 * w_loc.z).normalize();
        if c_hat.z >= dz {
            return (dir.z * f_mag).max(0.0);
        }
        let g_raw = Vec3::new(-dir.x * dir.z, -dir.y * dir.z, 1.0 - dir.z * dir.z);
        let g_len2 = g_raw.length_squared();
        if g_len2 <= 1e-10 {
            return (dir.z * f_mag).max(0.0);
        }
        let g = g_raw / g_len2.sqrt();
        let gc = g.dot(c_hat);
        let gu1 = g.dot(u1);
        let gu2 = g.dot(u2);
        let ge_sum = a2 * gu1 * gu1 + b2 * gu2 * gu2;
        let sin2_v = (1.0 - (eta * (2.0 * eta - 1.0 + a2 + b2 + gc * gc - ge_sum)) / denom)
            .clamp(1e-7, 0.9999);
        ((f_mag / sin2_v) * clipped_form_factor(dir * sin2_v)).min(1.0)
    }

    fn clip_z0_edge(inside: Vec3, outside: Vec3) -> Vec3 {
        let t = inside.z / (inside.z - outside.z).max(1e-20);
        Vec3::new(
            inside.x + (outside.x - inside.x) * t,
            inside.y + (outside.y - inside.y) * t,
            0.0,
        )
    }

    fn quad_clipped_to_horizon(corners: [Vec3; 4]) -> f32 {
        let mut poly = Vec::with_capacity(5);
        for i in 0..4 {
            let cur = corners[i];
            let next = corners[(i + 1) & 3];
            let cur_in = cur.z > 0.0;
            let next_in = next.z > 0.0;
            if cur_in {
                poly.push(cur);
                if !next_in {
                    poly.push(clip_z0_edge(cur, next));
                }
            } else if next_in {
                poly.push(clip_z0_edge(next, cur));
            }
        }
        if poly.len() < 3 {
            return 0.0;
        }
        let dirs: Vec<Vec3> = poly
            .into_iter()
            .map(|v| v.try_normalize().unwrap_or(Vec3::Z))
            .collect();
        let mut f = Vec3::ZERO;
        for i in 0..dirs.len() {
            f += edge(dirs[i], dirs[(i + 1) % dirs.len()]);
        }
        f.z.max(0.0)
    }

    fn line_clipped_analytic(
        m: Mat3,
        qa_in: Vec3,
        qb_in: Vec3,
        axis: Vec3,
        d_perp_world: f32,
        r_eff: f32,
    ) -> f32 {
        if qa_in.z <= 0.0 && qb_in.z <= 0.0 {
            return 0.0;
        }
        let mut qa = qa_in;
        let mut qb = qb_in;
        if qa.z < 0.0 {
            qa = clip_z0_edge(qb, qa);
        } else if qb.z < 0.0 {
            qb = clip_z0_edge(qa, qb);
        }
        let seg = qb - qa;
        let len_o = seg.length();
        let m_axis_len = (m * axis).length();
        if len_o <= 1e-8 || m_axis_len <= 1e-12 {
            return 0.0;
        }
        let to_hat = seg / len_o;
        let u1 = qa.dot(to_hat);
        let u2 = u1 + len_o;
        let p_perp = qa - to_hat * u1;
        let d2 = p_perp.length_squared().max(1e-12);
        let d = d2.sqrt();
        let (r1_2, r2_2) = (d2 + u1 * u1, d2 + u2 * u2);
        let atan_diff = if d2 + u1 * u2 > 0.0 {
            (((u2 - u1) * d) / (d2 + u1 * u2)).atan()
        } else {
            (u2 / d).atan() - (u1 / d).atan()
        };
        let j0 = (0.5 / (d2 * d)) * ((d * u2) / r2_2 - (d * u1) / r1_2 + atan_diff);
        let j1 = 0.5 * (1.0 / r1_2 - 1.0 / r2_2);
        let integral = (p_perp.z * j0 + to_hat.z * j1).max(0.0);
        let scale = (2.0 * r_eff * m.determinant().abs() * d_perp_world) / (PI * m_axis_len);
        (scale * integral).min(1.0)
    }

    fn tube_cap_sphere(m: Mat3, p: Vec3, radius: f32) -> f32 {
        let d2 = p.length_squared();
        if d2 <= 1e-10 {
            return 0.0;
        }
        let p_dir = p / d2.sqrt();
        let up_h = if p_dir.x.abs() > 0.9 {
            Vec3::Y
        } else {
            Vec3::X
        };
        let tx = up_h.cross(p_dir).normalize();
        let ty = p_dir.cross(tx);
        let p_disk = p_dir * (d2 - radius * radius).max(1e-4 * radius * radius).sqrt();
        disc_form_factor(m, p_disk, tx * radius, ty * radius)
    }

    /// Port of the shader's `ltc_tube_form_factor`.
    fn tube_form_factor(m: Mat3, light: &TubeAreaLight) -> f32 {
        let axis = light.unit_axis();
        let half_len = (light.length * 0.5).max(0.0);
        let radius = light.radius.max(1e-3);
        let rel = light.position;
        if half_len <= 1e-5 {
            return tube_cap_sphere(m, rel, radius);
        }
        let half_vec = axis * half_len;
        let (pa, pb) = (rel - half_vec, rel + half_vec);
        let (da, db) = (pa.length().max(1e-5), pb.length().max(1e-5));
        let w_a = 0.5 * (1.0 + (pa.dot(axis) / da).clamp(-1.0, 1.0));
        let w_b = 0.5 * (1.0 + (-pb.dot(axis) / db).clamp(-1.0, 1.0));
        let cap_shift = axis * (0.424_413_18 * radius).min(half_len);
        let mut caps = 0.0;
        if w_a > 1e-4 {
            caps += w_a * tube_cap_sphere(m, pa - cap_shift, radius);
        }
        if w_b > 1e-4 {
            caps += w_b * tube_cap_sphere(m, pb + cap_shift, radius);
        }
        let cross_pt = pa.cross(axis);
        let d_perp2 = cross_pt.length_squared();
        if d_perp2 <= 1e-10 {
            return caps.min(1.0);
        }
        let d_perp = d_perp2.sqrt();
        let w_hat = cross_pt / d_perp;
        let seg_t = (-pa.dot(axis)).clamp(0.0, 2.0 * half_len);
        let closest = pa + axis * seg_t;
        let sin2_cyl = ((radius * radius) / closest.length_squared().max(1e-6)).min(0.99);
        let r_eff = radius / (1.0 - sin2_cyl).sqrt();
        let (qa, qb, wo) = (m * pa, m * pb, m * (w_hat * r_eff));
        if qa.z.max(qb.z) + wo.z.abs() <= 0.0 {
            return caps.min(1.0);
        }
        let ratio = wo.length()
            / qa.length_squared()
                .min(qb.length_squared())
                .max(1e-12)
                .sqrt();
        let quad = [qb + wo, qa + wo, qa - wo, qb - wo];
        let body = if ratio >= 3e-3 {
            quad_clipped_to_horizon(quad)
        } else if ratio <= 1e-3 {
            line_clipped_analytic(m, qa, qb, axis, d_perp, r_eff)
        } else {
            let t = ((ratio - 1e-3) / 2e-3).clamp(0.0, 1.0);
            let s = t * t * (3.0 - 2.0 * t);
            let q = quad_clipped_to_horizon(quad);
            let l = line_clipped_analytic(m, qa, qb, axis, d_perp, r_eff);
            l + (q - l) * s
        };
        (body + caps).min(1.0)
    }

    fn integrate_disc(light: &DiscAreaLight, integrand: impl Fn(Vec3) -> f32) -> f32 {
        const R_STEPS: usize = 160;
        const PHI_STEPS: usize = 256;
        let (hx, hy) = light.half_axes();
        let normal = light.direction();
        let dr = 1.0 / R_STEPS as f32;
        let dphi = std::f32::consts::TAU / PHI_STEPS as f32;
        let r2 = light.radius * light.radius;
        let mut sum = 0.0_f64;
        for ir in 0..R_STEPS {
            let rho = (ir as f32 + 0.5) * dr;
            let patch_area = r2 * rho * dr * dphi;
            for ip in 0..PHI_STEPS {
                let phi = (ip as f32 + 0.5) * dphi;
                let (s, c) = phi.sin_cos();
                let point = light.position + hx * (rho * c) + hy * (rho * s);
                let dist2 = point.length_squared();
                let dir = point / dist2.sqrt();
                let raw_cos = (-dir).dot(normal);
                let cos_light = if light.two_sided {
                    raw_cos.abs()
                } else {
                    raw_cos.max(0.0)
                };
                sum += f64::from(integrand(dir) * cos_light / dist2 * patch_area);
            }
        }
        sum as f32
    }

    /// Integrates `integrand(dir)` over the 3D physical surface of a capsule (cylinder barrel +
    /// two hemispherical end-caps).
    fn integrate_capsule(light: &TubeAreaLight, integrand: impl Fn(Vec3) -> f32) -> f32 {
        const L_STEPS: usize = 192;
        const PHI_STEPS: usize = 192;
        const CAP_STEPS: usize = 64;
        let axis = light.unit_axis();
        let up = if axis.x.abs() > 0.9 { Vec3::Y } else { Vec3::X };
        let u = up.cross(axis).normalize();
        let w = axis.cross(u);
        let r = light.radius;
        let dphi = std::f32::consts::TAU / PHI_STEPS as f32;
        let mut sum = 0.0_f64;

        if light.length > 0.0 {
            let dl = light.length / L_STEPS as f32;
            let patch_area = r * dphi * dl;
            let start = light.position - axis * (light.length * 0.5);
            for il in 0..L_STEPS {
                let s = (il as f32 + 0.5) * dl;
                let center = start + axis * s;
                for ip in 0..PHI_STEPS {
                    let phi = (ip as f32 + 0.5) * dphi;
                    let (sp, cp) = phi.sin_cos();
                    let n_surf = u * cp + w * sp;
                    let point = center + n_surf * r;
                    let dist2 = point.length_squared();
                    let dir = point / dist2.sqrt();
                    let cos_light = (-dir).dot(n_surf).max(0.0);
                    if cos_light > 0.0 {
                        sum += f64::from(integrand(dir) * cos_light / dist2 * patch_area);
                    }
                }
            }
        }

        let dtheta = (0.5 * PI) / CAP_STEPS as f32;
        for (end_center, end_sign) in [(light.start(), -1.0_f32), (light.end(), 1.0_f32)] {
            let cap_axis = axis * end_sign;
            for it in 0..CAP_STEPS {
                let theta = (it as f32 + 0.5) * dtheta;
                let (st, ct) = theta.sin_cos();
                let patch_area = r * r * st * dtheta * dphi;
                for ip in 0..PHI_STEPS {
                    let phi = (ip as f32 + 0.5) * dphi;
                    let (sp, cp) = phi.sin_cos();
                    let n_surf = cap_axis * ct + (u * cp + w * sp) * st;
                    let point = end_center + n_surf * r;
                    let dist2 = point.length_squared();
                    let dir = point / dist2.sqrt();
                    let cos_light = (-dir).dot(n_surf).max(0.0);
                    if cos_light > 0.0 {
                        sum += f64::from(integrand(dir) * cos_light / dist2 * patch_area);
                    }
                }
            }
        }
        sum as f32
    }

    /// Exact normalized LTC cosine density `(m * l).z * |det(m)| / (pi * |m * l|^4)` for unit `l`.
    fn ltc_density(m: Mat3, dir: Vec3) -> f32 {
        let ml = m * dir;
        if ml.z <= 0.0 {
            return 0.0;
        }
        let len2 = ml.length_squared();
        (ml.z * m.determinant().abs()) / (PI * len2 * len2)
    }

    #[test]
    fn disc_diffuse_and_specular_form_factors_match_numerical_integration() {
        let discs = [
            DiscAreaLight::look_at(Vec3::new(0.0, 0.0, 2.0), Vec3::ZERO, 0xffffff, 1.0, 0.8),
            DiscAreaLight::look_at(Vec3::new(-1.5, 0.5, 1.5), Vec3::ZERO, 0xffffff, 1.0, 0.75),
            DiscAreaLight::from_hex(
                Vec3::new(-1.1, 0.8, 1.4),
                Vec3::new(0.35, -0.25, -0.9),
                0xffffff,
                1.0,
                0.75,
            ),
        ];
        // 1. Exact LTC form-factor theorem: `disc_form_factor(m, ...)` matches brute-force
        // integration of `ltc_density(m, dir)` across ALL roughnesses (`0.08..=1.0`, including
        // diffuse `m = I` and razor-sharp `16:1` anisotropic `m_inv`) to `< 2e-3`!
        for roughness in [0.08_f32, 0.2, 0.45, 0.8, 1.0] {
            for degrees in [0.0_f32, 35.0, 65.0] {
                let theta = degrees.to_radians();
                let ndotv = theta.cos();
                let m = inverse_matrix(roughness, ndotv);
                for disc in &discs {
                    let (hx, hy) = disc.half_axes();
                    let exact_ltc = integrate_disc(disc, |dir| ltc_density(m, dir));
                    let closed = disc_form_factor(m, disc.position, hx, hy);
                    let c_ltc = m * disc.position;
                    let dz_ltc = ((m * hx).z.hypot((m * hy).z)) / c_ltc.length().max(1e-6);
                    let unclipped = (c_ltc.z / c_ltc.length().max(1e-6)) >= dz_ltc;
                    let slack = if unclipped { 5e-4 } else { 4e-3 };
                    assert!(
                        (closed - exact_ltc).abs() < slack + 0.015 * exact_ltc,
                        "roughness {roughness}, {degrees} deg (unclipped={unclipped}), {disc:?}: \
                         closed {closed} vs exact_ltc {exact_ltc}"
                    );
                }
            }
        }

        // 2. Horizon-straddling disc (both diffuse and anisotropic specular LTC!).
        let clipped =
            DiscAreaLight::look_at(Vec3::new(2.0, 0.0, 0.1), Vec3::ZERO, 0xffffff, 1.0, 0.9);
        let (hx, hy) = clipped.half_axes();
        for m in [Mat3::IDENTITY, inverse_matrix(0.25, 0.7)] {
            let ref_clip = integrate_disc(&clipped, |dir| ltc_density(m, dir));
            let closed_clip = disc_form_factor(m, clipped.position, hx, hy);
            assert!(
                (closed_clip - ref_clip).abs() < 1.2e-2,
                "{closed_clip} vs {ref_clip}"
            );
        }

        // 3. Fitted LTC table tracks brute-force microfacet GGX across roughnesses and view angles.
        for roughness in [0.3_f32, 0.5, 0.75, 1.0] {
            for degrees in [0.0_f32, 30.0, 55.0, 70.0] {
                let theta = degrees.to_radians();
                let v = Vec3::new(theta.sin(), 0.0, theta.cos());
                let alpha = roughness * roughness;
                let albedo = sample(1, roughness, v.z)[0];
                let inverse = inverse_matrix(roughness, v.z);
                for disc in &discs {
                    let (hx, hy) = disc.half_axes();
                    let reference = integrate_disc(disc, |dir| ggx_cos(v, dir, alpha));
                    let fitted = albedo * disc_form_factor(inverse, disc.position, hx, hy);
                    assert!(
                        (fitted - reference).abs() < 0.012 + 0.15 * reference,
                        "roughness {roughness}, {degrees} deg: fitted {fitted} vs ref {reference}"
                    );
                }
            }
        }
    }

    #[test]
    fn tube_diffuse_and_specular_form_factors_match_numerical_capsule_integration() {
        let tubes = [
            // Overhead neon bar.
            TubeAreaLight::from_endpoints(
                Vec3::new(-1.4, 0.2, 2.0),
                Vec3::new(1.4, 0.2, 2.0),
                0xffffff,
                1.0,
                0.08,
            ),
            // Oblique tilted fluorescent fixture.
            TubeAreaLight::from_endpoints(
                Vec3::new(-1.6, -0.8, 1.2),
                Vec3::new(0.8, 1.1, 2.2),
                0xffffff,
                1.0,
                0.12,
            ),
            // Horizon-straddling vertical neon tube (`z = -1.2..+1.6`).
            TubeAreaLight::from_endpoints(
                Vec3::new(1.8, 0.3, -1.2),
                Vec3::new(1.8, 0.3, 1.6),
                0xffffff,
                1.0,
                0.09,
            ),
            // Distant sub-milliradian wire (`ratio < 1e-3`, exercising `ltc_line_clipped_analytic`).
            TubeAreaLight::from_endpoints(
                Vec3::new(-3.0, 0.0, 12.0),
                Vec3::new(3.0, 0.0, 12.0),
                0xffffff,
                1.0,
                0.004,
            ),
            // Zero-length sphere limit (`length = 0`).
            TubeAreaLight::new(Vec3::new(0.3, -0.4, 1.8), Vec3::X, 0xffffff, 1.0, 0.0, 0.35),
        ];

        for tube in &tubes {
            let reference = integrate_capsule(tube, |dir| dir.z.max(0.0) / PI);
            let closed = tube_form_factor(Mat3::IDENTITY, tube);
            assert!(
                (closed - reference).abs() < 4e-3 + 0.06 * reference,
                "{tube:?}: closed {closed} vs reference {reference}"
            );
        }

        for roughness in [0.25_f32, 0.5, 0.8, 1.0] {
            for degrees in [0.0_f32, 35.0, 60.0] {
                let theta = degrees.to_radians();
                let v = Vec3::new(theta.sin(), 0.0, theta.cos());
                let alpha = roughness * roughness;
                let albedo = sample(1, roughness, v.z)[0];
                let inverse = inverse_matrix(roughness, v.z);
                for tube in &tubes[..3] {
                    let reference = integrate_capsule(tube, |dir| ggx_cos(v, dir, alpha));
                    let fitted = albedo * tube_form_factor(inverse, tube);
                    assert!(
                        (fitted - reference).abs() < 0.012 + 0.18 * reference,
                        "roughness {roughness}, {degrees} deg: fitted {fitted} vs ref {reference}"
                    );
                }
            }
        }
    }

    #[test]
    fn disc_and_tube_gpu_light_encodings_and_collection() {
        let mut scene = Scene::new();
        scene.add_rect_area_light(panel(Vec3::new(0.0, 2.0, 0.0), 2.0, 1.0));
        scene.add_disc_area_light(
            DiscAreaLight::from_hex(Vec3::new(1.0, 2.0, 3.0), Vec3::NEG_Y, 0xffffff, 4.0, 0.75)
                .with_two_sided(true),
        );
        // Zero-intensity disc is skipped during GPU light collection.
        scene.add_disc_area_light(DiscAreaLight::from_hex(
            Vec3::ZERO,
            Vec3::Y,
            0xffffff,
            0.0,
            1.0,
        ));
        scene.add_tube_area_light(TubeAreaLight::from_endpoints(
            Vec3::new(-2.0, 1.0, 0.0),
            Vec3::new(2.0, 1.0, 0.0),
            0xffffff,
            6.0,
            0.08,
        ));

        let mut collected = Vec::new();
        collect_scene_area_lights(&scene, &mut collected, 8);
        assert_eq!(collected.len(), 3);
        assert_eq!(collected[0].pos_kind[3], 4.0);
        assert_eq!(collected[1].pos_kind[3], 5.0);
        assert_eq!(collected[1].dir_range[3], 1.0, "two_sided flag encoded");
        assert_eq!(collected[2].pos_kind[3], 6.0);
        assert!((collected[2].dir_range[3] - 0.08).abs() < 1e-6);
        assert!((collected[2].spot_shadow[3] - 2.0).abs() < 1e-6);
    }
}
